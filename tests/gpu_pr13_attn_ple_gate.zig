// SPDX-License-Identifier: Apache-2.0
//! Served-Dispatch Per-Row Verification & 1-Process A/B/B/A Gate for PR #13:
//!   1. `mlxserve_qk_norm_rope_256` (`qsa_qk_norm_rope_256_bf16`): L123 (S=1), L243 (S=8), L242 (S=32)
//!      (SHA-256 verified pinned kit source, 0-ULP parity, f64 oracle, GPU mutant, A/B/B/A).
//!   2. PLE Layer-2 (`turbonax_hc.ple`): all 5 served rows (`L103` `ple_gate_norm_joined_bf16`,
//!      `L110` `ple_dilated_conv_add_bf16`, `L296` `ple_dilated_conv_add_noprev_bf16`,
//!      `L311` `ple_gate_norm_conv_add_v2_write_bf16`, `L753` `ple_gate_norm_conv_add_v2_bf16`),
//!      all recorded shapes + contract boundary shapes, 0-ULP parity, f64 oracles, 3 GPU mutants, A/B/B/A.

const std = @import("std");
const qs = @import("quicksilver");
const qmlx = @import("quickmlx");
const qsa = @import("turbonax_qsa");
const hc = @import("turbonax_hc");
const table = @import("generated_served_dispatch_table.zig");
const harness = @import("gpu_gate_harness.zig");

const qk256 = qsa.qk_norm_rope_256;
const ple = hc.ple;

const allocGuardedTensor = harness.allocGuardedTensor;
const f32ToBf16Bits = harness.f32ToBf16Bits;
const bf16BitsToF32 = harness.bf16BitsToF32;
const splitmix64 = harness.splitmix64;

const v1_qk256_src = @embedFile("v1_qk_norm_rope_256_metal");
const v1_kit_digests_txt = @embedFile("v1_kit_digests_txt");
const v1_ple_src = @embedFile("ref/v1/qwen4/ple.metal");

// Pinned mlx_serve_kit-26.11.4 SHA-256 digest from src/kernels/digests.txt.
const PINNED_QK256_SHA256 = "b796ce135b8d63666a8896ffbf85ef82feb6628d09f6bc216fc2db2e21aed931";

fn toQsMathMode(m: table.MathMode) qs.MathMode {
    return switch (m) {
        .mlx_safe => .mlx_safe,
        .fast => .fast,
        .precise => .precise,
    };
}

fn verifyKitKernelDigest(
    digests_txt: []const u8,
    rel_path: []const u8,
    source: []const u8,
    pinned_hex: []const u8,
) !void {
    if (source.len == 0 or digests_txt.len == 0) {
        std.debug.print("[PR13-QK256] FAIL: MissingV1Qk256Source ({s}) — pass -Dv1-kit=<mlx_serve_kit dir> or -Dsuite\n", .{rel_path});
        return error.MissingV1Qk256Source;
    }
    var h: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(source, &h, .{});
    const hex = std.fmt.bytesToHex(h, .lower);
    if (!std.mem.eql(u8, &hex, pinned_hex)) {
        std.debug.print("[PR13-QK256] FAIL: KitKernelDigestMismatch ({s}) got={s} want={s}\n", .{ rel_path, &hex, pinned_hex });
        return error.KitKernelDigestMismatch;
    }

    var found = false;
    var lines = std.mem.tokenizeScalar(u8, digests_txt, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        if (line.len < 67 or line[64] != ' ' or line[65] != ' ') continue;
        if (std.mem.eql(u8, line[66..], rel_path)) {
            if (!std.mem.eql(u8, line[0..64], &hex)) return error.KitKernelDigestMismatch;
            found = true;
            break;
        }
    }
    if (!found) {
        std.debug.print("[PR13-QK256] FAIL: KitKernelDigestNotListed ({s})\n", .{rel_path});
        return error.KitKernelDigestNotListed;
    }
}

fn scalarView(base: qs.Tensor) !qs.Tensor {
    var v = try qs.Tensor.initContiguous(base.mtlBuf(), base.byteOffset(), base.hostPtr(), &.{}, base.dtype);
    v.owner = base.owner;
    return v;
}

fn fillBf16(dst: []u16, seed: u64, mag: f32) void {
    var s = seed;
    for (dst) |*v| {
        s = splitmix64(s +% 0x9E3779B97F4A7C15);
        const u: f32 = @as(f32, @floatFromInt(s & 0xFFFF)) / 65535.0;
        v.* = f32ToBf16Bits((u * 2.0 - 1.0) * mag);
    }
}

fn fillAngles(dst: []f32, seq_len: usize, offset: usize, theta: f64) void {
    const half_rd: usize = qk256.ROPE_DIMS / 2;
    for (0..seq_len) |s| {
        const pos: f64 = @floatFromInt(offset + s);
        const row = dst[s * qk256.ROPE_DIMS .. (s + 1) * qk256.ROPE_DIMS];
        for (0..half_rd) |j| {
            const exp_arg = (-@as(f64, @floatFromInt(2 * j)) / @as(f64, @floatFromInt(qk256.ROPE_DIMS))) * @log2(theta);
            const ang = pos * std.math.exp2(exp_arg);
            row[j] = @floatCast(@cos(ang));
            row[half_rd + j] = @floatCast(@sin(ang));
        }
    }
}

const CompiledV1 = struct {
    gen: qmlx.custom_kernel.GeneratedKernel,
    pso: qs.Pipeline,

    fn deinit(self: *CompiledV1, allocator: std.mem.Allocator) void {
        self.gen.deinit(allocator);
    }
};

fn dispatchV1Custom(
    ctx: *qs.Context,
    v1: *const CompiledV1,
    ins: []const qs.Tensor,
    outs: []const qs.Tensor,
    grid_threads: [3]u32,
    tg: [3]u32,
) !void {
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try qmlx.custom_kernel.dispatchPsoRw(
        ctx.dev,
        &ctx.pipelines,
        &enc,
        v1.pso,
        v1.gen.shape_infos,
        ins,
        outs,
        grid_threads,
        tg,
        null,
    );
    enc.end();
    _ = try cb.commitAndWait();
}

// =============================================================================
// 1. Family A: `mlxserve_qk_norm_rope_256` (`L123`, `L243`, `L242`)
// =============================================================================

fn compileV1Qk256(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    recorded_pipeline: ?[]const u8,
    math_mode: qs.MathMode,
    seq_len: u32,
    ins: []const qs.Tensor,
    outs: []const qs.Tensor,
) !CompiledV1 {
    const in_names = [_][]const u8{ "q", "k", "v", "qw", "kw", "vw", "angles", "eps" };
    const out_names = [_][]const u8{ "oq", "ok", "ov" };
    const tmpls = [_]qmlx.custom_kernel.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "HQ", .value = .{ .int = @intCast(qk256.HQ) } },
        .{ .name = "HK", .value = .{ .int = @intCast(qk256.HK) } },
        .{ .name = "HV", .value = .{ .int = 0 } },
        .{ .name = "S", .value = .{ .int = @intCast(seq_len) } },
        .{ .name = "RD", .value = .{ .int = @intCast(qk256.ROPE_DIMS) } },
        .{ .name = "NORM", .value = .{ .bool_ = true } },
    };
    var gen = try qmlx.custom_kernel.generateSource(
        allocator,
        .{
            .name = "mlxserve_qk_norm_rope_256",
            .input_names = &in_names,
            .output_names = &out_names,
            .source = v1_qk256_src,
            .header = "",
            .atomic_outputs = false,
        },
        ins,
        outs,
        &tmpls,
    );
    errdefer gen.deinit(allocator);
    if (recorded_pipeline) |rec| {
        try std.testing.expectEqualStrings(rec, gen.fn_name_z);
    }
    const pso = try ctx.pipelines.getOrCompile(ctx.dev, gen.source, gen.fn_name_z, math_mode);
    return .{ .gen = gen, .pso = pso };
}

fn dispatchQk256V2(
    ctx: *qs.Context,
    pso: qs.Pipeline,
    spec: qk256.QkNormRope256Spec,
) !qsa.prep.DispatchResult {
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    const res = try qk256.encodeQkNormRope256WithPso(&enc, pso, spec);
    enc.end();
    _ = try cb.commitAndWait();
    return res;
}

fn verifyQk256F64Oracle(
    q_bits: []const u16,
    k_bits: []const u16,
    qw_bits: []const u16,
    kw_bits: []const u16,
    angles: []const f32,
    oq_bits: []const u16,
    ok_bits: []const u16,
    seq_len: usize,
    eps: f64,
) !void {
    const hd: usize = qk256.HEAD_DIM;
    const half_rd: usize = qk256.ROPE_DIMS / 2;
    const checkOne = struct {
        fn run(
            src_bits: []const u16,
            w_bits: []const u16,
            ang: []const f32,
            out_bits: []const u16,
            n_heads: usize,
            s_len: usize,
            eps_v: f64,
        ) !void {
            var nrm: [hd]f64 = undefined;
            for (0..s_len) |s| {
                const arow = ang[s * qk256.ROPE_DIMS .. (s + 1) * qk256.ROPE_DIMS];
                for (0..n_heads) |h| {
                    const src = src_bits[(s * n_heads + h) * hd ..][0..hd];
                    var sum_sq: f64 = 0.0;
                    for (src) |xb| {
                        const x: f64 = @floatCast(bf16BitsToF32(xb));
                        sum_sq += x * x;
                    }
                    const inv = 1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(hd)) + eps_v);
                    for (0..hd) |j| {
                        const x: f64 = @floatCast(bf16BitsToF32(src[j]));
                        const w: f64 = @floatCast(bf16BitsToF32(w_bits[j]));
                        nrm[j] = w * (x * inv);
                    }
                    const dst = out_bits[(h * s_len + s) * hd ..][0..hd];
                    for (0..hd) |j| {
                        const want: f64 = if (j >= qk256.ROPE_DIMS)
                            nrm[j]
                        else if (j < half_rd)
                            nrm[j] * @as(f64, arow[j]) - nrm[j + half_rd] * @as(f64, arow[half_rd + j])
                        else
                            nrm[j - half_rd] * @as(f64, arow[j]) + nrm[j] * @as(f64, arow[j - half_rd]);
                        const got: f64 = @floatCast(bf16BitsToF32(dst[j]));
                        const mag: f64 = if (j >= qk256.ROPE_DIMS)
                            @abs(nrm[j])
                        else if (j < half_rd)
                            @abs(nrm[j]) + @abs(nrm[j + half_rd])
                        else
                            @abs(nrm[j - half_rd]) + @abs(nrm[j]);
                        const tol = @max(1e-3, 0.02 * mag);
                        if (@abs(got - want) > tol) return error.OracleBoundExceeded;
                    }
                }
            }
        }
    }.run;
    try checkOne(q_bits, qw_bits, angles, oq_bits, qk256.HQ, seq_len, eps);
    try checkOne(k_bits, kw_bits, angles, ok_bits, qk256.HK, seq_len, eps);
}

fn verifyQk256Family(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    run_timing: bool,
    speed_gate: *harness.SpeedGate,
) !usize {
    try verifyKitKernelDigest(
        v1_kit_digests_txt,
        "kernels/rope/qk_norm_rope_256.metal",
        v1_qk256_src,
        PINNED_QK256_SHA256,
    );

    const v2_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, qk256.qkNormRope256Bundle());
    const eps: f32 = 1e-6;

    var rows_found: usize = 0;
    for (table.ROWS) |row| {
        if (row.family != .qsa_qk_norm_rope_256) continue;
        const spec_row = row.qk_norm_rope_256 orelse return error.MissingQk256Spec;
        try std.testing.expect(row.v2_graph != null);
        rows_found += 1;

        const seq: usize = spec_row.seq_len;
        const s_i: i32 = @intCast(seq);
        try arena.reset();
        const q = try arena.allocTensor(&.{ 1, s_i, @intCast(qk256.HQ), @intCast(qk256.HEAD_DIM) }, .bfloat16);
        const k = try arena.allocTensor(&.{ 1, s_i, @intCast(qk256.HK), @intCast(qk256.HEAD_DIM) }, .bfloat16);
        const qw = try arena.allocTensor(&.{@intCast(qk256.HEAD_DIM)}, .bfloat16);
        const kw = try arena.allocTensor(&.{@intCast(qk256.HEAD_DIM)}, .bfloat16);
        const angles = try arena.allocTensor(&.{@intCast(seq * qk256.ROPE_DIMS)}, .float32);
        const eps_base = try arena.allocTensor(&.{1}, .float32);
        eps_base.hostSlice(f32).?[0] = eps;
        const eps_scalar = try scalarView(eps_base);
        const ov_dummy = try arena.allocTensor(&.{ 1, 1, 1, 16 }, .bfloat16);

        const oq1 = try allocGuardedTensor(arena, &.{ 1, @intCast(qk256.HQ), s_i, @intCast(qk256.HEAD_DIM) }, .bfloat16, false);
        const ok1 = try allocGuardedTensor(arena, &.{ 1, @intCast(qk256.HK), s_i, @intCast(qk256.HEAD_DIM) }, .bfloat16, false);
        const oq2 = try allocGuardedTensor(arena, &.{ 1, @intCast(qk256.HQ), s_i, @intCast(qk256.HEAD_DIM) }, .bfloat16, true);
        const ok2 = try allocGuardedTensor(arena, &.{ 1, @intCast(qk256.HK), s_i, @intCast(qk256.HEAD_DIM) }, .bfloat16, true);

        fillBf16(q.hostSlice(u16).?, 0x6100 + seq, 1.5);
        fillBf16(k.hostSlice(u16).?, 0x6200 + seq, 1.5);
        fillBf16(qw.hostSlice(u16).?, 0x6300 + seq, 1.25);
        fillBf16(kw.hostSlice(u16).?, 0x6400 + seq, 1.25);
        fillAngles(angles.hostSlice(f32).?, seq, 137, 10_000_000.0);

        const v1_ins = [_]qs.Tensor{ q, k, k, qw, kw, kw, angles, eps_scalar };
        const v1_outs = [_]qs.Tensor{ oq1.view, ok1.view, ov_dummy };
        var v1 = try compileV1Qk256(allocator, ctx, row.pipeline, toQsMathMode(row.math_mode), @intCast(seq), &v1_ins, &v1_outs);
        defer v1.deinit(allocator);

        const v1_grid: [3]u32 = .{ (qk256.HQ + qk256.HK) * @as(u32, @intCast(seq)) * qk256.TG_THREADS, 1, 1 };
        const v1_tg: [3]u32 = .{ qk256.TG_THREADS, 1, 1 };
        try dispatchV1Custom(ctx, &v1, &v1_ins, &v1_outs, v1_grid, v1_tg);

        const v2_spec = qk256.QkNormRope256Spec{
            .q = q,
            .k = k,
            .qw = qw,
            .kw = kw,
            .angles = angles,
            .oq = oq2.view,
            .ok = ok2.view,
            .eps = eps,
        };
        const r2 = try dispatchQk256V2(ctx, v2_pso, v2_spec);
        try std.testing.expectEqualStrings(row.v2_graph.?, r2.graph_name);

        const outs = [_]harness.OutputPair{
            .{ .name = "oq", .v1 = oq1, .v2 = oq2 },
            .{ .name = "ok", .v1 = ok1, .v2 = ok2 },
        };
        try harness.verifyAllOutputsExact(&outs, "qk256");

        if (seq == 1) {
            try verifyQk256F64Oracle(
                q.hostSlice(u16).?,
                k.hostSlice(u16).?,
                qw.hostSlice(u16).?,
                kw.hostSlice(u16).?,
                angles.hostSlice(f32).?,
                oq2.view.hostSlice(u16).?,
                ok2.view.hostSlice(u16).?,
                seq,
                @floatCast(eps),
            );
        }

        if (run_timing) {
            var lbl_buf: [160]u8 = undefined;
            const lbl = std.fmt.bufPrint(&lbl_buf, "L{d}:{s}:S{d}", .{ row.record_line, row.v2_graph.?, seq }) catch row.v2_graph.?;
            const Arm = struct {
                c: *qs.Context,
                v1p: *const CompiledV1,
                ins: []const qs.Tensor,
                outs: []const qs.Tensor,
                grid: [3]u32,
                tg: [3]u32,
                pso: qs.Pipeline,
                spec: qk256.QkNormRope256Spec,
                fn encOld(a: @This(), enc: *qs.Encoder) anyerror!void {
                    try qmlx.custom_kernel.dispatchPsoRw(a.c.dev, &a.c.pipelines, enc, a.v1p.pso, a.v1p.gen.shape_infos, a.ins, a.outs, a.grid, a.tg, null);
                }
                fn encNew(a: @This(), enc: *qs.Encoder) anyerror!void {
                    _ = try qk256.encodeQkNormRope256WithPso(enc, a.pso, a.spec);
                }
            };
            _ = try harness.runStandardSpeedRow(allocator, speed_gate, ctx, lbl, Arm{
                .c = ctx, .v1p = &v1, .ins = &v1_ins, .outs = &v1_outs, .grid = v1_grid, .tg = v1_tg, .pso = v2_pso, .spec = v2_spec,
            }, Arm.encOld, Arm.encNew, &.{}, .{});
        }
    }
    try std.testing.expectEqual(@as(usize, 3), rows_found);

    // Core-math GPU mutant on QsaQkNormRope256Core (S=2, kills both oq and ok)
    {
        const seq: usize = 2;
        const s_i: i32 = 2;
        try arena.reset();
        const q = try arena.allocTensor(&.{ 1, s_i, @intCast(qk256.HQ), @intCast(qk256.HEAD_DIM) }, .bfloat16);
        const k = try arena.allocTensor(&.{ 1, s_i, @intCast(qk256.HK), @intCast(qk256.HEAD_DIM) }, .bfloat16);
        const qw = try arena.allocTensor(&.{@intCast(qk256.HEAD_DIM)}, .bfloat16);
        const kw = try arena.allocTensor(&.{@intCast(qk256.HEAD_DIM)}, .bfloat16);
        const angles = try arena.allocTensor(&.{@intCast(seq * qk256.ROPE_DIMS)}, .float32);
        const eps_base = try arena.allocTensor(&.{1}, .float32);
        eps_base.hostSlice(f32).?[0] = eps;
        const eps_scalar = try scalarView(eps_base);
        const ov_dummy = try arena.allocTensor(&.{ 1, 1, 1, 16 }, .bfloat16);

        const oq1 = try allocGuardedTensor(arena, &.{ 1, @intCast(qk256.HQ), s_i, @intCast(qk256.HEAD_DIM) }, .bfloat16, false);
        const ok1 = try allocGuardedTensor(arena, &.{ 1, @intCast(qk256.HK), s_i, @intCast(qk256.HEAD_DIM) }, .bfloat16, false);
        const oq2 = try allocGuardedTensor(arena, &.{ 1, @intCast(qk256.HQ), s_i, @intCast(qk256.HEAD_DIM) }, .bfloat16, true);
        const ok2 = try allocGuardedTensor(arena, &.{ 1, @intCast(qk256.HK), s_i, @intCast(qk256.HEAD_DIM) }, .bfloat16, true);

        fillBf16(q.hostSlice(u16).?, 0x6901, 1.5);
        fillBf16(k.hostSlice(u16).?, 0x6902, 1.5);
        fillBf16(qw.hostSlice(u16).?, 0x6903, 1.25);
        fillBf16(kw.hostSlice(u16).?, 0x6904, 1.25);
        fillAngles(angles.hostSlice(f32).?, seq, 17, 10_000_000.0);

        const v1_ins = [_]qs.Tensor{ q, k, k, qw, kw, kw, angles, eps_scalar };
        const v1_outs = [_]qs.Tensor{ oq1.view, ok1.view, ov_dummy };
        var v1 = try compileV1Qk256(allocator, ctx, null, try harness.servedMathModeForBaseName("mlxserve_qk_norm_rope_256"), @intCast(seq), &v1_ins, &v1_outs);
        defer v1.deinit(allocator);
        try dispatchV1Custom(ctx, &v1, &v1_ins, &v1_outs, .{ (qk256.HQ + qk256.HK) * @as(u32, @intCast(seq)) * qk256.TG_THREADS, 1, 1 }, .{ qk256.TG_THREADS, 1, 1 });

        const MutCtx = struct { spec: qk256.QkNormRope256Spec };
        const mctx = MutCtx{ .spec = .{
            .q = q,
            .k = k,
            .qw = qw,
            .kw = kw,
            .angles = angles,
            .oq = oq2.view,
            .ok = ok2.view,
            .eps = eps,
        } };
        const dispatch_fn = struct {
            fn run(c_ptr: *qs.Context, pso: qs.Pipeline, m: MutCtx) anyerror!void {
                _ = try dispatchQk256V2(c_ptr, pso, m.spec);
            }
        }.run;
        const muts = [_]harness.MutantExpectation{.{
            .patch = .{
                .name = "qk256_shuffle_xor_pair",
                .site_class = .indexing,
                .needle = "const float p0 = simd_shuffle_xor(n0, 8u);",
                .replacement = "const float p0 = simd_shuffle_xor(n0, 4u);",
            },
            .killed_outputs = &.{
                .{ .output_idx = 0, .min_kills = 64 },
                .{ .output_idx = 1, .min_kills = 16 },
            },
        }};
        const outs = [_]harness.OutputPair{
            .{ .name = "oq", .v1 = oq1, .v2 = oq2 },
            .{ .name = "ok", .v1 = ok1, .v2 = ok2 },
        };
        const qk_bundle = qk256.qkNormRope256Bundle();
        try harness.runGpuMutantSuite(
            MutCtx,
            allocator,
            ctx,
            "PR13-QK256",
            qk_bundle.fn_name_z,
            qk_bundle.msl_source.?,
            qk_bundle.math_mode,
            &outs,
            &muts,
            mctx,
            dispatch_fn,
        );
    }
    return rows_found;
}

// =============================================================================
// 2. Family B: PLE Layer-2 (`L103`, `L110`, `L296`, `L311`, `L753`)
// =============================================================================

fn compileV1PleGateNormJoined(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    ins: []const qs.Tensor,
    outs: []const qs.Tensor,
) !CompiledV1 {
    const ps = row.ple_layer2.?;
    const in_names = [_][]const u8{ "j_out", "stream_in", "norm_key", "norm_query", "norm_conv" };
    const out_names = [_][]const u8{ "gv", "gvn" };
    const tmpls = [_]qmlx.custom_kernel.TemplateBinding{
        .{ .name = "HC", .value = .{ .int = @intCast(ps.hc) } },
        .{ .name = "HIDDEN", .value = .{ .int = @intCast(ps.hidden) } },
        .{ .name = "EPS_BITS", .value = .{ .int = @intCast(ps.eps_bits) } },
    };
    var gen = try qmlx.custom_kernel.generateSource(
        allocator,
        .{
            .name = row.base_name,
            .input_names = &in_names,
            .output_names = &out_names,
            .source = v1_ple_src,
            .header = ps.v1_defines,
            .atomic_outputs = false,
        },
        ins,
        outs,
        &tmpls,
    );
    errdefer gen.deinit(allocator);
    try std.testing.expectEqualStrings(row.pipeline, gen.fn_name_z);
    const pso = try ctx.pipelines.getOrCompile(ctx.dev, gen.source, gen.fn_name_z, toQsMathMode(row.math_mode));
    return .{ .gen = gen, .pso = pso };
}

fn compileV1PleDilatedConvAdd(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    ins: []const qs.Tensor,
    outs: []const qs.Tensor,
) !CompiledV1 {
    const ps = row.ple_layer2.?;
    const in_names = [_][]const u8{ "prev_state", "gvn", "gv", "stream_in", "conv_w" };
    const out_names = [_][]const u8{ "out", "new_state" };
    const tmpls = [_]qmlx.custom_kernel.TemplateBinding{
        .{ .name = "C_TOT", .value = .{ .int = @intCast(ps.hc * ps.hidden) } },
        .{ .name = "STATE_LEN", .value = .{ .int = @intCast(ps.state_len) } },
        .{ .name = "K_SIZE", .value = .{ .int = @intCast(ps.k_size) } },
        .{ .name = "DILATION", .value = .{ .int = @intCast(ps.dilation) } },
    };
    var gen = try qmlx.custom_kernel.generateSource(
        allocator,
        .{
            .name = row.base_name,
            .input_names = &in_names,
            .output_names = &out_names,
            .source = v1_ple_src,
            .header = ps.v1_defines,
            .atomic_outputs = false,
        },
        ins,
        outs,
        &tmpls,
    );
    errdefer gen.deinit(allocator);
    try std.testing.expectEqualStrings(row.pipeline, gen.fn_name_z);
    const pso = try ctx.pipelines.getOrCompile(ctx.dev, gen.source, gen.fn_name_z, toQsMathMode(row.math_mode));
    return .{ .gen = gen, .pso = pso };
}

fn compileV1PleV2(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    has_write: bool,
    has_prev: bool,
    ins: []const qs.Tensor,
    outs: []const qs.Tensor,
) !CompiledV1 {
    const ps = row.ple_layer2.?;
    const in_names_nw = [_][]const u8{ "prev_state", "j_out", "stream_in", "norm_key", "norm_query", "norm_conv", "conv_w" };
    const in_names_wr = [_][]const u8{ "prev_state", "j_out", "stream_in", "norm_key", "norm_query", "norm_conv", "conv_w", "prev_out", "prev_inj" };
    const out_names = [_][]const u8{ "out", "new_state" };
    const tmpls = [_]qmlx.custom_kernel.TemplateBinding{
        .{ .name = "HC", .value = .{ .int = @intCast(ps.hc) } },
        .{ .name = "HIDDEN", .value = .{ .int = @intCast(ps.hidden) } },
        .{ .name = "EPS_BITS", .value = .{ .int = @intCast(ps.eps_bits) } },
        .{ .name = "STATE_LEN", .value = .{ .int = @intCast(ps.state_len) } },
        .{ .name = "K_SIZE", .value = .{ .int = @intCast(ps.k_size) } },
        .{ .name = "DILATION", .value = .{ .int = @intCast(ps.dilation) } },
    };
    const v1_name: []const u8 = if (!has_prev)
        row.base_name
    else if (has_write)
        "tnx_ple_gate_norm_conv_add_v2_write_prev"
    else
        "tnx_ple_gate_norm_conv_add_v2_prev";
    const v1_hdr: []const u8 = if (!has_prev)
        ps.v1_defines
    else if (has_write)
        "#define PLE_MODE 5\n#define HAS_WRITE 1\n#define HAS_PREV 1\n"
    else
        "#define PLE_MODE 5\n#define HAS_WRITE 0\n#define HAS_PREV 1\n";
    var gen = try qmlx.custom_kernel.generateSource(
        allocator,
        .{
            .name = v1_name,
            .input_names = if (has_write) &in_names_wr else &in_names_nw,
            .output_names = &out_names,
            .source = v1_ple_src,
            .header = v1_hdr,
            .atomic_outputs = false,
        },
        ins,
        outs,
        &tmpls,
    );
    errdefer gen.deinit(allocator);
    if (!has_prev) try std.testing.expectEqualStrings(row.pipeline, gen.fn_name_z);
    const pso = try ctx.pipelines.getOrCompile(ctx.dev, gen.source, gen.fn_name_z, toQsMathMode(row.math_mode));
    return .{ .gen = gen, .pso = pso };
}

const DispatchGeom = struct {
    grid: [3]u32,
    tg: [3]u32,
};

fn assertDispatchMatchesRecorded(got_grid: [3]u32, got_tg: [3]u32, sh: table.RecordedShape) !void {
    for (0..3) |d| {
        try std.testing.expectEqual(sh.tg[d], got_tg[d]);
        const expected_threads = switch (sh.kind) {
            .th => sh.grid[d],
            .tg => sh.grid[d] * sh.tg[d],
        };
        try std.testing.expectEqual(expected_threads, got_grid[d] * got_tg[d]);
    }
}

fn dispatchPleGnV2(ctx: *qs.Context, pso: qs.Pipeline, spec: ple.PleGateNormJoinedSpec) !DispatchGeom {
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    const res = try ple.encodePleGateNormJoinedWithPso(&enc, pso, spec);
    enc.end();
    _ = try cb.commitAndWait();
    return .{ .grid = res.grid, .tg = res.tg };
}

fn dispatchPleConvV2(ctx: *qs.Context, pso: qs.Pipeline, spec: ple.PleDilatedConvAddSpec) !DispatchGeom {
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    const res = try ple.encodePleDilatedConvAddWithPso(&enc, pso, spec);
    enc.end();
    _ = try cb.commitAndWait();
    return .{ .grid = res.grid, .tg = res.tg };
}

fn dispatchPleV2(ctx: *qs.Context, pso: qs.Pipeline, spec: ple.PleGateNormConvAddV2Spec) !DispatchGeom {
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    const res = try ple.encodePleGateNormConvAddV2WithPso(&enc, pso, spec);
    enc.end();
    _ = try cb.commitAndWait();
    return .{ .grid = res.grid, .tg = res.tg };
}

fn verifyPleGateNormF64Oracle(
    j_bits: []const u16,
    s_bits: []const u16,
    nk_bits: []const u16,
    nq_bits: []const u16,
    nc_bits: []const u16,
    gv_bits: []const u16,
    gvn_bits: []const u16,
    m_rows: usize,
) !void {
    const h: usize = ple.SUPPORTED_HIDDEN;
    const hc_cnt: usize = ple.SUPPORTED_HC;
    const eps: f64 = 1e-6;
    for (0..m_rows) |m| {
        const j_row = m * (hc_cnt + 1) * h;
        const val = j_bits[j_row + hc_cnt * h ..][0..h];
        for (0..hc_cnt) |s_idx| {
            const key = j_bits[j_row + s_idx * h ..][0..h];
            const st = s_bits[(m * hc_cnt + s_idx) * h ..][0..h];
            const nk = nk_bits[s_idx * h ..][0..h];
            const nq = nq_bits[s_idx * h ..][0..h];
            const nc = nc_bits[s_idx * h ..][0..h];
            var ssk: f64 = 0.0;
            var ssq: f64 = 0.0;
            for (0..h) |i| {
                const kf: f64 = bf16BitsToF32(key[i]);
                const qf: f64 = bf16BitsToF32(st[i]);
                ssk += kf * kf;
                ssq += qf * qf;
            }
            const inv_k = 1.0 / @sqrt(ssk / @as(f64, @floatFromInt(h)) + eps);
            const inv_q = 1.0 / @sqrt(ssq / @as(f64, @floatFromInt(h)) + eps);
            var dot: f64 = 0.0;
            var abs_dot: f64 = 0.0;
            for (0..h) |i| {
                const kk = (@as(f64, bf16BitsToF32(key[i])) * inv_k) * @as(f64, bf16BitsToF32(nk[i]));
                const qq = (@as(f64, bf16BitsToF32(st[i])) * inv_q) * @as(f64, bf16BitsToF32(nq[i]));
                dot += kk * qq;
                abs_dot += @abs(kk * qq);
            }
            const gsc = dot / @sqrt(@as(f64, @floatFromInt(h)));
            const gabs = @max(@abs(gsc), 1e-6);
            const gsgn: f64 = if (gsc > 0.0) 1.0 else if (gsc < 0.0) -1.0 else 0.0;
            const gsig = 1.0 / (1.0 + @exp(-@sqrt(gabs) * gsgn));
            // Bound dot cancellation through signed-sqrt-sigmoid.
            const gsc_err = (abs_dot * 0.015) / @sqrt(@as(f64, @floatFromInt(h)));
            const gsig_err = @min(0.25, 0.25 * (@sqrt(gabs + gsc_err) - @sqrt(@max(gabs - gsc_err, 0.0))) + 0.01);
            var ssgv: f64 = 0.0;
            var gv_ref: [h]f64 = undefined;
            const gv_got = gv_bits[(m * hc_cnt + s_idx) * h ..][0..h];
            for (0..h) |i| {
                const vf = @as(f64, bf16BitsToF32(val[i]));
                gv_ref[i] = gsig * vf;
                const g = @as(f64, bf16BitsToF32(gv_got[i]));
                const tol = @max(5e-3, (gsig_err + 0.02) * @abs(vf));
                if (@abs(g - gv_ref[i]) > tol) return error.OracleBoundExceeded;
                ssgv += gv_ref[i] * gv_ref[i];
            }
            const inv_gv = 1.0 / @sqrt(ssgv / @as(f64, @floatFromInt(h)) + eps);
            const gvn_got = gvn_bits[(m * hc_cnt + s_idx) * h ..][0..h];
            for (0..h) |i| {
                const want = (gv_ref[i] * inv_gv) * @as(f64, bf16BitsToF32(nc[i]));
                const g = @as(f64, bf16BitsToF32(gvn_got[i]));
                const tol = @max(5e-3, 0.05 * @max(@abs(want), @abs(g)));
                if (@abs(g - want) > tol) return error.OracleBoundExceeded;
            }
        }
    }
}

fn verifyPleConvAddF64Oracle(
    prev_opt: ?[]const u16,
    gvn_bits: []const u16,
    gv_bits: []const u16,
    st_bits: []const u16,
    cw_bits: []const u16,
    out_bits: []const u16,
    ns_bits: []const u16,
    s_len: usize,
) !void {
    const c_tot: usize = ple.SUPPORTED_K;
    const sl: usize = ple.STATE_LEN;
    for (0..s_len) |t| {
        for (0..c_tot) |c| {
            var acc: f64 = 0.0;
            var acc_abs: f64 = 0.0;
            for (0..ple.K_SIZE) |k| {
                const idx = t + k * ple.DILATION;
                const x: f64 = if (idx < sl)
                    (if (prev_opt) |p| @as(f64, bf16BitsToF32(p[idx * c_tot + c])) else 0.0)
                else
                    @as(f64, bf16BitsToF32(gvn_bits[(idx - sl) * c_tot + c]));
                const prod = x * @as(f64, bf16BitsToF32(cw_bits[c * ple.K_SIZE + k]));
                acc += prod;
                acc_abs += @abs(prod);
            }
            const silu = acc / (1.0 + @exp(-acc));
            const st_v = @as(f64, bf16BitsToF32(st_bits[t * c_tot + c]));
            const gv_v = @as(f64, bf16BitsToF32(gv_bits[t * c_tot + c]));
            const want = st_v + (gv_v + silu);
            const got: f64 = bf16BitsToF32(out_bits[t * c_tot + c]);
            const mag = @abs(st_v) + @abs(gv_v) + acc_abs;
            const tol = @max(5e-3, 0.03 * mag);
            if (@abs(got - want) > tol) return error.OracleBoundExceeded;
        }
    }
    for (0..sl) |t| {
        const src_idx = s_len + t;
        for (0..c_tot) |c| {
            const want_bits: u16 = if (src_idx < sl)
                (if (prev_opt) |p| p[src_idx * c_tot + c] else 0)
            else
                gvn_bits[(src_idx - sl) * c_tot + c];
            try std.testing.expectEqual(want_bits, ns_bits[t * c_tot + c]);
        }
    }
}

fn verifyPleFamily(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    run_timing: bool,
    speed_gate: *harness.SpeedGate,
) !usize {
    const pso_gn = try ctx.pipelines.getOrCompileBundle(ctx.dev, ple.pleGateNormJoinedBundle());
    const pso_conv_prev = try ctx.pipelines.getOrCompileBundle(ctx.dev, ple.pleDilatedConvAddBundle(true));
    const pso_conv_noprev = try ctx.pipelines.getOrCompileBundle(ctx.dev, ple.pleDilatedConvAddBundle(false));
    const pso_v2_nw = try ctx.pipelines.getOrCompileBundle(ctx.dev, ple.pleGateNormConvAddV2Bundle(false));
    const pso_v2_wr = try ctx.pipelines.getOrCompileBundle(ctx.dev, ple.pleGateNormConvAddV2Bundle(true));

    var rows_found: usize = 0;
    var timed_eligible: usize = 0;
    for (table.ROWS) |row| {
        if (row.family != .ple_layer2) continue;
        const ps = row.ple_layer2 orelse return error.MissingPleSpec;
        try std.testing.expect(row.v2_graph != null);
        rows_found += 1;

        switch (ps.kind) {
            .gate_norm_joined => {
                var items: [32]struct { m: u32, count: u32, sh: ?table.RecordedShape } = undefined;
                var n_items: usize = 0;
                for (row.shapes) |sh| {
                    items[n_items] = .{ .m = sh.n_dim, .count = sh.count, .sh = sh };
                    n_items += 1;
                }
                // Compare above-64 group step rows and the contract max boundary (M=1024) against verbatim v1.
                for ([_]u32{ 65, 128, 256, 512, ple.JOINED_MAX_M }) |extra_m| {
                    items[n_items] = .{ .m = extra_m, .count = 0, .sh = null };
                    n_items += 1;
                }

                for (items[0..n_items], 0..) |item, si| {
                    const m: u32 = item.m;
                    const m_i: i32 = @intCast(m);
                    try arena.reset();
                    const j_out = try arena.allocTensor(&.{ 1, m_i, @intCast(ple.JOINED_COLS) }, .bfloat16);
                    const stream_in = try arena.allocTensor(&.{ 1, m_i, @intCast(ple.SUPPORTED_K) }, .bfloat16);
                    const nk = try arena.allocTensor(&.{@intCast(ple.SUPPORTED_K)}, .bfloat16);
                    const nq = try arena.allocTensor(&.{@intCast(ple.SUPPORTED_K)}, .bfloat16);
                    const nc = try arena.allocTensor(&.{@intCast(ple.SUPPORTED_K)}, .bfloat16);
                    const gv1 = try allocGuardedTensor(arena, &.{ 1, m_i, @intCast(ple.SUPPORTED_K) }, .bfloat16, false);
                    const gvn1 = try allocGuardedTensor(arena, &.{ 1, m_i, @intCast(ple.SUPPORTED_K) }, .bfloat16, false);
                    const gv2 = try allocGuardedTensor(arena, &.{ 1, m_i, @intCast(ple.SUPPORTED_K) }, .bfloat16, true);
                    const gvn2 = try allocGuardedTensor(arena, &.{ 1, m_i, @intCast(ple.SUPPORTED_K) }, .bfloat16, true);

                    fillBf16(j_out.hostSlice(u16).?, 0x8100 + si, 0.8);
                    fillBf16(stream_in.hostSlice(u16).?, 0x8200 + si, 0.8);
                    fillBf16(nk.hostSlice(u16).?, 0x8300 + si, 1.1);
                    fillBf16(nq.hostSlice(u16).?, 0x8400 + si, 1.1);
                    fillBf16(nc.hostSlice(u16).?, 0x8500 + si, 1.1);

                    const v1_ins = [_]qs.Tensor{ j_out, stream_in, nk, nq, nc };
                    const v1_outs = [_]qs.Tensor{ gv1.view, gvn1.view };
                    var v1 = try compileV1PleGateNormJoined(allocator, ctx, row, &v1_ins, &v1_outs);
                    defer v1.deinit(allocator);

                    const v1_grid: [3]u32 = .{ ple.SUPPORTED_HC * ple.TG_THREADS, m, 1 };
                    const v1_tg: [3]u32 = .{ ple.TG_THREADS, 1, 1 };
                    const v2_spec = ple.PleGateNormJoinedSpec{
                        .j_out = j_out,
                        .stream_in = stream_in,
                        .norm_key = nk,
                        .norm_query = nq,
                        .norm_conv = nc,
                        .gv = gv2.view,
                        .gvn = gvn2.view,
                    };

                    try dispatchV1Custom(ctx, &v1, &v1_ins, &v1_outs, v1_grid, v1_tg);
                    const d2 = try dispatchPleGnV2(ctx, pso_gn, v2_spec);
                    if (item.sh) |sh| try assertDispatchMatchesRecorded(d2.grid, d2.tg, sh);

                    const outs = [_]harness.OutputPair{
                        .{ .name = "gv", .v1 = gv1, .v2 = gv2 },
                        .{ .name = "gvn", .v1 = gvn1, .v2 = gvn2 },
                    };
                    try harness.verifyAllOutputsExact(&outs, "ple_gn");

                    if (m == 2) {
                        try verifyPleGateNormF64Oracle(
                            j_out.hostSlice(u16).?,
                            stream_in.hostSlice(u16).?,
                            nk.hostSlice(u16).?,
                            nq.hostSlice(u16).?,
                            nc.hostSlice(u16).?,
                            gv2.view.hostSlice(u16).?,
                            gvn2.view.hostSlice(u16).?,
                            m,
                        );
                        const MutCtx = struct { spec: ple.PleGateNormJoinedSpec };
                        const m_dispatch = struct {
                            fn run(c_ptr: *qs.Context, pso: qs.Pipeline, mc: MutCtx) anyerror!void {
                                _ = try dispatchPleGnV2(c_ptr, pso, mc.spec);
                            }
                        }.run;
                        const muts = [_]harness.MutantExpectation{.{
                            .patch = .{
                                .name = "ple_gn_gate_sign",
                                .site_class = .sign_or_scale,
                                .needle = "const bfloat b0 = bfloat(g_sig * float(v0[r]));",
                                .replacement = "const bfloat b0 = bfloat(-g_sig * float(v0[r]));",
                            },
                            .killed_outputs = &.{
                                .{ .output_idx = 0, .min_kills = 64 },
                                .{ .output_idx = 1, .min_kills = 64 },
                            },
                        }};
                        const gn_bundle = ple.pleGateNormJoinedBundle();
                        try harness.runGpuMutantSuite(
                            MutCtx,
                            allocator,
                            ctx,
                            "PR13-PLE-GN",
                            gn_bundle.fn_name_z,
                            gn_bundle.msl_source.?,
                            gn_bundle.math_mode,
                            &outs,
                            &muts,
                            MutCtx{ .spec = v2_spec },
                            m_dispatch,
                        );
                    }

                    if (item.count > 0) timed_eligible += 1;
                    if (run_timing and item.count > 0) {
                        var lbl_buf: [160]u8 = undefined;
                        const lbl = std.fmt.bufPrint(&lbl_buf, "L{d}:{s}:M{d}", .{ row.record_line, row.v2_graph.?, m }) catch row.v2_graph.?;
                        const Arm = struct {
                            c: *qs.Context,
                            v1p: *const CompiledV1,
                            ins: []const qs.Tensor,
                            outs: []const qs.Tensor,
                            grid: [3]u32,
                            tg: [3]u32,
                            pso: qs.Pipeline,
                            spec: ple.PleGateNormJoinedSpec,
                            fn encOld(a: @This(), enc: *qs.Encoder) anyerror!void {
                                try qmlx.custom_kernel.dispatchPsoRw(a.c.dev, &a.c.pipelines, enc, a.v1p.pso, a.v1p.gen.shape_infos, a.ins, a.outs, a.grid, a.tg, null);
                            }
                            fn encNew(a: @This(), enc: *qs.Encoder) anyerror!void {
                                _ = try ple.encodePleGateNormJoinedWithPso(enc, a.pso, a.spec);
                            }
                        };
                        _ = try harness.runStandardSpeedRow(allocator, speed_gate, ctx, lbl, Arm{
                            .c = ctx, .v1p = &v1, .ins = &v1_ins, .outs = &v1_outs, .grid = v1_grid, .tg = v1_tg, .pso = pso_gn, .spec = v2_spec,
                        }, Arm.encOld, Arm.encNew, &.{}, .{});
                    }
                }
            },
            .dilated_conv_add, .dilated_conv_add_noprev => {
                const has_prev = ps.kind == .dilated_conv_add;
                const pso_v2 = if (has_prev) pso_conv_prev else pso_conv_noprev;
                var items: [32]struct { s_len: u32, count: u32, sh: ?table.RecordedShape } = undefined;
                var n_items: usize = 0;
                for (row.shapes) |sh| {
                    items[n_items] = .{ .s_len = sh.n_dim, .count = sh.count, .sh = sh };
                    n_items += 1;
                }
                // Compare contract max boundary (S=64) even though served rows stop at S=12.
                items[n_items] = .{ .s_len = ple.CONV_MAX_S, .count = 0, .sh = null };
                n_items += 1;

                for (items[0..n_items], 0..) |item, si| {
                    const s_len: u32 = item.s_len;
                    const s_i: i32 = @intCast(s_len);
                    try arena.reset();
                    const prev_opt: ?qs.Tensor = if (has_prev) try arena.allocTensor(&.{ 1, @intCast(ple.STATE_LEN), @intCast(ple.SUPPORTED_K) }, .bfloat16) else null;
                    const gvn = try arena.allocTensor(&.{ 1, s_i, @intCast(ple.SUPPORTED_K) }, .bfloat16);
                    const gv = try arena.allocTensor(&.{ 1, s_i, @intCast(ple.SUPPORTED_K) }, .bfloat16);
                    const stream_in = try arena.allocTensor(&.{ 1, s_i, @intCast(ple.SUPPORTED_K) }, .bfloat16);
                    const conv_w = try arena.allocTensor(&.{ @intCast(ple.SUPPORTED_K), @intCast(ple.K_SIZE) }, .bfloat16);
                    const out1 = try allocGuardedTensor(arena, &.{ 1, s_i, @intCast(ple.SUPPORTED_K) }, .bfloat16, false);
                    const ns1 = try allocGuardedTensor(arena, &.{ 1, @intCast(ple.STATE_LEN), @intCast(ple.SUPPORTED_K) }, .bfloat16, false);
                    const out2 = try allocGuardedTensor(arena, &.{ 1, s_i, @intCast(ple.SUPPORTED_K) }, .bfloat16, true);
                    const ns2 = try allocGuardedTensor(arena, &.{ 1, @intCast(ple.STATE_LEN), @intCast(ple.SUPPORTED_K) }, .bfloat16, true);

                    if (prev_opt) |p_t| fillBf16(p_t.hostSlice(u16).?, 0x8600 + si, 0.7);
                    fillBf16(gvn.hostSlice(u16).?, 0x8700 + si, 0.7);
                    fillBf16(gv.hostSlice(u16).?, 0x8800 + si, 0.7);
                    fillBf16(stream_in.hostSlice(u16).?, 0x8900 + si, 0.7);
                    fillBf16(conv_w.hostSlice(u16).?, 0x8A00 + si, 0.5);

                    const prev_in = prev_opt orelse gvn;
                    const v1_ins = [_]qs.Tensor{ prev_in, gvn, gv, stream_in, conv_w };
                    const v1_outs = [_]qs.Tensor{ out1.view, ns1.view };
                    var v1 = try compileV1PleDilatedConvAdd(allocator, ctx, row, &v1_ins, &v1_outs);
                    defer v1.deinit(allocator);

                    const n_tg_x = (ple.SUPPORTED_K / 4 + ple.TG_THREADS - 1) / ple.TG_THREADS;
                    const v1_grid: [3]u32 = .{ n_tg_x * ple.TG_THREADS, @max(s_len, ple.STATE_LEN), 1 };
                    const v1_tg: [3]u32 = .{ ple.TG_THREADS, 1, 1 };
                    const v2_spec = ple.PleDilatedConvAddSpec{
                        .prev_state = prev_opt,
                        .gvn = gvn,
                        .gv = gv,
                        .stream_in = stream_in,
                        .conv_w = conv_w,
                        .out = out2.view,
                        .new_state = ns2.view,
                    };

                    try dispatchV1Custom(ctx, &v1, &v1_ins, &v1_outs, v1_grid, v1_tg);
                    const d2 = try dispatchPleConvV2(ctx, pso_v2, v2_spec);
                    if (item.sh) |sh| try assertDispatchMatchesRecorded(d2.grid, d2.tg, sh);

                    const outs = [_]harness.OutputPair{
                        .{ .name = "out", .v1 = out1, .v2 = out2 },
                        .{ .name = "new_state", .v1 = ns1, .v2 = ns2 },
                    };
                    try harness.verifyAllOutputsExact(&outs, if (has_prev) "ple_conv_prev" else "ple_conv_noprev");

                    if (has_prev and s_len == 2) {
                        try verifyPleConvAddF64Oracle(
                            prev_opt.?.hostSlice(u16).?,
                            gvn.hostSlice(u16).?,
                            gv.hostSlice(u16).?,
                            stream_in.hostSlice(u16).?,
                            conv_w.hostSlice(u16).?,
                            out2.view.hostSlice(u16).?,
                            ns2.view.hostSlice(u16).?,
                            s_len,
                        );
                        const MutCtx = struct { spec: ple.PleDilatedConvAddSpec };
                        const m_dispatch = struct {
                            fn run(c_ptr: *qs.Context, pso: qs.Pipeline, mc: MutCtx) anyerror!void {
                                _ = try dispatchPleConvV2(c_ptr, pso, mc.spec);
                            }
                        }.run;
                        const muts = [_]harness.MutantExpectation{.{
                            .patch = .{
                                .name = "ple_conv_silu_denom",
                                .site_class = .rounding,
                                .needle = "const bfloat sig_bf = bfloat(1.0f / (1.0f + metal::exp(-c_f)));",
                                .replacement = "const bfloat sig_bf = bfloat(1.0f / (2.0f + metal::exp(-c_f)));",
                            },
                            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 64 }},
                            .unchanged_outputs = &.{1},
                        }};
                        const conv_bundle = ple.pleDilatedConvAddBundle(true);
                        try harness.runGpuMutantSuite(
                            MutCtx,
                            allocator,
                            ctx,
                            "PR13-PLE-CONV",
                            conv_bundle.fn_name_z,
                            conv_bundle.msl_source.?,
                            conv_bundle.math_mode,
                            &outs,
                            &muts,
                            MutCtx{ .spec = v2_spec },
                            m_dispatch,
                        );
                    }

                    if (item.count > 0) timed_eligible += 1;
                    if (run_timing and item.count > 0) {
                        var lbl_buf: [160]u8 = undefined;
                        const lbl = std.fmt.bufPrint(&lbl_buf, "L{d}:{s}:S{d}", .{ row.record_line, row.v2_graph.?, s_len }) catch row.v2_graph.?;
                        const Arm = struct {
                            c: *qs.Context,
                            v1p: *const CompiledV1,
                            ins: []const qs.Tensor,
                            outs: []const qs.Tensor,
                            grid: [3]u32,
                            tg: [3]u32,
                            pso: qs.Pipeline,
                            spec: ple.PleDilatedConvAddSpec,
                            fn encOld(a: @This(), enc: *qs.Encoder) anyerror!void {
                                try qmlx.custom_kernel.dispatchPsoRw(a.c.dev, &a.c.pipelines, enc, a.v1p.pso, a.v1p.gen.shape_infos, a.ins, a.outs, a.grid, a.tg, null);
                            }
                            fn encNew(a: @This(), enc: *qs.Encoder) anyerror!void {
                                _ = try ple.encodePleDilatedConvAddWithPso(enc, a.pso, a.spec);
                            }
                        };
                        _ = try harness.runStandardSpeedRow(allocator, speed_gate, ctx, lbl, Arm{
                            .c = ctx, .v1p = &v1, .ins = &v1_ins, .outs = &v1_outs, .grid = v1_grid, .tg = v1_tg, .pso = pso_v2, .spec = v2_spec,
                        }, Arm.encOld, Arm.encNew, &.{}, .{});
                    }
                }
            },
            .gate_norm_conv_add_v2, .gate_norm_conv_add_v2_write => {
                const has_write = ps.kind == .gate_norm_conv_add_v2_write;
                const pso_v2 = if (has_write) pso_v2_wr else pso_v2_nw;

                var test_lens: [12]struct { s_len: u32, count: u32, sh: ?table.RecordedShape } = undefined;
                var n_lens: usize = 0;
                test_lens[n_lens] = .{ .s_len = ple.V2_MIN_S, .count = 0, .sh = null };
                n_lens += 1;
                if (has_write) {
                    // Multi-block S=128 (>= 96) exercises the 3-slot rolling window & warmup shift.
                    test_lens[n_lens] = .{ .s_len = 128, .count = 0, .sh = null };
                    n_lens += 1;
                }
                for (row.shapes) |sh| {
                    test_lens[n_lens] = .{ .s_len = sh.n_dim, .count = sh.count, .sh = sh };
                    n_lens += 1;
                }
                if (!has_write) {
                    // Compare contract max boundary (S=32768).
                    test_lens[n_lens] = .{ .s_len = ple.V2_MAX_S, .count = 0, .sh = null };
                    n_lens += 1;
                }

                for (test_lens[0..n_lens], 0..) |item, si| {
                    const s_len = item.s_len;
                    const s_i: i32 = @intCast(s_len);

                    const needs_big = s_len > 2048;
                    const big_bytes: usize = if (s_len > 20000) 2560 * 1024 * 1024 else 1600 * 1024 * 1024;
                    var big_arena: ?qs.Arena = if (needs_big) try ctx.createArena(big_bytes) else null;
                    defer if (big_arena) |*ba| ba.deinit();
                    const cur_arena: *qs.Arena = if (big_arena) |*ba| ba else arena;
                    if (!needs_big) try cur_arena.reset();

                    const j_out = try cur_arena.allocTensor(&.{ 1, s_i, @intCast(ple.JOINED_COLS) }, .bfloat16);
                    const stream_in = try cur_arena.allocTensor(&.{ 1, s_i, @intCast(ple.SUPPORTED_K) }, .bfloat16);
                    const nk = try cur_arena.allocTensor(&.{@intCast(ple.SUPPORTED_K)}, .bfloat16);
                    const nq = try cur_arena.allocTensor(&.{@intCast(ple.SUPPORTED_K)}, .bfloat16);
                    const nc = try cur_arena.allocTensor(&.{@intCast(ple.SUPPORTED_K)}, .bfloat16);
                    const conv_w = try cur_arena.allocTensor(&.{ @intCast(ple.SUPPORTED_K), @intCast(ple.K_SIZE) }, .bfloat16);
                    const po_opt: ?qs.Tensor = if (has_write) try cur_arena.allocTensor(&.{ 1, s_i, @intCast(ple.SUPPORTED_HIDDEN) }, .bfloat16) else null;
                    const pi_opt: ?qs.Tensor = if (has_write) try cur_arena.allocTensor(&.{ 1, s_i, @intCast(ple.SUPPORTED_HC) }, .bfloat16) else null;
                    const out1 = try allocGuardedTensor(cur_arena, &.{ 1, s_i, @intCast(ple.SUPPORTED_K) }, .bfloat16, false);
                    const ns1 = try allocGuardedTensor(cur_arena, &.{ 1, @intCast(ple.STATE_LEN), @intCast(ple.SUPPORTED_K) }, .bfloat16, false);
                    const out2 = try allocGuardedTensor(cur_arena, &.{ 1, s_i, @intCast(ple.SUPPORTED_K) }, .bfloat16, true);
                    const ns2 = try allocGuardedTensor(cur_arena, &.{ 1, @intCast(ple.STATE_LEN), @intCast(ple.SUPPORTED_K) }, .bfloat16, true);

                    fillBf16(j_out.hostSlice(u16).?, 0x9100 + si, 0.8);
                    fillBf16(stream_in.hostSlice(u16).?, 0x9200 + si, 0.8);
                    fillBf16(nk.hostSlice(u16).?, 0x9300 + si, 1.1);
                    fillBf16(nq.hostSlice(u16).?, 0x9400 + si, 1.1);
                    fillBf16(nc.hostSlice(u16).?, 0x9500 + si, 1.1);
                    fillBf16(conv_w.hostSlice(u16).?, 0x9600 + si, 0.5);
                    if (po_opt) |po| fillBf16(po.hostSlice(u16).?, 0x9700 + si, 0.7);
                    if (pi_opt) |pi| fillBf16(pi.hostSlice(u16).?, 0x9800 + si, 0.6);

                    const v1_ins_nw = [_]qs.Tensor{ stream_in, j_out, stream_in, nk, nq, nc, conv_w };
                    const v1_ins_wr = [_]qs.Tensor{ stream_in, j_out, stream_in, nk, nq, nc, conv_w, po_opt orelse stream_in, pi_opt orelse stream_in };
                    const v1_ins: []const qs.Tensor = if (has_write) &v1_ins_wr else &v1_ins_nw;
                    const v1_outs = [_]qs.Tensor{ out1.view, ns1.view };
                    var v1 = try compileV1PleV2(allocator, ctx, row, has_write, false, v1_ins, &v1_outs);
                    defer v1.deinit(allocator);

                    const n_blk = (s_len + ple.T_TILE * ple.DILATION - 1) / (ple.T_TILE * ple.DILATION);
                    const v1_grid: [3]u32 = .{ ple.SUPPORTED_HC * ple.TG_THREADS, ple.DILATION * n_blk, 1 };
                    const v1_tg: [3]u32 = .{ ple.TG_THREADS, 1, 1 };
                    const v2_spec = ple.PleGateNormConvAddV2Spec{
                        .j_out = j_out,
                        .stream_in = stream_in,
                        .norm_key = nk,
                        .norm_query = nq,
                        .norm_conv = nc,
                        .conv_w = conv_w,
                        .prev_out = po_opt,
                        .prev_inj = pi_opt,
                        .out = out2.view,
                        .new_state = ns2.view,
                    };

                    try dispatchV1Custom(ctx, &v1, v1_ins, &v1_outs, v1_grid, v1_tg);
                    const d2 = try dispatchPleV2(ctx, pso_v2, v2_spec);
                    if (item.sh) |sh| try assertDispatchMatchesRecorded(d2.grid, d2.tg, sh);

                    const outs = [_]harness.OutputPair{
                        .{ .name = "out", .v1 = out1, .v2 = out2 },
                        .{ .name = "new_state", .v1 = ns1, .v2 = ns2 },
                    };
                    try harness.verifyAllOutputsExact(&outs, if (has_write) "ple_v2_write" else "ple_v2");

                    if (has_write and s_len == 128) {
                        const MutCtx = struct { spec: ple.PleGateNormConvAddV2Spec };
                        const m_dispatch = struct {
                            fn run(c_ptr: *qs.Context, pso: qs.Pipeline, mc: MutCtx) anyerror!void {
                                _ = try dispatchPleV2(c_ptr, pso, mc.spec);
                            }
                        }.run;
                        const muts = [_]harness.MutantExpectation{
                            .{
                                .patch = .{
                                    .name = "ple_v2_gate_sign",
                                    .site_class = .sign_or_scale,
                                    .needle = "gv0[r] = bfloat(g_sig * float(v0[r]));",
                                    .replacement = "gv0[r] = bfloat(-g_sig * float(v0[r]));",
                                },
                                .killed_outputs = &.{
                                    .{ .output_idx = 0, .min_kills = 64 },
                                    .{ .output_idx = 1, .min_kills = 64 },
                                },
                            },
                            .{
                                .patch = .{
                                    .name = "ple_v2_window_slot_swap",
                                    .site_class = .indexing,
                                    .needle = "acc0[0] = metal::fma(float(win0_1[0]), cw0_0[1], acc0[0]);",
                                    .replacement = "acc0[0] = metal::fma(float(win0_2[0]), cw0_0[1], acc0[0]);",
                                },
                                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 64 }},
                                .unchanged_outputs = &.{1},
                            },
                        };
                        const v2_bundle = ple.pleGateNormConvAddV2Bundle(true);
                        try harness.runGpuMutantSuite(
                            MutCtx,
                            allocator,
                            ctx,
                            "PR13-PLE-V2",
                            v2_bundle.fn_name_z,
                            v2_bundle.msl_source.?,
                            v2_bundle.math_mode,
                            &outs,
                            &muts,
                            MutCtx{ .spec = v2_spec },
                            m_dispatch,
                        );
                    }

                    if (item.count > 0) timed_eligible += 1;
                    if (run_timing and item.count > 0) {
                        var lbl_buf: [160]u8 = undefined;
                        const lbl = std.fmt.bufPrint(&lbl_buf, "L{d}:{s}:S{d}", .{ row.record_line, row.v2_graph.?, s_len }) catch row.v2_graph.?;
                        const Arm = struct {
                            c: *qs.Context,
                            v1p: *const CompiledV1,
                            ins: []const qs.Tensor,
                            outs: []const qs.Tensor,
                            grid: [3]u32,
                            tg: [3]u32,
                            pso: qs.Pipeline,
                            spec: ple.PleGateNormConvAddV2Spec,
                            fn encOld(a: @This(), enc: *qs.Encoder) anyerror!void {
                                try qmlx.custom_kernel.dispatchPsoRw(a.c.dev, &a.c.pipelines, enc, a.v1p.pso, a.v1p.gen.shape_infos, a.ins, a.outs, a.grid, a.tg, null);
                            }
                            fn encNew(a: @This(), enc: *qs.Encoder) anyerror!void {
                                _ = try ple.encodePleGateNormConvAddV2WithPso(enc, a.pso, a.spec);
                            }
                        };
                        _ = try harness.runStandardSpeedRow(allocator, speed_gate, ctx, lbl, Arm{
                            .c = ctx, .v1p = &v1, .ins = v1_ins, .outs = &v1_outs, .grid = v1_grid, .tg = v1_tg, .pso = pso_v2, .spec = v2_spec,
                        }, Arm.encOld, Arm.encNew, &.{}, .{});
                    }
                }

                // Continuation-chunk (`prev_state != null`, `has_prev == 1`) 0-ULP parity vs v1 `HAS_PREV=1`,
                // NaN propagation through `prev_state`, GPU mutant dropping `has_prev`, and 2-chunk invariance.
                for ([_]u32{ ple.V2_MIN_S, 64, 96, 128 }, 0..) |s_len, pi| {
                    try arena.reset();
                    const s_i: i32 = @intCast(s_len);
                    const prev_st = try arena.allocTensor(&.{ 1, @intCast(ple.STATE_LEN), @intCast(ple.SUPPORTED_K) }, .bfloat16);
                    const j_out = try arena.allocTensor(&.{ 1, s_i, @intCast(ple.JOINED_COLS) }, .bfloat16);
                    const stream_in = try arena.allocTensor(&.{ 1, s_i, @intCast(ple.SUPPORTED_K) }, .bfloat16);
                    const nk = try arena.allocTensor(&.{@intCast(ple.SUPPORTED_K)}, .bfloat16);
                    const nq = try arena.allocTensor(&.{@intCast(ple.SUPPORTED_K)}, .bfloat16);
                    const nc = try arena.allocTensor(&.{@intCast(ple.SUPPORTED_K)}, .bfloat16);
                    const conv_w = try arena.allocTensor(&.{ @intCast(ple.SUPPORTED_K), @intCast(ple.K_SIZE) }, .bfloat16);
                    const po_opt: ?qs.Tensor = if (has_write) try arena.allocTensor(&.{ 1, s_i, @intCast(ple.SUPPORTED_HIDDEN) }, .bfloat16) else null;
                    const pi_opt: ?qs.Tensor = if (has_write) try arena.allocTensor(&.{ 1, s_i, @intCast(ple.SUPPORTED_HC) }, .bfloat16) else null;
                    const out1 = try allocGuardedTensor(arena, &.{ 1, s_i, @intCast(ple.SUPPORTED_K) }, .bfloat16, false);
                    const ns1 = try allocGuardedTensor(arena, &.{ 1, @intCast(ple.STATE_LEN), @intCast(ple.SUPPORTED_K) }, .bfloat16, false);
                    const out2 = try allocGuardedTensor(arena, &.{ 1, s_i, @intCast(ple.SUPPORTED_K) }, .bfloat16, true);
                    const ns2 = try allocGuardedTensor(arena, &.{ 1, @intCast(ple.STATE_LEN), @intCast(ple.SUPPORTED_K) }, .bfloat16, true);

                    fillBf16(prev_st.hostSlice(u16).?, 0xB100 + pi, 0.9);
                    fillBf16(j_out.hostSlice(u16).?, 0xB200 + pi, 0.8);
                    fillBf16(stream_in.hostSlice(u16).?, 0xB300 + pi, 0.8);
                    fillBf16(nk.hostSlice(u16).?, 0xB400 + pi, 1.1);
                    fillBf16(nq.hostSlice(u16).?, 0xB500 + pi, 1.1);
                    fillBf16(nc.hostSlice(u16).?, 0xB600 + pi, 1.1);
                    fillBf16(conv_w.hostSlice(u16).?, 0xB700 + pi, 0.5);
                    if (po_opt) |po| fillBf16(po.hostSlice(u16).?, 0xB800 + pi, 0.7);
                    if (pi_opt) |pij| fillBf16(pij.hostSlice(u16).?, 0xB900 + pi, 0.6);
                    // Inject quiet NaN in `prev_state` at S=64 to prove NaN propagates through `prev_state` taps.
                    if (s_len == 64) prev_st.hostSlice(u16).?[0] = 0x7FC0;

                    const v1_ins_nw = [_]qs.Tensor{ prev_st, j_out, stream_in, nk, nq, nc, conv_w };
                    const v1_ins_wr = [_]qs.Tensor{ prev_st, j_out, stream_in, nk, nq, nc, conv_w, po_opt orelse stream_in, pi_opt orelse stream_in };
                    const v1_ins: []const qs.Tensor = if (has_write) &v1_ins_wr else &v1_ins_nw;
                    const v1_outs = [_]qs.Tensor{ out1.view, ns1.view };
                    var v1p = try compileV1PleV2(allocator, ctx, row, has_write, true, v1_ins, &v1_outs);
                    defer v1p.deinit(allocator);

                    const n_blk = (s_len + ple.T_TILE * ple.DILATION - 1) / (ple.T_TILE * ple.DILATION);
                    const v1_grid: [3]u32 = .{ ple.SUPPORTED_HC * ple.TG_THREADS, ple.DILATION * n_blk, 1 };
                    const v1_tg: [3]u32 = .{ ple.TG_THREADS, 1, 1 };
                    const v2_spec = ple.PleGateNormConvAddV2Spec{
                        .j_out = j_out,
                        .stream_in = stream_in,
                        .norm_key = nk,
                        .norm_query = nq,
                        .norm_conv = nc,
                        .conv_w = conv_w,
                        .prev_state = prev_st,
                        .prev_out = po_opt,
                        .prev_inj = pi_opt,
                        .out = out2.view,
                        .new_state = ns2.view,
                    };

                    try dispatchV1Custom(ctx, &v1p, v1_ins, &v1_outs, v1_grid, v1_tg);
                    _ = try dispatchPleV2(ctx, pso_v2, v2_spec);

                    const outs = [_]harness.OutputPair{
                        .{ .name = "out", .v1 = out1, .v2 = out2 },
                        .{ .name = "new_state", .v1 = ns1, .v2 = ns2 },
                    };
                    try harness.verifyAllOutputsExact(&outs, if (has_write) "ple_v2_write_prev" else "ple_v2_prev");
                    if (s_len == 64) {
                        const out_bits = out2.view.hostSlice(u16).?[0];
                        try std.testing.expect((out_bits & 0x7FFF) > 0x7F80);
                    }

                    if (has_write and s_len == 128) {
                        const MutCtx = struct { spec: ple.PleGateNormConvAddV2Spec };
                        const m_dispatch = struct {
                            fn run(c_ptr: *qs.Context, pso: qs.Pipeline, mc: MutCtx) anyerror!void {
                                _ = try dispatchPleV2(c_ptr, pso, mc.spec);
                            }
                        }.run;
                        const muts = [_]harness.MutantExpectation{
                            .{
                                .patch = .{
                                    .name = "ple_v2_drop_prev_state",
                                    .site_class = .bounds,
                                    .needle = "if (p.qs__op_has_prev != 0u) {",
                                    .replacement = "if (false) {",
                                },
                                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 64 }},
                                .unchanged_outputs = &.{1},
                            },
                        };
                        const v2_bundle = ple.pleGateNormConvAddV2Bundle(true);
                        try harness.runGpuMutantSuite(
                            MutCtx,
                            allocator,
                            ctx,
                            "PR13-PLE-V2-PREV",
                            v2_bundle.fn_name_z,
                            v2_bundle.msl_source.?,
                            v2_bundle.math_mode,
                            &outs,
                            &muts,
                            MutCtx{ .spec = v2_spec },
                            m_dispatch,
                        );
                    }
                }

                // 0-ULP monolithic vs 2-chunk invariance across aligned and unaligned cuts.
                for ([_]struct { s0: u32, s1: u32 }{
                    .{ .s0 = 128, .s1 = 128 },
                    .{ .s0 = 100, .s1 = 156 },
                    .{ .s0 = 64, .s1 = 65 },
                    .{ .s0 = ple.V2_MIN_S, .s1 = 119 },
                }, 0..) |cut, ci| {
                    try arena.reset();
                    const s_tot = cut.s0 + cut.s1;
                    const s_tot_i: i32 = @intCast(s_tot);

                    const j_all = try arena.allocTensor(&.{ s_tot_i, @intCast(ple.JOINED_COLS) }, .bfloat16);
                    const st_all = try arena.allocTensor(&.{ s_tot_i, @intCast(ple.SUPPORTED_K) }, .bfloat16);
                    const nk = try arena.allocTensor(&.{@intCast(ple.SUPPORTED_K)}, .bfloat16);
                    const nq = try arena.allocTensor(&.{@intCast(ple.SUPPORTED_K)}, .bfloat16);
                    const nc = try arena.allocTensor(&.{@intCast(ple.SUPPORTED_K)}, .bfloat16);
                    const cw = try arena.allocTensor(&.{ @intCast(ple.SUPPORTED_K), @intCast(ple.K_SIZE) }, .bfloat16);
                    const po_all: ?qs.Tensor = if (has_write) try arena.allocTensor(&.{ s_tot_i, @intCast(ple.SUPPORTED_HIDDEN) }, .bfloat16) else null;
                    const pi_all: ?qs.Tensor = if (has_write) try arena.allocTensor(&.{ s_tot_i, @intCast(ple.SUPPORTED_HC) }, .bfloat16) else null;
                    const out_mono = try allocGuardedTensor(arena, &.{ s_tot_i, @intCast(ple.SUPPORTED_K) }, .bfloat16, false);
                    const ns_mono = try allocGuardedTensor(arena, &.{ 1, @intCast(ple.STATE_LEN), @intCast(ple.SUPPORTED_K) }, .bfloat16, false);
                    const out_chk = try allocGuardedTensor(arena, &.{ s_tot_i, @intCast(ple.SUPPORTED_K) }, .bfloat16, true);
                    const ns_mid = try arena.allocTensor(&.{ 1, @intCast(ple.STATE_LEN), @intCast(ple.SUPPORTED_K) }, .bfloat16);
                    const ns_chk = try allocGuardedTensor(arena, &.{ 1, @intCast(ple.STATE_LEN), @intCast(ple.SUPPORTED_K) }, .bfloat16, true);

                    fillBf16(j_all.hostSlice(u16).?, 0xC100 + ci, 0.8);
                    fillBf16(st_all.hostSlice(u16).?, 0xC200 + ci, 0.8);
                    fillBf16(nk.hostSlice(u16).?, 0xC300 + ci, 1.1);
                    fillBf16(nq.hostSlice(u16).?, 0xC400 + ci, 1.1);
                    fillBf16(nc.hostSlice(u16).?, 0xC500 + ci, 1.1);
                    fillBf16(cw.hostSlice(u16).?, 0xC600 + ci, 0.5);
                    if (po_all) |po| fillBf16(po.hostSlice(u16).?, 0xC700 + ci, 0.7);
                    if (pi_all) |pij| fillBf16(pij.hostSlice(u16).?, 0xC800 + ci, 0.6);

                    _ = try dispatchPleV2(ctx, pso_v2, .{
                        .j_out = j_all,
                        .stream_in = st_all,
                        .norm_key = nk,
                        .norm_query = nq,
                        .norm_conv = nc,
                        .conv_w = cw,
                        .prev_state = null,
                        .prev_out = po_all,
                        .prev_inj = pi_all,
                        .out = out_mono.view,
                        .new_state = ns_mono.view,
                    });

                    _ = try dispatchPleV2(ctx, pso_v2, .{
                        .j_out = try j_all.sliceDim0(0, cut.s0),
                        .stream_in = try st_all.sliceDim0(0, cut.s0),
                        .norm_key = nk,
                        .norm_query = nq,
                        .norm_conv = nc,
                        .conv_w = cw,
                        .prev_state = null,
                        .prev_out = if (po_all) |po| try po.sliceDim0(0, cut.s0) else null,
                        .prev_inj = if (pi_all) |pij| try pij.sliceDim0(0, cut.s0) else null,
                        .out = try out_chk.view.sliceDim0(0, cut.s0),
                        .new_state = ns_mid,
                    });
                    _ = try dispatchPleV2(ctx, pso_v2, .{
                        .j_out = try j_all.sliceDim0(cut.s0, cut.s1),
                        .stream_in = try st_all.sliceDim0(cut.s0, cut.s1),
                        .norm_key = nk,
                        .norm_query = nq,
                        .norm_conv = nc,
                        .conv_w = cw,
                        .prev_state = ns_mid,
                        .prev_out = if (po_all) |po| try po.sliceDim0(cut.s0, cut.s1) else null,
                        .prev_inj = if (pi_all) |pij| try pij.sliceDim0(cut.s0, cut.s1) else null,
                        .out = try out_chk.view.sliceDim0(cut.s0, cut.s1),
                        .new_state = ns_chk.view,
                    });

                    const chunk_outs = [_]harness.OutputPair{
                        .{ .name = "chunk_out", .v1 = out_mono, .v2 = out_chk },
                        .{ .name = "chunk_new_state", .v1 = ns_mono, .v2 = ns_chk },
                    };
                    try harness.verifyAllOutputsExact(&chunk_outs, if (has_write) "ple_v2_write_chunk" else "ple_v2_chunk");
                }
            },
        }
    }
    try std.testing.expectEqual(@as(usize, 5), rows_found);
    return timed_eligible;
}

pub fn runPr13AttnPleVerification(run_timing: bool) !void {
    if (run_timing) try harness.initSpeedGate();
    var speed_done = false;
    defer if (run_timing and !speed_done) harness.unwindSpeedGate();

    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(256 * 1024 * 1024);
    defer arena.deinit();

    var speed_gate: harness.SpeedGate = .{};
    // Run the kit-free PLE family first so missing -Dv1-kit does not block PLE verification.
    const ple_visited = try verifyPleFamily(allocator, &ctx, &arena, run_timing, &speed_gate);
    std.debug.print("[PR13-PLE] PASS (5/5 served rows L103/L110/L296/L311/L753 + M/S max boundaries + S=128 window mutant)\n", .{});
    const qk_visited = try verifyQk256Family(allocator, &ctx, &arena, run_timing, &speed_gate);
    std.debug.print("[PR13-QK256] PASS (3/3 served rows L123/L243/L242 0-ULP + f64 oracle + GPU mutant)\n", .{});

    const EXPECTED_PR13_TIMED_ROWS: usize = comptime blk: {
        @setEvalBranchQuota(200_000);
        var n: usize = 0;
        for (table.ROWS) |row| {
            if (row.family == .ple_layer2) {
                for (row.shapes) |sh| {
                    if (sh.count > 0) n += 1;
                }
            } else if (row.family == .qsa_qk_norm_rope_256) {
                n += row.shapes.len;
            }
        }
        break :blk n;
    };
    try harness.expectVisitedShapes(EXPECTED_PR13_TIMED_ROWS, ple_visited + qk_visited);

    if (run_timing) {
        try speed_gate.finish(EXPECTED_PR13_TIMED_ROWS, "PR13-ATTN-PLE");
        try harness.doneSpeedGate();
        speed_done = true;
    }
}
