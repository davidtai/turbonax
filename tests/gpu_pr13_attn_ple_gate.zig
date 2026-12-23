// SPDX-License-Identifier: Apache-2.0
//! Served-Dispatch Per-Row Verification & 1-Process A/B/B/A Gate for PR #13:
//!   1. `mlxserve_qk_norm_rope_256` (`qsa_qk_norm_rope_256_bf16`): L123 (S=1), L243 (S=8), L242 (S=32)
//!      (SHA-256 verified pinned kit source, 0-ULP parity, f64 oracle, GPU mutant, A/B/B/A).
//!   2. `tnx_qsa_pool_norm_rope_quant` (`qsa_pool_norm_rope_quant_bf16`, `QSA_KERNEL == 36`):
//!      contiguous + strided `full_k`, `rope_dims in {0, 64}`, `n_new in {1, 4, 5, 16, 8192}`,
//!      `nb_cached in {0, 1, 137, 513}`, 0-ULP parity, f64 oracle, GPU mutant, A/B/B/A.
//!   3. PLE Layer-2 (`turbonax_hc.ple`): all 5 served rows (`L103` `ple_gate_norm_joined_bf16`,
//!      `L110` `ple_dilated_conv_add_bf16`, `L296` `ple_dilated_conv_add_noprev_bf16`,
//!      `L311` `ple_gate_norm_conv_add_v2_write_bf16`, `L753` `ple_gate_norm_conv_add_v2_bf16`),
//!      all recorded shapes + contract boundary shapes, 0-ULP parity, f64 oracles, 3 GPU mutants, A/B/B/A.

const std = @import("std");
const qs = @import("quicksilver");
const qsa = @import("turbonax_qsa");
const hc = @import("turbonax_hc");
const table = @import("generated_served_dispatch_table.zig");
const harness = @import("gpu_gate_harness.zig");

const qk256 = qsa.qk_norm_rope_256;
const qpool = qsa.pool_norm_rope_quant;
const ple = hc.ple;

const allocGuardedTensor = harness.allocGuardedTensor;
const f32ToBf16Bits = harness.f32ToBf16Bits;
const bf16BitsToF32 = harness.bf16BitsToF32;
const splitmix64 = harness.splitmix64;
const medianUs = harness.medianUs;

const ABBA_WARMUP = harness.ABBA_WARMUP;
const ABBA_ROUNDS = harness.ABBA_ROUNDS;
const ABBA_ITERS_PER_ROUND = harness.ABBA_ITERS_PER_ROUND;
const ABBA_CALLS_PER_ARM = harness.ABBA_CALLS_PER_ARM;

const v1_qk256_src = @embedFile("v1_qk_norm_rope_256_metal");
const v1_kit_digests_txt = @embedFile("v1_kit_digests_txt");
const v1_qsa_src = @embedFile("v1_qsa_metal");
const v1_ple_src = @embedFile("v1_ple_metal");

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
    gen: qs.custom_kernel.GeneratedKernel,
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
    timed: bool,
) !f64 {
    var cb = try ctx.beginCommandBuffer(timed);
    var enc = try cb.beginCompute();
    try qs.custom_kernel.dispatchPsoRw(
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
    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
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
    const tmpls = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "HQ", .value = .{ .int = @intCast(qk256.HQ) } },
        .{ .name = "HK", .value = .{ .int = @intCast(qk256.HK) } },
        .{ .name = "HV", .value = .{ .int = 0 } },
        .{ .name = "S", .value = .{ .int = @intCast(seq_len) } },
        .{ .name = "RD", .value = .{ .int = @intCast(qk256.ROPE_DIMS) } },
        .{ .name = "NORM", .value = .{ .bool_ = true } },
    };
    var gen = try qs.custom_kernel.generateSource(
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
    timed: bool,
) !struct { us: f64, res: qsa.prep.DispatchResult } {
    var cb = try ctx.beginCommandBuffer(timed);
    var enc = try cb.beginCompute();
    const res = try qk256.encodeQkNormRope256WithPso(&enc, pso, spec);
    enc.end();
    const us = (try cb.commitAndWait()).elapsedMs() * 1000.0;
    return .{ .us = us, .res = res };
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
    speed_gate: *harness.SpeedGateTracker,
) !void {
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
        _ = try dispatchV1Custom(ctx, &v1, &v1_ins, &v1_outs, v1_grid, v1_tg, false);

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
        const r2 = try dispatchQk256V2(ctx, v2_pso, v2_spec, false);
        try std.testing.expectEqualStrings(row.v2_graph.?, r2.res.graph_name);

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
            var warm_us: f64 = 0.0;
            var warm_n: usize = 0;
            while (warm_us < 60_000.0 or warm_n < ABBA_WARMUP) : (warm_n += 1) {
                warm_us += try dispatchV1Custom(ctx, &v1, &v1_ins, &v1_outs, v1_grid, v1_tg, true);
                warm_us += (try dispatchQk256V2(ctx, v2_pso, v2_spec, true)).us;
            }
            var t1: [ABBA_CALLS_PER_ARM]f64 = undefined;
            var t2: [ABBA_CALLS_PER_ARM]f64 = undefined;
            var idx_s: usize = 0;
            for (0..ABBA_ROUNDS) |_| {
                for (0..ABBA_ITERS_PER_ROUND) |_| {
                    t1[idx_s] = try dispatchV1Custom(ctx, &v1, &v1_ins, &v1_outs, v1_grid, v1_tg, true);
                    t2[idx_s] = (try dispatchQk256V2(ctx, v2_pso, v2_spec, true)).us;
                    idx_s += 1;
                }
                for (0..ABBA_ITERS_PER_ROUND) |_| {
                    t2[idx_s] = (try dispatchQk256V2(ctx, v2_pso, v2_spec, true)).us;
                    t1[idx_s] = try dispatchV1Custom(ctx, &v1, &v1_ins, &v1_outs, v1_grid, v1_tg, true);
                    idx_s += 1;
                }
            }
            const m1 = medianUs(&t1);
            const m2 = medianUs(&t2);
            const calls: f64 = @floatFromInt(row.p01_cnt + row.short_cnt);
            _ = speed_gate.recordRow(row.record_line, row.base_name, row.v2_graph.?, m1, m2, calls);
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
        var v1 = try compileV1Qk256(allocator, ctx, null, .mlx_safe, @intCast(seq), &v1_ins, &v1_outs);
        defer v1.deinit(allocator);
        _ = try dispatchV1Custom(ctx, &v1, &v1_ins, &v1_outs, .{ (qk256.HQ + qk256.HK) * @as(u32, @intCast(seq)) * qk256.TG_THREADS, 1, 1 }, .{ qk256.TG_THREADS, 1, 1 }, false);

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
                _ = try dispatchQk256V2(c_ptr, pso, m.spec, false);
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
}

// =============================================================================
// 2. Family B: `tnx_qsa_pool_norm_rope_quant` (`QSA_KERNEL == 36`)
// =============================================================================

fn compileV1QsaPool(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    ins: []const qs.Tensor,
    outs: []const qs.Tensor,
) !CompiledV1 {
    const hdr = try std.mem.concat(allocator, u8, &.{ "#define QSA_HEADER_STD\n", v1_qsa_src });
    defer allocator.free(hdr);
    const body = try std.mem.concat(allocator, u8, &.{ "#define QSA_KERNEL 36\n", v1_qsa_src });
    defer allocator.free(body);

    const in_names = [_][]const u8{ "FULL_K", "KNORM", "PARAMS" };
    const out_names = [_][]const u8{ "OUT_POOL", "OUT_Q", "OUT_S" };
    const tmpls = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "KNORM_T", .value = .{ .dtype = .bfloat16 } },
    };
    var gen = try qs.custom_kernel.generateSource(
        allocator,
        .{
            .name = "tnx_qsa_pool_norm_rope_quant",
            .input_names = &in_names,
            .output_names = &out_names,
            .source = body,
            .header = hdr,
            .atomic_outputs = false,
        },
        ins,
        outs,
        &tmpls,
    );
    errdefer gen.deinit(allocator);
    const pso = try ctx.pipelines.getOrCompile(ctx.dev, gen.source, gen.fn_name_z, .mlx_safe);
    return .{ .gen = gen, .pso = pso };
}

fn dispatchQsaPoolV2(
    ctx: *qs.Context,
    pso: qs.Pipeline,
    spec: qpool.PoolNormRopeQuantSpec,
    timed: bool,
) !f64 {
    var cb = try ctx.beginCommandBuffer(timed);
    var enc = try cb.beginCompute();
    _ = try qpool.encodePoolNormRopeQuantWithPso(&enc, pso, spec);
    enc.end();
    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
}

fn verifyQsaPoolF64Oracle(
    full_k_bits: []const u16,
    fk_s1: usize,
    knorm_bits: []const u16,
    out_pool_bits: []const u16,
    out_q: []const i8,
    out_s: []const f32,
    n_new: usize,
    nb_cached: usize,
    rope_dims: u32,
    rope_theta: f64,
    eps: f64,
) !void {
    const d: usize = qpool.IDX_DIM;
    for (0..n_new) |blk| {
        var v: [d]f64 = undefined;
        for (0..d) |c| {
            var acc: f64 = 0.0;
            for (0..4) |j| {
                acc += @as(f64, bf16BitsToF32(full_k_bits[(blk * 4 + j) * fk_s1 + c]));
            }
            v[c] = acc * 0.25;
        }
        var ss: f64 = 0.0;
        for (v) |x| ss += x * x;
        const inv = 1.0 / @sqrt(ss / 128.0 + eps);
        var pre_rope: [d]f64 = undefined;
        for (0..d) |c| {
            v[c] = (v[c] * inv) * @as(f64, bf16BitsToF32(knorm_bits[c]));
            pre_rope[c] = v[c];
        }
        if (rope_dims == 64) {
            const pos: f64 = @as(f64, @floatFromInt(nb_cached + blk)) * 4.0;
            for (0..32) |lane| {
                const inv_f = std.math.exp2((-(@as(f64, @floatFromInt(2 * lane)) / 64.0)) * @log2(rope_theta));
                const ang = pos * inv_f;
                const cs = @cos(ang);
                const sn = @sin(ang);
                const r0 = v[lane] * cs - v[lane + 32] * sn;
                const r1 = v[lane] * sn + v[lane + 32] * cs;
                v[lane] = r0;
                v[lane + 32] = r1;
            }
        }
        var amax: f64 = 0.0;
        for (0..d) |c| {
            const got_p: f64 = @floatCast(bf16BitsToF32(out_pool_bits[blk * d + c]));
            const mag: f64 = if (rope_dims == 64 and c < 64)
                @abs(pre_rope[c]) + @abs(pre_rope[c ^ 32])
            else
                @abs(pre_rope[c]);
            const tol = @max(2e-3, 0.03 * mag);
            if (@abs(got_p - v[c]) > tol) return error.OracleBoundExceeded;
            amax = @max(amax, @abs(got_p));
        }
        const want_s = @max(amax, 1e-20) / 127.0;
        const got_s: f64 = @floatCast(out_s[blk]);
        if (@abs(got_s - want_s) > @max(1e-6, 1e-4 * want_s)) return error.OracleBoundExceeded;
        for (0..d) |c| {
            const deq = @as(f64, @floatFromInt(out_q[blk * d + c])) * got_s;
            const got_p: f64 = @floatCast(bf16BitsToF32(out_pool_bits[blk * d + c]));
            if (@abs(deq - got_p) > got_s + 1e-5) return error.OracleBoundExceeded;
        }
    }
}

fn verifyQsaPoolFamily(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    run_timing: bool,
    speed_gate: *harness.SpeedGateTracker,
) !void {
    const v2_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, qpool.poolNormRopeQuantBundle());
    const rope_theta: f32 = 10_000_000.0;
    const eps: f32 = 1e-6;

    const Case = struct { n_new: u32, nb_cached: u32, rope_dims: u32, s1: usize, label: []const u8 };
    const cases = [_]Case{
        .{ .n_new = 1, .nb_cached = 0, .rope_dims = 64, .s1 = 128, .label = "decode_n1_contig" },
        .{ .n_new = 5, .nb_cached = 137, .rope_dims = 64, .s1 = 192, .label = "n5_strided_rope64" },
        .{ .n_new = 4, .nb_cached = 513, .rope_dims = 0, .s1 = 128, .label = "n4_rope0" },
        .{ .n_new = 16, .nb_cached = 1, .rope_dims = 64, .s1 = 128, .label = "n16_contig" },
        .{ .n_new = qpool.MAX_N_NEW, .nb_cached = 7, .rope_dims = 64, .s1 = 128, .label = "n8192_max_boundary" },
    };

    for (cases, 0..) |cs, ci| {
        try arena.reset();
        const k_rows: usize = @as(usize, cs.n_new) * 4;
        const backing = try arena.allocTensor(&.{ 1, @intCast(k_rows), @intCast(cs.s1) }, .bfloat16);
        fillBf16(backing.hostSlice(u16).?, 0x7100 + ci, 1.5);
        var full_k = backing;
        full_k.shape[2] = @intCast(qpool.IDX_DIM);

        const knorm = try arena.allocTensor(&.{@intCast(qpool.IDX_DIM)}, .bfloat16);
        fillBf16(knorm.hostSlice(u16).?, 0x7200 + ci, 1.25);

        const params_t = try arena.allocTensor(&.{5}, .int32);
        const ps = params_t.hostSlice(i32).?;
        ps[0] = @intCast(cs.n_new);
        ps[1] = @intCast(cs.rope_dims);
        ps[2] = @bitCast(rope_theta);
        ps[3] = @bitCast(eps);
        ps[4] = @intCast(cs.nb_cached);

        const n_i: i32 = @intCast(cs.n_new);
        const op1 = try allocGuardedTensor(arena, &.{ 1, n_i, @intCast(qpool.IDX_DIM) }, .bfloat16, false);
        const oq1 = try allocGuardedTensor(arena, &.{ 1, n_i, @intCast(qpool.IDX_DIM) }, .int8, false);
        const os1 = try allocGuardedTensor(arena, &.{ 1, 1, n_i }, .float32, false);
        const op2 = try allocGuardedTensor(arena, &.{ 1, n_i, @intCast(qpool.IDX_DIM) }, .bfloat16, true);
        const oq2 = try allocGuardedTensor(arena, &.{ 1, n_i, @intCast(qpool.IDX_DIM) }, .int8, true);
        const os2 = try allocGuardedTensor(arena, &.{ 1, 1, n_i }, .float32, true);

        const v1_ins = [_]qs.Tensor{ full_k, knorm, params_t };
        const v1_outs = [_]qs.Tensor{ op1.view, oq1.view, os1.view };
        var v1 = try compileV1QsaPool(allocator, ctx, &v1_ins, &v1_outs);
        defer v1.deinit(allocator);

        const v1_grid: [3]u32 = .{ ((cs.n_new + 3) / 4) * qpool.TG_THREADS, 1, 1 };
        const v1_tg: [3]u32 = .{ qpool.TG_THREADS, 1, 1 };
        _ = try dispatchV1Custom(ctx, &v1, &v1_ins, &v1_outs, v1_grid, v1_tg, false);

        const v2_spec = qpool.PoolNormRopeQuantSpec{
            .full_k = full_k,
            .knorm = knorm,
            .out_pool = op2.view,
            .out_q = oq2.view,
            .out_s = os2.view,
            .nb_cached = cs.nb_cached,
            .rope_dims = cs.rope_dims,
            .rope_theta = rope_theta,
            .eps = eps,
        };
        _ = try dispatchQsaPoolV2(ctx, v2_pso, v2_spec, false);

        const outs = [_]harness.OutputPair{
            .{ .name = "out_pool", .v1 = op1, .v2 = op2 },
            .{ .name = "out_q", .v1 = oq1, .v2 = oq2 },
            .{ .name = "out_s", .v1 = os1, .v2 = os2 },
        };
        try harness.verifyAllOutputsExact(&outs, cs.label);

        if (cs.n_new == 5) {
            try verifyQsaPoolF64Oracle(
                backing.hostSlice(u16).?,
                cs.s1,
                knorm.hostSlice(u16).?,
                op2.view.hostSlice(u16).?,
                oq2.view.hostSlice(i8).?,
                os2.view.hostSlice(f32).?,
                cs.n_new,
                cs.nb_cached,
                cs.rope_dims,
                @floatCast(rope_theta),
                @floatCast(eps),
            );
            const MutCtx = struct { spec: qpool.PoolNormRopeQuantSpec };
            const dispatch_fn = struct {
                fn run(c_ptr: *qs.Context, pso: qs.Pipeline, m: MutCtx) anyerror!void {
                    _ = try dispatchQsaPoolV2(c_ptr, pso, m.spec, false);
                }
            }.run;
            const muts = [_]harness.MutantExpectation{.{
                .patch = .{
                    .name = "qsa_pool_mean_scale_2x",
                    .site_class = .sign_or_scale,
                    .needle = "float v0 = float(bfloat(acc0 * 0.25f));",
                    .replacement = "float v0 = float(bfloat(acc0 * 0.5f));",
                },
                .killed_outputs = &.{
                    .{ .output_idx = 0, .min_kills = 64 },
                    .{ .output_idx = 1, .min_kills = 64 },
                    .{ .output_idx = 2, .min_kills = 1 },
                },
            }};
            const pool_bundle = qpool.poolNormRopeQuantBundle();
            try harness.runGpuMutantSuite(
                MutCtx,
                allocator,
                ctx,
                "PR13-QSA-POOL",
                pool_bundle.fn_name_z,
                pool_bundle.msl_source.?,
                pool_bundle.math_mode,
                &outs,
                &muts,
                MutCtx{ .spec = v2_spec },
                dispatch_fn,
            );
        }

        if (run_timing and cs.n_new == 1) {
            var warm_us: f64 = 0.0;
            var warm_n: usize = 0;
            while (warm_us < 60_000.0 or warm_n < ABBA_WARMUP) : (warm_n += 1) {
                warm_us += try dispatchV1Custom(ctx, &v1, &v1_ins, &v1_outs, v1_grid, v1_tg, true);
                warm_us += try dispatchQsaPoolV2(ctx, v2_pso, v2_spec, true);
            }
            var t1: [ABBA_CALLS_PER_ARM]f64 = undefined;
            var t2: [ABBA_CALLS_PER_ARM]f64 = undefined;
            var idx_s: usize = 0;
            for (0..ABBA_ROUNDS) |_| {
                for (0..ABBA_ITERS_PER_ROUND) |_| {
                    t1[idx_s] = try dispatchV1Custom(ctx, &v1, &v1_ins, &v1_outs, v1_grid, v1_tg, true);
                    t2[idx_s] = try dispatchQsaPoolV2(ctx, v2_pso, v2_spec, true);
                    idx_s += 1;
                }
                for (0..ABBA_ITERS_PER_ROUND) |_| {
                    t2[idx_s] = try dispatchQsaPoolV2(ctx, v2_pso, v2_spec, true);
                    t1[idx_s] = try dispatchV1Custom(ctx, &v1, &v1_ins, &v1_outs, v1_grid, v1_tg, true);
                    idx_s += 1;
                }
            }
            const m1 = medianUs(&t1);
            const m2 = medianUs(&t2);
            _ = speed_gate.recordRow(0, "tnx_qsa_pool_norm_rope_quant", "qsa_pool_norm_rope_quant_bf16", m1, m2, 256.0);
        }
    }
}

// =============================================================================
// 3. Family C: PLE Layer-2 (`L103`, `L110`, `L296`, `L311`, `L753`)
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
    const tmpls = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "HC", .value = .{ .int = @intCast(ps.hc) } },
        .{ .name = "HIDDEN", .value = .{ .int = @intCast(ps.hidden) } },
        .{ .name = "EPS_BITS", .value = .{ .int = @intCast(ps.eps_bits) } },
    };
    var gen = try qs.custom_kernel.generateSource(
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
    const tmpls = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "C_TOT", .value = .{ .int = @intCast(ps.hc * ps.hidden) } },
        .{ .name = "STATE_LEN", .value = .{ .int = @intCast(ps.state_len) } },
        .{ .name = "K_SIZE", .value = .{ .int = @intCast(ps.k_size) } },
        .{ .name = "DILATION", .value = .{ .int = @intCast(ps.dilation) } },
    };
    var gen = try qs.custom_kernel.generateSource(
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
    ins: []const qs.Tensor,
    outs: []const qs.Tensor,
) !CompiledV1 {
    const ps = row.ple_layer2.?;
    const in_names_nw = [_][]const u8{ "prev_state", "j_out", "stream_in", "norm_key", "norm_query", "norm_conv", "conv_w" };
    const in_names_wr = [_][]const u8{ "prev_state", "j_out", "stream_in", "norm_key", "norm_query", "norm_conv", "conv_w", "prev_out", "prev_inj" };
    const out_names = [_][]const u8{ "out", "new_state" };
    const tmpls = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "HC", .value = .{ .int = @intCast(ps.hc) } },
        .{ .name = "HIDDEN", .value = .{ .int = @intCast(ps.hidden) } },
        .{ .name = "EPS_BITS", .value = .{ .int = @intCast(ps.eps_bits) } },
        .{ .name = "STATE_LEN", .value = .{ .int = @intCast(ps.state_len) } },
        .{ .name = "K_SIZE", .value = .{ .int = @intCast(ps.k_size) } },
        .{ .name = "DILATION", .value = .{ .int = @intCast(ps.dilation) } },
    };
    var gen = try qs.custom_kernel.generateSource(
        allocator,
        .{
            .name = row.base_name,
            .input_names = if (has_write) &in_names_wr else &in_names_nw,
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

fn dispatchPleGnV2(ctx: *qs.Context, pso: qs.Pipeline, spec: ple.PleGateNormJoinedSpec, timed: bool) !f64 {
    var cb = try ctx.beginCommandBuffer(timed);
    var enc = try cb.beginCompute();
    _ = try ple.encodePleGateNormJoinedWithPso(&enc, pso, spec);
    enc.end();
    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
}

fn dispatchPleConvV2(ctx: *qs.Context, pso: qs.Pipeline, spec: ple.PleDilatedConvAddSpec, timed: bool) !f64 {
    var cb = try ctx.beginCommandBuffer(timed);
    var enc = try cb.beginCompute();
    _ = try ple.encodePleDilatedConvAddWithPso(&enc, pso, spec);
    enc.end();
    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
}

fn dispatchPleV2(ctx: *qs.Context, pso: qs.Pipeline, spec: ple.PleGateNormConvAddV2Spec, timed: bool) !f64 {
    var cb = try ctx.beginCommandBuffer(timed);
    var enc = try cb.beginCompute();
    _ = try ple.encodePleGateNormConvAddV2WithPso(&enc, pso, spec);
    enc.end();
    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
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
    speed_gate: *harness.SpeedGateTracker,
) !void {
    const pso_gn = try ctx.pipelines.getOrCompileBundle(ctx.dev, ple.pleGateNormJoinedBundle());
    const pso_conv_prev = try ctx.pipelines.getOrCompileBundle(ctx.dev, ple.pleDilatedConvAddBundle(true));
    const pso_conv_noprev = try ctx.pipelines.getOrCompileBundle(ctx.dev, ple.pleDilatedConvAddBundle(false));
    const pso_v2_nw = try ctx.pipelines.getOrCompileBundle(ctx.dev, ple.pleGateNormConvAddV2Bundle(false));
    const pso_v2_wr = try ctx.pipelines.getOrCompileBundle(ctx.dev, ple.pleGateNormConvAddV2Bundle(true));

    var rows_found: usize = 0;
    for (table.ROWS) |row| {
        if (row.family != .ple_layer2) continue;
        const ps = row.ple_layer2 orelse return error.MissingPleSpec;
        try std.testing.expect(row.v2_graph != null);
        rows_found += 1;

        var w_v1_sum: f64 = 0.0;
        var w_v2_sum: f64 = 0.0;
        var w_cnt_sum: f64 = 0.0;

        switch (ps.kind) {
            .gate_norm_joined => {
                for (row.shapes, 0..) |sh, si| {
                    const m: u32 = sh.n_dim;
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

                    _ = try dispatchV1Custom(ctx, &v1, &v1_ins, &v1_outs, v1_grid, v1_tg, false);
                    _ = try dispatchPleGnV2(ctx, pso_gn, v2_spec, false);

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
                                _ = try dispatchPleGnV2(c_ptr, pso, mc.spec, false);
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

                    if (run_timing) {
                        var warm_us: f64 = 0.0;
                        var warm_n: usize = 0;
                        while (warm_us < 60_000.0 or warm_n < ABBA_WARMUP) : (warm_n += 1) {
                            warm_us += try dispatchV1Custom(ctx, &v1, &v1_ins, &v1_outs, v1_grid, v1_tg, true);
                            warm_us += try dispatchPleGnV2(ctx, pso_gn, v2_spec, true);
                        }
                        var t1: [ABBA_CALLS_PER_ARM]f64 = undefined;
                        var t2: [ABBA_CALLS_PER_ARM]f64 = undefined;
                        var idx_s: usize = 0;
                        for (0..ABBA_ROUNDS) |_| {
                            for (0..ABBA_ITERS_PER_ROUND) |_| {
                                t1[idx_s] = try dispatchV1Custom(ctx, &v1, &v1_ins, &v1_outs, v1_grid, v1_tg, true);
                                t2[idx_s] = try dispatchPleGnV2(ctx, pso_gn, v2_spec, true);
                                idx_s += 1;
                            }
                            for (0..ABBA_ITERS_PER_ROUND) |_| {
                                t2[idx_s] = try dispatchPleGnV2(ctx, pso_gn, v2_spec, true);
                                t1[idx_s] = try dispatchV1Custom(ctx, &v1, &v1_ins, &v1_outs, v1_grid, v1_tg, true);
                                idx_s += 1;
                            }
                        }
                        const cnt: f64 = @floatFromInt(sh.count);
                        w_v1_sum += medianUs(&t1) * cnt;
                        w_v2_sum += medianUs(&t2) * cnt;
                        w_cnt_sum += cnt;
                    }
                }
            },
            .dilated_conv_add, .dilated_conv_add_noprev => {
                const has_prev = ps.kind == .dilated_conv_add;
                const pso_v2 = if (has_prev) pso_conv_prev else pso_conv_noprev;
                for (row.shapes, 0..) |sh, si| {
                    const s_len: u32 = sh.n_dim;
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

                    _ = try dispatchV1Custom(ctx, &v1, &v1_ins, &v1_outs, v1_grid, v1_tg, false);
                    _ = try dispatchPleConvV2(ctx, pso_v2, v2_spec, false);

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
                                _ = try dispatchPleConvV2(c_ptr, pso, mc.spec, false);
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

                    if (run_timing) {
                        var warm_us: f64 = 0.0;
                        var warm_n: usize = 0;
                        while (warm_us < 60_000.0 or warm_n < ABBA_WARMUP) : (warm_n += 1) {
                            warm_us += try dispatchV1Custom(ctx, &v1, &v1_ins, &v1_outs, v1_grid, v1_tg, true);
                            warm_us += try dispatchPleConvV2(ctx, pso_v2, v2_spec, true);
                        }
                        var t1: [ABBA_CALLS_PER_ARM]f64 = undefined;
                        var t2: [ABBA_CALLS_PER_ARM]f64 = undefined;
                        var idx_s: usize = 0;
                        for (0..ABBA_ROUNDS) |_| {
                            for (0..ABBA_ITERS_PER_ROUND) |_| {
                                t1[idx_s] = try dispatchV1Custom(ctx, &v1, &v1_ins, &v1_outs, v1_grid, v1_tg, true);
                                t2[idx_s] = try dispatchPleConvV2(ctx, pso_v2, v2_spec, true);
                                idx_s += 1;
                            }
                            for (0..ABBA_ITERS_PER_ROUND) |_| {
                                t2[idx_s] = try dispatchPleConvV2(ctx, pso_v2, v2_spec, true);
                                t1[idx_s] = try dispatchV1Custom(ctx, &v1, &v1_ins, &v1_outs, v1_grid, v1_tg, true);
                                idx_s += 1;
                            }
                        }
                        const cnt: f64 = @floatFromInt(sh.count);
                        w_v1_sum += medianUs(&t1) * cnt;
                        w_v2_sum += medianUs(&t2) * cnt;
                        w_cnt_sum += cnt;
                    }
                }
            },
            .gate_norm_conv_add_v2, .gate_norm_conv_add_v2_write => {
                const has_write = ps.kind == .gate_norm_conv_add_v2_write;
                const pso_v2 = if (has_write) pso_v2_wr else pso_v2_nw;

                var test_lens: [8]struct { s_len: u32, count: u32 } = undefined;
                var n_lens: usize = 0;
                test_lens[n_lens] = .{ .s_len = ple.V2_MIN_S, .count = 0 };
                n_lens += 1;
                for (row.shapes) |sh| {
                    test_lens[n_lens] = .{ .s_len = sh.n_dim, .count = sh.count };
                    n_lens += 1;
                }

                for (test_lens[0..n_lens], 0..) |item, si| {
                    const s_len = item.s_len;
                    const s_i: i32 = @intCast(s_len);

                    const needs_big = s_len > 2048;
                    var big_arena: ?qs.Arena = if (needs_big) try ctx.createArena(1600 * 1024 * 1024) else null;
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
                    var v1 = try compileV1PleV2(allocator, ctx, row, has_write, v1_ins, &v1_outs);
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

                    _ = try dispatchV1Custom(ctx, &v1, v1_ins, &v1_outs, v1_grid, v1_tg, false);
                    _ = try dispatchPleV2(ctx, pso_v2, v2_spec, false);

                    const outs = [_]harness.OutputPair{
                        .{ .name = "out", .v1 = out1, .v2 = out2 },
                        .{ .name = "new_state", .v1 = ns1, .v2 = ns2 },
                    };
                    try harness.verifyAllOutputsExact(&outs, if (has_write) "ple_v2_write" else "ple_v2");

                    if (has_write and s_len == ple.V2_MIN_S) {
                        const MutCtx = struct { spec: ple.PleGateNormConvAddV2Spec };
                        const m_dispatch = struct {
                            fn run(c_ptr: *qs.Context, pso: qs.Pipeline, mc: MutCtx) anyerror!void {
                                _ = try dispatchPleV2(c_ptr, pso, mc.spec, false);
                            }
                        }.run;
                        const muts = [_]harness.MutantExpectation{.{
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
                        }};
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

                    if (run_timing and item.count > 0) {
                        var warm_us: f64 = 0.0;
                        var warm_n: usize = 0;
                        while (warm_us < 60_000.0 or warm_n < ABBA_WARMUP) : (warm_n += 1) {
                            warm_us += try dispatchV1Custom(ctx, &v1, v1_ins, &v1_outs, v1_grid, v1_tg, true);
                            warm_us += try dispatchPleV2(ctx, pso_v2, v2_spec, true);
                        }
                        var t1: [ABBA_CALLS_PER_ARM]f64 = undefined;
                        var t2: [ABBA_CALLS_PER_ARM]f64 = undefined;
                        var idx_s: usize = 0;
                        for (0..ABBA_ROUNDS) |_| {
                            for (0..ABBA_ITERS_PER_ROUND) |_| {
                                t1[idx_s] = try dispatchV1Custom(ctx, &v1, v1_ins, &v1_outs, v1_grid, v1_tg, true);
                                t2[idx_s] = try dispatchPleV2(ctx, pso_v2, v2_spec, true);
                                idx_s += 1;
                            }
                            for (0..ABBA_ITERS_PER_ROUND) |_| {
                                t2[idx_s] = try dispatchPleV2(ctx, pso_v2, v2_spec, true);
                                t1[idx_s] = try dispatchV1Custom(ctx, &v1, v1_ins, &v1_outs, v1_grid, v1_tg, true);
                                idx_s += 1;
                            }
                        }
                        const cnt: f64 = @floatFromInt(item.count);
                        w_v1_sum += medianUs(&t1) * cnt;
                        w_v2_sum += medianUs(&t2) * cnt;
                        w_cnt_sum += cnt;
                    }
                }
            },
        }

        if (run_timing and w_cnt_sum > 0.0) {
            const avg1 = w_v1_sum / w_cnt_sum;
            const avg2 = w_v2_sum / w_cnt_sum;
            _ = speed_gate.recordRow(row.record_line, row.base_name, row.v2_graph.?, avg1, avg2, w_cnt_sum);
        }
    }
    try std.testing.expectEqual(@as(usize, 5), rows_found);
}

pub fn runPr13AttnPleVerification(run_timing: bool) !void {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(256 * 1024 * 1024);
    defer arena.deinit();

    var speed_gate: harness.SpeedGateTracker = .{};
    try verifyQk256Family(allocator, &ctx, &arena, run_timing, &speed_gate);
    std.debug.print("[PR13-QK256] PASS (3/3 served rows L123/L243/L242 0-ULP + f64 oracle + GPU mutant)\n", .{});
    try verifyQsaPoolFamily(allocator, &ctx, &arena, run_timing, &speed_gate);
    std.debug.print("[PR13-QSA-POOL] PASS (5/5 cases n=1..8192 contig+strided rope=(0,64) 0-ULP + f64 oracle + GPU mutant)\n", .{});
    try verifyPleFamily(allocator, &ctx, &arena, run_timing, &speed_gate);
    std.debug.print("[PR13-PLE] PASS (5/5 served rows L103/L110/L296/L311/L753 all shapes + S=9 boundary 0-ULP + f64 oracles + 3 GPU mutants)\n", .{});

    if (run_timing) {
        try speed_gate.finish(9, "PR13-ATTN-PLE");
    }
}
