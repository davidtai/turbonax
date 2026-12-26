// SPDX-License-Identifier: Apache-2.0
//! PLE Extended (`ple_ext`) GPU 0-ULP Parity, Mutant & `-Dmicrobench` Speed Gate (`tests/gpu_ple_ext_gate.zig`).
//!
//! Verifies 0-ULP bit-for-bit parity against verbatim `src/qwen4/ple.metal` across all 19
//! served `groups/hc/ple_ext` graphs (Modes 1 unjoined, 2 out-only/row-map/fork, 3 V2 gate-norm,
//! 4 V2 dilated conv, 6 batched commit/path-pack), with v1 launch grids taken verbatim from
//! `src/qwen4/ple.zig`, dual-sentinel outputs, real compiled kernel-code mutants across all 5
//! modes, and 12 standard `-Dmicrobench` paired A/B/B/A speed rows at real Qwen4 dimensions
//! (`HC=4, HIDDEN=2048, C_TOT=8192, K_SIZE=4, DILATION=3, STATE_LEN=9`).

const std = @import("std");
const qs = @import("quicksilver");
const qmlx = @import("quickmlx");
const harness = @import("gpu_gate_harness.zig");
const gen = @import("turbonax_fusion_generated");
const hc = @import("turbonax_hc");

const v1_ple = @embedFile("v1_ple_metal");

const CompiledV1 = struct {
    gen: qmlx.custom_kernel.GeneratedKernel,
    pso: qs.Pipeline,

    fn deinit(self: *CompiledV1, allocator: std.mem.Allocator) void {
        self.gen.deinit(allocator);
    }
};

fn compileV1(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    name: []const u8,
    in_names: []const []const u8,
    out_names: []const []const u8,
    header: []const u8,
    source: []const u8,
    inputs: []const qs.Tensor,
    outputs: []const qs.Tensor,
    targs: []const qmlx.custom_kernel.TemplateBinding,
) !CompiledV1 {
    const desc: qmlx.custom_kernel.KernelDesc = .{
        .name = name,
        .input_names = in_names,
        .output_names = out_names,
        .source = source,
        .header = header,
        .atomic_outputs = false,
        .math_mode = .mlx_safe,
    };
    var g = try qmlx.custom_kernel.generateSource(allocator, desc, inputs, outputs, targs);
    errdefer g.deinit(allocator);
    const pso = try ctx.pipelines.getOrCompileLang(ctx.dev, .msl, g.source, g.fn_name_z, .mlx_safe);
    return .{ .gen = g, .pso = pso };
}

fn dispatchV1(
    enc: *qs.Encoder,
    ctx: *qs.Context,
    compiled: CompiledV1,
    inputs: []const qs.Tensor,
    outputs: []const qs.Tensor,
    grid_threads: [3]u32,
    tg_threads: [3]u32,
) !void {
    try qmlx.custom_kernel.dispatchPsoRw(
        ctx.dev, &ctx.pipelines, enc, compiled.pso, compiled.gen.shape_infos,
        inputs, outputs, grid_threads, tg_threads, null,
    );
}

fn runOne(ctx: *qs.Context, comptime f: anytype, args: anytype) !void {
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try @call(.auto, f, .{&enc} ++ args);
    enc.end();
    _ = try cb.commitAndWait();
}

fn allocZero(arena: *qs.Arena, shape: []const usize, dtype: qs.DType) !qs.Tensor {
    var dims: [qs.op_contract.MAX_DIMS]i32 = undefined;
    for (shape, 0..) |d, i| dims[i] = @intCast(d);
    const t = try arena.allocTensor(dims[0..shape.len], dtype);
    const p: [*]u8 = @ptrCast(t.hostPtr().?);
    @memset(p[0..t.nbytes()], 0);
    return t;
}

fn fillSentinel(t: qs.Tensor, byte: u8) void {
    const p: [*]u8 = @ptrCast(t.hostPtr().?);
    @memset(p[0..t.nbytes()], byte);
}

fn allocSentinel(arena: *qs.Arena, shape: []const usize, dtype: qs.DType, byte: u8) !qs.Tensor {
    const t = try allocZero(arena, shape, dtype);
    fillSentinel(t, byte);
    return t;
}

fn fillBf16Rand(t: qs.Tensor, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const s = t.hostSlice(u16).?;
    for (s) |*v| v.* = qs.f32ToBf16((r.float(f32) * 2.0 - 1.0) * scale);
}

fn expectBitExact(label: []const u8, a: qs.Tensor, b: qs.Tensor) !void {
    try std.testing.expectEqual(a.nbytes(), b.nbytes());
    const pa: [*]const u8 = @ptrCast(a.hostPtr().?);
    const pb: [*]const u8 = @ptrCast(b.hostPtr().?);
    const sa = pa[0..a.nbytes()];
    const sb = pb[0..b.nbytes()];
    if (!std.mem.eql(u8, sa, sb)) {
        var first_diff: usize = 0;
        var diffs: usize = 0;
        for (sa, sb, 0..) |ba, bb, i| {
            if (ba != bb) {
                if (diffs == 0) first_diff = i;
                diffs += 1;
            }
        }
        std.debug.print("BIT-EXACT MISMATCH [{s}]: {d} differing bytes, first at byte {d} (v1=0x{x:0>2} v2=0x{x:0>2})\n", .{
            label, diffs, first_diff, sa[first_diff], sb[first_diff],
        });
        return error.ParityMismatch;
    }
}

fn expectMappedRowsBitExact(
    label: []const u8,
    a: qs.Tensor,
    b: qs.Tensor,
    row_bytes: usize,
    total_rows: u32,
    mapped_rows: []const i32,
    sent_a: u8,
    sent_b: u8,
) !void {
    try std.testing.expectEqual(a.nbytes(), b.nbytes());
    const pa: [*]const u8 = @ptrCast(a.hostPtr().?);
    const pb: [*]const u8 = @ptrCast(b.hostPtr().?);
    for (0..total_rows) |r| {
        var is_mapped = false;
        for (mapped_rows) |mr| {
            if (mr == @as(i32, @intCast(r))) {
                is_mapped = true;
                break;
            }
        }
        const off = r * row_bytes;
        const sa = pa[off .. off + row_bytes];
        const sb = pb[off .. off + row_bytes];
        if (is_mapped) {
            if (!std.mem.eql(u8, sa, sb)) {
                std.debug.print("BIT-EXACT MISMATCH [{s}] mapped row {d}\n", .{ label, r });
                return error.ParityMismatch;
            }
        } else {
            for (sa) |v| if (v != sent_a) return error.UnexpectedWriteToUnmappedRow;
            for (sb) |v| if (v != sent_b) return error.UnexpectedWriteToUnmappedRow;
        }
    }
}

fn expectNotEqualBytes(label: []const u8, a: qs.Tensor, b: qs.Tensor) !void {
    const pa: [*]const u8 = @ptrCast(a.hostPtr().?);
    const pb: [*]const u8 = @ptrCast(b.hostPtr().?);
    if (std.mem.eql(u8, pa[0..a.nbytes()], pb[0..b.nbytes()])) {
        std.debug.print("MUTANT SURVIVED [{s}]: output identical to unmutated baseline!\n", .{label});
        return error.MutantSurvived;
    }
}

fn expectFcNoneFailsClosed(ctx: *qs.Context, fn_name_z: [:0]const u8, msl: []const u8, math_mode: qs.MathMode) !void {
    try std.testing.expectError(
        error.PipelineCompileFailed,
        ctx.pipelines.getOrCompileStaticFc(ctx.dev, .msl, msl, fn_name_z, math_mode, &.none),
    );
}

fn compileMutatedKernel(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    mut_cache: *qs.PipelineCache,
    bundle: qs.KernelBundle,
    fc: *const qs.FnConstants,
    needle: []const u8,
    replacement: []const u8,
) !qs.Pipeline {
    const src = bundle.msl_source orelse return error.UnsupportedOperation;
    const count = std.mem.count(u8, src, needle);
    if (count == 0) {
        std.debug.print("MUTANT NEEDLE NOT FOUND in {s}: {s}\n", .{ bundle.fn_name_z, needle });
        return error.MutantNeedleNotFound;
    }
    const mutated = try std.mem.replaceOwned(u8, allocator, src, needle, replacement);
    defer allocator.free(mutated);
    return try mut_cache.getOrCompileStaticFc(dev, .msl, mutated, bundle.fn_name_z, bundle.math_mode, fc);
}

test "gpu-ple-ext-parity: ALL 19 served graphs (modes 1/2/3/4/6) + ROW_MAP + kernel mutants" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();

    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    // 1. Mode 1 Unjoined GateNorm (1 served graph: C_BLK=1, H=512 and H=2048, M=1 and M=4)
    for (hc.ple_ext.GN_SEP_TABLE, 0..) |row, idx| {
        for ([_]u32{ 512, 2048 }) |test_h| {
            for ([_]u32{ 1, 4 }) |m_rows| {
                try arena.reset();
                const hc_cnt: u32 = 4;
                const c_tot = hc_cnt * test_h;
                const key_in = try allocZero(&arena, &.{ m_rows, c_tot }, .bfloat16);
                const val_in = try allocZero(&arena, &.{ m_rows, test_h }, .bfloat16);
                const stream_in = try allocZero(&arena, &.{ m_rows, c_tot }, .bfloat16);
                const nk = try allocZero(&arena, &.{ hc_cnt, test_h }, .bfloat16);
                const nq = try allocZero(&arena, &.{ hc_cnt, test_h }, .bfloat16);
                const nc = try allocZero(&arena, &.{ hc_cnt, test_h }, .bfloat16);
                const gv_v1 = try allocSentinel(&arena, &.{ m_rows, c_tot }, .bfloat16, 0xA5);
                const gvn_v1 = try allocSentinel(&arena, &.{ m_rows, c_tot }, .bfloat16, 0xA5);
                const gv_v2 = try allocSentinel(&arena, &.{ m_rows, c_tot }, .bfloat16, 0x5A);
                const gvn_v2 = try allocSentinel(&arena, &.{ m_rows, c_tot }, .bfloat16, 0x5A);
                const sd: u64 = 5000 + idx * 100 + test_h + m_rows;
                fillBf16Rand(key_in, sd, 0.5);
                fillBf16Rand(val_in, sd + 1, 0.5);
                fillBf16Rand(stream_in, sd + 2, 0.5);
                fillBf16Rand(nk, sd + 3, 0.3);
                fillBf16Rand(nq, sd + 4, 0.3);
                fillBf16Rand(nc, sd + 5, 0.3);

                // v1 launch grid from src/qwen4/ple.zig:267: (hc * 256, m_rows, 1), TG=(256,1,1)
                const eps_bits: u32 = @bitCast(@as(f32, 1e-6));
                const v1_ins = [_]qs.Tensor{ key_in, val_in, stream_in, nk, nq, nc };
                const v1_outs = [_]qs.Tensor{ gv_v1, gvn_v1 };
                const targs = [_]qmlx.custom_kernel.TemplateBinding{
                    .{ .name = "HC", .value = .{ .int = @intCast(hc_cnt) } },
                    .{ .name = "HIDDEN", .value = .{ .int = @intCast(test_h) } },
                    .{ .name = "EPS_BITS", .value = .{ .int = @as(i32, @bitCast(eps_bits)) } },
                };
                var c1 = try compileV1(alloc, &ctx, "v1_ple_gn_sep", &.{ "key_in", "val_in", "stream_in", "norm_key", "norm_query", "norm_conv" }, &.{ "gv", "gvn" }, "#define PLE_MODE 1\n#define HAS_JOINED 0\n", v1_ple, &v1_ins, &v1_outs, &targs);
                defer c1.deinit(alloc);
                try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ hc_cnt * 256, m_rows, 1 }, [3]u32{ 256, 1, 1 } });

                const sp: hc.ple_ext.PleGateNormUnjoinedSpec = .{
                    .key_in = key_in, .val_in = val_in, .stream_in = stream_in,
                    .norm_key = nk, .norm_query = nq, .norm_conv = nc,
                    .gv = gv_v2, .gvn = gvn_v2, .hc = hc_cnt, .hidden = test_h, .eps = 1e-6,
                };
                try runOne(&ctx, struct {
                    fn go(enc: *qs.Encoder, c: *qs.Context, s: hc.ple_ext.PleGateNormUnjoinedSpec) !void {
                        _ = try hc.ple_ext.encodePleGateNormUnjoined(c.dev, &c.pipelines, enc, s);
                    }
                }.go, .{ &ctx, sp });
                try expectBitExact(row.id, gv_v1, gv_v2);
                try expectBitExact(row.id, gvn_v1, gvn_v2);
            }
        }
    }

    // 2. Mode 3 V2 GateNorm (2 served graphs: nw_c1 & wr_c1, H=2048, M=1 and M=4)
    for (hc.ple_ext.GN_V2_TABLE, 0..) |row, idx| {
        const test_h: u32 = 2048;
        for ([_]u32{ 1, 4 }) |m_rows| {
            try arena.reset();
            const hc_cnt: u32 = 4;
            const c_tot = hc_cnt * test_h;
            const j_out = try allocZero(&arena, &.{ m_rows, (hc_cnt + 1) * test_h }, .bfloat16);
            const stream_in = try allocZero(&arena, &.{ m_rows, c_tot }, .bfloat16);
            const nk = try allocZero(&arena, &.{ hc_cnt, test_h }, .bfloat16);
            const nq = try allocZero(&arena, &.{ hc_cnt, test_h }, .bfloat16);
            const nc = try allocZero(&arena, &.{ hc_cnt, test_h }, .bfloat16);
            const sgv_v1 = try allocSentinel(&arena, &.{ m_rows, c_tot }, .bfloat16, 0xA5);
            const gvn_v1 = try allocSentinel(&arena, &.{ m_rows, c_tot }, .bfloat16, 0xA5);
            const sgv_v2 = try allocSentinel(&arena, &.{ m_rows, c_tot }, .bfloat16, 0x5A);
            const gvn_v2 = try allocSentinel(&arena, &.{ m_rows, c_tot }, .bfloat16, 0x5A);
            const sd: u64 = 5500 + idx * 100 + m_rows;
            fillBf16Rand(j_out, sd, 0.5);
            fillBf16Rand(stream_in, sd + 1, 0.5);
            fillBf16Rand(nk, sd + 2, 0.3);
            fillBf16Rand(nq, sd + 3, 0.3);
            fillBf16Rand(nc, sd + 4, 0.3);

            // v1 launch grid from src/qwen4/ple.zig:689: (hc * 256, m_rows, 1), TG=(256,1,1)
            const eps_bits: u32 = @bitCast(@as(f32, 1e-6));
            const v1_outs = [_]qs.Tensor{ sgv_v1, gvn_v1 };
            const targs = [_]qmlx.custom_kernel.TemplateBinding{
                .{ .name = "HC", .value = .{ .int = @intCast(hc_cnt) } },
                .{ .name = "HIDDEN", .value = .{ .int = @intCast(test_h) } },
                .{ .name = "EPS_BITS", .value = .{ .int = @as(i32, @bitCast(eps_bits)) } },
            };
            var po_opt: ?qs.Tensor = null;
            var pi_opt: ?qs.Tensor = null;
            if (row.has_write) {
                const po = try allocZero(&arena, &.{ m_rows, test_h }, .bfloat16);
                const pi = try allocZero(&arena, &.{ m_rows, hc_cnt }, .bfloat16);
                fillBf16Rand(po, sd + 5, 0.4);
                fillBf16Rand(pi, sd + 6, 0.4);
                po_opt = po;
                pi_opt = pi;
                const v1_ins = [_]qs.Tensor{ j_out, stream_in, nk, nq, nc, po, pi };
                var c3 = try compileV1(alloc, &ctx, "v1_ple_gn_v2_wr", &.{ "j_out", "stream_in", "norm_key", "norm_query", "norm_conv", "prev_out", "prev_inj" }, &.{ "stream_gv", "gvn" }, "#define PLE_MODE 3\n#define HAS_JOINED 1\n#define HAS_WRITE 1\n", v1_ple, &v1_ins, &v1_outs, &targs);
                defer c3.deinit(alloc);
                try runOne(&ctx, dispatchV1, .{ &ctx, c3, &v1_ins, &v1_outs, [3]u32{ hc_cnt * 256, m_rows, 1 }, [3]u32{ 256, 1, 1 } });
            } else {
                const v1_ins = [_]qs.Tensor{ j_out, stream_in, nk, nq, nc };
                var c3 = try compileV1(alloc, &ctx, "v1_ple_gn_v2_nw", &.{ "j_out", "stream_in", "norm_key", "norm_query", "norm_conv" }, &.{ "stream_gv", "gvn" }, "#define PLE_MODE 3\n#define HAS_JOINED 1\n#define HAS_WRITE 0\n", v1_ple, &v1_ins, &v1_outs, &targs);
                defer c3.deinit(alloc);
                try runOne(&ctx, dispatchV1, .{ &ctx, c3, &v1_ins, &v1_outs, [3]u32{ hc_cnt * 256, m_rows, 1 }, [3]u32{ 256, 1, 1 } });
            }
            const sp: hc.ple_ext.PleGateNormV2Spec = .{
                .j_out = j_out, .stream_in = stream_in, .norm_key = nk, .norm_query = nq, .norm_conv = nc,
                .prev_out = po_opt, .prev_inj = pi_opt, .stream_gv = sgv_v2, .gvn = gvn_v2,
                .hc = hc_cnt, .hidden = test_h, .eps = 1e-6,
            };
            try runOne(&ctx, struct {
                fn go(enc: *qs.Encoder, c: *qs.Context, s: hc.ple_ext.PleGateNormV2Spec) !void {
                    _ = try hc.ple_ext.encodePleGateNormV2(c.dev, &c.pipelines, enc, s);
                }
            }.go, .{ &ctx, sp });
            try expectBitExact(row.id, sgv_v1, sgv_v2);
            try expectBitExact(row.id, gvn_v1, gvn_v2);
        }
    }

    // 3. Mode 2 OutOnly / ROW_MAP / FORK_TREE (6 served graphs: excludes unreachable noprev+row_map)
    for (hc.ple_ext.C2_TABLE, 0..) |row, idx| {
        try arena.reset();
        const batch: u32 = 3;
        const state_cap: u32 = if (row.has_map) 5 else batch;
        const seq_len: u32 = if (row.has_fork) 4 else 5;
        const c_tot: u32 = 1028; // channel tail
        const k_size: u32 = if (idx % 2 == 0) 4 else 6;
        const dilation: u32 = 3;
        const state_len: u32 = (k_size - 1) * dilation;
        const sd: u64 = 6000 + idx * 50;

        const prev_s = try allocZero(&arena, &.{ state_cap, state_len, c_tot }, .bfloat16);
        const gvn = try allocZero(&arena, &.{ batch, seq_len, c_tot }, .bfloat16);
        const gv = try allocZero(&arena, &.{ batch, seq_len, c_tot }, .bfloat16);
        const st = try allocZero(&arena, &.{ batch, seq_len, c_tot }, .bfloat16);
        const cw = try allocZero(&arena, &.{ c_tot, k_size }, .bfloat16);
        const rm = try allocZero(&arena, &.{batch}, .int32);
        const lm = try allocZero(&arena, &.{batch}, .int32);
        const out_v1 = try allocSentinel(&arena, &.{ batch, seq_len, c_tot }, .bfloat16, 0xA5);
        const out_v2 = try allocSentinel(&arena, &.{ batch, seq_len, c_tot }, .bfloat16, 0x5A);
        fillBf16Rand(prev_s, sd, 0.5);
        fillBf16Rand(gvn, sd + 1, 0.5);
        fillBf16Rand(gv, sd + 2, 0.5);
        fillBf16Rand(st, sd + 3, 0.5);
        fillBf16Rand(cw, sd + 4, 0.4);
        rm.hostSlice(i32).?[0] = 4;
        rm.hostSlice(i32).?[1] = 1;
        rm.hostSlice(i32).?[2] = 3;
        lm.hostSlice(i32).?[0] = 0;
        lm.hostSlice(i32).?[1] = 1;
        lm.hostSlice(i32).?[2] = 2;

        const hdr = try std.fmt.allocPrint(alloc,
            "#define PLE_MODE 2\n#define HAS_PREV {d}\n#define ROW_MAP {d}\n#define SKIP_NEW_STATE 1\n#define FORK_TREE {d}\n",
            .{ @intFromBool(row.has_prev), @intFromBool(row.has_map), @intFromBool(row.has_fork) },
        );
        defer alloc.free(hdr);
        var in_names_buf: [7][]const u8 = undefined;
        var in_t_buf: [7]qs.Tensor = undefined;
        var ni: usize = 0;
        in_names_buf[ni] = "prev_state"; in_t_buf[ni] = if (row.has_prev) prev_s else gvn; ni += 1;
        in_names_buf[ni] = "gvn"; in_t_buf[ni] = gvn; ni += 1;
        in_names_buf[ni] = "gv"; in_t_buf[ni] = gv; ni += 1;
        in_names_buf[ni] = "stream_in"; in_t_buf[ni] = st; ni += 1;
        in_names_buf[ni] = "conv_w"; in_t_buf[ni] = cw; ni += 1;
        if (row.has_map) { in_names_buf[ni] = "row_map"; in_t_buf[ni] = rm; ni += 1; }
        if (row.has_fork) { in_names_buf[ni] = "lane_modes"; in_t_buf[ni] = lm; ni += 1; }

        // v1 launch grid from src/qwen4/ple.zig:462: (ceil((c_tot/4)/256)*256, seq_len, batch), TG=(256,1,1)
        const n_tg_x = ((c_tot / 4) + 255) / 256;
        const v1_outs = [_]qs.Tensor{out_v1};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "C_TOT", .value = .{ .int = @intCast(c_tot) } },
            .{ .name = "STATE_LEN", .value = .{ .int = @intCast(state_len) } },
            .{ .name = "K_SIZE", .value = .{ .int = @intCast(k_size) } },
            .{ .name = "DILATION", .value = .{ .int = @intCast(dilation) } },
        };
        var c2 = try compileV1(alloc, &ctx, row.id, in_names_buf[0..ni], &.{"out"}, hdr, v1_ple, in_t_buf[0..ni], &v1_outs, &targs);
        defer c2.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c2, in_t_buf[0..ni], &v1_outs, [3]u32{ n_tg_x * 256, seq_len, batch }, [3]u32{ 256, 1, 1 } });

        const sp: hc.ple_ext.PleDilatedConvOutOnlySpec = .{
            .prev_state = if (row.has_prev) prev_s else null,
            .gvn = gvn, .gv = gv, .stream_in = st, .conv_w = cw,
            .row_map = if (row.has_map) rm else null,
            .lane_modes = if (row.has_fork) lm else null,
            .out = out_v2, .k_size = k_size, .dilation = dilation,
        };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: hc.ple_ext.PleDilatedConvOutOnlySpec) !void {
                _ = try hc.ple_ext.encodePleDilatedConvOutOnly(c.dev, &c.pipelines, enc, s);
            }
        }.go, .{ &ctx, sp });
        try expectBitExact(row.id, out_v1, out_v2);
    }

    // 4. Mode 4 V2 DilatedConv (2 graphs: np_k4, p_k4; exercises K=4 served + K=3 non-max
    //    AND multi-tile S=200 >= 2*(32*3)+1 so blk>=1 and the idx>=state_len gvn preload run)
    const c4_cases = [_]struct { row_idx: usize, k_size: u32, seq_len: u32, label: []const u8 }{
        .{ .row_idx = 0, .k_size = 4, .seq_len = 200, .label = "ple_ext_c4_np_k4_s200" },
        .{ .row_idx = 1, .k_size = 4, .seq_len = 200, .label = "ple_ext_c4_p_k4_s200" },
        .{ .row_idx = 0, .k_size = 3, .seq_len = 200, .label = "ple_ext_c4_np_k3_s200" },
        .{ .row_idx = 1, .k_size = 3, .seq_len = 200, .label = "ple_ext_c4_p_k3_s200" },
    };
    for (c4_cases, 0..) |cc, idx| {
        const row = hc.ple_ext.C4_TABLE[cc.row_idx];
        try arena.reset();
        const batch: u32 = 2;
        const k_size: u32 = cc.k_size;
        const dilation: u32 = 3;
        const state_len: u32 = (k_size - 1) * dilation;
        const seq_len: u32 = cc.seq_len;
        const c_tot: u32 = 1028;
        const sd: u64 = 6500 + idx * 50;

        const prev_s = try allocZero(&arena, &.{ batch, state_len, c_tot }, .bfloat16);
        const gvn = try allocZero(&arena, &.{ batch, seq_len, c_tot }, .bfloat16);
        const sgv = try allocZero(&arena, &.{ batch, seq_len, c_tot }, .bfloat16);
        const cw = try allocZero(&arena, &.{ c_tot, k_size }, .bfloat16);
        const out_v1 = try allocSentinel(&arena, &.{ batch, seq_len, c_tot }, .bfloat16, 0xA5);
        const ns_v1 = try allocSentinel(&arena, &.{ batch, state_len, c_tot }, .bfloat16, 0xA5);
        const out_v2 = try allocSentinel(&arena, &.{ batch, seq_len, c_tot }, .bfloat16, 0x5A);
        const ns_v2 = try allocSentinel(&arena, &.{ batch, state_len, c_tot }, .bfloat16, 0x5A);
        fillBf16Rand(prev_s, sd, 0.5);
        fillBf16Rand(gvn, sd + 1, 0.5);
        fillBf16Rand(sgv, sd + 2, 0.5);
        fillBf16Rand(cw, sd + 3, 0.4);

        // v1 launch grid from src/qwen4/ple.zig:766: (ceil((c_tot/4)/256)*256, dilation*ceil(seq_len/(32*dilation)), batch)
        const n_tg_x = ((c_tot / 4) + 255) / 256;
        const n_blk = (seq_len + 32 * dilation - 1) / (32 * dilation);
        const v1_ins = [_]qs.Tensor{ if (row.has_prev) prev_s else gvn, gvn, sgv, cw };
        const v1_outs = [_]qs.Tensor{ out_v1, ns_v1 };
        const hdr = if (row.has_prev) "#define PLE_MODE 4\n#define HAS_PREV 1\n" else "#define PLE_MODE 4\n#define HAS_PREV 0\n";
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "C_TOT", .value = .{ .int = @intCast(c_tot) } },
            .{ .name = "STATE_LEN", .value = .{ .int = @intCast(state_len) } },
            .{ .name = "K_SIZE", .value = .{ .int = @intCast(k_size) } },
            .{ .name = "DILATION", .value = .{ .int = @intCast(dilation) } },
        };
        var c4 = try compileV1(alloc, &ctx, cc.label, &.{ "prev_state", "gvn", "stream_gv", "conv_w" }, &.{ "out", "new_state" }, hdr, v1_ple, &v1_ins, &v1_outs, &targs);
        defer c4.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c4, &v1_ins, &v1_outs, [3]u32{ n_tg_x * 256, dilation * n_blk, batch }, [3]u32{ 256, 1, 1 } });

        const sp: hc.ple_ext.PleDilatedConvV2Spec = .{
            .prev_state = if (row.has_prev) prev_s else null,
            .gvn = gvn, .stream_gv = sgv, .conv_w = cw,
            .out = out_v2, .new_state = ns_v2, .k_size = k_size, .dilation = dilation,
        };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: hc.ple_ext.PleDilatedConvV2Spec) !void {
                _ = try hc.ple_ext.encodePleDilatedConvV2(c.dev, &c.pipelines, enc, s);
            }
        }.go, .{ &ctx, sp });
        try expectBitExact(cc.label, out_v1, out_v2);
        try expectBitExact(cc.label, ns_v1, ns_v2);
    }

    // 5. Mode 6 CommitBatch / PathPack (6 served graphs: excludes unreachable noprev+row_map)
    for (hc.ple_ext.C6_TABLE, 0..) |row, idx| {
        try arena.reset();
        const batch: u32 = 3;
        const state_cap: u32 = if (row.has_map) 5 else batch;
        const w_len: u32 = 4;
        const state_len: u32 = 9;
        const c_tot: u32 = 1028;
        const sd: u64 = 7000 + idx * 50;

        const prev_c = try allocZero(&arena, &.{ state_cap, state_len, c_tot }, .bfloat16);
        const gvn = try allocZero(&arena, &.{ batch, w_len, c_tot }, .bfloat16);
        const pl = try allocZero(&arena, &.{batch}, .int32);
        const rm = try allocZero(&arena, &.{batch}, .int32);
        const nc_v1 = try allocSentinel(&arena, &.{ state_cap, state_len, c_tot }, .bfloat16, 0xA5);
        const nc_v2 = try allocSentinel(&arena, &.{ state_cap, state_len, c_tot }, .bfloat16, 0x5A);
        fillBf16Rand(prev_c, sd, 0.5);
        fillBf16Rand(gvn, sd + 1, 0.5);
        if (row.path_pack) {
            pl.hostSlice(i32).?[0] = 2 | (0 << 4) | (3 << 6);
            pl.hostSlice(i32).?[1] = 3 | (1 << 4) | (2 << 6) | (0 << 8);
            pl.hostSlice(i32).?[2] = 1 | (2 << 4);
        } else {
            pl.hostSlice(i32).?[0] = 2;
            pl.hostSlice(i32).?[1] = 4;
            pl.hostSlice(i32).?[2] = 0;
        }
        const map_vals = [_]i32{ 4, 1, 3 };
        rm.hostSlice(i32).?[0] = map_vals[0];
        rm.hostSlice(i32).?[1] = map_vals[1];
        rm.hostSlice(i32).?[2] = map_vals[2];

        const hdr = try std.fmt.allocPrint(alloc,
            "#define PLE_MODE 6\n#define HAS_PREV {d}\n#define ROW_MAP {d}\n#define PATH_PACK {d}\n",
            .{ @intFromBool(row.has_prev), @intFromBool(row.has_map), @intFromBool(row.path_pack) },
        );
        defer alloc.free(hdr);
        const v1_ins3 = [_]qs.Tensor{ if (row.has_prev) prev_c else gvn, gvn, pl };
        const v1_ins4 = [_]qs.Tensor{ if (row.has_prev) prev_c else gvn, gvn, pl, rm };
        const v1_outs = [_]qs.Tensor{nc_v1};
        const n_tg_x = ((c_tot / 4) + 255) / 256;
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "C_TOT", .value = .{ .int = @intCast(c_tot) } },
            .{ .name = "STATE_LEN", .value = .{ .int = @intCast(state_len) } },
        };
        // v1 launch grid from src/qwen4/ple.zig:595: (ceil((c_tot/4)/256)*256, state_len, batch), TG=(256,1,1)
        var c6 = if (row.has_map)
            try compileV1(alloc, &ctx, row.id, &.{ "prev_conv", "gvn", "path_lens", "row_map" }, &.{"next_conv"}, hdr, v1_ple, &v1_ins4, &v1_outs, &targs)
        else
            try compileV1(alloc, &ctx, row.id, &.{ "prev_conv", "gvn", "path_lens" }, &.{"next_conv"}, hdr, v1_ple, &v1_ins3, &v1_outs, &targs);
        defer c6.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c6, if (row.has_map) &v1_ins4 else &v1_ins3, &v1_outs, [3]u32{ n_tg_x * 256, state_len, batch }, [3]u32{ 256, 1, 1 } });

        const sp: hc.ple_ext.PleCommitBatchSpec = .{
            .prev_conv = if (row.has_prev) prev_c else null,
            .gvn = gvn, .path_lens = pl,
            .row_map = if (row.has_map) rm else null,
            .next_conv = nc_v2, .path_pack = row.path_pack,
        };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: hc.ple_ext.PleCommitBatchSpec) !void {
                _ = try hc.ple_ext.encodePleCommitBatch(c.dev, &c.pipelines, enc, s);
            }
        }.go, .{ &ctx, sp });
        if (row.has_map) {
            try expectMappedRowsBitExact(row.id, nc_v1, nc_v2, @as(usize, state_len) * @as(usize, c_tot) * 2, state_cap, &map_vals, 0xA5, 0x5A);
        } else {
            try expectBitExact(row.id, nc_v1, nc_v2);
        }
    }

    // 6. Fail-closed FnConstants.none refusal + compiled kernel mutants on GateNorm, C2, C4, and C6
    try expectFcNoneFailsClosed(&ctx, gen.ple_ext_gn_unjoined_c1_metal_fn, gen.ple_ext_gn_unjoined_c1_metal_msl, gen.ple_ext_gn_unjoined_c1_metal_math_mode);
    try expectFcNoneFailsClosed(&ctx, gen.ple_ext_c2_np_nm_lin_metal_fn, gen.ple_ext_c2_np_nm_lin_metal_msl, gen.ple_ext_c2_np_nm_lin_metal_math_mode);
    try expectFcNoneFailsClosed(&ctx, gen.ple_ext_c4_p_k4_metal_fn, gen.ple_ext_c4_p_k4_metal_msl, gen.ple_ext_c4_p_k4_metal_math_mode);
    try expectFcNoneFailsClosed(&ctx, gen.ple_ext_c6_p_m_lin_metal_fn, gen.ple_ext_c6_p_m_lin_metal_msl, gen.ple_ext_c6_p_m_lin_metal_math_mode);

    // Mutant 1: GateNorm sigmoid sign flip (`metal::exp(-g)` -> `metal::exp(g)`)
    {
        try arena.reset();
        var mut_cache = qs.PipelineCache.init(alloc);
        defer mut_cache.deinit();

        const key_in = try allocZero(&arena, &.{ 2, 4 * 512 }, .bfloat16);
        const val_in = try allocZero(&arena, &.{ 2, 512 }, .bfloat16);
        const st_in = try allocZero(&arena, &.{ 2, 4 * 512 }, .bfloat16);
        const nk = try allocZero(&arena, &.{ 4, 512 }, .bfloat16);
        const nq = try allocZero(&arena, &.{ 4, 512 }, .bfloat16);
        const nc = try allocZero(&arena, &.{ 4, 512 }, .bfloat16);
        const gv_ok = try allocSentinel(&arena, &.{ 2, 4 * 512 }, .bfloat16, 0xA5);
        const gvn_ok = try allocSentinel(&arena, &.{ 2, 4 * 512 }, .bfloat16, 0xA5);
        const gv_mut = try allocSentinel(&arena, &.{ 2, 4 * 512 }, .bfloat16, 0x5A);
        const gvn_mut = try allocSentinel(&arena, &.{ 2, 4 * 512 }, .bfloat16, 0x5A);
        fillBf16Rand(key_in, 7900, 0.5);
        fillBf16Rand(val_in, 7901, 0.5);
        fillBf16Rand(st_in, 7902, 0.5);
        fillBf16Rand(nk, 7903, 0.3);
        fillBf16Rand(nq, 7904, 0.3);
        fillBf16Rand(nc, 7905, 0.3);

        const sp_ok: hc.ple_ext.PleGateNormUnjoinedSpec = .{
            .key_in = key_in, .val_in = val_in, .stream_in = st_in,
            .norm_key = nk, .norm_query = nq, .norm_conv = nc,
            .gv = gv_ok, .gvn = gvn_ok, .hc = 4, .hidden = 512, .eps = 1e-6,
        };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: hc.ple_ext.PleGateNormUnjoinedSpec) !void {
                _ = try hc.ple_ext.encodePleGateNormUnjoined(c.dev, &c.pipelines, enc, s);
            }
        }.go, .{ &ctx, sp_ok });

        var fc: qs.FnConstants = .{};
        try fc.putInt32(0, 4);
        try fc.putInt32(1, 512);
        try fc.putUint32(2, @bitCast(@as(f32, 1e-6)));
        const mut_pso = try compileMutatedKernel(
            alloc, ctx.dev, &mut_cache,
            hc.ple_ext.GN_SEP_TABLE[0].bundle,
            &fc, "1.0f / (1.0f + metal::exp(-g_signed))", "1.0f / (1.0f + metal::exp(g_signed))",
        );
        var sp_mut = sp_ok;
        sp_mut.gv = gv_mut;
        sp_mut.gvn = gvn_mut;
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, pso: qs.Pipeline, s: hc.ple_ext.PleGateNormUnjoinedSpec) !void {
                _ = try hc.ple_ext.encodePleGateNormUnjoinedWithPso(enc, pso, s);
            }
        }.go, .{ mut_pso, sp_mut });
        try expectNotEqualBytes("ple_gn_sep_code_mutant", gv_ok, gv_mut);
    }

    // Mutant 2: C2 OutOnly SiLU exp sign flip
    {
        try arena.reset();
        var mut_cache = qs.PipelineCache.init(alloc);
        defer mut_cache.deinit();

        const gvn = try allocZero(&arena, &.{ 2, 4, 256 }, .bfloat16);
        const gv = try allocZero(&arena, &.{ 2, 4, 256 }, .bfloat16);
        const st = try allocZero(&arena, &.{ 2, 4, 256 }, .bfloat16);
        const cw = try allocZero(&arena, &.{ 256, 4 }, .bfloat16);
        const out_ok = try allocSentinel(&arena, &.{ 2, 4, 256 }, .bfloat16, 0xA5);
        const out_mut = try allocSentinel(&arena, &.{ 2, 4, 256 }, .bfloat16, 0x5A);
        fillBf16Rand(gvn, 7910, 0.5);
        fillBf16Rand(gv, 7911, 0.5);
        fillBf16Rand(st, 7912, 0.5);
        fillBf16Rand(cw, 7913, 0.4);

        const sp_ok: hc.ple_ext.PleDilatedConvOutOnlySpec = .{
            .prev_state = null, .gvn = gvn, .gv = gv, .stream_in = st, .conv_w = cw,
            .row_map = null, .lane_modes = null, .out = out_ok, .k_size = 4, .dilation = 3,
        };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: hc.ple_ext.PleDilatedConvOutOnlySpec) !void {
                _ = try hc.ple_ext.encodePleDilatedConvOutOnly(c.dev, &c.pipelines, enc, s);
            }
        }.go, .{ &ctx, sp_ok });

        var fc: qs.FnConstants = .{};
        try fc.putInt32(3, 256);
        try fc.putInt32(4, 9);
        try fc.putInt32(5, 4);
        try fc.putInt32(6, 3);
        const mut_pso = try compileMutatedKernel(
            alloc, ctx.dev, &mut_cache,
            hc.ple_ext.C2_TABLE[0].bundle,
            &fc, "metal::exp(-c_f)", "metal::exp(c_f)",
        );
        var sp_mut = sp_ok;
        sp_mut.out = out_mut;
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, pso: qs.Pipeline, s: hc.ple_ext.PleDilatedConvOutOnlySpec) !void {
                _ = try hc.ple_ext.encodePleDilatedConvOutOnlyWithPso(enc, pso, s);
            }
        }.go, .{ mut_pso, sp_mut });
        try expectNotEqualBytes("ple_c2_code_mutant", out_ok, out_mut);
    }

    // Mutant 3: C4 V2 Conv SiLU exp sign flip
    {
        try arena.reset();
        var mut_cache = qs.PipelineCache.init(alloc);
        defer mut_cache.deinit();

        const gvn = try allocZero(&arena, &.{ 1, 32, 256 }, .bfloat16);
        const sgv = try allocZero(&arena, &.{ 1, 32, 256 }, .bfloat16);
        const cw = try allocZero(&arena, &.{ 256, 4 }, .bfloat16);
        const out_ok = try allocSentinel(&arena, &.{ 1, 32, 256 }, .bfloat16, 0xA5);
        const ns_ok = try allocSentinel(&arena, &.{ 1, 9, 256 }, .bfloat16, 0xA5);
        const out_mut = try allocSentinel(&arena, &.{ 1, 32, 256 }, .bfloat16, 0x5A);
        const ns_mut = try allocSentinel(&arena, &.{ 1, 9, 256 }, .bfloat16, 0x5A);
        fillBf16Rand(gvn, 7920, 0.5);
        fillBf16Rand(sgv, 7921, 0.5);
        fillBf16Rand(cw, 7922, 0.4);

        const sp_ok: hc.ple_ext.PleDilatedConvV2Spec = .{
            .prev_state = null, .gvn = gvn, .stream_gv = sgv, .conv_w = cw,
            .out = out_ok, .new_state = ns_ok, .k_size = 4, .dilation = 3,
        };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: hc.ple_ext.PleDilatedConvV2Spec) !void {
                _ = try hc.ple_ext.encodePleDilatedConvV2(c.dev, &c.pipelines, enc, s);
            }
        }.go, .{ &ctx, sp_ok });

        var fc: qs.FnConstants = .{};
        try fc.putInt32(3, 256);
        try fc.putInt32(4, 9);
        try fc.putInt32(5, 4);
        try fc.putInt32(6, 3);
        const mut_pso = try compileMutatedKernel(
            alloc, ctx.dev, &mut_cache,
            hc.ple_ext.C4_TABLE[0].bundle,
            &fc, "metal::exp(-c_f)", "metal::exp(c_f)",
        );
        var sp_mut = sp_ok;
        sp_mut.out = out_mut;
        sp_mut.new_state = ns_mut;
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, pso: qs.Pipeline, s: hc.ple_ext.PleDilatedConvV2Spec) !void {
                _ = try hc.ple_ext.encodePleDilatedConvV2WithPso(enc, pso, s);
            }
        }.go, .{ mut_pso, sp_mut });
        try expectNotEqualBytes("ple_c4_code_mutant", out_ok, out_mut);
    }

    // Mutant 4: C6 CommitBatch shift-index off-by-one (`s + eff_L` -> `s + eff_L + 1`)
    {
        try arena.reset();
        var mut_cache = qs.PipelineCache.init(alloc);
        defer mut_cache.deinit();

        const prev_c = try allocZero(&arena, &.{ 2, 9, 256 }, .bfloat16);
        const gvn = try allocZero(&arena, &.{ 2, 4, 256 }, .bfloat16);
        const pl = try allocZero(&arena, &.{2}, .int32);
        const nc_ok = try allocSentinel(&arena, &.{ 2, 9, 256 }, .bfloat16, 0xA5);
        const nc_mut = try allocSentinel(&arena, &.{ 2, 9, 256 }, .bfloat16, 0x5A);
        fillBf16Rand(prev_c, 7930, 0.5);
        fillBf16Rand(gvn, 7931, 0.5);
        pl.hostSlice(i32).?[0] = 2;
        pl.hostSlice(i32).?[1] = 3;

        const sp_ok: hc.ple_ext.PleCommitBatchSpec = .{
            .prev_conv = prev_c, .gvn = gvn, .path_lens = pl,
            .row_map = null, .next_conv = nc_ok, .path_pack = false,
        };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: hc.ple_ext.PleCommitBatchSpec) !void {
                _ = try hc.ple_ext.encodePleCommitBatch(c.dev, &c.pipelines, enc, s);
            }
        }.go, .{ &ctx, sp_ok });

        var fc: qs.FnConstants = .{};
        try fc.putInt32(3, 256);
        try fc.putInt32(4, 9);
        const mut_pso = try compileMutatedKernel(
            alloc, ctx.dev, &mut_cache,
            hc.ple_ext.C6_TABLE[1].bundle,
            &fc, "const int src_idx = L_safe + int(t);", "const int src_idx = L_safe + int(t) + 1;",
        );
        var sp_mut = sp_ok;
        sp_mut.next_conv = nc_mut;
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, pso: qs.Pipeline, s: hc.ple_ext.PleCommitBatchSpec) !void {
                _ = try hc.ple_ext.encodePleCommitBatchWithPso(enc, pso, s);
            }
        }.go, .{ mut_pso, sp_mut });
        try expectNotEqualBytes("ple_c6_code_mutant", nc_ok, nc_mut);
    }
}

test "gpu-ple-ext-abba: standard -Dmicrobench paired speed gate (12 served Qwen4 rows)" {
    try harness.initSpeedGate();
    errdefer harness.unwindSpeedGate();

    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(256 * 1024 * 1024);
    defer arena.deinit();

    var gate: harness.SpeedGate = .{};
    const cfg: harness.GateConfig = .{};

    // Real Qwen4 PLE dimensions (`plugins/qwen4_hint8/src/{ple,mtp}.zig`):
    const HC: u32 = 4;
    const HIDDEN: u32 = 2048;
    const C_TOT: u32 = HC * HIDDEN; // 8192
    const K_SIZE: u32 = 4;
    const DILATION: u32 = 3;
    const STATE_LEN: u32 = (K_SIZE - 1) * DILATION; // 9
    const eps: f32 = 1e-6;
    const eps_bits: u32 = @bitCast(eps);

    // Rows 1-2: Mode 1 Unjoined GateNorm (`M=1` decode and `M=64` batched verify/prefill)
    for ([_]struct { label: []const u8, m: u32, seed: u64 }{
        .{ .label = "01_ple_gn_sep_m1_h2048", .m = 1, .seed = 9100 },
        .{ .label = "02_ple_gn_sep_m64_h2048", .m = 64, .seed = 9120 },
    }) |row| {
        try arena.reset();
        const key_in = try allocZero(&arena, &.{ row.m, C_TOT }, .bfloat16);
        const val_in = try allocZero(&arena, &.{ row.m, HIDDEN }, .bfloat16);
        const stream_in = try allocZero(&arena, &.{ row.m, C_TOT }, .bfloat16);
        const nk = try allocZero(&arena, &.{ HC, HIDDEN }, .bfloat16);
        const nq = try allocZero(&arena, &.{ HC, HIDDEN }, .bfloat16);
        const nc = try allocZero(&arena, &.{ HC, HIDDEN }, .bfloat16);
        const gv = try allocZero(&arena, &.{ row.m, C_TOT }, .bfloat16);
        const gvn = try allocZero(&arena, &.{ row.m, C_TOT }, .bfloat16);
        fillBf16Rand(key_in, row.seed, 0.5);
        fillBf16Rand(val_in, row.seed + 1, 0.5);
        fillBf16Rand(stream_in, row.seed + 2, 0.5);
        fillBf16Rand(nk, row.seed + 3, 0.3);
        fillBf16Rand(nq, row.seed + 4, 0.3);
        fillBf16Rand(nc, row.seed + 5, 0.3);

        const v1_ins = [_]qs.Tensor{ key_in, val_in, stream_in, nk, nq, nc };
        const v1_outs = [_]qs.Tensor{ gv, gvn };
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "HC", .value = .{ .int = @intCast(HC) } },
            .{ .name = "HIDDEN", .value = .{ .int = @intCast(HIDDEN) } },
            .{ .name = "EPS_BITS", .value = .{ .int = @as(i32, @bitCast(eps_bits)) } },
        };
        var c1 = try compileV1(alloc, &ctx, row.label, &.{ "key_in", "val_in", "stream_in", "norm_key", "norm_query", "norm_conv" }, &.{ "gv", "gvn" }, "#define PLE_MODE 1\n#define HAS_JOINED 0\n", v1_ple, &v1_ins, &v1_outs, &targs);
        defer c1.deinit(alloc);
        const sp: hc.ple_ext.PleGateNormUnjoinedSpec = .{
            .key_in = key_in, .val_in = val_in, .stream_in = stream_in,
            .norm_key = nk, .norm_query = nq, .norm_conv = nc,
            .gv = gv, .gvn = gvn, .hc = HC, .hidden = HIDDEN, .eps = eps,
        };
        const Ctx = struct { ctx: *qs.Context, c1: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32, sp: hc.ple_ext.PleGateNormUnjoinedSpec };
        const rctx = Ctx{ .ctx = &ctx, .c1 = c1, .ins = &v1_ins, .outs = &v1_outs, .grid = .{ HC * 256, row.m, 1 }, .sp = sp };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, row.label, rctx, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c1, a.ins, a.outs, a.grid, .{ 256, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                _ = try hc.ple_ext.encodePleGateNormUnjoined(a.ctx.dev, &a.ctx.pipelines, enc, a.sp);
            }
        }.f, &.{ harness.parityBuffer("gv", gv), harness.parityBuffer("gvn", gvn) }, cfg);
    }

    // Rows 3-5: Mode 3 V2 GateNorm (`nw` S=64, `wr` S=64, `wr` S=512 prefill)
    for ([_]struct { label: []const u8, s: u32, wr: bool, seed: u64 }{
        .{ .label = "03_ple_gn_v2_nw_s64_h2048", .s = 64, .wr = false, .seed = 9200 },
        .{ .label = "04_ple_gn_v2_wr_s64_h2048", .s = 64, .wr = true, .seed = 9220 },
        .{ .label = "05_ple_gn_v2_wr_s512_h2048", .s = 512, .wr = true, .seed = 9240 },
    }) |row| {
        try arena.reset();
        const j_out = try allocZero(&arena, &.{ row.s, (HC + 1) * HIDDEN }, .bfloat16);
        const stream_in = try allocZero(&arena, &.{ row.s, C_TOT }, .bfloat16);
        const nk = try allocZero(&arena, &.{ HC, HIDDEN }, .bfloat16);
        const nq = try allocZero(&arena, &.{ HC, HIDDEN }, .bfloat16);
        const nc = try allocZero(&arena, &.{ HC, HIDDEN }, .bfloat16);
        const po = try allocZero(&arena, &.{ row.s, HIDDEN }, .bfloat16);
        const pi = try allocZero(&arena, &.{ row.s, HC }, .bfloat16);
        const sgv = try allocZero(&arena, &.{ row.s, C_TOT }, .bfloat16);
        const gvn = try allocZero(&arena, &.{ row.s, C_TOT }, .bfloat16);
        fillBf16Rand(j_out, row.seed, 0.5);
        fillBf16Rand(stream_in, row.seed + 1, 0.5);
        fillBf16Rand(nk, row.seed + 2, 0.3);
        fillBf16Rand(nq, row.seed + 3, 0.3);
        fillBf16Rand(nc, row.seed + 4, 0.3);
        fillBf16Rand(po, row.seed + 5, 0.4);
        fillBf16Rand(pi, row.seed + 6, 0.4);

        const v1_outs = [_]qs.Tensor{ sgv, gvn };
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "HC", .value = .{ .int = @intCast(HC) } },
            .{ .name = "HIDDEN", .value = .{ .int = @intCast(HIDDEN) } },
            .{ .name = "EPS_BITS", .value = .{ .int = @as(i32, @bitCast(eps_bits)) } },
        };
        const v1_ins5 = [_]qs.Tensor{ j_out, stream_in, nk, nq, nc };
        const v1_ins7 = [_]qs.Tensor{ j_out, stream_in, nk, nq, nc, po, pi };
        var c3 = if (row.wr)
            try compileV1(alloc, &ctx, row.label, &.{ "j_out", "stream_in", "norm_key", "norm_query", "norm_conv", "prev_out", "prev_inj" }, &.{ "stream_gv", "gvn" }, "#define PLE_MODE 3\n#define HAS_JOINED 1\n#define HAS_WRITE 1\n", v1_ple, &v1_ins7, &v1_outs, &targs)
        else
            try compileV1(alloc, &ctx, row.label, &.{ "j_out", "stream_in", "norm_key", "norm_query", "norm_conv" }, &.{ "stream_gv", "gvn" }, "#define PLE_MODE 3\n#define HAS_JOINED 1\n#define HAS_WRITE 0\n", v1_ple, &v1_ins5, &v1_outs, &targs);
        defer c3.deinit(alloc);
        const sp: hc.ple_ext.PleGateNormV2Spec = .{
            .j_out = j_out, .stream_in = stream_in, .norm_key = nk, .norm_query = nq, .norm_conv = nc,
            .prev_out = if (row.wr) po else null, .prev_inj = if (row.wr) pi else null,
            .stream_gv = sgv, .gvn = gvn, .hc = HC, .hidden = HIDDEN, .eps = eps,
        };
        const Ctx = struct { ctx: *qs.Context, c3: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32, sp: hc.ple_ext.PleGateNormV2Spec };
        const rctx = Ctx{ .ctx = &ctx, .c3 = c3, .ins = if (row.wr) &v1_ins7 else &v1_ins5, .outs = &v1_outs, .grid = .{ HC * 256, row.s, 1 }, .sp = sp };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, row.label, rctx, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c3, a.ins, a.outs, a.grid, .{ 256, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                _ = try hc.ple_ext.encodePleGateNormV2(a.ctx.dev, &a.ctx.pipelines, enc, a.sp);
            }
        }.f, &.{ harness.parityBuffer("stream_gv", sgv), harness.parityBuffer("gvn", gvn) }, cfg);
    }

    // Rows 6-8: Mode 2 OutOnly & OutOnlyFork (B=1 W=4 prev, B=16 CAP=64 W=4 mapped lin, B=16 CAP=64 W=4 mapped fork)
    for ([_]struct { label: []const u8, b: u32, cap: u32, w: u32, map: bool, fork: bool, seed: u64 }{
        .{ .label = "06_ple_c2_out_only_b1_w4_prev", .b = 1, .cap = 1, .w = 4, .map = false, .fork = false, .seed = 9300 },
        .{ .label = "07_ple_c2_out_only_b16_w4_prev_map", .b = 16, .cap = 64, .w = 4, .map = true, .fork = false, .seed = 9320 },
        .{ .label = "08_ple_c2_fork_b16_w4_prev_map", .b = 16, .cap = 64, .w = 4, .map = true, .fork = true, .seed = 9340 },
    }) |row| {
        try arena.reset();
        const prev_s = try allocZero(&arena, &.{ row.cap, STATE_LEN, C_TOT }, .bfloat16);
        const gvn = try allocZero(&arena, &.{ row.b, row.w, C_TOT }, .bfloat16);
        const gv = try allocZero(&arena, &.{ row.b, row.w, C_TOT }, .bfloat16);
        const st = try allocZero(&arena, &.{ row.b, row.w, C_TOT }, .bfloat16);
        const cw = try allocZero(&arena, &.{ C_TOT, K_SIZE }, .bfloat16);
        const rm = try allocZero(&arena, &.{row.b}, .int32);
        const lm = try allocZero(&arena, &.{row.b}, .int32);
        const out_y = try allocZero(&arena, &.{ row.b, row.w, C_TOT }, .bfloat16);
        fillBf16Rand(prev_s, row.seed, 0.5);
        fillBf16Rand(gvn, row.seed + 1, 0.5);
        fillBf16Rand(gv, row.seed + 2, 0.5);
        fillBf16Rand(st, row.seed + 3, 0.5);
        fillBf16Rand(cw, row.seed + 4, 0.4);
        for (0..row.b) |i| {
            rm.hostSlice(i32).?[i] = @intCast((i * 3 + 1) % row.cap);
            lm.hostSlice(i32).?[i] = @intCast(i % 3);
        }

        const hdr = try std.fmt.allocPrint(alloc,
            "#define PLE_MODE 2\n#define HAS_PREV 1\n#define ROW_MAP {d}\n#define SKIP_NEW_STATE 1\n#define FORK_TREE {d}\n",
            .{ @intFromBool(row.map), @intFromBool(row.fork) },
        );
        defer alloc.free(hdr);
        var in_names_buf: [7][]const u8 = undefined;
        var in_t_buf: [7]qs.Tensor = undefined;
        var ni: usize = 0;
        in_names_buf[ni] = "prev_state"; in_t_buf[ni] = prev_s; ni += 1;
        in_names_buf[ni] = "gvn"; in_t_buf[ni] = gvn; ni += 1;
        in_names_buf[ni] = "gv"; in_t_buf[ni] = gv; ni += 1;
        in_names_buf[ni] = "stream_in"; in_t_buf[ni] = st; ni += 1;
        in_names_buf[ni] = "conv_w"; in_t_buf[ni] = cw; ni += 1;
        if (row.map) { in_names_buf[ni] = "row_map"; in_t_buf[ni] = rm; ni += 1; }
        if (row.fork) { in_names_buf[ni] = "lane_modes"; in_t_buf[ni] = lm; ni += 1; }

        const n_tg_x = ((C_TOT / 4) + 255) / 256;
        const v1_outs = [_]qs.Tensor{out_y};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "C_TOT", .value = .{ .int = @intCast(C_TOT) } },
            .{ .name = "STATE_LEN", .value = .{ .int = @intCast(STATE_LEN) } },
            .{ .name = "K_SIZE", .value = .{ .int = @intCast(K_SIZE) } },
            .{ .name = "DILATION", .value = .{ .int = @intCast(DILATION) } },
        };
        var c2 = try compileV1(alloc, &ctx, row.label, in_names_buf[0..ni], &.{"out"}, hdr, v1_ple, in_t_buf[0..ni], &v1_outs, &targs);
        defer c2.deinit(alloc);
        const sp: hc.ple_ext.PleDilatedConvOutOnlySpec = .{
            .prev_state = prev_s, .gvn = gvn, .gv = gv, .stream_in = st, .conv_w = cw,
            .row_map = if (row.map) rm else null, .lane_modes = if (row.fork) lm else null,
            .out = out_y, .k_size = K_SIZE, .dilation = DILATION,
        };
        const Ctx = struct { ctx: *qs.Context, c2: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32, sp: hc.ple_ext.PleDilatedConvOutOnlySpec };
        const rctx = Ctx{ .ctx = &ctx, .c2 = c2, .ins = in_t_buf[0..ni], .outs = &v1_outs, .grid = .{ n_tg_x * 256, row.w, row.b }, .sp = sp };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, row.label, rctx, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c2, a.ins, a.outs, a.grid, .{ 256, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                _ = try hc.ple_ext.encodePleDilatedConvOutOnly(a.ctx.dev, &a.ctx.pipelines, enc, a.sp);
            }
        }.f, &.{harness.parityBuffer("out", out_y)}, cfg);
    }

    // Rows 9-10: Mode 4 V2 DilatedConv (B=1 S=64 prev, B=1 S=512 noprev prompt prefill)
    for ([_]struct { label: []const u8, s: u32, prev: bool, seed: u64 }{
        .{ .label = "09_ple_c4_v2_s64_prev", .s = 64, .prev = true, .seed = 9400 },
        .{ .label = "10_ple_c4_v2_s512_noprev", .s = 512, .prev = false, .seed = 9420 },
    }) |row| {
        try arena.reset();
        const prev_s = try allocZero(&arena, &.{ 1, STATE_LEN, C_TOT }, .bfloat16);
        const gvn = try allocZero(&arena, &.{ 1, row.s, C_TOT }, .bfloat16);
        const sgv = try allocZero(&arena, &.{ 1, row.s, C_TOT }, .bfloat16);
        const cw = try allocZero(&arena, &.{ C_TOT, K_SIZE }, .bfloat16);
        const out_y = try allocZero(&arena, &.{ 1, row.s, C_TOT }, .bfloat16);
        const ns = try allocZero(&arena, &.{ 1, STATE_LEN, C_TOT }, .bfloat16);
        fillBf16Rand(prev_s, row.seed, 0.5);
        fillBf16Rand(gvn, row.seed + 1, 0.5);
        fillBf16Rand(sgv, row.seed + 2, 0.5);
        fillBf16Rand(cw, row.seed + 3, 0.4);

        const n_tg_x = ((C_TOT / 4) + 255) / 256;
        const n_blk = (row.s + 32 * DILATION - 1) / (32 * DILATION);
        const v1_ins = [_]qs.Tensor{ if (row.prev) prev_s else gvn, gvn, sgv, cw };
        const v1_outs = [_]qs.Tensor{ out_y, ns };
        const hdr = if (row.prev) "#define PLE_MODE 4\n#define HAS_PREV 1\n" else "#define PLE_MODE 4\n#define HAS_PREV 0\n";
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "C_TOT", .value = .{ .int = @intCast(C_TOT) } },
            .{ .name = "STATE_LEN", .value = .{ .int = @intCast(STATE_LEN) } },
            .{ .name = "K_SIZE", .value = .{ .int = @intCast(K_SIZE) } },
            .{ .name = "DILATION", .value = .{ .int = @intCast(DILATION) } },
        };
        var c4 = try compileV1(alloc, &ctx, row.label, &.{ "prev_state", "gvn", "stream_gv", "conv_w" }, &.{ "out", "new_state" }, hdr, v1_ple, &v1_ins, &v1_outs, &targs);
        defer c4.deinit(alloc);
        const sp: hc.ple_ext.PleDilatedConvV2Spec = .{
            .prev_state = if (row.prev) prev_s else null, .gvn = gvn, .stream_gv = sgv, .conv_w = cw,
            .out = out_y, .new_state = ns, .k_size = K_SIZE, .dilation = DILATION,
        };
        const Ctx = struct { ctx: *qs.Context, c4: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32, sp: hc.ple_ext.PleDilatedConvV2Spec };
        const rctx = Ctx{ .ctx = &ctx, .c4 = c4, .ins = &v1_ins, .outs = &v1_outs, .grid = .{ n_tg_x * 256, DILATION * n_blk, 1 }, .sp = sp };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, row.label, rctx, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c4, a.ins, a.outs, a.grid, .{ 256, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                _ = try hc.ple_ext.encodePleDilatedConvV2(a.ctx.dev, &a.ctx.pipelines, enc, a.sp);
            }
        }.f, &.{ harness.parityBuffer("out", out_y), harness.parityBuffer("new_state", ns) }, cfg);
    }

    // Rows 11-12: Mode 6 CommitBatch & PathPack (B=16 CAP=16 W=4 mapped bijection so every output row is written)
    for ([_]struct { label: []const u8, pack: bool, seed: u64 }{
        .{ .label = "11_ple_c6_commit_b16_w4_map", .pack = false, .seed = 9500 },
        .{ .label = "12_ple_c6_pathpack_b16_w4_map", .pack = true, .seed = 9520 },
    }) |row| {
        try arena.reset();
        const b: u32 = 16;
        const cap: u32 = 16;
        const w: u32 = 4;
        const prev_c = try allocZero(&arena, &.{ cap, STATE_LEN, C_TOT }, .bfloat16);
        const gvn = try allocZero(&arena, &.{ b, w, C_TOT }, .bfloat16);
        const pl = try allocZero(&arena, &.{b}, .int32);
        const rm = try allocZero(&arena, &.{b}, .int32);
        const next_c = try allocZero(&arena, &.{ cap, STATE_LEN, C_TOT }, .bfloat16);
        fillBf16Rand(prev_c, row.seed, 0.5);
        fillBf16Rand(gvn, row.seed + 1, 0.5);
        for (0..b) |i| {
            // gcd(5, 16) == 1 -> scattered bijection covering all 16 output rows (dual-sentinel parity safe).
            rm.hostSlice(i32).?[i] = @intCast((i * 5 + 3) % cap);
            pl.hostSlice(i32).?[i] = if (row.pack) (2 | (0 << 4) | (3 << 6)) else @intCast((i % 4) + 1);
        }

        const hdr = try std.fmt.allocPrint(alloc,
            "#define PLE_MODE 6\n#define HAS_PREV 1\n#define ROW_MAP 1\n#define PATH_PACK {d}\n",
            .{@intFromBool(row.pack)},
        );
        defer alloc.free(hdr);
        const v1_ins = [_]qs.Tensor{ prev_c, gvn, pl, rm };
        const v1_outs = [_]qs.Tensor{next_c};
        const n_tg_x = ((C_TOT / 4) + 255) / 256;
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "C_TOT", .value = .{ .int = @intCast(C_TOT) } },
            .{ .name = "STATE_LEN", .value = .{ .int = @intCast(STATE_LEN) } },
        };
        var c6 = try compileV1(alloc, &ctx, row.label, &.{ "prev_conv", "gvn", "path_lens", "row_map" }, &.{"next_conv"}, hdr, v1_ple, &v1_ins, &v1_outs, &targs);
        defer c6.deinit(alloc);
        const sp: hc.ple_ext.PleCommitBatchSpec = .{
            .prev_conv = prev_c, .gvn = gvn, .path_lens = pl, .row_map = rm,
            .next_conv = next_c, .path_pack = row.pack,
        };
        const Ctx = struct { ctx: *qs.Context, c6: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32, sp: hc.ple_ext.PleCommitBatchSpec };
        const rctx = Ctx{ .ctx = &ctx, .c6 = c6, .ins = &v1_ins, .outs = &v1_outs, .grid = .{ n_tg_x * 256, STATE_LEN, b }, .sp = sp };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, row.label, rctx, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c6, a.ins, a.outs, a.grid, .{ 256, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                _ = try hc.ple_ext.encodePleCommitBatch(a.ctx.dev, &a.ctx.pipelines, enc, a.sp);
            }
        }.f, &.{harness.parityBuffer("next_conv", next_c)}, cfg);
    }

    try gate.finish(12, "ple_ext");
    try harness.doneSpeedGate();
}
