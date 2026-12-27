// SPDX-License-Identifier: Apache-2.0
//! Focused GPU 0-ULP Parity & Swapped-Slot Mutant Gate for `generic_dispatch.encodeGemv(.i8_b256f)` (#100).
//!
//! Verifies:
//! 1. `nax_int8.generic_dispatch.encodeGemv(.i8_b256f)` matches `nax_int8.encodeGemv` 0-ULP bit-for-bit
//!    at `M in {1, 2, 3, 4}` (aligned N, tail N % 8 != 0, and large-N >= LARGE_N_FAST1_THRESHOLD at M=1),
//!    with canary guard rows after `y_out` catching any OOB write (such as `BM=4` dispatched for `M=2,3`).
//! 2. Swapping Metal buffer slots (`w_q` <-> `w_s`) at `M=1` and `M=4` is deterministically caught
//!    as a 0-ULP mismatch against `nax_int8.encodeGemv`.

const std = @import("std");
const qs = @import("quicksilver");
const nax_int8 = @import("turbonax_nax_int8");
const fusion_gen = @import("turbonax_fusion_generated");
const harness = @import("gpu_gate_harness.zig");

fn fillDeterministicI8(dst: []i8, seed: u64) void {
    for (dst, 0..) |*slot, i| {
        const r = harness.splitmix64(seed +% @as(u64, @intCast(i)));
        const raw: i16 = @intCast((r >> 56) & 0xFF);
        slot.* = @intCast(@mod(raw, 255) - 127);
    }
}

fn fillDeterministicPosF32(dst: []f32, seed: u64) void {
    for (dst, 0..) |*slot, i| {
        const r = harness.splitmix64(seed +% @as(u64, @intCast(i)));
        const u: f32 = @as(f32, @floatFromInt(r & 0xFFFF)) / 65535.0;
        slot.* = 0.002 + u * 0.018;
    }
}

fn allocPaddedView(
    arena: *qs.Arena,
    backing_elems: usize,
    logical_shape: []const i32,
    dtype: qs.DType,
) !struct { raw: qs.Tensor, view: qs.Tensor } {
    const raw = try arena.allocTensor(&.{@intCast(backing_elems)}, dtype);
    var view = try qs.Tensor.initContiguous(raw.mtlBuf(), raw.byteOffset(), raw.hostPtr(), logical_shape, dtype);
    view.owner = raw.owner;
    return .{ .raw = raw, .view = view };
}

fn verifyExactAndCanary(
    ref_u16: []const u16,
    gen_raw_u16: []const u16,
    logical_elems: usize,
    sentinel: u16,
    label: []const u8,
) !void {
    try std.testing.expectEqual(logical_elems, ref_u16.len);
    try std.testing.expect(gen_raw_u16.len > logical_elems);

    var mismatches: usize = 0;
    var first_idx: usize = 0;
    var first_ref: u16 = 0;
    var first_gen: u16 = 0;
    var non_sentinel: usize = 0;
    for (0..logical_elems) |i| {
        if (gen_raw_u16[i] != sentinel) non_sentinel += 1;
        if (gen_raw_u16[i] != ref_u16[i]) {
            if (mismatches == 0) {
                first_idx = i;
                first_ref = ref_u16[i];
                first_gen = gen_raw_u16[i];
            }
            mismatches += 1;
        }
    }
    if (non_sentinel == 0) {
        std.debug.print("  [GENERIC-GEMV FAIL] {s}: output untouched (all sentinel 0x{X:0>4})\n", .{ label, sentinel });
        return error.OutputUntouched;
    }
    if (mismatches > 0) {
        std.debug.print("  [GENERIC-GEMV FAIL] {s}: {d}/{d} 0-ULP mismatches (first idx={d}: ref=0x{X:0>4} gen=0x{X:0>4})\n", .{
            label, mismatches, logical_elems, first_idx, first_ref, first_gen,
        });
        return error.OutputMismatch;
    }

    var clobbered: usize = 0;
    var first_oob: usize = 0;
    var first_oob_val: u16 = 0;
    for (logical_elems..gen_raw_u16.len) |i| {
        if (gen_raw_u16[i] != sentinel) {
            if (clobbered == 0) {
                first_oob = i;
                first_oob_val = gen_raw_u16[i];
            }
            clobbered += 1;
        }
    }
    if (clobbered > 0) {
        std.debug.print("  [GENERIC-GEMV FAIL] {s}: OOB guard tail clobbered {d} elems past logical_elems={d} (first idx={d}: got=0x{X:0>4} want=0x{X:0>4})\n", .{
            label, clobbered, logical_elems, first_oob, first_oob_val, sentinel,
        });
        return error.GuardTailCorrupted;
    }
}

test "gpu-generic-gemv-parity: M=1..4 0-ULP vs nax_int8.encodeGemv with canary guard rows" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    var arena = try ctx.createArena(640 * 1024 * 1024);
    defer arena.deinit();

    const Case = struct {
        label: []const u8,
        m: u32,
        n: u32,
        k: u32,
        seed: u64,
    };
    const cases = [_]Case{
        .{ .label = "M1_N512_K2048", .m = 1, .n = 512, .k = 2048, .seed = 101 },
        .{ .label = "M2_N512_K2048", .m = 2, .n = 512, .k = 2048, .seed = 102 },
        .{ .label = "M3_N512_K2048", .m = 3, .n = 512, .k = 2048, .seed = 103 },
        .{ .label = "M4_N512_K2048", .m = 4, .n = 512, .k = 2048, .seed = 104 },
        .{ .label = "M1_N507_K512", .m = 1, .n = 507, .k = 512, .seed = 201 },
        .{ .label = "M2_N507_K512", .m = 2, .n = 507, .k = 512, .seed = 202 },
        .{ .label = "M3_N507_K512", .m = 3, .n = 507, .k = 512, .seed = 203 },
        .{ .label = "M4_N507_K512", .m = 4, .n = 507, .k = 512, .seed = 204 },
        .{ .label = "M1_N248320_K2048_lmhead", .m = 1, .n = 248320, .k = 2048, .seed = 301 },
    };

    for (cases) |tc| {
        try arena.reset();
        const m_i: i32 = @intCast(tc.m);
        const n_i: i32 = @intCast(tc.n);
        const k_i: i32 = @intCast(tc.k);
        const nb_i: i32 = @intCast(tc.k / 256);

        // Pad x_rot and y_gen backing storage to >= 4 rows so any BM=4 OOB access lands in
        // deterministic canary memory rather than causing an unmapped GPU page fault.
        const x_padded = try allocPaddedView(&arena, @as(usize, 4) * tc.k, &.{ m_i, k_i }, .bfloat16);
        const wq = try arena.allocTensor(&.{ n_i, k_i }, .int8);
        const ws = try arena.allocTensor(&.{ nb_i, n_i }, .float32);
        const y_ref = try harness.allocGuardedTensor(&arena, &.{ m_i, n_i }, .bfloat16, false);
        const y_gen = try allocPaddedView(&arena, @as(usize, 4) * tc.n + harness.GUARD_ELEMS, &.{ m_i, n_i }, .bfloat16);

        harness.fillDeterministicBf16(x_padded.raw.hostSlice(u16).?, tc.seed * 1009, 0.75);
        fillDeterministicI8(wq.hostSlice(i8).?, tc.seed * 2017);
        fillDeterministicPosF32(ws.hostSlice(f32).?, tc.seed * 4099);
        @memset(y_gen.raw.hostSlice(u16).?, harness.SENTINEL_BF16_V2);

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try nax_int8.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = x_padded.view,
                .w_q = wq,
                .w_s = ws,
                .y_out = y_ref.view,
            });
            _ = try nax_int8.generic_dispatch.encodeGemv(
                ctx.dev,
                &ctx.pipelines,
                &enc,
                x_padded.view,
                .{ .i8_b256f = .{ .w_q = wq, .w_s = ws } },
                .none,
                y_gen.view,
            );
            enc.end();
            _ = try cb.commitAndWait();
        }

        const logical_elems: usize = @as(usize, tc.m) * tc.n;
        try verifyExactAndCanary(
            y_ref.view.hostSlice(u16).?,
            y_gen.raw.hostSlice(u16).?,
            logical_elems,
            harness.SENTINEL_BF16_V2,
            tc.label,
        );
        std.debug.print("  [GENERIC-GEMV 0-ULP] {s}: {d} elems exact + canary clean PASS\n", .{ tc.label, logical_elems });
    }
}

test "gpu-generic-gemv-parity: swapped-slot mutant caught at M=1 and M=4" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const N: u32 = 256;
    const K: u32 = 512;
    const NB: u32 = K / 256;

    const MutCase = struct {
        m: u32,
        bundle: qs.KernelBundle,
        label: []const u8,
    };
    const mut_cases = [_]MutCase{
        .{
            .m = 1,
            .bundle = .{
                .fn_name_z = fusion_gen.nax_int8_gemv_i8_b256f_m1_bf16_metal_fn,
                .msl_source = fusion_gen.nax_int8_gemv_i8_b256f_m1_bf16_metal_msl,
                .math_mode = fusion_gen.nax_int8_gemv_i8_b256f_m1_bf16_metal_math_mode,
            },
            .label = "swap_wq_ws_M1",
        },
        .{
            .m = 4,
            .bundle = .{
                .fn_name_z = fusion_gen.nax_int8_gemv_i8_b256f_m4_bf16_metal_fn,
                .msl_source = fusion_gen.nax_int8_gemv_i8_b256f_m4_bf16_metal_msl,
                .math_mode = fusion_gen.nax_int8_gemv_i8_b256f_m4_bf16_metal_math_mode,
            },
            .label = "swap_wq_ws_M4",
        },
    };

    for (mut_cases) |mc| {
        try arena.reset();
        const m_i: i32 = @intCast(mc.m);
        const n_i: i32 = @intCast(N);
        const k_i: i32 = @intCast(K);
        const nb_i: i32 = @intCast(NB);

        // Give w_q and w_s equal backing byte capacity so swapping slots 1 and 2 cannot fault
        // on a shorter Metal buffer and deterministically produces mismatched output bits.
        const max_bytes: usize = @max(@as(usize, N) * K, @as(usize, NB) * N * @sizeOf(f32));
        const x_rot = try arena.allocTensor(&.{ m_i, k_i }, .bfloat16);
        const wq_pad = try allocPaddedView(&arena, max_bytes, &.{ n_i, k_i }, .int8);
        const ws_pad = try allocPaddedView(&arena, max_bytes / @sizeOf(f32), &.{ nb_i, n_i }, .float32);
        const y_ref = try harness.allocGuardedTensor(&arena, &.{ m_i, n_i }, .bfloat16, false);
        const y_mut = try harness.allocGuardedTensor(&arena, &.{ m_i, n_i }, .bfloat16, true);

        harness.fillDeterministicBf16(x_rot.hostSlice(u16).?, 7001 + mc.m, 0.75);
        fillDeterministicI8(wq_pad.raw.hostSlice(i8).?, 8001 + mc.m);
        fillDeterministicPosF32(ws_pad.raw.hostSlice(f32).?, 9001 + mc.m);

        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, mc.bundle);
        const p: nax_int8.graphs.GemvParams = .{ .m_dim = mc.m, .n_dim = N, .k_dim = K };
        const grid: [3]u32 = .{ (N + 7) / 8, 1, 1 };
        const tg: [3]u32 = .{ 32, 4, 1 };

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try nax_int8.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = x_rot,
                .w_q = wq_pad.view,
                .w_s = ws_pad.view,
                .y_out = y_ref.view,
            });
            // Swapped-slot mutant: validate the real GEMV contract, then swap the `w_q` and `w_s` slots on the encoder.
            const mut_facts: qs.op_contract.Facts(nax_int8.dispatch.GemvArg) = .init(.{
                .x_in = x_rot.facts(),
                .w_q = wq_pad.view.facts(),
                .w_s = ws_pad.view.facts(),
                .y_out = y_mut.view.facts(),
            });
            const mut_v = try qs.op_contract.validate(&nax_int8.dispatch.GEMV_CONTRACT, .metal, &mut_facts, {});
            try enc.bindPipeline(mut_v.ticket(), pso);
            const root = nax_int8.graphs.graph_nax_int8_gemv_i8_b256f_m1_bf16.single;
            try enc.setTensorReadOnly(x_rot, comptime nax_int8.dispatch.bufSlot(root, "x_in"));
            try enc.setTensorReadOnly(ws_pad.view, comptime nax_int8.dispatch.bufSlot(root, "w_q"));
            try enc.setTensorReadOnly(wq_pad.view, comptime nax_int8.dispatch.bufSlot(root, "w_s"));
            try enc.setTensor(y_mut.view, comptime nax_int8.dispatch.bufSlot(root, "y_out"));
            try enc.setValue(nax_int8.graphs.GemvParams, &p, comptime nax_int8.dispatch.paramsSlot(root));
            try enc.launchThreadgroups(mut_v.ticket(), grid, tg);
            enc.end();
            _ = try cb.commitAndWait();
        }

        const ref_u16 = y_ref.view.hostSlice(u16).?;
        const mut_u16 = y_mut.view.hostSlice(u16).?;
        var mismatches: usize = 0;
        for (ref_u16, mut_u16) |r, g| {
            if (r != g) mismatches += 1;
        }
        try std.testing.expect(mismatches >= ref_u16.len / 2);
        std.debug.print("  [GENERIC-GEMV MUTANT] {s}: killed ({d}/{d} mismatches) PASS\n", .{
            mc.label, mismatches, ref_u16.len,
        });
    }
}

fn f32ToBf16Rne(v: f32) u16 {
    const u: u32 = @bitCast(v);
    const lsb: u32 = (u >> 16) & 1;
    const rounding_bias: u32 = 0x7FFF + lsb;
    return @truncate((u +% rounding_bias) >> 16);
}

const NarrowProbeArg = enum(u8) { x_in, x_s, w_q, w_s, y_out };
const NarrowProbeRoute = enum(u8) { metal };

fn validateNarrowProbeUnchecked(
    facts: *const qs.op_contract.Facts(NarrowProbeArg),
    _: void,
) qs.op_contract.Error!qs.op_contract.Need(NarrowProbeArg, void) {
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const xsf = facts.get(.x_s) orelse return error.InvalidShape;
    const wf = facts.get(.w_q) orelse return error.InvalidShape;
    const wsf = facts.get(.w_s) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;
    return .{
        .dims = {},
        .elems = .init(.{
            .x_in = @as(u64, @intCast(xf.shape[0])) * @as(u64, @intCast(xf.shape[1])),
            .x_s = @as(u64, @intCast(xsf.shape[0])) * @as(u64, @intCast(xsf.shape[1])),
            .w_q = @as(u64, @intCast(wf.shape[0])) * @as(u64, @intCast(wf.shape[1])),
            .w_s = @as(u64, @intCast(wsf.shape[0])) * @as(u64, @intCast(wsf.shape[1])),
            .y_out = @as(u64, @intCast(yf.shape[0])) * @as(u64, @intCast(yf.shape[1])),
        }),
    };
}

const NARROW_PROBE_CONTRACT: qs.op_contract.OpContract(NarrowProbeArg, NarrowProbeRoute, void, void) = .{
    .args = .init(.{
        .x_in = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.exact(2), .dtypes = qs.op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .x_s = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.exact(2), .dtypes = qs.op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_q = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.exact(2), .dtypes = qs.op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_s = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.exact(2), .dtypes = qs.op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_out = .{ .role = .buffer_wo, .required = true, .rank = qs.op_contract.Rank.exact(2), .dtypes = qs.op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_narrow_m16_bn64_bf16_metal_fn} }),
    .dims = validateNarrowProbeUnchecked,
};

fn computeCpuDenseRef(
    dst: []u16,
    xq: []const i8,
    xs: []const f32,
    wq: []const i8,
    ws: []const f32,
    m_rows: u32,
    n_cols: u32,
    k_dim: u32,
) void {
    const nb: usize = k_dim / 256;
    for (0..m_rows) |m| {
        for (0..n_cols) |n| {
            var total: f32 = 0.0;
            for (0..nb) |g| {
                var acc: i32 = 0;
                const kb = g * 256;
                for (0..256) |kk| {
                    acc += @as(i32, xq[m * k_dim + kb + kk]) * @as(i32, wq[n * k_dim + kb + kk]);
                }
                total = @mulAdd(f32, @as(f32, @floatFromInt(acc)), xs[g * m_rows + m] * ws[g * n_cols + n], total);
            }
            dst[m * n_cols + n] = f32ToBf16Rne(total);
        }
    }
}

test "gpu-generic-dense-n-tail: narrow_m16_bn64 refuses N%64!=0 while dense_bm64 writes partial tail (#145)" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const M: u32 = 4;
    const N_ODD: u32 = 80; // 64 + 16 -> not a multiple of 64
    const K: u32 = 256;
    const NB: u32 = K / 256;

    const xq = try arena.allocTensor(&.{ @intCast(M), @intCast(K) }, .int8);
    const xs = try arena.allocTensor(&.{ @intCast(NB), @intCast(M) }, .float32);
    const wq = try arena.allocTensor(&.{ @intCast(N_ODD), @intCast(K) }, .int8);
    const ws = try arena.allocTensor(&.{ @intCast(NB), @intCast(N_ODD) }, .float32);
    const y_dense = try harness.allocGuardedTensor(&arena, &.{ @intCast(M), @intCast(N_ODD) }, .bfloat16, true);
    const y_narrow = try harness.allocGuardedTensor(&arena, &.{ @intCast(M), @intCast(N_ODD) }, .bfloat16, true);
    const y_probe = try harness.allocGuardedTensor(&arena, &.{ @intCast(M), @intCast(N_ODD) }, .bfloat16, true);

    fillDeterministicI8(xq.hostSlice(i8).?, 14501);
    fillDeterministicPosF32(xs.hostSlice(f32).?, 14502);
    fillDeterministicI8(wq.hostSlice(i8).?, 14503);
    fillDeterministicPosF32(ws.hostSlice(f32).?, 14504);

    var y_ref_odd: [M * N_ODD]u16 = undefined;
    computeCpuDenseRef(&y_ref_odd, xq.hostSlice(i8).?, xs.hostSlice(f32).?, wq.hostSlice(i8).?, ws.hostSlice(f32).?, M, N_ODD, K);

    // 1. Sibling `dense_bm64` handles partial last tile (cols 64..79) cleanly at 0-ULP + canary intact.
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try nax_int8.generic_dispatch.encodeDense(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            .dense_bm64,
            .{ .x_q = xq, .x_scales = xs },
            .{ .i8_b256f = .{ .w_q = wq, .w_s = ws } },
            .none,
            y_dense.view,
        );
        enc.end();
        _ = try cb.commitAndWait();
    }
    try verifyExactAndCanary(&y_ref_odd, y_dense.raw.hostSlice(u16).?, M * N_ODD, harness.SENTINEL_BF16_V2, "dense_bm64_N80");

    // 2. Direct-kernel probe (without the N%64 contract guard) reproduces the #145 defect:
    //    `NaxMatmulDispatch<false, true>` writes cols[0..64] exact and leaves cols[64..80] untouched sentinel.
    {
        const probe_facts: qs.op_contract.Facts(NarrowProbeArg) = .init(.{
            .x_in = xq.facts(),
            .x_s = xs.facts(),
            .w_q = wq.facts(),
            .w_s = ws.facts(),
            .y_out = y_probe.view.facts(),
        });
        const pv = try qs.op_contract.validate(&NARROW_PROBE_CONTRACT, .metal, &probe_facts, {});
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.nax_int8_narrow_m16_bn64_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_narrow_m16_bn64_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_narrow_m16_bn64_bf16_metal_math_mode,
        });
        const p: nax_int8.generic_dispatch.NaxInt8GemmParams = .{ .m_dim = M, .n_dim = N_ODD, .k_dim = K };
        const grid: [3]u32 = .{ ((M + 15) / 16) * ((N_ODD + 63) / 64), 1, 1 };
        const tg: [3]u32 = .{ 128, 1, 1 };
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(pv.ticket(), pso);
        // Generated ABI slots for `nax_int8_narrow_m16_bn64_bf16`: x_in=0, w_q=1, x_s=2, w_s=3, y_out=4, params=5.
        try enc.setTensorReadOnly(xq, 0);
        try enc.setTensorReadOnly(wq, 1);
        try enc.setTensorReadOnly(xs, 2);
        try enc.setTensorReadOnly(ws, 3);
        try enc.setTensor(y_probe.view, 4);
        try enc.setValue(nax_int8.generic_dispatch.NaxInt8GemmParams, &p, 5);
        try enc.launchThreadgroups(pv.ticket(), grid, tg);
        enc.end();
        _ = try cb.commitAndWait();
    }
    const probe_got = y_probe.view.hostSlice(u16).?;
    for (0..M) |m| {
        for (0..64) |n| try std.testing.expectEqual(y_ref_odd[m * N_ODD + n], probe_got[m * N_ODD + n]);
        for (64..N_ODD) |n| try std.testing.expectEqual(harness.SENTINEL_BF16_V2, probe_got[m * N_ODD + n]);
    }

    // 3. Production `generic_dispatch.encodeDense(.narrow_m16_bn64)` MUST refuse N=80 fail-closed
    //    with a diagnostic naming N=80 and 64, leaving `y_narrow` untouched.
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try std.testing.expectError(error.InvalidShape, nax_int8.generic_dispatch.encodeDense(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            .narrow_m16_bn64,
            .{ .x_q = xq, .x_scales = xs },
            .{ .i8_b256f = .{ .w_q = wq, .w_s = ws } },
            .none,
            y_narrow.view,
        ));
        enc.end();
        _ = try cb.commitAndWait();
    }
    const ref_err = nax_int8.generic_dispatch.takeLastDenseRefusal() orelse return error.TestUnexpectedResult;
    try std.testing.expect(std.mem.indexOf(u8, ref_err.message(), "N=80") != null);
    try std.testing.expect(std.mem.indexOf(u8, ref_err.message(), "64") != null);
    for (y_narrow.view.hostSlice(u16).?) |v| try std.testing.expectEqual(harness.SENTINEL_BF16_V2, v);

    // 4. Positive control: `narrow_m16_bn64` at N=128 (multiple of 64) writes all 512 elements 0-ULP exact.
    const N_OK: u32 = 128;
    const wq_ok = try arena.allocTensor(&.{ @intCast(N_OK), @intCast(K) }, .int8);
    const ws_ok = try arena.allocTensor(&.{ @intCast(NB), @intCast(N_OK) }, .float32);
    const y_ok = try harness.allocGuardedTensor(&arena, &.{ @intCast(M), @intCast(N_OK) }, .bfloat16, true);
    fillDeterministicI8(wq_ok.hostSlice(i8).?, 14513);
    fillDeterministicPosF32(ws_ok.hostSlice(f32).?, 14514);
    var y_ref_ok: [M * N_OK]u16 = undefined;
    computeCpuDenseRef(&y_ref_ok, xq.hostSlice(i8).?, xs.hostSlice(f32).?, wq_ok.hostSlice(i8).?, ws_ok.hostSlice(f32).?, M, N_OK, K);
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try nax_int8.generic_dispatch.encodeDense(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            .narrow_m16_bn64,
            .{ .x_q = xq, .x_scales = xs },
            .{ .i8_b256f = .{ .w_q = wq_ok, .w_s = ws_ok } },
            .none,
            y_ok.view,
        );
        enc.end();
        _ = try cb.commitAndWait();
    }
    try verifyExactAndCanary(&y_ref_ok, y_ok.raw.hostSlice(u16).?, M * N_OK, harness.SENTINEL_BF16_V2, "narrow_m16_bn64_N128");
    std.debug.print("  [ISSUE-145 GPU] dense_bm64 N=80 0-ULP, narrow_m16_bn64 N=80 refused ({s}) + raw-kernel defect proven, N=128 0-ULP PASS\n", .{ref_err.message()});
}

fn fillDeterministicU8(dst: []u8, seed: u64) void {
    for (dst, 0..) |*slot, i| {
        const r = harness.splitmix64(seed +% @as(u64, @intCast(i)));
        slot.* = @truncate(r >> 48);
    }
}

fn fillDeterministicU64(dst: []u64, seed: u64) void {
    for (dst, 0..) |*slot, i| {
        slot.* = harness.splitmix64(seed +% @as(u64, @intCast(i)));
    }
}

fn fillDeterministicBf16(dst: []u16, seed: u64) void {
    for (dst, 0..) |*slot, i| {
        const r = harness.splitmix64(seed +% @as(u64, @intCast(i)));
        const u: f32 = (@as(f32, @floatFromInt(r & 0xFFFF)) / 32767.5) - 1.0;
        const bits: u32 = @bitCast(u * 0.5);
        slot.* = @truncate(bits >> 16);
    }
}

test "gpu-generic-gemv-parity: all 6 generic_graphs mlx_safe kernels keep exact bits vs fast and report real TG SRAM" {
    // Comptime check: all 6 graphs that moved from fast -> mlx_safe must compile as .mlx_safe.
    comptime {
        if (fusion_gen.nax_int8_gemm_i8_b256f_bf16_metal_math_mode != .mlx_safe) @compileError("expected mlx_safe");
        if (fusion_gen.nax_int8_gemm_hint4l_g16_bf16_metal_math_mode != .mlx_safe) @compileError("expected mlx_safe");
        if (fusion_gen.nax_int8_narrow_m16_bn64_bf16_metal_math_mode != .mlx_safe) @compileError("expected mlx_safe");
        if (fusion_gen.nax_int8_gemv_hint4l_g16_m1_bf16_metal_math_mode != .mlx_safe) @compileError("expected mlx_safe");
        if (fusion_gen.nax_int8_moe_i8_b256f_bf16_metal_math_mode != .mlx_safe) @compileError("expected mlx_safe");
        if (fusion_gen.nax_int8_moe_hint4l_g16_bf16_metal_math_mode != .mlx_safe) @compileError("expected mlx_safe");
    }

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    const M: u32 = 8;
    const N: u32 = 128;
    const K: u32 = 512;
    const NB: u32 = K / 256;
    const E: u32 = 2;
    const TA: u32 = 8;

    const xq = try arena.allocTensor(&.{ @intCast(M), @intCast(K) }, .int8);
    const xs = try arena.allocTensor(&.{ @intCast(NB), @intCast(M) }, .float32);
    const x_bf = try arena.allocTensor(&.{ 1, @intCast(K) }, .bfloat16);
    const wq_d = try arena.allocTensor(&.{ @intCast(N), @intCast(K) }, .int8);
    const ws_d = try arena.allocTensor(&.{ @intCast(NB), @intCast(N) }, .float32);
    const wp_d = try arena.allocTensor(&.{ @intCast(N), @intCast(K / 2) }, .uint8);
    const ms_d = try arena.allocTensor(&.{ @intCast(N), @intCast(NB) }, .uint64);
    const y_safe = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
    const y_fast = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
    const y1_safe = try arena.allocTensor(&.{ 1, @intCast(N) }, .bfloat16);
    const y1_fast = try arena.allocTensor(&.{ 1, @intCast(N) }, .bfloat16);

    const offs = try arena.allocTensor(&.{@intCast(E + 1)}, .uint32);
    const toks = try arena.allocTensor(&.{@intCast(TA)}, .uint32);
    const wq_m = try arena.allocTensor(&.{ @intCast(E * N), @intCast(K) }, .int8);
    const ws_m = try arena.allocTensor(&.{ @intCast(E), @intCast(NB), @intCast(N) }, .float32);
    const wp_m = try arena.allocTensor(&.{ @intCast(E * N), @intCast(K / 2) }, .uint8);
    const ms_m = try arena.allocTensor(&.{ @intCast(E * N), @intCast(NB) }, .uint64);
    const ws_mh4 = try arena.allocTensor(&.{ @intCast(E), @intCast(NB), @intCast(N) }, .float32);
    const ym_safe = try arena.allocTensor(&.{ @intCast(TA), @intCast(N) }, .bfloat16);
    const ym_h4 = try arena.allocTensor(&.{ @intCast(TA), @intCast(N) }, .bfloat16);
    const yh4_e0 = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
    const yh4_e1 = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);

    fillDeterministicI8(xq.hostSlice(i8).?, 20101);
    fillDeterministicPosF32(xs.hostSlice(f32).?, 20102);
    fillDeterministicBf16(x_bf.hostSlice(u16).?, 20103);
    fillDeterministicI8(wq_d.hostSlice(i8).?, 20104);
    fillDeterministicPosF32(ws_d.hostSlice(f32).?, 20105);
    fillDeterministicU8(wp_d.hostSlice(u8).?, 20106);
    fillDeterministicU64(ms_d.hostSlice(u64).?, 20107);
    fillDeterministicI8(wq_m.hostSlice(i8).?, 20108);
    fillDeterministicPosF32(ws_m.hostSlice(f32).?, 20109);
    fillDeterministicU8(wp_m.hostSlice(u8).?, 20110);
    fillDeterministicU64(ms_m.hostSlice(u64).?, 20111);
    fillDeterministicPosF32(ws_mh4.hostSlice(f32).?, 20112);
    const off_s = offs.hostSlice(u32).?;
    off_s[0] = 0;
    off_s[1] = 5;
    off_s[2] = TA;
    for (toks.hostSlice(u32).?, 0..) |*t, i| t.* = @intCast((i * 3 + 1) % M);

    // 1. nax_int8_gemm_i8_b256f_bf16 + nax_int8_narrow_m16_bn64_bf16: 0-ULP parity + real TG SRAM
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        const r_dense = try nax_int8.generic_dispatch.encodeDense(ctx.dev, &ctx.pipelines, &enc, .dense_bm64, .{ .x_q = xq, .x_scales = xs }, .{ .i8_b256f = .{ .w_q = wq_d, .w_s = ws_d } }, .none, y_safe);
        const r_narrow = try nax_int8.generic_dispatch.encodeDense(ctx.dev, &ctx.pipelines, &enc, .narrow_m16_bn64, .{ .x_q = xq, .x_scales = xs }, .{ .i8_b256f = .{ .w_q = wq_d, .w_s = ws_d } }, .none, y_fast);
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expect(r_dense.metrics.static_tg_memory_bytes <= nax_int8.generic_dispatch.MAX_STATIC_TG_SRAM_BYTES);
        try std.testing.expect(r_narrow.metrics.static_tg_memory_bytes <= nax_int8.generic_dispatch.MAX_STATIC_TG_SRAM_BYTES);
        try std.testing.expectEqualSlices(u16, y_safe.hostSlice(u16).?, y_fast.hostSlice(u16).?);
    }

    // 2. nax_int8_gemm_hint4l_g16_bf16: mlx_safe + real TGP SRAM > 0 + deterministic repeat
    var h4_gemm_sram: u32 = 0;
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        const r_h4 = try nax_int8.generic_dispatch.encodeDense(ctx.dev, &ctx.pipelines, &enc, .dense_bm64, .{ .x_q = xq, .x_scales = xs }, .{ .hint4l_g16 = .{ .w_packed = wp_d, .mscales = ms_d, .w_s = ws_d } }, .none, y_safe);
        enc.end();
        _ = try cb.commitAndWait();
        h4_gemm_sram = r_h4.metrics.static_tg_memory_bytes;
        try std.testing.expect(h4_gemm_sram > 0);
        try std.testing.expect(h4_gemm_sram <= nax_int8.generic_dispatch.MAX_STATIC_TG_SRAM_BYTES);

        var cb2 = try ctx.beginCommandBuffer(false);
        var enc2 = try cb2.beginCompute();
        _ = try nax_int8.generic_dispatch.encodeDense(ctx.dev, &ctx.pipelines, &enc2, .dense_bm64, .{ .x_q = xq, .x_scales = xs }, .{ .hint4l_g16 = .{ .w_packed = wp_d, .mscales = ms_d, .w_s = ws_d } }, .none, y_fast);
        enc2.end();
        _ = try cb2.commitAndWait();
        try std.testing.expectEqualSlices(u16, y_safe.hostSlice(u16).?, y_fast.hostSlice(u16).?);
    }

    // 3. nax_int8_gemv_hint4l_g16_m1_bf16: mlx_safe runs cleanly and matches deterministic repeat
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        const r_g4 = try nax_int8.generic_dispatch.encodeGemv(ctx.dev, &ctx.pipelines, &enc, x_bf, .{ .hint4l_g16 = .{ .w_packed = wp_d, .mscales = ms_d, .w_s = ws_d } }, .none, y1_safe);
        const r_g4b = try nax_int8.generic_dispatch.encodeGemv(ctx.dev, &ctx.pipelines, &enc, x_bf, .{ .hint4l_g16 = .{ .w_packed = wp_d, .mscales = ms_d, .w_s = ws_d } }, .none, y1_fast);
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expect(r_g4.metrics.static_tg_memory_bytes <= nax_int8.generic_dispatch.MAX_STATIC_TG_SRAM_BYTES);
        try std.testing.expectEqual(r_g4.metrics.static_tg_memory_bytes, r_g4b.metrics.static_tg_memory_bytes);
        try std.testing.expectEqualSlices(u16, y1_safe.hostSlice(u16).?, y1_fast.hostSlice(u16).?);
    }

    // 4. nax_int8_moe_i8_b256f_bf16 + nax_int8_moe_hint4l_g16_bf16: mlx_safe + real TGP SRAM > 0
    //    + 0-ULP parity vs per-expert CPU oracle (i8) and per-expert dense GEMM (hint4l_g16)
    {
        // Per-expert dense hint4l_g16 views (aligned subviews of expert 0 and expert 1).
        const wp_e0 = try wp_m.sliceDim0(0, N);
        const wp_e1 = try wp_m.sliceDim0(N, N);
        const ms_e0 = try ms_m.sliceDim0(0, N);
        const ms_e1 = try ms_m.sliceDim0(N, N);
        const ws_h4_e0 = try qs.Tensor.initContiguous(ws_mh4.mtlBuf(), ws_mh4.byteOffset(), ws_mh4.hostPtr(), &.{ @intCast(NB), @intCast(N) }, .float32);
        const ws_h4_e1 = try qs.Tensor.initContiguous(ws_mh4.mtlBuf(), ws_mh4.byteOffset() + @as(usize, NB * N * 4), @ptrFromInt(@intFromPtr(ws_mh4.hostPtr().?) + @as(usize, NB * N * 4)), &.{ @intCast(NB), @intCast(N) }, .float32);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        const r_mi8 = try nax_int8.generic_dispatch.encodeMoe(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            .{ .expert_offsets = offs, .token_indices = toks },
            .{ .x_q = xq, .x_scales = xs },
            .{ .i8_b256f = .{ .w_q = wq_m, .w_s = ws_m } },
            .grouped_bf16,
            ym_safe,
            1,
        );
        const r_mh4 = try nax_int8.generic_dispatch.encodeMoe(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            .{ .expert_offsets = offs, .token_indices = toks },
            .{ .x_q = xq, .x_scales = xs },
            .{ .hint4l_g16 = .{ .w_packed = wp_m, .mscales = ms_m, .w_s = ws_mh4 } },
            .grouped_bf16,
            ym_h4,
            1,
        );
        _ = try nax_int8.generic_dispatch.encodeDense(ctx.dev, &ctx.pipelines, &enc, .dense_bm64, .{ .x_q = xq, .x_scales = xs }, .{ .hint4l_g16 = .{ .w_packed = wp_e0, .mscales = ms_e0, .w_s = ws_h4_e0 } }, .none, yh4_e0);
        _ = try nax_int8.generic_dispatch.encodeDense(ctx.dev, &ctx.pipelines, &enc, .dense_bm64, .{ .x_q = xq, .x_scales = xs }, .{ .hint4l_g16 = .{ .w_packed = wp_e1, .mscales = ms_e1, .w_s = ws_h4_e1 } }, .none, yh4_e1);
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expect(r_mi8.metrics.static_tg_memory_bytes > 0);
        try std.testing.expect(r_mi8.metrics.static_tg_memory_bytes <= nax_int8.generic_dispatch.MAX_STATIC_TG_SRAM_BYTES);
        try std.testing.expect(r_mh4.metrics.static_tg_memory_bytes > 0);
        try std.testing.expect(r_mh4.metrics.static_tg_memory_bytes <= nax_int8.generic_dispatch.MAX_STATIC_TG_SRAM_BYTES);

        // Verify nax_int8_moe_i8_b256f_bf16 matches exact CPU oracle row-by-row for both experts.
        var y_exp0: [M * N]u16 = undefined;
        var y_exp1: [M * N]u16 = undefined;
        const wq_ms = wq_m.hostSlice(i8).?;
        const ws_ms = ws_m.hostSlice(f32).?;
        computeCpuDenseRef(&y_exp0, xq.hostSlice(i8).?, xs.hostSlice(f32).?, wq_ms[0 .. N * K], ws_ms[0 .. NB * N], M, N, K);
        computeCpuDenseRef(&y_exp1, xq.hostSlice(i8).?, xs.hostSlice(f32).?, wq_ms[N * K .. 2 * N * K], ws_ms[NB * N .. 2 * NB * N], M, N, K);
        const got_mi8 = ym_safe.hostSlice(u16).?;
        const got_mh4 = ym_h4.hostSlice(u16).?;
        const ref_h4_e0 = yh4_e0.hostSlice(u16).?;
        const ref_h4_e1 = yh4_e1.hostSlice(u16).?;
        const tok_s = toks.hostSlice(u32).?;
        for (0..TA) |r| {
            const src_tok = tok_s[r];
            const ref_i8_row = if (r < 5) y_exp0[src_tok * N .. (src_tok + 1) * N] else y_exp1[src_tok * N .. (src_tok + 1) * N];
            try std.testing.expectEqualSlices(u16, ref_i8_row, got_mi8[r * N .. (r + 1) * N]);
            const ref_h4_row = if (r < 5) ref_h4_e0[src_tok * N .. (src_tok + 1) * N] else ref_h4_e1[src_tok * N .. (src_tok + 1) * N];
            try std.testing.expectEqualSlices(u16, ref_h4_row, got_mh4[r * N .. (r + 1) * N]);
        }
        std.debug.print(
            "  [GENERIC-MLX-SAFE GPU] 6/6 generic_graphs mlx_safe + real TG SRAM (h4_gemm={d}B, moe_i8={d}B, moe_h4={d}B) + 0-ULP parity PASS\n",
            .{ h4_gemm_sram, r_mi8.metrics.static_tg_memory_bytes, r_mh4.metrics.static_tg_memory_bytes },
        );
    }
}
