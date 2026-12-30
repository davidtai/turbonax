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
        const nsg = nax_int8.graphs.gemvNsg(mc.m);
        const grid: [3]u32 = .{ N / nax_int8.graphs.gemvBn(mc.m), 1, 1 };
        const tg: [3]u32 = .{ 32, nsg, 1 };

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

fn isBf16NonFinite(bits: u16) bool {
    return (bits & 0x7F80) == 0x7F80;
}

const FastProbeRoute = enum(u8) { metal = 0 };
const FastGemmI8Arg = enum(u8) { x_in, w_q, x_s, w_s, y_out };
const FastGemmH4Arg = enum(u8) { x_in, w_packed, mscales, x_s, w_s, y_out };
const FastGemvH4Arg = enum(u8) { x_in, w_packed, mscales, w_s, y_out };
const FastMoeI8Arg = enum(u8) { expert_offsets, token_indices, x_in, w_q, x_s, w_s, y_out };
const FastMoeH4Arg = enum(u8) { expert_offsets, token_indices, x_in, w_packed, mscales, x_s, w_s, y_out };

fn factsCountElems(f: qs.op_contract.ArgFacts) u64 {
    var n: u64 = 1;
    for (0..f.ndim) |i| n *= @as(u64, @intCast(f.shape[i]));
    return n;
}

fn makeFastProbeContract(comptime ArgT: type, comptime syms: []const [:0]const u8, comptime y_arg: ArgT) qs.op_contract.OpContract(ArgT, FastProbeRoute, void, void) {
    @setEvalBranchQuota(20000);
    const probe_dtypes = qs.op_contract.DTypeSet.fromSlice(&.{ .int8, .uint8, .uint32, .uint64, .float32, .bfloat16 });
    var args: std.enums.EnumArray(ArgT, qs.op_contract.ArgContract(FastProbeRoute)) = undefined;
    inline for (std.enums.values(ArgT)) |tag| {
        args.set(tag, .{
            .role = if (tag == y_arg) .buffer_wo else .buffer_ro,
            .required = true,
            .rank = qs.op_contract.Rank.range(1, 3),
            .dtypes = probe_dtypes,
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        });
    }
    const DimsFn = struct {
        fn check(facts: *const qs.op_contract.Facts(ArgT), _: void) qs.op_contract.Error!qs.op_contract.Need(ArgT, void) {
            var elems = std.enums.EnumArray(ArgT, u64).initFill(0);
            inline for (std.enums.values(ArgT)) |tag| {
                const af = facts.get(tag) orelse return error.InvalidShape;
                elems.set(tag, factsCountElems(af));
            }
            return .{ .dims = {}, .elems = elems };
        }
    };
    return .{
        .args = args,
        .kernels = .init(.{ .metal = syms }),
        .dims = DimsFn.check,
    };
}

const FAST_GEMM_I8_CONTRACT = makeFastProbeContract(FastGemmI8Arg, &.{
    fusion_gen.nax_int8_gemm_i8_b256f_bf16_metal_fn,
    fusion_gen.nax_int8_narrow_m16_bn64_bf16_metal_fn,
}, .y_out);
const FAST_GEMM_H4_CONTRACT = makeFastProbeContract(FastGemmH4Arg, &.{fusion_gen.nax_int8_gemm_hint4l_g16_bf16_metal_fn}, .y_out);
const FAST_GEMV_H4_CONTRACT = makeFastProbeContract(FastGemvH4Arg, &.{fusion_gen.nax_int8_gemv_hint4l_g16_m1_bf16_metal_fn}, .y_out);
const FAST_MOE_I8_CONTRACT = makeFastProbeContract(FastMoeI8Arg, &.{fusion_gen.nax_int8_moe_i8_b256f_bf16_metal_fn}, .y_out);
const FAST_MOE_H4_CONTRACT = makeFastProbeContract(FastMoeH4Arg, &.{fusion_gen.nax_int8_moe_hint4l_g16_bf16_metal_fn}, .y_out);

fn compareSafeVsFastRows(
    label: []const u8,
    safe_u16: []const u16,
    fast_u16: []const u16,
    m_rows: u32,
    n_cols: u32,
    first_nonfinite_row: u32,
) !void {
    try std.testing.expectEqual(@as(usize, m_rows) * @as(usize, n_cols), safe_u16.len);
    try std.testing.expectEqual(safe_u16.len, fast_u16.len);

    // Every finite row (normal + canceling sums) MUST have 0 differing bits between .fast and .mlx_safe.
    for (0..first_nonfinite_row) |r| {
        const base = r * n_cols;
        for (0..n_cols) |c| {
            const sv = safe_u16[base + c];
            const fv = fast_u16[base + c];
            if (sv != fv) {
                std.debug.print("  [FAIL {s}] finite row={d} col={d}: mlx_safe=0x{x:0>4} fast=0x{x:0>4}\n", .{ label, r, c, sv, fv });
                return error.TestExpectedEqual;
            }
            try std.testing.expect(!isBf16NonFinite(sv));
        }
    }

    // Non-finite rows (NaN, +Inf, -Inf): record exact differences and non-finite propagation counts.
    var nf_safe_nonfin: usize = 0;
    var nf_fast_nonfin: usize = 0;
    var nf_diffs: usize = 0;
    const nf_total: usize = @as(usize, m_rows - first_nonfinite_row) * @as(usize, n_cols);
    for (first_nonfinite_row..m_rows) |r| {
        const base = r * n_cols;
        for (0..n_cols) |c| {
            const sv = safe_u16[base + c];
            const fv = fast_u16[base + c];
            if (isBf16NonFinite(sv)) nf_safe_nonfin += 1;
            if (isBf16NonFinite(fv)) nf_fast_nonfin += 1;
            if (sv != fv) nf_diffs += 1;
        }
    }
    // Under mlx_safe every element of the NaN / +Inf / -Inf rows must stay non-finite.
    try std.testing.expectEqual(nf_total, nf_safe_nonfin);
    std.debug.print(
        "  [MLX-SAFE vs FAST] {s}: finite={d}x{d} 0-ULP (0 diffs), nonfinite_rows={d}x{d} (mlx_safe_nf={d}/{d}, fast_nf={d}/{d}, bit_diffs={d})\n",
        .{ label, first_nonfinite_row, n_cols, m_rows - first_nonfinite_row, n_cols, nf_safe_nonfin, nf_total, nf_fast_nonfin, nf_total, nf_diffs },
    );
}

test "gpu-generic-gemv-parity: all 6 generic_graphs mlx_safe vs fast on served shapes (finite, canceling, NaN, +/-Inf) + real TG SRAM" {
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

    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    // 1. Served dense_bm64 i8_b256f (GDN out_proj: M=64, N=2048, K=4096) — rows 0..58 finite random,
    //    rows 59..60 canceling sums (+127/-127), row 61 NaN scale, row 62 +Inf scale, row 63 -Inf scale.
    {
        const M: u32 = 64;
        const N: u32 = 2048;
        const K: u32 = 4096;
        const NB: u32 = K / 256;
        const xq = try arena.allocTensor(&.{ M, K }, .int8);
        const xs = try arena.allocTensor(&.{ NB, M }, .float32);
        const wq = try arena.allocTensor(&.{ N, K }, .int8);
        const ws = try arena.allocTensor(&.{ NB, N }, .float32);
        const y_safe = try arena.allocTensor(&.{ M, N }, .bfloat16);
        const y_fast = try arena.allocTensor(&.{ M, N }, .bfloat16);

        fillDeterministicI8(xq.hostSlice(i8).?, 30101);
        fillDeterministicPosF32(xs.hostSlice(f32).?, 30102);
        fillDeterministicI8(wq.hostSlice(i8).?, 30103);
        fillDeterministicPosF32(ws.hostSlice(f32).?, 30104);
        // Canceling sum rows (59, 60): identical opposite-sign blocks cancel to 0.
        const xqs = xq.hostSlice(i8).?;
        const xss = xs.hostSlice(f32).?;
        for ([_]usize{ 59, 60 }) |r| {
            for (0..NB) |g| {
                const v: i8 = if ((g & 1) == 0) 127 else -127;
                @memset(xqs[r * K + g * 256 .. r * K + (g + 1) * 256], v);
                xss[g * M + r] = 0.05;
            }
        }
        // Make even/odd weight blocks equal on col 0..63 so canceling rows cancel to exact 0.
        const wqs = wq.hostSlice(i8).?;
        const wss = ws.hostSlice(f32).?;
        for (0..64) |c| {
            for (0..NB) |g| {
                if ((g & 1) == 1) {
                    @memcpy(wqs[c * K + g * 256 .. c * K + (g + 1) * 256], wqs[c * K + (g - 1) * 256 .. c * K + g * 256]);
                    wss[g * N + c] = wss[(g - 1) * N + c];
                }
            }
        }
        // Non-finite rows: 61 = NaN, 62 = +Inf, 63 = -Inf (set on block 0; make xq non-zero so dot != 0).
        @memset(xqs[61 * K .. 64 * K], 1);
        xss[0 * M + 61] = std.math.nan(f32);
        xss[0 * M + 62] = std.math.inf(f32);
        xss[0 * M + 63] = -std.math.inf(f32);
        // Ensure w_q block 0 has non-zero sum on every col for non-finite propagation.
        for (0..N) |c| wqs[c * K + 0] = 64;

        const pso_fast = try harness.compileRuntimeMsl(&ctx, fusion_gen.nax_int8_gemm_i8_b256f_bf16_metal_msl, fusion_gen.nax_int8_gemm_i8_b256f_bf16_metal_fn, .fast);
        const f_facts: qs.op_contract.Facts(FastGemmI8Arg) = .init(.{ .x_in = xq.facts(), .w_q = wq.facts(), .x_s = xs.facts(), .w_s = ws.facts(), .y_out = y_fast.facts() });
        const fv = try qs.op_contract.validate(&FAST_GEMM_I8_CONTRACT, .metal, &f_facts, {});

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        const r_safe = try nax_int8.generic_dispatch.encodeDense(ctx.dev, &ctx.pipelines, &enc, .dense_bm64, .{ .x_q = xq, .x_scales = xs }, .{ .i8_b256f = .{ .w_q = wq, .w_s = ws } }, .none, y_safe);
        const p: nax_int8.generic_dispatch.NaxInt8GemmParams = .{ .m_dim = M, .n_dim = N, .k_dim = K };
        try enc.bindPipeline(fv.ticket(), pso_fast);
        try enc.setTensorReadOnly(xq, 0);
        try enc.setTensorReadOnly(wq, 1);
        try enc.setTensorReadOnly(xs, 2);
        try enc.setTensorReadOnly(ws, 3);
        try enc.setTensor(y_fast, 4);
        try enc.setValue(nax_int8.generic_dispatch.NaxInt8GemmParams, &p, 5);
        try enc.launchThreadgroups(fv.ticket(), r_safe.grid, r_safe.tg);
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(@as(u32, 4096), r_safe.metrics.static_tg_memory_bytes);
        try compareSafeVsFastRows("nax_int8_gemm_i8_b256f_bf16(64x2048x4096)", y_safe.hostSlice(u16).?, y_fast.hostSlice(u16).?, M, N, 61);
    }

    // 2. nax_int8_narrow_m16_bn64_bf16 (M=16, N=2048, K=2048) — rows 0..12 finite+canceling, 13=NaN, 14=+Inf, 15=-Inf.
    try arena.reset();
    {
        const M: u32 = 16;
        const N: u32 = 2048;
        const K: u32 = 2048;
        const NB: u32 = K / 256;
        const xq = try arena.allocTensor(&.{ M, K }, .int8);
        const xs = try arena.allocTensor(&.{ NB, M }, .float32);
        const wq = try arena.allocTensor(&.{ N, K }, .int8);
        const ws = try arena.allocTensor(&.{ NB, N }, .float32);
        const y_safe = try arena.allocTensor(&.{ M, N }, .bfloat16);
        const y_fast = try arena.allocTensor(&.{ M, N }, .bfloat16);

        fillDeterministicI8(xq.hostSlice(i8).?, 30201);
        fillDeterministicPosF32(xs.hostSlice(f32).?, 30202);
        fillDeterministicI8(wq.hostSlice(i8).?, 30203);
        fillDeterministicPosF32(ws.hostSlice(f32).?, 30204);
        const xqs = xq.hostSlice(i8).?;
        const xss = xs.hostSlice(f32).?;
        const wqs = wq.hostSlice(i8).?;
        const wss = ws.hostSlice(f32).?;
        for (0..NB) |g| {
            @memset(xqs[12 * K + g * 256 .. 12 * K + (g + 1) * 256], if ((g & 1) == 0) 127 else -127);
            xss[g * M + 12] = 0.05;
        }
        for (0..64) |c| {
            for (0..NB) |g| {
                if ((g & 1) == 1) {
                    @memcpy(wqs[c * K + g * 256 .. c * K + (g + 1) * 256], wqs[c * K + (g - 1) * 256 .. c * K + g * 256]);
                    wss[g * N + c] = wss[(g - 1) * N + c];
                }
            }
        }
        @memset(xqs[13 * K .. 16 * K], 1);
        for (0..N) |c| wqs[c * K + 0] = 64;
        xss[0 * M + 13] = std.math.nan(f32);
        xss[0 * M + 14] = std.math.inf(f32);
        xss[0 * M + 15] = -std.math.inf(f32);

        const pso_fast = try harness.compileRuntimeMsl(&ctx, fusion_gen.nax_int8_narrow_m16_bn64_bf16_metal_msl, fusion_gen.nax_int8_narrow_m16_bn64_bf16_metal_fn, .fast);
        const f_facts: qs.op_contract.Facts(FastGemmI8Arg) = .init(.{ .x_in = xq.facts(), .w_q = wq.facts(), .x_s = xs.facts(), .w_s = ws.facts(), .y_out = y_fast.facts() });
        const fv = try qs.op_contract.validate(&FAST_GEMM_I8_CONTRACT, .metal, &f_facts, {});

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        const r_safe = try nax_int8.generic_dispatch.encodeDense(ctx.dev, &ctx.pipelines, &enc, .narrow_m16_bn64, .{ .x_q = xq, .x_scales = xs }, .{ .i8_b256f = .{ .w_q = wq, .w_s = ws } }, .none, y_safe);
        const p: nax_int8.generic_dispatch.NaxInt8GemmParams = .{ .m_dim = M, .n_dim = N, .k_dim = K };
        try enc.bindPipeline(fv.ticket(), pso_fast);
        try enc.setTensorReadOnly(xq, 0);
        try enc.setTensorReadOnly(wq, 1);
        try enc.setTensorReadOnly(xs, 2);
        try enc.setTensorReadOnly(ws, 3);
        try enc.setTensor(y_fast, 4);
        try enc.setValue(nax_int8.generic_dispatch.NaxInt8GemmParams, &p, 5);
        try enc.launchThreadgroups(fv.ticket(), r_safe.grid, r_safe.tg);
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(@as(u32, 12288), r_safe.metrics.static_tg_memory_bytes);
        try compareSafeVsFastRows("nax_int8_narrow_m16_bn64_bf16(16x2048x2048)", y_safe.hostSlice(u16).?, y_fast.hostSlice(u16).?, M, N, 13);
    }

    // 3. nax_int8_gemm_hint4l_g16_bf16 (M=64, N=2048, K=2048) — finite + canceling + NaN/+Inf/-Inf.
    try arena.reset();
    {
        const M: u32 = 64;
        const N: u32 = 2048;
        const K: u32 = 2048;
        const NB: u32 = K / 256;
        const xq = try arena.allocTensor(&.{ M, K }, .int8);
        const xs = try arena.allocTensor(&.{ NB, M }, .float32);
        const wp = try arena.allocTensor(&.{ N, K / 2 }, .uint8);
        const ms = try arena.allocTensor(&.{ N, NB }, .uint64);
        const ws = try arena.allocTensor(&.{ NB, N }, .float32);
        const y_safe = try arena.allocTensor(&.{ M, N }, .bfloat16);
        const y_fast = try arena.allocTensor(&.{ M, N }, .bfloat16);

        fillDeterministicI8(xq.hostSlice(i8).?, 30301);
        fillDeterministicPosF32(xs.hostSlice(f32).?, 30302);
        fillDeterministicU8(wp.hostSlice(u8).?, 30303);
        fillDeterministicU64(ms.hostSlice(u64).?, 30304);
        fillDeterministicPosF32(ws.hostSlice(f32).?, 30305);
        const xqs = xq.hostSlice(i8).?;
        const xss = xs.hostSlice(f32).?;
        const wps = wp.hostSlice(u8).?;
        const mss = ms.hostSlice(u64).?;
        const wss = ws.hostSlice(f32).?;
        for (0..NB) |g| {
            @memset(xqs[60 * K + g * 256 .. 60 * K + (g + 1) * 256], if ((g & 1) == 0) 127 else -127);
            xss[g * M + 60] = 0.05;
        }
        for (0..64) |c| {
            for (0..NB) |g| {
                if ((g & 1) == 1) {
                    @memcpy(wps[c * (K / 2) + g * 128 .. c * (K / 2) + (g + 1) * 128], wps[c * (K / 2) + (g - 1) * 128 .. c * (K / 2) + g * 128]);
                    mss[c * NB + g] = mss[c * NB + (g - 1)];
                    wss[g * N + c] = wss[(g - 1) * N + c];
                }
            }
        }
        // Make block 0 all positive LUT nibble 0xFF so dot != 0 on non-finite rows 61..63.
        @memset(xqs[61 * K .. 64 * K], 1);
        for (0..N) |c| @memset(wps[c * (K / 2) .. c * (K / 2) + 128], 0xFF);
        xss[0 * M + 61] = std.math.nan(f32);
        xss[0 * M + 62] = std.math.inf(f32);
        xss[0 * M + 63] = -std.math.inf(f32);

        const pso_fast = try harness.compileRuntimeMsl(&ctx, fusion_gen.nax_int8_gemm_hint4l_g16_bf16_metal_msl, fusion_gen.nax_int8_gemm_hint4l_g16_bf16_metal_fn, .fast);
        const f_facts: qs.op_contract.Facts(FastGemmH4Arg) = .init(.{ .x_in = xq.facts(), .w_packed = wp.facts(), .mscales = ms.facts(), .x_s = xs.facts(), .w_s = ws.facts(), .y_out = y_fast.facts() });
        const fv = try qs.op_contract.validate(&FAST_GEMM_H4_CONTRACT, .metal, &f_facts, {});

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        const r_safe = try nax_int8.generic_dispatch.encodeDense(ctx.dev, &ctx.pipelines, &enc, .dense_bm64, .{ .x_q = xq, .x_scales = xs }, .{ .hint4l_g16 = .{ .w_packed = wp, .mscales = ms, .w_s = ws } }, .none, y_safe);
        const p: nax_int8.generic_dispatch.NaxInt8GemmParams = .{ .m_dim = M, .n_dim = N, .k_dim = K };
        try enc.bindPipeline(fv.ticket(), pso_fast);
        try enc.setTensorReadOnly(xq, 0);
        try enc.setTensorReadOnly(wp, 1);
        try enc.setTensorReadOnly(ms, 2);
        try enc.setTensorReadOnly(xs, 3);
        try enc.setTensorReadOnly(ws, 4);
        try enc.setTensor(y_fast, 5);
        try enc.setValue(nax_int8.generic_dispatch.NaxInt8GemmParams, &p, 6);
        try enc.launchThreadgroups(fv.ticket(), r_safe.grid, r_safe.tg);
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(@as(u32, 14336), r_safe.metrics.static_tg_memory_bytes);
        try compareSafeVsFastRows("nax_int8_gemm_hint4l_g16_bf16(64x2048x2048)", y_safe.hostSlice(u16).?, y_fast.hostSlice(u16).?, M, N, 61);
    }

    // 4. nax_int8_gemv_hint4l_g16_m1_bf16 (M=1, N=2048, K=2048) — finite, canceling, NaN, +Inf, -Inf runs.
    try arena.reset();
    {
        const N: u32 = 2048;
        const K: u32 = 2048;
        const NB: u32 = K / 256;
        const x_bf = try arena.allocTensor(&.{ 1, K }, .bfloat16);
        const wp = try arena.allocTensor(&.{ N, K / 2 }, .uint8);
        const ms = try arena.allocTensor(&.{ N, NB }, .uint64);
        const ws = try arena.allocTensor(&.{ NB, N }, .float32);
        const y_safe = try arena.allocTensor(&.{ 1, N }, .bfloat16);
        const y_fast = try arena.allocTensor(&.{ 1, N }, .bfloat16);

        fillDeterministicU8(wp.hostSlice(u8).?, 30401);
        fillDeterministicU64(ms.hostSlice(u64).?, 30402);
        fillDeterministicPosF32(ws.hostSlice(f32).?, 30403);
        const wps = wp.hostSlice(u8).?;
        for (0..N) |c| @memset(wps[c * (K / 2) .. c * (K / 2) + 128], 0xFF);

        const pso_fast = try harness.compileRuntimeMsl(&ctx, fusion_gen.nax_int8_gemv_hint4l_g16_m1_bf16_metal_msl, fusion_gen.nax_int8_gemv_hint4l_g16_m1_bf16_metal_fn, .fast);
        const f_facts: qs.op_contract.Facts(FastGemvH4Arg) = .init(.{ .x_in = x_bf.facts(), .w_packed = wp.facts(), .mscales = ms.facts(), .w_s = ws.facts(), .y_out = y_fast.facts() });
        const fv = try qs.op_contract.validate(&FAST_GEMV_H4_CONTRACT, .metal, &f_facts, {});

        const cases = [_]struct { name: []const u8, kind: enum { finite, canceling, nan, pos_inf, neg_inf } }{
            .{ .name = "nax_int8_gemv_hint4l_g16_m1_bf16(1x2048x2048,finite)", .kind = .finite },
            .{ .name = "nax_int8_gemv_hint4l_g16_m1_bf16(1x2048x2048,canceling)", .kind = .canceling },
            .{ .name = "nax_int8_gemv_hint4l_g16_m1_bf16(1x2048x2048,nan)", .kind = .nan },
            .{ .name = "nax_int8_gemv_hint4l_g16_m1_bf16(1x2048x2048,pos_inf)", .kind = .pos_inf },
            .{ .name = "nax_int8_gemv_hint4l_g16_m1_bf16(1x2048x2048,neg_inf)", .kind = .neg_inf },
        };
        for (cases) |cs| {
            const xbs = x_bf.hostSlice(u16).?;
            switch (cs.kind) {
                .finite => fillDeterministicBf16(xbs, 30410),
                .canceling => {
                    for (0..K) |k| xbs[k] = if ((k & 1) == 0) 0x3F80 else 0xBF80; // +1.0 / -1.0
                },
                .nan => {
                    @memset(xbs, 0x3F80);
                    xbs[0] = 0x7FC0; // qNaN
                },
                .pos_inf => {
                    @memset(xbs, 0x3F80);
                    xbs[0] = 0x7F80; // +Inf
                },
                .neg_inf => {
                    @memset(xbs, 0x3F80);
                    xbs[0] = 0xFF80; // -Inf
                },
            }
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            const r_safe = try nax_int8.generic_dispatch.encodeGemv(ctx.dev, &ctx.pipelines, &enc, x_bf, .{ .hint4l_g16 = .{ .w_packed = wp, .mscales = ms, .w_s = ws } }, .none, y_safe);
            const p: nax_int8.generic_dispatch.NaxInt8GemmParams = .{ .m_dim = 1, .n_dim = N, .k_dim = K };
            try enc.bindPipeline(fv.ticket(), pso_fast);
            try enc.setTensorReadOnly(x_bf, 0);
            try enc.setTensorReadOnly(wp, 1);
            try enc.setTensorReadOnly(ms, 2);
            try enc.setTensorReadOnly(ws, 3);
            try enc.setTensor(y_fast, 4);
            try enc.setValue(nax_int8.generic_dispatch.NaxInt8GemmParams, &p, 5);
            try enc.launchThreadgroups(fv.ticket(), r_safe.grid, r_safe.tg);
            enc.end();
            _ = try cb.commitAndWait();

            try std.testing.expectEqual(@as(u32, 1024), r_safe.metrics.static_tg_memory_bytes);
            if (cs.kind == .finite or cs.kind == .canceling) {
                try compareSafeVsFastRows(cs.name, y_safe.hostSlice(u16).?, y_fast.hostSlice(u16).?, 1, N, 1);
            } else {
                try compareSafeVsFastRows(cs.name, y_safe.hostSlice(u16).?, y_fast.hostSlice(u16).?, 1, N, 0);
            }
        }
    }

    // 5. Served MoE i8_b256f + hint4l_g16 (E=16, TA=128, N=1024, K=2048) — finite, canceling, NaN/+Inf/-Inf.
    try arena.reset();
    {
        const E: u32 = 16;
        const M_TOK: u32 = 16;
        const TA: u32 = 128; // 8 assignments per expert
        const N: u32 = 1024;
        const K: u32 = 2048;
        const NB: u32 = K / 256;
        const offs = try arena.allocTensor(&.{E + 1}, .uint32);
        const toks = try arena.allocTensor(&.{TA}, .uint32);
        const xq = try arena.allocTensor(&.{ M_TOK, K }, .int8);
        const xs = try arena.allocTensor(&.{ NB, M_TOK }, .float32);
        const wq_m = try arena.allocTensor(&.{ E * N, K }, .int8);
        const ws_m = try arena.allocTensor(&.{ E, NB, N }, .float32);
        const wp_m = try arena.allocTensor(&.{ E * N, K / 2 }, .uint8);
        const ms_m = try arena.allocTensor(&.{ E * N, NB }, .uint64);
        const y_i8_safe = try arena.allocTensor(&.{ TA, N }, .bfloat16);
        const y_i8_fast = try arena.allocTensor(&.{ TA, N }, .bfloat16);
        const y_h4_safe = try arena.allocTensor(&.{ TA, N }, .bfloat16);
        const y_h4_fast = try arena.allocTensor(&.{ TA, N }, .bfloat16);

        fillDeterministicI8(xq.hostSlice(i8).?, 30501);
        fillDeterministicPosF32(xs.hostSlice(f32).?, 30502);
        fillDeterministicI8(wq_m.hostSlice(i8).?, 30503);
        fillDeterministicPosF32(ws_m.hostSlice(f32).?, 30504);
        fillDeterministicU8(wp_m.hostSlice(u8).?, 30505);
        fillDeterministicU64(ms_m.hostSlice(u64).?, 30506);

        // Token 12 = canceling, tokens 13/14/15 = NaN/+Inf/-Inf; route them strictly into the last expert (rows 120..127).
        const xqs = xq.hostSlice(i8).?;
        const xss = xs.hostSlice(f32).?;
        for (0..NB) |g| {
            @memset(xqs[12 * K + g * 256 .. 12 * K + (g + 1) * 256], if ((g & 1) == 0) 127 else -127);
            xss[g * M_TOK + 12] = 0.05;
        }
        @memset(xqs[13 * K .. 16 * K], 1);
        xss[0 * M_TOK + 13] = std.math.nan(f32);
        xss[0 * M_TOK + 14] = std.math.inf(f32);
        xss[0 * M_TOK + 15] = -std.math.inf(f32);
        const wqms = wq_m.hostSlice(i8).?;
        const wpms = wp_m.hostSlice(u8).?;
        for (0..E * N) |c| {
            wqms[c * K + 0] = 64;
            @memset(wpms[c * (K / 2) .. c * (K / 2) + 128], 0xFF);
        }

        const off_s = offs.hostSlice(u32).?;
        for (0..E + 1) |e| off_s[e] = @intCast(e * 8);
        const tok_s = toks.hostSlice(u32).?;
        for (0..120) |i| tok_s[i] = @intCast(i % 13); // tokens 0..12 (all finite + canceling)
        for (120..125) |i| tok_s[i] = @intCast(i % 13);
        tok_s[125] = 13; // NaN
        tok_s[126] = 14; // +Inf
        tok_s[127] = 15; // -Inf

        const pso_i8_fast = try harness.compileRuntimeMsl(&ctx, fusion_gen.nax_int8_moe_i8_b256f_bf16_metal_msl, fusion_gen.nax_int8_moe_i8_b256f_bf16_metal_fn, .fast);
        const pso_h4_fast = try harness.compileRuntimeMsl(&ctx, fusion_gen.nax_int8_moe_hint4l_g16_bf16_metal_msl, fusion_gen.nax_int8_moe_hint4l_g16_bf16_metal_fn, .fast);
        const fi8: qs.op_contract.Facts(FastMoeI8Arg) = .init(.{ .expert_offsets = offs.facts(), .token_indices = toks.facts(), .x_in = xq.facts(), .w_q = wq_m.facts(), .x_s = xs.facts(), .w_s = ws_m.facts(), .y_out = y_i8_fast.facts() });
        const fh4: qs.op_contract.Facts(FastMoeH4Arg) = .init(.{ .expert_offsets = offs.facts(), .token_indices = toks.facts(), .x_in = xq.facts(), .w_packed = wp_m.facts(), .mscales = ms_m.facts(), .x_s = xs.facts(), .w_s = ws_m.facts(), .y_out = y_h4_fast.facts() });
        const vi8 = try qs.op_contract.validate(&FAST_MOE_I8_CONTRACT, .metal, &fi8, {});
        const vh4 = try qs.op_contract.validate(&FAST_MOE_H4_CONTRACT, .metal, &fh4, {});

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        const r_mi8 = try nax_int8.generic_dispatch.encodeMoe(ctx.dev, &ctx.pipelines, &enc, .{ .expert_offsets = offs, .token_indices = toks }, .{ .x_q = xq, .x_scales = xs }, .{ .i8_b256f = .{ .w_q = wq_m, .w_s = ws_m } }, .grouped_bf16, y_i8_safe, 1);
        const r_mh4 = try nax_int8.generic_dispatch.encodeMoe(ctx.dev, &ctx.pipelines, &enc, .{ .expert_offsets = offs, .token_indices = toks }, .{ .x_q = xq, .x_scales = xs }, .{ .hint4l_g16 = .{ .w_packed = wp_m, .mscales = ms_m, .w_s = ws_m } }, .grouped_bf16, y_h4_safe, 1);

        const mp: nax_int8.generic_dispatch.NaxInt8MoeParams = .{ .num_experts = E, .num_tokens = M_TOK, .total_assignments = TA, .n_dim = N, .k_dim = K };
        try enc.bindPipeline(vi8.ticket(), pso_i8_fast);
        try enc.setTensorReadOnly(offs, 0);
        try enc.setTensorReadOnly(toks, 1);
        try enc.setTensorReadOnly(xq, 2);
        try enc.setTensorReadOnly(wq_m, 3);
        try enc.setTensorReadOnly(xs, 4);
        try enc.setTensorReadOnly(ws_m, 5);
        try enc.setTensor(y_i8_fast, 6);
        try enc.setValue(nax_int8.generic_dispatch.NaxInt8MoeParams, &mp, 7);
        try enc.launchThreadgroups(vi8.ticket(), r_mi8.grid, r_mi8.tg);

        try enc.bindPipeline(vh4.ticket(), pso_h4_fast);
        try enc.setTensorReadOnly(offs, 0);
        try enc.setTensorReadOnly(toks, 1);
        try enc.setTensorReadOnly(xq, 2);
        try enc.setTensorReadOnly(wp_m, 3);
        try enc.setTensorReadOnly(ms_m, 4);
        try enc.setTensorReadOnly(xs, 5);
        try enc.setTensorReadOnly(ws_m, 6);
        try enc.setTensor(y_h4_fast, 7);
        try enc.setValue(nax_int8.generic_dispatch.NaxInt8MoeParams, &mp, 8);
        try enc.launchThreadgroups(vh4.ticket(), r_mh4.grid, r_mh4.tg);
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(@as(u32, 10752), r_mi8.metrics.static_tg_memory_bytes);
        try std.testing.expectEqual(@as(u32, 10752), r_mh4.metrics.static_tg_memory_bytes);
        try compareSafeVsFastRows("nax_int8_moe_i8_b256f_bf16(E=16,TA=128,1024x2048)", y_i8_safe.hostSlice(u16).?, y_i8_fast.hostSlice(u16).?, TA, N, 125);
        try compareSafeVsFastRows("nax_int8_moe_hint4l_g16_bf16(E=16,TA=128,1024x2048)", y_h4_safe.hostSlice(u16).?, y_h4_fast.hostSlice(u16).?, TA, N, 125);
    }
}

test "gpu-generic-gemv-parity: every generic_dispatch staticSmemBytes matches live Metal PSO" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    const graph_ids = [_][]const u8{
        "nax_int8_gemm_i8_b256f_bf16",
        "nax_int8_gemm_hint4l_g16_bf16",
        "nax_int8_narrow_m16_bn64_bf16",
        "nax_int8_gemv_hint4l_g16_m1_bf16",
        "nax_int8_moe_i8_b256f_bf16",
        "nax_int8_moe_hint4l_g16_bf16",
        "nax_int8_moe_i8_b256f_scatter_det_i32",
        "nax_int8_moe_hint4l_g16_scatter_det_i32",
        "nax_int8_moe_i8_b256f_scatter_det5",
        "nax_int8_moe_hint4l_g16_scatter_det5",
    };

    inline for (graph_ids) |id| {
        const pso = try harness.compileRuntimeMsl(
            &ctx,
            @field(fusion_gen, id ++ "_metal_msl"),
            @field(fusion_gen, id ++ "_metal_fn"),
            @field(fusion_gen, id ++ "_metal_math_mode"),
        );
        if (pso.staticThreadgroupMemoryLength()) |reported| {
            const want = comptime nax_int8.generic_dispatch.staticSmemBytes(id);
            if (reported != want) {
                std.debug.print("FAIL staticSmemBytes mismatch for {s}: table={d} reported={d}\n", .{ id, want, reported });
                return error.StaticSmemMismatch;
            }
        }
    }
}
