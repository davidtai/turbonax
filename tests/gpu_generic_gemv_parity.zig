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
            // Swapped-slot mutant: validate the real GEMV contract, then swap slots 1 and 2 on the encoder.
            const mut_facts: qs.op_contract.Facts(nax_int8.dispatch.GemvArg) = .init(.{
                .x_in = x_rot.facts(),
                .w_q = wq_pad.view.facts(),
                .w_s = ws_pad.view.facts(),
                .y_out = y_mut.view.facts(),
            });
            const mut_v = try qs.op_contract.validate(&nax_int8.dispatch.GEMV_CONTRACT, .metal, &mut_facts, {});
            try enc.bindPipeline(mut_v.ticket(), pso);
            try enc.setTensorReadOnly(x_rot, 0);
            try enc.setTensorReadOnly(ws_pad.view, 1);
            try enc.setTensorReadOnly(wq_pad.view, 2);
            try enc.setTensor(y_mut.view, 3);
            try enc.setValue(nax_int8.graphs.GemvParams, &p, 4);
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
