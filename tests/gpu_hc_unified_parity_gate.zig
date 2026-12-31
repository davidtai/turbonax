// SPDX-License-Identifier: Apache-2.0
//! Live GPU 0-ULP Parity, Row-Invariance (`M = 2..8` and chunked `M = 9, 12, 16` == sequential `M = 1`),
//! Canceling-Sum Reduction-Order Proof, and Mutant Kill Gate for Unified Hyper-Connections
//! (`HcL1UnifiedCore` + `HcL2UnifiedCore`, `BM = 1..8`, `M = 1..16` chunked, `grid.z == 1`)
//! across served HC formats: HINT8 and oQ4e (`AffineQ8G64`).
//!
//! Note: HINT4L checkpoints store all 81 HC blocks as INT8 on disk (`qwen4` `model_weights.zig:1935-1970`)
//! and therefore use `.hint8` HC graphs (the 6 dead `.hint4l` HC graphs were dropped).
//!
//! Verifies:
//!   1. HINT8 (`M = 1..8`, `{no_write, write} x {no_inj, inj}`, `{Bf16Identity, Fwht256Rot}`):
//!      0-ULP bit-exact against dedicated `encodeHcL1Fast` + `encodeHcL2U2v` (+ CPU FWHT256 oracle for `mixed_rot`).
//!   2. oQ4e Affine Q8-G64 (`M = 1..8`, `{no_write, write} x {no_inj, inj}`):
//!      0-ULP bit-exact against dedicated `encodeHcAffineQ8G64L1` + `encodeHcAffineQ8G64L2` (`grid.z == 1`).
//!   3. Rule 1 Row Invariance (`M = 2..8` row `r` == sequential `M = 1` row `0` at 0-ULP) for both quants.
//!   4. Chunked `M = 9, 12, 16` (zero new pipelines) 0-ULP parity for both `.hint8` and `.q8g64` (L1 + L2)
//!      + canceling-sum reduction-order stress round + `M == 0` / `M == 17` fail-closed refusal.
//!   5. Sentinel guard tails untouched on every output buffer; GPU 1-bit scale & compiled shader mutants caught loudly.

const std = @import("std");
const qs = @import("quicksilver");
const hc = @import("turbonax_hc");
const quant_mod = @import("turbonax_quant");
const sign_lut = @import("sign_lut");
const harness = @import("gpu_gate_harness.zig");
const n4 = @import("n4_sha256_fixture.zig");

const HC: usize = 4;
const H: usize = 2048;
const K: usize = HC * H; // 8192
const R: usize = 256;
const MAX_M: usize = 8; // Max rows per single kernel launch / FC specialization
const MAX_DISPATCH_M: usize = 16; // Max rows via 8-row chunking in encodeHcL1Unified/encodeHcL2Unified
const GUARD_ELEMS: usize = 256;
const SENTINEL_BF16: u16 = 0xA5A5;
const SENTINEL_F32: u32 = 0xA5A5A5A5;

fn splitmix64Next(seed: u64, idx1: u64) u64 {
    var z: u64 = seed +% idx1 *% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

fn f32ToBf16Bits(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    const lsb: u32 = (bits >> 16) & 1;
    const rounded: u32 = bits +% 0x7FFF +% lsb;
    return @intCast(rounded >> 16);
}

fn bf16BitsToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn fillBf16(dst: []u16, seed: u64, scale: f32) void {
    for (dst, 0..) |*elem, i| {
        const r = splitmix64Next(seed, @as(u64, @intCast(i)) + 1);
        const u: f32 = @floatFromInt(r & 0xFFFF);
        elem.* = f32ToBf16Bits(((u / 32768.0) - 1.0) * scale);
    }
}

fn fillF32(dst: []f32, seed: u64, scale: f32) void {
    for (dst, 0..) |*elem, i| {
        const r = splitmix64Next(seed, @as(u64, @intCast(i)) + 1);
        const u: f32 = @floatFromInt(r & 0xFFFF);
        elem.* = ((u / 32768.0) - 1.0) * scale;
    }
}

fn fillI8(dst: []i8, seed: u64) void {
    for (dst, 0..) |*elem, i| {
        const r = splitmix64Next(seed, @as(u64, @intCast(i)) + 1);
        const v: i32 = @as(i32, @intCast(r % 255)) - 127;
        elem.* = @intCast(v);
    }
}

fn fillU32(dst: []u32, seed: u64) void {
    for (dst, 0..) |*elem, i| {
        elem.* = @truncate(splitmix64Next(seed, @as(u64, @intCast(i)) + 1));
    }
}

fn fillBf16BiasCentered(dst: []u16, scales: []const u16, seed: u64, jitter: f32) void {
    for (dst, scales, 0..) |*elem, s_u16, i| {
        const s_f32 = bf16BitsToF32(s_u16);
        const r = splitmix64Next(seed, @as(u64, @intCast(i)) + 1);
        const u: f32 = @floatFromInt(r & 0xFFFF);
        const jit: f32 = ((u / 32768.0) - 1.0) * jitter;
        elem.* = f32ToBf16Bits(-127.5 * s_f32 + jit);
    }
}

fn cpuFwht256RowExact(src_bf16: []const u16, dst_bf16: []u16, m_rows: usize) void {
    const inv_s256: f32 = @bitCast(@as(u32, 0x3D800000));
    for (0..m_rows) |row| {
        for (0..H / 256) |blk| {
            var v: [256]f32 = undefined;
            for (0..256) |i| {
                const k = blk * 256 + i;
                const f = bf16BitsToF32(src_bf16[row * H + k]);
                v[i] = if (sign_lut.splitmixSignBit(@intCast(k)) != 0) -f else f;
            }
            var step: usize = 1;
            while (step < 256) : (step <<= 1) {
                var i: usize = 0;
                while (i < 256) : (i += step * 2) {
                    for (0..step) |j| {
                        const p = v[i + j];
                        const q = v[i + j + step];
                        v[i + j] = p + q;
                        v[i + j + step] = p - q;
                    }
                }
            }
            for (0..256) |i| {
                dst_bf16[row * H + blk * 256 + i] = f32ToBf16Bits(v[i] * inv_s256);
            }
        }
    }
}

fn allocGuardedBf16(arena: *qs.Arena, shape: []const i32) !qs.Tensor {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const backing = try arena.allocTensor(&.{@intCast(n + GUARD_ELEMS)}, .bfloat16);
    @memset(backing.hostSlice(u16).?, SENTINEL_BF16);
    return qs.Tensor.initContiguous(backing.mtlBuf(), backing.byteOffset(), backing.hostPtr(), shape, .bfloat16);
}

fn allocGuardedF32(arena: *qs.Arena, shape: []const i32) !qs.Tensor {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const backing = try arena.allocTensor(&.{@intCast(n + GUARD_ELEMS)}, .float32);
    @memset(backing.hostSlice(u32).?, SENTINEL_F32);
    return qs.Tensor.initContiguous(backing.mtlBuf(), backing.byteOffset(), backing.hostPtr(), shape, .float32);
}

fn resetGuardedBf16(t: qs.Tensor) void {
    const n: usize = @intCast(t.elemCount());
    const p: [*]u16 = @ptrCast(@alignCast(t.hostPtr().?));
    @memset(p[0 .. n + GUARD_ELEMS], SENTINEL_BF16);
}

fn resetGuardedF32(t: qs.Tensor) void {
    const n: usize = @intCast(t.elemCount());
    const p: [*]u32 = @ptrCast(@alignCast(t.hostPtr().?));
    @memset(p[0 .. n + GUARD_ELEMS], SENTINEL_F32);
}

const CheckCtx = struct {
    phase: []const u8,
    quant: hc.HcQuant,
    m: u32,
    with_write: bool,
    with_inj: bool,
    output: []const u8,
};

fn checkGuardBf16(ctx: CheckCtx, t: qs.Tensor) !void {
    const n: usize = @intCast(t.elemCount());
    const p: [*]const u16 = @ptrCast(@alignCast(t.hostPtr().?));
    for (p[n .. n + GUARD_ELEMS], 0..) |v, gi| {
        if (v != SENTINEL_BF16) {
            std.debug.print(
                "FAIL [{s}] pack={s} M={d} write={} inj={} output={s}: BF16 guard tail corrupted at +{d} (got=0x{x:0>4} expected=0x{x:0>4})\n",
                .{ ctx.phase, @tagName(ctx.quant), ctx.m, ctx.with_write, ctx.with_inj, ctx.output, gi, v, SENTINEL_BF16 },
            );
            return error.GuardTailCorrupted;
        }
    }
}

fn checkGuardF32(ctx: CheckCtx, t: qs.Tensor) !void {
    const n: usize = @intCast(t.elemCount());
    const p: [*]const u32 = @ptrCast(@alignCast(t.hostPtr().?));
    for (p[n .. n + GUARD_ELEMS], 0..) |v, gi| {
        if (v != SENTINEL_F32) {
            std.debug.print(
                "FAIL [{s}] pack={s} M={d} write={} inj={} output={s}: F32 guard tail corrupted at +{d} (got=0x{x:0>8} expected=0x{x:0>8})\n",
                .{ ctx.phase, @tagName(ctx.quant), ctx.m, ctx.with_write, ctx.with_inj, ctx.output, gi, v, SENTINEL_F32 },
            );
            return error.GuardTailCorrupted;
        }
    }
}

fn expectBitsEqU16(ctx: CheckCtx, a: []const u16, b: []const u16) !void {
    if (a.len != b.len) {
        std.debug.print(
            "FAIL [{s}] pack={s} M={d} write={} inj={} output={s}: len mismatch got={d} ref={d}\n",
            .{ ctx.phase, @tagName(ctx.quant), ctx.m, ctx.with_write, ctx.with_inj, ctx.output, a.len, b.len },
        );
        return error.LengthMismatch;
    }
    var diff_count: usize = 0;
    var first_idx: usize = 0;
    var first_got: u16 = 0;
    var first_ref: u16 = 0;
    for (a, b, 0..) |va, vb, i| {
        if (va != vb) {
            if (diff_count == 0) {
                first_idx = i;
                first_got = va;
                first_ref = vb;
            }
            diff_count += 1;
        }
    }
    if (diff_count > 0) {
        std.debug.print(
            "FAIL [{s}] pack={s} M={d} write={} inj={} output={s}: {d}/{d} BF16 mismatches; first idx={d} got=0x{x:0>4} ({d:.6}) ref=0x{x:0>4} ({d:.6})\n",
            .{
                ctx.phase,
                @tagName(ctx.quant),
                ctx.m,
                ctx.with_write,
                ctx.with_inj,
                ctx.output,
                diff_count,
                a.len,
                first_idx,
                first_got,
                bf16BitsToF32(first_got),
                first_ref,
                bf16BitsToF32(first_ref),
            },
        );
        return error.BitMismatch;
    }
}

fn expectBitsEqU32(ctx: CheckCtx, a: []const u32, b: []const u32) !void {
    if (a.len != b.len) {
        std.debug.print(
            "FAIL [{s}] pack={s} M={d} write={} inj={} output={s}: len mismatch got={d} ref={d}\n",
            .{ ctx.phase, @tagName(ctx.quant), ctx.m, ctx.with_write, ctx.with_inj, ctx.output, a.len, b.len },
        );
        return error.LengthMismatch;
    }
    var diff_count: usize = 0;
    var first_idx: usize = 0;
    var first_got: u32 = 0;
    var first_ref: u32 = 0;
    for (a, b, 0..) |va, vb, i| {
        if (va != vb) {
            if (diff_count == 0) {
                first_idx = i;
                first_got = va;
                first_ref = vb;
            }
            diff_count += 1;
        }
    }
    if (diff_count > 0) {
        const got_f: f32 = @bitCast(first_got);
        const ref_f: f32 = @bitCast(first_ref);
        std.debug.print(
            "FAIL [{s}] pack={s} M={d} write={} inj={} output={s}: {d}/{d} F32 mismatches; first idx={d} got=0x{x:0>8} ({d:.6}) ref=0x{x:0>8} ({d:.6})\n",
            .{
                ctx.phase,
                @tagName(ctx.quant),
                ctx.m,
                ctx.with_write,
                ctx.with_inj,
                ctx.output,
                diff_count,
                a.len,
                first_idx,
                first_got,
                got_f,
                first_ref,
                ref_f,
            },
        );
        return error.BitMismatch;
    }
}

fn viewSlice(t: qs.Tensor, shape: []const i32, dt: qs.DType) !qs.Tensor {
    return qs.Tensor.initContiguous(t.mtlBuf(), t.byteOffset(), t.hostPtr(), shape, dt);
}

fn viewRowSliceBf16(t: qs.Tensor, row: usize, row_elems: usize, shape: []const i32) !qs.Tensor {
    const byte_off = t.byteOffset() + row * row_elems * 2;
    const base_p: [*]u8 = @ptrCast(t.hostPtr().?);
    return qs.Tensor.initContiguous(t.mtlBuf(), byte_off, base_p + row * row_elems * 2, shape, .bfloat16);
}

test "gpu-hc-unified-parity: HINT8 + oQ4e 0-ULP parity vs dedicated HC kernels, fused Fwht256Rot, BM=1..8 row invariance, and mutant kills" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(96 * 1024 * 1024);
    defer arena.deinit();

    // Shared deterministic inputs for M = 1..8
    const h_in_full = try arena.allocTensor(&.{ MAX_M, HC, H }, .bfloat16);
    const norm_w = try arena.allocTensor(&.{ HC, H }, .bfloat16);
    const prev_out_full = try arena.allocTensor(&.{ MAX_M, H }, .bfloat16);
    const prev_inj_full = try arena.allocTensor(&.{ MAX_M, HC }, .bfloat16);
    fillBf16(h_in_full.hostSlice(u16).?, 0x1001, 1.5);
    fillBf16(norm_w.hostSlice(u16).?, 0x1002, 1.0);
    fillBf16(prev_out_full.hostSlice(u16).?, 0x1003, 0.75);
    fillBf16(prev_inj_full.hostSlice(u16).?, 0x1004, 0.5);

    // ── 1. HINT8 weights (also serves HINT4L checkpoints, whose 81 HC blocks are INT8 on disk) ──
    const h8_down_q = try arena.allocTensor(&.{ R, K }, .int8);
    const h8_down_s = try arena.allocTensor(&.{ K / 256, R }, .float32);
    const h8_up_q = try arena.allocTensor(&.{ H, HC, R }, .int8);
    const h8_up_s = try arena.allocTensor(&.{ H, HC }, .float32);
    const h8_inj_w = try arena.allocTensor(&.{ K, HC }, .bfloat16);
    // Keep down/up logits in the active nonlinear SiLU/Sigmoid region (|dp| ~ O(2), |up_logit| ~ O(2))
    // so neither 0-ULP parity nor single-scale mutant kills are masked by sigmoid saturation.
    fillI8(h8_down_q.hostSlice(i8).?, 0x2001);
    fillF32(h8_down_s.hostSlice(f32).?, 0x2002, 0.0005);
    fillI8(h8_up_q.hostSlice(i8).?, 0x2003);
    fillF32(h8_up_s.hostSlice(f32).?, 0x2004, 0.0025);
    fillBf16(h8_inj_w.hostSlice(u16).?, 0x2005, 0.05);

    // Guarded output buffers for HINT8 verification (ref_* used by mutant test below)
    const ref_n4 = try allocGuardedBf16(&arena, &.{ MAX_M, HC, H });
    const ref_dp = try allocGuardedF32(&arena, &.{ MAX_M, HC, R });
    const ref_ip = try allocGuardedF32(&arena, &.{ MAX_M, HC, HC });
    const ref_mixed = try allocGuardedBf16(&arena, &.{ MAX_M, H });

    const uni_h_next = try allocGuardedBf16(&arena, &.{ MAX_M, HC, H });
    const uni_n4 = try allocGuardedBf16(&arena, &.{ MAX_M, HC, H });
    const uni_dp = try allocGuardedF32(&arena, &.{ MAX_M, HC, R });
    const uni_ip = try allocGuardedF32(&arena, &.{ MAX_M, HC, HC });
    const uni_mixed = try allocGuardedBf16(&arena, &.{ MAX_M, H });
    const uni_mixed_rot = try allocGuardedBf16(&arena, &.{ MAX_M, H });
    const uni_inj = try allocGuardedBf16(&arena, &.{ MAX_M, HC });

    var cpu_rot_ref = try std.testing.allocator.alloc(u16, MAX_M * H);
    defer std.testing.allocator.free(cpu_rot_ref);

    // Closed-form `main` TG counts of the superseded legacy L1/L2 dispatchers.
    const mainAutoRps = struct {
        fn get(m: u32) u32 {
            return if (m <= 1) 1 else if (m <= 3) 2 else 4;
        }
    }.get;
    const mainAutoNo = struct {
        fn get(m: u32) u32 {
            return if (m <= 1) 32 else if (m <= 3) 64 else 128;
        }
    }.get;

    // Verify HINT8 across all M = 1..8, {no_write, write}, {no_inj, inj}, {id, rot} against N4 legacy goldens
    {
        const quant: hc.HcQuant = .hint8;
        for ([_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 }) |m| {
            const mi: i32 = @intCast(m);
            const h_in = try viewSlice(h_in_full, &.{ mi, HC, H }, .bfloat16);
            const prev_out = try viewSlice(prev_out_full, &.{ mi, H }, .bfloat16);
            const prev_inj = try viewSlice(prev_inj_full, &.{ mi, HC }, .bfloat16);

            for ([_]bool{ false, true }) |with_write| {
                for ([_]bool{ false, true }) |with_inj| {
                    const uh_n = try viewSlice(uni_h_next, &.{ mi, HC, H }, .bfloat16);
                    const un4 = try viewSlice(uni_n4, &.{ mi, HC, H }, .bfloat16);
                    const udp = try viewSlice(uni_dp, &.{ mi, HC, R }, .float32);
                    const uip = try viewSlice(uni_ip, &.{ mi, HC, HC }, .float32);
                    const umx = try viewSlice(uni_mixed, &.{ mi, H }, .bfloat16);
                    const umr = try viewSlice(uni_mixed_rot, &.{ mi, H }, .bfloat16);
                    const uij = try viewSlice(uni_inj, &.{ mi, HC }, .bfloat16);

                    resetGuardedBf16(uni_h_next);
                    resetGuardedBf16(uni_n4);
                    resetGuardedF32(uni_dp);
                    resetGuardedF32(uni_ip);
                    resetGuardedBf16(uni_mixed);
                    resetGuardedBf16(uni_mixed_rot);
                    resetGuardedBf16(uni_inj);

                    var cmd = try ctx.beginCommandBuffer(false);
                    defer cmd.release();
                    var enc = try cmd.beginComputeConcurrent();

                    const r_l1 = try hc.encodeHcL1Unified(ctx.dev, &ctx.pipelines, &enc, .{
                        .quant = quant,
                        .h_in = h_in,
                        .norm_w = norm_w,
                        .down_w = h8_down_q,
                        .down_s = h8_down_s,
                        .inj_w = if (with_inj) h8_inj_w else null,
                        .prev_out = if (with_write) prev_out else null,
                        .prev_inj = if (with_write) prev_inj else null,
                        .h_next = if (with_write) uh_n else null,
                        .n4_out = un4,
                        .down_part = udp,
                        .inj_part = uip,
                    });
                    const exp_l1 = hc.hc_unified.l1Schedule(quant, with_inj, m);
                    try std.testing.expectEqual(exp_l1.grid, r_l1.grid);
                    try std.testing.expectEqual(exp_l1.tg, r_l1.tg);
                    const MAIN_L1_HINT_TGS: u32 = 132;
                    const ref_l1_tgs: u32 = MAIN_L1_HINT_TGS * m;
                    const uni_l1_tgs: u32 = r_l1.grid[0] * r_l1.grid[1] * r_l1.grid[2];
                    const is_exc_l1 = (m == 2 or m == 3 or m == 4);
                    if (is_exc_l1) {
                        try std.testing.expect(uni_l1_tgs < ref_l1_tgs);
                    } else {
                        try std.testing.expect(uni_l1_tgs >= ref_l1_tgs);
                    }
                    enc.memoryBarrierBuffers();

                    // L2 (full 128-TG grid, zero 8-TG starvation!)
                    const r_l2 = try hc.encodeHcL2Unified(ctx.dev, &ctx.pipelines, &enc, .{
                        .quant = quant,
                        .down_part = udp,
                        .up_w = h8_up_q,
                        .up_s = h8_up_s,
                        .n4 = un4,
                        .inj_part = if (with_inj) uip else null,
                        .mixed = umx,
                        .inj = if (with_inj) uij else null,
                    });
                    const exp_l2 = hc.hc_unified.l2Schedule(quant, m);
                    try std.testing.expectEqual(exp_l2.grid, r_l2.grid);
                    try std.testing.expectEqual(exp_l2.tg, r_l2.tg);
                    const MAIN_L2_HINT_TGS: u32 = 128;
                    const ref_l2_tgs: u32 = MAIN_L2_HINT_TGS;
                    const uni_l2_tgs: u32 = r_l2.grid[0] * r_l2.grid[1] * r_l2.grid[2];
                    try std.testing.expect(uni_l2_tgs >= ref_l2_tgs);
                    // Non-starving rotated output path: 128-TG L2 -> barrier -> encodeHint8Rot on SLC `mixed`.
                    enc.memoryBarrierBuffers();
                    _ = try quant_mod.encodeHint8Rot(ctx.dev, &ctx.pipelines, &enc, .{
                        .x = umx,
                        .x_rot = umr,
                    });
                    enc.end();
                    _ = try cmd.commitAndWait();

                    const m_usize: usize = @intCast(m);
                    {
                        var st: n4.Stream = .{};
                        if (with_write) st.updateSlice(u16, uh_n.hostSlice(u16).?[0 .. m_usize * K]);
                        st.updateSlice(u16, un4.hostSlice(u16).?[0 .. m_usize * K]);
                        st.updateSlice(u32, udp.hostSlice(u32).?[0 .. m_usize * HC * R]);
                        st.updateSlice(u32, uip.hostSlice(u32).?[0 .. m_usize * HC * HC]);
                        st.updateSlice(u16, umx.hostSlice(u16).?[0 .. m_usize * H]);
                        if (with_inj) st.updateSlice(u16, uij.hostSlice(u16).?[0 .. m_usize * HC]);
                        try n4.expectHexKeyFmt("hc_t1_h8_m{d}_w{d}_i{d}", .{ m, @intFromBool(with_write), @intFromBool(with_inj) }, st.finalHex());
                    }
                    cpuFwht256RowExact(umx.hostSlice(u16).?[0 .. m_usize * H], cpu_rot_ref[0 .. m_usize * H], m_usize);
                    try expectBitsEqU16(.{ .phase = "L2+Hint8Rot", .quant = quant, .m = m, .with_write = with_write, .with_inj = with_inj, .output = "mixed_rot" }, umr.hostSlice(u16).?[0 .. m_usize * H], cpu_rot_ref[0 .. m_usize * H]);

                    try checkGuardBf16(.{ .phase = "guard", .quant = quant, .m = m, .with_write = with_write, .with_inj = with_inj, .output = "h_next" }, uni_h_next);
                    try checkGuardBf16(.{ .phase = "guard", .quant = quant, .m = m, .with_write = with_write, .with_inj = with_inj, .output = "n4" }, uni_n4);
                    try checkGuardF32(.{ .phase = "guard", .quant = quant, .m = m, .with_write = with_write, .with_inj = with_inj, .output = "down_part" }, uni_dp);
                    try checkGuardF32(.{ .phase = "guard", .quant = quant, .m = m, .with_write = with_write, .with_inj = with_inj, .output = "inj_part" }, uni_ip);
                    try checkGuardBf16(.{ .phase = "guard", .quant = quant, .m = m, .with_write = with_write, .with_inj = with_inj, .output = "mixed" }, uni_mixed);
                    try checkGuardBf16(.{ .phase = "guard", .quant = quant, .m = m, .with_write = with_write, .with_inj = with_inj, .output = "mixed_rot" }, uni_mixed_rot);
                    try checkGuardBf16(.{ .phase = "guard", .quant = quant, .m = m, .with_write = with_write, .with_inj = with_inj, .output = "inj" }, uni_inj);
                }
            }
        }
    }

    // ── 2. oQ4e Affine Q8-G64 parity across M = 1..8, {no_write, write} x {no_inj, inj} ──
    const q8_down_w = try arena.allocTensor(&.{ R, K / 4 }, .uint32);
    const q8_down_s = try arena.allocTensor(&.{ R, K / 64 }, .bfloat16);
    const q8_down_b = try arena.allocTensor(&.{ R, K / 64 }, .bfloat16);
    const q8_inj_w = try arena.allocTensor(&.{ HC, K / 4 }, .uint32);
    const q8_inj_s = try arena.allocTensor(&.{ HC, K / 64 }, .bfloat16);
    const q8_inj_b = try arena.allocTensor(&.{ HC, K / 64 }, .bfloat16);
    const q8_up_w = try arena.allocTensor(&.{ K, R / 4 }, .uint32);
    const q8_up_s = try arena.allocTensor(&.{ K, R / 64 }, .bfloat16);
    const q8_up_b = try arena.allocTensor(&.{ K, R / 64 }, .bfloat16);
    fillU32(q8_down_w.hostSlice(u32).?, 0x4001);
    fillBf16(q8_down_s.hostSlice(u16).?, 0x4002, 0.002);
    fillBf16BiasCentered(q8_down_b.hostSlice(u16).?, q8_down_s.hostSlice(u16).?, 0x4003, 0.0005);
    fillU32(q8_inj_w.hostSlice(u32).?, 0x4004);
    fillBf16(q8_inj_s.hostSlice(u16).?, 0x4005, 0.002);
    fillBf16BiasCentered(q8_inj_b.hostSlice(u16).?, q8_inj_s.hostSlice(u16).?, 0x4006, 0.0005);
    fillU32(q8_up_w.hostSlice(u32).?, 0x4007);
    fillBf16(q8_up_s.hostSlice(u16).?, 0x4008, 0.002);
    fillBf16BiasCentered(q8_up_b.hostSlice(u16).?, q8_up_s.hostSlice(u16).?, 0x4009, 0.0005);

    const ref_parts = try allocGuardedF32(&arena, &.{ MAX_M, HC, R + HC });
    const uni_parts = try allocGuardedF32(&arena, &.{ MAX_M, HC, R + HC });

    for ([_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 }) |m| {
        const mi: i32 = @intCast(m);
        const h_in = try viewSlice(h_in_full, &.{ mi, HC, H }, .bfloat16);
        const prev_out = try viewSlice(prev_out_full, &.{ mi, H }, .bfloat16);
        const prev_inj = try viewSlice(prev_inj_full, &.{ mi, HC }, .bfloat16);

        for ([_]bool{ false, true }) |with_write| {
            for ([_]bool{ false, true }) |with_inj| {
                const uh_n = try viewSlice(uni_h_next, &.{ mi, HC, H }, .bfloat16);
                const uxn = try viewSlice(uni_n4, &.{ mi, HC, H }, .bfloat16);
                const upt = try viewSlice(uni_parts, &.{ mi, HC, R + HC }, .float32);
                const umx = try viewSlice(uni_mixed, &.{ mi, H }, .bfloat16);
                const uij = try viewSlice(uni_inj, &.{ mi, HC }, .bfloat16);

                resetGuardedBf16(uni_h_next);
                resetGuardedBf16(uni_n4);
                resetGuardedF32(uni_parts);
                resetGuardedBf16(uni_mixed);
                resetGuardedBf16(uni_inj);

                var cmd = try ctx.beginCommandBuffer(false);
                defer cmd.release();
                var enc = try cmd.beginComputeConcurrent();

                const r_l1 = try hc.encodeHcL1Unified(ctx.dev, &ctx.pipelines, &enc, .{
                    .quant = .q8g64,
                    .h_in = h_in,
                    .norm_w = norm_w,
                    .down_w = q8_down_w,
                    .down_s = q8_down_s,
                    .down_b = q8_down_b,
                    .inj_w = if (with_inj) q8_inj_w else null,
                    .inj_s = if (with_inj) q8_inj_s else null,
                    .inj_b = if (with_inj) q8_inj_b else null,
                    .prev_out = if (with_write) prev_out else null,
                    .prev_inj = if (with_write) prev_inj else null,
                    .h_next = if (with_write) uh_n else null,
                    .n4_out = uxn,
                    .down_part = upt,
                });
                const exp_l1 = hc.hc_unified.l1Schedule(.q8g64, with_inj, m);
                try std.testing.expectEqual(exp_l1.grid, r_l1.grid);
                try std.testing.expectEqual(exp_l1.tg, r_l1.tg);
                const rps = mainAutoRps(m);
                const ndg: u32 = @as(u32, R) / (8 * rps);
                const ref_l1_tgs: u32 = @as(u32, HC) * (ndg + @intFromBool(with_inj)) * m;
                const uni_l1_tgs: u32 = r_l1.grid[0] * r_l1.grid[1] * r_l1.grid[2];
                if (m == 2 and with_inj) {
                    try std.testing.expect(uni_l1_tgs < ref_l1_tgs);
                } else {
                    try std.testing.expect(uni_l1_tgs >= ref_l1_tgs);
                }
                enc.memoryBarrierBuffers();

                const r_l2 = try hc.encodeHcL2Unified(ctx.dev, &ctx.pipelines, &enc, .{
                    .quant = .q8g64,
                    .down_part = upt,
                    .up_w = q8_up_w,
                    .up_s = q8_up_s,
                    .up_b = q8_up_b,
                    .n4 = uxn,
                    .mixed = umx,
                    .inj = if (with_inj) uij else null,
                });
                const exp_l2 = hc.hc_unified.l2Schedule(.q8g64, m);
                try std.testing.expectEqual(exp_l2.grid, r_l2.grid);
                try std.testing.expectEqual(exp_l2.tg, r_l2.tg);
                try std.testing.expectEqual(@as(u32, m), r_l2.grid[2]);
                const ref_l2_tgs: u32 = (@as(u32, K) / mainAutoNo(m)) * m;
                const uni_l2_tgs: u32 = r_l2.grid[0] * r_l2.grid[1] * r_l2.grid[2];
                try std.testing.expect(uni_l2_tgs >= ref_l2_tgs);
                enc.end();
                _ = try cmd.commitAndWait();

                const m_usize: usize = @intCast(m);
                const u_parts_u32 = upt.hostSlice(u32).?;
                const cols_p: usize = R + HC;
                const active_p: usize = if (with_inj) cols_p else R;
                {
                    var st: n4.Stream = .{};
                    if (with_write) st.updateSlice(u16, uh_n.hostSlice(u16).?[0 .. m_usize * K]);
                    st.updateSlice(u16, uxn.hostSlice(u16).?[0 .. m_usize * K]);
                    for (0..m_usize * HC) |s_idx| {
                        const base = s_idx * cols_p;
                        st.updateSlice(u32, u_parts_u32[base .. base + active_p]);
                    }
                    st.updateSlice(u16, umx.hostSlice(u16).?[0 .. m_usize * H]);
                    if (with_inj) st.updateSlice(u16, uij.hostSlice(u16).?[0 .. m_usize * HC]);
                    try n4.expectHexKeyFmt("hc_t1_q8_m{d}_w{d}_i{d}", .{ m, @intFromBool(with_write), @intFromBool(with_inj) }, st.finalHex());
                }

                try checkGuardBf16(.{ .phase = "guard", .quant = .q8g64, .m = m, .with_write = with_write, .with_inj = with_inj, .output = "h_next" }, uni_h_next);
                try checkGuardBf16(.{ .phase = "guard", .quant = .q8g64, .m = m, .with_write = with_write, .with_inj = with_inj, .output = "xn" }, uni_n4);
                try checkGuardF32(.{ .phase = "guard", .quant = .q8g64, .m = m, .with_write = with_write, .with_inj = with_inj, .output = "parts" }, uni_parts);
                try checkGuardBf16(.{ .phase = "guard", .quant = .q8g64, .m = m, .with_write = with_write, .with_inj = with_inj, .output = "mixed" }, uni_mixed);
                try checkGuardBf16(.{ .phase = "guard", .quant = .q8g64, .m = m, .with_write = with_write, .with_inj = with_inj, .output = "inj" }, uni_inj);
            }
        }
    }

    // ── 3. Rule 1 Row Invariance: M = 8 batched == sequential M = 1 for both quants at 0-ULP ──
    const seq_mixed = try std.testing.allocator.alloc(u16, MAX_M * H);
    defer std.testing.allocator.free(seq_mixed);
    const seq_inj = try std.testing.allocator.alloc(u16, MAX_M * HC);
    defer std.testing.allocator.free(seq_inj);

    for ([_]hc.HcQuant{ .hint8, .q8g64 }) |quant| {
        const dp_m1 = if (quant == .q8g64) try viewSlice(uni_parts, &.{ 1, HC, R + HC }, .float32) else try viewSlice(uni_dp, &.{ 1, HC, R }, .float32);
        const ip_m1 = try viewSlice(uni_ip, &.{ 1, HC, HC }, .float32);
        const n4_m1 = try viewSlice(uni_n4, &.{ 1, HC, H }, .bfloat16);
        const hn_m1 = try viewSlice(uni_h_next, &.{ 1, HC, H }, .bfloat16);
        const mx_m1 = try viewSlice(uni_mixed, &.{ 1, H }, .bfloat16);
        const ij_m1 = try viewSlice(uni_inj, &.{ 1, HC }, .bfloat16);

        for (0..MAX_M) |r| {
            const h_r = try viewRowSliceBf16(h_in_full, r, K, &.{ 1, HC, H });
            const po_r = try viewRowSliceBf16(prev_out_full, r, H, &.{ 1, H });
            const pi_r = try viewRowSliceBf16(prev_inj_full, r, HC, &.{ 1, HC });
            var cmd = try ctx.beginCommandBuffer(false);
            defer cmd.release();
            var enc = try cmd.beginComputeConcurrent();
            _ = try hc.encodeHcL1Unified(ctx.dev, &ctx.pipelines, &enc, .{
                .quant = quant,
                .h_in = h_r,
                .norm_w = norm_w,
                .down_w = switch (quant) {
                    .hint8 => h8_down_q,
                    .q8g64 => q8_down_w,
                    .hint4v2, .hint5v2, .hint6v2 => unreachable,
                },
                .down_s = if (quant == .q8g64) q8_down_s else h8_down_s,
                .down_b = if (quant == .q8g64) q8_down_b else null,
                .inj_w = if (quant == .q8g64) q8_inj_w else h8_inj_w,
                .inj_s = if (quant == .q8g64) q8_inj_s else null,
                .inj_b = if (quant == .q8g64) q8_inj_b else null,
                .prev_out = po_r,
                .prev_inj = pi_r,
                .h_next = hn_m1,
                .n4_out = n4_m1,
                .down_part = dp_m1,
                .inj_part = if (quant == .q8g64) null else ip_m1,
            });
            enc.memoryBarrierBuffers();
            _ = try hc.encodeHcL2Unified(ctx.dev, &ctx.pipelines, &enc, .{
                .quant = quant,
                .down_part = dp_m1,
                .up_w = switch (quant) {
                    .hint8 => h8_up_q,
                    .q8g64 => q8_up_w,
                    .hint4v2, .hint5v2, .hint6v2 => unreachable,
                },
                .up_s = if (quant == .q8g64) q8_up_s else h8_up_s,
                .up_b = if (quant == .q8g64) q8_up_b else null,
                .n4 = n4_m1,
                .inj_part = if (quant == .q8g64) null else ip_m1,
                .mixed = mx_m1,
                .inj = ij_m1,
            });
            enc.end();
            _ = try cmd.commitAndWait();
            @memcpy(seq_mixed[r * H .. (r + 1) * H], mx_m1.hostSlice(u16).?[0..H]);
            @memcpy(seq_inj[r * HC .. (r + 1) * HC], ij_m1.hostSlice(u16).?[0..HC]);
        }

        // Now run M = 8 batched and verify 0-ULP identity vs sequential M = 1!
        const dp_m8 = if (quant == .q8g64) uni_parts else uni_dp;
        var cmd8 = try ctx.beginCommandBuffer(false);
        defer cmd8.release();
        var enc8 = try cmd8.beginComputeConcurrent();
        _ = try hc.encodeHcL1Unified(ctx.dev, &ctx.pipelines, &enc8, .{
            .quant = quant,
            .h_in = h_in_full,
            .norm_w = norm_w,
            .down_w = switch (quant) {
                .hint8 => h8_down_q,
                .q8g64 => q8_down_w,
                .hint4v2, .hint5v2, .hint6v2 => unreachable,
            },
            .down_s = if (quant == .q8g64) q8_down_s else h8_down_s,
            .down_b = if (quant == .q8g64) q8_down_b else null,
            .inj_w = if (quant == .q8g64) q8_inj_w else h8_inj_w,
            .inj_s = if (quant == .q8g64) q8_inj_s else null,
            .inj_b = if (quant == .q8g64) q8_inj_b else null,
            .prev_out = prev_out_full,
            .prev_inj = prev_inj_full,
            .h_next = uni_h_next,
            .n4_out = uni_n4,
            .down_part = dp_m8,
            .inj_part = if (quant == .q8g64) null else uni_ip,
        });
        enc8.memoryBarrierBuffers();
        _ = try hc.encodeHcL2Unified(ctx.dev, &ctx.pipelines, &enc8, .{
            .quant = quant,
            .down_part = dp_m8,
            .up_w = switch (quant) {
                .hint8 => h8_up_q,
                .q8g64 => q8_up_w,
                .hint4v2, .hint5v2, .hint6v2 => unreachable,
            },
            .up_s = if (quant == .q8g64) q8_up_s else h8_up_s,
            .up_b = if (quant == .q8g64) q8_up_b else null,
            .n4 = uni_n4,
            .inj_part = if (quant == .q8g64) null else uni_ip,
            .mixed = uni_mixed,
            .inj = uni_inj,
        });
        enc8.end();
        _ = try cmd8.commitAndWait();

        try expectBitsEqU16(.{ .phase = "row-invariance", .quant = quant, .m = MAX_M, .with_write = true, .with_inj = true, .output = "mixed" }, uni_mixed.hostSlice(u16).?[0 .. MAX_M * H], seq_mixed);
        try expectBitsEqU16(.{ .phase = "row-invariance", .quant = quant, .m = MAX_M, .with_write = true, .with_inj = true, .output = "inj" }, uni_inj.hostSlice(u16).?[0 .. MAX_M * HC], seq_inj);
    }

    // ── 4. GPU Mutant Kills: perturb 1 up_s entry on HINT8 and oQ4e and confirm parity fails loudly ──
    for ([_]hc.HcQuant{ .hint8, .q8g64 }) |quant| {
        const dp_ref = if (quant == .q8g64) try viewSlice(ref_parts, &.{ 1, HC, R + HC }, .float32) else try viewSlice(ref_dp, &.{ 1, HC, R }, .float32);
        const dp_uni = if (quant == .q8g64) try viewSlice(uni_parts, &.{ 1, HC, R + HC }, .float32) else try viewSlice(uni_dp, &.{ 1, HC, R }, .float32);

        var cmd_clean = try ctx.beginCommandBuffer(false);
        defer cmd_clean.release();
        var enc_clean = try cmd_clean.beginComputeConcurrent();
        _ = try hc.encodeHcL1Unified(ctx.dev, &ctx.pipelines, &enc_clean, .{
            .quant = quant,
            .h_in = try viewSlice(h_in_full, &.{ 1, HC, H }, .bfloat16),
            .norm_w = norm_w,
            .down_w = switch (quant) {
                .hint8 => h8_down_q,
                .q8g64 => q8_down_w,
                .hint4v2, .hint5v2, .hint6v2 => unreachable,
            },
            .down_s = if (quant == .q8g64) q8_down_s else h8_down_s,
            .down_b = if (quant == .q8g64) q8_down_b else null,
            .n4_out = try viewSlice(ref_n4, &.{ 1, HC, H }, .bfloat16),
            .down_part = dp_ref,
            .inj_part = if (quant == .q8g64) null else try viewSlice(ref_ip, &.{ 1, HC, HC }, .float32),
        });
        enc_clean.memoryBarrierBuffers();
        _ = try hc.encodeHcL2Unified(ctx.dev, &ctx.pipelines, &enc_clean, .{
            .quant = quant,
            .down_part = dp_ref,
            .up_w = switch (quant) {
                .hint8 => h8_up_q,
                .q8g64 => q8_up_w,
                .hint4v2, .hint5v2, .hint6v2 => unreachable,
            },
            .up_s = if (quant == .q8g64) q8_up_s else h8_up_s,
            .up_b = if (quant == .q8g64) q8_up_b else null,
            .n4 = try viewSlice(ref_n4, &.{ 1, HC, H }, .bfloat16),
            .mixed = try viewSlice(ref_mixed, &.{ 1, H }, .bfloat16),
        });
        enc_clean.end();
        _ = try cmd_clean.commitAndWait();

        // Target (j=0, h=3) where n4[h=3, j=0] = +1.1484 (O(1)) so any gate change moves mixed[0] by >>1 BF16 ULP.
        const hint_mut_idx: usize = 3; // JHS [j=0, h=3]
        const q8_mut_idx: usize = (3 * H + 0) * (R / 64) + 0; // stream-major [h=3, j=0, gq=0]
        const orig_h8_s = h8_up_s.hostSlice(f32).?[hint_mut_idx];
        const orig_q8_s = q8_up_s.hostSlice(u16).?[q8_mut_idx];
        if (quant == .q8g64) {
            q8_up_s.hostSlice(u16).?[q8_mut_idx] = f32ToBf16Bits(bf16BitsToF32(orig_q8_s) + 0.05);
        } else {
            h8_up_s.hostSlice(f32).?[hint_mut_idx] = -orig_h8_s;
        }
        defer {
            h8_up_s.hostSlice(f32).?[hint_mut_idx] = orig_h8_s;
            q8_up_s.hostSlice(u16).?[q8_mut_idx] = orig_q8_s;
        }

        var cmd_mut = try ctx.beginCommandBuffer(false);
        defer cmd_mut.release();
        var enc_mut = try cmd_mut.beginComputeConcurrent();
        _ = try hc.encodeHcL1Unified(ctx.dev, &ctx.pipelines, &enc_mut, .{
            .quant = quant,
            .h_in = try viewSlice(h_in_full, &.{ 1, HC, H }, .bfloat16),
            .norm_w = norm_w,
            .down_w = switch (quant) {
                .hint8 => h8_down_q,
                .q8g64 => q8_down_w,
                .hint4v2, .hint5v2, .hint6v2 => unreachable,
            },
            .down_s = if (quant == .q8g64) q8_down_s else h8_down_s,
            .down_b = if (quant == .q8g64) q8_down_b else null,
            .n4_out = try viewSlice(uni_n4, &.{ 1, HC, H }, .bfloat16),
            .down_part = dp_uni,
            .inj_part = if (quant == .q8g64) null else try viewSlice(uni_ip, &.{ 1, HC, HC }, .float32),
        });
        enc_mut.memoryBarrierBuffers();
        _ = try hc.encodeHcL2Unified(ctx.dev, &ctx.pipelines, &enc_mut, .{
            .quant = quant,
            .down_part = dp_uni,
            .up_w = switch (quant) {
                .hint8 => h8_up_q,
                .q8g64 => q8_up_w,
                .hint4v2, .hint5v2, .hint6v2 => unreachable,
            },
            .up_s = if (quant == .q8g64) q8_up_s else h8_up_s,
            .up_b = if (quant == .q8g64) q8_up_b else null,
            .n4 = try viewSlice(uni_n4, &.{ 1, HC, H }, .bfloat16),
            .mixed = try viewSlice(uni_mixed, &.{ 1, H }, .bfloat16),
        });
        enc_mut.end();
        _ = try cmd_mut.commitAndWait();

        const mut_got = uni_mixed.hostSlice(u16).?[0..H];
        const mut_ref = ref_mixed.hostSlice(u16).?[0..H];
        const mut_diff = !std.mem.eql(u16, mut_got, mut_ref);
        if (!mut_diff) {
            std.debug.print(
                "FAIL [mutant-kill] pack={s} M=1 output=mixed: 1-entry up_s perturbation produced identical output (mixed[0]=0x{x:0>4} ({d:.6}))\n",
                .{ @tagName(quant), mut_got[0], bf16BitsToF32(mut_got[0]) },
            );
            return error.MutantNotKilled;
        }
    }
}

// ============================================================================
// Independent High-Depth Verification Gate (>= 1,000,000 outputs per case)
// against main's 1-row (M = 1) decode across both served packs (HINT8 & oQ4e),
// M = 1..8, L1 & L2, with/without deferred write and with/without injection,
// plus chunked M = 9, 12, 16 parity + canceling-sum reduction-order proof,
// plus compiled GPU shader mutants across both packs, L1 & L2, and all schedules.
// ============================================================================

const SENTINEL_BF16_ALT: u16 = 0x3C3C;
const SENTINEL_F32_ALT: u32 = 0x3C3C3C3C;

fn resetGuardedBf16Val(t: qs.Tensor, sentinel: u16) void {
    const n: usize = @intCast(t.elemCount());
    const p: [*]u16 = @ptrCast(@alignCast(t.hostPtr().?));
    @memset(p[0 .. n + GUARD_ELEMS], sentinel);
}

fn resetGuardedF32Val(t: qs.Tensor, sentinel: u32) void {
    const n: usize = @intCast(t.elemCount());
    const p: [*]u32 = @ptrCast(@alignCast(t.hostPtr().?));
    @memset(p[0 .. n + GUARD_ELEMS], sentinel);
}

fn checkTailAndUnwrittenBf16(
    ctx: CheckCtx,
    t: qs.Tensor,
    written_elems: usize,
    sentinel: u16,
) !void {
    const n: usize = @intCast(t.elemCount());
    const p: [*]const u16 = @ptrCast(@alignCast(t.hostPtr().?));
    for (p[written_elems .. n + GUARD_ELEMS], written_elems..) |v, idx| {
        if (v != sentinel) {
            std.debug.print(
                "FAIL [{s}] pack={s} M={d} write={} inj={} output={s}: unwritten/guard BF16 modified at idx={d} (written={d}, n={d}, got=0x{x:0>4} want=0x{x:0>4})\n",
                .{ ctx.phase, @tagName(ctx.quant), ctx.m, ctx.with_write, ctx.with_inj, ctx.output, idx, written_elems, n, v, sentinel },
            );
            return error.GuardTailCorrupted;
        }
    }
}

fn checkTailAndUnwrittenF32(
    ctx: CheckCtx,
    t: qs.Tensor,
    written_elems: usize,
    sentinel: u32,
) !void {
    const n: usize = @intCast(t.elemCount());
    const p: [*]const u32 = @ptrCast(@alignCast(t.hostPtr().?));
    for (p[written_elems .. n + GUARD_ELEMS], written_elems..) |v, idx| {
        if (v != sentinel) {
            std.debug.print(
                "FAIL [{s}] pack={s} M={d} write={} inj={} output={s}: unwritten/guard F32 modified at idx={d} (written={d}, n={d}, got=0x{x:0>8} want=0x{x:0>8})\n",
                .{ ctx.phase, @tagName(ctx.quant), ctx.m, ctx.with_write, ctx.with_inj, ctx.output, idx, written_elems, n, v, sentinel },
            );
            return error.GuardTailCorrupted;
        }
    }
}

fn viewRowSliceF32(t: qs.Tensor, row: usize, row_elems: usize, shape: []const i32) !qs.Tensor {
    const byte_off = t.byteOffset() + row * row_elems * 4;
    const base_p: [*]u8 = @ptrCast(t.hostPtr().?);
    return qs.Tensor.initContiguous(t.mtlBuf(), byte_off, base_p + row * row_elems * 4, shape, .float32);
}

fn plantEdgeRows(
    h_in: []u16,
    prev_out: []u16,
    prev_inj: []u16,
    n_rows: usize,
    seed: u64,
) void {
    std.debug.assert(n_rows >= 4);
    fillBf16(h_in, seed +% 0x11, 1.5);
    fillBf16(prev_out, seed +% 0x22, 0.75);
    fillBf16(prev_inj, seed +% 0x33, 0.5);

    // Row 0: tiny magnitude near RMSNorm eps (1e-6).
    fillBf16(h_in[0..K], seed +% 0x101, 1e-3);
    fillBf16(prev_out[0..H], seed +% 0x102, 1e-3);
    fillBf16(prev_inj[0..HC], seed +% 0x103, 0.25);

    // Row 1: large magnitude near nonlinear/BF16 rounding regimes.
    fillBf16(h_in[K .. 2 * K], seed +% 0x201, 12.0);
    fillBf16(prev_out[H .. 2 * H], seed +% 0x202, 4.0);
    for (0..HC) |s| prev_inj[HC + s] = f32ToBf16Bits(if ((s & 1) == 0) -1.5 else 1.75);

    // Row 2: alternating-sign cancelling pattern with small jitter.
    for (0..K) |i| {
        const base_v: f32 = if ((i & 1) == 0) 2.0 else -2.0;
        const r = splitmix64Next(seed +% 0x301, @as(u64, @intCast(i)) + 1);
        const jit: f32 = (@as(f32, @floatFromInt(r & 0xFF)) / 256.0 - 0.5) * 0.1;
        h_in[2 * K + i] = f32ToBf16Bits(base_v + jit);
    }

    // Row 3: zero prev_out + negative prev_inj.
    @memset(prev_out[3 * H .. 4 * H], 0);
    for (0..HC) |s| prev_inj[3 * HC + s] = f32ToBf16Bits(-2.0);
}

fn verifyAffinePartsExactAndUnwritten(
    ctx: CheckCtx,
    uni_parts: qs.Tensor,
    ref_parts: qs.Tensor,
    written_rows: usize,
    with_inj: bool,
    sentinel: u32,
) !void {
    const cols: usize = R + HC; // 260
    const u_p = uni_parts.hostSlice(u32).?;
    const r_p = ref_parts.hostSlice(u32).?;
    for (0..written_rows) |row| {
        for (0..HC) |s| {
            const base = (row * HC + s) * cols;
            const active_cols: usize = if (with_inj) cols else R;
            for (0..active_cols) |c| {
                if (u_p[base + c] != r_p[base + c]) {
                    const got_f: f32 = @bitCast(u_p[base + c]);
                    const ref_f: f32 = @bitCast(r_p[base + c]);
                    std.debug.print(
                        "FAIL [{s}] pack={s} M={d} write={} inj={} output=parts: row={d} s={d} c={d} got=0x{x:0>8} ({d:.6}) ref=0x{x:0>8} ({d:.6})\n",
                        .{ ctx.phase, @tagName(ctx.quant), ctx.m, ctx.with_write, ctx.with_inj, row, s, c, u_p[base + c], got_f, r_p[base + c], ref_f },
                    );
                    return error.BitMismatch;
                }
            }
            if (!with_inj) {
                for (R..cols) |c| {
                    if (u_p[base + c] != sentinel) {
                        std.debug.print(
                            "FAIL [{s}] pack={s} M={d} write={} inj={} output=parts_unwritten_inj: row={d} s={d} c={d} got=0x{x:0>8} want=0x{x:0>8}\n",
                            .{ ctx.phase, @tagName(ctx.quant), ctx.m, ctx.with_write, ctx.with_inj, row, s, c, u_p[base + c], sentinel },
                        );
                        return error.GuardTailCorrupted;
                    }
                }
            }
        }
    }
    try checkTailAndUnwrittenF32(ctx, uni_parts, written_rows * HC * cols, sentinel);
}

test "gpu-hc-unified-parity: independent >1M-output/case check vs main 1-row decode (HINT8 + oQ4e, M=1..8, L1+L2, write/no_write x inj/no_inj)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(96 * 1024 * 1024);
    defer arena.deinit();

    // 4 distinct weight seeds x 264 rows -> >= 1,036 distinct rows for every M in 1..8:
    //   - L1 n4 (and h_next): >= 8,486,912 BF16 outputs per case (> 8.4M)
    //   - L1 down_part/parts: >= 1,060,864 F32  outputs per case (> 1.06M)
    //   - L2 mixed:           >= 2,121,728 BF16 outputs per case (> 2.12M)
    const N_WEIGHT_SEEDS: usize = 4;
    const N_ROWS: usize = 264;
    const MIN_DENSE_OUTPUTS: u64 = 1_000_000;

    const h_in_all = try arena.allocTensor(&.{ N_ROWS, HC, H }, .bfloat16);
    const norm_w = try arena.allocTensor(&.{ HC, H }, .bfloat16);
    const prev_out_all = try arena.allocTensor(&.{ N_ROWS, H }, .bfloat16);
    const prev_inj_all = try arena.allocTensor(&.{ N_ROWS, HC }, .bfloat16);

    // Weights for both served packs (refilled for every weight seed).
    const h8_down_q = try arena.allocTensor(&.{ R, K }, .int8);
    const h8_down_s = try arena.allocTensor(&.{ K / 256, R }, .float32);
    const h8_up_q = try arena.allocTensor(&.{ H, HC, R }, .int8);
    const h8_up_s = try arena.allocTensor(&.{ H, HC }, .float32);
    const h8_inj_w = try arena.allocTensor(&.{ K, HC }, .bfloat16);

    const q8_down_w = try arena.allocTensor(&.{ R, K / 4 }, .uint32);
    const q8_down_s = try arena.allocTensor(&.{ R, K / 64 }, .bfloat16);
    const q8_down_b = try arena.allocTensor(&.{ R, K / 64 }, .bfloat16);
    const q8_inj_w = try arena.allocTensor(&.{ HC, K / 4 }, .uint32);
    const q8_inj_s = try arena.allocTensor(&.{ HC, K / 64 }, .bfloat16);
    const q8_inj_b = try arena.allocTensor(&.{ HC, K / 64 }, .bfloat16);
    const q8_up_w = try arena.allocTensor(&.{ K, R / 4 }, .uint32);
    const q8_up_s = try arena.allocTensor(&.{ K, R / 64 }, .bfloat16);
    const q8_up_b = try arena.allocTensor(&.{ K, R / 64 }, .bfloat16);

    // Main 1-row (M=1) reference outputs + unified outputs (all guarded).
    const ref_h_next = try allocGuardedBf16(&arena, &.{ N_ROWS, HC, H });
    const ref_n4 = try allocGuardedBf16(&arena, &.{ N_ROWS, HC, H });
    const ref_dp_hint = try allocGuardedF32(&arena, &.{ N_ROWS, HC, R });
    const ref_ip_hint = try allocGuardedF32(&arena, &.{ N_ROWS, HC, HC });
    const ref_parts_q8 = try allocGuardedF32(&arena, &.{ N_ROWS, HC, R + HC });
    const ref_mixed = try allocGuardedBf16(&arena, &.{ N_ROWS, H });
    const ref_inj = try allocGuardedBf16(&arena, &.{ N_ROWS, HC });

    const uni_h_next = try allocGuardedBf16(&arena, &.{ N_ROWS, HC, H });
    const uni_n4 = try allocGuardedBf16(&arena, &.{ N_ROWS, HC, H });
    const uni_dp_hint = try allocGuardedF32(&arena, &.{ N_ROWS, HC, R });
    const uni_ip_hint = try allocGuardedF32(&arena, &.{ N_ROWS, HC, HC });
    const uni_parts_q8 = try allocGuardedF32(&arena, &.{ N_ROWS, HC, R + HC });
    const uni_mixed = try allocGuardedBf16(&arena, &.{ N_ROWS, H });
    const uni_inj = try allocGuardedBf16(&arena, &.{ N_ROWS, HC });

    // Per-case compared output ledgers: [pack][write][inj][m-1]
    var l1_n4_counts = std.mem.zeroes([2][2][2][MAX_M]u64);
    var l1_dp_counts = std.mem.zeroes([2][2][2][MAX_M]u64);
    var l2_mx_counts = std.mem.zeroes([2][2][2][MAX_M]u64);
    var grand_total_outputs: u64 = 0;

    for (0..N_WEIGHT_SEEDS) |wseed_idx| {
        const s_base: u64 = 0xA0000 +% @as(u64, @intCast(wseed_idx)) *% 0x10000;
        const sent_bf16: u16 = if ((wseed_idx & 1) == 0) SENTINEL_BF16 else SENTINEL_BF16_ALT;
        const sent_f32: u32 = if ((wseed_idx & 1) == 0) SENTINEL_F32 else SENTINEL_F32_ALT;

        plantEdgeRows(h_in_all.hostSlice(u16).?, prev_out_all.hostSlice(u16).?, prev_inj_all.hostSlice(u16).?, N_ROWS, s_base);
        fillBf16(norm_w.hostSlice(u16).?, s_base +% 0x44, 1.0);

        fillI8(h8_down_q.hostSlice(i8).?, s_base +% 0x1001);
        fillF32(h8_down_s.hostSlice(f32).?, s_base +% 0x1002, 0.0005);
        fillI8(h8_up_q.hostSlice(i8).?, s_base +% 0x1003);
        fillF32(h8_up_s.hostSlice(f32).?, s_base +% 0x1004, 0.0025);
        fillBf16(h8_inj_w.hostSlice(u16).?, s_base +% 0x1005, 0.05);

        fillU32(q8_down_w.hostSlice(u32).?, s_base +% 0x3001);
        fillBf16(q8_down_s.hostSlice(u16).?, s_base +% 0x3002, 0.002);
        fillBf16BiasCentered(q8_down_b.hostSlice(u16).?, q8_down_s.hostSlice(u16).?, s_base +% 0x3003, 0.0005);
        fillU32(q8_inj_w.hostSlice(u32).?, s_base +% 0x3004);
        fillBf16(q8_inj_s.hostSlice(u16).?, s_base +% 0x3005, 0.002);
        fillBf16BiasCentered(q8_inj_b.hostSlice(u16).?, q8_inj_s.hostSlice(u16).?, s_base +% 0x3006, 0.0005);
        fillU32(q8_up_w.hostSlice(u32).?, s_base +% 0x3007);
        fillBf16(q8_up_s.hostSlice(u16).?, s_base +% 0x3008, 0.002);
        fillBf16BiasCentered(q8_up_b.hostSlice(u16).?, q8_up_s.hostSlice(u16).?, s_base +% 0x3009, 0.0005);

        for ([_]hc.HcQuant{ .hint8, .q8g64 }, 0..) |quant, q_idx| {
            for ([_]bool{ false, true }, 0..) |with_write, w_idx| {
                for ([_]bool{ false, true }, 0..) |with_inj, i_idx| {
                    // Step 1: Compute main's 1-row (M = 1) decode oracle across all N_ROWS in one CommandBuffer.
                    resetGuardedBf16Val(ref_h_next, 0x5A5A);
                    resetGuardedBf16Val(ref_n4, 0x5A5A);
                    resetGuardedF32Val(ref_dp_hint, 0x5A5A5A5A);
                    resetGuardedF32Val(ref_ip_hint, 0x5A5A5A5A);
                    resetGuardedF32Val(ref_parts_q8, 0x5A5A5A5A);
                    resetGuardedBf16Val(ref_mixed, 0x5A5A);
                    resetGuardedBf16Val(ref_inj, 0x5A5A);

                    {
                        var cmd_ref = try ctx.beginCommandBuffer(false);
                        defer cmd_ref.release();
                        var enc_ref = try cmd_ref.beginCompute();
                        for (0..N_ROWS) |r| {
                            const h_r = try viewRowSliceBf16(h_in_all, r, K, &.{ 1, HC, H });
                            const po_r = try viewRowSliceBf16(prev_out_all, r, H, &.{ 1, H });
                            const pi_r = try viewRowSliceBf16(prev_inj_all, r, HC, &.{ 1, HC });
                            const hn_r = try viewRowSliceBf16(ref_h_next, r, K, &.{ 1, HC, H });
                            const n4_r = try viewRowSliceBf16(ref_n4, r, K, &.{ 1, HC, H });
                            const dp_r = if (quant == .q8g64)
                                try viewRowSliceF32(ref_parts_q8, r, HC * (R + HC), &.{ 1, HC, R + HC })
                            else
                                try viewRowSliceF32(ref_dp_hint, r, HC * R, &.{ 1, HC, R });
                            const ip_r = try viewRowSliceF32(ref_ip_hint, r, HC * HC, &.{ 1, HC, HC });
                            _ = try hc.encodeHcL1Unified(ctx.dev, &ctx.pipelines, &enc_ref, .{
                                .quant = quant,
                                .h_in = h_r,
                                .norm_w = norm_w,
                                .down_w = switch (quant) {
                                    .hint8 => h8_down_q,
                                    .q8g64 => q8_down_w,
                                    .hint4v2, .hint5v2, .hint6v2 => unreachable,
                                },
                                .down_s = if (quant == .q8g64) q8_down_s else h8_down_s,
                                .down_b = if (quant == .q8g64) q8_down_b else null,
                                .inj_w = if (with_inj) (if (quant == .q8g64) q8_inj_w else h8_inj_w) else null,
                                .inj_s = if (with_inj and quant == .q8g64) q8_inj_s else null,
                                .inj_b = if (with_inj and quant == .q8g64) q8_inj_b else null,
                                .prev_out = if (with_write) po_r else null,
                                .prev_inj = if (with_write) pi_r else null,
                                .h_next = if (with_write) hn_r else null,
                                .n4_out = n4_r,
                                .down_part = dp_r,
                                .inj_part = if (quant == .q8g64) null else ip_r,
                            });
                        }
                        enc_ref.memoryBarrierBuffers();
                        for (0..N_ROWS) |r| {
                            const n4_r = try viewRowSliceBf16(ref_n4, r, K, &.{ 1, HC, H });
                            const mx_r = try viewRowSliceBf16(ref_mixed, r, H, &.{ 1, H });
                            const ij_r = try viewRowSliceBf16(ref_inj, r, HC, &.{ 1, HC });
                            const dp_r = if (quant == .q8g64)
                                try viewRowSliceF32(ref_parts_q8, r, HC * (R + HC), &.{ 1, HC, R + HC })
                            else
                                try viewRowSliceF32(ref_dp_hint, r, HC * R, &.{ 1, HC, R });
                            const ip_r = try viewRowSliceF32(ref_ip_hint, r, HC * HC, &.{ 1, HC, HC });
                            _ = try hc.encodeHcL2Unified(ctx.dev, &ctx.pipelines, &enc_ref, .{
                                .quant = quant,
                                .down_part = dp_r,
                                .up_w = switch (quant) {
                                    .hint8 => h8_up_q,
                                    .q8g64 => q8_up_w,
                                    .hint4v2, .hint5v2, .hint6v2 => unreachable,
                                },
                                .up_s = if (quant == .q8g64) q8_up_s else h8_up_s,
                                .up_b = if (quant == .q8g64) q8_up_b else null,
                                .n4 = n4_r,
                                .inj_part = if (with_inj and quant != .q8g64) ip_r else null,
                                .mixed = mx_r,
                                .inj = if (with_inj) ij_r else null,
                            });
                        }
                        enc_ref.end();
                        _ = try cmd_ref.commitAndWait();
                        var st: n4.Stream = .{};
                        if (with_write) st.updateSlice(u16, ref_h_next.hostSlice(u16).?[0 .. N_ROWS * K]);
                        st.updateSlice(u16, ref_n4.hostSlice(u16).?[0 .. N_ROWS * K]);
                        if (quant == .q8g64) {
                            const cols_p: usize = R + HC;
                            const active_p: usize = if (with_inj) cols_p else R;
                            const rp = ref_parts_q8.hostSlice(u32).?;
                            for (0..N_ROWS * HC) |s_idx| {
                                st.updateSlice(u32, rp[s_idx * cols_p ..][0..active_p]);
                            }
                        } else {
                            st.updateSlice(u32, ref_dp_hint.hostSlice(u32).?[0 .. N_ROWS * HC * R]);
                            st.updateSlice(u32, ref_ip_hint.hostSlice(u32).?[0 .. N_ROWS * HC * HC]);
                        }
                        st.updateSlice(u16, ref_mixed.hostSlice(u16).?[0 .. N_ROWS * H]);
                        if (with_inj) st.updateSlice(u16, ref_inj.hostSlice(u16).?[0 .. N_ROWS * HC]);
                        try n4.expectHexKeyFmt("hc_t2_s{d}_{s}_w{d}_i{d}", .{ wseed_idx, @tagName(quant), @intFromBool(with_write), @intFromBool(with_inj) }, st.finalHex());
                    }

                    // Step 2: Compare unified L1 + L2 across EVERY row count M = 1..8 against main's 1-row oracle!
                    for ([_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 }) |m| {
                        const m_us: usize = @intCast(m);
                        const mi: i32 = @intCast(m);
                        const n_chunks = N_ROWS / m_us;
                        const written_rows = n_chunks * m_us;

                        resetGuardedBf16Val(uni_h_next, sent_bf16);
                        resetGuardedBf16Val(uni_n4, sent_bf16);
                        resetGuardedF32Val(uni_dp_hint, sent_f32);
                        resetGuardedF32Val(uni_ip_hint, sent_f32);
                        resetGuardedF32Val(uni_parts_q8, sent_f32);
                        resetGuardedBf16Val(uni_mixed, sent_bf16);
                        resetGuardedBf16Val(uni_inj, sent_bf16);

                        var cmd_u = try ctx.beginCommandBuffer(false);
                        defer cmd_u.release();
                        var enc_u = try cmd_u.beginCompute();
                        for (0..n_chunks) |ci| {
                            const r0 = ci * m_us;
                            const h_c = try viewRowSliceBf16(h_in_all, r0, K, &.{ mi, HC, H });
                            const po_c = try viewRowSliceBf16(prev_out_all, r0, H, &.{ mi, H });
                            const pi_c = try viewRowSliceBf16(prev_inj_all, r0, HC, &.{ mi, HC });
                            const hn_c = try viewRowSliceBf16(uni_h_next, r0, K, &.{ mi, HC, H });
                            const n4_c = try viewRowSliceBf16(uni_n4, r0, K, &.{ mi, HC, H });
                            const dp_c = if (quant == .q8g64)
                                try viewRowSliceF32(uni_parts_q8, r0, HC * (R + HC), &.{ mi, HC, R + HC })
                            else
                                try viewRowSliceF32(uni_dp_hint, r0, HC * R, &.{ mi, HC, R });
                            const ip_c = try viewRowSliceF32(uni_ip_hint, r0, HC * HC, &.{ mi, HC, HC });

                            _ = try hc.encodeHcL1Unified(ctx.dev, &ctx.pipelines, &enc_u, .{
                                .quant = quant,
                                .h_in = h_c,
                                .norm_w = norm_w,
                                .down_w = switch (quant) {
                                    .hint8 => h8_down_q,
                                    .q8g64 => q8_down_w,
                                    .hint4v2, .hint5v2, .hint6v2 => unreachable,
                                },
                                .down_s = if (quant == .q8g64) q8_down_s else h8_down_s,
                                .down_b = if (quant == .q8g64) q8_down_b else null,
                                .inj_w = if (with_inj) (if (quant == .q8g64) q8_inj_w else h8_inj_w) else null,
                                .inj_s = if (with_inj and quant == .q8g64) q8_inj_s else null,
                                .inj_b = if (with_inj and quant == .q8g64) q8_inj_b else null,
                                .prev_out = if (with_write) po_c else null,
                                .prev_inj = if (with_write) pi_c else null,
                                .h_next = if (with_write) hn_c else null,
                                .n4_out = n4_c,
                                .down_part = dp_c,
                                .inj_part = if (quant == .q8g64) null else ip_c,
                            });
                        }
                        enc_u.memoryBarrierBuffers();
                        for (0..n_chunks) |ci| {
                            const r0 = ci * m_us;
                            const n4_c = try viewRowSliceBf16(uni_n4, r0, K, &.{ mi, HC, H });
                            const mx_c = try viewRowSliceBf16(uni_mixed, r0, H, &.{ mi, H });
                            const ij_c = try viewRowSliceBf16(uni_inj, r0, HC, &.{ mi, HC });
                            const dp_c = if (quant == .q8g64)
                                try viewRowSliceF32(uni_parts_q8, r0, HC * (R + HC), &.{ mi, HC, R + HC })
                            else
                                try viewRowSliceF32(uni_dp_hint, r0, HC * R, &.{ mi, HC, R });
                            const ip_c = try viewRowSliceF32(uni_ip_hint, r0, HC * HC, &.{ mi, HC, HC });

                            _ = try hc.encodeHcL2Unified(ctx.dev, &ctx.pipelines, &enc_u, .{
                                .quant = quant,
                                .down_part = dp_c,
                                .up_w = switch (quant) {
                                    .hint8 => h8_up_q,
                                    .q8g64 => q8_up_w,
                                    .hint4v2, .hint5v2, .hint6v2 => unreachable,
                                },
                                .up_s = if (quant == .q8g64) q8_up_s else h8_up_s,
                                .up_b = if (quant == .q8g64) q8_up_b else null,
                                .n4 = n4_c,
                                .inj_part = if (with_inj and quant != .q8g64) ip_c else null,
                                .mixed = mx_c,
                                .inj = if (with_inj) ij_c else null,
                            });
                        }
                        enc_u.end();
                        _ = try cmd_u.commitAndWait();

                        const c_l1 = CheckCtx{ .phase = "indep-L1-vs-main-M1", .quant = quant, .m = m, .with_write = with_write, .with_inj = with_inj, .output = "n4" };
                        const c_l2 = CheckCtx{ .phase = "indep-L2-vs-main-M1", .quant = quant, .m = m, .with_write = with_write, .with_inj = with_inj, .output = "mixed" };

                        // L1 exact 0-ULP checks + unwritten trailing rows & guard tails.
                        if (with_write) {
                            var chn = c_l1;
                            chn.output = "h_next";
                            try expectBitsEqU16(chn, uni_h_next.hostSlice(u16).?[0 .. written_rows * K], ref_h_next.hostSlice(u16).?[0 .. written_rows * K]);
                            try checkTailAndUnwrittenBf16(chn, uni_h_next, written_rows * K, sent_bf16);
                            grand_total_outputs += @as(u64, written_rows * K);
                        } else {
                            var chn = c_l1;
                            chn.output = "h_next_unwritten";
                            try checkTailAndUnwrittenBf16(chn, uni_h_next, 0, sent_bf16);
                        }
                        try expectBitsEqU16(c_l1, uni_n4.hostSlice(u16).?[0 .. written_rows * K], ref_n4.hostSlice(u16).?[0 .. written_rows * K]);
                        try checkTailAndUnwrittenBf16(c_l1, uni_n4, written_rows * K, sent_bf16);
                        l1_n4_counts[q_idx][w_idx][i_idx][m_us - 1] += @as(u64, written_rows * K);
                        grand_total_outputs += @as(u64, written_rows * K);

                        if (quant == .q8g64) {
                            var cpt = c_l1;
                            cpt.output = "parts";
                            try verifyAffinePartsExactAndUnwritten(cpt, uni_parts_q8, ref_parts_q8, written_rows, with_inj, sent_f32);
                            const dp_n: u64 = @as(u64, written_rows * HC * (if (with_inj) R + HC else R));
                            l1_dp_counts[q_idx][w_idx][i_idx][m_us - 1] += dp_n;
                            grand_total_outputs += dp_n;
                        } else {
                            var cdp = c_l1;
                            cdp.output = "down_part";
                            try expectBitsEqU32(cdp, uni_dp_hint.hostSlice(u32).?[0 .. written_rows * HC * R], ref_dp_hint.hostSlice(u32).?[0 .. written_rows * HC * R]);
                            try checkTailAndUnwrittenF32(cdp, uni_dp_hint, written_rows * HC * R, sent_f32);
                            const dp_n: u64 = @as(u64, written_rows * HC * R);
                            l1_dp_counts[q_idx][w_idx][i_idx][m_us - 1] += dp_n;
                            grand_total_outputs += dp_n;

                            var cip = c_l1;
                            cip.output = "inj_part";
                            try expectBitsEqU32(cip, uni_ip_hint.hostSlice(u32).?[0 .. written_rows * HC * HC], ref_ip_hint.hostSlice(u32).?[0 .. written_rows * HC * HC]);
                            try checkTailAndUnwrittenF32(cip, uni_ip_hint, written_rows * HC * HC, sent_f32);
                            grand_total_outputs += @as(u64, written_rows * HC * HC);
                        }

                        // L2 exact 0-ULP checks + unwritten trailing rows & guard tails.
                        try expectBitsEqU16(c_l2, uni_mixed.hostSlice(u16).?[0 .. written_rows * H], ref_mixed.hostSlice(u16).?[0 .. written_rows * H]);
                        try checkTailAndUnwrittenBf16(c_l2, uni_mixed, written_rows * H, sent_bf16);
                        l2_mx_counts[q_idx][w_idx][i_idx][m_us - 1] += @as(u64, written_rows * H);
                        grand_total_outputs += @as(u64, written_rows * H);

                        if (with_inj) {
                            var cij = c_l2;
                            cij.output = "inj";
                            try expectBitsEqU16(cij, uni_inj.hostSlice(u16).?[0 .. written_rows * HC], ref_inj.hostSlice(u16).?[0 .. written_rows * HC]);
                            try checkTailAndUnwrittenBf16(cij, uni_inj, written_rows * HC, sent_bf16);
                            grand_total_outputs += @as(u64, written_rows * HC);
                        } else {
                            var cij = c_l2;
                            cij.output = "inj_unwritten";
                            try checkTailAndUnwrittenBf16(cij, uni_inj, 0, sent_bf16);
                        }
                    }
                }
            }
        }
    }

    // Fail-closed depth proof: EVERY single (pack, write, inj, M in 1..8) case compared >= 1,000,000
    // outputs on L1 n4, L1 down_part/parts, AND L2 mixed!
    var min_l1_n4: u64 = std.math.maxInt(u64);
    var min_l1_dp: u64 = std.math.maxInt(u64);
    var min_l2_mx: u64 = std.math.maxInt(u64);
    for (0..2) |q_idx| {
        for (0..2) |w_idx| {
            for (0..2) |i_idx| {
                for (0..MAX_M) |m_idx| {
                    const n4c = l1_n4_counts[q_idx][w_idx][i_idx][m_idx];
                    const dpc = l1_dp_counts[q_idx][w_idx][i_idx][m_idx];
                    const mxc = l2_mx_counts[q_idx][w_idx][i_idx][m_idx];
                    try std.testing.expect(n4c >= MIN_DENSE_OUTPUTS);
                    try std.testing.expect(dpc >= MIN_DENSE_OUTPUTS);
                    try std.testing.expect(mxc >= MIN_DENSE_OUTPUTS);
                    if (n4c < min_l1_n4) min_l1_n4 = n4c;
                    if (dpc < min_l1_dp) min_l1_dp = dpc;
                    if (mxc < min_l2_mx) min_l2_mx = mxc;
                }
            }
        }
    }
    std.debug.print(
        "[HC-UNIFIED-INDEP] PASS 64x(L1+L2)=128 cases vs main M=1 decode (0 diffs, 0 OOB): min_case_outputs L1.n4={d} L1.down_part={d} L2.mixed={d} grand_total={d}\n",
        .{ min_l1_n4, min_l1_dp, min_l2_mx, grand_total_outputs },
    );
}

fn fillCancelingInputsAndWeights(
    h_in: []u16,
    norm_w: []u16,
    prev_out: []u16,
    prev_inj: []u16,
    h8_down_q: []i8,
    h8_down_s: []f32,
    h8_up_q: []i8,
    h8_up_s: []f32,
    h8_inj_w: []u16,
    q8_down_w: []u32,
    q8_down_s: []u16,
    q8_down_b: []u16,
    q8_inj_w: []u32,
    q8_inj_s: []u16,
    q8_inj_b: []u16,
    q8_up_w: []u32,
    q8_up_s: []u16,
    q8_up_b: []u16,
    n_rows: usize,
) void {
    // Construct canceling-sum activations + weights where large opposite-sign terms (+L, -L)
    // pair across lanes, K-chunks, and streams while small O(1e-3..1e-2) residuals sit near
    // the F32 rounding boundary of L — any reduction-order difference diverges immediately at 0 ULP!
    for (0..n_rows) |row| {
        const row_f: f32 = @floatFromInt(row + 1);
        for (0..HC) |s| {
            const s_sign: f32 = if ((s & 1) == 0) 1.0 else -1.0;
            for (0..H) |j| {
                const pair_sign: f32 = if ((j & 1) == 0) 1.0 else -1.0;
                const blk_sign: f32 = if (((j >> 8) & 1) == 0) 1.0 else -1.0;
                const r = splitmix64Next(0xCACC_0001 +% @as(u64, @intCast(row)), @as(u64, @intCast(s * H + j)) + 1);
                const resid: f32 = (@as(f32, @floatFromInt(r & 0xFF)) / 256.0 - 0.5) * 0.0625;
                // Large canceling carrier (+/- 32.0) + small non-canceling residual.
                const v: f32 = s_sign * pair_sign * blk_sign * (32.0 + 0.5 * row_f) + resid;
                h_in[(row * HC + s) * H + j] = f32ToBf16Bits(v);
            }
        }
        for (0..H) |j| {
            const sign: f32 = if ((j & 1) == 0) 1.0 else -1.0;
            const r = splitmix64Next(0xCACC_0002 +% @as(u64, @intCast(row)), @as(u64, @intCast(j)) + 1);
            const resid: f32 = (@as(f32, @floatFromInt(r & 0xFF)) / 256.0 - 0.5) * 0.03125;
            prev_out[row * H + j] = f32ToBf16Bits(sign * 16.0 + resid);
        }
        for (0..HC) |s| {
            const sign: f32 = if ((s & 1) == 0) 1.0 else -1.0;
            prev_inj[row * HC + s] = f32ToBf16Bits(sign * (1.0 + 0.0625 * row_f));
        }
    }
    for (0..K) |i| {
        const sign: f32 = if (((i >> 4) & 1) == 0) 1.0 else -1.0;
        const r = splitmix64Next(0xCACC_0003, @as(u64, @intCast(i)) + 1);
        const jit: f32 = (@as(f32, @floatFromInt(r & 0x3F)) / 64.0 - 0.5) * 0.0625;
        norm_w[i] = f32ToBf16Bits(sign * 1.0 + jit);
    }

    // HINT8 canceling weights: opposite-sign +/-120 carriers + small +/-3 residual across blocks/lanes.
    for (0..R) |n| {
        for (0..K) |k| {
            const r = splitmix64Next(0xCACC_1001, @as(u64, @intCast(n * K + k)) + 1);
            const res: i32 = @as(i32, @intCast(r % 7)) - 3;
            const sign: i32 = if ((((k >> 4) ^ (k & 1)) & 1) == 0) 120 else -120;
            h8_down_q[n * K + k] = @intCast(sign + res);
        }
    }
    for (0..(K / 256)) |blk| {
        const bsign: f32 = if ((blk & 1) == 0) 1.0 else -1.0;
        for (0..R) |n| {
            const r = splitmix64Next(0xCACC_1002, @as(u64, @intCast(blk * R + n)) + 1);
            const jit: f32 = (@as(f32, @floatFromInt(r & 0xFF)) / 256.0 - 0.5) * 0.0002;
            h8_down_s[blk * R + n] = bsign * 0.004 + jit;
        }
    }
    for (0..H) |j| {
        for (0..HC) |h| {
            const wrow = j * HC + h;
            const hsign: i32 = if ((h & 1) == 0) 1 else -1;
            for (0..R) |k| {
                const r = splitmix64Next(0xCACC_1003, @as(u64, @intCast(wrow * R + k)) + 1);
                const res: i32 = @as(i32, @intCast(r % 7)) - 3;
                const qsign: i32 = if (((k >> 6) & 1) == 0) 120 else -120;
                h8_up_q[wrow * R + k] = @intCast(hsign * qsign + res);
            }
            const rs = splitmix64Next(0xCACC_1004, @as(u64, @intCast(wrow)) + 1);
            const s_jit: f32 = (@as(f32, @floatFromInt(rs & 0xFF)) / 256.0 - 0.5) * 0.001;
            const base_s: f32 = if ((h & 1) == 0) 0.01 else -0.01;
            h8_up_s[wrow] = base_s + s_jit;
        }
    }
    for (0..K) |k| {
        const ksign: f32 = if ((k & 1) == 0) 1.0 else -1.0;
        for (0..HC) |o| {
            const r = splitmix64Next(0xCACC_1005, @as(u64, @intCast(k * HC + o)) + 1);
            const resid: f32 = (@as(f32, @floatFromInt(r & 0xFF)) / 256.0 - 0.5) * 0.004;
            h8_inj_w[k * HC + o] = f32ToBf16Bits(ksign * 0.25 + resid);
        }
    }

    // oQ4e Affine Q8-G64 canceling weights: packed bytes alternating 250 / 5 with centered biases
    // so dequantized terms cancel across c=0..31 and K-blocks while leaving small rounding residuals.
    for (0..q8_down_w.len) |i| {
        const r = splitmix64Next(0xCACC_2001, @as(u64, @intCast(i)) + 1);
        const hi: u32 = 248 + @as(u32, @truncate(r & 3));
        const lo: u32 = 4 + @as(u32, @truncate((r >> 2) & 3));
        q8_down_w[i] = if ((i & 1) == 0)
            (hi | (lo << 8) | (hi << 16) | (lo << 24))
        else
            (lo | (hi << 8) | (lo << 16) | (hi << 24));
    }
    for (0..q8_down_s.len) |i| {
        const s_val: f32 = if ((i & 1) == 0) 0.008 else -0.008;
        q8_down_s[i] = f32ToBf16Bits(s_val);
        const r = splitmix64Next(0xCACC_2002, @as(u64, @intCast(i)) + 1);
        const jit: f32 = (@as(f32, @floatFromInt(r & 0xFF)) / 256.0 - 0.5) * 0.001;
        q8_down_b[i] = f32ToBf16Bits(-127.5 * s_val + jit);
    }
    for (0..q8_inj_w.len) |i| {
        const r = splitmix64Next(0xCACC_2003, @as(u64, @intCast(i)) + 1);
        const hi: u32 = 248 + @as(u32, @truncate(r & 3));
        const lo: u32 = 4 + @as(u32, @truncate((r >> 2) & 3));
        q8_inj_w[i] = hi | (lo << 8) | (lo << 16) | (hi << 24);
    }
    for (0..q8_inj_s.len) |i| {
        const s_val: f32 = if ((i & 1) == 0) 0.006 else -0.006;
        q8_inj_s[i] = f32ToBf16Bits(s_val);
        q8_inj_b[i] = f32ToBf16Bits(-127.5 * s_val);
    }
    // L2 up_w [8192, 64] U32 (32 uint2s = c=0..31 per row): put huge +carrier at c=0, tiny resid at c=1..30,
    // and matching -carrier at c=31 so ONLY exact left-to-right c=0..31 order produces the exact bits!
    for (0..K) |row| {
        for (0..32) |c| {
            const idx0 = row * 64 + c * 2;
            const r = splitmix64Next(0xCACC_2004, @as(u64, @intCast(row * 32 + c)) + 1);
            if (c == 0) {
                q8_up_w[idx0 + 0] = 0xFAFAFAFA;
                q8_up_w[idx0 + 1] = 0xFAFAFAFA;
            } else if (c == 31) {
                q8_up_w[idx0 + 0] = 0x05050505;
                q8_up_w[idx0 + 1] = 0x05050505;
            } else {
                const b0: u32 = 125 + @as(u32, @truncate(r & 7));
                const b1: u32 = 125 + @as(u32, @truncate((r >> 3) & 7));
                q8_up_w[idx0 + 0] = b0 | (b1 << 8) | (b0 << 16) | (b1 << 24);
                q8_up_w[idx0 + 1] = b1 | (b0 << 8) | (b1 << 16) | (b0 << 24);
            }
        }
        for (0..4) |g| {
            const s_val: f32 = if (g == 0 or g == 3) 0.04 else 0.002;
            q8_up_s[row * 4 + g] = f32ToBf16Bits(s_val);
            const r = splitmix64Next(0xCACC_2005, @as(u64, @intCast(row * 4 + g)) + 1);
            const jit: f32 = (@as(f32, @floatFromInt(r & 0xFF)) / 256.0 - 0.5) * 0.0005;
            q8_up_b[row * 4 + g] = f32ToBf16Bits(-127.5 * s_val + jit);
        }
    }
}

test "gpu-hc-unified-parity: chunked M = 9, 11, 12, 14, 16 (zero new pipelines) + canceling-sum reduction-order proof (HINT8 + oQ4e, L1 + L2)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const h_in_all = try arena.allocTensor(&.{ MAX_DISPATCH_M, HC, H }, .bfloat16);
    const norm_w = try arena.allocTensor(&.{ HC, H }, .bfloat16);
    const prev_out_all = try arena.allocTensor(&.{ MAX_DISPATCH_M, H }, .bfloat16);
    const prev_inj_all = try arena.allocTensor(&.{ MAX_DISPATCH_M, HC }, .bfloat16);

    const h8_down_q = try arena.allocTensor(&.{ R, K }, .int8);
    const h8_down_s = try arena.allocTensor(&.{ K / 256, R }, .float32);
    const h8_up_q = try arena.allocTensor(&.{ H, HC, R }, .int8);
    const h8_up_s = try arena.allocTensor(&.{ H, HC }, .float32);
    const h8_inj_w = try arena.allocTensor(&.{ K, HC }, .bfloat16);

    const q8_down_w = try arena.allocTensor(&.{ R, K / 4 }, .uint32);
    const q8_down_s = try arena.allocTensor(&.{ R, K / 64 }, .bfloat16);
    const q8_down_b = try arena.allocTensor(&.{ R, K / 64 }, .bfloat16);
    const q8_inj_w = try arena.allocTensor(&.{ HC, K / 4 }, .uint32);
    const q8_inj_s = try arena.allocTensor(&.{ HC, K / 64 }, .bfloat16);
    const q8_inj_b = try arena.allocTensor(&.{ HC, K / 64 }, .bfloat16);
    const q8_up_w = try arena.allocTensor(&.{ K, R / 4 }, .uint32);
    const q8_up_s = try arena.allocTensor(&.{ K, R / 64 }, .bfloat16);
    const q8_up_b = try arena.allocTensor(&.{ K, R / 64 }, .bfloat16);

    const ref_h_next = try allocGuardedBf16(&arena, &.{ MAX_DISPATCH_M, HC, H });
    const ref_n4 = try allocGuardedBf16(&arena, &.{ MAX_DISPATCH_M, HC, H });
    const ref_dp_hint = try allocGuardedF32(&arena, &.{ MAX_DISPATCH_M, HC, R });
    const ref_ip_hint = try allocGuardedF32(&arena, &.{ MAX_DISPATCH_M, HC, HC });
    const ref_parts_q8 = try allocGuardedF32(&arena, &.{ MAX_DISPATCH_M, HC, R + HC });
    const ref_mixed = try allocGuardedBf16(&arena, &.{ MAX_DISPATCH_M, H });
    const ref_inj = try allocGuardedBf16(&arena, &.{ MAX_DISPATCH_M, HC });

    const uni_h_next = try allocGuardedBf16(&arena, &.{ MAX_DISPATCH_M, HC, H });
    const uni_n4 = try allocGuardedBf16(&arena, &.{ MAX_DISPATCH_M, HC, H });
    const uni_dp_hint = try allocGuardedF32(&arena, &.{ MAX_DISPATCH_M, HC, R });
    const uni_ip_hint = try allocGuardedF32(&arena, &.{ MAX_DISPATCH_M, HC, HC });
    const uni_parts_q8 = try allocGuardedF32(&arena, &.{ MAX_DISPATCH_M, HC, R + HC });
    const uni_mixed = try allocGuardedBf16(&arena, &.{ MAX_DISPATCH_M, H });
    const uni_inj = try allocGuardedBf16(&arena, &.{ MAX_DISPATCH_M, HC });

    // Round 0: general edge-row inputs across M = 9, 11, 12, 14, 16 (chunked 8-row dispatch;
    //          M = 11 [8+3] and M = 14 [8+6] mix #243 and pre-#243 L2 kernels in one call).
    // Round 1: canceling-sum reduction-order stress round across M = 1..6, 8, 9, 11, 12, 14, 16.
    const RoundCfg = struct {
        label: []const u8,
        canceling: bool,
        ms: []const u32,
    };
    const rounds = [_]RoundCfg{
        .{ .label = "chunked-M9-11-12-14-16", .canceling = false, .ms = &.{ 9, 11, 12, 14, 16 } },
        .{ .label = "canceling-sum", .canceling = true, .ms = &.{ 1, 2, 3, 4, 5, 6, 8, 9, 11, 12, 14, 16 } },
    };

    var total_cases: usize = 0;
    for (rounds, 0..) |round, r_idx| {
        const sent_bf16: u16 = if ((r_idx & 1) == 0) SENTINEL_BF16 else SENTINEL_BF16_ALT;
        const sent_f32: u32 = if ((r_idx & 1) == 0) SENTINEL_F32 else SENTINEL_F32_ALT;

        if (round.canceling) {
            fillCancelingInputsAndWeights(
                h_in_all.hostSlice(u16).?,
                norm_w.hostSlice(u16).?,
                prev_out_all.hostSlice(u16).?,
                prev_inj_all.hostSlice(u16).?,
                h8_down_q.hostSlice(i8).?,
                h8_down_s.hostSlice(f32).?,
                h8_up_q.hostSlice(i8).?,
                h8_up_s.hostSlice(f32).?,
                h8_inj_w.hostSlice(u16).?,
                q8_down_w.hostSlice(u32).?,
                q8_down_s.hostSlice(u16).?,
                q8_down_b.hostSlice(u16).?,
                q8_inj_w.hostSlice(u32).?,
                q8_inj_s.hostSlice(u16).?,
                q8_inj_b.hostSlice(u16).?,
                q8_up_w.hostSlice(u32).?,
                q8_up_s.hostSlice(u16).?,
                q8_up_b.hostSlice(u16).?,
                MAX_DISPATCH_M,
            );
        } else {
            plantEdgeRows(h_in_all.hostSlice(u16).?, prev_out_all.hostSlice(u16).?, prev_inj_all.hostSlice(u16).?, MAX_DISPATCH_M, 0xF0001);
            fillBf16(norm_w.hostSlice(u16).?, 0xF0002, 1.0);
            fillI8(h8_down_q.hostSlice(i8).?, 0xF1001);
            fillF32(h8_down_s.hostSlice(f32).?, 0xF1002, 0.0005);
            fillI8(h8_up_q.hostSlice(i8).?, 0xF1003);
            fillF32(h8_up_s.hostSlice(f32).?, 0xF1004, 0.0025);
            fillBf16(h8_inj_w.hostSlice(u16).?, 0xF1005, 0.05);
            fillU32(q8_down_w.hostSlice(u32).?, 0xF2001);
            fillBf16(q8_down_s.hostSlice(u16).?, 0xF2002, 0.002);
            fillBf16BiasCentered(q8_down_b.hostSlice(u16).?, q8_down_s.hostSlice(u16).?, 0xF2003, 0.0005);
            fillU32(q8_inj_w.hostSlice(u32).?, 0xF2004);
            fillBf16(q8_inj_s.hostSlice(u16).?, 0xF2005, 0.002);
            fillBf16BiasCentered(q8_inj_b.hostSlice(u16).?, q8_inj_s.hostSlice(u16).?, 0xF2006, 0.0005);
            fillU32(q8_up_w.hostSlice(u32).?, 0xF2007);
            fillBf16(q8_up_s.hostSlice(u16).?, 0xF2008, 0.002);
            fillBf16BiasCentered(q8_up_b.hostSlice(u16).?, q8_up_s.hostSlice(u16).?, 0xF2009, 0.0005);
        }

        for ([_]hc.HcQuant{ .hint8, .q8g64 }) |quant| {
            for ([_]bool{ false, true }) |with_write| {
                for ([_]bool{ false, true }) |with_inj| {
                    // Build 1-row (M=1) dedicated reference for all 16 rows.
                    resetGuardedBf16Val(ref_h_next, 0x5A5A);
                    resetGuardedBf16Val(ref_n4, 0x5A5A);
                    resetGuardedF32Val(ref_dp_hint, 0x5A5A5A5A);
                    resetGuardedF32Val(ref_ip_hint, 0x5A5A5A5A);
                    resetGuardedF32Val(ref_parts_q8, 0x5A5A5A5A);
                    resetGuardedBf16Val(ref_mixed, 0x5A5A);
                    resetGuardedBf16Val(ref_inj, 0x5A5A);
                    {
                        var cb = try ctx.beginCommandBuffer(false);
                        defer cb.release();
                        var enc = try cb.beginCompute();
                        for (0..MAX_DISPATCH_M) |r| {
                            const h_r = try viewRowSliceBf16(h_in_all, r, K, &.{ 1, HC, H });
                            const po_r = try viewRowSliceBf16(prev_out_all, r, H, &.{ 1, H });
                            const pi_r = try viewRowSliceBf16(prev_inj_all, r, HC, &.{ 1, HC });
                            const hn_r = try viewRowSliceBf16(ref_h_next, r, K, &.{ 1, HC, H });
                            const n4_r = try viewRowSliceBf16(ref_n4, r, K, &.{ 1, HC, H });
                            const dp_r = if (quant == .q8g64)
                                try viewRowSliceF32(ref_parts_q8, r, HC * (R + HC), &.{ 1, HC, R + HC })
                            else
                                try viewRowSliceF32(ref_dp_hint, r, HC * R, &.{ 1, HC, R });
                            const ip_r = try viewRowSliceF32(ref_ip_hint, r, HC * HC, &.{ 1, HC, HC });
                            _ = try hc.encodeHcL1Unified(ctx.dev, &ctx.pipelines, &enc, .{
                                .quant = quant,
                                .h_in = h_r,
                                .norm_w = norm_w,
                                .down_w = switch (quant) {
                                    .hint8 => h8_down_q,
                                    .q8g64 => q8_down_w,
                                    .hint4v2, .hint5v2, .hint6v2 => unreachable,
                                },
                                .down_s = if (quant == .q8g64) q8_down_s else h8_down_s,
                                .down_b = if (quant == .q8g64) q8_down_b else null,
                                .inj_w = if (with_inj) (if (quant == .q8g64) q8_inj_w else h8_inj_w) else null,
                                .inj_s = if (with_inj and quant == .q8g64) q8_inj_s else null,
                                .inj_b = if (with_inj and quant == .q8g64) q8_inj_b else null,
                                .prev_out = if (with_write) po_r else null,
                                .prev_inj = if (with_write) pi_r else null,
                                .h_next = if (with_write) hn_r else null,
                                .n4_out = n4_r,
                                .down_part = dp_r,
                                .inj_part = if (quant == .q8g64) null else ip_r,
                            });
                        }
                        enc.memoryBarrierBuffers();
                        for (0..MAX_DISPATCH_M) |r| {
                            const n4_r = try viewRowSliceBf16(ref_n4, r, K, &.{ 1, HC, H });
                            const mx_r = try viewRowSliceBf16(ref_mixed, r, H, &.{ 1, H });
                            const ij_r = try viewRowSliceBf16(ref_inj, r, HC, &.{ 1, HC });
                            const dp_r = if (quant == .q8g64)
                                try viewRowSliceF32(ref_parts_q8, r, HC * (R + HC), &.{ 1, HC, R + HC })
                            else
                                try viewRowSliceF32(ref_dp_hint, r, HC * R, &.{ 1, HC, R });
                            const ip_r = try viewRowSliceF32(ref_ip_hint, r, HC * HC, &.{ 1, HC, HC });
                            _ = try hc.encodeHcL2Unified(ctx.dev, &ctx.pipelines, &enc, .{
                                .quant = quant,
                                .down_part = dp_r,
                                .up_w = switch (quant) {
                                    .hint8 => h8_up_q,
                                    .q8g64 => q8_up_w,
                                    .hint4v2, .hint5v2, .hint6v2 => unreachable,
                                },
                                .up_s = if (quant == .q8g64) q8_up_s else h8_up_s,
                                .up_b = if (quant == .q8g64) q8_up_b else null,
                                .n4 = n4_r,
                                .inj_part = if (with_inj and quant != .q8g64) ip_r else null,
                                .mixed = mx_r,
                                .inj = if (with_inj) ij_r else null,
                            });
                        }
                        enc.end();
                        _ = try cb.commitAndWait();
                        var st: n4.Stream = .{};
                        if (with_write) st.updateSlice(u16, ref_h_next.hostSlice(u16).?[0 .. MAX_DISPATCH_M * K]);
                        st.updateSlice(u16, ref_n4.hostSlice(u16).?[0 .. MAX_DISPATCH_M * K]);
                        if (quant == .q8g64) {
                            const cols_p: usize = R + HC;
                            const active_p: usize = if (with_inj) cols_p else R;
                            const rp = ref_parts_q8.hostSlice(u32).?;
                            for (0..MAX_DISPATCH_M * HC) |s_idx| {
                                st.updateSlice(u32, rp[s_idx * cols_p ..][0..active_p]);
                            }
                        } else {
                            st.updateSlice(u32, ref_dp_hint.hostSlice(u32).?[0 .. MAX_DISPATCH_M * HC * R]);
                            st.updateSlice(u32, ref_ip_hint.hostSlice(u32).?[0 .. MAX_DISPATCH_M * HC * HC]);
                        }
                        st.updateSlice(u16, ref_mixed.hostSlice(u16).?[0 .. MAX_DISPATCH_M * H]);
                        if (with_inj) st.updateSlice(u16, ref_inj.hostSlice(u16).?[0 .. MAX_DISPATCH_M * HC]);
                        try n4.expectHexKeyFmt("hc_t3_r{d}_{s}_w{d}_i{d}", .{ r_idx, @tagName(quant), @intFromBool(with_write), @intFromBool(with_inj) }, st.finalHex());
                    }

                    // Run single encodeHcL1Unified -> barrier -> encodeHcL2Unified for each M in round.ms!
                    for (round.ms) |m| {
                        const m_us: usize = @intCast(m);
                        const mi: i32 = @intCast(m);

                        resetGuardedBf16Val(uni_h_next, sent_bf16);
                        resetGuardedBf16Val(uni_n4, sent_bf16);
                        resetGuardedF32Val(uni_dp_hint, sent_f32);
                        resetGuardedF32Val(uni_ip_hint, sent_f32);
                        resetGuardedF32Val(uni_parts_q8, sent_f32);
                        resetGuardedBf16Val(uni_mixed, sent_bf16);
                        resetGuardedBf16Val(uni_inj, sent_bf16);

                        // Alternate 3D [M,4,2048] and 4D [1,M,4,2048] / [1,M,4,1] views to cover all rank slicers.
                        const use_4d = (m == 12);
                        const h_in_v = if (use_4d)
                            try viewSlice(h_in_all, &.{ 1, mi, HC, H }, .bfloat16)
                        else
                            try viewSlice(h_in_all, &.{ mi, HC, H }, .bfloat16);
                        const po_v = if (use_4d)
                            try viewSlice(prev_out_all, &.{ 1, mi, H }, .bfloat16)
                        else
                            try viewSlice(prev_out_all, &.{ mi, H }, .bfloat16);
                        const pi_v = if (use_4d)
                            try viewSlice(prev_inj_all, &.{ 1, mi, HC, 1 }, .bfloat16)
                        else
                            try viewSlice(prev_inj_all, &.{ mi, HC }, .bfloat16);
                        const hn_v = if (use_4d)
                            try viewSlice(uni_h_next, &.{ 1, mi, HC, H }, .bfloat16)
                        else
                            try viewSlice(uni_h_next, &.{ mi, HC, H }, .bfloat16);
                        const n4_v = if (use_4d)
                            try viewSlice(uni_n4, &.{ 1, mi, HC, H }, .bfloat16)
                        else
                            try viewSlice(uni_n4, &.{ mi, HC, H }, .bfloat16);
                        const dp_v = if (quant == .q8g64)
                            try viewSlice(uni_parts_q8, &.{ mi, HC, R + HC }, .float32)
                        else
                            try viewSlice(uni_dp_hint, &.{ mi, HC, R }, .float32);
                        const ip_v = try viewSlice(uni_ip_hint, &.{ mi, HC, HC }, .float32);
                        const mx_v = if (use_4d)
                            try viewSlice(uni_mixed, &.{ 1, mi, H }, .bfloat16)
                        else
                            try viewSlice(uni_mixed, &.{ mi, H }, .bfloat16);
                        const ij_v = if (use_4d)
                            try viewSlice(uni_inj, &.{ 1, mi, HC, 1 }, .bfloat16)
                        else
                            try viewSlice(uni_inj, &.{ mi, HC }, .bfloat16);

                        var cb = try ctx.beginCommandBuffer(false);
                        defer cb.release();
                        var enc = try cb.beginComputeConcurrent();
                        _ = try hc.encodeHcL1Unified(ctx.dev, &ctx.pipelines, &enc, .{
                            .quant = quant,
                            .h_in = h_in_v,
                            .norm_w = norm_w,
                            .down_w = switch (quant) {
                                .hint8 => h8_down_q,
                                .q8g64 => q8_down_w,
                                .hint4v2, .hint5v2, .hint6v2 => unreachable,
                            },
                            .down_s = if (quant == .q8g64) q8_down_s else h8_down_s,
                            .down_b = if (quant == .q8g64) q8_down_b else null,
                            .inj_w = if (with_inj) (if (quant == .q8g64) q8_inj_w else h8_inj_w) else null,
                            .inj_s = if (with_inj and quant == .q8g64) q8_inj_s else null,
                            .inj_b = if (with_inj and quant == .q8g64) q8_inj_b else null,
                            .prev_out = if (with_write) po_v else null,
                            .prev_inj = if (with_write) pi_v else null,
                            .h_next = if (with_write) hn_v else null,
                            .n4_out = n4_v,
                            .down_part = dp_v,
                            .inj_part = if (quant == .q8g64) null else ip_v,
                        });
                        enc.memoryBarrierBuffers();
                        _ = try hc.encodeHcL2Unified(ctx.dev, &ctx.pipelines, &enc, .{
                            .quant = quant,
                            .down_part = dp_v,
                            .up_w = switch (quant) {
                                .hint8 => h8_up_q,
                                .q8g64 => q8_up_w,
                                .hint4v2, .hint5v2, .hint6v2 => unreachable,
                            },
                            .up_s = if (quant == .q8g64) q8_up_s else h8_up_s,
                            .up_b = if (quant == .q8g64) q8_up_b else null,
                            .n4 = n4_v,
                            .inj_part = if (with_inj and quant != .q8g64) ip_v else null,
                            .mixed = mx_v,
                            .inj = if (with_inj) ij_v else null,
                        });
                        enc.end();
                        _ = try cb.commitAndWait();

                        const c_l1 = CheckCtx{ .phase = round.label, .quant = quant, .m = m, .with_write = with_write, .with_inj = with_inj, .output = "n4" };
                        const c_l2 = CheckCtx{ .phase = round.label, .quant = quant, .m = m, .with_write = with_write, .with_inj = with_inj, .output = "mixed" };

                        if (with_write) {
                            var chn = c_l1;
                            chn.output = "h_next";
                            try expectBitsEqU16(chn, uni_h_next.hostSlice(u16).?[0 .. m_us * K], ref_h_next.hostSlice(u16).?[0 .. m_us * K]);
                            try checkTailAndUnwrittenBf16(chn, uni_h_next, m_us * K, sent_bf16);
                        } else {
                            var chn = c_l1;
                            chn.output = "h_next_unwritten";
                            try checkTailAndUnwrittenBf16(chn, uni_h_next, 0, sent_bf16);
                        }
                        try expectBitsEqU16(c_l1, uni_n4.hostSlice(u16).?[0 .. m_us * K], ref_n4.hostSlice(u16).?[0 .. m_us * K]);
                        try checkTailAndUnwrittenBf16(c_l1, uni_n4, m_us * K, sent_bf16);

                        if (quant == .q8g64) {
                            var cpt = c_l1;
                            cpt.output = "parts";
                            try verifyAffinePartsExactAndUnwritten(cpt, uni_parts_q8, ref_parts_q8, m_us, with_inj, sent_f32);
                        } else {
                            var cdp = c_l1;
                            cdp.output = "down_part";
                            try expectBitsEqU32(cdp, uni_dp_hint.hostSlice(u32).?[0 .. m_us * HC * R], ref_dp_hint.hostSlice(u32).?[0 .. m_us * HC * R]);
                            try checkTailAndUnwrittenF32(cdp, uni_dp_hint, m_us * HC * R, sent_f32);

                            var cip = c_l1;
                            cip.output = "inj_part";
                            try expectBitsEqU32(cip, uni_ip_hint.hostSlice(u32).?[0 .. m_us * HC * HC], ref_ip_hint.hostSlice(u32).?[0 .. m_us * HC * HC]);
                            try checkTailAndUnwrittenF32(cip, uni_ip_hint, m_us * HC * HC, sent_f32);
                        }

                        try expectBitsEqU16(c_l2, uni_mixed.hostSlice(u16).?[0 .. m_us * H], ref_mixed.hostSlice(u16).?[0 .. m_us * H]);
                        try checkTailAndUnwrittenBf16(c_l2, uni_mixed, m_us * H, sent_bf16);
                        if (with_inj) {
                            var cij = c_l2;
                            cij.output = "inj";
                            try expectBitsEqU16(cij, uni_inj.hostSlice(u16).?[0 .. m_us * HC], ref_inj.hostSlice(u16).?[0 .. m_us * HC]);
                            try checkTailAndUnwrittenBf16(cij, uni_inj, m_us * HC, sent_bf16);
                        } else {
                            var cij = c_l2;
                            cij.output = "inj_unwritten";
                            try checkTailAndUnwrittenBf16(cij, uni_inj, 0, sent_bf16);
                        }
                        total_cases += 1;
                    }
                }
            }
        }
    }

    std.debug.print(
        "[HC-UNIFIED-CHUNK-CANCEL] PASS {d} cases (M=9,12,16 chunked + canceling-sum M=1..16 across HINT8 & oQ4e, 0 diffs, 0 OOB)\n",
        .{total_cases},
    );
}

fn countOverlapping(haystack: []const u8, needle: []const u8) usize {
    if (needle.len == 0 or needle.len > haystack.len) return 0;
    var hits: usize = 0;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, haystack, pos, needle)) |found| {
        hits += 1;
        pos = found + 1;
    }
    return hits;
}

fn applyUniqueMslPatch(
    allocator: std.mem.Allocator,
    msl_source: []const u8,
    name: []const u8,
    needle: []const u8,
    replacement: []const u8,
) ![]u8 {
    if (needle.len == 0) return error.EmptyMutantNeedle;
    if (std.mem.eql(u8, needle, replacement)) return error.MutantNoOpReplacement;
    const hits = countOverlapping(msl_source, needle);
    if (hits != 1) {
        std.debug.print("[HC-MUTANT {s}] FAIL: needle matched {d} times (must be 1)\n", .{ name, hits });
        return if (hits == 0) error.MutantNeedleNotFound else error.MutantNeedleAmbiguous;
    }
    const pos = std.mem.indexOf(u8, msl_source, needle).?;
    const out = try allocator.alloc(u8, msl_source.len - needle.len + replacement.len);
    @memcpy(out[0..pos], msl_source[0..pos]);
    @memcpy(out[pos .. pos + replacement.len], replacement);
    @memcpy(out[pos + replacement.len ..], msl_source[pos + needle.len ..]);
    return out;
}

fn countStrictKillsU16(ref: []const u16, mut: []const u16, sentinel: u16) usize {
    var kills: usize = 0;
    for (ref, mut) |a, b| {
        if (b != sentinel and a != b) kills += 1;
    }
    return kills;
}

fn countStrictKillsU32(ref: []const u32, mut: []const u32, sentinel: u32) usize {
    var kills: usize = 0;
    for (ref, mut) |a, b| {
        if (b != sentinel and a != b) kills += 1;
    }
    return kills;
}

const HcShaderMutant = struct {
    name: []const u8,
    needle: []const u8,
    replacement: []const u8,
    // Expected kills mask (bit 0 = h_next/mixed, bit 1 = n4/inj, bit 2 = down_part/parts, bit 3 = inj_part)
    expect_killed_mask: u4,
    // Expected unchanged mask (must remain 0-ULP identical to reference)
    expect_unchanged_mask: u4,
};

fn l1BundleFor(quant: hc.HcQuant, with_write: bool, with_inj: bool) qs.KernelBundle {
    for (hc.hc_unified.L1_TABLE) |row| {
        if (row.quant == quant and row.with_write == with_write and row.with_inj == with_inj) return row.bundle;
    }
    unreachable;
}

fn l2BundleFor(quant: hc.HcQuant, with_inj: bool, m_rows: u32) qs.KernelBundle {
    const tidx = hc.hc_unified.findL2Row(quant, with_inj, m_rows) orelse unreachable;
    return hc.hc_unified.L2_TABLE[tidx].bundle;
}

test "gpu-hc-unified-parity: compiled GPU shader mutants across HINT8 and oQ4e (L1 & L2, all schedules, dual-sentinel positive control)" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const h_in_full = try arena.allocTensor(&.{ MAX_M, HC, H }, .bfloat16);
    const norm_w = try arena.allocTensor(&.{ HC, H }, .bfloat16);
    const prev_out_full = try arena.allocTensor(&.{ MAX_M, H }, .bfloat16);
    const prev_inj_full = try arena.allocTensor(&.{ MAX_M, HC }, .bfloat16);
    plantEdgeRows(h_in_full.hostSlice(u16).?, prev_out_full.hostSlice(u16).?, prev_inj_full.hostSlice(u16).?, MAX_M, 0xD0000);
    fillBf16(norm_w.hostSlice(u16).?, 0xD0001, 1.0);

    const h8_down_q = try arena.allocTensor(&.{ R, K }, .int8);
    const h8_down_s = try arena.allocTensor(&.{ K / 256, R }, .float32);
    const h8_up_q = try arena.allocTensor(&.{ H, HC, R }, .int8);
    const h8_up_s = try arena.allocTensor(&.{ H, HC }, .float32);
    const h8_inj_w = try arena.allocTensor(&.{ K, HC }, .bfloat16);
    fillI8(h8_down_q.hostSlice(i8).?, 0xD1001);
    fillF32(h8_down_s.hostSlice(f32).?, 0xD1002, 0.0005);
    fillI8(h8_up_q.hostSlice(i8).?, 0xD1003);
    fillF32(h8_up_s.hostSlice(f32).?, 0xD1004, 0.0025);
    fillBf16(h8_inj_w.hostSlice(u16).?, 0xD1005, 0.05);

    const q8_down_w = try arena.allocTensor(&.{ R, K / 4 }, .uint32);
    const q8_down_s = try arena.allocTensor(&.{ R, K / 64 }, .bfloat16);
    const q8_down_b = try arena.allocTensor(&.{ R, K / 64 }, .bfloat16);
    const q8_inj_w = try arena.allocTensor(&.{ HC, K / 4 }, .uint32);
    const q8_inj_s = try arena.allocTensor(&.{ HC, K / 64 }, .bfloat16);
    const q8_inj_b = try arena.allocTensor(&.{ HC, K / 64 }, .bfloat16);
    const q8_up_w = try arena.allocTensor(&.{ K, R / 4 }, .uint32);
    const q8_up_s = try arena.allocTensor(&.{ K, R / 64 }, .bfloat16);
    const q8_up_b = try arena.allocTensor(&.{ K, R / 64 }, .bfloat16);
    fillU32(q8_down_w.hostSlice(u32).?, 0xD3001);
    fillBf16(q8_down_s.hostSlice(u16).?, 0xD3002, 0.002);
    fillBf16BiasCentered(q8_down_b.hostSlice(u16).?, q8_down_s.hostSlice(u16).?, 0xD3003, 0.0005);
    fillU32(q8_inj_w.hostSlice(u32).?, 0xD3004);
    fillBf16(q8_inj_s.hostSlice(u16).?, 0xD3005, 0.002);
    fillBf16BiasCentered(q8_inj_b.hostSlice(u16).?, q8_inj_s.hostSlice(u16).?, 0xD3006, 0.0005);
    fillU32(q8_up_w.hostSlice(u32).?, 0xD3007);
    fillBf16(q8_up_s.hostSlice(u16).?, 0xD3008, 0.002);
    fillBf16BiasCentered(q8_up_b.hostSlice(u16).?, q8_up_s.hostSlice(u16).?, 0xD3009, 0.0005);

    const ref_hn = try allocGuardedBf16(&arena, &.{ MAX_M, HC, H });
    const ref_n4 = try allocGuardedBf16(&arena, &.{ MAX_M, HC, H });
    const ref_dp = try allocGuardedF32(&arena, &.{ MAX_M, HC, R });
    const ref_ip = try allocGuardedF32(&arena, &.{ MAX_M, HC, HC });
    const ref_pt = try allocGuardedF32(&arena, &.{ MAX_M, HC, R + HC });
    const ref_mx = try allocGuardedBf16(&arena, &.{ MAX_M, H });
    const ref_ij = try allocGuardedBf16(&arena, &.{ MAX_M, HC });

    const mut_hn = try allocGuardedBf16(&arena, &.{ MAX_M, HC, H });
    const mut_n4 = try allocGuardedBf16(&arena, &.{ MAX_M, HC, H });
    const mut_dp = try allocGuardedF32(&arena, &.{ MAX_M, HC, R });
    const mut_ip = try allocGuardedF32(&arena, &.{ MAX_M, HC, HC });
    const mut_pt = try allocGuardedF32(&arena, &.{ MAX_M, HC, R + HC });
    const mut_mx = try allocGuardedBf16(&arena, &.{ MAX_M, H });
    const mut_ij = try allocGuardedBf16(&arena, &.{ MAX_M, HC });

    const L1Suite = struct { quant: hc.HcQuant, m: u32, mutants: []const HcShaderMutant };
    const l1_hint8_mutants = [_]HcShaderMutant{
        .{
            .name = "l1_hint8_wrong_write_round",
            .needle = "const bfloat bf0 = bfloat(float(h0[r]) + float(p0[r]) * inj_s);",
            .replacement = "const bfloat bf0 = bfloat(float(h0[r]) + float(bfloat(float(p0[r]) * inj_s)));",
            .expect_killed_mask = 0b1111, // h_next, n4, down_part, inj_part
            .expect_unchanged_mask = 0b0000,
        },
        .{
            .name = "l1_hint8_drop_norm_bf16_round",
            .needle = "const bfloat bf0 = bfloat(float(bfloat(float(x0[0]) * inv_rms)) * float(nw0[0]));",
            .replacement = "const bfloat bf0 = bfloat(float(x0[0]) * inv_rms * float(nw0[0]));",
            .expect_killed_mask = 0b0100, // down_part
            .expect_unchanged_mask = 0b1011, // h_next, n4, inj_part
        },
        .{
            .name = "l1_hint8_fwht_bfly_swap",
            .needle = "a = p + q;\n        b = p - q;",
            .replacement = "a = p - q;\n        b = p + q;",
            .expect_killed_mask = 0b0100, // down_part
            .expect_unchanged_mask = 0b1011, // h_next, n4, inj_part
        },
        .{
            .name = "l1_hint8_drop_inj_fma",
            .needle = "ia = metal::fma(float4(float(out0[0])), float4(as_type<metal::vec<bfloat, 4>>(ic.iw0.xy)), ia);",
            .replacement = "ia = metal::fma(float4(0.0f), float4(as_type<metal::vec<bfloat, 4>>(ic.iw0.xy)), ia);",
            .expect_killed_mask = 0b1000, // inj_part
            .expect_unchanged_mask = 0b0111, // h_next, n4, down_part
        },
    };
    const l1_q8_mutants = [_]HcShaderMutant{
        .{
            .name = "l1_q8g64_drop_write_bf16_round",
            .needle = "const bfloat y0 = bfloat(float(xp[t + 0u * 256u]) + float(bfloat(float(bq[t + 0u * 256u]) * g_s)));",
            .replacement = "const bfloat y0 = bfloat(float(xp[t + 0u * 256u]) + float(bq[t + 0u * 256u]) * g_s);",
            .expect_killed_mask = 0b0111, // h_next, xn, parts
            .expect_unchanged_mask = 0b0000,
        },
        .{
            .name = "l1_q8g64_drop_affine_bias",
            .needle = "accum += x1.w * float(c1.w);\n        return scale * accum + sum * bias;",
            .replacement = "accum += x1.w * float(c1.w);\n        return scale * accum;",
            .expect_killed_mask = 0b0100, // parts
            .expect_unchanged_mask = 0b0011, // h_next, xn
        },
    };

    // Exercise BOTH weight-hoist and row-par / RPS schedules for L1 across both served packs!
    const l1_suites = [_]L1Suite{
        .{ .quant = .hint8, .m = 4, .mutants = &l1_hint8_mutants }, // weight-hoist (k_row_par=0)
        .{ .quant = .hint8, .m = 5, .mutants = &l1_hint8_mutants }, // row-par (k_row_par=1)
        .{ .quant = .q8g64, .m = 2, .mutants = &l1_q8_mutants }, // k_rps=1 weight-hoist
        .{ .quant = .q8g64, .m = 4, .mutants = &l1_q8_mutants }, // k_rps=4 multi-row
    };

    var total_l1_kills: usize = 0;
    for (l1_suites) |suite| {
        const m = suite.m;
        const m_us: usize = @intCast(m);
        const mi: i32 = @intCast(m);

        // Main M=1 L1 reference across rows 0..m-1.
        resetGuardedBf16Val(ref_hn, 0x5A5A);
        resetGuardedBf16Val(ref_n4, 0x5A5A);
        resetGuardedF32Val(ref_dp, 0x5A5A5A5A);
        resetGuardedF32Val(ref_ip, 0x5A5A5A5A);
        resetGuardedF32Val(ref_pt, 0x5A5A5A5A);
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginCompute();
            for (0..m_us) |r| {
                const h_r = try viewRowSliceBf16(h_in_full, r, K, &.{ 1, HC, H });
                const po_r = try viewRowSliceBf16(prev_out_full, r, H, &.{ 1, H });
                const pi_r = try viewRowSliceBf16(prev_inj_full, r, HC, &.{ 1, HC });
                const hn_r = try viewRowSliceBf16(ref_hn, r, K, &.{ 1, HC, H });
                const n4_r = try viewRowSliceBf16(ref_n4, r, K, &.{ 1, HC, H });
                const dp_r = if (suite.quant == .q8g64)
                    try viewRowSliceF32(ref_pt, r, HC * (R + HC), &.{ 1, HC, R + HC })
                else
                    try viewRowSliceF32(ref_dp, r, HC * R, &.{ 1, HC, R });
                const ip_r = try viewRowSliceF32(ref_ip, r, HC * HC, &.{ 1, HC, HC });
                _ = try hc.encodeHcL1Unified(ctx.dev, &ctx.pipelines, &enc, .{
                    .quant = suite.quant,
                    .h_in = h_r,
                    .norm_w = norm_w,
                    .down_w = switch (suite.quant) {
                        .hint8 => h8_down_q,
                        .q8g64 => q8_down_w,
                        .hint4v2, .hint5v2, .hint6v2 => unreachable,
                    },
                    .down_s = if (suite.quant == .q8g64) q8_down_s else h8_down_s,
                    .down_b = if (suite.quant == .q8g64) q8_down_b else null,
                    .inj_w = if (suite.quant == .q8g64) q8_inj_w else h8_inj_w,
                    .inj_s = if (suite.quant == .q8g64) q8_inj_s else null,
                    .inj_b = if (suite.quant == .q8g64) q8_inj_b else null,
                    .prev_out = po_r,
                    .prev_inj = pi_r,
                    .h_next = hn_r,
                    .n4_out = n4_r,
                    .down_part = dp_r,
                    .inj_part = if (suite.quant == .q8g64) null else ip_r,
                });
            }
            enc.end();
            _ = try cb.commitAndWait();
            var st: n4.Stream = .{};
            st.updateSlice(u16, ref_hn.hostSlice(u16).?[0 .. m_us * K]);
            st.updateSlice(u16, ref_n4.hostSlice(u16).?[0 .. m_us * K]);
            if (suite.quant == .q8g64) {
                st.updateSlice(u32, ref_pt.hostSlice(u32).?[0 .. m_us * HC * (R + HC)]);
            } else {
                st.updateSlice(u32, ref_dp.hostSlice(u32).?[0 .. m_us * HC * R]);
                st.updateSlice(u32, ref_ip.hostSlice(u32).?[0 .. m_us * HC * HC]);
            }
            try n4.expectHexKeyFmt("hc_t4_l1_{s}_m{d}", .{ @tagName(suite.quant), m }, st.finalHex());
        }

        const bundle = l1BundleFor(suite.quant, true, true);
        const fc = try hc.hc_unified.buildL1FnConstants(suite.quant, m);
        const l1_spec: hc.HcL1UnifiedSpec = .{
            .quant = suite.quant,
            .h_in = try viewSlice(h_in_full, &.{ mi, HC, H }, .bfloat16),
            .norm_w = norm_w,
            .down_w = switch (suite.quant) {
                .hint8 => h8_down_q,
                .q8g64 => q8_down_w,
                .hint4v2, .hint5v2, .hint6v2 => unreachable,
            },
            .down_s = if (suite.quant == .q8g64) q8_down_s else h8_down_s,
            .down_b = if (suite.quant == .q8g64) q8_down_b else null,
            .inj_w = if (suite.quant == .q8g64) q8_inj_w else h8_inj_w,
            .inj_s = if (suite.quant == .q8g64) q8_inj_s else null,
            .inj_b = if (suite.quant == .q8g64) q8_inj_b else null,
            .prev_out = try viewSlice(prev_out_full, &.{ mi, H }, .bfloat16),
            .prev_inj = try viewSlice(prev_inj_full, &.{ mi, HC }, .bfloat16),
            .h_next = try viewSlice(mut_hn, &.{ mi, HC, H }, .bfloat16),
            .n4_out = try viewSlice(mut_n4, &.{ mi, HC, H }, .bfloat16),
            .down_part = if (suite.quant == .q8g64) try viewSlice(mut_pt, &.{ mi, HC, R + HC }, .float32) else try viewSlice(mut_dp, &.{ mi, HC, R }, .float32),
            .inj_part = if (suite.quant == .q8g64) null else try viewSlice(mut_ip, &.{ mi, HC, HC }, .float32),
        };

        // Mandatory dual-sentinel unmutated positive control via harness.compileRuntimeMslFc.
        const ctrl_pso = try harness.compileRuntimeMslFc(&ctx, bundle.msl_source.?, bundle.fn_name_z, bundle.math_mode, &fc);
        for ([_]struct { bf: u16, f: u32 }{
            .{ .bf = SENTINEL_BF16, .f = SENTINEL_F32 },
            .{ .bf = SENTINEL_BF16_ALT, .f = SENTINEL_F32_ALT },
        }) |sent| {
            resetGuardedBf16Val(mut_hn, sent.bf);
            resetGuardedBf16Val(mut_n4, sent.bf);
            resetGuardedF32Val(mut_dp, sent.f);
            resetGuardedF32Val(mut_ip, sent.f);
            resetGuardedF32Val(mut_pt, sent.f);
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginCompute();
            _ = try hc.hc_unified.encodeHcL1UnifiedWithPso(&enc, ctrl_pso, l1_spec);
            enc.end();
            _ = try cb.commitAndWait();

            const c = CheckCtx{ .phase = "L1-mut-ctrl", .quant = suite.quant, .m = m, .with_write = true, .with_inj = true, .output = "ctrl" };
            try expectBitsEqU16(c, mut_hn.hostSlice(u16).?[0 .. m_us * K], ref_hn.hostSlice(u16).?[0 .. m_us * K]);
            try expectBitsEqU16(c, mut_n4.hostSlice(u16).?[0 .. m_us * K], ref_n4.hostSlice(u16).?[0 .. m_us * K]);
            try checkTailAndUnwrittenBf16(c, mut_hn, m_us * K, sent.bf);
            try checkTailAndUnwrittenBf16(c, mut_n4, m_us * K, sent.bf);
            if (suite.quant == .q8g64) {
                try expectBitsEqU32(c, mut_pt.hostSlice(u32).?[0 .. m_us * HC * (R + HC)], ref_pt.hostSlice(u32).?[0 .. m_us * HC * (R + HC)]);
                try checkTailAndUnwrittenF32(c, mut_pt, m_us * HC * (R + HC), sent.f);
            } else {
                try expectBitsEqU32(c, mut_dp.hostSlice(u32).?[0 .. m_us * HC * R], ref_dp.hostSlice(u32).?[0 .. m_us * HC * R]);
                try expectBitsEqU32(c, mut_ip.hostSlice(u32).?[0 .. m_us * HC * HC], ref_ip.hostSlice(u32).?[0 .. m_us * HC * HC]);
                try checkTailAndUnwrittenF32(c, mut_dp, m_us * HC * R, sent.f);
                try checkTailAndUnwrittenF32(c, mut_ip, m_us * HC * HC, sent.f);
            }
        }

        // Compiled core-math GPU mutants for this L1 schedule.
        for (suite.mutants) |mut| {
            const patched = try applyUniqueMslPatch(allocator, bundle.msl_source.?, mut.name, mut.needle, mut.replacement);
            defer allocator.free(patched);
            const mut_pso = try harness.compileRuntimeMslFc(&ctx, patched, bundle.fn_name_z, bundle.math_mode, &fc);

            resetGuardedBf16Val(mut_hn, SENTINEL_BF16);
            resetGuardedBf16Val(mut_n4, SENTINEL_BF16);
            resetGuardedF32Val(mut_dp, SENTINEL_F32);
            resetGuardedF32Val(mut_ip, SENTINEL_F32);
            resetGuardedF32Val(mut_pt, SENTINEL_F32);
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginCompute();
            _ = try hc.hc_unified.encodeHcL1UnifiedWithPso(&enc, mut_pso, l1_spec);
            enc.end();
            _ = try cb.commitAndWait();

            const c = CheckCtx{ .phase = mut.name, .quant = suite.quant, .m = m, .with_write = true, .with_inj = true, .output = "guard" };
            try checkTailAndUnwrittenBf16(c, mut_hn, m_us * K, SENTINEL_BF16);
            try checkTailAndUnwrittenBf16(c, mut_n4, m_us * K, SENTINEL_BF16);
            if (suite.quant == .q8g64) {
                try checkTailAndUnwrittenF32(c, mut_pt, m_us * HC * (R + HC), SENTINEL_F32);
            } else {
                try checkTailAndUnwrittenF32(c, mut_dp, m_us * HC * R, SENTINEL_F32);
                try checkTailAndUnwrittenF32(c, mut_ip, m_us * HC * HC, SENTINEL_F32);
            }

            const k_hn = countStrictKillsU16(ref_hn.hostSlice(u16).?[0 .. m_us * K], mut_hn.hostSlice(u16).?[0 .. m_us * K], SENTINEL_BF16);
            const k_n4 = countStrictKillsU16(ref_n4.hostSlice(u16).?[0 .. m_us * K], mut_n4.hostSlice(u16).?[0 .. m_us * K], SENTINEL_BF16);
            const k_dp = if (suite.quant == .q8g64)
                countStrictKillsU32(ref_pt.hostSlice(u32).?[0 .. m_us * HC * (R + HC)], mut_pt.hostSlice(u32).?[0 .. m_us * HC * (R + HC)], SENTINEL_F32)
            else
                countStrictKillsU32(ref_dp.hostSlice(u32).?[0 .. m_us * HC * R], mut_dp.hostSlice(u32).?[0 .. m_us * HC * R], SENTINEL_F32);
            const k_ip = if (suite.quant == .q8g64) 0 else countStrictKillsU32(ref_ip.hostSlice(u32).?[0 .. m_us * HC * HC], mut_ip.hostSlice(u32).?[0 .. m_us * HC * HC], SENTINEL_F32);

            const kills = [4]usize{ k_hn, k_n4, k_dp, k_ip };
            for (0..4) |bi| {
                const bit = @as(u4, 1) << @intCast(bi);
                if ((mut.expect_killed_mask & bit) != 0 and kills[bi] == 0) {
                    std.debug.print("FAIL [HC-MUTANT {s}] pack={s} M={d}: output slot {d} had 0 strict kills\n", .{ mut.name, @tagName(suite.quant), m, bi });
                    return error.MutantSurvived;
                }
                if ((mut.expect_unchanged_mask & bit) != 0 and kills[bi] != 0) {
                    std.debug.print("FAIL [HC-MUTANT {s}] pack={s} M={d}: expected-unchanged output slot {d} had {d} diffs\n", .{ mut.name, @tagName(suite.quant), m, bi, kills[bi] });
                    return error.UnexpectedMutantSideEffect;
                }
            }
            total_l1_kills += 1;
        }
    }

    // ── L2 Shader Mutants across both served packs & both schedule regimes ──
    const L2Suite = struct { quant: hc.HcQuant, m: u32, mutants: []const HcShaderMutant, check_n4: bool = true };
    const l2_hint8_mutants = [_]HcShaderMutant{
        .{
            .name = "l2_hint8_silu_sign_flip",
            .needle = "const float sw0 = a0 / (1.0f + metal::fast::exp(-a0));",
            .replacement = "const float sw0 = a0 / (1.0f + metal::fast::exp(a0));",
            .expect_killed_mask = 0b0001, // mixed
            .expect_unchanged_mask = 0b0010, // inj
        },
        .{
            .name = "l2_hint8_wrong_mixed_scale",
            .needle = "Store::storeMixed(b, (r_), j, bfloat(mv_ * 0.25f));",
            .replacement = "Store::storeMixed(b, (r_), j, bfloat(mv_ * 0.5f));",
            .expect_killed_mask = 0b0001, // mixed
            .expect_unchanged_mask = 0b0010, // inj
        },
        .{
            .name = "l2_hint8_inj_sigmoid_sign_flip",
            .needle = "Store::storeInj(b, m_row, o, bfloat(2.0f / (1.0f + metal::fast::exp(-raw_bf))));",
            .replacement = "Store::storeInj(b, m_row, o, bfloat(2.0f / (1.0f + metal::fast::exp(raw_bf))));",
            .expect_killed_mask = 0b0010, // inj
            .expect_unchanged_mask = 0b0001, // mixed
        },
    };
    const l2_q8_mutants = [_]HcShaderMutant{
        .{
            .name = "l2_q8g64_drop_inv_hc",
            .needle = "            {\n                const float v = Decoder::sumPart(b, r, tid) * inv_hc;",
            .replacement = "            {\n                const float v = Decoder::sumPart(b, r, tid);",
            .expect_killed_mask = 0b0001, // mixed
            .expect_unchanged_mask = 0b0010, // inj
        },
        .{
            .name = "l2_q8g64_drop_up_bias",
            .needle = "Decoder::dot4StreamsToQ(b, h0 + sgid, c, gq, x0, x1, sum, q + (sgid << 2u) * 33u);",
            .replacement = "Decoder::dot4StreamsToQ(b, h0 + sgid, c, gq, x0, x1, 0.0f, q + (sgid << 2u) * 33u);",
            .expect_killed_mask = 0b0001, // mixed
            .expect_unchanged_mask = 0b0010, // inj
        },
        .{
            .name = "l2_q8g64_wrong_inj_scale",
            .needle = "                if (inj_thread) {\n                    const float v = Decoder::sumPart(b, r, R + tid) * inv_hc;\n                    injv = bfloat(2.0f / (1.0f + metal::exp(-v)));",
            .replacement = "                if (inj_thread) {\n                    const float v = Decoder::sumPart(b, r, R + tid) * inv_hc;\n                    injv = bfloat(1.0f / (1.0f + metal::exp(-v)));",
            .expect_killed_mask = 0b0010, // inj
            .expect_unchanged_mask = 0b0001, // mixed
        },
        .{
            .name = "l2_q8g64_wrong_mixed_scale",
            .needle = "if ((tid & 3u) == 0u) Store::storeMixed(b, r, h0 + (tid >> 2u), bfloat(v * 0.25f));",
            .replacement = "if ((tid & 3u) == 0u) Store::storeMixed(b, r, h0 + (tid >> 2u), bfloat(v * 0.5f));",
            .expect_killed_mask = 0b0001, // mixed
            .expect_unchanged_mask = 0b0010, // inj
        },
    };

    const l2_q8_pre243_mutants = [_]HcShaderMutant{
        .{
            .name = "l2_q8g64_pre243_drop_inv_hc",
            .needle = "        if (tid < R) {\n            const float v = Decoder::sumPart(b, r, tid) * inv_hc;",
            .replacement = "        if (tid < R) {\n            const float v = Decoder::sumPart(b, r, tid);",
            .expect_killed_mask = 0b0001, // mixed
            .expect_unchanged_mask = 0b0010, // inj
        },
        .{
            .name = "l2_q8g64_pre243_drop_up_bias",
            .needle = "q[j * NCP + c] = Decoder::upDot8Packed(b, nj, gq, c, x0, x1, sum);",
            .replacement = "q[j * NCP + c] = Decoder::upDot8Packed(b, nj, gq, c, x0, x1, 0.0f);",
            .expect_killed_mask = 0b0001, // mixed
            .expect_unchanged_mask = 0b0010, // inj
        },
        .{
            .name = "l2_q8g64_pre243_wrong_inj_scale",
            .needle = "            if (inj_thread) {\n                const float v = Decoder::sumPart(b, r, R + tid) * inv_hc;\n                injv = bfloat(2.0f / (1.0f + metal::exp(-v)));",
            .replacement = "            if (inj_thread) {\n                const float v = Decoder::sumPart(b, r, R + tid) * inv_hc;\n                injv = bfloat(1.0f / (1.0f + metal::exp(-v)));",
            .expect_killed_mask = 0b0010, // inj
            .expect_unchanged_mask = 0b0001, // mixed
        },
        .{
            .name = "l2_q8g64_pre243_wrong_mixed_scale",
            .needle = "if (s == 0u) Store::storeMixed(b, r, h, bfloat(v * 0.25f));",
            .replacement = "if (s == 0u) Store::storeMixed(b, r, h, bfloat(v * 0.5f));",
            .expect_killed_mask = 0b0001, // mixed
            .expect_unchanged_mask = 0b0010, // inj
        },
    };

    const l2_suites = [_]L2Suite{
        .{ .quant = .hint8, .m = 4, .mutants = &l2_hint8_mutants }, // pre-barrier n4 prefetch (k_rows<=4)
        .{ .quant = .hint8, .m = 8, .mutants = &l2_hint8_mutants }, // on-demand n4 (k_rows>4)
        .{ .quant = .q8g64, .m = 1, .mutants = &l2_q8_mutants }, // M=1 #243 pipeline
        .{ .quant = .q8g64, .m = 3, .mutants = &l2_q8_pre243_mutants, .check_n4 = false }, // M=3 pre-#243 NO=64
        .{ .quant = .q8g64, .m = 4, .mutants = &l2_q8_mutants }, // M=4 #243 pipeline
        .{ .quant = .q8g64, .m = 6, .mutants = &l2_q8_pre243_mutants, .check_n4 = false }, // M=6 pre-#243 NO=128
        .{ .quant = .q8g64, .m = 8, .mutants = &l2_q8_mutants, .check_n4 = false }, // M=8 #243 pipeline
    };

    var total_l2_kills: usize = 0;
    for (l2_suites) |suite| {
        const m = suite.m;
        const m_us: usize = @intCast(m);
        const mi: i32 = @intCast(m);

        // Produce clean L1 inputs & main M=1 L2 reference across rows 0..m-1.
        resetGuardedBf16Val(ref_mx, 0x5A5A);
        resetGuardedBf16Val(ref_ij, 0x5A5A);
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginCompute();
            for (0..m_us) |r| {
                const h_r = try viewRowSliceBf16(h_in_full, r, K, &.{ 1, HC, H });
                const n4_r = try viewRowSliceBf16(ref_n4, r, K, &.{ 1, HC, H });
                const dp_r = if (suite.quant == .q8g64)
                    try viewRowSliceF32(ref_pt, r, HC * (R + HC), &.{ 1, HC, R + HC })
                else
                    try viewRowSliceF32(ref_dp, r, HC * R, &.{ 1, HC, R });
                const ip_r = try viewRowSliceF32(ref_ip, r, HC * HC, &.{ 1, HC, HC });
                _ = try hc.encodeHcL1Unified(ctx.dev, &ctx.pipelines, &enc, .{
                    .quant = suite.quant,
                    .h_in = h_r,
                    .norm_w = norm_w,
                    .down_w = switch (suite.quant) {
                        .hint8 => h8_down_q,
                        .q8g64 => q8_down_w,
                        .hint4v2, .hint5v2, .hint6v2 => unreachable,
                    },
                    .down_s = if (suite.quant == .q8g64) q8_down_s else h8_down_s,
                    .down_b = if (suite.quant == .q8g64) q8_down_b else null,
                    .inj_w = if (suite.quant == .q8g64) q8_inj_w else h8_inj_w,
                    .inj_s = if (suite.quant == .q8g64) q8_inj_s else null,
                    .inj_b = if (suite.quant == .q8g64) q8_inj_b else null,
                    .n4_out = n4_r,
                    .down_part = dp_r,
                    .inj_part = if (suite.quant == .q8g64) null else ip_r,
                });
            }
            enc.memoryBarrierBuffers();
            for (0..m_us) |r| {
                const n4_r = try viewRowSliceBf16(ref_n4, r, K, &.{ 1, HC, H });
                const mx_r = try viewRowSliceBf16(ref_mx, r, H, &.{ 1, H });
                const ij_r = try viewRowSliceBf16(ref_ij, r, HC, &.{ 1, HC });
                const dp_r = if (suite.quant == .q8g64)
                    try viewRowSliceF32(ref_pt, r, HC * (R + HC), &.{ 1, HC, R + HC })
                else
                    try viewRowSliceF32(ref_dp, r, HC * R, &.{ 1, HC, R });
                const ip_r = try viewRowSliceF32(ref_ip, r, HC * HC, &.{ 1, HC, HC });
                _ = try hc.encodeHcL2Unified(ctx.dev, &ctx.pipelines, &enc, .{
                    .quant = suite.quant,
                    .down_part = dp_r,
                    .up_w = switch (suite.quant) {
                        .hint8 => h8_up_q,
                        .q8g64 => q8_up_w,
                        .hint4v2, .hint5v2, .hint6v2 => unreachable,
                    },
                    .up_s = if (suite.quant == .q8g64) q8_up_s else h8_up_s,
                    .up_b = if (suite.quant == .q8g64) q8_up_b else null,
                    .n4 = n4_r,
                    .inj_part = if (suite.quant == .q8g64) null else ip_r,
                    .mixed = mx_r,
                    .inj = ij_r,
                });
            }
            enc.end();
            _ = try cb.commitAndWait();
            if (suite.check_n4) {
                var st: n4.Stream = .{};
                st.updateSlice(u16, ref_mx.hostSlice(u16).?[0 .. m_us * H]);
                st.updateSlice(u16, ref_ij.hostSlice(u16).?[0 .. m_us * HC]);
                try n4.expectHexKeyFmt("hc_t4_l2_{s}_m{d}", .{ @tagName(suite.quant), m }, st.finalHex());
            }
        }

        const bundle = l2BundleFor(suite.quant, true, m);
        const fc = try hc.hc_unified.buildL2FnConstants(suite.quant, m);
        const l2_spec: hc.HcL2UnifiedSpec = .{
            .quant = suite.quant,
            .down_part = if (suite.quant == .q8g64) try viewSlice(ref_pt, &.{ mi, HC, R + HC }, .float32) else try viewSlice(ref_dp, &.{ mi, HC, R }, .float32),
            .up_w = switch (suite.quant) {
                .hint8 => h8_up_q,
                .q8g64 => q8_up_w,
                .hint4v2, .hint5v2, .hint6v2 => unreachable,
            },
            .up_s = if (suite.quant == .q8g64) q8_up_s else h8_up_s,
            .up_b = if (suite.quant == .q8g64) q8_up_b else null,
            .n4 = try viewSlice(ref_n4, &.{ mi, HC, H }, .bfloat16),
            .inj_part = if (suite.quant == .q8g64) null else try viewSlice(ref_ip, &.{ mi, HC, HC }, .float32),
            .mixed = try viewSlice(mut_mx, &.{ mi, H }, .bfloat16),
            .inj = try viewSlice(mut_ij, &.{ mi, HC }, .bfloat16),
        };

        // Mandatory dual-sentinel unmutated positive control via harness.compileRuntimeMslFc.
        const ctrl_pso = try harness.compileRuntimeMslFc(&ctx, bundle.msl_source.?, bundle.fn_name_z, bundle.math_mode, &fc);
        for ([_]u16{ SENTINEL_BF16, SENTINEL_BF16_ALT }) |sent_bf| {
            resetGuardedBf16Val(mut_mx, sent_bf);
            resetGuardedBf16Val(mut_ij, sent_bf);
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginCompute();
            _ = try hc.hc_unified.encodeHcL2UnifiedWithPso(&enc, ctrl_pso, l2_spec);
            enc.end();
            _ = try cb.commitAndWait();

            const c = CheckCtx{ .phase = "L2-mut-ctrl", .quant = suite.quant, .m = m, .with_write = false, .with_inj = true, .output = "ctrl" };
            try expectBitsEqU16(c, mut_mx.hostSlice(u16).?[0 .. m_us * H], ref_mx.hostSlice(u16).?[0 .. m_us * H]);
            try expectBitsEqU16(c, mut_ij.hostSlice(u16).?[0 .. m_us * HC], ref_ij.hostSlice(u16).?[0 .. m_us * HC]);
            try checkTailAndUnwrittenBf16(c, mut_mx, m_us * H, sent_bf);
            try checkTailAndUnwrittenBf16(c, mut_ij, m_us * HC, sent_bf);
        }

        for (suite.mutants) |mut| {
            const patched = try applyUniqueMslPatch(allocator, bundle.msl_source.?, mut.name, mut.needle, mut.replacement);
            defer allocator.free(patched);
            const mut_pso = try harness.compileRuntimeMslFc(&ctx, patched, bundle.fn_name_z, bundle.math_mode, &fc);

            resetGuardedBf16Val(mut_mx, SENTINEL_BF16);
            resetGuardedBf16Val(mut_ij, SENTINEL_BF16);
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginCompute();
            _ = try hc.hc_unified.encodeHcL2UnifiedWithPso(&enc, mut_pso, l2_spec);
            enc.end();
            _ = try cb.commitAndWait();

            const c = CheckCtx{ .phase = mut.name, .quant = suite.quant, .m = m, .with_write = false, .with_inj = true, .output = "guard" };
            try checkTailAndUnwrittenBf16(c, mut_mx, m_us * H, SENTINEL_BF16);
            try checkTailAndUnwrittenBf16(c, mut_ij, m_us * HC, SENTINEL_BF16);

            const k_mx = countStrictKillsU16(ref_mx.hostSlice(u16).?[0 .. m_us * H], mut_mx.hostSlice(u16).?[0 .. m_us * H], SENTINEL_BF16);
            const k_ij = countStrictKillsU16(ref_ij.hostSlice(u16).?[0 .. m_us * HC], mut_ij.hostSlice(u16).?[0 .. m_us * HC], SENTINEL_BF16);
            const kills = [2]usize{ k_mx, k_ij };
            for (0..2) |bi| {
                const bit = @as(u4, 1) << @intCast(bi);
                if ((mut.expect_killed_mask & bit) != 0 and kills[bi] == 0) {
                    std.debug.print("FAIL [HC-MUTANT {s}] pack={s} M={d}: L2 output slot {d} had 0 strict kills\n", .{ mut.name, @tagName(suite.quant), m, bi });
                    return error.MutantSurvived;
                }
                if ((mut.expect_unchanged_mask & bit) != 0 and kills[bi] != 0) {
                    std.debug.print("FAIL [HC-MUTANT {s}] pack={s} M={d}: L2 expected-unchanged slot {d} had {d} diffs\n", .{ mut.name, @tagName(suite.quant), m, bi, kills[bi] });
                    return error.UnexpectedMutantSideEffect;
                }
            }
            total_l2_kills += 1;
        }
    }

    std.debug.print(
        "[HC-UNIFIED-MUTANTS] PASS {d} L1 + {d} L2 = {d} compiled GPU shader mutants killed across HINT8 and oQ4e (dual-sentinel positive control 0-ULP)\n",
        .{ total_l1_kills, total_l2_kills, total_l1_kills + total_l2_kills },
    );
}

test "gpu-hc-unified-parity: native 9..16-row HcL2Unified16Core (NSG=4, 256 TGs) 0-ULP parity vs M=1 (cancelling sums & -0.0 row), prewarm rt_jit==0, occupancy >= M=8, and live mutant kills" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const MAX_M16: usize = 16;

    // Prewarm full M = 1..16 L1 + L2 sets via single owner `prewarmHcUnifiedAll`.
    _ = try hc.hc_unified.prewarmHcUnifiedAll(ctx.dev, &ctx.pipelines, .hint8);
    _ = try hc.hc_unified.prewarmHcUnifiedAll(ctx.dev, &ctx.pipelines, .q8g64);
    const cached_after_prewarm = ctx.pipelines.map.count();

    // Inputs across all 16 rows, planting cancelling-sum rows (rows 0, 8, 15) and all -0.0 rows (rows 1, 9, 14).
    const h8_dp = try arena.allocTensor(&.{ MAX_M16, HC, R }, .float32);
    const h8_ip = try arena.allocTensor(&.{ MAX_M16, HC, HC }, .float32);
    const h8_n4 = try arena.allocTensor(&.{ MAX_M16, HC, H }, .bfloat16);
    const h8_up_q = try arena.allocTensor(&.{ H, HC, R }, .int8);
    const h8_up_s = try arena.allocTensor(&.{ H, HC }, .float32);
    fillF32(h8_dp.hostSlice(f32).?, 0xE1001, 0.75);
    fillF32(h8_ip.hostSlice(f32).?, 0xE1002, 0.5);
    fillBf16(h8_n4.hostSlice(u16).?, 0xE1003, 1.25);
    fillI8(h8_up_q.hostSlice(i8).?, 0xE1004);
    fillF32(h8_up_s.hostSlice(f32).?, 0xE1005, 0.0025);

    const neg_zero_f32: f32 = @bitCast(@as(u32, 0x8000_0000));
    const neg_zero_bf16: u16 = 0x8000;
    const dp_slice = h8_dp.hostSlice(f32).?;
    const ip_slice = h8_ip.hostSlice(f32).?;
    const n4_slice = h8_n4.hostSlice(u16).?;

    // Plant cancelling sums (+2048.0, -2048.0, +0.0625, -0.03125 across the 4 streams) on rows 0, 8, 15.
    for ([_]usize{ 0, 8, 15 }) |row| {
        const cancel_vals = [4]f32{ 2048.0, -2048.0, 0.0625, -0.03125 };
        for (0..HC) |s_i| {
            const base = (row * HC + s_i) * R;
            for (0..R) |c| {
                const sign: f32 = if ((c & 1) == 0) 1.0 else -1.0;
                dp_slice[base + c] = cancel_vals[s_i] * sign;
            }
            const ibase = (row * HC + s_i) * HC;
            for (0..HC) |o| ip_slice[ibase + o] = cancel_vals[s_i];
        }
    }
    // Plant all -0.0 rows on rows 1, 9, 14 (proves signed-zero preservation across both halves & NSG=4).
    for ([_]usize{ 1, 9, 14 }) |row| {
        @memset(dp_slice[row * HC * R .. (row + 1) * HC * R], neg_zero_f32);
        @memset(ip_slice[row * HC * HC .. (row + 1) * HC * HC], neg_zero_f32);
        @memset(n4_slice[row * K .. (row + 1) * K], neg_zero_bf16);
    }

    const q8_pt = try arena.allocTensor(&.{ MAX_M16, HC, R + HC }, .float32);
    const q8_up_w = try arena.allocTensor(&.{ K, R / 4 }, .uint32);
    const q8_up_s = try arena.allocTensor(&.{ K, R / 64 }, .bfloat16);
    const q8_up_b = try arena.allocTensor(&.{ K, R / 64 }, .bfloat16);
    fillF32(q8_pt.hostSlice(f32).?, 0xE2001, 0.75);
    fillU32(q8_up_w.hostSlice(u32).?, 0xE2002);
    fillBf16(q8_up_s.hostSlice(u16).?, 0xE2003, 0.002);
    fillBf16BiasCentered(q8_up_b.hostSlice(u16).?, q8_up_s.hostSlice(u16).?, 0xE2004, 0.0005);
    const pt_slice = q8_pt.hostSlice(f32).?;
    for ([_]usize{ 1, 9, 14 }) |row| {
        @memset(pt_slice[row * HC * (R + HC) .. (row + 1) * HC * (R + HC)], neg_zero_f32);
    }

    const ref_mx = try allocGuardedBf16(&arena, &.{ MAX_M16, H });
    const ref_ij = try allocGuardedBf16(&arena, &.{ MAX_M16, HC });
    const got_mx = try allocGuardedBf16(&arena, &.{ MAX_M16, H });
    const got_ij = try allocGuardedBf16(&arena, &.{ MAX_M16, HC });

    // Record baseline M=8 occupancy for HINT8 so we can assert occupancy(9..16) >= occupancy(8).
    const h8_m8_pso = try hc.hc_unified.prewarmHcL2UnifiedFc(ctx.dev, &ctx.pipelines, .hint8, true, 8);
    const h8_m8_occ = h8_m8_pso.max_tg_threads;

    // 1. Row-by-row M=1 served reference vs single-launch native M=9, 12, 13, 16 across HINT8 and oQ4e Q8-G64.
    for ([_]hc.HcQuant{ .hint8, .q8g64 }) |quant| {
        for ([_]bool{ false, true }) |with_inj| {
            // Compute M=1 reference for all 16 rows once.
            resetGuardedBf16(ref_mx);
            resetGuardedBf16(ref_ij);
            {
                var cb = try ctx.beginCommandBuffer(false);
                defer cb.release();
                var enc = try cb.beginCompute();
                for (0..MAX_M16) |r| {
                    const dp_r = if (quant == .q8g64)
                        try viewRowSliceF32(q8_pt, r, HC * (R + HC), &.{ 1, HC, R + HC })
                    else
                        try viewRowSliceF32(h8_dp, r, HC * R, &.{ 1, HC, R });
                    const ip_r = try viewRowSliceF32(h8_ip, r, HC * HC, &.{ 1, HC, HC });
                    const n4_r = try viewRowSliceBf16(h8_n4, r, K, &.{ 1, HC, H });
                    const mx_r = try viewRowSliceBf16(ref_mx, r, H, &.{ 1, H });
                    const ij_r = try viewRowSliceBf16(ref_ij, r, HC, &.{ 1, HC });
                    _ = try hc.encodeHcL2Unified(ctx.dev, &ctx.pipelines, &enc, .{
                        .quant = quant,
                        .down_part = dp_r,
                        .up_w = if (quant == .q8g64) q8_up_w else h8_up_q,
                        .up_s = if (quant == .q8g64) q8_up_s else h8_up_s,
                        .up_b = if (quant == .q8g64) q8_up_b else null,
                        .n4 = n4_r,
                        .inj_part = if (quant == .hint8 and with_inj) ip_r else null,
                        .mixed = mx_r,
                        .inj = if (with_inj) ij_r else null,
                    });
                }
                enc.end();
                _ = try cb.commitAndWait();
            }

            for ([_]u32{ 9, 12, 13, 16 }) |m| {
                const mi: i32 = @intCast(m);
                const m_us: usize = @intCast(m);
                resetGuardedBf16(got_mx);
                resetGuardedBf16(got_ij);

                var cb = try ctx.beginCommandBuffer(false);
                defer cb.release();
                var enc = try cb.beginCompute();
                const res = try hc.encodeHcL2Unified(ctx.dev, &ctx.pipelines, &enc, .{
                    .quant = quant,
                    .down_part = if (quant == .q8g64) try viewSlice(q8_pt, &.{ mi, HC, R + HC }, .float32) else try viewSlice(h8_dp, &.{ mi, HC, R }, .float32),
                    .up_w = if (quant == .q8g64) q8_up_w else h8_up_q,
                    .up_s = if (quant == .q8g64) q8_up_s else h8_up_s,
                    .up_b = if (quant == .q8g64) q8_up_b else null,
                    .n4 = try viewSlice(h8_n4, &.{ mi, HC, H }, .bfloat16),
                    .inj_part = if (quant == .hint8 and with_inj) try viewSlice(h8_ip, &.{ mi, HC, HC }, .float32) else null,
                    .mixed = try viewSlice(got_mx, &.{ mi, H }, .bfloat16),
                    .inj = if (with_inj) try viewSlice(got_ij, &.{ mi, HC }, .bfloat16) else null,
                });
                enc.end();
                _ = try cb.commitAndWait();

                // Single-owner schedule + occupancy floor + zero late FC compilations.
                const pol = try hc.hc_unified.l2Policy(quant, m);
                try std.testing.expectEqual(pol.grid, res.grid);
                try std.testing.expectEqual(pol.tg, res.tg);
                if (quant == .hint8) {
                    try std.testing.expectEqual([3]u32{ 256, 1, 1 }, res.grid);
                    try std.testing.expectEqual([3]u32{ 128, 1, 1 }, res.tg);
                    try std.testing.expect(res.metrics.max_total_threads_per_threadgroup >= h8_m8_occ);
                }
                try std.testing.expectEqual(cached_after_prewarm, ctx.pipelines.map.count());

                const c = CheckCtx{ .phase = "L2-native16", .quant = quant, .m = m, .with_write = false, .with_inj = with_inj, .output = "mixed" };
                try expectBitsEqU16(c, got_mx.hostSlice(u16).?[0 .. m_us * H], ref_mx.hostSlice(u16).?[0 .. m_us * H]);
                try checkGuardBf16(c, got_mx);
                if (with_inj) {
                    const ci = CheckCtx{ .phase = "L2-native16", .quant = quant, .m = m, .with_write = false, .with_inj = true, .output = "inj" };
                    try expectBitsEqU16(ci, got_ij.hostSlice(u16).?[0 .. m_us * HC], ref_ij.hostSlice(u16).?[0 .. m_us * HC]);
                    try checkGuardBf16(ci, got_ij);
                }
            }
        }
    }

    // 2. Live compiled GPU shader mutants on HcL2Unified16Core at M = 9 and M = 16 (dual-sentinel control).
    const l2_16_mutants = [_]HcShaderMutant{
        .{
            .name = "l2_hint8_16_silu_sign_flip",
            .needle = "const float hsw0 = ha0 / (1.0f + metal::fast::exp(-ha0));",
            .replacement = "const float hsw0 = ha0 / (1.0f + metal::fast::exp(ha0));",
            .expect_killed_mask = 0b0001, // mixed
            .expect_unchanged_mask = 0b0010, // inj
        },
        .{
            .name = "l2_hint8_16_wrong_mixed_scale",
            .needle = "Store::storeMixed(b, (base_) + (r_), j, bfloat(mv_ * 0.25f));",
            .replacement = "Store::storeMixed(b, (base_) + (r_), j, bfloat(mv_ * 0.5f));",
            .expect_killed_mask = 0b0001, // mixed
            .expect_unchanged_mask = 0b0010, // inj
        },
        .{
            .name = "l2_hint8_16_inj_sigmoid_sign_flip",
            .needle = "Store::storeInj(b, m_row, o, bfloat(2.0f / (1.0f + metal::fast::exp(-raw_bf))));",
            .replacement = "Store::storeInj(b, m_row, o, bfloat(2.0f / (1.0f + metal::fast::exp(raw_bf))));",
            .expect_killed_mask = 0b0010, // inj
            .expect_unchanged_mask = 0b0001, // mixed
        },
    };
    // Re-generate M=1 HINT8 inj reference (ref_mx/ref_ij currently hold q8g64).
    resetGuardedBf16(ref_mx);
    resetGuardedBf16(ref_ij);
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        for (0..MAX_M16) |r| {
            _ = try hc.encodeHcL2Unified(ctx.dev, &ctx.pipelines, &enc, .{
                .quant = .hint8,
                .down_part = try viewRowSliceF32(h8_dp, r, HC * R, &.{ 1, HC, R }),
                .up_w = h8_up_q,
                .up_s = h8_up_s,
                .n4 = try viewRowSliceBf16(h8_n4, r, K, &.{ 1, HC, H }),
                .inj_part = try viewRowSliceF32(h8_ip, r, HC * HC, &.{ 1, HC, HC }),
                .mixed = try viewRowSliceBf16(ref_mx, r, H, &.{ 1, H }),
                .inj = try viewRowSliceBf16(ref_ij, r, HC, &.{ 1, HC }),
            });
        }
        enc.end();
        _ = try cb.commitAndWait();
    }
    for ([_]u32{ 9, 16 }) |m| {
        const mi: i32 = @intCast(m);
        const m_us: usize = @intCast(m);
        const bundle = l2BundleFor(.hint8, true, m);
        const fc = try hc.hc_unified.buildL2FnConstants(.hint8, m);
        const l2_spec: hc.HcL2UnifiedSpec = .{
            .quant = .hint8,
            .down_part = try viewSlice(h8_dp, &.{ mi, HC, R }, .float32),
            .up_w = h8_up_q,
            .up_s = h8_up_s,
            .n4 = try viewSlice(h8_n4, &.{ mi, HC, H }, .bfloat16),
            .inj_part = try viewSlice(h8_ip, &.{ mi, HC, HC }, .float32),
            .mixed = try viewSlice(got_mx, &.{ mi, H }, .bfloat16),
            .inj = try viewSlice(got_ij, &.{ mi, HC }, .bfloat16),
        };
        const ctrl_pso = try harness.compileRuntimeMslFc(&ctx, bundle.msl_source.?, bundle.fn_name_z, bundle.math_mode, &fc);
        for ([_]u16{ SENTINEL_BF16, SENTINEL_BF16_ALT }) |sent_bf| {
            resetGuardedBf16Val(got_mx, sent_bf);
            resetGuardedBf16Val(got_ij, sent_bf);
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginCompute();
            _ = try hc.hc_unified.encodeHcL2UnifiedWithPso(&enc, ctrl_pso, l2_spec);
            enc.end();
            _ = try cb.commitAndWait();
            const c = CheckCtx{ .phase = "L2-16-mut-ctrl", .quant = .hint8, .m = m, .with_write = false, .with_inj = true, .output = "ctrl" };
            try expectBitsEqU16(c, got_mx.hostSlice(u16).?[0 .. m_us * H], ref_mx.hostSlice(u16).?[0 .. m_us * H]);
            try expectBitsEqU16(c, got_ij.hostSlice(u16).?[0 .. m_us * HC], ref_ij.hostSlice(u16).?[0 .. m_us * HC]);
            try checkTailAndUnwrittenBf16(c, got_mx, m_us * H, sent_bf);
            try checkTailAndUnwrittenBf16(c, got_ij, m_us * HC, sent_bf);
        }
        for (l2_16_mutants) |mut| {
            const patched = try applyUniqueMslPatch(allocator, bundle.msl_source.?, mut.name, mut.needle, mut.replacement);
            defer allocator.free(patched);
            const mut_pso = try harness.compileRuntimeMslFc(&ctx, patched, bundle.fn_name_z, bundle.math_mode, &fc);
            resetGuardedBf16Val(got_mx, SENTINEL_BF16);
            resetGuardedBf16Val(got_ij, SENTINEL_BF16);
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginCompute();
            _ = try hc.hc_unified.encodeHcL2UnifiedWithPso(&enc, mut_pso, l2_spec);
            enc.end();
            _ = try cb.commitAndWait();
            const c = CheckCtx{ .phase = mut.name, .quant = .hint8, .m = m, .with_write = false, .with_inj = true, .output = "guard" };
            try checkTailAndUnwrittenBf16(c, got_mx, m_us * H, SENTINEL_BF16);
            try checkTailAndUnwrittenBf16(c, got_ij, m_us * HC, SENTINEL_BF16);
            const k_mx = countStrictKillsU16(ref_mx.hostSlice(u16).?[0 .. m_us * H], got_mx.hostSlice(u16).?[0 .. m_us * H], SENTINEL_BF16);
            const k_ij = countStrictKillsU16(ref_ij.hostSlice(u16).?[0 .. m_us * HC], got_ij.hostSlice(u16).?[0 .. m_us * HC], SENTINEL_BF16);
            const kills = [2]usize{ k_mx, k_ij };
            for (0..2) |bi| {
                const bit = @as(u4, 1) << @intCast(bi);
                if ((mut.expect_killed_mask & bit) != 0 and kills[bi] == 0) return error.MutantSurvived;
                if ((mut.expect_unchanged_mask & bit) != 0 and kills[bi] != 0) return error.UnexpectedMutantSideEffect;
            }
        }
    }
    std.debug.print(
        "[HC-L2-NATIVE16] PASS M=9,12,13,16 0-ULP vs M=1 (cancelling sums + -0.0 rows), prewarm rt_jit==0 (cache={d}), occ>={d}, 6/6 GPU mutants killed\n",
        .{ cached_after_prewarm, h8_m8_occ },
    );
}
