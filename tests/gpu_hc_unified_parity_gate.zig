// SPDX-License-Identifier: Apache-2.0
//! Live GPU 0-ULP Parity, Row-Invariance (`M = 2..8` == sequential `M = 1`), and Mutant Kill Gate
//! for Unified Hyper-Connections (`HcL1UnifiedCore` + `HcL2UnifiedCore`, `BM = 1..8`, `grid.z == 1`)
//! across HINT8, HINT4L-G16, and oQ4e (`AffineQ8G64`).
//!
//! Verifies:
//!   1. HINT8 (`M = 1..8`, `{no_write, write} x {no_inj, inj}`, `{Bf16Identity, Fwht256Rot}`):
//!      0-ULP bit-exact against dedicated `encodeHcL1Fast` + `encodeHcL2U2v` (+ CPU FWHT256 oracle for `mixed_rot`).
//!   2. HINT4L-G16 (`M = 1..8`, `{no_write, write} x {no_inj, inj}`, `{Bf16Identity, Fwht256Rot}`):
//!      0-ULP bit-exact against `encodeHcL1Fast` + `encodeHcL2U2v` on exact LUT-unpacked INT8 weights.
//!   3. oQ4e Affine Q8-G64 (`M = 1..8`, `{no_write, write} x {no_inj, inj}`):
//!      0-ULP bit-exact against dedicated `encodeHcAffineQ8G64L1` + `encodeHcAffineQ8G64L2` (`grid.z == 1`).
//!   4. Rule 1 Row Invariance (`M = 2..8` row `r` == sequential `M = 1` row `0` at 0-ULP) for ALL 3 quants.
//!   5. Sentinel guard tails untouched on every output buffer; GPU 1-bit scale mutants caught loudly.

const std = @import("std");
const qs = @import("quicksilver");
const hc = @import("turbonax_hc");
const quant_mod = @import("turbonax_quant");
const sign_lut = @import("sign_lut");

const HC: usize = 4;
const H: usize = 2048;
const K: usize = HC * H; // 8192
const R: usize = 256;
const MAX_M: usize = 8; // Rule 2: BM in 1..8 only
const GUARD_ELEMS: usize = 256;
const SENTINEL_BF16: u16 = 0xA5A5;
const SENTINEL_F32: u32 = 0xA5A5A5A5;

const HINT4_LUT_G16_I8 = [256]i8{
    -36, -27, -21, -16, -12, -9,  -5,  -2,  2,  5,  9,  12, 16, 21, 27, 36,
    -42, -32, -25, -19, -14, -10, -6,  -2,  2,  6,  10, 14, 19, 25, 32, 42,
    -48, -36, -28, -22, -16, -11, -7,  -2,  2,  7,  11, 16, 22, 28, 36, 48,
    -54, -41, -32, -25, -19, -13, -8,  -3,  3,  8,  13, 19, 25, 32, 41, 54,
    -60, -45, -35, -28, -21, -14, -9,  -3,  3,  9,  14, 21, 28, 35, 45, 60,
    -66, -50, -39, -30, -23, -16, -9,  -3,  3,  9,  16, 23, 30, 39, 50, 66,
    -72, -55, -43, -33, -25, -17, -10, -3,  3,  10, 17, 25, 33, 43, 55, 72,
    -78, -59, -46, -36, -27, -19, -11, -4,  4,  11, 19, 27, 36, 46, 59, 78,
    -83, -64, -50, -39, -29, -20, -12, -4,  4,  12, 20, 29, 39, 50, 64, 83,
    -90, -68, -54, -42, -31, -22, -13, -4,  4,  13, 22, 31, 42, 54, 68, 90,
    -100, -71, -57, -44, -33, -23, -14, -5, 5,  14, 23, 33, 44, 57, 71, 100,
    -94, -78, -61, -47, -35, -25, -15, -5,  5,  15, 25, 35, 47, 61, 78, 94,
    -110, -76, -64, -50, -37, -26, -15, -5, 5,  15, 26, 37, 50, 64, 76, 110,
    -104, -84, -68, -53, -40, -28, -16, -5, 5,  16, 28, 40, 53, 68, 84, 104,
    -117, -88, -73, -56, -42, -29, -17, -6, 6,  17, 29, 42, 56, 73, 88, 117,
    -127, -91, -75, -58, -44, -31, -18, -6, 6,  18, 31, 44, 58, 75, 91, 127,
};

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

fn fillU8(dst: []u8, seed: u64) void {
    for (dst, 0..) |*elem, i| {
        elem.* = @truncate(splitmix64Next(seed, @as(u64, @intCast(i)) + 1));
    }
}

fn fillU32(dst: []u32, seed: u64) void {
    for (dst, 0..) |*elem, i| {
        elem.* = @truncate(splitmix64Next(seed, @as(u64, @intCast(i)) + 1));
    }
}

fn fillU64(dst: []u64, seed: u64) void {
    for (dst, 0..) |*elem, i| {
        elem.* = splitmix64Next(seed, @as(u64, @intCast(i)) + 1);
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

fn unpackHint4lRowsToI8(packed_u8: []const u8, mscales_u64: []const u64, dst_i8: []i8, rows: usize, k_dim: usize) void {
    const blocks_per_row = k_dim / 256;
    const bytes_per_row = k_dim / 2;
    for (0..rows) |row| {
        for (0..blocks_per_row) |blk| {
            const m64 = mscales_u64[row * blocks_per_row + blk];
            for (0..16) |g16| {
                const m4: usize = @intCast((m64 >> @as(u6, @intCast(g16 * 4))) & 0xF);
                const lut = HINT4_LUT_G16_I8[m4 * 16 .. m4 * 16 + 16];
                const p_off = row * bytes_per_row + blk * 128 + g16 * 8;
                const d_off = row * k_dim + blk * 256 + g16 * 16;
                for (0..8) |bi| {
                    const byte = packed_u8[p_off + bi];
                    dst_i8[d_off + bi * 2 + 0] = lut[byte & 0xF];
                    dst_i8[d_off + bi * 2 + 1] = lut[byte >> 4];
                }
            }
        }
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

test "gpu-hc-unified-parity: HINT8 + HINT4L-G16 + oQ4e 0-ULP parity vs dedicated HC kernels, fused Fwht256Rot, BM=1..8 row invariance, and mutant kills" {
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

    // ── 1. HINT8 + HINT4L-G16 weights ──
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

    const h4_down_w = try arena.allocTensor(&.{ R, K / 2 }, .uint8);
    const h4_down_m = try arena.allocTensor(&.{ R, K / 256 }, .uint64);
    const h4_down_q_ref = try arena.allocTensor(&.{ R, K }, .int8);
    const h4_up_w = try arena.allocTensor(&.{ H, HC, R / 2 }, .uint8);
    const h4_up_m = try arena.allocTensor(&.{ H, HC }, .uint64);
    const h4_up_q_ref = try arena.allocTensor(&.{ H, HC, R }, .int8);
    fillU8(h4_down_w.hostSlice(u8).?, 0x3001);
    fillU64(h4_down_m.hostSlice(u64).?, 0x3002);
    unpackHint4lRowsToI8(h4_down_w.hostSlice(u8).?, h4_down_m.hostSlice(u64).?, h4_down_q_ref.hostSlice(i8).?, R, K);
    fillU8(h4_up_w.hostSlice(u8).?, 0x3003);
    fillU64(h4_up_m.hostSlice(u64).?, 0x3004);
    unpackHint4lRowsToI8(h4_up_w.hostSlice(u8).?, h4_up_m.hostSlice(u64).?, h4_up_q_ref.hostSlice(i8).?, H * HC, R);

    // Guarded output buffers for HINT8/HINT4L comparison
    const ref_h_next = try allocGuardedBf16(&arena, &.{ MAX_M, HC, H });
    const ref_n4 = try allocGuardedBf16(&arena, &.{ MAX_M, HC, H });
    const ref_dp = try allocGuardedF32(&arena, &.{ MAX_M, HC, R });
    const ref_ip = try allocGuardedF32(&arena, &.{ MAX_M, HC, HC });
    const ref_mixed = try allocGuardedBf16(&arena, &.{ MAX_M, H });
    const ref_inj = try allocGuardedBf16(&arena, &.{ MAX_M, HC });

    const uni_h_next = try allocGuardedBf16(&arena, &.{ MAX_M, HC, H });
    const uni_n4 = try allocGuardedBf16(&arena, &.{ MAX_M, HC, H });
    const uni_dp = try allocGuardedF32(&arena, &.{ MAX_M, HC, R });
    const uni_ip = try allocGuardedF32(&arena, &.{ MAX_M, HC, HC });
    const uni_mixed = try allocGuardedBf16(&arena, &.{ MAX_M, H });
    const uni_mixed_rot = try allocGuardedBf16(&arena, &.{ MAX_M, H });
    const uni_inj = try allocGuardedBf16(&arena, &.{ MAX_M, HC });

    var cpu_rot_ref = try std.testing.allocator.alloc(u16, MAX_M * H);
    defer std.testing.allocator.free(cpu_rot_ref);

    // Verify HINT8 and HINT4L-G16 across all M = 1..8, {no_write, write}, {no_inj, inj}, {id, rot}
    for ([_]hc.HcQuant{ .hint8, .hint4l }) |quant| {
        const dq_ref = if (quant == .hint8) h8_down_q else h4_down_q_ref;
        const uq_ref = if (quant == .hint8) h8_up_q else h4_up_q_ref;

        for ([_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 }) |m| {
            const mi: i32 = @intCast(m);
            const h_in = try viewSlice(h_in_full, &.{ mi, HC, H }, .bfloat16);
            const prev_out = try viewSlice(prev_out_full, &.{ mi, H }, .bfloat16);
            const prev_inj = try viewSlice(prev_inj_full, &.{ mi, HC }, .bfloat16);

            for ([_]bool{ false, true }) |with_write| {
                for ([_]bool{ false, true }) |with_inj| {
                    const rh_n = try viewSlice(ref_h_next, &.{ mi, HC, H }, .bfloat16);
                    const rn4 = try viewSlice(ref_n4, &.{ mi, HC, H }, .bfloat16);
                    const rdp = try viewSlice(ref_dp, &.{ mi, HC, R }, .float32);
                    const rip = try viewSlice(ref_ip, &.{ mi, HC, HC }, .float32);
                    const rmx = try viewSlice(ref_mixed, &.{ mi, H }, .bfloat16);
                    const rij = try viewSlice(ref_inj, &.{ mi, HC }, .bfloat16);

                    const uh_n = try viewSlice(uni_h_next, &.{ mi, HC, H }, .bfloat16);
                    const un4 = try viewSlice(uni_n4, &.{ mi, HC, H }, .bfloat16);
                    const udp = try viewSlice(uni_dp, &.{ mi, HC, R }, .float32);
                    const uip = try viewSlice(uni_ip, &.{ mi, HC, HC }, .float32);
                    const umx = try viewSlice(uni_mixed, &.{ mi, H }, .bfloat16);
                    const umr = try viewSlice(uni_mixed_rot, &.{ mi, H }, .bfloat16);
                    const uij = try viewSlice(uni_inj, &.{ mi, HC }, .bfloat16);

                    resetGuardedBf16(ref_h_next);
                    resetGuardedBf16(ref_n4);
                    resetGuardedF32(ref_dp);
                    resetGuardedF32(ref_ip);
                    resetGuardedBf16(ref_mixed);
                    resetGuardedBf16(ref_inj);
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
                    _ = try hc.encodeHcL1Fast(ctx.dev, &ctx.pipelines, &enc, .{
                        .h_in = h_in,
                        .norm_w = norm_w,
                        .down_q = dq_ref,
                        .down_s = h8_down_s,
                        .inj_w = if (with_inj) h8_inj_w else null,
                        .prev_out = if (with_write) prev_out else null,
                        .prev_inj = if (with_write) prev_inj else null,
                        .h_next = if (with_write) rh_n else null,
                        .n4 = rn4,
                        .down_part = rdp,
                        .inj_part = rip,
                    });
                    enc.memoryBarrierBuffers();
                    _ = try hc.encodeHcL2U2v(ctx.dev, &ctx.pipelines, &enc, .{
                        .down_part = rdp,
                        .up_q = uq_ref,
                        .up_s = h8_up_s,
                        .n4 = rn4,
                        .inj_part = if (with_inj) rip else null,
                        .mixed = rmx,
                        .inj = if (with_inj) rij else null,
                    });
                    enc.memoryBarrierBuffers();

                    const r_l1 = try hc.encodeHcL1Unified(ctx.dev, &ctx.pipelines, &enc, .{
                        .quant = quant,
                        .h_in = h_in,
                        .norm_w = norm_w,
                        .down_w = if (quant == .hint8) h8_down_q else h4_down_w,
                        .down_m = if (quant == .hint4l) h4_down_m else null,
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
                    enc.memoryBarrierBuffers();

                    // L2 (full 128-TG grid, zero 8-TG starvation!)
                    const r_l2 = try hc.encodeHcL2Unified(ctx.dev, &ctx.pipelines, &enc, .{
                        .quant = quant,
                        .down_part = udp,
                        .up_w = if (quant == .hint8) h8_up_q else h4_up_w,
                        .up_m = if (quant == .hint4l) h4_up_m else null,
                        .up_s = h8_up_s,
                        .n4 = un4,
                        .inj_part = if (with_inj) uip else null,
                        .mixed = umx,
                        .inj = if (with_inj) uij else null,
                    });
                    const exp_l2 = hc.hc_unified.l2Schedule(quant, m);
                    try std.testing.expectEqual(exp_l2.grid, r_l2.grid);
                    try std.testing.expectEqual(exp_l2.tg, r_l2.tg);
                    // Non-starving rotated output path: 128-TG L2 -> barrier -> encodeHint8Rot on SLC `mixed`.
                    enc.memoryBarrierBuffers();
                    _ = try quant_mod.encodeHint8Rot(ctx.dev, &ctx.pipelines, &enc, .{
                        .x = umx,
                        .x_rot = umr,
                    });
                    enc.end();
                    _ = try cmd.commitAndWait();

                    const m_usize: usize = @intCast(m);
                    if (with_write) try expectBitsEqU16(.{ .phase = "L1", .quant = quant, .m = m, .with_write = with_write, .with_inj = with_inj, .output = "h_next" }, uh_n.hostSlice(u16).?[0 .. m_usize * K], rh_n.hostSlice(u16).?[0 .. m_usize * K]);
                    try expectBitsEqU16(.{ .phase = "L1", .quant = quant, .m = m, .with_write = with_write, .with_inj = with_inj, .output = "n4" }, un4.hostSlice(u16).?[0 .. m_usize * K], rn4.hostSlice(u16).?[0 .. m_usize * K]);
                    try expectBitsEqU32(.{ .phase = "L1", .quant = quant, .m = m, .with_write = with_write, .with_inj = with_inj, .output = "down_part" }, udp.hostSlice(u32).?[0 .. m_usize * HC * R], rdp.hostSlice(u32).?[0 .. m_usize * HC * R]);
                    try expectBitsEqU32(.{ .phase = "L1", .quant = quant, .m = m, .with_write = with_write, .with_inj = with_inj, .output = "inj_part" }, uip.hostSlice(u32).?[0 .. m_usize * HC * HC], rip.hostSlice(u32).?[0 .. m_usize * HC * HC]);
                    try expectBitsEqU16(.{ .phase = "L2-id", .quant = quant, .m = m, .with_write = with_write, .with_inj = with_inj, .output = "mixed" }, umx.hostSlice(u16).?[0 .. m_usize * H], rmx.hostSlice(u16).?[0 .. m_usize * H]);
                    if (with_inj) try expectBitsEqU16(.{ .phase = "L2-id", .quant = quant, .m = m, .with_write = with_write, .with_inj = with_inj, .output = "inj" }, uij.hostSlice(u16).?[0 .. m_usize * HC], rij.hostSlice(u16).?[0 .. m_usize * HC]);
                    cpuFwht256RowExact(rmx.hostSlice(u16).?[0 .. m_usize * H], cpu_rot_ref[0 .. m_usize * H], m_usize);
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
                const rh_n = try viewSlice(ref_h_next, &.{ mi, HC, H }, .bfloat16);
                const rxn = try viewSlice(ref_n4, &.{ mi, HC, H }, .bfloat16);
                const rpt = try viewSlice(ref_parts, &.{ mi, HC, R + HC }, .float32);
                const rmx = try viewSlice(ref_mixed, &.{ mi, H }, .bfloat16);
                const rij = try viewSlice(ref_inj, &.{ mi, HC }, .bfloat16);

                const uh_n = try viewSlice(uni_h_next, &.{ mi, HC, H }, .bfloat16);
                const uxn = try viewSlice(uni_n4, &.{ mi, HC, H }, .bfloat16);
                const upt = try viewSlice(uni_parts, &.{ mi, HC, R + HC }, .float32);
                const umx = try viewSlice(uni_mixed, &.{ mi, H }, .bfloat16);
                const uij = try viewSlice(uni_inj, &.{ mi, HC }, .bfloat16);

                resetGuardedBf16(ref_h_next);
                resetGuardedBf16(ref_n4);
                resetGuardedF32(ref_parts);
                resetGuardedBf16(ref_mixed);
                resetGuardedBf16(ref_inj);
                resetGuardedBf16(uni_h_next);
                resetGuardedBf16(uni_n4);
                resetGuardedF32(uni_parts);
                resetGuardedBf16(uni_mixed);
                resetGuardedBf16(uni_inj);

                var cmd = try ctx.beginCommandBuffer(false);
                defer cmd.release();
                var enc = try cmd.beginComputeConcurrent();
                _ = try hc.encodeHcAffineQ8G64L1(ctx.dev, &ctx.pipelines, &enc, .{
                    .h_in = h_in,
                    .norm_w = norm_w,
                    .down_w = q8_down_w,
                    .down_s = q8_down_s,
                    .down_b = q8_down_b,
                    .inject_w = if (with_inj) q8_inj_w else null,
                    .inject_s = if (with_inj) q8_inj_s else null,
                    .inject_b = if (with_inj) q8_inj_b else null,
                    .prev_out = if (with_write) prev_out else null,
                    .prev_inj = if (with_write) prev_inj else null,
                    .h_next = if (with_write) rh_n else null,
                    .xn = rxn,
                    .parts = rpt,
                });
                enc.memoryBarrierBuffers();
                _ = try hc.encodeHcAffineQ8G64L2(ctx.dev, &ctx.pipelines, &enc, .{
                    .xn = rxn,
                    .parts = rpt,
                    .up_w = q8_up_w,
                    .up_s = q8_up_s,
                    .up_b = q8_up_b,
                    .mixed = rmx,
                    .inj = if (with_inj) rij else null,
                });
                enc.memoryBarrierBuffers();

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
                enc.end();
                _ = try cmd.commitAndWait();

                const m_usize: usize = @intCast(m);
                if (with_write) try expectBitsEqU16(.{ .phase = "L1", .quant = .q8g64, .m = m, .with_write = with_write, .with_inj = with_inj, .output = "h_next" }, uh_n.hostSlice(u16).?[0 .. m_usize * K], rh_n.hostSlice(u16).?[0 .. m_usize * K]);
                try expectBitsEqU16(.{ .phase = "L1", .quant = .q8g64, .m = m, .with_write = with_write, .with_inj = with_inj, .output = "xn" }, uxn.hostSlice(u16).?[0 .. m_usize * K], rxn.hostSlice(u16).?[0 .. m_usize * K]);
                try expectBitsEqU16(.{ .phase = "L2", .quant = .q8g64, .m = m, .with_write = with_write, .with_inj = with_inj, .output = "mixed" }, umx.hostSlice(u16).?[0 .. m_usize * H], rmx.hostSlice(u16).?[0 .. m_usize * H]);
                if (with_inj) try expectBitsEqU16(.{ .phase = "L2", .quant = .q8g64, .m = m, .with_write = with_write, .with_inj = with_inj, .output = "inj" }, uij.hostSlice(u16).?[0 .. m_usize * HC], rij.hostSlice(u16).?[0 .. m_usize * HC]);

                try checkGuardBf16(.{ .phase = "guard", .quant = .q8g64, .m = m, .with_write = with_write, .with_inj = with_inj, .output = "h_next" }, uni_h_next);
                try checkGuardBf16(.{ .phase = "guard", .quant = .q8g64, .m = m, .with_write = with_write, .with_inj = with_inj, .output = "xn" }, uni_n4);
                try checkGuardF32(.{ .phase = "guard", .quant = .q8g64, .m = m, .with_write = with_write, .with_inj = with_inj, .output = "parts" }, uni_parts);
                try checkGuardBf16(.{ .phase = "guard", .quant = .q8g64, .m = m, .with_write = with_write, .with_inj = with_inj, .output = "mixed" }, uni_mixed);
                try checkGuardBf16(.{ .phase = "guard", .quant = .q8g64, .m = m, .with_write = with_write, .with_inj = with_inj, .output = "inj" }, uni_inj);
            }
        }
    }

    // ── 3. Rule 1 Row Invariance: M = 8 batched == sequential M = 1 for ALL 3 quants at 0-ULP ──
    const seq_mixed = try std.testing.allocator.alloc(u16, MAX_M * H);
    defer std.testing.allocator.free(seq_mixed);
    const seq_inj = try std.testing.allocator.alloc(u16, MAX_M * HC);
    defer std.testing.allocator.free(seq_inj);

    for ([_]hc.HcQuant{ .hint8, .hint4l, .q8g64 }) |quant| {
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
                .down_w = switch (quant) { .hint8 => h8_down_q, .hint4l => h4_down_w, .q8g64 => q8_down_w },
                .down_m = if (quant == .hint4l) h4_down_m else null,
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
                .up_w = switch (quant) { .hint8 => h8_up_q, .hint4l => h4_up_w, .q8g64 => q8_up_w },
                .up_m = if (quant == .hint4l) h4_up_m else null,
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
            .down_w = switch (quant) { .hint8 => h8_down_q, .hint4l => h4_down_w, .q8g64 => q8_down_w },
            .down_m = if (quant == .hint4l) h4_down_m else null,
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
            .up_w = switch (quant) { .hint8 => h8_up_q, .hint4l => h4_up_w, .q8g64 => q8_up_w },
            .up_m = if (quant == .hint4l) h4_up_m else null,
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

    // ── 4. GPU Mutant Kills: perturb 1 up_s entry on HINT8, HINT4L-G16, and oQ4e and confirm parity fails loudly ──
    for ([_]hc.HcQuant{ .hint8, .hint4l, .q8g64 }) |quant| {
        const dp_ref = if (quant == .q8g64) try viewSlice(ref_parts, &.{ 1, HC, R + HC }, .float32) else try viewSlice(ref_dp, &.{ 1, HC, R }, .float32);
        const dp_uni = if (quant == .q8g64) try viewSlice(uni_parts, &.{ 1, HC, R + HC }, .float32) else try viewSlice(uni_dp, &.{ 1, HC, R }, .float32);

        var cmd_clean = try ctx.beginCommandBuffer(false);
        defer cmd_clean.release();
        var enc_clean = try cmd_clean.beginComputeConcurrent();
        _ = try hc.encodeHcL1Unified(ctx.dev, &ctx.pipelines, &enc_clean, .{
            .quant = quant,
            .h_in = try viewSlice(h_in_full, &.{ 1, HC, H }, .bfloat16),
            .norm_w = norm_w,
            .down_w = switch (quant) { .hint8 => h8_down_q, .hint4l => h4_down_w, .q8g64 => q8_down_w },
            .down_m = if (quant == .hint4l) h4_down_m else null,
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
            .up_w = switch (quant) { .hint8 => h8_up_q, .hint4l => h4_up_w, .q8g64 => q8_up_w },
            .up_m = if (quant == .hint4l) h4_up_m else null,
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
            .down_w = switch (quant) { .hint8 => h8_down_q, .hint4l => h4_down_w, .q8g64 => q8_down_w },
            .down_m = if (quant == .hint4l) h4_down_m else null,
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
            .up_w = switch (quant) { .hint8 => h8_up_q, .hint4l => h4_up_w, .q8g64 => q8_up_w },
            .up_m = if (quant == .hint4l) h4_up_m else null,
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
