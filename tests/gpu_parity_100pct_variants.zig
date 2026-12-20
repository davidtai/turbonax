// SPDX-License-Identifier: Apache-2.0
//! TurboNAX v2 — Live Apple10 M5 Max GPU f64 Parity Tests for the Final 20 Graph Variants.
//!
//! Closes the remaining 20/85 composable DAG variants so TurboNAX v2 achieves 100.0%
//! live Apple10 M5 Max GPU f64 parity coverage across all 85/85 graphs:
//!
//!   Test 1 (`turbonax_nax_bf16`, 9 graphs):
//!     1. `nax_bf16_gemm_nt_residual_bf16`
//!     2. `nax_bf16_narrow_fp8_b128_bf16`
//!     3. `nax_bf16_narrow_mxfp4_bf16` (including `e8m0 = 0` FTZ preservation)
//!     4. `nax_bf16_narrow_nt_residual_bf16`
//!     5. `nax_bf16_narrow_q4_g64_bf16`
//!     6. `nax_bf16_narrow_q4_g64_silu_bf16`
//!     7. `nax_bf16_moe_fp8_b128_bf16`
//!     8. `nax_bf16_moe_q4_g64_bf16`
//!     9. `nax_bf16_moe_q4_g64_scatter_f32`
//!
//!   Test 2 (`turbonax_nax_int8`, 11 graphs):
//!    10. `nax_int8_gemm_i8_b256f_bf16` (plain, no bias)
//!    11. `nax_int8_gemm_i8_br_bf16` (per-row weight scale)
//!    12. `nax_int8_narrow_m16_bn32_bf16`
//!    13. `nax_int8_narrow_m16_bn64_bf16`
//!    14. `nax_int8_gemv_hint4l_g16_m1_bf16`
//!    15. `nax_int8_gemv_hint4l_g16_m1_residual_bf16`
//!    16. `nax_int8_gemv_hint4m_g32_m1_bf16`
//!    17. `nax_int8_moe_hint4l_g16_bf16`
//!    18. `nax_int8_moe_hint4l_g16_scatter_f32`
//!    19. `nax_int8_moe_hint4m_g32_bf16`
//!    20. `nax_int8_moe_hint8_packed_bf16`

const std = @import("std");
const qs = @import("quicksilver");
const bf16 = @import("turbonax_nax_bf16");
const int8 = @import("turbonax_nax_int8");

const E2M1_TABLE = [16]f64{
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

const HINT4_G16_EXACT: [256]i8 = .{
    -36,  -27, -21, -16, -12, -9,  -5,  -2,  2,   5,   9,   12,  16,  21,  27,  36,
    -42,  -32, -25, -19, -14, -10, -6,  -2,  2,   6,   10,  14,  19,  25,  32,  42,
    -48,  -36, -28, -22, -16, -11, -7,  -2,  2,   7,   11,  16,  22,  28,  36,  48,
    -54,  -41, -32, -25, -19, -13, -8,  -3,  3,   8,   13,  19,  25,  32,  41,  54,
    -60,  -45, -35, -28, -21, -14, -9,  -3,  3,   9,   14,  21,  28,  35,  45,  60,
    -66,  -50, -39, -30, -23, -16, -9,  -3,  3,   9,   16,  23,  30,  39,  50,  66,
    -72,  -55, -43, -33, -25, -17, -10, -3,  3,   10,  17,  25,  33,  43,  55,  72,
    -78,  -59, -46, -36, -27, -19, -11, -4,  4,   11,  19,  27,  36,  46,  59,  78,
    -83,  -64, -50, -39, -29, -20, -12, -4,  4,   12,  20,  29,  39,  50,  64,  83,
    -90,  -68, -54, -42, -31, -22, -13, -4,  4,   13,  22,  31,  42,  54,  68,  90,
    -100, -71, -57, -44, -33, -23, -14, -5,  5,   14,  23,  33,  44,  57,  71,  100,
    -94,  -78, -61, -47, -35, -25, -15, -5,  5,   15,  25,  35,  47,  61,  78,  94,
    -110, -76, -64, -50, -37, -26, -15, -5,  5,   15,  26,  37,  50,  64,  76,  110,
    -104, -84, -68, -53, -40, -28, -16, -5,  5,   16,  28,  40,  53,  68,  84,  104,
    -117, -88, -73, -56, -42, -29, -17, -6,  6,   17,  29,  42,  56,  73,  88,  117,
    -127, -91, -75, -58, -44, -31, -18, -6,  6,   18,  31,  44,  58,  75,  91,  127,
};

const HINT4_G32_EXACT: [256]i8 = .{
    -56,  -42, -33, -26, -19, -13, -8,  -3,  3,   8,   13,  19,  26,  33,  42,  56,
    -61,  -46, -36, -28, -21, -15, -9,  -3,  3,   9,   15,  21,  28,  36,  46,  61,
    -65,  -49, -39, -30, -23, -16, -9,  -3,  3,   9,   16,  23,  30,  39,  49,  65,
    -70,  -53, -42, -32, -24, -17, -10, -3,  3,   10,  17,  24,  32,  42,  53,  70,
    -74,  -57, -44, -34, -26, -18, -11, -4,  4,   11,  18,  26,  34,  44,  57,  74,
    -80,  -60, -47, -37, -27, -19, -11, -4,  4,   11,  19,  27,  37,  47,  60,  80,
    -82,  -64, -50, -39, -29, -20, -12, -4,  4,   12,  20,  29,  39,  50,  64,  82,
    -89,  -67, -53, -41, -31, -21, -13, -4,  4,   13,  21,  31,  41,  53,  67,  89,
    -92,  -71, -56, -43, -32, -23, -13, -4,  4,   13,  23,  32,  43,  56,  71,  92,
    -98,  -75, -58, -45, -34, -24, -14, -5,  5,   14,  24,  34,  45,  58,  75,  98,
    -103, -78, -61, -47, -36, -25, -15, -5,  5,   15,  25,  36,  47,  61,  78,  103,
    -108, -82, -64, -50, -37, -26, -15, -5,  5,   15,  26,  37,  50,  64,  82,  108,
    -111, -88, -67, -52, -39, -27, -16, -5,  5,   16,  27,  39,  52,  67,  88,  111,
    -127, -83, -68, -54, -41, -28, -17, -6,  6,   17,  28,  41,  54,  68,  83,  127,
    -116, -92, -72, -56, -42, -29, -17, -6,  6,   17,  29,  42,  56,  72,  92,  116,
    -127, -97, -73, -58, -44, -31, -18, -6,  6,   18,  31,  44,  58,  73,  97,  127,
};

fn decodeFp8E4m3F64(bits: u8) f64 {
    const sign: f64 = if ((bits & 0x80) != 0) -1.0 else 1.0;
    const exp: u32 = (bits >> 3) & 0x0F;
    const mant: u32 = bits & 0x07;
    if (exp == 0x0F and mant == 0x07) return std.math.nan(f64);
    if (exp == 0) return sign * @as(f64, @floatFromInt(mant)) * 0.001953125;
    const e: i32 = @as(i32, @intCast(exp)) - 7;
    return sign * (1.0 + @as(f64, @floatFromInt(mant)) / 8.0) * std.math.ldexp(@as(f64, 1.0), e);
}

fn decodeMxfp4F64(nib: u4, e8m0: u8) f64 {
    if (e8m0 == 255) return std.math.nan(f64);
    const scale = std.math.ldexp(@as(f64, 1.0), @as(i32, e8m0) - 127);
    return E2M1_TABLE[nib] * scale;
}

fn requireNaxDevice(ctx: *qs.Context) bool {
    return ctx.dev.vt.kind == .metal and ctx.dev.info.supportsNax();
}

fn fillRandomBf16(slice: []u16, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    for (slice) |*dst| {
        const v = (r.float(f32) * 2.0 - 1.0) * scale;
        dst.* = qs.f32ToBf16(v);
    }
}

fn fillRandomI8(slice: []i8, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    for (slice) |*dst| {
        dst.* = r.intRangeAtMost(i8, -63, 63);
    }
}

fn fillRandomPosF32(slice: []f32, seed: u64, lo: f32, hi: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    for (slice) |*dst| {
        dst.* = lo + r.float(f32) * (hi - lo);
    }
}

fn fillRandomFp8NoNan(slice: []u8, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    for (slice) |*dst| {
        var v = r.int(u8);
        if ((v & 0x7F) == 0x7F) v = 0x38;
        dst.* = v;
    }
}

// ============================================================================
// Test 1: Final 9 `turbonax_nax_bf16` Graph Variants
// ============================================================================

test "gpu-parity-100pct nax_bf16: dense NT+Residual, all narrow BM=16 variants (FP8-B128/MXFP4/NT+Res/Q4/Q4+SiLU), and MoE FP8-B128 & Q4_G64 (+scatter)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!requireNaxDevice(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    // ------------------------------------------------------------------------
    // 1. nax_bf16_gemm_nt_residual_bf16 (dense BM=64 NT + residual, M>64, N>64, K-tail)
    // ------------------------------------------------------------------------
    {
        try arena.reset();
        const M: usize = 67;
        const N: usize = 71;
        const K: usize = 75;

        const x = try arena.allocTensor(&.{ M, K }, .bfloat16);
        const w = try arena.allocTensor(&.{ N, K }, .bfloat16);
        const res = try arena.allocTensor(&.{ M, N }, .bfloat16);
        const y = try arena.allocTensor(&.{ M, N }, .bfloat16);

        fillRandomBf16(x.hostSlice(u16).?, 0x100B_0001, 0.45);
        fillRandomBf16(w.hostSlice(u16).?, 0x100B_0002, 0.45);
        fillRandomBf16(res.hostSlice(u16).?, 0x100B_0003, 0.5);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const disp_res = try bf16.dispatch.encode(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            x,
            .{ .dense_bf16_nt = .{ .weight = w } },
            .{ .residual_add = .{ .residual = res } },
            y,
        );
        try std.testing.expectEqual(bf16.dispatch.GraphId.gemm_nt_residual_bf16, disp_res.plan.selection.graph_id);
        enc.end();
        _ = try cb.commitAndWait();

        const xh = x.hostSlice(u16).?;
        const wh = w.hostSlice(u16).?;
        const resh = res.hostSlice(u16).?;
        const yh = y.hostSlice(u16).?;
        var max_err: f64 = 0.0;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc: f64 = 0.0;
                for (0..K) |k| {
                    acc += @as(f64, qs.bf16ToF32(xh[m * K + k])) * @as(f64, qs.bf16ToF32(wh[n * K + k]));
                }
                const want = acc + @as(f64, qs.bf16ToF32(resh[m * N + n]));
                const got = @as(f64, qs.bf16ToF32(yh[m * N + n]));
                const err = @abs(got - want);
                if (err > max_err) max_err = err;
                try std.testing.expect(err <= @max(0.08, 0.025 * @abs(want)));
            }
        }
        std.debug.print("[turbonax gpu-parity-100pct nax_bf16] gemm_nt_residual_bf16 max_f64_err={e:.3}\n", .{max_err});
    }

    // ------------------------------------------------------------------------
    // 2. nax_bf16_narrow_nt_residual_bf16 (narrow BM=16 SPLIT_K=2 NT + residual, M>16, N>128, K-tail)
    // ------------------------------------------------------------------------
    {
        try arena.reset();
        const M: usize = 19;
        const N: usize = 135;
        const K: usize = 100;

        const x = try arena.allocTensor(&.{ M, K }, .bfloat16);
        const w = try arena.allocTensor(&.{ N, K }, .bfloat16);
        const res = try arena.allocTensor(&.{ M, N }, .bfloat16);
        const y = try arena.allocTensor(&.{ M, N }, .bfloat16);

        fillRandomBf16(x.hostSlice(u16).?, 0x100B_0101, 0.45);
        fillRandomBf16(w.hostSlice(u16).?, 0x100B_0102, 0.45);
        fillRandomBf16(res.hostSlice(u16).?, 0x100B_0103, 0.5);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const disp_res = try bf16.dispatch.encodeForCore(
            .narrow_bm16,
            ctx.dev,
            &ctx.pipelines,
            &enc,
            x,
            .{ .dense_bf16_nt = .{ .weight = w } },
            .{ .residual_add = .{ .residual = res } },
            y,
        );
        try std.testing.expectEqual(bf16.dispatch.GraphId.narrow_nt_residual_bf16, disp_res.plan.selection.graph_id);
        enc.end();
        _ = try cb.commitAndWait();

        const xh = x.hostSlice(u16).?;
        const wh = w.hostSlice(u16).?;
        const resh = res.hostSlice(u16).?;
        const yh = y.hostSlice(u16).?;
        var max_err: f64 = 0.0;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc: f64 = 0.0;
                for (0..K) |k| {
                    acc += @as(f64, qs.bf16ToF32(xh[m * K + k])) * @as(f64, qs.bf16ToF32(wh[n * K + k]));
                }
                const want = acc + @as(f64, qs.bf16ToF32(resh[m * N + n]));
                const got = @as(f64, qs.bf16ToF32(yh[m * N + n]));
                const err = @abs(got - want);
                if (err > max_err) max_err = err;
                try std.testing.expect(err <= @max(0.08, 0.025 * @abs(want)));
            }
        }
        std.debug.print("[turbonax gpu-parity-100pct nax_bf16] narrow_nt_residual_bf16 max_f64_err={e:.3}\n", .{max_err});
    }

    // ------------------------------------------------------------------------
    // 3. nax_bf16_narrow_fp8_b128_bf16 (narrow BM=16 SPLIT_K=2 2D 128x128 FP8-Block128)
    // ------------------------------------------------------------------------
    {
        try arena.reset();
        const M: usize = 19;
        const N: usize = 192; // > 128 -> 2 N-blocks
        const K: usize = 256; // 2 K-blocks, 8 K-steps across SPLIT_K=2
        const nb_n: usize = (N + 127) / 128;
        const nb_k: usize = (K + 127) / 128;

        const x = try arena.allocTensor(&.{ M, K }, .bfloat16);
        const w_fp8 = try arena.allocTensor(&.{ N, K }, .uint8);
        const w_s = try arena.allocTensor(&.{ nb_n, nb_k }, .float32);
        const y = try arena.allocTensor(&.{ M, N }, .bfloat16);

        fillRandomBf16(x.hostSlice(u16).?, 0x100B_0201, 0.4);
        fillRandomFp8NoNan(w_fp8.hostSlice(u8).?, 0x100B_0202);
        fillRandomPosF32(w_s.hostSlice(f32).?, 0x100B_0203, 0.01, 0.05);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const disp_res = try bf16.dispatch.encodeForCore(
            .narrow_bm16,
            ctx.dev,
            &ctx.pipelines,
            &enc,
            x,
            .{ .fp8_block128 = .{ .qweight = w_fp8, .scales = w_s } },
            .none,
            y,
        );
        try std.testing.expectEqual(bf16.dispatch.GraphId.narrow_fp8_b128_bf16, disp_res.plan.selection.graph_id);
        enc.end();
        _ = try cb.commitAndWait();

        const xh = x.hostSlice(u16).?;
        const wf = w_fp8.hostSlice(u8).?;
        const ws = w_s.hostSlice(f32).?;
        const yh = y.hostSlice(u16).?;
        var max_err: f64 = 0.0;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc: f64 = 0.0;
                for (0..K) |k| {
                    const sc = @as(f64, ws[(n / 128) * nb_k + (k / 128)]);
                    const wv = @as(f64, qs.bf16ToF32(qs.f32ToBf16(@floatCast(decodeFp8E4m3F64(wf[n * K + k]) * sc))));
                    acc += @as(f64, qs.bf16ToF32(xh[m * K + k])) * wv;
                }
                const err = @abs(@as(f64, qs.bf16ToF32(yh[m * N + n])) - acc);
                if (err > max_err) max_err = err;
                try std.testing.expect(err <= @max(0.08, 0.03 * @abs(acc)));
            }
        }
        std.debug.print("[turbonax gpu-parity-100pct nax_bf16] narrow_fp8_b128_bf16 max_f64_err={e:.3}\n", .{max_err});
    }

    // ------------------------------------------------------------------------
    // 4. nax_bf16_narrow_mxfp4_bf16 (narrow BM=16 SPLIT_K=2 OCP MXFP4->BF16 + e8m0=0 FTZ check)
    // ------------------------------------------------------------------------
    {
        try arena.reset();
        const M: usize = 19;
        const N: usize = 135;
        const K: usize = 256;
        const nb32: usize = K / 32;

        const x = try arena.allocTensor(&.{ M, K }, .bfloat16);
        const w_mx = try arena.allocTensor(&.{ N * nb32 * 17 }, .uint8);
        const y = try arena.allocTensor(&.{ M, N }, .bfloat16);

        fillRandomBf16(x.hostSlice(u16).?, 0x100B_0301, 0.4);
        var prng = std.Random.DefaultPrng.init(0x100B_0302);
        const r = prng.random();
        const wb = w_mx.hostSlice(u8).?;
        for (0..N) |n| {
            for (0..nb32) |b| {
                const off = (n * nb32 + b) * 17;
                for (0..16) |i| wb[off + i] = r.int(u8);
                // Exercise e8m0 = 0 on both even (b=0) and odd (b=1) Split-K slices.
                wb[off + 16] = if (n == 0 and (b == 0 or b == 1)) 0 else @as(u8, 123) + @as(u8, @intCast(r.intRangeAtMost(u8, 0, 5)));
            }
        }

        // Dedicated non-zero FTZ preservation check: x = 2^120, e8m0 = 0, nibbles in {4,5,6,7} -> normal products O(1).
        const FTZ_N: usize = 64;
        const FTZ_K: usize = 64;
        const FTZ_NB: usize = FTZ_K / 32;
        const x_ftz = try arena.allocTensor(&.{ 1, FTZ_K }, .bfloat16);
        const w_ftz = try arena.allocTensor(&.{ FTZ_N * FTZ_NB * 17 }, .uint8);
        const y_ftz = try arena.allocTensor(&.{ 1, FTZ_N }, .bfloat16);
        const x_hi_bf16 = qs.f32ToBf16(std.math.ldexp(@as(f32, 1.0), 120));
        @memset(x_ftz.hostSlice(u16).?, x_hi_bf16);
        const wfb = w_ftz.hostSlice(u8).?;
        for (0..FTZ_N) |n| {
            for (0..FTZ_NB) |b| {
                const off = (n * FTZ_NB + b) * 17;
                for (0..16) |i| {
                    // Interleaved nibbles: even in {4, 6}, odd in {5, 7} -> {2.0, 3.0, 4.0, 6.0} * 2^-127 (all normal BF16).
                    wfb[off + i] = if ((i & 1) == 0) 0x54 else 0x76;
                }
                wfb[off + 16] = 0; // e8m0 = 0 FTZ boundary
            }
        }

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const disp_res = try bf16.dispatch.encodeForCore(
            .narrow_bm16,
            ctx.dev,
            &ctx.pipelines,
            &enc,
            x,
            .{ .mxfp4 = .{ .blocks = w_mx } },
            .none,
            y,
        );
        try std.testing.expectEqual(bf16.dispatch.GraphId.narrow_mxfp4_bf16, disp_res.plan.selection.graph_id);
        _ = try bf16.dispatch.encodeForCore(
            .narrow_bm16,
            ctx.dev,
            &ctx.pipelines,
            &enc,
            x_ftz,
            .{ .mxfp4 = .{ .blocks = w_ftz } },
            .none,
            y_ftz,
        );
        enc.end();
        _ = try cb.commitAndWait();

        const xh = x.hostSlice(u16).?;
        const yh = y.hostSlice(u16).?;
        var max_err: f64 = 0.0;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc: f64 = 0.0;
                for (0..nb32) |b| {
                    const off = (n * nb32 + b) * 17;
                    const e8m0 = wb[off + 16];
                    for (0..32) |e| {
                        const byte = wb[off + (e >> 1)];
                        const nib: u4 = @intCast(if ((e & 1) == 0) (byte & 0xF) else (byte >> 4));
                        const wv = @as(f64, qs.bf16ToF32(qs.f32ToBf16(@floatCast(decodeMxfp4F64(nib, e8m0)))));
                        acc += @as(f64, qs.bf16ToF32(xh[m * K + b * 32 + e])) * wv;
                    }
                }
                const err = @abs(@as(f64, qs.bf16ToF32(yh[m * N + n])) - acc);
                if (err > max_err) max_err = err;
                try std.testing.expect(err <= @max(0.12, 0.03 * @abs(acc)));
            }
        }

        // Verify e8m0 = 0 FTZ preservation: 16 copies of (2+3+4+6) * 2^-127 * 2^120 = 16 * 15 * 2^-7 = 1.875.
        const yfh = y_ftz.hostSlice(u16).?;
        const expected_ftz: f64 = 1.875;
        for (0..FTZ_N) |n| {
            const got = @as(f64, qs.bf16ToF32(yfh[n]));
            try std.testing.expect(got > 1.5);
            try std.testing.expect(@abs(got - expected_ftz) <= 0.04);
        }
        std.debug.print("[turbonax gpu-parity-100pct nax_bf16] narrow_mxfp4_bf16 (incl. e8m0=0 FTZ) max_f64_err={e:.3}\n", .{max_err});
    }

    // ------------------------------------------------------------------------
    // 5 & 6. nax_bf16_narrow_q4_g64_bf16 & nax_bf16_narrow_q4_g64_silu_bf16
    // ------------------------------------------------------------------------
    {
        try arena.reset();
        const M: usize = 19;
        const N: usize = 135;
        const K: usize = 256;
        const n_grp: usize = K / 64;

        const x = try arena.allocTensor(&.{ M, K }, .bfloat16);
        const wq = try arena.allocTensor(&.{ N, K / 8 }, .uint32);
        const ws = try arena.allocTensor(&.{ N, n_grp }, .bfloat16);
        const wb = try arena.allocTensor(&.{ N, n_grp }, .bfloat16);
        const y_plain = try arena.allocTensor(&.{ M, N }, .bfloat16);
        const y_silu = try arena.allocTensor(&.{ M, N }, .bfloat16);

        fillRandomBf16(x.hostSlice(u16).?, 0x100B_0401, 0.4);
        var prng = std.Random.DefaultPrng.init(0x100B_0402);
        for (wq.hostSlice(u32).?) |*v| v.* = prng.random().int(u32);
        fillRandomBf16(ws.hostSlice(u16).?, 0x100B_0403, 0.08);
        fillRandomBf16(wb.hostSlice(u16).?, 0x100B_0404, 0.25);

        const wspec: bf16.dispatch.WeightSpec = .{ .mlx_q4_g64 = .{ .qweight = wq, .scales = ws, .biases = wb } };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const res_plain = try bf16.dispatch.encodeForCore(.narrow_bm16, ctx.dev, &ctx.pipelines, &enc, x, wspec, .none, y_plain);
        const res_silu = try bf16.dispatch.encodeForCore(.narrow_bm16, ctx.dev, &ctx.pipelines, &enc, x, wspec, .silu, y_silu);
        try std.testing.expectEqual(bf16.dispatch.GraphId.narrow_q4_g64_bf16, res_plain.plan.selection.graph_id);
        try std.testing.expectEqual(bf16.dispatch.GraphId.narrow_q4_g64_silu_bf16, res_silu.plan.selection.graph_id);
        enc.end();
        _ = try cb.commitAndWait();

        const xh = x.hostSlice(u16).?;
        const wqh = wq.hostSlice(u32).?;
        const wsh = ws.hostSlice(u16).?;
        const wbh = wb.hostSlice(u16).?;
        const yph = y_plain.hostSlice(u16).?;
        const ysh = y_silu.hostSlice(u16).?;
        var max_err_p: f64 = 0.0;
        var max_err_s: f64 = 0.0;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc: f64 = 0.0;
                for (0..K) |k| {
                    const g = k / 64;
                    const word = wqh[n * (K / 8) + (k / 8)];
                    const nib: u32 = (word >> @intCast((k % 8) * 4)) & 0xF;
                    const wv_f = @as(f64, qs.bf16ToF32(wsh[n * n_grp + g])) * @as(f64, @floatFromInt(nib)) + @as(f64, qs.bf16ToF32(wbh[n * n_grp + g]));
                    const wv = @as(f64, qs.bf16ToF32(qs.f32ToBf16(@floatCast(wv_f))));
                    acc += @as(f64, qs.bf16ToF32(xh[m * K + k])) * wv;
                }
                const err_p = @abs(@as(f64, qs.bf16ToF32(yph[m * N + n])) - acc);
                if (err_p > max_err_p) max_err_p = err_p;
                try std.testing.expect(err_p <= @max(0.12, 0.03 * @abs(acc)));

                const want_silu = acc / (1.0 + @exp(-acc));
                const err_s = @abs(@as(f64, qs.bf16ToF32(ysh[m * N + n])) - want_silu);
                if (err_s > max_err_s) max_err_s = err_s;
                try std.testing.expect(err_s <= @max(0.12, 0.03 * @abs(want_silu)));
            }
        }
        std.debug.print("[turbonax gpu-parity-100pct nax_bf16] narrow_q4_g64 (err={e:.3}) + silu (err={e:.3}) PASS\n", .{ max_err_p, max_err_s });
    }

    // ------------------------------------------------------------------------
    // 7, 8, 9. nax_bf16_moe_fp8_b128_bf16, nax_bf16_moe_q4_g64_bf16, nax_bf16_moe_q4_g64_scatter_f32
    // ------------------------------------------------------------------------
    {
        try arena.reset();
        const E: usize = 4;
        const T_TOK: usize = 20;
        const N: usize = 192; // > 128 -> 2 FP8 N-blocks, 3 BN=64 tiles
        const K: usize = 256; // 2 FP8 K-blocks, 4 Q4 G64 groups
        const nb_n: usize = (N + 127) / 128;
        const nb_k: usize = (K + 127) / 128;
        const n_grp: usize = K / 64;
        // Expert counts: E0=35 (> BM=32 multi-tile!), E1=0 (empty expert!), E2=7 (partial), E3=4
        const offsets = [_]u32{ 0, 35, 35, 42, 46 };
        const total: usize = 46;
        const max_tiles: u32 = 2;

        const expert_offsets = try arena.allocTensor(&.{E + 1}, .uint32);
        const token_indices = try arena.allocTensor(&.{total}, .uint32);
        const scatter_indices = try arena.allocTensor(&.{total}, .uint32);
        const route_weights = try arena.allocTensor(&.{total}, .float32);
        const x = try arena.allocTensor(&.{ T_TOK, K }, .bfloat16);

        const w_fp8 = try arena.allocTensor(&.{ E * N, K }, .uint8);
        const w_fp8_s = try arena.allocTensor(&.{ E, nb_n, nb_k }, .float32);
        const y_fp8 = try arena.allocTensor(&.{ total, N }, .bfloat16);

        const wq = try arena.allocTensor(&.{ E * N, K / 8 }, .uint32);
        const ws = try arena.allocTensor(&.{ E * N, n_grp }, .bfloat16);
        const wb = try arena.allocTensor(&.{ E * N, n_grp }, .bfloat16);
        const y_q4_grp = try arena.allocTensor(&.{ total, N }, .bfloat16);
        const y_q4_scat = try arena.allocTensor(&.{ T_TOK, N }, .float32);

        @memcpy(expert_offsets.hostSlice(u32).?, &offsets);
        var prng = std.Random.DefaultPrng.init(0x100B_0500);
        const r = prng.random();
        const ti = token_indices.hostSlice(u32).?;
        const si = scatter_indices.hostSlice(u32).?;
        const rw = route_weights.hostSlice(f32).?;
        for (0..total) |i| {
            const tok: u32 = @intCast(i % T_TOK);
            ti[i] = tok;
            si[i] = tok;
            rw[i] = 0.25 + r.float(f32) * 0.5;
        }
        fillRandomBf16(x.hostSlice(u16).?, 0x100B_0501, 0.35);
        fillRandomFp8NoNan(w_fp8.hostSlice(u8).?, 0x100B_0502);
        fillRandomPosF32(w_fp8_s.hostSlice(f32).?, 0x100B_0503, 0.01, 0.05);
        for (wq.hostSlice(u32).?) |*v| v.* = r.int(u32);
        fillRandomBf16(ws.hostSlice(u16).?, 0x100B_0504, 0.08);
        fillRandomBf16(wb.hostSlice(u16).?, 0x100B_0505, 0.25);
        @memset(y_q4_scat.hostSlice(f32).?, 0.0);

        const routing: bf16.moe_dispatch.MoeRoutingSpec = .{
            .expert_offsets = expert_offsets,
            .token_indices = token_indices,
        };
        const q4_weight: bf16.moe_dispatch.MoeWeightSpec = .{
            .mlx_q4_g64 = .{ .qweight = wq, .scales = ws, .biases = wb },
        };

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const res_fp8 = try bf16.moe_dispatch.encodeMoe(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            routing,
            x,
            .{ .fp8_block128 = .{ .qweight = w_fp8, .scales = w_fp8_s } },
            .grouped_bf16,
            y_fp8,
            max_tiles,
        );
        const res_q4_grp = try bf16.moe_dispatch.encodeMoe(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            routing,
            x,
            q4_weight,
            .grouped_bf16,
            y_q4_grp,
            max_tiles,
        );
        const res_q4_scat = try bf16.moe_dispatch.encodeMoe(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            routing,
            x,
            q4_weight,
            .{ .weighted_scatter_f32 = .{ .scatter_indices = scatter_indices, .route_weights = route_weights } },
            y_q4_scat,
            max_tiles,
        );
        try std.testing.expectEqual(bf16.moe_dispatch.MoeGraphId.moe_fp8_b128_bf16, res_fp8.plan.selection.graph_id);
        try std.testing.expectEqual(bf16.moe_dispatch.MoeGraphId.moe_q4_g64_bf16, res_q4_grp.plan.selection.graph_id);
        try std.testing.expectEqual(bf16.moe_dispatch.MoeGraphId.moe_q4_g64_scatter_f32, res_q4_scat.plan.selection.graph_id);
        enc.end();
        _ = try cb.commitAndWait();

        const xh = x.hostSlice(u16).?;
        const wfh = w_fp8.hostSlice(u8).?;
        const wfsh = w_fp8_s.hostSlice(f32).?;
        const yfh = y_fp8.hostSlice(u16).?;
        const wqh = wq.hostSlice(u32).?;
        const wsh = ws.hostSlice(u16).?;
        const wbh = wb.hostSlice(u16).?;
        const yqgh = y_q4_grp.hostSlice(u16).?;
        const yqsh = y_q4_scat.hostSlice(f32).?;

        const ref_scat = try std.testing.allocator.alloc(f64, T_TOK * N);
        defer std.testing.allocator.free(ref_scat);
        @memset(ref_scat, 0.0);

        var max_err_fp8: f64 = 0.0;
        var max_err_q4g: f64 = 0.0;
        for (0..E) |e| {
            for (offsets[e]..offsets[e + 1]) |row| {
                const tok = ti[row];
                for (0..N) |n| {
                    var acc_fp8: f64 = 0.0;
                    var acc_q4: f64 = 0.0;
                    for (0..K) |k| {
                        const xv = @as(f64, qs.bf16ToF32(xh[tok * K + k]));
                        const sc_fp8 = @as(f64, wfsh[(e * nb_n + (n / 128)) * nb_k + (k / 128)]);
                        const wv_fp8 = @as(f64, qs.bf16ToF32(qs.f32ToBf16(@floatCast(decodeFp8E4m3F64(wfh[(e * N + n) * K + k]) * sc_fp8))));
                        acc_fp8 += xv * wv_fp8;

                        const g = k / 64;
                        const word = wqh[(e * N + n) * (K / 8) + (k / 8)];
                        const nib: u32 = (word >> @intCast((k % 8) * 4)) & 0xF;
                        const wv_q4_f = @as(f64, qs.bf16ToF32(wsh[(e * N + n) * n_grp + g])) * @as(f64, @floatFromInt(nib)) + @as(f64, qs.bf16ToF32(wbh[(e * N + n) * n_grp + g]));
                        const wv_q4 = @as(f64, qs.bf16ToF32(qs.f32ToBf16(@floatCast(wv_q4_f))));
                        acc_q4 += xv * wv_q4;
                    }
                    const err_fp8 = @abs(@as(f64, qs.bf16ToF32(yfh[row * N + n])) - acc_fp8);
                    if (err_fp8 > max_err_fp8) max_err_fp8 = err_fp8;
                    try std.testing.expect(err_fp8 <= @max(0.10, 0.03 * @abs(acc_fp8)));

                    const err_q4g = @abs(@as(f64, qs.bf16ToF32(yqgh[row * N + n])) - acc_q4);
                    if (err_q4g > max_err_q4g) max_err_q4g = err_q4g;
                    try std.testing.expect(err_q4g <= @max(0.12, 0.03 * @abs(acc_q4)));

                    ref_scat[si[row] * N + n] += acc_q4 * @as(f64, rw[row]);
                }
            }
        }
        var max_err_q4s: f64 = 0.0;
        for (0..T_TOK * N) |i| {
            const err_s = @abs(@as(f64, yqsh[i]) - ref_scat[i]);
            if (err_s > max_err_q4s) max_err_q4s = err_s;
            try std.testing.expect(err_s <= @max(0.12, 0.03 * @abs(ref_scat[i])));
        }
        std.debug.print("[turbonax gpu-parity-100pct nax_bf16] MoE fp8_b128 ({e:.3}) + q4_g64 ({e:.3}) + q4_g64_scatter ({e:.3}) PASS\n", .{ max_err_fp8, max_err_q4g, max_err_q4s });
    }
}

// ============================================================================
// Test 2: Final 11 `turbonax_nax_int8` Graph Variants
// ============================================================================

test "gpu-parity-100pct nax_int8: plain B256F, RowScale (BR), narrow M16 (BN=32 & BN=64), Wave-31B GEMV (HINT4L/+Res & HINT4M), and MoE (HINT4L/+scatter, HINT4M, HINT8)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!requireNaxDevice(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    // ------------------------------------------------------------------------
    // 10 & 11. nax_int8_gemm_i8_b256f_bf16 (plain) & nax_int8_gemm_i8_br_bf16 (per-row scale)
    // ------------------------------------------------------------------------
    {
        try arena.reset();
        const M: usize = 67; // > BM=64 multi-tile
        const N: usize = 135; // > BN=128 partial edge
        const K: usize = 512; // 2 blocks of 256
        const nb256: usize = K / 256;

        const x_q = try arena.allocTensor(&.{ M, K }, .int8);
        const x_s = try arena.allocTensor(&.{ nb256, M }, .float32);
        const w_q = try arena.allocTensor(&.{ N, K }, .int8);
        const w_s_b256 = try arena.allocTensor(&.{ nb256, N }, .float32);
        const w_s_row = try arena.allocTensor(&.{N}, .float32);
        const y_b256 = try arena.allocTensor(&.{ M, N }, .bfloat16);
        const y_br = try arena.allocTensor(&.{ M, N }, .bfloat16);

        fillRandomI8(x_q.hostSlice(i8).?, 0x1008_0001);
        fillRandomPosF32(x_s.hostSlice(f32).?, 0x1008_0002, 0.005, 0.02);
        fillRandomI8(w_q.hostSlice(i8).?, 0x1008_0003);
        fillRandomPosF32(w_s_b256.hostSlice(f32).?, 0x1008_0004, 0.005, 0.02);
        fillRandomPosF32(w_s_row.hostSlice(f32).?, 0x1008_0005, 0.005, 0.02);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try int8.dispatch.encodeDense(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            .dense_bm64,
            .{ .x_q = x_q, .x_scales = x_s },
            .{ .i8_b256f = .{ .w_q = w_q, .w_s = w_s_b256 } },
            .none,
            y_b256,
        );
        _ = try int8.dispatch.encodeDense(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            .dense_bm64,
            .{ .x_q = x_q, .x_scales = x_s },
            .{ .i8_br = .{ .w_q = w_q, .w_s = w_s_row } },
            .none,
            y_br,
        );
        enc.end();
        _ = try cb.commitAndWait();

        const xh = x_q.hostSlice(i8).?;
        const xsh = x_s.hostSlice(f32).?;
        const wqh = w_q.hostSlice(i8).?;
        const wsbh = w_s_b256.hostSlice(f32).?;
        const wsrh = w_s_row.hostSlice(f32).?;
        const ybh = y_b256.hostSlice(u16).?;
        const yrh = y_br.hostSlice(u16).?;
        var max_err_b: f64 = 0.0;
        var max_err_r: f64 = 0.0;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc_b256: f64 = 0.0;
                var acc_br: f64 = 0.0;
                for (0..nb256) |b| {
                    var idot: i64 = 0;
                    for (0..256) |k| {
                        idot += @as(i64, xh[m * K + b * 256 + k]) * @as(i64, wqh[n * K + b * 256 + k]);
                    }
                    const idot_xs = @as(f64, @floatFromInt(idot)) * @as(f64, xsh[b * M + m]);
                    acc_b256 += idot_xs * @as(f64, wsbh[b * N + n]);
                    acc_br += idot_xs;
                }
                acc_br *= @as(f64, wsrh[n]);

                const err_b = @abs(@as(f64, qs.bf16ToF32(ybh[m * N + n])) - acc_b256);
                if (err_b > max_err_b) max_err_b = err_b;
                try std.testing.expect(err_b <= @max(0.05, 0.02 * @abs(acc_b256)));

                const err_r = @abs(@as(f64, qs.bf16ToF32(yrh[m * N + n])) - acc_br);
                if (err_r > max_err_r) max_err_r = err_r;
                try std.testing.expect(err_r <= @max(0.05, 0.02 * @abs(acc_br)));
            }
        }
        std.debug.print("[turbonax gpu-parity-100pct nax_int8] dense i8_b256f ({e:.3}) + i8_br ({e:.3}) PASS\n", .{ max_err_b, max_err_r });
    }

    // ------------------------------------------------------------------------
    // 12 & 13. nax_int8_narrow_m16_bn32_bf16 & nax_int8_narrow_m16_bn64_bf16
    // ------------------------------------------------------------------------
    {
        try arena.reset();
        const M: usize = 7; // partial M < BM=16
        const N: usize = 128; // multiple of both BN=32 (4 tiles) and BN=64 (2 tiles)
        const K: usize = 1024; // nb256=4 -> exercises all 4 simdgroups in 4-SG K-split TG reduction
        const nb256: usize = K / 256;

        const x_q = try arena.allocTensor(&.{ M, K }, .int8);
        const x_s = try arena.allocTensor(&.{ nb256, M }, .float32);
        const w_q = try arena.allocTensor(&.{ N, K }, .int8);
        const w_s = try arena.allocTensor(&.{ nb256, N }, .float32);
        const y_bn32 = try arena.allocTensor(&.{ M, N }, .bfloat16);
        const y_bn64 = try arena.allocTensor(&.{ M, N }, .bfloat16);

        fillRandomI8(x_q.hostSlice(i8).?, 0x1008_0101);
        fillRandomPosF32(x_s.hostSlice(f32).?, 0x1008_0102, 0.005, 0.02);
        fillRandomI8(w_q.hostSlice(i8).?, 0x1008_0103);
        fillRandomPosF32(w_s.hostSlice(f32).?, 0x1008_0104, 0.005, 0.02);

        const act: int8.dispatch.Int8ActSpec = .{ .x_q = x_q, .x_scales = x_s };
        const wspec: int8.dispatch.WeightSpec = .{ .i8_b256f = .{ .w_q = w_q, .w_s = w_s } };

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try int8.dispatch.encodeDense(ctx.dev, &ctx.pipelines, &enc, .narrow_m16_bn32, act, wspec, .none, y_bn32);
        _ = try int8.dispatch.encodeDense(ctx.dev, &ctx.pipelines, &enc, .narrow_m16_bn64, act, wspec, .none, y_bn64);
        enc.end();
        _ = try cb.commitAndWait();

        const xh = x_q.hostSlice(i8).?;
        const xsh = x_s.hostSlice(f32).?;
        const wqh = w_q.hostSlice(i8).?;
        const wsh = w_s.hostSlice(f32).?;
        const y32h = y_bn32.hostSlice(u16).?;
        const y64h = y_bn64.hostSlice(u16).?;
        var max_err_32: f64 = 0.0;
        var max_err_64: f64 = 0.0;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc: f64 = 0.0;
                for (0..nb256) |b| {
                    var idot: i64 = 0;
                    for (0..256) |k| {
                        idot += @as(i64, xh[m * K + b * 256 + k]) * @as(i64, wqh[n * K + b * 256 + k]);
                    }
                    acc += @as(f64, @floatFromInt(idot)) * @as(f64, xsh[b * M + m]) * @as(f64, wsh[b * N + n]);
                }
                const err32 = @abs(@as(f64, qs.bf16ToF32(y32h[m * N + n])) - acc);
                if (err32 > max_err_32) max_err_32 = err32;
                try std.testing.expect(err32 <= @max(0.05, 0.02 * @abs(acc)));

                const err64 = @abs(@as(f64, qs.bf16ToF32(y64h[m * N + n])) - acc);
                if (err64 > max_err_64) max_err_64 = err64;
                try std.testing.expect(err64 <= @max(0.05, 0.02 * @abs(acc)));
            }
        }
        std.debug.print("[turbonax gpu-parity-100pct nax_int8] narrow_m16 bn32 ({e:.3}) + bn64 ({e:.3}) PASS\n", .{ max_err_32, max_err_64 });
    }

    // ------------------------------------------------------------------------
    // 14, 15, 16. Wave-31B Decode GEMV: HINT4L G16 M=1 (+Residual) & HINT4M G32 M=1
    // ------------------------------------------------------------------------
    {
        try arena.reset();
        const N: usize = 133; // non-multiple of BN=8 to exercise live_n guard
        const K: usize = 768; // odd nb256=3 to exercise 2-block lookahead odd tail
        const nb256: usize = K / 256;

        const x1 = try arena.allocTensor(&.{ 1, K }, .bfloat16);
        const w_p4 = try arena.allocTensor(&.{ N, K / 2 }, .uint8);
        const ms_g16 = try arena.allocTensor(&.{ N, nb256 }, .uint64);
        const ms_g32 = try arena.allocTensor(&.{ N, nb256 }, .uint32);
        const w_s = try arena.allocTensor(&.{ nb256, N }, .float32);
        const res = try arena.allocTensor(&.{ 1, N }, .bfloat16);
        const y_h4l = try arena.allocTensor(&.{ 1, N }, .bfloat16);
        const y_h4l_res = try arena.allocTensor(&.{ 1, N }, .bfloat16);
        const y_h4m = try arena.allocTensor(&.{ 1, N }, .bfloat16);

        fillRandomBf16(x1.hostSlice(u16).?, 0x1008_0201, 0.45);
        var prng = std.Random.DefaultPrng.init(0x1008_0202);
        const r = prng.random();
        for (w_p4.hostSlice(u8).?) |*b| b.* = r.int(u8);
        for (ms_g16.hostSlice(u64).?) |*v| v.* = r.int(u64);
        for (ms_g32.hostSlice(u32).?) |*v| v.* = r.int(u32);
        fillRandomPosF32(w_s.hostSlice(f32).?, 0x1008_0203, 0.005, 0.02);
        fillRandomBf16(res.hostSlice(u16).?, 0x1008_0204, 0.4);

        const h4l_w: int8.dispatch.WeightSpec = .{ .hint4l_g16 = .{ .w_packed = w_p4, .mscales = ms_g16, .w_s = w_s } };
        const h4m_w: int8.dispatch.WeightSpec = .{ .hint4m_g32 = .{ .w_packed = w_p4, .mscales = ms_g32, .w_s = w_s } };

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try int8.dispatch.encodeGemv(ctx.dev, &ctx.pipelines, &enc, x1, h4l_w, .none, y_h4l);
        _ = try int8.dispatch.encodeGemv(ctx.dev, &ctx.pipelines, &enc, x1, h4l_w, .{ .residual_add = res }, y_h4l_res);
        _ = try int8.dispatch.encodeGemv(ctx.dev, &ctx.pipelines, &enc, x1, h4m_w, .none, y_h4m);
        enc.end();
        _ = try cb.commitAndWait();

        const x1h = x1.hostSlice(u16).?;
        const wp = w_p4.hostSlice(u8).?;
        const m16 = ms_g16.hostSlice(u64).?;
        const m32 = ms_g32.hostSlice(u32).?;
        const wsh = w_s.hostSlice(f32).?;
        const resh = res.hostSlice(u16).?;
        const yh4l = y_h4l.hostSlice(u16).?;
        const yh4lr = y_h4l_res.hostSlice(u16).?;
        const yh4m = y_h4m.hostSlice(u16).?;
        var max_err_l: f64 = 0.0;
        var max_err_lr: f64 = 0.0;
        var max_err_m: f64 = 0.0;
        for (0..N) |n| {
            var acc_l: f64 = 0.0;
            var acc_m: f64 = 0.0;
            for (0..nb256) |b| {
                var bdot_l: f64 = 0.0;
                var bdot_m: f64 = 0.0;
                const mm16 = m16[n * nb256 + b];
                const mm32 = m32[n * nb256 + b];
                for (0..256) |k_in| {
                    const k_abs = b * 256 + k_in;
                    const byte = wp[n * (K / 2) + (k_abs >> 1)];
                    const nib: usize = if ((k_abs & 1) == 0) (byte & 0xF) else (byte >> 4);
                    const mod16: usize = @intCast((mm16 >> @intCast((k_in >> 4) * 4)) & 0xF);
                    const mod32: usize = @intCast((mm32 >> @intCast((k_in >> 5) * 4)) & 0xF);
                    const xv = @as(f64, qs.bf16ToF32(x1h[k_abs]));
                    bdot_l += xv * @as(f64, @floatFromInt(HINT4_G16_EXACT[mod16 * 16 + nib]));
                    bdot_m += xv * @as(f64, @floatFromInt(HINT4_G32_EXACT[mod32 * 16 + nib]));
                }
                const sc = @as(f64, wsh[b * N + n]);
                acc_l += bdot_l * sc;
                acc_m += bdot_m * sc;
            }
            const want_lr = acc_l + @as(f64, qs.bf16ToF32(resh[n]));

            const err_l = @abs(@as(f64, qs.bf16ToF32(yh4l[n])) - acc_l);
            if (err_l > max_err_l) max_err_l = err_l;
            try std.testing.expect(err_l <= @max(0.06, 0.025 * @abs(acc_l)));

            const err_lr = @abs(@as(f64, qs.bf16ToF32(yh4lr[n])) - want_lr);
            if (err_lr > max_err_lr) max_err_lr = err_lr;
            try std.testing.expect(err_lr <= @max(0.06, 0.025 * @abs(want_lr)));

            const err_m = @abs(@as(f64, qs.bf16ToF32(yh4m[n])) - acc_m);
            if (err_m > max_err_m) max_err_m = err_m;
            try std.testing.expect(err_m <= @max(0.06, 0.025 * @abs(acc_m)));
        }
        std.debug.print("[turbonax gpu-parity-100pct nax_int8] GEMV hint4l ({e:.3}) + residual ({e:.3}) + hint4m ({e:.3}) PASS\n", .{ max_err_l, max_err_lr, max_err_m });
    }

    // ------------------------------------------------------------------------
    // 17, 18, 19, 20. MoE Grouped-GEMM: HINT4L (+scatter), HINT4M, HINT8 Packed
    // ------------------------------------------------------------------------
    {
        try arena.reset();
        const E: usize = 4;
        const T_TOK: usize = 20;
        const N: usize = 135; // non-multiple of BN=64
        const K: usize = 512; // nb256=2 multi-K-block MoE
        const nb256: usize = K / 256;
        // Expert counts: E0=35 (> BM=32 multi-tile!), E1=0 (empty expert!), E2=7 (partial), E3=4
        const offsets = [_]u32{ 0, 35, 35, 42, 46 };
        const total: usize = 46;
        const max_tiles: u32 = 2;

        const expert_offsets = try arena.allocTensor(&.{E + 1}, .uint32);
        const token_indices = try arena.allocTensor(&.{total}, .uint32);
        const scatter_indices = try arena.allocTensor(&.{total}, .uint32);
        const route_weights = try arena.allocTensor(&.{total}, .float32);
        const x_q = try arena.allocTensor(&.{ T_TOK, K }, .int8);
        const x_s = try arena.allocTensor(&.{ nb256, T_TOK }, .float32);

        const w_p4 = try arena.allocTensor(&.{ E * N, K / 2 }, .uint8);
        const ms_g16 = try arena.allocTensor(&.{ E * N, nb256 }, .uint64);
        const ms_g32 = try arena.allocTensor(&.{ E * N, nb256 }, .uint32);
        const w_s = try arena.allocTensor(&.{ E, nb256, N }, .float32);

        const w_h8 = try arena.allocTensor(&.{ E * N * nb256 * 260 }, .uint8);

        const y_h4l_grp = try arena.allocTensor(&.{ total, N }, .bfloat16);
        const y_h4l_scat = try arena.allocTensor(&.{ T_TOK, N }, .float32);
        const y_h4m_grp = try arena.allocTensor(&.{ total, N }, .bfloat16);
        const y_h8_grp = try arena.allocTensor(&.{ total, N }, .bfloat16);

        @memcpy(expert_offsets.hostSlice(u32).?, &offsets);
        var prng = std.Random.DefaultPrng.init(0x1008_0300);
        const r = prng.random();
        const ti = token_indices.hostSlice(u32).?;
        const si = scatter_indices.hostSlice(u32).?;
        const rw = route_weights.hostSlice(f32).?;
        for (0..total) |i| {
            const tok: u32 = @intCast(i % T_TOK);
            ti[i] = tok;
            si[i] = tok;
            rw[i] = 0.25 + r.float(f32) * 0.5;
        }
        fillRandomI8(x_q.hostSlice(i8).?, 0x1008_0301);
        fillRandomPosF32(x_s.hostSlice(f32).?, 0x1008_0302, 0.005, 0.02);
        for (w_p4.hostSlice(u8).?) |*b| b.* = r.int(u8);
        for (ms_g16.hostSlice(u64).?) |*v| v.* = r.int(u64);
        for (ms_g32.hostSlice(u32).?) |*v| v.* = r.int(u32);
        fillRandomPosF32(w_s.hostSlice(f32).?, 0x1008_0303, 0.005, 0.02);

        const wh8 = w_h8.hostSlice(u8).?;
        for (0..E * N) |en| {
            for (0..nb256) |b| {
                const off = (en * nb256 + b) * 260;
                for (0..256) |i| wh8[off + i] = @bitCast(r.intRangeAtMost(i8, -63, 63));
                const sc: f32 = 0.005 + r.float(f32) * 0.015;
                std.mem.writeInt(u32, wh8[off + 256 ..][0..4], @bitCast(sc), .little);
            }
        }
        @memset(y_h4l_scat.hostSlice(f32).?, 0.0);

        const routing: int8.dispatch.MoeRoutingSpec = .{
            .expert_offsets = expert_offsets,
            .token_indices = token_indices,
        };
        const act: int8.dispatch.Int8ActSpec = .{ .x_q = x_q, .x_scales = x_s };
        const h4l_w: int8.dispatch.WeightSpec = .{ .hint4l_g16 = .{ .w_packed = w_p4, .mscales = ms_g16, .w_s = w_s } };
        const h4m_w: int8.dispatch.WeightSpec = .{ .hint4m_g32 = .{ .w_packed = w_p4, .mscales = ms_g32, .w_s = w_s } };
        const h8_w: int8.dispatch.WeightSpec = .{ .hint8_packed = .{ .w_packed = w_h8 } };

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try int8.dispatch.encodeMoe(ctx.dev, &ctx.pipelines, &enc, routing, act, h4l_w, .grouped_bf16, y_h4l_grp, max_tiles);
        _ = try int8.dispatch.encodeMoe(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            routing,
            act,
            h4l_w,
            .{ .weighted_scatter_f32 = .{ .scatter_indices = scatter_indices, .route_weights = route_weights } },
            y_h4l_scat,
            max_tiles,
        );
        _ = try int8.dispatch.encodeMoe(ctx.dev, &ctx.pipelines, &enc, routing, act, h4m_w, .grouped_bf16, y_h4m_grp, max_tiles);
        _ = try int8.dispatch.encodeMoe(ctx.dev, &ctx.pipelines, &enc, routing, act, h8_w, .grouped_bf16, y_h8_grp, max_tiles);
        enc.end();
        _ = try cb.commitAndWait();

        const xh = x_q.hostSlice(i8).?;
        const xsh = x_s.hostSlice(f32).?;
        const wp4 = w_p4.hostSlice(u8).?;
        const m16 = ms_g16.hostSlice(u64).?;
        const m32 = ms_g32.hostSlice(u32).?;
        const wsh = w_s.hostSlice(f32).?;
        const yh4lg = y_h4l_grp.hostSlice(u16).?;
        const yh4ls = y_h4l_scat.hostSlice(f32).?;
        const yh4mg = y_h4m_grp.hostSlice(u16).?;
        const yh8g = y_h8_grp.hostSlice(u16).?;

        const ref_scat = try std.testing.allocator.alloc(f64, T_TOK * N);
        defer std.testing.allocator.free(ref_scat);
        @memset(ref_scat, 0.0);

        var max_err_4l: f64 = 0.0;
        var max_err_4m: f64 = 0.0;
        var max_err_8: f64 = 0.0;
        for (0..E) |e| {
            for (offsets[e]..offsets[e + 1]) |row| {
                const tok = ti[row];
                for (0..N) |n| {
                    const en = e * N + n;
                    var acc_4l: f64 = 0.0;
                    var acc_4m: f64 = 0.0;
                    var acc_8: f64 = 0.0;
                    for (0..nb256) |b| {
                        var idot_4l: i64 = 0;
                        var idot_4m: i64 = 0;
                        var idot_8: i64 = 0;
                        const mm16 = m16[en * nb256 + b];
                        const mm32 = m32[en * nb256 + b];
                        const h8_off = (en * nb256 + b) * 260;
                        for (0..256) |k_in| {
                            const k_abs = b * 256 + k_in;
                            const xv: i64 = xh[tok * K + k_abs];

                            const byte = wp4[en * (K / 2) + (k_abs >> 1)];
                            const nib: usize = if ((k_abs & 1) == 0) (byte & 0xF) else (byte >> 4);
                            const mod16: usize = @intCast((mm16 >> @intCast((k_in >> 4) * 4)) & 0xF);
                            const mod32: usize = @intCast((mm32 >> @intCast((k_in >> 5) * 4)) & 0xF);
                            idot_4l += xv * @as(i64, HINT4_G16_EXACT[mod16 * 16 + nib]);
                            idot_4m += xv * @as(i64, HINT4_G32_EXACT[mod32 * 16 + nib]);

                            const w8v: i8 = @bitCast(wh8[h8_off + k_in]);
                            idot_8 += xv * @as(i64, w8v);
                        }
                        const xs_val = @as(f64, xsh[b * T_TOK + tok]);
                        const ws_val = @as(f64, wsh[(e * nb256 + b) * N + n]);
                        const sc4 = xs_val * ws_val;
                        acc_4l += @as(f64, @floatFromInt(idot_4l)) * sc4;
                        acc_4m += @as(f64, @floatFromInt(idot_4m)) * sc4;

                        const sc8: f32 = @bitCast(std.mem.readInt(u32, wh8[h8_off + 256 ..][0..4], .little));
                        acc_8 += @as(f64, @floatFromInt(idot_8)) * xs_val * @as(f64, sc8);
                    }

                    const err_4l = @abs(@as(f64, qs.bf16ToF32(yh4lg[row * N + n])) - acc_4l);
                    if (err_4l > max_err_4l) max_err_4l = err_4l;
                    try std.testing.expect(err_4l <= @max(0.06, 0.025 * @abs(acc_4l)));

                    const err_4m = @abs(@as(f64, qs.bf16ToF32(yh4mg[row * N + n])) - acc_4m);
                    if (err_4m > max_err_4m) max_err_4m = err_4m;
                    try std.testing.expect(err_4m <= @max(0.06, 0.025 * @abs(acc_4m)));

                    const err_8 = @abs(@as(f64, qs.bf16ToF32(yh8g[row * N + n])) - acc_8);
                    if (err_8 > max_err_8) max_err_8 = err_8;
                    try std.testing.expect(err_8 <= @max(0.06, 0.025 * @abs(acc_8)));

                    ref_scat[si[row] * N + n] += acc_4l * @as(f64, rw[row]);
                }
            }
        }
        var max_err_4ls: f64 = 0.0;
        for (0..T_TOK * N) |i| {
            const err_s = @abs(@as(f64, yh4ls[i]) - ref_scat[i]);
            if (err_s > max_err_4ls) max_err_4ls = err_s;
            try std.testing.expect(err_s <= @max(0.06, 0.025 * @abs(ref_scat[i])));
        }
        std.debug.print(
            "[turbonax gpu-parity-100pct nax_int8] MoE hint4l ({e:.3}) + scatter ({e:.3}) + hint4m ({e:.3}) + hint8 ({e:.3}) PASS\n",
            .{ max_err_4l, max_err_4ls, max_err_4m, max_err_8 },
        );
    }
}
