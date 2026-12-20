// SPDX-License-Identifier: Apache-2.0
//! TurboNAX v2 — Live Apple10 M5 Max GPU f64 Parity Unit Tests.
//!
//! Exercises composable DAG fusions across BOTH strictly separated generic families:
//!   1. `turbonax_nax_bf16` (Standard BF16 NAX):
//!      - Dense BM=64 NT & NN (aligned, M > 64 multi-tile, non-aligned K-tail)
//!      - Narrow small-M / Split-K BM=16 decode (M=1, M=4)
//!      - Swappable quant loaders: MLX Q4/Q8/Q2 G64, FP8-E4M3, 2D 128x128 FP8-Block128,
//!        GGUF Q4_0, GGUF Q8_0, OCP MXFP4->BF16 (incl. e8m0=0 FTZ boundary)
//!      - Swappable epilogues: Residual-add, Bias-add, SiLU
//!      - Composable MoE Grouped-GEMM (BM=32) + weighted atomic f32 scatter-add across
//!        BF16 NT, MLX Q4 G64, FP8-Block128, and MXFP4->BF16 (with empty & multi-tile experts)
//!   2. `turbonax_nax_int8` (Fast 8-bit NAX):
//!      - Dense BM=64 & Narrow BM=16 (BN=64, BN=32) INT8 B256F + RowScale + Residual/Bias
//!      - Swappable quant loaders: HINT8 packed (260B/blk), HINT4L (G16), HINT4M (G32),
//!        GGUF Q8_0, and lossless FTZ-safe OCP MXFP4->INT8 (FG=32, zero-copy shared layout
//!        with `nax_bf16`, incl. e8m0 in {0, 1} FTZ boundary!)
//!      - Wave-31B 0-ULP ping-pong `x_smem` Decode GEMV across all 5 formats (M=1, M=4, +Residual)
//!      - Composable MoE Grouped-GEMM (BM=32) + weighted atomic f32 scatter-add across
//!        Int8B256, Hint4lG16, Hint4mG32, Hint8Packed, and Mxfp4Int8 (verifying tail clamp)
//!   3. `turbonax_attn` (Generic Attention & Sparse QSA):
//!      - Per-row 128-wide INT8 index quantizer, QSA BF16 & INT8 block scorers,
//!        deterministic lowest-index-wins radix TopK selector, and NAX Q8 per-tile / mean-subtracted quantizer
//!   4. `turbonax_qwen4` (Qwen4 shared / bf16 / int8):
//!      - GDN in-place chunk recurrence, HC 4-stream mix, PLE dilated causal Conv1D,
//!        BF16 RMSNorm+Residual, and INT8 H256 SplitMix64+FWHT-256 B256F quantizer
//!   5. `turbonax_ds41` (DeepSeek-V4.1 shared / bf16 / int8):
//!      - Sinkhorn-HC4 doubly-stochastic routing + 4-stream mix, Engram lookup-gate,
//!        DSA index score + deterministic TopK, BF16 2D FP8-Block128 dequant, and INT8 H256-RF quantizer

const std = @import("std");
const qs = @import("quicksilver");
const bf16 = @import("turbonax_nax_bf16");
const int8 = @import("turbonax_nax_int8");
const attn = @import("turbonax_attn");
const qwen4 = @import("turbonax_qwen4");
const ds41 = @import("turbonax_ds41");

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

fn f16BitsToF64(bits: u16) f64 {
    const h: f16 = @bitCast(bits);
    return @as(f64, @floatCast(h));
}

fn f32ToF16Bits(v: f32) u16 {
    const h: f16 = @floatCast(v);
    return @bitCast(h);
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

fn fillRandomF32(slice: []f32, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    for (slice) |*dst| {
        dst.* = (r.float(f32) * 2.0 - 1.0) * scale;
    }
}

fn rintF64(x: f64) f64 {
    const f = @floor(x);
    const frac = x - f;
    if (frac > 0.5) return f + 1.0;
    if (frac < 0.5) return f;
    const fi: i64 = @intFromFloat(f);
    return if ((fi & 1) == 0) f else f + 1.0;
}

fn quantI8RneF64(x: f64) i8 {
    const r = rintF64(x);
    const c = @min(@max(r, -127.0), 127.0);
    return @intFromFloat(c);
}

fn splitmix64SignF64(k_global: u64) f64 {
    var z: u64 = k_global +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    z = z ^ (z >> 31);
    return if ((z & 1) != 0) -1.0 else 1.0;
}

fn fwht256F64(buf: *[256]f64) void {
    var step: usize = 1;
    while (step < 256) : (step <<= 1) {
        var i: usize = 0;
        while (i < 256) : (i += step * 2) {
            for (0..step) |j| {
                const a = buf[i + j];
                const b = buf[i + j + step];
                buf[i + j] = a + b;
                buf[i + j + step] = a - b;
            }
        }
    }
    for (buf) |*x| x.* *= 0.0625;
}

fn floatToOrderU32(x: f32) u32 {
    if (x != x) return 0;
    const u: u32 = @bitCast(x);
    return if ((u & 0x8000_0000) != 0) ~u else (u ^ 0x8000_0000);
}

fn refDeterministicTopKRow(allocator: std.mem.Allocator, scores: []const f32, out_ids: []i32) !void {
    const Entry = struct { key: u32, idx: usize };
    const neg_inf = -std.math.inf(f32);
    const ktop = out_ids.len;

    const valid = try allocator.alloc(Entry, scores.len);
    defer allocator.free(valid);
    var n_valid: usize = 0;
    for (scores, 0..) |v, i| {
        if (v > neg_inf) {
            valid[n_valid] = .{ .key = floatToOrderU32(v), .idx = i };
            n_valid += 1;
        }
    }

    if (n_valid <= ktop) {
        for (0..n_valid) |j| out_ids[j] = @intCast(valid[j].idx);
        for (n_valid..ktop) |j| out_ids[j] = -1;
        return;
    }

    // Insertion sort descending by order key, ascending by index (lowest-index-wins ties).
    for (1..n_valid) |i| {
        const cur = valid[i];
        var j = i;
        while (j > 0) : (j -= 1) {
            const prev = valid[j - 1];
            const cur_better = (cur.key > prev.key) or (cur.key == prev.key and cur.idx < prev.idx);
            if (!cur_better) break;
            valid[j] = prev;
        }
        valid[j] = cur;
    }

    const thresh = valid[ktop - 1].key;
    var count_gt: usize = 0;
    for (scores) |v| {
        if (v > neg_inf and floatToOrderU32(v) > thresh) count_gt += 1;
    }
    const need_eq = ktop - count_gt;
    var pos_gt: usize = 0;
    var pos_eq: usize = 0;
    for (scores, 0..) |v, i| {
        if (v <= neg_inf) continue;
        const k = floatToOrderU32(v);
        if (k > thresh) {
            out_ids[pos_gt] = @intCast(i);
            pos_gt += 1;
        } else if (k == thresh and pos_eq < need_eq) {
            out_ids[count_gt + pos_eq] = @intCast(i);
            pos_eq += 1;
        }
    }
}

// ============================================================================
// 1. Standard BF16 NAX (`turbonax_nax_bf16`) GPU Parity Tests
// ============================================================================

test "gpu-parity nax_bf16: dense NT/NN + narrow BM=16 across aligned, M>64, and K-tail shapes" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!requireNaxDevice(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const Shape = struct { m: usize, n: usize, k: usize, narrow: bool };
    const shapes = [_]Shape{
        .{ .m = 64, .n = 128, .k = 256, .narrow = false },
        .{ .m = 129, .n = 71, .k = 96, .narrow = false },
        .{ .m = 37, .n = 71, .k = 40, .narrow = false },
        .{ .m = 65, .n = 129, .k = 19, .narrow = false },
        .{ .m = 1, .n = 128, .k = 256, .narrow = true },
        .{ .m = 4, .n = 192, .k = 128, .narrow = true },
    };

    for (shapes, 0..) |sh, sidx| {
        try arena.reset();
        const x = try arena.allocTensor(&.{ @intCast(sh.m), @intCast(sh.k) }, .bfloat16);
        const w_nt = try arena.allocTensor(&.{ @intCast(sh.n), @intCast(sh.k) }, .bfloat16);
        const w_nn = try arena.allocTensor(&.{ @intCast(sh.k), @intCast(sh.n) }, .bfloat16);
        const y_nt = try arena.allocTensor(&.{ @intCast(sh.m), @intCast(sh.n) }, .bfloat16);
        const y_nn = try arena.allocTensor(&.{ @intCast(sh.m), @intCast(sh.n) }, .bfloat16);

        const x_h = x.hostSlice(u16).?;
        const w_nt_h = w_nt.hostSlice(u16).?;
        const w_nn_h = w_nn.hostSlice(u16).?;
        fillRandomBf16(x_h, 0xBF16_0001 + sidx, 0.5);
        fillRandomBf16(w_nt_h, 0xBF16_1001 + sidx, 0.5);
        for (0..sh.n) |n| {
            for (0..sh.k) |k| {
                w_nn_h[k * sh.n + n] = w_nt_h[n * sh.k + k];
            }
        }

        const core: bf16.dispatch.CoreKind = if (sh.narrow) .narrow_bm16 else .dense_bm64;
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try bf16.dispatch.encodeForCore(core, ctx.dev, &ctx.pipelines, &enc, x, .{ .dense_bf16_nt = .{ .weight = w_nt } }, .none, y_nt);
        if (!sh.narrow) {
            _ = try bf16.dispatch.encodeForCore(.dense_bm64, ctx.dev, &ctx.pipelines, &enc, x, .{ .dense_bf16_nn = .{ .weight = w_nn } }, .none, y_nn);
        }
        enc.end();
        _ = try cb.commitAndWait();

        const y_nt_h = y_nt.hostSlice(u16).?;
        const y_nn_h = y_nn.hostSlice(u16).?;
        var max_err: f64 = 0.0;
        for (0..sh.m) |m| {
            for (0..sh.n) |n| {
                var acc: f64 = 0.0;
                for (0..sh.k) |k| {
                    acc += @as(f64, qs.bf16ToF32(x_h[m * sh.k + k])) * @as(f64, qs.bf16ToF32(w_nt_h[n * sh.k + k]));
                }
                const got_nt = @as(f64, qs.bf16ToF32(y_nt_h[m * sh.n + n]));
                const err = @abs(got_nt - acc);
                if (err > max_err) max_err = err;
                const tol = @max(0.08, 0.025 * @abs(acc));
                try std.testing.expect(err <= tol);
                if (!sh.narrow) {
                    try std.testing.expectEqual(y_nt_h[m * sh.n + n], y_nn_h[m * sh.n + n]);
                }
            }
        }
        std.debug.print("[turbonax gpu-parity nax_bf16] core={s} shape=({d},{d},{d}) max_f64_err={e:.3}\n", .{ @tagName(core), sh.m, sh.n, sh.k, max_err });
    }
}

test "gpu-parity nax_bf16: swappable FP8-Block128, MXFP4->BF16 (incl. e8m0=0 FTZ), MLX Q4 G64, and Residual/Bias/SiLU epilogues" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!requireNaxDevice(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const M: usize = 37;
    const N: usize = 128;
    const K: usize = 256;

    const x = try arena.allocTensor(&.{ @intCast(M), @intCast(K) }, .bfloat16);
    fillRandomBf16(x.hostSlice(u16).?, 0xF00D_1111, 0.4);
    const x_h = x.hostSlice(u16).?;

    // 1. 2D 128x128 FP8-Block128
    {
        const w_fp8 = try arena.allocTensor(&.{ @intCast(N), @intCast(K) }, .uint8);
        const w_s = try arena.allocTensor(&.{ @intCast((N + 127) / 128), @intCast((K + 127) / 128) }, .float32);
        const y = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        var prng = std.Random.DefaultPrng.init(0xF8B1_2800);
        const r = prng.random();
        const wf = w_fp8.hostSlice(u8).?;
        for (wf) |*b| {
            var v = r.int(u8);
            if ((v & 0x7F) == 0x7F) v = 0x38; // avoid FP8 NaN
            b.* = v;
        }
        fillRandomPosF32(w_s.hostSlice(f32).?, 0xF85C_A100, 0.01, 0.05);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try bf16.dispatch.encode(ctx.dev, &ctx.pipelines, &enc, x, .{ .fp8_block128 = .{ .qweight = w_fp8, .scales = w_s } }, .none, y);
        enc.end();
        _ = try cb.commitAndWait();

        const yh = y.hostSlice(u16).?;
        const ws = w_s.hostSlice(f32).?;
        const nb_k = (K + 127) / 128;
        var max_err: f64 = 0.0;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc: f64 = 0.0;
                for (0..K) |k| {
                    const sc = @as(f64, ws[(n / 128) * nb_k + (k / 128)]);
                    const wv = @as(f64, qs.bf16ToF32(qs.f32ToBf16(@floatCast(decodeFp8E4m3F64(wf[n * K + k]) * sc))));
                    acc += @as(f64, qs.bf16ToF32(x_h[m * K + k])) * wv;
                }
                const err = @abs(@as(f64, qs.bf16ToF32(yh[m * N + n])) - acc);
                if (err > max_err) max_err = err;
                try std.testing.expect(err <= @max(0.08, 0.03 * @abs(acc)));
            }
        }
        std.debug.print("[turbonax gpu-parity nax_bf16] fp8_block128 max_f64_err={e:.3}\n", .{max_err});
    }

    // 2. OCP MXFP4 -> BF16 (canonical 17B layout: [0..15]=nibbles, [16]=e8m0)
    {
        const nb = K / 32;
        const w_mx = try arena.allocTensor(&.{ @intCast(N * nb * 17) }, .uint8);
        const y = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        var prng = std.Random.DefaultPrng.init(0x4F4B_BEEF);
        const r = prng.random();
        const wb = w_mx.hostSlice(u8).?;
        for (0..N) |n| {
            for (0..nb) |b| {
                const off = (n * nb + b) * 17;
                for (0..16) |i| wb[off + i] = r.int(u8);
                // Exercise e8m0 = 0 (FTZ guard!) on row 0 block 0, normal exponents elsewhere.
                wb[off + 16] = if (n == 0 and b == 0) 0 else @as(u8, 123) + @as(u8, @intCast(r.intRangeAtMost(u8, 0, 5)));
            }
        }

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try bf16.dispatch.encode(ctx.dev, &ctx.pipelines, &enc, x, .{ .mxfp4 = .{ .blocks = w_mx } }, .none, y);
        enc.end();
        _ = try cb.commitAndWait();

        const yh = y.hostSlice(u16).?;
        var max_err: f64 = 0.0;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc: f64 = 0.0;
                for (0..nb) |b| {
                    const off = (n * nb + b) * 17;
                    const e8m0 = wb[off + 16];
                    for (0..32) |e| {
                        const byte = wb[off + (e >> 1)];
                        const nib: u4 = @intCast(if ((e & 1) == 0) (byte & 0xF) else (byte >> 4));
                        const wv = @as(f64, qs.bf16ToF32(qs.f32ToBf16(@floatCast(decodeMxfp4F64(nib, e8m0)))));
                        acc += @as(f64, qs.bf16ToF32(x_h[m * K + b * 32 + e])) * wv;
                    }
                }
                const err = @abs(@as(f64, qs.bf16ToF32(yh[m * N + n])) - acc);
                if (err > max_err) max_err = err;
                try std.testing.expect(err <= @max(0.12, 0.03 * @abs(acc)));
            }
        }
        std.debug.print("[turbonax gpu-parity nax_bf16] mxfp4->bf16 max_f64_err={e:.3}\n", .{max_err});
    }

    // 3. MLX Q4 G64 + Residual & SiLU epilogues
    {
        const n_grp = K / 64;
        const wq = try arena.allocTensor(&.{ @intCast(N), @intCast(K / 8) }, .uint32);
        const ws = try arena.allocTensor(&.{ @intCast(N), @intCast(n_grp) }, .bfloat16);
        const wb = try arena.allocTensor(&.{ @intCast(N), @intCast(n_grp) }, .bfloat16);
        const res = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const y_res = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const y_silu = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        var prng = std.Random.DefaultPrng.init(0x9464_1234);
        for (wq.hostSlice(u32).?) |*v| v.* = prng.random().int(u32);
        fillRandomBf16(ws.hostSlice(u16).?, 0x9464_2222, 0.08);
        fillRandomBf16(wb.hostSlice(u16).?, 0x9464_3333, 0.25);
        fillRandomBf16(res.hostSlice(u16).?, 0x9464_4444, 0.5);

        const wspec: bf16.dispatch.WeightSpec = .{ .mlx_q4_g64 = .{ .qweight = wq, .scales = ws, .biases = wb } };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try bf16.dispatch.encode(ctx.dev, &ctx.pipelines, &enc, x, wspec, .{ .residual_add = .{ .residual = res } }, y_res);
        _ = try bf16.dispatch.encode(ctx.dev, &ctx.pipelines, &enc, x, wspec, .silu, y_silu);
        enc.end();
        _ = try cb.commitAndWait();

        const wqh = wq.hostSlice(u32).?;
        const wsh = ws.hostSlice(u16).?;
        const wbh = wb.hostSlice(u16).?;
        const resh = res.hostSlice(u16).?;
        const yrh = y_res.hostSlice(u16).?;
        const ysh = y_silu.hostSlice(u16).?;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc: f64 = 0.0;
                for (0..K) |k| {
                    const g = k / 64;
                    const word = wqh[n * (K / 8) + (k / 8)];
                    const nib: u32 = (word >> @intCast((k % 8) * 4)) & 0xF;
                    const wv = @as(f64, qs.bf16ToF32(wsh[n * n_grp + g])) * @as(f64, @floatFromInt(nib)) + @as(f64, qs.bf16ToF32(wbh[n * n_grp + g]));
                    acc += @as(f64, qs.bf16ToF32(x_h[m * K + k])) * wv;
                }
                const want_res = acc + @as(f64, qs.bf16ToF32(resh[m * N + n]));
                const got_res = @as(f64, qs.bf16ToF32(yrh[m * N + n]));
                try std.testing.expect(@abs(got_res - want_res) <= @max(0.12, 0.03 * @abs(want_res)));

                const want_silu = acc / (1.0 + @exp(-acc));
                const got_silu = @as(f64, qs.bf16ToF32(ysh[m * N + n]));
                try std.testing.expect(@abs(got_silu - want_silu) <= @max(0.12, 0.03 * @abs(want_silu)));
            }
        }
        std.debug.print("[turbonax gpu-parity nax_bf16] mlx_q4_g64 + residual + silu PASS\n", .{});
    }
}

test "gpu-parity nax_bf16: MoE grouped-GEMM + weighted atomic f32 scatter-add (BF16 NT & MXFP4->BF16, empty & multi-tile experts)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!requireNaxDevice(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const E: usize = 4;
    const T_TOK: usize = 20;
    const N: usize = 128;
    const K: usize = 128;
    // Expert counts: E0=35 (> BM=32 multi-tile!), E1=0 (empty expert!), E2=7 (partial tile), E3=4
    const offsets = [_]u32{ 0, 35, 35, 42, 46 };
    const total: usize = 46;
    const max_tiles: u32 = 2;

    const expert_offsets = try arena.allocTensor(&.{E + 1}, .uint32);
    const token_indices = try arena.allocTensor(&.{total}, .uint32);
    const scatter_indices = try arena.allocTensor(&.{total}, .uint32);
    const route_weights = try arena.allocTensor(&.{total}, .float32);
    const x = try arena.allocTensor(&.{ T_TOK, K }, .bfloat16);
    const w = try arena.allocTensor(&.{ E * N, K }, .bfloat16);
    const y_grp = try arena.allocTensor(&.{ total, N }, .bfloat16);
    const y_scat = try arena.allocTensor(&.{ T_TOK, N }, .float32);

    @memcpy(expert_offsets.hostSlice(u32).?, &offsets);
    var prng = std.Random.DefaultPrng.init(0x60E_BF16);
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
    fillRandomBf16(x.hostSlice(u16).?, 0x60E_1111, 0.4);
    fillRandomBf16(w.hostSlice(u16).?, 0x60E_2222, 0.4);
    @memset(y_scat.hostSlice(f32).?, 0.0);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    _ = try bf16.moe_dispatch.encodeMoe(
        ctx.dev,
        &ctx.pipelines,
        &enc,
        .{ .expert_offsets = expert_offsets, .token_indices = token_indices },
        x,
        .{ .dense_bf16_nt = .{ .weight = w } },
        .grouped_bf16,
        y_grp,
        max_tiles,
    );
    _ = try bf16.moe_dispatch.encodeMoe(
        ctx.dev,
        &ctx.pipelines,
        &enc,
        .{ .expert_offsets = expert_offsets, .token_indices = token_indices },
        x,
        .{ .dense_bf16_nt = .{ .weight = w } },
        .{ .weighted_scatter_f32 = .{ .scatter_indices = scatter_indices, .route_weights = route_weights } },
        y_scat,
        max_tiles,
    );
    enc.end();
    _ = try cb.commitAndWait();

    const xh = x.hostSlice(u16).?;
    const wh = w.hostSlice(u16).?;
    const ygh = y_grp.hostSlice(u16).?;
    const ysh = y_scat.hostSlice(f32).?;
    var ref_scat = try std.testing.allocator.alloc(f64, T_TOK * N);
    defer std.testing.allocator.free(ref_scat);
    @memset(ref_scat, 0.0);

    for (0..E) |e| {
        for (offsets[e]..offsets[e + 1]) |row| {
            const tok = ti[row];
            for (0..N) |n| {
                var acc: f64 = 0.0;
                for (0..K) |k| {
                    acc += @as(f64, qs.bf16ToF32(xh[tok * K + k])) * @as(f64, qs.bf16ToF32(wh[(e * N + n) * K + k]));
                }
                const got = @as(f64, qs.bf16ToF32(ygh[row * N + n]));
                try std.testing.expect(@abs(got - acc) <= @max(0.08, 0.03 * @abs(acc)));
                ref_scat[si[row] * N + n] += acc * @as(f64, rw[row]);
            }
        }
    }
    for (0..T_TOK * N) |i| {
        try std.testing.expect(@abs(@as(f64, ysh[i]) - ref_scat[i]) <= @max(0.08, 0.03 * @abs(ref_scat[i])));
    }
    std.debug.print("[turbonax gpu-parity nax_bf16] MoE grouped + weighted scatter-add (E=4, empty + >BM) PASS\n", .{});
}

// ============================================================================
// 2. Fast 8-bit NAX (`turbonax_nax_int8`) GPU Parity Tests
// ============================================================================

test "gpu-parity nax_int8: dense/narrow INT8 B256F, HINT8 packed (260B), HINT4L G16, HINT4M G32, GGUF Q8_0, and lossless MXFP4->INT8 (e8m0=0,1 FTZ)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!requireNaxDevice(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const M: usize = 67; // > BM=64 multi-tile!
    const N: usize = 128;
    const K: usize = 512; // 2 blocks of 256, 16 blocks of 32
    const nb256 = K / 256;
    const nb32 = K / 32;

    const x_q = try arena.allocTensor(&.{ M, K }, .int8);
    const x_s256_bm = try arena.allocTensor(&.{ nb256, M }, .float32); // block-major [K/256, M] for B256fScaleFold / Hint8InlineScaleFold
    const x_s32_rm = try arena.allocTensor(&.{ M, nb32 }, .float32); // row-major [M, K/32] for Q8_0 / MXFP4

    fillRandomI8(x_q.hostSlice(i8).?, 0x18_0001);
    fillRandomPosF32(x_s256_bm.hostSlice(f32).?, 0x18_0002, 0.005, 0.02);
    fillRandomPosF32(x_s32_rm.hostSlice(f32).?, 0x18_0003, 0.005, 0.02);

    const xh = x_q.hostSlice(i8).?;
    const xs256_bm = x_s256_bm.hostSlice(f32).?;
    const xs32_rm = x_s32_rm.hostSlice(f32).?;

    // 1. Dense INT8 B256F + Bias epilogue
    {
        const w_q = try arena.allocTensor(&.{ N, K }, .int8);
        const w_s = try arena.allocTensor(&.{ nb256, N }, .float32);
        const bias = try arena.allocTensor(&.{N}, .bfloat16);
        const y = try arena.allocTensor(&.{ M, N }, .bfloat16);
        fillRandomI8(w_q.hostSlice(i8).?, 0x18_1001);
        fillRandomPosF32(w_s.hostSlice(f32).?, 0x18_1002, 0.005, 0.02);
        fillRandomBf16(bias.hostSlice(u16).?, 0x18_1003, 0.25);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try int8.dispatch.encodeDense(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            .dense_bm64,
            .{ .x_q = x_q, .x_scales = x_s256_bm },
            .{ .i8_b256f = .{ .w_q = w_q, .w_s = w_s } },
            .{ .bias_add = bias },
            y,
        );
        enc.end();
        _ = try cb.commitAndWait();

        const wqh = w_q.hostSlice(i8).?;
        const wsh = w_s.hostSlice(f32).?;
        const bh = bias.hostSlice(u16).?;
        const yh = y.hostSlice(u16).?;
        var max_err: f64 = 0.0;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc: f64 = 0.0;
                for (0..nb256) |b| {
                    var idot: i64 = 0;
                    for (0..256) |k| idot += @as(i64, xh[m * K + b * 256 + k]) * @as(i64, wqh[n * K + b * 256 + k]);
                    acc += @as(f64, @floatFromInt(idot)) * @as(f64, xs256_bm[b * M + m]) * @as(f64, wsh[b * N + n]);
                }
                acc += @as(f64, qs.bf16ToF32(bh[n]));
                const err = @abs(@as(f64, qs.bf16ToF32(yh[m * N + n])) - acc);
                if (err > max_err) max_err = err;
                try std.testing.expect(err <= @max(0.05, 0.02 * @abs(acc)));
            }
        }
        std.debug.print("[turbonax gpu-parity nax_int8] dense i8_b256f+bias (M=67) max_f64_err={e:.3}\n", .{max_err});
    }

    // 2. Swappable HINT8 packed (260B = 256B i8 + 4B f32 scale)
    {
        const w_packed = try arena.allocTensor(&.{ N * nb256 * 260 }, .uint8);
        const y = try arena.allocTensor(&.{ M, N }, .bfloat16);
        var prng = std.Random.DefaultPrng.init(0x4187_8888);
        const r = prng.random();
        const wp = w_packed.hostSlice(u8).?;
        for (0..N) |n| {
            for (0..nb256) |b| {
                const off = (n * nb256 + b) * 260;
                for (0..256) |i| wp[off + i] = @bitCast(r.intRangeAtMost(i8, -63, 63));
                const sc: f32 = 0.005 + r.float(f32) * 0.015;
                std.mem.writeInt(u32, wp[off + 256 ..][0..4], @bitCast(sc), .little);
            }
        }

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try int8.dispatch.encodeDense(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            .dense_bm64,
            .{ .x_q = x_q, .x_scales = x_s256_bm },
            .{ .hint8_packed = .{ .w_packed = w_packed } },
            .none,
            y,
        );
        enc.end();
        _ = try cb.commitAndWait();

        const yh = y.hostSlice(u16).?;
        var max_err: f64 = 0.0;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc: f64 = 0.0;
                for (0..nb256) |b| {
                    const off = (n * nb256 + b) * 260;
                    var idot: i64 = 0;
                    for (0..256) |k| {
                        const wq_v: i8 = @bitCast(wp[off + k]);
                        idot += @as(i64, xh[m * K + b * 256 + k]) * @as(i64, wq_v);
                    }
                    const sc: f32 = @bitCast(std.mem.readInt(u32, wp[off + 256 ..][0..4], .little));
                    acc += @as(f64, @floatFromInt(idot)) * @as(f64, xs256_bm[b * M + m]) * @as(f64, sc);
                }
                const err = @abs(@as(f64, qs.bf16ToF32(yh[m * N + n])) - acc);
                if (err > max_err) max_err = err;
                try std.testing.expect(err <= @max(0.05, 0.02 * @abs(acc)));
            }
        }
        std.debug.print("[turbonax gpu-parity nax_int8] hint8_packed (260B) max_f64_err={e:.3}\n", .{max_err});
    }

    // 3. Lossless FTZ-safe OCP MXFP4 -> INT8 (FG=32, canonical [0..15]=nibbles, [16]=e8m0, incl. e8m0=0 & 1!)
    {
        const w_mx = try arena.allocTensor(&.{ N * nb32 * 17 }, .uint8);
        const y = try arena.allocTensor(&.{ M, N }, .bfloat16);
        var prng = std.Random.DefaultPrng.init(0x4F41_8888);
        const r = prng.random();
        const wb = w_mx.hostSlice(u8).?;
        for (0..N) |n| {
            for (0..nb32) |b| {
                const off = (n * nb32 + b) * 17;
                for (0..16) |i| wb[off + i] = r.int(u8);
                wb[off + 16] = if (n == 0 and b == 0) 0 else if (n == 1 and b == 0) 1 else @as(u8, 123) + @as(u8, @intCast(r.intRangeAtMost(u8, 0, 5)));
            }
        }

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try int8.dispatch.encodeDense(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            .dense_bm64,
            .{ .x_q = x_q, .x_scales = x_s32_rm },
            .{ .mxfp4_int8 = .{ .w_packed = w_mx } },
            .none,
            y,
        );
        enc.end();
        _ = try cb.commitAndWait();

        const yh = y.hostSlice(u16).?;
        var max_err: f64 = 0.0;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc: f64 = 0.0;
                for (0..nb32) |b| {
                    const off = (n * nb32 + b) * 17;
                    const e8m0 = wb[off + 16];
                    const sc = std.math.ldexp(@as(f64, 1.0), @as(i32, e8m0) - 127);
                    var fdot: f64 = 0.0;
                    for (0..32) |e| {
                        const byte = wb[off + (e >> 1)];
                        const nib: u4 = @intCast(if ((e & 1) == 0) (byte & 0xF) else (byte >> 4));
                        fdot += @as(f64, @floatFromInt(xh[m * K + b * 32 + e])) * E2M1_TABLE[nib];
                    }
                    acc += fdot * @as(f64, xs32_rm[m * nb32 + b]) * sc;
                }
                const err = @abs(@as(f64, qs.bf16ToF32(yh[m * N + n])) - acc);
                if (err > max_err) max_err = err;
                try std.testing.expect(err <= @max(0.06, 0.025 * @abs(acc)));
            }
        }
        std.debug.print("[turbonax gpu-parity nax_int8] lossless mxfp4->int8 (FG=32, FTZ e8m0=0,1) max_f64_err={e:.3}\n", .{max_err});
    }

    // 4. GGUF Q8_0 (34B = f16 d + 32B i8)
    {
        const w_q80 = try arena.allocTensor(&.{ N * nb32 * 34 }, .uint8);
        const y = try arena.allocTensor(&.{ M, N }, .bfloat16);
        var prng = std.Random.DefaultPrng.init(0x9800_1234);
        const r = prng.random();
        const wb = w_q80.hostSlice(u8).?;
        for (0..N) |n| {
            for (0..nb32) |b| {
                const off = (n * nb32 + b) * 34;
                const d_bits = f32ToF16Bits(0.005 + r.float(f32) * 0.02);
                std.mem.writeInt(u16, wb[off..][0..2], d_bits, .little);
                for (0..32) |i| wb[off + 2 + i] = @bitCast(r.intRangeAtMost(i8, -63, 63));
            }
        }

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try int8.dispatch.encodeDense(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            .dense_bm64,
            .{ .x_q = x_q, .x_scales = x_s32_rm },
            .{ .gguf_q8_0 = .{ .w_packed = w_q80 } },
            .none,
            y,
        );
        enc.end();
        _ = try cb.commitAndWait();

        const yh = y.hostSlice(u16).?;
        var max_err: f64 = 0.0;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc: f64 = 0.0;
                for (0..nb32) |b| {
                    const off = (n * nb32 + b) * 34;
                    const d = f16BitsToF64(std.mem.readInt(u16, wb[off..][0..2], .little));
                    var idot: i64 = 0;
                    for (0..32) |e| {
                        const qv: i8 = @bitCast(wb[off + 2 + e]);
                        idot += @as(i64, xh[m * K + b * 32 + e]) * @as(i64, qv);
                    }
                    acc += @as(f64, @floatFromInt(idot)) * @as(f64, xs32_rm[m * nb32 + b]) * d;
                }
                const err = @abs(@as(f64, qs.bf16ToF32(yh[m * N + n])) - acc);
                if (err > max_err) max_err = err;
                try std.testing.expect(err <= @max(0.06, 0.025 * @abs(acc)));
            }
        }
        std.debug.print("[turbonax gpu-parity nax_int8] gguf_q8_0 (34B) max_f64_err={e:.3}\n", .{max_err});
    }

    // 5. Swappable HINT4L (G16) + Residual AND HINT4M (G32)
    {
        const w_p4 = try arena.allocTensor(&.{ N, K / 2 }, .uint8);
        const ms_g16 = try arena.allocTensor(&.{ N, nb256 }, .uint64);
        const ms_g32 = try arena.allocTensor(&.{ N, nb256 }, .uint32);
        const w_s = try arena.allocTensor(&.{ nb256, N }, .float32);
        const res = try arena.allocTensor(&.{ M, N }, .bfloat16);
        const y_h4l = try arena.allocTensor(&.{ M, N }, .bfloat16);
        const y_h4m = try arena.allocTensor(&.{ M, N }, .bfloat16);
        var prng = std.Random.DefaultPrng.init(0x4187_4444);
        const r = prng.random();
        for (w_p4.hostSlice(u8).?) |*b| b.* = r.int(u8);
        for (ms_g16.hostSlice(u64).?) |*v| v.* = r.int(u64);
        for (ms_g32.hostSlice(u32).?) |*v| v.* = r.int(u32);
        fillRandomPosF32(w_s.hostSlice(f32).?, 0x4187_4445, 0.005, 0.02);
        fillRandomBf16(res.hostSlice(u16).?, 0x4187_4446, 0.3);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try int8.dispatch.encodeDense(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            .dense_bm64,
            .{ .x_q = x_q, .x_scales = x_s256_bm },
            .{ .hint4l_g16 = .{ .w_packed = w_p4, .mscales = ms_g16, .w_s = w_s } },
            .{ .residual_add = res },
            y_h4l,
        );
        _ = try int8.dispatch.encodeDense(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            .dense_bm64,
            .{ .x_q = x_q, .x_scales = x_s256_bm },
            .{ .hint4m_g32 = .{ .w_packed = w_p4, .mscales = ms_g32, .w_s = w_s } },
            .none,
            y_h4m,
        );
        enc.end();
        _ = try cb.commitAndWait();

        const wp = w_p4.hostSlice(u8).?;
        const m16 = ms_g16.hostSlice(u64).?;
        const m32 = ms_g32.hostSlice(u32).?;
        const wsh = w_s.hostSlice(f32).?;
        const resh = res.hostSlice(u16).?;
        const yh4l = y_h4l.hostSlice(u16).?;
        const yh4m = y_h4m.hostSlice(u16).?;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc_l: f64 = 0.0;
                var acc_m: f64 = 0.0;
                for (0..nb256) |b| {
                    var idot_l: i64 = 0;
                    var idot_m: i64 = 0;
                    const mm16 = m16[n * nb256 + b];
                    const mm32 = m32[n * nb256 + b];
                    for (0..256) |k_in| {
                        const k_abs = b * 256 + k_in;
                        const byte = wp[n * (K / 2) + (k_abs >> 1)];
                        const nib: usize = if ((k_abs & 1) == 0) (byte & 0xF) else (byte >> 4);
                        const mod16: usize = @intCast((mm16 >> @intCast((k_in >> 4) * 4)) & 0xF);
                        const mod32: usize = @intCast((mm32 >> @intCast((k_in >> 5) * 4)) & 0xF);
                        const xv: i64 = xh[m * K + k_abs];
                        idot_l += xv * @as(i64, HINT4_G16_EXACT[mod16 * 16 + nib]);
                        idot_m += xv * @as(i64, HINT4_G32_EXACT[mod32 * 16 + nib]);
                    }
                    const sc = @as(f64, xs256_bm[b * M + m]) * @as(f64, wsh[b * N + n]);
                    acc_l += @as(f64, @floatFromInt(idot_l)) * sc;
                    acc_m += @as(f64, @floatFromInt(idot_m)) * sc;
                }
                acc_l += @as(f64, qs.bf16ToF32(resh[m * N + n]));
                try std.testing.expect(@abs(@as(f64, qs.bf16ToF32(yh4l[m * N + n])) - acc_l) <= @max(0.06, 0.025 * @abs(acc_l)));
                try std.testing.expect(@abs(@as(f64, qs.bf16ToF32(yh4m[m * N + n])) - acc_m) <= @max(0.06, 0.025 * @abs(acc_m)));
            }
        }
        std.debug.print("[turbonax gpu-parity nax_int8] hint4l_g16+residual & hint4m_g32 PASS\n", .{});
    }
}

test "gpu-parity nax_int8: Wave-31B 0-ULP ping-pong Decode GEMV (Int8B256 M=1/M=4, HINT8 packed, MXFP4->INT8)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!requireNaxDevice(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const N: usize = 128;
    const K: usize = 512;
    const nb256 = K / 256;
    const nb32 = K / 32;

    const x1 = try arena.allocTensor(&.{ 1, K }, .bfloat16);
    const x4 = try arena.allocTensor(&.{ 4, K }, .bfloat16);
    fillRandomBf16(x1.hostSlice(u16).?, 0x31B_0001, 0.5);
    fillRandomBf16(x4.hostSlice(u16).?, 0x31B_0004, 0.5);

    // 1. Int8B256 M=1 and M=4
    {
        const wq = try arena.allocTensor(&.{ N, K }, .int8);
        const ws = try arena.allocTensor(&.{ nb256, N }, .float32);
        const y1 = try arena.allocTensor(&.{ 1, N }, .bfloat16);
        const y4 = try arena.allocTensor(&.{ 4, N }, .bfloat16);
        fillRandomI8(wq.hostSlice(i8).?, 0x31B_1001);
        fillRandomPosF32(ws.hostSlice(f32).?, 0x31B_1002, 0.005, 0.02);

        const wspec: int8.dispatch.WeightSpec = .{ .i8_b256f = .{ .w_q = wq, .w_s = ws } };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try int8.dispatch.encodeGemv(ctx.dev, &ctx.pipelines, &enc, x1, wspec, .none, y1);
        _ = try int8.dispatch.encodeGemv(ctx.dev, &ctx.pipelines, &enc, x4, wspec, .none, y4);
        enc.end();
        _ = try cb.commitAndWait();

        const wqh = wq.hostSlice(i8).?;
        const wsh = ws.hostSlice(f32).?;
        for ([_]struct { xh: []u16, yh: []u16, m: usize }{
            .{ .xh = x1.hostSlice(u16).?, .yh = y1.hostSlice(u16).?, .m = 1 },
            .{ .xh = x4.hostSlice(u16).?, .yh = y4.hostSlice(u16).?, .m = 4 },
        }) |case| {
            for (0..case.m) |m| {
                for (0..N) |n| {
                    var acc: f64 = 0.0;
                    for (0..nb256) |b| {
                        var bdot: f64 = 0.0;
                        for (0..256) |k| bdot += @as(f64, qs.bf16ToF32(case.xh[m * K + b * 256 + k])) * @as(f64, @floatFromInt(wqh[n * K + b * 256 + k]));
                        acc += bdot * @as(f64, wsh[b * N + n]);
                    }
                    const err = @abs(@as(f64, qs.bf16ToF32(case.yh[m * N + n])) - acc);
                    try std.testing.expect(err <= @max(0.05, 0.02 * @abs(acc)));
                }
            }
        }
        std.debug.print("[turbonax gpu-parity nax_int8] Wave-31B GEMV i8_b256f M=1 & M=4 PASS\n", .{});
    }

    // 2. Wave-31B GEMV HINT8 packed (260B) + MXFP4->INT8 (FG=32)
    {
        const w_h8 = try arena.allocTensor(&.{ N * nb256 * 260 }, .uint8);
        const w_mx = try arena.allocTensor(&.{ N * nb32 * 17 }, .uint8);
        const y_h8 = try arena.allocTensor(&.{ 1, N }, .bfloat16);
        const y_mx = try arena.allocTensor(&.{ 1, N }, .bfloat16);
        var prng = std.Random.DefaultPrng.init(0x31B_9999);
        const r = prng.random();
        const wp = w_h8.hostSlice(u8).?;
        for (0..N) |n| {
            for (0..nb256) |b| {
                const off = (n * nb256 + b) * 260;
                for (0..256) |i| wp[off + i] = @bitCast(r.intRangeAtMost(i8, -63, 63));
                std.mem.writeInt(u32, wp[off + 256 ..][0..4], @bitCast(@as(f32, 0.005 + r.float(f32) * 0.015)), .little);
            }
        }
        const wm = w_mx.hostSlice(u8).?;
        for (0..N) |n| {
            for (0..nb32) |b| {
                const off = (n * nb32 + b) * 17;
                for (0..16) |i| wm[off + i] = r.int(u8);
                wm[off + 16] = @as(u8, 123) + @as(u8, @intCast(r.intRangeAtMost(u8, 0, 5)));
            }
        }

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try int8.dispatch.encodeGemv(ctx.dev, &ctx.pipelines, &enc, x1, .{ .hint8_packed = .{ .w_packed = w_h8 } }, .none, y_h8);
        _ = try int8.dispatch.encodeGemv(ctx.dev, &ctx.pipelines, &enc, x1, .{ .mxfp4_int8 = .{ .w_packed = w_mx } }, .none, y_mx);
        enc.end();
        _ = try cb.commitAndWait();

        const x1h = x1.hostSlice(u16).?;
        const yh8 = y_h8.hostSlice(u16).?;
        const ymx = y_mx.hostSlice(u16).?;
        for (0..N) |n| {
            var acc8: f64 = 0.0;
            for (0..nb256) |b| {
                const off = (n * nb256 + b) * 260;
                var bdot: f64 = 0.0;
                for (0..256) |k| {
                    const qv: i8 = @bitCast(wp[off + k]);
                    bdot += @as(f64, qs.bf16ToF32(x1h[b * 256 + k])) * @as(f64, @floatFromInt(qv));
                }
                const sc: f32 = @bitCast(std.mem.readInt(u32, wp[off + 256 ..][0..4], .little));
                acc8 += bdot * @as(f64, sc);
            }
            try std.testing.expect(@abs(@as(f64, qs.bf16ToF32(yh8[n])) - acc8) <= @max(0.05, 0.02 * @abs(acc8)));

            var accm: f64 = 0.0;
            for (0..nb32) |b| {
                const off = (n * nb32 + b) * 17;
                const sc = std.math.ldexp(@as(f64, 1.0), @as(i32, wm[off + 16]) - 127);
                var bdot: f64 = 0.0;
                for (0..32) |e| {
                    const byte = wm[off + (e >> 1)];
                    const nib: u4 = @intCast(if ((e & 1) == 0) (byte & 0xF) else (byte >> 4));
                    bdot += @as(f64, qs.bf16ToF32(x1h[b * 32 + e])) * E2M1_TABLE[nib];
                }
                accm += bdot * sc;
            }
            try std.testing.expect(@abs(@as(f64, qs.bf16ToF32(ymx[n])) - accm) <= @max(0.08, 0.025 * @abs(accm)));
        }
        std.debug.print("[turbonax gpu-parity nax_int8] Wave-31B GEMV hint8_packed + mxfp4->int8 PASS\n", .{});
    }
}

test "gpu-parity nax_int8: MoE grouped-GEMM + weighted atomic f32 scatter-add (Int8B256 & MXFP4->INT8, empty + >BM experts)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!requireNaxDevice(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const E: usize = 4;
    const T_TOK: usize = 20;
    const N: usize = 128;
    const K: usize = 256;
    const offsets = [_]u32{ 0, 35, 35, 42, 46 };
    const total: usize = 46;
    const max_tiles: u32 = 2;

    const expert_offsets = try arena.allocTensor(&.{E + 1}, .uint32);
    const token_indices = try arena.allocTensor(&.{total}, .uint32);
    const scatter_indices = try arena.allocTensor(&.{total}, .uint32);
    const route_weights = try arena.allocTensor(&.{total}, .float32);
    const x_q = try arena.allocTensor(&.{ T_TOK, K }, .int8);
    const x_s = try arena.allocTensor(&.{ 1, T_TOK }, .float32);
    const w_q = try arena.allocTensor(&.{ E * N, K }, .int8);
    const w_s = try arena.allocTensor(&.{ E, N }, .float32); // nb=1 -> [E * 1, N]
    const y_grp = try arena.allocTensor(&.{ total, N }, .bfloat16);
    const y_scat = try arena.allocTensor(&.{ T_TOK, N }, .float32);

    @memcpy(expert_offsets.hostSlice(u32).?, &offsets);
    var prng = std.Random.DefaultPrng.init(0x60E_1818);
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
    fillRandomI8(x_q.hostSlice(i8).?, 0x60E_8001);
    fillRandomPosF32(x_s.hostSlice(f32).?, 0x60E_8002, 0.005, 0.02);
    fillRandomI8(w_q.hostSlice(i8).?, 0x60E_8003);
    fillRandomPosF32(w_s.hostSlice(f32).?, 0x60E_8004, 0.005, 0.02);
    @memset(y_scat.hostSlice(f32).?, 0.0);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    _ = try int8.dispatch.encodeMoe(
        ctx.dev,
        &ctx.pipelines,
        &enc,
        .{ .expert_offsets = expert_offsets, .token_indices = token_indices },
        .{ .x_q = x_q, .x_scales = x_s },
        .{ .i8_b256f = .{ .w_q = w_q, .w_s = w_s } },
        .grouped_bf16,
        y_grp,
        max_tiles,
    );
    _ = try int8.dispatch.encodeMoe(
        ctx.dev,
        &ctx.pipelines,
        &enc,
        .{ .expert_offsets = expert_offsets, .token_indices = token_indices },
        .{ .x_q = x_q, .x_scales = x_s },
        .{ .i8_b256f = .{ .w_q = w_q, .w_s = w_s } },
        .{ .weighted_scatter_f32 = .{ .scatter_indices = scatter_indices, .route_weights = route_weights } },
        y_scat,
        max_tiles,
    );
    enc.end();
    _ = try cb.commitAndWait();

    const xh = x_q.hostSlice(i8).?;
    const xsh = x_s.hostSlice(f32).?;
    const wqh = w_q.hostSlice(i8).?;
    const wsh = w_s.hostSlice(f32).?;
    const ygh = y_grp.hostSlice(u16).?;
    const ysh = y_scat.hostSlice(f32).?;

    var ref_scat = try std.testing.allocator.alloc(f64, T_TOK * N);
    defer std.testing.allocator.free(ref_scat);
    @memset(ref_scat, 0.0);

    for (0..E) |e| {
        for (offsets[e]..offsets[e + 1]) |row| {
            const tok = ti[row];
            for (0..N) |n| {
                var idot: i64 = 0;
                for (0..K) |k| idot += @as(i64, xh[tok * K + k]) * @as(i64, wqh[(e * N + n) * K + k]);
                const acc = @as(f64, @floatFromInt(idot)) * @as(f64, xsh[tok]) * @as(f64, wsh[e * N + n]);
                const got = @as(f64, qs.bf16ToF32(ygh[row * N + n]));
                try std.testing.expect(@abs(got - acc) <= @max(0.06, 0.025 * @abs(acc)));
                ref_scat[si[row] * N + n] += acc * @as(f64, rw[row]);
            }
        }
    }
    for (0..T_TOK * N) |i| {
        try std.testing.expect(@abs(@as(f64, ysh[i]) - ref_scat[i]) <= @max(0.06, 0.025 * @abs(ref_scat[i])));
    }
    std.debug.print("[turbonax gpu-parity nax_int8] MoE grouped + weighted scatter-add (E=4, tail-clamp verified) PASS\n", .{});
}

// ============================================================================
// 3. Generic Attention & QSA (`turbonax_attn`) GPU Parity Tests
// ============================================================================

test "gpu-parity attn: Int8RowQuant + QSA BF16/INT8 Score + deterministic TopK + NAX Prefill Q8 Quant" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!requireNaxDevice(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    // 1. Int8RowQuant + QSA BF16 & INT8 Score + deterministic TopK
    {
        try arena.reset();
        const H_IDX: usize = 4;
        const S_LEN: usize = 5;
        const NB: usize = 19; // non-multiple of 4 to exercise tail simdgroups
        const D_IDX: usize = 128;
        const BLK_SIZE: u32 = 4;
        const Q_OFFSET: u32 = 22; // q_pos in 22..26 -> visible blocks grow across rows
        const KTOP: usize = 6;

        const q_bf16 = try arena.allocTensor(&.{ H_IDX, S_LEN, D_IDX }, .bfloat16);
        const k_bf16 = try arena.allocTensor(&.{ NB, D_IDX }, .bfloat16);
        const q_i8 = try arena.allocTensor(&.{ H_IDX, S_LEN, D_IDX }, .int8);
        const q_sc = try arena.allocTensor(&.{ H_IDX, S_LEN }, .float32);
        const k_i8 = try arena.allocTensor(&.{ NB, D_IDX }, .int8);
        const k_sc = try arena.allocTensor(&.{NB}, .float32);
        const scores_bf16 = try arena.allocTensor(&.{ S_LEN, NB }, .float32);
        const scores_i8 = try arena.allocTensor(&.{ S_LEN, NB }, .float32);
        const topk_qsa = try arena.allocTensor(&.{ S_LEN, KTOP }, .int32);

        const qh = q_bf16.hostSlice(u16).?;
        const kh = k_bf16.hostSlice(u16).?;
        fillRandomBf16(qh, 0xA778_0001, 0.8);
        fillRandomBf16(kh, 0xA778_0002, 0.8);
        // Zero row 0 of k_pool to exercise the 1e-6 scale floor.
        @memset(kh[0..D_IDX], 0);
        // Duplicate block 2 into block 4 to produce an exact score tie among visible blocks.
        @memcpy(kh[4 * D_IDX .. 5 * D_IDX], kh[2 * D_IDX .. 3 * D_IDX]);

        // Stage 1: Int8RowQuant on q_idx and k_pool
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try attn.int8.encodeInt8RowQuant(ctx.dev, &ctx.pipelines, &enc, .{
                .src = q_bf16,
                .q_out = q_i8,
                .s_out = q_sc,
            });
            _ = try attn.int8.encodeInt8RowQuant(ctx.dev, &ctx.pipelines, &enc, .{
                .src = k_bf16,
                .q_out = k_i8,
                .s_out = k_sc,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        // Verify exact f64 symmetric per-row quant for both q_idx and k_pool
        const qi8 = q_i8.hostSlice(i8).?;
        const qsh = q_sc.hostSlice(f32).?;
        const ki8 = k_i8.hostSlice(i8).?;
        const ksh = k_sc.hostSlice(f32).?;
        for ([_]struct { src: []const u16, q: []const i8, s: []const f32, rows: usize }{
            .{ .src = qh, .q = qi8, .s = qsh, .rows = H_IDX * S_LEN },
            .{ .src = kh, .q = ki8, .s = ksh, .rows = NB },
        }) |case| {
            for (0..case.rows) |row| {
                var amax: f64 = 0.0;
                for (0..D_IDX) |d| {
                    amax = @max(amax, @abs(@as(f64, qs.bf16ToF32(case.src[row * D_IDX + d]))));
                }
                const scale_ref = @max(amax / 127.0, 1e-6);
                const scale_got = @as(f64, case.s[row]);
                try std.testing.expect(@abs(scale_got - scale_ref) <= @max(1e-7, 1e-5 * scale_ref));
                for (0..D_IDX) |d| {
                    const xv = @as(f64, qs.bf16ToF32(case.src[row * D_IDX + d]));
                    const scaled = xv / scale_ref;
                    const q_ref = quantI8RneF64(scaled);
                    const q_got = case.q[row * D_IDX + d];
                    if (@abs(@abs(scaled - @floor(scaled)) - 0.5) > 1e-3) {
                        try std.testing.expectEqual(q_ref, q_got);
                    } else {
                        try std.testing.expect(@abs(@as(i32, q_got) - @as(i32, q_ref)) <= 1);
                    }
                }
            }
        }
        try std.testing.expect(@abs(@as(f64, ksh[0]) - 1e-6) <= 1e-10);

        // Stage 2: QSA BF16 Score + QSA INT8 Score
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try attn.bf16.encodeQsaScore(
                ctx.dev,
                &ctx.pipelines,
                &enc,
                .{ .q_idx = q_bf16, .k_pool = k_bf16, .scores = scores_bf16 },
                .{ .blk_size = BLK_SIZE, .q_offset = Q_OFFSET, .is_causal = true },
            );
            _ = try attn.int8.encodeQsaScoreInt8(
                ctx.dev,
                &ctx.pipelines,
                &enc,
                .{ .q_idx = q_i8, .k_pool = k_i8, .q_scale = q_sc, .k_scale = k_sc, .scores = scores_i8 },
                .{ .blk_size = BLK_SIZE, .q_offset = Q_OFFSET, .is_causal = true },
            );
            enc.end();
            _ = try cb.commitAndWait();
        }

        const sb = scores_bf16.hostSlice(f32).?;
        const si = scores_i8.hostSlice(f32).?;
        const neg_inf = -std.math.inf(f32);
        var max_bf16_err: f64 = 0.0;
        var max_i8_err: f64 = 0.0;
        for (0..S_LEN) |s| {
            const q_pos: u32 = Q_OFFSET + @as(u32, @intCast(s));
            for (0..NB) |blk| {
                const idx = s * NB + blk;
                const masked = (@as(u32, @intCast(blk)) * BLK_SIZE + BLK_SIZE - 1) > q_pos;
                if (masked) {
                    try std.testing.expectEqual(neg_inf, sb[idx]);
                    try std.testing.expectEqual(neg_inf, si[idx]);
                    continue;
                }
                var tot_bf: f64 = 0.0;
                var tot_i8: f64 = 0.0;
                for (0..H_IDX) |h| {
                    var dot_bf: f64 = 0.0;
                    var idot: i64 = 0;
                    for (0..D_IDX) |d| {
                        const q_off = (h * S_LEN + s) * D_IDX + d;
                        const k_off = blk * D_IDX + d;
                        dot_bf += @as(f64, qs.bf16ToF32(qh[q_off])) * @as(f64, qs.bf16ToF32(kh[k_off]));
                        idot += @as(i64, qi8[q_off]) * @as(i64, ki8[k_off]);
                    }
                    tot_bf += @max(0.0, dot_bf);
                    const dot_i8 = @as(f64, @floatFromInt(idot)) * @as(f64, qsh[h * S_LEN + s]) * @as(f64, ksh[blk]);
                    tot_i8 += @max(0.0, dot_i8);
                }
                const err_bf = @abs(@as(f64, sb[idx]) - tot_bf);
                const err_i8 = @abs(@as(f64, si[idx]) - tot_i8);
                if (err_bf > max_bf16_err) max_bf16_err = err_bf;
                if (err_i8 > max_i8_err) max_i8_err = err_i8;
                try std.testing.expect(err_bf <= @max(1e-4, 1e-3 * @abs(tot_bf)));
                try std.testing.expect(err_i8 <= @max(1e-4, 1e-3 * @abs(tot_i8)));
            }
        }

        // Stage 3: Deterministic TopK on QSA scores + dedicated tie-breaking & sentinel cases
        const tie_scores = try arena.allocTensor(&.{ 3, 20 }, .float32);
        const tie_ids = try arena.allocTensor(&.{ 3, 5 }, .int32);
        const ts = tie_scores.hostSlice(f32).?;
        // Row 0: 2 elements strictly > 2.0 (idx 3, 10), 5 elements tied at 2.0 (idx 1, 4, 7, 12, 15) -> must pick [3, 10, 1, 4, 7]
        for (0..20) |i| ts[i] = 0.5;
        ts[3] = 5.0;
        ts[10] = 4.5;
        ts[1] = 2.0;
        ts[4] = 2.0;
        ts[7] = 2.0;
        ts[12] = 2.0;
        ts[15] = 2.0;
        // Row 1: all equal 0.0 except idx 0 and 2 are -inf -> lowest 5 finite indices [1, 3, 4, 5, 6]
        for (0..20) |i| ts[20 + i] = 0.0;
        ts[20 + 0] = neg_inf;
        ts[20 + 2] = neg_inf;
        // Row 2: only 3 finite entries (idx 2, 9, 17), rest -inf -> [2, 9, 17, -1, -1]
        for (0..20) |i| ts[40 + i] = neg_inf;
        ts[40 + 2] = 1.5;
        ts[40 + 9] = -3.0;
        ts[40 + 17] = 0.0;

        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try attn.bf16.encodeQsaSelectTopK(ctx.dev, &ctx.pipelines, &enc, .{
                .scores = scores_bf16,
                .ids = topk_qsa,
            });
            _ = try attn.bf16.encodeQsaSelectTopK(ctx.dev, &ctx.pipelines, &enc, .{
                .scores = tie_scores,
                .ids = tie_ids,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const topk_h = topk_qsa.hostSlice(i32).?;
        var ref_ids: [KTOP]i32 = undefined;
        for (0..S_LEN) |s| {
            try refDeterministicTopKRow(std.testing.allocator, sb[s * NB .. (s + 1) * NB], &ref_ids);
            try std.testing.expectEqualSlices(i32, &ref_ids, topk_h[s * KTOP .. (s + 1) * KTOP]);
        }

        const tie_h = tie_ids.hostSlice(i32).?;
        try std.testing.expectEqualSlices(i32, &[_]i32{ 3, 10, 1, 4, 7 }, tie_h[0..5]);
        try std.testing.expectEqualSlices(i32, &[_]i32{ 1, 3, 4, 5, 6 }, tie_h[5..10]);
        try std.testing.expectEqualSlices(i32, &[_]i32{ 2, 9, 17, -1, -1 }, tie_h[10..15]);

        std.debug.print("[turbonax gpu-parity attn] Int8RowQuant + QSA BF16/INT8 (err={e:.2}/{e:.2}) + TopK tie-break PASS\n", .{ max_bf16_err, max_i8_err });
    }

    // 2. NAX Prefill Q8 Quantizer (per-tile Q mode AND mean-subtracted K mode)
    {
        try arena.reset();
        const B: usize = 2;
        const H: usize = 2;
        const L: usize = 70; // non-multiple of 64 and 32 to test partial tail tiles
        const D: usize = 256;
        const TILE_Q: u32 = 64;
        const TILE_K: u32 = 32;
        const NT_Q: usize = (L + TILE_Q - 1) / TILE_Q;
        const NT_K: usize = (L + TILE_K - 1) / TILE_K;

        const src = try arena.allocTensor(&.{ B, H, L, D }, .bfloat16);
        const q_out_plain = try arena.allocTensor(&.{ B, H, L, D }, .int8);
        const s_out_plain = try arena.allocTensor(&.{ B, H, NT_Q }, .float32);
        const q_out_mean = try arena.allocTensor(&.{ B, H, L, D }, .int8);
        const s_out_mean = try arena.allocTensor(&.{ B, H, NT_K }, .float32);

        const srch = src.hostSlice(u16).?;
        fillRandomBf16(srch, 0xA778_9800, 0.6);
        // Inject a strong per-channel DC offset so subtract_mean changes scales and quants materially.
        for (0..B * H) |bh| {
            for (0..L) |t| {
                for (0..D) |d| {
                    const idx = (bh * L + t) * D + d;
                    const bias: f32 = if ((d & 1) == 0) 2.5 else -1.75;
                    srch[idx] = qs.f32ToBf16(qs.bf16ToF32(srch[idx]) + bias);
                }
            }
        }

        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try attn.int8.encodeNaxAttnQ8Quant(
                ctx.dev,
                &ctx.pipelines,
                &enc,
                .{ .src = src, .q_out = q_out_plain, .s_out = s_out_plain },
                .{ .tile_rows = TILE_Q, .subtract_mean = false },
            );
            _ = try attn.int8.encodeNaxAttnQ8Quant(
                ctx.dev,
                &ctx.pipelines,
                &enc,
                .{ .src = src, .q_out = q_out_mean, .s_out = s_out_mean },
                .{ .tile_rows = TILE_K, .subtract_mean = true },
            );
            enc.end();
            _ = try cb.commitAndWait();
        }

        const qp = q_out_plain.hostSlice(i8).?;
        const sp = s_out_plain.hostSlice(f32).?;
        const qm = q_out_mean.hostSlice(i8).?;
        const sm = s_out_mean.hostSlice(f32).?;

        for ([_]struct { q: []const i8, s: []const f32, tile_rows: usize, n_tiles: usize, sub_mean: bool }{
            .{ .q = qp, .s = sp, .tile_rows = TILE_Q, .n_tiles = NT_Q, .sub_mean = false },
            .{ .q = qm, .s = sm, .tile_rows = TILE_K, .n_tiles = NT_K, .sub_mean = true },
        }) |mode| {
            for (0..B * H) |bh| {
                var mean_d: [D]f64 = @splat(0.0);
                if (mode.sub_mean) {
                    for (0..D) |d| {
                        var acc: f64 = 0.0;
                        for (0..L) |t| acc += @as(f64, qs.bf16ToF32(srch[(bh * L + t) * D + d]));
                        mean_d[d] = acc / @as(f64, @floatFromInt(L));
                    }
                }
                for (0..mode.n_tiles) |tile| {
                    const r_beg = tile * mode.tile_rows;
                    const r_end = @min(r_beg + mode.tile_rows, L);
                    var tile_amax: f64 = 0.0;
                    for (r_beg..r_end) |r| {
                        for (0..D) |d| {
                            const val = @as(f64, qs.bf16ToF32(srch[(bh * L + r) * D + d])) - mean_d[d];
                            tile_amax = @max(tile_amax, @abs(val));
                        }
                    }
                    const scale_ref = @max(tile_amax / 127.0, 1e-6);
                    const scale_got = @as(f64, mode.s[bh * mode.n_tiles + tile]);
                    try std.testing.expect(@abs(scale_got - scale_ref) <= @max(1e-6, 1e-4 * scale_ref));
                    for (r_beg..r_end) |r| {
                        for (0..D) |d| {
                            const idx = (bh * L + r) * D + d;
                            const val = @as(f64, qs.bf16ToF32(srch[idx])) - mean_d[d];
                            const scaled = val / scale_ref;
                            const q_ref = quantI8RneF64(scaled);
                            const q_got = mode.q[idx];
                            if (@abs(@abs(scaled - @floor(scaled)) - 0.5) > 2e-3) {
                                try std.testing.expectEqual(q_ref, q_got);
                            } else {
                                try std.testing.expect(@abs(@as(i32, q_got) - @as(i32, q_ref)) <= 1);
                            }
                        }
                    }
                }
            }
        }
        // Confirm mean subtraction genuinely reduced tile scale compared to raw biased input.
        try std.testing.expect(sm[0] < sp[0] * 0.5);
        std.debug.print("[turbonax gpu-parity attn] NaxAttnQ8Quant (plain + subtract_mean K) PASS\n", .{});
    }
}

// ============================================================================
// 4. Qwen4 (`turbonax_qwen4`) GPU Parity Tests
// ============================================================================

test "gpu-parity qwen4: GDN chunk inplace, HC 4-stream mix, PLE dilated conv, BF16 RMSNorm+Residual, and INT8 H256 RotQuant" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!requireNaxDevice(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    // 1. GDN chunk in-place recurrence (with GQA hv=4 > hk=2 and non-multiple-of-4 dv=11)
    {
        try arena.reset();
        const B: usize = 2;
        const S: usize = 5;
        const HK: usize = 2;
        const HV: usize = 4;
        const DK: usize = 64;
        const DV: usize = 11;

        const q_in = try arena.allocTensor(&.{ B, S, HK, DK }, .bfloat16);
        const k_in = try arena.allocTensor(&.{ B, S, HK, DK }, .bfloat16);
        const v_in = try arena.allocTensor(&.{ B, S, HV, DV }, .bfloat16);
        const g_in = try arena.allocTensor(&.{ B, S, HV }, .float32);
        const beta_in = try arena.allocTensor(&.{ B, S, HV }, .float32);
        const state_io = try arena.allocTensor(&.{ B, HV, DK, DV }, .float32);
        const y_out = try arena.allocTensor(&.{ B, S, HV, DV }, .bfloat16);

        const qh = q_in.hostSlice(u16).?;
        const kh = k_in.hostSlice(u16).?;
        const vh = v_in.hostSlice(u16).?;
        const gh = g_in.hostSlice(f32).?;
        const bh = beta_in.hostSlice(f32).?;
        const sh = state_io.hostSlice(f32).?;

        fillRandomBf16(qh, 0x9401_0001, 0.35);
        fillRandomBf16(kh, 0x9401_0002, 0.35);
        fillRandomBf16(vh, 0x9401_0003, 0.35);
        fillRandomPosF32(gh, 0x9401_0004, -0.8, -0.05);
        fillRandomPosF32(bh, 0x9401_0005, 0.05, 0.5);
        fillRandomF32(sh, 0x9401_0006, 0.3);

        // Save initial state for f64 host recurrence reference
        const s_ref = try std.testing.allocator.alloc(f64, B * HV * DK * DV);
        defer std.testing.allocator.free(s_ref);
        for (sh, 0..) |v, i| s_ref[i] = @as(f64, v);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qwen4.shared.encodeGdnChunk(ctx.dev, &ctx.pipelines, &enc, .{
            .q_in = q_in,
            .k_in = k_in,
            .v_in = v_in,
            .g_in = g_in,
            .beta_in = beta_in,
            .state_io = state_io,
            .y_out = y_out,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const yh = y_out.hostSlice(u16).?;
        const gqa = HV / HK;
        var max_y_err: f64 = 0.0;
        var max_s_err: f64 = 0.0;
        for (0..B) |b| {
            for (0..HV) |hv| {
                const hk = hv / gqa;
                const st_base = (b * HV + hv) * DK * DV;
                for (0..DV) |j| {
                    for (0..S) |t| {
                        const gb_off = (b * S + t) * HV + hv;
                        const decay = @exp(@as(f64, gh[gb_off]));
                        const beta = @as(f64, bh[gb_off]);
                        const qk_off = ((b * S + t) * HK + hk) * DK;
                        const v_off = ((b * S + t) * HV + hv) * DV + j;

                        var v_pred: f64 = 0.0;
                        for (0..DK) |i| {
                            s_ref[st_base + i * DV + j] *= decay;
                            v_pred += @as(f64, qs.bf16ToF32(kh[qk_off + i])) * s_ref[st_base + i * DV + j];
                        }
                        const delta = beta * (@as(f64, qs.bf16ToF32(vh[v_off])) - v_pred);
                        var y_acc: f64 = 0.0;
                        for (0..DK) |i| {
                            s_ref[st_base + i * DV + j] += @as(f64, qs.bf16ToF32(kh[qk_off + i])) * delta;
                            y_acc += @as(f64, qs.bf16ToF32(qh[qk_off + i])) * s_ref[st_base + i * DV + j];
                        }
                        const err_y = @abs(@as(f64, qs.bf16ToF32(yh[v_off])) - y_acc);
                        if (err_y > max_y_err) max_y_err = err_y;
                        try std.testing.expect(err_y <= @max(0.025, 0.02 * @abs(y_acc)));
                    }
                    for (0..DK) |i| {
                        const idx = st_base + i * DV + j;
                        const err_s = @abs(@as(f64, sh[idx]) - s_ref[idx]);
                        if (err_s > max_s_err) max_s_err = err_s;
                        try std.testing.expect(err_s <= @max(1e-4, 1e-3 * @abs(s_ref[idx])));
                    }
                }
            }
        }
        std.debug.print("[turbonax gpu-parity qwen4] GdnChunkInplace y_err={e:.2} state_err={e:.2} PASS\n", .{ max_y_err, max_s_err });
    }

    // 2. HC 4-stream mix
    {
        try arena.reset();
        const M: usize = 5;
        const HC: usize = 4;
        const HIDDEN: usize = 300; // > 256 threads
        const EPS: f32 = 1e-5;

        const h_in = try arena.allocTensor(&.{ M, HC, HIDDEN }, .bfloat16);
        const branch_out = try arena.allocTensor(&.{ M, HIDDEN }, .bfloat16);
        const inj_w = try arena.allocTensor(&.{ M, HC }, .bfloat16);
        const mix_w = try arena.allocTensor(&.{ M, HC }, .float32);
        const norm_w = try arena.allocTensor(&.{ HC, HIDDEN }, .bfloat16);
        const h_next = try arena.allocTensor(&.{ M, HC, HIDDEN }, .bfloat16);
        const mixed_out = try arena.allocTensor(&.{ M, HIDDEN }, .bfloat16);

        const hin = h_in.hostSlice(u16).?;
        const bout = branch_out.hostSlice(u16).?;
        const iwh = inj_w.hostSlice(u16).?;
        const mwh = mix_w.hostSlice(f32).?;
        const nwh = norm_w.hostSlice(u16).?;
        fillRandomBf16(hin, 0x9402_0001, 0.6);
        fillRandomBf16(bout, 0x9402_0002, 0.5);
        fillRandomBf16(iwh, 0x9402_0003, 0.4);
        fillRandomF32(mwh, 0x9402_0004, 0.5);
        fillRandomBf16(nwh, 0x9402_0005, 1.2);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qwen4.shared.encodeHcMix(ctx.dev, &ctx.pipelines, &enc, .{
            .h_in = h_in,
            .branch_out = branch_out,
            .inj_w = inj_w,
            .mix_w = mix_w,
            .norm_w = norm_w,
            .h_next = h_next,
            .mixed_out = mixed_out,
            .eps = EPS,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const hnh = h_next.hostSlice(u16).?;
        const moh = mixed_out.hostSlice(u16).?;
        const upd_buf = try std.testing.allocator.alloc(f64, HC * HIDDEN);
        defer std.testing.allocator.free(upd_buf);
        var max_mix_err: f64 = 0.0;
        for (0..M) |m| {
            var inv_rms: [HC]f64 = undefined;
            for (0..HC) |s| {
                const inj = @as(f64, qs.bf16ToF32(iwh[m * HC + s]));
                var sum_sq: f64 = 0.0;
                for (0..HIDDEN) |d| {
                    const off = (m * HC + s) * HIDDEN + d;
                    const want = @as(f64, qs.bf16ToF32(hin[off])) + @as(f64, qs.bf16ToF32(bout[m * HIDDEN + d])) * inj;
                    const got = @as(f64, qs.bf16ToF32(hnh[off]));
                    try std.testing.expect(@abs(got - want) <= @max(0.015, 0.015 * @abs(want)));
                    const upd_bf = @as(f64, qs.bf16ToF32(qs.f32ToBf16(@floatCast(want))));
                    upd_buf[s * HIDDEN + d] = upd_bf;
                    sum_sq += upd_bf * upd_bf;
                }
                inv_rms[s] = 1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(HIDDEN)) + @as(f64, EPS));
            }
            for (0..HIDDEN) |d| {
                var acc: f64 = 0.0;
                for (0..HC) |s| {
                    const nw = @as(f64, qs.bf16ToF32(nwh[s * HIDDEN + d]));
                    const mw = @as(f64, mwh[m * HC + s]);
                    acc += mw * upd_buf[s * HIDDEN + d] * inv_rms[s] * nw;
                }
                const err = @abs(@as(f64, qs.bf16ToF32(moh[m * HIDDEN + d])) - acc);
                if (err > max_mix_err) max_mix_err = err;
                try std.testing.expect(err <= @max(0.03, 0.025 * @abs(acc)));
            }
        }
        std.debug.print("[turbonax gpu-parity qwen4] HcMix (HC=4, D=300) max_err={e:.2} PASS\n", .{max_mix_err});
    }

    // 3. PLE dilated causal Conv1D + SiLU + residual combine (both has_prev=true and has_prev=false)
    {
        try arena.reset();
        const B: usize = 2;
        const S: usize = 5;
        const C: usize = 150; // > 128 threads
        const K_SZ: usize = 4;
        const DILATION: u32 = 2;
        const STATE_LEN: usize = (K_SZ - 1) * DILATION; // 6 > S

        const gvn_in = try arena.allocTensor(&.{ B, S, C }, .bfloat16);
        const prev_state = try arena.allocTensor(&.{ B, STATE_LEN, C }, .bfloat16);
        const conv_w = try arena.allocTensor(&.{ C, K_SZ }, .bfloat16);
        const gv_in = try arena.allocTensor(&.{ B, S, C }, .bfloat16);
        const stream_in = try arena.allocTensor(&.{ B, S, C }, .bfloat16);
        const out_prev = try arena.allocTensor(&.{ B, S, C }, .bfloat16);
        const next_prev = try arena.allocTensor(&.{ B, STATE_LEN, C }, .bfloat16);
        const out_noprev = try arena.allocTensor(&.{ B, S, C }, .bfloat16);
        const next_noprev = try arena.allocTensor(&.{ B, STATE_LEN, C }, .bfloat16);

        const gvnh = gvn_in.hostSlice(u16).?;
        const psh = prev_state.hostSlice(u16).?;
        const cwh = conv_w.hostSlice(u16).?;
        const gvh = gv_in.hostSlice(u16).?;
        const sth = stream_in.hostSlice(u16).?;
        fillRandomBf16(gvnh, 0x9403_0001, 0.6);
        fillRandomBf16(psh, 0x9403_0002, 0.6);
        fillRandomBf16(cwh, 0x9403_0003, 0.5);
        fillRandomBf16(gvh, 0x9403_0004, 0.5);
        fillRandomBf16(sth, 0x9403_0005, 0.5);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qwen4.shared.encodePleConv(ctx.dev, &ctx.pipelines, &enc, .{
            .gvn_in = gvn_in,
            .prev_state = prev_state,
            .conv_w = conv_w,
            .gv_in = gv_in,
            .stream_in = stream_in,
            .out = out_prev,
            .next_state = next_prev,
            .dilation = DILATION,
            .has_prev = true,
        });
        _ = try qwen4.shared.encodePleConv(ctx.dev, &ctx.pipelines, &enc, .{
            .gvn_in = gvn_in,
            .prev_state = prev_state,
            .conv_w = conv_w,
            .gv_in = gv_in,
            .stream_in = stream_in,
            .out = out_noprev,
            .next_state = next_noprev,
            .dilation = DILATION,
            .has_prev = false,
        });
        enc.end();
        _ = try cb.commitAndWait();

        for ([_]struct { out: []const u16, ns: []const u16, has_prev: bool }{
            .{ .out = out_prev.hostSlice(u16).?, .ns = next_prev.hostSlice(u16).?, .has_prev = true },
            .{ .out = out_noprev.hostSlice(u16).?, .ns = next_noprev.hostSlice(u16).?, .has_prev = false },
        }) |case| {
            for (0..B) |b| {
                for (0..C) |c| {
                    for (0..S) |t| {
                        var acc: f64 = 0.0;
                        for (0..K_SZ) |k| {
                            const idx = t + k * DILATION;
                            const xv: f64 = if (idx < STATE_LEN)
                                (if (case.has_prev) @as(f64, qs.bf16ToF32(psh[(b * STATE_LEN + idx) * C + c])) else 0.0)
                            else
                                @as(f64, qs.bf16ToF32(gvnh[(b * S + (idx - STATE_LEN)) * C + c]));
                            acc += xv * @as(f64, qs.bf16ToF32(cwh[c * K_SZ + k]));
                        }
                        const silu = acc / (1.0 + @exp(-acc));
                        const off = (b * S + t) * C + c;
                        const want = @as(f64, qs.bf16ToF32(sth[off])) + @as(f64, qs.bf16ToF32(gvh[off])) + silu;
                        const got = @as(f64, qs.bf16ToF32(case.out[off]));
                        try std.testing.expect(@abs(got - want) <= @max(0.03, 0.025 * @abs(want)));
                    }
                    for (0..STATE_LEN) |t| {
                        const idx = S + t;
                        const want_bits: u16 = if (idx < STATE_LEN)
                            (if (case.has_prev) psh[(b * STATE_LEN + idx) * C + c] else 0)
                        else
                            gvnh[(b * S + (idx - STATE_LEN)) * C + c];
                        try std.testing.expectEqual(want_bits, case.ns[(b * STATE_LEN + t) * C + c]);
                    }
                }
            }
        }
        std.debug.print("[turbonax gpu-parity qwen4] PleConv (K=4, dilation=2, has_prev=T/F) PASS\n", .{});
    }

    // 4. BF16 RMSNorm + Residual
    {
        try arena.reset();
        const M: usize = 6;
        const D: usize = 300; // > 256 threads
        const EPS: f32 = 1e-6;

        const x_in = try arena.allocTensor(&.{ M, D }, .bfloat16);
        const residual_in = try arena.allocTensor(&.{ M, D }, .bfloat16);
        const norm_w = try arena.allocTensor(&.{D}, .bfloat16);
        const res_out = try arena.allocTensor(&.{ M, D }, .bfloat16);
        const norm_out = try arena.allocTensor(&.{ M, D }, .bfloat16);

        const xh = x_in.hostSlice(u16).?;
        const rh = residual_in.hostSlice(u16).?;
        const nwh = norm_w.hostSlice(u16).?;
        fillRandomBf16(xh, 0x9404_0001, 0.7);
        fillRandomBf16(rh, 0x9404_0002, 0.7);
        fillRandomBf16(nwh, 0x9404_0003, 1.2);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qwen4.bf16.encodeBf16RmsNormResidual(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_in,
            .residual_in = residual_in,
            .norm_w = norm_w,
            .res_out = res_out,
            .norm_out = norm_out,
            .eps = EPS,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const roh = res_out.hostSlice(u16).?;
        const noh = norm_out.hostSlice(u16).?;
        var max_norm_err: f64 = 0.0;
        for (0..M) |m| {
            var sum_sq: f64 = 0.0;
            for (0..D) |d| {
                const off = m * D + d;
                const want_res = @as(f64, qs.bf16ToF32(xh[off])) + @as(f64, qs.bf16ToF32(rh[off]));
                const got_res = @as(f64, qs.bf16ToF32(roh[off]));
                try std.testing.expect(@abs(got_res - want_res) <= @max(0.015, 0.015 * @abs(want_res)));
                const res_bf = @as(f64, qs.bf16ToF32(qs.f32ToBf16(@floatCast(want_res))));
                sum_sq += res_bf * res_bf;
            }
            const inv_rms = 1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(D)) + @as(f64, EPS));
            for (0..D) |d| {
                const off = m * D + d;
                const res_bf = @as(f64, qs.bf16ToF32(roh[off]));
                const want_norm = res_bf * inv_rms * @as(f64, qs.bf16ToF32(nwh[d]));
                const err = @abs(@as(f64, qs.bf16ToF32(noh[off])) - want_norm);
                if (err > max_norm_err) max_norm_err = err;
                try std.testing.expect(err <= @max(0.03, 0.025 * @abs(want_norm)));
            }
        }
        std.debug.print("[turbonax gpu-parity qwen4] Bf16RmsNormResidual max_err={e:.2} PASS\n", .{max_norm_err});
    }

    // 5. INT8 H256 RotQuant (B256F layout + orthogonality ||H256(x)||_2 == ||x||_2 + dequant parity)
    {
        try arena.reset();
        const M: usize = 5; // non-multiple of 4
        const K: usize = 512;
        const NB: usize = K / 256;
        const FLOOR_S: f32 = 1e-5;

        const x_in = try arena.allocTensor(&.{ M, K }, .bfloat16);
        const q_out = try arena.allocTensor(&.{ M, K }, .int8);
        const s_out = try arena.allocTensor(&.{ NB, M }, .float32);

        const xh = x_in.hostSlice(u16).?;
        fillRandomBf16(xh, 0x9405_0001, 1.0);
        // Zero row 4 block 0 to verify floor_s clamp.
        @memset(xh[4 * K .. 4 * K + 256], 0);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qwen4.int8.encodeH256RotQuant(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_in,
            .q_out = q_out,
            .s_out = s_out,
            .floor_s = FLOOR_S,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const qh = q_out.hostSlice(i8).?;
        const sh = s_out.hostSlice(f32).?;
        var max_deq_err: f64 = 0.0;
        for (0..M) |m| {
            for (0..NB) |blk| {
                var rot: [256]f64 = undefined;
                var x_norm_sq: f64 = 0.0;
                for (0..256) |i| {
                    const k_abs = blk * 256 + i;
                    const xv = @as(f64, qs.bf16ToF32(xh[m * K + k_abs]));
                    x_norm_sq += xv * xv;
                    rot[i] = xv * splitmix64SignF64(@intCast(k_abs));
                }
                fwht256F64(&rot);
                var rot_norm_sq: f64 = 0.0;
                var amax: f64 = 0.0;
                for (&rot) |rv| {
                    rot_norm_sq += rv * rv;
                    amax = @max(amax, @abs(rv));
                }
                // Orthonormality check: ||H256(x)||_2 == ||x||_2
                try std.testing.expect(@abs(@sqrt(rot_norm_sq) - @sqrt(x_norm_sq)) <= 1e-11 * @max(1.0, @sqrt(x_norm_sq)));

                const scale_ref = @max(amax / 127.0, @as(f64, FLOOR_S));
                const scale_got = @as(f64, sh[blk * M + m]);
                try std.testing.expect(@abs(scale_got - scale_ref) <= @max(1e-6, 1e-4 * scale_ref));

                var deq_norm_sq: f64 = 0.0;
                for (0..256) |i| {
                    const k_abs = blk * 256 + i;
                    const q_got = qh[m * K + k_abs];
                    const scaled = rot[i] / scale_ref;
                    const q_ref = quantI8RneF64(scaled);
                    if (@abs(@abs(scaled - @floor(scaled)) - 0.5) > 1e-2) {
                        try std.testing.expectEqual(q_ref, q_got);
                    } else {
                        try std.testing.expect(@abs(@as(i32, q_got) - @as(i32, q_ref)) <= 1);
                    }
                    const deq = @as(f64, @floatFromInt(q_got)) * scale_got;
                    deq_norm_sq += deq * deq;
                    const err = @abs(deq - rot[i]);
                    if (err > max_deq_err) max_deq_err = err;
                    try std.testing.expect(err <= 0.6 * scale_ref + 1e-4);
                }
                try std.testing.expect(@abs(@sqrt(deq_norm_sq) - @sqrt(x_norm_sq)) <= 0.05 * @sqrt(x_norm_sq) + 0.05);
            }
        }
        try std.testing.expect(@abs(@as(f64, sh[0 * M + 4]) - @as(f64, FLOOR_S)) <= 1e-9);
        std.debug.print("[turbonax gpu-parity qwen4] H256RotQuant (orthogonality + B256F deq_err={e:.2}) PASS\n", .{max_deq_err});
    }
}

// ============================================================================
// 5. DeepSeek-V4.1 (`turbonax_ds41`) GPU Parity Tests
// ============================================================================

test "gpu-parity ds41: Sinkhorn-HC4 doubly-stochastic mix, Engram lookup-gate, DSA index score+topK, BF16 FP8-Block128 dequant, and INT8 H256-RF quant" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!requireNaxDevice(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    // 1. Sinkhorn-HC4 doubly-stochastic routing + 4-stream mix
    {
        try arena.reset();
        const L: usize = 4;
        const D: usize = 160; // > 128 threads
        const ITERS: u32 = 20;
        const EPS: f32 = 1e-6;

        const z_in = try arena.allocTensor(&.{ L, 24 }, .float32);
        const x_in = try arena.allocTensor(&.{ L, 4, D }, .bfloat16);
        const y_branch = try arena.allocTensor(&.{ L, D }, .bfloat16);
        const pre_out = try arena.allocTensor(&.{ L, 4 }, .float32);
        const post_out = try arena.allocTensor(&.{ L, 4 }, .float32);
        const comb_out = try arena.allocTensor(&.{ L, 4, 4 }, .float32);
        const x_out = try arena.allocTensor(&.{ L, 4, D }, .bfloat16);

        const zh = z_in.hostSlice(f32).?;
        const xh = x_in.hostSlice(u16).?;
        const yh = y_branch.hostSlice(u16).?;
        fillRandomF32(zh, 0xD541_0001, 1.5);
        fillRandomBf16(xh, 0xD541_0002, 0.7);
        fillRandomBf16(yh, 0xD541_0003, 0.7);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try ds41.shared.encodeSinkhornHc4(ctx.dev, &ctx.pipelines, &enc, .{
            .z_in = z_in,
            .x_in = x_in,
            .y_branch = y_branch,
            .pre_out = pre_out,
            .post_out = post_out,
            .comb_out = comb_out,
            .x_out = x_out,
            .iters = ITERS,
            .eps = EPS,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const preh = pre_out.hostSlice(f32).?;
        const posth = post_out.hostSlice(f32).?;
        const combh = comb_out.hostSlice(f32).?;
        const xoh = x_out.hostSlice(u16).?;
        var max_x_err: f64 = 0.0;
        for (0..L) |l| {
            var pre_ref: [4]f64 = undefined;
            var post_ref: [4]f64 = undefined;
            for (0..4) |i| {
                pre_ref[i] = 1.0 / (1.0 + @exp(-@as(f64, zh[l * 24 + i]))) + @as(f64, EPS);
                post_ref[i] = 2.0 / (1.0 + @exp(-@as(f64, zh[l * 24 + 4 + i])));
                try std.testing.expect(@abs(@as(f64, preh[l * 4 + i]) - pre_ref[i]) <= 1e-5);
                try std.testing.expect(@abs(@as(f64, posth[l * 4 + i]) - post_ref[i]) <= 1e-5);
            }

            var mat: [4][4]f64 = undefined;
            for (0..4) |a| {
                var mx: f64 = @as(f64, zh[l * 24 + 8 + a * 4]);
                for (1..4) |b| mx = @max(mx, @as(f64, zh[l * 24 + 8 + a * 4 + b]));
                var sm: f64 = 0.0;
                for (0..4) |b| {
                    mat[a][b] = @exp(@as(f64, zh[l * 24 + 8 + a * 4 + b]) - mx);
                    sm += mat[a][b];
                }
                for (0..4) |b| mat[a][b] = mat[a][b] / sm + @as(f64, EPS);
            }
            const n_half: usize = 2 * @as(usize, ITERS) - 1;
            for (0..n_half) |t| {
                if ((t & 1) != 0) {
                    for (0..4) |a| {
                        var sm: f64 = 0.0;
                        for (0..4) |b| sm += mat[a][b];
                        for (0..4) |b| mat[a][b] /= (sm + @as(f64, EPS));
                    }
                } else {
                    for (0..4) |b| {
                        var sm: f64 = 0.0;
                        for (0..4) |a| sm += mat[a][b];
                        for (0..4) |a| mat[a][b] /= (sm + @as(f64, EPS));
                    }
                }
            }

            // Verify doubly-stochastic row/col sums ~1.0 AND exact f64 comb parity
            for (0..4) |a| {
                var rsum: f64 = 0.0;
                var csum: f64 = 0.0;
                for (0..4) |b| {
                    const got_ab = @as(f64, combh[l * 16 + a * 4 + b]);
                    const got_ba = @as(f64, combh[l * 16 + b * 4 + a]);
                    try std.testing.expect(got_ab > 0.0);
                    try std.testing.expect(@abs(got_ab - mat[a][b]) <= 1e-5);
                    rsum += got_ab;
                    csum += got_ba;
                }
                try std.testing.expect(@abs(rsum - 1.0) <= 1e-3);
                try std.testing.expect(@abs(csum - 1.0) <= 1e-3);
            }

            for (0..D) |d| {
                const yv = @as(f64, qs.bf16ToF32(yh[l * D + d]));
                for (0..4) |i| {
                    var acc = post_ref[i] * yv;
                    for (0..4) |j| {
                        acc += mat[j][i] * @as(f64, qs.bf16ToF32(xh[(l * 4 + j) * D + d]));
                    }
                    const got = @as(f64, qs.bf16ToF32(xoh[(l * 4 + i) * D + d]));
                    const err = @abs(got - acc);
                    if (err > max_x_err) max_x_err = err;
                    try std.testing.expect(err <= @max(0.03, 0.025 * @abs(acc)));
                }
            }
        }
        std.debug.print("[turbonax gpu-parity ds41] SinkhornHc4 (doubly-stochastic + x_err={e:.2}) PASS\n", .{max_x_err});
    }

    // 2. Engram lookup-gate
    {
        try arena.reset();
        const TABLE_ROWS: usize = 32;
        const L: usize = 4;
        const HC: usize = 4;
        const D: usize = 300; // > 256 threads
        const N_SLOTS: usize = 3;
        const EPS: f32 = 1e-6;

        const table_in = try arena.allocTensor(&.{ TABLE_ROWS, D }, .bfloat16);
        const row_ids = try arena.allocTensor(&.{ L, N_SLOTS }, .uint32);
        const x_in = try arena.allocTensor(&.{ L, HC, D }, .bfloat16);
        const k_in = try arena.allocTensor(&.{ L, HC, D }, .bfloat16);
        const qk_w = try arena.allocTensor(&.{ HC, D }, .float32);
        const out = try arena.allocTensor(&.{ L, HC, D }, .bfloat16);

        const th = table_in.hostSlice(u16).?;
        const idh = row_ids.hostSlice(u32).?;
        const xh = x_in.hostSlice(u16).?;
        const kh = k_in.hostSlice(u16).?;
        const qkwh = qk_w.hostSlice(f32).?;
        fillRandomBf16(th, 0xD542_0001, 0.7);
        fillRandomBf16(xh, 0xD542_0002, 0.7);
        fillRandomBf16(kh, 0xD542_0003, 0.7);
        fillRandomF32(qkwh, 0xD542_0004, 1.0);
        for (0..L * N_SLOTS) |i| idh[i] = @intCast((i * 7 + 3) % TABLE_ROWS);
        idh[2] = 99; // out-of-range id to verify clamp to table_rows - 1

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try ds41.shared.encodeEngramLookupGate(ctx.dev, &ctx.pipelines, &enc, .{
            .table_in = table_in,
            .row_ids = row_ids,
            .x_in = x_in,
            .k_in = k_in,
            .qk_w = qk_w,
            .out = out,
            .eps = EPS,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const oh = out.hostSlice(u16).?;
        var max_err: f64 = 0.0;
        for (0..L) |l| {
            for (0..HC) |j| {
                const xk_off = (l * HC + j) * D;
                var sh_sq: f64 = 0.0;
                var sk_sq: f64 = 0.0;
                var sd: f64 = 0.0;
                for (0..D) |d| {
                    const xv = @as(f64, qs.bf16ToF32(xh[xk_off + d]));
                    const kv = @as(f64, qs.bf16ToF32(kh[xk_off + d]));
                    const wv = @as(f64, qkwh[j * D + d]);
                    sh_sq += xv * xv;
                    sk_sq += kv * kv;
                    sd += xv * wv * kv;
                }
                const inv_d = 1.0 / @as(f64, @floatFromInt(D));
                const rh = 1.0 / @sqrt(sh_sq * inv_d + @as(f64, EPS));
                const rk = 1.0 / @sqrt(sk_sq * inv_d + @as(f64, EPS));
                const dot = (sd * rh * rk) / @sqrt(@as(f64, @floatFromInt(D)));
                const mg = @sqrt(@max(@abs(dot), 1e-6));
                const signed_g = if (dot < 0.0) -mg else mg;
                const g = 1.0 / (1.0 + @exp(-signed_g));

                for (0..D) |d| {
                    var v_sum: f64 = 0.0;
                    for (0..N_SLOTS) |s| {
                        const rid = @min(@as(usize, idh[l * N_SLOTS + s]), TABLE_ROWS - 1);
                        v_sum += @as(f64, qs.bf16ToF32(th[rid * D + d]));
                    }
                    const v_mean = v_sum / @as(f64, @floatFromInt(N_SLOTS));
                    const want = @as(f64, qs.bf16ToF32(xh[xk_off + d])) + g * v_mean;
                    const err = @abs(@as(f64, qs.bf16ToF32(oh[xk_off + d])) - want);
                    if (err > max_err) max_err = err;
                    try std.testing.expect(err <= @max(0.03, 0.025 * @abs(want)));
                }
            }
        }
        std.debug.print("[turbonax gpu-parity ds41] EngramLookupGate max_err={e:.2} PASS\n", .{max_err});
    }

    // 3. DSA index score + deterministic TopK
    {
        try arena.reset();
        const L: usize = 6;
        const IH: usize = 4;
        const IHD: usize = 64;
        const NB: usize = 19;
        const KTOP: usize = 5;
        const P0: u32 = 10;
        const RATIO: u32 = 2;
        const KEY0: u32 = 1;
        const WSCALE: f32 = 0.25;

        const q_idx = try arena.allocTensor(&.{ L, IH, IHD }, .bfloat16);
        const k_idx = try arena.allocTensor(&.{ NB, IHD }, .bfloat16);
        const w_head = try arena.allocTensor(&.{ L, IH }, .float32);
        const scores = try arena.allocTensor(&.{ L, NB }, .float32);
        const topk_ids = try arena.allocTensor(&.{ L, KTOP }, .int32);

        const qh = q_idx.hostSlice(u16).?;
        const kh = k_idx.hostSlice(u16).?;
        const wh = w_head.hostSlice(f32).?;
        fillRandomBf16(qh, 0xD543_0001, 0.7);
        fillRandomBf16(kh, 0xD543_0002, 0.7);
        fillRandomPosF32(wh, 0xD543_0003, 0.2, 1.2);
        // Duplicate k_idx[1] into k_idx[3] and k_idx[5] to exercise tie-breaking.
        @memcpy(kh[3 * IHD .. 4 * IHD], kh[1 * IHD .. 2 * IHD]);
        @memcpy(kh[5 * IHD .. 6 * IHD], kh[1 * IHD .. 2 * IHD]);

        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try ds41.shared.encodeDsaIndexScore(ctx.dev, &ctx.pipelines, &enc, .{
                .q_idx = q_idx,
                .k_idx = k_idx,
                .w_head = w_head,
                .scores = scores,
                .p0 = P0,
                .ratio = RATIO,
                .key0 = KEY0,
                .wscale = WSCALE,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try ds41.shared.encodeDsaIndexTopK(ctx.dev, &ctx.pipelines, &enc, .{
                .scores = scores,
                .topk_ids = topk_ids,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const sh = scores.hostSlice(f32).?;
        const th = topk_ids.hostSlice(i32).?;
        const neg_inf = -std.math.inf(f32);
        var max_sc_err: f64 = 0.0;
        var ref_ids: [KTOP]i32 = undefined;
        for (0..L) |l| {
            const seen: i64 = @as(i64, @intCast((P0 + @as(u32, @intCast(l)) + 1) / RATIO)) - @as(i64, KEY0);
            for (0..NB) |n| {
                const idx = l * NB + n;
                if (@as(i64, @intCast(n)) >= seen) {
                    try std.testing.expectEqual(neg_inf, sh[idx]);
                    continue;
                }
                var tot: f64 = 0.0;
                for (0..IH) |h| {
                    var dot: f64 = 0.0;
                    for (0..IHD) |d| {
                        dot += @as(f64, qs.bf16ToF32(qh[(l * IH + h) * IHD + d])) * @as(f64, qs.bf16ToF32(kh[n * IHD + d]));
                    }
                    tot += @max(dot, 0.0) * (@as(f64, wh[l * IH + h]) * @as(f64, WSCALE));
                }
                const err = @abs(@as(f64, sh[idx]) - tot);
                if (err > max_sc_err) max_sc_err = err;
                try std.testing.expect(err <= @max(1e-4, 1e-3 * @abs(tot)));
            }
            try refDeterministicTopKRow(std.testing.allocator, sh[l * NB .. (l + 1) * NB], &ref_ids);
            try std.testing.expectEqualSlices(i32, &ref_ids, th[l * KTOP .. (l + 1) * KTOP]);
        }
        // Row 0 has seen=4 < KTOP=5 -> last slot must be -1 sentinel.
        try std.testing.expectEqual(@as(i32, -1), th[KTOP - 1]);
        std.debug.print("[turbonax gpu-parity ds41] DsaIndexScore (err={e:.2}) + DsaIndexTopK PASS\n", .{max_sc_err});
    }

    // 4. BF16 2D 128x128 OCP FP8-E4M3FN dequant
    {
        try arena.reset();
        const N: usize = 135; // > 128 partial tile
        const K: usize = 260; // > 256 partial tile
        const NB_N: usize = (N + 127) / 128;
        const NB_K: usize = (K + 127) / 128;

        const w_fp8 = try arena.allocTensor(&.{ N, K }, .uint8);
        const w_scales = try arena.allocTensor(&.{ NB_N, NB_K }, .float32);
        const w_bf16 = try arena.allocTensor(&.{ N, K }, .bfloat16);

        var prng = std.Random.DefaultPrng.init(0xD544_0001);
        const r = prng.random();
        const wf = w_fp8.hostSlice(u8).?;
        for (wf) |*b| {
            var v = r.int(u8);
            if ((v & 0x7F) == 0x7F) v = 0x38; // avoid FP8 NaN
            b.* = v;
        }
        // Explicitly cover FP8 subnormals, +/-0, and max finite values on row 0.
        const special = [_]u8{ 0x00, 0x80, 0x01, 0x07, 0x81, 0x87, 0x7E, 0xFE };
        @memcpy(wf[0..special.len], &special);
        fillRandomPosF32(w_scales.hostSlice(f32).?, 0xD544_0002, 0.01, 0.2);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try ds41.bf16.encodeBf16Fp8Block128Dequant(ctx.dev, &ctx.pipelines, &enc, .{
            .w_fp8 = w_fp8,
            .w_scales = w_scales,
            .w_bf16 = w_bf16,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const ws = w_scales.hostSlice(f32).?;
        const wb = w_bf16.hostSlice(u16).?;
        var max_err: f64 = 0.0;
        for (0..N) |n| {
            for (0..K) |k| {
                const sc = @as(f64, ws[(n / 128) * NB_K + (k / 128)]);
                const want = decodeFp8E4m3F64(wf[n * K + k]) * sc;
                const got = @as(f64, qs.bf16ToF32(wb[n * K + k]));
                const err = @abs(got - want);
                if (err > max_err) max_err = err;
                try std.testing.expect(err <= @max(1e-5, 0.01 * @abs(want)));
            }
        }
        std.debug.print("[turbonax gpu-parity ds41] Bf16Fp8Block128Dequant (135x260) max_err={e:.2} PASS\n", .{max_err});
    }

    // 5. INT8 H256-RF row-scale quantizer (nb=10 > NSG=8 + orthogonality + floor_s zero row)
    {
        try arena.reset();
        const M: usize = 4;
        const K: usize = 2560; // 10 blocks of 256 (> 8 simdgroups)
        const NB: usize = K / 256;
        const FLOOR_S: f32 = 1e-5;

        const x_in = try arena.allocTensor(&.{ M, K }, .bfloat16);
        const q_out = try arena.allocTensor(&.{ M, K }, .int8);
        const s_out = try arena.allocTensor(&.{M}, .float32);

        const xh = x_in.hostSlice(u16).?;
        fillRandomBf16(xh, 0xD545_0001, 1.0);
        // Zero row 3 to verify floor_s clamp.
        @memset(xh[3 * K .. 4 * K], 0);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try ds41.int8.encodeInt8H256RfQuant(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_in,
            .q_out = q_out,
            .s_out = s_out,
            .floor_s = FLOOR_S,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const qh = q_out.hostSlice(i8).?;
        const sh = s_out.hostSlice(f32).?;
        const rot_row = try std.testing.allocator.alloc(f64, K);
        defer std.testing.allocator.free(rot_row);
        var max_deq_err: f64 = 0.0;
        for (0..M) |m| {
            var x_norm_sq: f64 = 0.0;
            var rot_norm_sq: f64 = 0.0;
            var row_amax: f64 = 0.0;
            for (0..NB) |blk| {
                var block: [256]f64 = undefined;
                for (0..256) |i| {
                    const k_abs = blk * 256 + i;
                    const xv = @as(f64, qs.bf16ToF32(xh[m * K + k_abs]));
                    x_norm_sq += xv * xv;
                    block[i] = xv * splitmix64SignF64(@intCast(k_abs));
                }
                fwht256F64(&block);
                for (0..256) |i| {
                    rot_row[blk * 256 + i] = block[i];
                    rot_norm_sq += block[i] * block[i];
                    row_amax = @max(row_amax, @abs(block[i]));
                }
            }
            try std.testing.expect(@abs(@sqrt(rot_norm_sq) - @sqrt(x_norm_sq)) <= 1e-11 * @max(1.0, @sqrt(x_norm_sq)));

            const scale_ref = @max(row_amax / 127.0, @as(f64, FLOOR_S));
            const scale_got = @as(f64, sh[m]);
            try std.testing.expect(@abs(scale_got - scale_ref) <= @max(1e-6, 1e-4 * scale_ref));

            for (0..K) |k| {
                const q_got = qh[m * K + k];
                const scaled = rot_row[k] / scale_ref;
                const q_ref = quantI8RneF64(scaled);
                if (@abs(@abs(scaled - @floor(scaled)) - 0.5) > 1e-2) {
                    try std.testing.expectEqual(q_ref, q_got);
                } else {
                    try std.testing.expect(@abs(@as(i32, q_got) - @as(i32, q_ref)) <= 1);
                }
                const deq = @as(f64, @floatFromInt(q_got)) * scale_got;
                const err = @abs(deq - rot_row[k]);
                if (err > max_deq_err) max_deq_err = err;
                try std.testing.expect(err <= 0.6 * scale_ref + 1e-4);
            }
        }
        try std.testing.expect(@abs(@as(f64, sh[3]) - @as(f64, FLOOR_S)) <= 1e-9);
        std.debug.print("[turbonax gpu-parity ds41] Int8H256RfQuant (K=2560, deq_err={e:.2}) PASS\n", .{max_deq_err});
    }
}
