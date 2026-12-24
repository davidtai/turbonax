// SPDX-License-Identifier: Apache-2.0
//! TurboNAX v2 — Live Apple10 M5 Max GPU f64 Parity Unit Tests.
//!
//! Exercises composable DAG fusions across the 4 kept generic & Qwen4 kernel groups
//! (57-graph catalog: 14 `nax_bf16` + 21 `nax_int8` + 9 `attn` + 13 `qwen4`):
//!   1. `turbonax_nax_bf16` (Standard BF16 NAX):
//!      - Dense BM=64 NT & Narrow BM=16 NT (aligned, M > 64 multi-tile, non-aligned K-tail)
//!      - Dense MLX Q4 G64 (`gemm_q4_g64_bf16`)
//!      - Composable MoE Grouped-GEMM (BM=32) + deterministic Q31.22 DET_I32=2 scatter-add (`moe_nt_bf16`, `moe_nt_scatter_det_i32`)
//!   2. `turbonax_nax_int8` (Fast 8-bit NAX):
//!      - Dense BM=64 INT8 B256F & HINT4L G16
//!      - Wave-31B 0-ULP ping-pong `x_smem` Decode GEMV (`i8_b256f` M=1/M=4, `hint4l_g16` M=1)
//!      - Composable MoE Grouped-GEMM (BM=32) + deterministic `det_i32` Q31.22 scatter & finalizer
//!   3. `turbonax_attn` (Generic Attention & Served QSA):
//!      - Per-row 128-wide INT8 index quantizer (`int8_row_quant`, `SG=8, DIVIDE=1, eps=1e-20`)
//!      - QSA BF16 block scorer (`qsa_score_bf16`) & Served QSA NAX INT8 block scorer (`qsa_score_int8`, f16 out)
//!      - Served QSA packed radix Top-K selector (`qsa_select_topk`, K=512, fast & streaming paths)
//!   4. `turbonax_qwen4` (Qwen4 shared / bf16 / int8):
//!      - GDN in-place chunk recurrence, HC 4-stream mix, PLE dilated causal Conv1D,
//!        BF16 RMSNorm+Residual, and INT8 H256 SplitMix64+FWHT-256 B256F quantizer

const std = @import("std");
const qs = @import("quicksilver");
const bf16 = @import("turbonax_nax_bf16");
const int8 = @import("turbonax_nax_int8");
const attn = @import("turbonax_attn");
const qwen4 = @import("turbonax_qwen4");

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

fn f16BitsToF64(bits: u16) f64 {
    const h: f16 = @bitCast(bits);
    return @as(f64, @floatCast(h));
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

/// Exact CPU match for `qs_qsa_served_detail::ord_f32` in `qsa_served.qkh.hpp`.
fn ordF32Served(v: f32) u32 {
    if (std.math.isNan(v)) return 0xFFFF_FFFF;
    if (v == 0.0) return 0x8000_0000;
    const u: u32 = @bitCast(v);
    return if ((u & 0x8000_0000) != 0) ~u else (u | 0x8000_0000);
}

/// Exact CPU match for `SparseSelectPackedCore` (`K=512`, `SENTINEL=0x7fffffff`, ascending block order).
fn refServedQsaSelectTopKRow(
    allocator: std.mem.Allocator,
    scores: []const f32,
    q_offset: i32,
    row: usize,
    ratio: u32,
    out_ids: *[attn.bf16.QSA_SELECT_K]i32,
) !void {
    const SENTINEL: i32 = 2147483647;
    const KTOP: usize = attn.bf16.QSA_SELECT_K;
    const q_pos: i64 = @as(i64, q_offset) + @as(i64, @intCast(row));
    const vbi: i64 = if (q_pos + 1 > 0) @min(@divTrunc(q_pos + 1, @as(i64, ratio)), @as(i64, @intCast(scores.len))) else 0;
    const vb: usize = if (vbi > 0) @intCast(vbi) else 0;

    if (vb <= KTOP) {
        for (0..KTOP) |i| {
            out_ids[i] = if (i < vb) @intCast(i) else SENTINEL;
        }
        return;
    }

    const keys = try allocator.alloc(u32, vb);
    defer allocator.free(keys);
    for (0..vb) |i| keys[i] = ordF32Served(scores[i]);

    const sorted = try allocator.alloc(u32, vb);
    defer allocator.free(sorted);
    @memcpy(sorted, keys);
    std.mem.sort(u32, sorted, {}, std.sort.desc(u32));

    const thresh = sorted[KTOP - 1];
    var count_gt: usize = 0;
    for (keys) |k| {
        if (k > thresh) count_gt += 1;
    }
    const need_eq = KTOP - count_gt;

    var out_pos: usize = 0;
    var eq_taken: usize = 0;
    for (keys, 0..) |k, i| {
        if (k > thresh) {
            out_ids[out_pos] = @intCast(i);
            out_pos += 1;
        } else if (k == thresh and eq_taken < need_eq) {
            out_ids[out_pos] = @intCast(i);
            out_pos += 1;
            eq_taken += 1;
        }
    }
    try std.testing.expectEqual(KTOP, out_pos);
}

// ============================================================================
// 1. Standard BF16 NAX (`turbonax_nax_bf16`) GPU Parity Tests
// ============================================================================

test "gpu-parity nax_bf16: dense NT + narrow BM=16 across aligned, M>64, and K-tail shapes" {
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
        const y_nt = try arena.allocTensor(&.{ @intCast(sh.m), @intCast(sh.n) }, .bfloat16);

        const x_h = x.hostSlice(u16).?;
        const w_nt_h = w_nt.hostSlice(u16).?;
        fillRandomBf16(x_h, 0xBF16_0001 + sidx, 0.5);
        fillRandomBf16(w_nt_h, 0xBF16_1001 + sidx, 0.5);

        const core: bf16.dispatch.CoreKind = if (sh.narrow) .narrow_bm16 else .dense_bm64;
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try bf16.dispatch.encodeForCore(core, ctx.dev, &ctx.pipelines, &enc, x, .{ .dense_bf16_nt = .{ .weight = w_nt } }, .none, y_nt);
        enc.end();
        _ = try cb.commitAndWait();

        const y_nt_h = y_nt.hostSlice(u16).?;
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
            }
        }
        std.debug.print("[turbonax gpu-parity nax_bf16] core={s} shape=({d},{d},{d}) max_f64_err={e:.3}\n", .{ @tagName(core), sh.m, sh.n, sh.k, max_err });
    }
}

test "gpu-parity nax_bf16: dense MLX Q4 G64 (gemm_q4_g64_bf16)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!requireNaxDevice(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const M: usize = 37;
    const N: usize = 128;
    const K: usize = 256;
    const n_grp = K / 64;

    const x = try arena.allocTensor(&.{ @intCast(M), @intCast(K) }, .bfloat16);
    const wq = try arena.allocTensor(&.{ @intCast(N), @intCast(K / 8) }, .uint32);
    const ws = try arena.allocTensor(&.{ @intCast(N), @intCast(n_grp) }, .bfloat16);
    const wb = try arena.allocTensor(&.{ @intCast(N), @intCast(n_grp) }, .bfloat16);
    const y = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);

    fillRandomBf16(x.hostSlice(u16).?, 0xF00D_1111, 0.4);
    var prng = std.Random.DefaultPrng.init(0x9464_1234);
    for (wq.hostSlice(u32).?) |*v| v.* = prng.random().int(u32);
    fillRandomBf16(ws.hostSlice(u16).?, 0x9464_2222, 0.08);
    fillRandomBf16(wb.hostSlice(u16).?, 0x9464_3333, 0.25);

    const wspec: bf16.dispatch.WeightSpec = .{ .mlx_q4_g64 = .{ .qweight = wq, .scales = ws, .biases = wb } };
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    const res = try bf16.dispatch.encode(ctx.dev, &ctx.pipelines, &enc, x, wspec, .none, y);
    try std.testing.expectEqual(bf16.dispatch.GraphId.gemm_q4_g64_bf16, res.plan.selection.graph_id);
    enc.end();
    _ = try cb.commitAndWait();

    const x_h = x.hostSlice(u16).?;
    const wqh = wq.hostSlice(u32).?;
    const wsh = ws.hostSlice(u16).?;
    const wbh = wb.hostSlice(u16).?;
    const yh = y.hostSlice(u16).?;
    var max_err: f64 = 0.0;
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
            const err = @abs(@as(f64, qs.bf16ToF32(yh[m * N + n])) - acc);
            if (err > max_err) max_err = err;
            try std.testing.expect(err <= @max(0.12, 0.03 * @abs(acc)));
        }
    }
    std.debug.print("[turbonax gpu-parity nax_bf16] mlx_q4_g64 max_f64_err={e:.3} PASS\n", .{max_err});
}

test "gpu-parity nax_bf16: MoE grouped-GEMM + weighted atomic f32 scatter-add (BF16 NT, empty & multi-tile experts)" {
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
    const y_acc = try arena.allocTensor(&.{ T_TOK, N }, .int32);
    const y_hi = try arena.allocTensor(&.{ T_TOK, N }, .int32);
    const y_ovf = try arena.allocTensor(&.{1}, .uint32);
    const y_rovf = try arena.allocTensor(&.{(T_TOK + 31) / 32}, .uint32);
    const y_scat = try arena.allocTensor(&.{ T_TOK, N }, .bfloat16);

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
    @memset(y_acc.hostSlice(i32).?, 0);
    @memset(y_hi.hostSlice(i32).?, 0);
    @memset(y_ovf.hostSlice(u32).?, 0);
    @memset(y_rovf.hostSlice(u32).?, 0);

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
        .{ .det_i32_scatter = .{ .scatter_indices = scatter_indices, .route_weights = route_weights, .y_hi = y_hi, .y_ovf = y_ovf, .y_row_ovf = y_rovf } },
        y_acc,
        max_tiles,
    );
    enc.memoryBarrierBuffers();
    _ = try int8.moe_det_i32.encodeDetI32FinalizePlain(ctx.dev, &ctx.pipelines, &enc, .{
        .y_acc = y_acc,
        .y_hi = y_hi,
        .y_ovf = y_ovf,
        .y_row_ovf = y_rovf,
        .y_out = y_scat,
    });
    enc.end();
    _ = try cb.commitAndWait();

    const xh = x.hostSlice(u16).?;
    const wh = w.hostSlice(u16).?;
    const ygh = y_grp.hostSlice(u16).?;
    const ysh = y_scat.hostSlice(u16).?;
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
        const got_s = @as(f64, qs.bf16ToF32(ysh[i]));
        try std.testing.expect(@abs(got_s - ref_scat[i]) <= @max(0.08, 0.03 * @abs(ref_scat[i])));
    }
    std.debug.print("[turbonax gpu-parity nax_bf16] MoE grouped + deterministic DET_I32 scatter-add (E=4, empty + >BM) PASS\n", .{});
}

// ============================================================================
// 2. Fast 8-bit NAX (`turbonax_nax_int8`) GPU Parity Tests
// ============================================================================

test "gpu-parity nax_int8: dense INT8 B256F and HINT4L G16 (M>64 multi-tile)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!requireNaxDevice(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const M: usize = 67; // > BM=64 multi-tile!
    const N: usize = 128;
    const K: usize = 512; // 2 blocks of 256
    const nb256 = K / 256;

    const x_q = try arena.allocTensor(&.{ M, K }, .int8);
    const x_s256_bm = try arena.allocTensor(&.{ nb256, M }, .float32);

    fillRandomI8(x_q.hostSlice(i8).?, 0x18_0001);
    fillRandomPosF32(x_s256_bm.hostSlice(f32).?, 0x18_0002, 0.005, 0.02);

    const xh = x_q.hostSlice(i8).?;
    const xs256_bm = x_s256_bm.hostSlice(f32).?;

    // 1. Dense INT8 B256F
    {
        const w_q = try arena.allocTensor(&.{ N, K }, .int8);
        const w_s = try arena.allocTensor(&.{ nb256, N }, .float32);
        const y = try arena.allocTensor(&.{ M, N }, .bfloat16);
        fillRandomI8(w_q.hostSlice(i8).?, 0x18_1001);
        fillRandomPosF32(w_s.hostSlice(f32).?, 0x18_1002, 0.005, 0.02);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try int8.dispatch.encodeDense(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            .dense_bm64,
            .{ .x_q = x_q, .x_scales = x_s256_bm },
            .{ .i8_b256f = .{ .w_q = w_q, .w_s = w_s } },
            .none,
            y,
        );
        enc.end();
        _ = try cb.commitAndWait();

        const wqh = w_q.hostSlice(i8).?;
        const wsh = w_s.hostSlice(f32).?;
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
                const err = @abs(@as(f64, qs.bf16ToF32(yh[m * N + n])) - acc);
                if (err > max_err) max_err = err;
                try std.testing.expect(err <= @max(0.05, 0.02 * @abs(acc)));
            }
        }
        std.debug.print("[turbonax gpu-parity nax_int8] dense i8_b256f (M=67) max_f64_err={e:.3}\n", .{max_err});
    }

    // 2. Dense HINT4L G16
    {
        const w_p4 = try arena.allocTensor(&.{ N, K / 2 }, .uint8);
        const ms_g16 = try arena.allocTensor(&.{ N, nb256 }, .uint64);
        const w_s = try arena.allocTensor(&.{ nb256, N }, .float32);
        const y_h4l = try arena.allocTensor(&.{ M, N }, .bfloat16);
        var prng = std.Random.DefaultPrng.init(0x4187_4444);
        const r = prng.random();
        for (w_p4.hostSlice(u8).?) |*b| b.* = r.int(u8);
        for (ms_g16.hostSlice(u64).?) |*v| v.* = r.int(u64);
        fillRandomPosF32(w_s.hostSlice(f32).?, 0x4187_4445, 0.005, 0.02);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try int8.dispatch.encodeDense(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            .dense_bm64,
            .{ .x_q = x_q, .x_scales = x_s256_bm },
            .{ .hint4l_g16 = .{ .w_packed = w_p4, .mscales = ms_g16, .w_s = w_s } },
            .none,
            y_h4l,
        );
        enc.end();
        _ = try cb.commitAndWait();

        const wp = w_p4.hostSlice(u8).?;
        const m16 = ms_g16.hostSlice(u64).?;
        const wsh = w_s.hostSlice(f32).?;
        const yh4l = y_h4l.hostSlice(u16).?;
        var max_err: f64 = 0.0;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc_l: f64 = 0.0;
                for (0..nb256) |b| {
                    var idot_l: i64 = 0;
                    const mm16 = m16[n * nb256 + b];
                    for (0..256) |k_in| {
                        const k_abs = b * 256 + k_in;
                        const byte = wp[n * (K / 2) + (k_abs >> 1)];
                        const nib: usize = if ((k_abs & 1) == 0) (byte & 0xF) else (byte >> 4);
                        const mod16: usize = @intCast((mm16 >> @intCast((k_in >> 4) * 4)) & 0xF);
                        const xv: i64 = xh[m * K + k_abs];
                        idot_l += xv * @as(i64, HINT4_G16_EXACT[mod16 * 16 + nib]);
                    }
                    const sc = @as(f64, xs256_bm[b * M + m]) * @as(f64, wsh[b * N + n]);
                    acc_l += @as(f64, @floatFromInt(idot_l)) * sc;
                }
                const err = @abs(@as(f64, qs.bf16ToF32(yh4l[m * N + n])) - acc_l);
                if (err > max_err) max_err = err;
                try std.testing.expect(err <= @max(0.06, 0.025 * @abs(acc_l)));
            }
        }
        std.debug.print("[turbonax gpu-parity nax_int8] dense hint4l_g16 max_f64_err={e:.3} PASS\n", .{max_err});
    }
}

test "gpu-parity nax_int8: Wave-31B 0-ULP ping-pong Decode GEMV (Int8B256 M=1/M=4, HINT4L G16 M=1)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!requireNaxDevice(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const N: usize = 128;
    const K: usize = 512;
    const nb256 = K / 256;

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

    // 2. Wave-31B GEMV HINT4L G16 M=1
    {
        const w_p4 = try arena.allocTensor(&.{ N, K / 2 }, .uint8);
        const ms_g16 = try arena.allocTensor(&.{ N, nb256 }, .uint64);
        const ws = try arena.allocTensor(&.{ nb256, N }, .float32);
        const y_h4l = try arena.allocTensor(&.{ 1, N }, .bfloat16);
        var prng = std.Random.DefaultPrng.init(0x31B_9999);
        const r = prng.random();
        for (w_p4.hostSlice(u8).?) |*b| b.* = r.int(u8);
        for (ms_g16.hostSlice(u64).?) |*v| v.* = r.int(u64);
        fillRandomPosF32(ws.hostSlice(f32).?, 0x31B_999A, 0.005, 0.02);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try int8.dispatch.encodeGemv(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            x1,
            .{ .hint4l_g16 = .{ .w_packed = w_p4, .mscales = ms_g16, .w_s = ws } },
            .none,
            y_h4l,
        );
        enc.end();
        _ = try cb.commitAndWait();

        const x1h = x1.hostSlice(u16).?;
        const wp = w_p4.hostSlice(u8).?;
        const m16 = ms_g16.hostSlice(u64).?;
        const wsh = ws.hostSlice(f32).?;
        const yh = y_h4l.hostSlice(u16).?;
        for (0..N) |n| {
            var acc: f64 = 0.0;
            for (0..nb256) |b| {
                var bdot: f64 = 0.0;
                const mm16 = m16[n * nb256 + b];
                for (0..256) |k_in| {
                    const k_abs = b * 256 + k_in;
                    const byte = wp[n * (K / 2) + (k_abs >> 1)];
                    const nib: usize = if ((k_abs & 1) == 0) (byte & 0xF) else (byte >> 4);
                    const mod16: usize = @intCast((mm16 >> @intCast((k_in >> 4) * 4)) & 0xF);
                    bdot += @as(f64, qs.bf16ToF32(x1h[k_abs])) * @as(f64, @floatFromInt(HINT4_G16_EXACT[mod16 * 16 + nib]));
                }
                acc += bdot * @as(f64, wsh[b * N + n]);
            }
            try std.testing.expect(@abs(@as(f64, qs.bf16ToF32(yh[n])) - acc) <= @max(0.06, 0.025 * @abs(acc)));
        }
        std.debug.print("[turbonax gpu-parity nax_int8] Wave-31B GEMV hint4l_g16 M=1 PASS\n", .{});
    }
}

test "gpu-parity nax_int8: MoE grouped-GEMM + deterministic det_i32 scatter & finalize (Int8B256, empty + >BM experts)" {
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
    const y_acc = try arena.allocTensor(&.{ T_TOK, N }, .int32);
    const y_hi = try arena.allocTensor(&.{ T_TOK, N }, .int32);
    const y_ovf = try arena.allocTensor(&.{1}, .uint32);
    const y_row_ovf = try arena.allocTensor(&.{(T_TOK + 31) / 32}, .uint32);
    const y_scat = try arena.allocTensor(&.{ T_TOK, N }, .bfloat16);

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
    @memset(y_acc.hostSlice(i32).?, 0);
    @memset(y_hi.hostSlice(i32).?, 0);
    @memset(y_ovf.hostSlice(u32).?, 0);
    @memset(y_row_ovf.hostSlice(u32).?, 0);

    {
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
            .{ .det_i32_scatter = .{
                .scatter_indices = scatter_indices,
                .route_weights = route_weights,
                .y_hi = y_hi,
                .y_ovf = y_ovf,
                .y_row_ovf = y_row_ovf,
            } },
            y_acc,
            max_tiles,
        );
        enc.end();
        _ = try cb.commitAndWait();
    }
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try int8.moe_det_i32.encodeDetI32FinalizePlain(ctx.dev, &ctx.pipelines, &enc, .{
            .y_acc = y_acc,
            .y_hi = y_hi,
            .y_ovf = y_ovf,
            .y_row_ovf = y_row_ovf,
            .y_out = y_scat,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }

    const xh = x_q.hostSlice(i8).?;
    const xsh = x_s.hostSlice(f32).?;
    const wqh = w_q.hostSlice(i8).?;
    const wsh = w_s.hostSlice(f32).?;
    const ygh = y_grp.hostSlice(u16).?;
    const ysh = y_scat.hostSlice(u16).?;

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
        const got = @as(f64, qs.bf16ToF32(ysh[i]));
        try std.testing.expect(@abs(got - ref_scat[i]) <= @max(0.06, 0.025 * @abs(ref_scat[i])));
    }
    std.debug.print("[turbonax gpu-parity nax_int8] MoE grouped + det_i32 scatter+finalize (E=4) PASS\n", .{});
}

// ============================================================================
// 3. Generic Attention & Served QSA (`turbonax_attn`) GPU Parity Tests
// ============================================================================

test "gpu-parity attn: Int8RowQuant + QSA BF16 Score + Served QSA NAX INT8 Score (f16) + Served Packed Radix TopK" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!requireNaxDevice(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    // 1. Int8RowQuant + QSA BF16 Score + Served QSA NAX INT8 Score (f16, causal & non-causal)
    {
        try arena.reset();
        const H_IDX: usize = 4;
        const S_LEN: usize = 20; // > 16 rows -> exercises 2 simdgroups in SparseNaxScoreI8Core
        const NB: usize = 48; // 2 slabs of 32 (n0=0, n0=32) to exercise causal slab early-out
        const D_IDX: usize = 128;
        const BLK_SIZE: u32 = 4;
        const Q_OFFSET: u32 = 22;

        const q_bf16 = try arena.allocTensor(&.{ H_IDX, S_LEN, D_IDX }, .bfloat16);
        const k_bf16 = try arena.allocTensor(&.{ NB, D_IDX }, .bfloat16);
        const q_i8 = try arena.allocTensor(&.{ H_IDX, S_LEN, D_IDX }, .int8);
        const q_sc = try arena.allocTensor(&.{ H_IDX, S_LEN }, .float32);
        const k_i8 = try arena.allocTensor(&.{ NB, D_IDX }, .int8);
        const k_sc = try arena.allocTensor(&.{NB}, .float32);
        const scores_bf16 = try arena.allocTensor(&.{ S_LEN, NB }, .float32);
        const scores_i8_nocausal = try arena.allocTensor(&.{ S_LEN, NB }, .float16);
        const scores_i8_causal = try arena.allocTensor(&.{ S_LEN, NB }, .float16);

        const qh = q_bf16.hostSlice(u16).?;
        const kh = k_bf16.hostSlice(u16).?;
        fillRandomBf16(qh, 0xA778_0001, 0.8);
        fillRandomBf16(kh, 0xA778_0002, 0.8);
        // Zero row 0 of k_pool to exercise the 1e-20 / 127.0 scale floor.
        @memset(kh[0..D_IDX], 0);
        // Duplicate block 2 into block 4 to produce an exact score tie among visible blocks.
        @memcpy(kh[4 * D_IDX .. 5 * D_IDX], kh[2 * D_IDX .. 3 * D_IDX]);
        @memset(scores_i8_nocausal.hostSlice(u16).?, 0);
        @memset(scores_i8_causal.hostSlice(u16).?, 0);

        // Stage 1: Int8RowQuant (SG=8, DIVIDE=1, eps=1e-20) on q_idx and k_pool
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

        // Verify exact f64 symmetric per-row quant (`scale = max(amax, 1e-20) / 127.0`)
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
                const scale_ref = @max(amax, 1e-20) / 127.0;
                const scale_got = @as(f64, case.s[row]);
                try std.testing.expect(@abs(scale_got - scale_ref) <= @max(1e-25, 1e-5 * scale_ref));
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
        try std.testing.expect(@abs(@as(f64, ksh[0]) - (1e-20 / 127.0)) <= 1e-25);

        // Stage 2: QSA BF16 Score + Served QSA NAX INT8 Score (non-causal & causal)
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
                .{ .q_q = q_i8, .q_s = q_sc, .pool_q = k_i8, .pool_s = k_sc, .out = scores_i8_nocausal },
                .{ .q_row_off = 0, .causal_off = 0, .causal_ratio = 0 },
            );
            _ = try attn.int8.encodeQsaScoreInt8(
                ctx.dev,
                &ctx.pipelines,
                &enc,
                .{ .q_q = q_i8, .q_s = q_sc, .pool_q = k_i8, .pool_s = k_sc, .out = scores_i8_causal },
                .{ .q_row_off = 0, .causal_off = @intCast(Q_OFFSET), .causal_ratio = @intCast(BLK_SIZE) },
            );
            enc.end();
            _ = try cb.commitAndWait();
        }

        const sb = scores_bf16.hostSlice(f32).?;
        const si_nc = scores_i8_nocausal.hostSlice(u16).?;
        const si_c = scores_i8_causal.hostSlice(u16).?;
        const neg_inf = -std.math.inf(f32);
        var max_bf16_err: f64 = 0.0;
        var max_i8_err: f64 = 0.0;
        for (0..S_LEN) |s| {
            const q_pos: u32 = Q_OFFSET + @as(u32, @intCast(s));
            const sg_qrow0: i64 = @intCast((s / 16) * 16);
            const tg_qrow0: i64 = @intCast((s / 64) * 64);
            const sg_causal_lim: i64 = @as(i64, Q_OFFSET) + sg_qrow0 + 16;
            const tg_causal_lim: i64 = @as(i64, Q_OFFSET) + tg_qrow0 + 64;
            for (0..NB) |blk| {
                const idx = s * NB + blk;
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
                    const dot_i8 = @as(f64, @floatFromInt(@max(idot, 0))) * (@as(f64, qsh[h * S_LEN + s]) * @as(f64, ksh[blk]));
                    tot_i8 += dot_i8;
                }

                // Verify BF16 scorer (per-element causal mask)
                const masked_bf = (@as(u32, @intCast(blk)) * BLK_SIZE + BLK_SIZE - 1) > q_pos;
                if (masked_bf) {
                    try std.testing.expectEqual(neg_inf, sb[idx]);
                } else {
                    const err_bf = @abs(@as(f64, sb[idx]) - tot_bf);
                    if (err_bf > max_bf16_err) max_bf16_err = err_bf;
                    try std.testing.expect(err_bf <= @max(1e-4, 1e-3 * @abs(tot_bf)));
                }

                // Verify Served QSA NAX INT8 scorer (non-causal f16)
                const want_f16: f64 = @floatCast(@as(f16, @floatCast(tot_i8)));
                const got_nc = f16BitsToF64(si_nc[idx]);
                const err_nc = @abs(got_nc - want_f16);
                if (err_nc > max_i8_err) max_i8_err = err_nc;
                try std.testing.expect(err_nc <= @max(1e-2, 5e-3 * @abs(want_f16)));

                // Verify Served QSA NAX INT8 scorer (slab-level causal early-out)
                const n0: i64 = @intCast((blk / 32) * 32);
                const slab_skipped = (n0 * @as(i64, BLK_SIZE) >= tg_causal_lim) or (n0 * @as(i64, BLK_SIZE) >= sg_causal_lim);
                const got_c = f16BitsToF64(si_c[idx]);
                if (slab_skipped) {
                    try std.testing.expectEqual(@as(f64, 0.0), got_c);
                } else {
                    try std.testing.expect(@abs(got_c - want_f16) <= @max(1e-2, 5e-3 * @abs(want_f16)));
                }
            }
        }
        std.debug.print("[turbonax gpu-parity attn] Int8RowQuant + QSA BF16/NAX-INT8 (err={e:.2}/{e:.2}) PASS\n", .{ max_bf16_err, max_i8_err });
    }

    // 2. Served QSA Packed Radix Top-K (`SparseSelectPackedCore`, K=512, fast vb<=8192 & streaming vb>8192)
    {
        try arena.reset();
        const KTOP: usize = attn.bf16.QSA_SELECT_K; // 512
        const RATIO: u32 = 4;

        // Case A: vb <= 512 (pad with 0x7fffffff) AND 512 < vb <= 8192 (fast path with ties)
        const SEQ_A: usize = 3;
        const NB_A: usize = 700;
        const scores_a = try arena.allocTensor(&.{ SEQ_A, NB_A }, .float32);
        const ids_a_short = try arena.allocTensor(&.{ SEQ_A, KTOP }, .int32);
        const ids_a_fast = try arena.allocTensor(&.{ SEQ_A, KTOP }, .int32);
        const sa = scores_a.hostSlice(f32).?;
        fillRandomF32(sa, 0xA778_512A, 4.0);
        // Inject exact threshold ties in row 1 so lowest-index-wins tie-breaking is exercised!
        for (0..NB_A) |j| {
            sa[1 * NB_A + j] = if (j < 200) 10.0 + @as(f32, @floatFromInt(j)) * 0.01 else if (j < 620) 5.0 else -1.0;
        }
        // Inject negative zeros & identical values in row 2
        for (0..NB_A) |j| {
            sa[2 * NB_A + j] = if ((j & 1) == 0) -0.0 else 0.0;
        }

        // Case B: vb > 8192 (streaming multi-pass radix path)
        const NB_B: usize = 9000;
        const scores_b = try arena.allocTensor(&.{ 1, NB_B }, .float32);
        const ids_b = try arena.allocTensor(&.{ 1, KTOP }, .int32);
        const sb_h = scores_b.hostSlice(f32).?;
        fillRandomF32(sb_h, 0xA778_512B, 8.0);
        for (400..440) |j| sb_h[j] = 12.5; // exact tie group in streaming path

        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            // q_offset = 99 -> row 0: vb=25, row 1: vb=25, row 2: vb=25 (all <= 512)
            _ = try attn.bf16.encodeQsaSelectTopK(
                ctx.dev,
                &ctx.pipelines,
                &enc,
                .{ .scores = scores_a, .ids = ids_a_short },
                .{ .q_offset = 99, .ratio = RATIO },
            );
            // q_offset = 2800 -> vb = 700 > 512 (fast path)
            _ = try attn.bf16.encodeQsaSelectTopK(
                ctx.dev,
                &ctx.pipelines,
                &enc,
                .{ .scores = scores_a, .ids = ids_a_fast },
                .{ .q_offset = 2800, .ratio = RATIO },
            );
            // q_offset = 36000 -> vb = 9000 > 8192 (streaming path)
            _ = try attn.bf16.encodeQsaSelectTopK(
                ctx.dev,
                &ctx.pipelines,
                &enc,
                .{ .scores = scores_b, .ids = ids_b },
                .{ .q_offset = 36000, .ratio = RATIO },
            );
            enc.end();
            _ = try cb.commitAndWait();
        }

        var ref_ids: [KTOP]i32 = undefined;
        const got_short = ids_a_short.hostSlice(i32).?;
        const got_fast = ids_a_fast.hostSlice(i32).?;
        for (0..SEQ_A) |row| {
            try refServedQsaSelectTopKRow(std.testing.allocator, sa[row * NB_A .. (row + 1) * NB_A], 99, row, RATIO, &ref_ids);
            try std.testing.expectEqualSlices(i32, &ref_ids, got_short[row * KTOP .. (row + 1) * KTOP]);

            try refServedQsaSelectTopKRow(std.testing.allocator, sa[row * NB_A .. (row + 1) * NB_A], 2800, row, RATIO, &ref_ids);
            try std.testing.expectEqualSlices(i32, &ref_ids, got_fast[row * KTOP .. (row + 1) * KTOP]);
        }

        try refServedQsaSelectTopKRow(std.testing.allocator, sb_h, 36000, 0, RATIO, &ref_ids);
        try std.testing.expectEqualSlices(i32, &ref_ids, ids_b.hostSlice(i32).?[0..KTOP]);
        std.debug.print("[turbonax gpu-parity attn] Served QsaSelectTopK (K=512: short, fast<=8192, streaming>8192) PASS\n", .{});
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
