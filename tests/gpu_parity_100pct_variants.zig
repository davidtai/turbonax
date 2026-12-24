// SPDX-License-Identifier: Apache-2.0
//! TurboNAX v2 — Live Apple10 M5 Max GPU f64 Parity Tests for Remaining Kept Graph Variants.
//!
//! Covers additional kept variants from the 57-graph catalog:
//!   Test 1 (`turbonax_nax_bf16`):
//!     - `nax_bf16_moe_q4_g64_bf16`
//!     - `nax_bf16_moe_q4_g64_scatter_det_i32` + `nax_int8_moe_det_i32_finalize_bf16`
//!   Test 2 (`turbonax_nax_int8`):
//!     - `nax_int8_gemm_i8_b256f_bf16` (M>64, N>128 partial edge)
//!     - `nax_int8_narrow_m16_bn64_bf16` (4-SG K-split TG reduction)
//!     - `nax_int8_gemv_hint4l_g16_m1_bf16` (non-multiple BN=8 live_n guard + odd nb256=3 tail)
//!     - `nax_int8_moe_hint4l_g16_bf16`
//!     - `nax_int8_moe_hint4l_g16_scatter_det_i32` + `nax_int8_moe_det_i32_finalize_bf16`

const std = @import("std");
const qs = @import("quicksilver");
const bf16 = @import("turbonax_nax_bf16");
const int8 = @import("turbonax_nax_int8");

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

// ============================================================================
// Test 1: Kept `turbonax_nax_bf16` MoE Q4_G64 Variants
// ============================================================================

test "gpu-parity-100pct nax_bf16: MoE Q4_G64 grouped & deterministic DET_I32 scatter" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!requireNaxDevice(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    const E: usize = 4;
    const T_TOK: usize = 20;
    const N: usize = 192; // 3 BN=64 tiles
    const K: usize = 256; // 4 Q4 G64 groups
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

    const wq = try arena.allocTensor(&.{ E * N, K / 8 }, .uint32);
    const ws = try arena.allocTensor(&.{ E * N, n_grp }, .bfloat16);
    const wb = try arena.allocTensor(&.{ E * N, n_grp }, .bfloat16);
    const y_q4_grp = try arena.allocTensor(&.{ total, N }, .bfloat16);
    const y_q4_acc = try arena.allocTensor(&.{ T_TOK, N }, .int32);
    const y_q4_hi = try arena.allocTensor(&.{ T_TOK, N }, .int32);
    const y_q4_ovf = try arena.allocTensor(&.{1}, .uint32);
    const y_q4_rovf = try arena.allocTensor(&.{(T_TOK + 31) / 32}, .uint32);
    const y_q4_scat = try arena.allocTensor(&.{ T_TOK, N }, .bfloat16);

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
    for (wq.hostSlice(u32).?) |*v| v.* = r.int(u32);
    fillRandomBf16(ws.hostSlice(u16).?, 0x100B_0504, 0.08);
    fillRandomBf16(wb.hostSlice(u16).?, 0x100B_0505, 0.25);
    @memset(y_q4_acc.hostSlice(i32).?, 0);
    @memset(y_q4_hi.hostSlice(i32).?, 0);
    @memset(y_q4_ovf.hostSlice(u32).?, 0);
    @memset(y_q4_rovf.hostSlice(u32).?, 0);

    const routing: bf16.moe_dispatch.MoeRoutingSpec = .{
        .expert_offsets = expert_offsets,
        .token_indices = token_indices,
    };
    const q4_weight: bf16.moe_dispatch.MoeWeightSpec = .{
        .mlx_q4_g64 = .{ .qweight = wq, .scales = ws, .biases = wb },
    };

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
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
        .{ .det_i32_scatter = .{ .scatter_indices = scatter_indices, .route_weights = route_weights, .y_hi = y_q4_hi, .y_ovf = y_q4_ovf, .y_row_ovf = y_q4_rovf } },
        y_q4_acc,
        max_tiles,
    );
    enc.memoryBarrierBuffers();
    _ = try int8.moe_det_i32.encodeDetI32FinalizePlain(ctx.dev, &ctx.pipelines, &enc, .{
        .y_acc = y_q4_acc,
        .y_hi = y_q4_hi,
        .y_ovf = y_q4_ovf,
        .y_row_ovf = y_q4_rovf,
        .y_out = y_q4_scat,
    });
    try std.testing.expectEqual(bf16.moe_dispatch.MoeGraphId.moe_q4_g64_bf16, res_q4_grp.plan.selection.graph_id);
    try std.testing.expectEqual(bf16.moe_dispatch.MoeGraphId.moe_q4_g64_scatter_det_i32, res_q4_scat.plan.selection.graph_id);
    enc.end();
    _ = try cb.commitAndWait();

    const xh = x.hostSlice(u16).?;
    const wqh = wq.hostSlice(u32).?;
    const wsh = ws.hostSlice(u16).?;
    const wbh = wb.hostSlice(u16).?;
    const yqgh = y_q4_grp.hostSlice(u16).?;
    const yqsh = y_q4_scat.hostSlice(u16).?;

    const ref_scat = try std.testing.allocator.alloc(f64, T_TOK * N);
    defer std.testing.allocator.free(ref_scat);
    @memset(ref_scat, 0.0);

    var max_err_q4g: f64 = 0.0;
    for (0..E) |e| {
        for (offsets[e]..offsets[e + 1]) |row| {
            const tok = ti[row];
            for (0..N) |n| {
                var acc_q4: f64 = 0.0;
                for (0..K) |k| {
                    const xv = @as(f64, qs.bf16ToF32(xh[tok * K + k]));
                    const g = k / 64;
                    const word = wqh[(e * N + n) * (K / 8) + (k / 8)];
                    const nib: u32 = (word >> @intCast((k % 8) * 4)) & 0xF;
                    const wv_q4_f = @as(f64, qs.bf16ToF32(wsh[(e * N + n) * n_grp + g])) * @as(f64, @floatFromInt(nib)) + @as(f64, qs.bf16ToF32(wbh[(e * N + n) * n_grp + g]));
                    const wv_q4 = @as(f64, qs.bf16ToF32(qs.f32ToBf16(@floatCast(wv_q4_f))));
                    acc_q4 += xv * wv_q4;
                }
                const err_q4g = @abs(@as(f64, qs.bf16ToF32(yqgh[row * N + n])) - acc_q4);
                if (err_q4g > max_err_q4g) max_err_q4g = err_q4g;
                try std.testing.expect(err_q4g <= @max(0.12, 0.03 * @abs(acc_q4)));

                ref_scat[si[row] * N + n] += acc_q4 * @as(f64, rw[row]);
            }
        }
    }
    var max_err_q4s: f64 = 0.0;
    for (0..T_TOK * N) |i| {
        const got_s = @as(f64, qs.bf16ToF32(yqsh[i]));
        const err_s = @abs(got_s - ref_scat[i]);
        if (err_s > max_err_q4s) max_err_q4s = err_s;
        try std.testing.expect(err_s <= @max(0.12, 0.03 * @abs(ref_scat[i])));
    }
    std.debug.print("[turbonax gpu-parity-100pct nax_bf16] MoE q4_g64 ({e:.3}) + q4_g64_scatter_det_i32 ({e:.3}) PASS\n", .{ max_err_q4g, max_err_q4s });
}

// ============================================================================
// Test 2: Kept `turbonax_nax_int8` Variants
// ============================================================================

test "gpu-parity-100pct nax_int8: dense B256F partial-N, narrow M16 BN=64, GEMV HINT4L tail, and MoE HINT4L (+det_i32 scatter)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!requireNaxDevice(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    // 1. nax_int8_gemm_i8_b256f_bf16 (M>64, N>128 partial edge)
    {
        try arena.reset();
        const M: usize = 67;
        const N: usize = 135;
        const K: usize = 512;
        const nb256: usize = K / 256;

        const x_q = try arena.allocTensor(&.{ M, K }, .int8);
        const x_s = try arena.allocTensor(&.{ nb256, M }, .float32);
        const w_q = try arena.allocTensor(&.{ N, K }, .int8);
        const w_s_b256 = try arena.allocTensor(&.{ nb256, N }, .float32);
        const y_b256 = try arena.allocTensor(&.{ M, N }, .bfloat16);

        fillRandomI8(x_q.hostSlice(i8).?, 0x1008_0001);
        fillRandomPosF32(x_s.hostSlice(f32).?, 0x1008_0002, 0.005, 0.02);
        fillRandomI8(w_q.hostSlice(i8).?, 0x1008_0003);
        fillRandomPosF32(w_s_b256.hostSlice(f32).?, 0x1008_0004, 0.005, 0.02);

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
        enc.end();
        _ = try cb.commitAndWait();

        const xh = x_q.hostSlice(i8).?;
        const xsh = x_s.hostSlice(f32).?;
        const wqh = w_q.hostSlice(i8).?;
        const wsbh = w_s_b256.hostSlice(f32).?;
        const ybh = y_b256.hostSlice(u16).?;
        var max_err_b: f64 = 0.0;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc_b256: f64 = 0.0;
                for (0..nb256) |b| {
                    var idot: i64 = 0;
                    for (0..256) |k| {
                        idot += @as(i64, xh[m * K + b * 256 + k]) * @as(i64, wqh[n * K + b * 256 + k]);
                    }
                    acc_b256 += @as(f64, @floatFromInt(idot)) * @as(f64, xsh[b * M + m]) * @as(f64, wsbh[b * N + n]);
                }
                const err_b = @abs(@as(f64, qs.bf16ToF32(ybh[m * N + n])) - acc_b256);
                if (err_b > max_err_b) max_err_b = err_b;
                try std.testing.expect(err_b <= @max(0.05, 0.02 * @abs(acc_b256)));
            }
        }
        std.debug.print("[turbonax gpu-parity-100pct nax_int8] dense i8_b256f ({e:.3}) PASS\n", .{max_err_b});
    }

    // 2. nax_int8_narrow_m16_bn64_bf16
    {
        try arena.reset();
        const M: usize = 7; // partial M < BM=16
        const N: usize = 128; // 2 tiles of BN=64
        const K: usize = 1024; // nb256=4 -> exercises all 4 simdgroups in 4-SG K-split TG reduction
        const nb256: usize = K / 256;

        const x_q = try arena.allocTensor(&.{ M, K }, .int8);
        const x_s = try arena.allocTensor(&.{ nb256, M }, .float32);
        const w_q = try arena.allocTensor(&.{ N, K }, .int8);
        const w_s = try arena.allocTensor(&.{ nb256, N }, .float32);
        const y_bn64 = try arena.allocTensor(&.{ M, N }, .bfloat16);

        fillRandomI8(x_q.hostSlice(i8).?, 0x1008_0101);
        fillRandomPosF32(x_s.hostSlice(f32).?, 0x1008_0102, 0.005, 0.02);
        fillRandomI8(w_q.hostSlice(i8).?, 0x1008_0103);
        fillRandomPosF32(w_s.hostSlice(f32).?, 0x1008_0104, 0.005, 0.02);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try int8.dispatch.encodeDense(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            .narrow_m16_bn64,
            .{ .x_q = x_q, .x_scales = x_s },
            .{ .i8_b256f = .{ .w_q = w_q, .w_s = w_s } },
            .none,
            y_bn64,
        );
        enc.end();
        _ = try cb.commitAndWait();

        const xh = x_q.hostSlice(i8).?;
        const xsh = x_s.hostSlice(f32).?;
        const wqh = w_q.hostSlice(i8).?;
        const wsh = w_s.hostSlice(f32).?;
        const y64h = y_bn64.hostSlice(u16).?;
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
                const err64 = @abs(@as(f64, qs.bf16ToF32(y64h[m * N + n])) - acc);
                if (err64 > max_err_64) max_err_64 = err64;
                try std.testing.expect(err64 <= @max(0.05, 0.02 * @abs(acc)));
            }
        }
        std.debug.print("[turbonax gpu-parity-100pct nax_int8] narrow_m16_bn64 ({e:.3}) PASS\n", .{max_err_64});
    }

    // 3. Wave-31B Decode GEMV: HINT4L G16 M=1 (non-multiple BN=8 live_n guard + odd nb256=3 tail)
    {
        try arena.reset();
        const N: usize = 133;
        const K: usize = 768;
        const nb256: usize = K / 256;

        const x1 = try arena.allocTensor(&.{ 1, K }, .bfloat16);
        const w_p4 = try arena.allocTensor(&.{ N, K / 2 }, .uint8);
        const ms_g16 = try arena.allocTensor(&.{ N, nb256 }, .uint64);
        const w_s = try arena.allocTensor(&.{ nb256, N }, .float32);
        const y_h4l = try arena.allocTensor(&.{ 1, N }, .bfloat16);

        fillRandomBf16(x1.hostSlice(u16).?, 0x1008_0201, 0.45);
        var prng = std.Random.DefaultPrng.init(0x1008_0202);
        const r = prng.random();
        for (w_p4.hostSlice(u8).?) |*b| b.* = r.int(u8);
        for (ms_g16.hostSlice(u64).?) |*v| v.* = r.int(u64);
        fillRandomPosF32(w_s.hostSlice(f32).?, 0x1008_0203, 0.005, 0.02);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try int8.dispatch.encodeGemv(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            x1,
            .{ .hint4l_g16 = .{ .w_packed = w_p4, .mscales = ms_g16, .w_s = w_s } },
            .none,
            y_h4l,
        );
        enc.end();
        _ = try cb.commitAndWait();

        const x1h = x1.hostSlice(u16).?;
        const wp = w_p4.hostSlice(u8).?;
        const m16 = ms_g16.hostSlice(u64).?;
        const wsh = w_s.hostSlice(f32).?;
        const yh4l = y_h4l.hostSlice(u16).?;
        var max_err_l: f64 = 0.0;
        for (0..N) |n| {
            var acc_l: f64 = 0.0;
            for (0..nb256) |b| {
                var bdot_l: f64 = 0.0;
                const mm16 = m16[n * nb256 + b];
                for (0..256) |k_in| {
                    const k_abs = b * 256 + k_in;
                    const byte = wp[n * (K / 2) + (k_abs >> 1)];
                    const nib: usize = if ((k_abs & 1) == 0) (byte & 0xF) else (byte >> 4);
                    const mod16: usize = @intCast((mm16 >> @intCast((k_in >> 4) * 4)) & 0xF);
                    const xv = @as(f64, qs.bf16ToF32(x1h[k_abs]));
                    bdot_l += xv * @as(f64, @floatFromInt(HINT4_G16_EXACT[mod16 * 16 + nib]));
                }
                acc_l += bdot_l * @as(f64, wsh[b * N + n]);
            }
            const err_l = @abs(@as(f64, qs.bf16ToF32(yh4l[n])) - acc_l);
            if (err_l > max_err_l) max_err_l = err_l;
            try std.testing.expect(err_l <= @max(0.06, 0.025 * @abs(acc_l)));
        }
        std.debug.print("[turbonax gpu-parity-100pct nax_int8] GEMV hint4l ({e:.3}) PASS\n", .{max_err_l});
    }

    // 4. MoE Grouped-GEMM: HINT4L G16 grouped + deterministic det_i32 scatter & finalize
    {
        try arena.reset();
        const E: usize = 4;
        const T_TOK: usize = 20;
        const N: usize = 136; // multiple of 8 for det_i32 finalize, non-multiple of BN=64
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
        const w_s = try arena.allocTensor(&.{ E, nb256, N }, .float32);

        const y_h4l_grp = try arena.allocTensor(&.{ total, N }, .bfloat16);
        const y_acc = try arena.allocTensor(&.{ T_TOK, N }, .int32);
        const y_hi = try arena.allocTensor(&.{ T_TOK, N }, .int32);
        const y_ovf = try arena.allocTensor(&.{1}, .uint32);
        const y_row_ovf = try arena.allocTensor(&.{(T_TOK + 31) / 32}, .uint32);
        const y_h4l_scat = try arena.allocTensor(&.{ T_TOK, N }, .bfloat16);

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
        fillRandomPosF32(w_s.hostSlice(f32).?, 0x1008_0303, 0.005, 0.02);
        @memset(y_acc.hostSlice(i32).?, 0);
        @memset(y_hi.hostSlice(i32).?, 0);
        @memset(y_ovf.hostSlice(u32).?, 0);
        @memset(y_row_ovf.hostSlice(u32).?, 0);

        const routing: int8.dispatch.MoeRoutingSpec = .{
            .expert_offsets = expert_offsets,
            .token_indices = token_indices,
        };
        const act: int8.dispatch.Int8ActSpec = .{ .x_q = x_q, .x_scales = x_s };
        const h4l_w: int8.dispatch.WeightSpec = .{ .hint4l_g16 = .{ .w_packed = w_p4, .mscales = ms_g16, .w_s = w_s } };

        {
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
                .y_out = y_h4l_scat,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const xh = x_q.hostSlice(i8).?;
        const xsh = x_s.hostSlice(f32).?;
        const wp4 = w_p4.hostSlice(u8).?;
        const m16 = ms_g16.hostSlice(u64).?;
        const wsh = w_s.hostSlice(f32).?;
        const yh4lg = y_h4l_grp.hostSlice(u16).?;
        const yh4ls = y_h4l_scat.hostSlice(u16).?;

        const ref_scat = try std.testing.allocator.alloc(f64, T_TOK * N);
        defer std.testing.allocator.free(ref_scat);
        @memset(ref_scat, 0.0);

        var max_err_4l: f64 = 0.0;
        for (0..E) |e| {
            for (offsets[e]..offsets[e + 1]) |row| {
                const tok = ti[row];
                for (0..N) |n| {
                    const en = e * N + n;
                    var acc_4l: f64 = 0.0;
                    for (0..nb256) |b| {
                        var idot_4l: i64 = 0;
                        const mm16 = m16[en * nb256 + b];
                        for (0..256) |k_in| {
                            const k_abs = b * 256 + k_in;
                            const xv: i64 = xh[tok * K + k_abs];
                            const byte = wp4[en * (K / 2) + (k_abs >> 1)];
                            const nib: usize = if ((k_abs & 1) == 0) (byte & 0xF) else (byte >> 4);
                            const mod16: usize = @intCast((mm16 >> @intCast((k_in >> 4) * 4)) & 0xF);
                            idot_4l += xv * @as(i64, HINT4_G16_EXACT[mod16 * 16 + nib]);
                        }
                        const xs_val = @as(f64, xsh[b * T_TOK + tok]);
                        const ws_val = @as(f64, wsh[(e * nb256 + b) * N + n]);
                        acc_4l += @as(f64, @floatFromInt(idot_4l)) * xs_val * ws_val;
                    }

                    const err_4l = @abs(@as(f64, qs.bf16ToF32(yh4lg[row * N + n])) - acc_4l);
                    if (err_4l > max_err_4l) max_err_4l = err_4l;
                    try std.testing.expect(err_4l <= @max(0.06, 0.025 * @abs(acc_4l)));

                    ref_scat[si[row] * N + n] += acc_4l * @as(f64, rw[row]);
                }
            }
        }
        var max_err_4ls: f64 = 0.0;
        for (0..T_TOK * N) |i| {
            const err_s = @abs(@as(f64, qs.bf16ToF32(yh4ls[i])) - ref_scat[i]);
            if (err_s > max_err_4ls) max_err_4ls = err_s;
            try std.testing.expect(err_s <= @max(0.06, 0.025 * @abs(ref_scat[i])));
        }
        std.debug.print(
            "[turbonax gpu-parity-100pct nax_int8] MoE hint4l ({e:.3}) + det_i32 scatter ({e:.3}) PASS\n",
            .{ max_err_4l, max_err_4ls },
        );
    }
}
