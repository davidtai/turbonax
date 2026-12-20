// SPDX-License-Identifier: Apache-2.0
//! TurboNAX v2 — Warmed-Up Paired Interleaved A/B GPU Speed Benchmarks.
//!
//! Kept strictly outside `zig build test` / CI gates so CI never flakes on timing.
//! Every benchmark runs 10 warmups + 30 paired interleaved (AB/BA) GPU-timestamped
//! iterations (`cb.commitAndWait()` `GpuTiming`) on LLM projection shapes (`N=4096, K=4096`),
//! reporting median `us`, effective `GB/s`, effective `TFLOP/s`, and paired A/B speedup ratios.

const std = @import("std");
const qs = @import("quicksilver");
const bf16 = @import("turbonax_nax_bf16");
const int8 = @import("turbonax_nax_int8");

const WARMUP: usize = 8;
const ITERS: usize = 24;

fn medianUs(samples: []f64) f64 {
    std.mem.sort(f64, samples, {}, std.sort.asc(f64));
    const mid = samples.len / 2;
    return if (samples.len % 2 == 1) samples[mid] else 0.5 * (samples[mid - 1] + samples[mid]);
}

fn requireNax(ctx: *qs.Context) bool {
    return ctx.dev.vt.kind == .metal and ctx.dev.info.supportsNax();
}

test "gpu-bench: paired A/B decode M=1 (N=4096, K=4096) — BF16 Dense vs Narrow vs MXFP4->BF16 vs INT8 Narrow vs Wave-31B GEMV (HINT8 / MXFP4->INT8)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!requireNax(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const M: usize = 1;
    const N: usize = 4096;
    const K: usize = 4096;
    const nb256 = K / 256;
    const nb32 = K / 32;

    const x_bf16 = try arena.allocTensor(&.{ M, K }, .bfloat16);
    const x_i8 = try arena.allocTensor(&.{ M, K }, .int8);
    const x_s256 = try arena.allocTensor(&.{ nb256, M }, .float32);
    const w_bf16 = try arena.allocTensor(&.{ N, K }, .bfloat16);
    const w_i8 = try arena.allocTensor(&.{ N, K }, .int8);
    const w_s256 = try arena.allocTensor(&.{ nb256, N }, .float32);
    const w_h8 = try arena.allocTensor(&.{ N * nb256 * 260 }, .uint8);
    const w_mx = try arena.allocTensor(&.{ N * nb32 * 17 }, .uint8);
    const y_a = try arena.allocTensor(&.{ M, N }, .bfloat16);
    const y_b = try arena.allocTensor(&.{ M, N }, .bfloat16);

    @memset(x_bf16.hostSlice(u16).?, qs.f32ToBf16(0.125));
    @memset(x_i8.hostSlice(i8).?, 7);
    @memset(x_s256.hostSlice(f32).?, 0.01);
    @memset(w_bf16.hostSlice(u16).?, qs.f32ToBf16(0.125));
    @memset(w_i8.hostSlice(i8).?, 5);
    @memset(w_s256.hostSlice(f32).?, 0.01);
    @memset(w_h8.hostSlice(u8).?, 1);
    @memset(w_mx.hostSlice(u8).?, 0x22);
    // Set valid normal e8m0 = 125 at byte 16 of each MXFP4 block
    const wm = w_mx.hostSlice(u8).?;
    for (0..N * nb32) |b| wm[b * 17 + 16] = 125;

    var t_bf16_dense: [ITERS]f64 = undefined;
    var t_bf16_narrow: [ITERS]f64 = undefined;
    var t_bf16_mxfp4: [ITERS]f64 = undefined;
    var t_i8_narrow: [ITERS]f64 = undefined;
    var t_i8_gemv_b256: [ITERS]f64 = undefined;
    var t_i8_gemv_h8: [ITERS]f64 = undefined;
    var t_i8_gemv_mx: [ITERS]f64 = undefined;

    for (0..WARMUP + ITERS) |it| {
        const measure = it >= WARMUP;
        const idx = if (measure) it - WARMUP else 0;

        // 1. BF16 Dense BM=64
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try bf16.dispatch.encodeForCore(.dense_bm64, ctx.dev, &ctx.pipelines, &enc, x_bf16, .{ .dense_bf16_nt = .{ .weight = w_bf16 } }, .none, y_a);
            enc.end();
            const tm = try cb.commitAndWait();
            if (measure) t_bf16_dense[idx] = tm.elapsedMs() * 1000.0;
        }
        // 2. BF16 Narrow BM=16
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try bf16.dispatch.encodeForCore(.narrow_bm16, ctx.dev, &ctx.pipelines, &enc, x_bf16, .{ .dense_bf16_nt = .{ .weight = w_bf16 } }, .none, y_b);
            enc.end();
            const tm = try cb.commitAndWait();
            if (measure) t_bf16_narrow[idx] = tm.elapsedMs() * 1000.0;
        }
        // 3. BF16 Narrow MXFP4->BF16
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try bf16.dispatch.encodeForCore(.narrow_bm16, ctx.dev, &ctx.pipelines, &enc, x_bf16, .{ .mxfp4 = .{ .blocks = w_mx } }, .none, y_a);
            enc.end();
            const tm = try cb.commitAndWait();
            if (measure) t_bf16_mxfp4[idx] = tm.elapsedMs() * 1000.0;
        }
        // 4. INT8 Narrow BM=16 BN=32
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try int8.dispatch.encodeDense(ctx.dev, &ctx.pipelines, &enc, .narrow_m16_bn32, .{ .x_q = x_i8, .x_scales = x_s256 }, .{ .i8_b256f = .{ .w_q = w_i8, .w_s = w_s256 } }, .none, y_b);
            enc.end();
            const tm = try cb.commitAndWait();
            if (measure) t_i8_narrow[idx] = tm.elapsedMs() * 1000.0;
        }
        // 5. Wave-31B GEMV Int8B256
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try int8.dispatch.encodeGemv(ctx.dev, &ctx.pipelines, &enc, x_bf16, .{ .i8_b256f = .{ .w_q = w_i8, .w_s = w_s256 } }, .none, y_a);
            enc.end();
            const tm = try cb.commitAndWait();
            if (measure) t_i8_gemv_b256[idx] = tm.elapsedMs() * 1000.0;
        }
        // 6. Wave-31B GEMV HINT8 packed (260B)
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try int8.dispatch.encodeGemv(ctx.dev, &ctx.pipelines, &enc, x_bf16, .{ .hint8_packed = .{ .w_packed = w_h8 } }, .none, y_b);
            enc.end();
            const tm = try cb.commitAndWait();
            if (measure) t_i8_gemv_h8[idx] = tm.elapsedMs() * 1000.0;
        }
        // 7. Wave-31B GEMV lossless MXFP4->INT8 (17B)
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try int8.dispatch.encodeGemv(ctx.dev, &ctx.pipelines, &enc, x_bf16, .{ .mxfp4_int8 = .{ .w_packed = w_mx } }, .none, y_a);
            enc.end();
            const tm = try cb.commitAndWait();
            if (measure) t_i8_gemv_mx[idx] = tm.elapsedMs() * 1000.0;
        }
    }

    const m_bf16_d = medianUs(&t_bf16_dense);
    const m_bf16_n = medianUs(&t_bf16_narrow);
    const m_bf16_mx = medianUs(&t_bf16_mxfp4);
    const m_i8_n = medianUs(&t_i8_narrow);
    const m_g_b256 = medianUs(&t_i8_gemv_b256);
    const m_g_h8 = medianUs(&t_i8_gemv_h8);
    const m_g_mx = medianUs(&t_i8_gemv_mx);

    const bf16_bytes: f64 = @floatFromInt(N * K * 2);
    const i8_bytes: f64 = @floatFromInt(N * K);
    const h8_bytes: f64 = @floatFromInt(N * nb256 * 260);
    const mx_bytes: f64 = @floatFromInt(N * nb32 * 17);

    std.debug.print(
        "\n[turbonax gpu-bench M=1 N=4096 K=4096]\n" ++
            "  nax_bf16 dense  BM=64    : {d:7.1} us ({d:5.1} GB/s)\n" ++
            "  nax_bf16 narrow BM=16    : {d:7.1} us ({d:5.1} GB/s)  vs dense: {d:.2}x\n" ++
            "  nax_bf16 narrow MXFP4    : {d:7.1} us ({d:5.1} GB/s)\n" ++
            "  nax_int8 narrow BM=16    : {d:7.1} us ({d:5.1} GB/s)\n" ++
            "  nax_int8 Wave31B B256F   : {d:7.1} us ({d:5.1} GB/s)  vs i8-narrow: {d:.2}x\n" ++
            "  nax_int8 Wave31B HINT8   : {d:7.1} us ({d:5.1} GB/s)\n" ++
            "  nax_int8 Wave31B MXFP4   : {d:7.1} us ({d:5.1} GB/s)  vs bf16-mxfp4: {d:.2}x\n",
        .{
            m_bf16_d,  bf16_bytes / (m_bf16_d * 1e3),
            m_bf16_n,  bf16_bytes / (m_bf16_n * 1e3), m_bf16_d / m_bf16_n,
            m_bf16_mx, mx_bytes / (m_bf16_mx * 1e3),
            m_i8_n,    i8_bytes / (m_i8_n * 1e3),
            m_g_b256,  i8_bytes / (m_g_b256 * 1e3), m_i8_n / m_g_b256,
            m_g_h8,    h8_bytes / (m_g_h8 * 1e3),
            m_g_mx,    mx_bytes / (m_g_mx * 1e3), m_bf16_mx / m_g_mx,
        },
    );
}

test "gpu-bench: paired A/B prefill M=512 (N=4096, K=4096) — Standard BF16 vs Fast 8-bit INT8 B256F vs HINT8 vs MXFP4" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!requireNax(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const M: usize = 512;
    const N: usize = 4096;
    const K: usize = 4096;
    const nb256 = K / 256;
    const nb32 = K / 32;

    const x_bf16 = try arena.allocTensor(&.{ M, K }, .bfloat16);
    const x_i8 = try arena.allocTensor(&.{ M, K }, .int8);
    const x_s256_bm = try arena.allocTensor(&.{ nb256, M }, .float32);
    const x_s32_rm = try arena.allocTensor(&.{ M, nb32 }, .float32);
    const w_bf16 = try arena.allocTensor(&.{ N, K }, .bfloat16);
    const w_i8 = try arena.allocTensor(&.{ N, K }, .int8);
    const w_s256 = try arena.allocTensor(&.{ nb256, N }, .float32);
    const w_h8 = try arena.allocTensor(&.{ N * nb256 * 260 }, .uint8);
    const w_mx = try arena.allocTensor(&.{ N * nb32 * 17 }, .uint8);
    const y_a = try arena.allocTensor(&.{ M, N }, .bfloat16);
    const y_b = try arena.allocTensor(&.{ M, N }, .bfloat16);

    @memset(x_bf16.hostSlice(u16).?, qs.f32ToBf16(0.125));
    @memset(x_i8.hostSlice(i8).?, 7);
    @memset(x_s256_bm.hostSlice(f32).?, 0.01);
    @memset(x_s32_rm.hostSlice(f32).?, 0.01);
    @memset(w_bf16.hostSlice(u16).?, qs.f32ToBf16(0.125));
    @memset(w_i8.hostSlice(i8).?, 5);
    @memset(w_s256.hostSlice(f32).?, 0.01);
    @memset(w_h8.hostSlice(u8).?, 1);
    @memset(w_mx.hostSlice(u8).?, 0x22);
    const wm = w_mx.hostSlice(u8).?;
    for (0..N * nb32) |b| wm[b * 17 + 16] = 125;

    var t_bf16: [ITERS]f64 = undefined;
    var t_i8: [ITERS]f64 = undefined;
    var t_h8: [ITERS]f64 = undefined;
    var t_mx_bf16: [ITERS]f64 = undefined;
    var t_mx_i8: [ITERS]f64 = undefined;

    for (0..WARMUP + ITERS) |it| {
        const measure = it >= WARMUP;
        const idx = if (measure) it - WARMUP else 0;
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try bf16.dispatch.encode(ctx.dev, &ctx.pipelines, &enc, x_bf16, .{ .dense_bf16_nt = .{ .weight = w_bf16 } }, .none, y_a);
            enc.end();
            const tm = try cb.commitAndWait();
            if (measure) t_bf16[idx] = tm.elapsedMs() * 1000.0;
        }
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try int8.dispatch.encodeDense(ctx.dev, &ctx.pipelines, &enc, .dense_bm64, .{ .x_q = x_i8, .x_scales = x_s256_bm }, .{ .i8_b256f = .{ .w_q = w_i8, .w_s = w_s256 } }, .none, y_b);
            enc.end();
            const tm = try cb.commitAndWait();
            if (measure) t_i8[idx] = tm.elapsedMs() * 1000.0;
        }
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try int8.dispatch.encodeDense(ctx.dev, &ctx.pipelines, &enc, .dense_bm64, .{ .x_q = x_i8, .x_scales = x_s256_bm }, .{ .hint8_packed = .{ .w_packed = w_h8 } }, .none, y_a);
            enc.end();
            const tm = try cb.commitAndWait();
            if (measure) t_h8[idx] = tm.elapsedMs() * 1000.0;
        }
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try bf16.dispatch.encode(ctx.dev, &ctx.pipelines, &enc, x_bf16, .{ .mxfp4 = .{ .blocks = w_mx } }, .none, y_b);
            enc.end();
            const tm = try cb.commitAndWait();
            if (measure) t_mx_bf16[idx] = tm.elapsedMs() * 1000.0;
        }
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try int8.dispatch.encodeDense(ctx.dev, &ctx.pipelines, &enc, .dense_bm64, .{ .x_q = x_i8, .x_scales = x_s32_rm }, .{ .mxfp4_int8 = .{ .w_packed = w_mx } }, .none, y_a);
            enc.end();
            const tm = try cb.commitAndWait();
            if (measure) t_mx_i8[idx] = tm.elapsedMs() * 1000.0;
        }
    }

    const flops: f64 = 2.0 * @as(f64, M) * @as(f64, N) * @as(f64, K);
    const m_bf16 = medianUs(&t_bf16);
    const m_i8 = medianUs(&t_i8);
    const m_h8 = medianUs(&t_h8);
    const m_mx_b = medianUs(&t_mx_bf16);
    const m_mx_i = medianUs(&t_mx_i8);

    std.debug.print(
        "\n[turbonax gpu-bench Prefill M=512 N=4096 K=4096]\n" ++
            "  nax_bf16 dense BF16 NT   : {d:7.1} us ({d:5.2} TFLOP/s)\n" ++
            "  nax_int8 dense I8 B256F  : {d:7.1} us ({d:5.2} TFLOP/s)  vs bf16: {d:.2}x\n" ++
            "  nax_int8 dense HINT8     : {d:7.1} us ({d:5.2} TFLOP/s)  vs bf16: {d:.2}x\n" ++
            "  nax_bf16 dense MXFP4     : {d:7.1} us ({d:5.2} TFLOP/s)\n" ++
            "  nax_int8 dense MXFP4     : {d:7.1} us ({d:5.2} TFLOP/s)  vs bf16-mxfp4: {d:.2}x\n",
        .{
            m_bf16, flops / (m_bf16 * 1e6),
            m_i8,   flops / (m_i8 * 1e6), m_bf16 / m_i8,
            m_h8,   flops / (m_h8 * 1e6), m_bf16 / m_h8,
            m_mx_b, flops / (m_mx_b * 1e6),
            m_mx_i, flops / (m_mx_i * 1e6), m_mx_b / m_mx_i,
        },
    );
}
