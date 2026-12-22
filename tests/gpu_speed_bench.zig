// SPDX-License-Identifier: Apache-2.0
//! TurboNAX v2 — Warmed-Up Paired Interleaved A/B GPU Speed Benchmarks.
//!
//! Kept strictly outside `zig build test` / CI gates so CI never flakes on timing.
//! Benchmarks ONLY kept graphs from the 57-graph catalog (`gemm_nt_bf16`, `narrow_nt_bf16`,
//! `gemm_q4_g64_bf16`, `gemm_i8_b256f_bf16`, `gemm_hint4l_g16_bf16`, `narrow_m16_bn64_bf16`,
//! `gemv_i8_b256f_m1_bf16`, `gemv_hint4l_g16_m1_bf16`) on LLM projection shapes (`N=4096, K=4096`).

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

test "gpu-bench: paired A/B decode M=1 (N=4096, K=4096) — BF16 Dense vs Narrow vs Q4_G64 vs INT8 Narrow (BN=64) vs Wave-31B GEMV (B256F / HINT4L G16)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!requireNax(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const M: usize = 1;
    const N: usize = 4096;
    const K: usize = 4096;
    const nb256 = K / 256;
    const n_grp64 = K / 64;

    const x_bf16 = try arena.allocTensor(&.{ M, K }, .bfloat16);
    const x_i8 = try arena.allocTensor(&.{ M, K }, .int8);
    const x_s256 = try arena.allocTensor(&.{ nb256, M }, .float32);
    const w_bf16 = try arena.allocTensor(&.{ N, K }, .bfloat16);
    const w_q4 = try arena.allocTensor(&.{ N, K / 8 }, .uint32);
    const w_q4_s = try arena.allocTensor(&.{ N, n_grp64 }, .bfloat16);
    const w_q4_b = try arena.allocTensor(&.{ N, n_grp64 }, .bfloat16);
    const w_i8 = try arena.allocTensor(&.{ N, K }, .int8);
    const w_s256 = try arena.allocTensor(&.{ nb256, N }, .float32);
    const w_p4 = try arena.allocTensor(&.{ N, K / 2 }, .uint8);
    const w_ms16 = try arena.allocTensor(&.{ N, nb256 }, .uint64);
    const y_a = try arena.allocTensor(&.{ M, N }, .bfloat16);
    const y_b = try arena.allocTensor(&.{ M, N }, .bfloat16);

    @memset(x_bf16.hostSlice(u16).?, qs.f32ToBf16(0.125));
    @memset(x_i8.hostSlice(i8).?, 7);
    @memset(x_s256.hostSlice(f32).?, 0.01);
    @memset(w_bf16.hostSlice(u16).?, qs.f32ToBf16(0.125));
    @memset(w_q4.hostSlice(u32).?, 0x7654_3210);
    @memset(w_q4_s.hostSlice(u16).?, qs.f32ToBf16(0.05));
    @memset(w_q4_b.hostSlice(u16).?, qs.f32ToBf16(-0.25));
    @memset(w_i8.hostSlice(i8).?, 5);
    @memset(w_s256.hostSlice(f32).?, 0.01);
    @memset(w_p4.hostSlice(u8).?, 0x5A);
    @memset(w_ms16.hostSlice(u64).?, 0x0123_4567_89AB_CDEF);

    var t_bf16_dense: [ITERS]f64 = undefined;
    var t_bf16_narrow: [ITERS]f64 = undefined;
    var t_bf16_q4: [ITERS]f64 = undefined;
    var t_i8_narrow: [ITERS]f64 = undefined;
    var t_i8_gemv_b256: [ITERS]f64 = undefined;
    var t_i8_gemv_h4l: [ITERS]f64 = undefined;

    for (0..WARMUP + ITERS) |it| {
        const measure = it >= WARMUP;
        const idx = if (measure) it - WARMUP else 0;

        // 1. BF16 Dense BM=64 (`gemm_nt_bf16`)
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try bf16.dispatch.encodeForCore(.dense_bm64, ctx.dev, &ctx.pipelines, &enc, x_bf16, .{ .dense_bf16_nt = .{ .weight = w_bf16 } }, .none, y_a);
            enc.end();
            const tm = try cb.commitAndWait();
            if (measure) t_bf16_dense[idx] = tm.elapsedMs() * 1000.0;
        }
        // 2. BF16 Narrow BM=16 (`narrow_nt_bf16`)
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try bf16.dispatch.encodeForCore(.narrow_bm16, ctx.dev, &ctx.pipelines, &enc, x_bf16, .{ .dense_bf16_nt = .{ .weight = w_bf16 } }, .none, y_b);
            enc.end();
            const tm = try cb.commitAndWait();
            if (measure) t_bf16_narrow[idx] = tm.elapsedMs() * 1000.0;
        }
        // 3. BF16 Dense MLX Q4 G64 (`gemm_q4_g64_bf16`)
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try bf16.dispatch.encodeForCore(.dense_bm64, ctx.dev, &ctx.pipelines, &enc, x_bf16, .{ .mlx_q4_g64 = .{ .qweight = w_q4, .scales = w_q4_s, .biases = w_q4_b } }, .none, y_a);
            enc.end();
            const tm = try cb.commitAndWait();
            if (measure) t_bf16_q4[idx] = tm.elapsedMs() * 1000.0;
        }
        // 4. INT8 Narrow BM=16 BN=64 (`narrow_m16_bn64_bf16`)
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try int8.dispatch.encodeDense(ctx.dev, &ctx.pipelines, &enc, .narrow_m16_bn64, .{ .x_q = x_i8, .x_scales = x_s256 }, .{ .i8_b256f = .{ .w_q = w_i8, .w_s = w_s256 } }, .none, y_b);
            enc.end();
            const tm = try cb.commitAndWait();
            if (measure) t_i8_narrow[idx] = tm.elapsedMs() * 1000.0;
        }
        // 5. Wave-31B GEMV Int8B256 (`gemv_i8_b256f_m1_bf16`)
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try int8.dispatch.encodeGemv(ctx.dev, &ctx.pipelines, &enc, x_bf16, .{ .i8_b256f = .{ .w_q = w_i8, .w_s = w_s256 } }, .none, y_a);
            enc.end();
            const tm = try cb.commitAndWait();
            if (measure) t_i8_gemv_b256[idx] = tm.elapsedMs() * 1000.0;
        }
        // 6. Wave-31B GEMV HINT4L G16 (`gemv_hint4l_g16_m1_bf16`)
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try int8.dispatch.encodeGemv(ctx.dev, &ctx.pipelines, &enc, x_bf16, .{ .hint4l_g16 = .{ .w_packed = w_p4, .mscales = w_ms16, .w_s = w_s256 } }, .none, y_b);
            enc.end();
            const tm = try cb.commitAndWait();
            if (measure) t_i8_gemv_h4l[idx] = tm.elapsedMs() * 1000.0;
        }
    }

    const m_bf16_d = medianUs(&t_bf16_dense);
    const m_bf16_n = medianUs(&t_bf16_narrow);
    const m_bf16_q4 = medianUs(&t_bf16_q4);
    const m_i8_n = medianUs(&t_i8_narrow);
    const m_g_b256 = medianUs(&t_i8_gemv_b256);
    const m_g_h4l = medianUs(&t_i8_gemv_h4l);

    const bf16_bytes: f64 = @floatFromInt(N * K * 2);
    const q4_bytes: f64 = @floatFromInt(N * (K / 2) + N * n_grp64 * 4);
    const i8_bytes: f64 = @floatFromInt(N * K + nb256 * N * 4);
    const h4l_bytes: f64 = @floatFromInt(N * (K / 2) + N * nb256 * 12);

    std.debug.print(
        "\n[turbonax gpu-bench M=1 N=4096 K=4096]\n" ++
            "  nax_bf16 dense  BM=64    : {d:7.1} us ({d:5.1} GB/s)\n" ++
            "  nax_bf16 narrow BM=16    : {d:7.1} us ({d:5.1} GB/s)  vs dense: {d:.2}x\n" ++
            "  nax_bf16 dense  Q4_G64   : {d:7.1} us ({d:5.1} GB/s)\n" ++
            "  nax_int8 narrow BN=64    : {d:7.1} us ({d:5.1} GB/s)\n" ++
            "  nax_int8 Wave31B B256F   : {d:7.1} us ({d:5.1} GB/s)  vs i8-narrow: {d:.2}x\n" ++
            "  nax_int8 Wave31B HINT4L  : {d:7.1} us ({d:5.1} GB/s)  vs bf16-q4: {d:.2}x\n",
        .{
            m_bf16_d,  bf16_bytes / (m_bf16_d * 1e3),
            m_bf16_n,  bf16_bytes / (m_bf16_n * 1e3), m_bf16_d / m_bf16_n,
            m_bf16_q4, q4_bytes / (m_bf16_q4 * 1e3),
            m_i8_n,    i8_bytes / (m_i8_n * 1e3),
            m_g_b256,  i8_bytes / (m_g_b256 * 1e3),   m_i8_n / m_g_b256,
            m_g_h4l,   h4l_bytes / (m_g_h4l * 1e3),   m_bf16_q4 / m_g_h4l,
        },
    );
}

test "gpu-bench: paired A/B prefill M=512 (N=4096, K=4096) — Standard BF16 vs Q4_G64 vs Fast 8-bit INT8 B256F vs HINT4L G16" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!requireNax(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const M: usize = 512;
    const N: usize = 4096;
    const K: usize = 4096;
    const nb256 = K / 256;
    const n_grp64 = K / 64;

    const x_bf16 = try arena.allocTensor(&.{ M, K }, .bfloat16);
    const x_i8 = try arena.allocTensor(&.{ M, K }, .int8);
    const x_s256_bm = try arena.allocTensor(&.{ nb256, M }, .float32);
    const w_bf16 = try arena.allocTensor(&.{ N, K }, .bfloat16);
    const w_q4 = try arena.allocTensor(&.{ N, K / 8 }, .uint32);
    const w_q4_s = try arena.allocTensor(&.{ N, n_grp64 }, .bfloat16);
    const w_q4_b = try arena.allocTensor(&.{ N, n_grp64 }, .bfloat16);
    const w_i8 = try arena.allocTensor(&.{ N, K }, .int8);
    const w_s256 = try arena.allocTensor(&.{ nb256, N }, .float32);
    const w_p4 = try arena.allocTensor(&.{ N, K / 2 }, .uint8);
    const w_ms16 = try arena.allocTensor(&.{ N, nb256 }, .uint64);
    const y_a = try arena.allocTensor(&.{ M, N }, .bfloat16);
    const y_b = try arena.allocTensor(&.{ M, N }, .bfloat16);

    @memset(x_bf16.hostSlice(u16).?, qs.f32ToBf16(0.125));
    @memset(x_i8.hostSlice(i8).?, 7);
    @memset(x_s256_bm.hostSlice(f32).?, 0.01);
    @memset(w_bf16.hostSlice(u16).?, qs.f32ToBf16(0.125));
    @memset(w_q4.hostSlice(u32).?, 0x7654_3210);
    @memset(w_q4_s.hostSlice(u16).?, qs.f32ToBf16(0.05));
    @memset(w_q4_b.hostSlice(u16).?, qs.f32ToBf16(-0.25));
    @memset(w_i8.hostSlice(i8).?, 5);
    @memset(w_s256.hostSlice(f32).?, 0.01);
    @memset(w_p4.hostSlice(u8).?, 0x5A);
    @memset(w_ms16.hostSlice(u64).?, 0x0123_4567_89AB_CDEF);

    var t_bf16: [ITERS]f64 = undefined;
    var t_q4: [ITERS]f64 = undefined;
    var t_i8: [ITERS]f64 = undefined;
    var t_h4l: [ITERS]f64 = undefined;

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
            _ = try bf16.dispatch.encode(ctx.dev, &ctx.pipelines, &enc, x_bf16, .{ .mlx_q4_g64 = .{ .qweight = w_q4, .scales = w_q4_s, .biases = w_q4_b } }, .none, y_b);
            enc.end();
            const tm = try cb.commitAndWait();
            if (measure) t_q4[idx] = tm.elapsedMs() * 1000.0;
        }
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try int8.dispatch.encodeDense(ctx.dev, &ctx.pipelines, &enc, .dense_bm64, .{ .x_q = x_i8, .x_scales = x_s256_bm }, .{ .i8_b256f = .{ .w_q = w_i8, .w_s = w_s256 } }, .none, y_a);
            enc.end();
            const tm = try cb.commitAndWait();
            if (measure) t_i8[idx] = tm.elapsedMs() * 1000.0;
        }
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try int8.dispatch.encodeDense(ctx.dev, &ctx.pipelines, &enc, .dense_bm64, .{ .x_q = x_i8, .x_scales = x_s256_bm }, .{ .hint4l_g16 = .{ .w_packed = w_p4, .mscales = w_ms16, .w_s = w_s256 } }, .none, y_b);
            enc.end();
            const tm = try cb.commitAndWait();
            if (measure) t_h4l[idx] = tm.elapsedMs() * 1000.0;
        }
    }

    const flops: f64 = 2.0 * @as(f64, M) * @as(f64, N) * @as(f64, K);
    const m_bf16 = medianUs(&t_bf16);
    const m_q4 = medianUs(&t_q4);
    const m_i8 = medianUs(&t_i8);
    const m_h4l = medianUs(&t_h4l);

    std.debug.print(
        "\n[turbonax gpu-bench Prefill M=512 N=4096 K=4096]\n" ++
            "  nax_bf16 dense BF16 NT   : {d:7.1} us ({d:5.2} TFLOP/s)\n" ++
            "  nax_bf16 dense Q4_G64    : {d:7.1} us ({d:5.2} TFLOP/s)  vs bf16: {d:.2}x\n" ++
            "  nax_int8 dense I8 B256F  : {d:7.1} us ({d:5.2} TFLOP/s)  vs bf16: {d:.2}x\n" ++
            "  nax_int8 dense HINT4L    : {d:7.1} us ({d:5.2} TFLOP/s)  vs bf16: {d:.2}x\n",
        .{
            m_bf16, flops / (m_bf16 * 1e6),
            m_q4,   flops / (m_q4 * 1e6),  m_bf16 / m_q4,
            m_i8,   flops / (m_i8 * 1e6),  m_bf16 / m_i8,
            m_h4l,  flops / (m_h4l * 1e6), m_bf16 / m_h4l,
        },
    );
}
