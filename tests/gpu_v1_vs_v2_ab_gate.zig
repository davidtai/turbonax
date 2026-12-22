// SPDX-License-Identifier: Apache-2.0
//! TurboNAX 2.x KGDAG vs. 1.x Hand-Written Fusion Equivalence +
//! Fail-Closed Paired Interleaved A/B/B/A No-Performance-Regression Gate.
//!
//! Zero MLX dependencies. Every 1.x baseline shader in `tests/v1_baselines/*.metal`
//! is pure Metal 4.0 extracted directly from `v1-mlx-shim`, launched via Quicksilver's
//! `qs.Device` + `qs.Encoder` on the EXACT SAME `qs.Tensor` GPU buffers as TurboNAX 2.x.
//!
//! Test 1 (`v2-vs-v1 equivalence`):
//!   Direct output bit-identity (`0-ULP` exact, 0 bit mismatches) between 1.x hand-written
//!   Metal 4.0 baselines and 2.x KGDAG fusions across:
//!     - `nax_bf16` dense NT (`(64,128,256)` + `(129,71,96)`)
//!     - `nax_int8` dense `I8 B256F` (`(64,128,256)` + `(129,71,512)`)
//!     - `nax_int8` Wave-31B Decode GEMV (`M=1` & `M=4`, `N=256, K=512`)
//!     - `qwen4` `GdnChunkInplace`, `HcMix`, `PleConv`
//!     - `attn` `QsaScore` + `QsaSelectTopK`
//!
//! Test 2 (`v2-vs-v1 paired A/B/B/A no-regression gate`):
//!   2 warmup iterations per arm + 3 rounds x 11 interleaved A/B/B/A GPU-timestamped
//!   iterations (66 timed samples per arm). Asserts fail-closed `v1_us / v2_us >= 0.95`
//!   and `0-ULP` bit-exact parity across all 6 LLM-shape pairs.
//!
//! Test 3 (`v2 cross-group perf invariants`):
//!   Paired A/B/B/A benchmarks covering `HINT4L G16`, `HINT4M G32`, `FP8-Block128`,
//!   `MoE BF16 & INT8`, `BF16 narrow vs dense` (assert `narrow >= 1.80x dense` at `M=1`),
//!   and `INT8 B256F / HINT8 vs BF16` (assert `INT8 B256F >= 1.05x BF16` at `M=512`).

const std = @import("std");
const qs = @import("quicksilver");
const bf16 = @import("turbonax_nax_bf16");
const int8 = @import("turbonax_nax_int8");
const attn = @import("turbonax_attn");
const qwen4 = @import("turbonax_qwen4");

// ============================================================================
// Embedded 1.x Pure Metal 4.0 Baseline Kernel Bundles (Zero MLX)
// ============================================================================

const V1_NAX_BF16_NT_SRC = @embedFile("v1_baselines/v1_nax_bf16_nt.metal");
const V1_W8A8_B256F_SRC = @embedFile("v1_baselines/v1_w8a8_b256f.metal");
const V1_HINT8_GEMV_SRC = @embedFile("v1_baselines/v1_hint8_gemv.metal");
const V1_QWEN4_SRC = @embedFile("v1_baselines/v1_qwen4_gdn_hc_ple.metal");
const V1_QSA_SRC = @embedFile("v1_baselines/v1_qsa_score_topk.metal");
const V1_Q4_ROW_INV_SRC = @embedFile("v1_baselines/v1_q4_g64_row_inv.metal");
const V1_SIGTAB_GATES_SRC = @embedFile("v1_baselines/v1_sigtab_gates.metal");
const V1_LM_HEAD_ARGMAX_SRC = @embedFile("v1_baselines/v1_lm_head_argmax.metal");
const V1_MOE_ROUTERS_SRC = @embedFile("v1_baselines/v1_moe_routers_and_pair_tiles.metal");
const V1_DET_I32_QSA_K43_SRC = @embedFile("v1_baselines/v1_det_i32_and_qsa_k43.metal");
const V1_HINT4L_UNPACK_EPI01_SRC = @embedFile("v1_baselines/v1_hint4l_unpack_and_epi01.metal");
const V1_EPI_1_3_4_9_SRC = @embedFile("v1_baselines/v1_epi_1_3_4_9.metal");

const V1_NAX_BF16_NT_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = "v1_nax_bf16_nt",
    .msl_source = V1_NAX_BF16_NT_SRC,
    .math_mode = .fast,
};

const V1_W8A8_B256F_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = "v1_w8a8_b256f",
    .msl_source = V1_W8A8_B256F_SRC,
    .math_mode = .fast,
};

const V1_HINT8_GEMV_M1_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = "v1_hint8_gemv_m1",
    .msl_source = V1_HINT8_GEMV_SRC,
    .math_mode = .fast,
};

const V1_HINT8_GEMV_M4_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = "v1_hint8_gemv_m4",
    .msl_source = V1_HINT8_GEMV_SRC,
    .math_mode = .fast,
};

const V1_QWEN4_GDN_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = "v1_qwen4_gdn_chunk",
    .msl_source = V1_QWEN4_SRC,
    .math_mode = .fast,
};

const V1_QWEN4_HC_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = "v1_qwen4_hc_mix",
    .msl_source = V1_QWEN4_SRC,
    .math_mode = .fast,
};

const V1_QWEN4_PLE_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = "v1_qwen4_ple_conv",
    .msl_source = V1_QWEN4_SRC,
    .math_mode = .fast,
};

const V1_QSA_SCORE_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = "v1_qsa_score_bf16",
    .msl_source = V1_QSA_SRC,
    .math_mode = .precise,
};

const V1_QSA_TOPK_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = "v1_qsa_select_topk",
    .msl_source = V1_QSA_SRC,
    .math_mode = .precise,
};

const V1_Q4_ROW_INV_BF16_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = "v1_q4_g64_row_inv_bf16",
    .msl_source = V1_Q4_ROW_INV_SRC,
    .math_mode = .mlx_safe,
};

const V1_Q4_ROW_INV_F16_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = "v1_q4_g64_row_inv_f16",
    .msl_source = V1_Q4_ROW_INV_SRC,
    .math_mode = .mlx_safe,
};

const V1_Q4_ROW_INV_F32_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = "v1_q4_g64_row_inv_f32",
    .msl_source = V1_Q4_ROW_INV_SRC,
    .math_mode = .mlx_safe,
};

// ============================================================================
// ABI-Exact Host Parameter Structs (1:1 with `tests/v1_baselines/*.metal`)
// ============================================================================

const V1GemmParams = extern struct {
    m_dim: u32,
    n_dim: u32,
    k_dim: u32,
};

const V1GdnChunkParams = extern struct {
    b_cnt: u32,
    seq_len: u32,
    hk: u32,
    hv: u32,
    dk: u32,
    dv: u32,
};

const V1HcMixParams = extern struct {
    m_rows: u32,
    hc: u32,
    hidden: u32,
    eps: f32,
};

const V1PleConvParams = extern struct {
    b_cnt: u32,
    seq_len: u32,
    c_tot: u32,
    k_size: u32,
    dilation: u32,
    has_prev: u32,
};

const V1QsaScoreParams = extern struct {
    nb: u32,
    s_len: u32,
    h_idx: u32,
    blk_size: u32,
    q_offset: u32,
    is_causal: u32,
};

const V1QsaTopKParams = extern struct {
    n_rows: u32,
    nb: u32,
    ktop: u32,
};

comptime {
    if (@sizeOf(V1GemmParams) != 12) @compileError("V1GemmParams ABI size mismatch");
    if (@sizeOf(V1GdnChunkParams) != 24) @compileError("V1GdnChunkParams ABI size mismatch");
    if (@sizeOf(V1HcMixParams) != 16) @compileError("V1HcMixParams ABI size mismatch");
    if (@sizeOf(V1PleConvParams) != 24) @compileError("V1PleConvParams ABI size mismatch");
    if (@sizeOf(V1QsaScoreParams) != 24) @compileError("V1QsaScoreParams ABI size mismatch");
    if (@sizeOf(V1QsaTopKParams) != 12) @compileError("V1QsaTopKParams ABI size mismatch");
}

// ============================================================================
// Utilities: Device Check, Deterministic Fills, Bit-Exact Comparators, A/B/B/A
// ============================================================================

fn requireNaxDevice(ctx: *qs.Context) bool {
    return ctx.dev.vt.kind == .metal and ctx.dev.info.supportsNax();
}

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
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

fn countBitMismatchesU16(a: []const u16, b: []const u16) usize {
    std.debug.assert(a.len == b.len);
    var bad: usize = 0;
    for (a, b) |av, bv| {
        if (av != bv) bad += 1;
    }
    return bad;
}

fn countBitMismatchesF32(a: []const f32, b: []const f32) usize {
    std.debug.assert(a.len == b.len);
    var bad: usize = 0;
    for (a, b) |av, bv| {
        const au: u32 = @bitCast(av);
        const bu: u32 = @bitCast(bv);
        if (au != bu) bad += 1;
    }
    return bad;
}

fn countBitMismatchesI32(a: []const i32, b: []const i32) usize {
    std.debug.assert(a.len == b.len);
    var bad: usize = 0;
    for (a, b) |av, bv| {
        if (av != bv) bad += 1;
    }
    return bad;
}

const ABBA_WARMUP: usize = 2;
const ABBA_ROUNDS: usize = 3;
const ABBA_ITERS_PER_ROUND: usize = 11;
const ABBA_SAMPLES_PER_ARM: usize = ABBA_ROUNDS * ABBA_ITERS_PER_ROUND * 2; // 66

const AbbaResult = struct {
    arm_a_us: f64,
    arm_b_us: f64,
    ratio: f64, // arm_a_us / arm_b_us (>= 1.00x means arm B is at least as fast as arm A)
};

fn medianUs(samples: []f64) f64 {
    std.mem.sort(f64, samples, {}, std.sort.asc(f64));
    const mid = samples.len / 2;
    return if (samples.len % 2 == 1) samples[mid] else 0.5 * (samples[mid - 1] + samples[mid]);
}

/// Warmed-up paired interleaved A/B/B/A GPU timer:
///   - 2 warmup iterations per arm (interleaved A, B, A, B) to warm PSOs, caches, and clocks
///   - 3 rounds x 11 iterations in strict A, B, B, A order using Metal `cb.commitAndWait()`
///     `GpuTiming.elapsedMs() * 1000.0` (microseconds)
///   - Returns median(A), median(B), and `ratio = median(A) / median(B)`.
fn pairedABBA(arm_a: anytype, arm_b: anytype) !AbbaResult {
    for (0..ABBA_WARMUP) |_| {
        _ = try arm_a.run();
        _ = try arm_b.run();
    }

    var sa: [ABBA_SAMPLES_PER_ARM]f64 = @splat(0.0);
    var sb: [ABBA_SAMPLES_PER_ARM]f64 = @splat(0.0);
    var idx: usize = 0;

    for (0..ABBA_ROUNDS) |_| {
        for (0..ABBA_ITERS_PER_ROUND) |_| {
            const a1 = try arm_a.run();
            const b1 = try arm_b.run();
            const b2 = try arm_b.run();
            const a2 = try arm_a.run();
            sa[idx] = a1;
            sa[idx + 1] = a2;
            sb[idx] = b1;
            sb[idx + 1] = b2;
            idx += 2;
        }
    }

    const med_a = medianUs(&sa);
    const med_b = medianUs(&sb);
    const ratio = if (med_b > 0.0) med_a / med_b else 0.0;
    return .{
        .arm_a_us = med_a,
        .arm_b_us = med_b,
        .ratio = ratio,
    };
}

// ============================================================================
// 1.x Hand-Written Baseline Encoders (Pure Metal 4.0 on Quicksilver)
// ============================================================================

fn encodeV1NaxBf16Nt(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    x: qs.Tensor,
    w: qs.Tensor,
    y: qs.Tensor,
    m: u32,
    n: u32,
    k: u32,
) !void {
    const pso = try cache.getOrCompileBundle(dev, V1_NAX_BF16_NT_BUNDLE);
    const p: V1GemmParams = .{ .m_dim = m, .n_dim = n, .k_dim = k };
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(w, 1);
    try enc.setTensor(y, 2);
    try enc.setValue(V1GemmParams, &p, 3);
    try enc.dispatchThreadgroups(.{ ceilDiv(n, 64), ceilDiv(m, 64), 1 }, .{ 32, 4, 1 });
}

fn encodeV1W8a8B256f(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    x_q: qs.Tensor,
    x_s: qs.Tensor,
    w_q: qs.Tensor,
    w_s: qs.Tensor,
    y: qs.Tensor,
    m: u32,
    n: u32,
    k: u32,
) !void {
    const pso = try cache.getOrCompileBundle(dev, V1_W8A8_B256F_BUNDLE);
    const p: V1GemmParams = .{ .m_dim = m, .n_dim = n, .k_dim = k };
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(x_q, 0);
    try enc.setTensorReadOnly(x_s, 1);
    try enc.setTensorReadOnly(w_q, 2);
    try enc.setTensorReadOnly(w_s, 3);
    try enc.setTensor(y, 4);
    try enc.setValue(V1GemmParams, &p, 5);
    try enc.dispatchThreadgroups(.{ ceilDiv(n, 64), ceilDiv(m, 64), 1 }, .{ 128, 1, 1 });
}

fn encodeV1Hint8Gemv(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    x_rot: qs.Tensor,
    w_q: qs.Tensor,
    w_s: qs.Tensor,
    y: qs.Tensor,
    m: u32,
    n: u32,
    k: u32,
) !void {
    const bundle = if (m == 1) V1_HINT8_GEMV_M1_BUNDLE else V1_HINT8_GEMV_M4_BUNDLE;
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const p: V1GemmParams = .{ .m_dim = m, .n_dim = n, .k_dim = k };
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(x_rot, 0);
    try enc.setTensorReadOnly(w_q, 1);
    try enc.setTensorReadOnly(w_s, 2);
    try enc.setTensor(y, 3);
    try enc.setValue(V1GemmParams, &p, 4);
    try enc.dispatchThreadgroups(.{ ceilDiv(n, 8), 1, 1 }, .{ 128, 1, 1 });
}

fn encodeV1Qwen4Gdn(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    q_in: qs.Tensor,
    k_in: qs.Tensor,
    v_in: qs.Tensor,
    g_in: qs.Tensor,
    beta_in: qs.Tensor,
    state_io: qs.Tensor,
    y_out: qs.Tensor,
    p: V1GdnChunkParams,
) !void {
    const pso = try cache.getOrCompileBundle(dev, V1_QWEN4_GDN_BUNDLE);
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(q_in, 0);
    try enc.setTensorReadOnly(k_in, 1);
    try enc.setTensorReadOnly(v_in, 2);
    try enc.setTensorReadOnly(g_in, 3);
    try enc.setTensorReadOnly(beta_in, 4);
    try enc.setTensor(state_io, 5);
    try enc.setTensor(y_out, 6);
    try enc.setValue(V1GdnChunkParams, &p, 7);
    try enc.dispatchThreadgroups(.{ ceilDiv(p.dv, 4), p.hv, p.b_cnt }, .{ 128, 1, 1 });
}

fn encodeV1Qwen4HcMix(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    h_in: qs.Tensor,
    branch_out: qs.Tensor,
    inj_w: qs.Tensor,
    mix_w: qs.Tensor,
    norm_w: qs.Tensor,
    h_next: qs.Tensor,
    mixed_out: qs.Tensor,
    p: V1HcMixParams,
) !void {
    const pso = try cache.getOrCompileBundle(dev, V1_QWEN4_HC_BUNDLE);
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(h_in, 0);
    try enc.setTensorReadOnly(branch_out, 1);
    try enc.setTensorReadOnly(inj_w, 2);
    try enc.setTensorReadOnly(mix_w, 3);
    try enc.setTensorReadOnly(norm_w, 4);
    try enc.setTensor(h_next, 5);
    try enc.setTensor(mixed_out, 6);
    try enc.setValue(V1HcMixParams, &p, 7);
    try enc.dispatchThreadgroups(.{ p.m_rows, 1, 1 }, .{ 256, 1, 1 });
}

fn encodeV1Qwen4PleConv(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    gvn_in: qs.Tensor,
    prev_state: qs.Tensor,
    conv_w: qs.Tensor,
    gv_in: qs.Tensor,
    stream_in: qs.Tensor,
    out: qs.Tensor,
    next_state: qs.Tensor,
    p: V1PleConvParams,
) !void {
    const pso = try cache.getOrCompileBundle(dev, V1_QWEN4_PLE_BUNDLE);
    const state_len = (p.k_size - 1) * p.dilation;
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(gvn_in, 0);
    try enc.setTensorReadOnly(prev_state, 1);
    try enc.setTensorReadOnly(conv_w, 2);
    try enc.setTensorReadOnly(gv_in, 3);
    try enc.setTensorReadOnly(stream_in, 4);
    try enc.setTensor(out, 5);
    try enc.setTensor(next_state, 6);
    try enc.setValue(V1PleConvParams, &p, 7);
    try enc.dispatchThreadgroups(.{ ceilDiv(p.c_tot, 128), @max(p.seq_len, state_len), p.b_cnt }, .{ 128, 1, 1 });
}

fn encodeV1QsaScore(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    q_idx: qs.Tensor,
    k_pool: qs.Tensor,
    scores: qs.Tensor,
    p: V1QsaScoreParams,
) !void {
    const pso = try cache.getOrCompileBundle(dev, V1_QSA_SCORE_BUNDLE);
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(q_idx, 0);
    try enc.setTensorReadOnly(k_pool, 1);
    try enc.setTensor(scores, 2);
    try enc.setValue(V1QsaScoreParams, &p, 3);
    try enc.dispatchThreadgroups(.{ ceilDiv(p.nb, 4), p.s_len, 1 }, .{ 128, 1, 1 });
}

fn encodeV1QsaTopK(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    scores: qs.Tensor,
    ids: qs.Tensor,
    p: V1QsaTopKParams,
) !void {
    const pso = try cache.getOrCompileBundle(dev, V1_QSA_TOPK_BUNDLE);
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(scores, 0);
    try enc.setTensor(ids, 1);
    try enc.setValue(V1QsaTopKParams, &p, 2);
    try enc.dispatchThreadgroups(.{ p.n_rows, 1, 1 }, .{ 256, 1, 1 });
}

// ============================================================================
// TEST 1: v2-vs-v1 Direct Output Equivalence (0-ULP Bit-Exact Gate)
// ============================================================================

test "v2-vs-v1 equivalence: 0-ULP bit-exact parity across nax_bf16, nax_int8, Wave-31B GEMV, qwen4, and attn QSA" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!requireNaxDevice(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    // 1. nax_bf16 dense NT: (64,128,256) + (129,71,96) -> 0 bit mismatches
    {
        const Shape = struct { m: u32, n: u32, k: u32 };
        const shapes = [_]Shape{
            .{ .m = 64, .n = 128, .k = 256 },
            .{ .m = 129, .n = 71, .k = 96 },
        };
        for (shapes, 0..) |sh, idx| {
            try arena.reset();
            const x = try arena.allocTensor(&.{ @intCast(sh.m), @intCast(sh.k) }, .bfloat16);
            const w = try arena.allocTensor(&.{ @intCast(sh.n), @intCast(sh.k) }, .bfloat16);
            const y_v1 = try arena.allocTensor(&.{ @intCast(sh.m), @intCast(sh.n) }, .bfloat16);
            const y_v2 = try arena.allocTensor(&.{ @intCast(sh.m), @intCast(sh.n) }, .bfloat16);
            fillRandomBf16(x.hostSlice(u16).?, 0xE1_BF16_01 + idx, 0.5);
            fillRandomBf16(w.hostSlice(u16).?, 0xE1_BF16_11 + idx, 0.5);
            @memset(y_v1.hostSlice(u16).?, 0xDEAD);
            @memset(y_v2.hostSlice(u16).?, 0xBEEF);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try encodeV1NaxBf16Nt(ctx.dev, &ctx.pipelines, &enc, x, w, y_v1, sh.m, sh.n, sh.k);
            _ = try bf16.dispatch.encode(ctx.dev, &ctx.pipelines, &enc, x, .{ .dense_bf16_nt = .{ .weight = w } }, .none, y_v2);
            enc.end();
            _ = try cb.commitAndWait();

            const bad = countBitMismatchesU16(y_v1.hostSlice(u16).?, y_v2.hostSlice(u16).?);
            std.debug.print("[v2-vs-v1 eq] nax_bf16 dense NT ({d},{d},{d}): bit_mismatches={d}\n", .{ sh.m, sh.n, sh.k, bad });
            try std.testing.expectEqual(@as(usize, 0), bad);
        }
    }

    // 2. nax_int8 dense I8 B256F: (64,128,256) + (129,71,512) -> 0 bit mismatches
    {
        const Shape = struct { m: u32, n: u32, k: u32 };
        const shapes = [_]Shape{
            .{ .m = 64, .n = 128, .k = 256 },
            .{ .m = 129, .n = 71, .k = 512 },
        };
        for (shapes, 0..) |sh, idx| {
            try arena.reset();
            const nb: u32 = sh.k / 256;
            const x_q = try arena.allocTensor(&.{ @intCast(sh.m), @intCast(sh.k) }, .int8);
            const x_s = try arena.allocTensor(&.{ @intCast(nb), @intCast(sh.m) }, .float32);
            const w_q = try arena.allocTensor(&.{ @intCast(sh.n), @intCast(sh.k) }, .int8);
            const w_s = try arena.allocTensor(&.{ @intCast(nb), @intCast(sh.n) }, .float32);
            const y_v1 = try arena.allocTensor(&.{ @intCast(sh.m), @intCast(sh.n) }, .bfloat16);
            const y_v2 = try arena.allocTensor(&.{ @intCast(sh.m), @intCast(sh.n) }, .bfloat16);
            fillRandomI8(x_q.hostSlice(i8).?, 0xE2_18_01 + idx);
            fillRandomPosF32(x_s.hostSlice(f32).?, 0xE2_18_02 + idx, 0.004, 0.02);
            fillRandomI8(w_q.hostSlice(i8).?, 0xE2_18_03 + idx);
            fillRandomPosF32(w_s.hostSlice(f32).?, 0xE2_18_04 + idx, 0.004, 0.02);
            @memset(y_v1.hostSlice(u16).?, 0xDEAD);
            @memset(y_v2.hostSlice(u16).?, 0xBEEF);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try encodeV1W8a8B256f(ctx.dev, &ctx.pipelines, &enc, x_q, x_s, w_q, w_s, y_v1, sh.m, sh.n, sh.k);
            _ = try int8.dispatch.encodeDense(
                ctx.dev,
                &ctx.pipelines,
                &enc,
                .dense_bm64,
                .{ .x_q = x_q, .x_scales = x_s },
                .{ .i8_b256f = .{ .w_q = w_q, .w_s = w_s } },
                .none,
                y_v2,
            );
            enc.end();
            _ = try cb.commitAndWait();

            const bad = countBitMismatchesU16(y_v1.hostSlice(u16).?, y_v2.hostSlice(u16).?);
            std.debug.print("[v2-vs-v1 eq] nax_int8 dense B256F ({d},{d},{d}): bit_mismatches={d}\n", .{ sh.m, sh.n, sh.k, bad });
            try std.testing.expectEqual(@as(usize, 0), bad);
        }
    }

    // 3. nax_int8 Wave-31B Decode GEMV: M=1 & M=4, N=256, K=512 -> 0 bit mismatches
    {
        const N: u32 = 256;
        const K: u32 = 512;
        const nb: u32 = K / 256;
        for ([_]u32{ 1, 4 }, 0..) |M, idx| {
            try arena.reset();
            const x_rot = try arena.allocTensor(&.{ @intCast(M), @intCast(K) }, .bfloat16);
            const w_q = try arena.allocTensor(&.{ @intCast(N), @intCast(K) }, .int8);
            const w_s = try arena.allocTensor(&.{ @intCast(nb), @intCast(N) }, .float32);
            const y_v1 = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
            const y_v2 = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
            fillRandomBf16(x_rot.hostSlice(u16).?, 0xE3_31B_01 + idx, 0.5);
            fillRandomI8(w_q.hostSlice(i8).?, 0xE3_31B_02 + idx);
            fillRandomPosF32(w_s.hostSlice(f32).?, 0xE3_31B_03 + idx, 0.005, 0.02);
            @memset(y_v1.hostSlice(u16).?, 0xDEAD);
            @memset(y_v2.hostSlice(u16).?, 0xBEEF);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try encodeV1Hint8Gemv(ctx.dev, &ctx.pipelines, &enc, x_rot, w_q, w_s, y_v1, M, N, K);
            _ = try int8.dispatch.encodeGemv(
                ctx.dev,
                &ctx.pipelines,
                &enc,
                x_rot,
                .{ .i8_b256f = .{ .w_q = w_q, .w_s = w_s } },
                .none,
                y_v2,
            );
            enc.end();
            _ = try cb.commitAndWait();

            const bad = countBitMismatchesU16(y_v1.hostSlice(u16).?, y_v2.hostSlice(u16).?);
            std.debug.print("[v2-vs-v1 eq] nax_int8 Wave-31B GEMV (M={d}, N={d}, K={d}): bit_mismatches={d}\n", .{ M, N, K, bad });
            try std.testing.expectEqual(@as(usize, 0), bad);
        }
    }

    // 4a. qwen4 GdnChunkInplace -> 0 bit mismatches on y_out and state_io
    {
        try arena.reset();
        const B: u32 = 2;
        const S: u32 = 6;
        const HK: u32 = 2;
        const HV: u32 = 4;
        const DK: u32 = 64;
        const DV: u32 = 13;

        const q_in = try arena.allocTensor(&.{ B, S, HK, DK }, .bfloat16);
        const k_in = try arena.allocTensor(&.{ B, S, HK, DK }, .bfloat16);
        const v_in = try arena.allocTensor(&.{ B, S, HV, DV }, .bfloat16);
        const g_in = try arena.allocTensor(&.{ B, S, HV }, .float32);
        const beta_in = try arena.allocTensor(&.{ B, S, HV }, .float32);
        const state_v1 = try arena.allocTensor(&.{ B, HV, DK, DV }, .float32);
        const state_v2 = try arena.allocTensor(&.{ B, HV, DK, DV }, .float32);
        const y_v1 = try arena.allocTensor(&.{ B, S, HV, DV }, .bfloat16);
        const y_v2 = try arena.allocTensor(&.{ B, S, HV, DV }, .bfloat16);

        fillRandomBf16(q_in.hostSlice(u16).?, 0xE4_6D_01, 0.35);
        fillRandomBf16(k_in.hostSlice(u16).?, 0xE4_6D_02, 0.35);
        fillRandomBf16(v_in.hostSlice(u16).?, 0xE4_6D_03, 0.35);
        fillRandomPosF32(g_in.hostSlice(f32).?, 0xE4_6D_04, -0.8, -0.05);
        fillRandomPosF32(beta_in.hostSlice(f32).?, 0xE4_6D_05, 0.05, 0.5);
        fillRandomF32(state_v1.hostSlice(f32).?, 0xE4_6D_06, 0.3);
        @memcpy(state_v2.hostSlice(f32).?, state_v1.hostSlice(f32).?);
        @memset(y_v1.hostSlice(u16).?, 0xDEAD);
        @memset(y_v2.hostSlice(u16).?, 0xBEEF);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try encodeV1Qwen4Gdn(ctx.dev, &ctx.pipelines, &enc, q_in, k_in, v_in, g_in, beta_in, state_v1, y_v1, .{
            .b_cnt = B,
            .seq_len = S,
            .hk = HK,
            .hv = HV,
            .dk = DK,
            .dv = DV,
        });
        _ = try qwen4.shared.encodeGdnChunk(ctx.dev, &ctx.pipelines, &enc, .{
            .q_in = q_in,
            .k_in = k_in,
            .v_in = v_in,
            .g_in = g_in,
            .beta_in = beta_in,
            .state_io = state_v2,
            .y_out = y_v2,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const bad_y = countBitMismatchesU16(y_v1.hostSlice(u16).?, y_v2.hostSlice(u16).?);
        const bad_s = countBitMismatchesF32(state_v1.hostSlice(f32).?, state_v2.hostSlice(f32).?);
        std.debug.print("[v2-vs-v1 eq] qwen4 GdnChunkInplace: y_mismatches={d} state_mismatches={d}\n", .{ bad_y, bad_s });
        try std.testing.expectEqual(@as(usize, 0), bad_y);
        try std.testing.expectEqual(@as(usize, 0), bad_s);
    }

    // 4b. qwen4 HcMix -> 0 bit mismatches on h_next and mixed_out
    {
        try arena.reset();
        const M: u32 = 8;
        const HC: u32 = 4;
        const HIDDEN: u32 = 300;
        const EPS: f32 = 1e-5;

        const h_in = try arena.allocTensor(&.{ M, HC, HIDDEN }, .bfloat16);
        const branch_out = try arena.allocTensor(&.{ M, HIDDEN }, .bfloat16);
        const inj_w = try arena.allocTensor(&.{ M, HC }, .bfloat16);
        const mix_w = try arena.allocTensor(&.{ M, HC }, .float32);
        const norm_w = try arena.allocTensor(&.{ HC, HIDDEN }, .bfloat16);
        const h_next_v1 = try arena.allocTensor(&.{ M, HC, HIDDEN }, .bfloat16);
        const h_next_v2 = try arena.allocTensor(&.{ M, HC, HIDDEN }, .bfloat16);
        const mixed_v1 = try arena.allocTensor(&.{ M, HIDDEN }, .bfloat16);
        const mixed_v2 = try arena.allocTensor(&.{ M, HIDDEN }, .bfloat16);

        fillRandomBf16(h_in.hostSlice(u16).?, 0xE4_4C_01, 0.6);
        fillRandomBf16(branch_out.hostSlice(u16).?, 0xE4_4C_02, 0.5);
        fillRandomBf16(inj_w.hostSlice(u16).?, 0xE4_4C_03, 0.4);
        fillRandomF32(mix_w.hostSlice(f32).?, 0xE4_4C_04, 0.5);
        fillRandomBf16(norm_w.hostSlice(u16).?, 0xE4_4C_05, 1.2);
        @memset(h_next_v1.hostSlice(u16).?, 0xDEAD);
        @memset(h_next_v2.hostSlice(u16).?, 0xBEEF);
        @memset(mixed_v1.hostSlice(u16).?, 0xDEAD);
        @memset(mixed_v2.hostSlice(u16).?, 0xBEEF);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try encodeV1Qwen4HcMix(ctx.dev, &ctx.pipelines, &enc, h_in, branch_out, inj_w, mix_w, norm_w, h_next_v1, mixed_v1, .{
            .m_rows = M,
            .hc = HC,
            .hidden = HIDDEN,
            .eps = EPS,
        });
        _ = try qwen4.shared.encodeHcMix(ctx.dev, &ctx.pipelines, &enc, .{
            .h_in = h_in,
            .branch_out = branch_out,
            .inj_w = inj_w,
            .mix_w = mix_w,
            .norm_w = norm_w,
            .h_next = h_next_v2,
            .mixed_out = mixed_v2,
            .eps = EPS,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const bad_h = countBitMismatchesU16(h_next_v1.hostSlice(u16).?, h_next_v2.hostSlice(u16).?);
        const bad_m = countBitMismatchesU16(mixed_v1.hostSlice(u16).?, mixed_v2.hostSlice(u16).?);
        std.debug.print("[v2-vs-v1 eq] qwen4 HcMix: h_next_mismatches={d} mixed_mismatches={d}\n", .{ bad_h, bad_m });
        try std.testing.expectEqual(@as(usize, 0), bad_h);
        try std.testing.expectEqual(@as(usize, 0), bad_m);
    }

    // 4c. qwen4 PleConv (has_prev=true & has_prev=false) -> 0 bit mismatches on out and next_state
    {
        const B: u32 = 2;
        const S: u32 = 6;
        const C: u32 = 150;
        const K_SZ: u32 = 4;
        const DIL: u32 = 2;
        const STATE_LEN: u32 = (K_SZ - 1) * DIL;

        for ([_]bool{ true, false }, 0..) |has_prev, idx| {
            try arena.reset();
            const gvn_in = try arena.allocTensor(&.{ B, S, C }, .bfloat16);
            const prev_state = try arena.allocTensor(&.{ B, STATE_LEN, C }, .bfloat16);
            const conv_w = try arena.allocTensor(&.{ C, K_SZ }, .bfloat16);
            const gv_in = try arena.allocTensor(&.{ B, S, C }, .bfloat16);
            const stream_in = try arena.allocTensor(&.{ B, S, C }, .bfloat16);
            const out_v1 = try arena.allocTensor(&.{ B, S, C }, .bfloat16);
            const out_v2 = try arena.allocTensor(&.{ B, S, C }, .bfloat16);
            const ns_v1 = try arena.allocTensor(&.{ B, STATE_LEN, C }, .bfloat16);
            const ns_v2 = try arena.allocTensor(&.{ B, STATE_LEN, C }, .bfloat16);

            fillRandomBf16(gvn_in.hostSlice(u16).?, 0xE4_91_01 + idx, 0.6);
            fillRandomBf16(prev_state.hostSlice(u16).?, 0xE4_91_02 + idx, 0.6);
            fillRandomBf16(conv_w.hostSlice(u16).?, 0xE4_91_03 + idx, 0.5);
            fillRandomBf16(gv_in.hostSlice(u16).?, 0xE4_91_04 + idx, 0.5);
            fillRandomBf16(stream_in.hostSlice(u16).?, 0xE4_91_05 + idx, 0.5);
            @memset(out_v1.hostSlice(u16).?, 0xDEAD);
            @memset(out_v2.hostSlice(u16).?, 0xBEEF);
            @memset(ns_v1.hostSlice(u16).?, 0xDEAD);
            @memset(ns_v2.hostSlice(u16).?, 0xBEEF);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try encodeV1Qwen4PleConv(ctx.dev, &ctx.pipelines, &enc, gvn_in, prev_state, conv_w, gv_in, stream_in, out_v1, ns_v1, .{
                .b_cnt = B,
                .seq_len = S,
                .c_tot = C,
                .k_size = K_SZ,
                .dilation = DIL,
                .has_prev = if (has_prev) 1 else 0,
            });
            _ = try qwen4.shared.encodePleConv(ctx.dev, &ctx.pipelines, &enc, .{
                .gvn_in = gvn_in,
                .prev_state = prev_state,
                .conv_w = conv_w,
                .gv_in = gv_in,
                .stream_in = stream_in,
                .out = out_v2,
                .next_state = ns_v2,
                .dilation = DIL,
                .has_prev = has_prev,
            });
            enc.end();
            _ = try cb.commitAndWait();

            const bad_o = countBitMismatchesU16(out_v1.hostSlice(u16).?, out_v2.hostSlice(u16).?);
            const bad_n = countBitMismatchesU16(ns_v1.hostSlice(u16).?, ns_v2.hostSlice(u16).?);
            std.debug.print("[v2-vs-v1 eq] qwen4 PleConv (has_prev={s}): out_mismatches={d} state_mismatches={d}\n", .{ if (has_prev) "true" else "false", bad_o, bad_n });
            try std.testing.expectEqual(@as(usize, 0), bad_o);
            try std.testing.expectEqual(@as(usize, 0), bad_n);
        }
    }

    // 5. attn QsaScore + QsaSelectTopK -> 0 bit mismatches on scores (f32 bits) and topk_ids (i32)
    {
        try arena.reset();
        const H_IDX: u32 = 8;
        const S_LEN: u32 = 9;
        const NB: u32 = 37;
        const D_IDX: u32 = 128;
        const BLK_SIZE: u32 = 4;
        const Q_OFFSET: u32 = 48;
        const KTOP: u32 = 8;

        const q_idx = try arena.allocTensor(&.{ H_IDX, S_LEN, D_IDX }, .bfloat16);
        const k_pool = try arena.allocTensor(&.{ NB, D_IDX }, .bfloat16);
        const scores_v1 = try arena.allocTensor(&.{ S_LEN, NB }, .float32);
        const scores_v2 = try arena.allocTensor(&.{ S_LEN, NB }, .float32);
        const ids_v1 = try arena.allocTensor(&.{ S_LEN, KTOP }, .int32);
        const ids_v2 = try arena.allocTensor(&.{ S_LEN, KTOP }, .int32);

        const qh = q_idx.hostSlice(u16).?;
        const kh = k_pool.hostSlice(u16).?;
        fillRandomBf16(qh, 0xE5_05A_01, 0.8);
        fillRandomBf16(kh, 0xE5_05A_02, 0.8);
        // Duplicate block 2 into blocks 4 and 6 to force exact score ties for TopK tie-breaking!
        @memcpy(kh[4 * D_IDX .. 5 * D_IDX], kh[2 * D_IDX .. 3 * D_IDX]);
        @memcpy(kh[6 * D_IDX .. 7 * D_IDX], kh[2 * D_IDX .. 3 * D_IDX]);
        @memset(scores_v1.hostSlice(f32).?, 0.0);
        @memset(scores_v2.hostSlice(f32).?, 0.0);
        @memset(ids_v1.hostSlice(i32).?, -99);
        @memset(ids_v2.hostSlice(i32).?, -88);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try encodeV1QsaScore(ctx.dev, &ctx.pipelines, &enc, q_idx, k_pool, scores_v1, .{
            .nb = NB,
            .s_len = S_LEN,
            .h_idx = H_IDX,
            .blk_size = BLK_SIZE,
            .q_offset = Q_OFFSET,
            .is_causal = 1,
        });
        _ = try attn.bf16.encodeQsaScore(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            .{ .q_idx = q_idx, .k_pool = k_pool, .scores = scores_v2 },
            .{ .blk_size = BLK_SIZE, .q_offset = Q_OFFSET, .is_causal = true },
        );
        enc.memoryBarrierBuffers();
        try encodeV1QsaTopK(ctx.dev, &ctx.pipelines, &enc, scores_v1, ids_v1, .{
            .n_rows = S_LEN,
            .nb = NB,
            .ktop = KTOP,
        });
        _ = try attn.bf16.encodeQsaSelectTopK(ctx.dev, &ctx.pipelines, &enc, .{
            .scores = scores_v2,
            .ids = ids_v2,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const bad_sc = countBitMismatchesF32(scores_v1.hostSlice(f32).?, scores_v2.hostSlice(f32).?);
        const bad_id = countBitMismatchesI32(ids_v1.hostSlice(i32).?, ids_v2.hostSlice(i32).?);
        std.debug.print("[v2-vs-v1 eq] attn QsaScore+TopK (H=8,S=9,NB=37,K=8): score_mismatches={d} id_mismatches={d}\n", .{ bad_sc, bad_id });
        try std.testing.expectEqual(@as(usize, 0), bad_sc);
        try std.testing.expectEqual(@as(usize, 0), bad_id);
    }

    // 6. Q4G64RowInvariantGemvCore: 100% coverage across BF16, F16, F32 + K=256 (NB=1,TAIL=0),
    //    K=320 (NB=1,TAIL=1), K=2048 (LLM DFlash2), unaligned N=71, M=1..16 + strict 0-ULP
    //    M=1 vs M=16 row-invariance proof on identical GPU buffers!
    {
        const shapes = [_]struct { m: u32, n: u32, k: u32 }{
            .{ .m = 1, .n = 64, .k = 256 },
            .{ .m = 7, .n = 71, .k = 320 },
            .{ .m = 16, .n = 71, .k = 2048 },
        };
        const dtypes = [_]struct {
            dt: qs.DType,
            name: []const u8,
            bundle: qs.KernelBundle,
            elem_bytes: usize,
        }{
            .{ .dt = .bfloat16, .name = "bf16", .bundle = V1_Q4_ROW_INV_BF16_BUNDLE, .elem_bytes = 2 },
            .{ .dt = .float16, .name = "f16", .bundle = V1_Q4_ROW_INV_F16_BUNDLE, .elem_bytes = 2 },
            .{ .dt = .float32, .name = "f32", .bundle = V1_Q4_ROW_INV_F32_BUNDLE, .elem_bytes = 4 },
        };
        for (dtypes, 0..) |dspec, d_idx| {
            const pso_v1 = try ctx.pipelines.getOrCompileBundle(ctx.dev, dspec.bundle);
            for (shapes, 0..) |sh, s_idx| {
                try arena.reset();
                const M = sh.m;
                const N = sh.n;
                const K = sh.k;
                const mi: i32 = @intCast(M);
                const ni: i32 = @intCast(N);
                const ki: i32 = @intCast(K);
                const x = try arena.allocTensor(&.{ mi, ki }, dspec.dt);
                const w_q = try arena.allocTensor(&.{ ni, @divExact(ki, 8) }, .uint32);
                const scales = try arena.allocTensor(&.{ ni, @divExact(ki, 64) }, dspec.dt);
                const biases = try arena.allocTensor(&.{ ni, @divExact(ki, 64) }, dspec.dt);
                const y_v1 = try arena.allocTensor(&.{ mi, ni }, dspec.dt);
                const y_v2 = try arena.allocTensor(&.{ mi, ni }, dspec.dt);

                const seed_base: u64 = 0x514F_0000 + @as(u64, d_idx) * 100 + @as(u64, s_idx);
                var prng = std.Random.DefaultPrng.init(seed_base);
                const rng = prng.random();
                for (w_q.hostSlice(u32).?) |*w| w.* = rng.int(u32);
                switch (dspec.dt) {
                    .bfloat16 => {
                        fillRandomBf16(x.hostSlice(u16).?, seed_base + 1, 1.5);
                        fillRandomBf16(scales.hostSlice(u16).?, seed_base + 2, 0.25);
                        fillRandomBf16(biases.hostSlice(u16).?, seed_base + 3, 0.125);
                        @memset(y_v1.hostSlice(u16).?, 0xDEAD);
                        @memset(y_v2.hostSlice(u16).?, 0xBEEF);
                    },
                    .float16 => {
                        for (x.hostSlice(u16).?) |*dst| dst.* = @bitCast(@as(f16, @floatCast((rng.float(f32) * 2.0 - 1.0) * 1.5)));
                        for (scales.hostSlice(u16).?) |*dst| dst.* = @bitCast(@as(f16, @floatCast((rng.float(f32) * 2.0 - 1.0) * 0.25)));
                        for (biases.hostSlice(u16).?) |*dst| dst.* = @bitCast(@as(f16, @floatCast((rng.float(f32) * 2.0 - 1.0) * 0.125)));
                        @memset(y_v1.hostSlice(u16).?, 0xDEAD);
                        @memset(y_v2.hostSlice(u16).?, 0xBEEF);
                    },
                    .float32 => {
                        fillRandomF32(x.hostSlice(f32).?, seed_base + 1, 1.5);
                        fillRandomF32(scales.hostSlice(f32).?, seed_base + 2, 0.25);
                        fillRandomF32(biases.hostSlice(f32).?, seed_base + 3, 0.125);
                        @memset(y_v1.hostSlice(f32).?, -999.0);
                        @memset(y_v2.hostSlice(f32).?, -888.0);
                    },
                    else => unreachable,
                }

                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                const p_v1 = V1GemmParams{ .m_dim = M, .n_dim = N, .k_dim = K };
                enc.setPipeline(pso_v1);
                try enc.setTensorReadOnly(x, 0);
                try enc.setTensorReadOnly(w_q, 1);
                try enc.setTensorReadOnly(scales, 2);
                try enc.setTensorReadOnly(biases, 3);
                try enc.setTensor(y_v1, 4);
                try enc.setValue(V1GemmParams, &p_v1, 5);
                try enc.dispatchThreadgroups(.{ M, ceilDiv(N, 8), 1 }, .{ 64, 1, 1 });

                _ = try bf16.q4_row_inv.encode(ctx.dev, &ctx.pipelines, &enc, .{
                    .x_in = x,
                    .w_q = w_q,
                    .scales = scales,
                    .biases = biases,
                    .y_out = y_v2,
                });
                enc.end();
                _ = try cb.commitAndWait();

                const bad = switch (dspec.dt) {
                    .bfloat16, .float16 => countBitMismatchesU16(y_v1.hostSlice(u16).?, y_v2.hostSlice(u16).?),
                    .float32 => countBitMismatchesF32(y_v1.hostSlice(f32).?, y_v2.hostSlice(f32).?),
                    else => unreachable,
                };
                std.debug.print("[v2-vs-v1 eq] nax_bf16 q4_g64_row_inv_{s} ({d},{d},{d}): bit_mismatches={d}\n", .{ dspec.name, M, N, K, bad });
                try std.testing.expectEqual(@as(usize, 0), bad);

                // Strict 0-ULP M=1 vs M=16 row-invariance proof on the M=16 shape!
                if (M == 16) {
                    const x1 = try arena.allocTensor(&.{ 1, ki }, dspec.dt);
                    const y1 = try arena.allocTensor(&.{ 1, ni }, dspec.dt);
                    var ri_mismatches: usize = 0;
                    for (0..M) |row_i| {
                        switch (dspec.dt) {
                            .bfloat16, .float16 => {
                                const xs = x.hostSlice(u16).?;
                                @memcpy(x1.hostSlice(u16).?, xs[row_i * K .. (row_i + 1) * K]);
                            },
                            .float32 => {
                                const xs = x.hostSlice(f32).?;
                                @memcpy(x1.hostSlice(f32).?, xs[row_i * K .. (row_i + 1) * K]);
                            },
                            else => unreachable,
                        }
                        var cb1 = try ctx.beginCommandBuffer(true);
                        var enc1 = try cb1.beginCompute();
                        _ = try bf16.q4_row_inv.encode(ctx.dev, &ctx.pipelines, &enc1, .{
                            .x_in = x1,
                            .w_q = w_q,
                            .scales = scales,
                            .biases = biases,
                            .y_out = y1,
                        });
                        enc1.end();
                        _ = try cb1.commitAndWait();
                        const row_bad = switch (dspec.dt) {
                            .bfloat16, .float16 => countBitMismatchesU16(y_v2.hostSlice(u16).?[row_i * N .. (row_i + 1) * N], y1.hostSlice(u16).?),
                            .float32 => countBitMismatchesF32(y_v2.hostSlice(f32).?[row_i * N .. (row_i + 1) * N], y1.hostSlice(f32).?),
                            else => unreachable,
                        };
                        ri_mismatches += row_bad;
                    }
                    std.debug.print("[v2 row-inv] nax_bf16 q4_g64_row_inv_{s} (M=16 vs 16x M=1, N={d}, K={d}): elem_mismatches={d}\n", .{ dspec.name, N, K, ri_mismatches });
                    try std.testing.expectEqual(@as(usize, 0), ri_mismatches);
                }
            }
        }
    }

    // 7) Exact sigtab[65536] BF16 Gates & SwiGLU (0-ULP exhaustive across ALL 65,536 BF16 bit patterns!)
    {
        const N_ALL: usize = bf16.sigtab_gates.SIGTAB_LEN; // 65,536
        const sigtab_t = try arena.allocTensor(&.{@as(i32, @intCast(N_ALL))}, .bfloat16);
        bf16.sigtab_gates.buildSigtabHostBf16(@ptrCast(sigtab_t.hostSlice(u16).?.ptr));

        const pso_v1_gm = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = "v1_sigtab_sigmoid_gate_mul_bf16",
            .msl_source = V1_SIGTAB_GATES_SRC,
            .math_mode = .mlx_safe,
        });
        const pso_v1_sgm = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = "v1_sigtab_strided_sigmoid_gate_mul_bf16",
            .msl_source = V1_SIGTAB_GATES_SRC,
            .math_mode = .mlx_safe,
        });
        const pso_v1_sw = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = "v1_sigtab_swiglu_bf16",
            .msl_source = V1_SIGTAB_GATES_SRC,
            .math_mode = .mlx_safe,
        });
        const pso_v1_swj = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = "v1_sigtab_swiglu_joined_bf16",
            .msl_source = V1_SIGTAB_GATES_SRC,
            .math_mode = .mlx_safe,
        });

        const V1GmParams = extern struct { n_elems: u32, group_size: u32 };
        const V1SgmParams = extern struct {
            n_elems: u32,
            d_dim: u32,
            h_dim: u32,
            s_dim: u32,
            xs0: u32,
            xs1: u32,
            xs2: u32,
            xs3: u32,
            gs0: u32,
            gs1: u32,
            gs2: u32,
            gs3: u32,
        };
        const V1SwParams = extern struct { n_elems: u32 };
        const V1SwjParams = extern struct { n_elems: u32, f_dim: u32 };

        // 7a) SigmoidGateMul: group_size=1 (all 65,536 patterns) and group_size=8 (all 65,536 * 8? use 65,536 + tail 257 with group_size=8)
        inline for (.{ .{ @as(u32, 65536), @as(u32, 1) }, .{ @as(u32, 65536 + 7), @as(u32, 8) } }) |cfg| {
            const n_el = cfg[0];
            const grp = cfg[1];
            const g_len = (n_el + grp - 1) / grp;
            const x_t = try arena.allocTensor(&.{@as(i32, @intCast(n_el))}, .bfloat16);
            const g_t = try arena.allocTensor(&.{@as(i32, @intCast(g_len))}, .bfloat16);
            const y_v1 = try arena.allocTensor(&.{@as(i32, @intCast(n_el))}, .bfloat16);
            const y_v2 = try arena.allocTensor(&.{@as(i32, @intCast(n_el))}, .bfloat16);

            fillRandomBf16(x_t.hostSlice(u16).?, 0x5167_0001 + grp, 4.0);
            for (g_t.hostSlice(u16).?, 0..) |*dst, idx| {
                // Cover every single 16-bit BF16 bit pattern when grp==1, and full sweep of special/normal patterns for grp==8
                dst.* = @truncate(idx *% (if (grp == 1) @as(usize, 1) else @as(usize, 9)));
            }
            @memset(y_v1.hostSlice(u16).?, 0xDEAD);
            @memset(y_v2.hostSlice(u16).?, 0xBEEF);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            const pv1 = V1GmParams{ .n_elems = n_el, .group_size = grp };
            enc.setPipeline(pso_v1_gm);
            try enc.setTensorReadOnly(x_t, 0);
            try enc.setTensorReadOnly(g_t, 1);
            try enc.setTensorReadOnly(sigtab_t, 2);
            try enc.setTensor(y_v1, 3);
            try enc.setValue(V1GmParams, &pv1, 4);
            try enc.dispatchThreadgroups(.{ ceilDiv(n_el, 256), 1, 1 }, .{ 256, 1, 1 });

            _ = try bf16.sigtab_gates.encodeSigmoidGateMul(ctx.dev, &ctx.pipelines, &enc, .{
                .x = x_t,
                .gate = g_t,
                .sigtab = sigtab_t,
                .y_out = y_v2,
                .group_size = grp,
            });
            enc.end();
            _ = try cb.commitAndWait();

            const bad = countBitMismatchesU16(y_v1.hostSlice(u16).?, y_v2.hostSlice(u16).?);
            std.debug.print("[v2-vs-v1 eq] nax_bf16 sigtab_sigmoid_gate_mul (N={d}, grp={d}): bit_mismatches={d}\n", .{ n_el, grp, bad });
            try std.testing.expectEqual(@as(usize, 0), bad);
        }

        // 7b) StridedSigmoidGateMul: 4D [2, 4, 32, 256] = 65,536 elems with transposed x_strides [B, H, S, D]
        {
            const B: u32 = 2;
            const S: u32 = 4;
            const H: u32 = 32;
            const D: u32 = 256;
            const n_el: u32 = B * S * H * D; // 65,536
            const x_t = try arena.allocTensor(&.{@as(i32, @intCast(n_el))}, .bfloat16);
            const g_t = try arena.allocTensor(&.{@as(i32, @intCast(n_el))}, .bfloat16);
            const y_v1 = try arena.allocTensor(&.{@as(i32, @intCast(n_el))}, .bfloat16);
            const y_v2 = try arena.allocTensor(&.{@as(i32, @intCast(n_el))}, .bfloat16);

            fillRandomBf16(x_t.hostSlice(u16).?, 0x5167_0002, 4.0);
            for (g_t.hostSlice(u16).?, 0..) |*dst, idx| dst.* = @intCast(idx);
            @memset(y_v1.hostSlice(u16).?, 0xDEAD);
            @memset(y_v2.hostSlice(u16).?, 0xBEEF);

            // Non-contiguous transposed strides: x stored as [B, H, S, D], gate stored as [B, S, H, D]
            const meta: bf16.sigtab_gates.StridedMeta = .{
                .shape = .{ B, S, H, D },
                .x_strides = .{ H * S * D, D, S * D, 1 },
                .gate_strides = .{ S * H * D, H * D, D, 1 },
            };
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            const pv1 = V1SgmParams{
                .n_elems = n_el,
                .d_dim = D,
                .h_dim = H,
                .s_dim = S,
                .xs0 = meta.x_strides[0],
                .xs1 = meta.x_strides[1],
                .xs2 = meta.x_strides[2],
                .xs3 = meta.x_strides[3],
                .gs0 = meta.gate_strides[0],
                .gs1 = meta.gate_strides[1],
                .gs2 = meta.gate_strides[2],
                .gs3 = meta.gate_strides[3],
            };
            enc.setPipeline(pso_v1_sgm);
            try enc.setTensorReadOnly(x_t, 0);
            try enc.setTensorReadOnly(g_t, 1);
            try enc.setTensorReadOnly(sigtab_t, 2);
            try enc.setTensor(y_v1, 3);
            try enc.setValue(V1SgmParams, &pv1, 4);
            try enc.dispatchThreadgroups(.{ ceilDiv(n_el, 256), 1, 1 }, .{ 256, 1, 1 });

            _ = try bf16.sigtab_gates.encodeStridedSigmoidGateMul(ctx.dev, &ctx.pipelines, &enc, .{
                .x = x_t,
                .gate = g_t,
                .sigtab = sigtab_t,
                .y_out = y_v2,
                .meta = meta,
            });
            enc.end();
            _ = try cb.commitAndWait();

            const bad = countBitMismatchesU16(y_v1.hostSlice(u16).?, y_v2.hostSlice(u16).?);
            std.debug.print("[v2-vs-v1 eq] nax_bf16 sigtab_strided_sigmoid_gate_mul ([2,4,32,256] transposed): bit_mismatches={d}\n", .{bad});
            try std.testing.expectEqual(@as(usize, 0), bad);
        }

        // 7c) SwiGLU: ALL 65,536 BF16 bit patterns for gate
        {
            const n_el: u32 = @intCast(N_ALL);
            const g_t = try arena.allocTensor(&.{@as(i32, @intCast(n_el))}, .bfloat16);
            const u_t = try arena.allocTensor(&.{@as(i32, @intCast(n_el))}, .bfloat16);
            const y_v1 = try arena.allocTensor(&.{@as(i32, @intCast(n_el))}, .bfloat16);
            const y_v2 = try arena.allocTensor(&.{@as(i32, @intCast(n_el))}, .bfloat16);

            for (g_t.hostSlice(u16).?, 0..) |*dst, idx| dst.* = @intCast(idx);
            fillRandomBf16(u_t.hostSlice(u16).?, 0x5167_0003, 4.0);
            @memset(y_v1.hostSlice(u16).?, 0xDEAD);
            @memset(y_v2.hostSlice(u16).?, 0xBEEF);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            const pv1 = V1SwParams{ .n_elems = n_el };
            enc.setPipeline(pso_v1_sw);
            try enc.setTensorReadOnly(g_t, 0);
            try enc.setTensorReadOnly(u_t, 1);
            try enc.setTensorReadOnly(sigtab_t, 2);
            try enc.setTensor(y_v1, 3);
            try enc.setValue(V1SwParams, &pv1, 4);
            try enc.dispatchThreadgroups(.{ ceilDiv(n_el, 256), 1, 1 }, .{ 256, 1, 1 });

            _ = try bf16.sigtab_gates.encodeSwiglu(ctx.dev, &ctx.pipelines, &enc, .{
                .gate = g_t,
                .up = u_t,
                .sigtab = sigtab_t,
                .y_out = y_v2,
            });
            enc.end();
            _ = try cb.commitAndWait();

            const bad = countBitMismatchesU16(y_v1.hostSlice(u16).?, y_v2.hostSlice(u16).?);
            std.debug.print("[v2-vs-v1 eq] nax_bf16 sigtab_swiglu (all 65536 BF16 patterns): bit_mismatches={d}\n", .{bad});
            try std.testing.expectEqual(@as(usize, 0), bad);
        }

        // 7d) SwiGLU Joined: BOTH F=256 (aligned) and F=257 (unaligned non-pow2 stride) covering ALL 65,536 patterns
        inline for (.{ .{ @as(u32, 256), @as(u32, 256) }, .{ @as(u32, 256), @as(u32, 257) } }) |cfg| {
            const rows = cfg[0];
            const f_dim = cfg[1];
            const n_el = rows * f_dim;
            const both_t = try arena.allocTensor(&.{ @as(i32, @intCast(rows)), @as(i32, @intCast(2 * f_dim)) }, .bfloat16);
            const y_v1 = try arena.allocTensor(&.{ @as(i32, @intCast(rows)), @as(i32, @intCast(f_dim)) }, .bfloat16);
            const y_v2 = try arena.allocTensor(&.{ @as(i32, @intCast(rows)), @as(i32, @intCast(f_dim)) }, .bfloat16);

            const both_s = both_t.hostSlice(u16).?;
            var prng = std.Random.DefaultPrng.init(0x5167_0004 + f_dim);
            const rng = prng.random();
            for (0..rows) |r| {
                for (0..f_dim) |c| {
                    const flat = r * f_dim + c;
                    both_s[r * (2 * f_dim) + c] = @truncate(flat); // covers all 65,536 patterns!
                    const uf: f32 = (rng.float(f32) * 2.0 - 1.0) * 4.0;
                    both_s[r * (2 * f_dim) + f_dim + c] = @intCast(@as(u32, @bitCast(uf)) >> 16);
                }
            }
            @memset(y_v1.hostSlice(u16).?, 0xDEAD);
            @memset(y_v2.hostSlice(u16).?, 0xBEEF);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            const pv1 = V1SwjParams{ .n_elems = n_el, .f_dim = f_dim };
            enc.setPipeline(pso_v1_swj);
            try enc.setTensorReadOnly(both_t, 0);
            try enc.setTensorReadOnly(sigtab_t, 1);
            try enc.setTensor(y_v1, 2);
            try enc.setValue(V1SwjParams, &pv1, 3);
            try enc.dispatchThreadgroups(.{ ceilDiv(n_el, 256), 1, 1 }, .{ 256, 1, 1 });

            _ = try bf16.sigtab_gates.encodeSwigluJoined(ctx.dev, &ctx.pipelines, &enc, .{
                .both = both_t,
                .sigtab = sigtab_t,
                .y_out = y_v2,
            });
            enc.end();
            _ = try cb.commitAndWait();

            const bad = countBitMismatchesU16(y_v1.hostSlice(u16).?, y_v2.hostSlice(u16).?);
            std.debug.print("[v2-vs-v1 eq] nax_bf16 sigtab_swiglu_joined (rows={d}, F={d}): bit_mismatches={d}\n", .{ rows, f_dim, bad });
            try std.testing.expectEqual(@as(usize, 0), bad);
        }
    }

    // 8) MOE-19 SPLIT2 HINT4L G16-M8 -> INT8 Unpack (`Hint4lUnpackV43Core`) 0-ULP GPU parity
    {
        // Load & SHA-256 verify the verbatim 4096-entry LUT_M8 for the v1 baseline shader.
        const io = std.Io.Threaded.global_single_threaded.io();
        const cwd = std.Io.Dir.cwd();
        const lut_src = try cwd.readFileAlloc(io, "groups/nax_int8/kernels/nax_int8_luts.qkh.hpp", std.testing.allocator, .limited(2 * 1024 * 1024));
        defer std.testing.allocator.free(lut_src);
        const start_decl = std.mem.indexOf(u8, lut_src, "qs_hint4_lut_g16_m8[4096]").?;
        const after_endif = std.mem.indexOfPos(u8, lut_src, start_decl, "#endif").?;
        const end_arr = std.mem.indexOfPos(u8, lut_src, after_endif, "};").?;
        const lut_t = try arena.allocTensor(&.{4096}, .int8);
        const lut_s = lut_t.hostSlice(i8).?;
        var lut_idx: usize = 0;
        var it_lut = std.mem.tokenizeAny(u8, lut_src[after_endif + "#endif".len .. end_arr], " \t\r\n,");
        while (it_lut.next()) |tok| {
            lut_s[lut_idx] = try std.fmt.parseInt(i8, tok, 10);
            lut_idx += 1;
        }
        try std.testing.expectEqual(@as(usize, 4096), lut_idx);

        const pso_v1_u = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = "v1_hint4l_g16_m8_unpack_i8",
            .msl_source = V1_HINT4L_UNPACK_EPI01_SRC,
            .math_mode = .fast,
        });
        const V1UnpackParams = extern struct { total_rows: u32, k_dim: u32, row_off: u32 };

        // Cover full aligned+tail (row_off=0) AND SPLIT2 non-zero row slice (row_off=14 out of 33 rows)
        inline for (.{
            .{ @as(u32, 33), @as(u32, 33), @as(u32, 512), @as(u32, 0) },
            .{ @as(u32, 33), @as(u32, 19), @as(u32, 768), @as(u32, 14) },
        }) |cfg| {
            const src_rows = cfg[0];
            const out_rows = cfg[1];
            const k_dim = cfg[2];
            const row_off = cfg[3];

            const w_pack = try arena.allocTensor(&.{ @as(i32, @intCast(src_rows)), @as(i32, @intCast(k_dim / 2)) }, .uint8);
            const m_scales = try arena.allocTensor(&.{ @as(i32, @intCast(src_rows)), @as(i32, @intCast(k_dim / 16)) }, .uint8);
            const q_v1 = try arena.allocTensor(&.{ @as(i32, @intCast(out_rows)), @as(i32, @intCast(k_dim)) }, .int8);
            const q_v2 = try arena.allocTensor(&.{ @as(i32, @intCast(out_rows)), @as(i32, @intCast(k_dim)) }, .int8);

            var prng = std.Random.DefaultPrng.init(0x4834_0001 + row_off);
            const rng = prng.random();
            for (w_pack.hostSlice(u8).?) |*b| b.* = rng.int(u8);
            for (m_scales.hostSlice(u8).?) |*b| b.* = rng.int(u8);
            @memset(q_v1.hostSlice(i8).?, 0x55);
            @memset(q_v2.hostSlice(i8).?, -0x55);

            const total_chunks16: u32 = out_rows * (k_dim / 16);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            const pv1 = V1UnpackParams{ .total_rows = out_rows, .k_dim = k_dim, .row_off = row_off };
            enc.setPipeline(pso_v1_u);
            try enc.setTensorReadOnly(w_pack, 0);
            try enc.setTensorReadOnly(m_scales, 1);
            try enc.setTensorReadOnly(lut_t, 2);
            try enc.setTensor(q_v1, 3);
            try enc.setValue(V1UnpackParams, &pv1, 4);
            try enc.dispatchThreadgroups(.{ ceilDiv(total_chunks16, 2048), 1, 1 }, .{ 256, 1, 1 });

            _ = try int8.hint4l_unpack.encodeUnpackG16M8(ctx.dev, &ctx.pipelines, &enc, .{
                .w_pack = w_pack,
                .m_scales = m_scales,
                .q_out = q_v2,
                .row_off = row_off,
            });
            enc.end();
            _ = try cb.commitAndWait();

            const s1 = q_v1.hostSlice(i8).?;
            const s2 = q_v2.hostSlice(i8).?;
            var bad: usize = 0;
            for (s1, s2) |a, b| {
                if (a != b) bad += 1;
            }
            std.debug.print("[v2-vs-v1 eq] nax_int8 hint4l_g16_m8_unpack (src={d}, out={d}, K={d}, row_off={d}): byte_mismatches={d}\n", .{ src_rows, out_rows, k_dim, row_off, bad });
            try std.testing.expectEqual(@as(usize, 0), bad);

            // Red-first SPLIT2 proof: row_off=14 output MUST differ from row_off=0 slice on same w_pack.
            if (row_off > 0) {
                const q_zero = try arena.allocTensor(&.{ @as(i32, @intCast(out_rows)), @as(i32, @intCast(k_dim)) }, .int8);
                var cb0 = try ctx.beginCommandBuffer(true);
                var enc0 = try cb0.beginCompute();
                _ = try int8.hint4l_unpack.encodeUnpackG16M8(ctx.dev, &ctx.pipelines, &enc0, .{
                    .w_pack = w_pack,
                    .m_scales = m_scales,
                    .q_out = q_zero,
                    .row_off = 0,
                });
                enc0.end();
                _ = try cb0.commitAndWait();
                try std.testing.expect(!std.mem.eql(i8, s2, q_zero.hostSlice(i8).?));
            }
        }
    }

    // 9) EPI-01 `attnGateMulRot` BF16 & F16 on Unified `Fwht256BlockCore` (0-ULP vs verbatim EPI_MODE==2)
    {
        const pso_v1_bf16 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = "v1_epi01_attn_gate_mul_rot_bf16",
            .msl_source = V1_HINT4L_UNPACK_EPI01_SRC,
            .math_mode = .mlx_safe,
        });
        const pso_v1_f16 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = "v1_epi01_attn_gate_mul_rot_f16",
            .msl_source = V1_HINT4L_UNPACK_EPI01_SRC,
            .math_mode = .mlx_safe,
        });
        const V1Epi01Params = extern struct { h_cnt: u32, m_rows: u32, q_stride: u32 };

        inline for (.{ .{ .bfloat16, "bf16", pso_v1_bf16 }, .{ .float16, "f16", pso_v1_f16 } }) |dt_cfg| {
            const out_dt: qs.types.DType = dt_cfg[0];
            const dt_name = dt_cfg[1];
            const pso_v1_e = dt_cfg[2];

            // M=1 (decode), M=7 (partial 4-SG TG tail), M=16 (multi-TG), non-tight q_stride = H*512 + 128
            inline for (.{ .{ @as(u32, 16), @as(u32, 1) }, .{ @as(u32, 16), @as(u32, 7) }, .{ @as(u32, 16), @as(u32, 16) } }) |sh| {
                const H = sh[0];
                const M = sh[1];
                const q_stride: u32 = H * 512 + 128;

                const attn_t = try arena.allocTensor(&.{ @as(i32, @intCast(H)), @as(i32, @intCast(M)), 256 }, .bfloat16);
                const qproj_t = try arena.allocTensor(&.{ @as(i32, @intCast(M)), @as(i32, @intCast(q_stride)) }, .bfloat16);
                const y_v1 = try arena.allocTensor(&.{ @as(i32, @intCast(M)), @as(i32, @intCast(H * 256)) }, out_dt);
                const y_v2 = try arena.allocTensor(&.{ @as(i32, @intCast(M)), @as(i32, @intCast(H * 256)) }, out_dt);

                fillRandomBf16(attn_t.hostSlice(u16).?, 0xE910_0001 + M, 2.0);
                fillRandomBf16(qproj_t.hostSlice(u16).?, 0xE910_0101 + M, 3.0);
                @memset(y_v1.hostSlice(u16).?, 0xDEAD);
                @memset(y_v2.hostSlice(u16).?, 0xBEEF);

                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                const pv1 = V1Epi01Params{ .h_cnt = H, .m_rows = M, .q_stride = q_stride };
                enc.setPipeline(pso_v1_e);
                try enc.setTensorReadOnly(attn_t, 0);
                try enc.setTensorReadOnly(qproj_t, 1);
                try enc.setTensor(y_v1, 2);
                try enc.setValue(V1Epi01Params, &pv1, 3);
                try enc.dispatchThreadgroups(.{ H, M, 1 }, .{ 32, 1, 1 });

                _ = try qwen4.int8.encodeAttnGateMulRot(ctx.dev, &ctx.pipelines, &enc, .{
                    .attn_out = attn_t,
                    .q_proj = qproj_t,
                    .x_rot_out = y_v2,
                });
                enc.end();
                _ = try cb.commitAndWait();

                const bad = countBitMismatchesU16(y_v1.hostSlice(u16).?, y_v2.hostSlice(u16).?);
                std.debug.print("[v2-vs-v1 eq] qwen4 epi01_attn_gate_mul_rot_{s} (H={d}, M={d}, q_stride={d}): bit_mismatches={d}\n", .{ dt_name, H, M, q_stride, bad });
                try std.testing.expectEqual(@as(usize, 0), bad);
            }
        }
    }

    // 10) Unified FWHT-256 Epilogues: EPI=4 (strided attn quant), EPI=1 (GDN rot BF16/F16),
    //     EPI=3 (GDN quant), EPI=9 (RMSNorm+rot BF16/F16) — 0-ULP vs verbatim v1 epilogue.metal
    {
        try arena.reset();
        const pso_e4 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_epi4_attn_gate_mul_quant", .msl_source = V1_EPI_1_3_4_9_SRC, .math_mode = .mlx_safe });
        const pso_e1_bf = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_epi1_gdn_norm_gate_rot_bf16", .msl_source = V1_EPI_1_3_4_9_SRC, .math_mode = .mlx_safe });
        const pso_e1_f16 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_epi1_gdn_norm_gate_rot_f16", .msl_source = V1_EPI_1_3_4_9_SRC, .math_mode = .mlx_safe });
        const pso_e3 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_epi3_gdn_norm_gate_quant", .msl_source = V1_EPI_1_3_4_9_SRC, .math_mode = .mlx_safe });
        const pso_e9_bf = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_epi9_rms_norm_rot_bf16", .msl_source = V1_EPI_1_3_4_9_SRC, .math_mode = .mlx_safe });
        const pso_e9_f16 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_epi9_rms_norm_rot_f16", .msl_source = V1_EPI_1_3_4_9_SRC, .math_mode = .mlx_safe });

        // 10a) EPI=4 strided attnGateMulQuantPrefill (H=16, M=19, q_stride=H*512+128)
        {
            const V1E4P = extern struct { h_cnt: u32, m_rows: u32, q_stride: u32 };
            const H: u32 = 16;
            const M: u32 = 19;
            const q_stride: u32 = H * 512 + 128;
            const attn_t = try arena.allocTensor(&.{ @as(i32, H), @as(i32, M), 256 }, .bfloat16);
            const qproj_t = try arena.allocTensor(&.{ @as(i32, M), @as(i32, q_stride) }, .bfloat16);
            const q_v1 = try arena.allocTensor(&.{ @as(i32, M), @as(i32, H * 256) }, .int8);
            const s_v1 = try arena.allocTensor(&.{ @as(i32, H), @as(i32, M) }, .float32);
            const q_v2 = try arena.allocTensor(&.{ @as(i32, M), @as(i32, H * 256) }, .int8);
            const s_v2 = try arena.allocTensor(&.{ @as(i32, H), @as(i32, M) }, .float32);
            fillRandomBf16(attn_t.hostSlice(u16).?, 0xE400_0001, 2.0);
            fillRandomBf16(qproj_t.hostSlice(u16).?, 0xE400_0002, 3.0);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            const pv1 = V1E4P{ .h_cnt = H, .m_rows = M, .q_stride = q_stride };
            enc.setPipeline(pso_e4);
            try enc.setTensorReadOnly(attn_t, 0);
            try enc.setTensorReadOnly(qproj_t, 1);
            try enc.setTensor(q_v1, 2);
            try enc.setTensor(s_v1, 3);
            try enc.setValue(V1E4P, &pv1, 4);
            try enc.dispatchThreadgroups(.{ H, M, 1 }, .{ 32, 1, 1 });

            _ = try qwen4.int8.encodeStridedAttnGateQuant(ctx.dev, &ctx.pipelines, &enc, .{
                .attn_out = attn_t,
                .q_proj = qproj_t,
                .q_out = q_v2,
                .s_out = s_v2,
            });
            enc.end();
            _ = try cb.commitAndWait();

            var q_bad: usize = 0;
            for (q_v1.hostSlice(i8).?, q_v2.hostSlice(i8).?) |a, b| {
                if (a != b) q_bad += 1;
            }
            const s_bad = countBitMismatchesF32(s_v1.hostSlice(f32).?, s_v2.hostSlice(f32).?);
            std.debug.print("[v2-vs-v1 eq] qwen4 epi4_strided_attn_gate_quant (H={d}, M={d}): q_mismatches={d} s_mismatches={d}\n", .{ H, M, q_bad, s_bad });
            try std.testing.expectEqual(@as(usize, 0), q_bad);
            try std.testing.expectEqual(@as(usize, 0), s_bad);
        }

        // 10b) EPI=1 (BF16 & F16) and EPI=3 (B256F quant): GDN per-head RMSNorm(128) + sigmoid(z) -> FWHT-256
        {
            const V1GdnP = extern struct { hv: u32, m_rows: u32, z_stride: u32, z_off: u32, eps_bits: u32 };
            const HV: u32 = 32;
            const M: u32 = 13;
            const z_off: u32 = 256;
            const z_stride: u32 = z_off + HV * 128 + 128;
            const eps: f32 = 1e-6;
            const y_t = try arena.allocTensor(&.{ @as(i32, M), @as(i32, HV), 128 }, .bfloat16);
            const z_t = try arena.allocTensor(&.{ @as(i32, M), @as(i32, z_stride) }, .bfloat16);
            const nw_t = try arena.allocTensor(&.{128}, .bfloat16);
            fillRandomBf16(y_t.hostSlice(u16).?, 0xE130_0001, 2.0);
            fillRandomBf16(z_t.hostSlice(u16).?, 0xE130_0002, 3.0);
            fillRandomBf16(nw_t.hostSlice(u16).?, 0xE130_0003, 1.5);

            inline for (.{ .{ .bfloat16, "bf16", pso_e1_bf }, .{ .float16, "f16", pso_e1_f16 } }) |dt_cfg| {
                const o_v1 = try arena.allocTensor(&.{ @as(i32, M), @as(i32, HV * 128) }, dt_cfg[0]);
                const o_v2 = try arena.allocTensor(&.{ @as(i32, M), @as(i32, HV * 128) }, dt_cfg[0]);
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                const pv1 = V1GdnP{ .hv = HV, .m_rows = M, .z_stride = z_stride, .z_off = z_off, .eps_bits = @bitCast(eps) };
                enc.setPipeline(dt_cfg[2]);
                try enc.setTensorReadOnly(y_t, 0);
                try enc.setTensorReadOnly(z_t, 1);
                try enc.setTensorReadOnly(nw_t, 2);
                try enc.setTensor(o_v1, 3);
                try enc.setValue(V1GdnP, &pv1, 4);
                try enc.dispatchThreadgroups(.{ HV / 2, M, 1 }, .{ 32, 1, 1 });

                _ = try qwen4.int8.encodeGdnNormGateRot(ctx.dev, &ctx.pipelines, &enc, .{
                    .y_in = y_t,
                    .z_buf = z_t,
                    .norm_w = nw_t,
                    .x_rot_out = o_v2,
                    .z_off = z_off,
                    .eps = eps,
                });
                enc.end();
                _ = try cb.commitAndWait();

                const bad = countBitMismatchesU16(o_v1.hostSlice(u16).?, o_v2.hostSlice(u16).?);
                std.debug.print("[v2-vs-v1 eq] qwen4 epi1_gdn_norm_gate_rot_{s} (HV={d}, M={d}, z_off={d}): bit_mismatches={d}\n", .{ dt_cfg[1], HV, M, z_off, bad });
                try std.testing.expectEqual(@as(usize, 0), bad);
            }

            // EPI=3 quant
            const q_v1 = try arena.allocTensor(&.{ @as(i32, M), @as(i32, HV * 128) }, .int8);
            const s_v1 = try arena.allocTensor(&.{ @as(i32, HV / 2), @as(i32, M) }, .float32);
            const q_v2 = try arena.allocTensor(&.{ @as(i32, M), @as(i32, HV * 128) }, .int8);
            const s_v2 = try arena.allocTensor(&.{ @as(i32, HV / 2), @as(i32, M) }, .float32);
            var cb3 = try ctx.beginCommandBuffer(true);
            var enc3 = try cb3.beginCompute();
            const pv3 = V1GdnP{ .hv = HV, .m_rows = M, .z_stride = z_stride, .z_off = z_off, .eps_bits = @bitCast(eps) };
            enc3.setPipeline(pso_e3);
            try enc3.setTensorReadOnly(y_t, 0);
            try enc3.setTensorReadOnly(z_t, 1);
            try enc3.setTensorReadOnly(nw_t, 2);
            try enc3.setTensor(q_v1, 3);
            try enc3.setTensor(s_v1, 4);
            try enc3.setValue(V1GdnP, &pv3, 5);
            try enc3.dispatchThreadgroups(.{ HV / 2, M, 1 }, .{ 32, 1, 1 });

            _ = try qwen4.int8.encodeGdnNormGateQuant(ctx.dev, &ctx.pipelines, &enc3, .{
                .y_in = y_t,
                .z_buf = z_t,
                .norm_w = nw_t,
                .q_out = q_v2,
                .s_out = s_v2,
                .z_off = z_off,
                .eps = eps,
            });
            enc3.end();
            _ = try cb3.commitAndWait();

            var q3_bad: usize = 0;
            for (q_v1.hostSlice(i8).?, q_v2.hostSlice(i8).?) |a, b| {
                if (a != b) q3_bad += 1;
            }
            const s3_bad = countBitMismatchesF32(s_v1.hostSlice(f32).?, s_v2.hostSlice(f32).?);
            std.debug.print("[v2-vs-v1 eq] qwen4 epi3_gdn_norm_gate_quant (HV={d}, M={d}, z_off={d}): q_mismatches={d} s_mismatches={d}\n", .{ HV, M, z_off, q3_bad, s3_bad });
            try std.testing.expectEqual(@as(usize, 0), q3_bad);
            try std.testing.expectEqual(@as(usize, 0), s3_bad);
        }

        // 10c) EPI=9 rmsNormRotH256 (BF16 & F16): norm_dim=2048 with BOTH row_dim=2048 and row_dim=512
        {
            const V1E9P = extern struct { m_rows: u32, norm_dim: u32, row_dim: u32, eps_bits: u32 };
            const M: u32 = 9;
            const norm_dim: u32 = 2048;
            const eps: f32 = 1e-6;
            const x_t = try arena.allocTensor(&.{ @as(i32, M), @as(i32, norm_dim) }, .bfloat16);
            const nw_t = try arena.allocTensor(&.{@as(i32, norm_dim)}, .bfloat16);
            fillRandomBf16(x_t.hostSlice(u16).?, 0xE900_0001, 2.5);
            fillRandomBf16(nw_t.hostSlice(u16).?, 0xE900_0002, 1.2);

            inline for (.{ @as(u32, 2048), @as(u32, 512) }) |row_dim| {
                inline for (.{ .{ .bfloat16, "bf16", pso_e9_bf }, .{ .float16, "f16", pso_e9_f16 } }) |dt_cfg| {
                    const o_v1 = try arena.allocTensor(&.{ @as(i32, M), @as(i32, norm_dim) }, dt_cfg[0]);
                    const o_v2 = try arena.allocTensor(&.{ @as(i32, M), @as(i32, norm_dim) }, dt_cfg[0]);
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    const pv9 = V1E9P{ .m_rows = M, .norm_dim = norm_dim, .row_dim = row_dim, .eps_bits = @bitCast(eps) };
                    enc.setPipeline(dt_cfg[2]);
                    try enc.setTensorReadOnly(x_t, 0);
                    try enc.setTensorReadOnly(nw_t, 1);
                    try enc.setTensor(o_v1, 2);
                    try enc.setValue(V1E9P, &pv9, 3);
                    try enc.dispatchThreadgroups(.{ 1, M, 1 }, .{ (norm_dim / 256) * 32, 1, 1 });

                    _ = try qwen4.int8.encodeRmsNormRot(ctx.dev, &ctx.pipelines, &enc, .{
                        .x_in = x_t,
                        .norm_w = nw_t,
                        .x_rot_out = o_v2,
                        .row_dim = row_dim,
                        .eps = eps,
                    });
                    enc.end();
                    _ = try cb.commitAndWait();

                    const bad = countBitMismatchesU16(o_v1.hostSlice(u16).?, o_v2.hostSlice(u16).?);
                    std.debug.print("[v2-vs-v1 eq] qwen4 epi9_rms_norm_rot_{s} (M={d}, norm={d}, row={d}): bit_mismatches={d}\n", .{ dt_cfg[1], M, norm_dim, row_dim, bad });
                    try std.testing.expectEqual(@as(usize, 0), bad);
                }
            }
        }
    }

    // 11. HINT8_STEP=1 (`h256_rot_{bf16,f16}`), STEP=6 (`lm_head_hint8_block_argmax`),
    //     STEP=10 (`lm_head_q4_g64_block_argmax`), & STEP=7 (`block_argmax_reduce_pmass`)
    {
        try arena.reset();
        const pso_s1_bf = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step1_h256_rot_bf16", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe });
        const pso_s1_f16 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step1_h256_rot_f16", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe });
        const pso_s6 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step6_hint8_block_argmax", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe });
        const pso_s10 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step10_q4_g64_block_argmax", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe });
        const pso_s7 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step7_reduce_pmass", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe });

        // 11a) STEP=1 pure H256 rotation (bf16 & f16)
        {
            const V1S1P = extern struct { m_rows: u32, k_dim: u32 };
            const K: u32 = 2048;
            const nb: u32 = K / 256;
            inline for (.{ @as(u32, 1), @as(u32, 7), @as(u32, 16) }) |M| {
                const x_t = try arena.allocTensor(&.{ @as(i32, M), @as(i32, K) }, .bfloat16);
                fillRandomBf16(x_t.hostSlice(u16).?, 0x5100_0000 + M, 2.0);
                inline for (.{ .{ .bfloat16, "bf16", pso_s1_bf }, .{ .float16, "f16", pso_s1_f16 } }) |dt_cfg| {
                    const o_v1 = try arena.allocTensor(&.{ @as(i32, M), @as(i32, K) }, dt_cfg[0]);
                    const o_v2 = try arena.allocTensor(&.{ @as(i32, M), @as(i32, K) }, dt_cfg[0]);
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    const p1 = V1S1P{ .m_rows = M, .k_dim = K };
                    enc.setPipeline(dt_cfg[2]);
                    try enc.setTensorReadOnly(x_t, 0);
                    try enc.setTensor(o_v1, 1);
                    try enc.setValue(V1S1P, &p1, 2);
                    try enc.dispatchThreadgroups(.{ (nb + 3) / 4, M, 1 }, .{ 128, 1, 1 });

                    _ = try qwen4.int8.encodeH256Rot(ctx.dev, &ctx.pipelines, &enc, .{ .x_in = x_t, .x_rot_out = o_v2 });
                    enc.end();
                    _ = try cb.commitAndWait();

                    const bad = countBitMismatchesU16(o_v1.hostSlice(u16).?, o_v2.hostSlice(u16).?);
                    std.debug.print("[v2-vs-v1 eq] qwen4 h256_rot_{s} (M={d}, K={d}): bit_mismatches={d}\n", .{ dt_cfg[1], M, K, bad });
                    try std.testing.expectEqual(@as(usize, 0), bad);
                }
            }
        }

        // 11b) STEP=6 HINT8 B256F LM-Head Block Argmax + STEP=7 Reduce Pmass
        {
            const V1LmP = extern struct { m_rows: u32, vocab: u32, k_dim: u32, n_tot: u32, num_tgs: u32, has_mask: u32, softcap_bits: u32, inv_softcap_bits: u32 };
            const V1RedP = extern struct { m_rows: u32, num_tgs: u32, shards: u32, vocab: u32 };
            const VOCAB: u32 = 523;
            const N_TOT: u32 = 528;
            const K: u32 = 512;
            const NB: u32 = K / 256;
            const NUM_TGS: u32 = (VOCAB + 15) / 16;
            const SHARDS: u32 = 4;

            const wq = try arena.allocTensor(&.{ @as(i32, N_TOT), @as(i32, K) }, .int8);
            const ws = try arena.allocTensor(&.{ @as(i32, NB), @as(i32, N_TOT) }, .float32);
            const mask = try arena.allocTensor(&.{@as(i32, VOCAB)}, .uint8);
            fillRandomI8(wq.hostSlice(i8).?, 0x5600_0001);
            // Force exact tie between rows 17 and 42 so lowest-index tie-break is exercised!
            const wq_s = wq.hostSlice(i8).?;
            @memcpy(wq_s[42 * K .. 43 * K], wq_s[17 * K .. 18 * K]);
            fillRandomPosF32(ws.hostSlice(f32).?, 0x5600_0002, 0.005, 0.02);
            const ws_s = ws.hostSlice(f32).?;
            ws_s[42] = ws_s[17];
            ws_s[N_TOT + 42] = ws_s[N_TOT + 17];
            const ms = mask.hostSlice(u8).?;
            for (ms, 0..) |*mv, idx| mv.* = if ((idx % 13) == 0 or idx == 17) 1 else 0;

            inline for (.{ @as(u32, 1), @as(u32, 7) }) |M| {
                const x_rot = try arena.allocTensor(&.{ @as(i32, M), @as(i32, K) }, .bfloat16);
                fillRandomBf16(x_rot.hostSlice(u16).?, 0x5601_0000 + M, 0.8);
                inline for (.{ .{ false, @as(f32, 0.0), "plain" }, .{ true, @as(f32, 30.0), "softcap+mask" } }) |mode_cfg| {
                    const ov_v1 = try arena.allocTensor(&.{ @as(i32, M), @as(i32, NUM_TGS) }, .float32);
                    const oi_v1 = try arena.allocTensor(&.{ @as(i32, M), @as(i32, NUM_TGS) }, .int32);
                    const pm_v1 = try arena.allocTensor(&.{ @as(i32, M), @as(i32, SHARDS), 4 }, .float32);
                    const ov_v2 = try arena.allocTensor(&.{ @as(i32, M), @as(i32, NUM_TGS) }, .float32);
                    const oi_v2 = try arena.allocTensor(&.{ @as(i32, M), @as(i32, NUM_TGS) }, .int32);
                    const pm_v2 = try arena.allocTensor(&.{ @as(i32, M), @as(i32, SHARDS), 4 }, .float32);

                    const sc_bits: u32 = if (mode_cfg[1] > 0.0) @bitCast(mode_cfg[1]) else 0;
                    const inv_bits: u32 = if (mode_cfg[1] > 0.0) @bitCast(@as(f32, 1.0 / mode_cfg[1])) else 0;
                    const p6 = V1LmP{ .m_rows = M, .vocab = VOCAB, .k_dim = K, .n_tot = N_TOT, .num_tgs = NUM_TGS, .has_mask = if (mode_cfg[0]) 1 else 0, .softcap_bits = sc_bits, .inv_softcap_bits = inv_bits };
                    const p7 = V1RedP{ .m_rows = M, .num_tgs = NUM_TGS, .shards = SHARDS, .vocab = VOCAB };

                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    enc.setPipeline(pso_s6);
                    try enc.setTensorReadOnly(x_rot, 0);
                    try enc.setTensorReadOnly(wq, 1);
                    try enc.setTensorReadOnly(ws, 2);
                    try enc.setTensorReadOnly(mask, 3);
                    try enc.setTensor(ov_v1, 4);
                    try enc.setTensor(oi_v1, 5);
                    try enc.setValue(V1LmP, &p6, 6);
                    try enc.dispatchThreadgroups(.{ NUM_TGS, 1, 1 }, .{ 256, 1, 1 });

                    enc.setPipeline(pso_s7);
                    try enc.setTensorReadOnly(ov_v1, 0);
                    try enc.setTensorReadOnly(oi_v1, 1);
                    try enc.setTensor(pm_v1, 2);
                    try enc.setValue(V1RedP, &p7, 3);
                    try enc.dispatchThreadgroups(.{ SHARDS, M, 1 }, .{ 256, 1, 1 });

                    _ = try int8.lm_head_argmax.encodeLmHeadHint8BlockArgmax(ctx.dev, &ctx.pipelines, &enc, .{
                        .x_rot = x_rot,
                        .wq = wq,
                        .ws = ws,
                        .mask = mask,
                        .out_v = ov_v2,
                        .out_i = oi_v2,
                        .vocab = VOCAB,
                        .has_mask = mode_cfg[0],
                        .softcap = mode_cfg[1],
                    });
                    _ = try int8.lm_head_argmax.encodeBlockArgmaxReducePmass(ctx.dev, &ctx.pipelines, &enc, .{
                        .out_v = ov_v2,
                        .out_i = oi_v2,
                        .pmass = pm_v2,
                        .vocab = VOCAB,
                    });
                    enc.end();
                    _ = try cb.commitAndWait();

                    const ov_bad = countBitMismatchesF32(ov_v1.hostSlice(f32).?, ov_v2.hostSlice(f32).?);
                    var oi_bad: usize = 0;
                    for (oi_v1.hostSlice(i32).?, oi_v2.hostSlice(i32).?) |a, b| {
                        if (a != b) oi_bad += 1;
                    }
                    const pm_bad = countBitMismatchesF32(pm_v1.hostSlice(f32).?, pm_v2.hostSlice(f32).?);
                    std.debug.print("[v2-vs-v1 eq] nax_int8 lm_head_hint8_argmax ({s}, M={d}, V={d}): v_bad={d} i_bad={d} pm_bad={d}\n", .{ mode_cfg[2], M, VOCAB, ov_bad, oi_bad, pm_bad });
                    try std.testing.expectEqual(@as(usize, 0), ov_bad);
                    try std.testing.expectEqual(@as(usize, 0), oi_bad);
                    try std.testing.expectEqual(@as(usize, 0), pm_bad);
                }
            }
        }

        // 11c) STEP=10 Q4-G64 LM-Head Block Argmax + STEP=7 Reduce Pmass
        {
            const V1LmP = extern struct { m_rows: u32, vocab: u32, k_dim: u32, n_tot: u32, num_tgs: u32, has_mask: u32, softcap_bits: u32, inv_softcap_bits: u32 };
            const V1RedP = extern struct { m_rows: u32, num_tgs: u32, shards: u32, vocab: u32 };
            const VOCAB: u32 = 523;
            const N_TOT: u32 = 544;
            const K: u32 = 512;
            const NG64: u32 = K / 64;
            const NUM_TGS: u32 = (VOCAB + 31) / 32;
            const SHARDS: u32 = 4;

            const wq_q4 = try arena.allocTensor(&.{ @as(i32, N_TOT), @as(i32, K / 2) }, .uint8);
            const ws_q4 = try arena.allocTensor(&.{ @as(i32, N_TOT), @as(i32, NG64) }, .float16);
            const mask = try arena.allocTensor(&.{@as(i32, VOCAB)}, .uint8);
            var rng = std.Random.DefaultPrng.init(0x5A00_0001);
            const r = rng.random();
            for (wq_q4.hostSlice(u8).?) |*b| b.* = r.int(u8);
            for (ws_q4.hostSlice(u16).?) |*s| {
                const fv: f16 = @floatCast(0.01 + r.float(f32) * 0.04);
                s.* = @bitCast(fv);
            }
            for (mask.hostSlice(u8).?, 0..) |*mv, idx| mv.* = if ((idx % 11) == 0) 1 else 0;

            inline for (.{ @as(u32, 1), @as(u32, 7) }) |M| {
                const x_rot = try arena.allocTensor(&.{ @as(i32, M), @as(i32, K) }, .bfloat16);
                fillRandomBf16(x_rot.hostSlice(u16).?, 0x5A01_0000 + M, 0.7);
                inline for (.{ .{ false, @as(f32, 0.0), "plain" }, .{ true, @as(f32, 30.0), "softcap+mask" } }) |mode_cfg| {
                    const ov_v1 = try arena.allocTensor(&.{ @as(i32, M), @as(i32, NUM_TGS) }, .float32);
                    const oi_v1 = try arena.allocTensor(&.{ @as(i32, M), @as(i32, NUM_TGS) }, .int32);
                    const pm_v1 = try arena.allocTensor(&.{ @as(i32, M), @as(i32, SHARDS), 4 }, .float32);
                    const ov_v2 = try arena.allocTensor(&.{ @as(i32, M), @as(i32, NUM_TGS) }, .float32);
                    const oi_v2 = try arena.allocTensor(&.{ @as(i32, M), @as(i32, NUM_TGS) }, .int32);
                    const pm_v2 = try arena.allocTensor(&.{ @as(i32, M), @as(i32, SHARDS), 4 }, .float32);

                    const sc_bits: u32 = if (mode_cfg[1] > 0.0) @bitCast(mode_cfg[1]) else 0;
                    const inv_bits: u32 = if (mode_cfg[1] > 0.0) @bitCast(@as(f32, 1.0 / mode_cfg[1])) else 0;
                    const p10 = V1LmP{ .m_rows = M, .vocab = VOCAB, .k_dim = K, .n_tot = N_TOT, .num_tgs = NUM_TGS, .has_mask = if (mode_cfg[0]) 1 else 0, .softcap_bits = sc_bits, .inv_softcap_bits = inv_bits };
                    const p7 = V1RedP{ .m_rows = M, .num_tgs = NUM_TGS, .shards = SHARDS, .vocab = VOCAB };

                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    enc.setPipeline(pso_s10);
                    try enc.setTensorReadOnly(x_rot, 0);
                    try enc.setTensorReadOnly(wq_q4, 1);
                    try enc.setTensorReadOnly(ws_q4, 2);
                    try enc.setTensorReadOnly(mask, 3);
                    try enc.setTensor(ov_v1, 4);
                    try enc.setTensor(oi_v1, 5);
                    try enc.setValue(V1LmP, &p10, 6);
                    try enc.dispatchThreadgroups(.{ NUM_TGS, 1, 1 }, .{ 256, 1, 1 });

                    enc.setPipeline(pso_s7);
                    try enc.setTensorReadOnly(ov_v1, 0);
                    try enc.setTensorReadOnly(oi_v1, 1);
                    try enc.setTensor(pm_v1, 2);
                    try enc.setValue(V1RedP, &p7, 3);
                    try enc.dispatchThreadgroups(.{ SHARDS, M, 1 }, .{ 256, 1, 1 });

                    _ = try int8.lm_head_argmax.encodeLmHeadQ4G64BlockArgmax(ctx.dev, &ctx.pipelines, &enc, .{
                        .x_rot = x_rot,
                        .wq_q4 = wq_q4,
                        .ws_q4 = ws_q4,
                        .mask = mask,
                        .out_v = ov_v2,
                        .out_i = oi_v2,
                        .vocab = VOCAB,
                        .has_mask = mode_cfg[0],
                        .softcap = mode_cfg[1],
                    });
                    _ = try int8.lm_head_argmax.encodeBlockArgmaxReducePmass(ctx.dev, &ctx.pipelines, &enc, .{
                        .out_v = ov_v2,
                        .out_i = oi_v2,
                        .pmass = pm_v2,
                        .vocab = VOCAB,
                    });
                    enc.end();
                    _ = try cb.commitAndWait();

                    const ov_bad = countBitMismatchesF32(ov_v1.hostSlice(f32).?, ov_v2.hostSlice(f32).?);
                    var oi_bad: usize = 0;
                    for (oi_v1.hostSlice(i32).?, oi_v2.hostSlice(i32).?) |a, b| {
                        if (a != b) oi_bad += 1;
                    }
                    const pm_bad = countBitMismatchesF32(pm_v1.hostSlice(f32).?, pm_v2.hostSlice(f32).?);
                    std.debug.print("[v2-vs-v1 eq] nax_int8 lm_head_q4_g64_argmax ({s}, M={d}, V={d}): v_bad={d} i_bad={d} pm_bad={d}\n", .{ mode_cfg[2], M, VOCAB, ov_bad, oi_bad, pm_bad });
                    try std.testing.expectEqual(@as(usize, 0), ov_bad);
                    try std.testing.expectEqual(@as(usize, 0), oi_bad);
                    try std.testing.expectEqual(@as(usize, 0), pm_bad);
                }
            }
        }
    }

    // 12. 1-Launch Fused MoE Routers (`MODE 27` decode BF16/F32 & `MODE 35` prefill INT8 NAX)
    //     + Single-TG `PairTiles` (`MODE 28`)
    {
        try arena.reset();
        const V1MoeRP = extern struct { m_rows: u32, k_dim: u32, e_cnt: u32, topk: u32 };
        const pso_m27_bf = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_mode27_router_decode_bf16", .msl_source = V1_MOE_ROUTERS_SRC, .math_mode = .mlx_safe });
        const pso_m27_f32 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_mode27_router_decode_f32", .msl_source = V1_MOE_ROUTERS_SRC, .math_mode = .mlx_safe });
        const pso_m35 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_mode35_router_prefill_i8_bf16", .msl_source = V1_MOE_ROUTERS_SRC, .math_mode = .mlx_safe });
        const pso_m28 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_mode28_pair_tiles", .msl_source = V1_MOE_ROUTERS_SRC, .math_mode = .mlx_safe });

        // 12a) MODE 27 Decode Router (M=1, 7, 16; K=2048, E=256, NK=8; BF16 & F32 outputs + forced expert tie!)
        {
            const K: u32 = 2048;
            const E: u32 = 256;
            const NK: u32 = 8;
            const w_r = try arena.allocTensor(&.{ @as(i32, K), @as(i32, E) }, .bfloat16);
            const w_sg = try arena.allocTensor(&.{@as(i32, K)}, .bfloat16);
            fillRandomBf16(w_r.hostSlice(u16).?, 0x2700_0001, 0.25);
            // Force exact expert tie between experts 19 and 103 across all K!
            const wr_s = w_r.hostSlice(u16).?;
            for (0..K) |k| wr_s[k * E + 103] = wr_s[k * E + 19];
            fillRandomBf16(w_sg.hostSlice(u16).?, 0x2700_0002, 0.25);

            inline for (.{ @as(u32, 1), @as(u32, 7), @as(u32, 16) }) |M| {
                const x_in = try arena.allocTensor(&.{ @as(i32, M), @as(i32, K) }, .bfloat16);
                fillRandomBf16(x_in.hostSlice(u16).?, 0x2701_0000 + M, 0.4);

                // BF16 output
                {
                    const ind_v1 = try arena.allocTensor(&.{@as(i32, M * NK)}, .uint32);
                    const sc_v1 = try arena.allocTensor(&.{@as(i32, M * NK)}, .bfloat16);
                    const sg_v1 = try arena.allocTensor(&.{@as(i32, M)}, .bfloat16);
                    const ind_v2 = try arena.allocTensor(&.{@as(i32, M * NK)}, .uint32);
                    const sc_v2 = try arena.allocTensor(&.{@as(i32, M * NK)}, .bfloat16);
                    const sg_v2 = try arena.allocTensor(&.{@as(i32, M)}, .bfloat16);

                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    const rp = V1MoeRP{ .m_rows = M, .k_dim = K, .e_cnt = E, .topk = NK };
                    enc.setPipeline(pso_m27_bf);
                    try enc.setTensorReadOnly(x_in, 0);
                    try enc.setTensorReadOnly(w_r, 1);
                    try enc.setTensorReadOnly(w_sg, 2);
                    try enc.setTensor(ind_v1, 3);
                    try enc.setTensor(sc_v1, 4);
                    try enc.setTensor(sg_v1, 5);
                    try enc.setValue(V1MoeRP, &rp, 6);
                    try enc.dispatchThreadgroups(.{ 1, M, 1 }, .{ 256, 1, 1 });

                    _ = try int8.moe_router.encodeMoeRouterDecode(ctx.dev, &ctx.pipelines, &enc, .{
                        .x_in = x_in,
                        .w_r = w_r,
                        .w_sg = w_sg,
                        .inds = ind_v2,
                        .scores = sc_v2,
                        .sg_logit = sg_v2,
                        .topk = NK,
                    });
                    enc.end();
                    _ = try cb.commitAndWait();

                    var ind_bad: usize = 0;
                    for (ind_v1.hostSlice(u32).?, ind_v2.hostSlice(u32).?) |a, b| {
                        if (a != b) ind_bad += 1;
                    }
                    const sc_bad = countBitMismatchesU16(sc_v1.hostSlice(u16).?, sc_v2.hostSlice(u16).?);
                    const sg_bad = countBitMismatchesU16(sg_v1.hostSlice(u16).?, sg_v2.hostSlice(u16).?);
                    std.debug.print("[v2-vs-v1 eq] nax_int8 moe_router_decode_bf16 (M={d}, K={d}, E={d}): inds_bad={d} sc_bad={d} sg_bad={d}\n", .{ M, K, E, ind_bad, sc_bad, sg_bad });
                    try std.testing.expectEqual(@as(usize, 0), ind_bad);
                    try std.testing.expectEqual(@as(usize, 0), sc_bad);
                    try std.testing.expectEqual(@as(usize, 0), sg_bad);
                }

                // F32 output
                {
                    const ind_v1 = try arena.allocTensor(&.{@as(i32, M * NK)}, .uint32);
                    const sc_v1 = try arena.allocTensor(&.{@as(i32, M * NK)}, .float32);
                    const sg_v1 = try arena.allocTensor(&.{@as(i32, M)}, .float32);
                    const ind_v2 = try arena.allocTensor(&.{@as(i32, M * NK)}, .uint32);
                    const sc_v2 = try arena.allocTensor(&.{@as(i32, M * NK)}, .float32);
                    const sg_v2 = try arena.allocTensor(&.{@as(i32, M)}, .float32);

                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    const rp = V1MoeRP{ .m_rows = M, .k_dim = K, .e_cnt = E, .topk = NK };
                    enc.setPipeline(pso_m27_f32);
                    try enc.setTensorReadOnly(x_in, 0);
                    try enc.setTensorReadOnly(w_r, 1);
                    try enc.setTensorReadOnly(w_sg, 2);
                    try enc.setTensor(ind_v1, 3);
                    try enc.setTensor(sc_v1, 4);
                    try enc.setTensor(sg_v1, 5);
                    try enc.setValue(V1MoeRP, &rp, 6);
                    try enc.dispatchThreadgroups(.{ 1, M, 1 }, .{ 256, 1, 1 });

                    _ = try int8.moe_router.encodeMoeRouterDecode(ctx.dev, &ctx.pipelines, &enc, .{
                        .x_in = x_in,
                        .w_r = w_r,
                        .w_sg = w_sg,
                        .inds = ind_v2,
                        .scores = sc_v2,
                        .sg_logit = sg_v2,
                        .topk = NK,
                    });
                    enc.end();
                    _ = try cb.commitAndWait();

                    var ind_bad: usize = 0;
                    for (ind_v1.hostSlice(u32).?, ind_v2.hostSlice(u32).?) |a, b| {
                        if (a != b) ind_bad += 1;
                    }
                    const sc_bad = countBitMismatchesF32(sc_v1.hostSlice(f32).?, sc_v2.hostSlice(f32).?);
                    const sg_bad = countBitMismatchesF32(sg_v1.hostSlice(f32).?, sg_v2.hostSlice(f32).?);
                    std.debug.print("[v2-vs-v1 eq] nax_int8 moe_router_decode_f32 (M={d}, K={d}, E={d}): inds_bad={d} sc_bad={d} sg_bad={d}\n", .{ M, K, E, ind_bad, sc_bad, sg_bad });
                    try std.testing.expectEqual(@as(usize, 0), ind_bad);
                    try std.testing.expectEqual(@as(usize, 0), sc_bad);
                    try std.testing.expectEqual(@as(usize, 0), sg_bad);
                }
            }
        }

        // 12b) MODE 35 Prefill INT8 NAX 1-Launch Router (M=37 [non-multiple of BM=32], K=2048, E=256, NK=8 + tie!)
        {
            const M: u32 = 37;
            const K: u32 = 2048;
            const E: u32 = 256;
            const NK: u32 = 8;
            const NB: u32 = K / 256;
            const xq = try arena.allocTensor(&.{ @as(i32, M), @as(i32, K) }, .int8);
            const xs = try arena.allocTensor(&.{ @as(i32, NB), @as(i32, M) }, .float32);
            const wr_q = try arena.allocTensor(&.{ @as(i32, E), @as(i32, K) }, .int8);
            const wr_s = try arena.allocTensor(&.{ @as(i32, NB), @as(i32, E) }, .float32);
            const wsg_rot = try arena.allocTensor(&.{@as(i32, K)}, .float32);
            const ind_v1 = try arena.allocTensor(&.{@as(i32, M * NK)}, .uint32);
            const sc_v1 = try arena.allocTensor(&.{@as(i32, M * NK)}, .bfloat16);
            const sg_v1 = try arena.allocTensor(&.{@as(i32, M)}, .bfloat16);
            const ind_v2 = try arena.allocTensor(&.{@as(i32, M * NK)}, .uint32);
            const sc_v2 = try arena.allocTensor(&.{@as(i32, M * NK)}, .bfloat16);
            const sg_v2 = try arena.allocTensor(&.{@as(i32, M)}, .bfloat16);

            fillRandomI8(xq.hostSlice(i8).?, 0x3500_0001);
            fillRandomPosF32(xs.hostSlice(f32).?, 0x3500_0002, 0.004, 0.02);
            fillRandomI8(wr_q.hostSlice(i8).?, 0x3500_0003);
            fillRandomPosF32(wr_s.hostSlice(f32).?, 0x3500_0004, 0.004, 0.02);
            // Force exact expert tie between expert 5 and expert 211
            const wrq_s = wr_q.hostSlice(i8).?;
            @memcpy(wrq_s[211 * K .. 212 * K], wrq_s[5 * K .. 6 * K]);
            const wrs_s = wr_s.hostSlice(f32).?;
            for (0..NB) |bi| wrs_s[bi * E + 211] = wrs_s[bi * E + 5];
            fillRandomF32(wsg_rot.hostSlice(f32).?, 0x3500_0005, 0.25);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            const rp = V1MoeRP{ .m_rows = M, .k_dim = K, .e_cnt = E, .topk = NK };
            enc.setPipeline(pso_m35);
            try enc.setTensorReadOnly(xq, 0);
            try enc.setTensorReadOnly(xs, 1);
            try enc.setTensorReadOnly(wr_q, 2);
            try enc.setTensorReadOnly(wr_s, 3);
            try enc.setTensorReadOnly(wsg_rot, 4);
            try enc.setTensor(ind_v1, 5);
            try enc.setTensor(sc_v1, 6);
            try enc.setTensor(sg_v1, 7);
            try enc.setValue(V1MoeRP, &rp, 8);
            try enc.dispatchThreadgroups(.{ (M + 31) / 32, 1, 1 }, .{ 256, 1, 1 });

            _ = try int8.moe_router.encodeMoeRouterPrefillI8(ctx.dev, &ctx.pipelines, &enc, .{
                .xq = xq,
                .xs = xs,
                .wr_q = wr_q,
                .wr_s = wr_s,
                .wsg_rot = wsg_rot,
                .inds = ind_v2,
                .scores = sc_v2,
                .sg_logit = sg_v2,
                .topk = NK,
            });
            enc.end();
            _ = try cb.commitAndWait();

            var ind_bad: usize = 0;
            for (ind_v1.hostSlice(u32).?, ind_v2.hostSlice(u32).?) |a, b| {
                if (a != b) ind_bad += 1;
            }
            const sc_bad = countBitMismatchesU16(sc_v1.hostSlice(u16).?, sc_v2.hostSlice(u16).?);
            const sg_bad = countBitMismatchesU16(sg_v1.hostSlice(u16).?, sg_v2.hostSlice(u16).?);
            std.debug.print("[v2-vs-v1 eq] nax_int8 moe_router_prefill_i8_bf16 (M={d}, K={d}, E={d}): inds_bad={d} sc_bad={d} sg_bad={d}\n", .{ M, K, E, ind_bad, sc_bad, sg_bad });
            try std.testing.expectEqual(@as(usize, 0), ind_bad);
            try std.testing.expectEqual(@as(usize, 0), sc_bad);
            try std.testing.expectEqual(@as(usize, 0), sg_bad);
        }

        // 12c) MODE 28 Single-TG PairTiles (>256 tiles crossing 256-tile loop boundary + partial tails!)
        {
            const TC: u32 = 317;
            const tiles = try arena.allocTensor(&.{ @as(i32, TC), 4 }, .uint32);
            const tcount = try arena.allocTensor(&.{1}, .uint32);
            const pt_v1 = try arena.allocTensor(&.{ @as(i32, TC), 4 }, .uint32);
            const pc_v1 = try arena.allocTensor(&.{1}, .uint32);
            const pt_v2 = try arena.allocTensor(&.{ @as(i32, TC), 4 }, .uint32);
            const pc_v2 = try arena.allocTensor(&.{1}, .uint32);

            const ts = tiles.hostSlice(u32).?;
            var idx: u32 = 0;
            var row_cursor: u32 = 0;
            var ex: u32 = 0;
            while (idx < TC) : (ex += 1) {
                const run_len: u32 = @min(TC - idx, (ex % 7) + 1);
                var r: u32 = 0;
                while (r < run_len) : (r += 1) {
                    const is_tail = (r + 1 == run_len) and ((ex % 2) == 1);
                    const tr: u32 = if (is_tail) 37 else 64;
                    ts[idx * 4 + 0] = row_cursor;
                    ts[idx * 4 + 1] = ex;
                    ts[idx * 4 + 2] = tr;
                    ts[idx * 4 + 3] = 0;
                    row_cursor += tr;
                    idx += 1;
                }
            }
            tcount.hostSlice(u32).?[0] = TC;
            @memset(pt_v1.hostSlice(u32).?, 0);
            @memset(pt_v2.hostSlice(u32).?, 0);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            enc.setPipeline(pso_m28);
            try enc.setTensorReadOnly(tiles, 0);
            try enc.setTensorReadOnly(tcount, 1);
            try enc.setTensor(pt_v1, 2);
            try enc.setTensor(pc_v1, 3);
            try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 256, 1, 1 });

            _ = try int8.moe_router.encodeMoePairTiles(ctx.dev, &ctx.pipelines, &enc, .{
                .tiles = tiles,
                .tcount = tcount,
                .ptiles = pt_v2,
                .ptcount = pc_v2,
            });
            enc.end();
            _ = try cb.commitAndWait();

            const c1 = pc_v1.hostSlice(u32).?[0];
            const c2 = pc_v2.hostSlice(u32).?[0];
            try std.testing.expectEqual(c1, c2);
            try std.testing.expect(c1 > 0 and c1 < TC);
            var pt_bad: usize = 0;
            for (pt_v1.hostSlice(u32).?[0 .. c1 * 4], pt_v2.hostSlice(u32).?[0 .. c2 * 4]) |a, b| {
                if (a != b) pt_bad += 1;
            }
            std.debug.print("[v2-vs-v1 eq] nax_int8 moe_pair_tiles (tc={d} -> ptc={d}): pt_bad={d}\n", .{ TC, c1, pt_bad });
            try std.testing.expectEqual(@as(usize, 0), pt_bad);
        }
    }

    // 13. Deterministic Unbounded `DET_I32=2` Finalize (plain & shared-gate) + `QSA_KERNEL=43` Pooled Decode Scorer
    {
        try arena.reset();
        const V1DetP = extern struct { m_rows: u32, k_out: u32 };
        const pso_det_plain = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_det_i32_finalize_plain", .msl_source = V1_DET_I32_QSA_K43_SRC, .math_mode = .mlx_safe });
        const pso_det_shared = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_det_i32_finalize_shared", .msl_source = V1_DET_I32_QSA_K43_SRC, .math_mode = .mlx_safe });
        const pso_k43 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_qsa_k43_score_decode_pooled", .msl_source = V1_DET_I32_QSA_K43_SRC, .math_mode = .mlx_safe });

        // 13a) DET_I32=2 Finalize (M=37 crossing 32-bit Y_ROW_OVF boundary, K=2048, both y_ovf=0 and y_ovf=1)
        {
            const M: u32 = 37;
            const K: u32 = 2048;
            const RW: u32 = (M + 31) / 32; // 2 words
            const y_acc = try arena.allocTensor(&.{ @as(i32, M), @as(i32, K) }, .int32);
            const y_hi = try arena.allocTensor(&.{ @as(i32, M), @as(i32, K) }, .int32);
            const y_ovf = try arena.allocTensor(&.{1}, .uint32);
            const y_row_ovf = try arena.allocTensor(&.{@as(i32, RW)}, .uint32);
            const shared_t = try arena.allocTensor(&.{ @as(i32, M), @as(i32, K) }, .bfloat16);
            const gate_t = try arena.allocTensor(&.{@as(i32, M)}, .bfloat16);
            const y_v1 = try arena.allocTensor(&.{ @as(i32, M), @as(i32, K) }, .bfloat16);
            const y_v2 = try arena.allocTensor(&.{ @as(i32, M), @as(i32, K) }, .bfloat16);

            var rng = std.Random.DefaultPrng.init(0xD372_0001);
            const r = rng.random();
            for (y_acc.hostSlice(i32).?) |*v| v.* = r.intRangeAtMost(i32, -80_000_000, 80_000_000);
            @memset(y_hi.hostSlice(i32).?, 0);
            // Put sparse outliers on row 5 (word 0) and row 35 (word 1)
            for (0..K) |k| {
                if ((k % 17) == 0) {
                    y_hi.hostSlice(i32).?[5 * K + k] = @as(i32, @intCast((k % 7))) - 3;
                    y_hi.hostSlice(i32).?[35 * K + k] = @as(i32, @intCast((k % 5))) - 2;
                }
            }
            fillRandomBf16(shared_t.hostSlice(u16).?, 0xD372_0002, 1.5);
            fillRandomBf16(gate_t.hostSlice(u16).?, 0xD372_0003, 2.0);

            inline for (.{ @as(u32, 0), @as(u32, 1) }) |ovf_flag| {
                y_ovf.hostSlice(u32).?[0] = ovf_flag;
                y_row_ovf.hostSlice(u32).?[0] = if (ovf_flag != 0) (@as(u32, 1) << 5) else 0;
                y_row_ovf.hostSlice(u32).?[1] = if (ovf_flag != 0) (@as(u32, 1) << 3) else 0; // row 35

                // Plain
                {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    const dp = V1DetP{ .m_rows = M, .k_out = K };
                    enc.setPipeline(pso_det_plain);
                    try enc.setTensorReadOnly(y_acc, 0);
                    try enc.setTensorReadOnly(y_hi, 1);
                    try enc.setTensorReadOnly(y_ovf, 2);
                    try enc.setTensorReadOnly(y_row_ovf, 3);
                    try enc.setTensor(y_v1, 4);
                    try enc.setValue(V1DetP, &dp, 5);
                    try enc.dispatchThreadgroups(.{ ((K / 8) + 31) / 32, M, 1 }, .{ 32, 1, 1 });

                    _ = try int8.moe_det_i32.encodeDetI32FinalizePlain(ctx.dev, &ctx.pipelines, &enc, .{
                        .y_acc = y_acc,
                        .y_hi = y_hi,
                        .y_ovf = y_ovf,
                        .y_row_ovf = y_row_ovf,
                        .y_out = y_v2,
                    });
                    enc.end();
                    _ = try cb.commitAndWait();

                    const bad = countBitMismatchesU16(y_v1.hostSlice(u16).?, y_v2.hostSlice(u16).?);
                    std.debug.print("[v2-vs-v1 eq] nax_int8 moe_det_i32_finalize_plain (M={d}, K={d}, ovf={d}): bit_mismatches={d}\n", .{ M, K, ovf_flag, bad });
                    try std.testing.expectEqual(@as(usize, 0), bad);
                }

                // Shared-gate
                {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    const dp = V1DetP{ .m_rows = M, .k_out = K };
                    enc.setPipeline(pso_det_shared);
                    try enc.setTensorReadOnly(y_acc, 0);
                    try enc.setTensorReadOnly(y_hi, 1);
                    try enc.setTensorReadOnly(y_ovf, 2);
                    try enc.setTensorReadOnly(y_row_ovf, 3);
                    try enc.setTensorReadOnly(shared_t, 4);
                    try enc.setTensorReadOnly(gate_t, 5);
                    try enc.setTensor(y_v1, 6);
                    try enc.setValue(V1DetP, &dp, 7);
                    try enc.dispatchThreadgroups(.{ ((K / 8) + 31) / 32, M, 1 }, .{ 32, 1, 1 });

                    _ = try int8.moe_det_i32.encodeDetI32FinalizeShared(ctx.dev, &ctx.pipelines, &enc, .{
                        .y_acc = y_acc,
                        .y_hi = y_hi,
                        .y_ovf = y_ovf,
                        .y_row_ovf = y_row_ovf,
                        .shared = shared_t,
                        .gate = gate_t,
                        .y_out = y_v2,
                    });
                    enc.end();
                    _ = try cb.commitAndWait();

                    const bad = countBitMismatchesU16(y_v1.hostSlice(u16).?, y_v2.hostSlice(u16).?);
                    std.debug.print("[v2-vs-v1 eq] nax_int8 moe_det_i32_finalize_shared (M={d}, K={d}, ovf={d}): bit_mismatches={d}\n", .{ M, K, ovf_flag, bad });
                    try std.testing.expectEqual(@as(usize, 0), bad);
                }
            }
        }

        // 13b) QSA_KERNEL=43 Single-Launch Pooled GroupKvPool Decode Scorer (B=4, hist + extra + RoPE-64 + vflags=0/1!)
        {
            const V1K43P = extern struct { max_rows: u32 };
            const B: u32 = 4;
            const W_MAX: u32 = 4;
            const M_TOT: u32 = B * W_MAX; // 16
            const POOL_CAP: u32 = 6;
            const NB_CAP: u32 = 36;
            const TAIL_CAP: u32 = 8;
            const RATIO: u32 = 4;
            const N_HIST: u32 = 21;
            const N_EXTRA: u32 = 2;
            const NB_MAX: u32 = N_HIST + N_EXTRA; // 23
            const N_HIST_TGS: u32 = (N_HIST + 15) / 16; // 2
            const N_HTAIL: u32 = 2;

            const q_bat = try arena.allocTensor(&.{ @as(i32, M_TOT), 4, 128 }, .bfloat16);
            const kraw_bat = try arena.allocTensor(&.{ @as(i32, M_TOT), 128 }, .bfloat16);
            const pooled_k_pool = try arena.allocTensor(&.{ @as(i32, POOL_CAP), @as(i32, NB_CAP), 128 }, .bfloat16);
            const raw_tail_pool = try arena.allocTensor(&.{ @as(i32, POOL_CAP), @as(i32, TAIL_CAP), 128 }, .bfloat16);
            const knorm_b = try arena.allocTensor(&.{128}, .bfloat16);
            const gids_b = try arena.allocTensor(&.{@as(i32, B * N_EXTRA * W_MAX * RATIO)}, .int32);
            const vflags_b = try arena.allocTensor(&.{@as(i32, B * N_EXTRA * W_MAX)}, .uint8);
            const slot_rows = try arena.allocTensor(&.{@as(i32, B)}, .int32);
            const meta_b = try arena.allocTensor(&.{@as(i32, 16 + B * 8)}, .int32);
            const dep_in = try arena.allocTensor(&.{1}, .int32);
            const out_v1 = try arena.allocTensor(&.{ @as(i32, B), @as(i32, W_MAX), @as(i32, NB_MAX) }, .float32);
            const out_v2 = try arena.allocTensor(&.{ @as(i32, B), @as(i32, W_MAX), @as(i32, NB_MAX) }, .float32);

            fillRandomBf16(q_bat.hostSlice(u16).?, 0x4300_0001, 0.6);
            fillRandomBf16(kraw_bat.hostSlice(u16).?, 0x4300_0002, 0.6);
            fillRandomBf16(pooled_k_pool.hostSlice(u16).?, 0x4300_0003, 0.5);
            fillRandomBf16(raw_tail_pool.hostSlice(u16).?, 0x4300_0004, 0.5);
            fillRandomBf16(knorm_b.hostSlice(u16).?, 0x4300_0005, 1.0);
            dep_in.hostSlice(i32).?[0] = 0;

            const sr = slot_rows.hostSlice(i32).?;
            sr[0] = 4;
            sr[1] = 1;
            sr[2] = 5;
            sr[3] = 0;

            const gs = gids_b.hostSlice(i32).?;
            const vs = vflags_b.hostSlice(u8).?;
            for (0..B) |bi| {
                const vf_off = bi * N_EXTRA * W_MAX;
                const g_off = bi * N_EXTRA * W_MAX * RATIO;
                for (0..N_EXTRA * W_MAX) |vi| {
                    // Mix visible (1) and masked (0 -> -INFINITY) extra blocks
                    vs[vf_off + vi] = if ((vi + bi) % 3 == 0) 0 else 1;
                    for (0..RATIO) |j| {
                        // Mix raw_tail_pool (rid < N_HTAIL) and kraw_bat (rid >= N_HTAIL)
                        gs[g_off + vi * RATIO + j] = @intCast((j + vi) % (N_HTAIL + W_MAX));
                    }
                }
            }

            inline for (.{ @as(i32, 0), @as(i32, 1) }) |q_is_3d| {
                const mb = meta_b.hostSlice(i32).?;
                @memset(mb, 0);
                mb[0] = @intCast(M_TOT);
                mb[1] = @intCast(B);
                mb[2] = @intCast(W_MAX);
                mb[3] = @intCast(NB_MAX);
                mb[4] = @intCast(RATIO);
                mb[5] = 64; // rope_dims=64
                mb[6] = @intCast(N_HIST_TGS);
                mb[7] = @bitCast(@as(f32, 1_000_000.0));
                mb[8] = @bitCast(@as(f32, 1e-6));
                mb[9] = @intCast(POOL_CAP);
                mb[10] = @intCast(NB_CAP);
                mb[11] = @intCast(TAIL_CAP);
                mb[12] = q_is_3d;
                for (0..B) |bi| {
                    const base = 16 + bi * 8;
                    mb[base + 0] = @intCast(bi * W_MAX);
                    mb[base + 1] = @intCast(W_MAX);
                    mb[base + 2] = @intCast(N_HIST);
                    mb[base + 3] = @intCast(N_EXTRA);
                    mb[base + 4] = @intCast(N_HTAIL);
                    mb[base + 5] = @intCast(N_HIST * RATIO);
                    mb[base + 6] = @intCast(bi * N_EXTRA * W_MAX * RATIO);
                    mb[base + 7] = @intCast(bi * N_EXTRA * W_MAX);
                }
                @memset(out_v1.hostSlice(f32).?, -999.0);
                @memset(out_v2.hostSlice(f32).?, -999.0);

                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                const kp = V1K43P{ .max_rows = W_MAX };
                enc.setPipeline(pso_k43);
                try enc.setTensorReadOnly(q_bat, 0);
                try enc.setTensorReadOnly(kraw_bat, 1);
                try enc.setTensorReadOnly(pooled_k_pool, 2);
                try enc.setTensorReadOnly(raw_tail_pool, 3);
                try enc.setTensorReadOnly(knorm_b, 4);
                try enc.setTensorReadOnly(gids_b, 5);
                try enc.setTensorReadOnly(vflags_b, 6);
                try enc.setTensorReadOnly(slot_rows, 7);
                try enc.setTensorReadOnly(meta_b, 8);
                try enc.setTensorReadOnly(dep_in, 9);
                try enc.setTensor(out_v1, 10);
                try enc.setValue(V1K43P, &kp, 11);
                try enc.dispatchThreadgroups(.{ N_HIST_TGS + N_EXTRA, 1, B }, .{ 256, 1, 1 });

                _ = try attn.qsa_pooled.encodeQsaScoreDecodePooled(ctx.dev, &ctx.pipelines, &enc, .{
                    .q_bat = q_bat,
                    .kraw_bat = kraw_bat,
                    .pooled_k_pool = pooled_k_pool,
                    .raw_tail_pool = raw_tail_pool,
                    .knorm_b = knorm_b,
                    .gids_b = gids_b,
                    .vflags_b = vflags_b,
                    .slot_rows = slot_rows,
                    .meta_b = meta_b,
                    .dep_in = dep_in,
                    .out_bat = out_v2,
                }, .{
                    .n_lanes = B,
                    .n_hist_tgs_max = N_HIST_TGS,
                    .n_extra_max = N_EXTRA,
                    .max_rows = W_MAX,
                });
                enc.end();
                _ = try cb.commitAndWait();

                const bad = countBitMismatchesF32(out_v1.hostSlice(f32).?, out_v2.hostSlice(f32).?);
                std.debug.print("[v2-vs-v1 eq] attn qsa_k43_score_decode_pooled (B={d}, q_is_3d={d}): bit_mismatches={d}\n", .{ B, q_is_3d, bad });
                try std.testing.expectEqual(@as(usize, 0), bad);
            }
        }
    }

    // 14. Composable `NaxInt8MoeCore` + `NaxInt8MoeDetI32ScatterStore` (`DET_I32=2`, zero float atomics)
    //     + `MoeDetI32FinalizeCore`: 0-ULP permutation invariance across expert order (normal + |v|>=32 outliers!)
    {
        try arena.reset();
        const E: u32 = 4;
        const M: u32 = 37; // crosses 32-row Y_ROW_OVF word boundary
        const N: u32 = 128;
        const K: u32 = 256;
        const NB: u32 = K / 256;
        const TOPK: u32 = 4;
        const TA: u32 = M * TOPK;
        const RW: u32 = (M + 31) / 32;

        const x_q = try arena.allocTensor(&.{ @as(i32, M), @as(i32, K) }, .int8);
        const x_s = try arena.allocTensor(&.{ @as(i32, NB), @as(i32, M) }, .float32);
        const w_q_fwd = try arena.allocTensor(&.{ @as(i32, E * N), @as(i32, K) }, .int8);
        const w_s_fwd = try arena.allocTensor(&.{ @as(i32, NB), @as(i32, E * N) }, .float32);
        const w_q_rev = try arena.allocTensor(&.{ @as(i32, E * N), @as(i32, K) }, .int8);
        const w_s_rev = try arena.allocTensor(&.{ @as(i32, NB), @as(i32, E * N) }, .float32);

        const off_t = try arena.allocTensor(&.{@as(i32, E + 1)}, .uint32);
        const tok_fwd = try arena.allocTensor(&.{@as(i32, TA)}, .uint32);
        const tok_rev = try arena.allocTensor(&.{@as(i32, TA)}, .uint32);
        const rw_fwd = try arena.allocTensor(&.{@as(i32, TA)}, .float32);
        const rw_rev = try arena.allocTensor(&.{@as(i32, TA)}, .float32);

        const y_acc_a = try arena.allocTensor(&.{ @as(i32, M), @as(i32, N) }, .int32);
        const y_hi_a = try arena.allocTensor(&.{ @as(i32, M), @as(i32, N) }, .int32);
        const y_ovf_a = try arena.allocTensor(&.{1}, .uint32);
        const y_row_ovf_a = try arena.allocTensor(&.{@as(i32, RW)}, .uint32);
        const y_bf16_a = try arena.allocTensor(&.{ @as(i32, M), @as(i32, N) }, .bfloat16);

        const y_acc_b = try arena.allocTensor(&.{ @as(i32, M), @as(i32, N) }, .int32);
        const y_hi_b = try arena.allocTensor(&.{ @as(i32, M), @as(i32, N) }, .int32);
        const y_ovf_b = try arena.allocTensor(&.{1}, .uint32);
        const y_row_ovf_b = try arena.allocTensor(&.{@as(i32, RW)}, .uint32);
        const y_bf16_b = try arena.allocTensor(&.{ @as(i32, M), @as(i32, N) }, .bfloat16);

        fillRandomI8(x_q.hostSlice(i8).?, 0xD140_0001);
        fillRandomPosF32(x_s.hostSlice(f32).?, 0xD140_0002, 0.01, 0.04);
        // Amplify row 5 (word 0) and row 35 (word 1) so |val| >= 32.0f triggers the unbounded Y_HI path!
        x_s.hostSlice(f32).?[5] = 0.85;
        x_s.hostSlice(f32).?[35] = 0.95;

        fillRandomI8(w_q_fwd.hostSlice(i8).?, 0xD140_0003);
        fillRandomPosF32(w_s_fwd.hostSlice(f32).?, 0xD140_0004, 0.01, 0.04);
        // Reverse expert slices into w_q_rev / w_s_rev (expert e -> E-1-e)
        for (0..E) |e| {
            const re = E - 1 - e;
            const src_q = w_q_fwd.hostSlice(i8).?[e * N * K .. (e + 1) * N * K];
            const dst_q = w_q_rev.hostSlice(i8).?[re * N * K .. (re + 1) * N * K];
            @memcpy(dst_q, src_q);
            const src_s = w_s_fwd.hostSlice(f32).?[e * N .. (e + 1) * N];
            const dst_s = w_s_rev.hostSlice(f32).?[re * N .. (re + 1) * N];
            @memcpy(dst_s, src_s);
        }

        const offs = off_t.hostSlice(u32).?;
        for (0..E + 1) |e| offs[e] = @intCast(e * M);
        var rng = std.Random.DefaultPrng.init(0xD140_0005);
        const rr = rng.random();
        for (0..E) |e| {
            const re = E - 1 - e;
            for (0..M) |m| {
                const tok_idx: u32 = @intCast(m);
                const w_val: f32 = 0.1 + rr.float(f32) * 0.4;
                tok_fwd.hostSlice(u32).?[e * M + m] = tok_idx;
                rw_fwd.hostSlice(f32).?[e * M + m] = w_val;
                // Reversed expert order AND reversed token order within each expert
                const rm = M - 1 - m;
                tok_rev.hostSlice(u32).?[re * M + rm] = tok_idx;
                rw_rev.hostSlice(f32).?[re * M + rm] = w_val;
            }
        }

        @memset(y_acc_a.hostSlice(i32).?, 0);
        @memset(y_hi_a.hostSlice(i32).?, 0);
        @memset(y_ovf_a.hostSlice(u32).?, 0);
        @memset(y_row_ovf_a.hostSlice(u32).?, 0);
        @memset(y_acc_b.hostSlice(i32).?, 0);
        @memset(y_hi_b.hostSlice(i32).?, 0);
        @memset(y_ovf_b.hostSlice(u32).?, 0);
        @memset(y_row_ovf_b.hostSlice(u32).?, 0);

        const max_m_tiles: u32 = (M + 31) / 32;
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try int8.dispatch.encodeMoe(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            .{ .expert_offsets = off_t, .token_indices = tok_fwd },
            .{ .x_q = x_q, .x_scales = x_s },
            .{ .i8_b256f = .{ .w_q = w_q_fwd, .w_s = w_s_fwd } },
            .{ .det_i32_scatter = .{
                .scatter_indices = tok_fwd,
                .route_weights = rw_fwd,
                .y_hi = y_hi_a,
                .y_ovf = y_ovf_a,
                .y_row_ovf = y_row_ovf_a,
            } },
            y_acc_a,
            max_m_tiles,
        );
        _ = try int8.dispatch.encodeMoe(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            .{ .expert_offsets = off_t, .token_indices = tok_rev },
            .{ .x_q = x_q, .x_scales = x_s },
            .{ .i8_b256f = .{ .w_q = w_q_rev, .w_s = w_s_rev } },
            .{ .det_i32_scatter = .{
                .scatter_indices = tok_rev,
                .route_weights = rw_rev,
                .y_hi = y_hi_b,
                .y_ovf = y_ovf_b,
                .y_row_ovf = y_row_ovf_b,
            } },
            y_acc_b,
            max_m_tiles,
        );
        enc.memoryBarrierBuffers();
        _ = try int8.moe_det_i32.encodeDetI32FinalizePlain(ctx.dev, &ctx.pipelines, &enc, .{
            .y_acc = y_acc_a,
            .y_hi = y_hi_a,
            .y_ovf = y_ovf_a,
            .y_row_ovf = y_row_ovf_a,
            .y_out = y_bf16_a,
        });
        _ = try int8.moe_det_i32.encodeDetI32FinalizePlain(ctx.dev, &ctx.pipelines, &enc, .{
            .y_acc = y_acc_b,
            .y_hi = y_hi_b,
            .y_ovf = y_ovf_b,
            .y_row_ovf = y_row_ovf_b,
            .y_out = y_bf16_b,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const acc_bad = countBitMismatchesI32(y_acc_a.hostSlice(i32).?, y_acc_b.hostSlice(i32).?);
        const hi_bad = countBitMismatchesI32(y_hi_a.hostSlice(i32).?, y_hi_b.hostSlice(i32).?);
        const bf_bad = countBitMismatchesU16(y_bf16_a.hostSlice(u16).?, y_bf16_b.hostSlice(u16).?);
        const ovf_a = y_ovf_a.hostSlice(u32).?[0];
        const ovf_b = y_ovf_b.hostSlice(u32).?[0];
        const row0_ok = (y_row_ovf_a.hostSlice(u32).?[0] == y_row_ovf_b.hostSlice(u32).?[0]) and ((y_row_ovf_a.hostSlice(u32).?[0] & (@as(u32, 1) << 5)) != 0);
        const row1_ok = (y_row_ovf_a.hostSlice(u32).?[1] == y_row_ovf_b.hostSlice(u32).?[1]) and ((y_row_ovf_a.hostSlice(u32).?[1] & (@as(u32, 1) << 3)) != 0);
        std.debug.print("[v2 det_i32 perm-inv] nax_int8 moe_i8_b256f_scatter_det_i32 (M={d}, E={d}, ovf={d}/{d}, row_ovf_ok={}/{}, acc_bad={d}, hi_bad={d}, bf16_bad={d})\n", .{
            M, E, ovf_a, ovf_b, row0_ok, row1_ok, acc_bad, hi_bad, bf_bad,
        });
        try std.testing.expectEqual(@as(u32, 1), ovf_a);
        try std.testing.expectEqual(@as(u32, 1), ovf_b);
        try std.testing.expect(row0_ok);
        try std.testing.expect(row1_ok);
        try std.testing.expectEqual(@as(usize, 0), acc_bad);
        try std.testing.expectEqual(@as(usize, 0), hi_bad);
        try std.testing.expectEqual(@as(usize, 0), bf_bad);

        // Exact host oracle check against direct int32 dot + exact IEEE-754 rint-even DET_I32=2 Q31.22 quantize!
        const rintEvenI32 = struct {
            fn f(x: f32) i32 {
                const fl = @floor(x);
                const frac = x - fl;
                if (frac > 0.5) return @intFromFloat(fl + 1.0);
                if (frac < 0.5) return @intFromFloat(fl);
                const i: i64 = @intFromFloat(fl);
                return @intCast(if ((i & 1) != 0) i + 1 else i);
            }
        }.f;
        var oracle_acc_bad: usize = 0;
        var oracle_hi_bad: usize = 0;
        const xq_h = x_q.hostSlice(i8).?;
        const xs_h = x_s.hostSlice(f32).?;
        const wq_h = w_q_fwd.hostSlice(i8).?;
        const ws_h = w_s_fwd.hostSlice(f32).?;
        const rwf_h = rw_fwd.hostSlice(f32).?;
        const ya_h = y_acc_a.hostSlice(i32).?;
        const yh_h = y_hi_a.hostSlice(i32).?;
        for (0..M) |m| {
            for (0..N) |n| {
                var exp_lo: i32 = 0;
                var exp_hi: i32 = 0;
                for (0..E) |e| {
                    var dot_i32: i32 = 0;
                    for (0..K) |k| {
                        dot_i32 += @as(i32, xq_h[m * K + k]) * @as(i32, wq_h[(e * N + n) * K + k]);
                    }
                    const dot_f: f32 = @as(f32, @floatFromInt(dot_i32)) * (xs_h[m] * ws_h[e * N + n]);
                    const val: f32 = dot_f * rwf_h[e * M + m];
                    if (@abs(val) < 32.0) {
                        exp_lo +%= rintEvenI32(val * 4194304.0);
                    } else {
                        const fc = std.math.clamp(val, -2147483648.0, 2147483648.0);
                        const hi: i32 = @intFromFloat(@trunc(fc * 0.03125));
                        const lo: i32 = rintEvenI32((fc - @as(f32, @floatFromInt(hi)) * 32.0) * 4194304.0);
                        exp_lo +%= lo;
                        exp_hi +%= hi;
                    }
                }
                if (ya_h[m * N + n] != exp_lo) oracle_acc_bad += 1;
                if (yh_h[m * N + n] != exp_hi) oracle_hi_bad += 1;
            }
        }
        std.debug.print("[v2 det_i32 oracle] nax_int8 moe_i8_b256f_scatter_det_i32 vs exact Q31.22 oracle: acc_bad={d}, hi_bad={d}\n", .{ oracle_acc_bad, oracle_hi_bad });
        try std.testing.expectEqual(@as(usize, 0), oracle_acc_bad);
        try std.testing.expectEqual(@as(usize, 0), oracle_hi_bad);
    }
}

// ============================================================================
// TEST 1b: Identical-Rows Row-Position Invariance (M=1..32) across HcMix & NAX Cores
// ============================================================================
// Replicates one realistic layer-scale input row identically across all M rows
// (sweeping M = 1..32, crossing 8-row and 16-row NAX tile boundaries) and asserts
// 0 bit mismatches between every output row r in 1..M-1 and row 0.

fn replicateRowU16(dst: []u16, row0: []const u16, m: usize) void {
    const stride = row0.len;
    for (0..m) |r| @memcpy(dst[r * stride .. (r + 1) * stride], row0);
}

fn replicateRowI8(dst: []i8, row0: []const i8, m: usize) void {
    const stride = row0.len;
    for (0..m) |r| @memcpy(dst[r * stride .. (r + 1) * stride], row0);
}

fn replicateRowF32(dst: []f32, row0: []const f32, m: usize) void {
    const stride = row0.len;
    for (0..m) |r| @memcpy(dst[r * stride .. (r + 1) * stride], row0);
}

fn countRowDriftU16(buf: []const u16, m: usize, cols: usize) usize {
    var bad: usize = 0;
    const r0 = buf[0..cols];
    for (1..m) |r| {
        const rr = buf[r * cols .. (r + 1) * cols];
        for (r0, rr) |a, b| {
            if (a != b) bad += 1;
        }
    }
    return bad;
}

fn countRowDriftU32(buf: []const u32, m: usize, cols: usize) usize {
    var bad: usize = 0;
    const r0 = buf[0..cols];
    for (1..m) |r| {
        const rr = buf[r * cols .. (r + 1) * cols];
        for (r0, rr) |a, b| {
            if (a != b) bad += 1;
        }
    }
    return bad;
}

fn countRowDriftI32(buf: []const i32, m: usize, cols: usize) usize {
    var bad: usize = 0;
    const r0 = buf[0..cols];
    for (1..m) |r| {
        const rr = buf[r * cols .. (r + 1) * cols];
        for (r0, rr) |a, b| {
            if (a != b) bad += 1;
        }
    }
    return bad;
}

test "v2 row-position invariance: identical rows in -> identical rows out (M=1..32) across HcMix and NAX cores" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!requireNaxDevice(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    // 1. qwen4 HcMixCore (HC=4, D=2048): EVERY M in 1..32 with heavy-tailed layer-2 scale inputs!
    {
        const HC: u32 = 4;
        const D: u32 = 2048;
        const EPS: f32 = 1e-6;
        var h0: [HC * D]u16 = undefined;
        var br0: [D]u16 = undefined;
        var inj0: [HC]u16 = undefined;
        var mix0: [HC]f32 = undefined;
        fillRandomBf16(&h0, 0x2026_0101, 2.5);
        // Inject realistic layer-2 outlier channels (small + large magnitudes -> stresses BF16 rounding boundary)
        h0[17] = qs.f32ToBf16(18.75);
        h0[D + 17] = qs.f32ToBf16(-11.25);
        h0[2 * D + 17] = qs.f32ToBf16(0.00390625);
        fillRandomBf16(&br0, 0x2026_0102, 1.8);
        fillRandomBf16(&inj0, 0x2026_0103, 0.75);
        fillRandomF32(&mix0, 0x2026_0104, 0.6);

        var total_h_bad: usize = 0;
        var total_m_bad: usize = 0;
        for (1..33) |m_usize| {
            const M: u32 = @intCast(m_usize);
            try arena.reset();
            const h_in = try arena.allocTensor(&.{ @intCast(M), HC, D }, .bfloat16);
            const branch_out = try arena.allocTensor(&.{ @intCast(M), D }, .bfloat16);
            const inj_w = try arena.allocTensor(&.{ @intCast(M), HC }, .bfloat16);
            const mix_w = try arena.allocTensor(&.{ @intCast(M), HC }, .float32);
            const norm_w = try arena.allocTensor(&.{ HC, D }, .bfloat16);
            const h_next = try arena.allocTensor(&.{ @intCast(M), HC, D }, .bfloat16);
            const mixed = try arena.allocTensor(&.{ @intCast(M), D }, .bfloat16);

            replicateRowU16(h_in.hostSlice(u16).?, &h0, M);
            replicateRowU16(branch_out.hostSlice(u16).?, &br0, M);
            replicateRowU16(inj_w.hostSlice(u16).?, &inj0, M);
            replicateRowF32(mix_w.hostSlice(f32).?, &mix0, M);
            fillRandomBf16(norm_w.hostSlice(u16).?, 0x2026_0105, 1.2);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try qwen4.shared.encodeHcMix(ctx.dev, &ctx.pipelines, &enc, .{
                .h_in = h_in,
                .branch_out = branch_out,
                .inj_w = inj_w,
                .mix_w = mix_w,
                .norm_w = norm_w,
                .h_next = h_next,
                .mixed_out = mixed,
                .eps = EPS,
            });
            enc.end();
            _ = try cb.commitAndWait();

            total_h_bad += countRowDriftU16(h_next.hostSlice(u16).?, M, HC * D);
            total_m_bad += countRowDriftU16(mixed.hostSlice(u16).?, M, D);
        }
        std.debug.print("[v2 row-pos M=1..32] qwen4 HcMixCore (HC=4, D=2048): h_next_drift={d} mixed_drift={d}\n", .{ total_h_bad, total_m_bad });
        try std.testing.expectEqual(@as(usize, 0), total_h_bad);
        try std.testing.expectEqual(@as(usize, 0), total_m_bad);
    }

    // 2. nax_bf16 dense NT & narrow BM16 across M = 1..32 (crossing 8/16/24/32 tile boundaries)
    {
        const N: u32 = 256;
        const K: u32 = 256;
        var x0: [K]u16 = undefined;
        fillRandomBf16(&x0, 0x2026_0201, 1.4);
        x0[5] = qs.f32ToBf16(12.5);
        x0[131] = qs.f32ToBf16(-9.75);

        var dense_bad: usize = 0;
        var narrow_bad: usize = 0;
        for (1..33) |m_usize| {
            const M: u32 = @intCast(m_usize);
            try arena.reset();
            const x = try arena.allocTensor(&.{ @intCast(M), K }, .bfloat16);
            const w = try arena.allocTensor(&.{ N, K }, .bfloat16);
            const yd = try arena.allocTensor(&.{ @intCast(M), N }, .bfloat16);
            const yn = try arena.allocTensor(&.{ @intCast(M), N }, .bfloat16);
            replicateRowU16(x.hostSlice(u16).?, &x0, M);
            fillRandomBf16(w.hostSlice(u16).?, 0x2026_0202, 0.5);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try bf16.dispatch.encodeForCore(.dense_bm64, ctx.dev, &ctx.pipelines, &enc, x, .{ .dense_bf16_nt = .{ .weight = w } }, .none, yd);
            _ = try bf16.dispatch.encodeForCore(.narrow_bm16, ctx.dev, &ctx.pipelines, &enc, x, .{ .dense_bf16_nt = .{ .weight = w } }, .none, yn);
            enc.end();
            _ = try cb.commitAndWait();

            dense_bad += countRowDriftU16(yd.hostSlice(u16).?, M, N);
            narrow_bad += countRowDriftU16(yn.hostSlice(u16).?, M, N);
        }
        std.debug.print("[v2 row-pos M=1..32] nax_bf16 dense_bm64={d} narrow_bm16={d}\n", .{ dense_bad, narrow_bad });
        try std.testing.expectEqual(@as(usize, 0), dense_bad);
        try std.testing.expectEqual(@as(usize, 0), narrow_bad);
    }

    // 3. nax_int8 dense I8 B256F, narrow m16_bn64, MoeRouterPrefillI8Core, Fwht256BlockCore (EPI=9),
    //    and NaxInt8MoeCore + DET_I32=2 across M = 1..32
    {
        const N: u32 = 256;
        const K: u32 = 256;
        const NB: u32 = 1;
        var xq0: [K]i8 = undefined;
        fillRandomI8(&xq0, 0x2026_0301);
        const xs0: f32 = 0.037;

        var i8_dense_bad: usize = 0;
        var i8_narrow_bad: usize = 0;
        var moe_det_bad: usize = 0;
        for (1..33) |m_usize| {
            const M: u32 = @intCast(m_usize);
            try arena.reset();
            const x_q = try arena.allocTensor(&.{ @intCast(M), K }, .int8);
            const x_s = try arena.allocTensor(&.{ NB, @intCast(M) }, .float32);
            const w_q = try arena.allocTensor(&.{ N, K }, .int8);
            const w_s = try arena.allocTensor(&.{ NB, N }, .float32);
            const yd = try arena.allocTensor(&.{ @intCast(M), N }, .bfloat16);
            const yn = try arena.allocTensor(&.{ @intCast(M), N }, .bfloat16);

            replicateRowI8(x_q.hostSlice(i8).?, &xq0, M);
            @memset(x_s.hostSlice(f32).?, xs0);
            fillRandomI8(w_q.hostSlice(i8).?, 0x2026_0302);
            fillRandomPosF32(w_s.hostSlice(f32).?, 0x2026_0303, 0.01, 0.04);

            // MoE DET_I32=2 with E=2 identical routing for all M rows
            const E: u32 = 2;
            const TA: u32 = M * E;
            const mw_q = try arena.allocTensor(&.{ @intCast(E * N), K }, .int8);
            const mw_s = try arena.allocTensor(&.{ NB, @intCast(E * N) }, .float32);
            const offs = try arena.allocTensor(&.{@intCast(E + 1)}, .uint32);
            const toks = try arena.allocTensor(&.{@intCast(TA)}, .uint32);
            const rws = try arena.allocTensor(&.{@intCast(TA)}, .float32);
            const y_acc = try arena.allocTensor(&.{ @intCast(M), N }, .int32);
            const y_hi = try arena.allocTensor(&.{ @intCast(M), N }, .int32);
            const y_ovf = try arena.allocTensor(&.{1}, .uint32);
            const y_row_ovf = try arena.allocTensor(&.{@intCast((M + 31) / 32)}, .uint32);

            fillRandomI8(mw_q.hostSlice(i8).?, 0x2026_0304);
            fillRandomPosF32(mw_s.hostSlice(f32).?, 0x2026_0305, 0.01, 0.04);
            offs.hostSlice(u32).?[0] = 0;
            offs.hostSlice(u32).?[1] = M;
            offs.hostSlice(u32).?[2] = 2 * M;
            for (0..M) |r| {
                toks.hostSlice(u32).?[r] = @intCast(r);
                toks.hostSlice(u32).?[M + r] = @intCast(r);
                rws.hostSlice(f32).?[r] = 0.625;
                rws.hostSlice(f32).?[M + r] = 0.375;
            }
            @memset(y_acc.hostSlice(i32).?, 0);
            @memset(y_hi.hostSlice(i32).?, 0);
            @memset(y_ovf.hostSlice(u32).?, 0);
            @memset(y_row_ovf.hostSlice(u32).?, 0);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try int8.dispatch.encodeDense(ctx.dev, &ctx.pipelines, &enc, .dense_bm64, .{ .x_q = x_q, .x_scales = x_s }, .{ .i8_b256f = .{ .w_q = w_q, .w_s = w_s } }, .none, yd);
            _ = try int8.dispatch.encodeDense(ctx.dev, &ctx.pipelines, &enc, .narrow_m16_bn64, .{ .x_q = x_q, .x_scales = x_s }, .{ .i8_b256f = .{ .w_q = w_q, .w_s = w_s } }, .none, yn);
            _ = try int8.dispatch.encodeMoe(
                ctx.dev,
                &ctx.pipelines,
                &enc,
                .{ .expert_offsets = offs, .token_indices = toks },
                .{ .x_q = x_q, .x_scales = x_s },
                .{ .i8_b256f = .{ .w_q = mw_q, .w_s = mw_s } },
                .{ .det_i32_scatter = .{
                    .scatter_indices = toks,
                    .route_weights = rws,
                    .y_hi = y_hi,
                    .y_ovf = y_ovf,
                    .y_row_ovf = y_row_ovf,
                } },
                y_acc,
                (M + 31) / 32,
            );
            enc.end();
            _ = try cb.commitAndWait();

            i8_dense_bad += countRowDriftU16(yd.hostSlice(u16).?, M, N);
            i8_narrow_bad += countRowDriftU16(yn.hostSlice(u16).?, M, N);
            moe_det_bad += countRowDriftI32(y_acc.hostSlice(i32).?, M, N);
        }
        std.debug.print("[v2 row-pos M=1..32] nax_int8 dense_bm64={d} narrow_m16_bn64={d} moe_det_i32={d}\n", .{
            i8_dense_bad, i8_narrow_bad, moe_det_bad,
        });
        try std.testing.expectEqual(@as(usize, 0), i8_dense_bad);
        try std.testing.expectEqual(@as(usize, 0), i8_narrow_bad);
        try std.testing.expectEqual(@as(usize, 0), moe_det_bad);
    }

    // 4. nax_int8 MoeRouterPrefillI8Core (MODE 35, M=1..32) + MoeRouterDecodeCore (MODE 27, M=1..16)
    {
        const K: u32 = 2048;
        const E: u32 = 256;
        const TOPK: u32 = 8;
        const NB: u32 = K / 256;
        var xq0: [K]i8 = undefined;
        var xb0: [K]u16 = undefined;
        fillRandomI8(&xq0, 0x2026_0401);
        fillRandomBf16(&xb0, 0x2026_0402, 0.7);
        var router_prefill_bad: usize = 0;
        var router_decode_bad: usize = 0;

        for (1..33) |m_usize| {
            const M: u32 = @intCast(m_usize);
            try arena.reset();
            const x_q = try arena.allocTensor(&.{ @intCast(M), K }, .int8);
            const x_s = try arena.allocTensor(&.{ NB, @intCast(M) }, .float32);
            const w_q = try arena.allocTensor(&.{ E, K }, .int8);
            const w_s = try arena.allocTensor(&.{ NB, E }, .float32);
            const w_sg_f32 = try arena.allocTensor(&.{K}, .float32);
            const inds = try arena.allocTensor(&.{@intCast(M * TOPK)}, .uint32);
            const scores = try arena.allocTensor(&.{@intCast(M * TOPK)}, .bfloat16);
            const sg_out = try arena.allocTensor(&.{@intCast(M)}, .bfloat16);

            replicateRowI8(x_q.hostSlice(i8).?, &xq0, M);
            @memset(x_s.hostSlice(f32).?, 0.025);
            fillRandomI8(w_q.hostSlice(i8).?, 0x2026_0403);
            fillRandomPosF32(w_s.hostSlice(f32).?, 0x2026_0404, 0.005, 0.02);
            fillRandomF32(w_sg_f32.hostSlice(f32).?, 0x2026_0405, 0.5);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try int8.moe_router.encodeMoeRouterPrefillI8(ctx.dev, &ctx.pipelines, &enc, .{
                .xq = x_q,
                .xs = x_s,
                .wr_q = w_q,
                .wr_s = w_s,
                .wsg_rot = w_sg_f32,
                .inds = inds,
                .scores = scores,
                .sg_logit = sg_out,
                .topk = TOPK,
            });
            enc.end();
            _ = try cb.commitAndWait();

            router_prefill_bad += countRowDriftU32(inds.hostSlice(u32).?, M, TOPK);
            router_prefill_bad += countRowDriftU16(scores.hostSlice(u16).?, M, TOPK);
            router_prefill_bad += countRowDriftU16(sg_out.hostSlice(u16).?, M, 1);

            if (M <= 16) {
                const x_bf = try arena.allocTensor(&.{ @intCast(M), K }, .bfloat16);
                const w_bf = try arena.allocTensor(&.{ K, E }, .bfloat16);
                const w_sg_bf = try arena.allocTensor(&.{K}, .bfloat16);
                const inds_d = try arena.allocTensor(&.{@intCast(M * TOPK)}, .uint32);
                const scores_d = try arena.allocTensor(&.{@intCast(M * TOPK)}, .bfloat16);
                const sg_d = try arena.allocTensor(&.{@intCast(M)}, .bfloat16);
                replicateRowU16(x_bf.hostSlice(u16).?, &xb0, M);
                fillRandomBf16(w_bf.hostSlice(u16).?, 0x2026_0406, 0.35);
                fillRandomBf16(w_sg_bf.hostSlice(u16).?, 0x2026_0407, 0.5);

                var cb2 = try ctx.beginCommandBuffer(true);
                var enc2 = try cb2.beginCompute();
                _ = try int8.moe_router.encodeMoeRouterDecode(ctx.dev, &ctx.pipelines, &enc2, .{
                    .x_in = x_bf,
                    .w_r = w_bf,
                    .w_sg = w_sg_bf,
                    .inds = inds_d,
                    .scores = scores_d,
                    .sg_logit = sg_d,
                    .topk = TOPK,
                });
                enc2.end();
                _ = try cb2.commitAndWait();

                router_decode_bad += countRowDriftU32(inds_d.hostSlice(u32).?, M, TOPK);
                router_decode_bad += countRowDriftU16(scores_d.hostSlice(u16).?, M, TOPK);
                router_decode_bad += countRowDriftU16(sg_d.hostSlice(u16).?, M, 1);
            }
        }
        std.debug.print("[v2 row-pos M=1..32] moe_router_prefill_i8={d} moe_router_decode(M=1..16)={d}\n", .{
            router_prefill_bad, router_decode_bad,
        });
        try std.testing.expectEqual(@as(usize, 0), router_prefill_bad);
        try std.testing.expectEqual(@as(usize, 0), router_decode_bad);
    }
}

// ============================================================================
// TEST 2: v2-vs-v1 Paired Interleaved A/B/B/A Fail-Closed No-Regression Gate
// ============================================================================

const GateRow = struct {
    name: []const u8,
    v1_us: f64,
    v2_us: f64,
    ratio: f64,
    mismatches: usize,
    min_ratio: f64,
    calls: usize = ABBA_SAMPLES_PER_ARM,
};

fn printSummaryTable(title: []const u8, rows: []const GateRow) void {
    std.debug.print("\n=== {s} ===\n", .{title});
    std.debug.print("{s:<44} | {s:>9} | {s:>9} | {s:>13} | {s:>10} | {s:>5} | {s}\n", .{
        "pair", "v1 (us)", "v2 (us)", "ratio (v1/v2)", "mismatches", "calls", "status",
    });
    std.debug.print("---------------------------------------------+-----------+-----------+---------------+------------+-------+--------\n", .{});
    var under_99: usize = 0;
    for (rows) |r| {
        const pass = (r.mismatches == 0) and (r.ratio >= r.min_ratio);
        const status_str: []const u8 = if (pass) "PASS" else "FAIL";
        if (r.min_ratio > 0.0 and r.ratio < 0.99) under_99 += 1;
        std.debug.print("{s:<44} | {d:9.1} | {d:9.1} | {d:12.2}x | {d:10} | {d:5} | {s}\n", .{
            r.name, r.v1_us, r.v2_us, r.ratio, r.mismatches, r.calls, status_str,
        });
    }
    if (under_99 > 0) {
        std.debug.print("\n--- Kernels under 0.99x ({d}) ---\n", .{under_99});
        for (rows) |r| {
            if (r.min_ratio > 0.0 and r.ratio < 0.99) {
                std.debug.print("  UNDER_0.99: {s} ratio={d:.3}x (v1={d:.1}us v2={d:.1}us mismatches={d} calls={d})\n", .{
                    r.name, r.ratio, r.v1_us, r.v2_us, r.mismatches, r.calls,
                });
            }
        }
    } else {
        std.debug.print("\n--- Kernels under 0.99x: NONE (0) ---\n", .{});
    }
    std.debug.print("\n", .{});
}

test "v2-vs-v1 paired A/B/B/A no-regression gate: fail-closed >= 0.95x across LLM shapes" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!requireNaxDevice(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    var rows: [6]GateRow = undefined;
    const MIN_GATE_RATIO: f64 = 0.95;

    // 1. nax_bf16 dense NT (M=512, N=4096, K=4096)
    {
        try arena.reset();
        const M: u32 = 512;
        const N: u32 = 4096;
        const K: u32 = 4096;
        const x = try arena.allocTensor(&.{ M, K }, .bfloat16);
        const w = try arena.allocTensor(&.{ N, K }, .bfloat16);
        const y_v1 = try arena.allocTensor(&.{ M, N }, .bfloat16);
        const y_v2 = try arena.allocTensor(&.{ M, N }, .bfloat16);
        fillRandomBf16(x.hostSlice(u16).?, 0xAB01_0001, 0.25);
        fillRandomBf16(w.hostSlice(u16).?, 0xAB01_0002, 0.25);

        const ArmV1 = struct {
            c: *qs.Context,
            x: qs.Tensor,
            w: qs.Tensor,
            y: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try encodeV1NaxBf16Nt(self.c.dev, &self.c.pipelines, &enc, self.x, self.w, self.y, M, N, K);
                enc.end();
                const tm = try cb.commitAndWait();
                return tm.elapsedMs() * 1000.0;
            }
        };
        const ArmV2 = struct {
            c: *qs.Context,
            x: qs.Tensor,
            w: qs.Tensor,
            y: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try bf16.dispatch.encode(self.c.dev, &self.c.pipelines, &enc, self.x, .{ .dense_bf16_nt = .{ .weight = self.w } }, .none, self.y);
                enc.end();
                const tm = try cb.commitAndWait();
                return tm.elapsedMs() * 1000.0;
            }
        };

        const res = try pairedABBA(
            ArmV1{ .c = &ctx, .x = x, .w = w, .y = y_v1 },
            ArmV2{ .c = &ctx, .x = x, .w = w, .y = y_v2 },
        );
        const bad = countBitMismatchesU16(y_v1.hostSlice(u16).?, y_v2.hostSlice(u16).?);
        rows[0] = .{
            .name = "nax_bf16 dense NT (512x4096x4096)",
            .v1_us = res.arm_a_us,
            .v2_us = res.arm_b_us,
            .ratio = res.ratio,
            .mismatches = bad,
            .min_ratio = MIN_GATE_RATIO,
        };
    }

    // 2. nax_int8 dense I8 B256F (M=512, N=4096, K=4096)
    {
        try arena.reset();
        const M: u32 = 512;
        const N: u32 = 4096;
        const K: u32 = 4096;
        const NB: u32 = K / 256;
        const x_q = try arena.allocTensor(&.{ M, K }, .int8);
        const x_s = try arena.allocTensor(&.{ NB, M }, .float32);
        const w_q = try arena.allocTensor(&.{ N, K }, .int8);
        const w_s = try arena.allocTensor(&.{ NB, N }, .float32);
        const y_v1 = try arena.allocTensor(&.{ M, N }, .bfloat16);
        const y_v2 = try arena.allocTensor(&.{ M, N }, .bfloat16);
        fillRandomI8(x_q.hostSlice(i8).?, 0xAB02_0001);
        fillRandomPosF32(x_s.hostSlice(f32).?, 0xAB02_0002, 0.004, 0.015);
        fillRandomI8(w_q.hostSlice(i8).?, 0xAB02_0003);
        fillRandomPosF32(w_s.hostSlice(f32).?, 0xAB02_0004, 0.004, 0.015);

        const ArmV1 = struct {
            c: *qs.Context,
            xq: qs.Tensor,
            xs: qs.Tensor,
            wq: qs.Tensor,
            ws: qs.Tensor,
            y: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try encodeV1W8a8B256f(self.c.dev, &self.c.pipelines, &enc, self.xq, self.xs, self.wq, self.ws, self.y, M, N, K);
                enc.end();
                const tm = try cb.commitAndWait();
                return tm.elapsedMs() * 1000.0;
            }
        };
        const ArmV2 = struct {
            c: *qs.Context,
            xq: qs.Tensor,
            xs: qs.Tensor,
            wq: qs.Tensor,
            ws: qs.Tensor,
            y: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try int8.dispatch.encodeDense(
                    self.c.dev,
                    &self.c.pipelines,
                    &enc,
                    .dense_bm64,
                    .{ .x_q = self.xq, .x_scales = self.xs },
                    .{ .i8_b256f = .{ .w_q = self.wq, .w_s = self.ws } },
                    .none,
                    self.y,
                );
                enc.end();
                const tm = try cb.commitAndWait();
                return tm.elapsedMs() * 1000.0;
            }
        };

        const res = try pairedABBA(
            ArmV1{ .c = &ctx, .xq = x_q, .xs = x_s, .wq = w_q, .ws = w_s, .y = y_v1 },
            ArmV2{ .c = &ctx, .xq = x_q, .xs = x_s, .wq = w_q, .ws = w_s, .y = y_v2 },
        );
        const bad = countBitMismatchesU16(y_v1.hostSlice(u16).?, y_v2.hostSlice(u16).?);
        rows[1] = .{
            .name = "nax_int8 dense I8 B256F (512x4096x4096)",
            .v1_us = res.arm_a_us,
            .v2_us = res.arm_b_us,
            .ratio = res.ratio,
            .mismatches = bad,
            .min_ratio = MIN_GATE_RATIO,
        };
    }

    // 3. nax_int8 Wave-31B HINT8 GEMV (M=1, N=4096, K=4096)
    {
        try arena.reset();
        const M: u32 = 1;
        const N: u32 = 4096;
        const K: u32 = 4096;
        const NB: u32 = K / 256;
        const x_rot = try arena.allocTensor(&.{ M, K }, .bfloat16);
        const w_q = try arena.allocTensor(&.{ N, K }, .int8);
        const w_s = try arena.allocTensor(&.{ NB, N }, .float32);
        const y_v1 = try arena.allocTensor(&.{ M, N }, .bfloat16);
        const y_v2 = try arena.allocTensor(&.{ M, N }, .bfloat16);
        fillRandomBf16(x_rot.hostSlice(u16).?, 0xAB03_0001, 0.35);
        fillRandomI8(w_q.hostSlice(i8).?, 0xAB03_0002);
        fillRandomPosF32(w_s.hostSlice(f32).?, 0xAB03_0003, 0.004, 0.015);

        const ArmV1 = struct {
            c: *qs.Context,
            x: qs.Tensor,
            wq: qs.Tensor,
            ws: qs.Tensor,
            y: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try encodeV1Hint8Gemv(self.c.dev, &self.c.pipelines, &enc, self.x, self.wq, self.ws, self.y, M, N, K);
                enc.end();
                const tm = try cb.commitAndWait();
                return tm.elapsedMs() * 1000.0;
            }
        };
        const ArmV2 = struct {
            c: *qs.Context,
            x: qs.Tensor,
            wq: qs.Tensor,
            ws: qs.Tensor,
            y: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try int8.dispatch.encodeGemv(
                    self.c.dev,
                    &self.c.pipelines,
                    &enc,
                    self.x,
                    .{ .i8_b256f = .{ .w_q = self.wq, .w_s = self.ws } },
                    .none,
                    self.y,
                );
                enc.end();
                const tm = try cb.commitAndWait();
                return tm.elapsedMs() * 1000.0;
            }
        };

        const res = try pairedABBA(
            ArmV1{ .c = &ctx, .x = x_rot, .wq = w_q, .ws = w_s, .y = y_v1 },
            ArmV2{ .c = &ctx, .x = x_rot, .wq = w_q, .ws = w_s, .y = y_v2 },
        );
        const bad = countBitMismatchesU16(y_v1.hostSlice(u16).?, y_v2.hostSlice(u16).?);
        rows[2] = .{
            .name = "nax_int8 Wave-31B GEMV (M=1, 4096x4096)",
            .v1_us = res.arm_a_us,
            .v2_us = res.arm_b_us,
            .ratio = res.ratio,
            .mismatches = bad,
            .min_ratio = MIN_GATE_RATIO,
        };
    }

    // 4. qwen4 HcMix (S=128, HC=4, D=2048)
    {
        try arena.reset();
        const S: u32 = 128;
        const HC: u32 = 4;
        const D: u32 = 2048;
        const EPS: f32 = 1e-5;
        const h_in = try arena.allocTensor(&.{ S, HC, D }, .bfloat16);
        const branch_out = try arena.allocTensor(&.{ S, D }, .bfloat16);
        const inj_w = try arena.allocTensor(&.{ S, HC }, .bfloat16);
        const mix_w = try arena.allocTensor(&.{ S, HC }, .float32);
        const norm_w = try arena.allocTensor(&.{ HC, D }, .bfloat16);
        const h_next_v1 = try arena.allocTensor(&.{ S, HC, D }, .bfloat16);
        const h_next_v2 = try arena.allocTensor(&.{ S, HC, D }, .bfloat16);
        const mixed_v1 = try arena.allocTensor(&.{ S, D }, .bfloat16);
        const mixed_v2 = try arena.allocTensor(&.{ S, D }, .bfloat16);

        fillRandomBf16(h_in.hostSlice(u16).?, 0xAB04_0001, 0.5);
        fillRandomBf16(branch_out.hostSlice(u16).?, 0xAB04_0002, 0.5);
        fillRandomBf16(inj_w.hostSlice(u16).?, 0xAB04_0003, 0.4);
        fillRandomF32(mix_w.hostSlice(f32).?, 0xAB04_0004, 0.5);
        fillRandomBf16(norm_w.hostSlice(u16).?, 0xAB04_0005, 1.0);

        const ArmV1 = struct {
            c: *qs.Context,
            h_in: qs.Tensor,
            branch_out: qs.Tensor,
            inj_w: qs.Tensor,
            mix_w: qs.Tensor,
            norm_w: qs.Tensor,
            h_next: qs.Tensor,
            mixed_out: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try encodeV1Qwen4HcMix(
                    self.c.dev,
                    &self.c.pipelines,
                    &enc,
                    self.h_in,
                    self.branch_out,
                    self.inj_w,
                    self.mix_w,
                    self.norm_w,
                    self.h_next,
                    self.mixed_out,
                    .{ .m_rows = S, .hc = HC, .hidden = D, .eps = EPS },
                );
                enc.end();
                const tm = try cb.commitAndWait();
                return tm.elapsedMs() * 1000.0;
            }
        };
        const ArmV2 = struct {
            c: *qs.Context,
            h_in: qs.Tensor,
            branch_out: qs.Tensor,
            inj_w: qs.Tensor,
            mix_w: qs.Tensor,
            norm_w: qs.Tensor,
            h_next: qs.Tensor,
            mixed_out: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try qwen4.shared.encodeHcMix(self.c.dev, &self.c.pipelines, &enc, .{
                    .h_in = self.h_in,
                    .branch_out = self.branch_out,
                    .inj_w = self.inj_w,
                    .mix_w = self.mix_w,
                    .norm_w = self.norm_w,
                    .h_next = self.h_next,
                    .mixed_out = self.mixed_out,
                    .eps = EPS,
                });
                enc.end();
                const tm = try cb.commitAndWait();
                return tm.elapsedMs() * 1000.0;
            }
        };

        const res = try pairedABBA(
            ArmV1{ .c = &ctx, .h_in = h_in, .branch_out = branch_out, .inj_w = inj_w, .mix_w = mix_w, .norm_w = norm_w, .h_next = h_next_v1, .mixed_out = mixed_v1 },
            ArmV2{ .c = &ctx, .h_in = h_in, .branch_out = branch_out, .inj_w = inj_w, .mix_w = mix_w, .norm_w = norm_w, .h_next = h_next_v2, .mixed_out = mixed_v2 },
        );
        const bad = countBitMismatchesU16(h_next_v1.hostSlice(u16).?, h_next_v2.hostSlice(u16).?) +
            countBitMismatchesU16(mixed_v1.hostSlice(u16).?, mixed_v2.hostSlice(u16).?);
        rows[3] = .{
            .name = "qwen4 HcMix (S=128, HC=4, D=2048)",
            .v1_us = res.arm_a_us,
            .v2_us = res.arm_b_us,
            .ratio = res.ratio,
            .mismatches = bad,
            .min_ratio = MIN_GATE_RATIO,
        };
    }

    // 5. qwen4 PleConv (S=128, C=2048, K=4, dilation=1)
    {
        try arena.reset();
        const B: u32 = 1;
        const S: u32 = 128;
        const C: u32 = 2048;
        const K_SZ: u32 = 4;
        const DIL: u32 = 1;
        const STATE_LEN: u32 = (K_SZ - 1) * DIL;
        const gvn_in = try arena.allocTensor(&.{ B, S, C }, .bfloat16);
        const prev_state = try arena.allocTensor(&.{ B, STATE_LEN, C }, .bfloat16);
        const conv_w = try arena.allocTensor(&.{ C, K_SZ }, .bfloat16);
        const gv_in = try arena.allocTensor(&.{ B, S, C }, .bfloat16);
        const stream_in = try arena.allocTensor(&.{ B, S, C }, .bfloat16);
        const out_v1 = try arena.allocTensor(&.{ B, S, C }, .bfloat16);
        const out_v2 = try arena.allocTensor(&.{ B, S, C }, .bfloat16);
        const ns_v1 = try arena.allocTensor(&.{ B, STATE_LEN, C }, .bfloat16);
        const ns_v2 = try arena.allocTensor(&.{ B, STATE_LEN, C }, .bfloat16);

        fillRandomBf16(gvn_in.hostSlice(u16).?, 0xAB05_0001, 0.5);
        fillRandomBf16(prev_state.hostSlice(u16).?, 0xAB05_0002, 0.5);
        fillRandomBf16(conv_w.hostSlice(u16).?, 0xAB05_0003, 0.5);
        fillRandomBf16(gv_in.hostSlice(u16).?, 0xAB05_0004, 0.5);
        fillRandomBf16(stream_in.hostSlice(u16).?, 0xAB05_0005, 0.5);

        const ArmV1 = struct {
            c: *qs.Context,
            gvn_in: qs.Tensor,
            prev_state: qs.Tensor,
            conv_w: qs.Tensor,
            gv_in: qs.Tensor,
            stream_in: qs.Tensor,
            out: qs.Tensor,
            ns: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try encodeV1Qwen4PleConv(
                    self.c.dev,
                    &self.c.pipelines,
                    &enc,
                    self.gvn_in,
                    self.prev_state,
                    self.conv_w,
                    self.gv_in,
                    self.stream_in,
                    self.out,
                    self.ns,
                    .{ .b_cnt = B, .seq_len = S, .c_tot = C, .k_size = K_SZ, .dilation = DIL, .has_prev = 1 },
                );
                enc.end();
                const tm = try cb.commitAndWait();
                return tm.elapsedMs() * 1000.0;
            }
        };
        const ArmV2 = struct {
            c: *qs.Context,
            gvn_in: qs.Tensor,
            prev_state: qs.Tensor,
            conv_w: qs.Tensor,
            gv_in: qs.Tensor,
            stream_in: qs.Tensor,
            out: qs.Tensor,
            ns: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try qwen4.shared.encodePleConv(self.c.dev, &self.c.pipelines, &enc, .{
                    .gvn_in = self.gvn_in,
                    .prev_state = self.prev_state,
                    .conv_w = self.conv_w,
                    .gv_in = self.gv_in,
                    .stream_in = self.stream_in,
                    .out = self.out,
                    .next_state = self.ns,
                    .dilation = DIL,
                    .has_prev = true,
                });
                enc.end();
                const tm = try cb.commitAndWait();
                return tm.elapsedMs() * 1000.0;
            }
        };

        const res = try pairedABBA(
            ArmV1{ .c = &ctx, .gvn_in = gvn_in, .prev_state = prev_state, .conv_w = conv_w, .gv_in = gv_in, .stream_in = stream_in, .out = out_v1, .ns = ns_v1 },
            ArmV2{ .c = &ctx, .gvn_in = gvn_in, .prev_state = prev_state, .conv_w = conv_w, .gv_in = gv_in, .stream_in = stream_in, .out = out_v2, .ns = ns_v2 },
        );
        const bad = countBitMismatchesU16(out_v1.hostSlice(u16).?, out_v2.hostSlice(u16).?) +
            countBitMismatchesU16(ns_v1.hostSlice(u16).?, ns_v2.hostSlice(u16).?);
        rows[4] = .{
            .name = "qwen4 PleConv (S=128, C=2048)",
            .v1_us = res.arm_a_us,
            .v2_us = res.arm_b_us,
            .ratio = res.ratio,
            .mismatches = bad,
            .min_ratio = MIN_GATE_RATIO,
        };
    }

    // 6. attn QsaScore + TopK (L=128, B=256, H=8, D=128, KTOP=32)
    {
        try arena.reset();
        const L: u32 = 128;
        const NB: u32 = 256;
        const H: u32 = 8;
        const D: u32 = 128;
        const KTOP: u32 = 32;
        const BLK_SIZE: u32 = 4;
        const Q_OFFSET: u32 = 960;

        const q_idx = try arena.allocTensor(&.{ H, L, D }, .bfloat16);
        const k_pool = try arena.allocTensor(&.{ NB, D }, .bfloat16);
        const scores_v1 = try arena.allocTensor(&.{ L, NB }, .float32);
        const scores_v2 = try arena.allocTensor(&.{ L, NB }, .float32);
        const ids_v1 = try arena.allocTensor(&.{ L, KTOP }, .int32);
        const ids_v2 = try arena.allocTensor(&.{ L, KTOP }, .int32);

        fillRandomBf16(q_idx.hostSlice(u16).?, 0xAB06_0001, 0.7);
        fillRandomBf16(k_pool.hostSlice(u16).?, 0xAB06_0002, 0.7);

        const ArmV1 = struct {
            c: *qs.Context,
            q: qs.Tensor,
            k: qs.Tensor,
            sc: qs.Tensor,
            ids: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try encodeV1QsaScore(self.c.dev, &self.c.pipelines, &enc, self.q, self.k, self.sc, .{
                    .nb = NB,
                    .s_len = L,
                    .h_idx = H,
                    .blk_size = BLK_SIZE,
                    .q_offset = Q_OFFSET,
                    .is_causal = 1,
                });
                enc.memoryBarrierBuffers();
                try encodeV1QsaTopK(self.c.dev, &self.c.pipelines, &enc, self.sc, self.ids, .{
                    .n_rows = L,
                    .nb = NB,
                    .ktop = KTOP,
                });
                enc.end();
                const tm = try cb.commitAndWait();
                return tm.elapsedMs() * 1000.0;
            }
        };
        const ArmV2 = struct {
            c: *qs.Context,
            q: qs.Tensor,
            k: qs.Tensor,
            sc: qs.Tensor,
            ids: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try attn.bf16.encodeQsaScore(
                    self.c.dev,
                    &self.c.pipelines,
                    &enc,
                    .{ .q_idx = self.q, .k_pool = self.k, .scores = self.sc },
                    .{ .blk_size = BLK_SIZE, .q_offset = Q_OFFSET, .is_causal = true },
                );
                enc.memoryBarrierBuffers();
                _ = try attn.bf16.encodeQsaSelectTopK(self.c.dev, &self.c.pipelines, &enc, .{
                    .scores = self.sc,
                    .ids = self.ids,
                });
                enc.end();
                const tm = try cb.commitAndWait();
                return tm.elapsedMs() * 1000.0;
            }
        };

        const res = try pairedABBA(
            ArmV1{ .c = &ctx, .q = q_idx, .k = k_pool, .sc = scores_v1, .ids = ids_v1 },
            ArmV2{ .c = &ctx, .q = q_idx, .k = k_pool, .sc = scores_v2, .ids = ids_v2 },
        );
        const bad = countBitMismatchesF32(scores_v1.hostSlice(f32).?, scores_v2.hostSlice(f32).?) +
            countBitMismatchesI32(ids_v1.hostSlice(i32).?, ids_v2.hostSlice(i32).?);
        rows[5] = .{
            .name = "attn QsaScore+TopK (L=128,B=256,H=8,D=128)",
            .v1_us = res.arm_a_us,
            .v2_us = res.arm_b_us,
            .ratio = res.ratio,
            .mismatches = bad,
            .min_ratio = MIN_GATE_RATIO,
        };
    }

    printSummaryTable("TurboNAX v2 vs v1 Paired Interleaved A/B/B/A Gate (>= 0.95x, 0-ULP)", &rows);

    // Fail-closed assertions after printing full diagnostic table.
    for (rows) |r| {
        try std.testing.expectEqual(@as(usize, 0), r.mismatches);
        try std.testing.expect(r.ratio >= r.min_ratio);
    }
}

// ============================================================================
// TEST 3: v2 Cross-Group Performance Invariants
// ============================================================================

test "v2 cross-group perf invariants: HINT4L/HINT4M, FP8-Block128, MoE BF16/INT8, narrow>=1.80x dense, INT8>=1.05x BF16" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!requireNaxDevice(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(192 * 1024 * 1024);
    defer arena.deinit();

    var rows: [7]GateRow = undefined;

    // ------------------------------------------------------------------------
    // Part A: Decode M=1 (N=4096, K=4096) — BF16 Narrow vs Dense (>= 1.80x),
    //         FP8-Block128 narrow, HINT4L G16 GEMV, HINT4M G32 GEMV
    // ------------------------------------------------------------------------
    {
        try arena.reset();
        const M: u32 = 1;
        const N: u32 = 4096;
        const K: u32 = 4096;
        const NB256: u32 = K / 256;
        const NB128_N: u32 = (N + 127) / 128;
        const NB128_K: u32 = (K + 127) / 128;

        const x_bf16 = try arena.allocTensor(&.{ M, K }, .bfloat16);
        const w_bf16 = try arena.allocTensor(&.{ N, K }, .bfloat16);
        const w_fp8 = try arena.allocTensor(&.{ N, K }, .uint8);
        const w_fp8_s = try arena.allocTensor(&.{ NB128_N, NB128_K }, .float32);
        const w_p4 = try arena.allocTensor(&.{ N, K / 2 }, .uint8);
        const ms_g16 = try arena.allocTensor(&.{ N, NB256 }, .uint64);
        const ms_g32 = try arena.allocTensor(&.{ N, NB256 }, .uint32);
        const w_s = try arena.allocTensor(&.{ NB256, N }, .float32);
        const y_a = try arena.allocTensor(&.{ M, N }, .bfloat16);
        const y_b = try arena.allocTensor(&.{ M, N }, .bfloat16);

        fillRandomBf16(x_bf16.hostSlice(u16).?, 0xC3A0_0001, 0.25);
        fillRandomBf16(w_bf16.hostSlice(u16).?, 0xC3A0_0002, 0.25);
        @memset(w_fp8.hostSlice(u8).?, 0x38);
        @memset(w_fp8_s.hostSlice(f32).?, 0.02);
        @memset(w_p4.hostSlice(u8).?, 0x5A);
        @memset(ms_g16.hostSlice(u64).?, 0x0123_4567_89AB_CDEF);
        @memset(ms_g32.hostSlice(u32).?, 0x0123_4567);
        @memset(w_s.hostSlice(f32).?, 0.01);

        // A1: BF16 dense vs narrow (assert narrow >= 1.80x dense at M=1)
        const Bf16DenseM1 = struct {
            c: *qs.Context,
            x: qs.Tensor,
            w: qs.Tensor,
            y: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try bf16.dispatch.encodeForCore(.dense_bm64, self.c.dev, &self.c.pipelines, &enc, self.x, .{ .dense_bf16_nt = .{ .weight = self.w } }, .none, self.y);
                enc.end();
                const tm = try cb.commitAndWait();
                return tm.elapsedMs() * 1000.0;
            }
        };
        const Bf16NarrowM1 = struct {
            c: *qs.Context,
            x: qs.Tensor,
            w: qs.Tensor,
            y: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try bf16.dispatch.encodeForCore(.narrow_bm16, self.c.dev, &self.c.pipelines, &enc, self.x, .{ .dense_bf16_nt = .{ .weight = self.w } }, .none, self.y);
                enc.end();
                const tm = try cb.commitAndWait();
                return tm.elapsedMs() * 1000.0;
            }
        };
        const r_narrow = try pairedABBA(
            Bf16DenseM1{ .c = &ctx, .x = x_bf16, .w = w_bf16, .y = y_a },
            Bf16NarrowM1{ .c = &ctx, .x = x_bf16, .w = w_bf16, .y = y_b },
        );
        rows[0] = .{
            .name = "M=1 BF16 dense -> narrow (gate >=1.80x)",
            .v1_us = r_narrow.arm_a_us,
            .v2_us = r_narrow.arm_b_us,
            .ratio = r_narrow.ratio,
            .mismatches = 0,
            .min_ratio = 1.80,
        };

        // A2: M=1 BF16 narrow vs FP8-Block128 narrow
        const Fp8NarrowM1 = struct {
            c: *qs.Context,
            x: qs.Tensor,
            wq: qs.Tensor,
            ws: qs.Tensor,
            y: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try bf16.dispatch.encodeForCore(.narrow_bm16, self.c.dev, &self.c.pipelines, &enc, self.x, .{ .fp8_block128 = .{ .qweight = self.wq, .scales = self.ws } }, .none, self.y);
                enc.end();
                const tm = try cb.commitAndWait();
                return tm.elapsedMs() * 1000.0;
            }
        };
        const r_fp8_m1 = try pairedABBA(
            Bf16NarrowM1{ .c = &ctx, .x = x_bf16, .w = w_bf16, .y = y_a },
            Fp8NarrowM1{ .c = &ctx, .x = x_bf16, .wq = w_fp8, .ws = w_fp8_s, .y = y_b },
        );
        rows[1] = .{
            .name = "M=1 BF16 narrow -> FP8-Block128 narrow",
            .v1_us = r_fp8_m1.arm_a_us,
            .v2_us = r_fp8_m1.arm_b_us,
            .ratio = r_fp8_m1.ratio,
            .mismatches = 0,
            .min_ratio = 0.0,
        };

        // A3: M=1 Wave-31B GEMV HINT4L G16 vs HINT4M G32
        const Hint4lGemvM1 = struct {
            c: *qs.Context,
            x: qs.Tensor,
            wp: qs.Tensor,
            ms: qs.Tensor,
            ws: qs.Tensor,
            y: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try int8.dispatch.encodeGemv(self.c.dev, &self.c.pipelines, &enc, self.x, .{ .hint4l_g16 = .{ .w_packed = self.wp, .mscales = self.ms, .w_s = self.ws } }, .none, self.y);
                enc.end();
                const tm = try cb.commitAndWait();
                return tm.elapsedMs() * 1000.0;
            }
        };
        const Hint4mGemvM1 = struct {
            c: *qs.Context,
            x: qs.Tensor,
            wp: qs.Tensor,
            ms: qs.Tensor,
            ws: qs.Tensor,
            y: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try int8.dispatch.encodeGemv(self.c.dev, &self.c.pipelines, &enc, self.x, .{ .hint4m_g32 = .{ .w_packed = self.wp, .mscales = self.ms, .w_s = self.ws } }, .none, self.y);
                enc.end();
                const tm = try cb.commitAndWait();
                return tm.elapsedMs() * 1000.0;
            }
        };
        const r_h4_m1 = try pairedABBA(
            Hint4lGemvM1{ .c = &ctx, .x = x_bf16, .wp = w_p4, .ms = ms_g16, .ws = w_s, .y = y_a },
            Hint4mGemvM1{ .c = &ctx, .x = x_bf16, .wp = w_p4, .ms = ms_g32, .ws = w_s, .y = y_b },
        );
        rows[2] = .{
            .name = "M=1 GEMV HINT4L-G16 -> HINT4M-G32",
            .v1_us = r_h4_m1.arm_a_us,
            .v2_us = r_h4_m1.arm_b_us,
            .ratio = r_h4_m1.ratio,
            .mismatches = 0,
            .min_ratio = 0.0,
        };
    }

    // ------------------------------------------------------------------------
    // Part B: Prefill M=512 (N=4096, K=4096) — INT8 B256F >= 1.05x BF16,
    //         HINT8 packed vs BF16, HINT4L/HINT4M vs FP8-Block128
    // ------------------------------------------------------------------------
    {
        try arena.reset();
        const M: u32 = 512;
        const N: u32 = 4096;
        const K: u32 = 4096;
        const NB256: u32 = K / 256;
        const NB128_N: u32 = (N + 127) / 128;
        const NB128_K: u32 = (K + 127) / 128;

        const x_bf16 = try arena.allocTensor(&.{ M, K }, .bfloat16);
        const x_i8 = try arena.allocTensor(&.{ M, K }, .int8);
        const x_s = try arena.allocTensor(&.{ NB256, M }, .float32);
        const w_bf16 = try arena.allocTensor(&.{ N, K }, .bfloat16);
        const w_i8 = try arena.allocTensor(&.{ N, K }, .int8);
        const w_s = try arena.allocTensor(&.{ NB256, N }, .float32);
        const w_h8 = try arena.allocTensor(&.{ @as(i64, N) * @as(i64, NB256) * 260 }, .uint8);
        const w_p4 = try arena.allocTensor(&.{ N, K / 2 }, .uint8);
        const ms_g16 = try arena.allocTensor(&.{ N, NB256 }, .uint64);
        const ms_g32 = try arena.allocTensor(&.{ N, NB256 }, .uint32);
        const w_fp8 = try arena.allocTensor(&.{ N, K }, .uint8);
        const w_fp8_s = try arena.allocTensor(&.{ NB128_N, NB128_K }, .float32);
        const y_a = try arena.allocTensor(&.{ M, N }, .bfloat16);
        const y_b = try arena.allocTensor(&.{ M, N }, .bfloat16);

        @memset(x_bf16.hostSlice(u16).?, qs.f32ToBf16(0.125));
        @memset(x_i8.hostSlice(i8).?, 7);
        @memset(x_s.hostSlice(f32).?, 0.01);
        @memset(w_bf16.hostSlice(u16).?, qs.f32ToBf16(0.125));
        @memset(w_i8.hostSlice(i8).?, 5);
        @memset(w_s.hostSlice(f32).?, 0.01);
        @memset(w_p4.hostSlice(u8).?, 0x5A);
        @memset(ms_g16.hostSlice(u64).?, 0x0123_4567_89AB_CDEF);
        @memset(ms_g32.hostSlice(u32).?, 0x0123_4567);
        @memset(w_fp8.hostSlice(u8).?, 0x38);
        @memset(w_fp8_s.hostSlice(f32).?, 0.02);

        const wh8 = w_h8.hostSlice(u8).?;
        @memset(wh8, 3);
        const scale_bits: u32 = @bitCast(@as(f32, 0.01));
        for (0..@as(usize, N) * @as(usize, NB256)) |blk| {
            const off = blk * 260 + 256;
            std.mem.writeInt(u32, wh8[off..][0..4], scale_bits, .little);
        }

        const Bf16DenseM512 = struct {
            c: *qs.Context,
            x: qs.Tensor,
            w: qs.Tensor,
            y: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try bf16.dispatch.encode(self.c.dev, &self.c.pipelines, &enc, self.x, .{ .dense_bf16_nt = .{ .weight = self.w } }, .none, self.y);
                enc.end();
                const tm = try cb.commitAndWait();
                return tm.elapsedMs() * 1000.0;
            }
        };
        const I8B256fM512 = struct {
            c: *qs.Context,
            xq: qs.Tensor,
            xs: qs.Tensor,
            wq: qs.Tensor,
            ws: qs.Tensor,
            y: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try int8.dispatch.encodeDense(self.c.dev, &self.c.pipelines, &enc, .dense_bm64, .{ .x_q = self.xq, .x_scales = self.xs }, .{ .i8_b256f = .{ .w_q = self.wq, .w_s = self.ws } }, .none, self.y);
                enc.end();
                const tm = try cb.commitAndWait();
                return tm.elapsedMs() * 1000.0;
            }
        };
        const Hint8M512 = struct {
            c: *qs.Context,
            xq: qs.Tensor,
            xs: qs.Tensor,
            wp: qs.Tensor,
            y: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try int8.dispatch.encodeDense(self.c.dev, &self.c.pipelines, &enc, .dense_bm64, .{ .x_q = self.xq, .x_scales = self.xs }, .{ .hint8_packed = .{ .w_packed = self.wp } }, .none, self.y);
                enc.end();
                const tm = try cb.commitAndWait();
                return tm.elapsedMs() * 1000.0;
            }
        };
        const Hint4lM512 = struct {
            c: *qs.Context,
            xq: qs.Tensor,
            xs: qs.Tensor,
            wp: qs.Tensor,
            ms: qs.Tensor,
            ws: qs.Tensor,
            y: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try int8.dispatch.encodeDense(self.c.dev, &self.c.pipelines, &enc, .dense_bm64, .{ .x_q = self.xq, .x_scales = self.xs }, .{ .hint4l_g16 = .{ .w_packed = self.wp, .mscales = self.ms, .w_s = self.ws } }, .none, self.y);
                enc.end();
                const tm = try cb.commitAndWait();
                return tm.elapsedMs() * 1000.0;
            }
        };
        const Fp8B128M512 = struct {
            c: *qs.Context,
            x: qs.Tensor,
            wq: qs.Tensor,
            ws: qs.Tensor,
            y: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try bf16.dispatch.encode(self.c.dev, &self.c.pipelines, &enc, self.x, .{ .fp8_block128 = .{ .qweight = self.wq, .scales = self.ws } }, .none, self.y);
                enc.end();
                const tm = try cb.commitAndWait();
                return tm.elapsedMs() * 1000.0;
            }
        };
        const Hint4mM512 = struct {
            c: *qs.Context,
            xq: qs.Tensor,
            xs: qs.Tensor,
            wp: qs.Tensor,
            ms: qs.Tensor,
            ws: qs.Tensor,
            y: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try int8.dispatch.encodeDense(self.c.dev, &self.c.pipelines, &enc, .dense_bm64, .{ .x_q = self.xq, .x_scales = self.xs }, .{ .hint4m_g32 = .{ .w_packed = self.wp, .mscales = self.ms, .w_s = self.ws } }, .none, self.y);
                enc.end();
                const tm = try cb.commitAndWait();
                return tm.elapsedMs() * 1000.0;
            }
        };

        // B1: BF16 vs INT8 B256F (assert INT8 B256F >= 1.05x BF16 at M=512)
        const r_i8 = try pairedABBA(
            Bf16DenseM512{ .c = &ctx, .x = x_bf16, .w = w_bf16, .y = y_a },
            I8B256fM512{ .c = &ctx, .xq = x_i8, .xs = x_s, .wq = w_i8, .ws = w_s, .y = y_b },
        );
        rows[3] = .{
            .name = "M=512 BF16 -> INT8 B256F (gate >=1.05x)",
            .v1_us = r_i8.arm_a_us,
            .v2_us = r_i8.arm_b_us,
            .ratio = r_i8.ratio,
            .mismatches = 0,
            .min_ratio = 1.05,
        };

        // B2: BF16 vs HINT8 packed (260B/blk)
        const r_h8 = try pairedABBA(
            Bf16DenseM512{ .c = &ctx, .x = x_bf16, .w = w_bf16, .y = y_a },
            Hint8M512{ .c = &ctx, .xq = x_i8, .xs = x_s, .wp = w_h8, .y = y_b },
        );
        rows[4] = .{
            .name = "M=512 BF16 -> HINT8 packed (260B)",
            .v1_us = r_h8.arm_a_us,
            .v2_us = r_h8.arm_b_us,
            .ratio = r_h8.ratio,
            .mismatches = 0,
            .min_ratio = 0.0,
        };

        // B3: FP8-Block128 vs HINT4L G16 (+ smoke HINT4M G32)
        const r_h4l_fp8 = try pairedABBA(
            Fp8B128M512{ .c = &ctx, .x = x_bf16, .wq = w_fp8, .ws = w_fp8_s, .y = y_a },
            Hint4lM512{ .c = &ctx, .xq = x_i8, .xs = x_s, .wp = w_p4, .ms = ms_g16, .ws = w_s, .y = y_b },
        );
        const h4m_arm = Hint4mM512{ .c = &ctx, .xq = x_i8, .xs = x_s, .wp = w_p4, .ms = ms_g32, .ws = w_s, .y = y_a };
        const h4m_us = try h4m_arm.run();
        try std.testing.expect(h4m_us > 0.0);
        rows[5] = .{
            .name = "M=512 FP8-Block128 -> HINT4L-G16",
            .v1_us = r_h4l_fp8.arm_a_us,
            .v2_us = r_h4l_fp8.arm_b_us,
            .ratio = r_h4l_fp8.ratio,
            .mismatches = 0,
            .min_ratio = 0.0,
        };
    }

    // ------------------------------------------------------------------------
    // Part C: MoE Grouped-GEMM BF16 vs INT8 (E=8, T=256, total=512, 2048x2048)
    // ------------------------------------------------------------------------
    {
        try arena.reset();
        const E: u32 = 8;
        const T_TOK: u32 = 256;
        const TOTAL: u32 = 512;
        const N: u32 = 2048;
        const K: u32 = 2048;
        const NB256: u32 = K / 256;
        const MAX_TILES: u32 = 2; // 64 assignments per expert / BM=32

        const expert_offsets = try arena.allocTensor(&.{E + 1}, .uint32);
        const token_indices = try arena.allocTensor(&.{TOTAL}, .uint32);
        const x_bf16 = try arena.allocTensor(&.{ T_TOK, K }, .bfloat16);
        const x_i8 = try arena.allocTensor(&.{ T_TOK, K }, .int8);
        const x_s = try arena.allocTensor(&.{ NB256, T_TOK }, .float32);
        const w_bf16 = try arena.allocTensor(&.{ E * N, K }, .bfloat16);
        const w_i8 = try arena.allocTensor(&.{ E * N, K }, .int8);
        const w_s = try arena.allocTensor(&.{ E, NB256, N }, .float32);
        const y_bf16 = try arena.allocTensor(&.{ TOTAL, N }, .bfloat16);
        const y_i8 = try arena.allocTensor(&.{ TOTAL, N }, .bfloat16);

        const offs = expert_offsets.hostSlice(u32).?;
        for (0..E + 1) |i| offs[i] = @intCast(i * 64);
        const toks = token_indices.hostSlice(u32).?;
        for (0..TOTAL) |i| toks[i] = @intCast(i % T_TOK);

        @memset(x_bf16.hostSlice(u16).?, qs.f32ToBf16(0.125));
        @memset(x_i8.hostSlice(i8).?, 7);
        @memset(x_s.hostSlice(f32).?, 0.01);
        @memset(w_bf16.hostSlice(u16).?, qs.f32ToBf16(0.125));
        @memset(w_i8.hostSlice(i8).?, 5);
        @memset(w_s.hostSlice(f32).?, 0.01);

        const MoeBf16Arm = struct {
            c: *qs.Context,
            eo: qs.Tensor,
            ti: qs.Tensor,
            x: qs.Tensor,
            w: qs.Tensor,
            y: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try bf16.moe_dispatch.encodeMoe(
                    self.c.dev,
                    &self.c.pipelines,
                    &enc,
                    .{ .expert_offsets = self.eo, .token_indices = self.ti },
                    self.x,
                    .{ .dense_bf16_nt = .{ .weight = self.w } },
                    .grouped_bf16,
                    self.y,
                    MAX_TILES,
                );
                enc.end();
                const tm = try cb.commitAndWait();
                return tm.elapsedMs() * 1000.0;
            }
        };
        const MoeInt8Arm = struct {
            c: *qs.Context,
            eo: qs.Tensor,
            ti: qs.Tensor,
            xq: qs.Tensor,
            xs: qs.Tensor,
            wq: qs.Tensor,
            ws: qs.Tensor,
            y: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try int8.dispatch.encodeMoe(
                    self.c.dev,
                    &self.c.pipelines,
                    &enc,
                    .{ .expert_offsets = self.eo, .token_indices = self.ti },
                    .{ .x_q = self.xq, .x_scales = self.xs },
                    .{ .i8_b256f = .{ .w_q = self.wq, .w_s = self.ws } },
                    .grouped_bf16,
                    self.y,
                    MAX_TILES,
                );
                enc.end();
                const tm = try cb.commitAndWait();
                return tm.elapsedMs() * 1000.0;
            }
        };

        const r_moe = try pairedABBA(
            MoeBf16Arm{ .c = &ctx, .eo = expert_offsets, .ti = token_indices, .x = x_bf16, .w = w_bf16, .y = y_bf16 },
            MoeInt8Arm{ .c = &ctx, .eo = expert_offsets, .ti = token_indices, .xq = x_i8, .xs = x_s, .wq = w_i8, .ws = w_s, .y = y_i8 },
        );
        rows[6] = .{
            .name = "MoE E=8 (512x2048x2048) BF16 -> INT8",
            .v1_us = r_moe.arm_a_us,
            .v2_us = r_moe.arm_b_us,
            .ratio = r_moe.ratio,
            .mismatches = 0,
            .min_ratio = 0.0,
        };
    }

    printSummaryTable("TurboNAX v2 Cross-Group Perf Invariants (Paired A/B/B/A)", &rows);

    for (rows) |r| {
        try std.testing.expect(r.v1_us > 0.0);
        try std.testing.expect(r.v2_us > 0.0);
        if (r.min_ratio > 0.0) {
            try std.testing.expect(r.ratio >= r.min_ratio);
        }
    }
}
