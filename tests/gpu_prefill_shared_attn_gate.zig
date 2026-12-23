// SPDX-License-Identifier: Apache-2.0
//! Served-Dispatch Per-Row Verification & 1-Process A/B/B/A Gate for Final Prefill Kernels:
//!   - `L129` `hint8_moe_dense_stage1_swiglu_quant_b256` -> `nax_int8_moe_dense_stage1_swiglu_quant_b256_k2048_i512`
//!   - `L215` `tnx_attn_gate_mul_quant_prefill` (Q_STRIDE=9856) -> `qsa_attn_gate_mul_quant_prefill_bf16`
//!   - `L729` `tnx_attn_gate_mul_quant_prefill` (Q_STRIDE=8192) -> `qsa_attn_gate_mul_quant_prefill_bf16`
//!   - `L267` `tnx_attn_prefill_qkv_prep_quant_fast` -> `qsa_attn_prefill_qkv_prep_quant_bf16`
//!
//! Compiles verbatim v1 Metal sources directly (zero copies, zero edits to `src/`), runs
//! distinct-sentinel guarded 0-ULP bit-exact verification across served & boundary shapes
//! (including joined `qkvi` + direct KV cache write at non-zero `kv_write_off`), kills GPU
//! kernel mutants, and runs paired 1-process A/B/B/A timing on `m512-2`.

const std = @import("std");
const qs = @import("quicksilver");
const nax_int8 = @import("turbonax_nax_int8");
const qsa = @import("turbonax_qsa");
const fusion_gen = @import("turbonax_fusion_generated");
const sign_lut = @import("v1_sign_lut");
const harness = @import("gpu_gate_harness.zig");

const GuardedTensor = harness.GuardedTensor;
const allocGuardedTensor = harness.allocGuardedTensor;
const assertGuardedEqualAndUntouched = harness.assertGuardedEqualAndUntouched;
const fillDeterministicBf16 = harness.fillDeterministicBf16;
const fillDeterministicF32 = harness.fillDeterministicF32;
const splitmix64 = harness.splitmix64;
const medianUs = harness.medianUs;

const ABBA_WARMUP = harness.ABBA_WARMUP;
const ABBA_ROUNDS = harness.ABBA_ROUNDS;
const ABBA_ITERS_PER_ROUND = harness.ABBA_ITERS_PER_ROUND;
const ABBA_CALLS_PER_ARM = harness.ABBA_CALLS_PER_ARM;

const v1_hint8_moe_fused_src = @embedFile("v1_hint8_moe_fused_metal");
const v1_epilogue_src = @embedFile("v1_epilogue_metal");
const v1_qsa_src = @embedFile("v1_qsa_metal");
const v1_mpp_src = @embedFile("v1_mpp_metal");

fn fillI8(dst: []i8, seed: u64) void {
    var s = seed;
    for (dst) |*v| {
        s = splitmix64(s +% 0x9E3779B97F4A7C15);
        const r: i32 = @intCast(s & 0xFF);
        v.* = @intCast(r - 128);
    }
}

fn fillPosF32(dst: []f32, seed: u64, scale_mag: f32) void {
    var s = seed;
    for (dst) |*v| {
        s = splitmix64(s +% 0x9E3779B97F4A7C15);
        const u: f32 = @as(f32, @floatFromInt(s & 0xFFFF)) / 65536.0;
        v.* = (0.05 + u) * scale_mag;
    }
}

// ── Verbatim v1 Metal Source Builders ───────────────────────────────────────

fn buildV1DenseStage1Msl(allocator: std.mem.Allocator) ![]u8 {
    return std.fmt.allocPrint(
        allocator,
        "#include <metal_stdlib>\n" ++
            "#include <metal_simdgroup>\n" ++
            "using namespace metal;\n" ++
            "{s}\n" ++
            "#define FUSED_MOE_MODE 18\n" ++
            "{s}\n" ++
            "constexpr constant int K = 2048;\n" ++
            "constexpr constant int INTER = 512;\n" ++
            "constexpr constant int BM_T = 32;\n" ++
            "constexpr constant int BN_T = 256;\n" ++
            "constexpr constant int NSG_T = 8;\n" ++
            "constexpr constant int SGB_T = 4;\n" ++
            "kernel void v1_dense_stage1(\n" ++
            "    const device int8_t* XQ [[buffer(0)]],\n" ++
            "    constant int* XQ_shape [[buffer(1)]],\n" ++
            "    const device int8_t* W_GU [[buffer(2)]],\n" ++
            "    const device float* XS [[buffer(3)]],\n" ++
            "    const device float* WS_GU [[buffer(4)]],\n" ++
            "    device int8_t* ACT_Q [[buffer(5)]],\n" ++
            "    device float* ACT_S [[buffer(6)]],\n" ++
            "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],\n" ++
            "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],\n" ++
            "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]\n" ++
            ") {{\n" ++
            "{s}\n" ++
            "}}\n",
        .{ sign_lut.SIGN_LUT_HEADER, v1_mpp_src, v1_hint8_moe_fused_src },
    );
}

fn buildV1AttnGateMulQuantMsl(allocator: std.mem.Allocator, q_stride: u32) ![]u8 {
    return std.fmt.allocPrint(
        allocator,
        "#include <metal_stdlib>\n" ++
            "#include <metal_simdgroup>\n" ++
            "using namespace metal;\n" ++
            "{s}\n" ++
            "#define EPI_MODE 4\n" ++
            "using AT = bfloat;\n" ++
            "using QT = bfloat;\n" ++
            "constexpr constant int H_COUNT = 16;\n" ++
            "constexpr constant int Q_STRIDE = {d};\n" ++
            "constexpr constant int ROWS_PER_SG = 1;\n" ++
            "constexpr constant int EPIQ_FAST = 0;\n" ++
            "kernel void v1_attn_epi4(\n" ++
            "    const device bfloat* attn_out [[buffer(0)]],\n" ++
            "    constant int* attn_out_shape [[buffer(1)]],\n" ++
            "    const device bfloat* q_proj [[buffer(2)]],\n" ++
            "    device int8_t* xq [[buffer(3)]],\n" ++
            "    device float* xs [[buffer(4)]],\n" ++
            "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],\n" ++
            "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],\n" ++
            "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]\n" ++
            ") {{\n" ++
            "{s}\n" ++
            "}}\n",
        .{ sign_lut.SIGN_LUT_HEADER, q_stride, v1_epilogue_src },
    );
}

fn buildV1AttnQkvPrepQuantFastMsl(allocator: std.mem.Allocator) ![]u8 {
    return std.fmt.allocPrint(
        allocator,
        "#include <metal_stdlib>\n" ++
            "#include <metal_simdgroup>\n" ++
            "using namespace metal;\n" ++
            "#define QSA_HEADER_STD\n" ++
            "{s}\n" ++
            "#undef QSA_HEADER_STD\n" ++
            "#define QSA_KERNEL 31\n" ++
            "#define K31_FAST 0\n" ++
            "using T = bfloat;\n" ++
            "using QT = bfloat;\n" ++
            "using KT = bfloat;\n" ++
            "kernel void v1_attn_qkv_prep31(\n" ++
            "    const device bfloat* q_proj [[buffer(0)]],\n" ++
            "    constant int64_t* q_proj_strides [[buffer(1)]],\n" ++
            "    const device bfloat* k_proj [[buffer(2)]],\n" ++
            "    constant int64_t* k_proj_strides [[buffer(3)]],\n" ++
            "    const device bfloat* v_proj [[buffer(4)]],\n" ++
            "    constant int64_t* v_proj_strides [[buffer(5)]],\n" ++
            "    const device bfloat* qw [[buffer(6)]],\n" ++
            "    constant int64_t* qw_strides [[buffer(7)]],\n" ++
            "    const device bfloat* kw [[buffer(8)]],\n" ++
            "    constant int64_t* kw_strides [[buffer(9)]],\n" ++
            "    const device int* params [[buffer(10)]],\n" ++
            "    device int8_t* q_q [[buffer(11)]],\n" ++
            "    device float* q_s [[buffer(12)]],\n" ++
            "    device bfloat* ok [[buffer(13)]],\n" ++
            "    device bfloat* ov [[buffer(14)]],\n" ++
            "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],\n" ++
            "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],\n" ++
            "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]\n" ++
            ") {{\n" ++
            "{s}\n" ++
            "}}\n",
        .{ v1_qsa_src, v1_qsa_src },
    );
}

// ── 1. L129: Dense Stage-1 SwiGLU + FWHT-256 + INT8 Quant ───────────────────

fn verifyDenseStage1(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    run_abba: bool,
    tracker: *harness.SpeedGateTracker,
) !void {
    const v1_msl = try buildV1DenseStage1Msl(allocator);
    defer allocator.free(v1_msl);
    const v1_pso = try ctx.pipelines.getOrCompileStatic(ctx.dev, .msl, v1_msl, "v1_dense_stage1", .mlx_safe);

    const Shape1 = struct { m: u32, calls: usize };
    const shapes: []const Shape1 = if (run_abba)
        &[_]Shape1{
            .{ .m = 32, .calls = 41 },
            .{ .m = 49, .calls = 40 },
            .{ .m = 512, .calls = 1 },
            .{ .m = 1279, .calls = 40 },
            .{ .m = 17724, .calls = 40 },
        }
    else
        &[_]Shape1{
            .{ .m = 1, .calls = 1 },
            .{ .m = 31, .calls = 1 },
            .{ .m = 32, .calls = 1 },
            .{ .m = 33, .calls = 1 },
            .{ .m = 49, .calls = 1 },
            .{ .m = 512, .calls = 1 },
            .{ .m = 1279, .calls = 1 },
        };

    for (shapes) |sh| {
        try arena.reset();
        const m_i: i32 = @intCast(sh.m);
        const xq = try arena.allocTensor(&.{ m_i, 2048 }, .int8);
        const w_gu = try arena.allocTensor(&.{ 1024, 2048 }, .int8);
        const xs = try arena.allocTensor(&.{ 8, m_i }, .float32);
        const ws_gu = try arena.allocTensor(&.{ 8, 1024 }, .float32);
        fillI8(xq.hostSlice(i8).?, 0xD129_0001 +% sh.m);
        fillI8(w_gu.hostSlice(i8).?, 0xD129_0002 +% sh.m);
        fillPosF32(xs.hostSlice(f32).?, 0xD129_0003 +% sh.m, 0.04);
        fillPosF32(ws_gu.hostSlice(f32).?, 0xD129_0004 +% sh.m, 0.03);

        const aq_v1 = try allocGuardedTensor(arena, &.{ m_i, 512 }, .int8, false);
        const as_v1 = try allocGuardedTensor(arena, &.{ 2, m_i }, .float32, false);
        const aq_v2 = try allocGuardedTensor(arena, &.{ m_i, 512 }, .int8, true);
        const as_v2 = try allocGuardedTensor(arena, &.{ 2, m_i }, .float32, true);

        const xq_shape = [2]i32{ m_i, 2048 };
        const n_tgs: u32 = ((sh.m + 31) / 32) * 2;
        const grid = [3]u32{ n_tgs, 1, 1 };
        const tg = [3]u32{ 256, 1, 1 };

        const runV1 = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, t_xq: qs.Tensor, sh_p: *const [2]i32, t_w: qs.Tensor, t_xs: qs.Tensor, t_ws: qs.Tensor, t_aq: qs.Tensor, t_as: qs.Tensor, g: [3]u32, b: [3]u32) !f64 {
                var cb = try c.beginCommandBuffer(true);
                defer cb.release();
                var enc = try cb.beginComputeConcurrent();
                enc.setPipeline(pso);
                try enc.setTensor(t_xq, 0);
                try enc.setValue([2]i32, sh_p, 1);
                try enc.setTensor(t_w, 2);
                try enc.setTensor(t_xs, 3);
                try enc.setTensor(t_ws, 4);
                try enc.setTensor(t_aq, 5);
                try enc.setTensor(t_as, 6);
                try enc.dispatchThreadgroups(g, b);
                enc.end();
                const tm = try cb.commitAndWait();
                return tm.elapsedMs() * 1000.0;
            }
        }.f;

        const runV2 = struct {
            fn f(c: *qs.Context, t_xq: qs.Tensor, t_w: qs.Tensor, t_xs: qs.Tensor, t_ws: qs.Tensor, t_aq: qs.Tensor, t_as: qs.Tensor) !f64 {
                var cb = try c.beginCommandBuffer(true);
                defer cb.release();
                var enc = try cb.beginComputeConcurrent();
                _ = try nax_int8.encodeMoeDenseStage1SwigluQuantB256(c.dev, &c.pipelines, &enc, .{
                    .xq = t_xq,
                    .w_gu = t_w,
                    .xs = t_xs,
                    .ws_gu = t_ws,
                    .act_q = t_aq,
                    .act_s = t_as,
                });
                enc.end();
                const tm = try cb.commitAndWait();
                return tm.elapsedMs() * 1000.0;
            }
        }.f;

        _ = try runV1(ctx, v1_pso, xq, &xq_shape, w_gu, xs, ws_gu, aq_v1.view, as_v1.view, grid, tg);
        _ = try runV2(ctx, xq, w_gu, xs, ws_gu, aq_v2.view, as_v2.view);

        try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(aq_v1, aq_v2, "L129 dense_stage1 act_q"));
        try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(as_v1, as_v2, "L129 dense_stage1 act_s"));

        if (run_abba) {
            for (0..ABBA_WARMUP) |_| {
                _ = try runV1(ctx, v1_pso, xq, &xq_shape, w_gu, xs, ws_gu, aq_v1.view, as_v1.view, grid, tg);
                _ = try runV2(ctx, xq, w_gu, xs, ws_gu, aq_v2.view, as_v2.view);
            }
            var s_v1: [ABBA_CALLS_PER_ARM]f64 = undefined;
            var s_v2: [ABBA_CALLS_PER_ARM]f64 = undefined;
            var k1: usize = 0;
            var k2: usize = 0;
            for (0..ABBA_ROUNDS) |_| {
                for (0..ABBA_ITERS_PER_ROUND) |_| { s_v1[k1] = try runV1(ctx, v1_pso, xq, &xq_shape, w_gu, xs, ws_gu, aq_v1.view, as_v1.view, grid, tg); k1 += 1; }
                for (0..ABBA_ITERS_PER_ROUND) |_| { s_v2[k2] = try runV2(ctx, xq, w_gu, xs, ws_gu, aq_v2.view, as_v2.view); k2 += 1; }
                for (0..ABBA_ITERS_PER_ROUND) |_| { s_v2[k2] = try runV2(ctx, xq, w_gu, xs, ws_gu, aq_v2.view, as_v2.view); k2 += 1; }
                for (0..ABBA_ITERS_PER_ROUND) |_| { s_v1[k1] = try runV1(ctx, v1_pso, xq, &xq_shape, w_gu, xs, ws_gu, aq_v1.view, as_v1.view, grid, tg); k1 += 1; }
            }
            const m1 = medianUs(&s_v1);
            const m2 = medianUs(&s_v2);
            _ = tracker.recordRow(129, "hint8_moe_dense_stage1_swiglu_quant_b256", "nax_int8_moe_dense_stage1_swiglu_quant_b256_k2048_i512", m1, m2, @floatFromInt(sh.calls));
        }
    }

    // Positive-control mutant kill: flip SwiGLU sign in v2 source -> must mismatch!
    {
        try arena.reset();
        const xq = try arena.allocTensor(&.{ 32, 2048 }, .int8);
        const w_gu = try arena.allocTensor(&.{ 1024, 2048 }, .int8);
        const xs = try arena.allocTensor(&.{ 8, 32 }, .float32);
        const ws_gu = try arena.allocTensor(&.{ 8, 1024 }, .float32);
        fillI8(xq.hostSlice(i8).?, 0xDEAD_1290);
        fillI8(w_gu.hostSlice(i8).?, 0xDEAD_1291);
        fillPosF32(xs.hostSlice(f32).?, 0xDEAD_1292, 0.04);
        fillPosF32(ws_gu.hostSlice(f32).?, 0xDEAD_1293, 0.03);
        const aq_clean = try allocGuardedTensor(arena, &.{ 32, 512 }, .int8, false);
        const as_clean = try allocGuardedTensor(arena, &.{ 2, 32 }, .float32, false);
        const aq_mut = try allocGuardedTensor(arena, &.{ 32, 512 }, .int8, true);
        const as_mut = try allocGuardedTensor(arena, &.{ 2, 32 }, .float32, true);

        const needle = "((g_val / (1.0f + metal::exp(-g_val))) * acc_u[i_])";
        const mut_msl = try std.mem.replaceOwned(u8, allocator, fusion_gen.nax_int8_moe_dense_stage1_swiglu_quant_b256_k2048_i512_metal_msl, needle, "((g_val / (1.0f + metal::exp(g_val))) * acc_u[i_])");
        defer allocator.free(mut_msl);
        try std.testing.expect(!std.mem.eql(u8, mut_msl, fusion_gen.nax_int8_moe_dense_stage1_swiglu_quant_b256_k2048_i512_metal_msl));
        const mut_pso = try ctx.pipelines.getOrCompileStatic(ctx.dev, .msl, mut_msl, fusion_gen.nax_int8_moe_dense_stage1_swiglu_quant_b256_k2048_i512_metal_fn, .mlx_safe);

        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            _ = try nax_int8.encodeMoeDenseStage1SwigluQuantB256(ctx.dev, &ctx.pipelines, &enc, .{
                .xq = xq, .w_gu = w_gu, .xs = xs, .ws_gu = ws_gu, .act_q = aq_clean.view, .act_s = as_clean.view,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            const p = nax_int8.graphs.SwigluRotParams{ .m_rows = 32 };
            enc.setPipeline(mut_pso);
            try enc.setTensor(xq, 0);
            try enc.setTensor(w_gu, 1);
            try enc.setTensor(xs, 2);
            try enc.setTensor(ws_gu, 3);
            try enc.setTensor(aq_mut.view, 4);
            try enc.setTensor(as_mut.view, 5);
            try enc.setValue(nax_int8.graphs.SwigluRotParams, &p, 6);
            try enc.dispatchThreadgroups(.{ 2, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expect(!std.mem.eql(i8, aq_clean.view.hostSlice(i8).?, aq_mut.view.hostSlice(i8).?));
    }
    std.debug.print("[PREFILL-GATE L129 dense_stage1] 0-ULP PASS + mutant killed\n", .{});
}

// ── 2. L215 & L729: Prefill Attention Gate-Mul + FWHT-256 + INT8 Quant ──────

fn verifyAttnGateMulQuant(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    run_abba: bool,
    tracker: *harness.SpeedGateTracker,
) !void {
    for ([_]struct { line: u32, q_stride: u32 }{
        .{ .line = 215, .q_stride = 9856 },
        .{ .line = 729, .q_stride = 8192 },
    }) |cfg| {
        const v1_msl = try buildV1AttnGateMulQuantMsl(allocator, cfg.q_stride);
        defer allocator.free(v1_msl);
        const v1_pso = try ctx.pipelines.getOrCompileStatic(ctx.dev, .msl, v1_msl, "v1_attn_epi4", .mlx_safe);

        const Shape2 = struct { m: u32, calls: usize };
        const shapes: []const Shape2 = if (run_abba)
            (if (cfg.q_stride == 9856)
                &[_]Shape2{
                    .{ .m = 49, .calls = 10 },
                    .{ .m = 1024, .calls = 1 },
                    .{ .m = 1279, .calls = 10 },
                    .{ .m = 17724, .calls = 10 },
                }
            else
                &[_]Shape2{
                    .{ .m = 1024, .calls = 1 },
                })
        else
            &[_]Shape2{
                .{ .m = 1, .calls = 1 },
                .{ .m = 7, .calls = 1 },
                .{ .m = 9, .calls = 1 },
                .{ .m = 49, .calls = 1 },
                .{ .m = 1024, .calls = 1 },
                .{ .m = 1279, .calls = 1 },
            };

        for (shapes) |sh| {
            try arena.reset();
            const m_i: i32 = @intCast(sh.m);
            const attn_out = try arena.allocTensor(&.{ 1, 16, m_i, 256 }, .bfloat16);
            const q_proj = try arena.allocTensor(&.{ m_i, @intCast(cfg.q_stride) }, .bfloat16);
            fillDeterministicBf16(attn_out.hostSlice(u16).?, 0xE215_0001 +% sh.m +% cfg.q_stride, 1.25);
            fillDeterministicBf16(q_proj.hostSlice(u16).?, 0xE215_0002 +% sh.m +% cfg.q_stride, 2.5);

            const xq_v1 = try allocGuardedTensor(arena, &.{ m_i, 4096 }, .int8, false);
            const xs_v1 = try allocGuardedTensor(arena, &.{ 16, m_i }, .float32, false);
            const xq_v2 = try allocGuardedTensor(arena, &.{ m_i, 4096 }, .int8, true);
            const xs_v2 = try allocGuardedTensor(arena, &.{ 16, m_i }, .float32, true);

            const attn_shape = [4]i32{ 1, 16, m_i, 256 };
            const grid = [3]u32{ 16, (sh.m + 7) / 8, 1 };
            const tg = [3]u32{ 256, 1, 1 };

            const runV1 = struct {
                fn f(c: *qs.Context, pso: qs.Pipeline, t_a: qs.Tensor, sh_p: *const [4]i32, t_q: qs.Tensor, t_xq: qs.Tensor, t_xs: qs.Tensor, g: [3]u32, b: [3]u32) !f64 {
                    var cb = try c.beginCommandBuffer(true);
                    defer cb.release();
                    var enc = try cb.beginComputeConcurrent();
                    enc.setPipeline(pso);
                    try enc.setTensor(t_a, 0);
                    try enc.setValue([4]i32, sh_p, 1);
                    try enc.setTensor(t_q, 2);
                    try enc.setTensor(t_xq, 3);
                    try enc.setTensor(t_xs, 4);
                    try enc.dispatchThreadgroups(g, b);
                    enc.end();
                    const tm = try cb.commitAndWait();
                    return tm.elapsedMs() * 1000.0;
                }
            }.f;

            const runV2 = struct {
                fn f(c: *qs.Context, t_a: qs.Tensor, t_q: qs.Tensor, t_xq: qs.Tensor, t_xs: qs.Tensor) !f64 {
                    var cb = try c.beginCommandBuffer(true);
                    defer cb.release();
                    var enc = try cb.beginComputeConcurrent();
                    _ = try qsa.encodeAttnGateMulQuantPrefill(c.dev, &c.pipelines, &enc, .{
                        .attn_out = t_a,
                        .q_proj = t_q,
                        .xq = t_xq,
                        .xs = t_xs,
                    });
                    enc.end();
                    const tm = try cb.commitAndWait();
                    return tm.elapsedMs() * 1000.0;
                }
            }.f;

            _ = try runV1(ctx, v1_pso, attn_out, &attn_shape, q_proj, xq_v1.view, xs_v1.view, grid, tg);
            _ = try runV2(ctx, attn_out, q_proj, xq_v2.view, xs_v2.view);

            try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(xq_v1, xq_v2, "L215/L729 attn_gate_mul_quant xq"));
            try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(xs_v1, xs_v2, "L215/L729 attn_gate_mul_quant xs"));

            if (run_abba) {
                for (0..ABBA_WARMUP) |_| {
                    _ = try runV1(ctx, v1_pso, attn_out, &attn_shape, q_proj, xq_v1.view, xs_v1.view, grid, tg);
                    _ = try runV2(ctx, attn_out, q_proj, xq_v2.view, xs_v2.view);
                }
                var s_v1: [ABBA_CALLS_PER_ARM]f64 = undefined;
                var s_v2: [ABBA_CALLS_PER_ARM]f64 = undefined;
                var k1: usize = 0;
                var k2: usize = 0;
                for (0..ABBA_ROUNDS) |_| {
                    for (0..ABBA_ITERS_PER_ROUND) |_| { s_v1[k1] = try runV1(ctx, v1_pso, attn_out, &attn_shape, q_proj, xq_v1.view, xs_v1.view, grid, tg); k1 += 1; }
                    for (0..ABBA_ITERS_PER_ROUND) |_| { s_v2[k2] = try runV2(ctx, attn_out, q_proj, xq_v2.view, xs_v2.view); k2 += 1; }
                    for (0..ABBA_ITERS_PER_ROUND) |_| { s_v2[k2] = try runV2(ctx, attn_out, q_proj, xq_v2.view, xs_v2.view); k2 += 1; }
                    for (0..ABBA_ITERS_PER_ROUND) |_| { s_v1[k1] = try runV1(ctx, v1_pso, attn_out, &attn_shape, q_proj, xq_v1.view, xs_v1.view, grid, tg); k1 += 1; }
                }
                _ = tracker.recordRow(cfg.line, "tnx_attn_gate_mul_quant_prefill", "qsa_attn_gate_mul_quant_prefill_bf16", medianUs(&s_v1), medianUs(&s_v2), @floatFromInt(sh.calls));
            }
        }
    }
    // Positive-control mutant kill: flip sigmoid sign in L215/L729 v2 source -> must mismatch!
    {
        try arena.reset();
        const attn_out = try arena.allocTensor(&.{ 1, 16, 16, 256 }, .bfloat16);
        const q_proj = try arena.allocTensor(&.{ 16, 9856 }, .bfloat16);
        fillDeterministicBf16(attn_out.hostSlice(u16).?, 0xDEAD_2150, 1.25);
        fillDeterministicBf16(q_proj.hostSlice(u16).?, 0xDEAD_2151, 2.5);
        const xq_clean = try allocGuardedTensor(arena, &.{ 16, 4096 }, .int8, false);
        const xs_clean = try allocGuardedTensor(arena, &.{ 16, 16 }, .float32, false);
        const xq_mut = try allocGuardedTensor(arena, &.{ 16, 4096 }, .int8, true);
        const xs_mut = try allocGuardedTensor(arena, &.{ 16, 16 }, .float32, true);

        const needle = "metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-float(g0[0])))";
        const mut_msl = try std.mem.replaceOwned(u8, allocator, fusion_gen.qsa_attn_gate_mul_quant_prefill_bf16_metal_msl, needle, "metal::fast::divide(1.0f, 1.0f + metal::fast::exp(float(g0[0])))");
        defer allocator.free(mut_msl);
        try std.testing.expect(!std.mem.eql(u8, mut_msl, fusion_gen.qsa_attn_gate_mul_quant_prefill_bf16_metal_msl));
        const mut_pso = try ctx.pipelines.getOrCompileStatic(ctx.dev, .msl, mut_msl, fusion_gen.qsa_attn_gate_mul_quant_prefill_bf16_metal_fn, .mlx_safe);

        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            _ = try qsa.encodeAttnGateMulQuantPrefill(ctx.dev, &ctx.pipelines, &enc, .{
                .attn_out = attn_out, .q_proj = q_proj, .xq = xq_clean.view, .xs = xs_clean.view,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            const p = qsa.graphs.AttnGateMulQuantPrefillParams{ .m_rows = 16, .q_stride = 9856 };
            enc.setPipeline(mut_pso);
            try enc.setTensor(attn_out, 0);
            try enc.setTensor(q_proj, 1);
            try enc.setTensor(xq_mut.view, 2);
            try enc.setTensor(xs_mut.view, 3);
            try enc.setValue(qsa.graphs.AttnGateMulQuantPrefillParams, &p, 4);
            try enc.dispatchThreadgroups(.{ 16, 2, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expect(!std.mem.eql(i8, xq_clean.view.hostSlice(i8).?, xq_mut.view.hostSlice(i8).?));
    }
    std.debug.print("[PREFILL-GATE L215/L729 attn_gate_mul_quant] 0-ULP PASS (Q_STRIDE=9856 & 8192) + mutant killed\n", .{});
}

// ── 3. L267: Prefill Attention Q/K/V Prep + Q INT8 Quant ────────────────────

fn verifyAttnPrefillQkvPrepQuant(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    run_abba: bool,
    tracker: *harness.SpeedGateTracker,
) !void {
    const v1_msl = try buildV1AttnQkvPrepQuantFastMsl(allocator);
    defer allocator.free(v1_msl);
    const v1_pso = try ctx.pipelines.getOrCompileStatic(ctx.dev, .msl, v1_msl, "v1_attn_qkv_prep31", .mlx_safe);

    const Shape3 = struct { s: u32, off: i32, joined: bool, kv_off: u32, calls: usize };
    const shapes: []const Shape3 = if (run_abba)
        &[_]Shape3{
            .{ .s = 1024, .off = 0, .joined = true, .kv_off = 0, .calls = 1 },
            .{ .s = 17724, .off = 0, .joined = true, .kv_off = 0, .calls = 10 },
        }
    else
        &[_]Shape3{
            .{ .s = 1, .off = 0, .joined = false, .kv_off = 0, .calls = 1 },
            .{ .s = 3, .off = 7, .joined = true, .kv_off = 0, .calls = 1 },
            .{ .s = 64, .off = 0, .joined = true, .kv_off = 0, .calls = 1 },
            .{ .s = 65, .off = 512, .joined = true, .kv_off = 512, .calls = 1 },
            .{ .s = 1024, .off = 0, .joined = true, .kv_off = 0, .calls = 1 },
            .{ .s = 1279, .off = 128, .joined = false, .kv_off = 0, .calls = 1 },
        };

    for (shapes) |sh| {
        try arena.reset();
        const s_i: i32 = @intCast(sh.s);
        const q_s1: u32 = if (sh.joined) 9856 else 8192;
        const k_s1: u32 = if (sh.joined) 9856 else 512;
        const v_s1: u32 = if (sh.joined) 9856 else 512;
        const k_col_off: u32 = if (sh.joined) 8192 else 0;
        const v_col_off: u32 = if (sh.joined) 8704 else 0;
        const kv_cap: u32 = sh.kv_off + sh.s + (if (sh.kv_off > 0) @as(u32, 256) else @as(u32, 0));

        const q_proj = try arena.allocTensor(&.{ s_i, @intCast(q_s1) }, .bfloat16);
        const k_proj = if (sh.joined) q_proj else try arena.allocTensor(&.{ s_i, @intCast(k_s1) }, .bfloat16);
        const v_proj = if (sh.joined) q_proj else try arena.allocTensor(&.{ s_i, @intCast(v_s1) }, .bfloat16);
        const q_norm = try arena.allocTensor(&.{256}, .bfloat16);
        const k_norm = try arena.allocTensor(&.{256}, .bfloat16);
        fillDeterministicBf16(q_proj.hostSlice(u16).?, 0x3100_0001 +% sh.s, 1.5);
        if (!sh.joined) {
            fillDeterministicBf16(k_proj.hostSlice(u16).?, 0x3100_0002 +% sh.s, 1.5);
            fillDeterministicBf16(v_proj.hostSlice(u16).?, 0x3100_0003 +% sh.s, 1.5);
        }
        fillDeterministicBf16(q_norm.hostSlice(u16).?, 0x3100_0004 +% sh.s, 0.75);
        fillDeterministicBf16(k_norm.hostSlice(u16).?, 0x3100_0005 +% sh.s, 0.75);

        // V1 expects k_proj / v_proj pointers already advanced by k_col_off / v_col_off
        const v1_k_view = if (sh.joined) try k_proj.advanceBytes(@as(usize, k_col_off) * 2) else k_proj;
        const v1_v_view = if (sh.joined) try v_proj.advanceBytes(@as(usize, v_col_off) * 2) else v_proj;

        const qq_v1 = try allocGuardedTensor(arena, &.{ 1, 16, s_i, 256 }, .int8, false);
        const qs_v1 = try allocGuardedTensor(arena, &.{16 * s_i}, .float32, false);
        const ok_v1 = try allocGuardedTensor(arena, &.{ 1, 2, s_i, 256 }, .bfloat16, false);
        const ov_v1 = try allocGuardedTensor(arena, &.{ 1, 2, s_i, 256 }, .bfloat16, false);

        const qq_v2 = try allocGuardedTensor(arena, &.{ 1, 16, s_i, 256 }, .int8, true);
        const qs_v2 = try allocGuardedTensor(arena, &.{16 * s_i}, .float32, true);
        const ok_v2 = try allocGuardedTensor(arena, &.{ 1, 2, @intCast(kv_cap), 256 }, .bfloat16, true);
        const ov_v2 = try allocGuardedTensor(arena, &.{ 1, 2, @intCast(kv_cap), 256 }, .bfloat16, true);

        const rope_theta: f32 = 10_000_000.0;
        const eps: f32 = 1e-6;
        const params_buf = try arena.allocTensor(&.{8}, .int32);
        const ps = params_buf.hostSlice(i32).?;
        ps[0] = s_i;
        ps[1] = sh.off;
        ps[2] = 64;
        ps[3] = @bitCast(rope_theta);
        ps[4] = @bitCast(eps);
        ps[5] = 16;
        ps[6] = 2;
        ps[7] = 0;

        const q_st = [3]i64{ @as(i64, s_i) * @as(i64, q_s1), @intCast(q_s1), 1 };
        const k_st = [3]i64{ @as(i64, s_i) * @as(i64, k_s1), @intCast(k_s1), 1 };
        const v_st = [3]i64{ @as(i64, s_i) * @as(i64, v_s1), @intCast(v_s1), 1 };
        const w_st = [1]i64{1};
        const total_tgs: u32 = 2 * sh.s + ((sh.s + 1) >> 1);
        const grid = [3]u32{ total_tgs, 1, 1 };
        const tg = [3]u32{ 256, 1, 1 };

        const runV1 = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, tq: qs.Tensor, sq: *const [3]i64, tk: qs.Tensor, sk: *const [3]i64, tv: qs.Tensor, sv: *const [3]i64, tqn: qs.Tensor, tkn: qs.Tensor, sw: *const [1]i64, tp: qs.Tensor, oqq: qs.Tensor, oqs: qs.Tensor, ook: qs.Tensor, oov: qs.Tensor, g: [3]u32, b: [3]u32) !f64 {
                var cb = try c.beginCommandBuffer(true);
                defer cb.release();
                var enc = try cb.beginComputeConcurrent();
                enc.setPipeline(pso);
                try enc.setTensor(tq, 0);
                try enc.setValue([3]i64, sq, 1);
                try enc.setTensor(tk, 2);
                try enc.setValue([3]i64, sk, 3);
                try enc.setTensor(tv, 4);
                try enc.setValue([3]i64, sv, 5);
                try enc.setTensor(tqn, 6);
                try enc.setValue([1]i64, sw, 7);
                try enc.setTensor(tkn, 8);
                try enc.setValue([1]i64, sw, 9);
                try enc.setTensor(tp, 10);
                try enc.setTensor(oqq, 11);
                try enc.setTensor(oqs, 12);
                try enc.setTensor(ook, 13);
                try enc.setTensor(oov, 14);
                try enc.dispatchThreadgroups(g, b);
                enc.end();
                const tm = try cb.commitAndWait();
                return tm.elapsedMs() * 1000.0;
            }
        }.f;

        const runV2 = struct {
            fn f(c: *qs.Context, spec: qsa.AttnPrefillQkvPrepSpec) !f64 {
                var cb = try c.beginCommandBuffer(true);
                defer cb.release();
                var enc = try cb.beginComputeConcurrent();
                _ = try qsa.encodeAttnPrefillQkvPrepQuant(c.dev, &c.pipelines, &enc, spec);
                enc.end();
                const tm = try cb.commitAndWait();
                return tm.elapsedMs() * 1000.0;
            }
        }.f;

        const v2_spec: qsa.AttnPrefillQkvPrepSpec = .{
            .q_proj = q_proj,
            .k_proj = k_proj,
            .v_proj = v_proj,
            .q_norm = q_norm,
            .k_norm = k_norm,
            .q_q = qq_v2.view,
            .q_s = qs_v2.view,
            .ok = ok_v2.view,
            .ov = ov_v2.view,
            .offset = sh.off,
            .rope_theta = rope_theta,
            .eps = eps,
            .k_col_off = k_col_off,
            .v_col_off = v_col_off,
            .kv_write_off = sh.kv_off,
        };

        _ = try runV1(ctx, v1_pso, q_proj, &q_st, v1_k_view, &k_st, v1_v_view, &v_st, q_norm, k_norm, &w_st, params_buf, qq_v1.view, qs_v1.view, ok_v1.view, ov_v1.view, grid, tg);
        _ = try runV2(ctx, v2_spec);

        try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(qq_v1, qq_v2, "L267 qkv_prep_quant q_q"));
        try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(qs_v1, qs_v2, "L267 qkv_prep_quant q_s"));
        if (sh.kv_off == 0) {
            try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(ok_v1, ok_v2, "L267 qkv_prep_quant ok"));
            try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(ov_v1, ov_v2, "L267 qkv_prep_quant ov"));
        } else {
            // Direct KV cache write check: active window [kv_off .. kv_off + s) matches v1 0-ULP,
            // while prefix [0 .. kv_off) and suffix [kv_off + s .. kv_cap) remain untouched sentinel!
            for ([_]struct { a: GuardedTensor, b: GuardedTensor }{
                .{ .a = ok_v1, .b = ok_v2 },
                .{ .a = ov_v1, .b = ov_v2 },
            }) |pair| {
                const a_sl = pair.a.view.hostSlice(u16).?;
                const b_sl = pair.b.view.hostSlice(u16).?;
                for (0..2) |hk| {
                    for (0..kv_cap) |pos| {
                        const dst_row = (hk * kv_cap + pos) * 256;
                        if (pos >= sh.kv_off and pos < sh.kv_off + sh.s) {
                            const src_row = (hk * sh.s + (pos - sh.kv_off)) * 256;
                            try std.testing.expectEqualSlices(u16, a_sl[src_row .. src_row + 256], b_sl[dst_row .. dst_row + 256]);
                        } else {
                            for (b_sl[dst_row .. dst_row + 256]) |val| {
                                try std.testing.expectEqual(harness.SENTINEL_BF16_V2, val);
                            }
                        }
                    }
                }
            }
        }

        if (run_abba) {
            for (0..ABBA_WARMUP) |_| {
                _ = try runV1(ctx, v1_pso, q_proj, &q_st, v1_k_view, &k_st, v1_v_view, &v_st, q_norm, k_norm, &w_st, params_buf, qq_v1.view, qs_v1.view, ok_v1.view, ov_v1.view, grid, tg);
                _ = try runV2(ctx, v2_spec);
            }
            var s_v1: [ABBA_CALLS_PER_ARM]f64 = undefined;
            var s_v2: [ABBA_CALLS_PER_ARM]f64 = undefined;
            var k1: usize = 0;
            var k2: usize = 0;
            for (0..ABBA_ROUNDS) |_| {
                for (0..ABBA_ITERS_PER_ROUND) |_| { s_v1[k1] = try runV1(ctx, v1_pso, q_proj, &q_st, v1_k_view, &k_st, v1_v_view, &v_st, q_norm, k_norm, &w_st, params_buf, qq_v1.view, qs_v1.view, ok_v1.view, ov_v1.view, grid, tg); k1 += 1; }
                for (0..ABBA_ITERS_PER_ROUND) |_| { s_v2[k2] = try runV2(ctx, v2_spec); k2 += 1; }
                for (0..ABBA_ITERS_PER_ROUND) |_| { s_v2[k2] = try runV2(ctx, v2_spec); k2 += 1; }
                for (0..ABBA_ITERS_PER_ROUND) |_| { s_v1[k1] = try runV1(ctx, v1_pso, q_proj, &q_st, v1_k_view, &k_st, v1_v_view, &v_st, q_norm, k_norm, &w_st, params_buf, qq_v1.view, qs_v1.view, ok_v1.view, ov_v1.view, grid, tg); k1 += 1; }
            }
            _ = tracker.recordRow(267, "tnx_attn_prefill_qkv_prep_quant_fast", "qsa_attn_prefill_qkv_prep_quant_bf16", medianUs(&s_v1), medianUs(&s_v2), @floatFromInt(sh.calls));
        }
    }
    // Positive-control mutant kill: perturb qsc in L267 v2 source -> must mismatch!
    {
        try arena.reset();
        const qkvi = try arena.allocTensor(&.{ 16, 9856 }, .bfloat16);
        const qn = try arena.allocTensor(&.{256}, .bfloat16);
        const kn = try arena.allocTensor(&.{256}, .bfloat16);
        fillDeterministicBf16(qkvi.hostSlice(u16).?, 0xDEAD_2670, 1.5);
        fillDeterministicBf16(qn.hostSlice(u16).?, 0xDEAD_2671, 0.75);
        fillDeterministicBf16(kn.hostSlice(u16).?, 0xDEAD_2672, 0.75);
        const qq_clean = try allocGuardedTensor(arena, &.{ 1, 16, 16, 256 }, .int8, false);
        const qs_clean = try allocGuardedTensor(arena, &.{16 * 16}, .float32, false);
        const ok_clean = try allocGuardedTensor(arena, &.{ 1, 2, 16, 256 }, .bfloat16, false);
        const ov_clean = try allocGuardedTensor(arena, &.{ 1, 2, 16, 256 }, .bfloat16, false);
        const qq_mut = try allocGuardedTensor(arena, &.{ 1, 16, 16, 256 }, .int8, true);
        const qs_mut = try allocGuardedTensor(arena, &.{16 * 16}, .float32, true);
        const ok_mut = try allocGuardedTensor(arena, &.{ 1, 2, 16, 256 }, .bfloat16, true);
        const ov_mut = try allocGuardedTensor(arena, &.{ 1, 2, 16, 256 }, .bfloat16, true);

        const needle = "const float qsc = metal::max(amax, 1e-20f) / 127.0f;";
        const mut_msl = try std.mem.replaceOwned(u8, allocator, fusion_gen.qsa_attn_prefill_qkv_prep_quant_bf16_metal_msl, needle, "const float qsc = (metal::max(amax, 1e-20f) + 1.0f) / 127.0f;");
        defer allocator.free(mut_msl);
        try std.testing.expect(!std.mem.eql(u8, mut_msl, fusion_gen.qsa_attn_prefill_qkv_prep_quant_bf16_metal_msl));
        const mut_pso = try ctx.pipelines.getOrCompileStatic(ctx.dev, .msl, mut_msl, fusion_gen.qsa_attn_prefill_qkv_prep_quant_bf16_metal_fn, .mlx_safe);

        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            _ = try qsa.encodeAttnPrefillQkvPrepQuant(ctx.dev, &ctx.pipelines, &enc, .{
                .q_proj = qkvi, .k_proj = qkvi, .v_proj = qkvi, .q_norm = qn, .k_norm = kn,
                .q_q = qq_clean.view, .q_s = qs_clean.view, .ok = ok_clean.view, .ov = ov_clean.view,
                .offset = 0, .rope_theta = 10_000_000.0, .eps = 1e-6, .k_col_off = 8192, .v_col_off = 8704,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            const p = qsa.graphs.AttnPrefillQkvPrepQuantParams{
                .seq_len = 16, .offset = 0, .rope_dims = 64, .rope_theta = 10_000_000.0, .eps = 1e-6,
                .hq = 16, .hk = 2, .q_s1 = 9856, .q_s2 = 1, .k_s1 = 9856, .k_s2 = 1, .k_col_off = 8192,
                .v_s1 = 9856, .v_s2 = 1, .v_col_off = 8704, .kv_cap = 16, .kv_write_off = 0,
            };
            enc.setPipeline(mut_pso);
            try enc.setTensor(qkvi, 0);
            try enc.setTensor(qkvi, 1);
            try enc.setTensor(qkvi, 2);
            try enc.setTensor(qn, 3);
            try enc.setTensor(kn, 4);
            try enc.setTensor(qq_mut.view, 5);
            try enc.setTensor(qs_mut.view, 6);
            try enc.setTensor(ok_mut.view, 7);
            try enc.setTensor(ov_mut.view, 8);
            try enc.setValue(qsa.graphs.AttnPrefillQkvPrepQuantParams, &p, 9);
            try enc.dispatchThreadgroups(.{ 40, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expect(!std.mem.eql(i8, qq_clean.view.hostSlice(i8).?, qq_mut.view.hostSlice(i8).?));
    }
    std.debug.print("[PREFILL-GATE L267 attn_prefill_qkv_prep_quant] 0-ULP PASS (separate + joined qkvi + direct KV write) + mutant killed\n", .{});
}

pub fn runPrefillSharedAttnVerification(run_abba: bool) !void {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    const arena_bytes: usize = if (run_abba) 1024 * 1024 * 1024 else 256 * 1024 * 1024;
    var arena = try ctx.createArena(arena_bytes);
    defer arena.deinit();

    var tracker: harness.SpeedGateTracker = .{};
    try verifyDenseStage1(allocator, &ctx, &arena, run_abba, &tracker);
    try verifyAttnGateMulQuant(allocator, &ctx, &arena, run_abba, &tracker);
    try verifyAttnPrefillQkvPrepQuant(allocator, &ctx, &arena, run_abba, &tracker);

    if (run_abba) {
        try tracker.finish(12, "prefill_shared_attn");
    }
}

test "gpu-prefill-shared-attn-parity: L129 dense_stage1 + L215/L729 attn_gate_mul_quant + L267 attn_prefill_qkv_prep_quant 0-ULP + mutant" {
    try runPrefillSharedAttnVerification(false);
}

test "gpu-prefill-shared-attn-abba: L129 + L215/L729 + L267 0-ULP + paired A/B/B/A" {
    try runPrefillSharedAttnVerification(true);
}
