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
//! kernel mutants, and runs standard speed gating via `gpu_gate_harness.zig`.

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

const v1_hint8_moe_fused_src = @embedFile("v1_hint8_moe_fused_metal");
const v1_epilogue_src = @embedFile("v1_epilogue_metal");
const v1_qsa_src = @embedFile("v1_qsa_metal");
const v1_mpp_src = @embedFile("v1_mpp_metal");

const V1Route = enum { metal };

fn v1ElemsDims(comptime Arg: type) fn (*const qs.op_contract.Facts(Arg), void) qs.op_contract.Error!qs.op_contract.Need(Arg, void) {
    return struct {
        fn run(facts: *const qs.op_contract.Facts(Arg), _: void) qs.op_contract.Error!qs.op_contract.Need(Arg, void) {
            var elems: std.EnumArray(Arg, u64) = std.EnumArray(Arg, u64).initFill(0);
            inline for (std.enums.values(Arg)) |tag| {
                const af = facts.get(tag) orelse return error.InvalidShape;
                var n: u64 = 1;
                for (0..af.ndim) |di| n = try qs.op_contract.checkedMulU64(n, try qs.op_contract.checkedPosDimU32(af.shape[di]));
                elems.set(tag, n);
            }
            return .{ .dims = {}, .elems = elems };
        }
    }.run;
}

const V1DenseStage1Arg = enum { xq, w_gu, xs, ws_gu, act_q, act_s };
const V1_DENSE_STAGE1_CONTRACT: qs.op_contract.OpContract(V1DenseStage1Arg, V1Route, void, void) = .{
    .args = .init(.{
        .xq = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.exact(2), .dtypes = qs.op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .w_gu = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.exact(2), .dtypes = qs.op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .xs = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.exact(2), .dtypes = qs.op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .ws_gu = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.exact(2), .dtypes = qs.op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .act_q = .{ .role = .buffer_wo, .required = true, .rank = qs.op_contract.Rank.exact(2), .dtypes = qs.op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .act_s = .{ .role = .buffer_wo, .required = true, .rank = qs.op_contract.Rank.exact(2), .dtypes = qs.op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{"v1_dense_stage1"} }),
    .dims = v1ElemsDims(V1DenseStage1Arg),
};

const V1AttnEpiArg = enum { attn_out, q_proj, xq, xs };
const V1_ATTN_EPI_CONTRACT: qs.op_contract.OpContract(V1AttnEpiArg, V1Route, void, void) = .{
    .args = .init(.{
        .attn_out = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.exact(4), .dtypes = qs.op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .q_proj = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.exact(2), .dtypes = qs.op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .xq = .{ .role = .buffer_wo, .required = true, .rank = qs.op_contract.Rank.exact(2), .dtypes = qs.op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .xs = .{ .role = .buffer_wo, .required = true, .rank = qs.op_contract.Rank.exact(2), .dtypes = qs.op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{"v1_attn_epi4"} }),
    .dims = v1ElemsDims(V1AttnEpiArg),
};

const V1QkvPrepArg = enum { tq, tk, tv, tqn, tkn, tp, oqq, oqs, ook, oov };
const V1_QKV_PREP_CONTRACT: qs.op_contract.OpContract(V1QkvPrepArg, V1Route, void, void) = .{
    .args = .init(.{
        .tq = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.exact(2), .dtypes = qs.op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .tk = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.exact(2), .dtypes = qs.op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .inner_unit }), .extent = .at_least, .in_place_with = null },
        .tv = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.exact(2), .dtypes = qs.op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .inner_unit }), .extent = .at_least, .in_place_with = null },
        .tqn = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.exact(1), .dtypes = qs.op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .tkn = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.exact(1), .dtypes = qs.op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .tp = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.exact(1), .dtypes = qs.op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .oqq = .{ .role = .buffer_wo, .required = true, .rank = qs.op_contract.Rank.exact(4), .dtypes = qs.op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .oqs = .{ .role = .buffer_wo, .required = true, .rank = qs.op_contract.Rank.exact(1), .dtypes = qs.op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .ook = .{ .role = .buffer_wo, .required = true, .rank = qs.op_contract.Rank.exact(4), .dtypes = qs.op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .oov = .{ .role = .buffer_wo, .required = true, .rank = qs.op_contract.Rank.exact(4), .dtypes = qs.op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{"v1_attn_qkv_prep31"} }),
    .dims = v1ElemsDims(V1QkvPrepArg),
};

/// Shared single-owner column-slice geometry helper (`ArgFacts` + `Tensor`) for joined `[s, row_stride]`
/// 2D views so both runtime launches and CPU host tests exercise the exact same view derivation.
fn sliceJoinedColsFacts(base: qs.op_contract.ArgFacts, col_off: u32, cols: i32) qs.op_contract.ArgFacts {
    var f = base;
    f.byte_offset += @as(usize, col_off) * base.dtype.byteSize();
    f.shape[1] = cols;
    return f;
}

fn sliceJoinedCols(base: qs.Tensor, col_off: u32, cols: i32) !qs.Tensor {
    const f = sliceJoinedColsFacts(base.facts(), col_off, cols);
    var v = try base.advanceBytes(f.byte_offset - base.byteOffset());
    v.shape[1] = f.shape[1];
    return v;
}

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
    gate: *harness.SpeedGate,
) !void {
    const v1_msl = try buildV1DenseStage1Msl(allocator);
    defer allocator.free(v1_msl);
    const v1_pso = try ctx.pipelines.getOrCompileStatic(ctx.dev, .msl, v1_msl, "v1_dense_stage1", try harness.servedMathModeForBaseName("hint8_moe_dense_stage1_swiglu_quant_b256"));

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
            fn f(c: *qs.Context, pso: qs.Pipeline, t_xq: qs.Tensor, sh_p: *const [2]i32, t_w: qs.Tensor, t_xs: qs.Tensor, t_ws: qs.Tensor, t_aq: qs.Tensor, t_as: qs.Tensor, g: [3]u32, b: [3]u32) !void {
                const v1_facts: qs.op_contract.Facts(V1DenseStage1Arg) = .init(.{
                    .xq = t_xq.facts(), .w_gu = t_w.facts(), .xs = t_xs.facts(), .ws_gu = t_ws.facts(), .act_q = t_aq.facts(), .act_s = t_as.facts(),
                });
                const v1_v = try qs.op_contract.validate(&V1_DENSE_STAGE1_CONTRACT, .metal, &v1_facts, {});
                var cb = try c.beginCommandBuffer(false);
                defer cb.release();
                var enc = try cb.beginComputeConcurrent();
                try enc.bindPipeline(v1_v.ticket(), pso);
                try enc.setTensor(t_xq, 0);
                try enc.setValue([2]i32, sh_p, 1);
                try enc.setTensor(t_w, 2);
                try enc.setTensor(t_xs, 3);
                try enc.setTensor(t_ws, 4);
                try enc.setTensor(t_aq, 5);
                try enc.setTensor(t_as, 6);
                try enc.launchThreadgroups(v1_v.ticket(), g, b);
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;

        const runV2 = struct {
            fn f(c: *qs.Context, t_xq: qs.Tensor, t_w: qs.Tensor, t_xs: qs.Tensor, t_ws: qs.Tensor, t_aq: qs.Tensor, t_as: qs.Tensor) !void {
                var cb = try c.beginCommandBuffer(false);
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
                _ = try cb.commitAndWait();
            }
        }.f;

        try runV1(ctx, v1_pso, xq, &xq_shape, w_gu, xs, ws_gu, aq_v1.view, as_v1.view, grid, tg);
        try runV2(ctx, xq, w_gu, xs, ws_gu, aq_v2.view, as_v2.view);

        try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(aq_v1, aq_v2, "L129 dense_stage1 act_q"));
        try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(as_v1, as_v2, "L129 dense_stage1 act_s"));

        if (run_abba) {
            const Ctx = struct {
                ctx: *qs.Context,
                v1_pso: qs.Pipeline,
                xq: qs.Tensor,
                xq_shape: [2]i32,
                w_gu: qs.Tensor,
                xs: qs.Tensor,
                ws_gu: qs.Tensor,
                aq: qs.Tensor,
                as_t: qs.Tensor,
                grid: [3]u32,
                tg: [3]u32,
            };
            var rc: Ctx = .{
                .ctx = ctx,
                .v1_pso = v1_pso,
                .xq = xq,
                .xq_shape = xq_shape,
                .w_gu = w_gu,
                .xs = xs,
                .ws_gu = ws_gu,
                .aq = aq_v2.view,
                .as_t = as_v2.view,
                .grid = grid,
                .tg = tg,
            };
            const encOld = struct {
                fn f(s: *Ctx, enc: *qs.Encoder) anyerror!void {
                    enc.setPipeline(s.v1_pso);
                    try enc.setTensor(s.xq, 0);
                    try enc.setValue([2]i32, &s.xq_shape, 1);
                    try enc.setTensor(s.w_gu, 2);
                    try enc.setTensor(s.xs, 3);
                    try enc.setTensor(s.ws_gu, 4);
                    try enc.setTensor(s.aq, 5);
                    try enc.setTensor(s.as_t, 6);
                    try enc.dispatchThreadgroups(s.grid, s.tg);
                }
            }.f;
            const encNew = struct {
                fn f(s: *Ctx, enc: *qs.Encoder) anyerror!void {
                    _ = try nax_int8.encodeMoeDenseStage1SwigluQuantB256(s.ctx.dev, &s.ctx.pipelines, enc, .{
                        .xq = s.xq,
                        .w_gu = s.w_gu,
                        .xs = s.xs,
                        .ws_gu = s.ws_gu,
                        .act_q = s.aq,
                        .act_s = s.as_t,
                    });
                }
            }.f;
            var label_buf: [96]u8 = undefined;
            const label = std.fmt.bufPrint(&label_buf, "L129 dense_stage1 M={d}", .{sh.m}) catch "L129 dense_stage1";
            const parity = [_]harness.ParityBuffer{ harness.parityBuffer("act_q", aq_v2.view), harness.parityBuffer("act_s", as_v2.view) };
            _ = try harness.runStandardSpeedRow(allocator, gate, ctx, label, &rc, encOld, encNew, &parity, .{});
        }
    }

    // Core-math GPU mutant suite via shared `harness.runGpuMutantSuite` (dual-sentinel positive control + unique-needle check).
    {
        try arena.reset();
        const m_i: i32 = 32;
        const xq = try arena.allocTensor(&.{ m_i, 2048 }, .int8);
        const w_gu = try arena.allocTensor(&.{ 1024, 2048 }, .int8);
        const xs = try arena.allocTensor(&.{ 8, m_i }, .float32);
        const ws_gu = try arena.allocTensor(&.{ 8, 1024 }, .float32);
        fillI8(xq.hostSlice(i8).?, 0xDEAD_1290);
        fillI8(w_gu.hostSlice(i8).?, 0xDEAD_1291);
        fillPosF32(xs.hostSlice(f32).?, 0xDEAD_1292, 0.04);
        fillPosF32(ws_gu.hostSlice(f32).?, 0xDEAD_1293, 0.03);
        const aq_v1 = try allocGuardedTensor(arena, &.{ m_i, 512 }, .int8, false);
        const as_v1 = try allocGuardedTensor(arena, &.{ 2, m_i }, .float32, false);
        const aq_v2 = try allocGuardedTensor(arena, &.{ m_i, 512 }, .int8, true);
        const as_v2 = try allocGuardedTensor(arena, &.{ 2, m_i }, .float32, true);

        const xq_shape = [2]i32{ m_i, 2048 };
        {
            const v1_facts: qs.op_contract.Facts(V1DenseStage1Arg) = .init(.{
                .xq = xq.facts(), .w_gu = w_gu.facts(), .xs = xs.facts(), .ws_gu = ws_gu.facts(), .act_q = aq_v1.view.facts(), .act_s = as_v1.view.facts(),
            });
            const v1_v = try qs.op_contract.validate(&V1_DENSE_STAGE1_CONTRACT, .metal, &v1_facts, {});
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            try enc.bindPipeline(v1_v.ticket(), v1_pso);
            try enc.setTensor(xq, 0);
            try enc.setValue([2]i32, &xq_shape, 1);
            try enc.setTensor(w_gu, 2);
            try enc.setTensor(xs, 3);
            try enc.setTensor(ws_gu, 4);
            try enc.setTensor(aq_v1.view, 5);
            try enc.setTensor(as_v1.view, 6);
            try enc.launchThreadgroups(v1_v.ticket(), .{ 2, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const MutCtx = struct {
            xq: qs.Tensor,
            w_gu: qs.Tensor,
            xs: qs.Tensor,
            ws_gu: qs.Tensor,
            act_q: qs.Tensor,
            act_s: qs.Tensor,
        };
        const dispatchMut = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, mc: MutCtx) !void {
                const m_facts: qs.op_contract.Facts(nax_int8.moe_dense_stage1.DenseStage1Arg) = .init(.{
                    .xq = mc.xq.facts(), .w_gu = mc.w_gu.facts(), .xs = mc.xs.facts(), .ws_gu = mc.ws_gu.facts(), .act_q = mc.act_q.facts(), .act_s = mc.act_s.facts(),
                });
                const m_v = try qs.op_contract.validate(&nax_int8.moe_dense_stage1.DENSE_STAGE1_CONTRACT, .metal, &m_facts, {});
                var cb = try c.beginCommandBuffer(false);
                defer cb.release();
                var enc = try cb.beginComputeConcurrent();
                const p = nax_int8.graphs.SwigluRotParams{ .m_rows = 32 };
                try enc.bindPipeline(m_v.ticket(), pso);
                try enc.setTensor(mc.xq, 0);
                try enc.setTensor(mc.w_gu, 1);
                try enc.setTensor(mc.xs, 2);
                try enc.setTensor(mc.ws_gu, 3);
                try enc.setTensor(mc.act_q, 4);
                try enc.setTensor(mc.act_s, 5);
                try enc.setValue(nax_int8.graphs.SwigluRotParams, &p, 6);
                try enc.launchThreadgroups(m_v.ticket(), .{ 2, 1, 1 }, .{ 256, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;

        const out_pairs = [_]harness.OutputPair{
            .{ .name = "L129.act_q", .v1 = aq_v1, .v2 = aq_v2 },
            .{ .name = "L129.act_s", .v1 = as_v1, .v2 = as_v2 },
        };
        const muts = [_]harness.MutantExpectation{.{
            .patch = .{
                .name = "L129_swiglu_sign",
                .site_class = .sign_or_scale,
                .needle = "((g_val / (1.0f + metal::exp(-g_val))) * acc_u[i_])",
                .replacement = "((g_val / (1.0f + metal::exp(g_val))) * acc_u[i_])",
            },
            .killed_outputs = &.{ .{ .output_idx = 0, .min_kills = 1 }, .{ .output_idx = 1, .min_kills = 1 } },
        }};
        try harness.runGpuMutantSuite(
            MutCtx,
            allocator,
            ctx,
            "L129_dense_stage1",
            fusion_gen.nax_int8_moe_dense_stage1_swiglu_quant_b256_k2048_i512_metal_fn,
            fusion_gen.nax_int8_moe_dense_stage1_swiglu_quant_b256_k2048_i512_metal_msl,
            fusion_gen.nax_int8_moe_dense_stage1_swiglu_quant_b256_k2048_i512_metal_math_mode,
            &out_pairs,
            &muts,
            .{ .xq = xq, .w_gu = w_gu, .xs = xs, .ws_gu = ws_gu, .act_q = aq_v2.view, .act_s = as_v2.view },
            dispatchMut,
        );
    }
    std.debug.print("[PREFILL-GATE L129 dense_stage1] 0-ULP PASS + runGpuMutantSuite killed\n", .{});
}

// ── 2. L215 & L729: Prefill Attention Gate-Mul + FWHT-256 + INT8 Quant ──────

fn verifyAttnGateMulQuant(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    run_abba: bool,
    gate: *harness.SpeedGate,
) !void {
    for ([_]struct { line: u32, q_stride: u32 }{
        .{ .line = 215, .q_stride = 9856 },
        .{ .line = 729, .q_stride = 8192 },
    }) |cfg| {
        const v1_msl = try buildV1AttnGateMulQuantMsl(allocator, cfg.q_stride);
        defer allocator.free(v1_msl);
        const v1_pso = try ctx.pipelines.getOrCompileStatic(ctx.dev, .msl, v1_msl, "v1_attn_epi4", try harness.servedMathModeForBaseName("tnx_attn_gate_mul_quant_prefill"));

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
                fn f(c: *qs.Context, pso: qs.Pipeline, t_a: qs.Tensor, sh_p: *const [4]i32, t_q: qs.Tensor, t_xq: qs.Tensor, t_xs: qs.Tensor, g: [3]u32, b: [3]u32) !void {
                    const v1_facts: qs.op_contract.Facts(V1AttnEpiArg) = .init(.{
                        .attn_out = t_a.facts(), .q_proj = t_q.facts(), .xq = t_xq.facts(), .xs = t_xs.facts(),
                    });
                    const v1_v = try qs.op_contract.validate(&V1_ATTN_EPI_CONTRACT, .metal, &v1_facts, {});
                    var cb = try c.beginCommandBuffer(false);
                    defer cb.release();
                    var enc = try cb.beginComputeConcurrent();
                    try enc.bindPipeline(v1_v.ticket(), pso);
                    try enc.setTensor(t_a, 0);
                    try enc.setValue([4]i32, sh_p, 1);
                    try enc.setTensor(t_q, 2);
                    try enc.setTensor(t_xq, 3);
                    try enc.setTensor(t_xs, 4);
                    try enc.launchThreadgroups(v1_v.ticket(), g, b);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
            }.f;

            const runV2 = struct {
                fn f(c: *qs.Context, t_a: qs.Tensor, t_q: qs.Tensor, t_xq: qs.Tensor, t_xs: qs.Tensor) !void {
                    var cb = try c.beginCommandBuffer(false);
                    defer cb.release();
                    var enc = try cb.beginComputeConcurrent();
                    _ = try qsa.encodeAttnGateMulQuantPrefill(c.dev, &c.pipelines, &enc, .{
                        .attn_out = t_a,
                        .q_proj = t_q,
                        .xq = t_xq,
                        .xs = t_xs,
                    });
                    enc.end();
                    _ = try cb.commitAndWait();
                }
            }.f;

            try runV1(ctx, v1_pso, attn_out, &attn_shape, q_proj, xq_v1.view, xs_v1.view, grid, tg);
            try runV2(ctx, attn_out, q_proj, xq_v2.view, xs_v2.view);

            try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(xq_v1, xq_v2, "L215/L729 attn_gate_mul_quant xq"));
            try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(xs_v1, xs_v2, "L215/L729 attn_gate_mul_quant xs"));

            if (run_abba) {
                const Ctx = struct {
                    ctx: *qs.Context,
                    v1_pso: qs.Pipeline,
                    attn_out: qs.Tensor,
                    attn_shape: [4]i32,
                    q_proj: qs.Tensor,
                    xq: qs.Tensor,
                    xs: qs.Tensor,
                    grid: [3]u32,
                    tg: [3]u32,
                };
                var rc: Ctx = .{
                    .ctx = ctx,
                    .v1_pso = v1_pso,
                    .attn_out = attn_out,
                    .attn_shape = attn_shape,
                    .q_proj = q_proj,
                    .xq = xq_v2.view,
                    .xs = xs_v2.view,
                    .grid = grid,
                    .tg = tg,
                };
                const encOld = struct {
                    fn f(s: *Ctx, enc: *qs.Encoder) anyerror!void {
                        enc.setPipeline(s.v1_pso);
                        try enc.setTensor(s.attn_out, 0);
                        try enc.setValue([4]i32, &s.attn_shape, 1);
                        try enc.setTensor(s.q_proj, 2);
                        try enc.setTensor(s.xq, 3);
                        try enc.setTensor(s.xs, 4);
                        try enc.dispatchThreadgroups(s.grid, s.tg);
                    }
                }.f;
                const encNew = struct {
                    fn f(s: *Ctx, enc: *qs.Encoder) anyerror!void {
                        _ = try qsa.encodeAttnGateMulQuantPrefill(s.ctx.dev, &s.ctx.pipelines, enc, .{
                            .attn_out = s.attn_out,
                            .q_proj = s.q_proj,
                            .xq = s.xq,
                            .xs = s.xs,
                        });
                    }
                }.f;
                var label_buf: [96]u8 = undefined;
                const label = std.fmt.bufPrint(&label_buf, "L{d} attn_gate_mul_quant M={d} qs={d}", .{ cfg.line, sh.m, cfg.q_stride }) catch "attn_gate_mul_quant";
                const parity = [_]harness.ParityBuffer{ harness.parityBuffer("xq", xq_v2.view), harness.parityBuffer("xs", xs_v2.view) };
                _ = try harness.runStandardSpeedRow(allocator, gate, ctx, label, &rc, encOld, encNew, &parity, .{});
            }
        }
    }
    // Core-math GPU mutant suite via shared `harness.runGpuMutantSuite`.
    {
        try arena.reset();
        const v1_msl = try buildV1AttnGateMulQuantMsl(allocator, 9856);
        defer allocator.free(v1_msl);
        const v1_pso = try ctx.pipelines.getOrCompileStatic(ctx.dev, .msl, v1_msl, "v1_attn_epi4", try harness.servedMathModeForBaseName("tnx_attn_gate_mul_quant_prefill"));

        const attn_out = try arena.allocTensor(&.{ 1, 16, 16, 256 }, .bfloat16);
        const q_proj = try arena.allocTensor(&.{ 16, 9856 }, .bfloat16);
        fillDeterministicBf16(attn_out.hostSlice(u16).?, 0xDEAD_2150, 1.25);
        fillDeterministicBf16(q_proj.hostSlice(u16).?, 0xDEAD_2151, 2.5);
        const xq_v1 = try allocGuardedTensor(arena, &.{ 16, 4096 }, .int8, false);
        const xs_v1 = try allocGuardedTensor(arena, &.{ 16, 16 }, .float32, false);
        const xq_v2 = try allocGuardedTensor(arena, &.{ 16, 4096 }, .int8, true);
        const xs_v2 = try allocGuardedTensor(arena, &.{ 16, 16 }, .float32, true);

        const attn_shape = [4]i32{ 1, 16, 16, 256 };
        {
            const v1_facts: qs.op_contract.Facts(V1AttnEpiArg) = .init(.{
                .attn_out = attn_out.facts(), .q_proj = q_proj.facts(), .xq = xq_v1.view.facts(), .xs = xs_v1.view.facts(),
            });
            const v1_v = try qs.op_contract.validate(&V1_ATTN_EPI_CONTRACT, .metal, &v1_facts, {});
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            try enc.bindPipeline(v1_v.ticket(), v1_pso);
            try enc.setTensor(attn_out, 0);
            try enc.setValue([4]i32, &attn_shape, 1);
            try enc.setTensor(q_proj, 2);
            try enc.setTensor(xq_v1.view, 3);
            try enc.setTensor(xs_v1.view, 4);
            try enc.launchThreadgroups(v1_v.ticket(), .{ 16, 2, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const MutCtx = struct {
            attn_out: qs.Tensor,
            q_proj: qs.Tensor,
            xq: qs.Tensor,
            xs: qs.Tensor,
        };
        const dispatchMut = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, mc: MutCtx) !void {
                const m_facts: qs.op_contract.Facts(qsa.attn_prefill_epilogue.AttnGateMulQuantArg) = .init(.{
                    .attn_out = mc.attn_out.facts(), .q_proj = mc.q_proj.facts(), .xq = mc.xq.facts(), .xs = mc.xs.facts(),
                });
                const m_v = try qs.op_contract.validate(&qsa.attn_prefill_epilogue.ATTN_GATE_MUL_QUANT_CONTRACT, .metal, &m_facts, {});
                var cb = try c.beginCommandBuffer(false);
                defer cb.release();
                var enc = try cb.beginComputeConcurrent();
                const p = qsa.graphs.AttnGateMulQuantPrefillParams{ .m_rows = 16, .q_stride = 9856 };
                try enc.bindPipeline(m_v.ticket(), pso);
                try enc.setTensor(mc.attn_out, 0);
                try enc.setTensor(mc.q_proj, 1);
                try enc.setTensor(mc.xq, 2);
                try enc.setTensor(mc.xs, 3);
                try enc.setValue(qsa.graphs.AttnGateMulQuantPrefillParams, &p, 4);
                try enc.launchThreadgroups(m_v.ticket(), .{ 16, 2, 1 }, .{ 256, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;

        const out_pairs = [_]harness.OutputPair{
            .{ .name = "L215.xq", .v1 = xq_v1, .v2 = xq_v2 },
            .{ .name = "L215.xs", .v1 = xs_v1, .v2 = xs_v2 },
        };
        const muts = [_]harness.MutantExpectation{.{
            .patch = .{
                .name = "L215_sigmoid_sign",
                .site_class = .sign_or_scale,
                .needle = "metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-float(g0[0])))",
                .replacement = "metal::fast::divide(1.0f, 1.0f + metal::fast::exp(float(g0[0])))",
            },
            .killed_outputs = &.{ .{ .output_idx = 0, .min_kills = 1 }, .{ .output_idx = 1, .min_kills = 1 } },
        }};
        try harness.runGpuMutantSuite(
            MutCtx,
            allocator,
            ctx,
            "L215_attn_gate_mul_quant",
            fusion_gen.qsa_attn_gate_mul_quant_prefill_bf16_metal_fn,
            fusion_gen.qsa_attn_gate_mul_quant_prefill_bf16_metal_msl,
            fusion_gen.qsa_attn_gate_mul_quant_prefill_bf16_metal_math_mode,
            &out_pairs,
            &muts,
            .{ .attn_out = attn_out, .q_proj = q_proj, .xq = xq_v2.view, .xs = xs_v2.view },
            dispatchMut,
        );
    }
    std.debug.print("[PREFILL-GATE L215/L729 attn_gate_mul_quant] 0-ULP PASS (Q_STRIDE=9856 & 8192) + runGpuMutantSuite killed\n", .{});
}

// ── 3. L267: Prefill Attention Q/K/V Prep + Q INT8 Quant ────────────────────

fn verifyAttnPrefillQkvPrepQuant(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    run_abba: bool,
    gate: *harness.SpeedGate,
) !void {
    const v1_msl = try buildV1AttnQkvPrepQuantFastMsl(allocator);
    defer allocator.free(v1_msl);
    const v1_pso = try ctx.pipelines.getOrCompileStatic(ctx.dev, .msl, v1_msl, "v1_attn_qkv_prep31", try harness.servedMathModeForBaseName("tnx_attn_prefill_qkv_prep_quant_fast"));

    const Shape3 = struct { s: u32, off: i32, joined: bool, kv_off: u32, calls: usize };
    const shapes: []const Shape3 = if (run_abba)
        &[_]Shape3{
            .{ .s = 64, .off = 0, .joined = true, .kv_off = 0, .calls = 1 },
            .{ .s = 17724, .off = 0, .joined = true, .kv_off = 0, .calls = 10 },
        }
    else
        &[_]Shape3{
            .{ .s = 64, .off = 0, .joined = false, .kv_off = 0, .calls = 1 },
            .{ .s = 64, .off = 512, .joined = true, .kv_off = 512, .calls = 1 },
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

        // V1 expects k_proj / v_proj pointers already advanced by k_col_off / v_col_off with
        // logical width 512 (2 KV heads * 256) and row stride 9856 (inner_unit).
        const v1_k_view = if (sh.joined) try sliceJoinedCols(k_proj, k_col_off, 512) else k_proj;
        const v1_v_view = if (sh.joined) try sliceJoinedCols(v_proj, v_col_off, 512) else v_proj;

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
            fn f(c: *qs.Context, pso: qs.Pipeline, tq: qs.Tensor, sq: *const [3]i64, tk: qs.Tensor, sk: *const [3]i64, tv: qs.Tensor, sv: *const [3]i64, tqn: qs.Tensor, tkn: qs.Tensor, sw: *const [1]i64, tp: qs.Tensor, oqq: qs.Tensor, oqs: qs.Tensor, ook: qs.Tensor, oov: qs.Tensor, g: [3]u32, b: [3]u32) !void {
                const v1_facts: qs.op_contract.Facts(V1QkvPrepArg) = .init(.{
                    .tq = tq.facts(), .tk = tk.facts(), .tv = tv.facts(), .tqn = tqn.facts(), .tkn = tkn.facts(),
                    .tp = tp.facts(), .oqq = oqq.facts(), .oqs = oqs.facts(), .ook = ook.facts(), .oov = oov.facts(),
                });
                const v1_v = try qs.op_contract.validate(&V1_QKV_PREP_CONTRACT, .metal, &v1_facts, {});
                var cb = try c.beginCommandBuffer(false);
                defer cb.release();
                var enc = try cb.beginComputeConcurrent();
                try enc.bindPipeline(v1_v.ticket(), pso);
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
                try enc.launchThreadgroups(v1_v.ticket(), g, b);
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;

        const runV2 = struct {
            fn f(c: *qs.Context, spec: qsa.AttnPrefillQkvPrepSpec) !void {
                var cb = try c.beginCommandBuffer(false);
                defer cb.release();
                var enc = try cb.beginComputeConcurrent();
                _ = try qsa.encodeAttnPrefillQkvPrepQuant(c.dev, &c.pipelines, &enc, spec);
                enc.end();
                _ = try cb.commitAndWait();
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

        try runV1(ctx, v1_pso, q_proj, &q_st, v1_k_view, &k_st, v1_v_view, &v_st, q_norm, k_norm, &w_st, params_buf, qq_v1.view, qs_v1.view, ok_v1.view, ov_v1.view, grid, tg);
        try runV2(ctx, v2_spec);

        try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(qq_v1, qq_v2, "L267 qkv_prep_quant q_q"));
        try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(qs_v1, qs_v2, "L267 qkv_prep_quant q_s"));
        if (sh.kv_off == 0) {
            try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(ok_v1, ok_v2, "L267 qkv_prep_quant ok"));
            try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(ov_v1, ov_v2, "L267 qkv_prep_quant ov"));
        } else {
            // Direct KV cache write check: active window [kv_off .. kv_off + s) matches v1 0-ULP,
            // prefix [0 .. kv_off) and suffix [kv_off + s .. kv_cap) remain untouched sentinel,
            // AND both v1/v2 guard tails remain untouched!
            for ([_]struct { a: GuardedTensor, b: GuardedTensor, label: []const u8 }{
                .{ .a = ok_v1, .b = ok_v2, .label = "L267 kv_off ok" },
                .{ .a = ov_v1, .b = ov_v2, .label = "L267 kv_off ov" },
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
                // Check guard tails beyond logical elements on both v1 and v2 guarded buffers.
                for (pair.a.raw.hostSlice(u16).?[pair.a.elems..]) |val| {
                    try std.testing.expectEqual(harness.SENTINEL_BF16_V1, val);
                }
                for (pair.b.raw.hostSlice(u16).?[pair.b.elems..]) |val| {
                    try std.testing.expectEqual(harness.SENTINEL_BF16_V2, val);
                }
            }
        }

        if (run_abba) {
            const Ctx = struct {
                ctx: *qs.Context,
                v1_pso: qs.Pipeline,
                q_proj: qs.Tensor,
                q_st: [3]i64,
                v1_k_view: qs.Tensor,
                k_st: [3]i64,
                v1_v_view: qs.Tensor,
                v_st: [3]i64,
                q_norm: qs.Tensor,
                k_norm: qs.Tensor,
                w_st: [1]i64,
                params_buf: qs.Tensor,
                qq: qs.Tensor,
                qs_t: qs.Tensor,
                ok: qs.Tensor,
                ov: qs.Tensor,
                grid: [3]u32,
                tg: [3]u32,
                v2_spec: qsa.AttnPrefillQkvPrepSpec,
            };
            var rc: Ctx = .{
                .ctx = ctx,
                .v1_pso = v1_pso,
                .q_proj = q_proj,
                .q_st = q_st,
                .v1_k_view = v1_k_view,
                .k_st = k_st,
                .v1_v_view = v1_v_view,
                .v_st = v_st,
                .q_norm = q_norm,
                .k_norm = k_norm,
                .w_st = w_st,
                .params_buf = params_buf,
                .qq = qq_v2.view,
                .qs_t = qs_v2.view,
                .ok = ok_v2.view,
                .ov = ov_v2.view,
                .grid = grid,
                .tg = tg,
                .v2_spec = v2_spec,
            };
            const encOld = struct {
                fn f(s: *Ctx, enc: *qs.Encoder) anyerror!void {
                    enc.setPipeline(s.v1_pso);
                    try enc.setTensor(s.q_proj, 0);
                    try enc.setValue([3]i64, &s.q_st, 1);
                    try enc.setTensor(s.v1_k_view, 2);
                    try enc.setValue([3]i64, &s.k_st, 3);
                    try enc.setTensor(s.v1_v_view, 4);
                    try enc.setValue([3]i64, &s.v_st, 5);
                    try enc.setTensor(s.q_norm, 6);
                    try enc.setValue([1]i64, &s.w_st, 7);
                    try enc.setTensor(s.k_norm, 8);
                    try enc.setValue([1]i64, &s.w_st, 9);
                    try enc.setTensor(s.params_buf, 10);
                    try enc.setTensor(s.qq, 11);
                    try enc.setTensor(s.qs_t, 12);
                    try enc.setTensor(s.ok, 13);
                    try enc.setTensor(s.ov, 14);
                    try enc.dispatchThreadgroups(s.grid, s.tg);
                }
            }.f;
            const encNew = struct {
                fn f(s: *Ctx, enc: *qs.Encoder) anyerror!void {
                    _ = try qsa.encodeAttnPrefillQkvPrepQuant(s.ctx.dev, &s.ctx.pipelines, enc, s.v2_spec);
                }
            }.f;
            var label_buf: [96]u8 = undefined;
            const label = std.fmt.bufPrint(&label_buf, "L267 qkv_prep_quant S={d}", .{sh.s}) catch "L267 qkv_prep_quant";
            const parity = [_]harness.ParityBuffer{
                harness.parityBuffer("q_q", qq_v2.view),
                harness.parityBuffer("q_s", qs_v2.view),
                harness.parityBuffer("ok", ok_v2.view),
                harness.parityBuffer("ov", ov_v2.view),
            };
            _ = try harness.runStandardSpeedRow(allocator, gate, ctx, label, &rc, encOld, encNew, &parity, .{});
        }
    }
    // Core-math GPU mutant suite via shared `harness.runGpuMutantSuite` covering BOTH Q path and K path (served S=64).
    {
        try arena.reset();
        const s_m: i32 = 64;
        const qkvi = try arena.allocTensor(&.{ s_m, 9856 }, .bfloat16);
        const qn = try arena.allocTensor(&.{256}, .bfloat16);
        const kn = try arena.allocTensor(&.{256}, .bfloat16);
        fillDeterministicBf16(qkvi.hostSlice(u16).?, 0xDEAD_2670, 1.5);
        fillDeterministicBf16(qn.hostSlice(u16).?, 0xDEAD_2671, 0.75);
        fillDeterministicBf16(kn.hostSlice(u16).?, 0xDEAD_2672, 0.75);
        const qq_v1 = try allocGuardedTensor(arena, &.{ 1, 16, s_m, 256 }, .int8, false);
        const qs_v1 = try allocGuardedTensor(arena, &.{16 * s_m}, .float32, false);
        const ok_v1 = try allocGuardedTensor(arena, &.{ 1, 2, s_m, 256 }, .bfloat16, false);
        const ov_v1 = try allocGuardedTensor(arena, &.{ 1, 2, s_m, 256 }, .bfloat16, false);
        const qq_v2 = try allocGuardedTensor(arena, &.{ 1, 16, s_m, 256 }, .int8, true);
        const qs_v2 = try allocGuardedTensor(arena, &.{16 * s_m}, .float32, true);
        const ok_v2 = try allocGuardedTensor(arena, &.{ 1, 2, s_m, 256 }, .bfloat16, true);
        const ov_v2 = try allocGuardedTensor(arena, &.{ 1, 2, s_m, 256 }, .bfloat16, true);

        const v1_k_view = try sliceJoinedCols(qkvi, 8192, 512);
        const v1_v_view = try sliceJoinedCols(qkvi, 8704, 512);
        const rope_theta: f32 = 10_000_000.0;
        const eps: f32 = 1e-6;
        const params_buf = try arena.allocTensor(&.{8}, .int32);
        const ps = params_buf.hostSlice(i32).?;
        ps[0] = s_m;
        ps[1] = 0;
        ps[2] = 64;
        ps[3] = @bitCast(rope_theta);
        ps[4] = @bitCast(eps);
        ps[5] = 16;
        ps[6] = 2;
        ps[7] = 0;
        const q_st = [3]i64{ @as(i64, s_m) * 9856, 9856, 1 };
        const w_st = [1]i64{1};
        const total_tgs: u32 = 2 * 64 + 32;
        {
            const v1_facts: qs.op_contract.Facts(V1QkvPrepArg) = .init(.{
                .tq = qkvi.facts(), .tk = v1_k_view.facts(), .tv = v1_v_view.facts(), .tqn = qn.facts(), .tkn = kn.facts(),
                .tp = params_buf.facts(), .oqq = qq_v1.view.facts(), .oqs = qs_v1.view.facts(), .ook = ok_v1.view.facts(), .oov = ov_v1.view.facts(),
            });
            const v1_v = try qs.op_contract.validate(&V1_QKV_PREP_CONTRACT, .metal, &v1_facts, {});
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            try enc.bindPipeline(v1_v.ticket(), v1_pso);
            try enc.setTensor(qkvi, 0);
            try enc.setValue([3]i64, &q_st, 1);
            try enc.setTensor(v1_k_view, 2);
            try enc.setValue([3]i64, &q_st, 3);
            try enc.setTensor(v1_v_view, 4);
            try enc.setValue([3]i64, &q_st, 5);
            try enc.setTensor(qn, 6);
            try enc.setValue([1]i64, &w_st, 7);
            try enc.setTensor(kn, 8);
            try enc.setValue([1]i64, &w_st, 9);
            try enc.setTensor(params_buf, 10);
            try enc.setTensor(qq_v1.view, 11);
            try enc.setTensor(qs_v1.view, 12);
            try enc.setTensor(ok_v1.view, 13);
            try enc.setTensor(ov_v1.view, 14);
            try enc.launchThreadgroups(v1_v.ticket(), .{ total_tgs, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const MutCtx = struct {
            qkvi: qs.Tensor,
            qn: qs.Tensor,
            kn: qs.Tensor,
            qq: qs.Tensor,
            qs_t: qs.Tensor,
            ok: qs.Tensor,
            ov: qs.Tensor,
        };
        const dispatchMut = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, mc: MutCtx) !void {
                const m_facts: qs.op_contract.Facts(qsa.attn_prefill_qkv_prep.AttnPrefillQkvPrepArg) = .init(.{
                    .q_proj = mc.qkvi.facts(), .k_proj = mc.qkvi.facts(), .v_proj = mc.qkvi.facts(),
                    .q_norm = mc.qn.facts(), .k_norm = mc.kn.facts(),
                    .q_q = mc.qq.facts(), .q_s = mc.qs_t.facts(), .ok = mc.ok.facts(), .ov = mc.ov.facts(),
                });
                const m_v = try qs.op_contract.validate(&qsa.attn_prefill_qkv_prep.ATTN_PREFILL_QKV_PREP_CONTRACT, .metal, &m_facts, .{
                    .k_col_off = 8192, .v_col_off = 8704, .kv_write_off = 0,
                });
                var cb = try c.beginCommandBuffer(false);
                defer cb.release();
                var enc = try cb.beginComputeConcurrent();
                const p = qsa.graphs.AttnPrefillQkvPrepQuantParams{
                    .seq_len = 64, .offset = 0, .rope_dims = 64, .rope_theta = 10_000_000.0, .eps = 1e-6,
                    .hq = 16, .hk = 2, .q_s1 = 9856, .q_s2 = 1, .k_s1 = 9856, .k_s2 = 1, .k_col_off = 8192,
                    .v_s1 = 9856, .v_s2 = 1, .v_col_off = 8704, .kv_cap = 64, .kv_write_off = 0,
                };
                try enc.bindPipeline(m_v.ticket(), pso);
                try enc.setTensor(mc.qkvi, 0);
                try enc.setTensor(mc.qkvi, 1);
                try enc.setTensor(mc.qkvi, 2);
                try enc.setTensor(mc.qn, 3);
                try enc.setTensor(mc.kn, 4);
                try enc.setTensor(mc.qq, 5);
                try enc.setTensor(mc.qs_t, 6);
                try enc.setTensor(mc.ok, 7);
                try enc.setTensor(mc.ov, 8);
                try enc.setValue(qsa.graphs.AttnPrefillQkvPrepQuantParams, &p, 9);
                try enc.launchThreadgroups(m_v.ticket(), .{ total_tgs, 1, 1 }, .{ 256, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;

        const out_pairs = [_]harness.OutputPair{
            .{ .name = "L267.q_q", .v1 = qq_v1, .v2 = qq_v2 },
            .{ .name = "L267.q_s", .v1 = qs_v1, .v2 = qs_v2 },
            .{ .name = "L267.ok", .v1 = ok_v1, .v2 = ok_v2 },
            .{ .name = "L267.ov", .v1 = ov_v1, .v2 = ov_v2 },
        };
        const muts = [_]harness.MutantExpectation{
            .{
                .patch = .{
                    .name = "L267_q_scale_perturb",
                    .site_class = .quantization,
                    .needle = "const float qsc = metal::max(amax, 1e-20f) / 127.0f;",
                    .replacement = "const float qsc = (metal::max(amax, 1e-20f) + 1.0f) / 127.0f;",
                },
                .killed_outputs = &.{ .{ .output_idx = 0, .min_kills = 1 }, .{ .output_idx = 1, .min_kills = 1 } },
            },
            .{
                .patch = .{
                    .name = "L267_k_norm_scale_2x",
                    .site_class = .sign_or_scale,
                    .needle = "float(bfloat(wv0[0] * bfloat(xlo.x * inv))),",
                    .replacement = "float(bfloat(wv0[0] * bfloat(xlo.x * inv * 2.0f))),",
                },
                .killed_outputs = &.{.{ .output_idx = 2, .min_kills = 1 }},
            },
        };
        try harness.runGpuMutantSuite(
            MutCtx,
            allocator,
            ctx,
            "L267_attn_prefill_qkv_prep_quant",
            fusion_gen.qsa_attn_prefill_qkv_prep_quant_bf16_metal_fn,
            fusion_gen.qsa_attn_prefill_qkv_prep_quant_bf16_metal_msl,
            fusion_gen.qsa_attn_prefill_qkv_prep_quant_bf16_metal_math_mode,
            &out_pairs,
            &muts,
            .{ .qkvi = qkvi, .qn = qn, .kn = kn, .qq = qq_v2.view, .qs_t = qs_v2.view, .ok = ok_v2.view, .ov = ov_v2.view },
            dispatchMut,
        );
    }
    std.debug.print("[PREFILL-GATE L267 attn_prefill_qkv_prep_quant] 0-ULP PASS (separate + joined qkvi + direct KV write) + runGpuMutantSuite Q+K killed\n", .{});
}

pub fn runPrefillSharedAttnVerification(run_abba: bool) !void {
    if (run_abba) try harness.initSpeedGate();
    var speed_done = !run_abba;
    defer if (!speed_done) harness.unwindSpeedGate();

    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    const arena_bytes: usize = if (run_abba) 1024 * 1024 * 1024 else 256 * 1024 * 1024;
    var arena = try ctx.createArena(arena_bytes);
    defer arena.deinit();

    var gate: harness.SpeedGate = .{};
    try verifyDenseStage1(allocator, &ctx, &arena, run_abba, &gate);
    try verifyAttnGateMulQuant(allocator, &ctx, &arena, run_abba, &gate);
    try verifyAttnPrefillQkvPrepQuant(allocator, &ctx, &arena, run_abba, &gate);

    if (run_abba) {
        try gate.finish(12, "prefill_shared_attn");
        try harness.doneSpeedGate();
        speed_done = true;
    }
}

test "gpu-prefill-shared-attn-parity: L129 dense_stage1 + L215/L729 attn_gate_mul_quant + L267 attn_prefill_qkv_prep_quant 0-ULP + mutant" {
    try runPrefillSharedAttnVerification(false);
}

test "gpu-prefill-shared-attn-abba: L129 + L215/L729 + L267 0-ULP + paired A/B/B/A" {
    try runPrefillSharedAttnVerification(true);
}

test "host: v1 reference contracts match MSL signatures, tickets, and joined arena layout" {
    const alloc = std.testing.allocator;

    // 1. V1_DENSE_STAGE1_CONTRACT vs generated MSL + simulated single-arena facts.
    const ds1_msl = try buildV1DenseStage1Msl(alloc);
    defer alloc.free(ds1_msl);
    try harness.expectMslBufferSlots(ds1_msl, "v1_dense_stage1", &.{
        .{ .slot = 0, .const_ro = true, .metal_type = "int8_t" },
        .{ .slot = 2, .const_ro = true, .metal_type = "int8_t" },
        .{ .slot = 3, .const_ro = true, .metal_type = "float" },
        .{ .slot = 4, .const_ro = true, .metal_type = "float" },
        .{ .slot = 5, .const_ro = false, .metal_type = "int8_t" },
        .{ .slot = 6, .const_ro = false, .metal_type = "float" },
    });
    {
        var a: harness.HostArena = .{};
        const facts: qs.op_contract.Facts(V1DenseStage1Arg) = .init(.{
            .xq = a.allocFacts(&.{ 64, 2048 }, .int8),
            .w_gu = a.allocFacts(&.{ 1024, 2048 }, .int8),
            .xs = a.allocFacts(&.{ 64, 8 }, .float32),
            .ws_gu = a.allocFacts(&.{ 8, 1024 }, .float32),
            .act_q = a.allocFacts(&.{ 64, 512 }, .int8),
            .act_s = a.allocFacts(&.{ 64, 2 }, .float32),
        });
        const v = try qs.op_contract.validate(&V1_DENSE_STAGE1_CONTRACT, .metal, &facts, {});
        try qs.op_contract.checkBind(v.ticket(), qs.op_contract.kernelId("v1_dense_stage1"));
        try std.testing.expectError(error.UnvalidatedDispatch, qs.op_contract.checkBind(v.ticket(), qs.op_contract.kernelId("v1_attn_epi4")));
    }

    // 2. V1_ATTN_EPI_CONTRACT vs generated MSL + simulated single-arena facts.
    const epi_msl = try buildV1AttnGateMulQuantMsl(alloc, 9856);
    defer alloc.free(epi_msl);
    try harness.expectMslBufferSlots(epi_msl, "v1_attn_epi4", &.{
        .{ .slot = 0, .const_ro = true, .metal_type = "bfloat" },
        .{ .slot = 2, .const_ro = true, .metal_type = "bfloat" },
        .{ .slot = 3, .const_ro = false, .metal_type = "int8_t" },
        .{ .slot = 4, .const_ro = false, .metal_type = "float" },
    });
    {
        var a: harness.HostArena = .{};
        const facts: qs.op_contract.Facts(V1AttnEpiArg) = .init(.{
            .attn_out = a.allocFacts(&.{ 1, 16, 64, 256 }, .bfloat16),
            .q_proj = a.allocFacts(&.{ 64, 9856 }, .bfloat16),
            .xq = a.allocFacts(&.{ 64, 4096 }, .int8),
            .xs = a.allocFacts(&.{ 64, 16 }, .float32),
        });
        const v = try qs.op_contract.validate(&V1_ATTN_EPI_CONTRACT, .metal, &facts, {});
        try qs.op_contract.checkBind(v.ticket(), qs.op_contract.kernelId("v1_attn_epi4"));
    }

    // 3. V1_QKV_PREP_CONTRACT vs generated MSL + joined QKVI single-arena layout + overlap negative.
    const qkv_msl = try buildV1AttnQkvPrepQuantFastMsl(alloc);
    defer alloc.free(qkv_msl);
    try harness.expectMslBufferSlots(qkv_msl, "v1_attn_qkv_prep31", &.{
        .{ .slot = 0, .const_ro = true, .metal_type = "bfloat" },
        .{ .slot = 2, .const_ro = true, .metal_type = "bfloat" },
        .{ .slot = 4, .const_ro = true, .metal_type = "bfloat" },
        .{ .slot = 6, .const_ro = true, .metal_type = "bfloat" },
        .{ .slot = 8, .const_ro = true, .metal_type = "bfloat" },
        .{ .slot = 10, .const_ro = true, .metal_type = "int" },
        .{ .slot = 11, .const_ro = false, .metal_type = "int8_t" },
        .{ .slot = 12, .const_ro = false, .metal_type = "float" },
        .{ .slot = 13, .const_ro = false, .metal_type = "bfloat" },
        .{ .slot = 14, .const_ro = false, .metal_type = "bfloat" },
    });
    {
        var a: harness.HostArena = .{};
        const q_proj = a.allocFacts(&.{ 64, 9856 }, .bfloat16);
        const k_view = sliceJoinedColsFacts(q_proj, 8192, 512);
        const v_view = sliceJoinedColsFacts(q_proj, 8704, 512);
        const q_norm = a.allocFacts(&.{256}, .bfloat16);
        const k_norm = a.allocFacts(&.{256}, .bfloat16);
        const qq = a.allocFacts(&.{ 1, 16, 64, 256 }, .int8);
        const qs_t = a.allocFacts(&.{16 * 64}, .float32);
        const ok = a.allocFacts(&.{ 1, 2, 64, 256 }, .bfloat16);
        const ov = a.allocFacts(&.{ 1, 2, 64, 256 }, .bfloat16);
        const params_f = a.allocFacts(&.{8}, .int32);
        const good: qs.op_contract.Facts(V1QkvPrepArg) = .init(.{
            .tq = q_proj, .tk = k_view, .tv = v_view, .tqn = q_norm, .tkn = k_norm,
            .tp = params_f, .oqq = qq, .oqs = qs_t, .ook = ok, .oov = ov,
        });
        const v = try qs.op_contract.validate(&V1_QKV_PREP_CONTRACT, .metal, &good, {});
        try qs.op_contract.checkBind(v.ticket(), qs.op_contract.kernelId("v1_attn_qkv_prep31"));

        // Negative: WO buffer overlapping RO v1_k_view's actual span MUST still be refused.
        var bad = good;
        var bad_qq = qq;
        bad_qq.byte_offset = k_view.byte_offset + 512;
        bad.set(.oqq, bad_qq);
        try std.testing.expectError(error.InvalidShape, qs.op_contract.validate(&V1_QKV_PREP_CONTRACT, .metal, &bad, {}));
    }
}
