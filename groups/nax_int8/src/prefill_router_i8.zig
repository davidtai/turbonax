// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for composable prefill INT8 MoE router kernels:
//!   1. `tnx_moe_router_topk_gate_prefill_i8` (`L132`, MODE 35, `K=2048, E=256, NK=8, BM=32, NSG=8`)
//!   2. `tnx_moe_router_splitn_gemm_i8` (`L300` `SPLIT_K=4` / `L751` `SPLIT_K=1`, MODE 51)
//!   3. `tnx_moe_router_splitn_softmax_i8` (`L301` `SPLIT_K=4` / `L752` `SPLIT_K=1`, MODE 52)
//!
//! ## Ordering & unwritten-slot contracts
//! All three encoders run on a caller-owned single-CommandBuffer `qs.Encoder`. Whenever any input
//! tensor (`xq`, `xs`, `wr_q`, `wr_s`, `wsg_rot`, `logits`) was produced earlier in the same
//! compute encoder, the caller MUST issue `enc.memoryBarrierBuffers()` before calling the encoder,
//! and again before any downstream kernel reads its outputs:
//!   - Split-N two-stage path (`16 <= M <= 256` for `SPLIT_K=4`, `16 <= M <= 1024` for `SPLIT_K=1`):
//!     `encodeMoeRouterSplitNGemmI8` (MODE 51) -> `enc.memoryBarrierBuffers()` ->
//!     `encodeMoeRouterSplitNSoftmaxI8` (MODE 52) with the exact same `split_k`, `M`, and `logits`.
//!   - Single-stage fused path (`L132`, `1 <= M <= 65536`): `encodeMoeRouterTopkGatePrefillI8`
//!     requires a barrier after any producer of `xq`/`xs` and before downstream routing consumes
//!     `inds`/`scores`/`sg_logit`.
//!
//! Unwritten logical slots: NONE. All three kernels overwrite every logical element of their
//! output tensors (`inds`, `scores`, `sg_logit`, `logits`).

const std = @import("std");
const qs = @import("quicksilver");
const op_contract = qs.op_contract;
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const dispatch = @import("dispatch.zig");

pub const K_DIM: u32 = graphs.SUPPORTED_K_OUT;
pub const E_DIM: u32 = graphs.SUPPORTED_EXPERTS;
pub const TOPK: u32 = graphs.PREFILL_ROUTER_TOPK;
pub const FG: u32 = graphs.PREFILL_ROUTER_FG;
pub const KG: u32 = K_DIM / FG;
pub const BM: u32 = graphs.PREFILL_ROUTER_BM;
pub const SPLITN_BN: u32 = graphs.PREFILL_ROUTER_SPLITN_BN;
pub const SPLITN_MIN_M: u32 = 16;
pub const SPLITN_MAX_M: u32 = graphs.PREFILL_ROUTER_SPLITN_MAX_M;
pub const SPLITK4_MAX_M: u32 = 256;
pub const PREFILL_MAX_M: u32 = 65536;

fn bufSlot(comptime root: anytype, comptime name: []const u8) u32 {
    const abi = comptime blk: {
        @setEvalBranchQuota(200_000);
        break :blk fusion.params.deriveRootAbiLayout(root, .metal);
    };
    inline for (abi.buffers) |b| {
        if (std.mem.eql(u8, b.name, name)) return b.index;
    }
    @compileError("missing ABI buffer operand: " ++ name);
}

fn paramsSlot(comptime root: anytype) u32 {
    const abi = comptime blk: {
        @setEvalBranchQuota(200_000);
        break :blk fusion.params.deriveRootAbiLayout(root, .metal);
    };
    return abi.params_buffer_index;
}

fn graphNameFromBundle(bundle: qs.KernelBundle) []const u8 {
    const raw: []const u8 = bundle.fn_name_z;
    return if (std.mem.startsWith(u8, raw, "qs_fus__")) raw[8..] else if (std.mem.startsWith(u8, raw, "qs_")) raw[3..] else raw;
}

// ── 1. `L132`: `tnx_moe_router_topk_gate_prefill_i8` (MODE 35) ──────────────

pub const PrefillRouterI8Spec = struct {
    /// `[M, 2048]` int8, 16-byte aligned (`uint4` vector loads).
    xq: qs.Tensor,
    /// `[8, M]` f32.
    xs: qs.Tensor,
    /// `[256, 2048]` int8.
    wr_q: qs.Tensor,
    /// `[8, 256]` f32, 16-byte aligned (`float4` vector loads).
    wr_s: qs.Tensor,
    /// `[2048]` f32, 16-byte aligned (`float4` vector loads).
    wsg_rot: qs.Tensor,
    /// `[M * 8]` u32.
    inds: qs.Tensor,
    /// `[M, 8]` bf16.
    scores: qs.Tensor,
    /// `[M]` bf16.
    sg_logit: qs.Tensor,
};

pub const PrefillRouterI8Arg = enum(u8) { xq, xs, wr_q, wr_s, wsg_rot, inds, scores, sg_logit };

pub const PrefillRouterDims = struct {
    m_rows: u32,
};

fn validatePrefillRouterI8Dims(
    facts: *const op_contract.Facts(PrefillRouterI8Arg),
    _: void,
) op_contract.Error!op_contract.Need(PrefillRouterI8Arg, PrefillRouterDims) {
    const xqf = facts.get(.xq) orelse return error.InvalidShape;
    const xsf = facts.get(.xs) orelse return error.InvalidShape;
    const wrqf = facts.get(.wr_q) orelse return error.InvalidShape;
    const wrsf = facts.get(.wr_s) orelse return error.InvalidShape;
    const wsgf = facts.get(.wsg_rot) orelse return error.InvalidShape;
    const indf = facts.get(.inds) orelse return error.InvalidShape;
    const scf = facts.get(.scores) orelse return error.InvalidShape;
    const sgf = facts.get(.sg_logit) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xqf.shape[0]);
    if (m > PREFILL_MAX_M) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(xqf.shape[1]) != K_DIM) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(xqf, 16) or
        !op_contract.isByteOffsetAligned(wrsf, 16) or
        !op_contract.isByteOffsetAligned(wsgf, 16))
        return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(xsf.shape[0]) != KG or
        try op_contract.checkedPosDimU32(xsf.shape[1]) != m) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(wrqf.shape[0]) != E_DIM or
        try op_contract.checkedPosDimU32(wrqf.shape[1]) != K_DIM) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(wrsf.shape[0]) != KG or
        try op_contract.checkedPosDimU32(wrsf.shape[1]) != E_DIM) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(wsgf.shape[0]) != K_DIM) return error.InvalidShape;
    const m_topk = std.math.mul(u32, m, TOPK) catch return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(indf.shape[0]) != m_topk) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(scf.shape[0]) != m or
        try op_contract.checkedPosDimU32(scf.shape[1]) != TOPK) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(sgf.shape[0]) != m) return error.InvalidShape;

    return .{
        .dims = .{ .m_rows = m },
        .elems = .init(.{
            .xq = @as(usize, m) * @as(usize, K_DIM),
            .xs = @as(usize, KG) * @as(usize, m),
            .wr_q = @as(usize, E_DIM) * @as(usize, K_DIM),
            .wr_s = @as(usize, KG) * @as(usize, E_DIM),
            .wsg_rot = @as(usize, K_DIM),
            .inds = @as(usize, m_topk),
            .scores = @as(usize, m_topk),
            .sg_logit = @as(usize, m),
        }),
    };
}

/// Fail-closed contract for `L132` (`tnx_moe_router_topk_gate_prefill_i8`, `1 <= M <= 65536`).
/// Requires 16-byte aligned `xq`, `wr_s`, and `wsg_rot`. Overwrites every logical element of
/// `inds`, `scores`, and `sg_logit`.
pub const PREFILL_ROUTER_I8_CONTRACT: op_contract.OpContract(PrefillRouterI8Arg, dispatch.Route, void, PrefillRouterDims) = .{
    .args = .init(.{
        .xq = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xs = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .wr_q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .wr_s = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .wsg_rot = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .inds = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .scores = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .sg_logit = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_moe_router_topk_gate_prefill_i8_k2048_e256_k8_bf16_metal_fn} }),
    .dims = validatePrefillRouterI8Dims,
};

pub const PREFILL_ROUTER_I8_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_router_topk_gate_prefill_i8_k2048_e256_k8_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_router_topk_gate_prefill_i8_k2048_e256_k8_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_router_topk_gate_prefill_i8_k2048_e256_k8_bf16_metal_math_mode,
};

/// Encodes `L132` (`tnx_moe_router_topk_gate_prefill_i8`, fused MODE 35 for `1 <= M <= 65536`).
/// Caller must issue `enc.memoryBarrierBuffers()` after any producer of `xq`/`xs` and before
/// downstream routing reads `inds`/`scores`/`sg_logit`.
pub fn encodeMoeRouterTopkGatePrefillI8(
    dev: qs.Device,
    pipelines: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: PrefillRouterI8Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const facts: op_contract.Facts(PrefillRouterI8Arg) = .init(.{
        .xq = spec.xq.facts(),
        .xs = spec.xs.facts(),
        .wr_q = spec.wr_q.facts(),
        .wr_s = spec.wr_s.facts(),
        .wsg_rot = spec.wsg_rot.facts(),
        .inds = spec.inds.facts(),
        .scores = spec.scores.facts(),
        .sg_logit = spec.sg_logit.facts(),
    });
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const v = try op_contract.validate(&PREFILL_ROUTER_I8_CONTRACT, .metal, &facts, {});

    const pso = try pipelines.getOrCompileBundle(dev, PREFILL_ROUTER_I8_BUNDLE);
    const tg: [3]u32 = .{ 256, 1, 1 };
    if (pso.max_tg_threads < tg[0]) return error.InvalidShape;
    const grid: [3]u32 = .{ (v.dims.m_rows + BM - 1) / BM, 1, 1 };
    const p: graphs.MoeRotRouterGateParams = .{ .m_rows = v.dims.m_rows };
    const root = graphs.graph_nax_int8_moe_router_topk_gate_prefill_i8_k2048_e256_k8_bf16.single;

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.xq, comptime bufSlot(root, "xq"));
    try enc.setTensorReadOnly(spec.xs, comptime bufSlot(root, "xs"));
    try enc.setTensorReadOnly(spec.wr_q, comptime bufSlot(root, "wr_q"));
    try enc.setTensorReadOnly(spec.wr_s, comptime bufSlot(root, "wr_s"));
    try enc.setTensorReadOnly(spec.wsg_rot, comptime bufSlot(root, "wsg_rot"));
    try enc.setTensor(spec.inds, comptime bufSlot(root, "inds"));
    try enc.setTensor(spec.scores, comptime bufSlot(root, "scores"));
    try enc.setTensor(spec.sg_logit, comptime bufSlot(root, "sg_logit"));
    try enc.setValue(graphs.MoeRotRouterGateParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = graphNameFromBundle(PREFILL_ROUTER_I8_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 16384,
        },
    };
}

// ── 2. `L300` (`SPLIT_K=4`) & `L751` (`SPLIT_K=1`): `tnx_moe_router_splitn_gemm_i8` (MODE 51) ──

pub const RouterSplitNGemmSpec = struct {
    xq: qs.Tensor,
    xs: qs.Tensor,
    wr_q: qs.Tensor,
    wr_s: qs.Tensor,
    /// `[M, 256]` f32 for `split_k == 1`; `[4, M, 256]` f32 for `split_k == 4`.
    logits: qs.Tensor,
    split_k: u32,
};

pub const RouterSplitNGemmArg = enum(u8) { xq, xs, wr_q, wr_s, logits };

pub const RouterSplitNDims = struct {
    m_rows: u32,
    split_k: u32,
};

fn validateRouterSplitNGemmDims(
    facts: *const op_contract.Facts(RouterSplitNGemmArg),
    split_k: u32,
) op_contract.Error!op_contract.Need(RouterSplitNGemmArg, RouterSplitNDims) {
    if (split_k != 1 and split_k != 4) return error.InvalidShape;
    const xqf = facts.get(.xq) orelse return error.InvalidShape;
    const xsf = facts.get(.xs) orelse return error.InvalidShape;
    const wrqf = facts.get(.wr_q) orelse return error.InvalidShape;
    const wrsf = facts.get(.wr_s) orelse return error.InvalidShape;
    const logf = facts.get(.logits) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xqf.shape[0]);
    const max_m: u32 = if (split_k == 4) SPLITK4_MAX_M else SPLITN_MAX_M;
    if (m < SPLITN_MIN_M or m > max_m) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(xqf.shape[1]) != K_DIM) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(wrsf, 16)) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(xsf.shape[0]) != KG or
        try op_contract.checkedPosDimU32(xsf.shape[1]) != m) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(wrqf.shape[0]) != E_DIM or
        try op_contract.checkedPosDimU32(wrqf.shape[1]) != K_DIM) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(wrsf.shape[0]) != KG or
        try op_contract.checkedPosDimU32(wrsf.shape[1]) != E_DIM) return error.InvalidShape;

    if (split_k == 1) {
        if (logf.ndim != 2) return error.InvalidShape;
        if (try op_contract.checkedPosDimU32(logf.shape[0]) != m or
            try op_contract.checkedPosDimU32(logf.shape[1]) != E_DIM) return error.InvalidShape;
    } else {
        if (logf.ndim != 3) return error.InvalidShape;
        if (try op_contract.checkedPosDimU32(logf.shape[0]) != split_k or
            try op_contract.checkedPosDimU32(logf.shape[1]) != m or
            try op_contract.checkedPosDimU32(logf.shape[2]) != E_DIM) return error.InvalidShape;
    }

    return .{
        .dims = .{ .m_rows = m, .split_k = split_k },
        .elems = .init(.{
            .xq = @as(usize, m) * @as(usize, K_DIM),
            .xs = @as(usize, KG) * @as(usize, m),
            .wr_q = @as(usize, E_DIM) * @as(usize, K_DIM),
            .wr_s = @as(usize, KG) * @as(usize, E_DIM),
            .logits = @as(usize, split_k) * @as(usize, m) * @as(usize, E_DIM),
        }),
    };
}

/// Fail-closed contract for `L300` (`split_k=4`, `16 <= M <= 256`) and `L751` (`split_k=1`,
/// `16 <= M <= 1024`) Stage 1/2 router GEMM. Requires 16-byte aligned `wr_s`. Overwrites all
/// logical elements of `logits`.
pub const ROUTER_SPLITN_GEMM_CONTRACT: op_contract.OpContract(RouterSplitNGemmArg, dispatch.Route, u32, RouterSplitNDims) = .{
    .args = .init(.{
        .xq = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xs = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .wr_q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .wr_s = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .logits = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(2, 3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        fusion_gen.nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk4_metal_fn,
        fusion_gen.nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk1_metal_fn,
    } }),
    .dims = validateRouterSplitNGemmDims,
};

pub const ROUTER_SPLITN_GEMM_SK4_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk4_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk4_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk4_metal_math_mode,
};

pub const ROUTER_SPLITN_GEMM_SK1_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk1_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk1_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk1_metal_math_mode,
};

/// Encodes `L300`/`L751` (`tnx_moe_router_splitn_gemm_i8`, Stage 1/2 MODE 51).
/// Caller must issue `enc.memoryBarrierBuffers()` before calling `encodeMoeRouterSplitNSoftmaxI8`
/// on the emitted `logits`.
pub fn encodeMoeRouterSplitNGemmI8(
    dev: qs.Device,
    pipelines: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: RouterSplitNGemmSpec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const facts: op_contract.Facts(RouterSplitNGemmArg) = .init(.{
        .xq = spec.xq.facts(),
        .xs = spec.xs.facts(),
        .wr_q = spec.wr_q.facts(),
        .wr_s = spec.wr_s.facts(),
        .logits = spec.logits.facts(),
    });
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const v = try op_contract.validate(&ROUTER_SPLITN_GEMM_CONTRACT, .metal, &facts, spec.split_k);

    const bundle = if (v.dims.split_k == 4) ROUTER_SPLITN_GEMM_SK4_BUNDLE else ROUTER_SPLITN_GEMM_SK1_BUNDLE;
    const pso = try pipelines.getOrCompileBundle(dev, bundle);
    const tg: [3]u32 = .{ 128, 1, 1 };
    if (pso.max_tg_threads < tg[0]) return error.InvalidShape;
    const grid: [3]u32 = .{ E_DIM / SPLITN_BN, (v.dims.m_rows + BM - 1) / BM, v.dims.split_k };
    const p: graphs.MoeRotRouterGateParams = .{ .m_rows = v.dims.m_rows };
    const root = graphs.graph_nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk4.single;

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.xq, comptime bufSlot(root, "xq"));
    try enc.setTensorReadOnly(spec.xs, comptime bufSlot(root, "xs"));
    try enc.setTensorReadOnly(spec.wr_q, comptime bufSlot(root, "wr_q"));
    try enc.setTensorReadOnly(spec.wr_s, comptime bufSlot(root, "wr_s"));
    try enc.setTensor(spec.logits, comptime bufSlot(root, "logits"));
    try enc.setValue(graphs.MoeRotRouterGateParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = if (v.dims.split_k == 4) 512 else 2048,
        },
    };
}

// ── 3. `L301` (`SPLIT_K=4`) & `L752` (`SPLIT_K=1`): `tnx_moe_router_splitn_softmax_i8` (MODE 52) ──

pub const RouterSplitNSoftmaxSpec = struct {
    /// `[M, 256]` f32 for `split_k == 1`; `[4, M, 256]` f32 for `split_k == 4`.
    logits: qs.Tensor,
    /// `[M, 2048]` int8, 8-byte aligned (`uint2` loads).
    xq: qs.Tensor,
    /// `[8, M]` f32.
    xs: qs.Tensor,
    /// `[2048]` f32, 16-byte aligned (`float4` loads).
    wsg_rot: qs.Tensor,
    /// `[M * 8]` u32.
    inds: qs.Tensor,
    /// `[M, 8]` bf16.
    scores: qs.Tensor,
    /// `[M]` bf16.
    sg_logit: qs.Tensor,
    split_k: u32,
};

pub const RouterSplitNSoftmaxArg = enum(u8) { logits, xq, xs, wsg_rot, inds, scores, sg_logit };

fn validateRouterSplitNSoftmaxDims(
    facts: *const op_contract.Facts(RouterSplitNSoftmaxArg),
    split_k: u32,
) op_contract.Error!op_contract.Need(RouterSplitNSoftmaxArg, RouterSplitNDims) {
    if (split_k != 1 and split_k != 4) return error.InvalidShape;
    const logf = facts.get(.logits) orelse return error.InvalidShape;
    const xqf = facts.get(.xq) orelse return error.InvalidShape;
    const xsf = facts.get(.xs) orelse return error.InvalidShape;
    const wsgf = facts.get(.wsg_rot) orelse return error.InvalidShape;
    const indf = facts.get(.inds) orelse return error.InvalidShape;
    const scf = facts.get(.scores) orelse return error.InvalidShape;
    const sgf = facts.get(.sg_logit) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xqf.shape[0]);
    const max_m: u32 = if (split_k == 4) SPLITK4_MAX_M else SPLITN_MAX_M;
    if (m < SPLITN_MIN_M or m > max_m) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(xqf.shape[1]) != K_DIM) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(xqf, 8) or
        !op_contract.isByteOffsetAligned(wsgf, 16))
        return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(xsf.shape[0]) != KG or
        try op_contract.checkedPosDimU32(xsf.shape[1]) != m) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(wsgf.shape[0]) != K_DIM) return error.InvalidShape;

    if (split_k == 1) {
        if (logf.ndim != 2) return error.InvalidShape;
        if (try op_contract.checkedPosDimU32(logf.shape[0]) != m or
            try op_contract.checkedPosDimU32(logf.shape[1]) != E_DIM) return error.InvalidShape;
    } else {
        if (logf.ndim != 3) return error.InvalidShape;
        if (try op_contract.checkedPosDimU32(logf.shape[0]) != split_k or
            try op_contract.checkedPosDimU32(logf.shape[1]) != m or
            try op_contract.checkedPosDimU32(logf.shape[2]) != E_DIM) return error.InvalidShape;
    }

    const m_topk = std.math.mul(u32, m, TOPK) catch return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(indf.shape[0]) != m_topk) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(scf.shape[0]) != m or
        try op_contract.checkedPosDimU32(scf.shape[1]) != TOPK) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(sgf.shape[0]) != m) return error.InvalidShape;

    return .{
        .dims = .{ .m_rows = m, .split_k = split_k },
        .elems = .init(.{
            .logits = @as(usize, split_k) * @as(usize, m) * @as(usize, E_DIM),
            .xq = @as(usize, m) * @as(usize, K_DIM),
            .xs = @as(usize, KG) * @as(usize, m),
            .wsg_rot = @as(usize, K_DIM),
            .inds = @as(usize, m_topk),
            .scores = @as(usize, m_topk),
            .sg_logit = @as(usize, m),
        }),
    };
}

/// Fail-closed contract for `L301` (`split_k=4`, `16 <= M <= 256`) and `L752` (`split_k=1`,
/// `16 <= M <= 1024`) Stage 2/2 softmax + top-8 + shared gate. Requires 8-byte aligned `xq` and
/// 16-byte aligned `wsg_rot`. Overwrites every logical element of `inds`, `scores`, and `sg_logit`.
pub const ROUTER_SPLITN_SOFTMAX_CONTRACT: op_contract.OpContract(RouterSplitNSoftmaxArg, dispatch.Route, u32, RouterSplitNDims) = .{
    .args = .init(.{
        .logits = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(2, 3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xq = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xs = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .wsg_rot = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .inds = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .scores = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .sg_logit = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        fusion_gen.nax_int8_moe_router_splitn_softmax_i8_k2048_e256_k8_sk4_bf16_metal_fn,
        fusion_gen.nax_int8_moe_router_splitn_softmax_i8_k2048_e256_k8_sk1_bf16_metal_fn,
    } }),
    .dims = validateRouterSplitNSoftmaxDims,
};

pub const ROUTER_SPLITN_SOFTMAX_SK4_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_router_splitn_softmax_i8_k2048_e256_k8_sk4_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_router_splitn_softmax_i8_k2048_e256_k8_sk4_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_router_splitn_softmax_i8_k2048_e256_k8_sk4_bf16_metal_math_mode,
};

pub const ROUTER_SPLITN_SOFTMAX_SK1_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_router_splitn_softmax_i8_k2048_e256_k8_sk1_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_router_splitn_softmax_i8_k2048_e256_k8_sk1_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_router_splitn_softmax_i8_k2048_e256_k8_sk1_bf16_metal_math_mode,
};

/// Encodes `L301`/`L752` (`tnx_moe_router_splitn_softmax_i8`, Stage 2/2 MODE 52).
/// Caller MUST pass `logits` produced by `encodeMoeRouterSplitNGemmI8` with matching `split_k`
/// and `M`, separated by `enc.memoryBarrierBuffers()`, and issue `enc.memoryBarrierBuffers()`
/// before downstream routing reads `inds`/`scores`/`sg_logit`.
pub fn encodeMoeRouterSplitNSoftmaxI8(
    dev: qs.Device,
    pipelines: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: RouterSplitNSoftmaxSpec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const facts: op_contract.Facts(RouterSplitNSoftmaxArg) = .init(.{
        .logits = spec.logits.facts(),
        .xq = spec.xq.facts(),
        .xs = spec.xs.facts(),
        .wsg_rot = spec.wsg_rot.facts(),
        .inds = spec.inds.facts(),
        .scores = spec.scores.facts(),
        .sg_logit = spec.sg_logit.facts(),
    });
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const v = try op_contract.validate(&ROUTER_SPLITN_SOFTMAX_CONTRACT, .metal, &facts, spec.split_k);

    const bundle = if (v.dims.split_k == 4) ROUTER_SPLITN_SOFTMAX_SK4_BUNDLE else ROUTER_SPLITN_SOFTMAX_SK1_BUNDLE;
    const pso = try pipelines.getOrCompileBundle(dev, bundle);
    const tg: [3]u32 = .{ 32, 1, 1 };
    if (pso.max_tg_threads < tg[0]) return error.InvalidShape;
    const grid: [3]u32 = .{ v.dims.m_rows, 1, 1 };
    const p: graphs.MoeRotRouterGateParams = .{ .m_rows = v.dims.m_rows };
    const root = graphs.graph_nax_int8_moe_router_splitn_softmax_i8_k2048_e256_k8_sk4_bf16.single;

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.logits, comptime bufSlot(root, "logits"));
    try enc.setTensorReadOnly(spec.xq, comptime bufSlot(root, "xq"));
    try enc.setTensorReadOnly(spec.xs, comptime bufSlot(root, "xs"));
    try enc.setTensorReadOnly(spec.wsg_rot, comptime bufSlot(root, "wsg_rot"));
    try enc.setTensor(spec.inds, comptime bufSlot(root, "inds"));
    try enc.setTensor(spec.scores, comptime bufSlot(root, "scores"));
    try enc.setTensor(spec.sg_logit, comptime bufSlot(root, "sg_logit"));
    try enc.setValue(graphs.MoeRotRouterGateParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 0,
        },
    };
}

// ── Host Fail-Closed Contract Unit Tests (0 GPU calls) ──────────────────────

fn fakeFacts(id: usize, dims: []const usize, dt: op_contract.DType) op_contract.ArgFacts {
    return dispatch.makeFakeFacts(dims, dt, id);
}

fn fakeFactsOffset(id: usize, dims: []const usize, dt: op_contract.DType, byte_offset: usize) op_contract.ArgFacts {
    var f = dispatch.makeFakeFacts(dims, dt, id);
    f.byte_offset = byte_offset;
    return f;
}

test "prefill_router_i8: ABI slots and fail-closed contracts" {
    const r35 = graphs.graph_nax_int8_moe_router_topk_gate_prefill_i8_k2048_e256_k8_bf16.single;
    try std.testing.expectEqual(@as(u32, 0), comptime bufSlot(r35, "xq"));
    try std.testing.expectEqual(@as(u32, 7), comptime bufSlot(r35, "sg_logit"));
    try std.testing.expectEqual(@as(u32, 8), comptime paramsSlot(r35));

    const r51_4 = graphs.graph_nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk4.single;
    const r51_1 = graphs.graph_nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk1.single;
    try std.testing.expectEqual(comptime bufSlot(r51_4, "logits"), comptime bufSlot(r51_1, "logits"));
    try std.testing.expectEqual(comptime paramsSlot(r51_4), comptime paramsSlot(r51_1));

    const r52_4 = graphs.graph_nax_int8_moe_router_splitn_softmax_i8_k2048_e256_k8_sk4_bf16.single;
    const r52_1 = graphs.graph_nax_int8_moe_router_splitn_softmax_i8_k2048_e256_k8_sk1_bf16.single;
    try std.testing.expectEqual(comptime bufSlot(r52_4, "sg_logit"), comptime bufSlot(r52_1, "sg_logit"));
    try std.testing.expectEqual(comptime paramsSlot(r52_4), comptime paramsSlot(r52_1));

    const ok35: op_contract.Facts(PrefillRouterI8Arg) = .init(.{
        .xq = fakeFacts(1, &.{ 1279, K_DIM }, .int8),
        .xs = fakeFacts(2, &.{ KG, 1279 }, .float32),
        .wr_q = fakeFacts(3, &.{ E_DIM, K_DIM }, .int8),
        .wr_s = fakeFacts(4, &.{ KG, E_DIM }, .float32),
        .wsg_rot = fakeFacts(5, &.{K_DIM}, .float32),
        .inds = fakeFacts(6, &.{1279 * TOPK}, .uint32),
        .scores = fakeFacts(7, &.{ 1279, TOPK }, .bfloat16),
        .sg_logit = fakeFacts(8, &.{1279}, .bfloat16),
    });
    try std.testing.expectEqual(@as(u32, 1279), (try op_contract.validate(&PREFILL_ROUTER_I8_CONTRACT, .metal, &ok35, {})).dims.m_rows);
    var bad_k = ok35;
    bad_k.set(.xq, fakeFacts(1, &.{ 1279, 1024 }, .int8));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&PREFILL_ROUTER_I8_CONTRACT, .metal, &bad_k, {}));
    var bad_alias = ok35;
    bad_alias.set(.sg_logit, fakeFacts(7, &.{1279}, .bfloat16));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&PREFILL_ROUTER_I8_CONTRACT, .metal, &bad_alias, {}));
    var bad_m = ok35;
    bad_m.set(.xq, fakeFacts(1, &.{ PREFILL_MAX_M + 1, K_DIM }, .int8));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&PREFILL_ROUTER_I8_CONTRACT, .metal, &bad_m, {}));
    // Alignment checked inside validate() alone (xq, wr_s, wsg_rot all require 16-byte alignment).
    var bad_align35 = ok35;
    bad_align35.set(.xq, fakeFactsOffset(1, &.{ 1279, K_DIM }, .int8, 8));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&PREFILL_ROUTER_I8_CONTRACT, .metal, &bad_align35, {}));
    bad_align35 = ok35;
    bad_align35.set(.wr_s, fakeFactsOffset(4, &.{ KG, E_DIM }, .float32, 4));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&PREFILL_ROUTER_I8_CONTRACT, .metal, &bad_align35, {}));
    bad_align35 = ok35;
    bad_align35.set(.wsg_rot, fakeFactsOffset(5, &.{K_DIM}, .float32, 4));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&PREFILL_ROUTER_I8_CONTRACT, .metal, &bad_align35, {}));

    const ok51_sk4: op_contract.Facts(RouterSplitNGemmArg) = .init(.{
        .xq = fakeFacts(1, &.{ 256, K_DIM }, .int8),
        .xs = fakeFacts(2, &.{ KG, 256 }, .float32),
        .wr_q = fakeFacts(3, &.{ E_DIM, K_DIM }, .int8),
        .wr_s = fakeFacts(4, &.{ KG, E_DIM }, .float32),
        .logits = fakeFacts(5, &.{ 4, 256, E_DIM }, .float32),
    });
    try std.testing.expectEqual(@as(u32, 256), (try op_contract.validate(&ROUTER_SPLITN_GEMM_CONTRACT, .metal, &ok51_sk4, 4)).dims.m_rows);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTER_SPLITN_GEMM_CONTRACT, .metal, &ok51_sk4, 2));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTER_SPLITN_GEMM_CONTRACT, .metal, &ok51_sk4, 1));
    var bad_align51 = ok51_sk4;
    bad_align51.set(.wr_s, fakeFactsOffset(4, &.{ KG, E_DIM }, .float32, 4));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTER_SPLITN_GEMM_CONTRACT, .metal, &bad_align51, 4));

    // Split-N M >= 16 floor (matching v1) and M == 16 acceptance.
    const ok51_m16: op_contract.Facts(RouterSplitNGemmArg) = .init(.{
        .xq = fakeFacts(1, &.{ 16, K_DIM }, .int8),
        .xs = fakeFacts(2, &.{ KG, 16 }, .float32),
        .wr_q = fakeFacts(3, &.{ E_DIM, K_DIM }, .int8),
        .wr_s = fakeFacts(4, &.{ KG, E_DIM }, .float32),
        .logits = fakeFacts(5, &.{ 4, 16, E_DIM }, .float32),
    });
    try std.testing.expectEqual(@as(u32, 16), (try op_contract.validate(&ROUTER_SPLITN_GEMM_CONTRACT, .metal, &ok51_m16, 4)).dims.m_rows);
    const under51_sk4: op_contract.Facts(RouterSplitNGemmArg) = .init(.{
        .xq = fakeFacts(1, &.{ 15, K_DIM }, .int8),
        .xs = fakeFacts(2, &.{ KG, 15 }, .float32),
        .wr_q = fakeFacts(3, &.{ E_DIM, K_DIM }, .int8),
        .wr_s = fakeFacts(4, &.{ KG, E_DIM }, .float32),
        .logits = fakeFacts(5, &.{ 4, 15, E_DIM }, .float32),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTER_SPLITN_GEMM_CONTRACT, .metal, &under51_sk4, 4));
    const under51_sk1: op_contract.Facts(RouterSplitNGemmArg) = .init(.{
        .xq = fakeFacts(1, &.{ 15, K_DIM }, .int8),
        .xs = fakeFacts(2, &.{ KG, 15 }, .float32),
        .wr_q = fakeFacts(3, &.{ E_DIM, K_DIM }, .int8),
        .wr_s = fakeFacts(4, &.{ KG, E_DIM }, .float32),
        .logits = fakeFacts(5, &.{ 15, E_DIM }, .float32),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTER_SPLITN_GEMM_CONTRACT, .metal, &under51_sk1, 1));

    const over_sk4: op_contract.Facts(RouterSplitNGemmArg) = .init(.{
        .xq = fakeFacts(1, &.{ 257, K_DIM }, .int8),
        .xs = fakeFacts(2, &.{ KG, 257 }, .float32),
        .wr_q = fakeFacts(3, &.{ E_DIM, K_DIM }, .int8),
        .wr_s = fakeFacts(4, &.{ KG, E_DIM }, .float32),
        .logits = fakeFacts(5, &.{ 4, 257, E_DIM }, .float32),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTER_SPLITN_GEMM_CONTRACT, .metal, &over_sk4, 4));

    const ok51_sk1: op_contract.Facts(RouterSplitNGemmArg) = .init(.{
        .xq = fakeFacts(1, &.{ 512, K_DIM }, .int8),
        .xs = fakeFacts(2, &.{ KG, 512 }, .float32),
        .wr_q = fakeFacts(3, &.{ E_DIM, K_DIM }, .int8),
        .wr_s = fakeFacts(4, &.{ KG, E_DIM }, .float32),
        .logits = fakeFacts(5, &.{ 512, E_DIM }, .float32),
    });
    try std.testing.expectEqual(@as(u32, 512), (try op_contract.validate(&ROUTER_SPLITN_GEMM_CONTRACT, .metal, &ok51_sk1, 1)).dims.m_rows);

    const ok52_sk4: op_contract.Facts(RouterSplitNSoftmaxArg) = .init(.{
        .logits = fakeFacts(1, &.{ 4, 64, E_DIM }, .float32),
        .xq = fakeFacts(2, &.{ 64, K_DIM }, .int8),
        .xs = fakeFacts(3, &.{ KG, 64 }, .float32),
        .wsg_rot = fakeFacts(4, &.{K_DIM}, .float32),
        .inds = fakeFacts(5, &.{64 * TOPK}, .uint32),
        .scores = fakeFacts(6, &.{ 64, TOPK }, .bfloat16),
        .sg_logit = fakeFacts(7, &.{64}, .bfloat16),
    });
    try std.testing.expectEqual(@as(u32, 64), (try op_contract.validate(&ROUTER_SPLITN_SOFTMAX_CONTRACT, .metal, &ok52_sk4, 4)).dims.m_rows);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTER_SPLITN_SOFTMAX_CONTRACT, .metal, &ok52_sk4, 1));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTER_SPLITN_SOFTMAX_CONTRACT, .metal, &ok52_sk4, 8));
    var bad_align52 = ok52_sk4;
    bad_align52.set(.xq, fakeFactsOffset(2, &.{ 64, K_DIM }, .int8, 4));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTER_SPLITN_SOFTMAX_CONTRACT, .metal, &bad_align52, 4));
    bad_align52 = ok52_sk4;
    bad_align52.set(.wsg_rot, fakeFactsOffset(4, &.{K_DIM}, .float32, 8));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTER_SPLITN_SOFTMAX_CONTRACT, .metal, &bad_align52, 4));
    const under52_sk4: op_contract.Facts(RouterSplitNSoftmaxArg) = .init(.{
        .logits = fakeFacts(1, &.{ 4, 15, E_DIM }, .float32),
        .xq = fakeFacts(2, &.{ 15, K_DIM }, .int8),
        .xs = fakeFacts(3, &.{ KG, 15 }, .float32),
        .wsg_rot = fakeFacts(4, &.{K_DIM}, .float32),
        .inds = fakeFacts(5, &.{15 * TOPK}, .uint32),
        .scores = fakeFacts(6, &.{ 15, TOPK }, .bfloat16),
        .sg_logit = fakeFacts(7, &.{15}, .bfloat16),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTER_SPLITN_SOFTMAX_CONTRACT, .metal, &under52_sk4, 4));
    const under52_sk1: op_contract.Facts(RouterSplitNSoftmaxArg) = .init(.{
        .logits = fakeFacts(1, &.{ 15, E_DIM }, .float32),
        .xq = fakeFacts(2, &.{ 15, K_DIM }, .int8),
        .xs = fakeFacts(3, &.{ KG, 15 }, .float32),
        .wsg_rot = fakeFacts(4, &.{K_DIM}, .float32),
        .inds = fakeFacts(5, &.{15 * TOPK}, .uint32),
        .scores = fakeFacts(6, &.{ 15, TOPK }, .bfloat16),
        .sg_logit = fakeFacts(7, &.{15}, .bfloat16),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTER_SPLITN_SOFTMAX_CONTRACT, .metal, &under52_sk1, 1));
}
