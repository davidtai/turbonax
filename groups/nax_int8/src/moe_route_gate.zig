// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for composable MoE route/prologue/router kernels:
//!   - `encodeMoeRotRouterGate`:     `hint8_moe_rot_router_gate` (`K = SUPPORTED_K_OUT`,
//!     `E = SUPPORTED_EXPERTS`, BF16, `1 <= M <= ROUTER_MAX_M`)
//!   - `encodeMoeRotRouterGateEk`:   the same outputs from the router matrix as stored (`[E, K]`)
//!   - `encodeMoeRouterSoftmax`:    `mlxserve_moe_router_softmax` (`L29`, `E = 256, K = 8, BF16`,
//!     `1 <= M <= ROUTER_MAX_M`)
//!   - `encodeMoeRouterSoftmaxGate`: `mlxserve_moe_router_softmax_gate` (`L12`, adds `GK = 2048`
//!     shared-expert gate dot product, `1 <= M <= ROUTER_MAX_M`)
//!   - `encodeMoeGroupSmallMHybrid`: `hint4l_moe_group_small_m_hybrid` (`L164`, `E = 256, T_HOT = 4`,
//!     `1 <= total_pairs <= ROUTE_HYBRID_MAX_PAIRS`)
//!
//! ## Ordering contracts
//! All encoders run on a caller-owned single-CommandBuffer `qs.Encoder`. Whenever any input
//! tensor (`inds`, `x_in`, `w_r`, `w_sg`, `logits`, `gx`, `gw`) was produced earlier in the same
//! compute encoder, the caller MUST issue `enc.memoryBarrierBuffers()` before calling the encoder,
//! and again before any downstream kernel reads its outputs.
//!
//! All compiled sizes are re-exported from `graphs.zig` (single owner across Zig, Metal `#define`s,
//! and served-table generation). Refuses any out-of-range dimensions, wrong dtypes, non-contiguous
//! layouts, under-sized extents, or aliasing output buffers fail-closed before encoding.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const dispatch = @import("dispatch.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const TG_THREADS: u32 = 256;
pub const MAX_EXPERTS: u32 = graphs.SUPPORTED_EXPERTS;
pub const SUPPORTED_TOPK: u32 = graphs.SUPPORTED_TOPK;
pub const MAX_SMALL_M_PAIRS: u32 = graphs.ROUTE_SMALL_M_MAX_PAIRS;
pub const MAX_HYBRID_PAIRS: u32 = graphs.ROUTE_HYBRID_MAX_PAIRS;
pub const HYBRID_T_HOT: u32 = graphs.ROUTE_HYBRID_T_HOT;
pub const ROUTER_K_DIM: u32 = graphs.SUPPORTED_K_OUT;
pub const ROUTER_E_DIM: u32 = graphs.SUPPORTED_EXPERTS;
pub const ROUTER_MAX_M: u32 = graphs.ROUTER_MAX_M;

pub fn hybridMaxHotTiles(total_pairs: u32) u32 {
    return @max(@as(u32, 1), @min(MAX_EXPERTS, total_pairs / HYBRID_T_HOT) + (total_pairs >> 6));
}

fn bufSlot(comptime root: fusion.tree.Root, comptime name: []const u8) u32 {
    return comptime blk: {
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        for (abi.buffers) |b| {
            if (std.mem.eql(u8, b.name, name)) break :blk b.index;
        }
        @compileError("missing buffer slot: " ++ name);
    };
}

fn paramsSlot(comptime root: fusion.tree.Root) u32 {
    return comptime fusion.params.deriveRootAbiLayout(root, .metal).params_buffer_index;
}

fn graphNameFromBundle(bundle: qs.KernelBundle) []const u8 {
    const fn_name: []const u8 = bundle.fn_name_z;
    const prefix = "qs_fus__";
    return if (std.mem.startsWith(u8, fn_name, prefix)) fn_name[prefix.len..] else fn_name;
}

// ── 2. `hint8_moe_rot_router_gate` (`K = SUPPORTED_K_OUT, E = SUPPORTED_EXPERTS, BF16`, `M <= ROUTER_MAX_M`) ──

pub const RotRouterGateSpec = struct {
    /// Input hidden rows `[M, ROUTER_K_DIM]`, BF16, row-contiguous (`1 <= M <= ROUTER_MAX_M`).
    x_in: qs.Tensor,
    /// Router weight, BF16, row-contiguous: pre-transposed `[ROUTER_K_DIM, ROUTER_E_DIM]` for
    /// `encodeMoeRotRouterGate`, stored `[ROUTER_E_DIM, ROUTER_K_DIM]` for `encodeMoeRotRouterGateEk`.
    w_r: qs.Tensor,
    /// Shared expert gate weight `[ROUTER_K_DIM]` or `[ROUTER_K_DIM, 1]`, BF16, row-contiguous.
    w_sg: qs.Tensor,
    /// H256-rotated output `[M, ROUTER_K_DIM]`, BF16, row-contiguous, non-aliasing.
    x_rot: qs.Tensor,
    /// Router logits `[M, ROUTER_E_DIM]`, BF16, row-contiguous, non-aliasing.
    r_logits: qs.Tensor,
    /// Shared expert gate logits `[M]` or `[M, 1]`, BF16, row-contiguous, non-aliasing.
    sg_logit: qs.Tensor,
};

pub const RotRouterGateArg = enum(u8) { x_in, w_r, w_sg, x_rot, r_logits, sg_logit };

pub const RotRouterGateDims = struct {
    m_rows: u32,
};

fn validateRotRouterGateDims(
    facts: *const op_contract.Facts(RotRouterGateArg),
    _: void,
) op_contract.Error!op_contract.Need(RotRouterGateArg, RotRouterGateDims) {
    return rotRouterGateNeed(facts, .{ ROUTER_K_DIM, ROUTER_E_DIM });
}

fn validateRotRouterGateEkDims(
    facts: *const op_contract.Facts(RotRouterGateArg),
    _: void,
) op_contract.Error!op_contract.Need(RotRouterGateArg, RotRouterGateDims) {
    const wrf = facts.get(.w_r) orelse return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(wrf, 16)) return error.InvalidShape;
    return rotRouterGateNeed(facts, .{ ROUTER_E_DIM, ROUTER_K_DIM });
}

fn rotRouterGateNeed(
    facts: *const op_contract.Facts(RotRouterGateArg),
    w_r_shape: [2]u32,
) op_contract.Error!op_contract.Need(RotRouterGateArg, RotRouterGateDims) {
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const wrf = facts.get(.w_r) orelse return error.InvalidShape;
    const wsf = facts.get(.w_sg) orelse return error.InvalidShape;
    const xrf = facts.get(.x_rot) orelse return error.InvalidShape;
    const rlf = facts.get(.r_logits) orelse return error.InvalidShape;
    const sgf = facts.get(.sg_logit) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    if (m > ROUTER_MAX_M or k != ROUTER_K_DIM) return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(wrf.shape[0]) != w_r_shape[0] or
        try op_contract.checkedPosDimU32(wrf.shape[1]) != w_r_shape[1])
    {
        return error.InvalidShape;
    }
    if (try op_contract.checkedPosDimU32(wsf.shape[0]) != ROUTER_K_DIM) return error.InvalidShape;
    if (wsf.ndim == 2 and try op_contract.checkedPosDimU32(wsf.shape[1]) != 1) return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(xrf.shape[0]) != m or
        try op_contract.checkedPosDimU32(xrf.shape[1]) != ROUTER_K_DIM)
    {
        return error.InvalidShape;
    }
    if (try op_contract.checkedPosDimU32(rlf.shape[0]) != m or
        try op_contract.checkedPosDimU32(rlf.shape[1]) != ROUTER_E_DIM)
    {
        return error.InvalidShape;
    }
    if (try op_contract.checkedPosDimU32(sgf.shape[0]) != m) return error.InvalidShape;
    if (sgf.ndim == 2 and try op_contract.checkedPosDimU32(sgf.shape[1]) != 1) return error.InvalidShape;

    // 16-byte `uint4` loads/stores on `x_in`, `w_sg`, and `x_rot` require 16-byte aligned base offsets.
    if (!op_contract.isByteOffsetAligned(xf, 16) or
        !op_contract.isByteOffsetAligned(wsf, 16) or
        !op_contract.isByteOffsetAligned(xrf, 16))
    {
        return error.InvalidShape;
    }

    return .{
        .dims = .{ .m_rows = m },
        .elems = .init(.{
            .x_in = try op_contract.checkedMulU64(m, ROUTER_K_DIM),
            .w_r = try op_contract.checkedMulU64(ROUTER_K_DIM, ROUTER_E_DIM),
            .w_sg = ROUTER_K_DIM,
            .x_rot = try op_contract.checkedMulU64(m, ROUTER_K_DIM),
            .r_logits = try op_contract.checkedMulU64(m, ROUTER_E_DIM),
            .sg_logit = m,
        }),
    };
}

/// Fail-closed contract for `nax_int8_moe_rot_router_gate_k2048_e256_bf16`.
/// Caller MUST place `enc.memoryBarrierBuffers()` before calling `encodeMoeRotRouterGate`
/// whenever `x_in` was written earlier in the same compute encoder.
pub const ROT_ROUTER_GATE_CONTRACT: op_contract.OpContract(RotRouterGateArg, dispatch.Route, void, RotRouterGateDims) = .{
    .args = .init(.{
        .x_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_r = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_sg = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .x_rot = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .r_logits = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .sg_logit = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_moe_rot_router_gate_k2048_e256_bf16_metal_fn} }),
    .dims = validateRotRouterGateDims,
};

pub const ROT_ROUTER_GATE_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_rot_router_gate_k2048_e256_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_rot_router_gate_k2048_e256_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_rot_router_gate_k2048_e256_bf16_metal_math_mode,
};

/// Encodes `nax_int8_moe_rot_router_gate_k2048_e256_bf16` on `enc`.
/// Ordering contract: caller MUST issue `enc.memoryBarrierBuffers()` before this call if `x_in`
/// was written earlier in the same compute encoder, and after before consuming `x_rot`, `r_logits`,
/// or `sg_logit`.
pub fn encodeMoeRotRouterGate(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: RotRouterGateSpec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const facts: op_contract.Facts(RotRouterGateArg) = .init(.{
        .x_in = spec.x_in.facts(),
        .w_r = spec.w_r.facts(),
        .w_sg = spec.w_sg.facts(),
        .x_rot = spec.x_rot.facts(),
        .r_logits = spec.r_logits.facts(),
        .sg_logit = spec.sg_logit.facts(),
    });
    const v = try op_contract.validate(&ROT_ROUTER_GATE_CONTRACT, .metal, &facts, {});

    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, ROT_ROUTER_GATE_BUNDLE);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < TG_THREADS) {
        return error.OccupancyFloorFailed;
    }

    const root = graphs.graph_nax_int8_moe_rot_router_gate_k2048_e256_bf16.single;
    const p: graphs.MoeRotRouterGateParams = .{ .m_rows = v.dims.m_rows };
    const grid = [3]u32{ 1 + (ROUTER_E_DIM / 8), v.dims.m_rows, 1 };
    const tg = [3]u32{ TG_THREADS, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(spec.w_r, comptime bufSlot(root, "w_r"));
    try enc.setTensorReadOnly(spec.w_sg, comptime bufSlot(root, "w_sg"));
    try enc.setTensor(spec.x_rot, comptime bufSlot(root, "x_rot"));
    try enc.setTensor(spec.r_logits, comptime bufSlot(root, "r_logits"));
    try enc.setTensor(spec.sg_logit, comptime bufSlot(root, "sg_logit"));
    try enc.setValue(graphs.MoeRotRouterGateParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = graphNameFromBundle(ROT_ROUTER_GATE_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 0,
        },
    };
}

/// `ROT_ROUTER_GATE_CONTRACT` with `w_r` as the checkpoint stores it: `[ROUTER_E_DIM, ROUTER_K_DIM]`, base offset
/// aligned to 16 bytes.
pub const ROT_ROUTER_GATE_EK_CONTRACT: op_contract.OpContract(RotRouterGateArg, dispatch.Route, void, RotRouterGateDims) = .{
    .args = ROT_ROUTER_GATE_CONTRACT.args,
    .kernels = .init(.{ .metal = &.{ROT_ROUTER_GATE_EK_BUNDLE.fn_name_z} }),
    .dims = validateRotRouterGateEkDims,
};

pub const ROT_ROUTER_GATE_EK_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_rot_router_gate_ek_e256_k2048_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_rot_router_gate_ek_e256_k2048_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_rot_router_gate_ek_e256_k2048_bf16_metal_math_mode,
};

pub const RotRouterGateRoute = enum {
    /// `encodeMoeRotRouterGateEk` on the stored `[E, K]` matrix.
    stored,
    /// `encodeMoeRotRouterGate` on the transposed `[K, E]` matrix.
    transposed,
};

/// The router matrices that the caller holds.
pub const RouterLayouts = struct { stored: bool, transposed: bool };

/// Single owner of the kernel choice for `m_rows` input rows: ask it for the launch and for the prewarm at load.
/// The stored matrix wins when the caller holds both: its kernel was faster at 1, 2, 3, 4, 8 and 16 rows (M5 Ultra).
pub fn selectRotRouterGate(have: RouterLayouts, m_rows: u32) error{ InvalidShape, UnservedRouterLayout }!RotRouterGateRoute {
    if (m_rows == 0 or m_rows > ROUTER_MAX_M) return error.InvalidShape;
    if (have.stored) return .stored;
    if (have.transposed) return .transposed;
    return error.UnservedRouterLayout;
}

/// Compiles the pipeline of `encodeMoeRotRouterGateEk` into `cache`; call it at load for `rt_jit == 0`.
pub fn prewarmMoeRotRouterGateEk(dev: qs.Device, cache: *qs.PipelineCache) dispatch.DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, ROT_ROUTER_GATE_EK_BUNDLE);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < SIMD_WIDTH) return error.OccupancyFloorFailed;
    return pso;
}

/// `encodeMoeRotRouterGate` on the stored `[ROUTER_E_DIM, ROUTER_K_DIM]` router matrix: the same outputs bit for
/// bit, and the same ordering contract. One threadgroup of 32 threads reads one matrix row, so one input row
/// launches 265 threadgroups instead of 33.
pub fn encodeMoeRotRouterGateEk(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: RotRouterGateSpec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const facts: op_contract.Facts(RotRouterGateArg) = .init(.{
        .x_in = spec.x_in.facts(),
        .w_r = spec.w_r.facts(),
        .w_sg = spec.w_sg.facts(),
        .x_rot = spec.x_rot.facts(),
        .r_logits = spec.r_logits.facts(),
        .sg_logit = spec.sg_logit.facts(),
    });
    const v = try op_contract.validate(&ROT_ROUTER_GATE_EK_CONTRACT, .metal, &facts, {});
    const pso = try prewarmMoeRotRouterGateEk(dev, cache);

    const root = graphs.graph_nax_int8_moe_rot_router_gate_ek_e256_k2048_bf16.single;
    const grid = [3]u32{ ROUTER_K_DIM / 256 + 1 + ROUTER_E_DIM, v.dims.m_rows, 1 };
    const tg = [3]u32{ SIMD_WIDTH, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(spec.w_r, comptime bufSlot(root, "w_r"));
    try enc.setTensorReadOnly(spec.w_sg, comptime bufSlot(root, "w_sg"));
    try enc.setTensor(spec.x_rot, comptime bufSlot(root, "x_rot"));
    try enc.setTensor(spec.r_logits, comptime bufSlot(root, "r_logits"));
    try enc.setTensor(spec.sg_logit, comptime bufSlot(root, "sg_logit"));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = graphNameFromBundle(ROT_ROUTER_GATE_EK_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 0,
        },
    };
}

// ── 3. `mlxserve_moe_router_softmax` (`L29`: NE=256, NK=8, TG=256, NORM=1, BF16) ──

pub const RouterSoftmaxSpec = struct {
    /// Router logits `[M, 256]`, BF16, row-contiguous (`1 <= M <= ROUTER_MAX_M`).
    logits: qs.Tensor,
    /// Selected top-8 expert indices `[M, 8]`, U32, row-contiguous.
    inds: qs.Tensor,
    /// Normalized top-8 routing weights `[M, 8]`, BF16, row-contiguous.
    scores: qs.Tensor,
};

pub const RouterSoftmaxArg = enum(u8) { logits, inds, scores };

pub const RouterSoftmaxDims = struct {
    m_rows: u32,
};

fn validateRouterSoftmaxDims(
    facts: *const op_contract.Facts(RouterSoftmaxArg),
    _: void,
) op_contract.Error!op_contract.Need(RouterSoftmaxArg, RouterSoftmaxDims) {
    const lf = facts.get(.logits) orelse return error.InvalidShape;
    const inf = facts.get(.inds) orelse return error.InvalidShape;
    const scf = facts.get(.scores) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(lf.shape[0]);
    if (m > ROUTER_MAX_M) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(lf.shape[1]) != ROUTER_E_DIM) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(inf.shape[0]) != m or
        try op_contract.checkedPosDimU32(inf.shape[1]) != SUPPORTED_TOPK)
    {
        return error.InvalidShape;
    }
    if (try op_contract.checkedPosDimU32(scf.shape[0]) != m or
        try op_contract.checkedPosDimU32(scf.shape[1]) != SUPPORTED_TOPK)
    {
        return error.InvalidShape;
    }

    return .{
        .dims = .{ .m_rows = m },
        .elems = .init(.{
            .logits = try op_contract.checkedMulU64(m, ROUTER_E_DIM),
            .inds = try op_contract.checkedMulU64(m, SUPPORTED_TOPK),
            .scores = try op_contract.checkedMulU64(m, SUPPORTED_TOPK),
        }),
    };
}

/// Fail-closed contract for `nax_int8_moe_router_softmax_e256_k8_bf16` (`L29`).
/// Caller MUST place `enc.memoryBarrierBuffers()` before calling `encodeMoeRouterSoftmax`
/// whenever `logits` was written earlier in the same compute encoder.
pub const ROUTER_SOFTMAX_CONTRACT: op_contract.OpContract(RouterSoftmaxArg, dispatch.Route, void, RouterSoftmaxDims) = .{
    .args = .init(.{
        .logits = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .inds = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .scores = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_moe_router_softmax_e256_k8_bf16_metal_fn} }),
    .dims = validateRouterSoftmaxDims,
};

pub const ROUTER_SOFTMAX_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_router_softmax_e256_k8_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_router_softmax_e256_k8_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_router_softmax_e256_k8_bf16_metal_math_mode,
};

/// Encodes `nax_int8_moe_router_softmax_e256_k8_bf16` (`L29`) on `enc` (zero scalar params).
/// Ordering contract: caller MUST issue `enc.memoryBarrierBuffers()` before this call if `logits`
/// was written earlier in the same compute encoder, and after before reading `inds` or `scores`.
pub fn encodeMoeRouterSoftmax(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: RouterSoftmaxSpec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const facts: op_contract.Facts(RouterSoftmaxArg) = .init(.{
        .logits = spec.logits.facts(),
        .inds = spec.inds.facts(),
        .scores = spec.scores.facts(),
    });
    const v = try op_contract.validate(&ROUTER_SOFTMAX_CONTRACT, .metal, &facts, {});

    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, ROUTER_SOFTMAX_BUNDLE);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < TG_THREADS) {
        return error.OccupancyFloorFailed;
    }

    const root = graphs.graph_nax_int8_moe_router_softmax_e256_k8_bf16.single;
    const grid = [3]u32{ 1, v.dims.m_rows, 1 };
    const tg = [3]u32{ TG_THREADS, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.logits, comptime bufSlot(root, "logits"));
    try enc.setTensor(spec.inds, comptime bufSlot(root, "inds"));
    try enc.setTensor(spec.scores, comptime bufSlot(root, "scores"));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = graphNameFromBundle(ROUTER_SOFTMAX_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = graphs.ROUTER_SOFTMAX_SMEM_BYTES,
        },
    };
}

// ── 4. `mlxserve_moe_router_softmax_gate` (`L12`: GK=2048, NE=256, NK=8, TG=256, NORM=1, BF16) ──

pub const RouterSoftmaxGateSpec = struct {
    /// Router logits `[M, 256]`, BF16, row-contiguous (`1 <= M <= ROUTER_MAX_M`).
    logits: qs.Tensor,
    /// Shared-expert gate input `[M, 2048]`, BF16, row-contiguous.
    gx: qs.Tensor,
    /// Shared-expert gate weight `[2048]` or `[2048, 1]`, BF16, row-contiguous.
    gw: qs.Tensor,
    /// Selected top-8 expert indices `[M, 8]`, U32, row-contiguous.
    inds: qs.Tensor,
    /// Normalized top-8 routing weights `[M, 8]`, BF16, row-contiguous.
    scores: qs.Tensor,
    /// Shared-expert gate logit `[M]` or `[M, 1]`, BF16, row-contiguous.
    glogit: qs.Tensor,
};

pub const RouterSoftmaxGateArg = enum(u8) { logits, gx, gw, inds, scores, glogit };

fn validateRouterSoftmaxGateDims(
    facts: *const op_contract.Facts(RouterSoftmaxGateArg),
    _: void,
) op_contract.Error!op_contract.Need(RouterSoftmaxGateArg, RouterSoftmaxDims) {
    const lf = facts.get(.logits) orelse return error.InvalidShape;
    const gxf = facts.get(.gx) orelse return error.InvalidShape;
    const gwf = facts.get(.gw) orelse return error.InvalidShape;
    const inf = facts.get(.inds) orelse return error.InvalidShape;
    const scf = facts.get(.scores) orelse return error.InvalidShape;
    const glf = facts.get(.glogit) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(lf.shape[0]);
    if (m > ROUTER_MAX_M) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(lf.shape[1]) != ROUTER_E_DIM) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(gxf.shape[0]) != m or
        try op_contract.checkedPosDimU32(gxf.shape[1]) != ROUTER_K_DIM)
    {
        return error.InvalidShape;
    }
    if (try op_contract.checkedPosDimU32(gwf.shape[0]) != ROUTER_K_DIM) return error.InvalidShape;
    if (gwf.ndim == 2 and try op_contract.checkedPosDimU32(gwf.shape[1]) != 1) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(inf.shape[0]) != m or
        try op_contract.checkedPosDimU32(inf.shape[1]) != SUPPORTED_TOPK)
    {
        return error.InvalidShape;
    }
    if (try op_contract.checkedPosDimU32(scf.shape[0]) != m or
        try op_contract.checkedPosDimU32(scf.shape[1]) != SUPPORTED_TOPK)
    {
        return error.InvalidShape;
    }
    if (try op_contract.checkedPosDimU32(glf.shape[0]) != m) return error.InvalidShape;
    if (glf.ndim == 2 and try op_contract.checkedPosDimU32(glf.shape[1]) != 1) return error.InvalidShape;

    return .{
        .dims = .{ .m_rows = m },
        .elems = .init(.{
            .logits = try op_contract.checkedMulU64(m, ROUTER_E_DIM),
            .gx = try op_contract.checkedMulU64(m, ROUTER_K_DIM),
            .gw = ROUTER_K_DIM,
            .inds = try op_contract.checkedMulU64(m, SUPPORTED_TOPK),
            .scores = try op_contract.checkedMulU64(m, SUPPORTED_TOPK),
            .glogit = m,
        }),
    };
}

/// Fail-closed contract for `nax_int8_moe_router_softmax_gate_k2048_e256_k8_bf16` (`L12`).
/// Caller MUST place `enc.memoryBarrierBuffers()` before calling `encodeMoeRouterSoftmaxGate`
/// whenever `logits`, `gx`, or `gw` was written earlier in the same compute encoder.
pub const ROUTER_SOFTMAX_GATE_CONTRACT: op_contract.OpContract(RouterSoftmaxGateArg, dispatch.Route, void, RouterSoftmaxDims) = .{
    .args = .init(.{
        .logits = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .gx = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .gw = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .inds = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .scores = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .glogit = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_moe_router_softmax_gate_k2048_e256_k8_bf16_metal_fn} }),
    .dims = validateRouterSoftmaxGateDims,
};

pub const ROUTER_SOFTMAX_GATE_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_router_softmax_gate_k2048_e256_k8_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_router_softmax_gate_k2048_e256_k8_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_router_softmax_gate_k2048_e256_k8_bf16_metal_math_mode,
};

/// Encodes `nax_int8_moe_router_softmax_gate_k2048_e256_k8_bf16` (`L12`) on `enc` (zero scalar params).
/// Ordering contract: caller MUST issue `enc.memoryBarrierBuffers()` before this call if `logits`,
/// `gx`, or `gw` was written earlier in the same compute encoder, and after before reading outputs.
pub fn encodeMoeRouterSoftmaxGate(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: RouterSoftmaxGateSpec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const facts: op_contract.Facts(RouterSoftmaxGateArg) = .init(.{
        .logits = spec.logits.facts(),
        .gx = spec.gx.facts(),
        .gw = spec.gw.facts(),
        .inds = spec.inds.facts(),
        .scores = spec.scores.facts(),
        .glogit = spec.glogit.facts(),
    });
    const v = try op_contract.validate(&ROUTER_SOFTMAX_GATE_CONTRACT, .metal, &facts, {});

    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, ROUTER_SOFTMAX_GATE_BUNDLE);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < TG_THREADS) {
        return error.OccupancyFloorFailed;
    }

    const root = graphs.graph_nax_int8_moe_router_softmax_gate_k2048_e256_k8_bf16.single;
    const grid = [3]u32{ 1, v.dims.m_rows, 1 };
    const tg = [3]u32{ TG_THREADS, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.logits, comptime bufSlot(root, "logits"));
    try enc.setTensorReadOnly(spec.gx, comptime bufSlot(root, "gx"));
    try enc.setTensorReadOnly(spec.gw, comptime bufSlot(root, "gw"));
    try enc.setTensor(spec.inds, comptime bufSlot(root, "inds"));
    try enc.setTensor(spec.scores, comptime bufSlot(root, "scores"));
    try enc.setTensor(spec.glogit, comptime bufSlot(root, "glogit"));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = graphNameFromBundle(ROUTER_SOFTMAX_GATE_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = graphs.ROUTER_SOFTMAX_GATE_SMEM_BYTES,
        },
    };
}

// ── 5a. `hint8_moe_group_small_m_desc` (E=256, 1..1024 pairs, row-order grouped route) ──

pub const GroupSmallMSpec = struct {
    /// Flattened expert indices `[total_pairs]`, U32, row-contiguous (`1 <= total_pairs <= MAX_SMALL_M_PAIRS`).
    inds: qs.Tensor,
    /// Unique active expert IDs sorted descending by count `[max_u]`, U32 (`max_u = min(256, total_pairs)`).
    active_exp: qs.Tensor,
    /// Exclusive prefix offsets per active expert `[max_u + 1]`, U32.
    exp_off: qs.Tensor,
    /// Scalar count of active experts `[1]`, U32.
    num_active: qs.Tensor,
    /// Deterministic ascending-pair permutation `[total_pairs]`, U32.
    sorted_pair: qs.Tensor,
};

pub const GroupSmallMArg = enum(u8) { inds, active_exp, exp_off, num_active, sorted_pair };

pub const GroupSmallMDims = struct {
    total_pairs: u32,
    max_u: u32,
};

fn validateGroupSmallMDims(
    facts: *const op_contract.Facts(GroupSmallMArg),
    _: void,
) op_contract.Error!op_contract.Need(GroupSmallMArg, GroupSmallMDims) {
    const indf = facts.get(.inds) orelse return error.InvalidShape;
    const aef = facts.get(.active_exp) orelse return error.InvalidShape;
    const eof = facts.get(.exp_off) orelse return error.InvalidShape;
    const naf = facts.get(.num_active) orelse return error.InvalidShape;
    const spf = facts.get(.sorted_pair) orelse return error.InvalidShape;

    const total_pairs = try op_contract.checkedPosDimU32(indf.shape[0]);
    if (total_pairs > MAX_SMALL_M_PAIRS) return error.InvalidShape;
    const max_u: u32 = @min(MAX_EXPERTS, total_pairs);

    if (try op_contract.checkedPosDimU32(aef.shape[0]) != max_u) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(eof.shape[0]) != max_u + 1) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(naf.shape[0]) != 1) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(spf.shape[0]) != total_pairs) return error.InvalidShape;

    return .{
        .dims = .{ .total_pairs = total_pairs, .max_u = max_u },
        .elems = .init(.{
            .inds = total_pairs,
            .active_exp = max_u,
            .exp_off = max_u + 1,
            .num_active = 1,
            .sorted_pair = total_pairs,
        }),
    };
}

/// Fail-closed contract for `nax_int8_moe_group_small_m_desc_e256`.
/// Caller MUST place `enc.memoryBarrierBuffers()` before calling `encodeMoeGroupSmallMDesc`
/// whenever `inds` was written earlier in the same compute encoder.
pub const GROUP_SMALL_M_CONTRACT: op_contract.OpContract(GroupSmallMArg, dispatch.Route, void, GroupSmallMDims) = .{
    .args = .init(.{
        .inds = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .active_exp = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .exp_off = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .num_active = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .sorted_pair = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_moe_group_small_m_desc_e256_metal_fn} }),
    .dims = validateGroupSmallMDims,
};

pub const GROUP_SMALL_M_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_group_small_m_desc_e256_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_group_small_m_desc_e256_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_group_small_m_desc_e256_metal_math_mode,
};

/// Encodes `nax_int8_moe_group_small_m_desc_e256` with a caller-prewarmed PSO.
pub fn encodeMoeGroupSmallMDescWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: GroupSmallMSpec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const facts: op_contract.Facts(GroupSmallMArg) = .init(.{
        .inds = spec.inds.facts(),
        .active_exp = spec.active_exp.facts(),
        .exp_off = spec.exp_off.facts(),
        .num_active = spec.num_active.facts(),
        .sorted_pair = spec.sorted_pair.facts(),
    });
    const v = try op_contract.validate(&GROUP_SMALL_M_CONTRACT, .metal, &facts, {});
    if (pso.kernel_id != op_contract.kernelId(GROUP_SMALL_M_BUNDLE.fn_name_z)) return error.UnvalidatedDispatch;
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < TG_THREADS) {
        return error.OccupancyFloorFailed;
    }

    const root = graphs.graph_nax_int8_moe_group_small_m_desc_e256.single;
    const p: graphs.MoeGroupSmallMParams = .{ .total_pairs = v.dims.total_pairs };
    const grid = [3]u32{ 1, 1, 1 };
    const tg = [3]u32{ TG_THREADS, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.inds, comptime bufSlot(root, "inds"));
    try enc.setTensor(spec.active_exp, comptime bufSlot(root, "active_exp"));
    try enc.setTensor(spec.exp_off, comptime bufSlot(root, "exp_off"));
    try enc.setTensor(spec.num_active, comptime bufSlot(root, "num_active"));
    try enc.setTensor(spec.sorted_pair, comptime bufSlot(root, "sorted_pair"));
    try enc.setValue(graphs.MoeGroupSmallMParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = graphNameFromBundle(GROUP_SMALL_M_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = graphs.ROUTE_SMALL_M_SMEM_BYTES,
        },
    };
}

/// Encodes `nax_int8_moe_group_small_m_desc_e256` on `enc`.
/// Ordering contract: caller MUST issue `enc.memoryBarrierBuffers()` before this call if `inds`
/// was written earlier in the same compute encoder, and after before consuming grouped outputs.
pub fn encodeMoeGroupSmallMDesc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: GroupSmallMSpec,
) dispatch.DispatchError!dispatch.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, GROUP_SMALL_M_BUNDLE);
    return encodeMoeGroupSmallMDescWithPso(enc, pso, spec);
}

// ── 5. `hint4l_moe_group_small_m_hybrid` (`L164`: E=256, T_HOT=4, 1..8192 pairs) ──

pub const GroupSmallMHybridSpec = struct {
    /// Flattened expert indices `[total_pairs]`, U32, row-contiguous (`1 <= total_pairs <= MAX_HYBRID_PAIRS`).
    inds: qs.Tensor,
    /// Unique active expert IDs sorted descending by count `[max_u]`, U32 (`max_u = min(256, total_pairs)`).
    active_exp: qs.Tensor,
    /// Exclusive prefix offsets per active expert `[max_u + 1]`, U32.
    exp_off: qs.Tensor,
    /// Scalar count of active experts `[1]`, U32.
    num_active: qs.Tensor,
    /// Deterministic ascending-pair permutation `[total_pairs]`, U32.
    sorted_pair: qs.Tensor,
    /// Inverse pair map `[total_pairs]`, U32 (`0` for OOB expert IDs `>= 256`).
    inv_pair: qs.Tensor,
    /// Hot-expert 64-pair tile descriptors `[max_hot_tiles, 4]`, U32, 16-byte base-aligned for `uint4` stores.
    hot_tiles: qs.Tensor,
    /// `[2]`, U32: `[0] = num_hot_experts`, `[1] = num_hot_tiles`.
    hot_meta: qs.Tensor,
};

pub const GroupSmallMHybridArg = enum(u8) { inds, active_exp, exp_off, num_active, sorted_pair, inv_pair, hot_tiles, hot_meta };

pub const GroupSmallMHybridDims = struct {
    total_pairs: u32,
    max_u: u32,
    max_hot_tiles: u32,
};

fn validateGroupSmallMHybridDims(
    facts: *const op_contract.Facts(GroupSmallMHybridArg),
    _: void,
) op_contract.Error!op_contract.Need(GroupSmallMHybridArg, GroupSmallMHybridDims) {
    const indf = facts.get(.inds) orelse return error.InvalidShape;
    const aef = facts.get(.active_exp) orelse return error.InvalidShape;
    const eof = facts.get(.exp_off) orelse return error.InvalidShape;
    const naf = facts.get(.num_active) orelse return error.InvalidShape;
    const spf = facts.get(.sorted_pair) orelse return error.InvalidShape;
    const ipf = facts.get(.inv_pair) orelse return error.InvalidShape;
    const htf = facts.get(.hot_tiles) orelse return error.InvalidShape;
    const hmf = facts.get(.hot_meta) orelse return error.InvalidShape;

    const total_pairs = try op_contract.checkedPosDimU32(indf.shape[0]);
    if (total_pairs > MAX_HYBRID_PAIRS) return error.InvalidShape;
    const max_u: u32 = @min(MAX_EXPERTS, total_pairs);
    const max_ht: u32 = hybridMaxHotTiles(total_pairs);

    if (try op_contract.checkedPosDimU32(aef.shape[0]) != max_u) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(eof.shape[0]) != max_u + 1) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(naf.shape[0]) != 1) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(spf.shape[0]) != total_pairs) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(ipf.shape[0]) != total_pairs) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(htf.shape[0]) != max_ht or
        try op_contract.checkedPosDimU32(htf.shape[1]) != 4)
    {
        return error.InvalidShape;
    }
    if (try op_contract.checkedPosDimU32(hmf.shape[0]) != 2) return error.InvalidShape;
    // `((device uint4*)hot_tiles)[dst_t]` requires 16-byte aligned base offset.
    if (!op_contract.isByteOffsetAligned(htf, 16)) return error.InvalidShape;

    return .{
        .dims = .{ .total_pairs = total_pairs, .max_u = max_u, .max_hot_tiles = max_ht },
        .elems = .init(.{
            .inds = total_pairs,
            .active_exp = max_u,
            .exp_off = max_u + 1,
            .num_active = 1,
            .sorted_pair = total_pairs,
            .inv_pair = total_pairs,
            .hot_tiles = try op_contract.checkedMulU64(max_ht, 4),
            .hot_meta = 2,
        }),
    };
}

/// Fail-closed contract for `nax_int8_moe_group_small_m_hybrid_e256_th4` (`L164`).
/// Caller MUST place `enc.memoryBarrierBuffers()` before calling `encodeMoeGroupSmallMHybrid`
/// whenever `inds` was written earlier in the same compute encoder.
pub const GROUP_SMALL_M_HYBRID_CONTRACT: op_contract.OpContract(GroupSmallMHybridArg, dispatch.Route, void, GroupSmallMHybridDims) = .{
    .args = .init(.{
        .inds = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .active_exp = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .exp_off = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .num_active = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .sorted_pair = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .inv_pair = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .hot_tiles = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .hot_meta = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_moe_group_small_m_hybrid_e256_th4_metal_fn} }),
    .dims = validateGroupSmallMHybridDims,
};

pub const GROUP_SMALL_M_HYBRID_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_group_small_m_hybrid_e256_th4_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_group_small_m_hybrid_e256_th4_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_group_small_m_hybrid_e256_th4_metal_math_mode,
};

/// Encodes `nax_int8_moe_group_small_m_hybrid_e256_th4` (`L164`) on `enc`.
/// Ordering contract: caller MUST issue `enc.memoryBarrierBuffers()` before this call if `inds`
/// was written earlier in the same compute encoder, and after before consuming grouped outputs.
pub fn encodeMoeGroupSmallMHybrid(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: GroupSmallMHybridSpec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const facts: op_contract.Facts(GroupSmallMHybridArg) = .init(.{
        .inds = spec.inds.facts(),
        .active_exp = spec.active_exp.facts(),
        .exp_off = spec.exp_off.facts(),
        .num_active = spec.num_active.facts(),
        .sorted_pair = spec.sorted_pair.facts(),
        .inv_pair = spec.inv_pair.facts(),
        .hot_tiles = spec.hot_tiles.facts(),
        .hot_meta = spec.hot_meta.facts(),
    });
    const v = try op_contract.validate(&GROUP_SMALL_M_HYBRID_CONTRACT, .metal, &facts, {});

    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, GROUP_SMALL_M_HYBRID_BUNDLE);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < TG_THREADS) {
        return error.OccupancyFloorFailed;
    }

    const root = graphs.graph_nax_int8_moe_group_small_m_hybrid_e256_th4.single;
    const p: graphs.MoeGroupSmallMParams = .{ .total_pairs = v.dims.total_pairs };
    const grid = [3]u32{ 1, 1, 1 };
    const tg = [3]u32{ TG_THREADS, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.inds, comptime bufSlot(root, "inds"));
    try enc.setTensor(spec.active_exp, comptime bufSlot(root, "active_exp"));
    try enc.setTensor(spec.exp_off, comptime bufSlot(root, "exp_off"));
    try enc.setTensor(spec.num_active, comptime bufSlot(root, "num_active"));
    try enc.setTensor(spec.sorted_pair, comptime bufSlot(root, "sorted_pair"));
    try enc.setTensor(spec.inv_pair, comptime bufSlot(root, "inv_pair"));
    try enc.setTensor(spec.hot_tiles, comptime bufSlot(root, "hot_tiles"));
    try enc.setTensor(spec.hot_meta, comptime bufSlot(root, "hot_meta"));
    try enc.setValue(graphs.MoeGroupSmallMParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = graphNameFromBundle(GROUP_SMALL_M_HYBRID_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = graphs.ROUTE_HYBRID_SMEM_BYTES,
        },
    };
}

// ── Host Fail-Closed Contract Tests (0 GPU calls) ───────────────────────────

fn fakeFacts(id: usize, dims: []const usize, dt: op_contract.DType) op_contract.ArgFacts {
    return dispatch.makeFakeFacts(dims, dt, id);
}

test "moe_route_gate: comptime ABI slots and single-owner dimensions" {
    const rrg_root = graphs.graph_nax_int8_moe_rot_router_gate_k2048_e256_bf16.single;
    try std.testing.expectEqual(@as(u32, 0), comptime bufSlot(rrg_root, "x_in"));
    try std.testing.expectEqual(@as(u32, 1), comptime bufSlot(rrg_root, "w_r"));
    try std.testing.expectEqual(@as(u32, 2), comptime bufSlot(rrg_root, "w_sg"));
    try std.testing.expectEqual(@as(u32, 3), comptime bufSlot(rrg_root, "r_logits"));
    try std.testing.expectEqual(@as(u32, 4), comptime bufSlot(rrg_root, "sg_logit"));
    try std.testing.expectEqual(@as(u32, 5), comptime bufSlot(rrg_root, "x_rot"));
    try std.testing.expectEqual(@as(u32, 6), comptime paramsSlot(rrg_root));

    const rs_root = graphs.graph_nax_int8_moe_router_softmax_e256_k8_bf16.single;
    const rs_abi = comptime fusion.params.deriveRootAbiLayout(rs_root, .metal);
    try std.testing.expectEqual(@as(u32, 0), comptime bufSlot(rs_root, "logits"));
    try std.testing.expectEqual(@as(u32, 1), comptime bufSlot(rs_root, "inds"));
    try std.testing.expectEqual(@as(u32, 2), comptime bufSlot(rs_root, "scores"));
    try std.testing.expect(!rs_abi.hasParamsBinding());
    try std.testing.expectEqual(@as(usize, 3), rs_abi.buffers.len);
    try std.testing.expectEqual(fusion.contract.AddrSpace.constant, rs_abi.buffers[0].addr_space);

    const rsg_root = graphs.graph_nax_int8_moe_router_softmax_gate_k2048_e256_k8_bf16.single;
    const rsg_abi = comptime fusion.params.deriveRootAbiLayout(rsg_root, .metal);
    try std.testing.expectEqual(@as(u32, 0), comptime bufSlot(rsg_root, "logits"));
    try std.testing.expectEqual(@as(u32, 1), comptime bufSlot(rsg_root, "gx"));
    try std.testing.expectEqual(@as(u32, 2), comptime bufSlot(rsg_root, "gw"));
    try std.testing.expectEqual(@as(u32, 3), comptime bufSlot(rsg_root, "inds"));
    try std.testing.expectEqual(@as(u32, 4), comptime bufSlot(rsg_root, "scores"));
    try std.testing.expectEqual(@as(u32, 5), comptime bufSlot(rsg_root, "glogit"));
    try std.testing.expect(!rsg_abi.hasParamsBinding());
    try std.testing.expectEqual(@as(usize, 6), rsg_abi.buffers.len);
    try std.testing.expectEqual(fusion.contract.AddrSpace.constant, rsg_abi.buffers[0].addr_space);
    try std.testing.expectEqual(fusion.contract.AddrSpace.device_global, rsg_abi.buffers[1].addr_space);
    try std.testing.expectEqual(fusion.contract.AddrSpace.constant, rsg_abi.buffers[2].addr_space);

    const gsm_root = graphs.graph_nax_int8_moe_group_small_m_desc_e256.single;
    try std.testing.expectEqual(@as(u32, 0), comptime bufSlot(gsm_root, "inds"));
    try std.testing.expectEqual(@as(u32, 1), comptime bufSlot(gsm_root, "active_exp"));
    try std.testing.expectEqual(@as(u32, 2), comptime bufSlot(gsm_root, "exp_off"));
    try std.testing.expectEqual(@as(u32, 3), comptime bufSlot(gsm_root, "num_active"));
    try std.testing.expectEqual(@as(u32, 4), comptime bufSlot(gsm_root, "sorted_pair"));
    try std.testing.expectEqual(@as(u32, 5), comptime paramsSlot(gsm_root));

    const hyb_root = graphs.graph_nax_int8_moe_group_small_m_hybrid_e256_th4.single;
    try std.testing.expectEqual(@as(u32, 0), comptime bufSlot(hyb_root, "inds"));
    try std.testing.expectEqual(@as(u32, 6), comptime bufSlot(hyb_root, "hot_tiles"));
    try std.testing.expectEqual(@as(u32, 7), comptime bufSlot(hyb_root, "hot_meta"));
    try std.testing.expectEqual(@as(u32, 8), comptime paramsSlot(hyb_root));
}

test "moe_route_gate: ROT_ROUTER_GATE_CONTRACT accepts M=1..16 K=2048 E=256 bf16 and refuses M=17, wrong K/E/dtype, aliasing" {
    const ok_facts: op_contract.Facts(RotRouterGateArg) = .init(.{
        .x_in = fakeFacts(1, &.{ 3, ROUTER_K_DIM }, .bfloat16),
        .w_r = fakeFacts(2, &.{ ROUTER_K_DIM, ROUTER_E_DIM }, .bfloat16),
        .w_sg = fakeFacts(3, &.{ ROUTER_K_DIM, 1 }, .bfloat16),
        .x_rot = fakeFacts(4, &.{ 3, ROUTER_K_DIM }, .bfloat16),
        .r_logits = fakeFacts(5, &.{ 3, ROUTER_E_DIM }, .bfloat16),
        .sg_logit = fakeFacts(6, &.{ 3, 1 }, .bfloat16),
    });
    const v = try op_contract.validate(&ROT_ROUTER_GATE_CONTRACT, .metal, &ok_facts, {});
    try std.testing.expectEqual(@as(u32, 3), v.dims.m_rows);

    const bad_m: op_contract.Facts(RotRouterGateArg) = .init(.{
        .x_in = fakeFacts(1, &.{ ROUTER_MAX_M + 1, ROUTER_K_DIM }, .bfloat16),
        .w_r = fakeFacts(2, &.{ ROUTER_K_DIM, ROUTER_E_DIM }, .bfloat16),
        .w_sg = fakeFacts(3, &.{ ROUTER_K_DIM, 1 }, .bfloat16),
        .x_rot = fakeFacts(4, &.{ ROUTER_MAX_M + 1, ROUTER_K_DIM }, .bfloat16),
        .r_logits = fakeFacts(5, &.{ ROUTER_MAX_M + 1, ROUTER_E_DIM }, .bfloat16),
        .sg_logit = fakeFacts(6, &.{ ROUTER_MAX_M + 1, 1 }, .bfloat16),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROT_ROUTER_GATE_CONTRACT, .metal, &bad_m, {}));

    var bad_k = ok_facts;
    bad_k.set(.x_in, fakeFacts(1, &.{ 3, 1024 }, .bfloat16));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROT_ROUTER_GATE_CONTRACT, .metal, &bad_k, {}));

    var bad_dt = ok_facts;
    bad_dt.set(.x_rot, fakeFacts(4, &.{ 3, ROUTER_K_DIM }, .float32));
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&ROT_ROUTER_GATE_CONTRACT, .metal, &bad_dt, {}));

    var aliased = ok_facts;
    aliased.set(.x_rot, fakeFacts(1, &.{ 3, ROUTER_K_DIM }, .bfloat16));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROT_ROUTER_GATE_CONTRACT, .metal, &aliased, {}));

    // Misaligned 8-byte views on `x_in`, `w_sg`, `x_rot` must be refused (16-byte `uint4` accesses).
    var x_unaligned = fakeFacts(1, &.{ 3, ROUTER_K_DIM }, .bfloat16);
    x_unaligned.byte_offset = 8;
    var bad_align_x = ok_facts;
    bad_align_x.set(.x_in, x_unaligned);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROT_ROUTER_GATE_CONTRACT, .metal, &bad_align_x, {}));

    var wsg_unaligned = fakeFacts(3, &.{ ROUTER_K_DIM, 1 }, .bfloat16);
    wsg_unaligned.byte_offset = 8;
    var bad_align_wsg = ok_facts;
    bad_align_wsg.set(.w_sg, wsg_unaligned);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROT_ROUTER_GATE_CONTRACT, .metal, &bad_align_wsg, {}));

    var xrot_unaligned = fakeFacts(4, &.{ 3, ROUTER_K_DIM }, .bfloat16);
    xrot_unaligned.byte_offset = 8;
    var bad_align_xrot = ok_facts;
    bad_align_xrot.set(.x_rot, xrot_unaligned);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROT_ROUTER_GATE_CONTRACT, .metal, &bad_align_xrot, {}));
}

test "moe_route_gate: ROT_ROUTER_GATE_EK_CONTRACT takes the stored [E, K] matrix and refuses the transposed one" {
    const root = graphs.graph_nax_int8_moe_rot_router_gate_ek_e256_k2048_bf16.single;
    const abi = comptime fusion.params.deriveRootAbiLayout(root, .metal);
    try std.testing.expect(!abi.hasParamsBinding());
    try std.testing.expectEqual(@as(usize, 6), abi.buffers.len);

    for ([_]u32{ 1, ROUTER_MAX_M }) |m| {
        const ok: op_contract.Facts(RotRouterGateArg) = .init(.{
            .x_in = fakeFacts(1, &.{ m, ROUTER_K_DIM }, .bfloat16),
            .w_r = fakeFacts(2, &.{ ROUTER_E_DIM, ROUTER_K_DIM }, .bfloat16),
            .w_sg = fakeFacts(3, &.{ ROUTER_K_DIM, 1 }, .bfloat16),
            .x_rot = fakeFacts(4, &.{ m, ROUTER_K_DIM }, .bfloat16),
            .r_logits = fakeFacts(5, &.{ m, ROUTER_E_DIM }, .bfloat16),
            .sg_logit = fakeFacts(6, &.{ m, 1 }, .bfloat16),
        });
        const v = try op_contract.validate(&ROT_ROUTER_GATE_EK_CONTRACT, .metal, &ok, {});
        try std.testing.expectEqual(m, v.dims.m_rows);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROT_ROUTER_GATE_CONTRACT, .metal, &ok, {}));

        var transposed = ok;
        transposed.set(.w_r, fakeFacts(2, &.{ ROUTER_K_DIM, ROUTER_E_DIM }, .bfloat16));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROT_ROUTER_GATE_EK_CONTRACT, .metal, &transposed, {}));

        var w_r_unaligned = fakeFacts(2, &.{ ROUTER_E_DIM, ROUTER_K_DIM }, .bfloat16);
        w_r_unaligned.byte_offset = 8;
        var unaligned = ok;
        unaligned.set(.w_r, w_r_unaligned);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROT_ROUTER_GATE_EK_CONTRACT, .metal, &unaligned, {}));

        var aliased = ok;
        aliased.set(.r_logits, fakeFacts(1, &.{ m, ROUTER_E_DIM }, .bfloat16));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROT_ROUTER_GATE_EK_CONTRACT, .metal, &aliased, {}));
    }

    for ([_]u32{ 0, ROUTER_MAX_M + 1 }) |m| {
        const bad_m: op_contract.Facts(RotRouterGateArg) = .init(.{
            .x_in = fakeFacts(1, &.{ m, ROUTER_K_DIM }, .bfloat16),
            .w_r = fakeFacts(2, &.{ ROUTER_E_DIM, ROUTER_K_DIM }, .bfloat16),
            .w_sg = fakeFacts(3, &.{ ROUTER_K_DIM, 1 }, .bfloat16),
            .x_rot = fakeFacts(4, &.{ m, ROUTER_K_DIM }, .bfloat16),
            .r_logits = fakeFacts(5, &.{ m, ROUTER_E_DIM }, .bfloat16),
            .sg_logit = fakeFacts(6, &.{ m, 1 }, .bfloat16),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROT_ROUTER_GATE_EK_CONTRACT, .metal, &bad_m, {}));
    }

    var bad_dtype: op_contract.Facts(RotRouterGateArg) = .init(.{
        .x_in = fakeFacts(1, &.{ 1, ROUTER_K_DIM }, .bfloat16),
        .w_r = fakeFacts(2, &.{ ROUTER_E_DIM, ROUTER_K_DIM }, .float16),
        .w_sg = fakeFacts(3, &.{ ROUTER_K_DIM, 1 }, .bfloat16),
        .x_rot = fakeFacts(4, &.{ 1, ROUTER_K_DIM }, .bfloat16),
        .r_logits = fakeFacts(5, &.{ 1, ROUTER_E_DIM }, .bfloat16),
        .sg_logit = fakeFacts(6, &.{ 1, 1 }, .bfloat16),
    });
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&ROT_ROUTER_GATE_EK_CONTRACT, .metal, &bad_dtype, {}));
}

test "moe_route_gate: selectRotRouterGate prefers the stored matrix for every row count" {
    const both: RouterLayouts = .{ .stored = true, .transposed = true };
    const only_stored: RouterLayouts = .{ .stored = true, .transposed = false };
    const only_transposed: RouterLayouts = .{ .stored = false, .transposed = true };

    for (1..ROUTER_MAX_M + 1) |m| {
        try std.testing.expectEqual(RotRouterGateRoute.transposed, try selectRotRouterGate(only_transposed, @intCast(m)));
        try std.testing.expectEqual(RotRouterGateRoute.stored, try selectRotRouterGate(both, @intCast(m)));
        try std.testing.expectEqual(RotRouterGateRoute.stored, try selectRotRouterGate(only_stored, @intCast(m)));
    }
    try std.testing.expectError(error.UnservedRouterLayout, selectRotRouterGate(.{ .stored = false, .transposed = false }, 1));
    try std.testing.expectError(error.InvalidShape, selectRotRouterGate(both, 0));
    try std.testing.expectError(error.InvalidShape, selectRotRouterGate(both, ROUTER_MAX_M + 1));
}

test "moe_route_gate: ROUTER_SOFTMAX_CONTRACT & ROUTER_SOFTMAX_GATE_CONTRACT fail-closed boundaries" {
    // Plain softmax router (L29): M=1..16 accepted, M=0/17, E!=256, K!=8, wrong dtype, aliasing refused.
    const rs_ok: op_contract.Facts(RouterSoftmaxArg) = .init(.{
        .logits = fakeFacts(1, &.{ ROUTER_MAX_M, ROUTER_E_DIM }, .bfloat16),
        .inds = fakeFacts(2, &.{ ROUTER_MAX_M, SUPPORTED_TOPK }, .uint32),
        .scores = fakeFacts(3, &.{ ROUTER_MAX_M, SUPPORTED_TOPK }, .bfloat16),
    });
    const v_rs = try op_contract.validate(&ROUTER_SOFTMAX_CONTRACT, .metal, &rs_ok, {});
    try std.testing.expectEqual(ROUTER_MAX_M, v_rs.dims.m_rows);

    var rs_zero = rs_ok;
    rs_zero.set(.logits, fakeFacts(1, &.{ 0, ROUTER_E_DIM }, .bfloat16));
    rs_zero.set(.inds, fakeFacts(2, &.{ 0, SUPPORTED_TOPK }, .uint32));
    rs_zero.set(.scores, fakeFacts(3, &.{ 0, SUPPORTED_TOPK }, .bfloat16));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTER_SOFTMAX_CONTRACT, .metal, &rs_zero, {}));

    var rs_over = rs_ok;
    rs_over.set(.logits, fakeFacts(1, &.{ ROUTER_MAX_M + 1, ROUTER_E_DIM }, .bfloat16));
    rs_over.set(.inds, fakeFacts(2, &.{ ROUTER_MAX_M + 1, SUPPORTED_TOPK }, .uint32));
    rs_over.set(.scores, fakeFacts(3, &.{ ROUTER_MAX_M + 1, SUPPORTED_TOPK }, .bfloat16));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTER_SOFTMAX_CONTRACT, .metal, &rs_over, {}));

    var rs_bad_e = rs_ok;
    rs_bad_e.set(.logits, fakeFacts(1, &.{ ROUTER_MAX_M, 128 }, .bfloat16));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTER_SOFTMAX_CONTRACT, .metal, &rs_bad_e, {}));

    var rs_bad_k_inds = rs_ok;
    rs_bad_k_inds.set(.inds, fakeFacts(2, &.{ ROUTER_MAX_M, 6 }, .uint32));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTER_SOFTMAX_CONTRACT, .metal, &rs_bad_k_inds, {}));

    var rs_bad_k_scores = rs_ok;
    rs_bad_k_scores.set(.scores, fakeFacts(3, &.{ ROUTER_MAX_M, 6 }, .bfloat16));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTER_SOFTMAX_CONTRACT, .metal, &rs_bad_k_scores, {}));

    var rs_bad_dt = rs_ok;
    rs_bad_dt.set(.logits, fakeFacts(1, &.{ ROUTER_MAX_M, ROUTER_E_DIM }, .float32));
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&ROUTER_SOFTMAX_CONTRACT, .metal, &rs_bad_dt, {}));

    var rs_bad_f16 = rs_ok;
    rs_bad_f16.set(.logits, fakeFacts(1, &.{ ROUTER_MAX_M, ROUTER_E_DIM }, .float16));
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&ROUTER_SOFTMAX_CONTRACT, .metal, &rs_bad_f16, {}));

    var rs_alias = rs_ok;
    rs_alias.set(.scores, fakeFacts(1, &.{ ROUTER_MAX_M, SUPPORTED_TOPK }, .bfloat16));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTER_SOFTMAX_CONTRACT, .metal, &rs_alias, {}));

    // Softmax + gate router (L12): accepts gw [2048,1] or [2048] and glogit [M] or [M,1]; refuses M=0/17, K!=8, f16 gx/gw, bad trailing-1, wrong GK, aliasing.
    const rsg_ok: op_contract.Facts(RouterSoftmaxGateArg) = .init(.{
        .logits = fakeFacts(1, &.{ 12, ROUTER_E_DIM }, .bfloat16),
        .gx = fakeFacts(2, &.{ 12, ROUTER_K_DIM }, .bfloat16),
        .gw = fakeFacts(3, &.{ ROUTER_K_DIM, 1 }, .bfloat16),
        .inds = fakeFacts(4, &.{ 12, SUPPORTED_TOPK }, .uint32),
        .scores = fakeFacts(5, &.{ 12, SUPPORTED_TOPK }, .bfloat16),
        .glogit = fakeFacts(6, &.{12}, .bfloat16),
    });
    const v_rsg = try op_contract.validate(&ROUTER_SOFTMAX_GATE_CONTRACT, .metal, &rsg_ok, {});
    try std.testing.expectEqual(@as(u32, 12), v_rsg.dims.m_rows);

    var rsg_1d = rsg_ok;
    rsg_1d.set(.gw, fakeFacts(3, &.{ROUTER_K_DIM}, .bfloat16));
    rsg_1d.set(.glogit, fakeFacts(6, &.{ 12, 1 }, .bfloat16));
    _ = try op_contract.validate(&ROUTER_SOFTMAX_GATE_CONTRACT, .metal, &rsg_1d, {});

    var rsg_zero = rsg_ok;
    rsg_zero.set(.logits, fakeFacts(1, &.{ 0, ROUTER_E_DIM }, .bfloat16));
    rsg_zero.set(.gx, fakeFacts(2, &.{ 0, ROUTER_K_DIM }, .bfloat16));
    rsg_zero.set(.inds, fakeFacts(4, &.{ 0, SUPPORTED_TOPK }, .uint32));
    rsg_zero.set(.scores, fakeFacts(5, &.{ 0, SUPPORTED_TOPK }, .bfloat16));
    rsg_zero.set(.glogit, fakeFacts(6, &.{0}, .bfloat16));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTER_SOFTMAX_GATE_CONTRACT, .metal, &rsg_zero, {}));

    var rsg_bad_gk = rsg_ok;
    rsg_bad_gk.set(.gx, fakeFacts(2, &.{ 12, 1024 }, .bfloat16));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTER_SOFTMAX_GATE_CONTRACT, .metal, &rsg_bad_gk, {}));

    var rsg_bad_gx_f16 = rsg_ok;
    rsg_bad_gx_f16.set(.gx, fakeFacts(2, &.{ 12, ROUTER_K_DIM }, .float16));
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&ROUTER_SOFTMAX_GATE_CONTRACT, .metal, &rsg_bad_gx_f16, {}));

    var rsg_bad_gw_f16 = rsg_ok;
    rsg_bad_gw_f16.set(.gw, fakeFacts(3, &.{ ROUTER_K_DIM, 1 }, .float16));
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&ROUTER_SOFTMAX_GATE_CONTRACT, .metal, &rsg_bad_gw_f16, {}));

    var rsg_bad_gw_col = rsg_ok;
    rsg_bad_gw_col.set(.gw, fakeFacts(3, &.{ ROUTER_K_DIM, 2 }, .bfloat16));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTER_SOFTMAX_GATE_CONTRACT, .metal, &rsg_bad_gw_col, {}));

    var rsg_bad_gl_col = rsg_ok;
    rsg_bad_gl_col.set(.glogit, fakeFacts(6, &.{ 12, 2 }, .bfloat16));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTER_SOFTMAX_GATE_CONTRACT, .metal, &rsg_bad_gl_col, {}));

    var rsg_bad_k = rsg_ok;
    rsg_bad_k.set(.inds, fakeFacts(4, &.{ 12, 4 }, .uint32));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTER_SOFTMAX_GATE_CONTRACT, .metal, &rsg_bad_k, {}));

    var rsg_bad_m = rsg_ok;
    rsg_bad_m.set(.logits, fakeFacts(1, &.{ ROUTER_MAX_M + 1, ROUTER_E_DIM }, .bfloat16));
    rsg_bad_m.set(.gx, fakeFacts(2, &.{ ROUTER_MAX_M + 1, ROUTER_K_DIM }, .bfloat16));
    rsg_bad_m.set(.inds, fakeFacts(4, &.{ ROUTER_MAX_M + 1, SUPPORTED_TOPK }, .uint32));
    rsg_bad_m.set(.scores, fakeFacts(5, &.{ ROUTER_MAX_M + 1, SUPPORTED_TOPK }, .bfloat16));
    rsg_bad_m.set(.glogit, fakeFacts(6, &.{ROUTER_MAX_M + 1}, .bfloat16));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTER_SOFTMAX_GATE_CONTRACT, .metal, &rsg_bad_m, {}));
}

test "moe_route_gate: GROUP_SMALL_M_HYBRID_CONTRACT accepts 1..8192 pairs and refuses 0, 8193, aliasing, bad hot_tiles, misaligned hot_tiles" {
    const p256: u32 = 256;
    const ht256 = hybridMaxHotTiles(p256);
    try std.testing.expectEqual(@as(u32, 68), ht256);
    const ok256: op_contract.Facts(GroupSmallMHybridArg) = .init(.{
        .inds = fakeFacts(1, &.{p256}, .uint32),
        .active_exp = fakeFacts(2, &.{256}, .uint32),
        .exp_off = fakeFacts(3, &.{257}, .uint32),
        .num_active = fakeFacts(4, &.{1}, .uint32),
        .sorted_pair = fakeFacts(5, &.{p256}, .uint32),
        .inv_pair = fakeFacts(6, &.{p256}, .uint32),
        .hot_tiles = fakeFacts(7, &.{ ht256, 4 }, .uint32),
        .hot_meta = fakeFacts(8, &.{2}, .uint32),
    });
    const v256 = try op_contract.validate(&GROUP_SMALL_M_HYBRID_CONTRACT, .metal, &ok256, {});
    try std.testing.expectEqual(p256, v256.dims.total_pairs);
    try std.testing.expectEqual(ht256, v256.dims.max_hot_tiles);

    // P = 0 refused.
    var bad_zero = ok256;
    bad_zero.set(.inds, fakeFacts(1, &.{0}, .uint32));
    bad_zero.set(.sorted_pair, fakeFacts(5, &.{0}, .uint32));
    bad_zero.set(.inv_pair, fakeFacts(6, &.{0}, .uint32));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&GROUP_SMALL_M_HYBRID_CONTRACT, .metal, &bad_zero, {}));

    // Exact upper boundary P = 8192 accepted.
    const pmax = MAX_HYBRID_PAIRS;
    const htmax = hybridMaxHotTiles(pmax);
    const ok_max: op_contract.Facts(GroupSmallMHybridArg) = .init(.{
        .inds = fakeFacts(1, &.{pmax}, .uint32),
        .active_exp = fakeFacts(2, &.{MAX_EXPERTS}, .uint32),
        .exp_off = fakeFacts(3, &.{MAX_EXPERTS + 1}, .uint32),
        .num_active = fakeFacts(4, &.{1}, .uint32),
        .sorted_pair = fakeFacts(5, &.{pmax}, .uint32),
        .inv_pair = fakeFacts(6, &.{pmax}, .uint32),
        .hot_tiles = fakeFacts(7, &.{ htmax, 4 }, .uint32),
        .hot_meta = fakeFacts(8, &.{2}, .uint32),
    });
    _ = try op_contract.validate(&GROUP_SMALL_M_HYBRID_CONTRACT, .metal, &ok_max, {});

    // P = 8193 refused.
    const pover = MAX_HYBRID_PAIRS + 1;
    const htover = hybridMaxHotTiles(pover);
    const bad_over: op_contract.Facts(GroupSmallMHybridArg) = .init(.{
        .inds = fakeFacts(1, &.{pover}, .uint32),
        .active_exp = fakeFacts(2, &.{MAX_EXPERTS}, .uint32),
        .exp_off = fakeFacts(3, &.{MAX_EXPERTS + 1}, .uint32),
        .num_active = fakeFacts(4, &.{1}, .uint32),
        .sorted_pair = fakeFacts(5, &.{pover}, .uint32),
        .inv_pair = fakeFacts(6, &.{pover}, .uint32),
        .hot_tiles = fakeFacts(7, &.{ htover, 4 }, .uint32),
        .hot_meta = fakeFacts(8, &.{2}, .uint32),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&GROUP_SMALL_M_HYBRID_CONTRACT, .metal, &bad_over, {}));

    // Aliasing output buffers refused (sorted_pair aliases inv_pair).
    var bad_alias = ok256;
    bad_alias.set(.inv_pair, fakeFacts(5, &.{p256}, .uint32));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&GROUP_SMALL_M_HYBRID_CONTRACT, .metal, &bad_alias, {}));

    // Misaligned hot_tiles (byte_offset = 4) must be refused (16-byte uint4 store).
    var ht_mis = fakeFacts(7, &.{ ht256, 4 }, .uint32);
    ht_mis.byte_offset = 4;
    var bad_align = ok256;
    bad_align.set(.hot_tiles, ht_mis);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&GROUP_SMALL_M_HYBRID_CONTRACT, .metal, &bad_align, {}));

    // Under-sized hot_tiles refused.
    var bad_ht = ok256;
    bad_ht.set(.hot_tiles, fakeFacts(7, &.{ ht256 - 1, 4 }, .uint32));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&GROUP_SMALL_M_HYBRID_CONTRACT, .metal, &bad_ht, {}));
}
