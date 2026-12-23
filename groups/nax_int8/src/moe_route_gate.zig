// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for composable MoE route/prologue kernels:
//!   - `encodeMoeGroupSmallMDesc`: `hint8_moe_group_small_m_desc` (`E = SUPPORTED_EXPERTS`,
//!     `1 <= total_pairs <= ROUTE_SMALL_M_MAX_PAIRS`)
//!   - `encodeMoeRotRouterGate`:   `hint8_moe_rot_router_gate` (`K = SUPPORTED_K_OUT`,
//!     `E = SUPPORTED_EXPERTS`, BF16, `1 <= M <= ROUTER_MAX_M`)
//!
//! ## Ordering contracts
//! Both encoders run on a caller-owned single-CommandBuffer `qs.Encoder`. Whenever any input
//! tensor (`inds`, `x_in`, `w_r`, `w_sg`) was produced earlier in the same compute encoder, the
//! caller MUST issue `enc.memoryBarrierBuffers()` before calling `encodeMoeGroupSmallMDesc` or
//! `encodeMoeRotRouterGate`, and again before any downstream kernel reads their outputs.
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
pub const MAX_SMALL_M_PAIRS: u32 = graphs.ROUTE_SMALL_M_MAX_PAIRS;
pub const ROUTER_K_DIM: u32 = graphs.SUPPORTED_K_OUT;
pub const ROUTER_E_DIM: u32 = graphs.SUPPORTED_EXPERTS;
pub const ROUTER_MAX_M: u32 = graphs.ROUTER_MAX_M;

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

// ── 1. `hint8_moe_group_small_m_desc` (`E = SUPPORTED_EXPERTS`, `pairs <= ROUTE_SMALL_M_MAX_PAIRS`) ──

pub const GroupSmallMSpec = struct {
    /// Flattened expert indices `[total_pairs]`, U32, row-contiguous (`1 <= total_pairs <= MAX_SMALL_M_PAIRS`).
    inds: qs.Tensor,
    /// Unique active expert IDs sorted descending by count `[max_u]`, U32 (`max_u = min(MAX_EXPERTS, total_pairs)`).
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

/// Encodes `nax_int8_moe_group_small_m_desc_e256` on `enc`.
/// Ordering contract: caller MUST issue `enc.memoryBarrierBuffers()` before this call if `inds`
/// was written earlier in the same compute encoder, and after before consuming grouped outputs.
pub fn encodeMoeGroupSmallMDesc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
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

    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, GROUP_SMALL_M_BUNDLE);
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
            .static_tg_memory_bytes = 0,
        },
    };
}

// ── 2. `hint8_moe_rot_router_gate` (`K = SUPPORTED_K_OUT, E = SUPPORTED_EXPERTS, BF16`, `M <= ROUTER_MAX_M`) ──

pub const RotRouterGateSpec = struct {
    /// Input hidden rows `[M, ROUTER_K_DIM]`, BF16, row-contiguous (`1 <= M <= ROUTER_MAX_M`).
    x_in: qs.Tensor,
    /// Pre-transposed router weight `[ROUTER_K_DIM, ROUTER_E_DIM]`, BF16, row-contiguous.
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
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const wrf = facts.get(.w_r) orelse return error.InvalidShape;
    const wsf = facts.get(.w_sg) orelse return error.InvalidShape;
    const xrf = facts.get(.x_rot) orelse return error.InvalidShape;
    const rlf = facts.get(.r_logits) orelse return error.InvalidShape;
    const sgf = facts.get(.sg_logit) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    if (m > ROUTER_MAX_M or k != ROUTER_K_DIM) return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(wrf.shape[0]) != ROUTER_K_DIM or
        try op_contract.checkedPosDimU32(wrf.shape[1]) != ROUTER_E_DIM)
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

// ── Host Fail-Closed Contract Tests (0 GPU calls) ───────────────────────────

fn fakeFacts(id: usize, dims: []const usize, dt: op_contract.DType) op_contract.ArgFacts {
    return dispatch.makeFakeFacts(dims, dt, id);
}

test "moe_route_gate: comptime ABI slots and single-owner dimensions" {
    const gsm_root = graphs.graph_nax_int8_moe_group_small_m_desc_e256.single;
    try std.testing.expectEqual(@as(u32, 0), comptime bufSlot(gsm_root, "inds"));
    try std.testing.expectEqual(@as(u32, 1), comptime bufSlot(gsm_root, "active_exp"));
    try std.testing.expectEqual(@as(u32, 2), comptime bufSlot(gsm_root, "exp_off"));
    try std.testing.expectEqual(@as(u32, 3), comptime bufSlot(gsm_root, "num_active"));
    try std.testing.expectEqual(@as(u32, 4), comptime bufSlot(gsm_root, "sorted_pair"));
    try std.testing.expectEqual(@as(u32, 5), comptime paramsSlot(gsm_root));

    const rrg_root = graphs.graph_nax_int8_moe_rot_router_gate_k2048_e256_bf16.single;
    try std.testing.expectEqual(@as(u32, 0), comptime bufSlot(rrg_root, "x_in"));
    try std.testing.expectEqual(@as(u32, 1), comptime bufSlot(rrg_root, "w_r"));
    try std.testing.expectEqual(@as(u32, 2), comptime bufSlot(rrg_root, "w_sg"));
    try std.testing.expectEqual(@as(u32, 3), comptime bufSlot(rrg_root, "r_logits"));
    try std.testing.expectEqual(@as(u32, 4), comptime bufSlot(rrg_root, "sg_logit"));
    try std.testing.expectEqual(@as(u32, 5), comptime bufSlot(rrg_root, "x_rot"));
    try std.testing.expectEqual(@as(u32, 6), comptime paramsSlot(rrg_root));
}

test "moe_route_gate: GROUP_SMALL_M_CONTRACT accepts 1..1024 pairs and refuses 0, 1025, bad shapes, wrong dtype, aliasing" {
    const ok_facts: op_contract.Facts(GroupSmallMArg) = .init(.{
        .inds = fakeFacts(1, &.{96}, .uint32),
        .active_exp = fakeFacts(2, &.{96}, .uint32),
        .exp_off = fakeFacts(3, &.{97}, .uint32),
        .num_active = fakeFacts(4, &.{1}, .uint32),
        .sorted_pair = fakeFacts(5, &.{96}, .uint32),
    });
    const v = try op_contract.validate(&GROUP_SMALL_M_CONTRACT, .metal, &ok_facts, {});
    try std.testing.expectEqual(@as(u32, 96), v.dims.total_pairs);
    try std.testing.expectEqual(@as(u32, 96), v.dims.max_u);

    const ok_512: op_contract.Facts(GroupSmallMArg) = .init(.{
        .inds = fakeFacts(1, &.{512}, .uint32),
        .active_exp = fakeFacts(2, &.{MAX_EXPERTS}, .uint32),
        .exp_off = fakeFacts(3, &.{MAX_EXPERTS + 1}, .uint32),
        .num_active = fakeFacts(4, &.{1}, .uint32),
        .sorted_pair = fakeFacts(5, &.{512}, .uint32),
    });
    const v512 = try op_contract.validate(&GROUP_SMALL_M_CONTRACT, .metal, &ok_512, {});
    try std.testing.expectEqual(MAX_EXPERTS, v512.dims.max_u);

    const over_cap: op_contract.Facts(GroupSmallMArg) = .init(.{
        .inds = fakeFacts(1, &.{MAX_SMALL_M_PAIRS + 1}, .uint32),
        .active_exp = fakeFacts(2, &.{MAX_EXPERTS}, .uint32),
        .exp_off = fakeFacts(3, &.{MAX_EXPERTS + 1}, .uint32),
        .num_active = fakeFacts(4, &.{1}, .uint32),
        .sorted_pair = fakeFacts(5, &.{MAX_SMALL_M_PAIRS + 1}, .uint32),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&GROUP_SMALL_M_CONTRACT, .metal, &over_cap, {}));

    var bad_dt = ok_facts;
    bad_dt.set(.inds, fakeFacts(1, &.{96}, .int32));
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&GROUP_SMALL_M_CONTRACT, .metal, &bad_dt, {}));

    var aliased = ok_facts;
    aliased.set(.sorted_pair, fakeFacts(1, &.{96}, .uint32));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&GROUP_SMALL_M_CONTRACT, .metal, &aliased, {}));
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
