// SPDX-License-Identifier: Apache-2.0
//! Fail-closed `op_contract` runtime dispatch for Compact Active-Tile Affine Q4-G64 MoE Prefill
//! (`turbonax_nax_bf16`).
//!
//! 4 typed entry points covering the full 6-launch prefill MoE pipeline:
//!   1. `encodeMoePrefillRoutePack`:          `hist -> barrier -> scan_tiles -> barrier -> scatter`
//!   2. `encodeMoeCompactQ4G64GateUpSwiglu`:  1-launch NAX mapped gate+up Q4-G64 GEMM + fused `sigtab` SwiGLU
//!   3. `encodeMoeCompactQ4G64Down`:          1-launch NAX compact down Q4-G64 GEMM
//!   4. `encodeMoeGatherReduce`:              1-launch deterministic BF16 gather-reduce (+ optional shared-expert gate tail)
//!
//! Zero hardcoded Metal buffer indices (all derived at comptime from KGDAG ABI),
//! live PSO occupancy & SMEM floor checks, and fail-closed shape/dtype/aliasing validation.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const gen = @import("turbonax_fusion_generated");
const disp = @import("dispatch.zig");
const mg = @import("moe_prefill_graphs.zig");

const op_contract = qs.op_contract;

/// Typed routing plan returned by `encodeMoePrefillRoutePack` and passed into
/// `encodeMoeCompactQ4G64GateUpSwiglu`, `encodeMoeCompactQ4G64Down`, and `encodeMoeGatherReduce`
/// so all downstream contracts verify token count, `topk`, total assignments, expert count, and
/// the `BM=64` active-tile bound against the route pack (fail-closed).
pub const MoePrefillRoutePlan = struct {
    num_tokens: u32,
    topk: u32,
    total_assignments: u32,
    num_experts: u32,
    max_active_tiles: u32,
};

pub const RoutePackSpec = struct {
    r_inds: qs.Tensor,
    counts: qs.Tensor,
    offsets: qs.Tensor,
    tiles: qs.Tensor,
    tile_count: qs.Tensor,
    inv_order: qs.Tensor,
    row_map: qs.Tensor,
    num_experts: u32,
    topk: u32,
};

pub const CompactGateUpSwigluSpec = struct {
    x: qs.Tensor,
    w_q: qs.Tensor,
    w_s: qs.Tensor,
    w_b: qs.Tensor,
    tiles: qs.Tensor,
    tile_count: qs.Tensor,
    row_map: qs.Tensor,
    sigtab: qs.Tensor,
    act_out: qs.Tensor,
    plan: MoePrefillRoutePlan,
};

pub const CompactDownSpec = struct {
    act: qs.Tensor,
    w_q: qs.Tensor,
    w_s: qs.Tensor,
    w_b: qs.Tensor,
    tiles: qs.Tensor,
    tile_count: qs.Tensor,
    down_out: qs.Tensor,
    plan: MoePrefillRoutePlan,
};

pub const SharedGateTailSpec = struct {
    shared_down: qs.Tensor,
    gate_logit: qs.Tensor,
    sigtab: qs.Tensor,
};

pub const GatherReduceSpec = struct {
    down_out: qs.Tensor,
    inv_order: qs.Tensor,
    scores: qs.Tensor,
    shared: ?SharedGateTailSpec,
    y_out: qs.Tensor,
    plan: MoePrefillRoutePlan,
};

pub const GATEUP_SWIGLU_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = gen.nax_bf16_moe_compact_q4_g64_gateup_swiglu_metal_fn,
    .msl_source = gen.nax_bf16_moe_compact_q4_g64_gateup_swiglu_metal_msl,
    .math_mode = gen.nax_bf16_moe_compact_q4_g64_gateup_swiglu_metal_math_mode,
};

pub const DOWN_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = gen.nax_bf16_moe_compact_q4_g64_down_metal_fn,
    .msl_source = gen.nax_bf16_moe_compact_q4_g64_down_metal_msl,
    .math_mode = gen.nax_bf16_moe_compact_q4_g64_down_metal_math_mode,
};

pub const DispatchError = disp.DispatchError;

/// Tight worst-case upper bound on `BM=64` active tiles for `ta` assignments across `num_experts`
/// experts: with `k <= min(ta, num_experts)` non-empty experts,
/// `sum ceil(c_e / 64) <= floor((ta - k) / 64) + k`, maximized at `k = min(ta, num_experts)`.
pub fn maxActiveTilesBound(ta: u32, num_experts: u32) u32 {
    if (ta == 0 or num_experts == 0) return 0;
    const k_max = @min(ta, num_experts);
    return (ta - k_max) / mg.COMPACT_BM + k_max;
}

fn ceilDivPos(a: u32, b: u32) u32 {
    return ((a - 1) / b) + 1;
}

fn bufSlot(comptime root: fusion.tree.Root, comptime name: []const u8) u32 {
    return comptime blk: {
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        for (abi.buffers) |b| {
            if (std.mem.eql(u8, b.name, name)) break :blk b.index;
        }
        @compileError("unknown moe_prefill buffer operand: " ++ name);
    };
}

fn paramsSlot(comptime root: fusion.tree.Root) u32 {
    return comptime blk: {
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        break :blk abi.params_buffer_index;
    };
}

fn compileAndCheckPso(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    bundle: qs.KernelBundle,
    required_tg_threads: u32,
    max_smem_bytes: u32,
) (qs.Error || disp.OccupancyError)!qs.Pipeline {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics = disp.psoMetrics(pso);
    try disp.validatePsoOccupancy(metrics, .{
        .required_tg_threads = required_tg_threads,
        .required_simdgroups = required_tg_threads / disp.SIMD_WIDTH,
        .max_static_tg_sram_bytes = max_smem_bytes,
    });
    return pso;
}

// =============================================================================
// 1. Route Pack (`hist -> scan_tiles -> scatter`)
// =============================================================================

const RouteArg = enum(u8) {
    r_inds = 0,
    counts = 1,
    offsets = 2,
    tiles = 3,
    tile_count = 4,
    inv_order = 5,
    row_map = 6,
};

const Route = enum(u8) { metal = 0 };

const RouteScalars = struct {
    num_experts: u32,
    topk: u32,
};

const RouteDims = struct {
    ta: u32,
    num_blocks: u32,
    num_experts: u32,
    topk: u32,
    max_tiles: u32,
};

fn routeDims(
    facts: *const op_contract.Facts(RouteArg),
    scalars: RouteScalars,
) op_contract.Error!op_contract.Need(RouteArg, RouteDims) {
    if (scalars.num_experts == 0 or scalars.num_experts > mg.ROUTE_MAX_EXPERTS) return error.InvalidShape;
    if (scalars.topk == 0) return error.InvalidShape;

    const r_inds_f = facts.get(.r_inds) orelse return error.InvalidShape;
    const counts_f = facts.get(.counts) orelse return error.InvalidShape;
    const offsets_f = facts.get(.offsets) orelse return error.InvalidShape;
    const tiles_f = facts.get(.tiles) orelse return error.InvalidShape;
    const tc_f = facts.get(.tile_count) orelse return error.InvalidShape;
    const inv_f = facts.get(.inv_order) orelse return error.InvalidShape;
    const rmap_f = facts.get(.row_map) orelse return error.InvalidShape;

    const ta = try op_contract.checkedPosDimU32(r_inds_f.shape[0]);
    if ((ta % scalars.topk) != 0) return error.InvalidShape;
    const nb = ceilDivPos(ta, mg.ROUTE_BLOCK_SIZE);
    const nb_e = try op_contract.checkedMulU64(@as(u64, nb), @as(u64, scalars.num_experts));
    const max_tiles = maxActiveTilesBound(ta, scalars.num_experts);
    const tiles_u32 = try op_contract.checkedMulU64(@as(u64, max_tiles), 4);

    if (try op_contract.checkedPosDimU32(counts_f.shape[0]) < nb_e) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(offsets_f.shape[0]) < nb_e) return error.InvalidShape;
    const tiles_cap: u64 = if (tiles_f.ndim == 2) blk_t2: {
        if (try op_contract.checkedPosDimU32(tiles_f.shape[1]) != 4) return error.InvalidShape;
        break :blk_t2 try op_contract.checkedMulU64(@as(u64, try op_contract.checkedPosDimU32(tiles_f.shape[0])), 4);
    } else @as(u64, try op_contract.checkedPosDimU32(tiles_f.shape[0]));
    if (tiles_cap < tiles_u32) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(tiles_f, 16)) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(tc_f.shape[0]) < 1) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(r_inds_f, 4)) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(inv_f.shape[0]) < ta) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(rmap_f.shape[0]) < ta) return error.InvalidShape;

    return .{
        .dims = .{
            .ta = ta,
            .num_blocks = nb,
            .num_experts = scalars.num_experts,
            .topk = scalars.topk,
            .max_tiles = max_tiles,
        },
        .elems = .init(.{
            .r_inds = @as(u64, ta),
            .counts = nb_e,
            .offsets = nb_e,
            .tiles = tiles_u32,
            .tile_count = 1,
            .inv_order = @as(u64, ta),
            .row_map = @as(u64, ta),
        }),
    };
}

const ROUTE_CONTRACT: op_contract.OpContract(RouteArg, Route, RouteScalars, RouteDims) = .{
    .args = .init(.{
        .r_inds = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(1),
            .dtypes = op_contract.DTypeSet.only(.uint32),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .counts = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.exact(1),
            .dtypes = op_contract.DTypeSet.only(.uint32),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .offsets = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.exact(1),
            .dtypes = op_contract.DTypeSet.only(.uint32),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .tiles = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.range(1, 2),
            .dtypes = op_contract.DTypeSet.only(.uint32),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .tile_count = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.exact(1),
            .dtypes = op_contract.DTypeSet.only(.uint32),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .inv_order = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.exact(1),
            .dtypes = op_contract.DTypeSet.only(.uint32),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .row_map = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.exact(1),
            .dtypes = op_contract.DTypeSet.only(.uint32),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .metal = &.{
            gen.nax_bf16_moe_prefill_route_hist_metal_fn,
            gen.nax_bf16_moe_prefill_route_scan_tiles_metal_fn,
            gen.nax_bf16_moe_prefill_route_scatter_metal_fn,
        },
    }),
    .dims = routeDims,
};

comptime {
    op_contract.assertValidDecl(&ROUTE_CONTRACT);
}

/// Host-side validation of `r_inds[0..total_assignments]`: every expert ID must be strictly
/// less than `num_experts`, because `NaxBf16MoePrefillRouteHistCore` / `ScatterCore` skip
/// `e >= num_experts` and would otherwise leave `inv_order` entries stale.
pub fn validateRouteExpertIds(
    r_inds: qs.Tensor,
    total_assignments: u32,
    num_experts: u32,
) op_contract.Error!void {
    const inds = r_inds.hostSlice(u32) orelse return error.InvalidShape;
    if (inds.len < total_assignments) return error.InvalidShape;
    for (inds[0..total_assignments]) |e| {
        if (e >= num_experts) return error.InvalidShape;
    }
}

pub fn encodeMoePrefillRoutePack(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: RoutePackSpec,
) DispatchError!MoePrefillRoutePlan {
    const facts: op_contract.Facts(RouteArg) = .init(.{
        .r_inds = spec.r_inds.facts(),
        .counts = spec.counts.facts(),
        .offsets = spec.offsets.facts(),
        .tiles = spec.tiles.facts(),
        .tile_count = spec.tile_count.facts(),
        .inv_order = spec.inv_order.facts(),
        .row_map = spec.row_map.facts(),
    });
    const v = try op_contract.validate(&ROUTE_CONTRACT, .metal, &facts, .{
        .num_experts = spec.num_experts,
        .topk = spec.topk,
    });
    try validateRouteExpertIds(spec.r_inds, v.dims.ta, v.dims.num_experts);
    const ticket = v.ticket();

    const pso_hist = try compileAndCheckPso(dev, cache, .{
        .fn_name_z = gen.nax_bf16_moe_prefill_route_hist_metal_fn,
        .msl_source = gen.nax_bf16_moe_prefill_route_hist_metal_msl,
        .math_mode = gen.nax_bf16_moe_prefill_route_hist_metal_math_mode,
    }, mg.ROUTE_BLOCK_SIZE, disp.MAX_STATIC_TG_SRAM_BYTES);
    const pso_scan = try compileAndCheckPso(dev, cache, .{
        .fn_name_z = gen.nax_bf16_moe_prefill_route_scan_tiles_metal_fn,
        .msl_source = gen.nax_bf16_moe_prefill_route_scan_tiles_metal_msl,
        .math_mode = gen.nax_bf16_moe_prefill_route_scan_tiles_metal_math_mode,
    }, mg.ROUTE_BLOCK_SIZE, disp.MAX_STATIC_TG_SRAM_BYTES);
    const pso_scat = try compileAndCheckPso(dev, cache, .{
        .fn_name_z = gen.nax_bf16_moe_prefill_route_scatter_metal_fn,
        .msl_source = gen.nax_bf16_moe_prefill_route_scatter_metal_msl,
        .math_mode = gen.nax_bf16_moe_prefill_route_scatter_metal_math_mode,
    }, mg.ROUTE_BLOCK_SIZE, disp.MAX_STATIC_TG_SRAM_BYTES);

    // 1. Per-block histogram.
    {
        const root = mg.graph_nax_bf16_moe_prefill_route_hist.single;
        const p: mg.MoePrefillRouteHistParams = .{ .ta = v.dims.ta, .num_experts = v.dims.num_experts };
        try enc.bindPipeline(ticket, pso_hist);
        try enc.setTensorReadOnly(spec.r_inds, comptime bufSlot(root, "r_inds"));
        try enc.setTensor(spec.counts, comptime bufSlot(root, "counts"));
        try enc.setValue(mg.MoePrefillRouteHistParams, &p, comptime paramsSlot(root));
        try enc.launchThreadgroups(ticket, .{ v.dims.num_blocks, 1, 1 }, .{ mg.ROUTE_BLOCK_SIZE, 1, 1 });
    }
    enc.memoryBarrierBuffers();

    // 2. Exclusive prefix sums + compact BM=64 active tile list.
    {
        const root = mg.graph_nax_bf16_moe_prefill_route_scan_tiles.single;
        const p: mg.MoePrefillRouteScanTilesParams = .{ .num_blocks = v.dims.num_blocks, .num_experts = v.dims.num_experts };
        try enc.bindPipeline(ticket, pso_scan);
        try enc.setTensorReadOnly(spec.counts, comptime bufSlot(root, "counts"));
        try enc.setTensor(spec.offsets, comptime bufSlot(root, "offsets"));
        try enc.setTensor(spec.tiles, comptime bufSlot(root, "tiles"));
        try enc.setTensor(spec.tile_count, comptime bufSlot(root, "tile_count"));
        try enc.setValue(mg.MoePrefillRouteScanTilesParams, &p, comptime paramsSlot(root));
        try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ mg.ROUTE_BLOCK_SIZE, 1, 1 });
    }
    enc.memoryBarrierBuffers();

    // 3. Deterministic scatter -> inv_order + row_map.
    {
        const root = mg.graph_nax_bf16_moe_prefill_route_scatter.single;
        const p: mg.MoePrefillRouteScatterParams = .{
            .ta = v.dims.ta,
            .num_experts = v.dims.num_experts,
            .topk = v.dims.topk,
        };
        try enc.bindPipeline(ticket, pso_scat);
        try enc.setTensorReadOnly(spec.r_inds, comptime bufSlot(root, "r_inds"));
        try enc.setTensorReadOnly(spec.offsets, comptime bufSlot(root, "offsets"));
        try enc.setTensor(spec.inv_order, comptime bufSlot(root, "inv_order"));
        try enc.setTensor(spec.row_map, comptime bufSlot(root, "row_map"));
        try enc.setValue(mg.MoePrefillRouteScatterParams, &p, comptime paramsSlot(root));
        try enc.launchThreadgroups(ticket, .{ v.dims.num_blocks, 1, 1 }, .{ mg.ROUTE_BLOCK_SIZE, 1, 1 });
    }
    return .{
        .num_tokens = v.dims.ta / v.dims.topk,
        .topk = v.dims.topk,
        .total_assignments = v.dims.ta,
        .num_experts = v.dims.num_experts,
        .max_active_tiles = v.dims.max_tiles,
    };
}

// =============================================================================
// 2. Compact Active-Tile NAX Q4-G64 GEMM (Gate+Up SwiGLU & Down)
// =============================================================================

const CompactArg = enum(u8) {
    x = 0,
    w_q = 1,
    w_s = 2,
    w_b = 3,
    tiles = 4,
    tile_count = 5,
    row_map = 6,
    sigtab = 7,
    y = 8,
};

const CompactScalars = struct {
    plan: MoePrefillRoutePlan,
    pair_swiglu: bool,
};

const CompactDims = struct {
    n_dim: u32,
    k_dim: u32,
    grid_x: u32,
    grid_y: u32,
};

fn validateRoutePlan(plan: MoePrefillRoutePlan) op_contract.Error!void {
    if (plan.num_tokens == 0 or plan.topk == 0) return error.InvalidShape;
    if (plan.num_experts == 0 or plan.num_experts > mg.ROUTE_MAX_EXPERTS) return error.InvalidShape;
    const expected_ta = try op_contract.checkedMulU64(@as(u64, plan.num_tokens), @as(u64, plan.topk));
    if (@as(u64, plan.total_assignments) != expected_ta) return error.InvalidShape;
    const min_tiles = maxActiveTilesBound(plan.total_assignments, plan.num_experts);
    if (plan.max_active_tiles < min_tiles) return error.InvalidShape;
}

fn validateWeight3D(
    wf: op_contract.ArgFacts,
    expected_dtype: qs.types.DType,
    e: u64,
    n: u64,
    k_col: u64,
) op_contract.Error!u64 {
    if (wf.dtype != expected_dtype) return error.InvalidDType;
    const e_n = try op_contract.checkedMulU64(e, n);
    const total = try op_contract.checkedMulU64(e_n, k_col);
    if (wf.ndim == 3) {
        if (@as(u64, try op_contract.checkedPosDimU32(wf.shape[0])) != e or
            @as(u64, try op_contract.checkedPosDimU32(wf.shape[1])) != n or
            @as(u64, try op_contract.checkedPosDimU32(wf.shape[2])) != k_col)
        {
            return error.InvalidShape;
        }
        return total;
    }
    if (wf.ndim == 2) {
        if (@as(u64, try op_contract.checkedPosDimU32(wf.shape[0])) != e_n or
            @as(u64, try op_contract.checkedPosDimU32(wf.shape[1])) != k_col)
        {
            return error.InvalidShape;
        }
        return total;
    }
    return error.InvalidShape;
}

fn compactDims(
    facts: *const op_contract.Facts(CompactArg),
    scalars: CompactScalars,
) op_contract.Error!op_contract.Need(CompactArg, CompactDims) {
    const plan = scalars.plan;
    try validateRoutePlan(plan);
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const wqf = facts.get(.w_q) orelse return error.InvalidShape;
    const wsf = facts.get(.w_s) orelse return error.InvalidShape;
    const wbf = facts.get(.w_b) orelse return error.InvalidShape;
    const tiles_f = facts.get(.tiles) orelse return error.InvalidShape;
    const tc_f = facts.get(.tile_count) orelse return error.InvalidShape;
    const yf = facts.get(.y) orelse return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(xf, 8) or
        !op_contract.isByteOffsetAligned(yf, 8) or
        !op_contract.isByteOffsetAligned(wqf, 16) or
        !op_contract.isByteOffsetAligned(tiles_f, 16))
    {
        return error.InvalidShape;
    }

    const x_rows = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k_dim = try op_contract.checkedPosDimU32(xf.shape[1]);
    const y_rows = try op_contract.checkedPosDimU32(yf.shape[0]);
    const y_cols = try op_contract.checkedPosDimU32(yf.shape[1]);

    if ((k_dim % mg.COMPACT_BK) != 0) return error.InvalidShape;
    if (y_rows != plan.total_assignments) return error.InvalidShape;

    var n_dim: u32 = undefined;
    var grid_x: u32 = undefined;
    var rmap_elems: u64 = 0;
    var sigtab_elems: u64 = 0;

    if (scalars.pair_swiglu) {
        if (x_rows != plan.num_tokens) return error.InvalidShape;
        if ((y_cols % mg.COMPACT_GATEUP_BN_HALF) != 0) return error.InvalidShape;
        const n64 = try op_contract.checkedMulU64(@as(u64, y_cols), 2);
        if (n64 > std.math.maxInt(u32)) return error.InvalidShape;
        n_dim = @intCast(n64);
        grid_x = y_cols / mg.COMPACT_GATEUP_BN_HALF;
        const rmap_f = facts.get(.row_map) orelse return error.InvalidShape;
        const sig_f = facts.get(.sigtab) orelse return error.InvalidShape;
        if (try op_contract.checkedPosDimU32(rmap_f.shape[0]) < y_rows) return error.InvalidShape;
        if (try op_contract.checkedPosDimU32(sig_f.shape[0]) != mg.SIGTAB_ELEMS) return error.InvalidShape;
        rmap_elems = @as(u64, y_rows);
        sigtab_elems = mg.SIGTAB_ELEMS;
    } else {
        if (facts.get(.row_map) != null or facts.get(.sigtab) != null) return error.InvalidShape;
        if (x_rows != plan.total_assignments) return error.InvalidShape;
        if ((y_cols % mg.COMPACT_BN) != 0) return error.InvalidShape;
        n_dim = y_cols;
        grid_x = y_cols / mg.COMPACT_BN;
    }

    const e64: u64 = plan.num_experts;
    const n64: u64 = n_dim;
    const k64: u64 = k_dim;
    const wq_elems = try validateWeight3D(wqf, .uint32, e64, n64, k64 / 8);
    const ws_elems = try validateWeight3D(wsf, .bfloat16, e64, n64, k64 / 64);
    const wb_elems = try validateWeight3D(wbf, .bfloat16, e64, n64, k64 / 64);

    const tiles_u32 = try op_contract.checkedMulU64(@as(u64, plan.max_active_tiles), 4);
    const tiles_cap: u64 = if (tiles_f.ndim == 2) blk_t2: {
        if (try op_contract.checkedPosDimU32(tiles_f.shape[1]) != 4) return error.InvalidShape;
        break :blk_t2 try op_contract.checkedMulU64(@as(u64, try op_contract.checkedPosDimU32(tiles_f.shape[0])), 4);
    } else @as(u64, try op_contract.checkedPosDimU32(tiles_f.shape[0]));
    if (tiles_cap < tiles_u32) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(tc_f.shape[0]) < 1) return error.InvalidShape;

    return .{
        .dims = .{
            .n_dim = n_dim,
            .k_dim = k_dim,
            .grid_x = grid_x,
            .grid_y = plan.max_active_tiles,
        },
        .elems = .init(.{
            .x = try op_contract.checkedMulU64(@as(u64, x_rows), k64),
            .w_q = wq_elems,
            .w_s = ws_elems,
            .w_b = wb_elems,
            .tiles = tiles_u32,
            .tile_count = 1,
            .row_map = rmap_elems,
            .sigtab = sigtab_elems,
            .y = try op_contract.checkedMulU64(@as(u64, y_rows), @as(u64, y_cols)),
        }),
    };
}

const COMPACT_ARGS: std.enums.EnumArray(CompactArg, op_contract.ArgContract(Route)) = .init(.{
    .x = .{
        .role = .buffer_ro,
        .required = true,
        .rank = op_contract.Rank.exact(2),
        .dtypes = op_contract.DTypeSet.only(.bfloat16),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .w_q = .{
        .role = .buffer_ro,
        .required = true,
        .rank = op_contract.Rank.range(2, 3),
        .dtypes = op_contract.DTypeSet.only(.uint32),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .w_s = .{
        .role = .buffer_ro,
        .required = true,
        .rank = op_contract.Rank.range(2, 3),
        .dtypes = op_contract.DTypeSet.only(.bfloat16),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .w_b = .{
        .role = .buffer_ro,
        .required = true,
        .rank = op_contract.Rank.range(2, 3),
        .dtypes = op_contract.DTypeSet.only(.bfloat16),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .tiles = .{
        .role = .buffer_ro,
        .required = true,
        .rank = op_contract.Rank.range(1, 2),
        .dtypes = op_contract.DTypeSet.only(.uint32),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .at_least,
        .in_place_with = null,
    },
    .tile_count = .{
        .role = .buffer_ro,
        .required = true,
        .rank = op_contract.Rank.exact(1),
        .dtypes = op_contract.DTypeSet.only(.uint32),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .at_least,
        .in_place_with = null,
    },
    .row_map = .{
        .role = .buffer_ro,
        .required = false,
        .rank = op_contract.Rank.exact(1),
        .dtypes = op_contract.DTypeSet.only(.uint32),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .at_least,
        .in_place_with = null,
    },
    .sigtab = .{
        .role = .buffer_ro,
        .required = false,
        .rank = op_contract.Rank.exact(1),
        .dtypes = op_contract.DTypeSet.only(.bfloat16),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .y = .{
        .role = .buffer_wo,
        .required = true,
        .rank = op_contract.Rank.exact(2),
        .dtypes = op_contract.DTypeSet.only(.bfloat16),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
});

const COMPACT_GATEUP_CONTRACT: op_contract.OpContract(CompactArg, Route, CompactScalars, CompactDims) = .{
    .args = COMPACT_ARGS,
    .kernels = .init(.{ .metal = &.{gen.nax_bf16_moe_compact_q4_g64_gateup_swiglu_metal_fn} }),
    .dims = compactDims,
};

const COMPACT_DOWN_CONTRACT: op_contract.OpContract(CompactArg, Route, CompactScalars, CompactDims) = .{
    .args = COMPACT_ARGS,
    .kernels = .init(.{ .metal = &.{gen.nax_bf16_moe_compact_q4_g64_down_metal_fn} }),
    .dims = compactDims,
};

comptime {
    op_contract.assertValidDecl(&COMPACT_GATEUP_CONTRACT);
    op_contract.assertValidDecl(&COMPACT_DOWN_CONTRACT);
}

pub fn encodeMoeCompactQ4G64GateUpSwiglu(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: CompactGateUpSwigluSpec,
) DispatchError!void {
    return encodeMoeCompactQ4G64GateUpSwigluBundle(dev, cache, enc, GATEUP_SWIGLU_BUNDLE, spec);
}

pub fn encodeMoeCompactQ4G64GateUpSwigluBundle(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bundle: qs.KernelBundle,
    spec: CompactGateUpSwigluSpec,
) DispatchError!void {
    const facts: op_contract.Facts(CompactArg) = .init(.{
        .x = spec.x.facts(),
        .w_q = spec.w_q.facts(),
        .w_s = spec.w_s.facts(),
        .w_b = spec.w_b.facts(),
        .tiles = spec.tiles.facts(),
        .tile_count = spec.tile_count.facts(),
        .row_map = spec.row_map.facts(),
        .sigtab = spec.sigtab.facts(),
        .y = spec.act_out.facts(),
    });
    const v = try op_contract.validate(&COMPACT_GATEUP_CONTRACT, .metal, &facts, .{
        .plan = spec.plan,
        .pair_swiglu = true,
    });
    const pso = try compileAndCheckPso(dev, cache, bundle, mg.COMPACT_TG_THREADS, disp.MAX_STATIC_TG_SRAM_BYTES);

    const root = mg.graph_nax_bf16_moe_compact_q4_g64_gateup_swiglu.single;
    const p: mg.MoeCompactQ4G64Params = .{ .n_dim = v.dims.n_dim, .k_dim = v.dims.k_dim };
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(spec.x, comptime bufSlot(root, "x"));
    try enc.setTensorReadOnly(spec.w_q, comptime bufSlot(root, "w_q"));
    try enc.setTensorReadOnly(spec.w_s, comptime bufSlot(root, "w_s"));
    try enc.setTensorReadOnly(spec.w_b, comptime bufSlot(root, "w_b"));
    try enc.setTensorReadOnly(spec.tiles, comptime bufSlot(root, "tiles"));
    try enc.setTensorReadOnly(spec.tile_count, comptime bufSlot(root, "tile_count"));
    try enc.setTensorReadOnly(spec.row_map, comptime bufSlot(root, "row_map"));
    try enc.setTensorReadOnly(spec.sigtab, comptime bufSlot(root, "sigtab"));
    try enc.setTensor(spec.act_out, comptime bufSlot(root, "y"));
    try enc.setValue(mg.MoeCompactQ4G64Params, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, .{ v.dims.grid_x, v.dims.grid_y, 1 }, .{ mg.COMPACT_TG_THREADS, 1, 1 });
}

pub fn encodeMoeCompactQ4G64Down(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: CompactDownSpec,
) DispatchError!void {
    return encodeMoeCompactQ4G64DownBundle(dev, cache, enc, DOWN_BUNDLE, spec);
}

pub fn encodeMoeCompactQ4G64DownBundle(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bundle: qs.KernelBundle,
    spec: CompactDownSpec,
) DispatchError!void {
    const facts: op_contract.Facts(CompactArg) = .init(.{
        .x = spec.act.facts(),
        .w_q = spec.w_q.facts(),
        .w_s = spec.w_s.facts(),
        .w_b = spec.w_b.facts(),
        .tiles = spec.tiles.facts(),
        .tile_count = spec.tile_count.facts(),
        .row_map = null,
        .sigtab = null,
        .y = spec.down_out.facts(),
    });
    const v = try op_contract.validate(&COMPACT_DOWN_CONTRACT, .metal, &facts, .{
        .plan = spec.plan,
        .pair_swiglu = false,
    });
    const pso = try compileAndCheckPso(dev, cache, bundle, mg.COMPACT_TG_THREADS, disp.MAX_STATIC_TG_SRAM_BYTES);

    const root = mg.graph_nax_bf16_moe_compact_q4_g64_down.single;
    const p: mg.MoeCompactQ4G64Params = .{ .n_dim = v.dims.n_dim, .k_dim = v.dims.k_dim };
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(spec.act, comptime bufSlot(root, "x"));
    try enc.setTensorReadOnly(spec.w_q, comptime bufSlot(root, "w_q"));
    try enc.setTensorReadOnly(spec.w_s, comptime bufSlot(root, "w_s"));
    try enc.setTensorReadOnly(spec.w_b, comptime bufSlot(root, "w_b"));
    try enc.setTensorReadOnly(spec.tiles, comptime bufSlot(root, "tiles"));
    try enc.setTensorReadOnly(spec.tile_count, comptime bufSlot(root, "tile_count"));
    try enc.setTensor(spec.down_out, comptime bufSlot(root, "y"));
    try enc.setValue(mg.MoeCompactQ4G64Params, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, .{ v.dims.grid_x, v.dims.grid_y, 1 }, .{ mg.COMPACT_TG_THREADS, 1, 1 });
}

// =============================================================================
// 3. Deterministic Gather-Reduce (+ Optional Shared-Expert Gate Tail)
// =============================================================================

const ReduceArg = enum(u8) {
    down_out = 0,
    inv_order = 1,
    scores = 2,
    shared_down = 3,
    gate_logit = 4,
    sigtab = 5,
    y_out = 6,
};

const ReduceScalars = struct {
    plan: MoePrefillRoutePlan,
    with_shared: bool,
};

const ReduceDims = struct {
    m_tokens: u32,
    h_dim: u32,
    topk: u32,
    grid_x: u32,
};

fn reduceDims(
    facts: *const op_contract.Facts(ReduceArg),
    scalars: ReduceScalars,
) op_contract.Error!op_contract.Need(ReduceArg, ReduceDims) {
    const plan = scalars.plan;
    try validateRoutePlan(plan);
    const df = facts.get(.down_out) orelse return error.InvalidShape;
    const inv_f = facts.get(.inv_order) orelse return error.InvalidShape;
    const sc_f = facts.get(.scores) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(df, 8) or !op_contract.isByteOffsetAligned(yf, 8)) {
        return error.InvalidShape;
    }

    const ta = try op_contract.checkedPosDimU32(df.shape[0]);
    const h_dim = try op_contract.checkedPosDimU32(df.shape[1]);
    const m_tokens = try op_contract.checkedPosDimU32(yf.shape[0]);
    const y_h = try op_contract.checkedPosDimU32(yf.shape[1]);

    if (y_h != h_dim) return error.InvalidShape;
    if ((h_dim % mg.GATHER_REDUCE_VEC_W) != 0) return error.InvalidShape;
    if (ta != plan.total_assignments or m_tokens != plan.num_tokens) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(inv_f.shape[0]) < ta) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(sc_f.shape[0]) < ta) return error.InvalidShape;

    var sd_elems: u64 = 0;
    var gl_elems: u64 = 0;
    var st_elems: u64 = 0;
    if (scalars.with_shared) {
        const sdf = facts.get(.shared_down) orelse return error.InvalidShape;
        const glf = facts.get(.gate_logit) orelse return error.InvalidShape;
        const stf = facts.get(.sigtab) orelse return error.InvalidShape;
        if (!op_contract.isByteOffsetAligned(sdf, 8)) return error.InvalidShape;
        if (try op_contract.checkedPosDimU32(sdf.shape[0]) != m_tokens or
            try op_contract.checkedPosDimU32(sdf.shape[1]) != h_dim)
        {
            return error.InvalidShape;
        }
        const gl_len = try op_contract.checkedPosDimU32(glf.shape[0]);
        if (glf.ndim == 2 and try op_contract.checkedPosDimU32(glf.shape[1]) != 1) return error.InvalidShape;
        if (gl_len != m_tokens) return error.InvalidShape;
        if (try op_contract.checkedPosDimU32(stf.shape[0]) != mg.SIGTAB_ELEMS) return error.InvalidShape;
        sd_elems = try op_contract.checkedMulU64(@as(u64, m_tokens), @as(u64, h_dim));
        gl_elems = @as(u64, m_tokens);
        st_elems = mg.SIGTAB_ELEMS;
    } else {
        if (facts.get(.shared_down) != null or facts.get(.gate_logit) != null or facts.get(.sigtab) != null) {
            return error.InvalidShape;
        }
    }

    const total_vec4 = try op_contract.checkedMulU64(@as(u64, m_tokens), @as(u64, h_dim / mg.GATHER_REDUCE_VEC_W));
    const gx64 = (total_vec4 + mg.GATHER_REDUCE_TG_THREADS - 1) / mg.GATHER_REDUCE_TG_THREADS;
    if (gx64 == 0 or gx64 > std.math.maxInt(u32)) return error.InvalidShape;

    return .{
        .dims = .{
            .m_tokens = m_tokens,
            .h_dim = h_dim,
            .topk = plan.topk,
            .grid_x = @intCast(gx64),
        },
        .elems = .init(.{
            .down_out = try op_contract.checkedMulU64(@as(u64, ta), @as(u64, h_dim)),
            .inv_order = @as(u64, ta),
            .scores = @as(u64, ta),
            .shared_down = sd_elems,
            .gate_logit = gl_elems,
            .sigtab = st_elems,
            .y_out = try op_contract.checkedMulU64(@as(u64, m_tokens), @as(u64, h_dim)),
        }),
    };
}

const REDUCE_ARGS: std.enums.EnumArray(ReduceArg, op_contract.ArgContract(Route)) = .init(.{
    .down_out = .{
        .role = .buffer_ro,
        .required = true,
        .rank = op_contract.Rank.exact(2),
        .dtypes = op_contract.DTypeSet.only(.bfloat16),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .inv_order = .{
        .role = .buffer_ro,
        .required = true,
        .rank = op_contract.Rank.exact(1),
        .dtypes = op_contract.DTypeSet.only(.uint32),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .at_least,
        .in_place_with = null,
    },
    .scores = .{
        .role = .buffer_ro,
        .required = true,
        .rank = op_contract.Rank.exact(1),
        .dtypes = op_contract.DTypeSet.only(.bfloat16),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .at_least,
        .in_place_with = null,
    },
    .shared_down = .{
        .role = .buffer_ro,
        .required = false,
        .rank = op_contract.Rank.exact(2),
        .dtypes = op_contract.DTypeSet.only(.bfloat16),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .gate_logit = .{
        .role = .buffer_ro,
        .required = false,
        .rank = op_contract.Rank.range(1, 2),
        .dtypes = op_contract.DTypeSet.only(.bfloat16),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .sigtab = .{
        .role = .buffer_ro,
        .required = false,
        .rank = op_contract.Rank.exact(1),
        .dtypes = op_contract.DTypeSet.only(.bfloat16),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .y_out = .{
        .role = .buffer_wo,
        .required = true,
        .rank = op_contract.Rank.exact(2),
        .dtypes = op_contract.DTypeSet.only(.bfloat16),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
});

const REDUCE_PLAIN_CONTRACT: op_contract.OpContract(ReduceArg, Route, ReduceScalars, ReduceDims) = .{
    .args = REDUCE_ARGS,
    .kernels = .init(.{ .metal = &.{gen.nax_bf16_moe_gather_reduce_plain_bf16_metal_fn} }),
    .dims = reduceDims,
};

const REDUCE_SHARED_CONTRACT: op_contract.OpContract(ReduceArg, Route, ReduceScalars, ReduceDims) = .{
    .args = REDUCE_ARGS,
    .kernels = .init(.{ .metal = &.{gen.nax_bf16_moe_gather_reduce_shared_bf16_metal_fn} }),
    .dims = reduceDims,
};

comptime {
    op_contract.assertValidDecl(&REDUCE_PLAIN_CONTRACT);
    op_contract.assertValidDecl(&REDUCE_SHARED_CONTRACT);
}

pub fn encodeMoeGatherReduce(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: GatherReduceSpec,
) DispatchError!void {
    const with_shared = spec.shared != null;
    const facts: op_contract.Facts(ReduceArg) = .init(.{
        .down_out = spec.down_out.facts(),
        .inv_order = spec.inv_order.facts(),
        .scores = spec.scores.facts(),
        .shared_down = if (spec.shared) |sh| sh.shared_down.facts() else null,
        .gate_logit = if (spec.shared) |sh| sh.gate_logit.facts() else null,
        .sigtab = if (spec.shared) |sh| sh.sigtab.facts() else null,
        .y_out = spec.y_out.facts(),
    });
    const v = if (with_shared)
        try op_contract.validate(&REDUCE_SHARED_CONTRACT, .metal, &facts, .{ .plan = spec.plan, .with_shared = true })
    else
        try op_contract.validate(&REDUCE_PLAIN_CONTRACT, .metal, &facts, .{ .plan = spec.plan, .with_shared = false });

    const p: mg.MoeGatherReduceParams = .{
        .m_tokens = v.dims.m_tokens,
        .h_dim = v.dims.h_dim,
        .topk = v.dims.topk,
    };
    const ticket = v.ticket();
    if (spec.shared) |sh| {
        const pso = try compileAndCheckPso(dev, cache, .{
            .fn_name_z = gen.nax_bf16_moe_gather_reduce_shared_bf16_metal_fn,
            .msl_source = gen.nax_bf16_moe_gather_reduce_shared_bf16_metal_msl,
            .math_mode = gen.nax_bf16_moe_gather_reduce_shared_bf16_metal_math_mode,
        }, mg.GATHER_REDUCE_TG_THREADS, disp.MAX_STATIC_TG_SRAM_BYTES);
        const root = mg.graph_nax_bf16_moe_gather_reduce_shared_bf16.single;
        try enc.bindPipeline(ticket, pso);
        try enc.setTensorReadOnly(spec.down_out, comptime bufSlot(root, "down_out"));
        try enc.setTensorReadOnly(spec.inv_order, comptime bufSlot(root, "inv_order"));
        try enc.setTensorReadOnly(spec.scores, comptime bufSlot(root, "scores"));
        try enc.setTensorReadOnly(sh.shared_down, comptime bufSlot(root, "shared_down"));
        try enc.setTensorReadOnly(sh.gate_logit, comptime bufSlot(root, "gate_logit"));
        try enc.setTensorReadOnly(sh.sigtab, comptime bufSlot(root, "sigtab"));
        try enc.setTensor(spec.y_out, comptime bufSlot(root, "y_out"));
        try enc.setValue(mg.MoeGatherReduceParams, &p, comptime paramsSlot(root));
        try enc.launchThreadgroups(ticket, .{ v.dims.grid_x, 1, 1 }, .{ mg.GATHER_REDUCE_TG_THREADS, 1, 1 });
    } else {
        const pso = try compileAndCheckPso(dev, cache, .{
            .fn_name_z = gen.nax_bf16_moe_gather_reduce_plain_bf16_metal_fn,
            .msl_source = gen.nax_bf16_moe_gather_reduce_plain_bf16_metal_msl,
            .math_mode = gen.nax_bf16_moe_gather_reduce_plain_bf16_metal_math_mode,
        }, mg.GATHER_REDUCE_TG_THREADS, disp.MAX_STATIC_TG_SRAM_BYTES);
        const root = mg.graph_nax_bf16_moe_gather_reduce_plain_bf16.single;
        try enc.bindPipeline(ticket, pso);
        try enc.setTensorReadOnly(spec.down_out, comptime bufSlot(root, "down_out"));
        try enc.setTensorReadOnly(spec.inv_order, comptime bufSlot(root, "inv_order"));
        try enc.setTensorReadOnly(spec.scores, comptime bufSlot(root, "scores"));
        try enc.setTensor(spec.y_out, comptime bufSlot(root, "y_out"));
        try enc.setValue(mg.MoeGatherReduceParams, &p, comptime paramsSlot(root));
        try enc.launchThreadgroups(ticket, .{ v.dims.grid_x, 1, 1 }, .{ mg.GATHER_REDUCE_TG_THREADS, 1, 1 });
    }
}

// =============================================================================
// Comptime ABI & Negative Contract Unit Tests
// =============================================================================

fn fakeFactsOffset(dtype: qs.types.DType, shape: []const i32, base_id: usize, byte_offset: u64) !op_contract.ArgFacts {
    const t = try qs.Tensor.initContiguous(@ptrFromInt(base_id * 0x10000), byte_offset, null, shape, dtype);
    return t.facts();
}

fn fakeFacts(dtype: qs.types.DType, shape: []const i32, base_id: usize) !op_contract.ArgFacts {
    return fakeFactsOffset(dtype, shape, base_id, 0);
}

test "moe_prefill_dispatch: zero defaults on all public descriptor structs" {
    inline for (.{
        MoePrefillRoutePlan,
        RoutePackSpec,
        CompactGateUpSwigluSpec,
        CompactDownSpec,
        SharedGateTailSpec,
        GatherReduceSpec,
    }) |T| {
        const si = @typeInfo(T).@"struct";
        inline for (si.field_attrs) |fa| {
            try std.testing.expect(fa.default_value_ptr == null);
        }
    }
}

test "moe_prefill_dispatch: comptime ABI slots and maxActiveTilesBound" {
    try std.testing.expectEqual(@as(u32, 0), bufSlot(mg.graph_nax_bf16_moe_compact_q4_g64_gateup_swiglu.single, "x"));
    try std.testing.expectEqual(@as(u32, 8), bufSlot(mg.graph_nax_bf16_moe_compact_q4_g64_gateup_swiglu.single, "y"));
    try std.testing.expectEqual(@as(u32, 9), paramsSlot(mg.graph_nax_bf16_moe_compact_q4_g64_gateup_swiglu.single));

    try std.testing.expectEqual(@as(u32, 0), bufSlot(mg.graph_nax_bf16_moe_compact_q4_g64_down.single, "x"));
    try std.testing.expectEqual(@as(u32, 6), bufSlot(mg.graph_nax_bf16_moe_compact_q4_g64_down.single, "y"));
    try std.testing.expectEqual(@as(u32, 7), paramsSlot(mg.graph_nax_bf16_moe_compact_q4_g64_down.single));

    try std.testing.expectEqual(@as(u32, 6), bufSlot(mg.graph_nax_bf16_moe_gather_reduce_shared_bf16.single, "y_out"));
    try std.testing.expectEqual(@as(u32, 7), paramsSlot(mg.graph_nax_bf16_moe_gather_reduce_shared_bf16.single));

    try std.testing.expectEqual(@as(u32, 8), maxActiveTilesBound(8, 256));
    try std.testing.expectEqual(@as(u32, 260), maxActiveTilesBound(512, 256));
    try std.testing.expectEqual(@as(u32, 764), maxActiveTilesBound(32768, 256));
    try std.testing.expectEqual(@as(u32, 2), maxActiveTilesBound(65, 2));
    try std.testing.expectEqual(@as(u32, 3), maxActiveTilesBound(66, 2));
}

test "moe_prefill_dispatch: negative contract tests fail closed" {
    // 1. Route pack refuses E > 256, non-multiple ta % topk, aliasing r_inds == row_map.
    const good_route: op_contract.Facts(RouteArg) = .init(.{
        .r_inds = try fakeFacts(.uint32, &.{128}, 1),
        .counts = try fakeFacts(.uint32, &.{256}, 2),
        .offsets = try fakeFacts(.uint32, &.{256}, 3),
        .tiles = try fakeFacts(.uint32, &.{ 128, 4 }, 4),
        .tile_count = try fakeFacts(.uint32, &.{1}, 5),
        .inv_order = try fakeFacts(.uint32, &.{128}, 6),
        .row_map = try fakeFacts(.uint32, &.{128}, 7),
    });
    _ = try op_contract.validate(&ROUTE_CONTRACT, .metal, &good_route, .{ .num_experts = 256, .topk = 8 });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTE_CONTRACT, .metal, &good_route, .{ .num_experts = 257, .topk = 8 }));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTE_CONTRACT, .metal, &good_route, .{ .num_experts = 256, .topk = 7 }));

    var aliased_route = good_route;
    aliased_route.set(.row_map, try fakeFacts(.uint32, &.{128}, 1)); // aliases r_inds
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTE_CONTRACT, .metal, &aliased_route, .{ .num_experts = 256, .topk = 8 }));

    // 2. Compact GateUp & Down tie inputs to MoePrefillRoutePlan (fail-closed).
    const good_plan: MoePrefillRoutePlan = .{
        .num_tokens = 16,
        .topk = 8,
        .total_assignments = 128,
        .num_experts = 4,
        .max_active_tiles = maxActiveTilesBound(128, 4), // 5
    };
    const good_gu: op_contract.Facts(CompactArg) = .init(.{
        .x = try fakeFacts(.bfloat16, &.{ 16, 128 }, 10),
        .w_q = try fakeFacts(.uint32, &.{ 4, 128, 16 }, 11),
        .w_s = try fakeFacts(.bfloat16, &.{ 4, 128, 2 }, 12),
        .w_b = try fakeFacts(.bfloat16, &.{ 4, 128, 2 }, 13),
        .tiles = try fakeFacts(.uint32, &.{ 8, 4 }, 14),
        .tile_count = try fakeFacts(.uint32, &.{1}, 15),
        .row_map = try fakeFacts(.uint32, &.{128}, 16),
        .sigtab = try fakeFacts(.bfloat16, &.{65536}, 17),
        .y = try fakeFacts(.bfloat16, &.{ 128, 64 }, 18),
    });
    _ = try op_contract.validate(&COMPACT_GATEUP_CONTRACT, .metal, &good_gu, .{ .plan = good_plan, .pair_swiglu = true });

    // (a) Undersized max_active_tiles (e.g. ceil(TA/64) instead of maxActiveTilesBound(TA, E)) rejected.
    var under_tiles_plan = good_plan;
    under_tiles_plan.max_active_tiles = 2; // ceil(128/64) = 2 < 5
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&COMPACT_GATEUP_CONTRACT, .metal, &good_gu, .{ .plan = under_tiles_plan, .pair_swiglu = true }));

    // (b) TA=512, E=256 with max_active_tiles=8 (ceil(512/64)) instead of bound 260 rejected.
    const big_e_gu: op_contract.Facts(CompactArg) = .init(.{
        .x = try fakeFacts(.bfloat16, &.{ 64, 128 }, 30),
        .w_q = try fakeFacts(.uint32, &.{ 256, 128, 16 }, 31),
        .w_s = try fakeFacts(.bfloat16, &.{ 256, 128, 2 }, 32),
        .w_b = try fakeFacts(.bfloat16, &.{ 256, 128, 2 }, 33),
        .tiles = try fakeFacts(.uint32, &.{ 260, 4 }, 34),
        .tile_count = try fakeFacts(.uint32, &.{1}, 35),
        .row_map = try fakeFacts(.uint32, &.{512}, 36),
        .sigtab = try fakeFacts(.bfloat16, &.{65536}, 37),
        .y = try fakeFacts(.bfloat16, &.{ 512, 64 }, 38),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&COMPACT_GATEUP_CONTRACT, .metal, &big_e_gu, .{
        .plan = .{ .num_tokens = 64, .topk = 8, .total_assignments = 512, .num_experts = 256, .max_active_tiles = 8 },
        .pair_swiglu = true,
    }));
    _ = try op_contract.validate(&COMPACT_GATEUP_CONTRACT, .metal, &big_e_gu, .{
        .plan = .{ .num_tokens = 64, .topk = 8, .total_assignments = 512, .num_experts = 256, .max_active_tiles = 260 },
        .pair_swiglu = true,
    });

    // (c) x_rows mismatch vs plan.num_tokens (x [8, 128] with act [128, 64], M=16, topk=8) rejected.
    var short_x_gu = good_gu;
    short_x_gu.set(.x, try fakeFacts(.bfloat16, &.{ 8, 128 }, 10));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&COMPACT_GATEUP_CONTRACT, .metal, &short_x_gu, .{ .plan = good_plan, .pair_swiglu = true }));

    // (d) Weight bank expert count mismatch vs route plan (route E=256 vs bank E=128) rejected.
    var half_bank_gu = big_e_gu;
    half_bank_gu.set(.w_q, try fakeFacts(.uint32, &.{ 128, 128, 16 }, 31));
    half_bank_gu.set(.w_s, try fakeFacts(.bfloat16, &.{ 128, 128, 2 }, 32));
    half_bank_gu.set(.w_b, try fakeFacts(.bfloat16, &.{ 128, 128, 2 }, 33));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&COMPACT_GATEUP_CONTRACT, .metal, &half_bank_gu, .{
        .plan = .{ .num_tokens = 64, .topk = 8, .total_assignments = 512, .num_experts = 256, .max_active_tiles = 260 },
        .pair_swiglu = true,
    }));

    // (e) Inconsistent plan (num_tokens * topk != total_assignments) rejected.
    var bad_plan = good_plan;
    bad_plan.num_tokens = 8;
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&COMPACT_GATEUP_CONTRACT, .metal, &good_gu, .{ .plan = bad_plan, .pair_swiglu = true }));

    // (f) Unaligned byte offsets for uint4 / bf16x4 loads rejected.
    var unaligned_wq_gu = good_gu;
    unaligned_wq_gu.set(.w_q, try fakeFactsOffset(.uint32, &.{ 4, 128, 16 }, 11, 4));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&COMPACT_GATEUP_CONTRACT, .metal, &unaligned_wq_gu, .{ .plan = good_plan, .pair_swiglu = true }));

    var unaligned_x_gu = good_gu;
    unaligned_x_gu.set(.x, try fakeFactsOffset(.bfloat16, &.{ 16, 128 }, 10, 2));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&COMPACT_GATEUP_CONTRACT, .metal, &unaligned_x_gu, .{ .plan = good_plan, .pair_swiglu = true }));

    var bad_k_gu = good_gu;
    bad_k_gu.set(.x, try fakeFacts(.bfloat16, &.{ 16, 96 }, 10));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&COMPACT_GATEUP_CONTRACT, .metal, &bad_k_gu, .{ .plan = good_plan, .pair_swiglu = true }));

    var bad_dtype_gu = good_gu;
    bad_dtype_gu.set(.x, try fakeFacts(.float16, &.{ 16, 128 }, 10));
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&COMPACT_GATEUP_CONTRACT, .metal, &bad_dtype_gu, .{ .plan = good_plan, .pair_swiglu = true }));

    var alias_gu = good_gu;
    alias_gu.set(.y, try fakeFacts(.bfloat16, &.{ 128, 64 }, 10));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&COMPACT_GATEUP_CONTRACT, .metal, &alias_gu, .{ .plan = good_plan, .pair_swiglu = true }));

    // (g) Compact Down rejects undersized max_active_tiles and act rows != plan.total_assignments.
    const good_dn: op_contract.Facts(CompactArg) = .init(.{
        .x = try fakeFacts(.bfloat16, &.{ 128, 64 }, 40),
        .w_q = try fakeFacts(.uint32, &.{ 4, 128, 8 }, 41),
        .w_s = try fakeFacts(.bfloat16, &.{ 4, 128, 1 }, 42),
        .w_b = try fakeFacts(.bfloat16, &.{ 4, 128, 1 }, 43),
        .tiles = try fakeFacts(.uint32, &.{ 8, 4 }, 44),
        .tile_count = try fakeFacts(.uint32, &.{1}, 45),
        .row_map = null,
        .sigtab = null,
        .y = try fakeFacts(.bfloat16, &.{ 128, 128 }, 46),
    });
    _ = try op_contract.validate(&COMPACT_DOWN_CONTRACT, .metal, &good_dn, .{ .plan = good_plan, .pair_swiglu = false });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&COMPACT_DOWN_CONTRACT, .metal, &good_dn, .{ .plan = under_tiles_plan, .pair_swiglu = false }));
    var short_act_dn = good_dn;
    short_act_dn.set(.x, try fakeFacts(.bfloat16, &.{ 64, 64 }, 40));
    short_act_dn.set(.y, try fakeFacts(.bfloat16, &.{ 64, 128 }, 46));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&COMPACT_DOWN_CONTRACT, .metal, &short_act_dn, .{ .plan = good_plan, .pair_swiglu = false }));

    // 3. GatherReduce refuses H % 4 != 0, plan mismatch, and misaligned byte offsets.
    const good_red: op_contract.Facts(ReduceArg) = .init(.{
        .down_out = try fakeFacts(.bfloat16, &.{ 128, 64 }, 20),
        .inv_order = try fakeFacts(.uint32, &.{128}, 21),
        .scores = try fakeFacts(.bfloat16, &.{128}, 22),
        .shared_down = try fakeFacts(.bfloat16, &.{ 16, 64 }, 23),
        .gate_logit = try fakeFacts(.bfloat16, &.{16}, 24),
        .sigtab = try fakeFacts(.bfloat16, &.{65536}, 25),
        .y_out = try fakeFacts(.bfloat16, &.{ 16, 64 }, 26),
    });
    _ = try op_contract.validate(&REDUCE_SHARED_CONTRACT, .metal, &good_red, .{ .plan = good_plan, .with_shared = true });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&REDUCE_SHARED_CONTRACT, .metal, &good_red, .{ .plan = bad_plan, .with_shared = true }));

    var bad_h_red = good_red;
    bad_h_red.set(.down_out, try fakeFacts(.bfloat16, &.{ 128, 62 }, 20));
    bad_h_red.set(.y_out, try fakeFacts(.bfloat16, &.{ 16, 62 }, 26));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&REDUCE_SHARED_CONTRACT, .metal, &bad_h_red, .{ .plan = good_plan, .with_shared = true }));

    var unaligned_red = good_red;
    unaligned_red.set(.down_out, try fakeFactsOffset(.bfloat16, &.{ 128, 64 }, 20, 2));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&REDUCE_SHARED_CONTRACT, .metal, &unaligned_red, .{ .plan = good_plan, .with_shared = true }));

    // 4. Route expert-ID host check refuses e >= E before launch (and null hostSlice).
    var ids_ok = [_]u32{ 0, 1, 7, 15 };
    const t_ok = try qs.Tensor.initContiguous(@ptrFromInt(0x1000), 0, @ptrCast(&ids_ok), &.{4}, .uint32);
    try validateRouteExpertIds(t_ok, 4, 16);

    var ids_oob_eq = [_]u32{ 0, 16, 2, 3 };
    const t_oob_eq = try qs.Tensor.initContiguous(@ptrFromInt(0x1000), 0, @ptrCast(&ids_oob_eq), &.{4}, .uint32);
    try std.testing.expectError(error.InvalidShape, validateRouteExpertIds(t_oob_eq, 4, 16));

    var ids_oob_hi = [_]u32{ 0, 1, 255, 3 };
    const t_oob_hi = try qs.Tensor.initContiguous(@ptrFromInt(0x1000), 0, @ptrCast(&ids_oob_hi), &.{4}, .uint32);
    try std.testing.expectError(error.InvalidShape, validateRouteExpertIds(t_oob_hi, 4, 16));

    const t_no_host = try qs.Tensor.initContiguous(@ptrFromInt(0x1000), 0, null, &.{4}, .uint32);
    try std.testing.expectError(error.InvalidShape, validateRouteExpertIds(t_no_host, 4, 16));
}
