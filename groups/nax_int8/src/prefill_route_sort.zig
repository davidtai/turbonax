// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for composable prefill MoE routing/sorting kernels:
//!   - HINT8 B256 Route (`L369` tiles, `L159` hist, `L160` scan [zero-param], `L161` scatter)
//!   - HINT4L Parallel Route (`L303` par_fast_inv, `L313` par_pass1, `L314` par_pass2_inv)
//!
//! ## Ordering & unwritten-slot contracts
//! All seven encoders run on a caller-owned single-CommandBuffer `qs.Encoder`. Whenever any input
//! tensor (`inds`, `tg_cnt`, `tg_base`, `sg_off`, `local_rank`, `block_hist`) was produced earlier
//! in the same compute encoder, the caller MUST issue `enc.memoryBarrierBuffers()` before calling
//! the consumer encoder, and again before any downstream kernel reads its outputs:
//!   - B256 multi-stage (`P > 8192`): `encodeMoeRouteHistB256` -> `enc.memoryBarrierBuffers()` ->
//!     `encodeMoeRouteScanB256` (passing the exact matching `total_pairs = P`) ->
//!     `enc.memoryBarrierBuffers()` -> `encodeMoeRouteScatterB256`. Passing mismatched intermediate
//!     buffers (`tg_cnt`, `tg_base`, `sg_off`) from a different `inds` or `P` can write past `P`
//!     or `b256MaxTiles(P)`.
//!   - HINT4L multi-stage (`513 <= P <= 8192`): `encodeMoeRouteParPass1` ->
//!     `enc.memoryBarrierBuffers()` -> `encodeMoeRouteParPass2Inv`. Passing mismatched
//!     `local_rank`/`block_hist` intermediates from a different `inds` or `P` can write past `P`.
//!   - Single-pass stages (`L369` `encodeMoeRouteTilesB256`, `L303` `encodeMoeRouteParFastInv`):
//!     require `enc.memoryBarrierBuffers()` after any producer of `inds` and before downstream reads.
//!
//! Unwritten logical slots (left unmodified; callers MUST NOT assume zero-initialization):
//!   - `L369` (`encodeMoeRouteTilesB256`): `tiles[tcount[0] * 4 .. b256MaxTiles(P) * 4)`, and
//!     `rmap[valid_total .. P)` / `order[valid_total .. P)` when `inds` contains out-of-range
//!     expert IDs (`>= E_DIM`).
//!   - `L160` (`encodeMoeRouteScanB256`): `tiles[tcount[0] * 4 .. b256MaxTiles(P) * 4)`.
//!   - `L161` (`encodeMoeRouteScatterB256`): `rmap[valid_total .. P)` / `order[valid_total .. P)`
//!     when `inds` contains out-of-range expert IDs (`>= E_DIM`).
//!   - `L303` / `L314` (`encodeMoeRouteParFastInv` / `encodeMoeRouteParPass2Inv`):
//!     `tiles[tile_meta[1] * 4 .. parMaxTiles(P) * 4)`, `sorted_pair[valid_cnt .. P)`,
//!     `rmap[valid_cnt .. P)`, and `inv_pair[pair]` for any pair with `inds[pair] >= E_DIM`.

const std = @import("std");
const qs = @import("quicksilver");
const op_contract = qs.op_contract;
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const dispatch = @import("dispatch.zig");

pub const E_DIM: u32 = graphs.SUPPORTED_EXPERTS;
pub const TOPK: u32 = graphs.PREFILL_ROUTER_TOPK;
pub const B256_BM: u32 = graphs.ROUTE_B256_BM;
pub const B256_NTG: u32 = graphs.ROUTE_B256_NTG;
pub const B256_NSG: u32 = 16;
pub const B256_SINGLE_TG_MAX_PAIRS: u32 = graphs.ROUTE_B256_SINGLE_TG_MAX_PAIRS;
pub const B256_MAX_PAIRS: u32 = 1_048_576;
pub const PAR_TILE_BM: u32 = graphs.ROUTE_PAR_TILE_BM;
pub const PAR_HOT_MIN_M: u32 = graphs.ROUTE_PAR_HOT_MIN_M;
pub const PAR_FAST_MAX_PAIRS: u32 = graphs.ROUTE_PAR_FAST_MAX_PAIRS;
pub const PAR_MAX_PAIRS: u32 = graphs.ROUTE_PAR_MAX_PAIRS;

pub fn b256MaxTiles(total_pairs: u32) u32 {
    return (total_pairs + B256_BM - 1) / B256_BM + @min(E_DIM, total_pairs);
}

pub fn parMaxTiles(total_pairs: u32) u32 {
    comptime std.debug.assert(PAR_TILE_BM == 32 and PAR_HOT_MIN_M <= 17);
    return @max(@as(u32, 1), @min(E_DIM, total_pairs) + total_pairs / PAR_TILE_BM);
}

pub fn parNumBlocks(total_pairs: u32) u32 {
    return (total_pairs + 255) / 256;
}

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

// ── 1. `L369`: `hint8_moe_route_tiles_b256` (MODE 7, P <= 8192) ─────────────

pub const RouteTilesB256Spec = struct {
    inds: qs.Tensor,
    tiles: qs.Tensor,
    tcount: qs.Tensor,
    rmap: qs.Tensor,
    order: qs.Tensor,
};

pub const RouteTilesB256Arg = enum(u8) { inds, tiles, tcount, rmap, order };

pub const RoutePairsDims = struct {
    total_pairs: u32,
};

fn validateRouteTilesB256Dims(
    facts: *const op_contract.Facts(RouteTilesB256Arg),
    _: void,
) op_contract.Error!op_contract.Need(RouteTilesB256Arg, RoutePairsDims) {
    const inf = facts.get(.inds) orelse return error.InvalidShape;
    const tf = facts.get(.tiles) orelse return error.InvalidShape;
    const tcf = facts.get(.tcount) orelse return error.InvalidShape;
    const rmf = facts.get(.rmap) orelse return error.InvalidShape;
    const ordf = facts.get(.order) orelse return error.InvalidShape;

    const p = try op_contract.checkedPosDimU32(inf.shape[0]);
    if (p > B256_SINGLE_TG_MAX_PAIRS) return error.InvalidShape;
    const max_t = b256MaxTiles(p);
    if (try op_contract.checkedPosDimU32(tf.shape[0]) != max_t * 4) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(tf, 16)) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(tcf.shape[0]) != 1) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(rmf.shape[0]) != p) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(ordf.shape[0]) != p) return error.InvalidShape;

    return .{
        .dims = .{ .total_pairs = p },
        .elems = .init(.{
            .inds = p,
            .tiles = @as(usize, max_t) * 4,
            .tcount = 1,
            .rmap = p,
            .order = p,
        }),
    };
}

/// Fail-closed contract for `L369` (`hint8_moe_route_tiles_b256`, `1 <= P <= 8192`).
/// Requires 16-byte aligned `tiles` (`uint4` stores) of length `b256MaxTiles(P) * 4`.
/// Unwritten slots: `tiles[tcount[0]*4 .. max_tiles*4)` and `rmap`/`order[valid_total .. P)`.
pub const ROUTE_TILES_B256_CONTRACT: op_contract.OpContract(RouteTilesB256Arg, dispatch.Route, void, RoutePairsDims) = .{
    .args = .init(.{
        .inds = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .tiles = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .tcount = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .rmap = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .order = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_moe_route_tiles_b256_e256_k8_bm64_metal_fn} }),
    .dims = validateRouteTilesB256Dims,
};

pub const ROUTE_TILES_B256_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_route_tiles_b256_e256_k8_bm64_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_route_tiles_b256_e256_k8_bm64_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_route_tiles_b256_e256_k8_bm64_metal_math_mode,
};

/// Encodes `L369` (`hint8_moe_route_tiles_b256`, single-TG `1 <= P <= 8192`).
/// Caller must issue `enc.memoryBarrierBuffers()` after any producer of `inds` and before
/// any downstream consumer of `tiles`/`tcount`/`rmap`/`order`.
pub fn encodeMoeRouteTilesB256(
    dev: qs.Device,
    pipelines: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: RouteTilesB256Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const facts: op_contract.Facts(RouteTilesB256Arg) = .init(.{
        .inds = spec.inds.facts(),
        .tiles = spec.tiles.facts(),
        .tcount = spec.tcount.facts(),
        .rmap = spec.rmap.facts(),
        .order = spec.order.facts(),
    });
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const v = try op_contract.validate(&ROUTE_TILES_B256_CONTRACT, .metal, &facts, {});

    const pso = try pipelines.getOrCompileBundle(dev, ROUTE_TILES_B256_BUNDLE);
    const tg: [3]u32 = .{ 512, 1, 1 };
    if (pso.max_tg_threads < tg[0]) return error.InvalidShape;
    const grid: [3]u32 = .{ 1, 1, 1 };
    const p: graphs.MoeGroupSmallMParams = .{ .total_pairs = v.dims.total_pairs };
    const root = graphs.graph_nax_int8_moe_route_tiles_b256_e256_k8_bm64.single;

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.inds, comptime bufSlot(root, "inds"));
    try enc.setTensor(spec.tiles, comptime bufSlot(root, "tiles"));
    try enc.setTensor(spec.tcount, comptime bufSlot(root, "tcount"));
    try enc.setTensor(spec.rmap, comptime bufSlot(root, "rmap"));
    try enc.setTensor(spec.order, comptime bufSlot(root, "order"));
    try enc.setValue(graphs.MoeGroupSmallMParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = graphNameFromBundle(ROUTE_TILES_B256_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 18496,
        },
    };
}

// ── 2. `L159`: `hint8_moe_route_hist_b256` (MODE 8, NTG=16) ─────────────────

pub const RouteHistB256Spec = struct {
    inds: qs.Tensor,
    tg_cnt: qs.Tensor,
    sg_off: qs.Tensor,
};

pub const RouteHistB256Arg = enum(u8) { inds, tg_cnt, sg_off };

fn validateRouteHistB256Dims(
    facts: *const op_contract.Facts(RouteHistB256Arg),
    _: void,
) op_contract.Error!op_contract.Need(RouteHistB256Arg, RoutePairsDims) {
    const inf = facts.get(.inds) orelse return error.InvalidShape;
    const tcf = facts.get(.tg_cnt) orelse return error.InvalidShape;
    const sgf = facts.get(.sg_off) orelse return error.InvalidShape;

    const p = try op_contract.checkedPosDimU32(inf.shape[0]);
    if (p <= B256_SINGLE_TG_MAX_PAIRS or p > B256_MAX_PAIRS) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(tcf.shape[0]) != B256_NTG * E_DIM) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(sgf.shape[0]) != B256_NTG * B256_NSG * E_DIM) return error.InvalidShape;

    return .{
        .dims = .{ .total_pairs = p },
        .elems = .init(.{
            .inds = p,
            .tg_cnt = @as(usize, B256_NTG) * @as(usize, E_DIM),
            .sg_off = @as(usize, B256_NTG) * @as(usize, B256_NSG) * @as(usize, E_DIM),
        }),
    };
}

/// Fail-closed contract for `L159` (`hint8_moe_route_hist_b256`, Stage 1/3 for `8192 < P <= 1_048_576`).
/// All logical elements of `tg_cnt` and `sg_off` are written.
pub const ROUTE_HIST_B256_CONTRACT: op_contract.OpContract(RouteHistB256Arg, dispatch.Route, void, RoutePairsDims) = .{
    .args = .init(.{
        .inds = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .tg_cnt = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .sg_off = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_moe_route_hist_b256_e256_ntg16_metal_fn} }),
    .dims = validateRouteHistB256Dims,
};

pub const ROUTE_HIST_B256_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_route_hist_b256_e256_ntg16_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_route_hist_b256_e256_ntg16_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_route_hist_b256_e256_ntg16_metal_math_mode,
};

/// Encodes `L159` (`hint8_moe_route_hist_b256`, Stage 1/3 of B256 split route for `P > 8192`).
/// Caller must issue `enc.memoryBarrierBuffers()` before calling `encodeMoeRouteScanB256` on
/// `tg_cnt`, and before `encodeMoeRouteScatterB256` reads `sg_off`.
pub fn encodeMoeRouteHistB256(
    dev: qs.Device,
    pipelines: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: RouteHistB256Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const facts: op_contract.Facts(RouteHistB256Arg) = .init(.{
        .inds = spec.inds.facts(),
        .tg_cnt = spec.tg_cnt.facts(),
        .sg_off = spec.sg_off.facts(),
    });
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const v = try op_contract.validate(&ROUTE_HIST_B256_CONTRACT, .metal, &facts, {});

    const pso = try pipelines.getOrCompileBundle(dev, ROUTE_HIST_B256_BUNDLE);
    const tg: [3]u32 = .{ 512, 1, 1 };
    if (pso.max_tg_threads < tg[0]) return error.InvalidShape;
    const grid: [3]u32 = .{ B256_NTG, 1, 1 };
    const p: graphs.MoeGroupSmallMParams = .{ .total_pairs = v.dims.total_pairs };
    const root = graphs.graph_nax_int8_moe_route_hist_b256_e256_ntg16.single;

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.inds, comptime bufSlot(root, "inds"));
    try enc.setTensor(spec.tg_cnt, comptime bufSlot(root, "tg_cnt"));
    try enc.setTensor(spec.sg_off, comptime bufSlot(root, "sg_off"));
    try enc.setValue(graphs.MoeGroupSmallMParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = graphNameFromBundle(ROUTE_HIST_B256_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 16384,
        },
    };
}

// ── 3. `L160`: `hint8_moe_route_scan_b256` (MODE 9, zero params) ────────────

comptime {
    @setEvalBranchQuota(200_000);
    const scan_abi = fusion.params.deriveRootAbiLayout(
        graphs.graph_nax_int8_moe_route_scan_b256_e256_bm64_ntg16.single,
        .metal,
    );
    std.debug.assert(!scan_abi.hasParamsBinding() and scan_abi.buffers.len == 4);
}

pub const RouteScanB256Spec = struct {
    /// Host-only pair count (`P > 8192`, matching Stage 1 `hist` and Stage 3 `scatter`) used to
    /// enforce exact `tiles.shape[0] == b256MaxTiles(P) * 4` sizing. Not passed to the GPU kernel
    /// (zero scalar params ABI matching v1).
    total_pairs: u32,
    tg_cnt: qs.Tensor,
    tiles: qs.Tensor,
    tcount: qs.Tensor,
    tg_base: qs.Tensor,
};

pub const RouteScanB256Arg = enum(u8) { tg_cnt, tiles, tcount, tg_base };

pub const RouteScanDims = struct {
    total_pairs: u32,
    max_tiles: u32,
};

fn validateRouteScanB256Dims(
    facts: *const op_contract.Facts(RouteScanB256Arg),
    total_pairs: u32,
) op_contract.Error!op_contract.Need(RouteScanB256Arg, RouteScanDims) {
    if (total_pairs <= B256_SINGLE_TG_MAX_PAIRS or total_pairs > B256_MAX_PAIRS) return error.InvalidShape;
    const tcf = facts.get(.tg_cnt) orelse return error.InvalidShape;
    const tf = facts.get(.tiles) orelse return error.InvalidShape;
    const cntf = facts.get(.tcount) orelse return error.InvalidShape;
    const tbf = facts.get(.tg_base) orelse return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(tcf.shape[0]) != B256_NTG * E_DIM) return error.InvalidShape;
    const max_t = b256MaxTiles(total_pairs);
    if (try op_contract.checkedPosDimU32(tf.shape[0]) != max_t * 4) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(tf, 16)) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(cntf.shape[0]) != 1) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(tbf.shape[0]) != B256_NTG * E_DIM) return error.InvalidShape;

    return .{
        .dims = .{ .total_pairs = total_pairs, .max_tiles = max_t },
        .elems = .init(.{
            .tg_cnt = @as(usize, B256_NTG) * @as(usize, E_DIM),
            .tiles = @as(usize, max_t) * 4,
            .tcount = 1,
            .tg_base = @as(usize, B256_NTG) * @as(usize, E_DIM),
        }),
    };
}

/// Fail-closed contract for `L160` (`hint8_moe_route_scan_b256`, Stage 2/3 for `8192 < P <= 1_048_576`).
/// Enforces `tiles.shape[0] == b256MaxTiles(total_pairs) * 4` and 16-byte `tiles` alignment
/// (`uint4` stores). Unwritten slots: `tiles[tcount[0]*4 .. b256MaxTiles(total_pairs)*4)`.
pub const ROUTE_SCAN_B256_CONTRACT: op_contract.OpContract(RouteScanB256Arg, dispatch.Route, u32, RouteScanDims) = .{
    .args = .init(.{
        .tg_cnt = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .tiles = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .tcount = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .tg_base = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_moe_route_scan_b256_e256_bm64_ntg16_metal_fn} }),
    .dims = validateRouteScanB256Dims,
};

pub const ROUTE_SCAN_B256_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_route_scan_b256_e256_bm64_ntg16_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_route_scan_b256_e256_bm64_ntg16_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_route_scan_b256_e256_bm64_ntg16_metal_math_mode,
};

/// Encodes `L160` (`hint8_moe_route_scan_b256`, Stage 2/3, zero scalar params).
/// Caller MUST pass the unmodified `tg_cnt` and matching `total_pairs` from `encodeMoeRouteHistB256`
/// separated by `enc.memoryBarrierBuffers()`, and issue `enc.memoryBarrierBuffers()` before
/// `encodeMoeRouteScatterB256` reads `tg_base` or downstream kernels read `tiles`/`tcount`.
pub fn encodeMoeRouteScanB256(
    dev: qs.Device,
    pipelines: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: RouteScanB256Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const facts: op_contract.Facts(RouteScanB256Arg) = .init(.{
        .tg_cnt = spec.tg_cnt.facts(),
        .tiles = spec.tiles.facts(),
        .tcount = spec.tcount.facts(),
        .tg_base = spec.tg_base.facts(),
    });
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const v = try op_contract.validate(&ROUTE_SCAN_B256_CONTRACT, .metal, &facts, spec.total_pairs);

    const pso = try pipelines.getOrCompileBundle(dev, ROUTE_SCAN_B256_BUNDLE);
    const tg: [3]u32 = .{ 512, 1, 1 };
    if (pso.max_tg_threads < tg[0]) return error.InvalidShape;
    const grid: [3]u32 = .{ 1, 1, 1 };
    const root = graphs.graph_nax_int8_moe_route_scan_b256_e256_bm64_ntg16.single;

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.tg_cnt, comptime bufSlot(root, "tg_cnt"));
    try enc.setTensor(spec.tiles, comptime bufSlot(root, "tiles"));
    try enc.setTensor(spec.tcount, comptime bufSlot(root, "tcount"));
    try enc.setTensor(spec.tg_base, comptime bufSlot(root, "tg_base"));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = graphNameFromBundle(ROUTE_SCAN_B256_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 2112,
        },
    };
}

// ── 4. `L161`: `hint8_moe_route_scatter_b256` (MODE 10, NTG=16) ─────────────

pub const RouteScatterB256Spec = struct {
    inds: qs.Tensor,
    tg_base: qs.Tensor,
    sg_off: qs.Tensor,
    rmap: qs.Tensor,
    order: qs.Tensor,
};

pub const RouteScatterB256Arg = enum(u8) { inds, tg_base, sg_off, rmap, order };

fn validateRouteScatterB256Dims(
    facts: *const op_contract.Facts(RouteScatterB256Arg),
    _: void,
) op_contract.Error!op_contract.Need(RouteScatterB256Arg, RoutePairsDims) {
    const inf = facts.get(.inds) orelse return error.InvalidShape;
    const tbf = facts.get(.tg_base) orelse return error.InvalidShape;
    const sgf = facts.get(.sg_off) orelse return error.InvalidShape;
    const rmf = facts.get(.rmap) orelse return error.InvalidShape;
    const ordf = facts.get(.order) orelse return error.InvalidShape;

    const p = try op_contract.checkedPosDimU32(inf.shape[0]);
    if (p <= B256_SINGLE_TG_MAX_PAIRS or p > B256_MAX_PAIRS) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(tbf.shape[0]) != B256_NTG * E_DIM) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(sgf.shape[0]) != B256_NTG * B256_NSG * E_DIM) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(rmf.shape[0]) != p) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(ordf.shape[0]) != p) return error.InvalidShape;

    return .{
        .dims = .{ .total_pairs = p },
        .elems = .init(.{
            .inds = p,
            .tg_base = @as(usize, B256_NTG) * @as(usize, E_DIM),
            .sg_off = @as(usize, B256_NTG) * @as(usize, B256_NSG) * @as(usize, E_DIM),
            .rmap = p,
            .order = p,
        }),
    };
}

/// Fail-closed contract for `L161` (`hint8_moe_route_scatter_b256`, Stage 3/3 for `8192 < P <= 1_048_576`).
/// Unwritten slots: `rmap[valid_total .. P)` and `order[valid_total .. P)` when `inds` contains IDs `>= E_DIM`.
pub const ROUTE_SCATTER_B256_CONTRACT: op_contract.OpContract(RouteScatterB256Arg, dispatch.Route, void, RoutePairsDims) = .{
    .args = .init(.{
        .inds = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .tg_base = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .sg_off = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .rmap = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .order = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_moe_route_scatter_b256_e256_k8_ntg16_metal_fn} }),
    .dims = validateRouteScatterB256Dims,
};

pub const ROUTE_SCATTER_B256_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_route_scatter_b256_e256_k8_ntg16_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_route_scatter_b256_e256_k8_ntg16_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_route_scatter_b256_e256_k8_ntg16_metal_math_mode,
};

/// Encodes `L161` (`hint8_moe_route_scatter_b256`, Stage 3/3 of B256 split route for `P > 8192`).
/// Caller MUST pass unmodified `tg_base` (from `encodeMoeRouteScanB256`) and `sg_off` (from
/// `encodeMoeRouteHistB256`) for the exact same `inds`, separated by `enc.memoryBarrierBuffers()`,
/// and issue `enc.memoryBarrierBuffers()` before downstream kernels read `rmap`/`order`.
pub fn encodeMoeRouteScatterB256(
    dev: qs.Device,
    pipelines: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: RouteScatterB256Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const facts: op_contract.Facts(RouteScatterB256Arg) = .init(.{
        .inds = spec.inds.facts(),
        .tg_base = spec.tg_base.facts(),
        .sg_off = spec.sg_off.facts(),
        .rmap = spec.rmap.facts(),
        .order = spec.order.facts(),
    });
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const v = try op_contract.validate(&ROUTE_SCATTER_B256_CONTRACT, .metal, &facts, {});

    const pso = try pipelines.getOrCompileBundle(dev, ROUTE_SCATTER_B256_BUNDLE);
    const tg: [3]u32 = .{ 512, 1, 1 };
    if (pso.max_tg_threads < tg[0]) return error.InvalidShape;
    const grid: [3]u32 = .{ B256_NTG, 1, 1 };
    const p: graphs.MoeGroupSmallMParams = .{ .total_pairs = v.dims.total_pairs };
    const root = graphs.graph_nax_int8_moe_route_scatter_b256_e256_k8_ntg16.single;

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.inds, comptime bufSlot(root, "inds"));
    try enc.setTensorReadOnly(spec.tg_base, comptime bufSlot(root, "tg_base"));
    try enc.setTensorReadOnly(spec.sg_off, comptime bufSlot(root, "sg_off"));
    try enc.setTensor(spec.rmap, comptime bufSlot(root, "rmap"));
    try enc.setTensor(spec.order, comptime bufSlot(root, "order"));
    try enc.setValue(graphs.MoeGroupSmallMParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = graphNameFromBundle(ROUTE_SCATTER_B256_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 16384,
        },
    };
}

// ── 5. `L303`: `hint4l_moe_route_par_fast_inv` (MODE 39 single-pass, P <= 512) ──

pub const RouteParFastInvSpec = struct {
    inds: qs.Tensor,
    sorted_pair: qs.Tensor,
    rmap: qs.Tensor,
    tiles: qs.Tensor,
    tile_meta: qs.Tensor,
    inv_pair: qs.Tensor,
};

pub const RouteParFastInvArg = enum(u8) { inds, sorted_pair, rmap, tiles, tile_meta, inv_pair };

fn validateRouteParFastInvDims(
    facts: *const op_contract.Facts(RouteParFastInvArg),
    _: void,
) op_contract.Error!op_contract.Need(RouteParFastInvArg, RoutePairsDims) {
    const inf = facts.get(.inds) orelse return error.InvalidShape;
    const spf = facts.get(.sorted_pair) orelse return error.InvalidShape;
    const rmf = facts.get(.rmap) orelse return error.InvalidShape;
    const tf = facts.get(.tiles) orelse return error.InvalidShape;
    const tmf = facts.get(.tile_meta) orelse return error.InvalidShape;
    const ipf = facts.get(.inv_pair) orelse return error.InvalidShape;

    const p = try op_contract.checkedPosDimU32(inf.shape[0]);
    if (p > PAR_FAST_MAX_PAIRS) return error.InvalidShape;
    const max_t = parMaxTiles(p);
    if (try op_contract.checkedPosDimU32(spf.shape[0]) != p) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(rmf.shape[0]) != p) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(tf.shape[0]) != max_t or
        try op_contract.checkedPosDimU32(tf.shape[1]) != 4) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(tf, 16)) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(tmf.shape[0]) != 4) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(ipf.shape[0]) != p) return error.InvalidShape;

    return .{
        .dims = .{ .total_pairs = p },
        .elems = .init(.{
            .inds = p,
            .sorted_pair = p,
            .rmap = p,
            .tiles = @as(usize, max_t) * 4,
            .tile_meta = 4,
            .inv_pair = p,
        }),
    };
}

/// Fail-closed contract for `L303` (`hint4l_moe_route_par_fast_inv`, single-pass `1 <= P <= 512`).
/// Requires 16-byte aligned `tiles` (`uint4` stores) of shape `[parMaxTiles(P), 4]`.
/// Unwritten slots: `tiles[tile_meta[1]*4 .. parMaxTiles(P)*4)`, `sorted_pair`/`rmap[valid_cnt .. P)`,
/// and `inv_pair[pair]` for out-of-range `inds[pair] >= E_DIM`.
pub const ROUTE_PAR_FAST_INV_CONTRACT: op_contract.OpContract(RouteParFastInvArg, dispatch.Route, void, RoutePairsDims) = .{
    .args = .init(.{
        .inds = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .sorted_pair = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .rmap = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .tiles = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .tile_meta = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .inv_pair = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_moe_route_par_fast_inv_e256_bm32_k8_h17_metal_fn} }),
    .dims = validateRouteParFastInvDims,
};

pub const ROUTE_PAR_FAST_INV_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_route_par_fast_inv_e256_bm32_k8_h17_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_route_par_fast_inv_e256_bm32_k8_h17_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_route_par_fast_inv_e256_bm32_k8_h17_metal_math_mode,
};

/// Encodes `L303` (`hint4l_moe_route_par_fast_inv`, single-pass `1 <= P <= 512`).
/// Caller must issue `enc.memoryBarrierBuffers()` after any producer of `inds` and before
/// downstream reads of `sorted_pair`/`rmap`/`tiles`/`tile_meta`/`inv_pair`.
pub fn encodeMoeRouteParFastInv(
    dev: qs.Device,
    pipelines: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: RouteParFastInvSpec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const facts: op_contract.Facts(RouteParFastInvArg) = .init(.{
        .inds = spec.inds.facts(),
        .sorted_pair = spec.sorted_pair.facts(),
        .rmap = spec.rmap.facts(),
        .tiles = spec.tiles.facts(),
        .tile_meta = spec.tile_meta.facts(),
        .inv_pair = spec.inv_pair.facts(),
    });
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const v = try op_contract.validate(&ROUTE_PAR_FAST_INV_CONTRACT, .metal, &facts, {});

    const pso = try pipelines.getOrCompileBundle(dev, ROUTE_PAR_FAST_INV_BUNDLE);
    const tg: [3]u32 = .{ 256, 1, 1 };
    if (pso.max_tg_threads < tg[0]) return error.InvalidShape;
    const grid: [3]u32 = .{ 1, 1, 1 };
    const p: graphs.MoeGroupSmallMParams = .{ .total_pairs = v.dims.total_pairs };
    const root = graphs.graph_nax_int8_moe_route_par_fast_inv_e256_bm32_k8_h17.single;

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.inds, comptime bufSlot(root, "inds"));
    try enc.setTensor(spec.sorted_pair, comptime bufSlot(root, "sorted_pair"));
    try enc.setTensor(spec.rmap, comptime bufSlot(root, "rmap"));
    try enc.setTensor(spec.tiles, comptime bufSlot(root, "tiles"));
    try enc.setTensor(spec.tile_meta, comptime bufSlot(root, "tile_meta"));
    try enc.setTensor(spec.inv_pair, comptime bufSlot(root, "inv_pair"));
    try enc.setValue(graphs.MoeGroupSmallMParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = graphNameFromBundle(ROUTE_PAR_FAST_INV_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 17536,
        },
    };
}

// ── 6. `L313`: `hint4l_moe_route_par_pass1` (MODE 38, 513 <= P <= 8192) ─────

pub const RouteParPass1Spec = struct {
    inds: qs.Tensor,
    local_rank: qs.Tensor,
    block_hist: qs.Tensor,
};

pub const RouteParPass1Arg = enum(u8) { inds, local_rank, block_hist };

pub const RouteParPassDims = struct {
    total_pairs: u32,
    num_blocks: u32,
};

fn validateRouteParPass1Dims(
    facts: *const op_contract.Facts(RouteParPass1Arg),
    _: void,
) op_contract.Error!op_contract.Need(RouteParPass1Arg, RouteParPassDims) {
    const inf = facts.get(.inds) orelse return error.InvalidShape;
    const lrf = facts.get(.local_rank) orelse return error.InvalidShape;
    const bhf = facts.get(.block_hist) orelse return error.InvalidShape;

    const p = try op_contract.checkedPosDimU32(inf.shape[0]);
    if (p <= PAR_FAST_MAX_PAIRS or p > PAR_MAX_PAIRS) return error.InvalidShape;
    const nb = parNumBlocks(p);
    if (try op_contract.checkedPosDimU32(lrf.shape[0]) != p) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(bhf.shape[0]) != nb or
        try op_contract.checkedPosDimU32(bhf.shape[1]) != E_DIM) return error.InvalidShape;

    return .{
        .dims = .{ .total_pairs = p, .num_blocks = nb },
        .elems = .init(.{
            .inds = p,
            .local_rank = p,
            .block_hist = @as(usize, nb) * @as(usize, E_DIM),
        }),
    };
}

/// Fail-closed contract for `L313` (`hint4l_moe_route_par_pass1`, Pass 1/2 for `513 <= P <= 8192`).
/// All logical elements of `local_rank` and `block_hist` are written.
pub const ROUTE_PAR_PASS1_CONTRACT: op_contract.OpContract(RouteParPass1Arg, dispatch.Route, void, RouteParPassDims) = .{
    .args = .init(.{
        .inds = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .local_rank = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .block_hist = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_moe_route_par_pass1_e256_metal_fn} }),
    .dims = validateRouteParPass1Dims,
};

pub const ROUTE_PAR_PASS1_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_route_par_pass1_e256_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_route_par_pass1_e256_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_route_par_pass1_e256_metal_math_mode,
};

/// Encodes `L313` (`hint4l_moe_route_par_pass1`, Pass 1/2 for `513 <= P <= 8192`).
/// Caller must issue `enc.memoryBarrierBuffers()` before calling `encodeMoeRouteParPass2Inv`.
pub fn encodeMoeRouteParPass1(
    dev: qs.Device,
    pipelines: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: RouteParPass1Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const facts: op_contract.Facts(RouteParPass1Arg) = .init(.{
        .inds = spec.inds.facts(),
        .local_rank = spec.local_rank.facts(),
        .block_hist = spec.block_hist.facts(),
    });
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const v = try op_contract.validate(&ROUTE_PAR_PASS1_CONTRACT, .metal, &facts, {});

    const pso = try pipelines.getOrCompileBundle(dev, ROUTE_PAR_PASS1_BUNDLE);
    const tg: [3]u32 = .{ 256, 1, 1 };
    if (pso.max_tg_threads < tg[0]) return error.InvalidShape;
    const grid: [3]u32 = .{ v.dims.num_blocks, 1, 1 };
    const p: graphs.MoeGroupSmallMParams = .{ .total_pairs = v.dims.total_pairs };
    const root = graphs.graph_nax_int8_moe_route_par_pass1_e256.single;

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.inds, comptime bufSlot(root, "inds"));
    try enc.setTensor(spec.local_rank, comptime bufSlot(root, "local_rank"));
    try enc.setTensor(spec.block_hist, comptime bufSlot(root, "block_hist"));
    try enc.setValue(graphs.MoeGroupSmallMParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = graphNameFromBundle(ROUTE_PAR_PASS1_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 8192,
        },
    };
}

// ── 7. `L314`: `hint4l_moe_route_par_pass2_inv` (MODE 39 pass 2, 513..8192) ──

pub const RouteParPass2InvSpec = struct {
    inds: qs.Tensor,
    local_rank: qs.Tensor,
    block_hist: qs.Tensor,
    sorted_pair: qs.Tensor,
    rmap: qs.Tensor,
    tiles: qs.Tensor,
    tile_meta: qs.Tensor,
    inv_pair: qs.Tensor,
};

pub const RouteParPass2InvArg = enum(u8) { inds, local_rank, block_hist, sorted_pair, rmap, tiles, tile_meta, inv_pair };

fn validateRouteParPass2InvDims(
    facts: *const op_contract.Facts(RouteParPass2InvArg),
    _: void,
) op_contract.Error!op_contract.Need(RouteParPass2InvArg, RouteParPassDims) {
    const inf = facts.get(.inds) orelse return error.InvalidShape;
    const lrf = facts.get(.local_rank) orelse return error.InvalidShape;
    const bhf = facts.get(.block_hist) orelse return error.InvalidShape;
    const spf = facts.get(.sorted_pair) orelse return error.InvalidShape;
    const rmf = facts.get(.rmap) orelse return error.InvalidShape;
    const tf = facts.get(.tiles) orelse return error.InvalidShape;
    const tmf = facts.get(.tile_meta) orelse return error.InvalidShape;
    const ipf = facts.get(.inv_pair) orelse return error.InvalidShape;

    const p = try op_contract.checkedPosDimU32(inf.shape[0]);
    if (p <= PAR_FAST_MAX_PAIRS or p > PAR_MAX_PAIRS) return error.InvalidShape;
    const nb = parNumBlocks(p);
    const max_t = parMaxTiles(p);
    if (try op_contract.checkedPosDimU32(lrf.shape[0]) != p) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(bhf.shape[0]) != nb or
        try op_contract.checkedPosDimU32(bhf.shape[1]) != E_DIM) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(spf.shape[0]) != p) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(rmf.shape[0]) != p) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(tf.shape[0]) != max_t or
        try op_contract.checkedPosDimU32(tf.shape[1]) != 4) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(tf, 16)) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(tmf.shape[0]) != 4) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(ipf.shape[0]) != p) return error.InvalidShape;

    return .{
        .dims = .{ .total_pairs = p, .num_blocks = nb },
        .elems = .init(.{
            .inds = p,
            .local_rank = p,
            .block_hist = @as(usize, nb) * @as(usize, E_DIM),
            .sorted_pair = p,
            .rmap = p,
            .tiles = @as(usize, max_t) * 4,
            .tile_meta = 4,
            .inv_pair = p,
        }),
    };
}

/// Fail-closed contract for `L314` (`hint4l_moe_route_par_pass2_inv`, Pass 2/2 for `513 <= P <= 8192`).
/// Requires 16-byte aligned `tiles` (`uint4` stores) of shape `[parMaxTiles(P), 4]`.
/// Unwritten slots: `tiles[tile_meta[1]*4 .. parMaxTiles(P)*4)`, `sorted_pair`/`rmap[valid_cnt .. P)`,
/// and `inv_pair[pair]` for out-of-range `inds[pair] >= E_DIM`.
pub const ROUTE_PAR_PASS2_INV_CONTRACT: op_contract.OpContract(RouteParPass2InvArg, dispatch.Route, void, RouteParPassDims) = .{
    .args = .init(.{
        .inds = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .local_rank = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .block_hist = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .sorted_pair = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .rmap = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .tiles = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .tile_meta = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .inv_pair = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_moe_route_par_pass2_inv_e256_bm32_k8_h17_metal_fn} }),
    .dims = validateRouteParPass2InvDims,
};

pub const ROUTE_PAR_PASS2_INV_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_route_par_pass2_inv_e256_bm32_k8_h17_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_route_par_pass2_inv_e256_bm32_k8_h17_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_route_par_pass2_inv_e256_bm32_k8_h17_metal_math_mode,
};

/// Encodes `L314` (`hint4l_moe_route_par_pass2_inv`, Pass 2/2 for `513 <= P <= 8192`).
/// Caller MUST pass unmodified `local_rank` and `block_hist` produced by `encodeMoeRouteParPass1`
/// for the exact same `inds`, separated by `enc.memoryBarrierBuffers()`, and issue
/// `enc.memoryBarrierBuffers()` before downstream kernels read its outputs.
pub fn encodeMoeRouteParPass2Inv(
    dev: qs.Device,
    pipelines: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: RouteParPass2InvSpec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const facts: op_contract.Facts(RouteParPass2InvArg) = .init(.{
        .inds = spec.inds.facts(),
        .local_rank = spec.local_rank.facts(),
        .block_hist = spec.block_hist.facts(),
        .sorted_pair = spec.sorted_pair.facts(),
        .rmap = spec.rmap.facts(),
        .tiles = spec.tiles.facts(),
        .tile_meta = spec.tile_meta.facts(),
        .inv_pair = spec.inv_pair.facts(),
    });
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const v = try op_contract.validate(&ROUTE_PAR_PASS2_INV_CONTRACT, .metal, &facts, {});

    const pso = try pipelines.getOrCompileBundle(dev, ROUTE_PAR_PASS2_INV_BUNDLE);
    const tg: [3]u32 = .{ 256, 1, 1 };
    if (pso.max_tg_threads < tg[0]) return error.InvalidShape;
    const grid: [3]u32 = .{ v.dims.num_blocks, 1, 1 };
    const p: graphs.MoeGroupSmallMParams = .{ .total_pairs = v.dims.total_pairs };
    const root = graphs.graph_nax_int8_moe_route_par_pass2_inv_e256_bm32_k8_h17.single;

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.inds, comptime bufSlot(root, "inds"));
    try enc.setTensorReadOnly(spec.local_rank, comptime bufSlot(root, "local_rank"));
    try enc.setTensorReadOnly(spec.block_hist, comptime bufSlot(root, "block_hist"));
    try enc.setTensor(spec.sorted_pair, comptime bufSlot(root, "sorted_pair"));
    try enc.setTensor(spec.rmap, comptime bufSlot(root, "rmap"));
    try enc.setTensor(spec.tiles, comptime bufSlot(root, "tiles"));
    try enc.setTensor(spec.tile_meta, comptime bufSlot(root, "tile_meta"));
    try enc.setTensor(spec.inv_pair, comptime bufSlot(root, "inv_pair"));
    try enc.setValue(graphs.MoeGroupSmallMParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = graphNameFromBundle(ROUTE_PAR_PASS2_INV_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 1152,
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

test "prefill_route_sort: ABI slots and fail-closed contracts" {
    const ok369: op_contract.Facts(RouteTilesB256Arg) = .init(.{
        .inds = fakeFacts(1, &.{B256_SINGLE_TG_MAX_PAIRS}, .uint32),
        .tiles = fakeFacts(2, &.{b256MaxTiles(B256_SINGLE_TG_MAX_PAIRS) * 4}, .uint32),
        .tcount = fakeFacts(3, &.{1}, .uint32),
        .rmap = fakeFacts(4, &.{B256_SINGLE_TG_MAX_PAIRS}, .uint32),
        .order = fakeFacts(5, &.{B256_SINGLE_TG_MAX_PAIRS}, .uint32),
    });
    try std.testing.expectEqual(B256_SINGLE_TG_MAX_PAIRS, (try op_contract.validate(&ROUTE_TILES_B256_CONTRACT, .metal, &ok369, {})).dims.total_pairs);
    var bad_align369 = ok369;
    bad_align369.set(.tiles, fakeFactsOffset(2, &.{b256MaxTiles(B256_SINGLE_TG_MAX_PAIRS) * 4}, .uint32, 4));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTE_TILES_B256_CONTRACT, .metal, &bad_align369, {}));
    const over369: op_contract.Facts(RouteTilesB256Arg) = .init(.{
        .inds = fakeFacts(1, &.{B256_SINGLE_TG_MAX_PAIRS + 1}, .uint32),
        .tiles = fakeFacts(2, &.{b256MaxTiles(B256_SINGLE_TG_MAX_PAIRS + 1) * 4}, .uint32),
        .tcount = fakeFacts(3, &.{1}, .uint32),
        .rmap = fakeFacts(4, &.{B256_SINGLE_TG_MAX_PAIRS + 1}, .uint32),
        .order = fakeFacts(5, &.{B256_SINGLE_TG_MAX_PAIRS + 1}, .uint32),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTE_TILES_B256_CONTRACT, .metal, &over369, {}));

    const ok159: op_contract.Facts(RouteHistB256Arg) = .init(.{
        .inds = fakeFacts(1, &.{10232}, .uint32),
        .tg_cnt = fakeFacts(2, &.{B256_NTG * E_DIM}, .uint32),
        .sg_off = fakeFacts(3, &.{B256_NTG * B256_NSG * E_DIM}, .uint32),
    });
    try std.testing.expectEqual(@as(u32, 10232), (try op_contract.validate(&ROUTE_HIST_B256_CONTRACT, .metal, &ok159, {})).dims.total_pairs);
    var under159 = ok159;
    under159.set(.inds, fakeFacts(1, &.{B256_SINGLE_TG_MAX_PAIRS}, .uint32));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTE_HIST_B256_CONTRACT, .metal, &under159, {}));

    const ok160: op_contract.Facts(RouteScanB256Arg) = .init(.{
        .tg_cnt = fakeFacts(1, &.{B256_NTG * E_DIM}, .uint32),
        .tiles = fakeFacts(2, &.{b256MaxTiles(10232) * 4}, .uint32),
        .tcount = fakeFacts(3, &.{1}, .uint32),
        .tg_base = fakeFacts(4, &.{B256_NTG * E_DIM}, .uint32),
    });
    try std.testing.expectEqual(b256MaxTiles(10232), (try op_contract.validate(&ROUTE_SCAN_B256_CONTRACT, .metal, &ok160, 10232)).dims.max_tiles);
    // Refuses undersized tiles (e.g. P=141792 passed with 385*4 tiles) and out-of-range P (<= 8192 or > 1_048_576).
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTE_SCAN_B256_CONTRACT, .metal, &ok160, 141792));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTE_SCAN_B256_CONTRACT, .metal, &ok160, B256_SINGLE_TG_MAX_PAIRS));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTE_SCAN_B256_CONTRACT, .metal, &ok160, B256_MAX_PAIRS + 1));
    var bad160 = ok160;
    bad160.set(.tiles, fakeFacts(2, &.{385 * 4}, .uint32));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTE_SCAN_B256_CONTRACT, .metal, &bad160, 141792));
    var bad_align160 = ok160;
    bad_align160.set(.tiles, fakeFactsOffset(2, &.{b256MaxTiles(10232) * 4}, .uint32, 4));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTE_SCAN_B256_CONTRACT, .metal, &bad_align160, 10232));

    const ok161: op_contract.Facts(RouteScatterB256Arg) = .init(.{
        .inds = fakeFacts(1, &.{10232}, .uint32),
        .tg_base = fakeFacts(2, &.{B256_NTG * E_DIM}, .uint32),
        .sg_off = fakeFacts(3, &.{B256_NTG * B256_NSG * E_DIM}, .uint32),
        .rmap = fakeFacts(4, &.{10232}, .uint32),
        .order = fakeFacts(5, &.{10232}, .uint32),
    });
    try std.testing.expectEqual(@as(u32, 10232), (try op_contract.validate(&ROUTE_SCATTER_B256_CONTRACT, .metal, &ok161, {})).dims.total_pairs);
    const under161: op_contract.Facts(RouteScatterB256Arg) = .init(.{
        .inds = fakeFacts(1, &.{B256_SINGLE_TG_MAX_PAIRS}, .uint32),
        .tg_base = fakeFacts(2, &.{B256_NTG * E_DIM}, .uint32),
        .sg_off = fakeFacts(3, &.{B256_NTG * B256_NSG * E_DIM}, .uint32),
        .rmap = fakeFacts(4, &.{B256_SINGLE_TG_MAX_PAIRS}, .uint32),
        .order = fakeFacts(5, &.{B256_SINGLE_TG_MAX_PAIRS}, .uint32),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTE_SCATTER_B256_CONTRACT, .metal, &under161, {}));

    const ok303: op_contract.Facts(RouteParFastInvArg) = .init(.{
        .inds = fakeFacts(1, &.{512}, .uint32),
        .sorted_pair = fakeFacts(2, &.{512}, .uint32),
        .rmap = fakeFacts(3, &.{512}, .uint32),
        .tiles = fakeFacts(4, &.{ parMaxTiles(512), 4 }, .uint32),
        .tile_meta = fakeFacts(5, &.{4}, .uint32),
        .inv_pair = fakeFacts(6, &.{512}, .uint32),
    });
    try std.testing.expectEqual(@as(u32, 512), (try op_contract.validate(&ROUTE_PAR_FAST_INV_CONTRACT, .metal, &ok303, {})).dims.total_pairs);
    var bad_align303 = ok303;
    bad_align303.set(.tiles, fakeFactsOffset(4, &.{ parMaxTiles(512), 4 }, .uint32, 8));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTE_PAR_FAST_INV_CONTRACT, .metal, &bad_align303, {}));
    const over303: op_contract.Facts(RouteParFastInvArg) = .init(.{
        .inds = fakeFacts(1, &.{513}, .uint32),
        .sorted_pair = fakeFacts(2, &.{513}, .uint32),
        .rmap = fakeFacts(3, &.{513}, .uint32),
        .tiles = fakeFacts(4, &.{ parMaxTiles(513), 4 }, .uint32),
        .tile_meta = fakeFacts(5, &.{4}, .uint32),
        .inv_pair = fakeFacts(6, &.{513}, .uint32),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTE_PAR_FAST_INV_CONTRACT, .metal, &over303, {}));

    const ok313: op_contract.Facts(RouteParPass1Arg) = .init(.{
        .inds = fakeFacts(1, &.{4096}, .uint32),
        .local_rank = fakeFacts(2, &.{4096}, .uint8),
        .block_hist = fakeFacts(3, &.{ parNumBlocks(4096), E_DIM }, .uint32),
    });
    try std.testing.expectEqual(@as(u32, 16), (try op_contract.validate(&ROUTE_PAR_PASS1_CONTRACT, .metal, &ok313, {})).dims.num_blocks);
    const under313: op_contract.Facts(RouteParPass1Arg) = .init(.{
        .inds = fakeFacts(1, &.{512}, .uint32),
        .local_rank = fakeFacts(2, &.{512}, .uint8),
        .block_hist = fakeFacts(3, &.{ 2, E_DIM }, .uint32),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTE_PAR_PASS1_CONTRACT, .metal, &under313, {}));

    const ok314: op_contract.Facts(RouteParPass2InvArg) = .init(.{
        .inds = fakeFacts(1, &.{4096}, .uint32),
        .local_rank = fakeFacts(2, &.{4096}, .uint8),
        .block_hist = fakeFacts(3, &.{ parNumBlocks(4096), E_DIM }, .uint32),
        .sorted_pair = fakeFacts(4, &.{4096}, .uint32),
        .rmap = fakeFacts(5, &.{4096}, .uint32),
        .tiles = fakeFacts(6, &.{ parMaxTiles(4096), 4 }, .uint32),
        .tile_meta = fakeFacts(7, &.{4}, .uint32),
        .inv_pair = fakeFacts(8, &.{4096}, .uint32),
    });
    try std.testing.expectEqual(@as(u32, 4096), (try op_contract.validate(&ROUTE_PAR_PASS2_INV_CONTRACT, .metal, &ok314, {})).dims.total_pairs);
    var bad_align314 = ok314;
    bad_align314.set(.tiles, fakeFactsOffset(6, &.{ parMaxTiles(4096), 4 }, .uint32, 4));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROUTE_PAR_PASS2_INV_CONTRACT, .metal, &bad_align314, {}));
}
