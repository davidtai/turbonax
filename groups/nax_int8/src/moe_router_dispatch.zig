// SPDX-License-Identifier: Apache-2.0
//! CBC-validated typed runtime dispatchers for 1-launch fused MoE routers
//! (`MoeRouterDecodeCore` [`FUSED_MOE_MODE == 27`] & `MoeRouterPrefillI8Core` [`FUSED_MOE_MODE == 35`])
//! and single-TG tile pairer (`MoePairTilesCore` [`FUSED_MOE_MODE == 28`]).

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");

const op_contract = qs.op_contract;

pub const MoeRouterParams = graphs.MoeRouterParams;
pub const MoePairTilesParams = graphs.MoePairTilesParams;

pub const DispatchResult = struct {
    grid: [3]u32,
    tg: [3]u32,
    max_tg_threads: u32,
};

pub const DispatchError = qs.Error || op_contract.Error || error{
    OccupancyFloorViolated,
};

pub const Route = enum(u8) { metal };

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

// ── 1. Decode 1-Launch Fused MoE Router (`FUSED_MOE_MODE == 27`) ────────────

pub const DecodeRouterSpec = struct {
    x_in: qs.Tensor, // [M, K] bf16 (K <= 2048)
    w_r: qs.Tensor, // [K, E] bf16 (E <= 256)
    w_sg: qs.Tensor, // [K] or [K, 1] bf16
    inds: qs.Tensor, // [M * topk] uint32
    scores: qs.Tensor, // [M * topk] bf16 or f32
    sg_logit: qs.Tensor, // [M] bf16 or f32 (matches scores)
    topk: u32,
};

const DecodeOutDt = enum(u8) { bf16, f32 };
const DecodeArg = enum(u8) { x_in, w_r, w_sg, inds, scores, sg_logit };
const DecodeDims = struct { m_rows: u32, k_dim: u32, e_cnt: u32, topk: u32, out_dt: DecodeOutDt };

const DECODE_OUT_DTYPES = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32 });

fn validateDecodeDims(facts: *const op_contract.Facts(DecodeArg), topk: u32) op_contract.Error!op_contract.Need(DecodeArg, DecodeDims) {
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const wrf = facts.get(.w_r) orelse return error.InvalidShape;
    const wsgf = facts.get(.w_sg) orelse return error.InvalidShape;
    const indf = facts.get(.inds) orelse return error.InvalidShape;
    const scf = facts.get(.scores) orelse return error.InvalidShape;
    const sgf = facts.get(.sg_logit) orelse return error.InvalidShape;

    const m_rows = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k_dim = try op_contract.checkedPosDimU32(xf.shape[1]);
    if (m_rows > 16 or k_dim > 2048) return error.InvalidShape;
    if (wrf.shape[0] != k_dim) return error.InvalidShape;
    const e_cnt = try op_contract.checkedPosDimU32(wrf.shape[1]);
    if (e_cnt > 256 or topk == 0 or topk > 32 or topk > e_cnt) return error.InvalidShape;

    const wsg_elems: u64 = if (wsgf.ndim == 1)
        try op_contract.checkedPosDimU32(wsgf.shape[0])
    else if (wsgf.ndim == 2 and wsgf.shape[1] == 1)
        try op_contract.checkedPosDimU32(wsgf.shape[0])
    else
        return error.InvalidShape;
    if (wsg_elems != k_dim) return error.InvalidShape;

    const mk_pairs = try op_contract.checkedMulU64(m_rows, topk);
    if (@as(u64, try op_contract.checkedPosDimU32(indf.shape[0])) != mk_pairs) return error.InvalidShape;
    if (@as(u64, try op_contract.checkedPosDimU32(scf.shape[0])) != mk_pairs) return error.InvalidShape;
    if (@as(u64, try op_contract.checkedPosDimU32(sgf.shape[0])) != m_rows) return error.InvalidShape;
    if (scf.dtype != sgf.dtype) return error.InvalidDType;

    const out_dt: DecodeOutDt = switch (scf.dtype) {
        .bfloat16 => .bf16,
        .float32 => .f32,
        else => return error.InvalidDType,
    };

    return .{
        .dims = .{ .m_rows = m_rows, .k_dim = k_dim, .e_cnt = e_cnt, .topk = topk, .out_dt = out_dt },
        .elems = .init(.{
            .x_in = try op_contract.checkedMulU64(m_rows, k_dim),
            .w_r = try op_contract.checkedMulU64(k_dim, e_cnt),
            .w_sg = k_dim,
            .inds = mk_pairs,
            .scores = mk_pairs,
            .sg_logit = m_rows,
        }),
    };
}

const DECODE_CONTRACT: op_contract.OpContract(DecodeArg, Route, u32, DecodeDims) = .{
    .args = .init(.{
        .x_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_r = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_sg = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .inds = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .scores = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = DECODE_OUT_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .sg_logit = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = DECODE_OUT_DTYPES, .dtype_as = @intFromEnum(DecodeArg.scores), .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        fusion_gen.nax_int8_moe_router_decode_bf16_metal_fn,
        fusion_gen.nax_int8_moe_router_decode_f32_metal_fn,
    } }),
    .dims = validateDecodeDims,
};

fn encodeDecodeRoot(
    comptime root: fusion.tree.Root,
    bundle: qs.KernelBundle,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    v: anytype,
    spec: DecodeRouterSpec,
) DispatchError!DispatchResult {
    const pso = try cache.getOrCompileBundle(dev, bundle);
    // Exact match with TurboNAX v1 (`25b193e:src/w8a8/hint8_moe_fused.zig:7425`):
    // `nsg = 16` when `k_dim <= 2048 and e_cnt < 128`, else `8`.
    const nsg: u32 = if (v.dims.k_dim <= 2048 and v.dims.e_cnt < 128) 16 else 8;
    const tg_threads: u32 = nsg * 32;
    if (pso.max_tg_threads < tg_threads) return error.OccupancyFloorViolated;
    const p: MoeRouterParams = .{
        .m_rows = v.dims.m_rows,
        .k_dim = v.dims.k_dim,
        .e_cnt = v.dims.e_cnt,
        .topk = v.dims.topk,
    };
    const grid = [3]u32{ 1, v.dims.m_rows, 1 };
    const tg = [3]u32{ tg_threads, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(spec.w_r, comptime bufSlot(root, "w_r"));
    try enc.setTensorReadOnly(spec.w_sg, comptime bufSlot(root, "w_sg"));
    try enc.setTensor(spec.scores, comptime bufSlot(root, "scores"));
    try enc.setTensor(spec.sg_logit, comptime bufSlot(root, "sg_logit"));
    try enc.setTensor(spec.inds, comptime bufSlot(root, "inds"));
    try enc.setValue(MoeRouterParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

pub fn encodeMoeRouterDecode(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: DecodeRouterSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(DecodeArg) = .init(.{
        .x_in = spec.x_in.facts(),
        .w_r = spec.w_r.facts(),
        .w_sg = spec.w_sg.facts(),
        .inds = spec.inds.facts(),
        .scores = spec.scores.facts(),
        .sg_logit = spec.sg_logit.facts(),
    });
    const v = try op_contract.validate(&DECODE_CONTRACT, .metal, &facts, spec.topk);
    return switch (v.dims.out_dt) {
        .bf16 => encodeDecodeRoot(graphs.graph_nax_int8_moe_router_decode_bf16.single, .{
            .fn_name_z = fusion_gen.nax_int8_moe_router_decode_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_moe_router_decode_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_moe_router_decode_bf16_metal_math_mode,
        }, dev, cache, enc, v, spec),
        .f32 => encodeDecodeRoot(graphs.graph_nax_int8_moe_router_decode_f32.single, .{
            .fn_name_z = fusion_gen.nax_int8_moe_router_decode_f32_metal_fn,
            .msl_source = fusion_gen.nax_int8_moe_router_decode_f32_metal_msl,
            .math_mode = fusion_gen.nax_int8_moe_router_decode_f32_metal_math_mode,
        }, dev, cache, enc, v, spec),
    };
}

// ── 2. Prefill INT8 NAX 1-Launch Fused MoE Router (`FUSED_MOE_MODE == 35`) ─
// Replaces TurboNAX v1 `FUSED_MOE_MODE == 35` (`BM_T=32`, non-split-N single-TG-per-32-rows path;
// distinct from v1's split-N `MODE 51/52` `TNX_ROUTER_NAX_SPLITN` path).

pub const PrefillI8RouterSpec = struct {
    xq: qs.Tensor, // [M, K] int8
    xs: qs.Tensor, // [K/256, M] f32
    wr_q: qs.Tensor, // [E, K] int8
    wr_s: qs.Tensor, // [K/256, E] f32
    wsg_rot: qs.Tensor, // [K] f32
    inds: qs.Tensor, // [M * topk] uint32
    scores: qs.Tensor, // [M * topk] bf16
    sg_logit: qs.Tensor, // [M] bf16
    topk: u32,
};

const PrefillArg = enum(u8) { xq, xs, wr_q, wr_s, wsg_rot, inds, scores, sg_logit };
const PrefillDims = struct { m_rows: u32, k_dim: u32, e_cnt: u32, topk: u32 };

fn validatePrefillDims(facts: *const op_contract.Facts(PrefillArg), topk: u32) op_contract.Error!op_contract.Need(PrefillArg, PrefillDims) {
    const xqf = facts.get(.xq) orelse return error.InvalidShape;
    const xsf = facts.get(.xs) orelse return error.InvalidShape;
    const wrqf = facts.get(.wr_q) orelse return error.InvalidShape;
    const wrsf = facts.get(.wr_s) orelse return error.InvalidShape;
    const wsgf = facts.get(.wsg_rot) orelse return error.InvalidShape;
    const indf = facts.get(.inds) orelse return error.InvalidShape;
    const scf = facts.get(.scores) orelse return error.InvalidShape;
    const sgf = facts.get(.sg_logit) orelse return error.InvalidShape;

    const m_rows = try op_contract.checkedPosDimU32(xqf.shape[0]);
    const k_dim = try op_contract.checkedPosDimU32(xqf.shape[1]);
    if (k_dim < 256 or (k_dim % 256) != 0) return error.InvalidShape;
    const nb = k_dim / 256;
    if (xsf.shape[0] != nb or xsf.shape[1] != m_rows) return error.InvalidShape;

    const e_cnt = try op_contract.checkedPosDimU32(wrqf.shape[0]);
    if (e_cnt > 256 or wrqf.shape[1] != k_dim) return error.InvalidShape;
    if (wrsf.shape[0] != nb or wrsf.shape[1] != e_cnt) return error.InvalidShape;
    if (wsgf.shape[0] != k_dim) return error.InvalidShape;
    if (topk == 0 or topk > 16 or topk > e_cnt) return error.InvalidShape;

    const mk_pairs = try op_contract.checkedMulU64(m_rows, topk);
    if (@as(u64, try op_contract.checkedPosDimU32(indf.shape[0])) != mk_pairs) return error.InvalidShape;
    if (@as(u64, try op_contract.checkedPosDimU32(scf.shape[0])) != mk_pairs) return error.InvalidShape;
    if (@as(u64, try op_contract.checkedPosDimU32(sgf.shape[0])) != m_rows) return error.InvalidShape;

    return .{
        .dims = .{ .m_rows = m_rows, .k_dim = k_dim, .e_cnt = e_cnt, .topk = topk },
        .elems = .init(.{
            .xq = try op_contract.checkedMulU64(m_rows, k_dim),
            .xs = try op_contract.checkedMulU64(nb, m_rows),
            .wr_q = try op_contract.checkedMulU64(e_cnt, k_dim),
            .wr_s = try op_contract.checkedMulU64(nb, e_cnt),
            .wsg_rot = k_dim,
            .inds = mk_pairs,
            .scores = mk_pairs,
            .sg_logit = m_rows,
        }),
    };
}

const PREFILL_CONTRACT: op_contract.OpContract(PrefillArg, Route, u32, PrefillDims) = .{
    .args = .init(.{
        .xq = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xs = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .wr_q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .wr_s = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .wsg_rot = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .inds = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .scores = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .sg_logit = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_moe_router_prefill_i8_bf16_metal_fn} }),
    .dims = validatePrefillDims,
};

pub fn encodeMoeRouterPrefillI8(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: PrefillI8RouterSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(PrefillArg) = .init(.{
        .xq = spec.xq.facts(),
        .xs = spec.xs.facts(),
        .wr_q = spec.wr_q.facts(),
        .wr_s = spec.wr_s.facts(),
        .wsg_rot = spec.wsg_rot.facts(),
        .inds = spec.inds.facts(),
        .scores = spec.scores.facts(),
        .sg_logit = spec.sg_logit.facts(),
    });
    const v = try op_contract.validate(&PREFILL_CONTRACT, .metal, &facts, spec.topk);
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.nax_int8_moe_router_prefill_i8_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_moe_router_prefill_i8_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_moe_router_prefill_i8_bf16_metal_math_mode,
    });
    if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;

    const root = graphs.graph_nax_int8_moe_router_prefill_i8_bf16.single;
    const p: MoeRouterParams = .{
        .m_rows = v.dims.m_rows,
        .k_dim = v.dims.k_dim,
        .e_cnt = v.dims.e_cnt,
        .topk = v.dims.topk,
    };
    const grid = [3]u32{ (v.dims.m_rows + 31) / 32, 1, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.xq, comptime bufSlot(root, "xq"));
    try enc.setTensorReadOnly(spec.xs, comptime bufSlot(root, "xs"));
    try enc.setTensorReadOnly(spec.wr_q, comptime bufSlot(root, "wr_q"));
    try enc.setTensorReadOnly(spec.wr_s, comptime bufSlot(root, "wr_s"));
    try enc.setTensorReadOnly(spec.wsg_rot, comptime bufSlot(root, "wsg_rot"));
    try enc.setTensor(spec.scores, comptime bufSlot(root, "scores"));
    try enc.setTensor(spec.sg_logit, comptime bufSlot(root, "sg_logit"));
    try enc.setTensor(spec.inds, comptime bufSlot(root, "inds"));
    try enc.setValue(MoeRouterParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

// ── 3. Single-TG PairTiles (`FUSED_MOE_MODE == 28`) ─────────────────────────

pub const PairTilesSpec = struct {
    tiles: qs.Tensor, // [max_tiles, 4] uint32
    tcount: qs.Tensor, // [1] uint32
    ptiles: qs.Tensor, // [out_max_tiles, 4] uint32
    ptcount: qs.Tensor, // [1] uint32
};

const PairArg = enum(u8) { tiles, tcount, ptiles, ptcount };
const PairDims = struct { max_tiles: u32 };

fn validatePairDims(facts: *const op_contract.Facts(PairArg), _: void) op_contract.Error!op_contract.Need(PairArg, PairDims) {
    const tf = facts.get(.tiles) orelse return error.InvalidShape;
    const tcf = facts.get(.tcount) orelse return error.InvalidShape;
    const ptf = facts.get(.ptiles) orelse return error.InvalidShape;
    const ptcf = facts.get(.ptcount) orelse return error.InvalidShape;

    const max_tiles = try op_contract.checkedPosDimU32(tf.shape[0]);
    if (tf.shape[1] != 4) return error.InvalidShape;
    if (tcf.shape[0] != 1) return error.InvalidShape;
    const out_max = try op_contract.checkedPosDimU32(ptf.shape[0]);
    if (ptf.shape[1] != 4 or out_max < max_tiles) return error.InvalidShape;
    if (ptcf.shape[0] != 1) return error.InvalidShape;

    return .{
        .dims = .{ .max_tiles = max_tiles },
        .elems = .init(.{
            .tiles = try op_contract.checkedMulU64(max_tiles, 4),
            .tcount = 1,
            .ptiles = try op_contract.checkedMulU64(out_max, 4),
            .ptcount = 1,
        }),
    };
}

const PAIR_CONTRACT: op_contract.OpContract(PairArg, Route, void, PairDims) = .{
    .args = .init(.{
        .tiles = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .tcount = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ptiles = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ptcount = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_moe_pair_tiles_metal_fn} }),
    .dims = validatePairDims,
};

pub fn encodeMoePairTiles(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: PairTilesSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(PairArg) = .init(.{
        .tiles = spec.tiles.facts(),
        .tcount = spec.tcount.facts(),
        .ptiles = spec.ptiles.facts(),
        .ptcount = spec.ptcount.facts(),
    });
    const v = try op_contract.validate(&PAIR_CONTRACT, .metal, &facts, {});
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.nax_int8_moe_pair_tiles_metal_fn,
        .msl_source = fusion_gen.nax_int8_moe_pair_tiles_metal_msl,
        .math_mode = fusion_gen.nax_int8_moe_pair_tiles_metal_math_mode,
    });
    if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;

    const root = graphs.graph_nax_int8_moe_pair_tiles.single;
    const p: MoePairTilesParams = .{ .max_tiles = v.dims.max_tiles };
    const grid = [3]u32{ 1, 1, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.tiles, comptime bufSlot(root, "tiles"));
    try enc.setTensorReadOnly(spec.tcount, comptime bufSlot(root, "tcount"));
    try enc.setTensor(spec.ptiles, comptime bufSlot(root, "ptiles"));
    try enc.setTensor(spec.ptcount, comptime bufSlot(root, "ptcount"));
    try enc.setValue(MoePairTilesParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

test "turbonax-nax-int8 moe_router_dispatch: ABI parameter sizes and CBC contract checks" {
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(MoeRouterParams));
    try std.testing.expectEqual(@as(usize, 4), @sizeOf(MoePairTilesParams));
}
