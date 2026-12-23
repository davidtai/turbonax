// SPDX-License-Identifier: Apache-2.0
//! Single-owner typed runtime dispatch and Metal PSO occupancy-floor gate for
//! composable Standard BF16 QSA attention graphs (`turbonax-attn` BF16 lane).
//!
//! Covers all 6 BF16 QSA graphs here (plus `qsa_pooled_decode_dispatch.zig` for the 7th):
//! - `qsa_score_bf16` (`SparseBlockScoreCore`)
//! - `qsa_select_topk` (`QsaSelectPackedCore`, served `tnx_qsa_select_packed` `TGS=512 K=512 DIGITS=11`)
//! - `qsa_gather_prefill_bf16` (`SparseGatherSdpaPrefillCore`)
//! - `qsa_gather_decode_partial_bf16` (`QsaDecodePartsCore`, served `tnx_qsa_decode_parts` `GQA=8 CH=32`)
//! - `qsa_gather_decode_merge_bf16` (`QsaDecodeMergeCore`, served `tnx_qsa_decode_merge` `NS=65`)
//! - `qsa_tree_decode_batch_bf16` (`QsaTreeDecSoloMultiQCore`, served `tnx_qsa_tree_dec_solo_multiq` `GQA=8 NS=40 W=4`)

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");

const op_contract = qs.op_contract;

pub const QsaScoreParams = graphs.QsaScoreParams;
pub const QsaSelectTopKParams = graphs.QsaSelectTopKParams;
pub const QsaGatherPrefillParams = graphs.QsaGatherPrefillParams;
pub const QsaGatherDecodePartialParams = graphs.QsaGatherDecodePartialParams;
pub const QsaTreeDecodeBatchParams = graphs.QsaTreeDecodeBatchParams;

pub const SIMD_WIDTH: u32 = 32;
pub const MAX_STATIC_TG_SRAM_STD_BYTES: u32 = 16384;
pub const MAX_STATIC_TG_SRAM_TREE_BYTES: u32 = 32768;
pub const QSA_IDX_DIM: u32 = 128;
pub const QSA_MAX_HEAD_DIM: u32 = 256;
pub const QSA_SELECT_K: u32 = 512;
pub const QSA_DECODE_MERGE_NS: u32 = 65;
pub const QSA_TREE_DECODE_NS: u32 = 40;
pub const QSA_TREE_DECODE_MAX_W: u32 = 8;
pub const QSA_GQA_SERVED: u32 = 8;

pub const GraphId = enum(u8) {
    qsa_score_bf16,
    qsa_select_topk,
    qsa_gather_prefill_bf16,
    qsa_gather_decode_partial_bf16,
    qsa_gather_decode_merge_bf16,
    qsa_tree_decode_batch_bf16_w2,
    qsa_tree_decode_batch_bf16_w3,
    qsa_tree_decode_batch_bf16,
    qsa_tree_decode_batch_bf16_w5,
    qsa_tree_decode_batch_bf16_w6,
    qsa_tree_decode_batch_bf16_w7,
    qsa_tree_decode_batch_bf16_w8,
};

pub const OccupancyContract = struct {
    required_tg_threads: u32,
    required_simdgroups: u32,
    max_static_tg_sram_bytes: u32,
};

pub const PsoMetrics = struct {
    max_total_threads_per_threadgroup: u32,
    thread_execution_width: u32,
    static_tg_memory_bytes: u32,
};

pub const CompiledPipeline = struct {
    pso: qs.Pipeline,
    metrics: PsoMetrics,
};

pub const DispatchResult = struct {
    graph_id: GraphId,
    grid: [3]u32,
    tg: [3]u32,
    metrics: PsoMetrics,
};

pub const OccupancyError = error{
    OccupancyFloorFailed,
    ThreadgroupSramExceeded,
};

pub const DispatchError = qs.Error || OccupancyError;

pub const Route = enum(u8) {
    metal = 0,
};

fn ceilDivPos(a: u32, b: u32) u32 {
    return ((a - 1) / b) + 1;
}

fn checkedStrideU32(s: i64) op_contract.Error!u32 {
    if (s < 0 or s > std.math.maxInt(u32)) return error.InvalidShape;
    return @intCast(s);
}

fn bufSlot(comptime root: fusion.tree.Root, comptime name: []const u8) u32 {
    return comptime blk: {
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        for (abi.buffers) |b| {
            if (std.mem.eql(u8, b.name, name)) break :blk b.index;
        }
        @compileError("unknown attn bf16 buffer operand: " ++ name);
    };
}

fn paramsSlot(comptime root: fusion.tree.Root) u32 {
    return comptime blk: {
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        if (!abi.hasParamsBinding()) @compileError("graph elides params binding: " ++ root.id());
        break :blk abi.params_buffer_index;
    };
}

pub fn kernelBundle(graph_id: GraphId) qs.KernelBundle {
    return switch (graph_id) {
        .qsa_score_bf16 => .{
            .fn_name_z = fusion_gen.qsa_score_bf16_metal_fn,
            .msl_source = fusion_gen.qsa_score_bf16_metal_msl,
            .math_mode = fusion_gen.qsa_score_bf16_metal_math_mode,
        },
        .qsa_select_topk => .{
            .fn_name_z = fusion_gen.qsa_select_topk_metal_fn,
            .msl_source = fusion_gen.qsa_select_topk_metal_msl,
            .math_mode = fusion_gen.qsa_select_topk_metal_math_mode,
        },
        .qsa_gather_prefill_bf16 => .{
            .fn_name_z = fusion_gen.qsa_gather_prefill_bf16_metal_fn,
            .msl_source = fusion_gen.qsa_gather_prefill_bf16_metal_msl,
            .math_mode = fusion_gen.qsa_gather_prefill_bf16_metal_math_mode,
        },
        .qsa_gather_decode_partial_bf16 => .{
            .fn_name_z = fusion_gen.qsa_gather_decode_partial_bf16_metal_fn,
            .msl_source = fusion_gen.qsa_gather_decode_partial_bf16_metal_msl,
            .math_mode = fusion_gen.qsa_gather_decode_partial_bf16_metal_math_mode,
        },
        .qsa_gather_decode_merge_bf16 => .{
            .fn_name_z = fusion_gen.qsa_gather_decode_merge_bf16_metal_fn,
            .msl_source = fusion_gen.qsa_gather_decode_merge_bf16_metal_msl,
            .math_mode = fusion_gen.qsa_gather_decode_merge_bf16_metal_math_mode,
        },
        .qsa_tree_decode_batch_bf16_w2 => .{
            .fn_name_z = fusion_gen.qsa_tree_decode_batch_bf16_w2_metal_fn,
            .msl_source = fusion_gen.qsa_tree_decode_batch_bf16_w2_metal_msl,
            .math_mode = fusion_gen.qsa_tree_decode_batch_bf16_w2_metal_math_mode,
        },
        .qsa_tree_decode_batch_bf16_w3 => .{
            .fn_name_z = fusion_gen.qsa_tree_decode_batch_bf16_w3_metal_fn,
            .msl_source = fusion_gen.qsa_tree_decode_batch_bf16_w3_metal_msl,
            .math_mode = fusion_gen.qsa_tree_decode_batch_bf16_w3_metal_math_mode,
        },
        .qsa_tree_decode_batch_bf16 => .{
            .fn_name_z = fusion_gen.qsa_tree_decode_batch_bf16_metal_fn,
            .msl_source = fusion_gen.qsa_tree_decode_batch_bf16_metal_msl,
            .math_mode = fusion_gen.qsa_tree_decode_batch_bf16_metal_math_mode,
        },
        .qsa_tree_decode_batch_bf16_w5 => .{
            .fn_name_z = fusion_gen.qsa_tree_decode_batch_bf16_w5_metal_fn,
            .msl_source = fusion_gen.qsa_tree_decode_batch_bf16_w5_metal_msl,
            .math_mode = fusion_gen.qsa_tree_decode_batch_bf16_w5_metal_math_mode,
        },
        .qsa_tree_decode_batch_bf16_w6 => .{
            .fn_name_z = fusion_gen.qsa_tree_decode_batch_bf16_w6_metal_fn,
            .msl_source = fusion_gen.qsa_tree_decode_batch_bf16_w6_metal_msl,
            .math_mode = fusion_gen.qsa_tree_decode_batch_bf16_w6_metal_math_mode,
        },
        .qsa_tree_decode_batch_bf16_w7 => .{
            .fn_name_z = fusion_gen.qsa_tree_decode_batch_bf16_w7_metal_fn,
            .msl_source = fusion_gen.qsa_tree_decode_batch_bf16_w7_metal_msl,
            .math_mode = fusion_gen.qsa_tree_decode_batch_bf16_w7_metal_math_mode,
        },
        .qsa_tree_decode_batch_bf16_w8 => .{
            .fn_name_z = fusion_gen.qsa_tree_decode_batch_bf16_w8_metal_fn,
            .msl_source = fusion_gen.qsa_tree_decode_batch_bf16_w8_metal_msl,
            .math_mode = fusion_gen.qsa_tree_decode_batch_bf16_w8_metal_math_mode,
        },
    };
}

pub fn validatePsoOccupancy(metrics: PsoMetrics, contract: OccupancyContract) OccupancyError!void {
    if (contract.required_tg_threads == 0 or contract.required_simdgroups == 0) {
        return error.OccupancyFloorFailed;
    }
    if (metrics.thread_execution_width == 0) return error.OccupancyFloorFailed;
    if ((contract.required_tg_threads % metrics.thread_execution_width) != 0) {
        return error.OccupancyFloorFailed;
    }
    if ((contract.required_tg_threads / metrics.thread_execution_width) != contract.required_simdgroups) {
        return error.OccupancyFloorFailed;
    }
    if (metrics.max_total_threads_per_threadgroup < contract.required_tg_threads) {
        return error.OccupancyFloorFailed;
    }
    if (metrics.static_tg_memory_bytes > contract.max_static_tg_sram_bytes) {
        return error.ThreadgroupSramExceeded;
    }
}

pub fn psoMetrics(pso: qs.Pipeline) PsoMetrics {
    return .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = 0,
    };
}

pub fn compileAndValidatePipeline(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    graph_id: GraphId,
    require_nax: bool,
    occupancy: OccupancyContract,
) (qs.Error || OccupancyError)!CompiledPipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (require_nax and !dev.info.supportsNax()) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, kernelBundle(graph_id));
    const metrics = psoMetrics(pso);
    try validatePsoOccupancy(metrics, occupancy);
    return .{ .pso = pso, .metrics = metrics };
}

fn parse3Or4HeadTensor(f: op_contract.ArgFacts) op_contract.Error!struct { heads: u32, len: u32, d: u32 } {
    return switch (f.ndim) {
        3 => .{
            .heads = try op_contract.checkedPosDimU32(f.shape[0]),
            .len = try op_contract.checkedPosDimU32(f.shape[1]),
            .d = try op_contract.checkedPosDimU32(f.shape[2]),
        },
        4 => blk: {
            if (try op_contract.checkedPosDimU32(f.shape[0]) != 1) return error.InvalidShape;
            break :blk .{
                .heads = try op_contract.checkedPosDimU32(f.shape[1]),
                .len = try op_contract.checkedPosDimU32(f.shape[2]),
                .d = try op_contract.checkedPosDimU32(f.shape[3]),
            };
        },
        else => error.InvalidShape,
    };
}

fn headTensorStrides(f: op_contract.ArgFacts) op_contract.Error![3]u32 {
    return switch (f.ndim) {
        3 => .{
            try checkedStrideU32(f.strides[0]),
            try checkedStrideU32(f.strides[1]),
            try checkedStrideU32(f.strides[2]),
        },
        4 => .{
            try checkedStrideU32(f.strides[1]),
            try checkedStrideU32(f.strides[2]),
            try checkedStrideU32(f.strides[3]),
        },
        else => error.InvalidShape,
    };
}

// ── 1. QSA Sparse Block Score BF16 ───────────────────────────────────────────

pub const QsaScoreOptions = struct {
    blk_size: u32,
    q_offset: u32,
    is_causal: bool,
};

pub const QsaScoreBuffers = struct {
    q_idx: qs.Tensor,
    k_pool: qs.Tensor,
    scores: qs.Tensor,
};

pub const QsaScoreArg = enum(u8) {
    q_idx = 0,
    k_pool = 1,
    scores = 2,
};

pub const QsaScoreDims = struct {
    h_idx: u32,
    s_len: u32,
    nb: u32,
};

fn qsaScoreDims(
    facts: *const op_contract.Facts(QsaScoreArg),
    opts: QsaScoreOptions,
) op_contract.Error!op_contract.Need(QsaScoreArg, QsaScoreDims) {
    const qf = facts.get(.q_idx) orelse return error.InvalidShape;
    const kf = facts.get(.k_pool) orelse return error.InvalidShape;
    const sf = facts.get(.scores) orelse return error.InvalidShape;
    if (opts.blk_size == 0) return error.InvalidShape;

    const h_idx: u32 = switch (qf.ndim) {
        3 => try op_contract.checkedPosDimU32(qf.shape[0]),
        4 => blk: {
            if (try op_contract.checkedPosDimU32(qf.shape[0]) != 1) return error.InvalidShape;
            break :blk try op_contract.checkedPosDimU32(qf.shape[1]);
        },
        else => return error.InvalidShape,
    };
    const s_len: u32 = if (qf.ndim == 3)
        try op_contract.checkedPosDimU32(qf.shape[1])
    else
        try op_contract.checkedPosDimU32(qf.shape[2]);
    const qd: u32 = try op_contract.checkedPosDimU32(qf.shape[qf.ndim - 1]);
    if (qd != QSA_IDX_DIM) return error.InvalidShape;

    const nb: u32 = switch (kf.ndim) {
        2 => try op_contract.checkedPosDimU32(kf.shape[0]),
        3 => blk: {
            if (try op_contract.checkedPosDimU32(kf.shape[0]) != 1) return error.InvalidShape;
            break :blk try op_contract.checkedPosDimU32(kf.shape[1]);
        },
        else => return error.InvalidShape,
    };
    if (try op_contract.checkedPosDimU32(kf.shape[kf.ndim - 1]) != QSA_IDX_DIM) return error.InvalidShape;
    if (sf.ndim != 2 or
        try op_contract.checkedPosDimU32(sf.shape[0]) != s_len or
        try op_contract.checkedPosDimU32(sf.shape[1]) != nb)
    {
        return error.InvalidShape;
    }

    return .{
        .dims = .{ .h_idx = h_idx, .s_len = s_len, .nb = nb },
        .elems = .init(.{
            .q_idx = try op_contract.checkedMulU64(try op_contract.checkedMulU64(h_idx, s_len), QSA_IDX_DIM),
            .k_pool = try op_contract.checkedMulU64(nb, QSA_IDX_DIM),
            .scores = try op_contract.checkedMulU64(s_len, nb),
        }),
    };
}

pub const QSA_SCORE_BF16_CONTRACT: op_contract.OpContract(QsaScoreArg, Route, QsaScoreOptions, QsaScoreDims) = .{
    .args = .init(.{
        .q_idx = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(3, 4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .k_pool = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(2, 3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = @intFromEnum(QsaScoreArg.q_idx), .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .scores = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_score_bf16_metal_fn} }),
    .dims = qsaScoreDims,
};

pub fn encodeQsaScore(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: QsaScoreBuffers,
    opts: QsaScoreOptions,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(QsaScoreArg) = .init(.{
        .q_idx = bufs.q_idx.facts(),
        .k_pool = bufs.k_pool.facts(),
        .scores = bufs.scores.facts(),
    });
    const v = try op_contract.validate(&QSA_SCORE_BF16_CONTRACT, .metal, &facts, opts);
    const compiled = try compileAndValidatePipeline(dev, cache, .qsa_score_bf16, false, .{
        .required_tg_threads = 4 * SIMD_WIDTH,
        .required_simdgroups = 4,
        .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_STD_BYTES,
    });
    const params_val: QsaScoreParams = .{
        .nb = v.dims.nb,
        .s_len = v.dims.s_len,
        .h_idx = v.dims.h_idx,
        .blk_size = opts.blk_size,
        .q_offset = opts.q_offset,
        .is_causal = if (opts.is_causal) 1 else 0,
    };
    const grid = [3]u32{ ceilDivPos(v.dims.nb, 4), v.dims.s_len, 1 };
    const tg = [3]u32{ 4 * SIMD_WIDTH, 1, 1 };
    const root = graphs.graph_qsa_score_bf16.single;
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, compiled.pso);
    try enc.setTensorReadOnly(bufs.q_idx, comptime bufSlot(root, "q_idx"));
    try enc.setTensorReadOnly(bufs.k_pool, comptime bufSlot(root, "k_pool"));
    try enc.setTensor(bufs.scores, comptime bufSlot(root, "scores"));
    try enc.setValue(QsaScoreParams, &params_val, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .graph_id = .qsa_score_bf16, .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

// ── 2. Served QSA Packed Radix Top-K (`QsaSelectPackedCore`, K=512, TG=512) ──

pub const QsaSelectTopKOptions = struct {
    q_offset: i32,
    ratio: u32,
};

pub const QsaSelectTopKBuffers = struct {
    scores: qs.Tensor,
    ids: qs.Tensor,
};

pub const QsaSelectTopKArg = enum(u8) {
    scores = 0,
    ids = 1,
};

pub const QsaSelectTopKDims = struct {
    seq_len: u32,
    nb: u32,
};

fn qsaSelectTopKDims(
    facts: *const op_contract.Facts(QsaSelectTopKArg),
    opts: QsaSelectTopKOptions,
) op_contract.Error!op_contract.Need(QsaSelectTopKArg, QsaSelectTopKDims) {
    const sf = facts.get(.scores) orelse return error.InvalidShape;
    const idf = facts.get(.ids) orelse return error.InvalidShape;
    if (opts.ratio == 0) return error.InvalidShape;
    const seq_len: u32 = switch (sf.ndim) {
        2 => try op_contract.checkedPosDimU32(sf.shape[0]),
        3 => blk: {
            if (try op_contract.checkedPosDimU32(sf.shape[0]) != 1) return error.InvalidShape;
            break :blk try op_contract.checkedPosDimU32(sf.shape[1]);
        },
        else => return error.InvalidShape,
    };
    const nb = try op_contract.checkedPosDimU32(sf.shape[sf.ndim - 1]);
    const id_rows: u32 = switch (idf.ndim) {
        2 => try op_contract.checkedPosDimU32(idf.shape[0]),
        3 => blk: {
            if (try op_contract.checkedPosDimU32(idf.shape[0]) != 1) return error.InvalidShape;
            break :blk try op_contract.checkedPosDimU32(idf.shape[1]);
        },
        else => return error.InvalidShape,
    };
    if (id_rows != seq_len) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(idf.shape[idf.ndim - 1]) != QSA_SELECT_K) return error.InvalidShape;
    return .{
        .dims = .{ .seq_len = seq_len, .nb = nb },
        .elems = .init(.{
            .scores = try op_contract.checkedMulU64(seq_len, nb),
            .ids = try op_contract.checkedMulU64(seq_len, QSA_SELECT_K),
        }),
    };
}

pub const QSA_SELECT_TOPK_CONTRACT: op_contract.OpContract(QsaSelectTopKArg, Route, QsaSelectTopKOptions, QsaSelectTopKDims) = .{
    .args = .init(.{
        .scores = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(2, 3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ids = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(2, 3), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_select_topk_metal_fn} }),
    .dims = qsaSelectTopKDims,
};

pub fn encodeQsaSelectTopK(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: QsaSelectTopKBuffers,
    opts: QsaSelectTopKOptions,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(QsaSelectTopKArg) = .init(.{
        .scores = bufs.scores.facts(),
        .ids = bufs.ids.facts(),
    });
    const v = try op_contract.validate(&QSA_SELECT_TOPK_CONTRACT, .metal, &facts, opts);
    const compiled = try compileAndValidatePipeline(dev, cache, .qsa_select_topk, false, .{
        .required_tg_threads = 16 * SIMD_WIDTH,
        .required_simdgroups = 16,
        .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_STD_BYTES,
    });
    const params_val: QsaSelectTopKParams = .{
        .seq_len = v.dims.seq_len,
        .nb = v.dims.nb,
        .q_offset = @bitCast(opts.q_offset),
        .ratio = opts.ratio,
    };
    const grid = [3]u32{ 1, v.dims.seq_len, 1 };
    const tg = [3]u32{ 16 * SIMD_WIDTH, 1, 1 };
    const root = graphs.graph_qsa_select_topk.single;
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, compiled.pso);
    try enc.setTensorReadOnly(bufs.scores, comptime bufSlot(root, "scores"));
    try enc.setTensor(bufs.ids, comptime bufSlot(root, "ids"));
    try enc.setValue(QsaSelectTopKParams, &params_val, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .graph_id = .qsa_select_topk, .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

// ── 3. QSA Gathered Sparse SDPA Prefill BF16 ─────────────────────────────────

pub const QsaGatherPrefillOptions = struct {
    blk_size: u32,
    q_offset: u32,
    local_tail: bool,
    scale: f32,
};

pub const QsaGatherPrefillBuffers = struct {
    q: qs.Tensor,
    k: qs.Tensor,
    v: qs.Tensor,
    blk_ids: qs.Tensor,
    out: qs.Tensor,
};

pub const QsaGatherPrefillArg = enum(u8) {
    q = 0,
    k = 1,
    v = 2,
    blk_ids = 3,
    out = 4,
};

pub const QsaGatherPrefillDims = struct {
    hq: u32,
    hkv: u32,
    s_len: u32,
    kv_len: u32,
    d_head: u32,
    ktop: u32,
    k_s1: u32,
    k_s2: u32,
    v_s1: u32,
    v_s2: u32,
};

fn qsaGatherPrefillDims(
    facts: *const op_contract.Facts(QsaGatherPrefillArg),
    opts: QsaGatherPrefillOptions,
) op_contract.Error!op_contract.Need(QsaGatherPrefillArg, QsaGatherPrefillDims) {
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const kf = facts.get(.k) orelse return error.InvalidShape;
    const vf = facts.get(.v) orelse return error.InvalidShape;
    const bf = facts.get(.blk_ids) orelse return error.InvalidShape;
    const outf = facts.get(.out) orelse return error.InvalidShape;
    if (opts.blk_size == 0) return error.InvalidShape;

    const qd = try parse3Or4HeadTensor(qf);
    const kd = try parse3Or4HeadTensor(kf);
    const vd = try parse3Or4HeadTensor(vf);
    const od = try parse3Or4HeadTensor(outf);
    if (qd.d == 0 or (qd.d % 32) != 0 or qd.d > QSA_MAX_HEAD_DIM) return error.InvalidShape;
    if (kd.d != qd.d or vd.d != qd.d or vd.heads != kd.heads or vd.len != kd.len) return error.InvalidShape;
    if ((qd.heads % kd.heads) != 0) return error.InvalidShape;
    if (od.heads != qd.heads or od.len != qd.len or od.d != qd.d) return error.InvalidShape;
    if (bf.ndim != 2 or try op_contract.checkedPosDimU32(bf.shape[0]) != qd.len) return error.InvalidShape;
    const ktop = try op_contract.checkedPosDimU32(bf.shape[1]);

    const ks_st = try headTensorStrides(kf);
    const vs_st = try headTensorStrides(vf);

    const q_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(qd.heads, qd.len), qd.d);
    const kv_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(kd.heads, kd.len), kd.d);

    return .{
        .dims = .{
            .hq = qd.heads,
            .hkv = kd.heads,
            .s_len = qd.len,
            .kv_len = kd.len,
            .d_head = qd.d,
            .ktop = ktop,
            .k_s1 = ks_st[0],
            .k_s2 = ks_st[1],
            .v_s1 = vs_st[0],
            .v_s2 = vs_st[1],
        },
        .elems = .init(.{
            .q = q_elems,
            .k = kv_elems,
            .v = kv_elems,
            .blk_ids = try op_contract.checkedMulU64(qd.len, ktop),
            .out = q_elems,
        }),
    };
}

pub const QSA_GATHER_PREFILL_CONTRACT: op_contract.OpContract(QsaGatherPrefillArg, Route, QsaGatherPrefillOptions, QsaGatherPrefillDims) = .{
    .args = .init(.{
        .q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(3, 4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .k = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(3, 4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = @intFromEnum(QsaGatherPrefillArg.q), .layout = .init(.{ .metal = .inner_unit }), .extent = .exact, .in_place_with = null },
        .v = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(3, 4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = @intFromEnum(QsaGatherPrefillArg.q), .layout = .init(.{ .metal = .inner_unit }), .extent = .exact, .in_place_with = null },
        .blk_ids = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(3, 4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = @intFromEnum(QsaGatherPrefillArg.q), .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_gather_prefill_bf16_metal_fn} }),
    .dims = qsaGatherPrefillDims,
};

pub fn encodeQsaGatherPrefill(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: QsaGatherPrefillBuffers,
    opts: QsaGatherPrefillOptions,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(QsaGatherPrefillArg) = .init(.{
        .q = bufs.q.facts(),
        .k = bufs.k.facts(),
        .v = bufs.v.facts(),
        .blk_ids = bufs.blk_ids.facts(),
        .out = bufs.out.facts(),
    });
    const v = try op_contract.validate(&QSA_GATHER_PREFILL_CONTRACT, .metal, &facts, opts);
    const compiled = try compileAndValidatePipeline(dev, cache, .qsa_gather_prefill_bf16, false, .{
        .required_tg_threads = SIMD_WIDTH,
        .required_simdgroups = 1,
        .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_STD_BYTES,
    });
    const params_val: QsaGatherPrefillParams = .{
        .hq = v.dims.hq,
        .hkv = v.dims.hkv,
        .s_len = v.dims.s_len,
        .kv_len = v.dims.kv_len,
        .d_head = v.dims.d_head,
        .ktop = v.dims.ktop,
        .blk_size = opts.blk_size,
        .q_offset = opts.q_offset,
        .local_tail = if (opts.local_tail) 1 else 0,
        .scale = opts.scale,
        .k_s1 = v.dims.k_s1,
        .k_s2 = v.dims.k_s2,
        .v_s1 = v.dims.v_s1,
        .v_s2 = v.dims.v_s2,
    };
    const grid = [3]u32{ v.dims.s_len, v.dims.hq, 1 };
    const tg = [3]u32{ SIMD_WIDTH, 1, 1 };
    const root = graphs.graph_qsa_gather_prefill_bf16.single;
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, compiled.pso);
    try enc.setTensorReadOnly(bufs.q, comptime bufSlot(root, "q"));
    try enc.setTensorReadOnly(bufs.k, comptime bufSlot(root, "k"));
    try enc.setTensorReadOnly(bufs.v, comptime bufSlot(root, "v"));
    try enc.setTensorReadOnly(bufs.blk_ids, comptime bufSlot(root, "blk_ids"));
    try enc.setTensor(bufs.out, comptime bufSlot(root, "out"));
    try enc.setValue(QsaGatherPrefillParams, &params_val, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .graph_id = .qsa_gather_prefill_bf16, .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

// ── 4. Served QSA Decode Partials (`QsaDecodePartsCore`, GQA=8, CH=32, TG=256) ─

pub const QsaGatherDecodePartialOptions = struct {
    ratio: u32,
    k_len: u32,
    n_splits: u32,
    scale: f32,
};

pub const QsaGatherDecodePartialBuffers = struct {
    q: qs.Tensor,
    k: qs.Tensor,
    v: qs.Tensor,
    blocks: qs.Tensor,
    pacc: qs.Tensor,
    pml: qs.Tensor,
};

pub const QsaGatherDecodePartialArg = enum(u8) {
    q = 0,
    k = 1,
    v = 2,
    blocks = 3,
    pacc = 4,
    pml = 5,
};

pub const QsaDecodePartialDims = struct {
    hq: u32,
    hkv: u32,
    kb: u32,
    q_s1: u32,
    q_s3: u32,
    k_s1: u32,
    k_s2: u32,
    k_s3: u32,
    v_s1: u32,
    v_s2: u32,
    v_s3: u32,
    bl_s2: u32,
};

fn qsaGatherDecodePartialDims(
    facts: *const op_contract.Facts(QsaGatherDecodePartialArg),
    opts: QsaGatherDecodePartialOptions,
) op_contract.Error!op_contract.Need(QsaGatherDecodePartialArg, QsaDecodePartialDims) {
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const kf = facts.get(.k) orelse return error.InvalidShape;
    const vf = facts.get(.v) orelse return error.InvalidShape;
    const bf = facts.get(.blocks) orelse return error.InvalidShape;
    if (opts.n_splits == 0 or opts.ratio == 0 or opts.k_len == 0) return error.InvalidShape;

    const qd = try parse3Or4HeadTensor(qf);
    const kd = try parse3Or4HeadTensor(kf);
    const vd = try parse3Or4HeadTensor(vf);
    if (qd.len != 1 or qd.d != QSA_MAX_HEAD_DIM or kd.d != QSA_MAX_HEAD_DIM or vd.d != QSA_MAX_HEAD_DIM) return error.InvalidShape;
    if (vd.heads != kd.heads or qd.heads != kd.heads * QSA_GQA_SERVED) return error.InvalidShape;
    if (kd.len < opts.k_len or vd.len < opts.k_len) return error.InvalidShape;

    const kb: u32 = switch (bf.ndim) {
        1 => try op_contract.checkedPosDimU32(bf.shape[0]),
        2 => blk: {
            if (try op_contract.checkedPosDimU32(bf.shape[0]) != 1) return error.InvalidShape;
            break :blk try op_contract.checkedPosDimU32(bf.shape[1]);
        },
        3 => blk: {
            if (try op_contract.checkedPosDimU32(bf.shape[0]) != 1 or try op_contract.checkedPosDimU32(bf.shape[1]) != 1) return error.InvalidShape;
            break :blk try op_contract.checkedPosDimU32(bf.shape[2]);
        },
        else => return error.InvalidShape,
    };

    const qs_st = try headTensorStrides(qf);
    const ks_st = try headTensorStrides(kf);
    const vs_st = try headTensorStrides(vf);
    const bl_s2 = try checkedStrideU32(bf.strides[bf.ndim - 1]);

    const q_elems = try op_contract.checkedMulU64(qd.heads, QSA_MAX_HEAD_DIM);
    const k_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(kd.heads, kd.len), QSA_MAX_HEAD_DIM);
    const v_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(vd.heads, vd.len), QSA_MAX_HEAD_DIM);
    const prows = try op_contract.checkedMulU64(qd.heads, opts.n_splits);

    return .{
        .dims = .{
            .hq = qd.heads,
            .hkv = kd.heads,
            .kb = kb,
            .q_s1 = qs_st[0],
            .q_s3 = qs_st[2],
            .k_s1 = ks_st[0],
            .k_s2 = ks_st[1],
            .k_s3 = ks_st[2],
            .v_s1 = vs_st[0],
            .v_s2 = vs_st[1],
            .v_s3 = vs_st[2],
            .bl_s2 = bl_s2,
        },
        .elems = .init(.{
            .q = q_elems,
            .k = k_elems,
            .v = v_elems,
            .blocks = kb,
            .pacc = try op_contract.checkedMulU64(prows, QSA_MAX_HEAD_DIM),
            .pml = try op_contract.checkedMulU64(prows, 2),
        }),
    };
}

pub const QSA_GATHER_DECODE_PARTIAL_CONTRACT: op_contract.OpContract(
    QsaGatherDecodePartialArg,
    Route,
    QsaGatherDecodePartialOptions,
    QsaDecodePartialDims,
) = .{
    .args = .init(.{
        .q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(3, 4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .inner_unit }), .extent = .exact, .in_place_with = null },
        .k = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(3, 4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = @intFromEnum(QsaGatherDecodePartialArg.q), .layout = .init(.{ .metal = .inner_unit }), .extent = .exact, .in_place_with = null },
        .v = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(3, 4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = @intFromEnum(QsaGatherDecodePartialArg.q), .layout = .init(.{ .metal = .inner_unit }), .extent = .exact, .in_place_with = null },
        .blocks = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 3), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .inner_unit }), .extent = .exact, .in_place_with = null },
        .pacc = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(1, 4), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .pml = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(1, 4), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_gather_decode_partial_bf16_metal_fn} }),
    .dims = qsaGatherDecodePartialDims,
};

pub fn encodeQsaGatherDecodePartial(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: QsaGatherDecodePartialBuffers,
    opts: QsaGatherDecodePartialOptions,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(QsaGatherDecodePartialArg) = .init(.{
        .q = bufs.q.facts(),
        .k = bufs.k.facts(),
        .v = bufs.v.facts(),
        .blocks = bufs.blocks.facts(),
        .pacc = bufs.pacc.facts(),
        .pml = bufs.pml.facts(),
    });
    const v = try op_contract.validate(&QSA_GATHER_DECODE_PARTIAL_CONTRACT, .metal, &facts, opts);
    const compiled = try compileAndValidatePipeline(dev, cache, .qsa_gather_decode_partial_bf16, false, .{
        .required_tg_threads = 8 * SIMD_WIDTH,
        .required_simdgroups = 8,
        .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_STD_BYTES,
    });
    const params_val: QsaGatherDecodePartialParams = .{
        .ratio = opts.ratio,
        .k_len = opts.k_len,
        .kb = v.dims.kb,
        .scale = opts.scale,
        .ns = opts.n_splits,
        .q_s1 = v.dims.q_s1,
        .q_s3 = v.dims.q_s3,
        .k_s1 = v.dims.k_s1,
        .k_s2 = v.dims.k_s2,
        .k_s3 = v.dims.k_s3,
        .v_s1 = v.dims.v_s1,
        .v_s2 = v.dims.v_s2,
        .v_s3 = v.dims.v_s3,
        .bl_s2 = v.dims.bl_s2,
    };
    const grid = [3]u32{ opts.n_splits, v.dims.hkv, 1 };
    const tg = [3]u32{ 8 * SIMD_WIDTH, 1, 1 };
    const root = graphs.graph_qsa_gather_decode_partial_bf16.single;
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, compiled.pso);
    try enc.setTensorReadOnly(bufs.q, comptime bufSlot(root, "q"));
    try enc.setTensorReadOnly(bufs.k, comptime bufSlot(root, "k"));
    try enc.setTensorReadOnly(bufs.v, comptime bufSlot(root, "v"));
    try enc.setTensorReadOnly(bufs.blocks, comptime bufSlot(root, "blocks"));
    try enc.setTensor(bufs.pacc, comptime bufSlot(root, "pacc"));
    try enc.setTensor(bufs.pml, comptime bufSlot(root, "pml"));
    try enc.setValue(QsaGatherDecodePartialParams, &params_val, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .graph_id = .qsa_gather_decode_partial_bf16, .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

// ── 5. Served QSA Decode Merge (`QsaDecodeMergeCore`, NS=65, TG=256) ─────────

pub const QsaGatherDecodeMergeBuffers = struct {
    pacc: qs.Tensor,
    pml: qs.Tensor,
    out: qs.Tensor,
};

pub const QsaGatherDecodeMergeArg = enum(u8) {
    pacc = 0,
    pml = 1,
    out = 2,
};

pub const QsaGatherDecodeMergeDims = struct {
    hq: u32,
};

fn qsaGatherDecodeMergeDims(
    facts: *const op_contract.Facts(QsaGatherDecodeMergeArg),
    _: void,
) op_contract.Error!op_contract.Need(QsaGatherDecodeMergeArg, QsaGatherDecodeMergeDims) {
    const outf = facts.get(.out) orelse return error.InvalidShape;
    const od = try parse3Or4HeadTensor(outf);
    if (od.len != 1 or od.d != QSA_MAX_HEAD_DIM) return error.InvalidShape;
    const prows = try op_contract.checkedMulU64(od.heads, QSA_DECODE_MERGE_NS);
    return .{
        .dims = .{ .hq = od.heads },
        .elems = .init(.{
            .pacc = try op_contract.checkedMulU64(prows, QSA_MAX_HEAD_DIM),
            .pml = try op_contract.checkedMulU64(prows, 2),
            .out = try op_contract.checkedMulU64(od.heads, QSA_MAX_HEAD_DIM),
        }),
    };
}

pub const QSA_GATHER_DECODE_MERGE_CONTRACT: op_contract.OpContract(
    QsaGatherDecodeMergeArg,
    Route,
    void,
    QsaGatherDecodeMergeDims,
) = .{
    .args = .init(.{
        .pacc = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 4), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .pml = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 4), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(3, 4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_gather_decode_merge_bf16_metal_fn} }),
    .dims = qsaGatherDecodeMergeDims,
};

pub fn encodeQsaGatherDecodeMerge(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: QsaGatherDecodeMergeBuffers,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(QsaGatherDecodeMergeArg) = .init(.{
        .pacc = bufs.pacc.facts(),
        .pml = bufs.pml.facts(),
        .out = bufs.out.facts(),
    });
    const v = try op_contract.validate(&QSA_GATHER_DECODE_MERGE_CONTRACT, .metal, &facts, {});
    const compiled = try compileAndValidatePipeline(dev, cache, .qsa_gather_decode_merge_bf16, false, .{
        .required_tg_threads = 8 * SIMD_WIDTH,
        .required_simdgroups = 8,
        .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_STD_BYTES,
    });
    const grid = [3]u32{ v.dims.hq, 1, 1 };
    const tg = [3]u32{ 8 * SIMD_WIDTH, 1, 1 };
    const root = graphs.graph_qsa_gather_decode_merge_bf16.single;
    comptime {
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        if (abi.hasParamsBinding()) @compileError("qsa_gather_decode_merge_bf16 must elide params binding");
    }
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, compiled.pso);
    try enc.setTensorReadOnly(bufs.pacc, comptime bufSlot(root, "pacc"));
    try enc.setTensorReadOnly(bufs.pml, comptime bufSlot(root, "pml"));
    try enc.setTensor(bufs.out, comptime bufSlot(root, "out"));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .graph_id = .qsa_gather_decode_merge_bf16, .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

// ── 6. Served QSA Solo Multi-Q Tree Decode (`QsaTreeDecSoloMultiQCore`, NS=40, GQA=8, W=4) ─

pub const QsaTreeDecodeBatchOptions = struct {
    hkv: u32,
    m_chunk: u32,
};

pub const QsaTreeDecodeBatchBuffers = struct {
    qb: qs.Tensor,
    nkb: qs.Tensor,
    nvb: qs.Tensor,
    blkb: qs.Tensor,
    ancb: qs.Tensor,
    metab: qs.Tensor,
    hk0: qs.Tensor,
    hv0: qs.Tensor,
    pacc: qs.Tensor,
    pml: qs.Tensor,
};

pub const QsaTreeDecodeBatchArg = enum(u8) {
    qb = 0,
    nkb = 1,
    nvb = 2,
    blkb = 3,
    ancb = 4,
    metab = 5,
    hk0 = 6,
    hv0 = 7,
    pacc = 8,
    pml = 9,
};

pub const QsaTreeDecodeBatchDims = struct {
    hkv: u32,
    graph_id: GraphId,
    params: QsaTreeDecodeBatchParams,
};

fn treeDecodeGraphForWidth(m_chunk: u32) op_contract.Error!GraphId {
    return switch (m_chunk) {
        1, 2 => .qsa_tree_decode_batch_bf16_w2,
        3 => .qsa_tree_decode_batch_bf16_w3,
        4 => .qsa_tree_decode_batch_bf16,
        5 => .qsa_tree_decode_batch_bf16_w5,
        6 => .qsa_tree_decode_batch_bf16_w6,
        7 => .qsa_tree_decode_batch_bf16_w7,
        8 => .qsa_tree_decode_batch_bf16_w8,
        else => error.InvalidShape,
    };
}

fn qsaTreeDecodeBatchDims(
    facts: *const op_contract.Facts(QsaTreeDecodeBatchArg),
    opts: QsaTreeDecodeBatchOptions,
) op_contract.Error!op_contract.Need(QsaTreeDecodeBatchArg, QsaTreeDecodeBatchDims) {
    if (opts.hkv == 0 or opts.m_chunk == 0 or opts.m_chunk > QSA_TREE_DECODE_MAX_W) return error.InvalidShape;
    const graph_id = try treeDecodeGraphForWidth(opts.m_chunk);
    const qf = facts.get(.qb) orelse return error.InvalidShape;
    const nkf = facts.get(.nkb) orelse return error.InvalidShape;
    const nvf = facts.get(.nvb) orelse return error.InvalidShape;
    const hkf = facts.get(.hk0) orelse return error.InvalidShape;
    const hvf = facts.get(.hv0) orelse return error.InvalidShape;
    const metaf = facts.get(.metab) orelse return error.InvalidShape;
    if (metaf.ndim != 1 or try op_contract.checkedPosDimU32(metaf.shape[0]) < 20) return error.InvalidShape;

    const qs_st = try headTensorStrides(qf);
    const nks_st = try headTensorStrides(nkf);
    const nvs_st = try headTensorStrides(nvf);
    const hks_st = try headTensorStrides(hkf);
    const hvs_st = try headTensorStrides(hvf);

    const hq: u64 = @as(u64, opts.hkv) * QSA_GQA_SERVED;
    const prows = try op_contract.checkedMulU64(try op_contract.checkedMulU64(hq, opts.m_chunk), QSA_TREE_DECODE_NS);

    return .{
        .dims = .{
            .hkv = opts.hkv,
            .graph_id = graph_id,
            .params = .{
                .q_st1 = qs_st[0],
                .q_st2 = qs_st[1],
                .q_st3 = qs_st[2],
                .nk_st1 = nks_st[0],
                .nk_st2 = nks_st[1],
                .nk_st3 = nks_st[2],
                .nv_st1 = nvs_st[0],
                .nv_st2 = nvs_st[1],
                .nv_st3 = nvs_st[2],
                .hk_st1 = hks_st[0],
                .hk_st2 = hks_st[1],
                .hk_st3 = hks_st[2],
                .hv_st1 = hvs_st[0],
                .hv_st2 = hvs_st[1],
                .hv_st3 = hvs_st[2],
            },
        },
        .elems = .init(.{
            .qb = 1,
            .nkb = 1,
            .nvb = 1,
            .blkb = 1,
            .ancb = 1,
            .metab = 20,
            .hk0 = 1,
            .hv0 = 1,
            .pacc = try op_contract.checkedMulU64(prows, QSA_MAX_HEAD_DIM),
            .pml = try op_contract.checkedMulU64(prows, 2),
        }),
    };
}

const TREE_RO_BF16: op_contract.ArgContract(Route) = .{
    .role = .buffer_ro,
    .required = true,
    .rank = op_contract.Rank.range(3, 4),
    .dtypes = op_contract.DTypeSet.only(.bfloat16),
    .dtype_as = null,
    .layout = .init(.{ .metal = .inner_unit }),
    .extent = .at_least,
    .in_place_with = null,
};

pub const QSA_TREE_DECODE_BATCH_CONTRACT: op_contract.OpContract(
    QsaTreeDecodeBatchArg,
    Route,
    QsaTreeDecodeBatchOptions,
    QsaTreeDecodeBatchDims,
) = .{
    .args = .init(.{
        .qb = TREE_RO_BF16,
        .nkb = TREE_RO_BF16,
        .nvb = TREE_RO_BF16,
        .blkb = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 3), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .ancb = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .metab = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .hk0 = TREE_RO_BF16,
        .hv0 = TREE_RO_BF16,
        .pacc = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(1, 4), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .pml = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(1, 4), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        fusion_gen.qsa_tree_decode_batch_bf16_w2_metal_fn,
        fusion_gen.qsa_tree_decode_batch_bf16_w3_metal_fn,
        fusion_gen.qsa_tree_decode_batch_bf16_metal_fn,
        fusion_gen.qsa_tree_decode_batch_bf16_w5_metal_fn,
        fusion_gen.qsa_tree_decode_batch_bf16_w6_metal_fn,
        fusion_gen.qsa_tree_decode_batch_bf16_w7_metal_fn,
        fusion_gen.qsa_tree_decode_batch_bf16_w8_metal_fn,
    } }),
    .dims = qsaTreeDecodeBatchDims,
};

pub fn encodeQsaTreeDecodeBatch(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: QsaTreeDecodeBatchBuffers,
    opts: QsaTreeDecodeBatchOptions,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(QsaTreeDecodeBatchArg) = .init(.{
        .qb = bufs.qb.facts(),
        .nkb = bufs.nkb.facts(),
        .nvb = bufs.nvb.facts(),
        .blkb = bufs.blkb.facts(),
        .ancb = bufs.ancb.facts(),
        .metab = bufs.metab.facts(),
        .hk0 = bufs.hk0.facts(),
        .hv0 = bufs.hv0.facts(),
        .pacc = bufs.pacc.facts(),
        .pml = bufs.pml.facts(),
    });
    const v = try op_contract.validate(&QSA_TREE_DECODE_BATCH_CONTRACT, .metal, &facts, opts);
    const compiled = try compileAndValidatePipeline(dev, cache, v.dims.graph_id, false, .{
        .required_tg_threads = 8 * SIMD_WIDTH,
        .required_simdgroups = 8,
        .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_TREE_BYTES,
    });
    const grid = [3]u32{ QSA_TREE_DECODE_NS, v.dims.hkv, 1 };
    const tg = [3]u32{ 8 * SIMD_WIDTH, 1, 1 };
    const root = graphs.graph_qsa_tree_decode_batch_bf16.single;
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, compiled.pso);
    try enc.setTensorReadOnly(bufs.qb, comptime bufSlot(root, "qb"));
    try enc.setTensorReadOnly(bufs.nkb, comptime bufSlot(root, "nkb"));
    try enc.setTensorReadOnly(bufs.nvb, comptime bufSlot(root, "nvb"));
    try enc.setTensorReadOnly(bufs.blkb, comptime bufSlot(root, "blkb"));
    try enc.setTensorReadOnly(bufs.ancb, comptime bufSlot(root, "ancb"));
    try enc.setTensorReadOnly(bufs.metab, comptime bufSlot(root, "metab"));
    try enc.setTensorReadOnly(bufs.hk0, comptime bufSlot(root, "hk0"));
    try enc.setTensorReadOnly(bufs.hv0, comptime bufSlot(root, "hv0"));
    try enc.setTensor(bufs.pacc, comptime bufSlot(root, "pacc"));
    try enc.setTensor(bufs.pml, comptime bufSlot(root, "pml"));
    try enc.setValue(QsaTreeDecodeBatchParams, &v.dims.params, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .graph_id = v.dims.graph_id, .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

comptime {
    @setEvalBranchQuota(40_000);
    op_contract.assertValidDecl(&QSA_SCORE_BF16_CONTRACT);
    op_contract.assertValidDecl(&QSA_SELECT_TOPK_CONTRACT);
    op_contract.assertValidDecl(&QSA_GATHER_PREFILL_CONTRACT);
    op_contract.assertValidDecl(&QSA_GATHER_DECODE_PARTIAL_CONTRACT);
    op_contract.assertValidDecl(&QSA_GATHER_DECODE_MERGE_CONTRACT);
    op_contract.assertValidDecl(&QSA_TREE_DECODE_BATCH_CONTRACT);
}

test "attn bf16: occupancy gate and zero-default contracts" {
    try validatePsoOccupancy(
        .{ .max_total_threads_per_threadgroup = 1024, .thread_execution_width = 32, .static_tg_memory_bytes = 8192 },
        .{ .required_tg_threads = 256, .required_simdgroups = 8, .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_STD_BYTES },
    );
    try std.testing.expectError(
        error.ThreadgroupSramExceeded,
        validatePsoOccupancy(
            .{ .max_total_threads_per_threadgroup = 1024, .thread_execution_width = 32, .static_tg_memory_bytes = 20000 },
            .{ .required_tg_threads = 256, .required_simdgroups = 8, .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_STD_BYTES },
        ),
    );
    try std.testing.expectError(
        error.OccupancyFloorFailed,
        validatePsoOccupancy(
            .{ .max_total_threads_per_threadgroup = 64, .thread_execution_width = 32, .static_tg_memory_bytes = 0 },
            .{ .required_tg_threads = 256, .required_simdgroups = 8, .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_STD_BYTES },
        ),
    );
}
