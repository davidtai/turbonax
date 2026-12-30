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
pub const graphs = @import("bf16_qsa_graphs.zig");

const op_contract = qs.op_contract;

pub const QsaScoreParams = graphs.QsaScoreParams;
pub const QsaSelectTopKParams = graphs.QsaSelectTopKParams;
pub const QsaGatherPrefillParams = graphs.QsaGatherPrefillParams;
pub const QsaGatherDecodePartialParams = graphs.QsaGatherDecodePartialParams;

pub const SIMD_WIDTH: u32 = 32;
pub const MAX_STATIC_TG_SRAM_STD_BYTES: u32 = 16384;
pub const MAX_STATIC_TG_SRAM_TREE_BYTES: u32 = 32768;
pub const QSA_IDX_DIM: u32 = 128;
pub const QSA_MAX_HEAD_DIM: u32 = 256;
pub const QSA_SELECT_K: u32 = 512;
pub const QSA_DECODE_CH: u32 = 32;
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

pub fn staticSmemBytes(graph_id: GraphId) u32 {
    return switch (graph_id) {
        .qsa_score_bf16 => 0,
        .qsa_select_topk => 8352,
        .qsa_gather_prefill_bf16 => 0,
        .qsa_gather_decode_partial_bf16 => 0,
        .qsa_gather_decode_merge_bf16 => 272,
    };
}

pub fn psoMetrics(pso: qs.Pipeline, fallback_static_tg_bytes: u32) PsoMetrics {
    return .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = pso.staticThreadgroupMemoryLength() orelse fallback_static_tg_bytes,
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
    const metrics = psoMetrics(pso, staticSmemBytes(graph_id));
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

    const score_elems = try op_contract.checkedMulU64(s_len, nb);
    // `SparseBlockScoreCore` indexes `scores` via 32-bit `Coord.col_idx` (`(qs_u32)(s * nb + blk)`)
    // and computes causal positions in `uint`; fail closed before any 32-bit wraparound.
    if (score_elems > std.math.maxInt(u32)) return error.InvalidShape;
    if (opts.is_causal) {
        const max_q: u64 = @as(u64, opts.q_offset) + @as(u64, s_len - 1);
        const max_k: u64 = @as(u64, nb) * @as(u64, opts.blk_size);
        if (max_q > std.math.maxInt(u32) or max_k > std.math.maxInt(u32)) return error.InvalidShape;
    }

    return .{
        .dims = .{ .h_idx = h_idx, .s_len = s_len, .nb = nb },
        .elems = .init(.{
            .q_idx = try op_contract.checkedMulU64(try op_contract.checkedMulU64(h_idx, s_len), QSA_IDX_DIM),
            .k_pool = try op_contract.checkedMulU64(nb, QSA_IDX_DIM),
            .scores = score_elems,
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
    // `SparseDecodePartsCore` (`CH=32, RATIO_DIV_CH=1`) fills `nbp = CH / ratio` entries in `bp[]`
    // and indexes `bp[jj / ratio]` for `jj in 0..31`; non-divisors of 32 read unfilled slots.
    if ((QSA_DECODE_CH % opts.ratio) != 0) return error.InvalidShape;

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

    // Worst-case `L = nsel * ratio + (k_len % ratio)` with `nsel <= kb` must be covered by
    // `n_splits * CH` splits so no selected or tail KV positions are silently dropped.
    const max_sel_len = try op_contract.checkedMulU64(kb, opts.ratio);
    const max_l = try op_contract.checkedAddU64(max_sel_len, opts.k_len % opts.ratio);
    if (max_l > std.math.maxInt(i32)) return error.InvalidShape;
    const split_cap = try op_contract.checkedMulU64(opts.n_splits, QSA_DECODE_CH);
    if (split_cap < max_l) return error.InvalidShape;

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


comptime {
    @setEvalBranchQuota(20_000);
    op_contract.assertValidDecl(&QSA_SCORE_BF16_CONTRACT);
    op_contract.assertValidDecl(&QSA_SELECT_TOPK_CONTRACT);
    op_contract.assertValidDecl(&QSA_GATHER_PREFILL_CONTRACT);
    op_contract.assertValidDecl(&QSA_GATHER_DECODE_PARTIAL_CONTRACT);
    op_contract.assertValidDecl(&QSA_GATHER_DECODE_MERGE_CONTRACT);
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

    var dummy: u8 = 0;
    const occ: OccupancyContract = .{ .required_tg_threads = 256, .required_simdgroups = 8, .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_STD_BYTES };
    const pso_ok: qs.Pipeline = .{ .vt = undefined, .raw = @ptrCast(&dummy), .max_tg_threads = 1024, .simd_width = 32, .static_tg_memory_bytes = 8352, .math_mode = .mlx_safe };
    const m_ok = psoMetrics(pso_ok, 272);
    try std.testing.expectEqual(@as(u32, 8352), m_ok.static_tg_memory_bytes);
    try validatePsoOccupancy(m_ok, occ);

    const pso_over: qs.Pipeline = .{ .vt = undefined, .raw = @ptrCast(&dummy), .max_tg_threads = 1024, .simd_width = 32, .static_tg_memory_bytes = 16385, .math_mode = .mlx_safe };
    try std.testing.expectError(error.ThreadgroupSramExceeded, validatePsoOccupancy(psoMetrics(pso_over, 272), occ));

    const pso_plugin: qs.Pipeline = .{ .vt = undefined, .raw = @ptrCast(&dummy), .max_tg_threads = 1024, .simd_width = 32, .static_tg_memory_bytes = null, .math_mode = .mlx_safe };
    const m_plugin = psoMetrics(pso_plugin, 8352);
    try std.testing.expectEqual(@as(u32, 8352), m_plugin.static_tg_memory_bytes);
    try validatePsoOccupancy(m_plugin, occ);
    try std.testing.expectError(error.ThreadgroupSramExceeded, validatePsoOccupancy(psoMetrics(pso_plugin, 16385), occ));
}

test "attn bf16: qsa_gather_decode_partial_bf16 refuses non-divisor ratio and under-provisioned n_splits" {
    const prep = @import("prep.zig");
    const mkFacts = struct {
        fn build(k_len: usize, kb: usize, ns: usize) op_contract.Facts(QsaGatherDecodePartialArg) {
            return .init(.{
                .q = prep.makeFakeFacts(&.{ 1, 16, 1, QSA_MAX_HEAD_DIM }, .bfloat16, 1),
                .k = prep.makeFakeFacts(&.{ 1, 2, k_len, QSA_MAX_HEAD_DIM }, .bfloat16, 2),
                .v = prep.makeFakeFacts(&.{ 1, 2, k_len, QSA_MAX_HEAD_DIM }, .bfloat16, 3),
                .blocks = prep.makeFakeFacts(&.{ 1, 1, kb }, .int32, 4),
                .pacc = prep.makeFakeFacts(&.{ 16, ns, QSA_MAX_HEAD_DIM }, .float32, 5),
                .pml = prep.makeFakeFacts(&.{ 16, ns, 2 }, .float32, 6),
            });
        }
    }.build;

    // Exact boundary: k_len=2048, kb=512, ratio=4 -> max_l=2048 -> n_splits=64 passes, 63 fails.
    const f_2048_64 = mkFacts(2048, 512, 64);
    _ = try op_contract.validate(&QSA_GATHER_DECODE_PARTIAL_CONTRACT, .metal, &f_2048_64, .{ .ratio = 4, .k_len = 2048, .n_splits = 64, .scale = 0.0625 });
    const f_2048_63 = mkFacts(2048, 512, 63);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&QSA_GATHER_DECODE_PARTIAL_CONTRACT, .metal, &f_2048_63, .{ .ratio = 4, .k_len = 2048, .n_splits = 63, .scale = 0.0625 }));

    // Tail boundary: k_len=2049, kb=512, ratio=4 -> max_l=2049 -> n_splits=64 fails, 65 passes.
    const f_2049_64 = mkFacts(2049, 512, 64);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&QSA_GATHER_DECODE_PARTIAL_CONTRACT, .metal, &f_2049_64, .{ .ratio = 4, .k_len = 2049, .n_splits = 64, .scale = 0.0625 }));
    const f_2049_65 = mkFacts(2049, 512, 65);
    _ = try op_contract.validate(&QSA_GATHER_DECODE_PARTIAL_CONTRACT, .metal, &f_2049_65, .{ .ratio = 4, .k_len = 2049, .n_splits = 65, .scale = 0.0625 });

    // Valid divisors of 32 accepted; non-divisors refused.
    for ([_]u32{ 1, 2, 4, 8, 16, 32 }) |ok_ratio| {
        const f_ok = mkFacts(128, 4, 5);
        _ = try op_contract.validate(&QSA_GATHER_DECODE_PARTIAL_CONTRACT, .metal, &f_ok, .{ .ratio = ok_ratio, .k_len = 128, .n_splits = 5, .scale = 0.0625 });
    }
    for ([_]u32{ 3, 5, 6, 7, 12, 24, 64 }) |bad_ratio| {
        const f_bad = mkFacts(256, 4, 16);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&QSA_GATHER_DECODE_PARTIAL_CONTRACT, .metal, &f_bad, .{ .ratio = bad_ratio, .k_len = 256, .n_splits = 16, .scale = 0.0625 }));
    }
}

test "attn bf16: qsa_score_bf16 contract refuses 32-bit score-grid and causal overflow" {
    const prep = @import("prep.zig");

    // 1M tiled BF16 fallback (2048 x 262144 = 536,870,912 <= maxInt(u32)) accepted.
    const f_tiled_1m: op_contract.Facts(QsaScoreArg) = .init(.{
        .q_idx = prep.makeFakeFacts(&.{ 4, 2048, QSA_IDX_DIM }, .bfloat16, 1),
        .k_pool = prep.makeFakeFacts(&.{ 262_144, QSA_IDX_DIM }, .bfloat16, 2),
        .scores = prep.makeFakeFacts(&.{ 2048, 262_144 }, .float32, 3),
    });
    const v_ok = try op_contract.validate(&QSA_SCORE_BF16_CONTRACT, .metal, &f_tiled_1m, .{ .blk_size = 4, .q_offset = 1_046_528, .is_causal = true });
    try std.testing.expectEqual(@as(u32, 2048), v_ok.dims.s_len);
    try std.testing.expectEqual(@as(u32, 262_144), v_ok.dims.nb);

    // Exact u32 boundary: 16384 * 262143 <= maxInt(u32) accepted; 16384 * 262144 == 2^32 refused.
    const f_edge_ok: op_contract.Facts(QsaScoreArg) = .init(.{
        .q_idx = prep.makeFakeFacts(&.{ 4, 16_384, QSA_IDX_DIM }, .bfloat16, 1),
        .k_pool = prep.makeFakeFacts(&.{ 262_143, QSA_IDX_DIM }, .bfloat16, 2),
        .scores = prep.makeFakeFacts(&.{ 16_384, 262_143 }, .float32, 3),
    });
    _ = try op_contract.validate(&QSA_SCORE_BF16_CONTRACT, .metal, &f_edge_ok, .{ .blk_size = 4, .q_offset = 0, .is_causal = false });

    const f_edge_over: op_contract.Facts(QsaScoreArg) = .init(.{
        .q_idx = prep.makeFakeFacts(&.{ 4, 16_384, QSA_IDX_DIM }, .bfloat16, 1),
        .k_pool = prep.makeFakeFacts(&.{ 262_144, QSA_IDX_DIM }, .bfloat16, 2),
        .scores = prep.makeFakeFacts(&.{ 16_384, 262_144 }, .float32, 3),
    });
    try std.testing.expectError(error.ElementLimitExceeded, op_contract.validate(&QSA_SCORE_BF16_CONTRACT, .metal, &f_edge_over, .{ .blk_size = 4, .q_offset = 0, .is_causal = false }));

    // Untiled 1M (18432 x 262144 = 4.83e9 > maxInt(u32)) refused fail-closed.
    const f_untiled_1m: op_contract.Facts(QsaScoreArg) = .init(.{
        .q_idx = prep.makeFakeFacts(&.{ 4, 18_432, QSA_IDX_DIM }, .bfloat16, 1),
        .k_pool = prep.makeFakeFacts(&.{ 262_144, QSA_IDX_DIM }, .bfloat16, 2),
        .scores = prep.makeFakeFacts(&.{ 18_432, 262_144 }, .float32, 3),
    });
    try std.testing.expectError(error.ElementLimitExceeded, op_contract.validate(&QSA_SCORE_BF16_CONTRACT, .metal, &f_untiled_1m, .{ .blk_size = 4, .q_offset = 1_030_144, .is_causal = true }));

    // Causal u32 overflow refused fail-closed.
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&QSA_SCORE_BF16_CONTRACT, .metal, &f_tiled_1m, .{ .blk_size = 4, .q_offset = std.math.maxInt(u32), .is_causal = true }));
}
