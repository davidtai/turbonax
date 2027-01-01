// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for QSA decode/verify block scoring:
//!   - `L113`+: `tnx_qsa_score_decode`       (`QsaScoreDecodeCore`, `n_q=1..12`, base history blocks)
//!   - `L89`+:  `tnx_qsa_score_decode_extra` (`QsaScoreDecodeCore`, `n_q=1..12`, base + extra dynamic blocks)

const std = @import("std");
const qs = @import("quicksilver");
const op_contract = qs.op_contract;
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const prep = @import("prep.zig");

pub const IDX_HEADS: u32 = graphs.IDX_HEADS; // 4
pub const IDX_DIM: u32 = graphs.IDX_DIM; // 128
pub const MIN_N_Q: u32 = 1;
pub const MAX_N_Q: u32 = 12;
pub const MAX_NB_HIST: u32 = 262144;
pub const MIN_N_EXTRA: u32 = 1;
pub const MAX_N_EXTRA: u32 = 8;
pub const SUPPORTED_RATIO: u32 = graphs.RATIO_SERVED; // 4
pub const TG_THREADS: u32 = 256;

const DT_BF16 = op_contract.DTypeSet.only(.bfloat16);
const DT_F32 = op_contract.DTypeSet.only(.float32);
const DT_I32 = op_contract.DTypeSet.only(.int32);

fn roArg(comptime rank: op_contract.Rank, comptime dts: op_contract.DTypeSet) op_contract.ArgContract(prep.Route) {
    return .{
        .role = .buffer_ro,
        .required = true,
        .rank = rank,
        .dtypes = dts,
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    };
}

fn woArg(comptime rank: op_contract.Rank, comptime dts: op_contract.DTypeSet) op_contract.ArgContract(prep.Route) {
    return .{
        .role = .buffer_wo,
        .required = true,
        .rank = rank,
        .dtypes = dts,
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    };
}

fn extract2dOr3d(f: op_contract.ArgFacts) op_contract.Error!struct { d0: i32, d1: i32 } {
    if (f.ndim == 2) return .{ .d0 = f.shape[0], .d1 = f.shape[1] };
    if (f.ndim == 3 and f.shape[0] == 1) return .{ .d0 = f.shape[1], .d1 = f.shape[2] };
    return error.InvalidShape;
}

fn extract3dOr4d(f: op_contract.ArgFacts) op_contract.Error!struct { d0: i32, d1: i32, d2: i32 } {
    if (f.ndim == 3) return .{ .d0 = f.shape[0], .d1 = f.shape[1], .d2 = f.shape[2] };
    if (f.ndim == 4 and f.shape[0] == 1) return .{ .d0 = f.shape[1], .d1 = f.shape[2], .d2 = f.shape[3] };
    return error.InvalidShape;
}

fn flatElems(f: op_contract.ArgFacts) op_contract.Error!u64 {
    if (f.ndim == 0) return error.InvalidShape;
    var prod: u64 = 1;
    for (0..f.ndim) |i| {
        const d = try op_contract.checkedPosDimU32(f.shape[i]);
        prod = try op_contract.checkedMulU64(prod, d);
    }
    return prod;
}

// ============================================================================
// 1. `tnx_qsa_score_decode` (`L113`+)
// ============================================================================

pub const ScoreDecodeSpec = struct {
    /// `[1, 4, n_q, 128]` or `[4, n_q, 128]` bf16 indexer Q, 2B aligned (16B enables uint4 fast path).
    q: qs.Tensor,
    /// `[1, nb_hist, 128]` or `[nb_hist, 128]` bf16 pooled history keys, 2B aligned.
    pool: qs.Tensor,
    /// `[1, n_q, nb_hist]` or `[n_q, nb_hist]` f32 output scores, 4B aligned.
    out: qs.Tensor,
};

pub const ScoreDecodeArg = enum(u8) { q, pool, out };
pub const ScoreDecodeDims = struct { n_q: u32, nb_hist: u32 };

const ROOT_BASE = graphs.graph_qsa_score_decode_bf16.single;

fn validateScoreDecodeDims(
    facts: *const op_contract.Facts(ScoreDecodeArg),
    _: void,
) op_contract.Error!op_contract.Need(ScoreDecodeArg, ScoreDecodeDims) {
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const pf = facts.get(.pool) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;

    const qd = try extract3dOr4d(qf);
    if (try op_contract.checkedPosDimU32(qd.d0) != IDX_HEADS) return error.InvalidShape;
    const n_q = try op_contract.checkedPosDimU32(qd.d1);
    if (n_q < MIN_N_Q or n_q > MAX_N_Q) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(qd.d2) != IDX_DIM) return error.InvalidShape;

    const pd = try extract2dOr3d(pf);
    const nb_hist = try op_contract.checkedPosDimU32(pd.d0);
    if (nb_hist == 0 or nb_hist > MAX_NB_HIST) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(pd.d1) != IDX_DIM) return error.InvalidShape;

    const od = try extract2dOr3d(of);
    if (try op_contract.checkedPosDimU32(od.d0) != n_q or try op_contract.checkedPosDimU32(od.d1) != nb_hist) {
        return error.InvalidShape;
    }

    if (!op_contract.isByteOffsetAligned(qf, 2) or
        !op_contract.isByteOffsetAligned(pf, 2) or
        !op_contract.isByteOffsetAligned(of, 4))
    {
        return error.InvalidShape;
    }

    return .{
        .dims = .{ .n_q = n_q, .nb_hist = nb_hist },
        .elems = .init(.{
            .q = try op_contract.checkedMulU64(n_q, IDX_HEADS * IDX_DIM),
            .pool = try op_contract.checkedMulU64(nb_hist, IDX_DIM),
            .out = try op_contract.checkedMulU64(n_q, nb_hist),
        }),
    };
}

pub const SCORE_DECODE_CONTRACT: op_contract.OpContract(ScoreDecodeArg, prep.Route, void, ScoreDecodeDims) = .{
    .args = .init(.{
        .q = roArg(op_contract.Rank.range(3, 4), DT_BF16),
        .pool = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .out = woArg(op_contract.Rank.range(2, 3), DT_F32),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_score_decode_bf16_metal_fn} }),
    .dims = validateScoreDecodeDims,
};

pub const SCORE_DECODE_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.qsa_score_decode_bf16_metal_fn,
    .msl_source = fusion_gen.qsa_score_decode_bf16_metal_msl,
    .math_mode = fusion_gen.qsa_score_decode_bf16_metal_math_mode,
};

pub fn encodeScoreDecodeWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: ScoreDecodeSpec,
) prep.DispatchError!prep.DispatchResult {
    const facts: op_contract.Facts(ScoreDecodeArg) = .init(.{
        .q = spec.q.facts(),
        .pool = spec.pool.facts(),
        .out = spec.out.facts(),
    });
    const v = try op_contract.validate(&SCORE_DECODE_CONTRACT, .metal, &facts, {});
    if (pso.kernel_id != op_contract.kernelId(SCORE_DECODE_BUNDLE.fn_name_z)) return error.UnvalidatedDispatch;
    if (pso.simd_width != prep.SIMD_WIDTH or pso.max_tg_threads < TG_THREADS) return error.OccupancyFloorFailed;

    const p: graphs.ScoreDecodeParams = .{
        .n_q = v.dims.n_q,
        .nb_hist = v.dims.nb_hist,
    };
    const grid: [3]u32 = .{ prep.ceilDiv(v.dims.nb_hist, 16), 1, 1 };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.q, comptime prep.bufSlot(ROOT_BASE, "q"));
    try enc.setTensorReadOnly(spec.pool, comptime prep.bufSlot(ROOT_BASE, "pool"));
    try enc.setTensor(spec.out, comptime prep.bufSlot(ROOT_BASE, "out"));
    try enc.setValue(graphs.ScoreDecodeParams, &p, comptime prep.paramsSlot(ROOT_BASE));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = prep.graphNameFromBundle(SCORE_DECODE_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 0,
        },
    };
}

pub fn encodeScoreDecode(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: ScoreDecodeSpec,
) prep.DispatchError!prep.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, SCORE_DECODE_BUNDLE);
    return encodeScoreDecodeWithPso(enc, pso, spec);
}

// ============================================================================
// 2. `tnx_qsa_score_decode_extra` (`L89`+)
// ============================================================================

pub const ScoreDecodeExtraSpec = struct {
    /// `[1, 4, n_q, 128]` or `[4, n_q, 128]` bf16 indexer Q.
    q: qs.Tensor,
    /// `[1, nb_hist, 128]` or `[nb_hist, 128]` bf16 pooled history keys (`nb_hist >= 1`).
    pool: qs.Tensor,
    /// `[1, tail_rows, 128]` or `[tail_rows, 128]` bf16 history tail raw keys (`tail_rows >= max(1, n_htail)`).
    tail: qs.Tensor,
    /// `[1, kraw_rows, 128]` or `[kraw_rows, 128]` bf16 current verify raw keys (`kraw_rows >= 1`).
    kraw: qs.Tensor,
    /// `[128]` bf16 indexer K RMSNorm weight.
    knorm: qs.Tensor,
    /// The norm scale is `norm_add + knorm` in F32 (see `prep.PrepIdxQSpec.norm_add`).
    norm_add: f32 = 0.0,
    /// `[n_extra * n_q * ratio]` (1D/2D/3D) i32 gather indices into `[tail; kraw]`.
    gids: qs.Tensor,
    /// `[n_extra * n_q]` (1D/2D) i32 visibility flags (`0` => `-INF`).
    vflags: qs.Tensor,
    /// `[1, n_q, nb_hist + n_extra]` or `[n_q, nb_hist + n_extra]` f32 output scores.
    out: qs.Tensor,
    /// Number of complete history blocks in `pool` (`1..MAX_NB_HIST`).
    nb_hist: u32,
    /// Number of dynamic extra blocks (`1..MAX_N_EXTRA`).
    n_extra: u32,
    ratio: u32 = SUPPORTED_RATIO,
    n_htail: u32 = 0,
    rope_dims: u32 = 64,
    abs_blk0: i32 = 0,
    rope_theta: f32 = 1000000.0,
    eps: f32 = 1e-6,
};

pub const ScoreDecodeExtraArg = enum(u8) { q, pool, tail, kraw, knorm, gids, vflags, out };

pub const ScoreDecodeExtraConfig = struct {
    nb_hist: u32,
    n_extra: u32,
    ratio: u32 = SUPPORTED_RATIO,
    n_htail: u32 = 0,
    rope_dims: u32 = 64,
    abs_blk0: i32 = 0,
    rope_theta: f32 = 1000000.0,
    eps: f32 = 1e-6,
    norm_add: f32 = 0.0,
};

pub const ScoreDecodeExtraDims = struct {
    n_q: u32,
    nb_hist: u32,
    n_extra: u32,
    ratio: u32,
    n_htail: u32,
    rope_dims: u32,
    abs_blk0: i32,
    rope_theta_bits: u32,
    eps_bits: u32,
};

const ROOT_EXTRA = graphs.graph_qsa_score_decode_extra_bf16.single;

fn validateScoreDecodeExtraDims(
    facts: *const op_contract.Facts(ScoreDecodeExtraArg),
    cfg: ScoreDecodeExtraConfig,
) op_contract.Error!op_contract.Need(ScoreDecodeExtraArg, ScoreDecodeExtraDims) {
    if (!prep.normAddOk(cfg.norm_add)) return error.InvalidShape;
    if (cfg.nb_hist < 1 or cfg.nb_hist > MAX_NB_HIST) return error.InvalidShape;
    if (cfg.n_extra < MIN_N_EXTRA or cfg.n_extra > MAX_N_EXTRA) return error.InvalidShape;
    if (cfg.ratio != SUPPORTED_RATIO) return error.InvalidShape;
    if (cfg.n_htail >= cfg.ratio) return error.InvalidShape;
    if (cfg.rope_dims != 0 and cfg.rope_dims != 64) return error.InvalidShape;
    if (cfg.abs_blk0 < 0) return error.InvalidShape;
    if (!std.math.isFinite(cfg.rope_theta) or cfg.rope_theta <= 0.0) return error.InvalidShape;
    if (!std.math.isFinite(cfg.eps) or cfg.eps < 0.0) return error.InvalidShape;

    const qf = facts.get(.q) orelse return error.InvalidShape;
    const pf = facts.get(.pool) orelse return error.InvalidShape;
    const tf = facts.get(.tail) orelse return error.InvalidShape;
    const krf = facts.get(.kraw) orelse return error.InvalidShape;
    const knf = facts.get(.knorm) orelse return error.InvalidShape;
    const gf = facts.get(.gids) orelse return error.InvalidShape;
    const vf = facts.get(.vflags) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;

    const qd = try extract3dOr4d(qf);
    if (try op_contract.checkedPosDimU32(qd.d0) != IDX_HEADS) return error.InvalidShape;
    const n_q = try op_contract.checkedPosDimU32(qd.d1);
    if (n_q < MIN_N_Q or n_q > MAX_N_Q) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(qd.d2) != IDX_DIM) return error.InvalidShape;

    const pd = try extract2dOr3d(pf);
    const pool_rows = try op_contract.checkedPosDimU32(pd.d0);
    if (pool_rows < cfg.nb_hist or try op_contract.checkedPosDimU32(pd.d1) != IDX_DIM) {
        return error.InvalidShape;
    }

    const td = try extract2dOr3d(tf);
    const tail_rows = try op_contract.checkedPosDimU32(td.d0);
    if (tail_rows < @max(@as(u32, 1), cfg.n_htail) or try op_contract.checkedPosDimU32(td.d1) != IDX_DIM) {
        return error.InvalidShape;
    }

    const krd = try extract2dOr3d(krf);
    const kraw_rows = try op_contract.checkedPosDimU32(krd.d0);
    if (kraw_rows == 0 or try op_contract.checkedPosDimU32(krd.d1) != IDX_DIM) return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(knf.shape[0]) != IDX_DIM) return error.InvalidShape;

    const need_vflags = try op_contract.checkedMulU64(cfg.n_extra, n_q);
    const need_gids = try op_contract.checkedMulU64(need_vflags, cfg.ratio);
    if (try flatElems(vf) != need_vflags) return error.InvalidShape;
    if (try flatElems(gf) != need_gids) return error.InvalidShape;

    const nb_tot = std.math.add(u32, cfg.nb_hist, cfg.n_extra) catch return error.InvalidShape;
    const od = try extract2dOr3d(of);
    if (try op_contract.checkedPosDimU32(od.d0) != n_q or try op_contract.checkedPosDimU32(od.d1) != nb_tot) {
        return error.InvalidShape;
    }

    if (!op_contract.isByteOffsetAligned(qf, 2) or
        !op_contract.isByteOffsetAligned(pf, 2) or
        !op_contract.isByteOffsetAligned(tf, 2) or
        !op_contract.isByteOffsetAligned(krf, 2) or
        !op_contract.isByteOffsetAligned(knf, 2) or
        !op_contract.isByteOffsetAligned(gf, 4) or
        !op_contract.isByteOffsetAligned(vf, 4) or
        !op_contract.isByteOffsetAligned(of, 4))
    {
        return error.InvalidShape;
    }

    return .{
        .dims = .{
            .n_q = n_q,
            .nb_hist = cfg.nb_hist,
            .n_extra = cfg.n_extra,
            .ratio = cfg.ratio,
            .n_htail = cfg.n_htail,
            .rope_dims = cfg.rope_dims,
            .abs_blk0 = cfg.abs_blk0,
            .rope_theta_bits = @bitCast(cfg.rope_theta),
            .eps_bits = @bitCast(cfg.eps),
        },
        .elems = .init(.{
            .q = try op_contract.checkedMulU64(n_q, IDX_HEADS * IDX_DIM),
            .pool = try op_contract.checkedMulU64(pool_rows, IDX_DIM),
            .tail = try op_contract.checkedMulU64(tail_rows, IDX_DIM),
            .kraw = try op_contract.checkedMulU64(kraw_rows, IDX_DIM),
            .knorm = IDX_DIM,
            .gids = need_gids,
            .vflags = need_vflags,
            .out = try op_contract.checkedMulU64(n_q, nb_tot),
        }),
    };
}

pub const SCORE_DECODE_EXTRA_CONTRACT: op_contract.OpContract(ScoreDecodeExtraArg, prep.Route, ScoreDecodeExtraConfig, ScoreDecodeExtraDims) = .{
    .args = .init(.{
        .q = roArg(op_contract.Rank.range(3, 4), DT_BF16),
        .pool = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .tail = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .kraw = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .knorm = roArg(op_contract.Rank.exact(1), DT_BF16),
        .gids = roArg(op_contract.Rank.range(1, 3), DT_I32),
        .vflags = roArg(op_contract.Rank.range(1, 2), DT_I32),
        .out = woArg(op_contract.Rank.range(2, 3), DT_F32),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_score_decode_extra_bf16_metal_fn} }),
    .dims = validateScoreDecodeExtraDims,
};

pub const SCORE_DECODE_EXTRA_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.qsa_score_decode_extra_bf16_metal_fn,
    .msl_source = fusion_gen.qsa_score_decode_extra_bf16_metal_msl,
    .math_mode = fusion_gen.qsa_score_decode_extra_bf16_metal_math_mode,
};

pub fn encodeScoreDecodeExtraWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: ScoreDecodeExtraSpec,
) prep.DispatchError!prep.DispatchResult {
    const facts: op_contract.Facts(ScoreDecodeExtraArg) = .init(.{
        .q = spec.q.facts(),
        .pool = spec.pool.facts(),
        .tail = spec.tail.facts(),
        .kraw = spec.kraw.facts(),
        .knorm = spec.knorm.facts(),
        .gids = spec.gids.facts(),
        .vflags = spec.vflags.facts(),
        .out = spec.out.facts(),
    });
    const v = try op_contract.validate(&SCORE_DECODE_EXTRA_CONTRACT, .metal, &facts, .{
        .nb_hist = spec.nb_hist,
        .n_extra = spec.n_extra,
        .ratio = spec.ratio,
        .n_htail = spec.n_htail,
        .rope_dims = spec.rope_dims,
        .abs_blk0 = spec.abs_blk0,
        .rope_theta = spec.rope_theta,
        .eps = spec.eps,
        .norm_add = spec.norm_add,
    });
    if (pso.kernel_id != op_contract.kernelId(SCORE_DECODE_EXTRA_BUNDLE.fn_name_z)) return error.UnvalidatedDispatch;
    if (pso.simd_width != prep.SIMD_WIDTH or pso.max_tg_threads < TG_THREADS) return error.OccupancyFloorFailed;

    const p: graphs.ScoreDecodeExtraParams = .{
        .n_q = v.dims.n_q,
        .nb_hist = v.dims.nb_hist,
        .n_extra = v.dims.n_extra,
        .ratio = v.dims.ratio,
        .n_htail = v.dims.n_htail,
        .rope_dims = v.dims.rope_dims,
        .abs_blk0 = v.dims.abs_blk0,
        .rope_theta_bits = v.dims.rope_theta_bits,
        .eps_bits = v.dims.eps_bits,
        .norm_add = spec.norm_add,
    };
    const grid: [3]u32 = .{ prep.ceilDiv(v.dims.nb_hist, 16) + v.dims.n_extra, 1, 1 };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.q, comptime prep.bufSlot(ROOT_EXTRA, "q"));
    try enc.setTensorReadOnly(spec.pool, comptime prep.bufSlot(ROOT_EXTRA, "pool"));
    try enc.setTensorReadOnly(spec.tail, comptime prep.bufSlot(ROOT_EXTRA, "tail"));
    try enc.setTensorReadOnly(spec.kraw, comptime prep.bufSlot(ROOT_EXTRA, "kraw"));
    try enc.setTensorReadOnly(spec.knorm, comptime prep.bufSlot(ROOT_EXTRA, "knorm"));
    try enc.setTensorReadOnly(spec.gids, comptime prep.bufSlot(ROOT_EXTRA, "gids"));
    try enc.setTensorReadOnly(spec.vflags, comptime prep.bufSlot(ROOT_EXTRA, "vflags"));
    try enc.setTensor(spec.out, comptime prep.bufSlot(ROOT_EXTRA, "out"));
    try enc.setValue(graphs.ScoreDecodeExtraParams, &p, comptime prep.paramsSlot(ROOT_EXTRA));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = prep.graphNameFromBundle(SCORE_DECODE_EXTRA_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 0,
        },
    };
}

pub fn encodeScoreDecodeExtra(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: ScoreDecodeExtraSpec,
) prep.DispatchError!prep.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, SCORE_DECODE_EXTRA_BUNDLE);
    return encodeScoreDecodeExtraWithPso(enc, pso, spec);
}

test "qsa/verify_score_decode: base and extra domains, boundaries, and PSO guards" {
    for ([_]usize{ MIN_N_Q, 3, 8, MAX_N_Q }) |nq| {
        const ok_base: op_contract.Facts(ScoreDecodeArg) = .init(.{
            .q = prep.makeFakeFacts(&.{ 1, IDX_HEADS, nq, IDX_DIM }, .bfloat16, 1),
            .pool = prep.makeFakeFacts(&.{ 1, 64, IDX_DIM }, .bfloat16, 2),
            .out = prep.makeFakeFacts(&.{ 1, nq, 64 }, .float32, 3),
        });
        const vb = try op_contract.validate(&SCORE_DECODE_CONTRACT, .metal, &ok_base, {});
        try std.testing.expectEqual(@as(u32, @intCast(nq)), vb.dims.n_q);

        const ok_extra: op_contract.Facts(ScoreDecodeExtraArg) = .init(.{
            .q = prep.makeFakeFacts(&.{ 1, IDX_HEADS, nq, IDX_DIM }, .bfloat16, 1),
            .pool = prep.makeFakeFacts(&.{ 1, 64, IDX_DIM }, .bfloat16, 2),
            .tail = prep.makeFakeFacts(&.{ 1, 3, IDX_DIM }, .bfloat16, 3),
            .kraw = prep.makeFakeFacts(&.{ 1, nq, IDX_DIM }, .bfloat16, 4),
            .knorm = prep.makeFakeFacts(&.{IDX_DIM}, .bfloat16, 5),
            .gids = prep.makeFakeFacts(&.{ 2 * nq * SUPPORTED_RATIO }, .int32, 6),
            .vflags = prep.makeFakeFacts(&.{ 2 * nq }, .int32, 7),
            .out = prep.makeFakeFacts(&.{ 1, nq, 66 }, .float32, 8),
        });
        const ve = try op_contract.validate(&SCORE_DECODE_EXTRA_CONTRACT, .metal, &ok_extra, .{
            .nb_hist = 64,
            .n_extra = 2,
            .n_htail = 3,
        });
        try std.testing.expectEqual(@as(u32, @intCast(nq)), ve.dims.n_q);
    }

    // 1M-context boundary: 65,537 (past legacy 256K cap) and MAX_NB_HIST (262,144 blocks / 1,048,576 tokens) accepted;
    // MAX_NB_HIST + 1 refused fail-closed on both base and extra contracts.
    for ([_]usize{ 65_537, MAX_NB_HIST }) |nb_big| {
        const ok_big_base: op_contract.Facts(ScoreDecodeArg) = .init(.{
            .q = prep.makeFakeFacts(&.{ 1, IDX_HEADS, 4, IDX_DIM }, .bfloat16, 1),
            .pool = prep.makeFakeFacts(&.{ 1, nb_big, IDX_DIM }, .bfloat16, 2),
            .out = prep.makeFakeFacts(&.{ 1, 4, nb_big }, .float32, 3),
        });
        const vbb = try op_contract.validate(&SCORE_DECODE_CONTRACT, .metal, &ok_big_base, {});
        try std.testing.expectEqual(@as(u32, @intCast(nb_big)), vbb.dims.nb_hist);

        const ok_big_extra: op_contract.Facts(ScoreDecodeExtraArg) = .init(.{
            .q = prep.makeFakeFacts(&.{ 1, IDX_HEADS, 4, IDX_DIM }, .bfloat16, 1),
            .pool = prep.makeFakeFacts(&.{ 1, nb_big, IDX_DIM }, .bfloat16, 2),
            .tail = prep.makeFakeFacts(&.{ 1, 3, IDX_DIM }, .bfloat16, 3),
            .kraw = prep.makeFakeFacts(&.{ 1, 4, IDX_DIM }, .bfloat16, 4),
            .knorm = prep.makeFakeFacts(&.{IDX_DIM}, .bfloat16, 5),
            .gids = prep.makeFakeFacts(&.{ 2 * 4 * SUPPORTED_RATIO }, .int32, 6),
            .vflags = prep.makeFakeFacts(&.{ 2 * 4 }, .int32, 7),
            .out = prep.makeFakeFacts(&.{ 1, 4, nb_big + 2 }, .float32, 8),
        });
        const vbe = try op_contract.validate(&SCORE_DECODE_EXTRA_CONTRACT, .metal, &ok_big_extra, .{
            .nb_hist = @intCast(nb_big),
            .n_extra = 2,
            .n_htail = 3,
            .abs_blk0 = @intCast(nb_big * SUPPORTED_RATIO),
        });
        try std.testing.expectEqual(@as(u32, @intCast(nb_big)), vbe.dims.nb_hist);
    }
    const over_base: op_contract.Facts(ScoreDecodeArg) = .init(.{
        .q = prep.makeFakeFacts(&.{ 1, IDX_HEADS, 4, IDX_DIM }, .bfloat16, 1),
        .pool = prep.makeFakeFacts(&.{ 1, MAX_NB_HIST + 1, IDX_DIM }, .bfloat16, 2),
        .out = prep.makeFakeFacts(&.{ 1, 4, MAX_NB_HIST + 1 }, .float32, 3),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SCORE_DECODE_CONTRACT, .metal, &over_base, {}));
    const over_extra: op_contract.Facts(ScoreDecodeExtraArg) = .init(.{
        .q = prep.makeFakeFacts(&.{ 1, IDX_HEADS, 4, IDX_DIM }, .bfloat16, 1),
        .pool = prep.makeFakeFacts(&.{ 1, MAX_NB_HIST + 1, IDX_DIM }, .bfloat16, 2),
        .tail = prep.makeFakeFacts(&.{ 1, 1, IDX_DIM }, .bfloat16, 3),
        .kraw = prep.makeFakeFacts(&.{ 1, 4, IDX_DIM }, .bfloat16, 4),
        .knorm = prep.makeFakeFacts(&.{IDX_DIM}, .bfloat16, 5),
        .gids = prep.makeFakeFacts(&.{ 1 * 4 * SUPPORTED_RATIO }, .int32, 6),
        .vflags = prep.makeFakeFacts(&.{ 1 * 4 }, .int32, 7),
        .out = prep.makeFakeFacts(&.{ 1, 4, MAX_NB_HIST + 2 }, .float32, 8),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SCORE_DECODE_EXTRA_CONTRACT, .metal, &over_extra, .{
        .nb_hist = MAX_NB_HIST + 1,
        .n_extra = 1,
    }));

    // Refuse n_q=13, n_extra=0, n_htail=4, rope_dims=32.
    const bad_nq: op_contract.Facts(ScoreDecodeArg) = .init(.{
        .q = prep.makeFakeFacts(&.{ 1, IDX_HEADS, MAX_N_Q + 1, IDX_DIM }, .bfloat16, 1),
        .pool = prep.makeFakeFacts(&.{ 1, 64, IDX_DIM }, .bfloat16, 2),
        .out = prep.makeFakeFacts(&.{ 1, MAX_N_Q + 1, 64 }, .float32, 3),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SCORE_DECODE_CONTRACT, .metal, &bad_nq, {}));

    const ex_facts: op_contract.Facts(ScoreDecodeExtraArg) = .init(.{
        .q = prep.makeFakeFacts(&.{ 1, IDX_HEADS, 3, IDX_DIM }, .bfloat16, 1),
        .pool = prep.makeFakeFacts(&.{ 1, 64, IDX_DIM }, .bfloat16, 2),
        .tail = prep.makeFakeFacts(&.{ 1, 3, IDX_DIM }, .bfloat16, 3),
        .kraw = prep.makeFakeFacts(&.{ 1, 3, IDX_DIM }, .bfloat16, 4),
        .knorm = prep.makeFakeFacts(&.{IDX_DIM}, .bfloat16, 5),
        .gids = prep.makeFakeFacts(&.{ 1 * 3 * SUPPORTED_RATIO }, .int32, 6),
        .vflags = prep.makeFakeFacts(&.{ 1 * 3 }, .int32, 7),
        .out = prep.makeFakeFacts(&.{ 1, 3, 65 }, .float32, 8),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SCORE_DECODE_EXTRA_CONTRACT, .metal, &ex_facts, .{
        .nb_hist = 64,
        .n_extra = 0,
    }));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SCORE_DECODE_EXTRA_CONTRACT, .metal, &ex_facts, .{
        .nb_hist = 64,
        .n_extra = 1,
        .n_htail = 4,
    }));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SCORE_DECODE_EXTRA_CONTRACT, .metal, &ex_facts, .{
        .nb_hist = 64,
        .n_extra = 1,
        .rope_dims = 32,
    }));

    // nb_hist=0 refused fail-closed on both base and extra (matching v1 qsa.zig:763,1001).
    const ex_zero_hist: op_contract.Facts(ScoreDecodeExtraArg) = .init(.{
        .q = prep.makeFakeFacts(&.{ 1, IDX_HEADS, 3, IDX_DIM }, .bfloat16, 1),
        .pool = prep.makeFakeFacts(&.{ 1, 1, IDX_DIM }, .bfloat16, 2),
        .tail = prep.makeFakeFacts(&.{ 1, 1, IDX_DIM }, .bfloat16, 3),
        .kraw = prep.makeFakeFacts(&.{ 1, 3, IDX_DIM }, .bfloat16, 4),
        .knorm = prep.makeFakeFacts(&.{IDX_DIM}, .bfloat16, 5),
        .gids = prep.makeFakeFacts(&.{ 1 * 3 * SUPPORTED_RATIO }, .int32, 6),
        .vflags = prep.makeFakeFacts(&.{ 1 * 3 }, .int32, 7),
        .out = prep.makeFakeFacts(&.{ 1, 3, 1 }, .float32, 8),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SCORE_DECODE_EXTRA_CONTRACT, .metal, &ex_zero_hist, .{
        .nb_hist = 0,
        .n_extra = 1,
    }));

    // Wrong PSO kernel_id rejected fail-closed before binding.
    var dummy_enc: qs.Encoder = undefined;
    var wrong_pso: qs.Pipeline = undefined;
    wrong_pso.max_tg_threads = 256;
    wrong_pso.simd_width = 32;
    wrong_pso.kernel_id = op_contract.kernelId(SCORE_DECODE_EXTRA_BUNDLE.fn_name_z);
    const t = struct {
        fn make(shape: []const i32, dt: qs.DType, id: usize) qs.Tensor {
            return qs.Tensor.initContiguous(@ptrFromInt(id * 4096), 0, null, shape, dt) catch unreachable;
        }
    }.make;
    try std.testing.expectError(
        error.UnvalidatedDispatch,
        encodeScoreDecodeWithPso(&dummy_enc, wrong_pso, .{
            .q = t(&.{ 1, IDX_HEADS, 3, IDX_DIM }, .bfloat16, 1),
            .pool = t(&.{ 1, 64, IDX_DIM }, .bfloat16, 2),
            .out = t(&.{ 1, 3, 64 }, .float32, 3),
        }),
    );
}
