// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for multi-Q verify QSA SDPA:
//!   - `L83`+: `tnx_qsa_tree_dec_solo_multiq` (`QsaTreeDecSoloMultiqCore`, `GQA=8, MAX_W in {2,3,4,5,6,8}`, dynamic `NS` via `planTreeDecSoloSplits`)
//!   - `L49`:  `tnx_qsa_small_s_merge` (`QsaSmallSMergeCore`, `HQ=16, S=1..32, NS=1..256`)
//!
//! ## Ordering contract
//! Caller MUST issue `enc.memoryBarrierBuffers()` before `encodeTreeDecSoloMultiq` whenever inputs
//! were written earlier in the same compute encoder, AND between `encodeTreeDecSoloMultiq` and
//! `encodeSmallSMerge` so `pacc` and `pml` are visible to the merge pass.

const std = @import("std");
const qs = @import("quicksilver");
const op_contract = qs.op_contract;
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const prep = @import("prep.zig");

pub const H_COUNT: u32 = 16;
pub const HK_COUNT: u32 = 2;
pub const HEAD_DIM: u32 = graphs.HEAD_DIM; // 256
pub const RATIO_SERVED: u32 = graphs.RATIO_SERVED; // 4
pub const TREE_SOLO_NS: u32 = graphs.TREE_SOLO_NS; // 40
pub const MIN_TREE_Q_LEN: u32 = 2;
pub const MAX_TREE_Q_LEN: u32 = 8;
pub const MAX_TREE_NK_LEN: u32 = 16;
pub const MAX_TREE_KB: u32 = graphs.PREFILL_TOPK_CAP; // 512
pub const MAX_M_CHUNK: u32 = 32;
pub const MIN_MERGE_Q_LEN: u32 = 1;
pub const MAX_MERGE_Q_LEN: u32 = 32;
pub const MIN_MERGE_NS: u32 = 1;
pub const MAX_MERGE_NS: u32 = 256;
pub const TG_THREADS: u32 = 256;

const DT_BF16 = op_contract.DTypeSet.only(.bfloat16);
const DT_F32 = op_contract.DTypeSet.only(.float32);
const DT_I32 = op_contract.DTypeSet.only(.int32);
const DT_U32 = op_contract.DTypeSet.only(.uint32);

pub fn maxWForQLen(q_len: u32) op_contract.Error!u32 {
    return switch (q_len) {
        2, 3, 4, 5, 6 => q_len,
        7, 8 => 8,
        else => error.InvalidShape,
    };
}

pub fn treeSoloBundleForQLen(q_len: u32) op_contract.Error!qs.KernelBundle {
    return switch (try maxWForQLen(q_len)) {
        2 => .{
            .fn_name_z = fusion_gen.qsa_tree_dec_solo_multiq_w2_bf16_metal_fn,
            .msl_source = fusion_gen.qsa_tree_dec_solo_multiq_w2_bf16_metal_msl,
            .math_mode = fusion_gen.qsa_tree_dec_solo_multiq_w2_bf16_metal_math_mode,
        },
        3 => .{
            .fn_name_z = fusion_gen.qsa_tree_dec_solo_multiq_w3_bf16_metal_fn,
            .msl_source = fusion_gen.qsa_tree_dec_solo_multiq_w3_bf16_metal_msl,
            .math_mode = fusion_gen.qsa_tree_dec_solo_multiq_w3_bf16_metal_math_mode,
        },
        4 => .{
            .fn_name_z = fusion_gen.qsa_tree_dec_solo_multiq_w4_bf16_metal_fn,
            .msl_source = fusion_gen.qsa_tree_dec_solo_multiq_w4_bf16_metal_msl,
            .math_mode = fusion_gen.qsa_tree_dec_solo_multiq_w4_bf16_metal_math_mode,
        },
        5 => .{
            .fn_name_z = fusion_gen.qsa_tree_dec_solo_multiq_w5_bf16_metal_fn,
            .msl_source = fusion_gen.qsa_tree_dec_solo_multiq_w5_bf16_metal_msl,
            .math_mode = fusion_gen.qsa_tree_dec_solo_multiq_w5_bf16_metal_math_mode,
        },
        6 => .{
            .fn_name_z = fusion_gen.qsa_tree_dec_solo_multiq_w6_bf16_metal_fn,
            .msl_source = fusion_gen.qsa_tree_dec_solo_multiq_w6_bf16_metal_msl,
            .math_mode = fusion_gen.qsa_tree_dec_solo_multiq_w6_bf16_metal_math_mode,
        },
        8 => .{
            .fn_name_z = fusion_gen.qsa_tree_dec_solo_multiq_w8_bf16_metal_fn,
            .msl_source = fusion_gen.qsa_tree_dec_solo_multiq_w8_bf16_metal_msl,
            .math_mode = fusion_gen.qsa_tree_dec_solo_multiq_w8_bf16_metal_math_mode,
        },
        else => error.InvalidShape,
    };
}

/// Exact port of v1 `qsaGatherSdpaTreeSoloMultiQ` (`src/attention/qsa.zig:5619-5637`,
/// `solo_mq_mode == 2`, `hkv == 2`) split-count planner.
/// Callers MUST size `pacc`, `pml`, and `encodeSmallSMerge` with the returned `n_splits`.
pub fn planTreeDecSoloSplits(
    p0: u32,
    nk_len: u32,
    q_len: u32,
    kb: u32,
    ratio: u32,
    nb_blk_limit: u32,
) op_contract.Error!u32 {
    if (ratio != RATIO_SERVED) return error.InvalidShape;
    _ = try maxWForQLen(q_len);
    if (kb == 0 or kb > MAX_TREE_KB) return error.InvalidShape;
    if (nk_len < q_len or nk_len > MAX_TREE_NK_LEN) return error.InvalidShape;
    if ((p0 % ratio) + nk_len > MAX_TREE_NK_LEN) return error.InvalidShape;

    const complete_nb: u32 = p0 / ratio;
    const extra_blks: u32 = if (nb_blk_limit > 0)
        @max(@as(u32, 1), nb_blk_limit -| complete_nb)
    else
        (nk_len + ratio - 1) / ratio;
    const max_sel: u32 = @min(complete_nb + extra_blks, kb);
    const max_l: u32 = max_sel * ratio + ratio + 16;
    const ch: u32 = 64;
    var ns: u32 = @max(@as(u32, 1), (max_l + ch - 1) / ch);
    if (max_l >= 1024) {
        const target_ns: u32 = (80 + HK_COUNT - 1) / HK_COUNT; // 40 for HK_COUNT == 2
        if (ns < target_ns) ns = target_ns;
    }
    const max_u_blk: u32 = @min(complete_nb, q_len * kb);
    const min_ns_slice: u32 = @max(@as(u32, 1), (max_u_blk + 639) / 640);
    if (ns < min_ns_slice) ns = min_ns_slice;
    if (ns > MAX_MERGE_NS) return error.InvalidShape;
    return ns;
}

pub fn treeSoloSmemBytesForQLen(q_len: u32) op_contract.Error!u32 {
    return switch (try maxWForQLen(q_len)) {
        2 => graphs.treeSoloSmemBytes(2),
        3 => graphs.treeSoloSmemBytes(3),
        4 => graphs.treeSoloSmemBytes(4),
        5 => graphs.treeSoloSmemBytes(5),
        6 => graphs.treeSoloSmemBytes(6),
        8 => graphs.treeSoloSmemBytes(8),
        else => error.InvalidShape,
    };
}

// ============================================================================
// 1. `tnx_qsa_tree_dec_solo_multiq` (`L83`+)
// ============================================================================

pub const TreeDecSoloSpec = struct {
    /// `[1, 16, q_tot, 256]` bf16 queries (strided allowed with `s3 == 1`).
    qb: qs.Tensor,
    /// `[1, 2, nk_len, 256]` bf16 new-token keys (strided allowed with `s3 == 1`).
    nkb: qs.Tensor,
    /// `[1, 2, nk_len, 256]` bf16 new-token values (strided allowed with `s3 == 1`).
    nvb: qs.Tensor,
    /// `[1, q_tot, bl_s2]` or `[q_tot, bl_s2]` i32 sorted block list (`kb > 0`, `bl_s2 >= kb`).
    blkb: qs.Tensor,
    /// `[anc_len]` u32 tree ancestor bitmasks (`>= row_off + q_len` when `tree_mode`, else `>= 1`).
    ancb: qs.Tensor,
    /// `[1, 2, hk_cap, 256]` bf16 history keys (`hk_cap >= max(1, p0)`, strided allowed with `s3 == 1`).
    hk0: qs.Tensor,
    /// `[1, 2, hv_cap, 256]` bf16 history values (`hv_cap >= max(1, p0)`, strided allowed with `s3 == 1`).
    hv0: qs.Tensor,
    /// `[16, m_chunk, n_splits, 256]` f32 partial accumulators (`n_splits == planTreeDecSoloSplits(...)`), 16B aligned.
    pacc: qs.Tensor,
    /// `[16, m_chunk, n_splits, 2]` f32 partial `(m, l)` pairs (`n_splits == planTreeDecSoloSplits(...)`), 4B aligned.
    pml: qs.Tensor,
    ratio: u32 = RATIO_SERVED,
    scale: f32,
    m_chunk: u32,
    chunk_row0: u32 = 0,
    row_off: u32 = 0,
    q_len: u32,
    p0: u32,
    nb_blk_limit: u32 = 0,
    nk_len: u32,
    tree_mode: bool = false,
    kb: u32,
};

pub const TreeDecSoloArg = enum(u8) { qb, nkb, nvb, blkb, ancb, hk0, hv0, pacc, pml };

pub const TreeDecSoloConfig = struct {
    ratio: u32 = RATIO_SERVED,
    scale: f32,
    m_chunk: u32,
    chunk_row0: u32 = 0,
    row_off: u32 = 0,
    q_len: u32,
    p0: u32,
    nb_blk_limit: u32 = 0,
    nk_len: u32,
    tree_mode: bool = false,
    kb: u32,
};

pub const TreeDecSoloDims = struct {
    q_len: u32,
    n_splits: u32,
    bl_s2: u32,
    q_st1: u32,
    q_st2: u32,
    nk_st1: u32,
    nk_st2: u32,
    nv_st1: u32,
    nv_st2: u32,
    hk_st1: u32,
    hk_st2: u32,
    hv_st1: u32,
    hv_st2: u32,
    scale_bits: u32,
};

fn validateStrided4dBf16(
    f: op_contract.ArgFacts,
    expected_h: u32,
    min_s: u32,
) op_contract.Error!struct { s1: u32, s2: u32, elems: u64 } {
    if (f.shape[0] != 1) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(f.shape[1]) != expected_h) return error.InvalidShape;
    const s_dim = try op_contract.checkedPosDimU32(f.shape[2]);
    if (s_dim < min_s) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(f.shape[3]) != HEAD_DIM) return error.InvalidShape;

    const s3 = try prep.checkedStrideU32(f.strides[3]);
    const s2 = try prep.checkedStrideU32(f.strides[2]);
    const s1 = try prep.checkedStrideU32(f.strides[1]);
    if (s3 != 1 or s2 < HEAD_DIM) return error.InvalidShape;
    const min_s1 = std.math.mul(u32, s_dim, s2) catch return error.InvalidShape;
    if (s1 < min_s1) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(f, 2)) return error.InvalidShape;

    const elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(expected_h, s_dim), HEAD_DIM);
    return .{ .s1 = s1, .s2 = s2, .elems = elems };
}

fn validateTreeDecSoloDims(
    facts: *const op_contract.Facts(TreeDecSoloArg),
    cfg: TreeDecSoloConfig,
) op_contract.Error!op_contract.Need(TreeDecSoloArg, TreeDecSoloDims) {
    if (cfg.ratio != RATIO_SERVED) return error.InvalidShape;
    if (!std.math.isFinite(cfg.scale) or cfg.scale <= 0.0) return error.InvalidShape;
    _ = try maxWForQLen(cfg.q_len);
    if (cfg.m_chunk == 0 or cfg.m_chunk > MAX_M_CHUNK) return error.InvalidShape;
    if (cfg.row_off < cfg.chunk_row0) return error.InvalidShape;
    const s_glob_end = std.math.add(u32, cfg.row_off - cfg.chunk_row0, cfg.q_len) catch return error.InvalidShape;
    if (s_glob_end > cfg.m_chunk) return error.InvalidShape;
    if (cfg.nk_len < cfg.q_len or cfg.nk_len > MAX_TREE_NK_LEN) return error.InvalidShape;
    // Match v1 host refusals (src/attention/qsa.zig:5834-5835): kb > 0 and (p0 % ratio) + nk_len <= 16.
    if (cfg.kb == 0 or cfg.kb > MAX_TREE_KB) return error.InvalidShape;
    if ((cfg.p0 % cfg.ratio) + cfg.nk_len > MAX_TREE_NK_LEN) return error.InvalidShape;
    const n_splits = try planTreeDecSoloSplits(cfg.p0, cfg.nk_len, cfg.q_len, cfg.kb, cfg.ratio, cfg.nb_blk_limit);

    const qf = facts.get(.qb) orelse return error.InvalidShape;
    const nkf = facts.get(.nkb) orelse return error.InvalidShape;
    const nvf = facts.get(.nvb) orelse return error.InvalidShape;
    const blf = facts.get(.blkb) orelse return error.InvalidShape;
    const ancf = facts.get(.ancb) orelse return error.InvalidShape;
    const hkf = facts.get(.hk0) orelse return error.InvalidShape;
    const hvf = facts.get(.hv0) orelse return error.InvalidShape;
    const paf = facts.get(.pacc) orelse return error.InvalidShape;
    const pmf = facts.get(.pml) orelse return error.InvalidShape;

    const min_q_tot = std.math.add(u32, cfg.row_off, cfg.q_len) catch return error.InvalidShape;
    const q_info = try validateStrided4dBf16(qf, H_COUNT, min_q_tot);
    const nk_info = try validateStrided4dBf16(nkf, HK_COUNT, cfg.nk_len);
    const nv_info = try validateStrided4dBf16(nvf, HK_COUNT, cfg.nk_len);
    const min_hist = @max(@as(u32, 1), cfg.p0);
    const hk_info = try validateStrided4dBf16(hkf, HK_COUNT, min_hist);
    const hv_info = try validateStrided4dBf16(hvf, HK_COUNT, min_hist);

    var bl_s2: u32 = 0;
    var bl_elems: u64 = 1;
    if (blf.ndim == 2) {
        const r = try op_contract.checkedPosDimU32(blf.shape[0]);
        const cols = try op_contract.checkedPosDimU32(blf.shape[1]);
        if (r < min_q_tot or cols < cfg.kb) return error.InvalidShape;
        bl_s2 = cols;
        bl_elems = try op_contract.checkedMulU64(r, cols);
    } else if (blf.ndim == 3 and blf.shape[0] == 1) {
        const r = try op_contract.checkedPosDimU32(blf.shape[1]);
        const cols = try op_contract.checkedPosDimU32(blf.shape[2]);
        if (r < min_q_tot or cols < cfg.kb) return error.InvalidShape;
        bl_s2 = cols;
        bl_elems = try op_contract.checkedMulU64(r, cols);
    } else {
        return error.InvalidShape;
    }

    const anc_len = try op_contract.checkedPosDimU32(ancf.shape[0]);
    if (cfg.tree_mode and anc_len < min_q_tot) return error.InvalidShape;
    if (anc_len == 0) return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(paf.shape[0]) != H_COUNT or
        try op_contract.checkedPosDimU32(paf.shape[1]) != cfg.m_chunk or
        try op_contract.checkedPosDimU32(paf.shape[2]) != n_splits or
        try op_contract.checkedPosDimU32(paf.shape[3]) != HEAD_DIM)
    {
        return error.InvalidShape;
    }
    if (try op_contract.checkedPosDimU32(pmf.shape[0]) != H_COUNT or
        try op_contract.checkedPosDimU32(pmf.shape[1]) != cfg.m_chunk or
        try op_contract.checkedPosDimU32(pmf.shape[2]) != n_splits or
        try op_contract.checkedPosDimU32(pmf.shape[3]) != 2)
    {
        return error.InvalidShape;
    }

    if (!op_contract.isByteOffsetAligned(blf, 4) or
        !op_contract.isByteOffsetAligned(ancf, 4) or
        !op_contract.isByteOffsetAligned(paf, 16) or
        !op_contract.isByteOffsetAligned(pmf, 4))
    {
        return error.InvalidShape;
    }

    const pm_base = try op_contract.checkedMulU64(try op_contract.checkedMulU64(H_COUNT, cfg.m_chunk), n_splits);
    return .{
        .dims = .{
            .q_len = cfg.q_len,
            .n_splits = n_splits,
            .bl_s2 = bl_s2,
            .q_st1 = q_info.s1,
            .q_st2 = q_info.s2,
            .nk_st1 = nk_info.s1,
            .nk_st2 = nk_info.s2,
            .nv_st1 = nv_info.s1,
            .nv_st2 = nv_info.s2,
            .hk_st1 = hk_info.s1,
            .hk_st2 = hk_info.s2,
            .hv_st1 = hv_info.s1,
            .hv_st2 = hv_info.s2,
            .scale_bits = @bitCast(cfg.scale),
        },
        .elems = .init(.{
            .qb = q_info.elems,
            .nkb = nk_info.elems,
            .nvb = nv_info.elems,
            .blkb = bl_elems,
            .ancb = anc_len,
            .hk0 = hk_info.elems,
            .hv0 = hv_info.elems,
            .pacc = try op_contract.checkedMulU64(pm_base, HEAD_DIM),
            .pml = try op_contract.checkedMulU64(pm_base, 2),
        }),
    };
}

pub const TREE_DEC_SOLO_CONTRACT: op_contract.OpContract(TreeDecSoloArg, prep.Route, TreeDecSoloConfig, TreeDecSoloDims) = .{
    .args = .init(.{
        .qb = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = DT_BF16, .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .nkb = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = DT_BF16, .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .nvb = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = DT_BF16, .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .blkb = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 3), .dtypes = DT_I32, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ancb = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = DT_U32, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .hk0 = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = DT_BF16, .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .hv0 = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = DT_BF16, .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .pacc = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = DT_F32, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .pml = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = DT_F32, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.qsa_tree_dec_solo_multiq_w2_bf16_metal_fn,
            fusion_gen.qsa_tree_dec_solo_multiq_w3_bf16_metal_fn,
            fusion_gen.qsa_tree_dec_solo_multiq_w4_bf16_metal_fn,
            fusion_gen.qsa_tree_dec_solo_multiq_w5_bf16_metal_fn,
            fusion_gen.qsa_tree_dec_solo_multiq_w6_bf16_metal_fn,
            fusion_gen.qsa_tree_dec_solo_multiq_w8_bf16_metal_fn,
        },
    }),
    .dims = validateTreeDecSoloDims,
};

pub fn encodeTreeDecSoloMultiqWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: TreeDecSoloSpec,
) prep.DispatchError!prep.DispatchResult {
    comptime {
        @setEvalBranchQuota(500_000);
        const roots = [_]@TypeOf(graphs.graph_qsa_tree_dec_solo_multiq_w2_bf16.single){
            graphs.graph_qsa_tree_dec_solo_multiq_w2_bf16.single,
            graphs.graph_qsa_tree_dec_solo_multiq_w3_bf16.single,
            graphs.graph_qsa_tree_dec_solo_multiq_w4_bf16.single,
            graphs.graph_qsa_tree_dec_solo_multiq_w5_bf16.single,
            graphs.graph_qsa_tree_dec_solo_multiq_w6_bf16.single,
            graphs.graph_qsa_tree_dec_solo_multiq_w8_bf16.single,
        };
        for (roots[1..]) |r| {
            for ([_][]const u8{ "qb", "nkb", "nvb", "blkb", "ancb", "hk0", "hv0", "pacc", "pml" }) |nm| {
                if (prep.bufSlot(roots[0], nm) != prep.bufSlot(r, nm))
                    @compileError("tree_dec_solo_multiq ABI slot mismatch: " ++ nm);
            }
            if (prep.paramsSlot(roots[0]) != prep.paramsSlot(r))
                @compileError("tree_dec_solo_multiq params slot mismatch");
        }
    }
    const facts: op_contract.Facts(TreeDecSoloArg) = .init(.{
        .qb = spec.qb.facts(),
        .nkb = spec.nkb.facts(),
        .nvb = spec.nvb.facts(),
        .blkb = spec.blkb.facts(),
        .ancb = spec.ancb.facts(),
        .hk0 = spec.hk0.facts(),
        .hv0 = spec.hv0.facts(),
        .pacc = spec.pacc.facts(),
        .pml = spec.pml.facts(),
    });
    const v = try op_contract.validate(&TREE_DEC_SOLO_CONTRACT, .metal, &facts, .{
        .ratio = spec.ratio,
        .scale = spec.scale,
        .m_chunk = spec.m_chunk,
        .chunk_row0 = spec.chunk_row0,
        .row_off = spec.row_off,
        .q_len = spec.q_len,
        .p0 = spec.p0,
        .nb_blk_limit = spec.nb_blk_limit,
        .nk_len = spec.nk_len,
        .tree_mode = spec.tree_mode,
        .kb = spec.kb,
    });
    const bundle = try treeSoloBundleForQLen(v.dims.q_len);
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.UnvalidatedDispatch;
    if (pso.simd_width != prep.SIMD_WIDTH or pso.max_tg_threads < TG_THREADS) return error.OccupancyFloorFailed;

    const root = graphs.graph_qsa_tree_dec_solo_multiq_w2_bf16.single;
    const p: graphs.TreeDecSoloMultiqParams = .{
        .ratio = spec.ratio,
        .scale_bits = v.dims.scale_bits,
        .m_chunk = spec.m_chunk,
        .bl_s2 = v.dims.bl_s2,
        .chunk_row0 = spec.chunk_row0,
        .row_off = spec.row_off,
        .q_len = spec.q_len,
        .p0 = spec.p0,
        .nb_blk_limit = spec.nb_blk_limit,
        .nk_len = spec.nk_len,
        .tree_mode = if (spec.tree_mode) 1 else 0,
        .kb = spec.kb,
        .q_st1 = v.dims.q_st1,
        .q_st2 = v.dims.q_st2,
        .nk_st1 = v.dims.nk_st1,
        .nk_st2 = v.dims.nk_st2,
        .nv_st1 = v.dims.nv_st1,
        .nv_st2 = v.dims.nv_st2,
        .hk_st1 = v.dims.hk_st1,
        .hk_st2 = v.dims.hk_st2,
        .hv_st1 = v.dims.hv_st1,
        .hv_st2 = v.dims.hv_st2,
        .n_splits = v.dims.n_splits,
    };
    const grid: [3]u32 = .{ v.dims.n_splits, HK_COUNT, 1 };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.qb, comptime prep.bufSlot(root, "qb"));
    try enc.setTensorReadOnly(spec.nkb, comptime prep.bufSlot(root, "nkb"));
    try enc.setTensorReadOnly(spec.nvb, comptime prep.bufSlot(root, "nvb"));
    try enc.setTensorReadOnly(spec.blkb, comptime prep.bufSlot(root, "blkb"));
    try enc.setTensorReadOnly(spec.ancb, comptime prep.bufSlot(root, "ancb"));
    try enc.setTensorReadOnly(spec.hk0, comptime prep.bufSlot(root, "hk0"));
    try enc.setTensorReadOnly(spec.hv0, comptime prep.bufSlot(root, "hv0"));
    try enc.setTensor(spec.pacc, comptime prep.bufSlot(root, "pacc"));
    try enc.setTensor(spec.pml, comptime prep.bufSlot(root, "pml"));
    try enc.setValue(graphs.TreeDecSoloMultiqParams, &p, comptime prep.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = prep.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = try treeSoloSmemBytesForQLen(v.dims.q_len),
        },
    };
}

pub fn encodeTreeDecSoloMultiq(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: TreeDecSoloSpec,
) prep.DispatchError!prep.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const bundle = try treeSoloBundleForQLen(spec.q_len);
    const pso = try cache.getOrCompileBundle(dev, bundle);
    return encodeTreeDecSoloMultiqWithPso(enc, pso, spec);
}

// ============================================================================
// 2. `tnx_qsa_small_s_merge` (`L49`)
// ============================================================================

pub const SmallSMergeSpec = struct {
    /// `[16, q_len, n_splits, 256]` f32 partial accumulators, 4B aligned.
    pacc: qs.Tensor,
    /// `[16, q_len, n_splits, 2]` f32 partial `(m, l)` pairs, 4B aligned.
    pml: qs.Tensor,
    /// `[1, 16, q_len, 256]` bf16 merged attention output, 2B aligned, non-aliasing.
    out: qs.Tensor,
};

pub const SmallSMergeArg = enum(u8) { pacc, pml, out };
pub const SmallSMergeDims = struct { q_len: u32, n_splits: u32 };

const ROOT_MERGE = graphs.graph_qsa_small_s_merge_bf16.single;

fn validateSmallSMergeDims(
    facts: *const op_contract.Facts(SmallSMergeArg),
    _: void,
) op_contract.Error!op_contract.Need(SmallSMergeArg, SmallSMergeDims) {
    const paf = facts.get(.pacc) orelse return error.InvalidShape;
    const pmf = facts.get(.pml) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(paf.shape[0]) != H_COUNT) return error.InvalidShape;
    const q_len = try op_contract.checkedPosDimU32(paf.shape[1]);
    if (q_len < MIN_MERGE_Q_LEN or q_len > MAX_MERGE_Q_LEN) return error.InvalidShape;
    const n_splits = try op_contract.checkedPosDimU32(paf.shape[2]);
    if (n_splits < MIN_MERGE_NS or n_splits > MAX_MERGE_NS) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(paf.shape[3]) != HEAD_DIM) return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(pmf.shape[0]) != H_COUNT or
        try op_contract.checkedPosDimU32(pmf.shape[1]) != q_len or
        try op_contract.checkedPosDimU32(pmf.shape[2]) != n_splits or
        try op_contract.checkedPosDimU32(pmf.shape[3]) != 2)
    {
        return error.InvalidShape;
    }

    if (of.shape[0] != 1 or
        try op_contract.checkedPosDimU32(of.shape[1]) != H_COUNT or
        try op_contract.checkedPosDimU32(of.shape[2]) != q_len or
        try op_contract.checkedPosDimU32(of.shape[3]) != HEAD_DIM)
    {
        return error.InvalidShape;
    }

    if (!op_contract.isByteOffsetAligned(paf, 4) or
        !op_contract.isByteOffsetAligned(pmf, 4) or
        !op_contract.isByteOffsetAligned(of, 2))
    {
        return error.InvalidShape;
    }

    const base = try op_contract.checkedMulU64(try op_contract.checkedMulU64(H_COUNT, q_len), n_splits);
    return .{
        .dims = .{ .q_len = q_len, .n_splits = n_splits },
        .elems = .init(.{
            .pacc = try op_contract.checkedMulU64(base, HEAD_DIM),
            .pml = try op_contract.checkedMulU64(base, 2),
            .out = try op_contract.checkedMulU64(try op_contract.checkedMulU64(H_COUNT, q_len), HEAD_DIM),
        }),
    };
}

pub const SMALL_S_MERGE_CONTRACT: op_contract.OpContract(SmallSMergeArg, prep.Route, void, SmallSMergeDims) = .{
    .args = .init(.{
        .pacc = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = DT_F32, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .pml = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = DT_F32, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = DT_BF16, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_small_s_merge_bf16_metal_fn} }),
    .dims = validateSmallSMergeDims,
};

pub const SMALL_S_MERGE_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.qsa_small_s_merge_bf16_metal_fn,
    .msl_source = fusion_gen.qsa_small_s_merge_bf16_metal_msl,
    .math_mode = fusion_gen.qsa_small_s_merge_bf16_metal_math_mode,
};

pub fn encodeSmallSMergeWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: SmallSMergeSpec,
) prep.DispatchError!prep.DispatchResult {
    const facts: op_contract.Facts(SmallSMergeArg) = .init(.{
        .pacc = spec.pacc.facts(),
        .pml = spec.pml.facts(),
        .out = spec.out.facts(),
    });
    const v = try op_contract.validate(&SMALL_S_MERGE_CONTRACT, .metal, &facts, {});
    if (pso.kernel_id != op_contract.kernelId(SMALL_S_MERGE_BUNDLE.fn_name_z)) return error.UnvalidatedDispatch;
    if (pso.simd_width != prep.SIMD_WIDTH or pso.max_tg_threads < TG_THREADS) return error.OccupancyFloorFailed;

    const p: graphs.SmallSMergeParams = .{
        .q_len = v.dims.q_len,
        .n_splits = v.dims.n_splits,
    };
    const grid: [3]u32 = .{ 1, v.dims.q_len, H_COUNT };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.pacc, comptime prep.bufSlot(ROOT_MERGE, "pacc"));
    try enc.setTensorReadOnly(spec.pml, comptime prep.bufSlot(ROOT_MERGE, "pml"));
    try enc.setTensor(spec.out, comptime prep.bufSlot(ROOT_MERGE, "out"));
    try enc.setValue(graphs.SmallSMergeParams, &p, comptime prep.paramsSlot(ROOT_MERGE));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = prep.graphNameFromBundle(SMALL_S_MERGE_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = graphs.SMALL_S_MERGE_SMEM_BYTES,
        },
    };
}

pub fn encodeSmallSMerge(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: SmallSMergeSpec,
) prep.DispatchError!prep.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, SMALL_S_MERGE_BUNDLE);
    return encodeSmallSMergeWithPso(enc, pso, spec);
}

test "qsa/verify_tree_sdpa: W=2..8 routing, L49 merge domain, and PSO guards" {
    for ([_]u32{ 2, 3, 4, 5, 6, 7, 8 }) |ql| {
        const mw = try maxWForQLen(ql);
        try std.testing.expect(mw >= ql);
        _ = try treeSoloBundleForQLen(ql);
        _ = try treeSoloSmemBytesForQLen(ql);

        // Large p0 + kb=512 -> NS=40; small p0 -> NS < 40 per v1 qsa.zig:5619-5637.
        const ns_large = try planTreeDecSoloSplits(4096, ql, ql, 512, RATIO_SERVED, 0);
        try std.testing.expectEqual(@as(u32, TREE_SOLO_NS), ns_large);
        const ns_small = try planTreeDecSoloSplits(120, ql, ql, 64, RATIO_SERVED, 0);
        try std.testing.expect(ns_small >= 1 and ns_small < TREE_SOLO_NS);

        const ok_tree: op_contract.Facts(TreeDecSoloArg) = .init(.{
            .qb = prep.makeFakeFacts(&.{ 1, H_COUNT, ql, HEAD_DIM }, .bfloat16, 1),
            .nkb = prep.makeFakeFacts(&.{ 1, HK_COUNT, ql, HEAD_DIM }, .bfloat16, 2),
            .nvb = prep.makeFakeFacts(&.{ 1, HK_COUNT, ql, HEAD_DIM }, .bfloat16, 3),
            .blkb = prep.makeFakeFacts(&.{ 1, ql, 512 }, .int32, 4),
            .ancb = prep.makeFakeFacts(&.{ql}, .uint32, 5),
            .hk0 = prep.makeFakeFacts(&.{ 1, HK_COUNT, 4096, HEAD_DIM }, .bfloat16, 6),
            .hv0 = prep.makeFakeFacts(&.{ 1, HK_COUNT, 4096, HEAD_DIM }, .bfloat16, 7),
            .pacc = prep.makeFakeFacts(&.{ H_COUNT, ql, ns_large, HEAD_DIM }, .float32, 8),
            .pml = prep.makeFakeFacts(&.{ H_COUNT, ql, ns_large, 2 }, .float32, 9),
        });
        const v = try op_contract.validate(&TREE_DEC_SOLO_CONTRACT, .metal, &ok_tree, .{
            .scale = 0.0625,
            .m_chunk = ql,
            .q_len = ql,
            .p0 = 4096,
            .nk_len = ql,
            .tree_mode = true,
            .kb = 512,
        });
        try std.testing.expectEqual(ql, v.dims.q_len);
        try std.testing.expectEqual(ns_large, v.dims.n_splits);
    }

    // Refuse q_len=1 and q_len=9.
    try std.testing.expectError(error.InvalidShape, maxWForQLen(1));
    try std.testing.expectError(error.InvalidShape, maxWForQLen(9));

    // v1 host refusals (qsa.zig:5834-5835): kb == 0 and (p0 % ratio) + nk_len > 16.
    try std.testing.expectError(error.InvalidShape, planTreeDecSoloSplits(4096, 3, 3, 0, RATIO_SERVED, 0));
    try std.testing.expectError(error.InvalidShape, planTreeDecSoloSplits(4099, 16, 8, 512, RATIO_SERVED, 0));
    try std.testing.expectError(error.InvalidShape, planTreeDecSoloSplits(4097, 16, 8, 512, RATIO_SERVED, 0));
    // Boundary accepted: (4096 % 4) + 16 == 16 and (4099 % 4) + 13 == 16.
    try std.testing.expectEqual(@as(u32, TREE_SOLO_NS), try planTreeDecSoloSplits(4096, 16, 8, 512, RATIO_SERVED, 0));
    try std.testing.expectEqual(@as(u32, TREE_SOLO_NS), try planTreeDecSoloSplits(4099, 13, 8, 512, RATIO_SERVED, 0));

    // Wrong NS in pacc/pml refused fail-closed at small p0.
    const bad_ns_small: op_contract.Facts(TreeDecSoloArg) = .init(.{
        .qb = prep.makeFakeFacts(&.{ 1, H_COUNT, 3, HEAD_DIM }, .bfloat16, 1),
        .nkb = prep.makeFakeFacts(&.{ 1, HK_COUNT, 3, HEAD_DIM }, .bfloat16, 2),
        .nvb = prep.makeFakeFacts(&.{ 1, HK_COUNT, 3, HEAD_DIM }, .bfloat16, 3),
        .blkb = prep.makeFakeFacts(&.{ 1, 3, 32 }, .int32, 4),
        .ancb = prep.makeFakeFacts(&.{3}, .uint32, 5),
        .hk0 = prep.makeFakeFacts(&.{ 1, HK_COUNT, 123, HEAD_DIM }, .bfloat16, 6),
        .hv0 = prep.makeFakeFacts(&.{ 1, HK_COUNT, 123, HEAD_DIM }, .bfloat16, 7),
        .pacc = prep.makeFakeFacts(&.{ H_COUNT, 3, TREE_SOLO_NS, HEAD_DIM }, .float32, 8), // wrong: small p0 wants NS=3
        .pml = prep.makeFakeFacts(&.{ H_COUNT, 3, TREE_SOLO_NS, 2 }, .float32, 9),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&TREE_DEC_SOLO_CONTRACT, .metal, &bad_ns_small, .{
        .scale = 0.0625,
        .m_chunk = 3,
        .q_len = 3,
        .p0 = 123,
        .nk_len = 3,
        .tree_mode = false,
        .kb = 32,
    }));

    // L49 merge domain.
    for ([_]usize{ MIN_MERGE_Q_LEN, 3, 8, MAX_MERGE_Q_LEN }) |ql| {
        const ok_m: op_contract.Facts(SmallSMergeArg) = .init(.{
            .pacc = prep.makeFakeFacts(&.{ H_COUNT, ql, TREE_SOLO_NS, HEAD_DIM }, .float32, 1),
            .pml = prep.makeFakeFacts(&.{ H_COUNT, ql, TREE_SOLO_NS, 2 }, .float32, 2),
            .out = prep.makeFakeFacts(&.{ 1, H_COUNT, ql, HEAD_DIM }, .bfloat16, 3),
        });
        _ = try op_contract.validate(&SMALL_S_MERGE_CONTRACT, .metal, &ok_m, {});
    }
    const bad_m: op_contract.Facts(SmallSMergeArg) = .init(.{
        .pacc = prep.makeFakeFacts(&.{ H_COUNT, MAX_MERGE_Q_LEN + 1, TREE_SOLO_NS, HEAD_DIM }, .float32, 1),
        .pml = prep.makeFakeFacts(&.{ H_COUNT, MAX_MERGE_Q_LEN + 1, TREE_SOLO_NS, 2 }, .float32, 2),
        .out = prep.makeFakeFacts(&.{ 1, H_COUNT, MAX_MERGE_Q_LEN + 1, HEAD_DIM }, .bfloat16, 3),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SMALL_S_MERGE_CONTRACT, .metal, &bad_m, {}));
    const bad_ns: op_contract.Facts(SmallSMergeArg) = .init(.{
        .pacc = prep.makeFakeFacts(&.{ H_COUNT, 3, MAX_MERGE_NS + 1, HEAD_DIM }, .float32, 1),
        .pml = prep.makeFakeFacts(&.{ H_COUNT, 3, MAX_MERGE_NS + 1, 2 }, .float32, 2),
        .out = prep.makeFakeFacts(&.{ 1, H_COUNT, 3, HEAD_DIM }, .bfloat16, 3),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SMALL_S_MERGE_CONTRACT, .metal, &bad_ns, {}));

    // TreeDecSolo refuses 8B-only pacc offset (requires 16B for float4 stores).
    var bad_pacc_align: op_contract.Facts(TreeDecSoloArg) = .init(.{
        .qb = prep.makeFakeFacts(&.{ 1, H_COUNT, 3, HEAD_DIM }, .bfloat16, 1),
        .nkb = prep.makeFakeFacts(&.{ 1, HK_COUNT, 3, HEAD_DIM }, .bfloat16, 2),
        .nvb = prep.makeFakeFacts(&.{ 1, HK_COUNT, 3, HEAD_DIM }, .bfloat16, 3),
        .blkb = prep.makeFakeFacts(&.{ 1, 3, 512 }, .int32, 4),
        .ancb = prep.makeFakeFacts(&.{3}, .uint32, 5),
        .hk0 = prep.makeFakeFacts(&.{ 1, HK_COUNT, 4096, HEAD_DIM }, .bfloat16, 6),
        .hv0 = prep.makeFakeFacts(&.{ 1, HK_COUNT, 4096, HEAD_DIM }, .bfloat16, 7),
        .pacc = prep.makeFakeFacts(&.{ H_COUNT, 3, TREE_SOLO_NS, HEAD_DIM }, .float32, 8),
        .pml = prep.makeFakeFacts(&.{ H_COUNT, 3, TREE_SOLO_NS, 2 }, .float32, 9),
    });
    var pacc_f = prep.makeFakeFacts(&.{ H_COUNT, 3, TREE_SOLO_NS, HEAD_DIM }, .float32, 8);
    pacc_f.byte_offset = 8;
    bad_pacc_align.set(.pacc, pacc_f);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&TREE_DEC_SOLO_CONTRACT, .metal, &bad_pacc_align, .{
        .scale = 0.0625,
        .m_chunk = 3,
        .q_len = 3,
        .p0 = 4096,
        .nk_len = 3,
        .tree_mode = false,
        .kb = 512,
    }));

    // Wrong W PSO (W=2 PSO passed for q_len=3) fails closed with UnvalidatedDispatch.
    var dummy_enc: qs.Encoder = undefined;
    var w2_pso: qs.Pipeline = undefined;
    w2_pso.max_tg_threads = 256;
    w2_pso.simd_width = 32;
    w2_pso.kernel_id = op_contract.kernelId((try treeSoloBundleForQLen(2)).fn_name_z);
    const t = struct {
        fn make(shape: []const i32, dt: qs.DType, id: usize) qs.Tensor {
            return qs.Tensor.initContiguous(@ptrFromInt(id * 4096), 0, null, shape, dt) catch unreachable;
        }
    }.make;
    try std.testing.expectError(
        error.UnvalidatedDispatch,
        encodeTreeDecSoloMultiqWithPso(&dummy_enc, w2_pso, .{
            .qb = t(&.{ 1, H_COUNT, 3, HEAD_DIM }, .bfloat16, 1),
            .nkb = t(&.{ 1, HK_COUNT, 3, HEAD_DIM }, .bfloat16, 2),
            .nvb = t(&.{ 1, HK_COUNT, 3, HEAD_DIM }, .bfloat16, 3),
            .blkb = t(&.{ 1, 3, 512 }, .int32, 4),
            .ancb = t(&.{3}, .uint32, 5),
            .hk0 = t(&.{ 1, HK_COUNT, 4096, HEAD_DIM }, .bfloat16, 6),
            .hv0 = t(&.{ 1, HK_COUNT, 4096, HEAD_DIM }, .bfloat16, 7),
            .pacc = t(&.{ H_COUNT, 3, TREE_SOLO_NS, HEAD_DIM }, .float32, 8),
            .pml = t(&.{ H_COUNT, 3, TREE_SOLO_NS, 2 }, .float32, 9),
            .scale = 0.0625,
            .m_chunk = 3,
            .q_len = 3,
            .p0 = 4096,
            .nk_len = 3,
            .tree_mode = false,
            .kb = 512,
        }),
    );
}
