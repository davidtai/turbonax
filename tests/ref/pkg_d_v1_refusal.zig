// SPDX-License-Identifier: Apache-2.0
//! Host-only v1 refusal predicates extracted verbatim from Package D v1 entry points:
//! - `src/qwen4/hc.zig` (`HC_MODE` 21, 22, 23, 8, 3)
//! - `src/w8a8/hint8_moe_fused.zig` (`add_shared_gate`, `gather_x`, `swiglu_quant`, `coop_stage1_pre_b256`)
//! - `src/hint4l/moe.zig` (`regdirect_s1_swiglu`, `regdirect_s2_sorted`)
//! - `src/attention/qsa.zig` (`attn_prefill_qkv_prep`, `small_s_parts`, `tree_decode_parts`, `dense_causal_nax_i8_paired`)
//!
//! Pure Zig with zero MLX C dependency so both the v1 `src/` dispatchers and the host
//! v1-vs-v2 refusal-parity grid test (`tests/pkg_d_refusal_parity_test.zig`) call the
//! exact same functions with zero hand-copied predicates.

pub const QSA_HEAD_DIM: c_int = 256;
pub const QSA_DECODE_MAX_NS: c_int = 4096;

// ── 1..5. HC (`src/qwen4/hc.zig`) ───────────────────────────────────────────

/// Verbatim from `src/qwen4/hc.zig:canUseHcSmallMNax`.
pub fn canUseHcSmallMNaxCore(hc: c_int, hidden: c_int, n_down: c_int, m_rows: c_int, max_m: c_int) bool {
    if (hc < 1 or hc > 8 or n_down != 256) return false;
    if (m_rows < 1 or m_rows > max_m) return false;
    if (hidden < 256 or hidden > 4096 or @rem(hidden, 256) != 0) return false;
    return true;
}

/// Verbatim from `src/qwen4/hc.zig:hcSmallMNormQuant`.
pub fn hcSmallMNormQuantOk(hc: c_int, hidden: c_int, m_rows: c_int) bool {
    return !(m_rows < 1 or hc < 1 or hc > 8 or hidden < 256 or hidden > 4096 or @rem(hidden, 256) != 0);
}

/// Verbatim from `src/qwen4/hc.zig:hcSmallMDownSplitK`.
pub fn hcSmallMDownSplitKOk(k_tot: c_int, m_rows: c_int) bool {
    return !(m_rows < 1 or k_tot < 256 or @rem(k_tot, 256) != 0);
}

/// Exact set of `split_k` values that v1 `hcSmallMDownSplitK` (`smallMNaxSplitK` + `m192_sk_mode`) can build.
pub fn hcSmallMDownSplitKSupportedSk(split_k: c_int) bool {
    return split_k == 1 or split_k == 4 or split_k == 8 or split_k == 16;
}

/// Verbatim from `src/qwen4/hc.zig:hcSmallMSiluQuantRf`.
pub fn hcSmallMSiluQuantRfOk(hc: c_int, m_rows: c_int, dp_is_f32_or_f16: bool) bool {
    return !(m_rows < 1 or hc < 1 or hc > 8) and dp_is_f32_or_f16;
}

/// Verbatim from `src/qwen4/hc.zig:hcNormRotDownWithCfg`.
pub fn hcNormRotDownOk(hc: c_int, hidden: c_int, n_down: c_int, m_rows: c_int) bool {
    return !(m_rows < 1 or m_rows > 64 or hc < 1 or hc > 16 or hidden < 256 or hidden > 4096 or @rem(hidden, 256) != 0 or n_down < 8 or @rem(n_down, 8) != 0);
}

/// Verbatim from `src/qwen4/hc.zig:hcSiluRotUpMixCore`.
pub fn hcSiluRotUpMix2Ok(hc: c_int, hidden: c_int, m_rows: c_int, rot_out_mode: u8, up_jhs: bool, rot_dt_ok: bool) bool {
    if (rot_out_mode > 2) return false;
    const with_rot = rot_out_mode != 0;
    if (m_rows < 1 or m_rows > 64 or hc < 1 or hc > 8 or hidden < 16 or (if (with_rot) @rem(hidden, 256) != 0 else @rem(hidden, 16) != 0)) return false;
    if (with_rot and !rot_dt_ok) return false;
    if (rot_out_mode == 2 and (hc != 4 or !up_jhs)) return false;
    return true;
}

// ── 6..11. MoE (`src/w8a8/hint8_moe_fused.zig` & `src/hint4l/moe.zig`) ──────

/// Verbatim from `src/w8a8/hint8_moe_fused.zig:moeAddSharedGate`.
pub fn moeAddSharedGateOk(m_rows: c_int, k_dim: c_int, dtypes_ok: bool) bool {
    if (m_rows < 1 or k_dim < 4 or @rem(k_dim, 4) != 0) return false;
    return dtypes_ok;
}

/// Verbatim from `src/w8a8/hint8_moe_fused.zig:coopGemmStage1SwigluQuantB256Core` (`gather_x` preconditions).
pub fn moeGatherXOk(total_pairs: c_int, k_dim: c_int, xq_m: c_int, xs_m: c_int) bool {
    if (total_pairs < 1 or k_dim < 256 or @rem(k_dim, 256) != 0) return false;
    return xq_m >= 1 and xq_m == xs_m;
}

/// Verbatim from `src/w8a8/hint8_moe_fused.zig:swigluQuantHint8`.
pub fn moeSwigluQuantOk(y1_sh: []const c_int, in_dt_ok: bool, fmt_valid: bool) bool {
    if (y1_sh.len != 2 or y1_sh[0] < 1 or y1_sh[1] < 64 or @rem(y1_sh[1], 2) != 0) return false;
    if (!in_dt_ok) return false;
    return fmt_valid;
}

/// Verbatim from `src/w8a8/hint8_moe_fused.zig:coopGemmStage1SwigluQuantB256Core`.
pub fn moeCoopStage1PreOk(total_pairs: c_int, max_tiles: c_int, inter: c_int, k_dim: c_int, bm_tile: c_int) bool {
    if (total_pairs < 1 or max_tiles < 1 or inter < 256 or @rem(inter, 256) != 0 or k_dim < 256 or @rem(k_dim, 256) != 0) {
        return false;
    }
    if (bm_tile != 32 and bm_tile != 64 and bm_tile != 128) return false;
    return true;
}

/// Verbatim from `src/hint4l/moe.zig:regDirectS1Dispatch`.
pub fn hint4lRegDirectS1Ok(
    total_pairs: c_int,
    grid_tiles: c_int,
    tile_bm: c_int,
    inter: c_int,
    k_dim: c_int,
    nsg: c_int,
    bn_sg: c_int,
    wq_sh: []const c_int,
    wm_sh: []const c_int,
    ws_sh: []const c_int,
    xq_sh: []const c_int,
    xs_sh: []const c_int,
    rmap_sh: []const c_int,
) bool {
    if (bn_sg <= 0 or @rem(bn_sg, 2) != 0 or nsg <= 0) return false;
    const inter_tg: c_int = nsg * @divExact(bn_sg, 2);
    if (total_pairs < 1 or grid_tiles < 1 or (tile_bm != 16 and tile_bm != 32) or
        inter < inter_tg or @rem(inter, inter_tg) != 0 or k_dim < 256 or @rem(k_dim, 256) != 0)
    {
        return false;
    }
    if (wq_sh.len != 3 or wq_sh[0] < 1 or wq_sh[1] != 2 * inter or wq_sh[2] != @divExact(k_dim, 2)) {
        return false;
    }
    const e_cnt = wq_sh[0];
    const kg = @divExact(k_dim, 256);
    if (wm_sh.len != 3 or wm_sh[0] != e_cnt or wm_sh[1] != 2 * inter or wm_sh[2] != kg) return false;
    if (ws_sh.len != 3 or ws_sh[0] != e_cnt or ws_sh[1] != 2 * inter or ws_sh[2] != kg) return false;
    if (xq_sh.len < 2 or xq_sh[xq_sh.len - 1] != k_dim) return false;
    if (xs_sh.len != 2 or xs_sh[0] != kg or xs_sh[1] < 1) return false;
    if (rmap_sh.len != 1 or rmap_sh[0] != total_pairs) return false;
    return true;
}

/// Verbatim from `src/hint4l/moe.zig:regDirectS2Dispatch`.
pub fn hint4lRegDirectS2Ok(
    total_pairs: c_int,
    grid_tiles: c_int,
    tile_bm: c_int,
    k_dim: c_int,
    inter: c_int,
    nsg: c_int,
    bn_sg: c_int,
    wq_sh: []const c_int,
    wm_sh: []const c_int,
    ws_sh: []const c_int,
    aq_sh: []const c_int,
    as_sh: []const c_int,
    sorted_pair_size: usize,
    scores_size: usize,
) bool {
    if (bn_sg <= 0 or nsg <= 0) return false;
    const bn_tg: c_int = nsg * bn_sg;
    if (total_pairs < 1 or grid_tiles < 1 or (tile_bm != 16 and tile_bm != 32) or
        inter < 256 or @rem(inter, 256) != 0 or k_dim < bn_tg or @rem(k_dim, bn_tg) != 0)
    {
        return false;
    }
    if (wq_sh.len != 3 or wq_sh[0] < 1 or wq_sh[1] != k_dim or wq_sh[2] != @divExact(inter, 2)) {
        return false;
    }
    const e_cnt = wq_sh[0];
    const kg_dn = @divExact(inter, 256);
    if (wm_sh.len != 3 or wm_sh[0] != e_cnt or wm_sh[1] != k_dim or wm_sh[2] != kg_dn) return false;
    if (ws_sh.len != 3 or ws_sh[0] != e_cnt or ws_sh[1] != k_dim or ws_sh[2] != kg_dn) return false;
    if (aq_sh.len != 2 or aq_sh[0] < total_pairs or aq_sh[1] != inter) return false;
    if (as_sh.len != 2 or as_sh[0] != kg_dn or as_sh[1] < total_pairs) return false;
    if (sorted_pair_size != @as(usize, @intCast(total_pairs))) return false;
    if (scores_size != @as(usize, @intCast(total_pairs))) return false;
    return true;
}

// ── 12..15. QSA (`src/attention/qsa.zig`) ───────────────────────────────────

/// Verbatim from `src/attention/qsa.zig:attnPrefillQkvPrep`.
pub fn qsaPrefillQkvPrepOk(
    hq: c_int,
    hk: c_int,
    seq_len: c_int,
    rope_dims: c_int,
    qs: []const c_int,
    ks: []const c_int,
    vs: []const c_int,
    q_norm_ndim: usize,
    q_norm_size: usize,
    k_norm_ndim: usize,
    k_norm_size: usize,
) bool {
    if (hq <= 0 or hk <= 0 or seq_len <= 0) return false;
    if (rope_dims < 0 or rope_dims > QSA_HEAD_DIM or @rem(rope_dims, 2) != 0) return false;
    if (qs.len != 3 or ks.len != 3 or vs.len != 3) return false;
    if (qs[0] != 1 or ks[0] != 1 or vs[0] != 1) return false;
    if (qs[1] != seq_len or ks[1] != seq_len or vs[1] != seq_len) return false;
    if (qs[2] < hq * 512 or ks[2] < hk * QSA_HEAD_DIM or vs[2] < hk * QSA_HEAD_DIM) return false;
    if (q_norm_ndim != 1 or q_norm_size != QSA_HEAD_DIM) return false;
    if (k_norm_ndim != 1 or k_norm_size != QSA_HEAD_DIM) return false;
    return true;
}

/// Verbatim from `src/attention/qsa.zig:qsaGatherSdpa` (`QSA_KERNEL 9` small-S path:
/// `seq_len <= 16` and `offset = kv - seq_len`).
pub fn qsaSmallSPartsShapeOk(
    qs: []const c_int,
    ks: []const c_int,
    vs: []const c_int,
    bs: []const c_int,
    kv: c_int,
    ratio: c_int,
) bool {
    if (qs.len != 4 or ks.len != 4 or vs.len != 4 or bs.len != 3) return false;
    if (qs[0] != 1 or ks[0] != 1 or vs[0] != 1 or bs[0] != 1) return false;
    if (qs[3] != QSA_HEAD_DIM or ks[3] != QSA_HEAD_DIM or vs[3] != QSA_HEAD_DIM) return false;
    if (ks[1] <= 0 or vs[1] != ks[1] or @rem(qs[1], ks[1]) != 0) return false;
    if (bs[1] != qs[2] or kv < 0 or kv > ks[2] or kv > vs[2] or ratio <= 0) return false;
    return true;
}

pub fn qsaSmallSPartsKernelOk(
    qs: []const c_int,
    ks: []const c_int,
    vs: []const c_int,
    bs: []const c_int,
    kv: c_int,
    ratio: c_int,
    offset: c_int,
) bool {
    if (!qsaSmallSPartsShapeOk(qs, ks, vs, bs, kv, ratio)) return false;
    const seq_len = qs[2];
    if (seq_len < 1 or seq_len > 16 or kv < 1) return false;
    if (bs[2] < 1) return false;
    if (offset != kv - seq_len) return false;
    return true;
}

/// Verbatim from `src/attention/qsa.zig:qsaGatherSdpaTree` (`QSA_KERNEL 16` split count computation).
pub fn qsaTreeDecodeRequiredNs(p0: c_int, ratio: c_int, seq_len: c_int, kb: c_int, nb_blk_limit: c_int, ch: c_int) c_int {
    const complete_nb: c_int = @divTrunc(p0, ratio);
    const extra_blks: c_int = if (nb_blk_limit > 0) @max(@as(c_int, 1), nb_blk_limit - complete_nb) else @divTrunc(seq_len + ratio - 1, ratio);
    const max_sel: c_int = @min(complete_nb + extra_blks, kb);
    const max_l: c_int = max_sel * ratio + ratio + 16;
    return @max(@as(c_int, 1), @divTrunc(max_l + ch - 1, ch));
}

/// Verbatim from `src/attention/qsa.zig:qsaGatherSdpaTree` shape checks.
pub fn qsaTreeDecodeShapeOk(
    qs: []const c_int,
    nks: []const c_int,
    nvs: []const c_int,
    bs: []const c_int,
    has_anc_mask: bool,
    ratio: c_int,
    p0: c_int,
) bool {
    if (qs.len != 4 or nks.len != 4 or nvs.len != 4 or bs.len != 3) return false;
    const hq = qs[1];
    const hkv = nks[1];
    const seq_len = qs[2];
    if (qs[0] != 1 or nks[0] != 1 or nvs[0] != 1 or bs[0] != 1) return false;
    if (qs[3] != QSA_HEAD_DIM or nks[3] != QSA_HEAD_DIM or nvs[3] != QSA_HEAD_DIM) return false;
    if (hkv <= 0 or nvs[1] != hkv or nvs[2] != nks[2] or @rem(hq, hkv) != 0) return false;
    if (has_anc_mask) {
        if (nks[2] < seq_len or nks[2] > 16) return false;
    } else if (nks[2] != seq_len) {
        return false;
    }
    if (bs[1] != seq_len or ratio <= 0 or p0 < 0) return false;
    return true;
}

/// Full v1 `QSA_KERNEL 16` tree-decode dispatch gate (`qsaGatherSdpaTree`: shape + `seq_len <= 16` +
/// `gqa <= 32` + split-count coverage and `ns <= QSA_DECODE_MAX_NS`).
/// When `ch_check` is non-null, also checks that the requested `ch` matches v1's chosen chunk size
/// (`32` for `seq_len == 1`, `64` for `seq_len in 2..16`).
pub fn qsaTreeDecodeKernelOk(
    qs: []const c_int,
    nks: []const c_int,
    nvs: []const c_int,
    bs: []const c_int,
    has_anc_mask: bool,
    ratio: c_int,
    p0: c_int,
    nb_blk_limit: c_int,
    ns_caller: c_int,
    ch_check: ?c_int,
) bool {
    if (!qsaTreeDecodeShapeOk(qs, nks, nvs, bs, has_anc_mask, ratio, p0)) return false;
    const hq = qs[1];
    const hkv = nks[1];
    const seq_len = qs[2];
    const kb = bs[2];
    const gqa = @divExact(hq, hkv);
    if (seq_len < 1 or seq_len > 16 or gqa > 32 or kb < 1) return false;
    const v1_ch: c_int = if (seq_len == 1) 32 else 64;
    if (ch_check) |ch| {
        if (ch != v1_ch) return false;
    }
    const req_ns = qsaTreeDecodeRequiredNs(p0, ratio, seq_len, kb, nb_blk_limit, v1_ch);
    if (req_ns > QSA_DECODE_MAX_NS) return false;
    if (ns_caller < req_ns or ns_caller > QSA_DECODE_MAX_NS) return false;
    return true;
}

/// Verbatim from `src/attention/qsa.zig:qsaDenseCausalSdpaPrefillI8`.
pub fn qsaDenseCausalNaxI8PairedOk(
    qs: []const c_int,
    ks: []const c_int,
    vs: []const c_int,
    q_s_size: usize,
    offset: c_int,
) bool {
    if (qs.len != 4 or ks.len != 4 or vs.len != 4) return false;
    if (qs[0] != 1 or ks[0] != 1 or vs[0] != 1) return false;
    if (qs[3] != QSA_HEAD_DIM or ks[3] != QSA_HEAD_DIM or vs[3] != QSA_HEAD_DIM) return false;
    const hq = qs[1];
    const hkv = ks[1];
    const seq_len = qs[2];
    const kv_len = ks[2];
    if (hkv <= 0 or vs[1] != hkv or vs[2] != kv_len or hq != 8 * hkv) return false;
    if (seq_len < 2 or kv_len <= 0 or offset < 0 or offset + seq_len > kv_len) return false;
    if (q_s_size != @as(usize, @intCast(hq * seq_len))) return false;
    return true;
}
