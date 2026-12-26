// SPDX-License-Identifier: Apache-2.0
//! Pure-Zig v1 Refusal Specification (`src/v1_refusal.zig`).
//!
//! Zero `sdk` / `mlx` dependencies so BOTH v1 wrappers (`src/`) AND host contract
//! parity tests (`tests/pkg_e_refusal_parity_test.zig`) execute the exact same
//! refusal logic over shape/dtype metadata without requiring `libmlx`.

const std = @import("std");
const bf64 = @import("w8a8_block_f64");

pub const max_k: i32 = 65536;
pub const max_m: i32 = 16;
pub const narrow_max_m: i32 = 64;
pub const narrow_b256f_max_m: i32 = 32;
pub const q2_max_m: i32 = 128;

pub const DType = enum {
    bfloat16,
    float16,
    float32,
    int8,
    uint8,
    int32,
    uint32,
    other,
};

pub const ArrayDesc = struct {
    shape: []const i32,
    dtype: DType,
};

pub const GemmKind = enum { bf16, int8 };

pub const GemmConfig = struct {
    mode: i32,
    fold: i32,
    fb: i32 = 256,
    wrow: bool = false,
    bm: i32,
    bn: i32,
    nsg: i32,
    bk: i32 = 64,
    swz: i32 = 0,
    two: bool = false,
    split: i32 = 1,
};

fn ceilDiv(a: i64, b: i64) i64 {
    return @divTrunc(a + b - 1, b);
}

pub fn gemmThreadgroups(cfg: GemmConfig, m: i32, n: i32, no_dead_tg: bool) i64 {
    const tm = ceilDiv(m, cfg.bm);
    const tn = ceilDiv(n, cfg.bn);
    if (no_dead_tg) return tm * tn;
    const g = @min(@as(i64, 1) << @intCast(cfg.swz), tm);
    if (cfg.two) {
        const gc = @min(@as(i64, 1) << @intCast(cfg.swz), tn);
        return ceilDiv(tm, g) * g * ceilDiv(tn, gc) * gc;
    }
    return ceilDiv(tm, g) * g * tn;
}

// =============================================================================
// Family 1: bf16_moe (`src/w8a8/bf16_moe.zig`)
// =============================================================================

pub fn refusalBf16MoeS1(x: ArrayDesc, w: ArrayDesc, inds: ArrayDesc, total_pairs: i32, inter: i32, k: i32, topk: i32) ?[]const u8 {
    if (total_pairs < 1 or inter < 1 or k < 256 or @rem(k, 256) != 0 or topk < 1) return "bad S1 dims";
    if (x.dtype != .bfloat16 or w.dtype != .bfloat16) return "x and w must be bf16";
    if (inds.dtype != .uint32 and inds.dtype != .int32) return "inds must be u32 or i32";
    return null;
}

pub fn refusalBf16MoeS2(
    act: ArrayDesc,
    w_dn: ArrayDesc,
    inds: ArrayDesc,
    scores: ArrayDesc,
    shared_opt: ?ArrayDesc,
    gate_opt: ?ArrayDesc,
    m_rows: i32,
    k_out: i32,
    inter: i32,
    topk: i32,
) ?[]const u8 {
    if (m_rows < 1 or topk < 1 or k_out < 1 or inter < 256 or @rem(inter, 256) != 0) return "bad S2 dims";
    if (act.dtype != .bfloat16 or w_dn.dtype != .bfloat16) return "act and w_dn must be bf16";
    if (inds.dtype != .uint32 and inds.dtype != .int32) return "inds must be u32 or i32";
    if (scores.dtype != .float32 and scores.dtype != .bfloat16 and scores.dtype != .float16) return "scores must be f32/bf16/f16";
    if ((shared_opt != null) != (gate_opt != null)) return "shared and gate must both be present or null";
    if (shared_opt) |sh| {
        const gt = gate_opt.?;
        if (sh.dtype != .bfloat16) return "shared must be bf16";
        if (gt.dtype != .float32 and gt.dtype != .bfloat16 and gt.dtype != .float16) return "gate must be f32/bf16/f16";
    }
    return null;
}

// =============================================================================
// Family 2: PLE (`src/qwen4/ple.zig`)
// =============================================================================

pub fn refusalPleGateNorm(m_rows: i32, hc: i32, hidden: i32) ?[]const u8 {
    if (m_rows < 1 or hc < 1 or hc > 8 or hidden < 256 or hidden > 4096 or @rem(hidden, 256) != 0) {
        return "bad PLE GateNorm dims";
    }
    return null;
}

pub fn refusalPleGateNormV2(m_rows: i32, hc: i32, hidden: i32, has_prev_out: bool, has_prev_inj: bool) ?[]const u8 {
    if (refusalPleGateNorm(m_rows, hc, hidden)) |why| return why;
    if (has_prev_out != has_prev_inj) return "prev_out and prev_inj must both be present or null";
    return null;
}

pub fn refusalPleDilatedConvOutOnly(
    batch: i32,
    seq_len: i32,
    c_tot: i32,
    k_size: i32,
    dilation: i32,
    row_map_opt: ?ArrayDesc,
    lane_modes_opt: ?ArrayDesc,
) ?[]const u8 {
    if (batch < 1 or seq_len < 1 or c_tot < 4 or @rem(c_tot, 4) != 0 or k_size < 1 or k_size > 8 or dilation < 1) {
        return "bad PLE C2 dims";
    }
    const prod = @as(i64, k_size - 1) * @as(i64, dilation);
    if (prod > std.math.maxInt(i32)) return "state_len overflows i32";
    if (lane_modes_opt != null and seq_len > 4) return "FORK_TREE requires seq_len <= 4";
    if (row_map_opt) |rm| {
        if (rm.shape.len != 1 or rm.shape[0] != batch or rm.dtype != .int32) return "row_map must be [batch] i32";
    }
    if (lane_modes_opt) |lm| {
        if (lm.shape.len != 1 or lm.shape[0] != batch or lm.dtype != .int32) return "lane_modes must be [batch] i32";
    }
    return null;
}

pub fn refusalPleDilatedConvV2(batch: i32, seq_len: i32, c_tot: i32, k_size: i32, dilation: i32) ?[]const u8 {
    if (batch < 1 or seq_len < 1 or c_tot < 4 or @rem(c_tot, 4) != 0 or k_size < 2 or k_size > 8 or dilation < 1) {
        return "bad PLE C4 dims";
    }
    const state_len = @as(i64, k_size - 1) * @as(i64, dilation);
    if (state_len > std.math.maxInt(i32)) return "state_len overflows i32";
    if (seq_len < state_len) return "seq_len must be >= state_len";
    return null;
}

pub fn refusalPleCommitBatch(
    prev_conv_opt: ?ArrayDesc,
    gvn_bat: ArrayDesc,
    path_lens: ArrayDesc,
    row_map_opt: ?ArrayDesc,
    state_cap: i32,
    state_len: i32,
    c_tot: i32,
) ?[]const u8 {
    if (state_cap < 1 or state_cap > 256 or state_len < 1 or state_len > 64 or c_tot < 4 or @rem(c_tot, 4) != 0) {
        return "bad PLE C6 dims";
    }
    if (gvn_bat.shape.len != 3 or gvn_bat.shape[0] < 1 or gvn_bat.shape[0] > state_cap or gvn_bat.shape[1] < 1 or gvn_bat.shape[2] != c_tot) {
        return "bad PLE C6 gvn shape";
    }
    if (gvn_bat.dtype != .bfloat16) return "gvn_bat must be bf16";
    const batch = gvn_bat.shape[0];
    if (row_map_opt == null and state_cap != batch) {
        return "without row_map, state_cap must equal batch";
    }
    if (prev_conv_opt) |pc| {
        if (pc.shape.len != 3 or pc.shape[0] != state_cap or pc.shape[1] != state_len or pc.shape[2] != c_tot or pc.dtype != .bfloat16) {
            return "prev_conv must be [state_cap, state_len, c_tot] bf16";
        }
    }
    if (path_lens.shape.len != 1 or path_lens.shape[0] != batch or path_lens.dtype != .int32) {
        return "path_lens must be [batch] i32";
    }
    if (row_map_opt) |rm| {
        if (rm.shape.len != 1 or rm.shape[0] != batch or rm.dtype != .int32) return "row_map must be [batch] i32";
    }
    return null;
}

// =============================================================================
// Family 3: Quant (`src/root.zig`, `src/w8a8/hint8_gemv.zig`)
// =============================================================================

pub fn refusalQuant(x: ArrayDesc, f: bf64.Format) ?[]const u8 {
    if (x.shape.len != 2 or x.shape[0] < 1) return "x must be [M, K] with M at least 1";
    if (x.shape[0] > @divTrunc(std.math.maxInt(i32), 256)) return "M is too large for the quantization grid";
    if (x.dtype != .bfloat16 and x.dtype != .float32) return "x must be bf16 or f32";
    if (x.shape[1] < 64 or @rem(x.shape[1], 64) != 0 or x.shape[1] > max_k) return "K must be a multiple of 64 from 64 to 65536";
    if (f.h > 256) return "the rotation must be at most 256";
    if (f.invalid(@intCast(x.shape[1]))) |why| return why;
    return null;
}

pub fn refusalQuantActSmallM(x: ArrayDesc) ?[]const u8 {
    if (x.shape.len != 2) return "x must be [M, K]";
    const m = x.shape[0];
    const k = x.shape[1];
    if (m < 1 or m > narrow_max_m) return "M must be 1 to 64";
    if (k < 256 or @rem(k, 256) != 0 or k > max_k) return "K must be a multiple of 256 from 256 to 65536";
    if (x.dtype != .bfloat16 and x.dtype != .float32) return "x must be bf16 or f32";
    return null;
}

pub fn refusalRotateHint8(x: ArrayDesc, h_blk: i32, out_dt: DType) ?[]const u8 {
    if (x.shape.len != 2) return "x must be [M, K]";
    if (x.shape[0] < 1) return "M must be at least 1";
    if (h_blk != 64 and h_blk != 128 and h_blk != 256) return "HINT8 block size must be 64, 128 or 256";
    if (x.shape[1] < h_blk or @rem(x.shape[1], h_blk) != 0 or x.shape[1] > max_k) return "K must be a multiple of h_blk up to 65536";
    if (x.dtype != .bfloat16 and x.dtype != .float16 and x.dtype != .float32) return "x must be bf16, f16 or f32";
    if (out_dt != .bfloat16 and out_dt != .float16 and out_dt != .float32) return "out_dt must be bf16, f16 or f32";
    return null;
}

// =============================================================================
// Family 4: Dense-Int8 (`src/root.zig`, `src/w8a8/hint8_gemv.zig`, `src/w8a8/hint8_decode.zig`)
// =============================================================================

pub fn refusalGemmMode01(
    kind: GemmKind,
    cfg: GemmConfig,
    x: ArrayDesc,
    w: ArrayDesc,
    xs: ?ArrayDesc,
    ws: ?ArrayDesc,
    out: DType,
    no_dead_tg: bool,
) ?[]const u8 {
    if (x.shape.len != 2 or w.shape.len != 2 or x.shape[1] != w.shape[1]) return "x and w must be [M, K] and [N, K]";
    const m = x.shape[0];
    const n = w.shape[0];
    const k = x.shape[1];
    if (m < 1 or n < 1) return "M and N must be at least 1";
    if (k < 64 or @rem(k, 64) != 0 or k > max_k) return "K must be a multiple of 64 from 64 to 65536";
    if (cfg.mode != 0 and cfg.mode != 1) return "the config's mode must be 0 or 1";
    if (cfg.fold != 0) return "a fold config goes through gemmI8Block";
    if (cfg.bm < 16 or cfg.bn < 16 or cfg.nsg < 1 or cfg.swz < 0 or cfg.swz > 8 or cfg.bk < 16 or cfg.split < 1 or cfg.split > 16) return "the config is out of range";
    if (@rem(k, cfg.split) != 0 or @rem(@divTrunc(k, cfg.split), 64) != 0) return "K / split must be a multiple of 64";
    if (cfg.mode == 1 and @rem(@divTrunc(k, cfg.split), cfg.bk) != 0) return "K / split must be a multiple of the config's slice depth";
    if (gemmThreadgroups(cfg, m, n, no_dead_tg) * cfg.split * cfg.nsg * 32 > std.math.maxInt(i32)) return "the grid is too large";
    if (@as(i64, m) * cfg.split > std.math.maxInt(i32)) return "M x split is too large";
    if (cfg.split > 1 and @as(i64, m) * n > std.math.maxInt(i32) - 256) return "M x N is too large for split-K";
    if (out != .bfloat16 and out != .float16 and out != .float32) return "the output must be bf16, f16 or f32";
    const want: DType = if (kind == .int8) .int8 else .bfloat16;
    if (x.dtype != want or w.dtype != want) return "x and w must be int8 (gemmI8) or bf16 (gemmBf16)";
    if (kind == .int8) {
        const a = xs orelse return "gemmI8 needs xs and ws";
        const b = ws orelse return "gemmI8 needs xs and ws";
        if (a.shape.len != 1 or a.shape[0] != m or b.shape.len != 1 or b.shape[0] != n) return "xs must be [M] and ws [N]";
        if (a.dtype != .float32 or b.dtype != .float32) return "xs and ws must be f32";
    }
    return null;
}

pub const FinalDnDesc = struct {
    y_acc: ArrayDesc,
    ht_key: ArrayDesc,
    ht_val: ArrayDesc,
    ovf_bloom: ArrayDesc,
    ht_stat: ArrayDesc,
    gate: ArrayDesc,
};

/// Single-owner v1 refusal for `gemmI8Block` including the optional `final_dn` DET5 check
/// (moved verbatim from `src/root.zig:557-571` with zero behavioral change).
pub fn refusalBlockWithFinalDn(
    cfg: GemmConfig,
    x: ArrayDesc,
    w: ArrayDesc,
    xs: ArrayDesc,
    ws: ArrayDesc,
    out: DType,
    no_dead_tg: bool,
    final_opt: ?FinalDnDesc,
) ?[]const u8 {
    if (x.shape.len != 2 or w.shape.len != 2 or x.shape[1] != w.shape[1]) return "x and w must be [M, K] and [N, K]";
    const m = x.shape[0];
    const n = w.shape[0];
    const k = x.shape[1];
    if (m < 1 or n < 1) return "M and N must be at least 1";
    if (k < 64 or @rem(k, 64) != 0 or k > max_k) return "K must be a multiple of 64 from 64 to 65536";
    if (x.dtype != .int8 or w.dtype != .int8) return "x and w must be int8";
    if (out != .bfloat16 and out != .float16 and out != .float32) return "the output must be bf16, f16 or f32";
    if (cfg.mode != 2 and cfg.mode != 3) return "a fold config's mode must be 2 (layout C) or 3 (layout S)";
    if (cfg.fold != 1) return "the fold must be 1 (B or B/R)";
    if (cfg.fb != 32 and cfg.fb != 64 and cfg.fb != 128 and cfg.fb != 256) return "the K-block must be 32, 64, 128 or 256";
    if (cfg.split < 1 or cfg.split > 16) return "the split must be 1 to 16";
    if (@rem(k, cfg.split) != 0 or @rem(@divTrunc(k, cfg.split), cfg.fb) != 0) return "K / split must be a multiple of the K-block";
    if (cfg.mode == 3) {
        if (cfg.bm != 64 or cfg.bn != 128 or cfg.nsg != 8 or cfg.split != 1 or cfg.two) return "layout S is one 64 x 128 tile of 8 SIMD groups, no split";
        if (@rem(n, 64) != 0) return "layout S needs N a multiple of 64";
        if (ceilDiv(m, 64) > std.math.maxInt(i32) or ceilDiv(n, 128) * 256 > std.math.maxInt(i32)) return "the grid is too large";
    } else {
        if (cfg.bm < 16 or cfg.bn < 16 or cfg.nsg < 1 or cfg.swz < 0 or cfg.swz > 8 or cfg.split < 1 or cfg.split > 16) return "the config is out of range";
        if (@rem(cfg.bm * cfg.bn, 32 * cfg.nsg) != 0) return "the tile must split evenly over the threads";
        const cap = @divTrunc(cfg.bm * cfg.bn, 32 * cfg.nsg);
        if (cap > 64) return "too many sums a thread for the fold (64 at most)";
        if (gemmThreadgroups(cfg, m, n, no_dead_tg) * cfg.split * cfg.nsg * 32 > std.math.maxInt(i32)) return "the grid is too large";
        if (@as(i64, m) * cfg.split > std.math.maxInt(i32)) return "M x split is too large";
        if (cfg.split > 1 and @as(i64, m) * n > std.math.maxInt(i32) - 256) return "M x N is too large for split-K";
    }
    const nb = @divExact(k, cfg.fb);
    if (xs.dtype != .float32 or ws.dtype != .float32) return "B's scales must be f32";
    if (xs.shape.len != 2 or xs.shape[0] != nb or xs.shape[1] != m) return "B's xs must be [K / fb, M]";
    if (cfg.wrow) {
        if (ws.shape.len != 1 or ws.shape[0] != n) return "B/R's ws must be [N]";
    } else if (ws.shape.len != 2 or ws.shape[0] != nb or ws.shape[1] != n) return "B's ws must be [K / fb, N]";

    if (final_opt) |f| {
        if (cfg.mode != 2 or cfg.split != 1 or cfg.wrow or cfg.fb != 256 or out != .bfloat16 or
            k != 512 or n != 2048 or m > 1048576)
        {
            return "final_dn requires mode=2, split=1, !wrow, fb=256, bf16, K=512, N=2048, M<=1048576";
        }
        if (f.y_acc.dtype != .int32 or f.y_acc.shape.len != 2 or f.y_acc.shape[0] != m or f.y_acc.shape[1] != n) return "dn_acc must be [M, N] i32";
        if (f.ht_key.dtype != .uint32 or f.ht_key.shape.len != 1 or f.ht_key.shape[0] != 524288) return "dn_keys must be [524288] u32";
        if (f.ht_val.dtype != .int32 or f.ht_val.shape.len != 1 or f.ht_val.shape[0] != 524288) return "dn_vals must be [524288] i32";
        if (f.ovf_bloom.dtype != .uint32 or f.ovf_bloom.shape.len != 1 or f.ovf_bloom.shape[0] != 4096) return "dn_bloom must be [4096] u32";
        if (f.ht_stat.dtype != .uint32 or f.ht_stat.shape.len != 1 or f.ht_stat.shape[0] != 1) return "dn_stat must be [1] u32";
        if (f.gate.dtype != .bfloat16 or f.gate.shape.len != 1 or f.gate.shape[0] != m) return "dn_gate must be [M] bf16";
    }
    return null;
}

pub fn selectNarrowBm(m: i32) i32 {
    if (m <= 16) return 16;
    if (m <= 32) return 32;
    return 64;
}

pub fn refusalGemmI8NarrowWithOpts(xq: ArrayDesc, xs: ArrayDesc, wq: ArrayDesc, ws: ArrayDesc, out: DType, bn: i32, nsg: i32) ?[]const u8 {
    if (bn != 32 and bn != 64 and bn != 128) return "BN must be 32, 64, or 128";
    if (nsg != 2 and nsg != 4) return "NSG must be 2 or 4";
    if (xq.shape.len != 2 or wq.shape.len != 2 or xq.shape[1] != wq.shape[1]) return "xq and wq must be [M, K] and [N, K]";
    const m = xq.shape[0];
    const n = wq.shape[0];
    const k = xq.shape[1];
    if (m < 1 or m > narrow_max_m) return "M must be 1 to 64";
    const bm = selectNarrowBm(m);
    if (bn == 128 and nsg > 2 and bm == 16) return "BN=128 requires NSG == 2";
    if (bm == 16) {
        if (n < bn or @rem(n, bn) != 0) return "N must be a positive multiple of BN";
    } else {
        if (n < bn or (@rem(n, bn) != 0 and (bn != 128 or @rem(n, 64) != 0))) {
            return "N must be a positive multiple of BN (or 64 when BN=128 and M>16)";
        }
    }
    if (k < 256 or @rem(k, 256) != 0 or k > max_k) return "K must be a multiple of 256 from 256 to 65536";
    if (xq.dtype != .int8 or wq.dtype != .int8) return "xq and wq must be int8";
    if (xs.dtype != .float32 or ws.dtype != .float32) return "xs and ws must be f32";
    if (xs.shape.len != ws.shape.len) return "xs and ws must both be 1D (RF) or 2D (B256F)";
    if (xs.shape.len == 1) {
        if (xs.shape[0] != m or ws.shape[0] != n) return "RF scales must be xs [M] and ws [N]";
    } else if (xs.shape.len == 2) {
        const nb = @divExact(k, 256);
        if (xs.shape[0] != m or xs.shape[1] != nb or ws.shape[0] != n or ws.shape[1] != nb) return "B256F scales must be xs [M, K/256] and ws [N, K/256]";
    } else {
        return "xs and ws must be [M]/[N] or [M, K/256]/[N, K/256]";
    }
    if (out != .bfloat16 and out != .float16 and out != .float32) return "the output must be bf16, f16 or f32";
    const eff_nsg: i32 = if (bm == 64 and bn == 128) 4 else nsg;
    const tm: i64 = @divTrunc(m + bm - 1, bm);
    const tn: i64 = if (bm == 16) @divExact(n, bn) else @divTrunc(@as(i64, n) + bn - 1, bn);
    if (tm * tn * @as(i64, eff_nsg) * 32 > std.math.maxInt(i32)) return "the grid is too large";
    return null;
}

pub fn refusalGemmI8NarrowMulti3WithOpts(
    xq0: ArrayDesc,
    xs0: ArrayDesc,
    xq1: ArrayDesc,
    xs1: ArrayDesc,
    xq2: ArrayDesc,
    xs2: ArrayDesc,
    wq: ArrayDesc,
    ws: ArrayDesc,
    n0: i32,
    n01: i32,
    out: DType,
    bn: i32,
    nsg: i32,
) ?[]const u8 {
    if (refusalGemmI8NarrowWithOpts(xq0, xs0, wq, ws, out, bn, nsg)) |why| return why;
    for ([_]ArrayDesc{ xq1, xq2 }) |xq_i| {
        if (xq_i.dtype != .int8) return "xq1/xq2 must be int8";
        if (!std.mem.eql(i32, xq0.shape, xq_i.shape)) return "xq0/xq1/xq2 must have identical shape";
    }
    for ([_]ArrayDesc{ xs1, xs2 }) |xs_i| {
        if (xs_i.dtype != .float32) return "xs1/xs2 must be f32";
        if (!std.mem.eql(i32, xs0.shape, xs_i.shape)) return "xs0/xs1/xs2 must have identical shape";
    }
    const n = wq.shape[0];
    if (n0 <= 0 or n01 <= n0 or n01 >= n) return "multi3 split points must satisfy 0 < n0 < n01 < N";
    if (@rem(n0, bn) != 0 or @rem(n01, bn) != 0) return "multi3 split points n0 and n01 must be multiples of BN";
    return null;
}

pub fn refusalGemmI8NarrowB256F(
    xq: ArrayDesc,
    xs: ArrayDesc,
    wq: ArrayDesc,
    ws: ArrayDesc,
    out: DType,
    bn: i32,
    nsg: i32,
    xs_blk_major: bool,
) ?[]const u8 {
    if (bn != 32 and bn != 64) return "BN must be 32 or 64";
    if (nsg != 2 and nsg != 4) return "NSG must be 2 or 4";
    if (xq.shape.len != 2 or wq.shape.len != 2 or xq.shape[1] != wq.shape[1]) return "xq and wq must be [M, K] and [N, K]";
    const m = xq.shape[0];
    const n = wq.shape[0];
    const k = xq.shape[1];
    if (m < 1 or m > narrow_b256f_max_m) return "M must be 1 to 32";
    if (n < bn or @rem(n, bn) != 0) return "N must be a positive multiple of BN";
    if (k < 256 or @rem(k, 256) != 0 or k > max_k) return "K must be a multiple of 256 from 256 to 65536";
    if (xq.dtype != .int8 or wq.dtype != .int8) return "xq and wq must be int8";
    if (xs.dtype != .float32 or ws.dtype != .float32) return "xs and ws must be f32";
    const nb = @divExact(k, 256);
    if (xs_blk_major) {
        if (xs.shape.len != 2 or xs.shape[0] != nb or xs.shape[1] != m) return "xs must be [K/256, M]";
    } else {
        if (xs.shape.len != 2 or xs.shape[0] != m or xs.shape[1] != nb) return "xs must be [M, K/256]";
    }
    if (ws.shape.len != 2 or ws.shape[0] != nb or ws.shape[1] != n) return "ws must be [K/256, N]";
    if (out != .bfloat16 and out != .float16 and out != .float32) return "the output must be bf16, f16 or f32";
    const tm: i64 = @divTrunc(m + 15, 16);
    const tn: i64 = @divExact(n, bn);
    if (tm * tn * @as(i64, nsg) * 32 > std.math.maxInt(i32)) return "the grid is too large";
    return null;
}

pub fn refusalGemmI8NarrowFused(x: ArrayDesc, wq: ArrayDesc, ws: ArrayDesc, out: DType) ?[]const u8 {
    if (x.shape.len != 2 or wq.shape.len != 2 or x.shape[1] != wq.shape[1]) return "x and wq must be [M, K] and [N, K]";
    const m = x.shape[0];
    const n = wq.shape[0];
    const k = x.shape[1];
    if (m < 1 or m > max_m) return "M must be 1 to 16";
    if (n < 64 or @rem(n, 64) != 0) return "N must be a positive multiple of 64";
    if (k < 256 or @rem(k, 256) != 0 or k > max_k) return "K must be a multiple of 256 from 256 to 65536";
    if (x.dtype != .bfloat16 and x.dtype != .float16 and x.dtype != .float32) return "x must be bf16, f16 or f32";
    if (wq.dtype != .int8) return "wq must be int8";
    if (ws.dtype != .float32 or ws.shape.len != 1 or ws.shape[0] != n) return "ws must be [N] f32";
    if (out != .bfloat16 and out != .float16 and out != .float32) return "the output must be bf16, f16 or f32";
    const tn: i64 = @divExact(n, 64);
    if (tn * 4 * 32 > std.math.maxInt(i32)) return "the grid is too large";
    return null;
}

// =============================================================================
// Family 5: NAX-Int8 (`src/w8a8/hint8_gemv.zig`, `src/w8a8/hint8_decode.zig`)
// =============================================================================

fn refusalHint8GemvCommon(xs: []const i32, wq: ArrayDesc, ws: ArrayDesc, out: DType) ?[]const u8 {
    if (xs.len != 2 or wq.shape.len != 2 or xs[1] != wq.shape[1]) return "x and wq must be [M, K] and [N, K]";
    const m = xs[0];
    const n = wq.shape[0];
    const k = xs[1];
    if (m < 1 or m > max_m) return "M must be 1 to 16";
    if (n < 1) return "N must be at least 1";
    if (k < 64 or @rem(k, 64) != 0 or k > max_k) return "K must be a multiple of 64 from 64 to 65536";
    const f = bf64.Format.hint8(@intCast(k)) orelse return "K has no HINT8 format";
    if (f.h != 64 and f.h != 128 and f.h != 256) return "HINT8 block size must be 64, 128 or 256";
    if (wq.dtype != .int8) return "wq must be int8";
    if (ws.dtype != .float32) return "ws must be f32";
    const is_row_ws = (ws.shape.len == 1 and ws.shape[0] == n);
    if (!is_row_ws) {
        switch (f.scale) {
            .row => return "ws must be [N] when K <= 256",
            .block => {
                const nb = @divExact(k, @as(i32, @intCast(f.b)));
                if (ws.shape.len != 2 or ws.shape[0] != nb or ws.shape[1] != n) return "ws must be [N] or [K / B, N]";
            },
        }
    }
    if (out != .bfloat16 and out != .float16 and out != .float32) return "the output must be bf16, f16 or f32";
    if (@divTrunc(@as(i64, n) + 7, 8) * 128 > std.math.maxInt(i32)) return "the grid is too large";
    return null;
}

pub fn refusalRotateX(x: ArrayDesc) ?[]const u8 {
    if (x.shape.len != 2) return "x must be [M, K]";
    const m = x.shape[0];
    const k = x.shape[1];
    if (m < 1 or m > max_m) return "M must be 1 to 16";
    if (k < 64 or @rem(k, 64) != 0 or k > max_k) return "K must be a multiple of 64 from 64 to 65536";
    const f = bf64.Format.hint8(@intCast(k)) orelse return "K has no HINT8 format";
    if (f.h != 64 and f.h != 128 and f.h != 256) return "HINT8 block size must be 64, 128 or 256";
    if (x.dtype != .bfloat16 and x.dtype != .float32) return "x must be bf16 or f32";
    return null;
}

pub fn refusalHint8Gemv(x: ArrayDesc, wq: ArrayDesc, ws: ArrayDesc, out: DType) ?[]const u8 {
    if (refusalRotateX(x)) |why| {
        if (x.shape.len != 2 or wq.shape.len != 2 or x.shape[1] != wq.shape[1]) return "x and wq must be [M, K] and [N, K]";
        return why;
    }
    return refusalHint8GemvCommon(x.shape, wq, ws, out);
}

pub fn refusalGemvPreRotated(x_rot: ArrayDesc, wq: ArrayDesc, ws: ArrayDesc, out: DType) ?[]const u8 {
    if (x_rot.dtype != .bfloat16 and x_rot.dtype != .float32) return "x_rot must be bf16 or f32";
    return refusalHint8GemvCommon(x_rot.shape, wq, ws, out);
}

pub fn refusalGemvPreRotatedNsg(x_rot: ArrayDesc, wq: ArrayDesc, ws: ArrayDesc, out: DType, nsg: i32) ?[]const u8 {
    if (nsg != 2 and nsg != 4) return "NSG must be 2 or 4";
    return refusalGemvPreRotated(x_rot, wq, ws, out);
}

pub fn refusalGemvPreRotatedMulti3(
    x0: ArrayDesc,
    x1: ArrayDesc,
    x2: ArrayDesc,
    wq: ArrayDesc,
    ws: ArrayDesc,
    n0: i32,
    n01: i32,
    out: DType,
) ?[]const u8 {
    if (refusalGemvPreRotated(x0, wq, ws, out)) |why| return why;
    if (x1.shape.len != 2 or x2.shape.len != 2 or !std.mem.eql(i32, x0.shape, x1.shape) or !std.mem.eql(i32, x0.shape, x2.shape)) {
        return "x0, x1, x2 shapes must match [M, K]";
    }
    if (x1.dtype != x0.dtype or x2.dtype != x0.dtype) return "x0, x1, x2 dtypes must match";
    const n_tot = wq.shape[0];
    if (n0 < 0 or n01 < n0 or n01 > n_tot) return "invalid N0 / N01 split";
    return null;
}

pub fn refusalGemvPreRotatedMulti3Nsg(
    x0: ArrayDesc,
    x1: ArrayDesc,
    x2: ArrayDesc,
    wq: ArrayDesc,
    ws: ArrayDesc,
    n0: i32,
    n01: i32,
    out: DType,
    nsg: i32,
) ?[]const u8 {
    if (nsg != 2 and nsg != 4) return "NSG must be 2 or 4";
    return refusalGemvPreRotatedMulti3(x0, x1, x2, wq, ws, n0, n01, out);
}

pub fn refusalGemvI8B256SmallM(xq: ArrayDesc, xs: ArrayDesc, wq: ArrayDesc, ws: ArrayDesc, out: DType, nsg: i32) ?[]const u8 {
    if (nsg != 2 and nsg != 4) return "NSG must be 2 or 4";
    if (xq.shape.len != 2 or wq.shape.len != 2 or xq.shape[1] != wq.shape[1]) return "xq and wq must be [M, K] and [N, K]";
    const m = xq.shape[0];
    const n = wq.shape[0];
    const k = xq.shape[1];
    if (m < 1 or m > max_m) return "M must be 1 to 16";
    if (n < 1) return "N must be at least 1";
    if (k < 256 or @rem(k, 256) != 0 or k > max_k) return "K must be a multiple of 256 from 256 to 65536";
    if (xq.dtype != .int8 or wq.dtype != .int8) return "xq and wq must be int8";
    if (xs.dtype != .float32 or ws.dtype != .float32) return "xs and ws must be f32";
    const nb = @divExact(k, 256);
    if (xs.shape.len != 2 or xs.shape[0] != m or xs.shape[1] != nb) return "xs must be [M, K/256]";
    if (ws.shape.len != 2 or ws.shape[0] != nb or ws.shape[1] != n) return "ws must be [K/256, N]";
    if (out != .bfloat16 and out != .float16 and out != .float32) return "the output must be bf16, f16 or f32";
    return null;
}

pub fn refusalSwigluRotS11(x_gu: ArrayDesc, wq: ArrayDesc, ws: ArrayDesc, out: DType) ?[]const u8 {
    if (x_gu.shape.len != 2 or wq.shape.len != 2 or ws.shape.len != 2) return "inputs must be 2D";
    const m = x_gu.shape[0];
    const k_gu = x_gu.shape[1];
    const n = wq.shape[0];
    const k = wq.shape[1];
    if (m < 1 or m > 4 or n < 1 or k != 512 or k_gu != 1024) return "bad STEP 11 dims";
    if (ws.shape[0] != 2 or ws.shape[1] != n) return "ws must be [2, N]";
    if (x_gu.dtype != .bfloat16 and x_gu.dtype != .float16 and x_gu.dtype != .float32) return "x_gu must be float";
    if (wq.dtype != .int8 or ws.dtype != .float32) return "wq int8, ws f32";
    if (out != .bfloat16 and out != .float16 and out != .float32) return "out must be float";
    return null;
}

pub fn refusalQ4G64PreRotated(x_rot: ArrayDesc, w: ArrayDesc, scales: ArrayDesc, biases: ArrayDesc, out_dt: DType) ?[]const u8 {
    if (x_rot.shape.len != 2 or w.shape.len != 2 or scales.shape.len != 2 or biases.shape.len != 2) return "inputs must be 2D";
    const m = x_rot.shape[0];
    const k = x_rot.shape[1];
    const n = w.shape[0];
    if (m < 1 or m > max_m) return "M must be 1 to 16";
    if (n < 1) return "N must be at least 1";
    if (k < 256 or @rem(k, 256) != 0 or k > max_k) return "K must be a multiple of 256 from 256 to 65536";
    if (w.shape[1] != @divExact(k, 8)) return "w must be [N, K/8]";
    const ng64 = @divExact(k, 64);
    if (scales.shape[0] != n or scales.shape[1] != ng64 or biases.shape[0] != n or biases.shape[1] != ng64) return "scales/biases must be [N, K/64]";
    if (x_rot.dtype != .bfloat16 and x_rot.dtype != .float16 and x_rot.dtype != .float32) return "x_rot must be float";
    if (w.dtype != .uint32) return "w must be uint32";
    if ((scales.dtype != .bfloat16 and scales.dtype != .float16 and scales.dtype != .float32) or
        (biases.dtype != .bfloat16 and biases.dtype != .float16 and biases.dtype != .float32))
    {
        return "scales and biases must be float";
    }
    if (out_dt != .bfloat16 and out_dt != .float16 and out_dt != .float32) return "out_dt must be float";
    if (@divTrunc(@as(i64, n) + 15, 16) * 128 > std.math.maxInt(i32)) return "grid is too large";
    return null;
}

/// Exact v1 STEP 15 Pass 1 base refusal (`src/w8a8/hint8_decode.zig:1866-1878`).
pub fn refusalLmhS15Pass1Base(
    x: ArrayDesc,
    q2_w: ArrayDesc,
    q2_s: ArrayDesc,
    q2_b: ArrayDesc,
    out_dt: DType,
    vocab: i32,
    top_k_p1_in: ?i32,
    stage_x: u8,
    sum64_tg: bool,
) ?[]const u8 {
    if (x.shape.len != 2 or q2_w.shape.len != 2 or q2_s.shape.len != 2 or q2_b.shape.len != 2) return "inputs must be 2D";
    const m = x.shape[0];
    const k = x.shape[1];
    if (m < 1 or m > q2_max_m or k < 256 or @rem(k, 256) != 0) return "M must be 1..128 and K >= 256 multiple of 256";
    if (stage_x > 2 or (stage_x == 1 and (m > 7 or k > 2048)) or (stage_x == 2 and (m > 8 or k > 2048))) return "bad stage_x dims";
    if (sum64_tg and k > 2048) return "sum64_tg requires K <= 2048";
    if (q2_w.shape[1] != @divExact(k, 4) or q2_s.shape[0] != q2_w.shape[0] or q2_s.shape[1] != @divExact(k, 64) or
        q2_b.shape[0] != q2_w.shape[0] or q2_b.shape[1] != @divExact(k, 64))
    {
        return "bad q2 weight/scale/bias shapes";
    }
    if (vocab < 1 or vocab > q2_w.shape[0]) return "vocab must be 1..N";
    if (top_k_p1_in) |tk| {
        if (tk < 1 or tk > 32) return "top_k_p1 must be 1..32";
    }
    if (q2_w.dtype != .uint8 or q2_s.dtype != .float16 or q2_b.dtype != .float16) return "bad q2 dtypes";
    if (out_dt != .bfloat16 and out_dt != .float16 and out_dt != .float32) return "out_dt must be float";
    return null;
}

/// Exact v1 STEP 15 NAX Pass 1 refusal (`top_k_p1 <= 16` per `uses_nax_p1` guard in `src/w8a8/hint8_decode.zig`).
pub fn refusalLmhS15Pass1(
    x: ArrayDesc,
    q2_w: ArrayDesc,
    q2_s: ArrayDesc,
    q2_b: ArrayDesc,
    out_dt: DType,
    vocab: i32,
    top_k_p1: i32,
) ?[]const u8 {
    if (refusalLmhS15Pass1Base(x, q2_w, q2_s, q2_b, out_dt, vocab, top_k_p1, 0, false)) |why| return why;
    if (top_k_p1 > 16) return "NAX Pass 1 top_k_p1 must be 1..16";
    return null;
}
