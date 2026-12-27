// SPDX-License-Identifier: Apache-2.0
//! Single-owner pure-Zig parameter derivation rules shared by BOTH v1 (`src/w8a8/hint8_{gemv,decode}.zig`)
//! and v2 (`groups/nax_int8/src/f5a_dispatch.zig`) so v2 derives exact v1 inner block sizes, FWHT sizes,
//! and Q4-G64 staging modes from tensor shapes/dtypes with zero caller-chosen drift.

const hint8_format = @import("hint8_format");

/// Derives v1's HINT8 GEMV inner block size `B_BLK` (`src/w8a8/hint8_gemv.zig:resolveRowBBlk`).
/// Returns `null` when `k` has no valid HINT8 format or `f.h` is not in `{64, 128, 256}`.
/// In row mode on 256-block weights with `M >= 4` and `K % 128 == 0`, switches `256 -> 128`
/// (8 lanes/row, 4 rows/SG) matching v1's reduction tree bit-for-bit.
pub fn resolveRowBBlk(m: u32, k: u32, is_row: bool) ?u32 {
    if (k < 64 or (k % 64) != 0) return null;
    const f = hint8_format.Format.hint8(k) orelse return null;
    if (f.h != 64 and f.h != 128 and f.h != 256) return null;
    const default_b: u32 = @intCast(f.h);
    if (!is_row) return default_b;
    if (m >= 4 and default_b == 256 and (k % 128) == 0) return 128;
    return default_b;
}

/// Derives v1's HINT8 format scale block width `f.b` (used for `ws` shape `[K / f.b, N]` in block mode)
/// and FWHT rotation width `f.h` (used by STEP 3 `gemvHint8Fused`, `src/w8a8/hint8_decode.zig:1207`).
pub const Hint8FormatDims = struct {
    h_blk: u32,
    scale_blk: u32,
    row_only_scale: bool,
};

pub fn resolveHint8FormatDims(k: u32) ?Hint8FormatDims {
    if (k < 64 or (k % 64) != 0) return null;
    const f = hint8_format.Format.hint8(k) orelse return null;
    if (f.h != 64 and f.h != 128 and f.h != 256) return null;
    return .{
        .h_blk = @intCast(f.h),
        .scale_blk = @intCast(f.b),
        .row_only_scale = (f.scale == .row),
    };
}

/// Derives v1's STEP 18 affine Q4-G64 GEMV staging mode (`src/w8a8/hint8_decode.zig:2416-2423`):
///   - `0`: unstaged (`x` is f32 or `M * K * 2 > 16384`)
///   - `1`: staged `x_tg` without `x_sum64` (`M * K * 2 <= 16384` and `x_bytes + sum_bytes > 16384`)
///   - `2`: staged `x_tg` + `x_sum64` (`x_bytes + sum_bytes <= 16384`)
pub fn resolveQ4G64Mode(m: u32, k: u32, x_is_f32: bool) u8 {
    const x_bytes: u64 = @as(u64, m) * @as(u64, k) * 2;
    const sum_bytes: u64 = @as(u64, m) * @as(u64, k / 64) * 4;
    if (x_is_f32 or x_bytes > 16384) return 0;
    if (x_bytes + sum_bytes <= 16384) return 2;
    return 1;
}

// =============================================================================
// F5b LM-Head Single-Owner Routing & Mode Rules (shared by v1 hint8_decode & v2 f5b_dispatch)
// =============================================================================

/// Served model/environment settings read by v1 (`src/w8a8/hint8_decode.zig`) and passed as one
/// config value to v2 (`groups/nax_int8/src/f5b_dispatch.zig`) so both derive identical tile,
/// route, and mode choices with zero caller-chosen drift.
pub const LmhSettings = struct {
    nax_available: bool = true,
    /// `TNX_H8_ARGMAX_M1_FAST` (0..3; applies only at M == 1).
    argmax_m1_fast: u8 = 0,
    /// `TNX_Q2_WIDE_NAX` (wide-M > 16 BN=128 NAX Pass 1).
    q2_wide_nax: bool = false,
    /// `TNX_Q2_WIDE_NAX_SMALLM` (0 = off, 1 = BN=64 at M=4..16, 2 = BN=128 at M=4..16).
    q2_wide_nax_smallm: u8 = 0,
    /// `TNX_Q2_WIDE_NAX_M128_BN64` (compact 9 KB SMEM BN=64 BM_CHUNK=128 NAX at M > 64).
    q2_wide_nax_m128_bn64: bool = false,
    /// `TNX_Q2_PASS2_GREEDY_K` (16 or 32; applies only to greedy Pass 2 without LSE/top-k).
    q2_pass2_greedy_k: u8 = 32,
};

/// Derived launch and tile plan for STEP 6 HINT8 block argmax (`hint8_decode.zig:1302-1325`).
pub const S6ArgmaxPlan = struct {
    b_blk: u32,
    fast_mode: u8,
    nsg: u32,
    rpt: u32,
    lpr: u32,
    bn: u32,
    tg_x: u32,
    num_tgs: u32,
};

pub fn resolveS6ArgmaxPlan(
    m: u32,
    k: u32,
    vocab: u32,
    is_row: bool,
    settings: LmhSettings,
) ?S6ArgmaxPlan {
    if (m == 0 or m > 16 or vocab == 0) return null;
    const b_blk = resolveRowBBlk(m, k, is_row) orelse return null;
    const fast_mode: u8 = if (m == 1 and settings.argmax_m1_fast >= 1 and settings.argmax_m1_fast <= 3)
        settings.argmax_m1_fast
    else
        0;
    const nsg: u32 = switch (fast_mode) {
        1, 3 => 4,
        else => 8,
    };
    const rpt: u32 = switch (fast_mode) {
        1, 2 => 2,
        else => 1,
    };
    const lpr: u32 = b_blk / 16;
    const bn: u32 = nsg * (32 / lpr) * rpt;
    const num_tgs: u32 = (vocab + bn - 1) / bn;
    return .{
        .b_blk = b_blk,
        .fast_mode = fast_mode,
        .nsg = nsg,
        .rpt = rpt,
        .lpr = lpr,
        .bn = bn,
        .tg_x = nsg * 32,
        .num_tgs = num_tgs,
    };
}

/// Caller-backed STEP 15 Q2-G64 Pass 1 routes (`hint8_decode.zig:1900-1962`).
pub const Q2Pass1Route = enum(u8) {
    /// `Q2_WIDE_NAX_SMALLM` (M=4..16, BN=64, BN_SG=16, 1x4 SG, 1 tile, `matmul2d(16,16,64)`).
    nax_smallm_bn64,
    /// `Q2_WIDE_NAX_M128_BN64` (M=65..1024, BN=64, BN_SG=32, 2x2 SG, 4 tiles, `matmul2d(16,32,64)`).
    nax_m128_bn64,
    /// `Q2_WIDE_NAX` (M=4..1024, BN=128, BN_SG=32, 1x4 SG, 4 tiles, `matmul2d(16,32,64)`).
    nax_bn128,
    /// `Q2_WIDE_GEMV` with `WIDE_REG_W=1` (M=17..128, BN=128, TM=8, K<=2048, top_k_p1<=8).
    simt_widereg,
    /// SIMT GEMV `TM=1` (M=1, BN=128, `SUM64_TG=(k<=2048)`).
    simt_tm1,
    /// SIMT GEMV / WideGemv `TM=8` (M=2..1024, BN=128, `SUM64_TG=(k<=2048)`).
    simt_tm8,
};

pub const Q2Pass1Plan = struct {
    route: Q2Pass1Route,
    bn: u32,
    num_tgs: u32,
    top_k_p1: u32,
    sum64_tg: bool,
    wide_reg_w: bool,
    uses_nax: bool,
    tg_x: u32,
};

pub fn resolveQ2Sum64Tg(k: u32) bool {
    return k <= 2048;
}

pub fn resolveQ2Pass1Plan(
    m: u32,
    k: u32,
    vocab: u32,
    top_k_p1_in: ?u32,
    settings: LmhSettings,
) ?Q2Pass1Plan {
    if (m == 0 or m > 1024 or k < 256 or (k % 256) != 0 or vocab == 0) return null;
    if (top_k_p1_in) |tk| {
        if (tk < 1 or tk > 32) return null;
    }
    const is_wide = (m > 16);
    const sum64_tg = resolveQ2Sum64Tg(k);
    const want_smallm_nax64 = (!is_wide) and (m >= 4) and (settings.q2_wide_nax_smallm == 1) and ((k % 64) == 0) and settings.nax_available;
    const want_m128_bn64 = (m > 64) and settings.q2_wide_nax_m128_bn64 and ((k % 64) == 0) and settings.nax_available;
    const bn_cand: u32 = if (want_smallm_nax64 or want_m128_bn64) 64 else 128;
    const num_tgs_cand: u32 = (vocab + bn_cand - 1) / bn_cand;
    const top_k_p1_cand: u32 = top_k_p1_in orelse if (num_tgs_cand >= 8) 4 else 32;
    const use_smallm_nax64 = want_smallm_nax64 and (top_k_p1_cand <= 16);
    const use_m128_bn64 = want_m128_bn64 and (top_k_p1_cand <= 16);
    const bn: u32 = if (use_smallm_nax64 or use_m128_bn64) 64 else 128;
    const num_tgs: u32 = (vocab + bn - 1) / bn;
    const top_k_p1: u32 = top_k_p1_in orelse if (num_tgs >= 8) 4 else 32;
    const use_wide_nax = ((is_wide and settings.q2_wide_nax) or ((!is_wide) and (m >= 4) and (settings.q2_wide_nax_smallm == 2))) and
        !use_m128_bn64 and !use_smallm_nax64 and ((k % 64) == 0) and (top_k_p1 <= 16) and settings.nax_available;
    const uses_nax = use_smallm_nax64 or use_m128_bn64 or use_wide_nax;
    const wide_reg_w = is_wide and !uses_nax and (m <= 128) and sum64_tg and (k <= 2048) and (top_k_p1 <= 8);
    const route: Q2Pass1Route = if (use_m128_bn64)
        .nax_m128_bn64
    else if (use_smallm_nax64)
        .nax_smallm_bn64
    else if (use_wide_nax)
        .nax_bn128
    else if (wide_reg_w)
        .simt_widereg
    else if (m == 1)
        .simt_tm1
    else
        .simt_tm8;
    return .{
        .route = route,
        .bn = bn,
        .num_tgs = num_tgs,
        .top_k_p1 = top_k_p1,
        .sum64_tg = sum64_tg,
        .wide_reg_w = wide_reg_w,
        .uses_nax = uses_nax,
        .tg_x = if (uses_nax) 128 else 256,
    };
}

/// Derives v1's STEP 17 Pass-2 candidate count (`16` or `32`; `hint8_decode.zig:2069`).
pub fn resolveQ2Pass2RerankK(need_lse: bool, return_topk: bool, settings: LmhSettings) u8 {
    const eff_return_topk = need_lse or return_topk;
    return if (!eff_return_topk and settings.q2_pass2_greedy_k == 16) 16 else 32;
}
