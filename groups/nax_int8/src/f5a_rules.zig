// SPDX-License-Identifier: Apache-2.0
//! Single-owner pure-Zig parameter, route, and shipped-env derivation rules shared by BOTH
//! v1 (`src/w8a8/hint8_{gemv,decode}.zig`) and v2 (`groups/nax_int8/src/f5{a,b}_dispatch.zig`)
//! so v2 public specs carry only tensors and model-level sizes with zero caller-chosen tile,
//! route, or mode drift.

const std = @import("std");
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
// F5a STEP 2 & Multi3 Single-Owner Fast-Mode, NSG, and RPT Rules
// =============================================================================

var g_gemv_fast_env: std.atomic.Value(i8) = .init(-1);
var g_lmh_env_cache: std.atomic.Value(u32) = .init(0);

/// Test-only helper to clear cached process-wide env flags after mutating env vars in unit tests.
pub fn resetEnvCacheForTest() void {
    g_gemv_fast_env.store(-1, .release);
    g_lmh_env_cache.store(0, .release);
}

/// Reads `TNX_H8_GEMV_FAST` (`0..5`, default `0`; shipped Qwen4 envs set `4`) once and caches
/// the parsed value in an atomic (matching v1 `hint8_gemv.zig` zero-`getenv` per-encode path).
pub fn loadGemvFastEnv() u8 {
    const cached = g_gemv_fast_env.load(.acquire);
    if (cached >= 0) return @intCast(cached);
    const val: u8 = blk: {
        const raw = std.c.getenv("TNX_H8_GEMV_FAST") orelse break :blk 0;
        const parsed = std.fmt.parseInt(u8, std.mem.sliceTo(raw, 0), 10) catch 0;
        break :blk if (parsed >= 1 and parsed <= 5) parsed else 0;
    };
    g_gemv_fast_env.store(@intCast(val), .release);
    return val;
}

/// Single-owner HINT8 GEMV fast-mode resolver shared by v1 (`src/w8a8/hint8_gemv.zig`,
/// `src/w8a8/hint8_decode.zig`) and v2 (`groups/nax_int8/src/f5a_dispatch.zig`).
///   - `raw_mode == 0`: plain
///   - `raw_mode == 1`: `RPT=2, NSG=4`
///   - `raw_mode == 2`: `RPT=2, NSG=8`
///   - `raw_mode == 3`: `PAIR=1, NSG=4`
///   - `raw_mode == 4`: auto (`N >= 65536 && M <= 6 -> 1`, `M == 1 && N < 65536 -> 3`, else `0`; env-scoped to `1<=M<=8, N>=2048, K>=2048`)
///   - `raw_mode == 5`: auto-SMEM_X (`N >= 65536 -> (M<=6 ? 1 : 0)`, `2<=M<=8 && N>=512 && K>=512 && K%256==0 -> 5`, `M==1 -> 3`, else `0`)
pub fn resolveGemvFastMode(raw_mode: u8, m: u32, n: u32, k: u32, from_env: bool) u8 {
    if (raw_mode == 0) return 0;
    if (raw_mode == 5) {
        if (n >= 65536) {
            if (from_env and k < 2048) return 0;
            return if (m <= 6) 1 else 0;
        }
        if (m >= 2 and m <= 8 and n >= 512 and k >= 512 and (k % 256) == 0) return 5;
        if (from_env and (n < 2048 or k < 2048)) return 0;
        if (m == 1) return 3;
        return 0;
    }
    if (from_env and (m < 1 or m > 8 or n < 2048 or k < 2048)) return 0;
    if (raw_mode != 4) return raw_mode;
    if (n >= 65536 and m <= 6) return 1;
    if (m == 1 and n < 65536) return 3;
    return 0;
}

/// Complete derived launch plan for HINT8 STEP 2 GEMV (`nsg`, `rpt`, `smem_x`, `kernel_fast_mode`).
pub const GemvStep2Plan = struct {
    /// Resolved v1 fast mode (`0=plain, 1=RPT2/NSG4, 2=RPT2/NSG8, 3=PAIR1/NSG4, 5=SMEM_X`).
    v1_fast_mode: u8,
    /// Metal FC 211 encoding for `Hint8F5aGemvCore` (`0=plain, 1=RPT2, 2=PAIR1`).
    kernel_fast_mode: u8,
    /// Effective threadgroup simdgroup count (`2`, `4`, or `8`).
    nsg: u32,
    /// Output rows per lane (`1` or `2`).
    rpt: u32,
    /// True iff `GEMV_SMEM_X` table is selected (`v1_fast_mode == 5 && m <= 8 && bf16 -> f32`).
    smem_x: bool,
};

/// Derives STEP 2 `nsg`, `rpt`, `smem_x`, and `kernel_fast_mode` from `(m, n, k, dtypes, raw_fast_mode, from_env, base_nsg)`.
/// Returns `null` if `base_nsg` is not in `{2, 4}` (matching v1 `refusalGemvPreRotatedNsg`, which refuses `nsg == 8`)
/// or `raw_fast_mode > 5`.
pub fn resolveGemvStep2Plan(
    m: u32,
    n: u32,
    k: u32,
    x_is_bf16: bool,
    out_is_f32: bool,
    raw_fast_mode: u8,
    from_env: bool,
    base_nsg: u32,
) ?GemvStep2Plan {
    if (base_nsg != 2 and base_nsg != 4) return null;
    if (raw_fast_mode > 5) return null;
    const fm = resolveGemvFastMode(raw_fast_mode, m, n, k, from_env);
    const smem_x = (fm == 5 and m <= 8 and x_is_bf16 and out_is_f32);
    const eff_nsg: u32 = switch (fm) {
        1, 3, 5 => 4,
        2 => 8,
        else => base_nsg,
    };
    const eff_rpt: u32 = switch (fm) {
        1, 2 => 2,
        else => 1,
    };
    const kernel_fast_mode: u8 = switch (fm) {
        1, 2 => 1,
        3 => 2,
        else => 0,
    };
    return .{
        .v1_fast_mode = fm,
        .kernel_fast_mode = kernel_fast_mode,
        .nsg = eff_nsg,
        .rpt = eff_rpt,
        .smem_x = smem_x,
    };
}

/// Single-owner served STEP 2 plan for v2 public `encodeGemvStep2`:
///   - Reads `TNX_H8_GEMV_FAST` (shipped `qwen4_hint4l.env:561` & `qwen4_hint8.env:545` set `4`).
///   - For DeepSeek V4.1 wide f32 vocabulary heads (`N > 16384`, `out == f32`, env unset),
///     selects `raw_fast_mode = 5` matching `plugins/ds41_hint8/src/ds41/deepseek_v41.zig:1653,1669`.
///   - Plain `base_nsg = if (n <= 512) 2 else 4` matching `plugins/qwen4_hint8/src/{hint8_linear,hc}.zig`
///     (bit-identical to `nsg = 4`).
pub fn resolveServedGemvStep2Plan(m: u32, n: u32, k: u32, x_is_bf16: bool, out_is_f32: bool) GemvStep2Plan {
    const env_fm = loadGemvFastEnv();
    const base_nsg: u32 = if (n <= 512) 2 else 4;
    if (env_fm == 0 and out_is_f32 and n > 16384) {
        return resolveGemvStep2Plan(m, n, k, x_is_bf16, out_is_f32, 5, false, 4).?;
    }
    return resolveGemvStep2Plan(m, n, k, x_is_bf16, out_is_f32, env_fm, true, base_nsg).?;
}

/// Single-owner Multi3 `nsg` derivation (`plugins/inkling2_hint8/src/presets/int8.env:54` sets
/// `GEMV_NSG2=1` -> `nsg = 2` for `N <= 4096`, `4` otherwise; bit-identical to `nsg = 4`).
pub fn resolveGemvMulti3Nsg(n: u32) u32 {
    return if (n <= 4096) 2 else 4;
}

// =============================================================================
// F5b Q2-G64 LM-Head Single-Owner Routing & Shipped Env Loader
// =============================================================================

/// Shipped Q2-G64 LM-head settings derived from environment + hardware NAX capability.
/// Loaded by `loadLmhSettings(nax_available)` in BOTH v1 (`src/w8a8/hint8_decode.zig`)
/// and v2 (`groups/nax_int8/src/f5b_dispatch.zig`) so public v2 specs carry zero settings.
pub const LmhSettings = struct {
    nax_available: bool = true,
    /// `TNX_Q2_WIDE_NAX` (`qwen4_hint4l.env:659`, `qwen4_hint8.env:590`; wide-M > 16 BN=128 NAX Pass 1).
    q2_wide_nax: bool = false,
    /// `TNX_Q2_WIDE_NAX_SMALLM=1` (`qwen4_hint4l.env:710`; BN=64 NAX at M=4..16).
    q2_wide_nax_smallm: bool = false,
    /// `TNX_Q2_WIDE_NAX_M128_BN64=1` (`qwen4_hint4l.env:745`; 9 KB SMEM BN=64 BM_CHUNK=128 NAX at M > 64).
    q2_wide_nax_m128_bn64: bool = false,
    /// `TNX_Q2_PASS2_GREEDY_K` (`qwen4_hint4l.env:746`; 16 or 32; applies only to greedy Pass 2).
    q2_pass2_greedy_k: u8 = 32,
};

fn envBoolTrue(name: [*:0]const u8) bool {
    const raw = std.c.getenv(name) orelse return false;
    const s = std.mem.sliceTo(raw, 0);
    return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
}

fn envGreedyK() u8 {
    const raw = std.c.getenv("TNX_Q2_PASS2_GREEDY_K") orelse return 32;
    const s = std.mem.sliceTo(raw, 0);
    return if (std.mem.eql(u8, s, "16")) 16 else 32;
}

/// Single-owner loader for shipped Q2-G64 LM-head settings (`env` + device NAX capability).
/// Reads the four `TNX_Q2_*` environment flags once and caches them in an atomic (zero `getenv`
/// calls per encode, matching v1 `hint8_decode.zig`). Called directly by both v1
/// (`q2Pass1ScanImpl`, `q2Top32RerankPass2WithOpts`) and v2 (`encodeLmhS15`, `encodeLmhS17`).
pub fn loadLmhSettings(nax_available: bool) LmhSettings {
    var packed_bits = g_lmh_env_cache.load(.acquire);
    if (packed_bits == 0) {
        const b_wn: u32 = if (envBoolTrue("TNX_Q2_WIDE_NAX")) 1 << 1 else 0;
        const b_sm: u32 = if (envBoolTrue("TNX_Q2_WIDE_NAX_SMALLM")) 1 << 2 else 0;
        const b_m128: u32 = if (envBoolTrue("TNX_Q2_WIDE_NAX_M128_BN64")) 1 << 3 else 0;
        const b_gk16: u32 = if (envGreedyK() == 16) 1 << 4 else 0;
        packed_bits = 1 | b_wn | b_sm | b_m128 | b_gk16;
        g_lmh_env_cache.store(packed_bits, .release);
    }
    return .{
        .nax_available = nax_available,
        .q2_wide_nax = (packed_bits & (1 << 1)) != 0,
        .q2_wide_nax_smallm = (packed_bits & (1 << 2)) != 0,
        .q2_wide_nax_m128_bn64 = (packed_bits & (1 << 3)) != 0,
        .q2_pass2_greedy_k = if ((packed_bits & (1 << 4)) != 0) 16 else 32,
    };
}

/// Shipped caller-backed STEP 15 Q2-G64 Pass 1 routes (`hint8_decode.zig:1900-1962`).
pub const Q2Pass1Route = enum(u8) {
    /// `Q2_WIDE_NAX_SMALLM` (M=4..16, BN=64, BN_SG=16, 1x4 SG, 1 tile, `matmul2d(16,16,64)`).
    nax_smallm_bn64,
    /// `Q2_WIDE_NAX_M128_BN64` (M=65..1024, BN=64, BN_SG=32, 2x2 SG, 4 tiles, `matmul2d(16,32,64)`).
    nax_m128_bn64,
    /// `Q2_WIDE_NAX` (M=17..1024, BN=128, BN_SG=32, 1x4 SG, 4 tiles, `matmul2d(16,32,64)`).
    nax_bn128,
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
    const want_smallm_nax64 = (!is_wide) and (m >= 4) and settings.q2_wide_nax_smallm and ((k % 64) == 0) and settings.nax_available;
    const want_m128_bn64 = (m > 64) and settings.q2_wide_nax_m128_bn64 and ((k % 64) == 0) and settings.nax_available;
    const bn_cand: u32 = if (want_smallm_nax64 or want_m128_bn64) 64 else 128;
    const num_tgs_cand: u32 = (vocab + bn_cand - 1) / bn_cand;
    const top_k_p1_cand: u32 = top_k_p1_in orelse if (num_tgs_cand >= 8) 4 else 32;
    const use_smallm_nax64 = want_smallm_nax64 and (top_k_p1_cand <= 16);
    const use_m128_bn64 = want_m128_bn64 and (top_k_p1_cand <= 16);
    const bn: u32 = if (use_smallm_nax64 or use_m128_bn64) 64 else 128;
    const num_tgs: u32 = (vocab + bn - 1) / bn;
    const top_k_p1: u32 = top_k_p1_in orelse if (num_tgs >= 8) 4 else 32;
    const use_wide_nax = is_wide and settings.q2_wide_nax and
        !use_m128_bn64 and !use_smallm_nax64 and ((k % 64) == 0) and (top_k_p1 <= 16) and settings.nax_available;
    const uses_nax = use_smallm_nax64 or use_m128_bn64 or use_wide_nax;
    const route: Q2Pass1Route = if (use_m128_bn64)
        .nax_m128_bn64
    else if (use_smallm_nax64)
        .nax_smallm_bn64
    else if (use_wide_nax)
        .nax_bn128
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
        .uses_nax = uses_nax,
        .tg_x = if (uses_nax) 128 else 256,
    };
}

/// Derives v1's STEP 17 Pass-2 candidate count (`16` or `32`; `hint8_decode.zig:2069`).
pub fn resolveQ2Pass2RerankK(need_lse: bool, return_topk: bool, settings: LmhSettings) u8 {
    const eff_return_topk = need_lse or return_topk;
    return if (!eff_return_topk and settings.q2_pass2_greedy_k == 16) 16 else 32;
}
