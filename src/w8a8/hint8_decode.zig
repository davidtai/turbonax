//! The Qwen4 HINT8 decode entry points that `hint8_gemv` does not hold, each building its kernels from the text it
//! served with (`hint8_decode.metal`, `hint8_decode_narrow.metal`, `hint8_w8a16_hw.metal`):
//!   - `gemvHint8PreRotatedWithPipe`: the W8A16 decode GEMV (`M = 1..16`) at an explicit `NSG` (2, 4 or 8) and weight
//!     prefetch (`pipe`, `M > 1`).
//!   - `gemvHint8Fused`: the single-launch GEMV that rotates `x` in threadgroup memory per H-block.
//!   - `gemvHint8SwigluRotInput`: SwiGLU, the H256 rotation and a B256F GEMV in one launch (`M = 1..4`, `K = 512`).
//!   - `gemvHint8BlockArgmax`, `quantizeHint8ToQ4G64` + `gemvQ4G64BlockArgmax` / `gemvQ4G64TopK`,
//!     `quantizeHint8ToQ2G64` + `q2Pass1Scan*` / `q2Top32RerankPass2` / `gemvQ2G64Top32RerankHint8` /
//!     `greedyArgmaxQ2G64RerankHint8` / `greedyArgmaxQ2G64Fast`: the LM-head GEMVs with their argmax and top-k.
//!   - `gemvQ4G64PreRotated`: the affine Q4-G64 GEMV over MLX's packing (`M = 1..16`).
//!   - `gemvHint8W8a16HwPreRotated`: the hardware `bfloat x int8` NAX W8A16 GEMV over RF weights (`M = 1..16`).
//!   - `gemvI8B256SmallM`: the small-M int8 x int8 SIMD GEMV over block-major B256F scales (`M = 1..16`).
//!   - `gemmI8NarrowB256F`: the narrow int8 NAX GEMM over block-major B256F scales (`M = 1..32`, 16-row tiles).
//!   - `gemmI8NarrowFused`: the H256 rotation, the per-block quantizer and the narrow NAX GEMM in one launch
//!     (`M = 1..16`, RF weights).
//! The row-scaled GEMVs take `hint8_gemv`'s inner block (`resolveRowBBlk`: 128 from M 4 on 256-block weights). The
//! rotation of the LM-head entry points is `hint8_gemv.rotateHint8XWithDtype`.
//!
//! Imports from the consumer's `sdk`: `mlx`, `mlx_device`.

const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const bf64 = @import("w8a8_block_f64.zig");
const hint8_gemv = @import("hint8_gemv.zig");
const lib = @import("../root.zig");
const SIGN_LUT_HEADER = @import("sign_lut.zig").SIGN_LUT_HEADER;

/// The GEMV kernels' text (`HINT8_STEP` 2, 3 and 6 to 18).
pub const SOURCE = @embedFile("hint8_decode.metal");
pub const HEADER = @embedFile("../mpp.metal");
/// The narrow NAX GEMMs' text (`NARROW_OP` 1 with `WS_BLK_MAJOR`, and `NARROW_OP` 3, the fused quantizer + GEMM).
pub const NARROW_SOURCE = @embedFile("hint8_decode_narrow.metal");
pub const W8A16_HW_SOURCE = @embedFile("hint8_w8a16_hw.metal");
pub const suite = @import("hint8_decode_test.zig");

pub const max_m = hint8_gemv.max_m;
/// Maximum M supported by the single-pass Q2-G64 LM-head scan/rerank kernels (`HINT8_STEP == 15..17`).
pub const q2_max_m: c_int = 256;
const max_k = lib.max_k;
/// The block-major narrow GEMM's rows: two 16-row tiles.
pub const narrow_max_m: c_int = 32;

var g_gemv_mu: std.c.pthread_mutex_t = .{};

const SRC_STEP2_BLK: [*:0]const u8 = "#define HINT8_STEP 2\n#define IS_ROW_MODE 0\n" ++ SOURCE;
const SRC_STEP2_ROW: [*:0]const u8 = "#define HINT8_STEP 2\n#define IS_ROW_MODE 1\n" ++ SOURCE;
const SRC_STEP2_BLK_NSG2: [*:0]const u8 = "#define HINT8_STEP 2\n#define IS_ROW_MODE 0\n#define GEMV_NSG 2\n" ++ SOURCE;
const SRC_STEP2_ROW_NSG2: [*:0]const u8 = "#define HINT8_STEP 2\n#define IS_ROW_MODE 1\n#define GEMV_NSG 2\n" ++ SOURCE;
const SRC_STEP2_BLK_NSG8: [*:0]const u8 = "#define HINT8_STEP 2\n#define IS_ROW_MODE 0\n#define GEMV_NSG 8\n" ++ SOURCE;
const SRC_STEP2_ROW_NSG8: [*:0]const u8 = "#define HINT8_STEP 2\n#define IS_ROW_MODE 1\n#define GEMV_NSG 8\n" ++ SOURCE;
const SRC_STEP2_BLK_PIPE: [*:0]const u8 = "#define HINT8_STEP 2\n#define IS_ROW_MODE 0\n#define GEMV_PIPE 1\n" ++ SOURCE;
const SRC_STEP2_ROW_PIPE: [*:0]const u8 = "#define HINT8_STEP 2\n#define IS_ROW_MODE 1\n#define GEMV_PIPE 1\n" ++ SOURCE;
const SRC_STEP2_BLK_NSG2_PIPE: [*:0]const u8 = "#define HINT8_STEP 2\n#define IS_ROW_MODE 0\n#define GEMV_NSG 2\n#define GEMV_PIPE 1\n" ++ SOURCE;
const SRC_STEP2_ROW_NSG2_PIPE: [*:0]const u8 = "#define HINT8_STEP 2\n#define IS_ROW_MODE 1\n#define GEMV_NSG 2\n#define GEMV_PIPE 1\n" ++ SOURCE;
const SRC_STEP2_BLK_NSG8_PIPE: [*:0]const u8 = "#define HINT8_STEP 2\n#define IS_ROW_MODE 0\n#define GEMV_NSG 8\n#define GEMV_PIPE 1\n" ++ SOURCE;
const SRC_STEP2_ROW_NSG8_PIPE: [*:0]const u8 = "#define HINT8_STEP 2\n#define IS_ROW_MODE 1\n#define GEMV_NSG 8\n#define GEMV_PIPE 1\n" ++ SOURCE;
const SRC_STEP2_BLK_FAST1: [*:0]const u8 = "#define HINT8_STEP 2\n#define IS_ROW_MODE 0\n#define GEMV_NSG 4\n#define GEMV_RPT 2\n#define GEMV_PAIR 0\n" ++ SOURCE;
const SRC_STEP2_ROW_FAST1: [*:0]const u8 = "#define HINT8_STEP 2\n#define IS_ROW_MODE 1\n#define GEMV_NSG 4\n#define GEMV_RPT 2\n#define GEMV_PAIR 0\n" ++ SOURCE;
const SRC_STEP2_BLK_FAST2: [*:0]const u8 = "#define HINT8_STEP 2\n#define IS_ROW_MODE 0\n#define GEMV_NSG 8\n#define GEMV_RPT 2\n#define GEMV_PAIR 0\n" ++ SOURCE;
const SRC_STEP2_ROW_FAST2: [*:0]const u8 = "#define HINT8_STEP 2\n#define IS_ROW_MODE 1\n#define GEMV_NSG 8\n#define GEMV_RPT 2\n#define GEMV_PAIR 0\n" ++ SOURCE;
const SRC_STEP2_BLK_FAST3: [*:0]const u8 = "#define HINT8_STEP 2\n#define IS_ROW_MODE 0\n#define GEMV_NSG 4\n#define GEMV_RPT 1\n#define GEMV_PAIR 1\n" ++ SOURCE;
const SRC_STEP2_ROW_FAST3: [*:0]const u8 = "#define HINT8_STEP 2\n#define IS_ROW_MODE 1\n#define GEMV_NSG 4\n#define GEMV_RPT 1\n#define GEMV_PAIR 1\n" ++ SOURCE;
const SRC_STEP3_BLK: [*:0]const u8 = "#define HINT8_STEP 3\n#define IS_ROW_MODE 0\n" ++ SOURCE;
const SRC_STEP3_ROW: [*:0]const u8 = "#define HINT8_STEP 3\n#define IS_ROW_MODE 1\n" ++ SOURCE;
const SRC_STEP6_BLK: [*:0]const u8 = "#define HINT8_STEP 6\n#define IS_ROW_MODE 0\n" ++ SOURCE;
const SRC_STEP6_ROW: [*:0]const u8 = "#define HINT8_STEP 6\n#define IS_ROW_MODE 1\n" ++ SOURCE;
const SRC_STEP6_BLK_FAST1: [*:0]const u8 = "#define HINT8_STEP 6\n#define IS_ROW_MODE 0\n#define BMAX_NSG 4\n#define BMAX_RPT 2\n#define BMAX_PAIR 0\n" ++ SOURCE;
const SRC_STEP6_ROW_FAST1: [*:0]const u8 = "#define HINT8_STEP 6\n#define IS_ROW_MODE 1\n#define BMAX_NSG 4\n#define BMAX_RPT 2\n#define BMAX_PAIR 0\n" ++ SOURCE;
const SRC_STEP6_BLK_FAST2: [*:0]const u8 = "#define HINT8_STEP 6\n#define IS_ROW_MODE 0\n#define BMAX_NSG 8\n#define BMAX_RPT 2\n#define BMAX_PAIR 0\n" ++ SOURCE;
const SRC_STEP6_ROW_FAST2: [*:0]const u8 = "#define HINT8_STEP 6\n#define IS_ROW_MODE 1\n#define BMAX_NSG 8\n#define BMAX_RPT 2\n#define BMAX_PAIR 0\n" ++ SOURCE;
const SRC_STEP6_BLK_FAST3: [*:0]const u8 = "#define HINT8_STEP 6\n#define IS_ROW_MODE 0\n#define BMAX_NSG 4\n#define BMAX_RPT 1\n#define BMAX_PAIR 1\n" ++ SOURCE;
const SRC_STEP6_ROW_FAST3: [*:0]const u8 = "#define HINT8_STEP 6\n#define IS_ROW_MODE 1\n#define BMAX_NSG 4\n#define BMAX_RPT 1\n#define BMAX_PAIR 1\n" ++ SOURCE;
const SRC_STEP7: [*:0]const u8 = "#define HINT8_STEP 7\n#define IS_ROW_MODE 0\n" ++ SOURCE;
const SRC_STEP8_BLK: [*:0]const u8 = "#define HINT8_STEP 8\n#define IS_ROW_MODE 0\n" ++ SOURCE;
const SRC_STEP8_BLK_NSG2: [*:0]const u8 = "#define HINT8_STEP 8\n#define IS_ROW_MODE 0\n#define GEMV_NSG 2\n" ++ SOURCE;
const SRC_STEP9: [*:0]const u8 = "#define HINT8_STEP 9\n#define IS_ROW_MODE 0\n" ++ SOURCE;
const SRC_STEP10: [*:0]const u8 = "#define HINT8_STEP 10\n#define IS_ROW_MODE 0\n" ++ SOURCE;
const SRC_STEP11: [*:0]const u8 = "#define HINT8_STEP 11\n#define IS_ROW_MODE 0\n" ++ SOURCE;
const SRC_STEP12: [*:0]const u8 = "#define HINT8_STEP 12\n#define IS_ROW_MODE 0\n" ++ SOURCE;
const SRC_STEP13: [*:0]const u8 = "#define HINT8_STEP 13\n#define IS_ROW_MODE 0\n" ++ SOURCE;
const SRC_STEP14: [*:0]const u8 = "#define HINT8_STEP 14\n#define IS_ROW_MODE 0\n" ++ SOURCE;
const SRC_STEP15: [*:0]const u8 = "#define HINT8_STEP 15\n#define IS_ROW_MODE 0\n" ++ SOURCE;
const SRC_STEP16: [*:0]const u8 = "#define HINT8_STEP 16\n#define IS_ROW_MODE 0\n" ++ SOURCE;
const SRC_STEP17_BLK_LSE: [*:0]const u8 = "#define HINT8_STEP 17\n#define IS_ROW_MODE 0\n#define NEED_LSE 1\n" ++ SOURCE;
const SRC_STEP17_ROW_LSE: [*:0]const u8 = "#define HINT8_STEP 17\n#define IS_ROW_MODE 1\n#define NEED_LSE 1\n" ++ SOURCE;
const SRC_STEP17_BLK_NOLSE: [*:0]const u8 = "#define HINT8_STEP 17\n#define IS_ROW_MODE 0\n#define NEED_LSE 0\n" ++ SOURCE;
const SRC_STEP17_ROW_NOLSE: [*:0]const u8 = "#define HINT8_STEP 17\n#define IS_ROW_MODE 1\n#define NEED_LSE 0\n" ++ SOURCE;
const SRC_STEP17_BLK_NOLSE_TOPK: [*:0]const u8 = "#define HINT8_STEP 17\n#define IS_ROW_MODE 0\n#define NEED_LSE 0\n#define RETURN_TOPK 1\n" ++ SOURCE;
const SRC_STEP17_ROW_NOLSE_TOPK: [*:0]const u8 = "#define HINT8_STEP 17\n#define IS_ROW_MODE 1\n#define NEED_LSE 0\n#define RETURN_TOPK 1\n" ++ SOURCE;
const SRC_STEP18_DIRECT: [*:0]const u8 = "#define HINT8_STEP 18\n#define STAGE_X 0\n#define SUM64_TG 0\n" ++ SOURCE;
const SRC_STEP18_STAGE_X: [*:0]const u8 = "#define HINT8_STEP 18\n#define STAGE_X 1\n#define SUM64_TG 0\n" ++ SOURCE;
const SRC_STEP18_STAGE_SUM: [*:0]const u8 = "#define HINT8_STEP 18\n#define STAGE_X 1\n#define SUM64_TG 1\n" ++ SOURCE;
const SRC_STEP19: [*:0]const u8 = "#define HINT8_STEP 19\n#define IS_ROW_MODE 0\n" ++ SOURCE;
const SRC_NARROW_BLK_MAJ_64_4: [*:0]const u8 = "#define NARROW_OP 1\n#define IS_BLOCK 1\n#define WS_BLK_MAJOR 1\n#define BN 64\n#define NSG 4\n" ++ NARROW_SOURCE;
const SRC_NARROW_BLK_MAJ_64_2: [*:0]const u8 = "#define NARROW_OP 1\n#define IS_BLOCK 1\n#define WS_BLK_MAJOR 1\n#define BN 64\n#define NSG 2\n" ++ NARROW_SOURCE;
const SRC_NARROW_BLK_MAJ_32_4: [*:0]const u8 = "#define NARROW_OP 1\n#define IS_BLOCK 1\n#define WS_BLK_MAJOR 1\n#define BN 32\n#define NSG 4\n" ++ NARROW_SOURCE;
const SRC_NARROW_BLK_MAJ_32_2: [*:0]const u8 = "#define NARROW_OP 1\n#define IS_BLOCK 1\n#define WS_BLK_MAJOR 1\n#define BN 32\n#define NSG 2\n" ++ NARROW_SOURCE;
const SRC_W8A16_HW_BN64_KS2: [*:0]const u8 = "#define W8A16_MULTI3 0\n#define CB_PER_TG 2\n#define KS_PER_TG 2\n" ++ W8A16_HW_SOURCE;
const SRC_W8A16_HW_BN32_KS4: [*:0]const u8 = "#define W8A16_MULTI3 0\n#define CB_PER_TG 1\n#define KS_PER_TG 4\n" ++ W8A16_HW_SOURCE;

const GemvCfgKey = struct { m: c_int, n: c_int, b_blk: c_int, nsg: c_int, is_row: c_int, pipe: bool, fast_mode: u8, x_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const FusedGemvCfgKey = struct { m: c_int, n: c_int, h_blk: c_int, is_row: c_int, x_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const BmaxReduceCfgKey = struct { vocab: c_int, m: c_int, num_tgs: c_int, shards: c_int };
const BmaxH8CfgKey = struct { m: c_int, b_blk: c_int, vocab: c_int, num_tgs: c_int, is_row: bool, has_mask: bool, fast_mode: u8, cap_bits: u32, inv_cap_bits: u32, x_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const BmaxQ4CfgKey = struct { m: c_int, vocab: c_int, num_tgs: c_int, has_mask: bool, cap_bits: u32, inv_cap_bits: u32, x_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const TopKQ4CfgKey = struct { m: c_int, top_k: c_int, vocab: c_int, num_tgs: c_int, has_mask: bool, cap_bits: u32, inv_cap_bits: u32, x_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const TopKQ4ReduceCfgKey = struct { m: c_int, top_k: c_int, vocab: c_int, num_tgs: c_int };
const TopKQ2CfgKey = struct { m: c_int, vocab: c_int, num_tgs: c_int, top_k_p1: c_int, has_mask: bool, need_lse: bool, stage_x: u8, sum64_tg: bool, wide_reg_w: bool, wide_nax: bool = false, wide_nax_m128: u8 = 0, wide_nax_i8: bool = false, max_tiles: u8 = 0, cap_bits: u32, inv_cap_bits: u32, x_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const RotQ2I8CfgKey = struct { m: c_int, k: c_int, h_blk: c_int, invb: u32, out_dt: mlx.mlx_dtype };
const Top32RerankCfgKey = struct { m: c_int, top_k: c_int, vocab: c_int, num_tgs: c_int, top_k_p1: c_int, is_row: bool, need_lse: bool, return_topk: bool = false, cap_bits: u32, inv_cap_bits: u32, x_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const Q2FastReduceCfgKey = struct { m: c_int, vocab: c_int, num_tgs: c_int };
const NarrowCfgKey = struct { m: c_int, n: c_int, bn: c_int, nsg: c_int, is_block: bool, out_dt: mlx.mlx_dtype };
const GemvI8SmCfgKey = struct { m: c_int, n: c_int, nsg: c_int, out_dt: mlx.mlx_dtype };
const SwigluGemvCfgKey = struct { m: c_int, n: c_int, x_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const Q4G64GemvCfgKey = struct { m: c_int, n: c_int, k: c_int, mode_idx: u8, x_dt: mlx.mlx_dtype, s_dt: mlx.mlx_dtype, b_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
var g_gemv_cfgs: std.AutoHashMapUnmanaged(GemvCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_fused_gemv_cfgs: std.AutoHashMapUnmanaged(FusedGemvCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_bmax_reduce_cfgs: std.AutoHashMapUnmanaged(BmaxReduceCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_bmax_h8_cfgs: std.AutoHashMapUnmanaged(BmaxH8CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_bmax_q4_cfgs: std.AutoHashMapUnmanaged(BmaxQ4CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_topk_q4_cfgs: std.AutoHashMapUnmanaged(TopKQ4CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_topk_q4_reduce_cfgs: std.AutoHashMapUnmanaged(TopKQ4ReduceCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_topk_q2_cfgs: std.AutoHashMapUnmanaged(TopKQ2CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_rot_q2_i8_cfgs: std.AutoHashMapUnmanaged(RotQ2I8CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_top32_rerank_cfgs: std.AutoHashMapUnmanaged(Top32RerankCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_q2_fast_reduce_cfgs: std.AutoHashMapUnmanaged(Q2FastReduceCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_narrow_b256f_cfgs: std.AutoHashMapUnmanaged(NarrowCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_gemv_i8_sm_cfgs: std.AutoHashMapUnmanaged(GemvI8SmCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_swiglu_gemv_cfgs: std.AutoHashMapUnmanaged(SwigluGemvCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_q4_g64_gemv_cfgs: std.AutoHashMapUnmanaged(Q4G64GemvCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var gemv_kernels: [12]?mlx.mlx_fast_metal_kernel = @splat(null);
var gemv_fast_kernels: [6]?mlx.mlx_fast_metal_kernel = @splat(null);
var fused_gemv_kernels: [6]?mlx.mlx_fast_metal_kernel = .{ null, null, null, null, null, null };
var block_argmax_gemv_kernels: [8]?mlx.mlx_fast_metal_kernel = @splat(null);
var block_argmax_reduce_kernel: ?mlx.mlx_fast_metal_kernel = null;
var hint8_to_q4_kernel: ?mlx.mlx_fast_metal_kernel = null;
var q4_bmax_gemv_kernel: ?mlx.mlx_fast_metal_kernel = null;
var q4_topk_gemv_kernel: ?mlx.mlx_fast_metal_kernel = null;
var q4_topk_reduce_kernel: ?mlx.mlx_fast_metal_kernel = null;
var hint8_to_q2_kernel: ?mlx.mlx_fast_metal_kernel = null;
var q2_top32_gemv_kernels: [24]?mlx.mlx_fast_metal_kernel = @splat(null);
var q2_top32_wide_gemv_kernels: [12]?mlx.mlx_fast_metal_kernel = @splat(null);
var q2_top32_wide_nax_kernels: [3]?mlx.mlx_fast_metal_kernel = @splat(null);
var q2_top32_wide_nax_m128_kernels: [6]?mlx.mlx_fast_metal_kernel = @splat(null);
var q2_top32_wide_nax_i8_kernels: [9]?mlx.mlx_fast_metal_kernel = @splat(null);
var rot_q2_i8_kernels: [3]?mlx.mlx_fast_metal_kernel = @splat(null);
var q2_fast_reduce_kernel: ?mlx.mlx_fast_metal_kernel = null;
var q2_top32_rerank_kernels: [6]?mlx.mlx_fast_metal_kernel = @splat(null);
var g_q2_wide_nax_state: std.atomic.Value(u8) = .init(255);
var g_q2_wide_nax_m128_state: std.atomic.Value(u8) = .init(255);
var g_q2_wide_nax_i8_state: std.atomic.Value(u8) = .init(255);

/// Runtime toggle for opt-in NAX Q2-G64 Pass 1 (`TNX_Q2_WIDE_NAX=1`, cached atomic, default OFF).
pub fn q2WideNaxEnabled() bool {
    const cur = g_q2_wide_nax_state.load(.acquire);
    if (cur != 255) return cur != 0;
    const raw = std.c.getenv("TNX_Q2_WIDE_NAX");
    const on: u8 = if (raw) |p| blk: {
        const s = std.mem.sliceTo(p, 0);
        break :blk if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) 1 else 0;
    } else 0;
    g_q2_wide_nax_state.store(on, .release);
    return on != 0;
}

/// Explicit override for parity/benchmark harnesses (`null` restores env-driven cache).
pub fn setQ2WideNaxOverride(enable: ?bool) void {
    g_q2_wide_nax_state.store(if (enable) |v| @intFromBool(v) else 255, .release);
}

/// Runtime mode for opt-in weight-stationary BM=128 NAX Q2-G64 Pass 1 for M > 64 (`TNX_Q2_WIDE_NAX_M128`, cached atomic, default 0 = OFF):
///   - `0`: OFF
///   - `1`: `NSG=8, BN=128 (BN_SG=16), BM_CHUNK=128` (18 KB SMEM)
///   - `2`: `NSG=4, BN=64  (BN_SG=16), BM_CHUNK=128` (9 KB SMEM -> 3 TGs/core)
pub fn q2WideNaxM128Mode() u8 {
    const cur = g_q2_wide_nax_m128_state.load(.acquire);
    if (cur != 255) return cur;
    const raw = std.c.getenv("TNX_Q2_WIDE_NAX_M128");
    const mode: u8 = if (raw) |p| blk: {
        const s = std.mem.sliceTo(p, 0);
        if (std.mem.eql(u8, s, "2")) break :blk 2;
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) break :blk 1;
        break :blk 0;
    } else 0;
    g_q2_wide_nax_m128_state.store(mode, .release);
    return mode;
}

/// Runtime toggle for opt-in weight-stationary BM=128 NAX Q2-G64 Pass 1 for M > 64 (`TNX_Q2_WIDE_NAX_M128=1|2`, default OFF).
pub fn q2WideNaxM128Enabled() bool {
    return q2WideNaxM128Mode() != 0;
}

/// Explicit boolean override for BM=128 weight-stationary NAX parity/benchmark harnesses (`null` restores env-driven cache).
pub fn setQ2WideNaxM128Override(enable: ?bool) void {
    g_q2_wide_nax_m128_state.store(if (enable) |v| @intFromBool(v) else 255, .release);
}

/// Explicit mode override (`0`=off, `1`=NSG=8/BN=128, `2`=NSG=4/BN=64 low-SMEM, `null`=restore env cache).
pub fn setQ2WideNaxM128ModeOverride(mode: ?u8) void {
    g_q2_wide_nax_m128_state.store(if (mode) |v| (if (v <= 2) v else 0) else 255, .release);
}

/// Effective max rows per Q2-G64 Pass-1 call: `256` when NAX Q2 Pass-1 is enabled, else `128`
/// (preserving 2-pass `WIDE_REG_W` chunking when NAX Q2 is disabled instead of 32-pass `TM=8` fallback).
pub fn q2MaxM() c_int {
    return if (q2WideNaxM128Enabled() or q2WideNaxEnabled() or q2WideNaxI8Enabled()) q2_max_m else 128;
}

/// Runtime toggle for opt-in W2A8 INT8-NAX Q2-G64 Pass 1 (`TNX_Q2_WIDE_NAX_I8=1`, cached atomic, default OFF).
pub fn q2WideNaxI8Enabled() bool {
    const cur = g_q2_wide_nax_i8_state.load(.acquire);
    if (cur != 255) return cur != 0;
    const raw = std.c.getenv("TNX_Q2_WIDE_NAX_I8");
    const on: u8 = if (raw) |p| blk: {
        const s = std.mem.sliceTo(p, 0);
        break :blk if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) 1 else 0;
    } else 0;
    g_q2_wide_nax_i8_state.store(on, .release);
    return on != 0;
}

/// Explicit override for W2A8 parity/benchmark harnesses (`null` restores env-driven cache).
pub fn setQ2WideNaxI8Override(enable: ?bool) void {
    g_q2_wide_nax_i8_state.store(if (enable) |v| @intFromBool(v) else 255, .release);
}
var swiglu_gemv_kernel: ?mlx.mlx_fast_metal_kernel = null;
var narrow_blk_maj_kernels: [4]?mlx.mlx_fast_metal_kernel = @splat(null);
var gemv_i8_blk_kernels: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var w8a16_hw_kernels: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var q4_g64_gemv_kernels: [3]?mlx.mlx_fast_metal_kernel = .{ null, null, null };

fn newKernelWithHeader(name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, src: [*:0]const u8, header: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const kern = mlx.mlx_fast_metal_kernel_new(name, iv, ov, src, header, true, false);
    if (kern.ctx == null) return error.TurboNaxKernelRefused;
    return kern;
}

fn newKernel(name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, src: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
    return newKernelWithHeader(name, ins, outs, src, "");
}

fn narrowBlkMajGemmKernel(bn: c_int, nsg: c_int) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const bn_idx: usize = @intFromBool(bn == 32);
    const sg_idx: usize = @intFromBool(nsg == 2);
    const slot_idx: usize = (bn_idx << 1) | sg_idx;
    const slot = &narrow_blk_maj_kernels[slot_idx];
    if (slot.*) |kern| return kern;
    const names = [4][*:0]const u8{
        "tnx_gemm_i8_narrow_b256f_bmaj_bn64_sg4",
        "tnx_gemm_i8_narrow_b256f_bmaj_bn64_sg2",
        "tnx_gemm_i8_narrow_b256f_bmaj_bn32_sg4",
        "tnx_gemm_i8_narrow_b256f_bmaj_bn32_sg2",
    };
    const srcs = [4][*:0]const u8{
        SRC_NARROW_BLK_MAJ_64_4,
        SRC_NARROW_BLK_MAJ_64_2,
        SRC_NARROW_BLK_MAJ_32_4,
        SRC_NARROW_BLK_MAJ_32_2,
    };
    const kern = try newKernelWithHeader(
        names[slot_idx],
        &.{ "xq", "wq", "xs", "ws" },
        &.{"y"},
        srcs[slot_idx],
        HEADER,
    );
    slot.* = kern;
    return kern;
}

fn gemvI8B256Kernel(nsg: c_int) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const idx: usize = @intFromBool(nsg == 2);
    const slot = &gemv_i8_blk_kernels[idx];
    if (slot.*) |kern| return kern;
    const kern = try newKernel(
        if (nsg == 2) "tnx_gemv_i8_b256_nsg2" else "tnx_gemv_i8_b256_nsg4",
        &.{ "xq", "wq", "xs", "ws" },
        &.{"y"},
        if (nsg == 2) SRC_STEP8_BLK_NSG2 else SRC_STEP8_BLK,
    );
    slot.* = kern;
    return kern;
}

fn gemvKernelWithOpts(is_row: bool, nsg: c_int, pipe: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const nsg_idx: usize = switch (nsg) {
        2 => 0,
        4 => 1,
        8 => 2,
        else => return error.TurboNaxBadShape,
    };
    const slot_idx: usize = (@as(usize, @intFromBool(is_row)) * 6) + (nsg_idx * 2) + @as(usize, @intFromBool(pipe));
    const slot = &gemv_kernels[slot_idx];
    if (slot.*) |kern| return kern;
    const names = [12][*:0]const u8{
        "tnx_hint8_gemv_blk_nsg2",
        "tnx_hint8_gemv_blk_nsg2_pipe",
        "tnx_hint8_gemv_blk",
        "tnx_hint8_gemv_blk_pipe",
        "tnx_hint8_gemv_blk_nsg8",
        "tnx_hint8_gemv_blk_nsg8_pipe",
        "tnx_hint8_gemv_row_nsg2",
        "tnx_hint8_gemv_row_nsg2_pipe",
        "tnx_hint8_gemv_row",
        "tnx_hint8_gemv_row_pipe",
        "tnx_hint8_gemv_row_nsg8",
        "tnx_hint8_gemv_row_nsg8_pipe",
    };
    const srcs = [12][*:0]const u8{
        SRC_STEP2_BLK_NSG2,
        SRC_STEP2_BLK_NSG2_PIPE,
        SRC_STEP2_BLK,
        SRC_STEP2_BLK_PIPE,
        SRC_STEP2_BLK_NSG8,
        SRC_STEP2_BLK_NSG8_PIPE,
        SRC_STEP2_ROW_NSG2,
        SRC_STEP2_ROW_NSG2_PIPE,
        SRC_STEP2_ROW,
        SRC_STEP2_ROW_PIPE,
        SRC_STEP2_ROW_NSG8,
        SRC_STEP2_ROW_NSG8_PIPE,
    };
    const kern = try newKernel(
        names[slot_idx],
        &.{ "x_rot", "wq", "ws" },
        &.{"y"},
        srcs[slot_idx],
    );
    slot.* = kern;
    return kern;
}

fn envGemvFastMode() u8 {
    const raw = std.c.getenv("TNX_H8_GEMV_FAST") orelse return 0;
    const parsed = std.fmt.parseInt(u8, std.mem.sliceTo(raw, 0), 10) catch 0;
    return if (parsed >= 1 and parsed <= 4) parsed else 0;
}

fn resolveGemvFastMode(raw_mode: u8, m: c_int, n: c_int) u8 {
    if (raw_mode != 4) return raw_mode;
    if (n >= 65536 and m <= 6) return 1;
    if (m == 1 and n < 65536) return 3;
    return 0;
}

fn envArgmaxM1FastMode() u8 {
    const raw = std.c.getenv("TNX_H8_ARGMAX_M1_FAST") orelse return 0;
    const parsed = std.fmt.parseInt(u8, std.mem.sliceTo(raw, 0), 10) catch 0;
    return if (parsed >= 1 and parsed <= 3) parsed else 0;
}

fn gemvFastKernel(is_row: bool, fast_mode: u8) !mlx.mlx_fast_metal_kernel {
    if (fast_mode < 1 or fast_mode > 3) return error.TurboNaxBadShape;
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const mode_idx: usize = @intCast(fast_mode - 1);
    const slot_idx: usize = (@as(usize, @intFromBool(is_row)) * 3) + mode_idx;
    const slot = &gemv_fast_kernels[slot_idx];
    if (slot.*) |kern| return kern;
    const names = [6][*:0]const u8{
        "tnx_hint8_dec_gemv_blk_fast1",
        "tnx_hint8_dec_gemv_blk_fast2",
        "tnx_hint8_dec_gemv_blk_fast3",
        "tnx_hint8_dec_gemv_row_fast1",
        "tnx_hint8_dec_gemv_row_fast2",
        "tnx_hint8_dec_gemv_row_fast3",
    };
    const srcs = [6][*:0]const u8{
        SRC_STEP2_BLK_FAST1,
        SRC_STEP2_BLK_FAST2,
        SRC_STEP2_BLK_FAST3,
        SRC_STEP2_ROW_FAST1,
        SRC_STEP2_ROW_FAST2,
        SRC_STEP2_ROW_FAST3,
    };
    const kern = try newKernel(
        names[slot_idx],
        &.{ "x_rot", "wq", "ws" },
        &.{"y"},
        srcs[slot_idx],
    );
    slot.* = kern;
    return kern;
}

fn fusedGemvKernel(in_dt: mlx.mlx_dtype, is_row: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const dt_idx: usize = switch (in_dt) {
        .bfloat16 => 0,
        .float16 => 1,
        .float32 => 2,
        else => return error.TurboNaxBadShape,
    };
    const slot_idx: usize = (@as(usize, @intFromBool(is_row)) * 3) + dt_idx;
    const slot = &fused_gemv_kernels[slot_idx];
    if (slot.*) |kern| return kern;
    const names = [6][*:0]const u8{
        "tnx_hint8_gemv_fused_blk_bf16",
        "tnx_hint8_gemv_fused_blk_f16",
        "tnx_hint8_gemv_fused_blk_f32",
        "tnx_hint8_gemv_fused_row_bf16",
        "tnx_hint8_gemv_fused_row_f16",
        "tnx_hint8_gemv_fused_row_f32",
    };
    const kern = try newKernelWithHeader(
        names[slot_idx],
        &.{ "x", "wq", "ws" },
        &.{"y"},
        if (is_row) SRC_STEP3_ROW else SRC_STEP3_BLK,
        SIGN_LUT_HEADER,
    );
    slot.* = kern;
    return kern;
}

fn blockArgmaxGemvKernel(is_row: bool, fast_mode: u8) !mlx.mlx_fast_metal_kernel {
    if (fast_mode > 3) return error.TurboNaxBadShape;
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const slot_idx: usize = (@as(usize, @intFromBool(is_row)) * 4) + @as(usize, fast_mode);
    const slot = &block_argmax_gemv_kernels[slot_idx];
    if (slot.*) |kern| return kern;
    const names = [8][*:0]const u8{
        "tnx_hint8_gemv_bmax_blk",
        "tnx_hint8_gemv_bmax_blk_fast1",
        "tnx_hint8_gemv_bmax_blk_fast2",
        "tnx_hint8_gemv_bmax_blk_fast3",
        "tnx_hint8_gemv_bmax_row",
        "tnx_hint8_gemv_bmax_row_fast1",
        "tnx_hint8_gemv_bmax_row_fast2",
        "tnx_hint8_gemv_bmax_row_fast3",
    };
    const srcs = [8][*:0]const u8{
        SRC_STEP6_BLK,
        SRC_STEP6_BLK_FAST1,
        SRC_STEP6_BLK_FAST2,
        SRC_STEP6_BLK_FAST3,
        SRC_STEP6_ROW,
        SRC_STEP6_ROW_FAST1,
        SRC_STEP6_ROW_FAST2,
        SRC_STEP6_ROW_FAST3,
    };
    const kern = try newKernel(
        names[slot_idx],
        &.{ "x_rot", "wq", "ws", "mask" },
        &.{ "out_v", "out_i" },
        srcs[slot_idx],
    );
    slot.* = kern;
    return kern;
}

fn blockArgmaxReduceKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    if (block_argmax_reduce_kernel) |kern| return kern;
    const kern = try newKernel(
        "tnx_hint8_gemv_bmax_reduce",
        &.{ "out_v", "out_i" },
        &.{"pmass"},
        SRC_STEP7,
    );
    block_argmax_reduce_kernel = kern;
    return kern;
}

fn hint8ToQ4Kernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    if (hint8_to_q4_kernel) |kern| return kern;
    const kern = try newKernel(
        "tnx_hint8_to_q4_g64",
        &.{ "wq", "ws" },
        &.{ "wq_q4", "ws_q4" },
        SRC_STEP9,
    );
    hint8_to_q4_kernel = kern;
    return kern;
}

fn q4BlockArgmaxGemvKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    if (q4_bmax_gemv_kernel) |kern| return kern;
    const kern = try newKernel(
        "tnx_q4_g64_gemv_bmax",
        &.{ "x_rot", "wq_q4", "ws_q4", "mask" },
        &.{ "out_v", "out_i" },
        SRC_STEP10,
    );
    q4_bmax_gemv_kernel = kern;
    return kern;
}

fn q4TopKGemvKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    if (q4_topk_gemv_kernel) |kern| return kern;
    const kern = try newKernel(
        "tnx_q4_g64_gemv_topk",
        &.{ "x_rot", "wq_q4", "ws_q4", "mask" },
        &.{ "out_v", "out_i", "out_max", "out_sum" },
        SRC_STEP12,
    );
    q4_topk_gemv_kernel = kern;
    return kern;
}

fn q4TopKReduceKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    if (q4_topk_reduce_kernel) |kern| return kern;
    const kern = try newKernel(
        "tnx_q4_g64_topk_reduce",
        &.{ "out_v", "out_i", "out_max", "out_sum" },
        &.{ "top_ids", "top_lps" },
        SRC_STEP13,
    );
    q4_topk_reduce_kernel = kern;
    return kern;
}

fn hint8ToQ2Kernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    if (hint8_to_q2_kernel) |kern| return kern;
    const kern = try newKernel(
        "tnx_hint8_to_q2_g64",
        &.{ "wq", "ws" },
        &.{ "wq_q2", "ws_q2", "wb_q2" },
        SRC_STEP14,
    );
    hint8_to_q2_kernel = kern;
    return kern;
}

fn q2Top32GemvKernel(need_lse: bool, top_k_p1_is_1: bool, stage_x: u8, sum64_tg: bool) !mlx.mlx_fast_metal_kernel {
    if (stage_x > 2) return error.TurboNaxBadShape;
    const eff_k1 = !need_lse and top_k_p1_is_1;
    const slot_idx: usize = (((@as(usize, @intFromBool(need_lse)) * 2 + @as(usize, @intFromBool(eff_k1))) * 3) + @as(usize, stage_x)) * 2 + @as(usize, @intFromBool(sum64_tg));
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const slot = &q2_top32_gemv_kernels[slot_idx];
    if (slot.*) |kern| return kern;
    const kname = try std.fmt.allocPrintSentinel(
        std.heap.c_allocator,
        "tnx_q2_g64_gemv_top32_lse{d}_k1{d}_sx{d}_sg{d}",
        .{ @intFromBool(need_lse), @intFromBool(eff_k1), stage_x, @intFromBool(sum64_tg) },
        0,
    );
    defer std.heap.c_allocator.free(kname);
    const hdr = try std.fmt.allocPrintSentinel(
        std.heap.c_allocator,
        "#define NEED_LSE {d}\n#define TOP_K_P1_IS_1 {d}\n#define STAGE_X {d}\n#define SUM64_TG {d}\n",
        .{ @intFromBool(need_lse), @intFromBool(eff_k1), stage_x, @intFromBool(sum64_tg) },
        0,
    );
    defer std.heap.c_allocator.free(hdr);
    const outs_lse = [_][*:0]const u8{ "out_v", "out_i", "out_max", "out_sum" };
    const outs_nolse = [_][*:0]const u8{ "out_v", "out_i" };
    const kern = try newKernelWithHeader(
        kname.ptr,
        &.{ "x_rot", "wq_q2", "ws_q2", "wb_q2", "mask" },
        if (need_lse) &outs_lse else &outs_nolse,
        SRC_STEP15,
        hdr.ptr,
    );
    slot.* = kern;
    return kern;
}

fn q2Top32WideGemvKernel(need_lse: bool, top_k_p1_is_1: bool, wide_reg_w: bool, sum64_tg: bool) !mlx.mlx_fast_metal_kernel {
    if (wide_reg_w and !sum64_tg) return error.TurboNaxBadShape;
    const eff_k1 = !need_lse and top_k_p1_is_1;
    const mode_idx: usize = if (wide_reg_w) 2 else @as(usize, @intFromBool(sum64_tg));
    const slot_idx: usize = (@as(usize, @intFromBool(need_lse)) * 2 + @as(usize, @intFromBool(eff_k1))) * 3 + mode_idx;
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const slot = &q2_top32_wide_gemv_kernels[slot_idx];
    if (slot.*) |kern| return kern;
    const kname = try std.fmt.allocPrintSentinel(
        std.heap.c_allocator,
        "tnx_q2_g64_gemv_top32_wide_lse{d}_k1{d}_rw{d}_sg{d}",
        .{ @intFromBool(need_lse), @intFromBool(eff_k1), @intFromBool(wide_reg_w), @intFromBool(sum64_tg) },
        0,
    );
    defer std.heap.c_allocator.free(kname);
    const hdr = try std.fmt.allocPrintSentinel(
        std.heap.c_allocator,
        "#define Q2_WIDE_M 1\n#define WIDE_REG_W {d}\n#define NEED_LSE {d}\n#define TOP_K_P1_IS_1 {d}\n#define STAGE_X 0\n#define SUM64_TG {d}\n",
        .{ @intFromBool(wide_reg_w), @intFromBool(need_lse), @intFromBool(eff_k1), @intFromBool(sum64_tg) },
        0,
    );
    defer std.heap.c_allocator.free(hdr);
    const outs_lse = [_][*:0]const u8{ "out_v", "out_i", "out_max", "out_sum" };
    const outs_nolse = [_][*:0]const u8{ "out_v", "out_i" };
    const kern = try newKernelWithHeader(
        kname.ptr,
        &.{ "x_rot", "wq_q2", "ws_q2", "wb_q2", "mask" },
        if (need_lse) &outs_lse else &outs_nolse,
        SRC_STEP15,
        hdr.ptr,
    );
    slot.* = kern;
    return kern;
}

fn q2Top32WideNaxKernel(need_lse: bool, top_k_p1_is_1: bool) !mlx.mlx_fast_metal_kernel {
    const eff_k1 = !need_lse and top_k_p1_is_1;
    const slot_idx: usize = if (need_lse) 2 else @as(usize, @intFromBool(eff_k1));
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const slot = &q2_top32_wide_nax_kernels[slot_idx];
    if (slot.*) |kern| return kern;
    const kname = try std.fmt.allocPrintSentinel(
        std.heap.c_allocator,
        "tnx_q2_g64_nax_wide_lse{d}_k1{d}",
        .{ @intFromBool(need_lse), @intFromBool(eff_k1) },
        0,
    );
    defer std.heap.c_allocator.free(kname);
    const hdr = try std.fmt.allocPrintSentinel(
        std.heap.c_allocator,
        "{s}\n#define Q2_WIDE_NAX 1\n#define NEED_LSE {d}\n#define TOP_K_P1_IS_1 {d}\n",
        .{ HEADER, @intFromBool(need_lse), @intFromBool(eff_k1) },
        0,
    );
    defer std.heap.c_allocator.free(hdr);
    const outs_lse = [_][*:0]const u8{ "out_v", "out_i", "out_max", "out_sum" };
    const outs_nolse = [_][*:0]const u8{ "out_v", "out_i" };
    const kern = try newKernelWithHeader(
        kname.ptr,
        &.{ "x_rot", "wq_q2", "ws_q2", "wb_q2", "mask" },
        if (need_lse) &outs_lse else &outs_nolse,
        SRC_STEP15,
        hdr.ptr,
    );
    slot.* = kern;
    return kern;
}

fn q2Top32WideNaxM128Kernel(need_lse: bool, top_k_p1_is_1: bool, m128_mode: u8) !mlx.mlx_fast_metal_kernel {
    if (m128_mode != 1 and m128_mode != 2) return error.TurboNaxBadShape;
    const eff_k1 = !need_lse and top_k_p1_is_1;
    const mode_off: usize = if (m128_mode == 2) 3 else 0;
    const slot_idx: usize = mode_off + (if (need_lse) @as(usize, 2) else @as(usize, @intFromBool(eff_k1)));
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const slot = &q2_top32_wide_nax_m128_kernels[slot_idx];
    if (slot.*) |kern| return kern;
    const kname_prefix: []const u8 = if (m128_mode == 2) "tnx_q2_g64_nax_wide_m128_bn64" else "tnx_q2_g64_nax_wide_m128";
    const kname = try std.fmt.allocPrintSentinel(
        std.heap.c_allocator,
        "{s}_lse{d}_k1{d}",
        .{ kname_prefix, @intFromBool(need_lse), @intFromBool(eff_k1) },
        0,
    );
    defer std.heap.c_allocator.free(kname);
    const hdr = try std.fmt.allocPrintSentinel(
        std.heap.c_allocator,
        "{s}\n#define Q2_WIDE_NAX_M128 {d}\n#define NEED_LSE {d}\n#define TOP_K_P1_IS_1 {d}\n",
        .{ HEADER, m128_mode, @intFromBool(need_lse), @intFromBool(eff_k1) },
        0,
    );
    defer std.heap.c_allocator.free(hdr);
    const outs_lse = [_][*:0]const u8{ "out_v", "out_i", "out_max", "out_sum" };
    const outs_nolse = [_][*:0]const u8{ "out_v", "out_i" };
    const kern = try newKernelWithHeader(
        kname.ptr,
        &.{ "x_rot", "wq_q2", "ws_q2", "wb_q2", "mask" },
        if (need_lse) &outs_lse else &outs_nolse,
        SRC_STEP15,
        hdr.ptr,
    );
    slot.* = kern;
    return kern;
}

fn rotQ2I8Kernel(in_dt: mlx.mlx_dtype) !mlx.mlx_fast_metal_kernel {
    const dt_idx: usize = switch (in_dt) {
        .bfloat16 => 0,
        .float16 => 1,
        .float32 => 2,
        else => return error.TurboNaxBadShape,
    };
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const slot = &rot_q2_i8_kernels[dt_idx];
    if (slot.*) |kern| return kern;
    const names = [3][*:0]const u8{
        "tnx_hint8_rot_q2i8_bf16",
        "tnx_hint8_rot_q2i8_f16",
        "tnx_hint8_rot_q2i8_f32",
    };
    const kern = try newKernelWithHeader(
        names[dt_idx],
        &.{"x"},
        &.{ "x_rot", "xq", "xs_sum" },
        SRC_STEP19,
        SIGN_LUT_HEADER,
    );
    slot.* = kern;
    return kern;
}

fn q2Top32WideNaxI8Kernel(need_lse: bool, top_k_p1_is_1: bool, max_tiles: u8) !mlx.mlx_fast_metal_kernel {
    if (max_tiles < 2 or max_tiles > 4) return error.TurboNaxBadShape;
    const eff_k1 = !need_lse and top_k_p1_is_1;
    const mode_idx: usize = if (need_lse) 2 else @as(usize, @intFromBool(eff_k1));
    const slot_idx: usize = mode_idx * 3 + @as(usize, max_tiles - 2);
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const slot = &q2_top32_wide_nax_i8_kernels[slot_idx];
    if (slot.*) |kern| return kern;
    const kname = try std.fmt.allocPrintSentinel(
        std.heap.c_allocator,
        "tnx_q2_g64_nax_i8_wide_lse{d}_k1{d}_mt{d}",
        .{ @intFromBool(need_lse), @intFromBool(eff_k1), max_tiles },
        0,
    );
    defer std.heap.c_allocator.free(kname);
    const hdr = try std.fmt.allocPrintSentinel(
        std.heap.c_allocator,
        "{s}\n#define Q2_WIDE_NAX_I8 1\n#define MAX_TILES {d}\n#define NEED_LSE {d}\n#define TOP_K_P1_IS_1 {d}\n",
        .{ HEADER, max_tiles, @intFromBool(need_lse), @intFromBool(eff_k1) },
        0,
    );
    defer std.heap.c_allocator.free(hdr);
    const outs_lse = [_][*:0]const u8{ "out_v", "out_i", "out_max", "out_sum" };
    const outs_nolse = [_][*:0]const u8{ "out_v", "out_i" };
    const kern = try newKernelWithHeader(
        kname.ptr,
        &.{ "xq", "xs_sum", "wq_q2", "ws_q2", "wb_q2", "mask" },
        if (need_lse) &outs_lse else &outs_nolse,
        SRC_STEP15,
        hdr.ptr,
    );
    slot.* = kern;
    return kern;
}

fn q2FastArgmaxReduceKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    if (q2_fast_reduce_kernel) |kern| return kern;
    const kern = try newKernel(
        "tnx_q2_g64_argmax_reduce",
        &.{ "out_v", "out_i" },
        &.{"top_ids"},
        SRC_STEP16,
    );
    q2_fast_reduce_kernel = kern;
    return kern;
}

fn q2Top32RerankKernelWithOpts(is_row: bool, need_lse: bool, return_topk: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const mode_idx: usize = if (need_lse) 1 else if (return_topk) 2 else 0;
    const idx: usize = (@as(usize, @intFromBool(is_row)) * 3) + mode_idx;
    const slot = &q2_top32_rerank_kernels[idx];
    if (slot.*) |kern| return kern;
    const names = [6][*:0]const u8{
        "tnx_q2_top32_rerank_blk_nolse",
        "tnx_q2_top32_rerank_blk_lse",
        "tnx_q2_top32_rerank_blk_nolse_topk",
        "tnx_q2_top32_rerank_row_nolse",
        "tnx_q2_top32_rerank_row_lse",
        "tnx_q2_top32_rerank_row_nolse_topk",
    };
    const srcs = [6][*:0]const u8{
        SRC_STEP17_BLK_NOLSE,
        SRC_STEP17_BLK_LSE,
        SRC_STEP17_BLK_NOLSE_TOPK,
        SRC_STEP17_ROW_NOLSE,
        SRC_STEP17_ROW_LSE,
        SRC_STEP17_ROW_NOLSE_TOPK,
    };
    const ins_lse = [_][*:0]const u8{ "x_rot", "wq", "ws", "out_v", "out_i", "out_max", "out_sum" };
    const ins_nolse = [_][*:0]const u8{ "x_rot", "wq", "ws", "out_v", "out_i" };
    const outs_topk = [_][*:0]const u8{ "top_ids", "top_lps" };
    const outs_arg = [_][*:0]const u8{"top_ids"};
    const has_two_outs = need_lse or return_topk;
    const kern = try newKernel(
        names[idx],
        if (need_lse) &ins_lse else &ins_nolse,
        if (has_two_outs) &outs_topk else &outs_arg,
        srcs[idx],
    );
    slot.* = kern;
    return kern;
}

fn swigluGemvKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    if (swiglu_gemv_kernel) |kern| return kern;
    const kern = try newKernelWithHeader(
        "tnx_hint8_gemv_swiglu_rot",
        &.{ "x_gu", "wq", "ws" },
        &.{"y"},
        SRC_STEP11,
        SIGN_LUT_HEADER,
    );
    swiglu_gemv_kernel = kern;
    return kern;
}

fn q4G64GemvKernel(mode_idx: u8) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const slot = &q4_g64_gemv_kernels[mode_idx];
    if (slot.*) |kern| return kern;
    const names = [3][*:0]const u8{
        "tnx_q4_g64_gemv_direct",
        "tnx_q4_g64_gemv_stage_x",
        "tnx_q4_g64_gemv_stage_sum",
    };
    const srcs = [3][*:0]const u8{
        SRC_STEP18_DIRECT,
        SRC_STEP18_STAGE_X,
        SRC_STEP18_STAGE_SUM,
    };
    const kern = try newKernel(
        names[mode_idx],
        &.{ "x_rot", "w", "scales", "biases" },
        &.{"y"},
        srcs[mode_idx],
    );
    slot.* = kern;
    return kern;
}

// ── The W8A16 decode GEMVs (`M = 1..16`) ──

fn runGemvWithPipe(x_rot: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, m: c_int, n: c_int, b_blk: c_int, use_nsg: c_int, is_row: c_int, use_pipe: bool, fast_mode: u8, out: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    const x_dt = mlx.mlx_array_dtype(x_rot);
    const eff_nsg: c_int = switch (fast_mode) {
        1, 3 => 4,
        2 => 8,
        else => use_nsg,
    };
    const eff_rpt: c_int = switch (fast_mode) {
        1, 2 => 2,
        else => 1,
    };
    const kern = if (fast_mode != 0)
        try gemvFastKernel(is_row != 0, fast_mode)
    else
        try gemvKernelWithOpts(is_row != 0, use_nsg, use_pipe);
    const key = GemvCfgKey{ .m = m, .n = n, .b_blk = b_blk, .nsg = eff_nsg, .is_row = is_row, .pipe = if (fast_mode != 0) false else use_pipe, .fast_mode = fast_mode, .x_dt = x_dt, .out_dt = out };
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    const cfg = g_gemv_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
        }
        const osh = [_]c_int{ m, n };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, osh.len, out));
        const lpr = @divExact(b_blk, 16);
        const bn = eff_nsg * @divExact(32, lpr) * eff_rpt;
        const tg_x = eff_nsg * 32;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divTrunc(n + bn - 1, bn) * tg_x, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg_x, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM", m));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "B_BLK", b_blk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", x_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "TY", out));
        try g_gemv_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const ins = [_]mlx.mlx_array{ x_rot, wq, ws };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    return y;
}

/// Native HINT8 decode GEMV with explicit `nsg` (`2|4|8`; any other value takes 4) and `pipe` (`BM > 1` prefetch).
/// Honors `TNX_H8_GEMV_FAST=1|2|3|4` (default `0`; `4` = auto-scoped) for `M=1..8, N>=2048, K>=2048`.
pub fn gemvHint8PreRotatedWithPipe(x_rot: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, nsg: c_int, pipe: bool, s: mlx.mlx_stream) !mlx.mlx_array {
    if (hint8_gemv.refusalPreRotated(x_rot, wq, ws, out)) |why| {
        std.debug.print("turbonax: gemvHint8PreRotated refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const xs = mlx.getShape(x_rot);
    const wqs = mlx.getShape(wq);
    const m = xs[0];
    const n = wqs[0];
    const k = xs[1];
    const f = bf64.Format.hint8(@intCast(k)).?;
    const is_row = mlx.getShape(ws).len == 1;
    const b_blk = hint8_gemv.resolveRowBBlk(f, m, k, is_row);
    const use_nsg: c_int = switch (nsg) {
        2, 4, 8 => nsg,
        else => 4,
    };
    const raw_fast_mode: u8 = if (m >= 1 and m <= 8 and n >= 2048 and k >= 2048) envGemvFastMode() else 0;
    const fast_mode: u8 = resolveGemvFastMode(raw_fast_mode, m, n);
    return runGemvWithPipe(x_rot, wq, ws, m, n, b_blk, use_nsg, @intFromBool(is_row), (m > 1) and pipe, fast_mode, out, s);
}

/// Native HINT8 decode GEMV with explicit `fast_mode` (`0` = piped default, `1` = `ROWS_SG=4, NSG=4`,
/// `2` = `ROWS_SG=4, NSG=8`, `3` = `ROWS_SG=2, NSG=4` paired prefetch, `4` = auto-scoped).
pub fn gemvHint8PreRotatedWithFastMode(x_rot: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, fast_mode: u8, s: mlx.mlx_stream) !mlx.mlx_array {
    if (fast_mode > 4) return error.TurboNaxBadShape;
    if (hint8_gemv.refusalPreRotated(x_rot, wq, ws, out)) |why| {
        std.debug.print("turbonax: gemvHint8PreRotated refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const xs = mlx.getShape(x_rot);
    const wqs = mlx.getShape(wq);
    const m = xs[0];
    const n = wqs[0];
    const k = xs[1];
    const f = bf64.Format.hint8(@intCast(k)).?;
    const is_row = mlx.getShape(ws).len == 1;
    const b_blk = hint8_gemv.resolveRowBBlk(f, m, k, is_row);
    const resolved_mode = resolveGemvFastMode(fast_mode, m, n);
    return runGemvWithPipe(x_rot, wq, ws, m, n, b_blk, 4, @intFromBool(is_row), m > 1, resolved_mode, out, s);
}

fn runGemvFused(x: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, m: c_int, n: c_int, h_blk: c_int, is_row: c_int, out: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    const x_dt = mlx.mlx_array_dtype(x);
    const kern = try fusedGemvKernel(x_dt, is_row != 0);
    const key = FusedGemvCfgKey{ .m = m, .n = n, .h_blk = h_blk, .is_row = is_row, .x_dt = x_dt, .out_dt = out };
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    const cfg = g_fused_gemv_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
        }
        const osh = [_]c_int{ m, n };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, osh.len, out));
        const lpr = @divExact(h_blk, 16);
        const bn = 4 * @divExact(32, lpr);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divTrunc(n + bn - 1, bn) * 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM", m));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "B_BLK", h_blk));
        const invb: u32 = @bitCast(bf64.invSqrt(@intCast(h_blk)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INVB", @bitCast(invb)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "TY", out));
        try g_fused_gemv_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const ins = [_]mlx.mlx_array{ x, wq, ws };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    return y;
}

/// Experimental single-launch fused HINT8 decode GEMV (`M = 1..16`, TG SRAM FWHT per B-block).
pub fn gemvHint8Fused(x: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    if (hint8_gemv.refusal(x, wq, ws, out)) |why| {
        std.debug.print("turbonax: gemvHint8Fused refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const xs = mlx.getShape(x);
    const wqs = mlx.getShape(wq);
    const m = xs[0];
    const n = wqs[0];
    const k = xs[1];
    const f = bf64.Format.hint8(@intCast(k)).?;
    const h_blk: c_int = @intCast(f.h);
    const is_row: c_int = @intFromBool(mlx.getShape(ws).len == 1);
    return runGemvFused(x, wq, ws, m, n, h_blk, is_row, out, s);
}

/// Why `gemvHint8Argmax` refuses a call, or null when it takes it.
pub fn refusalArgmax(x: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, vocab: c_int, shards: c_int) ?[]const u8 {
    if (hint8_gemv.refusal(x, wq, ws, out)) |why| return why;
    if (vocab < 1 or vocab > mlx.getShape(wq)[0]) return "vocab must be 1..N";
    if (shards < 1 or shards > 4096) return "shards must be 1..4096";
    return null;
}

fn runBlockArgmaxReduce(
    out_v: mlx.mlx_array,
    out_i: mlx.mlx_array,
    vocab: c_int,
    m: c_int,
    num_tgs: c_int,
    shards: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const kern2 = try blockArgmaxReduceKernel();
    const key2 = BmaxReduceCfgKey{ .vocab = vocab, .m = m, .num_tgs = num_tgs, .shards = shards };
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    const cfg2 = g_bmax_reduce_cfgs.get(key2) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
        }
        const osh2 = [_]c_int{ m, shards, 4 };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh2, osh2.len, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, shards * 256, m, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "VOCAB", vocab));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NUM_TGS", num_tgs));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "SHARDS", shards));
        try g_bmax_reduce_cfgs.put(std.heap.c_allocator, key2, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const ins2 = [_]mlx.mlx_array{ out_v, out_i };
    const iv2 = mlx.mlx_vector_array_new_data(&ins2, ins2.len);
    defer _ = mlx.mlx_vector_array_free(iv2);
    var ov2 = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov2);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov2, kern2, iv2, cfg2, s));
    var pmass = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(pmass);
    try mlx.check(mlx.mlx_vector_array_get(&pmass, ov2, 0));
    return pmass;
}

/// Coalesced STEP=2-layout LM-head GEMV (`M = 1..16`) + per-block argmax + stage-2 shard reduce -> `[M, shards, 4]` f32.
/// Honors `TNX_H8_ARGMAX_M1_FAST=1|2|3` (default `0`) when `M == 1`.
pub fn gemvHint8BlockArgmax(
    x: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    out: mlx.mlx_dtype,
    vocab: c_int,
    softcap: f32,
    mask_opt: ?mlx.mlx_array,
    shards: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return gemvHint8BlockArgmaxWithFastMode(x, wq, ws, out, vocab, softcap, mask_opt, shards, null, s);
}

/// Coalesced LM-head GEMV + block argmax with explicit `fast_mode_override` (`0` = default,
/// `1` = `ROWS_SG=4, NSG=4`, `2` = `ROWS_SG=4, NSG=8`, `3` = `ROWS_SG=2, NSG=4` paired prefetch; applies when `M == 1`).
pub fn gemvHint8BlockArgmaxWithFastMode(
    x: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    out: mlx.mlx_dtype,
    vocab: c_int,
    softcap: f32,
    mask_opt: ?mlx.mlx_array,
    shards: c_int,
    fast_mode_override: ?u8,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (refusalArgmax(x, wq, ws, out, vocab, shards)) |why| {
        std.debug.print("turbonax: gemvHint8BlockArgmax refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const xs = mlx.getShape(x);
    const m = xs[0];
    const k = xs[1];
    const f = bf64.Format.hint8(@intCast(k)).?;
    const is_row = mlx.getShape(ws).len == 1;
    const b_blk = hint8_gemv.resolveRowBBlk(f, m, k, is_row);
    const x_rot = try hint8_gemv.rotateHint8XWithDtype(x, .float16, s);
    defer _ = mlx.mlx_array_free(x_rot);

    var dummy_val: bool = false;
    const has_mask = mask_opt != null;
    const mask_arr = mask_opt orelse mlx.mlx_array_new_data(&dummy_val, &.{1}, 1, .bool_);
    defer if (!has_mask) {
        _ = mlx.mlx_array_free(mask_arr);
    };
    if (has_mask and (mlx.mlx_array_dtype(mask_arr) != .bool_ or mlx.getShape(mask_arr).len != 1 or mlx.getShape(mask_arr)[0] < vocab)) {
        return error.TurboNaxBadShape;
    }

    const raw_mode: u8 = fast_mode_override orelse envArgmaxM1FastMode();
    const fast_mode: u8 = if (m == 1 and raw_mode >= 1 and raw_mode <= 3) raw_mode else 0;
    const nsg: c_int = switch (fast_mode) {
        1, 3 => 4,
        else => 8,
    };
    const rpt: c_int = switch (fast_mode) {
        1, 2 => 2,
        else => 1,
    };
    const lpr = @divExact(b_blk, 16);
    const bn = nsg * @divExact(32, lpr) * rpt;
    const tg_x = nsg * 32;
    const num_tgs = @divTrunc(vocab + bn - 1, bn);

    const kern1 = try blockArgmaxGemvKernel(is_row, fast_mode);
    const xrot_dt = mlx.mlx_array_dtype(x_rot);
    const cap_bits: u32 = if (softcap > 0.0) @bitCast(softcap) else 0;
    const inv_cap_bits: u32 = if (softcap > 0.0) @bitCast(@as(f32, 1.0) / softcap) else 0;
    const key1 = BmaxH8CfgKey{ .m = m, .b_blk = b_blk, .vocab = vocab, .num_tgs = num_tgs, .is_row = is_row, .has_mask = has_mask, .fast_mode = fast_mode, .cap_bits = cap_bits, .inv_cap_bits = inv_cap_bits, .x_dt = xrot_dt, .out_dt = out };
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    const cfg1 = g_bmax_h8_cfgs.get(key1) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
        }
        const osh_b = [_]c_int{ m, num_tgs };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh_b, osh_b.len, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh_b, osh_b.len, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, num_tgs * tg_x, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg_x, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM", m));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "B_BLK", b_blk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HAS_MASK", @intFromBool(has_mask)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "VOCAB", vocab));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NUM_TGS", num_tgs));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "SOFTCAP_BITS", @bitCast(cap_bits)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INV_SOFTCAP_BITS", @bitCast(inv_cap_bits)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", xrot_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "TY", out));
        try g_bmax_h8_cfgs.put(std.heap.c_allocator, key1, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const ins1 = [_]mlx.mlx_array{ x_rot, wq, ws, mask_arr };
    const iv1 = mlx.mlx_vector_array_new_data(&ins1, ins1.len);
    defer _ = mlx.mlx_vector_array_free(iv1);
    var ov1 = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov1);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov1, kern1, iv1, cfg1, s));
    var out_v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out_v);
    var out_i = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out_i);
    try mlx.check(mlx.mlx_vector_array_get(&out_v, ov1, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out_i, ov1, 1));

    return try runBlockArgmaxReduce(out_v, out_i, vocab, m, num_tgs, shards, s);
}

pub const Q4G64Weight = struct {
    q: mlx.mlx_array, // [N, K/2] uint8
    s: mlx.mlx_array, // [N, K/64] float16

    pub fn deinit(self: *Q4G64Weight) void {
        if (self.q.ctx != null) _ = mlx.mlx_array_free(self.q);
        if (self.s.ctx != null) _ = mlx.mlx_array_free(self.s);
        self.* = .{ .q = .{ .ctx = null }, .s = .{ .ctx = null } };
    }

    pub fn residentBytes(self: *const Q4G64Weight) u64 {
        var b: u64 = 0;
        if (self.q.ctx != null) b += @as(u64, mlx.mlx_array_size(self.q)) * @as(u64, mlx.mlx_array_itemsize(self.q));
        if (self.s.ctx != null) b += @as(u64, mlx.mlx_array_size(self.s)) * @as(u64, mlx.mlx_array_itemsize(self.s));
        return b;
    }
};

/// Quantize a block-256 HINT8 weight (`wq [N, K] int8`, `ws [K/256, N] f32`) to symmetric Q4-G64 (`[-7..+7]` + 8).
pub fn quantizeHint8ToQ4G64(
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    s: mlx.mlx_stream,
) !Q4G64Weight {
    const wqs = mlx.getShape(wq);
    const wss = mlx.getShape(ws);
    if (wqs.len != 2 or wss.len != 2) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(wq) != .int8 or mlx.mlx_array_dtype(ws) != .float32) return error.TurboNaxBadShape;
    const n = wqs[0];
    const k = wqs[1];
    if (n < 1 or k < 256 or @rem(k, 256) != 0) return error.TurboNaxBadShape;
    if (wss[0] != @divExact(k, 256) or wss[1] != n) return error.TurboNaxBadShape;

    const kern = try hint8ToQ4Kernel();
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const qsh = [_]c_int{ n, @divExact(k, 2) };
    const ssh = [_]c_int{ n, @divExact(k, 64) };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &qsh, qsh.len, .uint8));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &ssh, ssh.len, .float16));
    const total_g: u64 = @intCast(@as(i64, n) * @as(i64, @divExact(k, 64)));
    const grid_x: c_int = @intCast(((total_g + 255) / 256) * 256);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));

    const ins = [_]mlx.mlx_array{ wq, ws };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));

    var out_q = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_q);
    var out_s = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_s);
    try mlx.check(mlx.mlx_vector_array_get(&out_q, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out_s, ov, 1));
    return .{ .q = out_q, .s = out_s };
}

/// Coalesced Q4-G64 LM-head GEMV (`M = 1..16`) + per-block argmax + stage-2 shard reduce -> `[M, shards, 4]` f32.
pub fn gemvQ4G64BlockArgmax(
    x: mlx.mlx_array,
    wq_q4: mlx.mlx_array,
    ws_q4: mlx.mlx_array,
    out: mlx.mlx_dtype,
    vocab: c_int,
    softcap: f32,
    mask_opt: ?mlx.mlx_array,
    shards: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const xs = mlx.getShape(x);
    const wqs = mlx.getShape(wq_q4);
    const wss = mlx.getShape(ws_q4);
    if (xs.len != 2 or wqs.len != 2 or wss.len != 2) return error.TurboNaxBadShape;
    const m = xs[0];
    const k = xs[1];
    if (m < 1 or m > max_m or k < 256 or @rem(k, 256) != 0) return error.TurboNaxBadShape;
    if (wqs[1] != @divExact(k, 2) or wss[0] != wqs[0] or wss[1] != @divExact(k, 64)) return error.TurboNaxBadShape;
    if (vocab < 1 or vocab > wqs[0] or shards < 1) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(wq_q4) != .uint8 or mlx.mlx_array_dtype(ws_q4) != .float16) return error.TurboNaxBadShape;

    const x_rot = try hint8_gemv.rotateHint8XWithDtype(x, .float16, s);
    defer _ = mlx.mlx_array_free(x_rot);

    var dummy_val: bool = false;
    const has_mask = mask_opt != null;
    const mask_arr = mask_opt orelse mlx.mlx_array_new_data(&dummy_val, &.{1}, 1, .bool_);
    defer if (!has_mask) {
        _ = mlx.mlx_array_free(mask_arr);
    };
    if (has_mask and (mlx.mlx_array_dtype(mask_arr) != .bool_ or mlx.getShape(mask_arr).len != 1 or mlx.getShape(mask_arr)[0] < vocab)) {
        return error.TurboNaxBadShape;
    }

    const bn: c_int = 32; // NSG=8 * ROWS_SG=4
    const num_tgs = @divTrunc(vocab + bn - 1, bn);

    const kern1 = try q4BlockArgmaxGemvKernel();
    const xrot_dt = mlx.mlx_array_dtype(x_rot);
    const cap_bits: u32 = if (softcap > 0.0) @bitCast(softcap) else 0;
    const inv_cap_bits: u32 = if (softcap > 0.0) @bitCast(@as(f32, 1.0) / softcap) else 0;
    const key1 = BmaxQ4CfgKey{ .m = m, .vocab = vocab, .num_tgs = num_tgs, .has_mask = has_mask, .cap_bits = cap_bits, .inv_cap_bits = inv_cap_bits, .x_dt = xrot_dt, .out_dt = out };
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    const cfg1 = g_bmax_q4_cfgs.get(key1) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
        }
        const osh_b = [_]c_int{ m, num_tgs };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh_b, osh_b.len, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh_b, osh_b.len, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, num_tgs * 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM", m));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HAS_MASK", @intFromBool(has_mask)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "VOCAB", vocab));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NUM_TGS", num_tgs));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "SOFTCAP_BITS", @bitCast(cap_bits)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INV_SOFTCAP_BITS", @bitCast(inv_cap_bits)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", xrot_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "TY", out));
        try g_bmax_q4_cfgs.put(std.heap.c_allocator, key1, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const ins1 = [_]mlx.mlx_array{ x_rot, wq_q4, ws_q4, mask_arr };
    const iv1 = mlx.mlx_vector_array_new_data(&ins1, ins1.len);
    defer _ = mlx.mlx_vector_array_free(iv1);
    var ov1 = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov1);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov1, kern1, iv1, cfg1, s));
    var out_v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out_v);
    var out_i = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out_i);
    try mlx.check(mlx.mlx_vector_array_get(&out_v, ov1, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out_i, ov1, 1));

    return try runBlockArgmaxReduce(out_v, out_i, vocab, m, num_tgs, shards, s);
}

pub const TopKResult = struct {
    ids: mlx.mlx_array, // [M, top_k] int32
    logprobs: mlx.mlx_array, // [M, top_k] float32

    pub fn deinit(self: *TopKResult) void {
        if (self.ids.ctx != null) _ = mlx.mlx_array_free(self.ids);
        if (self.logprobs.ctx != null) _ = mlx.mlx_array_free(self.logprobs);
        self.* = .{ .ids = .{ .ctx = null }, .logprobs = .{ .ctx = null } };
    }
};

/// 2-pass fused Q4-G64 LM-head GEMV (`M = 1..16`, `top_k = 1..8`) + LogSumExp -> `(top_ids [M, top_k] i32, top_logprobs [M, top_k] f32)`.
pub fn gemvQ4G64TopK(
    x: mlx.mlx_array,
    w_q4: mlx.mlx_array,
    s_q4: mlx.mlx_array,
    out_dt: mlx.mlx_dtype,
    vocab: c_int,
    top_k: c_int,
    suppress_mask_opt: ?mlx.mlx_array,
    s: mlx.mlx_stream,
) !TopKResult {
    const xs = mlx.getShape(x);
    const wqs = mlx.getShape(w_q4);
    const wss = mlx.getShape(s_q4);
    if (xs.len != 2 or wqs.len != 2 or wss.len != 2) return error.TurboNaxBadShape;
    const m = xs[0];
    const k = xs[1];
    if (m < 1 or m > max_m or k < 256 or @rem(k, 256) != 0) return error.TurboNaxBadShape;
    if (wqs[1] != @divExact(k, 2) or wss[0] != wqs[0] or wss[1] != @divExact(k, 64)) return error.TurboNaxBadShape;
    if (vocab < 1 or vocab > wqs[0] or top_k < 1 or top_k > 8 or top_k > vocab) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w_q4) != .uint8 or mlx.mlx_array_dtype(s_q4) != .float16) return error.TurboNaxBadShape;
    if (out_dt != .bfloat16 and out_dt != .float16 and out_dt != .float32) return error.TurboNaxBadShape;

    const x_rot = try hint8_gemv.rotateHint8XWithDtype(x, .float16, s);
    defer _ = mlx.mlx_array_free(x_rot);

    var dummy_val: bool = false;
    const has_mask = suppress_mask_opt != null;
    const mask_arr = suppress_mask_opt orelse mlx.mlx_array_new_data(&dummy_val, &.{1}, 1, .bool_);
    defer if (!has_mask) {
        _ = mlx.mlx_array_free(mask_arr);
    };
    if (has_mask and (mlx.mlx_array_dtype(mask_arr) != .bool_ or mlx.getShape(mask_arr).len != 1 or mlx.getShape(mask_arr)[0] < vocab)) {
        return error.TurboNaxBadShape;
    }

    const bn: c_int = 32;
    const num_tgs = @divTrunc(vocab + bn - 1, bn);

    const kern1 = try q4TopKGemvKernel();
    const xrot_dt = mlx.mlx_array_dtype(x_rot);
    const cap_bits: u32 = 0;
    const inv_cap_bits: u32 = 0;
    const key1 = TopKQ4CfgKey{ .m = m, .top_k = top_k, .vocab = vocab, .num_tgs = num_tgs, .has_mask = has_mask, .cap_bits = cap_bits, .inv_cap_bits = inv_cap_bits, .x_dt = xrot_dt, .out_dt = out_dt };
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    const cfg1 = g_topk_q4_cfgs.get(key1) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
        }
        const osh_k = [_]c_int{ m, num_tgs, top_k };
        const osh_s = [_]c_int{ m, num_tgs };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh_k, osh_k.len, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh_k, osh_k.len, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh_s, osh_s.len, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh_s, osh_s.len, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, num_tgs * 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM", m));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", top_k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HAS_MASK", @intFromBool(has_mask)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "VOCAB", vocab));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NUM_TGS", num_tgs));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "SOFTCAP_BITS", @bitCast(cap_bits)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INV_SOFTCAP_BITS", @bitCast(inv_cap_bits)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", xrot_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "TY", out_dt));
        try g_topk_q4_cfgs.put(std.heap.c_allocator, key1, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const ins1 = [_]mlx.mlx_array{ x_rot, w_q4, s_q4, mask_arr };
    const iv1 = mlx.mlx_vector_array_new_data(&ins1, ins1.len);
    defer _ = mlx.mlx_vector_array_free(iv1);
    var ov1 = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov1);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov1, kern1, iv1, cfg1, s));

    var out_v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out_v);
    var out_i = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out_i);
    var out_max = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out_max);
    var out_sum = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out_sum);
    try mlx.check(mlx.mlx_vector_array_get(&out_v, ov1, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out_i, ov1, 1));
    try mlx.check(mlx.mlx_vector_array_get(&out_max, ov1, 2));
    try mlx.check(mlx.mlx_vector_array_get(&out_sum, ov1, 3));

    const kern2 = try q4TopKReduceKernel();
    const key2 = TopKQ4ReduceCfgKey{ .m = m, .top_k = top_k, .vocab = vocab, .num_tgs = num_tgs };
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    const cfg2 = g_topk_q4_reduce_cfgs.get(key2) orelse blk_cfg2: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
        }
        const osh_out = [_]c_int{ m, top_k };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh_out, osh_out.len, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh_out, osh_out.len, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 256, m, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", top_k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "VOCAB", vocab));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NUM_TGS", num_tgs));
        try g_topk_q4_reduce_cfgs.put(std.heap.c_allocator, key2, c);
        break :blk_cfg2 c;
    };
    _ = std.c.pthread_mutex_unlock(&g_gemv_mu);

    const ins2 = [_]mlx.mlx_array{ out_v, out_i, out_max, out_sum };
    const iv2 = mlx.mlx_vector_array_new_data(&ins2, ins2.len);
    defer _ = mlx.mlx_vector_array_free(iv2);
    var ov2 = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov2);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov2, kern2, iv2, cfg2, s));

    var top_ids = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(top_ids);
    var top_lps = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(top_lps);
    try mlx.check(mlx.mlx_vector_array_get(&top_ids, ov2, 0));
    try mlx.check(mlx.mlx_vector_array_get(&top_lps, ov2, 1));
    return .{ .ids = top_ids, .logprobs = top_lps };
}

pub const Q2G64Weight = struct {
    q: mlx.mlx_array, // [N, K/4] uint8
    s: mlx.mlx_array, // [N, K/64] float16
    b: mlx.mlx_array, // [N, K/64] float16

    pub fn deinit(self: *Q2G64Weight) void {
        if (self.q.ctx != null) _ = mlx.mlx_array_free(self.q);
        if (self.s.ctx != null) _ = mlx.mlx_array_free(self.s);
        if (self.b.ctx != null) _ = mlx.mlx_array_free(self.b);
        self.* = .{ .q = .{ .ctx = null }, .s = .{ .ctx = null }, .b = .{ .ctx = null } };
    }

    pub fn residentBytes(self: *const Q2G64Weight) u64 {
        var bytes: u64 = 0;
        if (self.q.ctx != null) bytes += @as(u64, mlx.mlx_array_size(self.q)) * @as(u64, mlx.mlx_array_itemsize(self.q));
        if (self.s.ctx != null) bytes += @as(u64, mlx.mlx_array_size(self.s)) * @as(u64, mlx.mlx_array_itemsize(self.s));
        if (self.b.ctx != null) bytes += @as(u64, mlx.mlx_array_size(self.b)) * @as(u64, mlx.mlx_array_itemsize(self.b));
        return bytes;
    }
};

/// Quantize a block-256 HINT8 weight (`wq [N, K] int8`, `ws [K/256, N] f32`) to affine Q2-G64 (`0..3`).
pub fn quantizeHint8ToQ2G64(
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    s: mlx.mlx_stream,
) !Q2G64Weight {
    const wqs = mlx.getShape(wq);
    const wss = mlx.getShape(ws);
    if (wqs.len != 2 or wss.len != 2) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(wq) != .int8 or mlx.mlx_array_dtype(ws) != .float32) return error.TurboNaxBadShape;
    const n = wqs[0];
    const k = wqs[1];
    if (n < 1 or k < 256 or @rem(k, 256) != 0) return error.TurboNaxBadShape;
    if (wss[0] != @divExact(k, 256) or wss[1] != n) return error.TurboNaxBadShape;

    const kern = try hint8ToQ2Kernel();
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const qsh = [_]c_int{ n, @divExact(k, 4) };
    const ssh = [_]c_int{ n, @divExact(k, 64) };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &qsh, qsh.len, .uint8));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &ssh, ssh.len, .float16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &ssh, ssh.len, .float16));
    const total_g: u64 = @intCast(@as(i64, n) * @as(i64, @divExact(k, 64)));
    const grid_x: c_int = @intCast(((total_g + 255) / 256) * 256);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));

    const ins = [_]mlx.mlx_array{ wq, ws };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));

    var out_q = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_q);
    var out_s = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_s);
    var out_b = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_b);
    try mlx.check(mlx.mlx_vector_array_get(&out_q, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out_s, ov, 1));
    try mlx.check(mlx.mlx_vector_array_get(&out_b, ov, 2));
    return .{ .q = out_q, .s = out_s, .b = out_b };
}

pub const Q2Pass1Out = struct {
    x_rot: mlx.mlx_array,
    out_v: mlx.mlx_array,
    out_i: mlx.mlx_array,
    out_max: mlx.mlx_array,
    out_sum: mlx.mlx_array,
    m: c_int,
    num_tgs: c_int,
    top_k_p1: c_int,
    xrot_dt: mlx.mlx_dtype,

    pub fn deinit(self: *Q2Pass1Out) void {
        if (self.x_rot.ctx != null) _ = mlx.mlx_array_free(self.x_rot);
        if (self.out_v.ctx != null) _ = mlx.mlx_array_free(self.out_v);
        if (self.out_i.ctx != null) _ = mlx.mlx_array_free(self.out_i);
        if (self.out_max.ctx != null) _ = mlx.mlx_array_free(self.out_max);
        if (self.out_sum.ctx != null) _ = mlx.mlx_array_free(self.out_sum);
    }
};

fn q2StageXMode(m: c_int, k: c_int, mode_override: ?u8) u8 {
    if (k > 2048) return 0;
    const mode: u8 = mode_override orelse blk_m: {
        const raw = std.c.getenv("TNX_Q2_STAGE_X_MODE") orelse break :blk_m 0;
        const parsed = std.fmt.parseInt(u8, std.mem.sliceTo(raw, 0), 10) catch 0;
        break :blk_m parsed;
    };
    return switch (mode) {
        1 => if (m <= 7) 1 else if (m <= 8) 2 else 0,
        2 => if (m <= 3) 1 else if (m <= 8) 2 else 0,
        else => if (m <= 3) 1 else 0,
    };
}

pub fn q2Pass1Scan(
    x: mlx.mlx_array,
    q2_w: mlx.mlx_array,
    q2_s: mlx.mlx_array,
    q2_b: mlx.mlx_array,
    out_dt: mlx.mlx_dtype,
    vocab: c_int,
    top_k_p1_in: ?c_int,
    need_lse: bool,
    suppress_mask_opt: ?mlx.mlx_array,
    s: mlx.mlx_stream,
) !Q2Pass1Out {
    return q2Pass1ScanWithStageX(x, q2_w, q2_s, q2_b, out_dt, vocab, top_k_p1_in, need_lse, suppress_mask_opt, null, s);
}

pub fn q2Pass1ScanWithStageX(
    x: mlx.mlx_array,
    q2_w: mlx.mlx_array,
    q2_s: mlx.mlx_array,
    q2_b: mlx.mlx_array,
    out_dt: mlx.mlx_dtype,
    vocab: c_int,
    top_k_p1_in: ?c_int,
    need_lse: bool,
    suppress_mask_opt: ?mlx.mlx_array,
    stage_x_mode_override: ?u8,
    s: mlx.mlx_stream,
) !Q2Pass1Out {
    const xs = mlx.getShape(x);
    if (xs.len != 2) return error.TurboNaxBadShape;
    const m = xs[0];
    const k = xs[1];
    const stage_x = q2StageXMode(m, k, stage_x_mode_override);
    const sum64_tg = (k <= 2048);
    return q2Pass1ScanImpl(x, q2_w, q2_s, q2_b, out_dt, vocab, top_k_p1_in, need_lse, suppress_mask_opt, stage_x, sum64_tg, s);
}

const RotQ2I8Out = struct {
    x_rot: mlx.mlx_array,
    xq: mlx.mlx_array,
    xs_sum: mlx.mlx_array,
};

fn rotateHint8WithQ2G64Quant(
    x: mlx.mlx_array,
    h_blk: c_int,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !RotQ2I8Out {
    const xs = mlx.getShape(x);
    if (xs.len != 2) return error.TurboNaxBadShape;
    const m = xs[0];
    const k = xs[1];
    if (m < 1 or (h_blk != 64 and h_blk != 128 and h_blk != 256) or k < h_blk or @rem(k, h_blk) != 0 or k > max_k) {
        return error.TurboNaxBadShape;
    }
    if (out_dt != .bfloat16 and out_dt != .float16 and out_dt != .float32) return error.TurboNaxBadShape;

    const kern = try rotQ2I8Kernel(mlx.mlx_array_dtype(x));
    const nb = @divExact(k, h_blk);
    const ng64 = @divExact(k, 64);
    const invb: u32 = @bitCast(bf64.invSqrt(@intCast(h_blk)));
    const key = RotQ2I8CfgKey{ .m = m, .k = k, .h_blk = h_blk, .invb = invb, .out_dt = out_dt };
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    const cfg = g_rot_q2_i8_cfgs.get(key) orelse blk_rc: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ m, k }, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ m, k }, 2, .int8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ ng64, m, 2 }, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divTrunc(nb + 3, 4) * 128, m, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "H_BLK", h_blk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INVB", @bitCast(invb)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OT", out_dt));
        try g_rot_q2_i8_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_rc c;
    };
    _ = std.c.pthread_mutex_unlock(&g_gemv_mu);

    const ins = [_]mlx.mlx_array{x};
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));

    var x_rot = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(x_rot);
    var xq = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(xq);
    var xs_sum = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(xs_sum);
    try mlx.check(mlx.mlx_vector_array_get(&x_rot, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&xq, ov, 1));
    try mlx.check(mlx.mlx_vector_array_get(&xs_sum, ov, 2));
    return .{ .x_rot = x_rot, .xq = xq, .xs_sum = xs_sum };
}

fn q2Pass1ScanImpl(
    x: mlx.mlx_array,
    q2_w: mlx.mlx_array,
    q2_s: mlx.mlx_array,
    q2_b: mlx.mlx_array,
    out_dt: mlx.mlx_dtype,
    vocab: c_int,
    top_k_p1_in: ?c_int,
    need_lse: bool,
    suppress_mask_opt: ?mlx.mlx_array,
    stage_x: u8,
    sum64_tg: bool,
    s: mlx.mlx_stream,
) !Q2Pass1Out {
    const xs = mlx.getShape(x);
    const wqs = mlx.getShape(q2_w);
    const wss = mlx.getShape(q2_s);
    const wbs = mlx.getShape(q2_b);
    if (xs.len != 2 or wqs.len != 2 or wss.len != 2 or wbs.len != 2) return error.TurboNaxBadShape;
    const m = xs[0];
    const k = xs[1];
    if (m < 1 or m > q2_max_m or k < 256 or @rem(k, 256) != 0) return error.TurboNaxBadShape;
    if (stage_x > 2 or (stage_x == 1 and (m > 7 or k > 2048)) or (stage_x == 2 and (m > 8 or k > 2048))) return error.TurboNaxBadShape;
    if (sum64_tg and k > 2048) return error.TurboNaxBadShape;
    if (wqs[1] != @divExact(k, 4) or wss[0] != wqs[0] or wss[1] != @divExact(k, 64) or wbs[0] != wqs[0] or wbs[1] != @divExact(k, 64)) return error.TurboNaxBadShape;
    if (vocab < 1 or vocab > wqs[0]) return error.TurboNaxBadShape;
    if (top_k_p1_in) |tk| {
        if (tk < 1 or tk > 32) return error.TurboNaxBadShape;
    }
    if (mlx.mlx_array_dtype(q2_w) != .uint8 or mlx.mlx_array_dtype(q2_s) != .float16 or mlx.mlx_array_dtype(q2_b) != .float16) return error.TurboNaxBadShape;
    if (out_dt != .bfloat16 and out_dt != .float16 and out_dt != .float32) return error.TurboNaxBadShape;

    const bn128_tgs = @divTrunc(vocab + 127, 128);
    const top_k_p1_128: c_int = top_k_p1_in orelse if (bn128_tgs >= 8) 4 else 32;
    const cap_bits: u32 = 0;
    const inv_cap_bits: u32 = 0;
    const is_wide = (m > max_m);
    const x_in_dt = mlx.mlx_array_dtype(x);
    const x_rot_ok = (x_in_dt == .bfloat16 or x_in_dt == .float16 or x_in_dt == .float32);
    const use_wide_nax_i8 = is_wide and q2WideNaxI8Enabled() and x_rot_ok and (@rem(k, 64) == 0) and (top_k_p1_128 <= 16) and sdk.mlx_device.naxAvailable();

    var xq_i8_opt: ?mlx.mlx_array = null;
    defer if (xq_i8_opt) |arr| {
        _ = mlx.mlx_array_free(arr);
    };
    var xs_sum_opt: ?mlx.mlx_array = null;
    defer if (xs_sum_opt) |arr| {
        _ = mlx.mlx_array_free(arr);
    };

    const x_rot = if (use_wide_nax_i8) blk_rot_i8: {
        const f = bf64.Format.hint8(@intCast(k)) orelse return error.TurboNaxBadShape;
        const rq = try rotateHint8WithQ2G64Quant(x, @intCast(f.h), .float16, s);
        xq_i8_opt = rq.xq;
        xs_sum_opt = rq.xs_sum;
        break :blk_rot_i8 rq.x_rot;
    } else if (m <= max_m)
        try hint8_gemv.rotateHint8XWithDtype(x, .float16, s)
    else blk_rot: {
        const f = bf64.Format.hint8(@intCast(k)) orelse return error.TurboNaxBadShape;
        break :blk_rot try hint8_gemv.rotateHint8(x, @intCast(f.h), .float16, s);
    };
    errdefer _ = mlx.mlx_array_free(x_rot);

    var dummy_val: bool = false;
    const has_mask = suppress_mask_opt != null;
    const mask_arr = suppress_mask_opt orelse mlx.mlx_array_new_data(&dummy_val, &.{1}, 1, .bool_);
    defer if (!has_mask) {
        _ = mlx.mlx_array_free(mask_arr);
    };
    if (has_mask and (mlx.mlx_array_dtype(mask_arr) != .bool_ or mlx.getShape(mask_arr).len != 1 or mlx.getShape(mask_arr)[0] < vocab)) {
        return error.TurboNaxBadShape;
    }

    const xrot_dt = mlx.mlx_array_dtype(x_rot);
    const m128_req = q2WideNaxM128Mode();
    const bn64_tgs = @divTrunc(vocab + 63, 64);
    const top_k_p1_64: c_int = top_k_p1_in orelse if (bn64_tgs >= 8) 4 else 32;
    const m128_base_ok = (m > 64) and !use_wide_nax_i8 and (@rem(k, 64) == 0) and (xrot_dt == .float16) and sdk.mlx_device.naxAvailable();
    const use_wide_nax_m128_mode: u8 = if (m128_base_ok and m128_req == 2 and top_k_p1_64 <= 16)
        2
    else if (m128_base_ok and m128_req == 1 and top_k_p1_128 <= 16)
        1
    else
        0;
    const use_wide_nax_m128 = (use_wide_nax_m128_mode != 0);
    const bn: c_int = if (use_wide_nax_m128_mode == 2) 64 else 128;
    const num_tgs = @divTrunc(vocab + bn - 1, bn);
    const top_k_p1: c_int = top_k_p1_in orelse if (num_tgs >= 8) 4 else 32;
    const top_k_p1_is_1 = (top_k_p1 == 1 and !need_lse);
    const use_wide_nax = is_wide and !use_wide_nax_i8 and !use_wide_nax_m128 and q2WideNaxEnabled() and (@rem(k, 64) == 0) and (top_k_p1 <= 16) and (xrot_dt == .float16) and sdk.mlx_device.naxAvailable();
    const wide_reg_w = is_wide and !use_wide_nax_i8 and !use_wide_nax_m128 and !use_wide_nax and m <= 128 and sum64_tg and k <= 2048 and top_k_p1 <= 8;
    const wide_cap: c_int = if (m <= 80) 80 else 128;
    const max_tiles_i8: u8 = if (use_wide_nax_i8) (if (m <= 32) 2 else if (m <= 48) 3 else 4) else 0;
    const tg_threads: c_int = if (use_wide_nax_m128_mode == 1) 256 else if (use_wide_nax_m128_mode == 2 or use_wide_nax_i8 or use_wide_nax) 128 else 256;

    const kern1 = if (use_wide_nax_i8)
        try q2Top32WideNaxI8Kernel(need_lse, top_k_p1_is_1, max_tiles_i8)
    else if (use_wide_nax_m128)
        try q2Top32WideNaxM128Kernel(need_lse, top_k_p1_is_1, use_wide_nax_m128_mode)
    else if (use_wide_nax)
        try q2Top32WideNaxKernel(need_lse, top_k_p1_is_1)
    else if (is_wide)
        try q2Top32WideGemvKernel(need_lse, top_k_p1_is_1, wide_reg_w, sum64_tg)
    else
        try q2Top32GemvKernel(need_lse, top_k_p1_is_1, stage_x, sum64_tg);
    const key1 = TopKQ2CfgKey{
        .m = m,
        .vocab = vocab,
        .num_tgs = num_tgs,
        .top_k_p1 = top_k_p1,
        .has_mask = has_mask,
        .need_lse = need_lse,
        .stage_x = if (use_wide_nax_i8 or use_wide_nax_m128 or use_wide_nax) 0 else stage_x,
        .sum64_tg = if (use_wide_nax_i8 or use_wide_nax_m128 or use_wide_nax) false else sum64_tg,
        .wide_reg_w = wide_reg_w,
        .wide_nax = use_wide_nax,
        .wide_nax_m128 = use_wide_nax_m128_mode,
        .wide_nax_i8 = use_wide_nax_i8,
        .max_tiles = max_tiles_i8,
        .cap_bits = cap_bits,
        .inv_cap_bits = inv_cap_bits,
        .x_dt = xrot_dt,
        .out_dt = out_dt,
    };
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    const cfg1 = g_topk_q2_cfgs.get(key1) orelse blk_cfg1: {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
        }
        const osh_k = [_]c_int{ m, num_tgs, top_k_p1 };
        const osh_s = [_]c_int{ m, num_tgs };
        const osh_v = if (top_k_p1_is_1) osh_s[0..2] else osh_k[0..3];
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, osh_v.ptr, osh_v.len, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, osh_v.ptr, osh_v.len, .int32));
        if (need_lse) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &osh_s, osh_s.len, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &osh_s, osh_s.len, .float32));
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, num_tgs * tg_threads, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg_threads, 1, 1));
        if (!is_wide) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM", m));
        } else if (wide_reg_w) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "WIDE_CAP", wide_cap));
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HAS_MASK", @intFromBool(has_mask)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "VOCAB", vocab));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NUM_TGS", num_tgs));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TOP_K_P1", top_k_p1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SOFTCAP_BITS", @bitCast(cap_bits)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "INV_SOFTCAP_BITS", @bitCast(inv_cap_bits)));
        if (!use_wide_nax_i8) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "XT", xrot_dt));
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "TY", out_dt));
        try g_topk_q2_cfgs.put(std.heap.c_allocator, key1, cfg);
        break :blk_cfg1 cfg;
    };
    _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const ins1_i8 = [_]mlx.mlx_array{ xq_i8_opt orelse x_rot, xs_sum_opt orelse x_rot, q2_w, q2_s, q2_b, mask_arr };
    const ins1_f16 = [_]mlx.mlx_array{ x_rot, q2_w, q2_s, q2_b, mask_arr };
    const iv1 = if (use_wide_nax_i8)
        mlx.mlx_vector_array_new_data(&ins1_i8, ins1_i8.len)
    else
        mlx.mlx_vector_array_new_data(&ins1_f16, ins1_f16.len);
    defer _ = mlx.mlx_vector_array_free(iv1);
    var ov1 = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov1);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov1, kern1, iv1, cfg1, s));

    var out_v = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_v);
    var out_i = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_i);
    try mlx.check(mlx.mlx_vector_array_get(&out_v, ov1, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out_i, ov1, 1));
    var out_max = mlx.mlx_array{ .ctx = null };
    var out_sum = mlx.mlx_array{ .ctx = null };
    if (need_lse) {
        out_max = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out_max);
        out_sum = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out_sum);
        try mlx.check(mlx.mlx_vector_array_get(&out_max, ov1, 2));
        try mlx.check(mlx.mlx_vector_array_get(&out_sum, ov1, 3));
    }
    return .{
        .x_rot = x_rot,
        .out_v = out_v,
        .out_i = out_i,
        .out_max = out_max,
        .out_sum = out_sum,
        .m = m,
        .num_tgs = num_tgs,
        .top_k_p1 = top_k_p1,
        .xrot_dt = xrot_dt,
    };
}

pub fn q2Top32RerankPass2(
    p1: *const Q2Pass1Out,
    h8_q: mlx.mlx_array,
    h8_s: mlx.mlx_array,
    out_dt: mlx.mlx_dtype,
    vocab: c_int,
    top_k: c_int,
    need_lse: bool,
    s: mlx.mlx_stream,
) !mlx.mlx_vector_array {
    return q2Top32RerankPass2WithOpts(p1, h8_q, h8_s, out_dt, vocab, top_k, need_lse, need_lse, s);
}

pub fn q2Top32RerankPass2WithOpts(
    p1: *const Q2Pass1Out,
    h8_q: mlx.mlx_array,
    h8_s: mlx.mlx_array,
    out_dt: mlx.mlx_dtype,
    vocab: c_int,
    top_k: c_int,
    need_lse: bool,
    return_topk: bool,
    s: mlx.mlx_stream,
) !mlx.mlx_vector_array {
    const wqs = mlx.getShape(p1.x_rot);
    const h8qs = mlx.getShape(h8_q);
    const h8ss = mlx.getShape(h8_s);
    const k = wqs[1];
    if (vocab < 1 or h8qs.len != 2 or h8qs[1] != k or h8qs[0] < vocab) return error.TurboNaxBadShape;
    if (p1.top_k_p1 < 1 or p1.top_k_p1 > 32) return error.TurboNaxBadShape;
    const eff_return_topk = need_lse or return_topk;
    if (eff_return_topk and (top_k < 1 or top_k > 32 or top_k > vocab)) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(h8_q) != .int8 or mlx.mlx_array_dtype(h8_s) != .float32) return error.TurboNaxBadShape;
    const is_row = (h8ss.len == 1 and h8ss[0] == h8qs[0]);
    if (!is_row and (h8ss.len != 2 or h8ss[0] != @divExact(k, 256) or h8ss[1] != h8qs[0])) return error.TurboNaxBadShape;

    const cap_bits: u32 = 0;
    const inv_cap_bits: u32 = 0;
    const kern2 = try q2Top32RerankKernelWithOpts(is_row, need_lse, eff_return_topk);
    const key2 = Top32RerankCfgKey{
        .m = p1.m,
        .top_k = top_k,
        .vocab = vocab,
        .num_tgs = p1.num_tgs,
        .top_k_p1 = p1.top_k_p1,
        .is_row = is_row,
        .need_lse = need_lse,
        .return_topk = eff_return_topk,
        .cap_bits = cap_bits,
        .inv_cap_bits = inv_cap_bits,
        .x_dt = p1.xrot_dt,
        .out_dt = out_dt,
    };
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    const cfg2 = g_top32_rerank_cfgs.get(key2) orelse blk_cfg2: {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
        }
        if (eff_return_topk) {
            const osh_out = [_]c_int{ p1.m, top_k };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &osh_out, osh_out.len, .int32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &osh_out, osh_out.len, .float32));
        } else {
            const osh_arg = [_]c_int{p1.m};
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &osh_arg, osh_arg.len, .int32));
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 256, p1.m, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "VOCAB", vocab));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NUM_TGS", p1.num_tgs));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TOP_K_P1", p1.top_k_p1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TOPK", top_k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SOFTCAP_BITS", @bitCast(cap_bits)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "INV_SOFTCAP_BITS", @bitCast(inv_cap_bits)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "XT", p1.xrot_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "TY", out_dt));
        try g_top32_rerank_cfgs.put(std.heap.c_allocator, key2, cfg);
        break :blk_cfg2 cfg;
    };
    _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const ins_lse = [_]mlx.mlx_array{ p1.x_rot, h8_q, h8_s, p1.out_v, p1.out_i, p1.out_max, p1.out_sum };
    const ins_nolse = [_]mlx.mlx_array{ p1.x_rot, h8_q, h8_s, p1.out_v, p1.out_i };
    const iv2 = if (need_lse)
        mlx.mlx_vector_array_new_data(&ins_lse, ins_lse.len)
    else
        mlx.mlx_vector_array_new_data(&ins_nolse, ins_nolse.len);
    defer _ = mlx.mlx_vector_array_free(iv2);
    var ov2 = mlx.mlx_vector_array_new();
    errdefer _ = mlx.mlx_vector_array_free(ov2);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov2, kern2, iv2, cfg2, s));
    return ov2;
}

/// Coarse-to-fine Q2-G64 top-32 scan + exact HINT8 32-row rerank (`M = 1..q2_max_m`, `top_k = 1..32`).
/// When `need_lse` is true, `TopKResult.logprobs` holds true full-vocab log-probabilities (`logit - lse`);
/// when `need_lse` is false, Pass 1 & Pass 2 skip all `exp()`/LSE work and `TopKResult.logprobs` holds exact
/// HINT8 reranked raw logits (valid for greedy/Viterbi and shift-invariant top-K softmax).
pub fn gemvQ2G64Top32RerankHint8WithOpts(
    x: mlx.mlx_array,
    q2_w: mlx.mlx_array,
    q2_s: mlx.mlx_array,
    q2_b: mlx.mlx_array,
    h8_q: mlx.mlx_array,
    h8_s: mlx.mlx_array,
    out_dt: mlx.mlx_dtype,
    vocab: c_int,
    top_k: c_int,
    need_lse: bool,
    suppress_mask_opt: ?mlx.mlx_array,
    s: mlx.mlx_stream,
) !TopKResult {
    if (top_k < 1 or top_k > 32 or top_k > vocab) return error.TurboNaxBadShape;
    if (mlx.getShape(h8_q).len != 2 or mlx.getShape(q2_w).len != 2 or mlx.getShape(h8_q)[0] != mlx.getShape(q2_w)[0]) return error.TurboNaxBadShape;
    var p1 = try q2Pass1Scan(x, q2_w, q2_s, q2_b, out_dt, vocab, null, need_lse, suppress_mask_opt, s);
    defer p1.deinit();

    const ov2 = try q2Top32RerankPass2WithOpts(&p1, h8_q, h8_s, out_dt, vocab, top_k, need_lse, true, s);
    defer _ = mlx.mlx_vector_array_free(ov2);

    var top_ids = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(top_ids);
    var top_lps = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(top_lps);
    try mlx.check(mlx.mlx_vector_array_get(&top_ids, ov2, 0));
    try mlx.check(mlx.mlx_vector_array_get(&top_lps, ov2, 1));
    return .{ .ids = top_ids, .logprobs = top_lps };
}

/// Coarse-to-fine Q2-G64 top-32 scan + exact HINT8 32-row rerank (`M = 1..q2_max_m`, `top_k = 1..32`, with LSE).
pub fn gemvQ2G64Top32RerankHint8(
    x: mlx.mlx_array,
    q2_w: mlx.mlx_array,
    q2_s: mlx.mlx_array,
    q2_b: mlx.mlx_array,
    h8_q: mlx.mlx_array,
    h8_s: mlx.mlx_array,
    out_dt: mlx.mlx_dtype,
    vocab: c_int,
    top_k: c_int,
    suppress_mask_opt: ?mlx.mlx_array,
    s: mlx.mlx_stream,
) !TopKResult {
    return gemvQ2G64Top32RerankHint8WithOpts(x, q2_w, q2_s, q2_b, h8_q, h8_s, out_dt, vocab, top_k, true, suppress_mask_opt, s);
}

/// Coarse-to-fine Q2-G64 top-32 scan + exact HINT8 32-row rerank without LSE (`M = 1..q2_max_m`, `top_k = 1..32`).
/// Skips all Pass 1 & Pass 2 `exp()`/LSE work; returns exact HINT8 reranked raw logits in `TopKResult.logprobs`.
pub fn gemvQ2G64Top32RerankHint8NoLse(
    x: mlx.mlx_array,
    q2_w: mlx.mlx_array,
    q2_s: mlx.mlx_array,
    q2_b: mlx.mlx_array,
    h8_q: mlx.mlx_array,
    h8_s: mlx.mlx_array,
    out_dt: mlx.mlx_dtype,
    vocab: c_int,
    top_k: c_int,
    suppress_mask_opt: ?mlx.mlx_array,
    s: mlx.mlx_stream,
) !TopKResult {
    return gemvQ2G64Top32RerankHint8WithOpts(x, q2_w, q2_s, q2_b, h8_q, h8_s, out_dt, vocab, top_k, false, suppress_mask_opt, s);
}

/// Coarse-to-fine Q2-G64 top-32 + exact HINT8 32-row rerank greedy argmax (`M = 1..q2_max_m`) -> `[M]` int32 (no LSE).
pub fn greedyArgmaxQ2G64RerankHint8(
    x: mlx.mlx_array,
    q2_w: mlx.mlx_array,
    q2_s: mlx.mlx_array,
    q2_b: mlx.mlx_array,
    h8_q: mlx.mlx_array,
    h8_s: mlx.mlx_array,
    out_dt: mlx.mlx_dtype,
    vocab: c_int,
    suppress_mask_opt: ?mlx.mlx_array,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (mlx.getShape(h8_q).len != 2 or mlx.getShape(q2_w).len != 2 or mlx.getShape(h8_q)[0] != mlx.getShape(q2_w)[0]) return error.TurboNaxBadShape;
    var p1 = try q2Pass1Scan(x, q2_w, q2_s, q2_b, out_dt, vocab, null, false, suppress_mask_opt, s);
    defer p1.deinit();

    const ov2 = try q2Top32RerankPass2(&p1, h8_q, h8_s, out_dt, vocab, 1, false, s);
    defer _ = mlx.mlx_vector_array_free(ov2);

    var top_ids = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(top_ids);
    try mlx.check(mlx.mlx_vector_array_get(&top_ids, ov2, 0));
    return top_ids;
}

/// Fast no-rerank Q2-G64 greedy argmax (`M = 1..q2_max_m`) -> `[M]` int32 (Pass 1 TOP_K_P1=1 + 1-pass argmax merge, 0 HINT8 reads).
pub fn greedyArgmaxQ2G64Fast(
    x: mlx.mlx_array,
    q2_w: mlx.mlx_array,
    q2_s: mlx.mlx_array,
    q2_b: mlx.mlx_array,
    out_dt: mlx.mlx_dtype,
    vocab: c_int,
    suppress_mask_opt: ?mlx.mlx_array,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    var p1 = try q2Pass1Scan(x, q2_w, q2_s, q2_b, out_dt, vocab, 1, false, suppress_mask_opt, s);
    defer p1.deinit();

    const kern2 = try q2FastArgmaxReduceKernel();
    const key2 = Q2FastReduceCfgKey{ .m = p1.m, .vocab = vocab, .num_tgs = p1.num_tgs };
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    const cfg2 = g_q2_fast_reduce_cfgs.get(key2) orelse blk_cfg2: {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
        }
        const osh_out = [_]c_int{p1.m};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &osh_out, osh_out.len, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 256, p1.m, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "VOCAB", vocab));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NUM_TGS", p1.num_tgs));
        try g_q2_fast_reduce_cfgs.put(std.heap.c_allocator, key2, cfg);
        break :blk_cfg2 cfg;
    };
    _ = std.c.pthread_mutex_unlock(&g_gemv_mu);

    const ins2 = [_]mlx.mlx_array{ p1.out_v, p1.out_i };
    const iv2 = mlx.mlx_vector_array_new_data(&ins2, ins2.len);
    defer _ = mlx.mlx_vector_array_free(iv2);
    var ov2 = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov2);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov2, kern2, iv2, cfg2, s));

    var top_ids = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(top_ids);
    try mlx.check(mlx.mlx_vector_array_get(&top_ids, ov2, 0));
    return top_ids;
}

/// Fused SwiGLU + splitmix64 + FWHT256 + HINT8 block-256 GEMV (`M = 1..4`, `K = 512`):
/// `x_gu [M, 1024]`, `wq [N, 512] int8`, block-major `ws [2, N] f32` -> `y [M, N]`.
pub fn gemvHint8SwigluRotInput(
    x_gu: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    out: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const xqs = mlx.getShape(x_gu);
    const wqs = mlx.getShape(wq);
    const wss = mlx.getShape(ws);
    if (xqs.len != 2 or wqs.len != 2 or wss.len != 2) return error.TurboNaxBadShape;
    const m = xqs[0];
    const k_gu = xqs[1];
    const n = wqs[0];
    const k = wqs[1];
    if (m < 1 or m > 4 or n < 1 or k != 512 or k_gu != 1024) return error.TurboNaxBadShape;
    if (wss[0] != 2 or wss[1] != n) return error.TurboNaxBadShape;
    const x_dt = mlx.mlx_array_dtype(x_gu);
    if ((x_dt != .bfloat16 and x_dt != .float16 and x_dt != .float32) or
        mlx.mlx_array_dtype(wq) != .int8 or mlx.mlx_array_dtype(ws) != .float32)
    {
        return error.TurboNaxBadShape;
    }
    if (out != .bfloat16 and out != .float16 and out != .float32) return error.TurboNaxBadShape;

    const kern = try swigluGemvKernel();
    const key = SwigluGemvCfgKey{ .m = m, .n = n, .x_dt = x_dt, .out_dt = out };
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    const cfg = g_swiglu_gemv_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
        }
        const osh = [_]c_int{ m, n };
        const n_blocks = @divTrunc(n + 7, 8);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, osh.len, out));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM", m));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", x_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "TY", out));
        try g_swiglu_gemv_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_gemv_mu);

    const ins = [_]mlx.mlx_array{ x_gu, wq, ws };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    return y;
}

fn isValidQ4FloatDt(dt: mlx.mlx_dtype) bool {
    return dt == .bfloat16 or dt == .float16 or dt == .float32;
}

/// Why `gemvQ4G64PreRotated` refuses a call, or null when it takes it.
pub fn refusalQ4G64PreRotated(
    x_rot: mlx.mlx_array,
    w: mlx.mlx_array,
    scales: mlx.mlx_array,
    biases: mlx.mlx_array,
    out_dt: mlx.mlx_dtype,
) ?[]const u8 {
    const xs = mlx.getShape(x_rot);
    const ws = mlx.getShape(w);
    const ss = mlx.getShape(scales);
    const bs = mlx.getShape(biases);
    if (xs.len != 2 or ws.len != 2 or ss.len != 2 or bs.len != 2) return "x_rot, w, scales, biases must be 2D";
    const m = xs[0];
    const k = xs[1];
    const n = ws[0];
    if (m < 1 or m > max_m) return "M must be 1 to 16";
    if (n < 1) return "N must be at least 1";
    if (k < 256 or @rem(k, 256) != 0 or k > max_k) return "K must be a multiple of 256 from 256 to 65536";
    if (ws[1] != @divExact(k, 8)) return "w must be [N, K/8]";
    const ng64 = @divExact(k, 64);
    if (ss[0] != n or ss[1] != ng64 or bs[0] != n or bs[1] != ng64) return "scales and biases must be [N, K/64]";
    if (!isValidQ4FloatDt(mlx.mlx_array_dtype(x_rot))) return "x_rot must be bf16, f16, or f32";
    if (mlx.mlx_array_dtype(w) != .uint32) return "w must be uint32";
    if (!isValidQ4FloatDt(mlx.mlx_array_dtype(scales)) or !isValidQ4FloatDt(mlx.mlx_array_dtype(biases))) {
        return "scales and biases must be bf16, f16, or f32";
    }
    if (!isValidQ4FloatDt(out_dt)) return "out_dt must be bf16, f16, or f32";
    if (@divTrunc(@as(i64, n) + 15, 16) * 128 > std.math.maxInt(c_int)) return "grid is too large";
    return null;
}

/// Coalesced multi-row affine Q4-G64 GEMV (`M = 1..16`, `K % 256 == 0`):
/// reads MLX affine Q4-G64 `w [N, K/8]` uint32 + `scales [N, K/64]` + `biases [N, K/64]` via coalesced 16B `uint4` loads,
/// staging `x_rot` (and `x_sum64` when `<= 16 KB` TG SMEM) in TG SRAM when `M * K * 2 <= 16384`.
pub fn gemvQ4G64PreRotated(
    x_rot: mlx.mlx_array, // [M, K] bfloat16/float16/float32 (M = 1..16, K % 256 == 0)
    w: mlx.mlx_array, // [N, K/8] uint32 MLX affine Q4-G64
    scales: mlx.mlx_array, // [N, K/64] bfloat16/float16/float32
    biases: mlx.mlx_array, // [N, K/64] bfloat16/float16/float32
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (refusalQ4G64PreRotated(x_rot, w, scales, biases, out_dt)) |why| {
        std.debug.print("turbonax: gemvQ4G64PreRotated refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const xs = mlx.getShape(x_rot);
    const ws = mlx.getShape(w);
    const m = xs[0];
    const k = xs[1];
    const n = ws[0];
    const x_dt = mlx.mlx_array_dtype(x_rot);
    const s_dt = mlx.mlx_array_dtype(scales);
    const b_dt = mlx.mlx_array_dtype(biases);

    const x_bytes: i64 = @as(i64, m) * @as(i64, k) * 2;
    const sum_bytes: i64 = @as(i64, m) * @as(i64, @divExact(k, 64)) * 4;
    const mode_idx: u8 = if (x_dt == .float32 or x_bytes > 16384)
        0
    else if (x_bytes + sum_bytes <= 16384)
        2
    else
        1;

    const kern = try q4G64GemvKernel(mode_idx);
    const key = Q4G64GemvCfgKey{
        .m = m,
        .n = n,
        .k = k,
        .mode_idx = mode_idx,
        .x_dt = x_dt,
        .s_dt = s_dt,
        .b_dt = b_dt,
        .out_dt = out_dt,
    };
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    const cfg = g_q4_g64_gemv_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
        }
        const osh = [_]c_int{ m, n };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, osh.len, out_dt));
        const bn: c_int = 16;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divTrunc(n + bn - 1, bn) * 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM", m));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_DIM", k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", x_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "ST", s_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "BT", b_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "TY", out_dt));
        try g_q4_g64_gemv_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_gemv_mu);

    const ins = [_]mlx.mlx_array{ x_rot, w, scales, biases };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    return y;
}

// ── The hardware NAX W8A16 GEMV (`M = 1..16`, bf16 pre-rotated activations x int8 RF weights) ──

fn w8a16HwKernel(bn: c_int, ks: c_int) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const slot_idx: usize = @intFromBool(bn == 32 and ks == 4);
    const slot = &w8a16_hw_kernels[slot_idx];
    if (slot.*) |kern| return kern;
    const names = [2][*:0]const u8{ "tnx_hint8_w8a16_hw_bn64_ks2", "tnx_hint8_w8a16_hw_bn32_ks4" };
    const srcs = [2][*:0]const u8{ SRC_W8A16_HW_BN64_KS2, SRC_W8A16_HW_BN32_KS4 };
    const kern = try newKernelWithHeader(names[slot_idx], &.{ "x_rot", "wq", "ws" }, &.{"y"}, srcs[slot_idx], HEADER);
    slot.* = kern;
    return kern;
}

fn validW8a16HwCfg(bn: c_int, ks: c_int) bool {
    return (bn == 64 and ks == 2) or (bn == 32 and ks == 4);
}

fn runW8a16Hw(ins: []const mlx.mlx_array, m: c_int, n: c_int, out: mlx.mlx_dtype, bn: c_int, ks: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const kern = try w8a16HwKernel(bn, ks);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const osh = [_]c_int{ m, n };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &osh, osh.len, out));
    const grid_tgs = @divTrunc(n + bn - 1, bn);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_tgs * 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", out));
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    return y;
}

/// Why `gemvHint8W8a16HwPreRotated` refuses a call, or null when it takes it.
pub fn refusalW8a16HwPreRotated(x_rot: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype) ?[]const u8 {
    if (mlx.mlx_array_dtype(x_rot) != .bfloat16) return "x_rot must be bf16";
    const xs = mlx.getShape(x_rot);
    const wqs = mlx.getShape(wq);
    if (xs.len != 2 or wqs.len != 2 or xs[1] != wqs[1]) return "x_rot and wq must be [M, K] and [N, K]";
    const m = xs[0];
    const n = wqs[0];
    const k = xs[1];
    if (m < 1 or m > max_m) return "M must be 1 to 16";
    if (n < 1) return "N must be at least 1";
    if (k < 64 or @rem(k, 64) != 0 or k > max_k) return "K must be a multiple of 64 from 64 to 65536";
    if (mlx.mlx_array_dtype(wq) != .int8) return "wq must be int8";
    if (mlx.mlx_array_dtype(ws) != .float32) return "ws must be f32";
    const wss = mlx.getShape(ws);
    if (wss.len != 1 or wss[0] != n) return "ws must be [N]";
    if (out != .bfloat16 and out != .float16 and out != .float32) return "the output must be bf16, f16 or f32";
    if (@divTrunc(@as(i64, n) + 31, 32) * 128 > std.math.maxInt(c_int)) return "the grid is too large";
    return null;
}

/// Direct hardware `tensor<device bfloat> x tensor<device int8_t> -> float` W8A16 NAX GEMV (`M = 1..16`) over
/// pre-rotated `x_rot [M, K]` (`bfloat16`), `wq [N, K]` (`int8`), and `ws [N]` (`f32`).
/// Supported `(bn, ks)`: `(64, 2)` or `(32, 4)`. Caller frees the returned `[M, N]` array.
pub fn gemvHint8W8a16HwPreRotated(
    x_rot: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    out: mlx.mlx_dtype,
    bn: c_int,
    ks: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (!validW8a16HwCfg(bn, ks)) {
        std.debug.print("turbonax: gemvHint8W8a16HwPreRotated refused: (bn, ks) must be (64, 2) or (32, 4)\n", .{});
        return error.TurboNaxBadShape;
    }
    if (refusalW8a16HwPreRotated(x_rot, wq, ws, out)) |why| {
        std.debug.print("turbonax: gemvHint8W8a16HwPreRotated refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const xs = mlx.getShape(x_rot);
    const wqs = mlx.getShape(wq);
    return runW8a16Hw(&.{ x_rot, wq, ws }, xs[0], wqs[0], out, bn, ks, s);
}

/// Why `gemmI8NarrowB256F` refuses a call, or null when it takes it.
/// Expects B256F `xs [M, K/256]` and block-major `ws [K/256, N]`.
pub fn refusalGemmI8NarrowB256F(xq: mlx.mlx_array, xs: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, bn: c_int, nsg: c_int) ?[]const u8 {
    if (bn != 32 and bn != 64) return "BN must be 32 or 64";
    if (nsg != 2 and nsg != 4) return "NSG must be 2 or 4";
    const xqs = mlx.getShape(xq);
    const wqs = mlx.getShape(wq);
    if (xqs.len != 2 or wqs.len != 2 or xqs[1] != wqs[1]) return "xq and wq must be [M, K] and [N, K]";
    const m = xqs[0];
    const n = wqs[0];
    const k = xqs[1];
    if (m < 1 or m > narrow_max_m) return "M must be 1 to 32";
    if (n < bn or @rem(n, bn) != 0) return "N must be a positive multiple of BN";
    if (k < 256 or @rem(k, 256) != 0 or k > max_k) return "K must be a multiple of 256 from 256 to 65536";
    if (mlx.mlx_array_dtype(xq) != .int8 or mlx.mlx_array_dtype(wq) != .int8) return "xq and wq must be int8";
    if (mlx.mlx_array_dtype(xs) != .float32 or mlx.mlx_array_dtype(ws) != .float32) return "xs and ws must be f32";
    const xss = mlx.getShape(xs);
    const wss = mlx.getShape(ws);
    const nb = @divExact(k, 256);
    if (xss.len != 2 or xss[0] != m or xss[1] != nb) return "xs must be [M, K/256]";
    if (wss.len != 2 or wss[0] != nb or wss[1] != n) return "ws must be [K/256, N]";
    if (out != .bfloat16 and out != .float16 and out != .float32) return "the output must be bf16, f16 or f32";
    const tm: i64 = @divTrunc(m + 15, 16);
    const tn: i64 = @divExact(n, bn);
    if (tm * tn * @as(i64, nsg) * 32 > std.math.maxInt(c_int)) return "the grid is too large";
    return null;
}

/// Narrow M=1..32 INT8xINT8 NAX GEMM (`16 x BN`, `BN = 32|64`, `NSG = 2|4`) for block-major `ws [K/256, N]`.
pub fn gemmI8NarrowB256F(xq: mlx.mlx_array, xs: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, bn: c_int, nsg: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    if (refusalGemmI8NarrowB256F(xq, xs, wq, ws, out, bn, nsg)) |why| {
        std.debug.print("turbonax: gemmI8NarrowB256F refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const xqs = mlx.getShape(xq);
    const wqs = mlx.getShape(wq);
    const m = xqs[0];
    const n = wqs[0];
    const kern = try narrowBlkMajGemmKernel(bn, nsg);
    const key = NarrowCfgKey{ .m = m, .n = n, .bn = bn, .nsg = nsg, .is_block = true, .out_dt = out };
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    const cfg = g_narrow_b256f_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
        }
        const osh = [_]c_int{ m, n };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, osh.len, out));
        const tm: c_int = @divTrunc(m + 15, 16);
        const tn: c_int = @divExact(n, bn);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, tm * tn * nsg * 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nsg * 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out));
        try g_narrow_b256f_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const ins = [_]mlx.mlx_array{ xq, wq, xs, ws };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    return y;
}

/// Why `gemvI8B256SmallM` refuses a call, or null when it takes it.
pub fn refusalGemvI8B256SmallM(xq: mlx.mlx_array, xs: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype) ?[]const u8 {
    const xqs = mlx.getShape(xq);
    const wqs = mlx.getShape(wq);
    if (xqs.len != 2 or wqs.len != 2 or xqs[1] != wqs[1]) return "xq and wq must be [M, K] and [N, K]";
    const m = xqs[0];
    const n = wqs[0];
    const k = xqs[1];
    if (m < 1 or m > max_m) return "M must be 1 to 16";
    if (n < 1) return "N must be at least 1";
    if (k < 256 or @rem(k, 256) != 0 or k > max_k) return "K must be a multiple of 256 from 256 to 65536";
    if (mlx.mlx_array_dtype(xq) != .int8 or mlx.mlx_array_dtype(wq) != .int8) return "xq and wq must be int8";
    if (mlx.mlx_array_dtype(xs) != .float32 or mlx.mlx_array_dtype(ws) != .float32) return "xs and ws must be f32";
    const xss = mlx.getShape(xs);
    const wss = mlx.getShape(ws);
    const nb = @divExact(k, 256);
    if (xss.len != 2 or xss[0] != m or xss[1] != nb) return "xs must be [M, K/256]";
    if (wss.len != 2 or wss[0] != nb or wss[1] != n) return "ws must be [K/256, N]";
    if (out != .bfloat16 and out != .float16 and out != .float32) return "the output must be bf16, f16 or f32";
    return null;
}

/// Small-M (1..16) W8A8 SIMD GEMV (`int8 x int8 -> int32` per 256-block) over `xq [M, K]` int8,
/// `xs [M, K/256]` f32, `wq [N, K]` int8, and block-major `ws [K/256, N]` f32.
pub fn gemvI8B256SmallM(xq: mlx.mlx_array, xs: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, nsg: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    if (nsg != 2 and nsg != 4) return error.TurboNaxBadShape;
    if (refusalGemvI8B256SmallM(xq, xs, wq, ws, out)) |why| {
        std.debug.print("turbonax: gemvI8B256SmallM refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const xqs = mlx.getShape(xq);
    const wqs = mlx.getShape(wq);
    const m = xqs[0];
    const n = wqs[0];
    const kern = try gemvI8B256Kernel(nsg);
    const key = GemvI8SmCfgKey{ .m = m, .n = n, .nsg = nsg, .out_dt = out };
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    const cfg = g_gemv_i8_sm_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
        }
        const osh = [_]c_int{ m, n };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, osh.len, out));
        const bn: c_int = nsg * 2;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divTrunc(n + bn - 1, bn) * nsg * 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nsg * 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM", m));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "TY", out));
        try g_gemv_i8_sm_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const ins = [_]mlx.mlx_array{ xq, wq, xs, ws };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    return y;
}

// ── The fused M = 1..16 narrow NAX GEMM (`gemmI8NarrowFused`, `NARROW_OP == 3`) ──

const SRC_NARROW_FUSED: [*:0]const u8 = "#define NARROW_OP 3\n#define NSG 4\n" ++ NARROW_SOURCE;

pub const narrow_fused_max_m: c_int = 16;

pub const narrow_fused_nsg: c_int = 4;

pub const narrow_fused_max_k: c_int = 65536;

var g_narrow_fused_mu: std.c.pthread_mutex_t = .{};

var narrow_fused_kernels: [3]?mlx.mlx_fast_metal_kernel = .{ null, null, null };

const NarrowFusedCfgKey = struct { m: c_int, n: c_int, out: mlx.mlx_dtype };

var g_narrow_fused_cfgs: std.AutoHashMapUnmanaged(NarrowFusedCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};

fn narrowFusedKernel(in_dt: mlx.mlx_dtype) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_narrow_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_narrow_fused_mu);
    const idx: usize = switch (in_dt) {
        .bfloat16 => 0,
        .float16 => 1,
        .float32 => 2,
        else => return error.TurboNaxBadShape,
    };
    if (narrow_fused_kernels[idx]) |kern| return kern;
    const names = [3][*:0]const u8{
        "tnx_gemm_i8_narrow_fused_bf16",
        "tnx_gemm_i8_narrow_fused_f16",
        "tnx_gemm_i8_narrow_fused_f32",
    };
    const kern = try newKernelWithHeader(
        names[idx],
        &.{ "x", "wq", "ws" },
        &.{"y"},
        SRC_NARROW_FUSED,
        HEADER,
    );
    narrow_fused_kernels[idx] = kern;
    return kern;
}

/// Why `gemmI8NarrowFused` refuses a call, or null when it takes it.
pub fn refusalGemmI8NarrowFused(x: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype) ?[]const u8 {
    const xsh = mlx.getShape(x);
    const wqs = mlx.getShape(wq);
    if (xsh.len != 2 or wqs.len != 2 or xsh[1] != wqs[1]) return "x and wq must be [M, K] and [N, K]";
    const m = xsh[0];
    const n = wqs[0];
    const k = xsh[1];
    if (m < 1 or m > narrow_fused_max_m) return "M must be 1 to 16";
    if (n < 64 or @rem(n, 64) != 0) return "N must be a positive multiple of 64";
    if (k < 256 or @rem(k, 256) != 0 or k > narrow_fused_max_k) return "K must be a multiple of 256 from 256 to 65536";
    const xdt = mlx.mlx_array_dtype(x);
    if (xdt != .bfloat16 and xdt != .float16 and xdt != .float32) return "x must be bf16, f16 or f32";
    if (mlx.mlx_array_dtype(wq) != .int8) return "wq must be int8";
    if (mlx.mlx_array_dtype(ws) != .float32) return "ws must be f32";
    const wss = mlx.getShape(ws);
    if (wss.len != 1 or wss[0] != n) return "ws must be [N]";
    if (out != .bfloat16 and out != .float16 and out != .float32) return "the output must be bf16, f16 or f32";
    const tn: i64 = @divExact(n, 64);
    if (tn * narrow_fused_nsg * 32 > std.math.maxInt(c_int)) return "the grid is too large";
    return null;
}

/// Single-launch fused H=256 rotation + per-256-block INT8 activation quantization + `16 x 64` NAX GEMM
/// for `1 <= M <= 16` against RF weights (`wq [N, K]` int8, `ws [N]` f32, `K % 256 == 0`, `N % 64 == 0`).
/// Caller frees the returned `[M, N]` array.
pub fn gemmI8NarrowFused(x: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    if (refusalGemmI8NarrowFused(x, wq, ws, out)) |why| {
        std.debug.print("turbonax: gemmI8NarrowFused refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const xsh = mlx.getShape(x);
    const wqs = mlx.getShape(wq);
    const m = xsh[0];
    const n = wqs[0];
    const kern = try narrowFusedKernel(mlx.mlx_array_dtype(x));
    const key = NarrowFusedCfgKey{ .m = m, .n = n, .out = out };
    _ = std.c.pthread_mutex_lock(&g_narrow_fused_mu);
    const cfg = g_narrow_fused_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_narrow_fused_mu);
        }
        const osh = [_]c_int{ m, n };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, osh.len, out));
        const tn: c_int = @divExact(n, 64);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, tn * narrow_fused_nsg * 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, narrow_fused_nsg * 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out));
        const max_m_t: c_int = if (m <= 8) 8 else 16;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "MAX_M", max_m_t));
        try g_narrow_fused_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_narrow_fused_mu);
    const ins = [_]mlx.mlx_array{ x, wq, ws };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    return y;
}

// ── Parity & Microbench for TNX_H8_ARGMAX_M1_FAST & TNX_H8_GEMV_FAST ──

fn nowMsDecode() f64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) / 1_000_000.0;
}

fn checkArgmaxFastCase(
    n_cnt: usize,
    vocab_cnt: usize,
    k_cnt: usize,
    softcap: f32,
    use_mask: bool,
    run_bench: bool,
    seed: u64,
    s: mlx.mlx_stream,
) !bool {
    const alloc = std.heap.c_allocator;
    const nb = k_cnt / 256;
    const x_buf = try alloc.alloc(f32, k_cnt);
    defer alloc.free(x_buf);
    const wq_buf = try alloc.alloc(i8, n_cnt * k_cnt);
    defer alloc.free(wq_buf);
    const ws_buf = try alloc.alloc(f32, nb * n_cnt);
    defer alloc.free(ws_buf);

    var prng = std.Random.DefaultPrng.init(seed);
    prng.fill(std.mem.sliceAsBytes(wq_buf));
    const rng = prng.random();
    for (x_buf) |*xv| xv.* = rng.floatNorm(f32) * 0.5;
    for (ws_buf) |*wv| wv.* = 0.004 + 0.012 * rng.float(f32);

    const x_f32 = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ 1, @intCast(k_cnt) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_f32);
    var x_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_bf16);
    try mlx.check(mlx.mlx_astype(&x_bf16, x_f32, .bfloat16, s));

    const wq_arr = mlx.mlx_array_new_data(wq_buf.ptr, &[_]c_int{ @intCast(n_cnt), @intCast(k_cnt) }, 2, .int8);
    defer _ = mlx.mlx_array_free(wq_arr);
    const ws_arr = mlx.mlx_array_new_data(ws_buf.ptr, &[_]c_int{ @intCast(nb), @intCast(n_cnt) }, 2, .float32);
    defer _ = mlx.mlx_array_free(ws_arr);

    const mask_buf: ?[]bool = if (use_mask) try alloc.alloc(bool, vocab_cnt) else null;
    defer if (mask_buf) |mb| alloc.free(mb);
    if (mask_buf) |mb| {
        for (mb, 0..) |*mv, idx| mv.* = (idx % 7 == 0);
    }
    const mask_opt: ?mlx.mlx_array = if (mask_buf) |mb|
        mlx.mlx_array_new_data(mb.ptr, &[_]c_int{@intCast(vocab_cnt)}, 1, .bool_)
    else
        null;
    defer if (mask_opt) |ma| {
        _ = mlx.mlx_array_free(ma);
    };

    const ev_in = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ x_bf16, wq_arr, ws_arr }, 3);
    defer _ = mlx.mlx_vector_array_free(ev_in);
    try mlx.check(mlx.mlx_eval(ev_in));
    if (mask_opt) |ma| try mlx.check(mlx.mlx_array_eval(ma));

    const pm_ref = try gemvHint8BlockArgmaxWithFastMode(x_bf16, wq_arr, ws_arr, .bfloat16, @intCast(vocab_cnt), softcap, mask_opt, 1, 0, s);
    defer _ = mlx.mlx_array_free(pm_ref);
    try mlx.check(mlx.mlx_array_eval(pm_ref));
    const ref_p = (mlx.mlx_array_data_float32(pm_ref) orelse return error.NoHostData)[0..4];
    const ref_val = ref_p[0];
    const ref_val_bits: u32 = @bitCast(ref_val);
    const ref_idx_bits: u32 = @bitCast(ref_p[3]);
    const ref_idx: i32 = @bitCast(ref_idx_bits);

    const bytes: f64 = @as(f64, @floatFromInt(vocab_cnt * k_cnt)) +
        @as(f64, @floatFromInt(nb * vocab_cnt * 4)) +
        @as(f64, @floatFromInt(k_cnt * 2));

    var all_ok = true;
    for ([_]u8{ 0, 1, 2, 3 }) |mode| {
        var exact = true;
        if (mode != 0) {
            const pm_got = try gemvHint8BlockArgmaxWithFastMode(x_bf16, wq_arr, ws_arr, .bfloat16, @intCast(vocab_cnt), softcap, mask_opt, 1, mode, s);
            defer _ = mlx.mlx_array_free(pm_got);
            try mlx.check(mlx.mlx_array_eval(pm_got));
            const got_p = (mlx.mlx_array_data_float32(pm_got) orelse return error.NoHostData)[0..4];
            const got_val_bits: u32 = @bitCast(got_p[0]);
            const got_idx_bits: u32 = @bitCast(got_p[3]);
            exact = (got_val_bits == ref_val_bits) and (got_idx_bits == ref_idx_bits);
            if (!exact) {
                all_ok = false;
                const got_idx: i32 = @bitCast(got_idx_bits);
                std.debug.print("[hint8_decode] ARGMAX PARITY FAIL {d}x{d} vocab={d} mode={d}: ref=({d}, 0x{x}) got=({d}, 0x{x})\n", .{
                    n_cnt, k_cnt, vocab_cnt, mode, ref_idx, ref_val_bits, got_idx, got_val_bits,
                });
            }
        }
        if (run_bench) {
            const warm: usize = 2;
            const iters: usize = 5;
            for (0..warm) |_| {
                const pw = try gemvHint8BlockArgmaxWithFastMode(x_bf16, wq_arr, ws_arr, .bfloat16, @intCast(vocab_cnt), softcap, mask_opt, 1, mode, s);
                try mlx.check(mlx.mlx_array_eval(pw));
                _ = mlx.mlx_array_free(pw);
            }
            const t0 = nowMsDecode();
            for (0..iters) |_| {
                const pt = try gemvHint8BlockArgmaxWithFastMode(x_bf16, wq_arr, ws_arr, .bfloat16, @intCast(vocab_cnt), softcap, mask_opt, 1, mode, s);
                try mlx.check(mlx.mlx_array_eval(pt));
                _ = mlx.mlx_array_free(pt);
            }
            const ms = (nowMsDecode() - t0) / @as(f64, @floatFromInt(iters));
            const gb_s = bytes / (ms * 1_000_000.0);
            std.debug.print("[hint8_decode] argmax M=1 {d}x{d} mode={d}: {d:.3} ms ({d:.1} GB/s, {d:.1}% 819GB/s) idx={d} val={d:.4} exact={s}\n", .{
                vocab_cnt, k_cnt, mode, ms, gb_s, 100.0 * gb_s / 819.0, ref_idx, ref_val, if (exact) "yes" else "NO",
            });
        }
    }
    return all_ok;
}

fn compareDecodeOutputs(a_arr: mlx.mlx_array, b_arr: mlx.mlx_array, out_dt: mlx.mlx_dtype, count: usize) !struct { max_abs: f64, bit_diffs: usize } {
    var max_abs: f64 = 0.0;
    var bit_diffs: usize = 0;
    if (out_dt == .float32) {
        const pa = (mlx.mlx_array_data_float32(a_arr) orelse return error.NoHostData)[0..count];
        const pb = (mlx.mlx_array_data_float32(b_arr) orelse return error.NoHostData)[0..count];
        for (0..count) |idx| {
            if (@as(u32, @bitCast(pa[idx])) != @as(u32, @bitCast(pb[idx]))) bit_diffs += 1;
            const d = @abs(@as(f64, pa[idx]) - @as(f64, pb[idx]));
            if (d > max_abs) max_abs = d;
        }
    } else {
        const pa = (mlx.mlx_array_data_bfloat16(a_arr) orelse return error.NoHostData)[0..count];
        const pb = (mlx.mlx_array_data_bfloat16(b_arr) orelse return error.NoHostData)[0..count];
        for (0..count) |idx| {
            if (pa[idx] != pb[idx]) bit_diffs += 1;
            const fa: f32 = @bitCast(@as(u32, pa[idx]) << 16);
            const fb: f32 = @bitCast(@as(u32, pb[idx]) << 16);
            const d = @abs(@as(f64, fa) - @as(f64, fb));
            if (d > max_abs) max_abs = d;
        }
    }
    return .{ .max_abs = max_abs, .bit_diffs = bit_diffs };
}

fn checkDecodeStep2FastShape(
    n_cnt: usize,
    k_cnt: usize,
    out_dt: mlx.mlx_dtype,
    ms_list: []const usize,
    seed: u64,
    s: mlx.mlx_stream,
) !bool {
    const alloc = std.heap.c_allocator;
    const nb = k_cnt / 256;
    const wq_buf = try alloc.alloc(i8, n_cnt * k_cnt);
    defer alloc.free(wq_buf);
    const ws_buf = try alloc.alloc(f32, nb * n_cnt);
    defer alloc.free(ws_buf);

    var prng = std.Random.DefaultPrng.init(seed);
    prng.fill(std.mem.sliceAsBytes(wq_buf));
    const rng = prng.random();
    for (ws_buf) |*wv| wv.* = 0.004 + 0.012 * rng.float(f32);

    const wq_arr = mlx.mlx_array_new_data(wq_buf.ptr, &[_]c_int{ @intCast(n_cnt), @intCast(k_cnt) }, 2, .int8);
    defer _ = mlx.mlx_array_free(wq_arr);
    const ws_arr = mlx.mlx_array_new_data(ws_buf.ptr, &[_]c_int{ @intCast(nb), @intCast(n_cnt) }, 2, .float32);
    defer _ = mlx.mlx_array_free(ws_arr);

    const dt_label: []const u8 = if (out_dt == .float32) "f32" else "bf16";
    const out_elem_bytes: f64 = if (out_dt == .float32) 4.0 else 2.0;

    var all_ok = true;
    for (ms_list) |m_cnt| {
        const x_buf = try alloc.alloc(f32, m_cnt * k_cnt);
        defer alloc.free(x_buf);
        for (x_buf) |*xv| xv.* = rng.floatNorm(f32) * 0.5;

        const x_f32 = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_cnt), @intCast(k_cnt) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_f32);
        var x_bf16 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_bf16);
        try mlx.check(mlx.mlx_astype(&x_bf16, x_f32, .bfloat16, s));
        const x_rot = try hint8_gemv.rotateHint8X(x_bf16, s);
        defer _ = mlx.mlx_array_free(x_rot);

        const ev_in = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ x_rot, wq_arr, ws_arr }, 3);
        defer _ = mlx.mlx_vector_array_free(ev_in);
        try mlx.check(mlx.mlx_eval(ev_in));

        const y_ref = try gemvHint8PreRotatedWithFastMode(x_rot, wq_arr, ws_arr, out_dt, 0, s);
        defer _ = mlx.mlx_array_free(y_ref);
        try mlx.check(mlx.mlx_array_eval(y_ref));

        const bytes: f64 = @as(f64, @floatFromInt(n_cnt * k_cnt)) +
            @as(f64, @floatFromInt(nb * n_cnt * 4)) +
            @as(f64, @floatFromInt(m_cnt * k_cnt * 2)) +
            @as(f64, @floatFromInt(m_cnt * n_cnt)) * out_elem_bytes;

        for ([_]u8{ 0, 1, 2, 3, 4 }) |mode| {
            var max_abs: f64 = 0.0;
            var bit_diffs: usize = 0;
            if (mode != 0) {
                const y_got = try gemvHint8PreRotatedWithFastMode(x_rot, wq_arr, ws_arr, out_dt, mode, s);
                defer _ = mlx.mlx_array_free(y_got);
                try mlx.check(mlx.mlx_array_eval(y_got));
                const st = try compareDecodeOutputs(y_ref, y_got, out_dt, m_cnt * n_cnt);
                max_abs = st.max_abs;
                bit_diffs = st.bit_diffs;
                if (max_abs > 1e-5 or (mode == 4 and bit_diffs != 0)) {
                    all_ok = false;
                    std.debug.print("[hint8_decode] STEP2 PARITY FAIL M={d} {d}x{d} ({s}) mode={d}: max_abs={e:.3} bit_diffs={d}\n", .{
                        m_cnt, n_cnt, k_cnt, dt_label, mode, max_abs, bit_diffs,
                    });
                }
            }
            const warm: usize = 2;
            const iters: usize = 5;
            for (0..warm) |_| {
                const yw = try gemvHint8PreRotatedWithFastMode(x_rot, wq_arr, ws_arr, out_dt, mode, s);
                try mlx.check(mlx.mlx_array_eval(yw));
                _ = mlx.mlx_array_free(yw);
            }
            const t0 = nowMsDecode();
            for (0..iters) |_| {
                const yt = try gemvHint8PreRotatedWithFastMode(x_rot, wq_arr, ws_arr, out_dt, mode, s);
                try mlx.check(mlx.mlx_array_eval(yt));
                _ = mlx.mlx_array_free(yt);
            }
            const ms = (nowMsDecode() - t0) / @as(f64, @floatFromInt(iters));
            const gb_s = bytes / (ms * 1_000_000.0);
            std.debug.print("[hint8_decode] step2 M={d} {d}x{d} ({s}) mode={d}: {d:.3} ms ({d:.1} GB/s, {d:.1}% 819GB/s) max_abs={e:.2} bit_diffs={d}\n", .{
                m_cnt, n_cnt, k_cnt, dt_label, mode, ms, gb_s, 100.0 * gb_s / 819.0, max_abs, bit_diffs,
            });
        }
    }
    return all_ok;
}

/// The GPU suite's entry point: `runParityTests` on the default GPU stream.
pub fn suiteParity() !void {
    return runParityTests(mlx.gpuStream());
}

/// Parity + microbench suite for `TNX_H8_ARGMAX_M1_FAST=1,2,3` (`248320x2048` M=1 exact bit-for-bit argmax
/// + masked/softcap edge case) and `TNX_H8_GEMV_FAST=1,2,3,4` (both `hint8_decode` STEP=2 and `hint8_gemv` STEP=2
/// on `248320x2048` f32, `12288x2048` bf16, `2048x4096` bf16 at `M=1,4,8`).
pub fn runParityTests(s: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    var ok = true;
    ok = (try checkArgmaxFastCase(100, 97, 2048, 30.0, true, false, 0xA101, s)) and ok;
    ok = (try checkArgmaxFastCase(248320, 248320, 2048, 0.0, false, true, 0xA201, s)) and ok;
    const ms_all = [_]usize{ 1, 4, 8 };
    ok = (try checkDecodeStep2FastShape(12288, 2048, .bfloat16, &ms_all, 0xB101, s)) and ok;
    ok = (try checkDecodeStep2FastShape(2048, 4096, .bfloat16, &ms_all, 0xB102, s)) and ok;
    ok = (try checkDecodeStep2FastShape(248320, 2048, .float32, &ms_all, 0xB103, s)) and ok;
    try hint8_gemv.runParityTests(s);
    std.debug.print("gpu-nax hint8_decode: TNX_H8_ARGMAX_M1_FAST & TNX_H8_GEMV_FAST parity & bench -> {s}\n", .{
        if (ok) "ok" else "FAIL",
    });
    if (!ok) return error.ParityTestFailed;
}

fn cosineF32(a: []const f32, b: []const f32) f64 {
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |av, bv| {
        const fa: f64 = av;
        const fb: f64 = bv;
        dot += fa * fb;
        na += fa * fa;
        nb += fb * fb;
    }
    return dot / (@sqrt(na * nb) + 1e-30);
}

fn evalQ2Pass1Out(p: *const Q2Pass1Out, need_lse: bool) !void {
    var buf: [4]mlx.mlx_array = .{ p.out_v, p.out_i, p.out_max, p.out_sum };
    const n_arr: usize = if (need_lse) 4 else 2;
    const ev = mlx.mlx_vector_array_new_data(&buf, n_arr);
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_eval(ev));
}

fn checkQ2Pass1Parity(
    ref: *const Q2Pass1Out,
    got: *const Q2Pass1Out,
    need_lse: bool,
    exact_ids: bool,
    label: []const u8,
) !bool {
    try evalQ2Pass1Out(ref, need_lse);
    try evalQ2Pass1Out(got, need_lse);
    const n_ms: usize = @intCast(@as(i64, ref.m) * @as(i64, ref.num_tgs));
    const n_vi: usize = if (ref.top_k_p1 == 1 and !need_lse)
        n_ms
    else
        @intCast(@as(i64, ref.m) * @as(i64, ref.num_tgs) * @as(i64, ref.top_k_p1));
    const rv = (mlx.mlx_array_data_float32(ref.out_v) orelse return error.NoHostData)[0..n_vi];
    const gv = (mlx.mlx_array_data_float32(got.out_v) orelse return error.NoHostData)[0..n_vi];
    const ri = (mlx.mlx_array_data_int32(ref.out_i) orelse return error.NoHostData)[0..n_vi];
    const gi = (mlx.mlx_array_data_int32(got.out_i) orelse return error.NoHostData)[0..n_vi];

    for (rv, gv) |r_val, g_val| {
        if (!std.math.isFinite(r_val) or !std.math.isFinite(g_val)) {
            std.debug.print("[hint8_decode] {s}: non-finite out_v\n", .{label});
            return false;
        }
    }
    const cos_v = cosineF32(rv, gv);
    var id_diffs: usize = 0;
    for (ri, gi) |r_id, g_id| {
        if (r_id != g_id) id_diffs += 1;
    }
    var cos_max: f64 = 1.0;
    var cos_sum: f64 = 1.0;
    var cos_lse: f64 = 1.0;
    var max_abs_lse: f64 = 0.0;
    var max_rel_lse: f64 = 0.0;
    if (need_lse) {
        const rm = (mlx.mlx_array_data_float32(ref.out_max) orelse return error.NoHostData)[0..n_ms];
        const gm = (mlx.mlx_array_data_float32(got.out_max) orelse return error.NoHostData)[0..n_ms];
        const rs = (mlx.mlx_array_data_float32(ref.out_sum) orelse return error.NoHostData)[0..n_ms];
        const gs = (mlx.mlx_array_data_float32(got.out_sum) orelse return error.NoHostData)[0..n_ms];
        cos_max = cosineF32(rm, gm);
        cos_sum = cosineF32(rs, gs);
        const alloc = std.heap.c_allocator;
        const lse_r = try alloc.alloc(f32, n_ms);
        defer alloc.free(lse_r);
        const lse_g = try alloc.alloc(f32, n_ms);
        defer alloc.free(lse_g);
        for (0..n_ms) |i| {
            const lr: f32 = rm[i] + @log(rs[i]);
            const lg: f32 = gm[i] + @log(gs[i]);
            lse_r[i] = lr;
            lse_g[i] = lg;
            const diff = @abs(@as(f64, lr) - @as(f64, lg));
            max_abs_lse = @max(max_abs_lse, diff);
            max_rel_lse = @max(max_rel_lse, diff / @max(1.0, @abs(@as(f64, lr))));
        }
        cos_lse = cosineF32(lse_r, lse_g);
    }
    const ok = std.math.isFinite(cos_v) and cos_v >= 0.99999 and
        std.math.isFinite(cos_max) and cos_max >= 0.99999 and
        std.math.isFinite(cos_lse) and cos_lse >= 0.99999 and
        std.math.isFinite(max_rel_lse) and max_rel_lse <= 1e-2 and
        (!exact_ids or (std.math.isFinite(cos_sum) and cos_sum >= 0.99999 and
            std.math.isFinite(max_abs_lse) and max_abs_lse <= 1e-4 and id_diffs == 0));
    if (!ok) {
        std.debug.print(
            "[hint8_decode] {s} FAIL: cos_v={d:.7} cos_max={d:.7} cos_sum={d:.7} cos_lse={d:.7} max_abs_lse={e:.3} max_rel_lse={e:.3} id_diffs={d}/{d}\n",
            .{ label, cos_v, cos_max, cos_sum, cos_lse, max_abs_lse, max_rel_lse, id_diffs, n_vi },
        );
    }
    return ok;
}

/// Parity regression test for `q2Pass1Scan` / `q2Pass1ScanWithStageX` (`HINT8_STEP == 15`)
/// across `stage_x={0,1,2}`, `need_lse={false,true}`, `top_k_p1={1,4}`, `sum64_tg`, and `k={2048,2560}`.
pub fn runBugfixQ2StageXParity(s: mlx.mlx_stream) !void {
    const alloc = std.heap.c_allocator;
    const vocab: usize = 1000;
    var all_ok = true;

    for ([_]usize{ 2048, 2560 }) |k_cnt| {
        const nb = k_cnt / 256;
        const wq_buf = try alloc.alloc(i8, vocab * k_cnt);
        defer alloc.free(wq_buf);
        const ws_buf = try alloc.alloc(f32, nb * vocab);
        defer alloc.free(ws_buf);

        var prng = std.Random.DefaultPrng.init(0xD15EA5E0 + k_cnt);
        prng.fill(std.mem.sliceAsBytes(wq_buf));
        const rng = prng.random();
        for (ws_buf) |*wv| wv.* = 0.005 + 0.015 * rng.float(f32);

        const h8_q = mlx.mlx_array_new_data(wq_buf.ptr, &[_]c_int{ @intCast(vocab), @intCast(k_cnt) }, 2, .int8);
        defer _ = mlx.mlx_array_free(h8_q);
        const h8_s = mlx.mlx_array_new_data(ws_buf.ptr, &[_]c_int{ @intCast(nb), @intCast(vocab) }, 2, .float32);
        defer _ = mlx.mlx_array_free(h8_s);
        const ev_w = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ h8_q, h8_s }, 2);
        defer _ = mlx.mlx_vector_array_free(ev_w);
        try mlx.check(mlx.mlx_eval(ev_w));

        var q2w = try quantizeHint8ToQ2G64(h8_q, h8_s, s);
        defer q2w.deinit();
        const ev_q2 = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ q2w.q, q2w.s, q2w.b }, 3);
        defer _ = mlx.mlx_vector_array_free(ev_q2);
        try mlx.check(mlx.mlx_eval(ev_q2));

        const m_cases: []const usize = if (k_cnt == 2048) &[_]usize{ 1, 4, 8 } else &[_]usize{4};
        for (m_cases) |m_cnt| {
            const x_buf = try alloc.alloc(f32, m_cnt * k_cnt);
            defer alloc.free(x_buf);
            for (x_buf) |*xv| xv.* = rng.floatNorm(f32) * 0.3;
            const x_f32 = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_cnt), @intCast(k_cnt) }, 2, .float32);
            defer _ = mlx.mlx_array_free(x_f32);
            var x_bf16 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x_bf16);
            try mlx.check(mlx.mlx_astype(&x_bf16, x_f32, .bfloat16, s));
            try mlx.check(mlx.mlx_array_eval(x_bf16));

            for ([_]bool{ false, true }) |need_lse| {
                for ([_]c_int{ 1, 4 }) |top_k_p1| {
                    var ref_p1 = try q2Pass1ScanImpl(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, @intCast(vocab), top_k_p1, need_lse, null, 0, false, s);
                    defer ref_p1.deinit();

                    if (k_cnt == 2048) {
                        var ref_sg = try q2Pass1ScanImpl(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, @intCast(vocab), top_k_p1, need_lse, null, 0, true, s);
                        defer ref_sg.deinit();
                        all_ok = (try checkQ2Pass1Parity(&ref_p1, &ref_sg, need_lse, false, "k=2048 sx=0 sum64=1 vs 0")) and all_ok;

                        if (m_cnt == 1) {
                            for ([_]u8{ 1, 2 }) |sx_val| {
                                for ([_]bool{ false, true }) |sg_val| {
                                    var got_p1 = try q2Pass1ScanImpl(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, @intCast(vocab), top_k_p1, need_lse, null, sx_val, sg_val, s);
                                    defer got_p1.deinit();
                                    const base_ref: *const Q2Pass1Out = if (sg_val) &ref_sg else &ref_p1;
                                    all_ok = (try checkQ2Pass1Parity(base_ref, &got_p1, need_lse, true, "m=1 explicit stage_x")) and all_ok;
                                }
                            }
                            var sx_def = try q2Pass1ScanWithStageX(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, @intCast(vocab), top_k_p1, need_lse, null, null, s);
                            defer sx_def.deinit();
                            all_ok = (try checkQ2Pass1Parity(&ref_sg, &sx_def, need_lse, true, "m=1 q2Pass1ScanWithStageX")) and all_ok;
                        } else {
                            const sx_modes: []const u8 = if (m_cnt == 4) &[_]u8{ 0, 1, 2 } else &[_]u8{ 0, 2 };
                            for (sx_modes) |sx_m| {
                                var got_sx = try q2Pass1ScanWithStageX(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, @intCast(vocab), top_k_p1, need_lse, null, sx_m, s);
                                defer got_sx.deinit();
                                all_ok = (try checkQ2Pass1Parity(&ref_sg, &got_sx, need_lse, true, "m=4/8 q2Pass1ScanWithStageX")) and all_ok;
                            }
                        }
                    } else {
                        var got_k2560 = try q2Pass1ScanWithStageX(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, @intCast(vocab), top_k_p1, need_lse, null, null, s);
                        defer got_k2560.deinit();
                        all_ok = (try checkQ2Pass1Parity(&ref_p1, &got_k2560, need_lse, true, "k=2560 q2Pass1ScanWithStageX")) and all_ok;
                    }
                }
            }

            const fast_ids = try greedyArgmaxQ2G64Fast(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, @intCast(vocab), null, s);
            defer _ = mlx.mlx_array_free(fast_ids);
            var ref_arg = try q2Pass1ScanImpl(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, @intCast(vocab), 1, false, null, 0, k_cnt <= 2048, s);
            defer ref_arg.deinit();
            try evalQ2Pass1Out(&ref_arg, false);
            try mlx.check(mlx.mlx_array_eval(fast_ids));
            const fid_p = (mlx.mlx_array_data_int32(fast_ids) orelse return error.NoHostData)[0..m_cnt];
            const n_tgs: usize = @intCast(ref_arg.num_tgs);
            const rv_a = (mlx.mlx_array_data_float32(ref_arg.out_v) orelse return error.NoHostData)[0 .. m_cnt * n_tgs];
            const ri_a = (mlx.mlx_array_data_int32(ref_arg.out_i) orelse return error.NoHostData)[0 .. m_cnt * n_tgs];
            for (0..m_cnt) |row_i| {
                var bv: f32 = -std.math.inf(f32);
                var bi: i32 = @intCast(vocab);
                for (0..n_tgs) |tg_i| {
                    const idx = row_i * n_tgs + tg_i;
                    const fv = rv_a[idx];
                    const iv = ri_a[idx];
                    if (fv > bv or (fv == bv and iv < bi)) {
                        bv = fv;
                        bi = iv;
                    }
                }
                if (fid_p[row_i] != bi) {
                    all_ok = false;
                    std.debug.print("[hint8_decode] greedyArgmaxQ2G64Fast mismatch k={d} m={d} row={d}: ref={d} got={d}\n", .{ k_cnt, m_cnt, row_i, bi, fid_p[row_i] });
                }
            }
        }

        // Wide-M (M > 16) 0-ULP parity vs chunked M <= 16 across WIDE_REG_W={1,0}, need_lse={false,true}, top_k_p1={1,4,16}.
        const wide_ms: []const usize = if (k_cnt == 2048) &[_]usize{ 20, 48, 80, 96 } else &[_]usize{20};
        for (wide_ms) |wm_cnt| {
            const wx_buf = try alloc.alloc(f32, wm_cnt * k_cnt);
            defer alloc.free(wx_buf);
            for (wx_buf) |*wxv| wxv.* = rng.floatNorm(f32) * 0.3;
            const wx_f32 = mlx.mlx_array_new_data(wx_buf.ptr, &[_]c_int{ @intCast(wm_cnt), @intCast(k_cnt) }, 2, .float32);
            defer _ = mlx.mlx_array_free(wx_f32);
            var wx_bf16 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wx_bf16);
            try mlx.check(mlx.mlx_astype(&wx_bf16, wx_f32, .bfloat16, s));
            try mlx.check(mlx.mlx_array_eval(wx_bf16));

            const wide_got_rr = try greedyArgmaxQ2G64RerankHint8(wx_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, @intCast(vocab), null, s);
            defer _ = mlx.mlx_array_free(wide_got_rr);
            const wide_got_fast = try greedyArgmaxQ2G64Fast(wx_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, @intCast(vocab), null, s);
            defer _ = mlx.mlx_array_free(wide_got_fast);
            var wide_p1_lse = try q2Pass1Scan(wx_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, @intCast(vocab), 4, true, null, s);
            defer wide_p1_lse.deinit();
            var wide_p1_k16 = try q2Pass1Scan(wx_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, @intCast(vocab), 16, false, null, s);
            defer wide_p1_k16.deinit();
            try mlx.check(mlx.mlx_array_eval(wide_got_rr));
            try mlx.check(mlx.mlx_array_eval(wide_got_fast));
            try evalQ2Pass1Out(&wide_p1_lse, true);
            try evalQ2Pass1Out(&wide_p1_k16, false);

            const wg_rr = (mlx.mlx_array_data_int32(wide_got_rr) orelse return error.NoHostData)[0..wm_cnt];
            const wg_fast = (mlx.mlx_array_data_int32(wide_got_fast) orelse return error.NoHostData)[0..wm_cnt];
            const wn_tgs: usize = @intCast(wide_p1_lse.num_tgs);
            const wv_lse = (mlx.mlx_array_data_float32(wide_p1_lse.out_v) orelse return error.NoHostData)[0 .. wm_cnt * wn_tgs * 4];
            const wi_lse = (mlx.mlx_array_data_int32(wide_p1_lse.out_i) orelse return error.NoHostData)[0 .. wm_cnt * wn_tgs * 4];
            const wm_lse = (mlx.mlx_array_data_float32(wide_p1_lse.out_max) orelse return error.NoHostData)[0 .. wm_cnt * wn_tgs];
            const ws_lse = (mlx.mlx_array_data_float32(wide_p1_lse.out_sum) orelse return error.NoHostData)[0 .. wm_cnt * wn_tgs];
            const wv_k16 = (mlx.mlx_array_data_float32(wide_p1_k16.out_v) orelse return error.NoHostData)[0 .. wm_cnt * wn_tgs * 16];
            const wi_k16 = (mlx.mlx_array_data_int32(wide_p1_k16.out_i) orelse return error.NoHostData)[0 .. wm_cnt * wn_tgs * 16];

            var row_beg: usize = 0;
            while (row_beg < wm_cnt) {
                const row_end = @min(row_beg + @as(usize, @intCast(max_m)), wm_cnt);
                const cm = row_end - row_beg;
                var sub_x = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(sub_x);
                try mlx.check(mlx.mlx_slice(&sub_x, wx_bf16, &[_]c_int{ @intCast(row_beg), 0 }, 2, &[_]c_int{ @intCast(row_end), @intCast(k_cnt) }, 2, &[_]c_int{ 1, 1 }, 2, s));
                var sub_xc = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(sub_xc);
                try mlx.check(mlx.mlx_contiguous(&sub_xc, sub_x, false, s));

                const ref_rr = try greedyArgmaxQ2G64RerankHint8(sub_xc, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, @intCast(vocab), null, s);
                defer _ = mlx.mlx_array_free(ref_rr);
                const ref_fast = try greedyArgmaxQ2G64Fast(sub_xc, q2w.q, q2w.s, q2w.b, .bfloat16, @intCast(vocab), null, s);
                defer _ = mlx.mlx_array_free(ref_fast);
                var ref_lse = try q2Pass1ScanImpl(sub_xc, q2w.q, q2w.s, q2w.b, .bfloat16, @intCast(vocab), 4, true, null, 0, k_cnt <= 2048, s);
                defer ref_lse.deinit();
                var ref_k16 = try q2Pass1ScanImpl(sub_xc, q2w.q, q2w.s, q2w.b, .bfloat16, @intCast(vocab), 16, false, null, 0, k_cnt <= 2048, s);
                defer ref_k16.deinit();
                try mlx.check(mlx.mlx_array_eval(ref_rr));
                try mlx.check(mlx.mlx_array_eval(ref_fast));
                try evalQ2Pass1Out(&ref_lse, true);
                try evalQ2Pass1Out(&ref_k16, false);

                const rr_p = (mlx.mlx_array_data_int32(ref_rr) orelse return error.NoHostData)[0..cm];
                const rf_p = (mlx.mlx_array_data_int32(ref_fast) orelse return error.NoHostData)[0..cm];
                const rv_l = (mlx.mlx_array_data_float32(ref_lse.out_v) orelse return error.NoHostData)[0 .. cm * wn_tgs * 4];
                const ri_l = (mlx.mlx_array_data_int32(ref_lse.out_i) orelse return error.NoHostData)[0 .. cm * wn_tgs * 4];
                const rm_l = (mlx.mlx_array_data_float32(ref_lse.out_max) orelse return error.NoHostData)[0 .. cm * wn_tgs];
                const rs_l = (mlx.mlx_array_data_float32(ref_lse.out_sum) orelse return error.NoHostData)[0 .. cm * wn_tgs];
                const rv_16 = (mlx.mlx_array_data_float32(ref_k16.out_v) orelse return error.NoHostData)[0 .. cm * wn_tgs * 16];
                const ri_16 = (mlx.mlx_array_data_int32(ref_k16.out_i) orelse return error.NoHostData)[0 .. cm * wn_tgs * 16];

                for (0..cm) |cr| {
                    const gr = row_beg + cr;
                    if (wg_rr[gr] != rr_p[cr] or wg_fast[gr] != rf_p[cr]) {
                        all_ok = false;
                        std.debug.print("[hint8_decode] wide-M argmax mismatch k={d} m={d} row={d}: rr ref={d} got={d}, fast ref={d} got={d}\n", .{ k_cnt, wm_cnt, gr, rr_p[cr], wg_rr[gr], rf_p[cr], wg_fast[gr] });
                    }
                }
                const lse_off4 = row_beg * wn_tgs * 4;
                for (0 .. cm * wn_tgs * 4) |ci| {
                    if (@as(u32, @bitCast(wv_lse[lse_off4 + ci])) != @as(u32, @bitCast(rv_l[ci])) or wi_lse[lse_off4 + ci] != ri_l[ci]) {
                        all_ok = false;
                        std.debug.print("[hint8_decode] wide-M p1(k=4,lse) 0-ULP mismatch k={d} m={d} idx={d}\n", .{ k_cnt, wm_cnt, lse_off4 + ci });
                        break;
                    }
                }
                const lse_off1 = row_beg * wn_tgs;
                for (0 .. cm * wn_tgs) |ci| {
                    if (@as(u32, @bitCast(wm_lse[lse_off1 + ci])) != @as(u32, @bitCast(rm_l[ci])) or @as(u32, @bitCast(ws_lse[lse_off1 + ci])) != @as(u32, @bitCast(rs_l[ci]))) {
                        all_ok = false;
                        std.debug.print("[hint8_decode] wide-M p1 LSE 0-ULP mismatch k={d} m={d} idx={d}\n", .{ k_cnt, wm_cnt, lse_off1 + ci });
                        break;
                    }
                }
                const k16_off = row_beg * wn_tgs * 16;
                for (0 .. cm * wn_tgs * 16) |ci| {
                    if (@as(u32, @bitCast(wv_k16[k16_off + ci])) != @as(u32, @bitCast(rv_16[ci])) or wi_k16[k16_off + ci] != ri_16[ci]) {
                        all_ok = false;
                        std.debug.print("[hint8_decode] wide-M p1(k=16) 0-ULP mismatch k={d} m={d} idx={d}\n", .{ k_cnt, wm_cnt, k16_off + ci });
                        break;
                    }
                }
                row_beg = row_end;
            }
        }
    }
    std.debug.print("gpu-nax hint8_decode: bugfix Q2 STAGE_X / SUM64_TG / TOP_K_P1_IS_1 parity -> {s}\n", .{
        if (all_ok) "ok" else "FAIL",
    });
    if (!all_ok) return error.ParityTestFailed;
}

/// Wave-5 parity, 0-ULP determinism, and 20x warm GPU microbench for opt-in NAX Q2-G64 Pass 1
/// (`TNX_Q2_WIDE_NAX=1`, `Q2_WIDE_NAX == 1`) vs SIMT `Q2_WIDE_M` at full Qwen4 LM-head shape
/// (`M = 32, 48, 64, 80`, `K = 2048`, `V = 248320`), plus `gemvQ2G64Top32RerankHint8NoLse`.
pub fn runWave5Q2NaxParity(st: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    defer setQ2WideNaxOverride(null);

    const vocab: c_int = 248320;
    const k_dim: c_int = 2048;
    const nb: c_int = @divExact(k_dim, 256);
    const top_k_chk: c_int = 16;

    var rk_q = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rk_q);
    try mlx.check(mlx.mlx_random_key(&rk_q, 0x5A01));
    var rk_s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rk_s);
    try mlx.check(mlx.mlx_random_key(&rk_s, 0x5A02));
    const lo_q = mlx.mlx_array_new_int(-127);
    defer _ = mlx.mlx_array_free(lo_q);
    const hi_q = mlx.mlx_array_new_int(127);
    defer _ = mlx.mlx_array_free(hi_q);
    const lo_s = mlx.mlx_array_new_float(0.002);
    defer _ = mlx.mlx_array_free(lo_s);
    const hi_s = mlx.mlx_array_new_float(0.02);
    defer _ = mlx.mlx_array_free(hi_s);

    var h8_q = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h8_q);
    try mlx.check(mlx.mlx_random_randint(&h8_q, lo_q, hi_q, &[_]c_int{ vocab, k_dim }, 2, .int8, rk_q, st));
    var h8_s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h8_s);
    try mlx.check(mlx.mlx_random_uniform(&h8_s, lo_s, hi_s, &[_]c_int{ nb, vocab }, 2, .float32, rk_s, st));
    {
        const ev_w = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ h8_q, h8_s }, 2);
        defer _ = mlx.mlx_vector_array_free(ev_w);
        try mlx.check(mlx.mlx_eval(ev_w));
    }

    var q2w = try quantizeHint8ToQ2G64(h8_q, h8_s, st);
    defer q2w.deinit();
    {
        const ev_q2 = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ q2w.q, q2w.s, q2w.b }, 3);
        defer _ = mlx.mlx_vector_array_free(ev_q2);
        try mlx.check(mlx.mlx_eval(ev_q2));
    }

    var all_ok = true;
    const bench_iters: usize = 20;

    for ([_]c_int{ 32, 48, 64, 80 }) |m_val| {
        const m_u: usize = @intCast(m_val);
        var rk_x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rk_x);
        try mlx.check(mlx.mlx_random_key(&rk_x, 0x5B00 + @as(u64, @intCast(m_val))));
        var x_bf16 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_bf16);
        try mlx.check(mlx.mlx_random_normal(&x_bf16, &[_]c_int{ m_val, k_dim }, 2, .bfloat16, 0.0, 0.3, rk_x, st));
        try mlx.check(mlx.mlx_array_eval(x_bf16));

        // 1) Reference SIMT Q2_WIDE_M
        setQ2WideNaxOverride(false);
        const simt_rr = try greedyArgmaxQ2G64RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, null, st);
        defer _ = mlx.mlx_array_free(simt_rr);
        var simt_tk = try gemvQ2G64Top32RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, top_k_chk, null, st);
        defer simt_tk.deinit();
        var simt_p1 = try q2Pass1Scan(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, 4, true, null, st);
        defer simt_p1.deinit();

        // 2) Candidate NAX Q2_WIDE_NAX (two repeated runs for 0-ULP determinism!)
        setQ2WideNaxOverride(true);
        const nax_rr_a = try greedyArgmaxQ2G64RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, null, st);
        defer _ = mlx.mlx_array_free(nax_rr_a);
        const nax_rr_b = try greedyArgmaxQ2G64RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, null, st);
        defer _ = mlx.mlx_array_free(nax_rr_b);
        var nax_tk_a = try gemvQ2G64Top32RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, top_k_chk, null, st);
        defer nax_tk_a.deinit();
        var nax_tk_b = try gemvQ2G64Top32RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, top_k_chk, null, st);
        defer nax_tk_b.deinit();
        var nax_nolse = try gemvQ2G64Top32RerankHint8NoLse(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, top_k_chk, null, st);
        defer nax_nolse.deinit();
        var nax_p1_a = try q2Pass1Scan(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, 4, true, null, st);
        defer nax_p1_a.deinit();
        var nax_p1_b = try q2Pass1Scan(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, 4, true, null, st);
        defer nax_p1_b.deinit();
        const nax_fast_a = try greedyArgmaxQ2G64Fast(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, null, st);
        defer _ = mlx.mlx_array_free(nax_fast_a);
        const nax_fast_b = try greedyArgmaxQ2G64Fast(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, null, st);
        defer _ = mlx.mlx_array_free(nax_fast_b);

        {
            const ev_all = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{
                simt_rr, simt_tk.ids, simt_tk.logprobs,
                nax_rr_a, nax_rr_b, nax_tk_a.ids, nax_tk_a.logprobs,
                nax_tk_b.ids, nax_tk_b.logprobs, nax_nolse.ids, nax_nolse.logprobs,
                nax_fast_a, nax_fast_b,
            }, 13);
            defer _ = mlx.mlx_vector_array_free(ev_all);
            try mlx.check(mlx.mlx_eval(ev_all));
        }
        try evalQ2Pass1Out(&simt_p1, true);
        try evalQ2Pass1Out(&nax_p1_a, true);
        try evalQ2Pass1Out(&nax_p1_b, true);

        // 0-ULP repeat determinism checks
        const n_tgs_u: usize = @intCast(nax_p1_a.num_tgs);
        const p1_vi_len = m_u * n_tgs_u * 4;
        const p1_ms_len = m_u * n_tgs_u;
        const nax_va = (mlx.mlx_array_data_float32(nax_p1_a.out_v) orelse return error.NoHostData)[0..p1_vi_len];
        const nax_vb = (mlx.mlx_array_data_float32(nax_p1_b.out_v) orelse return error.NoHostData)[0..p1_vi_len];
        const nax_ia = (mlx.mlx_array_data_int32(nax_p1_a.out_i) orelse return error.NoHostData)[0..p1_vi_len];
        const nax_ib = (mlx.mlx_array_data_int32(nax_p1_b.out_i) orelse return error.NoHostData)[0..p1_vi_len];
        const nax_ma = (mlx.mlx_array_data_float32(nax_p1_a.out_max) orelse return error.NoHostData)[0..p1_ms_len];
        const nax_mb = (mlx.mlx_array_data_float32(nax_p1_b.out_max) orelse return error.NoHostData)[0..p1_ms_len];
        const nax_sa = (mlx.mlx_array_data_float32(nax_p1_a.out_sum) orelse return error.NoHostData)[0..p1_ms_len];
        const nax_sb = (mlx.mlx_array_data_float32(nax_p1_b.out_sum) orelse return error.NoHostData)[0..p1_ms_len];
        var det_ok = true;
        for (0..p1_vi_len) |i| {
            if (@as(u32, @bitCast(nax_va[i])) != @as(u32, @bitCast(nax_vb[i])) or nax_ia[i] != nax_ib[i]) {
                det_ok = false;
                break;
            }
        }
        for (0..p1_ms_len) |i| {
            if (@as(u32, @bitCast(nax_ma[i])) != @as(u32, @bitCast(nax_mb[i])) or @as(u32, @bitCast(nax_sa[i])) != @as(u32, @bitCast(nax_sb[i]))) {
                det_ok = false;
                break;
            }
        }
        const nrr_a = (mlx.mlx_array_data_int32(nax_rr_a) orelse return error.NoHostData)[0..m_u];
        const nrr_b = (mlx.mlx_array_data_int32(nax_rr_b) orelse return error.NoHostData)[0..m_u];
        const nfst_a = (mlx.mlx_array_data_int32(nax_fast_a) orelse return error.NoHostData)[0..m_u];
        const nfst_b = (mlx.mlx_array_data_int32(nax_fast_b) orelse return error.NoHostData)[0..m_u];
        for (0..m_u) |r| {
            if (nrr_a[r] != nrr_b[r] or nfst_a[r] != nfst_b[r]) det_ok = false;
        }
        const tk_len = m_u * @as(usize, @intCast(top_k_chk));
        const ntk_ia = (mlx.mlx_array_data_int32(nax_tk_a.ids) orelse return error.NoHostData)[0..tk_len];
        const ntk_ib = (mlx.mlx_array_data_int32(nax_tk_b.ids) orelse return error.NoHostData)[0..tk_len];
        const ntk_la = (mlx.mlx_array_data_float32(nax_tk_a.logprobs) orelse return error.NoHostData)[0..tk_len];
        const ntk_lb = (mlx.mlx_array_data_float32(nax_tk_b.logprobs) orelse return error.NoHostData)[0..tk_len];
        for (0..tk_len) |i| {
            if (ntk_ia[i] != ntk_ib[i] or @as(u32, @bitCast(ntk_la[i])) != @as(u32, @bitCast(ntk_lb[i]))) {
                det_ok = false;
                break;
            }
        }

        // Parity vs SIMT Q2_WIDE_M
        const srr = (mlx.mlx_array_data_int32(simt_rr) orelse return error.NoHostData)[0..m_u];
        const stk_i = (mlx.mlx_array_data_int32(simt_tk.ids) orelse return error.NoHostData)[0..tk_len];
        const stk_l = (mlx.mlx_array_data_float32(simt_tk.logprobs) orelse return error.NoHostData)[0..tk_len];
        const nl_i = (mlx.mlx_array_data_int32(nax_nolse.ids) orelse return error.NoHostData)[0..tk_len];
        const nl_v = (mlx.mlx_array_data_float32(nax_nolse.logprobs) orelse return error.NoHostData)[0..tk_len];
        const simt_v = (mlx.mlx_array_data_float32(simt_p1.out_v) orelse return error.NoHostData)[0..p1_vi_len];

        var rr_top1_match: usize = 0;
        var tk_top1_match: usize = 0;
        var tk_top16_hits: usize = 0;
        var max_lp_diff: f32 = 0.0;
        var nolse_id_diffs: usize = 0;
        var max_nolse_rel_diff: f32 = 0.0;
        const tk_u: usize = @intCast(top_k_chk);
        for (0..m_u) |r| {
            if (nrr_a[r] == srr[r]) rr_top1_match += 1;
            const base = r * tk_u;
            if (ntk_ia[base] == stk_i[base]) tk_top1_match += 1;
            for (0..tk_u) |j| {
                const nid = ntk_ia[base + j];
                if (nl_i[base + j] != nid) nolse_id_diffs += 1;
                const d_rel = @abs((nl_v[base + j] - nl_v[base]) - (ntk_la[base + j] - ntk_la[base]));
                if (d_rel > max_nolse_rel_diff) max_nolse_rel_diff = d_rel;
                for (0..tk_u) |k_idx| {
                    if (stk_i[base + k_idx] == nid) {
                        tk_top16_hits += 1;
                        const ld = @abs(ntk_la[base + j] - stk_l[base + k_idx]);
                        if (ld > max_lp_diff) max_lp_diff = ld;
                        break;
                    }
                }
            }
        }
        var max_p1_v_diff: f32 = 0.0;
        for (0..p1_vi_len) |i| {
            const d = @abs(nax_va[i] - simt_v[i]);
            if (d > max_p1_v_diff) max_p1_v_diff = d;
        }
        const p1_cos = cosineF32(simt_v, nax_va);

        // 3) 20x warm GPU microbench: SIMT vs NAX across greedy_fast (TOP_K_P1=1), greedy_rerank (TOP_K_P1=4, no LSE),
        //    top16_rerank_nolse (TOP_K_P1=4, no LSE), and top16_rerank_lse (TOP_K_P1=4, with LSE).
        var bench_outs: [bench_iters]mlx.mlx_array = @splat(.{ .ctx = null });
        defer for (&bench_outs) |*a| {
            if (a.ctx != null) {
                _ = mlx.mlx_array_free(a.*);
                a.* = .{ .ctx = null };
            }
        };

        var simt_fast_ms: f64 = 0.0;
        var simt_rr_ms: f64 = 0.0;
        var simt_tk_lse_ms: f64 = 0.0;
        var simt_tk_nolse_ms: f64 = 0.0;
        var nax_fast_ms: f64 = 0.0;
        var nax_rr_ms: f64 = 0.0;
        var nax_tk_lse_ms: f64 = 0.0;
        var nax_tk_nolse_ms: f64 = 0.0;

        for ([_]bool{ false, true }) |use_nax_arm| {
            setQ2WideNaxOverride(use_nax_arm);
            // Warmup (2 runs each)
            for (0..2) |_| {
                const w1 = try greedyArgmaxQ2G64Fast(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, null, st);
                defer _ = mlx.mlx_array_free(w1);
                const w2 = try greedyArgmaxQ2G64RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, null, st);
                defer _ = mlx.mlx_array_free(w2);
                var w3 = try gemvQ2G64Top32RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, top_k_chk, null, st);
                defer w3.deinit();
                var w4 = try gemvQ2G64Top32RerankHint8NoLse(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, top_k_chk, null, st);
                defer w4.deinit();
                const wv = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ w1, w2, w3.ids, w4.ids }, 4);
                defer _ = mlx.mlx_vector_array_free(wv);
                try mlx.check(mlx.mlx_eval(wv));
            }

            // greedy_fast (TOP_K_P1=1, no LSE)
            const t0 = nowMsDecode();
            for (0..bench_iters) |bi| bench_outs[bi] = try greedyArgmaxQ2G64Fast(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, null, st);
            {
                const bv = mlx.mlx_vector_array_new_data(&bench_outs, bench_iters);
                defer _ = mlx.mlx_vector_array_free(bv);
                try mlx.check(mlx.mlx_eval(bv));
            }
            const ms_fast = (nowMsDecode() - t0) / @as(f64, @floatFromInt(bench_iters));
            for (&bench_outs) |*a| {
                _ = mlx.mlx_array_free(a.*);
                a.* = .{ .ctx = null };
            }

            // greedy_rerank (TOP_K_P1=4, no LSE)
            const t1 = nowMsDecode();
            for (0..bench_iters) |bi| bench_outs[bi] = try greedyArgmaxQ2G64RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, null, st);
            {
                const bv = mlx.mlx_vector_array_new_data(&bench_outs, bench_iters);
                defer _ = mlx.mlx_vector_array_free(bv);
                try mlx.check(mlx.mlx_eval(bv));
            }
            const ms_rr = (nowMsDecode() - t1) / @as(f64, @floatFromInt(bench_iters));
            for (&bench_outs) |*a| {
                _ = mlx.mlx_array_free(a.*);
                a.* = .{ .ctx = null };
            }

            // top16_rerank_nolse (TOP_K_P1=4, no LSE)
            const t2 = nowMsDecode();
            for (0..bench_iters) |bi| {
                const res = try gemvQ2G64Top32RerankHint8NoLse(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, top_k_chk, null, st);
                _ = mlx.mlx_array_free(res.logprobs);
                bench_outs[bi] = res.ids;
            }
            {
                const bv = mlx.mlx_vector_array_new_data(&bench_outs, bench_iters);
                defer _ = mlx.mlx_vector_array_free(bv);
                try mlx.check(mlx.mlx_eval(bv));
            }
            const ms_tk_nolse = (nowMsDecode() - t2) / @as(f64, @floatFromInt(bench_iters));
            for (&bench_outs) |*a| {
                _ = mlx.mlx_array_free(a.*);
                a.* = .{ .ctx = null };
            }

            // top16_rerank_lse (TOP_K_P1=4, with LSE)
            const t3 = nowMsDecode();
            for (0..bench_iters) |bi| {
                const res = try gemvQ2G64Top32RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, top_k_chk, null, st);
                _ = mlx.mlx_array_free(res.logprobs);
                bench_outs[bi] = res.ids;
            }
            {
                const bv = mlx.mlx_vector_array_new_data(&bench_outs, bench_iters);
                defer _ = mlx.mlx_vector_array_free(bv);
                try mlx.check(mlx.mlx_eval(bv));
            }
            const ms_tk_lse = (nowMsDecode() - t3) / @as(f64, @floatFromInt(bench_iters));
            for (&bench_outs) |*a| {
                _ = mlx.mlx_array_free(a.*);
                a.* = .{ .ctx = null };
            }

            if (use_nax_arm) {
                nax_fast_ms = ms_fast;
                nax_rr_ms = ms_rr;
                nax_tk_nolse_ms = ms_tk_nolse;
                nax_tk_lse_ms = ms_tk_lse;
            } else {
                simt_fast_ms = ms_fast;
                simt_rr_ms = ms_rr;
                simt_tk_nolse_ms = ms_tk_nolse;
                simt_tk_lse_ms = ms_tk_lse;
            }
        }

        const case_ok = det_ok and
            std.math.isFinite(p1_cos) and p1_cos >= 0.9999 and
            rr_top1_match * 100 >= m_u * 95 and
            tk_top1_match * 100 >= m_u * 95 and
            nolse_id_diffs == 0 and
            max_nolse_rel_diff <= 1e-4;
        if (!case_ok) all_ok = false;

        std.debug.print(
            "[wave5-q2-nax] M={d:2} K=2048 V=248320 det={s} p1_cos={d:.6} max_p1_diff={d:.4} rr_top1={d}/{d} tk_top1={d}/{d} tk_top16={d}/{d} max_lp_diff={d:.4} nolse_diffs={d} max_nolse_rel={e:.2}\n",
            .{ m_val, if (det_ok) "0-ULP" else "FAIL", p1_cos, max_p1_v_diff, rr_top1_match, m_u, tk_top1_match, m_u, tk_top16_hits, tk_len, max_lp_diff, nolse_id_diffs, max_nolse_rel_diff },
        );
        std.debug.print(
            "  [bench 20x M={d:2}] fast(k1=1): simt={d:.3}ms nax={d:.3}ms ({d:.2}x) | rr(k1=4,nolse): simt={d:.3}ms nax={d:.3}ms ({d:.2}x) | top16_nolse: simt={d:.3}ms nax={d:.3}ms ({d:.2}x) | top16_lse: simt={d:.3}ms nax={d:.3}ms ({d:.2}x)\n",
            .{
                m_val,
                simt_fast_ms, nax_fast_ms, simt_fast_ms / @max(nax_fast_ms, 1e-6),
                simt_rr_ms, nax_rr_ms, simt_rr_ms / @max(nax_rr_ms, 1e-6),
                simt_tk_nolse_ms, nax_tk_nolse_ms, simt_tk_nolse_ms / @max(nax_tk_nolse_ms, 1e-6),
                simt_tk_lse_ms, nax_tk_lse_ms, simt_tk_lse_ms / @max(nax_tk_lse_ms, 1e-6),
            },
        );
    }

    std.debug.print("gpu-nax hint8_decode: wave5 Q2-G64 NAX wide-M parity + bench -> {s}\n", .{
        if (all_ok) "ok" else "FAIL",
    });
    if (!all_ok) return error.ParityTestFailed;
}

/// Wave-8C parity, 0-ULP determinism, and 20x warm GPU microbench for opt-in W2A8 INT8-NAX Q2-G64 Pass 1
/// (`TNX_Q2_WIDE_NAX_I8=1`, `Q2_WIDE_NAX_I8 == 1`) vs W2A16 (`TNX_Q2_WIDE_NAX=1`) and SIMT `Q2_WIDE_M`
/// at full Qwen4 LM-head shape (`M = 32, 48, 64, 80`, `K = 2048`, `V = 248320`).
pub fn runWave8CQ2W2A8Parity(st: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    defer {
        setQ2WideNaxOverride(null);
        setQ2WideNaxI8Override(null);
    }

    const vocab: c_int = 248320;
    const k_dim: c_int = 2048;
    const nb: c_int = @divExact(k_dim, 256);
    const top_k_chk: c_int = 16;

    var rk_q = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rk_q);
    try mlx.check(mlx.mlx_random_key(&rk_q, 0x8C01));
    var rk_s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rk_s);
    try mlx.check(mlx.mlx_random_key(&rk_s, 0x8C02));
    const lo_q = mlx.mlx_array_new_int(-127);
    defer _ = mlx.mlx_array_free(lo_q);
    const hi_q = mlx.mlx_array_new_int(127);
    defer _ = mlx.mlx_array_free(hi_q);
    const lo_s = mlx.mlx_array_new_float(0.002);
    defer _ = mlx.mlx_array_free(lo_s);
    const hi_s = mlx.mlx_array_new_float(0.02);
    defer _ = mlx.mlx_array_free(hi_s);

    var h8_q = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h8_q);
    try mlx.check(mlx.mlx_random_randint(&h8_q, lo_q, hi_q, &[_]c_int{ vocab, k_dim }, 2, .int8, rk_q, st));
    var h8_s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h8_s);
    try mlx.check(mlx.mlx_random_uniform(&h8_s, lo_s, hi_s, &[_]c_int{ nb, vocab }, 2, .float32, rk_s, st));
    {
        const ev_w = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ h8_q, h8_s }, 2);
        defer _ = mlx.mlx_vector_array_free(ev_w);
        try mlx.check(mlx.mlx_eval(ev_w));
    }

    var q2w = try quantizeHint8ToQ2G64(h8_q, h8_s, st);
    defer q2w.deinit();
    {
        const ev_q2 = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ q2w.q, q2w.s, q2w.b }, 3);
        defer _ = mlx.mlx_vector_array_free(ev_q2);
        try mlx.check(mlx.mlx_eval(ev_q2));
    }

    var all_ok = true;
    const bench_iters: usize = 20;

    for ([_]c_int{ 32, 48, 64, 80 }) |m_val| {
        const m_u: usize = @intCast(m_val);
        var rk_x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rk_x);
        try mlx.check(mlx.mlx_random_key(&rk_x, 0x8D00 + @as(u64, @intCast(m_val))));
        var x_bf16 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_bf16);
        try mlx.check(mlx.mlx_random_normal(&x_bf16, &[_]c_int{ m_val, k_dim }, 2, .bfloat16, 0.0, 0.3, rk_x, st));
        try mlx.check(mlx.mlx_array_eval(x_bf16));

        // 0) Reference SIMT Q2-G64 Pass 1
        setQ2WideNaxOverride(false);
        setQ2WideNaxI8Override(false);
        var simt_p1 = try q2Pass1Scan(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, 4, true, null, st);
        defer simt_p1.deinit();

        // 1) Reference W2A16 NAX (`TNX_Q2_WIDE_NAX=1`)
        setQ2WideNaxOverride(true);
        setQ2WideNaxI8Override(false);
        const w16_rr = try greedyArgmaxQ2G64RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, null, st);
        defer _ = mlx.mlx_array_free(w16_rr);
        var w16_tk = try gemvQ2G64Top32RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, top_k_chk, null, st);
        defer w16_tk.deinit();
        var w16_p1 = try q2Pass1Scan(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, 4, true, null, st);
        defer w16_p1.deinit();

        // 2) Candidate W2A8 INT8-NAX (`TNX_Q2_WIDE_NAX_I8=1`, 2x repeated runs for 0-ULP determinism)
        setQ2WideNaxOverride(false);
        setQ2WideNaxI8Override(true);
        const i8_rr_a = try greedyArgmaxQ2G64RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, null, st);
        defer _ = mlx.mlx_array_free(i8_rr_a);
        const i8_rr_b = try greedyArgmaxQ2G64RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, null, st);
        defer _ = mlx.mlx_array_free(i8_rr_b);
        var i8_tk_a = try gemvQ2G64Top32RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, top_k_chk, null, st);
        defer i8_tk_a.deinit();
        var i8_tk_b = try gemvQ2G64Top32RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, top_k_chk, null, st);
        defer i8_tk_b.deinit();
        var i8_nolse = try gemvQ2G64Top32RerankHint8NoLse(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, top_k_chk, null, st);
        defer i8_nolse.deinit();
        var i8_p1_a = try q2Pass1Scan(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, 4, true, null, st);
        defer i8_p1_a.deinit();
        var i8_p1_b = try q2Pass1Scan(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, 4, true, null, st);
        defer i8_p1_b.deinit();
        const i8_fast_a = try greedyArgmaxQ2G64Fast(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, null, st);
        defer _ = mlx.mlx_array_free(i8_fast_a);
        const i8_fast_b = try greedyArgmaxQ2G64Fast(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, null, st);
        defer _ = mlx.mlx_array_free(i8_fast_b);

        {
            const ev_all = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{
                w16_rr, w16_tk.ids, w16_tk.logprobs,
                i8_rr_a, i8_rr_b, i8_tk_a.ids, i8_tk_a.logprobs,
                i8_tk_b.ids, i8_tk_b.logprobs, i8_nolse.ids, i8_nolse.logprobs,
                i8_fast_a, i8_fast_b,
            }, 13);
            defer _ = mlx.mlx_vector_array_free(ev_all);
            try mlx.check(mlx.mlx_eval(ev_all));
        }
        try evalQ2Pass1Out(&simt_p1, true);
        try evalQ2Pass1Out(&w16_p1, true);
        try evalQ2Pass1Out(&i8_p1_a, true);
        try evalQ2Pass1Out(&i8_p1_b, true);

        // 0-ULP repeat determinism checks
        const n_tgs_u: usize = @intCast(i8_p1_a.num_tgs);
        const p1_vi_len = m_u * n_tgs_u * 4;
        const p1_ms_len = m_u * n_tgs_u;
        const i8_va = (mlx.mlx_array_data_float32(i8_p1_a.out_v) orelse return error.NoHostData)[0..p1_vi_len];
        const i8_vb = (mlx.mlx_array_data_float32(i8_p1_b.out_v) orelse return error.NoHostData)[0..p1_vi_len];
        const i8_ia = (mlx.mlx_array_data_int32(i8_p1_a.out_i) orelse return error.NoHostData)[0..p1_vi_len];
        const i8_ib = (mlx.mlx_array_data_int32(i8_p1_b.out_i) orelse return error.NoHostData)[0..p1_vi_len];
        const i8_ma = (mlx.mlx_array_data_float32(i8_p1_a.out_max) orelse return error.NoHostData)[0..p1_ms_len];
        const i8_mb = (mlx.mlx_array_data_float32(i8_p1_b.out_max) orelse return error.NoHostData)[0..p1_ms_len];
        const i8_sa = (mlx.mlx_array_data_float32(i8_p1_a.out_sum) orelse return error.NoHostData)[0..p1_ms_len];
        const i8_sb = (mlx.mlx_array_data_float32(i8_p1_b.out_sum) orelse return error.NoHostData)[0..p1_ms_len];
        var det_ok = true;
        for (0..p1_vi_len) |i| {
            if (@as(u32, @bitCast(i8_va[i])) != @as(u32, @bitCast(i8_vb[i])) or i8_ia[i] != i8_ib[i]) {
                det_ok = false;
                break;
            }
        }
        for (0..p1_ms_len) |i| {
            if (@as(u32, @bitCast(i8_ma[i])) != @as(u32, @bitCast(i8_mb[i])) or @as(u32, @bitCast(i8_sa[i])) != @as(u32, @bitCast(i8_sb[i]))) {
                det_ok = false;
                break;
            }
        }
        const rr_a = (mlx.mlx_array_data_int32(i8_rr_a) orelse return error.NoHostData)[0..m_u];
        const rr_b = (mlx.mlx_array_data_int32(i8_rr_b) orelse return error.NoHostData)[0..m_u];
        const fst_a = (mlx.mlx_array_data_int32(i8_fast_a) orelse return error.NoHostData)[0..m_u];
        const fst_b = (mlx.mlx_array_data_int32(i8_fast_b) orelse return error.NoHostData)[0..m_u];
        for (0..m_u) |r| {
            if (rr_a[r] != rr_b[r] or fst_a[r] != fst_b[r]) det_ok = false;
        }
        const tk_len = m_u * @as(usize, @intCast(top_k_chk));
        const tk_ia = (mlx.mlx_array_data_int32(i8_tk_a.ids) orelse return error.NoHostData)[0..tk_len];
        const tk_ib = (mlx.mlx_array_data_int32(i8_tk_b.ids) orelse return error.NoHostData)[0..tk_len];
        const tk_la = (mlx.mlx_array_data_float32(i8_tk_a.logprobs) orelse return error.NoHostData)[0..tk_len];
        const tk_lb = (mlx.mlx_array_data_float32(i8_tk_b.logprobs) orelse return error.NoHostData)[0..tk_len];
        for (0..tk_len) |i| {
            if (tk_ia[i] != tk_ib[i] or @as(u32, @bitCast(tk_la[i])) != @as(u32, @bitCast(tk_lb[i]))) {
                det_ok = false;
                break;
            }
        }

        // Parity vs W2A16 and SIMT Q2-G64
        const ref_rr = (mlx.mlx_array_data_int32(w16_rr) orelse return error.NoHostData)[0..m_u];
        const ref_tk_i = (mlx.mlx_array_data_int32(w16_tk.ids) orelse return error.NoHostData)[0..tk_len];
        const ref_tk_l = (mlx.mlx_array_data_float32(w16_tk.logprobs) orelse return error.NoHostData)[0..tk_len];
        const nl_i = (mlx.mlx_array_data_int32(i8_nolse.ids) orelse return error.NoHostData)[0..tk_len];
        const nl_v = (mlx.mlx_array_data_float32(i8_nolse.logprobs) orelse return error.NoHostData)[0..tk_len];
        const w16_v = (mlx.mlx_array_data_float32(w16_p1.out_v) orelse return error.NoHostData)[0..p1_vi_len];
        const simt_v = (mlx.mlx_array_data_float32(simt_p1.out_v) orelse return error.NoHostData)[0..p1_vi_len];

        var rr_top1_match: usize = 0;
        var tk_top1_match: usize = 0;
        var tk_top16_hits: usize = 0;
        var max_lp_diff: f32 = 0.0;
        var nolse_id_diffs: usize = 0;
        var max_nolse_rel_diff: f32 = 0.0;
        const tk_u: usize = @intCast(top_k_chk);
        for (0..m_u) |r| {
            if (rr_a[r] == ref_rr[r]) rr_top1_match += 1;
            const base = r * tk_u;
            if (tk_ia[base] == ref_tk_i[base]) tk_top1_match += 1;
            for (0..tk_u) |j| {
                const nid = tk_ia[base + j];
                if (nl_i[base + j] != nid) nolse_id_diffs += 1;
                const d_rel = @abs((nl_v[base + j] - nl_v[base]) - (tk_la[base + j] - tk_la[base]));
                if (d_rel > max_nolse_rel_diff) max_nolse_rel_diff = d_rel;
                for (0..tk_u) |k_idx| {
                    if (ref_tk_i[base + k_idx] == nid) {
                        tk_top16_hits += 1;
                        const ld = @abs(tk_la[base + j] - ref_tk_l[base + k_idx]);
                        if (ld > max_lp_diff) max_lp_diff = ld;
                        break;
                    }
                }
            }
        }
        const p1_cos_w16 = cosineF32(w16_v, i8_va);
        const p1_cos_simt = cosineF32(simt_v, i8_va);

        // 3) 20x warm GPU microbench: W2A16 (`TNX_Q2_WIDE_NAX=1`) vs W2A8 (`TNX_Q2_WIDE_NAX_I8=1`)
        var bench_outs: [bench_iters]mlx.mlx_array = @splat(.{ .ctx = null });
        defer for (&bench_outs) |*a| {
            if (a.ctx != null) {
                _ = mlx.mlx_array_free(a.*);
                a.* = .{ .ctx = null };
            }
        };

        var w16_p1_ms: f64 = 0.0;
        var w16_fast_ms: f64 = 0.0;
        var w16_rr_ms: f64 = 0.0;
        var w16_tk_nolse_ms: f64 = 0.0;
        var w16_tk_lse_ms: f64 = 0.0;
        var i8_p1_ms: f64 = 0.0;
        var i8_fast_ms: f64 = 0.0;
        var i8_rr_ms: f64 = 0.0;
        var i8_tk_nolse_ms: f64 = 0.0;
        var i8_tk_lse_ms: f64 = 0.0;

        for ([_]bool{ false, true }) |use_i8_arm| {
            setQ2WideNaxOverride(!use_i8_arm);
            setQ2WideNaxI8Override(use_i8_arm);
            // Warmup (2 runs each)
            for (0..2) |_| {
                var w0 = try q2Pass1Scan(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, 4, false, null, st);
                defer w0.deinit();
                const w1 = try greedyArgmaxQ2G64Fast(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, null, st);
                defer _ = mlx.mlx_array_free(w1);
                const w2 = try greedyArgmaxQ2G64RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, null, st);
                defer _ = mlx.mlx_array_free(w2);
                var w3 = try gemvQ2G64Top32RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, top_k_chk, null, st);
                defer w3.deinit();
                var w4 = try gemvQ2G64Top32RerankHint8NoLse(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, top_k_chk, null, st);
                defer w4.deinit();
                const wv = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ w0.out_v, w1, w2, w3.ids, w4.ids }, 5);
                defer _ = mlx.mlx_vector_array_free(wv);
                try mlx.check(mlx.mlx_eval(wv));
            }

            // Pass-1 only (TOP_K_P1=4, no LSE)
            const tp1 = nowMsDecode();
            for (0..bench_iters) |bi| {
                const p1r = try q2Pass1Scan(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, 4, false, null, st);
                _ = mlx.mlx_array_free(p1r.x_rot);
                _ = mlx.mlx_array_free(p1r.out_i);
                bench_outs[bi] = p1r.out_v;
            }
            {
                const bv = mlx.mlx_vector_array_new_data(&bench_outs, bench_iters);
                defer _ = mlx.mlx_vector_array_free(bv);
                try mlx.check(mlx.mlx_eval(bv));
            }
            const ms_p1 = (nowMsDecode() - tp1) / @as(f64, @floatFromInt(bench_iters));
            for (&bench_outs) |*a| {
                _ = mlx.mlx_array_free(a.*);
                a.* = .{ .ctx = null };
            }

            // greedy_fast (TOP_K_P1=1, no LSE)
            const t0 = nowMsDecode();
            for (0..bench_iters) |bi| bench_outs[bi] = try greedyArgmaxQ2G64Fast(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, null, st);
            {
                const bv = mlx.mlx_vector_array_new_data(&bench_outs, bench_iters);
                defer _ = mlx.mlx_vector_array_free(bv);
                try mlx.check(mlx.mlx_eval(bv));
            }
            const ms_fast = (nowMsDecode() - t0) / @as(f64, @floatFromInt(bench_iters));
            for (&bench_outs) |*a| {
                _ = mlx.mlx_array_free(a.*);
                a.* = .{ .ctx = null };
            }

            // greedy_rerank (TOP_K_P1=4, no LSE)
            const t1 = nowMsDecode();
            for (0..bench_iters) |bi| bench_outs[bi] = try greedyArgmaxQ2G64RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, null, st);
            {
                const bv = mlx.mlx_vector_array_new_data(&bench_outs, bench_iters);
                defer _ = mlx.mlx_vector_array_free(bv);
                try mlx.check(mlx.mlx_eval(bv));
            }
            const ms_rr = (nowMsDecode() - t1) / @as(f64, @floatFromInt(bench_iters));
            for (&bench_outs) |*a| {
                _ = mlx.mlx_array_free(a.*);
                a.* = .{ .ctx = null };
            }

            // top16_rerank_nolse (TOP_K_P1=4, no LSE)
            const t2 = nowMsDecode();
            for (0..bench_iters) |bi| {
                const res = try gemvQ2G64Top32RerankHint8NoLse(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, top_k_chk, null, st);
                _ = mlx.mlx_array_free(res.logprobs);
                bench_outs[bi] = res.ids;
            }
            {
                const bv = mlx.mlx_vector_array_new_data(&bench_outs, bench_iters);
                defer _ = mlx.mlx_vector_array_free(bv);
                try mlx.check(mlx.mlx_eval(bv));
            }
            const ms_tk_nolse = (nowMsDecode() - t2) / @as(f64, @floatFromInt(bench_iters));
            for (&bench_outs) |*a| {
                _ = mlx.mlx_array_free(a.*);
                a.* = .{ .ctx = null };
            }

            // top16_rerank_lse (TOP_K_P1=4, with LSE)
            const t3 = nowMsDecode();
            for (0..bench_iters) |bi| {
                const res = try gemvQ2G64Top32RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, top_k_chk, null, st);
                _ = mlx.mlx_array_free(res.logprobs);
                bench_outs[bi] = res.ids;
            }
            {
                const bv = mlx.mlx_vector_array_new_data(&bench_outs, bench_iters);
                defer _ = mlx.mlx_vector_array_free(bv);
                try mlx.check(mlx.mlx_eval(bv));
            }
            const ms_tk_lse = (nowMsDecode() - t3) / @as(f64, @floatFromInt(bench_iters));
            for (&bench_outs) |*a| {
                _ = mlx.mlx_array_free(a.*);
                a.* = .{ .ctx = null };
            }

            if (use_i8_arm) {
                i8_p1_ms = ms_p1;
                i8_fast_ms = ms_fast;
                i8_rr_ms = ms_rr;
                i8_tk_nolse_ms = ms_tk_nolse;
                i8_tk_lse_ms = ms_tk_lse;
            } else {
                w16_p1_ms = ms_p1;
                w16_fast_ms = ms_fast;
                w16_rr_ms = ms_rr;
                w16_tk_nolse_ms = ms_tk_nolse;
                w16_tk_lse_ms = ms_tk_lse;
            }
        }

        const case_ok = det_ok and
            std.math.isFinite(p1_cos_w16) and p1_cos_w16 >= 0.999 and
            std.math.isFinite(p1_cos_simt) and p1_cos_simt >= 0.999 and
            rr_top1_match == m_u and
            tk_top1_match == m_u and
            nolse_id_diffs == 0 and
            max_nolse_rel_diff <= 1e-4;
        if (!case_ok) all_ok = false;

        std.debug.print(
            "[wave8c-q2-w2a8] M={d:2} K=2048 V=248320 det={s} p1_cos_w16={d:.6} p1_cos_simt={d:.6} rr_top1={d}/{d} tk_top1={d}/{d} tk_top16={d}/{d} max_lp_diff={d:.4} nolse_diffs={d} max_nolse_rel={e:.2}\n",
            .{ m_val, if (det_ok) "0-ULP" else "FAIL", p1_cos_w16, p1_cos_simt, rr_top1_match, m_u, tk_top1_match, m_u, tk_top16_hits, tk_len, max_lp_diff, nolse_id_diffs, max_nolse_rel_diff },
        );
        std.debug.print(
            "  [bench 20x M={d:2}] p1(nolse): w2a16={d:.3}ms w2a8={d:.3}ms ({d:.2}x) | fast(k1=1): w2a16={d:.3}ms w2a8={d:.3}ms ({d:.2}x) | rr(k1=4,nolse): w2a16={d:.3}ms w2a8={d:.3}ms ({d:.2}x) | top16_nolse: w2a16={d:.3}ms w2a8={d:.3}ms ({d:.2}x) | top16_lse: w2a16={d:.3}ms w2a8={d:.3}ms ({d:.2}x)\n",
            .{
                m_val,
                w16_p1_ms, i8_p1_ms, w16_p1_ms / @max(i8_p1_ms, 1e-6),
                w16_fast_ms, i8_fast_ms, w16_fast_ms / @max(i8_fast_ms, 1e-6),
                w16_rr_ms, i8_rr_ms, w16_rr_ms / @max(i8_rr_ms, 1e-6),
                w16_tk_nolse_ms, i8_tk_nolse_ms, w16_tk_nolse_ms / @max(i8_tk_nolse_ms, 1e-6),
                w16_tk_lse_ms, i8_tk_lse_ms, w16_tk_lse_ms / @max(i8_tk_lse_ms, 1e-6),
            },
        );
    }

    std.debug.print("gpu-nax hint8_decode: wave8c Q2-G64 W2A8 INT8-NAX parity + bench -> {s}\n", .{
        if (all_ok) "ok" else "FAIL",
    });
    if (!all_ok) return error.ParityTestFailed;
}

/// Wave-10C parity, 0-ULP determinism, and 20x warm GPU microbench for opt-in weight-stationary BM=128
/// NAX Q2-G64 Pass 1 (`TNX_Q2_WIDE_NAX_M128=1`, `NSG=8, BN_SG=16, BM_CHUNK=128`) vs BM=64 `Q2_WIDE_NAX`
/// at full Qwen4 LM-head shape (`M = 64, 128, 192, 256`, `K = 2048`, `V = 248320`, `top_k = 32`).
pub fn runWave10Q2WstatParity(st: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    defer {
        setQ2WideNaxOverride(null);
        setQ2WideNaxM128Override(null);
        setQ2WideNaxI8Override(null);
    }

    const vocab: c_int = 248320;
    const k_dim: c_int = 2048;
    const nb: c_int = @divExact(k_dim, 256);
    const top_k_chk: c_int = 32;

    var rk_q = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rk_q);
    try mlx.check(mlx.mlx_random_key(&rk_q, 0x10C1));
    var rk_s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rk_s);
    try mlx.check(mlx.mlx_random_key(&rk_s, 0x10C2));
    const lo_q = mlx.mlx_array_new_int(-127);
    defer _ = mlx.mlx_array_free(lo_q);
    const hi_q = mlx.mlx_array_new_int(127);
    defer _ = mlx.mlx_array_free(hi_q);
    const lo_s = mlx.mlx_array_new_float(0.002);
    defer _ = mlx.mlx_array_free(lo_s);
    const hi_s = mlx.mlx_array_new_float(0.02);
    defer _ = mlx.mlx_array_free(hi_s);

    var h8_q = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h8_q);
    try mlx.check(mlx.mlx_random_randint(&h8_q, lo_q, hi_q, &[_]c_int{ vocab, k_dim }, 2, .int8, rk_q, st));
    var h8_s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h8_s);
    try mlx.check(mlx.mlx_random_uniform(&h8_s, lo_s, hi_s, &[_]c_int{ nb, vocab }, 2, .float32, rk_s, st));
    {
        const ev_w = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ h8_q, h8_s }, 2);
        defer _ = mlx.mlx_vector_array_free(ev_w);
        try mlx.check(mlx.mlx_eval(ev_w));
    }

    var q2w = try quantizeHint8ToQ2G64(h8_q, h8_s, st);
    defer q2w.deinit();
    {
        const ev_q2 = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ q2w.q, q2w.s, q2w.b }, 3);
        defer _ = mlx.mlx_vector_array_free(ev_q2);
        try mlx.check(mlx.mlx_eval(ev_q2));
    }

    var all_ok = true;
    const bench_iters: usize = 20;

    for ([_]c_int{ 64, 65, 128, 192, 193, 256 }) |m_val| {
        const m_u: usize = @intCast(m_val);
        var rk_x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rk_x);
        try mlx.check(mlx.mlx_random_key(&rk_x, 0x10D0 + @as(u64, @intCast(m_val))));
        var x_bf16 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_bf16);
        try mlx.check(mlx.mlx_random_normal(&x_bf16, &[_]c_int{ m_val, k_dim }, 2, .bfloat16, 0.0, 0.3, rk_x, st));
        try mlx.check(mlx.mlx_array_eval(x_bf16));

        // 1) Reference BM=64 W2A16 NAX (`TNX_Q2_WIDE_NAX=1`, `M128=0`)
        setQ2WideNaxI8Override(false);
        setQ2WideNaxOverride(true);
        setQ2WideNaxM128Override(false);
        const ref_rr_arr = try greedyArgmaxQ2G64RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, null, st);
        defer _ = mlx.mlx_array_free(ref_rr_arr);
        const ref_fast_arr = try greedyArgmaxQ2G64Fast(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, null, st);
        defer _ = mlx.mlx_array_free(ref_fast_arr);
        var ref_tk = try gemvQ2G64Top32RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, top_k_chk, null, st);
        defer ref_tk.deinit();
        var ref_p1 = try q2Pass1Scan(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, 4, true, null, st);
        defer ref_p1.deinit();

        // 2) Candidate BM=128 weight-stationary NAX (`TNX_Q2_WIDE_NAX=1`, `TNX_Q2_WIDE_NAX_M128=1`, 2x repeated for 0-ULP det)
        setQ2WideNaxOverride(true);
        setQ2WideNaxM128Override(true);
        const cand_rr_a = try greedyArgmaxQ2G64RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, null, st);
        defer _ = mlx.mlx_array_free(cand_rr_a);
        const cand_rr_b = try greedyArgmaxQ2G64RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, null, st);
        defer _ = mlx.mlx_array_free(cand_rr_b);
        const cand_fast_a = try greedyArgmaxQ2G64Fast(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, null, st);
        defer _ = mlx.mlx_array_free(cand_fast_a);
        const cand_fast_b = try greedyArgmaxQ2G64Fast(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, null, st);
        defer _ = mlx.mlx_array_free(cand_fast_b);
        var cand_tk_a = try gemvQ2G64Top32RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, top_k_chk, null, st);
        defer cand_tk_a.deinit();
        var cand_tk_b = try gemvQ2G64Top32RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, top_k_chk, null, st);
        defer cand_tk_b.deinit();
        var cand_nolse = try gemvQ2G64Top32RerankHint8NoLse(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, top_k_chk, null, st);
        defer cand_nolse.deinit();
        var cand_p1_a = try q2Pass1Scan(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, 4, true, null, st);
        defer cand_p1_a.deinit();
        var cand_p1_b = try q2Pass1Scan(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, 4, true, null, st);
        defer cand_p1_b.deinit();

        {
            const ev_all = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{
                ref_rr_arr, ref_fast_arr, ref_tk.ids, ref_tk.logprobs,
                cand_rr_a, cand_rr_b, cand_fast_a, cand_fast_b,
                cand_tk_a.ids, cand_tk_a.logprobs, cand_tk_b.ids, cand_tk_b.logprobs,
                cand_nolse.ids, cand_nolse.logprobs,
            }, 14);
            defer _ = mlx.mlx_vector_array_free(ev_all);
            try mlx.check(mlx.mlx_eval(ev_all));
        }
        try evalQ2Pass1Out(&ref_p1, true);
        try evalQ2Pass1Out(&cand_p1_a, true);
        try evalQ2Pass1Out(&cand_p1_b, true);

        const n_tgs_u: usize = @intCast(cand_p1_a.num_tgs);
        const p1_vi_len = m_u * n_tgs_u * 4;
        const p1_ms_len = m_u * n_tgs_u;
        const ref_v = (mlx.mlx_array_data_float32(ref_p1.out_v) orelse return error.NoHostData)[0..p1_vi_len];
        const ref_i = (mlx.mlx_array_data_int32(ref_p1.out_i) orelse return error.NoHostData)[0..p1_vi_len];
        const cand_va = (mlx.mlx_array_data_float32(cand_p1_a.out_v) orelse return error.NoHostData)[0..p1_vi_len];
        const cand_vb = (mlx.mlx_array_data_float32(cand_p1_b.out_v) orelse return error.NoHostData)[0..p1_vi_len];
        const cand_ia = (mlx.mlx_array_data_int32(cand_p1_a.out_i) orelse return error.NoHostData)[0..p1_vi_len];
        const cand_ib = (mlx.mlx_array_data_int32(cand_p1_b.out_i) orelse return error.NoHostData)[0..p1_vi_len];
        const cand_ma = (mlx.mlx_array_data_float32(cand_p1_a.out_max) orelse return error.NoHostData)[0..p1_ms_len];
        const cand_mb = (mlx.mlx_array_data_float32(cand_p1_b.out_max) orelse return error.NoHostData)[0..p1_ms_len];
        const cand_sa = (mlx.mlx_array_data_float32(cand_p1_a.out_sum) orelse return error.NoHostData)[0..p1_ms_len];
        const cand_sb = (mlx.mlx_array_data_float32(cand_p1_b.out_sum) orelse return error.NoHostData)[0..p1_ms_len];

        var det_ok = true;
        var p1_bit_diffs: usize = 0;
        var max_p1_diff: f32 = 0.0;
        for (0..p1_vi_len) |i| {
            if (@as(u32, @bitCast(cand_va[i])) != @as(u32, @bitCast(cand_vb[i])) or cand_ia[i] != cand_ib[i]) {
                det_ok = false;
            }
            if (@as(u32, @bitCast(cand_va[i])) != @as(u32, @bitCast(ref_v[i])) or cand_ia[i] != ref_i[i]) {
                p1_bit_diffs += 1;
            }
            const dv = @abs(cand_va[i] - ref_v[i]);
            if (dv > max_p1_diff) max_p1_diff = dv;
        }
        for (0..p1_ms_len) |i| {
            if (@as(u32, @bitCast(cand_ma[i])) != @as(u32, @bitCast(cand_mb[i])) or @as(u32, @bitCast(cand_sa[i])) != @as(u32, @bitCast(cand_sb[i]))) {
                det_ok = false;
                break;
            }
        }
        const rr_a = (mlx.mlx_array_data_int32(cand_rr_a) orelse return error.NoHostData)[0..m_u];
        const rr_b = (mlx.mlx_array_data_int32(cand_rr_b) orelse return error.NoHostData)[0..m_u];
        const ref_rr = (mlx.mlx_array_data_int32(ref_rr_arr) orelse return error.NoHostData)[0..m_u];
        const fst_a = (mlx.mlx_array_data_int32(cand_fast_a) orelse return error.NoHostData)[0..m_u];
        const fst_b = (mlx.mlx_array_data_int32(cand_fast_b) orelse return error.NoHostData)[0..m_u];
        const ref_fst = (mlx.mlx_array_data_int32(ref_fast_arr) orelse return error.NoHostData)[0..m_u];
        var fast_match: usize = 0;
        for (0..m_u) |r| {
            if (rr_a[r] != rr_b[r] or fst_a[r] != fst_b[r]) det_ok = false;
            if (fst_a[r] == ref_fst[r]) fast_match += 1;
        }

        const tk_u: usize = @intCast(top_k_chk);
        const tk_len = m_u * tk_u;
        const tk_ia = (mlx.mlx_array_data_int32(cand_tk_a.ids) orelse return error.NoHostData)[0..tk_len];
        const tk_ib = (mlx.mlx_array_data_int32(cand_tk_b.ids) orelse return error.NoHostData)[0..tk_len];
        const tk_la = (mlx.mlx_array_data_float32(cand_tk_a.logprobs) orelse return error.NoHostData)[0..tk_len];
        const tk_lb = (mlx.mlx_array_data_float32(cand_tk_b.logprobs) orelse return error.NoHostData)[0..tk_len];
        const ref_tk_i = (mlx.mlx_array_data_int32(ref_tk.ids) orelse return error.NoHostData)[0..tk_len];
        const ref_tk_l = (mlx.mlx_array_data_float32(ref_tk.logprobs) orelse return error.NoHostData)[0..tk_len];
        const nl_i = (mlx.mlx_array_data_int32(cand_nolse.ids) orelse return error.NoHostData)[0..tk_len];
        const nl_v = (mlx.mlx_array_data_float32(cand_nolse.logprobs) orelse return error.NoHostData)[0..tk_len];
        for (0..tk_len) |i| {
            if (tk_ia[i] != tk_ib[i] or @as(u32, @bitCast(tk_la[i])) != @as(u32, @bitCast(tk_lb[i]))) {
                det_ok = false;
                break;
            }
        }

        var rr_top1_match: usize = 0;
        var tk_top1_match: usize = 0;
        var tk_top32_exact: usize = 0;
        var max_lp_diff: f32 = 0.0;
        var nolse_id_diffs: usize = 0;
        var max_nolse_rel_diff: f32 = 0.0;
        for (0..m_u) |r| {
            if (rr_a[r] == ref_rr[r]) rr_top1_match += 1;
            const base = r * tk_u;
            if (tk_ia[base] == ref_tk_i[base]) tk_top1_match += 1;
            for (0..tk_u) |j| {
                const cid = tk_ia[base + j];
                if (nl_i[base + j] != cid) nolse_id_diffs += 1;
                const d_rel = @abs((nl_v[base + j] - nl_v[base]) - (tk_la[base + j] - tk_la[base]));
                if (d_rel > max_nolse_rel_diff) max_nolse_rel_diff = d_rel;
                if (cid == ref_tk_i[base + j]) {
                    tk_top32_exact += 1;
                    const ld = @abs(tk_la[base + j] - ref_tk_l[base + j]);
                    if (ld > max_lp_diff) max_lp_diff = ld;
                }
            }
        }
        const p1_cos = cosineF32(ref_v, cand_va);

        // 3) 20x warm GPU microbench: BM=64 (`Q2_WIDE_NAX`) vs BM=128 weight-stationary (`Q2_WIDE_NAX_M128`)
        var bench_outs: [bench_iters]mlx.mlx_array = @splat(.{ .ctx = null });
        defer for (&bench_outs) |*a| {
            if (a.ctx != null) {
                _ = mlx.mlx_array_free(a.*);
                a.* = .{ .ctx = null };
            }
        };

        var w64_p1_ms: f64 = 0.0;
        var w64_fast_ms: f64 = 0.0;
        var w64_rr_ms: f64 = 0.0;
        var w64_tk_nolse_ms: f64 = 0.0;
        var w64_tk_lse_ms: f64 = 0.0;
        var w128_p1_ms: f64 = 0.0;
        var w128_fast_ms: f64 = 0.0;
        var w128_rr_ms: f64 = 0.0;
        var w128_tk_nolse_ms: f64 = 0.0;
        var w128_tk_lse_ms: f64 = 0.0;

        for ([_]bool{ false, true }) |use_m128_arm| {
            setQ2WideNaxI8Override(false);
            setQ2WideNaxOverride(true);
            setQ2WideNaxM128Override(use_m128_arm);
            for (0..2) |_| {
                var w0 = try q2Pass1Scan(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, 4, false, null, st);
                defer w0.deinit();
                const w1 = try greedyArgmaxQ2G64Fast(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, null, st);
                defer _ = mlx.mlx_array_free(w1);
                const w2 = try greedyArgmaxQ2G64RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, null, st);
                defer _ = mlx.mlx_array_free(w2);
                var w3 = try gemvQ2G64Top32RerankHint8NoLse(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, top_k_chk, null, st);
                defer w3.deinit();
                var w4 = try gemvQ2G64Top32RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, top_k_chk, null, st);
                defer w4.deinit();
                const wv = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ w0.out_v, w1, w2, w3.ids, w4.ids }, 5);
                defer _ = mlx.mlx_vector_array_free(wv);
                try mlx.check(mlx.mlx_eval(wv));
            }

            const tp1 = nowMsDecode();
            for (0..bench_iters) |bi| {
                const p1r = try q2Pass1Scan(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, 4, false, null, st);
                _ = mlx.mlx_array_free(p1r.x_rot);
                _ = mlx.mlx_array_free(p1r.out_i);
                bench_outs[bi] = p1r.out_v;
            }
            {
                const bv = mlx.mlx_vector_array_new_data(&bench_outs, bench_iters);
                defer _ = mlx.mlx_vector_array_free(bv);
                try mlx.check(mlx.mlx_eval(bv));
            }
            const ms_p1 = (nowMsDecode() - tp1) / @as(f64, @floatFromInt(bench_iters));
            for (&bench_outs) |*a| {
                _ = mlx.mlx_array_free(a.*);
                a.* = .{ .ctx = null };
            }

            const t0 = nowMsDecode();
            for (0..bench_iters) |bi| bench_outs[bi] = try greedyArgmaxQ2G64Fast(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, null, st);
            {
                const bv = mlx.mlx_vector_array_new_data(&bench_outs, bench_iters);
                defer _ = mlx.mlx_vector_array_free(bv);
                try mlx.check(mlx.mlx_eval(bv));
            }
            const ms_fast = (nowMsDecode() - t0) / @as(f64, @floatFromInt(bench_iters));
            for (&bench_outs) |*a| {
                _ = mlx.mlx_array_free(a.*);
                a.* = .{ .ctx = null };
            }

            const t1 = nowMsDecode();
            for (0..bench_iters) |bi| bench_outs[bi] = try greedyArgmaxQ2G64RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, null, st);
            {
                const bv = mlx.mlx_vector_array_new_data(&bench_outs, bench_iters);
                defer _ = mlx.mlx_vector_array_free(bv);
                try mlx.check(mlx.mlx_eval(bv));
            }
            const ms_rr = (nowMsDecode() - t1) / @as(f64, @floatFromInt(bench_iters));
            for (&bench_outs) |*a| {
                _ = mlx.mlx_array_free(a.*);
                a.* = .{ .ctx = null };
            }

            const t2 = nowMsDecode();
            for (0..bench_iters) |bi| {
                const res = try gemvQ2G64Top32RerankHint8NoLse(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, top_k_chk, null, st);
                _ = mlx.mlx_array_free(res.logprobs);
                bench_outs[bi] = res.ids;
            }
            {
                const bv = mlx.mlx_vector_array_new_data(&bench_outs, bench_iters);
                defer _ = mlx.mlx_vector_array_free(bv);
                try mlx.check(mlx.mlx_eval(bv));
            }
            const ms_tk_nolse = (nowMsDecode() - t2) / @as(f64, @floatFromInt(bench_iters));
            for (&bench_outs) |*a| {
                _ = mlx.mlx_array_free(a.*);
                a.* = .{ .ctx = null };
            }

            const t3 = nowMsDecode();
            for (0..bench_iters) |bi| {
                const res = try gemvQ2G64Top32RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, top_k_chk, null, st);
                _ = mlx.mlx_array_free(res.logprobs);
                bench_outs[bi] = res.ids;
            }
            {
                const bv = mlx.mlx_vector_array_new_data(&bench_outs, bench_iters);
                defer _ = mlx.mlx_vector_array_free(bv);
                try mlx.check(mlx.mlx_eval(bv));
            }
            const ms_tk_lse = (nowMsDecode() - t3) / @as(f64, @floatFromInt(bench_iters));
            for (&bench_outs) |*a| {
                _ = mlx.mlx_array_free(a.*);
                a.* = .{ .ctx = null };
            }

            if (use_m128_arm) {
                w128_p1_ms = ms_p1;
                w128_fast_ms = ms_fast;
                w128_rr_ms = ms_rr;
                w128_tk_nolse_ms = ms_tk_nolse;
                w128_tk_lse_ms = ms_tk_lse;
            } else {
                w64_p1_ms = ms_p1;
                w64_fast_ms = ms_fast;
                w64_rr_ms = ms_rr;
                w64_tk_nolse_ms = ms_tk_nolse;
                w64_tk_lse_ms = ms_tk_lse;
            }
        }

        const m64_exact_ok = (m_val > 64) or (p1_bit_diffs == 0);
        const case_ok = det_ok and m64_exact_ok and
            std.math.isFinite(p1_cos) and p1_cos >= 0.99999 and
            rr_top1_match == m_u and
            tk_top1_match == m_u and
            tk_top32_exact == tk_len and
            nolse_id_diffs == 0 and
            max_nolse_rel_diff <= 1e-4;
        if (!case_ok) all_ok = false;

        std.debug.print(
            "[wave10c-q2-wstat] M={d:3} K=2048 V=248320 det={s} p1_bit_diffs={d} p1_cos={d:.7} max_p1_diff={e:.2} fast={d}/{d} rr_top1={d}/{d} tk_top32={d}/{d} max_lp_diff={e:.2} nolse_diffs={d}\n",
            .{ m_val, if (det_ok) "0-ULP" else "FAIL", p1_bit_diffs, p1_cos, max_p1_diff, fast_match, m_u, rr_top1_match, m_u, tk_top32_exact, tk_len, max_lp_diff, nolse_id_diffs },
        );
        std.debug.print(
            "  [bench 20x M={d:3}] p1(nolse): bm64={d:.3}ms bm128={d:.3}ms ({d:.2}x) | fast(k1=1): bm64={d:.3}ms bm128={d:.3}ms ({d:.2}x) | rr(k1=4,nolse): bm64={d:.3}ms bm128={d:.3}ms ({d:.2}x) | top32_nolse: bm64={d:.3}ms bm128={d:.3}ms ({d:.2}x) | top32_lse: bm64={d:.3}ms bm128={d:.3}ms ({d:.2}x)\n",
            .{
                m_val,
                w64_p1_ms, w128_p1_ms, w64_p1_ms / @max(w128_p1_ms, 1e-6),
                w64_fast_ms, w128_fast_ms, w64_fast_ms / @max(w128_fast_ms, 1e-6),
                w64_rr_ms, w128_rr_ms, w64_rr_ms / @max(w128_rr_ms, 1e-6),
                w64_tk_nolse_ms, w128_tk_nolse_ms, w64_tk_nolse_ms / @max(w128_tk_nolse_ms, 1e-6),
                w64_tk_lse_ms, w128_tk_lse_ms, w64_tk_lse_ms / @max(w128_tk_lse_ms, 1e-6),
            },
        );
    }

    std.debug.print("gpu-nax hint8_decode: wave10c Q2-G64 weight-stationary BM=128 parity + bench -> {s}\n", .{
        if (all_ok) "ok" else "FAIL",
    });
    if (!all_ok) return error.ParityTestFailed;
}

/// Wave-13C parity, 0-ULP determinism, and 20x warm GPU microbench for opt-in low-SMEM
/// `NSG=4, BN=64 (BN_SG=16), BM_CHUNK=128` NAX Q2-G64 Pass 1 (`TNX_Q2_WIDE_NAX_M128=2`, 9 KB SMEM -> 3 TGs/core)
/// vs BM=64 `Q2_WIDE_NAX` (`M128=0`) and `NSG=8, BN=128` (`M128=1`) at full Qwen4 LM-head shape (`K=2048, V=248320`).
pub fn runWave13Q2LowSmemM128Parity(st: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    defer {
        setQ2WideNaxOverride(null);
        setQ2WideNaxM128ModeOverride(null);
        setQ2WideNaxI8Override(null);
    }

    const vocab: c_int = 248320;
    const k_dim: c_int = 2048;
    const nb: c_int = @divExact(k_dim, 256);
    const top_k_chk: c_int = 32;

    var rk_q = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rk_q);
    try mlx.check(mlx.mlx_random_key(&rk_q, 0x13C1));
    var rk_s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rk_s);
    try mlx.check(mlx.mlx_random_key(&rk_s, 0x13C2));
    const lo_q = mlx.mlx_array_new_int(-127);
    defer _ = mlx.mlx_array_free(lo_q);
    const hi_q = mlx.mlx_array_new_int(127);
    defer _ = mlx.mlx_array_free(hi_q);
    const lo_s = mlx.mlx_array_new_float(0.002);
    defer _ = mlx.mlx_array_free(lo_s);
    const hi_s = mlx.mlx_array_new_float(0.02);
    defer _ = mlx.mlx_array_free(hi_s);

    var h8_q = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h8_q);
    try mlx.check(mlx.mlx_random_randint(&h8_q, lo_q, hi_q, &[_]c_int{ vocab, k_dim }, 2, .int8, rk_q, st));
    var h8_s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h8_s);
    try mlx.check(mlx.mlx_random_uniform(&h8_s, lo_s, hi_s, &[_]c_int{ nb, vocab }, 2, .float32, rk_s, st));
    {
        const ev_w = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ h8_q, h8_s }, 2);
        defer _ = mlx.mlx_vector_array_free(ev_w);
        try mlx.check(mlx.mlx_eval(ev_w));
    }

    var q2w = try quantizeHint8ToQ2G64(h8_q, h8_s, st);
    defer q2w.deinit();
    {
        const ev_q2 = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ q2w.q, q2w.s, q2w.b }, 3);
        defer _ = mlx.mlx_vector_array_free(ev_q2);
        try mlx.check(mlx.mlx_eval(ev_q2));
    }

    var all_ok = true;
    const bench_iters: usize = 20;

    for ([_]c_int{ 64, 65, 128, 192, 256 }) |m_val| {
        const m_u: usize = @intCast(m_val);
        var rk_x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rk_x);
        try mlx.check(mlx.mlx_random_key(&rk_x, 0x13D0 + @as(u64, @intCast(m_val))));
        var x_bf16 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_bf16);
        try mlx.check(mlx.mlx_random_normal(&x_bf16, &[_]c_int{ m_val, k_dim }, 2, .bfloat16, 0.0, 0.3, rk_x, st));
        try mlx.check(mlx.mlx_array_eval(x_bf16));

        // 1) Reference BM=64 W2A16 NAX (`TNX_Q2_WIDE_NAX=1`, `M128=0`)
        setQ2WideNaxI8Override(false);
        setQ2WideNaxOverride(true);
        setQ2WideNaxM128ModeOverride(0);
        const ref_rr_arr = try greedyArgmaxQ2G64RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, null, st);
        defer _ = mlx.mlx_array_free(ref_rr_arr);
        const ref_fast_arr = try greedyArgmaxQ2G64Fast(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, null, st);
        defer _ = mlx.mlx_array_free(ref_fast_arr);
        var ref_tk = try gemvQ2G64Top32RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, top_k_chk, null, st);
        defer ref_tk.deinit();
        var ref_p1 = try q2Pass1Scan(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, 4, true, null, st);
        defer ref_p1.deinit();

        // 2) Candidate low-SMEM BM=128 NSG=4 BN=64 NAX (`TNX_Q2_WIDE_NAX_M128=2`, 2x repeated for 0-ULP det)
        setQ2WideNaxOverride(true);
        setQ2WideNaxM128ModeOverride(2);
        const cand_rr_a = try greedyArgmaxQ2G64RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, null, st);
        defer _ = mlx.mlx_array_free(cand_rr_a);
        const cand_rr_b = try greedyArgmaxQ2G64RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, null, st);
        defer _ = mlx.mlx_array_free(cand_rr_b);
        const cand_fast_a = try greedyArgmaxQ2G64Fast(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, null, st);
        defer _ = mlx.mlx_array_free(cand_fast_a);
        const cand_fast_b = try greedyArgmaxQ2G64Fast(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, null, st);
        defer _ = mlx.mlx_array_free(cand_fast_b);
        var cand_tk_a = try gemvQ2G64Top32RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, top_k_chk, null, st);
        defer cand_tk_a.deinit();
        var cand_tk_b = try gemvQ2G64Top32RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, top_k_chk, null, st);
        defer cand_tk_b.deinit();
        var cand_nolse = try gemvQ2G64Top32RerankHint8NoLse(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, top_k_chk, null, st);
        defer cand_nolse.deinit();
        var cand_p1_a = try q2Pass1Scan(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, 4, true, null, st);
        defer cand_p1_a.deinit();
        var cand_p1_b = try q2Pass1Scan(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, 4, true, null, st);
        defer cand_p1_b.deinit();

        {
            const ev_all = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{
                ref_rr_arr, ref_fast_arr, ref_tk.ids, ref_tk.logprobs,
                cand_rr_a, cand_rr_b, cand_fast_a, cand_fast_b,
                cand_tk_a.ids, cand_tk_a.logprobs, cand_tk_b.ids, cand_tk_b.logprobs,
                cand_nolse.ids, cand_nolse.logprobs,
            }, 14);
            defer _ = mlx.mlx_vector_array_free(ev_all);
            try mlx.check(mlx.mlx_eval(ev_all));
        }
        try evalQ2Pass1Out(&ref_p1, true);
        try evalQ2Pass1Out(&cand_p1_a, true);
        try evalQ2Pass1Out(&cand_p1_b, true);

        const want_tgs: c_int = if (m_val > 64) @divTrunc(vocab + 63, 64) else @divTrunc(vocab + 127, 128);
        const tgs_ok = (cand_p1_a.num_tgs == want_tgs) and (cand_p1_b.num_tgs == want_tgs);
        const n_tgs_u: usize = @intCast(cand_p1_a.num_tgs);
        const p1_vi_len = m_u * n_tgs_u * 4;
        const p1_ms_len = m_u * n_tgs_u;
        const cand_va = (mlx.mlx_array_data_float32(cand_p1_a.out_v) orelse return error.NoHostData)[0..p1_vi_len];
        const cand_vb = (mlx.mlx_array_data_float32(cand_p1_b.out_v) orelse return error.NoHostData)[0..p1_vi_len];
        const cand_ia = (mlx.mlx_array_data_int32(cand_p1_a.out_i) orelse return error.NoHostData)[0..p1_vi_len];
        const cand_ib = (mlx.mlx_array_data_int32(cand_p1_b.out_i) orelse return error.NoHostData)[0..p1_vi_len];
        const cand_ma = (mlx.mlx_array_data_float32(cand_p1_a.out_max) orelse return error.NoHostData)[0..p1_ms_len];
        const cand_mb = (mlx.mlx_array_data_float32(cand_p1_b.out_max) orelse return error.NoHostData)[0..p1_ms_len];
        const cand_sa = (mlx.mlx_array_data_float32(cand_p1_a.out_sum) orelse return error.NoHostData)[0..p1_ms_len];
        const cand_sb = (mlx.mlx_array_data_float32(cand_p1_b.out_sum) orelse return error.NoHostData)[0..p1_ms_len];

        var det_ok = tgs_ok;
        for (0..p1_vi_len) |i| {
            if (@as(u32, @bitCast(cand_va[i])) != @as(u32, @bitCast(cand_vb[i])) or cand_ia[i] != cand_ib[i]) {
                det_ok = false;
                break;
            }
        }
        for (0..p1_ms_len) |i| {
            if (@as(u32, @bitCast(cand_ma[i])) != @as(u32, @bitCast(cand_mb[i])) or @as(u32, @bitCast(cand_sa[i])) != @as(u32, @bitCast(cand_sb[i]))) {
                det_ok = false;
                break;
            }
        }

        // For M == 64, M128=2 must fall through to exact BM=64 path with 0 bit diffs.
        var m64_bit_diffs: usize = 0;
        if (m_val <= 64 and ref_p1.num_tgs == cand_p1_a.num_tgs) {
            const ref_v = (mlx.mlx_array_data_float32(ref_p1.out_v) orelse return error.NoHostData)[0..p1_vi_len];
            const ref_i = (mlx.mlx_array_data_int32(ref_p1.out_i) orelse return error.NoHostData)[0..p1_vi_len];
            for (0..p1_vi_len) |i| {
                if (@as(u32, @bitCast(cand_va[i])) != @as(u32, @bitCast(ref_v[i])) or cand_ia[i] != ref_i[i]) {
                    m64_bit_diffs += 1;
                }
            }
        }

        const rr_a = (mlx.mlx_array_data_int32(cand_rr_a) orelse return error.NoHostData)[0..m_u];
        const rr_b = (mlx.mlx_array_data_int32(cand_rr_b) orelse return error.NoHostData)[0..m_u];
        const ref_rr = (mlx.mlx_array_data_int32(ref_rr_arr) orelse return error.NoHostData)[0..m_u];
        const fst_a = (mlx.mlx_array_data_int32(cand_fast_a) orelse return error.NoHostData)[0..m_u];
        const fst_b = (mlx.mlx_array_data_int32(cand_fast_b) orelse return error.NoHostData)[0..m_u];
        const ref_fst = (mlx.mlx_array_data_int32(ref_fast_arr) orelse return error.NoHostData)[0..m_u];
        var fast_match: usize = 0;
        for (0..m_u) |r| {
            if (rr_a[r] != rr_b[r] or fst_a[r] != fst_b[r]) det_ok = false;
            if (fst_a[r] == ref_fst[r]) fast_match += 1;
        }

        const tk_u: usize = @intCast(top_k_chk);
        const tk_len = m_u * tk_u;
        const tk_ia = (mlx.mlx_array_data_int32(cand_tk_a.ids) orelse return error.NoHostData)[0..tk_len];
        const tk_ib = (mlx.mlx_array_data_int32(cand_tk_b.ids) orelse return error.NoHostData)[0..tk_len];
        const tk_la = (mlx.mlx_array_data_float32(cand_tk_a.logprobs) orelse return error.NoHostData)[0..tk_len];
        const tk_lb = (mlx.mlx_array_data_float32(cand_tk_b.logprobs) orelse return error.NoHostData)[0..tk_len];
        const ref_tk_i = (mlx.mlx_array_data_int32(ref_tk.ids) orelse return error.NoHostData)[0..tk_len];
        const ref_tk_l = (mlx.mlx_array_data_float32(ref_tk.logprobs) orelse return error.NoHostData)[0..tk_len];
        const nl_i = (mlx.mlx_array_data_int32(cand_nolse.ids) orelse return error.NoHostData)[0..tk_len];
        const nl_v = (mlx.mlx_array_data_float32(cand_nolse.logprobs) orelse return error.NoHostData)[0..tk_len];
        for (0..tk_len) |i| {
            if (tk_ia[i] != tk_ib[i] or @as(u32, @bitCast(tk_la[i])) != @as(u32, @bitCast(tk_lb[i]))) {
                det_ok = false;
                break;
            }
        }

        var rr_top1_match: usize = 0;
        var tk_top1_match: usize = 0;
        var tk_top32_exact: usize = 0;
        var max_lp_diff: f32 = 0.0;
        var nolse_id_diffs: usize = 0;
        var max_nolse_rel_diff: f32 = 0.0;
        for (0..m_u) |r| {
            if (rr_a[r] == ref_rr[r]) rr_top1_match += 1;
            const base = r * tk_u;
            if (tk_ia[base] == ref_tk_i[base]) tk_top1_match += 1;
            for (0..tk_u) |j| {
                const cid = tk_ia[base + j];
                if (nl_i[base + j] != cid) nolse_id_diffs += 1;
                const d_rel = @abs((nl_v[base + j] - nl_v[base]) - (tk_la[base + j] - tk_la[base]));
                if (d_rel > max_nolse_rel_diff) max_nolse_rel_diff = d_rel;
                if (cid == ref_tk_i[base + j]) {
                    tk_top32_exact += 1;
                    const ld = @abs(tk_la[base + j] - ref_tk_l[base + j]);
                    if (ld > max_lp_diff) max_lp_diff = ld;
                }
            }
        }

        const case_ok = det_ok and (m64_bit_diffs == 0) and
            rr_top1_match == m_u and
            tk_top1_match == m_u and
            tk_top32_exact == tk_len and
            max_lp_diff <= 1e-4 and
            nolse_id_diffs == 0 and
            max_nolse_rel_diff <= 1e-4;
        if (!case_ok) all_ok = false;

        std.debug.print(
            "[wave13c-q2-lowsmem] M={d:3} K=2048 V=248320 tgs={d} det={s} m64_diffs={d} fast={d}/{d} rr_top1={d}/{d} tk_top32={d}/{d} max_lp_diff={e:.2} nolse_diffs={d}\n",
            .{ m_val, cand_p1_a.num_tgs, if (det_ok) "0-ULP" else "FAIL", m64_bit_diffs, fast_match, m_u, rr_top1_match, m_u, tk_top32_exact, tk_len, max_lp_diff, nolse_id_diffs },
        );

        // 3) 20x warm GPU microbench at M=128 and M=256: BM=64 (M128=0) vs NSG=8/BN=128 (M128=1) vs NSG=4/BN=64 (M128=2)
        if (m_val == 128 or m_val == 256) {
            var bench_outs: [bench_iters]mlx.mlx_array = @splat(.{ .ctx = null });
            defer for (&bench_outs) |*a| {
                if (a.ctx != null) {
                    _ = mlx.mlx_array_free(a.*);
                    a.* = .{ .ctx = null };
                }
            };

            var arm_p1: [3]f64 = .{ 0.0, 0.0, 0.0 };
            var arm_fast: [3]f64 = .{ 0.0, 0.0, 0.0 };
            var arm_rr: [3]f64 = .{ 0.0, 0.0, 0.0 };
            var arm_tk_nolse: [3]f64 = .{ 0.0, 0.0, 0.0 };
            var arm_tk_lse: [3]f64 = .{ 0.0, 0.0, 0.0 };

            for ([_]u8{ 0, 1, 2 }) |arm_mode| {
                const ai: usize = arm_mode;
                setQ2WideNaxI8Override(false);
                setQ2WideNaxOverride(true);
                setQ2WideNaxM128ModeOverride(arm_mode);
                for (0..2) |_| {
                    var w0 = try q2Pass1Scan(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, 4, false, null, st);
                    defer w0.deinit();
                    const w1 = try greedyArgmaxQ2G64Fast(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, null, st);
                    defer _ = mlx.mlx_array_free(w1);
                    const w2 = try greedyArgmaxQ2G64RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, null, st);
                    defer _ = mlx.mlx_array_free(w2);
                    var w3 = try gemvQ2G64Top32RerankHint8NoLse(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, top_k_chk, null, st);
                    defer w3.deinit();
                    var w4 = try gemvQ2G64Top32RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, top_k_chk, null, st);
                    defer w4.deinit();
                    const wv = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ w0.out_v, w1, w2, w3.ids, w4.ids }, 5);
                    defer _ = mlx.mlx_vector_array_free(wv);
                    try mlx.check(mlx.mlx_eval(wv));
                }

                const tp1 = nowMsDecode();
                for (0..bench_iters) |bi| {
                    const p1r = try q2Pass1Scan(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, 4, false, null, st);
                    _ = mlx.mlx_array_free(p1r.x_rot);
                    _ = mlx.mlx_array_free(p1r.out_i);
                    bench_outs[bi] = p1r.out_v;
                }
                {
                    const bv = mlx.mlx_vector_array_new_data(&bench_outs, bench_iters);
                    defer _ = mlx.mlx_vector_array_free(bv);
                    try mlx.check(mlx.mlx_eval(bv));
                }
                arm_p1[ai] = (nowMsDecode() - tp1) / @as(f64, @floatFromInt(bench_iters));
                for (&bench_outs) |*a| {
                    _ = mlx.mlx_array_free(a.*);
                    a.* = .{ .ctx = null };
                }

                const t0 = nowMsDecode();
                for (0..bench_iters) |bi| bench_outs[bi] = try greedyArgmaxQ2G64Fast(x_bf16, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, null, st);
                {
                    const bv = mlx.mlx_vector_array_new_data(&bench_outs, bench_iters);
                    defer _ = mlx.mlx_vector_array_free(bv);
                    try mlx.check(mlx.mlx_eval(bv));
                }
                arm_fast[ai] = (nowMsDecode() - t0) / @as(f64, @floatFromInt(bench_iters));
                for (&bench_outs) |*a| {
                    _ = mlx.mlx_array_free(a.*);
                    a.* = .{ .ctx = null };
                }

                const t1 = nowMsDecode();
                for (0..bench_iters) |bi| bench_outs[bi] = try greedyArgmaxQ2G64RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, null, st);
                {
                    const bv = mlx.mlx_vector_array_new_data(&bench_outs, bench_iters);
                    defer _ = mlx.mlx_vector_array_free(bv);
                    try mlx.check(mlx.mlx_eval(bv));
                }
                arm_rr[ai] = (nowMsDecode() - t1) / @as(f64, @floatFromInt(bench_iters));
                for (&bench_outs) |*a| {
                    _ = mlx.mlx_array_free(a.*);
                    a.* = .{ .ctx = null };
                }

                const t2 = nowMsDecode();
                for (0..bench_iters) |bi| {
                    const res = try gemvQ2G64Top32RerankHint8NoLse(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, top_k_chk, null, st);
                    _ = mlx.mlx_array_free(res.logprobs);
                    bench_outs[bi] = res.ids;
                }
                {
                    const bv = mlx.mlx_vector_array_new_data(&bench_outs, bench_iters);
                    defer _ = mlx.mlx_vector_array_free(bv);
                    try mlx.check(mlx.mlx_eval(bv));
                }
                arm_tk_nolse[ai] = (nowMsDecode() - t2) / @as(f64, @floatFromInt(bench_iters));
                for (&bench_outs) |*a| {
                    _ = mlx.mlx_array_free(a.*);
                    a.* = .{ .ctx = null };
                }

                const t3 = nowMsDecode();
                for (0..bench_iters) |bi| {
                    const res = try gemvQ2G64Top32RerankHint8(x_bf16, q2w.q, q2w.s, q2w.b, h8_q, h8_s, .bfloat16, vocab, top_k_chk, null, st);
                    _ = mlx.mlx_array_free(res.logprobs);
                    bench_outs[bi] = res.ids;
                }
                {
                    const bv = mlx.mlx_vector_array_new_data(&bench_outs, bench_iters);
                    defer _ = mlx.mlx_vector_array_free(bv);
                    try mlx.check(mlx.mlx_eval(bv));
                }
                arm_tk_lse[ai] = (nowMsDecode() - t3) / @as(f64, @floatFromInt(bench_iters));
                for (&bench_outs) |*a| {
                    _ = mlx.mlx_array_free(a.*);
                    a.* = .{ .ctx = null };
                }
            }

            std.debug.print(
                "  [bench 20x M={d:3}] p1(nolse): bm64={d:.3}ms m128v1={d:.3}ms m128v2={d:.3}ms ({d:.2}x) | fast: {d:.3}/{d:.3}/{d:.3}ms ({d:.2}x) | rr: {d:.3}/{d:.3}/{d:.3}ms ({d:.2}x) | top32_nolse: {d:.3}/{d:.3}/{d:.3}ms ({d:.2}x) | top32_lse: {d:.3}/{d:.3}/{d:.3}ms ({d:.2}x)\n",
                .{
                    m_val,
                    arm_p1[0], arm_p1[1], arm_p1[2], arm_p1[0] / @max(arm_p1[2], 1e-6),
                    arm_fast[0], arm_fast[1], arm_fast[2], arm_fast[0] / @max(arm_fast[2], 1e-6),
                    arm_rr[0], arm_rr[1], arm_rr[2], arm_rr[0] / @max(arm_rr[2], 1e-6),
                    arm_tk_nolse[0], arm_tk_nolse[1], arm_tk_nolse[2], arm_tk_nolse[0] / @max(arm_tk_nolse[2], 1e-6),
                    arm_tk_lse[0], arm_tk_lse[1], arm_tk_lse[2], arm_tk_lse[0] / @max(arm_tk_lse[2], 1e-6),
                },
            );
        }
    }

    std.debug.print("gpu-nax hint8_decode: wave13c Q2-G64 low-SMEM NSG=4/BN=64/BM=128 parity + bench -> {s}\n", .{
        if (all_ok) "ok" else "FAIL",
    });
    if (!all_ok) return error.ParityTestFailed;
}
