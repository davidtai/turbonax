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

const max_m = hint8_gemv.max_m;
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
const SRC_STEP3_BLK: [*:0]const u8 = "#define HINT8_STEP 3\n#define IS_ROW_MODE 0\n" ++ SOURCE;
const SRC_STEP3_ROW: [*:0]const u8 = "#define HINT8_STEP 3\n#define IS_ROW_MODE 1\n" ++ SOURCE;
const SRC_STEP6_BLK: [*:0]const u8 = "#define HINT8_STEP 6\n#define IS_ROW_MODE 0\n" ++ SOURCE;
const SRC_STEP6_ROW: [*:0]const u8 = "#define HINT8_STEP 6\n#define IS_ROW_MODE 1\n" ++ SOURCE;
const SRC_STEP7: [*:0]const u8 = "#define HINT8_STEP 7\n#define IS_ROW_MODE 0\n" ++ SOURCE;
const SRC_STEP8_BLK: [*:0]const u8 = "#define HINT8_STEP 8\n#define IS_ROW_MODE 0\n" ++ SOURCE;
const SRC_STEP8_BLK_NSG2: [*:0]const u8 = "#define HINT8_STEP 8\n#define IS_ROW_MODE 0\n#define GEMV_NSG 2\n" ++ SOURCE;
const SRC_STEP9: [*:0]const u8 = "#define HINT8_STEP 9\n#define IS_ROW_MODE 0\n" ++ SOURCE;
const SRC_STEP10: [*:0]const u8 = "#define HINT8_STEP 10\n#define IS_ROW_MODE 0\n" ++ SOURCE;
const SRC_STEP11: [*:0]const u8 = "#define HINT8_STEP 11\n#define IS_ROW_MODE 0\n" ++ SOURCE;
const SRC_STEP12: [*:0]const u8 = "#define HINT8_STEP 12\n#define IS_ROW_MODE 0\n" ++ SOURCE;
const SRC_STEP13: [*:0]const u8 = "#define HINT8_STEP 13\n#define IS_ROW_MODE 0\n" ++ SOURCE;
const SRC_STEP14: [*:0]const u8 = "#define HINT8_STEP 14\n#define IS_ROW_MODE 0\n" ++ SOURCE;
const SRC_STEP15_LSE: [*:0]const u8 = "#define HINT8_STEP 15\n#define IS_ROW_MODE 0\n#define NEED_LSE 1\n" ++ SOURCE;
const SRC_STEP15_NOLSE: [*:0]const u8 = "#define HINT8_STEP 15\n#define IS_ROW_MODE 0\n#define NEED_LSE 0\n" ++ SOURCE;
const SRC_STEP16: [*:0]const u8 = "#define HINT8_STEP 16\n#define IS_ROW_MODE 0\n" ++ SOURCE;
const SRC_STEP17_BLK_LSE: [*:0]const u8 = "#define HINT8_STEP 17\n#define IS_ROW_MODE 0\n#define NEED_LSE 1\n" ++ SOURCE;
const SRC_STEP17_ROW_LSE: [*:0]const u8 = "#define HINT8_STEP 17\n#define IS_ROW_MODE 1\n#define NEED_LSE 1\n" ++ SOURCE;
const SRC_STEP17_BLK_NOLSE: [*:0]const u8 = "#define HINT8_STEP 17\n#define IS_ROW_MODE 0\n#define NEED_LSE 0\n" ++ SOURCE;
const SRC_STEP17_ROW_NOLSE: [*:0]const u8 = "#define HINT8_STEP 17\n#define IS_ROW_MODE 1\n#define NEED_LSE 0\n" ++ SOURCE;
const SRC_STEP18_DIRECT: [*:0]const u8 = "#define HINT8_STEP 18\n#define STAGE_X 0\n#define SUM64_TG 0\n" ++ SOURCE;
const SRC_STEP18_STAGE_X: [*:0]const u8 = "#define HINT8_STEP 18\n#define STAGE_X 1\n#define SUM64_TG 0\n" ++ SOURCE;
const SRC_STEP18_STAGE_SUM: [*:0]const u8 = "#define HINT8_STEP 18\n#define STAGE_X 1\n#define SUM64_TG 1\n" ++ SOURCE;
const SRC_NARROW_BLK_MAJ_64_4: [*:0]const u8 = "#define NARROW_OP 1\n#define IS_BLOCK 1\n#define WS_BLK_MAJOR 1\n#define BN 64\n#define NSG 4\n" ++ NARROW_SOURCE;
const SRC_NARROW_BLK_MAJ_64_2: [*:0]const u8 = "#define NARROW_OP 1\n#define IS_BLOCK 1\n#define WS_BLK_MAJOR 1\n#define BN 64\n#define NSG 2\n" ++ NARROW_SOURCE;
const SRC_NARROW_BLK_MAJ_32_4: [*:0]const u8 = "#define NARROW_OP 1\n#define IS_BLOCK 1\n#define WS_BLK_MAJOR 1\n#define BN 32\n#define NSG 4\n" ++ NARROW_SOURCE;
const SRC_NARROW_BLK_MAJ_32_2: [*:0]const u8 = "#define NARROW_OP 1\n#define IS_BLOCK 1\n#define WS_BLK_MAJOR 1\n#define BN 32\n#define NSG 2\n" ++ NARROW_SOURCE;
const SRC_W8A16_HW_BN64_KS2: [*:0]const u8 = "#define W8A16_MULTI3 0\n#define CB_PER_TG 2\n#define KS_PER_TG 2\n" ++ W8A16_HW_SOURCE;
const SRC_W8A16_HW_BN32_KS4: [*:0]const u8 = "#define W8A16_MULTI3 0\n#define CB_PER_TG 1\n#define KS_PER_TG 4\n" ++ W8A16_HW_SOURCE;

const GemvCfgKey = struct { m: c_int, n: c_int, b_blk: c_int, nsg: c_int, is_row: c_int, pipe: bool, x_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const FusedGemvCfgKey = struct { m: c_int, n: c_int, h_blk: c_int, is_row: c_int, x_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const BmaxReduceCfgKey = struct { vocab: c_int, m: c_int, num_tgs: c_int, shards: c_int };
const BmaxH8CfgKey = struct { m: c_int, b_blk: c_int, vocab: c_int, num_tgs: c_int, is_row: bool, has_mask: bool, cap_bits: u32, inv_cap_bits: u32, x_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const BmaxQ4CfgKey = struct { m: c_int, vocab: c_int, num_tgs: c_int, has_mask: bool, cap_bits: u32, inv_cap_bits: u32, x_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const TopKQ4CfgKey = struct { m: c_int, top_k: c_int, vocab: c_int, num_tgs: c_int, has_mask: bool, cap_bits: u32, inv_cap_bits: u32, x_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const TopKQ4ReduceCfgKey = struct { m: c_int, top_k: c_int, vocab: c_int, num_tgs: c_int };
const TopKQ2CfgKey = struct { m: c_int, vocab: c_int, num_tgs: c_int, top_k_p1: c_int, has_mask: bool, need_lse: bool, stage_x: u8, sum64_tg: bool, cap_bits: u32, inv_cap_bits: u32, x_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const Top32RerankCfgKey = struct { m: c_int, top_k: c_int, vocab: c_int, num_tgs: c_int, top_k_p1: c_int, is_row: bool, need_lse: bool, cap_bits: u32, inv_cap_bits: u32, x_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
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
var g_top32_rerank_cfgs: std.AutoHashMapUnmanaged(Top32RerankCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_q2_fast_reduce_cfgs: std.AutoHashMapUnmanaged(Q2FastReduceCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_narrow_b256f_cfgs: std.AutoHashMapUnmanaged(NarrowCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_gemv_i8_sm_cfgs: std.AutoHashMapUnmanaged(GemvI8SmCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_swiglu_gemv_cfgs: std.AutoHashMapUnmanaged(SwigluGemvCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_q4_g64_gemv_cfgs: std.AutoHashMapUnmanaged(Q4G64GemvCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var gemv_kernels: [12]?mlx.mlx_fast_metal_kernel = @splat(null);
var fused_gemv_kernels: [6]?mlx.mlx_fast_metal_kernel = .{ null, null, null, null, null, null };
var block_argmax_gemv_kernels: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var block_argmax_reduce_kernel: ?mlx.mlx_fast_metal_kernel = null;
var hint8_to_q4_kernel: ?mlx.mlx_fast_metal_kernel = null;
var q4_bmax_gemv_kernel: ?mlx.mlx_fast_metal_kernel = null;
var q4_topk_gemv_kernel: ?mlx.mlx_fast_metal_kernel = null;
var q4_topk_reduce_kernel: ?mlx.mlx_fast_metal_kernel = null;
var hint8_to_q2_kernel: ?mlx.mlx_fast_metal_kernel = null;
var q2_top32_gemv_kernels: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var q2_fast_reduce_kernel: ?mlx.mlx_fast_metal_kernel = null;
var q2_top32_rerank_kernels: [4]?mlx.mlx_fast_metal_kernel = .{ null, null, null, null };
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

fn blockArgmaxGemvKernel(is_row: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const slot = &block_argmax_gemv_kernels[@intFromBool(is_row)];
    if (slot.*) |kern| return kern;
    const kern = try newKernel(
        if (is_row) "tnx_hint8_gemv_bmax_row" else "tnx_hint8_gemv_bmax_blk",
        &.{ "x_rot", "wq", "ws", "mask" },
        &.{ "out_v", "out_i" },
        if (is_row) SRC_STEP6_ROW else SRC_STEP6_BLK,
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

fn q2Top32GemvKernel(need_lse: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const slot = &q2_top32_gemv_kernels[@intFromBool(need_lse)];
    if (slot.*) |kern| return kern;
    const outs_lse = [_][*:0]const u8{ "out_v", "out_i", "out_max", "out_sum" };
    const outs_nolse = [_][*:0]const u8{ "out_v", "out_i" };
    const kern = try newKernel(
        if (need_lse) "tnx_q2_g64_gemv_top32_lse" else "tnx_q2_g64_gemv_top32_nolse",
        &.{ "x_rot", "wq_q2", "ws_q2", "wb_q2", "mask" },
        if (need_lse) &outs_lse else &outs_nolse,
        if (need_lse) SRC_STEP15_LSE else SRC_STEP15_NOLSE,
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

fn q2Top32RerankKernel(is_row: bool, need_lse: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const idx = (@as(usize, @intFromBool(is_row)) << 1) | @as(usize, @intFromBool(need_lse));
    const slot = &q2_top32_rerank_kernels[idx];
    if (slot.*) |kern| return kern;
    const names = [4][*:0]const u8{
        "tnx_q2_top32_rerank_blk_nolse",
        "tnx_q2_top32_rerank_blk_lse",
        "tnx_q2_top32_rerank_row_nolse",
        "tnx_q2_top32_rerank_row_lse",
    };
    const srcs = [4][*:0]const u8{
        SRC_STEP17_BLK_NOLSE,
        SRC_STEP17_BLK_LSE,
        SRC_STEP17_ROW_NOLSE,
        SRC_STEP17_ROW_LSE,
    };
    const ins_lse = [_][*:0]const u8{ "x_rot", "wq", "ws", "out_v", "out_i", "out_max", "out_sum" };
    const ins_nolse = [_][*:0]const u8{ "x_rot", "wq", "ws", "out_v", "out_i" };
    const outs_lse = [_][*:0]const u8{ "top_ids", "top_lps" };
    const outs_nolse = [_][*:0]const u8{"top_ids"};
    const kern = try newKernel(
        names[idx],
        if (need_lse) &ins_lse else &ins_nolse,
        if (need_lse) &outs_lse else &outs_nolse,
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

fn runGemvWithPipe(x_rot: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, m: c_int, n: c_int, b_blk: c_int, use_nsg: c_int, is_row: c_int, use_pipe: bool, out: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    const x_dt = mlx.mlx_array_dtype(x_rot);
    const kern = try gemvKernelWithOpts(is_row != 0, use_nsg, use_pipe);
    const key = GemvCfgKey{ .m = m, .n = n, .b_blk = b_blk, .nsg = use_nsg, .is_row = is_row, .pipe = use_pipe, .x_dt = x_dt, .out_dt = out };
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
        const bn = use_nsg * @divExact(32, lpr);
        const tg_x = use_nsg * 32;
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
pub fn gemvHint8PreRotatedWithPipe(x_rot: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, nsg: c_int, pipe: bool, s: mlx.mlx_stream) !mlx.mlx_array {
    if (hint8_gemv.refusalPreRotated(x_rot, wq, ws, out)) |why| {
        std.debug.print("turbonax: gemvHint8PreRotated refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const xs = mlx.getShape(x_rot);
    const wqs = mlx.getShape(wq);
    const k = xs[1];
    const f = bf64.Format.hint8(@intCast(k)).?;
    const is_row = mlx.getShape(ws).len == 1;
    const b_blk = hint8_gemv.resolveRowBBlk(f, xs[0], k, is_row);
    const use_nsg: c_int = switch (nsg) {
        2, 4, 8 => nsg,
        else => 4,
    };
    return runGemvWithPipe(x_rot, wq, ws, xs[0], wqs[0], b_blk, use_nsg, @intFromBool(is_row), (xs[0] > 1) and pipe, out, s);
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

    const lpr = @divExact(b_blk, 16);
    const bn = 8 * @divExact(32, lpr);
    const num_tgs = @divTrunc(vocab + bn - 1, bn);

    const kern1 = try blockArgmaxGemvKernel(is_row);
    const xrot_dt = mlx.mlx_array_dtype(x_rot);
    const cap_bits: u32 = if (softcap > 0.0) @bitCast(softcap) else 0;
    const inv_cap_bits: u32 = if (softcap > 0.0) @bitCast(@as(f32, 1.0) / softcap) else 0;
    const key1 = BmaxH8CfgKey{ .m = m, .b_blk = b_blk, .vocab = vocab, .num_tgs = num_tgs, .is_row = is_row, .has_mask = has_mask, .cap_bits = cap_bits, .inv_cap_bits = inv_cap_bits, .x_dt = xrot_dt, .out_dt = out };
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
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, num_tgs * 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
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
    const wqs = mlx.getShape(q2_w);
    const wss = mlx.getShape(q2_s);
    const wbs = mlx.getShape(q2_b);
    if (xs.len != 2 or wqs.len != 2 or wss.len != 2 or wbs.len != 2) return error.TurboNaxBadShape;
    const m = xs[0];
    const k = xs[1];
    if (m < 1 or m > max_m or k < 256 or @rem(k, 256) != 0) return error.TurboNaxBadShape;
    if (wqs[1] != @divExact(k, 4) or wss[0] != wqs[0] or wss[1] != @divExact(k, 64) or wbs[0] != wqs[0] or wbs[1] != @divExact(k, 64)) return error.TurboNaxBadShape;
    if (vocab < 1 or vocab > wqs[0]) return error.TurboNaxBadShape;
    if (top_k_p1_in) |tk| {
        if (tk < 1 or tk > 32) return error.TurboNaxBadShape;
    }
    if (mlx.mlx_array_dtype(q2_w) != .uint8 or mlx.mlx_array_dtype(q2_s) != .float16 or mlx.mlx_array_dtype(q2_b) != .float16) return error.TurboNaxBadShape;
    if (out_dt != .bfloat16 and out_dt != .float16 and out_dt != .float32) return error.TurboNaxBadShape;

    const x_rot = try hint8_gemv.rotateHint8XWithDtype(x, .float16, s);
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

    const bn: c_int = 128;
    const num_tgs = @divTrunc(vocab + bn - 1, bn);
    const top_k_p1: c_int = top_k_p1_in orelse if (num_tgs >= 8) 4 else 32;
    const xrot_dt = mlx.mlx_array_dtype(x_rot);
    const stage_x = q2StageXMode(m, k, stage_x_mode_override);
    const sum64_tg = (k <= 2048);
    const cap_bits: u32 = 0;
    const inv_cap_bits: u32 = 0;

    const kern1 = try q2Top32GemvKernel(need_lse);
    const key1 = TopKQ2CfgKey{
        .m = m,
        .vocab = vocab,
        .num_tgs = num_tgs,
        .top_k_p1 = top_k_p1,
        .has_mask = has_mask,
        .need_lse = need_lse,
        .stage_x = stage_x,
        .sum64_tg = sum64_tg,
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
        const osh_v = if (top_k_p1 == 1 and !need_lse) osh_s[0..2] else osh_k[0..3];
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, osh_v.ptr, osh_v.len, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, osh_v.ptr, osh_v.len, .int32));
        if (need_lse) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &osh_s, osh_s.len, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &osh_s, osh_s.len, .float32));
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, num_tgs * 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM", m));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HAS_MASK", @intFromBool(has_mask)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "VOCAB", vocab));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NUM_TGS", num_tgs));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TOP_K_P1", top_k_p1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "STAGE_X", @as(c_int, stage_x)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SUM64_TG", @intFromBool(sum64_tg)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SOFTCAP_BITS", @bitCast(cap_bits)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "INV_SOFTCAP_BITS", @bitCast(inv_cap_bits)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "XT", xrot_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "TY", out_dt));
        try g_topk_q2_cfgs.put(std.heap.c_allocator, key1, cfg);
        break :blk_cfg1 cfg;
    };
    _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const ins1 = [_]mlx.mlx_array{ x_rot, q2_w, q2_s, q2_b, mask_arr };
    const iv1 = mlx.mlx_vector_array_new_data(&ins1, ins1.len);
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
    const wqs = mlx.getShape(p1.x_rot);
    const h8qs = mlx.getShape(h8_q);
    const h8ss = mlx.getShape(h8_s);
    const k = wqs[1];
    if (vocab < 1 or h8qs.len != 2 or h8qs[1] != k or h8qs[0] < vocab) return error.TurboNaxBadShape;
    if (p1.top_k_p1 < 1 or p1.top_k_p1 > 32) return error.TurboNaxBadShape;
    if (need_lse and (top_k < 1 or top_k > 32 or top_k > vocab)) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(h8_q) != .int8 or mlx.mlx_array_dtype(h8_s) != .float32) return error.TurboNaxBadShape;
    const is_row = (h8ss.len == 1 and h8ss[0] == h8qs[0]);
    if (!is_row and (h8ss.len != 2 or h8ss[0] != @divExact(k, 256) or h8ss[1] != h8qs[0])) return error.TurboNaxBadShape;

    const cap_bits: u32 = 0;
    const inv_cap_bits: u32 = 0;
    const kern2 = try q2Top32RerankKernel(is_row, need_lse);
    const key2 = Top32RerankCfgKey{
        .m = p1.m,
        .top_k = top_k,
        .vocab = vocab,
        .num_tgs = p1.num_tgs,
        .top_k_p1 = p1.top_k_p1,
        .is_row = is_row,
        .need_lse = need_lse,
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
        if (need_lse) {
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

/// Coarse-to-fine Q2-G64 top-32 scan + exact HINT8 32-row rerank (`M = 1..16`, `top_k = 1..8`).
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
    if (top_k < 1 or top_k > 32 or top_k > vocab) return error.TurboNaxBadShape;
    if (mlx.getShape(h8_q).len != 2 or mlx.getShape(q2_w).len != 2 or mlx.getShape(h8_q)[0] != mlx.getShape(q2_w)[0]) return error.TurboNaxBadShape;
    var p1 = try q2Pass1Scan(x, q2_w, q2_s, q2_b, out_dt, vocab, null, true, suppress_mask_opt, s);
    defer p1.deinit();

    const ov2 = try q2Top32RerankPass2(&p1, h8_q, h8_s, out_dt, vocab, top_k, true, s);
    defer _ = mlx.mlx_vector_array_free(ov2);

    var top_ids = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(top_ids);
    var top_lps = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(top_lps);
    try mlx.check(mlx.mlx_vector_array_get(&top_ids, ov2, 0));
    try mlx.check(mlx.mlx_vector_array_get(&top_lps, ov2, 1));
    return .{ .ids = top_ids, .logprobs = top_lps };
}

/// Coarse-to-fine Q2-G64 top-32 + exact HINT8 32-row rerank greedy argmax (`M = 1..16`) -> `[M]` int32 (no LSE).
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

/// Fast no-rerank Q2-G64 greedy argmax (`M = 1..16`) -> `[M]` int32 (Pass 1 TOP_K_P1=1 + 1-pass argmax merge, 0 HINT8 reads).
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
