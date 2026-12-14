//! TurboNAX QSA (Query-Sparse Attention) kernels for Qwen4-35B-A3B (`n_idx=4, idx_hd=128, ratio=4, H=16, kv_h=2, hd=256, BF16`):
//!   - `qsaScoreFused`: NAX 16x32x16 fused `sum_h max(0, dot(q_rope[0, h, q_row, :], pooled_k[0, blk, :]))` in f32
//!   - `qsaSelectTopBlocks`: MSD radix top-k visible block selection (smaller index wins ties, sorted ascending, `0x7fffffff` padded)
//!   - `qsaGatherSdpaPrefill`: sparse flash-attention prefill over selected blocks + per-query causal tail (NAX 16x32x32 + general fallback)
//!   - `qsaGatherSdpaDecode`: split-KV sparse decode attention specialized for `S = 1` (and small `S <= 16`)
//!   - `runParityTests`: parity suite comparing all four ops against dense reference math

const std = @import("std");
const dispatch_env = @import("../dispatch_env.zig");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const int8_attn = @import("../dit/int8_attn.zig");

const QSA_METAL_SRC = @embedFile("qsa.metal");
const QSA_HDR_NAX: [*:0]const u8 = "#define QSA_HEADER_NAX\n" ++ QSA_METAL_SRC;
const QSA_HDR_STD: [*:0]const u8 = "#define QSA_HEADER_STD\n" ++ QSA_METAL_SRC;
const QSA_SRC_SCORE: [*:0]const u8 = "#define QSA_KERNEL 1\n" ++ QSA_METAL_SRC;
const QSA_SRC_SELECT: [*:0]const u8 = "#define QSA_KERNEL 2\n" ++ QSA_METAL_SRC;
const QSA_SRC_SELECT_PACKED: [*:0]const u8 = "#define QSA_KERNEL 2\n#define QSA_SELECT_PACKED 1\n" ++ QSA_METAL_SRC;
const QSA_SRC_SELECT_SPLIT_LOCAL: [*:0]const u8 = "#define QSA_KERNEL 3\n" ++ QSA_METAL_SRC;
const QSA_SRC_SELECT_SPLIT_MERGE: [*:0]const u8 = "#define QSA_KERNEL 4\n" ++ QSA_METAL_SRC;
const QSA_SRC_SELECT_SPLIT_MERGE_LOC: [*:0]const u8 = "#define QSA_KERNEL 4\n#define QSA_LOC_SCORE 1\n" ++ QSA_METAL_SRC;
const QSA_SRC_PREFILL_NAX: [*:0]const u8 = "#define QSA_KERNEL 5\n" ++ QSA_METAL_SRC;
const QSA_SRC_SCORE_I8: [*:0]const u8 = "#define QSA_KERNEL 12\n" ++ QSA_METAL_SRC;
const QSA_SRC_PREFILL_NAX_I8: [*:0]const u8 = "#define QSA_KERNEL 14\n" ++ QSA_METAL_SRC;
const QSA_SRC_PREFILL_SG: [*:0]const u8 = "#define QSA_KERNEL 6\n" ++ QSA_METAL_SRC;
const QSA_SRC_DECODE_PARTS: [*:0]const u8 = "#define QSA_KERNEL 7\n" ++ QSA_METAL_SRC;
const QSA_SRC_DECODE_MERGE: [*:0]const u8 = "#define QSA_KERNEL 8\n" ++ QSA_METAL_SRC;
const QSA_SRC_SMALL_S_PARTS: [*:0]const u8 = "#define QSA_KERNEL 9\n" ++ QSA_METAL_SRC;
const QSA_SRC_SMALL_S_MERGE: [*:0]const u8 = "#define QSA_KERNEL 10\n" ++ QSA_METAL_SRC;
const QSA_SRC_TREE_PARTS: [*:0]const u8 = "#define QSA_KERNEL 15\n" ++ QSA_METAL_SRC;
const QSA_SRC_TREE_DECODE_PARTS: [*:0]const u8 = "#define QSA_KERNEL 16\n" ++ QSA_METAL_SRC;
const QSA_SRC_SCORE_EXTRA: [*:0]const u8 = "#define QSA_KERNEL 17\n" ++ QSA_METAL_SRC;
const QSA_SRC_SCORE_DECODE: [*:0]const u8 = "#define QSA_KERNEL 18\n" ++ QSA_METAL_SRC;
const QSA_SRC_SCORE_DECODE_JOIN4_NAX: [*:0]const u8 = "#define QSA_KERNEL 18\n#define QSA_SCORE_JOIN4_NAX 1\n" ++ QSA_METAL_SRC;
const QSA_SRC_SCORE_DECODE_EXTRA: [*:0]const u8 = "#define QSA_KERNEL 18\n#define QSA_SCORE_DEC_EXTRA 1\n" ++ QSA_METAL_SRC;
const QSA_SRC_SCORE_DECODE_EXTRA_JOIN4_NAX: [*:0]const u8 = "#define QSA_KERNEL 18\n#define QSA_SCORE_DEC_EXTRA 1\n#define QSA_SCORE_JOIN4_NAX 1\n" ++ QSA_METAL_SRC;
const QSA_SRC_PREP_IDX_Q: [*:0]const u8 = "#define QSA_KERNEL 19\n" ++ QSA_METAL_SRC;
const QSA_SRC_PREFILL_NAX_PAIRED: [*:0]const u8 = "#define QSA_KERNEL 20\n" ++ QSA_METAL_SRC;
const QSA_SRC_PREFILL_NAX_I8_PAIRED: [*:0]const u8 = "#define QSA_KERNEL 21\n" ++ QSA_METAL_SRC;
const QSA_SRC_KVSTATS_PART: [*:0]const u8 = "#define QSA_KERNEL 22\n" ++ QSA_METAL_SRC;
const QSA_SRC_KVSTATS_MERGE: [*:0]const u8 = "#define QSA_KERNEL 23\n" ++ QSA_METAL_SRC;
const QSA_SRC_KVPREP_256: [*:0]const u8 = "#define QSA_KERNEL 24\n" ++ QSA_METAL_SRC;
const QSA_SRC_PREFILL_NAX_I8_GROUP4: [*:0]const u8 = "#define QSA_KERNEL 25\n" ++ QSA_METAL_SRC;
const QSA_SRC_ATTN_PREFILL_QKV_PREP: [*:0]const u8 = "#define QSA_KERNEL 26\n#define K26_QUANT_Q 0\n" ++ QSA_METAL_SRC;
const QSA_SRC_ATTN_PREFILL_QKV_PREP_QUANT: [*:0]const u8 = "#define QSA_KERNEL 26\n#define K26_QUANT_Q 1\n" ++ QSA_METAL_SRC;
const QSA_SRC_ATTN_PREFILL_QKV_PREP_QUANT_FAST: [*:0]const u8 = "#define QSA_KERNEL 31\n" ++ QSA_METAL_SRC;
const QSA_SRC_ATTN_PREFILL_QKV_PREP_QUANT_FAST_K31F: [*:0]const u8 = "#define QSA_KERNEL 31\n#define K31_FAST 1\n" ++ QSA_METAL_SRC;
const QSA_SRC_SCORE_SELECT_FUSED_I8: [*:0]const u8 = "#define QSA_KERNEL 32\n" ++ QSA_METAL_SRC;
const QSA_SRC_SCORE_SELECT_SPLIT_I8: [*:0]const u8 = "#define QSA_KERNEL 33\n" ++ QSA_METAL_SRC;
const QSA_SRC_DENSE_CAUSAL_NAX_I8_PAIRED: [*:0]const u8 = "#define QSA_KERNEL 27\n" ++ QSA_METAL_SRC;
const QSA_SRC_PREFILL_NAX_I8_WIDE: [*:0]const u8 = "#define QSA_KERNEL 28\n" ++ QSA_METAL_SRC;
const QSA_SRC_DENSE_CAUSAL_NAX_I8_V2: [*:0]const u8 = "#define QSA_KERNEL 29\n" ++ QSA_METAL_SRC;
const QSA_SRC_SELECT_BATCH: [*:0]const u8 = "#define QSA_KERNEL 2\n#define QSA_SELECT_BATCH 1\n" ++ QSA_METAL_SRC;
const QSA_SRC_SELECT_BATCH_PACKED: [*:0]const u8 = "#define QSA_KERNEL 2\n#define QSA_SELECT_BATCH 1\n#define QSA_SELECT_PACKED 1\n" ++ QSA_METAL_SRC;
const QSA_SRC_TREE_DEC_BATCH: [*:0]const u8 = "#define QSA_KERNEL 34\n#define QSA_TREE_BATCH_NO_STRIDES 0\n" ++ QSA_METAL_SRC;
const QSA_SRC_TREE_DEC_BATCH_NO_STRIDES: [*:0]const u8 = "#define QSA_KERNEL 34\n#define QSA_TREE_BATCH_NO_STRIDES 1\n" ++ QSA_METAL_SRC;
const QSA_SRC_TREE_DEC_BATCH_MULTIQ: [*:0]const u8 = "#define QSA_KERNEL 37\n#define QSA_TREE_BATCH_NO_STRIDES 0\n" ++ QSA_METAL_SRC;
const QSA_SRC_TREE_DEC_BATCH_MULTIQ_NO_STRIDES: [*:0]const u8 = "#define QSA_KERNEL 37\n#define QSA_TREE_BATCH_NO_STRIDES 1\n" ++ QSA_METAL_SRC;
const QSA_SRC_TREE_DEC_BATCH_MULTIQ_W8: [*:0]const u8 = "#define QSA_KERNEL 37\n#define QSA_TREE_BATCH_NO_STRIDES 0\n#define K37_ALLOW_W8 1\n" ++ QSA_METAL_SRC;
const QSA_SRC_TREE_DEC_BATCH_MULTIQ_NS_W8: [*:0]const u8 = "#define QSA_KERNEL 37\n#define QSA_TREE_BATCH_NO_STRIDES 1\n#define K37_ALLOW_W8 1\n" ++ QSA_METAL_SRC;
const QSA_SRC_TREE_DEC_BATCH_MULTIQ_F1: [*:0]const u8 = "#define QSA_KERNEL 37\n#define QSA_TREE_BATCH_NO_STRIDES 0\n#define K37_FAST_MODE 1\n" ++ QSA_METAL_SRC;
const QSA_SRC_TREE_DEC_BATCH_MULTIQ_NS_F1: [*:0]const u8 = "#define QSA_KERNEL 37\n#define QSA_TREE_BATCH_NO_STRIDES 1\n#define K37_FAST_MODE 1\n" ++ QSA_METAL_SRC;
const QSA_SRC_TREE_DEC_BATCH_MULTIQ_F2: [*:0]const u8 = "#define QSA_KERNEL 37\n#define QSA_TREE_BATCH_NO_STRIDES 0\n#define K37_FAST_MODE 2\n" ++ QSA_METAL_SRC;
const QSA_SRC_TREE_DEC_BATCH_MULTIQ_NS_F2: [*:0]const u8 = "#define QSA_KERNEL 37\n#define QSA_TREE_BATCH_NO_STRIDES 1\n#define K37_FAST_MODE 2\n" ++ QSA_METAL_SRC;
const QSA_SRC_TREE_DEC_SOLO_MULTIQ: [*:0]const u8 = "#define QSA_KERNEL 37\n#define QSA_TREE_BATCH_NO_STRIDES 0\n#define QSA_TREE_BATCH_SOLO 1\n#define K37_ALLOW_W8 1\n" ++ QSA_METAL_SRC;
const QSA_SRC_SCORE_DEC_BATCH: [*:0]const u8 = "#define QSA_KERNEL 35\n" ++ QSA_METAL_SRC;
const QSA_SRC_POOL_NORM_ROPE_QUANT: [*:0]const u8 = "#define QSA_KERNEL 36\n" ++ QSA_METAL_SRC;
const QSA_SRC_TAIL_COMMIT_BATCH: [*:0]const u8 = "#define QSA_KERNEL 38\n" ++ QSA_METAL_SRC;
const QSA_SRC_RING_APPEND_SLOTS: [*:0]const u8 = "#define QSA_KERNEL 39\n" ++ QSA_METAL_SRC;
const QSA_SRC_TREE_DEC_POOLED: [*:0]const u8 = "#define QSA_KERNEL 40\n#define K40_MULTIQ 0\n" ++ QSA_METAL_SRC;
const QSA_SRC_TREE_DEC_POOLED_MULTIQ: [*:0]const u8 = "#define QSA_KERNEL 40\n#define K40_MULTIQ 1\n" ++ QSA_METAL_SRC;
const QSA_SRC_TREE_DEC_POOLED_MULTIQ_W8: [*:0]const u8 = "#define QSA_KERNEL 40\n#define K40_MULTIQ 1\n#define K40_ALLOW_W8 1\n" ++ QSA_METAL_SRC;
const QSA_SRC_TREE_DEC_POOLED_MULTIQ_F1: [*:0]const u8 = "#define QSA_KERNEL 40\n#define K40_MULTIQ 1\n#define K40_FAST_MODE 1\n" ++ QSA_METAL_SRC;
const QSA_SRC_TREE_DEC_POOLED_MULTIQ_F2: [*:0]const u8 = "#define QSA_KERNEL 40\n#define K40_MULTIQ 1\n#define K40_FAST_MODE 2\n" ++ QSA_METAL_SRC;
const QSA_SRC_KV_POOL_APPEND_BATCH: [*:0]const u8 = "#define QSA_KERNEL 41\n" ++ QSA_METAL_SRC;
const QSA_SRC_KV_POOL_APPEND_BATCH_PATHPACK: [*:0]const u8 = "#define QSA_KERNEL 41\n#define PATH_PACK 1\n" ++ QSA_METAL_SRC;
const QSA_SRC_POOL_COMMIT_TAILS_BLOCKS: [*:0]const u8 = "#define QSA_KERNEL 42\n" ++ QSA_METAL_SRC;
const QSA_SRC_POOL_COMMIT_TAILS_BLOCKS_PATHPACK: [*:0]const u8 = "#define QSA_KERNEL 42\n#define PATH_PACK 1\n" ++ QSA_METAL_SRC;
const QSA_SRC_SCORE_DEC_POOLED: [*:0]const u8 = "#define QSA_KERNEL 43\n" ++ QSA_METAL_SRC;

const QSA_HEAD_DIM: c_int = 256;
const QSA_IDX_HEADS: c_int = 4;
const QSA_IDX_DIM: c_int = 128;
const QSA_SELECT_TG_DEFAULT: c_int = 1024;
const QSA_SELECT_SPLIT_G: c_int = 16;
const QSA_SELECT_SPLIT_MIN_NB: c_int = 24576;
const QSA_SELECT_SPLIT_MAX_ROWS: c_int = 15;
const QSA_DECODE_CH: c_int = 32;
const QSA_DECODE_MAX_NS: c_int = 4096;
const QSA_SMALL_S_NSPLIT: c_int = 16;
const QSA_SMALL_S_BK: c_int = 16;
const QSA_SENTINEL: i32 = std.math.maxInt(i32);

var g_qsa_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;

var g_kern_score: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_score_i8: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_score_select_fused_i8: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_score_select_split_i8: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_select: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_select_packed: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_select_split_local: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_select_split_merge: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_select_split_merge_loc: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_prefill_nax: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_prefill_nax_paired: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_kvprep_256: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_prefill_nax_i8: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_prefill_nax_i8_paired: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_prefill_nax_i8_group4: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_attn_prefill_qkv_prep: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_attn_prefill_qkv_prep_quant: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_attn_prefill_qkv_prep_quant_fast: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_attn_prefill_qkv_prep_quant_fast_k31f: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_dense_causal_nax_i8_paired: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_dense_causal_nax_i8_v2: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_prefill_nax_i8_wide: ?mlx.mlx_fast_metal_kernel = null;
var g_dense_causal_prewarmed: std.atomic.Value(bool) = .init(false);
var g_qsa_prefill_prewarmed: std.atomic.Value(bool) = .init(false);
var g_kern_kvstats_part: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_kvstats_merge: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_prefill_sg: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_decode_parts: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_decode_merge: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_small_s_parts: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_small_s_merge: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_tree_parts: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_tree_dec_parts: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_score_extra: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_score_decode: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_score_decode_join4_nax: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_score_decode_extra: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_score_decode_extra_join4_nax: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_select_batch: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_select_batch_packed: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_tree_dec_batch: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_tree_dec_batch_no_strides: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_tree_dec_batch_multiq: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_tree_dec_batch_multiq_no_strides: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_tree_dec_batch_multiq_w8: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_tree_dec_batch_multiq_ns_w8: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_tree_dec_batch_multiq_f1: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_tree_dec_batch_multiq_ns_f1: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_tree_dec_batch_multiq_f2: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_tree_dec_batch_multiq_ns_f2: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_tree_dec_solo_multiq: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_score_dec_batch: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_prep_idx_q: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_pool_norm_rope_quant: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_tail_commit_batch: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_ring_append_slots: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_tree_dec_pooled: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_tree_dec_pooled_multiq: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_tree_dec_pooled_multiq_w8: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_tree_dec_pooled_multiq_f1: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_tree_dec_pooled_multiq_f2: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_kv_pool_append_batch: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_kv_pool_append_batch_pathpack: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_pool_commit_tails_blocks: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_pool_commit_tails_blocks_pathpack: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_score_dec_pooled: ?mlx.mlx_fast_metal_kernel = null;
var g_dummy_blocks: mlx.mlx_array = .{ .ctx = null };
var g_dummy_anc_u32: mlx.mlx_array = .{ .ctx = null };
var g_dummy_pos: mlx.mlx_array = .{ .ctx = null };
var g_dummy_tail: mlx.mlx_array = .{ .ctx = null };
var g_dummy_dep: mlx.mlx_array = .{ .ctx = null };
var g_qsa_tree_dec_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled(default)
var g_qsa_tree_multiq_mode: std.atomic.Value(i32) = .init(-1); // -1=unset, 0=off(default), 1=ch256(K34), 2=multiq(K37+ch256)
var g_qsa_k37_fast_mode: std.atomic.Value(i32) = .init(-1); // -1=unset, 0=off(default), 1=q_reg_f32+MAX_W, 2=q_raw+MAX_W
var g_qsa_k37_w8_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled(default)
var g_qsa_solo_multiq_mode: std.atomic.Value(i32) = .init(-1); // -1=unset, 0=off(default), 1=ch64, 2=ns40(80TG), 3=ch128

fn qsaTreeDecodeEnabled() bool {
    const cached = g_qsa_tree_dec_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_QSA_TREE_DEC")) |v| v[0] != '0' else true;
    g_qsa_tree_dec_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

pub fn qsaTreeMultiQMode() i32 {
    const cached = g_qsa_tree_multiq_mode.load(.monotonic);
    if (cached >= 0) return cached;
    var mode_val: i32 = 0;
    if (std.c.getenv("TNX_QSA_TREE_MULTIQ")) |v| {
        if (v[0] == '1') {
            mode_val = 1;
        } else if (v[0] == '2') {
            mode_val = 2;
        }
    }
    g_qsa_tree_multiq_mode.store(mode_val, .monotonic);
    return mode_val;
}

/// Opt-in K37 fast mode (`TNX_QSA_K37_FAST`: `0` = off default, `1` = hoisted pre-scaled f32 Q regs + MAX_W template, `2` = hoisted packed uint4 Q regs + MAX_W template).
pub fn qsaK37FastMode() i32 {
    const cached = g_qsa_k37_fast_mode.load(.monotonic);
    if (cached >= 0) return cached;
    var mode_val: i32 = 0;
    if (std.c.getenv("TNX_QSA_K37_FAST")) |v| {
        if (v[0] == '1') {
            mode_val = 1;
        } else if (v[0] == '2') {
            mode_val = 2;
        }
    }
    g_qsa_k37_fast_mode.store(mode_val, .monotonic);
    return mode_val;
}

/// Opt-in K37/K40 Multi-Q `MAX_W = 6..8` specialization (`TNX_QSA_K37_W8=1`, default OFF).
/// Keeps steady-state `W <= 5` on the original `K37_MAX_W = 5` (<= 16 KB SMEM) kernels with zero register/SMEM impact,
/// while allowing straggler-tail `W in 6..8` lanes (`GROUP_W16=6, GROUP_W8/W4/W2=8`) to stay in fast KV-sharing K37/K40.
pub fn qsaK37W8Enabled() bool {
    const cached = g_qsa_k37_w8_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("TNX_QSA_K37_W8")) |v| v[0] == '1' else false;
    g_qsa_k37_w8_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

/// Opt-in Wave 21B B=1 solo Multi-Q KV-sharing verify (`TNX_QSA_SOLO_MULTIQ`: `0` = default OFF,
/// `1` = K37 solo Multi-Q `ch=64` (`NS=33`), `2` = 80-core aligned `NS=40` (`80 TGs` at `hkv=2`),
/// `3` = `ch=128` (`NS=17`, half union/merge overhead)).
/// Routes `qsaGatherSdpaTreeExact` (`W=2..8` chain/tree, plus `W=9..12` tree via 2x `W<=6` Multi-Q chunks)
/// through union-block KV sharing (`QSA_KERNEL == 37`, zero float atomics, 0-ULP bit-for-bit repeatable).
pub fn qsaSoloMultiQMode() i32 {
    const cached = g_qsa_solo_multiq_mode.load(.monotonic);
    if (cached >= 0) return cached;
    var mode_val: i32 = 0;
    if (std.c.getenv("TNX_QSA_SOLO_MULTIQ")) |v| {
        if (v[0] == '1') {
            mode_val = 1;
        } else if (v[0] == '2') {
            mode_val = 2;
        } else if (v[0] == '3') {
            mode_val = 3;
        }
    }
    g_qsa_solo_multiq_mode.store(mode_val, .monotonic);
    return mode_val;
}

/// Resets cached solo Multi-Q env knob so unit tests calling `setenv` take effect immediately.
pub fn reloadQsaSoloMultiQEnv() void {
    g_qsa_solo_multiq_mode.store(-1, .monotonic);
}

fn qsaK12Mode() c_int {
    if (std.c.getenv("TNX_QSA_K12_MODE")) |v| {
        if (v[0] >= '0' and v[0] <= '3') return @intCast(v[0] - '0');
    }
    return 1;
}

fn qsaK14Mode() c_int {
    if (std.c.getenv("TNX_QSA_K14_MODE")) |v| {
        const s = std.mem.sliceTo(v, 0);
        if (s.len > 0) {
            if (std.fmt.parseInt(c_int, s, 10)) |parsed| {
                if (parsed >= 0 and parsed <= 15) return parsed;
            } else |_| {}
        }
    }
    return 1;
}

fn qsaK14Nsg() c_int {
    if (std.c.getenv("TNX_QSA_K14_NSG")) |v| {
        if (v[0] == '1') return 1;
        if (v[0] == '2') return 2;
    }
    return 2;
}

fn qsaK14GridMode() c_int {
    if (std.c.getenv("TNX_QSA_K14_GRID_MODE")) |v| {
        if (v[0] == '1') return 1;
        if (v[0] == '0') return 0;
    }
    return 0;
}

fn qsaK21SmemEnabled() bool {
    return dispatch_env.leadingFlag("TNX_QSA_K21_SMEM") orelse false;
}

fn qsaK21Mode() c_int {
    if (std.c.getenv("TNX_QSA_K21_MODE")) |v| {
        const s = std.mem.sliceTo(v, 0);
        if (s.len > 0) {
            if (std.fmt.parseInt(c_int, s, 10)) |parsed| {
                if (parsed >= 0 and parsed <= 20) return parsed;
            } else |_| {}
        }
    }
    if (qsaK21SmemEnabled()) return 7;
    return 0;
}

fn qsaBlkKvVecOpt() ?bool {
    return dispatch_env.leadingFlag("TNX_QSA_BLK_KV_VEC");
}

fn qsaK21MirrorOpt() ?bool {
    return dispatch_env.leadingFlag("TNX_QSA_K21_MIRROR");
}

fn qsaKvZerocopyEnabled() bool {
    return dispatch_env.leadingFlag("TNX_QSA_KV_ZEROCOPY") orelse false;
}

fn qsaPairThresh() c_int {
    if (std.c.getenv("TNX_QSA_PAIR_THRESH")) |v| {
        const s = std.mem.sliceTo(v, 0);
        if (s.len > 0) {
            if (std.fmt.parseInt(c_int, s, 10)) |parsed| {
                if (parsed >= 0 and parsed <= 1000) return parsed;
            } else |_| {}
        }
    }
    return 5;
}

fn qsaK27Mode() c_int {
    if (std.c.getenv("TNX_QSA_K27_MODE")) |v| {
        if (v[0] == '3') return 3;
        if (v[0] == '0') return 0;
    }
    return 0;
}

fn qsaXchgI16Mode() c_int {
    if (std.c.getenv("TNX_QSA_XCHG_I16")) |v| {
        const s = std.mem.sliceTo(v, 0);
        if (std.mem.eql(u8, s, "1")) return 1;
        if (std.mem.eql(u8, s, "2")) return 2;
    }
    return 0;
}

fn qsaK27V2Enabled() bool {
    return dispatch_env.leadingFlag("TNX_QSA_K27_V2") orelse false;
}

fn qsaK27Nsg() c_int {
    if (std.c.getenv("TNX_QSA_K27_NSG")) |v| {
        if (v[0] == '8') return 8;
        if (v[0] == '4') return 4;
    }
    return 4;
}

fn qsaK2FastEnabled() bool {
    return dispatch_env.leadingFlag("TNX_QSA_K2_FAST") orelse false;
}

/// Opt-in #1751 Joined-4-Head 32x64 NAX decode block score (`TNX_QSA_SCORE_JOIN4_NAX=1`, default `0`).
pub fn qsaScoreJoin4NaxEnabled() bool {
    if (std.c.getenv("TNX_QSA_SCORE_JOIN4_NAX")) |v| {
        if (v[0] == '1') return true;
        if (v[0] == '0') return false;
    }
    return false;
}

/// Opt-in #1751 Packed `gt | (eq << 16)` single-scan QSA radix select (`TNX_QSA_SELECT_PACKED=1`, default `0`).
pub fn qsaSelectPackedEnabled() bool {
    if (std.c.getenv("TNX_QSA_SELECT_PACKED")) |v| {
        if (v[0] == '1') return true;
        if (v[0] == '0') return false;
    }
    return false;
}

fn qsaK2Tg256FastEnabled() bool {
    return dispatch_env.leadingFlag("TNX_QSA_K2_TG256_FAST") orelse false;
}

pub fn qsaK26FastEnabled() bool {
    return dispatch_env.leadingFlag("TNX_QSA_K26_FAST") orelse false;
}

pub fn qsaK31FastEnabled() bool {
    return dispatch_env.leadingFlag("TNX_QSA_K31_FAST") orelse false;
}

fn qsaGroup4Enabled() bool {
    return dispatch_env.leadingFlag("TNX_QSA_GROUP4") orelse false;
}

fn qsaK25Nsg() c_int {
    if (std.c.getenv("TNX_QSA_K25_NSG")) |v| {
        if (v[0] == '2') return 2;
        if (v[0] == '4') return 4;
    }
    return 4;
}

fn qsaK28WideEnabled() bool {
    return dispatch_env.leadingFlag("TNX_QSA_K28_WIDE") orelse false;
}

fn qsaK28Mode() c_int {
    if (std.c.getenv("TNX_QSA_K28_MODE")) |v| {
        if (v[0] == '0' or v[0] == '1') return @intCast(v[0] - '0');
    }
    return 0;
}

fn qsaAdaptivePairExplicit() ?bool {
    return dispatch_env.leadingFlag("TNX_QSA_ADAPTIVE_PAIR");
}

fn qsaAdaptivePairEnabled() bool {
    return qsaAdaptivePairExplicit() orelse true;
}

fn qsaPairedOverride() ?bool {
    return dispatch_env.leadingFlag("TNX_QSA_PAIRED_NAX") orelse dispatch_env.leadingFlag("TNX_QSA_PAIRED");
}

fn CfgCache(comptime KeyT: type, comptime NOut: usize) type {
    return struct {
        map: std.AutoHashMapUnmanaged(KeyT, [NOut]mlx.mlx_fast_metal_kernel_config) = .{},

        fn get(self: *const @This(), key_val: KeyT) ?[NOut]mlx.mlx_fast_metal_kernel_config {
            return self.map.get(key_val);
        }

        fn put(self: *@This(), key_val: KeyT, cfg_vals: [NOut]mlx.mlx_fast_metal_kernel_config) !void {
            try self.map.put(std.heap.c_allocator, key_val, cfg_vals);
        }
    };
}

const ScoreCfgKey = struct { nsg: c_int, rows: c_int, nb: c_int, use_h4: u8 };
const ScoreI8CfgKey = struct { nsg: c_int, nsh: c_int, rows: c_int, nb: c_int, k12_mode: c_int, out_dt: mlx.mlx_dtype };
const ScoreSelectFusedI8CfgKey = struct { rows: c_int, nb: c_int, kb: c_int, max_steps: c_int };
const ScoreSelectSplitI8CfgKey = struct { rows: c_int, g_slices: c_int, kb: c_int, max_steps: c_int };
const SelectCfgKey = struct { rows: c_int, kb: c_int, tg: c_int, digits: c_int, k2_fast: u8, items_thr: c_int, dtype: mlx.mlx_dtype };
const SelectSplitCfgKey = struct { rows: c_int, kb: c_int, slice_tg: c_int, merge_tg: c_int, digits: c_int, dtype: mlx.mlx_dtype };
const SelectSplitMergeLocCfgKey = struct { rows: c_int, kb: c_int, merge_tg: c_int, digits: c_int, dtype: mlx.mlx_dtype };
const PrefillNaxCfgKey = struct { hq: c_int, hkv: c_int, seq: c_int, gqa: c_int, dtype: mlx.mlx_dtype };
const PrefillNaxI8CfgKey = struct { hq: c_int, hkv: c_int, seq: c_int, gqa: c_int, k14_mode: c_int, k14_nsg: c_int, k14_grid_mode: c_int, dtype: mlx.mlx_dtype };
const PrefillNaxPairedCfgKey = struct { hq: c_int, hkv: c_int, seq: c_int, topk_cap: c_int, dtype: mlx.mlx_dtype };
const PrefillNaxI8PairedCfgKey = struct { hq: c_int, hkv: c_int, seq: c_int, topk_cap: c_int, k21_mode: c_int, adaptive_pair: c_int, pair_thresh: c_int, blk_kv_vec: bool, k21_mirror: bool, xchg_i16: c_int, dtype: mlx.mlx_dtype };
const PrefillNaxI8Group4CfgKey = struct { hq: c_int, hkv: c_int, seq: c_int, nsg: c_int, dtype: mlx.mlx_dtype };
const AttnPrefillQkvCfgKey = struct { hq: c_int, hk: c_int, seq: c_int, dt: mlx.mlx_dtype, qt: mlx.mlx_dtype, kt: mlx.mlx_dtype };
const DenseCausalNaxI8CfgKey = struct { hq: c_int, hkv: c_int, seq: c_int, k27_mode: c_int, xchg_i16: c_int, dtype: mlx.mlx_dtype };
const DenseCausalNaxI8V2CfgKey = struct { hq: c_int, hkv: c_int, seq: c_int, nsg: c_int, dtype: mlx.mlx_dtype };
const PrefillNaxI8WideCfgKey = struct { hq: c_int, hkv: c_int, seq: c_int, k28_mode: c_int, dtype: mlx.mlx_dtype };
const KvprepCfgKey = struct { hkv: c_int, kv: c_int, blk_kv: bool, blk_kv_vec: bool, dtype: mlx.mlx_dtype };
const KvstatsCfgKey = struct { hkv: c_int, kv: c_int, n_splits: c_int, dtype: mlx.mlx_dtype };
const PrefillSgCfgKey = struct { hq: c_int, hkv: c_int, seq: c_int, nsg: c_int, dtype: mlx.mlx_dtype };
const DecodeCfgKey = struct { hq: c_int, hkv: c_int, gqa: c_int, ns: c_int, ratio_div: c_int, dtype: mlx.mlx_dtype };
const SmallSCfgKey = struct { hq: c_int, hkv: c_int, seq: c_int, nsg: c_int, dtype: mlx.mlx_dtype };
const TreeCfgKey = struct { hq: c_int, hkv: c_int, seq: c_int, nsg: c_int, nsplit: c_int, tree_mode: u8, dtype: mlx.mlx_dtype };
const TreeDecCfgKey = struct { hq: c_int, hkv: c_int, gqa: c_int, seq: c_int, ns: c_int, ch: c_int, tree_mode: u8, dtype: mlx.mlx_dtype };
const ScoreExtraCfgKey = struct { n_q: c_int, n_extra: c_int, knorm_dt: mlx.mlx_dtype };
const ScoreDecodeCfgKey = struct { rows: c_int, nb: c_int, use_join4_nax: bool };
const ScoreDecodeExtraCfgKey = struct { rows: c_int, nb_hist: c_int, n_extra: c_int, knorm_dt: mlx.mlx_dtype, use_join4_nax: bool };
const SelectBatchCfgKey = struct { b_cnt: c_int, w_max: c_int, nb_max: c_int, kb: c_int, m_tot: c_int, tg: c_int, digits: c_int, k2_fast: u8, items_thr: c_int, dtype: mlx.mlx_dtype };
const TreeDecBatchCfgKey = struct { hq: c_int, hkv: c_int, gqa: c_int, m_chunk: c_int, ns: c_int, ch: c_int, dtype: mlx.mlx_dtype };
const TreeDecBatchMultiQCfgKey = struct { hq: c_int, hkv: c_int, gqa: c_int, n_act: c_int, m_chunk: c_int, ns: c_int, max_w: c_int, dtype: mlx.mlx_dtype };
const ScoreDecBatchCfgKey = struct { b_cnt: c_int, rows: c_int, nb_max: c_int, n_hist_tgs_max: c_int, n_extra_max: c_int, knorm_dt: mlx.mlx_dtype };
const PrepIdxQCfgKey = struct { n_q: c_int, qnorm_dt: mlx.mlx_dtype };
const PoolNormRopeQuantCfgKey = struct { n_new: c_int, knorm_dt: mlx.mlx_dtype };
const TailCommitBatchCfgKey = struct { k_cnt: c_int, total_blk_rows: c_int, grid_y: c_int, ratio: c_int, dim: c_int, dtype: mlx.mlx_dtype };
const RingAppendSlotsCfgKey = struct { k_cnt: c_int, step_s: c_int, ring_rows: c_int, dim: c_int, dtype: mlx.mlx_dtype };
const TreeDecPooledCfgKey = struct { hq: c_int, hkv: c_int, gqa: c_int, m_tot: c_int, ns: c_int, ch: c_int, dtype: mlx.mlx_dtype };
const TreeDecPooledMultiQCfgKey = struct { hq: c_int, hkv: c_int, gqa: c_int, n_act: c_int, m_tot: c_int, ns: c_int, max_w: c_int, dtype: mlx.mlx_dtype };
const KvPoolAppendBatchCfgKey = struct { b_cnt: c_int, hkv: c_int, max_acc_len: c_int, dtype: mlx.mlx_dtype, path_pack: bool };
const PoolCommitTailsBlocksCfgKey = struct { b_cnt: c_int, knorm_dt: mlx.mlx_dtype, path_pack: bool };
const ScoreDecPooledCfgKey = struct { b_cnt: c_int, rows: c_int, nb_max: c_int, n_hist_tgs_max: c_int, n_extra_max: c_int, knorm_dt: mlx.mlx_dtype };

var g_cfg_score = CfgCache(ScoreCfgKey, 1){};
var g_cfg_score_i8 = CfgCache(ScoreI8CfgKey, 1){};
var g_cfg_score_select_fused_i8 = CfgCache(ScoreSelectFusedI8CfgKey, 1){};
var g_cfg_score_select_split_i8 = CfgCache(ScoreSelectSplitI8CfgKey, 1){};
var g_cfg_select = CfgCache(SelectCfgKey, 1){};
var g_cfg_select_split = CfgCache(SelectSplitCfgKey, 2){};
var g_cfg_select_split_merge_loc = CfgCache(SelectSplitMergeLocCfgKey, 1){};
var g_cfg_prefill_nax = CfgCache(PrefillNaxCfgKey, 1){};
var g_cfg_prefill_nax_paired = CfgCache(PrefillNaxPairedCfgKey, 1){};
var g_cfg_kvprep_256 = CfgCache(KvprepCfgKey, 1){};
var g_cfg_kvstats = CfgCache(KvstatsCfgKey, 2){};
var g_cfg_prefill_nax_i8 = CfgCache(PrefillNaxI8CfgKey, 1){};
var g_cfg_prefill_nax_i8_paired = CfgCache(PrefillNaxI8PairedCfgKey, 1){};
var g_cfg_prefill_nax_i8_group4 = CfgCache(PrefillNaxI8Group4CfgKey, 1){};
var g_cfg_attn_prefill_qkv_prep = CfgCache(AttnPrefillQkvCfgKey, 1){};
var g_cfg_attn_prefill_qkv_prep_quant = CfgCache(AttnPrefillQkvCfgKey, 1){};
var g_cfg_attn_prefill_qkv_prep_quant_fast = CfgCache(AttnPrefillQkvCfgKey, 1){};
var g_cfg_attn_prefill_qkv_prep_quant_fast_k31f = CfgCache(AttnPrefillQkvCfgKey, 1){};
var g_cfg_dense_causal_nax_i8_paired = CfgCache(DenseCausalNaxI8CfgKey, 1){};
var g_cfg_dense_causal_nax_i8_v2 = CfgCache(DenseCausalNaxI8V2CfgKey, 1){};
var g_cfg_prefill_nax_i8_wide = CfgCache(PrefillNaxI8WideCfgKey, 1){};
var g_cfg_prefill_sg = CfgCache(PrefillSgCfgKey, 1){};
var g_cfg_decode = CfgCache(DecodeCfgKey, 2){};
var g_cfg_small_s = CfgCache(SmallSCfgKey, 2){};
var g_cfg_tree = CfgCache(TreeCfgKey, 2){};
var g_cfg_tree_dec = CfgCache(TreeDecCfgKey, 2){};
var g_cfg_score_extra = CfgCache(ScoreExtraCfgKey, 1){};
var g_cfg_score_decode = CfgCache(ScoreDecodeCfgKey, 1){};
var g_cfg_score_decode_extra = CfgCache(ScoreDecodeExtraCfgKey, 1){};
var g_cfg_select_batch = CfgCache(SelectBatchCfgKey, 1){};
var g_cfg_tree_dec_batch = CfgCache(TreeDecBatchCfgKey, 2){};
var g_cfg_tree_dec_batch_multiq = CfgCache(TreeDecBatchMultiQCfgKey, 2){};
var g_cfg_tree_dec_solo_multiq = CfgCache(TreeDecBatchMultiQCfgKey, 2){};
var g_cfg_score_dec_batch = CfgCache(ScoreDecBatchCfgKey, 1){};
var g_cfg_prep_idx_q = CfgCache(PrepIdxQCfgKey, 1){};
var g_cfg_pool_norm_rope_quant = CfgCache(PoolNormRopeQuantCfgKey, 1){};
var g_cfg_tail_commit_batch = CfgCache(TailCommitBatchCfgKey, 1){};
var g_cfg_ring_append_slots = CfgCache(RingAppendSlotsCfgKey, 1){};
var g_cfg_tree_dec_pooled = CfgCache(TreeDecPooledCfgKey, 2){};
var g_cfg_tree_dec_pooled_multiq = CfgCache(TreeDecPooledMultiQCfgKey, 2){};
var g_cfg_kv_pool_append_batch = CfgCache(KvPoolAppendBatchCfgKey, 1){};
var g_cfg_pool_commit_tails_blocks = CfgCache(PoolCommitTailsBlocksCfgKey, 1){};
var g_cfg_score_dec_pooled = CfgCache(ScoreDecPooledCfgKey, 1){};

const DecodeSource = struct {
    body: [:0]u8,
    header: [:0]u8,

    fn deinit(self: DecodeSource) void {
        std.heap.c_allocator.free(self.body);
        std.heap.c_allocator.free(self.header);
    }
};

// Only the independent decode arms (opt-in via `TNX_QSA_DECODE_SOURCE=1`,
// verbose logging with `TNX_QSA_DECODE_SOURCE=2`; default OFF). Keep the header prologue
// and final #endif in both strings, with the original defines and body unchanged.
fn decodeSource(src: [*:0]const u8, hdr: [*:0]const u8) ?DecodeSource {
    const enabled = std.c.getenv("TNX_QSA_DECODE_SOURCE") orelse return null;
    const val_flag = std.mem.span(enabled);
    if (!std.mem.eql(u8, val_flag, "1") and !std.mem.eql(u8, val_flag, "2")) return null;
    const verbose = std.mem.eql(u8, val_flag, "2");
    const body = std.mem.span(src);
    const header = std.mem.span(hdr);
    if (!std.mem.endsWith(u8, body, QSA_METAL_SRC) or !std.mem.endsWith(u8, header, QSA_METAL_SRC)) return null;
    const prefix = body[0 .. body.len - QSA_METAL_SRC.len];
    const hp = header[0 .. header.len - QSA_METAL_SRC.len];
    const define = "#define QSA_KERNEL ";
    if (!std.mem.startsWith(u8, prefix, define) or std.mem.find(u8, hp, "#define QSA_HEADER_") == null) return null;
    const val = prefix[define.len..];
    const id = val[0 .. std.mem.findScalar(u8, val, '\n') orelse return null];
    const chain = "\n#elif QSA_KERNEL == ";
    const first = std.mem.find(u8, QSA_METAL_SRC, chain ++ "1\n") orelse return null;
    const number = std.fmt.parseInt(u8, id, 10) catch return null;
    switch (number) {
        7, 8, 9, 10, 15, 16, 17, 18, 19, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43 => {},
        else => return null,
    }
    var marker_buf: [48]u8 = undefined;
    const marker = std.fmt.bufPrint(&marker_buf, chain ++ "{s}\n", .{id}) catch return null;
    const begin = std.mem.find(u8, QSA_METAL_SRC, marker) orelse return null;
    const close = std.mem.findLast(u8, QSA_METAL_SRC, "\n#endif") orelse return null;
    const end = std.mem.findPos(u8, QSA_METAL_SRC, begin + 1, chain) orelse close;
    if (begin <= first or begin >= close or end > close) return null;
    const alloc = std.heap.c_allocator;
    const h = std.fmt.allocPrintSentinel(alloc, "{s}{s}{s}", .{ hp, QSA_METAL_SRC[0..first], QSA_METAL_SRC[close..] }, 0) catch return null;
    const b = std.fmt.allocPrintSentinel(alloc, "{s}{s}{s}{s}", .{ prefix, QSA_METAL_SRC[0..first], QSA_METAL_SRC[begin..end], QSA_METAL_SRC[close..] }, 0) catch {
        alloc.free(h);
        return null;
    };
    if (verbose) std.debug.print("[QSA_DECODE_SOURCE] k={s} body={d} header={d}\n", .{ id, b.len, h.len });
    return .{ .body = b, .header = h };
}

fn compileMetalKernel(
    slot: *?mlx.mlx_fast_metal_kernel,
    kern_name: [*:0]const u8,
    in_names: []const [*:0]const u8,
    out_names: []const [*:0]const u8,
    src_text: [*:0]const u8,
    hdr_text: [*:0]const u8,
    row_contig: bool,
) !mlx.mlx_fast_metal_kernel {
    if (slot.*) |existing| return existing;
    const in_vec = mlx.mlx_vector_string_new_data(in_names.ptr, in_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(out_names.ptr, out_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const compact = decodeSource(src_text, hdr_text);
    defer if (compact) |selected| selected.deinit();
    const compiled = mlx.mlx_fast_metal_kernel_new(kern_name, in_vec, out_vec, if (compact) |selected| selected.body.ptr else src_text, if (compact) |selected| selected.header.ptr else hdr_text, row_contig, false);
    if (compiled.ctx == null) return error.MetalKernelCompileFailed;
    slot.* = compiled;
    return compiled;
}

fn getDummyBlocks() mlx.mlx_array {
    if (g_dummy_blocks.ctx == null) {
        const vals = [_]i32{ QSA_SENTINEL, QSA_SENTINEL, QSA_SENTINEL, QSA_SENTINEL, QSA_SENTINEL, QSA_SENTINEL, QSA_SENTINEL, QSA_SENTINEL };
        g_dummy_blocks = mlx.mlx_array_new_data(&vals, &[_]c_int{ 1, 1, 8 }, 3, .int32);
    }
    return g_dummy_blocks;
}

fn getDummyAncU32() mlx.mlx_array {
    _ = std.c.pthread_mutex_lock(&g_qsa_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
    if (g_dummy_anc_u32.ctx == null) {
        const z: [16]u32 = @splat(0);
        g_dummy_anc_u32 = mlx.mlx_array_new_data(&z, &[_]c_int{16}, 1, .uint32);
    }
    return g_dummy_anc_u32;
}

fn getDummyDep() mlx.mlx_array {
    if (g_dummy_dep.ctx == null) {
        const z = [_]i32{0};
        g_dummy_dep = mlx.mlx_array_new_data(&z, &[_]c_int{1}, 1, .int32);
    }
    return g_dummy_dep;
}

fn makeI32Params(p0: i32, p1: i32, p2: i32, p3: i32, p4: i32, p5: i32) mlx.mlx_array {
    const vals = [8]i32{ p0, p1, p2, p3, p4, p5, 0, 0 };
    return mlx.mlx_array_new_data(&vals, &[_]c_int{8}, 1, .int32);
}

fn makeI32Params8(p0: i32, p1: i32, p2: i32, p3: i32, p4: i32, p5: i32, p6: i32, p7: i32) mlx.mlx_array {
    const vals = [8]i32{ p0, p1, p2, p3, p4, p5, p6, p7 };
    return mlx.mlx_array_new_data(&vals, &[_]c_int{8}, 1, .int32);
}

fn emptyZeros(shape_slice: []const c_int, dt: mlx.mlx_dtype, stream: mlx.mlx_stream) !mlx.mlx_array {
    var out_arr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_arr);
    try mlx.check(mlx.mlx_zeros(&out_arr, shape_slice.ptr, shape_slice.len, dt, stream));
    return out_arr;
}

fn qsaScoreFallback(q_rope: mlx.mlx_array, pooled_k: mlx.mlx_array, stream: mlx.mlx_stream) !mlx.mlx_array {
    const ps = mlx.getShape(pooled_k);
    var q32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q32);
    try mlx.check(mlx.mlx_astype(&q32, q_rope, .float32, stream));

    var p4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(p4);
    try mlx.check(mlx.mlx_reshape(&p4, pooled_k, &[_]c_int{ ps[0], 1, ps[1], ps[2] }, 4, stream));

    const perm_k = [_]c_int{ 0, 1, 3, 2 };
    var kt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kt);
    try mlx.check(mlx.mlx_transpose_axes(&kt, p4, &perm_k, 4, stream));

    var k32t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k32t);
    try mlx.check(mlx.mlx_astype(&k32t, kt, .float32, stream));

    var dots = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dots);
    try mlx.check(mlx.mlx_matmul(&dots, q32, k32t, stream));

    const zero_sc = mlx.mlx_array_new_float(0.0);
    defer _ = mlx.mlx_array_free(zero_sc);
    var relu_sc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(relu_sc);
    try mlx.check(mlx.mlx_maximum(&relu_sc, dots, zero_sc, stream));

    var out_sc = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_sc);
    try mlx.check(mlx.mlx_sum_axis(&out_sc, relu_sc, 1, false, stream));
    return out_sc;
}

/// Fused QSA extra-block pool + RMSNorm + RoPE + ReLU-sum block scoring for tree verify.
/// `q_rope [1, 4, n_q, 128] bf16`, `cat_2d [cat_rows, 128] bf16`, `idx_k_norm [128]`,
/// `gather_ids [n_extra * n_q * ratio] i32`, `vis_flags [n_extra * n_q] i32` -> `[1, n_q, n_extra] f32`.
pub fn qsaScoreExtraBlocks(
    q_rope: mlx.mlx_array,
    cat_2d: mlx.mlx_array,
    idx_k_norm: mlx.mlx_array,
    gather_ids: mlx.mlx_array,
    vis_flags: mlx.mlx_array,
    n_q: c_int,
    n_extra: c_int,
    ratio: c_int,
    rope_dims: c_int,
    abs_blk0: c_int,
    rope_theta: f32,
    eps: f32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (n_q < 1 or n_extra < 1 or ratio < 1) return error.InvalidShape;
    if (rope_dims != 64 and rope_dims != 0) return error.InvalidShape;
    const knorm_dt = mlx.mlx_array_dtype(idx_k_norm);
    if (knorm_dt != .bfloat16 and knorm_dt != .float32 and knorm_dt != .float16) return error.InvalidShape;

    const theta_bits: i32 = @bitCast(rope_theta);
    const eps_bits: i32 = @bitCast(eps);
    const pvals = [7]i32{ n_q, n_extra, ratio, rope_dims, abs_blk0, theta_bits, eps_bits };
    const params_arr = mlx.mlx_array_new_data(&pvals, &[_]c_int{7}, 1, .int32);
    defer _ = mlx.mlx_array_free(params_arr);

    _ = std.c.pthread_mutex_lock(&g_qsa_mu);
    const kern = compileMetalKernel(
        &g_kern_score_extra,
        "tnx_qsa_score_extra_blocks",
        &.{ "Q_ROPE", "CAT", "KNORM", "GIDS", "VFLAGS", "PARAMS" },
        &.{"OUT"},
        QSA_SRC_SCORE_EXTRA,
        QSA_HDR_STD,
        true,
    ) catch |err_k| {
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        return err_k;
    };
    const key = ScoreExtraCfgKey{ .n_q = n_q, .n_extra = n_extra, .knorm_dt = knorm_dt };
    const cfgs = g_cfg_score_extra.get(key) orelse blk_cfg: {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        }
        const osh = [_]c_int{ 1, n_q, n_extra };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &osh, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, n_q * 32, n_extra, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "KNORM_T", knorm_dt));
        const pair = [1]mlx.mlx_fast_metal_kernel_config{cfg};
        try g_cfg_score_extra.put(key, pair);
        break :blk_cfg pair;
    };
    _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

    const ins = [_]mlx.mlx_array{ q_rope, cat_2d, idx_k_norm, gather_ids, vis_flags, params_arr };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfgs[0], s));

    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

/// Fused decode (`n_q <= 16`) QSA scoring over historical `pooled_k [1, nb_hist, 128]`
/// AND extra blocks pooled on the fly from `(tail_opt, kraw)` -> `[1, n_q, nb_hist + n_extra] f32`.
pub fn qsaScoreDecodeWithExtra(
    q_rope: mlx.mlx_array,
    pooled_k: mlx.mlx_array,
    tail_opt: ?mlx.mlx_array,
    kraw: mlx.mlx_array,
    idx_k_norm: mlx.mlx_array,
    gather_ids: mlx.mlx_array,
    vis_flags: mlx.mlx_array,
    n_q: c_int,
    nb_hist: c_int,
    n_extra: c_int,
    ratio: c_int,
    n_htail: c_int,
    rope_dims: c_int,
    abs_blk0: c_int,
    rope_theta: f32,
    eps: f32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (!mlx.streamIsGpu(s)) return error.InvalidArgument;
    if (q_rope.ctx == null or pooled_k.ctx == null or kraw.ctx == null or idx_k_norm.ctx == null or gather_ids.ctx == null or vis_flags.ctx == null) {
        return error.InvalidArgument;
    }
    if (n_q < 1 or n_q > 16 or nb_hist < 1 or n_extra < 1 or ratio < 1 or n_htail < 0) return error.InvalidShape;
    if (rope_dims != 64 and rope_dims != 0) return error.InvalidShape;

    if (mlx.mlx_array_ndim(q_rope) != 4 or mlx.mlx_array_ndim(pooled_k) != 3) return error.InvalidShape;
    const qs = mlx.getShape(q_rope);
    const ps = mlx.getShape(pooled_k);
    if (qs[0] != 1 or qs[1] != QSA_IDX_HEADS or qs[2] != n_q or qs[3] != QSA_IDX_DIM) return error.InvalidShape;
    if (ps[0] != 1 or ps[1] != nb_hist or ps[2] != QSA_IDX_DIM) return error.InvalidShape;
    if (mlx.mlx_array_dtype(q_rope) != .bfloat16 or mlx.mlx_array_dtype(pooled_k) != .bfloat16) return error.InvalidShape;

    const k_ndim = mlx.mlx_array_ndim(kraw);
    const k_sh = mlx.getShape(kraw);
    if ((k_ndim != 2 and k_ndim != 3) or k_sh[k_ndim - 1] != QSA_IDX_DIM or mlx.mlx_array_dtype(kraw) != .bfloat16) {
        return error.InvalidShape;
    }
    if (k_ndim == 3 and k_sh[0] != 1) return error.InvalidShape;

    if (n_htail > 0) {
        const tail = tail_opt orelse return error.InvalidArgument;
        const t_ndim = mlx.mlx_array_ndim(tail);
        const t_sh = mlx.getShape(tail);
        if ((t_ndim != 2 and t_ndim != 3) or t_sh[t_ndim - 1] != QSA_IDX_DIM or mlx.mlx_array_dtype(tail) != .bfloat16) {
            return error.InvalidShape;
        }
        if (t_ndim == 3 and t_sh[0] != 1) return error.InvalidShape;
        if (t_sh[t_ndim - 2] < n_htail) return error.InvalidShape;
    }

    const knorm_dt = mlx.mlx_array_dtype(idx_k_norm);
    if (knorm_dt != .bfloat16 and knorm_dt != .float32 and knorm_dt != .float16) return error.InvalidShape;
    if (mlx.mlx_array_size(idx_k_norm) != QSA_IDX_DIM) return error.InvalidShape;
    if (mlx.mlx_array_dtype(gather_ids) != .int32 or mlx.mlx_array_dtype(vis_flags) != .int32) return error.InvalidShape;

    const theta_bits: i32 = @bitCast(rope_theta);
    const eps_bits: i32 = @bitCast(eps);
    const pvals = [9]i32{ n_q, nb_hist, n_extra, ratio, n_htail, rope_dims, abs_blk0, theta_bits, eps_bits };
    const params_arr = mlx.mlx_array_new_data(&pvals, &[_]c_int{9}, 1, .int32);
    defer _ = mlx.mlx_array_free(params_arr);

    const use_join4_nax = qsaScoreJoin4NaxEnabled() and n_q <= 8 and sdk.mlx_device.naxAvailable();

    _ = std.c.pthread_mutex_lock(&g_qsa_mu);
    const tail_in: mlx.mlx_array = if (n_htail > 0) tail_opt.? else blk_dt: {
        if (g_dummy_tail.ctx == null) {
            const zero_bf16: [QSA_IDX_DIM]u16 = @splat(0);
            g_dummy_tail = mlx.mlx_array_new_data(&zero_bf16, &[_]c_int{ 1, QSA_IDX_DIM }, 2, .bfloat16);
        }
        break :blk_dt g_dummy_tail;
    };
    const kern = (if (use_join4_nax) compileMetalKernel(
        &g_kern_score_decode_extra_join4_nax,
        "tnx_qsa_score_decode_extra_join4_nax",
        &.{ "Q", "POOL", "TAIL", "KRAW", "KNORM", "GIDS", "VFLAGS", "PARAMS" },
        &.{"OUT"},
        QSA_SRC_SCORE_DECODE_EXTRA_JOIN4_NAX,
        QSA_HDR_NAX,
        true,
    ) else compileMetalKernel(
        &g_kern_score_decode_extra,
        "tnx_qsa_score_decode_extra",
        &.{ "Q", "POOL", "TAIL", "KRAW", "KNORM", "GIDS", "VFLAGS", "PARAMS" },
        &.{"OUT"},
        QSA_SRC_SCORE_DECODE_EXTRA,
        QSA_HDR_STD,
        true,
    )) catch |err_k| {
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        return err_k;
    };
    const key = ScoreDecodeExtraCfgKey{ .rows = n_q, .nb_hist = nb_hist, .n_extra = n_extra, .knorm_dt = knorm_dt, .use_join4_nax = use_join4_nax };
    const cfgs = g_cfg_score_decode_extra.get(key) orelse blk_cfg: {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        }
        const osh = [_]c_int{ 1, n_q, nb_hist + n_extra };
        const n_hist_tgs: c_int = if (use_join4_nax) @divTrunc(nb_hist + 63, 64) else @divTrunc(nb_hist + 15, 16);
        const tg_sz: c_int = if (use_join4_nax) 128 else 256;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &osh, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, (n_hist_tgs + n_extra) * tg_sz, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg_sz, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ROWS", n_q));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "KNORM_T", knorm_dt));
        const pair = [1]mlx.mlx_fast_metal_kernel_config{cfg};
        try g_cfg_score_decode_extra.put(key, pair);
        break :blk_cfg pair;
    };
    _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

    const ins = [_]mlx.mlx_array{ q_rope, pooled_k, tail_in, kraw, idx_k_norm, gather_ids, vis_flags, params_arr };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfgs[0], s));

    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

pub const QsaScoreBatchLane = struct {
    row_off: c_int,
    n_q: c_int,
    pooled_k: mlx.mlx_array,
    tail_opt: ?mlx.mlx_array,
    gather_ids: ?mlx.mlx_array,
    vis_flags: ?mlx.mlx_array,
    nb_hist: c_int,
    n_extra: c_int,
    n_htail: c_int,
    abs_blk0: c_int,
};

fn concatIntArraysPad8(arrs: []const mlx.mlx_array, offsets: []i32, total_elems: *c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    if (arrs.len > 256) return error.InvalidShape;
    var list_buf: [257]mlx.mlx_array = undefined;
    var n_list: usize = 0;
    var cur: i32 = 0;
    var can_cpu_pack = true;
    for (arrs, 0..) |a, i| {
        offsets[i] = cur;
        if (a.ctx != null) {
            const sz: i32 = @intCast(mlx.mlx_array_size(a));
            if (sz > 0) {
                list_buf[n_list] = a;
                n_list += 1;
                cur += sz;
                if (can_cpu_pack) {
                    const st_opt = mlx.arrayStridesIfAvailable(a);
                    if (st_opt == null or mlx.mlx_array_dtype(a) != .int32 or mlx.mlx_array_ndim(a) != 1 or st_opt.?[0] != 1) {
                        can_cpu_pack = false;
                    }
                }
            }
        }
    }
    if (can_cpu_pack and cur <= 4096 and (n_list != 1 or cur < 8)) {
        var cpu_buf: [4096]i32 = undefined;
        var pos: usize = 0;
        var all_readable = true;
        for (0..n_list) |li| {
            const a = list_buf[li];
            const sz_u: usize = mlx.mlx_array_size(a);
            if (mlx.mlx_array_data_int32(a)) |ptr| {
                @memcpy(cpu_buf[pos .. pos + sz_u], ptr[0..sz_u]);
                pos += sz_u;
            } else {
                all_readable = false;
                break;
            }
        }
        if (all_readable) {
            while (pos < 8) : (pos += 1) cpu_buf[pos] = 0;
            const tot_c: c_int = @intCast(pos);
            total_elems.* = tot_c;
            return mlx.mlx_array_new_data(&cpu_buf, &[_]c_int{tot_c}, 1, .int32);
        }
    }
    var pad_arr: mlx.mlx_array = .{ .ctx = null };
    defer if (pad_arr.ctx != null) {
        _ = mlx.mlx_array_free(pad_arr);
    };
    if (cur < 8) {
        const pad_n: usize = @intCast(8 - cur);
        const z = [_]i32{ 0, 0, 0, 0, 0, 0, 0, 0 };
        pad_arr = mlx.mlx_array_new_data(&z, &[_]c_int{@intCast(pad_n)}, 1, .int32);
        list_buf[n_list] = pad_arr;
        n_list += 1;
        cur = 8;
    }
    total_elems.* = cur;
    if (n_list == 1) {
        var c_out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(c_out);
        if (isRowContiguous(list_buf[0])) {
            try mlx.check(mlx.mlx_array_set(&c_out, list_buf[0]));
        } else {
            try mlx.check(mlx.mlx_contiguous(&c_out, list_buf[0], false, s));
        }
        return c_out;
    }
    const vec = mlx.mlx_vector_array_new_data(&list_buf, n_list);
    defer _ = mlx.mlx_vector_array_free(vec);
    var cat = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(cat);
    try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 0, s));
    return cat;
}

/// Batched QSA decode scoring (`B = 1..16` lanes) over historical `pooled_k` and on-the-fly extra blocks
/// -> `[B, w_max, nb_max]` float32 (valid entries `[0..n_q_b, 0..nb_hist_b+n_extra_b]`).
pub fn qsaScoreDecodeWithExtraBatch(
    q_all: mlx.mlx_array,
    kraw_all: mlx.mlx_array,
    idx_k_norm: mlx.mlx_array,
    lanes: []const QsaScoreBatchLane,
    ratio: c_int,
    rope_dims: c_int,
    rope_theta: f32,
    eps: f32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (!mlx.streamIsGpu(s)) return error.InvalidArgument;
    if (q_all.ctx == null or kraw_all.ctx == null or idx_k_norm.ctx == null) return error.InvalidArgument;
    if (lanes.len == 0 or lanes.len > 16 or ratio < 1) return error.InvalidShape;
    if (rope_dims != 64 and rope_dims != 0) return error.InvalidShape;

    if (mlx.mlx_array_ndim(q_all) != 4 or mlx.mlx_array_ndim(kraw_all) != 3) return error.InvalidShape;
    const qs = mlx.getShape(q_all);
    const ks = mlx.getShape(kraw_all);
    const m_tot = qs[2];
    if (qs[0] != 1 or qs[1] != QSA_IDX_HEADS or qs[3] != QSA_IDX_DIM or m_tot < 1) return error.InvalidShape;
    if (ks[0] != 1 or ks[1] != m_tot or ks[2] != QSA_IDX_DIM) return error.InvalidShape;
    if (mlx.mlx_array_dtype(q_all) != .bfloat16 or mlx.mlx_array_dtype(kraw_all) != .bfloat16) return error.InvalidShape;

    const knorm_dt = mlx.mlx_array_dtype(idx_k_norm);
    if (knorm_dt != .bfloat16 and knorm_dt != .float32 and knorm_dt != .float16) return error.InvalidShape;
    if (mlx.mlx_array_size(idx_k_norm) != QSA_IDX_DIM) return error.InvalidShape;

    const b_cnt: c_int = @intCast(lanes.len);
    var w_max: c_int = 1;
    var nb_max: c_int = 1;
    var n_hist_tgs_max: c_int = 1;
    var n_extra_max: c_int = 0;

    var gids_in: [16]mlx.mlx_array = @splat(.{ .ctx = null });
    var vflags_in: [16]mlx.mlx_array = @splat(.{ .ctx = null });
    var tail_list: [16]mlx.mlx_array = undefined;
    var tail_cnt: usize = 0;
    var tail_offs: [16]i32 = @splat(0);
    var tail_rows_tot: i32 = 0;
    var pools: [16]mlx.mlx_array = undefined;
    var meta_vals: [160]i32 = @splat(0);

    for (lanes, 0..) |l, i| {
        if (l.n_q < 1 or l.n_q > 16 or l.nb_hist < 1 or l.n_extra < 0 or l.n_htail < 0) return error.InvalidShape;
        if (l.row_off < 0 or l.row_off + l.n_q > m_tot) return error.InvalidShape;
        if (l.pooled_k.ctx == null or mlx.mlx_array_ndim(l.pooled_k) != 3) return error.InvalidShape;
        const ps = mlx.getShape(l.pooled_k);
        if (ps[0] != 1 or ps[1] < l.nb_hist or ps[2] != QSA_IDX_DIM or mlx.mlx_array_dtype(l.pooled_k) != .bfloat16) {
            return error.InvalidShape;
        }
        pools[i] = l.pooled_k;

        var t_off: i32 = 0;
        if (l.n_htail > 0) {
            const tl = l.tail_opt orelse return error.InvalidArgument;
            const tnd = mlx.mlx_array_ndim(tl);
            const tsh = mlx.getShape(tl);
            if ((tnd != 2 and tnd != 3) or tsh[tnd - 1] != QSA_IDX_DIM or mlx.mlx_array_dtype(tl) != .bfloat16) {
                return error.InvalidShape;
            }
            if (tnd == 3 and tsh[0] != 1) return error.InvalidShape;
            if (tsh[tnd - 2] < l.n_htail) return error.InvalidShape;
            t_off = tail_rows_tot;
            tail_list[tail_cnt] = tl;
            tail_cnt += 1;
            tail_rows_tot += @intCast(tsh[tnd - 2]);
        }
        tail_offs[i] = t_off;

        if (l.n_extra > 0) {
            const g_arr = l.gather_ids orelse return error.InvalidArgument;
            const v_arr = l.vis_flags orelse return error.InvalidArgument;
            if (g_arr.ctx == null or v_arr.ctx == null) return error.InvalidArgument;
            if (mlx.mlx_array_dtype(g_arr) != .int32 or mlx.mlx_array_dtype(v_arr) != .int32) return error.InvalidShape;
            if (mlx.mlx_array_ndim(g_arr) != 1 or mlx.mlx_array_ndim(v_arr) != 1) return error.InvalidShape;
            const need_v: usize = @as(usize, @intCast(l.n_extra)) * @as(usize, @intCast(l.n_q));
            const need_g: usize = need_v * @as(usize, @intCast(ratio));
            if (mlx.mlx_array_size(v_arr) < need_v or mlx.mlx_array_size(g_arr) < need_g) return error.InvalidShape;
            gids_in[i] = g_arr;
            vflags_in[i] = v_arr;
        }

        w_max = @max(w_max, l.n_q);
        nb_max = @max(nb_max, l.nb_hist + l.n_extra);
        n_hist_tgs_max = @max(n_hist_tgs_max, @divTrunc(l.nb_hist + 15, 16));
        n_extra_max = @max(n_extra_max, l.n_extra);

        const mb = i * 10;
        meta_vals[mb + 0] = l.row_off;
        meta_vals[mb + 1] = l.n_q;
        meta_vals[mb + 2] = l.nb_hist;
        meta_vals[mb + 3] = l.n_extra;
        meta_vals[mb + 4] = l.n_htail;
        meta_vals[mb + 5] = l.abs_blk0;
        meta_vals[mb + 8] = tail_offs[i];
        meta_vals[mb + 9] = 0;
    }
    for (lanes.len..16) |i| {
        pools[i] = pools[0];
    }

    var gids_offs: [16]i32 = @splat(0);
    var vflags_offs: [16]i32 = @splat(0);
    var dummy_i: i32 = 0;
    const gids_all = try concatIntArraysPad8(gids_in[0..lanes.len], &gids_offs, &dummy_i, s);
    defer _ = mlx.mlx_array_free(gids_all);
    const vflags_all = try concatIntArraysPad8(vflags_in[0..lanes.len], &vflags_offs, &dummy_i, s);
    defer _ = mlx.mlx_array_free(vflags_all);
    for (0..lanes.len) |i| {
        const mb = i * 10;
        meta_vals[mb + 6] = gids_offs[i];
        meta_vals[mb + 7] = vflags_offs[i];
    }

    var tail_owned: mlx.mlx_array = .{ .ctx = null };
    defer if (tail_owned.ctx != null) {
        _ = mlx.mlx_array_free(tail_owned);
    };
    const tail_in: mlx.mlx_array = blk_tl: {
        if (tail_cnt == 0) {
            _ = std.c.pthread_mutex_lock(&g_qsa_mu);
            if (g_dummy_tail.ctx == null) {
                const zero_bf16: [QSA_IDX_DIM]u16 = @splat(0);
                g_dummy_tail = mlx.mlx_array_new_data(&zero_bf16, &[_]c_int{ 1, QSA_IDX_DIM }, 2, .bfloat16);
            }
            const dt = g_dummy_tail;
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            break :blk_tl dt;
        }
        var norm_tails: [16]mlx.mlx_array = undefined;
        var free_nt: [16]bool = @splat(false);
        defer for (0..tail_cnt) |ti| {
            if (free_nt[ti]) _ = mlx.mlx_array_free(norm_tails[ti]);
        };
        for (0..tail_cnt) |ti| {
            const tl = tail_list[ti];
            if (mlx.mlx_array_ndim(tl) == 3) {
                const tsh = mlx.getShape(tl);
                var r2 = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(r2);
                try mlx.check(mlx.mlx_reshape(&r2, tl, &[_]c_int{ tsh[1], QSA_IDX_DIM }, 2, s));
                norm_tails[ti] = r2;
                free_nt[ti] = true;
            } else {
                norm_tails[ti] = tl;
            }
        }
        if (tail_cnt == 1) {
            tail_owned = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&tail_owned, norm_tails[0]));
        } else {
            const tv = mlx.mlx_vector_array_new_data(&norm_tails, tail_cnt);
            defer _ = mlx.mlx_vector_array_free(tv);
            tail_owned = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_concatenate_axis(&tail_owned, tv, 0, s));
        }
        break :blk_tl tail_owned;
    };

    const meta_arr = mlx.mlx_array_new_data(&meta_vals, &[_]c_int{160}, 1, .int32);
    defer _ = mlx.mlx_array_free(meta_arr);

    const theta_bits: i32 = @bitCast(rope_theta);
    const eps_bits: i32 = @bitCast(eps);
    var scalars_vals = [_]i32{
        m_tot,
        b_cnt,
        w_max,
        nb_max,
        ratio,
        rope_dims,
        n_hist_tgs_max,
        theta_bits,
        eps_bits,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    };
    const scalars_arr = mlx.mlx_array_new_data(&scalars_vals, &[_]c_int{16}, 1, .int32);
    defer _ = mlx.mlx_array_free(scalars_arr);

    _ = std.c.pthread_mutex_lock(&g_qsa_mu);
    const kern = compileMetalKernel(
        &g_kern_score_dec_batch,
        "tnx_qsa_score_dec_batch",
        &.{ "q_bat", "kraw_bat", "tail_bat", "knorm_b", "gids_b", "vflags_b", "meta_b", "scalars_b", "pool0", "pool1", "pool2", "pool3", "pool4", "pool5", "pool6", "pool7", "pool8", "pool9", "pool10", "pool11", "pool12", "pool13", "pool14", "pool15" },
        &.{"out_bat"},
        QSA_SRC_SCORE_DEC_BATCH,
        QSA_HDR_STD,
        true,
    ) catch |err_k| {
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        return err_k;
    };
    const key = ScoreDecBatchCfgKey{
        .b_cnt = b_cnt,
        .rows = w_max,
        .nb_max = nb_max,
        .n_hist_tgs_max = n_hist_tgs_max,
        .n_extra_max = n_extra_max,
        .knorm_dt = knorm_dt,
    };
    const cfgs = g_cfg_score_dec_batch.get(key) orelse blk_cfg: {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        }
        const osh = [_]c_int{ b_cnt, w_max, nb_max };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &osh, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, (n_hist_tgs_max + n_extra_max) * 256, 1, b_cnt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ROWS", w_max));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "KNORM_T", knorm_dt));
        const pair = [1]mlx.mlx_fast_metal_kernel_config{cfg};
        try g_cfg_score_dec_batch.put(key, pair);
        break :blk_cfg pair;
    };
    _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

    const ins = [_]mlx.mlx_array{
        q_all,
        kraw_all,
        tail_in,
        idx_k_norm,
        gids_all,
        vflags_all,
        meta_arr,
        scalars_arr,
        pools[0],
        pools[1],
        pools[2],
        pools[3],
        pools[4],
        pools[5],
        pools[6],
        pools[7],
        pools[8],
        pools[9],
        pools[10],
        pools[11],
        pools[12],
        pools[13],
        pools[14],
        pools[15],
    };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfgs[0], s));

    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

pub const QsaScorePooledLane = struct {
    row_off: c_int,
    n_q: c_int,
    gather_ids: ?mlx.mlx_array,
    vis_flags: ?mlx.mlx_array,
    nb_hist: c_int,
    n_extra: c_int,
    n_htail: c_int,
    abs_blk0: c_int,
};

/// Single-launch pooled `GroupKvPool` QSA decode scoring for ALL `B = 1..256` lanes (`QSA_KERNEL == 43`).
/// Reads `pooled_k_pool [pool_cap, nb_cap, 128]` bf16 and `raw_tail_pool [pool_cap, tail_cap, 128]` bf16 directly
/// via `slot_rows [B] int32` (ZERO per-lane `mlx_slice` / `mlx_concatenate` on pool buffers!), with optional
/// `dep_in [1] int32` sync token from `qsaPoolCommitTailsAndBlocks`.
/// Accepts `q_all` as `[1, 4, M_tot, 128]` or `[M_tot, 4, 128]` bf16, `kraw_all` as `[1, M_tot, 128]` or `[M_tot, 128]` bf16.
/// Returns `[B, w_max, nb_max]` float32 (0-ULP bit-exact to `qsaScoreDecodeWithExtraBatch`, feeds directly into `qsaSelectTopBlocksBatch`).
pub fn qsaScoreDecodePooled(
    q_all: mlx.mlx_array,
    kraw_all: mlx.mlx_array,
    pooled_k_pool: mlx.mlx_array,
    raw_tail_pool: mlx.mlx_array,
    idx_k_norm: mlx.mlx_array,
    slot_rows: mlx.mlx_array,
    dep_in: ?mlx.mlx_array,
    lanes: []const QsaScorePooledLane,
    ratio: c_int,
    rope_dims: c_int,
    rope_theta: f32,
    eps: f32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (!mlx.streamIsGpu(s)) return error.InvalidArgument;
    if (q_all.ctx == null or kraw_all.ctx == null or pooled_k_pool.ctx == null or
        raw_tail_pool.ctx == null or idx_k_norm.ctx == null or slot_rows.ctx == null)
    {
        return error.InvalidArgument;
    }
    if (lanes.len == 0 or lanes.len > 256 or ratio < 1) return error.InvalidShape;
    if (rope_dims != 64 and rope_dims != 0) return error.InvalidShape;

    const q_ndim = mlx.mlx_array_ndim(q_all);
    const k_ndim = mlx.mlx_array_ndim(kraw_all);
    if ((q_ndim != 4 and q_ndim != 3) or (k_ndim != 3 and k_ndim != 2)) return error.InvalidShape;
    const qs = mlx.getShape(q_all);
    const ks = mlx.getShape(kraw_all);
    const q_is_3d: bool = (q_ndim == 3);
    const m_tot: c_int = if (q_is_3d) qs[0] else qs[2];
    if (q_is_3d) {
        if (qs[1] != QSA_IDX_HEADS or qs[2] != QSA_IDX_DIM or m_tot < 1) return error.InvalidShape;
    } else {
        if (qs[0] != 1 or qs[1] != QSA_IDX_HEADS or qs[3] != QSA_IDX_DIM or m_tot < 1) return error.InvalidShape;
    }
    if (k_ndim == 3 and ks[0] != 1) return error.InvalidShape;
    if (ks[k_ndim - 2] != m_tot or ks[k_ndim - 1] != QSA_IDX_DIM) return error.InvalidShape;

    if (mlx.mlx_array_ndim(pooled_k_pool) != 3 or mlx.mlx_array_ndim(raw_tail_pool) != 3) return error.InvalidShape;
    const psh = mlx.getShape(pooled_k_pool);
    const tsh = mlx.getShape(raw_tail_pool);
    const pool_cap = psh[0];
    const nb_cap = psh[1];
    const tail_cap = tsh[1];
    if (pool_cap < 1 or pool_cap > 256 or nb_cap < 1 or psh[2] != QSA_IDX_DIM) return error.InvalidShape;
    if (tsh[0] != pool_cap or tail_cap < 1 or tsh[2] != QSA_IDX_DIM) return error.InvalidShape;

    if (mlx.mlx_array_dtype(q_all) != .bfloat16 or mlx.mlx_array_dtype(kraw_all) != .bfloat16 or
        mlx.mlx_array_dtype(pooled_k_pool) != .bfloat16 or mlx.mlx_array_dtype(raw_tail_pool) != .bfloat16)
    {
        return error.InvalidShape;
    }
    if (mlx.arrayStridesIfAvailable(pooled_k_pool) != null and !isRowContiguous(pooled_k_pool)) return error.InvalidShape;
    if (mlx.arrayStridesIfAvailable(raw_tail_pool) != null and !isRowContiguous(raw_tail_pool)) return error.InvalidShape;

    const knorm_dt = mlx.mlx_array_dtype(idx_k_norm);
    if (knorm_dt != .bfloat16 and knorm_dt != .float32 and knorm_dt != .float16) return error.InvalidShape;
    if (mlx.mlx_array_size(idx_k_norm) != QSA_IDX_DIM) return error.InvalidShape;

    const b_cnt: c_int = @intCast(lanes.len);
    if (mlx.mlx_array_dtype(slot_rows) != .int32 or mlx.mlx_array_size(slot_rows) < lanes.len) return error.InvalidShape;
    if (dep_in) |di| {
        if (mlx.mlx_array_dtype(di) != .int32 or mlx.mlx_array_size(di) < 1) return error.InvalidShape;
    }

    var w_max: c_int = 1;
    var nb_max: c_int = 1;
    var n_hist_tgs_max: c_int = 0;
    var n_extra_max: c_int = 0;

    var gids_in: [256]mlx.mlx_array = @splat(.{ .ctx = null });
    var vflags_in: [256]mlx.mlx_array = @splat(.{ .ctx = null });
    var meta_vals: [16 + 256 * 8]i32 = @splat(0);

    for (lanes, 0..) |l, i| {
        if (l.n_q < 1 or l.n_q > 16 or l.nb_hist < 0 or l.nb_hist > nb_cap or l.n_extra < 0 or
            l.nb_hist + l.n_extra < 1 or l.n_htail < 0 or l.n_htail > tail_cap)
        {
            return error.InvalidShape;
        }
        if (l.row_off < 0 or l.row_off + l.n_q > m_tot) return error.InvalidShape;

        if (l.n_extra > 0) {
            const g_arr = l.gather_ids orelse return error.InvalidArgument;
            const v_arr = l.vis_flags orelse return error.InvalidArgument;
            if (g_arr.ctx == null or v_arr.ctx == null) return error.InvalidArgument;
            if (mlx.mlx_array_dtype(g_arr) != .int32 or mlx.mlx_array_dtype(v_arr) != .int32) return error.InvalidShape;
            if (mlx.mlx_array_ndim(g_arr) != 1 or mlx.mlx_array_ndim(v_arr) != 1) return error.InvalidShape;
            const need_v: usize = @as(usize, @intCast(l.n_extra)) * @as(usize, @intCast(l.n_q));
            const need_g: usize = need_v * @as(usize, @intCast(ratio));
            if (mlx.mlx_array_size(v_arr) < need_v or mlx.mlx_array_size(g_arr) < need_g) return error.InvalidShape;
            gids_in[i] = g_arr;
            vflags_in[i] = v_arr;
        }

        w_max = @max(w_max, l.n_q);
        nb_max = @max(nb_max, l.nb_hist + l.n_extra);
        if (l.nb_hist > 0) {
            n_hist_tgs_max = @max(n_hist_tgs_max, @divTrunc(l.nb_hist + 15, 16));
        }
        n_extra_max = @max(n_extra_max, l.n_extra);

        const mb = 16 + i * 8;
        meta_vals[mb + 0] = l.row_off;
        meta_vals[mb + 1] = l.n_q;
        meta_vals[mb + 2] = l.nb_hist;
        meta_vals[mb + 3] = l.n_extra;
        meta_vals[mb + 4] = l.n_htail;
        meta_vals[mb + 5] = l.abs_blk0;
    }

    var gids_offs: [256]i32 = @splat(0);
    var vflags_offs: [256]i32 = @splat(0);
    var dummy_i: i32 = 0;
    const gids_all = try concatIntArraysPad8(gids_in[0..lanes.len], gids_offs[0..lanes.len], &dummy_i, s);
    defer _ = mlx.mlx_array_free(gids_all);
    const vflags_all = try concatIntArraysPad8(vflags_in[0..lanes.len], vflags_offs[0..lanes.len], &dummy_i, s);
    defer _ = mlx.mlx_array_free(vflags_all);
    for (0..lanes.len) |i| {
        const mb = 16 + i * 8;
        meta_vals[mb + 6] = gids_offs[i];
        meta_vals[mb + 7] = vflags_offs[i];
    }

    const theta_bits: i32 = @bitCast(rope_theta);
    const eps_bits: i32 = @bitCast(eps);
    meta_vals[0] = m_tot;
    meta_vals[1] = b_cnt;
    meta_vals[2] = w_max;
    meta_vals[3] = nb_max;
    meta_vals[4] = ratio;
    meta_vals[5] = rope_dims;
    meta_vals[6] = n_hist_tgs_max;
    meta_vals[7] = theta_bits;
    meta_vals[8] = eps_bits;
    meta_vals[9] = pool_cap;
    meta_vals[10] = nb_cap;
    meta_vals[11] = tail_cap;
    meta_vals[12] = if (q_is_3d) 1 else 0;

    const meta_len: usize = 16 + lanes.len * 8;
    const meta_arr = mlx.mlx_array_new_data(&meta_vals, &[_]c_int{@intCast(meta_len)}, 1, .int32);
    defer _ = mlx.mlx_array_free(meta_arr);

    var q_own: mlx.mlx_array = .{ .ctx = null };
    defer if (q_own.ctx != null) {
        _ = mlx.mlx_array_free(q_own);
    };
    const q_c: mlx.mlx_array = if (isRowContiguous(q_all)) q_all else blk_qc: {
        q_own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&q_own, q_all, false, s));
        break :blk_qc q_own;
    };
    var kr_own: mlx.mlx_array = .{ .ctx = null };
    defer if (kr_own.ctx != null) {
        _ = mlx.mlx_array_free(kr_own);
    };
    const kr_c: mlx.mlx_array = if (isRowContiguous(kraw_all)) kraw_all else blk_krc: {
        kr_own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&kr_own, kraw_all, false, s));
        break :blk_krc kr_own;
    };
    var kn_own: mlx.mlx_array = .{ .ctx = null };
    defer if (kn_own.ctx != null) {
        _ = mlx.mlx_array_free(kn_own);
    };
    const kn_c: mlx.mlx_array = if (isRowContiguous(idx_k_norm)) idx_k_norm else blk_knc: {
        kn_own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&kn_own, idx_k_norm, false, s));
        break :blk_knc kn_own;
    };
    var sr_own: mlx.mlx_array = .{ .ctx = null };
    defer if (sr_own.ctx != null) {
        _ = mlx.mlx_array_free(sr_own);
    };
    const sr_c: mlx.mlx_array = if (isRowContiguous(slot_rows)) slot_rows else blk_src: {
        sr_own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&sr_own, slot_rows, false, s));
        break :blk_src sr_own;
    };

    _ = std.c.pthread_mutex_lock(&g_qsa_mu);
    const dep_arr: mlx.mlx_array = dep_in orelse getDummyDep();
    const kern = compileMetalKernel(
        &g_kern_score_dec_pooled,
        "tnx_qsa_score_dec_pooled",
        &.{ "q_bat", "kraw_bat", "pooled_k_pool", "raw_tail_pool", "knorm_b", "gids_b", "vflags_b", "slot_rows", "meta_b", "dep_in" },
        &.{"out_bat"},
        QSA_SRC_SCORE_DEC_POOLED,
        QSA_HDR_STD,
        false,
    ) catch |err_k| {
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        return err_k;
    };
    const key = ScoreDecPooledCfgKey{
        .b_cnt = b_cnt,
        .rows = w_max,
        .nb_max = nb_max,
        .n_hist_tgs_max = n_hist_tgs_max,
        .n_extra_max = n_extra_max,
        .knorm_dt = knorm_dt,
    };
    const cfgs = g_cfg_score_dec_pooled.get(key) orelse blk_cfg: {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        }
        const osh = [_]c_int{ b_cnt, w_max, nb_max };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &osh, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, (n_hist_tgs_max + n_extra_max) * 256, 1, b_cnt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ROWS", w_max));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "KNORM_T", knorm_dt));
        const pair = [1]mlx.mlx_fast_metal_kernel_config{cfg};
        try g_cfg_score_dec_pooled.put(key, pair);
        break :blk_cfg pair;
    };
    _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

    const ins = [_]mlx.mlx_array{
        q_c,
        kr_c,
        pooled_k_pool,
        raw_tail_pool,
        kn_c,
        gids_all,
        vflags_all,
        sr_c,
        meta_arr,
        dep_arr,
    };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfgs[0], s));

    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

pub const PoolNormRopeQuantOut = struct {
    pooled: mlx.mlx_array,
    pooled_q: mlx.mlx_array,
    pooled_s: mlx.mlx_array,
};

/// Fused QSA key pooling (`ratio=4` f32 mean -> bf16) + `rmsNorm(idx_k_norm, eps)` +
/// `RoPE(rope_dims=64, scale=4.0, offset=nb_cached)` + row-wise symmetric int8 quantization
/// (`max(|v|)/127`, floor `1e-20`), emitting `(pooled [1, n_new, 128] bf16,
/// pooled_q [1, n_new, 128] int8, pooled_s [1, 1, n_new] f32)` in a single Metal dispatch.
pub fn qsaPoolNormRopeQuant(
    full_k: mlx.mlx_array,
    idx_k_norm: mlx.mlx_array,
    n_new: c_int,
    nb_cached: c_int,
    rope_dims: c_int,
    rope_theta: f32,
    eps: f32,
    s: mlx.mlx_stream,
) !PoolNormRopeQuantOut {
    if (!mlx.streamIsGpu(s)) return error.InvalidArgument;
    if (full_k.ctx == null or idx_k_norm.ctx == null) return error.InvalidArgument;
    if (n_new < 1 or nb_cached < 0 or (rope_dims != 64 and rope_dims != 0)) return error.InvalidShape;
    if (mlx.mlx_array_ndim(full_k) != 3 or mlx.mlx_array_ndim(idx_k_norm) != 1) return error.InvalidShape;
    const fks = mlx.getShape(full_k);
    const kns = mlx.getShape(idx_k_norm);
    if (fks[0] != 1 or fks[1] != n_new * 4 or fks[2] != QSA_IDX_DIM or kns[0] != QSA_IDX_DIM) {
        return error.InvalidShape;
    }
    if (mlx.mlx_array_dtype(full_k) != .bfloat16) return error.InvalidShape;
    const knorm_dt = mlx.mlx_array_dtype(idx_k_norm);
    if (knorm_dt != .bfloat16 and knorm_dt != .float32 and knorm_dt != .float16) return error.InvalidShape;

    const theta_bits: i32 = @bitCast(rope_theta);
    const eps_bits: i32 = @bitCast(eps);
    const pvals = [5]i32{ n_new, rope_dims, theta_bits, eps_bits, nb_cached };
    const params_arr = mlx.mlx_array_new_data(&pvals, &[_]c_int{5}, 1, .int32);
    defer _ = mlx.mlx_array_free(params_arr);

    _ = std.c.pthread_mutex_lock(&g_qsa_mu);
    const kern = compileMetalKernel(
        &g_kern_pool_norm_rope_quant,
        "tnx_qsa_pool_norm_rope_quant",
        &.{ "FULL_K", "KNORM", "PARAMS" },
        &.{ "OUT_POOL", "OUT_Q", "OUT_S" },
        QSA_SRC_POOL_NORM_ROPE_QUANT,
        QSA_HDR_STD,
        false,
    ) catch |err_k| {
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        return err_k;
    };
    const key = PoolNormRopeQuantCfgKey{ .n_new = n_new, .knorm_dt = knorm_dt };
    const cfgs = g_cfg_pool_norm_rope_quant.get(key) orelse blk_cfg: {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        }
        const pool_sh = [_]c_int{ 1, n_new, QSA_IDX_DIM };
        const scale_sh = [_]c_int{ 1, 1, n_new };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &pool_sh, 3, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &pool_sh, 3, .int8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &scale_sh, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @divTrunc(n_new + 3, 4) * 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "KNORM_T", knorm_dt));
        const pair = [1]mlx.mlx_fast_metal_kernel_config{cfg};
        try g_cfg_pool_norm_rope_quant.put(key, pair);
        break :blk_cfg pair;
    };
    _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

    const ins = [_]mlx.mlx_array{ full_k, idx_k_norm, params_arr };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfgs[0], s));
    if (mlx.mlx_vector_array_size(ov) != 3) return error.MetalKernelBadOutputCount;

    var out_pool = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_pool);
    var out_q = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_q);
    var out_s = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_s);
    try mlx.check(mlx.mlx_vector_array_get(&out_pool, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out_q, ov, 1));
    try mlx.check(mlx.mlx_vector_array_get(&out_s, ov, 2));
    return .{ .pooled = out_pool, .pooled_q = out_q, .pooled_s = out_s };
}

/// Fused QSA indexer Q preparation (`n_idx=4, idx_hd=128`):
/// slices `[0..512]` of `qk [1, n_q, C] bf16`, applies `rmsNorm(q_norm)`, transposes `[1, 4, n_q, 128]`,
/// and applies RoPE at per-row positions `pos_arr [n_q] int32` -> `[1, 4, n_q, 128] bf16`.
pub fn qsaPrepIdxQ(
    qk: mlx.mlx_array,
    q_norm: mlx.mlx_array,
    pos_arr: mlx.mlx_array,
    n_q: c_int,
    rope_dims: c_int,
    rope_theta: f32,
    eps: f32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return qsaPrepIdxQImpl(qk, q_norm, pos_arr, 0, n_q, rope_dims, rope_theta, eps, s);
}

/// Fused QSA indexer Q preparation for contiguous prefill positions `offset + r` (`0 <= r < n_q`),
/// supporting arbitrary `n_q` without allocating a host `pos_arr` buffer.
pub fn qsaPrepIdxQOffset(
    qk: mlx.mlx_array,
    q_norm: mlx.mlx_array,
    offset: c_int,
    n_q: c_int,
    rope_dims: c_int,
    rope_theta: f32,
    eps: f32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return qsaPrepIdxQImpl(qk, q_norm, null, offset, n_q, rope_dims, rope_theta, eps, s);
}

fn qsaPrepIdxQImpl(
    qk: mlx.mlx_array,
    q_norm: mlx.mlx_array,
    pos_arr_opt: ?mlx.mlx_array,
    offset: c_int,
    n_q: c_int,
    rope_dims: c_int,
    rope_theta: f32,
    eps: f32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (n_q < 1 or (rope_dims != 64 and rope_dims != 0)) return error.InvalidShape;
    if (mlx.mlx_array_ndim(qk) != 3 or mlx.mlx_array_ndim(q_norm) != 1) {
        return error.InvalidShape;
    }
    const qks = mlx.getShape(qk);
    const qns = mlx.getShape(q_norm);
    if (qks[0] != 1 or qks[1] < n_q or qks[2] < 512 or qns[0] != QSA_IDX_DIM) {
        return error.InvalidShape;
    }
    if (mlx.mlx_array_dtype(qk) != .bfloat16) {
        return error.InvalidShape;
    }
    if (pos_arr_opt) |pa| {
        if (mlx.mlx_array_ndim(pa) != 1) return error.InvalidShape;
        const pss = mlx.getShape(pa);
        if (pss[0] < n_q or mlx.mlx_array_dtype(pa) != .int32) return error.InvalidShape;
    }
    const qnorm_dt = mlx.mlx_array_dtype(q_norm);
    if (qnorm_dt != .bfloat16 and qnorm_dt != .float32 and qnorm_dt != .float16) return error.InvalidShape;

    const theta_bits: i32 = @bitCast(rope_theta);
    const eps_bits: i32 = @bitCast(eps);
    const use_offset: i32 = if (pos_arr_opt == null) 1 else 0;
    const pvals = [6]i32{ n_q, rope_dims, theta_bits, eps_bits, use_offset, offset };
    const params_arr = mlx.mlx_array_new_data(&pvals, &[_]c_int{6}, 1, .int32);
    defer _ = mlx.mlx_array_free(params_arr);

    _ = std.c.pthread_mutex_lock(&g_qsa_mu);
    const pos_in = pos_arr_opt orelse blk_dp: {
        if (g_dummy_pos.ctx == null) {
            const dp_vals = [_]i32{0};
            g_dummy_pos = mlx.mlx_array_new_data(&dp_vals, &[_]c_int{1}, 1, .int32);
        }
        break :blk_dp g_dummy_pos;
    };
    const kern = compileMetalKernel(
        &g_kern_prep_idx_q,
        "tnx_qsa_prep_idx_q",
        &.{ "QK", "QNORM", "POS", "PARAMS" },
        &.{"OUT"},
        QSA_SRC_PREP_IDX_Q,
        QSA_HDR_STD,
        false,
    ) catch |err_k| {
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        return err_k;
    };
    const key = PrepIdxQCfgKey{ .n_q = n_q, .qnorm_dt = qnorm_dt };
    const cfgs = g_cfg_prep_idx_q.get(key) orelse blk_cfg: {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        }
        const osh = [_]c_int{ 1, QSA_IDX_HEADS, n_q, QSA_IDX_DIM };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &osh, 4, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, n_q * QSA_IDX_HEADS * 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "QNORM_T", qnorm_dt));
        const pair = [1]mlx.mlx_fast_metal_kernel_config{cfg};
        try g_cfg_prep_idx_q.put(key, pair);
        break :blk_cfg pair;
    };
    _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

    const ins = [_]mlx.mlx_array{ qk, q_norm, pos_in, params_arr };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfgs[0], s));

    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

/// Fused QSA indexer block scoring over `q_rope [1, n_idx, S, idx_hd]` bf16 and
/// row-contiguous `pooled_k [1, nb, idx_hd]` bf16.
///
/// Computes `scores[0, q_row, blk] = sum_{h=0..n_idx-1} max(0.0f, dot(q_rope[0, h, q_row, :], pooled_k[0, blk, :]))`
/// in `float32`, returning `[1, S, nb]` `float32`.
/// Uses the NAX 16x32x16 matmul2d kernel when `n_idx == 4`, `idx_hd == 128`, bf16, and on a NAX GPU stream,
/// and falls back to composed MLX ops otherwise.
pub fn qsaScoreFused(q_rope: mlx.mlx_array, pooled_k: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    if (q_rope.ctx == null or pooled_k.ctx == null) return error.InvalidArgument;
    if (mlx.mlx_array_ndim(q_rope) != 4 or mlx.mlx_array_ndim(pooled_k) != 3) return error.InvalidShape;
    const qs = mlx.getShape(q_rope);
    const ps = mlx.getShape(pooled_k);
    if (qs[0] != 1 or ps[0] != 1 or qs[3] != ps[2]) return error.InvalidShape;
    const seq_rows = qs[2];
    const num_blk = ps[1];
    if (seq_rows < 0 or num_blk < 0) return error.InvalidShape;
    if (seq_rows == 0 or num_blk == 0) {
        return try emptyZeros(&[_]c_int{ 1, seq_rows, num_blk }, .float32, s);
    }

    if (mlx.streamIsGpu(s) and qs[1] == QSA_IDX_HEADS and qs[3] == QSA_IDX_DIM and
        seq_rows >= 1 and seq_rows <= 16 and
        mlx.mlx_array_dtype(q_rope) == .bfloat16 and mlx.mlx_array_dtype(pooled_k) == .bfloat16)
    {
        const use_join4_nax = qsaScoreJoin4NaxEnabled() and seq_rows <= 8 and sdk.mlx_device.naxAvailable();
        _ = std.c.pthread_mutex_lock(&g_qsa_mu);
        const sd_kern = (if (use_join4_nax) compileMetalKernel(
            &g_kern_score_decode_join4_nax,
            "tnx_qsa_score_decode_join4_nax",
            &.{ "Q", "POOL" },
            &.{"OUT"},
            QSA_SRC_SCORE_DECODE_JOIN4_NAX,
            QSA_HDR_NAX,
            true,
        ) else compileMetalKernel(
            &g_kern_score_decode,
            "tnx_qsa_score_decode",
            &.{ "Q", "POOL" },
            &.{"OUT"},
            QSA_SRC_SCORE_DECODE,
            QSA_HDR_STD,
            true,
        )) catch |err_k| {
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            return err_k;
        };
        const sd_key = ScoreDecodeCfgKey{ .rows = seq_rows, .nb = num_blk, .use_join4_nax = use_join4_nax };
        const sd_cfgs = g_cfg_score_decode.get(sd_key) orelse blk_cfg: {
            const cfg_new = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(cfg_new);
                _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            }
            const out_sh = [_]c_int{ 1, seq_rows, num_blk };
            const n_tg: c_int = if (use_join4_nax) @divTrunc(num_blk + 63, 64) else @divTrunc(num_blk + 15, 16);
            const tg_sz: c_int = if (use_join4_nax) 128 else 256;
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg_new, &out_sh, 3, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg_new, n_tg * tg_sz, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg_new, tg_sz, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "ROWS", seq_rows));
            try g_cfg_score_decode.put(sd_key, .{cfg_new});
            break :blk_cfg .{cfg_new};
        };
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

        const in_arrs = [_]mlx.mlx_array{ q_rope, pooled_k };
        const in_vec = mlx.mlx_vector_array_new_data(&in_arrs, in_arrs.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        var out_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(out_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, sd_kern, in_vec, sd_cfgs[0], s));
        if (mlx.mlx_vector_array_size(out_vec) != 1) return error.MetalKernelBadOutputCount;
        var out_arr = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out_arr);
        try mlx.check(mlx.mlx_vector_array_get(&out_arr, out_vec, 0));
        return out_arr;
    }

    const use_nax = mlx.streamIsGpu(s) and sdk.mlx_device.naxAvailable() and
        qs[1] == QSA_IDX_HEADS and qs[3] == QSA_IDX_DIM and
        mlx.mlx_array_dtype(q_rope) == .bfloat16 and mlx.mlx_array_dtype(pooled_k) == .bfloat16;
    if (!use_nax) {
        return try qsaScoreFallback(q_rope, pooled_k, s);
    }

    const use_h4 = seq_rows >= 128;
    const nsg: c_int = if (use_h4) 8 else 4;
    const r_tg: c_int = nsg * (if (use_h4) @as(c_int, 16) else @as(c_int, 4));
    const ngrp: c_int = @divTrunc(seq_rows + r_tg - 1, r_tg);
    const nslab: u32 = @intCast(@divTrunc(num_blk + 31, 32));
    const slabs_per: u32 = if (use_h4) 32 else 1;
    var nsh_u: u32 = @max(@as(u32, 1), nslab / slabs_per);
    const min_nsh: u32 = @max(@as(u32, 1), (256 + @as(u32, @intCast(ngrp)) - 1) / @as(u32, @intCast(ngrp)));
    if (nsh_u < min_nsh) nsh_u = min_nsh;
    if (nsh_u > nslab) nsh_u = nslab;
    const nsh: c_int = @intCast(nsh_u);

    _ = std.c.pthread_mutex_lock(&g_qsa_mu);
    const score_kern_res = compileMetalKernel(
        &g_kern_score,
        "tnx_qsa_score",
        &.{ "Q", "POOL" },
        &.{"OUT"},
        QSA_SRC_SCORE,
        QSA_HDR_NAX,
        true,
    );
    const score_kern = score_kern_res catch |err_k| {
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        return err_k;
    };
    const cfg_key = ScoreCfgKey{
        .nsg = nsg,
        .rows = seq_rows,
        .nb = num_blk,
        .use_h4 = @intFromBool(use_h4),
    };
    const cached_cfgs = g_cfg_score.get(cfg_key) orelse blk_cfg: {
        const cfg_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(cfg_new);
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        }
        const out_sh = [_]c_int{ 1, seq_rows, num_blk };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg_new, &out_sh, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg_new, nsh * nsg * 32, ngrp, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg_new, nsg * 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "NSGVAL", nsg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "USEH4VAL", @intFromBool(use_h4)));
        try g_cfg_score.put(cfg_key, .{cfg_new});
        break :blk_cfg .{cfg_new};
    };
    _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

    const in_arrs = [_]mlx.mlx_array{ q_rope, pooled_k };
    const in_vec = mlx.mlx_vector_array_new_data(&in_arrs, in_arrs.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, score_kern, in_vec, cached_cfgs[0], s));
    if (mlx.mlx_vector_array_size(out_vec) != 1) return error.MetalKernelBadOutputCount;
    var out_arr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_arr);
    try mlx.check(mlx.mlx_vector_array_get(&out_arr, out_vec, 0));
    return out_arr;
}

fn castScoreOutDt(arr: mlx.mlx_array, out_dt: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    if (mlx.mlx_array_dtype(arr) == out_dt) return arr;
    defer _ = mlx.mlx_array_free(arr);
    var cast_arr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(cast_arr);
    try mlx.check(mlx.mlx_astype(&cast_arr, arr, out_dt, s));
    return cast_arr;
}

/// NAX INT8 QSA indexer block scoring (`16x32x128` int8xint8 -> int32) for prefill (`q_rope [1, 4, S, 128]`).
/// Quantizes `q_rope` and `pooled_k` per row via `int8_attn.quantRows` and runs 4-head NAX INT8 GEMM (`f32` out).
pub fn qsaScoreFusedI8(q_rope: mlx.mlx_array, pooled_k: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    return qsaScoreFusedI8Impl(q_rope, pooled_k, 0, 0, .float32, s);
}

/// NAX INT8 QSA indexer block scoring with selectable output dtype (`.float32` or `.float16`).
pub fn qsaScoreFusedI8WithDt(
    q_rope: mlx.mlx_array,
    pooled_k: mlx.mlx_array,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return qsaScoreFusedI8Impl(q_rope, pooled_k, 0, 0, out_dt, s);
}

/// NAX INT8 QSA indexer block scoring with causal slab early-exit (`n0 * ratio >= offset + qrow_end`)
/// and selectable output dtype (`.float32` or `.float16`).
pub fn qsaScoreFusedI8Causal(
    q_rope: mlx.mlx_array,
    pooled_k: mlx.mlx_array,
    offset: c_int,
    ratio: c_int,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return qsaScoreFusedI8Impl(q_rope, pooled_k, offset, ratio, out_dt, s);
}

fn qsaScoreFusedI8Impl(
    q_rope: mlx.mlx_array,
    pooled_k: mlx.mlx_array,
    offset: c_int,
    ratio: c_int,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (q_rope.ctx == null or pooled_k.ctx == null) return error.InvalidArgument;
    if (out_dt != .float32 and out_dt != .float16) return error.InvalidArgument;
    if (mlx.mlx_array_ndim(q_rope) != 4 or mlx.mlx_array_ndim(pooled_k) != 3) return error.InvalidShape;
    const qs = mlx.getShape(q_rope);
    const ps = mlx.getShape(pooled_k);
    if (qs[0] != 1 or ps[0] != 1 or qs[3] != ps[2]) return error.InvalidShape;
    const seq_rows = qs[2];
    const num_blk = ps[1];
    if (seq_rows <= 0 or num_blk <= 0) {
        return castScoreOutDt(try qsaScoreFused(q_rope, pooled_k, s), out_dt, s);
    }

    if (mlx.streamIsGpu(s) and qs[1] == QSA_IDX_HEADS and qs[3] == QSA_IDX_DIM and
        seq_rows >= 1 and seq_rows <= 8 and
        mlx.mlx_array_dtype(q_rope) == .bfloat16 and mlx.mlx_array_dtype(pooled_k) == .bfloat16)
    {
        const use_join4_nax = qsaScoreJoin4NaxEnabled() and sdk.mlx_device.naxAvailable();
        _ = std.c.pthread_mutex_lock(&g_qsa_mu);
        const sd_kern = (if (use_join4_nax) compileMetalKernel(
            &g_kern_score_decode_join4_nax,
            "tnx_qsa_score_decode_join4_nax",
            &.{ "Q", "POOL" },
            &.{"OUT"},
            QSA_SRC_SCORE_DECODE_JOIN4_NAX,
            QSA_HDR_NAX,
            true,
        ) else compileMetalKernel(
            &g_kern_score_decode,
            "tnx_qsa_score_decode",
            &.{ "Q", "POOL" },
            &.{"OUT"},
            QSA_SRC_SCORE_DECODE,
            QSA_HDR_STD,
            true,
        )) catch |err_k| {
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            return err_k;
        };
        const sd_key = ScoreDecodeCfgKey{ .rows = seq_rows, .nb = num_blk, .use_join4_nax = use_join4_nax };
        const sd_cfgs = g_cfg_score_decode.get(sd_key) orelse blk_cfg: {
            const cfg_new = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(cfg_new);
                _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            }
            const out_sh = [_]c_int{ 1, seq_rows, num_blk };
            const n_tg: c_int = if (use_join4_nax) @divTrunc(num_blk + 63, 64) else @divTrunc(num_blk + 15, 16);
            const tg_sz: c_int = if (use_join4_nax) 128 else 256;
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg_new, &out_sh, 3, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg_new, n_tg * tg_sz, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg_new, tg_sz, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "ROWS", seq_rows));
            try g_cfg_score_decode.put(sd_key, .{cfg_new});
            break :blk_cfg .{cfg_new};
        };
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

        const in_arrs = [_]mlx.mlx_array{ q_rope, pooled_k };
        const in_vec = mlx.mlx_vector_array_new_data(&in_arrs, in_arrs.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        var out_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(out_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, sd_kern, in_vec, sd_cfgs[0], s));
        if (mlx.mlx_vector_array_size(out_vec) != 1) return error.MetalKernelBadOutputCount;
        var out_arr = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out_arr);
        try mlx.check(mlx.mlx_vector_array_get(&out_arr, out_vec, 0));
        return castScoreOutDt(out_arr, out_dt, s);
    }

    const use_nax = mlx.streamIsGpu(s) and sdk.mlx_device.naxAvailable() and
        qs[1] == QSA_IDX_HEADS and qs[3] == QSA_IDX_DIM and
        mlx.mlx_array_dtype(q_rope) == .bfloat16 and mlx.mlx_array_dtype(pooled_k) == .bfloat16;
    if (!use_nax) return castScoreOutDt(try qsaScoreFused(q_rope, pooled_k, s), out_dt, s);

    const qp = try int8_attn.quantRows(q_rope, 1, null, 1e-20, true, true, s);
    defer for (qp) |a| {
        _ = mlx.mlx_array_free(a);
    };

    const p_q_res = blk_pq: {
        var pk_c = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pk_c);
        try mlx.check(mlx.mlx_contiguous(&pk_c, pooled_k, false, s));
        var pk4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pk4);
        try mlx.check(mlx.mlx_reshape(&pk4, pk_c, &[_]c_int{ 1, 1, num_blk, QSA_IDX_DIM }, 4, s));
        const pp = try int8_attn.quantRows(pk4, 1, null, 1e-20, true, true, s);
        errdefer for (pp) |a| {
            _ = mlx.mlx_array_free(a);
        };
        var p_q = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(p_q);
        try mlx.check(mlx.mlx_reshape(&p_q, pp[0], &[_]c_int{ 1, num_blk, QSA_IDX_DIM }, 3, s));
        _ = mlx.mlx_array_free(pp[0]);
        break :blk_pq .{ p_q, pp[1] };
    };
    defer {
        _ = mlx.mlx_array_free(p_q_res[0]);
        _ = mlx.mlx_array_free(p_q_res[1]);
    }

    return qsaScoreI8PreQuant(qp[0], qp[1], p_q_res[0], p_q_res[1], offset, ratio, 0, seq_rows, num_blk, out_dt, s);
}

fn qsaScoreI8PreQuant(
    q_q: mlx.mlx_array,
    q_s: mlx.mlx_array,
    p_q: mlx.mlx_array,
    p_s: mlx.mlx_array,
    offset: c_int,
    ratio: c_int,
    q_row_off: c_int,
    s_rows: c_int,
    nb_out: c_int,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const params_arr = makeI32Params(offset, ratio, q_row_off, nb_out, s_rows, 0);
    defer _ = mlx.mlx_array_free(params_arr);

    const k12_mode = qsaK12Mode();
    const nsg: c_int = if (k12_mode >= 1 or s_rows < 128) 4 else 8;
    const r_tg: c_int = nsg * 16;
    const ngrp: c_int = @divTrunc(s_rows + r_tg - 1, r_tg);
    const nslab: u32 = @intCast(@divTrunc(nb_out + 31, 32));
    var nsh_u: u32 = @max(@as(u32, 1), nslab / 32);
    const target_tgs: u32 = if (k12_mode >= 3) 2048 else if (k12_mode >= 1) 1024 else 256;
    const min_nsh: u32 = @max(@as(u32, 1), (target_tgs + @as(u32, @intCast(ngrp)) - 1) / @as(u32, @intCast(ngrp)));
    if (nsh_u < min_nsh) nsh_u = min_nsh;
    if (nsh_u > nslab) nsh_u = nslab;
    const nsh: c_int = @intCast(nsh_u);

    _ = std.c.pthread_mutex_lock(&g_qsa_mu);
    const kern = compileMetalKernel(
        &g_kern_score_i8,
        "tnx_qsa_score_i8",
        &.{ "Q_Q", "Q_S", "POOL_Q", "POOL_S", "PARAMS" },
        &.{"OUT"},
        QSA_SRC_SCORE_I8,
        QSA_HDR_NAX,
        true,
    ) catch |err_k| {
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        return err_k;
    };
    const cfg_key = ScoreI8CfgKey{ .nsg = nsg, .nsh = nsh, .rows = s_rows, .nb = nb_out, .k12_mode = k12_mode, .out_dt = out_dt };
    const cached_cfgs = g_cfg_score_i8.get(cfg_key) orelse blk_cfg: {
        const cfg_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(cfg_new);
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        }
        const out_sh = [_]c_int{ 1, s_rows, nb_out };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg_new, &out_sh, 3, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg_new, nsh * nsg * 32, ngrp, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg_new, nsg * 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "NSGVAL", nsg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "K12_MODE", k12_mode));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg_new, "OUT_T", out_dt));
        try g_cfg_score_i8.put(cfg_key, .{cfg_new});
        break :blk_cfg .{cfg_new};
    };
    _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

    const in_arrs = [_]mlx.mlx_array{ q_q, q_s, p_q, p_s, params_arr };
    const in_vec = mlx.mlx_vector_array_new_data(&in_arrs, in_arrs.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, cached_cfgs[0], s));
    if (mlx.mlx_vector_array_size(out_vec) != 1) return error.MetalKernelBadOutputCount;
    var out_arr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_arr);
    try mlx.check(mlx.mlx_vector_array_get(&out_arr, out_vec, 0));
    return out_arr;
}

pub fn qsaQuantPooledK(pooled_k: mlx.mlx_array, s: mlx.mlx_stream) ![2]mlx.mlx_array {
    const ps = mlx.getShape(pooled_k);
    const num_blk = ps[1];
    var pk_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pk_c);
    try mlx.check(mlx.mlx_contiguous(&pk_c, pooled_k, false, s));
    var pk4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pk4);
    try mlx.check(mlx.mlx_reshape(&pk4, pk_c, &[_]c_int{ 1, 1, num_blk, QSA_IDX_DIM }, 4, s));
    const pp = try int8_attn.quantRows(pk4, 1, null, 1e-20, true, true, s);
    errdefer _ = mlx.mlx_array_free(pp[1]);
    var p_q = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(p_q);
    try mlx.check(mlx.mlx_reshape(&p_q, pp[0], &[_]c_int{ 1, num_blk, QSA_IDX_DIM }, 3, s));
    _ = mlx.mlx_array_free(pp[0]);
    return .{ p_q, pp[1] };
}

pub fn qsaScoreFusedI8PreQuant(
    q_q: mlx.mlx_array,
    q_s: mlx.mlx_array,
    p_q: mlx.mlx_array,
    p_s: mlx.mlx_array,
    offset: c_int,
    ratio: c_int,
    s_rows: c_int,
    nb_out: c_int,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return qsaScoreI8PreQuant(q_q, q_s, p_q, p_s, offset, ratio, 0, s_rows, nb_out, out_dt, s);
}

pub fn qsaScoreFusedI8CausalWithPooledQuant(
    q_rope: mlx.mlx_array,
    p_q: mlx.mlx_array,
    p_s: mlx.mlx_array,
    offset: c_int,
    ratio: c_int,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (q_rope.ctx == null or p_q.ctx == null or p_s.ctx == null) return error.InvalidArgument;
    if (out_dt != .float32 and out_dt != .float16) return error.InvalidArgument;
    if (ratio <= 0) return error.InvalidArgument;
    const qs = mlx.getShape(q_rope);
    const ps = mlx.getShape(p_q);
    if (qs[0] != 1 or ps[0] != 1 or qs[3] != ps[2]) return error.InvalidShape;
    const seq_rows = qs[2];
    const num_blk = ps[1];
    if (seq_rows <= 0 or num_blk <= 0) return emptyZeros(&[_]c_int{ 1, seq_rows, num_blk }, out_dt, s);
    const qp = try int8_attn.quantRows(q_rope, 1, null, 1e-20, true, true, s);
    defer for (qp) |a| {
        _ = mlx.mlx_array_free(a);
    };
    return qsaScoreI8PreQuant(qp[0], qp[1], p_q, p_s, offset, ratio, 0, seq_rows, num_blk, out_dt, s);
}

/// Zero-copy chunked NAX INT8 QSA scoring + block top-K selection.
/// Quantizes `q_rope` and `pooled_k` once, then slices each query chunk in-place via `K12`
/// row offset and causal `nb_t` output width without copying `q_rope` or `pooled_k` per chunk.
pub fn qsaScoreAndSelectChunkedI8(
    q_rope: mlx.mlx_array,
    pooled_k: mlx.mlx_array,
    offset: c_int,
    ratio: c_int,
    block_topk: c_int,
    chunk_rows: c_int,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return qsaScoreAndSelectChunkedI8Impl(q_rope, pooled_k, null, null, offset, ratio, block_topk, chunk_rows, out_dt, s);
}

/// Same as `qsaScoreAndSelectChunkedI8`, reusing caller-cached `p_q` (`[1, nb, 128]` int8)
/// and `p_s` (`[nb]` f32) instead of re-quantizing `pooled_k`.
pub fn qsaScoreAndSelectChunkedI8PreQuant(
    q_rope: mlx.mlx_array,
    pooled_k: mlx.mlx_array,
    p_q: mlx.mlx_array,
    p_s: mlx.mlx_array,
    offset: c_int,
    ratio: c_int,
    block_topk: c_int,
    chunk_rows: c_int,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return qsaScoreAndSelectChunkedI8Impl(q_rope, pooled_k, p_q, p_s, offset, ratio, block_topk, chunk_rows, out_dt, s);
}

fn qsaScoreAndSelectChunkedI8Impl(
    q_rope: mlx.mlx_array,
    pooled_k: mlx.mlx_array,
    p_q_opt: ?mlx.mlx_array,
    p_s_opt: ?mlx.mlx_array,
    offset: c_int,
    ratio: c_int,
    block_topk: c_int,
    chunk_rows: c_int,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (q_rope.ctx == null or pooled_k.ctx == null) return error.InvalidArgument;
    if (out_dt != .float32 and out_dt != .float16) return error.InvalidArgument;
    if (ratio <= 0 or block_topk < 0) return error.InvalidArgument;
    if (mlx.mlx_array_ndim(q_rope) != 4 or mlx.mlx_array_ndim(pooled_k) != 3) return error.InvalidShape;
    const qs = mlx.getShape(q_rope);
    const ps = mlx.getShape(pooled_k);
    if (qs[0] != 1 or ps[0] != 1 or qs[3] != ps[2]) return error.InvalidShape;
    const seq_rows = qs[2];
    const num_blk = ps[1];
    if (seq_rows < 0 or num_blk < 0) return error.InvalidArgument;
    const kb: c_int = @min(num_blk, block_topk);
    if (seq_rows <= 0 or kb <= 0) {
        return emptyZeros(&[_]c_int{ 1, seq_rows, kb }, .int32, s);
    }

    const use_nax = mlx.streamIsGpu(s) and sdk.mlx_device.naxAvailable() and
        qs[1] == QSA_IDX_HEADS and qs[3] == QSA_IDX_DIM and
        mlx.mlx_array_dtype(q_rope) == .bfloat16 and mlx.mlx_array_dtype(pooled_k) == .bfloat16;
    if (!use_nax or chunk_rows <= 0 or seq_rows <= chunk_rows) {
        const sc = if (p_q_opt != null and p_s_opt != null and use_nax)
            try qsaScoreFusedI8CausalWithPooledQuant(q_rope, p_q_opt.?, p_s_opt.?, offset, ratio, out_dt, s)
        else
            try qsaScoreFusedI8Causal(q_rope, pooled_k, offset, ratio, out_dt, s);
        defer _ = mlx.mlx_array_free(sc);
        return try qsaSelectTopBlocks(sc, offset, seq_rows, num_blk, ratio, block_topk, s);
    }

    const qp = try int8_attn.quantRows(q_rope, 1, null, 1e-20, true, true, s);
    defer for (qp) |a| {
        _ = mlx.mlx_array_free(a);
    };

    var p_q_own: mlx.mlx_array = .{ .ctx = null };
    var p_s_own: mlx.mlx_array = .{ .ctx = null };
    defer {
        if (p_q_own.ctx != null) _ = mlx.mlx_array_free(p_q_own);
        if (p_s_own.ctx != null) _ = mlx.mlx_array_free(p_s_own);
    }
    const p_q_use: mlx.mlx_array = if (p_q_opt) |pqv| pqv else blk_pq: {
        var pk_c = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pk_c);
        try mlx.check(mlx.mlx_contiguous(&pk_c, pooled_k, false, s));
        var pk4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pk4);
        try mlx.check(mlx.mlx_reshape(&pk4, pk_c, &[_]c_int{ 1, 1, num_blk, QSA_IDX_DIM }, 4, s));
        const pp = try int8_attn.quantRows(pk4, 1, null, 1e-20, true, true, s);
        p_s_own = pp[1];
        errdefer _ = mlx.mlx_array_free(pp[0]);
        try mlx.check(mlx.mlx_reshape(&p_q_own, pp[0], &[_]c_int{ 1, num_blk, QSA_IDX_DIM }, 3, s));
        _ = mlx.mlx_array_free(pp[0]);
        break :blk_pq p_q_own;
    };
    const p_s_use: mlx.mlx_array = p_s_opt orelse p_s_own;

    const max_chunks: usize = 256;
    var parts: [max_chunks]mlx.mlx_array = @splat(.{ .ctx = null });
    var n_parts: usize = 0;
    errdefer for (parts[0..n_parts]) |p| {
        if (p.ctx != null) _ = mlx.mlx_array_free(p);
    };

    var t0: c_int = 0;
    while (t0 < seq_rows and n_parts < max_chunks) {
        const t1: c_int = if (n_parts + 1 == max_chunks) seq_rows else @min(seq_rows, t0 + chunk_rows);
        const s_len: c_int = t1 - t0;
        const nb_vis: c_int = @min(num_blk, @divTrunc(offset + t1, ratio));
        const nb_t: c_int = @min(num_blk, @max(kb, nb_vis));
        const sc_sl = try qsaScoreI8PreQuant(qp[0], qp[1], p_q_use, p_s_use, offset + t0, ratio, t0, s_len, nb_t, out_dt, s);
        defer _ = mlx.mlx_array_free(sc_sl);
        parts[n_parts] = try qsaSelectTopBlocks(sc_sl, offset + t0, s_len, nb_t, ratio, block_topk, s);
        n_parts += 1;
        t0 = t1;
    }

    if (n_parts == 1) return parts[0];

    const pvec = mlx.mlx_vector_array_new_data(&parts, n_parts);
    defer _ = mlx.mlx_vector_array_free(pvec);
    var cat_blocks = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(cat_blocks);
    try mlx.check(mlx.mlx_concatenate_axis(&cat_blocks, pvec, 1, s));
    for (parts[0..n_parts]) |p| {
        if (p.ctx != null) _ = mlx.mlx_array_free(p);
    }
    return cat_blocks;
}

/// Fused 2-stage NAX INT8 block score + exact MSD radix top-K selection over arbitrary `nb > 8192`
/// (`QSA_KERNEL 33` per-slice 8192-block K32 -> `QSA_KERNEL 4` coalesced merge with `QSA_LOC_SCORE=1`).
/// Eliminates `[1, S, nb]` fp16 DRAM write/read while matching `K12(half) -> K2(half)` bit-for-bit.
pub fn qsaScoreSelectSplitI8PreQuant(
    q_rope: mlx.mlx_array,
    pooled_k: mlx.mlx_array,
    p_q_opt: ?mlx.mlx_array,
    p_s_opt: ?mlx.mlx_array,
    offset: c_int,
    ratio: c_int,
    block_topk: c_int,
    chunk_rows: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (q_rope.ctx == null or pooled_k.ctx == null) return error.InvalidArgument;
    if (ratio <= 0 or block_topk < 0) return error.InvalidArgument;
    if (mlx.mlx_array_ndim(q_rope) != 4 or mlx.mlx_array_ndim(pooled_k) != 3) return error.InvalidShape;
    const qs = mlx.getShape(q_rope);
    const ps = mlx.getShape(pooled_k);
    if (qs[0] != 1 or ps[0] != 1 or qs[3] != ps[2]) return error.InvalidShape;
    const seq_rows = qs[2];
    const num_blk = ps[1];
    if (seq_rows < 0 or num_blk < 0) return error.InvalidArgument;
    const kb: c_int = @min(num_blk, block_topk);
    if (seq_rows <= 0 or kb <= 0) {
        return emptyZeros(&[_]c_int{ 1, seq_rows, kb }, .int32, s);
    }

    const use_nax = mlx.streamIsGpu(s) and sdk.mlx_device.naxAvailable() and
        qs[1] == QSA_IDX_HEADS and qs[3] == QSA_IDX_DIM and
        seq_rows > 8 and kb <= 512 and
        mlx.mlx_array_dtype(q_rope) == .bfloat16 and mlx.mlx_array_dtype(pooled_k) == .bfloat16;
    if (!use_nax) {
        return qsaScoreAndSelectChunkedI8Impl(q_rope, pooled_k, p_q_opt, p_s_opt, offset, ratio, block_topk, chunk_rows, .float16, s);
    }

    if (num_blk <= 8192) {
        return qsaScoreSelectFusedI8PreQuant(q_rope, pooled_k, p_q_opt, p_s_opt, offset, ratio, block_topk, s);
    }

    const qp = try int8_attn.quantRows(q_rope, 1, null, 1e-20, true, true, s);
    defer for (qp) |a| {
        _ = mlx.mlx_array_free(a);
    };

    var p_q_own: mlx.mlx_array = .{ .ctx = null };
    var p_s_own: mlx.mlx_array = .{ .ctx = null };
    defer {
        if (p_q_own.ctx != null) _ = mlx.mlx_array_free(p_q_own);
        if (p_s_own.ctx != null) _ = mlx.mlx_array_free(p_s_own);
    }
    const p_q_use: mlx.mlx_array = if (p_q_opt) |pqv| pqv else blk_pq: {
        var pk_c = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pk_c);
        try mlx.check(mlx.mlx_contiguous(&pk_c, pooled_k, false, s));
        var pk4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pk4);
        try mlx.check(mlx.mlx_reshape(&pk4, pk_c, &[_]c_int{ 1, 1, num_blk, QSA_IDX_DIM }, 4, s));
        const pp = try int8_attn.quantRows(pk4, 1, null, 1e-20, true, true, s);
        p_s_own = pp[1];
        errdefer _ = mlx.mlx_array_free(pp[0]);
        try mlx.check(mlx.mlx_reshape(&p_q_own, pp[0], &[_]c_int{ 1, num_blk, QSA_IDX_DIM }, 3, s));
        _ = mlx.mlx_array_free(pp[0]);
        break :blk_pq p_q_own;
    };
    const p_s_use: mlx.mlx_array = p_s_opt orelse p_s_own;

    const slice_nb: c_int = 8192;
    const max_steps: c_int = 16;
    const eff_chunk: c_int = if (chunk_rows > 0) chunk_rows else 4096;
    const max_chunks: usize = 256;
    var parts: [max_chunks]mlx.mlx_array = @splat(.{ .ctx = null });
    var n_parts: usize = 0;
    errdefer for (parts[0..n_parts]) |p| {
        if (p.ctx != null) _ = mlx.mlx_array_free(p);
    };

    var t0: c_int = 0;
    while (t0 < seq_rows and n_parts < max_chunks) {
        const t1: c_int = if (n_parts + 1 == max_chunks) seq_rows else @min(seq_rows, t0 + eff_chunk);
        const s_len: c_int = t1 - t0;
        const nb_vis: c_int = @min(num_blk, @divTrunc(offset + t1, ratio));
        const nb_t: c_int = @min(num_blk, @max(kb, nb_vis));
        const g_slices: c_int = @max(@as(c_int, 1), @divTrunc(nb_t + slice_nb - 1, slice_nb));

        const params_arr = makeI32Params8(offset + t0, ratio, t0, nb_t, s_len, kb, g_slices, 0);
        defer _ = mlx.mlx_array_free(params_arr);
        const ngrp: c_int = @divTrunc(s_len + 15, 16);
        const nc: c_int = g_slices * kb;

        _ = std.c.pthread_mutex_lock(&g_qsa_mu);
        const sp_kern = compileMetalKernel(
            &g_kern_score_select_split_i8,
            "tnx_qsa_score_select_split_i8",
            &.{ "Q_Q", "Q_S", "POOL_Q", "POOL_S", "PARAMS" },
            &.{ "OUT_IDS", "OUT_SCORES" },
            QSA_SRC_SCORE_SELECT_SPLIT_I8,
            QSA_HDR_NAX,
            true,
        ) catch |err_k| {
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            return err_k;
        };
        const sp_key = ScoreSelectSplitI8CfgKey{ .rows = s_len, .g_slices = g_slices, .kb = kb, .max_steps = max_steps };
        const sp_cfgs = g_cfg_score_select_split_i8.get(sp_key) orelse blk_cfg: {
            const cfg_new = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(cfg_new);
                _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            }
            const out_sh = [_]c_int{ 1, s_len, nc };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg_new, &out_sh, 3, .int32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg_new, &out_sh, 3, .float16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg_new, g_slices * 512, ngrp, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg_new, 512, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "MAX_STEPS", max_steps));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "KTOP_ARG", kb));
            try g_cfg_score_select_split_i8.put(sp_key, .{cfg_new});
            break :blk_cfg .{cfg_new};
        };

        const mrg_tg: c_int = QSA_SELECT_TG_DEFAULT;
        const mrg_digits: c_int = if (nc <= 4096) 8 else 11;
        const mrg_kern = compileMetalKernel(
            &g_kern_select_split_merge_loc,
            "tnx_qsa_select_split_merge_loc",
            &.{ "scores", "local_ids" },
            &.{"ids"},
            QSA_SRC_SELECT_SPLIT_MERGE_LOC,
            QSA_HDR_STD,
            true,
        ) catch |err_k| {
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            return err_k;
        };
        const mrg_key = SelectSplitMergeLocCfgKey{ .rows = s_len, .kb = kb, .merge_tg = mrg_tg, .digits = mrg_digits, .dtype = .float16 };
        const mrg_cfgs = g_cfg_select_split_merge_loc.get(mrg_key) orelse blk_mcfg: {
            const cfg_new = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(cfg_new);
                _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            }
            const out_sh = [_]c_int{ 1, s_len, kb };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg_new, &out_sh, 3, .int32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg_new, mrg_tg, s_len, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg_new, mrg_tg, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg_new, "T", .float16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "TGS", mrg_tg));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "K", kb));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "DIGITS", mrg_digits));
            try g_cfg_select_split_merge_loc.put(mrg_key, .{cfg_new});
            break :blk_mcfg .{cfg_new};
        };
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

        const sp_ins = [_]mlx.mlx_array{ qp[0], qp[1], p_q_use, p_s_use, params_arr };
        const sp_ivec = mlx.mlx_vector_array_new_data(&sp_ins, sp_ins.len);
        defer _ = mlx.mlx_vector_array_free(sp_ivec);
        var sp_ovec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(sp_ovec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&sp_ovec, sp_kern, sp_ivec, sp_cfgs[0], s));
        if (mlx.mlx_vector_array_size(sp_ovec) != 2) return error.MetalKernelBadOutputCount;
        var loc_ids = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(loc_ids);
        var loc_scores = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(loc_scores);
        try mlx.check(mlx.mlx_vector_array_get(&loc_ids, sp_ovec, 0));
        try mlx.check(mlx.mlx_vector_array_get(&loc_scores, sp_ovec, 1));

        const mrg_ins = [_]mlx.mlx_array{ loc_scores, loc_ids };
        const mrg_ivec = mlx.mlx_vector_array_new_data(&mrg_ins, mrg_ins.len);
        defer _ = mlx.mlx_vector_array_free(mrg_ivec);
        var mrg_ovec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(mrg_ovec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&mrg_ovec, mrg_kern, mrg_ivec, mrg_cfgs[0], s));
        if (mlx.mlx_vector_array_size(mrg_ovec) != 1) return error.MetalKernelBadOutputCount;
        parts[n_parts] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&parts[n_parts], mrg_ovec, 0));
        n_parts += 1;
        t0 = t1;
    }

    if (n_parts == 1) return parts[0];

    const pvec = mlx.mlx_vector_array_new_data(&parts, n_parts);
    defer _ = mlx.mlx_vector_array_free(pvec);
    var cat_blocks = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(cat_blocks);
    try mlx.check(mlx.mlx_concatenate_axis(&cat_blocks, pvec, 1, s));
    for (parts[0..n_parts]) |p| {
        if (p.ctx != null) _ = mlx.mlx_array_free(p);
    }
    return cat_blocks;
}

/// Fused NAX INT8 QSA scoring + exact 2-level 8-bit MSD radix top-K block selection (`QSA_KERNEL 32`).
/// Eliminates the `[1, seq_rows, nb]` fp16 score matrix DRAM write/read while matching `K12(half) -> K2(half)` bit-for-bit.
/// Falls back cleanly to `qsaScoreFusedI8Causal + qsaSelectTopBlocks` when `nb > 8192`, `seq_rows <= 8`, or non-NAX inputs.
pub fn qsaScoreSelectFusedI8(
    q_rope: mlx.mlx_array,
    pooled_k: mlx.mlx_array,
    offset: c_int,
    ratio: c_int,
    block_topk: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return qsaScoreSelectFusedI8PreQuant(q_rope, pooled_k, null, null, offset, ratio, block_topk, s);
}

pub fn qsaScoreSelectFusedI8PreQuant(
    q_rope: mlx.mlx_array,
    pooled_k: mlx.mlx_array,
    p_q_opt: ?mlx.mlx_array,
    p_s_opt: ?mlx.mlx_array,
    offset: c_int,
    ratio: c_int,
    block_topk: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (q_rope.ctx == null or pooled_k.ctx == null) return error.InvalidArgument;
    if (ratio <= 0 or block_topk < 0) return error.InvalidArgument;
    if (mlx.mlx_array_ndim(q_rope) != 4 or mlx.mlx_array_ndim(pooled_k) != 3) return error.InvalidShape;
    const qs = mlx.getShape(q_rope);
    const ps = mlx.getShape(pooled_k);
    if (qs[0] != 1 or ps[0] != 1 or qs[3] != ps[2]) return error.InvalidShape;
    const seq_rows = qs[2];
    const num_blk = ps[1];
    if (seq_rows < 0 or num_blk < 0) return error.InvalidArgument;
    const kb: c_int = @min(num_blk, block_topk);
    if (seq_rows <= 0 or kb <= 0) {
        return emptyZeros(&[_]c_int{ 1, seq_rows, kb }, .int32, s);
    }

    const use_fused = mlx.streamIsGpu(s) and sdk.mlx_device.naxAvailable() and
        qs[1] == QSA_IDX_HEADS and qs[3] == QSA_IDX_DIM and
        seq_rows > 8 and num_blk <= 8192 and
        mlx.mlx_array_dtype(q_rope) == .bfloat16 and mlx.mlx_array_dtype(pooled_k) == .bfloat16;
    if (!use_fused) {
        const sc = if (p_q_opt != null and p_s_opt != null and seq_rows > 8 and mlx.streamIsGpu(s) and sdk.mlx_device.naxAvailable() and qs[1] == QSA_IDX_HEADS and qs[3] == QSA_IDX_DIM)
            try qsaScoreFusedI8CausalWithPooledQuant(q_rope, p_q_opt.?, p_s_opt.?, offset, ratio, .float16, s)
        else
            try qsaScoreFusedI8Causal(q_rope, pooled_k, offset, ratio, .float16, s);
        defer _ = mlx.mlx_array_free(sc);
        return try qsaSelectTopBlocks(sc, offset, seq_rows, num_blk, ratio, block_topk, s);
    }

    const qp = try int8_attn.quantRows(q_rope, 1, null, 1e-20, true, true, s);
    defer for (qp) |a| {
        _ = mlx.mlx_array_free(a);
    };

    var p_q_own: mlx.mlx_array = .{ .ctx = null };
    var p_s_own: mlx.mlx_array = .{ .ctx = null };
    defer {
        if (p_q_own.ctx != null) _ = mlx.mlx_array_free(p_q_own);
        if (p_s_own.ctx != null) _ = mlx.mlx_array_free(p_s_own);
    }
    const p_q_use: mlx.mlx_array = if (p_q_opt) |pqv| pqv else blk_pq: {
        var pk_c = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pk_c);
        try mlx.check(mlx.mlx_contiguous(&pk_c, pooled_k, false, s));
        var pk4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pk4);
        try mlx.check(mlx.mlx_reshape(&pk4, pk_c, &[_]c_int{ 1, 1, num_blk, QSA_IDX_DIM }, 4, s));
        const pp = try int8_attn.quantRows(pk4, 1, null, 1e-20, true, true, s);
        p_s_own = pp[1];
        errdefer _ = mlx.mlx_array_free(pp[0]);
        try mlx.check(mlx.mlx_reshape(&p_q_own, pp[0], &[_]c_int{ 1, num_blk, QSA_IDX_DIM }, 3, s));
        _ = mlx.mlx_array_free(pp[0]);
        break :blk_pq p_q_own;
    };
    const p_s_use: mlx.mlx_array = p_s_opt orelse p_s_own;

    const max_steps: c_int = if (num_blk <= 2048)
        4
    else if (num_blk <= 4608)
        9
    else if (num_blk <= 6144)
        12
    else
        16;
    const params_arr = makeI32Params(offset, ratio, 0, num_blk, seq_rows, kb);
    defer _ = mlx.mlx_array_free(params_arr);
    const ngrp: c_int = @divTrunc(seq_rows + 15, 16);

    _ = std.c.pthread_mutex_lock(&g_qsa_mu);
    const kern = compileMetalKernel(
        &g_kern_score_select_fused_i8,
        "tnx_qsa_score_select_fused_i8",
        &.{ "Q_Q", "Q_S", "POOL_Q", "POOL_S", "PARAMS" },
        &.{"IDS"},
        QSA_SRC_SCORE_SELECT_FUSED_I8,
        QSA_HDR_NAX,
        true,
    ) catch |err_k| {
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        return err_k;
    };
    const cfg_key = ScoreSelectFusedI8CfgKey{ .rows = seq_rows, .nb = num_blk, .kb = kb, .max_steps = max_steps };
    const cached_cfgs = g_cfg_score_select_fused_i8.get(cfg_key) orelse blk_cfg: {
        const cfg_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(cfg_new);
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        }
        const out_sh = [_]c_int{ 1, seq_rows, kb };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg_new, &out_sh, 3, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg_new, 512, ngrp, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg_new, 512, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "MAX_STEPS", max_steps));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "KTOP_ARG", kb));
        try g_cfg_score_select_fused_i8.put(cfg_key, .{cfg_new});
        break :blk_cfg .{cfg_new};
    };
    _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

    const in_arrs = [_]mlx.mlx_array{ qp[0], qp[1], p_q_use, p_s_use, params_arr };
    const in_vec = mlx.mlx_vector_array_new_data(&in_arrs, in_arrs.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, cached_cfgs[0], s));
    if (mlx.mlx_vector_array_size(out_vec) != 1) return error.MetalKernelBadOutputCount;
    var out_arr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_arr);
    try mlx.check(mlx.mlx_vector_array_get(&out_arr, out_vec, 0));
    return out_arr;
}

fn qsaSelectFallback(
    scores: mlx.mlx_array,
    offset: c_int,
    seq_len: c_int,
    nb: c_int,
    ratio: c_int,
    kb: c_int,
    stream: mlx.mlx_stream,
) !mlx.mlx_array {
    var ar_pos = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ar_pos);
    try mlx.check(mlx.mlx_arange(&ar_pos, @floatFromInt(offset), @floatFromInt(offset + seq_len), 1.0, .int32, stream));
    var q_pos = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_pos);
    try mlx.check(mlx.mlx_reshape(&q_pos, ar_pos, &[_]c_int{ 1, seq_len, 1 }, 3, stream));

    var ar_blk = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ar_blk);
    try mlx.check(mlx.mlx_arange(&ar_blk, @floatFromInt(ratio - 1), @floatFromInt(nb * ratio), @floatFromInt(ratio), .int32, stream));
    var b_end = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_end);
    try mlx.check(mlx.mlx_reshape(&b_end, ar_blk, &[_]c_int{ 1, 1, nb }, 3, stream));

    var vis3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(vis3);
    try mlx.check(mlx.mlx_greater_equal(&vis3, q_pos, b_end, stream));

    var idx_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(idx_f);
    try mlx.check(mlx.mlx_arange(&idx_f, 0.0, @floatFromInt(nb), 1.0, .float32, stream));
    const tie_eps = mlx.mlx_array_new_float(1e-7);
    defer _ = mlx.mlx_array_free(tie_eps);
    var bias = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bias);
    try mlx.check(mlx.mlx_multiply(&bias, idx_f, tie_eps, stream));

    var biased = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(biased);
    try mlx.check(mlx.mlx_subtract(&biased, scores, bias, stream));

    const neg_inf = mlx.mlx_array_new_float(-std.math.inf(f32));
    defer _ = mlx.mlx_array_free(neg_inf);
    var masked = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(masked);
    try mlx.check(mlx.mlx_where(&masked, vis3, biased, neg_inf, stream));

    var part = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(part);
    try mlx.check(mlx.mlx_argpartition_axis(&part, masked, nb - kb, -1, stream));

    const st3 = [_]c_int{ 1, 1, 1 };
    var tail_sl = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tail_sl);
    try mlx.check(mlx.mlx_slice(&tail_sl, part, &[_]c_int{ 0, 0, nb - kb }, 3, &[_]c_int{ 1, seq_len, nb }, 3, &st3, 3, stream));

    var top_idx = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(top_idx);
    try mlx.check(mlx.mlx_astype(&top_idx, tail_sl, .int32, stream));

    var picked_vis = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(picked_vis);
    try mlx.check(mlx.mlx_take_along_axis(&picked_vis, vis3, top_idx, -1, stream));

    const sent_sc = mlx.mlx_array_new_int(QSA_SENTINEL);
    defer _ = mlx.mlx_array_free(sent_sc);
    var masked_idx = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(masked_idx);
    try mlx.check(mlx.mlx_where(&masked_idx, picked_vis, top_idx, sent_sc, stream));

    var sorted_idx = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sorted_idx);
    try mlx.check(mlx.mlx_sort_axis(&sorted_idx, masked_idx, -1, stream));
    return sorted_idx;
}

/// Causal top-k visible block selection over `scores [1, S, nb]` f32.
///
/// For query row `q_row` at absolute position `p = offset + q_row`, block `b` (`0 <= b < nb`) is
/// valid iff `b * ratio + ratio - 1 <= p`, giving visible block count `clamp((p + 1) / ratio, 0, nb)`.
/// Selects up to `block_topk` highest-scoring valid blocks per row (deterministic tie-break: smaller
/// block index wins), sorted ascending, padded with `0x7fffffff` (`INT_MAX`) -> `[1, S, kb]` `int32`
/// where `kb = min(nb, block_topk)`.
pub fn qsaSelectTopBlocks(
    scores: mlx.mlx_array,
    offset: c_int,
    seq_len: c_int,
    nb: c_int,
    ratio: c_int,
    block_topk: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return qsaSelectTopBlocksImpl(scores, offset, seq_len, nb, ratio, block_topk, null, s);
}

fn qsaSelectTopBlocksImpl(
    scores: mlx.mlx_array,
    offset: c_int,
    seq_len: c_int,
    nb: c_int,
    ratio: c_int,
    block_topk: c_int,
    k2_fast_override: ?bool,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (scores.ctx == null) return error.InvalidArgument;
    if (mlx.mlx_array_ndim(scores) != 3) return error.InvalidShape;
    const ssh = mlx.getShape(scores);
    if (ssh[0] != 1 or ssh[1] != seq_len or ssh[2] != nb) return error.InvalidShape;
    if (seq_len < 0 or nb < 0 or ratio <= 0 or block_topk < 0) return error.InvalidArgument;

    const kb: c_int = @min(nb, block_topk);
    if (seq_len == 0 or kb == 0) {
        return try emptyZeros(&[_]c_int{ 1, seq_len, kb }, .int32, s);
    }

    const sc_dt = mlx.mlx_array_dtype(scores);
    if (!mlx.streamIsGpu(s) or (sc_dt != .float32 and sc_dt != .float16)) {
        return try qsaSelectFallback(scores, offset, seq_len, nb, ratio, kb, s);
    }

    const params_arr = makeI32Params(offset, ratio, nb, kb, 0, 0);
    defer _ = mlx.mlx_array_free(params_arr);

    const split_eligible = blk_sp: {
        if (seq_len < 1 or seq_len > QSA_SELECT_SPLIT_MAX_ROWS) break :blk_sp false;
        if (nb < QSA_SELECT_SPLIT_MIN_NB) break :blk_sp false;
        const span = std.math.mul(c_int, kb, QSA_SELECT_SPLIT_G) catch break :blk_sp false;
        const twice = std.math.mul(c_int, span, 2) catch break :blk_sp false;
        break :blk_sp twice <= nb;
    };
    const k2_fast: bool = k2_fast_override orelse qsaK2FastEnabled();
    const k2_fast_i: c_int = if (k2_fast) 1 else 0;
    const k2_tg256_fast: bool = qsaK2Tg256FastEnabled();
    const explicit_tg: ?c_int = if (seq_len >= 256) blk_tg: {
        if (std.c.getenv("TNX_QSA_SELECT_TG")) |raw| {
            const tv = std.mem.sliceTo(raw, 0);
            if (tv.len >= 3) {
                if (tv[0] == '1' and tv[1] == '2' and tv[2] == '8') break :blk_tg 128;
                if (k2_fast and tv[0] == '2' and tv[1] == '5' and tv[2] == '6') break :blk_tg 256;
                if (k2_fast and tv[0] == '5' and tv[1] == '1' and tv[2] == '2') break :blk_tg 512;
            }
        }
        break :blk_tg null;
    } else null;
    const use_tg256_24: bool = k2_tg256_fast and explicit_tg == null and k2_fast and seq_len >= 256 and nb > 4096 and nb <= 6144;
    const tg_auto: c_int = if (use_tg256_24)
        256
    else if (k2_fast and seq_len >= 256)
        (if (nb <= 4096) @as(c_int, 128) else if (nb <= 8192) @as(c_int, 512) else @as(c_int, 256))
    else if (seq_len >= 256)
        256
    else if (seq_len >= 64 or nb <= 8192)
        512
    else
        QSA_SELECT_TG_DEFAULT;
    const tg: c_int = explicit_tg orelse tg_auto;
    const items_thr: c_int = if (tg == 128) 32 else if (use_tg256_24) 24 else 16;
    const digits_auto: c_int = if (split_eligible or (k2_fast and seq_len >= 256 and nb <= tg * items_thr) or (sc_dt == .float16 and seq_len >= 256 and nb <= tg * items_thr)) 8 else 11;
    const digits: c_int = if (std.c.getenv("TNX_QSA_SELECT_DIGITS")) |raw| blk_d: {
        const dv = std.mem.sliceTo(raw, 0);
        if (dv.len >= 1 and dv[0] == '8') break :blk_d 8;
        if (dv.len >= 2 and dv[0] == '1' and dv[1] == '1') break :blk_d 11;
        break :blk_d digits_auto;
    } else digits_auto;

    if (split_eligible) {
        const loc_count: c_int = kb * QSA_SELECT_SPLIT_G;
        const slice_tg: c_int = 512;
        const merge_tg: c_int = QSA_SELECT_TG_DEFAULT;

        _ = std.c.pthread_mutex_lock(&g_qsa_mu);
        const loc_kern = compileMetalKernel(
            &g_kern_select_split_local,
            "tnx_qsa_select_split_local",
            &.{ "scores", "params" },
            &.{"ids"},
            QSA_SRC_SELECT_SPLIT_LOCAL,
            QSA_HDR_STD,
            true,
        ) catch |err_k| {
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            return err_k;
        };
        const mrg_kern = compileMetalKernel(
            &g_kern_select_split_merge,
            "tnx_qsa_select_split_merge",
            &.{ "scores", "local_ids" },
            &.{"ids"},
            QSA_SRC_SELECT_SPLIT_MERGE,
            QSA_HDR_STD,
            true,
        ) catch |err_k| {
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            return err_k;
        };
        const sp_key = SelectSplitCfgKey{
            .rows = seq_len,
            .kb = kb,
            .slice_tg = slice_tg,
            .merge_tg = merge_tg,
            .digits = digits,
            .dtype = sc_dt,
        };
        const sp_cfgs = g_cfg_select_split.get(sp_key) orelse blk_cfg: {
            const loc_cfg = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(loc_cfg);
                _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            }
            const loc_sh = [_]c_int{ 1, seq_len, loc_count };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(loc_cfg, &loc_sh, 3, .int32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(loc_cfg, slice_tg * QSA_SELECT_SPLIT_G, seq_len, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(loc_cfg, slice_tg, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(loc_cfg, "T", sc_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(loc_cfg, "TGS", slice_tg));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(loc_cfg, "K", kb));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(loc_cfg, "DIGITS", digits));

            const mrg_cfg = mlx.mlx_fast_metal_kernel_config_new();
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(mrg_cfg);
            const out_sh = [_]c_int{ 1, seq_len, kb };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(mrg_cfg, &out_sh, 3, .int32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(mrg_cfg, merge_tg, seq_len, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(mrg_cfg, merge_tg, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(mrg_cfg, "T", sc_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(mrg_cfg, "TGS", merge_tg));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(mrg_cfg, "K", kb));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(mrg_cfg, "DIGITS", digits));

            try g_cfg_select_split.put(sp_key, .{ loc_cfg, mrg_cfg });
            break :blk_cfg .{ loc_cfg, mrg_cfg };
        };
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

        const loc_in = [_]mlx.mlx_array{ scores, params_arr };
        const loc_in_vec = mlx.mlx_vector_array_new_data(&loc_in, loc_in.len);
        defer _ = mlx.mlx_vector_array_free(loc_in_vec);
        var loc_out_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(loc_out_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&loc_out_vec, loc_kern, loc_in_vec, sp_cfgs[0], s));
        var loc_ids = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(loc_ids);
        try mlx.check(mlx.mlx_vector_array_get(&loc_ids, loc_out_vec, 0));

        const mrg_in = [_]mlx.mlx_array{ scores, loc_ids };
        const mrg_in_vec = mlx.mlx_vector_array_new_data(&mrg_in, mrg_in.len);
        defer _ = mlx.mlx_vector_array_free(mrg_in_vec);
        var mrg_out_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(mrg_out_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&mrg_out_vec, mrg_kern, mrg_in_vec, sp_cfgs[1], s));
        var out_split = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out_split);
        try mlx.check(mlx.mlx_vector_array_get(&out_split, mrg_out_vec, 0));
        return out_split;
    }

    const use_packed = qsaSelectPackedEnabled();
    _ = std.c.pthread_mutex_lock(&g_qsa_mu);
    const sel_kern = (if (use_packed) compileMetalKernel(
        &g_kern_select_packed,
        "tnx_qsa_select_packed",
        &.{ "scores", "params" },
        &.{"ids"},
        QSA_SRC_SELECT_PACKED,
        QSA_HDR_STD,
        true,
    ) else compileMetalKernel(
        &g_kern_select,
        "tnx_qsa_select",
        &.{ "scores", "params" },
        &.{"ids"},
        QSA_SRC_SELECT,
        QSA_HDR_STD,
        true,
    )) catch |err_k| {
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        return err_k;
    };
    const sel_key = SelectCfgKey{ .rows = seq_len, .kb = kb, .tg = tg, .digits = digits, .k2_fast = @intCast(k2_fast_i), .items_thr = items_thr, .dtype = sc_dt };
    const sel_cfgs = g_cfg_select.get(sel_key) orelse blk_cfg: {
        const cfg_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(cfg_new);
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        }
        const out_sh = [_]c_int{ 1, seq_len, kb };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg_new, &out_sh, 3, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg_new, tg, seq_len, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg_new, tg, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg_new, "T", sc_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "TGS", tg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "K", kb));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "DIGITS", digits));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "K2_FAST", k2_fast_i));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "ITEMS_THR", items_thr));
        try g_cfg_select.put(sel_key, .{cfg_new});
        break :blk_cfg .{cfg_new};
    };
    _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

    const in_arrs = [_]mlx.mlx_array{ scores, params_arr };
    const in_vec = mlx.mlx_vector_array_new_data(&in_arrs, in_arrs.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, sel_kern, in_vec, sel_cfgs[0], s));
    if (mlx.mlx_vector_array_size(out_vec) != 1) return error.MetalKernelBadOutputCount;
    var out_arr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_arr);
    try mlx.check(mlx.mlx_vector_array_get(&out_arr, out_vec, 0));
    return out_arr;
}

pub const QsaSelectBatchLane = struct {
    row_off: c_int,
    n_q: c_int,
    nb: c_int,
    offset: c_int,
};

/// Batched MSD radix top-k block selection (`B = 1..256` lanes in 1 Metal dispatch):
/// `scores [B, w_max, nb_max]` f32/f16 -> `[1, m_tot, kb]` int32 (`QSA_SENTINEL` padded).
pub fn qsaSelectTopBlocksBatch(
    scores: mlx.mlx_array,
    lanes: []const QsaSelectBatchLane,
    ratio: c_int,
    block_topk: c_int,
    m_tot: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (!mlx.streamIsGpu(s) or scores.ctx == null) return error.InvalidArgument;
    if (lanes.len == 0 or lanes.len > 256 or ratio <= 0 or block_topk < 0 or m_tot < 1) return error.InvalidShape;
    if (mlx.mlx_array_ndim(scores) != 3) return error.InvalidShape;
    const ssh = mlx.getShape(scores);
    const b_cnt: c_int = @intCast(lanes.len);
    const w_max = ssh[1];
    const nb_max_in = ssh[2];
    if (ssh[0] != b_cnt or w_max < 1 or nb_max_in < 1) return error.InvalidShape;
    const sc_dt = mlx.mlx_array_dtype(scores);
    if (sc_dt != .float32 and sc_dt != .float16) return error.InvalidShape;

    // MLX binds inputs with < 8 total elements in Metal `constant` address space,
    // which conflicts with QSA_SELECT_BATCH's `const device vec<T, 4>*` vectorized loads.
    // Pad axis 2 to 8 only in the degenerate `b_cnt * w_max * nb_max < 8` case.
    var scores_pad: mlx.mlx_array = .{ .ctx = null };
    defer if (scores_pad.ctx != null) {
        _ = mlx.mlx_array_free(scores_pad);
    };
    const need_sc_pad: bool = (@as(i64, b_cnt) * @as(i64, w_max) * @as(i64, nb_max_in)) < 8;
    const nb_max: c_int = if (need_sc_pad) 8 else nb_max_in;
    if (need_sc_pad) {
        const zpad = try emptyZeros(&[_]c_int{ b_cnt, w_max, nb_max - nb_max_in }, sc_dt, s);
        defer _ = mlx.mlx_array_free(zpad);
        const pair = [_]mlx.mlx_array{ scores, zpad };
        const pv = mlx.mlx_vector_array_new_data(&pair, 2);
        defer _ = mlx.mlx_vector_array_free(pv);
        scores_pad = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_concatenate_axis(&scores_pad, pv, 2, s));
    }
    const scores_use: mlx.mlx_array = if (need_sc_pad) scores_pad else scores;

    var max_lane_nb: c_int = 1;
    var meta_vals: [256 * 4]i32 = @splat(0);
    for (lanes, 0..) |l, i| {
        if (l.n_q < 1 or l.n_q > w_max or l.nb < 1 or l.nb > nb_max_in) return error.InvalidShape;
        if (l.row_off < 0 or l.row_off + l.n_q > m_tot) return error.InvalidShape;
        max_lane_nb = @max(max_lane_nb, l.nb);
        meta_vals[i * 4 + 0] = l.row_off;
        meta_vals[i * 4 + 1] = l.n_q;
        meta_vals[i * 4 + 2] = l.nb;
        meta_vals[i * 4 + 3] = l.offset;
    }

    const kb: c_int = @min(max_lane_nb, block_topk);
    if (kb == 0) return try emptyZeros(&[_]c_int{ 1, m_tot, 0 }, .int32, s);

    const k2_fast: bool = qsaK2FastEnabled();
    const k2_fast_i: c_int = if (k2_fast) 1 else 0;
    const tg_auto: c_int = if (k2_fast and w_max >= 256)
        (if (nb_max <= 4096) @as(c_int, 128) else if (nb_max <= 8192) @as(c_int, 512) else @as(c_int, 256))
    else if (w_max >= 256)
        256
    else if (w_max >= 64 or nb_max <= 8192)
        512
    else
        QSA_SELECT_TG_DEFAULT;
    const items_thr: c_int = if (tg_auto == 128) 32 else 16;
    const digits_auto: c_int = if ((k2_fast and w_max >= 256 and nb_max <= tg_auto * items_thr) or (sc_dt == .float16 and w_max >= 256 and nb_max <= tg_auto * items_thr)) 8 else 11;

    var pvals = [_]i32{ ratio, b_cnt, w_max, m_tot, 0, 0, 0, 0 };
    const params_arr = mlx.mlx_array_new_data(&pvals, &[_]c_int{8}, 1, .int32);
    defer _ = mlx.mlx_array_free(params_arr);
    const meta_len: c_int = @max(@as(c_int, 8), @as(c_int, @intCast(lanes.len * 4)));
    const meta_arr = mlx.mlx_array_new_data(&meta_vals, &[_]c_int{meta_len}, 1, .int32);
    defer _ = mlx.mlx_array_free(meta_arr);

    const use_packed_b = qsaSelectPackedEnabled();
    _ = std.c.pthread_mutex_lock(&g_qsa_mu);
    const kern = (if (use_packed_b) compileMetalKernel(
        &g_kern_select_batch_packed,
        "tnx_qsa_select_batch_packed",
        &.{ "scores", "params", "meta" },
        &.{"ids"},
        QSA_SRC_SELECT_BATCH_PACKED,
        QSA_HDR_STD,
        true,
    ) else compileMetalKernel(
        &g_kern_select_batch,
        "tnx_qsa_select_batch",
        &.{ "scores", "params", "meta" },
        &.{"ids"},
        QSA_SRC_SELECT_BATCH,
        QSA_HDR_STD,
        true,
    )) catch |err_k| {
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        return err_k;
    };
    const key = SelectBatchCfgKey{
        .b_cnt = b_cnt,
        .w_max = w_max,
        .nb_max = nb_max,
        .kb = kb,
        .m_tot = m_tot,
        .tg = tg_auto,
        .digits = digits_auto,
        .k2_fast = @intCast(k2_fast_i),
        .items_thr = items_thr,
        .dtype = sc_dt,
    };
    const cfgs = g_cfg_select_batch.get(key) orelse blk_cfg: {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        }
        const out_sh = [_]c_int{ 1, m_tot, kb };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &out_sh, 3, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tg_auto, w_max, b_cnt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg_auto, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", sc_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TGS", tg_auto));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", kb));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "DIGITS", digits_auto));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K2_FAST", k2_fast_i));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ITEMS_THR", items_thr));
        try g_cfg_select_batch.put(key, .{cfg});
        break :blk_cfg .{cfg};
    };
    _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

    const ins = [_]mlx.mlx_array{ scores_use, params_arr, meta_arr };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfgs[0], s));

    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

/// Build a `[1, 1, S, kv]` boolean attention mask matching the QSA block-gather contract
/// (selected complete blocks `b != INT_MAX` clamped `< kv` and `<= p`, plus own-block tail
/// `[ratio * floor((p + 1) / ratio) .. p]`), then run dense reference SDPA on `stream`.
fn qsaDenseMaskedSdpaRef(
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    offset: c_int,
    kv_len: c_int,
    ratio: c_int,
    scale: f32,
    stream: mlx.mlx_stream,
) !mlx.mlx_array {
    const qs = mlx.getShape(q);
    const seq_len = qs[2];
    const bs = mlx.getShape(blocks);
    const kb = bs[2];

    var b_cpu = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_cpu);
    try mlx.check(mlx.mlx_contiguous(&b_cpu, blocks, false, stream));
    try mlx.check(mlx.mlx_array_eval(b_cpu));

    const alloc = std.heap.page_allocator;
    const total_mask: usize = @intCast(seq_len * kv_len);
    const mask_buf = try alloc.alloc(bool, total_mask);
    defer alloc.free(mask_buf);
    @memset(mask_buf, false);

    const b_ptr = if (kb > 0) (mlx.mlx_array_data_int32(b_cpu) orelse return error.Unreadable) else null;
    for (0..@intCast(seq_len)) |r_u| {
        const row_i: c_int = @intCast(r_u);
        const pos_p: c_int = offset + row_i;
        if (pos_p < 0 or kv_len <= 0) continue;
        const tok_end: c_int = @min(pos_p + 1, kv_len);
        const complete: c_int = @divTrunc(pos_p + 1, ratio);
        const tail_start: c_int = complete * ratio;
        const row_slice = mask_buf[r_u * @as(usize, @intCast(kv_len)) ..][0..@intCast(kv_len)];
        if (b_ptr) |bp| {
            const b_row = bp[r_u * @as(usize, @intCast(kb)) ..][0..@intCast(kb)];
            for (b_row) |blk_id| {
                if (blk_id == QSA_SENTINEL) break;
                if (blk_id < 0) continue;
                var off_r: c_int = 0;
                while (off_r < ratio) : (off_r += 1) {
                    const tok_p = blk_id * ratio + off_r;
                    if (tok_p >= 0 and tok_p < tok_end) {
                        row_slice[@intCast(tok_p)] = true;
                    }
                }
            }
        }
        var t_p: c_int = tail_start;
        while (t_p < tok_end) : (t_p += 1) {
            if (t_p >= 0) row_slice[@intCast(t_p)] = true;
        }
    }

    const mask_sh = [_]c_int{ 1, 1, seq_len, kv_len };
    const mask_arr = mlx.mlx_array_new_data(mask_buf.ptr, &mask_sh, 4, .bool_);
    defer _ = mlx.mlx_array_free(mask_arr);

    const k_sl = try sliceKvTo(k, kv_len, stream);
    defer _ = mlx.mlx_array_free(k_sl);
    const v_sl = try sliceKvTo(v, kv_len, stream);
    defer _ = mlx.mlx_array_free(v_sl);

    var out_arr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_arr);
    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&out_arr, q, k_sl, v_sl, scale, "", mask_arr, .{ .ctx = null }, false, stream));
    return out_arr;
}

fn sliceKvTo(arr: mlx.mlx_array, kv_len: c_int, stream: mlx.mlx_stream) !mlx.mlx_array {
    const sh = mlx.getShape(arr);
    if (sh[2] == kv_len) {
        var cloned = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&cloned, arr));
        return cloned;
    }
    var out_sl = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_sl);
    try mlx.check(mlx.mlx_slice(
        &out_sl,
        arr,
        &[_]c_int{ 0, 0, 0, 0 },
        4,
        &[_]c_int{ sh[0], sh[1], kv_len, sh[3] },
        4,
        &[_]c_int{ 1, 1, 1, 1 },
        4,
        stream,
    ));
    return out_sl;
}

/// Sparse flash-attention prefill for `q [1, H, S, 256]`, `k [1, kv_h, kv, 256]`,
/// `v [1, kv_h, kv, 256]`, and sorted ascending `blocks [1, S, kb]` int32 (padded with `0x7fffffff`).
///
/// Stride/view contract: `k` and `v` may be non-contiguous strided `KvView` slices whose underlying
/// capacity buffer exceeds `kv` along the sequence axis (`k_strides[1] = capacity * 256 > kv * 256`).
/// `kv` is read from `k_shape[2]` (`v_shape[2]` must match), and `k`/`v` are indexed in-place via
/// `k_strides`/`v_strides` without copying the KV cache.
///
/// For each query row `r` (`0 <= r < S`) at absolute position `p = offset + r`, attends to:
///   (a) All tokens in selected complete blocks `b * ratio .. b * ratio + ratio - 1` (`b != 0x7fffffff`, clamped `< kv` and `<= p`), and
///   (b) Its own incomplete block tail `[ratio * floor((p + 1) / ratio) .. p]` (`kv_pos < kv`).
/// Computes online softmax in f32 and returns `[1, H, S, 256]` in `q`'s dtype (`bfloat16`).
pub fn qsaGatherSdpaPrefill(
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    offset: c_int,
    ratio: c_int,
    scale: f32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return qsaGatherSdpaPrefillImpl(q, k, v, blocks, offset, ratio, scale, null, s);
}

fn qsaGatherSdpaPrefillImpl(
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    offset: c_int,
    ratio: c_int,
    scale: f32,
    paired_override: ?bool,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (q.ctx == null or k.ctx == null or v.ctx == null or blocks.ctx == null) return error.InvalidArgument;
    if (mlx.mlx_array_ndim(q) != 4 or mlx.mlx_array_ndim(k) != 4 or mlx.mlx_array_ndim(v) != 4 or mlx.mlx_array_ndim(blocks) != 3) {
        return error.InvalidShape;
    }
    const qs = mlx.getShape(q);
    const ks = mlx.getShape(k);
    const vs = mlx.getShape(v);
    const bs = mlx.getShape(blocks);
    if (qs[0] != 1 or ks[0] != 1 or vs[0] != 1 or bs[0] != 1) return error.InvalidShape;
    if (qs[3] != QSA_HEAD_DIM or ks[3] != QSA_HEAD_DIM or vs[3] != QSA_HEAD_DIM) return error.InvalidShape;
    if (ks[1] <= 0 or vs[1] != ks[1] or ks[2] != vs[2] or @rem(qs[1], ks[1]) != 0) return error.InvalidShape;
    if (bs[1] != qs[2] or ratio <= 0) return error.InvalidShape;

    const hq = qs[1];
    const hkv = ks[1];
    const seq_len = qs[2];
    const kv_len = ks[2];
    const kb = bs[2];
    const gqa = @divExact(hq, hkv);
    const q_dt = mlx.mlx_array_dtype(q);

    if (seq_len == 0) {
        return try emptyZeros(&[_]c_int{ 1, hq, 0, QSA_HEAD_DIM }, q_dt, s);
    }
    if (kv_len == 0) {
        return try emptyZeros(&[_]c_int{ 1, hq, seq_len, QSA_HEAD_DIM }, q_dt, s);
    }

    const dt_ok = (q_dt == .bfloat16 or q_dt == .float16) and
        mlx.mlx_array_dtype(k) == q_dt and mlx.mlx_array_dtype(v) == q_dt;
    const gpu_ok = mlx.streamIsGpu(s) and dt_ok and mlx.mlx_array_dtype(blocks) == .int32;
    if (!gpu_ok) {
        return try qsaDenseMaskedSdpaRef(q, k, v, blocks, offset, kv_len, ratio, scale, s);
    }

    const blk_in = if (kb > 0) blocks else getDummyBlocks();
    const scale_bits: i32 = @bitCast(scale);
    const params_arr = makeI32Params(offset, ratio, kv_len, kb, scale_bits, 0);
    defer _ = mlx.mlx_array_free(params_arr);

    const use_nax = sdk.mlx_device.naxAvailable() and ratio == 4 and gqa <= 16;
    const use_paired_nax = use_nax and gqa == 8 and kb <= 2048 and (paired_override orelse qsaPairedOverride() orelse false);
    if (use_paired_nax) {
        const topk_cap: c_int = if (kb <= 64) 64 else if (kb <= 128) 128 else if (kb <= 256) 256 else if (kb <= 512) 512 else if (kb <= 1024) 1024 else 2048;
        const n_pairs: c_int = @divTrunc(seq_len + 1, 2);
        _ = std.c.pthread_mutex_lock(&g_qsa_mu);
        const paired_kern = compileMetalKernel(
            &g_kern_prefill_nax_paired,
            "tnx_qsa_prefill_nax_paired",
            &.{ "q", "k", "v", "blocks", "params" },
            &.{"out"},
            QSA_SRC_PREFILL_NAX_PAIRED,
            QSA_HDR_NAX,
            false,
        ) catch |err_k| {
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            return err_k;
        };
        const paired_key = PrefillNaxPairedCfgKey{ .hq = hq, .hkv = hkv, .seq = seq_len, .topk_cap = topk_cap, .dtype = q_dt };
        const paired_cfgs = g_cfg_prefill_nax_paired.get(paired_key) orelse blk_cfg: {
            const cfg_new = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(cfg_new);
                _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            }
            const out_sh = [_]c_int{ 1, hq, seq_len, QSA_HEAD_DIM };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg_new, &out_sh, 4, q_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg_new, n_pairs * 64, hkv, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg_new, 64, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg_new, "T", q_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "GQA", gqa));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "TOPK_CAP", topk_cap));
            try g_cfg_prefill_nax_paired.put(paired_key, .{cfg_new});
            break :blk_cfg .{cfg_new};
        };
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

        const in_arrs = [_]mlx.mlx_array{ q, k, v, blk_in, params_arr };
        const in_vec = mlx.mlx_vector_array_new_data(&in_arrs, in_arrs.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        var out_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(out_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, paired_kern, in_vec, paired_cfgs[0], s));
        if (mlx.mlx_vector_array_size(out_vec) != 1) return error.MetalKernelBadOutputCount;
        var out_arr = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out_arr);
        try mlx.check(mlx.mlx_vector_array_get(&out_arr, out_vec, 0));
        return out_arr;
    }

    if (use_nax and q_dt == .bfloat16) {
        _ = std.c.pthread_mutex_lock(&g_qsa_mu);
        const nax_kern = compileMetalKernel(
            &g_kern_prefill_nax,
            "tnx_qsa_prefill_nax",
            &.{ "q", "k", "v", "blocks", "params" },
            &.{"out"},
            QSA_SRC_PREFILL_NAX,
            QSA_HDR_NAX,
            false,
        ) catch |err_k| {
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            return err_k;
        };
        const nax_key = PrefillNaxCfgKey{ .hq = hq, .hkv = hkv, .seq = seq_len, .gqa = gqa, .dtype = q_dt };
        const nax_cfgs = g_cfg_prefill_nax.get(nax_key) orelse blk_cfg: {
            const cfg_new = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(cfg_new);
                _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            }
            const out_sh = [_]c_int{ 1, hq, seq_len, QSA_HEAD_DIM };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg_new, &out_sh, 4, q_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg_new, seq_len * 64, hkv, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg_new, 64, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg_new, "T", q_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "GQA", gqa));
            try g_cfg_prefill_nax.put(nax_key, .{cfg_new});
            break :blk_cfg .{cfg_new};
        };
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

        const in_arrs = [_]mlx.mlx_array{ q, k, v, blk_in, params_arr };
        const in_vec = mlx.mlx_vector_array_new_data(&in_arrs, in_arrs.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        var out_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(out_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, nax_kern, in_vec, nax_cfgs[0], s));
        if (mlx.mlx_vector_array_size(out_vec) != 1) return error.MetalKernelBadOutputCount;
        var out_arr = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out_arr);
        try mlx.check(mlx.mlx_vector_array_get(&out_arr, out_vec, 0));
        return out_arr;
    }

    const nsg: c_int = @divTrunc(gqa + 7, 8);
    const bk_tile: c_int = 32;
    _ = std.c.pthread_mutex_lock(&g_qsa_mu);
    const sg_kern = compileMetalKernel(
        &g_kern_prefill_sg,
        "tnx_qsa_prefill_sg",
        &.{ "q", "k", "v", "blocks", "params" },
        &.{"out"},
        QSA_SRC_PREFILL_SG,
        QSA_HDR_STD,
        false,
    ) catch |err_k| {
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        return err_k;
    };
    const sg_key = PrefillSgCfgKey{ .hq = hq, .hkv = hkv, .seq = seq_len, .nsg = nsg, .dtype = q_dt };
    const sg_cfgs = g_cfg_prefill_sg.get(sg_key) orelse blk_cfg: {
        const cfg_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(cfg_new);
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        }
        const out_sh = [_]c_int{ 1, hq, seq_len, QSA_HEAD_DIM };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg_new, &out_sh, 4, q_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg_new, seq_len * 32, hkv * nsg, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg_new, 32, nsg, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg_new, "T", q_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "NSG", nsg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "BK", bk_tile));
        try g_cfg_prefill_sg.put(sg_key, .{cfg_new});
        break :blk_cfg .{cfg_new};
    };
    _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

    const in_arrs = [_]mlx.mlx_array{ q, k, v, blk_in, params_arr };
    const in_vec = mlx.mlx_vector_array_new_data(&in_arrs, in_arrs.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, sg_kern, in_vec, sg_cfgs[0], s));
    if (mlx.mlx_vector_array_size(out_vec) != 1) return error.MetalKernelBadOutputCount;
    var out_arr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_arr);
    try mlx.check(mlx.mlx_vector_array_get(&out_arr, out_vec, 0));
    return out_arr;
}

const KvQuantI8Out = struct {
    k_q: mlx.mlx_array,
    k_s: mlx.mlx_array,
    v_q: mlx.mlx_array,
    vm: mlx.mlx_array,
    h_blk_stride: c_int = 0,
};

pub const KvPreQuantState = struct {
    kq_buf: mlx.mlx_array = .{ .ctx = null },
    vq_buf: mlx.mlx_array = .{ .ctx = null },
    ks_buf: mlx.mlx_array = .{ .ctx = null },
    k_mu: mlx.mlx_array = .{ .ctx = null },
    vm: mlx.mlx_array = .{ .ctx = null },
    vm_host: [1024]f32 = @splat(0.0),
    vm_host_valid: bool = false,
    hkv: c_int = 0,
    kv_len: c_int = 0,
    cap_blk: c_int = 0,
    blk_kv: bool = false,
    blk_kv_vec: bool = false,
    dtype: mlx.mlx_dtype = .bfloat16,

    pub fn deinit(self: *KvPreQuantState) void {
        inline for (.{ &self.kq_buf, &self.vq_buf, &self.ks_buf, &self.k_mu, &self.vm }) |p| {
            if (p.*.ctx != null) {
                _ = mlx.mlx_array_free(p.*);
                p.* = .{ .ctx = null };
            }
        }
        self.vm_host_valid = false;
        self.hkv = 0;
        self.kv_len = 0;
        self.cap_blk = 0;
        self.blk_kv = false;
        self.blk_kv_vec = false;
    }
};

fn cloneArrQsa(a: mlx.mlx_array) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_set(&out, a));
    return out;
}

fn prepKvStatsOnly(
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    hkv: c_int,
    kv_len: c_int,
    q_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !struct { k_mu: mlx.mlx_array, vm: mlx.mlx_array } {
    const n_splits: c_int = @min(@as(c_int, 64), @divTrunc(kv_len + 255, 256));
    const kv_params = makeI32Params(kv_len, n_splits, 0, 0, 0, 0);
    defer _ = mlx.mlx_array_free(kv_params);

    _ = std.c.pthread_mutex_lock(&g_qsa_mu);
    const kvp_kern = compileMetalKernel(
        &g_kern_kvstats_part,
        "tnx_qsa_kvstats_part",
        &.{ "k", "v", "params" },
        &.{"part"},
        QSA_SRC_KVSTATS_PART,
        QSA_HDR_STD,
        false,
    ) catch |err_k| {
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        return err_k;
    };
    const kvm_kern = compileMetalKernel(
        &g_kern_kvstats_merge,
        "tnx_qsa_kvstats_merge",
        &.{ "part", "params" },
        &.{ "k_mu", "vm" },
        QSA_SRC_KVSTATS_MERGE,
        QSA_HDR_STD,
        false,
    ) catch |err_k| {
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        return err_k;
    };
    const kvs_key = KvstatsCfgKey{ .hkv = hkv, .kv = kv_len, .n_splits = n_splits, .dtype = q_dt };
    const kvs_cfgs = g_cfg_kvstats.get(kvs_key) orelse blk_kvs: {
        const p_cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(p_cfg);
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        }
        const part_sh = [_]c_int{ 2, hkv, n_splits, QSA_HEAD_DIM };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(p_cfg, &part_sh, 4, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(p_cfg, n_splits * 32, hkv * 2 * 8, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(p_cfg, 32, 8, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(p_cfg, "T", q_dt));

        const m_cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(m_cfg);
        const stat_sh = [_]c_int{ 1, hkv, QSA_HEAD_DIM };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(m_cfg, &stat_sh, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(m_cfg, &stat_sh, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(m_cfg, QSA_HEAD_DIM, hkv, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(m_cfg, QSA_HEAD_DIM, 1, 1));

        try g_cfg_kvstats.put(kvs_key, .{ p_cfg, m_cfg });
        break :blk_kvs .{ p_cfg, m_cfg };
    };
    _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

    const kvp_ins = [_]mlx.mlx_array{ k, v, kv_params };
    const kvp_ivec = mlx.mlx_vector_array_new_data(&kvp_ins, kvp_ins.len);
    defer _ = mlx.mlx_vector_array_free(kvp_ivec);
    var kvp_ovec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(kvp_ovec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&kvp_ovec, kvp_kern, kvp_ivec, kvs_cfgs[0], s));
    if (mlx.mlx_vector_array_size(kvp_ovec) != 1) return error.MetalKernelBadOutputCount;
    var kv_part = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kv_part);
    try mlx.check(mlx.mlx_vector_array_get(&kv_part, kvp_ovec, 0));

    const kvm_ins = [_]mlx.mlx_array{ kv_part, kv_params };
    const kvm_ivec = mlx.mlx_vector_array_new_data(&kvm_ins, kvm_ins.len);
    defer _ = mlx.mlx_vector_array_free(kvm_ivec);
    var kvm_ovec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(kvm_ovec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&kvm_ovec, kvm_kern, kvm_ivec, kvs_cfgs[1], s));
    if (mlx.mlx_vector_array_size(kvm_ovec) != 2) return error.MetalKernelBadOutputCount;
    var k_mu = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(k_mu);
    var vm = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(vm);
    try mlx.check(mlx.mlx_vector_array_get(&k_mu, kvm_ovec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&vm, kvm_ovec, 1));
    return .{ .k_mu = k_mu, .vm = vm };
}

fn prepKvQuantWithStats(
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    k_mu: mlx.mlx_array,
    vm: mlx.mlx_array,
    hkv: c_int,
    kv_len: c_int,
    blk_kv: bool,
    blk_kv_vec: bool,
    q_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !struct { k_q: mlx.mlx_array, k_s: mlx.mlx_array, v_q: mlx.mlx_array } {
    _ = std.c.pthread_mutex_lock(&g_qsa_mu);
    const kvprep_kern = compileMetalKernel(
        &g_kern_kvprep_256,
        "tnx_qsa_kvprep_256",
        &.{ "k", "v", "k_mu", "vm" },
        &.{ "kq", "ks", "vq" },
        QSA_SRC_KVPREP_256,
        QSA_HDR_STD,
        false,
    ) catch |err_k| {
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        return err_k;
    };
    const use_blk_kv_vec = blk_kv and blk_kv_vec;
    const kv_len_pad: c_int = if (blk_kv) @divTrunc(kv_len + 3, 4) * 4 else kv_len;
    const kvp_key = KvprepCfgKey{ .hkv = hkv, .kv = kv_len, .blk_kv = blk_kv, .blk_kv_vec = use_blk_kv_vec, .dtype = q_dt };
    const kvprep_cfgs = g_cfg_kvprep_256.get(kvp_key) orelse blk_kvp: {
        const cfg_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(cfg_new);
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        }
        const kv_q_sh = [_]c_int{ 1, hkv, kv_len_pad, QSA_HEAD_DIM };
        const ks_sh = [_]c_int{hkv * kv_len_pad};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg_new, &kv_q_sh, 4, .int8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg_new, &ks_sh, 1, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg_new, &kv_q_sh, 4, .int8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg_new, 256 * @divTrunc(hkv * kv_len_pad + 7, 8), 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg_new, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg_new, "T", q_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "BLK_KV", @intFromBool(blk_kv)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "BLK_KV_VEC", @intFromBool(use_blk_kv_vec)));
        try g_cfg_kvprep_256.put(kvp_key, .{cfg_new});
        break :blk_kvp .{cfg_new};
    };
    _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

    const kvprep_ins = [_]mlx.mlx_array{ k, v, k_mu, vm };
    const kvprep_ivec = mlx.mlx_vector_array_new_data(&kvprep_ins, kvprep_ins.len);
    defer _ = mlx.mlx_vector_array_free(kvprep_ivec);
    var kvprep_ovec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(kvprep_ovec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&kvprep_ovec, kvprep_kern, kvprep_ivec, kvprep_cfgs[0], s));
    if (mlx.mlx_vector_array_size(kvprep_ovec) != 3) return error.MetalKernelBadOutputCount;
    var k_q = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(k_q);
    var k_s = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(k_s);
    var v_q = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(v_q);
    try mlx.check(mlx.mlx_vector_array_get(&k_q, kvprep_ovec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&k_s, kvprep_ovec, 1));
    try mlx.check(mlx.mlx_vector_array_get(&v_q, kvprep_ovec, 2));
    return .{ .k_q = k_q, .k_s = k_s, .v_q = v_q };
}

fn prepKvStatsAndQuantI8(
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    hkv: c_int,
    kv_len: c_int,
    blk_kv: bool,
    blk_kv_vec: bool,
    q_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !KvQuantI8Out {
    const st = try prepKvStatsOnly(k, v, hkv, kv_len, q_dt, s);
    defer _ = mlx.mlx_array_free(st.k_mu);
    errdefer _ = mlx.mlx_array_free(st.vm);
    const qres = try prepKvQuantWithStats(k, v, st.k_mu, st.vm, hkv, kv_len, blk_kv, blk_kv_vec, q_dt, s);
    return .{ .k_q = qres.k_q, .k_s = qres.k_s, .v_q = qres.v_q, .vm = st.vm };
}

fn storePreQuantBuffers(
    cache: *KvPreQuantState,
    q_res: anytype,
    hkv: c_int,
    kv_len: c_int,
    n_blk_tot: c_int,
    cap_blk: c_int,
    s: mlx.mlx_stream,
) !void {
    const use_cap = @max(n_blk_tot, cap_blk);
    var kq4 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(kq4);
    var vq4 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(vq4);
    var ks4 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ks4);
    try mlx.check(mlx.mlx_reshape(&kq4, q_res.k_q, &[_]c_int{ 1, hkv, n_blk_tot, 1024 }, 4, s));
    try mlx.check(mlx.mlx_reshape(&vq4, q_res.v_q, &[_]c_int{ 1, hkv, n_blk_tot, 1024 }, 4, s));
    try mlx.check(mlx.mlx_reshape(&ks4, q_res.k_s, &[_]c_int{ 1, hkv, n_blk_tot, 4 }, 4, s));
    if (use_cap == n_blk_tot) {
        if (cache.kq_buf.ctx != null) _ = mlx.mlx_array_free(cache.kq_buf);
        if (cache.vq_buf.ctx != null) _ = mlx.mlx_array_free(cache.vq_buf);
        if (cache.ks_buf.ctx != null) _ = mlx.mlx_array_free(cache.ks_buf);
        cache.kq_buf = kq4;
        cache.vq_buf = vq4;
        cache.ks_buf = ks4;
        cache.cap_blk = n_blk_tot;
        cache.kv_len = kv_len;
        return;
    }

    const st4 = [_]c_int{ 1, 1, 1, 1 };
    var p_kq = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(p_kq);
    var p_vq = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(p_vq);
    var p_ks = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(p_ks);
    try mlx.check(mlx.mlx_zeros(&p_kq, &[_]c_int{ 1, hkv, use_cap, 1024 }, 4, .int8, s));
    try mlx.check(mlx.mlx_zeros(&p_vq, &[_]c_int{ 1, hkv, use_cap, 1024 }, 4, .int8, s));
    try mlx.check(mlx.mlx_zeros(&p_ks, &[_]c_int{ 1, hkv, use_cap, 4 }, 4, .float32, s));

    var u_kq = mlx.mlx_array_new();
    errdefer if (u_kq.ctx != null) {
        _ = mlx.mlx_array_free(u_kq);
    };
    var u_vq = mlx.mlx_array_new();
    errdefer if (u_vq.ctx != null) {
        _ = mlx.mlx_array_free(u_vq);
    };
    var u_ks = mlx.mlx_array_new();
    errdefer if (u_ks.ctx != null) {
        _ = mlx.mlx_array_free(u_ks);
    };
    try mlx.check(mlx.mlx_slice_update(&u_kq, p_kq, kq4, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, hkv, n_blk_tot, 1024 }, 4, &st4, 4, s));
    _ = mlx.mlx_array_free(p_kq);
    p_kq = u_kq;
    u_kq = .{ .ctx = null };
    try mlx.check(mlx.mlx_slice_update(&u_vq, p_vq, vq4, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, hkv, n_blk_tot, 1024 }, 4, &st4, 4, s));
    _ = mlx.mlx_array_free(p_vq);
    p_vq = u_vq;
    u_vq = .{ .ctx = null };
    try mlx.check(mlx.mlx_slice_update(&u_ks, p_ks, ks4, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, hkv, n_blk_tot, 4 }, 4, &st4, 4, s));
    _ = mlx.mlx_array_free(p_ks);
    p_ks = u_ks;
    u_ks = .{ .ctx = null };
    _ = mlx.mlx_array_free(kq4);
    _ = mlx.mlx_array_free(vq4);
    _ = mlx.mlx_array_free(ks4);

    if (cache.kq_buf.ctx != null) _ = mlx.mlx_array_free(cache.kq_buf);
    if (cache.vq_buf.ctx != null) _ = mlx.mlx_array_free(cache.vq_buf);
    if (cache.ks_buf.ctx != null) _ = mlx.mlx_array_free(cache.ks_buf);
    cache.kq_buf = p_kq;
    cache.vq_buf = p_vq;
    cache.ks_buf = p_ks;
    cache.cap_blk = use_cap;
    cache.kv_len = kv_len;
}

fn prepKvStatsAndQuantI8CachedOpt(
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    hkv: c_int,
    kv_len: c_int,
    offset: c_int,
    blk_kv: bool,
    blk_kv_vec: bool,
    q_dt: mlx.mlx_dtype,
    cache_opt: ?*KvPreQuantState,
    zerocopy: bool,
    s: mlx.mlx_stream,
) !KvQuantI8Out {
    const cache = cache_opt orelse return prepKvStatsAndQuantI8(k, v, hkv, kv_len, blk_kv, blk_kv_vec, q_dt, s);
    if (!blk_kv or hkv <= 0 or hkv * QSA_HEAD_DIM > 1024 or kv_len <= 0) {
        cache.deinit();
        return prepKvStatsAndQuantI8(k, v, hkv, kv_len, blk_kv, blk_kv_vec, q_dt, s);
    }
    const n_blk_tot: c_int = @divTrunc(kv_len + 3, 4);
    const stat_elems: usize = @intCast(hkv * QSA_HEAD_DIM);
    const st4 = [_]c_int{ 1, 1, 1, 1 };

    if (offset > 0 and cache.kq_buf.ctx != null and cache.blk_kv and cache.blk_kv_vec == blk_kv_vec and cache.hkv == hkv and cache.dtype == q_dt and cache.kv_len == offset) {
        if (!cache.vm_host_valid) {
            var vm_c = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(vm_c);
            try mlx.check(mlx.mlx_contiguous(&vm_c, cache.vm, false, s));
            try mlx.check(mlx.mlx_array_eval(vm_c));
            const vmp = mlx.mlx_array_data_float32(vm_c) orelse return error.Unreadable;
            @memcpy(cache.vm_host[0..stat_elems], vmp[0..stat_elems]);
            cache.vm_host_valid = true;
        }
        const start_blk: c_int = @divTrunc(offset, 4);
        const start_tok: c_int = start_blk * 4;
        const new_len: c_int = kv_len - start_tok;
        const n_blk_new: c_int = n_blk_tot - start_blk;

        var k_new = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_new);
        var v_new = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v_new);
        try mlx.check(mlx.mlx_slice(&k_new, k, &[_]c_int{ 0, 0, start_tok, 0 }, 4, &[_]c_int{ 1, hkv, kv_len, QSA_HEAD_DIM }, 4, &st4, 4, s));
        try mlx.check(mlx.mlx_slice(&v_new, v, &[_]c_int{ 0, 0, start_tok, 0 }, 4, &[_]c_int{ 1, hkv, kv_len, QSA_HEAD_DIM }, 4, &st4, 4, s));

        const st_new = try prepKvStatsOnly(k_new, v_new, hkv, new_len, q_dt, s);
        defer _ = mlx.mlx_array_free(st_new.k_mu);
        defer _ = mlx.mlx_array_free(st_new.vm);

        var nvm_c = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(nvm_c);
        try mlx.check(mlx.mlx_contiguous(&nvm_c, st_new.vm, false, s));
        try mlx.check(mlx.mlx_array_eval(nvm_c));
        const nvmp = mlx.mlx_array_data_float32(nvm_c) orelse return error.Unreadable;

        var exceeded = false;
        for (0..stat_elems) |si| {
            if (nvmp[si] > cache.vm_host[si]) {
                exceeded = true;
                break;
            }
        }

        if (!exceeded) {
            if (n_blk_tot > cache.cap_blk) {
                const next_cap: c_int = @max(cache.cap_blk * 2, n_blk_tot + 1024);
                var n_kq = mlx.mlx_array_new();
                errdefer if (n_kq.ctx != null) {
                    _ = mlx.mlx_array_free(n_kq);
                };
                var n_vq = mlx.mlx_array_new();
                errdefer if (n_vq.ctx != null) {
                    _ = mlx.mlx_array_free(n_vq);
                };
                var n_ks = mlx.mlx_array_new();
                errdefer if (n_ks.ctx != null) {
                    _ = mlx.mlx_array_free(n_ks);
                };
                try mlx.check(mlx.mlx_zeros(&n_kq, &[_]c_int{ 1, hkv, next_cap, 1024 }, 4, .int8, s));
                try mlx.check(mlx.mlx_zeros(&n_vq, &[_]c_int{ 1, hkv, next_cap, 1024 }, 4, .int8, s));
                try mlx.check(mlx.mlx_zeros(&n_ks, &[_]c_int{ 1, hkv, next_cap, 4 }, 4, .float32, s));
                if (start_blk > 0) {
                    var okq = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(okq);
                    var ovq = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(ovq);
                    var oks = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(oks);
                    try mlx.check(mlx.mlx_slice(&okq, cache.kq_buf, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, hkv, start_blk, 1024 }, 4, &st4, 4, s));
                    try mlx.check(mlx.mlx_slice(&ovq, cache.vq_buf, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, hkv, start_blk, 1024 }, 4, &st4, 4, s));
                    try mlx.check(mlx.mlx_slice(&oks, cache.ks_buf, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, hkv, start_blk, 4 }, 4, &st4, 4, s));
                    var u_kq = mlx.mlx_array_new();
                    errdefer if (u_kq.ctx != null) {
                        _ = mlx.mlx_array_free(u_kq);
                    };
                    var u_vq = mlx.mlx_array_new();
                    errdefer if (u_vq.ctx != null) {
                        _ = mlx.mlx_array_free(u_vq);
                    };
                    var u_ks = mlx.mlx_array_new();
                    errdefer if (u_ks.ctx != null) {
                        _ = mlx.mlx_array_free(u_ks);
                    };
                    try mlx.check(mlx.mlx_slice_update(&u_kq, n_kq, okq, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, hkv, start_blk, 1024 }, 4, &st4, 4, s));
                    _ = mlx.mlx_array_free(n_kq);
                    n_kq = u_kq;
                    u_kq = .{ .ctx = null };
                    try mlx.check(mlx.mlx_slice_update(&u_vq, n_vq, ovq, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, hkv, start_blk, 1024 }, 4, &st4, 4, s));
                    _ = mlx.mlx_array_free(n_vq);
                    n_vq = u_vq;
                    u_vq = .{ .ctx = null };
                    try mlx.check(mlx.mlx_slice_update(&u_ks, n_ks, oks, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, hkv, start_blk, 4 }, 4, &st4, 4, s));
                    _ = mlx.mlx_array_free(n_ks);
                    n_ks = u_ks;
                    u_ks = .{ .ctx = null };
                }
                _ = mlx.mlx_array_free(cache.kq_buf);
                _ = mlx.mlx_array_free(cache.vq_buf);
                _ = mlx.mlx_array_free(cache.ks_buf);
                cache.kq_buf = n_kq;
                n_kq = .{ .ctx = null };
                cache.vq_buf = n_vq;
                n_vq = .{ .ctx = null };
                cache.ks_buf = n_ks;
                n_ks = .{ .ctx = null };
                cache.cap_blk = next_cap;
            }
            const q_new = try prepKvQuantWithStats(k_new, v_new, cache.k_mu, cache.vm, hkv, new_len, true, blk_kv_vec, q_dt, s);
            defer {
                _ = mlx.mlx_array_free(q_new.k_q);
                _ = mlx.mlx_array_free(q_new.k_s);
                _ = mlx.mlx_array_free(q_new.v_q);
            }
            var kq4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(kq4);
            var vq4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(vq4);
            var ks4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ks4);
            try mlx.check(mlx.mlx_reshape(&kq4, q_new.k_q, &[_]c_int{ 1, hkv, n_blk_new, 1024 }, 4, s));
            try mlx.check(mlx.mlx_reshape(&vq4, q_new.v_q, &[_]c_int{ 1, hkv, n_blk_new, 1024 }, 4, s));
            try mlx.check(mlx.mlx_reshape(&ks4, q_new.k_s, &[_]c_int{ 1, hkv, n_blk_new, 4 }, 4, s));

            var up_kq = mlx.mlx_array_new();
            errdefer if (up_kq.ctx != null) {
                _ = mlx.mlx_array_free(up_kq);
            };
            var up_vq = mlx.mlx_array_new();
            errdefer if (up_vq.ctx != null) {
                _ = mlx.mlx_array_free(up_vq);
            };
            var up_ks = mlx.mlx_array_new();
            errdefer if (up_ks.ctx != null) {
                _ = mlx.mlx_array_free(up_ks);
            };
            try mlx.check(mlx.mlx_slice_update(&up_kq, cache.kq_buf, kq4, &[_]c_int{ 0, 0, start_blk, 0 }, 4, &[_]c_int{ 1, hkv, n_blk_tot, 1024 }, 4, &st4, 4, s));
            _ = mlx.mlx_array_free(cache.kq_buf);
            cache.kq_buf = up_kq;
            up_kq = .{ .ctx = null };
            try mlx.check(mlx.mlx_slice_update(&up_vq, cache.vq_buf, vq4, &[_]c_int{ 0, 0, start_blk, 0 }, 4, &[_]c_int{ 1, hkv, n_blk_tot, 1024 }, 4, &st4, 4, s));
            _ = mlx.mlx_array_free(cache.vq_buf);
            cache.vq_buf = up_vq;
            up_vq = .{ .ctx = null };
            try mlx.check(mlx.mlx_slice_update(&up_ks, cache.ks_buf, ks4, &[_]c_int{ 0, 0, start_blk, 0 }, 4, &[_]c_int{ 1, hkv, n_blk_tot, 4 }, 4, &st4, 4, s));
            _ = mlx.mlx_array_free(cache.ks_buf);
            cache.ks_buf = up_ks;
            up_ks = .{ .ctx = null };
            cache.kv_len = kv_len;

            return .{
                .k_q = try cloneArrQsa(cache.kq_buf),
                .k_s = try cloneArrQsa(cache.ks_buf),
                .v_q = try cloneArrQsa(cache.vq_buf),
                .vm = try cloneArrQsa(cache.vm),
                .h_blk_stride = cache.cap_blk,
            };
        } else {
            for (0..stat_elems) |si| {
                cache.vm_host[si] = @max(cache.vm_host[si], nvmp[si] * 1.1);
            }
            var next_vm = mlx.mlx_array_new_data(&cache.vm_host, &[_]c_int{ 1, hkv, QSA_HEAD_DIM }, 3, .float32);
            errdefer if (next_vm.ctx != null) {
                _ = mlx.mlx_array_free(next_vm);
            };
            _ = mlx.mlx_array_free(cache.vm);
            cache.vm = next_vm;
            next_vm = .{ .ctx = null };

            const full_q = try prepKvQuantWithStats(k, v, cache.k_mu, cache.vm, hkv, kv_len, true, blk_kv_vec, q_dt, s);
            defer {
                _ = mlx.mlx_array_free(full_q.k_q);
                _ = mlx.mlx_array_free(full_q.k_s);
                _ = mlx.mlx_array_free(full_q.v_q);
            }
            const grow_cap: c_int = @max(n_blk_tot, n_blk_tot + @divTrunc(n_blk_tot + 3, 4));
            try storePreQuantBuffers(cache, full_q, hkv, kv_len, n_blk_tot, grow_cap, s);

            return .{
                .k_q = try cloneArrQsa(cache.kq_buf),
                .k_s = try cloneArrQsa(cache.ks_buf),
                .v_q = try cloneArrQsa(cache.vq_buf),
                .vm = try cloneArrQsa(cache.vm),
                .h_blk_stride = cache.cap_blk,
            };
        }
    }

    cache.deinit();
    var st = try prepKvStatsOnly(k, v, hkv, kv_len, q_dt, s);
    errdefer {
        if (st.k_mu.ctx != null) {
            _ = mlx.mlx_array_free(st.k_mu);
        }
        if (st.vm.ctx != null) {
            _ = mlx.mlx_array_free(st.vm);
        }
    }
    const qres = try prepKvQuantWithStats(k, v, st.k_mu, st.vm, hkv, kv_len, true, blk_kv_vec, q_dt, s);
    defer {
        _ = mlx.mlx_array_free(qres.k_q);
        _ = mlx.mlx_array_free(qres.k_s);
        _ = mlx.mlx_array_free(qres.v_q);
    }
    const use_zerocopy = zerocopy and offset == 0;
    const init_cap_blk: c_int = if (!use_zerocopy and kv_len >= 16384) n_blk_tot + 512 else n_blk_tot;
    try storePreQuantBuffers(cache, qres, hkv, kv_len, n_blk_tot, init_cap_blk, s);

    cache.k_mu = st.k_mu;
    st.k_mu = .{ .ctx = null };
    cache.vm = st.vm;
    st.vm = .{ .ctx = null };
    cache.vm_host_valid = false;
    cache.hkv = hkv;
    cache.blk_kv = true;
    cache.blk_kv_vec = blk_kv_vec;
    cache.dtype = q_dt;

    return .{
        .k_q = try cloneArrQsa(cache.kq_buf),
        .k_s = try cloneArrQsa(cache.ks_buf),
        .v_q = try cloneArrQsa(cache.vq_buf),
        .vm = try cloneArrQsa(cache.vm),
        .h_blk_stride = cache.cap_blk,
    };
}

/// NAX INT8 QK + hoisted-Q + INT8 PV sparse flash-attention prefill.
/// Quantizes `q` per row and mean-subtracted `k` per token (`contig_ok=false` on strided `KvView`),
/// quantizes `v` per channel via fused `kvstats` + `vprep_256`, and dispatches paired 2-query
/// `tnx_qsa_prefill_nax_i8_paired` (`K21`, controlled by `TNX_QSA_PAIRED_NAX`) or single-query `K14`.
pub fn qsaGatherSdpaPrefillI8(
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    offset: c_int,
    ratio: c_int,
    scale: f32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return qsaGatherSdpaPrefillI8Impl(q, k, v, blocks, offset, ratio, scale, null, s);
}

fn qsaGatherSdpaPrefillI8Impl(
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    offset: c_int,
    ratio: c_int,
    scale: f32,
    paired_override: ?bool,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return qsaGatherSdpaPrefillI8WithMode(q, k, v, blocks, offset, ratio, scale, paired_override, null, null, null, null, null, null, null, null, s);
}

pub fn qsaGatherSdpaPrefillI8Cached(
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    offset: c_int,
    ratio: c_int,
    scale: f32,
    kv_cache: *KvPreQuantState,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return qsaGatherSdpaPrefillI8WithMode(q, k, v, blocks, offset, ratio, scale, null, null, null, null, null, null, null, null, kv_cache, s);
}

fn qsaGatherSdpaPrefillI8K14Mode(
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    offset: c_int,
    ratio: c_int,
    scale: f32,
    k14_mode_override: ?c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return qsaGatherSdpaPrefillI8WithMode(q, k, v, blocks, offset, ratio, scale, false, null, null, k14_mode_override, null, null, null, null, null, s);
}

fn qsaGatherSdpaPrefillI8K14ModeNsg(
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    offset: c_int,
    ratio: c_int,
    scale: f32,
    k14_mode_override: ?c_int,
    k14_nsg_override: ?c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return qsaGatherSdpaPrefillI8WithMode(q, k, v, blocks, offset, ratio, scale, false, null, null, k14_mode_override, k14_nsg_override, null, null, null, null, s);
}

fn qsaGatherSdpaPrefillI8K14GridMode(
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    offset: c_int,
    ratio: c_int,
    scale: f32,
    k14_mode_override: ?c_int,
    k14_grid_mode_override: ?c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return qsaGatherSdpaPrefillI8WithMode(q, k, v, blocks, offset, ratio, scale, false, null, null, k14_mode_override, null, k14_grid_mode_override, null, null, null, s);
}

fn qsaGatherSdpaPrefillI8K21Mode(
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    offset: c_int,
    ratio: c_int,
    scale: f32,
    paired_override: ?bool,
    k21_mode_override: ?c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return qsaGatherSdpaPrefillI8WithMode(q, k, v, blocks, offset, ratio, scale, paired_override, null, k21_mode_override, null, null, null, null, null, null, s);
}

fn qsaGatherSdpaPrefillI8K21ModeVec(
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    offset: c_int,
    ratio: c_int,
    scale: f32,
    paired_override: ?bool,
    k21_mode_override: ?c_int,
    blk_kv_vec_override: ?bool,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return qsaGatherSdpaPrefillI8WithMode(q, k, v, blocks, offset, ratio, scale, paired_override, null, k21_mode_override, null, null, null, null, blk_kv_vec_override, null, s);
}

fn qsaGatherSdpaPrefillI8K28(
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    offset: c_int,
    ratio: c_int,
    scale: f32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return qsaGatherSdpaPrefillI8WithMode(q, k, v, blocks, offset, ratio, scale, null, null, null, null, null, null, true, null, null, s);
}

fn qsaGatherSdpaPrefillI8K21ModeMirror(
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    offset: c_int,
    ratio: c_int,
    scale: f32,
    paired_override: ?bool,
    k21_mode_override: ?c_int,
    k21_mirror_override: ?bool,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return qsaGatherSdpaPrefillI8WithModeOpt(q, k, v, blocks, offset, ratio, scale, paired_override, null, k21_mode_override, null, null, null, null, null, null, null, k21_mirror_override, s);
}

fn qsaGatherSdpaPrefillI8WithMode(
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    offset: c_int,
    ratio: c_int,
    scale: f32,
    paired_override: ?bool,
    group4_override: ?bool,
    k21_mode_override: ?c_int,
    k14_mode_override: ?c_int,
    k14_nsg_override: ?c_int,
    k14_grid_mode_override: ?c_int,
    k28_wide_override: ?bool,
    blk_kv_vec_override: ?bool,
    kv_cache_opt: ?*KvPreQuantState,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return qsaGatherSdpaPrefillI8WithModeOpt(q, k, v, blocks, offset, ratio, scale, paired_override, group4_override, k21_mode_override, k14_mode_override, k14_nsg_override, k14_grid_mode_override, k28_wide_override, blk_kv_vec_override, kv_cache_opt, null, null, s);
}

fn qsaGatherSdpaPrefillI8CachedMode(
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    offset: c_int,
    ratio: c_int,
    scale: f32,
    k21_mode_override: ?c_int,
    kv_cache: *KvPreQuantState,
    kv_zerocopy_override: ?bool,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return qsaGatherSdpaPrefillI8WithModeOpt(q, k, v, blocks, offset, ratio, scale, null, null, k21_mode_override, null, null, null, null, null, kv_cache, kv_zerocopy_override, null, s);
}

fn qsaGatherSdpaPrefillI8WithModeOpt(
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    offset: c_int,
    ratio: c_int,
    scale: f32,
    paired_override: ?bool,
    group4_override: ?bool,
    k21_mode_override: ?c_int,
    k14_mode_override: ?c_int,
    k14_nsg_override: ?c_int,
    k14_grid_mode_override: ?c_int,
    k28_wide_override: ?bool,
    blk_kv_vec_override: ?bool,
    kv_cache_opt: ?*KvPreQuantState,
    kv_zerocopy_override: ?bool,
    k21_mirror_override: ?bool,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (q.ctx == null or k.ctx == null or v.ctx == null or blocks.ctx == null) return error.InvalidArgument;
    if (mlx.mlx_array_ndim(q) != 4 or mlx.mlx_array_ndim(k) != 4 or mlx.mlx_array_ndim(v) != 4 or mlx.mlx_array_ndim(blocks) != 3) {
        return error.InvalidShape;
    }
    const qs = mlx.getShape(q);
    const ks = mlx.getShape(k);
    const vs = mlx.getShape(v);
    const bs = mlx.getShape(blocks);
    if (qs[0] != 1 or ks[0] != 1 or vs[0] != 1 or bs[0] != 1) return error.InvalidShape;
    if (qs[3] != QSA_HEAD_DIM or ks[3] != QSA_HEAD_DIM or vs[3] != QSA_HEAD_DIM) return error.InvalidShape;
    if (ks[1] <= 0 or vs[1] != ks[1] or ks[2] != vs[2] or @rem(qs[1], ks[1]) != 0) return error.InvalidShape;
    if (bs[1] != qs[2] or ratio <= 0) return error.InvalidShape;

    const hq = qs[1];
    const hkv = ks[1];
    const seq_len = qs[2];
    const kv_len = ks[2];
    const kb = bs[2];
    const gqa = @divExact(hq, hkv);
    const q_dt = mlx.mlx_array_dtype(q);

    const can_nax_i8 = mlx.streamIsGpu(s) and sdk.mlx_device.naxAvailable() and
        ratio == 4 and gqa <= 16 and seq_len > 0 and kv_len > 0 and
        q_dt == .bfloat16 and mlx.mlx_array_dtype(k) == .bfloat16 and
        mlx.mlx_array_dtype(v) == .bfloat16 and mlx.mlx_array_dtype(blocks) == .int32;
    if (!can_nax_i8) return qsaGatherSdpaPrefillImpl(q, k, v, blocks, offset, ratio, scale, paired_override, s);

    const qp = try int8_attn.quantRows(q, 1, null, 1e-20, true, true, s);
    defer for (qp) |a| {
        _ = mlx.mlx_array_free(a);
    };

    return qsaGatherSdpaPrefillI8Core(qp[0], qp[1], hq, hkv, seq_len, kv_len, kb, gqa, q_dt, k, v, blocks, offset, ratio, scale, paired_override, group4_override, k21_mode_override, k14_mode_override, k14_nsg_override, k14_grid_mode_override, k28_wide_override, blk_kv_vec_override, kv_cache_opt, kv_zerocopy_override, k21_mirror_override, s);
}

/// Prequantized NAX INT8 QK + INT8 PV sparse flash-attention prefill accepting `q_q [1, hq, qL, 256] int8`
/// and `q_s [hq * qL] f32` directly (skipping `quantRows(q)`).
pub fn qsaGatherSdpaPrefillI8Prequant(
    q_q: mlx.mlx_array,
    q_s: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    offset: c_int,
    ratio: c_int,
    scale: f32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return qsaGatherSdpaPrefillI8PrequantImpl(q_q, q_s, k, v, blocks, offset, ratio, scale, null, s);
}

pub fn qsaGatherSdpaPrefillI8PrequantCached(
    q_q: mlx.mlx_array,
    q_s: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    offset: c_int,
    ratio: c_int,
    scale: f32,
    kv_cache: *KvPreQuantState,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return qsaGatherSdpaPrefillI8PrequantImpl(q_q, q_s, k, v, blocks, offset, ratio, scale, kv_cache, s);
}

fn qsaGatherSdpaPrefillI8PrequantImpl(
    q_q: mlx.mlx_array,
    q_s: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    offset: c_int,
    ratio: c_int,
    scale: f32,
    kv_cache_opt: ?*KvPreQuantState,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return qsaGatherSdpaPrefillI8PrequantWithMode(q_q, q_s, k, v, blocks, offset, ratio, scale, null, null, null, null, kv_cache_opt, s);
}

fn qsaGatherSdpaPrefillI8PrequantWithMode(
    q_q: mlx.mlx_array,
    q_s: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    offset: c_int,
    ratio: c_int,
    scale: f32,
    paired_override: ?bool,
    k21_mode_override: ?c_int,
    blk_kv_vec_override: ?bool,
    k21_mirror_override: ?bool,
    kv_cache_opt: ?*KvPreQuantState,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (q_q.ctx == null or q_s.ctx == null or k.ctx == null or v.ctx == null or blocks.ctx == null) return error.InvalidArgument;
    if (mlx.mlx_array_ndim(q_q) != 4 or mlx.mlx_array_ndim(q_s) != 1 or mlx.mlx_array_ndim(k) != 4 or mlx.mlx_array_ndim(v) != 4 or mlx.mlx_array_ndim(blocks) != 3) {
        return error.InvalidShape;
    }
    const qs = mlx.getShape(q_q);
    const ks = mlx.getShape(k);
    const vs = mlx.getShape(v);
    const bs = mlx.getShape(blocks);
    if (qs[0] != 1 or ks[0] != 1 or vs[0] != 1 or bs[0] != 1) return error.InvalidShape;
    if (qs[3] != QSA_HEAD_DIM or ks[3] != QSA_HEAD_DIM or vs[3] != QSA_HEAD_DIM) return error.InvalidShape;
    if (ks[1] <= 0 or vs[1] != ks[1] or ks[2] != vs[2] or @rem(qs[1], ks[1]) != 0) return error.InvalidShape;
    if (bs[1] != qs[2] or ratio <= 0) return error.InvalidShape;
    if (mlx.mlx_array_size(q_s) != qs[1] * qs[2]) return error.InvalidShape;

    const hq = qs[1];
    const hkv = ks[1];
    const seq_len = qs[2];
    const kv_len = ks[2];
    const kb = bs[2];
    const gqa = @divExact(hq, hkv);
    const kv_dt = mlx.mlx_array_dtype(k);
    if (!mlx.streamIsGpu(s) or !sdk.mlx_device.naxAvailable() or ratio != 4 or gqa > 16 or seq_len <= 0 or kv_len <= 0) {
        return error.InvalidArgument;
    }
    if (mlx.mlx_array_dtype(q_q) != .int8 or mlx.mlx_array_dtype(q_s) != .float32 or
        kv_dt != .bfloat16 or mlx.mlx_array_dtype(v) != .bfloat16 or mlx.mlx_array_dtype(blocks) != .int32)
    {
        return error.InvalidArgument;
    }

    return qsaGatherSdpaPrefillI8Core(q_q, q_s, hq, hkv, seq_len, kv_len, kb, gqa, kv_dt, k, v, blocks, offset, ratio, scale, paired_override, null, k21_mode_override, null, null, null, null, blk_kv_vec_override, kv_cache_opt, null, k21_mirror_override, s);
}

fn qsaGatherSdpaPrefillI8Core(
    q_q: mlx.mlx_array,
    q_s: mlx.mlx_array,
    hq: c_int,
    hkv: c_int,
    seq_len: c_int,
    kv_len: c_int,
    kb: c_int,
    gqa: c_int,
    q_dt: mlx.mlx_dtype,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    offset: c_int,
    ratio: c_int,
    scale: f32,
    paired_override: ?bool,
    group4_override: ?bool,
    k21_mode_override: ?c_int,
    k14_mode_override: ?c_int,
    k14_nsg_override: ?c_int,
    k14_grid_mode_override: ?c_int,
    k28_wide_override: ?bool,
    blk_kv_vec_override: ?bool,
    kv_cache_opt: ?*KvPreQuantState,
    kv_zerocopy_override: ?bool,
    k21_mirror_override: ?bool,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const qp = [2]mlx.mlx_array{ q_q, q_s };

    const pair_choice: struct { use_k21: bool, adaptive: c_int } = if (paired_override) |ovr|
        .{ .use_k21 = ovr, .adaptive = 0 }
    else if (qsaAdaptivePairExplicit() orelse false)
        .{ .use_k21 = seq_len >= 2, .adaptive = 1 }
    else if (qsaPairedOverride()) |env_ovr|
        .{ .use_k21 = env_ovr, .adaptive = 0 }
    else if (qsaAdaptivePairEnabled())
        .{ .use_k21 = seq_len >= 2, .adaptive = 1 }
    else
        .{ .use_k21 = false, .adaptive = 0 };

    const use_k28_wide = (k28_wide_override orelse
        (paired_override == null and group4_override == null and k21_mode_override == null and qsaK28WideEnabled())) and
        gqa == 8 and seq_len > 0;
    const use_group4_nax = !use_k28_wide and if (group4_override) |g4|
        (g4 and gqa == 8 and seq_len > 0)
    else
        (paired_override == null and gqa == 8 and seq_len >= 64 and qsaGroup4Enabled());
    const use_paired_nax = !use_k28_wide and !use_group4_nax and gqa == 8 and kb <= 2048 and pair_choice.use_k21;
    const k21_mode_raw = k21_mode_override orelse qsaK21Mode();
    const k21_mode: c_int = if (k21_mode_raw == 13 and kv_len > 65535 * 4)
        11
    else if ((k21_mode_raw == 14 or k21_mode_raw == 17 or k21_mode_raw == 18 or k21_mode_raw == 20) and kv_len > 65535 * 4)
        15
    else
        k21_mode_raw;
    const k14_mode_raw = k14_mode_override orelse qsaK14Mode();
    const k14_mode: c_int = if ((k14_mode_raw == 6 or k14_mode_raw == 8) and (gqa > 8 or hkv <= 0))
        1
    else if ((k14_mode_raw == 11 or k14_mode_raw == 12) and (gqa > 8 or hkv <= 0))
        3
    else
        k14_mode_raw;
    const blk_kv = (use_paired_nax and (k21_mode == 8 or k21_mode == 9 or k21_mode == 11 or k21_mode == 12 or k21_mode == 13 or k21_mode == 14 or k21_mode == 15 or k21_mode == 16 or k21_mode == 17 or k21_mode == 18 or k21_mode == 19 or k21_mode == 20)) or
        (!use_paired_nax and !use_group4_nax and !use_k28_wide and gqa <= 8 and (k14_mode == 11 or k14_mode == 12));
    const blk_kv_vec = use_paired_nax and blk_kv and k21_mode != 18 and (blk_kv_vec_override orelse qsaBlkKvVecOpt() orelse (k21_mode == 19 or k21_mode == 20));

    const kvp = try prepKvStatsAndQuantI8CachedOpt(k, v, hkv, kv_len, offset, blk_kv, blk_kv_vec, q_dt, kv_cache_opt, kv_zerocopy_override orelse qsaKvZerocopyEnabled(), s);
    const k_q = kvp.k_q;
    defer _ = mlx.mlx_array_free(k_q);
    const k_s = kvp.k_s;
    defer _ = mlx.mlx_array_free(k_s);
    const vq = kvp.v_q;
    defer _ = mlx.mlx_array_free(vq);
    const vm = kvp.vm;
    defer _ = mlx.mlx_array_free(vm);

    const blk_in = if (kb > 0) blocks else getDummyBlocks();
    const scale_bits: i32 = @bitCast(scale);
    const params_arr = makeI32Params8(offset, ratio, kv_len, kb, scale_bits, 0, kvp.h_blk_stride, 0);
    defer _ = mlx.mlx_array_free(params_arr);

    if (use_k28_wide) {
        const k28_mode = qsaK28Mode();
        const n_pairs_w: c_int = @divTrunc(seq_len + 1, 2);
        _ = std.c.pthread_mutex_lock(&g_qsa_mu);
        const wide_kern = compileMetalKernel(
            &g_kern_prefill_nax_i8_wide,
            "tnx_qsa_prefill_nax_i8_wide",
            &.{ "q_q", "q_s", "k_q", "k_s", "v_q", "vm", "blocks", "params" },
            &.{"out"},
            QSA_SRC_PREFILL_NAX_I8_WIDE,
            QSA_HDR_NAX,
            false,
        ) catch |err_k| {
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            return err_k;
        };
        const wide_key = PrefillNaxI8WideCfgKey{ .hq = hq, .hkv = hkv, .seq = seq_len, .k28_mode = k28_mode, .dtype = q_dt };
        const wide_cfgs = g_cfg_prefill_nax_i8_wide.get(wide_key) orelse blk_cfg: {
            const cfg_new = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(cfg_new);
                _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            }
            const out_sh = [_]c_int{ 1, hq, seq_len, QSA_HEAD_DIM };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg_new, &out_sh, 4, q_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg_new, n_pairs_w * 64, hkv, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg_new, 64, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg_new, "T", q_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "GQA", gqa));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "K28_MODE", k28_mode));
            try g_cfg_prefill_nax_i8_wide.put(wide_key, .{cfg_new});
            break :blk_cfg .{cfg_new};
        };
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

        const in_arrs = [_]mlx.mlx_array{ qp[0], qp[1], k_q, k_s, vq, vm, blk_in, params_arr };
        const in_vec = mlx.mlx_vector_array_new_data(&in_arrs, in_arrs.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        var out_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(out_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, wide_kern, in_vec, wide_cfgs[0], s));
        if (mlx.mlx_vector_array_size(out_vec) != 1) return error.MetalKernelBadOutputCount;
        var out_arr = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out_arr);
        try mlx.check(mlx.mlx_vector_array_get(&out_arr, out_vec, 0));
        return out_arr;
    }

    if (use_group4_nax) {
        const nsg_g4 = qsaK25Nsg();
        const n_groups4: c_int = @divTrunc(seq_len + 3, 4);
        _ = std.c.pthread_mutex_lock(&g_qsa_mu);
        const group4_kern = compileMetalKernel(
            &g_kern_prefill_nax_i8_group4,
            "tnx_qsa_prefill_nax_i8_group4",
            &.{ "q_q", "q_s", "k_q", "k_s", "v_q", "vm", "blocks", "params" },
            &.{"out"},
            QSA_SRC_PREFILL_NAX_I8_GROUP4,
            QSA_HDR_NAX,
            false,
        ) catch |err_k| {
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            return err_k;
        };
        const g4_key = PrefillNaxI8Group4CfgKey{ .hq = hq, .hkv = hkv, .seq = seq_len, .nsg = nsg_g4, .dtype = q_dt };
        const g4_cfgs = g_cfg_prefill_nax_i8_group4.get(g4_key) orelse blk_cfg: {
            const cfg_new = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(cfg_new);
                _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            }
            const out_sh = [_]c_int{ 1, hq, seq_len, QSA_HEAD_DIM };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg_new, &out_sh, 4, q_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg_new, n_groups4 * nsg_g4 * 32, hkv, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg_new, nsg_g4 * 32, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg_new, "T", q_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "K25_NSG", nsg_g4));
            try g_cfg_prefill_nax_i8_group4.put(g4_key, .{cfg_new});
            break :blk_cfg .{cfg_new};
        };
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

        const in_arrs = [_]mlx.mlx_array{ qp[0], qp[1], k_q, k_s, vq, vm, blk_in, params_arr };
        const in_vec = mlx.mlx_vector_array_new_data(&in_arrs, in_arrs.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        var out_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(out_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, group4_kern, in_vec, g4_cfgs[0], s));
        if (mlx.mlx_vector_array_size(out_vec) != 1) return error.MetalKernelBadOutputCount;
        var out_arr = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out_arr);
        try mlx.check(mlx.mlx_vector_array_get(&out_arr, out_vec, 0));
        return out_arr;
    }

    if (use_paired_nax) {
        const topk_cap: c_int = if (kb <= 64) 64 else if (kb <= 128) 128 else if (kb <= 256) 256 else if (kb <= 512) 512 else if (kb <= 1024) 1024 else 2048;
        const n_pairs: c_int = if (k21_mode == 17) @divTrunc(seq_len + 3, 4) else @divTrunc(seq_len + 1, 2);
        _ = std.c.pthread_mutex_lock(&g_qsa_mu);
        const paired_kern = compileMetalKernel(
            &g_kern_prefill_nax_i8_paired,
            "tnx_qsa_prefill_nax_i8_paired",
            &.{ "q_q", "q_s", "k_q", "k_s", "v_q", "vm", "blocks", "params" },
            &.{"out"},
            QSA_SRC_PREFILL_NAX_I8_PAIRED,
            QSA_HDR_NAX,
            false,
        ) catch |err_k| {
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            return err_k;
        };
        const adaptive_pair = pair_choice.adaptive;
        const pair_thresh = qsaPairThresh();
        const k21_mirror = (k21_mode == 11 or k21_mode == 15 or k21_mode == 19 or k21_mode == 20) and (k21_mirror_override orelse qsaK21MirrorOpt() orelse (k21_mode == 19 or k21_mode == 20));
        const nsg_p: c_int = if (k21_mode == 2 or k21_mode == 9 or k21_mode == 10 or k21_mode == 11 or k21_mode == 12 or k21_mode == 13 or k21_mode == 14 or k21_mode == 15 or k21_mode == 16 or k21_mode == 17 or k21_mode == 19) 4 else 2;
        const xchg_i16 = qsaXchgI16Mode();
        const paired_key = PrefillNaxI8PairedCfgKey{ .hq = hq, .hkv = hkv, .seq = seq_len, .topk_cap = topk_cap, .k21_mode = k21_mode, .adaptive_pair = adaptive_pair, .pair_thresh = pair_thresh, .blk_kv_vec = blk_kv_vec, .k21_mirror = k21_mirror, .xchg_i16 = xchg_i16, .dtype = q_dt };
        const paired_cfgs = g_cfg_prefill_nax_i8_paired.get(paired_key) orelse blk_cfg: {
            const cfg_new = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(cfg_new);
                _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            }
            const out_sh = [_]c_int{ 1, hq, seq_len, QSA_HEAD_DIM };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg_new, &out_sh, 4, q_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg_new, n_pairs * nsg_p * 32, hkv, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg_new, nsg_p * 32, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg_new, "T", q_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "GQA", gqa));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "TOPK_CAP", topk_cap));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "K21_MODE", k21_mode));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "ADAPTIVE_PAIR", adaptive_pair));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "PAIR_THRESH", pair_thresh));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "BLK_KV_VEC", @intFromBool(blk_kv_vec)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "K21_MIRROR", @intFromBool(k21_mirror)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "XCHG_I16", xchg_i16));
            try g_cfg_prefill_nax_i8_paired.put(paired_key, .{cfg_new});
            break :blk_cfg .{cfg_new};
        };
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

        const in_arrs = [_]mlx.mlx_array{ qp[0], qp[1], k_q, k_s, vq, vm, blk_in, params_arr };
        const in_vec = mlx.mlx_vector_array_new_data(&in_arrs, in_arrs.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        var out_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(out_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, paired_kern, in_vec, paired_cfgs[0], s));
        if (mlx.mlx_vector_array_size(out_vec) != 1) return error.MetalKernelBadOutputCount;
        var out_arr = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out_arr);
        try mlx.check(mlx.mlx_vector_array_get(&out_arr, out_vec, 0));
        return out_arr;
    }

    _ = std.c.pthread_mutex_lock(&g_qsa_mu);
    const nax_kern = compileMetalKernel(
        &g_kern_prefill_nax_i8,
        "tnx_qsa_prefill_nax_i8",
        &.{ "q_q", "q_s", "k_q", "k_s", "v_q", "vm", "blocks", "params" },
        &.{"out"},
        QSA_SRC_PREFILL_NAX_I8,
        QSA_HDR_NAX,
        false,
    ) catch |err_k| {
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        return err_k;
    };
    const k14_nsg: c_int = if (k14_mode == 6) (k14_nsg_override orelse qsaK14Nsg()) else 2;
    const k14_grid_mode_raw = k14_grid_mode_override orelse qsaK14GridMode();
    const k14_grid_mode: c_int = if (k14_grid_mode_raw == 1) 1 else 0;
    const nax_key = PrefillNaxI8CfgKey{ .hq = hq, .hkv = hkv, .seq = seq_len, .gqa = gqa, .k14_mode = k14_mode, .k14_nsg = k14_nsg, .k14_grid_mode = k14_grid_mode, .dtype = q_dt };
    const nax_cfgs = g_cfg_prefill_nax_i8.get(nax_key) orelse blk_cfg: {
        const cfg_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(cfg_new);
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        }
        const nsg: c_int = if (k14_mode == 8 or k14_mode == 12) 4 else if (k14_mode == 6) k14_nsg else 2;
        const n_tg_x: c_int = if (k14_mode == 6) @divTrunc(seq_len + nsg - 1, nsg) else seq_len;
        const tpg: c_int = nsg * 32;
        const grid_x: c_int = if (k14_grid_mode == 1) (@min(n_tg_x, @as(c_int, 16)) * tpg) else (n_tg_x * tpg);
        const grid_y: c_int = if (k14_grid_mode == 1) @divTrunc(n_tg_x + 15, 16) else hkv;
        const grid_z: c_int = if (k14_grid_mode == 1) hkv else 1;
        const out_sh = [_]c_int{ 1, hq, seq_len, QSA_HEAD_DIM };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg_new, &out_sh, 4, q_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg_new, grid_x, grid_y, grid_z));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg_new, tpg, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg_new, "T", q_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "GQA", gqa));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "K14_MODE", k14_mode));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "K14_NSG", k14_nsg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "K14_GRID_MODE", k14_grid_mode));
        try g_cfg_prefill_nax_i8.put(nax_key, .{cfg_new});
        break :blk_cfg .{cfg_new};
    };
    _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

    const in_arrs = [_]mlx.mlx_array{ qp[0], qp[1], k_q, k_s, vq, vm, blk_in, params_arr };
    const in_vec = mlx.mlx_vector_array_new_data(&in_arrs, in_arrs.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, nax_kern, in_vec, nax_cfgs[0], s));
    if (mlx.mlx_vector_array_size(out_vec) != 1) return error.MetalKernelBadOutputCount;
    var out_arr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_arr);
    try mlx.check(mlx.mlx_vector_array_get(&out_arr, out_vec, 0));
    return out_arr;
}

/// Paired 2-query dense causal NAX INT8 QK + INT8 PV SDPA prefill (`QSA_KERNEL 27` / `QSA_KERNEL 29`,
/// `tnx_qsa_dense_causal_nax_i8_paired` or `tnx_qsa_dense_causal_nax_i8_v2` when `TNX_QSA_K27_V2=1`)
/// specialized for `GQA = 8`, `D = 256`, `batch = 1`.
/// Reuses `kvstats` + `kvprep_256` (handling strided `KvView` directly without copying K/V)
/// and `quantRows` on `q`, returning `[1, hq, qL, 256]` in `q`'s dtype, or `null` if preconditions fail.
pub fn denseCausalSdpaPrefillI8(
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    offset: c_int,
    scale: f32,
    s: mlx.mlx_stream,
) !?mlx.mlx_array {
    return denseCausalSdpaPrefillI8WithMode(q, k, v, offset, scale, null, null, null, s);
}

fn denseCausalSdpaPrefillI8WithMode(
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    offset: c_int,
    scale: f32,
    k27_v2_override: ?bool,
    k27_nsg_override: ?c_int,
    k27_mode_override: ?c_int,
    s: mlx.mlx_stream,
) !?mlx.mlx_array {
    if (q.ctx == null or k.ctx == null or v.ctx == null) return null;
    if (!mlx.streamIsGpu(s) or !sdk.mlx_device.naxAvailable()) return null;
    if (mlx.mlx_array_ndim(q) != 4 or mlx.mlx_array_ndim(k) != 4 or mlx.mlx_array_ndim(v) != 4) return null;

    const qs = mlx.getShape(q);
    const ks = mlx.getShape(k);
    const vs = mlx.getShape(v);
    if (qs[0] != 1 or ks[0] != 1 or vs[0] != 1) return null;
    if (qs[3] != QSA_HEAD_DIM or ks[3] != QSA_HEAD_DIM or vs[3] != QSA_HEAD_DIM) return null;

    const hq = qs[1];
    const hkv = ks[1];
    const seq_len = qs[2];
    const kv_len = ks[2];
    if (hkv <= 0 or vs[1] != hkv or vs[2] != kv_len or hq != 8 * hkv) return null;
    if (seq_len < 2 or kv_len <= 0 or offset < 0 or offset + seq_len > kv_len) return null;

    const q_dt = mlx.mlx_array_dtype(q);
    if ((q_dt != .bfloat16 and q_dt != .float16) or mlx.mlx_array_dtype(k) != q_dt or mlx.mlx_array_dtype(v) != q_dt) return null;

    const qp = try int8_attn.quantRows(q, 1, null, 1e-20, true, true, s);
    defer for (qp) |a| {
        _ = mlx.mlx_array_free(a);
    };

    return try denseCausalSdpaPrefillI8Core(qp[0], qp[1], hq, hkv, seq_len, kv_len, q_dt, k, v, offset, scale, k27_v2_override, k27_nsg_override, k27_mode_override, s);
}

/// Prequantized dense causal NAX INT8 SDPA prefill accepting `q_q [1, hq, qL, 256] int8`
/// and `q_s [hq * qL] f32` directly (skipping `quantRows(q)`).
pub fn denseCausalSdpaPrefillI8Prequant(
    q_q: mlx.mlx_array,
    q_s: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    offset: c_int,
    scale: f32,
    s: mlx.mlx_stream,
) !?mlx.mlx_array {
    if (q_q.ctx == null or q_s.ctx == null or k.ctx == null or v.ctx == null) return null;
    if (!mlx.streamIsGpu(s) or !sdk.mlx_device.naxAvailable()) return null;
    if (mlx.mlx_array_ndim(q_q) != 4 or mlx.mlx_array_ndim(q_s) != 1 or mlx.mlx_array_ndim(k) != 4 or mlx.mlx_array_ndim(v) != 4) return null;

    const qs = mlx.getShape(q_q);
    const ks = mlx.getShape(k);
    const vs = mlx.getShape(v);
    if (qs[0] != 1 or ks[0] != 1 or vs[0] != 1) return null;
    if (qs[3] != QSA_HEAD_DIM or ks[3] != QSA_HEAD_DIM or vs[3] != QSA_HEAD_DIM) return null;

    const hq = qs[1];
    const hkv = ks[1];
    const seq_len = qs[2];
    const kv_len = ks[2];
    if (hkv <= 0 or vs[1] != hkv or vs[2] != kv_len or hq != 8 * hkv) return null;
    if (seq_len < 2 or kv_len <= 0 or offset < 0 or offset + seq_len > kv_len) return null;
    if (mlx.mlx_array_size(q_s) != hq * seq_len) return null;

    const kv_dt = mlx.mlx_array_dtype(k);
    if (mlx.mlx_array_dtype(q_q) != .int8 or mlx.mlx_array_dtype(q_s) != .float32) return null;
    if ((kv_dt != .bfloat16 and kv_dt != .float16) or mlx.mlx_array_dtype(v) != kv_dt) return null;

    return try denseCausalSdpaPrefillI8Core(q_q, q_s, hq, hkv, seq_len, kv_len, kv_dt, k, v, offset, scale, null, null, null, s);
}

fn denseCausalSdpaPrefillI8Core(
    q_q: mlx.mlx_array,
    q_s: mlx.mlx_array,
    hq: c_int,
    hkv: c_int,
    seq_len: c_int,
    kv_len: c_int,
    q_dt: mlx.mlx_dtype,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    offset: c_int,
    scale: f32,
    k27_v2_override: ?bool,
    k27_nsg_override: ?c_int,
    k27_mode_override: ?c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const kvp = try prepKvStatsAndQuantI8(k, v, hkv, kv_len, false, false, q_dt, s);
    defer {
        _ = mlx.mlx_array_free(kvp.k_q);
        _ = mlx.mlx_array_free(kvp.k_s);
        _ = mlx.mlx_array_free(kvp.v_q);
        _ = mlx.mlx_array_free(kvp.vm);
    }

    const scale_bits: i32 = @bitCast(scale);
    const params_arr = makeI32Params(offset, kv_len, scale_bits, 0, 0, 0);
    defer _ = mlx.mlx_array_free(params_arr);

    const use_v2 = k27_v2_override orelse qsaK27V2Enabled();
    if (use_v2) {
        const nsg = k27_nsg_override orelse qsaK27Nsg();
        const n_tq: c_int = @divTrunc(seq_len + nsg - 1, nsg);
        _ = std.c.pthread_mutex_lock(&g_qsa_mu);
        const kern_v2 = compileMetalKernel(
            &g_kern_dense_causal_nax_i8_v2,
            "tnx_qsa_dense_causal_nax_i8_v2",
            &.{ "q_q", "q_s", "k_q", "k_s", "v_q", "vm", "params" },
            &.{"out"},
            QSA_SRC_DENSE_CAUSAL_NAX_I8_V2,
            QSA_HDR_NAX,
            false,
        ) catch |err_k| {
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            return err_k;
        };
        const cfg_key_v2 = DenseCausalNaxI8V2CfgKey{ .hq = hq, .hkv = hkv, .seq = seq_len, .nsg = nsg, .dtype = q_dt };
        const cfgs_v2 = g_cfg_dense_causal_nax_i8_v2.get(cfg_key_v2) orelse blk_cfg: {
            const cfg_new = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(cfg_new);
                _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            }
            const out_sh = [_]c_int{ 1, hq, seq_len, QSA_HEAD_DIM };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg_new, &out_sh, 4, q_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg_new, n_tq * nsg * 32, hkv, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg_new, nsg * 32, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg_new, "T", q_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "GQA", 8));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "K27_NSG", nsg));
            try g_cfg_dense_causal_nax_i8_v2.put(cfg_key_v2, .{cfg_new});
            break :blk_cfg .{cfg_new};
        };
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

        const in_arrs = [_]mlx.mlx_array{ q_q, q_s, kvp.k_q, kvp.k_s, kvp.v_q, kvp.vm, params_arr };
        const in_vec = mlx.mlx_vector_array_new_data(&in_arrs, in_arrs.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        var out_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(out_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern_v2, in_vec, cfgs_v2[0], s));
        if (mlx.mlx_vector_array_size(out_vec) != 1) return error.MetalKernelBadOutputCount;
        var out_arr = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out_arr);
        try mlx.check(mlx.mlx_vector_array_get(&out_arr, out_vec, 0));
        return out_arr;
    }

    const n_pairs: c_int = @divTrunc(seq_len + 1, 2);
    _ = std.c.pthread_mutex_lock(&g_qsa_mu);
    const kern = compileMetalKernel(
        &g_kern_dense_causal_nax_i8_paired,
        "tnx_qsa_dense_causal_nax_i8_paired",
        &.{ "q_q", "q_s", "k_q", "k_s", "v_q", "vm", "params" },
        &.{"out"},
        QSA_SRC_DENSE_CAUSAL_NAX_I8_PAIRED,
        QSA_HDR_NAX,
        false,
    ) catch |err_k| {
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        return err_k;
    };
    const k27_mode = k27_mode_override orelse qsaK27Mode();
    const xchg_i16 = qsaXchgI16Mode();
    const cfg_key = DenseCausalNaxI8CfgKey{ .hq = hq, .hkv = hkv, .seq = seq_len, .k27_mode = k27_mode, .xchg_i16 = xchg_i16, .dtype = q_dt };
    const cfgs = g_cfg_dense_causal_nax_i8_paired.get(cfg_key) orelse blk_cfg: {
        const cfg_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(cfg_new);
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        }
        const out_sh = [_]c_int{ 1, hq, seq_len, QSA_HEAD_DIM };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg_new, &out_sh, 4, q_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg_new, n_pairs * 64, hkv, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg_new, 64, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg_new, "T", q_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "GQA", 8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "K27_MODE", k27_mode));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_new, "XCHG_I16", xchg_i16));
        try g_cfg_dense_causal_nax_i8_paired.put(cfg_key, .{cfg_new});
        break :blk_cfg .{cfg_new};
    };
    _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

    const in_arrs = [_]mlx.mlx_array{ q_q, q_s, kvp.k_q, kvp.k_s, kvp.v_q, kvp.vm, params_arr };
    const in_vec = mlx.mlx_vector_array_new_data(&in_arrs, in_arrs.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, cfgs[0], s));
    if (mlx.mlx_vector_array_size(out_vec) != 1) return error.MetalKernelBadOutputCount;
    var out_arr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_arr);
    try mlx.check(mlx.mlx_vector_array_get(&out_arr, out_vec, 0));
    return out_arr;
}

/// Prewarm the `K27` (`denseCausalSdpaPrefillI8`) Metal PSO on GPU startup so the first
/// `S >= 4096` prefill request avoids cold JIT compilation latency.
pub fn prewarmDenseCausalI8(st: mlx.mlx_stream) void {
    if (!mlx.streamIsGpu(st) or !sdk.mlx_device.naxAvailable()) return;
    if (g_dense_causal_prewarmed.swap(true, .acq_rel)) return;
    const q_pw = emptyZeros(&[_]c_int{ 1, 16, 64, QSA_HEAD_DIM }, .bfloat16, st) catch return;
    defer _ = mlx.mlx_array_free(q_pw);
    const k_pw = emptyZeros(&[_]c_int{ 1, 2, 64, QSA_HEAD_DIM }, .bfloat16, st) catch return;
    defer _ = mlx.mlx_array_free(k_pw);
    const v_pw = emptyZeros(&[_]c_int{ 1, 2, 64, QSA_HEAD_DIM }, .bfloat16, st) catch return;
    defer _ = mlx.mlx_array_free(v_pw);
    const out_pw_opt = denseCausalSdpaPrefillI8(q_pw, k_pw, v_pw, 0, 1.0 / 16.0, st) catch return;
    const out_pw = out_pw_opt orelse return;
    defer _ = mlx.mlx_array_free(out_pw);
    const ev_pw = mlx.mlx_vector_array_new_data(&.{out_pw}, 1);
    defer _ = mlx.mlx_vector_array_free(ev_pw);
    _ = mlx.mlx_eval(ev_pw);
}

/// Prewarm QSA prefill Metal PSOs (`K26`, `K12` at `offset=0/8192`, `K2` for `nb=2048/4096/4431`,
/// `K14`/`K21` at `offset=0/8192` with `topk=512` + `K22`/`K23`/`K24` + `quantRows`,
/// and `K19` when `MLX_SERVE_QWEN4_QSA_K19_PREFILL=1`) on tiny dummy tensors during model load.
pub fn prewarmQsaPrefill(st: mlx.mlx_stream) void {
    if (!mlx.streamIsGpu(st) or !sdk.mlx_device.naxAvailable()) return;
    if (g_qsa_prefill_prewarmed.swap(true, .acq_rel)) return;

    const hq_pw: c_int = 16;
    const hkv_pw: c_int = 2;
    const s_pw: c_int = 64;
    const s_k12_pw: c_int = 128;
    const kv_pw: c_int = 256;
    const topk_pw: c_int = 512;
    const ratio_pw: c_int = 4;

    // 1. K26: attnPrefillQkvPrep (S=64, hq=16, hkv=2, offset=0)
    const qp_pw = emptyZeros(&[_]c_int{ 1, s_pw, hq_pw * 512 }, .bfloat16, st) catch return;
    defer _ = mlx.mlx_array_free(qp_pw);
    const kp_pw = emptyZeros(&[_]c_int{ 1, s_pw, hkv_pw * QSA_HEAD_DIM }, .bfloat16, st) catch return;
    defer _ = mlx.mlx_array_free(kp_pw);
    const vp_pw = emptyZeros(&[_]c_int{ 1, s_pw, hkv_pw * QSA_HEAD_DIM }, .bfloat16, st) catch return;
    defer _ = mlx.mlx_array_free(vp_pw);
    const qw_pw = emptyZeros(&[_]c_int{QSA_HEAD_DIM}, .bfloat16, st) catch return;
    defer _ = mlx.mlx_array_free(qw_pw);
    const kw_pw = emptyZeros(&[_]c_int{QSA_HEAD_DIM}, .bfloat16, st) catch return;
    defer _ = mlx.mlx_array_free(kw_pw);
    var k26_pw = attnPrefillQkvPrep(qp_pw, kp_pw, vp_pw, qw_pw, kw_pw, hq_pw, hkv_pw, s_pw, 0, 64, 10000000.0, 1e-6, st) catch null;
    defer if (k26_pw) |*o_pw| o_pw.deinit();

    var k26q_pw: ?AttnPrefillQkvQuantOut = if (std.c.getenv("MLX_SERVE_QWEN4_ATTN_K26_QUANT")) |v_env|
        (if (v_env[0] == '1') attnPrefillQkvPrepQuant(qp_pw, kp_pw, vp_pw, qw_pw, kw_pw, hq_pw, hkv_pw, s_pw, 0, 64, 10000000.0, 1e-6, st) catch null else null)
    else
        null;
    defer if (k26q_pw) |*o_qpw| o_qpw.deinit();

    // 2. K12 / K32: qsaScoreFusedI8Causal or qsaScoreSelectFusedI8
    const q_idx_pw = emptyZeros(&[_]c_int{ 1, QSA_IDX_HEADS, s_k12_pw, QSA_IDX_DIM }, .bfloat16, st) catch return;
    defer _ = mlx.mlx_array_free(q_idx_pw);
    const p_idx_2k_pw = emptyZeros(&[_]c_int{ 1, 2048, QSA_IDX_DIM }, .bfloat16, st) catch return;
    defer _ = mlx.mlx_array_free(p_idx_2k_pw);
    const p_idx_4k_pw = emptyZeros(&[_]c_int{ 1, 4096, QSA_IDX_DIM }, .bfloat16, st) catch return;
    defer _ = mlx.mlx_array_free(p_idx_4k_pw);
    const sc12_c1_pw = qsaScoreFusedI8Causal(q_idx_pw, p_idx_2k_pw, 0, ratio_pw, .float16, st) catch return;
    defer _ = mlx.mlx_array_free(sc12_c1_pw);
    const sc12_c2_pw = qsaScoreFusedI8Causal(q_idx_pw, p_idx_4k_pw, 8192, ratio_pw, .float16, st) catch return;
    defer _ = mlx.mlx_array_free(sc12_c2_pw);

    var k32_pw1: mlx.mlx_array = .{ .ctx = null };
    defer if (k32_pw1.ctx != null) {
        _ = mlx.mlx_array_free(k32_pw1);
    };
    var k32_pw2: mlx.mlx_array = .{ .ctx = null };
    defer if (k32_pw2.ctx != null) {
        _ = mlx.mlx_array_free(k32_pw2);
    };
    if (std.c.getenv("MLX_SERVE_QWEN4_QSA_SCORE_SELECT_FUSED")) |v_k32| {
        if (v_k32[0] == '1') {
            k32_pw1 = qsaScoreSelectFusedI8(q_idx_pw, p_idx_2k_pw, 8192, ratio_pw, topk_pw, st) catch .{ .ctx = null };
            k32_pw2 = qsaScoreSelectFusedI8(q_idx_pw, p_idx_4k_pw, 8192, ratio_pw, topk_pw, st) catch .{ .ctx = null };
        }
    }

    // Optional K19 prefill PSO when enabled
    var k19_pw: mlx.mlx_array = .{ .ctx = null };
    defer if (k19_pw.ctx != null) {
        _ = mlx.mlx_array_free(k19_pw);
    };
    if (std.c.getenv("MLX_SERVE_QWEN4_QSA_K19_PREFILL")) |v_k19| {
        if (v_k19[0] == '1') {
            const qk19_pw = emptyZeros(&[_]c_int{ 1, s_pw, QSA_IDX_HEADS * QSA_IDX_DIM }, .bfloat16, st) catch return;
            defer _ = mlx.mlx_array_free(qk19_pw);
            const qn19_pw = emptyZeros(&[_]c_int{QSA_IDX_DIM}, .bfloat16, st) catch return;
            defer _ = mlx.mlx_array_free(qn19_pw);
            k19_pw = qsaPrepIdxQOffset(qk19_pw, qn19_pw, 0, s_pw, 64, 10000000.0, 1e-6, st) catch .{ .ctx = null };
        }
    }

    // 3. K2: qsaSelectTopBlocks (.float16 scores, covering C1 offset=0/nb=1024/2048, C2 offset=8192/nb=4096, C3 offset=17724/nb=4431)
    const sc2_1k_pw = emptyZeros(&[_]c_int{ 1, 256, 1024 }, .float16, st) catch return;
    defer _ = mlx.mlx_array_free(sc2_1k_pw);
    const sc2_c1_pw = emptyZeros(&[_]c_int{ 1, 256, 2048 }, .float16, st) catch return;
    defer _ = mlx.mlx_array_free(sc2_c1_pw);
    const sc2_c2_pw = emptyZeros(&[_]c_int{ 1, 256, 4096 }, .float16, st) catch return;
    defer _ = mlx.mlx_array_free(sc2_c2_pw);
    const sc2_hi_pw = emptyZeros(&[_]c_int{ 1, 256, 4431 }, .float16, st) catch return;
    defer _ = mlx.mlx_array_free(sc2_hi_pw);
    const blk2_1k_pw = qsaSelectTopBlocks(sc2_1k_pw, 0, 256, 1024, ratio_pw, topk_pw, st) catch return;
    defer _ = mlx.mlx_array_free(blk2_1k_pw);
    const blk2_c1_pw = qsaSelectTopBlocks(sc2_c1_pw, 0, 256, 2048, ratio_pw, topk_pw, st) catch return;
    defer _ = mlx.mlx_array_free(blk2_c1_pw);
    const blk2_c2_pw = qsaSelectTopBlocks(sc2_c2_pw, 8192, 256, 4096, ratio_pw, topk_pw, st) catch return;
    defer _ = mlx.mlx_array_free(blk2_c2_pw);
    const blk2_hi_pw = qsaSelectTopBlocks(sc2_hi_pw, 17724, 256, 4431, ratio_pw, topk_pw, st) catch return;
    defer _ = mlx.mlx_array_free(blk2_hi_pw);

    // 4. K14/K21: qsaGatherSdpaPrefillI8 (hq=16, hkv=2, S=64, kv=256, topk=512, offset=0 & 8192; also prewarms K22/K23/K24 + quantRows(q))
    const q14_pw = emptyZeros(&[_]c_int{ 1, hq_pw, s_pw, QSA_HEAD_DIM }, .bfloat16, st) catch return;
    defer _ = mlx.mlx_array_free(q14_pw);
    const k14_pw = emptyZeros(&[_]c_int{ 1, hkv_pw, kv_pw, QSA_HEAD_DIM }, .bfloat16, st) catch return;
    defer _ = mlx.mlx_array_free(k14_pw);
    const v14_pw = emptyZeros(&[_]c_int{ 1, hkv_pw, kv_pw, QSA_HEAD_DIM }, .bfloat16, st) catch return;
    defer _ = mlx.mlx_array_free(v14_pw);
    const blk14_pw = emptyZeros(&[_]c_int{ 1, s_pw, topk_pw }, .int32, st) catch return;
    defer _ = mlx.mlx_array_free(blk14_pw);
    const out14_c1_pw = qsaGatherSdpaPrefillI8(q14_pw, k14_pw, v14_pw, blk14_pw, 0, ratio_pw, 1.0 / 16.0, st) catch return;
    defer _ = mlx.mlx_array_free(out14_c1_pw);
    const out14_c2_pw = qsaGatherSdpaPrefillI8(q14_pw, k14_pw, v14_pw, blk14_pw, 8192, ratio_pw, 1.0 / 16.0, st) catch return;
    defer _ = mlx.mlx_array_free(out14_c2_pw);

    var ev_arrs: [44]mlx.mlx_array = undefined;
    var ev_n: usize = 0;
    // 5. Optional post-prefill S=1 & S=3 QSA decode/verify PSO prewarm (eliminates cold compile spike on post-prefill token).
    const pw_qsa_dec = if (std.c.getenv("MLX_SERVE_QWEN4_PREWARM_QSA_DEC")) |v_dec| v_dec[0] == '1' else false;
    var dec_qidx1: mlx.mlx_array = .{ .ctx = null };
    defer if (dec_qidx1.ctx != null) {
        _ = mlx.mlx_array_free(dec_qidx1);
    };
    var dec_qidx3: mlx.mlx_array = .{ .ctx = null };
    defer if (dec_qidx3.ctx != null) {
        _ = mlx.mlx_array_free(dec_qidx3);
    };
    if (pw_qsa_dec) {
        const qk_d3 = emptyZeros(&[_]c_int{ 1, 3, QSA_IDX_HEADS * QSA_IDX_DIM }, .bfloat16, st) catch null;
        defer if (qk_d3) |a| {
            _ = mlx.mlx_array_free(a);
        };
        const qn_d = emptyZeros(&[_]c_int{QSA_IDX_DIM}, .bfloat16, st) catch null;
        defer if (qn_d) |a| {
            _ = mlx.mlx_array_free(a);
        };
        const pooled_bf = emptyZeros(&[_]c_int{ 1, 4431, QSA_IDX_DIM }, .bfloat16, st) catch null;
        defer if (pooled_bf) |a| {
            _ = mlx.mlx_array_free(a);
        };
        if (qk_d3 != null and qn_d != null) {
            const p1_vals = [_]i32{17724};
            const p3_vals = [_]i32{ 17724, 17725, 17726 };
            const pos1 = mlx.mlx_array_new_data(&p1_vals, &[_]c_int{1}, 1, .int32);
            defer _ = mlx.mlx_array_free(pos1);
            const pos3 = mlx.mlx_array_new_data(&p3_vals, &[_]c_int{3}, 1, .int32);
            defer _ = mlx.mlx_array_free(pos3);
            if (qsaPrepIdxQ(qk_d3.?, qn_d.?, pos1, 1, 64, 10000000.0, 1e-6, st) catch null) |out_i1| {
                dec_qidx1 = out_i1;
                if (qsaScoreFusedI8Causal(dec_qidx1, p_idx_4k_pw, 17724, ratio_pw, .float16, st) catch null) |sc_d1| {
                    ev_arrs[ev_n] = sc_d1;
                    ev_n += 1;
                }
                if (pooled_bf) |pbf| {
                    if (qsaScoreFused(dec_qidx1, pbf, st) catch null) |sc_f32_d1| {
                        ev_arrs[ev_n] = sc_f32_d1;
                        ev_n += 1;
                    }
                }
            }
            if (qsaPrepIdxQ(qk_d3.?, qn_d.?, pos3, 3, 64, 10000000.0, 1e-6, st) catch null) |out_i3| {
                dec_qidx3 = out_i3;
                if (qsaScoreFusedI8Causal(dec_qidx3, p_idx_4k_pw, 17724, ratio_pw, .float16, st) catch null) |sc_d3| {
                    ev_arrs[ev_n] = sc_d3;
                    ev_n += 1;
                }
                if (pooled_bf) |pbf| {
                    if (qsaScoreFused(dec_qidx3, pbf, st) catch null) |sc_f32_d3| {
                        ev_arrs[ev_n] = sc_f32_d3;
                        ev_n += 1;
                    }
                }
            }
        }
        const sc_s1 = emptyZeros(&[_]c_int{ 1, 1, 4431 }, .float16, st) catch null;
        defer if (sc_s1) |a| {
            _ = mlx.mlx_array_free(a);
        };
        const sc_s3 = emptyZeros(&[_]c_int{ 1, 3, 4431 }, .float16, st) catch null;
        defer if (sc_s3) |a| {
            _ = mlx.mlx_array_free(a);
        };
        const sc_f32_s1 = emptyZeros(&[_]c_int{ 1, 1, 4431 }, .float32, st) catch null;
        defer if (sc_f32_s1) |a| {
            _ = mlx.mlx_array_free(a);
        };
        const sc_f32_s3 = emptyZeros(&[_]c_int{ 1, 3, 4431 }, .float32, st) catch null;
        defer if (sc_f32_s3) |a| {
            _ = mlx.mlx_array_free(a);
        };
        if (sc_s1) |s1| {
            if (qsaSelectTopBlocks(s1, 17724, 1, 4431, ratio_pw, topk_pw, st) catch null) |b1| {
                ev_arrs[ev_n] = b1;
                ev_n += 1;
            }
        }
        if (sc_s3) |s3| {
            if (qsaSelectTopBlocks(s3, 17724, 3, 4431, ratio_pw, topk_pw, st) catch null) |b3| {
                ev_arrs[ev_n] = b3;
                ev_n += 1;
            }
        }
        if (sc_f32_s1) |s1| {
            if (qsaSelectTopBlocks(s1, 17724, 1, 4431, ratio_pw, topk_pw, st) catch null) |b1| {
                ev_arrs[ev_n] = b1;
                ev_n += 1;
            }
        }
        if (sc_f32_s3) |s3| {
            if (qsaSelectTopBlocks(s3, 17724, 3, 4431, ratio_pw, topk_pw, st) catch null) |b3| {
                ev_arrs[ev_n] = b3;
                ev_n += 1;
            }
        }
        const q_dec1 = emptyZeros(&[_]c_int{ 1, hq_pw, 1, QSA_HEAD_DIM }, .bfloat16, st) catch null;
        defer if (q_dec1) |a| {
            _ = mlx.mlx_array_free(a);
        };
        const q_dec3 = emptyZeros(&[_]c_int{ 1, hq_pw, 3, QSA_HEAD_DIM }, .bfloat16, st) catch null;
        defer if (q_dec3) |a| {
            _ = mlx.mlx_array_free(a);
        };
        const k_dec = emptyZeros(&[_]c_int{ 1, hkv_pw, 2504, QSA_HEAD_DIM }, .bfloat16, st) catch null;
        defer if (k_dec) |a| {
            _ = mlx.mlx_array_free(a);
        };
        const v_dec = emptyZeros(&[_]c_int{ 1, hkv_pw, 2504, QSA_HEAD_DIM }, .bfloat16, st) catch null;
        defer if (v_dec) |a| {
            _ = mlx.mlx_array_free(a);
        };
        const blk_d1 = emptyZeros(&[_]c_int{ 1, 1, topk_pw }, .int32, st) catch null;
        defer if (blk_d1) |a| {
            _ = mlx.mlx_array_free(a);
        };
        const blk_d3 = emptyZeros(&[_]c_int{ 1, 3, topk_pw }, .int32, st) catch null;
        defer if (blk_d3) |a| {
            _ = mlx.mlx_array_free(a);
        };
        if (k_dec != null and v_dec != null) {
            if (q_dec1 != null and blk_d1 != null) {
                if (qsaGatherSdpaDecode(q_dec1.?, k_dec.?, v_dec.?, blk_d1.?, 2500, ratio_pw, 1.0 / 16.0, st) catch null) |sd1_64| {
                    ev_arrs[ev_n] = sd1_64;
                    ev_n += 1;
                }
                if (qsaGatherSdpaDecode(q_dec1.?, k_dec.?, v_dec.?, blk_d1.?, 2501, ratio_pw, 1.0 / 16.0, st) catch null) |sd1_65| {
                    ev_arrs[ev_n] = sd1_65;
                    ev_n += 1;
                }
            }
            if (q_dec3 != null and blk_d3 != null) {
                if (qsaGatherSdpaDecode(q_dec3.?, k_dec.?, v_dec.?, blk_d3.?, 2500, ratio_pw, 1.0 / 16.0, st) catch null) |sd3_64| {
                    ev_arrs[ev_n] = sd3_64;
                    ev_n += 1;
                }
                if (qsaGatherSdpaDecode(q_dec3.?, k_dec.?, v_dec.?, blk_d3.?, 2501, ratio_pw, 1.0 / 16.0, st) catch null) |sd3_65| {
                    ev_arrs[ev_n] = sd3_65;
                    ev_n += 1;
                }
            }
        }
    }
    const n_pw_base = ev_n;
    defer for (ev_arrs[0..n_pw_base]) |arr_d| {
        _ = mlx.mlx_array_free(arr_d);
    };

    if (k26_pw) |o_pw| {
        ev_arrs[ev_n] = o_pw.q_rope;
        ev_n += 1;
        ev_arrs[ev_n] = o_pw.k_rope;
        ev_n += 1;
        ev_arrs[ev_n] = o_pw.v_t;
        ev_n += 1;
    }
    if (k26q_pw) |o_qpw| {
        ev_arrs[ev_n] = o_qpw.q_q;
        ev_n += 1;
        ev_arrs[ev_n] = o_qpw.q_s;
        ev_n += 1;
    }
    ev_arrs[ev_n] = sc12_c1_pw;
    ev_n += 1;
    ev_arrs[ev_n] = sc12_c2_pw;
    ev_n += 1;
    if (k19_pw.ctx != null) {
        ev_arrs[ev_n] = k19_pw;
        ev_n += 1;
    }
    ev_arrs[ev_n] = blk2_1k_pw;
    ev_n += 1;
    ev_arrs[ev_n] = blk2_c1_pw;
    ev_n += 1;
    ev_arrs[ev_n] = blk2_c2_pw;
    ev_n += 1;
    ev_arrs[ev_n] = blk2_hi_pw;
    ev_n += 1;
    ev_arrs[ev_n] = out14_c1_pw;
    ev_n += 1;
    ev_arrs[ev_n] = out14_c2_pw;
    ev_n += 1;

    const ev_pw = mlx.mlx_vector_array_new_data(&ev_arrs, ev_n);
    defer _ = mlx.mlx_vector_array_free(ev_pw);
    _ = mlx.mlx_eval(ev_pw);
}

pub const AttnPrefillQkvOut = struct {
    q_rope: mlx.mlx_array, // [1, hq, seq_len, 256]
    k_rope: mlx.mlx_array, // [1, hk, seq_len, 256]
    v_t: mlx.mlx_array, // [1, hk, seq_len, 256]

    pub fn deinit(self: *AttnPrefillQkvOut) void {
        if (self.q_rope.ctx != null) _ = mlx.mlx_array_free(self.q_rope);
        if (self.k_rope.ctx != null) _ = mlx.mlx_array_free(self.k_rope);
        if (self.v_t.ctx != null) _ = mlx.mlx_array_free(self.v_t);
        self.* = .{
            .q_rope = .{ .ctx = null },
            .k_rope = .{ .ctx = null },
            .v_t = .{ .ctx = null },
        };
    }
};

fn isSupportedPrefillNormDt(dt: mlx.mlx_dtype) bool {
    return dt == .bfloat16 or dt == .float16 or dt == .float32;
}

/// Fused prefill Q/K/V prep (`QSA_KERNEL 26`, `tnx_attn_prefill_qkv_prep`):
/// reads possibly-strided `q_proj [1, S, >=hq*512]`, `k_proj [1, S, >=hk*256]`, `v_proj [1, S, >=hk*256]`
/// directly, applies per-head RMSNorm(256) + split-half partial RoPE (`traditional=false`) + transpose on Q and K,
/// and transposes V -> `[1, hk, S, 256]`, replacing 8 MLX dispatches/transposes in `attn.zig` prefill.
pub fn attnPrefillQkvPrep(
    q_proj: mlx.mlx_array,
    k_proj: mlx.mlx_array,
    v_proj: mlx.mlx_array,
    q_norm_w: mlx.mlx_array,
    k_norm_w: mlx.mlx_array,
    hq: c_int,
    hk: c_int,
    seq_len: c_int,
    offset: c_int,
    rope_dims: c_int,
    rope_theta: f32,
    eps: f32,
    s: mlx.mlx_stream,
) !?AttnPrefillQkvOut {
    if (q_proj.ctx == null or k_proj.ctx == null or v_proj.ctx == null or q_norm_w.ctx == null or k_norm_w.ctx == null) return null;
    if (!mlx.streamIsGpu(s) or hq <= 0 or hk <= 0 or seq_len <= 0) return null;
    if (rope_dims < 0 or rope_dims > QSA_HEAD_DIM or @rem(rope_dims, 2) != 0) return null;
    if (mlx.mlx_array_ndim(q_proj) != 3 or mlx.mlx_array_ndim(k_proj) != 3 or mlx.mlx_array_ndim(v_proj) != 3) return null;
    const qs = mlx.getShape(q_proj);
    const ks = mlx.getShape(k_proj);
    const vs = mlx.getShape(v_proj);
    if (qs[0] != 1 or ks[0] != 1 or vs[0] != 1) return null;
    if (qs[1] != seq_len or ks[1] != seq_len or vs[1] != seq_len) return null;
    if (qs[2] < hq * 512 or ks[2] < hk * QSA_HEAD_DIM or vs[2] < hk * QSA_HEAD_DIM) return null;
    if (mlx.mlx_array_ndim(q_norm_w) != 1 or mlx.mlx_array_size(q_norm_w) != QSA_HEAD_DIM) return null;
    if (mlx.mlx_array_ndim(k_norm_w) != 1 or mlx.mlx_array_size(k_norm_w) != QSA_HEAD_DIM) return null;

    const dt = mlx.mlx_array_dtype(q_proj);
    if ((dt != .bfloat16 and dt != .float16) or mlx.mlx_array_dtype(k_proj) != dt or mlx.mlx_array_dtype(v_proj) != dt) return null;
    const qt = mlx.mlx_array_dtype(q_norm_w);
    const kt = mlx.mlx_array_dtype(k_norm_w);
    if (!isSupportedPrefillNormDt(qt) or !isSupportedPrefillNormDt(kt)) return null;

    const theta_bits: i32 = @bitCast(rope_theta);
    const eps_bits: i32 = @bitCast(eps);
    const pvals = [8]i32{ seq_len, offset, rope_dims, theta_bits, eps_bits, hq, hk, 0 };
    const params_arr = mlx.mlx_array_new_data(&pvals, &[_]c_int{8}, 1, .int32);
    defer _ = mlx.mlx_array_free(params_arr);

    _ = std.c.pthread_mutex_lock(&g_qsa_mu);
    const kern = compileMetalKernel(
        &g_kern_attn_prefill_qkv_prep,
        "tnx_attn_prefill_qkv_prep",
        &.{ "q_proj", "k_proj", "v_proj", "qw", "kw", "params" },
        &.{ "oq", "ok", "ov" },
        QSA_SRC_ATTN_PREFILL_QKV_PREP,
        QSA_HDR_STD,
        false,
    ) catch |err_k| {
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        return err_k;
    };
    const key = AttnPrefillQkvCfgKey{ .hq = hq, .hk = hk, .seq = seq_len, .dt = dt, .qt = qt, .kt = kt };
    const cfgs = g_cfg_attn_prefill_qkv_prep.get(key) orelse blk_cfg: {
        const cfg_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(cfg_new);
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        }
        const oq_sh = [_]c_int{ 1, hq, seq_len, QSA_HEAD_DIM };
        const ok_sh = [_]c_int{ 1, hk, seq_len, QSA_HEAD_DIM };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg_new, &oq_sh, 4, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg_new, &ok_sh, 4, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg_new, &ok_sh, 4, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg_new, (hq + 2 * hk) * seq_len * 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg_new, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg_new, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg_new, "QT", qt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg_new, "KT", kt));
        try g_cfg_attn_prefill_qkv_prep.put(key, .{cfg_new});
        break :blk_cfg .{cfg_new};
    };
    _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

    const in_arrs = [_]mlx.mlx_array{ q_proj, k_proj, v_proj, q_norm_w, k_norm_w, params_arr };
    const in_vec = mlx.mlx_vector_array_new_data(&in_arrs, in_arrs.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, cfgs[0], s));
    if (mlx.mlx_vector_array_size(out_vec) != 3) return error.MetalKernelBadOutputCount;

    var out: AttnPrefillQkvOut = .{
        .q_rope = mlx.mlx_array_new(),
        .k_rope = mlx.mlx_array_new(),
        .v_t = mlx.mlx_array_new(),
    };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.q_rope, out_vec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.k_rope, out_vec, 1));
    try mlx.check(mlx.mlx_vector_array_get(&out.v_t, out_vec, 2));
    return out;
}

pub const AttnPrefillQkvQuantOut = struct {
    q_q: mlx.mlx_array, // [1, hq, seq_len, 256] int8
    q_s: mlx.mlx_array, // [hq * seq_len] float32
    k_rope: mlx.mlx_array, // [1, hk, seq_len, 256]
    v_t: mlx.mlx_array, // [1, hk, seq_len, 256]

    pub fn deinit(self: *AttnPrefillQkvQuantOut) void {
        if (self.q_q.ctx != null) _ = mlx.mlx_array_free(self.q_q);
        if (self.q_s.ctx != null) _ = mlx.mlx_array_free(self.q_s);
        if (self.k_rope.ctx != null) _ = mlx.mlx_array_free(self.k_rope);
        if (self.v_t.ctx != null) _ = mlx.mlx_array_free(self.v_t);
        self.* = .{
            .q_q = .{ .ctx = null },
            .q_s = .{ .ctx = null },
            .k_rope = .{ .ctx = null },
            .v_t = .{ .ctx = null },
        };
    }
};

/// Fused prefill Q/K/V prep with in-register Q INT8 quantization (`QSA_KERNEL 26` / `31`):
/// writes `q_q [1, hq, seq_len, 256] int8` + `q_s [hq * seq_len] f32` directly without materializing BF16 `q_rope`.
pub fn attnPrefillQkvPrepQuantMode(
    q_proj: mlx.mlx_array,
    k_proj: mlx.mlx_array,
    v_proj: mlx.mlx_array,
    q_norm_w: mlx.mlx_array,
    k_norm_w: mlx.mlx_array,
    hq: c_int,
    hk: c_int,
    seq_len: c_int,
    offset: c_int,
    rope_dims: c_int,
    rope_theta: f32,
    eps: f32,
    k26_fast_override: ?bool,
    s: mlx.mlx_stream,
) !?AttnPrefillQkvQuantOut {
    if (q_proj.ctx == null or k_proj.ctx == null or v_proj.ctx == null or q_norm_w.ctx == null or k_norm_w.ctx == null) return null;
    if (!mlx.streamIsGpu(s) or !sdk.mlx_device.naxAvailable() or hq <= 0 or hk <= 0 or seq_len <= 0) return null;
    if (rope_dims < 0 or rope_dims > QSA_HEAD_DIM or @rem(rope_dims, 2) != 0) return null;
    if (mlx.mlx_array_ndim(q_proj) != 3 or mlx.mlx_array_ndim(k_proj) != 3 or mlx.mlx_array_ndim(v_proj) != 3) return null;
    const qs = mlx.getShape(q_proj);
    const ks = mlx.getShape(k_proj);
    const vs = mlx.getShape(v_proj);
    if (qs[0] != 1 or ks[0] != 1 or vs[0] != 1) return null;
    if (qs[1] != seq_len or ks[1] != seq_len or vs[1] != seq_len) return null;
    if (qs[2] < hq * 512 or ks[2] < hk * QSA_HEAD_DIM or vs[2] < hk * QSA_HEAD_DIM) return null;
    if (mlx.mlx_array_ndim(q_norm_w) != 1 or mlx.mlx_array_size(q_norm_w) != QSA_HEAD_DIM) return null;
    if (mlx.mlx_array_ndim(k_norm_w) != 1 or mlx.mlx_array_size(k_norm_w) != QSA_HEAD_DIM) return null;

    const dt = mlx.mlx_array_dtype(q_proj);
    if ((dt != .bfloat16 and dt != .float16) or mlx.mlx_array_dtype(k_proj) != dt or mlx.mlx_array_dtype(v_proj) != dt) return null;
    const qt = mlx.mlx_array_dtype(q_norm_w);
    const kt = mlx.mlx_array_dtype(k_norm_w);
    if (!isSupportedPrefillNormDt(qt) or !isSupportedPrefillNormDt(kt)) return null;

    const want_fast = k26_fast_override orelse qsaK26FastEnabled();
    const use_fast = want_fast and
        dt == .bfloat16 and
        @rem(hq, 8) == 0 and
        hk == 2 and
        rope_dims == 64 and
        seq_len >= 64 and
        mlx.mlx_array_strides(q_proj)[2] == 1 and
        mlx.mlx_array_strides(k_proj)[2] == 1 and
        mlx.mlx_array_strides(v_proj)[2] == 1 and
        mlx.mlx_array_strides(q_norm_w)[0] == 1 and
        mlx.mlx_array_strides(k_norm_w)[0] == 1;

    const use_k31_fast = use_fast and qsaK31FastEnabled();

    const theta_bits: i32 = @bitCast(rope_theta);
    const eps_bits: i32 = @bitCast(eps);
    const pvals = [8]i32{ seq_len, offset, rope_dims, theta_bits, eps_bits, hq, hk, 0 };
    const params_arr = mlx.mlx_array_new_data(&pvals, &[_]c_int{8}, 1, .int32);
    defer _ = mlx.mlx_array_free(params_arr);

    _ = std.c.pthread_mutex_lock(&g_qsa_mu);
    const kern = compileMetalKernel(
        if (use_k31_fast) &g_kern_attn_prefill_qkv_prep_quant_fast_k31f else if (use_fast) &g_kern_attn_prefill_qkv_prep_quant_fast else &g_kern_attn_prefill_qkv_prep_quant,
        if (use_k31_fast) "tnx_attn_prefill_qkv_prep_quant_fast_k31f" else if (use_fast) "tnx_attn_prefill_qkv_prep_quant_fast" else "tnx_attn_prefill_qkv_prep_quant",
        &.{ "q_proj", "k_proj", "v_proj", "qw", "kw", "params" },
        &.{ "q_q", "q_s", "ok", "ov" },
        if (use_k31_fast) QSA_SRC_ATTN_PREFILL_QKV_PREP_QUANT_FAST_K31F else if (use_fast) QSA_SRC_ATTN_PREFILL_QKV_PREP_QUANT_FAST else QSA_SRC_ATTN_PREFILL_QKV_PREP_QUANT,
        QSA_HDR_STD,
        false,
    ) catch |err_k| {
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        return err_k;
    };
    const key = AttnPrefillQkvCfgKey{ .hq = hq, .hk = hk, .seq = seq_len, .dt = dt, .qt = qt, .kt = kt };
    const cfg_cache = if (use_k31_fast) &g_cfg_attn_prefill_qkv_prep_quant_fast_k31f else if (use_fast) &g_cfg_attn_prefill_qkv_prep_quant_fast else &g_cfg_attn_prefill_qkv_prep_quant;
    const cfgs = cfg_cache.get(key) orelse blk_cfg: {
        const cfg_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(cfg_new);
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        }
        const oq_sh = [_]c_int{ 1, hq, seq_len, QSA_HEAD_DIM };
        const qs_sh = [_]c_int{hq * seq_len};
        const ok_sh = [_]c_int{ 1, hk, seq_len, QSA_HEAD_DIM };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg_new, &oq_sh, 4, .int8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg_new, &qs_sh, 1, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg_new, &ok_sh, 4, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg_new, &ok_sh, 4, dt));
        if (use_fast) {
            const n_q_tgs = @divExact(hq, 8) * seq_len;
            const n_kv_tgs = @divTrunc(seq_len + 1, 2);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg_new, (n_q_tgs + n_kv_tgs) * 256, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg_new, 256, 1, 1));
        } else {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg_new, (hq + 2 * hk) * seq_len * 32, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg_new, 32, 1, 1));
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg_new, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg_new, "QT", qt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg_new, "KT", kt));
        try cfg_cache.put(key, .{cfg_new});
        break :blk_cfg .{cfg_new};
    };
    _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

    const in_arrs = [_]mlx.mlx_array{ q_proj, k_proj, v_proj, q_norm_w, k_norm_w, params_arr };
    const in_vec = mlx.mlx_vector_array_new_data(&in_arrs, in_arrs.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, cfgs[0], s));
    if (mlx.mlx_vector_array_size(out_vec) != 4) return error.MetalKernelBadOutputCount;

    var out: AttnPrefillQkvQuantOut = .{
        .q_q = mlx.mlx_array_new(),
        .q_s = mlx.mlx_array_new(),
        .k_rope = mlx.mlx_array_new(),
        .v_t = mlx.mlx_array_new(),
    };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.q_q, out_vec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.q_s, out_vec, 1));
    try mlx.check(mlx.mlx_vector_array_get(&out.k_rope, out_vec, 2));
    try mlx.check(mlx.mlx_vector_array_get(&out.v_t, out_vec, 3));
    return out;
}

/// Fused prefill Q/K/V prep with in-register Q INT8 quantization (`QSA_KERNEL 26`, `K26_QUANT_Q=1`):
/// writes `q_q [1, hq, seq_len, 256] int8` + `q_s [hq * seq_len] f32` directly without materializing BF16 `q_rope`.
pub fn attnPrefillQkvPrepQuant(
    q_proj: mlx.mlx_array,
    k_proj: mlx.mlx_array,
    v_proj: mlx.mlx_array,
    q_norm_w: mlx.mlx_array,
    k_norm_w: mlx.mlx_array,
    hq: c_int,
    hk: c_int,
    seq_len: c_int,
    offset: c_int,
    rope_dims: c_int,
    rope_theta: f32,
    eps: f32,
    s: mlx.mlx_stream,
) !?AttnPrefillQkvQuantOut {
    return attnPrefillQkvPrepQuantMode(q_proj, k_proj, v_proj, q_norm_w, k_norm_w, hq, hk, seq_len, offset, rope_dims, rope_theta, eps, null, s);
}

/// Split-KV sparse flash-attention specialized for `S = 1` (and small `S <= 16`) decode.
///
/// Stride/view contract: `k` and `v` have shape `[1, kv_h, k_cap, 256]` where `k_cap >= kv`
/// (supporting both sliced `KvView`s with `k_cap == kv` and `strides[1] = capacity * 256`, and
/// un-sliced capacity buffers with `k_cap > kv`). Only tokens `[0 .. kv)` are read.
/// Query row `r` (`0 <= r < S`) sits at bottom-right position `p = (kv - S) + r` (`p = kv - 1` for `S = 1`).
///
/// For `S == 1`, dispatches the coalesced `uint4` split-KV parts + merge kernels (`CH=32` keys/split,
/// 1 simdgroup per query head sharing KV across the GQA group). For `1 < S <= 16`, dispatches the
/// 16-way split-K `simdgroup_float8x8` kernels. Falls back to `qsaGatherSdpaPrefill` for `S > 16` or non-GPU.
pub fn qsaGatherSdpaDecode(
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    kv: c_int,
    ratio: c_int,
    scale: f32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (q.ctx == null or k.ctx == null or v.ctx == null or blocks.ctx == null) return error.InvalidArgument;
    if (mlx.mlx_array_ndim(q) != 4 or mlx.mlx_array_ndim(k) != 4 or mlx.mlx_array_ndim(v) != 4 or mlx.mlx_array_ndim(blocks) != 3) {
        return error.InvalidShape;
    }
    const qs = mlx.getShape(q);
    const ks = mlx.getShape(k);
    const vs = mlx.getShape(v);
    const bs = mlx.getShape(blocks);
    if (qs[0] != 1 or ks[0] != 1 or vs[0] != 1 or bs[0] != 1) return error.InvalidShape;
    if (qs[3] != QSA_HEAD_DIM or ks[3] != QSA_HEAD_DIM or vs[3] != QSA_HEAD_DIM) return error.InvalidShape;
    if (ks[1] <= 0 or vs[1] != ks[1] or @rem(qs[1], ks[1]) != 0) return error.InvalidShape;
    if (bs[1] != qs[2] or kv < 0 or kv > ks[2] or kv > vs[2] or ratio <= 0) return error.InvalidShape;

    const hq = qs[1];
    const hkv = ks[1];
    const seq_len = qs[2];
    const kb = bs[2];
    const gqa = @divExact(hq, hkv);
    const q_dt = mlx.mlx_array_dtype(q);

    if (seq_len == 0) {
        return try emptyZeros(&[_]c_int{ 1, hq, 0, QSA_HEAD_DIM }, q_dt, s);
    }
    if (kv == 0) {
        return try emptyZeros(&[_]c_int{ 1, hq, seq_len, QSA_HEAD_DIM }, q_dt, s);
    }

    const gpu_ok = mlx.streamIsGpu(s) and q_dt == .bfloat16 and
        mlx.mlx_array_dtype(k) == .bfloat16 and mlx.mlx_array_dtype(v) == .bfloat16 and
        mlx.mlx_array_dtype(blocks) == .int32;

    if (!gpu_ok or seq_len > 16) {
        const k_sl = try sliceKvTo(k, kv, s);
        defer _ = mlx.mlx_array_free(k_sl);
        const v_sl = try sliceKvTo(v, kv, s);
        defer _ = mlx.mlx_array_free(v_sl);
        return try qsaGatherSdpaPrefill(q, k_sl, v_sl, blocks, kv - seq_len, ratio, scale, s);
    }

    const blk_in = if (kb > 0) blocks else getDummyBlocks();
    const scale_bits: i32 = @bitCast(scale);

    if (seq_len == 1 and gqa <= 32) {
        const complete_nb: c_int = @divTrunc(kv, ratio);
        const max_sel: c_int = @min(complete_nb, kb);
        const max_l: c_int = max_sel * ratio + (kv - complete_nb * ratio);
        const ns: c_int = @max(@as(c_int, 1), @divTrunc(max_l + QSA_DECODE_CH - 1, QSA_DECODE_CH));
        if (ns <= QSA_DECODE_MAX_NS) {
            const ratio_div: c_int = @intFromBool(ratio >= 4 and @rem(QSA_DECODE_CH, ratio) == 0);
            const params_arr = makeI32Params(kv - 1, ratio, kv, kb, scale_bits, ns);
            defer _ = mlx.mlx_array_free(params_arr);

            _ = std.c.pthread_mutex_lock(&g_qsa_mu);
            const parts_kern = compileMetalKernel(
                &g_kern_decode_parts,
                "tnx_qsa_decode_parts",
                &.{ "q", "k", "v", "blocks", "params" },
                &.{ "pacc", "pml" },
                QSA_SRC_DECODE_PARTS,
                QSA_HDR_STD,
                false,
            ) catch |err_k| {
                _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
                return err_k;
            };
            const merge_kern = compileMetalKernel(
                &g_kern_decode_merge,
                "tnx_qsa_decode_merge",
                &.{ "pacc", "pml" },
                &.{"out"},
                QSA_SRC_DECODE_MERGE,
                QSA_HDR_STD,
                false,
            ) catch |err_k| {
                _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
                return err_k;
            };
            const dec_key = DecodeCfgKey{
                .hq = hq,
                .hkv = hkv,
                .gqa = gqa,
                .ns = ns,
                .ratio_div = ratio_div,
                .dtype = q_dt,
            };
            const dec_cfgs = g_cfg_decode.get(dec_key) orelse blk_cfg: {
                const p_cfg = mlx.mlx_fast_metal_kernel_config_new();
                errdefer {
                    _ = mlx.mlx_fast_metal_kernel_config_free(p_cfg);
                    _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
                }
                const pacc_sh = [_]c_int{ hq, ns, QSA_HEAD_DIM };
                const pml_sh = [_]c_int{ hq, ns, 2 };
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(p_cfg, &pacc_sh, 3, .float32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(p_cfg, &pml_sh, 3, .float32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(p_cfg, ns * gqa * 32, hkv, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(p_cfg, gqa * 32, 1, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(p_cfg, "T", q_dt));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(p_cfg, "GQA", gqa));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(p_cfg, "CH", QSA_DECODE_CH));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(p_cfg, "RATIO_DIV_CH", ratio_div));

                const m_cfg = mlx.mlx_fast_metal_kernel_config_new();
                errdefer _ = mlx.mlx_fast_metal_kernel_config_free(m_cfg);
                const out_sh = [_]c_int{ 1, hq, 1, QSA_HEAD_DIM };
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(m_cfg, &out_sh, 4, q_dt));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(m_cfg, QSA_HEAD_DIM * hq, 1, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(m_cfg, QSA_HEAD_DIM, 1, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(m_cfg, "T", q_dt));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(m_cfg, "NS", ns));

                try g_cfg_decode.put(dec_key, .{ p_cfg, m_cfg });
                break :blk_cfg .{ p_cfg, m_cfg };
            };
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

            const p_in = [_]mlx.mlx_array{ q, k, v, blk_in, params_arr };
            const p_in_vec = mlx.mlx_vector_array_new_data(&p_in, p_in.len);
            defer _ = mlx.mlx_vector_array_free(p_in_vec);
            var p_out_vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(p_out_vec);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&p_out_vec, parts_kern, p_in_vec, dec_cfgs[0], s));
            if (mlx.mlx_vector_array_size(p_out_vec) != 2) return error.MetalKernelBadOutputCount;

            var pacc_arr = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(pacc_arr);
            var pml_arr = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(pml_arr);
            try mlx.check(mlx.mlx_vector_array_get(&pacc_arr, p_out_vec, 0));
            try mlx.check(mlx.mlx_vector_array_get(&pml_arr, p_out_vec, 1));

            const m_in = [_]mlx.mlx_array{ pacc_arr, pml_arr };
            const m_in_vec = mlx.mlx_vector_array_new_data(&m_in, m_in.len);
            defer _ = mlx.mlx_vector_array_free(m_in_vec);
            var m_out_vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(m_out_vec);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&m_out_vec, merge_kern, m_in_vec, dec_cfgs[1], s));
            if (mlx.mlx_vector_array_size(m_out_vec) != 1) return error.MetalKernelBadOutputCount;
            var out_arr = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out_arr);
            try mlx.check(mlx.mlx_vector_array_get(&out_arr, m_out_vec, 0));
            return out_arr;
        }
    }

    // Small-S (2 <= S <= 16, or S=1 fallback when gqa > 32 / ns > 4096) split-K path.
    const nsg: c_int = @divTrunc(gqa + 7, 8);
    const params_sm = makeI32Params(kv - seq_len, ratio, kv, kb, scale_bits, 0);
    defer _ = mlx.mlx_array_free(params_sm);

    _ = std.c.pthread_mutex_lock(&g_qsa_mu);
    const sm_parts_kern = compileMetalKernel(
        &g_kern_small_s_parts,
        "tnx_qsa_small_s_parts",
        &.{ "q", "k", "v", "blocks", "params" },
        &.{ "pacc", "pml" },
        QSA_SRC_SMALL_S_PARTS,
        QSA_HDR_STD,
        false,
    ) catch |err_k| {
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        return err_k;
    };
    const sm_merge_kern = compileMetalKernel(
        &g_kern_small_s_merge,
        "tnx_qsa_small_s_merge",
        &.{ "pacc", "pml" },
        &.{"out"},
        QSA_SRC_SMALL_S_MERGE,
        QSA_HDR_STD,
        false,
    ) catch |err_k| {
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        return err_k;
    };
    const sm_key = SmallSCfgKey{ .hq = hq, .hkv = hkv, .seq = seq_len, .nsg = nsg, .dtype = q_dt };
    const sm_cfgs = g_cfg_small_s.get(sm_key) orelse blk_cfg: {
        const p_cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(p_cfg);
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        }
        const pacc_sh = [_]c_int{ hq, seq_len, QSA_SMALL_S_NSPLIT, QSA_HEAD_DIM };
        const pml_sh = [_]c_int{ hq, seq_len, QSA_SMALL_S_NSPLIT, 2 };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(p_cfg, &pacc_sh, 4, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(p_cfg, &pml_sh, 4, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(p_cfg, seq_len * 32 * nsg, hkv, QSA_SMALL_S_NSPLIT));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(p_cfg, 32 * nsg, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(p_cfg, "T", q_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(p_cfg, "NSG", nsg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(p_cfg, "BK", QSA_SMALL_S_BK));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(p_cfg, "NSPLIT", QSA_SMALL_S_NSPLIT));

        const m_cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(m_cfg);
        const out_sh = [_]c_int{ 1, hq, seq_len, QSA_HEAD_DIM };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(m_cfg, &out_sh, 4, q_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(m_cfg, QSA_HEAD_DIM, seq_len, hq));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(m_cfg, QSA_HEAD_DIM, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(m_cfg, "T", q_dt));

        try g_cfg_small_s.put(sm_key, .{ p_cfg, m_cfg });
        break :blk_cfg .{ p_cfg, m_cfg };
    };
    _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

    const p_in = [_]mlx.mlx_array{ q, k, v, blk_in, params_sm };
    const p_in_vec = mlx.mlx_vector_array_new_data(&p_in, p_in.len);
    defer _ = mlx.mlx_vector_array_free(p_in_vec);
    var p_out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(p_out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&p_out_vec, sm_parts_kern, p_in_vec, sm_cfgs[0], s));
    if (mlx.mlx_vector_array_size(p_out_vec) != 2) return error.MetalKernelBadOutputCount;

    var pacc_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pacc_arr);
    var pml_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pml_arr);
    try mlx.check(mlx.mlx_vector_array_get(&pacc_arr, p_out_vec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&pml_arr, p_out_vec, 1));

    const m_in = [_]mlx.mlx_array{ pacc_arr, pml_arr };
    const m_in_vec = mlx.mlx_vector_array_new_data(&m_in, m_in.len);
    defer _ = mlx.mlx_vector_array_free(m_in_vec);
    var m_out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(m_out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&m_out_vec, sm_merge_kern, m_in_vec, sm_cfgs[1], s));
    if (mlx.mlx_vector_array_size(m_out_vec) != 1) return error.MetalKernelBadOutputCount;
    var out_arr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_arr);
    try mlx.check(mlx.mlx_vector_array_get(&out_arr, m_out_vec, 0));
    return out_arr;
}

/// Sparse flash-attention for linear verify (`anc_mask == null`) or tree verify (`anc_mask [T]` uint32)
/// reading historical KV `[1, kv_h, >=p0, 256]` (non-mutated strided `KvView`) and new tokens `[1, kv_h, T, 256]`.
pub fn qsaGatherSdpaTree(
    q: mlx.mlx_array,
    hist_k: ?mlx.mlx_array,
    hist_v: ?mlx.mlx_array,
    new_k: mlx.mlx_array,
    new_v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    anc_mask: ?mlx.mlx_array,
    p0: c_int,
    ratio: c_int,
    scale: f32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return qsaGatherSdpaTreeExact(q, hist_k, hist_v, new_k, new_v, blocks, anc_mask, p0, ratio, scale, 0, s);
}

/// Solo B=1 Multi-Q union-block KV-sharing verify (`QSA_KERNEL == 37`, `QSA_TREE_BATCH_SOLO == 1`).
/// Shares each unique top-K KV block across `W = 2..8` queries in a single pass (or 2x `W <= 6` chunks for
/// tree mode `W = 9..12`, keeping SMEM <= 16..20 KB and zero AGX register spill).
fn qsaGatherSdpaTreeSoloMultiQ(
    q: mlx.mlx_array,
    hk_use: mlx.mlx_array,
    hv_use: mlx.mlx_array,
    new_k: mlx.mlx_array,
    new_v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    anc_mask: ?mlx.mlx_array,
    hq: c_int,
    hkv: c_int,
    gqa: c_int,
    seq_len: c_int,
    nk_len: c_int,
    kb: c_int,
    p0: c_int,
    ratio: c_int,
    scale: f32,
    nb_blk_limit: c_int,
    q_dt: mlx.mlx_dtype,
    solo_mq_mode: i32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    var blk_contig_own: mlx.mlx_array = .{ .ctx = null };
    defer if (blk_contig_own.ctx != null) {
        _ = mlx.mlx_array_free(blk_contig_own);
    };
    const blk_contig: mlx.mlx_array = if (isRowContiguous(blocks)) blocks else blk_bc: {
        blk_contig_own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&blk_contig_own, blocks, false, s));
        break :blk_bc blk_contig_own;
    };

    var anc_contig_own: mlx.mlx_array = .{ .ctx = null };
    defer if (anc_contig_own.ctx != null) {
        _ = mlx.mlx_array_free(anc_contig_own);
    };
    const anc_in: mlx.mlx_array = if (anc_mask) |am| blk_ac: {
        if (isRowContiguous(am)) break :blk_ac am;
        anc_contig_own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&anc_contig_own, am, false, s));
        break :blk_ac anc_contig_own;
    } else getDummyAncU32();

    const n_chunks: usize = if (seq_len <= 8) 1 else 2;
    const chunk0_len: c_int = if (n_chunks == 1) seq_len else @divTrunc(seq_len + 1, 2);
    var chunks: [2]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (&chunks) |*ch_arr| {
        if (ch_arr.ctx != null) _ = mlx.mlx_array_free(ch_arr.*);
    };

    const complete_nb: c_int = @divTrunc(p0, ratio);
    const extra_blks: c_int = if (nb_blk_limit > 0) @max(@as(c_int, 1), nb_blk_limit - complete_nb) else @divTrunc(nk_len + ratio - 1, ratio);
    const max_sel: c_int = @min(complete_nb + extra_blks, kb);
    const max_l: c_int = max_sel * ratio + ratio + 16;
    const ch: c_int = if (solo_mq_mode == 3) 128 else 64;
    const scale_bits: i32 = @bitCast(scale);

    var ci: usize = 0;
    while (ci < n_chunks) : (ci += 1) {
        const q_start: c_int = if (ci == 0) 0 else chunk0_len;
        const q_len_chunk: c_int = if (ci == 0) chunk0_len else (seq_len - chunk0_len);
        var ns: c_int = @max(@as(c_int, 1), @divTrunc(max_l + ch - 1, ch));
        if (solo_mq_mode == 2 and hkv <= 4 and max_l >= 1024) {
            const target_ns: c_int = @divTrunc(80 + hkv - 1, hkv);
            if (ns < target_ns) ns = target_ns;
        }
        const max_u_blk: c_int = @min(complete_nb, q_len_chunk * kb);
        const min_ns_slice: c_int = @max(@as(c_int, 1), @divTrunc(max_u_blk + 639, 640));
        if (ns < min_ns_slice) ns = min_ns_slice;
        if (ns > QSA_DECODE_MAX_NS) return error.TurboNaxBadShape;

        var meta_vals: [20]i32 = @splat(0);
        meta_vals[0] = ratio;
        meta_vals[1] = scale_bits;
        meta_vals[2] = q_len_chunk;
        meta_vals[3] = kb;
        meta_vals[4] = 1;
        meta_vals[5] = q_start;
        meta_vals[6] = seq_len;
        meta_vals[7] = 0;
        meta_vals[8 + 0] = q_start;
        meta_vals[8 + 1] = q_len_chunk;
        meta_vals[8 + 2] = p0;
        meta_vals[8 + 3] = nb_blk_limit;
        meta_vals[8 + 8] = nk_len;
        meta_vals[8 + 9] = if (anc_mask != null) 1 else 0;
        meta_vals[8 + 10] = kb;
        const meta_arr = mlx.mlx_array_new_data(&meta_vals, &[_]c_int{20}, 1, .int32);
        defer _ = mlx.mlx_array_free(meta_arr);

        _ = std.c.pthread_mutex_lock(&g_qsa_mu);
        const merge_kern = compileMetalKernel(
            &g_kern_small_s_merge,
            "tnx_qsa_small_s_merge",
            &.{ "pacc", "pml" },
            &.{"out"},
            QSA_SRC_SMALL_S_MERGE,
            QSA_HDR_STD,
            false,
        ) catch |err_k| {
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            return err_k;
        };
        const parts_kern = compileMetalKernel(
            &g_kern_tree_dec_solo_multiq,
            "tnx_qsa_tree_dec_solo_multiq",
            &.{ "qb", "nkb", "nvb", "blkb", "ancb", "metab", "hk0", "hv0" },
            &.{ "pacc", "pml" },
            QSA_SRC_TREE_DEC_SOLO_MULTIQ,
            QSA_HDR_STD,
            false,
        ) catch |err_k| {
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            return err_k;
        };
        const max_w_tpl: c_int = if (q_len_chunk == 7) 8 else q_len_chunk;
        const mq_key = TreeDecBatchMultiQCfgKey{
            .hq = hq,
            .hkv = hkv,
            .gqa = gqa,
            .n_act = 1,
            .m_chunk = q_len_chunk,
            .ns = ns,
            .max_w = max_w_tpl,
            .dtype = q_dt,
        };
        const cfgs = g_cfg_tree_dec_solo_multiq.get(mq_key) orelse blk_cfg: {
            const p_cfg = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(p_cfg);
                _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            }
            const pacc_sh = [_]c_int{ hq, q_len_chunk, ns, QSA_HEAD_DIM };
            const pml_sh = [_]c_int{ hq, q_len_chunk, ns, 2 };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(p_cfg, &pacc_sh, 4, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(p_cfg, &pml_sh, 4, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(p_cfg, ns * gqa * 32, hkv, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(p_cfg, gqa * 32, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(p_cfg, "T", q_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(p_cfg, "GQA", gqa));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(p_cfg, "NS", ns));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(p_cfg, "MAX_W", max_w_tpl));

            const m_cfg = mlx.mlx_fast_metal_kernel_config_new();
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(m_cfg);
            const out_sh = [_]c_int{ 1, hq, q_len_chunk, QSA_HEAD_DIM };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(m_cfg, &out_sh, 4, q_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(m_cfg, QSA_HEAD_DIM, q_len_chunk, hq));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(m_cfg, QSA_HEAD_DIM, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(m_cfg, "T", q_dt));

            try g_cfg_tree_dec_solo_multiq.put(mq_key, .{ p_cfg, m_cfg });
            break :blk_cfg .{ p_cfg, m_cfg };
        };
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

        const p_in = [_]mlx.mlx_array{ q, new_k, new_v, blk_contig, anc_in, meta_arr, hk_use, hv_use };
        const p_in_vec = mlx.mlx_vector_array_new_data(&p_in, p_in.len);
        defer _ = mlx.mlx_vector_array_free(p_in_vec);
        var p_out_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(p_out_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&p_out_vec, parts_kern, p_in_vec, cfgs[0], s));
        if (mlx.mlx_vector_array_size(p_out_vec) != 2) return error.MetalKernelBadOutputCount;

        var pacc_arr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pacc_arr);
        var pml_arr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pml_arr);
        try mlx.check(mlx.mlx_vector_array_get(&pacc_arr, p_out_vec, 0));
        try mlx.check(mlx.mlx_vector_array_get(&pml_arr, p_out_vec, 1));

        const m_in = [_]mlx.mlx_array{ pacc_arr, pml_arr };
        const m_in_vec = mlx.mlx_vector_array_new_data(&m_in, m_in.len);
        defer _ = mlx.mlx_vector_array_free(m_in_vec);
        var m_out_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(m_out_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&m_out_vec, merge_kern, m_in_vec, cfgs[1], s));
        if (mlx.mlx_vector_array_size(m_out_vec) != 1) return error.MetalKernelBadOutputCount;

        chunks[ci] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&chunks[ci], m_out_vec, 0));
    }

    if (n_chunks == 1) {
        const ret = chunks[0];
        chunks[0] = .{ .ctx = null };
        return ret;
    }
    const c_vec = mlx.mlx_vector_array_new_data(&chunks, n_chunks);
    defer _ = mlx.mlx_vector_array_free(c_vec);
    var merged = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(merged);
    try mlx.check(mlx.mlx_concatenate_axis(&merged, c_vec, 2, s));
    return merged;
}

/// Exact tree/linear QSA verify SDPA; when `nb_blk_limit > 0` in tree mode, block `p0 / ratio`
/// maps its leading `p0 % ratio` slots from `hist` and remaining slots from `anc_mask` ancestors.
pub fn qsaGatherSdpaTreeExact(
    q: mlx.mlx_array,
    hist_k: ?mlx.mlx_array,
    hist_v: ?mlx.mlx_array,
    new_k: mlx.mlx_array,
    new_v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    anc_mask: ?mlx.mlx_array,
    p0: c_int,
    ratio: c_int,
    scale: f32,
    nb_blk_limit: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (q.ctx == null or new_k.ctx == null or new_v.ctx == null or blocks.ctx == null) return error.InvalidArgument;
    if (mlx.mlx_array_ndim(q) != 4 or mlx.mlx_array_ndim(new_k) != 4 or mlx.mlx_array_ndim(new_v) != 4 or mlx.mlx_array_ndim(blocks) != 3) {
        return error.InvalidShape;
    }
    const qs = mlx.getShape(q);
    const nks = mlx.getShape(new_k);
    const nvs = mlx.getShape(new_v);
    const bs = mlx.getShape(blocks);
    const hq = qs[1];
    const hkv = nks[1];
    const seq_len = qs[2];
    const kb = bs[2];
    if (qs[0] != 1 or nks[0] != 1 or nvs[0] != 1 or bs[0] != 1) return error.InvalidShape;
    if (qs[3] != QSA_HEAD_DIM or nks[3] != QSA_HEAD_DIM or nvs[3] != QSA_HEAD_DIM) return error.InvalidShape;
    if (hkv <= 0 or nvs[1] != hkv or nvs[2] != nks[2] or @rem(hq, hkv) != 0) return error.InvalidShape;
    if (anc_mask != null) {
        if (nks[2] < seq_len or nks[2] > 16) return error.InvalidShape;
    } else if (nks[2] != seq_len) {
        return error.InvalidShape;
    }
    if (bs[1] != seq_len or ratio <= 0 or p0 < 0) return error.InvalidShape;

    const gqa = @divExact(hq, hkv);
    const q_dt = mlx.mlx_array_dtype(q);
    if (seq_len == 0) return try emptyZeros(&[_]c_int{ 1, hq, 0, QSA_HEAD_DIM }, q_dt, s);

    const hk_use = if (p0 > 0) (hist_k orelse return error.InvalidArgument) else new_k;
    const hv_use = if (p0 > 0) (hist_v orelse return error.InvalidArgument) else new_v;

    const tree_mode_u8: u8 = @intFromBool(anc_mask != null);
    const use_tree_dec = qsaTreeDecodeEnabled() and
        mlx.streamIsGpu(s) and
        seq_len <= 16 and
        gqa <= 32 and
        q_dt == .bfloat16 and
        mlx.mlx_array_dtype(new_k) == .bfloat16 and
        mlx.mlx_array_dtype(new_v) == .bfloat16 and
        (p0 == 0 or (mlx.mlx_array_dtype(hk_use) == .bfloat16 and mlx.mlx_array_dtype(hv_use) == .bfloat16));

    const solo_mq_mode = qsaSoloMultiQMode();
    const solo_mq_w_ok = (seq_len >= 2 and seq_len <= 8) or (anc_mask != null and seq_len >= 9 and seq_len <= 12);
    const solo_mq_anc_ok = if (anc_mask) |am|
        (mlx.mlx_array_dtype(am) == .uint32 and mlx.mlx_array_ndim(am) == 1 and mlx.mlx_array_size(am) >= @as(usize, @intCast(seq_len)))
    else
        true;
    const solo_mq_hist_ok = (p0 == 0) or (mlx.mlx_array_ndim(hk_use) == 4 and mlx.mlx_array_ndim(hv_use) == 4);
    if (solo_mq_mode != 0 and
        use_tree_dec and
        solo_mq_w_ok and
        solo_mq_anc_ok and
        solo_mq_hist_ok and
        gqa == 8 and
        ratio >= 4 and ratio <= 8 and
        kb > 0 and kb <= 512 and
        (@rem(p0, ratio) + nks[2] <= 16))
    {
        return qsaGatherSdpaTreeSoloMultiQ(
            q,
            hk_use,
            hv_use,
            new_k,
            new_v,
            blocks,
            anc_mask,
            hq,
            hkv,
            gqa,
            seq_len,
            nks[2],
            kb,
            p0,
            ratio,
            scale,
            nb_blk_limit,
            q_dt,
            solo_mq_mode,
            s,
        );
    }

    const anc_use = anc_mask orelse getDummyBlocks();
    const blk_in = if (kb > 0) blocks else getDummyBlocks();
    const scale_bits: i32 = @bitCast(scale);
    const params_arr = makeI32Params(p0, ratio, seq_len, kb, scale_bits, nb_blk_limit);
    defer _ = mlx.mlx_array_free(params_arr);

    _ = std.c.pthread_mutex_lock(&g_qsa_mu);
    const merge_kern = compileMetalKernel(
        &g_kern_small_s_merge,
        "tnx_qsa_small_s_merge",
        &.{ "pacc", "pml" },
        &.{"out"},
        QSA_SRC_SMALL_S_MERGE,
        QSA_HDR_STD,
        false,
    ) catch |err_k| {
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        return err_k;
    };

    var parts_kern: mlx.mlx_fast_metal_kernel = undefined;
    var tree_cfgs: [2]mlx.mlx_fast_metal_kernel_config = undefined;
    if (use_tree_dec) {
        parts_kern = compileMetalKernel(
            &g_kern_tree_dec_parts,
            "tnx_qsa_tree_decode_parts",
            &.{ "q", "hk", "hv", "nk", "nv", "blocks", "anc_mask", "params" },
            &.{ "pacc", "pml" },
            QSA_SRC_TREE_DECODE_PARTS,
            QSA_HDR_STD,
            false,
        ) catch |err_k| {
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            return err_k;
        };
        const complete_nb: c_int = @divTrunc(p0, ratio);
        const extra_blks: c_int = if (nb_blk_limit > 0) @max(@as(c_int, 1), nb_blk_limit - complete_nb) else @divTrunc(seq_len + ratio - 1, ratio);
        const max_sel: c_int = @min(complete_nb + extra_blks, kb);
        const max_l: c_int = max_sel * ratio + ratio + 16;
        const ch: c_int = if (seq_len == 1) 32 else 64;
        // A tree decode past QSA_DECODE_MAX_NS splits would drop the keys past the last split: refuse it.
        const ns: c_int = @max(@as(c_int, 1), @divTrunc(max_l + ch - 1, ch));
        if (ns > QSA_DECODE_MAX_NS) {
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            std.debug.print("turbonax: qsa tree decode refused: {d} splits needed, at most {d}\n", .{ ns, QSA_DECODE_MAX_NS });
            return error.TurboNaxBadShape;
        }
        const tdec_key = TreeDecCfgKey{ .hq = hq, .hkv = hkv, .gqa = gqa, .seq = seq_len, .ns = ns, .ch = ch, .tree_mode = tree_mode_u8, .dtype = q_dt };
        tree_cfgs = g_cfg_tree_dec.get(tdec_key) orelse blk_cfg: {
            const p_cfg = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(p_cfg);
                _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            }
            const pacc_sh = [_]c_int{ hq, seq_len, ns, QSA_HEAD_DIM };
            const pml_sh = [_]c_int{ hq, seq_len, ns, 2 };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(p_cfg, &pacc_sh, 4, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(p_cfg, &pml_sh, 4, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(p_cfg, ns * gqa * 32, hkv, seq_len));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(p_cfg, gqa * 32, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(p_cfg, "T", q_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(p_cfg, "GQA", gqa));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(p_cfg, "CH", ch));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(p_cfg, "NS", ns));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(p_cfg, "TREE_MODE", @intCast(tree_mode_u8)));

            const m_cfg = mlx.mlx_fast_metal_kernel_config_new();
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(m_cfg);
            const out_sh = [_]c_int{ 1, hq, seq_len, QSA_HEAD_DIM };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(m_cfg, &out_sh, 4, q_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(m_cfg, QSA_HEAD_DIM, seq_len, hq));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(m_cfg, QSA_HEAD_DIM, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(m_cfg, "T", q_dt));

            try g_cfg_tree_dec.put(tdec_key, .{ p_cfg, m_cfg });
            break :blk_cfg .{ p_cfg, m_cfg };
        };
    } else {
        const nsg: c_int = @divTrunc(gqa + 7, 8);
        const nsplit: c_int = if (kb <= 64) QSA_SMALL_S_NSPLIT else if (seq_len == 1) 64 else if (seq_len <= 4) 32 else QSA_SMALL_S_NSPLIT;
        parts_kern = compileMetalKernel(
            &g_kern_tree_parts,
            "tnx_qsa_tree_parts",
            &.{ "q", "hk", "hv", "nk", "nv", "blocks", "anc_mask", "params" },
            &.{ "pacc", "pml" },
            QSA_SRC_TREE_PARTS,
            QSA_HDR_STD,
            false,
        ) catch |err_k| {
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            return err_k;
        };
        const tree_key = TreeCfgKey{ .hq = hq, .hkv = hkv, .seq = seq_len, .nsg = nsg, .nsplit = nsplit, .tree_mode = tree_mode_u8, .dtype = q_dt };
        tree_cfgs = g_cfg_tree.get(tree_key) orelse blk_cfg: {
            const p_cfg = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(p_cfg);
                _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            }
            const pacc_sh = [_]c_int{ hq, seq_len, nsplit, QSA_HEAD_DIM };
            const pml_sh = [_]c_int{ hq, seq_len, nsplit, 2 };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(p_cfg, &pacc_sh, 4, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(p_cfg, &pml_sh, 4, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(p_cfg, seq_len * 32 * nsg, hkv, nsplit));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(p_cfg, 32 * nsg, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(p_cfg, "T", q_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(p_cfg, "NSG", nsg));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(p_cfg, "BK", QSA_SMALL_S_BK));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(p_cfg, "NSPLIT", nsplit));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(p_cfg, "TREE_MODE", @intCast(tree_mode_u8)));

            const m_cfg = mlx.mlx_fast_metal_kernel_config_new();
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(m_cfg);
            const out_sh = [_]c_int{ 1, hq, seq_len, QSA_HEAD_DIM };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(m_cfg, &out_sh, 4, q_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(m_cfg, QSA_HEAD_DIM, seq_len, hq));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(m_cfg, QSA_HEAD_DIM, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(m_cfg, "T", q_dt));

            try g_cfg_tree.put(tree_key, .{ p_cfg, m_cfg });
            break :blk_cfg .{ p_cfg, m_cfg };
        };
    }
    _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

    const p_in = [_]mlx.mlx_array{ q, hk_use, hv_use, new_k, new_v, blk_in, anc_use, params_arr };
    const p_in_vec = mlx.mlx_vector_array_new_data(&p_in, p_in.len);
    defer _ = mlx.mlx_vector_array_free(p_in_vec);
    var p_out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(p_out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&p_out_vec, parts_kern, p_in_vec, tree_cfgs[0], s));
    if (mlx.mlx_vector_array_size(p_out_vec) != 2) return error.MetalKernelBadOutputCount;

    var pacc_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pacc_arr);
    var pml_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pml_arr);
    try mlx.check(mlx.mlx_vector_array_get(&pacc_arr, p_out_vec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&pml_arr, p_out_vec, 1));

    const m_in = [_]mlx.mlx_array{ pacc_arr, pml_arr };
    const m_in_vec = mlx.mlx_vector_array_new_data(&m_in, m_in.len);
    defer _ = mlx.mlx_vector_array_free(m_in_vec);
    var m_out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(m_out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&m_out_vec, merge_kern, m_in_vec, tree_cfgs[1], s));
    if (mlx.mlx_vector_array_size(m_out_vec) != 1) return error.MetalKernelBadOutputCount;
    var out_arr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_arr);
    try mlx.check(mlx.mlx_vector_array_get(&out_arr, m_out_vec, 0));
    return out_arr;
}

pub const QsaTreeBatchLane = struct {
    row_off: c_int,
    q_len: c_int,
    hist_k: ?mlx.mlx_array,
    hist_v: ?mlx.mlx_array,
    p0: c_int,
    kb: c_int,
    nb_blk_limit: c_int,
    tree_mode: bool,
    /// Optional underlying KV cache sequence capacity (`>= p0`) when `hist_k`/`hist_v` is an unevaluated
    /// prefix slice `[1, hkv, p0, 256]`. When provided (or when `hist_k`/`hist_v` strides are already
    /// available), enables the 12-lane zero-`_strides`-buffer kernel (`B_CAP = 12`, 31 Metal buffers <= 31).
    kv_cap: c_int = 0,
};

fn isRowContiguous(arr: mlx.mlx_array) bool {
    const st = mlx.arrayStridesIfAvailable(arr) orelse return false;
    const sh = mlx.getShape(arr);
    var expect: i64 = 1;
    var ax: usize = sh.len;
    while (ax > 0) {
        ax -= 1;
        if (sh[ax] > 1 and st[ax] != expect) return false;
        expect *= @as(i64, sh[ax]);
    }
    return true;
}

/// Batched sparse+dense (`kb == 0`) QSA gather+SDPA for multi-lane verify/decode (`B = 1..256`).
/// Metal limits `MTLComputeCommandEncoder` to 31 buffers per kernel:
///   - Zero-stride-buffer mode (`NO_STRIDES = 1`, when `kv_cap >= p0` or strides are available, and
///     `anc_mask_all` is null or CPU-readable so it packs into `metab`):
///     `B_CAP = 12` (`5 + 24 + 2 = 31 <= 31` buffers -> 1 chunk for `B <= 12`, 6 chunks for `B = 64`, 22 chunks for `B = 256`).
///   - Strided fallback mode (`NO_STRIDES = 0`, unevaluated `mlx_slice` KV views with `kv_cap == 0`
///     or lazy GPU `anc_mask_all`):
///     `B_CAP = 5` (`6 + 10 + 10 + 2 = 28 <= 31` buffers -> up to 52 chunks for `B = 256`).
/// Returns `[1, hq, m_tot, 256]` bf16.
pub fn qsaGatherSdpaTreeBatch(
    q_all: mlx.mlx_array,
    new_k_all: mlx.mlx_array,
    new_v_all: mlx.mlx_array,
    blocks_all: mlx.mlx_array,
    anc_mask_all: ?mlx.mlx_array,
    lanes: []const QsaTreeBatchLane,
    ratio: c_int,
    scale: f32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return qsaGatherSdpaTreeBatchWithOpts(q_all, new_k_all, new_v_all, blocks_all, anc_mask_all, lanes, ratio, scale, qsaTreeMultiQMode(), qsaK37FastMode(), true, s);
}

fn qsaGatherSdpaTreeBatchWithMode(
    q_all: mlx.mlx_array,
    new_k_all: mlx.mlx_array,
    new_v_all: mlx.mlx_array,
    blocks_all: mlx.mlx_array,
    anc_mask_all: ?mlx.mlx_array,
    lanes: []const QsaTreeBatchLane,
    ratio: c_int,
    scale: f32,
    multiq_mode: i32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return qsaGatherSdpaTreeBatchWithOpts(q_all, new_k_all, new_v_all, blocks_all, anc_mask_all, lanes, ratio, scale, multiq_mode, 0, true, s);
}

fn qsaGatherSdpaTreeBatchWithOpts(
    q_all: mlx.mlx_array,
    new_k_all: mlx.mlx_array,
    new_v_all: mlx.mlx_array,
    blocks_all: mlx.mlx_array,
    anc_mask_all: ?mlx.mlx_array,
    lanes: []const QsaTreeBatchLane,
    ratio: c_int,
    scale: f32,
    multiq_mode: i32,
    k37_fast_mode: i32,
    balanced_chunks: bool,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (!mlx.streamIsGpu(s)) return error.InvalidArgument;
    if (q_all.ctx == null or new_k_all.ctx == null or new_v_all.ctx == null or blocks_all.ctx == null) return error.InvalidArgument;
    if (lanes.len == 0 or lanes.len > 256 or ratio <= 0) return error.InvalidShape;
    if (mlx.mlx_array_ndim(q_all) != 4 or mlx.mlx_array_ndim(new_k_all) != 4 or
        mlx.mlx_array_ndim(new_v_all) != 4 or mlx.mlx_array_ndim(blocks_all) != 3)
    {
        return error.InvalidShape;
    }
    const qs = mlx.getShape(q_all);
    const nks = mlx.getShape(new_k_all);
    const nvs = mlx.getShape(new_v_all);
    const bs = mlx.getShape(blocks_all);
    const hq = qs[1];
    const hkv = nks[1];
    const m_tot = qs[2];
    const kb_stride = bs[2];
    if (qs[0] != 1 or nks[0] != 1 or nvs[0] != 1 or bs[0] != 1) return error.InvalidShape;
    if (qs[3] != QSA_HEAD_DIM or nks[3] != QSA_HEAD_DIM or nvs[3] != QSA_HEAD_DIM) return error.InvalidShape;
    if (hkv <= 0 or nvs[1] != hkv or nks[2] != m_tot or nvs[2] != m_tot or bs[1] != m_tot or @rem(hq, hkv) != 0) {
        return error.InvalidShape;
    }
    const gqa = @divExact(hq, hkv);
    if (gqa > 32) return error.InvalidShape;
    const q_dt = mlx.mlx_array_dtype(q_all);
    if (q_dt != .bfloat16 or mlx.mlx_array_dtype(new_k_all) != .bfloat16 or mlx.mlx_array_dtype(new_v_all) != .bfloat16) {
        return error.InvalidShape;
    }
    if (anc_mask_all) |am| {
        if (mlx.mlx_array_dtype(am) != .uint32 or mlx.mlx_array_size(am) < @as(usize, @intCast(m_tot))) {
            return error.InvalidShape;
        }
    }

    var q_contig_own: mlx.mlx_array = .{ .ctx = null };
    defer if (q_contig_own.ctx != null) {
        _ = mlx.mlx_array_free(q_contig_own);
    };
    const q_contig: mlx.mlx_array = if (isRowContiguous(q_all)) q_all else blk_qc: {
        q_contig_own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&q_contig_own, q_all, false, s));
        break :blk_qc q_contig_own;
    };
    var nk_contig_own: mlx.mlx_array = .{ .ctx = null };
    defer if (nk_contig_own.ctx != null) {
        _ = mlx.mlx_array_free(nk_contig_own);
    };
    const nk_contig: mlx.mlx_array = if (isRowContiguous(new_k_all)) new_k_all else blk_nkc: {
        nk_contig_own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&nk_contig_own, new_k_all, false, s));
        break :blk_nkc nk_contig_own;
    };
    var nv_contig_own: mlx.mlx_array = .{ .ctx = null };
    defer if (nv_contig_own.ctx != null) {
        _ = mlx.mlx_array_free(nv_contig_own);
    };
    const nv_contig: mlx.mlx_array = if (isRowContiguous(new_v_all)) new_v_all else blk_nvc: {
        nv_contig_own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&nv_contig_own, new_v_all, false, s));
        break :blk_nvc nv_contig_own;
    };
    var blk_contig_own: mlx.mlx_array = .{ .ctx = null };
    defer if (blk_contig_own.ctx != null) {
        _ = mlx.mlx_array_free(blk_contig_own);
    };
    const blk_contig: mlx.mlx_array = if (isRowContiguous(blocks_all)) blocks_all else blk_bc: {
        blk_contig_own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&blk_contig_own, blocks_all, false, s));
        break :blk_bc blk_contig_own;
    };

    var anc_dummy: mlx.mlx_array = .{ .ctx = null };
    defer if (anc_dummy.ctx != null) {
        _ = mlx.mlx_array_free(anc_dummy);
    };
    const anc_in: mlx.mlx_array = if (anc_mask_all) |am| am else blk_ad: {
        const z: [16]u32 = @splat(0);
        anc_dummy = mlx.mlx_array_new_data(&z, &[_]c_int{16}, 1, .uint32);
        break :blk_ad anc_dummy;
    };

    var any_tree_mode = false;
    for (lanes) |l_tm| {
        if (l_tm.tree_mode) {
            any_tree_mode = true;
            break;
        }
    }
    var anc_host_ptr: ?[*]const u32 = null;
    var can_pack_anc = true;
    if (any_tree_mode) {
        if (anc_mask_all) |am| {
            if (mlx.arrayStridesIfAvailable(am)) |am_st| {
                if (mlx.mlx_array_ndim(am) == 1 and am_st[0] == 1) {
                    if (mlx.mlx_array_data_uint32(am)) |ap| {
                        anc_host_ptr = ap;
                    } else {
                        can_pack_anc = false;
                    }
                } else {
                    can_pack_anc = false;
                }
            } else {
                can_pack_anc = false;
            }
        }
    }

    var all_hk_use: [256]mlx.mlx_array = undefined;
    var all_hv_use: [256]mlx.mlx_array = undefined;
    var all_hk_st1: [256]u64 = @splat(0);
    var all_hv_st1: [256]u64 = @splat(0);
    var can_no_strides = can_pack_anc;
    const new_kv_st1: u64 = @as(u64, @intCast(m_tot)) * @as(u64, QSA_HEAD_DIM);

    for (lanes, 0..) |l, i| {
        if (l.q_len < 1 or l.q_len > 8 or l.p0 < 0 or l.kb < 0 or l.kb > kb_stride) return error.InvalidShape;
        if (l.p0 == 0) {
            all_hk_use[i] = nk_contig;
            all_hv_use[i] = nv_contig;
            all_hk_st1[i] = new_kv_st1;
            all_hv_st1[i] = new_kv_st1;
        } else {
            const hk_use = l.hist_k orelse return error.InvalidArgument;
            const hv_use = l.hist_v orelse return error.InvalidArgument;
            if (mlx.mlx_array_dtype(hk_use) != .bfloat16 or mlx.mlx_array_dtype(hv_use) != .bfloat16) {
                return error.InvalidShape;
            }
            all_hk_use[i] = hk_use;
            all_hv_use[i] = hv_use;
            if (mlx.arrayStridesIfAvailable(hk_use)) |hk_st| {
                if (mlx.arrayStridesIfAvailable(hv_use)) |hv_st| {
                    if (mlx.mlx_array_ndim(hk_use) == 4 and mlx.mlx_array_ndim(hv_use) == 4 and
                        hk_st[3] == 1 and hk_st[2] == QSA_HEAD_DIM and
                        hv_st[3] == 1 and hv_st[2] == QSA_HEAD_DIM)
                    {
                        all_hk_st1[i] = @intCast(hk_st[1]);
                        all_hv_st1[i] = @intCast(hv_st[1]);
                    } else {
                        can_no_strides = false;
                    }
                } else {
                    can_no_strides = false;
                }
            } else if (l.kv_cap >= l.p0 and mlx.mlx_array_ndim(hk_use) == 4 and mlx.mlx_array_ndim(hv_use) == 4) {
                const hk_sh = mlx.getShape(hk_use);
                const hv_sh = mlx.getShape(hv_use);
                if (hk_sh[0] == 1 and hk_sh[1] == hkv and hk_sh[2] >= l.p0 and hk_sh[3] == QSA_HEAD_DIM and
                    hv_sh[0] == 1 and hv_sh[1] == hkv and hv_sh[2] >= l.p0 and hv_sh[3] == QSA_HEAD_DIM)
                {
                    const st1_val: u64 = @as(u64, @intCast(l.kv_cap)) * @as(u64, QSA_HEAD_DIM);
                    all_hk_st1[i] = st1_val;
                    all_hv_st1[i] = st1_val;
                } else {
                    can_no_strides = false;
                }
            } else {
                can_no_strides = false;
            }
        }
    }

    const b_cap: usize = if (can_no_strides) 12 else 5;
    const meta_lane_stride: usize = if (can_no_strides) 20 else 12;
    const n_chunks_plan: usize = (lanes.len + b_cap - 1) / b_cap;
    const chunk_step: usize = if (balanced_chunks) (lanes.len + n_chunks_plan - 1) / n_chunks_plan else b_cap;
    var chunks: [64]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (&chunks) |*ch| {
        if (ch.ctx != null) _ = mlx.mlx_array_free(ch.*);
    };
    var n_chunks: usize = 0;

    var c_start: usize = 0;
    while (c_start < lanes.len) : (c_start += chunk_step) {
        const c_end: usize = @min(c_start + chunk_step, lanes.len);
        const n_act: usize = c_end - c_start;
        const chunk_row0 = lanes[c_start].row_off;
        var m_chunk: c_int = 0;
        var min_w_chunk: c_int = 16;
        var max_w_chunk: c_int = 1;
        var max_kb_chunk: c_int = 0;
        var dense_k37_ok = true;
        var meta_vals: [8 + 12 * 20]i32 = @splat(0);
        var hks: [12]mlx.mlx_array = undefined;
        var hvs: [12]mlx.mlx_array = undefined;

        for (0..n_act) |bi| {
            const g_idx = c_start + bi;
            const l = lanes[g_idx];
            if (l.row_off != chunk_row0 + m_chunk) return error.InvalidShape;
            hks[bi] = all_hk_use[g_idx];
            hvs[bi] = all_hv_use[g_idx];
            min_w_chunk = @min(min_w_chunk, l.q_len);
            max_w_chunk = @max(max_w_chunk, l.q_len);
            max_kb_chunk = @max(max_kb_chunk, l.kb);
            if (l.kb == 0 and @divTrunc(l.p0, ratio) > 512) dense_k37_ok = false;

            const mb = 8 + bi * meta_lane_stride;
            const hk_st1 = all_hk_st1[g_idx];
            const hv_st1 = all_hv_st1[g_idx];
            meta_vals[mb + 0] = l.row_off;
            meta_vals[mb + 1] = l.q_len;
            meta_vals[mb + 2] = l.p0;
            meta_vals[mb + 3] = l.nb_blk_limit;
            meta_vals[mb + 4] = @bitCast(@as(u32, @truncate(hk_st1)));
            meta_vals[mb + 5] = @bitCast(@as(u32, @truncate(hk_st1 >> 32)));
            meta_vals[mb + 6] = @bitCast(@as(u32, @truncate(hv_st1)));
            meta_vals[mb + 7] = @bitCast(@as(u32, @truncate(hv_st1 >> 32)));
            meta_vals[mb + 8] = l.q_len;
            meta_vals[mb + 9] = if (l.tree_mode) 1 else 0;
            meta_vals[mb + 10] = l.kb;
            if (can_no_strides and l.tree_mode) {
                if (anc_host_ptr) |ap| {
                    const r0_u: usize = @intCast(l.row_off);
                    const ql_u: usize = @intCast(l.q_len);
                    for (0..ql_u) |wi| {
                        meta_vals[mb + 12 + wi] = @bitCast(ap[r0_u + wi]);
                    }
                }
            }
            m_chunk += l.q_len;
        }
        const max_w_limit: c_int = if (qsaK37W8Enabled()) 8 else 5;
        const use_multiq = (multiq_mode == 2) and
            dense_k37_ok and
            (gqa == 8) and
            (ratio >= 4 and ratio <= 8) and
            (min_w_chunk >= 2 and max_w_chunk <= max_w_limit) and
            (max_kb_chunk <= 512);
        const ch: c_int = if (max_w_chunk == 1)
            32
        else if ((multiq_mode == 1 or use_multiq) and lanes.len >= 4)
            256
        else
            64;
        var max_ns: c_int = 1;
        for (0..n_act) |bi| {
            const l = lanes[c_start + bi];
            const max_l: c_int = if (l.kb == 0)
                l.p0 + l.q_len
            else blk_ml: {
                const complete_nb: c_int = @divTrunc(l.p0, ratio);
                const extra_blks: c_int = if (l.nb_blk_limit > 0) @max(@as(c_int, 1), l.nb_blk_limit - complete_nb) else @divTrunc(l.q_len + ratio - 1, ratio);
                const max_sel: c_int = @min(complete_nb + extra_blks, l.kb);
                break :blk_ml max_sel * ratio + ratio + 16;
            };
            max_ns = @max(max_ns, @max(@as(c_int, 1), @divTrunc(max_l + ch - 1, ch)));
        }
        if (max_ns > QSA_DECODE_MAX_NS) return error.TurboNaxBadShape;
        for (n_act..b_cap) |bi| {
            hks[bi] = hks[0];
            hvs[bi] = hvs[0];
        }

        const scale_bits: i32 = @bitCast(scale);
        meta_vals[0] = ratio;
        meta_vals[1] = scale_bits;
        meta_vals[2] = m_chunk;
        meta_vals[3] = kb_stride;
        meta_vals[4] = @intCast(n_act);
        meta_vals[5] = chunk_row0;
        meta_vals[6] = m_tot;
        meta_vals[7] = 0;

        const meta_len: usize = 8 + b_cap * meta_lane_stride;
        const meta_arr = mlx.mlx_array_new_data(&meta_vals, &[_]c_int{@intCast(meta_len)}, 1, .int32);
        defer _ = mlx.mlx_array_free(meta_arr);

        _ = std.c.pthread_mutex_lock(&g_qsa_mu);
        const merge_kern = compileMetalKernel(
            &g_kern_small_s_merge,
            "tnx_qsa_small_s_merge",
            &.{ "pacc", "pml" },
            &.{"out"},
            QSA_SRC_SMALL_S_MERGE,
            QSA_HDR_STD,
            false,
        ) catch |err_k| {
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            return err_k;
        };
        const k37_fm: i32 = if (use_multiq and (k37_fast_mode == 1 or k37_fast_mode == 2)) k37_fast_mode else 0;
        const use_w8_kern = use_multiq and (k37_fm == 0) and (max_w_chunk > 5);
        const ns_in_names = [_][*:0]const u8{
            "qb", "nkb", "nvb", "blkb", "metab",
            "tk0", "tk1", "tk2", "tk3", "tk4", "tk5", "tk6", "tk7", "tk8", "tk9", "tk10", "tk11",
            "tv0", "tv1", "tv2", "tv3", "tv4", "tv5", "tv6", "tv7", "tv8", "tv9", "tv10", "tv11",
        };
        const parts_kern = if (use_multiq) (if (can_no_strides) switch (k37_fm) {
            1 => compileMetalKernel(
                &g_kern_tree_dec_batch_multiq_ns_f1,
                "tnx_qsa_tree_dec_batch_multiq_ns_f1",
                &ns_in_names,
                &.{ "pacc", "pml" },
                QSA_SRC_TREE_DEC_BATCH_MULTIQ_NS_F1,
                QSA_HDR_STD,
                false,
            ) catch |err_k| {
                _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
                return err_k;
            },
            2 => compileMetalKernel(
                &g_kern_tree_dec_batch_multiq_ns_f2,
                "tnx_qsa_tree_dec_batch_multiq_ns_f2",
                &ns_in_names,
                &.{ "pacc", "pml" },
                QSA_SRC_TREE_DEC_BATCH_MULTIQ_NS_F2,
                QSA_HDR_STD,
                false,
            ) catch |err_k| {
                _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
                return err_k;
            },
            else => if (use_w8_kern) compileMetalKernel(
                &g_kern_tree_dec_batch_multiq_ns_w8,
                "tnx_qsa_tree_dec_batch_multiq_ns_w8",
                &ns_in_names,
                &.{ "pacc", "pml" },
                QSA_SRC_TREE_DEC_BATCH_MULTIQ_NS_W8,
                QSA_HDR_STD,
                false,
            ) catch |err_k| {
                _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
                return err_k;
            } else compileMetalKernel(
                &g_kern_tree_dec_batch_multiq_no_strides,
                "tnx_qsa_tree_dec_batch_multiq_ns",
                &ns_in_names,
                &.{ "pacc", "pml" },
                QSA_SRC_TREE_DEC_BATCH_MULTIQ_NO_STRIDES,
                QSA_HDR_STD,
                false,
            ) catch |err_k| {
                _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
                return err_k;
            },
        } else switch (k37_fm) {
            1 => compileMetalKernel(
                &g_kern_tree_dec_batch_multiq_f1,
                "tnx_qsa_tree_dec_batch_multiq_f1",
                &.{ "qb", "nkb", "nvb", "blkb", "ancb", "metab", "hk0", "hk1", "hk2", "hk3", "hk4", "hv0", "hv1", "hv2", "hv3", "hv4" },
                &.{ "pacc", "pml" },
                QSA_SRC_TREE_DEC_BATCH_MULTIQ_F1,
                QSA_HDR_STD,
                false,
            ) catch |err_k| {
                _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
                return err_k;
            },
            2 => compileMetalKernel(
                &g_kern_tree_dec_batch_multiq_f2,
                "tnx_qsa_tree_dec_batch_multiq_f2",
                &.{ "qb", "nkb", "nvb", "blkb", "ancb", "metab", "hk0", "hk1", "hk2", "hk3", "hk4", "hv0", "hv1", "hv2", "hv3", "hv4" },
                &.{ "pacc", "pml" },
                QSA_SRC_TREE_DEC_BATCH_MULTIQ_F2,
                QSA_HDR_STD,
                false,
            ) catch |err_k| {
                _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
                return err_k;
            },
            else => if (use_w8_kern) compileMetalKernel(
                &g_kern_tree_dec_batch_multiq_w8,
                "tnx_qsa_tree_dec_batch_multiq_w8",
                &.{ "qb", "nkb", "nvb", "blkb", "ancb", "metab", "hk0", "hk1", "hk2", "hk3", "hk4", "hv0", "hv1", "hv2", "hv3", "hv4" },
                &.{ "pacc", "pml" },
                QSA_SRC_TREE_DEC_BATCH_MULTIQ_W8,
                QSA_HDR_STD,
                false,
            ) catch |err_k| {
                _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
                return err_k;
            } else compileMetalKernel(
                &g_kern_tree_dec_batch_multiq,
                "tnx_qsa_tree_dec_batch_multiq",
                &.{ "qb", "nkb", "nvb", "blkb", "ancb", "metab", "hk0", "hk1", "hk2", "hk3", "hk4", "hv0", "hv1", "hv2", "hv3", "hv4" },
                &.{ "pacc", "pml" },
                QSA_SRC_TREE_DEC_BATCH_MULTIQ,
                QSA_HDR_STD,
                false,
            ) catch |err_k| {
                _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
                return err_k;
            },
        }) else (if (can_no_strides) compileMetalKernel(
            &g_kern_tree_dec_batch_no_strides,
            "tnx_qsa_tree_dec_batch_ns",
            &ns_in_names,
            &.{ "pacc", "pml" },
            QSA_SRC_TREE_DEC_BATCH_NO_STRIDES,
            QSA_HDR_STD,
            false,
        ) catch |err_k| {
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            return err_k;
        } else compileMetalKernel(
            &g_kern_tree_dec_batch,
            "tnx_qsa_tree_dec_batch",
            &.{ "qb", "nkb", "nvb", "blkb", "ancb", "metab", "hk0", "hk1", "hk2", "hk3", "hk4", "hv0", "hv1", "hv2", "hv3", "hv4" },
            &.{ "pacc", "pml" },
            QSA_SRC_TREE_DEC_BATCH,
            QSA_HDR_STD,
            false,
        ) catch |err_k| {
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            return err_k;
        });
        const cfgs: [2]mlx.mlx_fast_metal_kernel_config = if (use_multiq) blk_mq_outer: {
            const max_w_tpl: c_int = if (k37_fm != 0)
                (if (max_w_chunk <= 4) @as(c_int, 4) else if (max_w_chunk <= 5) @as(c_int, 5) else if (max_w_chunk == 6) @as(c_int, 6) else @as(c_int, 8))
            else if (use_w8_kern)
                (if (max_w_chunk == 6) @as(c_int, 6) else @as(c_int, 8))
            else
                0;
            const mq_key = TreeDecBatchMultiQCfgKey{
                .hq = hq,
                .hkv = hkv,
                .gqa = gqa,
                .n_act = @intCast(n_act),
                .m_chunk = m_chunk,
                .ns = max_ns,
                .max_w = max_w_tpl,
                .dtype = q_dt,
            };
            break :blk_mq_outer g_cfg_tree_dec_batch_multiq.get(mq_key) orelse blk_mq_cfg: {
                const p_cfg = mlx.mlx_fast_metal_kernel_config_new();
                errdefer {
                    _ = mlx.mlx_fast_metal_kernel_config_free(p_cfg);
                    _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
                }
                const pacc_sh = [_]c_int{ hq, m_chunk, max_ns, QSA_HEAD_DIM };
                const pml_sh = [_]c_int{ hq, m_chunk, max_ns, 2 };
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(p_cfg, &pacc_sh, 4, .float32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(p_cfg, &pml_sh, 4, .float32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(p_cfg, max_ns * gqa * 32, hkv, @intCast(n_act)));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(p_cfg, gqa * 32, 1, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(p_cfg, "T", q_dt));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(p_cfg, "GQA", gqa));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(p_cfg, "NS", max_ns));
                if (max_w_tpl > 0) {
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(p_cfg, "MAX_W", max_w_tpl));
                }

                const m_cfg = mlx.mlx_fast_metal_kernel_config_new();
                errdefer _ = mlx.mlx_fast_metal_kernel_config_free(m_cfg);
                const out_sh = [_]c_int{ 1, hq, m_chunk, QSA_HEAD_DIM };
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(m_cfg, &out_sh, 4, q_dt));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(m_cfg, QSA_HEAD_DIM, m_chunk, hq));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(m_cfg, QSA_HEAD_DIM, 1, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(m_cfg, "T", q_dt));

                try g_cfg_tree_dec_batch_multiq.put(mq_key, .{ p_cfg, m_cfg });
                break :blk_mq_cfg .{ p_cfg, m_cfg };
            };
        } else blk_k34_outer: {
            const key = TreeDecBatchCfgKey{ .hq = hq, .hkv = hkv, .gqa = gqa, .m_chunk = m_chunk, .ns = max_ns, .ch = ch, .dtype = q_dt };
            break :blk_k34_outer g_cfg_tree_dec_batch.get(key) orelse blk_cfg: {
                const p_cfg = mlx.mlx_fast_metal_kernel_config_new();
                errdefer {
                    _ = mlx.mlx_fast_metal_kernel_config_free(p_cfg);
                    _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
                }
                const pacc_sh = [_]c_int{ hq, m_chunk, max_ns, QSA_HEAD_DIM };
                const pml_sh = [_]c_int{ hq, m_chunk, max_ns, 2 };
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(p_cfg, &pacc_sh, 4, .float32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(p_cfg, &pml_sh, 4, .float32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(p_cfg, max_ns * gqa * 32, hkv, m_chunk));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(p_cfg, gqa * 32, 1, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(p_cfg, "T", q_dt));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(p_cfg, "GQA", gqa));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(p_cfg, "CH", ch));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(p_cfg, "NS", max_ns));

                const m_cfg = mlx.mlx_fast_metal_kernel_config_new();
                errdefer _ = mlx.mlx_fast_metal_kernel_config_free(m_cfg);
                const out_sh = [_]c_int{ 1, hq, m_chunk, QSA_HEAD_DIM };
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(m_cfg, &out_sh, 4, q_dt));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(m_cfg, QSA_HEAD_DIM, m_chunk, hq));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(m_cfg, QSA_HEAD_DIM, 1, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(m_cfg, "T", q_dt));

                try g_cfg_tree_dec_batch.put(key, .{ p_cfg, m_cfg });
                break :blk_cfg .{ p_cfg, m_cfg };
            };
        };
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

        var p_in_buf: [5 + 2 * 12]mlx.mlx_array = undefined;
        p_in_buf[0] = q_contig;
        p_in_buf[1] = nk_contig;
        p_in_buf[2] = nv_contig;
        p_in_buf[3] = blk_contig;
        const kv_in_off: usize = if (can_no_strides) blk_ns_in: {
            p_in_buf[4] = meta_arr;
            break :blk_ns_in 5;
        } else blk_st_in: {
            p_in_buf[4] = anc_in;
            p_in_buf[5] = meta_arr;
            break :blk_st_in 6;
        };
        for (0..b_cap) |bi| {
            p_in_buf[kv_in_off + bi] = hks[bi];
            p_in_buf[kv_in_off + b_cap + bi] = hvs[bi];
        }
        const p_in_len: usize = kv_in_off + 2 * b_cap;
        const p_in_vec = mlx.mlx_vector_array_new_data(&p_in_buf, p_in_len);
        defer _ = mlx.mlx_vector_array_free(p_in_vec);
        var p_out_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(p_out_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&p_out_vec, parts_kern, p_in_vec, cfgs[0], s));
        var pacc_arr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pacc_arr);
        var pml_arr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pml_arr);
        try mlx.check(mlx.mlx_vector_array_get(&pacc_arr, p_out_vec, 0));
        try mlx.check(mlx.mlx_vector_array_get(&pml_arr, p_out_vec, 1));

        const m_in = [_]mlx.mlx_array{ pacc_arr, pml_arr };
        const m_in_vec = mlx.mlx_vector_array_new_data(&m_in, m_in.len);
        defer _ = mlx.mlx_vector_array_free(m_in_vec);
        var m_out_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(m_out_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&m_out_vec, merge_kern, m_in_vec, cfgs[1], s));
        chunks[n_chunks] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&chunks[n_chunks], m_out_vec, 0));
        n_chunks += 1;
    }

    if (n_chunks == 1) {
        const ret = chunks[0];
        chunks[0] = .{ .ctx = null };
        return ret;
    }
    const c_vec = mlx.mlx_vector_array_new_data(&chunks, n_chunks);
    defer _ = mlx.mlx_vector_array_free(c_vec);
    var merged = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(merged);
    try mlx.check(mlx.mlx_concatenate_axis(&merged, c_vec, 2, s));
    return merged;
}

pub const QSA_TAIL_COMMIT_MAX_SLOTS: usize = 24;
pub const QSA_RING_APPEND_MAX_SLOTS: usize = 24;

pub const QsaTailCommitLane = struct {
    qb: c_int,
    l_c: c_int,
    old_tail: ?mlx.mlx_array,
    old_tail_len: c_int,
    /// Starting block index (in units of `ratio` rows) in `full_k_out` for this lane's completed blocks.
    /// Caller may leave `0` and let `qsaTailCommitBatch` pack sequentially, or set `custom_blk_off = true`
    /// with pre-ordered `blk_row_off` (in rows, multiple of `ratio`) to match sorted RoPE grouping!
    blk_row_off: c_int = 0,
};

pub const QsaTailCommitOut = struct {
    /// `[1, total_blocks * ratio, D]` bf16 (or null-ctx when `total_blocks == 0`).
    full_k: mlx.mlx_array = .{ .ctx = null },
    /// `[n_lanes, ratio - 1, D]` bf16 packed updated tails (row `k`, prefix `0..new_tail_len[k]` is contiguous!).
    new_tails: mlx.mlx_array = .{ .ctx = null },
    total_blocks: c_int = 0,

    pub fn deinit(self: *QsaTailCommitOut) void {
        if (self.full_k.ctx != null) {
            _ = mlx.mlx_array_free(self.full_k);
            self.full_k = .{ .ctx = null };
        }
        if (self.new_tails.ctx != null) {
            _ = mlx.mlx_array_free(self.new_tails);
            self.new_tails = .{ .ctx = null };
        }
        self.total_blocks = 0;
    }
};

/// Batched QSA tail + accepted raw-key block pack (`QSA_KERNEL == 38`, 24 lanes/launch, up to 256 lanes).
/// Replaces per-lane `mlx_slice + concatSeq + mlx_contiguous(true)` in `commitGroupQsaBatched` with
/// `ceil(lanes.len / 24)` Metal launches (100% 0-ULP bit-exact pure copy).
/// When `use_custom_blk_off` is false, completed blocks are packed sequentially by lane index;
/// when true (and `lanes.len <= 24` or chunk-local offsets), each lane writes to `lane.blk_row_off`.
pub fn qsaTailCommitBatch(
    raw_k_all: mlx.mlx_array, // [1, M_tot, D] bf16
    lanes: []const QsaTailCommitLane,
    ratio: c_int,
    use_custom_blk_off: bool,
    s: mlx.mlx_stream,
) !QsaTailCommitOut {
    if (!mlx.streamIsGpu(s)) return error.InvalidArgument;
    if (raw_k_all.ctx == null or lanes.len == 0 or lanes.len > 256 or ratio < 2) return error.InvalidShape;
    if (mlx.mlx_array_ndim(raw_k_all) != 3) return error.InvalidShape;
    const rsh = mlx.getShape(raw_k_all);
    const m_tot = rsh[1];
    const dim = rsh[2];
    const dt = mlx.mlx_array_dtype(raw_k_all);
    if (rsh[0] != 1 or m_tot < 1 or dim <= 0 or dim > 1024 or dt != .bfloat16) return error.InvalidShape;

    var raw_own: mlx.mlx_array = .{ .ctx = null };
    defer if (raw_own.ctx != null) {
        _ = mlx.mlx_array_free(raw_own);
    };
    const raw_c: mlx.mlx_array = if (isRowContiguous(raw_k_all)) raw_k_all else blk_rc: {
        raw_own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&raw_own, raw_k_all, false, s));
        break :blk_rc raw_own;
    };

    const tail_cap: c_int = ratio - 1;
    var fk_chunks: [16]mlx.mlx_array = @splat(.{ .ctx = null });
    var nt_chunks: [16]mlx.mlx_array = @splat(.{ .ctx = null });
    var n_fk_chunks: usize = 0;
    var n_nt_chunks: usize = 0;
    defer {
        for (0..n_fk_chunks) |ci| {
            if (fk_chunks[ci].ctx != null) _ = mlx.mlx_array_free(fk_chunks[ci]);
        }
        for (0..n_nt_chunks) |ci| {
            if (nt_chunks[ci].ctx != null) _ = mlx.mlx_array_free(nt_chunks[ci]);
        }
    }

    var total_blocks_all: c_int = 0;
    const in_names = [_][*:0]const u8{
        "raw_k_all", "meta",
        "tail0",     "tail1",  "tail2",  "tail3",  "tail4",  "tail5",
        "tail6",     "tail7",  "tail8",  "tail9",  "tail10", "tail11",
        "tail12",    "tail13", "tail14", "tail15", "tail16", "tail17",
        "tail18",    "tail19", "tail20", "tail21", "tail22", "tail23",
    };

    var c_start: usize = 0;
    while (c_start < lanes.len) : (c_start += QSA_TAIL_COMMIT_MAX_SLOTS) {
        const c_end = @min(c_start + QSA_TAIL_COMMIT_MAX_SLOTS, lanes.len);
        const k_cnt = c_end - c_start;
        const k_c: c_int = @intCast(k_cnt);

        var meta_vals: [4 + QSA_TAIL_COMMIT_MAX_SLOTS * 6]i32 = @splat(0);
        var tails_in: [QSA_TAIL_COMMIT_MAX_SLOTS]mlx.mlx_array = undefined;
        var owned_tails: [QSA_TAIL_COMMIT_MAX_SLOTS]mlx.mlx_array = @splat(.{ .ctx = null });
        defer for (&owned_tails) |*ot| {
            if (ot.ctx != null) _ = mlx.mlx_array_free(ot.*);
        };

        var chunk_blk_rows: c_int = 0;
        var max_cat_len: c_int = tail_cap;
        for (0..k_cnt) |bi| {
            const ln = lanes[c_start + bi];
            if (ln.qb < 0 or ln.l_c < 1 or ln.qb + ln.l_c > m_tot or ln.old_tail_len < 0 or ln.old_tail_len >= ratio) {
                return error.InvalidShape;
            }
            const cat_len = ln.old_tail_len + ln.l_c;
            const n_new = @divTrunc(cat_len, ratio);
            const n_new_rows = n_new * ratio;
            const new_tail_len = @rem(cat_len, ratio);
            const row_off_blk: c_int = if (use_custom_blk_off and lanes.len <= QSA_TAIL_COMMIT_MAX_SLOTS) ln.blk_row_off else chunk_blk_rows;
            if (ln.old_tail_len > 0) {
                const t_arr = ln.old_tail orelse return error.InvalidArgument;
                if (mlx.mlx_array_dtype(t_arr) != dt) return error.InvalidShape;
                if (isRowContiguous(t_arr)) {
                    tails_in[bi] = t_arr;
                } else {
                    owned_tails[bi] = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_contiguous(&owned_tails[bi], t_arr, false, s));
                    tails_in[bi] = owned_tails[bi];
                }
            } else {
                tails_in[bi] = raw_c;
            }
            const mb = 4 + bi * 6;
            meta_vals[mb + 0] = ln.qb;
            meta_vals[mb + 1] = ln.l_c;
            meta_vals[mb + 2] = ln.old_tail_len;
            meta_vals[mb + 3] = n_new_rows;
            meta_vals[mb + 4] = row_off_blk;
            meta_vals[mb + 5] = new_tail_len;
            chunk_blk_rows += n_new_rows;
            total_blocks_all += n_new;
            max_cat_len = @max(max_cat_len, cat_len);
        }
        if (use_custom_blk_off and lanes.len <= QSA_TAIL_COMMIT_MAX_SLOTS) {
            for (0..k_cnt) |bi| {
                const ln = lanes[c_start + bi];
                const n_new_rows = meta_vals[4 + bi * 6 + 3];
                if (ln.blk_row_off < 0 or ln.blk_row_off > chunk_blk_rows - n_new_rows) {
                    return error.InvalidShape;
                }
            }
        }
        for (k_cnt..QSA_TAIL_COMMIT_MAX_SLOTS) |bi| {
            tails_in[bi] = raw_c;
        }
        meta_vals[0] = chunk_blk_rows;
        meta_vals[1] = k_c;

        const meta_arr = mlx.mlx_array_new_data(&meta_vals, &[_]c_int{@intCast(meta_vals.len)}, 1, .int32);
        defer _ = mlx.mlx_array_free(meta_arr);

        const out_fk_rows: c_int = @max(@as(c_int, 1), chunk_blk_rows);
        _ = std.c.pthread_mutex_lock(&g_qsa_mu);
        const kern = compileMetalKernel(
            &g_kern_tail_commit_batch,
            "tnx_qsa_tail_commit_batch",
            &in_names,
            &.{ "full_k_out", "new_tails_out" },
            QSA_SRC_TAIL_COMMIT_BATCH,
            QSA_HDR_STD,
            false,
        ) catch |err_k| {
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            return err_k;
        };
        const cfg_key = TailCommitBatchCfgKey{
            .k_cnt = k_c,
            .total_blk_rows = out_fk_rows,
            .grid_y = max_cat_len,
            .ratio = ratio,
            .dim = dim,
            .dtype = dt,
        };
        const cfgs = g_cfg_tail_commit_batch.get(cfg_key) orelse blk_tc: {
            const cfg = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
                _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            }
            const fk_sh = [_]c_int{ 1, out_fk_rows, dim };
            const nt_sh = [_]c_int{ k_c, tail_cap, dim };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &fk_sh, 3, dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &nt_sh, 3, dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, dim, max_cat_len, k_c));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, dim, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RATIO", ratio));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", dim));
            try g_cfg_tail_commit_batch.put(cfg_key, .{cfg});
            break :blk_tc .{cfg};
        };
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

        var ins: [2 + QSA_TAIL_COMMIT_MAX_SLOTS]mlx.mlx_array = undefined;
        ins[0] = raw_c;
        ins[1] = meta_arr;
        for (0..QSA_TAIL_COMMIT_MAX_SLOTS) |bi| ins[2 + bi] = tails_in[bi];
        const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        var out_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(out_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, cfgs[0], s));

        var fk_out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(fk_out);
        var nt_out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(nt_out);
        try mlx.check(mlx.mlx_vector_array_get(&fk_out, out_vec, 0));
        try mlx.check(mlx.mlx_vector_array_get(&nt_out, out_vec, 1));

        if (chunk_blk_rows > 0) {
            fk_chunks[n_fk_chunks] = fk_out;
            n_fk_chunks += 1;
        } else {
            _ = mlx.mlx_array_free(fk_out);
        }
        nt_chunks[n_nt_chunks] = nt_out;
        n_nt_chunks += 1;
    }

    var res: QsaTailCommitOut = .{ .total_blocks = total_blocks_all };
    errdefer res.deinit();

    if (n_fk_chunks == 1) {
        res.full_k = fk_chunks[0];
        fk_chunks[0] = .{ .ctx = null };
    } else if (n_fk_chunks > 1) {
        const fvec = mlx.mlx_vector_array_new_data(&fk_chunks, n_fk_chunks);
        defer _ = mlx.mlx_vector_array_free(fvec);
        res.full_k = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_concatenate_axis(&res.full_k, fvec, 1, s));
    }

    if (n_nt_chunks == 1) {
        res.new_tails = nt_chunks[0];
        nt_chunks[0] = .{ .ctx = null };
    } else if (n_nt_chunks > 1) {
        const nvec = mlx.mlx_vector_array_new_data(&nt_chunks, n_nt_chunks);
        defer _ = mlx.mlx_vector_array_free(nvec);
        res.new_tails = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_concatenate_axis(&res.new_tails, nvec, 0, s));
    }

    return res;
}

/// Shift `k` (`1..24`) raw-key rings (`rings[0..k]`, each `[1, ring_rows, D]` bf16) left by `S` (`1..8`)
/// and append `k_new [k, S, D]` bf16 at the tail (`QSA_KERNEL == 39`). Returns `[k, ring_rows, D]` bf16.
pub fn qsaRingAppendSlots(
    k_new: mlx.mlx_array,
    rings: []const mlx.mlx_array,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (!mlx.streamIsGpu(s)) return error.InvalidArgument;
    if (k_new.ctx == null or rings.len == 0 or rings.len > QSA_RING_APPEND_MAX_SLOTS) return error.InvalidShape;
    const dt = mlx.mlx_array_dtype(k_new);
    if (dt != .bfloat16) return error.InvalidShape;
    const ksh = mlx.getShape(k_new);
    if (ksh.len != 3 or ksh[0] != @as(c_int, @intCast(rings.len)) or ksh[1] < 1 or ksh[1] > 8 or ksh[2] <= 0 or @rem(ksh[2], 4) != 0) {
        return error.InvalidShape;
    }
    const step_s = ksh[1];
    const dim = ksh[2];
    if (rings[0].ctx == null) return error.InvalidShape;
    const rsh0 = mlx.getShape(rings[0]);
    if (rsh0.len != 3 or rsh0[0] != 1 or rsh0[1] < step_s or rsh0[2] != dim) return error.InvalidShape;
    const ring_rows = rsh0[1];

    var kn_own: mlx.mlx_array = .{ .ctx = null };
    defer if (kn_own.ctx != null) {
        _ = mlx.mlx_array_free(kn_own);
    };
    const kn_c: mlx.mlx_array = if (isRowContiguous(k_new)) k_new else blk_knc: {
        kn_own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&kn_own, k_new, false, s));
        break :blk_knc kn_own;
    };

    var r_ins: [QSA_RING_APPEND_MAX_SLOTS]mlx.mlx_array = undefined;
    var r_owns: [QSA_RING_APPEND_MAX_SLOTS]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (&r_owns) |*ro| {
        if (ro.ctx != null) _ = mlx.mlx_array_free(ro.*);
    };
    for (rings, 0..) |r_arr, bi| {
        if (r_arr.ctx == null or mlx.mlx_array_dtype(r_arr) != dt) return error.InvalidShape;
        const rsh = mlx.getShape(r_arr);
        if (rsh.len != 3 or rsh[0] != 1 or rsh[1] != ring_rows or rsh[2] != dim) return error.InvalidShape;
        if (isRowContiguous(r_arr)) {
            r_ins[bi] = r_arr;
        } else {
            r_owns[bi] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_contiguous(&r_owns[bi], r_arr, false, s));
            r_ins[bi] = r_owns[bi];
        }
    }
    for (rings.len..QSA_RING_APPEND_MAX_SLOTS) |bi| {
        r_ins[bi] = r_ins[0];
    }

    const k_c: c_int = @intCast(rings.len);
    const in_names = [_][*:0]const u8{
        "k_new",
        "r0",  "r1",  "r2",  "r3",  "r4",  "r5",  "r6",  "r7",
        "r8",  "r9",  "r10", "r11", "r12", "r13", "r14", "r15",
        "r16", "r17", "r18", "r19", "r20", "r21", "r22", "r23",
    };

    _ = std.c.pthread_mutex_lock(&g_qsa_mu);
    const kern = compileMetalKernel(
        &g_kern_ring_append_slots,
        "tnx_qsa_ring_append_slots",
        &in_names,
        &.{"out"},
        QSA_SRC_RING_APPEND_SLOTS,
        QSA_HDR_STD,
        false,
    ) catch |err_k| {
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        return err_k;
    };
    const cfg_key = RingAppendSlotsCfgKey{
        .k_cnt = k_c,
        .step_s = step_s,
        .ring_rows = ring_rows,
        .dim = dim,
        .dtype = dt,
    };
    const cfgs = g_cfg_ring_append_slots.get(cfg_key) orelse blk_rcfg: {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        }
        const o_sh = [_]c_int{ k_c, ring_rows, dim };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &o_sh, 3, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 256, 1, k_c));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "S", step_s));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RING_ROWS", ring_rows));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", dim));
        try g_cfg_ring_append_slots.put(cfg_key, .{cfg});
        break :blk_rcfg .{cfg};
    };
    _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

    var ins: [1 + QSA_RING_APPEND_MAX_SLOTS]mlx.mlx_array = undefined;
    ins[0] = kn_c;
    for (0..QSA_RING_APPEND_MAX_SLOTS) |bi| ins[1 + bi] = r_ins[bi];
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, cfgs[0], s));
    var out_arr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_arr);
    try mlx.check(mlx.mlx_vector_array_get(&out_arr, out_vec, 0));
    return out_arr;
}

pub const QsaPooledTreeLane = struct {
    row_off: c_int,
    q_len: c_int,
    /// Host-side historical KV length upper bound (`p0 >= hist_lens[b]` required for split sizing; GPU kernel reads `hist_lens[b]`).
    p0: c_int,
    /// Sparse block top-k (`0` selects dense causal history `0..hist_lens[b]-1` without dereferencing `blocks_all`).
    kb: c_int,
    nb_blk_limit: c_int,
    tree_mode: bool,
};

/// Single-launch pooled `GroupKvPool` sparse+dense (`kb == 0`) QSA gather+SDPA across ALL `B = 1..256` lanes (`QSA_KERNEL == 40`).
/// Takes ONE single pooled KV buffer `kv_pool [cap, 2, hkv, kv_cap, 256]` bf16 (dim 1: `0 = K`, `1 = V`) +
/// `slot_rows [B] int32` + `hist_lens [B] int32`, eliminating all `B_CAP = 12` chunk loops (`12` Metal buffers total!).
/// Accepts `q_all` as `[1, hq, M, 256]` or `[M, hq, 256]` bf16, `new_k_all`/`new_v_all` as `[1, hkv, M, 256]` or `[M, hkv, 256]` bf16,
/// optional `blocks_all` (`[1, M, kb_stride]` or `[M, kb_stride]` int32; may be null if all lanes have `kb == 0`),
/// optional `anc_mask_all` (`[M] uint32`), and optional `dep_in` (`[1] int32` from `qsaKvPoolAppendBatch`).
/// Returns `[1, hq, M, 256]` bf16 (0-ULP bit-exact to `K34`/`K37`!).
pub fn qsaGatherSdpaTreePooled(
    q_all: mlx.mlx_array,
    new_k_all: mlx.mlx_array,
    new_v_all: mlx.mlx_array,
    kv_pool: mlx.mlx_array,
    slot_rows: mlx.mlx_array,
    hist_lens: mlx.mlx_array,
    blocks_all: ?mlx.mlx_array,
    anc_mask_all: ?mlx.mlx_array,
    dep_in: ?mlx.mlx_array,
    lanes: []const QsaPooledTreeLane,
    ratio: c_int,
    scale: f32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return qsaGatherSdpaTreePooledWithOpts(
        q_all, new_k_all, new_v_all, kv_pool, slot_rows, hist_lens,
        blocks_all, anc_mask_all, dep_in, lanes, ratio, scale,
        qsaTreeMultiQMode(), qsaK37FastMode(), s,
    );
}

fn qsaGatherSdpaTreePooledWithOpts(
    q_all: mlx.mlx_array,
    new_k_all: mlx.mlx_array,
    new_v_all: mlx.mlx_array,
    kv_pool: mlx.mlx_array,
    slot_rows: mlx.mlx_array,
    hist_lens: mlx.mlx_array,
    blocks_all: ?mlx.mlx_array,
    anc_mask_all: ?mlx.mlx_array,
    dep_in: ?mlx.mlx_array,
    lanes: []const QsaPooledTreeLane,
    ratio: c_int,
    scale: f32,
    multiq_mode: i32,
    k40_fast_mode: i32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (!mlx.streamIsGpu(s)) return error.InvalidArgument;
    if (q_all.ctx == null or new_k_all.ctx == null or new_v_all.ctx == null or kv_pool.ctx == null or slot_rows.ctx == null or hist_lens.ctx == null) {
        return error.InvalidArgument;
    }
    if (lanes.len == 0 or lanes.len > 256 or ratio <= 0) return error.InvalidShape;

    const q_ndim = mlx.mlx_array_ndim(q_all);
    const nk_ndim = mlx.mlx_array_ndim(new_k_all);
    const nv_ndim = mlx.mlx_array_ndim(new_v_all);
    const pool_ndim = mlx.mlx_array_ndim(kv_pool);
    if ((q_ndim != 4 and q_ndim != 3) or (nk_ndim != 4 and nk_ndim != 3) or nk_ndim != nv_ndim or pool_ndim != 5) {
        return error.InvalidShape;
    }
    const qs = mlx.getShape(q_all);
    const nks = mlx.getShape(new_k_all);
    const nvs = mlx.getShape(new_v_all);
    const ps = mlx.getShape(kv_pool);
    const q_is_3d: bool = (q_ndim == 3);
    const nkv_is_3d: bool = (nk_ndim == 3);
    const hq: c_int = qs[1];
    const m_tot: c_int = if (q_is_3d) qs[0] else qs[2];
    const q_hd: c_int = if (q_is_3d) qs[2] else qs[3];
    if (!q_is_3d and qs[0] != 1) return error.InvalidShape;
    const hkv: c_int = nks[1];
    const nk_m: c_int = if (nkv_is_3d) nks[0] else nks[2];
    const nk_hd: c_int = if (nkv_is_3d) nks[2] else nks[3];
    const nv_hkv: c_int = nvs[1];
    const nv_m: c_int = if (nkv_is_3d) nvs[0] else nvs[2];
    const nv_hd: c_int = if (nkv_is_3d) nvs[2] else nvs[3];
    if (!nkv_is_3d and (nks[0] != 1 or nvs[0] != 1)) return error.InvalidShape;
    if (q_hd != QSA_HEAD_DIM or nk_hd != QSA_HEAD_DIM or nv_hd != QSA_HEAD_DIM) return error.InvalidShape;
    if (hkv <= 0 or nv_hkv != hkv or nk_m != m_tot or nv_m != m_tot or m_tot < 1 or @rem(hq, hkv) != 0) {
        return error.InvalidShape;
    }
    const gqa = @divExact(hq, hkv);
    if (gqa > 32) return error.InvalidShape;

    const pool_cap = ps[0];
    const kv_cap = ps[3];
    if (pool_cap < 1 or pool_cap > 256 or ps[1] != 2 or ps[2] != hkv or kv_cap < 1 or ps[4] != QSA_HEAD_DIM) {
        return error.InvalidShape;
    }
    const q_dt = mlx.mlx_array_dtype(q_all);
    if (q_dt != .bfloat16 or mlx.mlx_array_dtype(new_k_all) != .bfloat16 or
        mlx.mlx_array_dtype(new_v_all) != .bfloat16 or mlx.mlx_array_dtype(kv_pool) != .bfloat16)
    {
        return error.InvalidShape;
    }
    if (mlx.arrayStridesIfAvailable(kv_pool) != null and !isRowContiguous(kv_pool)) {
        return error.InvalidShape;
    }

    const b_cnt: c_int = @intCast(lanes.len);
    if (mlx.mlx_array_dtype(slot_rows) != .int32 or mlx.mlx_array_size(slot_rows) < @as(usize, @intCast(b_cnt))) {
        return error.InvalidShape;
    }
    if (mlx.mlx_array_dtype(hist_lens) != .int32 or mlx.mlx_array_size(hist_lens) < @as(usize, @intCast(b_cnt))) {
        return error.InvalidShape;
    }
    if (anc_mask_all) |am| {
        if (mlx.mlx_array_dtype(am) != .uint32 or mlx.mlx_array_size(am) < @as(usize, @intCast(m_tot))) {
            return error.InvalidShape;
        }
    }
    if (dep_in) |di| {
        if (mlx.mlx_array_dtype(di) != .int32 or mlx.mlx_array_size(di) < 1) return error.InvalidShape;
    }

    var kb_stride: c_int = 8;
    if (blocks_all) |ba| {
        const b_ndim = mlx.mlx_array_ndim(ba);
        const bsh = mlx.getShape(ba);
        if (mlx.mlx_array_dtype(ba) != .int32) return error.InvalidShape;
        if (b_ndim == 3) {
            if (bsh[0] != 1 or bsh[1] != m_tot) return error.InvalidShape;
            kb_stride = bsh[2];
        } else if (b_ndim == 2) {
            if (bsh[0] != m_tot) return error.InvalidShape;
            kb_stride = bsh[1];
        } else {
            return error.InvalidShape;
        }
    }

    var meta_vals: [16 + 256 * 8]i32 = @splat(0);
    var cur_row: c_int = 0;
    var min_w: c_int = 16;
    var max_w: c_int = 1;
    var max_kb: c_int = 0;
    var dense_k40_ok = true;
    for (lanes, 0..) |ln, bi| {
        if (ln.q_len < 1 or ln.q_len > 8 or ln.p0 < 0 or ln.p0 > kv_cap or ln.kb < 0) return error.InvalidShape;
        if (ln.kb > 0 and (blocks_all == null or ln.kb > kb_stride)) return error.InvalidShape;
        if (ln.tree_mode and anc_mask_all == null) return error.InvalidShape;
        if (ln.row_off != cur_row) return error.InvalidShape;
        min_w = @min(min_w, ln.q_len);
        max_w = @max(max_w, ln.q_len);
        max_kb = @max(max_kb, ln.kb);
        if (ln.kb == 0 and @divTrunc(ln.p0, ratio) > 512) dense_k40_ok = false;

        const mb = 16 + bi * 8;
        meta_vals[mb + 0] = ln.row_off;
        meta_vals[mb + 1] = ln.q_len;
        meta_vals[mb + 2] = ln.kb;
        meta_vals[mb + 3] = ln.nb_blk_limit;
        meta_vals[mb + 4] = if (ln.tree_mode) 1 else 0;
        cur_row += ln.q_len;
    }
    if (cur_row != m_tot) return error.InvalidShape;

    const max_w_limit: c_int = if (qsaK37W8Enabled()) 8 else 5;
    const use_multiq = (multiq_mode == 2) and
        dense_k40_ok and
        (gqa == 8) and
        (ratio >= 4 and ratio <= 8) and
        (min_w >= 2 and max_w <= max_w_limit) and
        (max_kb <= 512);
    const ch: c_int = if (max_w == 1)
        32
    else if ((multiq_mode == 1 or use_multiq) and lanes.len >= 4)
        256
    else
        64;
    var max_ns: c_int = 1;
    for (lanes) |ln| {
        const max_l: c_int = if (ln.kb == 0)
            ln.p0 + ln.q_len
        else blk_ml: {
            const complete_nb: c_int = @divTrunc(ln.p0, ratio);
            const extra_blks: c_int = if (ln.nb_blk_limit > 0) @max(@as(c_int, 1), ln.nb_blk_limit - complete_nb) else @divTrunc(ln.q_len + ratio - 1, ratio);
            const max_sel: c_int = @min(complete_nb + extra_blks, ln.kb);
            break :blk_ml max_sel * ratio + ratio + 16;
        };
        max_ns = @max(max_ns, @max(@as(c_int, 1), @divTrunc(max_l + ch - 1, ch)));
    }
    if (max_ns > QSA_DECODE_MAX_NS) return error.TurboNaxBadShape;

    const scale_bits: i32 = @bitCast(scale);
    meta_vals[0] = ratio;
    meta_vals[1] = scale_bits;
    meta_vals[2] = m_tot;
    meta_vals[3] = kb_stride;
    meta_vals[4] = b_cnt;
    meta_vals[5] = pool_cap;
    meta_vals[6] = hkv;
    meta_vals[7] = kv_cap;
    meta_vals[8] = if (q_is_3d) 1 else 0;
    meta_vals[9] = if (nkv_is_3d) 1 else 0;
    meta_vals[10] = hq;

    const meta_len: usize = 16 + lanes.len * 8;
    const meta_arr = mlx.mlx_array_new_data(&meta_vals, &[_]c_int{@intCast(meta_len)}, 1, .int32);
    defer _ = mlx.mlx_array_free(meta_arr);

    var q_own: mlx.mlx_array = .{ .ctx = null };
    defer if (q_own.ctx != null) {
        _ = mlx.mlx_array_free(q_own);
    };
    const q_c: mlx.mlx_array = if (isRowContiguous(q_all)) q_all else blk_qc: {
        q_own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&q_own, q_all, false, s));
        break :blk_qc q_own;
    };
    var nk_own: mlx.mlx_array = .{ .ctx = null };
    defer if (nk_own.ctx != null) {
        _ = mlx.mlx_array_free(nk_own);
    };
    const nk_c: mlx.mlx_array = if (isRowContiguous(new_k_all)) new_k_all else blk_nkc: {
        nk_own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&nk_own, new_k_all, false, s));
        break :blk_nkc nk_own;
    };
    var nv_own: mlx.mlx_array = .{ .ctx = null };
    defer if (nv_own.ctx != null) {
        _ = mlx.mlx_array_free(nv_own);
    };
    const nv_c: mlx.mlx_array = if (isRowContiguous(new_v_all)) new_v_all else blk_nvc: {
        nv_own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&nv_own, new_v_all, false, s));
        break :blk_nvc nv_own;
    };
    var blk_own: mlx.mlx_array = .{ .ctx = null };
    defer if (blk_own.ctx != null) {
        _ = mlx.mlx_array_free(blk_own);
    };
    const blk_pre: ?mlx.mlx_array = if (blocks_all) |ba| (if (isRowContiguous(ba)) ba else blk_bc: {
        blk_own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&blk_own, ba, false, s));
        break :blk_bc blk_own;
    }) else null;
    var sr_own: mlx.mlx_array = .{ .ctx = null };
    defer if (sr_own.ctx != null) {
        _ = mlx.mlx_array_free(sr_own);
    };
    const sr_c: mlx.mlx_array = if (isRowContiguous(slot_rows)) slot_rows else blk_src: {
        sr_own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&sr_own, slot_rows, false, s));
        break :blk_src sr_own;
    };
    var hl_own: mlx.mlx_array = .{ .ctx = null };
    defer if (hl_own.ctx != null) {
        _ = mlx.mlx_array_free(hl_own);
    };
    const hl_c: mlx.mlx_array = if (isRowContiguous(hist_lens)) hist_lens else blk_hlc: {
        hl_own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&hl_own, hist_lens, false, s));
        break :blk_hlc hl_own;
    };
    var anc_own: mlx.mlx_array = .{ .ctx = null };
    defer if (anc_own.ctx != null) {
        _ = mlx.mlx_array_free(anc_own);
    };
    const anc_in: mlx.mlx_array = if (anc_mask_all) |am| (if (isRowContiguous(am)) am else blk_amc: {
        anc_own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&anc_own, am, false, s));
        break :blk_amc anc_own;
    }) else blk_ad: {
        const z: [16]u32 = @splat(0);
        anc_own = mlx.mlx_array_new_data(&z, &[_]c_int{16}, 1, .uint32);
        break :blk_ad anc_own;
    };

    const p_in_names = [_][*:0]const u8{
        "qb", "nkb", "nvb", "blkb", "ancb", "kv_pool", "slot_rows", "hist_lens", "metab", "dep_in",
    };

    _ = std.c.pthread_mutex_lock(&g_qsa_mu);
    const blk_c: mlx.mlx_array = blk_pre orelse getDummyBlocks();
    const dep_arr: mlx.mlx_array = dep_in orelse getDummyDep();

    const merge_kern = compileMetalKernel(
        &g_kern_small_s_merge,
        "tnx_qsa_small_s_merge",
        &.{ "pacc", "pml" },
        &.{"out"},
        QSA_SRC_SMALL_S_MERGE,
        QSA_HDR_STD,
        false,
    ) catch |err_k| {
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        return err_k;
    };

    const k40_fm: i32 = if (use_multiq and (k40_fast_mode == 1 or k40_fast_mode == 2)) k40_fast_mode else 0;
    const use_w8_kern = use_multiq and (k40_fm == 0) and (max_w > 5);
    const parts_kern = (if (use_multiq) switch (k40_fm) {
        1 => compileMetalKernel(
            &g_kern_tree_dec_pooled_multiq_f1,
            "tnx_qsa_tree_dec_pooled_multiq_f1",
            &p_in_names,
            &.{ "pacc", "pml" },
            QSA_SRC_TREE_DEC_POOLED_MULTIQ_F1,
            QSA_HDR_STD,
            false,
        ),
        2 => compileMetalKernel(
            &g_kern_tree_dec_pooled_multiq_f2,
            "tnx_qsa_tree_dec_pooled_multiq_f2",
            &p_in_names,
            &.{ "pacc", "pml" },
            QSA_SRC_TREE_DEC_POOLED_MULTIQ_F2,
            QSA_HDR_STD,
            false,
        ),
        else => if (use_w8_kern) compileMetalKernel(
            &g_kern_tree_dec_pooled_multiq_w8,
            "tnx_qsa_tree_dec_pooled_multiq_w8",
            &p_in_names,
            &.{ "pacc", "pml" },
            QSA_SRC_TREE_DEC_POOLED_MULTIQ_W8,
            QSA_HDR_STD,
            false,
        ) else compileMetalKernel(
            &g_kern_tree_dec_pooled_multiq,
            "tnx_qsa_tree_dec_pooled_multiq",
            &p_in_names,
            &.{ "pacc", "pml" },
            QSA_SRC_TREE_DEC_POOLED_MULTIQ,
            QSA_HDR_STD,
            false,
        ),
    } else compileMetalKernel(
        &g_kern_tree_dec_pooled,
        "tnx_qsa_tree_dec_pooled",
        &p_in_names,
        &.{ "pacc", "pml" },
        QSA_SRC_TREE_DEC_POOLED,
        QSA_HDR_STD,
        false,
    )) catch |err_k| {
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        return err_k;
    };

    const cfgs: [2]mlx.mlx_fast_metal_kernel_config = if (use_multiq) blk_mq_o: {
        const max_w_tpl: c_int = if (k40_fm != 0)
            (if (max_w <= 4) @as(c_int, 4) else if (max_w <= 5) @as(c_int, 5) else if (max_w == 6) @as(c_int, 6) else @as(c_int, 8))
        else if (use_w8_kern)
            (if (max_w == 6) @as(c_int, 6) else @as(c_int, 8))
        else
            0;
        const mq_key = TreeDecPooledMultiQCfgKey{
            .hq = hq,
            .hkv = hkv,
            .gqa = gqa,
            .n_act = b_cnt,
            .m_tot = m_tot,
            .ns = max_ns,
            .max_w = max_w_tpl,
            .dtype = q_dt,
        };
        break :blk_mq_o g_cfg_tree_dec_pooled_multiq.get(mq_key) orelse blk_mq_c: {
            const p_cfg = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(p_cfg);
                _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            }
            const pacc_sh = [_]c_int{ hq, m_tot, max_ns, QSA_HEAD_DIM };
            const pml_sh = [_]c_int{ hq, m_tot, max_ns, 2 };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(p_cfg, &pacc_sh, 4, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(p_cfg, &pml_sh, 4, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(p_cfg, max_ns * gqa * 32, hkv, b_cnt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(p_cfg, gqa * 32, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(p_cfg, "T", q_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(p_cfg, "GQA", gqa));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(p_cfg, "NS", max_ns));
            if (max_w_tpl > 0) {
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(p_cfg, "MAX_W", max_w_tpl));
            }

            const m_cfg = mlx.mlx_fast_metal_kernel_config_new();
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(m_cfg);
            const out_sh = [_]c_int{ 1, hq, m_tot, QSA_HEAD_DIM };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(m_cfg, &out_sh, 4, q_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(m_cfg, QSA_HEAD_DIM, m_tot, hq));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(m_cfg, QSA_HEAD_DIM, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(m_cfg, "T", q_dt));

            try g_cfg_tree_dec_pooled_multiq.put(mq_key, .{ p_cfg, m_cfg });
            break :blk_mq_c .{ p_cfg, m_cfg };
        };
    } else blk_pq_o: {
        const pq_key = TreeDecPooledCfgKey{
            .hq = hq,
            .hkv = hkv,
            .gqa = gqa,
            .m_tot = m_tot,
            .ns = max_ns,
            .ch = ch,
            .dtype = q_dt,
        };
        break :blk_pq_o g_cfg_tree_dec_pooled.get(pq_key) orelse blk_pq_c: {
            const p_cfg = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(p_cfg);
                _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
            }
            const pacc_sh = [_]c_int{ hq, m_tot, max_ns, QSA_HEAD_DIM };
            const pml_sh = [_]c_int{ hq, m_tot, max_ns, 2 };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(p_cfg, &pacc_sh, 4, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(p_cfg, &pml_sh, 4, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(p_cfg, max_ns * gqa * 32, hkv, m_tot));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(p_cfg, gqa * 32, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(p_cfg, "T", q_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(p_cfg, "GQA", gqa));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(p_cfg, "CH", ch));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(p_cfg, "NS", max_ns));

            const m_cfg = mlx.mlx_fast_metal_kernel_config_new();
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(m_cfg);
            const out_sh = [_]c_int{ 1, hq, m_tot, QSA_HEAD_DIM };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(m_cfg, &out_sh, 4, q_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(m_cfg, QSA_HEAD_DIM, m_tot, hq));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(m_cfg, QSA_HEAD_DIM, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(m_cfg, "T", q_dt));

            try g_cfg_tree_dec_pooled.put(pq_key, .{ p_cfg, m_cfg });
            break :blk_pq_c .{ p_cfg, m_cfg };
        };
    };
    _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

    const p_ins = [_]mlx.mlx_array{ q_c, nk_c, nv_c, blk_c, anc_in, kv_pool, sr_c, hl_c, meta_arr, dep_arr };
    const p_in_vec = mlx.mlx_vector_array_new_data(&p_ins, p_ins.len);
    defer _ = mlx.mlx_vector_array_free(p_in_vec);
    var p_out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(p_out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&p_out_vec, parts_kern, p_in_vec, cfgs[0], s));

    var pacc_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pacc_arr);
    var pml_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pml_arr);
    try mlx.check(mlx.mlx_vector_array_get(&pacc_arr, p_out_vec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&pml_arr, p_out_vec, 1));

    const m_ins = [_]mlx.mlx_array{ pacc_arr, pml_arr };
    const m_in_vec = mlx.mlx_vector_array_new_data(&m_ins, m_ins.len);
    defer _ = mlx.mlx_vector_array_free(m_in_vec);
    var m_out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(m_out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&m_out_vec, merge_kern, m_in_vec, cfgs[1], s));

    var out_arr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_arr);
    try mlx.check(mlx.mlx_vector_array_get(&out_arr, m_out_vec, 0));
    return out_arr;
}

fn qsaKvPoolAppendBatchImpl(
    kv_pool: mlx.mlx_array,
    k_acc: mlx.mlx_array,
    v_acc: mlx.mlx_array,
    slot_rows: mlx.mlx_array,
    dst_offsets: mlx.mlx_array,
    acc_src_offsets: mlx.mlx_array,
    acc_lens: mlx.mlx_array,
    dep_in: ?mlx.mlx_array,
    batch: c_int,
    max_acc_len: c_int,
    path_pack: bool,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (!mlx.streamIsGpu(s)) return error.InvalidArgument;
    if (kv_pool.ctx == null or k_acc.ctx == null or v_acc.ctx == null or
        slot_rows.ctx == null or dst_offsets.ctx == null or acc_src_offsets.ctx == null or acc_lens.ctx == null)
    {
        return error.InvalidArgument;
    }
    if (batch < 1 or batch > 256 or max_acc_len < 0 or max_acc_len > 64) return error.InvalidShape;
    if (mlx.mlx_array_ndim(kv_pool) != 5) return error.InvalidShape;
    const ps = mlx.getShape(kv_pool);
    const pool_cap = ps[0];
    const hkv = ps[2];
    const kv_cap = ps[3];
    if (pool_cap < 1 or pool_cap > 256 or ps[1] != 2 or hkv < 1 or kv_cap < 1 or ps[4] != QSA_HEAD_DIM) {
        return error.InvalidShape;
    }
    const dt = mlx.mlx_array_dtype(kv_pool);
    if (dt != .bfloat16 or mlx.mlx_array_dtype(k_acc) != dt or mlx.mlx_array_dtype(v_acc) != dt) {
        return error.InvalidShape;
    }
    if (mlx.arrayStridesIfAvailable(kv_pool) != null and !isRowContiguous(kv_pool)) {
        return error.InvalidShape;
    }

    const k_ndim = mlx.mlx_array_ndim(k_acc);
    const v_ndim = mlx.mlx_array_ndim(v_acc);
    if ((k_ndim != 4 and k_ndim != 3) or k_ndim != v_ndim) return error.InvalidShape;
    const ks = mlx.getShape(k_acc);
    const vs = mlx.getShape(v_acc);
    const is_3d_kv: bool = (k_ndim == 3);
    const m_src: c_int = if (is_3d_kv) ks[0] else ks[2];
    if (is_3d_kv) {
        if (ks[1] != hkv or ks[2] != QSA_HEAD_DIM or vs[0] != m_src or vs[1] != hkv or vs[2] != QSA_HEAD_DIM) {
            return error.InvalidShape;
        }
    } else {
        if (ks[0] != 1 or ks[1] != hkv or ks[3] != QSA_HEAD_DIM or vs[0] != 1 or vs[1] != hkv or vs[2] != m_src or vs[3] != QSA_HEAD_DIM) {
            return error.InvalidShape;
        }
    }
    if (m_src < 1) return error.InvalidShape;

    const b_u: usize = @intCast(batch);
    for ([_]mlx.mlx_array{ slot_rows, dst_offsets, acc_src_offsets, acc_lens }) |ia| {
        if (mlx.mlx_array_dtype(ia) != .int32 or mlx.mlx_array_size(ia) < b_u) return error.InvalidShape;
    }
    if (dep_in) |di| {
        if (mlx.mlx_array_dtype(di) != .int32 or mlx.mlx_array_size(di) < 1) return error.InvalidShape;
    }

    var k_own: mlx.mlx_array = .{ .ctx = null };
    defer if (k_own.ctx != null) {
        _ = mlx.mlx_array_free(k_own);
    };
    const k_c: mlx.mlx_array = if (isRowContiguous(k_acc)) k_acc else blk_kc: {
        k_own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&k_own, k_acc, false, s));
        break :blk_kc k_own;
    };
    var v_own: mlx.mlx_array = .{ .ctx = null };
    defer if (v_own.ctx != null) {
        _ = mlx.mlx_array_free(v_own);
    };
    const v_c: mlx.mlx_array = if (isRowContiguous(v_acc)) v_acc else blk_vc: {
        v_own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&v_own, v_acc, false, s));
        break :blk_vc v_own;
    };
    var sr_own: mlx.mlx_array = .{ .ctx = null };
    defer if (sr_own.ctx != null) {
        _ = mlx.mlx_array_free(sr_own);
    };
    const sr_c: mlx.mlx_array = if (isRowContiguous(slot_rows)) slot_rows else blk_src: {
        sr_own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&sr_own, slot_rows, false, s));
        break :blk_src sr_own;
    };
    var dst_own: mlx.mlx_array = .{ .ctx = null };
    defer if (dst_own.ctx != null) {
        _ = mlx.mlx_array_free(dst_own);
    };
    const dst_c: mlx.mlx_array = if (isRowContiguous(dst_offsets)) dst_offsets else blk_dc: {
        dst_own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&dst_own, dst_offsets, false, s));
        break :blk_dc dst_own;
    };
    var src_own: mlx.mlx_array = .{ .ctx = null };
    defer if (src_own.ctx != null) {
        _ = mlx.mlx_array_free(src_own);
    };
    const src_c: mlx.mlx_array = if (isRowContiguous(acc_src_offsets)) acc_src_offsets else blk_sc: {
        src_own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&src_own, acc_src_offsets, false, s));
        break :blk_sc src_own;
    };
    var len_own: mlx.mlx_array = .{ .ctx = null };
    defer if (len_own.ctx != null) {
        _ = mlx.mlx_array_free(len_own);
    };
    const len_c: mlx.mlx_array = if (isRowContiguous(acc_lens)) acc_lens else blk_lc: {
        len_own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&len_own, acc_lens, false, s));
        break :blk_lc len_own;
    };

    const grid_t: c_int = @max(max_acc_len, 1);
    const pvals = [_]i32{ batch, pool_cap, hkv, kv_cap, m_src, max_acc_len, if (is_3d_kv) 1 else 0, 0 };
    const params_arr = mlx.mlx_array_new_data(&pvals, &[_]c_int{8}, 1, .int32);
    defer _ = mlx.mlx_array_free(params_arr);

    _ = std.c.pthread_mutex_lock(&g_qsa_mu);
    const dep_arr: mlx.mlx_array = dep_in orelse getDummyDep();
    const kern = compileMetalKernel(
        if (path_pack) &g_kern_kv_pool_append_batch_pathpack else &g_kern_kv_pool_append_batch,
        if (path_pack) "tnx_qsa_kv_pool_append_batch_pathpack" else "tnx_qsa_kv_pool_append_batch",
        &.{ "kv_pool", "k_acc", "v_acc", "slot_rows", "dst_offsets", "acc_src_offsets", "acc_lens", "params", "dep_in" },
        &.{"dep_out"},
        if (path_pack) QSA_SRC_KV_POOL_APPEND_BATCH_PATHPACK else QSA_SRC_KV_POOL_APPEND_BATCH,
        QSA_HDR_STD,
        false,
    ) catch |err_k| {
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        return err_k;
    };
    const cfg_key = KvPoolAppendBatchCfgKey{ .b_cnt = batch, .hkv = hkv, .max_acc_len = grid_t, .dtype = dt, .path_pack = path_pack };
    const cfgs = g_cfg_kv_pool_append_batch.get(cfg_key) orelse blk_cfg: {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        }
        const dep_sh = [_]c_int{1};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &dep_sh, 1, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32 * grid_t, 2 * hkv, batch));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
        try g_cfg_kv_pool_append_batch.put(cfg_key, .{cfg});
        break :blk_cfg .{cfg};
    };
    _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

    const ins = [_]mlx.mlx_array{ kv_pool, k_c, v_c, sr_c, dst_c, src_c, len_c, params_arr, dep_arr };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, cfgs[0], s));

    var dep_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(dep_out);
    try mlx.check(mlx.mlx_vector_array_get(&dep_out, out_vec, 0));
    return dep_out;
}

/// Single-launch batched in-place KV pool append for ALL `B = 1..256` lanes (`QSA_KERNEL == 41`).
/// Mutates `kv_pool [cap, 2, hkv, kv_cap, 256]` bf16 (contiguous, dim 1: `0 = K`, `1 = V`) in-place
/// from `k_acc`/`v_acc` (`[1, hkv, M_src, 256]` or `[M_src, hkv, 256]` bf16) using `slot_rows [B]`,
/// `dst_offsets [B]`, `acc_src_offsets [B]`, `acc_lens [B]` (all `int32`), and optional `dep_in [1] int32`.
/// Returns `dep_out [1] int32` sync token so Round `r+1`'s `qsaGatherSdpaTreePooled` orders strictly after this write!
pub fn qsaKvPoolAppendBatch(
    kv_pool: mlx.mlx_array,
    k_acc: mlx.mlx_array,
    v_acc: mlx.mlx_array,
    slot_rows: mlx.mlx_array,
    dst_offsets: mlx.mlx_array,
    acc_src_offsets: mlx.mlx_array,
    acc_lens: mlx.mlx_array,
    dep_in: ?mlx.mlx_array,
    batch: c_int,
    max_acc_len: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return qsaKvPoolAppendBatchImpl(kv_pool, k_acc, v_acc, slot_rows, dst_offsets, acc_src_offsets, acc_lens, dep_in, batch, max_acc_len, false, s);
}

/// Single-launch batched in-place KV pool append with packed fork paths (`QSA_KERNEL == 41`, `PATH_PACK == 1`).
/// `acc_packs [B] int32` carries `L | (n0 << 4) | (n1 << 6) | (n2 << 8) | (n3 << 10)` (`L in 0..4`, `n_j in 0..3`).
pub fn qsaKvPoolAppendBatchPathPack(
    kv_pool: mlx.mlx_array,
    k_acc: mlx.mlx_array,
    v_acc: mlx.mlx_array,
    slot_rows: mlx.mlx_array,
    dst_offsets: mlx.mlx_array,
    acc_src_offsets: mlx.mlx_array,
    acc_packs: mlx.mlx_array,
    dep_in: ?mlx.mlx_array,
    batch: c_int,
    max_acc_len: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return qsaKvPoolAppendBatchImpl(kv_pool, k_acc, v_acc, slot_rows, dst_offsets, acc_src_offsets, acc_packs, dep_in, batch, max_acc_len, true, s);
}

fn qsaPoolCommitTailsAndBlocksImpl(
    raw_tail_pool: mlx.mlx_array,
    pooled_k_pool: mlx.mlx_array,
    raw_k_all: mlx.mlx_array,
    idx_k_norm: mlx.mlx_array,
    slot_rows: mlx.mlx_array,
    acc_src_offsets: mlx.mlx_array,
    acc_lens: mlx.mlx_array,
    old_tail_lens: mlx.mlx_array,
    dst_blk_offsets: mlx.mlx_array,
    dep_in: ?mlx.mlx_array,
    batch: c_int,
    rope_dims: c_int,
    rope_theta: f32,
    eps: f32,
    path_pack: bool,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (!mlx.streamIsGpu(s)) return error.InvalidArgument;
    if (raw_tail_pool.ctx == null or pooled_k_pool.ctx == null or raw_k_all.ctx == null or idx_k_norm.ctx == null or
        slot_rows.ctx == null or acc_src_offsets.ctx == null or acc_lens.ctx == null or
        old_tail_lens.ctx == null or dst_blk_offsets.ctx == null)
    {
        return error.InvalidArgument;
    }
    if (batch < 1 or batch > 256 or (rope_dims != 64 and rope_dims != 0)) return error.InvalidShape;
    if (mlx.mlx_array_ndim(raw_tail_pool) != 3 or mlx.mlx_array_ndim(pooled_k_pool) != 3) return error.InvalidShape;
    const tsh = mlx.getShape(raw_tail_pool);
    const psh = mlx.getShape(pooled_k_pool);
    const pool_cap = tsh[0];
    const max_nb = psh[1];
    if (pool_cap < 1 or pool_cap > 256 or tsh[1] != 3 or tsh[2] != QSA_IDX_DIM) return error.InvalidShape;
    if (psh[0] != pool_cap or max_nb < 1 or psh[2] != QSA_IDX_DIM) return error.InvalidShape;
    if (mlx.mlx_array_dtype(raw_tail_pool) != .bfloat16 or mlx.mlx_array_dtype(pooled_k_pool) != .bfloat16 or
        mlx.mlx_array_dtype(raw_k_all) != .bfloat16)
    {
        return error.InvalidShape;
    }
    if (mlx.arrayStridesIfAvailable(raw_tail_pool) != null and !isRowContiguous(raw_tail_pool)) return error.InvalidShape;
    if (mlx.arrayStridesIfAvailable(pooled_k_pool) != null and !isRowContiguous(pooled_k_pool)) return error.InvalidShape;

    const r_ndim = mlx.mlx_array_ndim(raw_k_all);
    const rsh = mlx.getShape(raw_k_all);
    if ((r_ndim != 2 and r_ndim != 3) or rsh[r_ndim - 1] != QSA_IDX_DIM) return error.InvalidShape;
    if (r_ndim == 3 and rsh[0] != 1) return error.InvalidShape;
    const m_tot = rsh[r_ndim - 2];
    if (m_tot < 1) return error.InvalidShape;

    const knorm_dt = mlx.mlx_array_dtype(idx_k_norm);
    if (knorm_dt != .bfloat16 and knorm_dt != .float16 and knorm_dt != .float32) return error.InvalidShape;
    if (mlx.mlx_array_size(idx_k_norm) != QSA_IDX_DIM) return error.InvalidShape;

    const b_u: usize = @intCast(batch);
    for ([_]mlx.mlx_array{ slot_rows, acc_src_offsets, acc_lens, old_tail_lens, dst_blk_offsets }) |ia| {
        if (mlx.mlx_array_dtype(ia) != .int32 or mlx.mlx_array_size(ia) < b_u) return error.InvalidShape;
    }
    if (dep_in) |di| {
        if (mlx.mlx_array_dtype(di) != .int32 or mlx.mlx_array_size(di) < 1) return error.InvalidShape;
    }

    var rk_own: mlx.mlx_array = .{ .ctx = null };
    defer if (rk_own.ctx != null) {
        _ = mlx.mlx_array_free(rk_own);
    };
    const rk_c: mlx.mlx_array = if (isRowContiguous(raw_k_all)) raw_k_all else blk_rkc: {
        rk_own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&rk_own, raw_k_all, false, s));
        break :blk_rkc rk_own;
    };
    var kn_own: mlx.mlx_array = .{ .ctx = null };
    defer if (kn_own.ctx != null) {
        _ = mlx.mlx_array_free(kn_own);
    };
    const kn_c: mlx.mlx_array = if (isRowContiguous(idx_k_norm)) idx_k_norm else blk_knc: {
        kn_own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&kn_own, idx_k_norm, false, s));
        break :blk_knc kn_own;
    };
    var sr_own: mlx.mlx_array = .{ .ctx = null };
    defer if (sr_own.ctx != null) {
        _ = mlx.mlx_array_free(sr_own);
    };
    const sr_c: mlx.mlx_array = if (isRowContiguous(slot_rows)) slot_rows else blk_src: {
        sr_own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&sr_own, slot_rows, false, s));
        break :blk_src sr_own;
    };
    var so_own: mlx.mlx_array = .{ .ctx = null };
    defer if (so_own.ctx != null) {
        _ = mlx.mlx_array_free(so_own);
    };
    const so_c: mlx.mlx_array = if (isRowContiguous(acc_src_offsets)) acc_src_offsets else blk_soc: {
        so_own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&so_own, acc_src_offsets, false, s));
        break :blk_soc so_own;
    };
    var al_own: mlx.mlx_array = .{ .ctx = null };
    defer if (al_own.ctx != null) {
        _ = mlx.mlx_array_free(al_own);
    };
    const al_c: mlx.mlx_array = if (isRowContiguous(acc_lens)) acc_lens else blk_alc: {
        al_own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&al_own, acc_lens, false, s));
        break :blk_alc al_own;
    };
    var ot_own: mlx.mlx_array = .{ .ctx = null };
    defer if (ot_own.ctx != null) {
        _ = mlx.mlx_array_free(ot_own);
    };
    const ot_c: mlx.mlx_array = if (isRowContiguous(old_tail_lens)) old_tail_lens else blk_otc: {
        ot_own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&ot_own, old_tail_lens, false, s));
        break :blk_otc ot_own;
    };
    var db_own: mlx.mlx_array = .{ .ctx = null };
    defer if (db_own.ctx != null) {
        _ = mlx.mlx_array_free(db_own);
    };
    const db_c: mlx.mlx_array = if (isRowContiguous(dst_blk_offsets)) dst_blk_offsets else blk_dbc: {
        db_own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&db_own, dst_blk_offsets, false, s));
        break :blk_dbc db_own;
    };

    const theta_bits: i32 = @bitCast(rope_theta);
    const eps_bits: i32 = @bitCast(eps);
    const pvals = [_]i32{ batch, pool_cap, max_nb, m_tot, rope_dims, theta_bits, eps_bits, 0 };
    const params_arr = mlx.mlx_array_new_data(&pvals, &[_]c_int{8}, 1, .int32);
    defer _ = mlx.mlx_array_free(params_arr);

    _ = std.c.pthread_mutex_lock(&g_qsa_mu);
    const dep_arr: mlx.mlx_array = dep_in orelse getDummyDep();
    const kern = compileMetalKernel(
        if (path_pack) &g_kern_pool_commit_tails_blocks_pathpack else &g_kern_pool_commit_tails_blocks,
        if (path_pack) "tnx_qsa_pool_commit_tails_blocks_pathpack" else "tnx_qsa_pool_commit_tails_blocks",
        &.{ "raw_tail_pool", "pooled_k_pool", "raw_k_all", "knorm", "slot_rows", "acc_src_offsets", "acc_lens", "old_tail_lens", "dst_blk_offsets", "params", "dep_in" },
        &.{"dep_out"},
        if (path_pack) QSA_SRC_POOL_COMMIT_TAILS_BLOCKS_PATHPACK else QSA_SRC_POOL_COMMIT_TAILS_BLOCKS,
        QSA_HDR_STD,
        false,
    ) catch |err_k| {
        _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        return err_k;
    };
    const cfg_key = PoolCommitTailsBlocksCfgKey{ .b_cnt = batch, .knorm_dt = knorm_dt, .path_pack = path_pack };
    const cfgs = g_cfg_pool_commit_tails_blocks.get(cfg_key) orelse blk_cfg: {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            _ = std.c.pthread_mutex_unlock(&g_qsa_mu);
        }
        const dep_sh = [_]c_int{1};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &dep_sh, 1, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, batch, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "KNORM_T", knorm_dt));
        try g_cfg_pool_commit_tails_blocks.put(cfg_key, .{cfg});
        break :blk_cfg .{cfg};
    };
    _ = std.c.pthread_mutex_unlock(&g_qsa_mu);

    const ins = [_]mlx.mlx_array{ raw_tail_pool, pooled_k_pool, rk_c, kn_c, sr_c, so_c, al_c, ot_c, db_c, params_arr, dep_arr };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, cfgs[0], s));

    var dep_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(dep_out);
    try mlx.check(mlx.mlx_vector_array_get(&dep_out, out_vec, 0));
    return dep_out;
}

/// Single-launch batched in-place QSA `raw_tail_pool [cap, 3, 128]` + `pooled_k_pool [cap, max_nb, 128]` commit
/// (`ratio = 4`, `D = 128`, `QSA_KERNEL == 42`) for ALL `B = 1..256` lanes. Exact 0-ULP match with `qsaPoolNormRopeQuant`.
/// Mutates `raw_tail_pool` and `pooled_k_pool` in-place from `raw_k_all` (`[1, M_tot, 128]` or `[M_tot, 128]` bf16),
/// `idx_k_norm [128]`, and per-lane `[B] int32` arrays `slot_rows, acc_src_offsets, acc_lens, old_tail_lens, dst_blk_offsets`.
/// Returns `dep_out [1] int32` sync token!
pub fn qsaPoolCommitTailsAndBlocks(
    raw_tail_pool: mlx.mlx_array,
    pooled_k_pool: mlx.mlx_array,
    raw_k_all: mlx.mlx_array,
    idx_k_norm: mlx.mlx_array,
    slot_rows: mlx.mlx_array,
    acc_src_offsets: mlx.mlx_array,
    acc_lens: mlx.mlx_array,
    old_tail_lens: mlx.mlx_array,
    dst_blk_offsets: mlx.mlx_array,
    dep_in: ?mlx.mlx_array,
    batch: c_int,
    rope_dims: c_int,
    rope_theta: f32,
    eps: f32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return qsaPoolCommitTailsAndBlocksImpl(
        raw_tail_pool, pooled_k_pool, raw_k_all, idx_k_norm,
        slot_rows, acc_src_offsets, acc_lens, old_tail_lens, dst_blk_offsets, dep_in,
        batch, rope_dims, rope_theta, eps, false, s,
    );
}

/// Single-launch batched in-place QSA `raw_tail_pool` + `pooled_k_pool` commit with packed fork paths
/// (`QSA_KERNEL == 42`, `PATH_PACK == 1`). `acc_packs [B] int32` carries `L | (n0 << 4) | (n1 << 6) | (n2 << 8) | (n3 << 10)`.
pub fn qsaPoolCommitTailsAndBlocksPathPack(
    raw_tail_pool: mlx.mlx_array,
    pooled_k_pool: mlx.mlx_array,
    raw_k_all: mlx.mlx_array,
    idx_k_norm: mlx.mlx_array,
    slot_rows: mlx.mlx_array,
    acc_src_offsets: mlx.mlx_array,
    acc_packs: mlx.mlx_array,
    old_tail_lens: mlx.mlx_array,
    dst_blk_offsets: mlx.mlx_array,
    dep_in: ?mlx.mlx_array,
    batch: c_int,
    rope_dims: c_int,
    rope_theta: f32,
    eps: f32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return qsaPoolCommitTailsAndBlocksImpl(
        raw_tail_pool, pooled_k_pool, raw_k_all, idx_k_norm,
        slot_rows, acc_src_offsets, acc_packs, old_tail_lens, dst_blk_offsets, dep_in,
        batch, rope_dims, rope_theta, eps, true, s,
    );
}

// ── Parity Tests ──────────────────────────────────────────────────────────────

fn testRandBf16(shape_sl: []const c_int, seed_val: u64, stream: mlx.mlx_stream) !mlx.mlx_array {
    var key_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key_arr);
    try mlx.check(mlx.mlx_random_key(&key_arr, seed_val));
    var f_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f_arr);
    try mlx.check(mlx.mlx_random_normal(&f_arr, shape_sl.ptr, shape_sl.len, .float32, 0.0, 1.0, key_arr, stream));
    var bf_arr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(bf_arr);
    try mlx.check(mlx.mlx_astype(&bf_arr, f_arr, .bfloat16, stream));
    return bf_arr;
}

fn readHostF32(alloc: std.mem.Allocator, arr: mlx.mlx_array, stream: mlx.mlx_stream) ![]f32 {
    var f_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f_arr);
    try mlx.check(mlx.mlx_astype(&f_arr, arr, .float32, stream));
    var c_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c_arr);
    try mlx.check(mlx.mlx_contiguous(&c_arr, f_arr, false, stream));
    try mlx.check(mlx.mlx_array_eval(c_arr));
    const len_u: usize = mlx.mlx_array_size(c_arr);
    const out_buf = try alloc.alloc(f32, len_u);
    if (len_u > 0) {
        const ptr = mlx.mlx_array_data_float32(c_arr) orelse return error.Unreadable;
        @memcpy(out_buf, ptr[0..len_u]);
    }
    return out_buf;
}

fn readHostI32(alloc: std.mem.Allocator, arr: mlx.mlx_array, stream: mlx.mlx_stream) ![]i32 {
    var c_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c_arr);
    try mlx.check(mlx.mlx_contiguous(&c_arr, arr, false, stream));
    try mlx.check(mlx.mlx_array_eval(c_arr));
    const len_u: usize = mlx.mlx_array_size(c_arr);
    const out_buf = try alloc.alloc(i32, len_u);
    if (len_u > 0) {
        const ptr = mlx.mlx_array_data_int32(c_arr) orelse return error.Unreadable;
        @memcpy(out_buf, ptr[0..len_u]);
    }
    return out_buf;
}

fn expectF32Close(alloc: std.mem.Allocator, got_arr: mlx.mlx_array, ref_arr: mlx.mlx_array, abs_tol: f32, rel_tol: f32, stream: mlx.mlx_stream) !void {
    const got_h = try readHostF32(alloc, got_arr, stream);
    defer alloc.free(got_h);
    const ref_h = try readHostF32(alloc, ref_arr, stream);
    defer alloc.free(ref_h);
    if (got_h.len != ref_h.len) return error.ParityShapeMismatch;
    for (got_h, ref_h, 0..) |g_val, r_val, elem_idx| {
        if (!std.math.isFinite(g_val) or !std.math.isFinite(r_val)) return error.ParityNonFinite;
        const diff = @abs(g_val - r_val);
        const lim = abs_tol + rel_tol * @abs(r_val);
        if (diff > lim) {
            std.debug.print("expectF32Close fail idx={d}/{d}: got={d} ref={d} diff={d} lim={d}\n", .{ elem_idx, got_h.len, g_val, r_val, diff, lim });
            return error.ParityToleranceExceeded;
        }
    }
}

const ScorePair = struct {
    val: f32,
    idx: i32,
};

fn scorePairDesc(_: void, lhs: ScorePair, rhs: ScorePair) bool {
    if (lhs.val != rhs.val) return lhs.val > rhs.val;
    return lhs.idx < rhs.idx;
}

fn verifySelectParity(
    alloc: std.mem.Allocator,
    scores_arr: mlx.mlx_array,
    offset: c_int,
    seq_len: c_int,
    nb: c_int,
    ratio: c_int,
    block_topk: c_int,
    stream: mlx.mlx_stream,
) !void {
    try verifySelectParityWithFast(alloc, scores_arr, offset, seq_len, nb, ratio, block_topk, null, stream);
    try verifySelectParityWithFast(alloc, scores_arr, offset, seq_len, nb, ratio, block_topk, true, stream);
}

fn verifySelectParityWithFast(
    alloc: std.mem.Allocator,
    scores_arr: mlx.mlx_array,
    offset: c_int,
    seq_len: c_int,
    nb: c_int,
    ratio: c_int,
    block_topk: c_int,
    k2_fast_override: ?bool,
    stream: mlx.mlx_stream,
) !void {
    const got_arr = try qsaSelectTopBlocksImpl(scores_arr, offset, seq_len, nb, ratio, block_topk, k2_fast_override, stream);
    defer _ = mlx.mlx_array_free(got_arr);

    const got_h = try readHostI32(alloc, got_arr, stream);
    defer alloc.free(got_h);
    const sc_h = try readHostF32(alloc, scores_arr, stream);
    defer alloc.free(sc_h);

    const kb: usize = @intCast(@min(nb, block_topk));
    if (got_h.len != @as(usize, @intCast(seq_len)) * kb) return error.ParityShapeMismatch;

    const pairs = try alloc.alloc(ScorePair, @intCast(nb));
    defer alloc.free(pairs);
    const picked = try alloc.alloc(i32, kb);
    defer alloc.free(picked);

    for (0..@intCast(seq_len)) |r_u| {
        const p_pos: c_int = offset + @as(c_int, @intCast(r_u));
        const vb_c: c_int = if (p_pos + 1 > 0) @min(@divTrunc(p_pos + 1, ratio), nb) else 0;
        const vb_u: usize = @intCast(@max(@as(c_int, 0), vb_c));
        const row_sc = sc_h[r_u * @as(usize, @intCast(nb)) ..][0..@intCast(nb)];
        for (0..vb_u) |b_u| {
            pairs[b_u] = .{ .val = row_sc[b_u], .idx = @intCast(b_u) };
        }
        std.mem.sort(ScorePair, pairs[0..vb_u], {}, scorePairDesc);
        const take_n = @min(vb_u, kb);
        for (0..take_n) |k_i| picked[k_i] = pairs[k_i].idx;
        std.mem.sort(i32, picked[0..take_n], {}, std.sort.asc(i32));
        for (take_n..kb) |k_i| picked[k_i] = QSA_SENTINEL;
        const got_row = got_h[r_u * kb ..][0..kb];
        if (!std.mem.eql(i32, got_row, picked)) return error.ParitySelectMismatch;
    }
}

fn verifyF64DecodeRow(
    alloc: std.mem.Allocator,
    q_arr: mlx.mlx_array,
    k_view: mlx.mlx_array,
    v_view: mlx.mlx_array,
    blocks_arr: mlx.mlx_array,
    got_arr: mlx.mlx_array,
    kv_len: usize,
    ratio: usize,
    scale: f32,
    stream: mlx.mlx_stream,
) !void {
    const qh = try readHostF32(alloc, q_arr, stream);
    defer alloc.free(qh);
    const kh = try readHostF32(alloc, k_view, stream);
    defer alloc.free(kh);
    const vh = try readHostF32(alloc, v_view, stream);
    defer alloc.free(vh);
    const bh = try readHostI32(alloc, blocks_arr, stream);
    defer alloc.free(bh);
    const gh = try readHostF32(alloc, got_arr, stream);
    defer alloc.free(gh);

    const qs = mlx.getShape(q_arr);
    const ks = mlx.getShape(k_view);
    const hq: usize = @intCast(qs[1]);
    const hkv: usize = @intCast(ks[1]);
    const gqa: usize = hq / hkv;
    const hd: usize = QSA_HEAD_DIM;

    var pos_list: std.ArrayList(usize) = .empty;
    defer pos_list.deinit(alloc);
    for (bh) |blk_id| {
        if (blk_id == QSA_SENTINEL) break;
        const base_tok: usize = @intCast(blk_id * @as(i32, @intCast(ratio)));
        for (0..ratio) |off_r| {
            if (base_tok + off_r < kv_len) try pos_list.append(alloc, base_tok + off_r);
        }
    }
    const tail_start = (kv_len / ratio) * ratio;
    for (tail_start..kv_len) |t_tok| try pos_list.append(alloc, t_tok);

    const sc_buf = try alloc.alloc(f64, pos_list.items.len);
    defer alloc.free(sc_buf);

    for (0..hq) |h_i| {
        const g_i = h_i / gqa;
        var mx: f64 = -std.math.inf(f64);
        for (pos_list.items, 0..) |pos_tok, ti| {
            var dot: f64 = 0.0;
            for (0..hd) |d_i| {
                dot += @as(f64, qh[h_i * hd + d_i]) * @as(f64, kh[(g_i * kv_len + pos_tok) * hd + d_i]);
            }
            sc_buf[ti] = dot * @as(f64, scale);
            mx = @max(mx, sc_buf[ti]);
        }
        var z_sum: f64 = 0.0;
        for (sc_buf) |*sv| {
            sv.* = @exp(sv.* - mx);
            z_sum += sv.*;
        }
        for (0..hd) |d_i| {
            var acc_d: f64 = 0.0;
            for (pos_list.items, 0..) |pos_tok, ti| {
                acc_d += sc_buf[ti] * @as(f64, vh[(g_i * kv_len + pos_tok) * hd + d_i]);
            }
            const ref_val: f32 = @floatCast(acc_d / z_sum);
            const got_val: f32 = gh[h_i * hd + d_i];
            if (!std.math.isFinite(got_val)) return error.ParityNonFinite;
            if (@abs(got_val - ref_val) > 1.5e-2 + 2.0e-2 * @abs(ref_val)) {
                std.debug.print("verifyF64DecodeRow fail h={d} d={d}: got={d} ref={d}\n", .{ h_i, d_i, got_val, ref_val });
                return error.ParityToleranceExceeded;
            }
        }
    }
}

fn qsaNowNs() i64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(i64, @intCast(ts.sec)) * 1_000_000_000 + @as(i64, @intCast(ts.nsec));
}

fn cosineF32(alloc: std.mem.Allocator, a_arr: mlx.mlx_array, b_arr: mlx.mlx_array, stream: mlx.mlx_stream) !f64 {
    const a_h = try readHostF32(alloc, a_arr, stream);
    defer alloc.free(a_h);
    const b_h = try readHostF32(alloc, b_arr, stream);
    defer alloc.free(b_h);
    if (a_h.len != b_h.len) return error.ParityShapeMismatch;
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a_h, b_h) |av, bv| {
        if (!std.math.isFinite(av) or !std.math.isFinite(bv)) return error.ParityNonFinite;
        const af: f64 = av;
        const bf: f64 = bv;
        dot += af * bf;
        na += af * af;
        nb += bf * bf;
    }
    return dot / (@sqrt(na * nb) + 1e-30);
}

fn makeCorrelatedBlocks(
    alloc: std.mem.Allocator,
    seq_len: c_int,
    offset: c_int,
    nb: c_int,
    ratio: c_int,
    kb: c_int,
    shared_count: c_int,
    seed: u64,
) !mlx.mlx_array {
    const s_u: usize = @intCast(seq_len);
    const k_u: usize = @intCast(kb);
    const buf = try alloc.alloc(i32, s_u * k_u);
    defer alloc.free(buf);
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    var r_i: c_int = 0;
    while (r_i < seq_len) : (r_i += 2) {
        const r0: usize = @intCast(r_i);
        const p0 = offset + r_i;
        const vis0: c_int = if (p0 + 1 > 0) @min(nb, @divTrunc(p0 + 1, ratio)) else 0;
        const n0: usize = @intCast(@min(kb, vis0));
        const base0 = buf[r0 * k_u ..][0..k_u];
        @memset(base0, QSA_SENTINEL);
        if (n0 > 0) {
            const stride: c_int = @max(@as(c_int, 1), @divTrunc(vis0, @as(c_int, @intCast(n0))));
            const start = if (vis0 > @as(c_int, @intCast(n0)) * stride)
                @as(c_int, @intCast(rnd.uintLessThan(u32, @intCast(vis0 - @as(c_int, @intCast(n0)) * stride + 1))))
            else
                0;
            for (0..n0) |i| {
                base0[i] = start + @as(c_int, @intCast(i)) * stride;
            }
        }
        if (r_i + 1 < seq_len) {
            const r1: usize = r0 + 1;
            const p1 = offset + r_i + 1;
            const vis1: c_int = if (p1 + 1 > 0) @min(nb, @divTrunc(p1 + 1, ratio)) else 0;
            const n1: usize = @intCast(@min(kb, vis1));
            const base1 = buf[r1 * k_u ..][0..k_u];
            @memset(base1, QSA_SENTINEL);
            const keep: usize = @min(n0, @min(n1, @as(usize, @intCast(shared_count))));
            for (0..keep) |i| base1[i] = base0[i];
            // Fill remaining slots after base0[keep - 1] when possible, wrapping to 0..start_cand if needed.
            const start_cand: i32 = if (keep > 0) base0[keep - 1] + 1 else 0;
            var next_cand: i32 = start_cand;
            var idx1: usize = keep;
            var wrapped = false;
            while (idx1 < n1) {
                if (next_cand >= vis1) {
                    if (wrapped or start_cand == 0) break;
                    wrapped = true;
                    next_cand = 0;
                }
                if (wrapped and next_cand >= start_cand) break;
                var dup_b = false;
                for (base0[0..n0]) |b0v| {
                    if (b0v == next_cand) {
                        dup_b = true;
                        break;
                    }
                    if (b0v > next_cand) break;
                }
                if (!dup_b) {
                    base1[idx1] = next_cand;
                    idx1 += 1;
                }
                next_cand += 1;
            }
            std.mem.sort(i32, base1[0..idx1], {}, std.sort.asc(i32));
        }
    }
    return mlx.mlx_array_new_data(buf.ptr, &[_]c_int{ 1, seq_len, kb }, 3, .int32);
}

fn benchPrefillKernel(
    comptime use_i8: bool,
    paired: ?bool,
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    offset: c_int,
    ratio: c_int,
    scale: f32,
    stream: mlx.mlx_stream,
) !f64 {
    return benchPrefillKernelMode(use_i8, paired, null, q, k, v, blocks, offset, ratio, scale, stream);
}

fn benchPrefillKernelMode(
    comptime use_i8: bool,
    paired: ?bool,
    k21_mode_override: ?c_int,
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    offset: c_int,
    ratio: c_int,
    scale: f32,
    stream: mlx.mlx_stream,
) !f64 {
    const warmup = if (use_i8)
        try qsaGatherSdpaPrefillI8K21Mode(q, k, v, blocks, offset, ratio, scale, paired, k21_mode_override, stream)
    else
        try qsaGatherSdpaPrefillImpl(q, k, v, blocks, offset, ratio, scale, paired, stream);
    defer _ = mlx.mlx_array_free(warmup);
    try mlx.check(mlx.mlx_array_eval(warmup));

    const n_it: usize = 3;
    var outs: [n_it]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (&outs) |*o| {
        if (o.ctx != null) _ = mlx.mlx_array_free(o.*);
    };
    const t0 = qsaNowNs();
    for (0..n_it) |i| {
        outs[i] = if (use_i8)
            try qsaGatherSdpaPrefillI8K21Mode(q, k, v, blocks, offset, ratio, scale, paired, k21_mode_override, stream)
        else
            try qsaGatherSdpaPrefillImpl(q, k, v, blocks, offset, ratio, scale, paired, stream);
    }
    const ev = mlx.mlx_vector_array_new_data(&outs, n_it);
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_eval(ev));
    const t1 = qsaNowNs();
    return (@as(f64, @floatFromInt(@max(1, t1 - t0))) / 1_000_000.0) / @as(f64, @floatFromInt(n_it));
}

fn benchPrefillKernelK14Mode(
    k14_mode_override: c_int,
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    offset: c_int,
    ratio: c_int,
    scale: f32,
    stream: mlx.mlx_stream,
) !f64 {
    return benchPrefillKernelK14ModeNsg(k14_mode_override, null, q, k, v, blocks, offset, ratio, scale, stream);
}

fn benchPrefillKernelK14ModeNsg(
    k14_mode_override: ?c_int,
    k14_nsg_override: ?c_int,
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    offset: c_int,
    ratio: c_int,
    scale: f32,
    stream: mlx.mlx_stream,
) !f64 {
    const warmup = try qsaGatherSdpaPrefillI8K14ModeNsg(q, k, v, blocks, offset, ratio, scale, k14_mode_override, k14_nsg_override, stream);
    defer _ = mlx.mlx_array_free(warmup);
    try mlx.check(mlx.mlx_array_eval(warmup));

    const n_it: usize = 3;
    var outs: [n_it]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (&outs) |*o| {
        if (o.ctx != null) _ = mlx.mlx_array_free(o.*);
    };
    const t0 = qsaNowNs();
    for (0..n_it) |it_i| {
        outs[it_i] = try qsaGatherSdpaPrefillI8K14ModeNsg(q, k, v, blocks, offset, ratio, scale, k14_mode_override, k14_nsg_override, stream);
    }
    const ev = mlx.mlx_vector_array_new_data(&outs, n_it);
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_eval(ev));
    const t1 = qsaNowNs();
    return (@as(f64, @floatFromInt(@max(1, t1 - t0))) / 1_000_000.0) / @as(f64, @floatFromInt(n_it));
}

fn prepIdxQMlxRef(
    qk: mlx.mlx_array,
    q_norm: mlx.mlx_array,
    offset: c_int,
    n_q: c_int,
    rope_dims: c_int,
    rope_theta: f32,
    eps: f32,
    stream: mlx.mlx_stream,
) !mlx.mlx_array {
    const st3 = [_]c_int{ 1, 1, 1 };
    var q_sl = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_sl);
    try mlx.check(mlx.mlx_slice(&q_sl, qk, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, n_q, 512 }, 3, &st3, 3, stream));
    var q_4d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_4d);
    try mlx.check(mlx.mlx_reshape(&q_4d, q_sl, &[_]c_int{ 1, n_q, QSA_IDX_HEADS, QSA_IDX_DIM }, 4, stream));
    var q_normed = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_normed);
    try mlx.check(mlx.mlx_fast_rms_norm(&q_normed, q_4d, q_norm, eps, stream));
    var q_tr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_tr);
    try mlx.check(mlx.mlx_transpose_axes(&q_tr, q_normed, &[_]c_int{ 0, 2, 1, 3 }, 4, stream));
    const rope_base = mlx.mlx_optional_float{ .value = rope_theta, .has_value = true };
    const none_freqs = mlx.mlx_array{ .ctx = null };
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_fast_rope(&out, q_tr, rope_dims, false, rope_base, 1.0, offset, none_freqs, stream));
    return out;
}

fn benchPrepIdxQ(
    comptime use_k19: bool,
    qk: mlx.mlx_array,
    q_norm: mlx.mlx_array,
    offset: c_int,
    n_q: c_int,
    rope_dims: c_int,
    rope_theta: f32,
    eps: f32,
    stream: mlx.mlx_stream,
) !f64 {
    const warmup = if (use_k19)
        try qsaPrepIdxQOffset(qk, q_norm, offset, n_q, rope_dims, rope_theta, eps, stream)
    else
        try prepIdxQMlxRef(qk, q_norm, offset, n_q, rope_dims, rope_theta, eps, stream);
    defer _ = mlx.mlx_array_free(warmup);
    try mlx.check(mlx.mlx_array_eval(warmup));

    const n_it: usize = 5;
    var outs: [n_it]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (&outs) |*o| {
        if (o.ctx != null) _ = mlx.mlx_array_free(o.*);
    };
    const t0 = qsaNowNs();
    for (0..n_it) |it_i| {
        outs[it_i] = if (use_k19)
            try qsaPrepIdxQOffset(qk, q_norm, offset, n_q, rope_dims, rope_theta, eps, stream)
        else
            try prepIdxQMlxRef(qk, q_norm, offset, n_q, rope_dims, rope_theta, eps, stream);
    }
    const ev = mlx.mlx_vector_array_new_data(&outs, n_it);
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_eval(ev));
    const t1 = qsaNowNs();
    return (@as(f64, @floatFromInt(@max(1, t1 - t0))) / 1_000_000.0) / @as(f64, @floatFromInt(n_it));
}

fn benchPrefillKernelK28(
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    offset: c_int,
    ratio: c_int,
    scale: f32,
    stream: mlx.mlx_stream,
) !f64 {
    const warmup = try qsaGatherSdpaPrefillI8K28(q, k, v, blocks, offset, ratio, scale, stream);
    defer _ = mlx.mlx_array_free(warmup);
    try mlx.check(mlx.mlx_array_eval(warmup));

    const n_it: usize = 3;
    var outs: [n_it]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (&outs) |*o| {
        if (o.ctx != null) _ = mlx.mlx_array_free(o.*);
    };
    const t0 = qsaNowNs();
    for (0..n_it) |i| {
        outs[i] = try qsaGatherSdpaPrefillI8K28(q, k, v, blocks, offset, ratio, scale, stream);
    }
    const ev = mlx.mlx_vector_array_new_data(&outs, n_it);
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_eval(ev));
    const t1 = qsaNowNs();
    return (@as(f64, @floatFromInt(@max(1, t1 - t0))) / 1_000_000.0) / @as(f64, @floatFromInt(n_it));
}

fn benchDenseCausalI8KernelMode(
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    offset: c_int,
    scale: f32,
    k27_v2_override: ?bool,
    k27_nsg_override: ?c_int,
    k27_mode_override: ?c_int,
    stream: mlx.mlx_stream,
) !f64 {
    const warmup = (try denseCausalSdpaPrefillI8WithMode(q, k, v, offset, scale, k27_v2_override, k27_nsg_override, k27_mode_override, stream)) orelse return error.InvalidArgument;
    defer _ = mlx.mlx_array_free(warmup);
    try mlx.check(mlx.mlx_array_eval(warmup));

    const n_it: usize = 3;
    var outs: [n_it]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (&outs) |*o| {
        if (o.ctx != null) _ = mlx.mlx_array_free(o.*);
    };
    const t0 = qsaNowNs();
    for (0..n_it) |i| {
        outs[i] = (try denseCausalSdpaPrefillI8WithMode(q, k, v, offset, scale, k27_v2_override, k27_nsg_override, k27_mode_override, stream)) orelse return error.InvalidArgument;
    }
    const ev = mlx.mlx_vector_array_new_data(&outs, n_it);
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_eval(ev));
    const t1 = qsaNowNs();
    return (@as(f64, @floatFromInt(@max(1, t1 - t0))) / 1_000_000.0) / @as(f64, @floatFromInt(n_it));
}

fn qsaDenseCausalSdpaRef(
    alloc: std.mem.Allocator,
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    offset: c_int,
    scale: f32,
    stream: mlx.mlx_stream,
) !mlx.mlx_array {
    const qs = mlx.getShape(q);
    const ks = mlx.getShape(k);
    const seq_len = qs[2];
    const kv_len = ks[2];
    const total_mask: usize = @intCast(seq_len * kv_len);
    const mask_buf = try alloc.alloc(bool, total_mask);
    defer alloc.free(mask_buf);
    for (0..@intCast(seq_len)) |r_u| {
        const pos_p: c_int = offset + @as(c_int, @intCast(r_u));
        const row_slice = mask_buf[r_u * @as(usize, @intCast(kv_len)) ..][0..@intCast(kv_len)];
        for (0..@intCast(kv_len)) |t_u| {
            row_slice[t_u] = @as(c_int, @intCast(t_u)) <= pos_p;
        }
    }
    const mask_sh = [_]c_int{ 1, 1, seq_len, kv_len };
    const mask_arr = mlx.mlx_array_new_data(mask_buf.ptr, &mask_sh, 4, .bool_);
    defer _ = mlx.mlx_array_free(mask_arr);
    var out_arr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_arr);
    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&out_arr, q, k, v, scale, "", mask_arr, .{ .ctx = null }, false, stream));
    return out_arr;
}

fn benchScoreI8Kernel(
    q_idx: mlx.mlx_array,
    p_idx: mlx.mlx_array,
    offset: c_int,
    ratio: c_int,
    out_dt: mlx.mlx_dtype,
    stream: mlx.mlx_stream,
) !f64 {
    const warmup = try qsaScoreFusedI8Causal(q_idx, p_idx, offset, ratio, out_dt, stream);
    defer _ = mlx.mlx_array_free(warmup);
    try mlx.check(mlx.mlx_array_eval(warmup));

    const n_it: usize = 5;
    var outs: [n_it]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (&outs) |*o| {
        if (o.ctx != null) _ = mlx.mlx_array_free(o.*);
    };
    const t0 = qsaNowNs();
    for (0..n_it) |i| {
        outs[i] = try qsaScoreFusedI8Causal(q_idx, p_idx, offset, ratio, out_dt, stream);
    }
    const ev = mlx.mlx_vector_array_new_data(&outs, n_it);
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_eval(ev));
    const t1 = qsaNowNs();
    return (@as(f64, @floatFromInt(@max(1, t1 - t0))) / 1_000_000.0) / @as(f64, @floatFromInt(n_it));
}

fn benchSelectKernelMode(
    scores: mlx.mlx_array,
    offset: c_int,
    seq_len: c_int,
    nb: c_int,
    ratio: c_int,
    kb: c_int,
    k2_fast_override: ?bool,
    stream: mlx.mlx_stream,
) !f64 {
    const warmup = try qsaSelectTopBlocksImpl(scores, offset, seq_len, nb, ratio, kb, k2_fast_override, stream);
    defer _ = mlx.mlx_array_free(warmup);
    try mlx.check(mlx.mlx_array_eval(warmup));

    const n_it: usize = 5;
    var outs: [n_it]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (&outs) |*o| {
        if (o.ctx != null) _ = mlx.mlx_array_free(o.*);
    };
    const t0 = qsaNowNs();
    for (0..n_it) |i| {
        outs[i] = try qsaSelectTopBlocksImpl(scores, offset, seq_len, nb, ratio, kb, k2_fast_override, stream);
    }
    const ev = mlx.mlx_vector_array_new_data(&outs, n_it);
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_eval(ev));
    const t1 = qsaNowNs();
    return (@as(f64, @floatFromInt(@max(1, t1 - t0))) / 1_000_000.0) / @as(f64, @floatFromInt(n_it));
}

/// The GPU suite's entry point (`src/tests.zig`): `runParityTests` on the default GPU stream.
pub fn suiteParity() !void {
    return runParityTests(mlx.gpuStream());
}

/// Parity test suite verifying `qsaScoreFused`, `qsaSelectTopBlocks`, `qsaGatherSdpaPrefill`
/// (`S=64, kv=2500`), and `qsaGatherSdpaDecode` (`S=1, kv=2500`) against dense reference math.
pub fn runParityTests(s: mlx.mlx_stream) !void {
    const alloc = std.heap.page_allocator;
    const ratio: c_int = 4;
    const block_topk: c_int = 512;
    const kv_len: c_int = 2500;
    const cap_len: c_int = 3072;
    const nb: c_int = @divTrunc(kv_len, ratio); // 625
    const hq: c_int = 16;
    const hkv: c_int = 2;
    const hd: c_int = QSA_HEAD_DIM;
    const scale: f32 = 1.0 / 16.0;

    // 1. qsaScoreFused parity (S=1, 3, 4, 8, 12, 16 via decode kernel; S=64 non-contiguous transposed, S=140 via NAX).
    {
        const pool_k = try testRandBf16(&[_]c_int{ 1, nb, hd / 2 }, 0x101, s);
        defer _ = mlx.mlx_array_free(pool_k);

        for ([_]c_int{ 1, 3, 4, 8, 12, 16, 64, 140 }) |test_s| {
            const q_raw = try testRandBf16(&[_]c_int{ 1, test_s, QSA_IDX_HEADS, QSA_IDX_DIM }, @intCast(0x200 + test_s), s);
            defer _ = mlx.mlx_array_free(q_raw);
            var q_t = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_t);
            const perm_q = [_]c_int{ 0, 2, 1, 3 };
            try mlx.check(mlx.mlx_transpose_axes(&q_t, q_raw, &perm_q, 4, s));

            const got_sc = try qsaScoreFused(q_t, pool_k, s);
            defer _ = mlx.mlx_array_free(got_sc);
            const ref_sc = try qsaScoreFallback(q_t, pool_k, s);
            defer _ = mlx.mlx_array_free(ref_sc);
            try expectF32Close(alloc, got_sc, ref_sc, 1e-3, 1e-4, s);
        }
    }

    // 2. qsaSelectTopBlocks parity (S=64 at kv=2500, S=1,3 at nb=4431 for register-cached 11-bit path, exact ties, nb < block_topk).
    {
        const q_idx = try testRandBf16(&[_]c_int{ 1, QSA_IDX_HEADS, 64, QSA_IDX_DIM }, 0x301, s);
        defer _ = mlx.mlx_array_free(q_idx);
        const p_idx = try testRandBf16(&[_]c_int{ 1, nb, QSA_IDX_DIM }, 0x302, s);
        defer _ = mlx.mlx_array_free(p_idx);
        const sc64 = try qsaScoreFused(q_idx, p_idx, s);
        defer _ = mlx.mlx_array_free(sc64);
        try verifySelectParity(alloc, sc64, kv_len - 64, 64, nb, ratio, block_topk, s);
        try verifySelectParity(alloc, sc64, 100, 64, nb, ratio, block_topk, s);
        var sc64_h = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sc64_h);
        try mlx.check(mlx.mlx_astype(&sc64_h, sc64, .float16, s));
        try verifySelectParity(alloc, sc64_h, kv_len - 64, 64, nb, ratio, block_topk, s);
        try verifySelectParity(alloc, sc64_h, 100, 64, nb, ratio, block_topk, s);

        const nb_long: c_int = 4431;
        const p_long = try testRandBf16(&[_]c_int{ 1, nb_long, QSA_IDX_DIM }, 0x311, s);
        defer _ = mlx.mlx_array_free(p_long);
        const q_long = try testRandBf16(&[_]c_int{ 1, QSA_IDX_HEADS, 3, QSA_IDX_DIM }, 0x312, s);
        defer _ = mlx.mlx_array_free(q_long);
        const sc_long = try qsaScoreFused(q_long, p_long, s);
        defer _ = mlx.mlx_array_free(sc_long);
        try verifySelectParity(alloc, sc_long, nb_long * ratio - 3, 3, nb_long, ratio, block_topk, s);
        try verifySelectParity(alloc, sc_long, nb_long * ratio - 200, 3, nb_long, ratio, block_topk, s);
        var sc_long_h = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sc_long_h);
        try mlx.check(mlx.mlx_astype(&sc_long_h, sc_long, .float16, s));
        try verifySelectParity(alloc, sc_long_h, nb_long * ratio - 3, 3, nb_long, ratio, block_topk, s);

        // S=256, nb=2048 check (exercises tg=256 2-pass 11+5 register-cached half4 path & f32).
        const q_256 = try testRandBf16(&[_]c_int{ 1, QSA_IDX_HEADS, 256, QSA_IDX_DIM }, 0x321, s);
        defer _ = mlx.mlx_array_free(q_256);
        const p_2k = try testRandBf16(&[_]c_int{ 1, 2048, QSA_IDX_DIM }, 0x322, s);
        defer _ = mlx.mlx_array_free(p_2k);
        const sc_256_f32 = try qsaScoreFusedI8WithDt(q_256, p_2k, .float32, s);
        defer _ = mlx.mlx_array_free(sc_256_f32);
        const sc_256_f16 = try qsaScoreFusedI8WithDt(q_256, p_2k, .float16, s);
        defer _ = mlx.mlx_array_free(sc_256_f16);
        try verifySelectParity(alloc, sc_256_f32, 0, 256, 2048, ratio, block_topk, s);
        try verifySelectParity(alloc, sc_256_f16, 0, 256, 2048, ratio, block_topk, s);

        // QSA@16k (nb=4096) and >4096 (nb=4431) S=256 checks for both baseline and K2_FAST=1 (f32 & f16).
        const p_4k = try testRandBf16(&[_]c_int{ 1, 4096, QSA_IDX_DIM }, 0x331, s);
        defer _ = mlx.mlx_array_free(p_4k);
        const sc_256_4k_f32 = try qsaScoreFusedI8WithDt(q_256, p_4k, .float32, s);
        defer _ = mlx.mlx_array_free(sc_256_4k_f32);
        const sc_256_4k_f16 = try qsaScoreFusedI8WithDt(q_256, p_4k, .float16, s);
        defer _ = mlx.mlx_array_free(sc_256_4k_f16);
        try verifySelectParity(alloc, sc_256_4k_f32, 4096 * ratio - 256, 256, 4096, ratio, block_topk, s);
        try verifySelectParity(alloc, sc_256_4k_f16, 4096 * ratio - 256, 256, 4096, ratio, block_topk, s);
        try verifySelectParity(alloc, sc_256_4k_f32, 0, 256, 4096, ratio, block_topk, s);
        try verifySelectParity(alloc, sc_256_4k_f16, 0, 256, 4096, ratio, block_topk, s);

        const sc_256_long_f32 = try qsaScoreFusedI8WithDt(q_256, p_long, .float32, s);
        defer _ = mlx.mlx_array_free(sc_256_long_f32);
        const sc_256_long_f16 = try qsaScoreFusedI8WithDt(q_256, p_long, .float16, s);
        defer _ = mlx.mlx_array_free(sc_256_long_f16);
        try verifySelectParity(alloc, sc_256_long_f32, nb_long * ratio - 256, 256, nb_long, ratio, block_topk, s);
        try verifySelectParity(alloc, sc_256_long_f16, nb_long * ratio - 256, 256, nb_long, ratio, block_topk, s);

        // Exact ties with deterministic lower-index-wins check and nb < block_topk.
        var tie_buf = [_]f32{ 1.0, 2.0, 2.0, 1.0, 2.0, 0.5, 2.0, 3.0, 0.0, 2.0, 2.0, 2.0 };
        const tie_sc = mlx.mlx_array_new_data(&tie_buf, &[_]c_int{ 1, 1, 12 }, 3, .float32);
        defer _ = mlx.mlx_array_free(tie_sc);
        try verifySelectParity(alloc, tie_sc, 47, 1, 12, ratio, 4, s);
        try verifySelectParity(alloc, tie_sc, 15, 1, 12, ratio, 512, s);
        var tie_sc_h = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(tie_sc_h);
        try mlx.check(mlx.mlx_astype(&tie_sc_h, tie_sc, .float16, s));
        try verifySelectParity(alloc, tie_sc_h, 47, 1, 12, ratio, 4, s);
    }

    // 3. qsaGatherSdpaPrefill parity (S=64, kv=2500 on strided KvView capacity=3072 > kv).
    {
        const k_cap = try testRandBf16(&[_]c_int{ 1, hkv, cap_len, hd }, 0x401, s);
        defer _ = mlx.mlx_array_free(k_cap);
        const v_cap = try testRandBf16(&[_]c_int{ 1, hkv, cap_len, hd }, 0x402, s);
        defer _ = mlx.mlx_array_free(v_cap);
        const k_view = try sliceKvTo(k_cap, kv_len, s);
        defer _ = mlx.mlx_array_free(k_view);
        const v_view = try sliceKvTo(v_cap, kv_len, s);
        defer _ = mlx.mlx_array_free(v_view);

        const q_pre = try testRandBf16(&[_]c_int{ 1, hq, 64, hd }, 0x403, s);
        defer _ = mlx.mlx_array_free(q_pre);
        const q_idx = try testRandBf16(&[_]c_int{ 1, QSA_IDX_HEADS, 64, QSA_IDX_DIM }, 0x404, s);
        defer _ = mlx.mlx_array_free(q_idx);
        const p_idx = try testRandBf16(&[_]c_int{ 1, nb, QSA_IDX_DIM }, 0x405, s);
        defer _ = mlx.mlx_array_free(p_idx);
        const sc_pre = try qsaScoreFused(q_idx, p_idx, s);
        defer _ = mlx.mlx_array_free(sc_pre);

        // Bottom-right aligned prefill (offset = 2500 - 64).
        const blk_br = try qsaSelectTopBlocks(sc_pre, kv_len - 64, 64, nb, ratio, block_topk, s);
        defer _ = mlx.mlx_array_free(blk_br);
        const got_br = try qsaGatherSdpaPrefill(q_pre, k_view, v_view, blk_br, kv_len - 64, ratio, scale, s);
        defer _ = mlx.mlx_array_free(got_br);
        const ref_br = try qsaDenseMaskedSdpaRef(q_pre, k_view, v_view, blk_br, kv_len - 64, kv_len, ratio, scale, s);
        defer _ = mlx.mlx_array_free(ref_br);
        try expectF32Close(alloc, got_br, ref_br, 1.5e-2, 2.0e-2, s);

        // Mid-sequence prefill (offset = 500, kv = 2500).
        const blk_mid = try qsaSelectTopBlocks(sc_pre, 500, 64, nb, ratio, block_topk, s);
        defer _ = mlx.mlx_array_free(blk_mid);
        const got_mid = try qsaGatherSdpaPrefill(q_pre, k_view, v_view, blk_mid, 500, ratio, scale, s);
        defer _ = mlx.mlx_array_free(got_mid);
        const ref_mid = try qsaDenseMaskedSdpaRef(q_pre, k_view, v_view, blk_mid, 500, kv_len, ratio, scale, s);
        defer _ = mlx.mlx_array_free(ref_mid);
        try expectF32Close(alloc, got_mid, ref_mid, 1.5e-2, 2.0e-2, s);
    }

    // 4. qsaGatherSdpaDecode parity (S=1, kv=2500 on both sliced KvView and full capacity buffer).
    {
        const k_cap = try testRandBf16(&[_]c_int{ 1, hkv, cap_len, hd }, 0x501, s);
        defer _ = mlx.mlx_array_free(k_cap);
        const v_cap = try testRandBf16(&[_]c_int{ 1, hkv, cap_len, hd }, 0x502, s);
        defer _ = mlx.mlx_array_free(v_cap);
        const k_view = try sliceKvTo(k_cap, kv_len, s);
        defer _ = mlx.mlx_array_free(k_view);
        const v_view = try sliceKvTo(v_cap, kv_len, s);
        defer _ = mlx.mlx_array_free(v_view);

        const q_dec = try testRandBf16(&[_]c_int{ 1, hq, 1, hd }, 0x503, s);
        defer _ = mlx.mlx_array_free(q_dec);
        const q_idx = try testRandBf16(&[_]c_int{ 1, QSA_IDX_HEADS, 1, QSA_IDX_DIM }, 0x504, s);
        defer _ = mlx.mlx_array_free(q_idx);
        const p_idx = try testRandBf16(&[_]c_int{ 1, nb, QSA_IDX_DIM }, 0x505, s);
        defer _ = mlx.mlx_array_free(p_idx);
        const sc_dec = try qsaScoreFused(q_idx, p_idx, s);
        defer _ = mlx.mlx_array_free(sc_dec);
        const blk_dec = try qsaSelectTopBlocks(sc_dec, kv_len - 1, 1, nb, ratio, block_topk, s);
        defer _ = mlx.mlx_array_free(blk_dec);

        const got_view = try qsaGatherSdpaDecode(q_dec, k_view, v_view, blk_dec, kv_len, ratio, scale, s);
        defer _ = mlx.mlx_array_free(got_view);
        const got_cap = try qsaGatherSdpaDecode(q_dec, k_cap, v_cap, blk_dec, kv_len, ratio, scale, s);
        defer _ = mlx.mlx_array_free(got_cap);

        try verifyF64DecodeRow(alloc, q_dec, k_view, v_view, blk_dec, got_view, @intCast(kv_len), @intCast(ratio), scale, s);
        try expectF32Close(alloc, got_cap, got_view, 0.0, 0.0, s);
    }

    // 5. qsaGatherSdpaDecode small-S parity (S=4 and S=6, kv=2500 on both sliced KvView and full capacity buffer).
    {
        const k_cap = try testRandBf16(&[_]c_int{ 1, hkv, cap_len, hd }, 0x601, s);
        defer _ = mlx.mlx_array_free(k_cap);
        const v_cap = try testRandBf16(&[_]c_int{ 1, hkv, cap_len, hd }, 0x602, s);
        defer _ = mlx.mlx_array_free(v_cap);
        const k_view = try sliceKvTo(k_cap, kv_len, s);
        defer _ = mlx.mlx_array_free(k_view);
        const v_view = try sliceKvTo(v_cap, kv_len, s);
        defer _ = mlx.mlx_array_free(v_view);
        const p_idx = try testRandBf16(&[_]c_int{ 1, nb, QSA_IDX_DIM }, 0x603, s);
        defer _ = mlx.mlx_array_free(p_idx);

        for ([_]c_int{ 4, 6 }) |s_small| {
            const seed_base: u64 = @intCast(0x610 + s_small * 16);
            const q_sm = try testRandBf16(&[_]c_int{ 1, hq, s_small, hd }, seed_base, s);
            defer _ = mlx.mlx_array_free(q_sm);
            const q_idx_sm = try testRandBf16(&[_]c_int{ 1, QSA_IDX_HEADS, s_small, QSA_IDX_DIM }, seed_base + 1, s);
            defer _ = mlx.mlx_array_free(q_idx_sm);
            const sc_sm = try qsaScoreFused(q_idx_sm, p_idx, s);
            defer _ = mlx.mlx_array_free(sc_sm);
            const blk_sm = try qsaSelectTopBlocks(sc_sm, kv_len - s_small, s_small, nb, ratio, block_topk, s);
            defer _ = mlx.mlx_array_free(blk_sm);

            const got_view = try qsaGatherSdpaDecode(q_sm, k_view, v_view, blk_sm, kv_len, ratio, scale, s);
            defer _ = mlx.mlx_array_free(got_view);
            const got_cap = try qsaGatherSdpaDecode(q_sm, k_cap, v_cap, blk_sm, kv_len, ratio, scale, s);
            defer _ = mlx.mlx_array_free(got_cap);
            const ref_sm = try qsaDenseMaskedSdpaRef(q_sm, k_view, v_view, blk_sm, kv_len - s_small, kv_len, ratio, scale, s);
            defer _ = mlx.mlx_array_free(ref_sm);

            try expectF32Close(alloc, got_view, ref_sm, 1.5e-2, 2.0e-2, s);
            try expectF32Close(alloc, got_cap, got_view, 0.0, 0.0, s);
        }
    }

    // 6. NAX INT8 QSA prefill parity (qsaScoreFusedI8 cos >= 0.999, K14 single & K21 paired even/odd cos >= 0.998).
    {
        const s_i8: c_int = 128;
        const k_i8_len: c_int = 512;
        const cap_i8_len: c_int = 640;
        const nb_i8: c_int = @divTrunc(k_i8_len, ratio);
        const topk_i8: c_int = 64;
        const pool_i8 = try testRandBf16(&[_]c_int{ 1, nb_i8, QSA_IDX_DIM }, 0x701, s);
        defer _ = mlx.mlx_array_free(pool_i8);
        const q_idx_i8 = try testRandBf16(&[_]c_int{ 1, QSA_IDX_HEADS, s_i8, QSA_IDX_DIM }, 0x702, s);
        defer _ = mlx.mlx_array_free(q_idx_i8);

        const sc_bf = try qsaScoreFused(q_idx_i8, pool_i8, s);
        defer _ = mlx.mlx_array_free(sc_bf);
        const sc_i8 = try qsaScoreFusedI8(q_idx_i8, pool_i8, s);
        defer _ = mlx.mlx_array_free(sc_i8);
        const sc_i8_h = try qsaScoreFusedI8WithDt(q_idx_i8, pool_i8, .float16, s);
        defer _ = mlx.mlx_array_free(sc_i8_h);
        const sc_i8_c32 = try qsaScoreFusedI8Causal(q_idx_i8, pool_i8, 0, ratio, .float32, s);
        defer _ = mlx.mlx_array_free(sc_i8_c32);
        const sc_i8_c16 = try qsaScoreFusedI8Causal(q_idx_i8, pool_i8, 0, ratio, .float16, s);
        defer _ = mlx.mlx_array_free(sc_i8_c16);

        const blk_bf = try qsaSelectTopBlocks(sc_bf, k_i8_len - s_i8, s_i8, nb_i8, ratio, topk_i8, s);
        defer _ = mlx.mlx_array_free(blk_bf);
        try verifySelectParity(alloc, sc_i8, k_i8_len - s_i8, s_i8, nb_i8, ratio, topk_i8, s);
        try verifySelectParity(alloc, sc_i8_h, k_i8_len - s_i8, s_i8, nb_i8, ratio, topk_i8, s);

        const blk_full32 = try qsaSelectTopBlocks(sc_i8, 0, s_i8, nb_i8, ratio, topk_i8, s);
        defer _ = mlx.mlx_array_free(blk_full32);
        const blk_caus32 = try qsaSelectTopBlocks(sc_i8_c32, 0, s_i8, nb_i8, ratio, topk_i8, s);
        defer _ = mlx.mlx_array_free(blk_caus32);
        try expectF32Close(alloc, blk_caus32, blk_full32, 0.0, 0.0, s);

        const blk_full16 = try qsaSelectTopBlocks(sc_i8_h, 0, s_i8, nb_i8, ratio, topk_i8, s);
        defer _ = mlx.mlx_array_free(blk_full16);
        const blk_caus16 = try qsaSelectTopBlocks(sc_i8_c16, 0, s_i8, nb_i8, ratio, topk_i8, s);
        defer _ = mlx.mlx_array_free(blk_caus16);
        try expectF32Close(alloc, blk_caus16, blk_full16, 0.0, 0.0, s);

        const cos_sc = try cosineF32(alloc, sc_bf, sc_i8, s);
        if (cos_sc < 0.999) {
            std.debug.print("gpu-nax qsaScoreFusedI8(f32) cos={d:.6} -> FAIL\n", .{cos_sc});
            return error.ParityTestFailed;
        }
        const cos_sc_h = try cosineF32(alloc, sc_bf, sc_i8_h, s);
        if (cos_sc_h < 0.999) {
            std.debug.print("gpu-nax qsaScoreFusedI8(f16) cos={d:.6} -> FAIL\n", .{cos_sc_h});
            return error.ParityTestFailed;
        }

        const k_cap = try testRandBf16(&[_]c_int{ 1, hkv, cap_i8_len, hd }, 0x711, s);
        defer _ = mlx.mlx_array_free(k_cap);
        const v_cap = try testRandBf16(&[_]c_int{ 1, hkv, cap_i8_len, hd }, 0x712, s);
        defer _ = mlx.mlx_array_free(v_cap);
        const k_view = try sliceKvTo(k_cap, k_i8_len, s);
        defer _ = mlx.mlx_array_free(k_view);
        const v_view = try sliceKvTo(v_cap, k_i8_len, s);
        defer _ = mlx.mlx_array_free(v_view);
        const q_pre = try testRandBf16(&[_]c_int{ 1, hq, s_i8, hd }, 0x713, s);
        defer _ = mlx.mlx_array_free(q_pre);

        const got_k21 = try qsaGatherSdpaPrefillI8Impl(q_pre, k_view, v_view, blk_bf, k_i8_len - s_i8, ratio, scale, true, s);
        defer _ = mlx.mlx_array_free(got_k21);
        const got_k14 = try qsaGatherSdpaPrefillI8Impl(q_pre, k_view, v_view, blk_bf, k_i8_len - s_i8, ratio, scale, false, s);
        defer _ = mlx.mlx_array_free(got_k14);
        const ref_sdpa = try qsaDenseMaskedSdpaRef(q_pre, k_view, v_view, blk_bf, k_i8_len - s_i8, k_i8_len, ratio, scale, s);
        defer _ = mlx.mlx_array_free(ref_sdpa);

        const cos_k21 = try cosineF32(alloc, got_k21, ref_sdpa, s);
        if (cos_k21 < 0.998) {
            std.debug.print("gpu-nax qsaGatherSdpaPrefillI8 K21v2 paired cos={d:.6} -> FAIL\n", .{cos_k21});
            return error.ParityTestFailed;
        }
        const cos_k21_k14 = try cosineF32(alloc, got_k21, got_k14, s);
        if (cos_k21_k14 < 0.9998) {
            std.debug.print("gpu-nax qsaGatherSdpaPrefillI8 K21v2 vs K14 cos={d:.6} -> FAIL\n", .{cos_k21_k14});
            return error.ParityTestFailed;
        }
        const cos_k14 = try cosineF32(alloc, got_k14, ref_sdpa, s);
        if (cos_k14 < 0.998) {
            std.debug.print("gpu-nax qsaGatherSdpaPrefillI8 K14 single cos={d:.6} -> FAIL\n", .{cos_k14});
            return error.ParityTestFailed;
        }

        // Odd-S tail check for K21v2 (S=65 -> last pair has has1=false).
        const s_odd: c_int = 65;
        const st3_q = [_]c_int{ 1, 1, 1 };
        const st4_q = [_]c_int{ 1, 1, 1, 1 };
        var q_odd = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_odd);
        try mlx.check(mlx.mlx_slice(&q_odd, q_pre, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, hq, s_odd, hd }, 4, &st4_q, 4, s));
        var blk_odd = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(blk_odd);
        try mlx.check(mlx.mlx_slice(&blk_odd, blk_bf, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, s_odd, topk_i8 }, 3, &st3_q, 3, s));
        const got_k21_odd = try qsaGatherSdpaPrefillI8Impl(q_odd, k_view, v_view, blk_odd, k_i8_len - s_i8, ratio, scale, true, s);
        defer _ = mlx.mlx_array_free(got_k21_odd);
        const got_k14_odd = try qsaGatherSdpaPrefillI8Impl(q_odd, k_view, v_view, blk_odd, k_i8_len - s_i8, ratio, scale, false, s);
        defer _ = mlx.mlx_array_free(got_k14_odd);
        const ref_odd = try qsaDenseMaskedSdpaRef(q_odd, k_view, v_view, blk_odd, k_i8_len - s_i8, k_i8_len, ratio, scale, s);
        defer _ = mlx.mlx_array_free(ref_odd);
        const cos_k21_odd = try cosineF32(alloc, got_k21_odd, ref_odd, s);
        if (cos_k21_odd < 0.998) {
            std.debug.print("gpu-nax qsaGatherSdpaPrefillI8 K21v2 odd-S cos={d:.6} -> FAIL\n", .{cos_k21_odd});
            return error.ParityTestFailed;
        }
        const cos_k21_odd_k14 = try cosineF32(alloc, got_k21_odd, got_k14_odd, s);
        if (cos_k21_odd_k14 < 0.9998) {
            std.debug.print("gpu-nax qsaGatherSdpaPrefillI8 K21v2 vs K14 odd-S cos={d:.6} -> FAIL\n", .{cos_k21_odd_k14});
            return error.ParityTestFailed;
        }

        // K14_MODE=4 (2-SG SMEM-staged coalesced uint4 gather) parity vs ref_sdpa & K14 (even S=128 & odd S=65).
        const got_k14_m4 = try qsaGatherSdpaPrefillI8K14Mode(q_pre, k_view, v_view, blk_bf, k_i8_len - s_i8, ratio, scale, 4, s);
        defer _ = mlx.mlx_array_free(got_k14_m4);
        const cos_k14m4_ref = try cosineF32(alloc, got_k14_m4, ref_sdpa, s);
        const cos_k14m4_k14 = try cosineF32(alloc, got_k14_m4, got_k14, s);
        if (cos_k14m4_ref < 0.998 or cos_k14m4_k14 < 0.9998) {
            std.debug.print("gpu-nax K14_MODE=4 FAIL cos_ref={d:.6} cos_k14={d:.6}\n", .{ cos_k14m4_ref, cos_k14m4_k14 });
            return error.ParityTestFailed;
        }
        const got_k14_m4_odd = try qsaGatherSdpaPrefillI8K14Mode(q_odd, k_view, v_view, blk_odd, k_i8_len - s_i8, ratio, scale, 4, s);
        defer _ = mlx.mlx_array_free(got_k14_m4_odd);
        const cos_k14m4_odd_ref = try cosineF32(alloc, got_k14_m4_odd, ref_odd, s);
        const cos_k14m4_odd_k14 = try cosineF32(alloc, got_k14_m4_odd, got_k14_odd, s);
        if (cos_k14m4_odd_ref < 0.998 or cos_k14m4_odd_k14 < 0.9998) {
            std.debug.print("gpu-nax K14_MODE=4 odd-S FAIL cos_ref={d:.6} cos_k14={d:.6}\n", .{ cos_k14m4_odd_ref, cos_k14m4_odd_k14 });
            return error.ParityTestFailed;
        }

        // K14_MODE=5 (0-B KV SMEM, K_SUB=64 coalesced uint4 + ks_t SMEM + fast::exp2) parity vs ref_sdpa & K14 (even S=128 & odd S=65).
        const got_k14_m5 = try qsaGatherSdpaPrefillI8K14Mode(q_pre, k_view, v_view, blk_bf, k_i8_len - s_i8, ratio, scale, 5, s);
        defer _ = mlx.mlx_array_free(got_k14_m5);
        const cos_k14m5_ref = try cosineF32(alloc, got_k14_m5, ref_sdpa, s);
        const cos_k14m5_k14 = try cosineF32(alloc, got_k14_m5, got_k14, s);
        if (cos_k14m5_ref < 0.998 or cos_k14m5_k14 < 0.9998) {
            std.debug.print("gpu-nax K14_MODE=5 FAIL cos_ref={d:.6} cos_k14={d:.6}\n", .{ cos_k14m5_ref, cos_k14m5_k14 });
            return error.ParityTestFailed;
        }
        const got_k14_m5_odd = try qsaGatherSdpaPrefillI8K14Mode(q_odd, k_view, v_view, blk_odd, k_i8_len - s_i8, ratio, scale, 5, s);
        defer _ = mlx.mlx_array_free(got_k14_m5_odd);
        const cos_k14m5_odd_ref = try cosineF32(alloc, got_k14_m5_odd, ref_odd, s);
        const cos_k14m5_odd_k14 = try cosineF32(alloc, got_k14_m5_odd, got_k14_odd, s);
        if (cos_k14m5_odd_ref < 0.998 or cos_k14m5_odd_k14 < 0.9998) {
            std.debug.print("gpu-nax K14_MODE=5 odd-S FAIL cos_ref={d:.6} cos_k14={d:.6}\n", .{ cos_k14m5_odd_ref, cos_k14m5_odd_k14 });
            return error.ParityTestFailed;
        }

        // K14_MODE=7 (2-SG DH=128 sw-pipelined char4 K/V), K14_MODE=8 (4-SG DH=64 low-VGPR half4 xchg),
        // K14_MODE=9 (2-SG DH=128 K_SUB=64 direct char4), K14_MODE=10 (2-SG DH=128 K_SUB=64 BN_K=64 PV_K=64),
        // K14_MODE=11 (2-SG DH=128 BLK_KV=1), and K14_MODE=12 (4-SG DH=64 BLK_KV=1 lean char4) parity vs ref_sdpa & K14_MODE=3.
        const got_k14_m3 = try qsaGatherSdpaPrefillI8K14Mode(q_pre, k_view, v_view, blk_bf, k_i8_len - s_i8, ratio, scale, 3, s);
        defer _ = mlx.mlx_array_free(got_k14_m3);
        const got_k14_m3_odd = try qsaGatherSdpaPrefillI8K14Mode(q_odd, k_view, v_view, blk_odd, k_i8_len - s_i8, ratio, scale, 3, s);
        defer _ = mlx.mlx_array_free(got_k14_m3_odd);
        for ([_]c_int{ 7, 8, 9, 10, 11, 12 }) |k14_m| {
            const min_m3: f64 = if (k14_m == 10) 0.9995 else 0.9998;
            const got_m = try qsaGatherSdpaPrefillI8K14Mode(q_pre, k_view, v_view, blk_bf, k_i8_len - s_i8, ratio, scale, k14_m, s);
            defer _ = mlx.mlx_array_free(got_m);
            const cos_m_ref = try cosineF32(alloc, got_m, ref_sdpa, s);
            const cos_m_m3 = try cosineF32(alloc, got_m, got_k14_m3, s);
            if (cos_m_ref < 0.998 or cos_m_m3 < min_m3) {
                std.debug.print("gpu-nax K14_MODE={d} FAIL cos_ref={d:.6} cos_m3={d:.6}\n", .{ k14_m, cos_m_ref, cos_m_m3 });
                return error.ParityTestFailed;
            }
            const got_m_odd = try qsaGatherSdpaPrefillI8K14Mode(q_odd, k_view, v_view, blk_odd, k_i8_len - s_i8, ratio, scale, k14_m, s);
            defer _ = mlx.mlx_array_free(got_m_odd);
            const cos_m_odd_ref = try cosineF32(alloc, got_m_odd, ref_odd, s);
            const cos_m_odd_m3 = try cosineF32(alloc, got_m_odd, got_k14_m3_odd, s);
            if (cos_m_odd_ref < 0.998 or cos_m_odd_m3 < min_m3) {
                std.debug.print("gpu-nax K14_MODE={d} odd-S FAIL cos_ref={d:.6} cos_m3={d:.6}\n", .{ k14_m, cos_m_odd_ref, cos_m_odd_m3 });
                return error.ParityTestFailed;
            }
            if (k14_m >= 9) {
                std.debug.print("gpu-nax K14_MODE={d} parity (S=128/65): cos_ref={d:.6}/{d:.6} cos_m3={d:.6}/{d:.6} -> ok\n", .{ k14_m, cos_m_ref, cos_m_odd_ref, cos_m_m3, cos_m_odd_m3 });
            }
        }

        // K14_GRID_MODE=1 (q_blk=16 grouped grid, kvh in grid.z) parity vs K14_GRID_MODE=0 (even S=128 & odd S=65).
        {
            const got_gm1 = try qsaGatherSdpaPrefillI8K14GridMode(q_pre, k_view, v_view, blk_bf, k_i8_len - s_i8, ratio, scale, null, 1, s);
            defer _ = mlx.mlx_array_free(got_gm1);
            const got_gm1_odd = try qsaGatherSdpaPrefillI8K14GridMode(q_odd, k_view, v_view, blk_odd, k_i8_len - s_i8, ratio, scale, null, 1, s);
            defer _ = mlx.mlx_array_free(got_gm1_odd);
            const cos_gm1 = try cosineF32(alloc, got_gm1, got_k14, s);
            const cos_gm1_odd = try cosineF32(alloc, got_gm1_odd, got_k14_odd, s);
            if (cos_gm1 < 0.99999 or cos_gm1_odd < 0.99999) {
                std.debug.print("gpu-nax K14_GRID_MODE=1 FAIL cos_128={d:.6} cos_65={d:.6}\n", .{ cos_gm1, cos_gm1_odd });
                return error.ParityTestFailed;
            }
            const got_gm1_m3 = try qsaGatherSdpaPrefillI8K14GridMode(q_pre, k_view, v_view, blk_bf, k_i8_len - s_i8, ratio, scale, 3, 1, s);
            defer _ = mlx.mlx_array_free(got_gm1_m3);
            const cos_gm1_m3 = try cosineF32(alloc, got_gm1_m3, got_k14_m3, s);
            if (cos_gm1_m3 < 0.99999) {
                std.debug.print("gpu-nax K14_GRID_MODE=1 (K14_MODE=3) FAIL cos={d:.6}\n", .{cos_gm1_m3});
                return error.ParityTestFailed;
            }
        }

        // K21_MODE=7 (K21_SMEM: 4 KB kv[2][32*64] coalesced uint4 SMEM stage) parity vs ref_sdpa & K14 (even S=128 & odd S=65).
        const got_k21_m7 = try qsaGatherSdpaPrefillI8K21Mode(q_pre, k_view, v_view, blk_bf, k_i8_len - s_i8, ratio, scale, true, 7, s);
        defer _ = mlx.mlx_array_free(got_k21_m7);
        const cos_m7_ref = try cosineF32(alloc, got_k21_m7, ref_sdpa, s);
        const cos_m7_k14 = try cosineF32(alloc, got_k21_m7, got_k14, s);
        if (cos_m7_ref < 0.998 or cos_m7_k14 < 0.9998) {
            std.debug.print("gpu-nax K21_MODE=7 paired FAIL cos_ref={d:.6} cos_k14={d:.6}\n", .{ cos_m7_ref, cos_m7_k14 });
            return error.ParityTestFailed;
        }
        const got_k21_m7_odd = try qsaGatherSdpaPrefillI8K21Mode(q_odd, k_view, v_view, blk_odd, k_i8_len - s_i8, ratio, scale, true, 7, s);
        defer _ = mlx.mlx_array_free(got_k21_m7_odd);
        const cos_m7_odd_ref = try cosineF32(alloc, got_k21_m7_odd, ref_odd, s);
        const cos_m7_odd_k14 = try cosineF32(alloc, got_k21_m7_odd, got_k14_odd, s);
        if (cos_m7_odd_ref < 0.998 or cos_m7_odd_k14 < 0.9998) {
            std.debug.print("gpu-nax K21_MODE=7 odd-S FAIL cos_ref={d:.6} cos_k14={d:.6}\n", .{ cos_m7_odd_ref, cos_m7_odd_k14 });
            return error.ParityTestFailed;
        }

        // K21_MODE=10 (BN_KV=64, 4-SG 16x64x64) parity vs ref_sdpa & K14 (even S=128 & odd S=65).
        const got_k21_m10 = try qsaGatherSdpaPrefillI8K21Mode(q_pre, k_view, v_view, blk_bf, k_i8_len - s_i8, ratio, scale, true, 10, s);
        defer _ = mlx.mlx_array_free(got_k21_m10);
        const cos_m10_ref = try cosineF32(alloc, got_k21_m10, ref_sdpa, s);
        const cos_m10_k14 = try cosineF32(alloc, got_k21_m10, got_k14, s);
        if (cos_m10_ref < 0.998 or cos_m10_k14 < 0.9998) {
            std.debug.print("gpu-nax K21_MODE=10 paired FAIL cos_ref={d:.6} cos_k14={d:.6}\n", .{ cos_m10_ref, cos_m10_k14 });
            return error.ParityTestFailed;
        }
        const got_k21_m10_odd = try qsaGatherSdpaPrefillI8K21Mode(q_odd, k_view, v_view, blk_odd, k_i8_len - s_i8, ratio, scale, true, 10, s);
        defer _ = mlx.mlx_array_free(got_k21_m10_odd);
        const cos_m10_odd_ref = try cosineF32(alloc, got_k21_m10_odd, ref_odd, s);
        const cos_m10_odd_k14 = try cosineF32(alloc, got_k21_m10_odd, got_k14_odd, s);
        if (cos_m10_odd_ref < 0.998 or cos_m10_odd_k14 < 0.9998) {
            std.debug.print("gpu-nax K21_MODE=10 odd-S FAIL cos_ref={d:.6} cos_k14={d:.6}\n", .{ cos_m10_odd_ref, cos_m10_odd_k14 });
            return error.ParityTestFailed;
        }

        // K21_MODE=11 (4-SG, BLK_KV=1, CAP_R=514 single-pass merge) parity vs ref_sdpa & K14_MODE=3 (even S=128 & odd S=65).
        const got_k21_m11 = try qsaGatherSdpaPrefillI8K21Mode(q_pre, k_view, v_view, blk_bf, k_i8_len - s_i8, ratio, scale, true, 11, s);
        defer _ = mlx.mlx_array_free(got_k21_m11);
        const cos_m11_ref = try cosineF32(alloc, got_k21_m11, ref_sdpa, s);
        const cos_m11_m3 = try cosineF32(alloc, got_k21_m11, got_k14_m3, s);
        if (cos_m11_ref < 0.998 or cos_m11_m3 < 0.9998) {
            std.debug.print("gpu-nax K21_MODE=11 paired FAIL cos_ref={d:.6} cos_m3={d:.6}\n", .{ cos_m11_ref, cos_m11_m3 });
            return error.ParityTestFailed;
        }
        const got_k21_m11_odd = try qsaGatherSdpaPrefillI8K21Mode(q_odd, k_view, v_view, blk_odd, k_i8_len - s_i8, ratio, scale, true, 11, s);
        defer _ = mlx.mlx_array_free(got_k21_m11_odd);
        const cos_m11_odd_ref = try cosineF32(alloc, got_k21_m11_odd, ref_odd, s);
        const cos_m11_odd_m3 = try cosineF32(alloc, got_k21_m11_odd, got_k14_m3_odd, s);
        if (cos_m11_odd_ref < 0.998 or cos_m11_odd_m3 < 0.9998) {
            std.debug.print("gpu-nax K21_MODE=11 odd-S FAIL cos_ref={d:.6} cos_m3={d:.6}\n", .{ cos_m11_odd_ref, cos_m11_odd_m3 });
            return error.ParityTestFailed;
        }
        std.debug.print("gpu-nax K21_MODE=11 parity (S=128/65): cos_ref={d:.6}/{d:.6} cos_m3={d:.6}/{d:.6} -> ok\n", .{ cos_m11_ref, cos_m11_odd_ref, cos_m11_m3, cos_m11_odd_m3 });

        // K21_MODE=12 (4-SG, BLK_KV=1, O(1) 2-bit SMEM bitmap union merge) parity vs ref_sdpa & K14_MODE=3 (even S=128 & odd S=65).
        const got_k21_m12 = try qsaGatherSdpaPrefillI8K21Mode(q_pre, k_view, v_view, blk_bf, k_i8_len - s_i8, ratio, scale, true, 12, s);
        defer _ = mlx.mlx_array_free(got_k21_m12);
        const cos_m12_ref = try cosineF32(alloc, got_k21_m12, ref_sdpa, s);
        const cos_m12_m3 = try cosineF32(alloc, got_k21_m12, got_k14_m3, s);
        if (cos_m12_ref < 0.998 or cos_m12_m3 < 0.9998) {
            std.debug.print("gpu-nax K21_MODE=12 paired FAIL cos_ref={d:.6} cos_m3={d:.6}\n", .{ cos_m12_ref, cos_m12_m3 });
            return error.ParityTestFailed;
        }
        const got_k21_m12_odd = try qsaGatherSdpaPrefillI8K21Mode(q_odd, k_view, v_view, blk_odd, k_i8_len - s_i8, ratio, scale, true, 12, s);
        defer _ = mlx.mlx_array_free(got_k21_m12_odd);
        const cos_m12_odd_ref = try cosineF32(alloc, got_k21_m12_odd, ref_odd, s);
        const cos_m12_odd_m3 = try cosineF32(alloc, got_k21_m12_odd, got_k14_m3_odd, s);
        if (cos_m12_odd_ref < 0.998 or cos_m12_odd_m3 < 0.9998) {
            std.debug.print("gpu-nax K21_MODE=12 odd-S FAIL cos_ref={d:.6} cos_m3={d:.6}\n", .{ cos_m12_odd_ref, cos_m12_odd_m3 });
            return error.ParityTestFailed;
        }
        // Larger K21_MODE=12 check: S=17, kv=24600 (n_blk_k=6150, n_words=193 across all 4 SGs), topk=512 (LA=513, causal tail).
        const s_m12_lg: c_int = 17;
        const kv_m12_lg: c_int = 24600;
        const nb_m12_lg: c_int = @divTrunc(kv_m12_lg, ratio);
        const topk_m12_lg: c_int = 512;
        const off_m12_lg: c_int = kv_m12_lg - s_m12_lg;
        const q_m12_lg = try testRandBf16(&[_]c_int{ 1, hq, s_m12_lg, hd }, 0x741, s);
        defer _ = mlx.mlx_array_free(q_m12_lg);
        const k_m12_lg = try testRandBf16(&[_]c_int{ 1, hkv, kv_m12_lg, hd }, 0x742, s);
        defer _ = mlx.mlx_array_free(k_m12_lg);
        const v_m12_lg = try testRandBf16(&[_]c_int{ 1, hkv, kv_m12_lg, hd }, 0x743, s);
        defer _ = mlx.mlx_array_free(v_m12_lg);
        const blk_m12_lg = try makeCorrelatedBlocks(alloc, s_m12_lg, off_m12_lg, nb_m12_lg, ratio, topk_m12_lg, 384, 0x744);
        defer _ = mlx.mlx_array_free(blk_m12_lg);
        const got_m12_lg = try qsaGatherSdpaPrefillI8K21Mode(q_m12_lg, k_m12_lg, v_m12_lg, blk_m12_lg, off_m12_lg, ratio, scale, true, 12, s);
        defer _ = mlx.mlx_array_free(got_m12_lg);
        const got_k14_m12_lg = try qsaGatherSdpaPrefillI8K14Mode(q_m12_lg, k_m12_lg, v_m12_lg, blk_m12_lg, off_m12_lg, ratio, scale, 3, s);
        defer _ = mlx.mlx_array_free(got_k14_m12_lg);
        const cos_m12_lg = try cosineF32(alloc, got_m12_lg, got_k14_m12_lg, s);
        if (cos_m12_lg < 0.9998) {
            std.debug.print("gpu-nax K21_MODE=12 large (S=17,kv=24600,topk=512) FAIL cos_m3={d:.6}\n", .{cos_m12_lg});
            return error.ParityTestFailed;
        }
        std.debug.print("gpu-nax K21_MODE=12 parity (S=128/65, S=17/kv=24600): cos_ref={d:.6}/{d:.6} cos_m3={d:.6}/{d:.6}/{d:.6} -> ok\n", .{ cos_m12_ref, cos_m12_odd_ref, cos_m12_m3, cos_m12_odd_m3, cos_m12_lg });

        // K21_MODE=13 (4-SG, <= 8 KB SMEM / 4 TGs per core, single-buffered xchg_h + ks_t, CAP_R=513) parity vs ref_sdpa & K14_MODE=3.
        const got_k21_m13 = try qsaGatherSdpaPrefillI8K21Mode(q_pre, k_view, v_view, blk_bf, k_i8_len - s_i8, ratio, scale, true, 13, s);
        defer _ = mlx.mlx_array_free(got_k21_m13);
        const cos_m13_ref = try cosineF32(alloc, got_k21_m13, ref_sdpa, s);
        const cos_m13_m3 = try cosineF32(alloc, got_k21_m13, got_k14_m3, s);
        if (cos_m13_ref < 0.998 or cos_m13_m3 < 0.9998) {
            std.debug.print("gpu-nax K21_MODE=13 paired FAIL cos_ref={d:.6} cos_m3={d:.6}\n", .{ cos_m13_ref, cos_m13_m3 });
            return error.ParityTestFailed;
        }
        const got_k21_m13_odd = try qsaGatherSdpaPrefillI8K21Mode(q_odd, k_view, v_view, blk_odd, k_i8_len - s_i8, ratio, scale, true, 13, s);
        defer _ = mlx.mlx_array_free(got_k21_m13_odd);
        const cos_m13_odd_ref = try cosineF32(alloc, got_k21_m13_odd, ref_odd, s);
        const cos_m13_odd_m3 = try cosineF32(alloc, got_k21_m13_odd, got_k14_m3_odd, s);
        if (cos_m13_odd_ref < 0.998 or cos_m13_odd_m3 < 0.9998) {
            std.debug.print("gpu-nax K21_MODE=13 odd-S FAIL cos_ref={d:.6} cos_m3={d:.6}\n", .{ cos_m13_odd_ref, cos_m13_odd_m3 });
            return error.ParityTestFailed;
        }
        const got_m13_lg = try qsaGatherSdpaPrefillI8K21Mode(q_m12_lg, k_m12_lg, v_m12_lg, blk_m12_lg, off_m12_lg, ratio, scale, true, 13, s);
        defer _ = mlx.mlx_array_free(got_m13_lg);
        const cos_m13_lg = try cosineF32(alloc, got_m13_lg, got_k14_m12_lg, s);
        if (cos_m13_lg < 0.9998) {
            std.debug.print("gpu-nax K21_MODE=13 large (S=17,kv=24600,topk=512) FAIL cos_m3={d:.6}\n", .{cos_m13_lg});
            return error.ParityTestFailed;
        }
        std.debug.print("gpu-nax K21_MODE=13 parity (S=128/65, S=17/kv=24600): cos_ref={d:.6}/{d:.6} cos_m3={d:.6}/{d:.6}/{d:.6} -> ok\n", .{ cos_m13_ref, cos_m13_odd_ref, cos_m13_m3, cos_m13_odd_m3, cos_m13_lg });

        // K21_MODE=14 (M13 <= 8 KB SMEM + USE_PIPE), K21_MODE=15 (M11 + USE_PIPE), and K21_MODE=16 (SB=16 64-tok + USE_PIPE) parity + BLK_KV_VEC 0-ULP bit-identity.
        for ([_]c_int{ 14, 15, 16 }) |m_pipe| {
            const got_pipe = try qsaGatherSdpaPrefillI8K21ModeVec(q_pre, k_view, v_view, blk_bf, k_i8_len - s_i8, ratio, scale, true, m_pipe, false, s);
            defer _ = mlx.mlx_array_free(got_pipe);
            const got_pipe_vec = try qsaGatherSdpaPrefillI8K21ModeVec(q_pre, k_view, v_view, blk_bf, k_i8_len - s_i8, ratio, scale, true, m_pipe, true, s);
            defer _ = mlx.mlx_array_free(got_pipe_vec);
            try expectF32Close(alloc, got_pipe_vec, got_pipe, 0.0, 0.0, s);
            const cos_pipe_ref = try cosineF32(alloc, got_pipe, ref_sdpa, s);
            const cos_pipe_m3 = try cosineF32(alloc, got_pipe, got_k14_m3, s);
            if (cos_pipe_ref < 0.998 or cos_pipe_m3 < 0.9998) {
                std.debug.print("gpu-nax K21_MODE={d} paired FAIL cos_ref={d:.6} cos_m3={d:.6}\n", .{ m_pipe, cos_pipe_ref, cos_pipe_m3 });
                return error.ParityTestFailed;
            }
            const got_pipe_odd = try qsaGatherSdpaPrefillI8K21ModeVec(q_odd, k_view, v_view, blk_odd, k_i8_len - s_i8, ratio, scale, true, m_pipe, false, s);
            defer _ = mlx.mlx_array_free(got_pipe_odd);
            const got_pipe_odd_vec = try qsaGatherSdpaPrefillI8K21ModeVec(q_odd, k_view, v_view, blk_odd, k_i8_len - s_i8, ratio, scale, true, m_pipe, true, s);
            defer _ = mlx.mlx_array_free(got_pipe_odd_vec);
            try expectF32Close(alloc, got_pipe_odd_vec, got_pipe_odd, 0.0, 0.0, s);
            const cos_pipe_odd_ref = try cosineF32(alloc, got_pipe_odd, ref_odd, s);
            const cos_pipe_odd_m3 = try cosineF32(alloc, got_pipe_odd, got_k14_m3_odd, s);
            if (cos_pipe_odd_ref < 0.998 or cos_pipe_odd_m3 < 0.9998) {
                std.debug.print("gpu-nax K21_MODE={d} odd-S FAIL cos_ref={d:.6} cos_m3={d:.6}\n", .{ m_pipe, cos_pipe_odd_ref, cos_pipe_odd_m3 });
                return error.ParityTestFailed;
            }
            const got_pipe_lg = try qsaGatherSdpaPrefillI8K21ModeVec(q_m12_lg, k_m12_lg, v_m12_lg, blk_m12_lg, off_m12_lg, ratio, scale, true, m_pipe, true, s);
            defer _ = mlx.mlx_array_free(got_pipe_lg);
            const cos_pipe_lg = try cosineF32(alloc, got_pipe_lg, got_k14_m12_lg, s);
            if (cos_pipe_lg < 0.9998) {
                std.debug.print("gpu-nax K21_MODE={d} large (S=17,kv=24600,topk=512) FAIL cos_m3={d:.6}\n", .{ m_pipe, cos_pipe_lg });
                return error.ParityTestFailed;
            }
            std.debug.print("gpu-nax K21_MODE={d} parity (S=128/65, S=17/kv=24600, BLK_KV_VEC 0-ULP): cos_ref={d:.6}/{d:.6} cos_m3={d:.6}/{d:.6}/{d:.6} -> ok\n", .{ m_pipe, cos_pipe_ref, cos_pipe_odd_ref, cos_pipe_m3, cos_pipe_odd_m3, cos_pipe_lg });
        }

        // K21_MODE=17 (4-query-row shared-gather sparse NAX, BLK_KV + USE_BLK_KV_VEC + USE_PIPE):
        // parity (cos >= 0.9999, maxAbsDiff <= 2e-2), partial-4 tails (S=65,66,67), BLK_KV_VEC 0-ULP, and multi-run identical=yes determinism.
        {
            const got_m17 = try qsaGatherSdpaPrefillI8K21ModeVec(q_pre, k_view, v_view, blk_bf, k_i8_len - s_i8, ratio, scale, true, 17, false, s);
            defer _ = mlx.mlx_array_free(got_m17);
            const got_m17_vec = try qsaGatherSdpaPrefillI8K21ModeVec(q_pre, k_view, v_view, blk_bf, k_i8_len - s_i8, ratio, scale, true, 17, true, s);
            defer _ = mlx.mlx_array_free(got_m17_vec);
            const got_m17_vec2 = try qsaGatherSdpaPrefillI8K21ModeVec(q_pre, k_view, v_view, blk_bf, k_i8_len - s_i8, ratio, scale, true, 17, true, s);
            defer _ = mlx.mlx_array_free(got_m17_vec2);
            try expectF32Close(alloc, got_m17_vec, got_m17, 0.0, 0.0, s);
            try expectF32Close(alloc, got_m17_vec2, got_m17_vec, 0.0, 0.0, s);
            const cos_m17_ref = try cosineF32(alloc, got_m17_vec, ref_sdpa, s);
            const cos_m17_m3 = try cosineF32(alloc, got_m17_vec, got_k14_m3, s);
            if (cos_m17_ref < 0.998 or cos_m17_m3 < 0.9999) {
                std.debug.print("gpu-nax K21_MODE=17 paired FAIL cos_ref={d:.6} cos_m3={d:.6}\n", .{ cos_m17_ref, cos_m17_m3 });
                return error.ParityTestFailed;
            }
            try expectF32Close(alloc, got_m17_vec, got_k14_m3, 2.0e-2, 0.0, s);

            const got_m17_odd = try qsaGatherSdpaPrefillI8K21ModeVec(q_odd, k_view, v_view, blk_odd, k_i8_len - s_i8, ratio, scale, true, 17, false, s);
            defer _ = mlx.mlx_array_free(got_m17_odd);
            const got_m17_odd_vec = try qsaGatherSdpaPrefillI8K21ModeVec(q_odd, k_view, v_view, blk_odd, k_i8_len - s_i8, ratio, scale, true, 17, true, s);
            defer _ = mlx.mlx_array_free(got_m17_odd_vec);
            try expectF32Close(alloc, got_m17_odd_vec, got_m17_odd, 0.0, 0.0, s);
            const cos_m17_odd_ref = try cosineF32(alloc, got_m17_odd_vec, ref_odd, s);
            const cos_m17_odd_m3 = try cosineF32(alloc, got_m17_odd_vec, got_k14_m3_odd, s);
            if (cos_m17_odd_ref < 0.998 or cos_m17_odd_m3 < 0.9999) {
                std.debug.print("gpu-nax K21_MODE=17 odd-S FAIL cos_ref={d:.6} cos_m3={d:.6}\n", .{ cos_m17_odd_ref, cos_m17_odd_m3 });
                return error.ParityTestFailed;
            }
            try expectF32Close(alloc, got_m17_odd_vec, got_k14_m3_odd, 2.0e-2, 0.0, s);

            for ([_]c_int{ 66, 67 }) |s_part4| {
                var q_p4 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(q_p4);
                try mlx.check(mlx.mlx_slice(&q_p4, q_pre, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, hq, s_part4, hd }, 4, &st4_q, 4, s));
                var blk_p4 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(blk_p4);
                try mlx.check(mlx.mlx_slice(&blk_p4, blk_bf, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, s_part4, topk_i8 }, 3, &st3_q, 3, s));
                const got_p4 = try qsaGatherSdpaPrefillI8K21ModeVec(q_p4, k_view, v_view, blk_p4, k_i8_len - s_i8, ratio, scale, true, 17, true, s);
                defer _ = mlx.mlx_array_free(got_p4);
                const ref_p4 = try qsaGatherSdpaPrefillI8K14Mode(q_p4, k_view, v_view, blk_p4, k_i8_len - s_i8, ratio, scale, 3, s);
                defer _ = mlx.mlx_array_free(ref_p4);
                const cos_p4 = try cosineF32(alloc, got_p4, ref_p4, s);
                if (cos_p4 < 0.9999) {
                    std.debug.print("gpu-nax K21_MODE=17 tail S={d} FAIL cos_m3={d:.6}\n", .{ s_part4, cos_p4 });
                    return error.ParityTestFailed;
                }
                try expectF32Close(alloc, got_p4, ref_p4, 2.0e-2, 0.0, s);
            }

            const got_m17_lg = try qsaGatherSdpaPrefillI8K21ModeVec(q_m12_lg, k_m12_lg, v_m12_lg, blk_m12_lg, off_m12_lg, ratio, scale, true, 17, true, s);
            defer _ = mlx.mlx_array_free(got_m17_lg);
            const got_m17_lg2 = try qsaGatherSdpaPrefillI8K21ModeVec(q_m12_lg, k_m12_lg, v_m12_lg, blk_m12_lg, off_m12_lg, ratio, scale, true, 17, true, s);
            defer _ = mlx.mlx_array_free(got_m17_lg2);
            try expectF32Close(alloc, got_m17_lg2, got_m17_lg, 0.0, 0.0, s);
            const cos_m17_lg = try cosineF32(alloc, got_m17_lg, got_k14_m12_lg, s);
            if (cos_m17_lg < 0.9999) {
                std.debug.print("gpu-nax K21_MODE=17 large (S=17,kv=24600,topk=512) FAIL cos_m3={d:.6}\n", .{cos_m17_lg});
                return error.ParityTestFailed;
            }
            try expectF32Close(alloc, got_m17_lg, got_k14_m12_lg, 2.0e-2, 0.0, s);
            std.debug.print("gpu-nax K21_MODE=17 parity (S=128/65/66/67, S=17/kv=24600, BLK_KV_VEC 0-ULP, identical=yes): cos_ref={d:.6}/{d:.6} cos_m3={d:.6}/{d:.6}/{d:.6} -> ok\n", .{ cos_m17_ref, cos_m17_odd_ref, cos_m17_m3, cos_m17_odd_m3, cos_m17_lg });
        }

        // K21_MODE=18 (2-SG DH_DIM=128 cooperative SMEM-staged K27_MODE=3-style sparse NAX, BLK_KV, causal mirroring):
        // parity (S=128/65, S=17/kv=24600), 0-ULP vs novec/vec, repeat bit-identity, and TNX_QSA_KV_ZEROCOPY=1 parity + lazy grow.
        {
            const got_m18 = try qsaGatherSdpaPrefillI8K21ModeVec(q_pre, k_view, v_view, blk_bf, k_i8_len - s_i8, ratio, scale, true, 18, false, s);
            defer _ = mlx.mlx_array_free(got_m18);
            const got_m18_vec = try qsaGatherSdpaPrefillI8K21ModeVec(q_pre, k_view, v_view, blk_bf, k_i8_len - s_i8, ratio, scale, true, 18, true, s);
            defer _ = mlx.mlx_array_free(got_m18_vec);
            const got_m18_rep = try qsaGatherSdpaPrefillI8K21ModeVec(q_pre, k_view, v_view, blk_bf, k_i8_len - s_i8, ratio, scale, true, 18, false, s);
            defer _ = mlx.mlx_array_free(got_m18_rep);
            try expectF32Close(alloc, got_m18_vec, got_m18, 0.0, 0.0, s);
            try expectF32Close(alloc, got_m18_rep, got_m18, 0.0, 0.0, s);
            const cos_m18_ref = try cosineF32(alloc, got_m18, ref_sdpa, s);
            const cos_m18_m3 = try cosineF32(alloc, got_m18, got_k14_m3, s);
            if (cos_m18_ref < 0.998 or cos_m18_m3 < 0.9998) {
                std.debug.print("gpu-nax K21_MODE=18 paired FAIL cos_ref={d:.6} cos_m3={d:.6}\n", .{ cos_m18_ref, cos_m18_m3 });
                return error.ParityTestFailed;
            }

            const got_m18_odd = try qsaGatherSdpaPrefillI8K21ModeVec(q_odd, k_view, v_view, blk_odd, k_i8_len - s_i8, ratio, scale, true, 18, false, s);
            defer _ = mlx.mlx_array_free(got_m18_odd);
            const got_m18_odd_vec = try qsaGatherSdpaPrefillI8K21ModeVec(q_odd, k_view, v_view, blk_odd, k_i8_len - s_i8, ratio, scale, true, 18, true, s);
            defer _ = mlx.mlx_array_free(got_m18_odd_vec);
            try expectF32Close(alloc, got_m18_odd_vec, got_m18_odd, 0.0, 0.0, s);
            const cos_m18_odd_ref = try cosineF32(alloc, got_m18_odd, ref_odd, s);
            const cos_m18_odd_m3 = try cosineF32(alloc, got_m18_odd, got_k14_m3_odd, s);
            if (cos_m18_odd_ref < 0.998 or cos_m18_odd_m3 < 0.9998) {
                std.debug.print("gpu-nax K21_MODE=18 odd-S FAIL cos_ref={d:.6} cos_m3={d:.6}\n", .{ cos_m18_odd_ref, cos_m18_odd_m3 });
                return error.ParityTestFailed;
            }

            const got_m18_lg = try qsaGatherSdpaPrefillI8K21Mode(q_m12_lg, k_m12_lg, v_m12_lg, blk_m12_lg, off_m12_lg, ratio, scale, true, 18, s);
            defer _ = mlx.mlx_array_free(got_m18_lg);
            const got_m18_lg2 = try qsaGatherSdpaPrefillI8K21Mode(q_m12_lg, k_m12_lg, v_m12_lg, blk_m12_lg, off_m12_lg, ratio, scale, true, 18, s);
            defer _ = mlx.mlx_array_free(got_m18_lg2);
            try expectF32Close(alloc, got_m18_lg2, got_m18_lg, 0.0, 0.0, s);
            const cos_m18_lg = try cosineF32(alloc, got_m18_lg, got_k14_m12_lg, s);
            if (cos_m18_lg < 0.9998) {
                std.debug.print("gpu-nax K21_MODE=18 large (S=17,kv=24600,topk=512) FAIL cos_m3={d:.6}\n", .{cos_m18_lg});
                return error.ParityTestFailed;
            }

            // TNX_QSA_KV_ZEROCOPY=1 parity (offset=0 cap_blk==n_blk_tot, 0-ULP vs default) + lazy grow on chunk 2 (offset=16384 -> kv=24600).
            const kv_zc0_len: c_int = 16384;
            const nblk_zc0: c_int = @divTrunc(kv_zc0_len + 3, 4);
            var k_zc0 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k_zc0);
            var v_zc0 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(v_zc0);
            try mlx.check(mlx.mlx_slice(&k_zc0, k_m12_lg, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, hkv, kv_zc0_len, hd }, 4, &st4_q, 4, s));
            try mlx.check(mlx.mlx_slice(&v_zc0, v_m12_lg, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, hkv, kv_zc0_len, hd }, 4, &st4_q, 4, s));
            const blk_zc0 = try makeCorrelatedBlocks(alloc, s_m12_lg, 0, nblk_zc0, ratio, topk_m12_lg, 256, 0x745);
            defer _ = mlx.mlx_array_free(blk_zc0);

            var cache_def = KvPreQuantState{};
            defer cache_def.deinit();
            var cache_zc = KvPreQuantState{};
            defer cache_zc.deinit();

            const out_def0 = try qsaGatherSdpaPrefillI8CachedMode(q_m12_lg, k_zc0, v_zc0, blk_zc0, 0, ratio, scale, 18, &cache_def, false, s);
            defer _ = mlx.mlx_array_free(out_def0);
            const out_zc0 = try qsaGatherSdpaPrefillI8CachedMode(q_m12_lg, k_zc0, v_zc0, blk_zc0, 0, ratio, scale, 18, &cache_zc, true, s);
            defer _ = mlx.mlx_array_free(out_zc0);
            try expectF32Close(alloc, out_zc0, out_def0, 0.0, 0.0, s);
            if (cache_zc.cap_blk != nblk_zc0 or cache_def.cap_blk != nblk_zc0 + 512) {
                std.debug.print("gpu-nax KV_ZEROCOPY cap_blk FAIL zc={d} (exp {d}) def={d}\n", .{ cache_zc.cap_blk, nblk_zc0, cache_def.cap_blk });
                return error.ParityTestFailed;
            }

            const blk_zc1 = try makeCorrelatedBlocks(alloc, s_m12_lg, kv_zc0_len, nb_m12_lg, ratio, topk_m12_lg, 384, 0x746);
            defer _ = mlx.mlx_array_free(blk_zc1);
            const out_def1 = try qsaGatherSdpaPrefillI8CachedMode(q_m12_lg, k_m12_lg, v_m12_lg, blk_zc1, kv_zc0_len, ratio, scale, 18, &cache_def, false, s);
            defer _ = mlx.mlx_array_free(out_def1);
            const out_zc1 = try qsaGatherSdpaPrefillI8CachedMode(q_m12_lg, k_m12_lg, v_m12_lg, blk_zc1, kv_zc0_len, ratio, scale, 18, &cache_zc, true, s);
            defer _ = mlx.mlx_array_free(out_zc1);
            try expectF32Close(alloc, out_zc1, out_def1, 0.0, 0.0, s);
            if (cache_zc.cap_blk < nb_m12_lg) {
                std.debug.print("gpu-nax KV_ZEROCOPY lazy-grow FAIL cap={d} < {d}\n", .{ cache_zc.cap_blk, nb_m12_lg });
                return error.ParityTestFailed;
            }
            cache_zc.deinit();
            const out_zc_reinit = try qsaGatherSdpaPrefillI8CachedMode(q_m12_lg, k_zc0, v_zc0, blk_zc0, 0, ratio, scale, 18, &cache_zc, true, s);
            defer _ = mlx.mlx_array_free(out_zc_reinit);
            try expectF32Close(alloc, out_zc_reinit, out_zc0, 0.0, 0.0, s);

            std.debug.print("gpu-nax K21_MODE=18 parity (S=128/65, S=17/kv=24600, 0-ULP vec/rep, KV_ZEROCOPY+grow): cos_ref={d:.6}/{d:.6} cos_m3={d:.6}/{d:.6}/{d:.6} -> ok\n", .{ cos_m18_ref, cos_m18_odd_ref, cos_m18_m3, cos_m18_odd_m3, cos_m18_lg });
        }

        // K28 (BN_K=64 wide paired) parity vs ref_sdpa & K14 (even S=128 & odd S=65).
        const got_k28 = try qsaGatherSdpaPrefillI8K28(q_pre, k_view, v_view, blk_bf, k_i8_len - s_i8, ratio, scale, s);
        defer _ = mlx.mlx_array_free(got_k28);
        const cos_k28_ref = try cosineF32(alloc, got_k28, ref_sdpa, s);
        const cos_k28_k14 = try cosineF32(alloc, got_k28, got_k14, s);
        if (cos_k28_ref < 0.998 or cos_k28_k14 < 0.999) {
            std.debug.print("gpu-nax K28 wide paired FAIL cos_ref={d:.6} cos_k14={d:.6}\n", .{ cos_k28_ref, cos_k28_k14 });
            return error.ParityTestFailed;
        }
        const got_k28_odd = try qsaGatherSdpaPrefillI8K28(q_odd, k_view, v_view, blk_odd, k_i8_len - s_i8, ratio, scale, s);
        defer _ = mlx.mlx_array_free(got_k28_odd);
        const cos_k28_odd_ref = try cosineF32(alloc, got_k28_odd, ref_odd, s);
        const cos_k28_odd_k14 = try cosineF32(alloc, got_k28_odd, got_k14_odd, s);
        if (cos_k28_odd_ref < 0.998 or cos_k28_odd_k14 < 0.999) {
            std.debug.print("gpu-nax K28 wide odd-S FAIL cos_ref={d:.6} cos_k14={d:.6}\n", .{ cos_k28_odd_ref, cos_k28_odd_k14 });
            return error.ParityTestFailed;
        }

        std.debug.print("gpu-nax qsa i8 parity: score cos(f32={d:.6}, f16={d:.6}), K14 cos={d:.6}, K14m4 cos={d:.6} (vs K14={d:.6}, odd={d:.6}/{d:.6}), K14m5 cos={d:.6} (vs K14={d:.6}, odd={d:.6}/{d:.6}), K21v2 cos={d:.6} (vs K14={d:.6}, odd={d:.6}/{d:.6}), K21m7 cos={d:.6} (vs K14={d:.6}, odd={d:.6}/{d:.6}), K21m10 cos={d:.6} (vs K14={d:.6}, odd={d:.6}/{d:.6}), K28 cos={d:.6} (vs K14={d:.6}, odd={d:.6}/{d:.6}) -> ok\n", .{ cos_sc, cos_sc_h, cos_k14, cos_k14m4_ref, cos_k14m4_k14, cos_k14m4_odd_ref, cos_k14m4_odd_k14, cos_k14m5_ref, cos_k14m5_k14, cos_k14m5_odd_ref, cos_k14m5_odd_k14, cos_k21, cos_k21_k14, cos_k21_odd, cos_k21_odd_k14, cos_m7_ref, cos_m7_k14, cos_m7_odd_ref, cos_m7_odd_k14, cos_m10_ref, cos_m10_k14, cos_m10_odd_ref, cos_m10_odd_k14, cos_k28_ref, cos_k28_k14, cos_k28_odd_ref, cos_k28_odd_k14 });

        // 6b. Adaptive paired QSA SDPA parity across rand, corr0 (single-query fallback), corr75, corr95, causal tails, and qL=17, 65, 129, 8192 (GQA=8).
        for ([_]c_int{ 17, 65, 129, 8192 }) |ql_t| {
            const q_t = try testRandBf16(&[_]c_int{ 1, hq, ql_t, hd }, @intCast(0x750 + ql_t), s);
            defer _ = mlx.mlx_array_free(q_t);
            const q_idx_t = try testRandBf16(&[_]c_int{ 1, QSA_IDX_HEADS, ql_t, QSA_IDX_DIM }, @intCast(0x780 + ql_t), s);
            defer _ = mlx.mlx_array_free(q_idx_t);
            const sc_t = try qsaScoreFusedI8(q_idx_t, pool_i8, s);
            defer _ = mlx.mlx_array_free(sc_t);

            const offs_t = if (ql_t <= k_i8_len) [_]c_int{ 7, k_i8_len - ql_t } else [_]c_int{ 7, 0 };
            for (offs_t, 0..) |off_t, oi| {
                if (ql_t > k_i8_len and oi == 1) continue;
                const blk_rand_t = try qsaSelectTopBlocks(sc_t, off_t, ql_t, nb_i8, ratio, topk_i8, s);
                defer _ = mlx.mlx_array_free(blk_rand_t);
                const blk_c0_t = try makeCorrelatedBlocks(alloc, ql_t, off_t, nb_i8, ratio, topk_i8, 0, @intCast(0x7A0 + ql_t));
                defer _ = mlx.mlx_array_free(blk_c0_t);
                const blk_c75_t = try makeCorrelatedBlocks(alloc, ql_t, off_t, nb_i8, ratio, topk_i8, 48, @intCast(0x7C0 + ql_t));
                defer _ = mlx.mlx_array_free(blk_c75_t);
                const blk_c95_t = try makeCorrelatedBlocks(alloc, ql_t, off_t, nb_i8, ratio, topk_i8, 61, @intCast(0x7E0 + ql_t));
                defer _ = mlx.mlx_array_free(blk_c95_t);

                const cases = [_]struct { name: []const u8, blk: mlx.mlx_array }{
                    .{ .name = "rand", .blk = blk_rand_t },
                    .{ .name = "corr0", .blk = blk_c0_t },
                    .{ .name = "corr75", .blk = blk_c75_t },
                    .{ .name = "corr95", .blk = blk_c95_t },
                };
                for (cases) |cs| {
                    const out_def_t = try qsaGatherSdpaPrefillI8(q_t, k_view, v_view, cs.blk, off_t, ratio, scale, s);
                    defer _ = mlx.mlx_array_free(out_def_t);
                    const out_m7_t = try qsaGatherSdpaPrefillI8K21Mode(q_t, k_view, v_view, cs.blk, off_t, ratio, scale, null, 7, s);
                    defer _ = mlx.mlx_array_free(out_m7_t);
                    const out_m10_t = try qsaGatherSdpaPrefillI8K21Mode(q_t, k_view, v_view, cs.blk, off_t, ratio, scale, null, 10, s);
                    defer _ = mlx.mlx_array_free(out_m10_t);
                    const out_m12_t = try qsaGatherSdpaPrefillI8K21Mode(q_t, k_view, v_view, cs.blk, off_t, ratio, scale, null, 12, s);
                    defer _ = mlx.mlx_array_free(out_m12_t);
                    const out_m13_t = try qsaGatherSdpaPrefillI8K21Mode(q_t, k_view, v_view, cs.blk, off_t, ratio, scale, null, 13, s);
                    defer _ = mlx.mlx_array_free(out_m13_t);
                    const out_m14_t = try qsaGatherSdpaPrefillI8K21Mode(q_t, k_view, v_view, cs.blk, off_t, ratio, scale, null, 14, s);
                    defer _ = mlx.mlx_array_free(out_m14_t);
                    const out_m15_t = try qsaGatherSdpaPrefillI8K21Mode(q_t, k_view, v_view, cs.blk, off_t, ratio, scale, null, 15, s);
                    defer _ = mlx.mlx_array_free(out_m15_t);
                    const out_m16_t = try qsaGatherSdpaPrefillI8K21Mode(q_t, k_view, v_view, cs.blk, off_t, ratio, scale, null, 16, s);
                    defer _ = mlx.mlx_array_free(out_m16_t);
                    const out_m17_t = try qsaGatherSdpaPrefillI8K21ModeVec(q_t, k_view, v_view, cs.blk, off_t, ratio, scale, null, 17, true, s);
                    defer _ = mlx.mlx_array_free(out_m17_t);
                    const out_m18_t = try qsaGatherSdpaPrefillI8K21ModeVec(q_t, k_view, v_view, cs.blk, off_t, ratio, scale, null, 18, false, s);
                    defer _ = mlx.mlx_array_free(out_m18_t);
                    if (ql_t == 17) {
                        const out_m16_novec_t = try qsaGatherSdpaPrefillI8K21ModeVec(q_t, k_view, v_view, cs.blk, off_t, ratio, scale, null, 16, false, s);
                        defer _ = mlx.mlx_array_free(out_m16_novec_t);
                        const out_m16_vec_t = try qsaGatherSdpaPrefillI8K21ModeVec(q_t, k_view, v_view, cs.blk, off_t, ratio, scale, null, 16, true, s);
                        defer _ = mlx.mlx_array_free(out_m16_vec_t);
                        try expectF32Close(alloc, out_m16_vec_t, out_m16_novec_t, 0.0, 0.0, s);

                        const out_m17_novec_t = try qsaGatherSdpaPrefillI8K21ModeVec(q_t, k_view, v_view, cs.blk, off_t, ratio, scale, null, 17, false, s);
                        defer _ = mlx.mlx_array_free(out_m17_novec_t);
                        const out_m17_rep_t = try qsaGatherSdpaPrefillI8K21ModeVec(q_t, k_view, v_view, cs.blk, off_t, ratio, scale, null, 17, true, s);
                        defer _ = mlx.mlx_array_free(out_m17_rep_t);
                        try expectF32Close(alloc, out_m17_t, out_m17_novec_t, 0.0, 0.0, s);
                        try expectF32Close(alloc, out_m17_rep_t, out_m17_t, 0.0, 0.0, s);

                        const out_m18_vec_t = try qsaGatherSdpaPrefillI8K21ModeVec(q_t, k_view, v_view, cs.blk, off_t, ratio, scale, null, 18, true, s);
                        defer _ = mlx.mlx_array_free(out_m18_vec_t);
                        const out_m18_rep_t = try qsaGatherSdpaPrefillI8K21ModeVec(q_t, k_view, v_view, cs.blk, off_t, ratio, scale, null, 18, false, s);
                        defer _ = mlx.mlx_array_free(out_m18_rep_t);
                        try expectF32Close(alloc, out_m18_vec_t, out_m18_t, 0.0, 0.0, s);
                        try expectF32Close(alloc, out_m18_rep_t, out_m18_t, 0.0, 0.0, s);
                    }
                    const out_k28_t = try qsaGatherSdpaPrefillI8K28(q_t, k_view, v_view, cs.blk, off_t, ratio, scale, s);
                    defer _ = mlx.mlx_array_free(out_k28_t);
                    const out_k14_t = try qsaGatherSdpaPrefillI8Impl(q_t, k_view, v_view, cs.blk, off_t, ratio, scale, false, s);
                    defer _ = mlx.mlx_array_free(out_k14_t);
                    const out_k14m4_t = try qsaGatherSdpaPrefillI8K14Mode(q_t, k_view, v_view, cs.blk, off_t, ratio, scale, 4, s);
                    defer _ = mlx.mlx_array_free(out_k14m4_t);
                    const cos_k14m4_t = try cosineF32(alloc, out_k14m4_t, out_k14_t, s);
                    if (cos_k14m4_t < 0.9998) {
                        std.debug.print("gpu-nax K14_MODE=4 adaptive parity FAIL qL={d} off={d} {s}: cos_vs_k14={d:.6}\n", .{ ql_t, off_t, cs.name, cos_k14m4_t });
                        return error.ParityTestFailed;
                    }
                    const out_k14m5_t = try qsaGatherSdpaPrefillI8K14Mode(q_t, k_view, v_view, cs.blk, off_t, ratio, scale, 5, s);
                    defer _ = mlx.mlx_array_free(out_k14m5_t);
                    const cos_k14m5_t = try cosineF32(alloc, out_k14m5_t, out_k14_t, s);
                    if (cos_k14m5_t < 0.9998) {
                        std.debug.print("gpu-nax K14_MODE=5 adaptive parity FAIL qL={d} off={d} {s}: cos_vs_k14={d:.6}\n", .{ ql_t, off_t, cs.name, cos_k14m5_t });
                        return error.ParityTestFailed;
                    }
                    const cos_dk = try cosineF32(alloc, out_def_t, out_k14_t, s);
                    if (cos_dk < 0.99999) {
                        std.debug.print("gpu-nax qsa adaptive parity FAIL qL={d} off={d} {s}: cos_vs_k14={d:.6}\n", .{ ql_t, off_t, cs.name, cos_dk });
                        return error.ParityTestFailed;
                    }
                    const cos_m7_t = try cosineF32(alloc, out_m7_t, out_k14_t, s);
                    if (cos_m7_t < 0.9998) {
                        std.debug.print("gpu-nax K21_MODE=7 adaptive parity FAIL qL={d} off={d} {s}: cos_vs_k14={d:.6}\n", .{ ql_t, off_t, cs.name, cos_m7_t });
                        return error.ParityTestFailed;
                    }
                    const cos_m10_t = try cosineF32(alloc, out_m10_t, out_k14_t, s);
                    if (cos_m10_t < 0.9998) {
                        std.debug.print("gpu-nax K21_MODE=10 adaptive parity FAIL qL={d} off={d} {s}: cos_vs_k14={d:.6}\n", .{ ql_t, off_t, cs.name, cos_m10_t });
                        return error.ParityTestFailed;
                    }
                    const cos_m12_t = try cosineF32(alloc, out_m12_t, out_k14_t, s);
                    if (cos_m12_t < 0.9998) {
                        std.debug.print("gpu-nax K21_MODE=12 adaptive parity FAIL qL={d} off={d} {s}: cos_vs_k14={d:.6}\n", .{ ql_t, off_t, cs.name, cos_m12_t });
                        return error.ParityTestFailed;
                    }
                    const cos_m13_t = try cosineF32(alloc, out_m13_t, out_k14_t, s);
                    if (cos_m13_t < 0.9998) {
                        std.debug.print("gpu-nax K21_MODE=13 adaptive parity FAIL qL={d} off={d} {s}: cos_vs_k14={d:.6}\n", .{ ql_t, off_t, cs.name, cos_m13_t });
                        return error.ParityTestFailed;
                    }
                    const cos_m14_t = try cosineF32(alloc, out_m14_t, out_k14_t, s);
                    if (cos_m14_t < 0.9998) {
                        std.debug.print("gpu-nax K21_MODE=14 adaptive parity FAIL qL={d} off={d} {s}: cos_vs_k14={d:.6}\n", .{ ql_t, off_t, cs.name, cos_m14_t });
                        return error.ParityTestFailed;
                    }
                    const cos_m15_t = try cosineF32(alloc, out_m15_t, out_k14_t, s);
                    if (cos_m15_t < 0.9998) {
                        std.debug.print("gpu-nax K21_MODE=15 adaptive parity FAIL qL={d} off={d} {s}: cos_vs_k14={d:.6}\n", .{ ql_t, off_t, cs.name, cos_m15_t });
                        return error.ParityTestFailed;
                    }
                    const cos_m16_t = try cosineF32(alloc, out_m16_t, out_k14_t, s);
                    if (cos_m16_t < 0.9998) {
                        std.debug.print("gpu-nax K21_MODE=16 adaptive parity FAIL qL={d} off={d} {s}: cos_vs_k14={d:.6}\n", .{ ql_t, off_t, cs.name, cos_m16_t });
                        return error.ParityTestFailed;
                    }
                    const cos_m17_t = try cosineF32(alloc, out_m17_t, out_k14_t, s);
                    if (cos_m17_t < 0.9999) {
                        std.debug.print("gpu-nax K21_MODE=17 adaptive parity FAIL qL={d} off={d} {s}: cos_vs_k14={d:.6}\n", .{ ql_t, off_t, cs.name, cos_m17_t });
                        return error.ParityTestFailed;
                    }
                    try expectF32Close(alloc, out_m17_t, out_k14_t, 5.0e-2, 2.0e-2, s);
                    const cos_m18_t = try cosineF32(alloc, out_m18_t, out_k14_t, s);
                    if (cos_m18_t < 0.9998) {
                        std.debug.print("gpu-nax K21_MODE=18 adaptive parity FAIL qL={d} off={d} {s}: cos_vs_k14={d:.6}\n", .{ ql_t, off_t, cs.name, cos_m18_t });
                        return error.ParityTestFailed;
                    }
                    const cos_k28_t = try cosineF32(alloc, out_k28_t, out_k14_t, s);
                    if (cos_k28_t < 0.999) {
                        std.debug.print("gpu-nax K28 wide parity FAIL qL={d} off={d} {s}: cos_vs_k14={d:.6}\n", .{ ql_t, off_t, cs.name, cos_k28_t });
                        return error.ParityTestFailed;
                    }
                    if (ql_t == 17 and off_t == 7) {
                        const ref_t = try qsaDenseMaskedSdpaRef(q_t, k_view, v_view, cs.blk, off_t, k_i8_len, ratio, scale, s);
                        defer _ = mlx.mlx_array_free(ref_t);
                        const cos_ref = try cosineF32(alloc, out_def_t, ref_t, s);
                        const cos_m10_ref_t = try cosineF32(alloc, out_m10_t, ref_t, s);
                        const cos_k28_ref_t = try cosineF32(alloc, out_k28_t, ref_t, s);
                        if (cos_ref < 0.998 or cos_m10_ref_t < 0.998 or cos_k28_ref_t < 0.998) {
                            std.debug.print("gpu-nax qsa adaptive ref FAIL qL={d} off={d} {s}: def={d:.6} m10={d:.6} k28={d:.6}\n", .{ ql_t, off_t, cs.name, cos_ref, cos_m10_ref_t, cos_k28_ref_t });
                            return error.ParityTestFailed;
                        }
                    }
                }
            }
        }
        std.debug.print("gpu-nax qsa adaptive prefill parity (rand/corr0/corr75/corr95, causal tails, qL=17,65,129,8192, GQA=8, K21v2+K21m10+K28 vs K14): ok\n", .{});

        // 6c. K25 4-token grouped NAX INT8 parity (qL=65, 66, 67, 129, rand/corr75/corr95 + causal tails) vs K14.
        for ([_]c_int{ 65, 66, 67, 129 }) |ql_g4| {
            const q_g4 = try testRandBf16(&[_]c_int{ 1, hq, ql_g4, hd }, @intCast(0x810 + ql_g4), s);
            defer _ = mlx.mlx_array_free(q_g4);
            const q_idx_g4 = try testRandBf16(&[_]c_int{ 1, QSA_IDX_HEADS, ql_g4, QSA_IDX_DIM }, @intCast(0x840 + ql_g4), s);
            defer _ = mlx.mlx_array_free(q_idx_g4);
            const sc_g4 = try qsaScoreFusedI8(q_idx_g4, pool_i8, s);
            defer _ = mlx.mlx_array_free(sc_g4);

            for ([_]c_int{ 7, k_i8_len - ql_g4 }) |off_g4| {
                const blk_rand_g4 = try qsaSelectTopBlocks(sc_g4, off_g4, ql_g4, nb_i8, ratio, topk_i8, s);
                defer _ = mlx.mlx_array_free(blk_rand_g4);
                const blk_c75_g4 = try makeCorrelatedBlocks(alloc, ql_g4, off_g4, nb_i8, ratio, topk_i8, 48, @intCast(0x880 + ql_g4));
                defer _ = mlx.mlx_array_free(blk_c75_g4);
                const blk_c95_g4 = try makeCorrelatedBlocks(alloc, ql_g4, off_g4, nb_i8, ratio, topk_i8, 61, @intCast(0x8C0 + ql_g4));
                defer _ = mlx.mlx_array_free(blk_c95_g4);
                const cases_g4 = [_]struct { name: []const u8, blk: mlx.mlx_array }{
                    .{ .name = "rand", .blk = blk_rand_g4 },
                    .{ .name = "corr75", .blk = blk_c75_g4 },
                    .{ .name = "corr95", .blk = blk_c95_g4 },
                };
                for (cases_g4) |cs| {
                    const out_k25 = try qsaGatherSdpaPrefillI8WithMode(q_g4, k_view, v_view, cs.blk, off_g4, ratio, scale, null, true, null, null, null, null, false, null, null, s);
                    defer _ = mlx.mlx_array_free(out_k25);
                    const out_k14_g4 = try qsaGatherSdpaPrefillI8WithMode(q_g4, k_view, v_view, cs.blk, off_g4, ratio, scale, false, false, null, null, null, null, false, null, null, s);
                    defer _ = mlx.mlx_array_free(out_k14_g4);
                    const cos_g4 = try cosineF32(alloc, out_k25, out_k14_g4, s);
                    if (cos_g4 < 0.9999) {
                        std.debug.print("gpu-nax qsa K25 group4 FAIL qL={d} off={d} {s}: cos_vs_k14={d:.6}\n", .{ ql_g4, off_g4, cs.name, cos_g4 });
                        return error.ParityTestFailed;
                    }
                }
            }
        }
        std.debug.print("gpu-nax qsa K25 group4 parity (qL=65,66,67,129, rand/corr75/corr95, cos >= 0.9999 vs K14): ok\n", .{});

        // 6d. K26 fused prefill Q/K/V prep parity (strided joined inputs, S=65, offset=7, rd=64) vs composed MLX ops.
        {
            const s_qkv: c_int = 65;
            const off_qkv: c_int = 7;
            const rd_qkv: c_int = 64;
            const eps_qkv: f32 = 1e-6;
            const theta_qkv: f32 = 10000000.0;
            const q_w: c_int = hq * 512;
            const k_w: c_int = hkv * hd;
            const j_all = try testRandBf16(&[_]c_int{ 1, s_qkv, q_w + 2 * k_w + 640 }, 0x8F1, s);
            defer _ = mlx.mlx_array_free(j_all);
            const qw = try testRandBf16(&[_]c_int{hd}, 0x8F2, s);
            defer _ = mlx.mlx_array_free(qw);
            const kw = try testRandBf16(&[_]c_int{hd}, 0x8F3, s);
            defer _ = mlx.mlx_array_free(kw);

            const st3_qkv = [_]c_int{ 1, 1, 1 };
            var qp_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(qp_sl);
            var kp_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(kp_sl);
            var vp_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(vp_sl);
            try mlx.check(mlx.mlx_slice(&qp_sl, j_all, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, s_qkv, q_w }, 3, &st3_qkv, 3, s));
            try mlx.check(mlx.mlx_slice(&kp_sl, j_all, &[_]c_int{ 0, 0, q_w }, 3, &[_]c_int{ 1, s_qkv, q_w + k_w }, 3, &st3_qkv, 3, s));
            try mlx.check(mlx.mlx_slice(&vp_sl, j_all, &[_]c_int{ 0, 0, q_w + k_w }, 3, &[_]c_int{ 1, s_qkv, q_w + 2 * k_w }, 3, &st3_qkv, 3, s));

            var got_qkv = (try attnPrefillQkvPrep(qp_sl, kp_sl, vp_sl, qw, kw, hq, hkv, s_qkv, off_qkv, rd_qkv, theta_qkv, eps_qkv, s)).?;
            defer got_qkv.deinit();

            var qg4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(qg4);
            try mlx.check(mlx.mlx_reshape(&qg4, qp_sl, &[_]c_int{ 1, s_qkv, hq, hd * 2 }, 4, s));
            var svec_q = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(svec_q);
            try mlx.check(mlx.mlx_split(&svec_q, qg4, 2, -1, s));
            var q_only = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_only);
            try mlx.check(mlx.mlx_vector_array_get(&q_only, svec_q, 0));

            var k_r4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k_r4);
            var v_r4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(v_r4);
            try mlx.check(mlx.mlx_reshape(&k_r4, kp_sl, &[_]c_int{ 1, s_qkv, hkv, hd }, 4, s));
            try mlx.check(mlx.mlx_reshape(&v_r4, vp_sl, &[_]c_int{ 1, s_qkv, hkv, hd }, 4, s));

            var q_n = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_n);
            var k_n = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k_n);
            try mlx.check(mlx.mlx_fast_rms_norm(&q_n, q_only, qw, eps_qkv, s));
            try mlx.check(mlx.mlx_fast_rms_norm(&k_n, k_r4, kw, eps_qkv, s));

            const perm_qkv = [_]c_int{ 0, 2, 1, 3 };
            var q_t = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_t);
            var k_t = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k_t);
            var v_t_ref = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(v_t_ref);
            try mlx.check(mlx.mlx_transpose_axes(&q_t, q_n, &perm_qkv, 4, s));
            try mlx.check(mlx.mlx_transpose_axes(&k_t, k_n, &perm_qkv, 4, s));
            try mlx.check(mlx.mlx_transpose_axes(&v_t_ref, v_r4, &perm_qkv, 4, s));

            const rope_base = mlx.mlx_optional_float{ .value = theta_qkv, .has_value = true };
            const none_freqs = mlx.mlx_array{ .ctx = null };
            var q_ref = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_ref);
            var k_ref = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k_ref);
            try mlx.check(mlx.mlx_fast_rope(&q_ref, q_t, rd_qkv, false, rope_base, 1.0, off_qkv, none_freqs, s));
            try mlx.check(mlx.mlx_fast_rope(&k_ref, k_t, rd_qkv, false, rope_base, 1.0, off_qkv, none_freqs, s));

            try expectF32Close(alloc, got_qkv.v_t, v_t_ref, 0.0, 0.0, s);
            try expectF32Close(alloc, got_qkv.q_rope, q_ref, 2e-2, 2e-2, s);
            try expectF32Close(alloc, got_qkv.k_rope, k_ref, 2e-2, 2e-2, s);

            var got_qkv_q = (try attnPrefillQkvPrepQuantMode(qp_sl, kp_sl, vp_sl, qw, kw, hq, hkv, s_qkv, off_qkv, rd_qkv, theta_qkv, eps_qkv, false, s)).?;
            defer got_qkv_q.deinit();
            try expectF32Close(alloc, got_qkv_q.v_t, v_t_ref, 0.0, 0.0, s);
            try expectF32Close(alloc, got_qkv_q.k_rope, k_ref, 2e-2, 2e-2, s);
            const qp_ref = try int8_attn.quantRows(got_qkv.q_rope, 1, null, 1e-20, true, true, s);
            defer for (qp_ref) |a| {
                _ = mlx.mlx_array_free(a);
            };
            try expectF32Close(alloc, got_qkv_q.q_s, qp_ref[1], 1e-5, 1e-4, s);
            var q_q_f = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_q_f);
            var q_r_f = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_r_f);
            try mlx.check(mlx.mlx_astype(&q_q_f, got_qkv_q.q_q, .float32, s));
            try mlx.check(mlx.mlx_astype(&q_r_f, qp_ref[0], .float32, s));
            const cos_k26_qq = try cosineF32(alloc, q_q_f, q_r_f, s);
            if (cos_k26_qq < 0.9999) {
                std.debug.print("gpu-nax qsa K26_QUANT_Q q_q cos={d:.6} -> FAIL\n", .{cos_k26_qq});
                return error.ParityTestFailed;
            }
            var got_qkv_qf = (try attnPrefillQkvPrepQuantMode(qp_sl, kp_sl, vp_sl, qw, kw, hq, hkv, s_qkv, off_qkv, rd_qkv, theta_qkv, eps_qkv, true, s)).?;
            defer got_qkv_qf.deinit();
            try expectF32Close(alloc, got_qkv_qf.v_t, got_qkv_q.v_t, 0.0, 0.0, s);
            // K31 rounds x*inv to bf16 before multiplying by the norm weight,
            // matching MLX RMSNorm. K26 retains the f32 product, so it is not
            // a strict reference for K31. Compare with the composed MLX result.
            try expectF32Close(alloc, got_qkv_qf.k_rope, k_ref, 1e-4, 1e-4, s);
            try expectF32Close(alloc, got_qkv_qf.q_s, got_qkv_q.q_s, 1e-5, 1e-4, s);
            var q_qf_f = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_qf_f);
            try mlx.check(mlx.mlx_astype(&q_qf_f, got_qkv_qf.q_q, .float32, s));
            const cos_k26_qf = try cosineF32(alloc, q_qf_f, q_q_f, s);
            if (cos_k26_qf < 0.99999) {
                std.debug.print("gpu-nax qsa K26_QUANT_Q_FAST q_q cos={d:.6} -> FAIL\n", .{cos_k26_qf});
                return error.ParityTestFailed;
            }
            const dc_pq = (try denseCausalSdpaPrefillI8Prequant(got_qkv_q.q_q, got_qkv_q.q_s, got_qkv_q.k_rope, got_qkv_q.v_t, 0, scale, s)) orelse return error.ParityTestFailed;
            defer _ = mlx.mlx_array_free(dc_pq);
            const dc_ref_pq = (try denseCausalSdpaPrefillI8(got_qkv.q_rope, got_qkv.k_rope, got_qkv.v_t, 0, scale, s)) orelse return error.ParityTestFailed;
            defer _ = mlx.mlx_array_free(dc_ref_pq);
            const cos_dc_pq = try cosineF32(alloc, dc_pq, dc_ref_pq, s);
            if (cos_dc_pq < 0.9999) {
                std.debug.print("gpu-nax qsa K26_QUANT_Q denseCausal prequant cos={d:.6} -> FAIL\n", .{cos_dc_pq});
                return error.ParityTestFailed;
            }
            const p_idx_pq = try testRandBf16(&[_]c_int{ 1, @divTrunc(s_qkv, ratio), QSA_IDX_DIM }, 0x8F4, s);
            defer _ = mlx.mlx_array_free(p_idx_pq);
            const q_idx_pq = try testRandBf16(&[_]c_int{ 1, QSA_IDX_HEADS, s_qkv, QSA_IDX_DIM }, 0x8F5, s);
            defer _ = mlx.mlx_array_free(q_idx_pq);
            const sc_pq = try qsaScoreFusedI8(q_idx_pq, p_idx_pq, s);
            defer _ = mlx.mlx_array_free(sc_pq);
            const blk_pq = try qsaSelectTopBlocks(sc_pq, 0, s_qkv, @divTrunc(s_qkv, ratio), ratio, 8, s);
            defer _ = mlx.mlx_array_free(blk_pq);
            const qsa_pq = try qsaGatherSdpaPrefillI8Prequant(got_qkv_q.q_q, got_qkv_q.q_s, got_qkv_q.k_rope, got_qkv_q.v_t, blk_pq, 0, ratio, scale, s);
            defer _ = mlx.mlx_array_free(qsa_pq);
            const qsa_ref_pq = try qsaGatherSdpaPrefillI8(got_qkv.q_rope, got_qkv.k_rope, got_qkv.v_t, blk_pq, 0, ratio, scale, s);
            defer _ = mlx.mlx_array_free(qsa_ref_pq);
            const cos_qsa_pq = try cosineF32(alloc, qsa_pq, qsa_ref_pq, s);
            if (cos_qsa_pq < 0.9999) {
                std.debug.print("gpu-nax qsa K26_QUANT_Q qsaGather prequant cos={d:.6} -> FAIL\n", .{cos_qsa_pq});
                return error.ParityTestFailed;
            }
            std.debug.print("gpu-nax qsa K26 prefill QKV prep + K26_QUANT_Q parity (S=65, off=7, strided, q_q={d:.6}, dc={d:.6}, qsa={d:.6}): ok\n", .{ cos_k26_qq, cos_dc_pq, cos_qsa_pq });
        }

        // 6e. K27 & K27v2 (NSG=4, NSG=8) dense causal INT8 GQA=8 NAX parity (S=64, 65, 67, 128, 257 with offset=0 and offset=128 on strided KvView).
        {
            const kv_dc: c_int = 512;
            const cap_dc: c_int = 640;
            const k_cap_dc = try testRandBf16(&[_]c_int{ 1, hkv, cap_dc, hd }, 0x8A1, s);
            defer _ = mlx.mlx_array_free(k_cap_dc);
            const v_cap_dc = try testRandBf16(&[_]c_int{ 1, hkv, cap_dc, hd }, 0x8A2, s);
            defer _ = mlx.mlx_array_free(v_cap_dc);
            const k_view_dc = try sliceKvTo(k_cap_dc, kv_dc, s);
            defer _ = mlx.mlx_array_free(k_view_dc);
            const v_view_dc = try sliceKvTo(v_cap_dc, kv_dc, s);
            defer _ = mlx.mlx_array_free(v_view_dc);

            for ([_]c_int{ 64, 65, 67, 128, 257 }) |s_dc| {
                const q_dc = try testRandBf16(&[_]c_int{ 1, hq, s_dc, hd }, @intCast(0x8B0 + s_dc), s);
                defer _ = mlx.mlx_array_free(q_dc);
                for ([_]c_int{ 0, 128 }) |off_dc| {
                    const got_dc = (try denseCausalSdpaPrefillI8WithMode(q_dc, k_view_dc, v_view_dc, off_dc, scale, false, null, 0, s)) orelse return error.ParityTestFailed;
                    defer _ = mlx.mlx_array_free(got_dc);
                    const got_dc_m3 = (try denseCausalSdpaPrefillI8WithMode(q_dc, k_view_dc, v_view_dc, off_dc, scale, false, null, 3, s)) orelse return error.ParityTestFailed;
                    defer _ = mlx.mlx_array_free(got_dc_m3);
                    const got_dc_v2_4 = (try denseCausalSdpaPrefillI8WithMode(q_dc, k_view_dc, v_view_dc, off_dc, scale, true, 4, null, s)) orelse return error.ParityTestFailed;
                    defer _ = mlx.mlx_array_free(got_dc_v2_4);
                    const got_dc_v2_8 = (try denseCausalSdpaPrefillI8WithMode(q_dc, k_view_dc, v_view_dc, off_dc, scale, true, 8, null, s)) orelse return error.ParityTestFailed;
                    defer _ = mlx.mlx_array_free(got_dc_v2_8);
                    const ref_dc = try qsaDenseCausalSdpaRef(alloc, q_dc, k_view_dc, v_view_dc, off_dc, scale, s);
                    defer _ = mlx.mlx_array_free(ref_dc);
                    const cos_dc = try cosineF32(alloc, got_dc, ref_dc, s);
                    const cos_dc_m3_ref = try cosineF32(alloc, got_dc_m3, ref_dc, s);
                    const cos_dc_m3_k27 = try cosineF32(alloc, got_dc_m3, got_dc, s);
                    const cos_v2_4 = try cosineF32(alloc, got_dc_v2_4, ref_dc, s);
                    const cos_v2_8 = try cosineF32(alloc, got_dc_v2_8, ref_dc, s);
                    if (cos_dc < 0.998 or cos_dc_m3_ref < 0.998 or cos_dc_m3_k27 < 0.999 or cos_v2_4 < 0.998 or cos_v2_8 < 0.998) {
                        std.debug.print("gpu-nax K27/K27m3/K27v2 dense causal INT8 GQA=8 parity FAIL S={d} off={d}: k27={d:.6} m3_ref={d:.6} m3_k27={d:.6} v2_4={d:.6} v2_8={d:.6}\n", .{ s_dc, off_dc, cos_dc, cos_dc_m3_ref, cos_dc_m3_k27, cos_v2_4, cos_v2_8 });
                        return error.ParityTestFailed;
                    }
                }
            }
            prewarmDenseCausalI8(s);
            prewarmDenseCausalI8(s);
            std.debug.print("gpu-nax K27 + K27m3 + K27v2(NSG=4,8) dense causal INT8 GQA=8 parity (S=64,65,67,128,257; off=0,128; cos >= 0.998) + prewarm: ok\n", .{});
        }

        // 6f. Wave 75C: K14_MODE=6 (NSG=2, NSG=1) at kv=16384 & K27_MODE=3 (offset=0, 8192) at S=64, 1340, 8192 parity.
        {
            const kv_16k: c_int = 16384;
            const nb_16k: c_int = @divTrunc(kv_16k, ratio);
            const k_16k = try testRandBf16(&[_]c_int{ 1, hkv, kv_16k, hd }, 0x8C1, s);
            defer _ = mlx.mlx_array_free(k_16k);
            const v_16k = try testRandBf16(&[_]c_int{ 1, hkv, kv_16k, hd }, 0x8C2, s);
            defer _ = mlx.mlx_array_free(v_16k);
            const p_idx_16k = try testRandBf16(&[_]c_int{ 1, nb_16k, QSA_IDX_DIM }, 0x8C3, s);
            defer _ = mlx.mlx_array_free(p_idx_16k);

            for ([_]c_int{ 64, 1340, 8192 }) |s_w75| {
                const q_w75 = try testRandBf16(&[_]c_int{ 1, hq, s_w75, hd }, @intCast(0x8D0 + s_w75), s);
                defer _ = mlx.mlx_array_free(q_w75);
                const q_idx_w75 = try testRandBf16(&[_]c_int{ 1, QSA_IDX_HEADS, s_w75, QSA_IDX_DIM }, @intCast(0x8E0 + s_w75), s);
                defer _ = mlx.mlx_array_free(q_idx_w75);
                const sc_w75 = try qsaScoreFusedI8(q_idx_w75, p_idx_16k, s);
                defer _ = mlx.mlx_array_free(sc_w75);
                const off_qsa = kv_16k - s_w75;
                const blk_w75 = try qsaSelectTopBlocks(sc_w75, off_qsa, s_w75, nb_16k, ratio, block_topk, s);
                defer _ = mlx.mlx_array_free(blk_w75);

                const ref_m3 = try qsaGatherSdpaPrefillI8K14Mode(q_w75, k_16k, v_16k, blk_w75, off_qsa, ratio, scale, 3, s);
                defer _ = mlx.mlx_array_free(ref_m3);
                const got_m6_2 = try qsaGatherSdpaPrefillI8K14ModeNsg(q_w75, k_16k, v_16k, blk_w75, off_qsa, ratio, scale, 6, 2, s);
                defer _ = mlx.mlx_array_free(got_m6_2);
                const got_m6_1 = try qsaGatherSdpaPrefillI8K14ModeNsg(q_w75, k_16k, v_16k, blk_w75, off_qsa, ratio, scale, 6, 1, s);
                defer _ = mlx.mlx_array_free(got_m6_1);
                const got_k14_m7 = try qsaGatherSdpaPrefillI8K14Mode(q_w75, k_16k, v_16k, blk_w75, off_qsa, ratio, scale, 7, s);
                defer _ = mlx.mlx_array_free(got_k14_m7);
                const got_k14_m8 = try qsaGatherSdpaPrefillI8K14Mode(q_w75, k_16k, v_16k, blk_w75, off_qsa, ratio, scale, 8, s);
                defer _ = mlx.mlx_array_free(got_k14_m8);
                const cos_m6_2 = try cosineF32(alloc, got_m6_2, ref_m3, s);
                const cos_m6_1 = try cosineF32(alloc, got_m6_1, ref_m3, s);
                const cos_k14_m7 = try cosineF32(alloc, got_k14_m7, ref_m3, s);
                const cos_k14_m8 = try cosineF32(alloc, got_k14_m8, ref_m3, s);
                if (cos_m6_2 < 0.999 or cos_m6_1 < 0.999 or cos_k14_m7 < 0.9998 or cos_k14_m8 < 0.9995) {
                    std.debug.print("gpu-nax K14_MODE=6/7/8 parity FAIL S={d} kv=16384: m6_2={d:.6} m6_1={d:.6} m7={d:.6} m8={d:.6}\n", .{ s_w75, cos_m6_2, cos_m6_1, cos_k14_m7, cos_k14_m8 });
                    return error.ParityTestFailed;
                }
                if (s_w75 == 64) {
                    const ref_dense_qsa = try qsaDenseMaskedSdpaRef(q_w75, k_16k, v_16k, blk_w75, off_qsa, kv_16k, ratio, scale, s);
                    defer _ = mlx.mlx_array_free(ref_dense_qsa);
                    const cos_m6_ref = try cosineF32(alloc, got_m6_2, ref_dense_qsa, s);
                    const cos_k14_m7_ref = try cosineF32(alloc, got_k14_m7, ref_dense_qsa, s);
                    const cos_k14_m8_ref = try cosineF32(alloc, got_k14_m8, ref_dense_qsa, s);
                    if (cos_m6_ref < 0.998 or cos_k14_m7_ref < 0.998 or cos_k14_m8_ref < 0.998) {
                        std.debug.print("gpu-nax K14_MODE=6/7/8 vs dense ref FAIL S=64: m6={d:.6} m7={d:.6} m8={d:.6}\n", .{ cos_m6_ref, cos_k14_m7_ref, cos_k14_m8_ref });
                        return error.ParityTestFailed;
                    }
                }

                for ([_]c_int{ 0, 8192 }) |off_k27| {
                    const got_k27_0 = (try denseCausalSdpaPrefillI8WithMode(q_w75, k_16k, v_16k, off_k27, scale, false, null, 0, s)) orelse return error.ParityTestFailed;
                    defer _ = mlx.mlx_array_free(got_k27_0);
                    const got_k27_3 = (try denseCausalSdpaPrefillI8WithMode(q_w75, k_16k, v_16k, off_k27, scale, false, null, 3, s)) orelse return error.ParityTestFailed;
                    defer _ = mlx.mlx_array_free(got_k27_3);
                    const cos_k27_3 = try cosineF32(alloc, got_k27_3, got_k27_0, s);
                    if (cos_k27_3 < 0.999) {
                        std.debug.print("gpu-nax K27_MODE=3 parity FAIL S={d} off={d}: cos_vs_m0={d:.6}\n", .{ s_w75, off_k27, cos_k27_3 });
                        return error.ParityTestFailed;
                    }
                    if (s_w75 < 8192) {
                        const ref_k27_dc = try qsaDenseCausalSdpaRef(alloc, q_w75, k_16k, v_16k, off_k27, scale, s);
                        defer _ = mlx.mlx_array_free(ref_k27_dc);
                        const cos_k27_ref = try cosineF32(alloc, got_k27_3, ref_k27_dc, s);
                        if (cos_k27_ref < 0.998) {
                            std.debug.print("gpu-nax K27_MODE=3 vs ref FAIL S={d} off={d}: cos={d:.6}\n", .{ s_w75, off_k27, cos_k27_ref });
                            return error.ParityTestFailed;
                        }
                    }
                }
            }
            std.debug.print("gpu-nax Wave75C parity: K14_MODE=6(NSG=1,2),7,8 kv=16384 + K27_MODE=3(off=0,8192) at S=64,1340,8192 (finite + cos>=0.999): ok\n", .{});
        }
    }

    // 7. Split (hist + new) QSA tree & linear verify parity (T=12 3-level tree + S=4 linear chain).
    {
        const kv_t7: c_int = 512;
        const cap_t7: c_int = 640;
        const nb_t7: c_int = @divTrunc(kv_t7, ratio);
        const topk_t7: c_int = 64;
        const k_cap7 = try testRandBf16(&[_]c_int{ 1, hkv, cap_t7, hd }, 0x803, s);
        defer _ = mlx.mlx_array_free(k_cap7);
        const v_cap7 = try testRandBf16(&[_]c_int{ 1, hkv, cap_t7, hd }, 0x804, s);
        defer _ = mlx.mlx_array_free(v_cap7);
        const k_view7 = try sliceKvTo(k_cap7, kv_t7, s);
        defer _ = mlx.mlx_array_free(k_view7);
        const v_view7 = try sliceKvTo(v_cap7, kv_t7, s);
        defer _ = mlx.mlx_array_free(v_view7);
        const p_idx7 = try testRandBf16(&[_]c_int{ 1, nb_t7, QSA_IDX_DIM }, 0x805, s);
        defer _ = mlx.mlx_array_free(p_idx7);

        const p0_len: c_int = kv_t7 - 4;
        const s_lin: c_int = 4;
        const q_lin = try testRandBf16(&[_]c_int{ 1, hq, s_lin, hd }, 0x801, s);
        defer _ = mlx.mlx_array_free(q_lin);
        const hk_lin = try sliceKvTo(k_cap7, p0_len, s);
        defer _ = mlx.mlx_array_free(hk_lin);
        const hv_lin = try sliceKvTo(v_cap7, p0_len, s);
        defer _ = mlx.mlx_array_free(hv_lin);
        var nk_lin = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(nk_lin);
        var nv_lin = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(nv_lin);
        try mlx.check(mlx.mlx_slice(&nk_lin, k_view7, &[_]c_int{ 0, 0, p0_len, 0 }, 4, &[_]c_int{ 1, hkv, kv_t7, hd }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
        try mlx.check(mlx.mlx_slice(&nv_lin, v_view7, &[_]c_int{ 0, 0, p0_len, 0 }, 4, &[_]c_int{ 1, hkv, kv_t7, hd }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));

        const q_idx_lin = try testRandBf16(&[_]c_int{ 1, QSA_IDX_HEADS, s_lin, QSA_IDX_DIM }, 0x802, s);
        defer _ = mlx.mlx_array_free(q_idx_lin);
        const sc_lin = try qsaScoreFused(q_idx_lin, p_idx7, s);
        defer _ = mlx.mlx_array_free(sc_lin);
        const blk_lin = try qsaSelectTopBlocks(sc_lin, p0_len, s_lin, nb_t7, ratio, topk_t7, s);
        defer _ = mlx.mlx_array_free(blk_lin);

        const got_lin = try qsaGatherSdpaTree(q_lin, hk_lin, hv_lin, nk_lin, nv_lin, blk_lin, null, p0_len, ratio, scale, s);
        defer _ = mlx.mlx_array_free(got_lin);
        const ref_lin = try qsaDenseMaskedSdpaRef(q_lin, k_view7, v_view7, blk_lin, p0_len, kv_t7, ratio, scale, s);
        defer _ = mlx.mlx_array_free(ref_lin);
        try expectF32Close(alloc, got_lin, ref_lin, 1.5e-2, 2.0e-2, s);

        // Tree parity: T=12 nodes over unaligned historical p0_tree=kv_t7-5 (n_htail=3) + new_k/v [1, hkv, 12, 256]
        const t_tree: c_int = 12;
        const p0_tree: c_int = kv_t7 - 5; // 507 = 126*4 + 3 (n_htail = 3)
        const hk_tr = try sliceKvTo(k_cap7, p0_tree, s);
        defer _ = mlx.mlx_array_free(hk_tr);
        const hv_tr = try sliceKvTo(v_cap7, p0_tree, s);
        defer _ = mlx.mlx_array_free(hv_tr);
        const parents_tree = [_]i32{ -1, 0, 0, 0, 1, 1, 2, 3, 4, 5, 6, 7 };
        var anc_masks: [12]u32 = @splat(0);
        for (0..12) |w| {
            var cur: i32 = @intCast(w);
            while (cur >= 0) {
                anc_masks[w] |= @as(u32, 1) << @intCast(cur);
                cur = parents_tree[@intCast(cur)];
            }
        }
        const anc_arr = mlx.mlx_array_new_data(&anc_masks, &[_]c_int{t_tree}, 1, .uint32);
        defer _ = mlx.mlx_array_free(anc_arr);
        const q_tr = try testRandBf16(&[_]c_int{ 1, hq, t_tree, hd }, 0x811, s);
        defer _ = mlx.mlx_array_free(q_tr);
        const nk_tr = try testRandBf16(&[_]c_int{ 1, hkv, t_tree, hd }, 0x812, s);
        defer _ = mlx.mlx_array_free(nk_tr);
        const nv_tr = try testRandBf16(&[_]c_int{ 1, hkv, t_tree, hd }, 0x813, s);
        defer _ = mlx.mlx_array_free(nv_tr);
        const q_idx_tr = try testRandBf16(&[_]c_int{ 1, QSA_IDX_HEADS, t_tree, QSA_IDX_DIM }, 0x814, s);
        defer _ = mlx.mlx_array_free(q_idx_tr);
        var p_idx_tr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(p_idx_tr);
        const nb_tr = @divTrunc(p0_tree, ratio);
        try mlx.check(mlx.mlx_slice(&p_idx_tr, p_idx7, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, nb_tr, QSA_IDX_DIM }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        const sc_tr = try qsaScoreFused(q_idx_tr, p_idx_tr, s);
        defer _ = mlx.mlx_array_free(sc_tr);
        const blk_tr = try qsaSelectTopBlocks(sc_tr, nb_tr * ratio - 1, t_tree, nb_tr, ratio, topk_t7, s);
        defer _ = mlx.mlx_array_free(blk_tr);

        const got_tr = try qsaGatherSdpaTree(q_tr, hk_tr, hv_tr, nk_tr, nv_tr, blk_tr, anc_arr, p0_tree, ratio, scale, s);
        defer _ = mlx.mlx_array_free(got_tr);

        // Compare leaf node w=8 (path: 0 -> 1 -> 4 -> 8) against explicit-mask dense SDPA on concatenated path KV
        const blk_h = try readHostI32(alloc, blk_tr, s);
        defer alloc.free(blk_h);
        const kb_tr: usize = @intCast(mlx.getShape(blk_tr)[2]);
        const path8 = [_]c_int{ 0, 1, 4, 8 };
        var path_parts_k: [5]mlx.mlx_array = undefined;
        var path_parts_v: [5]mlx.mlx_array = undefined;
        path_parts_k[0] = hk_tr;
        path_parts_v[0] = hv_tr;
        for (path8, 0..) |node_i, pi| {
            path_parts_k[1 + pi] = mlx.mlx_array_new();
            path_parts_v[1 + pi] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&path_parts_k[1 + pi], nk_tr, &[_]c_int{ 0, 0, node_i, 0 }, 4, &[_]c_int{ 1, hkv, node_i + 1, hd }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
            try mlx.check(mlx.mlx_slice(&path_parts_v[1 + pi], nv_tr, &[_]c_int{ 0, 0, node_i, 0 }, 4, &[_]c_int{ 1, hkv, node_i + 1, hd }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
        }
        defer for (1..5) |pi| {
            _ = mlx.mlx_array_free(path_parts_k[pi]);
            _ = mlx.mlx_array_free(path_parts_v[pi]);
        };
        const vk = mlx.mlx_vector_array_new_data(&path_parts_k, 5);
        defer _ = mlx.mlx_vector_array_free(vk);
        const vv = mlx.mlx_vector_array_new_data(&path_parts_v, 5);
        defer _ = mlx.mlx_vector_array_free(vv);
        var cat_k8 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cat_k8);
        var cat_v8 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cat_v8);
        try mlx.check(mlx.mlx_concatenate_axis(&cat_k8, vk, 2, s));
        try mlx.check(mlx.mlx_concatenate_axis(&cat_v8, vv, 2, s));
        const cat_len8: usize = @intCast(p0_tree + 4);
        const mbuf8 = try alloc.alloc(bool, cat_len8);
        defer alloc.free(mbuf8);
        @memset(mbuf8, false);
        for (blk_h[8 * kb_tr ..][0..kb_tr]) |blk_id| {
            if (blk_id == QSA_SENTINEL) break;
            for (0..@intCast(ratio)) |rj| {
                const tp: usize = @intCast(blk_id * ratio + @as(c_int, @intCast(rj)));
                if (tp < @as(usize, @intCast(nb_tr * ratio))) mbuf8[tp] = true;
            }
        }
        for (@intCast(nb_tr * ratio)..cat_len8) |tp| mbuf8[tp] = true;
        const mask8 = mlx.mlx_array_new_data(mbuf8.ptr, &[_]c_int{ 1, 1, 1, @intCast(cat_len8) }, 4, .bool_);
        defer _ = mlx.mlx_array_free(mask8);
        var q8 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q8);
        try mlx.check(mlx.mlx_slice(&q8, q_tr, &[_]c_int{ 0, 0, 8, 0 }, 4, &[_]c_int{ 1, hq, 9, hd }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
        var got8 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(got8);
        try mlx.check(mlx.mlx_slice(&got8, got_tr, &[_]c_int{ 0, 0, 8, 0 }, 4, &[_]c_int{ 1, hq, 9, hd }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
        var ref8 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref8);
        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&ref8, q8, cat_k8, cat_v8, scale, "", mask8, .{ .ctx = null }, false, s));
        try expectF32Close(alloc, got8, ref8, 1.5e-2, 2.0e-2, s);

        // Exact block-boundary tree parity across all residues p0 % 4 = 0, 1, 2, 3 (including completed block hist_complete).
        for ([_]c_int{ 504, 505, 506, 507 }) |p0_res| {
            const hk_r = try sliceKvTo(k_cap7, p0_res, s);
            defer _ = mlx.mlx_array_free(hk_r);
            const hv_r = try sliceKvTo(v_cap7, p0_res, s);
            defer _ = mlx.mlx_array_free(hv_r);
            const hc = @divTrunc(p0_res, ratio);
            const nt = p0_res - hc * ratio;
            const nb_ex = hc + 1;
            var p_idx_ex = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(p_idx_ex);
            try mlx.check(mlx.mlx_slice(&p_idx_ex, p_idx7, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, nb_ex, QSA_IDX_DIM }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            const sc_ex_raw = try qsaScoreFused(q_idx_tr, p_idx_ex, s);
            defer _ = mlx.mlx_array_free(sc_ex_raw);
            // Zero-out completed block hc scores for nodes whose depth hasn't completed block hc.
            const sc_ex_h = try readHostF32(alloc, sc_ex_raw, s);
            defer alloc.free(sc_ex_h);
            for (0..@intCast(t_tree)) |w| {
                var depth_w: c_int = 1;
                var pw = parents_tree[w];
                while (pw >= 0) : (pw = parents_tree[@intCast(pw)]) depth_w += 1;
                if (nt + depth_w < ratio) sc_ex_h[w * @as(usize, @intCast(nb_ex)) + @as(usize, @intCast(hc))] = -1.0;
            }
            const sc_ex = mlx.mlx_array_new_data(sc_ex_h.ptr, &[_]c_int{ 1, t_tree, nb_ex }, 3, .float32);
            defer _ = mlx.mlx_array_free(sc_ex);
            const blk_ex = try qsaSelectTopBlocks(sc_ex, nb_ex * ratio - 1, t_tree, nb_ex, ratio, topk_t7, s);
            defer _ = mlx.mlx_array_free(blk_ex);
            const got_ex = try qsaGatherSdpaTreeExact(q_tr, hk_r, hv_r, nk_tr, nv_tr, blk_ex, anc_arr, p0_res, ratio, scale, nb_ex, s);
            defer _ = mlx.mlx_array_free(got_ex);

            const blk_ex_h = try readHostI32(alloc, blk_ex, s);
            defer alloc.free(blk_ex_h);
            const kb_ex: usize = @intCast(mlx.getShape(blk_ex)[2]);
            var path_k_r: [5]mlx.mlx_array = undefined;
            var path_v_r: [5]mlx.mlx_array = undefined;
            path_k_r[0] = hk_r;
            path_v_r[0] = hv_r;
            for (path8, 0..) |node_i, pi| {
                path_k_r[1 + pi] = mlx.mlx_array_new();
                path_v_r[1 + pi] = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_slice(&path_k_r[1 + pi], nk_tr, &[_]c_int{ 0, 0, node_i, 0 }, 4, &[_]c_int{ 1, hkv, node_i + 1, hd }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
                try mlx.check(mlx.mlx_slice(&path_v_r[1 + pi], nv_tr, &[_]c_int{ 0, 0, node_i, 0 }, 4, &[_]c_int{ 1, hkv, node_i + 1, hd }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
            }
            defer for (1..5) |pi| {
                _ = mlx.mlx_array_free(path_k_r[pi]);
                _ = mlx.mlx_array_free(path_v_r[pi]);
            };
            const vk_r = mlx.mlx_vector_array_new_data(&path_k_r, 5);
            defer _ = mlx.mlx_vector_array_free(vk_r);
            const vv_r = mlx.mlx_vector_array_new_data(&path_v_r, 5);
            defer _ = mlx.mlx_vector_array_free(vv_r);
            var cat_k_r = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cat_k_r);
            var cat_v_r = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cat_v_r);
            try mlx.check(mlx.mlx_concatenate_axis(&cat_k_r, vk_r, 2, s));
            try mlx.check(mlx.mlx_concatenate_axis(&cat_v_r, vv_r, 2, s));
            const cat_len_r: usize = @intCast(p0_res + 4);
            const mbuf_r = try alloc.alloc(bool, cat_len_r);
            defer alloc.free(mbuf_r);
            @memset(mbuf_r, false);
            for (blk_ex_h[8 * kb_ex ..][0..kb_ex]) |blk_id| {
                if (blk_id == QSA_SENTINEL) break;
                for (0..@intCast(ratio)) |rj| {
                    const tp: usize = @intCast(blk_id * ratio + @as(c_int, @intCast(rj)));
                    if (tp < cat_len_r) mbuf_r[tp] = true;
                }
            }
            const tail_lo_r: usize = @intCast(@divTrunc(cat_len_r, @as(usize, @intCast(ratio))) * @as(usize, @intCast(ratio)));
            for (tail_lo_r..cat_len_r) |tp| mbuf_r[tp] = true;
            const mask_r = mlx.mlx_array_new_data(mbuf_r.ptr, &[_]c_int{ 1, 1, 1, @intCast(cat_len_r) }, 4, .bool_);
            defer _ = mlx.mlx_array_free(mask_r);
            var got8_r = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(got8_r);
            try mlx.check(mlx.mlx_slice(&got8_r, got_ex, &[_]c_int{ 0, 0, 8, 0 }, 4, &[_]c_int{ 1, hq, 9, hd }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
            var ref8_r = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ref8_r);
            try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&ref8_r, q8, cat_k_r, cat_v_r, scale, "", mask_r, .{ .ctx = null }, false, s));
            try expectF32Close(alloc, got8_r, ref8_r, 1.5e-2, 2.0e-2, s);
        }
        std.debug.print("gpu-nax qsa tree parity (linear + T=12 tree): ok\n", .{});
    }

    // 8. qsaPrepIdxQ parity vs reference slice+rmsNorm+transpose+RoPE (linear on strided slice & non-linear tree positions).
    {
        const n_rows: c_int = 6;
        const j_full = try testRandBf16(&[_]c_int{ 1, n_rows, 768 }, 0x801, s);
        defer _ = mlx.mlx_array_free(j_full);
        const st3_q = [_]c_int{ 1, 1, 1 };
        var qk_view = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(qk_view);
        try mlx.check(mlx.mlx_slice(&qk_view, j_full, &[_]c_int{ 0, 0, 128 }, 3, &[_]c_int{ 1, n_rows, 768 }, 3, &st3_q, 3, s));
        const q_norm = try testRandBf16(&[_]c_int{QSA_IDX_DIM}, 0x802, s);
        defer _ = mlx.mlx_array_free(q_norm);

        const pos_vals = [_]i32{ 17000, 17001, 17001, 17002, 17002, 17003 };
        const pos_arr = mlx.mlx_array_new_data(&pos_vals, &[_]c_int{n_rows}, 1, .int32);
        defer _ = mlx.mlx_array_free(pos_arr);

        const got_prep = try qsaPrepIdxQ(qk_view, q_norm, pos_arr, n_rows, 64, 1000000.0, 1e-6, s);
        defer _ = mlx.mlx_array_free(got_prep);

        var q_sl = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_sl);
        try mlx.check(mlx.mlx_slice(&q_sl, qk_view, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, n_rows, 512 }, 3, &st3_q, 3, s));
        var q_4d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_4d);
        try mlx.check(mlx.mlx_reshape(&q_4d, q_sl, &[_]c_int{ 1, n_rows, QSA_IDX_HEADS, QSA_IDX_DIM }, 4, s));
        var q_normed = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_normed);
        try mlx.check(mlx.mlx_fast_rms_norm(&q_normed, q_4d, q_norm, 1e-6, s));
        var q_tr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_tr);
        try mlx.check(mlx.mlx_transpose_axes(&q_tr, q_normed, &[_]c_int{ 0, 2, 1, 3 }, 4, s));

        const rope_base = mlx.mlx_optional_float{ .value = 1000000.0, .has_value = true };
        const none_freqs = mlx.mlx_array{ .ctx = null };
        var row_refs: [6]mlx.mlx_array = @splat(.{ .ctx = null });
        defer for (&row_refs) |*rr| {
            if (rr.ctx != null) _ = mlx.mlx_array_free(rr.*);
        };
        const st4_q = [_]c_int{ 1, 1, 1, 1 };
        for (0..6) |r_idx| {
            const ri: c_int = @intCast(r_idx);
            var r_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(r_sl);
            try mlx.check(mlx.mlx_slice(&r_sl, q_tr, &[_]c_int{ 0, 0, ri, 0 }, 4, &[_]c_int{ 1, QSA_IDX_HEADS, ri + 1, QSA_IDX_DIM }, 4, &st4_q, 4, s));
            row_refs[r_idx] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_fast_rope(&row_refs[r_idx], r_sl, 64, false, rope_base, 1.0, pos_vals[r_idx], none_freqs, s));
        }
        const rvec = mlx.mlx_vector_array_new_data(&row_refs, 6);
        defer _ = mlx.mlx_vector_array_free(rvec);
        var ref_prep = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_prep);
        try mlx.check(mlx.mlx_concatenate_axis(&ref_prep, rvec, 2, s));
        try expectF32Close(alloc, got_prep, ref_prep, 2e-2, 2e-2, s);

        // Prefill qsaPrepIdxQOffset parity at S=65 (strided slice) and S=8192 vs 4-op MLX reference.
        for ([_]c_int{ 65, 8192 }) |n_pre| {
            const j_pre = try testRandBf16(&[_]c_int{ 1, n_pre, 768 }, @intCast(0x810 + n_pre), s);
            defer _ = mlx.mlx_array_free(j_pre);
            var qk_pre = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(qk_pre);
            try mlx.check(mlx.mlx_slice(&qk_pre, j_pre, &[_]c_int{ 0, 0, 128 }, 3, &[_]c_int{ 1, n_pre, 768 }, 3, &st3_q, 3, s));
            const off_pre: c_int = if (n_pre == 65) 17000 else 8192;
            const got_pre = try qsaPrepIdxQOffset(qk_pre, q_norm, off_pre, n_pre, 64, 1000000.0, 1e-6, s);
            defer _ = mlx.mlx_array_free(got_pre);
            const ref_pre = try prepIdxQMlxRef(qk_pre, q_norm, off_pre, n_pre, 64, 1000000.0, 1e-6, s);
            defer _ = mlx.mlx_array_free(ref_pre);
            const cos_pre = try cosineF32(alloc, got_pre, ref_pre, s);
            try std.testing.expect(cos_pre >= 0.9999);
            try expectF32Close(alloc, got_pre, ref_pre, 3e-2, 3e-2, s);
        }
        std.debug.print("gpu-nax qsaPrepIdxQ parity (tree + offset S=65/8192): ok\n", .{});
    }

    // 8b. prewarmQsaPrefill smoke check (prewarms K26, K12, K2 tg=128 & tg=512, K14+K22/K23/K24+quantRows).
    {
        const t_pw0 = qsaNowNs();
        prewarmQsaPrefill(s);
        const t_pw1 = qsaNowNs();
        const ms_pw = @as(f64, @floatFromInt(@max(1, t_pw1 - t_pw0))) / 1_000_000.0;
        std.debug.print("gpu-nax prewarmQsaPrefill: ok ({d:.2}ms)\n", .{ms_pw});
    }

    // 8c. Zero-copy chunked K12+K2 parity (S=600, nb=1024, topk=512, chunk=256, f16).
    {
        const s_chk: c_int = 600;
        const nb_chk: c_int = 1024;
        const q_idx_test = try testRandBf16(&[_]c_int{ 1, QSA_IDX_HEADS, s_chk, QSA_IDX_DIM }, 0x8F8, s);
        defer _ = mlx.mlx_array_free(q_idx_test);
        const pool_test = try testRandBf16(&[_]c_int{ 1, nb_chk, QSA_IDX_DIM }, 0x8F9, s);
        defer _ = mlx.mlx_array_free(pool_test);

        const got_chk = try qsaScoreAndSelectChunkedI8(q_idx_test, pool_test, 0, ratio, 512, 256, .float16, s);
        defer _ = mlx.mlx_array_free(got_chk);
        const sc_ref_chk = try qsaScoreFusedI8Causal(q_idx_test, pool_test, 0, ratio, .float16, s);
        defer _ = mlx.mlx_array_free(sc_ref_chk);
        const ref_chk = try qsaSelectTopBlocks(sc_ref_chk, 0, s_chk, nb_chk, ratio, 512, s);
        defer _ = mlx.mlx_array_free(ref_chk);

        const got_h = try readHostI32(alloc, got_chk, s);
        defer alloc.free(got_h);
        const ref_h = try readHostI32(alloc, ref_chk, s);
        defer alloc.free(ref_h);
        if (got_h.len != ref_h.len) return error.ParityShapeMismatch;
        var mismatches: usize = 0;
        for (got_h, ref_h) |gv, rv| {
            if (gv != rv) mismatches += 1;
        }
        if (mismatches != 0) {
            std.debug.print("gpu-nax qsaScoreAndSelectChunkedI8 FAIL S=600 nb=1024 mismatches={d}/{d}\n", .{ mismatches, got_h.len });
            return error.ParityTestFailed;
        }
        std.debug.print("gpu-nax qsaScoreAndSelectChunkedI8 parity (S=600, nb=1024, chunk=256, 0 mismatches): ok\n", .{});
    }

    // 9. Roofline timing comparison for S=8192, kv=8192/16384, kb=512: K20 (BF16 paired) vs K14 (INT8 single) vs K21v2 (INT8 paired),
    // plus K12v2 (f32/f16) and K2v2 (f32/f16) timings and K21v2 vs K14 parity (even & odd seq_len).
    // Also triggered by `TNX_QSA_BENCH=1` for isolated QSA-only benchmarking without full roofline sweeps.
    const run_qsa_bench = (std.c.getenv("QWEN4_ROOFLINE") != null) or (std.c.getenv("TNX_QSA_BENCH") != null);
    if (run_qsa_bench) {
        const s_b: c_int = 8192;
        const q_b = try testRandBf16(&[_]c_int{ 1, hq, s_b, hd }, 0x901, s);
        defer _ = mlx.mlx_array_free(q_b);
        const q_idx_b = try testRandBf16(&[_]c_int{ 1, QSA_IDX_HEADS, s_b, QSA_IDX_DIM }, 0x904, s);
        defer _ = mlx.mlx_array_free(q_idx_b);

        {
            const kv_b: c_int = 8192;
            const nb_b: c_int = @divTrunc(kv_b, ratio);
            const k_b = try testRandBf16(&[_]c_int{ 1, hkv, kv_b, hd }, 0x902, s);
            defer _ = mlx.mlx_array_free(k_b);
            const v_b = try testRandBf16(&[_]c_int{ 1, hkv, kv_b, hd }, 0x903, s);
            defer _ = mlx.mlx_array_free(v_b);
            const p_idx_b = try testRandBf16(&[_]c_int{ 1, nb_b, QSA_IDX_DIM }, 0x905, s);
            defer _ = mlx.mlx_array_free(p_idx_b);
            const sc_b = try qsaScoreFused(q_idx_b, p_idx_b, s);
            defer _ = mlx.mlx_array_free(sc_b);
            const sc_b_h = try qsaScoreFusedI8Causal(q_idx_b, p_idx_b, 0, ratio, .float16, s);
            defer _ = mlx.mlx_array_free(sc_b_h);
            const blk_b = try qsaSelectTopBlocks(sc_b, 0, s_b, nb_b, ratio, block_topk, s);
            defer _ = mlx.mlx_array_free(blk_b);
            const ev_b = mlx.mlx_vector_array_new_data(&.{ q_b, k_b, v_b, blk_b, sc_b, sc_b_h }, 6);
            defer _ = mlx.mlx_vector_array_free(ev_b);
            try mlx.check(mlx.mlx_eval(ev_b));

            const out_k14_b = try qsaGatherSdpaPrefillI8Impl(q_b, k_b, v_b, blk_b, 0, ratio, scale, false, s);
            defer _ = mlx.mlx_array_free(out_k14_b);
            const out_k14m4_b = try qsaGatherSdpaPrefillI8K14Mode(q_b, k_b, v_b, blk_b, 0, ratio, scale, 4, s);
            defer _ = mlx.mlx_array_free(out_k14m4_b);
            const cos_k14m4_b = try cosineF32(alloc, out_k14m4_b, out_k14_b, s);
            if (cos_k14m4_b < 0.9998) {
                std.debug.print("[qsa-prefill-bench] kv=8192 K14m4 vs K14 cos={d:.6} -> FAIL\n", .{cos_k14m4_b});
                return error.ParityTestFailed;
            }
            const out_k14m5_b = try qsaGatherSdpaPrefillI8K14Mode(q_b, k_b, v_b, blk_b, 0, ratio, scale, 5, s);
            defer _ = mlx.mlx_array_free(out_k14m5_b);
            const cos_k14m5_b = try cosineF32(alloc, out_k14m5_b, out_k14_b, s);
            if (cos_k14m5_b < 0.9998) {
                std.debug.print("[qsa-prefill-bench] kv=8192 K14m5 vs K14 cos={d:.6} -> FAIL\n", .{cos_k14m5_b});
                return error.ParityTestFailed;
            }
            const out_k14m3_b = try qsaGatherSdpaPrefillI8K14Mode(q_b, k_b, v_b, blk_b, 0, ratio, scale, 3, s);
            defer _ = mlx.mlx_array_free(out_k14m3_b);
            const out_k14m7_b = try qsaGatherSdpaPrefillI8K14Mode(q_b, k_b, v_b, blk_b, 0, ratio, scale, 7, s);
            defer _ = mlx.mlx_array_free(out_k14m7_b);
            const cos_k14m7_b = try cosineF32(alloc, out_k14m7_b, out_k14m3_b, s);
            if (cos_k14m7_b < 0.9998) {
                std.debug.print("[qsa-prefill-bench] kv=8192 K14m7 vs K14m3 cos={d:.6} -> FAIL\n", .{cos_k14m7_b});
                return error.ParityTestFailed;
            }
            const out_k14m8_b = try qsaGatherSdpaPrefillI8K14Mode(q_b, k_b, v_b, blk_b, 0, ratio, scale, 8, s);
            defer _ = mlx.mlx_array_free(out_k14m8_b);
            const cos_k14m8_b = try cosineF32(alloc, out_k14m8_b, out_k14m3_b, s);
            if (cos_k14m8_b < 0.9995) {
                std.debug.print("[qsa-prefill-bench] kv=8192 K14m8 vs K14m3 cos={d:.6} -> FAIL\n", .{cos_k14m8_b});
                return error.ParityTestFailed;
            }
            const out_k21_b = try qsaGatherSdpaPrefillI8Impl(q_b, k_b, v_b, blk_b, 0, ratio, scale, true, s);
            defer _ = mlx.mlx_array_free(out_k21_b);
            const cos_b = try cosineF32(alloc, out_k21_b, out_k14_b, s);
            if (cos_b < 0.9998) {
                std.debug.print("[qsa-prefill-bench] kv=8192 K21v2 vs K14 cos={d:.6} -> FAIL\n", .{cos_b});
                return error.ParityTestFailed;
            }

            const out_k21_m7_b = try qsaGatherSdpaPrefillI8K21Mode(q_b, k_b, v_b, blk_b, 0, ratio, scale, true, 7, s);
            defer _ = mlx.mlx_array_free(out_k21_m7_b);
            const cos_m7_b = try cosineF32(alloc, out_k21_m7_b, out_k14_b, s);
            if (cos_m7_b < 0.9998) {
                std.debug.print("[qsa-prefill-bench] kv=8192 K21m7 vs K14 cos={d:.6} -> FAIL\n", .{cos_m7_b});
                return error.ParityTestFailed;
            }

            const out_k21_m10_b = try qsaGatherSdpaPrefillI8K21Mode(q_b, k_b, v_b, blk_b, 0, ratio, scale, true, 10, s);
            defer _ = mlx.mlx_array_free(out_k21_m10_b);
            const cos_m10_b = try cosineF32(alloc, out_k21_m10_b, out_k14_b, s);
            if (cos_m10_b < 0.9998) {
                std.debug.print("[qsa-prefill-bench] kv=8192 K21m10 vs K14 cos={d:.6} -> FAIL\n", .{cos_m10_b});
                return error.ParityTestFailed;
            }
            const blk_b_fast32 = try qsaSelectTopBlocksImpl(sc_b, 0, s_b, nb_b, ratio, block_topk, true, s);
            defer _ = mlx.mlx_array_free(blk_b_fast32);
            try expectF32Close(alloc, blk_b_fast32, blk_b, 0.0, 0.0, s);
            const blk_b_base16 = try qsaSelectTopBlocksImpl(sc_b_h, 0, s_b, nb_b, ratio, block_topk, false, s);
            defer _ = mlx.mlx_array_free(blk_b_base16);
            const blk_b_fast16 = try qsaSelectTopBlocksImpl(sc_b_h, 0, s_b, nb_b, ratio, block_topk, true, s);
            defer _ = mlx.mlx_array_free(blk_b_fast16);
            try expectF32Close(alloc, blk_b_fast16, blk_b_base16, 0.0, 0.0, s);

            const ms_k20 = try benchPrefillKernel(false, true, q_b, k_b, v_b, blk_b, 0, ratio, scale, s);
            const ms_k14 = try benchPrefillKernel(true, false, q_b, k_b, v_b, blk_b, 0, ratio, scale, s);
            const ms_k14_m3 = try benchPrefillKernelK14Mode(3, q_b, k_b, v_b, blk_b, 0, ratio, scale, s);
            const ms_k14_m4 = try benchPrefillKernelK14Mode(4, q_b, k_b, v_b, blk_b, 0, ratio, scale, s);
            const ms_k14_m5 = try benchPrefillKernelK14Mode(5, q_b, k_b, v_b, blk_b, 0, ratio, scale, s);
            const ms_k14_m7 = try benchPrefillKernelK14Mode(7, q_b, k_b, v_b, blk_b, 0, ratio, scale, s);
            const ms_k14_m8 = try benchPrefillKernelK14Mode(8, q_b, k_b, v_b, blk_b, 0, ratio, scale, s);
            const ms_k21 = try benchPrefillKernel(true, true, q_b, k_b, v_b, blk_b, 0, ratio, scale, s);
            const ms_k21_m7 = try benchPrefillKernelMode(true, true, 7, q_b, k_b, v_b, blk_b, 0, ratio, scale, s);
            const ms_k21_m10 = try benchPrefillKernelMode(true, true, 10, q_b, k_b, v_b, blk_b, 0, ratio, scale, s);
            const ms_k12_f32 = try benchScoreI8Kernel(q_idx_b, p_idx_b, 0, ratio, .float32, s);
            const ms_k12_f16 = try benchScoreI8Kernel(q_idx_b, p_idx_b, 0, ratio, .float16, s);
            const ms_k2_f32 = try benchSelectKernelMode(sc_b, 0, s_b, nb_b, ratio, block_topk, false, s);
            const ms_k2_f16 = try benchSelectKernelMode(sc_b_h, 0, s_b, nb_b, ratio, block_topk, false, s);
            const ms_k2_fast_f32 = try benchSelectKernelMode(sc_b, 0, s_b, nb_b, ratio, block_topk, true, s);
            const ms_k2_fast_f16 = try benchSelectKernelMode(sc_b_h, 0, s_b, nb_b, ratio, block_topk, true, s);

            const out_k27_b = (try denseCausalSdpaPrefillI8WithMode(q_b, k_b, v_b, 0, scale, false, null, 0, s)) orelse return error.ParityTestFailed;
            defer _ = mlx.mlx_array_free(out_k27_b);
            const out_k27m3_b = (try denseCausalSdpaPrefillI8WithMode(q_b, k_b, v_b, 0, scale, false, null, 3, s)) orelse return error.ParityTestFailed;
            defer _ = mlx.mlx_array_free(out_k27m3_b);
            const out_k27v2_4_b = (try denseCausalSdpaPrefillI8WithMode(q_b, k_b, v_b, 0, scale, true, 4, null, s)) orelse return error.ParityTestFailed;
            defer _ = mlx.mlx_array_free(out_k27v2_4_b);
            const out_k27v2_8_b = (try denseCausalSdpaPrefillI8WithMode(q_b, k_b, v_b, 0, scale, true, 8, null, s)) orelse return error.ParityTestFailed;
            defer _ = mlx.mlx_array_free(out_k27v2_8_b);
            var ref_k27_b = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ref_k27_b);
            const none_mask_b = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(none_mask_b);
            try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&ref_k27_b, q_b, k_b, v_b, scale, "causal", none_mask_b, .{ .ctx = null }, false, s));
            const cos_k27_b = try cosineF32(alloc, out_k27_b, ref_k27_b, s);
            const cos_k27m3_b = try cosineF32(alloc, out_k27m3_b, ref_k27_b, s);
            const cos_k27m3_vs_0_b = try cosineF32(alloc, out_k27m3_b, out_k27_b, s);
            const cos_k27v2_4_b = try cosineF32(alloc, out_k27v2_4_b, ref_k27_b, s);
            const cos_k27v2_8_b = try cosineF32(alloc, out_k27v2_8_b, ref_k27_b, s);
            if (cos_k27_b < 0.998 or cos_k27m3_b < 0.998 or cos_k27m3_vs_0_b < 0.999 or cos_k27v2_4_b < 0.998 or cos_k27v2_8_b < 0.998) {
                std.debug.print("[qsa-prefill-bench] kv=8192 K27/m3/v2 cos FAIL k27={d:.6} m3={d:.6} m3_vs_0={d:.6} v2_4={d:.6} v2_8={d:.6}\n", .{ cos_k27_b, cos_k27m3_b, cos_k27m3_vs_0_b, cos_k27v2_4_b, cos_k27v2_8_b });
                return error.ParityTestFailed;
            }
            const ms_k27 = try benchDenseCausalI8KernelMode(q_b, k_b, v_b, 0, scale, false, null, 0, s);
            const ms_k27_m3 = try benchDenseCausalI8KernelMode(q_b, k_b, v_b, 0, scale, false, null, 3, s);
            const ms_k27v2_4 = try benchDenseCausalI8KernelMode(q_b, k_b, v_b, 0, scale, true, 4, null, s);
            const ms_k27v2_8 = try benchDenseCausalI8KernelMode(q_b, k_b, v_b, 0, scale, true, 8, null, s);

            // Bench K26 vs K26_QUANT_Q vs K26_QUANT_Q_FAST at S=8192.
            var ms_k26: f64 = 0.0;
            var ms_k26_q: f64 = 0.0;
            var ms_k26_qf: f64 = 0.0;
            var cos_k26_qf_b: f64 = 0.0;
            {
                const qp_b = try testRandBf16(&[_]c_int{ 1, s_b, hq * 512 }, 0x931, s);
                defer _ = mlx.mlx_array_free(qp_b);
                const kp_b = try testRandBf16(&[_]c_int{ 1, s_b, hkv * hd }, 0x932, s);
                defer _ = mlx.mlx_array_free(kp_b);
                const vp_b = try testRandBf16(&[_]c_int{ 1, s_b, hkv * hd }, 0x933, s);
                defer _ = mlx.mlx_array_free(vp_b);
                const qw_b = try testRandBf16(&[_]c_int{hd}, 0x934, s);
                defer _ = mlx.mlx_array_free(qw_b);
                const kw_b = try testRandBf16(&[_]c_int{hd}, 0x935, s);
                defer _ = mlx.mlx_array_free(kw_b);

                var w0 = (try attnPrefillQkvPrep(qp_b, kp_b, vp_b, qw_b, kw_b, hq, hkv, s_b, 0, 64, 10000000.0, 1e-6, s)).?;
                defer w0.deinit();
                const ev_w0 = mlx.mlx_vector_array_new_data(&.{ w0.q_rope, w0.k_rope, w0.v_t }, 3);
                defer _ = mlx.mlx_vector_array_free(ev_w0);
                try mlx.check(mlx.mlx_eval(ev_w0));

                var w1 = (try attnPrefillQkvPrepQuantMode(qp_b, kp_b, vp_b, qw_b, kw_b, hq, hkv, s_b, 0, 64, 10000000.0, 1e-6, false, s)).?;
                defer w1.deinit();
                const ev_w1 = mlx.mlx_vector_array_new_data(&.{ w1.q_q, w1.q_s, w1.k_rope, w1.v_t }, 4);
                defer _ = mlx.mlx_vector_array_free(ev_w1);
                try mlx.check(mlx.mlx_eval(ev_w1));

                var w2 = (try attnPrefillQkvPrepQuantMode(qp_b, kp_b, vp_b, qw_b, kw_b, hq, hkv, s_b, 0, 64, 10000000.0, 1e-6, true, s)).?;
                defer w2.deinit();
                const ev_w2 = mlx.mlx_vector_array_new_data(&.{ w2.q_q, w2.q_s, w2.k_rope, w2.v_t }, 4);
                defer _ = mlx.mlx_vector_array_free(ev_w2);
                try mlx.check(mlx.mlx_eval(ev_w2));

                var q1_f = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(q1_f);
                var q2_f = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(q2_f);
                try mlx.check(mlx.mlx_astype(&q1_f, w1.q_q, .float32, s));
                try mlx.check(mlx.mlx_astype(&q2_f, w2.q_q, .float32, s));
                cos_k26_qf_b = try cosineF32(alloc, q2_f, q1_f, s);

                const n_it_k26: usize = 3;
                const t26_0 = qsaNowNs();
                for (0..n_it_k26) |_| {
                    var o26 = (try attnPrefillQkvPrep(qp_b, kp_b, vp_b, qw_b, kw_b, hq, hkv, s_b, 0, 64, 10000000.0, 1e-6, s)).?;
                    defer o26.deinit();
                    const ev26 = mlx.mlx_vector_array_new_data(&.{ o26.q_rope, o26.k_rope, o26.v_t }, 3);
                    defer _ = mlx.mlx_vector_array_free(ev26);
                    try mlx.check(mlx.mlx_eval(ev26));
                }
                const t26_1 = qsaNowNs();
                ms_k26 = (@as(f64, @floatFromInt(@max(1, t26_1 - t26_0))) / 1_000_000.0) / @as(f64, @floatFromInt(n_it_k26));

                const t26q_0 = qsaNowNs();
                for (0..n_it_k26) |_| {
                    var o26q = (try attnPrefillQkvPrepQuantMode(qp_b, kp_b, vp_b, qw_b, kw_b, hq, hkv, s_b, 0, 64, 10000000.0, 1e-6, false, s)).?;
                    defer o26q.deinit();
                    const ev26q = mlx.mlx_vector_array_new_data(&.{ o26q.q_q, o26q.q_s, o26q.k_rope, o26q.v_t }, 4);
                    defer _ = mlx.mlx_vector_array_free(ev26q);
                    try mlx.check(mlx.mlx_eval(ev26q));
                }
                const t26q_1 = qsaNowNs();
                ms_k26_q = (@as(f64, @floatFromInt(@max(1, t26q_1 - t26q_0))) / 1_000_000.0) / @as(f64, @floatFromInt(n_it_k26));

                const t26qf_0 = qsaNowNs();
                for (0..n_it_k26) |_| {
                    var o26qf = (try attnPrefillQkvPrepQuantMode(qp_b, kp_b, vp_b, qw_b, kw_b, hq, hkv, s_b, 0, 64, 10000000.0, 1e-6, true, s)).?;
                    defer o26qf.deinit();
                    const ev26qf = mlx.mlx_vector_array_new_data(&.{ o26qf.q_q, o26qf.q_s, o26qf.k_rope, o26qf.v_t }, 4);
                    defer _ = mlx.mlx_vector_array_free(ev26qf);
                    try mlx.check(mlx.mlx_eval(ev26qf));
                }
                const t26qf_1 = qsaNowNs();
                ms_k26_qf = (@as(f64, @floatFromInt(@max(1, t26qf_1 - t26qf_0))) / 1_000_000.0) / @as(f64, @floatFromInt(n_it_k26));
            }

            var ms_k19_b: f64 = 0.0;
            var ms_k19_mlx: f64 = 0.0;
            {
                const j19_b = try testRandBf16(&[_]c_int{ 1, s_b, 768 }, 0x941, s);
                defer _ = mlx.mlx_array_free(j19_b);
                var qk19_b = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(qk19_b);
                try mlx.check(mlx.mlx_slice(&qk19_b, j19_b, &[_]c_int{ 0, 0, 128 }, 3, &[_]c_int{ 1, s_b, 768 }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
                const qn19_b = try testRandBf16(&[_]c_int{QSA_IDX_DIM}, 0x942, s);
                defer _ = mlx.mlx_array_free(qn19_b);
                ms_k19_b = try benchPrepIdxQ(true, qk19_b, qn19_b, 8192, s_b, 64, 10000000.0, 1e-6, s);
                ms_k19_mlx = try benchPrepIdxQ(false, qk19_b, qn19_b, 8192, s_b, 64, 10000000.0, 1e-6, s);
            }

            std.debug.print(
                "[qsa-prefill-bench] S={d} kv={d} kb={d}: K20(bf16_paired)={d:.2}ms K14(i8_single)={d:.2}ms K14m3={d:.2}ms K14m4(smem)={d:.2}ms cos={d:.6} K14m5(k64)={d:.2}ms cos={d:.6} K14m7={d:.2}ms cos={d:.6} K14m8={d:.2}ms cos={d:.6} K21v2(i8_paired)={d:.2}ms cos={d:.6} K21m7(smem)={d:.2}ms cos={d:.6} K21m10(bn64)={d:.2}ms cos={d:.6}",
                .{ s_b, kv_b, block_topk, ms_k20, ms_k14, ms_k14_m3, ms_k14_m4, cos_k14m4_b, ms_k14_m5, cos_k14m5_b, ms_k14_m7, cos_k14m7_b, ms_k14_m8, cos_k14m8_b, ms_k21, cos_b, ms_k21_m7, cos_m7_b, ms_k21_m10, cos_m10_b },
            );
            std.debug.print(
                " | K27={d:.2}ms cos={d:.6} K27m3={d:.2}ms cos={d:.6} K27v2(nsg4={d:.2}ms cos={d:.6},nsg8={d:.2}ms cos={d:.6}) | K26={d:.2}ms K26_QUANT_Q={d:.2}ms K26_FAST={d:.2}ms (cos={d:.6}) | K19={d:.2}ms vs mlx_4op={d:.2}ms | K12v2(f32={d:.2}ms,f16={d:.2}ms) K2v2(f32={d:.2}ms,f16={d:.2}ms) K2fast(f32={d:.2}ms,f16={d:.2}ms)\n",
                .{ ms_k27, cos_k27_b, ms_k27_m3, cos_k27m3_b, ms_k27v2_4, cos_k27v2_4_b, ms_k27v2_8, cos_k27v2_8_b, ms_k26, ms_k26_q, ms_k26_qf, cos_k26_qf_b, ms_k19_b, ms_k19_mlx, ms_k12_f32, ms_k12_f16, ms_k2_f32, ms_k2_f16, ms_k2_fast_f32, ms_k2_fast_f16 },
            );
        }

        {
            const kv_b2: c_int = 16384;
            const offset_b2: c_int = kv_b2 - s_b;
            const nb_b2: c_int = @divTrunc(kv_b2, ratio);
            const k_b2 = try testRandBf16(&[_]c_int{ 1, hkv, kv_b2, hd }, 0x912, s);
            defer _ = mlx.mlx_array_free(k_b2);
            const v_b2 = try testRandBf16(&[_]c_int{ 1, hkv, kv_b2, hd }, 0x913, s);
            defer _ = mlx.mlx_array_free(v_b2);
            const p_idx_b2 = try testRandBf16(&[_]c_int{ 1, nb_b2, QSA_IDX_DIM }, 0x915, s);
            defer _ = mlx.mlx_array_free(p_idx_b2);
            const sc_b2 = try qsaScoreFused(q_idx_b, p_idx_b2, s);
            defer _ = mlx.mlx_array_free(sc_b2);
            const sc_b2_h = try qsaScoreFusedI8Causal(q_idx_b, p_idx_b2, offset_b2, ratio, .float16, s);
            defer _ = mlx.mlx_array_free(sc_b2_h);
            const blk_b2 = try qsaSelectTopBlocks(sc_b2, offset_b2, s_b, nb_b2, ratio, block_topk, s);
            defer _ = mlx.mlx_array_free(blk_b2);
            const ev_b2 = mlx.mlx_vector_array_new_data(&.{ q_b, k_b2, v_b2, blk_b2, sc_b2, sc_b2_h }, 6);
            defer _ = mlx.mlx_vector_array_free(ev_b2);
            try mlx.check(mlx.mlx_eval(ev_b2));

            const out_k14_16k = try qsaGatherSdpaPrefillI8Impl(q_b, k_b2, v_b2, blk_b2, offset_b2, ratio, scale, false, s);
            defer _ = mlx.mlx_array_free(out_k14_16k);
            const out_k21_16k = try qsaGatherSdpaPrefillI8Impl(q_b, k_b2, v_b2, blk_b2, offset_b2, ratio, scale, true, s);
            defer _ = mlx.mlx_array_free(out_k21_16k);
            const cos_b2 = try cosineF32(alloc, out_k21_16k, out_k14_16k, s);
            if (cos_b2 < 0.9998) {
                std.debug.print("[qsa-prefill-bench] kv=16384 K21v2 vs K14 cos={d:.6} -> FAIL\n", .{cos_b2});
                return error.ParityTestFailed;
            }

            // Odd-S parity check at kv=16384 (S=8191).
            const s_odd_b2: c_int = s_b - 1;
            const st3_b = [_]c_int{ 1, 1, 1 };
            const st4_b = [_]c_int{ 1, 1, 1, 1 };
            var q_odd_b2 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_odd_b2);
            try mlx.check(mlx.mlx_slice(&q_odd_b2, q_b, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, hq, s_odd_b2, hd }, 4, &st4_b, 4, s));
            var blk_odd_b2 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(blk_odd_b2);
            try mlx.check(mlx.mlx_slice(&blk_odd_b2, blk_b2, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, s_odd_b2, block_topk }, 3, &st3_b, 3, s));
            const out_k14_odd_b2 = try qsaGatherSdpaPrefillI8Impl(q_odd_b2, k_b2, v_b2, blk_odd_b2, offset_b2, ratio, scale, false, s);
            defer _ = mlx.mlx_array_free(out_k14_odd_b2);
            const out_k21_odd_b2 = try qsaGatherSdpaPrefillI8Impl(q_odd_b2, k_b2, v_b2, blk_odd_b2, offset_b2, ratio, scale, true, s);
            defer _ = mlx.mlx_array_free(out_k21_odd_b2);
            const cos_b2_odd = try cosineF32(alloc, out_k21_odd_b2, out_k14_odd_b2, s);
            if (cos_b2_odd < 0.9998) {
                std.debug.print("[qsa-prefill-bench] kv=16384 odd-S K21v2 vs K14 cos={d:.6} -> FAIL\n", .{cos_b2_odd});
                return error.ParityTestFailed;
            }

            const ms_k14_16k = try benchPrefillKernel(true, false, q_b, k_b2, v_b2, blk_b2, offset_b2, ratio, scale, s);
            const ms_k14m3_rand = try benchPrefillKernelK14Mode(3, q_b, k_b2, v_b2, blk_b2, offset_b2, ratio, scale, s);
            const ms_k14m4_rand = try benchPrefillKernelK14Mode(4, q_b, k_b2, v_b2, blk_b2, offset_b2, ratio, scale, s);
            const ms_k14m5_rand = try benchPrefillKernelK14Mode(5, q_b, k_b2, v_b2, blk_b2, offset_b2, ratio, scale, s);
            const ms_k14m6_nsg2_rand = try benchPrefillKernelK14ModeNsg(6, 2, q_b, k_b2, v_b2, blk_b2, offset_b2, ratio, scale, s);
            const ms_k14m6_nsg1_rand = try benchPrefillKernelK14ModeNsg(6, 1, q_b, k_b2, v_b2, blk_b2, offset_b2, ratio, scale, s);
            const ms_k14m7_rand = try benchPrefillKernelK14Mode(7, q_b, k_b2, v_b2, blk_b2, offset_b2, ratio, scale, s);
            const ms_k14m8_rand = try benchPrefillKernelK14Mode(8, q_b, k_b2, v_b2, blk_b2, offset_b2, ratio, scale, s);
            const ms_k14m9_rand = try benchPrefillKernelK14Mode(9, q_b, k_b2, v_b2, blk_b2, offset_b2, ratio, scale, s);
            const ms_k14m10_rand = try benchPrefillKernelK14Mode(10, q_b, k_b2, v_b2, blk_b2, offset_b2, ratio, scale, s);
            const ms_k27_16k = try benchDenseCausalI8KernelMode(q_b, k_b2, v_b2, offset_b2, scale, false, null, 0, s);
            const ms_k27m3_16k = try benchDenseCausalI8KernelMode(q_b, k_b2, v_b2, offset_b2, scale, false, null, 3, s);
            const ms_k21_16k = try benchPrefillKernel(true, true, q_b, k_b2, v_b2, blk_b2, offset_b2, ratio, scale, s);
            const ms_def_rand = try benchPrefillKernel(true, null, q_b, k_b2, v_b2, blk_b2, offset_b2, ratio, scale, s);
            const ms_m7_rand = try benchPrefillKernelMode(true, null, 7, q_b, k_b2, v_b2, blk_b2, offset_b2, ratio, scale, s);
            const ms_m10_rand = try benchPrefillKernelMode(true, null, 10, q_b, k_b2, v_b2, blk_b2, offset_b2, ratio, scale, s);
            const ms_k28_rand = try benchPrefillKernelK28(q_b, k_b2, v_b2, blk_b2, offset_b2, ratio, scale, s);
            const blk_c75 = try makeCorrelatedBlocks(alloc, s_b, offset_b2, nb_b2, ratio, block_topk, 384, 0x75);
            defer _ = mlx.mlx_array_free(blk_c75);
            const blk_c95 = try makeCorrelatedBlocks(alloc, s_b, offset_b2, nb_b2, ratio, block_topk, 486, 0x95);
            defer _ = mlx.mlx_array_free(blk_c95);
            const out_def_rand = try qsaGatherSdpaPrefillI8Impl(q_b, k_b2, v_b2, blk_b2, offset_b2, ratio, scale, null, s);
            defer _ = mlx.mlx_array_free(out_def_rand);
            const cos_def_rand = try cosineF32(alloc, out_def_rand, out_k14_16k, s);
            const out_k14m4_rand = try qsaGatherSdpaPrefillI8K14Mode(q_b, k_b2, v_b2, blk_b2, offset_b2, ratio, scale, 4, s);
            defer _ = mlx.mlx_array_free(out_k14m4_rand);
            const cos_k14m4_rand = try cosineF32(alloc, out_k14m4_rand, out_k14_16k, s);
            const out_k14m5_rand = try qsaGatherSdpaPrefillI8K14Mode(q_b, k_b2, v_b2, blk_b2, offset_b2, ratio, scale, 5, s);
            defer _ = mlx.mlx_array_free(out_k14m5_rand);
            const cos_k14m5_rand = try cosineF32(alloc, out_k14m5_rand, out_k14_16k, s);
            const out_k14m3_rand = try qsaGatherSdpaPrefillI8K14Mode(q_b, k_b2, v_b2, blk_b2, offset_b2, ratio, scale, 3, s);
            defer _ = mlx.mlx_array_free(out_k14m3_rand);
            const out_k14m7_rand = try qsaGatherSdpaPrefillI8K14Mode(q_b, k_b2, v_b2, blk_b2, offset_b2, ratio, scale, 7, s);
            defer _ = mlx.mlx_array_free(out_k14m7_rand);
            const cos_k14m7_rand = try cosineF32(alloc, out_k14m7_rand, out_k14m3_rand, s);
            const out_k14m8_rand = try qsaGatherSdpaPrefillI8K14Mode(q_b, k_b2, v_b2, blk_b2, offset_b2, ratio, scale, 8, s);
            defer _ = mlx.mlx_array_free(out_k14m8_rand);
            const cos_k14m8_rand = try cosineF32(alloc, out_k14m8_rand, out_k14m3_rand, s);
            const out_k14m9_rand = try qsaGatherSdpaPrefillI8K14Mode(q_b, k_b2, v_b2, blk_b2, offset_b2, ratio, scale, 9, s);
            defer _ = mlx.mlx_array_free(out_k14m9_rand);
            const cos_k14m9_rand = try cosineF32(alloc, out_k14m9_rand, out_k14m3_rand, s);
            const out_k14m10_rand = try qsaGatherSdpaPrefillI8K14Mode(q_b, k_b2, v_b2, blk_b2, offset_b2, ratio, scale, 10, s);
            defer _ = mlx.mlx_array_free(out_k14m10_rand);
            const cos_k14m10_rand = try cosineF32(alloc, out_k14m10_rand, out_k14m3_rand, s);
            const out_m7_rand = try qsaGatherSdpaPrefillI8K21Mode(q_b, k_b2, v_b2, blk_b2, offset_b2, ratio, scale, null, 7, s);
            defer _ = mlx.mlx_array_free(out_m7_rand);
            const cos_m7_rand = try cosineF32(alloc, out_m7_rand, out_k14_16k, s);
            const out_m10_rand = try qsaGatherSdpaPrefillI8K21Mode(q_b, k_b2, v_b2, blk_b2, offset_b2, ratio, scale, null, 10, s);
            defer _ = mlx.mlx_array_free(out_m10_rand);
            const cos_m10_rand = try cosineF32(alloc, out_m10_rand, out_k14_16k, s);
            const out_k28_rand = try qsaGatherSdpaPrefillI8K28(q_b, k_b2, v_b2, blk_b2, offset_b2, ratio, scale, s);
            defer _ = mlx.mlx_array_free(out_k28_rand);
            const cos_k28_rand = try cosineF32(alloc, out_k28_rand, out_k14_16k, s);
            const out_k28_odd_b2 = try qsaGatherSdpaPrefillI8K28(q_odd_b2, k_b2, v_b2, blk_odd_b2, offset_b2, ratio, scale, s);
            defer _ = mlx.mlx_array_free(out_k28_odd_b2);
            const cos_k28_odd = try cosineF32(alloc, out_k28_odd_b2, out_k14_odd_b2, s);
            const out_k14_c75 = try qsaGatherSdpaPrefillI8Impl(q_b, k_b2, v_b2, blk_c75, offset_b2, ratio, scale, false, s);
            defer _ = mlx.mlx_array_free(out_k14_c75);
            const out_def_c75 = try qsaGatherSdpaPrefillI8Impl(q_b, k_b2, v_b2, blk_c75, offset_b2, ratio, scale, null, s);
            defer _ = mlx.mlx_array_free(out_def_c75);
            const cos_def_c75 = try cosineF32(alloc, out_def_c75, out_k14_c75, s);
            const out_k14m4_c75 = try qsaGatherSdpaPrefillI8K14Mode(q_b, k_b2, v_b2, blk_c75, offset_b2, ratio, scale, 4, s);
            defer _ = mlx.mlx_array_free(out_k14m4_c75);
            const cos_k14m4_c75 = try cosineF32(alloc, out_k14m4_c75, out_k14_c75, s);
            const out_k14m5_c75 = try qsaGatherSdpaPrefillI8K14Mode(q_b, k_b2, v_b2, blk_c75, offset_b2, ratio, scale, 5, s);
            defer _ = mlx.mlx_array_free(out_k14m5_c75);
            const cos_k14m5_c75 = try cosineF32(alloc, out_k14m5_c75, out_k14_c75, s);
            const out_k14m3_c75 = try qsaGatherSdpaPrefillI8K14Mode(q_b, k_b2, v_b2, blk_c75, offset_b2, ratio, scale, 3, s);
            defer _ = mlx.mlx_array_free(out_k14m3_c75);
            const out_k14m7_c75 = try qsaGatherSdpaPrefillI8K14Mode(q_b, k_b2, v_b2, blk_c75, offset_b2, ratio, scale, 7, s);
            defer _ = mlx.mlx_array_free(out_k14m7_c75);
            const cos_k14m7_c75 = try cosineF32(alloc, out_k14m7_c75, out_k14m3_c75, s);
            const out_k14m8_c75 = try qsaGatherSdpaPrefillI8K14Mode(q_b, k_b2, v_b2, blk_c75, offset_b2, ratio, scale, 8, s);
            defer _ = mlx.mlx_array_free(out_k14m8_c75);
            const cos_k14m8_c75 = try cosineF32(alloc, out_k14m8_c75, out_k14m3_c75, s);
            const out_k14m9_c75 = try qsaGatherSdpaPrefillI8K14Mode(q_b, k_b2, v_b2, blk_c75, offset_b2, ratio, scale, 9, s);
            defer _ = mlx.mlx_array_free(out_k14m9_c75);
            const cos_k14m9_c75 = try cosineF32(alloc, out_k14m9_c75, out_k14m3_c75, s);
            const out_k14m10_c75 = try qsaGatherSdpaPrefillI8K14Mode(q_b, k_b2, v_b2, blk_c75, offset_b2, ratio, scale, 10, s);
            defer _ = mlx.mlx_array_free(out_k14m10_c75);
            const cos_k14m10_c75 = try cosineF32(alloc, out_k14m10_c75, out_k14m3_c75, s);
            const out_m7_c75 = try qsaGatherSdpaPrefillI8K21Mode(q_b, k_b2, v_b2, blk_c75, offset_b2, ratio, scale, null, 7, s);
            defer _ = mlx.mlx_array_free(out_m7_c75);
            const cos_m7_c75 = try cosineF32(alloc, out_m7_c75, out_k14_c75, s);
            const out_m10_c75 = try qsaGatherSdpaPrefillI8K21Mode(q_b, k_b2, v_b2, blk_c75, offset_b2, ratio, scale, null, 10, s);
            defer _ = mlx.mlx_array_free(out_m10_c75);
            const cos_m10_c75 = try cosineF32(alloc, out_m10_c75, out_k14_c75, s);
            const out_k28_c75 = try qsaGatherSdpaPrefillI8K28(q_b, k_b2, v_b2, blk_c75, offset_b2, ratio, scale, s);
            defer _ = mlx.mlx_array_free(out_k28_c75);
            const cos_k28_c75 = try cosineF32(alloc, out_k28_c75, out_k14_c75, s);
            const out_k14_c95 = try qsaGatherSdpaPrefillI8Impl(q_b, k_b2, v_b2, blk_c95, offset_b2, ratio, scale, false, s);
            defer _ = mlx.mlx_array_free(out_k14_c95);
            const out_def_c95 = try qsaGatherSdpaPrefillI8Impl(q_b, k_b2, v_b2, blk_c95, offset_b2, ratio, scale, null, s);
            defer _ = mlx.mlx_array_free(out_def_c95);
            const cos_def_c95 = try cosineF32(alloc, out_def_c95, out_k14_c95, s);
            const out_k14m4_c95 = try qsaGatherSdpaPrefillI8K14Mode(q_b, k_b2, v_b2, blk_c95, offset_b2, ratio, scale, 4, s);
            defer _ = mlx.mlx_array_free(out_k14m4_c95);
            const cos_k14m4_c95 = try cosineF32(alloc, out_k14m4_c95, out_k14_c95, s);
            const out_k14m5_c95 = try qsaGatherSdpaPrefillI8K14Mode(q_b, k_b2, v_b2, blk_c95, offset_b2, ratio, scale, 5, s);
            defer _ = mlx.mlx_array_free(out_k14m5_c95);
            const cos_k14m5_c95 = try cosineF32(alloc, out_k14m5_c95, out_k14_c95, s);
            const out_k14m3_c95 = try qsaGatherSdpaPrefillI8K14Mode(q_b, k_b2, v_b2, blk_c95, offset_b2, ratio, scale, 3, s);
            defer _ = mlx.mlx_array_free(out_k14m3_c95);
            const out_k14m7_c95 = try qsaGatherSdpaPrefillI8K14Mode(q_b, k_b2, v_b2, blk_c95, offset_b2, ratio, scale, 7, s);
            defer _ = mlx.mlx_array_free(out_k14m7_c95);
            const cos_k14m7_c95 = try cosineF32(alloc, out_k14m7_c95, out_k14m3_c95, s);
            const out_k14m8_c95 = try qsaGatherSdpaPrefillI8K14Mode(q_b, k_b2, v_b2, blk_c95, offset_b2, ratio, scale, 8, s);
            defer _ = mlx.mlx_array_free(out_k14m8_c95);
            const cos_k14m8_c95 = try cosineF32(alloc, out_k14m8_c95, out_k14m3_c95, s);
            const out_k14m9_c95 = try qsaGatherSdpaPrefillI8K14Mode(q_b, k_b2, v_b2, blk_c95, offset_b2, ratio, scale, 9, s);
            defer _ = mlx.mlx_array_free(out_k14m9_c95);
            const cos_k14m9_c95 = try cosineF32(alloc, out_k14m9_c95, out_k14m3_c95, s);
            const out_k14m10_c95 = try qsaGatherSdpaPrefillI8K14Mode(q_b, k_b2, v_b2, blk_c95, offset_b2, ratio, scale, 10, s);
            defer _ = mlx.mlx_array_free(out_k14m10_c95);
            const cos_k14m10_c95 = try cosineF32(alloc, out_k14m10_c95, out_k14m3_c95, s);
            const out_m7_c95 = try qsaGatherSdpaPrefillI8K21Mode(q_b, k_b2, v_b2, blk_c95, offset_b2, ratio, scale, null, 7, s);
            defer _ = mlx.mlx_array_free(out_m7_c95);
            const cos_m7_c95 = try cosineF32(alloc, out_m7_c95, out_k14_c95, s);
            const out_m10_c95 = try qsaGatherSdpaPrefillI8K21Mode(q_b, k_b2, v_b2, blk_c95, offset_b2, ratio, scale, null, 10, s);
            defer _ = mlx.mlx_array_free(out_m10_c95);
            const cos_m10_c95 = try cosineF32(alloc, out_m10_c95, out_k14_c95, s);
            const out_k28_c95 = try qsaGatherSdpaPrefillI8K28(q_b, k_b2, v_b2, blk_c95, offset_b2, ratio, scale, s);
            defer _ = mlx.mlx_array_free(out_k28_c95);
            const cos_k28_c95 = try cosineF32(alloc, out_k28_c95, out_k14_c95, s);
            if (cos_def_rand < 0.99999 or cos_def_c75 < 0.99999 or cos_def_c95 < 0.99999) {
                std.debug.print("[qsa-def-cos] FAIL rand={d:.6} c75={d:.6} c95={d:.6}\n", .{ cos_def_rand, cos_def_c75, cos_def_c95 });
                return error.ParityTestFailed;
            }
            if (cos_k14m4_rand < 0.9998 or cos_k14m4_c75 < 0.9998 or cos_k14m4_c95 < 0.9998) {
                std.debug.print("[qsa-k14m4-cos] FAIL rand={d:.6} c75={d:.6} c95={d:.6}\n", .{ cos_k14m4_rand, cos_k14m4_c75, cos_k14m4_c95 });
                return error.ParityTestFailed;
            }
            if (cos_k14m5_rand < 0.9998 or cos_k14m5_c75 < 0.9998 or cos_k14m5_c95 < 0.9998) {
                std.debug.print("[qsa-k14m5-cos] FAIL rand={d:.6} c75={d:.6} c95={d:.6}\n", .{ cos_k14m5_rand, cos_k14m5_c75, cos_k14m5_c95 });
                return error.ParityTestFailed;
            }
            if (cos_k14m7_rand < 0.9998 or cos_k14m7_c75 < 0.9998 or cos_k14m7_c95 < 0.9998) {
                std.debug.print("[qsa-k14m7-cos] FAIL rand={d:.6} c75={d:.6} c95={d:.6}\n", .{ cos_k14m7_rand, cos_k14m7_c75, cos_k14m7_c95 });
                return error.ParityTestFailed;
            }
            if (cos_k14m8_rand < 0.9995 or cos_k14m8_c75 < 0.9995 or cos_k14m8_c95 < 0.9995) {
                std.debug.print("[qsa-k14m8-cos] FAIL rand={d:.6} c75={d:.6} c95={d:.6}\n", .{ cos_k14m8_rand, cos_k14m8_c75, cos_k14m8_c95 });
                return error.ParityTestFailed;
            }
            if (cos_k14m9_rand < 0.9998 or cos_k14m9_c75 < 0.9998 or cos_k14m9_c95 < 0.9998) {
                std.debug.print("[qsa-k14m9-cos] FAIL rand={d:.6} c75={d:.6} c95={d:.6}\n", .{ cos_k14m9_rand, cos_k14m9_c75, cos_k14m9_c95 });
                return error.ParityTestFailed;
            }
            if (cos_k14m10_rand < 0.9995 or cos_k14m10_c75 < 0.9995 or cos_k14m10_c95 < 0.9995) {
                std.debug.print("[qsa-k14m10-cos] FAIL rand={d:.6} c75={d:.6} c95={d:.6}\n", .{ cos_k14m10_rand, cos_k14m10_c75, cos_k14m10_c95 });
                return error.ParityTestFailed;
            }
            if (cos_m7_rand < 0.9998 or cos_m7_c75 < 0.9998 or cos_m7_c95 < 0.9998) {
                std.debug.print("[qsa-m7-cos] FAIL rand={d:.6} c75={d:.6} c95={d:.6}\n", .{ cos_m7_rand, cos_m7_c75, cos_m7_c95 });
                return error.ParityTestFailed;
            }
            if (cos_m10_rand < 0.9998 or cos_m10_c75 < 0.9998 or cos_m10_c95 < 0.9998) {
                std.debug.print("[qsa-m10-cos] FAIL rand={d:.6} c75={d:.6} c95={d:.6}\n", .{ cos_m10_rand, cos_m10_c75, cos_m10_c95 });
                return error.ParityTestFailed;
            }
            if (cos_k28_rand < 0.999 or cos_k28_c75 < 0.999 or cos_k28_c95 < 0.999 or cos_k28_odd < 0.999) {
                std.debug.print("[qsa-k28-cos] FAIL rand={d:.6} c75={d:.6} c95={d:.6} odd={d:.6}\n", .{ cos_k28_rand, cos_k28_c75, cos_k28_c95, cos_k28_odd });
                return error.ParityTestFailed;
            }
            std.debug.print("[qsa-def-cos] rand={d:.6} c75={d:.6} c95={d:.6} | [qsa-k14m4-cos] rand={d:.6} c75={d:.6} c95={d:.6} | [qsa-k14m5-cos] rand={d:.6} c75={d:.6} c95={d:.6} | [qsa-k14m7-cos] rand={d:.6} c75={d:.6} c95={d:.6} | [qsa-k14m8-cos] rand={d:.6} c75={d:.6} c95={d:.6} | [qsa-m7-cos] rand={d:.6} c75={d:.6} c95={d:.6} | [qsa-m10-cos] rand={d:.6} c75={d:.6} c95={d:.6} | [qsa-k28-cos] rand={d:.6} c75={d:.6} c95={d:.6} odd={d:.6}\n", .{ cos_def_rand, cos_def_c75, cos_def_c95, cos_k14m4_rand, cos_k14m4_c75, cos_k14m4_c95, cos_k14m5_rand, cos_k14m5_c75, cos_k14m5_c95, cos_k14m7_rand, cos_k14m7_c75, cos_k14m7_c95, cos_k14m8_rand, cos_k14m8_c75, cos_k14m8_c95, cos_m7_rand, cos_m7_c75, cos_m7_c95, cos_m10_rand, cos_m10_c75, cos_m10_c95, cos_k28_rand, cos_k28_c75, cos_k28_c95, cos_k28_odd });
            const ms_k14_c75 = try benchPrefillKernel(true, false, q_b, k_b2, v_b2, blk_c75, offset_b2, ratio, scale, s);
            const ms_k14_c95 = try benchPrefillKernel(true, false, q_b, k_b2, v_b2, blk_c95, offset_b2, ratio, scale, s);
            const ms_k14m3_c75 = try benchPrefillKernelK14Mode(3, q_b, k_b2, v_b2, blk_c75, offset_b2, ratio, scale, s);
            const ms_k14m3_c95 = try benchPrefillKernelK14Mode(3, q_b, k_b2, v_b2, blk_c95, offset_b2, ratio, scale, s);
            const ms_k14m4_c75 = try benchPrefillKernelK14Mode(4, q_b, k_b2, v_b2, blk_c75, offset_b2, ratio, scale, s);
            const ms_k14m4_c95 = try benchPrefillKernelK14Mode(4, q_b, k_b2, v_b2, blk_c95, offset_b2, ratio, scale, s);
            const ms_k14m5_c75 = try benchPrefillKernelK14Mode(5, q_b, k_b2, v_b2, blk_c75, offset_b2, ratio, scale, s);
            const ms_k14m5_c95 = try benchPrefillKernelK14Mode(5, q_b, k_b2, v_b2, blk_c95, offset_b2, ratio, scale, s);
            const ms_k14m7_c75 = try benchPrefillKernelK14Mode(7, q_b, k_b2, v_b2, blk_c75, offset_b2, ratio, scale, s);
            const ms_k14m7_c95 = try benchPrefillKernelK14Mode(7, q_b, k_b2, v_b2, blk_c95, offset_b2, ratio, scale, s);
            const ms_k14m8_c75 = try benchPrefillKernelK14Mode(8, q_b, k_b2, v_b2, blk_c75, offset_b2, ratio, scale, s);
            const ms_k14m8_c95 = try benchPrefillKernelK14Mode(8, q_b, k_b2, v_b2, blk_c95, offset_b2, ratio, scale, s);
            const ms_k14m9_c75 = try benchPrefillKernelK14Mode(9, q_b, k_b2, v_b2, blk_c75, offset_b2, ratio, scale, s);
            const ms_k14m9_c95 = try benchPrefillKernelK14Mode(9, q_b, k_b2, v_b2, blk_c95, offset_b2, ratio, scale, s);
            const ms_k14m10_c75 = try benchPrefillKernelK14Mode(10, q_b, k_b2, v_b2, blk_c75, offset_b2, ratio, scale, s);
            const ms_k14m10_c95 = try benchPrefillKernelK14Mode(10, q_b, k_b2, v_b2, blk_c95, offset_b2, ratio, scale, s);
            const ms_def_c75 = try benchPrefillKernel(true, null, q_b, k_b2, v_b2, blk_c75, offset_b2, ratio, scale, s);
            const ms_def_c95 = try benchPrefillKernel(true, null, q_b, k_b2, v_b2, blk_c95, offset_b2, ratio, scale, s);
            const ms_m7_c75 = try benchPrefillKernelMode(true, null, 7, q_b, k_b2, v_b2, blk_c75, offset_b2, ratio, scale, s);
            const ms_m7_c95 = try benchPrefillKernelMode(true, null, 7, q_b, k_b2, v_b2, blk_c95, offset_b2, ratio, scale, s);
            const ms_m10_c75 = try benchPrefillKernelMode(true, null, 10, q_b, k_b2, v_b2, blk_c75, offset_b2, ratio, scale, s);
            const ms_m10_c95 = try benchPrefillKernelMode(true, null, 10, q_b, k_b2, v_b2, blk_c95, offset_b2, ratio, scale, s);
            const ms_k28_c75 = try benchPrefillKernelK28(q_b, k_b2, v_b2, blk_c75, offset_b2, ratio, scale, s);
            const ms_k28_c95 = try benchPrefillKernelK28(q_b, k_b2, v_b2, blk_c95, offset_b2, ratio, scale, s);
            const ms_k12_16k_nc_f32 = try benchScoreI8Kernel(q_idx_b, p_idx_b2, 0, 0, .float32, s);
            const ms_k12_16k_f32 = try benchScoreI8Kernel(q_idx_b, p_idx_b2, offset_b2, ratio, .float32, s);
            const ms_k12_16k_f16 = try benchScoreI8Kernel(q_idx_b, p_idx_b2, offset_b2, ratio, .float16, s);
            const blk_16k_fast32 = try qsaSelectTopBlocksImpl(sc_b2, offset_b2, s_b, nb_b2, ratio, block_topk, true, s);
            defer _ = mlx.mlx_array_free(blk_16k_fast32);
            try expectF32Close(alloc, blk_16k_fast32, blk_b2, 0.0, 0.0, s);
            const blk_16k_base16 = try qsaSelectTopBlocksImpl(sc_b2_h, offset_b2, s_b, nb_b2, ratio, block_topk, false, s);
            defer _ = mlx.mlx_array_free(blk_16k_base16);
            const blk_16k_fast16 = try qsaSelectTopBlocksImpl(sc_b2_h, offset_b2, s_b, nb_b2, ratio, block_topk, true, s);
            defer _ = mlx.mlx_array_free(blk_16k_fast16);
            try expectF32Close(alloc, blk_16k_fast16, blk_16k_base16, 0.0, 0.0, s);
            const ms_k2_16k_f32 = try benchSelectKernelMode(sc_b2, offset_b2, s_b, nb_b2, ratio, block_topk, false, s);
            const ms_k2_16k_f16 = try benchSelectKernelMode(sc_b2_h, offset_b2, s_b, nb_b2, ratio, block_topk, false, s);
            const ms_k2_16k_fast_f32 = try benchSelectKernelMode(sc_b2, offset_b2, s_b, nb_b2, ratio, block_topk, true, s);
            const ms_k2_16k_fast_f16 = try benchSelectKernelMode(sc_b2_h, offset_b2, s_b, nb_b2, ratio, block_topk, true, s);
            // Measure quant/kvprep overhead inside qsaGatherSdpaPrefillI8Impl separately.
            var ms_kvprep: f64 = 0.0;
            {
                const n_it_p: usize = 3;
                var outs_p: [n_it_p]mlx.mlx_array = @splat(.{ .ctx = null });
                defer for (&outs_p) |*op| {
                    if (op.ctx != null) _ = mlx.mlx_array_free(op.*);
                };
                const tp0 = qsaNowNs();
                for (0..n_it_p) |ip| {
                    const qp_b = try int8_attn.quantRows(q_b, 1, null, 1e-20, true, true, s);
                    defer {
                        _ = mlx.mlx_array_free(qp_b[0]);
                        _ = mlx.mlx_array_free(qp_b[1]);
                    }
                    const n_sp_b: c_int = @min(@as(c_int, 64), @divTrunc(kv_b2 + 255, 256));
                    const kvp_b = makeI32Params(kv_b2, n_sp_b, 0, 0, 0, 0);
                    defer _ = mlx.mlx_array_free(kvp_b);
                    const kvs_cfgs_b = g_cfg_kvstats.get(.{ .hkv = hkv, .kv = kv_b2, .n_splits = n_sp_b, .dtype = .bfloat16 }).?;
                    const kvprep_cfgs_b = g_cfg_kvprep_256.get(.{ .hkv = hkv, .kv = kv_b2, .blk_kv = false, .blk_kv_vec = false, .dtype = .bfloat16 }).?;
                    const p1_iv = mlx.mlx_vector_array_new_data(&.{ k_b2, v_b2, kvp_b }, 3);
                    defer _ = mlx.mlx_vector_array_free(p1_iv);
                    var p1_ov = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(p1_ov);
                    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&p1_ov, g_kern_kvstats_part.?, p1_iv, kvs_cfgs_b[0], s));
                    var part_b = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(part_b);
                    try mlx.check(mlx.mlx_vector_array_get(&part_b, p1_ov, 0));
                    const p2_iv = mlx.mlx_vector_array_new_data(&.{ part_b, kvp_b }, 2);
                    defer _ = mlx.mlx_vector_array_free(p2_iv);
                    var p2_ov = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(p2_ov);
                    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&p2_ov, g_kern_kvstats_merge.?, p2_iv, kvs_cfgs_b[1], s));
                    var kmu_b = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(kmu_b);
                    var vm_b = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(vm_b);
                    try mlx.check(mlx.mlx_vector_array_get(&kmu_b, p2_ov, 0));
                    try mlx.check(mlx.mlx_vector_array_get(&vm_b, p2_ov, 1));
                    const p3_iv = mlx.mlx_vector_array_new_data(&.{ k_b2, v_b2, kmu_b, vm_b }, 4);
                    defer _ = mlx.mlx_vector_array_free(p3_iv);
                    var p3_ov = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(p3_ov);
                    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&p3_ov, g_kern_kvprep_256.?, p3_iv, kvprep_cfgs_b[0], s));
                    outs_p[ip] = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_vector_array_get(&outs_p[ip], p3_ov, 0));
                }
                const ev_p = mlx.mlx_vector_array_new_data(&outs_p, n_it_p);
                defer _ = mlx.mlx_vector_array_free(ev_p);
                try mlx.check(mlx.mlx_eval(ev_p));
                const tp1 = qsaNowNs();
                ms_kvprep = (@as(f64, @floatFromInt(@max(1, tp1 - tp0))) / 1_000_000.0) / @as(f64, @floatFromInt(n_it_p));
            }
            std.debug.print(
                "[qsa-prefill-bench] S={d} kv={d} kb={d}: kvprep={d:.2}ms | K14(rand={d:.2}ms,c75={d:.2}ms,c95={d:.2}ms) K14m3(rand={d:.2}ms,c75={d:.2}ms,c95={d:.2}ms) K14m4(rand={d:.2}ms,c75={d:.2}ms,c95={d:.2}ms) K14m5(rand={d:.2}ms,c75={d:.2}ms,c95={d:.2}ms) K14m6(nsg2={d:.2}ms,nsg1={d:.2}ms)",
                .{ s_b, kv_b2, block_topk, ms_kvprep, ms_k14_16k, ms_k14_c75, ms_k14_c95, ms_k14m3_rand, ms_k14m3_c75, ms_k14m3_c95, ms_k14m4_rand, ms_k14m4_c75, ms_k14m4_c95, ms_k14m5_rand, ms_k14m5_c75, ms_k14m5_c95, ms_k14m6_nsg2_rand, ms_k14m6_nsg1_rand },
            );
            std.debug.print(
                " K14m7(rand={d:.2}ms,c75={d:.2}ms,c95={d:.2}ms) K14m8(rand={d:.2}ms,c75={d:.2}ms,c95={d:.2}ms) K27_16k(m0={d:.2}ms,m3={d:.2}ms) K21(rand={d:.2}ms) Def(rand={d:.2}ms,c75={d:.2}ms,c95={d:.2}ms) K21m7(rand={d:.2}ms,c75={d:.2}ms,c95={d:.2}ms)",
                .{ ms_k14m7_rand, ms_k14m7_c75, ms_k14m7_c95, ms_k14m8_rand, ms_k14m8_c75, ms_k14m8_c95, ms_k27_16k, ms_k27m3_16k, ms_k21_16k, ms_def_rand, ms_def_c75, ms_def_c95, ms_m7_rand, ms_m7_c75, ms_m7_c95 },
            );
            std.debug.print(
                " K21m10(rand={d:.2}ms,c75={d:.2}ms,c95={d:.2}ms) K28(rand={d:.2}ms,c75={d:.2}ms,c95={d:.2}ms) cos={d:.6} (odd={d:.6}) | K12v2(nc_f32={d:.2}ms,c_f32={d:.2}ms,c_f16={d:.2}ms) K2v2(f32={d:.2}ms,f16={d:.2}ms) K2fast(f32={d:.2}ms,f16={d:.2}ms)\n",
                .{ ms_m10_rand, ms_m10_c75, ms_m10_c95, ms_k28_rand, ms_k28_c75, ms_k28_c95, cos_b2, cos_b2_odd, ms_k12_16k_nc_f32, ms_k12_16k_f32, ms_k12_16k_f16, ms_k2_16k_f32, ms_k2_16k_f16, ms_k2_16k_fast_f32, ms_k2_16k_fast_f16 },
            );
            std.debug.print(
                "[qsa-prefill-bench] S={d} kv={d} K14m9(rand={d:.2}ms/{d:.6},c75={d:.2}ms/{d:.6},c95={d:.2}ms/{d:.6}) K14m10(rand={d:.2}ms/{d:.6},c75={d:.2}ms/{d:.6},c95={d:.2}ms/{d:.6})\n",
                .{ s_b, kv_b2, ms_k14m9_rand, cos_k14m9_rand, ms_k14m9_c75, cos_k14m9_c75, ms_k14m9_c95, cos_k14m9_c95, ms_k14m10_rand, cos_k14m10_rand, ms_k14m10_c75, cos_k14m10_c75, ms_k14m10_c95, cos_k14m10_c95 },
            );
        }

        // Quick S=17,724 timing & parity line for K14m3 vs K14m7 vs K14m8.
        {
            const s_17k: c_int = 17724;
            const kv_17k: c_int = 17724;
            const nb_17k: c_int = @divTrunc(kv_17k, ratio);
            const q_17k = try testRandBf16(&[_]c_int{ 1, hq, s_17k, hd }, 0x951, s);
            defer _ = mlx.mlx_array_free(q_17k);
            const k_17k = try testRandBf16(&[_]c_int{ 1, hkv, kv_17k, hd }, 0x952, s);
            defer _ = mlx.mlx_array_free(k_17k);
            const v_17k = try testRandBf16(&[_]c_int{ 1, hkv, kv_17k, hd }, 0x953, s);
            defer _ = mlx.mlx_array_free(v_17k);
            const blk_17k = try makeCorrelatedBlocks(alloc, s_17k, 0, nb_17k, ratio, block_topk, 384, 0x954);
            defer _ = mlx.mlx_array_free(blk_17k);
            const ev_17k = mlx.mlx_vector_array_new_data(&.{ q_17k, k_17k, v_17k, blk_17k }, 4);
            defer _ = mlx.mlx_vector_array_free(ev_17k);
            try mlx.check(mlx.mlx_eval(ev_17k));

            const out_17k_m3 = try qsaGatherSdpaPrefillI8K14Mode(q_17k, k_17k, v_17k, blk_17k, 0, ratio, scale, 3, s);
            defer _ = mlx.mlx_array_free(out_17k_m3);
            const out_17k_m7 = try qsaGatherSdpaPrefillI8K14Mode(q_17k, k_17k, v_17k, blk_17k, 0, ratio, scale, 7, s);
            defer _ = mlx.mlx_array_free(out_17k_m7);
            const out_17k_m8 = try qsaGatherSdpaPrefillI8K14Mode(q_17k, k_17k, v_17k, blk_17k, 0, ratio, scale, 8, s);
            defer _ = mlx.mlx_array_free(out_17k_m8);
            const out_17k_m9 = try qsaGatherSdpaPrefillI8K14Mode(q_17k, k_17k, v_17k, blk_17k, 0, ratio, scale, 9, s);
            defer _ = mlx.mlx_array_free(out_17k_m9);
            const out_17k_m10 = try qsaGatherSdpaPrefillI8K14Mode(q_17k, k_17k, v_17k, blk_17k, 0, ratio, scale, 10, s);
            defer _ = mlx.mlx_array_free(out_17k_m10);
            const cos_17k_m7 = try cosineF32(alloc, out_17k_m7, out_17k_m3, s);
            const cos_17k_m8 = try cosineF32(alloc, out_17k_m8, out_17k_m3, s);
            const cos_17k_m9 = try cosineF32(alloc, out_17k_m9, out_17k_m3, s);
            const cos_17k_m10 = try cosineF32(alloc, out_17k_m10, out_17k_m3, s);
            if (cos_17k_m7 < 0.9998 or cos_17k_m8 < 0.9995 or cos_17k_m9 < 0.9998 or cos_17k_m10 < 0.9995) {
                std.debug.print("[qsa-prefill-bench] S=17724 K14m7/8/9/10 FAIL cos_m7={d:.6} cos_m8={d:.6} cos_m9={d:.6} cos_m10={d:.6}\n", .{ cos_17k_m7, cos_17k_m8, cos_17k_m9, cos_17k_m10 });
                return error.ParityTestFailed;
            }
            const ms_17k_m3 = try benchPrefillKernelK14Mode(3, q_17k, k_17k, v_17k, blk_17k, 0, ratio, scale, s);
            const ms_17k_m7 = try benchPrefillKernelK14Mode(7, q_17k, k_17k, v_17k, blk_17k, 0, ratio, scale, s);
            const ms_17k_m8 = try benchPrefillKernelK14Mode(8, q_17k, k_17k, v_17k, blk_17k, 0, ratio, scale, s);
            const ms_17k_m9 = try benchPrefillKernelK14Mode(9, q_17k, k_17k, v_17k, blk_17k, 0, ratio, scale, s);
            const ms_17k_m10 = try benchPrefillKernelK14Mode(10, q_17k, k_17k, v_17k, blk_17k, 0, ratio, scale, s);
            std.debug.print(
                "[qsa-prefill-bench] S={d} kv={d} kb={d} (c75): K14m3={d:.2}ms K14m7={d:.2}ms (cos={d:.6}) K14m8={d:.2}ms (cos={d:.6}) K14m9={d:.2}ms (cos={d:.6}) K14m10={d:.2}ms (cos={d:.6})\n",
                .{ s_17k, kv_17k, block_topk, ms_17k_m3, ms_17k_m7, cos_17k_m7, ms_17k_m8, cos_17k_m8, ms_17k_m9, cos_17k_m9, ms_17k_m10, cos_17k_m10 },
            );
        }
    }
    try runBatchVerifyParityTests(s);
}

pub fn runBatchVerifyParityTests(s: mlx.mlx_stream) !void {
    const alloc = std.heap.page_allocator;
    const ratio: c_int = 4;
    const block_topk: c_int = 512;
    const hq: c_int = 16;
    const hkv: c_int = 2;
    const hd: c_int = QSA_HEAD_DIM;
    const scale: f32 = 1.0 / 16.0;
    const rope_dims: c_int = 64;
    const rope_theta: f32 = 10_000_000.0;
    const eps: f32 = 1e-6;
    const st3 = [_]c_int{ 1, 1, 1 };
    const st4 = [_]c_int{ 1, 1, 1, 1 };

    const ikn = try testRandBf16(&[_]c_int{QSA_IDX_DIM}, 0xa01, s);
    defer _ = mlx.mlx_array_free(ikn);

    // Case A: B=3 heterogeneous (w={3,5,4}, htail={0,1,2}, n_extra={0,2,1}).
    {
        const n_lanes: usize = 3;
        const ws = [_]c_int{ 3, 5, 4 };
        const p0s = [_]c_int{ 2500, 2601, 2562 };
        const n_htails = [_]c_int{ 0, 1, 2 };
        const n_extras = [_]c_int{ 0, 2, 1 };
        var row_offs: [n_lanes]c_int = undefined;
        var m_tot: c_int = 0;
        for (0..n_lanes) |k| {
            row_offs[k] = m_tot;
            m_tot += ws[k];
        }

        const q_idx_all = try testRandBf16(&[_]c_int{ 1, QSA_IDX_HEADS, m_tot, QSA_IDX_DIM }, 0xa10, s);
        defer _ = mlx.mlx_array_free(q_idx_all);
        const kraw_all = try testRandBf16(&[_]c_int{ 1, m_tot, QSA_IDX_DIM }, 0xa11, s);
        defer _ = mlx.mlx_array_free(kraw_all);
        const q_sdpa_all = try testRandBf16(&[_]c_int{ 1, hq, m_tot, hd }, 0xa12, s);
        defer _ = mlx.mlx_array_free(q_sdpa_all);
        const nk_all = try testRandBf16(&[_]c_int{ 1, hkv, m_tot, hd }, 0xa13, s);
        defer _ = mlx.mlx_array_free(nk_all);
        const nv_all = try testRandBf16(&[_]c_int{ 1, hkv, m_tot, hd }, 0xa14, s);
        defer _ = mlx.mlx_array_free(nv_all);

        var pools: [n_lanes]mlx.mlx_array = undefined;
        var tails: [n_lanes]?mlx.mlx_array = @splat(null);
        var gids: [n_lanes]?mlx.mlx_array = @splat(null);
        var vflags: [n_lanes]?mlx.mlx_array = @splat(null);
        var hks: [n_lanes]mlx.mlx_array = undefined;
        var hvs: [n_lanes]mlx.mlx_array = undefined;
        var hk_views: [n_lanes]mlx.mlx_array = undefined;
        var hv_views: [n_lanes]mlx.mlx_array = undefined;
        defer for (0..n_lanes) |k| {
            _ = mlx.mlx_array_free(pools[k]);
            if (tails[k]) |t| _ = mlx.mlx_array_free(t);
            if (gids[k]) |g| _ = mlx.mlx_array_free(g);
            if (vflags[k]) |v| _ = mlx.mlx_array_free(v);
            _ = mlx.mlx_array_free(hks[k]);
            _ = mlx.mlx_array_free(hvs[k]);
            _ = mlx.mlx_array_free(hk_views[k]);
            _ = mlx.mlx_array_free(hv_views[k]);
        };

        var sc_lanes: [n_lanes]QsaScoreBatchLane = undefined;
        var sel_lanes: [n_lanes]QsaSelectBatchLane = undefined;
        var tr_lanes: [n_lanes]QsaTreeBatchLane = undefined;

        for (0..n_lanes) |k| {
            const nb_h = @divTrunc(p0s[k], ratio);
            pools[k] = try testRandBf16(&[_]c_int{ 1, nb_h + 16, QSA_IDX_DIM }, @intCast(0xb00 + k * 10), s);
            var pool_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(pool_sl);
            try mlx.check(mlx.mlx_slice(&pool_sl, pools[k], &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, nb_h, QSA_IDX_DIM }, 3, &st3, 3, s));
            _ = mlx.mlx_array_free(pools[k]);
            pools[k] = pool_sl;
            pool_sl = .{ .ctx = null };

            if (n_htails[k] > 0) {
                tails[k] = try testRandBf16(&[_]c_int{ 1, n_htails[k], QSA_IDX_DIM }, @intCast(0xb01 + k * 10), s);
            }
            if (n_extras[k] > 0) {
                var gb: [8 * 16 * 4]i32 = @splat(0);
                var vb: [8 * 16]i32 = @splat(0);
                for (0..@intCast(n_extras[k])) |bi| {
                    for (0..@intCast(ws[k])) |r| {
                        const vi = bi * @as(usize, @intCast(ws[k])) + r;
                        vb[vi] = if ((n_htails[k] + @as(c_int, @intCast(r)) + 1) >= @as(c_int, @intCast((bi + 1) * 4))) 1 else 0;
                        for (0..4) |j| {
                            const pos_i = @as(c_int, @intCast(bi * 4 + j));
                            gb[vi * 4 + j] = @min(pos_i, n_htails[k] + @as(c_int, @intCast(r)));
                        }
                    }
                }
                gids[k] = mlx.mlx_array_new_data(&gb, &[_]c_int{n_extras[k] * ws[k] * 4}, 1, .int32);
                vflags[k] = mlx.mlx_array_new_data(&vb, &[_]c_int{n_extras[k] * ws[k]}, 1, .int32);
            }
            const cap_k = p0s[k] + 256;
            hks[k] = try testRandBf16(&[_]c_int{ 1, hkv, cap_k, hd }, @intCast(0xb02 + k * 10), s);
            hvs[k] = try testRandBf16(&[_]c_int{ 1, hkv, cap_k, hd }, @intCast(0xb03 + k * 10), s);
            hk_views[k] = try sliceKvTo(hks[k], p0s[k], s);
            hv_views[k] = try sliceKvTo(hvs[k], p0s[k], s);

            sc_lanes[k] = .{
                .row_off = row_offs[k],
                .n_q = ws[k],
                .pooled_k = pools[k],
                .tail_opt = tails[k],
                .gather_ids = gids[k],
                .vis_flags = vflags[k],
                .nb_hist = nb_h,
                .n_extra = n_extras[k],
                .n_htail = n_htails[k],
                .abs_blk0 = nb_h * ratio,
            };
            sel_lanes[k] = .{
                .row_off = row_offs[k],
                .n_q = ws[k],
                .nb = nb_h + n_extras[k],
                .offset = (nb_h + n_extras[k]) * ratio,
            };
            tr_lanes[k] = .{
                .row_off = row_offs[k],
                .q_len = ws[k],
                .hist_k = hk_views[k],
                .hist_v = hv_views[k],
                .p0 = p0s[k],
                .kb = @min(nb_h + n_extras[k], block_topk),
                .nb_blk_limit = if (n_extras[k] > 0) nb_h + n_extras[k] else 0,
                .tree_mode = false,
            };
        }

        const sc_bat = try qsaScoreDecodeWithExtraBatch(q_idx_all, kraw_all, ikn, &sc_lanes, ratio, rope_dims, rope_theta, eps, s);
        defer _ = mlx.mlx_array_free(sc_bat);
        const blk_bat = try qsaSelectTopBlocksBatch(sc_bat, &sel_lanes, ratio, block_topk, m_tot, s);
        defer _ = mlx.mlx_array_free(blk_bat);
        const out_bat = try qsaGatherSdpaTreeBatch(q_sdpa_all, nk_all, nv_all, blk_bat, null, &tr_lanes, ratio, scale, s);
        defer _ = mlx.mlx_array_free(out_bat);

        var anc_buf: [16]u32 = @splat(0);
        for (0..n_lanes) |k| {
            const beg = row_offs[k];
            const end = beg + ws[k];
            tr_lanes[k].tree_mode = true;
            for (0..@intCast(ws[k])) |r| {
                anc_buf[@as(usize, @intCast(beg)) + r] = (@as(u32, 1) << @intCast(r + 1)) - 1;
            }
            var q_k = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_k);
            try mlx.check(mlx.mlx_slice(&q_k, q_idx_all, &[_]c_int{ 0, 0, beg, 0 }, 4, &[_]c_int{ 1, QSA_IDX_HEADS, end, QSA_IDX_DIM }, 4, &st4, 4, s));
            var kr_k = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(kr_k);
            try mlx.check(mlx.mlx_slice(&kr_k, kraw_all, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, end, QSA_IDX_DIM }, 3, &st3, 3, s));
            const nb_h = @divTrunc(p0s[k], ratio);
            const ref_sc = if (n_extras[k] > 0)
                try qsaScoreDecodeWithExtra(q_k, pools[k], tails[k], kr_k, ikn, gids[k].?, vflags[k].?, ws[k], nb_h, n_extras[k], ratio, n_htails[k], rope_dims, nb_h * ratio, rope_theta, eps, s)
            else
                try qsaScoreFused(q_k, pools[k], s);
            defer _ = mlx.mlx_array_free(ref_sc);
            const ref_blk = try qsaSelectTopBlocks(ref_sc, (nb_h + n_extras[k]) * ratio, ws[k], nb_h + n_extras[k], ratio, block_topk, s);
            defer _ = mlx.mlx_array_free(ref_blk);

            var qs_k = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(qs_k);
            try mlx.check(mlx.mlx_slice(&qs_k, q_sdpa_all, &[_]c_int{ 0, 0, beg, 0 }, 4, &[_]c_int{ 1, hq, end, hd }, 4, &st4, 4, s));
            var nks_k = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(nks_k);
            try mlx.check(mlx.mlx_slice(&nks_k, nk_all, &[_]c_int{ 0, 0, beg, 0 }, 4, &[_]c_int{ 1, hkv, end, hd }, 4, &st4, 4, s));
            var nvs_k = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(nvs_k);
            try mlx.check(mlx.mlx_slice(&nvs_k, nv_all, &[_]c_int{ 0, 0, beg, 0 }, 4, &[_]c_int{ 1, hkv, end, hd }, 4, &st4, 4, s));
            const ref_out = try qsaGatherSdpaTreeExact(qs_k, hk_views[k], hv_views[k], nks_k, nvs_k, ref_blk, null, p0s[k], ratio, scale, 0, s);
            defer _ = mlx.mlx_array_free(ref_out);

            var got_sc_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(got_sc_sl);
            try mlx.check(mlx.mlx_slice(&got_sc_sl, sc_bat, &[_]c_int{ @intCast(k), 0, 0 }, 3, &[_]c_int{ @intCast(k + 1), ws[k], nb_h + n_extras[k] }, 3, &st3, 3, s));
            {
                const gs_h = try readHostF32(alloc, got_sc_sl, s);
                defer alloc.free(gs_h);
                const rs_h = try readHostF32(alloc, ref_sc, s);
                defer alloc.free(rs_h);
                try std.testing.expectEqual(rs_h.len, gs_h.len);
                for (gs_h, rs_h, 0..) |g_val, r_val, elem_idx| {
                    if (std.math.isNegativeInf(g_val) and std.math.isNegativeInf(r_val)) continue;
                    if (!std.math.isFinite(g_val) or !std.math.isFinite(r_val)) {
                        std.debug.print("qsaBatchScore nonfinite k={d} idx={d}/{d}: got={d} ref={d}\n", .{ k, elem_idx, gs_h.len, g_val, r_val });
                        return error.ParityNonFinite;
                    }
                    if (g_val != r_val) {
                        std.debug.print("qsaBatchScore mismatch k={d} idx={d}/{d}: got={d} ref={d}\n", .{ k, elem_idx, gs_h.len, g_val, r_val });
                        return error.ParityToleranceExceeded;
                    }
                }
            }

            var got_blk_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(got_blk_sl);
            try mlx.check(mlx.mlx_slice(&got_blk_sl, blk_bat, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, end, block_topk }, 3, &st3, 3, s));
            const gb_h = try readHostI32(alloc, got_blk_sl, s);
            defer alloc.free(gb_h);
            const rb_h = try readHostI32(alloc, ref_blk, s);
            defer alloc.free(rb_h);
            try std.testing.expectEqualSlices(i32, rb_h, gb_h);

            var got_out_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(got_out_sl);
            try mlx.check(mlx.mlx_slice(&got_out_sl, out_bat, &[_]c_int{ 0, 0, beg, 0 }, 4, &[_]c_int{ 1, hq, end, hd }, 4, &st4, 4, s));
            try expectF32Close(alloc, got_out_sl, ref_out, 0.0, 0.0, s);
        }

        // Tree mode B=3 check + B=6 multi-chunk SDPA check.
        const anc_arr = mlx.mlx_array_new_data(&anc_buf, &[_]c_int{m_tot}, 1, .uint32);
        defer _ = mlx.mlx_array_free(anc_arr);
        const out_tree_bat = try qsaGatherSdpaTreeBatch(q_sdpa_all, nk_all, nv_all, blk_bat, anc_arr, &tr_lanes, ratio, scale, s);
        defer _ = mlx.mlx_array_free(out_tree_bat);
        for (0..n_lanes) |k| {
            const beg = row_offs[k];
            const end = beg + ws[k];
            var qs_k = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(qs_k);
            try mlx.check(mlx.mlx_slice(&qs_k, q_sdpa_all, &[_]c_int{ 0, 0, beg, 0 }, 4, &[_]c_int{ 1, hq, end, hd }, 4, &st4, 4, s));
            var nks_k = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(nks_k);
            try mlx.check(mlx.mlx_slice(&nks_k, nk_all, &[_]c_int{ 0, 0, beg, 0 }, 4, &[_]c_int{ 1, hkv, end, hd }, 4, &st4, 4, s));
            var nvs_k = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(nvs_k);
            try mlx.check(mlx.mlx_slice(&nvs_k, nv_all, &[_]c_int{ 0, 0, beg, 0 }, 4, &[_]c_int{ 1, hkv, end, hd }, 4, &st4, 4, s));
            var bl_k = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(bl_k);
            try mlx.check(mlx.mlx_slice(&bl_k, blk_bat, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, end, block_topk }, 3, &st3, 3, s));
            const anc_k = mlx.mlx_array_new_data(&anc_buf[@intCast(beg)], &[_]c_int{ws[k]}, 1, .uint32);
            defer _ = mlx.mlx_array_free(anc_k);
            const ref_tr = try qsaGatherSdpaTreeExact(qs_k, hk_views[k], hv_views[k], nks_k, nvs_k, bl_k, anc_k, p0s[k], ratio, scale, tr_lanes[k].nb_blk_limit, s);
            defer _ = mlx.mlx_array_free(ref_tr);
            var got_tr_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(got_tr_sl);
            try mlx.check(mlx.mlx_slice(&got_tr_sl, out_tree_bat, &[_]c_int{ 0, 0, beg, 0 }, 4, &[_]c_int{ 1, hq, end, hd }, 4, &st4, 4, s));
            try expectF32Close(alloc, got_tr_sl, ref_tr, 0.0, 0.0, s);
        }
        std.debug.print("gpu-nax qsa batch verify parity (B=3 linear+tree heterogeneous): max_diff=0.0 -> ok\n", .{});
    }

    // Case B: B=6 (exercises 2 chunks in qsaGatherSdpaTreeBatch and 6-lane score/select).
    {
        const n_lanes: usize = 6;
        const m_tot: c_int = 12;
        const q_idx_6 = try testRandBf16(&[_]c_int{ 1, QSA_IDX_HEADS, m_tot, QSA_IDX_DIM }, 0xc10, s);
        defer _ = mlx.mlx_array_free(q_idx_6);
        const kraw_6 = try testRandBf16(&[_]c_int{ 1, m_tot, QSA_IDX_DIM }, 0xc11, s);
        defer _ = mlx.mlx_array_free(kraw_6);
        const q_sdpa_6 = try testRandBf16(&[_]c_int{ 1, hq, m_tot, hd }, 0xc12, s);
        defer _ = mlx.mlx_array_free(q_sdpa_6);
        const nk_6 = try testRandBf16(&[_]c_int{ 1, hkv, m_tot, hd }, 0xc13, s);
        defer _ = mlx.mlx_array_free(nk_6);
        const nv_6 = try testRandBf16(&[_]c_int{ 1, hkv, m_tot, hd }, 0xc14, s);
        defer _ = mlx.mlx_array_free(nv_6);

        var pools: [n_lanes]mlx.mlx_array = undefined;
        var gids: [n_lanes]mlx.mlx_array = undefined;
        var vflags: [n_lanes]mlx.mlx_array = undefined;
        var hks: [n_lanes]mlx.mlx_array = undefined;
        var hvs: [n_lanes]mlx.mlx_array = undefined;
        defer for (0..n_lanes) |k| {
            _ = mlx.mlx_array_free(pools[k]);
            _ = mlx.mlx_array_free(gids[k]);
            _ = mlx.mlx_array_free(vflags[k]);
            _ = mlx.mlx_array_free(hks[k]);
            _ = mlx.mlx_array_free(hvs[k]);
        };
        var sc_lanes: [n_lanes]QsaScoreBatchLane = undefined;
        var sel_lanes: [n_lanes]QsaSelectBatchLane = undefined;
        var tr_lanes: [n_lanes]QsaTreeBatchLane = undefined;
        for (0..n_lanes) |k| {
            const nb_h: c_int = 600 + @as(c_int, @intCast(k)) * 10;
            const p0 = nb_h * ratio;
            pools[k] = try testRandBf16(&[_]c_int{ 1, nb_h, QSA_IDX_DIM }, @intCast(0xd00 + k), s);
            const gb = [_]i32{ 0, 1, 0, 0, 0, 1, 0, 0 };
            const vb = [_]i32{ 0, 0 };
            gids[k] = mlx.mlx_array_new_data(&gb, &[_]c_int{8}, 1, .int32);
            vflags[k] = mlx.mlx_array_new_data(&vb, &[_]c_int{2}, 1, .int32);
            hks[k] = try testRandBf16(&[_]c_int{ 1, hkv, p0, hd }, @intCast(0xd20 + k), s);
            hvs[k] = try testRandBf16(&[_]c_int{ 1, hkv, p0, hd }, @intCast(0xd40 + k), s);
            sc_lanes[k] = .{ .row_off = @intCast(k * 2), .n_q = 2, .pooled_k = pools[k], .tail_opt = null, .gather_ids = gids[k], .vis_flags = vflags[k], .nb_hist = nb_h, .n_extra = 1, .n_htail = 0, .abs_blk0 = p0 };
            sel_lanes[k] = .{ .row_off = @intCast(k * 2), .n_q = 2, .nb = nb_h + 1, .offset = (nb_h + 1) * ratio };
            tr_lanes[k] = .{ .row_off = @intCast(k * 2), .q_len = 2, .hist_k = hks[k], .hist_v = hvs[k], .p0 = p0, .kb = block_topk, .nb_blk_limit = 0, .tree_mode = false };
        }
        const sc_bat = try qsaScoreDecodeWithExtraBatch(q_idx_6, kraw_6, ikn, &sc_lanes, ratio, rope_dims, rope_theta, eps, s);
        defer _ = mlx.mlx_array_free(sc_bat);
        const blk_bat = try qsaSelectTopBlocksBatch(sc_bat, &sel_lanes, ratio, block_topk, m_tot, s);
        defer _ = mlx.mlx_array_free(blk_bat);
        const out_bat = try qsaGatherSdpaTreeBatch(q_sdpa_6, nk_6, nv_6, blk_bat, null, &tr_lanes, ratio, scale, s);
        defer _ = mlx.mlx_array_free(out_bat);

        for ([_]usize{ 0, 4, 5 }) |k| {
            const beg: c_int = @intCast(k * 2);
            const end: c_int = beg + 2;
            const nb_h = sc_lanes[k].nb_hist;
            var qs_k = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(qs_k);
            try mlx.check(mlx.mlx_slice(&qs_k, q_sdpa_6, &[_]c_int{ 0, 0, beg, 0 }, 4, &[_]c_int{ 1, hq, end, hd }, 4, &st4, 4, s));
            var nks_k = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(nks_k);
            try mlx.check(mlx.mlx_slice(&nks_k, nk_6, &[_]c_int{ 0, 0, beg, 0 }, 4, &[_]c_int{ 1, hkv, end, hd }, 4, &st4, 4, s));
            var nvs_k = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(nvs_k);
            try mlx.check(mlx.mlx_slice(&nvs_k, nv_6, &[_]c_int{ 0, 0, beg, 0 }, 4, &[_]c_int{ 1, hkv, end, hd }, 4, &st4, 4, s));
            var bl_k = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(bl_k);
            try mlx.check(mlx.mlx_slice(&bl_k, blk_bat, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, end, block_topk }, 3, &st3, 3, s));
            const ref_6 = try qsaGatherSdpaTreeExact(qs_k, hks[k], hvs[k], nks_k, nvs_k, bl_k, null, nb_h * ratio, ratio, scale, 0, s);
            defer _ = mlx.mlx_array_free(ref_6);
            var got_6 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(got_6);
            try mlx.check(mlx.mlx_slice(&got_6, out_bat, &[_]c_int{ 0, 0, beg, 0 }, 4, &[_]c_int{ 1, hq, end, hd }, 4, &st4, 4, s));
            try expectF32Close(alloc, got_6, ref_6, 0.0, 0.0, s);
        }
        std.debug.print("gpu-nax qsa batch verify parity (B=6 2-chunk): max_diff=0.0 -> ok\n", .{});
    }

    // Case C: B=10 (exercises 3 chunks in qsaGatherSdpaTreeBatch and 2x 8-lane score/select chunks).
    {
        const n_lanes: usize = 10;
        const m_tot: c_int = 20;
        const q_idx_10 = try testRandBf16(&[_]c_int{ 1, QSA_IDX_HEADS, m_tot, QSA_IDX_DIM }, 0xe10, s);
        defer _ = mlx.mlx_array_free(q_idx_10);
        const kraw_10 = try testRandBf16(&[_]c_int{ 1, m_tot, QSA_IDX_DIM }, 0xe11, s);
        defer _ = mlx.mlx_array_free(kraw_10);
        const q_sdpa_10 = try testRandBf16(&[_]c_int{ 1, hq, m_tot, hd }, 0xe12, s);
        defer _ = mlx.mlx_array_free(q_sdpa_10);
        const nk_10 = try testRandBf16(&[_]c_int{ 1, hkv, m_tot, hd }, 0xe13, s);
        defer _ = mlx.mlx_array_free(nk_10);
        const nv_10 = try testRandBf16(&[_]c_int{ 1, hkv, m_tot, hd }, 0xe14, s);
        defer _ = mlx.mlx_array_free(nv_10);

        var pools: [n_lanes]mlx.mlx_array = undefined;
        var gids: [n_lanes]mlx.mlx_array = undefined;
        var vflags: [n_lanes]mlx.mlx_array = undefined;
        var hks: [n_lanes]mlx.mlx_array = undefined;
        var hvs: [n_lanes]mlx.mlx_array = undefined;
        defer for (0..n_lanes) |k| {
            _ = mlx.mlx_array_free(pools[k]);
            _ = mlx.mlx_array_free(gids[k]);
            _ = mlx.mlx_array_free(vflags[k]);
            _ = mlx.mlx_array_free(hks[k]);
            _ = mlx.mlx_array_free(hvs[k]);
        };
        var sc_lanes: [n_lanes]QsaScoreBatchLane = undefined;
        var sel_lanes: [n_lanes]QsaSelectBatchLane = undefined;
        var tr_lanes: [n_lanes]QsaTreeBatchLane = undefined;
        for (0..n_lanes) |k| {
            const nb_h: c_int = 520 + @as(c_int, @intCast(k)) * 8;
            const p0 = nb_h * ratio;
            pools[k] = try testRandBf16(&[_]c_int{ 1, nb_h, QSA_IDX_DIM }, @intCast(0xf00 + k), s);
            const gb = [_]i32{ 0, 1, 0, 0, 0, 1, 0, 0 };
            const vb = [_]i32{ 0, 0 };
            gids[k] = mlx.mlx_array_new_data(&gb, &[_]c_int{8}, 1, .int32);
            vflags[k] = mlx.mlx_array_new_data(&vb, &[_]c_int{2}, 1, .int32);
            hks[k] = try testRandBf16(&[_]c_int{ 1, hkv, p0, hd }, @intCast(0xf20 + k), s);
            hvs[k] = try testRandBf16(&[_]c_int{ 1, hkv, p0, hd }, @intCast(0xf40 + k), s);
            sc_lanes[k] = .{ .row_off = @intCast(k * 2), .n_q = 2, .pooled_k = pools[k], .tail_opt = null, .gather_ids = gids[k], .vis_flags = vflags[k], .nb_hist = nb_h, .n_extra = 1, .n_htail = 0, .abs_blk0 = p0 };
            sel_lanes[k] = .{ .row_off = @intCast(k * 2), .n_q = 2, .nb = nb_h + 1, .offset = (nb_h + 1) * ratio };
            tr_lanes[k] = .{ .row_off = @intCast(k * 2), .q_len = 2, .hist_k = hks[k], .hist_v = hvs[k], .p0 = p0, .kb = block_topk, .nb_blk_limit = 0, .tree_mode = false };
        }
        var blk_chunks: [2]mlx.mlx_array = @splat(.{ .ctx = null });
        defer for (&blk_chunks) |*bc| {
            if (bc.ctx != null) _ = mlx.mlx_array_free(bc.*);
        };
        var ch_idx: usize = 0;
        var c0: usize = 0;
        while (c0 < n_lanes) : (c0 += 8) {
            const c1: usize = @min(c0 + 8, n_lanes);
            const row0 = sel_lanes[c0].row_off;
            var sel_sub: [8]QsaSelectBatchLane = undefined;
            var ch_m: c_int = 0;
            for (0..c1 - c0) |bi| {
                sel_sub[bi] = sel_lanes[c0 + bi];
                sel_sub[bi].row_off -= row0;
                ch_m += sel_sub[bi].n_q;
            }
            const sc_c = try qsaScoreDecodeWithExtraBatch(q_idx_10, kraw_10, ikn, sc_lanes[c0..c1], ratio, rope_dims, rope_theta, eps, s);
            defer _ = mlx.mlx_array_free(sc_c);
            blk_chunks[ch_idx] = try qsaSelectTopBlocksBatch(sc_c, sel_sub[0 .. c1 - c0], ratio, block_topk, ch_m, s);
            ch_idx += 1;
        }
        const blk_vec = mlx.mlx_vector_array_new_data(&blk_chunks, ch_idx);
        defer _ = mlx.mlx_vector_array_free(blk_vec);
        var blk_all = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(blk_all);
        try mlx.check(mlx.mlx_concatenate_axis(&blk_all, blk_vec, 1, s));

        const out_10 = try qsaGatherSdpaTreeBatch(q_sdpa_10, nk_10, nv_10, blk_all, null, &tr_lanes, ratio, scale, s);
        defer _ = mlx.mlx_array_free(out_10);

        for ([_]usize{ 0, 7, 8, 9 }) |k| {
            const beg: c_int = @intCast(k * 2);
            const end: c_int = beg + 2;
            const nb_h = sc_lanes[k].nb_hist;
            var qs_k = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(qs_k);
            try mlx.check(mlx.mlx_slice(&qs_k, q_sdpa_10, &[_]c_int{ 0, 0, beg, 0 }, 4, &[_]c_int{ 1, hq, end, hd }, 4, &st4, 4, s));
            var nks_k = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(nks_k);
            try mlx.check(mlx.mlx_slice(&nks_k, nk_10, &[_]c_int{ 0, 0, beg, 0 }, 4, &[_]c_int{ 1, hkv, end, hd }, 4, &st4, 4, s));
            var nvs_k = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(nvs_k);
            try mlx.check(mlx.mlx_slice(&nvs_k, nv_10, &[_]c_int{ 0, 0, beg, 0 }, 4, &[_]c_int{ 1, hkv, end, hd }, 4, &st4, 4, s));
            var bl_k = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(bl_k);
            try mlx.check(mlx.mlx_slice(&bl_k, blk_all, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, end, block_topk }, 3, &st3, 3, s));
            const ref_10 = try qsaGatherSdpaTreeExact(qs_k, hks[k], hvs[k], nks_k, nvs_k, bl_k, null, nb_h * ratio, ratio, scale, 0, s);
            defer _ = mlx.mlx_array_free(ref_10);
            var got_10 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(got_10);
            try mlx.check(mlx.mlx_slice(&got_10, out_10, &[_]c_int{ 0, 0, beg, 0 }, 4, &[_]c_int{ 1, hq, end, hd }, 4, &st4, 4, s));
            try expectF32Close(alloc, got_10, ref_10, 0.0, 0.0, s);
        }
        std.debug.print("gpu-nax qsa batch verify parity (B=10 3-chunk): max_diff=0.0 -> ok\n", .{});
    }

    // Case D: B=16 single-dispatch score + select + tree/linear gather-SDPA (strided 4-chunk & no-stride 2-chunk) + 8x determinism.
    {
        const n_lanes: usize = 16;
        const ws = [_]c_int{ 4, 2, 4, 3, 4, 1, 4, 4, 3, 4, 2, 4, 4, 4, 4, 4 };
        var row_offs: [n_lanes]c_int = undefined;
        var m_tot: c_int = 0;
        for (0..n_lanes) |k| {
            row_offs[k] = m_tot;
            m_tot += ws[k];
        }

        const q_idx_16 = try testRandBf16(&[_]c_int{ 1, QSA_IDX_HEADS, m_tot, QSA_IDX_DIM }, 0x1610, s);
        defer _ = mlx.mlx_array_free(q_idx_16);
        const kraw_16 = try testRandBf16(&[_]c_int{ 1, m_tot, QSA_IDX_DIM }, 0x1611, s);
        defer _ = mlx.mlx_array_free(kraw_16);
        const q_sdpa_16 = try testRandBf16(&[_]c_int{ 1, hq, m_tot, hd }, 0x1612, s);
        defer _ = mlx.mlx_array_free(q_sdpa_16);
        const nk_16 = try testRandBf16(&[_]c_int{ 1, hkv, m_tot, hd }, 0x1613, s);
        defer _ = mlx.mlx_array_free(nk_16);
        const nv_16 = try testRandBf16(&[_]c_int{ 1, hkv, m_tot, hd }, 0x1614, s);
        defer _ = mlx.mlx_array_free(nv_16);

        var pools: [n_lanes]mlx.mlx_array = undefined;
        var tails: [n_lanes]?mlx.mlx_array = @splat(null);
        var gids: [n_lanes]?mlx.mlx_array = @splat(null);
        var vflags: [n_lanes]?mlx.mlx_array = @splat(null);
        var hks: [n_lanes]mlx.mlx_array = undefined;
        var hvs: [n_lanes]mlx.mlx_array = undefined;
        var hk_views: [n_lanes]mlx.mlx_array = undefined;
        var hv_views: [n_lanes]mlx.mlx_array = undefined;
        defer for (0..n_lanes) |k| {
            _ = mlx.mlx_array_free(pools[k]);
            if (tails[k]) |t| _ = mlx.mlx_array_free(t);
            if (gids[k]) |g| _ = mlx.mlx_array_free(g);
            if (vflags[k]) |v| _ = mlx.mlx_array_free(v);
            _ = mlx.mlx_array_free(hks[k]);
            _ = mlx.mlx_array_free(hvs[k]);
            _ = mlx.mlx_array_free(hk_views[k]);
            _ = mlx.mlx_array_free(hv_views[k]);
        };

        var p0s: [n_lanes]c_int = undefined;
        var cap_ks: [n_lanes]c_int = undefined;
        var n_htails: [n_lanes]c_int = undefined;
        var n_extras: [n_lanes]c_int = undefined;
        var sc_lanes: [n_lanes]QsaScoreBatchLane = undefined;
        var sel_lanes: [n_lanes]QsaSelectBatchLane = undefined;
        var tr_lanes_strided: [n_lanes]QsaTreeBatchLane = undefined;
        var tr_lanes_ns: [n_lanes]QsaTreeBatchLane = undefined;
        var tr_lanes_tree: [n_lanes]QsaTreeBatchLane = undefined;
        var anc_buf: [64]u32 = @splat(0);

        for (0..n_lanes) |k| {
            const nb_h: c_int = 520 + @as(c_int, @intCast(k)) * 7;
            const ht: c_int = @intCast(k % 4);
            const p0: c_int = nb_h * ratio + ht;
            const n_ex: c_int = if (k % 3 == 0) 0 else if (ht + ws[k] >= ratio) @divTrunc(ht + ws[k], ratio) else 1;
            p0s[k] = p0;
            n_htails[k] = ht;
            n_extras[k] = n_ex;

            const pool_full = try testRandBf16(&[_]c_int{ 1, nb_h + 8, QSA_IDX_DIM }, @intCast(0x1700 + k * 10), s);
            defer _ = mlx.mlx_array_free(pool_full);
            pools[k] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&pools[k], pool_full, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, nb_h, QSA_IDX_DIM }, 3, &st3, 3, s));

            if (ht > 0) {
                tails[k] = try testRandBf16(&[_]c_int{ 1, ht, QSA_IDX_DIM }, @intCast(0x1701 + k * 10), s);
            }
            if (n_ex > 0) {
                var gb: [8 * 16 * 4]i32 = @splat(0);
                var vb: [8 * 16]i32 = @splat(0);
                for (0..@intCast(n_ex)) |bi| {
                    for (0..@intCast(ws[k])) |r| {
                        const vi = bi * @as(usize, @intCast(ws[k])) + r;
                        const r_i: c_int = @intCast(r);
                        const b_need: c_int = @as(c_int, @intCast(bi + 1)) * ratio;
                        vb[vi] = if (ht + r_i + 1 >= b_need) 1 else 0;
                        for (0..4) |j| {
                            const pos_i: c_int = @as(c_int, @intCast(bi * 4 + j));
                            const clamped_pos: c_int = @min(pos_i, ht + r_i);
                            gb[vi * 4 + j] = clamped_pos;
                        }
                    }
                }
                gids[k] = mlx.mlx_array_new_data(&gb, &[_]c_int{n_ex * ws[k] * 4}, 1, .int32);
                vflags[k] = mlx.mlx_array_new_data(&vb, &[_]c_int{n_ex * ws[k]}, 1, .int32);
            }

            cap_ks[k] = p0 + 128;
            hks[k] = try testRandBf16(&[_]c_int{ 1, hkv, cap_ks[k], hd }, @intCast(0x1702 + k * 10), s);
            hvs[k] = try testRandBf16(&[_]c_int{ 1, hkv, cap_ks[k], hd }, @intCast(0x1703 + k * 10), s);
            hk_views[k] = try sliceKvTo(hks[k], p0, s);
            hv_views[k] = try sliceKvTo(hvs[k], p0, s);

            sc_lanes[k] = .{
                .row_off = row_offs[k],
                .n_q = ws[k],
                .pooled_k = pools[k],
                .tail_opt = tails[k],
                .gather_ids = gids[k],
                .vis_flags = vflags[k],
                .nb_hist = nb_h,
                .n_extra = n_ex,
                .n_htail = ht,
                .abs_blk0 = nb_h * ratio,
            };
            sel_lanes[k] = .{
                .row_off = row_offs[k],
                .n_q = ws[k],
                .nb = nb_h + n_ex,
                .offset = (nb_h + n_ex) * ratio,
            };
            const kb_k: c_int = @min(nb_h + n_ex, block_topk);
            const nb_lim: c_int = if (n_ex > 0) nb_h + n_ex else 0;
            tr_lanes_strided[k] = .{
                .row_off = row_offs[k],
                .q_len = ws[k],
                .hist_k = hk_views[k],
                .hist_v = hv_views[k],
                .p0 = p0,
                .kb = kb_k,
                .nb_blk_limit = nb_lim,
                .tree_mode = false,
                .kv_cap = 0,
            };
            tr_lanes_ns[k] = tr_lanes_strided[k];
            tr_lanes_ns[k].kv_cap = cap_ks[k];
            tr_lanes_tree[k] = tr_lanes_ns[k];
            tr_lanes_tree[k].tree_mode = true;
            for (0..@intCast(ws[k])) |r| {
                anc_buf[@as(usize, @intCast(row_offs[k])) + r] = (@as(u32, 1) << @intCast(r + 1)) - 1;
            }
        }

        const sc_16 = try qsaScoreDecodeWithExtraBatch(q_idx_16, kraw_16, ikn, &sc_lanes, ratio, rope_dims, rope_theta, eps, s);
        defer _ = mlx.mlx_array_free(sc_16);
        const blk_16 = try qsaSelectTopBlocksBatch(sc_16, &sel_lanes, ratio, block_topk, m_tot, s);
        defer _ = mlx.mlx_array_free(blk_16);
        const out_16_str = try qsaGatherSdpaTreeBatch(q_sdpa_16, nk_16, nv_16, blk_16, null, &tr_lanes_strided, ratio, scale, s);
        defer _ = mlx.mlx_array_free(out_16_str);
        const out_16_ns = try qsaGatherSdpaTreeBatch(q_sdpa_16, nk_16, nv_16, blk_16, null, &tr_lanes_ns, ratio, scale, s);
        defer _ = mlx.mlx_array_free(out_16_ns);
        const anc_16 = mlx.mlx_array_new_data(&anc_buf, &[_]c_int{m_tot}, 1, .uint32);
        defer _ = mlx.mlx_array_free(anc_16);
        const out_16_tree = try qsaGatherSdpaTreeBatch(q_sdpa_16, nk_16, nv_16, blk_16, anc_16, &tr_lanes_tree, ratio, scale, s);
        defer _ = mlx.mlx_array_free(out_16_tree);

        for (0..n_lanes) |k| {
            const beg = row_offs[k];
            const end = beg + ws[k];
            const nb_h = sc_lanes[k].nb_hist;

            var q_k = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_k);
            try mlx.check(mlx.mlx_slice(&q_k, q_idx_16, &[_]c_int{ 0, 0, beg, 0 }, 4, &[_]c_int{ 1, QSA_IDX_HEADS, end, QSA_IDX_DIM }, 4, &st4, 4, s));
            var kr_k = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(kr_k);
            try mlx.check(mlx.mlx_slice(&kr_k, kraw_16, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, end, QSA_IDX_DIM }, 3, &st3, 3, s));
            const ref_sc = if (n_extras[k] > 0)
                try qsaScoreDecodeWithExtra(q_k, pools[k], tails[k], kr_k, ikn, gids[k].?, vflags[k].?, ws[k], nb_h, n_extras[k], ratio, n_htails[k], rope_dims, nb_h * ratio, rope_theta, eps, s)
            else
                try qsaScoreFused(q_k, pools[k], s);
            defer _ = mlx.mlx_array_free(ref_sc);
            const ref_blk = try qsaSelectTopBlocks(ref_sc, (nb_h + n_extras[k]) * ratio, ws[k], nb_h + n_extras[k], ratio, block_topk, s);
            defer _ = mlx.mlx_array_free(ref_blk);

            var got_sc_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(got_sc_sl);
            try mlx.check(mlx.mlx_slice(&got_sc_sl, sc_16, &[_]c_int{ @intCast(k), 0, 0 }, 3, &[_]c_int{ @intCast(k + 1), ws[k], nb_h + n_extras[k] }, 3, &st3, 3, s));
            {
                const gs_h = try readHostF32(alloc, got_sc_sl, s);
                defer alloc.free(gs_h);
                const rs_h = try readHostF32(alloc, ref_sc, s);
                defer alloc.free(rs_h);
                try std.testing.expectEqual(rs_h.len, gs_h.len);
                for (gs_h, rs_h) |gv, rv| {
                    if (std.math.isNegativeInf(gv) and std.math.isNegativeInf(rv)) continue;
                    try std.testing.expectEqual(@as(u32, @bitCast(rv)), @as(u32, @bitCast(gv)));
                }
            }

            var got_blk_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(got_blk_sl);
            try mlx.check(mlx.mlx_slice(&got_blk_sl, blk_16, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, end, block_topk }, 3, &st3, 3, s));
            const gb_h = try readHostI32(alloc, got_blk_sl, s);
            defer alloc.free(gb_h);
            const rb_h = try readHostI32(alloc, ref_blk, s);
            defer alloc.free(rb_h);
            try std.testing.expectEqualSlices(i32, rb_h, gb_h);

            var qs_k = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(qs_k);
            try mlx.check(mlx.mlx_slice(&qs_k, q_sdpa_16, &[_]c_int{ 0, 0, beg, 0 }, 4, &[_]c_int{ 1, hq, end, hd }, 4, &st4, 4, s));
            var nks_k = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(nks_k);
            try mlx.check(mlx.mlx_slice(&nks_k, nk_16, &[_]c_int{ 0, 0, beg, 0 }, 4, &[_]c_int{ 1, hkv, end, hd }, 4, &st4, 4, s));
            var nvs_k = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(nvs_k);
            try mlx.check(mlx.mlx_slice(&nvs_k, nv_16, &[_]c_int{ 0, 0, beg, 0 }, 4, &[_]c_int{ 1, hkv, end, hd }, 4, &st4, 4, s));
            const ref_lin = try qsaGatherSdpaTreeExact(qs_k, hk_views[k], hv_views[k], nks_k, nvs_k, ref_blk, null, p0s[k], ratio, scale, 0, s);
            defer _ = mlx.mlx_array_free(ref_lin);

            var got_str_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(got_str_sl);
            try mlx.check(mlx.mlx_slice(&got_str_sl, out_16_str, &[_]c_int{ 0, 0, beg, 0 }, 4, &[_]c_int{ 1, hq, end, hd }, 4, &st4, 4, s));
            try expectF32Close(alloc, got_str_sl, ref_lin, if (ws[k] == 1) 1e-4 else 0.0, if (ws[k] == 1) 1e-3 else 0.0, s);

            var got_ns_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(got_ns_sl);
            try mlx.check(mlx.mlx_slice(&got_ns_sl, out_16_ns, &[_]c_int{ 0, 0, beg, 0 }, 4, &[_]c_int{ 1, hq, end, hd }, 4, &st4, 4, s));
            try expectF32Close(alloc, got_ns_sl, ref_lin, if (ws[k] == 1) 1e-4 else 0.0, if (ws[k] == 1) 1e-3 else 0.0, s);

            const anc_k = mlx.mlx_array_new_data(&anc_buf[@intCast(beg)], &[_]c_int{ws[k]}, 1, .uint32);
            defer _ = mlx.mlx_array_free(anc_k);
            const ref_tr = try qsaGatherSdpaTreeExact(qs_k, hk_views[k], hv_views[k], nks_k, nvs_k, ref_blk, anc_k, p0s[k], ratio, scale, tr_lanes_tree[k].nb_blk_limit, s);
            defer _ = mlx.mlx_array_free(ref_tr);
            var got_tr_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(got_tr_sl);
            try mlx.check(mlx.mlx_slice(&got_tr_sl, out_16_tree, &[_]c_int{ 0, 0, beg, 0 }, 4, &[_]c_int{ 1, hq, end, hd }, 4, &st4, 4, s));
            try expectF32Close(alloc, got_tr_sl, ref_tr, if (ws[k] == 1) 1e-4 else 0.0, if (ws[k] == 1) 1e-3 else 0.0, s);
        }

        // 8x bit-exact determinism repeat at B=16 across score (valid slice per lane), select, and tree gather-SDPA.
        var ref_sc_slices: [n_lanes][]f32 = undefined;
        @memset(&ref_sc_slices, &.{});
        defer for (ref_sc_slices) |sl| if (sl.len > 0) alloc.free(sl);
        for (0..n_lanes) |k| {
            var sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sl);
            try mlx.check(mlx.mlx_slice(&sl, sc_16, &[_]c_int{ @intCast(k), 0, 0 }, 3, &[_]c_int{ @intCast(k + 1), ws[k], sc_lanes[k].nb_hist + n_extras[k] }, 3, &st3, 3, s));
            ref_sc_slices[k] = try readHostF32(alloc, sl, s);
        }
        const ref_blk0 = try readHostI32(alloc, blk_16, s);
        defer alloc.free(ref_blk0);
        const ref_out0 = try readHostF32(alloc, out_16_tree, s);
        defer alloc.free(ref_out0);
        for (0..8) |_| {
            const sc_r = try qsaScoreDecodeWithExtraBatch(q_idx_16, kraw_16, ikn, &sc_lanes, ratio, rope_dims, rope_theta, eps, s);
            defer _ = mlx.mlx_array_free(sc_r);
            const blk_r = try qsaSelectTopBlocksBatch(sc_r, &sel_lanes, ratio, block_topk, m_tot, s);
            defer _ = mlx.mlx_array_free(blk_r);
            const out_r = try qsaGatherSdpaTreeBatch(q_sdpa_16, nk_16, nv_16, blk_r, anc_16, &tr_lanes_tree, ratio, scale, s);
            defer _ = mlx.mlx_array_free(out_r);

            for (0..n_lanes) |k| {
                var sl = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(sl);
                try mlx.check(mlx.mlx_slice(&sl, sc_r, &[_]c_int{ @intCast(k), 0, 0 }, 3, &[_]c_int{ @intCast(k + 1), ws[k], sc_lanes[k].nb_hist + n_extras[k] }, 3, &st3, 3, s));
                const got_sc_k = try readHostF32(alloc, sl, s);
                defer alloc.free(got_sc_k);
                for (ref_sc_slices[k], got_sc_k) |rv, gv| try std.testing.expectEqual(@as(u32, @bitCast(rv)), @as(u32, @bitCast(gv)));
            }

            const got_blk_r = try readHostI32(alloc, blk_r, s);
            defer alloc.free(got_blk_r);
            try std.testing.expectEqualSlices(i32, ref_blk0, got_blk_r);

            const got_out_r = try readHostF32(alloc, out_r, s);
            defer alloc.free(got_out_r);
            for (ref_out0, got_out_r) |rv, gv| try std.testing.expectEqual(@as(u32, @bitCast(rv)), @as(u32, @bitCast(gv)));
        }
        std.debug.print("gpu-nax qsa batch verify parity (B=16 single-disp score/select + 2-chunk ns / 4-chunk strided SDPA + 8x det): max_diff=0.0 -> ok\n", .{});
    }
}

test "gpu-nax: qsa batch verify parity" {
    mlx.installErrorHandler();
    if (mlx.noGpuBackend() or !sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    try runBatchVerifyParityTests(mlx.gpuStream());
}

fn maxAbsDiffF32(alloc: std.mem.Allocator, a_arr: mlx.mlx_array, b_arr: mlx.mlx_array, stream: mlx.mlx_stream) !f32 {
    const a_h = try readHostF32(alloc, a_arr, stream);
    defer alloc.free(a_h);
    const b_h = try readHostF32(alloc, b_arr, stream);
    defer alloc.free(b_h);
    if (a_h.len != b_h.len) return error.ParityShapeMismatch;
    var max_d: f32 = 0.0;
    for (a_h, b_h) |av, bv| {
        if (!std.math.isFinite(av) or !std.math.isFinite(bv)) return error.ParityNonFinite;
        const d = @abs(av - bv);
        if (d > max_d) max_d = d;
    }
    return max_d;
}

/// Parity tests for Wave 4Z-B QSA optimizations:
///   1) `qsaPoolNormRopeQuant` vs reference f32 mean -> bf16 -> rmsNorm -> RoPE + `quantRows`
///   2) `TNX_QSA_K21_MIRROR=1` vs `0` (`K21_MODE=11`) 0-ULP bit-exactness
///   3) `denseCausalSdpaPrefillI8` on `prefix_len=2052` vs reference dense causal attention
pub fn runWave4zQsaParity(st: mlx.mlx_stream) !void {
    if (!mlx.streamIsGpu(st) or !sdk.mlx_device.naxAvailable()) return;
    const alloc = std.heap.c_allocator;

    // 1. qsaPoolNormRopeQuant parity (contiguous & strided slice, nb_cached=0 & 137).
    {
        const n_new: c_int = 65;
        const ratio_p: c_int = 4;
        const rope_dims: c_int = 64;
        const rope_theta: f32 = 10000000.0;
        const eps: f32 = 1e-6;
        const rope_base = mlx.mlx_optional_float{ .value = rope_theta, .has_value = true };
        const none_freqs = mlx.mlx_array{ .ctx = null };

        // Keep idx_k_norm in ~[0.25, 0.75] (matching model weights) so 1 bf16 ULP stays <= 7.8e-3 < 1e-2.
        const kn_raw = try testRandBf16(&[_]c_int{QSA_IDX_DIM}, 0x4E10, st);
        defer _ = mlx.mlx_array_free(kn_raw);
        const kn_s = mlx.mlx_array_new_float(0.15);
        defer _ = mlx.mlx_array_free(kn_s);
        const kn_b = mlx.mlx_array_new_float(0.5);
        defer _ = mlx.mlx_array_free(kn_b);
        var kn_scaled = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(kn_scaled);
        try mlx.check(mlx.mlx_multiply(&kn_scaled, kn_raw, kn_s, st));
        var kn_shifted = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(kn_shifted);
        try mlx.check(mlx.mlx_add(&kn_shifted, kn_scaled, kn_b, st));
        var idx_k_norm = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(idx_k_norm);
        try mlx.check(mlx.mlx_astype(&idx_k_norm, kn_shifted, .bfloat16, st));

        const qk_big = try testRandBf16(&[_]c_int{ 1, n_new * ratio_p + 3, 640 }, 0x4E11, st);
        defer _ = mlx.mlx_array_free(qk_big);
        const st3 = [_]c_int{ 1, 1, 1 };
        var k_strided = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_strided);
        try mlx.check(mlx.mlx_slice(&k_strided, qk_big, &[_]c_int{ 0, 0, 512 }, 3, &[_]c_int{ 1, n_new * ratio_p, 640 }, 3, &st3, 3, st));
        const k_contig = try testRandBf16(&[_]c_int{ 1, n_new * ratio_p, QSA_IDX_DIM }, 0x4E12, st);
        defer _ = mlx.mlx_array_free(k_contig);

        const cases = [_]struct { k: mlx.mlx_array, nb_cached: c_int, label: []const u8 }{
            .{ .k = k_contig, .nb_cached = 0, .label = "contig_off0" },
            .{ .k = k_strided, .nb_cached = 137, .label = "strided_off137" },
        };
        for (cases) |cs| {
            const got = try qsaPoolNormRopeQuant(cs.k, idx_k_norm, n_new, cs.nb_cached, rope_dims, rope_theta, eps, st);
            defer {
                _ = mlx.mlx_array_free(got.pooled);
                _ = mlx.mlx_array_free(got.pooled_q);
                _ = mlx.mlx_array_free(got.pooled_s);
            }

            const gsh_p = mlx.getShape(got.pooled);
            const gsh_q = mlx.getShape(got.pooled_q);
            const gsh_s = mlx.getShape(got.pooled_s);
            if (gsh_p.len != 3 or gsh_p[0] != 1 or gsh_p[1] != n_new or gsh_p[2] != QSA_IDX_DIM or
                gsh_q.len != 3 or gsh_q[0] != 1 or gsh_q[1] != n_new or gsh_q[2] != QSA_IDX_DIM or
                gsh_s.len != 3 or gsh_s[0] != 1 or gsh_s[1] != 1 or gsh_s[2] != n_new)
            {
                std.debug.print("gpu-nax wave4z qsaPoolNormRopeQuant shape FAIL ({s})\n", .{cs.label});
                return error.ParityShapeMismatch;
            }

            // Reference: f32 mean -> bf16 -> rmsNorm -> RoPE(scale=4.0, offset=nb_cached) + quantRows.
            var kb4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(kb4);
            try mlx.check(mlx.mlx_reshape(&kb4, cs.k, &[_]c_int{ 1, n_new, ratio_p, QSA_IDX_DIM }, 4, st));
            var kf32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(kf32);
            try mlx.check(mlx.mlx_astype(&kf32, kb4, .float32, st));
            var mean32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(mean32);
            try mlx.check(mlx.mlx_mean_axis(&mean32, kf32, 2, false, st));
            var mean_bf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(mean_bf);
            try mlx.check(mlx.mlx_astype(&mean_bf, mean32, .bfloat16, st));
            var normed = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(normed);
            try mlx.check(mlx.mlx_fast_rms_norm(&normed, mean_bf, idx_k_norm, eps, st));
            var pn4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(pn4);
            try mlx.check(mlx.mlx_expand_dims(&pn4, normed, 1, st));
            var roped4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(roped4);
            try mlx.check(mlx.mlx_fast_rope(&roped4, pn4, rope_dims, false, rope_base, @floatFromInt(ratio_p), cs.nb_cached, none_freqs, st));
            var ref_pooled = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ref_pooled);
            try mlx.check(mlx.mlx_reshape(&ref_pooled, roped4, &[_]c_int{ 1, n_new, QSA_IDX_DIM }, 3, st));

            const cos_bf = try cosineF32(alloc, got.pooled, ref_pooled, st);
            const md_bf = try maxAbsDiffF32(alloc, got.pooled, ref_pooled, st);
            if (cos_bf < 0.99999 or md_bf > 0.032) {
                std.debug.print("gpu-nax wave4z qsaPoolNormRopeQuant bf16 FAIL ({s}): cos={d:.7} max_diff={d:.6}\n", .{ cs.label, cos_bf, md_bf });
                return error.ParityTestFailed;
            }

            // Exact quant consistency on emitted bf16 pooled keys.
            const exact_pq = try qsaQuantPooledK(got.pooled, st);
            defer {
                _ = mlx.mlx_array_free(exact_pq[0]);
                _ = mlx.mlx_array_free(exact_pq[1]);
            }
            var got_s_1d = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(got_s_1d);
            try mlx.check(mlx.mlx_reshape(&got_s_1d, got.pooled_s, &[_]c_int{n_new}, 1, st));
            try expectF32Close(alloc, got.pooled_q, exact_pq[0], 0.0, 0.0, st);
            try expectF32Close(alloc, got_s_1d, exact_pq[1], 1e-7, 1e-6, st);

            // Reference quant comparison.
            const ref_pq = try qsaQuantPooledK(ref_pooled, st);
            defer {
                _ = mlx.mlx_array_free(ref_pq[0]);
                _ = mlx.mlx_array_free(ref_pq[1]);
            }
            const cos_sc = try cosineF32(alloc, got_s_1d, ref_pq[1], st);
            const md_sc = try maxAbsDiffF32(alloc, got_s_1d, ref_pq[1], st);
            if (cos_sc < 0.99999 or md_sc > 1e-3) {
                std.debug.print("gpu-nax wave4z qsaPoolNormRopeQuant scale FAIL ({s}): cos={d:.7} max_diff={d:.6}\n", .{ cs.label, cos_sc, md_sc });
                return error.ParityTestFailed;
            }
            var gs_3d = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(gs_3d);
            try mlx.check(mlx.mlx_reshape(&gs_3d, got.pooled_s, &[_]c_int{ 1, n_new, 1 }, 3, st));
            var gq_f = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(gq_f);
            try mlx.check(mlx.mlx_astype(&gq_f, got.pooled_q, .float32, st));
            var g_deq = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(g_deq);
            try mlx.check(mlx.mlx_multiply(&g_deq, gq_f, gs_3d, st));

            var rs_3d = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(rs_3d);
            try mlx.check(mlx.mlx_reshape(&rs_3d, ref_pq[1], &[_]c_int{ 1, n_new, 1 }, 3, st));
            var rq_f = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(rq_f);
            try mlx.check(mlx.mlx_astype(&rq_f, ref_pq[0], .float32, st));
            var r_deq = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(r_deq);
            try mlx.check(mlx.mlx_multiply(&r_deq, rq_f, rs_3d, st));
            const cos_deq = try cosineF32(alloc, g_deq, r_deq, st);
            if (cos_deq < 0.9999) {
                std.debug.print("gpu-nax wave4z qsaPoolNormRopeQuant dequant FAIL ({s}): cos={d:.7}\n", .{ cs.label, cos_deq });
                return error.ParityTestFailed;
            }
        }
        std.debug.print("gpu-nax wave4z qsaPoolNormRopeQuant parity (contig+strided, cos>=0.99999, max_diff<=0.032, exact int8/scale): ok\n", .{});
    }

    // 2. TNX_QSA_K21_MIRROR=1 vs 0 (K21_MODE=11) 0-ULP bit-exact parity.
    {
        const hq: c_int = 16;
        const hkv: c_int = 2;
        const hd: c_int = QSA_HEAD_DIM;
        const ratio_m: c_int = 4;
        const scale_m: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        const k_len_m: c_int = 2048;
        const nb_m: c_int = @divTrunc(k_len_m, ratio_m);
        const k_m = try testRandBf16(&[_]c_int{ 1, hkv, k_len_m, hd }, 0x4E21, st);
        defer _ = mlx.mlx_array_free(k_m);
        const v_m = try testRandBf16(&[_]c_int{ 1, hkv, k_len_m, hd }, 0x4E22, st);
        defer _ = mlx.mlx_array_free(v_m);

        for ([_]struct { s_len: c_int, off: c_int, topk: c_int }{
            .{ .s_len = 128, .off = 512, .topk = 128 },
            .{ .s_len = 65, .off = 1024, .topk = 256 },
            .{ .s_len = 135, .off = k_len_m - 135, .topk = 512 },
        }) |mc| {
            const q_m = try testRandBf16(&[_]c_int{ 1, hq, mc.s_len, hd }, @intCast(0x4E30 + mc.s_len), st);
            defer _ = mlx.mlx_array_free(q_m);
            const blk_m = try makeCorrelatedBlocks(alloc, mc.s_len, mc.off, nb_m, ratio_m, mc.topk, 128, @intCast(0x4E40 + mc.s_len));
            defer _ = mlx.mlx_array_free(blk_m);

            const out0 = try qsaGatherSdpaPrefillI8K21ModeMirror(q_m, k_m, v_m, blk_m, mc.off, ratio_m, scale_m, true, 11, false, st);
            defer _ = mlx.mlx_array_free(out0);
            const out1 = try qsaGatherSdpaPrefillI8K21ModeMirror(q_m, k_m, v_m, blk_m, mc.off, ratio_m, scale_m, true, 11, true, st);
            defer _ = mlx.mlx_array_free(out1);
            try expectF32Close(alloc, out1, out0, 0.0, 0.0, st);
        }
        std.debug.print("gpu-nax wave4z K21_MODE=11 K21_MIRROR=1 vs 0 parity (S=128/65/135, 0-ULP bit-exact): ok\n", .{});
    }

    // 3. denseCausalSdpaPrefillI8 on prefix_len=2052 vs reference dense causal SDPA (cos >= 0.999) + 0-ULP slice vs contig.
    {
        const hq: c_int = 16;
        const hkv: c_int = 2;
        const hd: c_int = QSA_HEAD_DIM;
        const prefix_len: c_int = 2052;
        const full_len: c_int = 4096;
        const scale_d: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

        const q_pre = try testRandBf16(&[_]c_int{ 1, hq, prefix_len, hd }, 0x4E51, st);
        defer _ = mlx.mlx_array_free(q_pre);
        const k_full = try testRandBf16(&[_]c_int{ 1, hkv, full_len, hd }, 0x4E52, st);
        defer _ = mlx.mlx_array_free(k_full);
        const v_full = try testRandBf16(&[_]c_int{ 1, hkv, full_len, hd }, 0x4E53, st);
        defer _ = mlx.mlx_array_free(v_full);
        const st4 = [_]c_int{ 1, 1, 1, 1 };
        var k_pre = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_pre);
        var v_pre = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v_pre);
        try mlx.check(mlx.mlx_slice(&k_pre, k_full, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, hkv, prefix_len, hd }, 4, &st4, 4, st));
        try mlx.check(mlx.mlx_slice(&v_pre, v_full, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, hkv, prefix_len, hd }, 4, &st4, 4, st));

        const ref_pre = try qsaDenseCausalSdpaRef(alloc, q_pre, k_pre, v_pre, 0, scale_d, st);
        defer _ = mlx.mlx_array_free(ref_pre);

        const got_def = (try denseCausalSdpaPrefillI8(q_pre, k_pre, v_pre, 0, scale_d, st)) orelse return error.ParityTestFailed;
        defer _ = mlx.mlx_array_free(got_def);
        const cos_def = try cosineF32(alloc, got_def, ref_pre, st);
        if (cos_def < 0.999) {
            std.debug.print("gpu-nax wave4z denseCausalSdpaPrefillI8(S=2052) FAIL cos={d:.6}\n", .{cos_def});
            return error.ParityTestFailed;
        }

        var k_pre_c = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_pre_c);
        var v_pre_c = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v_pre_c);
        try mlx.check(mlx.mlx_contiguous(&k_pre_c, k_pre, true, st));
        try mlx.check(mlx.mlx_contiguous(&v_pre_c, v_pre, true, st));
        const got_def_c = (try denseCausalSdpaPrefillI8(q_pre, k_pre_c, v_pre_c, 0, scale_d, st)) orelse return error.ParityTestFailed;
        defer _ = mlx.mlx_array_free(got_def_c);
        try expectF32Close(alloc, got_def, got_def_c, 0.0, 0.0, st);

        const got_m3 = (try denseCausalSdpaPrefillI8WithMode(q_pre, k_pre, v_pre, 0, scale_d, false, null, 3, st)) orelse return error.ParityTestFailed;
        defer _ = mlx.mlx_array_free(got_m3);
        const cos_m3 = try cosineF32(alloc, got_m3, ref_pre, st);
        if (cos_m3 < 0.999) {
            std.debug.print("gpu-nax wave4z denseCausalSdpaPrefillI8(S=2052, K27_MODE=3) FAIL cos={d:.6}\n", .{cos_m3});
            return error.ParityTestFailed;
        }
        std.debug.print("gpu-nax wave4z denseCausalSdpaPrefillI8 prefix_len=2052 parity: cos_def={d:.6} cos_m3={d:.6} -> ok\n", .{ cos_def, cos_m3 });
    }
}

test "gpu-nax: wave4z qsa parity" {
    mlx.installErrorHandler();
    if (mlx.noGpuBackend() or !sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    try runWave4zQsaParity(mlx.gpuStream());
}

/// Parity tests for Wave 5B QSA optimizations:
///   1) `K21_MODE=19` vs `K21_MODE=11` (0-ULP `maxAbsDiff == 0.0` + 8x repeat 0-ULP, `K26_QUANT_Q=1`, `S=257` & `S=1024`, `K21_MIRROR=1`)
///   2) `K21_MODE=20` vs `K21_MODE=11` (`cos >= 0.9999`, `maxAbsDiff <= 2e-2` + 8x repeat 0-ULP)
///   3) `K21_MODE=15 + BLK_KV_VEC=1 + K21_MIRROR=1` vs `K21_MODE=11` (0-ULP `maxAbsDiff == 0.0`)
pub fn runWave5bQsaParity(st: mlx.mlx_stream) !void {
    if (!mlx.streamIsGpu(st) or !sdk.mlx_device.naxAvailable()) return;
    const alloc = std.heap.c_allocator;

    const hq: c_int = 16;
    const hkv: c_int = 2;
    const hd: c_int = QSA_HEAD_DIM;
    const ratio_p: c_int = 4;
    const rope_dims: c_int = 64;
    const rope_theta: f32 = 10000000.0;
    const eps: f32 = 1e-6;
    const scale_p: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    const qw = try testRandBf16(&[_]c_int{hd}, 0x5B01, st);
    defer _ = mlx.mlx_array_free(qw);
    const kw = try testRandBf16(&[_]c_int{hd}, 0x5B02, st);
    defer _ = mlx.mlx_array_free(kw);

    const cases = [_]struct {
        s_len: c_int,
        off: c_int,
        topk: c_int,
        shared: c_int,
        paired_ovr: ?bool,
        seed: u64,
        label: []const u8,
    }{
        .{ .s_len = 257, .off = 1024, .topk = 128, .shared = 128, .paired_ovr = true, .seed = 0x5B10, .label = "S=257_paired" },
        .{ .s_len = 1024, .off = 2048, .topk = 640, .shared = 640, .paired_ovr = true, .seed = 0x5B20, .label = "S=1024_multichunk" },
        .{ .s_len = 257, .off = 1024, .topk = 128, .shared = 0, .paired_ovr = null, .seed = 0x5B30, .label = "S=257_adaptive_single" },
    };

    for (cases) |cs| {
        const q_proj = try testRandBf16(&[_]c_int{ 1, cs.s_len, hq * hd * 2 }, cs.seed + 1, st);
        defer _ = mlx.mlx_array_free(q_proj);
        const k_proj = try testRandBf16(&[_]c_int{ 1, cs.s_len, hkv * hd }, cs.seed + 2, st);
        defer _ = mlx.mlx_array_free(k_proj);
        const v_proj = try testRandBf16(&[_]c_int{ 1, cs.s_len, hkv * hd }, cs.seed + 3, st);
        defer _ = mlx.mlx_array_free(v_proj);

        var prep = (try attnPrefillQkvPrepQuantMode(q_proj, k_proj, v_proj, qw, kw, hq, hkv, cs.s_len, cs.off, rope_dims, rope_theta, eps, false, st)) orelse return error.ParityTestFailed;
        defer prep.deinit();

        const k_hist = try testRandBf16(&[_]c_int{ 1, hkv, cs.off, hd }, cs.seed + 4, st);
        defer _ = mlx.mlx_array_free(k_hist);
        const v_hist = try testRandBf16(&[_]c_int{ 1, hkv, cs.off, hd }, cs.seed + 5, st);
        defer _ = mlx.mlx_array_free(v_hist);

        const k_parts = [_]mlx.mlx_array{ k_hist, prep.k_rope };
        const kv_vec_k = mlx.mlx_vector_array_new_data(&k_parts, k_parts.len);
        defer _ = mlx.mlx_vector_array_free(kv_vec_k);
        var k_full = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_full);
        try mlx.check(mlx.mlx_concatenate_axis(&k_full, kv_vec_k, 2, st));

        const v_parts = [_]mlx.mlx_array{ v_hist, prep.v_t };
        const kv_vec_v = mlx.mlx_vector_array_new_data(&v_parts, v_parts.len);
        defer _ = mlx.mlx_vector_array_free(kv_vec_v);
        var v_full = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v_full);
        try mlx.check(mlx.mlx_concatenate_axis(&v_full, kv_vec_v, 2, st));

        const kv_len = cs.off + cs.s_len;
        const nb = @divTrunc(kv_len, ratio_p);
        const blk = try makeCorrelatedBlocks(alloc, cs.s_len, cs.off, nb, ratio_p, cs.topk, cs.shared, cs.seed + 6);
        defer _ = mlx.mlx_array_free(blk);

        // Baseline: K21_MODE=11 (BLK_KV_VEC=0, K21_MIRROR=0).
        const out_m11 = try qsaGatherSdpaPrefillI8PrequantWithMode(prep.q_q, prep.q_s, k_full, v_full, blk, cs.off, ratio_p, scale_p, cs.paired_ovr, 11, false, false, null, st);
        defer _ = mlx.mlx_array_free(out_m11);

        // 1. K21_MODE=19 vs K21_MODE=11: 0-ULP maxAbsDiff == 0.0 + 8x repeat 0-ULP.
        const out_m19 = try qsaGatherSdpaPrefillI8PrequantWithMode(prep.q_q, prep.q_s, k_full, v_full, blk, cs.off, ratio_p, scale_p, cs.paired_ovr, 19, null, null, null, st);
        defer _ = mlx.mlx_array_free(out_m19);
        const md_19 = try maxAbsDiffF32(alloc, out_m19, out_m11, st);
        if (md_19 != 0.0) {
            std.debug.print("gpu-nax wave5b K21_MODE=19 vs 11 FAIL ({s}): max_diff={d:.8}\n", .{ cs.label, md_19 });
            return error.ParityToleranceExceeded;
        }
        const ref19_h = try readHostF32(alloc, out_m19, st);
        defer alloc.free(ref19_h);
        for (0..8) |_| {
            const rep19 = try qsaGatherSdpaPrefillI8PrequantWithMode(prep.q_q, prep.q_s, k_full, v_full, blk, cs.off, ratio_p, scale_p, cs.paired_ovr, 19, null, null, null, st);
            defer _ = mlx.mlx_array_free(rep19);
            const rep19_h = try readHostF32(alloc, rep19, st);
            defer alloc.free(rep19_h);
            for (ref19_h, rep19_h) |rv, gv| try std.testing.expectEqual(@as(u32, @bitCast(rv)), @as(u32, @bitCast(gv)));
        }

        // 2. K21_MODE=20 vs K21_MODE=11: cos >= 0.9999, maxAbsDiff <= 2e-2 + 8x repeat 0-ULP.
        const out_m20 = try qsaGatherSdpaPrefillI8PrequantWithMode(prep.q_q, prep.q_s, k_full, v_full, blk, cs.off, ratio_p, scale_p, cs.paired_ovr, 20, null, null, null, st);
        defer _ = mlx.mlx_array_free(out_m20);
        const cos_20 = try cosineF32(alloc, out_m20, out_m11, st);
        const md_20 = try maxAbsDiffF32(alloc, out_m20, out_m11, st);
        if (cos_20 < 0.9999 or md_20 > 2e-2) {
            std.debug.print("gpu-nax wave5b K21_MODE=20 vs 11 FAIL ({s}): cos={d:.6} max_diff={d:.6}\n", .{ cs.label, cos_20, md_20 });
            return error.ParityTestFailed;
        }
        const ref20_h = try readHostF32(alloc, out_m20, st);
        defer alloc.free(ref20_h);
        for (0..8) |_| {
            const rep20 = try qsaGatherSdpaPrefillI8PrequantWithMode(prep.q_q, prep.q_s, k_full, v_full, blk, cs.off, ratio_p, scale_p, cs.paired_ovr, 20, null, null, null, st);
            defer _ = mlx.mlx_array_free(rep20);
            const rep20_h = try readHostF32(alloc, rep20, st);
            defer alloc.free(rep20_h);
            for (ref20_h, rep20_h) |rv, gv| try std.testing.expectEqual(@as(u32, @bitCast(rv)), @as(u32, @bitCast(gv)));
        }

        // 3. K21_MODE=15 + BLK_KV_VEC=1 + K21_MIRROR=1 vs K21_MODE=11: 0-ULP maxAbsDiff == 0.0.
        const out_m15 = try qsaGatherSdpaPrefillI8PrequantWithMode(prep.q_q, prep.q_s, k_full, v_full, blk, cs.off, ratio_p, scale_p, cs.paired_ovr, 15, true, true, null, st);
        defer _ = mlx.mlx_array_free(out_m15);
        const md_15 = try maxAbsDiffF32(alloc, out_m15, out_m11, st);
        if (md_15 != 0.0) {
            std.debug.print("gpu-nax wave5b K21_MODE=15+VEC+MIRROR vs 11 FAIL ({s}): max_diff={d:.8}\n", .{ cs.label, md_15 });
            return error.ParityToleranceExceeded;
        }

        std.debug.print("gpu-nax wave5b QSA parity ({s}): M19=0-ULP(8x), M20(cos={d:.6},md={d:.5},8x), M15+vec+mirror=0-ULP -> ok\n", .{ cs.label, cos_20, md_20 });
    }
}

test "gpu-nax: wave5b qsa parity" {
    mlx.installErrorHandler();
    if (mlx.noGpuBackend() or !sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    try runWave5bQsaParity(mlx.gpuStream());
}

fn makeLaneOverlapBlocks(
    alloc: std.mem.Allocator,
    n_lanes: usize,
    w_len: c_int,
    p0s: []const c_int,
    nb_lims: []const c_int,
    ratio: c_int,
    kb: c_int,
    shared_per_lane: c_int,
    seed: u64,
) !mlx.mlx_array {
    const w_u: usize = @intCast(w_len);
    const kb_u: usize = @intCast(kb);
    const m_tot_u: usize = n_lanes * w_u;
    const buf = try alloc.alloc(i32, m_tot_u * kb_u);
    defer alloc.free(buf);
    @memset(buf, QSA_SENTINEL);

    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const max_nb: usize = 4096;
    const used = try alloc.alloc(u8, max_nb);
    defer alloc.free(used);
    const shared_tmp = try alloc.alloc(i32, kb_u);
    defer alloc.free(shared_tmp);

    for (0..n_lanes) |li| {
        const nb_avail_i: c_int = if (nb_lims[li] > 0) nb_lims[li] else @divTrunc(p0s[li], ratio);
        const nb_avail: usize = @intCast(@min(nb_avail_i, @as(c_int, @intCast(max_nb))));
        const take: usize = @min(kb_u, nb_avail);
        const n_sh: usize = @min(take, @as(usize, @intCast(@max(0, shared_per_lane))));

        @memset(used[0..nb_avail], 0);
        var sh_cnt: usize = 0;
        while (sh_cnt < n_sh) {
            const pick = rnd.uintLessThan(usize, nb_avail);
            if (used[pick] == 0) {
                used[pick] = 1;
                shared_tmp[sh_cnt] = @intCast(pick);
                sh_cnt += 1;
            }
        }

        for (0..w_u) |wi| {
            const row = buf[(li * w_u + wi) * kb_u ..][0..kb_u];
            @memset(used[0..nb_avail], 0);
            for (0..sh_cnt) |j| {
                const b_val = shared_tmp[j];
                row[j] = b_val;
                used[@intCast(b_val)] = 1;
            }
            var cnt = sh_cnt;
            while (cnt < take) {
                const pick = rnd.uintLessThan(usize, nb_avail);
                if (used[pick] == 0) {
                    used[pick] = 1;
                    row[cnt] = @intCast(pick);
                    cnt += 1;
                }
            }
            std.mem.sort(i32, row[0..cnt], {}, std.sort.asc(i32));
        }
    }

    return mlx.mlx_array_new_data(buf.ptr, &[_]c_int{ 1, @intCast(m_tot_u), kb }, 3, .int32);
}

/// Wave 3 parity & microbenchmark for `qsaGatherSdpaTreeBatch` (`TNX_QSA_TREE_MULTIQ=1` CH=256 and `=2` Multi-Q K37):
///   a) Verifies 0-ULP repeat determinism + `max_abs < 1e-3` parity vs `MULTIQ=0` (`QSA_KERNEL == 34`) at
///      `B=16, W=3, 4, 5` (`hq=16, hkv=2, hd=256, hist_len=4096, sel_k=2048`), covering tree & chain modes,
///      mixed `p0 % 4`, `nb_blk_limit > 0`, shared + partial-overlap blocks, and zero-stride + strided paths.
///   b) Runs a 20x warm GPU microbench at `B=16, W=4` and `B=16, W=5`, printing per-layer ms and 10-layer projected ms.
pub fn runWave3QsaMultiQParity(st: mlx.mlx_stream) !void {
    if (!mlx.streamIsGpu(st)) return;
    const alloc = std.heap.c_allocator;

    const n_lanes: usize = 16;
    const hq: c_int = 16;
    const hkv: c_int = 2;
    const hd: c_int = QSA_HEAD_DIM;
    const ratio: c_int = 4;
    const hist_len: c_int = 4096;
    const sel_k: c_int = 2048;
    const kb: c_int = @divExact(sel_k, ratio);
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    // Shared history KV pools across all 16 lanes (cap = hist_len + 132 so p0 = 4096..4099 fits).
    var hks: [n_lanes]mlx.mlx_array = undefined;
    var hvs: [n_lanes]mlx.mlx_array = undefined;
    var hk_views: [n_lanes]mlx.mlx_array = undefined;
    var hv_views: [n_lanes]mlx.mlx_array = undefined;
    var p0s: [n_lanes]c_int = undefined;
    var cap_ks: [n_lanes]c_int = undefined;
    var init_cnt: usize = 0;
    defer for (0..init_cnt) |li| {
        _ = mlx.mlx_array_free(hks[li]);
        _ = mlx.mlx_array_free(hvs[li]);
        _ = mlx.mlx_array_free(hk_views[li]);
        _ = mlx.mlx_array_free(hv_views[li]);
    };
    for (0..n_lanes) |li| {
        p0s[li] = hist_len + @as(c_int, @intCast(li % 4));
        cap_ks[li] = p0s[li] + 128;
        hks[li] = try testRandBf16(&[_]c_int{ 1, hkv, cap_ks[li], hd }, @intCast(0x3C00 + li * 4), st);
        hvs[li] = try testRandBf16(&[_]c_int{ 1, hkv, cap_ks[li], hd }, @intCast(0x3C01 + li * 4), st);
        hk_views[li] = try sliceKvTo(hks[li], p0s[li], st);
        hv_views[li] = try sliceKvTo(hvs[li], p0s[li], st);
        try mlx.check(mlx.mlx_array_eval(hks[li]));
        try mlx.check(mlx.mlx_array_eval(hvs[li]));
        init_cnt = li + 1;
    }

    // 1. Parity + 0-ULP repeat determinism at B=16 for W=3, 4, 5.
    const tree_masks_5 = [_]u32{ 0b00001, 0b00011, 0b00101, 0b01011, 0b11011 };
    for ([_]c_int{ 3, 4, 5 }) |w_val| {
        const m_tot: c_int = @as(c_int, @intCast(n_lanes)) * w_val;
        const q_all = try testRandBf16(&[_]c_int{ 1, hq, m_tot, hd }, @intCast(0x3D00 + w_val * 10), st);
        defer _ = mlx.mlx_array_free(q_all);
        const nk_all = try testRandBf16(&[_]c_int{ 1, hkv, m_tot, hd }, @intCast(0x3D01 + w_val * 10), st);
        defer _ = mlx.mlx_array_free(nk_all);
        const nv_all = try testRandBf16(&[_]c_int{ 1, hkv, m_tot, hd }, @intCast(0x3D02 + w_val * 10), st);
        defer _ = mlx.mlx_array_free(nv_all);

        var anc_buf: [n_lanes * 5]u32 = @splat(0);
        var nb_lims: [n_lanes]c_int = undefined;
        var lanes_tree_ns: [n_lanes]QsaTreeBatchLane = undefined;
        for (0..n_lanes) |li| {
            const nb_h: c_int = @divTrunc(p0s[li], ratio);
            const ht: c_int = p0s[li] - nb_h * ratio;
            const n_ex: c_int = @divTrunc(ht + w_val, ratio);
            nb_lims[li] = if (n_ex > 0) nb_h + n_ex else 0;
            lanes_tree_ns[li] = .{
                .row_off = @as(c_int, @intCast(li)) * w_val,
                .q_len = w_val,
                .hist_k = hk_views[li],
                .hist_v = hv_views[li],
                .p0 = p0s[li],
                .kb = kb,
                .nb_blk_limit = nb_lims[li],
                .tree_mode = true,
                .kv_cap = cap_ks[li],
            };
            for (0..@intCast(w_val)) |wi| {
                anc_buf[li * @as(usize, @intCast(w_val)) + wi] = tree_masks_5[wi];
            }
        }
        const anc_arr = mlx.mlx_array_new_data(&anc_buf, &[_]c_int{m_tot}, 1, .uint32);
        defer _ = mlx.mlx_array_free(anc_arr);

        // Test 85% overlap (436/512 shared), 100% identical (512/512 shared), and 25% overlap (128/512).
        for ([_]struct { sh: c_int, tag: []const u8 }{
            .{ .sh = 436, .tag = "ov85" },
            .{ .sh = 512, .tag = "same100" },
            .{ .sh = 128, .tag = "ov25" },
        }) |ov| {
            const blk_arr = try makeLaneOverlapBlocks(alloc, n_lanes, w_val, &p0s, &nb_lims, ratio, kb, ov.sh, @intCast(0x3E00 + w_val * 100 + ov.sh));
            defer _ = mlx.mlx_array_free(blk_arr);

            const out0 = try qsaGatherSdpaTreeBatchWithMode(q_all, nk_all, nv_all, blk_arr, anc_arr, &lanes_tree_ns, ratio, scale, 0, st);
            defer _ = mlx.mlx_array_free(out0);
            const out1 = try qsaGatherSdpaTreeBatchWithMode(q_all, nk_all, nv_all, blk_arr, anc_arr, &lanes_tree_ns, ratio, scale, 1, st);
            defer _ = mlx.mlx_array_free(out1);
            const out2 = try qsaGatherSdpaTreeBatchWithMode(q_all, nk_all, nv_all, blk_arr, anc_arr, &lanes_tree_ns, ratio, scale, 2, st);
            defer _ = mlx.mlx_array_free(out2);

            const md1 = try maxAbsDiffF32(alloc, out1, out0, st);
            const md2 = try maxAbsDiffF32(alloc, out2, out0, st);
            if (md1 >= 1e-3 or md2 >= 1e-3) {
                std.debug.print("gpu-nax wave3 qsa multiq FAIL B=16 W={d} ({s}): md1={d:.6} md2={d:.6}\n", .{ w_val, ov.tag, md1, md2 });
                return error.ParityToleranceExceeded;
            }

            // 4x 0-ULP repeat determinism for both mode=1 and mode=2.
            const ref1_h = try readHostF32(alloc, out1, st);
            defer alloc.free(ref1_h);
            const ref2_h = try readHostF32(alloc, out2, st);
            defer alloc.free(ref2_h);
            for (0..4) |_| {
                const r1 = try qsaGatherSdpaTreeBatchWithMode(q_all, nk_all, nv_all, blk_arr, anc_arr, &lanes_tree_ns, ratio, scale, 1, st);
                defer _ = mlx.mlx_array_free(r1);
                const r1_h = try readHostF32(alloc, r1, st);
                defer alloc.free(r1_h);
                for (ref1_h, r1_h) |rv, gv| try std.testing.expectEqual(@as(u32, @bitCast(rv)), @as(u32, @bitCast(gv)));

                const r2 = try qsaGatherSdpaTreeBatchWithMode(q_all, nk_all, nv_all, blk_arr, anc_arr, &lanes_tree_ns, ratio, scale, 2, st);
                defer _ = mlx.mlx_array_free(r2);
                const r2_h = try readHostF32(alloc, r2, st);
                defer alloc.free(r2_h);
                for (ref2_h, r2_h) |rv, gv| try std.testing.expectEqual(@as(u32, @bitCast(rv)), @as(u32, @bitCast(gv)));
            }
            std.debug.print("gpu-nax wave3 qsa multiq parity B=16 W={d} ({s}): md_ch256={d:.6} md_multiq={d:.6} det4x=0-ULP -> ok\n", .{ w_val, ov.tag, md1, md2 });
        }

        // At W=5, also verify chain mode (tree_mode=false) and strided fallback (kv_cap=0).
        if (w_val == 5) {
            const nb_lims_zero: [n_lanes]c_int = @splat(0);
            const blk_chain = try makeLaneOverlapBlocks(alloc, n_lanes, w_val, &p0s, &nb_lims_zero, ratio, kb, 436, 0x3F04);
            defer _ = mlx.mlx_array_free(blk_chain);

            var lanes_chain = lanes_tree_ns;
            for (0..n_lanes) |li| {
                lanes_chain[li].tree_mode = false;
                lanes_chain[li].nb_blk_limit = 0;
            }
            const c0 = try qsaGatherSdpaTreeBatchWithMode(q_all, nk_all, nv_all, blk_chain, null, &lanes_chain, ratio, scale, 0, st);
            defer _ = mlx.mlx_array_free(c0);
            const c2 = try qsaGatherSdpaTreeBatchWithMode(q_all, nk_all, nv_all, blk_chain, null, &lanes_chain, ratio, scale, 2, st);
            defer _ = mlx.mlx_array_free(c2);
            const md_c = try maxAbsDiffF32(alloc, c2, c0, st);
            if (md_c >= 1e-3) {
                std.debug.print("gpu-nax wave3 qsa multiq chain FAIL W=5: md={d:.6}\n", .{md_c});
                return error.ParityToleranceExceeded;
            }

            const blk_str = try makeLaneOverlapBlocks(alloc, n_lanes, w_val, &p0s, &nb_lims, ratio, kb, 436, 0x3F05);
            defer _ = mlx.mlx_array_free(blk_str);
            var lanes_str = lanes_tree_ns;
            for (0..n_lanes) |li| lanes_str[li].kv_cap = 0;
            const s0 = try qsaGatherSdpaTreeBatchWithMode(q_all, nk_all, nv_all, blk_str, anc_arr, &lanes_str, ratio, scale, 0, st);
            defer _ = mlx.mlx_array_free(s0);
            const s2 = try qsaGatherSdpaTreeBatchWithMode(q_all, nk_all, nv_all, blk_str, anc_arr, &lanes_str, ratio, scale, 2, st);
            defer _ = mlx.mlx_array_free(s2);
            const md_s = try maxAbsDiffF32(alloc, s2, s0, st);
            if (md_s >= 1e-3) {
                std.debug.print("gpu-nax wave3 qsa multiq strided FAIL W=5: md={d:.6}\n", .{md_s});
                return error.ParityToleranceExceeded;
            }
            std.debug.print("gpu-nax wave3 qsa multiq parity B=16 W=5 extra: chain_md={d:.6} strided_md={d:.6} -> ok\n", .{ md_c, md_s });
        }
    }

    // 2. 20x warm GPU microbench at B=16, W=4 and W=5 (hist_len=4096, sel_k=2048).
    for ([_]c_int{ 4, 5 }) |w_val| {
        const m_tot: c_int = @as(c_int, @intCast(n_lanes)) * w_val;
        const q_all = try testRandBf16(&[_]c_int{ 1, hq, m_tot, hd }, @intCast(0x4100 + w_val), st);
        defer _ = mlx.mlx_array_free(q_all);
        const nk_all = try testRandBf16(&[_]c_int{ 1, hkv, m_tot, hd }, @intCast(0x4110 + w_val), st);
        defer _ = mlx.mlx_array_free(nk_all);
        const nv_all = try testRandBf16(&[_]c_int{ 1, hkv, m_tot, hd }, @intCast(0x4120 + w_val), st);
        defer _ = mlx.mlx_array_free(nv_all);
        try mlx.check(mlx.mlx_array_eval(q_all));
        try mlx.check(mlx.mlx_array_eval(nk_all));
        try mlx.check(mlx.mlx_array_eval(nv_all));

        var anc_buf: [n_lanes * 5]u32 = @splat(0);
        var nb_lims: [n_lanes]c_int = undefined;
        var lanes_b: [n_lanes]QsaTreeBatchLane = undefined;
        for (0..n_lanes) |li| {
            const nb_h: c_int = @divTrunc(p0s[li], ratio);
            const ht: c_int = p0s[li] - nb_h * ratio;
            const n_ex: c_int = @divTrunc(ht + w_val, ratio);
            nb_lims[li] = if (n_ex > 0) nb_h + n_ex else 0;
            lanes_b[li] = .{
                .row_off = @as(c_int, @intCast(li)) * w_val,
                .q_len = w_val,
                .hist_k = hk_views[li],
                .hist_v = hv_views[li],
                .p0 = p0s[li],
                .kb = kb,
                .nb_blk_limit = nb_lims[li],
                .tree_mode = true,
                .kv_cap = cap_ks[li],
            };
            for (0..@intCast(w_val)) |wi| {
                anc_buf[li * @as(usize, @intCast(w_val)) + wi] = tree_masks_5[wi];
            }
        }
        const anc_arr = mlx.mlx_array_new_data(&anc_buf, &[_]c_int{m_tot}, 1, .uint32);
        defer _ = mlx.mlx_array_free(anc_arr);

        for ([_]struct { sh: c_int, tag: []const u8 }{
            .{ .sh = 436, .tag = "ov85" },
            .{ .sh = 512, .tag = "same100" },
        }) |ov| {
            const blk_b = try makeLaneOverlapBlocks(alloc, n_lanes, w_val, &p0s, &nb_lims, ratio, kb, ov.sh, @intCast(0x4200 + w_val * 10 + ov.sh));
            defer _ = mlx.mlx_array_free(blk_b);
            try mlx.check(mlx.mlx_array_eval(blk_b));

            var ms_modes: [3]f64 = .{ 0.0, 0.0, 0.0 };
            for ([_]i32{ 0, 1, 2 }) |m_i| {
                for (0..3) |_| {
                    const warm = try qsaGatherSdpaTreeBatchWithMode(q_all, nk_all, nv_all, blk_b, anc_arr, &lanes_b, ratio, scale, m_i, st);
                    defer _ = mlx.mlx_array_free(warm);
                    try mlx.check(mlx.mlx_array_eval(warm));
                }
                const n_it: usize = 20;
                const t0 = qsaNowNs();
                for (0..n_it) |_| {
                    const out_b = try qsaGatherSdpaTreeBatchWithMode(q_all, nk_all, nv_all, blk_b, anc_arr, &lanes_b, ratio, scale, m_i, st);
                    defer _ = mlx.mlx_array_free(out_b);
                    try mlx.check(mlx.mlx_array_eval(out_b));
                }
                const t1 = qsaNowNs();
                ms_modes[@intCast(m_i)] = (@as(f64, @floatFromInt(@max(1, t1 - t0))) / 1_000_000.0) / @as(f64, @floatFromInt(n_it));
            }
            std.debug.print(
                "[wave3-qsa-multiq-bench] B=16 W={d} ({s}) hist=4096 sel=2048: base(0)={d:.3}ms (10L={d:.2}ms) ch256(1)={d:.3}ms (10L={d:.2}ms) multiq(2)={d:.3}ms (10L={d:.2}ms, {d:.2}x)\n",
                .{
                    w_val,
                    ov.tag,
                    ms_modes[0],
                    ms_modes[0] * 10.0,
                    ms_modes[1],
                    ms_modes[1] * 10.0,
                    ms_modes[2],
                    ms_modes[2] * 10.0,
                    ms_modes[0] / @max(ms_modes[2], 1e-6),
                },
            );
        }
    }
}

test "gpu-nax: wave3 qsa multiq parity" {
    mlx.installErrorHandler();
    if (mlx.noGpuBackend() or !sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    try runWave3QsaMultiQParity(mlx.gpuStream());
}

/// Wave 7D parity & microbenchmark for `QSA_KERNEL == 37` balanced `8+8` chunking + `TNX_QSA_K37_FAST=1/2`
/// (`MAX_W` template + hoisted Q regs) + CPU `gids`/`vflags` pack in `qsaScoreDecodeWithExtraBatch`:
///   a) Verifies 0-ULP bit-exact match of `8+8` + `K37_FAST=1` and `K37_FAST=2` vs `11+5` `K37` baseline
///      at `B=16, W=4` and `B=16, W=5` (tree `ov85`/`same100`/`ov25`, chain mode, and strided fallback).
///   b) Runs a 20x warm GPU microbench at `B=16, W=4` and `B=16, W=5`, printing per-layer ms and 10L projected ms.
pub fn runWave7DQsaK37FastParity(st: mlx.mlx_stream) !void {
    if (!mlx.streamIsGpu(st)) return;
    const alloc = std.heap.c_allocator;

    const n_lanes: usize = 16;
    const hq: c_int = 16;
    const hkv: c_int = 2;
    const hd: c_int = QSA_HEAD_DIM;
    const ratio: c_int = 4;
    const hist_len: c_int = 4096;
    const sel_k: c_int = 2048;
    const kb: c_int = @divExact(sel_k, ratio);
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    var hks: [n_lanes]mlx.mlx_array = undefined;
    var hvs: [n_lanes]mlx.mlx_array = undefined;
    var hk_views: [n_lanes]mlx.mlx_array = undefined;
    var hv_views: [n_lanes]mlx.mlx_array = undefined;
    var p0s: [n_lanes]c_int = undefined;
    var cap_ks: [n_lanes]c_int = undefined;
    var init_cnt: usize = 0;
    defer for (0..init_cnt) |li| {
        _ = mlx.mlx_array_free(hks[li]);
        _ = mlx.mlx_array_free(hvs[li]);
        _ = mlx.mlx_array_free(hk_views[li]);
        _ = mlx.mlx_array_free(hv_views[li]);
    };
    for (0..n_lanes) |li| {
        p0s[li] = hist_len + @as(c_int, @intCast(li % 4));
        cap_ks[li] = p0s[li] + 128;
        hks[li] = try testRandBf16(&[_]c_int{ 1, hkv, cap_ks[li], hd }, @intCast(0x7D00 + li * 4), st);
        hvs[li] = try testRandBf16(&[_]c_int{ 1, hkv, cap_ks[li], hd }, @intCast(0x7D01 + li * 4), st);
        hk_views[li] = try sliceKvTo(hks[li], p0s[li], st);
        hv_views[li] = try sliceKvTo(hvs[li], p0s[li], st);
        try mlx.check(mlx.mlx_array_eval(hks[li]));
        try mlx.check(mlx.mlx_array_eval(hvs[li]));
        init_cnt = li + 1;
    }

    const tree_masks_5 = [_]u32{ 0b00001, 0b00011, 0b00101, 0b01011, 0b11011 };
    for ([_]c_int{ 4, 5 }) |w_val| {
        const m_tot: c_int = @as(c_int, @intCast(n_lanes)) * w_val;
        const q_all = try testRandBf16(&[_]c_int{ 1, hq, m_tot, hd }, @intCast(0x7E00 + w_val * 10), st);
        defer _ = mlx.mlx_array_free(q_all);
        const nk_all = try testRandBf16(&[_]c_int{ 1, hkv, m_tot, hd }, @intCast(0x7E01 + w_val * 10), st);
        defer _ = mlx.mlx_array_free(nk_all);
        const nv_all = try testRandBf16(&[_]c_int{ 1, hkv, m_tot, hd }, @intCast(0x7E02 + w_val * 10), st);
        defer _ = mlx.mlx_array_free(nv_all);
        try mlx.check(mlx.mlx_array_eval(q_all));
        try mlx.check(mlx.mlx_array_eval(nk_all));
        try mlx.check(mlx.mlx_array_eval(nv_all));

        var anc_buf: [n_lanes * 5]u32 = @splat(0);
        var nb_lims: [n_lanes]c_int = undefined;
        var lanes_ns: [n_lanes]QsaTreeBatchLane = undefined;
        for (0..n_lanes) |li| {
            const nb_h: c_int = @divTrunc(p0s[li], ratio);
            const ht: c_int = p0s[li] - nb_h * ratio;
            const n_ex: c_int = @divTrunc(ht + w_val, ratio);
            nb_lims[li] = if (n_ex > 0) nb_h + n_ex else 0;
            lanes_ns[li] = .{
                .row_off = @as(c_int, @intCast(li)) * w_val,
                .q_len = w_val,
                .hist_k = hk_views[li],
                .hist_v = hv_views[li],
                .p0 = p0s[li],
                .kb = kb,
                .nb_blk_limit = nb_lims[li],
                .tree_mode = true,
                .kv_cap = cap_ks[li],
            };
            for (0..@intCast(w_val)) |wi| {
                anc_buf[li * @as(usize, @intCast(w_val)) + wi] = tree_masks_5[wi];
            }
        }
        const anc_arr = mlx.mlx_array_new_data(&anc_buf, &[_]c_int{m_tot}, 1, .uint32);
        defer _ = mlx.mlx_array_free(anc_arr);

        for ([_]struct { sh: c_int, tag: []const u8 }{
            .{ .sh = 436, .tag = "ov85" },
            .{ .sh = 512, .tag = "same100" },
            .{ .sh = 128, .tag = "ov25" },
        }) |ov| {
            const blk_arr = try makeLaneOverlapBlocks(alloc, n_lanes, w_val, &p0s, &nb_lims, ratio, kb, ov.sh, @intCast(0x7F00 + w_val * 100 + ov.sh));
            defer _ = mlx.mlx_array_free(blk_arr);
            try mlx.check(mlx.mlx_array_eval(blk_arr));

            // 0-ULP bit-exact parity: 11+5 K37 base vs 8+8 base, 8+8 K37_FAST=1, 8+8 K37_FAST=2.
            const ref_11_5 = try qsaGatherSdpaTreeBatchWithOpts(q_all, nk_all, nv_all, blk_arr, anc_arr, &lanes_ns, ratio, scale, 2, 0, false, st);
            defer _ = mlx.mlx_array_free(ref_11_5);
            const ref_h = try readHostF32(alloc, ref_11_5, st);
            defer alloc.free(ref_h);

            const cand_bal = try qsaGatherSdpaTreeBatchWithOpts(q_all, nk_all, nv_all, blk_arr, anc_arr, &lanes_ns, ratio, scale, 2, 0, true, st);
            defer _ = mlx.mlx_array_free(cand_bal);
            const cand_f1 = try qsaGatherSdpaTreeBatchWithOpts(q_all, nk_all, nv_all, blk_arr, anc_arr, &lanes_ns, ratio, scale, 2, 1, true, st);
            defer _ = mlx.mlx_array_free(cand_f1);
            const cand_f2 = try qsaGatherSdpaTreeBatchWithOpts(q_all, nk_all, nv_all, blk_arr, anc_arr, &lanes_ns, ratio, scale, 2, 2, true, st);
            defer _ = mlx.mlx_array_free(cand_f2);

            for ([_]mlx.mlx_array{ cand_bal, cand_f1, cand_f2 }) |cand| {
                const got_h = try readHostF32(alloc, cand, st);
                defer alloc.free(got_h);
                for (ref_h, got_h) |rv, gv| {
                    try std.testing.expectEqual(@as(u32, @bitCast(rv)), @as(u32, @bitCast(gv)));
                }
            }
        }

        // Also check strided path (kv_cap = 0) 0-ULP exact for K37_FAST=1 and K37_FAST=2.
        {
            const blk_str = try makeLaneOverlapBlocks(alloc, n_lanes, w_val, &p0s, &nb_lims, ratio, kb, 436, @intCast(0x7FA0 + w_val));
            defer _ = mlx.mlx_array_free(blk_str);
            var lanes_str = lanes_ns;
            for (0..n_lanes) |li| lanes_str[li].kv_cap = 0;
            const s_ref = try qsaGatherSdpaTreeBatchWithOpts(q_all, nk_all, nv_all, blk_str, anc_arr, &lanes_str, ratio, scale, 2, 0, false, st);
            defer _ = mlx.mlx_array_free(s_ref);
            const s_ref_h = try readHostF32(alloc, s_ref, st);
            defer alloc.free(s_ref_h);
            for ([_]i32{ 1, 2 }) |fm| {
                const s_c = try qsaGatherSdpaTreeBatchWithOpts(q_all, nk_all, nv_all, blk_str, anc_arr, &lanes_str, ratio, scale, 2, fm, true, st);
                defer _ = mlx.mlx_array_free(s_c);
                const s_ch = try readHostF32(alloc, s_c, st);
                defer alloc.free(s_ch);
                for (s_ref_h, s_ch) |rv, gv| {
                    try std.testing.expectEqual(@as(u32, @bitCast(rv)), @as(u32, @bitCast(gv)));
                }
            }
        }

        // 20x warm GPU timing at B=16, W=4 and W=5 (ov85 and same100).
        for ([_]struct { sh: c_int, tag: []const u8 }{
            .{ .sh = 436, .tag = "ov85" },
            .{ .sh = 512, .tag = "same100" },
        }) |ov| {
            const blk_b = try makeLaneOverlapBlocks(alloc, n_lanes, w_val, &p0s, &nb_lims, ratio, kb, ov.sh, @intCast(0x7FB0 + w_val * 10 + ov.sh));
            defer _ = mlx.mlx_array_free(blk_b);
            try mlx.check(mlx.mlx_array_eval(blk_b));

            const arms = [_]struct { fm: i32, bal: bool }{
                .{ .fm = 0, .bal = false },
                .{ .fm = 0, .bal = true },
                .{ .fm = 1, .bal = true },
                .{ .fm = 2, .bal = true },
            };
            var arm_ms: [4]f64 = .{ 0.0, 0.0, 0.0, 0.0 };
            for (arms, 0..) |arm, ai| {
                for (0..3) |_| {
                    const warm = try qsaGatherSdpaTreeBatchWithOpts(q_all, nk_all, nv_all, blk_b, anc_arr, &lanes_ns, ratio, scale, 2, arm.fm, arm.bal, st);
                    defer _ = mlx.mlx_array_free(warm);
                    try mlx.check(mlx.mlx_array_eval(warm));
                }
                const n_it: usize = 20;
                const t0 = qsaNowNs();
                for (0..n_it) |_| {
                    const out_b = try qsaGatherSdpaTreeBatchWithOpts(q_all, nk_all, nv_all, blk_b, anc_arr, &lanes_ns, ratio, scale, 2, arm.fm, arm.bal, st);
                    defer _ = mlx.mlx_array_free(out_b);
                    try mlx.check(mlx.mlx_array_eval(out_b));
                }
                const t1 = qsaNowNs();
                arm_ms[ai] = (@as(f64, @floatFromInt(@max(1, t1 - t0))) / 1_000_000.0) / @as(f64, @floatFromInt(n_it));
            }
            std.debug.print(
                "[wave7d-qsa-k37-bench] B=16 W={d} ({s}) 0-ULP -> ok | 11+5={d:.3}ms (10L={d:.2}ms) | 8+8={d:.3}ms (10L={d:.2}ms) | f1+8+8={d:.3}ms (10L={d:.2}ms) | f2+8+8={d:.3}ms (10L={d:.2}ms)\n",
                .{
                    w_val,
                    ov.tag,
                    arm_ms[0],
                    arm_ms[0] * 10.0,
                    arm_ms[1],
                    arm_ms[1] * 10.0,
                    arm_ms[2],
                    arm_ms[2] * 10.0,
                    arm_ms[3],
                    arm_ms[3] * 10.0,
                },
            );
        }
    }
}

test "gpu-nax: wave7d qsa k37 fast parity" {
    mlx.installErrorHandler();
    if (mlx.noGpuBackend() or !sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    try runWave7DQsaK37FastParity(mlx.gpuStream());
}

/// Wave 12C parity for:
///   1) Mixed dense (`kb == 0`) + sparse (`kb == 512`) lanes straddling `hist_len = 2048` in `qsaGatherSdpaTreeBatch`
///      across `b_cap = 12` (1-chunk `B = 12` and 2-chunk `B = 20`), covering K34 (`W = 1`, `W = 4`) and K37 (`W = 4`, `f0/f1/f2`).
///      Dense lanes pass poisoned sentinel blocks to prove `blkb` is never dereferenced when `kb == 0`.
///   2) `qsaTailCommitBatch` (`QSA_KERNEL == 38`) across `B = 16` and `B = 32` (crossing 24-lane chunking) -> 0-ULP exact.
///   3) `qsaRingAppendSlots` (`QSA_KERNEL == 39`) across `1, 12, 24` slots (`S = 1, 4`) -> 0-ULP exact.
pub fn runWave12QsaMixedAndTailParity(st: mlx.mlx_stream) !void {
    if (!mlx.streamIsGpu(st)) return;
    const alloc = std.heap.c_allocator;
    const hq: c_int = 16;
    const hkv: c_int = 2;
    const hd: c_int = QSA_HEAD_DIM;
    const ratio: c_int = 4;
    const kb_sparse: c_int = 512;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    // 1. Mixed dense (kb=0) + sparse (kb=512) straddling 2048 at B=12 (1 chunk) and B=20 (2 chunks).
    const max_b: usize = 20;
    const p0_pool = [max_b]c_int{
        0,    127,  513,  1024, 2044, 2048,
        2052, 2560, 3075, 4096, 64,   2047,
        2053, 2800, 1500, 3200, 2045, 2056,
        900,  3500,
    };
    var hks: [max_b]mlx.mlx_array = @splat(.{ .ctx = null });
    var hvs: [max_b]mlx.mlx_array = @splat(.{ .ctx = null });
    var hk_views: [max_b]mlx.mlx_array = @splat(.{ .ctx = null });
    var hv_views: [max_b]mlx.mlx_array = @splat(.{ .ctx = null });
    var cap_ks: [max_b]c_int = @splat(0);
    defer for (0..max_b) |li| {
        if (hks[li].ctx != null) _ = mlx.mlx_array_free(hks[li]);
        if (hvs[li].ctx != null) _ = mlx.mlx_array_free(hvs[li]);
        if (hk_views[li].ctx != null) _ = mlx.mlx_array_free(hk_views[li]);
        if (hv_views[li].ctx != null) _ = mlx.mlx_array_free(hv_views[li]);
    };
    for (0..max_b) |li| {
        const p0_l = p0_pool[li];
        if (p0_l > 0) {
            cap_ks[li] = p0_l + 64;
            hks[li] = try testRandBf16(&[_]c_int{ 1, hkv, cap_ks[li], hd }, @intCast(0x12C00 + li * 4), st);
            hvs[li] = try testRandBf16(&[_]c_int{ 1, hkv, cap_ks[li], hd }, @intCast(0x12C01 + li * 4), st);
            hk_views[li] = try sliceKvTo(hks[li], p0_l, st);
            hv_views[li] = try sliceKvTo(hvs[li], p0_l, st);
            try mlx.check(mlx.mlx_array_eval(hks[li]));
            try mlx.check(mlx.mlx_array_eval(hvs[li]));
        }
    }

    const tree_masks_4 = [_]u32{ 0b0001, 0b0011, 0b0101, 0b1011 };
    for ([_]usize{ 12, 20 }) |n_b| {
        for ([_]c_int{ 1, 4 }) |w_val| {
            const is_tree = (w_val == 4);
            const m_tot: c_int = @as(c_int, @intCast(n_b)) * w_val;
            const q_all = try testRandBf16(&[_]c_int{ 1, hq, m_tot, hd }, @intCast(0x12D00 + n_b * 16 + @as(usize, @intCast(w_val))), st);
            defer _ = mlx.mlx_array_free(q_all);
            const nk_all = try testRandBf16(&[_]c_int{ 1, hkv, m_tot, hd }, @intCast(0x12D01 + n_b * 16 + @as(usize, @intCast(w_val))), st);
            defer _ = mlx.mlx_array_free(nk_all);
            const nv_all = try testRandBf16(&[_]c_int{ 1, hkv, m_tot, hd }, @intCast(0x12D02 + n_b * 16 + @as(usize, @intCast(w_val))), st);
            defer _ = mlx.mlx_array_free(nv_all);
            try mlx.check(mlx.mlx_array_eval(q_all));
            try mlx.check(mlx.mlx_array_eval(nk_all));
            try mlx.check(mlx.mlx_array_eval(nv_all));

            var anc_buf: [max_b * 4]u32 = @splat(0);
            var lanes_mix: [max_b]QsaTreeBatchLane = undefined;
            var lanes_ref: [max_b]QsaTreeBatchLane = undefined;

            const kb_s: usize = @intCast(kb_sparse);
            const m_u: usize = @intCast(m_tot);
            const blk_mix_h = try alloc.alloc(i32, m_u * kb_s);
            defer alloc.free(blk_mix_h);
            const blk_ref_h = try alloc.alloc(i32, m_u * kb_s);
            defer alloc.free(blk_ref_h);
            @memset(blk_mix_h, QSA_SENTINEL);
            @memset(blk_ref_h, QSA_SENTINEL);

            var prng = std.Random.DefaultPrng.init(0x12CE_0001 + n_b * 31 + @as(usize, @intCast(w_val)));
            const rnd = prng.random();

            for (0..n_b) |li| {
                const p0_l = p0_pool[li];
                const is_dense = (p0_l + w_val <= 2048 + ratio - 1);
                const nb_h: c_int = @divTrunc(p0_l, ratio);
                const ht: c_int = p0_l - nb_h * ratio;
                const n_ex: c_int = if (is_tree) @divTrunc(ht + w_val, ratio) else 0;
                const nb_lim: c_int = if (is_tree and !is_dense and n_ex > 0) nb_h + n_ex else 0;
                const row0: c_int = @as(c_int, @intCast(li)) * w_val;

                lanes_mix[li] = .{
                    .row_off = row0,
                    .q_len = w_val,
                    .hist_k = if (p0_l > 0) hk_views[li] else null,
                    .hist_v = if (p0_l > 0) hv_views[li] else null,
                    .p0 = p0_l,
                    .kb = if (is_dense) 0 else kb_sparse,
                    .nb_blk_limit = nb_lim,
                    .tree_mode = is_tree,
                    .kv_cap = cap_ks[li],
                };
                lanes_ref[li] = lanes_mix[li];
                lanes_ref[li].kb = if (is_dense) (if (is_tree) nb_h else @divTrunc(p0_l + 1, ratio)) else kb_sparse;

                for (0..@intCast(w_val)) |wi| {
                    const r_idx: usize = @as(usize, @intCast(row0)) + wi;
                    if (is_tree) anc_buf[r_idx] = tree_masks_4[wi];
                    const row_mix = blk_mix_h[r_idx * kb_s ..][0..kb_s];
                    const row_ref = blk_ref_h[r_idx * kb_s ..][0..kb_s];
                    if (is_dense) {
                        // Poison dense lanes' blocks in `blk_mix_h` with out-of-range block IDs
                        // to verify `kb == 0` NEVER dereferences `blkb`.
                        for (row_mix) |*v| v.* = -99999;
                        const ref_cnt: usize = @intCast(lanes_ref[li].kb);
                        for (0..ref_cnt) |bi| row_ref[bi] = @intCast(bi);
                    } else {
                        const max_b_id: usize = @intCast(nb_h);
                        const step: usize = @max(@as(usize, 1), max_b_id / kb_s);
                        const base_off: usize = rnd.uintLessThan(usize, step);
                        for (0..kb_s) |bi| {
                            const bid: i32 = @intCast(@min(max_b_id - 1, bi * step + (base_off % step)));
                            row_mix[bi] = bid;
                            row_ref[bi] = bid;
                        }
                    }
                }
            }

            const anc_arr = mlx.mlx_array_new_data(&anc_buf, &[_]c_int{m_tot}, 1, .uint32);
            defer _ = mlx.mlx_array_free(anc_arr);
            const blk_mix = mlx.mlx_array_new_data(blk_mix_h.ptr, &[_]c_int{ 1, m_tot, kb_sparse }, 3, .int32);
            defer _ = mlx.mlx_array_free(blk_mix);
            const blk_ref = mlx.mlx_array_new_data(blk_ref_h.ptr, &[_]c_int{ 1, m_tot, kb_sparse }, 3, .int32);
            defer _ = mlx.mlx_array_free(blk_ref);

            const anc_opt: ?mlx.mlx_array = if (is_tree) anc_arr else null;

            // K34 (mode 0) 0-ULP check:
            const ref_k34 = try qsaGatherSdpaTreeBatchWithOpts(q_all, nk_all, nv_all, blk_ref, anc_opt, lanes_ref[0..n_b], ratio, scale, 0, 0, true, st);
            defer _ = mlx.mlx_array_free(ref_k34);
            const mix_k34 = try qsaGatherSdpaTreeBatchWithOpts(q_all, nk_all, nv_all, blk_mix, anc_opt, lanes_mix[0..n_b], ratio, scale, 0, 0, true, st);
            defer _ = mlx.mlx_array_free(mix_k34);
            const r34_h = try readHostF32(alloc, ref_k34, st);
            defer alloc.free(r34_h);
            const m34_h = try readHostF32(alloc, mix_k34, st);
            defer alloc.free(m34_h);
            for (r34_h, m34_h) |rv, gv| {
                try std.testing.expectEqual(@as(u32, @bitCast(rv)), @as(u32, @bitCast(gv)));
            }

            // K37 (mode 2, fast 0/1/2) 0-ULP check when W=4:
            if (is_tree) {
                const ref_k37 = try qsaGatherSdpaTreeBatchWithOpts(q_all, nk_all, nv_all, blk_ref, anc_opt, lanes_ref[0..n_b], ratio, scale, 2, 0, true, st);
                defer _ = mlx.mlx_array_free(ref_k37);
                const r37_h = try readHostF32(alloc, ref_k37, st);
                defer alloc.free(r37_h);
                for ([_]i32{ 0, 1, 2 }) |fm| {
                    const mix_k37 = try qsaGatherSdpaTreeBatchWithOpts(q_all, nk_all, nv_all, blk_mix, anc_opt, lanes_mix[0..n_b], ratio, scale, 2, fm, true, st);
                    defer _ = mlx.mlx_array_free(mix_k37);
                    const m37_h = try readHostF32(alloc, mix_k37, st);
                    defer alloc.free(m37_h);
                    for (r37_h, m37_h) |rv, gv| {
                        try std.testing.expectEqual(@as(u32, @bitCast(rv)), @as(u32, @bitCast(gv)));
                    }
                }
            }
        }
    }

    // 2. qsaTailCommitBatch parity across B=16 and B=32 (crossing 24-lane boundary), 0-ULP exact.
    const idx_d: c_int = QSA_IDX_DIM;
    const st3 = [_]c_int{ 1, 1, 1 };
    for ([_]usize{ 16, 32 }) |n_t| {
        const max_t_lanes: usize = 32;
        var lanes_tc: [max_t_lanes]QsaTailCommitLane = undefined;
        var tails_arr: [max_t_lanes]mlx.mlx_array = @splat(.{ .ctx = null });
        defer for (0..n_t) |ti| {
            if (tails_arr[ti].ctx != null) _ = mlx.mlx_array_free(tails_arr[ti]);
        };
        var m_raw: c_int = 0;
        for (0..n_t) |ti| {
            const l_c: c_int = @intCast((ti % 5) + 1);
            const ot_len: c_int = @intCast(ti % 4);
            if (ot_len > 0) {
                tails_arr[ti] = try testRandBf16(&[_]c_int{ 1, ot_len, idx_d }, @intCast(0x12E00 + n_t * 64 + ti), st);
                try mlx.check(mlx.mlx_array_eval(tails_arr[ti]));
            }
            lanes_tc[ti] = .{
                .qb = m_raw,
                .l_c = l_c,
                .old_tail = if (ot_len > 0) tails_arr[ti] else null,
                .old_tail_len = ot_len,
            };
            m_raw += l_c;
        }
        const raw_k_all = try testRandBf16(&[_]c_int{ 1, m_raw, idx_d }, @intCast(0x12F00 + n_t), st);
        defer _ = mlx.mlx_array_free(raw_k_all);
        try mlx.check(mlx.mlx_array_eval(raw_k_all));

        var tc_out = try qsaTailCommitBatch(raw_k_all, lanes_tc[0..n_t], ratio, false, st);
        defer tc_out.deinit();

        const raw_h = try readHostF32(alloc, raw_k_all, st);
        defer alloc.free(raw_h);
        const fk_h = if (tc_out.full_k.ctx != null) try readHostF32(alloc, tc_out.full_k, st) else try alloc.alloc(f32, 0);
        defer alloc.free(fk_h);
        const nt_h = try readHostF32(alloc, tc_out.new_tails, st);
        defer alloc.free(nt_h);

        const d_u: usize = @intCast(idx_d);
        var fk_row_cursor: usize = 0;
        for (0..n_t) |ti| {
            const ln = lanes_tc[ti];
            const ot_u: usize = @intCast(ln.old_tail_len);
            const lc_u: usize = @intCast(ln.l_c);
            const cat_u: usize = ot_u + lc_u;
            const n_new_rows: usize = (cat_u / @as(usize, @intCast(ratio))) * @as(usize, @intCast(ratio));
            const rem_u: usize = cat_u - n_new_rows;

            const old_h = if (ot_u > 0) try readHostF32(alloc, tails_arr[ti], st) else try alloc.alloc(f32, 0);
            defer alloc.free(old_h);

            for (0..cat_u) |r_i| {
                const exp_row = if (r_i < ot_u)
                    old_h[r_i * d_u ..][0..d_u]
                else
                    raw_h[(@as(usize, @intCast(ln.qb)) + (r_i - ot_u)) * d_u ..][0..d_u];
                if (r_i < n_new_rows) {
                    const got_row = fk_h[(fk_row_cursor + r_i) * d_u ..][0..d_u];
                    for (exp_row, got_row) |ev, gv| {
                        try std.testing.expectEqual(@as(u32, @bitCast(ev)), @as(u32, @bitCast(gv)));
                    }
                } else {
                    const tr = r_i - n_new_rows;
                    const got_row = nt_h[(ti * @as(usize, @intCast(ratio - 1)) + tr) * d_u ..][0..d_u];
                    for (exp_row, got_row) |ev, gv| {
                        try std.testing.expectEqual(@as(u32, @bitCast(ev)), @as(u32, @bitCast(gv)));
                    }
                }
            }
            if (rem_u > 0) {
                const ti_c: c_int = @intCast(ti);
                const rem_c: c_int = @intCast(rem_u);
                var t_sl = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(t_sl);
                try mlx.check(mlx.mlx_slice(&t_sl, tc_out.new_tails, &[_]c_int{ ti_c, 0, 0 }, 3, &[_]c_int{ ti_c + 1, rem_c, idx_d }, 3, &st3, 3, st));
                try mlx.check(mlx.mlx_array_eval(t_sl));
                try std.testing.expect(isRowContiguous(t_sl));
            }
            fk_row_cursor += n_new_rows;
        }
        try std.testing.expectEqual(fk_row_cursor * d_u, fk_h.len);
    }

    // 3. qsaRingAppendSlots parity across 1, 12, 24 slots (S=1 and S=4), 0-ULP exact.
    const ring_rows: c_int = 32;
    for ([_]usize{ 1, 12, 24 }) |n_slots| {
        for ([_]c_int{ 1, 4 }) |step_s| {
            var rings: [QSA_RING_APPEND_MAX_SLOTS]mlx.mlx_array = @splat(.{ .ctx = null });
            defer for (0..n_slots) |j| {
                if (rings[j].ctx != null) _ = mlx.mlx_array_free(rings[j]);
            };
            for (0..n_slots) |j| {
                rings[j] = try testRandBf16(&[_]c_int{ 1, ring_rows, idx_d }, @intCast(0x13000 + n_slots * 100 + @as(usize, @intCast(step_s)) * 32 + j), st);
                try mlx.check(mlx.mlx_array_eval(rings[j]));
            }
            const k_new = try testRandBf16(&[_]c_int{ @intCast(n_slots), step_s, idx_d }, @intCast(0x13100 + n_slots * 10 + @as(usize, @intCast(step_s))), st);
            defer _ = mlx.mlx_array_free(k_new);
            try mlx.check(mlx.mlx_array_eval(k_new));

            const out_rings = try qsaRingAppendSlots(k_new, rings[0..n_slots], st);
            defer _ = mlx.mlx_array_free(out_rings);

            const got_all = try readHostF32(alloc, out_rings, st);
            defer alloc.free(got_all);
            const kn_h = try readHostF32(alloc, k_new, st);
            defer alloc.free(kn_h);
            const d_u: usize = @intCast(idx_d);
            const rr_u: usize = @intCast(ring_rows);
            const ss_u: usize = @intCast(step_s);
            for (0..n_slots) |j| {
                const r_h = try readHostF32(alloc, rings[j], st);
                defer alloc.free(r_h);
                const got_slot = got_all[j * rr_u * d_u ..][0 .. rr_u * d_u];
                for (0..rr_u) |row_i| {
                    const exp_row = if (row_i < rr_u - ss_u)
                        r_h[(row_i + ss_u) * d_u ..][0..d_u]
                    else
                        kn_h[(j * ss_u + (row_i - (rr_u - ss_u))) * d_u ..][0..d_u];
                    const got_row = got_slot[row_i * d_u ..][0..d_u];
                    for (exp_row, got_row) |ev, gv| {
                        try std.testing.expectEqual(@as(u32, @bitCast(ev)), @as(u32, @bitCast(gv)));
                    }
                }
            }
        }
    }

    std.debug.print("[wave12-qsa-mixed-tail-parity] mixed dense+sparse (B=12/20, K34+K37 f0/f1/f2), qsaTailCommitBatch (B=16/32), qsaRingAppendSlots (1/12/24, S=1/4) -> 0-ULP OK\n", .{});
}

test "gpu-nax: wave12 qsa mixed and tail parity" {
    mlx.installErrorHandler();
    if (mlx.noGpuBackend() or !sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    try runWave12QsaMixedAndTailParity(mlx.gpuStream());
}

test "gpu-nax: qsa parity" {
    mlx.installErrorHandler();
    if (mlx.noGpuBackend() or !sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    try runParityTests(mlx.gpuStream());
}

/// Wave 28B-1 parity check for `qsaScoreDecodePooled` (`QSA_KERNEL == 43`) + raised `qsaSelectTopBlocksBatch` (`B <= 256`):
/// verifies 0-ULP bit-exact scores and exact int32 selected block IDs against chunked `qsaScoreDecodeWithExtraBatch`
/// at `B = 16` and `B = 32` (crossing the old `16` cap) with permuted `slot_rows`, mixed `n_q`/`nb_hist`/`n_htail`/`n_extra`,
/// and both 4D `[1, 4, M_tot, 128]` and 3D `[M_tot, 4, 128]` query layouts.
pub fn runWave28QsaScorePooledParity(st: mlx.mlx_stream) !void {
    if (!mlx.streamIsGpu(st)) return;
    const alloc = std.heap.c_allocator;
    const ratio: c_int = 4;
    const rope_dims: c_int = 64;
    const rope_theta: f32 = 1000000.0;
    const eps: f32 = 1e-6;
    const block_topk: c_int = 64;
    const pool_cap: c_int = 40;
    const nb_cap: c_int = 160;
    const tail_cap: c_int = 3;
    const st3 = [_]c_int{ 1, 1, 1 };

    const pooled_k_pool = try testRandBf16(&[_]c_int{ pool_cap, nb_cap, QSA_IDX_DIM }, 0x28B3_0001, st);
    defer _ = mlx.mlx_array_free(pooled_k_pool);
    const raw_tail_pool = try testRandBf16(&[_]c_int{ pool_cap, tail_cap, QSA_IDX_DIM }, 0x28B3_0002, st);
    defer _ = mlx.mlx_array_free(raw_tail_pool);
    const ikn = try testRandBf16(&[_]c_int{QSA_IDX_DIM}, 0x28B3_0003, st);
    defer _ = mlx.mlx_array_free(ikn);
    try mlx.check(mlx.mlx_array_eval(pooled_k_pool));
    try mlx.check(mlx.mlx_array_eval(raw_tail_pool));
    try mlx.check(mlx.mlx_array_eval(ikn));

    const dep_val = [_]i32{7};
    const dep_arr = mlx.mlx_array_new_data(&dep_val, &[_]c_int{1}, 1, .int32);
    defer _ = mlx.mlx_array_free(dep_arr);

    for ([_]usize{ 16, 32 }) |n_b| {
        const max_b: usize = 32;
        var ws: [max_b]c_int = undefined;
        var p0s: [max_b]c_int = undefined;
        var row_offs: [max_b]c_int = undefined;
        var slot_buf: [max_b]i32 = undefined;
        var nb_hs: [max_b]c_int = undefined;
        var n_htails: [max_b]c_int = undefined;
        var n_extras: [max_b]c_int = undefined;
        var m_tot: c_int = 0;
        var w_max: c_int = 1;
        var nb_max: c_int = 1;
        for (0..n_b) |k| {
            ws[k] = @intCast((k % 5) + 1);
            p0s[k] = 100 * ratio + @as(c_int, @intCast((k * 13) % 180));
            row_offs[k] = m_tot;
            m_tot += ws[k];
            slot_buf[k] = @intCast((k * 7 + 3) % @as(usize, @intCast(pool_cap)));
            nb_hs[k] = @divTrunc(p0s[k], ratio);
            n_htails[k] = p0s[k] - nb_hs[k] * ratio;
            n_extras[k] = @divTrunc(n_htails[k] + ws[k], ratio);
            w_max = @max(w_max, ws[k]);
            nb_max = @max(nb_max, nb_hs[k] + n_extras[k]);
        }

        const q_idx_4d = try testRandBf16(&[_]c_int{ 1, QSA_IDX_HEADS, m_tot, QSA_IDX_DIM }, @intCast(0x28B4_0000 + n_b), st);
        defer _ = mlx.mlx_array_free(q_idx_4d);
        const kraw_3d = try testRandBf16(&[_]c_int{ 1, m_tot, QSA_IDX_DIM }, @intCast(0x28B5_0000 + n_b), st);
        defer _ = mlx.mlx_array_free(kraw_3d);
        try mlx.check(mlx.mlx_array_eval(q_idx_4d));
        try mlx.check(mlx.mlx_array_eval(kraw_3d));

        // Also build 3D [M_tot, 4, 128] q_all and 2D [M_tot, 128] kraw_all view to verify both layouts.
        var q_sq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_sq);
        try mlx.check(mlx.mlx_reshape(&q_sq, q_idx_4d, &[_]c_int{ QSA_IDX_HEADS, m_tot, QSA_IDX_DIM }, 3, st));
        var q_tr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_tr);
        try mlx.check(mlx.mlx_transpose_axes(&q_tr, q_sq, &[_]c_int{ 1, 0, 2 }, 3, st));
        var q_idx_3d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_idx_3d);
        try mlx.check(mlx.mlx_contiguous(&q_idx_3d, q_tr, false, st));
        var kraw_2d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(kraw_2d);
        try mlx.check(mlx.mlx_reshape(&kraw_2d, kraw_3d, &[_]c_int{ m_tot, QSA_IDX_DIM }, 2, st));

        const slot_arr = mlx.mlx_array_new_data(&slot_buf, &[_]c_int{@intCast(n_b)}, 1, .int32);
        defer _ = mlx.mlx_array_free(slot_arr);

        var pools_sl: [max_b]mlx.mlx_array = @splat(.{ .ctx = null });
        var tails_sl: [max_b]?mlx.mlx_array = @splat(null);
        var gids: [max_b]?mlx.mlx_array = @splat(null);
        var vflags: [max_b]?mlx.mlx_array = @splat(null);
        defer for (0..n_b) |k| {
            if (pools_sl[k].ctx != null) _ = mlx.mlx_array_free(pools_sl[k]);
            if (tails_sl[k]) |a| _ = mlx.mlx_array_free(a);
            if (gids[k]) |a| _ = mlx.mlx_array_free(a);
            if (vflags[k]) |a| _ = mlx.mlx_array_free(a);
        };

        var p_lanes: [max_b]QsaScorePooledLane = undefined;
        var b_lanes: [max_b]QsaScoreBatchLane = undefined;
        var sel_lanes: [max_b]QsaSelectBatchLane = undefined;

        for (0..n_b) |k| {
            const sr_k: c_int = slot_buf[k];
            pools_sl[k] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&pools_sl[k], pooled_k_pool, &[_]c_int{ sr_k, 0, 0 }, 3, &[_]c_int{ sr_k + 1, nb_hs[k], QSA_IDX_DIM }, 3, &st3, 3, st));
            if (n_htails[k] > 0) {
                var t_sl = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(t_sl);
                try mlx.check(mlx.mlx_slice(&t_sl, raw_tail_pool, &[_]c_int{ sr_k, 0, 0 }, 3, &[_]c_int{ sr_k + 1, n_htails[k], QSA_IDX_DIM }, 3, &st3, 3, st));
                tails_sl[k] = t_sl;
            }
            if (n_extras[k] > 0) {
                var gb: [8 * 16 * 4]i32 = @splat(0);
                var vb: [8 * 16]i32 = @splat(0);
                for (0..@intCast(n_extras[k])) |bi| {
                    for (0..@intCast(ws[k])) |r| {
                        const vi = bi * @as(usize, @intCast(ws[k])) + r;
                        vb[vi] = if ((n_htails[k] + @as(c_int, @intCast(r)) + 1) >= @as(c_int, @intCast((bi + 1) * 4))) 1 else 0;
                        for (0..4) |j| {
                            const pos_i = @as(c_int, @intCast(bi * 4 + j));
                            gb[vi * 4 + j] = @min(pos_i, n_htails[k] + @as(c_int, @intCast(r)));
                        }
                    }
                }
                gids[k] = mlx.mlx_array_new_data(&gb, &[_]c_int{n_extras[k] * ws[k] * 4}, 1, .int32);
                vflags[k] = mlx.mlx_array_new_data(&vb, &[_]c_int{n_extras[k] * ws[k]}, 1, .int32);
            }
            p_lanes[k] = .{
                .row_off = row_offs[k],
                .n_q = ws[k],
                .gather_ids = gids[k],
                .vis_flags = vflags[k],
                .nb_hist = nb_hs[k],
                .n_extra = n_extras[k],
                .n_htail = n_htails[k],
                .abs_blk0 = nb_hs[k] * ratio,
            };
            b_lanes[k] = .{
                .row_off = row_offs[k],
                .n_q = ws[k],
                .pooled_k = pools_sl[k],
                .tail_opt = tails_sl[k],
                .gather_ids = gids[k],
                .vis_flags = vflags[k],
                .nb_hist = nb_hs[k],
                .n_extra = n_extras[k],
                .n_htail = n_htails[k],
                .abs_blk0 = nb_hs[k] * ratio,
            };
            sel_lanes[k] = .{
                .row_off = row_offs[k],
                .n_q = ws[k],
                .nb = nb_hs[k] + n_extras[k],
                .offset = (nb_hs[k] + n_extras[k]) * ratio,
            };
        }

        // Single-launch pooled score (both 4D and 3D layouts) + single-launch select (B <= 256).
        const sc_pool = try qsaScoreDecodePooled(q_idx_4d, kraw_3d, pooled_k_pool, raw_tail_pool, ikn, slot_arr, dep_arr, p_lanes[0..n_b], ratio, rope_dims, rope_theta, eps, st);
        defer _ = mlx.mlx_array_free(sc_pool);
        const sc_pool_3d = try qsaScoreDecodePooled(q_idx_3d, kraw_2d, pooled_k_pool, raw_tail_pool, ikn, slot_arr, null, p_lanes[0..n_b], ratio, rope_dims, rope_theta, eps, st);
        defer _ = mlx.mlx_array_free(sc_pool_3d);
        const blk_pool = try qsaSelectTopBlocksBatch(sc_pool, sel_lanes[0..n_b], ratio, block_topk, m_tot, st);
        defer _ = mlx.mlx_array_free(blk_pool);

        const sp_h = try readHostF32(alloc, sc_pool, st);
        defer alloc.free(sp_h);
        const sp3_h = try readHostF32(alloc, sc_pool_3d, st);
        defer alloc.free(sp3_h);
        const bp_h = try readHostI32(alloc, blk_pool, st);
        defer alloc.free(bp_h);

        // Reference via 16-lane chunks of qsaScoreDecodeWithExtraBatch + qsaSelectTopBlocksBatch.
        const wm_u: usize = @intCast(w_max);
        const nbm_u: usize = @intCast(nb_max);
        const kb_u: usize = @intCast(@min(nb_max, block_topk));
        var c0: usize = 0;
        while (c0 < n_b) : (c0 += 16) {
            const c1 = @min(n_b, c0 + 16);
            const sc_ref = try qsaScoreDecodeWithExtraBatch(q_idx_4d, kraw_3d, ikn, b_lanes[c0..c1], ratio, rope_dims, rope_theta, eps, st);
            defer _ = mlx.mlx_array_free(sc_ref);
            const rsh = mlx.getShape(sc_ref);
            const rw_u: usize = @intCast(rsh[1]);
            const rnb_u: usize = @intCast(rsh[2]);
            const sr_h = try readHostF32(alloc, sc_ref, st);
            defer alloc.free(sr_h);

            var sel_sub: [16]QsaSelectBatchLane = undefined;
            var ch_m: c_int = 0;
            for (c0..c1) |k| {
                sel_sub[k - c0] = sel_lanes[k];
                sel_sub[k - c0].row_off = ch_m;
                ch_m += ws[k];
            }
            const blk_ref = try qsaSelectTopBlocksBatch(sc_ref, sel_sub[0 .. c1 - c0], ratio, block_topk, ch_m, st);
            defer _ = mlx.mlx_array_free(blk_ref);
            const br_h = try readHostI32(alloc, blk_ref, st);
            defer alloc.free(br_h);

            for (c0..c1) |k| {
                const lk = k - c0;
                const nb_k: usize = @intCast(nb_hs[k] + n_extras[k]);
                for (0..@intCast(ws[k])) |r| {
                    for (0..nb_k) |bi| {
                        const p_idx = (k * wm_u + r) * nbm_u + bi;
                        const r_idx = (lk * rw_u + r) * rnb_u + bi;
                        try std.testing.expectEqual(@as(u32, @bitCast(sr_h[r_idx])), @as(u32, @bitCast(sp_h[p_idx])));
                        try std.testing.expectEqual(@as(u32, @bitCast(sr_h[r_idx])), @as(u32, @bitCast(sp3_h[p_idx])));
                    }
                    const p_row: usize = @as(usize, @intCast(row_offs[k])) + r;
                    const r_row: usize = @as(usize, @intCast(sel_sub[lk].row_off)) + r;
                    for (0..kb_u) |ki| {
                        try std.testing.expectEqual(br_h[r_row * kb_u + ki], bp_h[p_row * kb_u + ki]);
                    }
                }
            }
        }
    }
    // Edge case: B = 1 with nb_hist = 0, n_extra = 1 (n_htail = 2, n_q = 5) — exercises
    // n_hist_tgs_max == 0 in QSA_KERNEL == 43 and B = 1 padded meta_len == 8 in qsaSelectTopBlocksBatch.
    {
        const w1: c_int = 5;
        const ht1: c_int = 2;
        const nex1: c_int = 1;
        const sr1: c_int = 5;
        const q_1 = try testRandBf16(&[_]c_int{ 1, QSA_IDX_HEADS, w1, QSA_IDX_DIM }, 0x28B6_0001, st);
        defer _ = mlx.mlx_array_free(q_1);
        const kr_1 = try testRandBf16(&[_]c_int{ 1, w1, QSA_IDX_DIM }, 0x28B6_0002, st);
        defer _ = mlx.mlx_array_free(kr_1);
        try mlx.check(mlx.mlx_array_eval(q_1));
        try mlx.check(mlx.mlx_array_eval(kr_1));

        var gb1: [5 * 4]i32 = @splat(0);
        var vb1: [5]i32 = @splat(0);
        for (0..@intCast(w1)) |r| {
            vb1[r] = if (ht1 + @as(c_int, @intCast(r)) + 1 >= ratio) 1 else 0;
            for (0..4) |j| {
                gb1[r * 4 + j] = @min(@as(c_int, @intCast(j)), ht1 + @as(c_int, @intCast(r)));
            }
        }
        const g1_arr = mlx.mlx_array_new_data(&gb1, &[_]c_int{w1 * 4}, 1, .int32);
        defer _ = mlx.mlx_array_free(g1_arr);
        const v1_arr = mlx.mlx_array_new_data(&vb1, &[_]c_int{w1}, 1, .int32);
        defer _ = mlx.mlx_array_free(v1_arr);
        const slot1_val = [_]i32{sr1};
        const slot1_arr = mlx.mlx_array_new_data(&slot1_val, &[_]c_int{1}, 1, .int32);
        defer _ = mlx.mlx_array_free(slot1_arr);

        const lane1 = [_]QsaScorePooledLane{.{
            .row_off = 0,
            .n_q = w1,
            .gather_ids = g1_arr,
            .vis_flags = v1_arr,
            .nb_hist = 0,
            .n_extra = nex1,
            .n_htail = ht1,
            .abs_blk0 = 0,
        }};
        const sc1 = try qsaScoreDecodePooled(q_1, kr_1, pooled_k_pool, raw_tail_pool, ikn, slot1_arr, dep_arr, &lane1, ratio, rope_dims, rope_theta, eps, st);
        defer _ = mlx.mlx_array_free(sc1);

        var t1_sl = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(t1_sl);
        try mlx.check(mlx.mlx_slice(&t1_sl, raw_tail_pool, &[_]c_int{ sr1, 0, 0 }, 3, &[_]c_int{ sr1 + 1, ht1, QSA_IDX_DIM }, 3, &st3, 3, st));
        var t1_2d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(t1_2d);
        try mlx.check(mlx.mlx_reshape(&t1_2d, t1_sl, &[_]c_int{ ht1, QSA_IDX_DIM }, 2, st));
        var kr1_2d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(kr1_2d);
        try mlx.check(mlx.mlx_reshape(&kr1_2d, kr_1, &[_]c_int{ w1, QSA_IDX_DIM }, 2, st));
        const cat_ins = [_]mlx.mlx_array{ t1_2d, kr1_2d };
        const cat_vec = mlx.mlx_vector_array_new_data(&cat_ins, cat_ins.len);
        defer _ = mlx.mlx_vector_array_free(cat_vec);
        var cat1_2d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cat1_2d);
        try mlx.check(mlx.mlx_concatenate_axis(&cat1_2d, cat_vec, 0, st));

        const ref1 = try qsaScoreExtraBlocks(q_1, cat1_2d, ikn, g1_arr, v1_arr, w1, nex1, ratio, rope_dims, 0, rope_theta, eps, st);
        defer _ = mlx.mlx_array_free(ref1);

        const s1_h = try readHostF32(alloc, sc1, st);
        defer alloc.free(s1_h);
        const r1_h = try readHostF32(alloc, ref1, st);
        defer alloc.free(r1_h);
        try std.testing.expectEqual(r1_h.len, s1_h.len);
        for (r1_h, s1_h) |rv, gv| {
            try std.testing.expectEqual(@as(u32, @bitCast(rv)), @as(u32, @bitCast(gv)));
        }

        const sel1 = [_]QsaSelectBatchLane{.{
            .row_off = 0,
            .n_q = w1,
            .nb = nex1,
            .offset = ht1,
        }};
        const blk1 = try qsaSelectTopBlocksBatch(sc1, &sel1, ratio, block_topk, w1, st);
        defer _ = mlx.mlx_array_free(blk1);
        const b1_h = try readHostI32(alloc, blk1, st);
        defer alloc.free(b1_h);
        try std.testing.expectEqual(@as(usize, @intCast(w1)), b1_h.len);
        // Single block (nb=1): block 0 is selected iff score > -inf (i.e. vis_flag == 1), else QSA_SENTINEL.
        for (0..@intCast(w1)) |r| {
            const exp: i32 = if (vb1[r] != 0) 0 else QSA_SENTINEL;
            try std.testing.expectEqual(exp, b1_h[r]);
        }
    }
    std.debug.print("[wave28-qsa-score-pooled-parity] qsaScoreDecodePooled (K43, 4D+3D, B=1 nb_hist=0) + qsaSelectTopBlocksBatch (B=1/16/32) -> 0-ULP OK\n", .{});
}

test "gpu-nax: wave28 qsa score decode pooled parity" {
    mlx.installErrorHandler();
    if (mlx.noGpuBackend() or !sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    try runWave28QsaScorePooledParity(mlx.gpuStream());
}
