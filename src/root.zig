// SPDX-License-Identifier: Apache-2.0
//! TurboNAX v2 — Pure Quicksilver Composable Kernel Groups & Zero-Overhead DAG Fusions.
//!
//! Zero MLX dependency. Generic-first organization with strict Standard BF16 vs. Fast 8-bit separation:
//! - `nax_bf16`: Generic Standard BF16 NAX composable kernel group (14 graphs)
//! - `nax_int8`: Generic Fast 8-bit NAX composable kernel group (21 graphs)
//! - `attn`: Generic QSA sparse attention composable kernel group (9 graphs: 7 BF16 + 2 INT8)
//! - `qwen4`: Qwen4 model-specific kernel group (13 graphs: `shared/bf16/int8`)
//! - `oracles`: MLX-free float64 reference oracles (`w8a8_block_f64`, `hint8_gemv_f64`, `nax_attention_f64`, `lane_attn_f64`)
//! - `pack`: `hint8-rf` offline pack reader/writer/retrofit
//! - `tune`, `host`, `dispatch_env`: machine tuning tables, host operand builders, and env parsers.

const std = @import("std");

pub const nax_bf16 = @import("turbonax_nax_bf16");
pub const nax_int8 = @import("turbonax_nax_int8");
pub const attn = @import("turbonax_attn");
pub const qwen4 = @import("turbonax_qwen4");
pub const fusion_generated = @import("turbonax_fusion_generated");

pub const tune = @import("tune.zig");
pub const host = @import("host.zig");
pub const dispatch_env = @import("dispatch_env.zig");

pub const pack = struct {
    pub const rf = @import("pack/rf.zig");
    pub const files = @import("pack/files.zig");
    pub const writer = @import("pack/writer.zig");
    pub const retrofit = @import("pack/retrofit.zig");
};

pub const oracles = struct {
    pub const w8a8_block_f64 = @import("oracles/w8a8_block_f64.zig");
    pub const hint8_gemv_f64 = @import("oracles/hint8_gemv_f64.zig");
    pub const nax_attention_f64 = @import("oracles/nax_attention_f64.zig");
    pub const lane_attn_f64 = @import("oracles/lane_attn_f64.zig");
};

test "turbonax v2: root exports all 63 generated Metal 4.0 DAG shaders across all 4 kernel groups" {
    try std.testing.expectEqual(@as(usize, 14), nax_bf16.graphs.GRAPHS.len);
    try std.testing.expectEqual(@as(usize, 21), nax_int8.graphs.GRAPHS.len);
    try std.testing.expectEqual(@as(usize, 15), attn.graphs.GRAPHS.len);
    try std.testing.expectEqual(@as(usize, 13), qwen4.graphs.GRAPHS.len);

    // Spot-check generated MSL bundles from every group and verify zero MLX references.
    inline for (.{
        fusion_generated.nax_bf16_gemm_nt_bf16_metal_msl,
        fusion_generated.nax_bf16_q4_g64_row_inv_bf16_metal_msl,
        fusion_generated.nax_bf16_sigtab_sigmoid_gate_mul_bf16_metal_msl,
        fusion_generated.nax_int8_gemm_i8_b256f_bf16_metal_msl,
        fusion_generated.nax_int8_gemv_i8_b256f_m4_bf16_metal_msl,
        fusion_generated.nax_int8_hint4l_g16_m8_unpack_i8_metal_msl,
        fusion_generated.nax_int8_moe_router_decode_bf16_metal_msl,
        fusion_generated.nax_int8_moe_router_prefill_i8_bf16_metal_msl,
        fusion_generated.nax_int8_moe_det5_hash_build_metal_msl,
        fusion_generated.nax_int8_moe_det5_finalize_shared_bf16_metal_msl,
        fusion_generated.nax_int8_moe_i8_b256f_scatter_det5_metal_msl,
        fusion_generated.qsa_score_decode_pooled_bf16_metal_msl,
        fusion_generated.qsa_score_int8_metal_msl,
        fusion_generated.qsa_select_topk_metal_msl,
        fusion_generated.qsa_gather_decode_partial_bf16_metal_msl,
        fusion_generated.qsa_gather_decode_merge_bf16_metal_msl,
        fusion_generated.qsa_tree_decode_batch_bf16_metal_msl,
        fusion_generated.int8_row_quant_metal_msl,
        fusion_generated.qwen4_gdn_chunk_inplace_metal_msl,
        fusion_generated.qwen4_hc_mix_metal_msl,
        fusion_generated.qwen4_ple_conv_metal_msl,
        fusion_generated.qwen4_int8_h256_rot_quant_metal_msl,
        fusion_generated.qwen4_int8_attn_gate_mul_rot_bf16_metal_msl,
        fusion_generated.qwen4_int8_strided_attn_gate_quant_metal_msl,
        fusion_generated.qwen4_int8_gdn_norm_gate_quant_metal_msl,
        fusion_generated.qwen4_int8_h256_rot_bf16_metal_msl,
        fusion_generated.qwen4_int8_h256_rot_f16_metal_msl,
    }) |msl| {
        try std.testing.expect(msl.len > 1024);
        try std.testing.expect(std.mem.indexOf(u8, msl, "mlx/") == null);
    }
}
