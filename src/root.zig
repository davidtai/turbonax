// SPDX-License-Identifier: Apache-2.0
//! TurboNAX v2 — Pure Quicksilver Composable Kernel Groups & Zero-Overhead DAG Fusions.
//!
//! Zero MLX dependency. Generic-first organization with strict Standard BF16 vs. Fast 8-bit separation:
//! - `nax_bf16`: Generic Standard BF16 NAX composable kernel group (27 graphs)
//! - `nax_int8`: Generic Fast 8-bit NAX composable kernel group (26 graphs)
//! - `attn`: Generic attention composable kernel group (17 graphs: 13 BF16 + 4 INT8)
//! - `qwen4`: Qwen4 model-specific kernel group (7 graphs: `shared/bf16/int8`)
//! - `ds41`: DS4.1 model-specific kernel group (8 graphs: `shared/bf16/int8`)
//! - `oracles`: MLX-free float64 reference oracles (`w8a8_block_f64`, `hint8_gemv_f64`, `nax_attention_f64`, `lane_attn_f64`)
//! - `pack`: `hint8-rf` offline pack reader/writer/retrofit
//! - `tune`, `host`, `dispatch_env`: machine tuning tables, host operand builders, and env parsers.

const std = @import("std");

pub const nax_bf16 = @import("turbonax_nax_bf16");
pub const nax_int8 = @import("turbonax_nax_int8");
pub const attn = @import("turbonax_attn");
pub const qwen4 = @import("turbonax_qwen4");
pub const ds41 = @import("turbonax_ds41");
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

test "turbonax v2: root exports all 142 generated Metal 4.0 DAG shaders across all 5 kernel groups" {
    try std.testing.expectEqual(@as(usize, 34), nax_bf16.graphs.GRAPHS.len);
    try std.testing.expectEqual(@as(usize, 63), nax_int8.graphs.GRAPHS.len);
    try std.testing.expectEqual(@as(usize, 19), attn.graphs.GRAPHS.len);
    try std.testing.expectEqual(@as(usize, 18), qwen4.graphs.GRAPHS.len);
    try std.testing.expectEqual(@as(usize, 8), ds41.graphs.GRAPHS.len);

    // Spot-check generated MSL bundles from every group and verify zero MLX references.
    inline for (.{
        fusion_generated.nax_bf16_gemm_nt_bf16_metal_msl,
        fusion_generated.nax_bf16_q4_g64_row_inv_bf16_metal_msl,
        fusion_generated.nax_bf16_q4_g64_row_inv_f16_metal_msl,
        fusion_generated.nax_bf16_q4_g64_row_inv_f32_metal_msl,
        fusion_generated.nax_bf16_sigtab_sigmoid_gate_mul_bf16_metal_msl,
        fusion_generated.nax_bf16_sigtab_strided_sigmoid_gate_mul_bf16_metal_msl,
        fusion_generated.nax_bf16_sigtab_swiglu_bf16_metal_msl,
        fusion_generated.nax_bf16_sigtab_swiglu_joined_bf16_metal_msl,
        fusion_generated.nax_int8_gemv_hint8_packed_m1_bf16_metal_msl,
        fusion_generated.nax_int8_hint4l_g16_m8_unpack_i8_metal_msl,
        fusion_generated.nax_int8_lm_head_hint8_block_argmax_metal_msl,
        fusion_generated.nax_int8_lm_head_q4_g64_block_argmax_metal_msl,
        fusion_generated.nax_int8_block_argmax_reduce_pmass_metal_msl,
        fusion_generated.nax_int8_moe_router_decode_bf16_metal_msl,
        fusion_generated.nax_int8_moe_router_decode_f32_metal_msl,
        fusion_generated.nax_int8_moe_router_prefill_i8_bf16_metal_msl,
        fusion_generated.nax_int8_moe_pair_tiles_metal_msl,
        fusion_generated.nax_int8_moe_det_i32_finalize_bf16_metal_msl,
        fusion_generated.nax_int8_moe_det_i32_finalize_shared_bf16_metal_msl,
        fusion_generated.nax_int8_moe_det5_hash_build_metal_msl,
        fusion_generated.nax_int8_moe_det5_finalize_bf16_metal_msl,
        fusion_generated.nax_int8_moe_det5_finalize_shared_bf16_metal_msl,
        fusion_generated.nax_int8_moe_i8_b256f_scatter_det_i32_metal_msl,
        fusion_generated.nax_int8_moe_hint4l_g16_scatter_det_i32_metal_msl,
        fusion_generated.nax_int8_moe_hint4m_g32_scatter_det_i32_metal_msl,
        fusion_generated.nax_int8_moe_i8_b256f_scatter_det5_metal_msl,
        fusion_generated.nax_int8_moe_hint4l_g16_scatter_det5_metal_msl,
        fusion_generated.nax_int8_moe_hint4m_g32_scatter_det5_metal_msl,
        fusion_generated.qsa_score_decode_pooled_bf16_metal_msl,
        fusion_generated.nax_int8_gemm_mxfp4_bf16_metal_msl,
        fusion_generated.nax_prefill_bf16_dk128_wn1_metal_msl,
        fusion_generated.nax_prefill_int8_dk256_wn2_metal_msl,
        fusion_generated.nax_prefill_int8_dk256_wn2_gen_metal_msl,
        fusion_generated.qwen4_gdn_chunk_inplace_metal_msl,
        fusion_generated.qwen4_int8_h256_rot_quant_metal_msl,
        fusion_generated.qwen4_int8_attn_gate_mul_rot_bf16_metal_msl,
        fusion_generated.qwen4_int8_attn_gate_mul_rot_f16_metal_msl,
        fusion_generated.qwen4_int8_strided_attn_gate_quant_metal_msl,
        fusion_generated.qwen4_int8_gdn_norm_gate_rot_bf16_metal_msl,
        fusion_generated.qwen4_int8_gdn_norm_gate_rot_f16_metal_msl,
        fusion_generated.qwen4_int8_gdn_norm_gate_quant_metal_msl,
        fusion_generated.qwen4_int8_rms_norm_rot_bf16_metal_msl,
        fusion_generated.qwen4_int8_rms_norm_rot_f16_metal_msl,
        fusion_generated.qwen4_int8_h256_rot_bf16_metal_msl,
        fusion_generated.qwen4_int8_h256_rot_f16_metal_msl,
        fusion_generated.ds41_sinkhorn_hc4_metal_msl,
        fusion_generated.ds41_int8_h256_rf_quant_metal_msl,
    }) |msl| {
        try std.testing.expect(msl.len > 1024);
        try std.testing.expect(std.mem.indexOf(u8, msl, "mlx/") == null);
    }
}
