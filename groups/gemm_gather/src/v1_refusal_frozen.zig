// SPDX-License-Identifier: Apache-2.0
//! What v1 answered on the refusal grids of `refusal_parity_test.zig` (test data only).
//!
//! Written by `refusal_grid.writeFrozenTable` from a run of v1's own host predicates (the `refusal.zig` files of the
//! v1 narrow, mlx_gemm, decoded_gather and gather modules) at commit 40ff85a9, not typed by hand. Those files did not
//! change between there and their removal. A row is a fact about v1. Never change one to make a test pass: a
//! deliberate difference of v2 goes into the test's `AllowedDiff` list with its reason.

const refusal_grid = @import("refusal_grid");

pub const NARROW = [_]refusal_grid.FrozenRow{
    .{ .name = "narrow_l0", .v1_ok = false },
    .{ .name = "narrow_l1", .v1_ok = true },
    .{ .name = "narrow_l2", .v1_ok = true },
    .{ .name = "narrow_k0", .v1_ok = true },
    .{ .name = "narrow_k255", .v1_ok = false },
    .{ .name = "narrow_k256", .v1_ok = true },
    .{ .name = "narrow_k257", .v1_ok = false },
    .{ .name = "narrow_w31", .v1_ok = false },
    .{ .name = "narrow_w32", .v1_ok = true },
    .{ .name = "narrow_w33", .v1_ok = false },
    .{ .name = "narrow_k_mismatch", .v1_ok = false },
    .{ .name = "narrow_out_f16", .v1_ok = true },
    .{ .name = "narrow_out_f32", .v1_ok = true },
    .{ .name = "narrow_out_i8", .v1_ok = false },
    .{ .name = "narrow_x_f16", .v1_ok = false },
    .{ .name = "narrow_x_misaligned", .v1_ok = true },
};

pub const MLX_GEMM = [_]refusal_grid.FrozenRow{
    .{ .name = "mlx_m0", .v1_ok = false },
    .{ .name = "mlx_m1", .v1_ok = true },
    .{ .name = "mlx_n0", .v1_ok = false },
    .{ .name = "mlx_n1", .v1_ok = true },
    .{ .name = "mlx_k0", .v1_ok = false },
    .{ .name = "mlx_k1", .v1_ok = true },
    .{ .name = "mlx_k_mismatch", .v1_ok = false },
    .{ .name = "mlx_a_f16_b_f32", .v1_ok = true },
    .{ .name = "mlx_a_u8", .v1_ok = false },
    .{ .name = "mlx_y_misaligned", .v1_ok = true },
};

/// v1's decoded gather had no launcher of its own: these rows are its written specification.
pub const DECODED_GATHER = [_]refusal_grid.FrozenRow{
    .{ .name = "dg_plain_p63", .v1_ok = false },
    .{ .name = "dg_plain_p64", .v1_ok = true },
    .{ .name = "dg_plain_p65", .v1_ok = true },
    .{ .name = "dg_plain_k63", .v1_ok = false },
    .{ .name = "dg_plain_k64", .v1_ok = true },
    .{ .name = "dg_plain_n64", .v1_ok = false },
    .{ .name = "dg_plain_n127", .v1_ok = false },
    .{ .name = "dg_plain_n128", .v1_ok = true },
    .{ .name = "dg_plain_e0", .v1_ok = false },
    .{ .name = "dg_plain_f32", .v1_ok = false },
    .{ .name = "dg_gu_p63", .v1_ok = false },
    .{ .name = "dg_gu_p64", .v1_ok = true },
    .{ .name = "dg_gu_n63", .v1_ok = false },
    .{ .name = "dg_gu_n64", .v1_ok = true },
    .{ .name = "dg_gu_k63", .v1_ok = false },
};

pub const GATHER_PLAIN = [_]refusal_grid.FrozenRow{
    .{ .name = "plain_np_m12_e2", .v1_ok = false },
    .{ .name = "plain_np_m15_e1", .v1_ok = false },
    .{ .name = "plain_np_m16_e4", .v1_ok = true },
    .{ .name = "plain_np_m16_e5", .v1_ok = false },
    .{ .name = "plain_np_m20_e8", .v1_ok = false },
    .{ .name = "plain_np_m31_e8", .v1_ok = false },
    .{ .name = "plain_np_m32_e8", .v1_ok = true },
    .{ .name = "plain_pr_m12_e2", .v1_ok = false },
    .{ .name = "plain_pr_m15_e1", .v1_ok = false },
    .{ .name = "plain_pr_m16_e8", .v1_ok = true },
    .{ .name = "plain_pr_m20_e8", .v1_ok = true },
    .{ .name = "plain_rmap_ok", .v1_ok = true },
    .{ .name = "plain_rmap_len_mismatch", .v1_ok = false },
    .{ .name = "plain_rmap_u32_under", .v1_ok = true },
    .{ .name = "plain_rmap_u32_limit", .v1_ok = false },
    .{ .name = "plain_e0", .v1_ok = false },
    .{ .name = "plain_e2048", .v1_ok = true },
    .{ .name = "plain_e2049", .v1_ok = false },
    .{ .name = "plain_k31", .v1_ok = false },
    .{ .name = "plain_k32", .v1_ok = true },
    .{ .name = "plain_n31", .v1_ok = false },
    .{ .name = "plain_n32", .v1_ok = true },
    .{ .name = "plain_mxfp4_g32", .v1_ok = true },
    .{ .name = "plain_mx_bad_g64", .v1_ok = false },
    .{ .name = "plain_affine2_g64", .v1_ok = true },
    .{ .name = "plain_affine3_g64", .v1_ok = true },
    .{ .name = "plain_affine4_g64", .v1_ok = true },
    .{ .name = "plain_affine8_g128", .v1_ok = true },
    .{ .name = "plain_affine_bad_bits5", .v1_ok = false },
    .{ .name = "plain_affine_bad_g16", .v1_ok = false },
    .{ .name = "plain_k_not_mult_group", .v1_ok = false },
    .{ .name = "plain_wcols_mismatch", .v1_ok = false },
    .{ .name = "plain_scales_shape_mismatch", .v1_ok = false },
    .{ .name = "plain_x_misaligned", .v1_ok = true },
};

pub const GATHER_PAIRED = [_]refusal_grid.FrozenRow{
    .{ .name = "pair_np_m12_e2", .v1_ok = false },
    .{ .name = "pair_np_m15_e1", .v1_ok = false },
    .{ .name = "pair_np_m16_e4", .v1_ok = true },
    .{ .name = "pair_np_m20_e8", .v1_ok = false },
    .{ .name = "pair_np_m32_e8", .v1_ok = true },
    .{ .name = "pair_esc_e7", .v1_ok = false },
    .{ .name = "pair_esc_e8", .v1_ok = true },
    .{ .name = "pair_swiglu_epi1_ok", .v1_ok = true },
    .{ .name = "pair_sigtab_65535", .v1_ok = false },
    .{ .name = "pair_sigtab_f32", .v1_ok = false },
    .{ .name = "pair_up_bank_mismatch", .v1_ok = false },
    .{ .name = "pair_row_wt_ok", .v1_ok = true },
    .{ .name = "pair_row_wt_m_minus_1", .v1_ok = false },
};

pub const GATHER_PAIRED_FUSED = [_]refusal_grid.FrozenRow{
    .{ .name = "pair_fused_pr_m12_e2", .v1_ok = false },
    .{ .name = "pair_fused_pr_m20_e8", .v1_ok = true },
    .{ .name = "pair_fused_wn32", .v1_ok = false },
    .{ .name = "pair_fused_wn64", .v1_ok = true },
    .{ .name = "pair_fused_sigtab_65535", .v1_ok = false },
    .{ .name = "pair_fused_row_wt_m_minus_1", .v1_ok = false },
};

pub const GATHER_ROUTED = [_]refusal_grid.FrozenRow{
    .{ .name = "routed_ok", .v1_ok = true },
    .{ .name = "routed_pr_m12_e2", .v1_ok = false },
    .{ .name = "routed_pr_m20_e8", .v1_ok = true },
    .{ .name = "routed_wn32", .v1_ok = false },
    .{ .name = "routed_esc_e7", .v1_ok = false },
    .{ .name = "routed_esc_e8", .v1_ok = true },
    .{ .name = "routed_rw_m_minus_1", .v1_ok = false },
    .{ .name = "routed_rw_bf16", .v1_ok = false },
};

pub const GATHER_STAGED = [_]refusal_grid.FrozenRow{
    .{ .name = "stg_m12_e2", .v1_ok = false },
    .{ .name = "stg_m15_e1", .v1_ok = false },
    .{ .name = "stg_m16_e8", .v1_ok = true },
    .{ .name = "stg_k32", .v1_ok = false },
    .{ .name = "stg_k64", .v1_ok = true },
    .{ .name = "stg_n32", .v1_ok = false },
    .{ .name = "stg_n64", .v1_ok = true },
    .{ .name = "stg_affine_refused", .v1_ok = false },
    .{ .name = "stg_wide_down_k32", .v1_ok = true },
    .{ .name = "stg_scat_k1", .v1_ok = true },
    .{ .name = "stg_scat_k8", .v1_ok = true },
    .{ .name = "stg_scat_k9", .v1_ok = false },
    .{ .name = "stg_scat_indivisible", .v1_ok = false },
    .{ .name = "stg_pair_esc_e7", .v1_ok = false },
    .{ .name = "stg_pair_esc_e8", .v1_ok = true },
    .{ .name = "stg_pair_rw_m_minus_1", .v1_ok = false },
    .{ .name = "stg_pair_rw_bf16", .v1_ok = false },
};
