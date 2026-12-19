//! Fused GDN / Full-Attention epilogue + H=256 FWHT rotation kernels for HINT8 GEMV/W8A16 decode (`M = 1..16`).

const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const sign_lut = @import("../w8a8/sign_lut.zig");
const SIGN_LUT_HEADER = sign_lut.SIGN_LUT_HEADER;
const MPP_HEADER = @embedFile("../mpp.metal");
const host = @import("../host.zig");

pub const SOURCE = @embedFile("epilogue.metal");

var g_epi_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_dummy_parents_arr: mlx.mlx_array = .{ .ctx = null };
var g_dummy_sync_u32_arr: mlx.mlx_array = .{ .ctx = null };

fn getDummyParentsArr() mlx.mlx_array {
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_epi_mu);
    if (g_dummy_parents_arr.ctx == null) {
        const z: i32 = 0;
        g_dummy_parents_arr = mlx.mlx_array_new_data(&z, &[_]c_int{1}, 1, .int32);
    }
    return g_dummy_parents_arr;
}

fn getDummySyncU32Arr() mlx.mlx_array {
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_epi_mu);
    if (g_dummy_sync_u32_arr.ctx == null) {
        const z: u32 = 0;
        g_dummy_sync_u32_arr = mlx.mlx_array_new_data(&z, &[_]c_int{1}, 1, .uint32);
    }
    return g_dummy_sync_u32_arr;
}

fn bindDepends(x: mlx.mlx_array, dep: mlx.mlx_array) !mlx.mlx_array {
    const ins = [_]mlx.mlx_array{x};
    const deps = [_]mlx.mlx_array{dep};
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    const dv = mlx.mlx_vector_array_new_data(&deps, deps.len);
    defer _ = mlx.mlx_vector_array_free(dv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_depends(&ov, iv, dv));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}
const GdnEpiCfgKey = struct {
    m_rows: c_int,
    hv: c_int,
    z_off: c_int,
    z_stride: c_int,
    eps_bits: u32,
    y_dt: mlx.mlx_dtype,
    z_dt: mlx.mlx_dtype,
    nw_dt: mlx.mlx_dtype,
    rot_dt: mlx.mlx_dtype,
};
const AttnEpiCfgKey = struct {
    h_count: c_int,
    m_rows: c_int,
    q_stride: c_int,
    a_dt: mlx.mlx_dtype,
    q_dt: mlx.mlx_dtype,
    rot_dt: mlx.mlx_dtype,
};
const GdnRotAbCfgKey = struct {
    m_rows: c_int,
    k_dim: c_int,
    hv: c_int,
    rot_dt: mlx.mlx_dtype,
};
const GdnQuantAbCfgKey = struct {
    m_rows: c_int,
    k_dim: c_int,
    hv: c_int,
    x_ndim: c_int,
    bm: c_int,
};
const GdnAbNaxCfgKey = struct {
    m_rows: c_int,
    k_dim: c_int,
    hv: c_int,
    bm: c_int,
    nsg: c_int,
    bk: c_int,
};
const GdnEpiQuantCfgKey = struct {
    m_rows: c_int,
    hv: c_int,
    z_off: c_int,
    z_stride: c_int,
    eps_bits: u32,
    rows_per_sg: c_int,
    ngq_fast: c_int,
    y_dt: mlx.mlx_dtype,
    z_dt: mlx.mlx_dtype,
    nw_dt: mlx.mlx_dtype,
};
const AttnEpiQuantCfgKey = struct {
    h_count: c_int,
    m_rows: c_int,
    q_stride: c_int,
    rows_per_sg: c_int,
    epiq_fast: c_int,
    a_dt: mlx.mlx_dtype,
    q_dt: mlx.mlx_dtype,
};
const GdnVerifyPreCfgKey = struct {
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    t_len: c_int,
    qs: c_int,
    ab_stride: c_int,
    a_off: c_int,
    b_off: c_int,
    dt: mlx.mlx_dtype,
    st: mlx.mlx_dtype,
};
const GdnVerifyPreFusedAbCfgKey = struct {
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    t_len: c_int,
    qs: c_int,
    k_dim: c_int,
    dt: mlx.mlx_dtype,
    st: mlx.mlx_dtype,
};
const GdnVerifyTreeCfgKey = struct {
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    t_len: c_int,
    is_linear: bool,
    dt: mlx.mlx_dtype,
    st: mlx.mlx_dtype,
};
const GdnVerifyTreeNormGateRotCfgKey = struct {
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    t_len: c_int,
    is_linear: bool,
    z_off: c_int,
    z_stride: c_int,
    eps_bits: u32,
    dt: mlx.mlx_dtype,
    st: mlx.mlx_dtype,
    nw_dt: mlx.mlx_dtype,
    rot_dt: mlx.mlx_dtype,
};
const GdnVerify1DispCfgKey = struct {
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    batch: c_int,
    t_len: c_int,
    qs: c_int,
    is_linear: bool,
    fuse_ab: bool,
    state_out_mode: u8,
    out_i8: bool,
    k_or_abs: c_int,
    a_off: c_int,
    b_off: c_int,
    z_off: c_int,
    z_stride: c_int,
    eps_bits: u32,
    dt: mlx.mlx_dtype,
    st: mlx.mlx_dtype,
    nw_dt: mlx.mlx_dtype,
    rot_dt: mlx.mlx_dtype,
};
const AttnPrepCfgKey = struct {
    hq: c_int,
    hk: c_int,
    seq: c_int,
    rd: c_int,
    j_stride: c_int,
    n_idx: c_int,
    idx_hd: c_int,
    with_kraw: bool,
    with_idx_q: bool,
    eps_bits: u32,
    dt: mlx.mlx_dtype,
    qt: mlx.mlx_dtype,
    kt: mlx.mlx_dtype,
    iq_dt: mlx.mlx_dtype,
};
const RmsNormRotCfgKey = struct {
    m_rows: c_int,
    norm_dim: c_int,
    row_dim: c_int,
    eps_bits: u32,
    x_dt: mlx.mlx_dtype,
    nw_dt: mlx.mlx_dtype,
    rot_dt: mlx.mlx_dtype,
};
const GdnVerifyLazyI8CfgKey = struct {
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    batch: c_int,
    state_cap: c_int,
    t_len: c_int,
    qs: c_int,
    k_dim: c_int,
    eps_bits: u32,
    use_row_map: bool,
    use_fork_tree: bool,
    dt: mlx.mlx_dtype,
    st: mlx.mlx_dtype,
    nw_dt: mlx.mlx_dtype,
    prev_pt: mlx.mlx_dtype,
    out_pt: mlx.mlx_dtype,
    tg_sg: c_int,
    dv_slice: c_int,
    epi11_v2: bool,
    inplace_state: bool,
};
const GdnVerifyLazyI8Q8CfgKey = struct {
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    batch: c_int,
    state_cap: c_int,
    t_len: c_int,
    qs: c_int,
    k_dim: c_int,
    eps_bits: u32,
    in_is_q8: bool,
    use_row_map: bool,
    use_fork_tree: bool,
    dt: mlx.mlx_dtype,
    st: mlx.mlx_dtype,
    nw_dt: mlx.mlx_dtype,
    prev_pt: mlx.mlx_dtype,
    out_pt: mlx.mlx_dtype,
    tg_sg: c_int,
    dv_slice: c_int,
};
const GdnVerifySoloLazyCfgKey = struct {
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    t_len: c_int,
    qs: c_int,
    k_dim: c_int,
    is_linear: bool,
    is_fused: bool,
    eps_bits: u32,
    dt: mlx.mlx_dtype,
    st: mlx.mlx_dtype,
    nw_dt: mlx.mlx_dtype,
    rot_dt: mlx.mlx_dtype,
    prev_pt: mlx.mlx_dtype,
    out_pt: mlx.mlx_dtype,
    tg_sg: c_int,
    dv_slice: c_int,
    n_dv_blk: c_int,
};
const GdnCommitBatchCfgKey = struct {
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    batch: c_int,
    mode: u8,
    dt: mlx.mlx_dtype,
    st: mlx.mlx_dtype,
    pt: mlx.mlx_dtype,
};
var g_gdn_epi_cfgs: std.AutoHashMapUnmanaged(GdnEpiCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_gdn_epi_quant_cfgs: std.AutoHashMapUnmanaged(GdnEpiQuantCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_attn_epi_cfgs: std.AutoHashMapUnmanaged(AttnEpiCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_attn_epi_quant_cfgs: std.AutoHashMapUnmanaged(AttnEpiQuantCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_gdn_rotab_cfgs: std.AutoHashMapUnmanaged(GdnRotAbCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_gdn_quant_ab_cfgs: std.AutoHashMapUnmanaged(GdnQuantAbCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_gdn_ab_nax_cfgs: std.AutoHashMapUnmanaged(GdnAbNaxCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_gdn_verify_pre_cfgs: std.AutoHashMapUnmanaged(GdnVerifyPreCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_gdn_verify_pre_fused_ab_cfgs: std.AutoHashMapUnmanaged(GdnVerifyPreFusedAbCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_gdn_verify_tree_cfgs: std.AutoHashMapUnmanaged(GdnVerifyTreeCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_gdn_verify_tree_norm_gate_rot_cfgs: std.AutoHashMapUnmanaged(GdnVerifyTreeNormGateRotCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_gdn_verify_1disp_cfgs: std.AutoHashMapUnmanaged(GdnVerify1DispCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_gdn_verify_lazy_i8_cfgs: std.AutoHashMapUnmanaged(GdnVerifyLazyI8CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_gdn_verify_lazy_i8_q8_cfgs: std.AutoHashMapUnmanaged(GdnVerifyLazyI8Q8CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_gdn_verify_solo_lazy_cfgs: std.AutoHashMapUnmanaged(GdnVerifySoloLazyCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_attn_prep_cfgs: std.AutoHashMapUnmanaged(AttnPrepCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_rms_norm_rot_cfgs: std.AutoHashMapUnmanaged(RmsNormRotCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_gdn_commit_batch_cfgs: std.AutoHashMapUnmanaged(GdnCommitBatchCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var gdn_epi_kernel: ?mlx.mlx_fast_metal_kernel = null;
var attn_epi_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gdn_epi_quant_kernel: ?mlx.mlx_fast_metal_kernel = null;
var attn_epi_quant_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gdn_rotab_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gdn_quant_ab_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gdn_ab_nax_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gdn_verify_pre_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gdn_verify_pre_fused_ab_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gdn_verify_tree_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gdn_verify_tree_norm_gate_rot_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gdn_verify_1disp_kernels: [16]?mlx.mlx_fast_metal_kernel = @splat(null);
var gdn_verify_lazy_i8_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gdn_verify_lazy_i8_row_map_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gdn_verify_lazy_i8_fork_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gdn_verify_lazy_i8_fork_row_map_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gdn_verify_lazy_i8_v2_kernels: [4]?mlx.mlx_fast_metal_kernel = @splat(null);
var gdn_verify_lazy_i8_v2_inplace_kernels: [4]?mlx.mlx_fast_metal_kernel = @splat(null);
var gdn_verify_solo_lazy_inplace_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gdn_verify_solo_lazy_fused_inplace_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gdn_verify_lazy_i8_q8_kernels: [8]?mlx.mlx_fast_metal_kernel = @splat(null);
var attn_prep_kernels: [4]?mlx.mlx_fast_metal_kernel = .{ null, null, null, null };
var rms_norm_rot_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gdn_commit_batch_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gdn_commit_batch_from_in_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gdn_commit_batch_from_in_only_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gdn_commit_batch_from_in_only_row_map_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gdn_commit_batch_from_in_only_q8_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gdn_commit_batch_from_in_only_q8_row_map_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gdn_commit_batch_from_in_only_pathpack_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gdn_commit_batch_from_in_only_pathpack_row_map_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gdn_commit_batch_from_in_only_q8_pathpack_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gdn_commit_batch_from_in_only_q8_pathpack_row_map_kernel: ?mlx.mlx_fast_metal_kernel = null;

pub const GdnCommitBatchOut = struct {
    next_conv: mlx.mlx_array, // [B, 3, C]
    next_state: mlx.mlx_array, // [B, HV, DV, DK]

    pub fn deinit(self: *GdnCommitBatchOut) void {
        if (self.next_conv.ctx != null) _ = mlx.mlx_array_free(self.next_conv);
        if (self.next_state.ctx != null) _ = mlx.mlx_array_free(self.next_state);
        self.* = .{ .next_conv = .{ .ctx = null }, .next_state = .{ .ctx = null } };
    }
};

fn getGdnCommitBatchKernelMode(mode: u8) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_epi_mu);
    if (mode == 9) {
        if (gdn_commit_batch_from_in_only_q8_pathpack_row_map_kernel) |k| return k;
        const k = try buildKernel(
            "tnx_gdn_commit_batch_from_in_only_q8_pathpack_row_map",
            &.{ "state_root_q", "state_root_s", "pk", "pv", "pg", "conv_in", "path_lens", "row_map" },
            &.{ "next_conv", "next_state" },
            "#define EPI_MODE 14\n#define FROM_IN 2\n#define ROW_MAP 1\n#define IN_Q8 1\n#define PATH_PACK 1\n",
        );
        gdn_commit_batch_from_in_only_q8_pathpack_row_map_kernel = k;
        return k;
    }
    if (mode == 8) {
        if (gdn_commit_batch_from_in_only_q8_pathpack_kernel) |k| return k;
        const k = try buildKernel(
            "tnx_gdn_commit_batch_from_in_only_q8_pathpack",
            &.{ "state_root_q", "state_root_s", "pk", "pv", "pg", "conv_in", "path_lens" },
            &.{ "next_conv", "next_state" },
            "#define EPI_MODE 14\n#define FROM_IN 2\n#define IN_Q8 1\n#define PATH_PACK 1\n",
        );
        gdn_commit_batch_from_in_only_q8_pathpack_kernel = k;
        return k;
    }
    if (mode == 7) {
        if (gdn_commit_batch_from_in_only_pathpack_row_map_kernel) |k| return k;
        const k = try buildKernel(
            "tnx_gdn_commit_batch_from_in_only_pathpack_row_map",
            &.{ "state_root", "pk", "pv", "pg", "conv_in", "path_lens", "row_map" },
            &.{ "next_conv", "next_state" },
            "#define EPI_MODE 14\n#define FROM_IN 2\n#define ROW_MAP 1\n#define PATH_PACK 1\n",
        );
        gdn_commit_batch_from_in_only_pathpack_row_map_kernel = k;
        return k;
    }
    if (mode == 6) {
        if (gdn_commit_batch_from_in_only_pathpack_kernel) |k| return k;
        const k = try buildKernel(
            "tnx_gdn_commit_batch_from_in_only_pathpack",
            &.{ "state_root", "pk", "pv", "pg", "conv_in", "path_lens" },
            &.{ "next_conv", "next_state" },
            "#define EPI_MODE 14\n#define FROM_IN 2\n#define PATH_PACK 1\n",
        );
        gdn_commit_batch_from_in_only_pathpack_kernel = k;
        return k;
    }
    if (mode == 5) {
        if (gdn_commit_batch_from_in_only_q8_row_map_kernel) |k| return k;
        const k = try buildKernel(
            "tnx_gdn_commit_batch_from_in_only_q8_row_map",
            &.{ "state_root_q", "state_root_s", "pk", "pv", "pg", "conv_in", "path_lens", "row_map" },
            &.{ "next_conv", "next_state" },
            "#define EPI_MODE 14\n#define FROM_IN 2\n#define ROW_MAP 1\n#define IN_Q8 1\n",
        );
        gdn_commit_batch_from_in_only_q8_row_map_kernel = k;
        return k;
    }
    if (mode == 4) {
        if (gdn_commit_batch_from_in_only_q8_kernel) |k| return k;
        const k = try buildKernel(
            "tnx_gdn_commit_batch_from_in_only_q8",
            &.{ "state_root_q", "state_root_s", "pk", "pv", "pg", "conv_in", "path_lens" },
            &.{ "next_conv", "next_state" },
            "#define EPI_MODE 14\n#define FROM_IN 2\n#define IN_Q8 1\n",
        );
        gdn_commit_batch_from_in_only_q8_kernel = k;
        return k;
    }
    if (mode == 3) {
        if (gdn_commit_batch_from_in_only_row_map_kernel) |k| return k;
        const k = try buildKernel(
            "tnx_gdn_commit_batch_from_in_only_row_map",
            &.{ "state_root", "pk", "pv", "pg", "conv_in", "path_lens", "row_map" },
            &.{ "next_conv", "next_state" },
            "#define EPI_MODE 14\n#define FROM_IN 2\n#define ROW_MAP 1\n",
        );
        gdn_commit_batch_from_in_only_row_map_kernel = k;
        return k;
    }
    if (mode == 2) {
        if (gdn_commit_batch_from_in_only_kernel) |k| return k;
        const k = try buildKernel(
            "tnx_gdn_commit_batch_from_in_only",
            &.{ "state_root", "pk", "pv", "pg", "conv_in", "path_lens" },
            &.{ "next_conv", "next_state" },
            "#define EPI_MODE 14\n#define FROM_IN 2\n",
        );
        gdn_commit_batch_from_in_only_kernel = k;
        return k;
    }
    if (mode == 1) {
        if (gdn_commit_batch_from_in_kernel) |k| return k;
        const k = try buildKernel(
            "tnx_gdn_commit_batch_from_in",
            &.{ "state_root", "state_final", "pk", "pv", "pg", "conv_in", "path_lens" },
            &.{ "next_conv", "next_state" },
            "#define EPI_MODE 14\n#define FROM_IN 1\n",
        );
        gdn_commit_batch_from_in_kernel = k;
        return k;
    }
    if (gdn_commit_batch_kernel) |k| return k;
    const k = try buildKernel(
        "tnx_gdn_commit_batch",
        &.{ "state_root", "state_final", "pk", "pv", "pg", "conv_in", "path_lens" },
        &.{ "next_conv", "next_state" },
        "#define EPI_MODE 14\n",
    );
    gdn_commit_batch_kernel = k;
    return k;
}

fn getGdnVerifyLazyI8Kernel(use_row_map: bool, use_fork_tree: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_epi_mu);
    if (use_fork_tree) {
        if (use_row_map) {
            if (gdn_verify_lazy_i8_fork_row_map_kernel) |k| return k;
            const ins_fk_rm = [_][*:0]const u8{
                "qkv", "x_in", "w_ab", "state_in",
                "prev_pk", "prev_pv", "prev_pg", "prev_conv_in", "prev_path_lens",
                "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "norm_w", "row_map", "lane_modes",
            };
            const outs_fk_rm = [_][*:0]const u8{
                "out_q", "out_s", "pk", "pv", "pg", "conv_in", "committed_state",
            };
            const k = try buildKernel(
                "tnx_gdn_verify_1disp_lazy_commit_i8_fork_row_map",
                &ins_fk_rm,
                &outs_fk_rm,
                SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 1\n#define STATE_OUT 0\n#define OUT_I8 1\n#define LAZY_COMMIT 1\n#define ROW_MAP 1\n#define FORK_TREE 1\n#define PATH_PACK 1\n",
            );
            gdn_verify_lazy_i8_fork_row_map_kernel = k;
            return k;
        }
        if (gdn_verify_lazy_i8_fork_kernel) |k| return k;
        const ins_fk = [_][*:0]const u8{
            "qkv", "x_in", "w_ab", "state_in",
            "prev_pk", "prev_pv", "prev_pg", "prev_conv_in", "prev_path_lens",
            "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "norm_w", "lane_modes",
        };
        const outs_fk = [_][*:0]const u8{
            "out_q", "out_s", "pk", "pv", "pg", "conv_in", "committed_state",
        };
        const k = try buildKernel(
            "tnx_gdn_verify_1disp_lazy_commit_i8_fork",
            &ins_fk,
            &outs_fk,
            SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 1\n#define STATE_OUT 0\n#define OUT_I8 1\n#define LAZY_COMMIT 1\n#define FORK_TREE 1\n#define PATH_PACK 1\n",
        );
        gdn_verify_lazy_i8_fork_kernel = k;
        return k;
    }
    if (use_row_map) {
        if (gdn_verify_lazy_i8_row_map_kernel) |k| return k;
        const ins_rm = [_][*:0]const u8{
            "qkv", "x_in", "w_ab", "state_in",
            "prev_pk", "prev_pv", "prev_pg", "prev_conv_in", "prev_path_lens",
            "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "norm_w", "row_map",
        };
        const outs_rm = [_][*:0]const u8{
            "out_q", "out_s", "pk", "pv", "pg", "conv_in", "committed_state",
        };
        const k = try buildKernel(
            "tnx_gdn_verify_1disp_lazy_commit_i8_row_map",
            &ins_rm,
            &outs_rm,
            SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 1\n#define STATE_OUT 0\n#define OUT_I8 1\n#define LAZY_COMMIT 1\n#define ROW_MAP 1\n",
        );
        gdn_verify_lazy_i8_row_map_kernel = k;
        return k;
    }
    if (gdn_verify_lazy_i8_kernel) |k| return k;
    const ins = [_][*:0]const u8{
        "qkv", "x_in", "w_ab", "state_in",
        "prev_pk", "prev_pv", "prev_pg", "prev_conv_in", "prev_path_lens",
        "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "norm_w",
    };
    const outs = [_][*:0]const u8{
        "out_q", "out_s", "pk", "pv", "pg", "conv_in", "committed_state",
    };
    const k = try buildKernel(
        "tnx_gdn_verify_1disp_lazy_commit_i8",
        &ins,
        &outs,
        SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 1\n#define STATE_OUT 0\n#define OUT_I8 1\n#define LAZY_COMMIT 1\n",
    );
    gdn_verify_lazy_i8_kernel = k;
    return k;
}

fn getGdnVerifyLazyI8V2Kernel(use_row_map: bool, use_fork_tree: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_epi_mu);
    const slot: usize = (@as(usize, @intFromBool(use_fork_tree)) << 1) | @as(usize, @intFromBool(use_row_map));
    if (gdn_verify_lazy_i8_v2_kernels[slot]) |k| {
        return k;
    }
    const outs = [_][*:0]const u8{
        "out_q", "out_s", "pk", "pv", "pg", "conv_in", "committed_state",
    };
    const k = switch (slot) {
        0 => try buildKernel(
            "tnx_gdn_verify_1disp_lazy_commit_i8_v2",
            &.{
                "qkv", "x_in", "w_ab", "state_in",
                "prev_pk", "prev_pv", "prev_pg", "prev_conv_in", "prev_path_lens",
                "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "norm_w",
            },
            &outs,
            SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 1\n#define STATE_OUT 0\n#define OUT_I8 1\n#define LAZY_COMMIT 1\n#define EPI11_V2 1\n",
        ),
        1 => try buildKernel(
            "tnx_gdn_verify_1disp_lazy_commit_i8_row_map_v2",
            &.{
                "qkv", "x_in", "w_ab", "state_in",
                "prev_pk", "prev_pv", "prev_pg", "prev_conv_in", "prev_path_lens",
                "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "norm_w", "row_map",
            },
            &outs,
            SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 1\n#define STATE_OUT 0\n#define OUT_I8 1\n#define LAZY_COMMIT 1\n#define ROW_MAP 1\n#define EPI11_V2 1\n",
        ),
        2 => try buildKernel(
            "tnx_gdn_verify_1disp_lazy_commit_i8_fork_v2",
            &.{
                "qkv", "x_in", "w_ab", "state_in",
                "prev_pk", "prev_pv", "prev_pg", "prev_conv_in", "prev_path_lens",
                "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "norm_w", "lane_modes",
            },
            &outs,
            SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 1\n#define STATE_OUT 0\n#define OUT_I8 1\n#define LAZY_COMMIT 1\n#define FORK_TREE 1\n#define PATH_PACK 1\n#define EPI11_V2 1\n",
        ),
        else => try buildKernel(
            "tnx_gdn_verify_1disp_lazy_commit_i8_fork_row_map_v2",
            &.{
                "qkv", "x_in", "w_ab", "state_in",
                "prev_pk", "prev_pv", "prev_pg", "prev_conv_in", "prev_path_lens",
                "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "norm_w", "row_map", "lane_modes",
            },
            &outs,
            SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 1\n#define STATE_OUT 0\n#define OUT_I8 1\n#define LAZY_COMMIT 1\n#define ROW_MAP 1\n#define FORK_TREE 1\n#define PATH_PACK 1\n#define EPI11_V2 1\n",
        ),
    };
    gdn_verify_lazy_i8_v2_kernels[slot] = k;
    return k;
}

fn getGdnVerifyLazyI8V2InPlaceKernel(use_row_map: bool, use_fork_tree: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_epi_mu);
    const slot: usize = (@as(usize, @intFromBool(use_fork_tree)) << 1) | @as(usize, @intFromBool(use_row_map));
    if (gdn_verify_lazy_i8_v2_inplace_kernels[slot]) |k| {
        return k;
    }
    const outs = [_][*:0]const u8{
        "out_q", "out_s", "pk", "pv", "pg", "conv_in", "state_sync",
    };
    const k = switch (slot) {
        0 => try buildKernel(
            "tnx_gdn_verify_1disp_lazy_commit_i8_v2_inplace",
            &.{
                "qkv", "x_in", "w_ab", "state_in",
                "prev_pk", "prev_pv", "prev_pg", "prev_conv_in", "prev_path_lens",
                "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "norm_w", "state_dep",
            },
            &outs,
            SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 1\n#define STATE_OUT 0\n#define OUT_I8 1\n#define LAZY_COMMIT 1\n#define EPI11_V2 1\n#define INPLACE_STATE 1\n",
        ),
        1 => try buildKernel(
            "tnx_gdn_verify_1disp_lazy_commit_i8_row_map_v2_inplace",
            &.{
                "qkv", "x_in", "w_ab", "state_in",
                "prev_pk", "prev_pv", "prev_pg", "prev_conv_in", "prev_path_lens",
                "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "norm_w", "row_map", "state_dep",
            },
            &outs,
            SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 1\n#define STATE_OUT 0\n#define OUT_I8 1\n#define LAZY_COMMIT 1\n#define ROW_MAP 1\n#define EPI11_V2 1\n#define INPLACE_STATE 1\n",
        ),
        2 => try buildKernel(
            "tnx_gdn_verify_1disp_lazy_commit_i8_fork_v2_inplace",
            &.{
                "qkv", "x_in", "w_ab", "state_in",
                "prev_pk", "prev_pv", "prev_pg", "prev_conv_in", "prev_path_lens",
                "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "norm_w", "lane_modes", "state_dep",
            },
            &outs,
            SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 1\n#define STATE_OUT 0\n#define OUT_I8 1\n#define LAZY_COMMIT 1\n#define FORK_TREE 1\n#define PATH_PACK 1\n#define EPI11_V2 1\n#define INPLACE_STATE 1\n",
        ),
        else => try buildKernel(
            "tnx_gdn_verify_1disp_lazy_commit_i8_fork_row_map_v2_inplace",
            &.{
                "qkv", "x_in", "w_ab", "state_in",
                "prev_pk", "prev_pv", "prev_pg", "prev_conv_in", "prev_path_lens",
                "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "norm_w", "row_map", "lane_modes", "state_dep",
            },
            &outs,
            SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 1\n#define STATE_OUT 0\n#define OUT_I8 1\n#define LAZY_COMMIT 1\n#define ROW_MAP 1\n#define FORK_TREE 1\n#define PATH_PACK 1\n#define EPI11_V2 1\n#define INPLACE_STATE 1\n",
        ),
    };
    gdn_verify_lazy_i8_v2_inplace_kernels[slot] = k;
    return k;
}

fn getGdnVerifySoloLazyInplaceKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_epi_mu);
    if (gdn_verify_solo_lazy_inplace_kernel) |k| return k;
    const ins = [_][*:0]const u8{
        "qkv", "x_in", "w_ab", "state_in",
        "prev_pk", "prev_pv", "prev_pg", "prev_conv_in", "prev_path",
        "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "parents", "state_dep",
    };
    const outs = [_][*:0]const u8{
        "y_out", "pk", "pv", "pg", "conv_in", "state_sync",
    };
    const k = try buildKernel(
        "tnx_gdn_verify_1disp_solo_lazy_inplace",
        &ins,
        &outs,
        SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 1\n#define STATE_OUT 0\n#define OUT_I8 0\n#define LAZY_COMMIT 1\n#define EPI11_V2 1\n#define INPLACE_STATE 1\n#define SOLO_LAZY 1\n#define SOLO_LAZY_FUSED 0\n",
    );
    gdn_verify_solo_lazy_inplace_kernel = k;
    return k;
}

fn getGdnVerifySoloLazyFusedInplaceKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_epi_mu);
    if (gdn_verify_solo_lazy_fused_inplace_kernel) |k| return k;
    const ins = [_][*:0]const u8{
        "qkv", "x_in", "w_ab", "state_in",
        "prev_pk", "prev_pv", "prev_pg", "prev_conv_in", "prev_path",
        "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "norm_w", "parents", "state_dep",
    };
    const outs = [_][*:0]const u8{
        "x_rot", "pk", "pv", "pg", "conv_in", "state_sync",
    };
    const k = try buildKernel(
        "tnx_gdn_verify_1disp_solo_lazy_fused_inplace",
        &ins,
        &outs,
        SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 1\n#define STATE_OUT 0\n#define OUT_I8 0\n#define LAZY_COMMIT 1\n#define EPI11_V2 1\n#define INPLACE_STATE 1\n#define SOLO_LAZY 1\n#define SOLO_LAZY_FUSED 1\n",
    );
    gdn_verify_solo_lazy_fused_inplace_kernel = k;
    return k;
}

fn getGdnVerifyLazyI8Q8Kernel(in_is_q8: bool, use_row_map: bool, use_fork_tree: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_epi_mu);
    const slot: usize = (@as(usize, @intFromBool(use_fork_tree)) << 2) | (@as(usize, @intFromBool(in_is_q8)) << 1) | @as(usize, @intFromBool(use_row_map));
    if (gdn_verify_lazy_i8_q8_kernels[slot]) |k| return k;
    const outs = [_][*:0]const u8{
        "out_q", "out_s", "pk", "pv", "pg", "conv_in", "committed_q", "committed_s",
    };
    const k = switch (slot) {
        0 => try buildKernel(
            "tnx_gdn_verify_1disp_lazy_commit_i8_q8_enter",
            &.{
                "qkv", "x_in", "w_ab", "state_in",
                "prev_pk", "prev_pv", "prev_pg", "prev_conv_in", "prev_path_lens",
                "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "norm_w",
            },
            &outs,
            SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 1\n#define STATE_OUT 0\n#define OUT_I8 1\n#define LAZY_COMMIT 1\n#define IN_Q8 0\n#define OUT_Q8 1\n",
        ),
        1 => try buildKernel(
            "tnx_gdn_verify_1disp_lazy_commit_i8_q8_enter_row_map",
            &.{
                "qkv", "x_in", "w_ab", "state_in",
                "prev_pk", "prev_pv", "prev_pg", "prev_conv_in", "prev_path_lens",
                "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "norm_w", "row_map",
            },
            &outs,
            SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 1\n#define STATE_OUT 0\n#define OUT_I8 1\n#define LAZY_COMMIT 1\n#define ROW_MAP 1\n#define IN_Q8 0\n#define OUT_Q8 1\n",
        ),
        2 => try buildKernel(
            "tnx_gdn_verify_1disp_lazy_commit_i8_q8_steady",
            &.{
                "qkv", "x_in", "w_ab", "state_in_q", "state_in_s",
                "prev_pk", "prev_pv", "prev_pg", "prev_conv_in", "prev_path_lens",
                "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "norm_w",
            },
            &outs,
            SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 1\n#define STATE_OUT 0\n#define OUT_I8 1\n#define LAZY_COMMIT 1\n#define IN_Q8 1\n#define OUT_Q8 1\n",
        ),
        3 => try buildKernel(
            "tnx_gdn_verify_1disp_lazy_commit_i8_q8_steady_row_map",
            &.{
                "qkv", "x_in", "w_ab", "state_in_q", "state_in_s",
                "prev_pk", "prev_pv", "prev_pg", "prev_conv_in", "prev_path_lens",
                "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "norm_w", "row_map",
            },
            &outs,
            SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 1\n#define STATE_OUT 0\n#define OUT_I8 1\n#define LAZY_COMMIT 1\n#define ROW_MAP 1\n#define IN_Q8 1\n#define OUT_Q8 1\n",
        ),
        4 => try buildKernel(
            "tnx_gdn_verify_1disp_lazy_commit_i8_q8_enter_fork",
            &.{
                "qkv", "x_in", "w_ab", "state_in",
                "prev_pk", "prev_pv", "prev_pg", "prev_conv_in", "prev_path_lens",
                "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "norm_w", "lane_modes",
            },
            &outs,
            SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 1\n#define STATE_OUT 0\n#define OUT_I8 1\n#define LAZY_COMMIT 1\n#define IN_Q8 0\n#define OUT_Q8 1\n#define FORK_TREE 1\n#define PATH_PACK 1\n",
        ),
        5 => try buildKernel(
            "tnx_gdn_verify_1disp_lazy_commit_i8_q8_enter_fork_row_map",
            &.{
                "qkv", "x_in", "w_ab", "state_in",
                "prev_pk", "prev_pv", "prev_pg", "prev_conv_in", "prev_path_lens",
                "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "norm_w", "row_map", "lane_modes",
            },
            &outs,
            SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 1\n#define STATE_OUT 0\n#define OUT_I8 1\n#define LAZY_COMMIT 1\n#define ROW_MAP 1\n#define IN_Q8 0\n#define OUT_Q8 1\n#define FORK_TREE 1\n#define PATH_PACK 1\n",
        ),
        6 => try buildKernel(
            "tnx_gdn_verify_1disp_lazy_commit_i8_q8_steady_fork",
            &.{
                "qkv", "x_in", "w_ab", "state_in_q", "state_in_s",
                "prev_pk", "prev_pv", "prev_pg", "prev_conv_in", "prev_path_lens",
                "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "norm_w", "lane_modes",
            },
            &outs,
            SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 1\n#define STATE_OUT 0\n#define OUT_I8 1\n#define LAZY_COMMIT 1\n#define IN_Q8 1\n#define OUT_Q8 1\n#define FORK_TREE 1\n#define PATH_PACK 1\n",
        ),
        else => try buildKernel(
            "tnx_gdn_verify_1disp_lazy_commit_i8_q8_steady_fork_row_map",
            &.{
                "qkv", "x_in", "w_ab", "state_in_q", "state_in_s",
                "prev_pk", "prev_pv", "prev_pg", "prev_conv_in", "prev_path_lens",
                "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "norm_w", "row_map", "lane_modes",
            },
            &outs,
            SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 1\n#define STATE_OUT 0\n#define OUT_I8 1\n#define LAZY_COMMIT 1\n#define ROW_MAP 1\n#define IN_Q8 1\n#define OUT_Q8 1\n#define FORK_TREE 1\n#define PATH_PACK 1\n",
        ),
    };
    gdn_verify_lazy_i8_q8_kernels[slot] = k;
    return k;
}

pub const QuantI8 = struct {
    q: mlx.mlx_array,
    s: mlx.mlx_array,

    pub fn deinit(self: *QuantI8) void {
        if (self.q.ctx != null) _ = mlx.mlx_array_free(self.q);
        if (self.s.ctx != null) _ = mlx.mlx_array_free(self.s);
        self.* = .{ .q = .{ .ctx = null }, .s = .{ .ctx = null } };
    }
};

fn buildKernel(
    kname: [*:0]const u8,
    ins: []const [*:0]const u8,
    outs: []const [*:0]const u8,
    hdr: [*:0]const u8,
) !mlx.mlx_fast_metal_kernel {
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const kern = mlx.mlx_fast_metal_kernel_new(kname, iv, ov, SOURCE, hdr, true, false);
    if (kern.ctx == null) return error.MetalKernelCompileFailed;
    return kern;
}

fn getGdnEpiKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_epi_mu);
    if (gdn_epi_kernel) |k| return k;
    const k = try buildKernel("tnx_gdn_norm_gate_rot", &.{ "y", "z_buf", "norm_w" }, &.{"x_rot"}, SIGN_LUT_HEADER ++ "#define EPI_MODE 1\n");
    gdn_epi_kernel = k;
    return k;
}

fn getAttnEpiKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_epi_mu);
    if (attn_epi_kernel) |k| return k;
    const k = try buildKernel("tnx_attn_gate_mul_rot", &.{ "attn_out", "q_proj" }, &.{"x_rot"}, SIGN_LUT_HEADER ++ "#define EPI_MODE 2\n");
    attn_epi_kernel = k;
    return k;
}

fn getGdnEpiQuantKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_epi_mu);
    if (gdn_epi_quant_kernel) |k| return k;
    const k = try buildKernel("tnx_gdn_norm_gate_quant_prefill", &.{ "y", "z_buf", "norm_w" }, &.{ "xq", "xs" }, SIGN_LUT_HEADER ++ "#define EPI_MODE 3\n");
    gdn_epi_quant_kernel = k;
    return k;
}

fn getAttnEpiQuantKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_epi_mu);
    if (attn_epi_quant_kernel) |k| return k;
    const k = try buildKernel("tnx_attn_gate_mul_quant_prefill", &.{ "attn_out", "q_proj" }, &.{ "xq", "xs" }, SIGN_LUT_HEADER ++ "#define EPI_MODE 4\n");
    attn_epi_quant_kernel = k;
    return k;
}

fn getGdnRotAbKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_epi_mu);
    if (gdn_rotab_kernel) |k| return k;
    const k = try buildKernel("tnx_gdn_rot_and_ab", &.{ "X", "W_AB" }, &.{ "X_ROT", "A_OUT", "B_OUT" }, SIGN_LUT_HEADER ++ "#define EPI_MODE 5\n");
    gdn_rotab_kernel = k;
    return k;
}

fn getGdnVerifyPreKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_epi_mu);
    if (gdn_verify_pre_kernel) |k| return k;
    const k = try buildKernel(
        "tnx_gdn_verify_tree_pre_strided",
        &.{ "qkv", "a_in", "b_in", "conv_state", "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "parents" },
        &.{ "pq", "pk", "pv", "pg", "conv_in" },
        "#define EPI_MODE 6\n",
    );
    gdn_verify_pre_kernel = k;
    return k;
}

fn getGdnVerifyPreFusedAbKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_epi_mu);
    if (gdn_verify_pre_fused_ab_kernel) |k| return k;
    const k = try buildKernel(
        "tnx_gdn_verify_tree_pre_fused_ab",
        &.{ "qkv", "x_in", "w_ab", "conv_state", "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "parents" },
        &.{ "pq", "pk", "pv", "pg", "conv_in" },
        "#define EPI_MODE 6\n#define FUSE_AB 1\n",
    );
    gdn_verify_pre_fused_ab_kernel = k;
    return k;
}

fn getGdnVerifyTreeKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_epi_mu);
    if (gdn_verify_tree_kernel) |k| return k;
    const k = try buildKernel(
        "tnx_gdn_verify_tree_vec",
        &.{ "pq", "pk", "pv", "pg", "state_in", "parents" },
        &.{"y"},
        "#define EPI_MODE 7\n",
    );
    gdn_verify_tree_kernel = k;
    return k;
}

fn getGdnVerifyTreeNormGateRotKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_epi_mu);
    if (gdn_verify_tree_norm_gate_rot_kernel) |k| return k;
    const k = try buildKernel(
        "tnx_gdn_verify_tree_norm_gate_rot",
        &.{ "pq", "pk", "pv", "pg", "state_in", "parents", "z_buf", "norm_w" },
        &.{"x_rot"},
        SIGN_LUT_HEADER ++ "#define EPI_MODE 10\n",
    );
    gdn_verify_tree_norm_gate_rot_kernel = k;
    return k;
}

fn getGdnVerifySingleDispKernel(fuse_ab: bool, state_out_mode: u8, out_i8: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_epi_mu);
    const idx: usize = @as(usize, @intFromBool(out_i8)) * 8 + @as(usize, @intFromBool(fuse_ab)) * 4 + @as(usize, state_out_mode);
    if (gdn_verify_1disp_kernels[idx]) |k| return k;
    const names = [16][*:0]const u8{
        "tnx_gdn_verify_1disp_strided",
        "tnx_gdn_decode_1disp_strided",
        "tnx_gdn_verify_1disp_strided_final",
        "tnx_gdn_verify_1disp_strided_root_final",
        "tnx_gdn_verify_1disp_fused_ab",
        "tnx_gdn_decode_1disp_fused_ab",
        "tnx_gdn_verify_1disp_fused_ab_final",
        "tnx_gdn_verify_1disp_fused_ab_root_final",
        "tnx_gdn_verify_1disp_strided_i8",
        "tnx_gdn_decode_1disp_strided_i8",
        "tnx_gdn_verify_1disp_strided_final_i8",
        "tnx_gdn_verify_1disp_strided_root_final_i8",
        "tnx_gdn_verify_1disp_fused_ab_i8",
        "tnx_gdn_decode_1disp_fused_ab_i8",
        "tnx_gdn_verify_1disp_fused_ab_final_i8",
        "tnx_gdn_verify_1disp_fused_ab_root_final_i8",
    };
    const hdrs = [16][*:0]const u8{
        SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 0\n#define STATE_OUT 0\n",
        SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 0\n#define STATE_OUT 1\n",
        SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 0\n#define STATE_OUT 2\n",
        SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 0\n#define STATE_OUT 3\n",
        SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 1\n#define STATE_OUT 0\n",
        SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 1\n#define STATE_OUT 1\n",
        SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 1\n#define STATE_OUT 2\n",
        SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 1\n#define STATE_OUT 3\n",
        SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 0\n#define STATE_OUT 0\n#define OUT_I8 1\n",
        SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 0\n#define STATE_OUT 1\n#define OUT_I8 1\n",
        SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 0\n#define STATE_OUT 2\n#define OUT_I8 1\n",
        SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 0\n#define STATE_OUT 3\n#define OUT_I8 1\n",
        SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 1\n#define STATE_OUT 0\n#define OUT_I8 1\n",
        SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 1\n#define STATE_OUT 1\n#define OUT_I8 1\n",
        SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 1\n#define STATE_OUT 2\n#define OUT_I8 1\n",
        SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 1\n#define STATE_OUT 3\n#define OUT_I8 1\n",
    };
    const ins_arr = [_][*:0]const u8{ "qkv", "a_in", "b_in", "conv_state", "state_in", "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "parents", "z_buf", "norm_w" };
    const ins_fus = [_][*:0]const u8{ "qkv", "x_in", "w_ab", "conv_state", "state_in", "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "parents", "z_buf", "norm_w" };
    const outs_ver = [_][*:0]const u8{ "x_rot", "pk", "pv", "pg", "conv_in" };
    const outs_dec = [_][*:0]const u8{ "x_rot", "conv_out", "state_out" };
    const outs_both = [_][*:0]const u8{ "x_rot", "pk", "pv", "pg", "conv_in", "conv_out", "state_out" };
    const outs_root_both = [_][*:0]const u8{ "x_rot", "pk", "pv", "pg", "conv_in", "conv_out", "state_out", "state_root" };
    const outs_ver_i8 = [_][*:0]const u8{ "out_q", "out_s", "pk", "pv", "pg", "conv_in" };
    const outs_dec_i8 = [_][*:0]const u8{ "out_q", "out_s", "conv_out", "state_out" };
    const outs_both_i8 = [_][*:0]const u8{ "out_q", "out_s", "pk", "pv", "pg", "conv_in", "conv_out", "state_out" };
    const outs_root_both_i8 = [_][*:0]const u8{ "out_q", "out_s", "pk", "pv", "pg", "conv_in", "conv_out", "state_out", "state_root" };
    const ins: []const [*:0]const u8 = if (fuse_ab) &ins_fus else &ins_arr;
    const outs: []const [*:0]const u8 = if (out_i8) switch (state_out_mode) {
        0 => &outs_ver_i8,
        1 => &outs_dec_i8,
        2 => &outs_both_i8,
        3 => &outs_root_both_i8,
        else => return error.TurboNaxBadShape,
    } else switch (state_out_mode) {
        0 => &outs_ver,
        1 => &outs_dec,
        2 => &outs_both,
        3 => &outs_root_both,
        else => return error.TurboNaxBadShape,
    };
    const k = try buildKernel(names[idx], ins, outs, hdrs[idx]);
    gdn_verify_1disp_kernels[idx] = k;
    return k;
}

fn getAttnPrepKernel(with_kraw: bool, with_idx_q: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_epi_mu);
    const idx: usize = (@as(usize, @intFromBool(with_kraw)) << 1) | @as(usize, @intFromBool(with_idx_q));
    if (attn_prep_kernels[idx]) |k| return k;
    const names = [4][*:0]const u8{
        "tnx_attn_prep_from_joined",
        "tnx_attn_prep_from_joined_idxq",
        "tnx_attn_prep_from_joined_kraw",
        "tnx_attn_prep_from_joined_kraw_idxq",
    };
    const hdrs = [4][*:0]const u8{
        "#define EPI_MODE 8\n#define TNX_WITH_KRAW 0\n#define TNX_WITH_IDX_Q 0\n",
        "#define EPI_MODE 8\n#define TNX_WITH_KRAW 0\n#define TNX_WITH_IDX_Q 1\n",
        "#define EPI_MODE 8\n#define TNX_WITH_KRAW 1\n#define TNX_WITH_IDX_Q 0\n",
        "#define EPI_MODE 8\n#define TNX_WITH_KRAW 1\n#define TNX_WITH_IDX_Q 1\n",
    };
    const ins_std = [_][*:0]const u8{ "j_all", "qw", "kw", "angles" };
    const ins_idx = [_][*:0]const u8{ "j_all", "qw", "kw", "angles", "iqw" };
    const outs_00 = [_][*:0]const u8{ "oq", "ok", "ov" };
    const outs_01 = [_][*:0]const u8{ "oq", "ok", "ov", "oq_idx" };
    const outs_10 = [_][*:0]const u8{ "oq", "ok", "ov", "ok_raw" };
    const outs_11 = [_][*:0]const u8{ "oq", "ok", "ov", "ok_raw", "oq_idx" };
    const ins: []const [*:0]const u8 = if (with_idx_q) &ins_idx else &ins_std;
    const outs: []const [*:0]const u8 = switch (idx) {
        0 => &outs_00,
        1 => &outs_01,
        2 => &outs_10,
        3 => &outs_11,
        else => unreachable,
    };
    const k = try buildKernel(names[idx], ins, outs, hdrs[idx]);
    attn_prep_kernels[idx] = k;
    return k;
}

fn getRmsNormRotH256Kernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_epi_mu);
    if (rms_norm_rot_kernel) |k| return k;
    const k = try buildKernel(
        "tnx_rms_norm_rot_h256",
        &.{ "x", "norm_w" },
        &.{"x_rot"},
        SIGN_LUT_HEADER ++ "#define EPI_MODE 9\n",
    );
    rms_norm_rot_kernel = k;
    return k;
}

fn getGdnQuantAbKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_epi_mu);
    if (gdn_quant_ab_kernel) |k| return k;
    const k = try buildKernel(
        "tnx_gdn_quant_and_ab",
        &.{ "X", "W_AB" },
        &.{ "XQ", "XS", "AB_OUT" },
        MPP_HEADER ++ SIGN_LUT_HEADER ++ "#define EPI_MODE 12\n",
    );
    gdn_quant_ab_kernel = k;
    return k;
}

fn getGdnAbNaxKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_epi_mu);
    if (gdn_ab_nax_kernel) |k| return k;
    const k = try buildKernel(
        "tnx_gdn_ab_prefill_nax",
        &.{ "X", "W_AB" },
        &.{"AB_OUT"},
        MPP_HEADER ++ "#define EPI_MODE 13\n",
    );
    gdn_ab_nax_kernel = k;
    return k;
}

fn isValidFloatDt(dt: mlx.mlx_dtype) bool {
    return dt == .bfloat16 or dt == .float16 or dt == .float32;
}

/// Fused per-head RMSNorm (`dv == 128`) * `norm_w` * `sigmoid(z)` + `splitmix64` + `H=256` FWHT -> `x_rot [M, hv * 128]`.
pub fn gdnNormGateRot(
    y: mlx.mlx_array, // [1, M, hv, 128]
    z_buf: mlx.mlx_array, // [1, M, z_stride] or [M, z_stride]
    z_off: c_int,
    z_stride: c_int,
    norm_w: mlx.mlx_array, // [128]
    eps: f32,
    hv: c_int,
    dv: c_int,
    m_rows: c_int,
    rot_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m_rows < 1 or m_rows > 1024 or dv != 128 or hv < 2 or @rem(hv, 2) != 0) return error.TurboNaxBadShape;
    if (z_off < 0 or @rem(z_off, 4) != 0 or z_stride < z_off + hv * dv or @rem(z_stride, 4) != 0) return error.TurboNaxBadShape;
    const y_dt = mlx.mlx_array_dtype(y);
    const z_dt = mlx.mlx_array_dtype(z_buf);
    const nw_dt = mlx.mlx_array_dtype(norm_w);
    if (!isValidFloatDt(y_dt) or !isValidFloatDt(z_dt) or !isValidFloatDt(nw_dt)) return error.TurboNaxBadShape;
    if (rot_dt != .bfloat16 and rot_dt != .float16 and rot_dt != .float32) return error.TurboNaxBadShape;

    const ysh = mlx.getShape(y);
    const nsh = mlx.getShape(norm_w);
    if (ysh.len != 4 or ysh[0] != 1 or ysh[1] != m_rows or ysh[2] != hv or ysh[3] != dv) return error.TurboNaxBadShape;
    if (nsh.len != 1 or nsh[0] != dv) return error.TurboNaxBadShape;

    const kern = try getGdnEpiKernel();
    const eps_bits: u32 = @bitCast(eps);
    const key = GdnEpiCfgKey{ .m_rows = m_rows, .hv = hv, .z_off = z_off, .z_stride = z_stride, .eps_bits = eps_bits, .y_dt = y_dt, .z_dt = z_dt, .nw_dt = nw_dt, .rot_dt = rot_dt };
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    const cfg = g_gdn_epi_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_epi_mu);
        }
        const n_blk = @divExact(hv, 2);
        const osh = [_]c_int{ m_rows, hv * dv };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, rot_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blk * 32, m_rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "YT", y_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "ZT", z_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "NT", nw_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "ROT_T", rot_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HV", hv));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "Z_OFF", z_off));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "Z_STRIDE", z_stride));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "EPS_BITS", @bitCast(eps_bits)));
        try g_gdn_epi_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_epi_mu);

    const ins = [_]mlx.mlx_array{ y, z_buf, norm_w };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

/// Fused untransposed SDPA `attn_out [1, h_count, M, 256]` * `sigmoid(q_proj_gate)` + `splitmix64` + `H=256` FWHT
/// -> `x_rot [M, h_count * 256]`.
pub fn attnGateMulRot(
    attn_out: mlx.mlx_array, // [1, h_count, M, 256]
    q_proj: mlx.mlx_array, // [1, M, q_stride] or [M, q_stride]
    h_count: c_int,
    m_rows: c_int,
    q_stride: c_int,
    rot_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m_rows < 1 or m_rows > 1024 or h_count < 1 or q_stride < h_count * 512 or @rem(q_stride, 8) != 0) {
        return error.TurboNaxBadShape;
    }
    const a_dt = mlx.mlx_array_dtype(attn_out);
    const q_dt = mlx.mlx_array_dtype(q_proj);
    if (!isValidFloatDt(a_dt) or !isValidFloatDt(q_dt)) return error.TurboNaxBadShape;
    if (rot_dt != .bfloat16 and rot_dt != .float32) return error.TurboNaxBadShape;

    const ash = mlx.getShape(attn_out);
    if (ash.len != 4 or ash[0] != 1 or ash[1] != h_count or ash[2] != m_rows or ash[3] != 256) return error.TurboNaxBadShape;

    const kern = try getAttnEpiKernel();
    const key = AttnEpiCfgKey{ .h_count = h_count, .m_rows = m_rows, .q_stride = q_stride, .a_dt = a_dt, .q_dt = q_dt, .rot_dt = rot_dt };
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    const cfg = g_attn_epi_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_epi_mu);
        }
        const osh = [_]c_int{ m_rows, h_count * 256 };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, rot_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, h_count * 32, m_rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "AT", a_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "QT", q_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "ROT_T", rot_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "H_COUNT", h_count));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "Q_STRIDE", q_stride));
        try g_attn_epi_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_epi_mu);

    const ins = [_]mlx.mlx_array{ attn_out, q_proj };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

pub fn ngqFastMode() c_int {
    if (std.c.getenv("TNX_GDN_NGQ_FAST")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "2")) return 2;
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return 1;
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return 0;
    }
    return 0;
}

pub fn ngqFastEnabled() bool {
    return ngqFastMode() != 0;
}

pub fn ngqRpsOverride() ?c_int {
    if (std.c.getenv("TNX_GDN_NGQ_RPS")) |raw| {
        const val = std.fmt.parseInt(c_int, std.mem.span(raw), 10) catch 0;
        if (val == 1 or val == 2 or val == 4 or val == 8) return val;
    }
    return null;
}

/// Fused prefill GDN epilogue with explicit `rows_per_sg` override and integer `NGQ_FAST` mode (`0`, `1`, `2`).
pub fn gdnNormGateQuantPrefillFastMode(
    y: mlx.mlx_array, // [1, M, hv, 128]
    z_buf: mlx.mlx_array, // [1, M, z_stride] or [M, z_stride]
    z_off: c_int,
    z_stride: c_int,
    norm_w: mlx.mlx_array, // [128]
    eps: f32,
    hv: c_int,
    dv: c_int,
    m_rows: c_int,
    rps_override: ?c_int,
    ngq_fast_mode: c_int,
    st: mlx.mlx_stream,
) !QuantI8 {
    if (m_rows < 1 or dv != 128 or hv < 2 or @rem(hv, 2) != 0) return error.TurboNaxBadShape;
    if (z_off < 0 or @rem(z_off, 4) != 0 or z_stride < z_off + hv * dv or @rem(z_stride, 4) != 0) return error.TurboNaxBadShape;
    const y_dt = mlx.mlx_array_dtype(y);
    const z_dt = mlx.mlx_array_dtype(z_buf);
    const nw_dt = mlx.mlx_array_dtype(norm_w);
    if (!isValidFloatDt(y_dt) or !isValidFloatDt(z_dt) or !isValidFloatDt(nw_dt)) return error.TurboNaxBadShape;

    const ysh = mlx.getShape(y);
    const nsh = mlx.getShape(norm_w);
    if (ysh.len != 4 or ysh[0] != 1 or ysh[1] != m_rows or ysh[2] != hv or ysh[3] != dv) return error.TurboNaxBadShape;
    if (nsh.len != 1 or nsh[0] != dv) return error.TurboNaxBadShape;

    const kern = try getGdnEpiQuantKernel();
    const eps_bits: u32 = @bitCast(eps);
    const default_rps: c_int = if (m_rows >= 1024) 4 else if (m_rows >= 256) 2 else 1;
    const rows_per_sg: c_int = if (rps_override) |rv| (if (rv == 1 or rv == 2 or rv == 4 or rv == 8) rv else default_rps) else default_rps;
    const fast_mode: c_int = if (ngq_fast_mode == 2) 2 else if (ngq_fast_mode != 0) 1 else 0;
    const n_blk = @divExact(hv, 2);
    const key = GdnEpiQuantCfgKey{
        .m_rows = m_rows,
        .hv = hv,
        .z_off = z_off,
        .z_stride = z_stride,
        .eps_bits = eps_bits,
        .rows_per_sg = rows_per_sg,
        .ngq_fast = fast_mode,
        .y_dt = y_dt,
        .z_dt = z_dt,
        .nw_dt = nw_dt,
    };
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    const cfg = g_gdn_epi_quant_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_epi_mu);
        }
        const m_tgs = @divTrunc(m_rows + 8 * rows_per_sg - 1, 8 * rows_per_sg);
        const q_sh = [_]c_int{ m_rows, hv * dv };
        const s_sh = [_]c_int{ n_blk, m_rows };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &q_sh, 2, .int8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &s_sh, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blk * 256, m_tgs, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "YT", y_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "ZT", z_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "NT", nw_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HV", hv));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "Z_OFF", z_off));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "Z_STRIDE", z_stride));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "EPS_BITS", @bitCast(eps_bits)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ROWS_PER_SG", rows_per_sg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NGQ_FAST", fast_mode));
        try g_gdn_epi_quant_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_epi_mu);

    const ins = [_]mlx.mlx_array{ y, z_buf, norm_w };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));
    var out = QuantI8{ .q = mlx.mlx_array_new(), .s = mlx.mlx_array_new() };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.q, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.s, ov, 1));
    return out;
}

/// Fused prefill GDN epilogue with explicit `rows_per_sg` override and `NGQ_FAST` toggle.
pub fn gdnNormGateQuantPrefillMode(
    y: mlx.mlx_array, // [1, M, hv, 128]
    z_buf: mlx.mlx_array, // [1, M, z_stride] or [M, z_stride]
    z_off: c_int,
    z_stride: c_int,
    norm_w: mlx.mlx_array, // [128]
    eps: f32,
    hv: c_int,
    dv: c_int,
    m_rows: c_int,
    rps_override: ?c_int,
    ngq_fast: bool,
    st: mlx.mlx_stream,
) !QuantI8 {
    return gdnNormGateQuantPrefillFastMode(y, z_buf, z_off, z_stride, norm_w, eps, hv, dv, m_rows, rps_override, if (ngq_fast) 1 else 0, st);
}

/// Fused prefill GDN epilogue: per-head RMSNorm (`dv == 128`) * `norm_w` * `sigmoid(z)` + `splitmix64` + `H=256` FWHT + B256F INT8 quant.
pub fn gdnNormGateQuantPrefill(
    y: mlx.mlx_array, // [1, M, hv, 128]
    z_buf: mlx.mlx_array, // [1, M, z_stride] or [M, z_stride]
    z_off: c_int,
    z_stride: c_int,
    norm_w: mlx.mlx_array, // [128]
    eps: f32,
    hv: c_int,
    dv: c_int,
    m_rows: c_int,
    st: mlx.mlx_stream,
) !QuantI8 {
    return gdnNormGateQuantPrefillFastMode(y, z_buf, z_off, z_stride, norm_w, eps, hv, dv, m_rows, ngqRpsOverride(), ngqFastMode(), st);
}

pub fn epiqFastMode() c_int {
    if (std.c.getenv("TNX_ATTN_EPIQ_FAST")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "2")) return 2;
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return 1;
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return 0;
    }
    return 0;
}

pub fn epiqFastEnabled() bool {
    return epiqFastMode() != 0;
}

pub fn epiqRpsOverride() ?c_int {
    if (std.c.getenv("TNX_ATTN_EPIQ_RPS")) |raw| {
        const val = std.fmt.parseInt(c_int, std.mem.span(raw), 10) catch 0;
        if (val == 1 or val == 2 or val == 4 or val == 8) return val;
    }
    return null;
}

/// Fused prefill attention epilogue with explicit `rows_per_sg` override and integer `EPIQ_FAST` mode (`0`, `1`, `2`).
pub fn attnGateMulQuantPrefillFastMode(
    attn_out: mlx.mlx_array, // [1, h_count, M, 256]
    q_proj: mlx.mlx_array, // [1, M, q_stride] or [M, q_stride]
    h_count: c_int,
    m_rows: c_int,
    q_stride: c_int,
    rps_override: ?c_int,
    epiq_fast: c_int,
    st: mlx.mlx_stream,
) !QuantI8 {
    if (m_rows < 1 or h_count < 1 or q_stride < h_count * 512 or @rem(q_stride, 8) != 0) {
        return error.TurboNaxBadShape;
    }
    const a_dt = mlx.mlx_array_dtype(attn_out);
    const q_dt = mlx.mlx_array_dtype(q_proj);
    if (!isValidFloatDt(a_dt) or !isValidFloatDt(q_dt)) return error.TurboNaxBadShape;

    const ash = mlx.getShape(attn_out);
    if (ash.len != 4 or ash[0] != 1 or ash[1] != h_count or ash[2] != m_rows or ash[3] != 256) return error.TurboNaxBadShape;

    const kern = try getAttnEpiQuantKernel();
    const fast_mode: c_int = if (epiq_fast == 2) 2 else if (epiq_fast != 0) 1 else 0;
    const default_rps: c_int = if (fast_mode != 0) (if (m_rows >= 1024) 4 else if (m_rows >= 256) 2 else 1) else 1;
    const rows_per_sg: c_int = if (fast_mode != 0)
        (if (rps_override) |rv| (if (rv == 1 or rv == 2 or rv == 4 or rv == 8) rv else default_rps) else default_rps)
    else
        1;
    const key = AttnEpiQuantCfgKey{
        .h_count = h_count,
        .m_rows = m_rows,
        .q_stride = q_stride,
        .rows_per_sg = rows_per_sg,
        .epiq_fast = fast_mode,
        .a_dt = a_dt,
        .q_dt = q_dt,
    };
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    const cfg = g_attn_epi_quant_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_epi_mu);
        }
        const m_tgs = @divTrunc(m_rows + 8 * rows_per_sg - 1, 8 * rows_per_sg);
        const q_sh = [_]c_int{ m_rows, h_count * 256 };
        const s_sh = [_]c_int{ h_count, m_rows };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &q_sh, 2, .int8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &s_sh, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, h_count * 256, m_tgs, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "AT", a_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "QT", q_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "H_COUNT", h_count));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "Q_STRIDE", q_stride));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ROWS_PER_SG", rows_per_sg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "EPIQ_FAST", fast_mode));
        try g_attn_epi_quant_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_epi_mu);

    const ins = [_]mlx.mlx_array{ attn_out, q_proj };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));
    var out = QuantI8{ .q = mlx.mlx_array_new(), .s = mlx.mlx_array_new() };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.q, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.s, ov, 1));
    return out;
}

/// Fused prefill attention epilogue with explicit `rows_per_sg` override and `EPIQ_FAST` toggle.
pub fn attnGateMulQuantPrefillMode(
    attn_out: mlx.mlx_array, // [1, h_count, M, 256]
    q_proj: mlx.mlx_array, // [1, M, q_stride] or [M, q_stride]
    h_count: c_int,
    m_rows: c_int,
    q_stride: c_int,
    rps_override: ?c_int,
    epiq_fast: bool,
    st: mlx.mlx_stream,
) !QuantI8 {
    return attnGateMulQuantPrefillFastMode(attn_out, q_proj, h_count, m_rows, q_stride, rps_override, if (epiq_fast) @as(c_int, 1) else 0, st);
}

/// Fused prefill attention epilogue: untransposed SDPA [1, h_count, M, 256] * sigmoid(q_proj_gate) + splitmix64 + H=256 FWHT + B256F INT8 quant.
pub fn attnGateMulQuantPrefill(
    attn_out: mlx.mlx_array, // [1, h_count, M, 256]
    q_proj: mlx.mlx_array, // [1, M, q_stride] or [M, q_stride]
    h_count: c_int,
    m_rows: c_int,
    q_stride: c_int,
    st: mlx.mlx_stream,
) !QuantI8 {
    return attnGateMulQuantPrefillFastMode(attn_out, q_proj, h_count, m_rows, q_stride, epiqRpsOverride(), epiqFastMode(), st);
}

pub const GdnRotAbOut = struct {
    x_rot: mlx.mlx_array, // [M, K] (rot_dt)
    a_out: mlx.mlx_array, // [1, M, hv] bfloat16
    b_out: mlx.mlx_array, // [1, M, hv] bfloat16

    pub fn deinit(self: *GdnRotAbOut) void {
        if (self.x_rot.ctx != null) _ = mlx.mlx_array_free(self.x_rot);
        if (self.a_out.ctx != null) _ = mlx.mlx_array_free(self.a_out);
        if (self.b_out.ctx != null) _ = mlx.mlx_array_free(self.b_out);
        self.* = .{
            .x_rot = .{ .ctx = null },
            .a_out = .{ .ctx = null },
            .b_out = .{ .ctx = null },
        };
    }
};

/// Fused GDN prologue (`M = 1..512`): RotateBlock(`x`) -> `x_rot [M, K]` + `joined_ab` GEMV -> contiguous `a_out/b_out [1, M, hv]`.
pub fn gdnRotAndAb(
    x: mlx.mlx_array, // [1, M, K] or [M, K] bf16
    w_ab: mlx.mlx_array, // [K, 2 * hv] bf16 (pre-transposed)
    m_rows: c_int,
    k_dim: c_int,
    hv: c_int,
    rot_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !GdnRotAbOut {
    if (m_rows < 1 or m_rows > 512 or k_dim < 256 or k_dim > 4096 or @rem(k_dim, 256) != 0 or hv < 8 or @rem(hv, 8) != 0) {
        return error.TurboNaxBadShape;
    }
    if (rot_dt != .bfloat16 and rot_dt != .float32) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(w_ab) != .bfloat16) return error.TurboNaxBadShape;
    const xsh = mlx.getShape(x);
    if (xsh.len == 2) {
        if (xsh[0] != m_rows or xsh[1] != k_dim) return error.TurboNaxBadShape;
    } else if (xsh.len == 3) {
        if (xsh[0] != 1 or xsh[1] != m_rows or xsh[2] != k_dim) return error.TurboNaxBadShape;
    } else return error.TurboNaxBadShape;
    const wsh = mlx.getShape(w_ab);
    if (wsh.len != 2 or wsh[0] != k_dim or wsh[1] != 2 * hv) return error.TurboNaxBadShape;

    const kern = try getGdnRotAbKernel();
    const key = GdnRotAbCfgKey{ .m_rows = m_rows, .k_dim = k_dim, .hv = hv, .rot_dt = rot_dt };
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    const cfg = g_gdn_rotab_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_epi_mu);
        }
        const xr_sh = [_]c_int{ m_rows, k_dim };
        const ab_sh = [_]c_int{ 1, m_rows, hv };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &xr_sh, 2, rot_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ab_sh, 3, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ab_sh, 3, .bfloat16));
        const gx = (1 + @divExact(2 * hv, 16)) * 256;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, gx, m_rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HV", hv));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "ROT_T", rot_dt));
        try g_gdn_rotab_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_epi_mu);

    const ins = [_]mlx.mlx_array{ x, w_ab };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));

    var out: GdnRotAbOut = .{
        .x_rot = mlx.mlx_array_new(),
        .a_out = mlx.mlx_array_new(),
        .b_out = mlx.mlx_array_new(),
    };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.x_rot, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.a_out, ov, 1));
    try mlx.check(mlx.mlx_vector_array_get(&out.b_out, ov, 2));
    return out;
}

pub const GdnQuantAbOut = struct {
    xq: mlx.mlx_array, // [M, K] int8
    xs: mlx.mlx_array, // [K/256, M] float32
    ab_out: mlx.mlx_array, // [1, M, 2 * hv] bfloat16

    pub fn deinit(self: *GdnQuantAbOut) void {
        if (self.xq.ctx != null) _ = mlx.mlx_array_free(self.xq);
        if (self.xs.ctx != null) _ = mlx.mlx_array_free(self.xs);
        if (self.ab_out.ctx != null) _ = mlx.mlx_array_free(self.ab_out);
        self.* = .{
            .xq = .{ .ctx = null },
            .xs = .{ .ctx = null },
            .ab_out = .{ .ctx = null },
        };
    }
};

fn resolveQuantAbBm(m_rows: c_int) c_int {
    if (std.c.getenv("TNX_GDN_QUANT_AB_BM")) |raw| {
        const val = std.fmt.parseInt(c_int, std.mem.span(raw), 10) catch 0;
        if (val == 16 or val == 32) return val;
    }
    return if (m_rows >= 256) 32 else 16;
}

pub fn gdnQuantAndAbWithBm(
    x: mlx.mlx_array, // [1, M, K] or [M, K] bf16
    w_ab: mlx.mlx_array, // [K, 2 * hv] bf16 (pre-transposed)
    m_rows: c_int,
    k_dim: c_int,
    hv: c_int,
    bm: c_int,
    st: mlx.mlx_stream,
) !GdnQuantAbOut {
    if (!sdk.mlx_device.naxAvailable() or !mlx.streamIsGpu(st)) return error.TurboNaxRefused;
    if (bm != 16 and bm != 32) return error.TurboNaxBadShape;
    if (m_rows < 1 or k_dim < 256 or k_dim > 4096 or @rem(k_dim, 256) != 0 or hv < 1 or 2 * hv > 64) {
        return error.TurboNaxBadShape;
    }
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(w_ab) != .bfloat16) return error.TurboNaxBadShape;
    const xsh = mlx.getShape(x);
    const x_ndim: c_int = @intCast(xsh.len);
    if (xsh.len == 2) {
        if (xsh[0] != m_rows or xsh[1] != k_dim) return error.TurboNaxBadShape;
    } else if (xsh.len == 3) {
        if (xsh[0] != 1 or xsh[1] != m_rows or xsh[2] != k_dim) return error.TurboNaxBadShape;
    } else return error.TurboNaxBadShape;
    const wsh = mlx.getShape(w_ab);
    if (wsh.len != 2 or wsh[0] != k_dim or wsh[1] != 2 * hv) return error.TurboNaxBadShape;

    const kern = try getGdnQuantAbKernel();
    const nb = @divExact(k_dim, 256);
    const key = GdnQuantAbCfgKey{ .m_rows = m_rows, .k_dim = k_dim, .hv = hv, .x_ndim = x_ndim, .bm = bm };
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    const cfg = g_gdn_quant_ab_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_epi_mu);
        }
        const xq_sh = [_]c_int{ m_rows, k_dim };
        const xs_sh = [_]c_int{ nb, m_rows };
        const ab_sh = [_]c_int{ 1, m_rows, 2 * hv };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &xq_sh, 2, .int8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &xs_sh, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ab_sh, 3, .bfloat16));
        const m_tgs = @divTrunc(m_rows + bm - 1, bm);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, m_tgs * 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HV", hv));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "X_NDIM", x_ndim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM", bm));
        try g_gdn_quant_ab_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_epi_mu);

    const ins = [_]mlx.mlx_array{ x, w_ab };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));

    var out: GdnQuantAbOut = .{
        .xq = mlx.mlx_array_new(),
        .xs = mlx.mlx_array_new(),
        .ab_out = mlx.mlx_array_new(),
    };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.xq, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.xs, ov, 1));
    try mlx.check(mlx.mlx_vector_array_get(&out.ab_out, ov, 2));
    return out;
}

/// Fused prefill GDN prologue (`M > 16`): reads `X [M, K]` bf16 ONCE, computing `xq, xs` (HINT8 B256 quant) + `ab_out [1, M, 2*hv]` via NAX.
pub fn gdnQuantAndAb(
    x: mlx.mlx_array, // [1, M, K] or [M, K] bf16
    w_ab: mlx.mlx_array, // [K, 2 * hv] bf16 (pre-transposed)
    m_rows: c_int,
    k_dim: c_int,
    hv: c_int,
    st: mlx.mlx_stream,
) !GdnQuantAbOut {
    return gdnQuantAndAbWithBm(x, w_ab, m_rows, k_dim, hv, resolveQuantAbBm(m_rows), st);
}

fn resolveGdnAbNaxBm() c_int {
    if (std.c.getenv("TNX_GDN_AB_NAX_BM")) |raw| {
        const val = std.fmt.parseInt(c_int, std.mem.span(raw), 10) catch 64;
        if (val == 32 or val == 64 or val == 128) return val;
    }
    return 64;
}

fn resolveGdnAbNaxNsg() c_int {
    if (std.c.getenv("TNX_GDN_AB_NAX_NSG")) |raw| {
        const val = std.fmt.parseInt(c_int, std.mem.span(raw), 10) catch 8;
        if (val == 4 or val == 8) return val;
    }
    return 8;
}

fn resolveGdnAbNaxBk(k_dim: c_int) c_int {
    if (std.c.getenv("TNX_GDN_AB_NAX_BK")) |raw| {
        const val = std.fmt.parseInt(c_int, std.mem.span(raw), 10) catch 0;
        if (val == 256 and @rem(k_dim, 256) == 0) return 256;
    }
    return 0;
}

fn innerStridesFitCInt(arr: mlx.mlx_array) bool {
    const nd = mlx.mlx_array_ndim(arr);
    if (nd < 2) return false;
    const st = mlx.mlx_array_strides(arr)[nd - 2 .. nd];
    for (st) |v| {
        if (v < 0 or v > std.math.maxInt(c_int)) return false;
    }
    return true;
}

/// Pure BF16 NAX GEMM (`EPI_MODE == 13`, 0 B SMEM) with explicit tile config:
/// `X [M, K]` (or `[1, M, K]`) bf16 @ `W_AB [K, 2*hv]` bf16 -> `AB_OUT [1, M, 2*hv]` bf16.
pub fn gdnAbPrefillNaxWithCfg(
    x: mlx.mlx_array,
    w_ab: mlx.mlx_array,
    m_rows: c_int,
    k_dim: c_int,
    hv: c_int,
    bm: c_int,
    nsg: c_int,
    bk: c_int,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (!sdk.mlx_device.naxAvailable() or !mlx.streamIsGpu(st)) return error.TurboNaxRefused;
    if (bm != 32 and bm != 64 and bm != 128) return error.TurboNaxBadShape;
    if (nsg != 4 and nsg != 8) return error.TurboNaxBadShape;
    if (m_rows < 1 or k_dim < 64 or @rem(k_dim, 64) != 0 or hv < 1 or 2 * hv > 64) return error.TurboNaxBadShape;
    if (bk != 0 and (bk != 256 or @rem(k_dim, 256) != 0)) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(w_ab) != .bfloat16) return error.TurboNaxBadShape;
    const xsh = mlx.getShape(x);
    if (xsh.len == 2) {
        if (xsh[0] != m_rows or xsh[1] != k_dim) return error.TurboNaxBadShape;
    } else if (xsh.len == 3) {
        if (xsh[0] != 1 or xsh[1] != m_rows or xsh[2] != k_dim) return error.TurboNaxBadShape;
    } else return error.TurboNaxBadShape;
    const wsh = mlx.getShape(w_ab);
    if (wsh.len != 2 or wsh[0] != k_dim or wsh[1] != 2 * hv) return error.TurboNaxBadShape;
    if (!innerStridesFitCInt(x) or !innerStridesFitCInt(w_ab)) return error.TurboNaxBadShape;

    const kern = try getGdnAbNaxKernel();
    const key = GdnAbNaxCfgKey{
        .m_rows = m_rows,
        .k_dim = k_dim,
        .hv = hv,
        .bm = bm,
        .nsg = nsg,
        .bk = bk,
    };
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    const cfg = g_gdn_ab_nax_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_epi_mu);
        }
        const ab_sh = [_]c_int{ 1, m_rows, 2 * hv };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ab_sh, 3, .bfloat16));
        const m_tgs = @divTrunc(m_rows + bm - 1, bm);
        const tg_threads = nsg * 32;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, m_tgs * tg_threads, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg_threads, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HV", hv));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM_T", bm));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG_T", nsg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BK_T", bk));
        try g_gdn_ab_nax_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_epi_mu);

    const ins = [_]mlx.mlx_array{ x, w_ab };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

/// Pure BF16 NAX GEMM (`EPI_MODE == 13`, 0 B SMEM) for `joined_ab` prefill:
/// `X [M, K]` (or `[1, M, K]`) bf16 @ `W_AB [K, 2*hv]` bf16 -> `AB_OUT [1, M, 2*hv]` bf16.
pub fn gdnAbPrefillNax(
    x: mlx.mlx_array,
    w_ab: mlx.mlx_array,
    m_rows: c_int,
    k_dim: c_int,
    hv: c_int,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    return gdnAbPrefillNaxWithCfg(x, w_ab, m_rows, k_dim, hv, resolveGdnAbNaxBm(), resolveGdnAbNaxNsg(), resolveGdnAbNaxBk(k_dim), st);
}

pub const GdnVerifyTreeOut = struct {
    y: mlx.mlx_array, // [1, T, hv, dv] bf16 (or input dt)
    conv_input: mlx.mlx_array, // [1, 3 + T, C] bf16
    k: mlx.mlx_array, // [T, hk, dk] f32
    v: mlx.mlx_array, // [T, hv, dv] f32
    gb: mlx.mlx_array, // [T, hv, 2] f32

    pub fn deinit(self: *GdnVerifyTreeOut) void {
        if (self.y.ctx != null) _ = mlx.mlx_array_free(self.y);
        if (self.conv_input.ctx != null) _ = mlx.mlx_array_free(self.conv_input);
        if (self.k.ctx != null) _ = mlx.mlx_array_free(self.k);
        if (self.v.ctx != null) _ = mlx.mlx_array_free(self.v);
        if (self.gb.ctx != null) _ = mlx.mlx_array_free(self.gb);
        self.* = .{
            .y = .{ .ctx = null },
            .conv_input = .{ .ctx = null },
            .k = .{ .ctx = null },
            .v = .{ .ctx = null },
            .gb = .{ .ctx = null },
        };
    }
};

fn gateDtype(act: mlx.mlx_dtype, state: mlx.mlx_dtype) mlx.mlx_dtype {
    _ = act;
    _ = state;
    return .float32;
}

const GdnVerifyAbSource = union(enum) {
    arrays: struct {
        a_in: mlx.mlx_array,
        b_in: mlx.mlx_array,
        ab_stride: c_int,
        a_off: c_int,
        b_off: c_int,
    },
    fused: struct {
        x_in: mlx.mlx_array,
        w_ab: mlx.mlx_array,
        k_dim: c_int,
    },
};

fn addVerifyPreCommonConfig(
    cfg: mlx.mlx_fast_metal_kernel_config,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    c_dim: c_int,
    t_len: c_int,
    qs: c_int,
    dt: mlx.mlx_dtype,
    st_dt: mlx.mlx_dtype,
    gt: mlx.mlx_dtype,
) !void {
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ t_len, hk, dk }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ t_len, hk, dk }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ t_len, hv, dv }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ t_len, hv, 2 }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, 3 + t_len, c_dim }, 3, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, 2 * hk + hv, t_len));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "StT", st_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "GT", gt));
    inline for (.{
        .{ "HK", hk },
        .{ "HV", hv },
        .{ "DK", dk },
        .{ "DV", dv },
        .{ "C", c_dim },
        .{ "TL", t_len },
        .{ "QS", qs },
    }) |kv| {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
    }
}

const NormGateRotSpec = struct {
    norm_w: mlx.mlx_array,
    eps: f32,
    rot_dt: mlx.mlx_dtype,
};

pub const GdnVerifyTreeRotOut = struct {
    x_rot: mlx.mlx_array, // [T, hv * dv] rot_dt
    conv_input: mlx.mlx_array, // [1, 3 + T, C] bf16
    k: mlx.mlx_array, // [T, hk, dk] f32
    v: mlx.mlx_array, // [T, hv, dv] f32
    gb: mlx.mlx_array, // [T, hv, 2] f32

    pub fn deinit(self: *GdnVerifyTreeRotOut) void {
        if (self.x_rot.ctx != null) _ = mlx.mlx_array_free(self.x_rot);
        if (self.conv_input.ctx != null) _ = mlx.mlx_array_free(self.conv_input);
        if (self.k.ctx != null) _ = mlx.mlx_array_free(self.k);
        if (self.v.ctx != null) _ = mlx.mlx_array_free(self.v);
        if (self.gb.ctx != null) _ = mlx.mlx_array_free(self.gb);
        self.* = .{
            .x_rot = .{ .ctx = null },
            .conv_input = .{ .ctx = null },
            .k = .{ .ctx = null },
            .v = .{ .ctx = null },
            .gb = .{ .ctx = null },
        };
    }
};

/// Strided GDN verify tree (`K1P_strided`/`K1P_fused_ab` + `K1TR_vec` or `K1TR_norm_gate_rot`):
/// reads `j_all [1, T, qkv_stride]` directly at col 0 with zero slice-copy dispatches, and skips `kept[TL]` when `is_linear == true`.
fn gdnVerifyTreeStridedImpl(
    j_all: mlx.mlx_array, // [1, T, qkv_stride] bf16 (qkv at cols 0..C)
    ab_src: GdnVerifyAbSource,
    conv_state: mlx.mlx_array, // [1, 3, C] bf16
    ssm_state: mlx.mlx_array, // [1, hv, dv, dk] bf16/f32
    conv_w: mlx.mlx_array,
    a_log: mlx.mlx_array,
    dt_bias: mlx.mlx_array,
    q_scale: mlx.mlx_array,
    k_scale: mlx.mlx_array,
    tree_table: mlx.mlx_array, // [6 * T] i32
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    t_len: c_int,
    is_linear: bool,
    norm_gate_opt: ?NormGateRotSpec,
    s: mlx.mlx_stream,
) !GdnVerifyTreeOut {
    if (!mlx.streamIsGpu(s)) return error.TurboNaxBadShape;
    if (t_len < 1 or (!is_linear and t_len > 16) or t_len > 32) return error.TurboNaxBadShape;
    if (dk != 128 or dv != 128 or hk < 1 or hv < hk or @rem(hv, hk) != 0) return error.TurboNaxBadShape;

    const c_dim: c_int = 2 * hk * dk + hv * dv;
    const j_sh = mlx.getShape(j_all);
    const qs: c_int = if (j_sh.len == 2) blk_j2: {
        if (j_sh[0] != t_len or j_sh[1] < c_dim) return error.TurboNaxBadShape;
        break :blk_j2 j_sh[1];
    } else if (j_sh.len == 3) blk_j3: {
        if (j_sh[0] != 1 or j_sh[1] != t_len or j_sh[2] < c_dim) return error.TurboNaxBadShape;
        break :blk_j3 j_sh[2];
    } else return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(conv_state) != @as(usize, @intCast(3 * c_dim))) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(ssm_state) != @as(usize, @intCast(hv * dv * dk))) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(conv_w) != @as(usize, @intCast(4 * c_dim))) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(a_log) != @as(usize, @intCast(hv))) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(dt_bias) != @as(usize, @intCast(hv))) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(q_scale) != 1 or mlx.mlx_array_size(k_scale) != 1) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(tree_table) != @as(usize, @intCast(6 * t_len))) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(tree_table) != .int32) return error.TurboNaxBadShape;

    const dt = mlx.mlx_array_dtype(j_all);
    if (dt != .bfloat16 and dt != .float16) return error.TurboNaxBadShape;
    for ([_]mlx.mlx_array{ conv_state, conv_w, a_log, dt_bias, q_scale, k_scale }) |arr| {
        if (mlx.mlx_array_dtype(arr) != dt) return error.TurboNaxBadShape;
    }
    const st_dt = mlx.mlx_array_dtype(ssm_state);
    if (st_dt != .bfloat16 and st_dt != .float16 and st_dt != .float32) return error.TurboNaxBadShape;

    if (norm_gate_opt) |ngr| {
        if (@rem(hv, 2) != 0 or hv < 2) return error.TurboNaxBadShape;
        if (!is_linear and (t_len > 8 or st_dt == .float32)) return error.TurboNaxBadShape;
        if (qs < c_dim + hv * dv or @rem(c_dim, 4) != 0 or @rem(qs, 4) != 0) return error.TurboNaxBadShape;
        if (mlx.mlx_array_size(ngr.norm_w) != @as(usize, @intCast(dv))) return error.TurboNaxBadShape;
        if (!isValidFloatDt(mlx.mlx_array_dtype(ngr.norm_w))) return error.TurboNaxBadShape;
        if (ngr.rot_dt != .bfloat16 and ngr.rot_dt != .float16 and ngr.rot_dt != .float32) return error.TurboNaxBadShape;
    }

    switch (ab_src) {
        .arrays => |ab| {
            if (ab.ab_stride < hv or ab.a_off < 0 or ab.b_off < 0 or ab.a_off + hv > ab.ab_stride or ab.b_off + hv > ab.ab_stride) {
                return error.TurboNaxBadShape;
            }
            const a_sh = mlx.getShape(ab.a_in);
            const b_sh = mlx.getShape(ab.b_in);
            if (a_sh.len != 3 or a_sh[0] != 1 or a_sh[1] != t_len or a_sh[2] != ab.ab_stride) return error.TurboNaxBadShape;
            if (b_sh.len != 3 or b_sh[0] != 1 or b_sh[1] != t_len or b_sh[2] != ab.ab_stride) return error.TurboNaxBadShape;
            if (mlx.mlx_array_dtype(ab.a_in) != dt or mlx.mlx_array_dtype(ab.b_in) != dt) return error.TurboNaxBadShape;
        },
        .fused => |f| {
            if (f.k_dim < 1) return error.TurboNaxBadShape;
            const x_sh = mlx.getShape(f.x_in);
            if (x_sh.len == 2) {
                if (x_sh[0] != t_len or x_sh[1] != f.k_dim) return error.TurboNaxBadShape;
            } else if (x_sh.len == 3) {
                if (x_sh[0] != 1 or x_sh[1] != t_len or x_sh[2] != f.k_dim) return error.TurboNaxBadShape;
            } else return error.TurboNaxBadShape;
            const w_sh = mlx.getShape(f.w_ab);
            if (w_sh.len != 2 or w_sh[0] != f.k_dim or w_sh[1] != 2 * hv) return error.TurboNaxBadShape;
            if (mlx.mlx_array_dtype(f.x_in) != dt or mlx.mlx_array_dtype(f.w_ab) != dt) return error.TurboNaxBadShape;
        },
    }

    var qs_sq = mlx.mlx_array{ .ctx = null };
    defer if (qs_sq.ctx != null) {
        _ = mlx.mlx_array_free(qs_sq);
    };
    var ks_sq = mlx.mlx_array{ .ctx = null };
    defer if (ks_sq.ctx != null) {
        _ = mlx.mlx_array_free(ks_sq);
    };
    const qs_0d = if (mlx.mlx_array_ndim(q_scale) == 0) q_scale else blk_qs: {
        qs_sq = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_squeeze(&qs_sq, q_scale, s));
        break :blk_qs qs_sq;
    };
    const ks_0d = if (mlx.mlx_array_ndim(k_scale) == 0) k_scale else blk_ks: {
        ks_sq = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_squeeze(&ks_sq, k_scale, s));
        break :blk_ks ks_sq;
    };

    const gt = gateDtype(dt, st_dt);
    const k_pre = switch (ab_src) {
        .arrays => try getGdnVerifyPreKernel(),
        .fused => try getGdnVerifyPreFusedAbKernel(),
    };
    const k_tree = if (norm_gate_opt != null) try getGdnVerifyTreeNormGateRotKernel() else try getGdnVerifyTreeKernel();

    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    const cfg_pre = switch (ab_src) {
        .arrays => |ab| blk_arr: {
            const pre_key = GdnVerifyPreCfgKey{
                .hk = hk,
                .hv = hv,
                .dk = dk,
                .dv = dv,
                .t_len = t_len,
                .qs = qs,
                .ab_stride = ab.ab_stride,
                .a_off = ab.a_off,
                .b_off = ab.b_off,
                .dt = dt,
                .st = st_dt,
            };
            break :blk_arr g_gdn_verify_pre_cfgs.get(pre_key) orelse blk_pre: {
                const cfg = mlx.mlx_fast_metal_kernel_config_new();
                errdefer {
                    _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
                    _ = std.c.pthread_mutex_unlock(&g_epi_mu);
                }
                try addVerifyPreCommonConfig(cfg, hk, hv, dk, dv, c_dim, t_len, qs, dt, st_dt, gt);
                inline for (.{
                    .{ "ABS", ab.ab_stride },
                    .{ "AOFF", ab.a_off },
                    .{ "BOFF", ab.b_off },
                }) |kv| {
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
                }
                try g_gdn_verify_pre_cfgs.put(std.heap.c_allocator, pre_key, cfg);
                break :blk_pre cfg;
            };
        },
        .fused => |f| blk_fus: {
            const pre_key = GdnVerifyPreFusedAbCfgKey{
                .hk = hk,
                .hv = hv,
                .dk = dk,
                .dv = dv,
                .t_len = t_len,
                .qs = qs,
                .k_dim = f.k_dim,
                .dt = dt,
                .st = st_dt,
            };
            break :blk_fus g_gdn_verify_pre_fused_ab_cfgs.get(pre_key) orelse blk_pre: {
                const cfg = mlx.mlx_fast_metal_kernel_config_new();
                errdefer {
                    _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
                    _ = std.c.pthread_mutex_unlock(&g_epi_mu);
                }
                try addVerifyPreCommonConfig(cfg, hk, hv, dk, dv, c_dim, t_len, qs, dt, st_dt, gt);
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", f.k_dim));
                try g_gdn_verify_pre_fused_ab_cfgs.put(std.heap.c_allocator, pre_key, cfg);
                break :blk_pre cfg;
            };
        },
    };
    const cfg_tree = if (norm_gate_opt) |ngr| blk_ngr: {
        const nw_dt = mlx.mlx_array_dtype(ngr.norm_w);
        const eps_bits: u32 = @bitCast(ngr.eps);
        const ngr_key = GdnVerifyTreeNormGateRotCfgKey{
            .hk = hk,
            .hv = hv,
            .dk = dk,
            .dv = dv,
            .t_len = t_len,
            .is_linear = is_linear,
            .z_off = c_dim,
            .z_stride = qs,
            .eps_bits = eps_bits,
            .dt = dt,
            .st = st_dt,
            .nw_dt = nw_dt,
            .rot_dt = ngr.rot_dt,
        };
        break :blk_ngr g_gdn_verify_tree_norm_gate_rot_cfgs.get(ngr_key) orelse blk_tree: {
            const cfg = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
                _ = std.c.pthread_mutex_unlock(&g_epi_mu);
            }
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ t_len, hv * dv }, 2, ngr.rot_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, 32 * @divExact(hv, 2), 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 32, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "StT", st_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "GT", gt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "NT", nw_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "ROT_T", ngr.rot_dt));
            inline for (.{
                .{ "HK", hk },
                .{ "HV", hv },
                .{ "DK", dk },
                .{ "DV", dv },
                .{ "C", c_dim },
                .{ "TL", t_len },
                .{ "LINEAR", @intFromBool(is_linear) },
                .{ "Z_OFF", c_dim },
                .{ "Z_STRIDE", qs },
                .{ "EPS_BITS", @as(c_int, @bitCast(eps_bits)) },
            }) |kv| {
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
            }
            try g_gdn_verify_tree_norm_gate_rot_cfgs.put(std.heap.c_allocator, ngr_key, cfg);
            break :blk_tree cfg;
        };
    } else blk_plain: {
        const tree_key = GdnVerifyTreeCfgKey{
            .hk = hk,
            .hv = hv,
            .dk = dk,
            .dv = dv,
            .t_len = t_len,
            .is_linear = is_linear,
            .dt = dt,
            .st = st_dt,
        };
        break :blk_plain g_gdn_verify_tree_cfgs.get(tree_key) orelse blk_tree: {
            const cfg = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
                _ = std.c.pthread_mutex_unlock(&g_epi_mu);
            }
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, t_len, hv, dv }, 4, dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, dv, hv));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 4, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "StT", st_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "GT", gt));
            inline for (.{
                .{ "HK", hk },
                .{ "HV", hv },
                .{ "DK", dk },
                .{ "DV", dv },
                .{ "C", c_dim },
                .{ "TL", t_len },
                .{ "LINEAR", @intFromBool(is_linear) },
            }) |kv| {
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
            }
            try g_gdn_verify_tree_cfgs.put(std.heap.c_allocator, tree_key, cfg);
            break :blk_tree cfg;
        };
    };
    _ = std.c.pthread_mutex_unlock(&g_epi_mu);

    const arg1 = switch (ab_src) {
        .arrays => |ab| ab.a_in,
        .fused => |f| f.x_in,
    };
    const arg2 = switch (ab_src) {
        .arrays => |ab| ab.b_in,
        .fused => |f| f.w_ab,
    };
    const in1 = [_]mlx.mlx_array{ j_all, arg1, arg2, conv_state, conv_w, a_log, dt_bias, qs_0d, ks_0d, tree_table };
    const v1 = mlx.mlx_vector_array_new_data(&in1, in1.len);
    defer _ = mlx.mlx_vector_array_free(v1);
    var o1 = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(o1);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&o1, k_pre, v1, cfg_pre, s));

    var pre: [5]mlx.mlx_array = @splat(.{ .ctx = null });
    defer _ = mlx.mlx_array_free(pre[0]);
    errdefer for (pre[1..]) |arr| if (arr.ctx != null) {
        _ = mlx.mlx_array_free(arr);
    };
    for (&pre, 0..) |*arr, idx| {
        arr.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(arr, o1, idx));
    }

    var o2 = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(o2);
    if (norm_gate_opt) |ngr| {
        const in2 = [_]mlx.mlx_array{ pre[0], pre[1], pre[2], pre[3], ssm_state, tree_table, j_all, ngr.norm_w };
        const v2 = mlx.mlx_vector_array_new_data(&in2, in2.len);
        defer _ = mlx.mlx_vector_array_free(v2);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&o2, k_tree, v2, cfg_tree, s));
    } else {
        const in2 = [_]mlx.mlx_array{ pre[0], pre[1], pre[2], pre[3], ssm_state, tree_table };
        const v2 = mlx.mlx_vector_array_new_data(&in2, in2.len);
        defer _ = mlx.mlx_vector_array_free(v2);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&o2, k_tree, v2, cfg_tree, s));
    }

    var y_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y_out);
    try mlx.check(mlx.mlx_vector_array_get(&y_out, o2, 0));

    return .{
        .y = y_out,
        .conv_input = pre[4],
        .k = pre[1],
        .v = pre[2],
        .gb = pre[3],
    };
}

/// Strided GDN verify tree (`K1P_strided` + `K1TR_vec`): reads `j_all [1, T, qkv_stride]` directly at col 0
/// with separate `a_in [1, T, hv]` and `b_in [1, T, hv]` and zero slice-copy dispatches.
pub fn gdnVerifyTreeStrided(
    j_all: mlx.mlx_array, // [1, T, qkv_stride] bf16 (qkv at cols 0..C)
    a_in: mlx.mlx_array, // [1, T, hv] bf16
    b_in: mlx.mlx_array, // [1, T, hv] bf16
    conv_state: mlx.mlx_array, // [1, 3, C] bf16
    ssm_state: mlx.mlx_array, // [1, hv, dv, dk] bf16/f32
    conv_w: mlx.mlx_array,
    a_log: mlx.mlx_array,
    dt_bias: mlx.mlx_array,
    q_scale: mlx.mlx_array,
    k_scale: mlx.mlx_array,
    tree_table: mlx.mlx_array, // [6 * T] i32
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    t_len: c_int,
    is_linear: bool,
    s: mlx.mlx_stream,
) !GdnVerifyTreeOut {
    return gdnVerifyTreeStridedImpl(
        j_all,
        .{ .arrays = .{ .a_in = a_in, .b_in = b_in, .ab_stride = hv, .a_off = 0, .b_off = 0 } },
        conv_state,
        ssm_state,
        conv_w,
        a_log,
        dt_bias,
        q_scale,
        k_scale,
        tree_table,
        hk,
        hv,
        dk,
        dv,
        t_len,
        is_linear,
        null,
        s,
    );
}

/// Strided GDN verify tree (`K1P_strided` + `K1TR_vec`) reading packed `ab_in [1, T, 2 * hv]` directly
/// (`AOFF = 0, BOFF = hv, ABS = 2 * hv`) with zero extra buffers and zero MLX slice ops.
pub fn gdnVerifyTreePackedAb(
    j_all: mlx.mlx_array, // [1, T, qkv_stride] bf16 (qkv at cols 0..C)
    ab_in: mlx.mlx_array, // [1, T, 2 * hv] bf16
    conv_state: mlx.mlx_array, // [1, 3, C] bf16
    ssm_state: mlx.mlx_array, // [1, hv, dv, dk] bf16/f32
    conv_w: mlx.mlx_array,
    a_log: mlx.mlx_array,
    dt_bias: mlx.mlx_array,
    q_scale: mlx.mlx_array,
    k_scale: mlx.mlx_array,
    tree_table: mlx.mlx_array, // [6 * T] i32
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    t_len: c_int,
    is_linear: bool,
    s: mlx.mlx_stream,
) !GdnVerifyTreeOut {
    return gdnVerifyTreeStridedImpl(
        j_all,
        .{ .arrays = .{ .a_in = ab_in, .b_in = ab_in, .ab_stride = 2 * hv, .a_off = 0, .b_off = hv } },
        conv_state,
        ssm_state,
        conv_w,
        a_log,
        dt_bias,
        q_scale,
        k_scale,
        tree_table,
        hk,
        hv,
        dk,
        dv,
        t_len,
        is_linear,
        null,
        s,
    );
}

/// Strided GDN verify tree (`K1P_fused_ab` + `K1TR_vec`): fuses `x_in [1, T, K] @ w_ab [K, 2 * hv]`
/// directly inside Launch 1 (`K1P`) so `joined_ab` requires zero separate matmul dispatch.
pub fn gdnVerifyTreeFusedAb(
    j_all: mlx.mlx_array, // [1, T, qkv_stride] bf16/f16 (qkv at cols 0..C)
    x_in: mlx.mlx_array, // [1, T, K] or [T, K] bf16/f16
    w_ab: mlx.mlx_array, // [K, 2 * hv] bf16/f16 (pre-transposed)
    conv_state: mlx.mlx_array, // [1, 3, C]
    ssm_state: mlx.mlx_array, // [1, hv, dv, dk]
    conv_w: mlx.mlx_array,
    a_log: mlx.mlx_array,
    dt_bias: mlx.mlx_array,
    q_scale: mlx.mlx_array,
    k_scale: mlx.mlx_array,
    tree_table: mlx.mlx_array, // [6 * T] i32
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    t_len: c_int,
    is_linear: bool,
    s: mlx.mlx_stream,
) !GdnVerifyTreeOut {
    const w_sh = mlx.getShape(w_ab);
    if (w_sh.len != 2) return error.TurboNaxBadShape;
    return gdnVerifyTreeStridedImpl(
        j_all,
        .{ .fused = .{ .x_in = x_in, .w_ab = w_ab, .k_dim = w_sh[0] } },
        conv_state,
        ssm_state,
        conv_w,
        a_log,
        dt_bias,
        q_scale,
        k_scale,
        tree_table,
        hk,
        hv,
        dk,
        dv,
        t_len,
        is_linear,
        null,
        s,
    );
}

/// Superfused GDN verify tree (`K1P_fused_ab` + `K1TR_norm_gate_rot`):
/// computes GDN recurrence and fuses per-head `RMSNorm(128) * norm_w * sigmoid(z) + H=256 FWHT`
/// directly in Launch 2, eliminating `y [1, T, hv, dv]` DRAM write/read and the `gdnNormGateRot` dispatch.
pub fn gdnVerifyTreeFusedAbNormGateRot(
    j_all: mlx.mlx_array, // [1, T, qkv_stride] bf16/f16 (qkv at 0..C, z at C..C+hv*dv)
    x_in: mlx.mlx_array, // [1, T, K] or [T, K] bf16/f16
    w_ab: mlx.mlx_array, // [K, 2 * hv] bf16/f16 (pre-transposed)
    conv_state: mlx.mlx_array, // [1, 3, C]
    ssm_state: mlx.mlx_array, // [1, hv, dv, dk]
    conv_w: mlx.mlx_array,
    a_log: mlx.mlx_array,
    dt_bias: mlx.mlx_array,
    q_scale: mlx.mlx_array,
    k_scale: mlx.mlx_array,
    tree_table: mlx.mlx_array, // [6 * T] i32
    norm_w: mlx.mlx_array, // [dv]
    eps: f32,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    t_len: c_int,
    is_linear: bool,
    rot_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !GdnVerifyTreeRotOut {
    const w_sh = mlx.getShape(w_ab);
    if (w_sh.len != 2) return error.TurboNaxBadShape;
    const raw = try gdnVerifyTreeStridedImpl(
        j_all,
        .{ .fused = .{ .x_in = x_in, .w_ab = w_ab, .k_dim = w_sh[0] } },
        conv_state,
        ssm_state,
        conv_w,
        a_log,
        dt_bias,
        q_scale,
        k_scale,
        tree_table,
        hk,
        hv,
        dk,
        dv,
        t_len,
        is_linear,
        .{ .norm_w = norm_w, .eps = eps, .rot_dt = rot_dt },
        s,
    );
    return .{
        .x_rot = raw.y,
        .conv_input = raw.conv_input,
        .k = raw.k,
        .v = raw.v,
        .gb = raw.gb,
    };
}

pub const GdnDecodeSingleOut = struct {
    x_rot: mlx.mlx_array, // [T, hv * dv] rot_dt
    conv_state: mlx.mlx_array, // [1, 3, C] dt
    ssm_state: mlx.mlx_array, // [1, hv, dv, dk] st_dt

    pub fn deinit(self: *GdnDecodeSingleOut) void {
        if (self.x_rot.ctx != null) _ = mlx.mlx_array_free(self.x_rot);
        if (self.conv_state.ctx != null) _ = mlx.mlx_array_free(self.conv_state);
        if (self.ssm_state.ctx != null) _ = mlx.mlx_array_free(self.ssm_state);
        self.* = .{
            .x_rot = .{ .ctx = null },
            .conv_state = .{ .ctx = null },
            .ssm_state = .{ .ctx = null },
        };
    }
};

pub const GdnDecodeBatchSingleOut = struct {
    x_rot: mlx.mlx_array, // [B * T, hv * dv] rot_dt
    conv_out: mlx.mlx_array, // [B, 3, C] dt
    state_out: mlx.mlx_array, // [B, hv, dv, dk] st_dt

    pub fn deinit(self: *GdnDecodeBatchSingleOut) void {
        if (self.x_rot.ctx != null) _ = mlx.mlx_array_free(self.x_rot);
        if (self.conv_out.ctx != null) _ = mlx.mlx_array_free(self.conv_out);
        if (self.state_out.ctx != null) _ = mlx.mlx_array_free(self.state_out);
        self.* = .{
            .x_rot = .{ .ctx = null },
            .conv_out = .{ .ctx = null },
            .state_out = .{ .ctx = null },
        };
    }
};

pub const GdnVerifyTreeRotFinalOut = struct {
    x_rot: mlx.mlx_array, // [T, hv * dv] rot_dt
    k: mlx.mlx_array, // [T, hk, dk] f32
    v: mlx.mlx_array, // [T, hv, dv] f32
    gb: mlx.mlx_array, // [T, hv, 2] f32
    conv_input: mlx.mlx_array, // [1, 3 + T, C] dt
    conv_out: mlx.mlx_array, // [1, 3, C] dt
    state_out: mlx.mlx_array, // [1, hv, dv, dk] st_dt

    pub fn deinit(self: *GdnVerifyTreeRotFinalOut) void {
        if (self.x_rot.ctx != null) _ = mlx.mlx_array_free(self.x_rot);
        if (self.k.ctx != null) _ = mlx.mlx_array_free(self.k);
        if (self.v.ctx != null) _ = mlx.mlx_array_free(self.v);
        if (self.gb.ctx != null) _ = mlx.mlx_array_free(self.gb);
        if (self.conv_input.ctx != null) _ = mlx.mlx_array_free(self.conv_input);
        if (self.conv_out.ctx != null) _ = mlx.mlx_array_free(self.conv_out);
        if (self.state_out.ctx != null) _ = mlx.mlx_array_free(self.state_out);
        self.* = .{
            .x_rot = .{ .ctx = null },
            .k = .{ .ctx = null },
            .v = .{ .ctx = null },
            .gb = .{ .ctx = null },
            .conv_input = .{ .ctx = null },
            .conv_out = .{ .ctx = null },
            .state_out = .{ .ctx = null },
        };
    }
};

pub const GdnVerifyTreeRotRootFinalOut = struct {
    x_rot: mlx.mlx_array, // [B * T, hv * dv] rot_dt
    k: mlx.mlx_array, // [B, T, hk, dk] f32
    v: mlx.mlx_array, // [B, T, hv, dv] f32
    gb: mlx.mlx_array, // [B, T, hv, 2] f32
    conv_input: mlx.mlx_array, // [B, 3 + T, C] dt
    conv_out: mlx.mlx_array, // [B, 3, C] dt
    state_out: mlx.mlx_array, // [B, hv, dv, dk] st_dt
    state_root: mlx.mlx_array, // [B, hv, dv, dk] st_dt

    pub fn deinit(self: *GdnVerifyTreeRotRootFinalOut) void {
        if (self.x_rot.ctx != null) _ = mlx.mlx_array_free(self.x_rot);
        if (self.k.ctx != null) _ = mlx.mlx_array_free(self.k);
        if (self.v.ctx != null) _ = mlx.mlx_array_free(self.v);
        if (self.gb.ctx != null) _ = mlx.mlx_array_free(self.gb);
        if (self.conv_input.ctx != null) _ = mlx.mlx_array_free(self.conv_input);
        if (self.conv_out.ctx != null) _ = mlx.mlx_array_free(self.conv_out);
        if (self.state_out.ctx != null) _ = mlx.mlx_array_free(self.state_out);
        if (self.state_root.ctx != null) _ = mlx.mlx_array_free(self.state_root);
        self.* = .{
            .x_rot = .{ .ctx = null },
            .k = .{ .ctx = null },
            .v = .{ .ctx = null },
            .gb = .{ .ctx = null },
            .conv_input = .{ .ctx = null },
            .conv_out = .{ .ctx = null },
            .state_out = .{ .ctx = null },
            .state_root = .{ .ctx = null },
        };
    }
};

pub const GdnVerifyTreeI8Out = struct {
    out_q: mlx.mlx_array, // [B * T, hv * dv] int8
    out_s: mlx.mlx_array, // [hv / 2, B * T] f32
    k: mlx.mlx_array, // [B, T, hk, dk] f32
    v: mlx.mlx_array, // [B, T, hv, dv] f32
    gb: mlx.mlx_array, // [B, T, hv, 2] f32
    conv_input: mlx.mlx_array, // [B, 3 + T, C] dt
    conv_out: mlx.mlx_array, // [B, 3, C] dt
    state_out: mlx.mlx_array, // [B, hv, dv, dk] st_dt
    state_root: mlx.mlx_array = .{ .ctx = null }, // [B, hv, dv, dk] st_dt when state_out_mode == 3

    pub fn deinit(self: *GdnVerifyTreeI8Out) void {
        if (self.out_q.ctx != null) _ = mlx.mlx_array_free(self.out_q);
        if (self.out_s.ctx != null) _ = mlx.mlx_array_free(self.out_s);
        if (self.k.ctx != null) _ = mlx.mlx_array_free(self.k);
        if (self.v.ctx != null) _ = mlx.mlx_array_free(self.v);
        if (self.gb.ctx != null) _ = mlx.mlx_array_free(self.gb);
        if (self.conv_input.ctx != null) _ = mlx.mlx_array_free(self.conv_input);
        if (self.conv_out.ctx != null) _ = mlx.mlx_array_free(self.conv_out);
        if (self.state_out.ctx != null) _ = mlx.mlx_array_free(self.state_out);
        if (self.state_root.ctx != null) _ = mlx.mlx_array_free(self.state_root);
        self.* = .{
            .out_q = .{ .ctx = null },
            .out_s = .{ .ctx = null },
            .k = .{ .ctx = null },
            .v = .{ .ctx = null },
            .gb = .{ .ctx = null },
            .conv_input = .{ .ctx = null },
            .conv_out = .{ .ctx = null },
            .state_out = .{ .ctx = null },
            .state_root = .{ .ctx = null },
        };
    }
};

fn gdnVerifySingleDispatchImpl(
    j_all: mlx.mlx_array,
    ab_src: GdnVerifyAbSource,
    conv_state: mlx.mlx_array,
    ssm_state: mlx.mlx_array,
    conv_w: mlx.mlx_array,
    a_log: mlx.mlx_array,
    dt_bias: mlx.mlx_array,
    q_scale: mlx.mlx_array,
    k_scale: mlx.mlx_array,
    tree_table_opt: ?mlx.mlx_array,
    z_buf: mlx.mlx_array,
    z_off: c_int,
    z_stride: c_int,
    norm_w: mlx.mlx_array,
    eps: f32,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    batch: c_int,
    t_len: c_int,
    is_linear: bool,
    state_out_mode: u8,
    out_i8: bool,
    rot_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !struct {
    x_rot: mlx.mlx_array,
    x_s: mlx.mlx_array,
    a1: mlx.mlx_array,
    a2: mlx.mlx_array,
    a3: mlx.mlx_array,
    a4: mlx.mlx_array,
    a5: mlx.mlx_array,
    a6: mlx.mlx_array,
    a7: mlx.mlx_array,
} {
    if (!mlx.streamIsGpu(s)) return error.TurboNaxBadShape;
    if (state_out_mode > 3 or (state_out_mode != 0 and !is_linear)) return error.TurboNaxBadShape;
    if (batch < 1 or batch > 256 or (batch > 1 and !is_linear)) return error.TurboNaxBadShape;
    if (t_len < 1 or t_len > 16) return error.TurboNaxBadShape;
    if (dk != 128 or dv != 128 or hk < 1 or hv < 2 or hv < hk or @rem(hv, hk) != 0 or @rem(hv, 2) != 0) return error.TurboNaxBadShape;
    const grp = @divExact(hv, hk);
    if (grp > 1 and @rem(grp, 2) != 0) return error.TurboNaxBadShape;

    const total_t: c_int = batch * t_len;
    const c_dim: c_int = 2 * hk * dk + hv * dv;
    const j_sh = mlx.getShape(j_all);
    const qs: c_int = if (j_sh.len == 2) blk_j2: {
        if (j_sh[0] != total_t or j_sh[1] < c_dim) return error.TurboNaxBadShape;
        break :blk_j2 j_sh[1];
    } else if (j_sh.len == 3) blk_j3: {
        if (j_sh[0] != 1 or j_sh[1] != total_t or j_sh[2] < c_dim) return error.TurboNaxBadShape;
        break :blk_j3 j_sh[2];
    } else return error.TurboNaxBadShape;

    if (z_off < 0 or @rem(z_off, 4) != 0 or z_stride < z_off + hv * dv or @rem(z_stride, 4) != 0) return error.TurboNaxBadShape;
    if (@rem(c_dim, 4) != 0 or @rem(qs, 4) != 0) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(conv_state) != @as(usize, @intCast(batch * 3 * c_dim))) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(ssm_state) != @as(usize, @intCast(batch * hv * dv * dk))) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(conv_w) != @as(usize, @intCast(4 * c_dim))) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(a_log) != @as(usize, @intCast(hv))) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(dt_bias) != @as(usize, @intCast(hv))) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(q_scale) != 1 or mlx.mlx_array_size(k_scale) != 1) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(norm_w) != @as(usize, @intCast(dv))) return error.TurboNaxBadShape;
    if (!is_linear) {
        const tt = tree_table_opt orelse return error.TurboNaxBadShape;
        if (mlx.mlx_array_size(tt) != @as(usize, @intCast(6 * t_len))) return error.TurboNaxBadShape;
        if (mlx.mlx_array_dtype(tt) != .int32) return error.TurboNaxBadShape;
    }

    const dt = mlx.mlx_array_dtype(j_all);
    if (dt != .bfloat16 and dt != .float16) return error.TurboNaxBadShape;
    for ([_]mlx.mlx_array{ conv_state, conv_w, a_log, dt_bias, q_scale, k_scale, z_buf }) |arr| {
        if (mlx.mlx_array_dtype(arr) != dt) return error.TurboNaxBadShape;
    }
    const st_dt = mlx.mlx_array_dtype(ssm_state);
    if (st_dt != .bfloat16 and st_dt != .float16 and st_dt != .float32) return error.TurboNaxBadShape;
    const nw_dt = mlx.mlx_array_dtype(norm_w);
    if (!isValidFloatDt(nw_dt)) return error.TurboNaxBadShape;
    if (rot_dt != .bfloat16 and rot_dt != .float16 and rot_dt != .float32) return error.TurboNaxBadShape;

    switch (ab_src) {
        .arrays => |ab| {
            if (ab.ab_stride < hv or ab.a_off < 0 or ab.b_off < 0 or ab.a_off + hv > ab.ab_stride or ab.b_off + hv > ab.ab_stride) {
                return error.TurboNaxBadShape;
            }
            const a_sh = mlx.getShape(ab.a_in);
            const b_sh = mlx.getShape(ab.b_in);
            if (a_sh.len != 3 or a_sh[0] != 1 or a_sh[1] != total_t or a_sh[2] != ab.ab_stride) return error.TurboNaxBadShape;
            if (b_sh.len != 3 or b_sh[0] != 1 or b_sh[1] != total_t or b_sh[2] != ab.ab_stride) return error.TurboNaxBadShape;
            if (mlx.mlx_array_dtype(ab.a_in) != dt or mlx.mlx_array_dtype(ab.b_in) != dt) return error.TurboNaxBadShape;
        },
        .fused => |f| {
            if (f.k_dim < 1) return error.TurboNaxBadShape;
            const x_sh = mlx.getShape(f.x_in);
            if (x_sh.len == 2) {
                if (x_sh[0] != total_t or x_sh[1] != f.k_dim) return error.TurboNaxBadShape;
            } else if (x_sh.len == 3) {
                if (x_sh[0] != 1 or x_sh[1] != total_t or x_sh[2] != f.k_dim) return error.TurboNaxBadShape;
            } else return error.TurboNaxBadShape;
            const w_sh = mlx.getShape(f.w_ab);
            if (w_sh.len != 2 or w_sh[0] != f.k_dim or w_sh[1] != 2 * hv) return error.TurboNaxBadShape;
            if (mlx.mlx_array_dtype(f.x_in) != dt or mlx.mlx_array_dtype(f.w_ab) != dt) return error.TurboNaxBadShape;
        },
    }

    var qs_sq = mlx.mlx_array{ .ctx = null };
    defer if (qs_sq.ctx != null) {
        _ = mlx.mlx_array_free(qs_sq);
    };
    var ks_sq = mlx.mlx_array{ .ctx = null };
    defer if (ks_sq.ctx != null) {
        _ = mlx.mlx_array_free(ks_sq);
    };
    const qs_0d = if (mlx.mlx_array_ndim(q_scale) == 0) q_scale else blk_qs: {
        qs_sq = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_squeeze(&qs_sq, q_scale, s));
        break :blk_qs qs_sq;
    };
    const ks_0d = if (mlx.mlx_array_ndim(k_scale) == 0) k_scale else blk_ks: {
        ks_sq = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_squeeze(&ks_sq, k_scale, s));
        break :blk_ks ks_sq;
    };

    const parents_arr = tree_table_opt orelse getDummyParentsArr();

    const fuse_ab = ab_src == .fused;
    const gt = gateDtype(dt, st_dt);
    const kern = try getGdnVerifySingleDispKernel(fuse_ab, state_out_mode, out_i8);
    const eps_bits: u32 = @bitCast(eps);
    const key = GdnVerify1DispCfgKey{
        .hk = hk,
        .hv = hv,
        .dk = dk,
        .dv = dv,
        .batch = batch,
        .t_len = t_len,
        .qs = qs,
        .is_linear = is_linear,
        .fuse_ab = fuse_ab,
        .state_out_mode = state_out_mode,
        .out_i8 = out_i8,
        .k_or_abs = switch (ab_src) {
            .arrays => |ab| ab.ab_stride,
            .fused => |f| f.k_dim,
        },
        .a_off = switch (ab_src) {
            .arrays => |ab| ab.a_off,
            .fused => 0,
        },
        .b_off = switch (ab_src) {
            .arrays => |ab| ab.b_off,
            .fused => 0,
        },
        .z_off = z_off,
        .z_stride = z_stride,
        .eps_bits = eps_bits,
        .dt = dt,
        .st = st_dt,
        .nw_dt = nw_dt,
        .rot_dt = if (out_i8) .int8 else rot_dt,
    };
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    const cfg = g_gdn_verify_1disp_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_epi_mu);
        }
        if (out_i8) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ total_t, hv * dv }, 2, .int8));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ @divExact(hv, 2), total_t }, 2, .float32));
        } else {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ total_t, hv * dv }, 2, rot_dt));
        }
        if (state_out_mode == 1) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ batch, 3, c_dim }, 3, dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ batch, hv, dv, dk }, 4, st_dt));
        } else if (batch == 1) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ t_len, hk, dk }, 3, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ t_len, hv, dv }, 3, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ t_len, hv, 2 }, 3, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ 1, 3 + t_len, c_dim }, 3, dt));
            if (state_out_mode >= 2) {
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ 1, 3, c_dim }, 3, dt));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ 1, hv, dv, dk }, 4, st_dt));
            }
            if (state_out_mode == 3) {
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ 1, hv, dv, dk }, 4, st_dt));
            }
        } else {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ batch, t_len, hk, dk }, 4, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ batch, t_len, hv, dv }, 4, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ batch, t_len, hv, 2 }, 4, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ batch, 3 + t_len, c_dim }, 3, dt));
            if (state_out_mode >= 2) {
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ batch, 3, c_dim }, 3, dt));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ batch, hv, dv, dk }, 4, st_dt));
            }
            if (state_out_mode == 3) {
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ batch, hv, dv, dk }, 4, st_dt));
            }
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32, 32 * @divExact(hv, 2), batch));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, 32, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "StT", st_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "GT", gt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "NT", nw_dt));
        if (!out_i8) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "ROT_T", rot_dt));
        }
        inline for (.{
            .{ "HK", hk },
            .{ "HV", hv },
            .{ "DK", dk },
            .{ "DV", dv },
            .{ "C", c_dim },
            .{ "TL", t_len },
            .{ "QS", qs },
            .{ "LINEAR", @intFromBool(is_linear) },
            .{ "Z_OFF", z_off },
            .{ "Z_STRIDE", z_stride },
            .{ "EPS_BITS", @as(c_int, @bitCast(eps_bits)) },
        }) |kv| {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, kv[0], kv[1]));
        }
        switch (ab_src) {
            .arrays => |ab| {
                inline for (.{
                    .{ "ABS", ab.ab_stride },
                    .{ "AOFF", ab.a_off },
                    .{ "BOFF", ab.b_off },
                }) |kv| {
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, kv[0], kv[1]));
                }
            },
            .fused => |f| {
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", f.k_dim));
            },
        }
        try g_gdn_verify_1disp_cfgs.put(std.heap.c_allocator, key, cfg_alias: {
            break :cfg_alias c;
        });
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_epi_mu);

    const arg1 = switch (ab_src) {
        .arrays => |ab| ab.a_in,
        .fused => |f| f.x_in,
    };
    const arg2 = switch (ab_src) {
        .arrays => |ab| ab.b_in,
        .fused => |f| f.w_ab,
    };
    const ins = [_]mlx.mlx_array{
        j_all, arg1, arg2, conv_state, ssm_state, conv_w, a_log, dt_bias, qs_0d, ks_0d, parents_arr, z_buf, norm_w,
    };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));

    var x_rot = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(x_rot);
    var x_s = mlx.mlx_array{ .ctx = null };
    errdefer if (x_s.ctx != null) {
        _ = mlx.mlx_array_free(x_s);
    };
    var a1 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(a1);
    var a2 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(a2);
    var a3 = mlx.mlx_array{ .ctx = null };
    errdefer if (a3.ctx != null) {
        _ = mlx.mlx_array_free(a3);
    };
    var a4 = mlx.mlx_array{ .ctx = null };
    errdefer if (a4.ctx != null) {
        _ = mlx.mlx_array_free(a4);
    };
    var a5 = mlx.mlx_array{ .ctx = null };
    errdefer if (a5.ctx != null) {
        _ = mlx.mlx_array_free(a5);
    };
    var a6 = mlx.mlx_array{ .ctx = null };
    errdefer if (a6.ctx != null) {
        _ = mlx.mlx_array_free(a6);
    };
    var a7 = mlx.mlx_array{ .ctx = null };
    errdefer if (a7.ctx != null) {
        _ = mlx.mlx_array_free(a7);
    };
    const base_out: usize = if (out_i8) 2 else 1;
    try mlx.check(mlx.mlx_vector_array_get(&x_rot, ov, 0));
    if (out_i8) {
        x_s = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&x_s, ov, 1));
    }
    try mlx.check(mlx.mlx_vector_array_get(&a1, ov, base_out + 0));
    try mlx.check(mlx.mlx_vector_array_get(&a2, ov, base_out + 1));
    if (state_out_mode != 1) {
        a3 = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&a3, ov, base_out + 2));
        a4 = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&a4, ov, base_out + 3));
    }
    if (state_out_mode >= 2) {
        a5 = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&a5, ov, base_out + 4));
        a6 = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&a6, ov, base_out + 5));
    }
    if (state_out_mode == 3) {
        a7 = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&a7, ov, base_out + 6));
    }
    return .{ .x_rot = x_rot, .x_s = x_s, .a1 = a1, .a2 = a2, .a3 = a3, .a4 = a4, .a5 = a5, .a6 = a6, .a7 = a7 };
}

/// Single-dispatch GDN verify (`EPI_MODE == 11`, `gdnVerifyTreeSingleDispatch`):
/// collapses conv1d + silu + qk_norm + fused a/b + tree/linear recurrence + rmsNorm*sigmoid(z) + H=256 FWHT
/// into ONE Metal dispatch while emitting `(k, v, gb, conv_input)` for commit replay.
pub fn gdnVerifyTreeSingleDispatch(
    j_all: mlx.mlx_array, // [1, T, qkv_stride] bf16/f16 (qkv at 0..C, z at C..C+hv*dv)
    x_in: mlx.mlx_array, // [1, T, K] or [T, K] bf16/f16
    w_ab: mlx.mlx_array, // [K, 2 * hv] bf16/f16 (pre-transposed)
    conv_state: mlx.mlx_array, // [1, 3, C]
    ssm_state: mlx.mlx_array, // [1, hv, dv, dk]
    conv_w: mlx.mlx_array,
    a_log: mlx.mlx_array,
    dt_bias: mlx.mlx_array,
    q_scale: mlx.mlx_array,
    k_scale: mlx.mlx_array,
    tree_table: mlx.mlx_array, // [6 * T] i32
    norm_w: mlx.mlx_array, // [dv]
    eps: f32,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    t_len: c_int,
    is_linear: bool,
    rot_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !GdnVerifyTreeRotOut {
    const w_sh = mlx.getShape(w_ab);
    if (w_sh.len != 2) return error.TurboNaxBadShape;
    const c_dim: c_int = 2 * hk * dk + hv * dv;
    const j_sh = mlx.getShape(j_all);
    const qs: c_int = if (j_sh.len == 2) j_sh[1] else if (j_sh.len == 3) j_sh[2] else return error.TurboNaxBadShape;
    const raw = try gdnVerifySingleDispatchImpl(
        j_all,
        .{ .fused = .{ .x_in = x_in, .w_ab = w_ab, .k_dim = w_sh[0] } },
        conv_state,
        ssm_state,
        conv_w,
        a_log,
        dt_bias,
        q_scale,
        k_scale,
        if (is_linear) null else tree_table,
        j_all,
        c_dim,
        qs,
        norm_w,
        eps,
        hk,
        hv,
        dk,
        dv,
        1,
        t_len,
        is_linear,
        0,
        false,
        rot_dt,
        s,
    );
    return .{
        .x_rot = raw.x_rot,
        .k = raw.a1,
        .v = raw.a2,
        .gb = raw.a3,
        .conv_input = raw.a4,
    };
}

/// Batched single-dispatch linear GDN verify (`batch = 1..16`, `STATE_OUT == 0`):
/// runs all `batch` lanes in one Metal dispatch across grid.z; outputs `(k, v, gb, conv_input)` have leading `batch` dim when `batch > 1`.
pub fn gdnVerifyTreeBatchSingleDispatch(
    j_all: mlx.mlx_array, // [1, B * T, qkv_stride] or [B * T, qkv_stride]
    x_in: mlx.mlx_array, // [1, B * T, K] or [B * T, K]
    w_ab: mlx.mlx_array, // [K, 2 * hv]
    conv_state: mlx.mlx_array, // [B, 3, C]
    ssm_state: mlx.mlx_array, // [B, hv, dv, dk]
    conv_w: mlx.mlx_array,
    a_log: mlx.mlx_array,
    dt_bias: mlx.mlx_array,
    q_scale: mlx.mlx_array,
    k_scale: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    eps: f32,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    batch: c_int,
    t_len: c_int,
    rot_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !GdnVerifyTreeRotOut {
    const w_sh = mlx.getShape(w_ab);
    if (w_sh.len != 2) return error.TurboNaxBadShape;
    const c_dim: c_int = 2 * hk * dk + hv * dv;
    const j_sh = mlx.getShape(j_all);
    const qs: c_int = if (j_sh.len == 2) j_sh[1] else if (j_sh.len == 3) j_sh[2] else return error.TurboNaxBadShape;
    const raw = try gdnVerifySingleDispatchImpl(
        j_all,
        .{ .fused = .{ .x_in = x_in, .w_ab = w_ab, .k_dim = w_sh[0] } },
        conv_state,
        ssm_state,
        conv_w,
        a_log,
        dt_bias,
        q_scale,
        k_scale,
        null,
        j_all,
        c_dim,
        qs,
        norm_w,
        eps,
        hk,
        hv,
        dk,
        dv,
        batch,
        t_len,
        true,
        0,
        false,
        rot_dt,
        s,
    );
    return .{
        .x_rot = raw.x_rot,
        .k = raw.a1,
        .v = raw.a2,
        .gb = raw.a3,
        .conv_input = raw.a4,
    };
}

/// Single-dispatch linear GDN verify (`EPI_MODE == 11`, `STATE_OUT == 2`):
/// emits replay tensors `(k, v, gb, conv_input)` AND final `(conv_out, state_out)` for zero-replay full-accept commit.
pub fn gdnVerifyTreeSingleDispatchWithFinalState(
    j_all: mlx.mlx_array, // [1, T, qkv_stride] bf16/f16 (qkv at 0..C, z at C..C+hv*dv)
    x_in: mlx.mlx_array, // [1, T, K] or [T, K] bf16/f16
    w_ab: mlx.mlx_array, // [K, 2 * hv] bf16/f16 (pre-transposed)
    conv_state: mlx.mlx_array, // [1, 3, C]
    ssm_state: mlx.mlx_array, // [1, hv, dv, dk]
    conv_w: mlx.mlx_array,
    a_log: mlx.mlx_array,
    dt_bias: mlx.mlx_array,
    q_scale: mlx.mlx_array,
    k_scale: mlx.mlx_array,
    tree_table: mlx.mlx_array, // [6 * T] i32
    norm_w: mlx.mlx_array, // [dv]
    eps: f32,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    t_len: c_int,
    is_linear: bool,
    rot_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !GdnVerifyTreeRotFinalOut {
    const w_sh = mlx.getShape(w_ab);
    if (w_sh.len != 2) return error.TurboNaxBadShape;
    const c_dim: c_int = 2 * hk * dk + hv * dv;
    const j_sh = mlx.getShape(j_all);
    const qs: c_int = if (j_sh.len == 2) j_sh[1] else if (j_sh.len == 3) j_sh[2] else return error.TurboNaxBadShape;
    const raw = try gdnVerifySingleDispatchImpl(
        j_all,
        .{ .fused = .{ .x_in = x_in, .w_ab = w_ab, .k_dim = w_sh[0] } },
        conv_state,
        ssm_state,
        conv_w,
        a_log,
        dt_bias,
        q_scale,
        k_scale,
        if (is_linear) null else tree_table,
        j_all,
        c_dim,
        qs,
        norm_w,
        eps,
        hk,
        hv,
        dk,
        dv,
        1,
        t_len,
        is_linear,
        2,
        false,
        rot_dt,
        s,
    );
    return .{
        .x_rot = raw.x_rot,
        .k = raw.a1,
        .v = raw.a2,
        .gb = raw.a3,
        .conv_input = raw.a4,
        .conv_out = raw.a5,
        .state_out = raw.a6,
    };
}

/// Batched single-dispatch linear GDN verify (`batch = 1..16`, `STATE_OUT == 2`):
/// runs all `batch` lanes in one Metal dispatch across grid.z; outputs `(k, v, gb, conv_input, conv_out, state_out)` have leading `batch` dim when `batch > 1`.
pub fn gdnVerifyTreeBatchSingleDispatchWithFinalState(
    j_all: mlx.mlx_array, // [1, B * T, qkv_stride] or [B * T, qkv_stride]
    x_in: mlx.mlx_array, // [1, B * T, K] or [B * T, K]
    w_ab: mlx.mlx_array, // [K, 2 * hv]
    conv_state: mlx.mlx_array, // [B, 3, C]
    ssm_state: mlx.mlx_array, // [B, hv, dv, dk]
    conv_w: mlx.mlx_array,
    a_log: mlx.mlx_array,
    dt_bias: mlx.mlx_array,
    q_scale: mlx.mlx_array,
    k_scale: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    eps: f32,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    batch: c_int,
    t_len: c_int,
    rot_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !GdnVerifyTreeRotFinalOut {
    const w_sh = mlx.getShape(w_ab);
    if (w_sh.len != 2) return error.TurboNaxBadShape;
    const c_dim: c_int = 2 * hk * dk + hv * dv;
    const j_sh = mlx.getShape(j_all);
    const qs: c_int = if (j_sh.len == 2) j_sh[1] else if (j_sh.len == 3) j_sh[2] else return error.TurboNaxBadShape;
    const raw = try gdnVerifySingleDispatchImpl(
        j_all,
        .{ .fused = .{ .x_in = x_in, .w_ab = w_ab, .k_dim = w_sh[0] } },
        conv_state,
        ssm_state,
        conv_w,
        a_log,
        dt_bias,
        q_scale,
        k_scale,
        null,
        j_all,
        c_dim,
        qs,
        norm_w,
        eps,
        hk,
        hv,
        dk,
        dv,
        batch,
        t_len,
        true,
        2,
        false,
        rot_dt,
        s,
    );
    return .{
        .x_rot = raw.x_rot,
        .k = raw.a1,
        .v = raw.a2,
        .gb = raw.a3,
        .conv_input = raw.a4,
        .conv_out = raw.a5,
        .state_out = raw.a6,
    };
}

pub fn gdnVerifyTreeBatchSingleDispatchWithRootAndFinalState(
    j_all: mlx.mlx_array, // [1, B * T, qkv_stride] or [B * T, qkv_stride]
    x_in: mlx.mlx_array, // [1, B * T, K] or [B * T, K]
    w_ab: mlx.mlx_array, // [K, 2 * hv]
    conv_state: mlx.mlx_array, // [B, 3, C]
    ssm_state: mlx.mlx_array, // [B, hv, dv, dk]
    conv_w: mlx.mlx_array,
    a_log: mlx.mlx_array,
    dt_bias: mlx.mlx_array,
    q_scale: mlx.mlx_array,
    k_scale: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    eps: f32,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    batch: c_int,
    t_len: c_int,
    rot_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !GdnVerifyTreeRotRootFinalOut {
    const w_sh = mlx.getShape(w_ab);
    if (w_sh.len != 2) return error.TurboNaxBadShape;
    const c_dim: c_int = 2 * hk * dk + hv * dv;
    const j_sh = mlx.getShape(j_all);
    const qs: c_int = if (j_sh.len == 2) j_sh[1] else if (j_sh.len == 3) j_sh[2] else return error.TurboNaxBadShape;
    const raw = try gdnVerifySingleDispatchImpl(
        j_all,
        .{ .fused = .{ .x_in = x_in, .w_ab = w_ab, .k_dim = w_sh[0] } },
        conv_state,
        ssm_state,
        conv_w,
        a_log,
        dt_bias,
        q_scale,
        k_scale,
        null,
        j_all,
        c_dim,
        qs,
        norm_w,
        eps,
        hk,
        hv,
        dk,
        dv,
        batch,
        t_len,
        true,
        3,
        false,
        rot_dt,
        s,
    );
    return .{
        .x_rot = raw.x_rot,
        .k = raw.a1,
        .v = raw.a2,
        .gb = raw.a3,
        .conv_input = raw.a4,
        .conv_out = raw.a5,
        .state_out = raw.a6,
        .state_root = raw.a7,
    };
}

/// Batched single-dispatch linear GDN verify with fused I8-B256F quantization (`OUT_I8 == 1`, `STATE_OUT == 0`, `2`, or `3`):
/// emits `out_q [B*T, hv*dv] int8` and `out_s [hv/2, B*T] f32` directly from FWHT256 registers for `gemmI8Block`.
pub fn gdnVerifyTreeBatchSingleDispatchI8(
    j_all: mlx.mlx_array, // [1, B * T, qkv_stride] or [B * T, qkv_stride]
    x_in: mlx.mlx_array, // [1, B * T, K] or [B * T, K]
    w_ab: mlx.mlx_array, // [K, 2 * hv]
    conv_state: mlx.mlx_array, // [B, 3, C]
    ssm_state: mlx.mlx_array, // [B, hv, dv, dk]
    conv_w: mlx.mlx_array,
    a_log: mlx.mlx_array,
    dt_bias: mlx.mlx_array,
    q_scale: mlx.mlx_array,
    k_scale: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    eps: f32,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    batch: c_int,
    t_len: c_int,
    state_out_mode: u8, // 0 = no state_out (lazy cold start), 2 = final only (no state_root), 3 = root + final
    s: mlx.mlx_stream,
) !GdnVerifyTreeI8Out {
    if (state_out_mode != 0 and state_out_mode != 2 and state_out_mode != 3) return error.TurboNaxBadShape;
    const w_sh = mlx.getShape(w_ab);
    if (w_sh.len != 2) return error.TurboNaxBadShape;
    const c_dim: c_int = 2 * hk * dk + hv * dv;
    const j_sh = mlx.getShape(j_all);
    const qs: c_int = if (j_sh.len == 2) j_sh[1] else if (j_sh.len == 3) j_sh[2] else return error.TurboNaxBadShape;
    const raw = try gdnVerifySingleDispatchImpl(
        j_all,
        .{ .fused = .{ .x_in = x_in, .w_ab = w_ab, .k_dim = w_sh[0] } },
        conv_state,
        ssm_state,
        conv_w,
        a_log,
        dt_bias,
        q_scale,
        k_scale,
        null,
        j_all,
        c_dim,
        qs,
        norm_w,
        eps,
        hk,
        hv,
        dk,
        dv,
        batch,
        t_len,
        true,
        state_out_mode,
        true,
        .bfloat16,
        s,
    );
    return .{
        .out_q = raw.x_rot,
        .out_s = raw.x_s,
        .k = raw.a1,
        .v = raw.a2,
        .gb = raw.a3,
        .conv_input = raw.a4,
        .conv_out = raw.a5,
        .state_out = raw.a6,
        .state_root = raw.a7,
    };
}

pub const GdnVerifyTreeLazyI8Out = struct {
    out_q: mlx.mlx_array, // [B * T, hv * dv] int8
    out_s: mlx.mlx_array, // [hv / 2, B * T] f32
    committed_state: mlx.mlx_array, // [cap, hv, dv, dk] StT (prev round committed state; zero-copy bindDepends when inplace)
    k: mlx.mlx_array, // [cap, T, hk, dk] f32/bf16
    v: mlx.mlx_array, // [cap, T, hv, dv] f32/bf16
    gb: mlx.mlx_array, // [cap, T, hv, 2] f32
    conv_input: mlx.mlx_array, // [cap, 3 + T, C] bf16/f16
    state_sync: mlx.mlx_array = .{ .ctx = null }, // [1] u32 hazard token when INPLACE_STATE=1; null otherwise

    pub fn deinit(self: *GdnVerifyTreeLazyI8Out) void {
        if (self.out_q.ctx != null) _ = mlx.mlx_array_free(self.out_q);
        if (self.out_s.ctx != null) _ = mlx.mlx_array_free(self.out_s);
        if (self.committed_state.ctx != null) _ = mlx.mlx_array_free(self.committed_state);
        if (self.k.ctx != null) _ = mlx.mlx_array_free(self.k);
        if (self.v.ctx != null) _ = mlx.mlx_array_free(self.v);
        if (self.gb.ctx != null) _ = mlx.mlx_array_free(self.gb);
        if (self.conv_input.ctx != null) _ = mlx.mlx_array_free(self.conv_input);
        if (self.state_sync.ctx != null) _ = mlx.mlx_array_free(self.state_sync);
        self.* = .{
            .out_q = .{ .ctx = null },
            .out_s = .{ .ctx = null },
            .committed_state = .{ .ctx = null },
            .k = .{ .ctx = null },
            .v = .{ .ctx = null },
            .gb = .{ .ctx = null },
            .conv_input = .{ .ctx = null },
            .state_sync = .{ .ctx = null },
        };
    }
};

var g_gdn_epi11_v2_atomic: std.atomic.Value(i8) = std.atomic.Value(i8).init(-1);
var g_gdn_epi11_inplace_atomic: std.atomic.Value(i8) = std.atomic.Value(i8).init(-1);
var g_gdn_epi11_fork_dv4_atomic: std.atomic.Value(i8) = std.atomic.Value(i8).init(-1);

/// Returns whether `EPI_MODE == 11` (`LAZY_COMMIT == 1`, non-Q8 16-bit state) uses the Wave 21B v2
/// high-bandwidth kernel (`TNX_GDN_EPI11_V2=1`, default OFF = `0`), cached atomically once.
pub fn gdnEpi11V2Enabled() bool {
    const cached = g_gdn_epi11_v2_atomic.load(.acquire);
    if (cached >= 0) return cached != 0;
    var val: i8 = 0;
    if (std.c.getenv("TNX_GDN_EPI11_V2")) |raw| {
        const val_s = std.mem.span(raw);
        if (std.mem.eql(u8, val_s, "1") or std.mem.eql(u8, val_s, "true")) {
            val = 1;
        } else if (std.mem.eql(u8, val_s, "0") or std.mem.eql(u8, val_s, "false")) {
            val = 0;
        }
    }
    g_gdn_epi11_v2_atomic.store(val, .release);
    return val != 0;
}

/// Returns whether opt-in Wave 23 in-place persistent BF16 SSM state update (`TNX_GDN_EPI11_INPLACE=1`,
/// default OFF = `0`) is enabled for `PersistGdnPool` callers, cached atomically once.
pub fn gdnEpi11InplaceEnabled() bool {
    const cached = g_gdn_epi11_inplace_atomic.load(.acquire);
    if (cached >= 0) return cached != 0;
    var val: i8 = 0;
    if (std.c.getenv("TNX_GDN_EPI11_INPLACE")) |raw| {
        const val_s = std.mem.span(raw);
        if (std.mem.eql(u8, val_s, "1") or std.mem.eql(u8, val_s, "true")) {
            val = 1;
        } else if (std.mem.eql(u8, val_s, "0") or std.mem.eql(u8, val_s, "false")) {
            val = 0;
        }
    }
    g_gdn_epi11_inplace_atomic.store(val, .release);
    return val != 0;
}

/// Returns the opt-in Wave 23 `FORK_TREE=1` occupancy / register-spill fix mode from `TNX_GDN_EPI11_FORK_DV4`:
/// `0` = OFF (default), `1` = `DV_SLICE=4, TG_SG=8 (DV_H=2)`, `2` = `DV_SLICE=4, TG_SG=16 (8 SGs/head, 16 dv/SG)`,
/// `3` = `DV_SLICE=2, TG_SG=8 (DV_H=1)`.
pub fn gdnEpi11ForkDv4Mode() u8 {
    const cached = g_gdn_epi11_fork_dv4_atomic.load(.acquire);
    if (cached >= 0) return @intCast(cached);
    var val: i8 = 0;
    if (std.c.getenv("TNX_GDN_EPI11_FORK_DV4")) |raw| {
        const val_s = std.mem.span(raw);
        if (std.mem.eql(u8, val_s, "1") or std.mem.eql(u8, val_s, "true")) {
            val = 1;
        } else if (std.mem.eql(u8, val_s, "2")) {
            val = 2;
        } else if (std.mem.eql(u8, val_s, "3")) {
            val = 3;
        } else if (std.mem.eql(u8, val_s, "0") or std.mem.eql(u8, val_s, "false")) {
            val = 0;
        }
    }
    g_gdn_epi11_fork_dv4_atomic.store(val, .release);
    return @intCast(val);
}

/// Resets the atomically cached `TNX_GDN_EPI11_*` env flags so tests or runtime toggles can reload them.
pub fn reloadGdnEpi11Env() void {
    g_gdn_epi11_v2_atomic.store(-1, .release);
    g_gdn_epi11_inplace_atomic.store(-1, .release);
    g_gdn_epi11_fork_dv4_atomic.store(-1, .release);
}

/// Returns the opt-in `EPI_MODE == 11` (`LAZY_COMMIT == 1`) 256-thread (8-SG) `DV_SLICE` size from `TNX_GDN_LAZY_TG256`:
/// `0` = OFF (default 1024-thread / 32-SG), `4` (`=1`/`=true`/`=4`), `2` (`=2`), or `8` (`=8`).
pub fn gdnLazyTg256Slice() c_int {
    if (std.c.getenv("TNX_GDN_LAZY_TG256")) |raw| {
        const val_s = std.mem.span(raw);
        if (std.mem.eql(u8, val_s, "1") or std.mem.eql(u8, val_s, "true") or std.mem.eql(u8, val_s, "4")) return 4;
        if (std.mem.eql(u8, val_s, "2")) return 2;
        if (std.mem.eql(u8, val_s, "8")) return 8;
        if (std.mem.eql(u8, val_s, "0") or std.mem.eql(u8, val_s, "false")) return 0;
    }
    return 0;
}

/// Returns whether `EPI_MODE == 11` (`LAZY_COMMIT == 1`) emits `pk`/`pv` prework buffers in `dt` (`bfloat16`/`float16`)
/// instead of `float32` (`TNX_GDN_PREWORK_BF16=1`, default OFF; 0-ULP bit-exact since both `pk` and `pv` are already `T`).
pub fn gdnPreworkBf16Enabled() bool {
    if (std.c.getenv("TNX_GDN_PREWORK_BF16")) |raw| {
        const val_s = std.mem.span(raw);
        if (std.mem.eql(u8, val_s, "1") or std.mem.eql(u8, val_s, "true")) return true;
        if (std.mem.eql(u8, val_s, "0") or std.mem.eql(u8, val_s, "false")) return false;
    }
    return false;
}

/// Fused GDN Lazy-Commit + Linear Verify (`EPI_MODE == 11`, `LAZY_COMMIT == 1`, `FUSE_AB == 1`, `OUT_I8 == 1`, `STATE_OUT == 0`):
/// reads `prev_ssm_state` ONCE, replays `0..prev_path_lens[b]-1` in registers (0-ULP vs `EPI_MODE == 14`),
/// stores `committed_state` ONCE, slices conv history directly from `prev_conv_in`, runs `t = 0..T-1`,
/// and emits `(out_q, out_s, committed_state, k, v, gb, conv_input)` in a single Metal dispatch (15 in + 7 out = 22 device buffers).
fn gdnVerifyTreeBatchLazyCommitI8Impl(
    j_all: mlx.mlx_array, // [1, B * T, qkv_stride] or [B * T, qkv_stride]
    x_in: mlx.mlx_array, // [1, B * T, K] or [B * T, K]
    w_ab: mlx.mlx_array, // [K, 2 * hv]
    prev_ssm_state: mlx.mlx_array, // [cap, hv, dv, dk]
    prev_pk: mlx.mlx_array, // [cap, prev_TL, hk, dk] f32
    prev_pv: mlx.mlx_array, // [cap, prev_TL, hv, dv] f32
    prev_pg: mlx.mlx_array, // [cap, prev_TL, hv, 2] f32
    prev_conv_in: mlx.mlx_array, // [cap, 3 + prev_TL, C] bf16/f16
    prev_path_lens: mlx.mlx_array, // [cap] i32
    conv_w: mlx.mlx_array,
    a_log: mlx.mlx_array,
    dt_bias: mlx.mlx_array,
    q_scale: mlx.mlx_array,
    k_scale: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    row_map_opt: ?mlx.mlx_array, // optional [B] i32 when ROW_MAP=1
    lane_modes_opt: ?mlx.mlx_array, // optional [B] i32 when FORK_TREE=1 (PATH_PACK=1)
    inplace_req: bool, // true: update prev_ssm_state in-place for active injective rows + emit state_sync [1] u32
    prev_state_dep_opt: ?mlx.mlx_array, // optional [1] u32 previous round state_sync token for Metal RAW/WAW barrier
    state_cap: c_int, // cap >= B (equals B when row_map_opt == null)
    eps: f32,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    batch: c_int,
    t_len: c_int,
    s: mlx.mlx_stream,
) !GdnVerifyTreeLazyI8Out {
    if (!mlx.streamIsGpu(s)) return error.TurboNaxBadShape;
    if (batch < 1 or batch > 256 or state_cap < batch or state_cap > 256 or t_len < 1 or t_len > 16) return error.TurboNaxBadShape;
    const use_row_map = row_map_opt != null;
    const use_fork_tree = lane_modes_opt != null;
    if (use_fork_tree and t_len > 4) return error.TurboNaxBadShape;
    if (!use_row_map and state_cap != batch) return error.TurboNaxBadShape;
    if (dk != 128 or dv != 128 or hk < 1 or hv < 2 or hv < hk or @rem(hv, hk) != 0 or @rem(hv, 2) != 0) return error.TurboNaxBadShape;
    const grp = @divExact(hv, hk);
    if (grp > 1 and @rem(grp, 2) != 0) return error.TurboNaxBadShape;

    const total_t: c_int = batch * t_len;
    const c_dim: c_int = 2 * hk * dk + hv * dv;
    const j_sh = mlx.getShape(j_all);
    const qs: c_int = if (j_sh.len == 2) blk_j2: {
        if (j_sh[0] != total_t or j_sh[1] < c_dim + hv * dv) return error.TurboNaxBadShape;
        break :blk_j2 j_sh[1];
    } else if (j_sh.len == 3) blk_j3: {
        if (j_sh[0] != 1 or j_sh[1] != total_t or j_sh[2] < c_dim + hv * dv) return error.TurboNaxBadShape;
        break :blk_j3 j_sh[2];
    } else return error.TurboNaxBadShape;

    if (@rem(c_dim, 4) != 0 or @rem(qs, 4) != 0) return error.TurboNaxBadShape;

    const w_sh = mlx.getShape(w_ab);
    if (w_sh.len != 2 or w_sh[0] < 1 or w_sh[1] != 2 * hv) return error.TurboNaxBadShape;
    const k_dim: c_int = w_sh[0];
    const x_sh = mlx.getShape(x_in);
    if (x_sh.len == 2) {
        if (x_sh[0] != total_t or x_sh[1] != k_dim) return error.TurboNaxBadShape;
    } else if (x_sh.len == 3) {
        if (x_sh[0] != 1 or x_sh[1] != total_t or x_sh[2] != k_dim) return error.TurboNaxBadShape;
    } else return error.TurboNaxBadShape;

    const ppk_sh = mlx.getShape(prev_pk);
    if (ppk_sh.len != 4 or ppk_sh[0] != state_cap or ppk_sh[1] < 1 or ppk_sh[1] > 16 or ppk_sh[2] != hk or ppk_sh[3] != dk) {
        return error.TurboNaxBadShape;
    }
    const prev_tl: c_int = ppk_sh[1];
    const ppv_sh = mlx.getShape(prev_pv);
    const ppg_sh = mlx.getShape(prev_pg);
    const pci_sh = mlx.getShape(prev_conv_in);
    const ppl_sh = mlx.getShape(prev_path_lens);
    const pst_sh = mlx.getShape(prev_ssm_state);
    if (ppv_sh.len != 4 or ppv_sh[0] != state_cap or ppv_sh[1] != prev_tl or ppv_sh[2] != hv or ppv_sh[3] != dv) return error.TurboNaxBadShape;
    if (ppg_sh.len != 4 or ppg_sh[0] != state_cap or ppg_sh[1] != prev_tl or ppg_sh[2] != hv or ppg_sh[3] != 2) return error.TurboNaxBadShape;
    if (pci_sh.len != 3 or pci_sh[0] != state_cap or pci_sh[1] != 3 + prev_tl or pci_sh[2] != c_dim) return error.TurboNaxBadShape;
    if (ppl_sh.len != 1 or ppl_sh[0] != state_cap) return error.TurboNaxBadShape;
    if (pst_sh.len != 4 or pst_sh[0] != state_cap or pst_sh[1] != hv or pst_sh[2] != dv or pst_sh[3] != dk) return error.TurboNaxBadShape;
    if (row_map_opt) |rm| {
        const rm_sh = mlx.getShape(rm);
        if (rm_sh.len != 1 or rm_sh[0] != batch or mlx.mlx_array_dtype(rm) != .int32) return error.TurboNaxBadShape;
    }
    if (lane_modes_opt) |lm| {
        const lm_sh = mlx.getShape(lm);
        if (lm_sh.len != 1 or lm_sh[0] != batch or mlx.mlx_array_dtype(lm) != .int32) return error.TurboNaxBadShape;
    }
    if (prev_state_dep_opt) |dep| {
        if (mlx.mlx_array_size(dep) < 1 or mlx.mlx_array_dtype(dep) != .uint32) return error.TurboNaxBadShape;
    }
    if (mlx.mlx_array_size(conv_w) != @as(usize, @intCast(4 * c_dim))) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(a_log) != @as(usize, @intCast(hv))) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(dt_bias) != @as(usize, @intCast(hv))) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(q_scale) != 1 or mlx.mlx_array_size(k_scale) != 1) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(norm_w) != @as(usize, @intCast(dv))) return error.TurboNaxBadShape;

    const dt = mlx.mlx_array_dtype(j_all);
    if (dt != .bfloat16 and dt != .float16) return error.TurboNaxBadShape;
    for ([_]mlx.mlx_array{ x_in, w_ab, prev_conv_in, conv_w, a_log, dt_bias, q_scale, k_scale }) |arr| {
        if (mlx.mlx_array_dtype(arr) != dt) return error.TurboNaxBadShape;
    }
    const st_dt = mlx.mlx_array_dtype(prev_ssm_state);
    if (st_dt != .bfloat16 and st_dt != .float16 and st_dt != .float32) return error.TurboNaxBadShape;
    const prev_pt = mlx.mlx_array_dtype(prev_pk);
    if ((prev_pt != .float32 and prev_pt != dt) or mlx.mlx_array_dtype(prev_pv) != prev_pt or mlx.mlx_array_dtype(prev_pg) != .float32) {
        return error.TurboNaxBadShape;
    }
    if (mlx.mlx_array_dtype(prev_path_lens) != .int32) return error.TurboNaxBadShape;
    const nw_dt = mlx.mlx_array_dtype(norm_w);
    if (!isValidFloatDt(nw_dt)) return error.TurboNaxBadShape;
    const out_pt: mlx.mlx_dtype = if (gdnPreworkBf16Enabled()) dt else .float32;
    const use_inplace = inplace_req and (st_dt == .bfloat16 or st_dt == .float16);
    if (use_inplace) {
        if (mlx.arrayStridesIfAvailable(prev_ssm_state)) |st_str| {
            const exp2: usize = @intCast(dk);
            const exp1: usize = @as(usize, @intCast(dv)) * exp2;
            const exp0: usize = @as(usize, @intCast(hv)) * exp1;
            if (st_str[3] != 1 or st_str[2] != exp2 or st_str[1] != exp1 or (state_cap > 1 and st_str[0] != exp0)) {
                return error.TurboNaxBadShape;
            }
        }
    }
    const epi11_v2 = (gdnEpi11V2Enabled() or use_inplace) and (st_dt == .bfloat16 or st_dt == .float16);
    const tg256_slice = gdnLazyTg256Slice();
    const fork_dv4_mode: u8 = if (use_fork_tree and epi11_v2) gdnEpi11ForkDv4Mode() else 0;
    const tg_sg: c_int = if (fork_dv4_mode == 2)
        16
    else if (epi11_v2 or tg256_slice != 0)
        8
    else
        32;
    const dv_slice: c_int = if (fork_dv4_mode == 1 or fork_dv4_mode == 2)
        4
    else if (fork_dv4_mode == 3)
        2
    else if (epi11_v2)
        (if (tg256_slice != 0) tg256_slice else 4)
    else
        (if (tg256_slice != 0) tg256_slice else 8);

    var qs_sq = mlx.mlx_array{ .ctx = null };
    defer if (qs_sq.ctx != null) {
        _ = mlx.mlx_array_free(qs_sq);
    };
    var ks_sq = mlx.mlx_array{ .ctx = null };
    defer if (ks_sq.ctx != null) {
        _ = mlx.mlx_array_free(ks_sq);
    };
    const qs_0d = if (mlx.mlx_array_ndim(q_scale) == 0) q_scale else blk_qs: {
        qs_sq = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_squeeze(&qs_sq, q_scale, s));
        break :blk_qs qs_sq;
    };
    const ks_0d = if (mlx.mlx_array_ndim(k_scale) == 0) k_scale else blk_ks: {
        ks_sq = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_squeeze(&ks_sq, k_scale, s));
        break :blk_ks ks_sq;
    };

    const gt = gateDtype(dt, st_dt);
    const kern = if (use_inplace)
        try getGdnVerifyLazyI8V2InPlaceKernel(use_row_map, use_fork_tree)
    else if (epi11_v2)
        try getGdnVerifyLazyI8V2Kernel(use_row_map, use_fork_tree)
    else
        try getGdnVerifyLazyI8Kernel(use_row_map, use_fork_tree);
    const eps_bits: u32 = @bitCast(eps);
    const key = GdnVerifyLazyI8CfgKey{
        .hk = hk,
        .hv = hv,
        .dk = dk,
        .dv = dv,
        .batch = batch,
        .state_cap = state_cap,
        .t_len = t_len,
        .qs = qs,
        .k_dim = k_dim,
        .eps_bits = eps_bits,
        .use_row_map = use_row_map,
        .use_fork_tree = use_fork_tree,
        .dt = dt,
        .st = st_dt,
        .nw_dt = nw_dt,
        .prev_pt = prev_pt,
        .out_pt = out_pt,
        .tg_sg = tg_sg,
        .dv_slice = dv_slice,
        .epi11_v2 = epi11_v2,
        .inplace_state = use_inplace,
    };
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    const cfg = g_gdn_verify_lazy_i8_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_epi_mu);
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ total_t, hv * dv }, 2, .int8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ @divExact(hv, 2), total_t }, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ state_cap, t_len, hk, dk }, 4, out_pt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ state_cap, t_len, hv, dv }, 4, out_pt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ state_cap, t_len, hv, 2 }, 4, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ state_cap, 3 + t_len, c_dim }, 3, dt));
        if (use_inplace) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{1}, 1, .uint32));
        } else {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ state_cap, hv, dv, dk }, 4, st_dt));
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32, tg_sg * @divExact(hv, 2), batch));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, tg_sg, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "StT", st_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "GT", gt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "NT", nw_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "PrevPT", prev_pt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OutPT", out_pt));
        inline for (.{
            .{ "HK", hk },
            .{ "HV", hv },
            .{ "DK", dk },
            .{ "DV", dv },
            .{ "C", c_dim },
            .{ "TL", t_len },
            .{ "QS", qs },
            .{ "LINEAR", @as(c_int, 1) },
            .{ "Z_OFF", c_dim },
            .{ "Z_STRIDE", qs },
            .{ "EPS_BITS", @as(c_int, @bitCast(eps_bits)) },
            .{ "K", k_dim },
            .{ "TG_SG", tg_sg },
            .{ "DV_SLICE", dv_slice },
        }) |kv| {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, kv[0], kv[1]));
        }
        try g_gdn_verify_lazy_i8_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_epi_mu);

    var ins_buf: [18]mlx.mlx_array = undefined;
    var n_ins: usize = 0;
    ins_buf[n_ins] = j_all; n_ins += 1;
    ins_buf[n_ins] = x_in; n_ins += 1;
    ins_buf[n_ins] = w_ab; n_ins += 1;
    ins_buf[n_ins] = prev_ssm_state; n_ins += 1;
    ins_buf[n_ins] = prev_pk; n_ins += 1;
    ins_buf[n_ins] = prev_pv; n_ins += 1;
    ins_buf[n_ins] = prev_pg; n_ins += 1;
    ins_buf[n_ins] = prev_conv_in; n_ins += 1;
    ins_buf[n_ins] = prev_path_lens; n_ins += 1;
    ins_buf[n_ins] = conv_w; n_ins += 1;
    ins_buf[n_ins] = a_log; n_ins += 1;
    ins_buf[n_ins] = dt_bias; n_ins += 1;
    ins_buf[n_ins] = qs_0d; n_ins += 1;
    ins_buf[n_ins] = ks_0d; n_ins += 1;
    ins_buf[n_ins] = norm_w; n_ins += 1;
    if (row_map_opt) |rm| {
        ins_buf[n_ins] = rm; n_ins += 1;
    }
    if (lane_modes_opt) |lm| {
        ins_buf[n_ins] = lm; n_ins += 1;
    }
    if (use_inplace) {
        ins_buf[n_ins] = prev_state_dep_opt orelse getDummySyncU32Arr();
        n_ins += 1;
    }
    const iv = mlx.mlx_vector_array_new_data(&ins_buf, n_ins);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));

    var out = GdnVerifyTreeLazyI8Out{
        .out_q = mlx.mlx_array_new(),
        .out_s = mlx.mlx_array_new(),
        .committed_state = .{ .ctx = null },
        .k = mlx.mlx_array_new(),
        .v = mlx.mlx_array_new(),
        .gb = mlx.mlx_array_new(),
        .conv_input = mlx.mlx_array_new(),
        .state_sync = .{ .ctx = null },
    };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.out_q, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.out_s, ov, 1));
    try mlx.check(mlx.mlx_vector_array_get(&out.k, ov, 2));
    try mlx.check(mlx.mlx_vector_array_get(&out.v, ov, 3));
    try mlx.check(mlx.mlx_vector_array_get(&out.gb, ov, 4));
    try mlx.check(mlx.mlx_vector_array_get(&out.conv_input, ov, 5));
    if (use_inplace) {
        var sync_arr = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(sync_arr);
        try mlx.check(mlx.mlx_vector_array_get(&sync_arr, ov, 6));
        out.committed_state = try bindDepends(prev_ssm_state, sync_arr);
        out.state_sync = sync_arr;
    } else {
        out.committed_state = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&out.committed_state, ov, 6));
    }
    return out;
}

pub fn gdnVerifyTreeBatchLazyCommitI8(
    j_all: mlx.mlx_array, // [1, B * T, qkv_stride] or [B * T, qkv_stride]
    x_in: mlx.mlx_array, // [1, B * T, K] or [B * T, K]
    w_ab: mlx.mlx_array, // [K, 2 * hv]
    prev_ssm_state: mlx.mlx_array, // [B, hv, dv, dk]
    prev_pk: mlx.mlx_array, // [B, prev_TL, hk, dk] f32
    prev_pv: mlx.mlx_array, // [B, prev_TL, hv, dv] f32
    prev_pg: mlx.mlx_array, // [B, prev_TL, hv, 2] f32
    prev_conv_in: mlx.mlx_array, // [B, 3 + prev_TL, C] bf16/f16
    prev_path_lens: mlx.mlx_array, // [B] i32
    conv_w: mlx.mlx_array,
    a_log: mlx.mlx_array,
    dt_bias: mlx.mlx_array,
    q_scale: mlx.mlx_array,
    k_scale: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    eps: f32,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    batch: c_int,
    t_len: c_int,
    s: mlx.mlx_stream,
) !GdnVerifyTreeLazyI8Out {
    return gdnVerifyTreeBatchLazyCommitI8Impl(
        j_all, x_in, w_ab, prev_ssm_state,
        prev_pk, prev_pv, prev_pg, prev_conv_in, prev_path_lens,
        conv_w, a_log, dt_bias, q_scale, k_scale, norm_w,
        null, null, false, null, batch, eps, hk, hv, dk, dv, batch, t_len, s,
    );
}

/// Sparse row-mapped fused lazy-commit GDN verify (`EPI_MODE == 11`, `LAZY_COMMIT == 1`, `ROW_MAP == 1`):
/// reads dense `[B * T, ...]` activations and sparse `[state_cap, ...]` persistent state via `row_map [B] i32`,
/// emitting dense `(out_q, out_s)` and sparse `[state_cap, ...]` `(committed_state, k, v, gb, conv_input)`.
pub fn gdnVerifyTreeBatchLazyCommitI8RowMap(
    j_all: mlx.mlx_array, // [1, B * T, qkv_stride] or [B * T, qkv_stride]
    x_in: mlx.mlx_array, // [1, B * T, K] or [B * T, K]
    w_ab: mlx.mlx_array, // [K, 2 * hv]
    prev_ssm_state: mlx.mlx_array, // [state_cap, hv, dv, dk]
    prev_pk: mlx.mlx_array, // [state_cap, prev_TL, hk, dk] f32
    prev_pv: mlx.mlx_array, // [state_cap, prev_TL, hv, dv] f32
    prev_pg: mlx.mlx_array, // [state_cap, prev_TL, hv, 2] f32
    prev_conv_in: mlx.mlx_array, // [state_cap, 3 + prev_TL, C] bf16/f16
    prev_path_lens: mlx.mlx_array, // [state_cap] i32
    conv_w: mlx.mlx_array,
    a_log: mlx.mlx_array,
    dt_bias: mlx.mlx_array,
    q_scale: mlx.mlx_array,
    k_scale: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    row_map: mlx.mlx_array, // [B] i32
    state_cap: c_int,
    eps: f32,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    batch: c_int,
    t_len: c_int,
    s: mlx.mlx_stream,
) !GdnVerifyTreeLazyI8Out {
    return gdnVerifyTreeBatchLazyCommitI8Impl(
        j_all, x_in, w_ab, prev_ssm_state,
        prev_pk, prev_pv, prev_pg, prev_conv_in, prev_path_lens,
        conv_w, a_log, dt_bias, q_scale, k_scale, norm_w,
        row_map, null, false, null, state_cap, eps, hk, hv, dk, dv, batch, t_len, s,
    );
}

/// Fused lazy-commit + fixed-stride `W<=4` depth-1 fork-tree GDN verify (`EPI_MODE == 11`, `LAZY_COMMIT == 1`, `FORK_TREE == 1`, `PATH_PACK == 1`).
/// `prev_path_packs [B] i32` carries packed accepted paths (`L | n0<<4 | n1<<6 | n2<<8 | n3<<10`); `lane_modes [B] i32` carries per-lane mode (`0=LINEAR, 1=FORK2, 2=FORK3`).
pub fn gdnVerifyTreeBatchLazyCommitI8Fork(
    j_all: mlx.mlx_array, // [1, B * T, qkv_stride] or [B * T, qkv_stride]
    x_in: mlx.mlx_array, // [1, B * T, K] or [B * T, K]
    w_ab: mlx.mlx_array, // [K, 2 * hv]
    prev_ssm_state: mlx.mlx_array, // [B, hv, dv, dk]
    prev_pk: mlx.mlx_array, // [B, prev_TL, hk, dk]
    prev_pv: mlx.mlx_array, // [B, prev_TL, hv, dv]
    prev_pg: mlx.mlx_array, // [B, prev_TL, hv, 2] f32
    prev_conv_in: mlx.mlx_array, // [B, 3 + prev_TL, C] bf16/f16
    prev_path_packs: mlx.mlx_array, // [B] i32
    conv_w: mlx.mlx_array,
    a_log: mlx.mlx_array,
    dt_bias: mlx.mlx_array,
    q_scale: mlx.mlx_array,
    k_scale: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    lane_modes: mlx.mlx_array, // [B] i32
    eps: f32,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    batch: c_int,
    t_len: c_int,
    s: mlx.mlx_stream,
) !GdnVerifyTreeLazyI8Out {
    return gdnVerifyTreeBatchLazyCommitI8Impl(
        j_all, x_in, w_ab, prev_ssm_state,
        prev_pk, prev_pv, prev_pg, prev_conv_in, prev_path_packs,
        conv_w, a_log, dt_bias, q_scale, k_scale, norm_w,
        null, lane_modes, false, null, batch, eps, hk, hv, dk, dv, batch, t_len, s,
    );
}

/// Sparse row-mapped fused lazy-commit + fixed-stride `W<=4` depth-1 fork-tree GDN verify (`EPI_MODE == 11`, `LAZY_COMMIT == 1`, `ROW_MAP == 1`, `FORK_TREE == 1`, `PATH_PACK == 1`).
pub fn gdnVerifyTreeBatchLazyCommitI8ForkRowMap(
    j_all: mlx.mlx_array, // [1, B * T, qkv_stride] or [B * T, qkv_stride]
    x_in: mlx.mlx_array, // [1, B * T, K] or [B * T, K]
    w_ab: mlx.mlx_array, // [K, 2 * hv]
    prev_ssm_state: mlx.mlx_array, // [state_cap, hv, dv, dk]
    prev_pk: mlx.mlx_array, // [state_cap, prev_TL, hk, dk]
    prev_pv: mlx.mlx_array, // [state_cap, prev_TL, hv, dv]
    prev_pg: mlx.mlx_array, // [state_cap, prev_TL, hv, 2] f32
    prev_conv_in: mlx.mlx_array, // [state_cap, 3 + prev_TL, C] bf16/f16
    prev_path_packs: mlx.mlx_array, // [state_cap] i32
    conv_w: mlx.mlx_array,
    a_log: mlx.mlx_array,
    dt_bias: mlx.mlx_array,
    q_scale: mlx.mlx_array,
    k_scale: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    row_map: mlx.mlx_array, // [B] i32
    lane_modes: mlx.mlx_array, // [B] i32
    state_cap: c_int,
    eps: f32,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    batch: c_int,
    t_len: c_int,
    s: mlx.mlx_stream,
) !GdnVerifyTreeLazyI8Out {
    return gdnVerifyTreeBatchLazyCommitI8Impl(
        j_all, x_in, w_ab, prev_ssm_state,
        prev_pk, prev_pv, prev_pg, prev_conv_in, prev_path_packs,
        conv_w, a_log, dt_bias, q_scale, k_scale, norm_w,
        row_map, lane_modes, false, null, state_cap, eps, hk, hv, dk, dv, batch, t_len, s,
    );
}

/// In-place persistent-SSM fused lazy-commit GDN verify (`EPI11_V2=1`, `INPLACE_STATE=1`).
/// Caller guarantees exclusive ownership of `prev_ssm_state` (BF16/F16) and passes prior round's `state_sync` as `prev_state_dep`.
pub fn gdnVerifyTreeBatchLazyCommitI8InPlace(
    j_all: mlx.mlx_array,
    x_in: mlx.mlx_array,
    w_ab: mlx.mlx_array,
    prev_ssm_state: mlx.mlx_array,
    prev_pk: mlx.mlx_array,
    prev_pv: mlx.mlx_array,
    prev_pg: mlx.mlx_array,
    prev_conv_in: mlx.mlx_array,
    prev_path_lens: mlx.mlx_array,
    conv_w: mlx.mlx_array,
    a_log: mlx.mlx_array,
    dt_bias: mlx.mlx_array,
    q_scale: mlx.mlx_array,
    k_scale: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    prev_state_dep: ?mlx.mlx_array,
    eps: f32,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    batch: c_int,
    t_len: c_int,
    s: mlx.mlx_stream,
) !GdnVerifyTreeLazyI8Out {
    return gdnVerifyTreeBatchLazyCommitI8Impl(
        j_all, x_in, w_ab, prev_ssm_state,
        prev_pk, prev_pv, prev_pg, prev_conv_in, prev_path_lens,
        conv_w, a_log, dt_bias, q_scale, k_scale, norm_w,
        null, null, true, prev_state_dep, batch, eps, hk, hv, dk, dv, batch, t_len, s,
    );
}

/// Sparse row-mapped in-place persistent-SSM fused lazy-commit GDN verify (`EPI11_V2=1`, `ROW_MAP=1`, `INPLACE_STATE=1`).
/// Caller guarantees exclusive ownership of `prev_ssm_state` and strictly injective `row_map[0..batch-1]`.
pub fn gdnVerifyTreeBatchLazyCommitI8RowMapInPlace(
    j_all: mlx.mlx_array,
    x_in: mlx.mlx_array,
    w_ab: mlx.mlx_array,
    prev_ssm_state: mlx.mlx_array,
    prev_pk: mlx.mlx_array,
    prev_pv: mlx.mlx_array,
    prev_pg: mlx.mlx_array,
    prev_conv_in: mlx.mlx_array,
    prev_path_lens: mlx.mlx_array,
    conv_w: mlx.mlx_array,
    a_log: mlx.mlx_array,
    dt_bias: mlx.mlx_array,
    q_scale: mlx.mlx_array,
    k_scale: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    row_map: mlx.mlx_array,
    prev_state_dep: ?mlx.mlx_array,
    state_cap: c_int,
    eps: f32,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    batch: c_int,
    t_len: c_int,
    s: mlx.mlx_stream,
) !GdnVerifyTreeLazyI8Out {
    return gdnVerifyTreeBatchLazyCommitI8Impl(
        j_all, x_in, w_ab, prev_ssm_state,
        prev_pk, prev_pv, prev_pg, prev_conv_in, prev_path_lens,
        conv_w, a_log, dt_bias, q_scale, k_scale, norm_w,
        row_map, null, true, prev_state_dep, state_cap, eps, hk, hv, dk, dv, batch, t_len, s,
    );
}

/// In-place persistent-SSM fused lazy-commit + fork-tree GDN verify (`EPI11_V2=1`, `FORK_TREE=1`, `INPLACE_STATE=1`).
pub fn gdnVerifyTreeBatchLazyCommitI8ForkInPlace(
    j_all: mlx.mlx_array,
    x_in: mlx.mlx_array,
    w_ab: mlx.mlx_array,
    prev_ssm_state: mlx.mlx_array,
    prev_pk: mlx.mlx_array,
    prev_pv: mlx.mlx_array,
    prev_pg: mlx.mlx_array,
    prev_conv_in: mlx.mlx_array,
    prev_path_packs: mlx.mlx_array,
    conv_w: mlx.mlx_array,
    a_log: mlx.mlx_array,
    dt_bias: mlx.mlx_array,
    q_scale: mlx.mlx_array,
    k_scale: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    lane_modes: mlx.mlx_array,
    prev_state_dep: ?mlx.mlx_array,
    eps: f32,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    batch: c_int,
    t_len: c_int,
    s: mlx.mlx_stream,
) !GdnVerifyTreeLazyI8Out {
    return gdnVerifyTreeBatchLazyCommitI8Impl(
        j_all, x_in, w_ab, prev_ssm_state,
        prev_pk, prev_pv, prev_pg, prev_conv_in, prev_path_packs,
        conv_w, a_log, dt_bias, q_scale, k_scale, norm_w,
        null, lane_modes, true, prev_state_dep, batch, eps, hk, hv, dk, dv, batch, t_len, s,
    );
}

/// Sparse row-mapped in-place persistent-SSM fused lazy-commit + fork-tree GDN verify (`EPI11_V2=1`, `ROW_MAP=1`, `FORK_TREE=1`, `INPLACE_STATE=1`).
/// Caller guarantees exclusive ownership of `prev_ssm_state` and strictly injective `row_map[0..batch-1]`.
pub fn gdnVerifyTreeBatchLazyCommitI8ForkRowMapInPlace(
    j_all: mlx.mlx_array,
    x_in: mlx.mlx_array,
    w_ab: mlx.mlx_array,
    prev_ssm_state: mlx.mlx_array,
    prev_pk: mlx.mlx_array,
    prev_pv: mlx.mlx_array,
    prev_pg: mlx.mlx_array,
    prev_conv_in: mlx.mlx_array,
    prev_path_packs: mlx.mlx_array,
    conv_w: mlx.mlx_array,
    a_log: mlx.mlx_array,
    dt_bias: mlx.mlx_array,
    q_scale: mlx.mlx_array,
    k_scale: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    row_map: mlx.mlx_array,
    lane_modes: mlx.mlx_array,
    prev_state_dep: ?mlx.mlx_array,
    state_cap: c_int,
    eps: f32,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    batch: c_int,
    t_len: c_int,
    s: mlx.mlx_stream,
) !GdnVerifyTreeLazyI8Out {
    return gdnVerifyTreeBatchLazyCommitI8Impl(
        j_all, x_in, w_ab, prev_ssm_state,
        prev_pk, prev_pv, prev_pg, prev_conv_in, prev_path_packs,
        conv_w, a_log, dt_bias, q_scale, k_scale, norm_w,
        row_map, lane_modes, true, prev_state_dep, state_cap, eps, hk, hv, dk, dv, batch, t_len, s,
    );
}

pub const SOLO_LAZY_MAX_TL: c_int = 16;

pub const GdnVerifyTreeSoloLazyOut = struct {
    x_rot: mlx.mlx_array, // [T, hv * dv] rot_dt (matches gdnVerifyTreeSingleDispatch 1:1)
    committed_state: mlx.mlx_array, // [1, hv, dv, dk] st_dt (zero-copy bindDepends on prev_ssm_state)
    k: mlx.mlx_array, // [1, 16, hk, dk] out_pt (fixed MAX_TL=16 capacity; rows 0..T-1 valid)
    v: mlx.mlx_array, // [1, 16, hv, dv] out_pt (fixed MAX_TL=16 capacity; rows 0..T-1 valid)
    gb: mlx.mlx_array, // [1, 16, hv, 2] f32 (fixed MAX_TL=16 capacity; rows 0..T-1 valid)
    conv_input: mlx.mlx_array, // [1, 19, C] dt (fixed 3+MAX_TL=19 capacity; rows 0..3+T-1 valid)
    state_sync: mlx.mlx_array = .{ .ctx = null }, // [1] u32 hazard token (pass as prev_state_dep next round)

    pub fn deinit(self: *GdnVerifyTreeSoloLazyOut) void {
        if (self.x_rot.ctx != null) _ = mlx.mlx_array_free(self.x_rot);
        if (self.committed_state.ctx != null) _ = mlx.mlx_array_free(self.committed_state);
        if (self.k.ctx != null) _ = mlx.mlx_array_free(self.k);
        if (self.v.ctx != null) _ = mlx.mlx_array_free(self.v);
        if (self.gb.ctx != null) _ = mlx.mlx_array_free(self.gb);
        if (self.conv_input.ctx != null) _ = mlx.mlx_array_free(self.conv_input);
        if (self.state_sync.ctx != null) _ = mlx.mlx_array_free(self.state_sync);
        self.* = .{
            .x_rot = .{ .ctx = null },
            .committed_state = .{ .ctx = null },
            .k = .{ .ctx = null },
            .v = .{ .ctx = null },
            .gb = .{ .ctx = null },
            .conv_input = .{ .ctx = null },
            .state_sync = .{ .ctx = null },
        };
    }
};

pub fn soloLazyFusedEnabled() bool {
    if (std.c.getenv("TNX_GDN_SOLO_LAZY_FUSED")) |raw| {
        const val = std.mem.span(raw);
        return std.mem.eql(u8, val, "1") or std.mem.eql(u8, val, "true");
    }
    return false;
}

/// Solo `B=1` fused lazy-commit in-place GDN verify (`EPI_MODE == 11`, `SOLO_LAZY == 1`, `EPI11_V2 == 1`,
/// `INPLACE_STATE == 1`, `FUSE_AB == 1`, `OUT_I8 == 0`):
/// reads `prev_ssm_state [1, hv, dv, dk]` (BF16/F16) ONCE, replays `prev_path[1..prev_path[0]]` in registers,
/// mutates `prev_ssm_state` in-place via 128-bit `uint4` stores when `prev_L > 0` (read-only when `prev_L == 0`),
/// derives the 3-row conv prefix from `prev_conv_in [1, 3 + prev_TL, C]`, runs linear or arbitrary branching tree
/// verify (`t_len in 1..16`, `is_linear = true/false`), emits 2D `x_rot [t_len, hv * dv]` matching
/// `gdnVerifyTreeSingleDispatch` 1:1, fixed-capacity (`MAX_TL = 16`) prework `(k, v, gb, conv_input)`,
/// and `[1] u32` `state_sync` fence token.
/// When `TNX_GDN_SOLO_LAZY_FUSED=1` (opt-in, default 0), launches `N_DV_BLK=1, TG_SG=16` with in-TG
/// RMSNorm+Gate+FWHT256 + `EPI11_V2` pair-lane `w_ab` scan in ONE single Metal dispatch (zero `gdnNormGateRot`).
pub fn gdnVerifyTreeSoloLazyInplace(
    j_all: mlx.mlx_array, // [1, T, qs] or [T, qs] bf16/f16 (qkv at 0..C, z at C..C+hv*dv)
    x_in: mlx.mlx_array, // [1, T, K] or [T, K] bf16/f16
    w_ab: mlx.mlx_array, // [K, 2 * hv] bf16/f16
    prev_ssm_state: mlx.mlx_array, // [1, hv, dv, dk] bf16/f16 (mutated in-place when prev_L > 0)
    prev_pk: mlx.mlx_array, // [1, prev_TL, hk, dk] f32 or dt (standard prev_TL = 16)
    prev_pv: mlx.mlx_array, // [1, prev_TL, hv, dv] f32 or dt
    prev_pg: mlx.mlx_array, // [1, prev_TL, hv, 2] f32
    prev_conv_in: mlx.mlx_array, // [1, 3 + prev_TL, C] dt
    prev_path: mlx.mlx_array, // [17] i32: prev_path[0] = prev_L (0..16), prev_path[1+pt] = node idx
    conv_w: mlx.mlx_array, // [C, 4, 1] or [C, 4] dt
    a_log: mlx.mlx_array, // [hv] dt
    dt_bias: mlx.mlx_array, // [hv] dt
    q_scale: mlx.mlx_array, // [1] or 0-d dt
    k_scale: mlx.mlx_array, // [1] or 0-d dt
    tree_table_opt: ?mlx.mlx_array, // [6 * T] i32 when is_linear == false; null allowed when is_linear == true
    norm_w: mlx.mlx_array, // [dv]
    prev_state_dep_opt: ?mlx.mlx_array, // optional [1] u32 prior round state_sync token for Metal RAW/WAW fence
    eps: f32,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    t_len: c_int,
    is_linear: bool,
    rot_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !GdnVerifyTreeSoloLazyOut {
    return gdnVerifyTreeSoloLazyInplaceMode(
        j_all,
        x_in,
        w_ab,
        prev_ssm_state,
        prev_pk,
        prev_pv,
        prev_pg,
        prev_conv_in,
        prev_path,
        conv_w,
        a_log,
        dt_bias,
        q_scale,
        k_scale,
        tree_table_opt,
        norm_w,
        prev_state_dep_opt,
        eps,
        hk,
        hv,
        dk,
        dv,
        t_len,
        is_linear,
        soloLazyFusedEnabled(),
        rot_dt,
        s,
    );
}

fn gdnVerifyTreeSoloLazyInplaceMode(
    j_all: mlx.mlx_array,
    x_in: mlx.mlx_array,
    w_ab: mlx.mlx_array,
    prev_ssm_state: mlx.mlx_array,
    prev_pk: mlx.mlx_array,
    prev_pv: mlx.mlx_array,
    prev_pg: mlx.mlx_array,
    prev_conv_in: mlx.mlx_array,
    prev_path: mlx.mlx_array,
    conv_w: mlx.mlx_array,
    a_log: mlx.mlx_array,
    dt_bias: mlx.mlx_array,
    q_scale: mlx.mlx_array,
    k_scale: mlx.mlx_array,
    tree_table_opt: ?mlx.mlx_array,
    norm_w: mlx.mlx_array,
    prev_state_dep_opt: ?mlx.mlx_array,
    eps: f32,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    t_len: c_int,
    is_linear: bool,
    is_fused: bool,
    rot_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !GdnVerifyTreeSoloLazyOut {
    if (!mlx.streamIsGpu(s)) return error.TurboNaxBadShape;
    if (t_len < 1 or t_len > SOLO_LAZY_MAX_TL) return error.TurboNaxBadShape;
    if (dk != 128 or dv != 128 or hk < 1 or hv < 2 or hv < hk or @rem(hv, hk) != 0 or @rem(hv, 2) != 0) return error.TurboNaxBadShape;
    const grp = @divExact(hv, hk);
    if (grp > 1 and @rem(grp, 2) != 0) return error.TurboNaxBadShape;

    const c_dim: c_int = 2 * hk * dk + hv * dv;
    const j_sh = mlx.getShape(j_all);
    const qs: c_int = if (j_sh.len == 2) blk_sj2: {
        if (j_sh[0] != t_len or j_sh[1] < c_dim + hv * dv) return error.TurboNaxBadShape;
        break :blk_sj2 j_sh[1];
    } else if (j_sh.len == 3) blk_sj3: {
        if (j_sh[0] != 1 or j_sh[1] != t_len or j_sh[2] < c_dim + hv * dv) return error.TurboNaxBadShape;
        break :blk_sj3 j_sh[2];
    } else return error.TurboNaxBadShape;

    if (@rem(c_dim, 4) != 0 or @rem(qs, 4) != 0) return error.TurboNaxBadShape;

    const w_sh = mlx.getShape(w_ab);
    if (w_sh.len != 2 or w_sh[0] < 1 or w_sh[1] != 2 * hv) return error.TurboNaxBadShape;
    const k_dim: c_int = w_sh[0];
    const x_sh = mlx.getShape(x_in);
    if (x_sh.len == 2) {
        if (x_sh[0] != t_len or x_sh[1] != k_dim) return error.TurboNaxBadShape;
    } else if (x_sh.len == 3) {
        if (x_sh[0] != 1 or x_sh[1] != t_len or x_sh[2] != k_dim) return error.TurboNaxBadShape;
    } else return error.TurboNaxBadShape;

    const ppk_sh = mlx.getShape(prev_pk);
    if (ppk_sh.len != 4 or ppk_sh[0] != 1 or ppk_sh[1] < 1 or ppk_sh[1] > SOLO_LAZY_MAX_TL or ppk_sh[2] != hk or ppk_sh[3] != dk) {
        return error.TurboNaxBadShape;
    }
    const prev_tl: c_int = ppk_sh[1];
    const ppv_sh = mlx.getShape(prev_pv);
    const ppg_sh = mlx.getShape(prev_pg);
    const pci_sh = mlx.getShape(prev_conv_in);
    const pp_sh = mlx.getShape(prev_path);
    const pst_sh = mlx.getShape(prev_ssm_state);
    if (ppv_sh.len != 4 or ppv_sh[0] != 1 or ppv_sh[1] != prev_tl or ppv_sh[2] != hv or ppv_sh[3] != dv) return error.TurboNaxBadShape;
    if (ppg_sh.len != 4 or ppg_sh[0] != 1 or ppg_sh[1] != prev_tl or ppg_sh[2] != hv or ppg_sh[3] != 2) return error.TurboNaxBadShape;
    if (pci_sh.len != 3 or pci_sh[0] != 1 or pci_sh[1] != 3 + prev_tl or pci_sh[2] != c_dim) return error.TurboNaxBadShape;
    if (pp_sh.len != 1 or pp_sh[0] != SOLO_LAZY_MAX_TL + 1) return error.TurboNaxBadShape;
    if (pst_sh.len != 4 or pst_sh[0] != 1 or pst_sh[1] != hv or pst_sh[2] != dv or pst_sh[3] != dk) return error.TurboNaxBadShape;

    if (!is_linear) {
        const tt = tree_table_opt orelse return error.TurboNaxBadShape;
        if (mlx.mlx_array_size(tt) != @as(usize, @intCast(6 * t_len))) return error.TurboNaxBadShape;
        if (mlx.mlx_array_dtype(tt) != .int32) return error.TurboNaxBadShape;
    }
    if (prev_state_dep_opt) |dep| {
        if (mlx.mlx_array_ndim(dep) < 1 or mlx.mlx_array_size(dep) < 1 or mlx.mlx_array_dtype(dep) != .uint32) return error.TurboNaxBadShape;
    }
    const cw_sh = mlx.getShape(conv_w);
    const cw_ok = (cw_sh.len == 2 and cw_sh[0] == c_dim and cw_sh[1] == 4) or
        (cw_sh.len == 3 and cw_sh[0] == c_dim and cw_sh[1] == 4 and cw_sh[2] == 1);
    if (!cw_ok) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(a_log) != @as(usize, @intCast(hv))) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(dt_bias) != @as(usize, @intCast(hv))) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(q_scale) != 1 or mlx.mlx_array_size(k_scale) != 1) return error.TurboNaxBadShape;
    const nw_sh = mlx.getShape(norm_w);
    if (nw_sh.len != 1 or nw_sh[0] != dv) return error.TurboNaxBadShape;

    const dt = mlx.mlx_array_dtype(j_all);
    if (dt != .bfloat16 and dt != .float16) return error.TurboNaxBadShape;
    for ([_]mlx.mlx_array{ x_in, w_ab, prev_conv_in, conv_w, a_log, dt_bias, q_scale, k_scale }) |arr| {
        if (mlx.mlx_array_dtype(arr) != dt) return error.TurboNaxBadShape;
    }
    const st_dt = mlx.mlx_array_dtype(prev_ssm_state);
    if (st_dt != .bfloat16 and st_dt != .float16) return error.TurboNaxBadShape;
    if (mlx.arrayStridesIfAvailable(prev_ssm_state)) |st_str| {
        const exp2: usize = @intCast(dk);
        const exp1: usize = @as(usize, @intCast(dv)) * exp2;
        if (st_str[3] != 1 or st_str[2] != exp2 or st_str[1] != exp1) {
            return error.TurboNaxBadShape;
        }
    }
    const prev_pt = mlx.mlx_array_dtype(prev_pk);
    if ((prev_pt != .float32 and prev_pt != dt) or mlx.mlx_array_dtype(prev_pv) != prev_pt or mlx.mlx_array_dtype(prev_pg) != .float32) {
        return error.TurboNaxBadShape;
    }
    if (mlx.mlx_array_dtype(prev_path) != .int32) return error.TurboNaxBadShape;
    const nw_dt = mlx.mlx_array_dtype(norm_w);
    if (!isValidFloatDt(nw_dt)) return error.TurboNaxBadShape;
    if (rot_dt != .bfloat16 and rot_dt != .float16 and rot_dt != .float32) return error.TurboNaxBadShape;
    const out_pt: mlx.mlx_dtype = if (gdnPreworkBf16Enabled()) dt else .float32;

    const tg_sg: c_int = 16;
    const n_dv_blk: c_int = if (is_fused) 1 else 4;
    const dv_slice: c_int = if (is_linear) 4 else 2;
    const eps_bits: u32 = @bitCast(eps);

    var qs_sq = mlx.mlx_array{ .ctx = null };
    defer if (qs_sq.ctx != null) {
        _ = mlx.mlx_array_free(qs_sq);
    };
    var ks_sq = mlx.mlx_array{ .ctx = null };
    defer if (ks_sq.ctx != null) {
        _ = mlx.mlx_array_free(ks_sq);
    };
    const qs_0d = if (mlx.mlx_array_ndim(q_scale) == 0) q_scale else blk_sqs: {
        qs_sq = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_squeeze(&qs_sq, q_scale, s));
        break :blk_sqs qs_sq;
    };
    const ks_0d = if (mlx.mlx_array_ndim(k_scale) == 0) k_scale else blk_sks: {
        ks_sq = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_squeeze(&ks_sq, k_scale, s));
        break :blk_sks ks_sq;
    };

    const parents_arr = if (is_linear) getDummyParentsArr() else tree_table_opt.?;
    const dep_arr = prev_state_dep_opt orelse getDummySyncU32Arr();

    const gt = gateDtype(dt, st_dt);
    const kern = if (is_fused) try getGdnVerifySoloLazyFusedInplaceKernel() else try getGdnVerifySoloLazyInplaceKernel();
    const key = GdnVerifySoloLazyCfgKey{
        .hk = hk,
        .hv = hv,
        .dk = dk,
        .dv = dv,
        .t_len = t_len,
        .qs = qs,
        .k_dim = k_dim,
        .is_linear = is_linear,
        .is_fused = is_fused,
        .eps_bits = if (is_fused) eps_bits else 0,
        .dt = dt,
        .st = st_dt,
        .nw_dt = if (is_fused) nw_dt else dt,
        .rot_dt = if (is_fused) rot_dt else dt,
        .prev_pt = prev_pt,
        .out_pt = out_pt,
        .tg_sg = tg_sg,
        .dv_slice = dv_slice,
        .n_dv_blk = n_dv_blk,
    };
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    const cfg = g_gdn_verify_solo_lazy_cfgs.get(key) orelse blk_scfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_epi_mu);
        }
        if (is_fused) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ t_len, hv * dv }, 2, rot_dt));
        } else {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ 1, t_len, hv, dv }, 4, dt));
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ 1, SOLO_LAZY_MAX_TL, hk, dk }, 4, out_pt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ 1, SOLO_LAZY_MAX_TL, hv, dv }, 4, out_pt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ 1, SOLO_LAZY_MAX_TL, hv, 2 }, 4, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ 1, 3 + SOLO_LAZY_MAX_TL, c_dim }, 3, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{1}, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32, tg_sg * @divExact(hv, 2), n_dv_blk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, tg_sg, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "StT", st_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "GT", gt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "PrevPT", prev_pt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OutPT", out_pt));
        if (is_fused) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "NT", nw_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "ROT_T", rot_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "Z_OFF", c_dim));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "Z_STRIDE", qs));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "EPS_BITS", @bitCast(eps_bits)));
        }
        inline for (.{
            .{ "HK", hk },
            .{ "HV", hv },
            .{ "DK", dk },
            .{ "DV", dv },
            .{ "C", c_dim },
            .{ "TL", t_len },
            .{ "QS", qs },
            .{ "LINEAR", @as(c_int, @intFromBool(is_linear)) },
            .{ "K", k_dim },
            .{ "TG_SG", tg_sg },
            .{ "DV_SLICE", dv_slice },
            .{ "N_DV_BLK", n_dv_blk },
        }) |kv| {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, kv[0], kv[1]));
        }
        try g_gdn_verify_solo_lazy_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_scfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_epi_mu);

    const ins_fused = [_]mlx.mlx_array{
        j_all, x_in, w_ab, prev_ssm_state,
        prev_pk, prev_pv, prev_pg, prev_conv_in, prev_path,
        conv_w, a_log, dt_bias, qs_0d, ks_0d, norm_w, parents_arr, dep_arr,
    };
    const ins_split = [_]mlx.mlx_array{
        j_all, x_in, w_ab, prev_ssm_state,
        prev_pk, prev_pv, prev_pg, prev_conv_in, prev_path,
        conv_w, a_log, dt_bias, qs_0d, ks_0d, parents_arr, dep_arr,
    };
    const ins_slice: []const mlx.mlx_array = if (is_fused) &ins_fused else &ins_split;
    const iv = mlx.mlx_vector_array_new_data(ins_slice.ptr, ins_slice.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));

    var out = GdnVerifyTreeSoloLazyOut{
        .x_rot = .{ .ctx = null },
        .committed_state = .{ .ctx = null },
        .k = mlx.mlx_array_new(),
        .v = mlx.mlx_array_new(),
        .gb = mlx.mlx_array_new(),
        .conv_input = mlx.mlx_array_new(),
        .state_sync = .{ .ctx = null },
    };
    errdefer out.deinit();
    if (is_fused) {
        out.x_rot = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&out.x_rot, ov, 0));
    } else {
        var y_out = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(y_out);
        try mlx.check(mlx.mlx_vector_array_get(&y_out, ov, 0));
        out.x_rot = try gdnNormGateRot(y_out, j_all, c_dim, qs, norm_w, eps, hv, dv, t_len, rot_dt, s);
    }
    try mlx.check(mlx.mlx_vector_array_get(&out.k, ov, 1));
    try mlx.check(mlx.mlx_vector_array_get(&out.v, ov, 2));
    try mlx.check(mlx.mlx_vector_array_get(&out.gb, ov, 3));
    try mlx.check(mlx.mlx_vector_array_get(&out.conv_input, ov, 4));
    var sync_arr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sync_arr);
    try mlx.check(mlx.mlx_vector_array_get(&sync_arr, ov, 5));
    out.committed_state = try bindDepends(prev_ssm_state, sync_arr);
    out.state_sync = sync_arr;
    return out;
}

pub const GdnVerifyTreeLazyI8Q8Out = struct {
    out_q: mlx.mlx_array, // [B * T, hv * dv] i8
    out_s: mlx.mlx_array, // [hv / 2, B * T] f32
    committed_q: mlx.mlx_array, // [state_cap, hv, dv, dk] i8
    committed_s: mlx.mlx_array, // [state_cap, hv, dv, 4] f16
    k: mlx.mlx_array, // [state_cap, T, hk, dk] f32
    v: mlx.mlx_array, // [state_cap, T, hv, dv] f32
    gb: mlx.mlx_array, // [state_cap, T, hv, 2] f32
    conv_input: mlx.mlx_array, // [state_cap, 3 + T, C] bf16/f16

    pub fn deinit(self: *GdnVerifyTreeLazyI8Q8Out) void {
        if (self.out_q.ctx != null) _ = mlx.mlx_array_free(self.out_q);
        if (self.out_s.ctx != null) _ = mlx.mlx_array_free(self.out_s);
        if (self.committed_q.ctx != null) _ = mlx.mlx_array_free(self.committed_q);
        if (self.committed_s.ctx != null) _ = mlx.mlx_array_free(self.committed_s);
        if (self.k.ctx != null) _ = mlx.mlx_array_free(self.k);
        if (self.v.ctx != null) _ = mlx.mlx_array_free(self.v);
        if (self.gb.ctx != null) _ = mlx.mlx_array_free(self.gb);
        if (self.conv_input.ctx != null) _ = mlx.mlx_array_free(self.conv_input);
        self.* = .{
            .out_q = .{ .ctx = null },
            .out_s = .{ .ctx = null },
            .committed_q = .{ .ctx = null },
            .committed_s = .{ .ctx = null },
            .k = .{ .ctx = null },
            .v = .{ .ctx = null },
            .gb = .{ .ctx = null },
            .conv_input = .{ .ctx = null },
        };
    }
};

fn gdnVerifyTreeBatchLazyCommitI8Q8Impl(
    j_all: mlx.mlx_array,
    x_in: mlx.mlx_array,
    w_ab: mlx.mlx_array,
    prev_ssm_state: mlx.mlx_array, // [cap, hv, dv, dk] (bf16/f16/f32 when prev_ssm_scale_opt == null; i8 when non-null)
    prev_ssm_scale_opt: ?mlx.mlx_array, // [cap, hv, dv, 4] f16 when in_is_q8 == true
    prev_pk: mlx.mlx_array,
    prev_pv: mlx.mlx_array,
    prev_pg: mlx.mlx_array,
    prev_conv_in: mlx.mlx_array,
    prev_path_lens: mlx.mlx_array,
    conv_w: mlx.mlx_array,
    a_log: mlx.mlx_array,
    dt_bias: mlx.mlx_array,
    q_scale: mlx.mlx_array,
    k_scale: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    row_map_opt: ?mlx.mlx_array,
    lane_modes_opt: ?mlx.mlx_array,
    state_cap: c_int,
    eps: f32,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    batch: c_int,
    t_len: c_int,
    s: mlx.mlx_stream,
) !GdnVerifyTreeLazyI8Q8Out {
    if (!mlx.streamIsGpu(s)) return error.TurboNaxBadShape;
    if (batch < 1 or batch > 256 or state_cap < batch or state_cap > 256 or t_len < 1 or t_len > 16) return error.TurboNaxBadShape;
    const use_row_map = row_map_opt != null;
    const use_fork_tree = lane_modes_opt != null;
    const in_is_q8 = prev_ssm_scale_opt != null;
    if (use_fork_tree and t_len > 4) return error.TurboNaxBadShape;
    if (!use_row_map and state_cap != batch) return error.TurboNaxBadShape;
    if (dk != 128 or dv != 128 or hk < 1 or hv < 2 or hv < hk or @rem(hv, hk) != 0 or @rem(hv, 2) != 0) return error.TurboNaxBadShape;
    const grp = @divExact(hv, hk);
    if (grp > 1 and @rem(grp, 2) != 0) return error.TurboNaxBadShape;

    const total_t: c_int = batch * t_len;
    const c_dim: c_int = 2 * hk * dk + hv * dv;
    const j_sh = mlx.getShape(j_all);
    const qs: c_int = if (j_sh.len == 2) blk_j2: {
        if (j_sh[0] != total_t or j_sh[1] < c_dim + hv * dv) return error.TurboNaxBadShape;
        break :blk_j2 j_sh[1];
    } else if (j_sh.len == 3) blk_j3: {
        if (j_sh[0] != 1 or j_sh[1] != total_t or j_sh[2] < c_dim + hv * dv) return error.TurboNaxBadShape;
        break :blk_j3 j_sh[2];
    } else return error.TurboNaxBadShape;

    if (@rem(c_dim, 4) != 0 or @rem(qs, 4) != 0) return error.TurboNaxBadShape;

    const w_sh = mlx.getShape(w_ab);
    if (w_sh.len != 2 or w_sh[0] < 1 or w_sh[1] != 2 * hv) return error.TurboNaxBadShape;
    const k_dim: c_int = w_sh[0];
    const x_sh = mlx.getShape(x_in);
    if (x_sh.len == 2) {
        if (x_sh[0] != total_t or x_sh[1] != k_dim) return error.TurboNaxBadShape;
    } else if (x_sh.len == 3) {
        if (x_sh[0] != 1 or x_sh[1] != total_t or x_sh[2] != k_dim) return error.TurboNaxBadShape;
    } else return error.TurboNaxBadShape;

    const ppk_sh = mlx.getShape(prev_pk);
    if (ppk_sh.len != 4 or ppk_sh[0] != state_cap or ppk_sh[1] < 1 or ppk_sh[1] > 16 or ppk_sh[2] != hk or ppk_sh[3] != dk) {
        return error.TurboNaxBadShape;
    }
    const prev_tl: c_int = ppk_sh[1];
    const ppv_sh = mlx.getShape(prev_pv);
    const ppg_sh = mlx.getShape(prev_pg);
    const pci_sh = mlx.getShape(prev_conv_in);
    const ppl_sh = mlx.getShape(prev_path_lens);
    const pst_sh = mlx.getShape(prev_ssm_state);
    if (ppv_sh.len != 4 or ppv_sh[0] != state_cap or ppv_sh[1] != prev_tl or ppv_sh[2] != hv or ppv_sh[3] != dv) return error.TurboNaxBadShape;
    if (ppg_sh.len != 4 or ppg_sh[0] != state_cap or ppg_sh[1] != prev_tl or ppg_sh[2] != hv or ppg_sh[3] != 2) return error.TurboNaxBadShape;
    if (pci_sh.len != 3 or pci_sh[0] != state_cap or pci_sh[1] != 3 + prev_tl or pci_sh[2] != c_dim) return error.TurboNaxBadShape;
    if (ppl_sh.len != 1 or ppl_sh[0] != state_cap) return error.TurboNaxBadShape;
    if (pst_sh.len != 4 or pst_sh[0] != state_cap or pst_sh[1] != hv or pst_sh[2] != dv or pst_sh[3] != dk) return error.TurboNaxBadShape;
    if (prev_ssm_scale_opt) |ps_arr| {
        const psc_sh = mlx.getShape(ps_arr);
        if (psc_sh.len != 4 or psc_sh[0] != state_cap or psc_sh[1] != hv or psc_sh[2] != dv or psc_sh[3] != 4 or mlx.mlx_array_dtype(ps_arr) != .float16) {
            return error.TurboNaxBadShape;
        }
    }
    if (row_map_opt) |rm| {
        const rm_sh = mlx.getShape(rm);
        if (rm_sh.len != 1 or rm_sh[0] != batch or mlx.mlx_array_dtype(rm) != .int32) return error.TurboNaxBadShape;
    }
    if (lane_modes_opt) |lm| {
        const lm_sh = mlx.getShape(lm);
        if (lm_sh.len != 1 or lm_sh[0] != batch or mlx.mlx_array_dtype(lm) != .int32) return error.TurboNaxBadShape;
    }
    if (mlx.mlx_array_size(conv_w) != @as(usize, @intCast(4 * c_dim))) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(a_log) != @as(usize, @intCast(hv))) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(dt_bias) != @as(usize, @intCast(hv))) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(q_scale) != 1 or mlx.mlx_array_size(k_scale) != 1) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(norm_w) != @as(usize, @intCast(dv))) return error.TurboNaxBadShape;

    const dt = mlx.mlx_array_dtype(j_all);
    if (dt != .bfloat16 and dt != .float16) return error.TurboNaxBadShape;
    for ([_]mlx.mlx_array{ x_in, w_ab, prev_conv_in, conv_w, a_log, dt_bias, q_scale, k_scale }) |arr| {
        if (mlx.mlx_array_dtype(arr) != dt) return error.TurboNaxBadShape;
    }
    const st_dt = mlx.mlx_array_dtype(prev_ssm_state);
    if (in_is_q8) {
        if (st_dt != .int8) return error.TurboNaxBadShape;
    } else {
        if (st_dt != .bfloat16 and st_dt != .float16 and st_dt != .float32) return error.TurboNaxBadShape;
    }
    const prev_pt = mlx.mlx_array_dtype(prev_pk);
    if ((prev_pt != .float32 and prev_pt != dt) or mlx.mlx_array_dtype(prev_pv) != prev_pt or mlx.mlx_array_dtype(prev_pg) != .float32) {
        return error.TurboNaxBadShape;
    }
    if (mlx.mlx_array_dtype(prev_path_lens) != .int32) return error.TurboNaxBadShape;
    const nw_dt = mlx.mlx_array_dtype(norm_w);
    if (!isValidFloatDt(nw_dt)) return error.TurboNaxBadShape;
    const out_pt: mlx.mlx_dtype = if (gdnPreworkBf16Enabled()) dt else .float32;
    const tg256_slice = gdnLazyTg256Slice();
    const tg_sg: c_int = if (tg256_slice != 0) 8 else 32;
    const dv_slice: c_int = if (tg256_slice != 0) tg256_slice else 8;

    var qs_sq = mlx.mlx_array{ .ctx = null };
    defer if (qs_sq.ctx != null) {
        _ = mlx.mlx_array_free(qs_sq);
    };
    var ks_sq = mlx.mlx_array{ .ctx = null };
    defer if (ks_sq.ctx != null) {
        _ = mlx.mlx_array_free(ks_sq);
    };
    const qs_0d = if (mlx.mlx_array_ndim(q_scale) == 0) q_scale else blk_qs: {
        qs_sq = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_squeeze(&qs_sq, q_scale, s));
        break :blk_qs qs_sq;
    };
    const ks_0d = if (mlx.mlx_array_ndim(k_scale) == 0) k_scale else blk_ks: {
        ks_sq = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_squeeze(&ks_sq, k_scale, s));
        break :blk_ks ks_sq;
    };

    const gt = gateDtype(dt, .float32);
    const kern = try getGdnVerifyLazyI8Q8Kernel(in_is_q8, use_row_map, use_fork_tree);
    const eps_bits: u32 = @bitCast(eps);
    const key = GdnVerifyLazyI8Q8CfgKey{
        .hk = hk,
        .hv = hv,
        .dk = dk,
        .dv = dv,
        .batch = batch,
        .state_cap = state_cap,
        .t_len = t_len,
        .qs = qs,
        .k_dim = k_dim,
        .eps_bits = eps_bits,
        .in_is_q8 = in_is_q8,
        .use_row_map = use_row_map,
        .use_fork_tree = use_fork_tree,
        .dt = dt,
        .st = st_dt,
        .nw_dt = nw_dt,
        .prev_pt = prev_pt,
        .out_pt = out_pt,
        .tg_sg = tg_sg,
        .dv_slice = dv_slice,
    };
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    const cfg = g_gdn_verify_lazy_i8_q8_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_epi_mu);
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ total_t, hv * dv }, 2, .int8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ @divExact(hv, 2), total_t }, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ state_cap, t_len, hk, dk }, 4, out_pt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ state_cap, t_len, hv, dv }, 4, out_pt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ state_cap, t_len, hv, 2 }, 4, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ state_cap, 3 + t_len, c_dim }, 3, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ state_cap, hv, dv, dk }, 4, .int8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ state_cap, hv, dv, 4 }, 4, .float16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32, tg_sg * @divExact(hv, 2), batch));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, tg_sg, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
        if (!in_is_q8) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "StT", st_dt));
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "GT", gt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "NT", nw_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "PrevPT", prev_pt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OutPT", out_pt));
        inline for (.{
            .{ "HK", hk },
            .{ "HV", hv },
            .{ "DK", dk },
            .{ "DV", dv },
            .{ "C", c_dim },
            .{ "TL", t_len },
            .{ "QS", qs },
            .{ "LINEAR", @as(c_int, 1) },
            .{ "Z_OFF", c_dim },
            .{ "Z_STRIDE", qs },
            .{ "EPS_BITS", @as(c_int, @bitCast(eps_bits)) },
            .{ "K", k_dim },
            .{ "TG_SG", tg_sg },
            .{ "DV_SLICE", dv_slice },
        }) |kv| {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, kv[0], kv[1]));
        }
        try g_gdn_verify_lazy_i8_q8_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_epi_mu);

    var ins_buf: [18]mlx.mlx_array = undefined;
    var n_ins: usize = 0;
    ins_buf[n_ins] = j_all; n_ins += 1;
    ins_buf[n_ins] = x_in; n_ins += 1;
    ins_buf[n_ins] = w_ab; n_ins += 1;
    ins_buf[n_ins] = prev_ssm_state; n_ins += 1;
    if (prev_ssm_scale_opt) |ps_arr| {
        ins_buf[n_ins] = ps_arr; n_ins += 1;
    }
    ins_buf[n_ins] = prev_pk; n_ins += 1;
    ins_buf[n_ins] = prev_pv; n_ins += 1;
    ins_buf[n_ins] = prev_pg; n_ins += 1;
    ins_buf[n_ins] = prev_conv_in; n_ins += 1;
    ins_buf[n_ins] = prev_path_lens; n_ins += 1;
    ins_buf[n_ins] = conv_w; n_ins += 1;
    ins_buf[n_ins] = a_log; n_ins += 1;
    ins_buf[n_ins] = dt_bias; n_ins += 1;
    ins_buf[n_ins] = qs_0d; n_ins += 1;
    ins_buf[n_ins] = ks_0d; n_ins += 1;
    ins_buf[n_ins] = norm_w; n_ins += 1;
    if (row_map_opt) |rm| {
        ins_buf[n_ins] = rm; n_ins += 1;
    }
    if (lane_modes_opt) |lm| {
        ins_buf[n_ins] = lm; n_ins += 1;
    }
    const iv = mlx.mlx_vector_array_new_data(&ins_buf, n_ins);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));

    var out = GdnVerifyTreeLazyI8Q8Out{
        .out_q = mlx.mlx_array_new(),
        .out_s = mlx.mlx_array_new(),
        .committed_q = mlx.mlx_array_new(),
        .committed_s = mlx.mlx_array_new(),
        .k = mlx.mlx_array_new(),
        .v = mlx.mlx_array_new(),
        .gb = mlx.mlx_array_new(),
        .conv_input = mlx.mlx_array_new(),
    };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.out_q, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.out_s, ov, 1));
    try mlx.check(mlx.mlx_vector_array_get(&out.k, ov, 2));
    try mlx.check(mlx.mlx_vector_array_get(&out.v, ov, 3));
    try mlx.check(mlx.mlx_vector_array_get(&out.gb, ov, 4));
    try mlx.check(mlx.mlx_vector_array_get(&out.conv_input, ov, 5));
    try mlx.check(mlx.mlx_vector_array_get(&out.committed_q, ov, 6));
    try mlx.check(mlx.mlx_vector_array_get(&out.committed_s, ov, 7));
    return out;
}

/// Opt-in INT8 SSM state fused lazy-commit + linear verify (`EPI_MODE == 11`, `OUT_Q8 == 1`, dense `ROW_MAP == 0`).
/// Supports both transitions:
///   - Group entry (`prev_ssm_scale_opt == null`): reads BF16/FP16/FP32 `prev_ssm_state`, runs `prev_L` replay + `TL` verify in FP32, writes Q8 `(committed_q [B, hv, 128, 128] i8, committed_s [B, hv, 128, 4] f16)`.
///   - Steady state (`prev_ssm_scale_opt != null`): reads Q8 `(prev_ssm_state i8, prev_ssm_scale f16)`, runs `prev_L` replay + `TL` verify in FP32, writes Q8 `(committed_q, committed_s)`.
pub fn gdnVerifyTreeBatchLazyCommitI8Q8(
    j_all: mlx.mlx_array,
    x_in: mlx.mlx_array,
    w_ab: mlx.mlx_array,
    prev_ssm_state: mlx.mlx_array,
    prev_ssm_scale_opt: ?mlx.mlx_array,
    prev_pk: mlx.mlx_array,
    prev_pv: mlx.mlx_array,
    prev_pg: mlx.mlx_array,
    prev_conv_in: mlx.mlx_array,
    prev_path_lens: mlx.mlx_array,
    conv_w: mlx.mlx_array,
    a_log: mlx.mlx_array,
    dt_bias: mlx.mlx_array,
    q_scale: mlx.mlx_array,
    k_scale: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    eps: f32,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    batch: c_int,
    t_len: c_int,
    s: mlx.mlx_stream,
) !GdnVerifyTreeLazyI8Q8Out {
    return gdnVerifyTreeBatchLazyCommitI8Q8Impl(
        j_all, x_in, w_ab, prev_ssm_state, prev_ssm_scale_opt,
        prev_pk, prev_pv, prev_pg, prev_conv_in, prev_path_lens,
        conv_w, a_log, dt_bias, q_scale, k_scale, norm_w,
        null, null, batch, eps, hk, hv, dk, dv, batch, t_len, s,
    );
}

/// Opt-in INT8 SSM state sparse row-mapped fused lazy-commit + linear verify (`EPI_MODE == 11`, `OUT_Q8 == 1`, `ROW_MAP == 1`).
/// Supports both group entry (`prev_ssm_scale_opt == null`, BF16/FP16/FP32 -> Q8) and steady state (`prev_ssm_scale_opt != null`, Q8 -> Q8)
/// over sparse `[state_cap, ...]` persistent state indexed by `row_map [B] i32`.
pub fn gdnVerifyTreeBatchLazyCommitI8Q8RowMap(
    j_all: mlx.mlx_array,
    x_in: mlx.mlx_array,
    w_ab: mlx.mlx_array,
    prev_ssm_state: mlx.mlx_array,
    prev_ssm_scale_opt: ?mlx.mlx_array,
    prev_pk: mlx.mlx_array,
    prev_pv: mlx.mlx_array,
    prev_pg: mlx.mlx_array,
    prev_conv_in: mlx.mlx_array,
    prev_path_lens: mlx.mlx_array,
    conv_w: mlx.mlx_array,
    a_log: mlx.mlx_array,
    dt_bias: mlx.mlx_array,
    q_scale: mlx.mlx_array,
    k_scale: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    row_map: mlx.mlx_array,
    state_cap: c_int,
    eps: f32,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    batch: c_int,
    t_len: c_int,
    s: mlx.mlx_stream,
) !GdnVerifyTreeLazyI8Q8Out {
    return gdnVerifyTreeBatchLazyCommitI8Q8Impl(
        j_all, x_in, w_ab, prev_ssm_state, prev_ssm_scale_opt,
        prev_pk, prev_pv, prev_pg, prev_conv_in, prev_path_lens,
        conv_w, a_log, dt_bias, q_scale, k_scale, norm_w,
        row_map, null, state_cap, eps, hk, hv, dk, dv, batch, t_len, s,
    );
}

/// Opt-in INT8 SSM state fused lazy-commit + fixed-stride `W<=4` depth-1 fork-tree verify (`EPI_MODE == 11`, `OUT_Q8 == 1`, `FORK_TREE == 1`, `PATH_PACK == 1`).
pub fn gdnVerifyTreeBatchLazyCommitI8Q8Fork(
    j_all: mlx.mlx_array,
    x_in: mlx.mlx_array,
    w_ab: mlx.mlx_array,
    prev_ssm_state: mlx.mlx_array,
    prev_ssm_scale_opt: ?mlx.mlx_array,
    prev_pk: mlx.mlx_array,
    prev_pv: mlx.mlx_array,
    prev_pg: mlx.mlx_array,
    prev_conv_in: mlx.mlx_array,
    prev_path_packs: mlx.mlx_array,
    conv_w: mlx.mlx_array,
    a_log: mlx.mlx_array,
    dt_bias: mlx.mlx_array,
    q_scale: mlx.mlx_array,
    k_scale: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    lane_modes: mlx.mlx_array,
    eps: f32,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    batch: c_int,
    t_len: c_int,
    s: mlx.mlx_stream,
) !GdnVerifyTreeLazyI8Q8Out {
    return gdnVerifyTreeBatchLazyCommitI8Q8Impl(
        j_all, x_in, w_ab, prev_ssm_state, prev_ssm_scale_opt,
        prev_pk, prev_pv, prev_pg, prev_conv_in, prev_path_packs,
        conv_w, a_log, dt_bias, q_scale, k_scale, norm_w,
        null, lane_modes, batch, eps, hk, hv, dk, dv, batch, t_len, s,
    );
}

/// Opt-in INT8 SSM state sparse row-mapped fused lazy-commit + fixed-stride `W<=4` depth-1 fork-tree verify (`EPI_MODE == 11`, `OUT_Q8 == 1`, `ROW_MAP == 1`, `FORK_TREE == 1`, `PATH_PACK == 1`).
pub fn gdnVerifyTreeBatchLazyCommitI8Q8ForkRowMap(
    j_all: mlx.mlx_array,
    x_in: mlx.mlx_array,
    w_ab: mlx.mlx_array,
    prev_ssm_state: mlx.mlx_array,
    prev_ssm_scale_opt: ?mlx.mlx_array,
    prev_pk: mlx.mlx_array,
    prev_pv: mlx.mlx_array,
    prev_pg: mlx.mlx_array,
    prev_conv_in: mlx.mlx_array,
    prev_path_packs: mlx.mlx_array,
    conv_w: mlx.mlx_array,
    a_log: mlx.mlx_array,
    dt_bias: mlx.mlx_array,
    q_scale: mlx.mlx_array,
    k_scale: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    row_map: mlx.mlx_array,
    lane_modes: mlx.mlx_array,
    state_cap: c_int,
    eps: f32,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    batch: c_int,
    t_len: c_int,
    s: mlx.mlx_stream,
) !GdnVerifyTreeLazyI8Q8Out {
    return gdnVerifyTreeBatchLazyCommitI8Q8Impl(
        j_all, x_in, w_ab, prev_ssm_state, prev_ssm_scale_opt,
        prev_pk, prev_pv, prev_pg, prev_conv_in, prev_path_packs,
        conv_w, a_log, dt_bias, q_scale, k_scale, norm_w,
        row_map, lane_modes, state_cap, eps, hk, hv, dk, dv, batch, t_len, s,
    );
}

/// Single-dispatch GDN verify with precomputed `a_in, b_in` (`FUSE_AB == 0`).
pub fn gdnVerifyTreeStridedSingleDispatch(
    j_all: mlx.mlx_array,
    a_in: mlx.mlx_array,
    b_in: mlx.mlx_array,
    ab_stride: c_int,
    a_off: c_int,
    b_off: c_int,
    conv_state: mlx.mlx_array,
    ssm_state: mlx.mlx_array,
    conv_w: mlx.mlx_array,
    a_log: mlx.mlx_array,
    dt_bias: mlx.mlx_array,
    q_scale: mlx.mlx_array,
    k_scale: mlx.mlx_array,
    tree_table: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    eps: f32,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    t_len: c_int,
    is_linear: bool,
    rot_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !GdnVerifyTreeRotOut {
    const c_dim: c_int = 2 * hk * dk + hv * dv;
    const j_sh = mlx.getShape(j_all);
    const qs: c_int = if (j_sh.len == 2) j_sh[1] else if (j_sh.len == 3) j_sh[2] else return error.TurboNaxBadShape;
    const raw = try gdnVerifySingleDispatchImpl(
        j_all,
        .{ .arrays = .{ .a_in = a_in, .b_in = b_in, .ab_stride = ab_stride, .a_off = a_off, .b_off = b_off } },
        conv_state,
        ssm_state,
        conv_w,
        a_log,
        dt_bias,
        q_scale,
        k_scale,
        if (is_linear) null else tree_table,
        j_all,
        c_dim,
        qs,
        norm_w,
        eps,
        hk,
        hv,
        dk,
        dv,
        1,
        t_len,
        is_linear,
        0,
        false,
        rot_dt,
        s,
    );
    return .{
        .x_rot = raw.x_rot,
        .k = raw.a1,
        .v = raw.a2,
        .gb = raw.a3,
        .conv_input = raw.a4,
    };
}

/// Single-dispatch linear GDN decode (`M = 1..16`, `EPI_MODE == 11, STATE_OUT == 1, LINEAR == 1`):
/// produces `x_rot [T, hv*dv]`, `conv_state [1, 3, C]`, and `ssm_state [1, hv, dv, dk]`.
pub fn gdnDecodeSingleDispatch(
    pre_qkv: mlx.mlx_array,
    a_in: mlx.mlx_array,
    b_in: mlx.mlx_array,
    ab_stride: c_int,
    a_off: c_int,
    b_off: c_int,
    z_buf: mlx.mlx_array,
    z_off: c_int,
    z_stride: c_int,
    conv_state: mlx.mlx_array,
    ssm_state: mlx.mlx_array,
    conv_w: mlx.mlx_array,
    a_log: mlx.mlx_array,
    dt_bias: mlx.mlx_array,
    q_scale: mlx.mlx_array,
    k_scale: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    eps: f32,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    t_len: c_int,
    rot_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !GdnDecodeSingleOut {
    const raw = try gdnVerifySingleDispatchImpl(
        pre_qkv,
        .{ .arrays = .{ .a_in = a_in, .b_in = b_in, .ab_stride = ab_stride, .a_off = a_off, .b_off = b_off } },
        conv_state,
        ssm_state,
        conv_w,
        a_log,
        dt_bias,
        q_scale,
        k_scale,
        null,
        z_buf,
        z_off,
        z_stride,
        norm_w,
        eps,
        hk,
        hv,
        dk,
        dv,
        1,
        t_len,
        true,
        1,
        false,
        rot_dt,
        s,
    );
    return .{
        .x_rot = raw.x_rot,
        .conv_state = raw.a1,
        .ssm_state = raw.a2,
    };
}

/// Batched single-dispatch linear GDN decode (`batch = 1..16`, `EPI_MODE == 11, STATE_OUT == 1, LINEAR == 1`):
/// runs all `batch` lanes in one Metal dispatch across grid.z, returning `{ x_rot, conv_out, state_out }`
/// without allocating or writing the 4 unused verify-replay tensors `(k, v, gb, conv_input)`.
pub fn gdnDecodeBatchSingleDispatch(
    j_all: mlx.mlx_array, // [1, B * T, qkv_stride] or [B * T, qkv_stride]
    x_in: mlx.mlx_array, // [1, B * T, K] or [B * T, K]
    w_ab: mlx.mlx_array, // [K, 2 * hv]
    conv_state: mlx.mlx_array, // [B, 3, C]
    ssm_state: mlx.mlx_array, // [B, hv, dv, dk]
    conv_w: mlx.mlx_array,
    a_log: mlx.mlx_array,
    dt_bias: mlx.mlx_array,
    q_scale: mlx.mlx_array,
    k_scale: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    eps: f32,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    batch: c_int,
    t_len: c_int,
    rot_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !GdnDecodeBatchSingleOut {
    const w_sh = mlx.getShape(w_ab);
    if (w_sh.len != 2) return error.TurboNaxBadShape;
    const c_dim: c_int = 2 * hk * dk + hv * dv;
    const j_sh = mlx.getShape(j_all);
    const qs: c_int = if (j_sh.len == 2) j_sh[1] else if (j_sh.len == 3) j_sh[2] else return error.TurboNaxBadShape;
    const raw = try gdnVerifySingleDispatchImpl(
        j_all,
        .{ .fused = .{ .x_in = x_in, .w_ab = w_ab, .k_dim = w_sh[0] } },
        conv_state,
        ssm_state,
        conv_w,
        a_log,
        dt_bias,
        q_scale,
        k_scale,
        null,
        j_all,
        c_dim,
        qs,
        norm_w,
        eps,
        hk,
        hv,
        dk,
        dv,
        batch,
        t_len,
        true,
        1,
        false,
        rot_dt,
        s,
    );
    return .{
        .x_rot = raw.x_rot,
        .conv_out = raw.a1,
        .state_out = raw.a2,
    };
}

pub const AttnPrepOut = struct {
    q_rope: mlx.mlx_array, // [1, hq, seq, 256]
    k_rope: mlx.mlx_array, // [1, hk, seq, 256]
    v_t: mlx.mlx_array, // [1, hk, seq, 256]
    k_raw: mlx.mlx_array = .{ .ctx = null }, // [1, seq, idx_hd] when with_kraw
    q_idx: mlx.mlx_array = .{ .ctx = null }, // [1, n_idx, seq, idx_hd] when with_idx_q

    pub fn deinit(self: *AttnPrepOut) void {
        if (self.q_rope.ctx != null) _ = mlx.mlx_array_free(self.q_rope);
        if (self.k_rope.ctx != null) _ = mlx.mlx_array_free(self.k_rope);
        if (self.v_t.ctx != null) _ = mlx.mlx_array_free(self.v_t);
        if (self.k_raw.ctx != null) _ = mlx.mlx_array_free(self.k_raw);
        if (self.q_idx.ctx != null) _ = mlx.mlx_array_free(self.q_idx);
        self.* = .{
            .q_rope = .{ .ctx = null },
            .k_rope = .{ .ctx = null },
            .v_t = .{ .ctx = null },
            .k_raw = .{ .ctx = null },
            .q_idx = .{ .ctx = null },
        };
    }
};

fn attnPrepFromJoinedImpl(
    j_all: mlx.mlx_array,
    q_norm_w: mlx.mlx_array,
    k_norm_w: mlx.mlx_array,
    idx_q_norm_opt: ?mlx.mlx_array,
    angles: mlx.mlx_array,
    hq: c_int,
    hk: c_int,
    seq: c_int,
    rd: c_int,
    n_idx: c_int,
    idx_hd: c_int,
    with_kraw: bool,
    eps: f32,
    st: mlx.mlx_stream,
) !AttnPrepOut {
    const with_idx_q = idx_q_norm_opt != null;
    if (!mlx.streamIsGpu(st)) return error.TurboNaxBadShape;
    if (seq < 1 or seq > 1024 or hq < 1 or hk < 1) return error.TurboNaxBadShape;
    if (rd != 32 and rd != 64 and rd != 128 and rd != 256) return error.TurboNaxBadShape;
    if (with_kraw and (n_idx < 0 or idx_hd < 1)) return error.TurboNaxBadShape;
    if (with_idx_q and (n_idx < 1 or idx_hd != 128 or rd > idx_hd)) return error.TurboNaxBadShape;

    const dt = mlx.mlx_array_dtype(j_all);
    const qt = mlx.mlx_array_dtype(q_norm_w);
    const kt = mlx.mlx_array_dtype(k_norm_w);
    if (dt != .bfloat16 and dt != .float16) return error.TurboNaxBadShape;
    if (!isValidFloatDt(qt) or !isValidFloatDt(kt)) return error.TurboNaxBadShape;
    const iq_dt: mlx.mlx_dtype = if (idx_q_norm_opt) |iq_w| blk_iq: {
        const d = mlx.mlx_array_dtype(iq_w);
        if (!isValidFloatDt(d)) return error.TurboNaxBadShape;
        if (mlx.mlx_array_size(iq_w) != 128) return error.TurboNaxBadShape;
        break :blk_iq d;
    } else .bfloat16;
    if (mlx.mlx_array_dtype(angles) != .float32) return error.TurboNaxBadShape;

    const j_sh = mlx.getShape(j_all);
    const q_w = hq * 512;
    const k_w = hk * 256;
    const v_off = q_w + k_w;
    const idxq_off = q_w + 2 * k_w;
    const kraw_off = idxq_off + n_idx * idx_hd;
    const min_w = if (with_kraw) kraw_off + idx_hd else if (with_idx_q) idxq_off + n_idx * idx_hd else v_off + k_w;
    const j_stride: c_int = if (j_sh.len == 2) blk_j2: {
        if (j_sh[0] != seq or j_sh[1] < min_w) return error.TurboNaxBadShape;
        break :blk_j2 j_sh[1];
    } else if (j_sh.len == 3) blk_j3: {
        if (j_sh[0] != 1 or j_sh[1] != seq or j_sh[2] < min_w) return error.TurboNaxBadShape;
        break :blk_j3 j_sh[2];
    } else return error.TurboNaxBadShape;

    if (mlx.mlx_array_size(q_norm_w) != 256 or mlx.mlx_array_size(k_norm_w) != 256) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(angles) < @as(usize, @intCast(seq * rd))) return error.TurboNaxBadShape;

    const kern = try getAttnPrepKernel(with_kraw, with_idx_q);
    const eps_bits: u32 = @bitCast(eps);
    const key = AttnPrepCfgKey{
        .hq = hq,
        .hk = hk,
        .seq = seq,
        .rd = rd,
        .j_stride = j_stride,
        .n_idx = if (with_kraw or with_idx_q) n_idx else 0,
        .idx_hd = if (with_kraw or with_idx_q) idx_hd else 0,
        .with_kraw = with_kraw,
        .with_idx_q = with_idx_q,
        .eps_bits = eps_bits,
        .dt = dt,
        .qt = qt,
        .kt = kt,
        .iq_dt = iq_dt,
    };
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    const cfg = g_attn_prep_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_epi_mu);
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ 1, hq, seq, 256 }, 4, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ 1, hk, seq, 256 }, 4, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ 1, hk, seq, 256 }, 4, dt));
        if (with_kraw) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ 1, seq, idx_hd }, 3, dt));
        }
        if (with_idx_q) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ 1, n_idx, seq, idx_hd }, 4, dt));
        }
        const extra_rows = (@as(c_int, if (with_kraw) 1 else 0) + @as(c_int, if (with_idx_q) n_idx else 0));
        const total_rows = (hq + 2 * hk + extra_rows) * seq;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, total_rows * 64, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 64, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "QT", qt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "KT", kt));
        if (with_idx_q) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "IQT", iq_dt));
        }
        inline for (.{
            .{ "HQ", hq },
            .{ "HK", hk },
            .{ "RD", rd },
            .{ "J_STRIDE", j_stride },
            .{ "V_OFF", v_off },
            .{ "KRAW_OFF", kraw_off },
            .{ "IDX_HD", if (with_kraw or with_idx_q) idx_hd else @as(c_int, 128) },
            .{ "EPS_BITS", @as(c_int, @bitCast(eps_bits)) },
        }) |kv| {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, kv[0], kv[1]));
        }
        if (with_idx_q) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IDXQ_OFF", idxq_off));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N_IDX", n_idx));
        }
        try g_attn_prep_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_epi_mu);

    const ins_std = [_]mlx.mlx_array{ j_all, q_norm_w, k_norm_w, angles };
    const ins_idx = [_]mlx.mlx_array{ j_all, q_norm_w, k_norm_w, angles, idx_q_norm_opt orelse j_all };
    const ins_slice: []const mlx.mlx_array = if (with_idx_q) &ins_idx else &ins_std;
    const iv = mlx.mlx_vector_array_new_data(ins_slice.ptr, ins_slice.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));

    var out: AttnPrepOut = .{
        .q_rope = mlx.mlx_array_new(),
        .k_rope = mlx.mlx_array_new(),
        .v_t = mlx.mlx_array_new(),
        .k_raw = .{ .ctx = null },
        .q_idx = .{ .ctx = null },
    };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.q_rope, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.k_rope, ov, 1));
    try mlx.check(mlx.mlx_vector_array_get(&out.v_t, ov, 2));
    var next_out: usize = 3;
    if (with_kraw) {
        out.k_raw = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&out.k_raw, ov, next_out));
        next_out += 1;
    }
    if (with_idx_q) {
        out.q_idx = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&out.q_idx, ov, next_out));
    }
    return out;
}

fn gdnCommitBatchImpl(
    state_init: mlx.mlx_array, // [cap, HV, 128, 128] (state_root when mode==0, state_in when mode==1/2/3)
    state_final_opt: ?mlx.mlx_array, // [cap, HV, 128, 128] (null when mode==2/3)
    pk: mlx.mlx_array, // [cap, TL, HK, 128] f32
    pv: mlx.mlx_array, // [cap, TL, HV, 128] f32
    pg: mlx.mlx_array, // [cap, TL, HV, 2] f32
    conv_in: mlx.mlx_array, // [cap, 3 + TL, C] bf16/f16
    path_lens: mlx.mlx_array, // [cap] i32
    row_map_opt: ?mlx.mlx_array, // [out_B] i32 when mode==3
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    mode: u8,
    s: mlx.mlx_stream,
) !GdnCommitBatchOut {
    if (!mlx.streamIsGpu(s)) return error.TurboNaxBadShape;
    if (mode > 3 and mode != 6 and mode != 7) return error.TurboNaxBadShape;
    const is_row_map = (mode == 3 or mode == 7);
    if (is_row_map != (row_map_opt != null)) return error.TurboNaxBadShape;
    const has_state_final = (mode < 2);
    if (dk != 128 or dv != 128 or hv < 2 or @rem(hv, 2) != 0 or hk < 1 or @rem(hv, hk) != 0) return error.TurboNaxBadShape;
    const dt = mlx.mlx_array_dtype(conv_in);
    const st_dt = mlx.mlx_array_dtype(state_init);
    if (dt != .bfloat16 and dt != .float16) return error.TurboNaxBadShape;
    if (st_dt != .float32 and st_dt != .bfloat16 and st_dt != .float16) return error.TurboNaxBadShape;
    if (has_state_final) {
        const sf = state_final_opt orelse return error.TurboNaxBadShape;
        if (mlx.mlx_array_dtype(sf) != st_dt) return error.TurboNaxBadShape;
    }
    const pt = mlx.mlx_array_dtype(pk);
    if ((pt != .float32 and pt != dt) or mlx.mlx_array_dtype(pv) != pt or mlx.mlx_array_dtype(pg) != .float32) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(path_lens) != .int32) return error.TurboNaxBadShape;

    const pk_sh = mlx.getShape(pk);
    const min_tl: c_int = if (mode == 0) 2 else 1;
    if (pk_sh.len != 4 or pk_sh[0] < 1 or pk_sh[0] > 256 or pk_sh[1] < min_tl or pk_sh[1] > 16 or pk_sh[2] != hk or pk_sh[3] != dk) {
        return error.TurboNaxBadShape;
    }
    const state_cap = pk_sh[0];
    const t_len = pk_sh[1];
    const out_batch: c_int = if (row_map_opt) |rm| blk_rm: {
        const rm_sh = mlx.getShape(rm);
        if (rm_sh.len != 1 or rm_sh[0] < 1 or rm_sh[0] > state_cap or mlx.mlx_array_dtype(rm) != .int32) {
            return error.TurboNaxBadShape;
        }
        break :blk_rm rm_sh[0];
    } else state_cap;
    const pv_sh = mlx.getShape(pv);
    const pg_sh = mlx.getShape(pg);
    if (pv_sh.len != 4 or pv_sh[0] != state_cap or pv_sh[1] != t_len or pv_sh[2] != hv or pv_sh[3] != dv) return error.TurboNaxBadShape;
    if (pg_sh.len != 4 or pg_sh[0] != state_cap or pg_sh[1] != t_len or pg_sh[2] != hv or pg_sh[3] != 2) return error.TurboNaxBadShape;
    const c_dim: c_int = 2 * hk * dk + hv * dv;
    const sr_sh = mlx.getShape(state_init);
    const ci_sh = mlx.getShape(conv_in);
    const pl_sh = mlx.getShape(path_lens);
    if (sr_sh.len != 4 or sr_sh[0] != state_cap or sr_sh[1] != hv or sr_sh[2] != dv or sr_sh[3] != dk) return error.TurboNaxBadShape;
    if (has_state_final) {
        const sf_sh = mlx.getShape(state_final_opt.?);
        if (sf_sh.len != 4 or sf_sh[0] != state_cap or sf_sh[1] != hv or sf_sh[2] != dv or sf_sh[3] != dk) return error.TurboNaxBadShape;
    }
    if (ci_sh.len != 3 or ci_sh[0] != state_cap or ci_sh[1] != 3 + t_len or ci_sh[2] != c_dim) return error.TurboNaxBadShape;
    if (pl_sh.len != 1 or pl_sh[0] != state_cap) return error.TurboNaxBadShape;

    const kern = try getGdnCommitBatchKernelMode(mode);
    const key = GdnCommitBatchCfgKey{
        .hk = hk,
        .hv = hv,
        .dk = dk,
        .dv = dv,
        .batch = out_batch,
        .mode = mode,
        .dt = dt,
        .st = st_dt,
        .pt = pt,
    };
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    const cfg = g_gdn_commit_batch_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_epi_mu);
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ out_batch, 3, c_dim }, 3, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ out_batch, hv, dv, dk }, 4, st_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32, 32 * @divExact(hv, 2), out_batch));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, 32, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "StT", st_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "PT", pt));
        inline for (.{
            .{ "HK", hk },
            .{ "HV", hv },
            .{ "DK", dk },
            .{ "DV", dv },
            .{ "C", c_dim },
        }) |kv| {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, kv[0], kv[1]));
        }
        try g_gdn_commit_batch_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_epi_mu);

    const ins7 = [_]mlx.mlx_array{ state_init, state_final_opt orelse state_init, pk, pv, pg, conv_in, path_lens };
    const ins6 = [_]mlx.mlx_array{ state_init, pk, pv, pg, conv_in, path_lens };
    const ins7_rm = [_]mlx.mlx_array{ state_init, pk, pv, pg, conv_in, path_lens, row_map_opt orelse path_lens };
    const ins_slice: []const mlx.mlx_array = if (is_row_map) &ins7_rm else if (!has_state_final) &ins6 else &ins7;
    const iv = mlx.mlx_vector_array_new_data(ins_slice.ptr, ins_slice.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    var out = GdnCommitBatchOut{
        .next_conv = mlx.mlx_array_new(),
        .next_state = mlx.mlx_array_new(),
    };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.next_conv, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.next_state, ov, 1));
    return out;
}

/// Single-dispatch batched GDN commit (`EPI_MODE == 14`, `FROM_IN == 0`, `batch = 1..16`, `t_len = 2..16`):
/// produces updated `(next_conv [B, 3, C], next_state [B, HV, DV, DK])` for heterogeneous per-lane accepted lengths
/// `path_lens [B] i32` (`1..TL`) in one launch (0-ULP bit-exact vs `EPI_MODE == 11`, zero PSO recompile across B/TL).
pub fn gdnCommitBatch(
    state_root: mlx.mlx_array, // [B, HV, 128, 128]
    state_final: mlx.mlx_array, // [B, HV, 128, 128]
    pk: mlx.mlx_array, // [B, TL, HK, 128] f32
    pv: mlx.mlx_array, // [B, TL, HV, 128] f32
    pg: mlx.mlx_array, // [B, TL, HV, 2] f32
    conv_in: mlx.mlx_array, // [B, 3 + TL, C] bf16/f16
    path_lens: mlx.mlx_array, // [B] i32
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    s: mlx.mlx_stream,
) !GdnCommitBatchOut {
    return gdnCommitBatchImpl(state_root, state_final, pk, pv, pg, conv_in, path_lens, null, hk, hv, dk, dv, 0, s);
}

/// Single-dispatch batched GDN commit from pre-round `state_in` (`EPI_MODE == 14`, `FROM_IN == 1`):
/// eliminates `state_root` write in verify (`STATE_OUT == 2`), copying `state_final` for `L_safe == TL`
/// and replaying `t = 0..L_safe-1` from `state_in` for `1 <= L_safe < TL` (0-ULP bit-exact vs `gdnCommitBatch`).
pub fn gdnCommitBatchFromIn(
    state_in: mlx.mlx_array, // [B, HV, 128, 128]
    state_final: mlx.mlx_array, // [B, HV, 128, 128]
    pk: mlx.mlx_array, // [B, TL, HK, 128] f32
    pv: mlx.mlx_array, // [B, TL, HV, 128] f32
    pg: mlx.mlx_array, // [B, TL, HV, 2] f32
    conv_in: mlx.mlx_array, // [B, 3 + TL, C] bf16/f16
    path_lens: mlx.mlx_array, // [B] i32
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    s: mlx.mlx_stream,
) !GdnCommitBatchOut {
    return gdnCommitBatchImpl(state_in, state_final, pk, pv, pg, conv_in, path_lens, null, hk, hv, dk, dv, 1, s);
}

/// Single-dispatch batched GDN commit from pre-round `state_in` ONLY (`EPI_MODE == 14`, `FROM_IN == 2`):
/// requires no `state_final` input (replays `t = 0..L_safe-1` for all `1 <= L_safe <= TL`, 0-ULP bit-exact).
pub fn gdnCommitBatchFromInOnly(
    state_in: mlx.mlx_array, // [B, HV, 128, 128]
    pk: mlx.mlx_array, // [B, TL, HK, 128] f32
    pv: mlx.mlx_array, // [B, TL, HV, 128] f32
    pg: mlx.mlx_array, // [B, TL, HV, 2] f32
    conv_in: mlx.mlx_array, // [B, 3 + TL, C] bf16/f16
    path_lens: mlx.mlx_array, // [B] i32
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    s: mlx.mlx_stream,
) !GdnCommitBatchOut {
    return gdnCommitBatchImpl(state_in, null, pk, pv, pg, conv_in, path_lens, null, hk, hv, dk, dv, 2, s);
}

/// Sparse row-mapped batched GDN commit/export from pre-round `state_in` (`EPI_MODE == 14`, `FROM_IN == 2`, `ROW_MAP == 1`):
/// exports `out_B = row_map.len` live rows from sparse `[state_cap, ...]` buffers into dense `[out_B, ...]` outputs
/// (1 single dispatch for flushing 1 solo slot or compacting `n_live` surviving slots, 0-ULP bit-exact).
pub fn gdnCommitBatchFromInOnlyRowMap(
    state_in: mlx.mlx_array, // [state_cap, HV, 128, 128]
    pk: mlx.mlx_array, // [state_cap, TL, HK, 128] f32
    pv: mlx.mlx_array, // [state_cap, TL, HV, 128] f32
    pg: mlx.mlx_array, // [state_cap, TL, HV, 2] f32
    conv_in: mlx.mlx_array, // [state_cap, 3 + TL, C] bf16/f16
    path_lens: mlx.mlx_array, // [state_cap] i32
    row_map: mlx.mlx_array, // [out_B] i32
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    s: mlx.mlx_stream,
) !GdnCommitBatchOut {
    return gdnCommitBatchImpl(state_in, null, pk, pv, pg, conv_in, path_lens, row_map, hk, hv, dk, dv, 3, s);
}

/// Single-dispatch batched GDN commit with packed fork paths (`EPI_MODE == 14`, `FROM_IN == 2`, `PATH_PACK == 1`).
pub fn gdnCommitBatchFromInOnlyPathPack(
    state_in: mlx.mlx_array, // [B, HV, 128, 128]
    pk: mlx.mlx_array, // [B, TL, HK, 128]
    pv: mlx.mlx_array, // [B, TL, HV, 128]
    pg: mlx.mlx_array, // [B, TL, HV, 2] f32
    conv_in: mlx.mlx_array, // [B, 3 + TL, C] bf16/f16
    path_packs: mlx.mlx_array, // [B] i32
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    s: mlx.mlx_stream,
) !GdnCommitBatchOut {
    return gdnCommitBatchImpl(state_in, null, pk, pv, pg, conv_in, path_packs, null, hk, hv, dk, dv, 6, s);
}

/// Sparse row-mapped batched GDN commit/export with packed fork paths (`EPI_MODE == 14`, `FROM_IN == 2`, `ROW_MAP == 1`, `PATH_PACK == 1`).
pub fn gdnCommitBatchFromInOnlyPathPackRowMap(
    state_in: mlx.mlx_array, // [state_cap, HV, 128, 128]
    pk: mlx.mlx_array, // [state_cap, TL, HK, 128]
    pv: mlx.mlx_array, // [state_cap, TL, HV, 128]
    pg: mlx.mlx_array, // [state_cap, TL, HV, 2] f32
    conv_in: mlx.mlx_array, // [state_cap, 3 + TL, C] bf16/f16
    path_packs: mlx.mlx_array, // [state_cap] i32
    row_map: mlx.mlx_array, // [out_B] i32
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    s: mlx.mlx_stream,
) !GdnCommitBatchOut {
    return gdnCommitBatchImpl(state_in, null, pk, pv, pg, conv_in, path_packs, row_map, hk, hv, dk, dv, 7, s);
}

fn gdnCommitBatchQ8Impl(
    state_in_q: mlx.mlx_array, // [cap, HV, 128, 128] i8
    state_in_s: mlx.mlx_array, // [cap, HV, 128, 4] f16
    pk: mlx.mlx_array, // [cap, TL, HK, 128] f32
    pv: mlx.mlx_array, // [cap, TL, HV, 128] f32
    pg: mlx.mlx_array, // [cap, TL, HV, 2] f32
    conv_in: mlx.mlx_array, // [cap, 3 + TL, C] bf16/f16
    path_lens: mlx.mlx_array, // [cap] i32
    row_map_opt: ?mlx.mlx_array, // [out_B] i32 when use_row_map
    out_state_dt: mlx.mlx_dtype, // .bfloat16 / .float16 / .float32
    path_pack: bool,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    s: mlx.mlx_stream,
) !GdnCommitBatchOut {
    if (!mlx.streamIsGpu(s)) return error.TurboNaxBadShape;
    if (dk != 128 or dv != 128 or hv < 2 or @rem(hv, 2) != 0 or hk < 1 or @rem(hv, hk) != 0) return error.TurboNaxBadShape;
    const dt = mlx.mlx_array_dtype(conv_in);
    if (dt != .bfloat16 and dt != .float16) return error.TurboNaxBadShape;
    if (out_state_dt != .float32 and out_state_dt != .bfloat16 and out_state_dt != .float16) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(state_in_q) != .int8 or mlx.mlx_array_dtype(state_in_s) != .float16) return error.TurboNaxBadShape;
    const pt = mlx.mlx_array_dtype(pk);
    if ((pt != .float32 and pt != dt) or mlx.mlx_array_dtype(pv) != pt or mlx.mlx_array_dtype(pg) != .float32) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(path_lens) != .int32) return error.TurboNaxBadShape;

    const pk_sh = mlx.getShape(pk);
    if (pk_sh.len != 4 or pk_sh[0] < 1 or pk_sh[0] > 256 or pk_sh[1] < 1 or pk_sh[1] > 16 or pk_sh[2] != hk or pk_sh[3] != dk) {
        return error.TurboNaxBadShape;
    }
    const state_cap = pk_sh[0];
    const t_len = pk_sh[1];
    const out_batch: c_int = if (row_map_opt) |rm| blk_rm: {
        const rm_sh = mlx.getShape(rm);
        if (rm_sh.len != 1 or rm_sh[0] < 1 or rm_sh[0] > state_cap or mlx.mlx_array_dtype(rm) != .int32) {
            return error.TurboNaxBadShape;
        }
        break :blk_rm rm_sh[0];
    } else state_cap;
    const pv_sh = mlx.getShape(pv);
    const pg_sh = mlx.getShape(pg);
    if (pv_sh.len != 4 or pv_sh[0] != state_cap or pv_sh[1] != t_len or pv_sh[2] != hv or pv_sh[3] != dv) return error.TurboNaxBadShape;
    if (pg_sh.len != 4 or pg_sh[0] != state_cap or pg_sh[1] != t_len or pg_sh[2] != hv or pg_sh[3] != 2) return error.TurboNaxBadShape;
    const c_dim: c_int = 2 * hk * dk + hv * dv;
    const sq_sh = mlx.getShape(state_in_q);
    const ss_sh = mlx.getShape(state_in_s);
    const ci_sh = mlx.getShape(conv_in);
    const pl_sh = mlx.getShape(path_lens);
    if (sq_sh.len != 4 or sq_sh[0] != state_cap or sq_sh[1] != hv or sq_sh[2] != dv or sq_sh[3] != dk) return error.TurboNaxBadShape;
    if (ss_sh.len != 4 or ss_sh[0] != state_cap or ss_sh[1] != hv or ss_sh[2] != dv or ss_sh[3] != 4) return error.TurboNaxBadShape;
    if (ci_sh.len != 3 or ci_sh[0] != state_cap or ci_sh[1] != 3 + t_len or ci_sh[2] != c_dim) return error.TurboNaxBadShape;
    if (pl_sh.len != 1 or pl_sh[0] != state_cap) return error.TurboNaxBadShape;

    const mode: u8 = if (path_pack) (if (row_map_opt != null) @as(u8, 9) else @as(u8, 8)) else (if (row_map_opt != null) @as(u8, 5) else @as(u8, 4));
    const kern = try getGdnCommitBatchKernelMode(mode);
    const key = GdnCommitBatchCfgKey{
        .hk = hk,
        .hv = hv,
        .dk = dk,
        .dv = dv,
        .batch = out_batch,
        .mode = mode,
        .dt = dt,
        .st = out_state_dt,
        .pt = pt,
    };
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    const cfg = g_gdn_commit_batch_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_epi_mu);
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ out_batch, 3, c_dim }, 3, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ out_batch, hv, dv, dk }, 4, out_state_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32, 32 * @divExact(hv, 2), out_batch));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, 32, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "StT", out_state_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "PT", pt));
        inline for (.{
            .{ "HK", hk },
            .{ "HV", hv },
            .{ "DK", dk },
            .{ "DV", dv },
            .{ "C", c_dim },
        }) |kv| {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, kv[0], kv[1]));
        }
        try g_gdn_commit_batch_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_epi_mu);

    const ins7 = [_]mlx.mlx_array{ state_in_q, state_in_s, pk, pv, pg, conv_in, path_lens };
    const ins8 = [_]mlx.mlx_array{ state_in_q, state_in_s, pk, pv, pg, conv_in, path_lens, row_map_opt orelse path_lens };
    const ins_slice: []const mlx.mlx_array = if (row_map_opt != null) &ins8 else &ins7;
    const iv = mlx.mlx_vector_array_new_data(ins_slice.ptr, ins_slice.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    var out = GdnCommitBatchOut{
        .next_conv = mlx.mlx_array_new(),
        .next_state = mlx.mlx_array_new(),
    };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.next_conv, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.next_state, ov, 1));
    return out;
}

/// Opt-in INT8 SSM state flush/exit (`EPI_MODE == 14`, `FROM_IN == 2`, `IN_Q8 == 1`, `ROW_MAP == 0`):
/// dequantizes `(state_in_q [B, HV, 128, 128] i8, state_in_s [B, HV, 128, 4] f16)`, replays `0..path_lens[b]-1` in FP32,
/// and writes `(next_conv [B, 3, C], next_state [B, HV, 128, 128] out_state_dt)` for `cache_ops.set_state`.
pub fn gdnCommitBatchFromInOnlyQ8(
    state_in_q: mlx.mlx_array,
    state_in_s: mlx.mlx_array,
    pk: mlx.mlx_array,
    pv: mlx.mlx_array,
    pg: mlx.mlx_array,
    conv_in: mlx.mlx_array,
    path_lens: mlx.mlx_array,
    out_state_dt: mlx.mlx_dtype,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    s: mlx.mlx_stream,
) !GdnCommitBatchOut {
    return gdnCommitBatchQ8Impl(state_in_q, state_in_s, pk, pv, pg, conv_in, path_lens, null, out_state_dt, false, hk, hv, dk, dv, s);
}

/// Opt-in INT8 SSM state sparse row-mapped flush/exit (`EPI_MODE == 14`, `FROM_IN == 2`, `IN_Q8 == 1`, `ROW_MAP == 1`):
/// exports `out_B = row_map.len` live rows from sparse Q8 `[state_cap, ...]` buffers into dense `[out_B, ...]`
/// `(next_conv, next_state of out_state_dt)` for `cache_ops.set_state`.
pub fn gdnCommitBatchFromInOnlyQ8RowMap(
    state_in_q: mlx.mlx_array,
    state_in_s: mlx.mlx_array,
    pk: mlx.mlx_array,
    pv: mlx.mlx_array,
    pg: mlx.mlx_array,
    conv_in: mlx.mlx_array,
    path_lens: mlx.mlx_array,
    row_map: mlx.mlx_array,
    out_state_dt: mlx.mlx_dtype,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    s: mlx.mlx_stream,
) !GdnCommitBatchOut {
    return gdnCommitBatchQ8Impl(state_in_q, state_in_s, pk, pv, pg, conv_in, path_lens, row_map, out_state_dt, false, hk, hv, dk, dv, s);
}

/// Opt-in INT8 SSM state flush/exit with packed fork paths (`EPI_MODE == 14`, `FROM_IN == 2`, `IN_Q8 == 1`, `ROW_MAP == 0`, `PATH_PACK == 1`).
pub fn gdnCommitBatchFromInOnlyQ8PathPack(
    state_in_q: mlx.mlx_array,
    state_in_s: mlx.mlx_array,
    pk: mlx.mlx_array,
    pv: mlx.mlx_array,
    pg: mlx.mlx_array,
    conv_in: mlx.mlx_array,
    path_packs: mlx.mlx_array,
    out_state_dt: mlx.mlx_dtype,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    s: mlx.mlx_stream,
) !GdnCommitBatchOut {
    return gdnCommitBatchQ8Impl(state_in_q, state_in_s, pk, pv, pg, conv_in, path_packs, null, out_state_dt, true, hk, hv, dk, dv, s);
}

/// Opt-in INT8 SSM state sparse row-mapped flush/exit with packed fork paths (`EPI_MODE == 14`, `FROM_IN == 2`, `IN_Q8 == 1`, `ROW_MAP == 1`, `PATH_PACK == 1`).
pub fn gdnCommitBatchFromInOnlyQ8PathPackRowMap(
    state_in_q: mlx.mlx_array,
    state_in_s: mlx.mlx_array,
    pk: mlx.mlx_array,
    pv: mlx.mlx_array,
    pg: mlx.mlx_array,
    conv_in: mlx.mlx_array,
    path_packs: mlx.mlx_array,
    row_map: mlx.mlx_array,
    out_state_dt: mlx.mlx_dtype,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    s: mlx.mlx_stream,
) !GdnCommitBatchOut {
    return gdnCommitBatchQ8Impl(state_in_q, state_in_s, pk, pv, pg, conv_in, path_packs, row_map, out_state_dt, true, hk, hv, dk, dv, s);
}

/// Fused Q/K RMSNorm+RoPE + V transpose (+ optional k_raw extract) directly from `joined_qkvi` output `[1, S, J_STRIDE]` or `[S, J_STRIDE]`.
pub fn attnPrepFromJoined(
    j_all: mlx.mlx_array,
    q_norm_w: mlx.mlx_array,
    k_norm_w: mlx.mlx_array,
    angles: mlx.mlx_array,
    hq: c_int,
    hk: c_int,
    seq: c_int,
    rd: c_int,
    n_idx: c_int,
    idx_hd: c_int,
    with_kraw: bool,
    eps: f32,
    st: mlx.mlx_stream,
) !AttnPrepOut {
    return attnPrepFromJoinedImpl(j_all, q_norm_w, k_norm_w, null, angles, hq, hk, seq, rd, n_idx, idx_hd, with_kraw, eps, st);
}

/// Fused Q/K RMSNorm+RoPE + V transpose (+ optional k_raw extract) + QSA idx_q RMSNorm+RoPE directly from `joined_qkvi`.
pub fn attnPrepFromJoinedWithIdxQ(
    j_all: mlx.mlx_array,
    q_norm_w: mlx.mlx_array,
    k_norm_w: mlx.mlx_array,
    idx_q_norm_w: mlx.mlx_array,
    angles: mlx.mlx_array,
    hq: c_int,
    hk: c_int,
    seq: c_int,
    rd: c_int,
    n_idx: c_int,
    idx_hd: c_int,
    with_kraw: bool,
    eps: f32,
    st: mlx.mlx_stream,
) !AttnPrepOut {
    return attnPrepFromJoinedImpl(j_all, q_norm_w, k_norm_w, idx_q_norm_w, angles, hq, hk, seq, rd, n_idx, idx_hd, with_kraw, eps, st);
}

/// Fused RMSNorm(`norm_dim`) + per-`row_dim` H=256 FWHT rotation -> `x_rot [m_rows * (norm_dim / row_dim), row_dim]`.
pub fn rmsNormRotH256(
    x: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    norm_dim: c_int,
    row_dim: c_int,
    m_rows: c_int,
    eps: f32,
    rot_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (!mlx.streamIsGpu(st) or m_rows < 1 or m_rows > 1024) return error.TurboNaxBadShape;
    if (norm_dim < 256 or norm_dim > 8192 or @rem(norm_dim, 256) != 0) return error.TurboNaxBadShape;
    if (row_dim < 256 or @rem(row_dim, 256) != 0 or @rem(norm_dim, row_dim) != 0) return error.TurboNaxBadShape;
    const x_dt = mlx.mlx_array_dtype(x);
    const nw_dt = mlx.mlx_array_dtype(norm_w);
    if (x_dt != .bfloat16 and x_dt != .float16) return error.TurboNaxBadShape;
    if (!isValidFloatDt(nw_dt)) return error.TurboNaxBadShape;
    if (rot_dt != .bfloat16 and rot_dt != .float16 and rot_dt != .float32) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(x) != @as(usize, @intCast(m_rows * norm_dim))) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(norm_w) != @as(usize, @intCast(norm_dim))) return error.TurboNaxBadShape;

    const kern = try getRmsNormRotH256Kernel();
    const eps_bits: u32 = @bitCast(eps);
    const nsg = @divExact(norm_dim, 256);
    const out_rows = m_rows * @divExact(norm_dim, row_dim);
    const key = RmsNormRotCfgKey{
        .m_rows = m_rows,
        .norm_dim = norm_dim,
        .row_dim = row_dim,
        .eps_bits = eps_bits,
        .x_dt = x_dt,
        .nw_dt = nw_dt,
        .rot_dt = rot_dt,
    };
    _ = std.c.pthread_mutex_lock(&g_epi_mu);
    const cfg = g_rms_norm_rot_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_epi_mu);
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ out_rows, row_dim }, 2, rot_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, nsg * 32, m_rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nsg * 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", x_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "NT", nw_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "ROT_T", rot_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NORM_DIM", norm_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ROW_DIM", row_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "EPS_BITS", @bitCast(eps_bits)));
        try g_rms_norm_rot_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_epi_mu);

    const ins = [_]mlx.mlx_array{ x, norm_w };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

fn fwht256InPlace(buf: *[256]f64) void {
    var stride: usize = 1;
    while (stride < 256) : (stride <<= 1) {
        var i: usize = 0;
        while (i < 256) : (i += stride * 2) {
            for (0..stride) |j| {
                const a = buf[i + j];
                const b = buf[i + j + stride];
                buf[i + j] = a + b;
                buf[i + j + stride] = a - b;
            }
        }
    }
    const inv_s: f64 = 1.0 / 16.0;
    for (buf) |*v| v.* *= inv_s;
}

fn checkNgqVsRef(
    y_arr: mlx.mlx_array,
    z_arr: mlx.mlx_array,
    y_raw: []const u16,
    z_raw: []const u16,
    nw_raw: []const u16,
    nw_arr: mlx.mlx_array,
    m_rows: c_int,
    z_off: c_int,
    z_stride: c_int,
    hv: c_int,
    dv: c_int,
    eps: f32,
    rps_override: ?c_int,
    ngq_fast: bool,
    st: mlx.mlx_stream,
) !void {
    const m_u: usize = @intCast(m_rows);
    const hv_u: usize = @intCast(hv);
    const n_blk: usize = @divExact(hv_u, 2);
    const cols: usize = hv_u * @as(usize, @intCast(dv));
    const z_str_u: usize = @intCast(z_stride);
    const z_off_u: usize = @intCast(z_off);

    var got = try gdnNormGateQuantPrefillMode(y_arr, z_arr, z_off, z_stride, nw_arr, eps, hv, dv, m_rows, rps_override, ngq_fast, st);
    defer got.deinit();

    var q_i32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_i32);
    try mlx.check(mlx.mlx_astype(&q_i32, got.q, .int32, st));
    const ev = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ q_i32, got.s }, 2);
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_eval(ev));

    const q_got = (mlx.mlx_array_data_int32(q_i32) orelse return error.ParityTestFailed)[0 .. m_u * cols];
    const s_got = (mlx.mlx_array_data_float32(got.s) orelse return error.ParityTestFailed)[0 .. n_blk * m_u];

    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    var max_s_rel: f64 = 0.0;

    for (0..m_u) |r| {
        for (0..n_blk) |blk| {
            var rot_v: [256]f64 = undefined;
            for (0..2) |sub_h| {
                const h = blk * 2 + sub_h;
                var sum_sq: f64 = 0.0;
                for (0..128) |d| {
                    const yv: f64 = host.bf16Value(y_raw[(r * hv_u + h) * 128 + d]);
                    sum_sq += yv * yv;
                }
                const inv_rms: f64 = 1.0 / @sqrt(sum_sq / 128.0 + @as(f64, eps));
                for (0..128) |d| {
                    const yv: f64 = host.bf16Value(y_raw[(r * hv_u + h) * 128 + d]);
                    const zv: f64 = host.bf16Value(z_raw[r * z_str_u + z_off_u + h * 128 + d]);
                    const nwv: f64 = host.bf16Value(nw_raw[d]);
                    const n_bf: f64 = host.bf16Value(host.bf16Bits(@floatCast(yv * inv_rms)));
                    const n0 = n_bf * nwv;
                    const g0 = 1.0 / (1.0 + @exp(-zv));
                    const p_bf: f64 = host.bf16Value(host.bf16Bits(@floatCast(n0 * g0)));
                    const k_idx: u64 = @intCast(blk * 256 + sub_h * 128 + d);
                    const sgn: f64 = if (sign_lut.splitmixSignBit(k_idx) != 0) -1.0 else 1.0;
                    rot_v[sub_h * 128 + d] = p_bf * sgn;
                }
            }
            fwht256InPlace(&rot_v);

            var amax: f64 = 0.0;
            for (rot_v) |v| amax = @max(amax, @abs(v));
            const ref_s: f64 = @max(amax / 127.0, 1e-20);
            const got_s_f32 = s_got[blk * m_u + r];
            if (!std.math.isFinite(got_s_f32)) {
                std.debug.print("gpu-nax epilogue gdnNormGateQuantPrefill M={d} fast={} rps={any}: non-finite scale\n", .{ m_rows, ngq_fast, rps_override });
                return error.ParityTestFailed;
            }
            const got_s: f64 = got_s_f32;
            max_s_rel = @max(max_s_rel, @abs(got_s - ref_s) / ref_s);

            for (0..256) |d| {
                const g_val = @as(f64, @floatFromInt(q_got[r * cols + blk * 256 + d])) * got_s;
                const r_val = rot_v[d];
                dot += g_val * r_val;
                na += g_val * g_val;
                nb += r_val * r_val;
            }
        }
    }
    const cos = dot / (@sqrt(na * nb) + 1e-30);
    if (!std.math.isFinite(cos) or cos < 0.9999 or max_s_rel > 1e-3) {
        std.debug.print("gpu-nax epilogue gdnNormGateQuantPrefill M={d} z_off={d} fast={} rps={any}: cos={d:.6} max_s_rel={e:.3} -> FAIL\n", .{ m_rows, z_off, ngq_fast, rps_override, cos, max_s_rel });
        return error.ParityTestFailed;
    }
}

/// Finite parity check for `gdnNormGateQuantPrefill` (baseline + `NGQ_FAST=1` across `RPS=1,2,4,8` and `M=77..8192`).
pub fn runNgqParityTests(st: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    const alloc = std.heap.c_allocator;
    const hv: c_int = 32;
    const dv: c_int = 128;
    const cols: usize = @intCast(hv * dv);
    const eps: f32 = 1e-6;

    const nw_raw = try alloc.alloc(u16, @intCast(dv));
    defer alloc.free(nw_raw);
    {
        var prng = std.Random.DefaultPrng.init(0xE911_0001);
        const rnd = prng.random();
        for (nw_raw) |*p| p.* = host.bf16Bits(1.0 + rnd.floatNorm(f32) * 0.25);
    }
    const nw_arr = mlx.mlx_array_new_data(nw_raw.ptr, &[_]c_int{dv}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(nw_arr);

    const cases = [_]struct { m: c_int, z_off: c_int, z_stride: c_int }{
        .{ .m = 77, .z_off = 8192, .z_stride = 12288 },
        .{ .m = 77, .z_off = 4, .z_stride = 4100 },
        .{ .m = 257, .z_off = 8192, .z_stride = 12288 },
        .{ .m = 1025, .z_off = 8192, .z_stride = 12288 },
        .{ .m = 8192, .z_off = 8192, .z_stride = 12288 },
    };

    for (cases, 0..) |tc, ci| {
        const m_u: usize = @intCast(tc.m);
        const z_str_u: usize = @intCast(tc.z_stride);

        const y_raw = try alloc.alloc(u16, m_u * cols);
        defer alloc.free(y_raw);
        const z_raw = try alloc.alloc(u16, m_u * z_str_u);
        defer alloc.free(z_raw);

        var prng = std.Random.DefaultPrng.init(0xE911_1000 + ci);
        const rnd = prng.random();
        for (y_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.4);
        for (z_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.5);

        const y_arr = mlx.mlx_array_new_data(y_raw.ptr, &[_]c_int{ 1, tc.m, hv, dv }, 4, .bfloat16);
        defer _ = mlx.mlx_array_free(y_arr);
        const z_arr = mlx.mlx_array_new_data(z_raw.ptr, &[_]c_int{ 1, tc.m, tc.z_stride }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(z_arr);

        try checkNgqVsRef(y_arr, z_arr, y_raw, z_raw, nw_raw, nw_arr, tc.m, tc.z_off, tc.z_stride, hv, dv, eps, null, false, st);
        for ([_]c_int{ 1, 2, 4, 8 }) |rps| {
            if (tc.m == 8192 and rps != 1 and rps != 2) continue;
            try checkNgqVsRef(y_arr, z_arr, y_raw, z_raw, nw_raw, nw_arr, tc.m, tc.z_off, tc.z_stride, hv, dv, eps, rps, true, st);
        }
    }
    std.debug.print("gpu-nax epilogue: gdnNormGateQuantPrefill parity (M=77,257,1025,8192; NGQ_FAST=0/1; RPS=1,2,4,8; aligned+unaligned z_off) -> ok\n", .{});
}

/// Microbenchmark for `gdnNormGateQuantPrefill` at `S=8192, hv=32, dv=128` across `NGQ_FAST` & `RPS=1/2/4/8`.
pub fn runNgqBench(st: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return;
    const alloc = std.heap.c_allocator;
    const m_rows: c_int = 8192;
    const hv: c_int = 32;
    const dv: c_int = 128;
    const z_stride: c_int = 12288;
    const m_u: usize = @intCast(m_rows);
    const cols: usize = @intCast(hv * dv);
    const z_str_u: usize = @intCast(z_stride);

    const nw_raw = try alloc.alloc(u16, @intCast(dv));
    defer alloc.free(nw_raw);
    @memset(nw_raw, host.bf16Bits(1.0));
    const nw_arr = mlx.mlx_array_new_data(nw_raw.ptr, &[_]c_int{dv}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(nw_arr);

    const y_raw = try alloc.alloc(u16, m_u * cols);
    defer alloc.free(y_raw);
    @memset(y_raw, host.bf16Bits(0.25));
    const y_arr = mlx.mlx_array_new_data(y_raw.ptr, &[_]c_int{ 1, m_rows, hv, dv }, 4, .bfloat16);
    defer _ = mlx.mlx_array_free(y_arr);

    const z_raw = try alloc.alloc(u16, m_u * z_str_u);
    defer alloc.free(z_raw);
    @memset(z_raw, host.bf16Bits(0.35));
    const z_arr = mlx.mlx_array_new_data(z_raw.ptr, &[_]c_int{ 1, m_rows, z_stride }, 3, .bfloat16);
    defer _ = mlx.mlx_array_free(z_arr);

    const nowMs = struct {
        fn get() f64 {
            var ts: std.c.timespec = undefined;
            _ = std.c.clock_gettime(.MONOTONIC, &ts);
            return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) / 1_000_000.0;
        }
    }.get;

    const benchArm = struct {
        fn run(y_a: mlx.mlx_array, z_a: mlx.mlx_array, nw_a: mlx.mlx_array, rps: c_int, fast: bool, stream: mlx.mlx_stream) !f64 {
            for (0..3) |_| {
                var q0 = try gdnNormGateQuantPrefillMode(y_a, z_a, 8192, 12288, nw_a, 1e-6, 32, 128, 8192, rps, fast, stream);
                const ev = mlx.mlx_vector_array_new_data(&.{ q0.q, q0.s }, 2);
                try mlx.check(mlx.mlx_eval(ev));
                _ = mlx.mlx_vector_array_free(ev);
                q0.deinit();
            }
            const t0 = nowMs();
            for (0..10) |_| {
                var q1 = try gdnNormGateQuantPrefillMode(y_a, z_a, 8192, 12288, nw_a, 1e-6, 32, 128, 8192, rps, fast, stream);
                const ev = mlx.mlx_vector_array_new_data(&.{ q1.q, q1.s }, 2);
                try mlx.check(mlx.mlx_eval(ev));
                _ = mlx.mlx_vector_array_free(ev);
                q1.deinit();
            }
            return (nowMs() - t0) / 10.0;
        }
    }.run;

    const base_r4 = try benchArm(y_arr, z_arr, nw_arr, 4, false, st);
    const base_r2 = try benchArm(y_arr, z_arr, nw_arr, 2, false, st);
    const base_r1 = try benchArm(y_arr, z_arr, nw_arr, 1, false, st);
    const fast_r1 = try benchArm(y_arr, z_arr, nw_arr, 1, true, st);
    const fast_r2 = try benchArm(y_arr, z_arr, nw_arr, 2, true, st);
    const fast_r4 = try benchArm(y_arr, z_arr, nw_arr, 4, true, st);
    const fast_r8 = try benchArm(y_arr, z_arr, nw_arr, 8, true, st);
    std.debug.print("[gdn-ngq S=8192 hv=32 dv=128] base(RPS=4/2/1)={d:.3}/{d:.3}/{d:.3}ms | NGQ_FAST=1(RPS=1/2/4/8)={d:.3}/{d:.3}/{d:.3}/{d:.3}ms (30L: {d:.1}ms -> {d:.1}ms)\n", .{
        base_r4,        base_r2,                                                     base_r1, fast_r1, fast_r2, fast_r4, fast_r8,
        base_r4 * 30.0, @min(fast_r1, @min(fast_r2, @min(fast_r4, fast_r8))) * 30.0,
    });
}

/// Finite parity check for `attnGateMulQuantPrefill` (baseline vs `EPIQ_FAST=1` across `RPS=1,2,4,8` and `M=77..17724`).
pub fn runAttnEpiqParityTests(st: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    const alloc = std.heap.c_allocator;
    const h_count: c_int = 16;
    const q_stride: c_int = 8192;
    const h_u: usize = @intCast(h_count);
    const cols: usize = h_u * 256;
    const q_str_u: usize = @intCast(q_stride);

    for ([_]c_int{ 77, 257, 1025, 17724 }, 0..) |m_rows, ci| {
        const m_u: usize = @intCast(m_rows);
        const a_raw = try alloc.alloc(u16, m_u * cols);
        defer alloc.free(a_raw);
        const q_raw = try alloc.alloc(u16, m_u * q_str_u);
        defer alloc.free(q_raw);

        var prng = std.Random.DefaultPrng.init(0xE944_1000 + ci);
        const rnd = prng.random();
        for (a_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.4);
        for (q_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.5);

        const a_arr = mlx.mlx_array_new_data(a_raw.ptr, &[_]c_int{ 1, h_count, m_rows, 256 }, 4, .bfloat16);
        defer _ = mlx.mlx_array_free(a_arr);
        const q_arr = mlx.mlx_array_new_data(q_raw.ptr, &[_]c_int{ 1, m_rows, q_stride }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(q_arr);

        var base = try attnGateMulQuantPrefillMode(a_arr, q_arr, h_count, m_rows, q_stride, 1, false, st);
        defer base.deinit();
        var base_qi32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(base_qi32);
        try mlx.check(mlx.mlx_astype(&base_qi32, base.q, .int32, st));
        const ev_base = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ base_qi32, base.s }, 2);
        defer _ = mlx.mlx_vector_array_free(ev_base);
        try mlx.check(mlx.mlx_eval(ev_base));
        const bq_p = (mlx.mlx_array_data_int32(base_qi32) orelse return error.ParityTestFailed)[0 .. m_u * cols];
        const bs_p = (mlx.mlx_array_data_float32(base.s) orelse return error.ParityTestFailed)[0 .. h_u * m_u];

        for ([_]c_int{ 1, 2, 4, 8 }) |rps| {
            if (m_rows == 17724 and rps != 2 and rps != 4) continue;
            var got = try attnGateMulQuantPrefillMode(a_arr, q_arr, h_count, m_rows, q_stride, rps, true, st);
            defer got.deinit();
            var got_qi32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(got_qi32);
            try mlx.check(mlx.mlx_astype(&got_qi32, got.q, .int32, st));
            const ev_got = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ got_qi32, got.s }, 2);
            defer _ = mlx.mlx_vector_array_free(ev_got);
            try mlx.check(mlx.mlx_eval(ev_got));

            const gq_p = (mlx.mlx_array_data_int32(got_qi32) orelse return error.ParityTestFailed)[0 .. m_u * cols];
            const gs_p = (mlx.mlx_array_data_float32(got.s) orelse return error.ParityTestFailed)[0 .. h_u * m_u];

            var max_s_rel: f64 = 0.0;
            for (bs_p, gs_p) |bs_v, gs_v| {
                if (!std.math.isFinite(gs_v) or !std.math.isFinite(bs_v)) {
                    std.debug.print("gpu-nax epilogue attnGateMulQuantPrefill M={d} rps={d}: non-finite scale\n", .{ m_rows, rps });
                    return error.ParityTestFailed;
                }
                const bs64: f64 = bs_v;
                const gs64: f64 = gs_v;
                max_s_rel = @max(max_s_rel, @abs(gs64 - bs64) / @max(bs64, 1e-20));
            }

            var dot: f64 = 0.0;
            var na: f64 = 0.0;
            var nb: f64 = 0.0;
            for (0..m_u) |r| {
                for (0..h_u) |h| {
                    const bs_v: f64 = bs_p[h * m_u + r];
                    const gs_v: f64 = gs_p[h * m_u + r];
                    const row_off = r * cols + h * 256;
                    for (0..256) |d| {
                        const gv = @as(f64, @floatFromInt(gq_p[row_off + d])) * gs_v;
                        const bv = @as(f64, @floatFromInt(bq_p[row_off + d])) * bs_v;
                        dot += gv * bv;
                        na += gv * gv;
                        nb += bv * bv;
                    }
                }
            }
            const cos = dot / (@sqrt(na * nb) + 1e-30);
            if (!std.math.isFinite(cos) or cos < 0.99999 or max_s_rel > 1e-4) {
                std.debug.print("gpu-nax epilogue attnGateMulQuantPrefill M={d} rps={d}: cos={d:.7} max_s_rel={e:.3} -> FAIL\n", .{ m_rows, rps, cos, max_s_rel });
                return error.ParityTestFailed;
            }
        }
    }
    std.debug.print("gpu-nax epilogue: attnGateMulQuantPrefill parity (M=77,257,1025,17724; EPIQ_FAST=1 RPS=1..8; cos >= 0.99999) -> ok\n", .{});
}

/// Microbenchmark for `attnGateMulQuantPrefill` at `S=17724, h_count=16, q_stride=8192` across `EPIQ_FAST` & `RPS=1/2/4/8`.
pub fn runAttnEpiqBench(st: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return;
    const alloc = std.heap.c_allocator;
    const m_rows: c_int = 17724;
    const h_count: c_int = 16;
    const q_stride: c_int = 8192;
    const m_u: usize = @intCast(m_rows);
    const cols: usize = @intCast(h_count * 256);
    const q_str_u: usize = @intCast(q_stride);

    const a_raw = try alloc.alloc(u16, m_u * cols);
    defer alloc.free(a_raw);
    @memset(a_raw, host.bf16Bits(0.25));
    const a_arr = mlx.mlx_array_new_data(a_raw.ptr, &[_]c_int{ 1, h_count, m_rows, 256 }, 4, .bfloat16);
    defer _ = mlx.mlx_array_free(a_arr);

    const q_raw = try alloc.alloc(u16, m_u * q_str_u);
    defer alloc.free(q_raw);
    @memset(q_raw, host.bf16Bits(0.35));
    const q_arr = mlx.mlx_array_new_data(q_raw.ptr, &[_]c_int{ 1, m_rows, q_stride }, 3, .bfloat16);
    defer _ = mlx.mlx_array_free(q_arr);

    const nowMs = struct {
        fn get() f64 {
            var ts: std.c.timespec = undefined;
            _ = std.c.clock_gettime(.MONOTONIC, &ts);
            return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) / 1_000_000.0;
        }
    }.get;

    const benchArm = struct {
        fn run(a_a: mlx.mlx_array, q_a: mlx.mlx_array, rps: c_int, fast: bool, stream: mlx.mlx_stream) !f64 {
            for (0..3) |_| {
                var q0 = try attnGateMulQuantPrefillMode(a_a, q_a, 16, 17724, 8192, rps, fast, stream);
                const ev = mlx.mlx_vector_array_new_data(&.{ q0.q, q0.s }, 2);
                try mlx.check(mlx.mlx_eval(ev));
                _ = mlx.mlx_vector_array_free(ev);
                q0.deinit();
            }
            const t0 = nowMs();
            for (0..10) |_| {
                var q1 = try attnGateMulQuantPrefillMode(a_a, q_a, 16, 17724, 8192, rps, fast, stream);
                const ev = mlx.mlx_vector_array_new_data(&.{ q1.q, q1.s }, 2);
                try mlx.check(mlx.mlx_eval(ev));
                _ = mlx.mlx_vector_array_free(ev);
                q1.deinit();
            }
            return (nowMs() - t0) / 10.0;
        }
    }.run;

    const base_r1 = try benchArm(a_arr, q_arr, 1, false, st);
    const fast_r1 = try benchArm(a_arr, q_arr, 1, true, st);
    const fast_r2 = try benchArm(a_arr, q_arr, 2, true, st);
    const fast_r4 = try benchArm(a_arr, q_arr, 4, true, st);
    const fast_r8 = try benchArm(a_arr, q_arr, 8, true, st);
    std.debug.print("[attn-epiq S=17724 H=16 Q_STRIDE=8192] base(RPS=1)={d:.3}ms | EPIQ_FAST=1(RPS=1/2/4/8)={d:.3}/{d:.3}/{d:.3}/{d:.3}ms\n", .{
        base_r1, fast_r1, fast_r2, fast_r4, fast_r8,
    });
}

/// GPU parity test comparing `gdnNormGateQuantPrefill` against CPU float64 reference
/// across `ROWS_PER_SG = 1, 2, 4, 8` (`M = 77, 257, 1025, 8192`) and both `z_off % 8 == 0` and `z_off % 8 == 4`.
pub fn runParityTests(st: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    try runNgqParityTests(st);
    try runAttnEpiqParityTests(st);
    const run_bench = (if (std.c.getenv("TNX_GDN_BENCH")) |gb| gb[0] == '1' else false) or
        (if (std.c.getenv("QWEN4_ROOFLINE")) |rf| rf[0] == '1' else false);
    if (run_bench) try runNgqBench(st);
    if (run_bench) try runAttnEpiqBench(st);
    try runGdnAbNaxParityTests(st);
    if (run_bench) try runGdnAbNaxBench(st);
    try runGdnVerifyTreeParityTests(st);
    try runAttnPrepAndNormRotParityTests(st);
}

fn runGdnAbNaxParityTests(st: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    const alloc = std.heap.c_allocator;
    const k_dim: c_int = 2048;
    const hv: c_int = 32;
    const k_u: usize = @intCast(k_dim);
    const n_u: usize = @intCast(2 * hv);

    const w_raw = try alloc.alloc(u16, k_u * n_u);
    defer alloc.free(w_raw);
    var prng = std.Random.DefaultPrng.init(0xE13_AB01);
    const rnd = prng.random();
    for (w_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.2);
    const w_arr = mlx.mlx_array_new_data(w_raw.ptr, &[_]c_int{ k_dim, 2 * hv }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(w_arr);

    const cfgs = [_]struct { bm: c_int, nsg: c_int, bk: c_int }{
        .{ .bm = 32, .nsg = 4, .bk = 0 },
        .{ .bm = 32, .nsg = 8, .bk = 0 },
        .{ .bm = 64, .nsg = 4, .bk = 0 },
        .{ .bm = 64, .nsg = 8, .bk = 0 },
        .{ .bm = 128, .nsg = 4, .bk = 0 },
        .{ .bm = 128, .nsg = 8, .bk = 0 },
        .{ .bm = 64, .nsg = 8, .bk = 256 },
    };

    for ([_]c_int{ 17, 64, 1340, 8192 }) |m_rows| {
        const m_u: usize = @intCast(m_rows);
        const x_raw = try alloc.alloc(u16, m_u * k_u);
        defer alloc.free(x_raw);
        for (x_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.5);
        const x_2d = mlx.mlx_array_new_data(x_raw.ptr, &[_]c_int{ m_rows, k_dim }, 2, .bfloat16);
        defer _ = mlx.mlx_array_free(x_2d);
        const x_3d = mlx.mlx_array_new_data(x_raw.ptr, &[_]c_int{ 1, m_rows, k_dim }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(x_3d);

        var ab_ref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ab_ref);
        try mlx.check(mlx.mlx_matmul(&ab_ref, x_3d, w_arr, st));
        const ref_f = try alloc.alloc(f32, m_u * n_u);
        defer alloc.free(ref_f);
        try evalArrayF32(ab_ref, m_u * n_u, ref_f, st);

        const got_f = try alloc.alloc(f32, m_u * n_u);
        defer alloc.free(got_f);

        for (cfgs, 0..) |tc, ci| {
            const x_in = if (ci % 2 == 0) x_3d else x_2d;
            const ab_got = try gdnAbPrefillNaxWithCfg(x_in, w_arr, m_rows, k_dim, hv, tc.bm, tc.nsg, tc.bk, st);
            defer _ = mlx.mlx_array_free(ab_got);
            try evalArrayF32(ab_got, m_u * n_u, got_f, st);

            var dot: f64 = 0.0;
            var na: f64 = 0.0;
            var nb: f64 = 0.0;
            var max_diff: f32 = 0.0;
            for (got_f, ref_f) |gv, rv| {
                if (!std.math.isFinite(gv)) {
                    std.debug.print("gpu-nax epilogue gdnAbPrefillNax M={d} BM={d} NSG={d} BK={d}: non-finite output -> FAIL\n", .{ m_rows, tc.bm, tc.nsg, tc.bk });
                    return error.ParityTestFailed;
                }
                dot += @as(f64, gv) * @as(f64, rv);
                na += @as(f64, gv) * @as(f64, gv);
                nb += @as(f64, rv) * @as(f64, rv);
                max_diff = @max(max_diff, @abs(gv - rv));
            }
            const cos = dot / (@sqrt(na * nb) + 1e-30);
            if (!(cos >= 0.99999) or max_diff > 6.5e-2) {
                std.debug.print("gpu-nax epilogue gdnAbPrefillNax M={d} BM={d} NSG={d} BK={d}: cos={d:.7} max_diff={e:.3} -> FAIL\n", .{ m_rows, tc.bm, tc.nsg, tc.bk, cos, max_diff });
                return error.ParityTestFailed;
            }
        }
    }
    std.debug.print("gpu-nax epilogue: gdnAbPrefillNax parity (M=17,64,1340,8192; K=2048; hv=32; BM=32/64/128; NSG=4/8; BK=0/256; cos >= 0.99999, max_diff <= 6.5e-2) -> ok\n", .{});
}

fn runGdnAbNaxBench(st: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return;
    const alloc = std.heap.c_allocator;
    const m_rows: c_int = 8192;
    const k_dim: c_int = 2048;
    const hv: c_int = 32;
    const m_u: usize = @intCast(m_rows);
    const k_u: usize = @intCast(k_dim);
    const n_u: usize = @intCast(2 * hv);

    const x_raw = try alloc.alloc(u16, m_u * k_u);
    defer alloc.free(x_raw);
    @memset(x_raw, host.bf16Bits(0.15));
    const x_arr = mlx.mlx_array_new_data(x_raw.ptr, &[_]c_int{ 1, m_rows, k_dim }, 3, .bfloat16);
    defer _ = mlx.mlx_array_free(x_arr);

    const w_raw = try alloc.alloc(u16, k_u * n_u);
    defer alloc.free(w_raw);
    @memset(w_raw, host.bf16Bits(0.08));
    const w_arr = mlx.mlx_array_new_data(w_raw.ptr, &[_]c_int{ k_dim, 2 * hv }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(w_arr);

    const nowMs = struct {
        fn get() f64 {
            var ts: std.c.timespec = undefined;
            _ = std.c.clock_gettime(.MONOTONIC, &ts);
            return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) / 1_000_000.0;
        }
    }.get;

    for (0..2) |_| {
        var ab0 = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_matmul(&ab0, x_arr, w_arr, st));
        try mlx.check(mlx.mlx_array_eval(ab0));
        _ = mlx.mlx_array_free(ab0);
    }
    const t_mlx0 = nowMs();
    for (0..10) |_| {
        var ab1 = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_matmul(&ab1, x_arr, w_arr, st));
        try mlx.check(mlx.mlx_array_eval(ab1));
        _ = mlx.mlx_array_free(ab1);
    }
    const mlx_ms = (nowMs() - t_mlx0) / 10.0;

    const arms = [_]struct { bm: c_int, nsg: c_int, bk: c_int }{
        .{ .bm = 32, .nsg = 4, .bk = 0 },
        .{ .bm = 32, .nsg = 8, .bk = 0 },
        .{ .bm = 64, .nsg = 4, .bk = 0 },
        .{ .bm = 64, .nsg = 8, .bk = 0 },
        .{ .bm = 128, .nsg = 4, .bk = 0 },
        .{ .bm = 128, .nsg = 8, .bk = 0 },
        .{ .bm = 64, .nsg = 8, .bk = 256 },
    };
    var arm_ms: [arms.len]f64 = undefined;
    var best_ms: f64 = mlx_ms;
    for (arms, 0..) |tc, idx| {
        for (0..2) |_| {
            const a0 = try gdnAbPrefillNaxWithCfg(x_arr, w_arr, m_rows, k_dim, hv, tc.bm, tc.nsg, tc.bk, st);
            try mlx.check(mlx.mlx_array_eval(a0));
            _ = mlx.mlx_array_free(a0);
        }
        const t0 = nowMs();
        for (0..10) |_| {
            const a1 = try gdnAbPrefillNaxWithCfg(x_arr, w_arr, m_rows, k_dim, hv, tc.bm, tc.nsg, tc.bk, st);
            try mlx.check(mlx.mlx_array_eval(a1));
            _ = mlx.mlx_array_free(a1);
        }
        arm_ms[idx] = (nowMs() - t0) / 10.0;
        if (arm_ms[idx] < best_ms) best_ms = arm_ms[idx];
    }
    std.debug.print("[gdn-ab-nax M=8192 K=2048 N=64] mlx_matmul={d:.3}ms (30L={d:.1}ms) | BM32(4/8)={d:.3}/{d:.3}ms BM64(4/8)={d:.3}/{d:.3}ms BM128(4/8)={d:.3}/{d:.3}ms BM64_NSG8_BK256={d:.3}ms (best 30L={d:.1}ms)\n", .{
        mlx_ms,    mlx_ms * 30.0,
        arm_ms[0], arm_ms[1],
        arm_ms[2], arm_ms[3],
        arm_ms[4], arm_ms[5],
        arm_ms[6], best_ms * 30.0,
    });
}

fn runAttnPrepAndNormRotParityTests(st: mlx.mlx_stream) !void {
    const alloc = std.heap.c_allocator;
    const hq: c_int = 16;
    const hk: c_int = 2;
    const rd: c_int = 64;
    const n_idx: c_int = 4;
    const idx_hd: c_int = 128;
    const j_stride: c_int = hq * 512 + 2 * hk * 256 + (n_idx + 1) * idx_hd; // 9856
    const eps: f32 = 1e-6;

    const qw_raw = try alloc.alloc(u16, 256);
    defer alloc.free(qw_raw);
    const kw_raw = try alloc.alloc(u16, 256);
    defer alloc.free(kw_raw);
    var prng = std.Random.DefaultPrng.init(0xA880_0001);
    const rnd = prng.random();
    for (qw_raw) |*p| p.* = host.bf16Bits(1.0 + rnd.floatNorm(f32) * 0.2);
    for (kw_raw) |*p| p.* = host.bf16Bits(1.0 + rnd.floatNorm(f32) * 0.2);
    const qw_arr = mlx.mlx_array_new_data(qw_raw.ptr, &[_]c_int{256}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(qw_arr);
    const kw_arr = mlx.mlx_array_new_data(kw_raw.ptr, &[_]c_int{256}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(kw_arr);
    const iqw_raw = try alloc.alloc(u16, @intCast(idx_hd));
    defer alloc.free(iqw_raw);
    for (iqw_raw) |*p| p.* = host.bf16Bits(1.0 + rnd.floatNorm(f32) * 0.2);
    const iqw_arr = mlx.mlx_array_new_data(iqw_raw.ptr, &[_]c_int{idx_hd}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(iqw_arr);

    for ([_]c_int{ 1, 3, 5, 48, 64 }) |seq| {
        const s_u: usize = @intCast(seq);
        const js_u: usize = @intCast(j_stride);
        const j_raw = try alloc.alloc(u16, s_u * js_u);
        defer alloc.free(j_raw);
        for (j_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.5);
        const j_arr = mlx.mlx_array_new_data(j_raw.ptr, &[_]c_int{ seq, j_stride }, 2, .bfloat16);
        defer _ = mlx.mlx_array_free(j_arr);

        const ang_raw = try alloc.alloc(f32, s_u * @as(usize, @intCast(rd)));
        defer alloc.free(ang_raw);
        for (0..s_u) |si| {
            for (0..@as(usize, @intCast(rd)) / 2) |p_i| {
                const theta = @as(f32, @floatFromInt(si + 7)) * 0.1 / @as(f32, @floatFromInt(p_i + 1));
                ang_raw[si * @as(usize, @intCast(rd)) + p_i] = @cos(theta);
                ang_raw[si * @as(usize, @intCast(rd)) + @as(usize, @intCast(rd)) / 2 + p_i] = @sin(theta);
            }
        }
        const ang_arr = mlx.mlx_array_new_data(ang_raw.ptr, &[_]c_int{seq * rd}, 1, .float32);
        defer _ = mlx.mlx_array_free(ang_arr);

        var ap = try attnPrepFromJoined(j_arr, qw_arr, kw_arr, ang_arr, hq, hk, seq, rd, n_idx, idx_hd, true, eps, st);
        defer ap.deinit();

        const oq_got = try alloc.alloc(f32, s_u * @as(usize, @intCast(hq)) * 256);
        defer alloc.free(oq_got);
        const ok_got = try alloc.alloc(f32, s_u * @as(usize, @intCast(hk)) * 256);
        defer alloc.free(ok_got);
        const ov_got = try alloc.alloc(f32, s_u * @as(usize, @intCast(hk)) * 256);
        defer alloc.free(ov_got);
        const okr_got = try alloc.alloc(f32, s_u * @as(usize, @intCast(idx_hd)));
        defer alloc.free(okr_got);
        try evalArrayF32(ap.q_rope, oq_got.len, oq_got, st);
        try evalArrayF32(ap.k_rope, ok_got.len, ok_got, st);
        try evalArrayF32(ap.v_t, ov_got.len, ov_got, st);
        try evalArrayF32(ap.k_raw, okr_got.len, okr_got, st);

        for (0..@as(usize, @intCast(hk))) |hi| {
            for (0..s_u) |si| {
                const v_off = @as(usize, @intCast(hq)) * 512 + @as(usize, @intCast(hk)) * 256 + hi * 256;
                for (0..256) |di| {
                    const ref_v = host.bf16Value(j_raw[si * js_u + v_off + di]);
                    const got_v = ov_got[(hi * s_u + si) * 256 + di];
                    if (got_v != ref_v) return error.ParityTestFailed;
                }
            }
        }
        const kraw_off = @as(usize, @intCast(hq)) * 512 + 2 * @as(usize, @intCast(hk)) * 256 + @as(usize, @intCast(n_idx * idx_hd));
        for (0..s_u) |si| {
            for (0..@as(usize, @intCast(idx_hd))) |di| {
                if (okr_got[si * @as(usize, @intCast(idx_hd)) + di] != host.bf16Value(j_raw[si * js_u + kraw_off + di])) {
                    return error.ParityTestFailed;
                }
            }
        }
        for (0..@as(usize, @intCast(hq))) |hi| {
            for (0..s_u) |si| {
                var sumsq: f32 = 0.0;
                const src = j_raw[si * js_u + hi * 512 ..][0..256];
                for (src) |bv| {
                    const fv = host.bf16Value(bv);
                    sumsq += fv * fv;
                }
                const inv = 1.0 / @sqrt(sumsq / 256.0 + eps);
                var nrm: [256]f32 = undefined;
                for (0..256) |di| {
                    nrm[di] = roundBf16F32(host.bf16Value(qw_raw[di]) * roundBf16F32(host.bf16Value(src[di]) * inv));
                }
                const half = @as(usize, @intCast(rd)) / 2;
                const ar = ang_raw[si * @as(usize, @intCast(rd)) ..];
                for (0..256) |di| {
                    const ref_q = if (di >= @as(usize, @intCast(rd))) nrm[di] else if (di < half) roundBf16F32(nrm[di] * ar[di] - nrm[di + half] * ar[half + di]) else roundBf16F32(nrm[di - half] * ar[di] + nrm[di] * ar[di - half]);
                    const got_q = oq_got[(hi * s_u + si) * 256 + di];
                    if (@abs(got_q - ref_q) > 2e-2 * @max(1.0, @abs(ref_q))) return error.ParityTestFailed;
                }
            }
        }

        if (seq >= 48) {
            var ap_idx = try attnPrepFromJoinedWithIdxQ(j_arr, qw_arr, kw_arr, iqw_arr, ang_arr, hq, hk, seq, rd, n_idx, idx_hd, true, eps, st);
            defer ap_idx.deinit();
            const oqi_got = try alloc.alloc(f32, @as(usize, @intCast(n_idx)) * s_u * @as(usize, @intCast(idx_hd)));
            defer alloc.free(oqi_got);
            try evalArrayF32(ap_idx.q_idx, oqi_got.len, oqi_got, st);
            const idxq_off = @as(usize, @intCast(hq)) * 512 + 2 * @as(usize, @intCast(hk)) * 256;
            const half_iq = @as(usize, @intCast(rd)) / 2;
            for (0..@as(usize, @intCast(n_idx))) |ih| {
                for (0..s_u) |si| {
                    var sumsq: f32 = 0.0;
                    const src = j_raw[si * js_u + idxq_off + ih * @as(usize, @intCast(idx_hd)) ..][0..128];
                    for (src) |bv| {
                        const fv = host.bf16Value(bv);
                        sumsq += fv * fv;
                    }
                    const inv = 1.0 / @sqrt(sumsq / 128.0 + eps);
                    var nrm_i: [128]f32 = undefined;
                    for (0..128) |di| {
                        nrm_i[di] = roundBf16F32(roundBf16F32(host.bf16Value(src[di]) * inv) * host.bf16Value(iqw_raw[di]));
                    }
                    const ar = ang_raw[si * @as(usize, @intCast(rd)) ..];
                    for (0..128) |di| {
                        const ref_i = if (di >= @as(usize, @intCast(rd))) nrm_i[di] else if (di < half_iq) roundBf16F32(nrm_i[di] * ar[di] - nrm_i[di + half_iq] * ar[half_iq + di]) else roundBf16F32(nrm_i[di - half_iq] * ar[di] + nrm_i[di] * ar[di - half_iq]);
                        const got_i = oqi_got[(ih * s_u + si) * 128 + di];
                        if (@abs(got_i - ref_i) > 2e-2 * @max(1.0, @abs(ref_i))) return error.ParityTestFailed;
                    }
                }
            }
            if (seq == 64) {
                const ref_q64 = try alloc.alloc(f32, oq_got.len);
                defer alloc.free(ref_q64);
                const ref_qi64 = try alloc.alloc(f32, oqi_got.len);
                defer alloc.free(ref_qi64);
                try evalArrayF32(ap_idx.q_rope, ref_q64.len, ref_q64, st);
                @memcpy(ref_qi64, oqi_got);
                const got_q64 = try alloc.alloc(f32, ref_q64.len);
                defer alloc.free(got_q64);
                const got_qi64 = try alloc.alloc(f32, ref_qi64.len);
                defer alloc.free(got_qi64);
                for (0..8) |_| {
                    var ap_rep = try attnPrepFromJoinedWithIdxQ(j_arr, qw_arr, kw_arr, iqw_arr, ang_arr, hq, hk, seq, rd, n_idx, idx_hd, true, eps, st);
                    defer ap_rep.deinit();
                    try evalArrayF32(ap_rep.q_rope, got_q64.len, got_q64, st);
                    try evalArrayF32(ap_rep.q_idx, got_qi64.len, got_qi64, st);
                    for (ref_q64, got_q64) |rv, gv| if (@as(u32, @bitCast(rv)) != @as(u32, @bitCast(gv))) return error.ParityTestFailed;
                    for (ref_qi64, got_qi64) |rv, gv| if (@as(u32, @bitCast(rv)) != @as(u32, @bitCast(gv))) return error.ParityTestFailed;
                }
            }
        }
    }

    // Check rmsNormRotH256 on [1, 2048] and [1, 8192] -> [4, 2048] up to M=64 (+ 8x determinism at M=64)
    for ([_]struct { nd: c_int, rd: c_int, m: c_int }{
        .{ .nd = 2048, .rd = 2048, .m = 1 },
        .{ .nd = 8192, .rd = 2048, .m = 1 },
        .{ .nd = 8192, .rd = 2048, .m = 3 },
        .{ .nd = 2048, .rd = 2048, .m = 48 },
        .{ .nd = 2048, .rd = 2048, .m = 64 },
    }) |tc| {
        const m_u: usize = @intCast(tc.m);
        const nd_u: usize = @intCast(tc.nd);
        const rd_u: usize = @intCast(tc.rd);
        const x_raw = try alloc.alloc(u16, m_u * nd_u);
        defer alloc.free(x_raw);
        const nw_raw = try alloc.alloc(u16, nd_u);
        defer alloc.free(nw_raw);
        for (x_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.5);
        for (nw_raw) |*p| p.* = host.bf16Bits(1.0 + rnd.floatNorm(f32) * 0.2);

        const x_arr = mlx.mlx_array_new_data(x_raw.ptr, &[_]c_int{ tc.m, tc.nd }, 2, .bfloat16);
        defer _ = mlx.mlx_array_free(x_arr);
        const nw_arr = mlx.mlx_array_new_data(nw_raw.ptr, &[_]c_int{tc.nd}, 1, .bfloat16);
        defer _ = mlx.mlx_array_free(nw_arr);

        const got_arr = try rmsNormRotH256(x_arr, nw_arr, tc.nd, tc.rd, tc.m, eps, .bfloat16, st);
        defer _ = mlx.mlx_array_free(got_arr);

        const got = try alloc.alloc(f32, m_u * nd_u);
        defer alloc.free(got);
        try evalArrayF32(got_arr, got.len, got, st);

        var dot: f64 = 0.0;
        var na: f64 = 0.0;
        var nb: f64 = 0.0;
        for (0..m_u) |mi| {
            var sum_sq: f64 = 0.0;
            for (0..nd_u) |di| {
                const xv: f64 = host.bf16Value(x_raw[mi * nd_u + di]);
                sum_sq += xv * xv;
            }
            const inv: f64 = 1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(nd_u)) + @as(f64, eps));
            const n_rows_per_m = nd_u / rd_u;
            for (0..n_rows_per_m) |ri| {
                const n_blk = rd_u / 256;
                for (0..n_blk) |bi| {
                    var buf: [256]f64 = undefined;
                    for (0..256) |di| {
                        const idx = mi * nd_u + ri * rd_u + bi * 256 + di;
                        const xv: f64 = host.bf16Value(x_raw[idx]);
                        const wv: f64 = host.bf16Value(nw_raw[ri * rd_u + bi * 256 + di]);
                        const n_bf: f64 = host.bf16Value(host.bf16Bits(@floatCast(xv * inv)));
                        const p_bf: f64 = host.bf16Value(host.bf16Bits(@floatCast(n_bf * wv)));
                        const sgn: f64 = if (sign_lut.splitmixSignBit(@intCast(bi * 256 + di)) != 0) -1.0 else 1.0;
                        buf[di] = p_bf * sgn;
                    }
                    fwht256InPlace(&buf);
                    for (0..256) |di| {
                        const gv: f64 = got[mi * nd_u + ri * rd_u + bi * 256 + di];
                        const rv: f64 = buf[di];
                        dot += gv * rv;
                        na += gv * gv;
                        nb += rv * rv;
                    }
                }
            }
        }
        const cos = dot / (@sqrt(na * nb) + 1e-30);
        if (cos < 0.99999) {
            std.debug.print("gpu-nax epilogue rmsNormRotH256 ND={d} RD={d} M={d}: cos={d:.6} -> FAIL\n", .{ tc.nd, tc.rd, tc.m, cos });
            return error.ParityTestFailed;
        }
        if (tc.m == 64) {
            const got_rep = try alloc.alloc(f32, got.len);
            defer alloc.free(got_rep);
            for (0..8) |_| {
                const r_arr = try rmsNormRotH256(x_arr, nw_arr, tc.nd, tc.rd, tc.m, eps, .bfloat16, st);
                defer _ = mlx.mlx_array_free(r_arr);
                try evalArrayF32(r_arr, got_rep.len, got_rep, st);
                for (got, got_rep) |rv, gv| if (@as(u32, @bitCast(rv)) != @as(u32, @bitCast(gv))) return error.ParityTestFailed;
            }
        }
    }
    std.debug.print("gpu-nax epilogue: attnPrepFromJoined(M<=64+8x) + rmsNormRotH256(M<=64+8x) parity -> ok\n", .{});

    // Check attnGateMulRot parity at M=24,32,48,64 vs 4x M=6..16 slices (max_diff == 0.0) + 8x determinism at M=64
    for ([_]c_int{ 24, 32, 48, 64 }) |m_att| {
        const quarter_m: c_int = @divExact(m_att, 4);
        const hq_u: usize = @intCast(hq);
        const m_u: usize = @intCast(m_att);
        const js_u: usize = @intCast(j_stride);
        const a_raw = try alloc.alloc(u16, hq_u * m_u * 256);
        defer alloc.free(a_raw);
        for (a_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.4);
        const a_arr = mlx.mlx_array_new_data(a_raw.ptr, &[_]c_int{ 1, hq, m_att, 256 }, 4, .bfloat16);
        defer _ = mlx.mlx_array_free(a_arr);

        const q_raw = try alloc.alloc(u16, m_u * js_u);
        defer alloc.free(q_raw);
        for (q_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.4);
        const q_arr = mlx.mlx_array_new_data(q_raw.ptr, &[_]c_int{ m_att, j_stride }, 2, .bfloat16);
        defer _ = mlx.mlx_array_free(q_arr);

        const rot_full = try attnGateMulRot(a_arr, q_arr, hq, m_att, j_stride, .bfloat16, st);
        defer _ = mlx.mlx_array_free(rot_full);

        var rot_slices: [4]mlx.mlx_array = undefined;
        for (0..4) |si| {
            const lo: c_int = @as(c_int, @intCast(si)) * quarter_m;
            const hi: c_int = lo + quarter_m;
            var a_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(a_sl);
            try mlx.check(mlx.mlx_slice(&a_sl, a_arr, &.{ 0, 0, lo, 0 }, 4, &.{ 1, hq, hi, 256 }, 4, &.{ 1, 1, 1, 1 }, 4, st));
            var a_slc = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(a_slc);
            try mlx.check(mlx.mlx_contiguous(&a_slc, a_sl, false, st));

            var q_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_sl);
            try mlx.check(mlx.mlx_slice(&q_sl, q_arr, &.{ lo, 0 }, 2, &.{ hi, j_stride }, 2, &.{ 1, 1 }, 2, st));
            var q_slc = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_slc);
            try mlx.check(mlx.mlx_contiguous(&q_slc, q_sl, false, st));

            rot_slices[si] = try attnGateMulRot(a_slc, q_slc, hq, quarter_m, j_stride, .bfloat16, st);
        }
        defer for (0..4) |si| {
            _ = mlx.mlx_array_free(rot_slices[si]);
        };

        const rv = mlx.mlx_vector_array_new_data(&rot_slices, 4);
        defer _ = mlx.mlx_vector_array_free(rv);
        var rot_ref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rot_ref);
        try mlx.check(mlx.mlx_concatenate_axis(&rot_ref, rv, 0, st));

        const tot_len: usize = m_u * hq_u * 256;
        const got_f = try alloc.alloc(f32, tot_len);
        defer alloc.free(got_f);
        const ref_f = try alloc.alloc(f32, tot_len);
        defer alloc.free(ref_f);
        try evalArrayF32(rot_full, tot_len, got_f, st);
        try evalArrayF32(rot_ref, tot_len, ref_f, st);
        var max_diff: f32 = 0.0;
        for (got_f, ref_f) |gv, rfv| {
            if (!std.math.isFinite(gv) or !std.math.isFinite(rfv)) return error.ParityTestFailed;
            max_diff = @max(max_diff, @abs(gv - rfv));
        }
        if (max_diff > 0.0) {
            std.debug.print("gpu-nax epilogue attnGateMulRot M={d}: max_diff={e:.3} -> FAIL\n", .{ m_att, max_diff });
            return error.ParityTestFailed;
        }
        if (m_att == 64) {
            const rep_f = try alloc.alloc(f32, tot_len);
            defer alloc.free(rep_f);
            for (0..8) |_| {
                const rot_r = try attnGateMulRot(a_arr, q_arr, hq, m_att, j_stride, .bfloat16, st);
                defer _ = mlx.mlx_array_free(rot_r);
                try evalArrayF32(rot_r, tot_len, rep_f, st);
                for (got_f, rep_f) |rv_f, gv_f| if (@as(u32, @bitCast(rv_f)) != @as(u32, @bitCast(gv_f))) return error.ParityTestFailed;
            }
        }
    }
    std.debug.print("gpu-nax epilogue: attnGateMulRot conc parity (M=24,32,48,64 + 8x det, max_diff=0.0) -> ok\n", .{});

    // Check gdnNormGateRot parity at M=48,64 vs 4x M=12,16 slices (max_diff == 0.0) + 8x determinism at M=64
    {
        const hv_g: c_int = 8;
        const dv_g: c_int = 128;
        const z_off_g: c_int = 2560;
        const z_stride_g: c_int = z_off_g + hv_g * dv_g;
        const nw_g_raw = try alloc.alloc(u16, @intCast(dv_g));
        defer alloc.free(nw_g_raw);
        for (nw_g_raw) |*p| p.* = host.bf16Bits(1.0 + rnd.floatNorm(f32) * 0.25);
        const nw_g_arr = mlx.mlx_array_new_data(nw_g_raw.ptr, &[_]c_int{dv_g}, 1, .bfloat16);
        defer _ = mlx.mlx_array_free(nw_g_arr);

        for ([_]c_int{ 48, 64 }) |m_gdn| {
            const quarter_m: c_int = @divExact(m_gdn, 4);
            const m_u: usize = @intCast(m_gdn);
            const hv_u: usize = @intCast(hv_g);
            const dv_u: usize = @intCast(dv_g);
            const zs_u: usize = @intCast(z_stride_g);
            const y_raw = try alloc.alloc(u16, m_u * hv_u * dv_u);
            defer alloc.free(y_raw);
            for (y_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.4);
            const y_arr = mlx.mlx_array_new_data(y_raw.ptr, &[_]c_int{ 1, m_gdn, hv_g, dv_g }, 4, .bfloat16);
            defer _ = mlx.mlx_array_free(y_arr);

            const z_raw = try alloc.alloc(u16, m_u * zs_u);
            defer alloc.free(z_raw);
            for (z_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.4);
            const z_arr = mlx.mlx_array_new_data(z_raw.ptr, &[_]c_int{ m_gdn, z_stride_g }, 2, .bfloat16);
            defer _ = mlx.mlx_array_free(z_arr);

            const rot_full = try gdnNormGateRot(y_arr, z_arr, z_off_g, z_stride_g, nw_g_arr, eps, hv_g, dv_g, m_gdn, .bfloat16, st);
            defer _ = mlx.mlx_array_free(rot_full);

            var rot_slices: [4]mlx.mlx_array = undefined;
            for (0..4) |si| {
                const lo: c_int = @as(c_int, @intCast(si)) * quarter_m;
                const hi: c_int = lo + quarter_m;
                var y_sl = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(y_sl);
                try mlx.check(mlx.mlx_slice(&y_sl, y_arr, &.{ 0, lo, 0, 0 }, 4, &.{ 1, hi, hv_g, dv_g }, 4, &.{ 1, 1, 1, 1 }, 4, st));
                var y_slc = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(y_slc);
                try mlx.check(mlx.mlx_contiguous(&y_slc, y_sl, false, st));

                var z_sl = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(z_sl);
                try mlx.check(mlx.mlx_slice(&z_sl, z_arr, &.{ lo, 0 }, 2, &.{ hi, z_stride_g }, 2, &.{ 1, 1 }, 2, st));
                var z_slc = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(z_slc);
                try mlx.check(mlx.mlx_contiguous(&z_slc, z_sl, false, st));

                rot_slices[si] = try gdnNormGateRot(y_slc, z_slc, z_off_g, z_stride_g, nw_g_arr, eps, hv_g, dv_g, quarter_m, .bfloat16, st);
            }
            defer for (0..4) |si| {
                _ = mlx.mlx_array_free(rot_slices[si]);
            };

            const rv = mlx.mlx_vector_array_new_data(&rot_slices, 4);
            defer _ = mlx.mlx_vector_array_free(rv);
            var rot_ref = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(rot_ref);
            try mlx.check(mlx.mlx_concatenate_axis(&rot_ref, rv, 0, st));

            const tot_len: usize = m_u * hv_u * dv_u;
            const got_f = try alloc.alloc(f32, tot_len);
            defer alloc.free(got_f);
            const ref_f = try alloc.alloc(f32, tot_len);
            defer alloc.free(ref_f);
            try evalArrayF32(rot_full, tot_len, got_f, st);
            try evalArrayF32(rot_ref, tot_len, ref_f, st);
            for (got_f, ref_f) |gv, rfv| {
                if (!std.math.isFinite(gv) or !std.math.isFinite(rfv) or gv != rfv) return error.ParityTestFailed;
            }
            if (m_gdn == 64) {
                const rep_f = try alloc.alloc(f32, tot_len);
                defer alloc.free(rep_f);
                for (0..8) |_| {
                    const rot_r = try gdnNormGateRot(y_arr, z_arr, z_off_g, z_stride_g, nw_g_arr, eps, hv_g, dv_g, m_gdn, .bfloat16, st);
                    defer _ = mlx.mlx_array_free(rot_r);
                    try evalArrayF32(rot_r, tot_len, rep_f, st);
                    for (got_f, rep_f) |rv_f, gv_f| if (@as(u32, @bitCast(rv_f)) != @as(u32, @bitCast(gv_f))) return error.ParityTestFailed;
                }
            }
        }
        std.debug.print("gpu-nax epilogue: gdnNormGateRot conc parity (M=48,64 + 8x det, max_diff=0.0) -> ok\n", .{});
    }
}

fn fillTreeTable(parents: []const i32, out: []i32) void {
    const n = parents.len;
    @memcpy(out[0..n], parents);
    @memset(out[5 * n ..], 0);
    for (parents, 0..) |p, t| {
        if (p >= 0 and p != @as(i32, @intCast(t)) - 1) out[5 * n + @as(usize, @intCast(p))] = 1;
    }
    for (0..n) |t| {
        var depth: i32 = 0;
        var r: i32 = @intCast(t);
        while (parents[@intCast(r)] >= 0) : (r = parents[@intCast(r)]) depth += 1;
        for (0..4) |tap| {
            const up: i32 = 3 - @as(i32, @intCast(tap));
            const dd = depth - up;
            if (dd < 0) {
                out[n + t * 4 + tap] = dd + 3;
                continue;
            }
            var a: i32 = @intCast(t);
            var steps = up;
            while (steps > 0) : (steps -= 1) a = parents[@intCast(a)];
            out[n + t * 4 + tap] = 3 + a;
        }
    }
}

fn roundBf16F32(v: f32) f32 {
    return host.bf16Value(host.bf16Bits(v));
}

fn evalArrayF32(arr: mlx.mlx_array, len: usize, buf: []f32, st: mlx.mlx_stream) !void {
    var f32_tmp = mlx.mlx_array{ .ctx = null };
    defer if (f32_tmp.ctx != null) {
        _ = mlx.mlx_array_free(f32_tmp);
    };
    const src = if (mlx.mlx_array_dtype(arr) == .float32) arr else blk_cast: {
        f32_tmp = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&f32_tmp, arr, .float32, st));
        break :blk_cast f32_tmp;
    };
    try mlx.check(mlx.mlx_array_eval(src));
    const ptr = mlx.mlx_array_data_float32(src) orelse return error.ParityTestFailed;
    @memcpy(buf[0..len], ptr[0..len]);
}

fn checkGdnVerifyTreeCase(
    parents: []const i32,
    is_linear: bool,
    qkv_stride: c_int,
    ssm_dt: mlx.mlx_dtype,
    seed: u64,
    st: mlx.mlx_stream,
) !void {
    const alloc = std.heap.c_allocator;
    const hk: c_int = 2;
    const hv: c_int = 8;
    const dk: c_int = 128;
    const dv: c_int = 128;
    const t_len: c_int = @intCast(parents.len);
    const t_u: usize = @intCast(t_len);
    const hk_u: usize = @intCast(hk);
    const hv_u: usize = @intCast(hv);
    const dk_u: usize = @intCast(dk);
    const dv_u: usize = @intCast(dv);
    const c_dim: c_int = 2 * hk * dk + hv * dv;
    const c_u: usize = @intCast(c_dim);
    const qs_u: usize = @intCast(qkv_stride);

    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();

    const j_raw = try alloc.alloc(u16, t_u * qs_u);
    defer alloc.free(j_raw);
    const qkv_tight_raw = try alloc.alloc(u16, t_u * c_u);
    defer alloc.free(qkv_tight_raw);
    const a_raw = try alloc.alloc(u16, t_u * hv_u);
    defer alloc.free(a_raw);
    const b_raw = try alloc.alloc(u16, t_u * hv_u);
    defer alloc.free(b_raw);
    const cs_raw = try alloc.alloc(u16, 3 * c_u);
    defer alloc.free(cs_raw);
    const cw_raw = try alloc.alloc(u16, c_u * 4);
    defer alloc.free(cw_raw);
    const alog_raw = try alloc.alloc(u16, hv_u);
    defer alloc.free(alog_raw);
    const dtb_raw = try alloc.alloc(u16, hv_u);
    defer alloc.free(dtb_raw);
    const ssm_f32 = try alloc.alloc(f32, hv_u * dv_u * dk_u);
    defer alloc.free(ssm_f32);
    const ssm_bf16 = try alloc.alloc(u16, hv_u * dv_u * dk_u);
    defer alloc.free(ssm_bf16);

    for (j_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.5);
    for (0..t_u) |ti| {
        @memcpy(qkv_tight_raw[ti * c_u ..][0..c_u], j_raw[ti * qs_u ..][0..c_u]);
    }
    for (a_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 2.0);
    for (b_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 2.0);
    for (cs_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.5);
    for (cw_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.3);
    for (alog_raw) |*p| p.* = host.bf16Bits(-0.5 + rnd.floatNorm(f32) * 0.4);
    for (dtb_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.5);
    for (ssm_f32, ssm_bf16) |*pf, *pb| {
        const val = rnd.floatNorm(f32) * 0.25;
        pb.* = host.bf16Bits(val);
        pf.* = if (ssm_dt == .bfloat16) host.bf16Value(pb.*) else val;
    }

    const q_sc_bits = host.bf16Bits(1.0 / 128.0);
    const k_sc_bits = host.bf16Bits(1.0 / @sqrt(128.0));
    const q_sc_val = host.bf16Value(q_sc_bits);
    const k_sc_val = host.bf16Value(k_sc_bits);

    const j_arr = mlx.mlx_array_new_data(j_raw.ptr, &[_]c_int{ 1, t_len, qkv_stride }, 3, .bfloat16);
    defer _ = mlx.mlx_array_free(j_arr);
    const qkv_tight_arr = mlx.mlx_array_new_data(qkv_tight_raw.ptr, &[_]c_int{ 1, t_len, c_dim }, 3, .bfloat16);
    defer _ = mlx.mlx_array_free(qkv_tight_arr);
    const a_arr = mlx.mlx_array_new_data(a_raw.ptr, &[_]c_int{ 1, t_len, hv }, 3, .bfloat16);
    defer _ = mlx.mlx_array_free(a_arr);
    const b_arr = mlx.mlx_array_new_data(b_raw.ptr, &[_]c_int{ 1, t_len, hv }, 3, .bfloat16);
    defer _ = mlx.mlx_array_free(b_arr);
    const cs_arr = mlx.mlx_array_new_data(cs_raw.ptr, &[_]c_int{ 1, 3, c_dim }, 3, .bfloat16);
    defer _ = mlx.mlx_array_free(cs_arr);
    const cw_arr = mlx.mlx_array_new_data(cw_raw.ptr, &[_]c_int{ c_dim, 4, 1 }, 3, .bfloat16);
    defer _ = mlx.mlx_array_free(cw_arr);
    const alog_arr = mlx.mlx_array_new_data(alog_raw.ptr, &[_]c_int{hv}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(alog_arr);
    const dtb_arr = mlx.mlx_array_new_data(dtb_raw.ptr, &[_]c_int{hv}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(dtb_arr);
    const ssm_arr = if (ssm_dt == .bfloat16)
        mlx.mlx_array_new_data(ssm_bf16.ptr, &[_]c_int{ 1, hv, dv, dk }, 4, .bfloat16)
    else
        mlx.mlx_array_new_data(ssm_f32.ptr, &[_]c_int{ 1, hv, dv, dk }, 4, .float32);
    defer _ = mlx.mlx_array_free(ssm_arr);

    const qs_arr = mlx.mlx_array_new_data(&q_sc_bits, &[_]c_int{}, 0, .bfloat16);
    defer _ = mlx.mlx_array_free(qs_arr);
    const ks_arr = mlx.mlx_array_new_data(&k_sc_bits, &[_]c_int{}, 0, .bfloat16);
    defer _ = mlx.mlx_array_free(ks_arr);

    const tab_buf = try alloc.alloc(i32, 6 * t_u);
    defer alloc.free(tab_buf);
    fillTreeTable(parents, tab_buf);
    const tab_arr = mlx.mlx_array_new_data(tab_buf.ptr, &[_]c_int{6 * t_len}, 1, .int32);
    defer _ = mlx.mlx_array_free(tab_arr);

    var out_strided = try gdnVerifyTreeStrided(
        j_arr,
        a_arr,
        b_arr,
        cs_arr,
        ssm_arr,
        cw_arr,
        alog_arr,
        dtb_arr,
        qs_arr,
        ks_arr,
        tab_arr,
        hk,
        hv,
        dk,
        dv,
        t_len,
        is_linear,
        st,
    );
    defer out_strided.deinit();

    // 1. Strided vs unstrided j_all + !is_linear cross-check and packed ab_in cross-check must be bit-identical.
    var out_tight = try gdnVerifyTreeStrided(
        qkv_tight_arr,
        a_arr,
        b_arr,
        cs_arr,
        ssm_arr,
        cw_arr,
        alog_arr,
        dtb_arr,
        qs_arr,
        ks_arr,
        tab_arr,
        hk,
        hv,
        dk,
        dv,
        t_len,
        false,
        st,
    );
    defer out_tight.deinit();

    const ab_raw = try alloc.alloc(u16, t_u * 2 * hv_u);
    defer alloc.free(ab_raw);
    for (0..t_u) |ti| {
        @memcpy(ab_raw[ti * 2 * hv_u ..][0..hv_u], a_raw[ti * hv_u ..][0..hv_u]);
        @memcpy(ab_raw[ti * 2 * hv_u + hv_u ..][0..hv_u], b_raw[ti * hv_u ..][0..hv_u]);
    }
    const ab_arr = mlx.mlx_array_new_data(ab_raw.ptr, &[_]c_int{ 1, t_len, 2 * hv }, 3, .bfloat16);
    defer _ = mlx.mlx_array_free(ab_arr);
    var out_packed = try gdnVerifyTreePackedAb(
        j_arr,
        ab_arr,
        cs_arr,
        ssm_arr,
        cw_arr,
        alog_arr,
        dtb_arr,
        qs_arr,
        ks_arr,
        tab_arr,
        hk,
        hv,
        dk,
        dv,
        t_len,
        is_linear,
        st,
    );
    defer out_packed.deinit();

    const y_len = t_u * hv_u * dv_u;
    const ci_len = (3 + t_u) * c_u;
    const k_len = t_u * hk_u * dk_u;
    const v_len = t_u * hv_u * dv_u;
    const gb_len = t_u * hv_u * 2;

    const y_s = try alloc.alloc(f32, y_len);
    defer alloc.free(y_s);
    const y_t = try alloc.alloc(f32, y_len);
    defer alloc.free(y_t);
    const y_p = try alloc.alloc(f32, y_len);
    defer alloc.free(y_p);
    try evalArrayF32(out_strided.y, y_len, y_s, st);
    try evalArrayF32(out_tight.y, y_len, y_t, st);
    try evalArrayF32(out_packed.y, y_len, y_p, st);
    for (y_s, y_t) |a_v, b_v| {
        if (@as(u32, @bitCast(a_v)) != @as(u32, @bitCast(b_v))) return error.ParityTestFailed;
    }
    for (y_s, y_p) |a_v, b_v| {
        if (@as(u32, @bitCast(a_v)) != @as(u32, @bitCast(b_v))) return error.ParityTestFailed;
    }

    const ci_s = try alloc.alloc(f32, ci_len);
    defer alloc.free(ci_s);
    try evalArrayF32(out_strided.conv_input, ci_len, ci_s, st);
    for (0..3) |ri| {
        for (0..c_u) |ci| {
            if (ci_s[ri * c_u + ci] != host.bf16Value(cs_raw[ri * c_u + ci])) return error.ParityTestFailed;
        }
    }
    for (0..t_u) |ti| {
        for (0..c_u) |ci| {
            if (ci_s[(3 + ti) * c_u + ci] != host.bf16Value(j_raw[ti * qs_u + ci])) return error.ParityTestFailed;
        }
    }

    // 2. Serial CPU reference over each node's ancestor path.
    const k_s = try alloc.alloc(f32, k_len);
    defer alloc.free(k_s);
    const v_s = try alloc.alloc(f32, v_len);
    defer alloc.free(v_s);
    const gb_s = try alloc.alloc(f32, gb_len);
    defer alloc.free(gb_s);
    try evalArrayF32(out_strided.k, k_len, k_s, st);
    try evalArrayF32(out_strided.v, v_len, v_s, st);
    try evalArrayF32(out_strided.gb, gb_len, gb_s, st);

    const q_ref = try alloc.alloc(f32, k_len);
    defer alloc.free(q_ref);
    const k_ref = try alloc.alloc(f32, k_len);
    defer alloc.free(k_ref);
    const v_ref = try alloc.alloc(f32, v_len);
    defer alloc.free(v_ref);
    const gb_ref = try alloc.alloc(f32, gb_len);
    defer alloc.free(gb_ref);

    for (0..t_u) |ti| {
        for (0..2 * hk_u + hv_u) |head_i| {
            const comp: usize = if (head_i < hk_u) 0 else if (head_i < 2 * hk_u) 1 else 2;
            const h_i: usize = if (comp == 0) head_i else if (comp == 1) head_i - hk_u else head_i - 2 * hk_u;
            const cb: usize = if (comp == 0) h_i * dk_u else if (comp == 1) hk_u * dk_u + h_i * dk_u else 2 * hk_u * dk_u + h_i * dv_u;
            var act_buf: [128]f32 = undefined;
            var sumsq: f32 = 0.0;
            for (0..128) |di| {
                const ch = cb + di;
                var acc: f32 = 0.0;
                for (0..4) |tap| {
                    const w_idx: usize = @intCast(tab_buf[t_u + ti * 4 + tap]);
                    const xv = if (w_idx < 3) host.bf16Value(cs_raw[w_idx * c_u + ch]) else host.bf16Value(j_raw[(w_idx - 3) * qs_u + ch]);
                    acc += xv * host.bf16Value(cw_raw[ch * 4 + tap]);
                }
                const conv = roundBf16F32(acc);
                const sy = roundBf16F32(1.0 / (1.0 + @exp(@abs(conv))));
                const sig = if (conv < 0.0) sy else roundBf16F32(1.0 - sy);
                const act = roundBf16F32(conv * sig);
                act_buf[di] = act;
                sumsq += act * act;
            }
            if (comp < 2) {
                const inv = 1.0 / @sqrt(sumsq / 128.0 + 1e-6);
                const sc_v = if (comp == 0) q_sc_val else k_sc_val;
                const dst = (if (comp == 0) q_ref else k_ref)[(ti * hk_u + h_i) * dk_u ..][0..dk_u];
                for (0..128) |di| {
                    dst[di] = roundBf16F32(sc_v * roundBf16F32(act_buf[di] * inv));
                }
            } else {
                const dst_v = v_ref[(ti * hv_u + h_i) * dv_u ..][0..dv_u];
                @memcpy(dst_v, &act_buf);
                const ea = @exp(host.bf16Value(alog_raw[h_i]));
                const bv = host.bf16Value(b_raw[ti * hv_u + h_i]);
                const by = roundBf16F32(1.0 / (1.0 + @exp(@abs(bv))));
                const bsig = if (bv < 0.0) by else roundBf16F32(1.0 - by);
                const av = host.bf16Value(a_raw[ti * hv_u + h_i]);
                const dtv = host.bf16Value(dtb_raw[h_i]);
                const apd = av + dtv;
                const sp = @log(1.0 + @exp(apd));
                const g_val = @exp(-(ea * sp));
                gb_ref[(ti * hv_u + h_i) * 2 + 0] = g_val;
                gb_ref[(ti * hv_u + h_i) * 2 + 1] = bsig;
            }
        }
    }

    // Check prework parity (k, v, gb).
    for (k_s, k_ref, 0..) |gv, rv, idx| {
        if (@abs(gv - rv) > 2e-2 * @max(1.0, @abs(rv))) {
            std.debug.print("k mismatch at {d}: got={d} ref={d}\n", .{ idx, gv, rv });
            return error.ParityTestFailed;
        }
    }
    for (v_s, v_ref, 0..) |gv, rv, idx| {
        if (@abs(gv - rv) > 2e-2 * @max(1.0, @abs(rv))) {
            std.debug.print("v mismatch at {d}: got={d} ref={d}\n", .{ idx, gv, rv });
            return error.ParityTestFailed;
        }
    }
    for (gb_s, gb_ref, 0..) |gv, rv, idx| {
        if (@abs(gv - rv) > 2e-2 * @max(1.0, @abs(rv))) {
            std.debug.print("gb mismatch at {d}: got={d} ref={d}\n", .{ idx, gv, rv });
            return error.ParityTestFailed;
        }
    }

    // Check recurrence y parity against serial reference using the GPU's exact prework tensors.
    const grp = hv_u / hk_u;
    const state_hist = try alloc.alloc(f32, t_u * hv_u * dv_u * dk_u);
    defer alloc.free(state_hist);
    const cur_st = try alloc.alloc(f32, dv_u * dk_u);
    defer alloc.free(cur_st);

    var err_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    for (0..hv_u) |hi| {
        const hki = hi / grp;
        for (0..t_u) |ti| {
            const p = parents[ti];
            if (p < 0) {
                @memcpy(cur_st, ssm_f32[hi * dv_u * dk_u ..][0 .. dv_u * dk_u]);
            } else {
                const p_u: usize = @intCast(p);
                @memcpy(cur_st, state_hist[(p_u * hv_u + hi) * dv_u * dk_u ..][0 .. dv_u * dk_u]);
            }
            const g_val = gb_s[(ti * hv_u + hi) * 2 + 0];
            const beta_val = gb_s[(ti * hv_u + hi) * 2 + 1];
            const kk = k_s[(ti * hk_u + hki) * dk_u ..][0..dk_u];
            const qq = q_ref[(ti * hk_u + hki) * dk_u ..][0..dk_u];
            const vv = v_s[(ti * hv_u + hi) * dv_u ..][0..dv_u];
            for (0..dv_u) |dvi| {
                const row = cur_st[dvi * dk_u ..][0..dk_u];
                var kv_mem: f32 = 0.0;
                for (0..dk_u) |dki| {
                    row[dki] *= g_val;
                    kv_mem += row[dki] * kk[dki];
                }
                const delta = (vv[dvi] - kv_mem) * beta_val;
                var out_v: f32 = 0.0;
                for (0..dk_u) |dki| {
                    row[dki] += kk[dki] * delta;
                    out_v += row[dki] * qq[dki];
                }
                const ref_y = roundBf16F32(out_v);
                const got_y = y_s[(ti * hv_u + hi) * dv_u + dvi];
                const d = @as(f64, got_y) - @as(f64, ref_y);
                err_sq += d * d;
                ref_sq += @as(f64, ref_y) * @as(f64, ref_y);
                for (0..dk_u) |dki| {
                    if (ssm_dt == .bfloat16) row[dki] = roundBf16F32(row[dki]);
                }
            }
            @memcpy(state_hist[(ti * hv_u + hi) * dv_u * dk_u ..][0 .. dv_u * dk_u], cur_st);
        }
    }
    const rel_l2 = if (ref_sq > 0.0) @sqrt(err_sq / ref_sq) else @sqrt(err_sq);
    if (rel_l2 > 2e-2) {
        std.debug.print("gpu-nax epilogue gdnVerifyTreeStrided T={d} linear={} st={d}: rel_l2={e:.3} -> FAIL\n", .{
            t_len, is_linear, @backingInt(ssm_dt), rel_l2,
        });
        return error.ParityTestFailed;
    }

    // 3. Branching tree path-exactness check: each node's row must be bit-identical to linear path replay.
    if (!is_linear and t_len > 1) {
        for (0..t_u) |node| {
            var rev_path: [16]usize = undefined;
            var plen: usize = 0;
            var cur: i32 = @intCast(node);
            while (cur >= 0) : (cur = parents[@intCast(cur)]) {
                rev_path[plen] = @intCast(cur);
                plen += 1;
            }
            const path_t: c_int = @intCast(plen);
            const pj_raw = try alloc.alloc(u16, plen * qs_u);
            defer alloc.free(pj_raw);
            const pa_raw = try alloc.alloc(u16, plen * hv_u);
            defer alloc.free(pa_raw);
            const pb_raw = try alloc.alloc(u16, plen * hv_u);
            defer alloc.free(pb_raw);
            const p_par = try alloc.alloc(i32, plen);
            defer alloc.free(p_par);
            const p_tab = try alloc.alloc(i32, 6 * plen);
            defer alloc.free(p_tab);
            for (0..plen) |pi| {
                const src_t = rev_path[plen - 1 - pi];
                @memcpy(pj_raw[pi * qs_u ..][0..qs_u], j_raw[src_t * qs_u ..][0..qs_u]);
                @memcpy(pa_raw[pi * hv_u ..][0..hv_u], a_raw[src_t * hv_u ..][0..hv_u]);
                @memcpy(pb_raw[pi * hv_u ..][0..hv_u], b_raw[src_t * hv_u ..][0..hv_u]);
                p_par[pi] = @as(i32, @intCast(pi)) - 1;
            }
            fillTreeTable(p_par, p_tab);
            const pj_arr = mlx.mlx_array_new_data(pj_raw.ptr, &[_]c_int{ 1, path_t, qkv_stride }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(pj_arr);
            const pa_arr = mlx.mlx_array_new_data(pa_raw.ptr, &[_]c_int{ 1, path_t, hv }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(pa_arr);
            const pb_arr = mlx.mlx_array_new_data(pb_raw.ptr, &[_]c_int{ 1, path_t, hv }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(pb_arr);
            const ptab_arr = mlx.mlx_array_new_data(p_tab.ptr, &[_]c_int{6 * path_t}, 1, .int32);
            defer _ = mlx.mlx_array_free(ptab_arr);

            var path_out = try gdnVerifyTreeStrided(
                pj_arr,
                pa_arr,
                pb_arr,
                cs_arr,
                ssm_arr,
                cw_arr,
                alog_arr,
                dtb_arr,
                qs_arr,
                ks_arr,
                ptab_arr,
                hk,
                hv,
                dk,
                dv,
                path_t,
                true,
                st,
            );
            defer path_out.deinit();

            const py = try alloc.alloc(f32, plen * hv_u * dv_u);
            defer alloc.free(py);
            try evalArrayF32(path_out.y, plen * hv_u * dv_u, py, st);
            const node_slice = y_s[node * hv_u * dv_u ..][0 .. hv_u * dv_u];
            const path_last = py[(plen - 1) * hv_u * dv_u ..][0 .. hv_u * dv_u];
            for (node_slice, path_last) |a_v, b_v| {
                if (@as(u32, @bitCast(a_v)) != @as(u32, @bitCast(b_v))) return error.ParityTestFailed;
            }
        }
    }
}

fn runGdnVerifyTreeParityTests(st: mlx.mlx_stream) !void {
    const lin1 = [_]i32{-1};
    const lin3 = [_]i32{ -1, 0, 1 };
    const tree5 = [_]i32{ -1, 0, 0, 1, 2 };
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |ssm_dt| {
        const dt_u: u64 = @intCast(@backingInt(ssm_dt));
        try checkGdnVerifyTreeCase(&lin3, true, 12288, ssm_dt, 0x7A01 + dt_u, st);
        try checkGdnVerifyTreeCase(&tree5, false, 12288, ssm_dt, 0x7B01 + dt_u, st);
    }
    try checkGdnVerifyTreeFusedAbParity(&lin1, true, 2048, 0x7B81, st);
    try checkGdnVerifyTreeFusedAbParity(&lin3, true, 2048, 0x7C01, st);
    try checkGdnVerifyTreeFusedAbParity(&tree5, false, 2048, 0x7D01, st);
    try checkGdnVerifyTreeFusedAbParity(&lin3, true, 100, 0x7E01, st);
    try checkGdnVerifyBatch1DispParity(16, 3, 0x7F01, st); // M=48
    try checkGdnVerifyBatch1DispParity(16, 4, 0x7F02, st); // M=64
    try checkGdnVerifyBatch1DispParity(16, 5, 0x7F03, st); // M=80
    std.debug.print("gpu-nax epilogue: gdnVerifyTreeStrided + gdnVerifyTreeFusedAb + Superfuse + 1-Dispatch + gdnCommitBatch (incl B=16 M=48,64,80 + 8x det) -> ok\n", .{});
}

fn checkGdnVerifyBatch1DispParity(batch: c_int, t_len: c_int, seed: u64, st: mlx.mlx_stream) !void {
    const alloc = std.heap.c_allocator;
    const hk: c_int = 2;
    const hv: c_int = 8;
    const dk: c_int = 128;
    const dv: c_int = 128;
    const k_dim: c_int = 2048;
    const b_u: usize = @intCast(batch);
    const t_u: usize = @intCast(t_len);
    const total_t: c_int = batch * t_len;
    const tot_u: usize = @intCast(total_t);
    const hv_u: usize = @intCast(hv);
    const dk_u: usize = @intCast(dk);
    const dv_u: usize = @intCast(dv);
    const k_u: usize = @intCast(k_dim);
    const c_dim: c_int = 2 * hk * dk + hv * dv;
    const c_u: usize = @intCast(c_dim);
    const qs_i: c_int = c_dim + hv * dv;
    const qs_u: usize = @intCast(qs_i);

    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();

    const j_raw = try alloc.alloc(u16, tot_u * qs_u);
    defer alloc.free(j_raw);
    for (j_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.4);
    const x_raw = try alloc.alloc(u16, tot_u * k_u);
    defer alloc.free(x_raw);
    for (x_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.4);
    const w_raw = try alloc.alloc(u16, k_u * 2 * hv_u);
    defer alloc.free(w_raw);
    for (w_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.25);
    const cs_raw = try alloc.alloc(u16, b_u * 3 * c_u);
    defer alloc.free(cs_raw);
    for (cs_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.4);
    const ssm_raw = try alloc.alloc(u16, b_u * hv_u * dv_u * dk_u);
    defer alloc.free(ssm_raw);
    for (ssm_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.2);
    const cw_raw = try alloc.alloc(u16, 4 * c_u);
    defer alloc.free(cw_raw);
    for (cw_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.4);
    const alog_raw = try alloc.alloc(u16, hv_u);
    defer alloc.free(alog_raw);
    for (alog_raw) |*p| p.* = host.bf16Bits(-0.5 + rnd.floatNorm(f32) * 0.4);
    const dtb_raw = try alloc.alloc(u16, hv_u);
    defer alloc.free(dtb_raw);
    for (dtb_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.3);
    const nw_raw = try alloc.alloc(u16, dv_u);
    defer alloc.free(nw_raw);
    for (nw_raw) |*p| p.* = host.bf16Bits(1.0 + rnd.floatNorm(f32) * 0.25);
    const qs_val = [_]u16{host.bf16Bits(1.0 / @sqrt(@as(f32, @floatFromInt(dk))))};
    const ks_val = [_]u16{host.bf16Bits(1.0 / @sqrt(@as(f32, @floatFromInt(dk))))};

    const j_arr = mlx.mlx_array_new_data(j_raw.ptr, &[_]c_int{ 1, total_t, qs_i }, 3, .bfloat16);
    defer _ = mlx.mlx_array_free(j_arr);
    const x_arr = mlx.mlx_array_new_data(x_raw.ptr, &[_]c_int{ 1, total_t, k_dim }, 3, .bfloat16);
    defer _ = mlx.mlx_array_free(x_arr);
    const w_arr = mlx.mlx_array_new_data(w_raw.ptr, &[_]c_int{ k_dim, 2 * hv }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(w_arr);
    const cs_arr = mlx.mlx_array_new_data(cs_raw.ptr, &[_]c_int{ batch, 3, c_dim }, 3, .bfloat16);
    defer _ = mlx.mlx_array_free(cs_arr);
    const ssm_arr = mlx.mlx_array_new_data(ssm_raw.ptr, &[_]c_int{ batch, hv, dv, dk }, 4, .bfloat16);
    defer _ = mlx.mlx_array_free(ssm_arr);
    const cw_arr = mlx.mlx_array_new_data(cw_raw.ptr, &[_]c_int{ 4, c_dim }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(cw_arr);
    const alog_arr = mlx.mlx_array_new_data(alog_raw.ptr, &[_]c_int{hv}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(alog_arr);
    const dtb_arr = mlx.mlx_array_new_data(dtb_raw.ptr, &[_]c_int{hv}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(dtb_arr);
    const qs_arr = mlx.mlx_array_new_data(&qs_val, &[_]c_int{1}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(qs_arr);
    const ks_arr = mlx.mlx_array_new_data(&ks_val, &[_]c_int{1}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(ks_arr);
    const nw_arr = mlx.mlx_array_new_data(nw_raw.ptr, &[_]c_int{dv}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(nw_arr);

    var bat_fin = try gdnVerifyTreeBatchSingleDispatchWithFinalState(
        j_arr,
        x_arr,
        w_arr,
        cs_arr,
        ssm_arr,
        cw_arr,
        alog_arr,
        dtb_arr,
        qs_arr,
        ks_arr,
        nw_arr,
        1e-6,
        hk,
        hv,
        dk,
        dv,
        batch,
        t_len,
        .bfloat16,
        st,
    );
    defer bat_fin.deinit();

    var bat_rfin = try gdnVerifyTreeBatchSingleDispatchWithRootAndFinalState(
        j_arr,
        x_arr,
        w_arr,
        cs_arr,
        ssm_arr,
        cw_arr,
        alog_arr,
        dtb_arr,
        qs_arr,
        ks_arr,
        nw_arr,
        1e-6,
        hk,
        hv,
        dk,
        dv,
        batch,
        t_len,
        .bfloat16,
        st,
    );
    defer bat_rfin.deinit();

    {
        const st_len_r = hv_u * dv_u * dk_u;
        const c_len_r = 3 * @as(usize, @intCast(c_dim));
        const so_fin = try alloc.alloc(f32, b_u * st_len_r);
        defer alloc.free(so_fin);
        const so_rfin = try alloc.alloc(f32, b_u * st_len_r);
        defer alloc.free(so_rfin);
        try evalArrayF32(bat_fin.state_out, b_u * st_len_r, so_fin, st);
        try evalArrayF32(bat_rfin.state_out, b_u * st_len_r, so_rfin, st);
        for (so_fin, so_rfin) |av, bv| {
            if (@as(u32, @bitCast(av)) != @as(u32, @bitCast(bv))) return error.ParityTestFailed;
        }
        const sr_bat = try alloc.alloc(f32, b_u * st_len_r);
        defer alloc.free(sr_bat);
        try evalArrayF32(bat_rfin.state_root, b_u * st_len_r, sr_bat, st);
        const sr_ref = try alloc.alloc(f32, st_len_r);
        defer alloc.free(sr_ref);
        const co_ref = try alloc.alloc(f32, c_len_r);
        defer alloc.free(co_ref);
        const ci_sl = try alloc.alloc(f32, c_len_r);
        defer alloc.free(ci_sl);
        const st3_r = [_]c_int{ 1, 1, 1 };
        const st4_r = [_]c_int{ 1, 1, 1, 1 };
        const qs_r = mlx.getShape(j_arr)[2];
        for ([_]usize{ 0, 5, 11, b_u - 1 }) |bi_r| {
            const bi_i: c_int = @intCast(bi_r);
            const beg_r: c_int = bi_i * t_len;
            var j0 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(j0);
            try mlx.check(mlx.mlx_slice(&j0, j_arr, &[_]c_int{ 0, beg_r, 0 }, 3, &[_]c_int{ 1, beg_r + 1, qs_r }, 3, &st3_r, 3, st));
            var x0 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x0);
            try mlx.check(mlx.mlx_slice(&x0, x_arr, &[_]c_int{ 0, beg_r, 0 }, 3, &[_]c_int{ 1, beg_r + 1, k_dim }, 3, &st3_r, 3, st));
            var cs0 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cs0);
            try mlx.check(mlx.mlx_slice(&cs0, cs_arr, &[_]c_int{ bi_i, 0, 0 }, 3, &[_]c_int{ bi_i + 1, 3, c_dim }, 3, &st3_r, 3, st));
            var ssm0 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ssm0);
            try mlx.check(mlx.mlx_slice(&ssm0, ssm_arr, &[_]c_int{ bi_i, 0, 0, 0 }, 4, &[_]c_int{ bi_i + 1, hv, dv, dk }, 4, &st4_r, 4, st));

            var ref_s0 = try gdnVerifyTreeBatchSingleDispatchWithFinalState(
                j0, x0, w_arr, cs0, ssm0, cw_arr, alog_arr, dtb_arr, qs_arr, ks_arr, nw_arr, 1e-6, hk, hv, dk, dv, 1, 1, .bfloat16, st,
            );
            defer ref_s0.deinit();
            try evalArrayF32(ref_s0.state_out, st_len_r, sr_ref, st);
            try evalArrayF32(ref_s0.conv_out, c_len_r, co_ref, st);
            for (sr_ref, sr_bat[bi_r * st_len_r ..][0..st_len_r]) |rv, gv| {
                if (@as(u32, @bitCast(rv)) != @as(u32, @bitCast(gv))) return error.ParityTestFailed;
            }
            var cin14 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cin14);
            try mlx.check(mlx.mlx_slice(&cin14, bat_rfin.conv_input, &[_]c_int{ bi_i, 1, 0 }, 3, &[_]c_int{ bi_i + 1, 4, c_dim }, 3, &st3_r, 3, st));
            try evalArrayF32(cin14, c_len_r, ci_sl, st);
            for (co_ref, ci_sl) |rv, gv| {
                if (@as(u32, @bitCast(rv)) != @as(u32, @bitCast(gv))) return error.ParityTestFailed;
            }
        }

        // Verify 1-dispatch gdnCommitBatch (EPI_MODE == 14) with heterogeneous path_lens in 1..t_len (0-ULP bit-exact).
        var pl_host: [16]i32 = @splat(1);
        for (0..b_u) |bi_p| pl_host[bi_p] = @intCast((bi_p % t_u) + 1);
        const pl_arr = mlx.mlx_array_new_data(&pl_host, &[_]c_int{batch}, 1, .int32);
        defer _ = mlx.mlx_array_free(pl_arr);
        var cb_out = try gdnCommitBatch(
            bat_rfin.state_root,
            bat_rfin.state_out,
            bat_rfin.k,
            bat_rfin.v,
            bat_rfin.gb,
            bat_rfin.conv_input,
            pl_arr,
            hk,
            hv,
            dk,
            dv,
            st,
        );
        defer cb_out.deinit();
        const cb_st = try alloc.alloc(f32, b_u * st_len_r);
        defer alloc.free(cb_st);
        const cb_cv = try alloc.alloc(f32, b_u * c_len_r);
        defer alloc.free(cb_cv);
        try evalArrayF32(cb_out.next_state, b_u * st_len_r, cb_st, st);
        try evalArrayF32(cb_out.next_conv, b_u * c_len_r, cb_cv, st);
        for (0..@min(b_u, t_u + 2)) |bi_c| {
            const bi_i: c_int = @intCast(bi_c);
            const lk: c_int = pl_host[bi_c];
            const beg_c: c_int = bi_i * t_len;
            var jl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(jl);
            try mlx.check(mlx.mlx_slice(&jl, j_arr, &[_]c_int{ 0, beg_c, 0 }, 3, &[_]c_int{ 1, beg_c + lk, qs_r }, 3, &st3_r, 3, st));
            var xl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xl);
            try mlx.check(mlx.mlx_slice(&xl, x_arr, &[_]c_int{ 0, beg_c, 0 }, 3, &[_]c_int{ 1, beg_c + lk, k_dim }, 3, &st3_r, 3, st));
            var csl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(csl);
            try mlx.check(mlx.mlx_slice(&csl, cs_arr, &[_]c_int{ bi_i, 0, 0 }, 3, &[_]c_int{ bi_i + 1, 3, c_dim }, 3, &st3_r, 3, st));
            var ssml = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ssml);
            try mlx.check(mlx.mlx_slice(&ssml, ssm_arr, &[_]c_int{ bi_i, 0, 0, 0 }, 4, &[_]c_int{ bi_i + 1, hv, dv, dk }, 4, &st4_r, 4, st));

            var ref_sl = try gdnVerifyTreeBatchSingleDispatchWithFinalState(
                jl, xl, w_arr, csl, ssml, cw_arr, alog_arr, dtb_arr, qs_arr, ks_arr, nw_arr, 1e-6, hk, hv, dk, dv, 1, lk, .bfloat16, st,
            );
            defer ref_sl.deinit();
            try evalArrayF32(ref_sl.state_out, st_len_r, sr_ref, st);
            try evalArrayF32(ref_sl.conv_out, c_len_r, co_ref, st);
            for (sr_ref, cb_st[bi_c * st_len_r ..][0..st_len_r]) |rv, gv| {
                if (@as(u32, @bitCast(rv)) != @as(u32, @bitCast(gv))) return error.ParityTestFailed;
            }
            for (co_ref, cb_cv[bi_c * c_len_r ..][0..c_len_r]) |rv, gv| {
                if (@as(u32, @bitCast(rv)) != @as(u32, @bitCast(gv))) return error.ParityTestFailed;
            }
        }
    }

    var bat_no_fin = try gdnVerifyTreeBatchSingleDispatch(
        j_arr,
        x_arr,
        w_arr,
        cs_arr,
        ssm_arr,
        cw_arr,
        alog_arr,
        dtb_arr,
        qs_arr,
        ks_arr,
        nw_arr,
        1e-6,
        hk,
        hv,
        dk,
        dv,
        batch,
        t_len,
        .bfloat16,
        st,
    );
    defer bat_no_fin.deinit();

    const xr_len = tot_u * hv_u * dv_u;
    const xr_fin = try alloc.alloc(f32, xr_len);
    defer alloc.free(xr_fin);
    const xr_nf = try alloc.alloc(f32, xr_len);
    defer alloc.free(xr_nf);
    try evalArrayF32(bat_fin.x_rot, xr_len, xr_fin, st);
    try evalArrayF32(bat_no_fin.x_rot, xr_len, xr_nf, st);
    for (xr_fin, xr_nf) |a_v, b_v| {
        if (@as(u32, @bitCast(a_v)) != @as(u32, @bitCast(b_v))) return error.ParityTestFailed;
    }

    const lane_xr_len = t_u * hv_u * dv_u;
    const st_len = hv_u * dv_u * dk_u;
    const xr_ref = try alloc.alloc(f32, lane_xr_len);
    defer alloc.free(xr_ref);
    const st_bat = try alloc.alloc(f32, b_u * st_len);
    defer alloc.free(st_bat);
    const st_ref = try alloc.alloc(f32, st_len);
    defer alloc.free(st_ref);
    try evalArrayF32(bat_fin.state_out, b_u * st_len, st_bat, st);

    const dummy_tab = [_]i32{0};
    const dummy_tab_arr = mlx.mlx_array_new_data(&dummy_tab, &[_]c_int{1}, 1, .int32);
    defer _ = mlx.mlx_array_free(dummy_tab_arr);
    const st3 = [_]c_int{ 1, 1, 1 };
    const st4 = [_]c_int{ 1, 1, 1, 1 };

    for ([_]usize{ 0, 5, 11, b_u - 1 }) |bi| {
        const b_i: c_int = @intCast(bi);
        const beg: c_int = b_i * t_len;
        const end: c_int = beg + t_len;
        var jk = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(jk);
        try mlx.check(mlx.mlx_slice(&jk, j_arr, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, end, qs_i }, 3, &st3, 3, st));
        var xk = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xk);
        try mlx.check(mlx.mlx_slice(&xk, x_arr, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, end, k_dim }, 3, &st3, 3, st));
        var csk = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(csk);
        try mlx.check(mlx.mlx_slice(&csk, cs_arr, &[_]c_int{ b_i, 0, 0 }, 3, &[_]c_int{ b_i + 1, 3, c_dim }, 3, &st3, 3, st));
        var ssmk = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ssmk);
        try mlx.check(mlx.mlx_slice(&ssmk, ssm_arr, &[_]c_int{ b_i, 0, 0, 0 }, 4, &[_]c_int{ b_i + 1, hv, dv, dk }, 4, &st4, 4, st));

        var ref_1 = try gdnVerifyTreeSingleDispatchWithFinalState(
            jk,
            xk,
            w_arr,
            csk,
            ssmk,
            cw_arr,
            alog_arr,
            dtb_arr,
            qs_arr,
            ks_arr,
            dummy_tab_arr,
            nw_arr,
            1e-6,
            hk,
            hv,
            dk,
            dv,
            t_len,
            true,
            .bfloat16,
            st,
        );
        defer ref_1.deinit();
        try evalArrayF32(ref_1.x_rot, lane_xr_len, xr_ref, st);
        try evalArrayF32(ref_1.state_out, st_len, st_ref, st);

        const got_lane_xr = xr_fin[bi * lane_xr_len ..][0..lane_xr_len];
        for (xr_ref, got_lane_xr) |rv, gv| {
            if (@as(u32, @bitCast(rv)) != @as(u32, @bitCast(gv))) return error.ParityTestFailed;
        }
        const got_lane_st = st_bat[bi * st_len ..][0..st_len];
        for (st_ref, got_lane_st) |rv, gv| {
            if (@as(u32, @bitCast(rv)) != @as(u32, @bitCast(gv))) return error.ParityTestFailed;
        }
    }

    // 8x bit-exact determinism repeat at M=64 (B=16, T=4).
    if (total_t == 64) {
        const rep_xr = try alloc.alloc(f32, xr_len);
        defer alloc.free(rep_xr);
        const rep_st = try alloc.alloc(f32, b_u * st_len);
        defer alloc.free(rep_st);
        for (0..8) |_| {
            var r_fin = try gdnVerifyTreeBatchSingleDispatchWithFinalState(
                j_arr,
                x_arr,
                w_arr,
                cs_arr,
                ssm_arr,
                cw_arr,
                alog_arr,
                dtb_arr,
                qs_arr,
                ks_arr,
                nw_arr,
                1e-6,
                hk,
                hv,
                dk,
                dv,
                batch,
                t_len,
                .bfloat16,
                st,
            );
            defer r_fin.deinit();
            try evalArrayF32(r_fin.x_rot, xr_len, rep_xr, st);
            try evalArrayF32(r_fin.state_out, b_u * st_len, rep_st, st);
            for (xr_fin, rep_xr) |rv, gv| if (@as(u32, @bitCast(rv)) != @as(u32, @bitCast(gv))) return error.ParityTestFailed;
            for (st_bat, rep_st) |rv, gv| if (@as(u32, @bitCast(rv)) != @as(u32, @bitCast(gv))) return error.ParityTestFailed;
        }
    }
}

fn checkGdnVerifyTreeFusedAbParity(
    parents: []const i32,
    is_linear: bool,
    k_dim: c_int,
    seed: u64,
    st: mlx.mlx_stream,
) !void {
    const alloc = std.heap.c_allocator;
    const hk: c_int = 2;
    const hv: c_int = 8;
    const dk: c_int = 128;
    const dv: c_int = 128;
    const t_len: c_int = @intCast(parents.len);
    const t_u: usize = @intCast(t_len);
    const k_u: usize = @intCast(k_dim);
    const hv_u: usize = @intCast(hv);
    const dk_u: usize = @intCast(dk);
    const dv_u: usize = @intCast(dv);
    const c_dim: c_int = 2 * hk * dk + hv * dv;
    const c_u: usize = @intCast(c_dim);
    const qkv_stride: c_int = 12288;
    const qs_u: usize = @intCast(qkv_stride);

    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();

    const j_raw = try alloc.alloc(u16, t_u * qs_u);
    defer alloc.free(j_raw);
    const x_raw = try alloc.alloc(u16, t_u * k_u);
    defer alloc.free(x_raw);
    const w_raw = try alloc.alloc(u16, k_u * 2 * hv_u);
    defer alloc.free(w_raw);
    const cs_raw = try alloc.alloc(u16, 3 * c_u);
    defer alloc.free(cs_raw);
    const cw_raw = try alloc.alloc(u16, c_u * 4);
    defer alloc.free(cw_raw);
    const alog_raw = try alloc.alloc(u16, hv_u);
    defer alloc.free(alog_raw);
    const dtb_raw = try alloc.alloc(u16, hv_u);
    defer alloc.free(dtb_raw);
    const ssm_raw = try alloc.alloc(u16, hv_u * dv_u * dk_u);
    defer alloc.free(ssm_raw);

    for (j_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.5);
    for (x_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.4);
    for (w_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.08);
    for (cs_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.5);
    for (cw_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.3);
    for (alog_raw) |*p| p.* = host.bf16Bits(-0.5 + rnd.floatNorm(f32) * 0.4);
    for (dtb_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.5);
    for (ssm_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.25);

    const q_sc_bits = host.bf16Bits(1.0 / 128.0);
    const k_sc_bits = host.bf16Bits(1.0 / @sqrt(128.0));

    const j_arr = mlx.mlx_array_new_data(j_raw.ptr, &[_]c_int{ 1, t_len, qkv_stride }, 3, .bfloat16);
    defer _ = mlx.mlx_array_free(j_arr);
    const x_arr = mlx.mlx_array_new_data(x_raw.ptr, &[_]c_int{ 1, t_len, k_dim }, 3, .bfloat16);
    defer _ = mlx.mlx_array_free(x_arr);
    const w_arr = mlx.mlx_array_new_data(w_raw.ptr, &[_]c_int{ k_dim, 2 * hv }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(w_arr);
    const cs_arr = mlx.mlx_array_new_data(cs_raw.ptr, &[_]c_int{ 1, 3, c_dim }, 3, .bfloat16);
    defer _ = mlx.mlx_array_free(cs_arr);
    const cw_arr = mlx.mlx_array_new_data(cw_raw.ptr, &[_]c_int{ c_dim, 4, 1 }, 3, .bfloat16);
    defer _ = mlx.mlx_array_free(cw_arr);
    const alog_arr = mlx.mlx_array_new_data(alog_raw.ptr, &[_]c_int{hv}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(alog_arr);
    const dtb_arr = mlx.mlx_array_new_data(dtb_raw.ptr, &[_]c_int{hv}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(dtb_arr);
    const ssm_arr = mlx.mlx_array_new_data(ssm_raw.ptr, &[_]c_int{ 1, hv, dv, dk }, 4, .bfloat16);
    defer _ = mlx.mlx_array_free(ssm_arr);
    const qs_arr = mlx.mlx_array_new_data(&q_sc_bits, &[_]c_int{}, 0, .bfloat16);
    defer _ = mlx.mlx_array_free(qs_arr);
    const ks_arr = mlx.mlx_array_new_data(&k_sc_bits, &[_]c_int{}, 0, .bfloat16);
    defer _ = mlx.mlx_array_free(ks_arr);

    const tab_buf = try alloc.alloc(i32, 6 * t_u);
    defer alloc.free(tab_buf);
    fillTreeTable(parents, tab_buf);
    const tab_arr = mlx.mlx_array_new_data(tab_buf.ptr, &[_]c_int{6 * t_len}, 1, .int32);
    defer _ = mlx.mlx_array_free(tab_arr);

    var ab_ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ab_ref);
    try mlx.check(mlx.mlx_matmul(&ab_ref, x_arr, w_arr, st));

    var out_ref = try gdnVerifyTreePackedAb(
        j_arr,
        ab_ref,
        cs_arr,
        ssm_arr,
        cw_arr,
        alog_arr,
        dtb_arr,
        qs_arr,
        ks_arr,
        tab_arr,
        hk,
        hv,
        dk,
        dv,
        t_len,
        is_linear,
        st,
    );
    defer out_ref.deinit();

    var out_fused = try gdnVerifyTreeFusedAb(
        j_arr,
        x_arr,
        w_arr,
        cs_arr,
        ssm_arr,
        cw_arr,
        alog_arr,
        dtb_arr,
        qs_arr,
        ks_arr,
        tab_arr,
        hk,
        hv,
        dk,
        dv,
        t_len,
        is_linear,
        st,
    );
    defer out_fused.deinit();

    const y_len = t_u * hv_u * dv_u;
    const y_r = try alloc.alloc(f32, y_len);
    defer alloc.free(y_r);
    const y_f = try alloc.alloc(f32, y_len);
    defer alloc.free(y_f);
    try evalArrayF32(out_ref.y, y_len, y_r, st);
    try evalArrayF32(out_fused.y, y_len, y_f, st);

    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    var err_sq: f64 = 0.0;
    for (y_r, y_f) |rv, fv| {
        const d = @as(f64, fv) - @as(f64, rv);
        err_sq += d * d;
        dot += @as(f64, fv) * @as(f64, rv);
        na += @as(f64, fv) * @as(f64, fv);
        nb += @as(f64, rv) * @as(f64, rv);
    }
    const cos = dot / (@sqrt(na * nb) + 1e-30);
    const rel_l2 = @sqrt(err_sq / (nb + 1e-30));
    if (cos < 0.9999 or rel_l2 > 2e-2) {
        std.debug.print("gpu-nax epilogue gdnVerifyTreeFusedAb T={d} K={d} linear={}: cos={d:.6} rel_l2={e:.3} -> FAIL\n", .{
            t_len, k_dim, is_linear, cos, rel_l2,
        });
        return error.ParityTestFailed;
    }

    const gb_len = t_u * hv_u * 2;
    const gb_r = try alloc.alloc(f32, gb_len);
    defer alloc.free(gb_r);
    const gb_f = try alloc.alloc(f32, gb_len);
    defer alloc.free(gb_f);
    try evalArrayF32(out_ref.gb, gb_len, gb_r, st);
    try evalArrayF32(out_fused.gb, gb_len, gb_f, st);
    for (gb_r, gb_f, 0..) |rv, fv, idx| {
        if (@abs(fv - rv) > 2e-2 * @max(1.0, @abs(rv))) {
            std.debug.print("gdnVerifyTreeFusedAb gb mismatch at {d}: got={d} ref={d}\n", .{ idx, fv, rv });
            return error.ParityTestFailed;
        }
    }

    // Superfused gdnVerifyTreeFusedAbNormGateRot vs gdnVerifyTreeFusedAb + gdnNormGateRot
    if (k_dim == 2048) {
        const nw_raw = try alloc.alloc(u16, dv_u);
        defer alloc.free(nw_raw);
        for (nw_raw) |*p| p.* = host.bf16Bits(1.0 + rnd.floatNorm(f32) * 0.25);
        const nw_arr = mlx.mlx_array_new_data(nw_raw.ptr, &[_]c_int{dv}, 1, .bfloat16);
        defer _ = mlx.mlx_array_free(nw_arr);

        const xr_ref = try gdnNormGateRot(out_fused.y, j_arr, c_dim, qkv_stride, nw_arr, 1e-6, hv, dv, t_len, .bfloat16, st);
        defer _ = mlx.mlx_array_free(xr_ref);
        var out_sup = try gdnVerifyTreeFusedAbNormGateRot(
            j_arr,
            x_arr,
            w_arr,
            cs_arr,
            ssm_arr,
            cw_arr,
            alog_arr,
            dtb_arr,
            qs_arr,
            ks_arr,
            tab_arr,
            nw_arr,
            1e-6,
            hk,
            hv,
            dk,
            dv,
            t_len,
            is_linear,
            .bfloat16,
            st,
        );
        defer out_sup.deinit();

        const xr_len = t_u * hv_u * dv_u;
        const xr_r = try alloc.alloc(f32, xr_len);
        defer alloc.free(xr_r);
        const xr_s = try alloc.alloc(f32, xr_len);
        defer alloc.free(xr_s);
        try evalArrayF32(xr_ref, xr_len, xr_r, st);
        try evalArrayF32(out_sup.x_rot, xr_len, xr_s, st);

        var sdot: f64 = 0.0;
        var sna: f64 = 0.0;
        var snb: f64 = 0.0;
        for (xr_r, xr_s) |rv, sv| {
            sdot += @as(f64, sv) * @as(f64, rv);
            sna += @as(f64, sv) * @as(f64, sv);
            snb += @as(f64, rv) * @as(f64, rv);
        }
        const scos = sdot / (@sqrt(sna * snb) + 1e-30);
        if (!(scos >= 0.99999)) {
            std.debug.print("gpu-nax epilogue gdnVerifyTreeFusedAbNormGateRot T={d} linear={}: cos={d:.7} -> FAIL\n", .{ t_len, is_linear, scos });
            return error.ParityTestFailed;
        }

        // Single-dispatch EPI_MODE=11 parity (gdnVerifyTreeSingleDispatch + gdnVerifyTreeStridedSingleDispatch + gdnDecodeSingleDispatch)
        var out_1d = try gdnVerifyTreeSingleDispatch(
            j_arr,
            x_arr,
            w_arr,
            cs_arr,
            ssm_arr,
            cw_arr,
            alog_arr,
            dtb_arr,
            qs_arr,
            ks_arr,
            tab_arr,
            nw_arr,
            1e-6,
            hk,
            hv,
            dk,
            dv,
            t_len,
            is_linear,
            .bfloat16,
            st,
        );
        defer out_1d.deinit();
        const xr_1d = try alloc.alloc(f32, xr_len);
        defer alloc.free(xr_1d);
        try evalArrayF32(out_1d.x_rot, xr_len, xr_1d, st);
        var d1dot: f64 = 0.0;
        var d1na: f64 = 0.0;
        var d1nb: f64 = 0.0;
        for (xr_r, xr_1d) |rv, dv1| {
            d1dot += @as(f64, dv1) * @as(f64, rv);
            d1na += @as(f64, dv1) * @as(f64, dv1);
            d1nb += @as(f64, rv) * @as(f64, rv);
        }
        const d1cos = d1dot / (@sqrt(d1na * d1nb) + 1e-30);
        if (!(d1cos >= 0.99999)) {
            std.debug.print("gpu-nax epilogue gdnVerifyTreeSingleDispatch T={d} linear={}: cos={d:.7} -> FAIL\n", .{ t_len, is_linear, d1cos });
            return error.ParityTestFailed;
        }
        const k_len = t_u * @as(usize, @intCast(hk)) * @as(usize, @intCast(dk));
        const kr_f = try alloc.alloc(f32, k_len);
        defer alloc.free(kr_f);
        const kr_1 = try alloc.alloc(f32, k_len);
        defer alloc.free(kr_1);
        try evalArrayF32(out_sup.k, k_len, kr_f, st);
        try evalArrayF32(out_1d.k, k_len, kr_1, st);
        for (kr_f, kr_1, 0..) |rv, fv, idx| {
            if (@abs(fv - rv) > 1e-4) {
                std.debug.print("gdnVerifyTreeSingleDispatch k mismatch at {d}: got={d} ref={d}\n", .{ idx, fv, rv });
                return error.ParityTestFailed;
            }
        }
        var out_1d_arr = try gdnVerifyTreeStridedSingleDispatch(
            j_arr,
            ab_ref,
            ab_ref,
            2 * hv,
            0,
            hv,
            cs_arr,
            ssm_arr,
            cw_arr,
            alog_arr,
            dtb_arr,
            qs_arr,
            ks_arr,
            tab_arr,
            nw_arr,
            1e-6,
            hk,
            hv,
            dk,
            dv,
            t_len,
            is_linear,
            .bfloat16,
            st,
        );
        defer out_1d_arr.deinit();
        try evalArrayF32(out_1d_arr.x_rot, xr_len, xr_1d, st);
        var a1dot: f64 = 0.0;
        var a1na: f64 = 0.0;
        for (xr_r, xr_1d) |rv, dv1| {
            a1dot += @as(f64, dv1) * @as(f64, rv);
            a1na += @as(f64, dv1) * @as(f64, dv1);
        }
        const a1cos = a1dot / (@sqrt(a1na * d1nb) + 1e-30);
        if (!(a1cos >= 0.99999)) {
            std.debug.print("gpu-nax epilogue gdnVerifyTreeStridedSingleDispatch T={d} linear={}: cos={d:.7} -> FAIL\n", .{ t_len, is_linear, a1cos });
            return error.ParityTestFailed;
        }
        // Canonical 8-SG x 32-lane a/b K-reduction order: EPI_MODE 5 (gdnRotAndAb) + EPI_MODE 11 (!FUSE_AB)
        // must match EPI_MODE 11 (FUSE_AB) and EPI_MODE 6 (FUSE_AB) bit-for-bit (0-ULP) on gb and x_rot!
        if (@rem(k_dim, 256) == 0 and k_dim <= 4096 and @rem(hv, 8) == 0) {
            var x_2d = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x_2d);
            try mlx.check(mlx.mlx_reshape(&x_2d, x_arr, &[_]c_int{ t_len, k_dim }, 2, st));
            var rab = try gdnRotAndAb(x_2d, w_arr, t_len, k_dim, hv, .bfloat16, st);
            defer rab.deinit();
            var out_1d_rab = try gdnVerifyTreeStridedSingleDispatch(
                j_arr,
                rab.a_out,
                rab.b_out,
                hv,
                0,
                0,
                cs_arr,
                ssm_arr,
                cw_arr,
                alog_arr,
                dtb_arr,
                qs_arr,
                ks_arr,
                tab_arr,
                nw_arr,
                1e-6,
                hk,
                hv,
                dk,
                dv,
                t_len,
                is_linear,
                .bfloat16,
                st,
            );
            defer out_1d_rab.deinit();
            const gb_n = t_u * @as(usize, @intCast(hv)) * 2;
            const gb_1d = try alloc.alloc(f32, gb_n);
            defer alloc.free(gb_1d);
            const gb_rab = try alloc.alloc(f32, gb_n);
            defer alloc.free(gb_rab);
            const gb_f6 = try alloc.alloc(f32, gb_n);
            defer alloc.free(gb_f6);
            try evalArrayF32(out_1d.gb, gb_n, gb_1d, st);
            try evalArrayF32(out_1d_rab.gb, gb_n, gb_rab, st);
            try evalArrayF32(out_fused.gb, gb_n, gb_f6, st);
            for (gb_1d, gb_rab, gb_f6, 0..) |v11, v5, v6, idx| {
                if (@as(u32, @bitCast(v11)) != @as(u32, @bitCast(v5)) or @as(u32, @bitCast(v11)) != @as(u32, @bitCast(v6))) {
                    std.debug.print("canonical a/b 0-ULP mismatch T={d} idx={d}: epi11={d} epi5={d} epi6={d}\n", .{ t_len, idx, v11, v5, v6 });
                    return error.ParityTestFailed;
                }
            }
            const xr_rab = try alloc.alloc(f32, xr_len);
            defer alloc.free(xr_rab);
            try evalArrayF32(out_1d_rab.x_rot, xr_len, xr_rab, st);
            for (xr_1d, xr_rab, 0..) |v11, v5, idx| {
                if (@as(u32, @bitCast(v11)) != @as(u32, @bitCast(v5))) {
                    std.debug.print("canonical a/b x_rot 0-ULP mismatch T={d} idx={d}: epi11={d} epi5={d}\n", .{ t_len, idx, v11, v5 });
                    return error.ParityTestFailed;
                }
            }
        }
        if (is_linear) {
            var out_dec = try gdnDecodeSingleDispatch(
                j_arr,
                ab_ref,
                ab_ref,
                2 * hv,
                0,
                hv,
                j_arr,
                c_dim,
                qkv_stride,
                cs_arr,
                ssm_arr,
                cw_arr,
                alog_arr,
                dtb_arr,
                qs_arr,
                ks_arr,
                nw_arr,
                1e-6,
                hk,
                hv,
                dk,
                dv,
                t_len,
                .bfloat16,
                st,
            );
            defer out_dec.deinit();
            try evalArrayF32(out_dec.x_rot, xr_len, xr_1d, st);
            var dec_dot: f64 = 0.0;
            var dec_na: f64 = 0.0;
            for (xr_r, xr_1d) |rv, dv1| {
                dec_dot += @as(f64, dv1) * @as(f64, rv);
                dec_na += @as(f64, dv1) * @as(f64, dv1);
            }
            const dec_cos = dec_dot / (@sqrt(dec_na * d1nb) + 1e-30);
            if (!(dec_cos >= 0.99999)) {
                std.debug.print("gpu-nax epilogue gdnDecodeSingleDispatch T={d}: cos={d:.7} -> FAIL\n", .{ t_len, dec_cos });
                return error.ParityTestFailed;
            }
        }
    }

    // EPI_MODE=12 (`gdnQuantAndAb`) parity vs `quantizeI8` (bit-exact) + `mlx_matmul` (`cos >= 0.99999`)
    if (sdk.mlx_device.naxAvailable()) {
        const tnx_root = @import("../root.zig");
        const k_qab: c_int = 2048;
        const hv_qab: c_int = 32;
        const k_qab_u: usize = @intCast(k_qab);
        const nb_u: usize = @divExact(k_qab_u, 256);
        const ab_cols_u: usize = @intCast(2 * hv_qab);
        const w_qab_raw = try alloc.alloc(u16, k_qab_u * ab_cols_u);
        defer alloc.free(w_qab_raw);
        var prng_qab = std.Random.DefaultPrng.init(0xE12_72D);
        const rnd_qab = prng_qab.random();
        for (w_qab_raw) |*p| p.* = host.bf16Bits(rnd_qab.floatNorm(f32) * 0.25);
        const w_qab_arr = mlx.mlx_array_new_data(w_qab_raw.ptr, &[_]c_int{ k_qab, 2 * hv_qab }, 2, .bfloat16);
        defer _ = mlx.mlx_array_free(w_qab_arr);
        const fmt_qab = tnx_root.hint8Format(k_qab_u).?;

        for ([_]c_int{ 17, 64, 130, 2048 }) |m_qab| {
            const m_u: usize = @intCast(m_qab);
            const x_qab_raw = try alloc.alloc(u16, m_u * k_qab_u);
            defer alloc.free(x_qab_raw);
            for (x_qab_raw) |*p| p.* = host.bf16Bits(rnd_qab.floatNorm(f32) * 0.6);
            const x_qab_2d = mlx.mlx_array_new_data(x_qab_raw.ptr, &[_]c_int{ m_qab, k_qab }, 2, .bfloat16);
            defer _ = mlx.mlx_array_free(x_qab_2d);
            const x_qab_3d = mlx.mlx_array_new_data(x_qab_raw.ptr, &[_]c_int{ 1, m_qab, k_qab }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(x_qab_3d);

            var qa_ref = try tnx_root.quantizeI8(x_qab_2d, fmt_qab, .x, st);
            defer qa_ref.deinit();
            var qref_i32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(qref_i32);
            try mlx.check(mlx.mlx_astype(&qref_i32, qa_ref.q, .int32, st));

            var ab_qab_ref = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ab_qab_ref);
            try mlx.check(mlx.mlx_matmul(&ab_qab_ref, x_qab_3d, w_qab_arr, st));

            const ev_ref = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ qref_i32, qa_ref.s, ab_qab_ref }, 3);
            defer _ = mlx.mlx_vector_array_free(ev_ref);
            try mlx.check(mlx.mlx_eval(ev_ref));

            const qref_p = (mlx.mlx_array_data_int32(qref_i32) orelse return error.ParityTestFailed)[0 .. m_u * k_qab_u];
            const sref_p = (mlx.mlx_array_data_float32(qa_ref.s) orelse return error.ParityTestFailed)[0 .. nb_u * m_u];
            const ab_ref_f = try alloc.alloc(f32, m_u * ab_cols_u);
            defer alloc.free(ab_ref_f);
            try evalArrayF32(ab_qab_ref, m_u * ab_cols_u, ab_ref_f, st);

            for ([_]c_int{ 16, 32 }) |bm_t| {
                const x_in = if (bm_t == 16) x_qab_2d else x_qab_3d;
                var qab = try gdnQuantAndAbWithBm(x_in, w_qab_arr, m_qab, k_qab, hv_qab, bm_t, st);
                defer qab.deinit();
                var qgot_i32 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(qgot_i32);
                try mlx.check(mlx.mlx_astype(&qgot_i32, qab.xq, .int32, st));
                const ev_got = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ qgot_i32, qab.xs }, 2);
                defer _ = mlx.mlx_vector_array_free(ev_got);
                try mlx.check(mlx.mlx_eval(ev_got));

                const qgot_p = (mlx.mlx_array_data_int32(qgot_i32) orelse return error.ParityTestFailed)[0 .. m_u * k_qab_u];
                const sgot_p = (mlx.mlx_array_data_float32(qab.xs) orelse return error.ParityTestFailed)[0 .. nb_u * m_u];
                for (qref_p, qgot_p, 0..) |rv, gv, idx| {
                    if (rv != gv) {
                        std.debug.print("gpu-nax epilogue gdnQuantAndAb M={d} BM={d} xq mismatch at {d}: got={d} ref={d}\n", .{ m_qab, bm_t, idx, gv, rv });
                        return error.ParityTestFailed;
                    }
                }
                for (sref_p, sgot_p, 0..) |rv, gv, idx| {
                    if (@as(u32, @bitCast(rv)) != @as(u32, @bitCast(gv))) {
                        std.debug.print("gpu-nax epilogue gdnQuantAndAb M={d} BM={d} xs mismatch at {d}: got={e} ref={e}\n", .{ m_qab, bm_t, idx, gv, rv });
                        return error.ParityTestFailed;
                    }
                }

                const ab_got_f = try alloc.alloc(f32, m_u * ab_cols_u);
                defer alloc.free(ab_got_f);
                try evalArrayF32(qab.ab_out, m_u * ab_cols_u, ab_got_f, st);
                var dot_ab: f64 = 0.0;
                var na_ab: f64 = 0.0;
                var nb_ab: f64 = 0.0;
                var max_ab: f32 = 0.0;
                for (ab_got_f, ab_ref_f) |gv, rv| {
                    dot_ab += @as(f64, gv) * @as(f64, rv);
                    na_ab += @as(f64, gv) * @as(f64, gv);
                    nb_ab += @as(f64, rv) * @as(f64, rv);
                    max_ab = @max(max_ab, @abs(gv - rv));
                }
                const cos_ab = dot_ab / (@sqrt(na_ab * nb_ab) + 1e-30);
                if (!(cos_ab >= 0.99999)) {
                    std.debug.print("gpu-nax epilogue gdnQuantAndAb M={d} BM={d} ab_out: cos={d:.7} max={e:.3} -> FAIL\n", .{ m_qab, bm_t, cos_ab, max_ab });
                    return error.ParityTestFailed;
                }
            }
        }
        std.debug.print("gpu-nax epilogue gdnQuantAndAb parity (M=17..2048, BM=16/32; bit-exact xq/xs, ab cos >= 0.99999) -> ok\n", .{});

        const run_bench = (if (std.c.getenv("TNX_GDN_BENCH")) |gb| gb[0] == '1' else false) or
            (if (std.c.getenv("QWEN4_ROOFLINE")) |rf| rf[0] == '1' else false);
        if (run_bench) {
            const nowMs = struct {
                fn get() f64 {
                    var ts: std.c.timespec = undefined;
                    _ = std.c.clock_gettime(.MONOTONIC, &ts);
                    return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) / 1_000_000.0;
                }
            }.get;
            const b_m: c_int = 8192;
            const b_m_u: usize = @intCast(b_m);
            const xb_raw = try alloc.alloc(u16, b_m_u * k_qab_u);
            defer alloc.free(xb_raw);
            @memset(xb_raw, host.bf16Bits(0.15));
            const xb_arr = mlx.mlx_array_new_data(xb_raw.ptr, &[_]c_int{ 1, b_m, k_qab }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(xb_arr);
            const xb_2d = mlx.mlx_array_new_data(xb_raw.ptr, &[_]c_int{ b_m, k_qab }, 2, .bfloat16);
            defer _ = mlx.mlx_array_free(xb_2d);

            for (0..2) |_| {
                var q0 = try tnx_root.quantizeI8(xb_2d, fmt_qab, .x, st);
                var ab0 = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_matmul(&ab0, xb_arr, w_qab_arr, st));
                const ev = mlx.mlx_vector_array_new_data(&.{ q0.q, q0.s, ab0 }, 3);
                try mlx.check(mlx.mlx_eval(ev));
                _ = mlx.mlx_vector_array_free(ev);
                _ = mlx.mlx_array_free(ab0);
                q0.deinit();
            }
            const t_unf0 = nowMs();
            for (0..10) |_| {
                var q1 = try tnx_root.quantizeI8(xb_2d, fmt_qab, .x, st);
                var ab1 = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_matmul(&ab1, xb_arr, w_qab_arr, st));
                const ev = mlx.mlx_vector_array_new_data(&.{ q1.q, q1.s, ab1 }, 3);
                try mlx.check(mlx.mlx_eval(ev));
                _ = mlx.mlx_vector_array_free(ev);
                _ = mlx.mlx_array_free(ab1);
                q1.deinit();
            }
            const unf_ms = (nowMs() - t_unf0) / 10.0;

            var bm_ms: [2]f64 = .{ 0.0, 0.0 };
            for ([_]c_int{ 16, 32 }, 0..) |bm_t, idx| {
                for (0..2) |_| {
                    var o0 = try gdnQuantAndAbWithBm(xb_arr, w_qab_arr, b_m, k_qab, hv_qab, bm_t, st);
                    const ev = mlx.mlx_vector_array_new_data(&.{ o0.xq, o0.xs, o0.ab_out }, 3);
                    try mlx.check(mlx.mlx_eval(ev));
                    _ = mlx.mlx_vector_array_free(ev);
                    o0.deinit();
                }
                const tb0 = nowMs();
                for (0..10) |_| {
                    var o1 = try gdnQuantAndAbWithBm(xb_arr, w_qab_arr, b_m, k_qab, hv_qab, bm_t, st);
                    const ev = mlx.mlx_vector_array_new_data(&.{ o1.xq, o1.xs, o1.ab_out }, 3);
                    try mlx.check(mlx.mlx_eval(ev));
                    _ = mlx.mlx_vector_array_free(ev);
                    o1.deinit();
                }
                bm_ms[idx] = (nowMs() - tb0) / 10.0;
            }
            std.debug.print("[gdn-quant-ab S=8192 K=2048] unfused(quantizeI8+matmul)={d:.3}ms | fused(BM=16)={d:.3}ms fused(BM=32)={d:.3}ms\n", .{
                unf_ms, bm_ms[0], bm_ms[1],
            });
        }
    }
}

/// GPU parity test for Wave 2A epilogue bugfixes:
///   (a) `EPI_MODE == 6` (`gdnVerifyTreeStrided`) and `EPI_MODE == 11` (`gdnVerifyTreeStridedSingleDispatch`,
///       `gdnDecodeBatchSingleDispatch`) with large `a = +100.0` produce finite (non-NaN) outputs, and
///       `gdnDecodeBatchSingleDispatch` matches `gdnVerifyTreeBatchSingleDispatchWithFinalState` bit-for-bit.
///   (b) `TNX_ATTN_EPIQ_FAST=2` (`EPI_MODE == 4`) matches `FAST=0` with 0-ULP across `M = 77, 257, 1025`.
///   (c) `attnPrepFromJoinedWithIdxQ` supports `RD = 32, 64, 128` in `bfloat16`/`float16` and rejects `RD = 256`.
pub fn runBugfixEpilogueParity(st: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    const alloc = std.heap.c_allocator;

    // (a) Softplus overflow guard (a = +100.0 -> apd > 88.72) for EPI_MODE == 6 and EPI_MODE == 11
    {
        const hk: c_int = 2;
        const hv: c_int = 4;
        const dk: c_int = 128;
        const dv: c_int = 128;
        const t_len: c_int = 2;
        const batch: c_int = 4;
        const k_dim: c_int = 256;
        const t_u: usize = @intCast(t_len);
        const b_u: usize = @intCast(batch);
        const tot_u: usize = b_u * t_u;
        const hv_u: usize = @intCast(hv);
        const dk_u: usize = @intCast(dk);
        const dv_u: usize = @intCast(dv);
        const c_dim: c_int = 2 * hk * dk + hv * dv;
        const c_u: usize = @intCast(c_dim);
        const qs_i: c_int = c_dim + hv * dv;
        const qs_u: usize = @intCast(qs_i);

        var prng = std.Random.DefaultPrng.init(0x2A_0006);
        const rnd = prng.random();

        const j_raw = try alloc.alloc(u16, tot_u * qs_u);
        defer alloc.free(j_raw);
        for (j_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.4);
        const a_raw = try alloc.alloc(u16, tot_u * hv_u);
        defer alloc.free(a_raw);
        for (a_raw) |*p| p.* = host.bf16Bits(100.0);
        const b_raw = try alloc.alloc(u16, tot_u * hv_u);
        defer alloc.free(b_raw);
        for (b_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.5);
        const x_raw = try alloc.alloc(u16, tot_u * @as(usize, @intCast(k_dim)));
        defer alloc.free(x_raw);
        for (x_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.3);
        const wab_raw = try alloc.alloc(u16, @as(usize, @intCast(k_dim)) * 2 * hv_u);
        defer alloc.free(wab_raw);
        for (wab_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.2);

        const cs_raw = try alloc.alloc(u16, b_u * 3 * c_u);
        defer alloc.free(cs_raw);
        for (cs_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.3);
        const ssm_raw = try alloc.alloc(u16, b_u * hv_u * dv_u * dk_u);
        defer alloc.free(ssm_raw);
        for (ssm_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.2);
        const cw_raw = try alloc.alloc(u16, 4 * c_u);
        defer alloc.free(cw_raw);
        for (cw_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.3);
        const alog_raw = try alloc.alloc(u16, hv_u);
        defer alloc.free(alog_raw);
        for (alog_raw) |*p| p.* = host.bf16Bits(-0.5);
        const dtb_raw = try alloc.alloc(u16, hv_u);
        defer alloc.free(dtb_raw);
        for (dtb_raw) |*p| p.* = host.bf16Bits(1.0);
        const nw_raw = try alloc.alloc(u16, dv_u);
        defer alloc.free(nw_raw);
        for (nw_raw) |*p| p.* = host.bf16Bits(1.0);
        const qs_val = [_]u16{host.bf16Bits(1.0 / @sqrt(@as(f32, @floatFromInt(dk))))};
        const ks_val = [_]u16{host.bf16Bits(1.0 / @sqrt(@as(f32, @floatFromInt(dk))))};

        const par_lin = [_]i32{ -1, 0 };
        const tab_buf = try alloc.alloc(i32, 6 * t_u);
        defer alloc.free(tab_buf);
        fillTreeTable(&par_lin, tab_buf);

        const j1_arr = mlx.mlx_array_new_data(j_raw.ptr, &[_]c_int{ 1, t_len, qs_i }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(j1_arr);
        const a1_arr = mlx.mlx_array_new_data(a_raw.ptr, &[_]c_int{ 1, t_len, hv }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(a1_arr);
        const b1_arr = mlx.mlx_array_new_data(b_raw.ptr, &[_]c_int{ 1, t_len, hv }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(b1_arr);
        const cs1_arr = mlx.mlx_array_new_data(cs_raw.ptr, &[_]c_int{ 1, 3, c_dim }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(cs1_arr);
        const ssm1_arr = mlx.mlx_array_new_data(ssm_raw.ptr, &[_]c_int{ 1, hv, dv, dk }, 4, .bfloat16);
        defer _ = mlx.mlx_array_free(ssm1_arr);
        const cw_arr = mlx.mlx_array_new_data(cw_raw.ptr, &[_]c_int{ 4, c_dim }, 2, .bfloat16);
        defer _ = mlx.mlx_array_free(cw_arr);
        const alog_arr = mlx.mlx_array_new_data(alog_raw.ptr, &[_]c_int{hv}, 1, .bfloat16);
        defer _ = mlx.mlx_array_free(alog_arr);
        const dtb_arr = mlx.mlx_array_new_data(dtb_raw.ptr, &[_]c_int{hv}, 1, .bfloat16);
        defer _ = mlx.mlx_array_free(dtb_arr);
        const qs_arr = mlx.mlx_array_new_data(&qs_val, &[_]c_int{1}, 1, .bfloat16);
        defer _ = mlx.mlx_array_free(qs_arr);
        const ks_arr = mlx.mlx_array_new_data(&ks_val, &[_]c_int{1}, 1, .bfloat16);
        defer _ = mlx.mlx_array_free(ks_arr);
        const nw_arr = mlx.mlx_array_new_data(nw_raw.ptr, &[_]c_int{dv}, 1, .bfloat16);
        defer _ = mlx.mlx_array_free(nw_arr);
        const tab_arr = mlx.mlx_array_new_data(tab_buf.ptr, &[_]c_int{6 * t_len}, 1, .int32);
        defer _ = mlx.mlx_array_free(tab_arr);

        // EPI_MODE == 6 with a = +100.0
        var out6 = try gdnVerifyTreeStrided(j1_arr, a1_arr, b1_arr, cs1_arr, ssm1_arr, cw_arr, alog_arr, dtb_arr, qs_arr, ks_arr, tab_arr, hk, hv, dk, dv, t_len, true, st);
        defer out6.deinit();
        const y6 = try alloc.alloc(f32, t_u * hv_u * dv_u);
        defer alloc.free(y6);
        const gb6 = try alloc.alloc(f32, t_u * hv_u * 2);
        defer alloc.free(gb6);
        try evalArrayF32(out6.y, y6.len, y6, st);
        try evalArrayF32(out6.gb, gb6.len, gb6, st);
        for (y6) |v| if (!std.math.isFinite(v)) return error.ParityTestFailed;
        for (gb6) |v| if (!std.math.isFinite(v)) return error.ParityTestFailed;

        // EPI_MODE == 11 (strided, a = +100.0)
        var out11 = try gdnVerifyTreeStridedSingleDispatch(j1_arr, a1_arr, b1_arr, hv, 0, 0, cs1_arr, ssm1_arr, cw_arr, alog_arr, dtb_arr, qs_arr, ks_arr, tab_arr, nw_arr, 1e-6, hk, hv, dk, dv, t_len, true, .bfloat16, st);
        defer out11.deinit();
        const xr11 = try alloc.alloc(f32, t_u * hv_u * dv_u);
        defer alloc.free(xr11);
        const gb11 = try alloc.alloc(f32, t_u * hv_u * 2);
        defer alloc.free(gb11);
        try evalArrayF32(out11.x_rot, xr11.len, xr11, st);
        try evalArrayF32(out11.gb, gb11.len, gb11, st);
        for (xr11) |v| if (!std.math.isFinite(v)) return error.ParityTestFailed;
        for (gb11) |v| if (!std.math.isFinite(v)) return error.ParityTestFailed;
        for (gb6, gb11) |v6, v11| {
            if (@as(u32, @bitCast(v6)) != @as(u32, @bitCast(v11))) return error.ParityTestFailed;
        }

        // Batched decode wrapper gdnDecodeBatchSingleDispatch vs gdnVerifyTreeBatchSingleDispatchWithFinalState
        const jb_arr = mlx.mlx_array_new_data(j_raw.ptr, &[_]c_int{ 1, batch * t_len, qs_i }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(jb_arr);
        const xb_arr = mlx.mlx_array_new_data(x_raw.ptr, &[_]c_int{ 1, batch * t_len, k_dim }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(xb_arr);
        const wab_arr = mlx.mlx_array_new_data(wab_raw.ptr, &[_]c_int{ k_dim, 2 * hv }, 2, .bfloat16);
        defer _ = mlx.mlx_array_free(wab_arr);
        const csb_arr = mlx.mlx_array_new_data(cs_raw.ptr, &[_]c_int{ batch, 3, c_dim }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(csb_arr);
        const ssmb_arr = mlx.mlx_array_new_data(ssm_raw.ptr, &[_]c_int{ batch, hv, dv, dk }, 4, .bfloat16);
        defer _ = mlx.mlx_array_free(ssmb_arr);

        var dec_b = try gdnDecodeBatchSingleDispatch(jb_arr, xb_arr, wab_arr, csb_arr, ssmb_arr, cw_arr, alog_arr, dtb_arr, qs_arr, ks_arr, nw_arr, 1e-6, hk, hv, dk, dv, batch, t_len, .bfloat16, st);
        defer dec_b.deinit();
        var ver_b = try gdnVerifyTreeBatchSingleDispatchWithFinalState(jb_arr, xb_arr, wab_arr, csb_arr, ssmb_arr, cw_arr, alog_arr, dtb_arr, qs_arr, ks_arr, nw_arr, 1e-6, hk, hv, dk, dv, batch, t_len, .bfloat16, st);
        defer ver_b.deinit();

        const xr_d = try alloc.alloc(f32, tot_u * hv_u * dv_u);
        defer alloc.free(xr_d);
        const xr_v = try alloc.alloc(f32, tot_u * hv_u * dv_u);
        defer alloc.free(xr_v);
        try evalArrayF32(dec_b.x_rot, xr_d.len, xr_d, st);
        try evalArrayF32(ver_b.x_rot, xr_v.len, xr_v, st);
        for (xr_d, xr_v) |dv0, vv0| {
            if (@as(u32, @bitCast(dv0)) != @as(u32, @bitCast(vv0))) return error.ParityTestFailed;
        }
        const co_d = try alloc.alloc(f32, b_u * 3 * c_u);
        defer alloc.free(co_d);
        const co_v = try alloc.alloc(f32, b_u * 3 * c_u);
        defer alloc.free(co_v);
        try evalArrayF32(dec_b.conv_out, co_d.len, co_d, st);
        try evalArrayF32(ver_b.conv_out, co_v.len, co_v, st);
        for (co_d, co_v) |dv0, vv0| {
            if (@as(u32, @bitCast(dv0)) != @as(u32, @bitCast(vv0))) return error.ParityTestFailed;
        }
        const so_d = try alloc.alloc(f32, b_u * hv_u * dv_u * dk_u);
        defer alloc.free(so_d);
        const so_v = try alloc.alloc(f32, b_u * hv_u * dv_u * dk_u);
        defer alloc.free(so_v);
        try evalArrayF32(dec_b.state_out, so_d.len, so_d, st);
        try evalArrayF32(ver_b.state_out, so_v.len, so_v, st);
        for (so_d, so_v) |dv0, vv0| {
            if (@as(u32, @bitCast(dv0)) != @as(u32, @bitCast(vv0))) return error.ParityTestFailed;
        }
    }

    // (b) TNX_ATTN_EPIQ_FAST=2 (EPI_MODE == 4) matches FAST=0 with 0-ULP across M = 77, 257, 1025
    {
        const h_count: c_int = 8;
        const q_stride: c_int = h_count * 512;
        const h_u: usize = @intCast(h_count);
        const cols: usize = h_u * 256;
        const q_str_u: usize = @intCast(q_stride);

        for ([_]c_int{ 77, 257, 1025 }, 0..) |m_rows, ci| {
            const m_u: usize = @intCast(m_rows);
            const a_raw = try alloc.alloc(u16, m_u * cols);
            defer alloc.free(a_raw);
            const q_raw = try alloc.alloc(u16, m_u * q_str_u);
            defer alloc.free(q_raw);

            var prng = std.Random.DefaultPrng.init(0x2A_0004 + ci);
            const rnd = prng.random();
            for (a_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.4);
            for (q_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.5);

            const a_arr = mlx.mlx_array_new_data(a_raw.ptr, &[_]c_int{ 1, h_count, m_rows, 256 }, 4, .bfloat16);
            defer _ = mlx.mlx_array_free(a_arr);
            const q_arr = mlx.mlx_array_new_data(q_raw.ptr, &[_]c_int{ 1, m_rows, q_stride }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(q_arr);

            var f0 = try attnGateMulQuantPrefillFastMode(a_arr, q_arr, h_count, m_rows, q_stride, null, 0, st);
            defer f0.deinit();
            var f2 = try attnGateMulQuantPrefillFastMode(a_arr, q_arr, h_count, m_rows, q_stride, null, 2, st);
            defer f2.deinit();

            var q0_i32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q0_i32);
            var q2_i32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q2_i32);
            try mlx.check(mlx.mlx_astype(&q0_i32, f0.q, .int32, st));
            try mlx.check(mlx.mlx_astype(&q2_i32, f2.q, .int32, st));
            const ev = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ q0_i32, f0.s, q2_i32, f2.s }, 4);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));

            const q0_p = (mlx.mlx_array_data_int32(q0_i32) orelse return error.ParityTestFailed)[0 .. m_u * cols];
            const q2_p = (mlx.mlx_array_data_int32(q2_i32) orelse return error.ParityTestFailed)[0 .. m_u * cols];
            const s0_p = (mlx.mlx_array_data_float32(f0.s) orelse return error.ParityTestFailed)[0 .. h_u * m_u];
            const s2_p = (mlx.mlx_array_data_float32(f2.s) orelse return error.ParityTestFailed)[0 .. h_u * m_u];

            for (q0_p, q2_p) |v0, v2| {
                if (v0 != v2) return error.ParityTestFailed;
            }
            for (s0_p, s2_p) |v0, v2| {
                if (@as(u32, @bitCast(v0)) != @as(u32, @bitCast(v2))) return error.ParityTestFailed;
            }
        }
    }

    // (c) attnPrepFromJoinedWithIdxQ: RD = 32, 64, 128 parity (+ float16) and RD = 256 rejection
    {
        const hq: c_int = 4;
        const hk: c_int = 2;
        const seq: c_int = 4;
        const n_idx: c_int = 2;
        const idx_hd: c_int = 128;
        const j_stride: c_int = hq * 512 + 2 * hk * 256 + (n_idx + 1) * idx_hd;
        const s_u: usize = @intCast(seq);
        const js_u: usize = @intCast(j_stride);
        const eps: f32 = 1e-6;

        var prng = std.Random.DefaultPrng.init(0x2A_0008);
        const rnd = prng.random();

        const j_f32 = try alloc.alloc(f32, s_u * js_u);
        defer alloc.free(j_f32);
        for (j_f32) |*p| p.* = rnd.floatNorm(f32) * 0.5;
        const qw_f32 = try alloc.alloc(f32, 256);
        defer alloc.free(qw_f32);
        for (qw_f32) |*p| p.* = 1.0 + rnd.floatNorm(f32) * 0.2;
        const kw_f32 = try alloc.alloc(f32, 256);
        defer alloc.free(kw_f32);
        for (kw_f32) |*p| p.* = 1.0 + rnd.floatNorm(f32) * 0.2;
        const iqw_f32 = try alloc.alloc(f32, @intCast(idx_hd));
        defer alloc.free(iqw_f32);
        for (iqw_f32) |*p| p.* = 1.0 + rnd.floatNorm(f32) * 0.2;

        const j_f32_arr = mlx.mlx_array_new_data(j_f32.ptr, &[_]c_int{ seq, j_stride }, 2, .float32);
        defer _ = mlx.mlx_array_free(j_f32_arr);
        const qw_f32_arr = mlx.mlx_array_new_data(qw_f32.ptr, &[_]c_int{256}, 1, .float32);
        defer _ = mlx.mlx_array_free(qw_f32_arr);
        const kw_f32_arr = mlx.mlx_array_new_data(kw_f32.ptr, &[_]c_int{256}, 1, .float32);
        defer _ = mlx.mlx_array_free(kw_f32_arr);
        const iqw_f32_arr = mlx.mlx_array_new_data(iqw_f32.ptr, &[_]c_int{idx_hd}, 1, .float32);
        defer _ = mlx.mlx_array_free(iqw_f32_arr);

        for ([_]mlx.mlx_dtype{ .bfloat16, .float16 }) |dt| {
            var j_dt = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(j_dt);
            var qw_dt = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(qw_dt);
            var kw_dt = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(kw_dt);
            var iqw_dt = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(iqw_dt);
            try mlx.check(mlx.mlx_astype(&j_dt, j_f32_arr, dt, st));
            try mlx.check(mlx.mlx_astype(&qw_dt, qw_f32_arr, dt, st));
            try mlx.check(mlx.mlx_astype(&kw_dt, kw_f32_arr, dt, st));
            try mlx.check(mlx.mlx_astype(&iqw_dt, iqw_f32_arr, dt, st));

            const j_dt_f = try alloc.alloc(f32, j_f32.len);
            defer alloc.free(j_dt_f);
            const iqw_dt_f = try alloc.alloc(f32, iqw_f32.len);
            defer alloc.free(iqw_dt_f);
            try evalArrayF32(j_dt, j_dt_f.len, j_dt_f, st);
            try evalArrayF32(iqw_dt, iqw_dt_f.len, iqw_dt_f, st);

            for ([_]c_int{ 32, 64, 128 }) |rd| {
                const rd_u: usize = @intCast(rd);
                const half_iq = rd_u / 2;
                const ang_raw = try alloc.alloc(f32, s_u * rd_u);
                defer alloc.free(ang_raw);
                for (0..s_u) |si| {
                    for (0..half_iq) |pi| {
                        const th = @as(f32, @floatFromInt(si + 3)) * 0.17 / @as(f32, @floatFromInt(pi + 1));
                        ang_raw[si * rd_u + pi] = @cos(th);
                        ang_raw[si * rd_u + half_iq + pi] = @sin(th);
                    }
                }
                const ang_arr = mlx.mlx_array_new_data(ang_raw.ptr, &[_]c_int{seq * rd}, 1, .float32);
                defer _ = mlx.mlx_array_free(ang_arr);

                var ap = try attnPrepFromJoinedWithIdxQ(j_dt, qw_dt, kw_dt, iqw_dt, ang_arr, hq, hk, seq, rd, n_idx, idx_hd, true, eps, st);
                defer ap.deinit();
                const oqi = try alloc.alloc(f32, @as(usize, @intCast(n_idx)) * s_u * @as(usize, @intCast(idx_hd)));
                defer alloc.free(oqi);
                try evalArrayF32(ap.q_idx, oqi.len, oqi, st);

                const idxq_off = @as(usize, @intCast(hq)) * 512 + 2 * @as(usize, @intCast(hk)) * 256;
                for (0..@as(usize, @intCast(n_idx))) |ih| {
                    for (0..s_u) |si| {
                        var ss: f32 = 0.0;
                        const src = j_dt_f[si * js_u + idxq_off + ih * @as(usize, @intCast(idx_hd)) ..][0..128];
                        for (src) |fv| ss += fv * fv;
                        const inv = 1.0 / @sqrt(ss / 128.0 + eps);
                        var nrm: [128]f32 = undefined;
                        for (0..128) |di| nrm[di] = (src[di] * inv) * iqw_dt_f[di];
                        const ar = ang_raw[si * rd_u ..];
                        for (0..128) |di| {
                            const ref_v = if (di >= rd_u) nrm[di] else if (di < half_iq) (nrm[di] * ar[di] - nrm[di + half_iq] * ar[half_iq + di]) else (nrm[di - half_iq] * ar[di] + nrm[di] * ar[di - half_iq]);
                            const got_v = oqi[(ih * s_u + si) * 128 + di];
                            if (!std.math.isFinite(got_v) or @abs(got_v - ref_v) > 2e-2 * @max(1.0, @abs(ref_v))) {
                                return error.ParityTestFailed;
                            }
                        }
                    }
                }
            }

            const ang256 = try alloc.alloc(f32, s_u * 256);
            defer alloc.free(ang256);
            @memset(ang256, 1.0);
            const ang256_arr = mlx.mlx_array_new_data(ang256.ptr, &[_]c_int{seq * 256}, 1, .float32);
            defer _ = mlx.mlx_array_free(ang256_arr);
            if (attnPrepFromJoinedWithIdxQ(j_dt, qw_dt, kw_dt, iqw_dt, ang256_arr, hq, hk, seq, 256, n_idx, idx_hd, true, eps, st)) |bad_ap_val| {
                var bad = bad_ap_val;
                bad.deinit();
                return error.ParityTestFailed;
            } else |err| {
                if (err != error.TurboNaxBadShape) return error.ParityTestFailed;
            }
        }
    }

    std.debug.print("gpu-nax epilogue: bugfix parity (softplus a=+100 M6/M11 + gdnDecodeBatch + EPIQ_FAST=2 0-ULP + idx_q RD32/64/128) -> ok\n", .{});
}

/// GPU parity + 30-layer warm microbenchmark for Wave 4 GDN batch optimizations (`B=16, W=4` and `B=16, W=5`):
///   1. `gdnCommitBatchFromIn` (`STATE_OUT == 2` + `FROM_IN == 1`) vs `gdnCommitBatch` (`STATE_OUT == 3` + `FROM_IN == 0`):
///      0-ULP bit-for-bit across mixed `path_lens` (including `L_safe == 1` and `L_safe == W`), all-root `L_safe == 1`, and 0-ULP repeat.
///   2. `gdnVerifyTreeBatchSingleDispatchI8` (`OUT_I8 == 1`) vs `OUT_I8 == 0 -> quantizeI8(h=0)`:
///      dequantized `cosine > 0.9999`, `STATE_OUT=2` vs `STATE_OUT=3` 0-ULP, and 0-ULP repeat.
///   3. 30-layer warm GPU microbenchmark at `B=16, W=4` and `B=16, W=5`:
///      `STATE_OUT=3 bf16` vs `STATE_OUT=2 bf16` vs `STATE_OUT=2 OUT_I8=1` (plus `STATE_OUT=3 bf16 + quantizeI8(h=0)`).
pub fn runWave4GdnBatchParity(st: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    const tnx_root = @import("../root.zig");
    const alloc = std.heap.c_allocator;

    const nowMs = struct {
        fn get() f64 {
            var ts: std.c.timespec = undefined;
            _ = std.c.clock_gettime(.MONOTONIC, &ts);
            return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) / 1_000_000.0;
        }
    }.get;

    const hk: c_int = 16;
    const hv: c_int = 32;
    const dk: c_int = 128;
    const dv: c_int = 128;
    const k_dim: c_int = 2048;
    const batch: c_int = 16;
    const b_u: usize = @intCast(batch);
    const hv_u: usize = @intCast(hv);
    const dk_u: usize = @intCast(dk);
    const dv_u: usize = @intCast(dv);
    const k_u: usize = @intCast(k_dim);
    const c_dim: c_int = 2 * hk * dk + hv * dv;
    const c_u: usize = @intCast(c_dim);
    const qs_i: c_int = c_dim + hv * dv;
    const qs_u: usize = @intCast(qs_i);
    const st_len_1: usize = hv_u * dv_u * dk_u;
    const st_len_b: usize = b_u * st_len_1;
    const cv_len_b: usize = b_u * 3 * c_u;
    const nb_u: usize = hv_u / 2;
    const cols_u: usize = hv_u * dv_u;
    const fmt_h0: tnx_root.w8a8_block_f64.Format = .{ .h = 0, .scale = .block, .b = 256, .wrow = false };

    var prng = std.Random.DefaultPrng.init(0x04_6D4B);
    const rnd = prng.random();

    const wab_raw = try alloc.alloc(u16, k_u * 2 * hv_u);
    defer alloc.free(wab_raw);
    for (wab_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.08);
    const cs_raw = try alloc.alloc(u16, cv_len_b);
    defer alloc.free(cs_raw);
    for (cs_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.25);
    const ssm_raw = try alloc.alloc(f32, st_len_b);
    defer alloc.free(ssm_raw);
    for (ssm_raw) |*p| p.* = rnd.floatNorm(f32) * 0.15;
    const cw_raw = try alloc.alloc(u16, 4 * c_u);
    defer alloc.free(cw_raw);
    for (cw_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.25);
    const alog_raw = try alloc.alloc(u16, hv_u);
    defer alloc.free(alog_raw);
    for (alog_raw) |*p| p.* = host.bf16Bits(-0.5 + rnd.floatNorm(f32) * 0.2);
    const dtb_raw = try alloc.alloc(u16, hv_u);
    defer alloc.free(dtb_raw);
    for (dtb_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.3);
    const nw_raw = try alloc.alloc(u16, dv_u);
    defer alloc.free(nw_raw);
    for (nw_raw) |*p| p.* = host.bf16Bits(1.0 + rnd.floatNorm(f32) * 0.1);
    const qs_val = [_]u16{host.bf16Bits(1.0 / @sqrt(@as(f32, @floatFromInt(dk))))};
    const ks_val = [_]u16{host.bf16Bits(1.0 / @sqrt(@as(f32, @floatFromInt(dk))))};

    const wab_arr = mlx.mlx_array_new_data(wab_raw.ptr, &[_]c_int{ k_dim, 2 * hv }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(wab_arr);
    const cs_arr = mlx.mlx_array_new_data(cs_raw.ptr, &[_]c_int{ batch, 3, c_dim }, 3, .bfloat16);
    defer _ = mlx.mlx_array_free(cs_arr);
    const ssm_arr = mlx.mlx_array_new_data(ssm_raw.ptr, &[_]c_int{ batch, hv, dv, dk }, 4, .float32);
    defer _ = mlx.mlx_array_free(ssm_arr);
    const cw_arr = mlx.mlx_array_new_data(cw_raw.ptr, &[_]c_int{ 4, c_dim }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(cw_arr);
    const alog_arr = mlx.mlx_array_new_data(alog_raw.ptr, &[_]c_int{hv}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(alog_arr);
    const dtb_arr = mlx.mlx_array_new_data(dtb_raw.ptr, &[_]c_int{hv}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(dtb_arr);
    const qs_arr = mlx.mlx_array_new_data(&qs_val, &[_]c_int{1}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(qs_arr);
    const ks_arr = mlx.mlx_array_new_data(&ks_val, &[_]c_int{1}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(ks_arr);
    const nw_arr = mlx.mlx_array_new_data(nw_raw.ptr, &[_]c_int{dv}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(nw_arr);

    const st_ref_buf = try alloc.alloc(f32, st_len_b);
    defer alloc.free(st_ref_buf);
    const st_got_buf = try alloc.alloc(f32, st_len_b);
    defer alloc.free(st_got_buf);
    const st_rep_buf = try alloc.alloc(f32, st_len_b);
    defer alloc.free(st_rep_buf);
    const cv_ref_buf = try alloc.alloc(f32, cv_len_b);
    defer alloc.free(cv_ref_buf);
    const cv_got_buf = try alloc.alloc(f32, cv_len_b);
    defer alloc.free(cv_got_buf);
    const cv_rep_buf = try alloc.alloc(f32, cv_len_b);
    defer alloc.free(cv_rep_buf);

    for ([_]c_int{ 4, 5 }) |t_len| {
        const t_u: usize = @intCast(t_len);
        const tot_i: c_int = batch * t_len;
        const tot_u: usize = b_u * t_u;

        const j_raw = try alloc.alloc(u16, tot_u * qs_u);
        defer alloc.free(j_raw);
        for (j_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.35);
        const x_raw = try alloc.alloc(u16, tot_u * k_u);
        defer alloc.free(x_raw);
        for (x_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.25);

        const j_arr = mlx.mlx_array_new_data(j_raw.ptr, &[_]c_int{ 1, tot_i, qs_i }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(j_arr);
        const x_arr = mlx.mlx_array_new_data(x_raw.ptr, &[_]c_int{ 1, tot_i, k_dim }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(x_arr);

        var bat_s3 = try gdnVerifyTreeBatchSingleDispatchWithRootAndFinalState(
            j_arr, x_arr, wab_arr, cs_arr, ssm_arr, cw_arr, alog_arr, dtb_arr, qs_arr, ks_arr, nw_arr, 1e-6, hk, hv, dk, dv, batch, t_len, .bfloat16, st,
        );
        defer bat_s3.deinit();
        var bat_s2 = try gdnVerifyTreeBatchSingleDispatchWithFinalState(
            j_arr, x_arr, wab_arr, cs_arr, ssm_arr, cw_arr, alog_arr, dtb_arr, qs_arr, ks_arr, nw_arr, 1e-6, hk, hv, dk, dv, batch, t_len, .bfloat16, st,
        );
        defer bat_s2.deinit();

        // (1) Opt 1: gdnCommitBatchFromIn (STATE_OUT=2 + FROM_IN=1) vs gdnCommitBatch (STATE_OUT=3 + FROM_IN=0)
        // Test both mixed path_lens (covering 1..W incl. L_safe==1 and L_safe==W) and all-root (L_safe==1).
        var pl_cases: [2][16]i32 = @splat(@splat(1));
        for (0..b_u) |bi| {
            pl_cases[0][bi] = @intCast((bi % t_u) + 1);
            pl_cases[1][bi] = 1;
        }
        for (pl_cases) |pl_host| {
            const pl_arr = mlx.mlx_array_new_data(&pl_host, &[_]c_int{batch}, 1, .int32);
            defer _ = mlx.mlx_array_free(pl_arr);

            var cb_ref = try gdnCommitBatch(
                bat_s3.state_root, bat_s3.state_out, bat_s3.k, bat_s3.v, bat_s3.gb, bat_s3.conv_input, pl_arr, hk, hv, dk, dv, st,
            );
            defer cb_ref.deinit();
            var cb_in = try gdnCommitBatchFromIn(
                ssm_arr, bat_s2.state_out, bat_s2.k, bat_s2.v, bat_s2.gb, bat_s2.conv_input, pl_arr, hk, hv, dk, dv, st,
            );
            defer cb_in.deinit();
            var cb_rep = try gdnCommitBatchFromIn(
                ssm_arr, bat_s2.state_out, bat_s2.k, bat_s2.v, bat_s2.gb, bat_s2.conv_input, pl_arr, hk, hv, dk, dv, st,
            );
            defer cb_rep.deinit();

            try evalArrayF32(cb_ref.next_state, st_len_b, st_ref_buf, st);
            try evalArrayF32(cb_in.next_state, st_len_b, st_got_buf, st);
            try evalArrayF32(cb_rep.next_state, st_len_b, st_rep_buf, st);
            try evalArrayF32(cb_ref.next_conv, cv_len_b, cv_ref_buf, st);
            try evalArrayF32(cb_in.next_conv, cv_len_b, cv_got_buf, st);
            try evalArrayF32(cb_rep.next_conv, cv_len_b, cv_rep_buf, st);

            for (st_ref_buf, st_got_buf, st_rep_buf) |rv, gv, pv| {
                if (@as(u32, @bitCast(rv)) != @as(u32, @bitCast(gv)) or @as(u32, @bitCast(gv)) != @as(u32, @bitCast(pv))) {
                    return error.ParityTestFailed;
                }
            }
            for (cv_ref_buf, cv_got_buf, cv_rep_buf) |rv, gv, pv| {
                if (@as(u32, @bitCast(rv)) != @as(u32, @bitCast(gv)) or @as(u32, @bitCast(gv)) != @as(u32, @bitCast(pv))) {
                    return error.ParityTestFailed;
                }
            }
        }

        // (2) Opt 2: OUT_I8 == 1 vs OUT_I8 == 0 -> quantizeI8(h=0) (cosine > 0.9999 + 0-ULP repeat)
        var bat_i8_s2 = try gdnVerifyTreeBatchSingleDispatchI8(
            j_arr, x_arr, wab_arr, cs_arr, ssm_arr, cw_arr, alog_arr, dtb_arr, qs_arr, ks_arr, nw_arr, 1e-6, hk, hv, dk, dv, batch, t_len, 2, st,
        );
        defer bat_i8_s2.deinit();
        var bat_i8_s3 = try gdnVerifyTreeBatchSingleDispatchI8(
            j_arr, x_arr, wab_arr, cs_arr, ssm_arr, cw_arr, alog_arr, dtb_arr, qs_arr, ks_arr, nw_arr, 1e-6, hk, hv, dk, dv, batch, t_len, 3, st,
        );
        defer bat_i8_s3.deinit();
        var bat_i8_rep = try gdnVerifyTreeBatchSingleDispatchI8(
            j_arr, x_arr, wab_arr, cs_arr, ssm_arr, cw_arr, alog_arr, dtb_arr, qs_arr, ks_arr, nw_arr, 1e-6, hk, hv, dk, dv, batch, t_len, 2, st,
        );
        defer bat_i8_rep.deinit();
        var qa_ref = try tnx_root.quantizeI8(bat_s2.x_rot, fmt_h0, .x, st);
        defer qa_ref.deinit();

        try evalArrayF32(bat_s2.state_out, st_len_b, st_ref_buf, st);
        try evalArrayF32(bat_i8_s2.state_out, st_len_b, st_got_buf, st);
        for (st_ref_buf, st_got_buf) |rv, gv| {
            if (@as(u32, @bitCast(rv)) != @as(u32, @bitCast(gv))) return error.ParityTestFailed;
        }

        var q2_i32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q2_i32);
        var q3_i32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q3_i32);
        var qr_i32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(qr_i32);
        var qref_i32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(qref_i32);
        try mlx.check(mlx.mlx_astype(&q2_i32, bat_i8_s2.out_q, .int32, st));
        try mlx.check(mlx.mlx_astype(&q3_i32, bat_i8_s3.out_q, .int32, st));
        try mlx.check(mlx.mlx_astype(&qr_i32, bat_i8_rep.out_q, .int32, st));
        try mlx.check(mlx.mlx_astype(&qref_i32, qa_ref.q, .int32, st));

        const ev_i8 = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{
            q2_i32, bat_i8_s2.out_s, q3_i32, bat_i8_s3.out_s, qr_i32, bat_i8_rep.out_s, qref_i32, qa_ref.s,
        }, 8);
        defer _ = mlx.mlx_vector_array_free(ev_i8);
        try mlx.check(mlx.mlx_eval(ev_i8));

        const q2_p = (mlx.mlx_array_data_int32(q2_i32) orelse return error.ParityTestFailed)[0 .. tot_u * cols_u];
        const q3_p = (mlx.mlx_array_data_int32(q3_i32) orelse return error.ParityTestFailed)[0 .. tot_u * cols_u];
        const qr_p = (mlx.mlx_array_data_int32(qr_i32) orelse return error.ParityTestFailed)[0 .. tot_u * cols_u];
        const qref_p = (mlx.mlx_array_data_int32(qref_i32) orelse return error.ParityTestFailed)[0 .. tot_u * cols_u];
        const s2_p = (mlx.mlx_array_data_float32(bat_i8_s2.out_s) orelse return error.ParityTestFailed)[0 .. nb_u * tot_u];
        const s3_p = (mlx.mlx_array_data_float32(bat_i8_s3.out_s) orelse return error.ParityTestFailed)[0 .. nb_u * tot_u];
        const sr_p = (mlx.mlx_array_data_float32(bat_i8_rep.out_s) orelse return error.ParityTestFailed)[0 .. nb_u * tot_u];
        const sref_p = (mlx.mlx_array_data_float32(qa_ref.s) orelse return error.ParityTestFailed)[0 .. nb_u * tot_u];

        for (q2_p, q3_p, qr_p) |v2, v3, vr| {
            if (v2 != v3 or v2 != vr) return error.ParityTestFailed;
        }
        for (s2_p, s3_p, sr_p) |v2, v3, vr| {
            if (@as(u32, @bitCast(v2)) != @as(u32, @bitCast(v3)) or @as(u32, @bitCast(v2)) != @as(u32, @bitCast(vr))) {
                return error.ParityTestFailed;
            }
        }

        var dot_i8: f64 = 0.0;
        var na_i8: f64 = 0.0;
        var nb_i8: f64 = 0.0;
        for (0..tot_u) |r_idx| {
            for (0..nb_u) |blk_idx| {
                const sc_got: f64 = s2_p[blk_idx * tot_u + r_idx];
                const sc_ref: f64 = sref_p[blk_idx * tot_u + r_idx];
                const base_col = r_idx * cols_u + blk_idx * 256;
                for (0..256) |e_idx| {
                    const vg = @as(f64, @floatFromInt(q2_p[base_col + e_idx])) * sc_got;
                    const vr = @as(f64, @floatFromInt(qref_p[base_col + e_idx])) * sc_ref;
                    dot_i8 += vg * vr;
                    na_i8 += vg * vg;
                    nb_i8 += vr * vr;
                }
            }
        }
        const cos_i8 = dot_i8 / (@sqrt(na_i8 * nb_i8) + 1e-30);
        if (!(cos_i8 > 0.9999)) {
            std.debug.print("gpu-nax epilogue wave4 OUT_I8 B=16 W={d}: cos={d:.6} -> FAIL\n", .{ t_len, cos_i8 });
            return error.ParityTestFailed;
        }

        // (3) 30-layer warm GPU microbenchmark: STATE_OUT=3 bf16 vs STATE_OUT=2 bf16 vs STATE_OUT=2 OUT_I8=1 vs S3+qI8
        var mode_ms: [4]f64 = .{ 0.0, 0.0, 0.0, 0.0 };
        for (0..4) |mode| {
            const n_waves: usize = 3;
            var sum_ms: f64 = 0.0;
            for (0..(1 + n_waves)) |wave| {
                const t0 = nowMs();
                var cur_ssm = ssm_arr;
                var cur_ssm_owned = false;
                defer if (cur_ssm_owned) {
                    _ = mlx.mlx_array_free(cur_ssm);
                };
                var cur_conv = cs_arr;
                var cur_conv_owned = false;
                defer if (cur_conv_owned) {
                    _ = mlx.mlx_array_free(cur_conv);
                };
                var keep_arrs: [62]mlx.mlx_array = @splat(.{ .ctx = null });
                var keep_n: usize = 0;
                defer for (0..keep_n) |ki| {
                    if (keep_arrs[ki].ctx != null) _ = mlx.mlx_array_free(keep_arrs[ki]);
                };

                for (0..30) |li| {
                    switch (mode) {
                        0 => {
                            var rec = try gdnVerifyTreeBatchSingleDispatchWithRootAndFinalState(
                                j_arr, x_arr, wab_arr, cur_conv, cur_ssm, cw_arr, alog_arr, dtb_arr, qs_arr, ks_arr, nw_arr, 1e-6, hk, hv, dk, dv, batch, t_len, .bfloat16, st,
                            );
                            defer rec.deinit();
                            if (cur_ssm_owned) _ = mlx.mlx_array_free(cur_ssm);
                            cur_ssm = rec.state_out;
                            rec.state_out = .{ .ctx = null };
                            cur_ssm_owned = true;
                            if (cur_conv_owned) _ = mlx.mlx_array_free(cur_conv);
                            cur_conv = rec.conv_out;
                            rec.conv_out = .{ .ctx = null };
                            cur_conv_owned = true;
                            if (li == 29) {
                                keep_arrs[keep_n] = rec.x_rot;
                                rec.x_rot = .{ .ctx = null };
                                keep_n += 1;
                                keep_arrs[keep_n] = rec.state_root;
                                rec.state_root = .{ .ctx = null };
                                keep_n += 1;
                            }
                        },
                        1 => {
                            var rec = try gdnVerifyTreeBatchSingleDispatchWithFinalState(
                                j_arr, x_arr, wab_arr, cur_conv, cur_ssm, cw_arr, alog_arr, dtb_arr, qs_arr, ks_arr, nw_arr, 1e-6, hk, hv, dk, dv, batch, t_len, .bfloat16, st,
                            );
                            defer rec.deinit();
                            if (cur_ssm_owned) _ = mlx.mlx_array_free(cur_ssm);
                            cur_ssm = rec.state_out;
                            rec.state_out = .{ .ctx = null };
                            cur_ssm_owned = true;
                            if (cur_conv_owned) _ = mlx.mlx_array_free(cur_conv);
                            cur_conv = rec.conv_out;
                            rec.conv_out = .{ .ctx = null };
                            cur_conv_owned = true;
                            if (li == 29) {
                                keep_arrs[keep_n] = rec.x_rot;
                                rec.x_rot = .{ .ctx = null };
                                keep_n += 1;
                            }
                        },
                        2 => {
                            var rec = try gdnVerifyTreeBatchSingleDispatchI8(
                                j_arr, x_arr, wab_arr, cur_conv, cur_ssm, cw_arr, alog_arr, dtb_arr, qs_arr, ks_arr, nw_arr, 1e-6, hk, hv, dk, dv, batch, t_len, 2, st,
                            );
                            defer rec.deinit();
                            if (cur_ssm_owned) _ = mlx.mlx_array_free(cur_ssm);
                            cur_ssm = rec.state_out;
                            rec.state_out = .{ .ctx = null };
                            cur_ssm_owned = true;
                            if (cur_conv_owned) _ = mlx.mlx_array_free(cur_conv);
                            cur_conv = rec.conv_out;
                            rec.conv_out = .{ .ctx = null };
                            cur_conv_owned = true;
                            if (li == 29) {
                                keep_arrs[keep_n] = rec.out_q;
                                rec.out_q = .{ .ctx = null };
                                keep_n += 1;
                                keep_arrs[keep_n] = rec.out_s;
                                rec.out_s = .{ .ctx = null };
                                keep_n += 1;
                            }
                        },
                        else => {
                            var rec = try gdnVerifyTreeBatchSingleDispatchWithRootAndFinalState(
                                j_arr, x_arr, wab_arr, cur_conv, cur_ssm, cw_arr, alog_arr, dtb_arr, qs_arr, ks_arr, nw_arr, 1e-6, hk, hv, dk, dv, batch, t_len, .bfloat16, st,
                            );
                            defer rec.deinit();
                            var qa_l = try tnx_root.quantizeI8(rec.x_rot, fmt_h0, .x, st);
                            defer qa_l.deinit();
                            keep_arrs[keep_n] = qa_l.q;
                            qa_l.q = .{ .ctx = null };
                            keep_n += 1;
                            keep_arrs[keep_n] = qa_l.s;
                            qa_l.s = .{ .ctx = null };
                            keep_n += 1;
                            if (cur_ssm_owned) _ = mlx.mlx_array_free(cur_ssm);
                            cur_ssm = rec.state_out;
                            rec.state_out = .{ .ctx = null };
                            cur_ssm_owned = true;
                            if (cur_conv_owned) _ = mlx.mlx_array_free(cur_conv);
                            cur_conv = rec.conv_out;
                            rec.conv_out = .{ .ctx = null };
                            cur_conv_owned = true;
                            if (li == 29) {
                                keep_arrs[keep_n] = rec.state_root;
                                rec.state_root = .{ .ctx = null };
                                keep_n += 1;
                            }
                        },
                    }
                }
                var ev_arrs: [64]mlx.mlx_array = undefined;
                ev_arrs[0] = cur_ssm;
                ev_arrs[1] = cur_conv;
                for (0..keep_n) |ki| ev_arrs[2 + ki] = keep_arrs[ki];
                const ev_w = mlx.mlx_vector_array_new_data(&ev_arrs, 2 + keep_n);
                defer _ = mlx.mlx_vector_array_free(ev_w);
                try mlx.check(mlx.mlx_eval(ev_w));
                const dt_ms = nowMs() - t0;
                if (wave > 0) sum_ms += dt_ms;
            }
            mode_ms[mode] = sum_ms / @as(f64, @floatFromInt(n_waves));
        }

        std.debug.print("[wave4-gdn-30L B=16 W={d}] S3_bf16={d:.2}ms | S2_bf16={d:.2}ms | S2_i8={d:.2}ms | S3_bf16+qI8={d:.2}ms | cos_i8={d:.6}\n", .{
            t_len, mode_ms[0], mode_ms[1], mode_ms[2], mode_ms[3], cos_i8,
        });
    }

    std.debug.print("gpu-nax epilogue: wave4 GDN batch parity (B=16 W=4,5; FROM_IN 0-ULP + OUT_I8 cos>0.9999 + 0-ULP repeat + 30L bench) -> ok\n", .{});
}

/// GPU parity + 30-layer warm microbenchmark for Wave 7C Fused GDN Lazy-Commit (`B=16, W=4`, plus `prev_W=5 -> W=4`):
///   1. `gdnCommitBatchFromInOnly` (`FROM_IN == 2`) vs `gdnCommitBatchFromIn` (`FROM_IN == 1`): 0-ULP bit-exact.
///   2. 2-round sequence with heterogeneous `prev_path_lens`: `(EPI_MODE=14 -> EPI_MODE=11)` vs single fused
///      `gdnVerifyTreeBatchLazyCommitI8` (`LAZY_COMMIT == 1`): 0-ULP bit-exact on `committed_state`, `out_q`, `out_s`,
///      `k`, `v`, `gb`, `conv_input` (for both `StT = f32` and `StT = bf16`, plus 0-ULP repeat).
///   3. 30-layer warm timing comparison at `B=16, W=4`: `separate` (`EPI_MODE=14 + EPI_MODE=11`) vs `fused_lazy`.
pub fn runWave7CGdnLazyCommitParity(st: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    const alloc = std.heap.c_allocator;

    const nowMs = struct {
        fn get() f64 {
            var ts: std.c.timespec = undefined;
            _ = std.c.clock_gettime(.MONOTONIC, &ts);
            return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) / 1_000_000.0;
        }
    }.get;

    const hk: c_int = 16;
    const hv: c_int = 32;
    const dk: c_int = 128;
    const dv: c_int = 128;
    const k_dim: c_int = 2048;
    const batch: c_int = 16;
    const b_u: usize = @intCast(batch);
    const hk_u: usize = @intCast(hk);
    const hv_u: usize = @intCast(hv);
    const dk_u: usize = @intCast(dk);
    const dv_u: usize = @intCast(dv);
    const k_u: usize = @intCast(k_dim);
    const c_dim: c_int = 2 * hk * dk + hv * dv;
    const c_u: usize = @intCast(c_dim);
    const qs_i: c_int = c_dim + hv * dv;
    const qs_u: usize = @intCast(qs_i);
    const st_len_b: usize = b_u * hv_u * dv_u * dk_u;
    const cv_len_b: usize = b_u * 3 * c_u;
    const nb_u: usize = hv_u / 2;
    const cols_u: usize = hv_u * dv_u;

    var prng = std.Random.DefaultPrng.init(0x7C_6D4B);
    const rnd = prng.random();

    const wab_raw = try alloc.alloc(u16, k_u * 2 * hv_u);
    defer alloc.free(wab_raw);
    for (wab_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.08);
    const cs_raw = try alloc.alloc(u16, cv_len_b);
    defer alloc.free(cs_raw);
    for (cs_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.25);
    const ssm_f32_raw = try alloc.alloc(f32, st_len_b);
    defer alloc.free(ssm_f32_raw);
    for (ssm_f32_raw) |*p| p.* = rnd.floatNorm(f32) * 0.15;
    const ssm_bf16_raw = try alloc.alloc(u16, st_len_b);
    defer alloc.free(ssm_bf16_raw);
    for (ssm_bf16_raw, ssm_f32_raw) |*dst_b, src_f| dst_b.* = host.bf16Bits(src_f);
    const cw_raw = try alloc.alloc(u16, 4 * c_u);
    defer alloc.free(cw_raw);
    for (cw_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.25);
    const alog_raw = try alloc.alloc(u16, hv_u);
    defer alloc.free(alog_raw);
    for (alog_raw) |*p| p.* = host.bf16Bits(-0.5 + rnd.floatNorm(f32) * 0.2);
    const dtb_raw = try alloc.alloc(u16, hv_u);
    defer alloc.free(dtb_raw);
    for (dtb_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.3);
    const nw_raw = try alloc.alloc(u16, dv_u);
    defer alloc.free(nw_raw);
    for (nw_raw) |*p| p.* = host.bf16Bits(1.0 + rnd.floatNorm(f32) * 0.1);
    const qs_val = [_]u16{host.bf16Bits(1.0 / @sqrt(@as(f32, @floatFromInt(dk))))};
    const ks_val = [_]u16{host.bf16Bits(1.0 / @sqrt(@as(f32, @floatFromInt(dk))))};

    const wab_arr = mlx.mlx_array_new_data(wab_raw.ptr, &[_]c_int{ k_dim, 2 * hv }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(wab_arr);
    const cs_arr = mlx.mlx_array_new_data(cs_raw.ptr, &[_]c_int{ batch, 3, c_dim }, 3, .bfloat16);
    defer _ = mlx.mlx_array_free(cs_arr);
    const ssm_f32_arr = mlx.mlx_array_new_data(ssm_f32_raw.ptr, &[_]c_int{ batch, hv, dv, dk }, 4, .float32);
    defer _ = mlx.mlx_array_free(ssm_f32_arr);
    const ssm_bf16_arr = mlx.mlx_array_new_data(ssm_bf16_raw.ptr, &[_]c_int{ batch, hv, dv, dk }, 4, .bfloat16);
    defer _ = mlx.mlx_array_free(ssm_bf16_arr);
    const cw_arr = mlx.mlx_array_new_data(cw_raw.ptr, &[_]c_int{ 4, c_dim }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(cw_arr);
    const alog_arr = mlx.mlx_array_new_data(alog_raw.ptr, &[_]c_int{hv}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(alog_arr);
    const dtb_arr = mlx.mlx_array_new_data(dtb_raw.ptr, &[_]c_int{hv}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(dtb_arr);
    const qs_arr = mlx.mlx_array_new_data(&qs_val, &[_]c_int{1}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(qs_arr);
    const ks_arr = mlx.mlx_array_new_data(&ks_val, &[_]c_int{1}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(ks_arr);
    const nw_arr = mlx.mlx_array_new_data(nw_raw.ptr, &[_]c_int{dv}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(nw_arr);

    const st_a = try alloc.alloc(f32, st_len_b);
    defer alloc.free(st_a);
    const st_b = try alloc.alloc(f32, st_len_b);
    defer alloc.free(st_b);
    const st_c = try alloc.alloc(f32, st_len_b);
    defer alloc.free(st_c);
    const cv_a = try alloc.alloc(f32, cv_len_b);
    defer alloc.free(cv_a);
    const cv_b = try alloc.alloc(f32, cv_len_b);
    defer alloc.free(cv_b);

    const Case = struct {
        prev_w: c_int,
        curr_w: c_int,
        pl: [16]i32,
        is_bf16: bool,
    };
    const cases = [_]Case{
        .{ .prev_w = 4, .curr_w = 4, .pl = .{ 1, 2, 3, 4, 1, 4, 2, 3, 2, 1, 4, 3, 3, 2, 1, 4 }, .is_bf16 = false },
        .{ .prev_w = 4, .curr_w = 4, .pl = .{ 1, 2, 3, 4, 1, 4, 2, 3, 2, 1, 4, 3, 3, 2, 1, 4 }, .is_bf16 = true },
        .{ .prev_w = 5, .curr_w = 4, .pl = .{ 1, 2, 3, 4, 5, 1, 5, 2, 4, 3, 2, 5, 1, 4, 3, 5 }, .is_bf16 = true },
    };

    for (cases) |tc| {
        const ssm_in = if (tc.is_bf16) ssm_bf16_arr else ssm_f32_arr;
        const prev_tot_i: c_int = batch * tc.prev_w;
        const prev_tot_u: usize = @intCast(prev_tot_i);
        const curr_tot_i: c_int = batch * tc.curr_w;
        const curr_tot_u: usize = @intCast(curr_tot_i);
        const curr_w_u: usize = @intCast(tc.curr_w);

        const j0_raw = try alloc.alloc(u16, prev_tot_u * qs_u);
        defer alloc.free(j0_raw);
        for (j0_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.35);
        const x0_raw = try alloc.alloc(u16, prev_tot_u * k_u);
        defer alloc.free(x0_raw);
        for (x0_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.25);

        const j1_raw = try alloc.alloc(u16, curr_tot_u * qs_u);
        defer alloc.free(j1_raw);
        for (j1_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.35);
        const x1_raw = try alloc.alloc(u16, curr_tot_u * k_u);
        defer alloc.free(x1_raw);
        for (x1_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.25);

        const j0_arr = mlx.mlx_array_new_data(j0_raw.ptr, &[_]c_int{ 1, prev_tot_i, qs_i }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(j0_arr);
        const x0_arr = mlx.mlx_array_new_data(x0_raw.ptr, &[_]c_int{ 1, prev_tot_i, k_dim }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(x0_arr);
        const j1_arr = mlx.mlx_array_new_data(j1_raw.ptr, &[_]c_int{ 1, curr_tot_i, qs_i }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(j1_arr);
        const x1_arr = mlx.mlx_array_new_data(x1_raw.ptr, &[_]c_int{ 1, curr_tot_i, k_dim }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(x1_arr);
        const pl_arr = mlx.mlx_array_new_data(&tc.pl, &[_]c_int{batch}, 1, .int32);
        defer _ = mlx.mlx_array_free(pl_arr);

        // Round 0 verify (also checks STATE_OUT=0 vs STATE_OUT=2 parity on k/v/gb/conv_input/out_q/out_s)
        var r0 = try gdnVerifyTreeBatchSingleDispatchI8(
            j0_arr, x0_arr, wab_arr, cs_arr, ssm_in, cw_arr, alog_arr, dtb_arr, qs_arr, ks_arr, nw_arr, 1e-6, hk, hv, dk, dv, batch, tc.prev_w, 2, st,
        );
        defer r0.deinit();

        // Reference commit (EPI_MODE=14 FROM_IN=1) + FROM_IN=2 parity
        var cb_ref = try gdnCommitBatchFromIn(
            ssm_in, r0.state_out, r0.k, r0.v, r0.gb, r0.conv_input, pl_arr, hk, hv, dk, dv, st,
        );
        defer cb_ref.deinit();
        var cb_only = try gdnCommitBatchFromInOnly(
            ssm_in, r0.k, r0.v, r0.gb, r0.conv_input, pl_arr, hk, hv, dk, dv, st,
        );
        defer cb_only.deinit();
        try evalArrayF32(cb_ref.next_state, st_len_b, st_a, st);
        try evalArrayF32(cb_only.next_state, st_len_b, st_b, st);
        try evalArrayF32(cb_ref.next_conv, cv_len_b, cv_a, st);
        try evalArrayF32(cb_only.next_conv, cv_len_b, cv_b, st);
        for (st_a, st_b) |ra, rb| {
            if (@as(u32, @bitCast(ra)) != @as(u32, @bitCast(rb))) return error.ParityTestFailed;
        }
        for (cv_a, cv_b) |ra, rb| {
            if (@as(u32, @bitCast(ra)) != @as(u32, @bitCast(rb))) return error.ParityTestFailed;
        }

        // Reference Round 1 verify
        var ref_r1 = try gdnVerifyTreeBatchSingleDispatchI8(
            j1_arr, x1_arr, wab_arr, cb_ref.next_conv, cb_ref.next_state, cw_arr, alog_arr, dtb_arr, qs_arr, ks_arr, nw_arr, 1e-6, hk, hv, dk, dv, batch, tc.curr_w, 2, st,
        );
        defer ref_r1.deinit();

        // Fused Lazy-Commit Round 1 verify (plus deterministic repeat)
        var lazy_r1 = try gdnVerifyTreeBatchLazyCommitI8(
            j1_arr, x1_arr, wab_arr, ssm_in, r0.k, r0.v, r0.gb, r0.conv_input, pl_arr, cw_arr, alog_arr, dtb_arr, qs_arr, ks_arr, nw_arr, 1e-6, hk, hv, dk, dv, batch, tc.curr_w, st,
        );
        defer lazy_r1.deinit();
        var lazy_rep = try gdnVerifyTreeBatchLazyCommitI8(
            j1_arr, x1_arr, wab_arr, ssm_in, r0.k, r0.v, r0.gb, r0.conv_input, pl_arr, cw_arr, alog_arr, dtb_arr, qs_arr, ks_arr, nw_arr, 1e-6, hk, hv, dk, dv, batch, tc.curr_w, st,
        );
        defer lazy_rep.deinit();

        // 0-ULP check on committed_state
        try evalArrayF32(lazy_r1.committed_state, st_len_b, st_b, st);
        try evalArrayF32(lazy_rep.committed_state, st_len_b, st_c, st);
        for (st_a, st_b, st_c) |ra, rb, rc| {
            if (@as(u32, @bitCast(ra)) != @as(u32, @bitCast(rb)) or @as(u32, @bitCast(rb)) != @as(u32, @bitCast(rc))) {
                return error.ParityTestFailed;
            }
        }

        // 0-ULP check on out_q and out_s
        var q_ref_i32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_ref_i32);
        var q_got_i32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_got_i32);
        var q_rep_i32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_rep_i32);
        try mlx.check(mlx.mlx_astype(&q_ref_i32, ref_r1.out_q, .int32, st));
        try mlx.check(mlx.mlx_astype(&q_got_i32, lazy_r1.out_q, .int32, st));
        try mlx.check(mlx.mlx_astype(&q_rep_i32, lazy_rep.out_q, .int32, st));
        const ev_qs = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{
            q_ref_i32, q_got_i32, q_rep_i32, ref_r1.out_s, lazy_r1.out_s, lazy_rep.out_s,
        }, 6);
        defer _ = mlx.mlx_vector_array_free(ev_qs);
        try mlx.check(mlx.mlx_eval(ev_qs));

        const qr_p = (mlx.mlx_array_data_int32(q_ref_i32) orelse return error.ParityTestFailed)[0 .. curr_tot_u * cols_u];
        const qg_p = (mlx.mlx_array_data_int32(q_got_i32) orelse return error.ParityTestFailed)[0 .. curr_tot_u * cols_u];
        const qp_p = (mlx.mlx_array_data_int32(q_rep_i32) orelse return error.ParityTestFailed)[0 .. curr_tot_u * cols_u];
        for (qr_p, qg_p, qp_p) |vr, vg, vp| {
            if (vr != vg or vg != vp) return error.ParityTestFailed;
        }
        const sr_p = (mlx.mlx_array_data_float32(ref_r1.out_s) orelse return error.ParityTestFailed)[0 .. nb_u * curr_tot_u];
        const sg_p = (mlx.mlx_array_data_float32(lazy_r1.out_s) orelse return error.ParityTestFailed)[0 .. nb_u * curr_tot_u];
        const sp_p = (mlx.mlx_array_data_float32(lazy_rep.out_s) orelse return error.ParityTestFailed)[0 .. nb_u * curr_tot_u];
        for (sr_p, sg_p, sp_p) |vr, vg, vp| {
            if (@as(u32, @bitCast(vr)) != @as(u32, @bitCast(vg)) or @as(u32, @bitCast(vg)) != @as(u32, @bitCast(vp))) {
                return error.ParityTestFailed;
            }
        }

        // 0-ULP check on pk, pv, pg, conv_input
        const pk_len: usize = b_u * curr_w_u * hk_u * dk_u;
        const pv_len: usize = b_u * curr_w_u * hv_u * dv_u;
        const pg_len: usize = b_u * curr_w_u * hv_u * 2;
        const ci_len: usize = b_u * (3 + curr_w_u) * c_u;
        const chk_a = try alloc.alloc(f32, @max(@max(pv_len, ci_len), pk_len));
        defer alloc.free(chk_a);
        const chk_b = try alloc.alloc(f32, chk_a.len);
        defer alloc.free(chk_b);
        const chk_c = try alloc.alloc(f32, chk_a.len);
        defer alloc.free(chk_c);

        inline for (.{
            .{ ref_r1.k, lazy_r1.k, lazy_rep.k, pk_len },
            .{ ref_r1.v, lazy_r1.v, lazy_rep.v, pv_len },
            .{ ref_r1.gb, lazy_r1.gb, lazy_rep.gb, pg_len },
            .{ ref_r1.conv_input, lazy_r1.conv_input, lazy_rep.conv_input, ci_len },
        }) |tup| {
            const n_el = tup[3];
            try evalArrayF32(tup[0], n_el, chk_a[0..n_el], st);
            try evalArrayF32(tup[1], n_el, chk_b[0..n_el], st);
            try evalArrayF32(tup[2], n_el, chk_c[0..n_el], st);
            for (chk_a[0..n_el], chk_b[0..n_el], chk_c[0..n_el]) |va, vb, vc| {
                if (@as(u32, @bitCast(va)) != @as(u32, @bitCast(vb)) or @as(u32, @bitCast(vb)) != @as(u32, @bitCast(vc))) {
                    return error.ParityTestFailed;
                }
            }
        }

        // 30-layer warm timing comparison at W=4 -> W=4
        if (tc.prev_w == 4 and tc.curr_w == 4) {
            const n_waves: usize = 3;
            var mode_ms: [2]f64 = .{ 0.0, 0.0 };
            for (0..2) |mode_i| {
                var sum_ms: f64 = 0.0;
                for (0..(1 + n_waves)) |wave| {
                    const t0 = nowMs();
                    var cur_ssm = ssm_in;
                    var cur_ssm_owned = false;
                    defer if (cur_ssm_owned) {
                        _ = mlx.mlx_array_free(cur_ssm);
                    };
                    var keep_q: mlx.mlx_array = .{ .ctx = null };
                    var keep_s: mlx.mlx_array = .{ .ctx = null };
                    defer if (keep_q.ctx != null) {
                        _ = mlx.mlx_array_free(keep_q);
                    };
                    defer if (keep_s.ctx != null) {
                        _ = mlx.mlx_array_free(keep_s);
                    };
                    for (0..30) |li| {
                        if (mode_i == 0) {
                            var cb = try gdnCommitBatchFromIn(
                                cur_ssm, r0.state_out, r0.k, r0.v, r0.gb, r0.conv_input, pl_arr, hk, hv, dk, dv, st,
                            );
                            defer cb.deinit();
                            var rec = try gdnVerifyTreeBatchSingleDispatchI8(
                                j1_arr, x1_arr, wab_arr, cb.next_conv, cb.next_state, cw_arr, alog_arr, dtb_arr, qs_arr, ks_arr, nw_arr, 1e-6, hk, hv, dk, dv, batch, tc.curr_w, 2, st,
                            );
                            defer rec.deinit();
                            if (cur_ssm_owned) _ = mlx.mlx_array_free(cur_ssm);
                            cur_ssm = rec.state_out;
                            rec.state_out = .{ .ctx = null };
                            cur_ssm_owned = true;
                            if (li == 29) {
                                keep_q = rec.out_q;
                                rec.out_q = .{ .ctx = null };
                                keep_s = rec.out_s;
                                rec.out_s = .{ .ctx = null };
                            }
                        } else {
                            var rec = try gdnVerifyTreeBatchLazyCommitI8(
                                j1_arr, x1_arr, wab_arr, cur_ssm, r0.k, r0.v, r0.gb, r0.conv_input, pl_arr, cw_arr, alog_arr, dtb_arr, qs_arr, ks_arr, nw_arr, 1e-6, hk, hv, dk, dv, batch, tc.curr_w, st,
                            );
                            defer rec.deinit();
                            if (cur_ssm_owned) _ = mlx.mlx_array_free(cur_ssm);
                            cur_ssm = rec.committed_state;
                            rec.committed_state = .{ .ctx = null };
                            cur_ssm_owned = true;
                            if (li == 29) {
                                keep_q = rec.out_q;
                                rec.out_q = .{ .ctx = null };
                                keep_s = rec.out_s;
                                rec.out_s = .{ .ctx = null };
                            }
                        }
                    }
                    const ev_w = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ cur_ssm, keep_q, keep_s }, 3);
                    defer _ = mlx.mlx_vector_array_free(ev_w);
                    try mlx.check(mlx.mlx_eval(ev_w));
                    const dt_ms = nowMs() - t0;
                    if (wave > 0) sum_ms += dt_ms;
                }
                mode_ms[mode_i] = sum_ms / @as(f64, @floatFromInt(n_waves));
            }
            const dt_label: []const u8 = if (tc.is_bf16) "bf16" else "f32";
            std.debug.print("[wave7c-gdn-lazy-30L B=16 W=4 st={s}] separate={d:.2}ms | fused_lazy={d:.2}ms | delta={d:.2}ms ({d:.2}x)\n", .{
                dt_label, mode_ms[0], mode_ms[1], mode_ms[1] - mode_ms[0], mode_ms[0] / @max(mode_ms[1], 1e-6),
            });
        }
    }

    std.debug.print("gpu-nax epilogue: wave7c GDN lazy-commit parity (B=16 W=4,5->4; f32+bf16 StT; 0-ULP all 7 outputs + repeat + 30L bench) -> ok\n", .{});
}

/// Wave 12B GPU parity test for Persistent Tombstoned GDN `ROW_MAP=1` (`EPI_MODE=11` + `EPI_MODE=14`):
/// Compares dense `B=4` (slot 1 dropped -> dense `B=3` reference for rows `{0,2,3}`) against sparse `B=4 -> B=3`
/// (`state_cap=4, row_map={0,2,3}`) over 3 rounds with mixed accepts/rejects and varying widths (`W=4 -> 4 -> 3 -> 4`),
/// plus single-row and multi-row `gdnCommitBatchFromInOnlyRowMap` export. Asserts 0-ULP (`max_diff == 0.0`, exact bits)
/// for both `StT = f32` and `StT = bf16`.
pub fn runWave12PersistGdnRowMapParity(st: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    const alloc = std.heap.c_allocator;

    const hk: c_int = 16;
    const hv: c_int = 32;
    const dk: c_int = 128;
    const dv: c_int = 128;
    const k_dim: c_int = 2048;
    const cap_i: c_int = 4;
    const cap_u: usize = 4;
    const live_i: c_int = 3;
    const live_u: usize = 3;
    const hk_u: usize = @intCast(hk);
    const hv_u: usize = @intCast(hv);
    const dk_u: usize = @intCast(dk);
    const dv_u: usize = @intCast(dv);
    const k_u: usize = @intCast(k_dim);
    const c_dim: c_int = 2 * hk * dk + hv * dv;
    const c_u: usize = @intCast(c_dim);
    const qs_i: c_int = c_dim + hv * dv;
    const qs_u: usize = @intCast(qs_i);
    const st_row_len: usize = hv_u * dv_u * dk_u;
    const cv_row_len: usize = 3 * c_u;
    const nb_u: usize = hv_u / 2;
    const cols_u: usize = hv_u * dv_u;

    var prng = std.Random.DefaultPrng.init(0x12B_77A3);
    const rnd = prng.random();

    const wab_raw = try alloc.alloc(u16, k_u * 2 * hv_u);
    defer alloc.free(wab_raw);
    for (wab_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.08);
    const cs_raw = try alloc.alloc(u16, cap_u * cv_row_len);
    defer alloc.free(cs_raw);
    for (cs_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.25);
    const ssm_f32_raw = try alloc.alloc(f32, cap_u * st_row_len);
    defer alloc.free(ssm_f32_raw);
    for (ssm_f32_raw) |*p| p.* = rnd.floatNorm(f32) * 0.15;
    const ssm_bf16_raw = try alloc.alloc(u16, cap_u * st_row_len);
    defer alloc.free(ssm_bf16_raw);
    for (ssm_bf16_raw, ssm_f32_raw) |*dst_b, src_f| dst_b.* = host.bf16Bits(src_f);
    const cw_raw = try alloc.alloc(u16, 4 * c_u);
    defer alloc.free(cw_raw);
    for (cw_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.25);
    const alog_raw = try alloc.alloc(u16, hv_u);
    defer alloc.free(alog_raw);
    for (alog_raw) |*p| p.* = host.bf16Bits(-0.5 + rnd.floatNorm(f32) * 0.2);
    const dtb_raw = try alloc.alloc(u16, hv_u);
    defer alloc.free(dtb_raw);
    for (dtb_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.3);
    const nw_raw = try alloc.alloc(u16, dv_u);
    defer alloc.free(nw_raw);
    for (nw_raw) |*p| p.* = host.bf16Bits(1.0 + rnd.floatNorm(f32) * 0.1);
    const qs_val = [_]u16{host.bf16Bits(1.0 / @sqrt(@as(f32, @floatFromInt(dk))))};
    const ks_val = [_]u16{host.bf16Bits(1.0 / @sqrt(@as(f32, @floatFromInt(dk))))};

    const wab_arr = mlx.mlx_array_new_data(wab_raw.ptr, &[_]c_int{ k_dim, 2 * hv }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(wab_arr);
    const cs_arr = mlx.mlx_array_new_data(cs_raw.ptr, &[_]c_int{ cap_i, 3, c_dim }, 3, .bfloat16);
    defer _ = mlx.mlx_array_free(cs_arr);
    const ssm_f32_arr = mlx.mlx_array_new_data(ssm_f32_raw.ptr, &[_]c_int{ cap_i, hv, dv, dk }, 4, .float32);
    defer _ = mlx.mlx_array_free(ssm_f32_arr);
    const ssm_bf16_arr = mlx.mlx_array_new_data(ssm_bf16_raw.ptr, &[_]c_int{ cap_i, hv, dv, dk }, 4, .bfloat16);
    defer _ = mlx.mlx_array_free(ssm_bf16_arr);
    const cw_arr = mlx.mlx_array_new_data(cw_raw.ptr, &[_]c_int{ 4, c_dim }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(cw_arr);
    const alog_arr = mlx.mlx_array_new_data(alog_raw.ptr, &[_]c_int{hv}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(alog_arr);
    const dtb_arr = mlx.mlx_array_new_data(dtb_raw.ptr, &[_]c_int{hv}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(dtb_arr);
    const qs_arr = mlx.mlx_array_new_data(&qs_val, &[_]c_int{1}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(qs_arr);
    const ks_arr = mlx.mlx_array_new_data(&ks_val, &[_]c_int{1}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(ks_arr);
    const nw_arr = mlx.mlx_array_new_data(nw_raw.ptr, &[_]c_int{dv}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(nw_arr);

    const row_map_vals = [_]i32{ 0, 2, 3 };
    const row_map_arr = mlx.mlx_array_new_data(&row_map_vals, &[_]c_int{live_i}, 1, .int32);
    defer _ = mlx.mlx_array_free(row_map_arr);
    const single_rm_vals = [_]i32{2};
    const single_rm_arr = mlx.mlx_array_new_data(&single_rm_vals, &[_]c_int{1}, 1, .int32);
    defer _ = mlx.mlx_array_free(single_rm_arr);

    const st_a = try alloc.alloc(f32, live_u * st_row_len);
    defer alloc.free(st_a);
    const st_b = try alloc.alloc(f32, live_u * st_row_len);
    defer alloc.free(st_b);
    const cv_a = try alloc.alloc(f32, live_u * cv_row_len);
    defer alloc.free(cv_a);
    const cv_b = try alloc.alloc(f32, live_u * cv_row_len);
    defer alloc.free(cv_b);

    const round_ws = [_]c_int{ 4, 3, 4 };
    const round_pl_live = [_][3]i32{
        .{ 4, 1, 2 },
        .{ 2, 3, 1 },
        .{ 1, 4, 3 },
    };

    for ([_]bool{ false, true }) |is_bf16| {
        const ssm_in0 = if (is_bf16) ssm_bf16_arr else ssm_f32_arr;

        // Round 0: dense B=4, W=4, accept={1, 3, 2, 4} (slot 1 will be tombstoned after Round 0)
        const w0: c_int = 4;
        const tot0: usize = cap_u * @as(usize, @intCast(w0));
        const j0_raw = try alloc.alloc(u16, tot0 * qs_u);
        defer alloc.free(j0_raw);
        for (j0_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.35);
        const x0_raw = try alloc.alloc(u16, tot0 * k_u);
        defer alloc.free(x0_raw);
        for (x0_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.25);
        const j0_arr = mlx.mlx_array_new_data(j0_raw.ptr, &[_]c_int{ 1, cap_i * w0, qs_i }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(j0_arr);
        const x0_arr = mlx.mlx_array_new_data(x0_raw.ptr, &[_]c_int{ 1, cap_i * w0, k_dim }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(x0_arr);

        var r0 = try gdnVerifyTreeBatchSingleDispatchI8(
            j0_arr, x0_arr, wab_arr, cs_arr, ssm_in0, cw_arr, alog_arr, dtb_arr, qs_arr, ks_arr, nw_arr, 1e-6, hk, hv, dk, dv, cap_i, w0, 0, st,
        );
        defer r0.deinit();

        const pl0_vals = [_]i32{ 1, 3, 2, 4 };
        const pl0_arr = mlx.mlx_array_new_data(&pl0_vals, &[_]c_int{cap_i}, 1, .int32);
        defer _ = mlx.mlx_array_free(pl0_arr);

        // Dense reference state for surviving rows {0, 2, 3} after Round 0
        var ref_cb0 = try gdnCommitBatchFromInOnlyRowMap(
            ssm_in0, r0.k, r0.v, r0.gb, r0.conv_input, pl0_arr, row_map_arr, hk, hv, dk, dv, st,
        );
        defer ref_cb0.deinit();
        var ref_conv = ref_cb0.next_conv;
        ref_cb0.next_conv = .{ .ctx = null };
        defer _ = mlx.mlx_array_free(ref_conv);
        var ref_ssm = ref_cb0.next_state;
        ref_cb0.next_state = .{ .ctx = null };
        defer _ = mlx.mlx_array_free(ref_ssm);

        // Sparse persistent state (cap=4, slot 1 tombstoned -> pl0_sparse[1]=0)
        const pl0_sp_vals = [_]i32{ 1, 0, 2, 4 };
        var sp_pl = mlx.mlx_array_new_data(&pl0_sp_vals, &[_]c_int{cap_i}, 1, .int32);
        defer _ = mlx.mlx_array_free(sp_pl);
        var sp_ssm = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&sp_ssm, ssm_in0));
        defer _ = mlx.mlx_array_free(sp_ssm);
        var sp_pk = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&sp_pk, r0.k));
        defer _ = mlx.mlx_array_free(sp_pk);
        var sp_pv = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&sp_pv, r0.v));
        defer _ = mlx.mlx_array_free(sp_pv);
        var sp_pg = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&sp_pg, r0.gb));
        defer _ = mlx.mlx_array_free(sp_pg);
        var sp_cin = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&sp_cin, r0.conv_input));
        defer _ = mlx.mlx_array_free(sp_cin);

        // 3 consecutive sparse rounds with row_map={0, 2, 3}
        for (round_ws, round_pl_live, 0..) |cur_w, cur_pl_live, r_idx| {
            _ = r_idx;
            const tot_u: usize = live_u * @as(usize, @intCast(cur_w));
            const jr_raw = try alloc.alloc(u16, tot_u * qs_u);
            defer alloc.free(jr_raw);
            for (jr_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.35);
            const xr_raw = try alloc.alloc(u16, tot_u * k_u);
            defer alloc.free(xr_raw);
            for (xr_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.25);
            const jr_arr = mlx.mlx_array_new_data(jr_raw.ptr, &[_]c_int{ 1, live_i * cur_w, qs_i }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(jr_arr);
            const xr_arr = mlx.mlx_array_new_data(xr_raw.ptr, &[_]c_int{ 1, live_i * cur_w, k_dim }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(xr_arr);

            var ref_out = try gdnVerifyTreeBatchSingleDispatchI8(
                jr_arr, xr_arr, wab_arr, ref_conv, ref_ssm, cw_arr, alog_arr, dtb_arr, qs_arr, ks_arr, nw_arr, 1e-6, hk, hv, dk, dv, live_i, cur_w, 0, st,
            );
            defer ref_out.deinit();

            var sp_out = try gdnVerifyTreeBatchLazyCommitI8RowMap(
                jr_arr, xr_arr, wab_arr, sp_ssm, sp_pk, sp_pv, sp_pg, sp_cin, sp_pl, cw_arr, alog_arr, dtb_arr, qs_arr, ks_arr, nw_arr, row_map_arr, cap_i, 1e-6, hk, hv, dk, dv, live_i, cur_w, st,
            );
            defer sp_out.deinit();

            // 0-ULP check on dense out_q and out_s
            var q_ref_i32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_ref_i32);
            var q_sp_i32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_sp_i32);
            try mlx.check(mlx.mlx_astype(&q_ref_i32, ref_out.out_q, .int32, st));
            try mlx.check(mlx.mlx_astype(&q_sp_i32, sp_out.out_q, .int32, st));
            const ev_qs = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ q_ref_i32, q_sp_i32, ref_out.out_s, sp_out.out_s }, 4);
            defer _ = mlx.mlx_vector_array_free(ev_qs);
            try mlx.check(mlx.mlx_eval(ev_qs));

            const qr_p = (mlx.mlx_array_data_int32(q_ref_i32) orelse return error.ParityTestFailed)[0 .. tot_u * cols_u];
            const qg_p = (mlx.mlx_array_data_int32(q_sp_i32) orelse return error.ParityTestFailed)[0 .. tot_u * cols_u];
            for (qr_p, qg_p) |vr, vg| {
                if (vr != vg) return error.ParityTestFailed;
            }
            const sr_p = (mlx.mlx_array_data_float32(ref_out.out_s) orelse return error.ParityTestFailed)[0 .. nb_u * tot_u];
            const sg_p = (mlx.mlx_array_data_float32(sp_out.out_s) orelse return error.ParityTestFailed)[0 .. nb_u * tot_u];
            for (sr_p, sg_p) |vr, vg| {
                if (@as(u32, @bitCast(vr)) != @as(u32, @bitCast(vg))) return error.ParityTestFailed;
            }

            // Advance dense reference via dense gdnCommitBatchFromInOnly
            const pl_dense_arr = mlx.mlx_array_new_data(&cur_pl_live, &[_]c_int{live_i}, 1, .int32);
            defer _ = mlx.mlx_array_free(pl_dense_arr);
            var next_ref = try gdnCommitBatchFromInOnly(
                ref_ssm, ref_out.k, ref_out.v, ref_out.gb, ref_out.conv_input, pl_dense_arr, hk, hv, dk, dv, st,
            );
            defer next_ref.deinit();
            _ = mlx.mlx_array_free(ref_conv);
            ref_conv = next_ref.next_conv;
            next_ref.next_conv = .{ .ctx = null };
            _ = mlx.mlx_array_free(ref_ssm);
            ref_ssm = next_ref.next_state;
            next_ref.next_state = .{ .ctx = null };

            // Advance sparse persistent state (no commit dispatch — just replace handles + upload [cap] path_lens!)
            const next_sp_pl_vals = [_]i32{ cur_pl_live[0], 0, cur_pl_live[1], cur_pl_live[2] };
            const next_sp_pl = mlx.mlx_array_new_data(&next_sp_pl_vals, &[_]c_int{cap_i}, 1, .int32);
            _ = mlx.mlx_array_free(sp_pl);
            sp_pl = next_sp_pl;
            _ = mlx.mlx_array_free(sp_ssm);
            sp_ssm = sp_out.committed_state;
            sp_out.committed_state = .{ .ctx = null };
            _ = mlx.mlx_array_free(sp_pk);
            sp_pk = sp_out.k;
            sp_out.k = .{ .ctx = null };
            _ = mlx.mlx_array_free(sp_pv);
            sp_pv = sp_out.v;
            sp_out.v = .{ .ctx = null };
            _ = mlx.mlx_array_free(sp_pg);
            sp_pg = sp_out.gb;
            sp_out.gb = .{ .ctx = null };
            _ = mlx.mlx_array_free(sp_cin);
            sp_cin = sp_out.conv_input;
            sp_out.conv_input = .{ .ctx = null };
        }

        // Flush all 3 live rows via gdnCommitBatchFromInOnlyRowMap and assert 0-ULP vs ref_conv / ref_ssm
        var flush_all = try gdnCommitBatchFromInOnlyRowMap(
            sp_ssm, sp_pk, sp_pv, sp_pg, sp_cin, sp_pl, row_map_arr, hk, hv, dk, dv, st,
        );
        defer flush_all.deinit();
        try evalArrayF32(ref_ssm, live_u * st_row_len, st_a, st);
        try evalArrayF32(flush_all.next_state, live_u * st_row_len, st_b, st);
        try evalArrayF32(ref_conv, live_u * cv_row_len, cv_a, st);
        try evalArrayF32(flush_all.next_conv, live_u * cv_row_len, cv_b, st);
        for (st_a, st_b) |ra, rb| {
            if (@as(u32, @bitCast(ra)) != @as(u32, @bitCast(rb))) return error.ParityTestFailed;
        }
        for (cv_a, cv_b) |ra, rb| {
            if (@as(u32, @bitCast(ra)) != @as(u32, @bitCast(rb))) return error.ParityTestFailed;
        }

        // Also flush single row sr=2 (lane index 1 in live {0,2,3}) and assert 0-ULP vs lane 1 of ref
        var flush_one = try gdnCommitBatchFromInOnlyRowMap(
            sp_ssm, sp_pk, sp_pv, sp_pg, sp_cin, sp_pl, single_rm_arr, hk, hv, dk, dv, st,
        );
        defer flush_one.deinit();
        try evalArrayF32(flush_one.next_state, st_row_len, st_b[0..st_row_len], st);
        try evalArrayF32(flush_one.next_conv, cv_row_len, cv_b[0..cv_row_len], st);
        for (st_a[st_row_len .. 2 * st_row_len], st_b[0..st_row_len]) |ra, rb| {
            if (@as(u32, @bitCast(ra)) != @as(u32, @bitCast(rb))) return error.ParityTestFailed;
        }
        for (cv_a[cv_row_len .. 2 * cv_row_len], cv_b[0..cv_row_len]) |ra, rb| {
            if (@as(u32, @bitCast(ra)) != @as(u32, @bitCast(rb))) return error.ParityTestFailed;
        }
        _ = hk_u;
    }

    std.debug.print("gpu-nax epilogue: wave12b persistent tombstoned GDN ROW_MAP=1 parity (B=4->3 cap=4, 3 rounds, f32+bf16, 0-ULP) -> ok\n", .{});
}

const SoloLazyRoundSpec = struct {
    parents: []const i32,
    is_linear: bool,
    accept_path: []const i32,
};

fn advanceSoloRefState(
    ref_ssm: mlx.mlx_array,
    ref_k: mlx.mlx_array,
    ref_v: mlx.mlx_array,
    ref_gb: mlx.mlx_array,
    ref_conv_in: mlx.mlx_array,
    path: []const i32,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    c_dim: c_int,
    s: mlx.mlx_stream,
) !GdnCommitBatchOut {
    const l_u: usize = path.len;
    const l_i: c_int = @intCast(l_u);
    const path_arr = mlx.mlx_array_new_data(path.ptr, &[_]c_int{l_i}, 1, .int32);
    defer _ = mlx.mlx_array_free(path_arr);

    var k_tk = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_tk);
    try mlx.check(mlx.mlx_take_axis(&k_tk, ref_k, path_arr, 0, s));
    var k_4d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_4d);
    try mlx.check(mlx.mlx_reshape(&k_4d, k_tk, &[_]c_int{ 1, l_i, hk, dk }, 4, s));

    var v_tk = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v_tk);
    try mlx.check(mlx.mlx_take_axis(&v_tk, ref_v, path_arr, 0, s));
    var v_4d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v_4d);
    try mlx.check(mlx.mlx_reshape(&v_4d, v_tk, &[_]c_int{ 1, l_i, hv, dv }, 4, s));

    var g_tk = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g_tk);
    try mlx.check(mlx.mlx_take_axis(&g_tk, ref_gb, path_arr, 0, s));
    var g_4d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g_4d);
    try mlx.check(mlx.mlx_reshape(&g_4d, g_tk, &[_]c_int{ 1, l_i, hv, 2 }, 4, s));

    var conv_rows: [3]i32 = undefined;
    for (0..3) |ri| {
        const pos_seq = l_u + ri;
        conv_rows[ri] = if (pos_seq < 3) @intCast(pos_seq) else 3 + path[pos_seq - 3];
    }
    const cr_arr = mlx.mlx_array_new_data(&conv_rows, &[_]c_int{3}, 1, .int32);
    defer _ = mlx.mlx_array_free(cr_arr);
    var next_conv = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(next_conv);
    try mlx.check(mlx.mlx_take_axis(&next_conv, ref_conv_in, cr_arr, 1, s));

    var ci_dummy = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ci_dummy);
    const st3 = [_]c_int{ 1, 1, 1 };
    try mlx.check(mlx.mlx_slice(&ci_dummy, ref_conv_in, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, 3 + l_i, c_dim }, 3, &st3, 3, s));
    const pl_vals = [_]i32{l_i};
    const pl_arr = mlx.mlx_array_new_data(&pl_vals, &[_]c_int{1}, 1, .int32);
    defer _ = mlx.mlx_array_free(pl_arr);

    var cb = try gdnCommitBatchFromInOnly(ref_ssm, k_4d, v_4d, g_4d, ci_dummy, pl_arr, hk, hv, dk, dv, s);
    defer cb.deinit();
    const next_state = cb.next_state;
    cb.next_state = .{ .ctx = null };
    return .{ .next_conv = next_conv, .next_state = next_state };
}

fn checkSoloLazyDiffMetrics(ref_vals: []const f32, got_vals: []const f32) struct { max_abs: f32, cos: f64 } {
    var max_abs: f32 = 0.0;
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (ref_vals, got_vals) |rv, gv| {
        const diff = @abs(gv - rv);
        if (diff > max_abs) max_abs = diff;
        const rf: f64 = rv;
        const gf: f64 = gv;
        dot += rf * gf;
        na += rf * rf;
        nb += gf * gf;
    }
    const cos = dot / (@sqrt(na * nb) + 1e-30);
    return .{ .max_abs = max_abs, .cos = cos };
}

fn runSoloLazySequence(
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    k_dim: c_int,
    rounds: []const SoloLazyRoundSpec,
    is_fused: bool,
    seed: u64,
    s: mlx.mlx_stream,
) !struct { worst_xr_max: f32, worst_xr_cos: f64, worst_st_max: f32, worst_st_cos: f64 } {
    const alloc = std.heap.c_allocator;
    const hk_u: usize = @intCast(hk);
    const hv_u: usize = @intCast(hv);
    const dk_u: usize = @intCast(dk);
    const dv_u: usize = @intCast(dv);
    const k_u: usize = @intCast(k_dim);
    const c_dim: c_int = 2 * hk * dk + hv * dv;
    const c_u: usize = @intCast(c_dim);
    const qs_i: c_int = c_dim + hv * dv;
    const qs_u: usize = @intCast(qs_i);
    const st_len: usize = hv_u * dv_u * dk_u;
    const max_tl_u: usize = @intCast(SOLO_LAZY_MAX_TL);

    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();

    const wab_raw = try alloc.alloc(u16, k_u * 2 * hv_u);
    defer alloc.free(wab_raw);
    for (wab_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.08);
    const cs0_raw = try alloc.alloc(u16, 3 * c_u);
    defer alloc.free(cs0_raw);
    for (cs0_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.25);
    const ssm0_raw = try alloc.alloc(u16, st_len);
    defer alloc.free(ssm0_raw);
    for (ssm0_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.15);
    const cw_raw = try alloc.alloc(u16, 4 * c_u);
    defer alloc.free(cw_raw);
    for (cw_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.25);
    const alog_raw = try alloc.alloc(u16, hv_u);
    defer alloc.free(alog_raw);
    for (alog_raw) |*p| p.* = host.bf16Bits(-0.5 + rnd.floatNorm(f32) * 0.2);
    const dtb_raw = try alloc.alloc(u16, hv_u);
    defer alloc.free(dtb_raw);
    for (dtb_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.3);
    const nw_raw = try alloc.alloc(u16, dv_u);
    defer alloc.free(nw_raw);
    for (nw_raw) |*p| p.* = host.bf16Bits(1.0 + rnd.floatNorm(f32) * 0.1);
    const qs_val = [_]u16{host.bf16Bits(1.0 / @sqrt(@as(f32, @floatFromInt(dk))))};
    const ks_val = [_]u16{host.bf16Bits(1.0 / @sqrt(@as(f32, @floatFromInt(dk))))};

    const wab_arr = mlx.mlx_array_new_data(wab_raw.ptr, &[_]c_int{ k_dim, 2 * hv }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(wab_arr);
    const cw_arr = mlx.mlx_array_new_data(cw_raw.ptr, &[_]c_int{ c_dim, 4, 1 }, 3, .bfloat16);
    defer _ = mlx.mlx_array_free(cw_arr);
    const alog_arr = mlx.mlx_array_new_data(alog_raw.ptr, &[_]c_int{hv}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(alog_arr);
    const dtb_arr = mlx.mlx_array_new_data(dtb_raw.ptr, &[_]c_int{hv}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(dtb_arr);
    const qs_arr = mlx.mlx_array_new_data(&qs_val, &[_]c_int{1}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(qs_arr);
    const ks_arr = mlx.mlx_array_new_data(&ks_val, &[_]c_int{1}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(ks_arr);
    const nw_arr = mlx.mlx_array_new_data(nw_raw.ptr, &[_]c_int{dv}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(nw_arr);

    // Cold-start fixed-capacity [1, 16, ...] prework and [1, 19, C] conv_in (first 3 rows = initial conv_state).
    const zero_pk = try alloc.alloc(f32, max_tl_u * hk_u * dk_u);
    defer alloc.free(zero_pk);
    @memset(zero_pk, 0.0);
    const zero_pv = try alloc.alloc(f32, max_tl_u * hv_u * dv_u);
    defer alloc.free(zero_pv);
    @memset(zero_pv, 0.0);
    const zero_pg = try alloc.alloc(f32, max_tl_u * hv_u * 2);
    defer alloc.free(zero_pg);
    @memset(zero_pg, 0.0);
    const init_ci = try alloc.alloc(u16, (3 + max_tl_u) * c_u);
    defer alloc.free(init_ci);
    @memset(init_ci, 0);
    @memcpy(init_ci[0 .. 3 * c_u], cs0_raw);

    var ref_conv = mlx.mlx_array_new_data(cs0_raw.ptr, &[_]c_int{ 1, 3, c_dim }, 3, .bfloat16);
    defer _ = mlx.mlx_array_free(ref_conv);
    var ref_ssm = mlx.mlx_array_new_data(ssm0_raw.ptr, &[_]c_int{ 1, hv, dv, dk }, 4, .bfloat16);
    defer _ = mlx.mlx_array_free(ref_ssm);

    // Two independent in-place tracks (A and B) to verify 0-ULP repeat determinism end-to-end.
    var ssm_a = mlx.mlx_array_new_data(ssm0_raw.ptr, &[_]c_int{ 1, hv, dv, dk }, 4, .bfloat16);
    defer _ = mlx.mlx_array_free(ssm_a);
    var ssm_b = mlx.mlx_array_new_data(ssm0_raw.ptr, &[_]c_int{ 1, hv, dv, dk }, 4, .bfloat16);
    defer _ = mlx.mlx_array_free(ssm_b);

    var pk_a = mlx.mlx_array_new_data(zero_pk.ptr, &[_]c_int{ 1, SOLO_LAZY_MAX_TL, hk, dk }, 4, .float32);
    defer _ = mlx.mlx_array_free(pk_a);
    var pv_a = mlx.mlx_array_new_data(zero_pv.ptr, &[_]c_int{ 1, SOLO_LAZY_MAX_TL, hv, dv }, 4, .float32);
    defer _ = mlx.mlx_array_free(pv_a);
    var pg_a = mlx.mlx_array_new_data(zero_pg.ptr, &[_]c_int{ 1, SOLO_LAZY_MAX_TL, hv, 2 }, 4, .float32);
    defer _ = mlx.mlx_array_free(pg_a);
    var ci_a = mlx.mlx_array_new_data(init_ci.ptr, &[_]c_int{ 1, 3 + SOLO_LAZY_MAX_TL, c_dim }, 3, .bfloat16);
    defer _ = mlx.mlx_array_free(ci_a);
    var dep_a: ?mlx.mlx_array = null;
    defer if (dep_a) |da| {
        _ = mlx.mlx_array_free(da);
    };

    var pk_b = mlx.mlx_array_new_data(zero_pk.ptr, &[_]c_int{ 1, SOLO_LAZY_MAX_TL, hk, dk }, 4, .float32);
    defer _ = mlx.mlx_array_free(pk_b);
    var pv_b = mlx.mlx_array_new_data(zero_pv.ptr, &[_]c_int{ 1, SOLO_LAZY_MAX_TL, hv, dv }, 4, .float32);
    defer _ = mlx.mlx_array_free(pv_b);
    var pg_b = mlx.mlx_array_new_data(zero_pg.ptr, &[_]c_int{ 1, SOLO_LAZY_MAX_TL, hv, 2 }, 4, .float32);
    defer _ = mlx.mlx_array_free(pg_b);
    var ci_b = mlx.mlx_array_new_data(init_ci.ptr, &[_]c_int{ 1, 3 + SOLO_LAZY_MAX_TL, c_dim }, 3, .bfloat16);
    defer _ = mlx.mlx_array_free(ci_b);
    var dep_b: ?mlx.mlx_array = null;
    defer if (dep_b) |db| {
        _ = mlx.mlx_array_free(db);
    };

    const st_ref_buf = try alloc.alloc(f32, st_len);
    defer alloc.free(st_ref_buf);
    const st_a_buf = try alloc.alloc(f32, st_len);
    defer alloc.free(st_a_buf);
    const st_b_buf = try alloc.alloc(f32, st_len);
    defer alloc.free(st_b_buf);

    var prev_path_vals: [17]i32 = @splat(0);
    var worst_xr_max: f32 = 0.0;
    var worst_xr_cos: f64 = 1.0;
    var worst_st_max: f32 = 0.0;
    var worst_st_cos: f64 = 1.0;

    for (rounds, 0..) |rd, r_idx| {
        const w_u: usize = rd.parents.len;
        const w_i: c_int = @intCast(w_u);

        const j_raw = try alloc.alloc(u16, w_u * qs_u);
        defer alloc.free(j_raw);
        for (j_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.35);
        const x_raw = try alloc.alloc(u16, w_u * k_u);
        defer alloc.free(x_raw);
        for (x_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.25);

        const j_arr = mlx.mlx_array_new_data(j_raw.ptr, &[_]c_int{ 1, w_i, qs_i }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(j_arr);
        const x_arr = mlx.mlx_array_new_data(x_raw.ptr, &[_]c_int{ 1, w_i, k_dim }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(x_arr);

        const tab_buf = try alloc.alloc(i32, 6 * w_u);
        defer alloc.free(tab_buf);
        fillTreeTable(rd.parents, tab_buf);
        const tab_arr = mlx.mlx_array_new_data(tab_buf.ptr, &[_]c_int{6 * w_i}, 1, .int32);
        defer _ = mlx.mlx_array_free(tab_arr);

        const prev_path_arr = mlx.mlx_array_new_data(&prev_path_vals, &[_]c_int{17}, 1, .int32);
        defer _ = mlx.mlx_array_free(prev_path_arr);

        // Reference: gdnVerifyTreeSingleDispatch on (ref_conv, ref_ssm)
        var ref_out = try gdnVerifyTreeSingleDispatch(
            j_arr, x_arr, wab_arr, ref_conv, ref_ssm, cw_arr, alog_arr, dtb_arr, qs_arr, ks_arr,
            tab_arr, nw_arr, 1e-6, hk, hv, dk, dv, w_i, rd.is_linear, .bfloat16, s,
        );
        defer ref_out.deinit();

        // Candidate Track A & Track B (repeat gate)
        var out_a = try gdnVerifyTreeSoloLazyInplaceMode(
            j_arr, x_arr, wab_arr, ssm_a, pk_a, pv_a, pg_a, ci_a, prev_path_arr,
            cw_arr, alog_arr, dtb_arr, qs_arr, ks_arr,
            if (rd.is_linear) null else tab_arr, nw_arr, dep_a,
            1e-6, hk, hv, dk, dv, w_i, rd.is_linear, is_fused, .bfloat16, s,
        );
        defer out_a.deinit();
        var out_b = try gdnVerifyTreeSoloLazyInplaceMode(
            j_arr, x_arr, wab_arr, ssm_b, pk_b, pv_b, pg_b, ci_b, prev_path_arr,
            cw_arr, alog_arr, dtb_arr, qs_arr, ks_arr,
            if (rd.is_linear) null else tab_arr, nw_arr, dep_b,
            1e-6, hk, hv, dk, dv, w_i, rd.is_linear, is_fused, .bfloat16, s,
        );
        defer out_b.deinit();

        // 1. Check x_rot shape [W, hv*dv], parity vs reference, and 0-ULP repeat
        const xr_sh = mlx.getShape(out_a.x_rot);
        if (xr_sh.len != 2 or xr_sh[0] != w_i or xr_sh[1] != hv * dv) return error.ParityTestFailed;
        const xr_len: usize = w_u * hv_u * dv_u;
        const xr_ref_f = try alloc.alloc(f32, xr_len);
        defer alloc.free(xr_ref_f);
        const xr_a_f = try alloc.alloc(f32, xr_len);
        defer alloc.free(xr_a_f);
        const xr_b_f = try alloc.alloc(f32, xr_len);
        defer alloc.free(xr_b_f);
        try evalArrayF32(ref_out.x_rot, xr_len, xr_ref_f, s);
        try evalArrayF32(out_a.x_rot, xr_len, xr_a_f, s);
        try evalArrayF32(out_b.x_rot, xr_len, xr_b_f, s);
        for (xr_a_f, xr_b_f) |va, vb| {
            if (@as(u32, @bitCast(va)) != @as(u32, @bitCast(vb))) return error.ParityTestFailed;
        }
        const xr_m = checkSoloLazyDiffMetrics(xr_ref_f, xr_a_f);
        if (xr_m.max_abs > worst_xr_max) worst_xr_max = xr_m.max_abs;
        if (xr_m.cos < worst_xr_cos) worst_xr_cos = xr_m.cos;
        if (!(xr_m.max_abs <= 1e-3 and xr_m.cos >= 0.99999)) {
            std.debug.print("wave28 solo lazy x_rot round {d} (W={d} lin={}): max={e:.3} cos={d:.7} -> FAIL\n", .{
                r_idx, w_i, rd.is_linear, xr_m.max_abs, xr_m.cos,
            });
            return error.ParityTestFailed;
        }

        // 2. Check committed_state (in-place mutated ssm_a) vs ref_ssm + 0-ULP repeat
        try evalArrayF32(ref_ssm, st_len, st_ref_buf, s);
        try evalArrayF32(out_a.committed_state, st_len, st_a_buf, s);
        try evalArrayF32(out_b.committed_state, st_len, st_b_buf, s);
        for (st_a_buf, st_b_buf) |va, vb| {
            if (@as(u32, @bitCast(va)) != @as(u32, @bitCast(vb))) return error.ParityTestFailed;
        }
        if (r_idx == 0) {
            // Cold start (prev_L == 0): must be strictly read-only on state_in (0-ULP unchanged)!
            for (st_ref_buf, st_a_buf) |vr, va| {
                if (@as(u32, @bitCast(vr)) != @as(u32, @bitCast(va))) return error.ParityTestFailed;
            }
        } else {
            const st_m = checkSoloLazyDiffMetrics(st_ref_buf, st_a_buf);
            if (st_m.max_abs > worst_st_max) worst_st_max = st_m.max_abs;
            if (st_m.cos < worst_st_cos) worst_st_cos = st_m.cos;
            if (!(st_m.max_abs <= 1e-3 and st_m.cos >= 0.99999)) {
                std.debug.print("wave28 solo lazy ssm_state round {d} (prev_L={d}): max={e:.3} cos={d:.7} -> FAIL\n", .{
                    r_idx, prev_path_vals[0], st_m.max_abs, st_m.cos,
                });
                return error.ParityTestFailed;
            }
        }

        // 3. Check fixed-capacity [1, 16, ...] / [1, 19, C] outputs: valid rows 0..W-1 (and 0..3+W-1) must be 0-ULP!
        const k_sh = mlx.getShape(out_a.k);
        const v_sh = mlx.getShape(out_a.v);
        const g_sh = mlx.getShape(out_a.gb);
        const c_sh = mlx.getShape(out_a.conv_input);
        if (k_sh.len != 4 or k_sh[0] != 1 or k_sh[1] != SOLO_LAZY_MAX_TL or k_sh[2] != hk or k_sh[3] != dk) return error.ParityTestFailed;
        if (v_sh.len != 4 or v_sh[0] != 1 or v_sh[1] != SOLO_LAZY_MAX_TL or v_sh[2] != hv or v_sh[3] != dv) return error.ParityTestFailed;
        if (g_sh.len != 4 or g_sh[0] != 1 or g_sh[1] != SOLO_LAZY_MAX_TL or g_sh[2] != hv or g_sh[3] != 2) return error.ParityTestFailed;
        if (c_sh.len != 3 or c_sh[0] != 1 or c_sh[1] != 3 + SOLO_LAZY_MAX_TL or c_sh[2] != c_dim) return error.ParityTestFailed;

        const k_valid: usize = w_u * hk_u * dk_u;
        const v_valid: usize = w_u * hv_u * dv_u;
        const g_valid: usize = w_u * hv_u * 2;
        const ci_valid: usize = (3 + w_u) * c_u;
        const chk_cap: usize = @max(@max(k_valid, v_valid), @max(g_valid, ci_valid));
        const chk_ref = try alloc.alloc(f32, chk_cap);
        defer alloc.free(chk_ref);
        const chk_a = try alloc.alloc(f32, chk_cap);
        defer alloc.free(chk_a);
        const chk_b = try alloc.alloc(f32, chk_cap);
        defer alloc.free(chk_b);

        inline for (.{
            .{ ref_out.k, out_a.k, out_b.k, k_valid, false },
            .{ ref_out.v, out_a.v, out_b.v, v_valid, false },
            .{ ref_out.gb, out_a.gb, out_b.gb, g_valid, true },
            .{ ref_out.conv_input, out_a.conv_input, out_b.conv_input, ci_valid, false },
        }) |tup| {
            const n_el = tup[3];
            const is_gb = tup[4];
            try evalArrayF32(tup[0], n_el, chk_ref[0..n_el], s);
            try evalArrayF32(tup[1], n_el, chk_a[0..n_el], s);
            try evalArrayF32(tup[2], n_el, chk_b[0..n_el], s);
            for (chk_a[0..n_el], chk_b[0..n_el]) |va, vb| {
                if (@as(u32, @bitCast(va)) != @as(u32, @bitCast(vb))) return error.ParityTestFailed;
            }
            if (is_gb and is_fused and w_i <= 6) {
                // EPI11_V2 pair-lane w_ab scan uses contiguous-k reduction order for TL <= 6:
                // strictly 0-ULP on repeat (checked above) and within BF16 rounding vs non-V2 1-disp.
                const gb_m = checkSoloLazyDiffMetrics(chk_ref[0..n_el], chk_a[0..n_el]);
                if (!(gb_m.max_abs <= 1e-2 and gb_m.cos >= 0.99999)) return error.ParityTestFailed;
            } else {
                for (chk_ref[0..n_el], chk_a[0..n_el]) |vr, va| {
                    if (@as(u32, @bitCast(vr)) != @as(u32, @bitCast(va))) return error.ParityTestFailed;
                }
            }
        }

        // 4. Advance reference state along rd.accept_path (for next round) and move candidate handles forward
        if (rd.accept_path.len > 0) {
            var next_ref = try advanceSoloRefState(
                ref_ssm, ref_out.k, ref_out.v, ref_out.gb, ref_out.conv_input,
                rd.accept_path, hk, hv, dk, dv, c_dim, s,
            );
            defer next_ref.deinit();
            _ = mlx.mlx_array_free(ref_conv);
            ref_conv = next_ref.next_conv;
            next_ref.next_conv = .{ .ctx = null };
            _ = mlx.mlx_array_free(ref_ssm);
            ref_ssm = next_ref.next_state;
            next_ref.next_state = .{ .ctx = null };

            @memset(&prev_path_vals, 0);
            prev_path_vals[0] = @intCast(rd.accept_path.len);
            for (rd.accept_path, 0..) |node_i, pi| {
                prev_path_vals[1 + pi] = node_i;
            }
        } else {
            @memset(&prev_path_vals, 0);
        }

        _ = mlx.mlx_array_free(ssm_a);
        ssm_a = out_a.committed_state;
        out_a.committed_state = .{ .ctx = null };
        _ = mlx.mlx_array_free(pk_a);
        pk_a = out_a.k;
        out_a.k = .{ .ctx = null };
        _ = mlx.mlx_array_free(pv_a);
        pv_a = out_a.v;
        out_a.v = .{ .ctx = null };
        _ = mlx.mlx_array_free(pg_a);
        pg_a = out_a.gb;
        out_a.gb = .{ .ctx = null };
        _ = mlx.mlx_array_free(ci_a);
        ci_a = out_a.conv_input;
        out_a.conv_input = .{ .ctx = null };
        if (dep_a) |old_da| _ = mlx.mlx_array_free(old_da);
        dep_a = out_a.state_sync;
        out_a.state_sync = .{ .ctx = null };

        _ = mlx.mlx_array_free(ssm_b);
        ssm_b = out_b.committed_state;
        out_b.committed_state = .{ .ctx = null };
        _ = mlx.mlx_array_free(pk_b);
        pk_b = out_b.k;
        out_b.k = .{ .ctx = null };
        _ = mlx.mlx_array_free(pv_b);
        pv_b = out_b.v;
        out_b.v = .{ .ctx = null };
        _ = mlx.mlx_array_free(pg_b);
        pg_b = out_b.gb;
        out_b.gb = .{ .ctx = null };
        _ = mlx.mlx_array_free(ci_b);
        ci_b = out_b.conv_input;
        out_b.conv_input = .{ .ctx = null };
        if (dep_b) |old_db| _ = mlx.mlx_array_free(old_db);
        dep_b = out_b.state_sync;
        out_b.state_sync = .{ .ctx = null };
    }

    return .{
        .worst_xr_max = worst_xr_max,
        .worst_xr_cos = worst_xr_cos,
        .worst_st_max = worst_st_max,
        .worst_st_cos = worst_st_cos,
    };
}

/// Wave 28C GPU parity test for Solo `B=1` Fused Lazy-Commit In-Place GDN (`SOLO_LAZY=1`, `EPI_MODE=11`):
/// Tests multi-round sequences across Qwen4 geometry (`HK=16, HV=32, KH_BLK=1`) and `GRP=1` (`HK=4, HV=4, KH_BLK=2`):
///   - Cold start (`prev_L=0`, read-only `state_in` verified 0-ULP unchanged)
///   - Linear accept (`prev_L=3, W=8`)
///   - Branching tree (`W=12`, multiple forks including `p=8`, non-sequential accept)
///   - Deep branching chain (`W=15`, non-sequential `prev_L=10` exercising `pt >= 8` L2 fallback!)
///   - Short accept (`prev_L=2 < 3` mixed conv-prefix shift)
///   - Worst-case `TL=16, KH_BLK=2` SMEM fit + `prev_L=6` (`pt >= 4` L2 fallback)
/// Verifies `x_rot`, final in-place `ssm_state`, `conv_state`, fixed-capacity prework `(k, v, gb, conv_input)`,
/// and 0-ULP bit-for-bit repeat determinism against reference `gdnVerifyTreeSingleDispatch` + `EPI_MODE=14` replay.
pub fn runWave28SoloLazyGdnParity(s: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;

    const lin5 = [_]i32{ -1, 0, 1, 2, 3 };
    const lin8 = [_]i32{ -1, 0, 1, 2, 3, 4, 5, 6 };
    const tree12 = [_]i32{ -1, 0, 1, 2, 1, 4, 5, 0, 7, 8, 8, 10 };
    const tree15 = [_]i32{ -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 8, 12, 13 };
    const lin15 = [_]i32{ -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13 };
    const lin4 = [_]i32{ -1, 0, 1, 2 };

    const q4_rounds = [_]SoloLazyRoundSpec{
        .{ .parents = &lin5, .is_linear = true, .accept_path = &[_]i32{ 0, 1, 2 } },
        .{ .parents = &lin8, .is_linear = true, .accept_path = &[_]i32{ 0, 1, 2, 3, 4 } },
        .{ .parents = &tree12, .is_linear = false, .accept_path = &[_]i32{ 0, 7, 8, 10, 11 } },
        .{ .parents = &tree15, .is_linear = false, .accept_path = &[_]i32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 12 } },
        .{ .parents = &lin15, .is_linear = true, .accept_path = &[_]i32{ 0, 1 } },
        .{ .parents = &lin4, .is_linear = true, .accept_path = &[_]i32{} },
    };
    const m1 = try runSoloLazySequence(16, 32, 128, 128, 2048, &q4_rounds, false, 0x28C_5010, s);
    const m1_f = try runSoloLazySequence(16, 32, 128, 128, 2048, &q4_rounds, true, 0x28C_5010, s);

    const lin16 = [_]i32{ -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14 };
    const tree16 = [_]i32{ -1, 0, 1, 2, 3, 1, 5, 6, 0, 8, 9, 5, 11, 12, 11, 14 };
    const grp1_rounds = [_]SoloLazyRoundSpec{
        .{ .parents = &lin16, .is_linear = true, .accept_path = &[_]i32{ 0, 1, 2, 3, 4, 5 } },
        .{ .parents = &tree16, .is_linear = false, .accept_path = &[_]i32{} },
    };
    const m2 = try runSoloLazySequence(4, 4, 128, 128, 512, &grp1_rounds, false, 0x28C_6101, s);
    const m2_f = try runSoloLazySequence(4, 4, 128, 128, 512, &grp1_rounds, true, 0x28C_6101, s);

    std.debug.print(
        "gpu-nax epilogue: wave28c/29c solo lazy-commit in-place GDN parity (split N_DV_BLK=4 Q4 xr_max={e:.2} st_max={e:.2} GRP1 xr_max={e:.2} | fused N_DV_BLK=1 Q4 xr_max={e:.2} xr_cos={d:.7} st_max={e:.2} GRP1 xr_max={e:.2} | prework+conv+repeat 0-ULP) -> ok\n",
        .{ m1.worst_xr_max, m1.worst_st_max, m2.worst_xr_max, m1_f.worst_xr_max, m1_f.worst_xr_cos, m1_f.worst_st_max, m2_f.worst_xr_max },
    );
}

pub fn suiteWave28SoloLazyParity() !void {
    return runWave28SoloLazyGdnParity(mlx.gpuStream());
}

test "gpu-nax: wave28 solo lazy-commit in-place GDN parity" {
    try runWave28SoloLazyGdnParity(mlx.gpuStream());
}
