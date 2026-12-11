//! Exact Chunkwise WY-Representation GDN Prefill (`BT = 64`, `dk = 128`, `dv = 128`) on BF16 NAX.
//!   1. `tnx_gdn_wy_prep_fused`:      parallel over `(chunk, hk, batch)`; shared Q/K, NAX 32x32 Step 3, outputs `W`, `U`, `A`, `g_cum` (no `k_dec`).
//!   2. `tnx_gdn_wy_state_out_fused`: serial chunk scan per `(hv, batch)` fused with Y output via `V_new_dec^T @ K` (no `h_chunks`/`v_new`).
//!   3. `tnx_gdn_wy_par_pass2a/2b/2c`: exact `G = 8` segment-parallel scan (`DV_SPLIT = 2`) when `n_chunks >= 32 and n_chunks % 8 == 0`.

const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const host = @import("../host.zig");
const sign_lut = @import("../w8a8/sign_lut.zig");

const MPP_HEADER = @embedFile("../mpp.metal");
const SIGN_LUT_HEADER = sign_lut.SIGN_LUT_HEADER;
pub const SOURCE = @embedFile("gdn_chunk.metal");

var g_chunk_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;

var wy_prep_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_prep_fast_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_prep_v3_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_prep_v5_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_prep_v6_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_prep_prework_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var wy_prep_prework_fast_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var wy_prep_prework_v3_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var wy_prep_prework_v4_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var wy_prep_prework_v5_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var wy_prep_prework_v6_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var wy_prep_prework_v6_vconv4_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var wy_prep_prework_v6_smem_qk_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var wy_prep_prework_v6_vconv4_smem_qk_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var wy_state_out_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_state_out_fast_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_state_out_v3_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_state_out_v4_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_state_out_v5_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_state_out_v6_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_state_out_v6_gqa_pair_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_state_out_v6_dv8_smem_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_state_out_v6_p2_reg_u_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_state_out_v6_hsplit1_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_state_out_v6_dv8_smem_hsplit1_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_state_out_v6_hsplit2_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_state_out_v6_dv8_smem_hsplit2_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_state_out_v6_hsplit3_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_state_out_v6_dv8_smem_hsplit3_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_state_out_quant_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_state_out_quant_v2_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2a_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2a_v5_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2a_g2_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2a_g2_v5_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2b_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2b_1_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2b_2_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2b_3_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2c_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2c_fast_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2c_v3_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2c_v4_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2c_v5_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2c_v6_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2c_v6_dv8_smem_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2c_v6_p2_reg_u_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2c_g2_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2c_g2_fast_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2c_g2_v3_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2c_g2_v4_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2c_g2_v5_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2c_g2_v6_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2c_g2_v6_gqa_pair_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2c_g2_v6_dv8_smem_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2c_g2_v6_p2_reg_u_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2c_tree_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2c_tree_fast_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2c_tree_v3_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2c_tree_v4_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2c_tree_v5_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2c_tree_v6_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2c_tree_v6_dv8_smem_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2c_tree_v6_p2_reg_u_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2c_quant_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2c_quant_v2_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2c_quant_g2_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2c_quant_g2_v2_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2c_quant_tree_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_par_pass2c_quant_tree_v2_kernel: ?mlx.mlx_fast_metal_kernel = null;

const PrepCfgKey = struct {
    batch: c_int,
    seq_len: c_int,
    hk: c_int,
    hv: c_int,
    in_dt: mlx.mlx_dtype,
    g_dt: mlx.mlx_dtype,
    beta_dt: mlx.mlx_dtype,
    wy_step2_nax: bool,
};
const PrepPreworkCfgKey = struct {
    batch: c_int,
    seq_len: c_int,
    hk: c_int,
    hv: c_int,
    qkv_stride: c_int,
    qkv_off: c_int,
    a_stride: c_int,
    a_off: c_int,
    b_stride: c_int,
    b_off: c_int,
    eps_bits: u32,
    in_dt: mlx.mlx_dtype,
    qk_chunk: bool,
    has_conv_init: bool,
    wy_step2_nax: bool,
};
const StateOutCfgKey = struct {
    batch: c_int,
    seq_len: c_int,
    hk: c_int,
    hv: c_int,
    dv_split: c_int,
    nsg: c_int,
    qk_chunk: bool,
    has_ssm_init: bool,
    gqa_pair: bool = false,
    st_dt: mlx.mlx_dtype,
    out_dt: mlx.mlx_dtype,
};
const Par2aCfgKey = struct {
    batch: c_int,
    n_chunks: c_int,
    hk: c_int,
    hv: c_int,
    dv_split: c_int,
    seg_g: c_int,
    qk_chunk: bool,
    has_ssm_init: bool,
    st_dt: mlx.mlx_dtype,
    seg_dt: mlx.mlx_dtype,
};
const Par2bCfgKey = struct {
    batch: c_int,
    hv: c_int,
    dv_split: c_int,
    seg_g: c_int,
    st_dt: mlx.mlx_dtype,
    seg_dt: mlx.mlx_dtype,
};
const Par2bTreeCfgKey = struct {
    batch: c_int,
    hv: c_int,
    dv_split: c_int,
    st_dt: mlx.mlx_dtype,
    seg_dt: mlx.mlx_dtype,
};
const Par2cCfgKey = struct {
    batch: c_int,
    seq_len: c_int,
    hk: c_int,
    hv: c_int,
    dv_split: c_int,
    seg_g: c_int,
    qk_chunk: bool,
    has_ssm_init: bool,
    gqa_pair: bool = false,
    st_dt: mlx.mlx_dtype,
    out_dt: mlx.mlx_dtype,
};
const NgqCfgKey = struct {
    batch: c_int,
    seq_len: c_int,
    hk: c_int,
    hv: c_int,
    seg_g: c_int,
    z_off: c_int,
    z_stride: c_int,
    eps_bits: u32,
    qk_chunk: bool,
    has_ssm_init: bool,
    st_dt: mlx.mlx_dtype,
    z_dt: mlx.mlx_dtype,
    nw_dt: mlx.mlx_dtype,
};

var g_prep_cfgs: std.AutoHashMapUnmanaged(PrepCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_prep_prework_cfgs: std.AutoHashMapUnmanaged(PrepPreworkCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_state_out_cfgs: std.AutoHashMapUnmanaged(StateOutCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_state_out_quant_cfgs: std.AutoHashMapUnmanaged(NgqCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_par2a_cfgs: std.AutoHashMapUnmanaged(Par2aCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_par2b_cfgs: std.AutoHashMapUnmanaged(Par2bCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_par2b_1_cfgs: std.AutoHashMapUnmanaged(Par2bTreeCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_par2b_2_cfgs: std.AutoHashMapUnmanaged(Par2bTreeCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_par2b_3_cfgs: std.AutoHashMapUnmanaged(Par2bTreeCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_par2c_cfgs: std.AutoHashMapUnmanaged(Par2cCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_par2c_tree_cfgs: std.AutoHashMapUnmanaged(Par2cCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_par2c_quant_cfgs: std.AutoHashMapUnmanaged(NgqCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_par2c_quant_tree_cfgs: std.AutoHashMapUnmanaged(NgqCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};

pub const GdnChunkOut = struct {
    y: mlx.mlx_array, // [B, S, hv, 128] out_dtype
    ssm_state: mlx.mlx_array, // [B, hv, 128, 128] ssm_in dtype

    pub fn deinit(self: *GdnChunkOut) void {
        if (self.y.ctx != null) _ = mlx.mlx_array_free(self.y);
        if (self.ssm_state.ctx != null) _ = mlx.mlx_array_free(self.ssm_state);
        self.* = .{ .y = .{ .ctx = null }, .ssm_state = .{ .ctx = null } };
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

fn wyPrepNaxEnabled() bool {
    if (std.c.getenv("TNX_GDN_WY_PREP_NAX")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return true;
    }
    return true;
}

pub fn wyFastEnabled() bool {
    if (std.c.getenv("TNX_GDN_WY_FAST")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return true;
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
    }
    return false;
}

pub fn wyV3Enabled() bool {
    if (std.c.getenv("TNX_GDN_WY_V3")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return true;
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
    }
    return false;
}

pub fn wyV4Enabled() bool {
    if (std.c.getenv("TNX_GDN_WY_V4")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return true;
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
    }
    return false;
}

pub fn wyV5Enabled() bool {
    if (std.c.getenv("TNX_GDN_WY_V5")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return true;
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
    }
    return false;
}

pub fn wyV6Enabled() bool {
    if (std.c.getenv("TNX_GDN_WY_V6")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return true;
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
    }
    return false;
}

fn wyFastOrVariantEnabled() bool {
    return wyFastEnabled() or wyV4Enabled() or wyV5Enabled() or wyV6Enabled();
}

pub fn wyGqaPairEnabled() bool {
    if (std.c.getenv("TNX_GDN_WY_GQA_PAIR")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return true;
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
    }
    return false;
}

pub fn wyDv8SmemEnabled() bool {
    if (std.c.getenv("TNX_GDN_WY_DV8_SMEM")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return true;
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
    }
    return false;
}

pub fn wyV6Vconv4Enabled() bool {
    if (std.c.getenv("TNX_GDN_WY_V6_VCONV4")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return true;
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
    }
    return false;
}

pub fn wyP1SmemQkEnabled() bool {
    if (std.c.getenv("TNX_GDN_WY_P1_SMEM_QK")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return true;
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
    }
    return false;
}

pub fn wyP2RegUEnabled() bool {
    if (std.c.getenv("TNX_GDN_WY_P2_REG_U")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return true;
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
    }
    return false;
}

pub fn qkChunkEnabled() bool {
    if (std.c.getenv("TNX_GDN_QK_CHUNK")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return true;
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
    }
    return false;
}

pub fn wyTailEnabled() bool {
    if (std.c.getenv("MLX_SERVE_QWEN4_GDN_WY_TAIL")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return true;
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
    }
    return false;
}

pub fn fuseNgqV2Enabled() bool {
    if (std.c.getenv("TNX_GDN_FUSE_NGQ_V2")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return true;
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
    }
    return false;
}

pub fn wyStep2NaxEnabled() bool {
    if (std.c.getenv("TNX_GDN_WY_STEP2_NAX")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return true;
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
    }
    return false;
}

/// Decouples Pass 1 FP32 `a + dt_bias` + exact `exp`/`log` behind `TNX_GDN_P1_F32=1` (default `0`).
fn wyP1F32Enabled() bool {
    if (std.c.getenv("TNX_GDN_P1_F32")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return true;
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
    }
    return false;
}

/// Returns the GDN chunked state feedback split mode (`TNX_GDN_WY_H_SPLIT2`: 0=off, 1=H_hi+H_lo+exact_exp, 2=+vn_dec_hi+lo, 3=vn_dec_hi+lo+exact_exp).
pub fn wyHSplit2Mode() c_int {
    if (std.c.getenv("TNX_GDN_WY_H_SPLIT2")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "1")) return 1;
        if (std.mem.eql(u8, s, "2")) return 2;
        if (std.mem.eql(u8, s, "3")) return 3;
    }
    return 0;
}

fn parAnyEnabled() bool {
    if (std.c.getenv("TNX_GDN_PAR_ANY")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return true;
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
    }
    return false;
}

fn getPrepKernelMode(fast: bool, v3: bool, v5: bool, v6: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_chunk_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_chunk_mu);
    const slot = if (v6) &wy_prep_v6_kernel else if (v3) &wy_prep_v3_kernel else if (v5) &wy_prep_v5_kernel else if (fast) &wy_prep_fast_kernel else &wy_prep_kernel;
    if (slot.*) |k| return k;
    const nax = wyPrepNaxEnabled();
    const hdr = if (nax and v6)
        MPP_HEADER ++ "#define WY_KERNEL 1\n#define PREWORK 0\n#define WY_PREP_NAX 1\n#define WY_FAST 1\n#define WY_V6 1\n"
    else if (v6)
        MPP_HEADER ++ "#define WY_KERNEL 1\n#define PREWORK 0\n#define WY_PREP_NAX 0\n#define WY_FAST 1\n#define WY_V6 1\n"
    else if (nax and v3)
        MPP_HEADER ++ "#define WY_KERNEL 1\n#define PREWORK 0\n#define WY_PREP_NAX 1\n#define WY_FAST 1\n#define WY_V3 1\n"
    else if (v3)
        MPP_HEADER ++ "#define WY_KERNEL 1\n#define PREWORK 0\n#define WY_PREP_NAX 0\n#define WY_FAST 1\n#define WY_V3 1\n"
    else if (nax and v5)
        MPP_HEADER ++ "#define WY_KERNEL 1\n#define PREWORK 0\n#define WY_PREP_NAX 1\n#define WY_FAST 1\n#define WY_V5 1\n"
    else if (v5)
        MPP_HEADER ++ "#define WY_KERNEL 1\n#define PREWORK 0\n#define WY_PREP_NAX 0\n#define WY_FAST 1\n#define WY_V5 1\n"
    else if (nax and fast)
        MPP_HEADER ++ "#define WY_KERNEL 1\n#define PREWORK 0\n#define WY_PREP_NAX 1\n#define WY_FAST 1\n"
    else if (nax)
        MPP_HEADER ++ "#define WY_KERNEL 1\n#define PREWORK 0\n#define WY_PREP_NAX 1\n"
    else if (fast)
        MPP_HEADER ++ "#define WY_KERNEL 1\n#define PREWORK 0\n#define WY_PREP_NAX 0\n#define WY_FAST 1\n"
    else
        MPP_HEADER ++ "#define WY_KERNEL 1\n#define PREWORK 0\n#define WY_PREP_NAX 0\n";
    const k = try buildKernel(
        if (v6) "tnx_gdn_wy_prep_fused_v6" else if (v3) "tnx_gdn_wy_prep_fused_v3" else if (v5) "tnx_gdn_wy_prep_fused_v5" else if (fast) "tnx_gdn_wy_prep_fused_fast" else "tnx_gdn_wy_prep_fused",
        &.{ "q", "k", "v", "g", "beta" },
        &.{ "w", "u", "a", "g_cum" },
        hdr,
    );
    slot.* = k;
    return k;
}

fn getPrepKernel() !mlx.mlx_fast_metal_kernel {
    const v5 = wyV5Enabled();
    const v6 = wyV6Enabled();
    return getPrepKernelMode(wyFastEnabled() or v5 or v6, wyV3Enabled(), v5, v6);
}

fn getPrepPreworkKernelModeOpt(fast: bool, v3: bool, v4: bool, v5: bool, v6: bool, p1_smem_qk: bool, wy_hsplit2: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_chunk_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_chunk_mu);
    const v6_vconv4 = v6 and wyV6Vconv4Enabled();
    const use_p1_smem_qk = v6 and p1_smem_qk;
    const base_slot = if (v6_vconv4 and use_p1_smem_qk)
        &wy_prep_prework_v6_vconv4_smem_qk_kernel
    else if (v6_vconv4)
        &wy_prep_prework_v6_vconv4_kernel
    else if (use_p1_smem_qk)
        &wy_prep_prework_v6_smem_qk_kernel
    else if (v6)
        &wy_prep_prework_v6_kernel
    else if (v4)
        &wy_prep_prework_v4_kernel
    else if (v3)
        &wy_prep_prework_v3_kernel
    else if (v5)
        &wy_prep_prework_v5_kernel
    else if (fast)
        &wy_prep_prework_fast_kernel
    else
        &wy_prep_prework_kernel;
    const slot = &base_slot[@intFromBool(wy_hsplit2)];
    if (slot.*) |k| return k;
    const nax = wyPrepNaxEnabled();
    const base_hdr: [:0]const u8 = if (nax and v6_vconv4 and use_p1_smem_qk)
        MPP_HEADER ++ "#define WY_KERNEL 1\n#define PREWORK 1\n#define WY_PREP_NAX 1\n#define WY_FAST 1\n#define WY_V6 1\n#define WY_V6_VCONV4 1\n#define WY_P1_SMEM_QK 1\n"
    else if (v6_vconv4 and use_p1_smem_qk)
        MPP_HEADER ++ "#define WY_KERNEL 1\n#define PREWORK 1\n#define WY_PREP_NAX 0\n#define WY_FAST 1\n#define WY_V6 1\n#define WY_V6_VCONV4 1\n#define WY_P1_SMEM_QK 1\n"
    else if (nax and v6_vconv4)
        MPP_HEADER ++ "#define WY_KERNEL 1\n#define PREWORK 1\n#define WY_PREP_NAX 1\n#define WY_FAST 1\n#define WY_V6 1\n#define WY_V6_VCONV4 1\n"
    else if (v6_vconv4)
        MPP_HEADER ++ "#define WY_KERNEL 1\n#define PREWORK 1\n#define WY_PREP_NAX 0\n#define WY_FAST 1\n#define WY_V6 1\n#define WY_V6_VCONV4 1\n"
    else if (nax and use_p1_smem_qk)
        MPP_HEADER ++ "#define WY_KERNEL 1\n#define PREWORK 1\n#define WY_PREP_NAX 1\n#define WY_FAST 1\n#define WY_V6 1\n#define WY_P1_SMEM_QK 1\n"
    else if (use_p1_smem_qk)
        MPP_HEADER ++ "#define WY_KERNEL 1\n#define PREWORK 1\n#define WY_PREP_NAX 0\n#define WY_FAST 1\n#define WY_V6 1\n#define WY_P1_SMEM_QK 1\n"
    else if (nax and v6)
        MPP_HEADER ++ "#define WY_KERNEL 1\n#define PREWORK 1\n#define WY_PREP_NAX 1\n#define WY_FAST 1\n#define WY_V6 1\n"
    else if (v6)
        MPP_HEADER ++ "#define WY_KERNEL 1\n#define PREWORK 1\n#define WY_PREP_NAX 0\n#define WY_FAST 1\n#define WY_V6 1\n"
    else if (nax and v4)
        MPP_HEADER ++ "#define WY_KERNEL 1\n#define PREWORK 1\n#define WY_PREP_NAX 1\n#define WY_FAST 1\n#define WY_V4 1\n"
    else if (v4)
        MPP_HEADER ++ "#define WY_KERNEL 1\n#define PREWORK 1\n#define WY_PREP_NAX 0\n#define WY_FAST 1\n#define WY_V4 1\n"
    else if (nax and v3)
        MPP_HEADER ++ "#define WY_KERNEL 1\n#define PREWORK 1\n#define WY_PREP_NAX 1\n#define WY_FAST 1\n#define WY_V3 1\n"
    else if (v3)
        MPP_HEADER ++ "#define WY_KERNEL 1\n#define PREWORK 1\n#define WY_PREP_NAX 0\n#define WY_FAST 1\n#define WY_V3 1\n"
    else if (nax and v5)
        MPP_HEADER ++ "#define WY_KERNEL 1\n#define PREWORK 1\n#define WY_PREP_NAX 1\n#define WY_FAST 1\n#define WY_V5 1\n"
    else if (v5)
        MPP_HEADER ++ "#define WY_KERNEL 1\n#define PREWORK 1\n#define WY_PREP_NAX 0\n#define WY_FAST 1\n#define WY_V5 1\n"
    else if (nax and fast)
        MPP_HEADER ++ "#define WY_KERNEL 1\n#define PREWORK 1\n#define WY_PREP_NAX 1\n#define WY_FAST 1\n"
    else if (nax)
        MPP_HEADER ++ "#define WY_KERNEL 1\n#define PREWORK 1\n#define WY_PREP_NAX 1\n"
    else if (fast)
        MPP_HEADER ++ "#define WY_KERNEL 1\n#define PREWORK 1\n#define WY_PREP_NAX 0\n#define WY_FAST 1\n"
    else
        MPP_HEADER ++ "#define WY_KERNEL 1\n#define PREWORK 1\n#define WY_PREP_NAX 0\n";
    const base_name: [:0]const u8 = if (v6_vconv4 and use_p1_smem_qk)
        "tnx_gdn_wy_prep_prework_fused_v6_vconv4_smem_qk"
    else if (v6_vconv4)
        "tnx_gdn_wy_prep_prework_fused_v6_vconv4"
    else if (use_p1_smem_qk)
        "tnx_gdn_wy_prep_prework_fused_v6_smem_qk"
    else if (v6)
        "tnx_gdn_wy_prep_prework_fused_v6"
    else if (v4)
        "tnx_gdn_wy_prep_prework_fused_v4"
    else if (v3)
        "tnx_gdn_wy_prep_prework_fused_v3"
    else if (v5)
        "tnx_gdn_wy_prep_prework_fused_v5"
    else if (fast)
        "tnx_gdn_wy_prep_prework_fused_fast"
    else
        "tnx_gdn_wy_prep_prework_fused";
    const hdr_alloc: ?[:0]u8 = if (wy_hsplit2)
        try std.fmt.allocPrintSentinel(std.heap.c_allocator, "{s}#define WY_H_SPLIT2 1\n", .{base_hdr}, 0)
    else
        null;
    defer if (hdr_alloc) |h| std.heap.c_allocator.free(h);
    const name_alloc: ?[:0]u8 = if (wy_hsplit2)
        try std.fmt.allocPrintSentinel(std.heap.c_allocator, "{s}_hs", .{base_name}, 0)
    else
        null;
    defer if (name_alloc) |n| std.heap.c_allocator.free(n);
    const hdr: [*:0]const u8 = if (hdr_alloc) |h| h.ptr else base_hdr.ptr;
    const kname: [*:0]const u8 = if (name_alloc) |n| n.ptr else base_name.ptr;
    const k = try buildKernel(
        kname,
        &.{ "qkv", "conv_state", "conv_w", "a_in", "b_in", "A_log", "dt_bias", "q_scale", "k_scale" },
        &.{ "w", "u", "a", "g_cum", "q_out", "k_out", "conv_out" },
        hdr,
    );
    slot.* = k;
    return k;
}

fn getPrepPreworkKernelMode(fast: bool, v3: bool, v4: bool, v5: bool, v6: bool) !mlx.mlx_fast_metal_kernel {
    return getPrepPreworkKernelModeOpt(fast, v3, v4, v5, v6, wyP1SmemQkEnabled(), wyP1F32Enabled());
}

fn getPrepPreworkKernel() !mlx.mlx_fast_metal_kernel {
    const v5 = wyV5Enabled();
    const v6 = wyV6Enabled();
    return getPrepPreworkKernelMode(wyFastEnabled() or v5 or v6, wyV3Enabled(), wyV4Enabled(), v5, v6);
}

fn getStateOutKernelModeOptSplit(fast: bool, v3: bool, v4: bool, v5: bool, v6: bool, gqa_pair: bool, dv8_smem: bool, p2_reg_u: bool, h_split2: c_int) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_chunk_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_chunk_mu);
    const use_gqa_pair = v6 and gqa_pair;
    const use_p2_reg_u = !use_gqa_pair and v6 and p2_reg_u;
    const use_dv8_smem = !use_gqa_pair and !use_p2_reg_u and v6 and dv8_smem;
    const use_split: c_int = if (!use_gqa_pair and !use_p2_reg_u and v6 and !v4) h_split2 else 0;
    const slot = if (use_split == 1)
        (if (use_dv8_smem) &wy_state_out_v6_dv8_smem_hsplit1_kernel else &wy_state_out_v6_hsplit1_kernel)
    else if (use_split == 2)
        (if (use_dv8_smem) &wy_state_out_v6_dv8_smem_hsplit2_kernel else &wy_state_out_v6_hsplit2_kernel)
    else if (use_split >= 3)
        (if (use_dv8_smem) &wy_state_out_v6_dv8_smem_hsplit3_kernel else &wy_state_out_v6_hsplit3_kernel)
    else if (use_gqa_pair)
        &wy_state_out_v6_gqa_pair_kernel
    else if (use_p2_reg_u)
        &wy_state_out_v6_p2_reg_u_kernel
    else if (use_dv8_smem)
        &wy_state_out_v6_dv8_smem_kernel
    else if (v6)
        &wy_state_out_v6_kernel
    else if (v4)
        &wy_state_out_v4_kernel
    else if (v3)
        &wy_state_out_v3_kernel
    else if (v5)
        &wy_state_out_v5_kernel
    else if (fast)
        &wy_state_out_fast_kernel
    else
        &wy_state_out_kernel;
    if (slot.*) |k| return k;
    const k = try buildKernel(
        if (use_split == 1)
            (if (use_dv8_smem) "tnx_gdn_wy_state_out_fused_v6_dv8_smem_hsplit1" else "tnx_gdn_wy_state_out_fused_v6_hsplit1")
        else if (use_split == 2)
            (if (use_dv8_smem) "tnx_gdn_wy_state_out_fused_v6_dv8_smem_hsplit2" else "tnx_gdn_wy_state_out_fused_v6_hsplit2")
        else if (use_split >= 3)
            (if (use_dv8_smem) "tnx_gdn_wy_state_out_fused_v6_dv8_smem_hsplit3" else "tnx_gdn_wy_state_out_fused_v6_hsplit3")
        else if (use_gqa_pair)
            "tnx_gdn_wy_state_out_fused_v6_gqa_pair"
        else if (use_p2_reg_u)
            "tnx_gdn_wy_state_out_fused_v6_p2_reg_u"
        else if (use_dv8_smem)
            "tnx_gdn_wy_state_out_fused_v6_dv8_smem"
        else if (v6)
            "tnx_gdn_wy_state_out_fused_v6"
        else if (v4)
            "tnx_gdn_wy_state_out_fused_v4"
        else if (v3)
            "tnx_gdn_wy_state_out_fused_v3"
        else if (v5)
            "tnx_gdn_wy_state_out_fused_v5"
        else if (fast)
            "tnx_gdn_wy_state_out_fused_fast"
        else
            "tnx_gdn_wy_state_out_fused",
        &.{ "q", "k", "w", "u", "a", "g_cum", "state_in", "s_out_p" },
        &.{ "y", "state_out" },
        if (use_split == 1 and use_dv8_smem)
            MPP_HEADER ++ "#define WY_KERNEL 2\n#define WY_FAST 1\n#define WY_V6 1\n#define WY_DV8_SMEM 1\n#define WY_H_SPLIT2 1\n"
        else if (use_split == 1)
            MPP_HEADER ++ "#define WY_KERNEL 2\n#define WY_FAST 1\n#define WY_V6 1\n#define WY_H_SPLIT2 1\n"
        else if (use_split == 2 and use_dv8_smem)
            MPP_HEADER ++ "#define WY_KERNEL 2\n#define WY_FAST 1\n#define WY_V6 1\n#define WY_DV8_SMEM 1\n#define WY_H_SPLIT2 2\n"
        else if (use_split == 2)
            MPP_HEADER ++ "#define WY_KERNEL 2\n#define WY_FAST 1\n#define WY_V6 1\n#define WY_H_SPLIT2 2\n"
        else if (use_split >= 3 and use_dv8_smem)
            MPP_HEADER ++ "#define WY_KERNEL 2\n#define WY_FAST 1\n#define WY_V6 1\n#define WY_DV8_SMEM 1\n#define WY_H_SPLIT2 3\n"
        else if (use_split >= 3)
            MPP_HEADER ++ "#define WY_KERNEL 2\n#define WY_FAST 1\n#define WY_V6 1\n#define WY_H_SPLIT2 3\n"
        else if (use_gqa_pair)
            MPP_HEADER ++ "#define WY_KERNEL 2\n#define WY_FAST 1\n#define WY_V6 1\n#define WY_GQA_PAIR 1\n"
        else if (use_p2_reg_u)
            MPP_HEADER ++ "#define WY_KERNEL 2\n#define WY_FAST 1\n#define WY_V6 1\n#define WY_P2_REG_U 1\n"
        else if (use_dv8_smem)
            MPP_HEADER ++ "#define WY_KERNEL 2\n#define WY_FAST 1\n#define WY_V6 1\n#define WY_DV8_SMEM 1\n"
        else if (v6)
            MPP_HEADER ++ "#define WY_KERNEL 2\n#define WY_FAST 1\n#define WY_V6 1\n"
        else if (v4)
            MPP_HEADER ++ "#define WY_KERNEL 2\n#define WY_FAST 1\n#define WY_V4 1\n"
        else if (v3)
            MPP_HEADER ++ "#define WY_KERNEL 2\n#define WY_FAST 1\n#define WY_V3 1\n"
        else if (v5)
            MPP_HEADER ++ "#define WY_KERNEL 2\n#define WY_FAST 1\n#define WY_V5 1\n"
        else if (fast)
            MPP_HEADER ++ "#define WY_KERNEL 2\n#define WY_FAST 1\n"
        else
            MPP_HEADER ++ "#define WY_KERNEL 2\n",
    );
    slot.* = k;
    return k;
}

fn getStateOutKernelModeOpt(fast: bool, v3: bool, v4: bool, v5: bool, v6: bool, gqa_pair: bool, dv8_smem: bool, p2_reg_u: bool) !mlx.mlx_fast_metal_kernel {
    return getStateOutKernelModeOptSplit(fast, v3, v4, v5, v6, gqa_pair, dv8_smem, p2_reg_u, 0);
}

fn getStateOutKernelMode(fast: bool, v3: bool, v4: bool, v5: bool, v6: bool, gqa_pair: bool, dv8_smem: bool) !mlx.mlx_fast_metal_kernel {
    return getStateOutKernelModeOpt(fast, v3, v4, v5, v6, gqa_pair, dv8_smem, false);
}

fn getStateOutKernel() !mlx.mlx_fast_metal_kernel {
    const v5 = wyV5Enabled();
    const v6 = wyV6Enabled();
    return getStateOutKernelMode(wyFastEnabled() or v5 or v6, wyV3Enabled(), wyV4Enabled(), v5, v6, false, false);
}

fn getStateOutQuantKernelMode(v2: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_chunk_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_chunk_mu);
    const slot = if (v2) &wy_state_out_quant_v2_kernel else &wy_state_out_quant_kernel;
    if (slot.*) |k| return k;
    const k = try buildKernel(
        if (v2) "tnx_gdn_wy_state_out_quant_v2_fused" else "tnx_gdn_wy_state_out_quant_fused",
        &.{ "q", "k", "w", "u", "a", "g_cum", "state_in", "z_buf", "norm_w", "s_out_p" },
        &.{ "xq", "xs", "state_out" },
        if (v2)
            MPP_HEADER ++ SIGN_LUT_HEADER ++ "#define WY_KERNEL 2\n#define FUSE_NGQ 1\n#define FUSE_NGQ_V2 1\n"
        else
            MPP_HEADER ++ SIGN_LUT_HEADER ++ "#define WY_KERNEL 2\n#define FUSE_NGQ 1\n",
    );
    slot.* = k;
    return k;
}

fn getStateOutQuantKernel() !mlx.mlx_fast_metal_kernel {
    return getStateOutQuantKernelMode(fuseNgqV2Enabled());
}

fn getParPass2aKernelMode(par_g2: bool, v5: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_chunk_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_chunk_mu);
    if (par_g2) {
        const slot = if (v5) &wy_par_pass2a_g2_v5_kernel else &wy_par_pass2a_g2_kernel;
        if (slot.*) |k| return k;
        const k = try buildKernel(
            if (v5) "tnx_gdn_wy_par_pass2a_g2_v5" else "tnx_gdn_wy_par_pass2a_g2",
            &.{ "w", "u", "g_cum", "k", "state_in" },
            &.{"h_b1"},
            if (v5) MPP_HEADER ++ "#define WY_KERNEL 3\n#define PAR_G2 1\n#define WY_V5 1\n" else MPP_HEADER ++ "#define WY_KERNEL 3\n#define PAR_G2 1\n",
        );
        slot.* = k;
        return k;
    }
    const slot = if (v5) &wy_par_pass2a_v5_kernel else &wy_par_pass2a_kernel;
    if (slot.*) |k| return k;
    const k = try buildKernel(
        if (v5) "tnx_gdn_wy_par_pass2a_v5" else "tnx_gdn_wy_par_pass2a",
        &.{ "w", "u", "g_cum", "k", "state_in" },
        &.{ "h_b1", "b_seg", "m_seg" },
        if (v5) MPP_HEADER ++ "#define WY_KERNEL 3\n#define WY_V5 1\n" else MPP_HEADER ++ "#define WY_KERNEL 3\n",
    );
    slot.* = k;
    return k;
}

fn getParPass2aKernel() !mlx.mlx_fast_metal_kernel {
    return getParPass2aKernelMode(false, wyV5Enabled() or wyV6Enabled());
}

fn getParPass2bKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_chunk_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_chunk_mu);
    if (wy_par_pass2b_kernel) |k| return k;
    const k = try buildKernel(
        "tnx_gdn_wy_par_pass2b",
        &.{ "h_b1", "b_seg", "m_seg" },
        &.{ "h_bounds", "state_out" },
        MPP_HEADER ++ "#define WY_KERNEL 4\n",
    );
    wy_par_pass2b_kernel = k;
    return k;
}

fn getParPass2b1Kernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_chunk_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_chunk_mu);
    if (wy_par_pass2b_1_kernel) |k| return k;
    const k = try buildKernel(
        "tnx_gdn_wy_par_pass2b_1",
        &.{ "h_b1", "b_seg", "m_seg" },
        &.{ "hb_0", "b_grp", "m_grp" },
        MPP_HEADER ++ "#define WY_KERNEL 6\n",
    );
    wy_par_pass2b_1_kernel = k;
    return k;
}

fn getParPass2b2Kernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_chunk_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_chunk_mu);
    if (wy_par_pass2b_2_kernel) |k| return k;
    const k = try buildKernel(
        "tnx_gdn_wy_par_pass2b_2",
        &.{ "hb_0", "b_grp", "m_grp" },
        &.{ "hb_blk", "state_out" },
        MPP_HEADER ++ "#define WY_KERNEL 7\n",
    );
    wy_par_pass2b_2_kernel = k;
    return k;
}

fn getParPass2b3Kernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_chunk_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_chunk_mu);
    if (wy_par_pass2b_3_kernel) |k| return k;
    const k = try buildKernel(
        "tnx_gdn_wy_par_pass2b_3",
        &.{ "hb_0", "hb_blk", "b_seg", "m_seg" },
        &.{"hb_sub"},
        MPP_HEADER ++ "#define WY_KERNEL 8\n",
    );
    wy_par_pass2b_3_kernel = k;
    return k;
}

fn getParPass2cKernelModeOpt(tree_2b: bool, par_g2: bool, fast: bool, v3: bool, v4: bool, v5: bool, v6: bool, gqa_pair: bool, dv8_smem: bool, p2_reg_u: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_chunk_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_chunk_mu);
    if (par_g2) {
        const use_gqa_pair = v6 and gqa_pair;
        const use_p2_reg_u = !use_gqa_pair and v6 and p2_reg_u;
        const use_dv8_smem = !use_gqa_pair and !use_p2_reg_u and v6 and dv8_smem;
        const slot = if (use_gqa_pair) &wy_par_pass2c_g2_v6_gqa_pair_kernel else if (use_p2_reg_u) &wy_par_pass2c_g2_v6_p2_reg_u_kernel else if (use_dv8_smem) &wy_par_pass2c_g2_v6_dv8_smem_kernel else if (v6) &wy_par_pass2c_g2_v6_kernel else if (v4) &wy_par_pass2c_g2_v4_kernel else if (v3) &wy_par_pass2c_g2_v3_kernel else if (v5) &wy_par_pass2c_g2_v5_kernel else if (fast) &wy_par_pass2c_g2_fast_kernel else &wy_par_pass2c_g2_kernel;
        if (slot.*) |k| return k;
        const k = try buildKernel(
            if (use_gqa_pair) "tnx_gdn_wy_par_pass2c_g2_v6_gqa_pair" else if (use_p2_reg_u) "tnx_gdn_wy_par_pass2c_g2_v6_p2_reg_u" else if (use_dv8_smem) "tnx_gdn_wy_par_pass2c_g2_v6_dv8_smem" else if (v6) "tnx_gdn_wy_par_pass2c_g2_v6" else if (v4) "tnx_gdn_wy_par_pass2c_g2_v4" else if (v3) "tnx_gdn_wy_par_pass2c_g2_v3" else if (v5) "tnx_gdn_wy_par_pass2c_g2_v5" else if (fast) "tnx_gdn_wy_par_pass2c_g2_fast" else "tnx_gdn_wy_par_pass2c_g2",
            &.{ "q", "k", "w", "u", "a", "g_cum", "state_in", "h_b1", "s_out_p" },
            &.{ "y", "state_out" },
            if (use_gqa_pair)
                MPP_HEADER ++ "#define WY_KERNEL 5\n#define PAR_G2 1\n#define WY_FAST 1\n#define WY_V6 1\n#define WY_GQA_PAIR 1\n"
            else if (use_p2_reg_u)
                MPP_HEADER ++ "#define WY_KERNEL 5\n#define PAR_G2 1\n#define WY_FAST 1\n#define WY_V6 1\n#define WY_P2_REG_U 1\n"
            else if (use_dv8_smem)
                MPP_HEADER ++ "#define WY_KERNEL 5\n#define PAR_G2 1\n#define WY_FAST 1\n#define WY_V6 1\n#define WY_DV8_SMEM 1\n"
            else if (v6)
                MPP_HEADER ++ "#define WY_KERNEL 5\n#define PAR_G2 1\n#define WY_FAST 1\n#define WY_V6 1\n"
            else if (v4)
                MPP_HEADER ++ "#define WY_KERNEL 5\n#define PAR_G2 1\n#define WY_FAST 1\n#define WY_V4 1\n"
            else if (v3)
                MPP_HEADER ++ "#define WY_KERNEL 5\n#define PAR_G2 1\n#define WY_FAST 1\n#define WY_V3 1\n"
            else if (v5)
                MPP_HEADER ++ "#define WY_KERNEL 5\n#define PAR_G2 1\n#define WY_FAST 1\n#define WY_V5 1\n"
            else if (fast)
                MPP_HEADER ++ "#define WY_KERNEL 5\n#define PAR_G2 1\n#define WY_FAST 1\n"
            else
                MPP_HEADER ++ "#define WY_KERNEL 5\n#define PAR_G2 1\n",
        );
        slot.* = k;
        return k;
    }
    if (tree_2b) {
        const use_p2_reg_u = v6 and p2_reg_u;
        const use_dv8_smem = !use_p2_reg_u and v6 and dv8_smem;
        const slot = if (use_p2_reg_u) &wy_par_pass2c_tree_v6_p2_reg_u_kernel else if (use_dv8_smem) &wy_par_pass2c_tree_v6_dv8_smem_kernel else if (v6) &wy_par_pass2c_tree_v6_kernel else if (v4) &wy_par_pass2c_tree_v4_kernel else if (v3) &wy_par_pass2c_tree_v3_kernel else if (v5) &wy_par_pass2c_tree_v5_kernel else if (fast) &wy_par_pass2c_tree_fast_kernel else &wy_par_pass2c_tree_kernel;
        if (slot.*) |k| return k;
        const k = try buildKernel(
            if (use_p2_reg_u) "tnx_gdn_wy_par_pass2c_tree_v6_p2_reg_u" else if (use_dv8_smem) "tnx_gdn_wy_par_pass2c_tree_v6_dv8_smem" else if (v6) "tnx_gdn_wy_par_pass2c_tree_v6" else if (v4) "tnx_gdn_wy_par_pass2c_tree_v4" else if (v3) "tnx_gdn_wy_par_pass2c_tree_v3" else if (v5) "tnx_gdn_wy_par_pass2c_tree_v5" else if (fast) "tnx_gdn_wy_par_pass2c_tree_fast" else "tnx_gdn_wy_par_pass2c_tree",
            &.{ "q", "k", "w", "u", "a", "g_cum", "state_in", "h_b1", "h_bounds", "hb_blk", "hb_sub", "s_out_p" },
            &.{"y"},
            if (use_p2_reg_u)
                MPP_HEADER ++ "#define WY_KERNEL 5\n#define TREE_2B 1\n#define WY_FAST 1\n#define WY_V6 1\n#define WY_P2_REG_U 1\n"
            else if (use_dv8_smem)
                MPP_HEADER ++ "#define WY_KERNEL 5\n#define TREE_2B 1\n#define WY_FAST 1\n#define WY_V6 1\n#define WY_DV8_SMEM 1\n"
            else if (v6)
                MPP_HEADER ++ "#define WY_KERNEL 5\n#define TREE_2B 1\n#define WY_FAST 1\n#define WY_V6 1\n"
            else if (v4)
                MPP_HEADER ++ "#define WY_KERNEL 5\n#define TREE_2B 1\n#define WY_FAST 1\n#define WY_V4 1\n"
            else if (v3)
                MPP_HEADER ++ "#define WY_KERNEL 5\n#define TREE_2B 1\n#define WY_FAST 1\n#define WY_V3 1\n"
            else if (v5)
                MPP_HEADER ++ "#define WY_KERNEL 5\n#define TREE_2B 1\n#define WY_FAST 1\n#define WY_V5 1\n"
            else if (fast)
                MPP_HEADER ++ "#define WY_KERNEL 5\n#define TREE_2B 1\n#define WY_FAST 1\n"
            else
                MPP_HEADER ++ "#define WY_KERNEL 5\n#define TREE_2B 1\n",
        );
        slot.* = k;
        return k;
    }
    const use_p2_reg_u = v6 and p2_reg_u;
    const use_dv8_smem = !use_p2_reg_u and v6 and dv8_smem;
    const slot = if (use_p2_reg_u) &wy_par_pass2c_v6_p2_reg_u_kernel else if (use_dv8_smem) &wy_par_pass2c_v6_dv8_smem_kernel else if (v6) &wy_par_pass2c_v6_kernel else if (v4) &wy_par_pass2c_v4_kernel else if (v3) &wy_par_pass2c_v3_kernel else if (v5) &wy_par_pass2c_v5_kernel else if (fast) &wy_par_pass2c_fast_kernel else &wy_par_pass2c_kernel;
    if (slot.*) |k| return k;
    const k = try buildKernel(
        if (use_p2_reg_u) "tnx_gdn_wy_par_pass2c_v6_p2_reg_u" else if (use_dv8_smem) "tnx_gdn_wy_par_pass2c_v6_dv8_smem" else if (v6) "tnx_gdn_wy_par_pass2c_v6" else if (v4) "tnx_gdn_wy_par_pass2c_v4" else if (v3) "tnx_gdn_wy_par_pass2c_v3" else if (v5) "tnx_gdn_wy_par_pass2c_v5" else if (fast) "tnx_gdn_wy_par_pass2c_fast" else "tnx_gdn_wy_par_pass2c",
        &.{ "q", "k", "w", "u", "a", "g_cum", "state_in", "h_b1", "h_bounds", "s_out_p" },
        &.{"y"},
        if (use_p2_reg_u)
            MPP_HEADER ++ "#define WY_KERNEL 5\n#define WY_FAST 1\n#define WY_V6 1\n#define WY_P2_REG_U 1\n"
        else if (use_dv8_smem)
            MPP_HEADER ++ "#define WY_KERNEL 5\n#define WY_FAST 1\n#define WY_V6 1\n#define WY_DV8_SMEM 1\n"
        else if (v6)
            MPP_HEADER ++ "#define WY_KERNEL 5\n#define WY_FAST 1\n#define WY_V6 1\n"
        else if (v4)
            MPP_HEADER ++ "#define WY_KERNEL 5\n#define WY_FAST 1\n#define WY_V4 1\n"
        else if (v3)
            MPP_HEADER ++ "#define WY_KERNEL 5\n#define WY_FAST 1\n#define WY_V3 1\n"
        else if (v5)
            MPP_HEADER ++ "#define WY_KERNEL 5\n#define WY_FAST 1\n#define WY_V5 1\n"
        else if (fast)
            MPP_HEADER ++ "#define WY_KERNEL 5\n#define WY_FAST 1\n"
        else
            MPP_HEADER ++ "#define WY_KERNEL 5\n",
    );
    slot.* = k;
    return k;
}

fn getParPass2cKernelMode(tree_2b: bool, par_g2: bool, fast: bool, v3: bool, v4: bool, v5: bool, v6: bool, gqa_pair: bool, dv8_smem: bool) !mlx.mlx_fast_metal_kernel {
    return getParPass2cKernelModeOpt(tree_2b, par_g2, fast, v3, v4, v5, v6, gqa_pair, dv8_smem, false);
}

fn getParPass2cKernel(tree_2b: bool) !mlx.mlx_fast_metal_kernel {
    const v5 = wyV5Enabled();
    const v6 = wyV6Enabled();
    return getParPass2cKernelMode(tree_2b, false, wyFastEnabled() or v5 or v6, wyV3Enabled(), wyV4Enabled(), v5, v6, false, false);
}

fn getParPass2cQuantKernelMode(tree_2b: bool, par_g2: bool, v2: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_chunk_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_chunk_mu);
    if (par_g2) {
        const slot = if (v2) &wy_par_pass2c_quant_g2_v2_kernel else &wy_par_pass2c_quant_g2_kernel;
        if (slot.*) |k| return k;
        const k = try buildKernel(
            if (v2) "tnx_gdn_wy_par_pass2c_quant_g2_v2" else "tnx_gdn_wy_par_pass2c_quant_g2",
            &.{ "q", "k", "w", "u", "a", "g_cum", "state_in", "h_b1", "z_buf", "norm_w", "s_out_p" },
            &.{ "xq", "xs", "state_out" },
            if (v2)
                MPP_HEADER ++ SIGN_LUT_HEADER ++ "#define WY_KERNEL 5\n#define FUSE_NGQ 1\n#define FUSE_NGQ_V2 1\n#define PAR_G2 1\n"
            else
                MPP_HEADER ++ SIGN_LUT_HEADER ++ "#define WY_KERNEL 5\n#define FUSE_NGQ 1\n#define PAR_G2 1\n",
        );
        slot.* = k;
        return k;
    }
    if (tree_2b) {
        const slot = if (v2) &wy_par_pass2c_quant_tree_v2_kernel else &wy_par_pass2c_quant_tree_kernel;
        if (slot.*) |k| return k;
        const k = try buildKernel(
            if (v2) "tnx_gdn_wy_par_pass2c_quant_tree_v2" else "tnx_gdn_wy_par_pass2c_quant_tree",
            &.{ "q", "k", "w", "u", "a", "g_cum", "state_in", "h_b1", "h_bounds", "hb_blk", "hb_sub", "z_buf", "norm_w", "s_out_p" },
            &.{ "xq", "xs" },
            if (v2)
                MPP_HEADER ++ SIGN_LUT_HEADER ++ "#define WY_KERNEL 5\n#define FUSE_NGQ 1\n#define FUSE_NGQ_V2 1\n#define TREE_2B 1\n"
            else
                MPP_HEADER ++ SIGN_LUT_HEADER ++ "#define WY_KERNEL 5\n#define FUSE_NGQ 1\n#define TREE_2B 1\n",
        );
        slot.* = k;
        return k;
    }
    const slot = if (v2) &wy_par_pass2c_quant_v2_kernel else &wy_par_pass2c_quant_kernel;
    if (slot.*) |k| return k;
    const k = try buildKernel(
        if (v2) "tnx_gdn_wy_par_pass2c_quant_v2" else "tnx_gdn_wy_par_pass2c_quant",
        &.{ "q", "k", "w", "u", "a", "g_cum", "state_in", "h_b1", "h_bounds", "z_buf", "norm_w", "s_out_p" },
        &.{ "xq", "xs" },
        if (v2)
            MPP_HEADER ++ SIGN_LUT_HEADER ++ "#define WY_KERNEL 5\n#define FUSE_NGQ 1\n#define FUSE_NGQ_V2 1\n"
        else
            MPP_HEADER ++ SIGN_LUT_HEADER ++ "#define WY_KERNEL 5\n#define FUSE_NGQ 1\n",
    );
    slot.* = k;
    return k;
}

fn getParPass2cQuantKernel(tree_2b: bool) !mlx.mlx_fast_metal_kernel {
    return getParPass2cQuantKernelMode(tree_2b, false, fuseNgqV2Enabled());
}

fn getPrepConfig(key: PrepCfgKey) !mlx.mlx_fast_metal_kernel_config {
    _ = std.c.pthread_mutex_lock(&g_chunk_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_chunk_mu);
    if (g_prep_cfgs.get(key)) |c| return c;
    const c = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    const n_chunks = @divExact(key.seq_len, 64);
    const wu_sh = [_]c_int{ key.batch, key.hv, n_chunks, 64, 128 };
    const a_sh = [_]c_int{ key.batch, key.hv, n_chunks, 64, 64 };
    const gc_sh = [_]c_int{ key.batch, key.hv, n_chunks, 64 };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &wu_sh, 5, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &wu_sh, 5, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &a_sh, 5, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &gc_sh, 4, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, key.hk * 256, n_chunks, key.batch));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "InT", key.in_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "GT", key.g_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "BetaT", key.beta_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HK", key.hk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HV", key.hv));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "WY_STEP2_NAX", if (key.wy_step2_nax) 1 else 0));
    try g_prep_cfgs.put(std.heap.c_allocator, key, c);
    return c;
}

fn getPrepPreworkConfig(key: PrepPreworkCfgKey) !mlx.mlx_fast_metal_kernel_config {
    _ = std.c.pthread_mutex_lock(&g_chunk_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_chunk_mu);
    if (g_prep_prework_cfgs.get(key)) |c| return c;
    const c = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    const n_chunks = @divTrunc(key.seq_len + 63, 64);
    const wu_sh = [_]c_int{ key.batch, key.hv, n_chunks, 64, 128 };
    const a_sh = [_]c_int{ key.batch, key.hv, n_chunks, 64, 64 };
    const gc_sh = [_]c_int{ key.batch, key.hv, n_chunks, 64 };
    const qk_sh_4 = [_]c_int{ key.batch, n_chunks * 64, key.hk, 128 };
    const qk_sh_5 = [_]c_int{ key.batch, key.hk, n_chunks, 64, 128 };
    const conv_dim = (2 * key.hk + key.hv) * 128;
    const cs_sh = [_]c_int{ key.batch, 3, conv_dim };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &wu_sh, 5, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &wu_sh, 5, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &a_sh, 5, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &gc_sh, 4, .float32));
    if (key.qk_chunk) {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &qk_sh_5, 5, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &qk_sh_5, 5, .bfloat16));
    } else {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &qk_sh_4, 4, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &qk_sh_4, 4, .bfloat16));
    }
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &cs_sh, 3, key.in_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, key.hk * 256, n_chunks, key.batch));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "InT", key.in_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HK", key.hk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HV", key.hv));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "QKV_STRIDE", key.qkv_stride));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "QKV_OFF", key.qkv_off));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "A_STRIDE", key.a_stride));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "A_OFF", key.a_off));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "B_STRIDE", key.b_stride));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "B_OFF", key.b_off));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "EPS_BITS", @bitCast(key.eps_bits)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "QK_CHUNK", if (key.qk_chunk) 1 else 0));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HAS_CONV_INIT", if (key.has_conv_init) 1 else 0));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "WY_STEP2_NAX", if (key.wy_step2_nax) 1 else 0));
    try g_prep_prework_cfgs.put(std.heap.c_allocator, key, c);
    return c;
}

fn getStateOutConfig(key: StateOutCfgKey) !mlx.mlx_fast_metal_kernel_config {
    _ = std.c.pthread_mutex_lock(&g_chunk_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_chunk_mu);
    if (g_state_out_cfgs.get(key)) |c| return c;
    if (key.dv_split != 2 and key.dv_split != 4 and key.dv_split != 8) return error.TurboNaxBadShape;
    if (key.nsg != 4 and key.nsg != 8) return error.TurboNaxBadShape;
    if (key.gqa_pair and (key.dv_split != 8 or key.nsg != 4 or key.hk < 1 or key.hv != 2 * key.hk)) return error.TurboNaxBadShape;
    const c = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    const y_sh = [_]c_int{ key.batch, key.seq_len, key.hv, 128 };
    const st_sh = [_]c_int{ key.batch, key.hv, 128, 128 };
    const tg_threads: c_int = key.nsg * 32;
    const grid_x: c_int = if (key.gqa_pair) key.hk * key.dv_split * tg_threads else key.dv_split * key.hv * tg_threads;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &y_sh, 4, key.out_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &st_sh, 4, key.st_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, grid_x, key.batch, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg_threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "StT", key.st_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OutT", key.out_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HK", key.hk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HV", key.hv));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "DV_SPLIT", key.dv_split));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "SERIAL_NSG", key.nsg));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "SEG_G", 8));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "S_OUT_T", if (@rem(key.seq_len, 64) == 0) @as(c_int, 0) else 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "QK_CHUNK", if (key.qk_chunk) 1 else 0));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HAS_SSM_INIT", if (key.has_ssm_init) 1 else 0));
    try g_state_out_cfgs.put(std.heap.c_allocator, key, c);
    return c;
}

fn getPar2aConfig(key: Par2aCfgKey) !mlx.mlx_fast_metal_kernel_config {
    _ = std.c.pthread_mutex_lock(&g_chunk_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_chunk_mu);
    if (g_par2a_cfgs.get(key)) |c| return c;
    const c = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    const hb1_sh = [_]c_int{ key.batch, key.hv, 128, 128 };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &hb1_sh, 4, key.seg_dt));
    if (key.seg_g != 2) {
        const seg_sh = [_]c_int{ key.batch, key.hv, key.seg_g - 1, 128, 128 };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &seg_sh, 5, key.seg_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &seg_sh, 5, key.seg_dt));
    }
    const dv_split = key.dv_split;
    const tg_threads: c_int = if (dv_split == 2 or dv_split == 16) 256 else 128;
    const grid_tgs: c_int = if (key.seg_g == 2)
        (if (dv_split == 16) key.hv * 2 else if (dv_split == 8) key.hv * 4 else key.hv * dv_split)
    else if (dv_split == 16)
        (key.hv * 2 + (key.seg_g - 1) * key.hv * 4)
    else if (dv_split == 8)
        (key.hv * 4 + (key.seg_g - 1) * key.hv * 8)
    else
        ((2 * key.seg_g - 1) * key.hv * dv_split);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, grid_tgs * tg_threads, key.batch, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg_threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "StT", key.st_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "SegT", key.seg_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HK", key.hk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HV", key.hv));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "DV_SPLIT", dv_split));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "SEG_G", key.seg_g));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "QK_CHUNK", if (key.qk_chunk) 1 else 0));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HAS_SSM_INIT", if (key.has_ssm_init) 1 else 0));
    try g_par2a_cfgs.put(std.heap.c_allocator, key, c);
    return c;
}

fn getPar2bConfig(key: Par2bCfgKey) !mlx.mlx_fast_metal_kernel_config {
    _ = std.c.pthread_mutex_lock(&g_chunk_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_chunk_mu);
    if (g_par2b_cfgs.get(key)) |c| return c;
    if (key.dv_split != 4 and key.dv_split != 8) return error.TurboNaxBadShape;
    const c = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    const hb_sh = [_]c_int{ key.batch, key.hv, key.seg_g - 2, 128, 128 };
    const st_sh = [_]c_int{ key.batch, key.hv, 128, 128 };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &hb_sh, 5, key.seg_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &st_sh, 4, key.st_dt));
    const tg_threads: c_int = if (key.dv_split == 4) 256 else 128;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, key.hv * key.dv_split * tg_threads, key.batch, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg_threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "StT", key.st_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "SegT", key.seg_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HV", key.hv));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "DV_SPLIT", key.dv_split));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "SEG_G", key.seg_g));
    try g_par2b_cfgs.put(std.heap.c_allocator, key, c);
    return c;
}

fn getPar2bTreeStepConfig(
    map: *std.AutoHashMapUnmanaged(Par2bTreeCfgKey, mlx.mlx_fast_metal_kernel_config),
    key: Par2bTreeCfgKey,
    step: u8,
) !mlx.mlx_fast_metal_kernel_config {
    _ = std.c.pthread_mutex_lock(&g_chunk_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_chunk_mu);
    if (map.get(key)) |cfg_c| return cfg_c;
    if (key.dv_split != 4 and key.dv_split != 8) return error.TurboNaxBadShape;
    const cfg_c = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg_c);
    const tg_threads: c_int = if (key.dv_split == 4) 256 else 128;
    const sh7 = [_]c_int{ key.batch, key.hv, 7, 128, 128 };
    const sh6 = [_]c_int{ key.batch, key.hv, 6, 128, 128 };
    const sh49 = [_]c_int{ key.batch, key.hv, 49, 128, 128 };
    const st_sh = [_]c_int{ key.batch, key.hv, 128, 128 };
    const grid_tgs: c_int = switch (step) {
        1 => 15 * key.hv * key.dv_split,
        2 => key.hv * key.dv_split,
        else => 7 * key.hv * key.dv_split,
    };
    switch (step) {
        1 => {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg_c, &sh7, 5, key.seg_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg_c, &sh7, 5, key.seg_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg_c, &sh7, 5, key.seg_dt));
        },
        2 => {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg_c, &sh6, 5, key.seg_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg_c, &st_sh, 4, key.st_dt));
        },
        else => {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg_c, &sh49, 5, key.seg_dt));
        },
    }
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg_c, grid_tgs * tg_threads, key.batch, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg_c, tg_threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg_c, "StT", key.st_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg_c, "SegT", key.seg_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_c, "HV", key.hv));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg_c, "DV_SPLIT", key.dv_split));
    try map.put(std.heap.c_allocator, key, cfg_c);
    return cfg_c;
}

fn getPar2cConfig(key: Par2cCfgKey, tree_2b: bool) !mlx.mlx_fast_metal_kernel_config {
    _ = std.c.pthread_mutex_lock(&g_chunk_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_chunk_mu);
    const map = if (tree_2b) &g_par2c_tree_cfgs else &g_par2c_cfgs;
    if (map.get(key)) |c| return c;
    const c = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    const y_sh = [_]c_int{ key.batch, key.seq_len, key.hv, 128 };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &y_sh, 4, key.out_dt));
    if (key.seg_g == 2) {
        const st_sh = [_]c_int{ key.batch, key.hv, 128, 128 };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &st_sh, 4, key.st_dt));
    }
    const dv_split = key.dv_split;
    if (key.gqa_pair and (key.seg_g != 2 or dv_split != 8 or key.hk < 1 or key.hv != 2 * key.hk)) return error.TurboNaxBadShape;
    const tg_threads: c_int = if (dv_split == 2) 256 else 128;
    const grid_x: c_int = if (key.gqa_pair) key.seg_g * key.hk * dv_split * tg_threads else key.seg_g * key.hv * dv_split * tg_threads;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, grid_x, key.batch, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg_threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "StT", key.st_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OutT", key.out_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HK", key.hk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HV", key.hv));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "DV_SPLIT", dv_split));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "SERIAL_NSG", if (dv_split == 2) 8 else 4));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "SEG_G", key.seg_g));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "S_OUT_T", if (@rem(key.seq_len, 64) == 0) @as(c_int, 0) else 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "QK_CHUNK", if (key.qk_chunk) 1 else 0));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HAS_SSM_INIT", if (key.has_ssm_init) 1 else 0));
    try map.put(std.heap.c_allocator, key, c);
    return c;
}

fn getNgqConfig(
    map: *std.AutoHashMapUnmanaged(NgqCfgKey, mlx.mlx_fast_metal_kernel_config),
    key: NgqCfgKey,
    is_par: bool,
) !mlx.mlx_fast_metal_kernel_config {
    if (key.batch != 1) return error.TurboNaxBadShape;
    _ = std.c.pthread_mutex_lock(&g_chunk_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_chunk_mu);
    if (map.get(key)) |c| return c;
    const c = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    const n_blk = @divExact(key.hv, 2);
    const q_sh = [_]c_int{ key.seq_len, key.hv * 128 };
    const s_sh = [_]c_int{ n_blk, key.seq_len };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &q_sh, 2, .int8));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &s_sh, 2, .float32));
    if (!is_par or key.seg_g == 2) {
        const st_sh = [_]c_int{ key.batch, key.hv, 128, 128 };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &st_sh, 4, key.st_dt));
    }
    const grid_x = if (is_par) key.seg_g * n_blk * 512 else n_blk * 512;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, grid_x, key.batch, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 512, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "StT", key.st_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "ZT", key.z_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "NT", key.nw_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HK", key.hk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HV", key.hv));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "SEG_G", key.seg_g));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "Z_OFF", key.z_off));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "Z_STRIDE", key.z_stride));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "EPS_BITS", @bitCast(key.eps_bits)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "S_OUT_T", if (@rem(key.seq_len, 64) == 0) @as(c_int, 0) else 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "QK_CHUNK", if (key.qk_chunk) 1 else 0));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HAS_SSM_INIT", if (key.has_ssm_init) 1 else 0));
    try map.put(std.heap.c_allocator, key, c);
    return c;
}

fn isValidFloatDt(dt: mlx.mlx_dtype) bool {
    return dt == .bfloat16 or dt == .float16 or dt == .float32;
}

fn resolveSerialNsg(dv_split: c_int) c_int {
    if (dv_split == 2) return 8;
    if (dv_split == 4) {
        if (std.c.getenv("TNX_GDN_SERIAL_NSG")) |raw| {
            const val = std.fmt.parseInt(c_int, std.mem.span(raw), 10) catch 4;
            if (val == 4 or val == 8) return val;
        }
    }
    return 4;
}

fn resolveWyDvSplit() c_int {
    if (std.c.getenv("TNX_GDN_SERIAL_DV")) |raw| {
        const val = std.fmt.parseInt(c_int, std.mem.span(raw), 10) catch 4;
        if (val == 2 or val == 4 or val == 8) return val;
    }
    if (std.c.getenv("TNX_GDN_WY_DV_SPLIT")) |raw| {
        const val = std.fmt.parseInt(c_int, std.mem.span(raw), 10) catch 4;
        if (val == 2 or val == 4 or val == 8) return val;
    }
    return if (sdk.system.gpuCoreCount() >= 40) 8 else 4;
}

fn resolveParDvSplit(seg_g: c_int) c_int {
    if (std.c.getenv("TNX_GDN_PAR2A_DV")) |raw| {
        const val = std.fmt.parseInt(c_int, std.mem.span(raw), 10) catch 4;
        if (val == 2 or val == 4 or val == 8 or val == 16) return val;
    }
    if (std.c.getenv("TNX_GDN_PAR_DV")) |raw| {
        const val = std.fmt.parseInt(c_int, std.mem.span(raw), 10) catch 4;
        if (val == 2 or val == 4 or val == 8 or val == 16) return val;
    }
    if (wyFastOrVariantEnabled() and seg_g >= 8 and sdk.system.gpuCoreCount() >= 40) return 16;
    return if (seg_g == 4 and sdk.system.gpuCoreCount() >= 40) 8 else 4;
}

fn resolvePar2bDvSplit() c_int {
    if (std.c.getenv("TNX_GDN_PAR2B_DV")) |raw| {
        const val = std.fmt.parseInt(c_int, std.mem.span(raw), 10) catch 4;
        if (val == 4 or val == 8) return val;
    }
    return 4;
}

fn resolvePar2cDvSplit(seg_g: c_int) c_int {
    if (std.c.getenv("TNX_GDN_PAR2C_DV")) |raw| {
        const val = std.fmt.parseInt(c_int, std.mem.span(raw), 10) catch 4;
        if (val == 2 or val == 4 or val == 8) return val;
    }
    if (std.c.getenv("TNX_GDN_PAR_DV")) |raw| {
        const val = std.fmt.parseInt(c_int, std.mem.span(raw), 10) catch 4;
        if (val == 2 or val == 4 or val == 8) return val;
    }
    if (wyFastOrVariantEnabled() and seg_g >= 8 and sdk.system.gpuCoreCount() >= 40) return 2;
    return if (seg_g == 4 and sdk.system.gpuCoreCount() >= 40) 8 else 4;
}

fn resolvePar2bTreeEnabled(seg_g: c_int) bool {
    if (seg_g != 64) return false;
    if (std.c.getenv("TNX_GDN_PAR2B_TREE")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return true;
    }
    return sdk.system.gpuCoreCount() >= 40;
}

fn resolveParSegDtype() mlx.mlx_dtype {
    if (std.c.getenv("TNX_GDN_PAR_ST_DT")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "f16") or std.mem.eql(u8, s, "float16")) return .float16;
        if (std.mem.eql(u8, s, "f32") or std.mem.eql(u8, s, "float32")) return .float32;
        if (std.mem.eql(u8, s, "bf16") or std.mem.eql(u8, s, "bfloat16")) return .bfloat16;
    }
    if (std.c.getenv("TNX_GDN_PAR_ST_BF16")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return .float32;
    }
    return .bfloat16;
}

fn resolveParSegGForMode(n_chunks: c_int, seg_override: ?c_int, par_any: bool) c_int {
    if (seg_override) |sv| {
        if (par_any) {
            if (sv == 64 and n_chunks >= 64) return 64;
            if (sv == 32 and n_chunks >= 32) return 32;
            if (sv == 16 and n_chunks >= 16) return 16;
            if (sv == 4 and n_chunks >= 4) return 4;
            if (sv == 2 and n_chunks >= 2) return 2;
            if (sv == 8 and n_chunks >= 8) return 8;
        } else {
            if (sv == 64 and n_chunks >= 128 and @rem(n_chunks, 64) == 0) return 64;
            if (sv == 32 and n_chunks >= 128 and @rem(n_chunks, 32) == 0) return 32;
            if (sv == 16 and n_chunks >= 64 and @rem(n_chunks, 16) == 0) return 16;
            if (sv == 4 and n_chunks >= 16 and @rem(n_chunks, 4) == 0) return 4;
            if (sv == 2 and n_chunks >= 2 and @rem(n_chunks, 2) == 0) return 2;
            if (sv == 8) return 8;
        }
    }
    if (std.c.getenv("TNX_GDN_PAR")) |raw| {
        const val = std.fmt.parseInt(c_int, std.mem.span(raw), 10) catch 0;
        if (par_any) {
            if (val == 64 and n_chunks >= 128) return 64;
            if (val == 32 and n_chunks >= 64) return 32;
            if (val == 16 and n_chunks >= 32) return 16;
            if (val == 8 and n_chunks >= 16) return 8;
            if (val == 4 and n_chunks >= 4) return 4;
            if (val == 2 and n_chunks >= 2) return 2;
        } else {
            if (val == 64 and n_chunks >= 128 and @rem(n_chunks, 64) == 0) return 64;
            if (val == 32 and n_chunks >= 128 and @rem(n_chunks, 32) == 0) return 32;
            if (val == 16 and n_chunks >= 64 and @rem(n_chunks, 16) == 0) return 16;
            if (val == 4 and n_chunks >= 16 and @rem(n_chunks, 4) == 0) return 4;
            if (val == 2 and n_chunks >= 2 and @rem(n_chunks, 2) == 0) return 2;
            if (val == 8 or val == 16 or val == 32 or val == 64) return 8;
        }
    }
    if (std.c.getenv("TNX_GDN_PAR_G")) |raw| {
        const val = std.fmt.parseInt(c_int, std.mem.span(raw), 10) catch 8;
        if (par_any) {
            if (val == 64 and n_chunks >= 128) return 64;
            if (val == 32 and n_chunks >= 64) return 32;
            if (val == 16 and n_chunks >= 32) return 16;
            if (val == 8 and n_chunks >= 16) return 8;
            if (val == 4 and n_chunks >= 4) return 4;
            if (val == 2 and n_chunks >= 2) return 2;
        } else {
            if (val == 64 and n_chunks >= 128 and @rem(n_chunks, 64) == 0) return 64;
            if (val == 32 and n_chunks >= 128 and @rem(n_chunks, 32) == 0) return 32;
            if (val == 16 and n_chunks >= 64 and @rem(n_chunks, 16) == 0) return 16;
            if (val == 4 and n_chunks >= 16 and @rem(n_chunks, 4) == 0) return 4;
            if (val == 2 and n_chunks >= 2 and @rem(n_chunks, 2) == 0) return 2;
            if (val == 8) return 8;
        }
    }
    if (sdk.system.gpuCoreCount() >= 40) {
        if (wyFastOrVariantEnabled() and n_chunks >= 64 and (par_any or @rem(n_chunks, 16) == 0)) return 16;
        if (n_chunks >= 128 and (par_any or @rem(n_chunks, 64) == 0)) return 64;
        if (n_chunks >= 128 and (par_any or @rem(n_chunks, 32) == 0)) return 32;
        if (n_chunks >= 64 and (par_any or @rem(n_chunks, 16) == 0)) return 16;
    }
    return 8;
}

fn resolveParSegGFor(n_chunks: c_int, seg_override: ?c_int) c_int {
    return resolveParSegGForMode(n_chunks, seg_override, parAnyEnabled());
}

fn resolveWyParEnabled(n_chunks: c_int) bool {
    if (wyHSplit2Mode() != 0) return false;
    const par_any = parAnyEnabled();
    if (n_chunks < 2) return false;
    if (std.c.getenv("TNX_GDN_PAR")) |raw| {
        const val = std.fmt.parseInt(c_int, std.mem.span(raw), 10) catch 0;
        if (val == 0) return false;
        if (val == 1) {
            const seg_g = resolveParSegGFor(n_chunks, null);
            if (seg_g == 2) return par_any or @rem(n_chunks, 2) == 0;
            if (seg_g == 4) return (par_any and n_chunks >= 4) or (n_chunks >= 16 and @rem(n_chunks, 4) == 0);
            return n_chunks >= seg_g and (par_any or (n_chunks >= 32 and @rem(n_chunks, seg_g) == 0));
        }
        if (val == 2) return par_any or @rem(n_chunks, 2) == 0;
        if (par_any) {
            if (val == 4) return n_chunks >= 4;
            if (val == 8) return n_chunks >= 16;
            if (val == 16) return n_chunks >= 32;
            if (val == 32) return n_chunks >= 64;
            if (val == 64) return n_chunks >= 128;
            return false;
        }
        if (n_chunks < 16 or @rem(n_chunks, 4) != 0) return false;
        if (val == 4) return true;
        if (val == 8 or val == 16 or val == 32 or val == 64) {
            return n_chunks >= 32 and @rem(n_chunks, 8) == 0;
        }
        return false;
    }
    if (std.c.getenv("TNX_GDN_PAR_G")) |raw| {
        const val = std.fmt.parseInt(c_int, std.mem.span(raw), 10) catch 0;
        const wy_par_ok = blk_wp: {
            if (std.c.getenv("TNX_GDN_WY_PAR")) |wraw| {
                const ws = std.mem.span(wraw);
                if (std.mem.eql(u8, ws, "0") or std.mem.eql(u8, ws, "false")) break :blk_wp false;
            }
            break :blk_wp true;
        };
        if (!wy_par_ok) return false;
        if (val == 2 and (par_any or @rem(n_chunks, 2) == 0)) return true;
        if (val == 4 and ((par_any and n_chunks >= 4) or (n_chunks >= 16 and @rem(n_chunks, 4) == 0))) return true;
        if (par_any) {
            if (val == 8) return n_chunks >= 16;
            if (val == 16) return n_chunks >= 32;
            if (val == 32) return n_chunks >= 64;
            if (val == 64) return n_chunks >= 128;
        }
    }
    if (n_chunks < 32 or (!par_any and @rem(n_chunks, 8) != 0)) return false;
    if (std.c.getenv("TNX_GDN_WY_PAR")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return true;
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
    }
    return sdk.system.gpuCoreCount() >= 40;
}

pub fn fuseNgqEnabled() bool {
    if (std.c.getenv("TNX_GDN_FUSE_NGQ")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return true;
    }
    return fuseNgqV2Enabled();
}

pub const WyPreworkArgs = struct {
    qkv: mlx.mlx_array, // [B, S, qkv_stride] bf16/f16
    qkv_off: c_int,
    qkv_stride: c_int,
    a: mlx.mlx_array, // [B, S, a_stride] bf16/f16
    a_off: c_int,
    a_stride: c_int,
    b: mlx.mlx_array, // [B, S, b_stride] bf16/f16
    b_off: c_int,
    b_stride: c_int,
    A_log: mlx.mlx_array, // [hv] f32/bf16/f16
    dt_bias: mlx.mlx_array, // [hv] bf16/f16
    conv_state: mlx.mlx_array, // [B, 3, conv_dim] bf16/f16
    conv_w: mlx.mlx_array, // [conv_dim, 4, 1] bf16/f16
    q_scale: mlx.mlx_array, // 0-dim bf16/f16
    k_scale: mlx.mlx_array, // 0-dim bf16/f16
    qk_eps: f32 = 1e-6,
    ssm_in: mlx.mlx_array, // [B, hv, 128, 128]
    hk: c_int,
    hv: c_int,
    out_dtype: mlx.mlx_dtype,
    has_conv_init: bool = true,
    has_ssm_init: bool = true,
};

pub const WyPreworkOut = struct {
    y: mlx.mlx_array, // [B, S, hv, 128] out_dtype
    ssm_state: mlx.mlx_array, // [B, hv, 128, 128] ssm_in dtype
    conv_state: mlx.mlx_array, // [B, 3, conv_dim] qkv dtype

    pub fn deinit(self: *WyPreworkOut) void {
        if (self.y.ctx != null) _ = mlx.mlx_array_free(self.y);
        if (self.ssm_state.ctx != null) _ = mlx.mlx_array_free(self.ssm_state);
        if (self.conv_state.ctx != null) _ = mlx.mlx_array_free(self.conv_state);
        self.* = .{ .y = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .conv_state = .{ .ctx = null } };
    }
};

pub const WyPreworkQuantOut = struct {
    y_q: mlx.mlx_array, // [S, hv * 128] int8
    y_s: mlx.mlx_array, // [hv / 2, S] float32
    ssm_state: mlx.mlx_array, // [B, hv, 128, 128] ssm_in dtype
    conv_state: mlx.mlx_array, // [B, 3, conv_dim] qkv dtype

    pub fn deinit(self: *WyPreworkQuantOut) void {
        if (self.y_q.ctx != null) _ = mlx.mlx_array_free(self.y_q);
        if (self.y_s.ctx != null) _ = mlx.mlx_array_free(self.y_s);
        if (self.ssm_state.ctx != null) _ = mlx.mlx_array_free(self.ssm_state);
        if (self.conv_state.ctx != null) _ = mlx.mlx_array_free(self.conv_state);
        self.* = .{
            .y_q = .{ .ctx = null },
            .y_s = .{ .ctx = null },
            .ssm_state = .{ .ctx = null },
            .conv_state = .{ .ctx = null },
        };
    }
};

const PrepPreworkOutputs = struct {
    prep: PrepOutputs,
    q_bf: mlx.mlx_array,
    k_bf: mlx.mlx_array,
    conv_state: mlx.mlx_array,
    qk_chunk: bool = false,

    fn deinit(self: *PrepPreworkOutputs) void {
        self.prep.deinit();
        if (self.q_bf.ctx != null) _ = mlx.mlx_array_free(self.q_bf);
        if (self.k_bf.ctx != null) _ = mlx.mlx_array_free(self.k_bf);
        if (self.conv_state.ctx != null) _ = mlx.mlx_array_free(self.conv_state);
        self.* = .{
            .prep = .{ .w = .{ .ctx = null }, .u = .{ .ctx = null }, .a = .{ .ctx = null }, .g_cum = .{ .ctx = null } },
            .q_bf = .{ .ctx = null },
            .k_bf = .{ .ctx = null },
            .conv_state = .{ .ctx = null },
            .qk_chunk = false,
        };
    }
};

fn dispatchPrepPreworkFusedModeOpt(
    args: WyPreworkArgs,
    batch: c_int,
    seq_len: c_int,
    in_dt: mlx.mlx_dtype,
    fast: bool,
    v3: bool,
    v4: bool,
    v5: bool,
    v6: bool,
    step2_nax: bool,
    p1_smem_qk: bool,
    st: mlx.mlx_stream,
) !PrepPreworkOutputs {
    const kern = try getPrepPreworkKernelModeOpt(fast or v5 or v6, v3, v4, v5, v6, p1_smem_qk, wyP1F32Enabled());
    const qk_chunk = v4 or (v6 and qkChunkEnabled());
    const cfg = try getPrepPreworkConfig(.{
        .batch = batch,
        .seq_len = seq_len,
        .hk = args.hk,
        .hv = args.hv,
        .qkv_stride = args.qkv_stride,
        .qkv_off = args.qkv_off,
        .a_stride = args.a_stride,
        .a_off = args.a_off,
        .b_stride = args.b_stride,
        .b_off = args.b_off,
        .eps_bits = @bitCast(args.qk_eps),
        .in_dt = in_dt,
        .qk_chunk = qk_chunk,
        .has_conv_init = args.has_conv_init,
        .wy_step2_nax = step2_nax,
    });
    const ins = [_]mlx.mlx_array{ args.qkv, args.conv_state, args.conv_w, args.a, args.b, args.A_log, args.dt_bias, args.q_scale, args.k_scale };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));

    var out: PrepPreworkOutputs = .{
        .prep = .{
            .w = mlx.mlx_array_new(),
            .u = mlx.mlx_array_new(),
            .a = mlx.mlx_array_new(),
            .g_cum = mlx.mlx_array_new(),
        },
        .q_bf = mlx.mlx_array_new(),
        .k_bf = mlx.mlx_array_new(),
        .conv_state = mlx.mlx_array_new(),
        .qk_chunk = qk_chunk,
    };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.prep.w, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.prep.u, ov, 1));
    try mlx.check(mlx.mlx_vector_array_get(&out.prep.a, ov, 2));
    try mlx.check(mlx.mlx_vector_array_get(&out.prep.g_cum, ov, 3));
    try mlx.check(mlx.mlx_vector_array_get(&out.q_bf, ov, 4));
    try mlx.check(mlx.mlx_vector_array_get(&out.k_bf, ov, 5));
    try mlx.check(mlx.mlx_vector_array_get(&out.conv_state, ov, 6));
    return out;
}

fn dispatchPrepPreworkFusedMode(
    args: WyPreworkArgs,
    batch: c_int,
    seq_len: c_int,
    in_dt: mlx.mlx_dtype,
    fast: bool,
    v3: bool,
    v4: bool,
    v5: bool,
    v6: bool,
    step2_nax: bool,
    st: mlx.mlx_stream,
) !PrepPreworkOutputs {
    return dispatchPrepPreworkFusedModeOpt(args, batch, seq_len, in_dt, fast, v3, v4, v5, v6, step2_nax, wyP1SmemQkEnabled(), st);
}

fn dispatchPrepPreworkFused(
    args: WyPreworkArgs,
    batch: c_int,
    seq_len: c_int,
    in_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !PrepPreworkOutputs {
    const v5 = wyV5Enabled();
    const v6 = wyV6Enabled();
    return dispatchPrepPreworkFusedMode(args, batch, seq_len, in_dt, wyFastEnabled() or v5 or v6, wyV3Enabled(), wyV4Enabled(), v5, v6, wyStep2NaxEnabled(), st);
}

const PrepOutputs = struct {
    w: mlx.mlx_array,
    u: mlx.mlx_array,
    a: mlx.mlx_array,
    g_cum: mlx.mlx_array,

    fn deinit(self: *PrepOutputs) void {
        if (self.w.ctx != null) _ = mlx.mlx_array_free(self.w);
        if (self.u.ctx != null) _ = mlx.mlx_array_free(self.u);
        if (self.a.ctx != null) _ = mlx.mlx_array_free(self.a);
        if (self.g_cum.ctx != null) _ = mlx.mlx_array_free(self.g_cum);
        self.* = .{
            .w = .{ .ctx = null },
            .u = .{ .ctx = null },
            .a = .{ .ctx = null },
            .g_cum = .{ .ctx = null },
        };
    }
};

fn dispatchPrepFusedMode(
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    g: mlx.mlx_array,
    beta: mlx.mlx_array,
    batch: c_int,
    seq_len: c_int,
    hk: c_int,
    hv: c_int,
    in_dt: mlx.mlx_dtype,
    g_dt: mlx.mlx_dtype,
    beta_dt: mlx.mlx_dtype,
    fast: bool,
    v3: bool,
    v5: bool,
    v6: bool,
    step2_nax: bool,
    st: mlx.mlx_stream,
) !PrepOutputs {
    const prep_kern = try getPrepKernelMode(fast or v5 or v6, v3, v5, v6);
    const prep_cfg = try getPrepConfig(.{
        .batch = batch,
        .seq_len = seq_len,
        .hk = hk,
        .hv = hv,
        .in_dt = in_dt,
        .g_dt = g_dt,
        .beta_dt = beta_dt,
        .wy_step2_nax = step2_nax,
    });
    const prep_ins = [_]mlx.mlx_array{ q, k, v, g, beta };
    const prep_iv = mlx.mlx_vector_array_new_data(&prep_ins, prep_ins.len);
    defer _ = mlx.mlx_vector_array_free(prep_iv);
    var prep_ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(prep_ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&prep_ov, prep_kern, prep_iv, prep_cfg, st));

    var out: PrepOutputs = .{
        .w = mlx.mlx_array_new(),
        .u = mlx.mlx_array_new(),
        .a = mlx.mlx_array_new(),
        .g_cum = mlx.mlx_array_new(),
    };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.w, prep_ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.u, prep_ov, 1));
    try mlx.check(mlx.mlx_vector_array_get(&out.a, prep_ov, 2));
    try mlx.check(mlx.mlx_vector_array_get(&out.g_cum, prep_ov, 3));
    return out;
}

fn dispatchPrepFused(
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    g: mlx.mlx_array,
    beta: mlx.mlx_array,
    batch: c_int,
    seq_len: c_int,
    hk: c_int,
    hv: c_int,
    in_dt: mlx.mlx_dtype,
    g_dt: mlx.mlx_dtype,
    beta_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !PrepOutputs {
    const v5 = wyV5Enabled();
    const v6 = wyV6Enabled();
    return dispatchPrepFusedMode(q, k, v, g, beta, batch, seq_len, hk, hv, in_dt, g_dt, beta_dt, wyFastEnabled() or v5 or v6, wyV3Enabled(), v5, v6, wyStep2NaxEnabled(), st);
}

fn dispatchStateOutSerialModeOptSplit(
    q_bf: mlx.mlx_array,
    k_bf: mlx.mlx_array,
    prep: PrepOutputs,
    ssm_in: mlx.mlx_array,
    batch: c_int,
    seq_len: c_int,
    hk: c_int,
    hv: c_int,
    dv_split: c_int,
    nsg: c_int,
    qk_chunk: bool,
    has_ssm_init: bool,
    st_dt: mlx.mlx_dtype,
    out_dtype: mlx.mlx_dtype,
    fast: bool,
    v3: bool,
    v4: bool,
    v5: bool,
    v6: bool,
    gqa_pair: bool,
    dv8_smem: bool,
    p2_reg_u: bool,
    h_split2: c_int,
    st: mlx.mlx_stream,
) !GdnChunkOut {
    const kern = try getStateOutKernelModeOptSplit(fast or v5 or v6, v3, v4, v5, v6, gqa_pair, dv8_smem, p2_reg_u, h_split2);
    const cfg = try getStateOutConfig(.{
        .batch = batch,
        .seq_len = seq_len,
        .hk = hk,
        .hv = hv,
        .dv_split = dv_split,
        .nsg = nsg,
        .qk_chunk = qk_chunk,
        .has_ssm_init = has_ssm_init,
        .gqa_pair = gqa_pair,
        .st_dt = st_dt,
        .out_dt = out_dtype,
    });
    const s_out_p = mlx.mlx_array_new_int(seq_len);
    defer _ = mlx.mlx_array_free(s_out_p);
    const ins = [_]mlx.mlx_array{ q_bf, k_bf, prep.w, prep.u, prep.a, prep.g_cum, ssm_in, s_out_p };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));

    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    var state_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(state_out);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&state_out, ov, 1));
    return .{ .y = y, .ssm_state = state_out };
}

fn dispatchStateOutSerialModeOpt(
    q_bf: mlx.mlx_array,
    k_bf: mlx.mlx_array,
    prep: PrepOutputs,
    ssm_in: mlx.mlx_array,
    batch: c_int,
    seq_len: c_int,
    hk: c_int,
    hv: c_int,
    dv_split: c_int,
    nsg: c_int,
    qk_chunk: bool,
    has_ssm_init: bool,
    st_dt: mlx.mlx_dtype,
    out_dtype: mlx.mlx_dtype,
    fast: bool,
    v3: bool,
    v4: bool,
    v5: bool,
    v6: bool,
    gqa_pair: bool,
    dv8_smem: bool,
    p2_reg_u: bool,
    st: mlx.mlx_stream,
) !GdnChunkOut {
    return dispatchStateOutSerialModeOptSplit(
        q_bf,
        k_bf,
        prep,
        ssm_in,
        batch,
        seq_len,
        hk,
        hv,
        dv_split,
        nsg,
        qk_chunk,
        has_ssm_init,
        st_dt,
        out_dtype,
        fast,
        v3,
        v4,
        v5,
        v6,
        gqa_pair,
        dv8_smem,
        p2_reg_u,
        wyHSplit2Mode(),
        st,
    );
}

fn dispatchStateOutSerialMode(
    q_bf: mlx.mlx_array,
    k_bf: mlx.mlx_array,
    prep: PrepOutputs,
    ssm_in: mlx.mlx_array,
    batch: c_int,
    seq_len: c_int,
    hk: c_int,
    hv: c_int,
    dv_split: c_int,
    nsg: c_int,
    qk_chunk: bool,
    has_ssm_init: bool,
    st_dt: mlx.mlx_dtype,
    out_dtype: mlx.mlx_dtype,
    fast: bool,
    v3: bool,
    v4: bool,
    v5: bool,
    v6: bool,
    st: mlx.mlx_stream,
) !GdnChunkOut {
    const gqa_pair = wyGqaPairEnabled() and v6 and dv_split == 8 and nsg == 4 and hk > 0 and hv == 2 * hk;
    const p2_reg_u = !gqa_pair and v6 and dv_split == 8 and nsg == 4 and wyP2RegUEnabled();
    const dv8_smem = !gqa_pair and !p2_reg_u and v6 and dv_split == 8 and nsg == 4 and wyDv8SmemEnabled();
    return dispatchStateOutSerialModeOpt(q_bf, k_bf, prep, ssm_in, batch, seq_len, hk, hv, dv_split, nsg, qk_chunk, has_ssm_init, st_dt, out_dtype, fast, v3, v4, v5, v6, gqa_pair, dv8_smem, p2_reg_u, st);
}

fn dispatchStateOutSerial(
    q_bf: mlx.mlx_array,
    k_bf: mlx.mlx_array,
    prep: PrepOutputs,
    ssm_in: mlx.mlx_array,
    batch: c_int,
    seq_len: c_int,
    hk: c_int,
    hv: c_int,
    dv_split: c_int,
    st_dt: mlx.mlx_dtype,
    out_dtype: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !GdnChunkOut {
    const v4 = wyV4Enabled();
    const v5 = wyV5Enabled();
    const v6 = wyV6Enabled();
    return dispatchStateOutSerialMode(q_bf, k_bf, prep, ssm_in, batch, seq_len, hk, hv, dv_split, resolveSerialNsg(dv_split), false, true, st_dt, out_dtype, wyFastEnabled() or v4 or v5 or v6, wyV3Enabled(), v4, v5, v6, st);
}

const Par2aOut = struct {
    h_b1: mlx.mlx_array,
    b_seg: mlx.mlx_array = .{ .ctx = null },
    m_seg: mlx.mlx_array = .{ .ctx = null },

    fn deinit(self: *Par2aOut) void {
        if (self.h_b1.ctx != null) _ = mlx.mlx_array_free(self.h_b1);
        if (self.b_seg.ctx != null) _ = mlx.mlx_array_free(self.b_seg);
        if (self.m_seg.ctx != null) _ = mlx.mlx_array_free(self.m_seg);
        self.* = .{ .h_b1 = .{ .ctx = null }, .b_seg = .{ .ctx = null }, .m_seg = .{ .ctx = null } };
    }
};

fn dispatchParPass2aDvSegMode(
    prep: PrepOutputs,
    k_bf: mlx.mlx_array,
    ssm_in: mlx.mlx_array,
    batch: c_int,
    n_chunks: c_int,
    hk: c_int,
    hv: c_int,
    seg_g: c_int,
    dv_split_override: ?c_int,
    qk_chunk: bool,
    has_ssm_init: bool,
    st_dt: mlx.mlx_dtype,
    v5: bool,
    seg_dt_override: ?mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !Par2aOut {
    const par_g2 = (seg_g == 2);
    const kern = try getParPass2aKernelMode(par_g2, v5);
    const seg_dt = if (par_g2) st_dt else (seg_dt_override orelse resolveParSegDtype());
    const cfg = try getPar2aConfig(.{
        .batch = batch,
        .n_chunks = n_chunks,
        .hk = hk,
        .hv = hv,
        .dv_split = dv_split_override orelse resolveParDvSplit(seg_g),
        .seg_g = seg_g,
        .qk_chunk = qk_chunk,
        .has_ssm_init = has_ssm_init,
        .st_dt = st_dt,
        .seg_dt = seg_dt,
    });
    const ins = [_]mlx.mlx_array{ prep.w, prep.u, prep.g_cum, k_bf, ssm_in };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));

    var out: Par2aOut = .{ .h_b1 = mlx.mlx_array_new() };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.h_b1, ov, 0));
    if (!par_g2) {
        out.b_seg = mlx.mlx_array_new();
        out.m_seg = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&out.b_seg, ov, 1));
        try mlx.check(mlx.mlx_vector_array_get(&out.m_seg, ov, 2));
    }
    return out;
}

fn dispatchParPass2aDvMode(
    prep: PrepOutputs,
    k_bf: mlx.mlx_array,
    ssm_in: mlx.mlx_array,
    batch: c_int,
    n_chunks: c_int,
    hk: c_int,
    hv: c_int,
    seg_g: c_int,
    dv_split_override: ?c_int,
    qk_chunk: bool,
    has_ssm_init: bool,
    st_dt: mlx.mlx_dtype,
    v5: bool,
    st: mlx.mlx_stream,
) !Par2aOut {
    return dispatchParPass2aDvSegMode(prep, k_bf, ssm_in, batch, n_chunks, hk, hv, seg_g, dv_split_override, qk_chunk, has_ssm_init, st_dt, v5, null, st);
}

fn dispatchParPass2aMode(
    prep: PrepOutputs,
    k_bf: mlx.mlx_array,
    ssm_in: mlx.mlx_array,
    batch: c_int,
    n_chunks: c_int,
    hk: c_int,
    hv: c_int,
    seg_g: c_int,
    qk_chunk: bool,
    has_ssm_init: bool,
    st_dt: mlx.mlx_dtype,
    v5: bool,
    st: mlx.mlx_stream,
) !Par2aOut {
    return dispatchParPass2aDvMode(prep, k_bf, ssm_in, batch, n_chunks, hk, hv, seg_g, null, qk_chunk, has_ssm_init, st_dt, v5, st);
}

fn dispatchParPass2a(
    prep: PrepOutputs,
    k_bf: mlx.mlx_array,
    ssm_in: mlx.mlx_array,
    batch: c_int,
    n_chunks: c_int,
    hk: c_int,
    hv: c_int,
    seg_g: c_int,
    st_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !Par2aOut {
    return dispatchParPass2aMode(prep, k_bf, ssm_in, batch, n_chunks, hk, hv, seg_g, false, true, st_dt, wyV5Enabled() or wyV6Enabled(), st);
}

const Par2bOut = struct {
    h_bounds: mlx.mlx_array,
    hb_blk: mlx.mlx_array = .{ .ctx = null },
    hb_sub: mlx.mlx_array = .{ .ctx = null },
    state_out: mlx.mlx_array,

    fn deinitBounds(self: *Par2bOut) void {
        if (self.h_bounds.ctx != null) _ = mlx.mlx_array_free(self.h_bounds);
        if (self.hb_blk.ctx != null) _ = mlx.mlx_array_free(self.hb_blk);
        if (self.hb_sub.ctx != null) _ = mlx.mlx_array_free(self.hb_sub);
        self.h_bounds = .{ .ctx = null };
        self.hb_blk = .{ .ctx = null };
        self.hb_sub = .{ .ctx = null };
    }
};

fn dispatchParPass2bSegMode(
    h_b1: mlx.mlx_array,
    b_seg: mlx.mlx_array,
    m_seg: mlx.mlx_array,
    batch: c_int,
    hv: c_int,
    seg_g: c_int,
    st_dt: mlx.mlx_dtype,
    seg_dt_override: ?mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !Par2bOut {
    const seg_dt = seg_dt_override orelse resolveParSegDtype();
    const dv_split = resolvePar2bDvSplit();
    if (resolvePar2bTreeEnabled(seg_g)) {
        const tree_key = Par2bTreeCfgKey{
            .batch = batch,
            .hv = hv,
            .dv_split = dv_split,
            .st_dt = st_dt,
            .seg_dt = seg_dt,
        };
        // Step 1: 15 * HV * DV_SPLIT TGs (7 steps)
        const k1 = try getParPass2b1Kernel();
        const c1 = try getPar2bTreeStepConfig(&g_par2b_1_cfgs, tree_key, 1);
        const ins1 = [_]mlx.mlx_array{ h_b1, b_seg, m_seg };
        const iv1 = mlx.mlx_vector_array_new_data(&ins1, ins1.len);
        defer _ = mlx.mlx_vector_array_free(iv1);
        var ov1 = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov1);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov1, k1, iv1, c1, st));

        var hb_0 = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(hb_0);
        var b_grp = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(b_grp);
        var m_grp = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(m_grp);
        try mlx.check(mlx.mlx_vector_array_get(&hb_0, ov1, 0));
        try mlx.check(mlx.mlx_vector_array_get(&b_grp, ov1, 1));
        try mlx.check(mlx.mlx_vector_array_get(&m_grp, ov1, 2));

        // Step 2: HV * DV_SPLIT TGs (7 steps)
        const k2 = try getParPass2b2Kernel();
        const c2 = try getPar2bTreeStepConfig(&g_par2b_2_cfgs, tree_key, 2);
        const ins2 = [_]mlx.mlx_array{ hb_0, b_grp, m_grp };
        const iv2 = mlx.mlx_vector_array_new_data(&ins2, ins2.len);
        defer _ = mlx.mlx_vector_array_free(iv2);
        var ov2 = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov2);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov2, k2, iv2, c2, st));

        var hb_blk = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(hb_blk);
        var state_out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(state_out);
        try mlx.check(mlx.mlx_vector_array_get(&hb_blk, ov2, 0));
        try mlx.check(mlx.mlx_vector_array_get(&state_out, ov2, 1));

        // Step 3: 7 * HV * DV_SPLIT TGs (7 steps)
        const k3 = try getParPass2b3Kernel();
        const c3 = try getPar2bTreeStepConfig(&g_par2b_3_cfgs, tree_key, 3);
        const ins3 = [_]mlx.mlx_array{ hb_0, hb_blk, b_seg, m_seg };
        const iv3 = mlx.mlx_vector_array_new_data(&ins3, ins3.len);
        defer _ = mlx.mlx_vector_array_free(iv3);
        var ov3 = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov3);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov3, k3, iv3, c3, st));

        var hb_sub = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(hb_sub);
        try mlx.check(mlx.mlx_vector_array_get(&hb_sub, ov3, 0));

        return .{ .h_bounds = hb_0, .hb_blk = hb_blk, .hb_sub = hb_sub, .state_out = state_out };
    }

    const kern = try getParPass2bKernel();
    const cfg = try getPar2bConfig(.{
        .batch = batch,
        .hv = hv,
        .dv_split = dv_split,
        .seg_g = seg_g,
        .st_dt = st_dt,
        .seg_dt = seg_dt,
    });
    const ins = [_]mlx.mlx_array{ h_b1, b_seg, m_seg };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));

    var h_bounds = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(h_bounds);
    var state_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(state_out);
    try mlx.check(mlx.mlx_vector_array_get(&h_bounds, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&state_out, ov, 1));
    return .{ .h_bounds = h_bounds, .state_out = state_out };
}

fn dispatchParPass2b(
    h_b1: mlx.mlx_array,
    b_seg: mlx.mlx_array,
    m_seg: mlx.mlx_array,
    batch: c_int,
    hv: c_int,
    seg_g: c_int,
    st_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !Par2bOut {
    return dispatchParPass2bSegMode(h_b1, b_seg, m_seg, batch, hv, seg_g, st_dt, null, st);
}

fn dispatchParPass2cMode(
    q_bf: mlx.mlx_array,
    k_bf: mlx.mlx_array,
    prep: PrepOutputs,
    ssm_in: mlx.mlx_array,
    h_b1: mlx.mlx_array,
    p2b: Par2bOut,
    batch: c_int,
    seq_len: c_int,
    hk: c_int,
    hv: c_int,
    seg_g: c_int,
    dv_split: c_int,
    qk_chunk: bool,
    has_ssm_init: bool,
    st_dt: mlx.mlx_dtype,
    out_dtype: mlx.mlx_dtype,
    fast: bool,
    v3: bool,
    v4: bool,
    v5: bool,
    v6: bool,
    st: mlx.mlx_stream,
) !GdnChunkOut {
    const par_g2 = (seg_g == 2);
    const tree_2b = !par_g2 and (p2b.hb_blk.ctx != null);
    const gqa_pair = wyGqaPairEnabled() and par_g2 and v6 and dv_split == 8 and hk > 0 and hv == 2 * hk;
    const p2_reg_u = !gqa_pair and v6 and dv_split == 8 and wyP2RegUEnabled();
    const dv8_smem = !gqa_pair and !p2_reg_u and v6 and dv_split == 8 and wyDv8SmemEnabled();
    const kern = try getParPass2cKernelModeOpt(tree_2b, par_g2, fast or v5 or v6, v3, v4, v5, v6, gqa_pair, dv8_smem, p2_reg_u);
    const cfg = try getPar2cConfig(.{
        .batch = batch,
        .seq_len = seq_len,
        .hk = hk,
        .hv = hv,
        .dv_split = dv_split,
        .seg_g = seg_g,
        .qk_chunk = qk_chunk,
        .has_ssm_init = has_ssm_init,
        .gqa_pair = gqa_pair,
        .st_dt = st_dt,
        .out_dt = out_dtype,
    }, tree_2b);
    const s_out_p = mlx.mlx_array_new_int(seq_len);
    defer _ = mlx.mlx_array_free(s_out_p);
    const ins_g2 = [_]mlx.mlx_array{ q_bf, k_bf, prep.w, prep.u, prep.a, prep.g_cum, ssm_in, h_b1, s_out_p };
    const ins_tree = [_]mlx.mlx_array{ q_bf, k_bf, prep.w, prep.u, prep.a, prep.g_cum, ssm_in, h_b1, p2b.h_bounds, p2b.hb_blk, p2b.hb_sub, s_out_p };
    const ins_flat = [_]mlx.mlx_array{ q_bf, k_bf, prep.w, prep.u, prep.a, prep.g_cum, ssm_in, h_b1, p2b.h_bounds, s_out_p };
    const iv = if (par_g2)
        mlx.mlx_vector_array_new_data(&ins_g2, ins_g2.len)
    else if (tree_2b)
        mlx.mlx_vector_array_new_data(&ins_tree, ins_tree.len)
    else
        mlx.mlx_vector_array_new_data(&ins_flat, ins_flat.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));

    var out: GdnChunkOut = .{ .y = mlx.mlx_array_new(), .ssm_state = .{ .ctx = null } };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.y, ov, 0));
    if (par_g2) {
        out.ssm_state = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&out.ssm_state, ov, 1));
    }
    return out;
}

fn dispatchParPass2c(
    q_bf: mlx.mlx_array,
    k_bf: mlx.mlx_array,
    prep: PrepOutputs,
    ssm_in: mlx.mlx_array,
    h_b1: mlx.mlx_array,
    p2b: Par2bOut,
    batch: c_int,
    seq_len: c_int,
    hk: c_int,
    hv: c_int,
    seg_g: c_int,
    st_dt: mlx.mlx_dtype,
    out_dtype: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    const v4 = wyV4Enabled();
    const v5 = wyV5Enabled();
    const v6 = wyV6Enabled();
    const out = try dispatchParPass2cMode(q_bf, k_bf, prep, ssm_in, h_b1, p2b, batch, seq_len, hk, hv, seg_g, resolvePar2cDvSplit(seg_g), false, true, st_dt, out_dtype, wyFastEnabled() or v4 or v5 or v6, wyV3Enabled(), v4, v5, v6, st);
    if (out.ssm_state.ctx != null) _ = mlx.mlx_array_free(out.ssm_state);
    return out.y;
}

const NgqOut = struct {
    q: mlx.mlx_array,
    s: mlx.mlx_array,
    ssm_state: mlx.mlx_array,
};

fn dispatchStateOutQuantSerialMode(
    q_bf: mlx.mlx_array,
    k_bf: mlx.mlx_array,
    prep: PrepOutputs,
    ssm_in: mlx.mlx_array,
    z_buf: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    z_off: c_int,
    z_stride: c_int,
    eps: f32,
    batch: c_int,
    seq_len: c_int,
    hk: c_int,
    hv: c_int,
    qk_chunk: bool,
    has_ssm_init: bool,
    st_dt: mlx.mlx_dtype,
    z_dt: mlx.mlx_dtype,
    nw_dt: mlx.mlx_dtype,
    v2: bool,
    st: mlx.mlx_stream,
) !NgqOut {
    const kern = try getStateOutQuantKernelMode(v2);
    const cfg = try getNgqConfig(&g_state_out_quant_cfgs, .{
        .batch = batch,
        .seq_len = seq_len,
        .hk = hk,
        .hv = hv,
        .seg_g = 8,
        .z_off = z_off,
        .z_stride = z_stride,
        .eps_bits = @bitCast(eps),
        .qk_chunk = qk_chunk,
        .has_ssm_init = has_ssm_init,
        .st_dt = st_dt,
        .z_dt = z_dt,
        .nw_dt = nw_dt,
    }, false);
    const s_out_p = mlx.mlx_array_new_int(seq_len);
    defer _ = mlx.mlx_array_free(s_out_p);
    const ins = [_]mlx.mlx_array{ q_bf, k_bf, prep.w, prep.u, prep.a, prep.g_cum, ssm_in, z_buf, norm_w, s_out_p };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));

    var out: NgqOut = .{ .q = mlx.mlx_array_new(), .s = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new() };
    errdefer {
        _ = mlx.mlx_array_free(out.q);
        _ = mlx.mlx_array_free(out.s);
        _ = mlx.mlx_array_free(out.ssm_state);
    }
    try mlx.check(mlx.mlx_vector_array_get(&out.q, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.s, ov, 1));
    try mlx.check(mlx.mlx_vector_array_get(&out.ssm_state, ov, 2));
    return out;
}

fn dispatchParPass2cQuantMode(
    q_bf: mlx.mlx_array,
    k_bf: mlx.mlx_array,
    prep: PrepOutputs,
    ssm_in: mlx.mlx_array,
    h_b1: mlx.mlx_array,
    p2b: Par2bOut,
    z_buf: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    z_off: c_int,
    z_stride: c_int,
    eps: f32,
    batch: c_int,
    seq_len: c_int,
    hk: c_int,
    hv: c_int,
    seg_g: c_int,
    qk_chunk: bool,
    has_ssm_init: bool,
    st_dt: mlx.mlx_dtype,
    z_dt: mlx.mlx_dtype,
    nw_dt: mlx.mlx_dtype,
    v2: bool,
    st: mlx.mlx_stream,
) !NgqOut {
    const par_g2 = (seg_g == 2);
    const tree_2b = !par_g2 and (p2b.hb_blk.ctx != null);
    const kern = try getParPass2cQuantKernelMode(tree_2b, par_g2, v2);
    const cfg = try getNgqConfig(if (tree_2b) &g_par2c_quant_tree_cfgs else &g_par2c_quant_cfgs, .{
        .batch = batch,
        .seq_len = seq_len,
        .hk = hk,
        .hv = hv,
        .seg_g = seg_g,
        .z_off = z_off,
        .z_stride = z_stride,
        .eps_bits = @bitCast(eps),
        .qk_chunk = qk_chunk,
        .has_ssm_init = has_ssm_init,
        .st_dt = st_dt,
        .z_dt = z_dt,
        .nw_dt = nw_dt,
    }, true);
    const s_out_p = mlx.mlx_array_new_int(seq_len);
    defer _ = mlx.mlx_array_free(s_out_p);
    const ins_g2 = [_]mlx.mlx_array{ q_bf, k_bf, prep.w, prep.u, prep.a, prep.g_cum, ssm_in, h_b1, z_buf, norm_w, s_out_p };
    const ins_tree = [_]mlx.mlx_array{ q_bf, k_bf, prep.w, prep.u, prep.a, prep.g_cum, ssm_in, h_b1, p2b.h_bounds, p2b.hb_blk, p2b.hb_sub, z_buf, norm_w, s_out_p };
    const ins_flat = [_]mlx.mlx_array{ q_bf, k_bf, prep.w, prep.u, prep.a, prep.g_cum, ssm_in, h_b1, p2b.h_bounds, z_buf, norm_w, s_out_p };
    const iv = if (par_g2)
        mlx.mlx_vector_array_new_data(&ins_g2, ins_g2.len)
    else if (tree_2b)
        mlx.mlx_vector_array_new_data(&ins_tree, ins_tree.len)
    else
        mlx.mlx_vector_array_new_data(&ins_flat, ins_flat.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));

    var out: NgqOut = .{ .q = mlx.mlx_array_new(), .s = mlx.mlx_array_new(), .ssm_state = .{ .ctx = null } };
    errdefer {
        if (out.q.ctx != null) _ = mlx.mlx_array_free(out.q);
        if (out.s.ctx != null) _ = mlx.mlx_array_free(out.s);
        if (out.ssm_state.ctx != null) _ = mlx.mlx_array_free(out.ssm_state);
    }
    try mlx.check(mlx.mlx_vector_array_get(&out.q, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.s, ov, 1));
    if (par_g2) {
        out.ssm_state = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&out.ssm_state, ov, 2));
    }
    return out;
}

fn finishQuantFromPrepMode(
    q_bf: mlx.mlx_array,
    k_bf: mlx.mlx_array,
    prep: PrepOutputs,
    ssm_in: mlx.mlx_array,
    z_buf: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    z_off: c_int,
    z_stride: c_int,
    eps: f32,
    batch: c_int,
    seq_len: c_int,
    hk: c_int,
    hv: c_int,
    qk_chunk: bool,
    has_ssm_init: bool,
    st_dt: mlx.mlx_dtype,
    z_dt: mlx.mlx_dtype,
    nw_dt: mlx.mlx_dtype,
    use_par: bool,
    seg_g_override: ?c_int,
    par_any: bool,
    v2: bool,
    st: mlx.mlx_stream,
) !NgqOut {
    const n_chunks = @divTrunc(seq_len + 63, 64);
    const allow_par_any = par_any or parAnyEnabled();
    if (use_par and n_chunks >= 2 and (seg_g_override != null or wyHSplit2Mode() == 0)) {
        const seg_g = resolveParSegGForMode(n_chunks, seg_g_override, allow_par_any);
        const seg_ok = (seg_g == 2 and (allow_par_any or @rem(n_chunks, 2) == 0)) or
            (seg_g == 4 and ((allow_par_any and n_chunks >= 4) or (n_chunks >= 16 and @rem(n_chunks, 4) == 0))) or
            (seg_g >= 8 and n_chunks >= seg_g and (allow_par_any or (n_chunks >= 32 and @rem(n_chunks, seg_g) == 0)));
        if (seg_ok) {
            var p2a = try dispatchParPass2aMode(prep, k_bf, ssm_in, batch, n_chunks, hk, hv, seg_g, qk_chunk, has_ssm_init, st_dt, wyV5Enabled() or wyV6Enabled(), st);
            defer p2a.deinit();

            if (seg_g == 2) {
                return try dispatchParPass2cQuantMode(q_bf, k_bf, prep, ssm_in, p2a.h_b1, .{ .h_bounds = .{ .ctx = null }, .state_out = .{ .ctx = null } }, z_buf, norm_w, z_off, z_stride, eps, batch, seq_len, hk, hv, 2, qk_chunk, has_ssm_init, st_dt, z_dt, nw_dt, v2, st);
            }

            var p2b = try dispatchParPass2b(p2a.h_b1, p2a.b_seg, p2a.m_seg, batch, hv, seg_g, st_dt, st);
            errdefer _ = mlx.mlx_array_free(p2b.state_out);
            defer p2b.deinitBounds();

            const qs = try dispatchParPass2cQuantMode(q_bf, k_bf, prep, ssm_in, p2a.h_b1, p2b, z_buf, norm_w, z_off, z_stride, eps, batch, seq_len, hk, hv, seg_g, qk_chunk, has_ssm_init, st_dt, z_dt, nw_dt, v2, st);
            return .{ .q = qs.q, .s = qs.s, .ssm_state = p2b.state_out };
        }
    }

    return try dispatchStateOutQuantSerialMode(q_bf, k_bf, prep, ssm_in, z_buf, norm_w, z_off, z_stride, eps, batch, seq_len, hk, hv, qk_chunk, has_ssm_init, st_dt, z_dt, nw_dt, v2, st);
}

fn finishQuantFromPrep(
    q_bf: mlx.mlx_array,
    k_bf: mlx.mlx_array,
    prep: PrepOutputs,
    ssm_in: mlx.mlx_array,
    z_buf: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    z_off: c_int,
    z_stride: c_int,
    eps: f32,
    batch: c_int,
    seq_len: c_int,
    hk: c_int,
    hv: c_int,
    st_dt: mlx.mlx_dtype,
    z_dt: mlx.mlx_dtype,
    nw_dt: mlx.mlx_dtype,
    use_par: bool,
    seg_g_override: ?c_int,
    st: mlx.mlx_stream,
) !NgqOut {
    return finishQuantFromPrepMode(q_bf, k_bf, prep, ssm_in, z_buf, norm_w, z_off, z_stride, eps, batch, seq_len, hk, hv, false, true, st_dt, z_dt, nw_dt, use_par, seg_g_override, parAnyEnabled(), fuseNgqV2Enabled(), st);
}

fn finishFromPrepMode(
    q_bf: mlx.mlx_array,
    k_bf: mlx.mlx_array,
    prep: PrepOutputs,
    ssm_in: mlx.mlx_array,
    batch: c_int,
    seq_len: c_int,
    hk: c_int,
    hv: c_int,
    st_dt: mlx.mlx_dtype,
    out_dtype: mlx.mlx_dtype,
    dv_split: c_int,
    nsg: c_int,
    qk_chunk: bool,
    has_ssm_init: bool,
    use_par: bool,
    seg_g_override: ?c_int,
    par_any: bool,
    fast: bool,
    v3: bool,
    v4: bool,
    v5: bool,
    v6: bool,
    st: mlx.mlx_stream,
) !GdnChunkOut {
    const n_chunks = @divTrunc(seq_len + 63, 64);
    const allow_par_any = par_any or parAnyEnabled();
    if (use_par and n_chunks >= 2 and (seg_g_override != null or wyHSplit2Mode() == 0)) {
        const seg_g = resolveParSegGForMode(n_chunks, seg_g_override, allow_par_any);
        const seg_ok = (seg_g == 2 and (allow_par_any or @rem(n_chunks, 2) == 0)) or
            (seg_g == 4 and ((allow_par_any and n_chunks >= 4) or (n_chunks >= 16 and @rem(n_chunks, 4) == 0))) or
            (seg_g >= 8 and n_chunks >= seg_g and (allow_par_any or (n_chunks >= 32 and @rem(n_chunks, seg_g) == 0)));
        if (seg_ok) {
            var p2a = try dispatchParPass2aMode(prep, k_bf, ssm_in, batch, n_chunks, hk, hv, seg_g, qk_chunk, has_ssm_init, st_dt, v5 or v6, st);
            defer p2a.deinit();

            if (seg_g == 2) {
                return try dispatchParPass2cMode(q_bf, k_bf, prep, ssm_in, p2a.h_b1, .{ .h_bounds = .{ .ctx = null }, .state_out = .{ .ctx = null } }, batch, seq_len, hk, hv, 2, resolvePar2cDvSplit(2), qk_chunk, has_ssm_init, st_dt, out_dtype, fast or v5 or v6, v3, v4, v5, v6, st);
            }

            var p2b = try dispatchParPass2b(p2a.h_b1, p2a.b_seg, p2a.m_seg, batch, hv, seg_g, st_dt, st);
            errdefer _ = mlx.mlx_array_free(p2b.state_out);
            defer p2b.deinitBounds();

            const p2c_out = try dispatchParPass2cMode(q_bf, k_bf, prep, ssm_in, p2a.h_b1, p2b, batch, seq_len, hk, hv, seg_g, resolvePar2cDvSplit(seg_g), qk_chunk, has_ssm_init, st_dt, out_dtype, fast or v5 or v6, v3, v4, v5, v6, st);
            return .{ .y = p2c_out.y, .ssm_state = p2b.state_out };
        }
    }

    return try dispatchStateOutSerialMode(q_bf, k_bf, prep, ssm_in, batch, seq_len, hk, hv, dv_split, nsg, qk_chunk, has_ssm_init, st_dt, out_dtype, fast or v5 or v6, v3, v4, v5, v6, st);
}

fn finishFromPrep(
    q_bf: mlx.mlx_array,
    k_bf: mlx.mlx_array,
    prep: PrepOutputs,
    ssm_in: mlx.mlx_array,
    batch: c_int,
    seq_len: c_int,
    hk: c_int,
    hv: c_int,
    st_dt: mlx.mlx_dtype,
    out_dtype: mlx.mlx_dtype,
    dv_split: c_int,
    use_par: bool,
    seg_g_override: ?c_int,
    st: mlx.mlx_stream,
) !GdnChunkOut {
    const v4 = wyV4Enabled();
    const v5 = wyV5Enabled();
    const v6 = wyV6Enabled();
    return finishFromPrepMode(q_bf, k_bf, prep, ssm_in, batch, seq_len, hk, hv, st_dt, out_dtype, dv_split, resolveSerialNsg(dv_split), false, true, use_par, seg_g_override, parAnyEnabled(), wyFastEnabled() or v4 or v5 or v6, wyV3Enabled(), v4, v5, v6, st);
}

fn padAxis1(arr: mlx.mlx_array, pad_len: c_int, val_f: f32, dt: mlx.mlx_dtype, st: mlx.mlx_stream) !mlx.mlx_array {
    const pv = mlx.mlx_array_new_float(val_f);
    defer _ = mlx.mlx_array_free(pv);
    var pv_dt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pv_dt);
    if (dt != .float32) {
        try mlx.check(mlx.mlx_astype(&pv_dt, pv, dt, st));
    } else {
        try mlx.check(mlx.mlx_array_set(&pv_dt, pv));
    }
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_pad(&out, arr, &[_]c_int{1}, 1, &[_]c_int{0}, 1, &[_]c_int{pad_len}, 1, pv_dt, "constant", st));
    return out;
}

fn gdnChunkWyPrefillInternalMode(
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    g: mlx.mlx_array,
    beta: mlx.mlx_array,
    ssm_in: mlx.mlx_array,
    out_dtype: mlx.mlx_dtype,
    dv_split: c_int,
    nsg: c_int,
    use_par: bool,
    allow_tail: bool,
    fast: bool,
    v3: bool,
    v4: bool,
    v5: bool,
    v6: bool,
    step2_nax: bool,
    st: mlx.mlx_stream,
) !GdnChunkOut {
    if (dv_split != 2 and dv_split != 4 and dv_split != 8) return error.TurboNaxBadShape;
    const qsh = mlx.getShape(q);
    const ksh = mlx.getShape(k);
    const vsh = mlx.getShape(v);
    const gsh = mlx.getShape(g);
    const bsh = mlx.getShape(beta);
    const ssh = mlx.getShape(ssm_in);
    if (qsh.len != 4 or ksh.len != 4 or vsh.len != 4 or gsh.len != 3 or bsh.len != 3 or ssh.len != 4) {
        return error.TurboNaxBadShape;
    }
    const batch = qsh[0];
    const seq_len = qsh[1];
    const hk = qsh[2];
    const dk = qsh[3];
    const hv = vsh[2];
    const dv = vsh[3];
    if (batch < 1 or seq_len < 64 or (@rem(seq_len, 64) != 0 and !allow_tail) or dk != 128 or dv != 128 or hk < 1 or hv < hk or @rem(hv, hk) != 0) {
        return error.TurboNaxBadShape;
    }
    if (ksh[0] != batch or ksh[1] != seq_len or ksh[2] != hk or ksh[3] != dk) return error.TurboNaxBadShape;
    if (vsh[0] != batch or vsh[1] != seq_len) return error.TurboNaxBadShape;
    if (gsh[0] != batch or gsh[1] != seq_len or gsh[2] != hv) return error.TurboNaxBadShape;
    if (bsh[0] != batch or bsh[1] != seq_len or bsh[2] != hv) return error.TurboNaxBadShape;
    if (ssh[0] != batch or ssh[1] != hv or ssh[2] != dv or ssh[3] != dk) return error.TurboNaxBadShape;

    const in_dt = mlx.mlx_array_dtype(q);
    const g_dt = mlx.mlx_array_dtype(g);
    const beta_dt = mlx.mlx_array_dtype(beta);
    const st_dt = mlx.mlx_array_dtype(ssm_in);
    if (mlx.mlx_array_dtype(k) != in_dt or mlx.mlx_array_dtype(v) != in_dt) return error.TurboNaxBadShape;
    if (!isValidFloatDt(in_dt) or !isValidFloatDt(g_dt) or !isValidFloatDt(beta_dt) or !isValidFloatDt(st_dt) or !isValidFloatDt(out_dtype)) {
        return error.TurboNaxBadShape;
    }

    const rem = @rem(seq_len, 64);
    if (rem != 0) {
        const pad_len = 64 - rem;
        const qp = try padAxis1(q, pad_len, 0.0, in_dt, st);
        defer _ = mlx.mlx_array_free(qp);
        const kp = try padAxis1(k, pad_len, 0.0, in_dt, st);
        defer _ = mlx.mlx_array_free(kp);
        const vp = try padAxis1(v, pad_len, 0.0, in_dt, st);
        defer _ = mlx.mlx_array_free(vp);
        const gp = try padAxis1(g, pad_len, 1.0, g_dt, st);
        defer _ = mlx.mlx_array_free(gp);
        const bp = try padAxis1(beta, pad_len, 0.0, beta_dt, st);
        defer _ = mlx.mlx_array_free(bp);

        var raw_out = try gdnChunkWyPrefillInternalMode(qp, kp, vp, gp, bp, ssm_in, out_dtype, dv_split, nsg, use_par, false, fast, v3, v4, v5, v6, step2_nax, st);
        errdefer raw_out.deinit();
        var y_sl = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(y_sl);
        try mlx.check(mlx.mlx_slice(&y_sl, raw_out.y, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ batch, seq_len, hv, 128 }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, st));
        _ = mlx.mlx_array_free(raw_out.y);
        return .{ .y = y_sl, .ssm_state = raw_out.ssm_state };
    }

    // 1. Fused WY prep: W, U, A, g_cum (shared Q/K across GQA, no k_dec).
    var prep = try dispatchPrepFusedMode(q, k, v, g, beta, batch, seq_len, hk, hv, in_dt, g_dt, beta_dt, fast, v3, v5, v6, step2_nax, st);
    defer prep.deinit();

    // Ensure q and k are bfloat16 for direct device tensor_inline NAX ops.
    var q_bf_owned = false;
    var k_bf_owned = false;
    var q_bf = q;
    var k_bf = k;
    defer {
        if (q_bf_owned) _ = mlx.mlx_array_free(q_bf);
        if (k_bf_owned) _ = mlx.mlx_array_free(k_bf);
    }
    if (in_dt != .bfloat16) {
        q_bf = mlx.mlx_array_new();
        q_bf_owned = true;
        try mlx.check(mlx.mlx_astype(&q_bf, q, .bfloat16, st));
        k_bf = mlx.mlx_array_new();
        k_bf_owned = true;
        try mlx.check(mlx.mlx_astype(&k_bf, k, .bfloat16, st));
    }

    return try finishFromPrepMode(q_bf, k_bf, prep, ssm_in, batch, seq_len, hk, hv, st_dt, out_dtype, dv_split, nsg, false, true, use_par, null, parAnyEnabled(), fast, v3, v4, v5, v6, st);
}

fn gdnChunkWyPrefillInternal(
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    g: mlx.mlx_array,
    beta: mlx.mlx_array,
    ssm_in: mlx.mlx_array,
    out_dtype: mlx.mlx_dtype,
    dv_split: c_int,
    use_par: bool,
    st: mlx.mlx_stream,
) !GdnChunkOut {
    const v4 = wyV4Enabled();
    const v5 = wyV5Enabled();
    const v6 = wyV6Enabled();
    return gdnChunkWyPrefillInternalMode(q, k, v, g, beta, ssm_in, out_dtype, dv_split, resolveSerialNsg(dv_split), use_par, wyTailEnabled(), wyFastEnabled() or v4 or v5 or v6, wyV3Enabled(), v4, v5, v6, wyStep2NaxEnabled(), st);
}

fn validatePreworkArgsMode(args: WyPreworkArgs, allow_tail: bool, st: mlx.mlx_stream) ?struct {
    batch: c_int,
    seq_len: c_int,
    in_dt: mlx.mlx_dtype,
    st_dt: mlx.mlx_dtype,
} {
    if (!sdk.mlx_device.naxAvailable() or !mlx.streamIsGpu(st)) return null;
    if (args.hk < 1 or args.hv < args.hk or @rem(args.hv, args.hk) != 0) return null;
    const in_dt = mlx.mlx_array_dtype(args.qkv);
    if (in_dt != .bfloat16 and in_dt != .float16) return null;
    inline for (.{ args.a, args.b, args.dt_bias, args.conv_state, args.conv_w, args.q_scale, args.k_scale }) |arr| {
        if (mlx.mlx_array_dtype(arr) != in_dt) return null;
    }
    const alog_dt = mlx.mlx_array_dtype(args.A_log);
    const st_dt = mlx.mlx_array_dtype(args.ssm_in);
    if (!isValidFloatDt(alog_dt) or !isValidFloatDt(st_dt) or !isValidFloatDt(args.out_dtype)) return null;

    const qsh = mlx.getShape(args.qkv);
    const ash = mlx.getShape(args.a);
    const bsh = mlx.getShape(args.b);
    const csh = mlx.getShape(args.conv_state);
    const wsh = mlx.getShape(args.conv_w);
    const ssh = mlx.getShape(args.ssm_in);
    if (qsh.len != 3 or ash.len != 3 or bsh.len != 3 or wsh.len < 2) return null;

    const batch = qsh[0];
    const seq_len = qsh[1];
    const conv_dim = (2 * args.hk + args.hv) * 128;
    if (batch < 1 or seq_len < 64 or (@rem(seq_len, 64) != 0 and !allow_tail)) return null;
    if (qsh[2] != args.qkv_stride or args.qkv_off < 0 or args.qkv_off + conv_dim > args.qkv_stride) return null;
    if (ash[0] != batch or ash[1] != seq_len or ash[2] != args.a_stride or args.a_off < 0 or args.a_off + args.hv > args.a_stride) return null;
    if (bsh[0] != batch or bsh[1] != seq_len or bsh[2] != args.b_stride or args.b_off < 0 or args.b_off + args.hv > args.b_stride) return null;
    if (args.has_conv_init) {
        if (csh.len != 3 or csh[0] != batch or csh[1] != 3 or csh[2] != conv_dim) return null;
    } else {
        if (!((csh.len == 1 and csh[0] == 1) or (csh.len == 3 and csh[0] == batch and csh[1] == 3 and csh[2] == conv_dim))) return null;
    }
    if (wsh[0] != conv_dim or wsh[1] != 4) return null;
    if (args.has_ssm_init) {
        if (ssh.len != 4 or ssh[0] != batch or ssh[1] != args.hv or ssh[2] != 128 or ssh[3] != 128) return null;
    } else {
        if (!((ssh.len == 1 and ssh[0] == 1) or (ssh.len == 4 and ssh[0] == batch and ssh[1] == args.hv and ssh[2] == 128 and ssh[3] == 128))) return null;
    }
    return .{ .batch = batch, .seq_len = seq_len, .in_dt = in_dt, .st_dt = st_dt };
}

fn validatePreworkArgs(args: WyPreworkArgs, st: mlx.mlx_stream) ?struct {
    batch: c_int,
    seq_len: c_int,
    in_dt: mlx.mlx_dtype,
    st_dt: mlx.mlx_dtype,
} {
    return validatePreworkArgsMode(args, wyTailEnabled(), st);
}

fn gdnChunkWyPreworkPrefillMode(args: WyPreworkArgs, allow_tail: bool, fast: bool, v3: bool, v4: bool, v5: bool, v6: bool, step2_nax: bool, dv_override: ?c_int, nsg_override: ?c_int, st: mlx.mlx_stream) !?WyPreworkOut {
    const info = validatePreworkArgsMode(args, allow_tail, st) orelse return null;
    var pw = try dispatchPrepPreworkFusedMode(args, info.batch, info.seq_len, info.in_dt, fast or v4 or v5 or v6, v3, v4, v5, v6, step2_nax, st);
    defer pw.deinit();

    const n_chunks = @divTrunc(info.seq_len + 63, 64);
    const par_on = (dv_override == null) and resolveWyParEnabled(n_chunks);
    const dv_split: c_int = dv_override orelse (if (par_on) @as(c_int, 2) else resolveWyDvSplit());
    const nsg: c_int = nsg_override orelse resolveSerialNsg(dv_split);
    const out = try finishFromPrepMode(pw.q_bf, pw.k_bf, pw.prep, args.ssm_in, info.batch, info.seq_len, args.hk, args.hv, info.st_dt, args.out_dtype, dv_split, nsg, pw.qk_chunk, args.has_ssm_init, par_on, null, parAnyEnabled(), fast or v4 or v5 or v6, v3, v4, v5, v6, st);
    const cs = pw.conv_state;
    pw.conv_state = .{ .ctx = null };
    return .{ .y = out.y, .ssm_state = out.ssm_state, .conv_state = cs };
}

/// Fused GDN prework (conv1d + SiLU + Q/K RMSNorm*scale + gate/beta) + Chunkwise WY Prefill (`S >= 64`).
/// Eliminates the `gdnPreworkFused` launch and intermediate `v_heads` / `g` / `beta` DRAM roundtrips.
/// Returns `null` when an input dtype/shape is outside the fused path so callers fall back cleanly.
pub fn gdnChunkWyPreworkPrefill(args: WyPreworkArgs, st: mlx.mlx_stream) !?WyPreworkOut {
    const v4 = wyV4Enabled();
    const v5 = wyV5Enabled();
    const v6 = wyV6Enabled();
    return gdnChunkWyPreworkPrefillMode(args, wyTailEnabled(), wyFastEnabled() or v4 or v5 or v6, wyV3Enabled(), v4, v5, v6, wyStep2NaxEnabled(), null, null, st);
}

fn gdnChunkWyPreworkQuantPrefillMode(
    args: WyPreworkArgs,
    z_buf: mlx.mlx_array,
    z_off: c_int,
    z_stride: c_int,
    norm_w: mlx.mlx_array,
    norm_eps: f32,
    allow_tail: bool,
    fast: bool,
    v3: bool,
    v4: bool,
    v5: bool,
    v6: bool,
    step2_nax: bool,
    st: mlx.mlx_stream,
) !?WyPreworkQuantOut {
    const info = validatePreworkArgsMode(args, allow_tail, st) orelse return null;
    if (info.batch != 1 or args.hv < 2 or @rem(args.hv, 2) != 0) return null;
    if (z_off < 0 or z_stride < z_off + args.hv * 128) return null;
    const z_dt = mlx.mlx_array_dtype(z_buf);
    const nw_dt = mlx.mlx_array_dtype(norm_w);
    if (!isValidFloatDt(z_dt) or !isValidFloatDt(nw_dt)) return null;
    const nsh = mlx.getShape(norm_w);
    if (nsh.len != 1 or nsh[0] != 128) return null;

    var pw = try dispatchPrepPreworkFusedMode(args, info.batch, info.seq_len, info.in_dt, fast or v4 or v5 or v6, v3, v4, v5, v6, step2_nax, st);
    defer pw.deinit();

    const n_chunks = @divTrunc(info.seq_len + 63, 64);
    const par_on = resolveWyParEnabled(n_chunks);
    const out = try finishQuantFromPrepMode(pw.q_bf, pw.k_bf, pw.prep, args.ssm_in, z_buf, norm_w, z_off, z_stride, norm_eps, info.batch, info.seq_len, args.hk, args.hv, pw.qk_chunk, args.has_ssm_init, info.st_dt, z_dt, nw_dt, par_on, null, parAnyEnabled(), fuseNgqV2Enabled(), st);
    const cs = pw.conv_state;
    pw.conv_state = .{ .ctx = null };
    return .{ .y_q = out.q, .y_s = out.s, .ssm_state = out.ssm_state, .conv_state = cs };
}

/// Fused GDN prework + Chunkwise WY Prefill + per-head RMSNorm * norm_w * sigmoid(z) + H=256 FWHT + INT8 B256 quant.
/// Eliminates the full `y [S, hv*128]` DRAM write+read roundtrip before `out_proj`.
pub fn gdnChunkWyPreworkQuantPrefill(
    args: WyPreworkArgs,
    z_buf: mlx.mlx_array,
    z_off: c_int,
    z_stride: c_int,
    norm_w: mlx.mlx_array,
    norm_eps: f32,
    st: mlx.mlx_stream,
) !?WyPreworkQuantOut {
    const v4 = wyV4Enabled();
    const v5 = wyV5Enabled();
    const v6 = wyV6Enabled();
    return gdnChunkWyPreworkQuantPrefillMode(args, z_buf, z_off, z_stride, norm_w, norm_eps, wyTailEnabled(), wyFastEnabled() or v4 or v5 or v6, wyV3Enabled(), v4, v5, v6, wyStep2NaxEnabled(), st);
}

/// Exact Chunkwise WY-Representation GDN prefill (`BT = 64`, `dk = 128`, `dv = 128`) on BF16 NAX.
pub fn gdnChunkWyPrefill(
    q: mlx.mlx_array, // [B, S, hk, 128]
    k: mlx.mlx_array, // [B, S, hk, 128]
    v: mlx.mlx_array, // [B, S, hv, 128]
    g: mlx.mlx_array, // [B, S, hv]
    beta: mlx.mlx_array, // [B, S, hv]
    ssm_in: mlx.mlx_array, // [B, hv, 128, 128]
    out_dtype: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !GdnChunkOut {
    const qsh = mlx.getShape(q);
    if (qsh.len != 4 or qsh[1] < 64 or (@rem(qsh[1], 64) != 0 and !wyTailEnabled())) return error.TurboNaxBadShape;
    const n_chunks = @divTrunc(qsh[1] + 63, 64);
    const par_on = resolveWyParEnabled(n_chunks);
    const dv_split: c_int = if (par_on) 2 else resolveWyDvSplit();
    return gdnChunkWyPrefillInternal(q, k, v, g, beta, ssm_in, out_dtype, dv_split, par_on, st);
}

/// Exact Chunkwise WY-Representation GDN prefill with explicit `dv_split` (`2`, `4`, or `8`).
pub fn gdnChunkWyPrefillWithDvSplit(
    q: mlx.mlx_array, // [B, S, hk, 128]
    k: mlx.mlx_array, // [B, S, hk, 128]
    v: mlx.mlx_array, // [B, S, hv, 128]
    g: mlx.mlx_array, // [B, S, hv]
    beta: mlx.mlx_array, // [B, S, hv]
    ssm_in: mlx.mlx_array, // [B, hv, 128, 128]
    out_dtype: mlx.mlx_dtype,
    dv_split: c_int,
    st: mlx.mlx_stream,
) !GdnChunkOut {
    const qsh = mlx.getShape(q);
    if (qsh.len != 4 or qsh[1] < 64 or (@rem(qsh[1], 64) != 0 and !wyTailEnabled())) return error.TurboNaxBadShape;
    const n_chunks = @divTrunc(qsh[1] + 63, 64);
    const use_par = (dv_split == 2) and resolveWyParEnabled(n_chunks);
    return gdnChunkWyPrefillInternal(q, k, v, g, beta, ssm_in, out_dtype, dv_split, use_par, st);
}

/// GPU parity test comparing `gdnChunkWyPrefill` against exact CPU float64 GDN recurrence (`cos >= 0.99999`, `max_abs < 1e-2`).
pub fn runParityTests(st: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    const alloc = std.heap.c_allocator;

    const batch: c_int = 1;
    const hk: c_int = 4;
    const hv: c_int = 8;
    const dk: c_int = 128;
    const dv: c_int = 128;
    const hk_u: usize = @intCast(hk);
    const hv_u: usize = @intCast(hv);
    const dk_u: usize = @intCast(dk);
    const dv_u: usize = @intCast(dv);

    const readAsF32 = struct {
        fn read(a: std.mem.Allocator, arr: mlx.mlx_array, count: usize, s: mlx.mlx_stream) ![]f32 {
            var f_arr = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(f_arr);
            try mlx.check(mlx.mlx_astype(&f_arr, arr, .float32, s));
            try mlx.check(mlx.mlx_array_eval(f_arr));
            const ptr = mlx.mlx_array_data_float32(f_arr) orelse return error.ParityTestFailed;
            return try a.dupe(f32, ptr[0..count]);
        }
    }.read;

    const checkMetrics = struct {
        fn calc(got: []const f32, ref: []const f64) struct { cos: f64, max_abs: f64, all_finite: bool } {
            var dot: f64 = 0.0;
            var na: f64 = 0.0;
            var nb: f64 = 0.0;
            var max_abs: f64 = 0.0;
            var all_finite: bool = true;
            for (got, ref) |g_v, r_v| {
                if (!std.math.isFinite(g_v)) all_finite = false;
                const gf: f64 = g_v;
                dot += gf * r_v;
                na += gf * gf;
                nb += r_v * r_v;
                const d = @abs(gf - r_v);
                if (d > max_abs) max_abs = d;
            }
            return .{
                .cos = if (all_finite) dot / (@sqrt(na * nb) + 1e-30) else 0.0,
                .max_abs = max_abs,
                .all_finite = all_finite,
            };
        }
    }.calc;

    for ([_]c_int{ 128, 256, 512, 1024 }) |seq_len| {
        const s_u: usize = @intCast(seq_len);
        const q_raw = try alloc.alloc(u16, s_u * hk_u * dk_u);
        defer alloc.free(q_raw);
        const k_raw = try alloc.alloc(u16, s_u * hk_u * dk_u);
        defer alloc.free(k_raw);
        const v_raw = try alloc.alloc(u16, s_u * hv_u * dv_u);
        defer alloc.free(v_raw);
        const beta_raw = try alloc.alloc(u16, s_u * hv_u);
        defer alloc.free(beta_raw);

        var prng = std.Random.DefaultPrng.init(0x6D4C_0000 + s_u);
        const rnd = prng.random();
        const qk_sc: f32 = 1.0 / @sqrt(128.0);
        for (q_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * qk_sc);
        for (k_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * qk_sc);
        for (v_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.4);
        for (beta_raw) |*p| p.* = host.bf16Bits(0.1 + 0.8 * rnd.float(f32));

        const q_arr = mlx.mlx_array_new_data(q_raw.ptr, &[_]c_int{ batch, seq_len, hk, dk }, 4, .bfloat16);
        defer _ = mlx.mlx_array_free(q_arr);
        const k_arr = mlx.mlx_array_new_data(k_raw.ptr, &[_]c_int{ batch, seq_len, hk, dk }, 4, .bfloat16);
        defer _ = mlx.mlx_array_free(k_arr);
        const v_arr = mlx.mlx_array_new_data(v_raw.ptr, &[_]c_int{ batch, seq_len, hv, dv }, 4, .bfloat16);
        defer _ = mlx.mlx_array_free(v_arr);
        const beta_arr = mlx.mlx_array_new_data(beta_raw.ptr, &[_]c_int{ batch, seq_len, hv }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(beta_arr);

        for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |st_dt| {
            const g_f64 = try alloc.alloc(f64, s_u * hv_u);
            defer alloc.free(g_f64);
            const ssm_f64 = try alloc.alloc(f64, hv_u * dv_u * dk_u);
            defer alloc.free(ssm_f64);

            const g_arr = blk_g: {
                if (st_dt == .bfloat16) {
                    const g_bf = try alloc.alloc(u16, s_u * hv_u);
                    defer alloc.free(g_bf);
                    for (g_bf, 0..) |*p, idx| {
                        const b = host.bf16Bits(0.55 + 0.43 * rnd.float(f32));
                        p.* = b;
                        g_f64[idx] = host.bf16Value(b);
                    }
                    break :blk_g mlx.mlx_array_new_data(g_bf.ptr, &[_]c_int{ batch, seq_len, hv }, 3, .bfloat16);
                } else {
                    const g_f32 = try alloc.alloc(f32, s_u * hv_u);
                    defer alloc.free(g_f32);
                    for (g_f32, 0..) |*p, idx| {
                        const val = 0.55 + 0.43 * rnd.float(f32);
                        p.* = val;
                        g_f64[idx] = val;
                    }
                    break :blk_g mlx.mlx_array_new_data(g_f32.ptr, &[_]c_int{ batch, seq_len, hv }, 3, .float32);
                }
            };
            defer _ = mlx.mlx_array_free(g_arr);

            const ssm_arr = blk_s: {
                if (st_dt == .bfloat16) {
                    const s_bf = try alloc.alloc(u16, hv_u * dv_u * dk_u);
                    defer alloc.free(s_bf);
                    for (s_bf, 0..) |*p, idx| {
                        const b = host.bf16Bits(rnd.floatNorm(f32) * 0.2);
                        p.* = b;
                        ssm_f64[idx] = host.bf16Value(b);
                    }
                    break :blk_s mlx.mlx_array_new_data(s_bf.ptr, &[_]c_int{ batch, hv, dv, dk }, 4, .bfloat16);
                } else {
                    const s_f32 = try alloc.alloc(f32, hv_u * dv_u * dk_u);
                    defer alloc.free(s_f32);
                    for (s_f32, 0..) |*p, idx| {
                        const val = rnd.floatNorm(f32) * 0.2;
                        p.* = val;
                        ssm_f64[idx] = val;
                    }
                    break :blk_s mlx.mlx_array_new_data(s_f32.ptr, &[_]c_int{ batch, hv, dv, dk }, 4, .float32);
                }
            };
            defer _ = mlx.mlx_array_free(ssm_arr);

            const y_ref = try alloc.alloc(f64, s_u * hv_u * dv_u);
            defer alloc.free(y_ref);
            const h_ref = try alloc.dupe(f64, ssm_f64);
            defer alloc.free(h_ref);

            const gqa = hv_u / hk_u;
            for (0..hv_u) |h| {
                const kh = h / gqa;
                const h_off = h * dv_u * dk_u;
                for (0..s_u) |t| {
                    const g_val = g_f64[t * hv_u + h];
                    const b_val: f64 = host.bf16Value(beta_raw[t * hv_u + h]);
                    const qk_off = (t * hk_u + kh) * dk_u;
                    const vy_off = (t * hv_u + h) * dv_u;
                    for (0..dv_u) |i| {
                        var pred: f64 = 0.0;
                        for (0..dk_u) |j| {
                            const h_dec = h_ref[h_off + i * dk_u + j] * g_val;
                            h_ref[h_off + i * dk_u + j] = h_dec;
                            pred += h_dec * host.bf16Value(k_raw[qk_off + j]);
                        }
                        const v_val: f64 = host.bf16Value(v_raw[vy_off + i]);
                        const delta = (v_val - pred) * b_val;
                        var out_acc: f64 = 0.0;
                        for (0..dk_u) |j| {
                            const h_new = h_ref[h_off + i * dk_u + j] + delta * host.bf16Value(k_raw[qk_off + j]);
                            h_ref[h_off + i * dk_u + j] = h_new;
                            out_acc += h_new * host.bf16Value(q_raw[qk_off + j]);
                        }
                        y_ref[vy_off + i] = out_acc;
                    }
                }
            }

            // Test serial fused path across DV_SPLIT = 2, 4, 8
            for ([_]c_int{ 2, 4, 8 }) |dv_split| {
                var wy = try gdnChunkWyPrefillInternal(q_arr, k_arr, v_arr, g_arr, beta_arr, ssm_arr, .bfloat16, dv_split, false, st);
                defer wy.deinit();

                const y_got = try readAsF32(alloc, wy.y, s_u * hv_u * dv_u, st);
                defer alloc.free(y_got);
                const s_got = try readAsF32(alloc, wy.ssm_state, hv_u * dv_u * dk_u, st);
                defer alloc.free(s_got);

                const my = checkMetrics(y_got, y_ref);
                const ms = checkMetrics(s_got, h_ref);
                if (my.cos < 0.99999 or ms.cos < 0.99999 or my.max_abs >= 1e-2 or ms.max_abs >= 1e-2) {
                    std.debug.print("gpu-nax gdn_chunk serial DV_SPLIT={d} S={d} st={s}: cos_y={d:.7} max_y={e:.3} cos_s={d:.7} max_s={e:.3} -> FAIL\n", .{ dv_split, seq_len, @tagName(st_dt), my.cos, my.max_abs, ms.cos, ms.max_abs });
                    return error.ParityTestFailed;
                }
            }

            // Test G=2 (S=256, DV_SPLIT=4 & DV_SPLIT=8), G=4 (S=1024, L=4) and G=8 (S=512 L=1, S=1024 L=2) segment-parallel scan paths
            for ([_]c_int{ 2, 4, 8 }) |test_g| {
                if (test_g == 2 and seq_len != 256) continue;
                if (test_g == 4 and seq_len < 1024) continue;
                if (test_g == 8 and seq_len < 512) continue;
                var p_lo = try dispatchPrepFused(q_arr, k_arr, v_arr, g_arr, beta_arr, batch, seq_len, hk, hv, .bfloat16, st_dt, .bfloat16, st);
                defer p_lo.deinit();
                var wy_par = try finishFromPrep(q_arr, k_arr, p_lo, ssm_arr, batch, seq_len, hk, hv, st_dt, .bfloat16, 4, true, test_g, st);
                defer wy_par.deinit();

                const y_got = try readAsF32(alloc, wy_par.y, s_u * hv_u * dv_u, st);
                defer alloc.free(y_got);
                const s_got = try readAsF32(alloc, wy_par.ssm_state, hv_u * dv_u * dk_u, st);
                defer alloc.free(s_got);

                const my = checkMetrics(y_got, y_ref);
                const ms = checkMetrics(s_got, h_ref);
                if (my.cos < 0.99999 or ms.cos < 0.99999 or my.max_abs >= 1e-2 or ms.max_abs >= 1e-2) {
                    std.debug.print("gpu-nax gdn_chunk G={d} PAR S={d} st={s}: cos_y={d:.7} max_y={e:.3} cos_s={d:.7} max_s={e:.3} -> FAIL\n", .{ test_g, seq_len, @tagName(st_dt), my.cos, my.max_abs, ms.cos, ms.max_abs });
                    return error.ParityTestFailed;
                }
                if (test_g == 2) {
                    var p2a_g2_8 = try dispatchParPass2aDvMode(p_lo, k_arr, ssm_arr, batch, @divExact(seq_len, 64), hk, hv, 2, 8, false, true, st_dt, false, st);
                    defer p2a_g2_8.deinit();
                    var wy_g2_8 = try dispatchParPass2cMode(q_arr, k_arr, p_lo, ssm_arr, p2a_g2_8.h_b1, .{ .h_bounds = .{ .ctx = null }, .state_out = .{ .ctx = null } }, batch, seq_len, hk, hv, 2, 8, false, true, st_dt, .bfloat16, wyFastEnabled(), wyV3Enabled(), wyV4Enabled(), wyV5Enabled(), wyV6Enabled(), st);
                    defer wy_g2_8.deinit();
                    const y_g2_8 = try readAsF32(alloc, wy_g2_8.y, s_u * hv_u * dv_u, st);
                    defer alloc.free(y_g2_8);
                    const s_g2_8 = try readAsF32(alloc, wy_g2_8.ssm_state, hv_u * dv_u * dk_u, st);
                    defer alloc.free(s_g2_8);
                    const my_8 = checkMetrics(y_g2_8, y_ref);
                    const ms_8 = checkMetrics(s_g2_8, h_ref);
                    if (my_8.cos < 0.99999 or ms_8.cos < 0.99999 or my_8.max_abs >= 1e-2 or ms_8.max_abs >= 1e-2) {
                        std.debug.print("gpu-nax gdn_chunk G=2 DV8 PAR S={d} st={s}: cos_y={d:.7} max_y={e:.3} cos_s={d:.7} max_s={e:.3} -> FAIL\n", .{ seq_len, @tagName(st_dt), my_8.cos, my_8.max_abs, ms_8.cos, ms_8.max_abs });
                        return error.ParityTestFailed;
                    }
                }
            }
            // Also verify WY_FAST=1 path (simultaneous T_w/T_u prep + 2-barrier NON_ALIAS_SMEM DV2/DV4 + G16) at S=1024
            if (seq_len == 1024 and st_dt == .bfloat16) {
                var p_fast = try dispatchPrepFusedMode(q_arr, k_arr, v_arr, g_arr, beta_arr, batch, seq_len, hk, hv, .bfloat16, st_dt, .bfloat16, true, false, false, false, false, st);
                defer p_fast.deinit();
                for ([_]c_int{ 2, 4 }) |dv_f| {
                    const nsg_f: c_int = if (dv_f == 2) 8 else 4;
                    var wy_sf = try dispatchStateOutSerialMode(q_arr, k_arr, p_fast, ssm_arr, batch, seq_len, hk, hv, dv_f, nsg_f, false, true, st_dt, .bfloat16, true, false, false, false, false, st);
                    defer wy_sf.deinit();
                    const y_gf = try readAsF32(alloc, wy_sf.y, s_u * hv_u * dv_u, st);
                    defer alloc.free(y_gf);
                    const s_gf = try readAsF32(alloc, wy_sf.ssm_state, hv_u * dv_u * dk_u, st);
                    defer alloc.free(s_gf);
                    const myf = checkMetrics(y_gf, y_ref);
                    const msf = checkMetrics(s_gf, h_ref);
                    if (myf.cos < 0.99999 or msf.cos < 0.99999 or myf.max_abs >= 1e-2 or msf.max_abs >= 1e-2) {
                        std.debug.print("gpu-nax gdn_chunk WY_FAST serial DV={d} S={d}: cos_y={d:.7} cos_s={d:.7} -> FAIL\n", .{ dv_f, seq_len, myf.cos, msf.cos });
                        return error.ParityTestFailed;
                    }
                }
                const p2a_f = try dispatchParPass2a(p_fast, k_arr, ssm_arr, batch, @divExact(seq_len, 64), hk, hv, 16, st_dt, st);
                defer {
                    _ = mlx.mlx_array_free(p2a_f.h_b1);
                    _ = mlx.mlx_array_free(p2a_f.b_seg);
                    _ = mlx.mlx_array_free(p2a_f.m_seg);
                }
                var p2b_f = try dispatchParPass2b(p2a_f.h_b1, p2a_f.b_seg, p2a_f.m_seg, batch, hv, 16, st_dt, st);
                defer {
                    p2b_f.deinitBounds();
                    _ = mlx.mlx_array_free(p2b_f.state_out);
                }
                const p2c_pf = try dispatchParPass2cMode(q_arr, k_arr, p_fast, ssm_arr, p2a_f.h_b1, p2b_f, batch, seq_len, hk, hv, 16, 2, false, true, st_dt, .bfloat16, true, false, false, false, false, st);
                const y_pf = p2c_pf.y;
                defer _ = mlx.mlx_array_free(y_pf);
                const y_gpf = try readAsF32(alloc, y_pf, s_u * hv_u * dv_u, st);
                defer alloc.free(y_gpf);
                const s_gpf = try readAsF32(alloc, p2b_f.state_out, hv_u * dv_u * dk_u, st);
                defer alloc.free(s_gpf);
                const mypf = checkMetrics(y_gpf, y_ref);
                const mspf = checkMetrics(s_gpf, h_ref);
                if (mypf.cos < 0.99999 or mspf.cos < 0.99999 or mypf.max_abs >= 1e-2 or mspf.max_abs >= 1e-2) {
                    std.debug.print("gpu-nax gdn_chunk WY_FAST G16 PAR S={d}: cos_y={d:.7} cos_s={d:.7} -> FAIL\n", .{ seq_len, mypf.cos, mspf.cos });
                    return error.ParityTestFailed;
                }
            }
        }
    }

    // Verify non-multiple-of-8 fallback (S=2112, n_chunks=33) and non-bf16 inputs (S=192, f16 inputs, f32 out).
    {
        const seq_len: c_int = 192;
        const s_u: usize = @intCast(seq_len);
        const q_f16 = try alloc.alloc(u16, s_u * hk_u * dk_u);
        defer alloc.free(q_f16);
        const k_f16 = try alloc.alloc(u16, s_u * hk_u * dk_u);
        defer alloc.free(k_f16);
        const v_f16 = try alloc.alloc(u16, s_u * hv_u * dv_u);
        defer alloc.free(v_f16);
        const g_f32 = try alloc.alloc(f32, s_u * hv_u);
        defer alloc.free(g_f32);
        const beta_f32 = try alloc.alloc(f32, s_u * hv_u);
        defer alloc.free(beta_f32);
        const ssm_f32 = try alloc.alloc(f32, hv_u * dv_u * dk_u);
        defer alloc.free(ssm_f32);

        const q_bf = try alloc.alloc(u16, s_u * hk_u * dk_u);
        defer alloc.free(q_bf);
        const k_bf = try alloc.alloc(u16, s_u * hk_u * dk_u);
        defer alloc.free(k_bf);
        const v_bf = try alloc.alloc(u16, s_u * hv_u * dv_u);
        defer alloc.free(v_bf);

        var prng = std.Random.DefaultPrng.init(0x6D4C_0192);
        const rnd = prng.random();
        const qk_sc: f32 = 1.0 / @sqrt(128.0);
        for (q_f16, 0..) |*p, i| {
            const b = host.bf16Bits(rnd.floatNorm(f32) * qk_sc);
            q_bf[i] = b;
            p.* = @bitCast(@as(f16, @floatCast(host.bf16Value(b))));
        }
        for (k_f16, 0..) |*p, i| {
            const b = host.bf16Bits(rnd.floatNorm(f32) * qk_sc);
            k_bf[i] = b;
            p.* = @bitCast(@as(f16, @floatCast(host.bf16Value(b))));
        }
        for (v_f16, 0..) |*p, i| {
            const b = host.bf16Bits(rnd.floatNorm(f32) * 0.4);
            v_bf[i] = b;
            p.* = @bitCast(@as(f16, @floatCast(host.bf16Value(b))));
        }
        for (g_f32) |*p| p.* = 0.6 + 0.35 * rnd.float(f32);
        for (beta_f32) |*p| p.* = 0.1 + 0.8 * rnd.float(f32);
        for (ssm_f32) |*p| p.* = rnd.floatNorm(f32) * 0.2;

        const q_arr = mlx.mlx_array_new_data(q_f16.ptr, &[_]c_int{ batch, seq_len, hk, dk }, 4, .float16);
        defer _ = mlx.mlx_array_free(q_arr);
        const k_arr = mlx.mlx_array_new_data(k_f16.ptr, &[_]c_int{ batch, seq_len, hk, dk }, 4, .float16);
        defer _ = mlx.mlx_array_free(k_arr);
        const v_arr = mlx.mlx_array_new_data(v_f16.ptr, &[_]c_int{ batch, seq_len, hv, dv }, 4, .float16);
        defer _ = mlx.mlx_array_free(v_arr);
        const g_arr = mlx.mlx_array_new_data(g_f32.ptr, &[_]c_int{ batch, seq_len, hv }, 3, .float32);
        defer _ = mlx.mlx_array_free(g_arr);
        const beta_arr = mlx.mlx_array_new_data(beta_f32.ptr, &[_]c_int{ batch, seq_len, hv }, 3, .float32);
        defer _ = mlx.mlx_array_free(beta_arr);
        const ssm_arr = mlx.mlx_array_new_data(ssm_f32.ptr, &[_]c_int{ batch, hv, dv, dk }, 4, .float32);
        defer _ = mlx.mlx_array_free(ssm_arr);

        const y_ref = try alloc.alloc(f64, s_u * hv_u * dv_u);
        defer alloc.free(y_ref);
        const h_ref = try alloc.alloc(f64, hv_u * dv_u * dk_u);
        defer alloc.free(h_ref);
        for (ssm_f32, 0..) |val, idx| h_ref[idx] = val;

        const gqa = hv_u / hk_u;
        for (0..hv_u) |h| {
            const kh = h / gqa;
            const h_off = h * dv_u * dk_u;
            for (0..s_u) |t| {
                const g_val: f64 = g_f32[t * hv_u + h];
                const b_val: f64 = beta_f32[t * hv_u + h];
                const qk_off = (t * hk_u + kh) * dk_u;
                const vy_off = (t * hv_u + h) * dv_u;
                for (0..dv_u) |i| {
                    var pred: f64 = 0.0;
                    for (0..dk_u) |j| {
                        const h_dec = h_ref[h_off + i * dk_u + j] * g_val;
                        h_ref[h_off + i * dk_u + j] = h_dec;
                        pred += h_dec * host.bf16Value(k_bf[qk_off + j]);
                    }
                    const v_val: f64 = host.bf16Value(v_bf[vy_off + i]);
                    const delta = (v_val - pred) * b_val;
                    var out_acc: f64 = 0.0;
                    for (0..dk_u) |j| {
                        const h_new = h_ref[h_off + i * dk_u + j] + delta * host.bf16Value(k_bf[qk_off + j]);
                        h_ref[h_off + i * dk_u + j] = h_new;
                        out_acc += h_new * host.bf16Value(q_bf[qk_off + j]);
                    }
                    y_ref[vy_off + i] = out_acc;
                }
            }
        }

        var wy_f16 = try gdnChunkWyPrefill(q_arr, k_arr, v_arr, g_arr, beta_arr, ssm_arr, .float32, st);
        defer wy_f16.deinit();
        const yf = try readAsF32(alloc, wy_f16.y, s_u * hv_u * dv_u, st);
        defer alloc.free(yf);
        const sf = try readAsF32(alloc, wy_f16.ssm_state, hv_u * dv_u * dk_u, st);
        defer alloc.free(sf);
        const my = checkMetrics(yf, y_ref);
        const ms = checkMetrics(sf, h_ref);
        if (my.cos < 0.99999 or ms.cos < 0.99999 or my.max_abs >= 1e-2 or ms.max_abs >= 1e-2) {
            std.debug.print("gpu-nax gdn_chunk S=192 f16->f32: cos_y={d:.7} max_y={e:.3} cos_s={d:.7} max_s={e:.3} -> FAIL\n", .{ my.cos, my.max_abs, ms.cos, ms.max_abs });
            return error.ParityTestFailed;
        }
    }

    // Verify public auto-dispatch at S=2048 (n_chunks=32 -> G=8) and S=2112 (n_chunks=33 -> serial fallback).
    for ([_]c_int{ 2048, 2112 }) |seq_len| {
        const s_u: usize = @intCast(seq_len);
        const q_raw = try alloc.alloc(u16, s_u * hk_u * dk_u);
        defer alloc.free(q_raw);
        const k_raw = try alloc.alloc(u16, s_u * hk_u * dk_u);
        defer alloc.free(k_raw);
        const v_raw = try alloc.alloc(u16, s_u * hv_u * dv_u);
        defer alloc.free(v_raw);
        const g_raw = try alloc.alloc(u16, s_u * hv_u);
        defer alloc.free(g_raw);
        const beta_raw = try alloc.alloc(u16, s_u * hv_u);
        defer alloc.free(beta_raw);
        const ssm_raw = try alloc.alloc(u16, hv_u * dv_u * dk_u);
        defer alloc.free(ssm_raw);

        var prng = std.Random.DefaultPrng.init(0x6D4C_2048);
        const rnd = prng.random();
        const qk_sc: f32 = 1.0 / @sqrt(128.0);
        for (q_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * qk_sc);
        for (k_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * qk_sc);
        for (v_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.4);
        for (g_raw) |*p| p.* = host.bf16Bits(0.55 + 0.43 * rnd.float(f32));
        for (beta_raw) |*p| p.* = host.bf16Bits(0.1 + 0.8 * rnd.float(f32));
        for (ssm_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.2);

        const q_arr = mlx.mlx_array_new_data(q_raw.ptr, &[_]c_int{ batch, seq_len, hk, dk }, 4, .bfloat16);
        defer _ = mlx.mlx_array_free(q_arr);
        const k_arr = mlx.mlx_array_new_data(k_raw.ptr, &[_]c_int{ batch, seq_len, hk, dk }, 4, .bfloat16);
        defer _ = mlx.mlx_array_free(k_arr);
        const v_arr = mlx.mlx_array_new_data(v_raw.ptr, &[_]c_int{ batch, seq_len, hv, dv }, 4, .bfloat16);
        defer _ = mlx.mlx_array_free(v_arr);
        const g_arr = mlx.mlx_array_new_data(g_raw.ptr, &[_]c_int{ batch, seq_len, hv }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(g_arr);
        const beta_arr = mlx.mlx_array_new_data(beta_raw.ptr, &[_]c_int{ batch, seq_len, hv }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(beta_arr);
        const ssm_arr = mlx.mlx_array_new_data(ssm_raw.ptr, &[_]c_int{ batch, hv, dv, dk }, 4, .bfloat16);
        defer _ = mlx.mlx_array_free(ssm_arr);

        var wy_auto = try gdnChunkWyPrefill(q_arr, k_arr, v_arr, g_arr, beta_arr, ssm_arr, .bfloat16, st);
        defer wy_auto.deinit();
        var wy_ser = try gdnChunkWyPrefillInternal(q_arr, k_arr, v_arr, g_arr, beta_arr, ssm_arr, .bfloat16, 4, false, st);
        defer wy_ser.deinit();

        const ya = try readAsF32(alloc, wy_auto.y, s_u * hv_u * dv_u, st);
        defer alloc.free(ya);
        const ys = try readAsF32(alloc, wy_ser.y, s_u * hv_u * dv_u, st);
        defer alloc.free(ys);
        const sa = try readAsF32(alloc, wy_auto.ssm_state, hv_u * dv_u * dk_u, st);
        defer alloc.free(sa);
        const ss = try readAsF32(alloc, wy_ser.ssm_state, hv_u * dv_u * dk_u, st);
        defer alloc.free(ss);

        const ys_f64 = try alloc.alloc(f64, ys.len);
        defer alloc.free(ys_f64);
        for (ys, 0..) |val, idx| ys_f64[idx] = val;
        const ss_f64 = try alloc.alloc(f64, ss.len);
        defer alloc.free(ss_f64);
        for (ss, 0..) |val, idx| ss_f64[idx] = val;

        const my = checkMetrics(ya, ys_f64);
        const ms = checkMetrics(sa, ss_f64);
        if (my.cos < 0.99999 or ms.cos < 0.99999 or my.max_abs >= 1e-2 or ms.max_abs >= 1e-2) {
            std.debug.print("gpu-nax gdn_chunk auto S=2048 vs serial: cos_y={d:.7} max_y={e:.3} cos_s={d:.7} max_s={e:.3} -> FAIL\n", .{ my.cos, my.max_abs, ms.cos, ms.max_abs });
            return error.ParityTestFailed;
        }
    }

    // Verify fused prework + WY prefill parity (S=128, 256, strided qkv/a/b, non-zero conv_state, bf16+f32 ssm_in)
    for ([_]c_int{ 128, 256 }) |seq_len| {
        const s_u: usize = @intCast(seq_len);
        const conv_dim_c: c_int = hk * dk * 2 + hv * dv;
        const conv_dim_u: usize = @intCast(conv_dim_c);
        const qkv_stride_c: c_int = conv_dim_c + hv * dv; // alias [qkv | z]
        const qkv_stride_u: usize = @intCast(qkv_stride_c);
        const ab_stride_c: c_int = 2 * hv;
        const ab_stride_u: usize = @intCast(ab_stride_c);

        const qkv_raw = try alloc.alloc(u16, s_u * qkv_stride_u);
        defer alloc.free(qkv_raw);
        const ab_raw = try alloc.alloc(u16, s_u * ab_stride_u);
        defer alloc.free(ab_raw);
        const cs_raw = try alloc.alloc(u16, 3 * conv_dim_u);
        defer alloc.free(cs_raw);
        const cw_raw = try alloc.alloc(u16, conv_dim_u * 4);
        defer alloc.free(cw_raw);
        const al_raw = try alloc.alloc(f32, hv_u);
        defer alloc.free(al_raw);
        const dt_raw = try alloc.alloc(u16, hv_u);
        defer alloc.free(dt_raw);

        var prng = std.Random.DefaultPrng.init(0x5EED_0000 + s_u);
        const rnd = prng.random();
        for (qkv_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.4);
        for (ab_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.5);
        for (cs_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.4);
        for (cw_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.25);
        for (al_raw) |*p| p.* = -0.8 + 0.6 * rnd.float(f32);
        for (dt_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.3);

        const qkv_arr = mlx.mlx_array_new_data(qkv_raw.ptr, &[_]c_int{ batch, seq_len, qkv_stride_c }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(qkv_arr);
        const ab_arr = mlx.mlx_array_new_data(ab_raw.ptr, &[_]c_int{ batch, seq_len, ab_stride_c }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(ab_arr);
        const cs_arr = mlx.mlx_array_new_data(cs_raw.ptr, &[_]c_int{ batch, 3, conv_dim_c }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(cs_arr);
        const cw_arr = mlx.mlx_array_new_data(cw_raw.ptr, &[_]c_int{ conv_dim_c, 4, 1 }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(cw_arr);
        const al_arr = mlx.mlx_array_new_data(al_raw.ptr, &[_]c_int{hv}, 1, .float32);
        defer _ = mlx.mlx_array_free(al_arr);
        const dt_arr = mlx.mlx_array_new_data(dt_raw.ptr, &[_]c_int{hv}, 1, .bfloat16);
        defer _ = mlx.mlx_array_free(dt_arr);
        const qs_val = host.bf16Bits(1.0 / 128.0);
        const ks_val = host.bf16Bits(1.0 / @sqrt(128.0));
        const qs_arr = mlx.mlx_array_new_data(&qs_val, &[_]c_int{}, 0, .bfloat16);
        defer _ = mlx.mlx_array_free(qs_arr);
        const ks_arr = mlx.mlx_array_new_data(&ks_val, &[_]c_int{}, 0, .bfloat16);
        defer _ = mlx.mlx_array_free(ks_arr);

        const pre_ref = (try sdk.blocks.gdn.decode_fused.gdnPreworkFused(st, .{
            .qkv = qkv_arr,
            .qkv_off = 0,
            .qkv_stride = qkv_stride_c,
            .b = ab_arr,
            .b_off = hv,
            .b_stride = ab_stride_c,
            .a = ab_arr,
            .a_off = 0,
            .a_stride = ab_stride_c,
            .A_log = al_arr,
            .dt_bias = dt_arr,
            .conv_state = cs_arr,
            .conv_w = cw_arr,
            .q_scale = qs_arr,
            .k_scale = ks_arr,
            .qk_eps = 1e-6,
            .hk = hk,
            .hv = hv,
            .dk = dk,
            .dv = dv,
            .seq = seq_len,
            .batch = batch,
            .gate = true,
            .g_dtype = .float32,
        })) orelse return error.ParityTestFailed;
        defer {
            _ = mlx.mlx_array_free(pre_ref.q);
            _ = mlx.mlx_array_free(pre_ref.k);
            _ = mlx.mlx_array_free(pre_ref.v);
            _ = mlx.mlx_array_free(pre_ref.conv_state);
            _ = mlx.mlx_array_free(pre_ref.g);
            _ = mlx.mlx_array_free(pre_ref.beta);
        }

        for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |st_dt| {
            const ssm_arr = blk_spw: {
                if (st_dt == .bfloat16) {
                    const s_bf = try alloc.alloc(u16, hv_u * dv_u * dk_u);
                    defer alloc.free(s_bf);
                    for (s_bf) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.2);
                    break :blk_spw mlx.mlx_array_new_data(s_bf.ptr, &[_]c_int{ batch, hv, dv, dk }, 4, .bfloat16);
                } else {
                    const s_f32 = try alloc.alloc(f32, hv_u * dv_u * dk_u);
                    defer alloc.free(s_f32);
                    for (s_f32) |*p| p.* = rnd.floatNorm(f32) * 0.2;
                    break :blk_spw mlx.mlx_array_new_data(s_f32.ptr, &[_]c_int{ batch, hv, dv, dk }, 4, .float32);
                }
            };
            defer _ = mlx.mlx_array_free(ssm_arr);

            var wy_ref = try gdnChunkWyPrefill(pre_ref.q, pre_ref.k, pre_ref.v, pre_ref.g, pre_ref.beta, ssm_arr, .bfloat16, st);
            defer wy_ref.deinit();

            var wy_pw = (try gdnChunkWyPreworkPrefill(.{
                .qkv = qkv_arr,
                .qkv_off = 0,
                .qkv_stride = qkv_stride_c,
                .a = ab_arr,
                .a_off = 0,
                .a_stride = ab_stride_c,
                .b = ab_arr,
                .b_off = hv,
                .b_stride = ab_stride_c,
                .A_log = al_arr,
                .dt_bias = dt_arr,
                .conv_state = cs_arr,
                .conv_w = cw_arr,
                .q_scale = qs_arr,
                .k_scale = ks_arr,
                .qk_eps = 1e-6,
                .ssm_in = ssm_arr,
                .hk = hk,
                .hv = hv,
                .out_dtype = .bfloat16,
            }, st)) orelse return error.ParityTestFailed;
            defer wy_pw.deinit();

            const yr = try readAsF32(alloc, wy_ref.y, s_u * hv_u * dv_u, st);
            defer alloc.free(yr);
            const yp = try readAsF32(alloc, wy_pw.y, s_u * hv_u * dv_u, st);
            defer alloc.free(yp);
            const sr = try readAsF32(alloc, wy_ref.ssm_state, hv_u * dv_u * dk_u, st);
            defer alloc.free(sr);
            const sp = try readAsF32(alloc, wy_pw.ssm_state, hv_u * dv_u * dk_u, st);
            defer alloc.free(sp);
            const cr = try readAsF32(alloc, pre_ref.conv_state, 3 * conv_dim_u, st);
            defer alloc.free(cr);
            const cp = try readAsF32(alloc, wy_pw.conv_state, 3 * conv_dim_u, st);
            defer alloc.free(cp);

            const yr64 = try alloc.alloc(f64, yr.len);
            defer alloc.free(yr64);
            for (yr, 0..) |val, idx| yr64[idx] = val;
            const sr64 = try alloc.alloc(f64, sr.len);
            defer alloc.free(sr64);
            for (sr, 0..) |val, idx| sr64[idx] = val;
            const cr64 = try alloc.alloc(f64, cr.len);
            defer alloc.free(cr64);
            for (cr, 0..) |val, idx| cr64[idx] = val;

            const my = checkMetrics(yp, yr64);
            const ms = checkMetrics(sp, sr64);
            const mc = checkMetrics(cp, cr64);
            if (my.cos < 0.99999 or ms.cos < 0.99999 or mc.cos < 0.999999 or mc.max_abs > 0.0) {
                std.debug.print("gpu-nax gdn_chunk prework+WY S={d} st={s}: cos_y={d:.7} max_y={e:.3} cos_s={d:.7} max_s={e:.3} cos_c={d:.7} max_c={e:.3} -> FAIL\n", .{ seq_len, @tagName(st_dt), my.cos, my.max_abs, ms.cos, ms.max_abs, mc.cos, mc.max_abs });
                return error.ParityTestFailed;
            }
        }
    }

    // Verify G=2, G=4, G=8, G=16, G=32, G=64 non-NGQ segment-parallel parity at S=8192 vs serial DV4
    for ([_]c_int{ 2, 4, 8, 16, 32, 64 }) |test_seg_g| {
        const s32: c_int = 8192;
        const s32_u: usize = @intCast(s32);
        const q32 = try alloc.alloc(u16, s32_u * hk_u * dk_u);
        defer alloc.free(q32);
        const k32 = try alloc.alloc(u16, s32_u * hk_u * dk_u);
        defer alloc.free(k32);
        const v32 = try alloc.alloc(u16, s32_u * hv_u * dv_u);
        defer alloc.free(v32);
        const g32 = try alloc.alloc(u16, s32_u * hv_u);
        defer alloc.free(g32);
        const b32 = try alloc.alloc(u16, s32_u * hv_u);
        defer alloc.free(b32);
        const st32 = try alloc.alloc(u16, hv_u * dv_u * dk_u);
        defer alloc.free(st32);

        var prng32 = std.Random.DefaultPrng.init(0x6D4C_8192);
        const rnd32 = prng32.random();
        const qk_sc: f32 = 1.0 / @sqrt(128.0);
        for (q32) |*p| p.* = host.bf16Bits(rnd32.floatNorm(f32) * qk_sc);
        for (k32) |*p| p.* = host.bf16Bits(rnd32.floatNorm(f32) * qk_sc);
        for (v32) |*p| p.* = host.bf16Bits(rnd32.floatNorm(f32) * 0.4);
        for (g32) |*p| p.* = host.bf16Bits(0.55 + 0.43 * rnd32.float(f32));
        for (b32) |*p| p.* = host.bf16Bits(0.1 + 0.8 * rnd32.float(f32));
        for (st32) |*p| p.* = host.bf16Bits(rnd32.floatNorm(f32) * 0.2);

        const q32_a = mlx.mlx_array_new_data(q32.ptr, &[_]c_int{ batch, s32, hk, dk }, 4, .bfloat16);
        defer _ = mlx.mlx_array_free(q32_a);
        const k32_a = mlx.mlx_array_new_data(k32.ptr, &[_]c_int{ batch, s32, hk, dk }, 4, .bfloat16);
        defer _ = mlx.mlx_array_free(k32_a);
        const v32_a = mlx.mlx_array_new_data(v32.ptr, &[_]c_int{ batch, s32, hv, dv }, 4, .bfloat16);
        defer _ = mlx.mlx_array_free(v32_a);
        const g32_a = mlx.mlx_array_new_data(g32.ptr, &[_]c_int{ batch, s32, hv }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(g32_a);
        const b32_a = mlx.mlx_array_new_data(b32.ptr, &[_]c_int{ batch, s32, hv }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(b32_a);
        const st32_a = mlx.mlx_array_new_data(st32.ptr, &[_]c_int{ batch, hv, dv, dk }, 4, .bfloat16);
        defer _ = mlx.mlx_array_free(st32_a);

        var p32 = try dispatchPrepFused(q32_a, k32_a, v32_a, g32_a, b32_a, batch, s32, hk, hv, .bfloat16, .bfloat16, .bfloat16, st);
        defer p32.deinit();
        var wy_ser32 = try finishFromPrep(q32_a, k32_a, p32, st32_a, batch, s32, hk, hv, .bfloat16, .bfloat16, 4, false, null, st);
        defer wy_ser32.deinit();
        var wy_p32 = try finishFromPrep(q32_a, k32_a, p32, st32_a, batch, s32, hk, hv, .bfloat16, .bfloat16, 2, true, test_seg_g, st);
        defer wy_p32.deinit();

        const yp = try readAsF32(alloc, wy_p32.y, s32_u * hv_u * dv_u, st);
        defer alloc.free(yp);
        const ys = try readAsF32(alloc, wy_ser32.y, s32_u * hv_u * dv_u, st);
        defer alloc.free(ys);
        const sp = try readAsF32(alloc, wy_p32.ssm_state, hv_u * dv_u * dk_u, st);
        defer alloc.free(sp);
        const ss = try readAsF32(alloc, wy_ser32.ssm_state, hv_u * dv_u * dk_u, st);
        defer alloc.free(ss);

        const ys64 = try alloc.alloc(f64, ys.len);
        defer alloc.free(ys64);
        for (ys, 0..) |val, idx| ys64[idx] = val;
        const ss64 = try alloc.alloc(f64, ss.len);
        defer alloc.free(ss64);
        for (ss, 0..) |val, idx| ss64[idx] = val;

        const my = checkMetrics(yp, ys64);
        const ms = checkMetrics(sp, ss64);
        if (my.cos < 0.99999 or ms.cos < 0.99999 or my.max_abs >= 1e-2 or ms.max_abs >= 1e-2) {
            std.debug.print("gpu-nax gdn_chunk G={d} PAR S=8192 vs serial: cos_y={d:.7} max_y={e:.3} cos_s={d:.7} max_s={e:.3} -> FAIL\n", .{ test_seg_g, my.cos, my.max_abs, ms.cos, ms.max_abs });
            return error.ParityTestFailed;
        }
        if (test_seg_g == 2) {
            var p2a_8 = try dispatchParPass2aDvMode(p32, k32_a, st32_a, batch, @divExact(s32, 64), hk, hv, 2, 8, false, true, .bfloat16, false, st);
            defer p2a_8.deinit();
            var wy_g2_8 = try dispatchParPass2cMode(q32_a, k32_a, p32, st32_a, p2a_8.h_b1, .{ .h_bounds = .{ .ctx = null }, .state_out = .{ .ctx = null } }, batch, s32, hk, hv, 2, 8, false, true, .bfloat16, .bfloat16, wyFastEnabled(), wyV3Enabled(), wyV4Enabled(), wyV5Enabled(), wyV6Enabled(), st);
            defer wy_g2_8.deinit();
            const yp8 = try readAsF32(alloc, wy_g2_8.y, s32_u * hv_u * dv_u, st);
            defer alloc.free(yp8);
            const sp8 = try readAsF32(alloc, wy_g2_8.ssm_state, hv_u * dv_u * dk_u, st);
            defer alloc.free(sp8);
            const my8 = checkMetrics(yp8, ys64);
            const ms8 = checkMetrics(sp8, ss64);
            if (my8.cos < 0.99999 or ms8.cos < 0.99999 or my8.max_abs >= 1e-2 or ms8.max_abs >= 1e-2) {
                std.debug.print("gpu-nax gdn_chunk G=2 DV8 PAR S=8192 vs serial: cos_y={d:.7} max_y={e:.3} cos_s={d:.7} max_s={e:.3} -> FAIL\n", .{ my8.cos, my8.max_abs, ms8.cos, ms8.max_abs });
                return error.ParityTestFailed;
            }
        }
        std.debug.print("gpu-nax gdn_chunk G={d} PAR S=8192 seg={s}: cos_y={d:.7} max_y={e:.3} cos_s={d:.7} max_s={e:.3} -> ok\n", .{ test_seg_g, @tagName(resolveParSegDtype()), my.cos, my.max_abs, ms.cos, ms.max_abs });
    }

    // Verify fused NormGateQuant parity (cos >= 0.99999 vs unfused gdnChunkWyPreworkPrefill + gdnNormGateQuantPrefill)
    // across serial, par_G8, par_G16, and S=128, 512, 1024, 2048 (and S=8192 with hk=16, hv=32).
    {
        const epilogue = @import("epilogue.zig");
        const ngq_cases = [_]struct { s: c_int, hk: c_int, hv: c_int, check_par16: bool }{
            .{ .s = 128, .hk = 4, .hv = 8, .check_par16 = false },
            .{ .s = 512, .hk = 4, .hv = 8, .check_par16 = false },
            .{ .s = 1024, .hk = 4, .hv = 8, .check_par16 = true },
            .{ .s = 8192, .hk = 16, .hv = 32, .check_par16 = true },
        };
        for (ngq_cases) |tc| {
            const s_u: usize = @intCast(tc.s);
            const t_hk_u: usize = @intCast(tc.hk);
            const t_hv_u: usize = @intCast(tc.hv);
            const n_blk_u: usize = @divExact(t_hv_u, 2);
            const conv_dim_c: c_int = tc.hk * dk * 2 + tc.hv * dv;
            const conv_dim_u: usize = @intCast(conv_dim_c);
            const z_off_c: c_int = conv_dim_c;
            const z_off_u: usize = @intCast(z_off_c);
            const qkvz_stride_c: c_int = conv_dim_c + tc.hv * dv;
            const qkvz_stride_u: usize = @intCast(qkvz_stride_c);
            const ab_stride_c: c_int = 2 * tc.hv;
            const ab_stride_u: usize = @intCast(ab_stride_c);

            const qkvz_raw = try alloc.alloc(u16, s_u * qkvz_stride_u);
            defer alloc.free(qkvz_raw);
            const ab_raw = try alloc.alloc(u16, s_u * ab_stride_u);
            defer alloc.free(ab_raw);
            const cs_raw = try alloc.alloc(u16, 3 * conv_dim_u);
            defer alloc.free(cs_raw);
            const cw_raw = try alloc.alloc(u16, conv_dim_u * 4);
            defer alloc.free(cw_raw);
            const al_raw = try alloc.alloc(f32, t_hv_u);
            defer alloc.free(al_raw);
            const dt_raw = try alloc.alloc(u16, t_hv_u);
            defer alloc.free(dt_raw);
            const nw_raw = try alloc.alloc(u16, dv_u);
            defer alloc.free(nw_raw);
            const ssm_raw = try alloc.alloc(u16, t_hv_u * dv_u * dk_u);
            defer alloc.free(ssm_raw);

            var prng = std.Random.DefaultPrng.init(0xF05E_0000 + s_u + t_hv_u);
            const rnd = prng.random();
            for (qkvz_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.35);
            for (ab_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.5);
            for (cs_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.3);
            for (cw_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.25);
            for (al_raw) |*p| p.* = -0.8 + 0.6 * rnd.float(f32);
            for (dt_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.3);
            for (nw_raw) |*p| p.* = host.bf16Bits(1.0 + rnd.floatNorm(f32) * 0.2);
            for (ssm_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.15);

            const qkvz_arr = mlx.mlx_array_new_data(qkvz_raw.ptr, &[_]c_int{ batch, tc.s, qkvz_stride_c }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(qkvz_arr);
            const ab_arr = mlx.mlx_array_new_data(ab_raw.ptr, &[_]c_int{ batch, tc.s, ab_stride_c }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(ab_arr);
            const cs_arr = mlx.mlx_array_new_data(cs_raw.ptr, &[_]c_int{ batch, 3, conv_dim_c }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(cs_arr);
            const cw_arr = mlx.mlx_array_new_data(cw_raw.ptr, &[_]c_int{ conv_dim_c, 4, 1 }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(cw_arr);
            const al_arr = mlx.mlx_array_new_data(al_raw.ptr, &[_]c_int{tc.hv}, 1, .float32);
            defer _ = mlx.mlx_array_free(al_arr);
            const dt_arr = mlx.mlx_array_new_data(dt_raw.ptr, &[_]c_int{tc.hv}, 1, .bfloat16);
            defer _ = mlx.mlx_array_free(dt_arr);
            const nw_arr = mlx.mlx_array_new_data(nw_raw.ptr, &[_]c_int{dv}, 1, .bfloat16);
            defer _ = mlx.mlx_array_free(nw_arr);
            const ssm_arr = mlx.mlx_array_new_data(ssm_raw.ptr, &[_]c_int{ batch, tc.hv, dv, dk }, 4, .bfloat16);
            defer _ = mlx.mlx_array_free(ssm_arr);
            const qs_val = host.bf16Bits(1.0 / 128.0);
            const ks_val = host.bf16Bits(1.0 / @sqrt(128.0));
            const qs_arr = mlx.mlx_array_new_data(&qs_val, &[_]c_int{}, 0, .bfloat16);
            defer _ = mlx.mlx_array_free(qs_arr);
            const ks_arr = mlx.mlx_array_new_data(&ks_val, &[_]c_int{}, 0, .bfloat16);
            defer _ = mlx.mlx_array_free(ks_arr);

            const pw_args = WyPreworkArgs{
                .qkv = qkvz_arr,
                .qkv_off = 0,
                .qkv_stride = qkvz_stride_c,
                .a = ab_arr,
                .a_off = 0,
                .a_stride = ab_stride_c,
                .b = ab_arr,
                .b_off = tc.hv,
                .b_stride = ab_stride_c,
                .A_log = al_arr,
                .dt_bias = dt_arr,
                .conv_state = cs_arr,
                .conv_w = cw_arr,
                .q_scale = qs_arr,
                .k_scale = ks_arr,
                .qk_eps = 1e-6,
                .ssm_in = ssm_arr,
                .hk = tc.hk,
                .hv = tc.hv,
                .out_dtype = .bfloat16,
            };

            var pw = try dispatchPrepPreworkFused(pw_args, batch, tc.s, .bfloat16, st);
            defer pw.deinit();

            // Unfused reference: finishFromPrepMode (serial DV4) + gdnNormGateQuantPrefill
            const unf_v4 = wyV4Enabled();
            const unf_v5 = wyV5Enabled();
            var unf = try finishFromPrepMode(pw.q_bf, pw.k_bf, pw.prep, ssm_arr, batch, tc.s, tc.hk, tc.hv, .bfloat16, .bfloat16, 4, resolveSerialNsg(4), pw.qk_chunk, true, false, null, parAnyEnabled(), wyFastEnabled() or unf_v4 or unf_v5, wyV3Enabled(), unf_v4, unf_v5, false, st);
            defer unf.deinit();
            var qa_ref = try epilogue.gdnNormGateQuantPrefill(unf.y, qkvz_arr, z_off_c, qkvz_stride_c, nw_arr, 1e-6, tc.hv, dv, tc.s, st);
            defer qa_ref.deinit();

            const deqRead = struct {
                fn read(a: std.mem.Allocator, q_arr: mlx.mlx_array, s_arr: mlx.mlx_array, rows: usize, n_blk: usize, cols: usize, stream: mlx.mlx_stream) ![]f64 {
                    var q_i32 = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(q_i32);
                    try mlx.check(mlx.mlx_astype(&q_i32, q_arr, .int32, stream));
                    const ev = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ q_i32, s_arr }, 2);
                    defer _ = mlx.mlx_vector_array_free(ev);
                    try mlx.check(mlx.mlx_eval(ev));
                    const qp = (mlx.mlx_array_data_int32(q_i32) orelse return error.ParityTestFailed)[0 .. rows * cols];
                    const sp = (mlx.mlx_array_data_float32(s_arr) orelse return error.ParityTestFailed)[0 .. n_blk * rows];
                    const out = try a.alloc(f64, rows * cols);
                    for (0..rows) |r| {
                        for (0..n_blk) |bk| {
                            const sc_v: f64 = sp[bk * rows + r];
                            for (0..256) |d| {
                                out[r * cols + bk * 256 + d] = @as(f64, @floatFromInt(qp[r * cols + bk * 256 + d])) * sc_v;
                            }
                        }
                    }
                    return out;
                }
            }.read;

            const cols_u = t_hv_u * dv_u;
            const ref_deq = try deqRead(alloc, qa_ref.q, qa_ref.s, s_u, n_blk_u, cols_u, st);
            defer alloc.free(ref_deq);
            const ref_s = try readAsF32(alloc, unf.ssm_state, t_hv_u * dv_u * dk_u, st);
            defer alloc.free(ref_s);
            const ref_s64 = try alloc.alloc(f64, ref_s.len);
            defer alloc.free(ref_s64);
            for (ref_s, 0..) |val, idx| ref_s64[idx] = val;

            const modes = [_]struct { par: bool, seg: ?c_int, label: []const u8 }{
                .{ .par = false, .seg = null, .label = "serial" },
                .{ .par = true, .seg = 2, .label = "par_G2" },
                .{ .par = true, .seg = 4, .label = "par_G4" },
                .{ .par = true, .seg = 8, .label = "par_G8" },
                .{ .par = true, .seg = 16, .label = "par_G16" },
                .{ .par = true, .seg = 32, .label = "par_G32" },
                .{ .par = true, .seg = 64, .label = "par_G64" },
            };
            for (modes) |md| {
                if (md.par and md.seg != null and md.seg.? != 2 and tc.s < 512) continue;
                if (md.seg != null and md.seg.? == 4 and tc.s < 1024) continue;
                if (md.seg != null and md.seg.? == 16 and !tc.check_par16) continue;
                if (md.seg != null and (md.seg.? == 32 or md.seg.? == 64) and tc.s < 8192) continue;
                const got = try finishQuantFromPrepMode(pw.q_bf, pw.k_bf, pw.prep, ssm_arr, qkvz_arr, nw_arr, z_off_c, qkvz_stride_c, 1e-6, batch, tc.s, tc.hk, tc.hv, pw.qk_chunk, true, .bfloat16, .bfloat16, .bfloat16, md.par, md.seg, parAnyEnabled(), fuseNgqV2Enabled(), st);
                defer {
                    _ = mlx.mlx_array_free(got.q);
                    _ = mlx.mlx_array_free(got.s);
                    _ = mlx.mlx_array_free(got.ssm_state);
                }

                const got_deq = try deqRead(alloc, got.q, got.s, s_u, n_blk_u, cols_u, st);
                defer alloc.free(got_deq);
                var dot: f64 = 0.0;
                var na: f64 = 0.0;
                var nb: f64 = 0.0;
                for (got_deq, ref_deq) |gv, rv| {
                    dot += gv * rv;
                    na += gv * gv;
                    nb += rv * rv;
                }
                const cos_deq = dot / (@sqrt(na * nb) + 1e-30);
                const got_s = try readAsF32(alloc, got.ssm_state, t_hv_u * dv_u * dk_u, st);
                defer alloc.free(got_s);
                const ms = checkMetrics(got_s, ref_s64);
                if (cos_deq < 0.99999 or ms.cos < 0.99999) {
                    std.debug.print("gpu-nax gdn_chunk FUSE_NGQ {s} S={d} hk={d} hv={d}: cos_deq={d:.7} cos_s={d:.7} -> FAIL\n", .{ md.label, tc.s, tc.hk, tc.hv, cos_deq, ms.cos });
                    return error.ParityTestFailed;
                }

                // Also verify FUSE_NGQ_V2 explicitly (even when TNX_GDN_FUSE_NGQ_V2=0 by default)
                if (!fuseNgqV2Enabled() and (tc.s == 1024 or tc.s == 8192) and (!md.par or md.seg == null or md.seg.? == 2 or md.seg.? == 8 or md.seg.? == 16 or md.seg.? == 32 or md.seg.? == 64)) {
                    const got_v2 = try finishQuantFromPrepMode(pw.q_bf, pw.k_bf, pw.prep, ssm_arr, qkvz_arr, nw_arr, z_off_c, qkvz_stride_c, 1e-6, batch, tc.s, tc.hk, tc.hv, pw.qk_chunk, true, .bfloat16, .bfloat16, .bfloat16, md.par, md.seg, parAnyEnabled(), true, st);
                    defer {
                        _ = mlx.mlx_array_free(got_v2.q);
                        _ = mlx.mlx_array_free(got_v2.s);
                        _ = mlx.mlx_array_free(got_v2.ssm_state);
                    }
                    const got_v2_deq = try deqRead(alloc, got_v2.q, got_v2.s, s_u, n_blk_u, cols_u, st);
                    defer alloc.free(got_v2_deq);
                    var dot2: f64 = 0.0;
                    var na2: f64 = 0.0;
                    var nb2: f64 = 0.0;
                    for (got_v2_deq, ref_deq) |gv, rv| {
                        dot2 += gv * rv;
                        na2 += gv * gv;
                        nb2 += rv * rv;
                    }
                    const cos_v2 = dot2 / (@sqrt(na2 * nb2) + 1e-30);
                    const got_v2_s = try readAsF32(alloc, got_v2.ssm_state, t_hv_u * dv_u * dk_u, st);
                    defer alloc.free(got_v2_s);
                    const ms2 = checkMetrics(got_v2_s, ref_s64);
                    if (cos_v2 < 0.99999 or ms2.cos < 0.99999) {
                        std.debug.print("gpu-nax gdn_chunk FUSE_NGQ_V2 {s} S={d} hk={d} hv={d}: cos_deq={d:.7} cos_s={d:.7} -> FAIL\n", .{ md.label, tc.s, tc.hk, tc.hv, cos_v2, ms2.cos });
                        return error.ParityTestFailed;
                    }
                }
                _ = t_hk_u;
                _ = z_off_u;
            }
        }
    }

    std.debug.print("gpu-nax gdn_chunk: WY prefill + FUSE_NGQ parity (serial + G8 + G16; S=128..8192; cos >= 0.99999) -> ok\n", .{});

    // Verify TNX_GDN_PAR_ANY non-divisible n_chunks parity (S=1216 n_chunks=19 G=8,16; S=17724 n_chunks=277 G=16,32,64)
    {
        const epilogue_pa = @import("epilogue.zig");
        const pa_deqRead = struct {
            fn read(a: std.mem.Allocator, q_arr: mlx.mlx_array, s_arr: mlx.mlx_array, rows: usize, n_blk: usize, cols: usize, stream: mlx.mlx_stream) ![]f64 {
                var q_i32 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(q_i32);
                try mlx.check(mlx.mlx_astype(&q_i32, q_arr, .int32, stream));
                const ev = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ q_i32, s_arr }, 2);
                defer _ = mlx.mlx_vector_array_free(ev);
                try mlx.check(mlx.mlx_eval(ev));
                const qp = (mlx.mlx_array_data_int32(q_i32) orelse return error.ParityTestFailed)[0 .. rows * cols];
                const sp = (mlx.mlx_array_data_float32(s_arr) orelse return error.ParityTestFailed)[0 .. n_blk * rows];
                const out = try a.alloc(f64, rows * cols);
                for (0..rows) |r| {
                    for (0..n_blk) |bk| {
                        const sc_v: f64 = sp[bk * rows + r];
                        for (0..256) |d| {
                            out[r * cols + bk * 256 + d] = @as(f64, @floatFromInt(qp[r * cols + bk * 256 + d])) * sc_v;
                        }
                    }
                }
                return out;
            }
        }.read;

        const pa_cases = [_]struct { s: c_int, segs: []const c_int }{
            .{ .s = 19 * 64, .segs = &[_]c_int{ 2, 8, 16 } },
            .{ .s = 17724, .segs = &[_]c_int{ 2, 16, 32, 64 } },
        };
        for (pa_cases) |pa_case| {
            const pa_s_u: usize = @intCast(pa_case.s);
            const pa_conv_dim: c_int = hk * dk * 2 + hv * dv;
            const pa_conv_dim_u: usize = @intCast(pa_conv_dim);
            const pa_qkvz_str: c_int = pa_conv_dim + hv * dv;
            const pa_qkvz_str_u: usize = @intCast(pa_qkvz_str);
            const pa_ab_str: c_int = 2 * hv;
            const pa_ab_str_u: usize = @intCast(pa_ab_str);

            const pa_qkvz = try alloc.alloc(u16, pa_s_u * pa_qkvz_str_u);
            defer alloc.free(pa_qkvz);
            const pa_ab = try alloc.alloc(u16, pa_s_u * pa_ab_str_u);
            defer alloc.free(pa_ab);
            const pa_cs = try alloc.alloc(u16, 3 * pa_conv_dim_u);
            defer alloc.free(pa_cs);
            const pa_cw = try alloc.alloc(u16, pa_conv_dim_u * 4);
            defer alloc.free(pa_cw);
            const pa_al = try alloc.alloc(f32, hv_u);
            defer alloc.free(pa_al);
            const pa_dt = try alloc.alloc(u16, hv_u);
            defer alloc.free(pa_dt);
            const pa_nw = try alloc.alloc(u16, dv_u);
            defer alloc.free(pa_nw);
            const pa_ssm = try alloc.alloc(u16, hv_u * dv_u * dk_u);
            defer alloc.free(pa_ssm);

            var pa_prng = std.Random.DefaultPrng.init(0x9A11_0000 + pa_s_u);
            const pa_rnd = pa_prng.random();
            for (pa_qkvz) |*p| p.* = host.bf16Bits(pa_rnd.floatNorm(f32) * 0.35);
            for (pa_ab) |*p| p.* = host.bf16Bits(pa_rnd.floatNorm(f32) * 0.45);
            for (pa_cs) |*p| p.* = host.bf16Bits(pa_rnd.floatNorm(f32) * 0.3);
            for (pa_cw) |*p| p.* = host.bf16Bits(pa_rnd.floatNorm(f32) * 0.25);
            for (pa_al) |*p| p.* = -0.8 + 0.6 * pa_rnd.float(f32);
            for (pa_dt) |*p| p.* = host.bf16Bits(pa_rnd.floatNorm(f32) * 0.3);
            for (pa_nw) |*p| p.* = host.bf16Bits(1.0 + pa_rnd.floatNorm(f32) * 0.2);
            for (pa_ssm) |*p| p.* = host.bf16Bits(pa_rnd.floatNorm(f32) * 0.15);

            const pa_qkvz_a = mlx.mlx_array_new_data(pa_qkvz.ptr, &[_]c_int{ batch, pa_case.s, pa_qkvz_str }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(pa_qkvz_a);
            const pa_ab_a = mlx.mlx_array_new_data(pa_ab.ptr, &[_]c_int{ batch, pa_case.s, pa_ab_str }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(pa_ab_a);
            const pa_cs_a = mlx.mlx_array_new_data(pa_cs.ptr, &[_]c_int{ batch, 3, pa_conv_dim }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(pa_cs_a);
            const pa_cw_a = mlx.mlx_array_new_data(pa_cw.ptr, &[_]c_int{ pa_conv_dim, 4, 1 }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(pa_cw_a);
            const pa_al_a = mlx.mlx_array_new_data(pa_al.ptr, &[_]c_int{hv}, 1, .float32);
            defer _ = mlx.mlx_array_free(pa_al_a);
            const pa_dt_a = mlx.mlx_array_new_data(pa_dt.ptr, &[_]c_int{hv}, 1, .bfloat16);
            defer _ = mlx.mlx_array_free(pa_dt_a);
            const pa_nw_a = mlx.mlx_array_new_data(pa_nw.ptr, &[_]c_int{dv}, 1, .bfloat16);
            defer _ = mlx.mlx_array_free(pa_nw_a);
            const pa_ssm_a = mlx.mlx_array_new_data(pa_ssm.ptr, &[_]c_int{ batch, hv, dv, dk }, 4, .bfloat16);
            defer _ = mlx.mlx_array_free(pa_ssm_a);
            const pa_qs = host.bf16Bits(1.0 / 128.0);
            const pa_ks = host.bf16Bits(1.0 / @sqrt(128.0));
            const pa_qs_a = mlx.mlx_array_new_data(&pa_qs, &[_]c_int{}, 0, .bfloat16);
            defer _ = mlx.mlx_array_free(pa_qs_a);
            const pa_ks_a = mlx.mlx_array_new_data(&pa_ks, &[_]c_int{}, 0, .bfloat16);
            defer _ = mlx.mlx_array_free(pa_ks_a);

            const pa_pw_args = WyPreworkArgs{
                .qkv = pa_qkvz_a,
                .qkv_off = 0,
                .qkv_stride = pa_qkvz_str,
                .a = pa_ab_a,
                .a_off = 0,
                .a_stride = pa_ab_str,
                .b = pa_ab_a,
                .b_off = hv,
                .b_stride = pa_ab_str,
                .A_log = pa_al_a,
                .dt_bias = pa_dt_a,
                .conv_state = pa_cs_a,
                .conv_w = pa_cw_a,
                .q_scale = pa_qs_a,
                .k_scale = pa_ks_a,
                .qk_eps = 1e-6,
                .ssm_in = pa_ssm_a,
                .hk = hk,
                .hv = hv,
                .out_dtype = .bfloat16,
            };

            var pa_pw = try dispatchPrepPreworkFused(pa_pw_args, batch, pa_case.s, .bfloat16, st);
            defer pa_pw.deinit();

            var pa_ser = try finishFromPrepMode(pa_pw.q_bf, pa_pw.k_bf, pa_pw.prep, pa_ssm_a, batch, pa_case.s, hk, hv, .bfloat16, .bfloat16, 4, 4, pa_pw.qk_chunk, true, false, null, false, true, false, false, false, false, st);
            defer pa_ser.deinit();
            const pa_ys = try readAsF32(alloc, pa_ser.y, pa_s_u * hv_u * dv_u, st);
            defer alloc.free(pa_ys);
            const pa_ss = try readAsF32(alloc, pa_ser.ssm_state, hv_u * dv_u * dk_u, st);
            defer alloc.free(pa_ss);
            const pa_ys64 = try alloc.alloc(f64, pa_ys.len);
            defer alloc.free(pa_ys64);
            for (pa_ys, 0..) |val, idx| pa_ys64[idx] = val;
            const pa_ss64 = try alloc.alloc(f64, pa_ss.len);
            defer alloc.free(pa_ss64);
            for (pa_ss, 0..) |val, idx| pa_ss64[idx] = val;

            var pa_qa_ref = try epilogue_pa.gdnNormGateQuantPrefill(pa_ser.y, pa_qkvz_a, pa_conv_dim, pa_qkvz_str, pa_nw_a, 1e-6, hv, dv, pa_case.s, st);
            defer pa_qa_ref.deinit();
            const pa_n_blk: usize = @divExact(hv_u, 2);
            const pa_cols: usize = hv_u * dv_u;
            const pa_ref_deq = try pa_deqRead(alloc, pa_qa_ref.q, pa_qa_ref.s, pa_s_u, pa_n_blk, pa_cols, st);
            defer alloc.free(pa_ref_deq);

            for (pa_case.segs) |pa_seg| {
                var pa_out = try finishFromPrepMode(pa_pw.q_bf, pa_pw.k_bf, pa_pw.prep, pa_ssm_a, batch, pa_case.s, hk, hv, .bfloat16, .bfloat16, 2, 8, pa_pw.qk_chunk, true, true, pa_seg, true, true, false, false, false, false, st);
                defer pa_out.deinit();
                const pa_yp = try readAsF32(alloc, pa_out.y, pa_s_u * hv_u * dv_u, st);
                defer alloc.free(pa_yp);
                const pa_sp = try readAsF32(alloc, pa_out.ssm_state, hv_u * dv_u * dk_u, st);
                defer alloc.free(pa_sp);
                const pa_my = checkMetrics(pa_yp, pa_ys64);
                const pa_ms = checkMetrics(pa_sp, pa_ss64);
                if (!pa_my.all_finite or !pa_ms.all_finite or pa_my.cos < 0.99999 or pa_ms.cos < 0.99999 or pa_my.max_abs >= 1e-2 or pa_ms.max_abs >= 1e-2) {
                    std.debug.print("gpu-nax gdn_chunk PAR_ANY S={d} G={d}: cos_y={d:.7} max_y={e:.3} cos_s={d:.7} max_s={e:.3} -> FAIL\n", .{ pa_case.s, pa_seg, pa_my.cos, pa_my.max_abs, pa_ms.cos, pa_ms.max_abs });
                    return error.ParityTestFailed;
                }
                if (pa_seg == 2) {
                    const pa_nc = @divTrunc(pa_case.s + 63, 64);
                    var pa_2a_8 = try dispatchParPass2aDvMode(pa_pw.prep, pa_pw.k_bf, pa_ssm_a, batch, pa_nc, hk, hv, 2, 8, pa_pw.qk_chunk, true, .bfloat16, wyV5Enabled(), st);
                    defer pa_2a_8.deinit();
                    var pa_out_8 = try dispatchParPass2cMode(pa_pw.q_bf, pa_pw.k_bf, pa_pw.prep, pa_ssm_a, pa_2a_8.h_b1, .{ .h_bounds = .{ .ctx = null }, .state_out = .{ .ctx = null } }, batch, pa_case.s, hk, hv, 2, 8, pa_pw.qk_chunk, true, .bfloat16, .bfloat16, true, false, false, false, false, st);
                    defer pa_out_8.deinit();
                    const pa_yp_8 = try readAsF32(alloc, pa_out_8.y, pa_s_u * hv_u * dv_u, st);
                    defer alloc.free(pa_yp_8);
                    const pa_sp_8 = try readAsF32(alloc, pa_out_8.ssm_state, hv_u * dv_u * dk_u, st);
                    defer alloc.free(pa_sp_8);
                    const pa_my_8 = checkMetrics(pa_yp_8, pa_ys64);
                    const pa_ms_8 = checkMetrics(pa_sp_8, pa_ss64);
                    if (!pa_my_8.all_finite or !pa_ms_8.all_finite or pa_my_8.cos < 0.99999 or pa_ms_8.cos < 0.99999 or pa_my_8.max_abs >= 1e-2 or pa_ms_8.max_abs >= 1e-2) {
                        std.debug.print("gpu-nax gdn_chunk PAR_ANY S={d} G=2 DV8: cos_y={d:.7} max_y={e:.3} cos_s={d:.7} max_s={e:.3} -> FAIL\n", .{ pa_case.s, pa_my_8.cos, pa_my_8.max_abs, pa_ms_8.cos, pa_ms_8.max_abs });
                        return error.ParityTestFailed;
                    }
                }

                for ([_]bool{ false, true }) |pa_v2| {
                    const pa_got_q = try finishQuantFromPrepMode(pa_pw.q_bf, pa_pw.k_bf, pa_pw.prep, pa_ssm_a, pa_qkvz_a, pa_nw_a, pa_conv_dim, pa_qkvz_str, 1e-6, batch, pa_case.s, hk, hv, pa_pw.qk_chunk, true, .bfloat16, .bfloat16, .bfloat16, true, pa_seg, true, pa_v2, st);
                    defer {
                        _ = mlx.mlx_array_free(pa_got_q.q);
                        _ = mlx.mlx_array_free(pa_got_q.s);
                        _ = mlx.mlx_array_free(pa_got_q.ssm_state);
                    }
                    const pa_got_deq = try pa_deqRead(alloc, pa_got_q.q, pa_got_q.s, pa_s_u, pa_n_blk, pa_cols, st);
                    defer alloc.free(pa_got_deq);
                    var pa_dot: f64 = 0.0;
                    var pa_na: f64 = 0.0;
                    var pa_nb: f64 = 0.0;
                    for (pa_got_deq, pa_ref_deq) |gv, rv| {
                        pa_dot += gv * rv;
                        pa_na += gv * gv;
                        pa_nb += rv * rv;
                    }
                    const pa_cos_q = pa_dot / (@sqrt(pa_na * pa_nb) + 1e-30);
                    const pa_got_s = try readAsF32(alloc, pa_got_q.ssm_state, hv_u * dv_u * dk_u, st);
                    defer alloc.free(pa_got_s);
                    const pa_msq = checkMetrics(pa_got_s, pa_ss64);
                    if (pa_cos_q < 0.99999 or pa_msq.cos < 0.99999) {
                        std.debug.print("gpu-nax gdn_chunk PAR_ANY NGQ(v2={d}) S={d} G={d}: cos_deq={d:.7} cos_s={d:.7} -> FAIL\n", .{ @intFromBool(pa_v2), pa_case.s, pa_seg, pa_cos_q, pa_msq.cos });
                        return error.ParityTestFailed;
                    }
                }
            }
        }
        std.debug.print("gpu-nax gdn_chunk: PAR_ANY non-divisible parity (S=1216 G=8,16 + S=17724 G=16,32,64; cos >= 0.99999) -> ok\n", .{});
    }

    // Verify MLX_SERVE_QWEN4_GDN_WY_TAIL=1 (S=65, 130, 255, 1279, 1340) & TNX_GDN_WY_V3=1 (S=128, 1340, 8192)
    {
        const epilogue = @import("epilogue.zig");
        for ([_]c_int{ 64, 65, 128, 130, 255, 1279, 1340 }) |seq_len| {
            const s_u: usize = @intCast(seq_len);
            const conv_dim_c: c_int = hk * dk * 2 + hv * dv;
            const conv_dim_u: usize = @intCast(conv_dim_c);
            const z_off_c: c_int = conv_dim_c;
            const qkvz_stride_c: c_int = conv_dim_c + hv * dv;
            const qkvz_stride_u: usize = @intCast(qkvz_stride_c);
            const ab_stride_c: c_int = 2 * hv;
            const ab_stride_u: usize = @intCast(ab_stride_c);

            const qkvz_raw = try alloc.alloc(u16, s_u * qkvz_stride_u);
            defer alloc.free(qkvz_raw);
            const ab_raw = try alloc.alloc(u16, s_u * ab_stride_u);
            defer alloc.free(ab_raw);
            const cs_raw = try alloc.alloc(u16, 3 * conv_dim_u);
            defer alloc.free(cs_raw);
            const cw_raw = try alloc.alloc(u16, conv_dim_u * 4);
            defer alloc.free(cw_raw);
            const al_raw = try alloc.alloc(f32, hv_u);
            defer alloc.free(al_raw);
            const dt_raw = try alloc.alloc(u16, hv_u);
            defer alloc.free(dt_raw);
            const nw_raw = try alloc.alloc(u16, dv_u);
            defer alloc.free(nw_raw);
            const ssm_raw = try alloc.alloc(u16, hv_u * dv_u * dk_u);
            defer alloc.free(ssm_raw);

            var prng = std.Random.DefaultPrng.init(0x7A11_0000 + s_u);
            const rnd = prng.random();
            for (qkvz_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.35);
            for (ab_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.45);
            for (cs_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.3);
            for (cw_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.25);
            for (al_raw) |*p| p.* = -0.8 + 0.6 * rnd.float(f32);
            for (dt_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.3);
            for (nw_raw) |*p| p.* = host.bf16Bits(1.0 + rnd.floatNorm(f32) * 0.2);
            for (ssm_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.15);

            const qkvz_arr = mlx.mlx_array_new_data(qkvz_raw.ptr, &[_]c_int{ batch, seq_len, qkvz_stride_c }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(qkvz_arr);
            const ab_arr = mlx.mlx_array_new_data(ab_raw.ptr, &[_]c_int{ batch, seq_len, ab_stride_c }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(ab_arr);
            const cs_arr = mlx.mlx_array_new_data(cs_raw.ptr, &[_]c_int{ batch, 3, conv_dim_c }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(cs_arr);
            const cw_arr = mlx.mlx_array_new_data(cw_raw.ptr, &[_]c_int{ conv_dim_c, 4, 1 }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(cw_arr);
            const al_arr = mlx.mlx_array_new_data(al_raw.ptr, &[_]c_int{hv}, 1, .float32);
            defer _ = mlx.mlx_array_free(al_arr);
            const dt_arr = mlx.mlx_array_new_data(dt_raw.ptr, &[_]c_int{hv}, 1, .bfloat16);
            defer _ = mlx.mlx_array_free(dt_arr);
            const nw_arr = mlx.mlx_array_new_data(nw_raw.ptr, &[_]c_int{dv}, 1, .bfloat16);
            defer _ = mlx.mlx_array_free(nw_arr);
            const ssm_arr = mlx.mlx_array_new_data(ssm_raw.ptr, &[_]c_int{ batch, hv, dv, dk }, 4, .bfloat16);
            defer _ = mlx.mlx_array_free(ssm_arr);
            const qs_val = host.bf16Bits(1.0 / 128.0);
            const ks_val = host.bf16Bits(1.0 / @sqrt(128.0));
            const qs_arr = mlx.mlx_array_new_data(&qs_val, &[_]c_int{}, 0, .bfloat16);
            defer _ = mlx.mlx_array_free(qs_arr);
            const ks_arr = mlx.mlx_array_new_data(&ks_val, &[_]c_int{}, 0, .bfloat16);
            defer _ = mlx.mlx_array_free(ks_arr);

            const pre_ref = (try sdk.blocks.gdn.decode_fused.gdnPreworkFused(st, .{
                .qkv = qkvz_arr,
                .qkv_off = 0,
                .qkv_stride = qkvz_stride_c,
                .b = ab_arr,
                .b_off = hv,
                .b_stride = ab_stride_c,
                .a = ab_arr,
                .a_off = 0,
                .a_stride = ab_stride_c,
                .A_log = al_arr,
                .dt_bias = dt_arr,
                .conv_state = cs_arr,
                .conv_w = cw_arr,
                .q_scale = qs_arr,
                .k_scale = ks_arr,
                .qk_eps = 1e-6,
                .hk = hk,
                .hv = hv,
                .dk = dk,
                .dv = dv,
                .seq = seq_len,
                .batch = batch,
                .gate = true,
                .g_dtype = .float32,
            })) orelse return error.ParityTestFailed;
            defer {
                _ = mlx.mlx_array_free(pre_ref.q);
                _ = mlx.mlx_array_free(pre_ref.k);
                _ = mlx.mlx_array_free(pre_ref.v);
                _ = mlx.mlx_array_free(pre_ref.conv_state);
                _ = mlx.mlx_array_free(pre_ref.g);
                _ = mlx.mlx_array_free(pre_ref.beta);
            }

            const q_f32 = try readAsF32(alloc, pre_ref.q, s_u * hk_u * dk_u, st);
            defer alloc.free(q_f32);
            const k_f32 = try readAsF32(alloc, pre_ref.k, s_u * hk_u * dk_u, st);
            defer alloc.free(k_f32);
            const v_f32 = try readAsF32(alloc, pre_ref.v, s_u * hv_u * dv_u, st);
            defer alloc.free(v_f32);
            const g_f32 = try readAsF32(alloc, pre_ref.g, s_u * hv_u, st);
            defer alloc.free(g_f32);
            const bt_f32 = try readAsF32(alloc, pre_ref.beta, s_u * hv_u, st);
            defer alloc.free(bt_f32);
            const cr_f32 = try readAsF32(alloc, pre_ref.conv_state, 3 * conv_dim_u, st);
            defer alloc.free(cr_f32);

            const y_ref = try alloc.alloc(f64, s_u * hv_u * dv_u);
            defer alloc.free(y_ref);
            const h_ref = try alloc.alloc(f64, hv_u * dv_u * dk_u);
            defer alloc.free(h_ref);
            for (ssm_raw, 0..) |bval, idx| h_ref[idx] = host.bf16Value(bval);
            const cr64 = try alloc.alloc(f64, cr_f32.len);
            defer alloc.free(cr64);
            for (cr_f32, 0..) |val, idx| cr64[idx] = val;

            const gqa = hv_u / hk_u;
            for (0..hv_u) |h| {
                const kh = h / gqa;
                const h_off = h * dv_u * dk_u;
                for (0..s_u) |t| {
                    const g_val: f64 = g_f32[t * hv_u + h];
                    const b_val: f64 = bt_f32[t * hv_u + h];
                    const qk_off = (t * hk_u + kh) * dk_u;
                    const vy_off = (t * hv_u + h) * dv_u;
                    for (0..dv_u) |i| {
                        var pred: f64 = 0.0;
                        for (0..dk_u) |j| {
                            const h_dec = h_ref[h_off + i * dk_u + j] * g_val;
                            h_ref[h_off + i * dk_u + j] = h_dec;
                            pred += h_dec * @as(f64, k_f32[qk_off + j]);
                        }
                        const delta = (@as(f64, v_f32[vy_off + i]) - pred) * b_val;
                        var out_acc: f64 = 0.0;
                        for (0..dk_u) |j| {
                            const h_new = h_ref[h_off + i * dk_u + j] + delta * @as(f64, k_f32[qk_off + j]);
                            h_ref[h_off + i * dk_u + j] = h_new;
                            out_acc += h_new * @as(f64, q_f32[qk_off + j]);
                        }
                        y_ref[vy_off + i] = out_acc;
                    }
                }
            }

            const pw_args = WyPreworkArgs{
                .qkv = qkvz_arr,
                .qkv_off = 0,
                .qkv_stride = qkvz_stride_c,
                .a = ab_arr,
                .a_off = 0,
                .a_stride = ab_stride_c,
                .b = ab_arr,
                .b_off = hv,
                .b_stride = ab_stride_c,
                .A_log = al_arr,
                .dt_bias = dt_arr,
                .conv_state = cs_arr,
                .conv_w = cw_arr,
                .q_scale = qs_arr,
                .k_scale = ks_arr,
                .qk_eps = 1e-6,
                .ssm_in = ssm_arr,
                .hk = hk,
                .hv = hv,
                .out_dtype = .bfloat16,
            };

            // Verify FAST (v3=false, v5=false), WY_V3 (v3=true), WY_V5 (v5=true), and WY_STEP2_NAX (step2_nax=true) across prework and standalone tail paths.
            for ([_]struct { v3: bool, v5: bool, step2_nax: bool, dv: c_int }{
                .{ .v3 = false, .v5 = false, .step2_nax = false, .dv = 8 },
                .{ .v3 = false, .v5 = true, .step2_nax = false, .dv = 8 },
                .{ .v3 = true, .v5 = false, .step2_nax = false, .dv = 4 },
                .{ .v3 = true, .v5 = false, .step2_nax = false, .dv = 8 },
                .{ .v3 = false, .v5 = false, .step2_nax = true, .dv = 8 },
            }) |cfg_t| {
                if (cfg_t.step2_nax and seq_len != 64 and seq_len != 65 and seq_len != 1340) continue;
                if (seq_len == 64 and !cfg_t.step2_nax) continue;
                if (seq_len != 1340 and seq_len != 128 and cfg_t.v3 and cfg_t.dv == 4) continue;
                var wy_pw = (try gdnChunkWyPreworkPrefillMode(pw_args, true, true, cfg_t.v3, false, cfg_t.v5, false, cfg_t.step2_nax, cfg_t.dv, null, st)) orelse return error.ParityTestFailed;
                defer wy_pw.deinit();

                const yp = try readAsF32(alloc, wy_pw.y, s_u * hv_u * dv_u, st);
                defer alloc.free(yp);
                const sp = try readAsF32(alloc, wy_pw.ssm_state, hv_u * dv_u * dk_u, st);
                defer alloc.free(sp);
                const cp = try readAsF32(alloc, wy_pw.conv_state, 3 * conv_dim_u, st);
                defer alloc.free(cp);
                const my = checkMetrics(yp, y_ref);
                const ms = checkMetrics(sp, h_ref);
                const mc = checkMetrics(cp, cr64);
                const cos_lim: f64 = if (cfg_t.v5 or cfg_t.step2_nax) 0.9999 else 0.99999;
                if (!my.all_finite or !ms.all_finite or !mc.all_finite or my.cos < cos_lim or ms.cos < cos_lim or my.max_abs >= 1e-2 or ms.max_abs >= 1e-2 or mc.cos < 0.999999 or mc.max_abs > 0.0) {
                    std.debug.print("gpu-nax gdn_chunk tail+v3+v5+step2nax prework S={d} v3={d} v5={d} s2n={d} dv={d}: cos_y={d:.7} max_y={e:.3} cos_s={d:.7} max_s={e:.3} max_c={e:.3} -> FAIL\n", .{ seq_len, @intFromBool(cfg_t.v3), @intFromBool(cfg_t.v5), @intFromBool(cfg_t.step2_nax), cfg_t.dv, my.cos, my.max_abs, ms.cos, ms.max_abs, mc.max_abs });
                    return error.ParityTestFailed;
                }

                var wy_np = try gdnChunkWyPrefillInternalMode(pre_ref.q, pre_ref.k, pre_ref.v, pre_ref.g, pre_ref.beta, ssm_arr, .bfloat16, cfg_t.dv, 4, false, true, true, cfg_t.v3, false, cfg_t.v5, false, cfg_t.step2_nax, st);
                defer wy_np.deinit();
                const ynp = try readAsF32(alloc, wy_np.y, s_u * hv_u * dv_u, st);
                defer alloc.free(ynp);
                const snp = try readAsF32(alloc, wy_np.ssm_state, hv_u * dv_u * dk_u, st);
                defer alloc.free(snp);
                const myn = checkMetrics(ynp, y_ref);
                const msn = checkMetrics(snp, h_ref);
                if (!myn.all_finite or !msn.all_finite or myn.cos < cos_lim or msn.cos < cos_lim or myn.max_abs >= 1e-2 or msn.max_abs >= 1e-2) {
                    std.debug.print("gpu-nax gdn_chunk tail+v3+v5+step2nax nopw S={d} v3={d} v5={d} s2n={d} dv={d}: cos_y={d:.7} max_y={e:.3} cos_s={d:.7} max_s={e:.3} -> FAIL\n", .{ seq_len, @intFromBool(cfg_t.v3), @intFromBool(cfg_t.v5), @intFromBool(cfg_t.step2_nax), cfg_t.dv, myn.cos, myn.max_abs, msn.cos, msn.max_abs });
                    return error.ParityTestFailed;
                }
            }

            if (seq_len == 130 or seq_len == 1340) {
                var wy_ref_u = (try gdnChunkWyPreworkPrefillMode(pw_args, true, true, false, false, false, false, false, 8, null, st)) orelse return error.ParityTestFailed;
                defer wy_ref_u.deinit();
                var qa_ref = try epilogue.gdnNormGateQuantPrefill(wy_ref_u.y, qkvz_arr, z_off_c, qkvz_stride_c, nw_arr, 1e-6, hv, dv, seq_len, st);
                defer qa_ref.deinit();
                var wy_q = (try gdnChunkWyPreworkQuantPrefillMode(pw_args, qkvz_arr, z_off_c, qkvz_stride_c, nw_arr, 1e-6, true, true, false, false, false, false, false, st)) orelse return error.ParityTestFailed;
                defer wy_q.deinit();

                const n_blk_u: usize = @divExact(hv_u, 2);
                const cols_u: usize = hv_u * dv_u;
                const deqTail = struct {
                    fn read(a: std.mem.Allocator, q_a: mlx.mlx_array, s_a: mlx.mlx_array, rows: usize, n_blk: usize, cols: usize, stream: mlx.mlx_stream) ![]f64 {
                        var q_i32 = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(q_i32);
                        try mlx.check(mlx.mlx_astype(&q_i32, q_a, .int32, stream));
                        const ev = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ q_i32, s_a }, 2);
                        defer _ = mlx.mlx_vector_array_free(ev);
                        try mlx.check(mlx.mlx_eval(ev));
                        const qp = (mlx.mlx_array_data_int32(q_i32) orelse return error.ParityTestFailed)[0 .. rows * cols];
                        const sp = (mlx.mlx_array_data_float32(s_a) orelse return error.ParityTestFailed)[0 .. n_blk * rows];
                        const out = try a.alloc(f64, rows * cols);
                        for (0..rows) |r| {
                            for (0..n_blk) |bk| {
                                const sc_v: f64 = sp[bk * rows + r];
                                for (0..256) |d| out[r * cols + bk * 256 + d] = @as(f64, @floatFromInt(qp[r * cols + bk * 256 + d])) * sc_v;
                            }
                        }
                        return out;
                    }
                }.read;

                const ref_deq = try deqTail(alloc, qa_ref.q, qa_ref.s, s_u, n_blk_u, cols_u, st);
                defer alloc.free(ref_deq);
                const got_deq = try deqTail(alloc, wy_q.y_q, wy_q.y_s, s_u, n_blk_u, cols_u, st);
                defer alloc.free(got_deq);
                var dot: f64 = 0.0;
                var na: f64 = 0.0;
                var nb: f64 = 0.0;
                for (got_deq, ref_deq) |gv, rv| {
                    dot += gv * rv;
                    na += gv * gv;
                    nb += rv * rv;
                }
                const cos_deq = dot / (@sqrt(na * nb) + 1e-30);
                const sq_got = try readAsF32(alloc, wy_q.ssm_state, hv_u * dv_u * dk_u, st);
                defer alloc.free(sq_got);
                const msq = checkMetrics(sq_got, h_ref);
                if (cos_deq < 0.99999 or msq.cos < 0.99999) {
                    std.debug.print("gpu-nax gdn_chunk tail NGQ S={d}: cos_deq={d:.7} cos_s={d:.7} -> FAIL\n", .{ seq_len, cos_deq, msq.cos });
                    return error.ParityTestFailed;
                }
            }
        }

        // Verify TNX_GDN_WY_V3=1 parity at S=8192 (hk=16, hv=32; PREWORK=0 & PREWORK=1, DV=4 & DV=8)
        {
            const s8: c_int = 8192;
            const s8_u: usize = @intCast(s8);
            const hk8: c_int = 16;
            const hv8: c_int = 32;
            const hk8_u: usize = @intCast(hk8);
            const hv8_u: usize = @intCast(hv8);
            const conv_dim8: c_int = hk8 * dk * 2 + hv8 * dv;
            const conv_dim8_u: usize = @intCast(conv_dim8);
            const qkv_str8: c_int = conv_dim8 + hv8 * dv;

            const qkv8_raw = try alloc.alloc(u16, s8_u * @as(usize, @intCast(qkv_str8)));
            defer alloc.free(qkv8_raw);
            const ab8_raw = try alloc.alloc(u16, s8_u * hv8_u * 2);
            defer alloc.free(ab8_raw);
            const cs8_raw = try alloc.alloc(u16, 3 * conv_dim8_u);
            defer alloc.free(cs8_raw);
            const cw8_raw = try alloc.alloc(u16, conv_dim8_u * 4);
            defer alloc.free(cw8_raw);
            const al8_raw = try alloc.alloc(f32, hv8_u);
            defer alloc.free(al8_raw);
            const dt8_raw = try alloc.alloc(u16, hv8_u);
            defer alloc.free(dt8_raw);
            const ssm8_raw = try alloc.alloc(u16, hv8_u * dv_u * dk_u);
            defer alloc.free(ssm8_raw);

            var prng8 = std.Random.DefaultPrng.init(0xD3_8192);
            const rnd8 = prng8.random();
            for (qkv8_raw) |*p| p.* = host.bf16Bits(rnd8.floatNorm(f32) * 0.35);
            for (ab8_raw) |*p| p.* = host.bf16Bits(rnd8.floatNorm(f32) * 0.45);
            for (cs8_raw) |*p| p.* = host.bf16Bits(rnd8.floatNorm(f32) * 0.3);
            for (cw8_raw) |*p| p.* = host.bf16Bits(rnd8.floatNorm(f32) * 0.25);
            for (al8_raw) |*p| p.* = -0.8 + 0.6 * rnd8.float(f32);
            for (dt8_raw) |*p| p.* = host.bf16Bits(rnd8.floatNorm(f32) * 0.3);
            for (ssm8_raw) |*p| p.* = host.bf16Bits(rnd8.floatNorm(f32) * 0.15);

            const qkv8_a = mlx.mlx_array_new_data(qkv8_raw.ptr, &[_]c_int{ batch, s8, qkv_str8 }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(qkv8_a);
            const ab8_a = mlx.mlx_array_new_data(ab8_raw.ptr, &[_]c_int{ batch, s8, hv8 * 2 }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(ab8_a);
            const cs8_a = mlx.mlx_array_new_data(cs8_raw.ptr, &[_]c_int{ batch, 3, conv_dim8 }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(cs8_a);
            const cw8_a = mlx.mlx_array_new_data(cw8_raw.ptr, &[_]c_int{ conv_dim8, 4, 1 }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(cw8_a);
            const al8_a = mlx.mlx_array_new_data(al8_raw.ptr, &[_]c_int{hv8}, 1, .float32);
            defer _ = mlx.mlx_array_free(al8_a);
            const dt8_a = mlx.mlx_array_new_data(dt8_raw.ptr, &[_]c_int{hv8}, 1, .bfloat16);
            defer _ = mlx.mlx_array_free(dt8_a);
            const ssm8_a = mlx.mlx_array_new_data(ssm8_raw.ptr, &[_]c_int{ batch, hv8, dv, dk }, 4, .bfloat16);
            defer _ = mlx.mlx_array_free(ssm8_a);
            const qs_val = host.bf16Bits(1.0 / 128.0);
            const ks_val = host.bf16Bits(1.0 / @sqrt(128.0));
            const qs_a = mlx.mlx_array_new_data(&qs_val, &[_]c_int{}, 0, .bfloat16);
            defer _ = mlx.mlx_array_free(qs_a);
            const ks_a = mlx.mlx_array_new_data(&ks_val, &[_]c_int{}, 0, .bfloat16);
            defer _ = mlx.mlx_array_free(ks_a);

            const pw8_args = WyPreworkArgs{
                .qkv = qkv8_a,
                .qkv_off = 0,
                .qkv_stride = qkv_str8,
                .a = ab8_a,
                .a_off = 0,
                .a_stride = hv8 * 2,
                .b = ab8_a,
                .b_off = hv8,
                .b_stride = hv8 * 2,
                .A_log = al8_a,
                .dt_bias = dt8_a,
                .conv_state = cs8_a,
                .conv_w = cw8_a,
                .q_scale = qs_a,
                .k_scale = ks_a,
                .qk_eps = 1e-6,
                .ssm_in = ssm8_a,
                .hk = hk8,
                .hv = hv8,
                .out_dtype = .bfloat16,
            };

            var ref8 = (try gdnChunkWyPreworkPrefillMode(pw8_args, false, true, false, false, false, false, false, 8, null, st)) orelse return error.ParityTestFailed;
            defer ref8.deinit();
            const yr8_f32 = try readAsF32(alloc, ref8.y, s8_u * hv8_u * dv_u, st);
            defer alloc.free(yr8_f32);
            const sr8_f32 = try readAsF32(alloc, ref8.ssm_state, hv8_u * dv_u * dk_u, st);
            defer alloc.free(sr8_f32);
            const cr8_f32 = try readAsF32(alloc, ref8.conv_state, 3 * conv_dim8_u, st);
            defer alloc.free(cr8_f32);
            const yr8 = try alloc.alloc(f64, yr8_f32.len);
            defer alloc.free(yr8);
            for (yr8_f32, 0..) |val, idx| yr8[idx] = val;
            const sr8 = try alloc.alloc(f64, sr8_f32.len);
            defer alloc.free(sr8);
            for (sr8_f32, 0..) |val, idx| sr8[idx] = val;
            const cr8 = try alloc.alloc(f64, cr8_f32.len);
            defer alloc.free(cr8);
            for (cr8_f32, 0..) |val, idx| cr8[idx] = val;

            // Verify TNX_GDN_WY_STEP2_NAX=1 parity at S=8192 (hk=16, hv=32, serial DV=8 and PAR)
            {
                for ([_]?c_int{ 8, null }) |dv_opt| {
                    var s2_8 = (try gdnChunkWyPreworkPrefillMode(pw8_args, false, true, false, false, false, false, true, dv_opt, null, st)) orelse return error.ParityTestFailed;
                    defer s2_8.deinit();
                    const ys2 = try readAsF32(alloc, s2_8.y, s8_u * hv8_u * dv_u, st);
                    defer alloc.free(ys2);
                    const ss2 = try readAsF32(alloc, s2_8.ssm_state, hv8_u * dv_u * dk_u, st);
                    defer alloc.free(ss2);
                    const cs2 = try readAsF32(alloc, s2_8.conv_state, 3 * conv_dim8_u, st);
                    defer alloc.free(cs2);
                    const mys2 = checkMetrics(ys2, yr8);
                    const mss2 = checkMetrics(ss2, sr8);
                    const mcs2 = checkMetrics(cs2, cr8);
                    if (!mys2.all_finite or !mss2.all_finite or !mcs2.all_finite or mys2.cos < 0.9999 or mss2.cos < 0.9999 or mcs2.max_abs > 0.0) {
                        std.debug.print("gpu-nax gdn_chunk WY_STEP2_NAX S=8192 dv={?d}: cos_y={d:.7} cos_s={d:.7} max_c={e:.3} -> FAIL\n", .{ dv_opt, mys2.cos, mss2.cos, mcs2.max_abs });
                        return error.ParityTestFailed;
                    }
                }
            }

            // Verify TNX_GDN_WY_V5=1 parity at S=8192 (hk=16, hv=32, serial DV=8 and PAR)
            {
                var v5_8 = (try gdnChunkWyPreworkPrefillMode(pw8_args, false, true, false, false, true, false, false, 8, null, st)) orelse return error.ParityTestFailed;
                defer v5_8.deinit();
                const yv5 = try readAsF32(alloc, v5_8.y, s8_u * hv8_u * dv_u, st);
                defer alloc.free(yv5);
                const sv5 = try readAsF32(alloc, v5_8.ssm_state, hv8_u * dv_u * dk_u, st);
                defer alloc.free(sv5);
                const my5 = checkMetrics(yv5, yr8);
                const ms5 = checkMetrics(sv5, sr8);
                if (!my5.all_finite or !ms5.all_finite or my5.cos < 0.9999 or ms5.cos < 0.9999 or my5.max_abs >= 1e-2 or ms5.max_abs >= 1e-2) {
                    std.debug.print("gpu-nax gdn_chunk WY_V5 S=8192 dv=8: cos_y={d:.7} max_y={e:.3} cos_s={d:.7} max_s={e:.3} -> FAIL\n", .{ my5.cos, my5.max_abs, ms5.cos, ms5.max_abs });
                    return error.ParityTestFailed;
                }

                var v5_par = (try gdnChunkWyPreworkPrefillMode(pw8_args, false, true, false, false, true, false, false, null, null, st)) orelse return error.ParityTestFailed;
                defer v5_par.deinit();
                const yv5p = try readAsF32(alloc, v5_par.y, s8_u * hv8_u * dv_u, st);
                defer alloc.free(yv5p);
                const sv5p = try readAsF32(alloc, v5_par.ssm_state, hv8_u * dv_u * dk_u, st);
                defer alloc.free(sv5p);
                const my5p = checkMetrics(yv5p, yr8);
                const ms5p = checkMetrics(sv5p, sr8);
                if (!my5p.all_finite or !ms5p.all_finite or my5p.cos < 0.9999 or ms5p.cos < 0.9999 or my5p.max_abs >= 1e-2 or ms5p.max_abs >= 1e-2) {
                    std.debug.print("gpu-nax gdn_chunk WY_V5 S=8192 par: cos_y={d:.7} max_y={e:.3} cos_s={d:.7} max_s={e:.3} -> FAIL\n", .{ my5p.cos, my5p.max_abs, ms5p.cos, ms5p.max_abs });
                    return error.ParityTestFailed;
                }
            }

            for ([_]c_int{ 4, 8 }) |dv8| {
                var v3_8 = (try gdnChunkWyPreworkPrefillMode(pw8_args, false, true, true, false, false, false, false, dv8, null, st)) orelse return error.ParityTestFailed;
                defer v3_8.deinit();
                const yv3 = try readAsF32(alloc, v3_8.y, s8_u * hv8_u * dv_u, st);
                defer alloc.free(yv3);
                const sv3 = try readAsF32(alloc, v3_8.ssm_state, hv8_u * dv_u * dk_u, st);
                defer alloc.free(sv3);
                const my8 = checkMetrics(yv3, yr8);
                const ms8 = checkMetrics(sv3, sr8);
                if (my8.cos < 0.99999 or ms8.cos < 0.99999 or my8.max_abs >= 1e-2 or ms8.max_abs >= 1e-2) {
                    std.debug.print("gpu-nax gdn_chunk WY_V3 S=8192 dv={d}: cos_y={d:.7} max_y={e:.3} cos_s={d:.7} max_s={e:.3} -> FAIL\n", .{ dv8, my8.cos, my8.max_abs, ms8.cos, ms8.max_abs });
                    return error.ParityTestFailed;
                }
            }

            // Verify TNX_GDN_WY_V4=1 parity at S=8192 (DV=4 NSG=4, DV=4 NSG=8, DV=8 NSG=4) + FUSE_NGQ + zero-materialization init
            for ([_]struct { dv: c_int, nsg: c_int }{
                .{ .dv = 4, .nsg = 4 },
                .{ .dv = 4, .nsg = 8 },
                .{ .dv = 8, .nsg = 4 },
            }) |v4_cfg| {
                var v4_8 = (try gdnChunkWyPreworkPrefillMode(pw8_args, false, true, false, true, false, false, false, v4_cfg.dv, v4_cfg.nsg, st)) orelse return error.ParityTestFailed;
                defer v4_8.deinit();
                const yv4 = try readAsF32(alloc, v4_8.y, s8_u * hv8_u * dv_u, st);
                defer alloc.free(yv4);
                const sv4 = try readAsF32(alloc, v4_8.ssm_state, hv8_u * dv_u * dk_u, st);
                defer alloc.free(sv4);
                const my4 = checkMetrics(yv4, yr8);
                const ms4 = checkMetrics(sv4, sr8);
                if (my4.cos < 0.99999 or ms4.cos < 0.99999 or my4.max_abs >= 1e-2 or ms4.max_abs >= 1e-2) {
                    std.debug.print("gpu-nax gdn_chunk WY_V4 S=8192 dv={d} nsg={d}: cos_y={d:.7} max_y={e:.3} cos_s={d:.7} max_s={e:.3} -> FAIL\n", .{ v4_cfg.dv, v4_cfg.nsg, my4.cos, my4.max_abs, ms4.cos, ms4.max_abs });
                    return error.ParityTestFailed;
                }
            }
            {
                const epi_mod = @import("epilogue.zig");
                const nw8_raw = try alloc.alloc(u16, dv_u);
                defer alloc.free(nw8_raw);
                @memset(nw8_raw, host.bf16Bits(1.0));
                const nw8_a = mlx.mlx_array_new_data(nw8_raw.ptr, &[_]c_int{dv}, 1, .bfloat16);
                defer _ = mlx.mlx_array_free(nw8_a);
                var qa8_ref = try epi_mod.gdnNormGateQuantPrefill(ref8.y, qkv8_a, conv_dim8, qkv_str8, nw8_a, 1e-6, hv8, dv, s8, st);
                defer qa8_ref.deinit();
                var v4_ngq = (try gdnChunkWyPreworkQuantPrefillMode(pw8_args, qkv8_a, conv_dim8, qkv_str8, nw8_a, 1e-6, false, true, false, true, false, false, false, st)) orelse return error.ParityTestFailed;
                defer v4_ngq.deinit();
                const deq8 = struct {
                    fn read(a: std.mem.Allocator, q_a: mlx.mlx_array, s_a: mlx.mlx_array, rows: usize, n_blk: usize, cols: usize, stream: mlx.mlx_stream) ![]f64 {
                        var q_i32 = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(q_i32);
                        try mlx.check(mlx.mlx_astype(&q_i32, q_a, .int32, stream));
                        const ev = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ q_i32, s_a }, 2);
                        defer _ = mlx.mlx_vector_array_free(ev);
                        try mlx.check(mlx.mlx_eval(ev));
                        const qp = (mlx.mlx_array_data_int32(q_i32) orelse return error.ParityTestFailed)[0 .. rows * cols];
                        const sp = (mlx.mlx_array_data_float32(s_a) orelse return error.ParityTestFailed)[0 .. n_blk * rows];
                        const out = try a.alloc(f64, rows * cols);
                        for (0..rows) |r| {
                            for (0..n_blk) |bk| {
                                const sc_v: f64 = sp[bk * rows + r];
                                for (0..256) |d| out[r * cols + bk * 256 + d] = @as(f64, @floatFromInt(qp[r * cols + bk * 256 + d])) * sc_v;
                            }
                        }
                        return out;
                    }
                }.read;
                const ref8_deq = try deq8(alloc, qa8_ref.q, qa8_ref.s, s8_u, @divExact(hv8_u, 2), hv8_u * dv_u, st);
                defer alloc.free(ref8_deq);
                const got8_deq = try deq8(alloc, v4_ngq.y_q, v4_ngq.y_s, s8_u, @divExact(hv8_u, 2), hv8_u * dv_u, st);
                defer alloc.free(got8_deq);
                var dot8: f64 = 0.0;
                var na8: f64 = 0.0;
                var nb8: f64 = 0.0;
                for (got8_deq, ref8_deq) |gv, rv| {
                    dot8 += gv * rv;
                    na8 += gv * gv;
                    nb8 += rv * rv;
                }
                const cos_deq8 = dot8 / (@sqrt(na8 * nb8) + 1e-30);
                const sr8_ngq = try readAsF32(alloc, v4_ngq.ssm_state, hv8_u * dv_u * dk_u, st);
                defer alloc.free(sr8_ngq);
                const msq8 = checkMetrics(sr8_ngq, sr8);
                if (cos_deq8 < 0.99999 or msq8.cos < 0.99999) {
                    std.debug.print("gpu-nax gdn_chunk WY_V4+NGQ S=8192: cos_deq={d:.7} cos_s={d:.7} -> FAIL\n", .{ cos_deq8, msq8.cos });
                    return error.ParityTestFailed;
                }
            }
            {
                // Verify zero-materialization init (has_conv_init=false, has_ssm_init=false, and mixed) matches explicit zeros bit-for-bit
                const z_cs = try alloc.alloc(u16, 3 * conv_dim8_u);
                defer alloc.free(z_cs);
                @memset(z_cs, 0);
                const z_cs_a = mlx.mlx_array_new_data(z_cs.ptr, &[_]c_int{ batch, 3, conv_dim8 }, 3, .bfloat16);
                defer _ = mlx.mlx_array_free(z_cs_a);
                const z_ssm = try alloc.alloc(u16, hv8_u * dv_u * dk_u);
                defer alloc.free(z_ssm);
                @memset(z_ssm, 0);
                const z_ssm_a = mlx.mlx_array_new_data(z_ssm.ptr, &[_]c_int{ batch, hv8, dv, dk }, 4, .bfloat16);
                defer _ = mlx.mlx_array_free(z_ssm_a);
                const dum_bf16: u16 = 0;
                const dum_a = mlx.mlx_array_new_data(&dum_bf16, &[_]c_int{1}, 1, .bfloat16);
                defer _ = mlx.mlx_array_free(dum_a);

                var pw_z_mat = pw8_args;
                pw_z_mat.conv_state = z_cs_a;
                pw_z_mat.ssm_in = z_ssm_a;
                var out_mat = (try gdnChunkWyPreworkPrefillMode(pw_z_mat, false, true, false, true, false, false, false, 4, 8, st)) orelse return error.ParityTestFailed;
                defer out_mat.deinit();
                const ym = try readAsF32(alloc, out_mat.y, s8_u * hv8_u * dv_u, st);
                defer alloc.free(ym);
                const sm = try readAsF32(alloc, out_mat.ssm_state, hv8_u * dv_u * dk_u, st);
                defer alloc.free(sm);
                const cm = try readAsF32(alloc, out_mat.conv_state, 3 * conv_dim8_u, st);
                defer alloc.free(cm);

                for ([_]struct { hc: bool, hs: bool }{
                    .{ .hc = false, .hs = false },
                    .{ .hc = false, .hs = true },
                    .{ .hc = true, .hs = false },
                }) |zcase| {
                    var pw_nz = pw8_args;
                    pw_nz.conv_state = if (zcase.hc) z_cs_a else dum_a;
                    pw_nz.ssm_in = if (zcase.hs) z_ssm_a else dum_a;
                    pw_nz.has_conv_init = zcase.hc;
                    pw_nz.has_ssm_init = zcase.hs;
                    var out_nz = (try gdnChunkWyPreworkPrefillMode(pw_nz, false, true, false, true, false, false, false, 4, 8, st)) orelse return error.ParityTestFailed;
                    defer out_nz.deinit();
                    const yn = try readAsF32(alloc, out_nz.y, s8_u * hv8_u * dv_u, st);
                    defer alloc.free(yn);
                    const sn = try readAsF32(alloc, out_nz.ssm_state, hv8_u * dv_u * dk_u, st);
                    defer alloc.free(sn);
                    const cn = try readAsF32(alloc, out_nz.conv_state, 3 * conv_dim8_u, st);
                    defer alloc.free(cn);
                    for (ym, yn, 0..) |rv, gv, idx| {
                        if (@as(u32, @bitCast(rv)) != @as(u32, @bitCast(gv))) {
                            std.debug.print("gpu-nax gdn_chunk NO_ZERO_INIT hc={} hs={} y mismatch at {d}\n", .{ zcase.hc, zcase.hs, idx });
                            return error.ParityTestFailed;
                        }
                    }
                    for (sm, sn, 0..) |rv, gv, idx| {
                        if (@as(u32, @bitCast(rv)) != @as(u32, @bitCast(gv))) {
                            std.debug.print("gpu-nax gdn_chunk NO_ZERO_INIT hc={} hs={} ssm mismatch at {d}\n", .{ zcase.hc, zcase.hs, idx });
                            return error.ParityTestFailed;
                        }
                    }
                    for (cm, cn, 0..) |rv, gv, idx| {
                        if (@as(u32, @bitCast(rv)) != @as(u32, @bitCast(gv))) {
                            std.debug.print("gpu-nax gdn_chunk NO_ZERO_INIT hc={} hs={} conv mismatch at {d}\n", .{ zcase.hc, zcase.hs, idx });
                            return error.ParityTestFailed;
                        }
                    }
                }
            }
            _ = hk8_u;
        }
        std.debug.print("gpu-nax gdn_chunk: WY_TAIL (S=65,130,255,1279,1340) + WY_V3 + WY_V4 + WY_V5 + WY_STEP2_NAX (S=64,65,1340,8192) parity -> ok\n", .{});
        try @import("epilogue.zig").runNgqParityTests(st);
    }

    const run_roofline = (if (std.c.getenv("QWEN4_ROOFLINE")) |rf| rf[0] == '1' else false) or
        (if (std.c.getenv("QWEN4_BENCH_PROFILE")) |bp| bp[0] == '1' else false) or
        (if (std.c.getenv("TNX_GDN_WY_BENCH")) |wb| wb[0] == '1' else false) or
        (if (std.c.getenv("TNX_GDN_BENCH")) |gb| gb[0] == '1' else false);
    if (run_roofline) {
        try @import("epilogue.zig").runNgqBench(st);
        const nowMs = struct {
            fn get() f64 {
                var ts: std.c.timespec = undefined;
                _ = std.c.clock_gettime(.MONOTONIC, &ts);
                return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) / 1_000_000.0;
            }
        }.get;

        const b_s: usize = 8192;
        const b_hk: usize = 16;
        const b_hv: usize = 32;
        const b_s_c: c_int = @intCast(b_s);
        const b_hk_c: c_int = @intCast(b_hk);
        const b_hv_c: c_int = @intCast(b_hv);
        const b_nc_c: c_int = @divExact(b_s_c, 64);

        // Measure gdnPreworkFused vs fused wy_prep_prework_fused, unfused NGQ (FUSE_NGQ=0) vs fused NGQ (FUSE_NGQ=1), and PAR=0|8|16 at S=8192
        var prework_ms: f64 = 0.0;
        var prep_pw_ms: f64 = 0.0;
        var e2e_sep_ms: f64 = 0.0;
        var e2e_fus_ms: f64 = 0.0;
        var ngq_unfused_ms: f64 = 0.0;
        var ngq_fused_ser_ms: f64 = 0.0;
        var ngq_fused_p8_ms: f64 = 0.0;
        var ngq_fused_p16_ms: f64 = 0.0;
        var ngq_fused_p32_ms: f64 = 0.0;
        {
            const epilogue = @import("epilogue.zig");
            const conv_dim: c_int = b_hk_c * dk * 2 + b_hv_c * dv;
            const nw_raw = try alloc.alloc(u16, dv_u);
            defer alloc.free(nw_raw);
            @memset(nw_raw, host.bf16Bits(1.0));
            const nw_ba = mlx.mlx_array_new_data(nw_raw.ptr, &[_]c_int{dv}, 1, .bfloat16);
            defer _ = mlx.mlx_array_free(nw_ba);
            const qkv_raw = try alloc.alloc(u16, b_s * @as(usize, @intCast(conv_dim + b_hv_c * dv)));
            defer alloc.free(qkv_raw);
            @memset(qkv_raw, host.bf16Bits(0.05));
            const qkv_ba = mlx.mlx_array_new_data(qkv_raw.ptr, &[_]c_int{ 1, b_s_c, conv_dim + b_hv_c * dv }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(qkv_ba);
            const ab_raw = try alloc.alloc(u16, b_s * b_hv * 2);
            defer alloc.free(ab_raw);
            @memset(ab_raw, host.bf16Bits(0.1));
            const ab_ba = mlx.mlx_array_new_data(ab_raw.ptr, &[_]c_int{ 1, b_s_c, b_hv_c * 2 }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(ab_ba);
            const cw_raw = try alloc.alloc(u16, @as(usize, @intCast(conv_dim)) * 4);
            defer alloc.free(cw_raw);
            @memset(cw_raw, host.bf16Bits(0.1));
            const cw_ba = mlx.mlx_array_new_data(cw_raw.ptr, &[_]c_int{ conv_dim, 4, 1 }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(cw_ba);
            const cs_raw = try alloc.alloc(u16, 3 * @as(usize, @intCast(conv_dim)));
            defer alloc.free(cs_raw);
            @memset(cs_raw, 0);
            const cs_ba = mlx.mlx_array_new_data(cs_raw.ptr, &[_]c_int{ 1, 3, conv_dim }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(cs_ba);
            const al_raw = try alloc.alloc(f32, b_hv);
            defer alloc.free(al_raw);
            @memset(al_raw, -1.0);
            const al_ba = mlx.mlx_array_new_data(al_raw.ptr, &[_]c_int{b_hv_c}, 1, .float32);
            defer _ = mlx.mlx_array_free(al_ba);
            const dt_raw = try alloc.alloc(u16, b_hv);
            defer alloc.free(dt_raw);
            @memset(dt_raw, host.bf16Bits(0.1));
            const dt_ba = mlx.mlx_array_new_data(dt_raw.ptr, &[_]c_int{b_hv_c}, 1, .bfloat16);
            defer _ = mlx.mlx_array_free(dt_ba);
            const qs_val = host.bf16Bits(1.0 / 128.0);
            const ks_val = host.bf16Bits(1.0 / @sqrt(128.0));
            const qs_ba = mlx.mlx_array_new_data(&qs_val, &[_]c_int{}, 0, .bfloat16);
            defer _ = mlx.mlx_array_free(qs_ba);
            const ks_ba = mlx.mlx_array_new_data(&ks_val, &[_]c_int{}, 0, .bfloat16);
            defer _ = mlx.mlx_array_free(ks_ba);
            const st0_raw = try alloc.alloc(u16, b_hv * dv_u * dk_u);
            defer alloc.free(st0_raw);
            @memset(st0_raw, 0);
            const st0_ba = mlx.mlx_array_new_data(st0_raw.ptr, &[_]c_int{ 1, b_hv_c, dv, dk }, 4, .bfloat16);
            defer _ = mlx.mlx_array_free(st0_ba);

            const pre_args = sdk.blocks.gdn.decode_fused.GdnPreworkArgs{
                .qkv = qkv_ba,
                .qkv_off = 0,
                .qkv_stride = conv_dim + b_hv_c * dv,
                .b = ab_ba,
                .b_off = b_hv_c,
                .b_stride = b_hv_c * 2,
                .a = ab_ba,
                .a_off = 0,
                .a_stride = b_hv_c * 2,
                .A_log = al_ba,
                .dt_bias = dt_ba,
                .conv_state = cs_ba,
                .conv_w = cw_ba,
                .q_scale = qs_ba,
                .k_scale = ks_ba,
                .qk_eps = 1e-6,
                .hk = b_hk_c,
                .hv = b_hv_c,
                .dk = dk,
                .dv = dv,
                .seq = b_s_c,
                .batch = 1,
                .gate = true,
                .g_dtype = .bfloat16,
            };
            for (0..2) |_| {
                if (try sdk.blocks.gdn.decode_fused.gdnPreworkFused(st, pre_args)) |p| {
                    const ev = mlx.mlx_vector_array_new_data(&.{ p.q, p.k, p.v, p.conv_state, p.g, p.beta }, 6);
                    try mlx.check(mlx.mlx_eval(ev));
                    _ = mlx.mlx_vector_array_free(ev);
                    _ = mlx.mlx_array_free(p.q);
                    _ = mlx.mlx_array_free(p.k);
                    _ = mlx.mlx_array_free(p.v);
                    _ = mlx.mlx_array_free(p.conv_state);
                    _ = mlx.mlx_array_free(p.g);
                    _ = mlx.mlx_array_free(p.beta);
                }
            }
            const tp0 = nowMs();
            for (0..5) |_| {
                if (try sdk.blocks.gdn.decode_fused.gdnPreworkFused(st, pre_args)) |p| {
                    const ev = mlx.mlx_vector_array_new_data(&.{ p.q, p.k, p.v, p.conv_state, p.g, p.beta }, 6);
                    try mlx.check(mlx.mlx_eval(ev));
                    _ = mlx.mlx_vector_array_free(ev);
                    _ = mlx.mlx_array_free(p.q);
                    _ = mlx.mlx_array_free(p.k);
                    _ = mlx.mlx_array_free(p.v);
                    _ = mlx.mlx_array_free(p.conv_state);
                    _ = mlx.mlx_array_free(p.g);
                    _ = mlx.mlx_array_free(p.beta);
                }
            }
            prework_ms = (nowMs() - tp0) / 5.0;

            const wy_pw_args = WyPreworkArgs{
                .qkv = qkv_ba,
                .qkv_off = 0,
                .qkv_stride = conv_dim + b_hv_c * dv,
                .a = ab_ba,
                .a_off = 0,
                .a_stride = b_hv_c * 2,
                .b = ab_ba,
                .b_off = b_hv_c,
                .b_stride = b_hv_c * 2,
                .A_log = al_ba,
                .dt_bias = dt_ba,
                .conv_state = cs_ba,
                .conv_w = cw_ba,
                .q_scale = qs_ba,
                .k_scale = ks_ba,
                .qk_eps = 1e-6,
                .ssm_in = st0_ba,
                .hk = b_hk_c,
                .hv = b_hv_c,
                .out_dtype = .bfloat16,
            };
            for (0..2) |_| {
                var p0 = try dispatchPrepPreworkFused(wy_pw_args, 1, b_s_c, .bfloat16, st);
                const ev = mlx.mlx_vector_array_new_data(&.{ p0.prep.w, p0.prep.u, p0.prep.a, p0.prep.g_cum, p0.q_bf, p0.k_bf, p0.conv_state }, 7);
                try mlx.check(mlx.mlx_eval(ev));
                _ = mlx.mlx_vector_array_free(ev);
                p0.deinit();
            }
            const tpw0 = nowMs();
            for (0..5) |_| {
                var p1 = try dispatchPrepPreworkFused(wy_pw_args, 1, b_s_c, .bfloat16, st);
                const ev = mlx.mlx_vector_array_new_data(&.{ p1.prep.w, p1.prep.u, p1.prep.a, p1.prep.g_cum, p1.q_bf, p1.k_bf, p1.conv_state }, 7);
                try mlx.check(mlx.mlx_eval(ev));
                _ = mlx.mlx_vector_array_free(ev);
                p1.deinit();
            }
            prep_pw_ms = (nowMs() - tpw0) / 5.0;

            for (0..2) |_| {
                if (try sdk.blocks.gdn.decode_fused.gdnPreworkFused(st, pre_args)) |p| {
                    var w0 = try gdnChunkWyPrefill(p.q, p.k, p.v, p.g, p.beta, st0_ba, .bfloat16, st);
                    const ev = mlx.mlx_vector_array_new_data(&.{ w0.y, w0.ssm_state, p.conv_state }, 3);
                    try mlx.check(mlx.mlx_eval(ev));
                    _ = mlx.mlx_vector_array_free(ev);
                    w0.deinit();
                    _ = mlx.mlx_array_free(p.q);
                    _ = mlx.mlx_array_free(p.k);
                    _ = mlx.mlx_array_free(p.v);
                    _ = mlx.mlx_array_free(p.conv_state);
                    _ = mlx.mlx_array_free(p.g);
                    _ = mlx.mlx_array_free(p.beta);
                }
            }
            const ts0 = nowMs();
            for (0..5) |_| {
                if (try sdk.blocks.gdn.decode_fused.gdnPreworkFused(st, pre_args)) |p| {
                    var w1 = try gdnChunkWyPrefill(p.q, p.k, p.v, p.g, p.beta, st0_ba, .bfloat16, st);
                    const ev = mlx.mlx_vector_array_new_data(&.{ w1.y, w1.ssm_state, p.conv_state }, 3);
                    try mlx.check(mlx.mlx_eval(ev));
                    _ = mlx.mlx_vector_array_free(ev);
                    w1.deinit();
                    _ = mlx.mlx_array_free(p.q);
                    _ = mlx.mlx_array_free(p.k);
                    _ = mlx.mlx_array_free(p.v);
                    _ = mlx.mlx_array_free(p.conv_state);
                    _ = mlx.mlx_array_free(p.g);
                    _ = mlx.mlx_array_free(p.beta);
                }
            }
            e2e_sep_ms = (nowMs() - ts0) / 5.0;

            for (0..2) |_| {
                if (try gdnChunkWyPreworkPrefill(wy_pw_args, st)) |*w0| {
                    var mw0 = w0.*;
                    const ev = mlx.mlx_vector_array_new_data(&.{ mw0.y, mw0.ssm_state, mw0.conv_state }, 3);
                    try mlx.check(mlx.mlx_eval(ev));
                    _ = mlx.mlx_vector_array_free(ev);
                    mw0.deinit();
                }
            }
            const tf0 = nowMs();
            for (0..5) |_| {
                if (try gdnChunkWyPreworkPrefill(wy_pw_args, st)) |w1| {
                    var mw1 = w1;
                    const ev = mlx.mlx_vector_array_new_data(&.{ mw1.y, mw1.ssm_state, mw1.conv_state }, 3);
                    try mlx.check(mlx.mlx_eval(ev));
                    _ = mlx.mlx_vector_array_free(ev);
                    mw1.deinit();
                }
            }
            e2e_fus_ms = (nowMs() - tf0) / 5.0;

            const z_off_b: c_int = conv_dim;
            const z_str_b: c_int = conv_dim + b_hv_c * dv;
            for (0..2) |_| {
                if (try gdnChunkWyPreworkPrefill(wy_pw_args, st)) |*w0| {
                    var mw0 = w0.*;
                    var qa0 = try epilogue.gdnNormGateQuantPrefill(mw0.y, qkv_ba, z_off_b, z_str_b, nw_ba, 1e-6, b_hv_c, dv, b_s_c, st);
                    const ev = mlx.mlx_vector_array_new_data(&.{ qa0.q, qa0.s, mw0.ssm_state, mw0.conv_state }, 4);
                    try mlx.check(mlx.mlx_eval(ev));
                    _ = mlx.mlx_vector_array_free(ev);
                    qa0.deinit();
                    mw0.deinit();
                }
            }
            const t_unf0 = nowMs();
            for (0..5) |_| {
                if (try gdnChunkWyPreworkPrefill(wy_pw_args, st)) |w1| {
                    var mw1 = w1;
                    var qa1 = try epilogue.gdnNormGateQuantPrefill(mw1.y, qkv_ba, z_off_b, z_str_b, nw_ba, 1e-6, b_hv_c, dv, b_s_c, st);
                    const ev = mlx.mlx_vector_array_new_data(&.{ qa1.q, qa1.s, mw1.ssm_state, mw1.conv_state }, 4);
                    try mlx.check(mlx.mlx_eval(ev));
                    _ = mlx.mlx_vector_array_free(ev);
                    qa1.deinit();
                    mw1.deinit();
                }
            }
            ngq_unfused_ms = (nowMs() - t_unf0) / 5.0;

            for ([_]struct { par: bool, seg: ?c_int, out: *f64 }{
                .{ .par = false, .seg = null, .out = &ngq_fused_ser_ms },
                .{ .par = true, .seg = 8, .out = &ngq_fused_p8_ms },
                .{ .par = true, .seg = 16, .out = &ngq_fused_p16_ms },
                .{ .par = true, .seg = 32, .out = &ngq_fused_p32_ms },
            }) |bm| {
                for (0..2) |_| {
                    var pw0 = try dispatchPrepPreworkFused(wy_pw_args, 1, b_s_c, .bfloat16, st);
                    const o0 = try finishQuantFromPrep(pw0.q_bf, pw0.k_bf, pw0.prep, st0_ba, qkv_ba, nw_ba, z_off_b, z_str_b, 1e-6, 1, b_s_c, b_hk_c, b_hv_c, .bfloat16, .bfloat16, .bfloat16, bm.par, bm.seg, st);
                    const ev = mlx.mlx_vector_array_new_data(&.{ o0.q, o0.s, o0.ssm_state, pw0.conv_state }, 4);
                    try mlx.check(mlx.mlx_eval(ev));
                    _ = mlx.mlx_vector_array_free(ev);
                    _ = mlx.mlx_array_free(o0.q);
                    _ = mlx.mlx_array_free(o0.s);
                    _ = mlx.mlx_array_free(o0.ssm_state);
                    pw0.deinit();
                }
                const tq0 = nowMs();
                for (0..5) |_| {
                    var pw1 = try dispatchPrepPreworkFused(wy_pw_args, 1, b_s_c, .bfloat16, st);
                    const o1 = try finishQuantFromPrep(pw1.q_bf, pw1.k_bf, pw1.prep, st0_ba, qkv_ba, nw_ba, z_off_b, z_str_b, 1e-6, 1, b_s_c, b_hk_c, b_hv_c, .bfloat16, .bfloat16, .bfloat16, bm.par, bm.seg, st);
                    const ev = mlx.mlx_vector_array_new_data(&.{ o1.q, o1.s, o1.ssm_state, pw1.conv_state }, 4);
                    try mlx.check(mlx.mlx_eval(ev));
                    _ = mlx.mlx_vector_array_free(ev);
                    _ = mlx.mlx_array_free(o1.q);
                    _ = mlx.mlx_array_free(o1.s);
                    _ = mlx.mlx_array_free(o1.ssm_state);
                    pw1.deinit();
                }
                bm.out.* = (nowMs() - tq0) / 5.0;
            }
        }
        std.debug.print("[gdn-wy-prework S=8192] gpu_cores={d} dv_split={d} gdnPreworkFused={d:.3}ms wy_prep_prework={d:.3}ms | full_sep={d:.3}ms full_fused={d:.3}ms\n", .{
            sdk.system.gpuCoreCount(), resolveWyDvSplit(), prework_ms, prep_pw_ms, e2e_sep_ms, e2e_fus_ms,
        });
        std.debug.print("[gdn-wy-ngq S=8192] unfused(FUSE_NGQ=0)={d:.3}ms | fused(FUSE_NGQ=1,v2={d}): serial={d:.3}ms par_G8={d:.3}ms par_G16={d:.3}ms par_G32={d:.3}ms (30L: {d:.1}ms -> {d:.1}ms)\n", .{
            ngq_unfused_ms, @intFromBool(fuseNgqV2Enabled()), ngq_fused_ser_ms, ngq_fused_p8_ms, ngq_fused_p16_ms, ngq_fused_p32_ms, ngq_unfused_ms * 30.0, @min(ngq_fused_ser_ms, @min(ngq_fused_p8_ms, @min(ngq_fused_p16_ms, ngq_fused_p32_ms))) * 30.0,
        });

        const q_b = try alloc.alloc(u16, b_s * b_hk * dk_u);
        defer alloc.free(q_b);
        const k_b = try alloc.alloc(u16, b_s * b_hk * dk_u);
        defer alloc.free(k_b);
        const v_b = try alloc.alloc(u16, b_s * b_hv * dv_u);
        defer alloc.free(v_b);
        const g_b = try alloc.alloc(u16, b_s * b_hv);
        defer alloc.free(g_b);
        const bt_b = try alloc.alloc(u16, b_s * b_hv);
        defer alloc.free(bt_b);
        const st_b = try alloc.alloc(u16, b_hv * dv_u * dk_u);
        defer alloc.free(st_b);

        @memset(q_b, host.bf16Bits(0.05));
        @memset(k_b, host.bf16Bits(0.05));
        @memset(v_b, host.bf16Bits(0.1));
        @memset(g_b, host.bf16Bits(0.9));
        @memset(bt_b, host.bf16Bits(0.5));
        @memset(st_b, 0);

        const q_ba = mlx.mlx_array_new_data(q_b.ptr, &[_]c_int{ 1, b_s_c, b_hk_c, dk }, 4, .bfloat16);
        defer _ = mlx.mlx_array_free(q_ba);
        const k_ba = mlx.mlx_array_new_data(k_b.ptr, &[_]c_int{ 1, b_s_c, b_hk_c, dk }, 4, .bfloat16);
        defer _ = mlx.mlx_array_free(k_ba);
        const v_ba = mlx.mlx_array_new_data(v_b.ptr, &[_]c_int{ 1, b_s_c, b_hv_c, dv }, 4, .bfloat16);
        defer _ = mlx.mlx_array_free(v_ba);
        const g_ba = mlx.mlx_array_new_data(g_b.ptr, &[_]c_int{ 1, b_s_c, b_hv_c }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(g_ba);
        const bt_ba = mlx.mlx_array_new_data(bt_b.ptr, &[_]c_int{ 1, b_s_c, b_hv_c }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(bt_ba);
        const st_ba = mlx.mlx_array_new_data(st_b.ptr, &[_]c_int{ 1, b_hv_c, dv, dk }, 4, .bfloat16);
        defer _ = mlx.mlx_array_free(st_ba);

        const iters: usize = 5;
        const p_iters: usize = 5;

        // 1) Per-stage timing breakdown at S=8192 (1x reused-buffer vs p_iters pipelined)
        var prep_1x_ms: f64 = 0.0;
        var prep_ms: f64 = 0.0;
        var prep_bench = try dispatchPrepFused(q_ba, k_ba, v_ba, g_ba, bt_ba, 1, b_s_c, b_hk_c, b_hv_c, .bfloat16, .bfloat16, .bfloat16, st);
        defer prep_bench.deinit();
        {
            const ev_init = mlx.mlx_vector_array_new_data(&.{ prep_bench.w, prep_bench.u, prep_bench.a, prep_bench.g_cum }, 4);
            try mlx.check(mlx.mlx_eval(ev_init));
            _ = mlx.mlx_vector_array_free(ev_init);

            for (0..2) |_| {
                var p0 = try dispatchPrepFused(q_ba, k_ba, v_ba, g_ba, bt_ba, 1, b_s_c, b_hk_c, b_hv_c, .bfloat16, .bfloat16, .bfloat16, st);
                const ev = mlx.mlx_vector_array_new_data(&.{ p0.w, p0.u, p0.a, p0.g_cum }, 4);
                try mlx.check(mlx.mlx_eval(ev));
                _ = mlx.mlx_vector_array_free(ev);
                p0.deinit();
            }
            const t1x0 = nowMs();
            for (0..iters) |_| {
                var p1 = try dispatchPrepFused(q_ba, k_ba, v_ba, g_ba, bt_ba, 1, b_s_c, b_hk_c, b_hv_c, .bfloat16, .bfloat16, .bfloat16, st);
                const ev = mlx.mlx_vector_array_new_data(&.{ p1.w, p1.u, p1.a, p1.g_cum }, 4);
                try mlx.check(mlx.mlx_eval(ev));
                _ = mlx.mlx_vector_array_free(ev);
                p1.deinit();
            }
            prep_1x_ms = (nowMs() - t1x0) / @as(f64, @floatFromInt(iters));

            const t0 = nowMs();
            var p_arrs: [p_iters * 4]mlx.mlx_array = undefined;
            for (0..p_iters) |pi| {
                const p1 = try dispatchPrepFused(q_ba, k_ba, v_ba, g_ba, bt_ba, 1, b_s_c, b_hk_c, b_hv_c, .bfloat16, .bfloat16, .bfloat16, st);
                p_arrs[pi * 4 + 0] = p1.w;
                p_arrs[pi * 4 + 1] = p1.u;
                p_arrs[pi * 4 + 2] = p1.a;
                p_arrs[pi * 4 + 3] = p1.g_cum;
            }
            const ev = mlx.mlx_vector_array_new_data(&p_arrs, p_iters * 4);
            try mlx.check(mlx.mlx_eval(ev));
            _ = mlx.mlx_vector_array_free(ev);
            for (p_arrs) |arr| _ = mlx.mlx_array_free(arr);
            prep_ms = (nowMs() - t0) / @as(f64, @floatFromInt(p_iters));
        }

        var so_ms: [3]f64 = .{ 0.0, 0.0, 0.0 };
        for ([_]c_int{ 2, 4, 8 }, 0..) |dv_split, idx| {
            for (0..2) |_| {
                var s0 = try dispatchStateOutSerial(q_ba, k_ba, prep_bench, st_ba, 1, b_s_c, b_hk_c, b_hv_c, dv_split, .bfloat16, .bfloat16, st);
                const ev = mlx.mlx_vector_array_new_data(&.{ s0.y, s0.ssm_state }, 2);
                try mlx.check(mlx.mlx_eval(ev));
                _ = mlx.mlx_vector_array_free(ev);
                s0.deinit();
            }
            const t0 = nowMs();
            var s_arrs: [p_iters * 2]mlx.mlx_array = undefined;
            for (0..p_iters) |pi| {
                const s1 = try dispatchStateOutSerial(q_ba, k_ba, prep_bench, st_ba, 1, b_s_c, b_hk_c, b_hv_c, dv_split, .bfloat16, .bfloat16, st);
                s_arrs[pi * 2 + 0] = s1.y;
                s_arrs[pi * 2 + 1] = s1.ssm_state;
            }
            const ev = mlx.mlx_vector_array_new_data(&s_arrs, p_iters * 2);
            try mlx.check(mlx.mlx_eval(ev));
            _ = mlx.mlx_vector_array_free(ev);
            for (s_arrs) |arr| _ = mlx.mlx_array_free(arr);
            so_ms[idx] = (nowMs() - t0) / @as(f64, @floatFromInt(p_iters));
        }

        // Parallel Pass 2a / 2b / 2c stage timings across G=4, G=8, G=16, G=32, G=64
        var p2a_ms: [5]f64 = .{ 0.0, 0.0, 0.0, 0.0, 0.0 };
        var p2b_ms: [5]f64 = .{ 0.0, 0.0, 0.0, 0.0, 0.0 };
        var p2c_ms: [5]f64 = .{ 0.0, 0.0, 0.0, 0.0, 0.0 };
        for ([_]c_int{ 4, 8, 16, 32, 64 }, 0..) |seg_g, g_idx| {
            const p2a_ref = try dispatchParPass2a(prep_bench, k_ba, st_ba, 1, b_nc_c, b_hk_c, b_hv_c, seg_g, .bfloat16, st);
            defer {
                _ = mlx.mlx_array_free(p2a_ref.h_b1);
                _ = mlx.mlx_array_free(p2a_ref.b_seg);
                _ = mlx.mlx_array_free(p2a_ref.m_seg);
            }
            const eva = mlx.mlx_vector_array_new_data(&.{ p2a_ref.h_b1, p2a_ref.b_seg, p2a_ref.m_seg }, 3);
            try mlx.check(mlx.mlx_eval(eva));
            _ = mlx.mlx_vector_array_free(eva);

            for (0..2) |_| {
                const a0 = try dispatchParPass2a(prep_bench, k_ba, st_ba, 1, b_nc_c, b_hk_c, b_hv_c, seg_g, .bfloat16, st);
                const ev = mlx.mlx_vector_array_new_data(&.{ a0.h_b1, a0.b_seg, a0.m_seg }, 3);
                try mlx.check(mlx.mlx_eval(ev));
                _ = mlx.mlx_vector_array_free(ev);
                _ = mlx.mlx_array_free(a0.h_b1);
                _ = mlx.mlx_array_free(a0.b_seg);
                _ = mlx.mlx_array_free(a0.m_seg);
            }
            const ta0 = nowMs();
            for (0..iters) |_| {
                const a1 = try dispatchParPass2a(prep_bench, k_ba, st_ba, 1, b_nc_c, b_hk_c, b_hv_c, seg_g, .bfloat16, st);
                const ev = mlx.mlx_vector_array_new_data(&.{ a1.h_b1, a1.b_seg, a1.m_seg }, 3);
                try mlx.check(mlx.mlx_eval(ev));
                _ = mlx.mlx_vector_array_free(ev);
                _ = mlx.mlx_array_free(a1.h_b1);
                _ = mlx.mlx_array_free(a1.b_seg);
                _ = mlx.mlx_array_free(a1.m_seg);
            }
            p2a_ms[g_idx] = (nowMs() - ta0) / @as(f64, @floatFromInt(iters));

            var p2b_ref = try dispatchParPass2b(p2a_ref.h_b1, p2a_ref.b_seg, p2a_ref.m_seg, 1, b_hv_c, seg_g, .bfloat16, st);
            defer {
                p2b_ref.deinitBounds();
                _ = mlx.mlx_array_free(p2b_ref.state_out);
            }
            const evb = if (p2b_ref.hb_blk.ctx != null)
                mlx.mlx_vector_array_new_data(&.{ p2b_ref.h_bounds, p2b_ref.hb_blk, p2b_ref.hb_sub, p2b_ref.state_out }, 4)
            else
                mlx.mlx_vector_array_new_data(&.{ p2b_ref.h_bounds, p2b_ref.state_out }, 2);
            try mlx.check(mlx.mlx_eval(evb));
            _ = mlx.mlx_vector_array_free(evb);

            for (0..2) |_| {
                var b0 = try dispatchParPass2b(p2a_ref.h_b1, p2a_ref.b_seg, p2a_ref.m_seg, 1, b_hv_c, seg_g, .bfloat16, st);
                const ev = if (b0.hb_blk.ctx != null)
                    mlx.mlx_vector_array_new_data(&.{ b0.h_bounds, b0.hb_blk, b0.hb_sub, b0.state_out }, 4)
                else
                    mlx.mlx_vector_array_new_data(&.{ b0.h_bounds, b0.state_out }, 2);
                try mlx.check(mlx.mlx_eval(ev));
                _ = mlx.mlx_vector_array_free(ev);
                b0.deinitBounds();
                _ = mlx.mlx_array_free(b0.state_out);
            }
            const tb0 = nowMs();
            for (0..iters) |_| {
                var b1 = try dispatchParPass2b(p2a_ref.h_b1, p2a_ref.b_seg, p2a_ref.m_seg, 1, b_hv_c, seg_g, .bfloat16, st);
                const ev = if (b1.hb_blk.ctx != null)
                    mlx.mlx_vector_array_new_data(&.{ b1.h_bounds, b1.hb_blk, b1.hb_sub, b1.state_out }, 4)
                else
                    mlx.mlx_vector_array_new_data(&.{ b1.h_bounds, b1.state_out }, 2);
                try mlx.check(mlx.mlx_eval(ev));
                _ = mlx.mlx_vector_array_free(ev);
                b1.deinitBounds();
                _ = mlx.mlx_array_free(b1.state_out);
            }
            p2b_ms[g_idx] = (nowMs() - tb0) / @as(f64, @floatFromInt(iters));

            for (0..2) |_| {
                const c0 = try dispatchParPass2c(q_ba, k_ba, prep_bench, st_ba, p2a_ref.h_b1, p2b_ref, 1, b_s_c, b_hk_c, b_hv_c, seg_g, .bfloat16, .bfloat16, st);
                try mlx.check(mlx.mlx_array_eval(c0));
                _ = mlx.mlx_array_free(c0);
            }
            const tc0 = nowMs();
            for (0..iters) |_| {
                const c1 = try dispatchParPass2c(q_ba, k_ba, prep_bench, st_ba, p2a_ref.h_b1, p2b_ref, 1, b_s_c, b_hk_c, b_hv_c, seg_g, .bfloat16, .bfloat16, st);
                try mlx.check(mlx.mlx_array_eval(c1));
                _ = mlx.mlx_array_free(c1);
            }
            p2c_ms[g_idx] = (nowMs() - tc0) / @as(f64, @floatFromInt(iters));
        }

        std.debug.print("[gdn-wy-stages S=8192] wy_prep_fused(1x={d:.3}ms pipe={d:.3}ms) wy_state_out(DV2/4/8)={d:.3}/{d:.3}/{d:.3}ms | G4(2a={d:.3} 2b={d:.3} 2c={d:.3}) G8(2a={d:.3} 2b={d:.3} 2c={d:.3}) G16(2a={d:.3} 2b={d:.3} 2c={d:.3}) G32(2a={d:.3} 2b={d:.3} 2c={d:.3}) G64(2a={d:.3} 2b={d:.3} 2c={d:.3})ms\n", .{
            prep_1x_ms, prep_ms,   so_ms[0],  so_ms[1],  so_ms[2],
            p2a_ms[0],  p2b_ms[0], p2c_ms[0], p2a_ms[1], p2b_ms[1],
            p2c_ms[1],  p2a_ms[2], p2b_ms[2], p2c_ms[2], p2a_ms[3],
            p2b_ms[3],  p2c_ms[3], p2a_ms[4], p2b_ms[4], p2c_ms[4],
        });

        // 2) Full end-to-end fused serial (DV2, DV4, DV8) vs G=8/16/32 parallel
        var wy_ms: [3]f64 = .{ 0.0, 0.0, 0.0 };
        for ([_]c_int{ 2, 4, 8 }, 0..) |dv_split, idx| {
            for (0..2) |_| {
                var w0 = try gdnChunkWyPrefillInternal(q_ba, k_ba, v_ba, g_ba, bt_ba, st_ba, .bfloat16, dv_split, false, st);
                const ev0 = mlx.mlx_vector_array_new_data(&.{ w0.y, w0.ssm_state }, 2);
                try mlx.check(mlx.mlx_eval(ev0));
                _ = mlx.mlx_vector_array_free(ev0);
                w0.deinit();
            }
            const t0 = nowMs();
            for (0..iters) |_| {
                var w1 = try gdnChunkWyPrefillInternal(q_ba, k_ba, v_ba, g_ba, bt_ba, st_ba, .bfloat16, dv_split, false, st);
                const ev1 = mlx.mlx_vector_array_new_data(&.{ w1.y, w1.ssm_state }, 2);
                try mlx.check(mlx.mlx_eval(ev1));
                _ = mlx.mlx_vector_array_free(ev1);
                w1.deinit();
            }
            wy_ms[idx] = (nowMs() - t0) / @as(f64, @floatFromInt(iters));
        }

        var par_ms: [5]f64 = .{ 0.0, 0.0, 0.0, 0.0, 0.0 };
        for ([_]c_int{ 4, 8, 16, 32, 64 }, 0..) |seg_g, idx| {
            for (0..2) |_| {
                var p0 = try dispatchPrepFused(q_ba, k_ba, v_ba, g_ba, bt_ba, 1, b_s_c, b_hk_c, b_hv_c, .bfloat16, .bfloat16, .bfloat16, st);
                defer p0.deinit();
                var w0 = try finishFromPrep(q_ba, k_ba, p0, st_ba, 1, b_s_c, b_hk_c, b_hv_c, .bfloat16, .bfloat16, 2, true, seg_g, st);
                const ev0 = mlx.mlx_vector_array_new_data(&.{ w0.y, w0.ssm_state }, 2);
                try mlx.check(mlx.mlx_eval(ev0));
                _ = mlx.mlx_vector_array_free(ev0);
                w0.deinit();
            }
            const t0 = nowMs();
            for (0..iters) |_| {
                var p1 = try dispatchPrepFused(q_ba, k_ba, v_ba, g_ba, bt_ba, 1, b_s_c, b_hk_c, b_hv_c, .bfloat16, .bfloat16, .bfloat16, st);
                defer p1.deinit();
                var w1 = try finishFromPrep(q_ba, k_ba, p1, st_ba, 1, b_s_c, b_hk_c, b_hv_c, .bfloat16, .bfloat16, 2, true, seg_g, st);
                const ev1 = mlx.mlx_vector_array_new_data(&.{ w1.y, w1.ssm_state }, 2);
                try mlx.check(mlx.mlx_eval(ev1));
                _ = mlx.mlx_vector_array_free(ev1);
                w1.deinit();
            }
            par_ms[idx] = (nowMs() - t0) / @as(f64, @floatFromInt(iters));
        }

        std.debug.print("[gdn-wy-bench] serial_fused(DV2={d:.3}ms DV4={d:.3}ms DV8={d:.3}ms) par(G4={d:.3}ms G8={d:.3}ms G16={d:.3}ms G32={d:.3}ms G64={d:.3}ms)\n", .{
            wy_ms[0], wy_ms[1], wy_ms[2], par_ms[0], par_ms[1], par_ms[2], par_ms[3], par_ms[4],
        });

        // 3) [gdn-wy-v3] benchmark at S=8192 and S=1340 (hk=16, hv=32): FAST vs V3 (DV4 & DV8)
        for ([_]c_int{ 8192, 1340 }) |v3_s| {
            const v3_s_u: usize = @intCast(v3_s);
            const conv_dim_v3: c_int = b_hk_c * dk * 2 + b_hv_c * dv;
            const qkv_v3 = try alloc.alloc(u16, v3_s_u * @as(usize, @intCast(conv_dim_v3 + b_hv_c * dv)));
            defer alloc.free(qkv_v3);
            @memset(qkv_v3, host.bf16Bits(0.05));
            const ab_v3 = try alloc.alloc(u16, v3_s_u * b_hv * 2);
            defer alloc.free(ab_v3);
            @memset(ab_v3, host.bf16Bits(0.1));
            const cw_v3 = try alloc.alloc(u16, @as(usize, @intCast(conv_dim_v3)) * 4);
            defer alloc.free(cw_v3);
            @memset(cw_v3, host.bf16Bits(0.1));
            const cs_v3 = try alloc.alloc(u16, 3 * @as(usize, @intCast(conv_dim_v3)));
            defer alloc.free(cs_v3);
            @memset(cs_v3, 0);
            const al_v3 = try alloc.alloc(f32, b_hv);
            defer alloc.free(al_v3);
            @memset(al_v3, -1.0);
            const dt_v3 = try alloc.alloc(u16, b_hv);
            defer alloc.free(dt_v3);
            @memset(dt_v3, host.bf16Bits(0.1));
            const st_v3 = try alloc.alloc(u16, b_hv * dv_u * dk_u);
            defer alloc.free(st_v3);
            @memset(st_v3, 0);

            const qkv_ba3 = mlx.mlx_array_new_data(qkv_v3.ptr, &[_]c_int{ 1, v3_s, conv_dim_v3 + b_hv_c * dv }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(qkv_ba3);
            const ab_ba3 = mlx.mlx_array_new_data(ab_v3.ptr, &[_]c_int{ 1, v3_s, b_hv_c * 2 }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(ab_ba3);
            const cw_ba3 = mlx.mlx_array_new_data(cw_v3.ptr, &[_]c_int{ conv_dim_v3, 4, 1 }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(cw_ba3);
            const cs_ba3 = mlx.mlx_array_new_data(cs_v3.ptr, &[_]c_int{ 1, 3, conv_dim_v3 }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(cs_ba3);
            const al_ba3 = mlx.mlx_array_new_data(al_v3.ptr, &[_]c_int{b_hv_c}, 1, .float32);
            defer _ = mlx.mlx_array_free(al_ba3);
            const dt_ba3 = mlx.mlx_array_new_data(dt_v3.ptr, &[_]c_int{b_hv_c}, 1, .bfloat16);
            defer _ = mlx.mlx_array_free(dt_ba3);
            const st_ba3 = mlx.mlx_array_new_data(st_v3.ptr, &[_]c_int{ 1, b_hv_c, dv, dk }, 4, .bfloat16);
            defer _ = mlx.mlx_array_free(st_ba3);
            const qs_val3 = host.bf16Bits(1.0 / 128.0);
            const ks_val3 = host.bf16Bits(1.0 / @sqrt(128.0));
            const qs_ba3 = mlx.mlx_array_new_data(&qs_val3, &[_]c_int{}, 0, .bfloat16);
            defer _ = mlx.mlx_array_free(qs_ba3);
            const ks_ba3 = mlx.mlx_array_new_data(&ks_val3, &[_]c_int{}, 0, .bfloat16);
            defer _ = mlx.mlx_array_free(ks_ba3);

            const pw_v3_args = WyPreworkArgs{
                .qkv = qkv_ba3,
                .qkv_off = 0,
                .qkv_stride = conv_dim_v3 + b_hv_c * dv,
                .a = ab_ba3,
                .a_off = 0,
                .a_stride = b_hv_c * 2,
                .b = ab_ba3,
                .b_off = b_hv_c,
                .b_stride = b_hv_c * 2,
                .A_log = al_ba3,
                .dt_bias = dt_ba3,
                .conv_state = cs_ba3,
                .conv_w = cw_ba3,
                .q_scale = qs_ba3,
                .k_scale = ks_ba3,
                .qk_eps = 1e-6,
                .ssm_in = st_ba3,
                .hk = b_hk_c,
                .hv = b_hv_c,
                .out_dtype = .bfloat16,
            };

            const timePrep = struct {
                fn run(a: WyPreworkArgs, sl: c_int, v3_flag: bool, v4_flag: bool, v5_flag: bool, step2_flag: bool, stream: mlx.mlx_stream) !f64 {
                    for (0..2) |_| {
                        var p0 = try dispatchPrepPreworkFusedMode(a, 1, sl, .bfloat16, true, v3_flag, v4_flag, v5_flag, false, step2_flag, stream);
                        const ev = mlx.mlx_vector_array_new_data(&.{ p0.prep.w, p0.prep.u, p0.prep.a, p0.prep.g_cum, p0.q_bf, p0.k_bf, p0.conv_state }, 7);
                        try mlx.check(mlx.mlx_eval(ev));
                        _ = mlx.mlx_vector_array_free(ev);
                        p0.deinit();
                    }
                    const t0 = nowMs();
                    for (0..iters) |_| {
                        var p1 = try dispatchPrepPreworkFusedMode(a, 1, sl, .bfloat16, true, v3_flag, v4_flag, v5_flag, false, step2_flag, stream);
                        const ev = mlx.mlx_vector_array_new_data(&.{ p1.prep.w, p1.prep.u, p1.prep.a, p1.prep.g_cum, p1.q_bf, p1.k_bf, p1.conv_state }, 7);
                        try mlx.check(mlx.mlx_eval(ev));
                        _ = mlx.mlx_vector_array_free(ev);
                        p1.deinit();
                    }
                    return (nowMs() - t0) / @as(f64, @floatFromInt(iters));
                }
            }.run;

            const timeState = struct {
                fn run(pw_ref: PrepPreworkOutputs, st_in: mlx.mlx_array, sl: c_int, dv_sp: c_int, nsg_sp: c_int, v3_flag: bool, v4_flag: bool, v5_flag: bool, stream: mlx.mlx_stream) !f64 {
                    for (0..2) |_| {
                        var s0 = try dispatchStateOutSerialMode(pw_ref.q_bf, pw_ref.k_bf, pw_ref.prep, st_in, 1, sl, b_hk_c, b_hv_c, dv_sp, nsg_sp, pw_ref.qk_chunk, true, .bfloat16, .bfloat16, true, v3_flag, v4_flag, v5_flag, false, stream);
                        const ev = mlx.mlx_vector_array_new_data(&.{ s0.y, s0.ssm_state }, 2);
                        try mlx.check(mlx.mlx_eval(ev));
                        _ = mlx.mlx_vector_array_free(ev);
                        s0.deinit();
                    }
                    const t0 = nowMs();
                    for (0..iters) |_| {
                        var s1 = try dispatchStateOutSerialMode(pw_ref.q_bf, pw_ref.k_bf, pw_ref.prep, st_in, 1, sl, b_hk_c, b_hv_c, dv_sp, nsg_sp, pw_ref.qk_chunk, true, .bfloat16, .bfloat16, true, v3_flag, v4_flag, v5_flag, false, stream);
                        const ev = mlx.mlx_vector_array_new_data(&.{ s1.y, s1.ssm_state }, 2);
                        try mlx.check(mlx.mlx_eval(ev));
                        _ = mlx.mlx_vector_array_free(ev);
                        s1.deinit();
                    }
                    return (nowMs() - t0) / @as(f64, @floatFromInt(iters));
                }
            }.run;

            const timePwE2e = struct {
                fn run(a: WyPreworkArgs, dv_sp: c_int, nsg_sp: c_int, v3_flag: bool, v4_flag: bool, v5_flag: bool, step2_flag: bool, stream: mlx.mlx_stream) !f64 {
                    for (0..2) |_| {
                        var o0 = (try gdnChunkWyPreworkPrefillMode(a, true, true, v3_flag, v4_flag, v5_flag, false, step2_flag, dv_sp, nsg_sp, stream)) orelse return error.ParityTestFailed;
                        const ev = mlx.mlx_vector_array_new_data(&.{ o0.y, o0.ssm_state, o0.conv_state }, 3);
                        try mlx.check(mlx.mlx_eval(ev));
                        _ = mlx.mlx_vector_array_free(ev);
                        o0.deinit();
                    }
                    const t0 = nowMs();
                    for (0..iters) |_| {
                        var o1 = (try gdnChunkWyPreworkPrefillMode(a, true, true, v3_flag, v4_flag, v5_flag, false, step2_flag, dv_sp, nsg_sp, stream)) orelse return error.ParityTestFailed;
                        const ev = mlx.mlx_vector_array_new_data(&.{ o1.y, o1.ssm_state, o1.conv_state }, 3);
                        try mlx.check(mlx.mlx_eval(ev));
                        _ = mlx.mlx_vector_array_free(ev);
                        o1.deinit();
                    }
                    return (nowMs() - t0) / @as(f64, @floatFromInt(iters));
                }
            }.run;

            var pw_ref3 = try dispatchPrepPreworkFusedMode(pw_v3_args, 1, v3_s, .bfloat16, true, true, false, false, false, false, st);
            defer pw_ref3.deinit();
            var pw_ref4 = try dispatchPrepPreworkFusedMode(pw_v3_args, 1, v3_s, .bfloat16, true, false, true, false, false, false, st);
            defer pw_ref4.deinit();
            {
                const ev = mlx.mlx_vector_array_new_data(&.{
                    pw_ref3.prep.w, pw_ref3.prep.u, pw_ref3.prep.a, pw_ref3.prep.g_cum, pw_ref3.q_bf, pw_ref3.k_bf, pw_ref3.conv_state,
                    pw_ref4.prep.w, pw_ref4.prep.u, pw_ref4.prep.a, pw_ref4.prep.g_cum, pw_ref4.q_bf, pw_ref4.k_bf, pw_ref4.conv_state,
                }, 14);
                try mlx.check(mlx.mlx_eval(ev));
                _ = mlx.mlx_vector_array_free(ev);
            }

            const pw_fast_ms = try timePrep(pw_v3_args, v3_s, false, false, false, false, st);
            const pw_fast_s2_ms = try timePrep(pw_v3_args, v3_s, false, false, false, true, st);
            const pw_v3_ms = try timePrep(pw_v3_args, v3_s, true, false, false, false, st);
            const pw_v3_s2_ms = try timePrep(pw_v3_args, v3_s, true, false, false, true, st);
            const pw_v4_ms = try timePrep(pw_v3_args, v3_s, false, true, false, false, st);
            const pw_v5_ms = try timePrep(pw_v3_args, v3_s, false, false, true, false, st);
            const so_fast8_ms = try timeState(pw_ref3, st_ba3, v3_s, 8, 4, false, false, false, st);
            const so_v3_4_ms = try timeState(pw_ref3, st_ba3, v3_s, 4, 4, true, false, false, st);
            const so_v3_8_ms = try timeState(pw_ref3, st_ba3, v3_s, 8, 4, true, false, false, st);
            const so_v4_4_4_ms = try timeState(pw_ref4, st_ba3, v3_s, 4, 4, false, true, false, st);
            const so_v4_4_8_ms = try timeState(pw_ref4, st_ba3, v3_s, 4, 8, false, true, false, st);
            const so_v4_8_4_ms = try timeState(pw_ref4, st_ba3, v3_s, 8, 4, false, true, false, st);
            const so_v5_8_ms = try timeState(pw_ref3, st_ba3, v3_s, 8, 4, false, false, true, st);
            const e2e_fast8_ms = try timePwE2e(pw_v3_args, 8, 4, false, false, false, false, st);
            const e2e_fast8_s2_ms = try timePwE2e(pw_v3_args, 8, 4, false, false, false, true, st);
            const e2e_v3_4_ms = try timePwE2e(pw_v3_args, 4, 4, true, false, false, false, st);
            const e2e_v3_8_ms = try timePwE2e(pw_v3_args, 8, 4, true, false, false, false, st);
            const e2e_v4_4_8_ms = try timePwE2e(pw_v3_args, 4, 8, false, true, false, false, st);
            const e2e_v4_8_4_ms = try timePwE2e(pw_v3_args, 8, 4, false, true, false, false, st);
            const e2e_v5_8_ms = try timePwE2e(pw_v3_args, 8, 4, false, false, true, false, st);

            // Also serial_fused (non-prework) FAST DV8 vs V3 DV4/DV8 and V5 DV8
            const q_v3 = try alloc.alloc(u16, v3_s_u * b_hk * dk_u);
            defer alloc.free(q_v3);
            @memset(q_v3, host.bf16Bits(0.05));
            const k_v3 = try alloc.alloc(u16, v3_s_u * b_hk * dk_u);
            defer alloc.free(k_v3);
            @memset(k_v3, host.bf16Bits(0.05));
            const v_v3 = try alloc.alloc(u16, v3_s_u * b_hv * dv_u);
            defer alloc.free(v_v3);
            @memset(v_v3, host.bf16Bits(0.1));
            const g_v3 = try alloc.alloc(u16, v3_s_u * b_hv);
            defer alloc.free(g_v3);
            @memset(g_v3, host.bf16Bits(0.9));
            const bt_v3 = try alloc.alloc(u16, v3_s_u * b_hv);
            defer alloc.free(bt_v3);
            @memset(bt_v3, host.bf16Bits(0.5));

            const q_n3 = mlx.mlx_array_new_data(q_v3.ptr, &[_]c_int{ 1, v3_s, b_hk_c, dk }, 4, .bfloat16);
            defer _ = mlx.mlx_array_free(q_n3);
            const k_n3 = mlx.mlx_array_new_data(k_v3.ptr, &[_]c_int{ 1, v3_s, b_hk_c, dk }, 4, .bfloat16);
            defer _ = mlx.mlx_array_free(k_n3);
            const v_n3 = mlx.mlx_array_new_data(v_v3.ptr, &[_]c_int{ 1, v3_s, b_hv_c, dv }, 4, .bfloat16);
            defer _ = mlx.mlx_array_free(v_n3);
            const g_n3 = mlx.mlx_array_new_data(g_v3.ptr, &[_]c_int{ 1, v3_s, b_hv_c }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(g_n3);
            const bt_n3 = mlx.mlx_array_new_data(bt_v3.ptr, &[_]c_int{ 1, v3_s, b_hv_c }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(bt_n3);

            const timeSerial = struct {
                fn run(qa: mlx.mlx_array, ka: mlx.mlx_array, va: mlx.mlx_array, ga: mlx.mlx_array, ba: mlx.mlx_array, sa: mlx.mlx_array, dv_sp: c_int, v3_flag: bool, v5_flag: bool, stream: mlx.mlx_stream) !f64 {
                    for (0..2) |_| {
                        var w0 = try gdnChunkWyPrefillInternalMode(qa, ka, va, ga, ba, sa, .bfloat16, dv_sp, 4, false, true, true, v3_flag, false, v5_flag, false, false, stream);
                        const ev = mlx.mlx_vector_array_new_data(&.{ w0.y, w0.ssm_state }, 2);
                        try mlx.check(mlx.mlx_eval(ev));
                        _ = mlx.mlx_vector_array_free(ev);
                        w0.deinit();
                    }
                    const t0 = nowMs();
                    for (0..iters) |_| {
                        var w1 = try gdnChunkWyPrefillInternalMode(qa, ka, va, ga, ba, sa, .bfloat16, dv_sp, 4, false, true, true, v3_flag, false, v5_flag, false, false, stream);
                        const ev = mlx.mlx_vector_array_new_data(&.{ w1.y, w1.ssm_state }, 2);
                        try mlx.check(mlx.mlx_eval(ev));
                        _ = mlx.mlx_vector_array_free(ev);
                        w1.deinit();
                    }
                    return (nowMs() - t0) / @as(f64, @floatFromInt(iters));
                }
            }.run;

            const sf_fast8_ms = try timeSerial(q_n3, k_n3, v_n3, g_n3, bt_n3, st_ba3, 8, false, false, st);
            const sf_v3_4_ms = try timeSerial(q_n3, k_n3, v_n3, g_n3, bt_n3, st_ba3, 4, true, false, st);
            const sf_v3_8_ms = try timeSerial(q_n3, k_n3, v_n3, g_n3, bt_n3, st_ba3, 8, true, false, st);
            const sf_v5_8_ms = try timeSerial(q_n3, k_n3, v_n3, g_n3, bt_n3, st_ba3, 8, false, true, st);

            std.debug.print("[gdn-wy-v3 S={d}] prep_pw(FAST={d:.3}ms V3={d:.3}ms) state_out(FAST_DV8={d:.3}ms V3_DV4={d:.3}ms V3_DV8={d:.3}ms) | pw_e2e(FAST_DV8={d:.3}ms V3_DV4={d:.3}ms V3_DV8={d:.3}ms) | serial_fused(FAST_DV8={d:.3}ms V3_DV4={d:.3}ms V3_DV8={d:.3}ms)\n", .{
                v3_s, pw_fast_ms, pw_v3_ms, so_fast8_ms, so_v3_4_ms, so_v3_8_ms, e2e_fast8_ms, e2e_v3_4_ms, e2e_v3_8_ms, sf_fast8_ms, sf_v3_4_ms, sf_v3_8_ms,
            });
            std.debug.print("[gdn-wy-v4 S={d}] prep_pw(FAST={d:.3}ms V4={d:.3}ms) state_out(FAST_DV8={d:.3}ms V4_DV8_NSG4={d:.3}ms V4_DV4_NSG4={d:.3}ms V4_DV4_NSG8={d:.3}ms) | pw_e2e(FAST_DV8={d:.3}ms V4_DV8_NSG4={d:.3}ms V4_DV4_NSG8={d:.3}ms)\n", .{
                v3_s, pw_fast_ms, pw_v4_ms, so_fast8_ms, so_v4_8_4_ms, so_v4_4_4_ms, so_v4_4_8_ms, e2e_fast8_ms, e2e_v4_8_4_ms, e2e_v4_4_8_ms,
            });
            std.debug.print("[gdn-wy-v5 S={d}] prep_pw(FAST={d:.3}ms V5={d:.3}ms) state_out(FAST_DV8={d:.3}ms V5_DV8={d:.3}ms) | pw_e2e(FAST_DV8={d:.3}ms V5_DV8={d:.3}ms) | serial_fused(FAST_DV8={d:.3}ms V5_DV8={d:.3}ms)\n", .{
                v3_s, pw_fast_ms, pw_v5_ms, so_fast8_ms, so_v5_8_ms, e2e_fast8_ms, e2e_v5_8_ms, sf_fast8_ms, sf_v5_8_ms,
            });
            std.debug.print("[gdn-wy-step2-nax S={d}] prep_pw(base={d:.3}ms nax={d:.3}ms) prep_pw_v3(base={d:.3}ms nax={d:.3}ms) | pw_e2e(base={d:.3}ms nax={d:.3}ms)\n", .{
                v3_s, pw_fast_ms, pw_fast_s2_ms, pw_v3_ms, pw_v3_s2_ms, e2e_fast8_ms, e2e_fast8_s2_ms,
            });
        }

        // 4) [gdn-par-17k] S=17724 (n_chunks=277, hk=16, hv=32): serial_dv8 vs par_g8 / par_g16 / par_g32
        {
            const p17_s: c_int = 17724;
            const p17_s_u: usize = @intCast(p17_s);
            const p17_cd: c_int = b_hk_c * dk * 2 + b_hv_c * dv;
            const p17_str: c_int = p17_cd + b_hv_c * dv;
            const p17_qkv = try alloc.alloc(u16, p17_s_u * @as(usize, @intCast(p17_str)));
            defer alloc.free(p17_qkv);
            @memset(p17_qkv, host.bf16Bits(0.05));
            const p17_ab = try alloc.alloc(u16, p17_s_u * b_hv * 2);
            defer alloc.free(p17_ab);
            @memset(p17_ab, host.bf16Bits(0.1));
            const p17_cw = try alloc.alloc(u16, @as(usize, @intCast(p17_cd)) * 4);
            defer alloc.free(p17_cw);
            @memset(p17_cw, host.bf16Bits(0.1));
            const p17_cs = try alloc.alloc(u16, 3 * @as(usize, @intCast(p17_cd)));
            defer alloc.free(p17_cs);
            @memset(p17_cs, 0);
            const p17_al = try alloc.alloc(f32, b_hv);
            defer alloc.free(p17_al);
            @memset(p17_al, -1.0);
            const p17_dt = try alloc.alloc(u16, b_hv);
            defer alloc.free(p17_dt);
            @memset(p17_dt, host.bf16Bits(0.1));
            const p17_nw = try alloc.alloc(u16, dv_u);
            defer alloc.free(p17_nw);
            @memset(p17_nw, host.bf16Bits(1.0));
            const p17_st = try alloc.alloc(u16, b_hv * dv_u * dk_u);
            defer alloc.free(p17_st);
            @memset(p17_st, 0);

            const p17_qkv_a = mlx.mlx_array_new_data(p17_qkv.ptr, &[_]c_int{ 1, p17_s, p17_str }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(p17_qkv_a);
            const p17_ab_a = mlx.mlx_array_new_data(p17_ab.ptr, &[_]c_int{ 1, p17_s, b_hv_c * 2 }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(p17_ab_a);
            const p17_cw_a = mlx.mlx_array_new_data(p17_cw.ptr, &[_]c_int{ p17_cd, 4, 1 }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(p17_cw_a);
            const p17_cs_a = mlx.mlx_array_new_data(p17_cs.ptr, &[_]c_int{ 1, 3, p17_cd }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(p17_cs_a);
            const p17_al_a = mlx.mlx_array_new_data(p17_al.ptr, &[_]c_int{b_hv_c}, 1, .float32);
            defer _ = mlx.mlx_array_free(p17_al_a);
            const p17_dt_a = mlx.mlx_array_new_data(p17_dt.ptr, &[_]c_int{b_hv_c}, 1, .bfloat16);
            defer _ = mlx.mlx_array_free(p17_dt_a);
            const p17_nw_a = mlx.mlx_array_new_data(p17_nw.ptr, &[_]c_int{dv}, 1, .bfloat16);
            defer _ = mlx.mlx_array_free(p17_nw_a);
            const p17_st_a = mlx.mlx_array_new_data(p17_st.ptr, &[_]c_int{ 1, b_hv_c, dv, dk }, 4, .bfloat16);
            defer _ = mlx.mlx_array_free(p17_st_a);
            const p17_qs = host.bf16Bits(1.0 / 128.0);
            const p17_ks = host.bf16Bits(1.0 / @sqrt(128.0));
            const p17_qs_a = mlx.mlx_array_new_data(&p17_qs, &[_]c_int{}, 0, .bfloat16);
            defer _ = mlx.mlx_array_free(p17_qs_a);
            const p17_ks_a = mlx.mlx_array_new_data(&p17_ks, &[_]c_int{}, 0, .bfloat16);
            defer _ = mlx.mlx_array_free(p17_ks_a);

            const p17_args = WyPreworkArgs{
                .qkv = p17_qkv_a,
                .qkv_off = 0,
                .qkv_stride = p17_str,
                .a = p17_ab_a,
                .a_off = 0,
                .a_stride = b_hv_c * 2,
                .b = p17_ab_a,
                .b_off = b_hv_c,
                .b_stride = b_hv_c * 2,
                .A_log = p17_al_a,
                .dt_bias = p17_dt_a,
                .conv_state = p17_cs_a,
                .conv_w = p17_cw_a,
                .q_scale = p17_qs_a,
                .k_scale = p17_ks_a,
                .qk_eps = 1e-6,
                .ssm_in = p17_st_a,
                .hk = b_hk_c,
                .hv = b_hv_c,
                .out_dtype = .bfloat16,
            };

            const timeP17 = struct {
                fn run(a: WyPreworkArgs, sl: c_int, dv_sp: c_int, use_p: bool, seg_o: ?c_int, stream: mlx.mlx_stream) !f64 {
                    for (0..2) |_| {
                        var p0 = try dispatchPrepPreworkFused(a, 1, sl, .bfloat16, stream);
                        defer p0.deinit();
                        var o0 = try finishFromPrepMode(p0.q_bf, p0.k_bf, p0.prep, a.ssm_in, 1, sl, a.hk, a.hv, .bfloat16, .bfloat16, dv_sp, 4, p0.qk_chunk, true, use_p, seg_o, use_p, true, false, false, false, false, stream);
                        const ev = mlx.mlx_vector_array_new_data(&.{ o0.y, o0.ssm_state, p0.conv_state }, 3);
                        try mlx.check(mlx.mlx_eval(ev));
                        _ = mlx.mlx_vector_array_free(ev);
                        o0.deinit();
                    }
                    const t0 = nowMs();
                    for (0..iters) |_| {
                        var p1 = try dispatchPrepPreworkFused(a, 1, sl, .bfloat16, stream);
                        defer p1.deinit();
                        var o1 = try finishFromPrepMode(p1.q_bf, p1.k_bf, p1.prep, a.ssm_in, 1, sl, a.hk, a.hv, .bfloat16, .bfloat16, dv_sp, 4, p1.qk_chunk, true, use_p, seg_o, use_p, true, false, false, false, false, stream);
                        const ev = mlx.mlx_vector_array_new_data(&.{ o1.y, o1.ssm_state, p1.conv_state }, 3);
                        try mlx.check(mlx.mlx_eval(ev));
                        _ = mlx.mlx_vector_array_free(ev);
                        o1.deinit();
                    }
                    return (nowMs() - t0) / @as(f64, @floatFromInt(iters));
                }
            }.run;

            const timeP17Ngq = struct {
                fn run(a: WyPreworkArgs, qkv_a: mlx.mlx_array, nw_a: mlx.mlx_array, z_off_v: c_int, z_str_v: c_int, sl: c_int, use_p: bool, seg_o: ?c_int, stream: mlx.mlx_stream) !f64 {
                    for (0..2) |_| {
                        var p0 = try dispatchPrepPreworkFused(a, 1, sl, .bfloat16, stream);
                        defer p0.deinit();
                        const o0 = try finishQuantFromPrepMode(p0.q_bf, p0.k_bf, p0.prep, a.ssm_in, qkv_a, nw_a, z_off_v, z_str_v, 1e-6, 1, sl, a.hk, a.hv, p0.qk_chunk, true, .bfloat16, .bfloat16, .bfloat16, use_p, seg_o, use_p, true, stream);
                        const ev = mlx.mlx_vector_array_new_data(&.{ o0.q, o0.s, o0.ssm_state, p0.conv_state }, 4);
                        try mlx.check(mlx.mlx_eval(ev));
                        _ = mlx.mlx_vector_array_free(ev);
                        _ = mlx.mlx_array_free(o0.q);
                        _ = mlx.mlx_array_free(o0.s);
                        _ = mlx.mlx_array_free(o0.ssm_state);
                    }
                    const t0 = nowMs();
                    for (0..iters) |_| {
                        var p1 = try dispatchPrepPreworkFused(a, 1, sl, .bfloat16, stream);
                        defer p1.deinit();
                        const o1 = try finishQuantFromPrepMode(p1.q_bf, p1.k_bf, p1.prep, a.ssm_in, qkv_a, nw_a, z_off_v, z_str_v, 1e-6, 1, sl, a.hk, a.hv, p1.qk_chunk, true, .bfloat16, .bfloat16, .bfloat16, use_p, seg_o, use_p, true, stream);
                        const ev = mlx.mlx_vector_array_new_data(&.{ o1.q, o1.s, o1.ssm_state, p1.conv_state }, 4);
                        try mlx.check(mlx.mlx_eval(ev));
                        _ = mlx.mlx_vector_array_free(ev);
                        _ = mlx.mlx_array_free(o1.q);
                        _ = mlx.mlx_array_free(o1.s);
                        _ = mlx.mlx_array_free(o1.ssm_state);
                    }
                    return (nowMs() - t0) / @as(f64, @floatFromInt(iters));
                }
            }.run;

            const p17_ser_ms = try timeP17(p17_args, p17_s, 8, false, null, st);
            const p17_g8_ms = try timeP17(p17_args, p17_s, 2, true, 8, st);
            const p17_g16_ms = try timeP17(p17_args, p17_s, 2, true, 16, st);
            const p17_g32_ms = try timeP17(p17_args, p17_s, 2, true, 32, st);
            const p17_ngq_ser_ms = try timeP17Ngq(p17_args, p17_qkv_a, p17_nw_a, p17_cd, p17_str, p17_s, false, null, st);
            const p17_ngq_g8_ms = try timeP17Ngq(p17_args, p17_qkv_a, p17_nw_a, p17_cd, p17_str, p17_s, true, 8, st);
            const p17_ngq_g16_ms = try timeP17Ngq(p17_args, p17_qkv_a, p17_nw_a, p17_cd, p17_str, p17_s, true, 16, st);
            const p17_ngq_g32_ms = try timeP17Ngq(p17_args, p17_qkv_a, p17_nw_a, p17_cd, p17_str, p17_s, true, 32, st);
            std.debug.print("[gdn-par-17k S=17724 n_chunks=277] serial_dv8={d:.3}ms par_g8={d:.3}ms par_g16={d:.3}ms par_g32={d:.3}ms | ngq(serial={d:.3}ms par_g8={d:.3}ms par_g16={d:.3}ms par_g32={d:.3}ms)\n", .{
                p17_ser_ms, p17_g8_ms, p17_g16_ms, p17_g32_ms, p17_ngq_ser_ms, p17_ngq_g8_ms, p17_ngq_g16_ms, p17_ngq_g32_ms,
            });
        }
    }
}

/// GPU parity test for Wave 4Z-A GDN WY optimizations:
///   1) `TNX_GDN_WY_P1_SMEM_QK=1` vs baseline (`cos >= 0.99999` + 2x bit-exact repeat) at S=128 and S=1340.
///   2) `TNX_GDN_WY_P2_REG_U=1` vs `WY_DV8_SMEM=1` (0-ULP bit-exact + 2x repeat) at S=128 and S=1340.
pub fn runWave4zGdnParity(st: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    const alloc = std.heap.c_allocator;
    const batch: c_int = 1;
    const hk: c_int = 16;
    const hv: c_int = 32;
    const dk: c_int = 128;
    const dv: c_int = 128;
    const hk_u: usize = @intCast(hk);
    const hv_u: usize = @intCast(hv);
    const dk_u: usize = @intCast(dk);
    const dv_u: usize = @intCast(dv);
    const conv_dim: c_int = hk * dk * 2 + hv * dv;
    const conv_dim_u: usize = @intCast(conv_dim);
    const qkv_stride: c_int = conv_dim + hv * dv;
    const qkv_stride_u: usize = @intCast(qkv_stride);

    const readF32 = struct {
        fn run(a: std.mem.Allocator, arr: mlx.mlx_array, count: usize, s: mlx.mlx_stream) ![]f32 {
            var f_arr = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(f_arr);
            try mlx.check(mlx.mlx_astype(&f_arr, arr, .float32, s));
            try mlx.check(mlx.mlx_array_eval(f_arr));
            const ptr = mlx.mlx_array_data_float32(f_arr) orelse return error.ParityTestFailed;
            return try a.dupe(f32, ptr[0..count]);
        }
    }.run;

    const calcCos = struct {
        fn run(got: []const f32, ref: []const f32) struct { cos: f64, max_abs: f64, all_finite: bool } {
            var dot: f64 = 0.0;
            var na: f64 = 0.0;
            var nb: f64 = 0.0;
            var max_abs: f64 = 0.0;
            var all_finite: bool = true;
            for (got, ref) |gv, rv| {
                if (!std.math.isFinite(gv) or !std.math.isFinite(rv)) all_finite = false;
                const gf: f64 = gv;
                const rf: f64 = rv;
                dot += gf * rf;
                na += gf * gf;
                nb += rf * rf;
                const d = @abs(gf - rf);
                if (d > max_abs) max_abs = d;
            }
            return .{
                .cos = if (all_finite) dot / (@sqrt(na * nb) + 1e-30) else 0.0,
                .max_abs = max_abs,
                .all_finite = all_finite,
            };
        }
    }.run;

    const expectBf16Bits = struct {
        fn run(cand: mlx.mlx_array, ref: mlx.mlx_array, count: usize, label: []const u8) !void {
            const ev = mlx.mlx_vector_array_new_data(&.{ cand, ref }, 2);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));
            const cp = mlx.mlx_array_data_bfloat16(cand) orelse return error.ParityTestFailed;
            const rp = mlx.mlx_array_data_bfloat16(ref) orelse return error.ParityTestFailed;
            for (0..count) |idx| {
                const cv: u16 = cp[idx];
                const rv: u16 = rp[idx];
                if (cv != rv) {
                    std.debug.print("gpu-nax gdn_chunk wave4z 0-ULP bf16 mismatch ({s}) idx={d}: got=0x{x:0>4} ref=0x{x:0>4}\n", .{ label, idx, cv, rv });
                    return error.ParityTestFailed;
                }
            }
        }
    }.run;

    const expectF32Bits = struct {
        fn run(cand: mlx.mlx_array, ref: mlx.mlx_array, count: usize, label: []const u8) !void {
            const ev = mlx.mlx_vector_array_new_data(&.{ cand, ref }, 2);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));
            const cp = mlx.mlx_array_data_float32(cand) orelse return error.ParityTestFailed;
            const rp = mlx.mlx_array_data_float32(ref) orelse return error.ParityTestFailed;
            for (0..count) |idx| {
                const cb: u32 = @bitCast(cp[idx]);
                const rb: u32 = @bitCast(rp[idx]);
                if (cb != rb) {
                    std.debug.print("gpu-nax gdn_chunk wave4z 0-ULP f32 mismatch ({s}) idx={d}: got=0x{x:0>8} ref=0x{x:0>8}\n", .{ label, idx, cb, rb });
                    return error.ParityTestFailed;
                }
            }
        }
    }.run;

    for ([_]c_int{ 128, 1340 }) |seq_len| {
        const s_u: usize = @intCast(seq_len);
        const n_chunks: usize = @intCast(@divTrunc(seq_len + 63, 64));
        const qkv_raw = try alloc.alloc(u16, s_u * qkv_stride_u);
        defer alloc.free(qkv_raw);
        const ab_raw = try alloc.alloc(u16, s_u * hv_u * 2);
        defer alloc.free(ab_raw);
        const cs_raw = try alloc.alloc(u16, 3 * conv_dim_u);
        defer alloc.free(cs_raw);
        const cw_raw = try alloc.alloc(u16, conv_dim_u * 4);
        defer alloc.free(cw_raw);
        const al_raw = try alloc.alloc(f32, hv_u);
        defer alloc.free(al_raw);
        const dt_raw = try alloc.alloc(u16, hv_u);
        defer alloc.free(dt_raw);
        const ssm_raw = try alloc.alloc(u16, hv_u * dv_u * dk_u);
        defer alloc.free(ssm_raw);

        var prng = std.Random.DefaultPrng.init(0x4A2E_0000 + s_u);
        const rnd = prng.random();
        for (qkv_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.35);
        for (ab_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.45);
        for (cs_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.3);
        for (cw_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.25);
        for (al_raw) |*p| p.* = -1.0 + 0.4 * rnd.floatNorm(f32);
        for (dt_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.3);
        for (ssm_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.15);

        const qkv_arr = mlx.mlx_array_new_data(qkv_raw.ptr, &[_]c_int{ batch, seq_len, qkv_stride }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(qkv_arr);
        const ab_arr = mlx.mlx_array_new_data(ab_raw.ptr, &[_]c_int{ batch, seq_len, hv * 2 }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(ab_arr);
        const cs_arr = mlx.mlx_array_new_data(cs_raw.ptr, &[_]c_int{ batch, 3, conv_dim }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(cs_arr);
        const cw_arr = mlx.mlx_array_new_data(cw_raw.ptr, &[_]c_int{ conv_dim, 4, 1 }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(cw_arr);
        const al_arr = mlx.mlx_array_new_data(al_raw.ptr, &[_]c_int{hv}, 1, .float32);
        defer _ = mlx.mlx_array_free(al_arr);
        const dt_arr = mlx.mlx_array_new_data(dt_raw.ptr, &[_]c_int{hv}, 1, .bfloat16);
        defer _ = mlx.mlx_array_free(dt_arr);
        const ssm_arr = mlx.mlx_array_new_data(ssm_raw.ptr, &[_]c_int{ batch, hv, dv, dk }, 4, .bfloat16);
        defer _ = mlx.mlx_array_free(ssm_arr);
        const qs_val = host.bf16Bits(1.0 / 128.0);
        const ks_val = host.bf16Bits(1.0 / @sqrt(128.0));
        const qs_arr = mlx.mlx_array_new_data(&qs_val, &[_]c_int{}, 0, .bfloat16);
        defer _ = mlx.mlx_array_free(qs_arr);
        const ks_arr = mlx.mlx_array_new_data(&ks_val, &[_]c_int{}, 0, .bfloat16);
        defer _ = mlx.mlx_array_free(ks_arr);

        const pw_args = WyPreworkArgs{
            .qkv = qkv_arr,
            .qkv_off = 0,
            .qkv_stride = qkv_stride,
            .a = ab_arr,
            .a_off = 0,
            .a_stride = hv * 2,
            .b = ab_arr,
            .b_off = hv,
            .b_stride = hv * 2,
            .A_log = al_arr,
            .dt_bias = dt_arr,
            .conv_state = cs_arr,
            .conv_w = cw_arr,
            .q_scale = qs_arr,
            .k_scale = ks_arr,
            .qk_eps = 1e-6,
            .ssm_in = ssm_arr,
            .hk = hk,
            .hv = hv,
            .out_dtype = .bfloat16,
        };

        // 1) WY_P1_SMEM_QK=1 vs baseline (cos >= 0.99999 + 2x bit-exact repeat)
        var base_pw = try dispatchPrepPreworkFusedModeOpt(pw_args, batch, seq_len, .bfloat16, true, false, false, false, true, false, false, st);
        defer base_pw.deinit();
        var smem_pw0 = try dispatchPrepPreworkFusedModeOpt(pw_args, batch, seq_len, .bfloat16, true, false, false, false, true, false, true, st);
        defer smem_pw0.deinit();
        var smem_pw1 = try dispatchPrepPreworkFusedModeOpt(pw_args, batch, seq_len, .bfloat16, true, false, false, false, true, false, true, st);
        defer smem_pw1.deinit();

        const wu_cnt = hv_u * n_chunks * 64 * 128;
        const a_cnt = hv_u * n_chunks * 64 * 64;
        const gc_cnt = hv_u * n_chunks * 64;
        const qk_cnt = n_chunks * 64 * hk_u * 128;
        const cs_cnt = 3 * conv_dim_u;

        const checkCosPair = struct {
            fn run(ra: std.mem.Allocator, cand: mlx.mlx_array, ref: mlx.mlx_array, count: usize, s: mlx.mlx_stream, tag: []const u8) !f64 {
                const cf = try readF32(ra, cand, count, s);
                defer ra.free(cf);
                const rf = try readF32(ra, ref, count, s);
                defer ra.free(rf);
                const m = calcCos(cf, rf);
                if (!m.all_finite or m.cos < 0.99999) {
                    std.debug.print("gpu-nax gdn_chunk wave4z P1_SMEM_QK cos fail ({s}): cos={d:.7} max_abs={e:.3} finite={any}\n", .{ tag, m.cos, m.max_abs, m.all_finite });
                    return error.ParityTestFailed;
                }
                return m.cos;
            }
        }.run;

        const cos_w = try checkCosPair(alloc, smem_pw0.prep.w, base_pw.prep.w, wu_cnt, st, "w");
        const cos_u = try checkCosPair(alloc, smem_pw0.prep.u, base_pw.prep.u, wu_cnt, st, "u");
        const cos_a = try checkCosPair(alloc, smem_pw0.prep.a, base_pw.prep.a, a_cnt, st, "a");
        const cos_gc = try checkCosPair(alloc, smem_pw0.prep.g_cum, base_pw.prep.g_cum, gc_cnt, st, "g_cum");
        try expectBf16Bits(smem_pw0.q_bf, base_pw.q_bf, qk_cnt, "p1_smem_qk q_bf vs base");
        try expectBf16Bits(smem_pw0.k_bf, base_pw.k_bf, qk_cnt, "p1_smem_qk k_bf vs base");
        try expectBf16Bits(smem_pw0.conv_state, base_pw.conv_state, cs_cnt, "p1_smem_qk conv_state vs base");

        // 2x bit-exact repeat on P1_SMEM_QK
        try expectBf16Bits(smem_pw0.prep.w, smem_pw1.prep.w, wu_cnt, "p1_smem_qk repeat w");
        try expectBf16Bits(smem_pw0.prep.u, smem_pw1.prep.u, wu_cnt, "p1_smem_qk repeat u");
        try expectBf16Bits(smem_pw0.prep.a, smem_pw1.prep.a, a_cnt, "p1_smem_qk repeat a");
        try expectF32Bits(smem_pw0.prep.g_cum, smem_pw1.prep.g_cum, gc_cnt, "p1_smem_qk repeat g_cum");
        try expectBf16Bits(smem_pw0.q_bf, smem_pw1.q_bf, qk_cnt, "p1_smem_qk repeat q_bf");
        try expectBf16Bits(smem_pw0.k_bf, smem_pw1.k_bf, qk_cnt, "p1_smem_qk repeat k_bf");
        try expectBf16Bits(smem_pw0.conv_state, smem_pw1.conv_state, cs_cnt, "p1_smem_qk repeat conv_state");

        // End-to-end WY_KERNEL=2 cos check for P1_SMEM_QK vs baseline
        var base_so_p1 = try dispatchStateOutSerialModeOpt(base_pw.q_bf, base_pw.k_bf, base_pw.prep, ssm_arr, batch, seq_len, hk, hv, 8, 4, base_pw.qk_chunk, true, .bfloat16, .bfloat16, true, false, false, false, true, false, true, false, st);
        defer base_so_p1.deinit();
        var smem_so_p1 = try dispatchStateOutSerialModeOpt(smem_pw0.q_bf, smem_pw0.k_bf, smem_pw0.prep, ssm_arr, batch, seq_len, hk, hv, 8, 4, smem_pw0.qk_chunk, true, .bfloat16, .bfloat16, true, false, false, false, true, false, true, false, st);
        defer smem_so_p1.deinit();
        const y_cnt = s_u * hv_u * dv_u;
        const st_cnt = hv_u * dv_u * dk_u;
        const cos_y_p1 = try checkCosPair(alloc, smem_so_p1.y, base_so_p1.y, y_cnt, st, "e2e_y");
        const cos_s_p1 = try checkCosPair(alloc, smem_so_p1.ssm_state, base_so_p1.ssm_state, st_cnt, st, "e2e_state");

        // 2) WY_P2_REG_U=1 vs WY_DV8_SMEM=1 (0-ULP bit-exact + 2x repeat)
        var reg_so0 = try dispatchStateOutSerialModeOpt(base_pw.q_bf, base_pw.k_bf, base_pw.prep, ssm_arr, batch, seq_len, hk, hv, 8, 4, base_pw.qk_chunk, true, .bfloat16, .bfloat16, true, false, false, false, true, false, false, true, st);
        defer reg_so0.deinit();
        var reg_so1 = try dispatchStateOutSerialModeOpt(base_pw.q_bf, base_pw.k_bf, base_pw.prep, ssm_arr, batch, seq_len, hk, hv, 8, 4, base_pw.qk_chunk, true, .bfloat16, .bfloat16, true, false, false, false, true, false, false, true, st);
        defer reg_so1.deinit();

        try expectBf16Bits(reg_so0.y, base_so_p1.y, y_cnt, "p2_reg_u vs dv8_smem y");
        try expectBf16Bits(reg_so0.ssm_state, base_so_p1.ssm_state, st_cnt, "p2_reg_u vs dv8_smem state");
        try expectBf16Bits(reg_so0.y, reg_so1.y, y_cnt, "p2_reg_u repeat y");
        try expectBf16Bits(reg_so0.ssm_state, reg_so1.ssm_state, st_cnt, "p2_reg_u repeat state");

        const reg_y_f = try readF32(alloc, reg_so0.y, y_cnt, st);
        defer alloc.free(reg_y_f);
        const reg_s_f = try readF32(alloc, reg_so0.ssm_state, st_cnt, st);
        defer alloc.free(reg_s_f);
        for (reg_y_f) |v| {
            if (!std.math.isFinite(v)) return error.ParityTestFailed;
        }
        for (reg_s_f) |v| {
            if (!std.math.isFinite(v)) return error.ParityTestFailed;
        }

        std.debug.print(
            "gpu-nax gdn_chunk wave4z S={d}: p1_smem_qk(cos_w={d:.7} cos_u={d:.7} cos_a={d:.7} cos_gc={d:.7} cos_y={d:.7} cos_s={d:.7} 2x=exact) p2_reg_u(vs_dv8_smem=0ulp 2x=exact) -> PASS\n",
            .{ seq_len, cos_w, cos_u, cos_a, cos_gc, cos_y_p1, cos_s_p1 },
        );
    }
}

/// Wave 5D accuracy audit for `WY_H_SPLIT2` (`0` = current BF16 state trunc + fast::exp2 vs `1` = two-term H split + exact exp vs `2` = +vn_dec split)
/// at Qwen4 `S=8,192` (`128` chunks, `hk=16, hv=32, dk=128, dv=128`) against an exact `f64` chunkwise reference on `hv=0`.
pub fn runWave5dGdnAccuracyAudit(st: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    const alloc = std.heap.c_allocator;
    const batch: c_int = 1;
    const seq_len: c_int = 8192;
    const s_u: usize = 8192;
    const n_chunks: usize = 128;
    const hk: c_int = 16;
    const hv: c_int = 32;
    const hk_u: usize = 16;
    const hv_u: usize = 32;
    const dk_u: usize = 128;
    const dv_u: usize = 128;

    const q_raw = try alloc.alloc(u16, s_u * hk_u * dk_u);
    defer alloc.free(q_raw);
    const k_raw = try alloc.alloc(u16, s_u * hk_u * dk_u);
    defer alloc.free(k_raw);
    const v_raw = try alloc.alloc(u16, s_u * hv_u * dv_u);
    defer alloc.free(v_raw);
    const g_raw = try alloc.alloc(u16, s_u * hv_u);
    defer alloc.free(g_raw);
    const b_raw = try alloc.alloc(u16, s_u * hv_u);
    defer alloc.free(b_raw);

    var prng = std.Random.DefaultPrng.init(0x5D_6D41_8192);
    const rnd = prng.random();
    const inv_rms_norm: f32 = 1.0 / @sqrt(@as(f32, 128.0));
    for (0..s_u * hk_u) |row| {
        const base = row * dk_u;
        var sq_q: f32 = 0.0;
        var sq_k: f32 = 0.0;
        for (0..dk_u) |d| {
            const qv = rnd.floatNorm(f32);
            const kv = rnd.floatNorm(f32);
            sq_q += qv * qv;
            sq_k += kv * kv;
            q_raw[base + d] = host.bf16Bits(qv);
            k_raw[base + d] = host.bf16Bits(kv);
        }
        const iq = 1.0 / @sqrt(sq_q + 1e-6);
        const ik = 1.0 / @sqrt(sq_k + 1e-6);
        for (0..dk_u) |d| {
            q_raw[base + d] = host.bf16Bits(host.bf16Value(q_raw[base + d]) * iq * inv_rms_norm * 4.0);
            k_raw[base + d] = host.bf16Bits(host.bf16Value(k_raw[base + d]) * ik);
        }
    }
    for (v_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.5);
    for (g_raw) |*p| p.* = host.bf16Bits(0.95 + rnd.float(f32) * 0.049);
    for (b_raw) |*p| p.* = host.bf16Bits(0.05 + rnd.float(f32) * 0.35);

    const q_arr = mlx.mlx_array_new_data(q_raw.ptr, &[_]c_int{ batch, seq_len, hk, 128 }, 4, .bfloat16);
    defer _ = mlx.mlx_array_free(q_arr);
    const k_arr = mlx.mlx_array_new_data(k_raw.ptr, &[_]c_int{ batch, seq_len, hk, 128 }, 4, .bfloat16);
    defer _ = mlx.mlx_array_free(k_arr);
    const v_arr = mlx.mlx_array_new_data(v_raw.ptr, &[_]c_int{ batch, seq_len, hv, 128 }, 4, .bfloat16);
    defer _ = mlx.mlx_array_free(v_arr);
    const g_arr = mlx.mlx_array_new_data(g_raw.ptr, &[_]c_int{ batch, seq_len, hv }, 3, .bfloat16);
    defer _ = mlx.mlx_array_free(g_arr);
    const b_arr = mlx.mlx_array_new_data(b_raw.ptr, &[_]c_int{ batch, seq_len, hv }, 3, .bfloat16);
    defer _ = mlx.mlx_array_free(b_arr);

    var ssm_zero = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ssm_zero);
    try mlx.check(mlx.mlx_zeros(&ssm_zero, &[_]c_int{ batch, hv, 128, 128 }, 4, .float32, st));
    try mlx.check(mlx.mlx_array_eval(ssm_zero));

    var prep = try dispatchPrepFusedMode(q_arr, k_arr, v_arr, g_arr, b_arr, batch, seq_len, hk, hv, .bfloat16, .bfloat16, .bfloat16, true, false, false, true, false, st);
    defer prep.deinit();
    const pev = mlx.mlx_vector_array_new_data(&.{ prep.w, prep.u, prep.a, prep.g_cum }, 4);
    defer _ = mlx.mlx_vector_array_free(pev);
    try mlx.check(mlx.mlx_eval(pev));

    const w_ptr = mlx.mlx_array_data_bfloat16(prep.w) orelse return error.ParityTestFailed;
    const u_ptr = mlx.mlx_array_data_bfloat16(prep.u) orelse return error.ParityTestFailed;
    const a_ptr = mlx.mlx_array_data_bfloat16(prep.a) orelse return error.ParityTestFailed;
    const gc_ptr = mlx.mlx_array_data_float32(prep.g_cum) orelse return error.ParityTestFailed;

    // Exact f64 reference for hv=0 across all 128 chunks
    const ref_y0 = try alloc.alloc(f64, s_u * dv_u);
    defer alloc.free(ref_y0);
    const ref_h0 = try alloc.alloc(f64, dv_u * dk_u);
    defer alloc.free(ref_h0);
    @memset(ref_h0, 0.0);
    const wh_buf = try alloc.alloc(f64, 64 * dv_u);
    defer alloc.free(wh_buf);
    const qh_buf = try alloc.alloc(f64, 64 * dv_u);
    defer alloc.free(qh_buf);
    const vn_buf = try alloc.alloc(f64, 64 * dv_u);
    defer alloc.free(vn_buf);
    const vn_dec_buf = try alloc.alloc(f64, 64 * dv_u);
    defer alloc.free(vn_dec_buf);

    for (0..n_chunks) |c| {
        const wu_base = c * 64 * 128;
        const a_base = c * 64 * 64;
        const gc_base = c * 64;
        const gc_last: f64 = gc_ptr[gc_base + 63];
        const decay_last = @exp(gc_last);
        for (0..64) |r| {
            const w_row = w_ptr[wu_base + r * 128 ..][0..128];
            const q_row = q_raw[(c * 64 + r) * hk_u * 128 ..][0..128];
            const eg = @exp(@as(f64, gc_ptr[gc_base + r]));
            const dec = @exp(gc_last - @as(f64, gc_ptr[gc_base + r]));
            for (0..dv_u) |d| {
                const h_row = ref_h0[d * 128 ..][0..128];
                var swh: f64 = 0.0;
                var sqh: f64 = 0.0;
                for (0..128) |k_i| {
                    const hv_val = h_row[k_i];
                    swh += @as(f64, host.bf16Value(w_row[k_i])) * hv_val;
                    sqh += @as(f64, host.bf16Value(q_row[k_i])) * hv_val;
                }
                wh_buf[r * dv_u + d] = swh;
                qh_buf[r * dv_u + d] = sqh * eg;
                const vn = @as(f64, host.bf16Value(u_ptr[wu_base + r * 128 + d])) - swh;
                vn_buf[r * dv_u + d] = vn;
                vn_dec_buf[r * dv_u + d] = vn * dec;
            }
        }
        for (0..64) |r| {
            const y_row = ref_y0[(c * 64 + r) * dv_u ..][0..dv_u];
            const a_row = a_ptr[a_base + r * 64 ..][0..64];
            for (0..dv_u) |d| {
                var acc: f64 = qh_buf[r * dv_u + d];
                for (0..64) |j| {
                    acc += @as(f64, host.bf16Value(a_row[j])) * vn_buf[j * dv_u + d];
                }
                y_row[d] = acc;
            }
        }
        for (0..dv_u) |d| {
            const h_row = ref_h0[d * 128 ..][0..128];
            for (0..128) |k_i| {
                var acc: f64 = h_row[k_i] * decay_last;
                for (0..64) |r| {
                    const kv: f64 = host.bf16Value(k_raw[(c * 64 + r) * hk_u * 128 + k_i]);
                    acc += vn_dec_buf[r * dv_u + d] * kv;
                }
                h_row[k_i] = acc;
            }
        }
    }

    const ModeStats = struct { cos_st: f64, rmse_st: f64, cos_yt: f64, rmse_yt: f64 };
    var stats: [4]ModeStats = undefined;

    for ([_]c_int{ 0, 1, 2, 3 }) |hs| {
        const hs_idx: usize = @intCast(hs);
        var out0 = try dispatchStateOutSerialModeOptSplit(q_arr, k_arr, prep, ssm_zero, batch, seq_len, hk, hv, 8, 4, false, false, .float32, .bfloat16, true, false, false, false, true, false, true, false, hs, st);
        defer out0.deinit();
        var out1 = try dispatchStateOutSerialModeOptSplit(q_arr, k_arr, prep, ssm_zero, batch, seq_len, hk, hv, 8, 4, false, false, .float32, .bfloat16, true, false, false, false, true, false, true, false, hs, st);
        defer out1.deinit();
        const oev0 = mlx.mlx_vector_array_new_data(&.{ out0.y, out0.ssm_state }, 2);
        defer _ = mlx.mlx_vector_array_free(oev0);
        try mlx.check(mlx.mlx_eval(oev0));
        const oev1 = mlx.mlx_vector_array_new_data(&.{ out1.y, out1.ssm_state }, 2);
        defer _ = mlx.mlx_vector_array_free(oev1);
        try mlx.check(mlx.mlx_eval(oev1));

        const y0_ptr = mlx.mlx_array_data_bfloat16(out0.y) orelse return error.ParityTestFailed;
        const y1_ptr = mlx.mlx_array_data_bfloat16(out1.y) orelse return error.ParityTestFailed;
        const s0_ptr = mlx.mlx_array_data_float32(out0.ssm_state) orelse return error.ParityTestFailed;
        const s1_ptr = mlx.mlx_array_data_float32(out1.ssm_state) orelse return error.ParityTestFailed;

        // Full 32-head repeatability
        const y_tot = s_u * hv_u * dv_u;
        const s_tot = hv_u * dv_u * dk_u;
        for (0..y_tot) |idx| {
            if (y0_ptr[idx] != y1_ptr[idx]) return error.ParityTestFailed;
        }
        for (0..s_tot) |idx| {
            if (@as(u32, @bitCast(s0_ptr[idx])) != @as(u32, @bitCast(s1_ptr[idx]))) return error.ParityTestFailed;
        }

        // Accuracy on hv=0
        var dot_st: f64 = 0.0;
        var na_st: f64 = 0.0;
        var nb_st: f64 = 0.0;
        var sqe_st: f64 = 0.0;
        var max_st: f64 = 0.0;
        for (0..dv_u * dk_u) |idx| {
            const g: f64 = s0_ptr[idx];
            const r: f64 = ref_h0[idx];
            dot_st += g * r;
            na_st += g * g;
            nb_st += r * r;
            const d = g - r;
            sqe_st += d * d;
            if (@abs(d) > max_st) max_st = @abs(d);
        }
        const cos_st = dot_st / (@sqrt(na_st * nb_st) + 1e-30);
        const rmse_st = @sqrt(sqe_st / @as(f64, dv_u * dk_u));

        // Tail chunk (last 512 tokens) y for hv=0
        const tail_start: usize = s_u - 512;
        var dot_yt: f64 = 0.0;
        var na_yt: f64 = 0.0;
        var nb_yt: f64 = 0.0;
        var sqe_yt: f64 = 0.0;
        var max_yt: f64 = 0.0;
        for (tail_start..s_u) |t_i| {
            for (0..dv_u) |d| {
                const g: f64 = host.bf16Value(y0_ptr[(t_i * hv_u + 0) * dv_u + d]);
                const r: f64 = ref_y0[t_i * dv_u + d];
                dot_yt += g * r;
                na_yt += g * g;
                nb_yt += r * r;
                const df = g - r;
                sqe_yt += df * df;
                if (@abs(df) > max_yt) max_yt = @abs(df);
            }
        }
        const cos_yt = dot_yt / (@sqrt(na_yt * nb_yt) + 1e-30);
        const rmse_yt = @sqrt(sqe_yt / @as(f64, 512 * dv_u));

        // Time 30 layers equivalent (5 iters x 6 calls batched, take min of 3 trials)
        const monoNs = struct {
            fn now() i64 {
                var ts: std.c.timespec = undefined;
                _ = std.c.clock_gettime(.MONOTONIC, &ts);
                return @as(i64, @intCast(ts.sec)) * 1_000_000_000 + @as(i64, @intCast(ts.nsec));
            }
        }.now;
        var min_ms: f64 = 1e9;
        for (0..3) |_| {
            var outs: [6]GdnChunkOut = undefined;
            var ev_a: [12]mlx.mlx_array = undefined;
            const t0 = monoNs();
            for (0..6) |ti| {
                outs[ti] = try dispatchStateOutSerialModeOptSplit(q_arr, k_arr, prep, ssm_zero, batch, seq_len, hk, hv, 8, 4, false, false, .float32, .bfloat16, true, false, false, false, true, false, true, false, hs, st);
                ev_a[ti * 2] = outs[ti].y;
                ev_a[ti * 2 + 1] = outs[ti].ssm_state;
            }
            const tev = mlx.mlx_vector_array_new_data(&ev_a, 12);
            defer _ = mlx.mlx_vector_array_free(tev);
            try mlx.check(mlx.mlx_eval(tev));
            const dt_ms = @as(f64, @floatFromInt(monoNs() - t0)) / 1e6;
            for (&outs) |*o| o.deinit();
            const equiv30 = dt_ms * 5.0; // 6 * 5 = 30 GDN layers
            if (equiv30 < min_ms) min_ms = equiv30;
        }

        stats[hs_idx] = .{ .cos_st = cos_st, .rmse_st = rmse_st, .cos_yt = cos_yt, .rmse_yt = rmse_yt };
        std.debug.print(
            "  [w5d-gdn S=8192 WY_H_SPLIT2={d}] st(cos={d:.7} rmse={e:.3} max={e:.3}) y_tail(cos={d:.7} rmse={e:.3} max={e:.3}) 30L_ms={d:.2} repeat=exact\n",
            .{ hs, cos_st, rmse_st, max_st, cos_yt, rmse_yt, max_yt, min_ms },
        );
    }

    for ([_]usize{ 1, 2, 3 }) |hs_i| {
        if (stats[hs_i].cos_st < 0.9999 or stats[hs_i].cos_yt < 0.9999) {
            std.debug.print("gpu-nax gdn_chunk w5d audit: WY_H_SPLIT2={d} cosine below 0.9999!\n", .{hs_i});
            return error.ParityTestFailed;
        }
    }
}

/// GPU parity test for bugfixes #3, #4, and #5:
///   a) `PAR_ANY` (`SEG_G=4` at `DV_SPLIT=8` and `SEG_G=8` at `DV_SPLIT=16`, tail `S=512,576,1024`) with `seg_dt=.float32` vs serial `f32` baseline (`cos >= 0.999999`).
///   b) `WY_V4=1` at `DV_SPLIT=2,4,8` (serial) and `DV_SPLIT=4,8` (parallel `SEG_G=2,4`) vs baseline + 2x bit-exact repeat.
///   c) `NGQ_FAST=1` parity on `epilogue` (`S=512`, `cos >= 0.99999` vs `NGQ_FAST=0`, 0-ULP repeat).
pub fn runBugfixGdnParity(st: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    const alloc = std.heap.c_allocator;
    const batch: c_int = 1;
    const hk: c_int = 16;
    const hv: c_int = 32;
    const dk: c_int = 128;
    const dv: c_int = 128;
    const hk_u: usize = @intCast(hk);
    const hv_u: usize = @intCast(hv);
    const dk_u: usize = @intCast(dk);
    const dv_u: usize = @intCast(dv);

    const readF32 = struct {
        fn run(a: std.mem.Allocator, arr: mlx.mlx_array, count: usize, s: mlx.mlx_stream) ![]f32 {
            var f_arr = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(f_arr);
            try mlx.check(mlx.mlx_astype(&f_arr, arr, .float32, s));
            try mlx.check(mlx.mlx_array_eval(f_arr));
            const ptr = mlx.mlx_array_data_float32(f_arr) orelse return error.ParityTestFailed;
            return try a.dupe(f32, ptr[0..count]);
        }
    }.run;

    const calcCos = struct {
        fn run(got: []const f32, ref: []const f32) struct { cos: f64, max_abs: f64, all_finite: bool } {
            var dot: f64 = 0.0;
            var na: f64 = 0.0;
            var nb: f64 = 0.0;
            var max_abs: f64 = 0.0;
            var all_finite: bool = true;
            for (got, ref) |gv, rv| {
                if (!std.math.isFinite(gv) or !std.math.isFinite(rv)) all_finite = false;
                const gf: f64 = gv;
                const rf: f64 = rv;
                dot += gf * rf;
                na += gf * gf;
                nb += rf * rf;
                const d = @abs(gf - rf);
                if (d > max_abs) max_abs = d;
            }
            return .{
                .cos = if (all_finite) dot / (@sqrt(na * nb) + 1e-30) else 0.0,
                .max_abs = max_abs,
                .all_finite = all_finite,
            };
        }
    }.run;

    const expectBf16Bits = struct {
        fn run(cand: mlx.mlx_array, ref: mlx.mlx_array, count: usize, label: []const u8) !void {
            const ev = mlx.mlx_vector_array_new_data(&.{ cand, ref }, 2);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));
            const cp = mlx.mlx_array_data_bfloat16(cand) orelse return error.ParityTestFailed;
            const rp = mlx.mlx_array_data_bfloat16(ref) orelse return error.ParityTestFailed;
            for (0..count) |idx| {
                if (cp[idx] != rp[idx]) {
                    std.debug.print("gpu-nax gdn_chunk bugfix 0-ULP bf16 mismatch ({s}) idx={d}: got=0x{x:0>4} ref=0x{x:0>4}\n", .{ label, idx, cp[idx], rp[idx] });
                    return error.ParityTestFailed;
                }
            }
        }
    }.run;

    const expectF32Bits = struct {
        fn run(cand: mlx.mlx_array, ref: mlx.mlx_array, count: usize, label: []const u8) !void {
            const ev = mlx.mlx_vector_array_new_data(&.{ cand, ref }, 2);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));
            const cp = mlx.mlx_array_data_float32(cand) orelse return error.ParityTestFailed;
            const rp = mlx.mlx_array_data_float32(ref) orelse return error.ParityTestFailed;
            for (0..count) |idx| {
                const cb: u32 = @bitCast(cp[idx]);
                const rb: u32 = @bitCast(rp[idx]);
                if (cb != rb) {
                    std.debug.print("gpu-nax gdn_chunk bugfix 0-ULP f32 mismatch ({s}) idx={d}: got=0x{x:0>8} ref=0x{x:0>8}\n", .{ label, idx, cb, rb });
                    return error.ParityTestFailed;
                }
            }
        }
    }.run;

    // a) PAR_ANY (SEG_G=4 DV_SPLIT=8 and SEG_G=8 DV_SPLIT=16, tail S=512/576/1024) with f32 segment state vs serial f32 baseline
    // b) WY_V4=1 at DV_SPLIT=2,4,8 (serial) and DV_SPLIT=4,8 (parallel SEG_G=2,4)
    for ([_]c_int{ 512, 576, 1024 }) |seq_len| {
        const s_u: usize = @intCast(seq_len);
        const n_chunks = @divExact(seq_len, 64);
        const y_cnt = s_u * hv_u * dv_u;
        const st_cnt = hv_u * dv_u * dk_u;

        const q_raw = try alloc.alloc(u16, s_u * hk_u * dk_u);
        defer alloc.free(q_raw);
        const k_raw = try alloc.alloc(u16, s_u * hk_u * dk_u);
        defer alloc.free(k_raw);
        const v_raw = try alloc.alloc(u16, s_u * hv_u * dv_u);
        defer alloc.free(v_raw);
        const g_raw = try alloc.alloc(u16, s_u * hv_u);
        defer alloc.free(g_raw);
        const beta_raw = try alloc.alloc(u16, s_u * hv_u);
        defer alloc.free(beta_raw);
        const ssm_f32 = try alloc.alloc(f32, st_cnt);
        defer alloc.free(ssm_f32);
        const ssm_bf = try alloc.alloc(u16, st_cnt);
        defer alloc.free(ssm_bf);

        var prng = std.Random.DefaultPrng.init(0xB09F_1000 + s_u);
        const rnd = prng.random();
        const qk_sc: f32 = 1.0 / @sqrt(128.0);
        for (q_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * qk_sc);
        for (k_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * qk_sc);
        for (v_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.4);
        for (g_raw) |*p| p.* = host.bf16Bits(0.55 + 0.43 * rnd.float(f32));
        for (beta_raw) |*p| p.* = host.bf16Bits(0.1 + 0.8 * rnd.float(f32));
        for (ssm_f32, ssm_bf) |*pf, *pb| {
            const b = host.bf16Bits(rnd.floatNorm(f32) * 0.2);
            pb.* = b;
            pf.* = host.bf16Value(b);
        }

        const q_arr = mlx.mlx_array_new_data(q_raw.ptr, &[_]c_int{ batch, seq_len, hk, dk }, 4, .bfloat16);
        defer _ = mlx.mlx_array_free(q_arr);
        const k_arr = mlx.mlx_array_new_data(k_raw.ptr, &[_]c_int{ batch, seq_len, hk, dk }, 4, .bfloat16);
        defer _ = mlx.mlx_array_free(k_arr);
        const v_arr = mlx.mlx_array_new_data(v_raw.ptr, &[_]c_int{ batch, seq_len, hv, dv }, 4, .bfloat16);
        defer _ = mlx.mlx_array_free(v_arr);
        const g_arr = mlx.mlx_array_new_data(g_raw.ptr, &[_]c_int{ batch, seq_len, hv }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(g_arr);
        const beta_arr = mlx.mlx_array_new_data(beta_raw.ptr, &[_]c_int{ batch, seq_len, hv }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(beta_arr);
        const ssm_f32_arr = mlx.mlx_array_new_data(ssm_f32.ptr, &[_]c_int{ batch, hv, dv, dk }, 4, .float32);
        defer _ = mlx.mlx_array_free(ssm_f32_arr);
        const ssm_bf_arr = mlx.mlx_array_new_data(ssm_bf.ptr, &[_]c_int{ batch, hv, dv, dk }, 4, .bfloat16);
        defer _ = mlx.mlx_array_free(ssm_bf_arr);

        var prep = try dispatchPrepFusedMode(q_arr, k_arr, v_arr, g_arr, beta_arr, batch, seq_len, hk, hv, .bfloat16, .bfloat16, .bfloat16, true, false, false, false, false, st);
        defer prep.deinit();

        // Serial f32 baseline (OutT=float32 for high-precision segment-state verification)
        var ser_f32 = try dispatchStateOutSerialMode(q_arr, k_arr, prep, ssm_f32_arr, batch, seq_len, hk, hv, 4, 4, false, true, .float32, .float32, false, false, false, false, false, st);
        defer ser_f32.deinit();
        const ser_yf = try readF32(alloc, ser_f32.y, y_cnt, st);
        defer alloc.free(ser_yf);
        const ser_sf = try readF32(alloc, ser_f32.ssm_state, st_cnt, st);
        defer alloc.free(ser_sf);

        // a) PAR_ANY with seg_dt = .float32 and Pass 2a DV_SPLIT = 8 (SEG_G = 4) and DV_SPLIT = 16 (SEG_G = 8 for S=512,1024)
        for ([_]struct { seg_g: c_int, dv2a: c_int }{
            .{ .seg_g = 4, .dv2a = 8 },
            .{ .seg_g = 8, .dv2a = 16 },
        }) |cfg_p| {
            if (n_chunks < cfg_p.seg_g) continue;
            if (cfg_p.seg_g == 8 and seq_len == 576) continue;
            var p2a = try dispatchParPass2aDvSegMode(prep, k_arr, ssm_f32_arr, batch, n_chunks, hk, hv, cfg_p.seg_g, cfg_p.dv2a, false, true, .float32, false, .float32, st);
            defer p2a.deinit();
            var p2b = try dispatchParPass2bSegMode(p2a.h_b1, p2a.b_seg, p2a.m_seg, batch, hv, cfg_p.seg_g, .float32, .float32, st);
            defer {
                p2b.deinitBounds();
                _ = mlx.mlx_array_free(p2b.state_out);
            }
            const p2c = try dispatchParPass2cMode(q_arr, k_arr, prep, ssm_f32_arr, p2a.h_b1, p2b, batch, seq_len, hk, hv, cfg_p.seg_g, 8, false, true, .float32, .float32, true, false, false, false, false, st);
            defer _ = mlx.mlx_array_free(p2c.y);

            const par_yf = try readF32(alloc, p2c.y, y_cnt, st);
            defer alloc.free(par_yf);
            const par_sf = try readF32(alloc, p2b.state_out, st_cnt, st);
            defer alloc.free(par_sf);
            const my = calcCos(par_yf, ser_yf);
            const ms = calcCos(par_sf, ser_sf);
            if (!my.all_finite or !ms.all_finite or my.cos < 0.999999 or ms.cos < 0.999999) {
                std.debug.print("gpu-nax gdn_chunk bugfix PAR_ANY f32 S={d} SEG_G={d} DV2A={d}: cos_y={d:.8} cos_s={d:.8} finite={}/{}\n", .{ seq_len, cfg_p.seg_g, cfg_p.dv2a, my.cos, ms.cos, my.all_finite, ms.all_finite });
                return error.ParityTestFailed;
            }
        }

        // b) WY_V4=1 parity at S=512 and S=1024 (serial DV_SPLIT=2,4,8 and parallel SEG_G=2,4 DV_SPLIT=4,8)
        if (seq_len == 512 or seq_len == 1024) {
            var base_bf = try dispatchStateOutSerialMode(q_arr, k_arr, prep, ssm_bf_arr, batch, seq_len, hk, hv, 4, 4, false, true, .bfloat16, .bfloat16, false, false, false, false, false, st);
            defer base_bf.deinit();
            const base_yf = try readF32(alloc, base_bf.y, y_cnt, st);
            defer alloc.free(base_yf);
            const base_sf = try readF32(alloc, base_bf.ssm_state, st_cnt, st);
            defer alloc.free(base_sf);

            for ([_]c_int{ 2, 4, 8 }) |dv_s| {
                const nsg_s: c_int = if (dv_s == 2) 8 else 4;
                var v4_0 = try dispatchStateOutSerialMode(q_arr, k_arr, prep, ssm_bf_arr, batch, seq_len, hk, hv, dv_s, nsg_s, false, true, .bfloat16, .bfloat16, true, false, true, false, false, st);
                defer v4_0.deinit();
                var v4_1 = try dispatchStateOutSerialMode(q_arr, k_arr, prep, ssm_bf_arr, batch, seq_len, hk, hv, dv_s, nsg_s, false, true, .bfloat16, .bfloat16, true, false, true, false, false, st);
                defer v4_1.deinit();

                try expectBf16Bits(v4_0.y, v4_1.y, y_cnt, "wy_v4 serial repeat y");
                try expectBf16Bits(v4_0.ssm_state, v4_1.ssm_state, st_cnt, "wy_v4 serial repeat s");
                const v4_yf = try readF32(alloc, v4_0.y, y_cnt, st);
                defer alloc.free(v4_yf);
                const v4_sf = try readF32(alloc, v4_0.ssm_state, st_cnt, st);
                defer alloc.free(v4_sf);
                const my = calcCos(v4_yf, base_yf);
                const ms = calcCos(v4_sf, base_sf);
                if (!my.all_finite or !ms.all_finite or my.cos < 0.99999 or ms.cos < 0.99999) {
                    std.debug.print("gpu-nax gdn_chunk bugfix WY_V4 serial S={d} DV={d}: cos_y={d:.7} cos_s={d:.7}\n", .{ seq_len, dv_s, my.cos, ms.cos });
                    return error.ParityTestFailed;
                }
            }

            // Parallel WY_V4=1 at SEG_G=2 and SEG_G=4 across DV_SPLIT=4,8
            for ([_]c_int{ 2, 4 }) |vg| {
                var p2a_v = try dispatchParPass2aDvMode(prep, k_arr, ssm_bf_arr, batch, n_chunks, hk, hv, vg, 8, false, true, .bfloat16, false, st);
                defer p2a_v.deinit();
                var p2b_v: Par2bOut = .{ .h_bounds = .{ .ctx = null }, .state_out = .{ .ctx = null } };
                if (vg != 2) {
                    p2b_v = try dispatchParPass2b(p2a_v.h_b1, p2a_v.b_seg, p2a_v.m_seg, batch, hv, vg, .bfloat16, st);
                }
                defer {
                    p2b_v.deinitBounds();
                    if (p2b_v.state_out.ctx != null) _ = mlx.mlx_array_free(p2b_v.state_out);
                }
                for ([_]c_int{ 4, 8 }) |dv_p| {
                    var vp0 = try dispatchParPass2cMode(q_arr, k_arr, prep, ssm_bf_arr, p2a_v.h_b1, p2b_v, batch, seq_len, hk, hv, vg, dv_p, false, true, .bfloat16, .bfloat16, true, false, true, false, false, st);
                    defer vp0.deinit();
                    var vp1 = try dispatchParPass2cMode(q_arr, k_arr, prep, ssm_bf_arr, p2a_v.h_b1, p2b_v, batch, seq_len, hk, hv, vg, dv_p, false, true, .bfloat16, .bfloat16, true, false, true, false, false, st);
                    defer vp1.deinit();
                    try expectBf16Bits(vp0.y, vp1.y, y_cnt, "wy_v4 par repeat y");
                    const vpy = try readF32(alloc, vp0.y, y_cnt, st);
                    defer alloc.free(vpy);
                    const myp = calcCos(vpy, base_yf);
                    if (!myp.all_finite or myp.cos < 0.99999) {
                        std.debug.print("gpu-nax gdn_chunk bugfix WY_V4 par S={d} SEG_G={d} DV={d}: cos_y={d:.7}\n", .{ seq_len, vg, dv_p, myp.cos });
                        return error.ParityTestFailed;
                    }
                    if (vg == 2) {
                        try expectBf16Bits(vp0.ssm_state, vp1.ssm_state, st_cnt, "wy_v4 par g2 repeat s");
                        const vps = try readF32(alloc, vp0.ssm_state, st_cnt, st);
                        defer alloc.free(vps);
                        const msp = calcCos(vps, base_sf);
                        if (!msp.all_finite or msp.cos < 0.99999) {
                            std.debug.print("gpu-nax gdn_chunk bugfix WY_V4 par g2 S={d} DV={d}: cos_s={d:.7}\n", .{ seq_len, dv_p, msp.cos });
                            return error.ParityTestFailed;
                        }
                    }
                }
            }
        }
    }

    // c) TNX_GDN_NGQ_FAST=1 parity on epilogue (S=512, cos >= 0.99999 vs NGQ_FAST=0, 0-ULP repeat)
    {
        const epilogue = @import("epilogue.zig");
        const s_epi: c_int = 512;
        const s_epi_u: usize = @intCast(s_epi);
        const z_off: c_int = 0;
        const z_stride: c_int = hv * dv;
        const n_blk: usize = @divExact(hv_u, 2);
        const cols: usize = hv_u * dv_u;

        const y_raw = try alloc.alloc(u16, s_epi_u * cols);
        defer alloc.free(y_raw);
        const z_raw = try alloc.alloc(u16, s_epi_u * cols);
        defer alloc.free(z_raw);
        const nw_raw = try alloc.alloc(u16, dv_u);
        defer alloc.free(nw_raw);

        var prng = std.Random.DefaultPrng.init(0xE911_0512);
        const rnd = prng.random();
        for (y_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 0.5);
        for (z_raw) |*p| p.* = host.bf16Bits(rnd.floatNorm(f32) * 1.2);
        for (nw_raw) |*p| p.* = host.bf16Bits(0.8 + rnd.float(f32) * 0.4);

        const y_arr = mlx.mlx_array_new_data(y_raw.ptr, &[_]c_int{ 1, s_epi, hv, dv }, 4, .bfloat16);
        defer _ = mlx.mlx_array_free(y_arr);
        const z_arr = mlx.mlx_array_new_data(z_raw.ptr, &[_]c_int{ 1, s_epi, z_stride }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(z_arr);
        const nw_arr = mlx.mlx_array_new_data(nw_raw.ptr, &[_]c_int{dv}, 1, .bfloat16);
        defer _ = mlx.mlx_array_free(nw_arr);

        const deqNgq = struct {
            fn run(a: std.mem.Allocator, q_a: mlx.mlx_array, s_a: mlx.mlx_array, rows: usize, nb: usize, ncols: usize, stream: mlx.mlx_stream) ![]f32 {
                var q_i32 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(q_i32);
                try mlx.check(mlx.mlx_astype(&q_i32, q_a, .int32, stream));
                const ev = mlx.mlx_vector_array_new_data(&.{ q_i32, s_a }, 2);
                defer _ = mlx.mlx_vector_array_free(ev);
                try mlx.check(mlx.mlx_eval(ev));
                const qp = (mlx.mlx_array_data_int32(q_i32) orelse return error.ParityTestFailed)[0 .. rows * ncols];
                const sp = (mlx.mlx_array_data_float32(s_a) orelse return error.ParityTestFailed)[0 .. nb * rows];
                const out = try a.alloc(f32, rows * ncols);
                for (0..rows) |r| {
                    for (0..nb) |bk| {
                        const sv: f32 = sp[bk * rows + r];
                        for (0..256) |d| out[r * ncols + bk * 256 + d] = @as(f32, @floatFromInt(qp[r * ncols + bk * 256 + d])) * sv;
                    }
                }
                return out;
            }
        }.run;

        for ([_]?c_int{ null, 4 }) |rps_ov| {
            var ngq_ref = try epilogue.gdnNormGateQuantPrefillMode(y_arr, z_arr, z_off, z_stride, nw_arr, 1e-6, hv, dv, s_epi, rps_ov, false, st);
            defer ngq_ref.deinit();
            var ngq_f0 = try epilogue.gdnNormGateQuantPrefillMode(y_arr, z_arr, z_off, z_stride, nw_arr, 1e-6, hv, dv, s_epi, rps_ov, true, st);
            defer ngq_f0.deinit();
            var ngq_f1 = try epilogue.gdnNormGateQuantPrefillMode(y_arr, z_arr, z_off, z_stride, nw_arr, 1e-6, hv, dv, s_epi, rps_ov, true, st);
            defer ngq_f1.deinit();

            // 0-ULP repeat on NGQ_FAST=1 (both q int8 and s f32)
            var q0_i32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q0_i32);
            var q1_i32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q1_i32);
            try mlx.check(mlx.mlx_astype(&q0_i32, ngq_f0.q, .int32, st));
            try mlx.check(mlx.mlx_astype(&q1_i32, ngq_f1.q, .int32, st));
            const qev = mlx.mlx_vector_array_new_data(&.{ q0_i32, q1_i32 }, 2);
            defer _ = mlx.mlx_vector_array_free(qev);
            try mlx.check(mlx.mlx_eval(qev));
            const q0p = mlx.mlx_array_data_int32(q0_i32) orelse return error.ParityTestFailed;
            const q1p = mlx.mlx_array_data_int32(q1_i32) orelse return error.ParityTestFailed;
            for (0..s_epi_u * cols) |idx| {
                if (q0p[idx] != q1p[idx]) {
                    std.debug.print("gpu-nax gdn_chunk bugfix NGQ_FAST=1 repeat q mismatch at {d}\n", .{idx});
                    return error.ParityTestFailed;
                }
            }
            try expectF32Bits(ngq_f0.s, ngq_f1.s, n_blk * s_epi_u, "ngq_fast=1 repeat s");

            const ref_deq = try deqNgq(alloc, ngq_ref.q, ngq_ref.s, s_epi_u, n_blk, cols, st);
            defer alloc.free(ref_deq);
            const f0_deq = try deqNgq(alloc, ngq_f0.q, ngq_f0.s, s_epi_u, n_blk, cols, st);
            defer alloc.free(f0_deq);
            const m_epi = calcCos(f0_deq, ref_deq);
            if (!m_epi.all_finite or m_epi.cos < 0.99999) {
                std.debug.print("gpu-nax gdn_chunk bugfix NGQ_FAST=1 S=512 rps={any}: cos={d:.7} finite={}\n", .{ rps_ov, m_epi.cos, m_epi.all_finite });
                return error.ParityTestFailed;
            }
        }
    }

    // d) float32 non-PREWORK gdnChunkWyPrefill parity vs bfloat16 & exact CPU float64 reference
    for ([_]c_int{ 128, 512 }) |seq_f32| {
        const sf_u: usize = @intCast(seq_f32);
        const y_cnt_f = sf_u * hv_u * dv_u;
        const st_cnt_f = hv_u * dv_u * dk_u;

        const q_f32 = try alloc.alloc(f32, sf_u * hk_u * dk_u);
        defer alloc.free(q_f32);
        const k_f32 = try alloc.alloc(f32, sf_u * hk_u * dk_u);
        defer alloc.free(k_f32);
        const v_f32 = try alloc.alloc(f32, sf_u * hv_u * dv_u);
        defer alloc.free(v_f32);
        const g_f32 = try alloc.alloc(f32, sf_u * hv_u);
        defer alloc.free(g_f32);
        const beta_f32 = try alloc.alloc(f32, sf_u * hv_u);
        defer alloc.free(beta_f32);
        const ssm0_f32 = try alloc.alloc(f32, st_cnt_f);
        defer alloc.free(ssm0_f32);

        const q_bf = try alloc.alloc(u16, q_f32.len);
        defer alloc.free(q_bf);
        const k_bf = try alloc.alloc(u16, k_f32.len);
        defer alloc.free(k_bf);
        const v_bf = try alloc.alloc(u16, v_f32.len);
        defer alloc.free(v_bf);
        const g_bf = try alloc.alloc(u16, g_f32.len);
        defer alloc.free(g_bf);
        const beta_bf = try alloc.alloc(u16, beta_f32.len);
        defer alloc.free(beta_bf);

        var prng_f32 = std.Random.DefaultPrng.init(0xF32B_0000 + sf_u);
        const rnd_f32 = prng_f32.random();
        const qk_sc_f: f32 = 1.0 / @sqrt(128.0);
        for (q_f32, q_bf) |*pf, *pb| {
            const b = host.bf16Bits(rnd_f32.floatNorm(f32) * qk_sc_f);
            pb.* = b;
            pf.* = host.bf16Value(b);
        }
        for (k_f32, k_bf) |*pf, *pb| {
            const b = host.bf16Bits(rnd_f32.floatNorm(f32) * qk_sc_f);
            pb.* = b;
            pf.* = host.bf16Value(b);
        }
        for (v_f32, v_bf) |*pf, *pb| {
            const b = host.bf16Bits(rnd_f32.floatNorm(f32) * 0.4);
            pb.* = b;
            pf.* = host.bf16Value(b);
        }
        for (g_f32, g_bf) |*pf, *pb| {
            const b = host.bf16Bits(0.55 + 0.43 * rnd_f32.float(f32));
            pb.* = b;
            pf.* = host.bf16Value(b);
        }
        for (beta_f32, beta_bf) |*pf, *pb| {
            const b = host.bf16Bits(0.1 + 0.8 * rnd_f32.float(f32));
            pb.* = b;
            pf.* = host.bf16Value(b);
        }
        for (ssm0_f32) |*pf| pf.* = host.bf16Value(host.bf16Bits(rnd_f32.floatNorm(f32) * 0.2));

        const q32_arr = mlx.mlx_array_new_data(q_f32.ptr, &[_]c_int{ batch, seq_f32, hk, dk }, 4, .float32);
        defer _ = mlx.mlx_array_free(q32_arr);
        const k32_arr = mlx.mlx_array_new_data(k_f32.ptr, &[_]c_int{ batch, seq_f32, hk, dk }, 4, .float32);
        defer _ = mlx.mlx_array_free(k32_arr);
        const v32_arr = mlx.mlx_array_new_data(v_f32.ptr, &[_]c_int{ batch, seq_f32, hv, dv }, 4, .float32);
        defer _ = mlx.mlx_array_free(v32_arr);
        const g32_arr = mlx.mlx_array_new_data(g_f32.ptr, &[_]c_int{ batch, seq_f32, hv }, 3, .float32);
        defer _ = mlx.mlx_array_free(g32_arr);
        const b32_arr = mlx.mlx_array_new_data(beta_f32.ptr, &[_]c_int{ batch, seq_f32, hv }, 3, .float32);
        defer _ = mlx.mlx_array_free(b32_arr);
        const s32_arr = mlx.mlx_array_new_data(ssm0_f32.ptr, &[_]c_int{ batch, hv, dv, dk }, 4, .float32);
        defer _ = mlx.mlx_array_free(s32_arr);

        const qbf_arr = mlx.mlx_array_new_data(q_bf.ptr, &[_]c_int{ batch, seq_f32, hk, dk }, 4, .bfloat16);
        defer _ = mlx.mlx_array_free(qbf_arr);
        const kbf_arr = mlx.mlx_array_new_data(k_bf.ptr, &[_]c_int{ batch, seq_f32, hk, dk }, 4, .bfloat16);
        defer _ = mlx.mlx_array_free(kbf_arr);
        const vbf_arr = mlx.mlx_array_new_data(v_bf.ptr, &[_]c_int{ batch, seq_f32, hv, dv }, 4, .bfloat16);
        defer _ = mlx.mlx_array_free(vbf_arr);
        const gbf_arr = mlx.mlx_array_new_data(g_bf.ptr, &[_]c_int{ batch, seq_f32, hv }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(gbf_arr);
        const bbf_arr = mlx.mlx_array_new_data(beta_bf.ptr, &[_]c_int{ batch, seq_f32, hv }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(bbf_arr);

        var out_bf_ref = try gdnChunkWyPrefill(qbf_arr, kbf_arr, vbf_arr, gbf_arr, bbf_arr, s32_arr, .float32, st);
        defer out_bf_ref.deinit();
        const ref_y_f = try readF32(alloc, out_bf_ref.y, y_cnt_f, st);
        defer alloc.free(ref_y_f);
        const ref_s_f = try readF32(alloc, out_bf_ref.ssm_state, st_cnt_f, st);
        defer alloc.free(ref_s_f);

        for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |out_dt_f| {
            var out_f32 = try gdnChunkWyPrefill(q32_arr, k32_arr, v32_arr, g32_arr, b32_arr, s32_arr, out_dt_f, st);
            defer out_f32.deinit();
            const got_y_f = try readF32(alloc, out_f32.y, y_cnt_f, st);
            defer alloc.free(got_y_f);
            const got_s_f = try readF32(alloc, out_f32.ssm_state, st_cnt_f, st);
            defer alloc.free(got_s_f);
            const my_f = calcCos(got_y_f, ref_y_f);
            const ms_f = calcCos(got_s_f, ref_s_f);
            if (!my_f.all_finite or !ms_f.all_finite or my_f.cos < 0.99999 or ms_f.cos < 0.99999) {
                std.debug.print("gpu-nax gdn_chunk bugfix float32 S={d} out={s}: cos_y={d:.7} cos_s={d:.7} finite={}/{}\n", .{ seq_f32, @tagName(out_dt_f), my_f.cos, ms_f.cos, my_f.all_finite, ms_f.all_finite });
                return error.ParityTestFailed;
            }
        }
    }

    std.debug.print("gpu-nax gdn_chunk: bugfix parity (PAR_ANY f32 DV8/DV16 + WY_V4 DV2/4/8 + NGQ_FAST=1 S=512 + f32 non-PREWORK) -> ok\n", .{});
}
