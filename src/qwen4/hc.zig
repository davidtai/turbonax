//! Fused Hyper-Connection decode/verify kernels (`M = 1..16`, Qwen4-35B-A3B HINT8):
//!   - `hcNormRotWrite`: optional deferred `hcWrite` (`h += prev_out * prev_inj`) + per-stream RMSNorm * norm_w
//!     -> `(h_next, n4 [M, hc, hidden] bf16, n_rot [M, hc * hidden] f32)`.
//!   - `hcInject2Sig`: fused `n4 @ inj_w` -> `2 * sigmoid` -> `[M, hc, 1] bf16`.
//!   - `hcSiluRotUpMix`: fused `SiLU(down_out)` + `splitmix64` + `H=256` FWHT + `up` HINT8-RF GEMV + `sigmoid * n4`
//!     + mean across `hc` -> `mixed [M, hidden] bf16`.

const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const bf64 = @import("../w8a8/w8a8_block_f64.zig");
const host = @import("../host.zig");
const arrays = @import("../arrays.zig");
const hint8_gemv = @import("../w8a8/hint8_gemv.zig");
const SIGN_LUT_HEADER = @import("../w8a8/sign_lut.zig").SIGN_LUT_HEADER;

pub const SOURCE = @embedFile("hc.metal");
pub const MPP_HEADER = @embedFile("../mpp.metal");

var g_hc_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
const NormRotCfgKey = struct { m_rows: c_int, hc: c_int, hidden: c_int, with_write: bool, with_inj: bool, eps_bits: u32, rot_dt: mlx.mlx_dtype, par_stream: bool };
const UpMixCfgKey = struct { m_rows: c_int, hc: c_int, hidden: c_int, with_inj: bool, sum_partials: bool, rot_out_mode: u8, up_vec: bool, up_jhs: bool, nsg: c_int, col_sg: c_int, dec_v2: bool, rot_dt: mlx.mlx_dtype, bm: c_int, l2_ntg: c_int };
const InjectCfgKey = struct { hc: c_int, k_w: c_int, m_rows: c_int };
const NormRotDownCfgKey = struct { hc: c_int, hidden: c_int, n_down: c_int, m_rows: c_int, bm: c_int, rows_sg: c_int, nsg: c_int, ksplit: c_int, eps_bits: u32, with_write: bool, with_inj: bool, dec_v2: bool, l1_v3: bool, l1_ntg: c_int };
const SiluRotOnlyCfgKey = struct { m_rows: c_int, hc: c_int, sum_partials: bool, with_inj: bool };
const UpMixJhsOnlyCfgKey = struct { m_rows: c_int, hc: c_int, hidden: c_int, bm: c_int, nsg: c_int, col_sg: c_int, dec_v2: bool, up_jhs: bool };
const DownGemvCfgKey = struct { m_rows: c_int, k_tot: c_int, n_down: c_int, bm: c_int, nsg: c_int, sk: c_int, xt: mlx.mlx_dtype };
const Bf16NormDownCfgKey = struct { hc: c_int, hidden: c_int, n_down: c_int, m_rows: c_int, eps_bits: u32, with_write: bool, with_inj: bool };
const Bf16UpMixCfgKey = struct { hc: c_int, hidden: c_int, n_down: c_int, m_rows: c_int, with_inj: bool };
const NormQuantDecCfgKey = struct { hc: c_int, hidden: c_int, m_rows: c_int, eps_bits: u32, with_write: bool, with_inj: bool };
const NormQuantPrefillCfgKey = struct { hc: c_int, hidden: c_int, m_rows: c_int, eps_bits: u32, with_write: bool, with_inj: bool, bm_r: c_int, nsg: c_int, mt_steps: c_int, v2: bool, v3: bool, hiw: bool };
const UpMixPrefillCfgKey = struct { from_h: bool, hc: c_int, hidden: c_int, m_rows: c_int, bm: c_int, bn: c_int, nsg: c_int, v2: bool, use_htile: c_int, ot_rows: c_int, swz: c_int, up_fast: bool, mt_up: c_int, up_exp2: bool };
const UpMixQuantPrefillCfgKey = struct { hc: c_int, hidden: c_int, m_rows: c_int, bm: c_int, nsg: c_int, v2: bool, use_htile: c_int, ht_rows: c_int, ot_rows: c_int, swz: c_int, write_mixed: bool };
const DownSiluQuantRfPrefillCfgKey = struct { k_tot: c_int, m_rows: c_int, bm: c_int, nsg: c_int, v2: bool, db: bool, split_k: c_int };
const NormWriteDownSiluQuantRfPrefillCfgKey = struct { hc: c_int, hidden: c_int, m_rows: c_int, bm: c_int, nsg: c_int, eps_bits: u32, with_write: bool, with_inj: bool, split_k: c_int, mega_fast: bool, mega_regh: bool, mega_1pass: bool, part_f16: bool, mega_db2: bool };
const NormWriteDownMoeCfgKey = struct { hc: c_int, hidden: c_int, m_rows: c_int, bm: c_int, nsg: c_int, eps_bits: u32, with_inj: bool, split_k: c_int, part_f16: bool, sg_dt: mlx.mlx_dtype, mega_db2: bool };
const FullSitePrefillCfgKey = struct { hc: c_int, hidden: c_int, m_rows: c_int, bm: c_int, nsg: c_int, eps_bits: u32, with_write: bool, with_inj: bool };
const SiluQuantRfPartCfgKey = struct { m_rows: c_int, part_f16: bool };
const SiluQuantRfPartInjCfgKey = struct { m_rows: c_int, hc: c_int, part_f16: bool };
var g_norm_rot_cfgs: std.AutoHashMapUnmanaged(NormRotCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_up_mix_cfgs: std.AutoHashMapUnmanaged(UpMixCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_inject_cfgs: std.AutoHashMapUnmanaged(InjectCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_norm_rot_down_cfgs: std.AutoHashMapUnmanaged(NormRotDownCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_silu_rot_only_cfgs: std.AutoHashMapUnmanaged(SiluRotOnlyCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_up_mix_jhs_only_cfgs: std.AutoHashMapUnmanaged(UpMixJhsOnlyCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_down_gemv_cfgs: std.AutoHashMapUnmanaged(DownGemvCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_bf16_norm_down_cfgs: std.AutoHashMapUnmanaged(Bf16NormDownCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_bf16_up_mix_cfgs: std.AutoHashMapUnmanaged(Bf16UpMixCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_norm_quant_dec_cfgs: std.AutoHashMapUnmanaged(NormQuantDecCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_norm_quant_prefill_cfgs: std.AutoHashMapUnmanaged(NormQuantPrefillCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_norm_quant_prefill_non4_cfgs: std.AutoHashMapUnmanaged(NormQuantPrefillCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_up_mix_prefill_cfgs: std.AutoHashMapUnmanaged(UpMixPrefillCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_up_mix_quant_prefill_cfgs: std.AutoHashMapUnmanaged(UpMixQuantPrefillCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_down_silu_quant_rf_prefill_cfgs: std.AutoHashMapUnmanaged(DownSiluQuantRfPrefillCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_down_silu_quant_rf_prefill_split_cfgs: std.AutoHashMapUnmanaged(DownSiluQuantRfPrefillCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_silu_quant_rf_part_cfgs: std.AutoHashMapUnmanaged(SiluQuantRfPartCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_silu_quant_rf_part_inj_cfgs: std.AutoHashMapUnmanaged(SiluQuantRfPartInjCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_norm_write_down_silu_quant_rf_prefill_cfgs: std.AutoHashMapUnmanaged(NormWriteDownSiluQuantRfPrefillCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_norm_write_down_moe_cfgs: std.AutoHashMapUnmanaged(NormWriteDownMoeCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_norm_write_down_det5_cfgs: std.AutoHashMapUnmanaged(NormWriteDownMoeCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_full_site_prefill_cfgs: std.AutoHashMapUnmanaged(FullSitePrefillCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var norm_rot_kernel: ?mlx.mlx_fast_metal_kernel = null;
var norm_rot_write_kernel: ?mlx.mlx_fast_metal_kernel = null;
var norm_rot_par_kernel: ?mlx.mlx_fast_metal_kernel = null;
var norm_rot_par_write_kernel: ?mlx.mlx_fast_metal_kernel = null;
var inject_kernel: ?mlx.mlx_fast_metal_kernel = null;
var up_mix_kernel: ?mlx.mlx_fast_metal_kernel = null;
var up_mix_inj_kernel: ?mlx.mlx_fast_metal_kernel = null;
var up_mix2_kernel: ?mlx.mlx_fast_metal_kernel = null;
var up_mix2_inj_kernel: ?mlx.mlx_fast_metal_kernel = null;
var up_mix_rot_kernels: [8]?mlx.mlx_fast_metal_kernel = @splat(null);
var norm_rot_down_kernel: ?mlx.mlx_fast_metal_kernel = null;
var norm_rot_down_write_kernel: ?mlx.mlx_fast_metal_kernel = null;
var bf16_norm_down_kernel: ?mlx.mlx_fast_metal_kernel = null;
var bf16_norm_down_write_kernel: ?mlx.mlx_fast_metal_kernel = null;
var bf16_up_mix_kernel: ?mlx.mlx_fast_metal_kernel = null;
var bf16_up_mix_inj_kernel: ?mlx.mlx_fast_metal_kernel = null;
var norm_quant_dec_kernel: ?mlx.mlx_fast_metal_kernel = null;
var norm_quant_dec_write_kernel: ?mlx.mlx_fast_metal_kernel = null;
var norm_quant_prefill_kernel: ?mlx.mlx_fast_metal_kernel = null;
var norm_quant_prefill_write_kernel: ?mlx.mlx_fast_metal_kernel = null;
var norm_quant_prefill_non4_kernel: ?mlx.mlx_fast_metal_kernel = null;
var norm_quant_prefill_non4_write_kernel: ?mlx.mlx_fast_metal_kernel = null;
var silu_quant_rf_kernel: ?mlx.mlx_fast_metal_kernel = null;
var silu_quant_rf_part_kernels: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var silu_quant_rf_part_inj_kernels: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var up_mix_prefill_kernel: ?mlx.mlx_fast_metal_kernel = null;
var up_mix_prefill_from_h_kernel: ?mlx.mlx_fast_metal_kernel = null;
var up_mix_quant_prefill_from_h_kernel: ?mlx.mlx_fast_metal_kernel = null;
var up_mix_quant_only_prefill_from_h_kernel: ?mlx.mlx_fast_metal_kernel = null;
var silu_rot_only_kernels: [4]?mlx.mlx_fast_metal_kernel = .{ null, null, null, null };
var up_mix_jhs_only_kernel: ?mlx.mlx_fast_metal_kernel = null;
var down_gemv_kernel: ?mlx.mlx_fast_metal_kernel = null;
var down_silu_quant_rf_prefill_kernel: ?mlx.mlx_fast_metal_kernel = null;
var down_silu_quant_rf_prefill_split_kernel: ?mlx.mlx_fast_metal_kernel = null;
var norm_write_down_silu_quant_rf_prefill_kernels: [4]?mlx.mlx_fast_metal_kernel = @splat(null);
var norm_write_down_silu_quant_rf_prefill_split_kernels: [32]?mlx.mlx_fast_metal_kernel = @splat(null);
var norm_write_down_moe_split_kernels: [8]?mlx.mlx_fast_metal_kernel = @splat(null);
var norm_write_down_det5_split_kernels: [8]?mlx.mlx_fast_metal_kernel = @splat(null);
var full_site_prefill_kernel: ?mlx.mlx_fast_metal_kernel = null;
var full_site_prefill_write_kernel: ?mlx.mlx_fast_metal_kernel = null;

var g_norm_rot_kernels_atomic: [4]std.atomic.Value(?*anyopaque) = @splat(.init(null));
var g_inject_kernel_atomic: std.atomic.Value(?*anyopaque) = .init(null);
var g_up_mix_kernels_atomic: [4]std.atomic.Value(?*anyopaque) = @splat(.init(null));
var g_up_mix_rot_kernels_atomic: [8]std.atomic.Value(?*anyopaque) = @splat(.init(null));
var g_norm_rot_down_kernels_atomic: [2]std.atomic.Value(?*anyopaque) = @splat(.init(null));
var g_silu_rot_only_kernels_atomic: [4]std.atomic.Value(?*anyopaque) = @splat(.init(null));
var g_up_mix_jhs_only_kernel_atomic: std.atomic.Value(?*anyopaque) = .init(null);
var g_down_gemv_kernel_atomic: std.atomic.Value(?*anyopaque) = .init(null);

// Atomically cached L1/L2 env knobs (0/-1 = unset sentinel, refreshed via reloadHcEnv()).
var g_hc_dec_v2_flag: std.atomic.Value(u8) = .init(0);
var g_hc_full_bm_flag: std.atomic.Value(u8) = .init(0);
var g_hc_l1_v3_flag: std.atomic.Value(u8) = .init(0);
var g_hc_l1_bm1_flag: std.atomic.Value(u8) = .init(0);
var g_hc_l1_bm2_flag: std.atomic.Value(u8) = .init(0);
var g_hc_l2_col_sg_env: std.atomic.Value(c_int) = .init(-1);
var g_hc_l2_nsg_env: std.atomic.Value(c_int) = .init(-1);
var g_hc_l2_ntg_env: std.atomic.Value(c_int) = .init(-1);
var g_hc_down_nsg_env: std.atomic.Value(c_int) = .init(-1);
var g_hc_down_sk_env: std.atomic.Value(c_int) = .init(-1);
var g_hc_l1_rows_sg_env: std.atomic.Value(c_int) = .init(-1);
var g_hc_l1_nsg_env: std.atomic.Value(c_int) = .init(-1);
var g_hc_l1_ksplit_env: std.atomic.Value(c_int) = .init(-1);
var g_hc_l1_ntg_env: std.atomic.Value(c_int) = .init(-1);

// Lock-free flat config fast-paths for standard Qwen4 decode (hc=4, hidden=2048, n_down=256, m=1..32).
var g_hc_fast_eps_bits: std.atomic.Value(u32) = .init(0);
var g_l1_fast_cfgs: [33][2][2]std.atomic.Value(?*anyopaque) = @splat(@splat(@splat(.init(null))));
var g_l2_fast_cfgs: [33][2][2][2]std.atomic.Value(?*anyopaque) = @splat(@splat(@splat(@splat(.init(null)))));

/// Clears cached L1/L2 env knobs and flat fast-path configs so unit tests calling `setenv` take effect immediately.
pub fn reloadHcEnv() void {
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_hc_mu);
    g_hc_dec_v2_flag.store(0, .monotonic);
    g_hc_full_bm_flag.store(0, .monotonic);
    g_hc_l1_v3_flag.store(0, .monotonic);
    g_hc_l1_bm1_flag.store(0, .monotonic);
    g_hc_l1_bm2_flag.store(0, .monotonic);
    g_hc_l2_col_sg_env.store(-1, .monotonic);
    g_hc_l2_nsg_env.store(-1, .monotonic);
    g_hc_l2_ntg_env.store(-1, .monotonic);
    g_hc_down_nsg_env.store(-1, .monotonic);
    g_hc_down_sk_env.store(-1, .monotonic);
    g_hc_l1_rows_sg_env.store(-1, .monotonic);
    g_hc_l1_nsg_env.store(-1, .monotonic);
    g_hc_l1_ksplit_env.store(-1, .monotonic);
    g_hc_l1_ntg_env.store(-1, .monotonic);
    g_hc_fast_eps_bits.store(0, .release);
    for (&g_l1_fast_cfgs) |*m_row| {
        for (m_row) |*w_row| {
            for (w_row) |*slot| slot.store(null, .release);
        }
    }
    for (&g_l2_fast_cfgs) |*m_row| {
        for (m_row) |*sp_row| {
            for (sp_row) |*inj_row| {
                for (inj_row) |*slot| slot.store(null, .release);
            }
        }
    }
}

fn buildKernel(
    kname: [*:0]const u8,
    ins: []const [*:0]const u8,
    outs: []const [*:0]const u8,
    hdr: [:0]const u8,
) !mlx.mlx_fast_metal_kernel {
    const full_hdr = try std.fmt.allocPrintSentinel(std.heap.c_allocator, "{s}\n{s}", .{ SIGN_LUT_HEADER, hdr }, 0);
    defer std.heap.c_allocator.free(full_hdr);
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const kern = mlx.mlx_fast_metal_kernel_new(kname, iv, ov, SOURCE, full_hdr.ptr, true, false);
    if (kern.ctx == null) return error.MetalKernelCompileFailed;
    return kern;
}

fn getNormRotKernel(with_write: bool, par_stream: bool) !mlx.mlx_fast_metal_kernel {
    const a_idx: usize = (@as(usize, @intFromBool(par_stream)) << 1) | @as(usize, @intFromBool(with_write));
    if (g_norm_rot_kernels_atomic[a_idx].load(.acquire)) |ctx| return .{ .ctx = ctx };
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_hc_mu);
    if (par_stream) {
        const slot = if (with_write) &norm_rot_par_write_kernel else &norm_rot_par_kernel;
        if (slot.*) |k| {
            g_norm_rot_kernels_atomic[a_idx].store(k.ctx, .release);
            return k;
        }
        const k = if (with_write)
            try buildKernel("tnx_hc_norm_rot_par_write", &.{ "h_in", "norm_w", "inj_w", "prev_out", "prev_inj" }, &.{ "h_next", "n4", "n_rot", "inj_part" }, "#define HC_MODE 1\n#define HC_WITH_WRITE 1\n#define HC_PAR_STREAM 1\n")
        else
            try buildKernel("tnx_hc_norm_rot_par", &.{ "h_in", "norm_w", "inj_w" }, &.{ "n4", "n_rot", "inj_part" }, "#define HC_MODE 1\n#define HC_WITH_WRITE 0\n#define HC_PAR_STREAM 1\n");
        slot.* = k;
        g_norm_rot_kernels_atomic[a_idx].store(k.ctx, .release);
        return k;
    }
    const slot = if (with_write) &norm_rot_write_kernel else &norm_rot_kernel;
    if (slot.*) |k| {
        g_norm_rot_kernels_atomic[a_idx].store(k.ctx, .release);
        return k;
    }
    const k = if (with_write)
        try buildKernel("tnx_hc_norm_rot_write", &.{ "h_in", "norm_w", "inj_w", "prev_out", "prev_inj" }, &.{ "h_next", "n4", "n_rot", "inj" }, "#define HC_MODE 1\n#define HC_WITH_WRITE 1\n#define HC_PAR_STREAM 0\n")
    else
        try buildKernel("tnx_hc_norm_rot", &.{ "h_in", "norm_w", "inj_w" }, &.{ "n4", "n_rot", "inj" }, "#define HC_MODE 1\n#define HC_WITH_WRITE 0\n#define HC_PAR_STREAM 0\n");
    slot.* = k;
    g_norm_rot_kernels_atomic[a_idx].store(k.ctx, .release);
    return k;
}

fn getInjectKernel() !mlx.mlx_fast_metal_kernel {
    if (g_inject_kernel_atomic.load(.acquire)) |ctx| return .{ .ctx = ctx };
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_hc_mu);
    if (inject_kernel) |k| {
        g_inject_kernel_atomic.store(k.ctx, .release);
        return k;
    }
    const k = try buildKernel("tnx_hc_inject_2sig", &.{ "n4", "inj_w" }, &.{"inj"}, "#define HC_MODE 2\n");
    inject_kernel = k;
    g_inject_kernel_atomic.store(k.ctx, .release);
    return k;
}

fn getUpMixKernel(sum_partials: bool, with_inj_reduce: bool) !mlx.mlx_fast_metal_kernel {
    const a_idx: usize = (@as(usize, @intFromBool(sum_partials)) << 1) | @as(usize, @intFromBool(with_inj_reduce));
    if (g_up_mix_kernels_atomic[a_idx].load(.acquire)) |ctx| return .{ .ctx = ctx };
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_hc_mu);
    if (sum_partials) {
        if (with_inj_reduce) {
            if (up_mix2_inj_kernel) |k| {
                g_up_mix_kernels_atomic[a_idx].store(k.ctx, .release);
                return k;
            }
            const k = try buildKernel("tnx_hc_silu_rot_up_mix2_inj", &.{ "down_part", "up_q", "up_s", "n4", "inj_part" }, &.{ "mixed", "inj" }, "#define HC_MODE 3\n#define HC_SUM_PARTIALS 1\n#define HC_WITH_INJ_REDUCE 1\n");
            up_mix2_inj_kernel = k;
            g_up_mix_kernels_atomic[a_idx].store(k.ctx, .release);
            return k;
        }
        if (up_mix2_kernel) |k| {
            g_up_mix_kernels_atomic[a_idx].store(k.ctx, .release);
            return k;
        }
        const k = try buildKernel("tnx_hc_silu_rot_up_mix2", &.{ "down_part", "up_q", "up_s", "n4" }, &.{"mixed"}, "#define HC_MODE 3\n#define HC_SUM_PARTIALS 1\n#define HC_WITH_INJ_REDUCE 0\n");
        up_mix2_kernel = k;
        g_up_mix_kernels_atomic[a_idx].store(k.ctx, .release);
        return k;
    }
    if (with_inj_reduce) {
        if (up_mix_inj_kernel) |k| {
            g_up_mix_kernels_atomic[a_idx].store(k.ctx, .release);
            return k;
        }
        const k = try buildKernel("tnx_hc_silu_rot_up_mix_inj", &.{ "down_out", "up_q", "up_s", "n4", "inj_part" }, &.{ "mixed", "inj" }, "#define HC_MODE 3\n#define HC_SUM_PARTIALS 0\n#define HC_WITH_INJ_REDUCE 1\n");
        up_mix_inj_kernel = k;
        g_up_mix_kernels_atomic[a_idx].store(k.ctx, .release);
        return k;
    }
    if (up_mix_kernel) |k| {
        g_up_mix_kernels_atomic[a_idx].store(k.ctx, .release);
        return k;
    }
    const k = try buildKernel("tnx_hc_silu_rot_up_mix", &.{ "down_out", "up_q", "up_s", "n4" }, &.{"mixed"}, "#define HC_MODE 3\n#define HC_SUM_PARTIALS 0\n#define HC_WITH_INJ_REDUCE 0\n");
    up_mix_kernel = k;
    g_up_mix_kernels_atomic[a_idx].store(k.ctx, .release);
    return k;
}

fn getUpMixRotKernel(sum_partials: bool, with_inj_reduce: bool, rot_out_mode: u8) !mlx.mlx_fast_metal_kernel {
    const is_v2 = rot_out_mode == 2;
    const idx: usize = (@as(usize, @intFromBool(is_v2)) << 2) | (@as(usize, @intFromBool(sum_partials)) << 1) | @as(usize, @intFromBool(with_inj_reduce));
    if (g_up_mix_rot_kernels_atomic[idx].load(.acquire)) |ctx| return .{ .ctx = ctx };
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_hc_mu);
    const slot = &up_mix_rot_kernels[idx];
    if (slot.*) |k| {
        g_up_mix_rot_kernels_atomic[idx].store(k.ctx, .release);
        return k;
    }
    const names = [8][*:0]const u8{
        "tnx_hc_silu_rot_up_mix_rot",
        "tnx_hc_silu_rot_up_mix_rot_inj",
        "tnx_hc_silu_rot_up_mix2_rot",
        "tnx_hc_silu_rot_up_mix2_rot_inj",
        "tnx_hc_silu_rot_up_mix_rot_v2",
        "tnx_hc_silu_rot_up_mix_rot_v2_inj",
        "tnx_hc_silu_rot_up_mix2_rot_v2",
        "tnx_hc_silu_rot_up_mix2_rot_v2_inj",
    };
    const srcs = [8][:0]const u8{
        "#define HC_MODE 3\n#define HC_SUM_PARTIALS 0\n#define HC_WITH_INJ_REDUCE 0\n#define HC_WITH_ROT_OUT 1\n",
        "#define HC_MODE 3\n#define HC_SUM_PARTIALS 0\n#define HC_WITH_INJ_REDUCE 1\n#define HC_WITH_ROT_OUT 1\n",
        "#define HC_MODE 3\n#define HC_SUM_PARTIALS 1\n#define HC_WITH_INJ_REDUCE 0\n#define HC_WITH_ROT_OUT 1\n",
        "#define HC_MODE 3\n#define HC_SUM_PARTIALS 1\n#define HC_WITH_INJ_REDUCE 1\n#define HC_WITH_ROT_OUT 1\n",
        "#define HC_MODE 3\n#define HC_SUM_PARTIALS 0\n#define HC_WITH_INJ_REDUCE 0\n#define HC_WITH_ROT_OUT 2\n",
        "#define HC_MODE 3\n#define HC_SUM_PARTIALS 0\n#define HC_WITH_INJ_REDUCE 1\n#define HC_WITH_ROT_OUT 2\n",
        "#define HC_MODE 3\n#define HC_SUM_PARTIALS 1\n#define HC_WITH_INJ_REDUCE 0\n#define HC_WITH_ROT_OUT 2\n",
        "#define HC_MODE 3\n#define HC_SUM_PARTIALS 1\n#define HC_WITH_INJ_REDUCE 1\n#define HC_WITH_ROT_OUT 2\n",
    };
    const ins_1 = [_][*:0]const u8{ "down_out", "up_q", "up_s", "n4" };
    const ins_1_inj = [_][*:0]const u8{ "down_out", "up_q", "up_s", "n4", "inj_part" };
    const ins_2 = [_][*:0]const u8{ "down_part", "up_q", "up_s", "n4" };
    const ins_2_inj = [_][*:0]const u8{ "down_part", "up_q", "up_s", "n4", "inj_part" };
    const ins: []const [*:0]const u8 = if (sum_partials)
        (if (with_inj_reduce) &ins_2_inj else &ins_2)
    else
        (if (with_inj_reduce) &ins_1_inj else &ins_1);
    const outs: []const [*:0]const u8 = if (with_inj_reduce)
        &.{ "mixed", "mixed_rot", "inj" }
    else
        &.{ "mixed", "mixed_rot" };
    const k = try buildKernel(names[idx], ins, outs, srcs[idx]);
    slot.* = k;
    g_up_mix_rot_kernels_atomic[idx].store(k.ctx, .release);
    return k;
}

fn getNormRotDownKernel(with_write: bool) !mlx.mlx_fast_metal_kernel {
    const a_idx: usize = @intFromBool(with_write);
    if (g_norm_rot_down_kernels_atomic[a_idx].load(.acquire)) |ctx| return .{ .ctx = ctx };
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_hc_mu);
    const slot = if (with_write) &norm_rot_down_write_kernel else &norm_rot_down_kernel;
    if (slot.*) |k| {
        g_norm_rot_down_kernels_atomic[a_idx].store(k.ctx, .release);
        return k;
    }
    const k = if (with_write)
        try buildKernel("tnx_hc_norm_rot_down_write", &.{ "h_in", "norm_w", "down_q", "down_s", "inj_w", "prev_out", "prev_inj" }, &.{ "h_next", "n4", "down_part", "inj_part" }, "#define HC_MODE 8\n#define HC_WITH_WRITE 1\n")
    else
        try buildKernel("tnx_hc_norm_rot_down", &.{ "h_in", "norm_w", "down_q", "down_s", "inj_w" }, &.{ "n4", "down_part", "inj_part" }, "#define HC_MODE 8\n#define HC_WITH_WRITE 0\n");
    slot.* = k;
    g_norm_rot_down_kernels_atomic[a_idx].store(k.ctx, .release);
    return k;
}

fn getBf16NormDownKernel(with_write: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_hc_mu);
    const slot = if (with_write) &bf16_norm_down_write_kernel else &bf16_norm_down_kernel;
    if (slot.*) |k| return k;
    const k = if (with_write)
        try buildKernel("tnx_bf16_hc_norm_down_write", &.{ "h_in", "norm_w", "down_w", "inj_w", "prev_out", "prev_inj" }, &.{ "h_next", "n4", "down_part", "inj_part" }, "#define HC_MODE 9\n#define HC_WITH_WRITE 1\n")
    else
        try buildKernel("tnx_bf16_hc_norm_down", &.{ "h_in", "norm_w", "down_w", "inj_w" }, &.{ "n4", "down_part", "inj_part" }, "#define HC_MODE 9\n#define HC_WITH_WRITE 0\n");
    slot.* = k;
    return k;
}

fn getBf16UpMixKernel(with_inj_reduce: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_hc_mu);
    const slot = if (with_inj_reduce) &bf16_up_mix_inj_kernel else &bf16_up_mix_kernel;
    if (slot.*) |k| return k;
    const k = if (with_inj_reduce)
        try buildKernel("tnx_bf16_hc_silu_up_mix_inj", &.{ "down_part", "up_w", "n4", "inj_part" }, &.{ "mixed", "inj" }, "#define HC_MODE 10\n#define HC_WITH_INJ_REDUCE 1\n")
    else
        try buildKernel("tnx_bf16_hc_silu_up_mix", &.{ "down_part", "up_w", "n4" }, &.{"mixed"}, "#define HC_MODE 10\n#define HC_WITH_INJ_REDUCE 0\n");
    slot.* = k;
    return k;
}

fn getNormQuantDecodeKernel(with_write: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_hc_mu);
    const slot = if (with_write) &norm_quant_dec_write_kernel else &norm_quant_dec_kernel;
    if (slot.*) |k| return k;
    const k = if (with_write)
        try buildKernel("tnx_hc_norm_quant_dec_write", &.{ "h_in", "norm_w", "inj_w", "prev_out", "prev_inj" }, &.{ "h_next", "n4", "xq", "xs", "inj_part" }, "#define HC_MODE 7\n#define HC_WITH_WRITE 1\n")
    else
        try buildKernel("tnx_hc_norm_quant_dec", &.{ "h_in", "norm_w", "inj_w" }, &.{ "n4", "xq", "xs", "inj_part" }, "#define HC_MODE 7\n#define HC_WITH_WRITE 0\n");
    slot.* = k;
    return k;
}

fn getNormQuantPrefillKernel(with_write: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_hc_mu);
    const slot = if (with_write) &norm_quant_prefill_write_kernel else &norm_quant_prefill_kernel;
    if (slot.*) |k| return k;
    const k = if (with_write)
        try buildKernel("tnx_hc_norm_quant_prefill_write", &.{ "h_in", "norm_w", "inj_w", "prev_out", "prev_inj" }, &.{ "h_next", "n4", "xq", "xs", "inj" }, "#define HC_MODE 4\n#define HC_WITH_WRITE 1\n")
    else
        try buildKernel("tnx_hc_norm_quant_prefill", &.{ "h_in", "norm_w", "inj_w" }, &.{ "n4", "xq", "xs", "inj" }, "#define HC_MODE 4\n#define HC_WITH_WRITE 0\n");
    slot.* = k;
    return k;
}

fn getNormQuantPrefillNoN4Kernel(with_write: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_hc_mu);
    const slot = if (with_write) &norm_quant_prefill_non4_write_kernel else &norm_quant_prefill_non4_kernel;
    if (slot.*) |k| return k;
    const k = if (with_write)
        try buildKernel("tnx_hc_norm_quant_prefill_non4_write", &.{ "h_in", "norm_w", "inj_w", "prev_out", "prev_inj" }, &.{ "h_next", "inv_rms", "xq", "xs", "inj" }, "#define HC_MODE 4\n#define HC_WITH_WRITE 1\n#define DROP_N4 1\n")
    else
        try buildKernel("tnx_hc_norm_quant_prefill_non4", &.{ "h_in", "norm_w", "inj_w" }, &.{ "inv_rms", "xq", "xs", "inj" }, "#define HC_MODE 4\n#define HC_WITH_WRITE 0\n#define DROP_N4 1\n");
    slot.* = k;
    return k;
}

fn getSiluQuantRfKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_hc_mu);
    if (silu_quant_rf_kernel) |k| return k;
    const k = try buildKernel("tnx_hc_silu_quant_rf", &.{"down_out"}, &.{ "act_q", "act_s" }, "#define HC_MODE 5\n");
    silu_quant_rf_kernel = k;
    return k;
}

fn getSiluQuantRfPartKernel(part_f16: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_hc_mu);
    const idx: usize = @intFromBool(part_f16);
    if (silu_quant_rf_part_kernels[idx]) |k| return k;
    const k = if (part_f16)
        try buildKernel("tnx_hc_silu_quant_rf_part_f16", &.{"down_part"}, &.{ "act_q", "act_s" }, "#define HC_MODE 5\n#define HC_SUM_PARTIALS 1\n#define PART_F16 1\n")
    else
        try buildKernel("tnx_hc_silu_quant_rf_part", &.{"down_part"}, &.{ "act_q", "act_s" }, "#define HC_MODE 5\n#define HC_SUM_PARTIALS 1\n#define PART_F16 0\n");
    silu_quant_rf_part_kernels[idx] = k;
    return k;
}

fn getSiluQuantRfPartInjKernel(part_f16: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_hc_mu);
    const idx: usize = @intFromBool(part_f16);
    if (silu_quant_rf_part_inj_kernels[idx]) |k| return k;
    const k = if (part_f16)
        try buildKernel("tnx_hc_silu_quant_rf_part_inj_f16", &.{ "down_part", "inj_part" }, &.{ "act_q", "act_s", "inj" }, "#define HC_MODE 5\n#define HC_SUM_PARTIALS 1\n#define HC_WITH_INJ_PART 1\n#define PART_F16 1\n")
    else
        try buildKernel("tnx_hc_silu_quant_rf_part_inj", &.{ "down_part", "inj_part" }, &.{ "act_q", "act_s", "inj" }, "#define HC_MODE 5\n#define HC_SUM_PARTIALS 1\n#define HC_WITH_INJ_PART 1\n#define PART_F16 0\n");
    silu_quant_rf_part_inj_kernels[idx] = k;
    return k;
}

fn getUpMixPrefillKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_hc_mu);
    if (up_mix_prefill_kernel) |k| return k;
    const k = try buildKernel("tnx_hc_up_mix_prefill", &.{ "act_q", "act_s", "up_q", "up_s", "n4" }, &.{"mixed"}, MPP_HEADER ++ "\n#define HC_MODE 6\n#define FROM_H 0\n");
    up_mix_prefill_kernel = k;
    return k;
}

fn getUpMixPrefillFromHKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_hc_mu);
    if (up_mix_prefill_from_h_kernel) |k| return k;
    const k = try buildKernel("tnx_hc_up_mix_prefill_from_h", &.{ "act_q", "act_s", "up_q", "up_s", "h_cur", "norm_w", "inv_rms" }, &.{"mixed"}, MPP_HEADER ++ "\n#define HC_MODE 6\n#define FROM_H 1\n");
    up_mix_prefill_from_h_kernel = k;
    return k;
}

fn getUpMixQuantPrefillFromHKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_hc_mu);
    if (up_mix_quant_prefill_from_h_kernel) |k| return k;
    const k = try buildKernel("tnx_hc_up_mix_quant_prefill_from_h", &.{ "act_q", "act_s", "up_q", "up_s", "h_cur", "norm_w", "inv_rms" }, &.{ "mixed", "xq", "xs" }, MPP_HEADER ++ "\n#define HC_MODE 6\n#define FROM_H 1\n#define QUANT_OUT 1\n");
    up_mix_quant_prefill_from_h_kernel = k;
    return k;
}

fn getUpMixQuantOnlyPrefillFromHKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_hc_mu);
    if (up_mix_quant_only_prefill_from_h_kernel) |k| return k;
    const k = try buildKernel("tnx_hc_up_mix_quant_only_prefill_from_h", &.{ "act_q", "act_s", "up_q", "up_s", "h_cur", "norm_w", "inv_rms" }, &.{ "xq", "xs" }, MPP_HEADER ++ "\n#define HC_MODE 6\n#define FROM_H 1\n#define QUANT_OUT 1\n#define WRITE_MIXED 0\n");
    up_mix_quant_only_prefill_from_h_kernel = k;
    return k;
}

fn getSiluRotOnlyKernel(sum_partials: bool, with_inj_reduce: bool) !mlx.mlx_fast_metal_kernel {
    const idx: usize = (@as(usize, @intFromBool(sum_partials)) << 1) | @as(usize, @intFromBool(with_inj_reduce));
    if (g_silu_rot_only_kernels_atomic[idx].load(.acquire)) |ctx| return .{ .ctx = ctx };
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_hc_mu);
    const slot = &silu_rot_only_kernels[idx];
    if (slot.*) |k| {
        g_silu_rot_only_kernels_atomic[idx].store(k.ctx, .release);
        return k;
    }
    const names = [4][*:0]const u8{
        "tnx_hc_silu_rot_only",
        "tnx_hc_silu_rot_only_inj",
        "tnx_hc_silu_rot2_only",
        "tnx_hc_silu_rot2_only_inj",
    };
    const srcs = [4][:0]const u8{
        "#define HC_MODE 11\n#define HC_SUM_PARTIALS 0\n#define HC_WITH_INJ_REDUCE 0\n",
        "#define HC_MODE 11\n#define HC_SUM_PARTIALS 0\n#define HC_WITH_INJ_REDUCE 1\n",
        "#define HC_MODE 11\n#define HC_SUM_PARTIALS 1\n#define HC_WITH_INJ_REDUCE 0\n",
        "#define HC_MODE 11\n#define HC_SUM_PARTIALS 1\n#define HC_WITH_INJ_REDUCE 1\n",
    };
    const ins_1 = [_][*:0]const u8{"down_out"};
    const ins_1_inj = [_][*:0]const u8{ "down_out", "inj_part" };
    const ins_2 = [_][*:0]const u8{"down_part"};
    const ins_2_inj = [_][*:0]const u8{ "down_part", "inj_part" };
    const ins: []const [*:0]const u8 = if (sum_partials)
        (if (with_inj_reduce) &ins_2_inj else &ins_2)
    else
        (if (with_inj_reduce) &ins_1_inj else &ins_1);
    const outs: []const [*:0]const u8 = if (with_inj_reduce)
        &.{ "act_rot", "inj" }
    else
        &.{"act_rot"};
    const k = try buildKernel(names[idx], ins, outs, srcs[idx]);
    slot.* = k;
    g_silu_rot_only_kernels_atomic[idx].store(k.ctx, .release);
    return k;
}

fn getUpMixJhsOnlyKernel() !mlx.mlx_fast_metal_kernel {
    if (g_up_mix_jhs_only_kernel_atomic.load(.acquire)) |ctx| return .{ .ctx = ctx };
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_hc_mu);
    if (up_mix_jhs_only_kernel) |k| {
        g_up_mix_jhs_only_kernel_atomic.store(k.ctx, .release);
        return k;
    }
    const k = try buildKernel("tnx_hc_up_mix_jhs_only", &.{ "act_rot", "up_q", "up_s", "n4" }, &.{"mixed"}, "#define HC_MODE 12\n");
    up_mix_jhs_only_kernel = k;
    g_up_mix_jhs_only_kernel_atomic.store(k.ctx, .release);
    return k;
}

fn getDownGemvKernel() !mlx.mlx_fast_metal_kernel {
    if (g_down_gemv_kernel_atomic.load(.acquire)) |ctx| return .{ .ctx = ctx };
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_hc_mu);
    if (down_gemv_kernel) |k| {
        g_down_gemv_kernel_atomic.store(k.ctx, .release);
        return k;
    }
    const k = try buildKernel("tnx_hc_down_gemv", &.{ "n_rot", "down_q", "down_s" }, &.{"down_out"}, "#define HC_MODE 13\n");
    down_gemv_kernel = k;
    g_down_gemv_kernel_atomic.store(k.ctx, .release);
    return k;
}

fn getDownSiluQuantRfPrefillKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_hc_mu);
    if (down_silu_quant_rf_prefill_kernel) |k| return k;
    const k = try buildKernel(
        "tnx_hc_down_silu_quant_rf_prefill",
        &.{ "xq", "xs", "down_q", "down_s" },
        &.{ "act_q", "act_s" },
        MPP_HEADER ++ "\n#define HC_MODE 14\n",
    );
    down_silu_quant_rf_prefill_kernel = k;
    return k;
}

fn getDownSiluQuantRfPrefillSplitKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_hc_mu);
    if (down_silu_quant_rf_prefill_split_kernel) |k| return k;
    const k = try buildKernel(
        "tnx_hc_down_silu_quant_rf_prefill_split",
        &.{ "xq", "xs", "down_q", "down_s" },
        &.{"down_part"},
        MPP_HEADER ++ "\n#define HC_MODE 14\n#define SPLIT_K_PART 1\n",
    );
    down_silu_quant_rf_prefill_split_kernel = k;
    return k;
}

fn getNormWriteDownSiluQuantRfPrefillKernel(with_write: bool, mega_db2: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_hc_mu);
    const idx: usize = (@as(usize, @intFromBool(mega_db2)) << 1) | @as(usize, @intFromBool(with_write));
    const slot = &norm_write_down_silu_quant_rf_prefill_kernels[idx];
    if (slot.*) |k| return k;
    const db2_def: [:0]const u8 = if (mega_db2) "#define HC15_DB2 1\n" else "#define HC15_DB2 0\n";
    const kname: [*:0]const u8 = switch (idx) {
        0 => "tnx_hc_norm_down_silu_quant_rf_prefill",
        1 => "tnx_hc_norm_write_down_silu_quant_rf_prefill",
        2 => "tnx_hc_norm_down_silu_quant_rf_prefill_db2",
        else => "tnx_hc_norm_write_down_silu_quant_rf_prefill_db2",
    };
    const base_src: [:0]const u8 = if (with_write)
        "#define MEGA_REGH 0\n" ++ MPP_HEADER ++ "\n#define HC_MODE 15\n#define HC_WITH_WRITE 1\n"
    else
        "#define MEGA_REGH 0\n" ++ MPP_HEADER ++ "\n#define HC_MODE 15\n#define HC_WITH_WRITE 0\n";
    const full_src = try std.fmt.allocPrintSentinel(std.heap.c_allocator, "{s}{s}", .{ base_src, db2_def }, 0);
    defer std.heap.c_allocator.free(full_src);
    const ins_nw = [_][*:0]const u8{ "h_in", "norm_w", "down_q", "down_s", "inj_w" };
    const ins_wr = [_][*:0]const u8{ "h_in", "norm_w", "down_q", "down_s", "inj_w", "prev_out", "prev_inj" };
    const outs_nw = [_][*:0]const u8{ "inv_rms", "act_q", "act_s", "inj" };
    const outs_wr = [_][*:0]const u8{ "h_next", "inv_rms", "act_q", "act_s", "inj" };
    const k = try buildKernel(
        kname,
        if (with_write) &ins_wr else &ins_nw,
        if (with_write) &outs_wr else &outs_nw,
        full_src,
    );
    slot.* = k;
    return k;
}

fn getNormWriteDownSiluQuantRfPrefillSplitKernel(with_write: bool, with_inj: bool, mega_regh: bool, part_f16: bool, mega_db2: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_hc_mu);
    const idx: usize = (@as(usize, @intFromBool(mega_db2)) << 4) | (@as(usize, @intFromBool(part_f16)) << 3) | (@as(usize, @intFromBool(mega_regh)) << 2) | (@as(usize, @intFromBool(with_write)) << 1) | @as(usize, @intFromBool(with_inj));
    const slot = &norm_write_down_silu_quant_rf_prefill_split_kernels[idx];
    if (slot.*) |k| return k;
    const names = [16][:0]const u8{
        "tnx_hc_norm_down_silu_quant_rf_prefill_split",
        "tnx_hc_norm_down_silu_quant_rf_prefill_split_inj",
        "tnx_hc_norm_write_down_silu_quant_rf_prefill_split",
        "tnx_hc_norm_write_down_silu_quant_rf_prefill_split_inj",
        "tnx_hc15_norm_down_silu_quant_rf_prefill_split_regh",
        "tnx_hc15_norm_down_silu_quant_rf_prefill_split_inj_regh",
        "tnx_hc15_norm_write_down_silu_quant_rf_prefill_split_regh",
        "tnx_hc15_norm_write_down_silu_quant_rf_prefill_split_inj_regh",
        "tnx_hc15_norm_down_silu_quant_rf_prefill_split_f16",
        "tnx_hc15_norm_down_silu_quant_rf_prefill_split_inj_f16",
        "tnx_hc15_norm_write_down_silu_quant_rf_prefill_split_f16",
        "tnx_hc15_norm_write_down_silu_quant_rf_prefill_split_inj_f16",
        "tnx_hc15_norm_down_silu_quant_rf_prefill_split_regh_f16",
        "tnx_hc15_norm_down_silu_quant_rf_prefill_split_inj_regh_f16",
        "tnx_hc15_norm_write_down_silu_quant_rf_prefill_split_regh_f16",
        "tnx_hc15_norm_write_down_silu_quant_rf_prefill_split_inj_regh_f16",
    };
    const base_srcs = [8][:0]const u8{
        "#define MEGA_REGH 0\n" ++ MPP_HEADER ++ "\n#define HC_MODE 15\n#define HC_WITH_WRITE 0\n#define SPLIT_K_PART 1\n#define HC_WITH_INJ 0\n",
        "#define MEGA_REGH 0\n" ++ MPP_HEADER ++ "\n#define HC_MODE 15\n#define HC_WITH_WRITE 0\n#define SPLIT_K_PART 1\n#define HC_WITH_INJ 1\n",
        "#define MEGA_REGH 0\n" ++ MPP_HEADER ++ "\n#define HC_MODE 15\n#define HC_WITH_WRITE 1\n#define SPLIT_K_PART 1\n#define HC_WITH_INJ 0\n",
        "#define MEGA_REGH 0\n" ++ MPP_HEADER ++ "\n#define HC_MODE 15\n#define HC_WITH_WRITE 1\n#define SPLIT_K_PART 1\n#define HC_WITH_INJ 1\n",
        "#define MEGA_REGH 1\n" ++ MPP_HEADER ++ "\n#define HC_MODE 15\n#define HC_WITH_WRITE 0\n#define SPLIT_K_PART 1\n#define HC_WITH_INJ 0\n",
        "#define MEGA_REGH 1\n" ++ MPP_HEADER ++ "\n#define HC_MODE 15\n#define HC_WITH_WRITE 0\n#define SPLIT_K_PART 1\n#define HC_WITH_INJ 1\n",
        "#define MEGA_REGH 1\n" ++ MPP_HEADER ++ "\n#define HC_MODE 15\n#define HC_WITH_WRITE 1\n#define SPLIT_K_PART 1\n#define HC_WITH_INJ 0\n",
        "#define MEGA_REGH 1\n" ++ MPP_HEADER ++ "\n#define HC_MODE 15\n#define HC_WITH_WRITE 1\n#define SPLIT_K_PART 1\n#define HC_WITH_INJ 1\n",
    };
    const kname = try std.fmt.allocPrintSentinel(
        std.heap.c_allocator,
        "{s}{s}",
        .{ names[idx & 15], if (mega_db2) "_db2" else "" },
        0,
    );
    defer std.heap.c_allocator.free(kname);
    const part_def: [:0]const u8 = if (part_f16) "#define PART_F16 1\n" else "#define PART_F16 0\n";
    const db2_def: [:0]const u8 = if (mega_db2) "#define HC15_DB2 1\n" else "#define HC15_DB2 0\n";
    const full_src = try std.fmt.allocPrintSentinel(std.heap.c_allocator, "{s}{s}{s}", .{ base_srcs[idx & 7], part_def, db2_def }, 0);
    defer std.heap.c_allocator.free(full_src);
    const ins_nw = [_][*:0]const u8{ "h_in", "norm_w", "down_q", "down_s", "inj_w" };
    const ins_wr = [_][*:0]const u8{ "h_in", "norm_w", "down_q", "down_s", "inj_w", "prev_out", "prev_inj" };
    const ins: []const [*:0]const u8 = if (with_write) &ins_wr else &ins_nw;
    const outs_0 = [_][*:0]const u8{ "inv_rms", "down_part" };
    const outs_1 = [_][*:0]const u8{ "inv_rms", "down_part", "inj_part" };
    const outs_2 = [_][*:0]const u8{ "h_next", "inv_rms", "down_part" };
    const outs_3 = [_][*:0]const u8{ "h_next", "inv_rms", "down_part", "inj_part" };
    const outs: []const [*:0]const u8 = switch (idx & 3) {
        0 => &outs_0,
        1 => &outs_1,
        2 => &outs_2,
        else => &outs_3,
    };
    const k = try buildKernel(kname.ptr, ins, outs, full_src);
    slot.* = k;
    return k;
}

fn getNormWriteDownMoeSplitKernel(with_inj: bool, part_f16: bool, mega_db2: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_hc_mu);
    const idx: usize = (@as(usize, @intFromBool(mega_db2)) << 2) | (@as(usize, @intFromBool(with_inj)) << 1) | @as(usize, @intFromBool(part_f16));
    const slot = &norm_write_down_moe_split_kernels[idx];
    if (slot.*) |k| return k;
    const names = [4][:0]const u8{
        "tnx_hc15_norm_write_down_moe_split",
        "tnx_hc15_norm_write_down_moe_split_f16",
        "tnx_hc15_norm_write_down_moe_split_inj",
        "tnx_hc15_norm_write_down_moe_split_inj_f16",
    };
    const kname = try std.fmt.allocPrintSentinel(
        std.heap.c_allocator,
        "{s}{s}",
        .{ names[idx & 3], if (mega_db2) "_db2" else "" },
        0,
    );
    defer std.heap.c_allocator.free(kname);
    const full_src = try std.fmt.allocPrintSentinel(
        std.heap.c_allocator,
        "#define MEGA_REGH 0\n{s}\n#define HC_MODE 15\n#define HC_WITH_WRITE 2\n#define SPLIT_K_PART 1\n#define HC_WITH_INJ {d}\n#define PART_F16 {d}\n#define HC15_DB2 {d}\n",
        .{ MPP_HEADER, @intFromBool(with_inj), @intFromBool(part_f16), @intFromBool(mega_db2) },
        0,
    );
    defer std.heap.c_allocator.free(full_src);
    const ins = [_][*:0]const u8{ "h_in", "norm_w", "down_q", "down_s", "inj_w", "prev_routed", "prev_shared", "prev_sg", "prev_inj" };
    const outs_0 = [_][*:0]const u8{ "h_next", "inv_rms", "down_part" };
    const outs_1 = [_][*:0]const u8{ "h_next", "inv_rms", "down_part", "inj_part" };
    const outs: []const [*:0]const u8 = if (with_inj) &outs_1 else &outs_0;
    const k = try buildKernel(kname.ptr, &ins, outs, full_src);
    slot.* = k;
    return k;
}

fn getNormWriteDownDet5SplitKernel(with_inj: bool, part_f16: bool, mega_db2: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_hc_mu);
    const idx: usize = (@as(usize, @intFromBool(mega_db2)) << 2) | (@as(usize, @intFromBool(with_inj)) << 1) | @as(usize, @intFromBool(part_f16));
    const slot = &norm_write_down_det5_split_kernels[idx];
    if (slot.*) |k| return k;
    const names = [4][:0]const u8{
        "tnx_hc15_norm_write_down_det5_split",
        "tnx_hc15_norm_write_down_det5_split_f16",
        "tnx_hc15_norm_write_down_det5_split_inj",
        "tnx_hc15_norm_write_down_det5_split_inj_f16",
    };
    const kname = try std.fmt.allocPrintSentinel(
        std.heap.c_allocator,
        "{s}{s}",
        .{ names[idx & 3], if (mega_db2) "_db2" else "" },
        0,
    );
    defer std.heap.c_allocator.free(kname);
    const full_src = try std.fmt.allocPrintSentinel(
        std.heap.c_allocator,
        "#define MEGA_REGH 0\n{s}\n#define HC_MODE 15\n#define HC_WITH_WRITE 3\n#define SPLIT_K_PART 1\n#define HC_WITH_INJ {d}\n#define PART_F16 {d}\n#define HC15_DB2 {d}\n",
        .{ MPP_HEADER, @intFromBool(with_inj), @intFromBool(part_f16), @intFromBool(mega_db2) },
        0,
    );
    defer std.heap.c_allocator.free(full_src);
    const ins = [_][*:0]const u8{ "h_in", "norm_w", "down_q", "down_s", "inj_w", "det5_yacc", "det5_htk", "det5_htv", "det5_bloom", "det5_stat", "prev_shared", "prev_sg", "prev_inj" };
    const outs_0 = [_][*:0]const u8{ "h_next", "inv_rms", "down_part" };
    const outs_1 = [_][*:0]const u8{ "h_next", "inv_rms", "down_part", "inj_part" };
    const outs: []const [*:0]const u8 = if (with_inj) &outs_1 else &outs_0;
    const k = try buildKernel(kname.ptr, &ins, outs, full_src);
    slot.* = k;
    return k;
}

fn getFullSitePrefillKernel(with_write: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_hc_mu);
    const slot = if (with_write) &full_site_prefill_write_kernel else &full_site_prefill_kernel;
    if (slot.*) |k| return k;
    const k = if (with_write)
        try buildKernel(
            "tnx_hc_full_site_prefill_write",
            &.{ "h_in", "norm_w", "down_q", "down_s", "up_q", "up_s", "inj_w", "prev_out", "prev_inj" },
            &.{ "h_next", "mixed", "inj" },
            MPP_HEADER ++ "\n#define HC_MODE 16\n#define HC_WITH_WRITE 1\n",
        )
    else
        try buildKernel(
            "tnx_hc_full_site_prefill",
            &.{ "h_in", "norm_w", "down_q", "down_s", "up_q", "up_s", "inj_w" },
            &.{ "mixed", "inj" },
            MPP_HEADER ++ "\n#define HC_MODE 16\n#define HC_WITH_WRITE 0\n",
        );
    slot.* = k;
    return k;
}

pub const NormRotOut = struct {
    h_next: mlx.mlx_array, // null-ctx if `prev_out`/`prev_inj` not passed
    n4: mlx.mlx_array, // [1, M, hc, hidden] bf16
    n_rot: mlx.mlx_array, // [M, hc * hidden] f32 or bf16
    inj: mlx.mlx_array, // [1, M, hc, 1] bf16 or null-ctx when `inj_w == null`

    pub fn deinit(self: *NormRotOut) void {
        if (self.h_next.ctx != null) _ = mlx.mlx_array_free(self.h_next);
        if (self.n4.ctx != null) _ = mlx.mlx_array_free(self.n4);
        if (self.n_rot.ctx != null) _ = mlx.mlx_array_free(self.n_rot);
        if (self.inj.ctx != null) _ = mlx.mlx_array_free(self.inj);
        self.* = .{
            .h_next = .{ .ctx = null },
            .n4 = .{ .ctx = null },
            .n_rot = .{ .ctx = null },
            .inj = .{ .ctx = null },
        };
    }
};

pub const NormRotParOut = struct {
    h_next: mlx.mlx_array, // null-ctx if `prev_out`/`prev_inj` not passed
    n4: mlx.mlx_array, // [1, M, hc, hidden] bf16
    n_rot: mlx.mlx_array, // [M, hc * hidden] f32 or bf16
    inj_part: mlx.mlx_array, // [M, hc, hc] f32 or null-ctx when `inj_w == null`

    pub fn deinit(self: *NormRotParOut) void {
        if (self.h_next.ctx != null) _ = mlx.mlx_array_free(self.h_next);
        if (self.n4.ctx != null) _ = mlx.mlx_array_free(self.n4);
        if (self.n_rot.ctx != null) _ = mlx.mlx_array_free(self.n_rot);
        if (self.inj_part.ctx != null) _ = mlx.mlx_array_free(self.inj_part);
        self.* = .{
            .h_next = .{ .ctx = null },
            .n4 = .{ .ctx = null },
            .n_rot = .{ .ctx = null },
            .inj_part = .{ .ctx = null },
        };
    }
};

fn launchNormRot(
    h_in: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    inj_w: ?mlx.mlx_array,
    prev_out: ?mlx.mlx_array,
    prev_inj: ?mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    eps: f32,
    rot_dt: mlx.mlx_dtype,
    par_stream: bool,
    st: mlx.mlx_stream,
) !NormRotOut {
    const with_write = prev_out != null and prev_inj != null;
    const with_inj = inj_w != null;
    if (m_rows < 1 or m_rows > 16 or hc < 1 or hc > 16 or hidden < 256 or @rem(hidden, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    if (rot_dt != .float32 and rot_dt != .bfloat16) return error.TurboNaxBadShape;
    const kern = try getNormRotKernel(with_write, par_stream);
    const eps_bits: u32 = @bitCast(eps);
    const key = NormRotCfgKey{ .m_rows = m_rows, .hc = hc, .hidden = hidden, .with_write = with_write, .with_inj = with_inj, .eps_bits = eps_bits, .rot_dt = rot_dt, .par_stream = par_stream };
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    const cfg = g_norm_rot_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_hc_mu);
        }
        const k_w = hc * hidden;
        const h_sh = [_]c_int{ 1, m_rows, k_w };
        const n4_sh = [_]c_int{ 1, m_rows, hc, hidden };
        const nr_sh = [_]c_int{ m_rows, k_w };
        const inj_sh = [_]c_int{ 1, m_rows, hc, 1 };
        const inj_part_sh = [_]c_int{ m_rows, hc, hc };
        if (with_write) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &h_sh, 3, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &n4_sh, 4, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &nr_sh, 2, rot_dt));
        if (par_stream) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &inj_part_sh, 3, .float32));
        } else {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &inj_sh, 4, .bfloat16));
        }

        const grid_x: c_int = if (par_stream) hc * 256 else 256;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, grid_x, m_rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HC", hc));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HIDDEN", hidden));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "EPS_BITS", @bitCast(eps_bits)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "WITH_INJ", @intFromBool(with_inj)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "ROT_T", rot_dt));
        try g_norm_rot_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_hc_mu);

    const w_ins = [_]mlx.mlx_array{ h_in, norm_w, inj_w orelse norm_w, prev_out orelse h_in, prev_inj orelse norm_w };
    const ins: []const mlx.mlx_array = if (with_write) &w_ins else w_ins[0..3];
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));

    var out: NormRotOut = .{
        .h_next = .{ .ctx = null },
        .n4 = mlx.mlx_array_new(),
        .n_rot = mlx.mlx_array_new(),
        .inj = .{ .ctx = null },
    };
    errdefer out.deinit();
    var inj_raw = mlx.mlx_array_new();
    if (with_write) {
        out.h_next = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&out.h_next, ov, 0));
        try mlx.check(mlx.mlx_vector_array_get(&out.n4, ov, 1));
        try mlx.check(mlx.mlx_vector_array_get(&out.n_rot, ov, 2));
        try mlx.check(mlx.mlx_vector_array_get(&inj_raw, ov, 3));
    } else {
        try mlx.check(mlx.mlx_vector_array_get(&out.n4, ov, 0));
        try mlx.check(mlx.mlx_vector_array_get(&out.n_rot, ov, 1));
        try mlx.check(mlx.mlx_vector_array_get(&inj_raw, ov, 2));
    }
    if (with_inj) {
        out.inj = inj_raw;
    } else {
        _ = mlx.mlx_array_free(inj_raw);
    }
    return out;
}

/// Fused optional deferred `hcWrite` + per-stream RMSNorm * `norm_w [hc, hidden]` + `H=256` FWHT rotation
/// + optional `inj = 2 * sigmoid(n4 @ inj_w)`.
pub fn hcNormRot(
    h_in: mlx.mlx_array, // [1, M, hc * hidden] or [M, hc * hidden] bf16
    norm_w: mlx.mlx_array, // [hc, hidden] bf16
    inj_w: ?mlx.mlx_array, // [hc * hidden, hc] bf16
    prev_out: ?mlx.mlx_array, // [1, M, hidden] or [M, hidden] bf16
    prev_inj: ?mlx.mlx_array, // [1, M, hc, 1] or [M, hc, 1] bf16
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    eps: f32,
    rot_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !NormRotOut {
    return launchNormRot(h_in, norm_w, inj_w, prev_out, prev_inj, hc, hidden, m_rows, eps, rot_dt, false, st);
}

/// Stream-parallel HC Launch 1 (`grid = (HC, M, 1)`): deferred `hcWrite` + RMSNorm * `norm_w` + `H=256` FWHT + partial `inj_part [M, HC, HC] f32`.
pub fn hcNormRotPar(
    h_in: mlx.mlx_array, // [1, M, hc * hidden] or [M, hc * hidden] bf16
    norm_w: mlx.mlx_array, // [hc, hidden] bf16
    inj_w: ?mlx.mlx_array, // [hc * hidden, hc] bf16
    prev_out: ?mlx.mlx_array, // [1, M, hidden] or [M, hidden] bf16
    prev_inj: ?mlx.mlx_array, // [1, M, hc, 1] or [M, hc, 1] bf16
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    eps: f32,
    rot_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !NormRotParOut {
    const r = try launchNormRot(h_in, norm_w, inj_w, prev_out, prev_inj, hc, hidden, m_rows, eps, rot_dt, true, st);
    return .{ .h_next = r.h_next, .n4 = r.n4, .n_rot = r.n_rot, .inj_part = r.inj };
}

/// Fused `n4 [1, M, hc, hidden]` bf16 `@ inj_w [hc * hidden, hc]` bf16 -> `2 * sigmoid` -> `[1, M, hc, 1]` bf16.
pub fn hcInject2Sig(
    n4: mlx.mlx_array,
    inj_w: mlx.mlx_array,
    hc: c_int,
    k_w: c_int,
    m_rows: c_int,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m_rows < 1 or m_rows > 16 or hc < 1 or hc > 8 or @rem(k_w, 256) != 0) return error.TurboNaxBadShape;
    const kern = try getInjectKernel();
    const key = InjectCfgKey{ .hc = hc, .k_w = k_w, .m_rows = m_rows };
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    const cfg = g_inject_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_hc_mu);
        }
        const osh = [_]c_int{ 1, m_rows, hc, 1 };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 4, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 256, m_rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HC", hc));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_W", k_w));
        try g_inject_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_hc_mu);

    const ins = [_]mlx.mlx_array{ n4, inj_w };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));
    var inj = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(inj);
    try mlx.check(mlx.mlx_vector_array_get(&inj, ov, 0));
    return inj;
}

fn readCachedBoolEnv(slot: *std.atomic.Value(u8), env_name: [*:0]const u8, default_val: bool) bool {
    const cached = slot.load(.monotonic);
    if (cached != 0) return cached == 2;
    var val = default_val;
    if (std.c.getenv(env_name)) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "0")) {
            val = false;
        } else if (std.mem.eql(u8, sp, "1")) {
            val = true;
        }
    }
    slot.store(if (val) 2 else 1, .monotonic);
    return val;
}

fn readCachedChoiceEnv(slot: *std.atomic.Value(c_int), env_name: [*:0]const u8, alt_env_name: ?[*:0]const u8, allowed: []const c_int) c_int {
    const cached = slot.load(.monotonic);
    if (cached >= 0) return cached;
    var val: c_int = 0;
    const raw_opt = std.c.getenv(env_name) orelse if (alt_env_name) |alt| std.c.getenv(alt) else null;
    if (raw_opt) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        const parsed = std.fmt.parseInt(c_int, sp, 10) catch 0;
        for (allowed) |ok_v| {
            if (parsed == ok_v) {
                val = parsed;
                break;
            }
        }
    }
    slot.store(val, .monotonic);
    return val;
}

fn hcDecV2Enabled() bool {
    return readCachedBoolEnv(&g_hc_dec_v2_flag, "TNX_HC_DEC_V2", true);
}

fn hcFullBmEnabled() bool {
    return readCachedBoolEnv(&g_hc_full_bm_flag, "TNX_HC_FULL_BM", false);
}

fn hcL2ColSg(m_rows: c_int, dec_v2: bool, split_l2: bool) c_int {
    if (!dec_v2) return 2;
    const v = readCachedChoiceEnv(&g_hc_l2_col_sg_env, "TNX_HC_L2_COL_SG", null, &.{ 1, 2, 4, 8 });
    if (v != 0) return v;
    if (split_l2) return 1;
    _ = m_rows;
    return 2;
}

fn hcL2Nsg(dec_v2: bool) c_int {
    const v = readCachedChoiceEnv(&g_hc_l2_nsg_env, "TNX_HC_L2_NSG", null, &.{ 2, 4, 8 });
    if (dec_v2 and v == 2) return 2;
    if (v == 4 or v == 8) return v;
    if (!dec_v2) return 8;
    return 4;
}

fn hcL2Ntg() c_int {
    return readCachedChoiceEnv(&g_hc_l2_ntg_env, "TNX_HC_L2_NTG", null, &.{ 80, 160 });
}

fn launchUpMixCore(
    down_in: mlx.mlx_array,
    up_q: mlx.mlx_array,
    up_s: mlx.mlx_array,
    n4: mlx.mlx_array,
    inj_part_opt: ?mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    sum_partials: bool,
    rot_out_mode: u8,
    up_jhs: bool,
    rot_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !UpMixWithRotOut {
    return launchUpMixCoreWithNsg(down_in, up_q, up_s, n4, inj_part_opt, hc, hidden, m_rows, sum_partials, rot_out_mode, up_jhs, rot_dt, null, st);
}

fn launchUpMixCoreWithNsg(
    down_in: mlx.mlx_array,
    up_q: mlx.mlx_array,
    up_s: mlx.mlx_array,
    n4: mlx.mlx_array,
    inj_part_opt: ?mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    sum_partials: bool,
    rot_out_mode: u8,
    up_jhs: bool,
    rot_dt: mlx.mlx_dtype,
    nsg_opt: ?c_int,
    st: mlx.mlx_stream,
) !UpMixWithRotOut {
    if (rot_out_mode > 2) return error.TurboNaxBadShape;
    const with_rot = rot_out_mode != 0;
    if (m_rows < 1 or m_rows > 32 or hc < 1 or hc > 8 or hidden < 16 or (if (with_rot) @rem(hidden, 256) != 0 else @rem(hidden, 16) != 0)) return error.TurboNaxBadShape;
    if (with_rot and (rot_dt != .bfloat16 and rot_dt != .float32)) return error.TurboNaxBadShape;
    if (rot_out_mode == 2 and (hc != 4 or !up_jhs)) return error.TurboNaxBadShape;
    const with_inj = inj_part_opt != null;
    const kern = if (with_rot)
        try getUpMixRotKernel(sum_partials, with_inj, rot_out_mode)
    else
        try getUpMixKernel(sum_partials, with_inj);
    const is_std_shape = (hc == 4 and hidden == 2048 and m_rows >= 1 and m_rows <= 32 and rot_out_mode == 0 and nsg_opt == null);
    const fast_cfg: ?mlx.mlx_fast_metal_kernel_config = if (is_std_shape)
        if (g_l2_fast_cfgs[@intCast(m_rows)][@intFromBool(sum_partials)][@intFromBool(with_inj)][@intFromBool(up_jhs)].load(.acquire)) |ctx| .{ .ctx = ctx } else null
    else
        null;
    const cfg = fast_cfg orelse blk_slow: {
        const dec_v2 = hcDecV2Enabled();
        const up_vec = (!with_rot and hc == 4 and @rem(hidden, 16) == 0);
        const use_jhs = (rot_out_mode == 2) or (up_vec and up_jhs);
        const col_sg: c_int = if (rot_out_mode == 2) 16 else if (up_vec) hcL2ColSg(m_rows, dec_v2, false) else 2;
        const nsg: c_int = if (rot_out_mode == 2) 16 else if (rot_out_mode == 1) 8 else if (up_vec) blk_nsg: {
            const v = nsg_opt orelse hcL2Nsg(dec_v2);
            if (v != 2 and v != 4 and v != 8) return error.TurboNaxBadShape;
            if (!dec_v2 and v == 2) return error.TurboNaxBadShape;
            break :blk_nsg v;
        } else 4;
        const l2_ntg: c_int = if (up_vec and dec_v2) hcL2Ntg() else 0;
        if (up_vec and l2_ntg == 0 and @rem(hidden, nsg * col_sg) != 0) return error.TurboNaxBadShape;
        const full_bm = hcFullBmEnabled();
        const bm: c_int = if (rot_out_mode == 2) 1 else if (up_vec) blk_bm: {
            if (full_bm and (dec_v2 or m_rows <= nsg)) {
                if (m_rows <= 8) break :blk_bm m_rows;
                if (@rem(m_rows, 8) == 0) break :blk_bm 8;
                if (@rem(m_rows, 4) == 0) break :blk_bm 4;
                break :blk_bm 1;
            }
            if (m_rows <= 4) break :blk_bm m_rows;
            if (@rem(m_rows, 4) == 0) break :blk_bm 4;
            if (m_rows > 16 and @rem(m_rows, 2) == 0) break :blk_bm 2;
            break :blk_bm 1;
        } else (if (m_rows <= 4) m_rows else 1);
        const key = UpMixCfgKey{
            .m_rows = m_rows,
            .hc = hc,
            .hidden = hidden,
            .with_inj = with_inj,
            .sum_partials = sum_partials,
            .rot_out_mode = rot_out_mode,
            .up_vec = up_vec,
            .up_jhs = use_jhs,
            .nsg = nsg,
            .col_sg = col_sg,
            .dec_v2 = dec_v2,
            .rot_dt = rot_dt,
            .bm = bm,
            .l2_ntg = l2_ntg,
        };
        _ = std.c.pthread_mutex_lock(&g_hc_mu);
        const c_found = g_up_mix_cfgs.get(key) orelse blk_cfg: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(c);
                _ = std.c.pthread_mutex_unlock(&g_hc_mu);
            }
            const mix_sh = [_]c_int{ 1, m_rows, hidden };
            const rot_sh = [_]c_int{ m_rows, hidden };
            const inj_sh = [_]c_int{ 1, m_rows, hc, 1 };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &mix_sh, 3, .bfloat16));
            if (with_rot) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &rot_sh, 2, rot_dt));
            if (with_inj) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &inj_sh, 4, .bfloat16));
            const grid_y: c_int = @divExact(m_rows, bm);
            if (rot_out_mode == 2) {
                const nt: c_int = 16 * 32;
                const n_groups: c_int = @divExact(hidden, 256);
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_groups * nt, grid_y, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nt, 1, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "ROT_T", rot_dt));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "UP_JHS", 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG", 16));
            } else if (rot_out_mode == 1) {
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divExact(hidden, 256) * 256, grid_y, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "ROT_T", rot_dt));
            } else if (up_vec) {
                const n_groups = if (l2_ntg != 0) l2_ntg else @divExact(hidden, nsg * col_sg);
                const nt = nsg * 32;
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_groups * nt, grid_y, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nt, 1, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "UP_VEC", 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "UP_JHS", @intFromBool(use_jhs)));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG", nsg));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "COL_SG", col_sg));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "DEC_V2", @intFromBool(dec_v2)));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "L2_NTG", l2_ntg));
            } else {
                const n_groups = @divExact(hidden, 8);
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_groups * 128, grid_y, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "UP_VEC", 0));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "UP_JHS", 0));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG", 4));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "COL_SG", 2));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "DEC_V2", 0));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "L2_NTG", 0));
            }
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HC", hc));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HIDDEN", hidden));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM", bm));
            try g_up_mix_cfgs.put(std.heap.c_allocator, key, c);
            break :blk_cfg c;
        };
        if (is_std_shape) {
            g_l2_fast_cfgs[@intCast(m_rows)][@intFromBool(sum_partials)][@intFromBool(with_inj)][@intFromBool(up_jhs)].store(c_found.ctx, .release);
        }
        _ = std.c.pthread_mutex_unlock(&g_hc_mu);
        break :blk_slow c_found;
    };

    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    if (with_inj) {
        const ins = [_]mlx.mlx_array{ down_in, up_q, up_s, n4, inj_part_opt.? };
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));
    } else {
        const ins = [_]mlx.mlx_array{ down_in, up_q, up_s, n4 };
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));
    }

    var out: UpMixWithRotOut = .{
        .mixed = mlx.mlx_array_new(),
        .mixed_rot = .{ .ctx = null },
        .inj = .{ .ctx = null },
    };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.mixed, ov, 0));
    var idx_next: usize = 1;
    if (with_rot) {
        out.mixed_rot = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&out.mixed_rot, ov, idx_next));
        idx_next += 1;
    }
    if (with_inj) {
        out.inj = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&out.inj, ov, idx_next));
    }
    return out;
}

fn launchUpMix(
    down_in: mlx.mlx_array,
    up_q: mlx.mlx_array,
    up_s: mlx.mlx_array,
    n4: mlx.mlx_array,
    inj_part_opt: ?mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    sum_partials: bool,
    up_jhs: bool,
    st: mlx.mlx_stream,
) !UpMixWithInjOut {
    const r = try launchUpMixCore(down_in, up_q, up_s, n4, inj_part_opt, hc, hidden, m_rows, sum_partials, 0, up_jhs, .bfloat16, st);
    return .{ .mixed = r.mixed, .inj = r.inj };
}

pub const UpMixWithRotOut = struct {
    mixed: mlx.mlx_array, // [1, M, hidden] bf16
    mixed_rot: mlx.mlx_array, // [M, hidden] rot_dt or null-ctx
    inj: mlx.mlx_array, // [1, M, hc, 1] bf16 or null-ctx

    pub fn deinit(self: *UpMixWithRotOut) void {
        if (self.mixed.ctx != null) _ = mlx.mlx_array_free(self.mixed);
        if (self.mixed_rot.ctx != null) _ = mlx.mlx_array_free(self.mixed_rot);
        if (self.inj.ctx != null) _ = mlx.mlx_array_free(self.inj);
        self.* = .{
            .mixed = .{ .ctx = null },
            .mixed_rot = .{ .ctx = null },
            .inj = .{ .ctx = null },
        };
    }
};

pub fn hcSiluRotUpMixRot(
    down_out: mlx.mlx_array,
    up_q: mlx.mlx_array,
    up_s: mlx.mlx_array,
    n4: mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    rot_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !UpMixWithRotOut {
    return launchUpMixCore(down_out, up_q, up_s, n4, null, hc, hidden, m_rows, false, 1, false, rot_dt, st);
}

pub fn hcSiluRotUpMixRotWithInj(
    down_out: mlx.mlx_array,
    up_q: mlx.mlx_array,
    up_s: mlx.mlx_array,
    n4: mlx.mlx_array,
    inj_part: mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    rot_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !UpMixWithRotOut {
    return launchUpMixCore(down_out, up_q, up_s, n4, inj_part, hc, hidden, m_rows, false, 1, false, rot_dt, st);
}

pub fn hcSiluRotUpMix2Rot(
    down_part: mlx.mlx_array,
    up_q: mlx.mlx_array,
    up_s: mlx.mlx_array,
    n4: mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    rot_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !UpMixWithRotOut {
    return launchUpMixCore(down_part, up_q, up_s, n4, null, hc, hidden, m_rows, true, 1, false, rot_dt, st);
}

pub fn hcSiluRotUpMix2RotWithInj(
    down_part: mlx.mlx_array,
    up_q: mlx.mlx_array,
    up_s: mlx.mlx_array,
    n4: mlx.mlx_array,
    inj_part: mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    rot_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !UpMixWithRotOut {
    return launchUpMixCore(down_part, up_q, up_s, n4, inj_part, hc, hidden, m_rows, true, 1, false, rot_dt, st);
}

pub fn hcSiluRotUpMix2RotJhs(
    down_part: mlx.mlx_array,
    up_jhs_q: mlx.mlx_array,
    up_jhs_s: mlx.mlx_array,
    n4: mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    rot_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !UpMixWithRotOut {
    return launchUpMixCore(down_part, up_jhs_q, up_jhs_s, n4, null, hc, hidden, m_rows, true, 2, true, rot_dt, st);
}

pub fn hcSiluRotUpMix2RotJhsWithInj(
    down_part: mlx.mlx_array,
    up_jhs_q: mlx.mlx_array,
    up_jhs_s: mlx.mlx_array,
    n4: mlx.mlx_array,
    inj_part: mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    rot_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !UpMixWithRotOut {
    return launchUpMixCore(down_part, up_jhs_q, up_jhs_s, n4, inj_part, hc, hidden, m_rows, true, 2, true, rot_dt, st);
}

/// Fused `SiLU(down_out [M, 256])` + `H=256` FWHT + `up [hc * hidden, 256]` INT8-RF GEMV + `sigmoid * n4` + mean_hc
/// -> `mixed [1, M, hidden] bf16`.
pub fn hcSiluRotUpMix(
    down_out: mlx.mlx_array, // [M, 256] bf16
    up_q: mlx.mlx_array, // [hc * hidden, 256] int8
    up_s: mlx.mlx_array, // [hc * hidden] f32
    n4: mlx.mlx_array, // [1, M, hc, hidden] bf16
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    const res = try launchUpMix(down_out, up_q, up_s, n4, null, hc, hidden, m_rows, false, false, st);
    return res.mixed;
}

pub fn hcSiluRotUpMixJhs(
    down_out: mlx.mlx_array,
    up_jhs_q: mlx.mlx_array,
    up_jhs_s: mlx.mlx_array,
    n4: mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    const res = try launchUpMix(down_out, up_jhs_q, up_jhs_s, n4, null, hc, hidden, m_rows, false, true, st);
    return res.mixed;
}

pub const UpMixWithInjOut = struct {
    mixed: mlx.mlx_array, // [1, M, hidden] bf16
    inj: mlx.mlx_array, // [1, M, hc, 1] bf16

    pub fn deinit(self: *UpMixWithInjOut) void {
        if (self.mixed.ctx != null) _ = mlx.mlx_array_free(self.mixed);
        if (self.inj.ctx != null) _ = mlx.mlx_array_free(self.inj);
        self.* = .{
            .mixed = .{ .ctx = null },
            .inj = .{ .ctx = null },
        };
    }
};

/// Fused `SiLU(down_out)` + `H=256` FWHT + `up` INT8-RF GEMV + `sigmoid * n4` + mean_hc + `inj_part` reduce -> `(mixed, inj)`.
pub fn hcSiluRotUpMixWithInj(
    down_out: mlx.mlx_array, // [M, 256] bf16
    up_q: mlx.mlx_array, // [hc * hidden, 256] int8
    up_s: mlx.mlx_array, // [hc * hidden] f32
    n4: mlx.mlx_array, // [1, M, hc, hidden] bf16
    inj_part: mlx.mlx_array, // [M, hc, hc] f32
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    st: mlx.mlx_stream,
) !UpMixWithInjOut {
    return launchUpMix(down_out, up_q, up_s, n4, inj_part, hc, hidden, m_rows, false, false, st);
}

pub fn hcSiluRotUpMixJhsWithInj(
    down_out: mlx.mlx_array,
    up_jhs_q: mlx.mlx_array,
    up_jhs_s: mlx.mlx_array,
    n4: mlx.mlx_array,
    inj_part: mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    st: mlx.mlx_stream,
) !UpMixWithInjOut {
    return launchUpMix(down_out, up_jhs_q, up_jhs_s, n4, inj_part, hc, hidden, m_rows, false, true, st);
}

/// 2-Launch HC Launch 2: sums `down_part [M, hc, 256]` f32 across `hc` -> bf16 + SiLU + FWHT + `up` + mix -> `mixed`.
pub fn hcSiluRotUpMix2(
    down_part: mlx.mlx_array, // [M, hc, 256] f32
    up_q: mlx.mlx_array,
    up_s: mlx.mlx_array,
    n4: mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    const res = try launchUpMix(down_part, up_q, up_s, n4, null, hc, hidden, m_rows, true, false, st);
    return res.mixed;
}

/// 2-Launch HC Launch 2 + `inj_part` reduce -> `(mixed, inj)` with explicit `NSG` (`4` or `8`).
pub fn hcSiluRotUpMix2WithInjNsg(
    down_part: mlx.mlx_array, // [M, hc, 256] f32
    up_q: mlx.mlx_array,
    up_s: mlx.mlx_array,
    n4: mlx.mlx_array,
    inj_part: mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    nsg_opt: ?c_int,
    st: mlx.mlx_stream,
) !UpMixWithInjOut {
    const r = try launchUpMixCoreWithNsg(down_part, up_q, up_s, n4, inj_part, hc, hidden, m_rows, true, 0, false, .bfloat16, nsg_opt, st);
    return .{ .mixed = r.mixed, .inj = r.inj };
}

/// 2-Launch HC Launch 2 + `inj_part` reduce -> `(mixed, inj)`.
pub fn hcSiluRotUpMix2WithInj(
    down_part: mlx.mlx_array, // [M, hc, 256] f32
    up_q: mlx.mlx_array,
    up_s: mlx.mlx_array,
    n4: mlx.mlx_array,
    inj_part: mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    st: mlx.mlx_stream,
) !UpMixWithInjOut {
    return hcSiluRotUpMix2WithInjNsg(down_part, up_q, up_s, n4, inj_part, hc, hidden, m_rows, null, st);
}

pub fn hcSiluRotUpMix2Jhs(
    down_part: mlx.mlx_array,
    up_jhs_q: mlx.mlx_array,
    up_jhs_s: mlx.mlx_array,
    n4: mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    const res = try launchUpMix(down_part, up_jhs_q, up_jhs_s, n4, null, hc, hidden, m_rows, true, true, st);
    return res.mixed;
}

pub fn hcSiluRotUpMix2JhsWithInj(
    down_part: mlx.mlx_array,
    up_jhs_q: mlx.mlx_array,
    up_jhs_s: mlx.mlx_array,
    n4: mlx.mlx_array,
    inj_part: mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    st: mlx.mlx_stream,
) !UpMixWithInjOut {
    return launchUpMix(down_part, up_jhs_q, up_jhs_s, n4, inj_part, hc, hidden, m_rows, true, true, st);
}

pub const SiluRotOnlyOut = struct {
    act_rot: mlx.mlx_array, // [M, 256] bf16
    inj: mlx.mlx_array, // [1, M, hc, 1] bf16 or null-ctx

    pub fn deinit(self: *SiluRotOnlyOut) void {
        if (self.act_rot.ctx != null) _ = mlx.mlx_array_free(self.act_rot);
        if (self.inj.ctx != null) _ = mlx.mlx_array_free(self.inj);
        self.* = .{ .act_rot = .{ .ctx = null }, .inj = .{ .ctx = null } };
    }
};

/// Split HC L2 Stage 1 (`HC_MODE == 11`): 1-TG SiLU + H256 FWHT (+ optional down_part sum / inj reduce).
pub fn hcSiluRotOnly(
    down_in: mlx.mlx_array,
    inj_part_opt: ?mlx.mlx_array,
    hc: c_int,
    m_rows: c_int,
    sum_partials: bool,
    st: mlx.mlx_stream,
) !SiluRotOnlyOut {
    if (m_rows < 1 or m_rows > 16 or hc < 1 or hc > 8) return error.TurboNaxBadShape;
    const with_inj = inj_part_opt != null;
    const kern = try getSiluRotOnlyKernel(sum_partials, with_inj);
    const key = SiluRotOnlyCfgKey{ .m_rows = m_rows, .hc = hc, .sum_partials = sum_partials, .with_inj = with_inj };
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    const cfg = g_silu_rot_only_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_hc_mu);
        }
        const act_sh = [_]c_int{ m_rows, 256 };
        const inj_sh = [_]c_int{ 1, m_rows, hc, 1 };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &act_sh, 2, .bfloat16));
        if (with_inj) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &inj_sh, 4, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HC", hc));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "M_ROWS", m_rows));
        try g_silu_rot_only_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_hc_mu);

    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    if (with_inj) {
        const ins = [_]mlx.mlx_array{ down_in, inj_part_opt.? };
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));
    } else {
        const ins = [_]mlx.mlx_array{down_in};
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));
    }
    var out: SiluRotOnlyOut = .{ .act_rot = mlx.mlx_array_new(), .inj = .{ .ctx = null } };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.act_rot, ov, 0));
    if (with_inj) {
        out.inj = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&out.inj, ov, 1));
    }
    return out;
}

/// Split HC L2 Stage 2 (`HC_MODE == 12`): 0-barrier coalesced `up * act_rot -> sigmoid * n4 -> mixed`.
pub fn hcUpMixJhsOnly(
    act_rot: mlx.mlx_array,
    up_q: mlx.mlx_array,
    up_s: mlx.mlx_array,
    n4: mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    up_jhs: bool,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m_rows < 1 or m_rows > 16 or hc != 4 or hidden < 16 or @rem(hidden, 16) != 0) return error.TurboNaxBadShape;
    const dec_v2 = hcDecV2Enabled();
    const full_bm = hcFullBmEnabled();
    const kern = try getUpMixJhsOnlyKernel();
    const bm: c_int = if (full_bm or !dec_v2)
        (if (m_rows <= 8) m_rows else if (@rem(m_rows, 8) == 0) 8 else if (@rem(m_rows, 4) == 0) 4 else 1)
    else blk_bm: {
        if (m_rows <= 4) break :blk_bm m_rows;
        if (@rem(m_rows, 4) == 0) break :blk_bm 4;
        if (@rem(m_rows, 2) == 0) break :blk_bm 2;
        break :blk_bm 1;
    };
    const grid_y: c_int = @divExact(m_rows, bm);
    const col_sg: c_int = hcL2ColSg(m_rows, dec_v2, true);
    const nsg: c_int = hcL2Nsg(dec_v2);
    const n_groups: c_int = @divExact(hidden, nsg * col_sg);
    const nt: c_int = nsg * 32;
    const key = UpMixJhsOnlyCfgKey{ .m_rows = m_rows, .hc = hc, .hidden = hidden, .bm = bm, .nsg = nsg, .col_sg = col_sg, .dec_v2 = dec_v2, .up_jhs = up_jhs };
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    const cfg = g_up_mix_jhs_only_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_hc_mu);
        }
        const mix_sh = [_]c_int{ 1, m_rows, hidden };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &mix_sh, 3, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_groups * nt, grid_y, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nt, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HC", hc));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HIDDEN", hidden));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM", bm));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG", nsg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "UP_JHS", @intFromBool(up_jhs)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "COL_SG", col_sg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "DEC_V2", @intFromBool(dec_v2)));
        try g_up_mix_jhs_only_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_hc_mu);
    const ins = [_]mlx.mlx_array{ act_rot, up_q, up_s, n4 };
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

fn hcDownGemvNsg(dec_v2: bool) c_int {
    const v = readCachedChoiceEnv(&g_hc_down_nsg_env, "TNX_HC_DOWN_NSG", null, &.{ 2, 4, 8 });
    if (v != 0) return v;
    if (!dec_v2) return 4;
    return if (sdk.system.gpuCoreCount() >= 40) 4 else 2;
}

fn hcDownGemvSk(nsg: c_int, dec_v2: bool) c_int {
    const v = readCachedChoiceEnv(&g_hc_down_sk_env, "TNX_HC_DOWN_SK", null, &.{ 1, 2, 4 });
    if (v == 1) return 1;
    if ((v == 2 or v == 4) and @rem(nsg, v) == 0) return v;
    if (!dec_v2) return 1;
    return if (sdk.system.gpuCoreCount() >= 40) @min(4, nsg) else @min(2, nsg);
}

/// Split HC L1 Stage 2 (`HC_MODE == 13`): coalesced 16B `uint4` `down` GEMV (`n_rot [M, K] -> down_out [M, N_DOWN] bf16`).
pub fn hcDownGemv(
    n_rot: mlx.mlx_array,
    down_q: mlx.mlx_array,
    down_s: mlx.mlx_array,
    k_tot: c_int,
    n_down: c_int,
    m_rows: c_int,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m_rows < 1 or m_rows > 16 or k_tot < 256 or @rem(k_tot, 256) != 0 or n_down < 2 or @rem(n_down, 2) != 0) {
        return error.TurboNaxBadShape;
    }
    const xt = mlx.mlx_array_dtype(n_rot);
    if (xt != .bfloat16 and xt != .float32) return error.TurboNaxBadShape;
    const dec_v2 = hcDecV2Enabled();
    const full_bm = hcFullBmEnabled();
    const kern = try getDownGemvKernel();
    const bm: c_int = if (full_bm)
        (if (m_rows <= 8) m_rows else if (@rem(m_rows, 8) == 0) 8 else if (@rem(m_rows, 4) == 0) 4 else 1)
    else if (m_rows <= 4)
        m_rows
    else if (@rem(m_rows, 4) == 0)
        4
    else if (@rem(m_rows, 2) == 0)
        2
    else
        1;
    const grid_y: c_int = @divExact(m_rows, bm);
    const nsg: c_int = hcDownGemvNsg(dec_v2);
    const sk: c_int = hcDownGemvSk(nsg, dec_v2);
    const rows_per_tg: c_int = @divExact(nsg, sk);
    const n_tg: c_int = @divTrunc(n_down + rows_per_tg - 1, rows_per_tg);
    const nt: c_int = nsg * 32;
    const key = DownGemvCfgKey{ .m_rows = m_rows, .k_tot = k_tot, .n_down = n_down, .bm = bm, .nsg = nsg, .sk = sk, .xt = xt };
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    const cfg = g_down_gemv_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_hc_mu);
        }
        const out_sh = [_]c_int{ m_rows, n_down };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_sh, 2, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_tg * nt, grid_y, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nt, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", xt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_TOT", k_tot));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N_DOWN", n_down));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM", bm));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG", nsg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "SK", sk));
        try g_down_gemv_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_hc_mu);
    const ins = [_]mlx.mlx_array{ n_rot, down_q, down_s };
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

pub const NormRotDownOut = struct {
    h_next: mlx.mlx_array, // [1, M, hc * hidden] bf16 or null-ctx
    n4: mlx.mlx_array, // [1, M, hc, hidden] bf16
    down_part: mlx.mlx_array, // [M, hc, n_down] f32
    inj_part: mlx.mlx_array, // [M, hc, hc] f32 or null-ctx

    pub fn deinit(self: *NormRotDownOut) void {
        if (self.h_next.ctx != null) _ = mlx.mlx_array_free(self.h_next);
        if (self.n4.ctx != null) _ = mlx.mlx_array_free(self.n4);
        if (self.down_part.ctx != null) _ = mlx.mlx_array_free(self.down_part);
        if (self.inj_part.ctx != null) _ = mlx.mlx_array_free(self.inj_part);
        self.* = .{
            .h_next = .{ .ctx = null },
            .n4 = .{ .ctx = null },
            .down_part = .{ .ctx = null },
            .inj_part = .{ .ctx = null },
        };
    }
};

fn hcL1RowsSg(n_down: c_int, m_rows: c_int, dec_v2: bool) c_int {
    if (@rem(n_down, 16) != 0) return 1;
    const v = readCachedChoiceEnv(&g_hc_l1_rows_sg_env, "TNX_HC_L1_ROWS_SG", null, &.{ 1, 2, 4 });
    if (v == 1 or v == 2) return v;
    if (v == 4 and @rem(n_down, 32) == 0) return 4;
    if (dec_v2) {
        if (sdk.system.gpuCoreCount() >= 40) {
            if (m_rows >= 5) return 2;
            return 1;
        }
        if (m_rows >= 2) {
            if (@rem(n_down, 32) == 0) return 4;
            return 2;
        }
    }
    return 1;
}

fn hcL1Nsg(n_down: c_int, rows_sg: c_int, m_rows: c_int, dec_v2: bool) c_int {
    const v = readCachedChoiceEnv(&g_hc_l1_nsg_env, "TNX_HC_L1_NSG", null, &.{ 1, 2, 4, 8 });
    if (v != 0 and @rem(n_down, v * rows_sg) == 0) return v;
    if (dec_v2) {
        if (sdk.system.gpuCoreCount() >= 40) {
            if (m_rows <= 4 and @rem(n_down, 8 * rows_sg) == 0) return 8;
            return if (@rem(n_down, 4 * rows_sg) == 0) 4 else if (@rem(n_down, 2 * rows_sg) == 0) 2 else 1;
        }
        if (@rem(n_down, 8 * rows_sg) == 0) return 8;
        return if (@rem(n_down, 4 * rows_sg) == 0) 4 else if (@rem(n_down, 2 * rows_sg) == 0) 2 else 1;
    }
    return if (@rem(n_down, 8 * rows_sg) == 0) 8 else 4;
}

fn hcL1Ksplit(hidden: c_int, m_rows: c_int, dec_v2: bool) c_int {
    const nb_stream = @divExact(hidden, 256);
    const v = readCachedChoiceEnv(&g_hc_l1_ksplit_env, "TNX_HC_L1_KSPLIT", "TNX_HC_KSPLIT", &.{ 1, 2, 4 });
    if (v == 1) return 1;
    if ((v == 2 or v == 4) and @rem(nb_stream, v) == 0) return v;
    if (dec_v2) {
        if (sdk.system.gpuCoreCount() >= 40) {
            if (@rem(nb_stream, 2) == 0) return 2;
            return 1;
        } else {
            if (m_rows >= 2) return 1;
        }
    }
    return if (@rem(nb_stream, 2) == 0) 2 else 1;
}

fn hcL1V3Enabled() bool {
    return readCachedBoolEnv(&g_hc_l1_v3_flag, "TNX_HC_L1_V3", false);
}

fn hcL1Ntg() c_int {
    return readCachedChoiceEnv(&g_hc_l1_ntg_env, "TNX_HC_L1_NTG", null, &.{ 80, 160 });
}

/// 2-Launch HC Launch 1 (`HC_MODE == 8`) with explicit `NSG`, `ROWS_SG`, and `KSPLIT`.
pub fn hcNormRotDownWithCfg(
    h_in: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    down_q: mlx.mlx_array,
    down_s: mlx.mlx_array,
    inj_w: ?mlx.mlx_array,
    prev_out: ?mlx.mlx_array,
    prev_inj: ?mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    n_down: c_int,
    m_rows: c_int,
    eps: f32,
    nsg_opt: ?c_int,
    rows_sg_opt: ?c_int,
    ksplit_opt: ?c_int,
    st: mlx.mlx_stream,
) !NormRotDownOut {
    const with_write = prev_out != null and prev_inj != null;
    const with_inj = inj_w != null;
    if (m_rows < 1 or m_rows > 32 or hc < 1 or hc > 16 or hidden < 256 or hidden > 4096 or @rem(hidden, 256) != 0 or n_down < 8 or @rem(n_down, 8) != 0) {
        return error.TurboNaxBadShape;
    }
    const kern = try getNormRotDownKernel(with_write);
    const eps_bits: u32 = @bitCast(eps);
    const is_std_shape = (hc == 4 and hidden == 2048 and n_down == 256 and m_rows >= 1 and m_rows <= 32 and nsg_opt == null and rows_sg_opt == null and ksplit_opt == null and eps_bits != 0);
    const fast_eps = g_hc_fast_eps_bits.load(.acquire);
    const fast_cfg: ?mlx.mlx_fast_metal_kernel_config = if (is_std_shape and fast_eps == eps_bits)
        if (g_l1_fast_cfgs[@intCast(m_rows)][@intFromBool(with_write)][@intFromBool(with_inj)].load(.acquire)) |ctx| .{ .ctx = ctx } else null
    else
        null;
    const cfg = fast_cfg orelse blk_slow: {
        const dec_v2 = hcDecV2Enabled();
        const l1_v3 = hcL1V3Enabled();
        const raw_l1_ntg = hcL1Ntg();
        const force_bm1 = readCachedBoolEnv(&g_hc_l1_bm1_flag, "TNX_HC_L1_BM1", false);
        const rows_sg = rows_sg_opt orelse hcL1RowsSg(n_down, m_rows, dec_v2);
        const nsg = nsg_opt orelse hcL1Nsg(n_down, rows_sg, m_rows, dec_v2);
        const nb_stream = @divExact(hidden, 256);
        const can_l1_ntg = dec_v2 and raw_l1_ntg != 0 and rows_sg_opt == null and (ksplit_opt == null or ksplit_opt.? == 1) and @rem(raw_l1_ntg, hc) == 0 and @divExact(raw_l1_ntg, hc) >= 2 and @rem(nb_stream, 2) == 0 and nsg >= 4 and nb_stream <= 2 * nsg;
        const eff_l1_ntg: c_int = if (can_l1_ntg) raw_l1_ntg else 0;
        const ksplit = if (eff_l1_ntg != 0) 1 else (ksplit_opt orelse hcL1Ksplit(hidden, m_rows, dec_v2));
        if ((nsg != 1 and nsg != 2 and nsg != 4 and nsg != 8) or (eff_l1_ntg == 0 and @rem(n_down, nsg * rows_sg) != 0) or @rem(nb_stream, ksplit) != 0) return error.TurboNaxBadShape;
        const nb_part = @divExact(nb_stream, ksplit);
        const use_l1_v3 = dec_v2 and (l1_v3 or eff_l1_ntg != 0) and @rem(nb_part, 2) == 0 and nsg >= 4 and nb_stream <= 2 * nsg;
        const can_bm8 = rows_sg <= 2 and (nb_part * rows_sg) <= 8 and @rem(nb_part, 2) == 0;
        const force_bm2 = readCachedBoolEnv(&g_hc_l1_bm2_flag, "TNX_HC_L1_BM2", false);
        const max_c1_tiled = dec_v2 and nsg >= nb_stream and @rem(nb_part, 2) == 0;
        const bm: c_int = if (force_bm1) 1 else if (force_bm2 and @rem(m_rows, 2) == 0) 2 else if (use_l1_v3) blk_bm_v3: {
            if (m_rows <= 8) break :blk_bm_v3 m_rows;
            if (@rem(m_rows, 8) == 0) break :blk_bm_v3 8;
            if (@rem(m_rows, 4) == 0) break :blk_bm_v3 4;
            if (@rem(m_rows, 2) == 0) break :blk_bm_v3 2;
            break :blk_bm_v3 1;
        } else if (dec_v2) blk_bm2: {
            if (max_c1_tiled) {
                if (m_rows <= 4) break :blk_bm2 m_rows;
                if (@rem(m_rows, 4) == 0) break :blk_bm2 4;
                if (@rem(m_rows, 2) == 0) break :blk_bm2 2;
            }
            const hidden_part = nb_part * 256;
            if (m_rows <= 8 and m_rows * hidden_part <= 4096) break :blk_bm2 m_rows;
            if (@rem(m_rows, 8) == 0 and 8 * hidden_part <= 4096) break :blk_bm2 8;
            if (@rem(m_rows, 4) == 0 and 4 * hidden_part <= 4096) break :blk_bm2 4;
            if (@rem(m_rows, 2) == 0 and 2 * hidden_part <= 4096) break :blk_bm2 2;
            if (can_bm8) {
                if (m_rows <= 8) break :blk_bm2 m_rows;
                if (@rem(m_rows, 8) == 0) break :blk_bm2 8;
            }
            break :blk_bm2 1;
        } else if (can_bm8) blk_bm: {
            if (m_rows <= 8) break :blk_bm m_rows;
            if (@rem(m_rows, 8) == 0) break :blk_bm 8;
            if (@rem(m_rows, 4) == 0) break :blk_bm 4;
            break :blk_bm 1;
        } else if (nb_part <= 8) switch (m_rows) {
            1, 2, 3 => m_rows,
            4 => 2,
            else => 1,
        } else 1;
        const grid_y: c_int = @divExact(m_rows, bm);
        const key = NormRotDownCfgKey{ .hc = hc, .hidden = hidden, .n_down = n_down, .m_rows = m_rows, .bm = bm, .rows_sg = rows_sg, .nsg = nsg, .ksplit = ksplit, .eps_bits = eps_bits, .with_write = with_write, .with_inj = with_inj, .dec_v2 = dec_v2, .l1_v3 = use_l1_v3, .l1_ntg = eff_l1_ntg };
        _ = std.c.pthread_mutex_lock(&g_hc_mu);
        const c_found = g_norm_rot_down_cfgs.get(key) orelse blk_cfg: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(c);
                _ = std.c.pthread_mutex_unlock(&g_hc_mu);
            }
            const k_w = hc * hidden;
            const h_sh = [_]c_int{ 1, m_rows, k_w };
            const n4_sh = [_]c_int{ 1, m_rows, hc, hidden };
            const dp_sh = [_]c_int{ m_rows, hc * ksplit, n_down };
            const injp_sh = [_]c_int{ m_rows, hc, hc };
            if (with_write) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &h_sh, 3, .bfloat16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &n4_sh, 4, .bfloat16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &dp_sh, 3, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &injp_sh, 3, .float32));

            const nt = nsg * 32;
            const total_tgs = if (eff_l1_ntg != 0) eff_l1_ntg else (@divExact(n_down, nsg * rows_sg) * ksplit + 1) * hc;
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, total_tgs * nt, grid_y, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nt, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HC", hc));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HIDDEN", hidden));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N_DOWN", n_down));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM", bm));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ROWS_SG", rows_sg));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG", nsg));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "KSPLIT", ksplit));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "EPS_BITS", @bitCast(eps_bits)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "WITH_INJ", @intFromBool(with_inj)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "DEC_V2", @intFromBool(dec_v2)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "L1_V3", @intFromBool(use_l1_v3)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "L1_NTG", eff_l1_ntg));
            try g_norm_rot_down_cfgs.put(std.heap.c_allocator, key, c);
            break :blk_cfg c;
        };
        if (is_std_shape) {
            const cur_eps = g_hc_fast_eps_bits.load(.monotonic);
            if (cur_eps == 0) {
                g_hc_fast_eps_bits.store(eps_bits, .release);
                g_l1_fast_cfgs[@intCast(m_rows)][@intFromBool(with_write)][@intFromBool(with_inj)].store(c_found.ctx, .release);
            } else if (cur_eps == eps_bits) {
                g_l1_fast_cfgs[@intCast(m_rows)][@intFromBool(with_write)][@intFromBool(with_inj)].store(c_found.ctx, .release);
            }
        }
        _ = std.c.pthread_mutex_unlock(&g_hc_mu);
        break :blk_slow c_found;
    };

    const inj_in = inj_w orelse norm_w;
    const w_ins = [_]mlx.mlx_array{ h_in, norm_w, down_q, down_s, inj_in, prev_out orelse h_in, prev_inj orelse norm_w };
    const ins: []const mlx.mlx_array = if (with_write) &w_ins else w_ins[0..5];
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));

    var out: NormRotDownOut = .{
        .h_next = .{ .ctx = null },
        .n4 = mlx.mlx_array_new(),
        .down_part = mlx.mlx_array_new(),
        .inj_part = .{ .ctx = null },
    };
    errdefer out.deinit();
    var idx_off: usize = 0;
    if (with_write) {
        out.h_next = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&out.h_next, ov, idx_off));
        idx_off += 1;
    }
    try mlx.check(mlx.mlx_vector_array_get(&out.n4, ov, idx_off));
    try mlx.check(mlx.mlx_vector_array_get(&out.down_part, ov, idx_off + 1));
    var injp_raw = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&injp_raw, ov, idx_off + 2));
    if (with_inj) {
        out.inj_part = injp_raw;
    } else {
        _ = mlx.mlx_array_free(injp_raw);
    }
    return out;
}

/// 2-Launch HC Launch 1 (`HC_MODE == 8`) with explicit `NSG` (`1`, `2`, `4`, or `8`).
pub fn hcNormRotDownWithNsg(
    h_in: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    down_q: mlx.mlx_array,
    down_s: mlx.mlx_array,
    inj_w: ?mlx.mlx_array,
    prev_out: ?mlx.mlx_array,
    prev_inj: ?mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    n_down: c_int,
    m_rows: c_int,
    eps: f32,
    nsg_opt: ?c_int,
    st: mlx.mlx_stream,
) !NormRotDownOut {
    return hcNormRotDownWithCfg(h_in, norm_w, down_q, down_s, inj_w, prev_out, prev_inj, hc, hidden, n_down, m_rows, eps, nsg_opt, null, null, st);
}

/// 2-Launch HC Launch 1 (`HC_MODE == 8`): folded deferred `hcWrite` + per-stream RMSNorm * `norm_w`
/// + H256 FWHT in TG SRAM + `down` HINT8 GEMV partials (`down_part [M, hc * ksplit, n_down]`) + `inj_part [M, hc, hc]`.
pub fn hcNormRotDown(
    h_in: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    down_q: mlx.mlx_array,
    down_s: mlx.mlx_array,
    inj_w: ?mlx.mlx_array,
    prev_out: ?mlx.mlx_array,
    prev_inj: ?mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    n_down: c_int,
    m_rows: c_int,
    eps: f32,
    st: mlx.mlx_stream,
) !NormRotDownOut {
    return hcNormRotDownWithNsg(h_in, norm_w, down_q, down_s, inj_w, prev_out, prev_inj, hc, hidden, n_down, m_rows, eps, null, st);
}

/// 2-Launch BF16 HC Launch 1 (`HC_MODE == 9`): optional deferred `hcWrite` + per-stream RMSNorm * `norm_w`
/// + `down_w [hc*hidden, n_down]` BF16 matmul partials -> `down_part [M, hc, n_down]` + `inj_part [M, hc, hc]`.
pub fn bf16HcNormDown(
    h_in: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    down_w: mlx.mlx_array,
    inj_w: ?mlx.mlx_array,
    prev_out: ?mlx.mlx_array,
    prev_inj: ?mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    n_down: c_int,
    m_rows: c_int,
    eps: f32,
    st: mlx.mlx_stream,
) !NormRotDownOut {
    const with_write = prev_out != null and prev_inj != null;
    const with_inj = inj_w != null;
    if (m_rows < 1 or m_rows > 32 or hc < 1 or hc > 8 or hidden < 256 or hidden > 4096 or @rem(hidden, 256) != 0 or n_down < 16 or @rem(n_down, 16) != 0) {
        return error.TurboNaxBadShape;
    }
    const kern = try getBf16NormDownKernel(with_write);
    const eps_bits: u32 = @bitCast(eps);
    const key = Bf16NormDownCfgKey{ .hc = hc, .hidden = hidden, .n_down = n_down, .m_rows = m_rows, .eps_bits = eps_bits, .with_write = with_write, .with_inj = with_inj };
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    const cfg = g_bf16_norm_down_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_hc_mu);
        }
        const k_w = hc * hidden;
        const h_sh = [_]c_int{ 1, m_rows, k_w };
        const n4_sh = [_]c_int{ 1, m_rows, hc, hidden };
        const dp_sh = [_]c_int{ m_rows, hc, n_down };
        const injp_sh = [_]c_int{ m_rows, hc, hc };
        if (with_write) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &h_sh, 3, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &n4_sh, 4, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &dp_sh, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &injp_sh, 3, .float32));

        const n_blocks = @divExact(n_down, 16);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, hc * n_blocks * 256, m_rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HC", hc));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HIDDEN", hidden));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N_DOWN", n_down));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "EPS_BITS", @bitCast(eps_bits)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "WITH_INJ", @intFromBool(with_inj)));
        try g_bf16_norm_down_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_hc_mu);

    const inj_in = inj_w orelse norm_w;
    const w_ins = [_]mlx.mlx_array{ h_in, norm_w, down_w, inj_in, prev_out orelse h_in, prev_inj orelse norm_w };
    const ins: []const mlx.mlx_array = if (with_write) &w_ins else w_ins[0..4];
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));

    var out: NormRotDownOut = .{
        .h_next = .{ .ctx = null },
        .n4 = mlx.mlx_array_new(),
        .down_part = mlx.mlx_array_new(),
        .inj_part = .{ .ctx = null },
    };
    errdefer out.deinit();
    var idx_off: usize = 0;
    if (with_write) {
        out.h_next = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&out.h_next, ov, idx_off));
        idx_off += 1;
    }
    try mlx.check(mlx.mlx_vector_array_get(&out.n4, ov, idx_off));
    try mlx.check(mlx.mlx_vector_array_get(&out.down_part, ov, idx_off + 1));
    var injp_raw = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&injp_raw, ov, idx_off + 2));
    if (with_inj) {
        out.inj_part = injp_raw;
    } else {
        _ = mlx.mlx_array_free(injp_raw);
    }
    return out;
}

/// 2-Launch BF16 HC Launch 2 (`HC_MODE == 10`): reduce `down_part [M, hc, n_down]` + SiLU
/// + `up_w [n_down, hc*hidden]` BF16 matmul + `sigmoid * n4` + `mean_hc` + optional `inj_part` reduce.
pub fn bf16HcSiluUpMix(
    down_part: mlx.mlx_array,
    up_w: mlx.mlx_array,
    n4: mlx.mlx_array,
    inj_part_opt: ?mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    n_down: c_int,
    m_rows: c_int,
    st: mlx.mlx_stream,
) !UpMixWithInjOut {
    const with_inj = inj_part_opt != null;
    if (m_rows < 1 or m_rows > 32 or hc < 1 or hc > 8 or hidden < 32 or @rem(hidden, 32) != 0 or n_down < 4 or @rem(n_down, 4) != 0) {
        return error.TurboNaxBadShape;
    }
    const kern = try getBf16UpMixKernel(with_inj);
    const key = Bf16UpMixCfgKey{ .hc = hc, .hidden = hidden, .n_down = n_down, .m_rows = m_rows, .with_inj = with_inj };
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    const cfg = g_bf16_up_mix_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_hc_mu);
        }
        const osh = [_]c_int{ 1, m_rows, hidden };
        const inj_sh = [_]c_int{ 1, m_rows, hc, 1 };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 3, .bfloat16));
        if (with_inj) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &inj_sh, 4, .bfloat16));
        const gx = @divExact(hidden, 32) * 128;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, gx, m_rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HC", hc));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HIDDEN", hidden));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N_DOWN", n_down));
        try g_bf16_up_mix_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_hc_mu);

    const ins_inj = [_]mlx.mlx_array{ down_part, up_w, n4, inj_part_opt orelse down_part };
    const ins: []const mlx.mlx_array = if (with_inj) &ins_inj else ins_inj[0..3];
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));

    var out: UpMixWithInjOut = .{
        .mixed = mlx.mlx_array_new(),
        .inj = .{ .ctx = null },
    };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.mixed, ov, 0));
    if (with_inj) {
        out.inj = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&out.inj, ov, 1));
    }
    return out;
}

pub const NormQuantDecodeOut = struct {
    h_next: mlx.mlx_array, // [1, M, hc * hidden] bf16 or null-ctx
    n4: mlx.mlx_array, // [1, M, hc, hidden] bf16
    xq: mlx.mlx_array, // [M, hc * hidden] int8
    xs: mlx.mlx_array, // [M, hc * (hidden / 256)] f32
    inj_part: mlx.mlx_array, // [M, hc, hc] f32 or null-ctx

    pub fn deinit(self: *NormQuantDecodeOut) void {
        if (self.h_next.ctx != null) _ = mlx.mlx_array_free(self.h_next);
        if (self.n4.ctx != null) _ = mlx.mlx_array_free(self.n4);
        if (self.xq.ctx != null) _ = mlx.mlx_array_free(self.xq);
        if (self.xs.ctx != null) _ = mlx.mlx_array_free(self.xs);
        if (self.inj_part.ctx != null) _ = mlx.mlx_array_free(self.inj_part);
        self.* = .{
            .h_next = .{ .ctx = null },
            .n4 = .{ .ctx = null },
            .xq = .{ .ctx = null },
            .xs = .{ .ctx = null },
            .inj_part = .{ .ctx = null },
        };
    }
};

/// Parallel decode `(hc * 256, M)` fused optional `hcWrite` + per-stream RMSNorm * `norm_w`
/// + H256 FWHT + INT8 B256F quantize (`xq [M, k_w]`, `xs [M, k_w/256]`) + partial `inj_part [M, hc, hc]`.
pub fn hcNormQuantDecode(
    h_in: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    inj_w: ?mlx.mlx_array,
    prev_out: ?mlx.mlx_array,
    prev_inj: ?mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    eps: f32,
    st: mlx.mlx_stream,
) !NormQuantDecodeOut {
    const with_write = prev_out != null and prev_inj != null;
    const with_inj = inj_w != null;
    if (m_rows < 1 or m_rows > 16 or hc < 1 or hc > 16 or hidden < 256 or hidden > 16384 or @rem(hidden, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    const kern = try getNormQuantDecodeKernel(with_write);
    const eps_bits: u32 = @bitCast(eps);
    const key = NormQuantDecCfgKey{ .hc = hc, .hidden = hidden, .m_rows = m_rows, .eps_bits = eps_bits, .with_write = with_write, .with_inj = with_inj };
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    const cfg = g_norm_quant_dec_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_hc_mu);
        }
        const k_w = hc * hidden;
        const nb_tot = @divExact(k_w, 256);
        const h_sh = [_]c_int{ 1, m_rows, k_w };
        const n4_sh = [_]c_int{ 1, m_rows, hc, hidden };
        const xq_sh = [_]c_int{ m_rows, k_w };
        const xs_sh = [_]c_int{ m_rows, nb_tot };
        const injp_sh = [_]c_int{ m_rows, hc, hc };
        if (with_write) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &h_sh, 3, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &n4_sh, 4, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &xq_sh, 2, .int8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &xs_sh, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &injp_sh, 3, .float32));

        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, hc * 256, m_rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HC", hc));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HIDDEN", hidden));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "EPS_BITS", @bitCast(eps_bits)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "WITH_INJ", @intFromBool(with_inj)));
        try g_norm_quant_dec_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_hc_mu);

    const inj_in = inj_w orelse norm_w;
    const w_ins = [_]mlx.mlx_array{ h_in, norm_w, inj_in, prev_out orelse h_in, prev_inj orelse norm_w };
    const ins: []const mlx.mlx_array = if (with_write) &w_ins else w_ins[0..3];
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));

    var out: NormQuantDecodeOut = .{
        .h_next = .{ .ctx = null },
        .n4 = mlx.mlx_array_new(),
        .xq = mlx.mlx_array_new(),
        .xs = mlx.mlx_array_new(),
        .inj_part = .{ .ctx = null },
    };
    errdefer out.deinit();
    var idx_off: usize = 0;
    if (with_write) {
        out.h_next = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&out.h_next, ov, idx_off));
        idx_off += 1;
    }
    try mlx.check(mlx.mlx_vector_array_get(&out.n4, ov, idx_off));
    try mlx.check(mlx.mlx_vector_array_get(&out.xq, ov, idx_off + 1));
    try mlx.check(mlx.mlx_vector_array_get(&out.xs, ov, idx_off + 2));
    var injp_raw = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&injp_raw, ov, idx_off + 3));
    if (with_inj) {
        out.inj_part = injp_raw;
    } else {
        _ = mlx.mlx_array_free(injp_raw);
    }
    return out;
}

fn hcUpV2Enabled() bool {
    if (std.c.getenv("TNX_HC_UP_V2")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "0")) return false;
        if (std.mem.eql(u8, sp, "1")) return true;
    }
    return true;
}

fn hcUpFastEnabled() bool {
    if (std.c.getenv("TNX_HC_UP_FAST")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "0")) return false;
        if (std.mem.eql(u8, sp, "1")) return true;
    }
    return false;
}

fn hcUpExp2Enabled() bool {
    if (std.c.getenv("TNX_HC_UP_EXP2")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "0")) return false;
        if (std.mem.eql(u8, sp, "1")) return true;
    }
    return false;
}

fn hcUpDirect256Enabled() bool {
    if (std.c.getenv("TNX_HC_UP_DIRECT_256")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "0")) return false;
        if (std.mem.eql(u8, sp, "1")) return true;
    }
    return false;
}

fn upMixPrefillCfgSel(m_rows: c_int) u8 {
    _ = m_rows;
    if (std.c.getenv("TNX_HC_UP_CFG")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "0")) return 0;
        if (std.mem.eql(u8, sp, "1")) return 1;
        if (std.mem.eql(u8, sp, "2")) return 2;
        if (std.mem.eql(u8, sp, "3")) return 3;
        if (std.mem.eql(u8, sp, "4")) return 4;
        if (std.mem.eql(u8, sp, "5")) return 5;
        if (std.mem.eql(u8, sp, "6")) return 6;
        if (std.mem.eql(u8, sp, "7")) return 7;
        if (std.mem.eql(u8, sp, "8")) return 8;
    }
    if (std.c.getenv("TNX_HC_UP_WIDE")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "1")) return 1;
        if (std.mem.eql(u8, sp, "0")) return 0;
    }
    return 0;
}

fn launchUpMixPrefillWithOpts(
    kern: mlx.mlx_fast_metal_kernel,
    ins: []const mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    cfg_opt: ?u8,
    up_fast_opt: ?bool,
    mt_opt: ?c_int,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    return launchUpMixPrefillFull(kern, ins, hc, hidden, m_rows, cfg_opt, up_fast_opt, mt_opt, null, null, null, st);
}

fn launchUpMixPrefillFull(
    kern: mlx.mlx_fast_metal_kernel,
    ins: []const mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    cfg_opt: ?u8,
    up_fast_opt: ?bool,
    mt_opt: ?c_int,
    up_exp2_opt: ?bool,
    up_direct_256_opt: ?bool,
    nsg_opt: ?c_int,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    const from_h = ins.len == 7;
    const up_exp2: bool = up_exp2_opt orelse hcUpExp2Enabled();
    const smemFast = struct {
        fn bytes(fh: bool, hc_n: c_int, bm_n: c_int, bn_n: c_int, exp2_on: bool) c_int {
            const nw_b: c_int = if (exp2_on) 4 else 2;
            const c_sc: c_int = if (fh) (bm_n + hc_n * bm_n + hc_n * bn_n) * 4 + (hc_n * bn_n) * nw_b else (bm_n + hc_n * bn_n) * 4;
            const full_ht: c_int = if (bm_n >= 32) 16 else bm_n;
            const ht_rows: c_int = if (bm_n < 32 and exp2_on and fh and c_sc + full_ht * (bn_n + 8) * 2 > 16384) 8 else full_ht;
            const ht_bytes: c_int = ht_rows * (bn_n + 8) * 2;
            const use_h_db: bool = (bm_n == ht_rows) and (c_sc + 2 * ht_bytes <= 16384);
            return c_sc + (if (use_h_db) @as(c_int, 2) else @as(c_int, 1)) * ht_bytes;
        }
    }.bytes;
    const smemFor = struct {
        fn bytes(fh: bool, hc_n: c_int, bm_n: c_int, bn_n: c_int, ht_on: c_int, ot_r: c_int, u_v2: bool, exp2_on: bool) c_int {
            const nw_b: c_int = if (exp2_on) 4 else 2;
            const c_sc: c_int = if (fh) (bm_n + hc_n * bm_n + hc_n * bn_n) * 4 + (hc_n * bn_n) * nw_b else (bm_n + hc_n * bn_n) * 4;
            const direct_out = u_v2;
            const eff_ot_r: c_int = if (direct_out and (ot_r == 16 or ot_r == 32) and ot_r <= bm_n) ot_r else 32;
            const ot_bytes: c_int = if (direct_out) 0 else (eff_ot_r * (bn_n + 8) * 2);
            const ht_rows: c_int = if (bm_n == 64 and bn_n == 64) 64 else if (bm_n < 32) bm_n else 32;
            const ht_bytes: c_int = ht_rows * (bn_n + 8) * 2;
            const comp_bytes: c_int = if (ht_on != 0 and (c_sc + ht_bytes) <= 16384) (c_sc + ht_bytes) else c_sc;
            return @max(comp_bytes, ot_bytes);
        }
    }.bytes;

    const want_direct_256 = up_direct_256_opt orelse (if (cfg_opt != null or up_fast_opt != null) false else hcUpDirect256Enabled());
    const want_up_fast = if (want_direct_256) false else (up_fast_opt orelse (if (cfg_opt != null) false else hcUpFastEnabled()));
    var up_fast: bool = false;
    var bm: c_int = 32;
    var bn: c_int = 128;
    var nsg: c_int = 4;
    var up_v2: bool = hcUpV2Enabled();
    var use_htile: c_int = 1;
    var ot_rows_req: c_int = 16;
    var swz_req: c_int = 0;
    var mt_up: c_int = 1;

    if (want_direct_256 and hidden >= 256 and @rem(hidden, 256) == 0) {
        up_fast = false;
        up_v2 = true;
        bm = 16;
        bn = 256;
        use_htile = 0;
        ot_rows_req = 16;
        mt_up = 1;
        nsg = nsg_opt orelse blk_dnsg: {
            if (std.c.getenv("TNX_HC_UP_NSG")) |raw| {
                const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                if (std.mem.eql(u8, sp, "4")) break :blk_dnsg 4;
                if (std.mem.eql(u8, sp, "8")) break :blk_dnsg 8;
            }
            break :blk_dnsg 8;
        };
        swz_req = blk_dswz: {
            if (std.c.getenv("TNX_HC_UP_SWZ")) |raw| {
                const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                if (std.mem.eql(u8, sp, "0")) break :blk_dswz 0;
                if (std.mem.eql(u8, sp, "1")) break :blk_dswz 1;
            }
            break :blk_dswz 0;
        };
        if (smemFor(from_h, hc, bm, bn, use_htile, ot_rows_req, up_v2, up_exp2) > 16384) return error.TurboNaxBadShape;
    } else if (want_up_fast) {
        const fast_cfg_sel: u8 = if (cfg_opt) |cv| cv else blk_fcfg: {
            if (std.c.getenv("TNX_HC_UP_FAST_CFG")) |raw| {
                const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                if (std.mem.eql(u8, sp, "0")) break :blk_fcfg 0;
                if (std.mem.eql(u8, sp, "1")) break :blk_fcfg 1;
                if (std.mem.eql(u8, sp, "2")) break :blk_fcfg 2;
            }
            break :blk_fcfg 0;
        };
        const can_256 = hidden >= 256 and @rem(hidden, 256) == 0;
        const can_128 = hidden >= 128 and @rem(hidden, 128) == 0;
        if (fast_cfg_sel == 0 and can_256 and smemFast(from_h, hc, 16, 256, up_exp2) <= 16384) {
            up_fast = true;
            bm = 16;
            bn = 256;
            nsg = 8;
        } else if (fast_cfg_sel == 2 and can_256 and smemFast(from_h, hc, 32, 256, up_exp2) <= 16384) {
            up_fast = true;
            bm = 32;
            bn = 256;
            nsg = 8;
        } else if (can_128 and smemFast(from_h, hc, 16, 128, up_exp2) <= 16384) {
            up_fast = true;
            bm = 16;
            bn = 128;
            nsg = 4;
        }
        if (up_fast) {
            up_v2 = true;
            use_htile = 1;
            ot_rows_req = 16;
            mt_up = if (mt_opt) |mtv| mtv else blk_mt: {
                if (std.c.getenv("TNX_HC_UP_FAST_MT")) |raw| {
                    const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                    if (std.mem.eql(u8, sp, "1")) break :blk_mt 1;
                    if (std.mem.eql(u8, sp, "2")) break :blk_mt 2;
                    if (std.mem.eql(u8, sp, "4")) break :blk_mt 4;
                    if (std.mem.eql(u8, sp, "8")) break :blk_mt 8;
                }
                if (bm >= 32) {
                    break :blk_mt if (m_rows >= 1024) 2 else 1;
                }
                break :blk_mt if (m_rows >= 2048) 4 else if (m_rows >= 512) 2 else 1;
            };
            if (mt_up < 1 or mt_up > 16) mt_up = 1;
            swz_req = blk_fswz: {
                if (std.c.getenv("TNX_HC_UP_FAST_SWZ")) |raw| {
                    const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                    if (std.mem.eql(u8, sp, "0")) break :blk_fswz 0;
                    if (std.mem.eql(u8, sp, "1")) break :blk_fswz 1;
                }
                break :blk_fswz 1;
            };
        }
    }

    if (!up_fast and !(want_direct_256 and hidden >= 256 and @rem(hidden, 256) == 0)) {
        const cfg_sel = cfg_opt orelse upMixPrefillCfgSel(m_rows);
        const can_256 = hidden >= 256 and @rem(hidden, 256) == 0;
        const can_128 = hidden >= 128 and @rem(hidden, 128) == 0;
        const force_wide_256 = can_256 and (cfg_sel == 5 or cfg_sel == 6 or cfg_sel == 7 or cfg_sel == 8);
        if (force_wide_256) {
            up_v2 = true;
            use_htile = 0;
        } else {
            use_htile = if (!up_v2) 1 else blk_ht: {
                if (std.c.getenv("TNX_HC_UP_HTILE")) |raw| {
                    const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                    if (std.mem.eql(u8, sp, "0")) break :blk_ht 0;
                    if (std.mem.eql(u8, sp, "1")) break :blk_ht 1;
                }
                break :blk_ht 0;
            };
        }
        ot_rows_req = if (!up_v2) 32 else blk_ot: {
            if (std.c.getenv("TNX_HC_UP_OT_ROWS")) |raw| {
                const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                if (std.mem.eql(u8, sp, "16")) break :blk_ot 16;
                if (std.mem.eql(u8, sp, "32")) break :blk_ot 32;
            }
            break :blk_ot 16;
        };
        swz_req = if (!up_v2 or use_htile != 0) 0 else blk_swz: {
            if (std.c.getenv("TNX_HC_UP_SWZ")) |raw| {
                const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                if (std.mem.eql(u8, sp, "0")) break :blk_swz 0;
                if (std.mem.eql(u8, sp, "1")) break :blk_swz 1;
            }
            break :blk_swz if (cfg_sel == 5 or cfg_sel == 6 or cfg_sel == 7 or cfg_sel == 8 or (cfg_sel == 4 and m_rows >= 1024)) 1 else 0;
        };
        const use_64x256 = can_256 and cfg_sel == 5 and smemFor(from_h, hc, 64, 256, use_htile, ot_rows_req, up_v2, up_exp2) <= 16384;
        const use_32x256 = can_256 and (cfg_sel == 6 or cfg_sel == 8) and smemFor(from_h, hc, 32, 256, use_htile, ot_rows_req, up_v2, up_exp2) <= 16384;
        const use_16x256 = can_256 and cfg_sel == 7 and smemFor(from_h, hc, 16, 256, use_htile, ot_rows_req, up_v2, up_exp2) <= 16384;
        const use_32x128 = can_128 and cfg_sel == 0 and smemFor(from_h, hc, 32, 128, use_htile, ot_rows_req, up_v2, up_exp2) <= 16384;
        const use_64x128 = can_128 and cfg_sel == 1 and smemFor(from_h, hc, 64, 128, use_htile, ot_rows_req, up_v2, up_exp2) <= 16384;
        const use_64x64 = cfg_sel == 3 and smemFor(from_h, hc, 64, 64, use_htile, ot_rows_req, up_v2, up_exp2) <= 16384;
        const use_32x64 = cfg_sel == 2 and smemFor(from_h, hc, 32, 64, use_htile, ot_rows_req, up_v2, up_exp2) <= 16384;
        const use_128x64 = cfg_sel == 4 and smemFor(from_h, hc, 128, 64, use_htile, ot_rows_req, up_v2, up_exp2) <= 16384;
        const use_32x128_fb = can_128 and !use_64x256 and !use_32x256 and !use_16x256 and !use_32x128 and !use_64x128 and !use_64x64 and !use_32x64 and !use_128x64 and smemFor(from_h, hc, 32, 128, use_htile, ot_rows_req, up_v2, up_exp2) <= 16384;
        bm = if (use_128x64) 128 else if (use_64x256 or use_64x128 or use_64x64) 64 else if (use_16x256) 16 else 32;
        bn = if (use_64x256 or use_32x256 or use_16x256) 256 else if (use_32x128 or use_64x128 or use_32x128_fb) 128 else 64;
        const nsg_def: c_int = if (use_64x256) 16 else if (use_32x256 or use_16x256 or use_64x128 or use_128x64 or use_64x64) 8 else 4;
        nsg = nsg_opt orelse blk_nsg: {
            if (std.c.getenv("TNX_HC_UP_NSG")) |raw| {
                const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                if (std.mem.eql(u8, sp, "4") and @divExact(bm * bn, 4 * 32) <= 64) break :blk_nsg 4;
                if (std.mem.eql(u8, sp, "8") and @divExact(bm * bn, 8 * 32) <= 64) break :blk_nsg 8;
                if (std.mem.eql(u8, sp, "16") and bm >= 64 and bn >= 128 and @divExact(bm * bn, 16 * 32) <= 64) break :blk_nsg 16;
            }
            break :blk_nsg nsg_def;
        };
        if ((nsg != 4 and nsg != 8 and nsg != 16) or @divExact(bm * bn, nsg * 32) > 64) {
            return error.TurboNaxBadShape;
        }
        if (smemFor(from_h, hc, bm, bn, use_htile, ot_rows_req, up_v2, up_exp2) > 16384) return error.TurboNaxBadShape;
    }

    const key = UpMixPrefillCfgKey{ .from_h = from_h, .hc = hc, .hidden = hidden, .m_rows = m_rows, .bm = bm, .bn = bn, .nsg = nsg, .v2 = up_v2, .use_htile = use_htile, .ot_rows = ot_rows_req, .swz = swz_req, .up_fast = up_fast, .mt_up = mt_up, .up_exp2 = up_exp2 };
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    const cfg = g_up_mix_prefill_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_hc_mu);
        }
        const osh = [_]c_int{ 1, m_rows, hidden };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 3, .bfloat16));
        const nt: c_int = nsg * 32;
        const tn = @divExact(hidden, bn);
        const tm = @divTrunc(m_rows + bm * mt_up - 1, bm * mt_up);
        if (swz_req != 0) {
            const swz_w: c_int = if (tn >= 8) 8 else tn;
            const n_blks = @divTrunc(tn + swz_w - 1, swz_w);
            const total_tgs = n_blks * tm * swz_w;
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, total_tgs * nt, 1, 1));
        } else {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, tn * nt, tm, 1));
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nt, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HC", hc));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HIDDEN", hidden));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM", bm));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BN", bn));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG", nsg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "UP_V2", @intFromBool(up_v2)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "Q_USE_HTILE", use_htile));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "Q_OT_ROWS", ot_rows_req));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HC6_SWZ", swz_req));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "UP_FAST", @intFromBool(up_fast)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "MT_UP", mt_up));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "UP_EXP2", @intFromBool(up_exp2)));
        try g_up_mix_prefill_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_hc_mu);

    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));
    var mixed = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(mixed);
    try mlx.check(mlx.mlx_vector_array_get(&mixed, ov, 0));
    return mixed;
}

fn launchUpMixPrefillWithCfg(
    kern: mlx.mlx_fast_metal_kernel,
    ins: []const mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    cfg_opt: ?u8,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    return launchUpMixPrefillWithOpts(kern, ins, hc, hidden, m_rows, cfg_opt, null, null, st);
}

fn launchUpMixPrefill(
    kern: mlx.mlx_fast_metal_kernel,
    ins: []const mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    return launchUpMixPrefillWithOpts(kern, ins, hc, hidden, m_rows, null, null, null, st);
}

fn hcUpMixPrefillFromHFull(
    act_q: mlx.mlx_array,
    act_s: mlx.mlx_array,
    up_q: mlx.mlx_array,
    up_s: mlx.mlx_array,
    h_cur: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    inv_rms: mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    cfg_opt: ?u8,
    up_fast_opt: ?bool,
    mt_opt: ?c_int,
    up_exp2_opt: ?bool,
    up_direct_256_opt: ?bool,
    nsg_opt: ?c_int,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m_rows < 1 or hc < 1 or hc > 16 or hidden < 64 or @rem(hidden, 64) != 0) {
        return error.TurboNaxBadShape;
    }
    var h_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h_c);
    try mlx.check(mlx.mlx_contiguous(&h_c, h_cur, false, st));
    const kern = try getUpMixPrefillFromHKernel();
    const ins = [_]mlx.mlx_array{ act_q, act_s, up_q, up_s, h_c, norm_w, inv_rms };
    return launchUpMixPrefillFull(kern, &ins, hc, hidden, m_rows, cfg_opt, up_fast_opt, mt_opt, up_exp2_opt, up_direct_256_opt, nsg_opt, st);
}

fn hcUpMixPrefillFull(
    act_q: mlx.mlx_array,
    act_s: mlx.mlx_array,
    up_q: mlx.mlx_array,
    up_s: mlx.mlx_array,
    n4: mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    cfg_opt: ?u8,
    up_fast_opt: ?bool,
    mt_opt: ?c_int,
    up_exp2_opt: ?bool,
    up_direct_256_opt: ?bool,
    nsg_opt: ?c_int,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m_rows < 1 or hc < 1 or hc > 16 or hidden < 64 or @rem(hidden, 64) != 0) {
        return error.TurboNaxBadShape;
    }
    var n4_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(n4_c);
    try mlx.check(mlx.mlx_contiguous(&n4_c, n4, false, st));
    const kern = try getUpMixPrefillKernel();
    const ins = [_]mlx.mlx_array{ act_q, act_s, up_q, up_s, n4_c };
    return launchUpMixPrefillFull(kern, &ins, hc, hidden, m_rows, cfg_opt, up_fast_opt, mt_opt, up_exp2_opt, up_direct_256_opt, nsg_opt, st);
}

/// Prefill fused NAX `up = act_q @ up_q^T` + `sigmoid(up) * (h_cur * inv_rms * norm_w)` + `mean_hc` with explicit fast config (`0` = 16x256 NSG8, `1` = 16x128 NSG4 DB, `2` = 32x256 NSG8).
pub fn hcUpMixPrefillFromHFastWithCfg(
    act_q: mlx.mlx_array,
    act_s: mlx.mlx_array,
    up_q: mlx.mlx_array,
    up_s: mlx.mlx_array,
    h_cur: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    inv_rms: mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    cfg_opt: ?u8,
    mt_opt: ?c_int,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m_rows < 1 or hc < 1 or hc > 16 or hidden < 64 or @rem(hidden, 64) != 0) {
        return error.TurboNaxBadShape;
    }
    var h_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h_c);
    try mlx.check(mlx.mlx_contiguous(&h_c, h_cur, false, st));
    const kern = try getUpMixPrefillFromHKernel();
    const ins = [_]mlx.mlx_array{ act_q, act_s, up_q, up_s, h_c, norm_w, inv_rms };
    return launchUpMixPrefillWithOpts(kern, &ins, hc, hidden, m_rows, cfg_opt, true, mt_opt, st);
}

/// Prefill fused NAX `up = act_q @ up_q^T` + `sigmoid(up) * n4` + `mean_hc` with explicit fast config (`0` = 16x256 NSG8, `1` = 16x128 NSG4 DB, `2` = 32x256 NSG8).
pub fn hcUpMixPrefillFastWithCfg(
    act_q: mlx.mlx_array,
    act_s: mlx.mlx_array,
    up_q: mlx.mlx_array,
    up_s: mlx.mlx_array,
    n4: mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    cfg_opt: ?u8,
    mt_opt: ?c_int,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m_rows < 1 or hc < 1 or hc > 16 or hidden < 64 or @rem(hidden, 64) != 0) {
        return error.TurboNaxBadShape;
    }
    var n4_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(n4_c);
    try mlx.check(mlx.mlx_contiguous(&n4_c, n4, false, st));
    const kern = try getUpMixPrefillKernel();
    const ins = [_]mlx.mlx_array{ act_q, act_s, up_q, up_s, n4_c };
    return launchUpMixPrefillWithOpts(kern, &ins, hc, hidden, m_rows, cfg_opt, true, mt_opt, st);
}

/// Prefill fused NAX `up = act_q @ up_q^T` + `sigmoid(up) * (h_cur * inv_rms * norm_w)` + `mean_hc` with explicit config (`0` = BM32x128_DB2, `1` = BM64x128_DB1).
pub fn hcUpMixPrefillFromHWithCfg(
    act_q: mlx.mlx_array,
    act_s: mlx.mlx_array,
    up_q: mlx.mlx_array,
    up_s: mlx.mlx_array,
    h_cur: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    inv_rms: mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    cfg_opt: ?u8,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m_rows < 1 or hc < 1 or hc > 16 or hidden < 64 or @rem(hidden, 64) != 0) {
        return error.TurboNaxBadShape;
    }
    var h_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h_c);
    try mlx.check(mlx.mlx_contiguous(&h_c, h_cur, false, st));
    const kern = try getUpMixPrefillFromHKernel();
    const ins = [_]mlx.mlx_array{ act_q, act_s, up_q, up_s, h_c, norm_w, inv_rms };
    return launchUpMixPrefillWithCfg(kern, &ins, hc, hidden, m_rows, cfg_opt, st);
}

/// Prefill fused NAX `up = act_q @ up_q^T` + `sigmoid(up) * n4` + `mean_hc` -> `mixed [1, M, hidden] bf16`.
pub fn hcUpMixPrefill(
    act_q: mlx.mlx_array, // [M, 256] int8
    act_s: mlx.mlx_array, // [M] f32
    up_q: mlx.mlx_array, // [hc * hidden, 256] int8
    up_s: mlx.mlx_array, // [hc * hidden] f32
    n4: mlx.mlx_array, // [1, M, hc, hidden] bf16
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m_rows < 1 or hc < 1 or hc > 16 or hidden < 64 or @rem(hidden, 64) != 0) {
        return error.TurboNaxBadShape;
    }
    var n4_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(n4_c);
    try mlx.check(mlx.mlx_contiguous(&n4_c, n4, false, st));
    const kern = try getUpMixPrefillKernel();
    const ins = [_]mlx.mlx_array{ act_q, act_s, up_q, up_s, n4_c };
    return launchUpMixPrefill(kern, &ins, hc, hidden, m_rows, st);
}

/// Prefill fused NAX `up = act_q @ up_q^T` + `sigmoid(up) * (h_cur * inv_rms * norm_w)` + `mean_hc` -> `mixed [1, M, hidden] bf16`.
/// Eliminates the `n4 [1, M, hc, hidden]` intermediate buffer by recomputing normalized streams in registers.
pub fn hcUpMixPrefillFromH(
    act_q: mlx.mlx_array, // [M, 256] int8
    act_s: mlx.mlx_array, // [M] f32
    up_q: mlx.mlx_array, // [hc * hidden, 256] int8
    up_s: mlx.mlx_array, // [hc * hidden] f32
    h_cur: mlx.mlx_array, // [1, M, hc * hidden] or [B, S, hc * hidden] bf16
    norm_w: mlx.mlx_array, // [hc, hidden] bf16
    inv_rms: mlx.mlx_array, // [M, hc] f32
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m_rows < 1 or hc < 1 or hc > 16 or hidden < 64 or @rem(hidden, 64) != 0) {
        return error.TurboNaxBadShape;
    }
    var h_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h_c);
    try mlx.check(mlx.mlx_contiguous(&h_c, h_cur, false, st));
    const kern = try getUpMixPrefillFromHKernel();
    const ins = [_]mlx.mlx_array{ act_q, act_s, up_q, up_s, h_c, norm_w, inv_rms };
    return launchUpMixPrefill(kern, &ins, hc, hidden, m_rows, st);
}

pub const UpMixQuantPrefillOut = struct {
    mixed: mlx.mlx_array, // [1, M, hidden] bf16
    xq: mlx.mlx_array, // [M, hidden] int8
    xs: mlx.mlx_array, // [hidden / 256, M] f32

    pub fn deinit(self: *UpMixQuantPrefillOut) void {
        if (self.mixed.ctx != null) _ = mlx.mlx_array_free(self.mixed);
        if (self.xq.ctx != null) _ = mlx.mlx_array_free(self.xq);
        if (self.xs.ctx != null) _ = mlx.mlx_array_free(self.xs);
        self.* = .{
            .mixed = .{ .ctx = null },
            .xq = .{ .ctx = null },
            .xs = .{ .ctx = null },
        };
    }
};

pub const UpMixQuantOnlyPrefillOut = struct {
    xq: mlx.mlx_array, // [M, hidden] int8
    xs: mlx.mlx_array, // [hidden / 256, M] f32

    pub fn deinit(self: *UpMixQuantOnlyPrefillOut) void {
        if (self.xq.ctx != null) _ = mlx.mlx_array_free(self.xq);
        if (self.xs.ctx != null) _ = mlx.mlx_array_free(self.xs);
        self.* = .{
            .xq = .{ .ctx = null },
            .xs = .{ .ctx = null },
        };
    }
};

fn upMixQuantPrefillSmem(hc_n: c_int, bm_n: c_int, use_htile: c_int, ht_rows: c_int, ot_rows_in: c_int) c_int {
    const bn_n: c_int = 256;
    const c_sc: c_int = if (use_htile != 0 and bm_n == 32)
        (bm_n + hc_n * bm_n + bn_n) * 4 + bn_n * 2
    else
        (bm_n + hc_n * bm_n + hc_n * bn_n) * 4 + (hc_n * bn_n) * 2;
    const ot_rows: c_int = @min(bm_n, ot_rows_in);
    const ot_bytes: c_int = ot_rows * (bn_n + 8) * 2 + bm_n * 4;
    const ht_bytes: c_int = ht_rows * (bn_n + 8) * 2;
    const comp_bytes: c_int = if (use_htile != 0 and c_sc + ht_bytes <= 16384) c_sc + ht_bytes else c_sc;
    return @max(comp_bytes, ot_bytes);
}

fn hcUpMixQuantPrefillFromHCore(
    comptime write_mixed: bool,
    act_q: mlx.mlx_array,
    act_s: mlx.mlx_array,
    up_q: mlx.mlx_array,
    up_s: mlx.mlx_array,
    h_cur: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    inv_rms: mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    bm_opt: ?c_int,
    st: mlx.mlx_stream,
) !UpMixQuantPrefillOut {
    if (m_rows < 1 or hc < 1 or hc > 16 or hidden < 256 or @rem(hidden, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    const up_v2 = hcUpV2Enabled();
    const upq_cfg_opt: ?u8 = blk_cfg_sel: {
        if (std.c.getenv("TNX_HC_UPQ_CFG")) |raw| {
            const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            if (std.mem.eql(u8, sp, "0")) break :blk_cfg_sel 0;
            if (std.mem.eql(u8, sp, "1")) break :blk_cfg_sel 1;
            if (std.mem.eql(u8, sp, "2")) break :blk_cfg_sel 2;
            if (std.mem.eql(u8, sp, "3")) break :blk_cfg_sel 3;
            if (std.mem.eql(u8, sp, "4")) break :blk_cfg_sel 4;
            if (std.mem.eql(u8, sp, "5")) break :blk_cfg_sel 5;
            if (std.mem.eql(u8, sp, "6")) break :blk_cfg_sel 6;
        }
        break :blk_cfg_sel null;
    };
    const use_htile: c_int = blk_ht: {
        if (std.c.getenv("TNX_HC_UP_Q_HTILE")) |raw| {
            const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            if (std.mem.eql(u8, sp, "0")) break :blk_ht 0;
            if (std.mem.eql(u8, sp, "1")) break :blk_ht 1;
        }
        if (upq_cfg_opt) |cfg_v| {
            break :blk_ht if (cfg_v <= 1 or cfg_v >= 5) 1 else 0;
        }
        if (up_v2) break :blk_ht 0;
        break :blk_ht 1;
    };
    const bm: c_int = if (bm_opt) |b| b else blk_bm: {
        if (std.c.getenv("TNX_HC_UP_Q_BM")) |raw| {
            const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            if (std.mem.eql(u8, sp, "16")) break :blk_bm 16;
            if (std.mem.eql(u8, sp, "32")) break :blk_bm 32;
            if (std.mem.eql(u8, sp, "64")) break :blk_bm 64;
        }
        if (upq_cfg_opt) |cfg_v| {
            break :blk_bm if (cfg_v == 2 or cfg_v >= 4) 32 else 16;
        }
        break :blk_bm if (use_htile != 0) 16 else if (up_v2 and m_rows >= 1024 and upMixQuantPrefillSmem(hc, 64, 0, 8, 16) <= 16384) 64 else if (m_rows >= 512) 32 else 16;
    };
    const ht_rows: c_int = blk_htr: {
        if (std.c.getenv("TNX_HC_UP_Q_HT_ROWS")) |raw| {
            const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            if (std.mem.eql(u8, sp, "8")) break :blk_htr 8;
            if (std.mem.eql(u8, sp, "16")) break :blk_htr 16;
        }
        if (upq_cfg_opt) |cfg_v| {
            if (cfg_v == 6 and bm >= 32) break :blk_htr 16;
        }
        break :blk_htr if (bm >= 32) 8 else 16;
    };
    const q_ot_rows: c_int = if (!up_v2) 16 else blk_qot: {
        if (std.c.getenv("TNX_HC_UP_Q_OT_ROWS")) |raw| {
            const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            if (std.mem.eql(u8, sp, "8")) break :blk_qot 8;
            if (std.mem.eql(u8, sp, "16")) break :blk_qot 16;
        }
        if (upq_cfg_opt) |cfg_v| {
            if (cfg_v >= 4) break :blk_qot 8;
        }
        break :blk_qot if (use_htile != 0 and bm >= 32) 8 else 16;
    };
    if ((bm != 16 and bm != 32 and !(bm == 64 and up_v2 and use_htile == 0)) or (ht_rows != 8 and ht_rows != 16) or (q_ot_rows != 8 and q_ot_rows != 16) or ht_rows > bm or upMixQuantPrefillSmem(hc, bm, use_htile, ht_rows, q_ot_rows) > 16384) {
        return error.TurboNaxBadShape;
    }
    const swz_req: c_int = if (!up_v2) 0 else blk_swz: {
        if (std.c.getenv("TNX_HC_UP_Q_SWZ")) |raw| {
            const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            if (std.mem.eql(u8, sp, "0")) break :blk_swz 0;
            if (std.mem.eql(u8, sp, "1")) break :blk_swz 1;
        }
        if (upq_cfg_opt) |cfg_v| {
            if (cfg_v >= 4) break :blk_swz 1;
        }
        if (use_htile != 0) break :blk_swz 0;
        break :blk_swz if (m_rows >= 1024) 1 else 0;
    };

    var h_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h_c);
    try mlx.check(mlx.mlx_contiguous(&h_c, h_cur, false, st));
    const kern = if (write_mixed) try getUpMixQuantPrefillFromHKernel() else try getUpMixQuantOnlyPrefillFromHKernel();

    const nsg: c_int = blk_nsg: {
        if (std.c.getenv("TNX_HC_UP_Q_NSG")) |raw| {
            const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            if (std.mem.eql(u8, sp, "4")) break :blk_nsg 4;
            if (std.mem.eql(u8, sp, "8")) break :blk_nsg 8;
        }
        if (upq_cfg_opt) |cfg_v| {
            break :blk_nsg if (cfg_v == 0) 4 else 8;
        }
        break :blk_nsg 8;
    };
    const key = UpMixQuantPrefillCfgKey{ .hc = hc, .hidden = hidden, .m_rows = m_rows, .bm = bm, .nsg = nsg, .v2 = up_v2, .use_htile = use_htile, .ht_rows = ht_rows, .ot_rows = q_ot_rows, .swz = swz_req, .write_mixed = write_mixed };
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    const cfg = g_up_mix_quant_prefill_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_hc_mu);
        }
        const bn: c_int = 256;
        const nt: c_int = nsg * 32;
        const nb = @divExact(hidden, bn);
        const mix_sh = [_]c_int{ 1, m_rows, hidden };
        const xq_sh = [_]c_int{ m_rows, hidden };
        const xs_sh = [_]c_int{ nb, m_rows };
        if (write_mixed) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &mix_sh, 3, .bfloat16));
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &xq_sh, 2, .int8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &xs_sh, 2, .float32));
        const tm = @divTrunc(m_rows + bm - 1, bm);
        if (swz_req != 0) {
            const swz_w: c_int = if (nb >= 8) 8 else nb;
            const n_blks = @divTrunc(nb + swz_w - 1, swz_w);
            const total_tgs = n_blks * tm * swz_w;
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, total_tgs * nt, 1, 1));
        } else {
            const gx = nb * nt;
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, gx, tm, 1));
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nt, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HC", hc));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HIDDEN", hidden));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM", bm));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BN", bn));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG", nsg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "UP_V2", @intFromBool(up_v2)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "Q_USE_HTILE", use_htile));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "Q_HT_ROWS", ht_rows));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "Q_OT_ROWS", q_ot_rows));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HC6_SWZ", swz_req));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "UP_FAST", 0));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "MT_UP", 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "UP_EXP2", 0));
        try g_up_mix_quant_prefill_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_hc_mu);

    const ins = [_]mlx.mlx_array{ act_q, act_s, up_q, up_s, h_c, norm_w, inv_rms };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));

    var out: UpMixQuantPrefillOut = .{
        .mixed = .{ .ctx = null },
        .xq = mlx.mlx_array_new(),
        .xs = mlx.mlx_array_new(),
    };
    errdefer out.deinit();
    if (write_mixed) {
        out.mixed = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&out.mixed, ov, 0));
        try mlx.check(mlx.mlx_vector_array_get(&out.xq, ov, 1));
        try mlx.check(mlx.mlx_vector_array_get(&out.xs, ov, 2));
    } else {
        try mlx.check(mlx.mlx_vector_array_get(&out.xq, ov, 0));
        try mlx.check(mlx.mlx_vector_array_get(&out.xs, ov, 1));
    }
    return out;
}

/// Prefill fused NAX `up = act_q @ up_q^T` + `sigmoid(up) * (h_cur * inv_rms * norm_w)` + `mean_hc`
/// + SplitMix64 + FWHT256 + row-block-256 symmetric int8 quantize -> `(mixed, xq, xs)` with explicit `BM` (`16` or `32`).
pub fn hcUpMixQuantPrefillFromHWithBm(
    act_q: mlx.mlx_array,
    act_s: mlx.mlx_array,
    up_q: mlx.mlx_array,
    up_s: mlx.mlx_array,
    h_cur: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    inv_rms: mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    bm_opt: ?c_int,
    st: mlx.mlx_stream,
) !UpMixQuantPrefillOut {
    return hcUpMixQuantPrefillFromHCore(true, act_q, act_s, up_q, up_s, h_cur, norm_w, inv_rms, hc, hidden, m_rows, bm_opt, st);
}

/// Prefill fused NAX `up` + `sigmoid * (h_cur * inv_rms * norm_w)` + `mean_hc`
/// + SplitMix64 + FWHT256 + row-block-256 symmetric int8 quantize -> `(xq, xs)` (skips BF16 `mixed` write).
pub fn hcUpMixQuantOnlyPrefillFromHWithBm(
    act_q: mlx.mlx_array,
    act_s: mlx.mlx_array,
    up_q: mlx.mlx_array,
    up_s: mlx.mlx_array,
    h_cur: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    inv_rms: mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    bm_opt: ?c_int,
    st: mlx.mlx_stream,
) !UpMixQuantOnlyPrefillOut {
    const out = try hcUpMixQuantPrefillFromHCore(false, act_q, act_s, up_q, up_s, h_cur, norm_w, inv_rms, hc, hidden, m_rows, bm_opt, st);
    return .{ .xq = out.xq, .xs = out.xs };
}

/// Prefill fused NAX `up` + `sigmoid * (h_cur * inv_rms * norm_w)` + `mean_hc`
/// + SplitMix64 + FWHT256 + row-block-256 symmetric int8 quantize -> `(xq, xs)` (skips BF16 `mixed` write).
pub fn hcUpMixQuantOnlyPrefillFromH(
    act_q: mlx.mlx_array, // [M, 256] int8
    act_s: mlx.mlx_array, // [M] f32
    up_q: mlx.mlx_array, // [hc * hidden, 256] int8
    up_s: mlx.mlx_array, // [hc * hidden] f32
    h_cur: mlx.mlx_array, // [1, M, hc * hidden] or [B, S, hc * hidden] bf16
    norm_w: mlx.mlx_array, // [hc, hidden] bf16
    inv_rms: mlx.mlx_array, // [M, hc] f32
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    st: mlx.mlx_stream,
) !UpMixQuantOnlyPrefillOut {
    return hcUpMixQuantOnlyPrefillFromHWithBm(act_q, act_s, up_q, up_s, h_cur, norm_w, inv_rms, hc, hidden, m_rows, null, st);
}

/// Prefill fused NAX `up` + `sigmoid * (h_cur * inv_rms * norm_w)` + `mean_hc`
/// + SplitMix64 + FWHT256 + row-block-256 symmetric int8 quantize -> `(mixed, xq, xs)`.
pub fn hcUpMixQuantPrefillFromH(
    act_q: mlx.mlx_array, // [M, 256] int8
    act_s: mlx.mlx_array, // [M] f32
    up_q: mlx.mlx_array, // [hc * hidden, 256] int8
    up_s: mlx.mlx_array, // [hc * hidden] f32
    h_cur: mlx.mlx_array, // [1, M, hc * hidden] or [B, S, hc * hidden] bf16
    norm_w: mlx.mlx_array, // [hc, hidden] bf16
    inv_rms: mlx.mlx_array, // [M, hc] f32
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    st: mlx.mlx_stream,
) !UpMixQuantPrefillOut {
    return hcUpMixQuantPrefillFromHWithBm(act_q, act_s, up_q, up_s, h_cur, norm_w, inv_rms, hc, hidden, m_rows, null, st);
}

pub const NormQuantPrefillOut = struct {
    h_next: mlx.mlx_array, // [1, M, hc * hidden] bf16 or null-ctx
    n4: mlx.mlx_array, // [1, M, hc, hidden] bf16
    xq: mlx.mlx_array, // [M, hc * hidden] int8
    xs: mlx.mlx_array, // [nb_tot, M] f32
    inj: mlx.mlx_array, // [1, M, hc, 1] bf16 or null-ctx

    pub fn deinit(self: *NormQuantPrefillOut) void {
        if (self.h_next.ctx != null) _ = mlx.mlx_array_free(self.h_next);
        if (self.n4.ctx != null) _ = mlx.mlx_array_free(self.n4);
        if (self.xq.ctx != null) _ = mlx.mlx_array_free(self.xq);
        if (self.xs.ctx != null) _ = mlx.mlx_array_free(self.xs);
        if (self.inj.ctx != null) _ = mlx.mlx_array_free(self.inj);
        self.* = .{
            .h_next = .{ .ctx = null },
            .n4 = .{ .ctx = null },
            .xq = .{ .ctx = null },
            .xs = .{ .ctx = null },
            .inj = .{ .ctx = null },
        };
    }
};

fn hcNqV2Enabled() bool {
    if (std.c.getenv("TNX_HC_NQ_V2")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "0")) return false;
        if (std.mem.eql(u8, sp, "1")) return true;
    }
    return true;
}

fn hcNqV3Enabled() bool {
    if (std.c.getenv("TNX_HC_NQ_V3")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "0")) return false;
        if (std.mem.eql(u8, sp, "1")) return true;
    }
    return false;
}

fn hcNqFastEnabled() bool {
    if (std.c.getenv("TNX_HC_NQ_FAST")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "0")) return false;
        if (std.mem.eql(u8, sp, "1")) return true;
    }
    return false;
}

fn normQuantPrefillCfg(m_rows: c_int, hidden: c_int, hc: c_int, with_write: bool) struct { bm_r: c_int, nsg: c_int, mt_steps: c_int, v2: bool, v3: bool } {
    _ = with_write;
    const nq_v2 = hcNqV2Enabled();
    const nq_fast = hcNqFastEnabled();
    const nb_stream = @divExact(hidden, 256);
    var nsg: c_int = 8;
    if (std.c.getenv("TNX_HC_NQ_NSG")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "4")) nsg = 4 else if (std.mem.eql(u8, sp, "8")) nsg = 8;
    }
    const nq_v3 = nq_v2 and (hcNqV3Enabled() or nq_fast) and hc <= 4 and nb_stream <= nsg and m_rows >= 16;
    var bm_r: c_int = if (nq_v3) 1 else if (m_rows >= 2 and hidden <= 4096) 2 else 1;
    var mt_steps: c_int = 1;
    var mt_set = false;
    if (!(nq_fast and nq_v3)) {
        if (std.c.getenv("TNX_HC_NQ_BM")) |raw| {
            const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            if (std.mem.eql(u8, sp, "1")) bm_r = 1 else if (std.mem.eql(u8, sp, "2")) bm_r = 2 else if (std.mem.eql(u8, sp, "4")) bm_r = 4;
        }
    }
    if (std.c.getenv("TNX_HC_NQ_MT")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "1")) {
            mt_steps = 1;
            mt_set = true;
        } else if (std.mem.eql(u8, sp, "2")) {
            mt_steps = 2;
            mt_set = true;
        } else if (std.mem.eql(u8, sp, "4")) {
            mt_steps = 4;
            mt_set = true;
        } else if (std.mem.eql(u8, sp, "8")) {
            mt_steps = 8;
            mt_set = true;
        } else if (std.mem.eql(u8, sp, "16")) {
            mt_steps = 16;
            mt_set = true;
        } else if (std.mem.eql(u8, sp, "32")) {
            mt_steps = 32;
            mt_set = true;
        }
    }
    if (nq_fast and nq_v3) {
        if (std.c.getenv("TNX_HC_NQ_FAST_MT")) |raw| {
            const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            if (std.mem.eql(u8, sp, "1")) {
                mt_steps = 1;
                mt_set = true;
            } else if (std.mem.eql(u8, sp, "2")) {
                mt_steps = 2;
                mt_set = true;
            } else if (std.mem.eql(u8, sp, "4")) {
                mt_steps = 4;
                mt_set = true;
            } else if (std.mem.eql(u8, sp, "8")) {
                mt_steps = 8;
                mt_set = true;
            }
        } else if (!mt_set) {
            mt_steps = if (m_rows >= 64) 4 else 1;
            mt_set = true;
        }
    }
    if (!mt_set) {
        if (nq_v3 and bm_r == 1) {
            mt_steps = if (m_rows >= 2048) 8 else if (m_rows >= 64) 4 else 1;
        } else if (hc * nb_stream <= 64 and bm_r <= 2) {
            if (nq_v2) {
                if (bm_r == 2) {
                    if (sdk.system.gpuCoreCount() >= 40) {
                        mt_steps = if (m_rows >= 4096) 4 else if (m_rows >= 1024) 2 else if (m_rows >= 256) 2 else 1;
                    } else {
                        mt_steps = if (m_rows >= 2048) 8 else if (m_rows >= 256) 4 else 1;
                    }
                } else {
                    mt_steps = if (m_rows >= 2048) 8 else 1;
                }
            } else {
                mt_steps = if (m_rows >= 8192) 8 else if (m_rows >= 2048) 4 else 1;
            }
        } else if (hc * nb_stream <= 64 and bm_r == 4 and m_rows >= 2048) {
            mt_steps = 4;
        }
    } else if (hc * nb_stream > 64 or bm_r * mt_steps > 32 or (!nq_v3 and mt_steps > 1 and @rem(mt_steps * bm_r, 4) != 0)) {
        mt_steps = 1;
    }
    const use_v3 = nq_v3 and bm_r == 1;
    return .{ .bm_r = bm_r, .nsg = nsg, .mt_steps = mt_steps, .v2 = nq_v2, .v3 = use_v3 };
}

fn launchNormQuantPrefill(
    comptime drop_n4: bool,
    h_in: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    inj_w: ?mlx.mlx_array,
    prev_out: ?mlx.mlx_array,
    prev_inj: ?mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    eps: f32,
    st: mlx.mlx_stream,
) !(if (drop_n4) NormQuantPrefillNoN4Out else NormQuantPrefillOut) {
    const with_write = prev_out != null and prev_inj != null;
    const with_inj = inj_w != null;
    if (m_rows < 1 or hc < 1 or hc > 16 or hidden < 256 or hidden > 16384 or @rem(hidden, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    const kern = if (drop_n4) try getNormQuantPrefillNoN4Kernel(with_write) else try getNormQuantPrefillKernel(with_write);
    const eps_bits: u32 = @bitCast(eps);
    const nq_cfg = normQuantPrefillCfg(m_rows, hidden, hc, with_write);
    const bm_r = nq_cfg.bm_r;
    const nsg = nq_cfg.nsg;
    const mt_steps = nq_cfg.mt_steps;
    const nq_v2 = nq_cfg.v2;
    const nq_v3 = nq_cfg.v3;
    const nq_hiw = blk_hiw: {
        if (std.c.getenv("TNX_HC_NQ_HIW")) |raw| {
            const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            if (std.mem.eql(u8, sp, "0")) break :blk_hiw false;
            if (std.mem.eql(u8, sp, "1")) break :blk_hiw true;
        }
        break :blk_hiw true;
    };
    const key = NormQuantPrefillCfgKey{ .hc = hc, .hidden = hidden, .m_rows = m_rows, .eps_bits = eps_bits, .with_write = with_write, .with_inj = with_inj, .bm_r = bm_r, .nsg = nsg, .mt_steps = mt_steps, .v2 = nq_v2, .v3 = nq_v3, .hiw = nq_hiw };

    const k_w = hc * hidden;
    const nb_tot = @divExact(k_w, 256);
    const cfg_map = if (drop_n4) &g_norm_quant_prefill_non4_cfgs else &g_norm_quant_prefill_cfgs;

    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    const cfg = cfg_map.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_hc_mu);
        }
        const h_sh = [_]c_int{ 1, m_rows, k_w };
        const n4_sh = [_]c_int{ 1, m_rows, hc, hidden };
        const inv_rms_sh = [_]c_int{ m_rows, hc };
        const xq_sh = [_]c_int{ m_rows, k_w };
        const xs_sh = [_]c_int{ nb_tot, m_rows };
        const inj_sh = [_]c_int{ 1, m_rows, hc, 1 };
        if (with_write) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &h_sh, 3, .bfloat16));
        if (drop_n4) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &inv_rms_sh, 2, .float32));
        } else {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &n4_sh, 4, .bfloat16));
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &xq_sh, 2, .int8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &xs_sh, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &inj_sh, 4, .bfloat16));

        const nt: c_int = nsg * 32;
        const gy: c_int = @divTrunc(m_rows + bm_r * mt_steps - 1, bm_r * mt_steps);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, nt, gy, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nt, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HC", hc));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HIDDEN", hidden));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM_R", bm_r));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG", nsg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "EPS_BITS", @bitCast(eps_bits)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "WITH_INJ", @intFromBool(with_inj)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NQ_MT", mt_steps));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NQ_V2", @intFromBool(nq_v2)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NQ_V3", @intFromBool(nq_v3)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NQ_HIW", @intFromBool(nq_hiw)));
        try cfg_map.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_hc_mu);

    var h_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h_c);
    try mlx.check(mlx.mlx_contiguous(&h_c, h_in, false, st));
    var h_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h_2d);
    try mlx.check(mlx.mlx_reshape(&h_2d, h_c, &.{ m_rows, k_w }, 2, st));

    const inj_in = inj_w orelse norm_w;
    const w_ins = [_]mlx.mlx_array{ h_2d, norm_w, inj_in, prev_out orelse h_2d, prev_inj orelse norm_w };
    const ins: []const mlx.mlx_array = if (with_write) &w_ins else w_ins[0..3];
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));

    const OutT = if (drop_n4) NormQuantPrefillNoN4Out else NormQuantPrefillOut;
    var out: OutT = if (drop_n4) .{
        .h_next = .{ .ctx = null },
        .inv_rms = mlx.mlx_array_new(),
        .xq = mlx.mlx_array_new(),
        .xs = mlx.mlx_array_new(),
        .inj = .{ .ctx = null },
    } else .{
        .h_next = .{ .ctx = null },
        .n4 = mlx.mlx_array_new(),
        .xq = mlx.mlx_array_new(),
        .xs = mlx.mlx_array_new(),
        .inj = .{ .ctx = null },
    };
    errdefer out.deinit();
    var idx_off: usize = 0;
    if (with_write) {
        out.h_next = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&out.h_next, ov, idx_off));
        idx_off += 1;
    }
    if (drop_n4) {
        try mlx.check(mlx.mlx_vector_array_get(&out.inv_rms, ov, idx_off));
    } else {
        try mlx.check(mlx.mlx_vector_array_get(&out.n4, ov, idx_off));
    }
    try mlx.check(mlx.mlx_vector_array_get(&out.xq, ov, idx_off + 1));
    try mlx.check(mlx.mlx_vector_array_get(&out.xs, ov, idx_off + 2));
    var inj_raw = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&inj_raw, ov, idx_off + 3));
    if (with_inj) {
        out.inj = inj_raw;
    } else {
        _ = mlx.mlx_array_free(inj_raw);
    }
    return out;
}

/// Prefill fused optional deferred `hcWrite` + per-stream RMSNorm * `norm_w` -> `n4 [1, M, hc, hidden]` bf16
/// + H256 FWHT + INT8 B256F quantize -> `(xq [M, k_w] int8, xs [k_w/256, M] f32)`
/// + optional fused `inj = 2 * sigmoid(n4 @ inj_w)` -> `[1, M, hc, 1]` bf16.
pub fn hcNormQuantPrefill(
    h_in: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    inj_w: ?mlx.mlx_array,
    prev_out: ?mlx.mlx_array,
    prev_inj: ?mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    eps: f32,
    st: mlx.mlx_stream,
) !NormQuantPrefillOut {
    return launchNormQuantPrefill(false, h_in, norm_w, inj_w, prev_out, prev_inj, hc, hidden, m_rows, eps, st);
}

pub const NormQuantPrefillNoN4Out = struct {
    h_next: mlx.mlx_array, // [1, M, hc * hidden] bf16 or null-ctx
    inv_rms: mlx.mlx_array, // [M, hc] f32
    xq: mlx.mlx_array, // [M, hc * hidden] int8
    xs: mlx.mlx_array, // [nb_tot, M] f32
    inj: mlx.mlx_array, // [1, M, hc, 1] bf16 or null-ctx

    pub fn deinit(self: *NormQuantPrefillNoN4Out) void {
        if (self.h_next.ctx != null) _ = mlx.mlx_array_free(self.h_next);
        if (self.inv_rms.ctx != null) _ = mlx.mlx_array_free(self.inv_rms);
        if (self.xq.ctx != null) _ = mlx.mlx_array_free(self.xq);
        if (self.xs.ctx != null) _ = mlx.mlx_array_free(self.xs);
        if (self.inj.ctx != null) _ = mlx.mlx_array_free(self.inj);
        self.* = .{
            .h_next = .{ .ctx = null },
            .inv_rms = .{ .ctx = null },
            .xq = .{ .ctx = null },
            .xs = .{ .ctx = null },
            .inj = .{ .ctx = null },
        };
    }
};

/// Prefill fused optional deferred `hcWrite` + per-stream RMSNorm `inv_rms [M, hc] f32` (skips `n4`)
/// + H256 FWHT + INT8 B256F quantize -> `(xq [M, k_w] int8, xs [k_w/256, M] f32)`
/// + optional fused `inj = 2 * sigmoid(n4 @ inj_w)` -> `[1, M, hc, 1]` bf16.
pub fn hcNormQuantPrefillNoN4(
    h_in: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    inj_w: ?mlx.mlx_array,
    prev_out: ?mlx.mlx_array,
    prev_inj: ?mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    eps: f32,
    st: mlx.mlx_stream,
) !NormQuantPrefillNoN4Out {
    return launchNormQuantPrefill(true, h_in, norm_w, inj_w, prev_out, prev_inj, hc, hidden, m_rows, eps, st);
}

pub const SiluQuantRfOut = struct {
    act_q: mlx.mlx_array, // [M, 256] int8
    act_s: mlx.mlx_array, // [M] f32

    pub fn deinit(self: *SiluQuantRfOut) void {
        if (self.act_q.ctx != null) _ = mlx.mlx_array_free(self.act_q);
        if (self.act_s.ctx != null) _ = mlx.mlx_array_free(self.act_s);
        self.* = .{
            .act_q = .{ .ctx = null },
            .act_s = .{ .ctx = null },
        };
    }
};

/// Fused `SiLU(down_out [M, 256] bf16)` + `H=256` FWHT + INT8-RF quantize -> `(act_q [M, 256] int8, act_s [M] f32)`.
pub fn hcSiluQuantRf(
    down_out: mlx.mlx_array,
    m_rows: c_int,
    st: mlx.mlx_stream,
) !SiluQuantRfOut {
    if (m_rows < 1) return error.TurboNaxBadShape;
    const kern = try getSiluQuantRfKernel();
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);

    const q_sh = [_]c_int{ m_rows, 256 };
    const s_sh = [_]c_int{m_rows};
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &q_sh, 2, .int8));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &s_sh, 1, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @divTrunc(m_rows + 3, 4) * 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));

    const ins = [_]mlx.mlx_array{down_out};
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));

    var out: SiluQuantRfOut = .{
        .act_q = mlx.mlx_array_new(),
        .act_s = mlx.mlx_array_new(),
    };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.act_q, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.act_s, ov, 1));
    return out;
}

fn hcDownV2Enabled() bool {
    if (std.c.getenv("TNX_HC_DOWN_V2")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "0")) return false;
        if (std.mem.eql(u8, sp, "1")) return true;
    }
    return true;
}

fn hcDownDbEnabled() bool {
    if (std.c.getenv("TNX_HC_DOWN_DB")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "0")) return false;
        if (std.mem.eql(u8, sp, "1")) return true;
    }
    return false;
}

fn hcDownFastEnabled() bool {
    if (std.c.getenv("TNX_HC_DOWN_FAST")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "0")) return false;
        if (std.mem.eql(u8, sp, "1")) return true;
    }
    return false;
}

fn hcDownSplitK(nb: c_int, m_rows: c_int, down_fast: bool) c_int {
    if (down_fast) {
        if (std.c.getenv("TNX_HC_DOWN_FAST_SPLIT")) |raw| {
            const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            if (std.mem.eql(u8, sp, "1")) return 1;
            if (nb >= 4 and std.mem.eql(u8, sp, "2")) return 2;
            if (nb >= 6 and std.mem.eql(u8, sp, "3")) return 3;
            if (nb >= 8 and std.mem.eql(u8, sp, "4")) return 4;
            if (nb >= 10 and std.mem.eql(u8, sp, "5")) return 5;
        }
        if (m_rows >= 2048 and nb >= 8) return 4;
        if (m_rows >= 512 and nb >= 4) return 2;
        return 1;
    }
    if (std.c.getenv("TNX_HC_DOWN_SPLIT")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "1")) return 1;
        if (nb >= 4 and std.mem.eql(u8, sp, "2")) return 2;
        if (nb >= 6 and std.mem.eql(u8, sp, "3")) return 3;
        if (nb >= 8 and std.mem.eql(u8, sp, "4")) return 4;
        if (nb >= 10 and std.mem.eql(u8, sp, "5")) return 5;
    }
    return 1;
}

/// Prefill fused NAX `down` (`xq [M, K] i8`, `xs [K/256, M] f32` @ `down_q [256, K] i8`, `down_s [K/256, 256] f32`)
/// + `SiLU` + `splitmix64` + `H=256` FWHT + `INT8-RF` quantize -> `(act_q [M, 256] int8, act_s [M] f32)` with explicit `BM` (`32`, `64`, or `128`).
pub fn hcDownSiluQuantRfPrefillWithBm(
    xq: mlx.mlx_array,
    xs: mlx.mlx_array,
    down_q: mlx.mlx_array,
    down_s: mlx.mlx_array,
    k_tot: c_int,
    m_rows: c_int,
    bm_opt: ?c_int,
    st: mlx.mlx_stream,
) !SiluQuantRfOut {
    if (m_rows < 1 or k_tot < 256 or @rem(k_tot, 256) != 0) return error.TurboNaxBadShape;
    const nb = @divExact(k_tot, 256);
    const xq_sh = mlx.getShape(xq);
    const xs_sh = mlx.getShape(xs);
    const dq_sh = mlx.getShape(down_q);
    const ds_sh = mlx.getShape(down_s);
    if (xq_sh.len != 2 or xq_sh[0] != m_rows or xq_sh[1] != k_tot or mlx.mlx_array_dtype(xq) != .int8) return error.TurboNaxBadShape;
    if (xs_sh.len != 2 or xs_sh[0] != nb or xs_sh[1] != m_rows or mlx.mlx_array_dtype(xs) != .float32) return error.TurboNaxBadShape;
    if (dq_sh.len != 2 or dq_sh[0] != 256 or dq_sh[1] != k_tot or mlx.mlx_array_dtype(down_q) != .int8) return error.TurboNaxBadShape;
    if (ds_sh.len != 2 or ds_sh[0] != nb or ds_sh[1] != 256 or mlx.mlx_array_dtype(down_s) != .float32) return error.TurboNaxBadShape;

    const down_v2 = hcDownV2Enabled();
    const down_fast = down_v2 and hcDownFastEnabled();
    const down_db = down_v2 and hcDownDbEnabled();
    const bm: c_int = if (bm_opt) |b| b else blk_bm: {
        if (down_fast) {
            if (std.c.getenv("TNX_HC_DOWN_FAST_BM")) |raw| {
                const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                if (std.mem.eql(u8, sp, "32")) break :blk_bm 32;
                if (std.mem.eql(u8, sp, "64")) break :blk_bm 64;
                if (std.mem.eql(u8, sp, "128")) break :blk_bm 128;
            }
            break :blk_bm 32;
        }
        if (std.c.getenv("TNX_HC_DOWN_BM")) |raw| {
            const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            if (std.mem.eql(u8, sp, "32")) break :blk_bm 32;
            if (std.mem.eql(u8, sp, "64")) break :blk_bm 64;
            if (down_v2 and std.mem.eql(u8, sp, "128")) break :blk_bm 128;
        }
        break :blk_bm if (sdk.system.gpuCoreCount() >= 40) (if (m_rows >= 4096) 64 else 32) else (if (m_rows > 8192) 64 else 32);
    };
    if (bm != 32 and bm != 64 and !(down_v2 and bm == 128)) return error.TurboNaxBadShape;
    const nsg: c_int = blk_nsg: {
        if (!down_v2) break :blk_nsg 8;
        if (bm == 128) break :blk_nsg 16;
        if (down_fast) {
            if (std.c.getenv("TNX_HC_DOWN_FAST_NSG")) |raw| {
                const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                if (bm == 32 and std.mem.eql(u8, sp, "4")) break :blk_nsg 4;
                if (bm == 64 and std.mem.eql(u8, sp, "16")) break :blk_nsg 16;
                if (std.mem.eql(u8, sp, "8")) break :blk_nsg 8;
            }
            break :blk_nsg 8;
        }
        if (std.c.getenv("TNX_HC_DOWN_NSG")) |raw| {
            const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            if (bm == 32 and std.mem.eql(u8, sp, "4")) break :blk_nsg 4;
            if (bm == 64 and std.mem.eql(u8, sp, "16")) break :blk_nsg 16;
            if (std.mem.eql(u8, sp, "8")) break :blk_nsg 8;
        }
        break :blk_nsg if (bm == 64) 16 else 8;
    };
    const split_k = if (down_v2) hcDownSplitK(nb, m_rows, down_fast) else 1;
    if (split_k > 1) {
        const kern = try getDownSiluQuantRfPrefillSplitKernel();
        const key = DownSiluQuantRfPrefillCfgKey{ .k_tot = k_tot, .m_rows = m_rows, .bm = bm, .nsg = nsg, .v2 = down_v2, .db = down_db, .split_k = split_k };
        _ = std.c.pthread_mutex_lock(&g_hc_mu);
        const cfg = g_down_silu_quant_rf_prefill_split_cfgs.get(key) orelse blk_cfg: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(c);
                _ = std.c.pthread_mutex_unlock(&g_hc_mu);
            }
            const p_sh = [_]c_int{ split_k, m_rows, 256 };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &p_sh, 3, .float32));
            const nt: c_int = nsg * 32;
            const gy = @divTrunc(m_rows + bm - 1, bm);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, nt, gy, split_k));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nt, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k_tot));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM", bm));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG", nsg));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "DOWN_V2", @intFromBool(down_v2)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "DOWN_DB", @intFromBool(down_db)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "SPLIT_K", split_k));
            try g_down_silu_quant_rf_prefill_split_cfgs.put(std.heap.c_allocator, key, c);
            break :blk_cfg c;
        };
        _ = std.c.pthread_mutex_unlock(&g_hc_mu);

        const ins = [_]mlx.mlx_array{ xq, xs, down_q, down_s };
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));
        var down_part = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&down_part, ov, 0));
        defer _ = mlx.mlx_array_free(down_part);

        const rkern = try getSiluQuantRfPartKernel(false);
        const rkey = SiluQuantRfPartCfgKey{ .m_rows = m_rows, .part_f16 = false };
        _ = std.c.pthread_mutex_lock(&g_hc_mu);
        const rcfg = g_silu_quant_rf_part_cfgs.get(rkey) orelse blk_rcfg: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(c);
                _ = std.c.pthread_mutex_unlock(&g_hc_mu);
            }
            const q_sh = [_]c_int{ m_rows, 256 };
            const s_sh = [_]c_int{m_rows};
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &q_sh, 2, .int8));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &s_sh, 1, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divTrunc(m_rows + 3, 4) * 128, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
            try g_silu_quant_rf_part_cfgs.put(std.heap.c_allocator, rkey, c);
            break :blk_rcfg c;
        };
        _ = std.c.pthread_mutex_unlock(&g_hc_mu);
        const rins = [_]mlx.mlx_array{down_part};
        const riv = mlx.mlx_vector_array_new_data(&rins, rins.len);
        defer _ = mlx.mlx_vector_array_free(riv);
        var rov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(rov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&rov, rkern, riv, rcfg, st));

        var out: SiluQuantRfOut = .{
            .act_q = mlx.mlx_array_new(),
            .act_s = mlx.mlx_array_new(),
        };
        errdefer out.deinit();
        try mlx.check(mlx.mlx_vector_array_get(&out.act_q, rov, 0));
        try mlx.check(mlx.mlx_vector_array_get(&out.act_s, rov, 1));
        return out;
    }

    const kern = try getDownSiluQuantRfPrefillKernel();
    const key = DownSiluQuantRfPrefillCfgKey{ .k_tot = k_tot, .m_rows = m_rows, .bm = bm, .nsg = nsg, .v2 = down_v2, .db = down_db, .split_k = 1 };
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    const cfg = g_down_silu_quant_rf_prefill_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_hc_mu);
        }
        const q_sh = [_]c_int{ m_rows, 256 };
        const s_sh = [_]c_int{m_rows};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &q_sh, 2, .int8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &s_sh, 1, .float32));
        const nt: c_int = nsg * 32;
        const gy = @divTrunc(m_rows + bm - 1, bm);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, nt, gy, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nt, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k_tot));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM", bm));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG", nsg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "DOWN_V2", @intFromBool(down_v2)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "DOWN_DB", @intFromBool(down_db)));
        try g_down_silu_quant_rf_prefill_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_hc_mu);

    const ins = [_]mlx.mlx_array{ xq, xs, down_q, down_s };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));

    var out: SiluQuantRfOut = .{
        .act_q = mlx.mlx_array_new(),
        .act_s = mlx.mlx_array_new(),
    };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.act_q, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.act_s, ov, 1));
    return out;
}

/// Prefill fused NAX `down` (`xq [M, K] i8`, `xs [K/256, M] f32` @ `down_q [256, K] i8`, `down_s [K/256, 256] f32`)
/// + `SiLU` + `splitmix64` + `H=256` FWHT + `INT8-RF` quantize -> `(act_q [M, 256] int8, act_s [M] f32)`.
pub fn hcDownSiluQuantRfPrefill(
    xq: mlx.mlx_array,
    xs: mlx.mlx_array,
    down_q: mlx.mlx_array,
    down_s: mlx.mlx_array,
    k_tot: c_int,
    m_rows: c_int,
    st: mlx.mlx_stream,
) !SiluQuantRfOut {
    return hcDownSiluQuantRfPrefillWithBm(xq, xs, down_q, down_s, k_tot, m_rows, null, st);
}

pub const NormWriteDownSiluQuantRfPrefillOut = struct {
    h_next: mlx.mlx_array, // [1, M, hc * hidden] bf16 or null-ctx
    inv_rms: mlx.mlx_array, // [M, hc] f32
    act_q: mlx.mlx_array, // [M, 256] int8
    act_s: mlx.mlx_array, // [M] f32
    inj: mlx.mlx_array, // [1, M, hc, 1] bf16 or null-ctx

    pub fn deinit(self: *NormWriteDownSiluQuantRfPrefillOut) void {
        if (self.h_next.ctx != null) _ = mlx.mlx_array_free(self.h_next);
        if (self.inv_rms.ctx != null) _ = mlx.mlx_array_free(self.inv_rms);
        if (self.act_q.ctx != null) _ = mlx.mlx_array_free(self.act_q);
        if (self.act_s.ctx != null) _ = mlx.mlx_array_free(self.act_s);
        if (self.inj.ctx != null) _ = mlx.mlx_array_free(self.inj);
        self.* = .{
            .h_next = .{ .ctx = null },
            .inv_rms = .{ .ctx = null },
            .act_q = .{ .ctx = null },
            .act_s = .{ .ctx = null },
            .inj = .{ .ctx = null },
        };
    }
};

pub fn hcMegaFastEnabled() bool {
    if (std.c.getenv("TNX_HC_MEGA_FAST")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "0")) return false;
        if (std.mem.eql(u8, sp, "1")) return true;
    }
    return false;
}

fn megaRegHEnabled() bool {
    if (std.c.getenv("TNX_HC_MEGA_REGH")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "0")) return false;
        if (std.mem.eql(u8, sp, "1")) return true;
    }
    return false;
}

pub fn hcMega1PassEnabled() bool {
    if (std.c.getenv("TNX_HC_MEGA_1PASS")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "0")) return false;
        if (std.mem.eql(u8, sp, "1")) return true;
    }
    return false;
}

fn hcMegaPartF16Enabled() bool {
    if (std.c.getenv("TNX_HC_MEGA_PART_F16")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "0")) return false;
        if (std.mem.eql(u8, sp, "1")) return true;
    }
    return false;
}

pub fn hcMegaDb2Enabled() bool {
    if (std.c.getenv("TNX_HC_MEGA_DB2")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "0")) return false;
        if (std.mem.eql(u8, sp, "1")) return true;
    }
    return false;
}

pub fn hcMegaSplitK(hc: c_int, m_rows: c_int, mega_fast: bool) c_int {
    if (!mega_fast) return 1;
    if (std.c.getenv("TNX_HC_MEGA_SPLIT_K") orelse std.c.getenv("TNX_HC_MEGA_SPLIT")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "1")) return 1;
        if (hc >= 2 and @rem(hc, 2) == 0 and std.mem.eql(u8, sp, "2")) return 2;
        if (hc == 4 and std.mem.eql(u8, sp, "4")) return 4;
    }
    if (hc == 4 and m_rows >= 64) return 4;
    if (hc >= 2 and @rem(hc, 2) == 0 and m_rows >= 64) return 2;
    return 1;
}

/// Prefill mega-fused `HC_MODE=15`: optional deferred `hcWrite` + per-stream RMSNorm (`inv_rms [M, hc] f32`)
/// + `norm_w` + H256 FWHT + INT8 quant in SMEM + NAX `down` (`down_q [256, K] i8`, `down_s [K/256, 256] f32`)
/// + `SiLU` + `splitmix64` + `H=256` FWHT + `INT8-RF` quant -> `(act_q [M, 256] i8, act_s [M] f32)`
/// + optional `inj = 2 * sigmoid(n4 @ inj_w)` -> `[1, M, hc, 1] bf16`.
pub fn hcNormWriteDownSiluQuantRfPrefillWithOpts(
    h_in: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    down_q: mlx.mlx_array,
    down_s: mlx.mlx_array,
    inj_w: ?mlx.mlx_array,
    prev_out: ?mlx.mlx_array,
    prev_inj: ?mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    eps: f32,
    bm_opt: ?c_int,
    nsg_opt: ?c_int,
    split_k_opt: ?c_int,
    mega_fast_opt: ?bool,
    st: mlx.mlx_stream,
) !NormWriteDownSiluQuantRfPrefillOut {
    return hcNormWriteDownSiluQuantRfPrefillFull(
        h_in,
        norm_w,
        down_q,
        down_s,
        inj_w,
        prev_out,
        prev_inj,
        hc,
        hidden,
        m_rows,
        eps,
        bm_opt,
        nsg_opt,
        split_k_opt,
        mega_fast_opt,
        null,
        null,
        null,
        null,
        st,
    );
}

fn hcNormWriteDownSiluQuantRfPrefillImpl(
    h_in: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    down_q: mlx.mlx_array,
    down_s: mlx.mlx_array,
    inj_w: ?mlx.mlx_array,
    prev_out: ?mlx.mlx_array,
    prev_inj: ?mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    eps: f32,
    bm_opt: ?c_int,
    nsg_opt: ?c_int,
    split_k_opt: ?c_int,
    mega_fast_opt: ?bool,
    mega_regh_opt: ?bool,
    st: mlx.mlx_stream,
) !NormWriteDownSiluQuantRfPrefillOut {
    return hcNormWriteDownSiluQuantRfPrefillFull(
        h_in,
        norm_w,
        down_q,
        down_s,
        inj_w,
        prev_out,
        prev_inj,
        hc,
        hidden,
        m_rows,
        eps,
        bm_opt,
        nsg_opt,
        split_k_opt,
        mega_fast_opt,
        mega_regh_opt,
        null,
        null,
        null,
        st,
    );
}

fn resolveHc15TileCfg(
    hc: c_int,
    m_rows: c_int,
    with_write: bool,
    with_inj: bool,
    split_k: c_int,
    mega_fast: bool,
    mega_regh: bool,
    mega_1pass: bool,
    mega_db2: bool,
    bm_opt: ?c_int,
    nsg_opt: ?c_int,
) !struct { bm: c_int, nsg: c_int } {
    const bm: c_int = if (bm_opt) |b| b else blk_bm: {
        if (mega_fast) {
            if (std.c.getenv("TNX_HC_MEGA_FAST_BM")) |raw| {
                const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                if (std.mem.eql(u8, sp, "16")) break :blk_bm 16;
                if (std.mem.eql(u8, sp, "32")) break :blk_bm 32;
                if (mega_1pass and split_k > 1 and split_k == hc and std.mem.eql(u8, sp, "64")) break :blk_bm 64;
            }
        }
        if (std.c.getenv("TNX_HC_MEGA_BM")) |raw| {
            const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            if (std.mem.eql(u8, sp, "16")) break :blk_bm 16;
            if (std.mem.eql(u8, sp, "32")) break :blk_bm 32;
            if (mega_1pass and split_k > 1 and split_k == hc and std.mem.eql(u8, sp, "64")) break :blk_bm 64;
        }
        break :blk_bm if (mega_fast) 16 else (if (m_rows < 256) 16 else 32);
    };
    const nsg: c_int = if (nsg_opt) |n| n else blk_nsg: {
        if (bm == 64) break :blk_nsg 16;
        if (mega_fast) {
            if (std.c.getenv("TNX_HC_MEGA_FAST_NSG")) |raw| {
                const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                if (std.mem.eql(u8, sp, "4")) break :blk_nsg 4;
                if (std.mem.eql(u8, sp, "8")) break :blk_nsg 8;
                if (bm == 16 and std.mem.eql(u8, sp, "16")) break :blk_nsg 16;
            }
        }
        if (std.c.getenv("TNX_HC_MEGA_NSG")) |raw| {
            const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            if (std.mem.eql(u8, sp, "4")) break :blk_nsg 4;
            if (std.mem.eql(u8, sp, "8")) break :blk_nsg 8;
            if (bm == 16 and std.mem.eql(u8, sp, "16")) break :blk_nsg 16;
        }
        break :blk_nsg if (mega_fast) 8 else (if (bm == 16) 4 else 8);
    };
    if ((bm != 16 and bm != 32 and !(bm == 64 and mega_1pass and split_k > 1 and split_k == hc)) or
        (nsg != 4 and nsg != 8 and !((bm == 16 or bm == 64) and nsg == 16)) or
        (bm == 64 and nsg != 16) or
        @rem(bm, nsg) != 0 or @divExact(bm, nsg) > 4)
    {
        return error.TurboNaxBadShape;
    }
    // Verify exact TG shared-memory byte budget matches HC_MODE == 15 in hc.metal (<= 16384 B, or <= 20480 B for BM=64 or BM=32 with mega_db2).
    const s_per_sk: c_int = if (split_k > 1) @divExact(hc, split_k) else hc;
    const xq_pad: c_int = if (bm == 64) 0 else 16;
    const xq_stride: c_int = 256 + xq_pad;
    const xq_bytes: c_int = bm * xq_stride;
    const ir_floats: c_int = if (mega_1pass) bm else if (with_write and !mega_regh) (bm * s_per_sk) else 0;
    const inj_floats: c_int = if (with_inj and (!mega_fast or s_per_sk > 1)) (bm * hc) else 0;
    const single_buf: c_int = xq_bytes + (bm + 256) * 4;
    const db_max_bytes: c_int = if (mega_db2 and bm == 32) 20480 else 16384;
    const db_nbuf: c_int = if ((bm == 16 or (mega_db2 and bm == 32)) and (2 * single_buf + (ir_floats + inj_floats) * 4) <= db_max_bytes) 2 else 1;
    const comp_bytes: c_int = db_nbuf * single_buf + (ir_floats + inj_floats) * 4;
    const ot_rows: c_int = if (nsg == 16) 8 else if (mega_fast and bm == 16 and nsg == 4) 8 else nsg;
    const ot_bytes: c_int = if (split_k > 1) 0 else ot_rows * 260 * 4;
    const smem_limit: c_int = if (bm == 64 or (mega_db2 and bm == 32)) 20480 else 16384;
    if (@max(comp_bytes, ot_bytes) > smem_limit) return error.TurboNaxBadShape;
    return .{ .bm = bm, .nsg = nsg };
}

fn reduceHc15SplitPart(
    ov: mlx.mlx_vector_array,
    idx_off: usize,
    hc: c_int,
    m_rows: c_int,
    with_inj: bool,
    part_f16: bool,
    out: *NormWriteDownSiluQuantRfPrefillOut,
    st: mlx.mlx_stream,
) !void {
    var down_part = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&down_part, ov, idx_off + 1));
    defer _ = mlx.mlx_array_free(down_part);

    if (with_inj) {
        var inj_part = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&inj_part, ov, idx_off + 2));
        defer _ = mlx.mlx_array_free(inj_part);

        const rkern = try getSiluQuantRfPartInjKernel(part_f16);
        const rkey = SiluQuantRfPartInjCfgKey{ .m_rows = m_rows, .hc = hc, .part_f16 = part_f16 };
        _ = std.c.pthread_mutex_lock(&g_hc_mu);
        const rcfg = g_silu_quant_rf_part_inj_cfgs.get(rkey) orelse blk_ricfg: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(c);
                _ = std.c.pthread_mutex_unlock(&g_hc_mu);
            }
            const q_sh = [_]c_int{ m_rows, 256 };
            const s_sh = [_]c_int{m_rows};
            const inj_sh = [_]c_int{ 1, m_rows, hc, 1 };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &q_sh, 2, .int8));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &s_sh, 1, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &inj_sh, 4, .bfloat16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divTrunc(m_rows + 3, 4) * 128, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
            try g_silu_quant_rf_part_inj_cfgs.put(std.heap.c_allocator, rkey, c);
            break :blk_ricfg c;
        };
        _ = std.c.pthread_mutex_unlock(&g_hc_mu);

        const rins = [_]mlx.mlx_array{ down_part, inj_part };
        const riv = mlx.mlx_vector_array_new_data(&rins, rins.len);
        defer _ = mlx.mlx_vector_array_free(riv);
        var rov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(rov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&rov, rkern, riv, rcfg, st));
        out.act_q = mlx.mlx_array_new();
        out.act_s = mlx.mlx_array_new();
        out.inj = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&out.act_q, rov, 0));
        try mlx.check(mlx.mlx_vector_array_get(&out.act_s, rov, 1));
        try mlx.check(mlx.mlx_vector_array_get(&out.inj, rov, 2));
    } else {
        const rkern = try getSiluQuantRfPartKernel(part_f16);
        const rkey = SiluQuantRfPartCfgKey{ .m_rows = m_rows, .part_f16 = part_f16 };
        _ = std.c.pthread_mutex_lock(&g_hc_mu);
        const rcfg = g_silu_quant_rf_part_cfgs.get(rkey) orelse blk_rcfg: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(c);
                _ = std.c.pthread_mutex_unlock(&g_hc_mu);
            }
            const q_sh = [_]c_int{ m_rows, 256 };
            const s_sh = [_]c_int{m_rows};
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &q_sh, 2, .int8));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &s_sh, 1, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divTrunc(m_rows + 3, 4) * 128, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
            try g_silu_quant_rf_part_cfgs.put(std.heap.c_allocator, rkey, c);
            break :blk_rcfg c;
        };
        _ = std.c.pthread_mutex_unlock(&g_hc_mu);

        const rins = [_]mlx.mlx_array{down_part};
        const riv = mlx.mlx_vector_array_new_data(&rins, rins.len);
        defer _ = mlx.mlx_vector_array_free(riv);
        var rov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(rov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&rov, rkern, riv, rcfg, st));
        out.act_q = mlx.mlx_array_new();
        out.act_s = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&out.act_q, rov, 0));
        try mlx.check(mlx.mlx_vector_array_get(&out.act_s, rov, 1));
    }
}

/// Fused MoE Stage-2 add (`prev_routed_f32 + prev_shared_bf16 * sigmoid(prev_sg)`) + deferred `hcWrite`
/// + `HC_MODE=15` (`MEGA_FAST=1`, `MEGA_1PASS=1`, `SPLIT_K_PART=1`) prefill norm/down/SiLU/quant.
pub fn hcNormWriteDownSiluQuantRfPrefillMoeFused(
    h_in: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    down_q: mlx.mlx_array,
    down_s: mlx.mlx_array,
    inj_w_opt: ?mlx.mlx_array,
    prev_routed_f32: mlx.mlx_array,
    prev_shared_bf16: mlx.mlx_array,
    prev_sg: mlx.mlx_array,
    prev_inj: mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    eps: f32,
    st: mlx.mlx_stream,
) !NormWriteDownSiluQuantRfPrefillOut {
    if (!hcMegaFastEnabled() or !hcMega1PassEnabled()) return error.TurboNaxBadShape;
    if (m_rows < 1 or hc < 1 or hc > 8 or hidden < 256 or hidden > 16384 or @rem(hidden, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    const k_w = hc * hidden;
    const nb = @divExact(k_w, 256);
    const dq_sh = mlx.getShape(down_q);
    const ds_sh = mlx.getShape(down_s);
    if (dq_sh.len != 2 or dq_sh[0] != 256 or dq_sh[1] != k_w or mlx.mlx_array_dtype(down_q) != .int8) return error.TurboNaxBadShape;
    if (ds_sh.len != 2 or ds_sh[0] != nb or ds_sh[1] != 256 or mlx.mlx_array_dtype(down_s) != .float32) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(h_in) != .bfloat16 or mlx.mlx_array_dtype(norm_w) != .bfloat16) return error.TurboNaxBadShape;
    const with_inj = inj_w_opt != null;
    if (with_inj) {
        if (mlx.mlx_array_dtype(inj_w_opt.?) != .bfloat16) return error.TurboNaxBadShape;
    }

    const pr_sh = mlx.getShape(prev_routed_f32);
    const ps_sh = mlx.getShape(prev_shared_bf16);
    const sg_sh = mlx.getShape(prev_sg);
    const pi_sh = mlx.getShape(prev_inj);
    const sg_dt = mlx.mlx_array_dtype(prev_sg);
    if (pr_sh.len != 2 or pr_sh[0] != m_rows or pr_sh[1] != hidden or mlx.mlx_array_dtype(prev_routed_f32) != .float32) return error.TurboNaxBadShape;
    if (ps_sh.len != 2 or ps_sh[0] != m_rows or ps_sh[1] != hidden or mlx.mlx_array_dtype(prev_shared_bf16) != .bfloat16) return error.TurboNaxBadShape;
    if (sg_dt != .float32 and sg_dt != .bfloat16 and sg_dt != .float16) return error.TurboNaxBadShape;
    if (!((sg_sh.len == 1 and sg_sh[0] == m_rows) or (sg_sh.len == 2 and sg_sh[0] == m_rows and sg_sh[1] == 1))) return error.TurboNaxBadShape;
    if (pi_sh.len != 4 or pi_sh[0] != 1 or pi_sh[1] != m_rows or pi_sh[2] != hc or pi_sh[3] != 1 or mlx.mlx_array_dtype(prev_inj) != .bfloat16) return error.TurboNaxBadShape;

    const split_k = hcMegaSplitK(hc, m_rows, true);
    if (split_k <= 1 or split_k > hc or @rem(hc, split_k) != 0) return error.TurboNaxBadShape;
    const part_f16 = hcMegaPartF16Enabled();
    const mega_db2 = hcMegaDb2Enabled();
    const tile_cfg = try resolveHc15TileCfg(hc, m_rows, true, with_inj, split_k, true, false, true, mega_db2, null, null);
    const bm = tile_cfg.bm;
    const nsg = tile_cfg.nsg;

    var h_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h_c);
    try mlx.check(mlx.mlx_contiguous(&h_c, h_in, false, st));
    var h_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h_2d);
    try mlx.check(mlx.mlx_reshape(&h_2d, h_c, &.{ m_rows, k_w }, 2, st));

    var pr_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pr_c);
    try mlx.check(mlx.mlx_contiguous(&pr_c, prev_routed_f32, false, st));

    var ps_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ps_c);
    try mlx.check(mlx.mlx_contiguous(&ps_c, prev_shared_bf16, false, st));

    var sg_1d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sg_1d);
    var sg_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sg_c);
    if (sg_sh.len == 2) {
        try mlx.check(mlx.mlx_reshape(&sg_1d, prev_sg, &.{m_rows}, 1, st));
        try mlx.check(mlx.mlx_contiguous(&sg_c, sg_1d, false, st));
    } else {
        try mlx.check(mlx.mlx_contiguous(&sg_c, prev_sg, false, st));
    }

    var pi_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pi_c);
    try mlx.check(mlx.mlx_contiguous(&pi_c, prev_inj, false, st));

    const inj_in = inj_w_opt orelse norm_w;
    const ins = [_]mlx.mlx_array{ h_2d, norm_w, down_q, down_s, inj_in, pr_c, ps_c, sg_c, pi_c };
    const eps_bits: u32 = @bitCast(eps);
    const key = NormWriteDownMoeCfgKey{
        .hc = hc,
        .hidden = hidden,
        .m_rows = m_rows,
        .bm = bm,
        .nsg = nsg,
        .eps_bits = eps_bits,
        .with_inj = with_inj,
        .split_k = split_k,
        .part_f16 = part_f16,
        .sg_dt = sg_dt,
        .mega_db2 = mega_db2,
    };

    const kern = try getNormWriteDownMoeSplitKernel(with_inj, part_f16, mega_db2);
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    const cfg = g_norm_write_down_moe_cfgs.get(key) orelse blk_moe_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_hc_mu);
        }
        const h_sh = [_]c_int{ 1, m_rows, k_w };
        const inv_rms_sh = [_]c_int{ m_rows, hc };
        const dp_sh = [_]c_int{ split_k, m_rows, 256 };
        const injp_sh = [_]c_int{ split_k, m_rows, hc };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &h_sh, 3, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &inv_rms_sh, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &dp_sh, 3, if (part_f16) .float16 else .float32));
        if (with_inj) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &injp_sh, 3, .float32));

        const nt: c_int = nsg * 32;
        const gy: c_int = @divTrunc(m_rows + bm - 1, bm);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, nt, split_k, gy));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nt, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HC", hc));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HIDDEN", hidden));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM", bm));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG", nsg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "EPS_BITS", @bitCast(eps_bits)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "WITH_INJ", @intFromBool(with_inj)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "SPLIT_K", split_k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "MEGA_FAST", 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "MEGA_1PASS", 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "SG_T", sg_dt));
        try g_norm_write_down_moe_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_moe_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_hc_mu);

    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));

    var out: NormWriteDownSiluQuantRfPrefillOut = .{
        .h_next = mlx.mlx_array_new(),
        .inv_rms = mlx.mlx_array_new(),
        .act_q = .{ .ctx = null },
        .act_s = .{ .ctx = null },
        .inj = .{ .ctx = null },
    };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.h_next, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.inv_rms, ov, 1));
    try reduceHc15SplitPart(ov, 1, hc, m_rows, with_inj, part_f16, &out, st);
    return out;
}

/// Fused MoE Stage-2 DET_I32=5 finalization + shared gate + deferred `hcWrite`
/// + `HC_MODE=15` (`MEGA_FAST=1`, `MEGA_1PASS=1`, `SPLIT_K_PART=1`) prefill norm/down/SiLU/quant.
pub fn hcNormWriteDownSiluQuantRfPrefillDet5Fused(
    h_in: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    down_q: mlx.mlx_array,
    down_s: mlx.mlx_array,
    inj_w_opt: ?mlx.mlx_array,
    det5_yacc: mlx.mlx_array,
    det5_htk: mlx.mlx_array,
    det5_htv: mlx.mlx_array,
    det5_bloom: mlx.mlx_array,
    det5_stat: mlx.mlx_array,
    prev_shared_bf16: mlx.mlx_array,
    prev_sg: mlx.mlx_array,
    prev_inj: mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    eps: f32,
    st: mlx.mlx_stream,
) !NormWriteDownSiluQuantRfPrefillOut {
    if (!hcMegaFastEnabled() or !hcMega1PassEnabled()) return error.TurboNaxBadShape;
    if (m_rows < 1 or hc < 1 or hc > 8 or hidden < 256 or hidden > 16384 or @rem(hidden, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    const k_w = hc * hidden;
    const nb = @divExact(k_w, 256);
    const dq_sh = mlx.getShape(down_q);
    const ds_sh = mlx.getShape(down_s);
    if (dq_sh.len != 2 or dq_sh[0] != 256 or dq_sh[1] != k_w or mlx.mlx_array_dtype(down_q) != .int8) return error.TurboNaxBadShape;
    if (ds_sh.len != 2 or ds_sh[0] != nb or ds_sh[1] != 256 or mlx.mlx_array_dtype(down_s) != .float32) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(h_in) != .bfloat16 or mlx.mlx_array_dtype(norm_w) != .bfloat16) return error.TurboNaxBadShape;
    const with_inj = inj_w_opt != null;
    if (with_inj) {
        if (mlx.mlx_array_dtype(inj_w_opt.?) != .bfloat16) return error.TurboNaxBadShape;
    }

    const ya_sh = mlx.getShape(det5_yacc);
    const htk_sh = mlx.getShape(det5_htk);
    const htv_sh = mlx.getShape(det5_htv);
    const bl_sh = mlx.getShape(det5_bloom);
    const st_sh = mlx.getShape(det5_stat);
    const ps_sh = mlx.getShape(prev_shared_bf16);
    const sg_sh = mlx.getShape(prev_sg);
    const pi_sh = mlx.getShape(prev_inj);
    const sg_dt = mlx.mlx_array_dtype(prev_sg);
    if (ya_sh.len != 2 or ya_sh[0] != m_rows or ya_sh[1] != hidden or mlx.mlx_array_dtype(det5_yacc) != .int32) return error.TurboNaxBadShape;
    if (htk_sh.len != 1 or htk_sh[0] != 131072 or mlx.mlx_array_dtype(det5_htk) != .uint32) return error.TurboNaxBadShape;
    if (htv_sh.len != 1 or htv_sh[0] != 131072 or mlx.mlx_array_dtype(det5_htv) != .int32) return error.TurboNaxBadShape;
    if (bl_sh.len != 1 or bl_sh[0] != 4096 or mlx.mlx_array_dtype(det5_bloom) != .uint32) return error.TurboNaxBadShape;
    if (st_sh.len != 1 or st_sh[0] != 1 or mlx.mlx_array_dtype(det5_stat) != .uint32) return error.TurboNaxBadShape;
    if (ps_sh.len != 2 or ps_sh[0] != m_rows or ps_sh[1] != hidden or mlx.mlx_array_dtype(prev_shared_bf16) != .bfloat16) return error.TurboNaxBadShape;
    if (sg_dt != .float32 and sg_dt != .bfloat16 and sg_dt != .float16) return error.TurboNaxBadShape;
    if (!((sg_sh.len == 1 and sg_sh[0] == m_rows) or (sg_sh.len == 2 and sg_sh[0] == m_rows and sg_sh[1] == 1))) return error.TurboNaxBadShape;
    if (pi_sh.len != 4 or pi_sh[0] != 1 or pi_sh[1] != m_rows or pi_sh[2] != hc or pi_sh[3] != 1 or mlx.mlx_array_dtype(prev_inj) != .bfloat16) return error.TurboNaxBadShape;

    const split_k = hcMegaSplitK(hc, m_rows, true);
    if (split_k <= 1 or split_k > hc or @rem(hc, split_k) != 0) return error.TurboNaxBadShape;
    const part_f16 = hcMegaPartF16Enabled();
    const mega_db2 = hcMegaDb2Enabled();
    const tile_cfg = try resolveHc15TileCfg(hc, m_rows, true, with_inj, split_k, true, false, true, mega_db2, null, null);
    const bm = tile_cfg.bm;
    const nsg = tile_cfg.nsg;

    var h_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h_c);
    try mlx.check(mlx.mlx_contiguous(&h_c, h_in, false, st));
    var h_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h_2d);
    try mlx.check(mlx.mlx_reshape(&h_2d, h_c, &.{ m_rows, k_w }, 2, st));

    var ya_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ya_c);
    try mlx.check(mlx.mlx_contiguous(&ya_c, det5_yacc, false, st));

    var ps_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ps_c);
    try mlx.check(mlx.mlx_contiguous(&ps_c, prev_shared_bf16, false, st));

    var sg_1d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sg_1d);
    var sg_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sg_c);
    if (sg_sh.len == 2) {
        try mlx.check(mlx.mlx_reshape(&sg_1d, prev_sg, &.{m_rows}, 1, st));
        try mlx.check(mlx.mlx_contiguous(&sg_c, sg_1d, false, st));
    } else {
        try mlx.check(mlx.mlx_contiguous(&sg_c, prev_sg, false, st));
    }

    var pi_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pi_c);
    try mlx.check(mlx.mlx_contiguous(&pi_c, prev_inj, false, st));

    const inj_in = inj_w_opt orelse norm_w;
    const ins = [_]mlx.mlx_array{ h_2d, norm_w, down_q, down_s, inj_in, ya_c, det5_htk, det5_htv, det5_bloom, det5_stat, ps_c, sg_c, pi_c };
    const eps_bits: u32 = @bitCast(eps);
    const key = NormWriteDownMoeCfgKey{
        .hc = hc,
        .hidden = hidden,
        .m_rows = m_rows,
        .bm = bm,
        .nsg = nsg,
        .eps_bits = eps_bits,
        .with_inj = with_inj,
        .split_k = split_k,
        .part_f16 = part_f16,
        .sg_dt = sg_dt,
        .mega_db2 = mega_db2,
    };

    const kern = try getNormWriteDownDet5SplitKernel(with_inj, part_f16, mega_db2);
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    const cfg = g_norm_write_down_det5_cfgs.get(key) orelse blk_det5_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_hc_mu);
        }
        const h_sh = [_]c_int{ 1, m_rows, k_w };
        const inv_rms_sh = [_]c_int{ m_rows, hc };
        const dp_sh = [_]c_int{ split_k, m_rows, 256 };
        const injp_sh = [_]c_int{ split_k, m_rows, hc };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &h_sh, 3, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &inv_rms_sh, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &dp_sh, 3, if (part_f16) .float16 else .float32));
        if (with_inj) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &injp_sh, 3, .float32));

        const nt: c_int = nsg * 32;
        const gy: c_int = @divTrunc(m_rows + bm - 1, bm);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, nt, split_k, gy));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nt, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HC", hc));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HIDDEN", hidden));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM", bm));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG", nsg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "EPS_BITS", @bitCast(eps_bits)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "WITH_INJ", @intFromBool(with_inj)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "SPLIT_K", split_k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "MEGA_FAST", 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "MEGA_1PASS", 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "SG_T", sg_dt));
        try g_norm_write_down_det5_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_det5_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_hc_mu);

    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));

    var out: NormWriteDownSiluQuantRfPrefillOut = .{
        .h_next = mlx.mlx_array_new(),
        .inv_rms = mlx.mlx_array_new(),
        .act_q = .{ .ctx = null },
        .act_s = .{ .ctx = null },
        .inj = .{ .ctx = null },
    };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.h_next, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.inv_rms, ov, 1));
    try reduceHc15SplitPart(ov, 1, hc, m_rows, with_inj, part_f16, &out, st);
    return out;
}

fn hcNormWriteDownSiluQuantRfPrefillFull(
    h_in: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    down_q: mlx.mlx_array,
    down_s: mlx.mlx_array,
    inj_w: ?mlx.mlx_array,
    prev_out: ?mlx.mlx_array,
    prev_inj: ?mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    eps: f32,
    bm_opt: ?c_int,
    nsg_opt: ?c_int,
    split_k_opt: ?c_int,
    mega_fast_opt: ?bool,
    mega_regh_opt: ?bool,
    mega_1pass_opt: ?bool,
    part_f16_opt: ?bool,
    mega_db2_opt: ?bool,
    st: mlx.mlx_stream,
) !NormWriteDownSiluQuantRfPrefillOut {
    const with_write = prev_out != null and prev_inj != null;
    const with_inj = inj_w != null;
    if (m_rows < 1 or hc < 1 or hc > 8 or hidden < 256 or hidden > 16384 or @rem(hidden, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    const k_w = hc * hidden;
    const nb = @divExact(k_w, 256);
    const dq_sh = mlx.getShape(down_q);
    const ds_sh = mlx.getShape(down_s);
    if (dq_sh.len != 2 or dq_sh[0] != 256 or dq_sh[1] != k_w or mlx.mlx_array_dtype(down_q) != .int8) return error.TurboNaxBadShape;
    if (ds_sh.len != 2 or ds_sh[0] != nb or ds_sh[1] != 256 or mlx.mlx_array_dtype(down_s) != .float32) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(h_in) != .bfloat16 or mlx.mlx_array_dtype(norm_w) != .bfloat16) return error.TurboNaxBadShape;
    if (with_write) {
        if (mlx.mlx_array_dtype(prev_out.?) != .bfloat16 or mlx.mlx_array_dtype(prev_inj.?) != .bfloat16) return error.TurboNaxBadShape;
    }
    if (with_inj) {
        if (mlx.mlx_array_dtype(inj_w.?) != .bfloat16) return error.TurboNaxBadShape;
    }

    const mega_1pass_env = hcMega1PassEnabled();
    const explicit_nonfast = (mega_fast_opt != null and !mega_fast_opt.?);
    const mega_fast = mega_fast_opt orelse (hcMegaFastEnabled() or mega_1pass_env);
    const mega_1pass = (mega_1pass_opt orelse (if (explicit_nonfast) false else mega_1pass_env)) and mega_fast;
    const split_k: c_int = if (!mega_fast) 1 else (split_k_opt orelse hcMegaSplitK(hc, m_rows, mega_fast));
    if (split_k < 1 or (split_k > 1 and (split_k > hc or @rem(hc, split_k) != 0))) {
        return error.TurboNaxBadShape;
    }
    const part_f16 = (part_f16_opt orelse (if (explicit_nonfast) false else hcMegaPartF16Enabled())) and (split_k > 1);
    const mega_regh = !mega_1pass and (mega_regh_opt orelse megaRegHEnabled()) and mega_fast and split_k == 4 and hc == 4 and hidden == 2048;
    const mega_db2 = mega_db2_opt orelse hcMegaDb2Enabled();

    const tile_cfg = try resolveHc15TileCfg(hc, m_rows, with_write, with_inj, split_k, mega_fast, mega_regh, mega_1pass, mega_db2, bm_opt, nsg_opt);
    const bm = tile_cfg.bm;
    const nsg = tile_cfg.nsg;

    var h_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h_c);
    try mlx.check(mlx.mlx_contiguous(&h_c, h_in, false, st));
    var h_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h_2d);
    try mlx.check(mlx.mlx_reshape(&h_2d, h_c, &.{ m_rows, k_w }, 2, st));

    var po_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(po_c);
    var pi_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pi_c);
    if (with_write) {
        try mlx.check(mlx.mlx_contiguous(&po_c, prev_out.?, false, st));
        try mlx.check(mlx.mlx_contiguous(&pi_c, prev_inj.?, false, st));
    }

    const inj_in = inj_w orelse norm_w;
    const w_ins = [_]mlx.mlx_array{ h_2d, norm_w, down_q, down_s, inj_in, po_c, pi_c };
    const ins: []const mlx.mlx_array = if (with_write) &w_ins else w_ins[0..5];
    const eps_bits: u32 = @bitCast(eps);
    const key = NormWriteDownSiluQuantRfPrefillCfgKey{
        .hc = hc,
        .hidden = hidden,
        .m_rows = m_rows,
        .bm = bm,
        .nsg = nsg,
        .eps_bits = eps_bits,
        .with_write = with_write,
        .with_inj = with_inj,
        .split_k = split_k,
        .mega_fast = mega_fast,
        .mega_regh = mega_regh,
        .mega_1pass = mega_1pass,
        .part_f16 = part_f16,
        .mega_db2 = mega_db2,
    };

    if (split_k > 1) {
        const kern = try getNormWriteDownSiluQuantRfPrefillSplitKernel(with_write, with_inj, mega_regh, part_f16, mega_db2);
        _ = std.c.pthread_mutex_lock(&g_hc_mu);
        const cfg = g_norm_write_down_silu_quant_rf_prefill_cfgs.get(key) orelse blk_sp_cfg: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(c);
                _ = std.c.pthread_mutex_unlock(&g_hc_mu);
            }
            const h_sh = [_]c_int{ 1, m_rows, k_w };
            const inv_rms_sh = [_]c_int{ m_rows, hc };
            const dp_sh = [_]c_int{ split_k, m_rows, 256 };
            const injp_sh = [_]c_int{ split_k, m_rows, hc };
            if (with_write) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &h_sh, 3, .bfloat16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &inv_rms_sh, 2, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &dp_sh, 3, if (part_f16) .float16 else .float32));
            if (with_inj) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &injp_sh, 3, .float32));

            const nt: c_int = nsg * 32;
            const gy: c_int = @divTrunc(m_rows + bm - 1, bm);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, nt, split_k, gy));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nt, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HC", hc));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HIDDEN", hidden));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM", bm));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG", nsg));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "EPS_BITS", @bitCast(eps_bits)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "WITH_INJ", @intFromBool(with_inj)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "SPLIT_K", split_k));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "MEGA_FAST", 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "MEGA_1PASS", @intFromBool(mega_1pass)));
            try g_norm_write_down_silu_quant_rf_prefill_cfgs.put(std.heap.c_allocator, key, c);
            break :blk_sp_cfg c;
        };
        _ = std.c.pthread_mutex_unlock(&g_hc_mu);

        const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));

        var out: NormWriteDownSiluQuantRfPrefillOut = .{
            .h_next = .{ .ctx = null },
            .inv_rms = mlx.mlx_array_new(),
            .act_q = .{ .ctx = null },
            .act_s = .{ .ctx = null },
            .inj = .{ .ctx = null },
        };
        errdefer out.deinit();
        var idx_off: usize = 0;
        if (with_write) {
            out.h_next = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_vector_array_get(&out.h_next, ov, idx_off));
            idx_off += 1;
        }
        try mlx.check(mlx.mlx_vector_array_get(&out.inv_rms, ov, idx_off));
        try reduceHc15SplitPart(ov, idx_off, hc, m_rows, with_inj, part_f16, &out, st);
        return out;
    }

    const kern = try getNormWriteDownSiluQuantRfPrefillKernel(with_write, mega_db2);
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    const cfg = g_norm_write_down_silu_quant_rf_prefill_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_hc_mu);
        }
        const h_sh = [_]c_int{ 1, m_rows, k_w };
        const inv_rms_sh = [_]c_int{ m_rows, hc };
        const q_sh = [_]c_int{ m_rows, 256 };
        const s_sh = [_]c_int{m_rows};
        const inj_sh = [_]c_int{ 1, m_rows, hc, 1 };
        if (with_write) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &h_sh, 3, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &inv_rms_sh, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &q_sh, 2, .int8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &s_sh, 1, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &inj_sh, 4, .bfloat16));

        const nt: c_int = nsg * 32;
        const gy: c_int = @divTrunc(m_rows + bm - 1, bm);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, nt, gy, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nt, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HC", hc));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HIDDEN", hidden));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM", bm));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG", nsg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "EPS_BITS", @bitCast(eps_bits)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "WITH_INJ", @intFromBool(with_inj)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "MEGA_FAST", @intFromBool(mega_fast)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "MEGA_1PASS", @intFromBool(mega_1pass)));
        try g_norm_write_down_silu_quant_rf_prefill_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_hc_mu);

    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));

    var out: NormWriteDownSiluQuantRfPrefillOut = .{
        .h_next = .{ .ctx = null },
        .inv_rms = mlx.mlx_array_new(),
        .act_q = mlx.mlx_array_new(),
        .act_s = mlx.mlx_array_new(),
        .inj = .{ .ctx = null },
    };
    errdefer out.deinit();
    var idx_off: usize = 0;
    if (with_write) {
        out.h_next = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&out.h_next, ov, idx_off));
        idx_off += 1;
    }
    try mlx.check(mlx.mlx_vector_array_get(&out.inv_rms, ov, idx_off));
    try mlx.check(mlx.mlx_vector_array_get(&out.act_q, ov, idx_off + 1));
    try mlx.check(mlx.mlx_vector_array_get(&out.act_s, ov, idx_off + 2));
    var inj_raw = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&inj_raw, ov, idx_off + 3));
    if (with_inj) {
        out.inj = inj_raw;
    } else {
        _ = mlx.mlx_array_free(inj_raw);
    }
    return out;
}

pub fn hcNormWriteDownSiluQuantRfPrefillWithCfg(
    h_in: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    down_q: mlx.mlx_array,
    down_s: mlx.mlx_array,
    inj_w: ?mlx.mlx_array,
    prev_out: ?mlx.mlx_array,
    prev_inj: ?mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    eps: f32,
    bm_opt: ?c_int,
    nsg_opt: ?c_int,
    st: mlx.mlx_stream,
) !NormWriteDownSiluQuantRfPrefillOut {
    return hcNormWriteDownSiluQuantRfPrefillWithOpts(h_in, norm_w, down_q, down_s, inj_w, prev_out, prev_inj, hc, hidden, m_rows, eps, bm_opt, nsg_opt, 1, false, st);
}

pub fn hcNormWriteDownSiluQuantRfPrefill(
    h_in: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    down_q: mlx.mlx_array,
    down_s: mlx.mlx_array,
    inj_w: ?mlx.mlx_array,
    prev_out: ?mlx.mlx_array,
    prev_inj: ?mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    eps: f32,
    st: mlx.mlx_stream,
) !NormWriteDownSiluQuantRfPrefillOut {
    return hcNormWriteDownSiluQuantRfPrefillWithOpts(h_in, norm_w, down_q, down_s, inj_w, prev_out, prev_inj, hc, hidden, m_rows, eps, null, null, null, null, st);
}

pub const FullSitePrefillOut = struct {
    h_next: mlx.mlx_array, // [1, M, hc * hidden] bf16 or null-ctx
    mixed: mlx.mlx_array, // [1, M, hidden] bf16
    inj: mlx.mlx_array, // [1, M, hc, 1] bf16 or null-ctx

    pub fn deinit(self: *FullSitePrefillOut) void {
        if (self.h_next.ctx != null) _ = mlx.mlx_array_free(self.h_next);
        if (self.mixed.ctx != null) _ = mlx.mlx_array_free(self.mixed);
        if (self.inj.ctx != null) _ = mlx.mlx_array_free(self.inj);
        self.* = .{
            .h_next = .{ .ctx = null },
            .mixed = .{ .ctx = null },
            .inj = .{ .ctx = null },
        };
    }
};

/// Whether Wave 73A single-dispatch full-site HC prefill fusion (`MLX_SERVE_QWEN4_HC_FULL_FUSE=1`) is enabled.
pub fn hcFullFuseEnabled() bool {
    if (std.c.getenv("MLX_SERVE_QWEN4_HC_FULL_FUSE")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        return std.mem.eql(u8, sp, "1");
    }
    return false;
}

/// Configured BM (`8` or `16`, default `8`) for Wave 73A `HC_MODE == 16` via `TNX_HC_FULL_FUSE_BM`.
pub fn hcFullFuseBm() c_int {
    if (std.c.getenv("TNX_HC_FULL_FUSE_BM")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "16")) return 16;
        if (std.mem.eql(u8, sp, "8")) return 8;
    }
    return 8;
}

/// Configured NSG (`4` or `8`, default `8`) for Wave 73A/74 `HC_MODE == 16` via `TNX_HC_FULL_FUSE_NSG`.
pub fn hcFullFuseNsg() c_int {
    if (std.c.getenv("TNX_HC_FULL_FUSE_NSG")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "4")) return 4;
        if (std.mem.eql(u8, sp, "8")) return 8;
    }
    return 8;
}

/// Single-dispatch full-site prefill HC (`HC_MODE == 16`) with explicit `BM` (`8` or `16`) and `NSG` (`4` or `8`).
/// Combines optional deferred `hcWrite`, RMSNorm, `inj`, `down`, `SiLU+FWHT256+INT8-RF`, and `up+sigmoid*norm+mean`
/// in one Metal dispatch with zero intermediate `down_part` / `act_q` / `inv_rms` DRAM round-trips.
pub fn hcFullSitePrefillWithCfg(
    h_in: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    down_q: mlx.mlx_array,
    down_s: mlx.mlx_array,
    up_q: mlx.mlx_array,
    up_s: mlx.mlx_array,
    inj_w: ?mlx.mlx_array,
    prev_out: ?mlx.mlx_array,
    prev_inj: ?mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    eps: f32,
    bm_opt: ?c_int,
    nsg_opt: ?c_int,
    st: mlx.mlx_stream,
) !FullSitePrefillOut {
    const with_write = prev_out != null and prev_inj != null;
    const with_inj = inj_w != null;
    if (m_rows < 1 or hc != 4 or hidden < 256 or hidden > 16384 or @rem(hidden, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    const k_w = hc * hidden;
    const nb = @divExact(k_w, 256);
    const dq_sh = mlx.getShape(down_q);
    const ds_sh = mlx.getShape(down_s);
    const uq_sh = mlx.getShape(up_q);
    const us_sh = mlx.getShape(up_s);
    if (dq_sh.len != 2 or dq_sh[0] != 256 or dq_sh[1] != k_w or mlx.mlx_array_dtype(down_q) != .int8) return error.TurboNaxBadShape;
    if (ds_sh.len != 2 or ds_sh[0] != nb or ds_sh[1] != 256 or mlx.mlx_array_dtype(down_s) != .float32) return error.TurboNaxBadShape;
    if (uq_sh.len != 2 or uq_sh[0] != k_w or uq_sh[1] != 256 or mlx.mlx_array_dtype(up_q) != .int8) return error.TurboNaxBadShape;
    if (us_sh.len != 1 or us_sh[0] != k_w or mlx.mlx_array_dtype(up_s) != .float32) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(h_in) != .bfloat16 or mlx.mlx_array_dtype(norm_w) != .bfloat16) return error.TurboNaxBadShape;
    if (with_write) {
        if (mlx.mlx_array_dtype(prev_out.?) != .bfloat16 or mlx.mlx_array_dtype(prev_inj.?) != .bfloat16) return error.TurboNaxBadShape;
    }
    if (with_inj) {
        if (mlx.mlx_array_dtype(inj_w.?) != .bfloat16) return error.TurboNaxBadShape;
    }

    const bm: c_int = bm_opt orelse hcFullFuseBm();
    if (bm != 8 and bm != 16) return error.TurboNaxBadShape;
    const nsg: c_int = nsg_opt orelse hcFullFuseNsg();
    if (nsg != 4 and nsg != 8) return error.TurboNaxBadShape;

    var h_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h_c);
    try mlx.check(mlx.mlx_contiguous(&h_c, h_in, false, st));
    var h_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h_2d);
    try mlx.check(mlx.mlx_reshape(&h_2d, h_c, &.{ m_rows, k_w }, 2, st));

    var po_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(po_c);
    var pi_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pi_c);
    if (with_write) {
        try mlx.check(mlx.mlx_contiguous(&po_c, prev_out.?, false, st));
        try mlx.check(mlx.mlx_contiguous(&pi_c, prev_inj.?, false, st));
    }

    const inj_in = inj_w orelse norm_w;
    const w_ins = [_]mlx.mlx_array{ h_2d, norm_w, down_q, down_s, up_q, up_s, inj_in, po_c, pi_c };
    const ins: []const mlx.mlx_array = if (with_write) &w_ins else w_ins[0..7];
    const eps_bits: u32 = @bitCast(eps);
    const key = FullSitePrefillCfgKey{
        .hc = hc,
        .hidden = hidden,
        .m_rows = m_rows,
        .bm = bm,
        .nsg = nsg,
        .eps_bits = eps_bits,
        .with_write = with_write,
        .with_inj = with_inj,
    };

    const kern = try getFullSitePrefillKernel(with_write);
    _ = std.c.pthread_mutex_lock(&g_hc_mu);
    const cfg = g_full_site_prefill_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_hc_mu);
        }
        const h_sh = [_]c_int{ 1, m_rows, k_w };
        const mix_sh = [_]c_int{ 1, m_rows, hidden };
        const inj_sh = [_]c_int{ 1, m_rows, hc, 1 };
        if (with_write) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &h_sh, 3, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &mix_sh, 3, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &inj_sh, 4, .bfloat16));

        const nt: c_int = nsg * 32;
        const gy: c_int = @divTrunc(m_rows + bm - 1, bm);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, nt, gy, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nt, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HC", hc));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HIDDEN", hidden));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM", bm));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG", nsg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "EPS_BITS", @bitCast(eps_bits)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "WITH_INJ", @intFromBool(with_inj)));
        try g_full_site_prefill_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_hc_mu);

    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));

    var out: FullSitePrefillOut = .{
        .h_next = .{ .ctx = null },
        .mixed = mlx.mlx_array_new(),
        .inj = .{ .ctx = null },
    };
    errdefer out.deinit();
    var idx_off: usize = 0;
    if (with_write) {
        out.h_next = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&out.h_next, ov, idx_off));
        idx_off += 1;
    }
    try mlx.check(mlx.mlx_vector_array_get(&out.mixed, ov, idx_off));
    var inj_raw = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&inj_raw, ov, idx_off + 1));
    if (with_inj) {
        out.inj = inj_raw;
    } else {
        _ = mlx.mlx_array_free(inj_raw);
    }
    return out;
}

/// Single-dispatch full-site prefill HC (`HC_MODE == 16`) with explicit `BM` (`8` or `16`).
pub fn hcFullSitePrefillWithBm(
    h_in: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    down_q: mlx.mlx_array,
    down_s: mlx.mlx_array,
    up_q: mlx.mlx_array,
    up_s: mlx.mlx_array,
    inj_w: ?mlx.mlx_array,
    prev_out: ?mlx.mlx_array,
    prev_inj: ?mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    eps: f32,
    bm_opt: ?c_int,
    st: mlx.mlx_stream,
) !FullSitePrefillOut {
    return hcFullSitePrefillWithCfg(h_in, norm_w, down_q, down_s, up_q, up_s, inj_w, prev_out, prev_inj, hc, hidden, m_rows, eps, bm_opt, null, st);
}

/// Single-dispatch full-site prefill HC (`HC_MODE == 16`) using `TNX_HC_FULL_FUSE_BM` (`8` or `16`, default `8`)
/// and `TNX_HC_FULL_FUSE_NSG` (`4` or `8`, default `8`).
pub fn hcFullSitePrefill(
    h_in: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    down_q: mlx.mlx_array,
    down_s: mlx.mlx_array,
    up_q: mlx.mlx_array,
    up_s: mlx.mlx_array,
    inj_w: ?mlx.mlx_array,
    prev_out: ?mlx.mlx_array,
    prev_inj: ?mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    m_rows: c_int,
    eps: f32,
    st: mlx.mlx_stream,
) !FullSitePrefillOut {
    return hcFullSitePrefillWithCfg(h_in, norm_w, down_q, down_s, up_q, up_s, inj_w, prev_out, prev_inj, hc, hidden, m_rows, eps, null, null, st);
}

/// The GPU suite's entry point (`src/tests.zig`): `runParityTests` on the default GPU stream.
pub fn suiteParity() !void {
    return runParityTests(mlx.gpuStream());
}

/// GPU parity test comparing `(hcNormRot, gemvHint8PreRotated, hcInject2Sig, hcSiluRotUpMix)`
/// at `M = 1, 4` (with and without deferred write) against unfused MLX + `hint8_gemv`.
pub fn runParityTests(st: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    const alloc = std.heap.c_allocator;
    const hc: c_int = 4;
    const hidden: c_int = 2048;
    const k_w: c_int = hc * hidden;
    const low: c_int = 256;
    const eps: f32 = 1e-6;

    const makeBf = struct {
        fn gen(a: std.mem.Allocator, seed: u64, sh: []const c_int, scale: f32, s: mlx.mlx_stream) !mlx.mlx_array {
            var prng = std.Random.DefaultPrng.init(seed);
            const r = prng.random();
            var tot: usize = 1;
            for (sh) |d| tot *= @intCast(d);
            const buf = try a.alloc(f32, tot);
            defer a.free(buf);
            for (buf) |*slot_p| slot_p.* = r.floatNorm(f32) * scale;
            const fa = mlx.mlx_array_new_data(buf.ptr, sh.ptr, @intCast(sh.len), .float32);
            defer _ = mlx.mlx_array_free(fa);
            var bf = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&bf, fa, .bfloat16, s));
            return bf;
        }
    }.gen;

    const nw = try makeBf(alloc, 0x101, &.{ hc, hidden }, 0.4, st);
    defer _ = mlx.mlx_array_free(nw);
    const dw_bf = try makeBf(alloc, 0x102, &.{ low, k_w }, 0.05, st);
    defer _ = mlx.mlx_array_free(dw_bf);
    const uw_bf = try makeBf(alloc, 0x103, &.{ k_w, low }, 0.1, st);
    defer _ = mlx.mlx_array_free(uw_bf);
    const iw_nk = try makeBf(alloc, 0x104, &.{ hc, k_w }, 0.05, st);
    defer _ = mlx.mlx_array_free(iw_nk);
    var iw_kn = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(iw_kn);
    try mlx.check(mlx.mlx_transpose(&iw_kn, iw_nk, st));
    var iw_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(iw_t);
    try mlx.check(mlx.mlx_contiguous(&iw_t, iw_kn, true, st));

    var q_dn = try @import("../root.zig").quantizeI8(dw_bf, @import("../root.zig").hint8Format(@intCast(k_w)).?, .w, st);
    defer q_dn.deinit();
    var q_up = try @import("../root.zig").quantizeI8(uw_bf, @import("../root.zig").hint8Format(@intCast(low)).?, .w, st);
    defer q_up.deinit();

    var ones = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ones);
    try mlx.check(mlx.mlx_ones(&ones, &.{hidden}, 1, .bfloat16, st));

    for ([_]c_int{ 1, 4 }) |m| {
        for ([_]bool{ false, true }) |with_write| {
            const h0 = try makeBf(alloc, 0x200 + @as(u64, @intCast(m)), &.{ 1, m, k_w }, 0.3, st);
            defer _ = mlx.mlx_array_free(h0);
            const pout = try makeBf(alloc, 0x300 + @as(u64, @intCast(m)), &.{ 1, m, hidden }, 0.25, st);
            defer _ = mlx.mlx_array_free(pout);
            const pinj = try makeBf(alloc, 0x400 + @as(u64, @intCast(m)), &.{ 1, m, hc, 1 }, 0.5, st);
            defer _ = mlx.mlx_array_free(pinj);

            // Fused path
            var nr = try hcNormRot(h0, nw, iw_t, if (with_write) pout else null, if (with_write) pinj else null, hc, hidden, m, eps, .float32, st);
            defer nr.deinit();
            const dn_fused = try hint8_gemv.gemvHint8PreRotatedWithOptsNsg(nr.n_rot, q_dn.q, q_dn.s, .bfloat16, 2, st);
            defer _ = mlx.mlx_array_free(dn_fused);
            const mix_fused = try hcSiluRotUpMix(dn_fused, q_up.q, q_up.s, nr.n4, hc, hidden, m, st);
            defer _ = mlx.mlx_array_free(mix_fused);
            const inj_fused = nr.inj;

            // Reference path
            var h_ref = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(h_ref);
            if (with_write) {
                var o4 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(o4);
                try mlx.check(mlx.mlx_reshape(&o4, pout, &.{ 1, m, 1, hidden }, 4, st));
                var h4 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(h4);
                try mlx.check(mlx.mlx_reshape(&h4, h0, &.{ 1, m, hc, hidden }, 4, st));
                var prod = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(prod);
                try mlx.check(mlx.mlx_multiply(&prod, o4, pinj, st));
                var sum = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(sum);
                try mlx.check(mlx.mlx_add(&sum, h4, prod, st));
                try mlx.check(mlx.mlx_reshape(&h_ref, sum, &.{ 1, m, k_w }, 3, st));
            } else {
                try mlx.check(mlx.mlx_array_set(&h_ref, h0));
            }
            var x4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x4);
            try mlx.check(mlx.mlx_reshape(&x4, h_ref, &.{ 1, m, hc, hidden }, 4, st));
            var rms = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(rms);
            try mlx.check(mlx.mlx_fast_rms_norm(&rms, x4, ones, eps, st));
            var n4_ref = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(n4_ref);
            try mlx.check(mlx.mlx_multiply(&n4_ref, rms, nw, st));
            var nflat = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(nflat);
            try mlx.check(mlx.mlx_reshape(&nflat, n4_ref, &.{ m, k_w }, 2, st));
            const dn_ref = try hint8_gemv.gemvHint8(nflat, q_dn.q, q_dn.s, .bfloat16, st);
            defer _ = mlx.mlx_array_free(dn_ref);
            var sig_dn = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sig_dn);
            try mlx.check(mlx.mlx_sigmoid(&sig_dn, dn_ref, st));
            var silu_dn = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(silu_dn);
            try mlx.check(mlx.mlx_multiply(&silu_dn, dn_ref, sig_dn, st));
            const up_ref = try hint8_gemv.gemvHint8(silu_dn, q_up.q, q_up.s, .bfloat16, st);
            defer _ = mlx.mlx_array_free(up_ref);
            var up4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(up4);
            try mlx.check(mlx.mlx_reshape(&up4, up_ref, &.{ 1, m, hc, hidden }, 4, st));
            var mix_sig = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(mix_sig);
            try mlx.check(mlx.mlx_sigmoid(&mix_sig, up4, st));
            var mprod = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(mprod);
            try mlx.check(mlx.mlx_multiply(&mprod, mix_sig, n4_ref, st));
            var mix_ref = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(mix_ref);
            try mlx.check(mlx.mlx_mean_axis(&mix_ref, mprod, 2, false, st));

            var raw_inj = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(raw_inj);
            try mlx.check(mlx.mlx_matmul(&raw_inj, nflat, iw_t, st));
            var isig = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(isig);
            try mlx.check(mlx.mlx_sigmoid(&isig, raw_inj, st));
            const two_f = mlx.mlx_array_new_float(2.0);
            defer _ = mlx.mlx_array_free(two_f);
            var two_bf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(two_bf);
            try mlx.check(mlx.mlx_astype(&two_bf, two_f, .bfloat16, st));
            var isc = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(isc);
            try mlx.check(mlx.mlx_multiply(&isc, isig, two_bf, st));

            const ev = mlx.mlx_vector_array_new_data(&.{ mix_fused, mix_ref, inj_fused, isc }, 4);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));

            const nm: usize = @intCast(m * hidden);
            var dot_m: f64 = 0;
            var na_m: f64 = 0;
            var nb_m: f64 = 0;
            var has_nonfinite = false;
            for (0..nm) |i| {
                const a: f64 = arrays.outAt(mix_fused, .bfloat16, i);
                const b: f64 = arrays.outAt(mix_ref, .bfloat16, i);
                if (!std.math.isFinite(a) or !std.math.isFinite(b)) has_nonfinite = true;
                dot_m += a * b;
                na_m += a * a;
                nb_m += b * b;
            }
            const cos_m = dot_m / (@sqrt(na_m * nb_m) + 1e-30);
            var max_inj_diff: f64 = 0;
            for (0..@intCast(m * hc)) |i| {
                const ia = arrays.outAt(inj_fused, .bfloat16, i);
                const ib = arrays.outAt(isc, .bfloat16, i);
                if (!std.math.isFinite(ia) or !std.math.isFinite(ib)) has_nonfinite = true;
                max_inj_diff = @max(max_inj_diff, @abs(ia - ib));
            }
            if (has_nonfinite or !std.math.isFinite(cos_m) or cos_m <= 0.9999 or max_inj_diff > 2e-2) {
                std.debug.print("hint8_hc parity M={d} write={any}: nonfin={any} cos={d:.6} inj_diff={e:.3} -> FAIL\n", .{ m, with_write, has_nonfinite, cos_m, max_inj_diff });
                return error.ParityTestFailed;
            }
        }
    }
    std.debug.print("gpu-nax hint8_hc: parity (M=1,4 with/without deferred write) -> ok\n", .{});

    // Prefill fused HC_MODE == 4, 5, 6 parity (M = 64 with/without deferred write + M = 77 tail)
    const tnx_root = @import("../root.zig");
    const fmt_dn = tnx_root.hint8Format(@intCast(k_w)).?;
    for ([_]struct { m_pf: c_int, with_write: bool }{
        .{ .m_pf = 64, .with_write = false },
        .{ .m_pf = 64, .with_write = true },
        .{ .m_pf = 77, .with_write = false },
        .{ .m_pf = 77, .with_write = true },
    }) |tc| {
        const m_pf = tc.m_pf;
        const with_write = tc.with_write;
        const blk_cfg = tnx_root.blockConfigFor(fmt_dn, m_pf, low, k_w).?;
        const h0 = try makeBf(alloc, 0x500, &.{ 1, m_pf, k_w }, 0.3, st);
        defer _ = mlx.mlx_array_free(h0);
        const pout = try makeBf(alloc, 0x600, &.{ 1, m_pf, hidden }, 0.25, st);
        defer _ = mlx.mlx_array_free(pout);
        const pinj = try makeBf(alloc, 0x700, &.{ 1, m_pf, hc, 1 }, 0.5, st);
        defer _ = mlx.mlx_array_free(pinj);

        var nq = try hcNormQuantPrefill(h0, nw, iw_t, if (with_write) pout else null, if (with_write) pinj else null, hc, hidden, m_pf, eps, st);
        defer nq.deinit();
        const dn_fused = try tnx_root.gemmI8Block(nq.xq, q_dn.q, nq.xs, q_dn.s, blk_cfg, .bfloat16, st);
        defer _ = mlx.mlx_array_free(dn_fused);
        var sq = try hcSiluQuantRf(dn_fused, m_pf, st);
        defer sq.deinit();
        const mix_fused = try hcUpMixPrefill(sq.act_q, sq.act_s, q_up.q, q_up.s, nq.n4, hc, hidden, m_pf, st);
        defer _ = mlx.mlx_array_free(mix_fused);

        // Unfused reference
        var h_ref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(h_ref);
        if (with_write) {
            var o4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(o4);
            try mlx.check(mlx.mlx_reshape(&o4, pout, &.{ 1, m_pf, 1, hidden }, 4, st));
            var h4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(h4);
            try mlx.check(mlx.mlx_reshape(&h4, h0, &.{ 1, m_pf, hc, hidden }, 4, st));
            var prod = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(prod);
            try mlx.check(mlx.mlx_multiply(&prod, o4, pinj, st));
            var sum = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sum);
            try mlx.check(mlx.mlx_add(&sum, h4, prod, st));
            try mlx.check(mlx.mlx_reshape(&h_ref, sum, &.{ 1, m_pf, k_w }, 3, st));
        } else {
            try mlx.check(mlx.mlx_array_set(&h_ref, h0));
        }
        var x4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x4);
        try mlx.check(mlx.mlx_reshape(&x4, h_ref, &.{ 1, m_pf, hc, hidden }, 4, st));
        var rms = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rms);
        try mlx.check(mlx.mlx_fast_rms_norm(&rms, x4, ones, eps, st));
        var n4_ref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(n4_ref);
        try mlx.check(mlx.mlx_multiply(&n4_ref, rms, nw, st));
        var nflat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(nflat);
        try mlx.check(mlx.mlx_reshape(&nflat, n4_ref, &.{ m_pf, k_w }, 2, st));
        var qa_dn = try tnx_root.quantizeI8(nflat, fmt_dn, .x, st);
        defer qa_dn.deinit();
        const dn_ref = try tnx_root.gemmI8Block(qa_dn.q, q_dn.q, qa_dn.s, q_dn.s, blk_cfg, .bfloat16, st);
        defer _ = mlx.mlx_array_free(dn_ref);
        var sig_dn = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sig_dn);
        try mlx.check(mlx.mlx_sigmoid(&sig_dn, dn_ref, st));
        var silu_dn = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(silu_dn);
        try mlx.check(mlx.mlx_multiply(&silu_dn, dn_ref, sig_dn, st));
        var qa_up = try tnx_root.quantizeI8(silu_dn, tnx_root.hint8Format(@intCast(low)).?, .x, st);
        defer qa_up.deinit();
        const up_ref = try tnx_root.gemmI8(qa_up.q, qa_up.s, q_up.q, q_up.s, .bfloat16, st);
        defer _ = mlx.mlx_array_free(up_ref);
        var up4_r = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(up4_r);
        try mlx.check(mlx.mlx_reshape(&up4_r, up_ref, &.{ 1, m_pf, hc, hidden }, 4, st));
        var mix_sig_r = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mix_sig_r);
        try mlx.check(mlx.mlx_sigmoid(&mix_sig_r, up4_r, st));
        var mprod_r = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mprod_r);
        try mlx.check(mlx.mlx_multiply(&mprod_r, mix_sig_r, n4_ref, st));
        var mix_ref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mix_ref);
        try mlx.check(mlx.mlx_mean_axis(&mix_ref, mprod_r, 2, false, st));

        var raw_inj = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(raw_inj);
        try mlx.check(mlx.mlx_matmul(&raw_inj, nflat, iw_t, st));
        var isig = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(isig);
        try mlx.check(mlx.mlx_sigmoid(&isig, raw_inj, st));
        const two_f = mlx.mlx_array_new_float(2.0);
        defer _ = mlx.mlx_array_free(two_f);
        var two_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(two_bf);
        try mlx.check(mlx.mlx_astype(&two_bf, two_f, .bfloat16, st));
        var isc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(isc);
        try mlx.check(mlx.mlx_multiply(&isc, isig, two_bf, st));

        const ev = if (with_write)
            mlx.mlx_vector_array_new_data(&.{ mix_fused, mix_ref, nq.inj, isc, nq.h_next, h_ref }, 6)
        else
            mlx.mlx_vector_array_new_data(&.{ mix_fused, mix_ref, nq.inj, isc }, 4);
        defer _ = mlx.mlx_vector_array_free(ev);
        try mlx.check(mlx.mlx_eval(ev));

        const nm: usize = @intCast(m_pf * hidden);
        var dot_m: f64 = 0;
        var na_m: f64 = 0;
        var nb_m: f64 = 0;
        var has_nonfinite = false;
        for (0..nm) |i| {
            const a: f64 = arrays.outAt(mix_fused, .bfloat16, i);
            const b: f64 = arrays.outAt(mix_ref, .bfloat16, i);
            if (!std.math.isFinite(a) or !std.math.isFinite(b)) has_nonfinite = true;
            dot_m += a * b;
            na_m += a * a;
            nb_m += b * b;
        }
        const cos_m = dot_m / (@sqrt(na_m * nb_m) + 1e-30);
        var max_inj_diff: f64 = 0;
        for (0..@intCast(m_pf * hc)) |i| {
            const ia = arrays.outAt(nq.inj, .bfloat16, i);
            const ib = arrays.outAt(isc, .bfloat16, i);
            if (!std.math.isFinite(ia) or !std.math.isFinite(ib)) has_nonfinite = true;
            max_inj_diff = @max(max_inj_diff, @abs(ia - ib));
        }
        if (with_write) {
            var max_h_diff: f64 = 0;
            for (0..@intCast(m_pf * k_w)) |i| {
                const ha = arrays.outAt(nq.h_next, .bfloat16, i);
                const hb = arrays.outAt(h_ref, .bfloat16, i);
                if (!std.math.isFinite(ha) or !std.math.isFinite(hb)) has_nonfinite = true;
                max_h_diff = @max(max_h_diff, @abs(ha - hb));
            }
            if (has_nonfinite or max_h_diff > 2e-2) {
                std.debug.print("hint8_hc prefill parity write=true nonfin={any} h_diff={e:.3} -> FAIL\n", .{ has_nonfinite, max_h_diff });
                return error.ParityTestFailed;
            }
        }
        if (has_nonfinite or !std.math.isFinite(cos_m) or cos_m <= 0.9999 or max_inj_diff > 2e-2) {
            std.debug.print("hint8_hc prefill parity M={d} write={any}: nonfin={any} cos={d:.6} inj_diff={e:.3} -> FAIL\n", .{ m_pf, with_write, has_nonfinite, cos_m, max_inj_diff });
            return error.ParityTestFailed;
        }
    }
    std.debug.print("gpu-nax hint8_hc: prefill parity (M=64 with/without deferred write, M=77 tail) -> ok\n", .{});

    // Prefill fused HC_MODE == 14 (`hcDownSiluQuantRfPrefill`) + `hcNormQuantPrefillNoN4` + widened `HC_MODE == 6` (`hcUpMixPrefillFromH`) parity
    const readI8AsI32 = struct {
        fn read(a: std.mem.Allocator, arr: mlx.mlx_array, count: usize, s: mlx.mlx_stream) ![]i32 {
            var i32_arr = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(i32_arr);
            try mlx.check(mlx.mlx_astype(&i32_arr, arr, .int32, s));
            try mlx.check(mlx.mlx_array_eval(i32_arr));
            const ptr = mlx.mlx_array_data_int32(i32_arr) orelse return error.ParityTestFailed;
            return try a.dupe(i32, ptr[0..count]);
        }
    }.read;

    for ([_]struct { m_pf: c_int, bm_dn: c_int, with_write: bool }{
        .{ .m_pf = 64, .bm_dn = 32, .with_write = false },
        .{ .m_pf = 64, .bm_dn = 64, .with_write = true },
        .{ .m_pf = 77, .bm_dn = 32, .with_write = false },
        .{ .m_pf = 77, .bm_dn = 64, .with_write = true },
    }) |tc| {
        const m_pf = tc.m_pf;
        const blk_cfg = tnx_root.blockConfigFor(fmt_dn, m_pf, low, k_w).?;
        const h0 = try makeBf(alloc, 0x510 + @as(u64, @intCast(m_pf)), &.{ 1, m_pf, k_w }, 0.3, st);
        defer _ = mlx.mlx_array_free(h0);
        const pout = try makeBf(alloc, 0x610 + @as(u64, @intCast(m_pf)), &.{ 1, m_pf, hidden }, 0.25, st);
        defer _ = mlx.mlx_array_free(pout);
        const pinj = try makeBf(alloc, 0x710 + @as(u64, @intCast(m_pf)), &.{ 1, m_pf, hc, 1 }, 0.5, st);
        defer _ = mlx.mlx_array_free(pinj);

        var nq = try hcNormQuantPrefillNoN4(h0, nw, iw_t, if (tc.with_write) pout else null, if (tc.with_write) pinj else null, hc, hidden, m_pf, eps, st);
        defer nq.deinit();
        const h_cur = if (tc.with_write) nq.h_next else h0;

        // Reference: gemmI8Block + hcSiluQuantRf
        const dn_ref = try tnx_root.gemmI8Block(nq.xq, q_dn.q, nq.xs, q_dn.s, blk_cfg, .bfloat16, st);
        defer _ = mlx.mlx_array_free(dn_ref);
        var sq_ref = try hcSiluQuantRf(dn_ref, m_pf, st);
        defer sq_ref.deinit();

        // Fused HC_MODE == 14
        var sq_fus = try hcDownSiluQuantRfPrefillWithBm(nq.xq, nq.xs, q_dn.q, q_dn.s, k_w, m_pf, tc.bm_dn, st);
        defer sq_fus.deinit();

        // Widened HC_MODE == 6 FromH (both DB2 32x128 and DB1 64x128)
        const mix_fus = try hcUpMixPrefillFromHWithCfg(sq_fus.act_q, sq_fus.act_s, q_up.q, q_up.s, h_cur, nw, nq.inv_rms, hc, hidden, m_pf, 0, st);
        defer _ = mlx.mlx_array_free(mix_fus);
        const mix_fus_w = try hcUpMixPrefillFromHWithCfg(sq_fus.act_q, sq_fus.act_s, q_up.q, q_up.s, h_cur, nw, nq.inv_rms, hc, hidden, m_pf, 1, st);
        defer _ = mlx.mlx_array_free(mix_fus_w);
        const mix_ref_up = try hcUpMixPrefillFromH(sq_ref.act_q, sq_ref.act_s, q_up.q, q_up.s, h_cur, nw, nq.inv_rms, hc, hidden, m_pf, st);
        defer _ = mlx.mlx_array_free(mix_ref_up);

        const ev = mlx.mlx_vector_array_new_data(&.{ sq_fus.act_s, sq_ref.act_s, mix_fus, mix_fus_w, mix_ref_up }, 5);
        defer _ = mlx.mlx_vector_array_free(ev);
        try mlx.check(mlx.mlx_eval(ev));

        const fq = try readI8AsI32(alloc, sq_fus.act_q, @intCast(m_pf * low), st);
        defer alloc.free(fq);
        const rq = try readI8AsI32(alloc, sq_ref.act_q, @intCast(m_pf * low), st);
        defer alloc.free(rq);

        var dot_dq: f64 = 0;
        var na_dq: f64 = 0;
        var nb_dq: f64 = 0;
        var has_nonfinite = false;
        for (0..@intCast(m_pf)) |r| {
            const sf = arrays.outAt(sq_fus.act_s, .float32, r);
            const sr = arrays.outAt(sq_ref.act_s, .float32, r);
            if (!std.math.isFinite(sf) or !std.math.isFinite(sr)) has_nonfinite = true;
            for (0..@intCast(low)) |c_i| {
                const idx_rc = r * @as(usize, @intCast(low)) + c_i;
                const a = @as(f64, @floatFromInt(fq[idx_rc])) * sf;
                const b = @as(f64, @floatFromInt(rq[idx_rc])) * sr;
                dot_dq += a * b;
                na_dq += a * a;
                nb_dq += b * b;
            }
        }
        const cos_dq = dot_dq / (@sqrt(na_dq * nb_dq) + 1e-30);

        var dot_m: f64 = 0;
        var na_m: f64 = 0;
        var nb_m: f64 = 0;
        var dot_mw: f64 = 0;
        var na_mw: f64 = 0;
        for (0..@intCast(m_pf * hidden)) |i| {
            const a = arrays.outAt(mix_fus, .bfloat16, i);
            const aw = arrays.outAt(mix_fus_w, .bfloat16, i);
            const b = arrays.outAt(mix_ref_up, .bfloat16, i);
            if (!std.math.isFinite(a) or !std.math.isFinite(aw) or !std.math.isFinite(b)) has_nonfinite = true;
            dot_m += a * b;
            na_m += a * a;
            nb_m += b * b;
            dot_mw += aw * b;
            na_mw += aw * aw;
        }
        const cos_m = dot_m / (@sqrt(na_m * nb_m) + 1e-30);
        const cos_mw = dot_mw / (@sqrt(na_mw * nb_m) + 1e-30);
        if (has_nonfinite or !std.math.isFinite(cos_dq) or !std.math.isFinite(cos_m) or !std.math.isFinite(cos_mw) or cos_dq < 0.9999 or cos_m < 0.9999 or cos_mw < 0.9999) {
            std.debug.print("hint8_hc prefill fused-down parity M={d} bm={d} write={any}: nonfin={any} cos_dq={d:.6} cos_m={d:.6} cos_mw={d:.6} -> FAIL\n", .{ m_pf, tc.bm_dn, tc.with_write, has_nonfinite, cos_dq, cos_m, cos_mw });
            return error.ParityTestFailed;
        }
    }
    std.debug.print("gpu-nax hint8_hc: prefill fused-down (HC_MODE=14 BM=32/64) + up-mix (HC_MODE=6 DB2 32x128 & DB1 64x128) parity -> ok\n", .{});

    // Prefill mega-fused HC_MODE == 15 (`hcNormWriteDownSiluQuantRfPrefill`) parity vs `hcNormQuantPrefillNoN4` + `hcDownSiluQuantRfPrefill`
    for ([_]struct { m_pf: c_int, bm: c_int, nsg: c_int, with_write: bool, with_inj: bool }{
        .{ .m_pf = 17, .bm = 16, .nsg = 4, .with_write = false, .with_inj = true },
        .{ .m_pf = 64, .bm = 16, .nsg = 4, .with_write = true, .with_inj = true },
        .{ .m_pf = 77, .bm = 32, .nsg = 8, .with_write = false, .with_inj = false },
        .{ .m_pf = 77, .bm = 32, .nsg = 8, .with_write = true, .with_inj = true },
        .{ .m_pf = 256, .bm = 32, .nsg = 8, .with_write = true, .with_inj = true },
    }) |tc| {
        const m_pf = tc.m_pf;
        const h0 = try makeBf(alloc, 0x520 + @as(u64, @intCast(m_pf)), &.{ 1, m_pf, k_w }, 0.3, st);
        defer _ = mlx.mlx_array_free(h0);
        const pout = try makeBf(alloc, 0x620 + @as(u64, @intCast(m_pf)), &.{ 1, m_pf, hidden }, 0.25, st);
        defer _ = mlx.mlx_array_free(pout);
        const pinj = try makeBf(alloc, 0x720 + @as(u64, @intCast(m_pf)), &.{ 1, m_pf, hc, 1 }, 0.5, st);
        defer _ = mlx.mlx_array_free(pinj);

        const iw_arg: ?mlx.mlx_array = if (tc.with_inj) iw_t else null;
        const po_arg: ?mlx.mlx_array = if (tc.with_write) pout else null;
        const pi_arg: ?mlx.mlx_array = if (tc.with_write) pinj else null;

        var nq = try hcNormQuantPrefillNoN4(h0, nw, iw_arg, po_arg, pi_arg, hc, hidden, m_pf, eps, st);
        defer nq.deinit();
        var sq_ref = try hcDownSiluQuantRfPrefill(nq.xq, nq.xs, q_dn.q, q_dn.s, k_w, m_pf, st);
        defer sq_ref.deinit();

        var md = try hcNormWriteDownSiluQuantRfPrefillWithCfg(h0, nw, q_dn.q, q_dn.s, iw_arg, po_arg, pi_arg, hc, hidden, m_pf, eps, tc.bm, tc.nsg, st);
        defer md.deinit();

        var eval_buf: [6]mlx.mlx_array = undefined;
        var n_ev: usize = 0;
        eval_buf[n_ev] = md.act_s;
        n_ev += 1;
        eval_buf[n_ev] = sq_ref.act_s;
        n_ev += 1;
        eval_buf[n_ev] = md.inv_rms;
        n_ev += 1;
        eval_buf[n_ev] = nq.inv_rms;
        n_ev += 1;
        if (tc.with_inj) {
            eval_buf[n_ev] = md.inj;
            n_ev += 1;
            eval_buf[n_ev] = nq.inj;
            n_ev += 1;
        }
        const ev = mlx.mlx_vector_array_new_data(&eval_buf, n_ev);
        defer _ = mlx.mlx_vector_array_free(ev);
        try mlx.check(mlx.mlx_eval(ev));

        const fq = try readI8AsI32(alloc, md.act_q, @intCast(m_pf * low), st);
        defer alloc.free(fq);
        const rq = try readI8AsI32(alloc, sq_ref.act_q, @intCast(m_pf * low), st);
        defer alloc.free(rq);

        var dot_dq: f64 = 0;
        var na_dq: f64 = 0;
        var nb_dq: f64 = 0;
        var has_nonfinite = false;
        for (0..@intCast(m_pf)) |r| {
            const sf = arrays.outAt(md.act_s, .float32, r);
            const sr = arrays.outAt(sq_ref.act_s, .float32, r);
            if (!std.math.isFinite(sf) or !std.math.isFinite(sr)) has_nonfinite = true;
            for (0..@intCast(low)) |c_i| {
                const idx_rc = r * @as(usize, @intCast(low)) + c_i;
                const a = @as(f64, @floatFromInt(fq[idx_rc])) * sf;
                const b = @as(f64, @floatFromInt(rq[idx_rc])) * sr;
                dot_dq += a * b;
                na_dq += a * a;
                nb_dq += b * b;
            }
        }
        const cos_dq = dot_dq / (@sqrt(na_dq * nb_dq) + 1e-30);
        var max_ir_diff: f64 = 0;
        for (0..@intCast(m_pf * hc)) |i| {
            const ira = arrays.outAt(md.inv_rms, .float32, i);
            const irb = arrays.outAt(nq.inv_rms, .float32, i);
            if (!std.math.isFinite(ira) or !std.math.isFinite(irb)) has_nonfinite = true;
            max_ir_diff = @max(max_ir_diff, @abs(ira - irb));
        }
        var max_inj_diff: f64 = 0;
        if (tc.with_inj) {
            for (0..@intCast(m_pf * hc)) |i| {
                const ia = arrays.outAt(md.inj, .bfloat16, i);
                const ib = arrays.outAt(nq.inj, .bfloat16, i);
                if (!std.math.isFinite(ia) or !std.math.isFinite(ib)) has_nonfinite = true;
                max_inj_diff = @max(max_inj_diff, @abs(ia - ib));
            }
        }
        var max_h_diff: f64 = 0;
        if (tc.with_write) {
            try mlx.check(mlx.mlx_array_eval(md.h_next));
            try mlx.check(mlx.mlx_array_eval(nq.h_next));
            for (0..@intCast(m_pf * k_w)) |i| {
                const ha = arrays.outAt(md.h_next, .bfloat16, i);
                const hb = arrays.outAt(nq.h_next, .bfloat16, i);
                if (!std.math.isFinite(ha) or !std.math.isFinite(hb)) has_nonfinite = true;
                max_h_diff = @max(max_h_diff, @abs(ha - hb));
            }
        }
        if (has_nonfinite or !std.math.isFinite(cos_dq) or cos_dq < 0.99999 or max_ir_diff > 1e-4 or max_inj_diff > 2e-2 or max_h_diff > 0.0) {
            std.debug.print("hint8_hc prefill mega-down (HC_MODE=15) parity M={d} bm={d} write={any} inj={any}: nonfin={any} cos_dq={d:.7} ir={e:.2} inj={e:.2} h={e:.2} -> FAIL\n", .{ m_pf, tc.bm, tc.with_write, tc.with_inj, has_nonfinite, cos_dq, max_ir_diff, max_inj_diff, max_h_diff });
            return error.ParityTestFailed;
        }
    }
    std.debug.print("gpu-nax hint8_hc: prefill mega-down (HC_MODE=15 BM=16/32, M=17/64/77/256) parity -> ok\n", .{});

    // Prefill mega-fused HC_MODE == 15 TNX_HC_MEGA_FAST=1 (SPLIT_K=1 & SPLIT_K=4, BM=16/32, NSG=8/16, REGH=0/1) parity
    for ([_]struct { m_pf: c_int, bm: c_int, nsg: c_int, sk: c_int, with_write: bool, with_inj: bool, regh: bool }{
        .{ .m_pf = 17, .bm = 16, .nsg = 8, .sk = 1, .with_write = true, .with_inj = true, .regh = false },
        .{ .m_pf = 64, .bm = 16, .nsg = 8, .sk = 4, .with_write = false, .with_inj = true, .regh = false },
        .{ .m_pf = 64, .bm = 16, .nsg = 8, .sk = 4, .with_write = true, .with_inj = false, .regh = false },
        .{ .m_pf = 77, .bm = 16, .nsg = 8, .sk = 4, .with_write = true, .with_inj = true, .regh = false },
        .{ .m_pf = 77, .bm = 32, .nsg = 8, .sk = 4, .with_write = true, .with_inj = true, .regh = false },
        .{ .m_pf = 256, .bm = 16, .nsg = 8, .sk = 4, .with_write = true, .with_inj = true, .regh = false },
        .{ .m_pf = 64, .bm = 16, .nsg = 8, .sk = 4, .with_write = false, .with_inj = true, .regh = true },
        .{ .m_pf = 64, .bm = 16, .nsg = 8, .sk = 4, .with_write = true, .with_inj = false, .regh = true },
        .{ .m_pf = 77, .bm = 16, .nsg = 8, .sk = 4, .with_write = true, .with_inj = true, .regh = true },
        .{ .m_pf = 77, .bm = 16, .nsg = 8, .sk = 4, .with_write = false, .with_inj = false, .regh = true },
        .{ .m_pf = 64, .bm = 16, .nsg = 16, .sk = 4, .with_write = false, .with_inj = true, .regh = true },
        .{ .m_pf = 64, .bm = 16, .nsg = 16, .sk = 4, .with_write = true, .with_inj = false, .regh = true },
        .{ .m_pf = 77, .bm = 16, .nsg = 16, .sk = 4, .with_write = true, .with_inj = true, .regh = true },
        .{ .m_pf = 256, .bm = 16, .nsg = 16, .sk = 4, .with_write = true, .with_inj = true, .regh = true },
    }) |tc| {
        const m_pf = tc.m_pf;
        const h0 = try makeBf(alloc, 0x525 + @as(u64, @intCast(m_pf)), &.{ 1, m_pf, k_w }, 0.3, st);
        defer _ = mlx.mlx_array_free(h0);
        const pout = try makeBf(alloc, 0x625 + @as(u64, @intCast(m_pf)), &.{ 1, m_pf, hidden }, 0.25, st);
        defer _ = mlx.mlx_array_free(pout);
        const pinj = try makeBf(alloc, 0x725 + @as(u64, @intCast(m_pf)), &.{ 1, m_pf, hc, 1 }, 0.5, st);
        defer _ = mlx.mlx_array_free(pinj);

        const iw_arg: ?mlx.mlx_array = if (tc.with_inj) iw_t else null;
        const po_arg: ?mlx.mlx_array = if (tc.with_write) pout else null;
        const pi_arg: ?mlx.mlx_array = if (tc.with_write) pinj else null;

        var nq = try hcNormQuantPrefillNoN4(h0, nw, iw_arg, po_arg, pi_arg, hc, hidden, m_pf, eps, st);
        defer nq.deinit();
        var sq_ref = try hcDownSiluQuantRfPrefill(nq.xq, nq.xs, q_dn.q, q_dn.s, k_w, m_pf, st);
        defer sq_ref.deinit();

        var md_fast = try hcNormWriteDownSiluQuantRfPrefillImpl(h0, nw, q_dn.q, q_dn.s, iw_arg, po_arg, pi_arg, hc, hidden, m_pf, eps, tc.bm, tc.nsg, tc.sk, true, tc.regh, st);
        defer md_fast.deinit();

        var eval_buf: [6]mlx.mlx_array = undefined;
        var n_ev: usize = 0;
        eval_buf[n_ev] = md_fast.act_s;
        n_ev += 1;
        eval_buf[n_ev] = sq_ref.act_s;
        n_ev += 1;
        eval_buf[n_ev] = md_fast.inv_rms;
        n_ev += 1;
        eval_buf[n_ev] = nq.inv_rms;
        n_ev += 1;
        if (tc.with_inj) {
            eval_buf[n_ev] = md_fast.inj;
            n_ev += 1;
            eval_buf[n_ev] = nq.inj;
            n_ev += 1;
        }
        const ev = mlx.mlx_vector_array_new_data(&eval_buf, n_ev);
        defer _ = mlx.mlx_vector_array_free(ev);
        try mlx.check(mlx.mlx_eval(ev));

        const fq = try readI8AsI32(alloc, md_fast.act_q, @intCast(m_pf * low), st);
        defer alloc.free(fq);
        const rq = try readI8AsI32(alloc, sq_ref.act_q, @intCast(m_pf * low), st);
        defer alloc.free(rq);

        var dot_dq: f64 = 0;
        var na_dq: f64 = 0;
        var nb_dq: f64 = 0;
        var has_nonfinite = false;
        for (0..@intCast(m_pf)) |r| {
            const sf = arrays.outAt(md_fast.act_s, .float32, r);
            const sr = arrays.outAt(sq_ref.act_s, .float32, r);
            if (!std.math.isFinite(sf) or !std.math.isFinite(sr)) has_nonfinite = true;
            for (0..@intCast(low)) |c_i| {
                const idx_rc = r * @as(usize, @intCast(low)) + c_i;
                const a = @as(f64, @floatFromInt(fq[idx_rc])) * sf;
                const b = @as(f64, @floatFromInt(rq[idx_rc])) * sr;
                dot_dq += a * b;
                na_dq += a * a;
                nb_dq += b * b;
            }
        }
        const cos_dq = dot_dq / (@sqrt(na_dq * nb_dq) + 1e-30);
        var max_ir_diff: f64 = 0;
        for (0..@intCast(m_pf * hc)) |i| {
            const ira = arrays.outAt(md_fast.inv_rms, .float32, i);
            const irb = arrays.outAt(nq.inv_rms, .float32, i);
            if (!std.math.isFinite(ira) or !std.math.isFinite(irb)) has_nonfinite = true;
            max_ir_diff = @max(max_ir_diff, @abs(ira - irb));
        }
        var max_inj_diff: f64 = 0;
        if (tc.with_inj) {
            for (0..@intCast(m_pf * hc)) |i| {
                const ia = arrays.outAt(md_fast.inj, .bfloat16, i);
                const ib = arrays.outAt(nq.inj, .bfloat16, i);
                if (!std.math.isFinite(ia) or !std.math.isFinite(ib)) has_nonfinite = true;
                max_inj_diff = @max(max_inj_diff, @abs(ia - ib));
            }
        }
        var max_h_diff: f64 = 0;
        if (tc.with_write) {
            try mlx.check(mlx.mlx_array_eval(md_fast.h_next));
            try mlx.check(mlx.mlx_array_eval(nq.h_next));
            for (0..@intCast(m_pf * k_w)) |i| {
                const ha = arrays.outAt(md_fast.h_next, .bfloat16, i);
                const hb = arrays.outAt(nq.h_next, .bfloat16, i);
                if (!std.math.isFinite(ha) or !std.math.isFinite(hb)) has_nonfinite = true;
                max_h_diff = @max(max_h_diff, @abs(ha - hb));
            }
        }
        if (has_nonfinite or !std.math.isFinite(cos_dq) or cos_dq < 0.99999 or max_ir_diff > 1e-4 or max_inj_diff > 2e-2 or max_h_diff > 0.0) {
            std.debug.print("hint8_hc prefill MEGA_FAST (HC_MODE=15) parity M={d} bm={d} nsg={d} sk={d} regh={any} write={any} inj={any}: nonfin={any} cos_dq={d:.7} ir={e:.2} inj={e:.2} h={e:.2} -> FAIL\n", .{ m_pf, tc.bm, tc.nsg, tc.sk, tc.regh, tc.with_write, tc.with_inj, has_nonfinite, cos_dq, max_ir_diff, max_inj_diff, max_h_diff });
            return error.ParityTestFailed;
        }
    }
    std.debug.print("gpu-nax hint8_hc: prefill MEGA_FAST (HC_MODE=15 BM=16/32 SK=1/4 NSG=8/16 REGH=0/1, M=17/64/77/256) parity -> ok\n", .{});

    // Prefill mega-fused HC_MODE == 15 MEGA_1PASS & MEGA_1PASS+PART_F16 parity (including BM=32 DB2)
    for ([_]struct { m_pf: c_int, bm: c_int, nsg: c_int, sk: c_int, with_write: bool, with_inj: bool, part_f16: bool, mega_db2: bool }{
        .{ .m_pf = 17, .bm = 16, .nsg = 8, .sk = 4, .with_write = true, .with_inj = true, .part_f16 = false, .mega_db2 = false },
        .{ .m_pf = 64, .bm = 16, .nsg = 8, .sk = 4, .with_write = false, .with_inj = true, .part_f16 = false, .mega_db2 = false },
        .{ .m_pf = 64, .bm = 16, .nsg = 8, .sk = 4, .with_write = true, .with_inj = false, .part_f16 = false, .mega_db2 = false },
        .{ .m_pf = 77, .bm = 16, .nsg = 8, .sk = 4, .with_write = true, .with_inj = true, .part_f16 = false, .mega_db2 = false },
        .{ .m_pf = 77, .bm = 16, .nsg = 8, .sk = 2, .with_write = true, .with_inj = true, .part_f16 = false, .mega_db2 = false },
        .{ .m_pf = 77, .bm = 16, .nsg = 8, .sk = 1, .with_write = true, .with_inj = true, .part_f16 = false, .mega_db2 = false },
        .{ .m_pf = 256, .bm = 16, .nsg = 8, .sk = 4, .with_write = true, .with_inj = true, .part_f16 = false, .mega_db2 = false },
        .{ .m_pf = 17, .bm = 16, .nsg = 8, .sk = 4, .with_write = true, .with_inj = true, .part_f16 = true, .mega_db2 = false },
        .{ .m_pf = 64, .bm = 16, .nsg = 8, .sk = 4, .with_write = false, .with_inj = true, .part_f16 = true, .mega_db2 = false },
        .{ .m_pf = 77, .bm = 16, .nsg = 8, .sk = 4, .with_write = true, .with_inj = false, .part_f16 = true, .mega_db2 = false },
        .{ .m_pf = 256, .bm = 16, .nsg = 8, .sk = 4, .with_write = true, .with_inj = true, .part_f16 = true, .mega_db2 = false },
        .{ .m_pf = 17, .bm = 32, .nsg = 8, .sk = 4, .with_write = false, .with_inj = true, .part_f16 = true, .mega_db2 = false },
        .{ .m_pf = 17, .bm = 32, .nsg = 8, .sk = 4, .with_write = true, .with_inj = true, .part_f16 = true, .mega_db2 = false },
        .{ .m_pf = 64, .bm = 32, .nsg = 8, .sk = 4, .with_write = false, .with_inj = true, .part_f16 = true, .mega_db2 = false },
        .{ .m_pf = 64, .bm = 32, .nsg = 8, .sk = 4, .with_write = true, .with_inj = true, .part_f16 = true, .mega_db2 = false },
        .{ .m_pf = 1340, .bm = 32, .nsg = 8, .sk = 4, .with_write = false, .with_inj = true, .part_f16 = true, .mega_db2 = false },
        .{ .m_pf = 1340, .bm = 32, .nsg = 8, .sk = 4, .with_write = true, .with_inj = true, .part_f16 = true, .mega_db2 = false },
        .{ .m_pf = 8192, .bm = 32, .nsg = 8, .sk = 4, .with_write = false, .with_inj = true, .part_f16 = true, .mega_db2 = false },
        .{ .m_pf = 8192, .bm = 32, .nsg = 8, .sk = 4, .with_write = true, .with_inj = true, .part_f16 = true, .mega_db2 = false },
        .{ .m_pf = 17, .bm = 32, .nsg = 8, .sk = 4, .with_write = false, .with_inj = true, .part_f16 = true, .mega_db2 = true },
        .{ .m_pf = 17, .bm = 32, .nsg = 8, .sk = 4, .with_write = true, .with_inj = true, .part_f16 = true, .mega_db2 = true },
        .{ .m_pf = 64, .bm = 32, .nsg = 8, .sk = 4, .with_write = false, .with_inj = true, .part_f16 = true, .mega_db2 = true },
        .{ .m_pf = 77, .bm = 32, .nsg = 8, .sk = 4, .with_write = true, .with_inj = false, .part_f16 = true, .mega_db2 = true },
        .{ .m_pf = 1340, .bm = 32, .nsg = 8, .sk = 4, .with_write = false, .with_inj = true, .part_f16 = true, .mega_db2 = true },
        .{ .m_pf = 1340, .bm = 32, .nsg = 8, .sk = 4, .with_write = true, .with_inj = true, .part_f16 = true, .mega_db2 = true },
        .{ .m_pf = 8192, .bm = 32, .nsg = 8, .sk = 4, .with_write = true, .with_inj = true, .part_f16 = true, .mega_db2 = true },
        .{ .m_pf = 17, .bm = 64, .nsg = 16, .sk = 4, .with_write = false, .with_inj = true, .part_f16 = true, .mega_db2 = false },
        .{ .m_pf = 17, .bm = 64, .nsg = 16, .sk = 4, .with_write = true, .with_inj = true, .part_f16 = true, .mega_db2 = false },
        .{ .m_pf = 64, .bm = 64, .nsg = 16, .sk = 4, .with_write = false, .with_inj = true, .part_f16 = true, .mega_db2 = false },
        .{ .m_pf = 64, .bm = 64, .nsg = 16, .sk = 4, .with_write = true, .with_inj = true, .part_f16 = true, .mega_db2 = false },
        .{ .m_pf = 77, .bm = 64, .nsg = 16, .sk = 4, .with_write = true, .with_inj = false, .part_f16 = true, .mega_db2 = false },
        .{ .m_pf = 77, .bm = 64, .nsg = 16, .sk = 4, .with_write = true, .with_inj = true, .part_f16 = true, .mega_db2 = false },
        .{ .m_pf = 1340, .bm = 64, .nsg = 16, .sk = 4, .with_write = false, .with_inj = true, .part_f16 = true, .mega_db2 = false },
        .{ .m_pf = 1340, .bm = 64, .nsg = 16, .sk = 4, .with_write = true, .with_inj = true, .part_f16 = true, .mega_db2 = false },
    }) |tc| {
        const m_pf = tc.m_pf;
        const h0 = try makeBf(alloc, 0x529 + @as(u64, @intCast(m_pf)), &.{ 1, m_pf, k_w }, 0.3, st);
        defer _ = mlx.mlx_array_free(h0);
        const pout = try makeBf(alloc, 0x629 + @as(u64, @intCast(m_pf)), &.{ 1, m_pf, hidden }, 0.25, st);
        defer _ = mlx.mlx_array_free(pout);
        const pinj = try makeBf(alloc, 0x729 + @as(u64, @intCast(m_pf)), &.{ 1, m_pf, hc, 1 }, 0.5, st);
        defer _ = mlx.mlx_array_free(pinj);

        const iw_arg: ?mlx.mlx_array = if (tc.with_inj) iw_t else null;
        const po_arg: ?mlx.mlx_array = if (tc.with_write) pout else null;
        const pi_arg: ?mlx.mlx_array = if (tc.with_write) pinj else null;

        var nq = try hcNormQuantPrefillNoN4(h0, nw, iw_arg, po_arg, pi_arg, hc, hidden, m_pf, eps, st);
        defer nq.deinit();
        var sq_ref = try hcDownSiluQuantRfPrefill(nq.xq, nq.xs, q_dn.q, q_dn.s, k_w, m_pf, st);
        defer sq_ref.deinit();

        var md_1p = try hcNormWriteDownSiluQuantRfPrefillFull(h0, nw, q_dn.q, q_dn.s, iw_arg, po_arg, pi_arg, hc, hidden, m_pf, eps, tc.bm, tc.nsg, tc.sk, true, false, true, tc.part_f16, tc.mega_db2, st);
        defer md_1p.deinit();

        var eval_buf: [6]mlx.mlx_array = undefined;
        var n_ev: usize = 0;
        eval_buf[n_ev] = md_1p.act_s;
        n_ev += 1;
        eval_buf[n_ev] = sq_ref.act_s;
        n_ev += 1;
        eval_buf[n_ev] = md_1p.inv_rms;
        n_ev += 1;
        eval_buf[n_ev] = nq.inv_rms;
        n_ev += 1;
        if (tc.with_inj) {
            eval_buf[n_ev] = md_1p.inj;
            n_ev += 1;
            eval_buf[n_ev] = nq.inj;
            n_ev += 1;
        }
        const ev = mlx.mlx_vector_array_new_data(&eval_buf, n_ev);
        defer _ = mlx.mlx_vector_array_free(ev);
        try mlx.check(mlx.mlx_eval(ev));

        const fq = try readI8AsI32(alloc, md_1p.act_q, @intCast(m_pf * low), st);
        defer alloc.free(fq);
        const rq = try readI8AsI32(alloc, sq_ref.act_q, @intCast(m_pf * low), st);
        defer alloc.free(rq);

        var dot_dq: f64 = 0;
        var na_dq: f64 = 0;
        var nb_dq: f64 = 0;
        var has_nonfinite = false;
        for (0..@intCast(m_pf)) |r| {
            const sf = arrays.outAt(md_1p.act_s, .float32, r);
            const sr = arrays.outAt(sq_ref.act_s, .float32, r);
            if (!std.math.isFinite(sf) or !std.math.isFinite(sr)) has_nonfinite = true;
            for (0..@intCast(low)) |c_i| {
                const idx_rc = r * @as(usize, @intCast(low)) + c_i;
                const a = @as(f64, @floatFromInt(fq[idx_rc])) * sf;
                const b = @as(f64, @floatFromInt(rq[idx_rc])) * sr;
                dot_dq += a * b;
                na_dq += a * a;
                nb_dq += b * b;
            }
        }
        const cos_dq = dot_dq / (@sqrt(na_dq * nb_dq) + 1e-30);
        var max_ir_diff: f64 = 0;
        for (0..@intCast(m_pf * hc)) |i| {
            const ira = arrays.outAt(md_1p.inv_rms, .float32, i);
            const irb = arrays.outAt(nq.inv_rms, .float32, i);
            if (!std.math.isFinite(ira) or !std.math.isFinite(irb)) has_nonfinite = true;
            max_ir_diff = @max(max_ir_diff, @abs(ira - irb));
        }
        var max_inj_diff: f64 = 0;
        if (tc.with_inj) {
            for (0..@intCast(m_pf * hc)) |i| {
                const ia = arrays.outAt(md_1p.inj, .bfloat16, i);
                const ib = arrays.outAt(nq.inj, .bfloat16, i);
                if (!std.math.isFinite(ia) or !std.math.isFinite(ib)) has_nonfinite = true;
                max_inj_diff = @max(max_inj_diff, @abs(ia - ib));
            }
        }
        var max_h_diff: f64 = 0;
        if (tc.with_write) {
            try mlx.check(mlx.mlx_array_eval(md_1p.h_next));
            try mlx.check(mlx.mlx_array_eval(nq.h_next));
            for (0..@intCast(m_pf * k_w)) |i| {
                const ha = arrays.outAt(md_1p.h_next, .bfloat16, i);
                const hb = arrays.outAt(nq.h_next, .bfloat16, i);
                if (!std.math.isFinite(ha) or !std.math.isFinite(hb)) has_nonfinite = true;
                max_h_diff = @max(max_h_diff, @abs(ha - hb));
            }
        }
        if (has_nonfinite or !std.math.isFinite(cos_dq) or cos_dq <= 0.999 or max_ir_diff > 1e-4 or max_inj_diff > 2e-2 or max_h_diff > 0.0) {
            std.debug.print("hint8_hc prefill MEGA_1PASS (HC_MODE=15) parity M={d} bm={d} nsg={d} sk={d} f16={any} write={any} inj={any}: nonfin={any} cos_dq={d:.7} ir={e:.2} inj={e:.2} h={e:.2} -> FAIL\n", .{ m_pf, tc.bm, tc.nsg, tc.sk, tc.part_f16, tc.with_write, tc.with_inj, has_nonfinite, cos_dq, max_ir_diff, max_inj_diff, max_h_diff });
            return error.ParityTestFailed;
        }
    }
    std.debug.print("gpu-nax hint8_hc: prefill MEGA_1PASS & PART_F16 (HC_MODE=15 BM=16/32/64 SK=1/2/4, M=17..8192) parity -> ok\n", .{});

    // Single-dispatch full-site HC prefill (HC_MODE=16 BM=8/16 NSG=4/8, with_write=true/false, M=17/64/77/256 + M=1279/8192 on BM=8) parity vs 3-dispatch baseline
    for ([_]struct { bm: c_int, nsg: c_int }{
        .{ .bm = 8, .nsg = 8 },
        .{ .bm = 8, .nsg = 4 },
        .{ .bm = 16, .nsg = 8 },
    }) |ff_cfg| {
        const bm_ff = ff_cfg.bm;
        const nsg_ff = ff_cfg.nsg;
        const m_list: []const c_int = if (bm_ff == 8) &.{ 17, 64, 77, 256, 1279, 8192 } else &.{ 17, 64, 77, 256 };
        for (m_list) |m_pf| {
            for ([_]bool{ false, true }) |with_write| {
                const seed_off: u64 = @as(u64, @intCast(m_pf)) + @as(u64, @intCast(bm_ff)) + @as(u64, @intCast(nsg_ff)) * 31;
                const h0 = try makeBf(alloc, 0x52B + seed_off, &.{ 1, m_pf, k_w }, 0.3, st);
                defer _ = mlx.mlx_array_free(h0);
                const pout = try makeBf(alloc, 0x62B + seed_off, &.{ 1, m_pf, hidden }, 0.25, st);
                defer _ = mlx.mlx_array_free(pout);
                const pinj = try makeBf(alloc, 0x72B + seed_off, &.{ 1, m_pf, hc, 1 }, 0.5, st);
                defer _ = mlx.mlx_array_free(pinj);

                const po_arg: ?mlx.mlx_array = if (with_write) pout else null;
                const pi_arg: ?mlx.mlx_array = if (with_write) pinj else null;

                var nq = try hcNormQuantPrefillNoN4(h0, nw, iw_t, po_arg, pi_arg, hc, hidden, m_pf, eps, st);
                defer nq.deinit();
                const h_cur_ref = if (with_write) nq.h_next else h0;
                var sq_ref = try hcDownSiluQuantRfPrefill(nq.xq, nq.xs, q_dn.q, q_dn.s, k_w, m_pf, st);
                defer sq_ref.deinit();
                const mix_ref = try hcUpMixPrefillFromH(sq_ref.act_q, sq_ref.act_s, q_up.q, q_up.s, h_cur_ref, nw, nq.inv_rms, hc, hidden, m_pf, st);
                defer _ = mlx.mlx_array_free(mix_ref);

                var ff = try hcFullSitePrefillWithCfg(h0, nw, q_dn.q, q_dn.s, q_up.q, q_up.s, iw_t, po_arg, pi_arg, hc, hidden, m_pf, eps, bm_ff, nsg_ff, st);
                defer ff.deinit();

                var eval_buf: [6]mlx.mlx_array = undefined;
                var n_ev: usize = 0;
                eval_buf[n_ev] = ff.mixed;
                n_ev += 1;
                eval_buf[n_ev] = mix_ref;
                n_ev += 1;
                eval_buf[n_ev] = ff.inj;
                n_ev += 1;
                eval_buf[n_ev] = nq.inj;
                n_ev += 1;
                if (with_write) {
                    eval_buf[n_ev] = ff.h_next;
                    n_ev += 1;
                    eval_buf[n_ev] = nq.h_next;
                    n_ev += 1;
                }
                const ev = mlx.mlx_vector_array_new_data(&eval_buf, n_ev);
                defer _ = mlx.mlx_vector_array_free(ev);
                try mlx.check(mlx.mlx_eval(ev));

                var dot_m: f64 = 0;
                var na_m: f64 = 0;
                var nb_m: f64 = 0;
                var max_m_diff: f64 = 0;
                var bad_m_idx: usize = std.math.maxInt(usize);
                var bad_va: f64 = 0;
                var bad_vb: f64 = 0;
                var has_nonfinite = false;
                for (0..@intCast(m_pf * hidden)) |idx_m| {
                    const va = arrays.outAt(ff.mixed, .bfloat16, idx_m);
                    const vb = arrays.outAt(mix_ref, .bfloat16, idx_m);
                    if (!std.math.isFinite(va) or !std.math.isFinite(vb)) has_nonfinite = true;
                    const df = @abs(va - vb);
                    if (bad_m_idx == std.math.maxInt(usize) and (df > 0.25 or !std.math.isFinite(va))) {
                        bad_m_idx = idx_m;
                        bad_va = va;
                        bad_vb = vb;
                    }
                    max_m_diff = @max(max_m_diff, df);
                    dot_m += va * vb;
                    na_m += va * va;
                    nb_m += vb * vb;
                }
                const cos_m = dot_m / (@sqrt(na_m * nb_m) + 1e-30);
                var max_inj_diff: f64 = 0;
                for (0..@intCast(m_pf * hc)) |idx_i| {
                    const ia = arrays.outAt(ff.inj, .bfloat16, idx_i);
                    const ib = arrays.outAt(nq.inj, .bfloat16, idx_i);
                    if (!std.math.isFinite(ia) or !std.math.isFinite(ib)) has_nonfinite = true;
                    max_inj_diff = @max(max_inj_diff, @abs(ia - ib));
                }
                var max_h_diff: f64 = 0;
                if (with_write) {
                    for (0..@intCast(m_pf * k_w)) |idx_h| {
                        const ha = arrays.outAt(ff.h_next, .bfloat16, idx_h);
                        const hb = arrays.outAt(nq.h_next, .bfloat16, idx_h);
                        if (!std.math.isFinite(ha) or !std.math.isFinite(hb)) has_nonfinite = true;
                        max_h_diff = @max(max_h_diff, @abs(ha - hb));
                    }
                }
                if (has_nonfinite or !std.math.isFinite(cos_m) or cos_m <= 0.999 or max_inj_diff > 2e-2 or max_h_diff > 0.0) {
                    std.debug.print("hint8_hc full-site prefill (HC_MODE=16) parity M={d} bm={d} nsg={d} write={any}: nonfin={any} cos={d:.7} m_diff={e:.3} inj={e:.2} h={e:.2} first=({d},{d} got={d:.4} ref={d:.4}) -> FAIL\n", .{
                        m_pf,                                                                                                 bm_ff,                                                                                                nsg_ff, with_write, has_nonfinite, cos_m, max_m_diff, max_inj_diff, max_h_diff,
                        if (bad_m_idx == std.math.maxInt(usize)) @as(usize, 0) else bad_m_idx / @as(usize, @intCast(hidden)), if (bad_m_idx == std.math.maxInt(usize)) @as(usize, 0) else bad_m_idx % @as(usize, @intCast(hidden)), bad_va, bad_vb,
                    });
                    return error.ParityTestFailed;
                }
            }
        }
    }
    // 2-site chained full-site check (site0 write=false -> site1 write=true) at M=1279 across scale=0.3 and 5.0 (BM=8, NSG=4/8)
    for ([_]c_int{ 8, 4 }) |nsg_ch| {
        for ([_]f32{ 0.3, 5.0 }) |sc_c| {
            const m_ch: c_int = 1279;
            const h0 = try makeBf(alloc, 0x82C, &.{ 1, m_ch, k_w }, sc_c, st);
            defer _ = mlx.mlx_array_free(h0);
            const s0_out = try makeBf(alloc, 0x92C, &.{ 1, m_ch, hidden }, sc_c, st);
            defer _ = mlx.mlx_array_free(s0_out);

            var nq0 = try hcNormQuantPrefillNoN4(h0, nw, iw_t, null, null, hc, hidden, m_ch, eps, st);
            defer nq0.deinit();
            var sq0 = try hcDownSiluQuantRfPrefill(nq0.xq, nq0.xs, q_dn.q, q_dn.s, k_w, m_ch, st);
            defer sq0.deinit();
            const mix0_ref = try hcUpMixPrefillFromH(sq0.act_q, sq0.act_s, q_up.q, q_up.s, h0, nw, nq0.inv_rms, hc, hidden, m_ch, st);
            defer _ = mlx.mlx_array_free(mix0_ref);

            var ff0 = try hcFullSitePrefillWithCfg(h0, nw, q_dn.q, q_dn.s, q_up.q, q_up.s, iw_t, null, null, hc, hidden, m_ch, eps, 8, nsg_ch, st);
            defer ff0.deinit();

            var nq1 = try hcNormQuantPrefillNoN4(h0, nw, iw_t, s0_out, nq0.inj, hc, hidden, m_ch, eps, st);
            defer nq1.deinit();
            var sq1 = try hcDownSiluQuantRfPrefill(nq1.xq, nq1.xs, q_dn.q, q_dn.s, k_w, m_ch, st);
            defer sq1.deinit();
            const mix1_ref = try hcUpMixPrefillFromH(sq1.act_q, sq1.act_s, q_up.q, q_up.s, nq1.h_next, nw, nq1.inv_rms, hc, hidden, m_ch, st);
            defer _ = mlx.mlx_array_free(mix1_ref);

            var ff1 = try hcFullSitePrefillWithCfg(h0, nw, q_dn.q, q_dn.s, q_up.q, q_up.s, iw_t, s0_out, ff0.inj, hc, hidden, m_ch, eps, 8, nsg_ch, st);
            defer ff1.deinit();

            const evc = mlx.mlx_vector_array_new_data(&.{ ff0.mixed, mix0_ref, ff1.mixed, mix1_ref, ff1.h_next, nq1.h_next }, 6);
            defer _ = mlx.mlx_vector_array_free(evc);
            try mlx.check(mlx.mlx_eval(evc));

            var dot1: f64 = 0;
            var na1: f64 = 0;
            var nb1: f64 = 0;
            var max_hd1: f64 = 0;
            var has_nonfinite = false;
            for (0..@intCast(m_ch * hidden)) |idx_m| {
                const v0 = arrays.outAt(ff0.mixed, .bfloat16, idx_m);
                const va = arrays.outAt(ff1.mixed, .bfloat16, idx_m);
                const vb = arrays.outAt(mix1_ref, .bfloat16, idx_m);
                if (!std.math.isFinite(v0) or !std.math.isFinite(va) or !std.math.isFinite(vb)) has_nonfinite = true;
                dot1 += va * vb;
                na1 += va * va;
                nb1 += vb * vb;
            }
            for (0..@intCast(m_ch * k_w)) |idx_h| {
                const ha = arrays.outAt(ff1.h_next, .bfloat16, idx_h);
                const hb = arrays.outAt(nq1.h_next, .bfloat16, idx_h);
                if (!std.math.isFinite(ha) or !std.math.isFinite(hb)) has_nonfinite = true;
                max_hd1 = @max(max_hd1, @abs(ha - hb));
            }
            const cos1 = dot1 / (@sqrt(na1 * nb1) + 1e-30);
            const hd_lim: f64 = @max(5e-2, 0.1 * @as(f64, sc_c));
            if (has_nonfinite or !std.math.isFinite(cos1) or cos1 <= 0.999 or max_hd1 > hd_lim) {
                std.debug.print("hint8_hc full-site 2-site chain M=1279 nsg={d} sc={d:.1}: nonfin={any} cos1={d:.7} h_diff={e:.3} -> FAIL\n", .{ nsg_ch, sc_c, has_nonfinite, cos1, max_hd1 });
                return error.ParityTestFailed;
            }
        }
    }
    std.debug.print("gpu-nax hint8_hc: full-site prefill (HC_MODE=16 BM=8/16 NSG=4/8, write=0/1, M=17..8192 + 2-site chain) parity -> ok\n", .{});

    // Prefill UP_FAST HC_MODE == 6 (`hcUpMixPrefillFromHFastWithCfg` & `hcUpMixPrefillFastWithCfg`) parity vs baseline
    for ([_]struct { m_pf: c_int, cfg_sel: u8, mt: c_int, from_h: bool, with_write: bool }{
        .{ .m_pf = 17, .cfg_sel = 0, .mt = 1, .from_h = true, .with_write = false },
        .{ .m_pf = 77, .cfg_sel = 0, .mt = 2, .from_h = true, .with_write = true },
        .{ .m_pf = 77, .cfg_sel = 1, .mt = 2, .from_h = true, .with_write = false },
        .{ .m_pf = 77, .cfg_sel = 2, .mt = 2, .from_h = true, .with_write = true },
        .{ .m_pf = 256, .cfg_sel = 0, .mt = 4, .from_h = true, .with_write = true },
        .{ .m_pf = 256, .cfg_sel = 1, .mt = 4, .from_h = true, .with_write = true },
        .{ .m_pf = 77, .cfg_sel = 0, .mt = 2, .from_h = false, .with_write = false },
    }) |tc| {
        const m_pf = tc.m_pf;
        const h0 = try makeBf(alloc, 0x535 + @as(u64, @intCast(m_pf)), &.{ 1, m_pf, k_w }, 0.3, st);
        defer _ = mlx.mlx_array_free(h0);
        const pout = try makeBf(alloc, 0x635 + @as(u64, @intCast(m_pf)), &.{ 1, m_pf, hidden }, 0.25, st);
        defer _ = mlx.mlx_array_free(pout);
        const pinj = try makeBf(alloc, 0x735 + @as(u64, @intCast(m_pf)), &.{ 1, m_pf, hc, 1 }, 0.5, st);
        defer _ = mlx.mlx_array_free(pinj);

        var nq_u = try hcNormQuantPrefillNoN4(h0, nw, iw_t, if (tc.with_write) pout else null, if (tc.with_write) pinj else null, hc, hidden, m_pf, eps, st);
        defer nq_u.deinit();
        const h_cur_u = if (tc.with_write) nq_u.h_next else h0;
        var sq_u = try hcDownSiluQuantRfPrefill(nq_u.xq, nq_u.xs, q_dn.q, q_dn.s, k_w, m_pf, st);
        defer sq_u.deinit();

        var mix_ref_u = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mix_ref_u);
        var mix_fast_u = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mix_fast_u);
        if (tc.from_h) {
            mix_ref_u = try hcUpMixPrefillFromHWithCfg(sq_u.act_q, sq_u.act_s, q_up.q, q_up.s, h_cur_u, nw, nq_u.inv_rms, hc, hidden, m_pf, 0, st);
            mix_fast_u = try hcUpMixPrefillFromHFastWithCfg(sq_u.act_q, sq_u.act_s, q_up.q, q_up.s, h_cur_u, nw, nq_u.inv_rms, hc, hidden, m_pf, tc.cfg_sel, tc.mt, st);
        } else {
            var nq_n4 = try hcNormQuantPrefill(h0, nw, iw_t, null, null, hc, hidden, m_pf, eps, st);
            defer nq_n4.deinit();
            var sq_n4 = try hcDownSiluQuantRfPrefill(nq_n4.xq, nq_n4.xs, q_dn.q, q_dn.s, k_w, m_pf, st);
            defer sq_n4.deinit();
            mix_ref_u = try hcUpMixPrefill(sq_n4.act_q, sq_n4.act_s, q_up.q, q_up.s, nq_n4.n4, hc, hidden, m_pf, st);
            mix_fast_u = try hcUpMixPrefillFastWithCfg(sq_n4.act_q, sq_n4.act_s, q_up.q, q_up.s, nq_n4.n4, hc, hidden, m_pf, tc.cfg_sel, tc.mt, st);
        }

        const ev = mlx.mlx_vector_array_new_data(&.{ mix_ref_u, mix_fast_u }, 2);
        defer _ = mlx.mlx_vector_array_free(ev);
        try mlx.check(mlx.mlx_eval(ev));

        var dot_u: f64 = 0;
        var na_u: f64 = 0;
        var nb_u: f64 = 0;
        var max_u_diff: f64 = 0;
        var has_nonfinite = false;
        for (0..@intCast(m_pf * hidden)) |i| {
            const a = arrays.outAt(mix_fast_u, .bfloat16, i);
            const b = arrays.outAt(mix_ref_u, .bfloat16, i);
            if (!std.math.isFinite(a) or !std.math.isFinite(b)) has_nonfinite = true;
            max_u_diff = @max(max_u_diff, @abs(a - b));
            dot_u += a * b;
            na_u += a * a;
            nb_u += b * b;
        }
        const cos_u = dot_u / (@sqrt(na_u * nb_u) + 1e-30);
        if (has_nonfinite or !std.math.isFinite(cos_u) or cos_u < 0.99999 or max_u_diff > 2e-2) {
            std.debug.print("hint8_hc prefill UP_FAST (HC_MODE=6) parity M={d} cfg={d} mt={d} fh={any} write={any}: nonfin={any} cos={d:.7} diff={e:.3} -> FAIL\n", .{ m_pf, tc.cfg_sel, tc.mt, tc.from_h, tc.with_write, has_nonfinite, cos_u, max_u_diff });
            return error.ParityTestFailed;
        }
    }
    std.debug.print("gpu-nax hint8_hc: prefill UP_FAST (HC_MODE=6 cfg=0/1/2 MT=1/2/4 FROM_H=0/1, M=17/77/256) parity -> ok\n", .{});

    // Prefill UP_EXP2, UP_NSG=8, and UP_DIRECT_256 (HC_MODE == 6) parity vs baseline
    for ([_]struct { m_pf: c_int, up_fast: bool, cfg_sel: u8, mt: c_int, up_exp2: bool, direct_256: bool, nsg: ?c_int, from_h: bool, with_write: bool }{
        .{ .m_pf = 77, .up_fast = false, .cfg_sel = 0, .mt = 1, .up_exp2 = true, .direct_256 = false, .nsg = 8, .from_h = true, .with_write = true },
        .{ .m_pf = 256, .up_fast = false, .cfg_sel = 0, .mt = 1, .up_exp2 = true, .direct_256 = false, .nsg = 8, .from_h = true, .with_write = false },
        .{ .m_pf = 77, .up_fast = true, .cfg_sel = 0, .mt = 2, .up_exp2 = true, .direct_256 = false, .nsg = null, .from_h = true, .with_write = true },
        .{ .m_pf = 77, .up_fast = true, .cfg_sel = 1, .mt = 2, .up_exp2 = true, .direct_256 = false, .nsg = null, .from_h = true, .with_write = false },
        .{ .m_pf = 17, .up_fast = false, .cfg_sel = 0, .mt = 1, .up_exp2 = false, .direct_256 = true, .nsg = 8, .from_h = true, .with_write = false },
        .{ .m_pf = 77, .up_fast = false, .cfg_sel = 0, .mt = 1, .up_exp2 = false, .direct_256 = true, .nsg = 8, .from_h = true, .with_write = true },
        .{ .m_pf = 256, .up_fast = false, .cfg_sel = 0, .mt = 1, .up_exp2 = false, .direct_256 = true, .nsg = 8, .from_h = true, .with_write = true },
        .{ .m_pf = 17, .up_fast = false, .cfg_sel = 0, .mt = 1, .up_exp2 = true, .direct_256 = true, .nsg = 8, .from_h = true, .with_write = true },
        .{ .m_pf = 77, .up_fast = false, .cfg_sel = 0, .mt = 1, .up_exp2 = true, .direct_256 = true, .nsg = 8, .from_h = true, .with_write = false },
        .{ .m_pf = 256, .up_fast = false, .cfg_sel = 0, .mt = 1, .up_exp2 = true, .direct_256 = true, .nsg = 8, .from_h = true, .with_write = true },
        .{ .m_pf = 77, .up_fast = false, .cfg_sel = 0, .mt = 1, .up_exp2 = true, .direct_256 = true, .nsg = 8, .from_h = false, .with_write = false },
        .{ .m_pf = 77, .up_fast = false, .cfg_sel = 7, .mt = 1, .up_exp2 = false, .direct_256 = false, .nsg = 8, .from_h = false, .with_write = false },
        .{ .m_pf = 77, .up_fast = false, .cfg_sel = 8, .mt = 1, .up_exp2 = false, .direct_256 = false, .nsg = 8, .from_h = false, .with_write = false },
    }) |tc| {
        const m_pf = tc.m_pf;
        const h0 = try makeBf(alloc, 0x539 + @as(u64, @intCast(m_pf)), &.{ 1, m_pf, k_w }, 0.3, st);
        defer _ = mlx.mlx_array_free(h0);
        const pout = try makeBf(alloc, 0x639 + @as(u64, @intCast(m_pf)), &.{ 1, m_pf, hidden }, 0.25, st);
        defer _ = mlx.mlx_array_free(pout);
        const pinj = try makeBf(alloc, 0x739 + @as(u64, @intCast(m_pf)), &.{ 1, m_pf, hc, 1 }, 0.5, st);
        defer _ = mlx.mlx_array_free(pinj);

        var nq_u = try hcNormQuantPrefillNoN4(h0, nw, iw_t, if (tc.with_write) pout else null, if (tc.with_write) pinj else null, hc, hidden, m_pf, eps, st);
        defer nq_u.deinit();
        const h_cur_u = if (tc.with_write) nq_u.h_next else h0;
        var sq_u = try hcDownSiluQuantRfPrefill(nq_u.xq, nq_u.xs, q_dn.q, q_dn.s, k_w, m_pf, st);
        defer sq_u.deinit();

        var mix_ref_u = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mix_ref_u);
        var mix_cand_u = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mix_cand_u);
        if (tc.from_h) {
            mix_ref_u = try hcUpMixPrefillFromHWithCfg(sq_u.act_q, sq_u.act_s, q_up.q, q_up.s, h_cur_u, nw, nq_u.inv_rms, hc, hidden, m_pf, 0, st);
            mix_cand_u = try hcUpMixPrefillFromHFull(sq_u.act_q, sq_u.act_s, q_up.q, q_up.s, h_cur_u, nw, nq_u.inv_rms, hc, hidden, m_pf, tc.cfg_sel, tc.up_fast, tc.mt, tc.up_exp2, tc.direct_256, tc.nsg, st);
        } else {
            var nq_n4 = try hcNormQuantPrefill(h0, nw, iw_t, null, null, hc, hidden, m_pf, eps, st);
            defer nq_n4.deinit();
            var sq_n4 = try hcDownSiluQuantRfPrefill(nq_n4.xq, nq_n4.xs, q_dn.q, q_dn.s, k_w, m_pf, st);
            defer sq_n4.deinit();
            mix_ref_u = try hcUpMixPrefill(sq_n4.act_q, sq_n4.act_s, q_up.q, q_up.s, nq_n4.n4, hc, hidden, m_pf, st);
            mix_cand_u = try hcUpMixPrefillFull(sq_n4.act_q, sq_n4.act_s, q_up.q, q_up.s, nq_n4.n4, hc, hidden, m_pf, tc.cfg_sel, tc.up_fast, tc.mt, tc.up_exp2, tc.direct_256, tc.nsg, st);
        }

        const ev = mlx.mlx_vector_array_new_data(&.{ mix_ref_u, mix_cand_u }, 2);
        defer _ = mlx.mlx_vector_array_free(ev);
        try mlx.check(mlx.mlx_eval(ev));

        var dot_u: f64 = 0;
        var na_u: f64 = 0;
        var nb_u: f64 = 0;
        var max_u_diff: f64 = 0;
        var has_nonfinite = false;
        for (0..@intCast(m_pf * hidden)) |i| {
            const a = arrays.outAt(mix_cand_u, .bfloat16, i);
            const b = arrays.outAt(mix_ref_u, .bfloat16, i);
            if (!std.math.isFinite(a) or !std.math.isFinite(b)) has_nonfinite = true;
            max_u_diff = @max(max_u_diff, @abs(a - b));
            dot_u += a * b;
            na_u += a * a;
            nb_u += b * b;
        }
        const cos_u = dot_u / (@sqrt(na_u * nb_u) + 1e-30);
        if (has_nonfinite or !std.math.isFinite(cos_u) or cos_u <= 0.999 or max_u_diff > 3e-2) {
            std.debug.print("hint8_hc prefill UP_EXP2/DIRECT_256 (HC_MODE=6) parity M={d} fast={any} exp2={any} d256={any} fh={any} write={any}: nonfin={any} cos={d:.7} diff={e:.3} -> FAIL\n", .{ m_pf, tc.up_fast, tc.up_exp2, tc.direct_256, tc.from_h, tc.with_write, has_nonfinite, cos_u, max_u_diff });
            return error.ParityTestFailed;
        }
    }
    std.debug.print("gpu-nax hint8_hc: prefill UP_EXP2 + UP_NSG=8 + UP_DIRECT_256 (HC_MODE=6, M=17/77/256) parity -> ok\n", .{});

    // Wave 75D: HC_MODE=6 CFG=5 (64x256 NSG=16/8) & CFG=6 (32x256 NSG=8/4) + 2-site chained MEGA_1PASS BM=32 + CFG=5/6 parity (M=17, 64, 1340, 8192)
    for ([_]c_int{ 17, 64, 1340, 8192 }) |m_pf| {
        for ([_]struct { cfg_sel: u8, nsg: c_int }{
            .{ .cfg_sel = 5, .nsg = 16 },
            .{ .cfg_sel = 5, .nsg = 8 },
            .{ .cfg_sel = 6, .nsg = 8 },
            .{ .cfg_sel = 6, .nsg = 4 },
            .{ .cfg_sel = 7, .nsg = 8 },
            .{ .cfg_sel = 8, .nsg = 8 },
        }) |uc| {
            for ([_]bool{ false, true }) |with_write| {
                const seed_w75: u64 = 0x575 + @as(u64, @intCast(m_pf)) + @as(u64, uc.cfg_sel) * 17 + @as(u64, @intCast(uc.nsg)) * 7;
                const h0 = try makeBf(alloc, seed_w75, &.{ 1, m_pf, k_w }, 0.3, st);
                defer _ = mlx.mlx_array_free(h0);
                const pout = try makeBf(alloc, seed_w75 + 1000, &.{ 1, m_pf, hidden }, 0.25, st);
                defer _ = mlx.mlx_array_free(pout);
                const pinj = try makeBf(alloc, seed_w75 + 2000, &.{ 1, m_pf, hc, 1 }, 0.5, st);
                defer _ = mlx.mlx_array_free(pinj);

                const po_arg: ?mlx.mlx_array = if (with_write) pout else null;
                const pi_arg: ?mlx.mlx_array = if (with_write) pinj else null;

                var nq_u = try hcNormQuantPrefillNoN4(h0, nw, iw_t, po_arg, pi_arg, hc, hidden, m_pf, eps, st);
                defer nq_u.deinit();
                const h_cur_u = if (with_write) nq_u.h_next else h0;
                var sq_u = try hcDownSiluQuantRfPrefill(nq_u.xq, nq_u.xs, q_dn.q, q_dn.s, k_w, m_pf, st);
                defer sq_u.deinit();

                const mix_ref_u = try hcUpMixPrefillFromHWithCfg(sq_u.act_q, sq_u.act_s, q_up.q, q_up.s, h_cur_u, nw, nq_u.inv_rms, hc, hidden, m_pf, 0, st);
                defer _ = mlx.mlx_array_free(mix_ref_u);
                const mix_cand_u = try hcUpMixPrefillFromHFull(sq_u.act_q, sq_u.act_s, q_up.q, q_up.s, h_cur_u, nw, nq_u.inv_rms, hc, hidden, m_pf, uc.cfg_sel, false, 1, false, false, uc.nsg, st);
                defer _ = mlx.mlx_array_free(mix_cand_u);

                const ev = mlx.mlx_vector_array_new_data(&.{ mix_ref_u, mix_cand_u }, 2);
                defer _ = mlx.mlx_vector_array_free(ev);
                try mlx.check(mlx.mlx_eval(ev));

                var dot_u: f64 = 0;
                var na_u: f64 = 0;
                var nb_u: f64 = 0;
                var max_u_diff: f64 = 0;
                var has_nonfinite = false;
                for (0..@intCast(m_pf * hidden)) |i| {
                    const a = arrays.outAt(mix_cand_u, .bfloat16, i);
                    const b = arrays.outAt(mix_ref_u, .bfloat16, i);
                    if (!std.math.isFinite(a) or !std.math.isFinite(b)) has_nonfinite = true;
                    max_u_diff = @max(max_u_diff, @abs(a - b));
                    dot_u += a * b;
                    na_u += a * a;
                    nb_u += b * b;
                }
                const cos_u = dot_u / (@sqrt(na_u * nb_u) + 1e-30);
                if (has_nonfinite or !std.math.isFinite(cos_u) or cos_u < 0.99999 or max_u_diff > 2e-2) {
                    std.debug.print("hint8_hc wave75d UP (HC_MODE=6) parity M={d} cfg={d} nsg={d} write={any}: nonfin={any} cos={d:.7} diff={e:.3} -> FAIL\n", .{ m_pf, uc.cfg_sel, uc.nsg, with_write, has_nonfinite, cos_u, max_u_diff });
                    return error.ParityTestFailed;
                }
            }
        }

        // 2-site chained check: site 0 (hc_with_write=false) -> site 1 (hc_with_write=true)
        // MEGA_1PASS=1 PART_F16=1 SPLIT_K=4 BM=32 NSG=8 + HC_MODE=6 CFG=5 (NSG=16/8) & CFG=6 (NSG=8)
        for ([_]struct { cfg_sel: u8, nsg: c_int }{
            .{ .cfg_sel = 5, .nsg = 16 },
            .{ .cfg_sel = 5, .nsg = 8 },
            .{ .cfg_sel = 6, .nsg = 8 },
            .{ .cfg_sel = 7, .nsg = 8 },
            .{ .cfg_sel = 8, .nsg = 8 },
        }) |uc| {
            const seed_ch: u64 = 0x675 + @as(u64, @intCast(m_pf)) + @as(u64, uc.cfg_sel) * 19 + @as(u64, @intCast(uc.nsg)) * 11;
            const h0 = try makeBf(alloc, seed_ch, &.{ 1, m_pf, k_w }, 0.3, st);
            defer _ = mlx.mlx_array_free(h0);
            const s0_out = try makeBf(alloc, seed_ch + 3000, &.{ 1, m_pf, hidden }, 0.25, st);
            defer _ = mlx.mlx_array_free(s0_out);

            // Reference 2-site chain
            var nq0 = try hcNormQuantPrefillNoN4(h0, nw, iw_t, null, null, hc, hidden, m_pf, eps, st);
            defer nq0.deinit();
            var sq0 = try hcDownSiluQuantRfPrefill(nq0.xq, nq0.xs, q_dn.q, q_dn.s, k_w, m_pf, st);
            defer sq0.deinit();
            const mix0_ref = try hcUpMixPrefillFromHWithCfg(sq0.act_q, sq0.act_s, q_up.q, q_up.s, h0, nw, nq0.inv_rms, hc, hidden, m_pf, 0, st);
            defer _ = mlx.mlx_array_free(mix0_ref);

            var nq1 = try hcNormQuantPrefillNoN4(h0, nw, iw_t, s0_out, nq0.inj, hc, hidden, m_pf, eps, st);
            defer nq1.deinit();
            var sq1 = try hcDownSiluQuantRfPrefill(nq1.xq, nq1.xs, q_dn.q, q_dn.s, k_w, m_pf, st);
            defer sq1.deinit();
            const mix1_ref = try hcUpMixPrefillFromHWithCfg(sq1.act_q, sq1.act_s, q_up.q, q_up.s, nq1.h_next, nw, nq1.inv_rms, hc, hidden, m_pf, 0, st);
            defer _ = mlx.mlx_array_free(mix1_ref);

            // Candidate 2-site chain (HC_MODE=15 BM=32 MEGA_1PASS+PART_F16+SK4 + HC_MODE=6 CFG=5/6)
            var md0 = try hcNormWriteDownSiluQuantRfPrefillFull(h0, nw, q_dn.q, q_dn.s, iw_t, null, null, hc, hidden, m_pf, eps, 32, 8, 4, true, false, true, true, null, st);
            defer md0.deinit();
            const mix0_cand = try hcUpMixPrefillFromHFull(md0.act_q, md0.act_s, q_up.q, q_up.s, h0, nw, md0.inv_rms, hc, hidden, m_pf, uc.cfg_sel, false, 1, false, false, uc.nsg, st);
            defer _ = mlx.mlx_array_free(mix0_cand);

            var md1 = try hcNormWriteDownSiluQuantRfPrefillFull(h0, nw, q_dn.q, q_dn.s, iw_t, s0_out, md0.inj, hc, hidden, m_pf, eps, 32, 8, 4, true, false, true, true, null, st);
            defer md1.deinit();
            const mix1_cand = try hcUpMixPrefillFromHFull(md1.act_q, md1.act_s, q_up.q, q_up.s, md1.h_next, nw, md1.inv_rms, hc, hidden, m_pf, uc.cfg_sel, false, 1, false, false, uc.nsg, st);
            defer _ = mlx.mlx_array_free(mix1_cand);

            const evc = mlx.mlx_vector_array_new_data(&.{ mix0_cand, mix0_ref, mix1_cand, mix1_ref, md1.inj, nq1.inj, md1.h_next, nq1.h_next }, 8);
            defer _ = mlx.mlx_vector_array_free(evc);
            try mlx.check(mlx.mlx_eval(evc));

            var dot0: f64 = 0;
            var na0: f64 = 0;
            var nb0: f64 = 0;
            var dot1: f64 = 0;
            var na1: f64 = 0;
            var nb1: f64 = 0;
            var has_nonfinite = false;
            for (0..@intCast(m_pf * hidden)) |i| {
                const a0 = arrays.outAt(mix0_cand, .bfloat16, i);
                const b0 = arrays.outAt(mix0_ref, .bfloat16, i);
                const a1 = arrays.outAt(mix1_cand, .bfloat16, i);
                const b1 = arrays.outAt(mix1_ref, .bfloat16, i);
                if (!std.math.isFinite(a0) or !std.math.isFinite(b0) or !std.math.isFinite(a1) or !std.math.isFinite(b1)) has_nonfinite = true;
                dot0 += a0 * b0;
                na0 += a0 * a0;
                nb0 += b0 * b0;
                dot1 += a1 * b1;
                na1 += a1 * a1;
                nb1 += b1 * b1;
            }
            const cos0 = dot0 / (@sqrt(na0 * nb0) + 1e-30);
            const cos1 = dot1 / (@sqrt(na1 * nb1) + 1e-30);
            var max_inj_diff: f64 = 0;
            for (0..@intCast(m_pf * hc)) |i| {
                const ia = arrays.outAt(md1.inj, .bfloat16, i);
                const ib = arrays.outAt(nq1.inj, .bfloat16, i);
                if (!std.math.isFinite(ia) or !std.math.isFinite(ib)) has_nonfinite = true;
                max_inj_diff = @max(max_inj_diff, @abs(ia - ib));
            }
            var max_h_diff: f64 = 0;
            for (0..@intCast(m_pf * k_w)) |i| {
                const ha = arrays.outAt(md1.h_next, .bfloat16, i);
                const hb = arrays.outAt(nq1.h_next, .bfloat16, i);
                if (!std.math.isFinite(ha) or !std.math.isFinite(hb)) has_nonfinite = true;
                max_h_diff = @max(max_h_diff, @abs(ha - hb));
            }
            if (has_nonfinite or !std.math.isFinite(cos0) or !std.math.isFinite(cos1) or cos0 <= 0.999 or cos1 <= 0.999 or max_inj_diff > 2e-2 or max_h_diff > 2e-2) {
                std.debug.print("hint8_hc wave75d 2-site chain M={d} cfg={d} nsg={d}: nonfin={any} cos0={d:.6} cos1={d:.6} inj={e:.2} h={e:.2} -> FAIL\n", .{ m_pf, uc.cfg_sel, uc.nsg, has_nonfinite, cos0, cos1, max_inj_diff, max_h_diff });
                return error.ParityTestFailed;
            }
        }
    }
    std.debug.print("gpu-nax hint8_hc: wave75d HC_MODE=6 CFG=5 (64x256 NSG=16/8) & CFG=6 (32x256 NSG=8/4) + MEGA_1PASS BM=32 2-site chain (M=17,64,1340,8192) parity -> ok\n", .{});

    // Prefill fused HC_MODE == 6 QUANT_OUT=1 (`hcUpMixQuantPrefillFromH` BM=16/32/64) parity vs `hcUpMixPrefillFromH` + `quantizeI8(..., .x)`
    // Includes `hcDownSiluQuantRfPrefill` (HC_DOWN_FUSED=1) + `hcUpMixQuantPrefillFromH` on M=256, 1024, 8192.
    const fmt_mix = tnx_root.hint8Format(@intCast(hidden)).?;
    const nb_mix = @divExact(hidden, 256);
    for ([_]struct { m_pf: c_int, bm_up: c_int, with_write: bool, down_fused: bool }{
        .{ .m_pf = 17, .bm_up = 16, .with_write = false, .down_fused = false },
        .{ .m_pf = 64, .bm_up = 16, .with_write = true, .down_fused = false },
        .{ .m_pf = 64, .bm_up = 32, .with_write = false, .down_fused = false },
        .{ .m_pf = 77, .bm_up = 32, .with_write = true, .down_fused = false },
        .{ .m_pf = 256, .bm_up = 32, .with_write = true, .down_fused = true },
        .{ .m_pf = 1024, .bm_up = 32, .with_write = true, .down_fused = true },
        .{ .m_pf = 1024, .bm_up = 64, .with_write = true, .down_fused = true },
        .{ .m_pf = 8192, .bm_up = 32, .with_write = true, .down_fused = true },
    }) |tc| {
        const m_pf = tc.m_pf;
        const blk_cfg = tnx_root.blockConfigFor(fmt_dn, m_pf, low, k_w).?;
        const h0 = try makeBf(alloc, 0x550 + @as(u64, @intCast(m_pf)), &.{ 1, m_pf, k_w }, 0.3, st);
        defer _ = mlx.mlx_array_free(h0);
        const pout = try makeBf(alloc, 0x650 + @as(u64, @intCast(m_pf)), &.{ 1, m_pf, hidden }, 0.25, st);
        defer _ = mlx.mlx_array_free(pout);
        const pinj = try makeBf(alloc, 0x750 + @as(u64, @intCast(m_pf)), &.{ 1, m_pf, hc, 1 }, 0.5, st);
        defer _ = mlx.mlx_array_free(pinj);

        var nq = try hcNormQuantPrefillNoN4(h0, nw, iw_t, if (tc.with_write) pout else null, if (tc.with_write) pinj else null, hc, hidden, m_pf, eps, st);
        defer nq.deinit();
        const h_cur = if (tc.with_write) nq.h_next else h0;
        var sq_ref = if (tc.down_fused)
            try hcDownSiluQuantRfPrefill(nq.xq, nq.xs, q_dn.q, q_dn.s, k_w, m_pf, st)
        else blk_dn: {
            const dn_ref = try tnx_root.gemmI8Block(nq.xq, q_dn.q, nq.xs, q_dn.s, blk_cfg, .bfloat16, st);
            defer _ = mlx.mlx_array_free(dn_ref);
            break :blk_dn try hcSiluQuantRf(dn_ref, m_pf, st);
        };
        defer sq_ref.deinit();

        const mix_ref = try hcUpMixPrefillFromH(sq_ref.act_q, sq_ref.act_s, q_up.q, q_up.s, h_cur, nw, nq.inv_rms, hc, hidden, m_pf, st);
        defer _ = mlx.mlx_array_free(mix_ref);
        var mix_ref_2d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mix_ref_2d);
        try mlx.check(mlx.mlx_reshape(&mix_ref_2d, mix_ref, &.{ m_pf, hidden }, 2, st));
        var q_ref = try tnx_root.quantizeI8(mix_ref_2d, fmt_mix, .x, st);
        defer q_ref.deinit();

        var umq = try hcUpMixQuantPrefillFromHWithBm(sq_ref.act_q, sq_ref.act_s, q_up.q, q_up.s, h_cur, nw, nq.inv_rms, hc, hidden, m_pf, tc.bm_up, st);
        defer umq.deinit();

        const ev = mlx.mlx_vector_array_new_data(&.{ umq.mixed, mix_ref, umq.xs, q_ref.s }, 4);
        defer _ = mlx.mlx_vector_array_free(ev);
        try mlx.check(mlx.mlx_eval(ev));

        const xq_got = try readI8AsI32(alloc, umq.xq, @intCast(m_pf * hidden), st);
        defer alloc.free(xq_got);
        const xq_ref = try readI8AsI32(alloc, q_ref.q, @intCast(m_pf * hidden), st);
        defer alloc.free(xq_ref);

        var max_mix_diff: f64 = 0;
        var dot_m: f64 = 0;
        var na_m: f64 = 0;
        var nb_m: f64 = 0;
        var has_nonfinite = false;
        for (0..@intCast(m_pf * hidden)) |i| {
            const a = arrays.outAt(umq.mixed, .bfloat16, i);
            const b = arrays.outAt(mix_ref, .bfloat16, i);
            if (!std.math.isFinite(a) or !std.math.isFinite(b)) has_nonfinite = true;
            max_mix_diff = @max(max_mix_diff, @abs(a - b));
            dot_m += a * b;
            na_m += a * a;
            nb_m += b * b;
        }
        const cos_m = dot_m / (@sqrt(na_m * nb_m) + 1e-30);

        var max_s_diff: f64 = 0;
        for (0..@intCast(nb_mix * m_pf)) |i| {
            const sa = arrays.outAt(umq.xs, .float32, i);
            const sb = arrays.outAt(q_ref.s, .float32, i);
            if (!std.math.isFinite(sa) or !std.math.isFinite(sb)) has_nonfinite = true;
            max_s_diff = @max(max_s_diff, @abs(sa - sb));
        }

        var dot_q: f64 = 0;
        var na_q: f64 = 0;
        var nb_q: f64 = 0;
        var code_mismatches: usize = 0;
        for (0..@intCast(nb_mix)) |g_i| {
            for (0..@intCast(m_pf)) |r_i| {
                const sa = arrays.outAt(umq.xs, .float32, g_i * @as(usize, @intCast(m_pf)) + r_i);
                const sb = arrays.outAt(q_ref.s, .float32, g_i * @as(usize, @intCast(m_pf)) + r_i);
                for (0..256) |k_i| {
                    const col_i = g_i * 256 + k_i;
                    const idx_q = r_i * @as(usize, @intCast(hidden)) + col_i;
                    if (xq_got[idx_q] != xq_ref[idx_q]) code_mismatches += 1;
                    const va = @as(f64, @floatFromInt(xq_got[idx_q])) * sa;
                    const vb = @as(f64, @floatFromInt(xq_ref[idx_q])) * sb;
                    dot_q += va * vb;
                    na_q += va * va;
                    nb_q += vb * vb;
                }
            }
        }
        const cos_q = dot_q / (@sqrt(na_q * nb_q) + 1e-30);
        if (has_nonfinite or !std.math.isFinite(cos_m) or !std.math.isFinite(cos_q) or cos_m < 0.99999 or max_mix_diff > 2e-2 or cos_q < 0.99999 or max_s_diff > 1e-3) {
            std.debug.print("hint8_hc up-mix quant parity M={d} bm={d} write={any}: nonfin={any} cos_m={d:.6} mix_diff={e:.3} cos_q={d:.6} s_diff={e:.3} mismatches={d} -> FAIL\n", .{
                m_pf, tc.bm_up, tc.with_write, has_nonfinite, cos_m, max_mix_diff, cos_q, max_s_diff, code_mismatches,
            });
            return error.ParityTestFailed;
        }
    }
    std.debug.print("gpu-nax hint8_hc: prefill up-mix+quant (HC_MODE=6 QUANT_OUT=1 BM=16/32, M=17/64/77) parity -> ok\n", .{});

    // Decode 2-launch HC_MODE == 8 (hcNormRotDownWithNsg NSG=2/4/8) + HC_MODE == 3 (NSG=4/8) parity at M=1,3,4
    for ([_]c_int{ 1, 3, 4 }) |m_dec| {
        for ([_]bool{ false, true }) |with_write| {
            for ([_]c_int{ 4, 8, 2 }) |nsg_t| {
                const h0 = try makeBf(alloc, 0x220 + @as(u64, @intCast(m_dec)), &.{ 1, m_dec, k_w }, 0.3, st);
                defer _ = mlx.mlx_array_free(h0);
                const pout = try makeBf(alloc, 0x320 + @as(u64, @intCast(m_dec)), &.{ 1, m_dec, hidden }, 0.25, st);
                defer _ = mlx.mlx_array_free(pout);
                const pinj = try makeBf(alloc, 0x420 + @as(u64, @intCast(m_dec)), &.{ 1, m_dec, hc, 1 }, 0.5, st);
                defer _ = mlx.mlx_array_free(pinj);

                var nd = try hcNormRotDownWithNsg(h0, nw, q_dn.q, q_dn.s, iw_t, if (with_write) pout else null, if (with_write) pinj else null, hc, hidden, low, m_dec, eps, nsg_t, st);
                defer nd.deinit();
                const l2_nsg: c_int = if (nsg_t == 4) 4 else 8;
                var um = try hcSiluRotUpMix2WithInjNsg(nd.down_part, q_up.q, q_up.s, nd.n4, nd.inj_part, hc, hidden, m_dec, l2_nsg, st);
                defer um.deinit();

                var nr = try hcNormRot(h0, nw, iw_t, if (with_write) pout else null, if (with_write) pinj else null, hc, hidden, m_dec, eps, .float32, st);
                defer nr.deinit();
                const dn_ref = try hint8_gemv.gemvHint8PreRotatedWithOptsNsg(nr.n_rot, q_dn.q, q_dn.s, .bfloat16, 2, st);
                defer _ = mlx.mlx_array_free(dn_ref);
                const mix_ref = try hcSiluRotUpMix(dn_ref, q_up.q, q_up.s, nr.n4, hc, hidden, m_dec, st);
                defer _ = mlx.mlx_array_free(mix_ref);

                const ev = mlx.mlx_vector_array_new_data(&.{ um.mixed, mix_ref, um.inj, nr.inj }, 4);
                defer _ = mlx.mlx_vector_array_free(ev);
                try mlx.check(mlx.mlx_eval(ev));

                var dot_m: f64 = 0;
                var na_m: f64 = 0;
                var nb_m: f64 = 0;
                var has_nonfinite = false;
                for (0..@intCast(m_dec * hidden)) |i| {
                    const a: f64 = arrays.outAt(um.mixed, .bfloat16, i);
                    const b: f64 = arrays.outAt(mix_ref, .bfloat16, i);
                    if (!std.math.isFinite(a) or !std.math.isFinite(b)) has_nonfinite = true;
                    dot_m += a * b;
                    na_m += a * a;
                    nb_m += b * b;
                }
                const cos_m = dot_m / (@sqrt(na_m * nb_m) + 1e-30);
                var max_inj_diff: f64 = 0;
                for (0..@intCast(m_dec * hc)) |i| {
                    const ia = arrays.outAt(um.inj, .bfloat16, i);
                    const ib = arrays.outAt(nr.inj, .bfloat16, i);
                    if (!std.math.isFinite(ia) or !std.math.isFinite(ib)) has_nonfinite = true;
                    max_inj_diff = @max(max_inj_diff, @abs(ia - ib));
                }
                if (has_nonfinite or !std.math.isFinite(cos_m) or cos_m <= 0.9999 or max_inj_diff > 2e-2) {
                    std.debug.print("hint8_hc 2-launch L1/L2 parity M={d} write={any} nsg1={d} nsg2={d}: nonfin={any} cos={d:.6} inj_diff={e:.3} -> FAIL\n", .{ m_dec, with_write, nsg_t, l2_nsg, has_nonfinite, cos_m, max_inj_diff });
                    return error.ParityTestFailed;
                }
            }
        }
    }
    std.debug.print("gpu-nax hint8_hc: 2-launch L1/L2 decode (HC_MODE=8 NSG=2/4/8, HC_MODE=3 NSG=4/8, M=1,3,4) parity -> ok\n", .{});

    // Decode 2-launch HC_MODE == 8 Split-K & ROWS_SG parity (KSPLIT=1/2/4, NSG=1/4/8, ROWS_SG=1/2, M=1,3,4)
    for ([_]c_int{ 1, 3, 4 }) |m_dec| {
        const h0 = try makeBf(alloc, 0x240 + @as(u64, @intCast(m_dec)), &.{ 1, m_dec, k_w }, 0.3, st);
        defer _ = mlx.mlx_array_free(h0);
        const pout = try makeBf(alloc, 0x340 + @as(u64, @intCast(m_dec)), &.{ 1, m_dec, hidden }, 0.25, st);
        defer _ = mlx.mlx_array_free(pout);
        const pinj = try makeBf(alloc, 0x440 + @as(u64, @intCast(m_dec)), &.{ 1, m_dec, hc, 1 }, 0.5, st);
        defer _ = mlx.mlx_array_free(pinj);

        var nr_ref = try hcNormRot(h0, nw, iw_t, pout, pinj, hc, hidden, m_dec, eps, .float32, st);
        defer nr_ref.deinit();
        const dn_ref = try hint8_gemv.gemvHint8PreRotatedWithOptsNsg(nr_ref.n_rot, q_dn.q, q_dn.s, .bfloat16, 2, st);
        defer _ = mlx.mlx_array_free(dn_ref);
        const mix_ref = try hcSiluRotUpMix(dn_ref, q_up.q, q_up.s, nr_ref.n4, hc, hidden, m_dec, st);
        defer _ = mlx.mlx_array_free(mix_ref);

        for ([_]struct { nsg: c_int, rsg: c_int, ks: c_int }{
            .{ .nsg = 8, .rsg = 1, .ks = 1 },
            .{ .nsg = 4, .rsg = 2, .ks = 2 },
            .{ .nsg = 8, .rsg = 1, .ks = 2 },
            .{ .nsg = 4, .rsg = 2, .ks = 4 },
            .{ .nsg = 1, .rsg = 2, .ks = 1 },
        }) |l1c| {
            var nd = try hcNormRotDownWithCfg(h0, nw, q_dn.q, q_dn.s, iw_t, pout, pinj, hc, hidden, low, m_dec, eps, l1c.nsg, l1c.rsg, l1c.ks, st);
            defer nd.deinit();
            var um = try hcSiluRotUpMix2WithInj(nd.down_part, q_up.q, q_up.s, nd.n4, nd.inj_part, hc, hidden, m_dec, st);
            defer um.deinit();

            const ev = mlx.mlx_vector_array_new_data(&.{ um.mixed, mix_ref, um.inj, nr_ref.inj }, 4);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));

            var dot_m: f64 = 0;
            var na_m: f64 = 0;
            var nb_m: f64 = 0;
            var has_nonfinite = false;
            for (0..@intCast(m_dec * hidden)) |i| {
                const a: f64 = arrays.outAt(um.mixed, .bfloat16, i);
                const b: f64 = arrays.outAt(mix_ref, .bfloat16, i);
                if (!std.math.isFinite(a) or !std.math.isFinite(b)) has_nonfinite = true;
                dot_m += a * b;
                na_m += a * a;
                nb_m += b * b;
            }
            const cos_m = dot_m / (@sqrt(na_m * nb_m) + 1e-30);
            if (has_nonfinite or !std.math.isFinite(cos_m) or cos_m <= 0.9999) {
                std.debug.print("hint8_hc Split-K L1 parity M={d} nsg={d} rsg={d} ks={d}: nonfin={any} cos={d:.6} -> FAIL\n", .{ m_dec, l1c.nsg, l1c.rsg, l1c.ks, has_nonfinite, cos_m });
                return error.ParityTestFailed;
            }
        }
    }
    std.debug.print("gpu-nax hint8_hc: 2-launch L1 Split-K/ROWS_SG parity (KSPLIT=1/2/4, NSG=1/4/8, M=1,3,4) -> ok\n", .{});

    // JHS HC_MODE == 3 (UP_JHS=1) & HC_MODE == 12 (`hcUpMixJhsOnly` up_jhs=false/true) parity at M=1,3
    {
        var uq3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(uq3);
        try mlx.check(mlx.mlx_reshape(&uq3, q_up.q, &.{ hc, hidden, low }, 3, st));
        var uq3_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(uq3_t);
        try mlx.check(mlx.mlx_transpose_axes(&uq3_t, uq3, &.{ 1, 0, 2 }, 3, st));
        var uq_jhs_3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(uq_jhs_3);
        try mlx.check(mlx.mlx_contiguous(&uq_jhs_3, uq3_t, true, st));
        var uq_jhs = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(uq_jhs);
        try mlx.check(mlx.mlx_reshape(&uq_jhs, uq_jhs_3, &.{ k_w, low }, 2, st));

        var us2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(us2);
        try mlx.check(mlx.mlx_reshape(&us2, q_up.s, &.{ hc, hidden }, 2, st));
        var us2_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(us2_t);
        try mlx.check(mlx.mlx_transpose(&us2_t, us2, st));
        var us_jhs_2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(us_jhs_2);
        try mlx.check(mlx.mlx_contiguous(&us_jhs_2, us2_t, true, st));
        var us_jhs = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(us_jhs);
        try mlx.check(mlx.mlx_reshape(&us_jhs, us_jhs_2, &.{k_w}, 1, st));

        for ([_]c_int{ 1, 3 }) |m_jhs| {
            const h0 = try makeBf(alloc, 0x260 + @as(u64, @intCast(m_jhs)), &.{ 1, m_jhs, k_w }, 0.3, st);
            defer _ = mlx.mlx_array_free(h0);
            var nd = try hcNormRotDown(h0, nw, q_dn.q, q_dn.s, iw_t, null, null, hc, hidden, low, m_jhs, eps, st);
            defer nd.deinit();
            var um_ref = try hcSiluRotUpMix2WithInj(nd.down_part, q_up.q, q_up.s, nd.n4, nd.inj_part, hc, hidden, m_jhs, st);
            defer um_ref.deinit();
            var um_jhs = try hcSiluRotUpMix2JhsWithInj(nd.down_part, uq_jhs, us_jhs, nd.n4, nd.inj_part, hc, hidden, m_jhs, st);
            defer um_jhs.deinit();
            var sr = try hcSiluRotOnly(nd.down_part, nd.inj_part, hc, m_jhs, true, st);
            defer sr.deinit();
            const mix_12_nojhs = try hcUpMixJhsOnly(sr.act_rot, q_up.q, q_up.s, nd.n4, hc, hidden, m_jhs, false, st);
            defer _ = mlx.mlx_array_free(mix_12_nojhs);
            const mix_12_jhs = try hcUpMixJhsOnly(sr.act_rot, uq_jhs, us_jhs, nd.n4, hc, hidden, m_jhs, true, st);
            defer _ = mlx.mlx_array_free(mix_12_jhs);

            const ev = mlx.mlx_vector_array_new_data(&.{ um_ref.mixed, um_jhs.mixed, mix_12_nojhs, mix_12_jhs }, 4);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));

            for ([_]mlx.mlx_array{ um_jhs.mixed, mix_12_nojhs, mix_12_jhs }, 0..) |cand, ci| {
                var dot_c: f64 = 0;
                var na_c: f64 = 0;
                var nb_c: f64 = 0;
                var has_nonfinite = false;
                for (0..@intCast(m_jhs * hidden)) |i| {
                    const a: f64 = arrays.outAt(cand, .bfloat16, i);
                    const b: f64 = arrays.outAt(um_ref.mixed, .bfloat16, i);
                    if (!std.math.isFinite(a) or !std.math.isFinite(b)) has_nonfinite = true;
                    dot_c += a * b;
                    na_c += a * a;
                    nb_c += b * b;
                }
                const cos_c = dot_c / (@sqrt(na_c * nb_c) + 1e-30);
                if (has_nonfinite or !std.math.isFinite(cos_c) or cos_c <= 0.9999) {
                    std.debug.print("hint8_hc JHS/MODE12 parity M={d} case={d}: nonfin={any} cos={d:.6} -> FAIL\n", .{ m_jhs, ci, has_nonfinite, cos_c });
                    return error.ParityTestFailed;
                }
            }
        }
        std.debug.print("gpu-nax hint8_hc: JHS HC_MODE=3 & HC_MODE=12 parity (M=1,3) -> ok\n", .{});

        // 2-launch HC_MODE=8 + HC_MODE=3 (JHS + inj) concurrency parity at M=20,24,32 (with & without write-fold) vs 2x M<=16 slices
        for ([_]c_int{ 20, 24, 32 }) |m_conc| {
            const half_m: c_int = @divExact(m_conc, 2);
            const st3_h = [_]c_int{ 1, 1, 1 };
            for ([_]bool{ false, true }) |with_write| {
                const h0 = try makeBf(alloc, 0x360 + @as(u64, @intCast(m_conc)), &.{ 1, m_conc, k_w }, 0.3, st);
                defer _ = mlx.mlx_array_free(h0);
                const pout = try makeBf(alloc, 0x460 + @as(u64, @intCast(m_conc)), &.{ 1, m_conc, hidden }, 0.25, st);
                defer _ = mlx.mlx_array_free(pout);
                const pinj = try makeBf(alloc, 0x560 + @as(u64, @intCast(m_conc)), &.{ 1, m_conc, hc, 1 }, 0.5, st);
                defer _ = mlx.mlx_array_free(pinj);

                var nd = try hcNormRotDown(h0, nw, q_dn.q, q_dn.s, iw_t, if (with_write) pout else null, if (with_write) pinj else null, hc, hidden, low, m_conc, eps, st);
                defer nd.deinit();
                var um = try hcSiluRotUpMix2JhsWithInj(nd.down_part, uq_jhs, us_jhs, nd.n4, nd.inj_part, hc, hidden, m_conc, st);
                defer um.deinit();

                var mix_slices: [2]mlx.mlx_array = undefined;
                var inj_slices: [2]mlx.mlx_array = undefined;
                for (0..2) |si| {
                    const m_lo: c_int = @as(c_int, @intCast(si)) * half_m;
                    const m_hi: c_int = m_lo + half_m;
                    var h_sl = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(h_sl);
                    try mlx.check(mlx.mlx_slice(&h_sl, h0, &.{ 0, m_lo, 0 }, 3, &.{ 1, m_hi, k_w }, 3, &st3_h, 3, st));
                    var h_slc = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(h_slc);
                    try mlx.check(mlx.mlx_contiguous(&h_slc, h_sl, false, st));

                    var po_slc = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(po_slc);
                    var pi_slc = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(pi_slc);
                    if (with_write) {
                        var po_sl = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(po_sl);
                        try mlx.check(mlx.mlx_slice(&po_sl, pout, &.{ 0, m_lo, 0 }, 3, &.{ 1, m_hi, hidden }, 3, &st3_h, 3, st));
                        try mlx.check(mlx.mlx_contiguous(&po_slc, po_sl, false, st));

                        var pi_sl = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(pi_sl);
                        try mlx.check(mlx.mlx_slice(&pi_sl, pinj, &.{ 0, m_lo, 0, 0 }, 4, &.{ 1, m_hi, hc, 1 }, 4, &.{ 1, 1, 1, 1 }, 4, st));
                        try mlx.check(mlx.mlx_contiguous(&pi_slc, pi_sl, false, st));
                    }

                    var nd_r = try hcNormRotDown(h_slc, nw, q_dn.q, q_dn.s, iw_t, if (with_write) po_slc else null, if (with_write) pi_slc else null, hc, hidden, low, half_m, eps, st);
                    defer nd_r.deinit();
                    var um_r = try hcSiluRotUpMix2JhsWithInj(nd_r.down_part, uq_jhs, us_jhs, nd_r.n4, nd_r.inj_part, hc, hidden, half_m, st);
                    defer um_r.deinit();
                    mix_slices[si] = um_r.mixed;
                    um_r.mixed = .{ .ctx = null };
                    inj_slices[si] = um_r.inj;
                    um_r.inj = .{ .ctx = null };
                }
                defer for (0..2) |si| {
                    _ = mlx.mlx_array_free(mix_slices[si]);
                    _ = mlx.mlx_array_free(inj_slices[si]);
                };

                const mix_v = mlx.mlx_vector_array_new_data(&mix_slices, 2);
                defer _ = mlx.mlx_vector_array_free(mix_v);
                var mix_ref = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(mix_ref);
                try mlx.check(mlx.mlx_concatenate_axis(&mix_ref, mix_v, 1, st));

                const inj_v = mlx.mlx_vector_array_new_data(&inj_slices, 2);
                defer _ = mlx.mlx_vector_array_free(inj_v);
                var inj_ref = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(inj_ref);
                try mlx.check(mlx.mlx_concatenate_axis(&inj_ref, inj_v, 1, st));

                const ev = mlx.mlx_vector_array_new_data(&.{ um.mixed, mix_ref, um.inj, inj_ref }, 4);
                defer _ = mlx.mlx_vector_array_free(ev);
                try mlx.check(mlx.mlx_eval(ev));

                var max_diff: f64 = 0;
                var has_nonfinite = false;
                for (0..@intCast(m_conc * hidden)) |i| {
                    const a: f64 = arrays.outAt(um.mixed, .bfloat16, i);
                    const b: f64 = arrays.outAt(mix_ref, .bfloat16, i);
                    if (!std.math.isFinite(a) or !std.math.isFinite(b)) has_nonfinite = true;
                    max_diff = @max(max_diff, @abs(a - b));
                }
                for (0..@intCast(m_conc * hc)) |i| {
                    const ia = arrays.outAt(um.inj, .bfloat16, i);
                    const ib = arrays.outAt(inj_ref, .bfloat16, i);
                    if (!std.math.isFinite(ia) or !std.math.isFinite(ib)) has_nonfinite = true;
                    max_diff = @max(max_diff, @abs(ia - ib));
                }
                if (has_nonfinite or max_diff > 0.0) {
                    std.debug.print("hint8_hc M={d} write={any} 2-launch conc parity: nonfin={any} max_diff={e:.3} -> FAIL\n", .{ m_conc, with_write, has_nonfinite, max_diff });
                    return error.ParityTestFailed;
                }
            }
        }
        std.debug.print("gpu-nax hint8_hc: 2-launch HC_MODE=8+3 JHS conc parity (M=20,24,32, max_diff=0.0) -> ok\n", .{});

        // HC_SPLIT=1 (3L_par / split L1+L2: hcNormRotPar + hcDownGemv + hcSiluRotOnly + hcUpMixJhsOnly) parity at M=1,3
        for ([_]c_int{ 1, 3 }) |m_sp| {
            for ([_]bool{ false, true }) |with_write| {
                for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |rot_dt| {
                    const h0 = try makeBf(alloc, 0x280 + @as(u64, @intCast(m_sp)), &.{ 1, m_sp, k_w }, 0.3, st);
                    defer _ = mlx.mlx_array_free(h0);
                    const pout = try makeBf(alloc, 0x380 + @as(u64, @intCast(m_sp)), &.{ 1, m_sp, hidden }, 0.25, st);
                    defer _ = mlx.mlx_array_free(pout);
                    const pinj = try makeBf(alloc, 0x480 + @as(u64, @intCast(m_sp)), &.{ 1, m_sp, hc, 1 }, 0.5, st);
                    defer _ = mlx.mlx_array_free(pinj);

                    var nrp = try hcNormRotPar(h0, nw, iw_t, if (with_write) pout else null, if (with_write) pinj else null, hc, hidden, m_sp, eps, rot_dt, st);
                    defer nrp.deinit();
                    const dn_sp = try hcDownGemv(nrp.n_rot, q_dn.q, q_dn.s, k_w, low, m_sp, st);
                    defer _ = mlx.mlx_array_free(dn_sp);
                    var sr_sp = try hcSiluRotOnly(dn_sp, nrp.inj_part, hc, m_sp, false, st);
                    defer sr_sp.deinit();
                    const mix_sp = try hcUpMixJhsOnly(sr_sp.act_rot, uq_jhs, us_jhs, nrp.n4, hc, hidden, m_sp, true, st);
                    defer _ = mlx.mlx_array_free(mix_sp);

                    var nr_ref = try hcNormRot(h0, nw, iw_t, if (with_write) pout else null, if (with_write) pinj else null, hc, hidden, m_sp, eps, .float32, st);
                    defer nr_ref.deinit();
                    const dn_ref = try hint8_gemv.gemvHint8PreRotatedWithOptsNsg(nr_ref.n_rot, q_dn.q, q_dn.s, .bfloat16, 2, st);
                    defer _ = mlx.mlx_array_free(dn_ref);
                    const mix_ref = try hcSiluRotUpMix(dn_ref, q_up.q, q_up.s, nr_ref.n4, hc, hidden, m_sp, st);
                    defer _ = mlx.mlx_array_free(mix_ref);

                    const ev = mlx.mlx_vector_array_new_data(&.{ mix_sp, mix_ref, sr_sp.inj, nr_ref.inj }, 4);
                    defer _ = mlx.mlx_vector_array_free(ev);
                    try mlx.check(mlx.mlx_eval(ev));

                    var dot_s: f64 = 0;
                    var na_s: f64 = 0;
                    var nb_s: f64 = 0;
                    var has_nonfinite = false;
                    for (0..@intCast(m_sp * hidden)) |i| {
                        const a: f64 = arrays.outAt(mix_sp, .bfloat16, i);
                        const b: f64 = arrays.outAt(mix_ref, .bfloat16, i);
                        if (!std.math.isFinite(a) or !std.math.isFinite(b)) has_nonfinite = true;
                        dot_s += a * b;
                        na_s += a * a;
                        nb_s += b * b;
                    }
                    const cos_s = dot_s / (@sqrt(na_s * nb_s) + 1e-30);
                    var max_inj_diff: f64 = 0;
                    for (0..@intCast(m_sp * hc)) |i| {
                        const ia = arrays.outAt(sr_sp.inj, .bfloat16, i);
                        const ib = arrays.outAt(nr_ref.inj, .bfloat16, i);
                        if (!std.math.isFinite(ia) or !std.math.isFinite(ib)) has_nonfinite = true;
                        max_inj_diff = @max(max_inj_diff, @abs(ia - ib));
                    }
                    if (has_nonfinite or !std.math.isFinite(cos_s) or cos_s <= 0.9999 or max_inj_diff > 2e-2) {
                        std.debug.print("hint8_hc HC_SPLIT=1 parity M={d} write={any} rot_dt={s}: nonfin={any} cos={d:.6} inj_diff={e:.3} -> FAIL\n", .{ m_sp, with_write, @tagName(rot_dt), has_nonfinite, cos_s, max_inj_diff });
                        return error.ParityTestFailed;
                    }
                }
            }
        }
        std.debug.print("gpu-nax hint8_hc: HC_SPLIT=1 (3L_par: hcNormRotPar + hcDownGemv + hcSiluRotOnly + hcUpMixJhsOnly, M=1,3) parity -> ok\n", .{});
    }

    const run_hc_bench = (if (std.c.getenv("QWEN4_ROOFLINE")) |rf| rf[0] == '1' else false) or
        (if (std.c.getenv("TNX_HC_BENCH")) |hb| hb[0] == '1' else false);
    if (run_hc_bench) {
        {
            const m_bench: c_int = 8192;
            const blk_cfg_b = tnx_root.blockConfigFor(fmt_dn, m_bench, low, k_w).?;
            const h_b = try makeBf(alloc, 0x999, &.{ 1, m_bench, k_w }, 0.3, st);
            defer _ = mlx.mlx_array_free(h_b);
            var nq_b = try hcNormQuantPrefillNoN4(h_b, nw, iw_t, null, null, hc, hidden, m_bench, eps, st);
            defer nq_b.deinit();
            try mlx.check(mlx.mlx_array_eval(nq_b.xq));
            try mlx.check(mlx.mlx_array_eval(nq_b.xs));
            try mlx.check(mlx.mlx_array_eval(nq_b.inv_rms));

            const nowMs = struct {
                fn get() f64 {
                    var ts: std.c.timespec = undefined;
                    _ = std.c.clock_gettime(.MONOTONIC, &ts);
                    return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) / 1_000_000.0;
                }
            }.get;

            const po_b = try makeBf(alloc, 0x998, &.{ 1, m_bench, hidden }, 0.25, st);
            defer _ = mlx.mlx_array_free(po_b);
            const pi_b = try makeBf(alloc, 0x997, &.{ 1, m_bench, hc, 1 }, 0.5, st);
            defer _ = mlx.mlx_array_free(pi_b);
            try mlx.check(mlx.mlx_array_eval(h_b));
            try mlx.check(mlx.mlx_array_eval(po_b));
            try mlx.check(mlx.mlx_array_eval(pi_b));

            const iters: usize = 10;
            for (0..3) |_| {
                var nqw = try hcNormQuantPrefillNoN4(h_b, nw, iw_t, po_b, pi_b, hc, hidden, m_bench, eps, st);
                const evn = mlx.mlx_vector_array_new_data(&.{ nqw.h_next, nqw.inv_rms, nqw.xq, nqw.xs, nqw.inj }, 5);
                try mlx.check(mlx.mlx_eval(evn));
                _ = mlx.mlx_vector_array_free(evn);
                nqw.deinit();
            }
            const t_nq = nowMs();
            for (0..iters) |_| {
                var nqw = try hcNormQuantPrefillNoN4(h_b, nw, iw_t, po_b, pi_b, hc, hidden, m_bench, eps, st);
                const evn = mlx.mlx_vector_array_new_data(&.{ nqw.h_next, nqw.inv_rms, nqw.xq, nqw.xs, nqw.inj }, 5);
                try mlx.check(mlx.mlx_eval(evn));
                _ = mlx.mlx_vector_array_free(evn);
                nqw.deinit();
            }
            const nq_ms = (nowMs() - t_nq) / @as(f64, @floatFromInt(iters));

            // Warmup + measure unfused down vs fused down (BM=32 & BM=64) + up_32x128 vs up_64x128
            for (0..3) |_| {
                const d0 = try tnx_root.gemmI8Block(nq_b.xq, q_dn.q, nq_b.xs, q_dn.s, blk_cfg_b, .bfloat16, st);
                var s0 = try hcSiluQuantRf(d0, m_bench, st);
                const ev0 = mlx.mlx_vector_array_new_data(&.{ s0.act_q, s0.act_s }, 2);
                try mlx.check(mlx.mlx_eval(ev0));
                _ = mlx.mlx_vector_array_free(ev0);
                s0.deinit();
                _ = mlx.mlx_array_free(d0);
            }
            const t0 = nowMs();
            for (0..iters) |_| {
                const d0 = try tnx_root.gemmI8Block(nq_b.xq, q_dn.q, nq_b.xs, q_dn.s, blk_cfg_b, .bfloat16, st);
                var s0 = try hcSiluQuantRf(d0, m_bench, st);
                const ev0 = mlx.mlx_vector_array_new_data(&.{ s0.act_q, s0.act_s }, 2);
                try mlx.check(mlx.mlx_eval(ev0));
                _ = mlx.mlx_vector_array_free(ev0);
                s0.deinit();
                _ = mlx.mlx_array_free(d0);
            }
            const unfused_dn_ms = (nowMs() - t0) / @as(f64, @floatFromInt(iters));

            for (0..3) |_| {
                var s1 = try hcDownSiluQuantRfPrefillWithBm(nq_b.xq, nq_b.xs, q_dn.q, q_dn.s, k_w, m_bench, 32, st);
                const ev1 = mlx.mlx_vector_array_new_data(&.{ s1.act_q, s1.act_s }, 2);
                try mlx.check(mlx.mlx_eval(ev1));
                _ = mlx.mlx_vector_array_free(ev1);
                s1.deinit();
            }
            const t1 = nowMs();
            for (0..iters) |_| {
                var s1 = try hcDownSiluQuantRfPrefillWithBm(nq_b.xq, nq_b.xs, q_dn.q, q_dn.s, k_w, m_bench, 32, st);
                const ev1 = mlx.mlx_vector_array_new_data(&.{ s1.act_q, s1.act_s }, 2);
                try mlx.check(mlx.mlx_eval(ev1));
                _ = mlx.mlx_vector_array_free(ev1);
                s1.deinit();
            }
            const fused_dn_bm32_ms = (nowMs() - t1) / @as(f64, @floatFromInt(iters));

            for (0..3) |_| {
                var s2 = try hcDownSiluQuantRfPrefillWithBm(nq_b.xq, nq_b.xs, q_dn.q, q_dn.s, k_w, m_bench, 64, st);
                const ev2 = mlx.mlx_vector_array_new_data(&.{ s2.act_q, s2.act_s }, 2);
                try mlx.check(mlx.mlx_eval(ev2));
                _ = mlx.mlx_vector_array_free(ev2);
                s2.deinit();
            }
            const t1b = nowMs();
            for (0..iters) |_| {
                var s2 = try hcDownSiluQuantRfPrefillWithBm(nq_b.xq, nq_b.xs, q_dn.q, q_dn.s, k_w, m_bench, 64, st);
                const ev2 = mlx.mlx_vector_array_new_data(&.{ s2.act_q, s2.act_s }, 2);
                try mlx.check(mlx.mlx_eval(ev2));
                _ = mlx.mlx_vector_array_free(ev2);
                s2.deinit();
            }
            const fused_dn_bm64_ms = (nowMs() - t1b) / @as(f64, @floatFromInt(iters));

            var fused_dn_bm128_ms: f64 = 0.0;
            if (hcDownV2Enabled()) {
                for (0..3) |_| {
                    var s3 = try hcDownSiluQuantRfPrefillWithBm(nq_b.xq, nq_b.xs, q_dn.q, q_dn.s, k_w, m_bench, 128, st);
                    const ev3 = mlx.mlx_vector_array_new_data(&.{ s3.act_q, s3.act_s }, 2);
                    try mlx.check(mlx.mlx_eval(ev3));
                    _ = mlx.mlx_vector_array_free(ev3);
                    s3.deinit();
                }
                const t1c = nowMs();
                for (0..iters) |_| {
                    var s3 = try hcDownSiluQuantRfPrefillWithBm(nq_b.xq, nq_b.xs, q_dn.q, q_dn.s, k_w, m_bench, 128, st);
                    const ev3 = mlx.mlx_vector_array_new_data(&.{ s3.act_q, s3.act_s }, 2);
                    try mlx.check(mlx.mlx_eval(ev3));
                    _ = mlx.mlx_vector_array_free(ev3);
                    s3.deinit();
                }
                fused_dn_bm128_ms = (nowMs() - t1c) / @as(f64, @floatFromInt(iters));
            }

            var sq_up = try hcDownSiluQuantRfPrefill(nq_b.xq, nq_b.xs, q_dn.q, q_dn.s, k_w, m_bench, st);
            defer sq_up.deinit();
            try mlx.check(mlx.mlx_array_eval(sq_up.act_q));
            try mlx.check(mlx.mlx_array_eval(sq_up.act_s));
            for (0..3) |_| {
                const m0 = try hcUpMixPrefillFromHWithCfg(sq_up.act_q, sq_up.act_s, q_up.q, q_up.s, h_b, nw, nq_b.inv_rms, hc, hidden, m_bench, 0, st);
                try mlx.check(mlx.mlx_array_eval(m0));
                _ = mlx.mlx_array_free(m0);
            }
            const t2 = nowMs();
            for (0..iters) |_| {
                const m0 = try hcUpMixPrefillFromHWithCfg(sq_up.act_q, sq_up.act_s, q_up.q, q_up.s, h_b, nw, nq_b.inv_rms, hc, hidden, m_bench, 0, st);
                try mlx.check(mlx.mlx_array_eval(m0));
                _ = mlx.mlx_array_free(m0);
            }
            const up_db2_ms = (nowMs() - t2) / @as(f64, @floatFromInt(iters));

            for (0..3) |_| {
                const m1 = try hcUpMixPrefillFromHWithCfg(sq_up.act_q, sq_up.act_s, q_up.q, q_up.s, h_b, nw, nq_b.inv_rms, hc, hidden, m_bench, 1, st);
                try mlx.check(mlx.mlx_array_eval(m1));
                _ = mlx.mlx_array_free(m1);
            }
            const t3 = nowMs();
            for (0..iters) |_| {
                const m1 = try hcUpMixPrefillFromHWithCfg(sq_up.act_q, sq_up.act_s, q_up.q, q_up.s, h_b, nw, nq_b.inv_rms, hc, hidden, m_bench, 1, st);
                try mlx.check(mlx.mlx_array_eval(m1));
                _ = mlx.mlx_array_free(m1);
            }
            const up_db1_ms = (nowMs() - t3) / @as(f64, @floatFromInt(iters));

            for (0..3) |_| {
                var uq0 = try hcUpMixQuantPrefillFromHWithBm(sq_up.act_q, sq_up.act_s, q_up.q, q_up.s, h_b, nw, nq_b.inv_rms, hc, hidden, m_bench, 16, st);
                const evq0 = mlx.mlx_vector_array_new_data(&.{ uq0.mixed, uq0.xq, uq0.xs }, 3);
                try mlx.check(mlx.mlx_eval(evq0));
                _ = mlx.mlx_vector_array_free(evq0);
                uq0.deinit();
            }
            const t4 = nowMs();
            for (0..iters) |_| {
                var uq0 = try hcUpMixQuantPrefillFromHWithBm(sq_up.act_q, sq_up.act_s, q_up.q, q_up.s, h_b, nw, nq_b.inv_rms, hc, hidden, m_bench, 16, st);
                const evq0 = mlx.mlx_vector_array_new_data(&.{ uq0.mixed, uq0.xq, uq0.xs }, 3);
                try mlx.check(mlx.mlx_eval(evq0));
                _ = mlx.mlx_vector_array_free(evq0);
                uq0.deinit();
            }
            const up_q16_ms = (nowMs() - t4) / @as(f64, @floatFromInt(iters));

            for (0..3) |_| {
                var uq1 = try hcUpMixQuantPrefillFromHWithBm(sq_up.act_q, sq_up.act_s, q_up.q, q_up.s, h_b, nw, nq_b.inv_rms, hc, hidden, m_bench, 32, st);
                const evq1 = mlx.mlx_vector_array_new_data(&.{ uq1.mixed, uq1.xq, uq1.xs }, 3);
                try mlx.check(mlx.mlx_eval(evq1));
                _ = mlx.mlx_vector_array_free(evq1);
                uq1.deinit();
            }
            const t5 = nowMs();
            for (0..iters) |_| {
                var uq1 = try hcUpMixQuantPrefillFromHWithBm(sq_up.act_q, sq_up.act_s, q_up.q, q_up.s, h_b, nw, nq_b.inv_rms, hc, hidden, m_bench, 32, st);
                const evq1 = mlx.mlx_vector_array_new_data(&.{ uq1.mixed, uq1.xq, uq1.xs }, 3);
                try mlx.check(mlx.mlx_eval(evq1));
                _ = mlx.mlx_vector_array_free(evq1);
                uq1.deinit();
            }
            const up_q32_ms = (nowMs() - t5) / @as(f64, @floatFromInt(iters));

            for (0..3) |_| {
                var uq2 = try hcUpMixQuantPrefillFromHWithBm(sq_up.act_q, sq_up.act_s, q_up.q, q_up.s, h_b, nw, nq_b.inv_rms, hc, hidden, m_bench, 64, st);
                const evq2 = mlx.mlx_vector_array_new_data(&.{ uq2.mixed, uq2.xq, uq2.xs }, 3);
                try mlx.check(mlx.mlx_eval(evq2));
                _ = mlx.mlx_vector_array_free(evq2);
                uq2.deinit();
            }
            const t6 = nowMs();
            for (0..iters) |_| {
                var uq2 = try hcUpMixQuantPrefillFromHWithBm(sq_up.act_q, sq_up.act_s, q_up.q, q_up.s, h_b, nw, nq_b.inv_rms, hc, hidden, m_bench, 64, st);
                const evq2 = mlx.mlx_vector_array_new_data(&.{ uq2.mixed, uq2.xq, uq2.xs }, 3);
                try mlx.check(mlx.mlx_eval(evq2));
                _ = mlx.mlx_vector_array_free(evq2);
                uq2.deinit();
            }
            const up_q64_ms = (nowMs() - t6) / @as(f64, @floatFromInt(iters));

            std.debug.print("QWEN4_ROOFLINE HC prefill (M={d}, K={d}, N_down=256): norm_quant={d:.3}ms down_unfused={d:.3}ms down_fused_bm32={d:.3}ms down_fused_bm64={d:.3}ms down_fused_bm128={d:.3}ms up_32x128={d:.3}ms up_64x128={d:.3}ms up_q16={d:.3}ms up_q32={d:.3}ms up_q64={d:.3}ms\n", .{
                m_bench, k_w, nq_ms, unfused_dn_ms, fused_dn_bm32_ms, fused_dn_bm64_ms, fused_dn_bm128_ms, up_db2_ms, up_db1_ms, up_q16_ms, up_q32_ms, up_q64_ms,
            });

            // Benchmark HC_MODE=15 baseline vs TNX_HC_MEGA_FAST / TNX_HC_MEGA_REGH & HC_MODE=6 TNX_HC_UP_FAST
            var mega_ms: [5]f64 = .{ 0, 0, 0, 0, 0 };
            for ([_]struct { bm: c_int, nsg: c_int, sk: c_int, mega_fast: bool, regh: bool }{
                .{ .bm = 32, .nsg = 8, .sk = 1, .mega_fast = false, .regh = false },
                .{ .bm = 16, .nsg = 8, .sk = 4, .mega_fast = true, .regh = false },
                .{ .bm = 16, .nsg = 8, .sk = 4, .mega_fast = true, .regh = true },
                .{ .bm = 16, .nsg = 16, .sk = 4, .mega_fast = true, .regh = true },
                .{ .bm = 32, .nsg = 8, .sk = 4, .mega_fast = true, .regh = false },
            }, 0..) |mc, mi| {
                for (0..3) |_| {
                    var md_b = try hcNormWriteDownSiluQuantRfPrefillImpl(h_b, nw, q_dn.q, q_dn.s, iw_t, po_b, pi_b, hc, hidden, m_bench, eps, mc.bm, mc.nsg, mc.sk, mc.mega_fast, mc.regh, st);
                    const evm = mlx.mlx_vector_array_new_data(&.{ md_b.h_next, md_b.inv_rms, md_b.act_q, md_b.act_s, md_b.inj }, 5);
                    try mlx.check(mlx.mlx_eval(evm));
                    _ = mlx.mlx_vector_array_free(evm);
                    md_b.deinit();
                }
                const t_md = nowMs();
                for (0..iters) |_| {
                    var md_b = try hcNormWriteDownSiluQuantRfPrefillImpl(h_b, nw, q_dn.q, q_dn.s, iw_t, po_b, pi_b, hc, hidden, m_bench, eps, mc.bm, mc.nsg, mc.sk, mc.mega_fast, mc.regh, st);
                    const evm = mlx.mlx_vector_array_new_data(&.{ md_b.h_next, md_b.inv_rms, md_b.act_q, md_b.act_s, md_b.inj }, 5);
                    try mlx.check(mlx.mlx_eval(evm));
                    _ = mlx.mlx_vector_array_free(evm);
                    md_b.deinit();
                }
                mega_ms[mi] = (nowMs() - t_md) / @as(f64, @floatFromInt(iters));
            }

            var up_fast_ms: [3]f64 = .{ 0, 0, 0 };
            for ([_]struct { cfg_sel: u8, mt: c_int }{
                .{ .cfg_sel = 0, .mt = 4 },
                .{ .cfg_sel = 1, .mt = 4 },
                .{ .cfg_sel = 2, .mt = 2 },
            }, 0..) |uc, ui| {
                for (0..3) |_| {
                    const mf = try hcUpMixPrefillFromHFastWithCfg(sq_up.act_q, sq_up.act_s, q_up.q, q_up.s, h_b, nw, nq_b.inv_rms, hc, hidden, m_bench, uc.cfg_sel, uc.mt, st);
                    try mlx.check(mlx.mlx_array_eval(mf));
                    _ = mlx.mlx_array_free(mf);
                }
                const t_uf = nowMs();
                for (0..iters) |_| {
                    const mf = try hcUpMixPrefillFromHFastWithCfg(sq_up.act_q, sq_up.act_s, q_up.q, q_up.s, h_b, nw, nq_b.inv_rms, hc, hidden, m_bench, uc.cfg_sel, uc.mt, st);
                    try mlx.check(mlx.mlx_array_eval(mf));
                    _ = mlx.mlx_array_free(mf);
                }
                up_fast_ms[ui] = (nowMs() - t_uf) / @as(f64, @floatFromInt(iters));
            }

            std.debug.print("QWEN4_ROOFLINE HC fast prefill (M={d}, K={d}): mega_base={d:.3}ms mega_fast_16sk4_nsg8={d:.3}ms mega_regh_16sk4_nsg8={d:.3}ms mega_regh_16sk4_nsg16={d:.3}ms mega_fast_32sk4={d:.3}ms | up_fast_16x256_mt4={d:.3}ms up_fast_16x128_db_mt4={d:.3}ms up_fast_32x256_mt2={d:.3}ms\n", .{
                m_bench, k_w, mega_ms[0], mega_ms[1], mega_ms[2], mega_ms[3], mega_ms[4], up_fast_ms[0], up_fast_ms[1], up_fast_ms[2],
            });

            // Wave 72A microbench: MEGA_1PASS, MEGA_1PASS+PART_F16, UP_EXP2, UP_NSG=8, UP_DIRECT_256 (M=8192, HC=4, D=2048)
            var w72_mega_ms: [2]f64 = .{ 0, 0 };
            for ([_]bool{ false, true }, 0..) |f16_on, fi| {
                for (0..3) |_| {
                    var md_w = try hcNormWriteDownSiluQuantRfPrefillFull(h_b, nw, q_dn.q, q_dn.s, iw_t, po_b, pi_b, hc, hidden, m_bench, eps, 16, 8, 4, true, false, true, f16_on, null, st);
                    const evw = mlx.mlx_vector_array_new_data(&.{ md_w.h_next, md_w.inv_rms, md_w.act_q, md_w.act_s, md_w.inj }, 5);
                    try mlx.check(mlx.mlx_eval(evw));
                    _ = mlx.mlx_vector_array_free(evw);
                    md_w.deinit();
                }
                const tw = nowMs();
                for (0..iters) |_| {
                    var md_w = try hcNormWriteDownSiluQuantRfPrefillFull(h_b, nw, q_dn.q, q_dn.s, iw_t, po_b, pi_b, hc, hidden, m_bench, eps, 16, 8, 4, true, false, true, f16_on, null, st);
                    const evw = mlx.mlx_vector_array_new_data(&.{ md_w.h_next, md_w.inv_rms, md_w.act_q, md_w.act_s, md_w.inj }, 5);
                    try mlx.check(mlx.mlx_eval(evw));
                    _ = mlx.mlx_vector_array_free(evw);
                    md_w.deinit();
                }
                w72_mega_ms[fi] = (nowMs() - tw) / @as(f64, @floatFromInt(iters));
            }

            var w72_up_ms: [5]f64 = .{ 0, 0, 0, 0, 0 };
            for ([_]struct { up_fast: bool, cfg_sel: u8, mt: c_int, exp2: bool, direct_256: bool, nsg: ?c_int }{
                .{ .up_fast = false, .cfg_sel = 0, .mt = 1, .exp2 = false, .direct_256 = false, .nsg = 8 },
                .{ .up_fast = false, .cfg_sel = 0, .mt = 1, .exp2 = true, .direct_256 = false, .nsg = 8 },
                .{ .up_fast = true, .cfg_sel = 0, .mt = 4, .exp2 = true, .direct_256 = false, .nsg = null },
                .{ .up_fast = false, .cfg_sel = 0, .mt = 1, .exp2 = false, .direct_256 = true, .nsg = 8 },
                .{ .up_fast = false, .cfg_sel = 0, .mt = 1, .exp2 = true, .direct_256 = true, .nsg = 8 },
            }, 0..) |uc, ui| {
                for (0..3) |_| {
                    const mu = try hcUpMixPrefillFromHFull(sq_up.act_q, sq_up.act_s, q_up.q, q_up.s, h_b, nw, nq_b.inv_rms, hc, hidden, m_bench, uc.cfg_sel, uc.up_fast, uc.mt, uc.exp2, uc.direct_256, uc.nsg, st);
                    try mlx.check(mlx.mlx_array_eval(mu));
                    _ = mlx.mlx_array_free(mu);
                }
                const tu = nowMs();
                for (0..iters) |_| {
                    const mu = try hcUpMixPrefillFromHFull(sq_up.act_q, sq_up.act_s, q_up.q, q_up.s, h_b, nw, nq_b.inv_rms, hc, hidden, m_bench, uc.cfg_sel, uc.up_fast, uc.mt, uc.exp2, uc.direct_256, uc.nsg, st);
                    try mlx.check(mlx.mlx_array_eval(mu));
                    _ = mlx.mlx_array_free(mu);
                }
                w72_up_ms[ui] = (nowMs() - tu) / @as(f64, @floatFromInt(iters));
            }

            std.debug.print("TNX_HC_BENCH HC wave72a (M={d}, n={d}, d={d}): mega_1pass={d:.3}ms mega_1pass_part_f16={d:.3}ms | up_32x128_nsg8={d:.3}ms up_32x128_nsg8_exp2={d:.3}ms up_fast_16x256_exp2={d:.3}ms up_direct_256={d:.3}ms up_direct_256_exp2={d:.3}ms\n", .{
                m_bench, hc, hidden, w72_mega_ms[0], w72_mega_ms[1], w72_up_ms[0], w72_up_ms[1], w72_up_ms[2], w72_up_ms[3], w72_up_ms[4],
            });

            // Wave 73A/74 microbench: full_fuse_bm8_nsg8, full_fuse_bm8_nsg4 & full_fuse_bm16 (M=8192, n=4, d=2048)
            var w73_ff_ms: [3]f64 = .{ 0, 0, 0 };
            for ([_]struct { bm: c_int, nsg: c_int }{
                .{ .bm = 8, .nsg = 8 },
                .{ .bm = 8, .nsg = 4 },
                .{ .bm = 16, .nsg = 8 },
            }, 0..) |ff_b, fi| {
                for (0..3) |_| {
                    var ff_w = try hcFullSitePrefillWithCfg(h_b, nw, q_dn.q, q_dn.s, q_up.q, q_up.s, iw_t, po_b, pi_b, hc, hidden, m_bench, eps, ff_b.bm, ff_b.nsg, st);
                    const evf = mlx.mlx_vector_array_new_data(&.{ ff_w.h_next, ff_w.mixed, ff_w.inj }, 3);
                    try mlx.check(mlx.mlx_eval(evf));
                    _ = mlx.mlx_vector_array_free(evf);
                    ff_w.deinit();
                }
                const tf = nowMs();
                for (0..iters) |_| {
                    var ff_w = try hcFullSitePrefillWithCfg(h_b, nw, q_dn.q, q_dn.s, q_up.q, q_up.s, iw_t, po_b, pi_b, hc, hidden, m_bench, eps, ff_b.bm, ff_b.nsg, st);
                    const evf = mlx.mlx_vector_array_new_data(&.{ ff_w.h_next, ff_w.mixed, ff_w.inj }, 3);
                    try mlx.check(mlx.mlx_eval(evf));
                    _ = mlx.mlx_vector_array_free(evf);
                    ff_w.deinit();
                }
                w73_ff_ms[fi] = (nowMs() - tf) / @as(f64, @floatFromInt(iters));
            }
            std.debug.print("TNX_HC_BENCH HC wave73a (M={d}, n={d}, d={d}): full_fuse_bm8_nsg8={d:.3}ms full_fuse_bm8_nsg4={d:.3}ms full_fuse_bm16={d:.3}ms\n", .{
                m_bench, hc, hidden, w73_ff_ms[0], w73_ff_ms[1], w73_ff_ms[2],
            });

            // Wave 75D microbench (M=8192 and M=1340, 80 calls):
            // Down: MEGA_1PASS BM=32 NSG=8 vs BM=16 NSG=8 (PART_F16=1 SPLIT_K=4)
            // Up: CFG=0 (32x128), CFG=1 (64x128), CFG=5 (64x256 NSG=16 & NSG=8), CFG=6 (32x256 NSG=8)
            // + Combined Down+Up 80-site totals
            const w75_calls: usize = 80;
            for ([_]c_int{ 8192, 1340 }) |w75_m| {
                const w75_h = try makeBf(alloc, 0x975 + @as(u64, @intCast(w75_m)), &.{ 1, w75_m, k_w }, 0.3, st);
                defer _ = mlx.mlx_array_free(w75_h);
                const w75_po = try makeBf(alloc, 0x976 + @as(u64, @intCast(w75_m)), &.{ 1, w75_m, hidden }, 0.25, st);
                defer _ = mlx.mlx_array_free(w75_po);
                const w75_pi = try makeBf(alloc, 0x977 + @as(u64, @intCast(w75_m)), &.{ 1, w75_m, hc, 1 }, 0.5, st);
                defer _ = mlx.mlx_array_free(w75_pi);
                var w75_md_in = try hcNormWriteDownSiluQuantRfPrefillFull(w75_h, nw, q_dn.q, q_dn.s, iw_t, w75_po, w75_pi, hc, hidden, w75_m, eps, 16, 8, 4, true, false, true, true, null, st);
                defer w75_md_in.deinit();
                const ev_w75_in = mlx.mlx_vector_array_new_data(&.{ w75_h, w75_po, w75_pi, w75_md_in.h_next, w75_md_in.inv_rms, w75_md_in.act_q, w75_md_in.act_s }, 7);
                try mlx.check(mlx.mlx_eval(ev_w75_in));
                _ = mlx.mlx_vector_array_free(ev_w75_in);

                var dn_80_ms: [2]f64 = .{ 0, 0 };
                for ([_]c_int{ 16, 32 }, 0..) |bm_d, di| {
                    for (0..4) |_| {
                        var md_t = try hcNormWriteDownSiluQuantRfPrefillFull(w75_h, nw, q_dn.q, q_dn.s, iw_t, w75_po, w75_pi, hc, hidden, w75_m, eps, bm_d, 8, 4, true, false, true, true, null, st);
                        const ev_d = mlx.mlx_vector_array_new_data(&.{ md_t.h_next, md_t.inv_rms, md_t.act_q, md_t.act_s, md_t.inj }, 5);
                        try mlx.check(mlx.mlx_eval(ev_d));
                        _ = mlx.mlx_vector_array_free(ev_d);
                        md_t.deinit();
                    }
                    const td_s = nowMs();
                    for (0..w75_calls) |_| {
                        var md_t = try hcNormWriteDownSiluQuantRfPrefillFull(w75_h, nw, q_dn.q, q_dn.s, iw_t, w75_po, w75_pi, hc, hidden, w75_m, eps, bm_d, 8, 4, true, false, true, true, null, st);
                        const ev_d = mlx.mlx_vector_array_new_data(&.{ md_t.h_next, md_t.inv_rms, md_t.act_q, md_t.act_s, md_t.inj }, 5);
                        try mlx.check(mlx.mlx_eval(ev_d));
                        _ = mlx.mlx_vector_array_free(ev_d);
                        md_t.deinit();
                    }
                    dn_80_ms[di] = nowMs() - td_s;
                }

                var up_80_ms: [5]f64 = .{ 0, 0, 0, 0, 0 };
                const up_cfgs = [_]struct { cfg_sel: u8, nsg: ?c_int }{
                    .{ .cfg_sel = 0, .nsg = null }, // 32x128 NSG=4
                    .{ .cfg_sel = 1, .nsg = null }, // 64x128 NSG=8
                    .{ .cfg_sel = 5, .nsg = 16 }, // 64x256 NSG=16
                    .{ .cfg_sel = 5, .nsg = 8 }, // 64x256 NSG=8
                    .{ .cfg_sel = 6, .nsg = 8 }, // 32x256 NSG=8
                };
                for (up_cfgs, 0..) |uc, ui| {
                    for (0..4) |_| {
                        const mu = try hcUpMixPrefillFromHFull(w75_md_in.act_q, w75_md_in.act_s, q_up.q, q_up.s, w75_md_in.h_next, nw, w75_md_in.inv_rms, hc, hidden, w75_m, uc.cfg_sel, false, 1, false, false, uc.nsg, st);
                        try mlx.check(mlx.mlx_array_eval(mu));
                        _ = mlx.mlx_array_free(mu);
                    }
                    const tu_s = nowMs();
                    for (0..w75_calls) |_| {
                        const mu = try hcUpMixPrefillFromHFull(w75_md_in.act_q, w75_md_in.act_s, q_up.q, q_up.s, w75_md_in.h_next, nw, w75_md_in.inv_rms, hc, hidden, w75_m, uc.cfg_sel, false, 1, false, false, uc.nsg, st);
                        try mlx.check(mlx.mlx_array_eval(mu));
                        _ = mlx.mlx_array_free(mu);
                    }
                    up_80_ms[ui] = nowMs() - tu_s;
                }

                // Paired 80-site Down+Up totals (1:1 stream-evaluated site pairs)
                var pair_80_ms: [4]f64 = .{ 0, 0, 0, 0 };
                const pair_cfgs = [_]struct { dn_bm: c_int, up_cfg: u8, up_nsg: ?c_int }{
                    .{ .dn_bm = 16, .up_cfg = 0, .up_nsg = null }, // baseline: bm16 + 32x128
                    .{ .dn_bm = 32, .up_cfg = 1, .up_nsg = null }, // bm32 + 64x128
                    .{ .dn_bm = 32, .up_cfg = 5, .up_nsg = 16 }, // bm32 + 64x256 nsg16
                    .{ .dn_bm = 32, .up_cfg = 6, .up_nsg = 8 }, // bm32 + 32x256 nsg8
                };
                for (pair_cfgs, 0..) |pc, pi| {
                    for (0..3) |_| {
                        var md_p = try hcNormWriteDownSiluQuantRfPrefillFull(w75_h, nw, q_dn.q, q_dn.s, iw_t, w75_po, w75_pi, hc, hidden, w75_m, eps, pc.dn_bm, 8, 4, true, false, true, true, null, st);
                        const mu_p = try hcUpMixPrefillFromHFull(md_p.act_q, md_p.act_s, q_up.q, q_up.s, md_p.h_next, nw, md_p.inv_rms, hc, hidden, w75_m, pc.up_cfg, false, 1, false, false, pc.up_nsg, st);
                        const ev_p = mlx.mlx_vector_array_new_data(&.{ mu_p, md_p.inj, md_p.h_next }, 3);
                        try mlx.check(mlx.mlx_eval(ev_p));
                        _ = mlx.mlx_vector_array_free(ev_p);
                        _ = mlx.mlx_array_free(mu_p);
                        md_p.deinit();
                    }
                    const tp_s = nowMs();
                    for (0..w75_calls) |_| {
                        var md_p = try hcNormWriteDownSiluQuantRfPrefillFull(w75_h, nw, q_dn.q, q_dn.s, iw_t, w75_po, w75_pi, hc, hidden, w75_m, eps, pc.dn_bm, 8, 4, true, false, true, true, null, st);
                        const mu_p = try hcUpMixPrefillFromHFull(md_p.act_q, md_p.act_s, q_up.q, q_up.s, md_p.h_next, nw, md_p.inv_rms, hc, hidden, w75_m, pc.up_cfg, false, 1, false, false, pc.up_nsg, st);
                        const ev_p = mlx.mlx_vector_array_new_data(&.{ mu_p, md_p.inj, md_p.h_next }, 3);
                        try mlx.check(mlx.mlx_eval(ev_p));
                        _ = mlx.mlx_vector_array_free(ev_p);
                        _ = mlx.mlx_array_free(mu_p);
                        md_p.deinit();
                    }
                    pair_80_ms[pi] = nowMs() - tp_s;
                }

                std.debug.print("TNX_HC_BENCH HC wave75d (80x M={d}, n={d}, d={d}): dn_bm16={d:.2}ms ({d:.3}ms/call) dn_bm32={d:.2}ms ({d:.3}ms/call) | up_cfg0_32x128={d:.2}ms up_cfg1_64x128={d:.2}ms up_cfg5_64x256_nsg16={d:.2}ms up_cfg5_64x256_nsg8={d:.2}ms up_cfg6_32x256_nsg8={d:.2}ms | pair_bm16_cfg0={d:.2}ms pair_bm32_cfg1={d:.2}ms pair_bm32_cfg5_nsg16={d:.2}ms pair_bm32_cfg6_nsg8={d:.2}ms\n", .{
                    w75_m,              hc,                 hidden,
                    dn_80_ms[0],        dn_80_ms[0] / 80.0, dn_80_ms[1],
                    dn_80_ms[1] / 80.0, up_80_ms[0],        up_80_ms[1],
                    up_80_ms[2],        up_80_ms[3],        up_80_ms[4],
                    pair_80_ms[0],      pair_80_ms[1],      pair_80_ms[2],
                    pair_80_ms[3],
                });
            }

            // Decode HC L1 & L2 (M=1 and M=3, HC=4, HIDDEN=2048, N_DOWN=256) NSG=8 vs NSG=4
            const bench_iters: usize = 80;
            for ([_]c_int{ 1, 3 }) |m_d| {
                const h_d = try makeBf(alloc, 0x99A + @as(u64, @intCast(m_d)), &.{ 1, m_d, k_w }, 0.3, st);
                defer _ = mlx.mlx_array_free(h_d);
                const po_d = try makeBf(alloc, 0x99B + @as(u64, @intCast(m_d)), &.{ 1, m_d, hidden }, 0.25, st);
                defer _ = mlx.mlx_array_free(po_d);
                const pi_d = try makeBf(alloc, 0x99C + @as(u64, @intCast(m_d)), &.{ 1, m_d, hc, 1 }, 0.5, st);
                defer _ = mlx.mlx_array_free(pi_d);
                try mlx.check(mlx.mlx_array_eval(h_d));
                try mlx.check(mlx.mlx_array_eval(po_d));
                try mlx.check(mlx.mlx_array_eval(pi_d));

                var l1_ms: [2]f64 = .{ 0, 0 };
                var l2_ms: [2]f64 = .{ 0, 0 };
                for ([_]c_int{ 8, 4 }, 0..) |nsg_b, ni| {
                    for (0..5) |_| {
                        var r0 = try hcNormRotDownWithNsg(h_d, nw, q_dn.q, q_dn.s, iw_t, po_d, pi_d, hc, hidden, low, m_d, eps, nsg_b, st);
                        const evd = mlx.mlx_vector_array_new_data(&.{ r0.h_next, r0.n4, r0.down_part, r0.inj_part }, 4);
                        try mlx.check(mlx.mlx_eval(evd));
                        _ = mlx.mlx_vector_array_free(evd);
                        r0.deinit();
                    }
                    const td0 = nowMs();
                    for (0..bench_iters) |_| {
                        var r0 = try hcNormRotDownWithNsg(h_d, nw, q_dn.q, q_dn.s, iw_t, po_d, pi_d, hc, hidden, low, m_d, eps, nsg_b, st);
                        const evd = mlx.mlx_vector_array_new_data(&.{ r0.h_next, r0.n4, r0.down_part, r0.inj_part }, 4);
                        try mlx.check(mlx.mlx_eval(evd));
                        _ = mlx.mlx_vector_array_free(evd);
                        r0.deinit();
                    }
                    l1_ms[ni] = nowMs() - td0;

                    var r_in = try hcNormRotDownWithNsg(h_d, nw, q_dn.q, q_dn.s, iw_t, po_d, pi_d, hc, hidden, low, m_d, eps, nsg_b, st);
                    defer r_in.deinit();
                    const ev_in = mlx.mlx_vector_array_new_data(&.{ r_in.h_next, r_in.n4, r_in.down_part, r_in.inj_part }, 4);
                    try mlx.check(mlx.mlx_eval(ev_in));
                    _ = mlx.mlx_vector_array_free(ev_in);

                    for (0..5) |_| {
                        var um0 = try hcSiluRotUpMix2WithInjNsg(r_in.down_part, q_up.q, q_up.s, r_in.n4, r_in.inj_part, hc, hidden, m_d, nsg_b, st);
                        const evu = mlx.mlx_vector_array_new_data(&.{ um0.mixed, um0.inj }, 2);
                        try mlx.check(mlx.mlx_eval(evu));
                        _ = mlx.mlx_vector_array_free(evu);
                        um0.deinit();
                    }
                    const tu0 = nowMs();
                    for (0..bench_iters) |_| {
                        var um0 = try hcSiluRotUpMix2WithInjNsg(r_in.down_part, q_up.q, q_up.s, r_in.n4, r_in.inj_part, hc, hidden, m_d, nsg_b, st);
                        const evu = mlx.mlx_vector_array_new_data(&.{ um0.mixed, um0.inj }, 2);
                        try mlx.check(mlx.mlx_eval(evu));
                        _ = mlx.mlx_vector_array_free(evu);
                        um0.deinit();
                    }
                    l2_ms[ni] = nowMs() - tu0;
                }
                std.debug.print("QWEN4_ROOFLINE HC decode (80x M={d}, K={d}, N_down=256): L1 nsg8={d:.3}ms nsg4={d:.3}ms | L2 nsg8={d:.3}ms nsg4={d:.3}ms\n", .{
                    m_d, k_w, l1_ms[0], l1_ms[1], l2_ms[0], l2_ms[1],
                });

                // Measure HC_SPLIT=1 (hcNormRotPar + hcDownGemv + hcSiluRotOnly + hcUpMixJhsOnly) & hcDownGemv standalone
                var nr_sp_in = try hcNormRotPar(h_d, nw, iw_t, po_d, pi_d, hc, hidden, m_d, eps, .bfloat16, st);
                defer nr_sp_in.deinit();
                const ev_nr_sp = mlx.mlx_vector_array_new_data(&.{ nr_sp_in.h_next, nr_sp_in.n4, nr_sp_in.n_rot, nr_sp_in.inj_part }, 4);
                try mlx.check(mlx.mlx_eval(ev_nr_sp));
                _ = mlx.mlx_vector_array_free(ev_nr_sp);

                for (0..5) |_| {
                    const d_sp = try hcDownGemv(nr_sp_in.n_rot, q_dn.q, q_dn.s, k_w, low, m_d, st);
                    try mlx.check(mlx.mlx_array_eval(d_sp));
                    _ = mlx.mlx_array_free(d_sp);
                }
                const t_dg = nowMs();
                for (0..bench_iters) |_| {
                    const d_sp = try hcDownGemv(nr_sp_in.n_rot, q_dn.q, q_dn.s, k_w, low, m_d, st);
                    try mlx.check(mlx.mlx_array_eval(d_sp));
                    _ = mlx.mlx_array_free(d_sp);
                }
                const down_gemv_ms = nowMs() - t_dg;

                var uq3_b = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(uq3_b);
                try mlx.check(mlx.mlx_reshape(&uq3_b, q_up.q, &.{ hc, hidden, low }, 3, st));
                var uq3_bt = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(uq3_bt);
                try mlx.check(mlx.mlx_transpose_axes(&uq3_bt, uq3_b, &.{ 1, 0, 2 }, 3, st));
                var uq_jhs_b3 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(uq_jhs_b3);
                try mlx.check(mlx.mlx_contiguous(&uq_jhs_b3, uq3_bt, true, st));
                var uq_jhs_b = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(uq_jhs_b);
                try mlx.check(mlx.mlx_reshape(&uq_jhs_b, uq_jhs_b3, &.{ k_w, low }, 2, st));
                var us2_b = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(us2_b);
                try mlx.check(mlx.mlx_reshape(&us2_b, q_up.s, &.{ hc, hidden }, 2, st));
                var us2_bt = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(us2_bt);
                try mlx.check(mlx.mlx_transpose(&us2_bt, us2_b, st));
                var us_jhs_b2 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(us_jhs_b2);
                try mlx.check(mlx.mlx_contiguous(&us_jhs_b2, us2_bt, true, st));
                var us_jhs_b = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(us_jhs_b);
                try mlx.check(mlx.mlx_reshape(&us_jhs_b, us_jhs_b2, &.{k_w}, 1, st));
                const ev_uj = mlx.mlx_vector_array_new_data(&.{ uq_jhs_b, us_jhs_b }, 2);
                try mlx.check(mlx.mlx_eval(ev_uj));
                _ = mlx.mlx_vector_array_free(ev_uj);

                for (0..5) |_| {
                    var n0 = try hcNormRotPar(h_d, nw, iw_t, po_d, pi_d, hc, hidden, m_d, eps, .bfloat16, st);
                    const d0 = try hcDownGemv(n0.n_rot, q_dn.q, q_dn.s, k_w, low, m_d, st);
                    const ev_l1 = mlx.mlx_vector_array_new_data(&.{ n0.h_next, n0.n4, n0.inj_part, d0 }, 4);
                    try mlx.check(mlx.mlx_eval(ev_l1));
                    _ = mlx.mlx_vector_array_free(ev_l1);
                    _ = mlx.mlx_array_free(d0);
                    n0.deinit();
                }
                const t_sp_l1 = nowMs();
                for (0..bench_iters) |_| {
                    var n0 = try hcNormRotPar(h_d, nw, iw_t, po_d, pi_d, hc, hidden, m_d, eps, .bfloat16, st);
                    const d0 = try hcDownGemv(n0.n_rot, q_dn.q, q_dn.s, k_w, low, m_d, st);
                    const ev_l1 = mlx.mlx_vector_array_new_data(&.{ n0.h_next, n0.n4, n0.inj_part, d0 }, 4);
                    try mlx.check(mlx.mlx_eval(ev_l1));
                    _ = mlx.mlx_vector_array_free(ev_l1);
                    _ = mlx.mlx_array_free(d0);
                    n0.deinit();
                }
                const split_l1_ms = nowMs() - t_sp_l1;

                const d_sp_in = try hcDownGemv(nr_sp_in.n_rot, q_dn.q, q_dn.s, k_w, low, m_d, st);
                defer _ = mlx.mlx_array_free(d_sp_in);
                try mlx.check(mlx.mlx_array_eval(d_sp_in));
                for (0..5) |_| {
                    var sr0 = try hcSiluRotOnly(d_sp_in, nr_sp_in.inj_part, hc, m_d, false, st);
                    const m0 = try hcUpMixJhsOnly(sr0.act_rot, uq_jhs_b, us_jhs_b, nr_sp_in.n4, hc, hidden, m_d, true, st);
                    const ev_l2 = mlx.mlx_vector_array_new_data(&.{ sr0.inj, m0 }, 2);
                    try mlx.check(mlx.mlx_eval(ev_l2));
                    _ = mlx.mlx_vector_array_free(ev_l2);
                    _ = mlx.mlx_array_free(m0);
                    sr0.deinit();
                }
                const t_sp_l2 = nowMs();
                for (0..bench_iters) |_| {
                    var sr0 = try hcSiluRotOnly(d_sp_in, nr_sp_in.inj_part, hc, m_d, false, st);
                    const m0 = try hcUpMixJhsOnly(sr0.act_rot, uq_jhs_b, us_jhs_b, nr_sp_in.n4, hc, hidden, m_d, true, st);
                    const ev_l2 = mlx.mlx_vector_array_new_data(&.{ sr0.inj, m0 }, 2);
                    try mlx.check(mlx.mlx_eval(ev_l2));
                    _ = mlx.mlx_vector_array_free(ev_l2);
                    _ = mlx.mlx_array_free(m0);
                    sr0.deinit();
                }
                const split_l2_ms = nowMs() - t_sp_l2;
                std.debug.print("QWEN4_ROOFLINE HC_SPLIT decode (80x M={d}, K={d}, N_down=256): down_gemv={d:.3}ms | split_L1={d:.3}ms | split_L2={d:.3}ms\n", .{
                    m_d, k_w, down_gemv_ms, split_l1_ms, split_l2_ms,
                });
            }
        }
    }

    // BF16 2-launch decode HC parity (`bf16HcNormDown` + `bf16HcSiluUpMix` at M=1,4 with/without write and with/without inject)
    var dw_t_raw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dw_t_raw);
    try mlx.check(mlx.mlx_transpose(&dw_t_raw, dw_bf, st));
    var dw_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dw_t);
    try mlx.check(mlx.mlx_contiguous(&dw_t, dw_t_raw, true, st));

    var uw_t_raw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(uw_t_raw);
    try mlx.check(mlx.mlx_transpose(&uw_t_raw, uw_bf, st));
    var uw_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(uw_t);
    try mlx.check(mlx.mlx_contiguous(&uw_t, uw_t_raw, true, st));

    for ([_]c_int{ 1, 4 }) |m_bf| {
        for ([_]bool{ false, true }) |with_write| {
            for ([_]bool{ false, true }) |with_inj| {
                const h0 = try makeBf(alloc, 0x700 + @as(u64, @intCast(m_bf)), &.{ 1, m_bf, k_w }, 0.3, st);
                defer _ = mlx.mlx_array_free(h0);
                const pout = try makeBf(alloc, 0x800 + @as(u64, @intCast(m_bf)), &.{ 1, m_bf, hidden }, 0.25, st);
                defer _ = mlx.mlx_array_free(pout);
                const pinj = try makeBf(alloc, 0x900 + @as(u64, @intCast(m_bf)), &.{ 1, m_bf, hc, 1 }, 0.5, st);
                defer _ = mlx.mlx_array_free(pinj);

                var nd = try bf16HcNormDown(
                    h0,
                    nw,
                    dw_t,
                    if (with_inj) iw_t else null,
                    if (with_write) pout else null,
                    if (with_write) pinj else null,
                    hc,
                    hidden,
                    low,
                    m_bf,
                    eps,
                    st,
                );
                defer nd.deinit();
                var um = try bf16HcSiluUpMix(
                    nd.down_part,
                    uw_t,
                    nd.n4,
                    if (with_inj) nd.inj_part else null,
                    hc,
                    hidden,
                    low,
                    m_bf,
                    st,
                );
                defer um.deinit();

                var h_ref = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(h_ref);
                if (with_write) {
                    var o4 = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(o4);
                    try mlx.check(mlx.mlx_reshape(&o4, pout, &.{ 1, m_bf, 1, hidden }, 4, st));
                    var h4 = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(h4);
                    try mlx.check(mlx.mlx_reshape(&h4, h0, &.{ 1, m_bf, hc, hidden }, 4, st));
                    var prod = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(prod);
                    try mlx.check(mlx.mlx_multiply(&prod, o4, pinj, st));
                    var sum = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(sum);
                    try mlx.check(mlx.mlx_add(&sum, h4, prod, st));
                    try mlx.check(mlx.mlx_reshape(&h_ref, sum, &.{ 1, m_bf, k_w }, 3, st));
                } else {
                    try mlx.check(mlx.mlx_array_set(&h_ref, h0));
                }
                var x4 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(x4);
                try mlx.check(mlx.mlx_reshape(&x4, h_ref, &.{ 1, m_bf, hc, hidden }, 4, st));
                var rms = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(rms);
                try mlx.check(mlx.mlx_fast_rms_norm(&rms, x4, ones, eps, st));
                var n4_ref = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(n4_ref);
                try mlx.check(mlx.mlx_multiply(&n4_ref, rms, nw, st));
                var nflat = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(nflat);
                try mlx.check(mlx.mlx_reshape(&nflat, n4_ref, &.{ m_bf, k_w }, 2, st));

                var dn_ref = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(dn_ref);
                try mlx.check(mlx.mlx_matmul(&dn_ref, nflat, dw_t, st));
                var sig_dn = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(sig_dn);
                try mlx.check(mlx.mlx_sigmoid(&sig_dn, dn_ref, st));
                var silu_dn = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(silu_dn);
                try mlx.check(mlx.mlx_multiply(&silu_dn, dn_ref, sig_dn, st));
                var up_ref = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(up_ref);
                try mlx.check(mlx.mlx_matmul(&up_ref, silu_dn, uw_t, st));
                var up4 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(up4);
                try mlx.check(mlx.mlx_reshape(&up4, up_ref, &.{ 1, m_bf, hc, hidden }, 4, st));
                var mix_sig = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(mix_sig);
                try mlx.check(mlx.mlx_sigmoid(&mix_sig, up4, st));
                var mprod = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(mprod);
                try mlx.check(mlx.mlx_multiply(&mprod, mix_sig, n4_ref, st));
                var mix_ref = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(mix_ref);
                try mlx.check(mlx.mlx_mean_axis(&mix_ref, mprod, 2, false, st));

                var raw_inj = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(raw_inj);
                var isig = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(isig);
                var isc = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(isc);
                if (with_inj) {
                    try mlx.check(mlx.mlx_matmul(&raw_inj, nflat, iw_t, st));
                    try mlx.check(mlx.mlx_sigmoid(&isig, raw_inj, st));
                    const two_f = mlx.mlx_array_new_float(2.0);
                    defer _ = mlx.mlx_array_free(two_f);
                    var two_bf = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(two_bf);
                    try mlx.check(mlx.mlx_astype(&two_bf, two_f, .bfloat16, st));
                    try mlx.check(mlx.mlx_multiply(&isc, isig, two_bf, st));
                }

                var eval_buf: [6]mlx.mlx_array = undefined;
                var n_ev: usize = 0;
                eval_buf[n_ev] = um.mixed;
                n_ev += 1;
                eval_buf[n_ev] = mix_ref;
                n_ev += 1;
                if (with_inj) {
                    eval_buf[n_ev] = um.inj;
                    n_ev += 1;
                    eval_buf[n_ev] = isc;
                    n_ev += 1;
                }
                if (with_write) {
                    eval_buf[n_ev] = nd.h_next;
                    n_ev += 1;
                    eval_buf[n_ev] = h_ref;
                    n_ev += 1;
                }
                const ev = mlx.mlx_vector_array_new_data(&eval_buf, n_ev);
                defer _ = mlx.mlx_vector_array_free(ev);
                try mlx.check(mlx.mlx_eval(ev));

                var dot_m: f64 = 0;
                var na_m: f64 = 0;
                var nb_m: f64 = 0;
                var max_m_diff: f64 = 0;
                var has_nonfinite = false;
                for (0..@intCast(m_bf * hidden)) |i| {
                    const a: f64 = arrays.outAt(um.mixed, .bfloat16, i);
                    const b: f64 = arrays.outAt(mix_ref, .bfloat16, i);
                    if (!std.math.isFinite(a) or !std.math.isFinite(b)) has_nonfinite = true;
                    dot_m += a * b;
                    na_m += a * a;
                    nb_m += b * b;
                    max_m_diff = @max(max_m_diff, @abs(a - b));
                }
                const cos_m = dot_m / (@sqrt(na_m * nb_m) + 1e-30);
                var max_inj_diff: f64 = 0;
                if (with_inj) {
                    for (0..@intCast(m_bf * hc)) |i| {
                        const ia = arrays.outAt(um.inj, .bfloat16, i);
                        const ib = arrays.outAt(isc, .bfloat16, i);
                        if (!std.math.isFinite(ia) or !std.math.isFinite(ib)) has_nonfinite = true;
                        max_inj_diff = @max(max_inj_diff, @abs(ia - ib));
                    }
                }
                if (with_write) {
                    var max_h_diff: f64 = 0;
                    for (0..@intCast(m_bf * k_w)) |i| {
                        const ha = arrays.outAt(nd.h_next, .bfloat16, i);
                        const hb = arrays.outAt(h_ref, .bfloat16, i);
                        if (!std.math.isFinite(ha) or !std.math.isFinite(hb)) has_nonfinite = true;
                        max_h_diff = @max(max_h_diff, @abs(ha - hb));
                    }
                    if (has_nonfinite or max_h_diff > 2e-2) {
                        std.debug.print("bf16_hc parity write=true nonfin={any} h_diff={e:.3} -> FAIL\n", .{ has_nonfinite, max_h_diff });
                        return error.ParityTestFailed;
                    }
                }
                if (has_nonfinite or !std.math.isFinite(cos_m) or cos_m <= 0.9999 or max_m_diff > 2e-2 or max_inj_diff > 2e-2) {
                    std.debug.print("bf16_hc parity M={d} write={any} inj={any}: nonfin={any} cos={d:.6} m_diff={e:.3} inj_diff={e:.3} -> FAIL\n", .{ m_bf, with_write, with_inj, has_nonfinite, cos_m, max_m_diff, max_inj_diff });
                    return error.ParityTestFailed;
                }
            }
        }
    }
    std.debug.print("gpu-nax hint8_hc: bf16 2-launch decode parity (M=1,4 with/without write/inj) -> ok\n", .{});
}
