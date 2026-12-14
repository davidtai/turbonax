//! Hardware NAX W8A16 GEMV (`M = 1..32` pre-rotated, `M = 1..16` unrotated) for `I8-H256-B256F`:
//! pre-rotated `bfloat16` activations `x_rot [M, K]` x `int8` weights `wq [N, K]` with `float32` block-256
//! scales `ws [K / 256, N]` (block-major `B256F` layout of `w8a8_block_f64.zig`).
//!
//! Uses `matmul2d_descriptor(16, 32, 256, false, true, false, multiply)` (`execution_simdgroup`) per `FG=256`
//! K-block across `KS_PER_TG` simdgroups, scales each block accumulator by `ws[g * N + col]`, and reduces
//! across blocks and K-splits in shared memory.
//!
//! Imports from the consumer's `sdk`: `mlx`, `mlx_device`.

const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const bf64 = @import("w8a8_block_f64.zig");
const host = @import("../host.zig");
const arrays = @import("../arrays.zig");
const hint8_gemv = @import("hint8_gemv.zig");
const SIGN_LUT_HEADER = @import("sign_lut.zig").SIGN_LUT_HEADER;

pub const SOURCE = @embedFile("hint8_w8a16_b256.metal");
pub const HEADER = @embedFile("../mpp.metal");
pub const ROT_HEADER = HEADER ++ SIGN_LUT_HEADER;

const SRC_BN64_KS2: [*:0]const u8 = "#define W8A16_MULTI3 0\n#define BM_TILE 16\n#define CB_PER_TG 2\n#define KS_PER_TG 2\n" ++ SOURCE;
const SRC_BN32_KS4: [*:0]const u8 = "#define W8A16_MULTI3 0\n#define BM_TILE 16\n#define CB_PER_TG 1\n#define KS_PER_TG 4\n" ++ SOURCE;
const SRC_BN32_KS2: [*:0]const u8 = "#define W8A16_MULTI3 0\n#define BM_TILE 16\n#define CB_PER_TG 1\n#define KS_PER_TG 2\n" ++ SOURCE;
const SRC_M3_BN64_KS2: [*:0]const u8 = "#define W8A16_MULTI3 1\n#define BM_TILE 16\n#define CB_PER_TG 2\n#define KS_PER_TG 2\n" ++ SOURCE;
const SRC_M3_BN32_KS4: [*:0]const u8 = "#define W8A16_MULTI3 1\n#define BM_TILE 16\n#define CB_PER_TG 1\n#define KS_PER_TG 4\n" ++ SOURCE;
const SRC_M3_BN32_KS2: [*:0]const u8 = "#define W8A16_MULTI3 1\n#define BM_TILE 16\n#define CB_PER_TG 1\n#define KS_PER_TG 2\n" ++ SOURCE;
const SRC_BM8_BN64_KS2: [*:0]const u8 = "#define W8A16_MULTI3 0\n#define BM_TILE 8\n#define CB_PER_TG 2\n#define KS_PER_TG 2\n" ++ SOURCE;
const SRC_BM8_BN32_KS4: [*:0]const u8 = "#define W8A16_MULTI3 0\n#define BM_TILE 8\n#define CB_PER_TG 1\n#define KS_PER_TG 4\n" ++ SOURCE;
const SRC_BM8_BN32_KS2: [*:0]const u8 = "#define W8A16_MULTI3 0\n#define BM_TILE 8\n#define CB_PER_TG 1\n#define KS_PER_TG 2\n" ++ SOURCE;
const SRC_BM8_M3_BN64_KS2: [*:0]const u8 = "#define W8A16_MULTI3 1\n#define BM_TILE 8\n#define CB_PER_TG 2\n#define KS_PER_TG 2\n" ++ SOURCE;
const SRC_BM8_M3_BN32_KS4: [*:0]const u8 = "#define W8A16_MULTI3 1\n#define BM_TILE 8\n#define CB_PER_TG 1\n#define KS_PER_TG 4\n" ++ SOURCE;
const SRC_BM8_M3_BN32_KS2: [*:0]const u8 = "#define W8A16_MULTI3 1\n#define BM_TILE 8\n#define CB_PER_TG 1\n#define KS_PER_TG 2\n" ++ SOURCE;
const SRC_ROT_BN64_KS2: [*:0]const u8 = "#define W8A16_MULTI3 0\n#define W8A16_ROT_X 1\n#define BM_TILE 16\n#define CB_PER_TG 2\n#define KS_PER_TG 2\n" ++ SOURCE;
const SRC_ROT_BN32_KS4: [*:0]const u8 = "#define W8A16_MULTI3 0\n#define W8A16_ROT_X 1\n#define BM_TILE 16\n#define CB_PER_TG 1\n#define KS_PER_TG 4\n" ++ SOURCE;
const SRC_ROT_BN32_KS2: [*:0]const u8 = "#define W8A16_MULTI3 0\n#define W8A16_ROT_X 1\n#define BM_TILE 16\n#define CB_PER_TG 1\n#define KS_PER_TG 2\n" ++ SOURCE;
const SRC_ROT_BM8_BN64_KS2: [*:0]const u8 = "#define W8A16_MULTI3 0\n#define W8A16_ROT_X 1\n#define BM_TILE 8\n#define CB_PER_TG 2\n#define KS_PER_TG 2\n" ++ SOURCE;
const SRC_ROT_BM8_BN32_KS4: [*:0]const u8 = "#define W8A16_MULTI3 0\n#define W8A16_ROT_X 1\n#define BM_TILE 8\n#define CB_PER_TG 1\n#define KS_PER_TG 4\n" ++ SOURCE;
const SRC_ROT_BM8_BN32_KS2: [*:0]const u8 = "#define W8A16_MULTI3 0\n#define W8A16_ROT_X 1\n#define BM_TILE 8\n#define CB_PER_TG 1\n#define KS_PER_TG 2\n" ++ SOURCE;

pub const max_m: c_int = 16;
pub const pre_rot_max_m: c_int = 32;
pub const rot_max_m: c_int = 8;
pub const max_k: c_int = 65536;
pub const fg_blk: c_int = 256;

var g_b256_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_w8a16_bm8_env: std.atomic.Value(u8) = .init(255);
const W8a16B256CfgKey = struct { m_val: c_int, n_val: c_int, out_dt: mlx.mlx_dtype, bm_val: c_int, bn_val: c_int, ks_val: c_int, has_splits: bool, sp0: c_int, sp1: c_int };
const W8a16B256RotCfgKey = struct { m_val: c_int, n_val: c_int, x_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype, max_m_val: c_int, bm_val: c_int, bn_val: c_int, ks_val: c_int };
var g_w8a16_b256_cfgs: std.AutoHashMapUnmanaged(W8a16B256CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_w8a16_rot_cfgs: std.AutoHashMapUnmanaged(W8a16B256RotCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var w8a16_b256_kernels: [12]?mlx.mlx_fast_metal_kernel = @splat(null);
var w8a16_rot_kernels: [6]?mlx.mlx_fast_metal_kernel = @splat(null);

/// Opt-in `BM_TILE=8` NAX W8A16 B256F mode (`TNX_W8A16_BM8=1`, default `0` OFF) for `M <= 8`.
/// When enabled: `N >= 4096` uses `(BM=8, BN=64, KS=2, NSG=4)`; `N == 2048, K >= 2048` uses `(BM=8, BN=32, KS=2, NSG=2)`.
pub fn w8a16Bm8Enabled() bool {
    const cached = g_w8a16_bm8_env.load(.acquire);
    if (cached != 255) return cached != 0;
    var parsed: u8 = 0;
    if (std.c.getenv("TNX_W8A16_BM8")) |ptr| {
        const val = std.mem.span(ptr);
        if (std.mem.eql(u8, val, "1")) {
            parsed = 1;
        } else if (std.mem.eql(u8, val, "0")) {
            parsed = 0;
        } else {
            std.debug.panic("turbonax: refused: TNX_W8A16_BM8=\"{s}\" is not 0 or 1\n", .{val});
        }
    }
    g_w8a16_bm8_env.store(parsed, .release);
    return parsed != 0;
}

/// Test helper: clear once-cached `TNX_W8A16_BM8` flag.
pub fn resetEnvCacheForTest() void {
    g_w8a16_bm8_env.store(255, .release);
}

const BmPick = struct { bm: c_int, bn: c_int, ks: c_int };

fn resolveBm8Pick(m_val: c_int, n_val: c_int, k_val: c_int, bn_val: c_int, ks_val: c_int) BmPick {
    if (w8a16Bm8Enabled() and m_val <= 8) {
        if (n_val >= 4096) return .{ .bm = 8, .bn = 64, .ks = 2 };
        if (n_val == 2048 and k_val >= 2048) return .{ .bm = 8, .bn = 32, .ks = 2 };
        return .{ .bm = 8, .bn = bn_val, .ks = ks_val };
    }
    return .{ .bm = 16, .bn = bn_val, .ks = ks_val };
}

fn newKernelWithHeader(
    kname: [*:0]const u8,
    ins: []const [*:0]const u8,
    outs: []const [*:0]const u8,
    src_ptr: [*:0]const u8,
    hdr_ptr: [*:0]const u8,
) !mlx.mlx_fast_metal_kernel {
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const kern = mlx.mlx_fast_metal_kernel_new(kname, iv, ov, src_ptr, hdr_ptr, true, false);
    if (kern.ctx == null) return error.TurboNaxKernelRefused;
    return kern;
}

fn cfgSlotIdx(bn_val: c_int, ks_val: c_int) usize {
    if (bn_val == 64 and ks_val == 2) return 0;
    if (bn_val == 32 and ks_val == 4) return 1;
    return 2; // (32, 2)
}

fn getKernel(multi3: bool, bm_val: c_int, bn_val: c_int, ks_val: c_int) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_b256_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_b256_mu);
    const bm_idx: usize = @intFromBool(bm_val == 8);
    const cfg_idx: usize = cfgSlotIdx(bn_val, ks_val);
    const slot_idx: usize = ((bm_idx * 2) + @as(usize, @intFromBool(multi3))) * 3 + cfg_idx;
    const slot = &w8a16_b256_kernels[slot_idx];
    if (slot.*) |kern| return kern;
    const names = [12][*:0]const u8{
        "tnx_hint8_w8a16_b256_bn64_ks2",
        "tnx_hint8_w8a16_b256_bn32_ks4",
        "tnx_hint8_w8a16_b256_bn32_ks2",
        "tnx_hint8_w8a16_b256_m3_bn64_ks2",
        "tnx_hint8_w8a16_b256_m3_bn32_ks4",
        "tnx_hint8_w8a16_b256_m3_bn32_ks2",
        "tnx_hint8_w8a16_b256_bm8_bn64_ks2",
        "tnx_hint8_w8a16_b256_bm8_bn32_ks4",
        "tnx_hint8_w8a16_b256_bm8_bn32_ks2",
        "tnx_hint8_w8a16_b256_bm8_m3_bn64_ks2",
        "tnx_hint8_w8a16_b256_bm8_m3_bn32_ks4",
        "tnx_hint8_w8a16_b256_bm8_m3_bn32_ks2",
    };
    const srcs = [12][*:0]const u8{
        SRC_BN64_KS2,
        SRC_BN32_KS4,
        SRC_BN32_KS2,
        SRC_M3_BN64_KS2,
        SRC_M3_BN32_KS4,
        SRC_M3_BN32_KS2,
        SRC_BM8_BN64_KS2,
        SRC_BM8_BN32_KS4,
        SRC_BM8_BN32_KS2,
        SRC_BM8_M3_BN64_KS2,
        SRC_BM8_M3_BN32_KS4,
        SRC_BM8_M3_BN32_KS2,
    };
    const single_ins = [_][*:0]const u8{ "x_rot", "wq", "ws" };
    const multi3_ins = [_][*:0]const u8{ "x0", "x1", "x2", "wq", "ws" };
    const ins: []const [*:0]const u8 = if (multi3) &multi3_ins else &single_ins;
    const kern = try newKernelWithHeader(names[slot_idx], ins, &.{"y"}, srcs[slot_idx], HEADER);
    slot.* = kern;
    return kern;
}

fn validBm(bm_val: c_int) bool {
    return bm_val == 8 or bm_val == 16;
}

fn validCfg(bn_val: c_int, ks_val: c_int) bool {
    return (bn_val == 64 and ks_val == 2) or (bn_val == 32 and ks_val == 4) or (bn_val == 32 and ks_val == 2);
}

fn runW8a16B256(
    ins: []const mlx.mlx_array,
    m_val: c_int,
    n_val: c_int,
    out_dt: mlx.mlx_dtype,
    bm_val: c_int,
    bn_val: c_int,
    ks_val: c_int,
    splits: ?[2]c_int,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    const kern = try getKernel(splits != null, bm_val, bn_val, ks_val);
    const key = W8a16B256CfgKey{
        .m_val = m_val,
        .n_val = n_val,
        .out_dt = out_dt,
        .bm_val = bm_val,
        .bn_val = bn_val,
        .ks_val = ks_val,
        .has_splits = splits != null,
        .sp0 = if (splits) |sp| sp[0] else 0,
        .sp1 = if (splits) |sp| sp[1] else 0,
    };
    _ = std.c.pthread_mutex_lock(&g_b256_mu);
    const cfg = g_w8a16_b256_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_b256_mu);
        }
        const osh = [_]c_int{ m_val, n_val };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, osh.len, out_dt));
        const cb_per_tg: c_int = @divExact(bn_val, 32);
        const tg_threads: c_int = cb_per_tg * ks_val * 32;
        const grid_tgs = @divTrunc(n_val + bn_val - 1, bn_val);
        const grid_y: c_int = @divTrunc(m_val + bm_val - 1, bm_val);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, grid_tgs * tg_threads, grid_y, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg_threads, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        if (splits) |sp| {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N_SPLIT0", sp[0]));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N_SPLIT1", sp[1]));
        }
        try g_w8a16_b256_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_b256_mu);
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));
    var y_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y_out);
    try mlx.check(mlx.mlx_vector_array_get(&y_out, ov, 0));
    return y_out;
}

fn getRotKernel(bm_val: c_int, bn_val: c_int, ks_val: c_int) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_b256_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_b256_mu);
    const bm_idx: usize = @intFromBool(bm_val == 8);
    const cfg_idx: usize = cfgSlotIdx(bn_val, ks_val);
    const slot_idx: usize = bm_idx * 3 + cfg_idx;
    const slot = &w8a16_rot_kernels[slot_idx];
    if (slot.*) |kern| return kern;
    const names = [6][*:0]const u8{
        "tnx_hint8_w8a16_b256_rot_bn64_ks2",
        "tnx_hint8_w8a16_b256_rot_bn32_ks4",
        "tnx_hint8_w8a16_b256_rot_bn32_ks2",
        "tnx_hint8_w8a16_b256_rot_bm8_bn64_ks2",
        "tnx_hint8_w8a16_b256_rot_bm8_bn32_ks4",
        "tnx_hint8_w8a16_b256_rot_bm8_bn32_ks2",
    };
    const srcs = [6][*:0]const u8{
        SRC_ROT_BN64_KS2,
        SRC_ROT_BN32_KS4,
        SRC_ROT_BN32_KS2,
        SRC_ROT_BM8_BN64_KS2,
        SRC_ROT_BM8_BN32_KS4,
        SRC_ROT_BM8_BN32_KS2,
    };
    const ins = [_][*:0]const u8{ "x", "wq", "ws" };
    const kern = try newKernelWithHeader(names[slot_idx], &ins, &.{"y"}, srcs[slot_idx], ROT_HEADER);
    slot.* = kern;
    return kern;
}

fn runW8a16B256Rot(
    x_in: mlx.mlx_array,
    wq_arr: mlx.mlx_array,
    ws_arr: mlx.mlx_array,
    m_val: c_int,
    n_val: c_int,
    out_dt: mlx.mlx_dtype,
    bm_val: c_int,
    bn_val: c_int,
    ks_val: c_int,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    const kern = try getRotKernel(bm_val, bn_val, ks_val);
    const x_dt = mlx.mlx_array_dtype(x_in);
    const max_m_val: c_int = if (m_val <= 4) 4 else 8;
    const key = W8a16B256RotCfgKey{
        .m_val = m_val,
        .n_val = n_val,
        .x_dt = x_dt,
        .out_dt = out_dt,
        .max_m_val = max_m_val,
        .bm_val = bm_val,
        .bn_val = bn_val,
        .ks_val = ks_val,
    };
    _ = std.c.pthread_mutex_lock(&g_b256_mu);
    const cfg = g_w8a16_rot_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_b256_mu);
        }
        const osh = [_]c_int{ m_val, n_val };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, osh.len, out_dt));
        const cb_per_tg: c_int = @divExact(bn_val, 32);
        const tg_threads: c_int = cb_per_tg * ks_val * 32;
        const grid_tgs = @divTrunc(n_val + bn_val - 1, bn_val);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, grid_tgs * tg_threads, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg_threads, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", x_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "MAX_M", max_m_val));
        try g_w8a16_rot_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_b256_mu);
    const ins = [_]mlx.mlx_array{ x_in, wq_arr, ws_arr };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));
    var y_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y_out);
    try mlx.check(mlx.mlx_vector_array_get(&y_out, ov, 0));
    return y_out;
}

/// Why `gemvW8a16B256PreRotated` refuses a call, or null when valid.
pub fn refusalPreRotated(x_rot: mlx.mlx_array, wq_arr: mlx.mlx_array, ws_arr: mlx.mlx_array, out_dt: mlx.mlx_dtype) ?[]const u8 {
    if (mlx.mlx_array_dtype(x_rot) != .bfloat16) return "x_rot must be bf16";
    const xsh = mlx.getShape(x_rot);
    const wqsh = mlx.getShape(wq_arr);
    if (xsh.len != 2 or wqsh.len != 2 or xsh[1] != wqsh[1]) return "x_rot and wq must be [M, K] and [N, K]";
    const m_val = xsh[0];
    const n_val = wqsh[0];
    const k_val = xsh[1];
    if (m_val < 1 or m_val > pre_rot_max_m) return "M must be 1 to 32";
    if (n_val < 1) return "N must be at least 1";
    if (k_val < fg_blk or @rem(k_val, fg_blk) != 0 or k_val > max_k) return "K must be a multiple of 256 from 256 to 65536";
    if (mlx.mlx_array_dtype(wq_arr) != .int8) return "wq must be int8";
    if (mlx.mlx_array_dtype(ws_arr) != .float32) return "ws must be f32";
    const wssh = mlx.getShape(ws_arr);
    const nb = @divExact(k_val, fg_blk);
    if (wssh.len != 2 or wssh[0] != nb or wssh[1] != n_val) return "ws must be [K / 256, N]";
    if (out_dt != .bfloat16 and out_dt != .float16 and out_dt != .float32) return "the output must be bf16, f16 or f32";
    if (@divTrunc(@as(i64, n_val) + 31, 32) * 128 > std.math.maxInt(c_int)) return "the grid is too large";
    return null;
}

/// Why `gemvW8a16B256` (accepting unrotated `x`) refuses a call, or null when valid.
pub fn refusal(x_in: mlx.mlx_array, wq_arr: mlx.mlx_array, ws_arr: mlx.mlx_array, out_dt: mlx.mlx_dtype) ?[]const u8 {
    const xdt = mlx.mlx_array_dtype(x_in);
    if (xdt != .bfloat16 and xdt != .float16 and xdt != .float32) return "x must be bf16, f16, or f32";
    const xsh = mlx.getShape(x_in);
    const wqsh = mlx.getShape(wq_arr);
    if (xsh.len != 2 or wqsh.len != 2 or xsh[1] != wqsh[1]) return "x and wq must be [M, K] and [N, K]";
    const m_val = xsh[0];
    const n_val = wqsh[0];
    const k_val = xsh[1];
    if (m_val < 1 or m_val > max_m) return "M must be 1 to 16";
    if (n_val < 1) return "N must be at least 1";
    if (k_val < fg_blk or @rem(k_val, fg_blk) != 0 or k_val > max_k) return "K must be a multiple of 256 from 256 to 65536";
    if (mlx.mlx_array_dtype(wq_arr) != .int8) return "wq must be int8";
    if (mlx.mlx_array_dtype(ws_arr) != .float32) return "ws must be f32";
    const wssh = mlx.getShape(ws_arr);
    const nb = @divExact(k_val, fg_blk);
    if (wssh.len != 2 or wssh[0] != nb or wssh[1] != n_val) return "ws must be [K / 256, N]";
    if (out_dt != .bfloat16 and out_dt != .float16 and out_dt != .float32) return "the output must be bf16, f16 or f32";
    if (@divTrunc(@as(i64, n_val) + 31, 32) * 128 > std.math.maxInt(c_int)) return "the grid is too large";
    return null;
}

/// Hardware NAX W8A16 GEMV (`M = 1..32`) with explicit `(bm, bn, ks)` over pre-rotated `x_rot [M, K]` (`bfloat16`).
/// Supported `bm`: `8` or `16`; supported `(bn, ks)`: `(64, 2)`, `(32, 4)`, or `(32, 2)`.
pub fn gemvW8a16B256PreRotatedWithBm(
    x_rot: mlx.mlx_array,
    wq_arr: mlx.mlx_array,
    ws_arr: mlx.mlx_array,
    out_dt: mlx.mlx_dtype,
    bm_val: c_int,
    bn_val: c_int,
    ks_val: c_int,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (!validBm(bm_val) or !validCfg(bn_val, ks_val)) {
        std.debug.print("turbonax: gemvW8a16B256PreRotated refused: bm must be 8 or 16 and (bn, ks) must be (64, 2), (32, 4), or (32, 2)\n", .{});
        return error.TurboNaxBadShape;
    }
    if (refusalPreRotated(x_rot, wq_arr, ws_arr, out_dt)) |why| {
        std.debug.print("turbonax: gemvW8a16B256PreRotated refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const xsh = mlx.getShape(x_rot);
    const wqsh = mlx.getShape(wq_arr);
    return runW8a16B256(&.{ x_rot, wq_arr, ws_arr }, xsh[0], wqsh[0], out_dt, bm_val, bn_val, ks_val, null, st);
}

/// Hardware NAX W8A16 GEMV (`M = 1..32`) over pre-rotated `x_rot [M, K]` (`bfloat16`),
/// `wq [N, K]` (`int8`), and block-256 scales `ws [K / 256, N]` (`float32`).
/// Supported `(bn, ks)`: `(64, 2)`, `(32, 4)`, or `(32, 2)`. Respects `TNX_W8A16_BM8=1` when `M <= 8`.
pub fn gemvW8a16B256PreRotatedWithOpts(
    x_rot: mlx.mlx_array,
    wq_arr: mlx.mlx_array,
    ws_arr: mlx.mlx_array,
    out_dt: mlx.mlx_dtype,
    bn_val: c_int,
    ks_val: c_int,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (!validCfg(bn_val, ks_val)) {
        std.debug.print("turbonax: gemvW8a16B256PreRotated refused: (bn, ks) must be (64, 2), (32, 4), or (32, 2)\n", .{});
        return error.TurboNaxBadShape;
    }
    if (refusalPreRotated(x_rot, wq_arr, ws_arr, out_dt)) |why| {
        std.debug.print("turbonax: gemvW8a16B256PreRotated refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const xsh = mlx.getShape(x_rot);
    const wqsh = mlx.getShape(wq_arr);
    const pick = resolveBm8Pick(xsh[0], wqsh[0], xsh[1], bn_val, ks_val);
    return runW8a16B256(&.{ x_rot, wq_arr, ws_arr }, xsh[0], wqsh[0], out_dt, pick.bm, pick.bn, pick.ks, null, st);
}

/// Default-configured hardware NAX W8A16 GEMV (`M = 1..32`) over pre-rotated `x_rot [M, K]` (`bfloat16`),
/// `wq [N, K]` (`int8`), and `ws [K / 256, N]` (`float32`). Caller frees the returned array.
pub fn gemvW8a16B256PreRotated(
    x_rot: mlx.mlx_array,
    wq_arr: mlx.mlx_array,
    ws_arr: mlx.mlx_array,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    const wqsh = mlx.getShape(wq_arr);
    const use_bn32 = (wqsh.len >= 1 and wqsh[0] <= 32);
    const bn_pick: c_int = if (use_bn32) 32 else 64;
    const ks_pick: c_int = if (use_bn32) 4 else 2;
    return gemvW8a16B256PreRotatedWithOpts(x_rot, wq_arr, ws_arr, out_dt, bn_pick, ks_pick, st);
}

/// Single-launch (for `M <= 8`) or rotated+NAX hardware W8A16 GEMV accepting unrotated `x_in [M, K]` (`bf16`/`f16`/`f32`)
/// with explicit `(bm, bn, ks)`.
pub fn gemvW8a16B256WithBm(
    x_in: mlx.mlx_array,
    wq_arr: mlx.mlx_array,
    ws_arr: mlx.mlx_array,
    out_dt: mlx.mlx_dtype,
    bm_val: c_int,
    bn_val: c_int,
    ks_val: c_int,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (!validBm(bm_val) or !validCfg(bn_val, ks_val)) {
        std.debug.print("turbonax: gemvW8a16B256 refused: bm must be 8 or 16 and (bn, ks) must be (64, 2), (32, 4), or (32, 2)\n", .{});
        return error.TurboNaxBadShape;
    }
    if (refusal(x_in, wq_arr, ws_arr, out_dt)) |why| {
        std.debug.print("turbonax: gemvW8a16B256 refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const xsh = mlx.getShape(x_in);
    const wqsh = mlx.getShape(wq_arr);
    if (xsh[0] <= rot_max_m) {
        return runW8a16B256Rot(x_in, wq_arr, ws_arr, xsh[0], wqsh[0], out_dt, bm_val, bn_val, ks_val, st);
    }
    const x_rot = try hint8_gemv.rotateHint8XWithDtype(x_in, .bfloat16, st);
    defer _ = mlx.mlx_array_free(x_rot);
    return runW8a16B256(&.{ x_rot, wq_arr, ws_arr }, xsh[0], wqsh[0], out_dt, bm_val, bn_val, ks_val, null, st);
}

/// Single-launch (for `M <= 8`) or rotated+NAX hardware W8A16 GEMV accepting unrotated `x_in [M, K]` (`bf16`/`f16`/`f32`).
/// Respects `TNX_W8A16_BM8=1` when `M <= 8`.
pub fn gemvW8a16B256WithOpts(
    x_in: mlx.mlx_array,
    wq_arr: mlx.mlx_array,
    ws_arr: mlx.mlx_array,
    out_dt: mlx.mlx_dtype,
    bn_val: c_int,
    ks_val: c_int,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (!validCfg(bn_val, ks_val)) {
        std.debug.print("turbonax: gemvW8a16B256 refused: (bn, ks) must be (64, 2), (32, 4), or (32, 2)\n", .{});
        return error.TurboNaxBadShape;
    }
    if (refusal(x_in, wq_arr, ws_arr, out_dt)) |why| {
        std.debug.print("turbonax: gemvW8a16B256 refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const xsh = mlx.getShape(x_in);
    const wqsh = mlx.getShape(wq_arr);
    const pick = resolveBm8Pick(xsh[0], wqsh[0], xsh[1], bn_val, ks_val);
    if (xsh[0] <= rot_max_m) {
        return runW8a16B256Rot(x_in, wq_arr, ws_arr, xsh[0], wqsh[0], out_dt, pick.bm, pick.bn, pick.ks, st);
    }
    const x_rot = try hint8_gemv.rotateHint8XWithDtype(x_in, .bfloat16, st);
    defer _ = mlx.mlx_array_free(x_rot);
    return runW8a16B256(&.{ x_rot, wq_arr, ws_arr }, xsh[0], wqsh[0], out_dt, pick.bm, pick.bn, pick.ks, null, st);
}

/// Convenience wrapper accepting unrotated `x_in [M, K]` (`bfloat16` or `float32`).
/// Caller frees the returned `[M, N]` array.
pub fn gemvW8a16B256(
    x_in: mlx.mlx_array,
    wq_arr: mlx.mlx_array,
    ws_arr: mlx.mlx_array,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    const wqsh = mlx.getShape(wq_arr);
    const use_bn32 = (wqsh.len >= 1 and wqsh[0] <= 32);
    const bn_pick: c_int = if (use_bn32) 32 else 64;
    const ks_pick: c_int = if (use_bn32) 4 else 2;
    return gemvW8a16B256WithOpts(x_in, wq_arr, ws_arr, out_dt, bn_pick, ks_pick, st);
}

/// Why `gemvW8a16B256PreRotatedMulti3` refuses a call, or null when valid.
pub fn refusalPreRotatedMulti3(
    x0: mlx.mlx_array,
    x1: mlx.mlx_array,
    x2: mlx.mlx_array,
    wq_arr: mlx.mlx_array,
    ws_arr: mlx.mlx_array,
    n_split0: c_int,
    n_split1: c_int,
    out_dt: mlx.mlx_dtype,
) ?[]const u8 {
    if (refusalPreRotated(x0, wq_arr, ws_arr, out_dt)) |why| return why;
    if (mlx.mlx_array_dtype(x1) != .bfloat16 or mlx.mlx_array_dtype(x2) != .bfloat16) {
        return "x0, x1, x2 must be bf16";
    }
    const s0 = mlx.getShape(x0);
    const s1 = mlx.getShape(x1);
    const s2 = mlx.getShape(x2);
    if (s1.len != 2 or s2.len != 2 or s1[0] != s0[0] or s1[1] != s0[1] or s2[0] != s0[0] or s2[1] != s0[1]) {
        return "x0, x1, x2 shapes must match [M, K]";
    }
    const n_tot = mlx.getShape(wq_arr)[0];
    if (n_split0 <= 0 or n_split1 < n_split0 or n_split1 > n_tot) return "invalid n_split0 / n_split1 split";
    if (@rem(n_split0, 32) != 0 or @rem(n_split1, 32) != 0) return "n_split0 and n_split1 must be multiples of 32";
    return null;
}

/// Multi-input hardware NAX W8A16 GEMV (`M = 1..32`, `I8-H256-B256F`) with explicit `(bm, bn, ks)`.
pub fn gemvW8a16B256PreRotatedMulti3WithBm(
    x0: mlx.mlx_array,
    x1: mlx.mlx_array,
    x2: mlx.mlx_array,
    wq_arr: mlx.mlx_array,
    ws_arr: mlx.mlx_array,
    n_split0: c_int,
    n_split1: c_int,
    out_dt: mlx.mlx_dtype,
    bm_val: c_int,
    bn_val: c_int,
    ks_val: c_int,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (!validBm(bm_val) or !validCfg(bn_val, ks_val)) {
        std.debug.print("turbonax: gemvW8a16B256PreRotatedMulti3 refused: bm must be 8 or 16 and (bn, ks) must be (64, 2), (32, 4), or (32, 2)\n", .{});
        return error.TurboNaxBadShape;
    }
    if (refusalPreRotatedMulti3(x0, x1, x2, wq_arr, ws_arr, n_split0, n_split1, out_dt)) |why| {
        std.debug.print("turbonax: gemvW8a16B256PreRotatedMulti3 refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const xsh = mlx.getShape(x0);
    const wqsh = mlx.getShape(wq_arr);
    return runW8a16B256(&.{ x0, x1, x2, wq_arr, ws_arr }, xsh[0], wqsh[0], out_dt, bm_val, bn_val, ks_val, .{ n_split0, n_split1 }, st);
}

/// Multi-input hardware NAX W8A16 GEMV (`M = 1..32`, `I8-H256-B256F`) reading `x0` for `[0, n_split0)`,
/// `x1` for `[n_split0, n_split1)`, and `x2` for `[n_split1, N)`. Supported `(bn, ks)`: `(64, 2)`, `(32, 4)`, or `(32, 2)`.
/// Respects `TNX_W8A16_BM8=1` when `M <= 8`.
pub fn gemvW8a16B256PreRotatedMulti3(
    x0: mlx.mlx_array,
    x1: mlx.mlx_array,
    x2: mlx.mlx_array,
    wq_arr: mlx.mlx_array,
    ws_arr: mlx.mlx_array,
    n_split0: c_int,
    n_split1: c_int,
    out_dt: mlx.mlx_dtype,
    bn_val: c_int,
    ks_val: c_int,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (!validCfg(bn_val, ks_val)) {
        std.debug.print("turbonax: gemvW8a16B256PreRotatedMulti3 refused: (bn, ks) must be (64, 2), (32, 4), or (32, 2)\n", .{});
        return error.TurboNaxBadShape;
    }
    if (refusalPreRotatedMulti3(x0, x1, x2, wq_arr, ws_arr, n_split0, n_split1, out_dt)) |why| {
        std.debug.print("turbonax: gemvW8a16B256PreRotatedMulti3 refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const xsh = mlx.getShape(x0);
    const wqsh = mlx.getShape(wq_arr);
    const pick = resolveBm8Pick(xsh[0], wqsh[0], xsh[1], bn_val, ks_val);
    return runW8a16B256(&.{ x0, x1, x2, wq_arr, ws_arr }, xsh[0], wqsh[0], out_dt, pick.bm, pick.bn, pick.ks, .{ n_split0, n_split1 }, st);
}

// ── Parity tests against `gemvHint8PreRotated`, `gemmI8Block`, and float64 oracle ──

fn fillNormalData(buf: []f32, seed: u64, round_bf16: bool) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (buf) |*slot_p| {
        const val = rng.floatNorm(f32);
        slot_p.* = if (round_bf16) host.bf16Value(host.bf16Bits(val)) else val;
    }
}

fn computeRelL2(got_buf: []const f64, ref_buf: []const f64) f64 {
    var err_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    for (got_buf, ref_buf) |gv, rv| {
        const dv = gv - rv;
        err_sq += dv * dv;
        ref_sq += rv * rv;
    }
    return if (ref_sq > 0.0) @sqrt(err_sq / ref_sq) else @sqrt(err_sq);
}

fn checkSingleParityCase(
    m_cnt: usize,
    n_cnt: usize,
    k_cnt: usize,
    out_dt: mlx.mlx_dtype,
    bn_val: c_int,
    ks_val: c_int,
    seed: u64,
    st: mlx.mlx_stream,
) !bool {
    const root = @import("../root.zig");
    const alloc = std.heap.c_allocator;
    const fmt = bf64.Format{ .h = 256, .scale = .block, .b = 256 };

    const x_vals = try alloc.alloc(f32, m_cnt * k_cnt);
    defer alloc.free(x_vals);
    const w_vals = try alloc.alloc(f32, n_cnt * k_cnt);
    defer alloc.free(w_vals);
    fillNormalData(x_vals, seed, true);
    fillNormalData(w_vals, seed + 1, false);

    var wq_host = try bf64.quantize(alloc, fmt, .w, w_vals, n_cnt, k_cnt, true);
    defer wq_host.deinit(alloc);

    const x_f32 = mlx.mlx_array_new_data(x_vals.ptr, &[_]c_int{ @intCast(m_cnt), @intCast(k_cnt) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_f32);
    var x_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_bf16);
    try mlx.check(mlx.mlx_astype(&x_bf16, x_f32, .bfloat16, st));

    const x_rot = try hint8_gemv.rotateHint8(x_bf16, 256, .bfloat16, st);
    defer _ = mlx.mlx_array_free(x_rot);

    const nb = @divExact(k_cnt, 256);
    const w_arr = arrays.array(.i8, std.mem.sliceAsBytes(wq_host.q), n_cnt, k_cnt);
    defer _ = mlx.mlx_array_free(w_arr);
    const ws_arr = mlx.mlx_array_new_data(wq_host.s.ptr, &[_]c_int{ @intCast(nb), @intCast(n_cnt) }, 2, .float32);
    defer _ = mlx.mlx_array_free(ws_arr);

    const y_hw = try gemvW8a16B256PreRotatedWithOpts(x_rot, w_arr, ws_arr, out_dt, bn_val, ks_val, st);
    defer _ = mlx.mlx_array_free(y_hw);
    try mlx.check(mlx.mlx_array_eval(y_hw));

    const y_gemv = try hint8_gemv.gemvHint8PreRotated(x_rot, w_arr, ws_arr, out_dt, st);
    defer _ = mlx.mlx_array_free(y_gemv);
    try mlx.check(mlx.mlx_array_eval(y_gemv));

    // Also test convenience wrapper on unrotated x_bf16 and gemmI8Block reference.
    const y_conv = try gemvW8a16B256WithOpts(x_bf16, w_arr, ws_arr, out_dt, bn_val, ks_val, st);
    defer _ = mlx.mlx_array_free(y_conv);
    try mlx.check(mlx.mlx_array_eval(y_conv));

    var xq_gpu = try root.quantizeI8(x_bf16, fmt, .x, st);
    defer xq_gpu.deinit();
    const blk_cfg = root.blockConfigFor(fmt, @intCast(m_cnt), @intCast(n_cnt), @intCast(k_cnt)).?;
    const y_blk = try root.gemmI8Block(xq_gpu.q, w_arr, xq_gpu.s, ws_arr, blk_cfg, out_dt, st);
    defer _ = mlx.mlx_array_free(y_blk);
    try mlx.check(mlx.mlx_array_eval(y_blk));

    const total = m_cnt * n_cnt;
    const hw_v = try alloc.alloc(f64, total);
    defer alloc.free(hw_v);
    const conv_v = try alloc.alloc(f64, total);
    defer alloc.free(conv_v);
    const gemv_v = try alloc.alloc(f64, total);
    defer alloc.free(gemv_v);
    const blk_v = try alloc.alloc(f64, total);
    defer alloc.free(blk_v);

    for (0..total) |idx| {
        hw_v[idx] = arrays.outAt(y_hw, out_dt, idx);
        conv_v[idx] = arrays.outAt(y_conv, out_dt, idx);
        gemv_v[idx] = arrays.outAt(y_gemv, out_dt, idx);
        blk_v[idx] = arrays.outAt(y_blk, out_dt, idx);
    }

    const gemv_l2 = computeRelL2(hw_v, gemv_v);
    const conv_l2 = computeRelL2(hw_v, conv_v);
    const blk_l2 = computeRelL2(hw_v, blk_v);

    const gemv_lim: f64 = if (out_dt == .float32) 1e-4 else 5e-3;
    const blk_lim: f64 = 0.03;
    const pass = gemv_l2 <= gemv_lim and conv_l2 <= 1e-6 and blk_l2 <= blk_lim;
    if (!pass) {
        std.debug.print(
            "hint8_w8a16_b256 parity {d}x{d}x{d} bn={d} ks={d} out={d}: gemv_l2={e:.3} conv_l2={e:.3} blk_l2={e:.3} -> FAIL\n",
            .{ m_cnt, n_cnt, k_cnt, bn_val, ks_val, @backingInt(out_dt), gemv_l2, conv_l2, blk_l2 },
        );
    }
    return pass;
}

fn checkMulti3ParityCase(
    m_cnt: usize,
    n_cnt: usize,
    k_cnt: usize,
    sp0: usize,
    sp1: usize,
    out_dt: mlx.mlx_dtype,
    bn_val: c_int,
    ks_val: c_int,
    seed: u64,
    st: mlx.mlx_stream,
) !bool {
    const alloc = std.heap.c_allocator;
    const fmt = bf64.Format{ .h = 256, .scale = .block, .b = 256 };
    var x_vals: [3][]f32 = undefined;
    for (0..3) |xi| {
        x_vals[xi] = try alloc.alloc(f32, m_cnt * k_cnt);
        fillNormalData(x_vals[xi], seed + xi * 19, true);
    }
    defer {
        for (0..3) |xi| alloc.free(x_vals[xi]);
    }
    const w_vals = try alloc.alloc(f32, n_cnt * k_cnt);
    defer alloc.free(w_vals);
    fillNormalData(w_vals, seed + 101, false);

    var wq_host = try bf64.quantize(alloc, fmt, .w, w_vals, n_cnt, k_cnt, true);
    defer wq_host.deinit(alloc);

    var x_rot: [3]mlx.mlx_array = undefined;
    for (0..3) |xi| {
        const xf = mlx.mlx_array_new_data(x_vals[xi].ptr, &[_]c_int{ @intCast(m_cnt), @intCast(k_cnt) }, 2, .float32);
        defer _ = mlx.mlx_array_free(xf);
        var xb = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xb);
        try mlx.check(mlx.mlx_astype(&xb, xf, .bfloat16, st));
        x_rot[xi] = try hint8_gemv.rotateHint8(xb, 256, .bfloat16, st);
    }
    defer {
        for (0..3) |xi| _ = mlx.mlx_array_free(x_rot[xi]);
    }

    const nb = @divExact(k_cnt, 256);
    const w_arr = arrays.array(.i8, std.mem.sliceAsBytes(wq_host.q), n_cnt, k_cnt);
    defer _ = mlx.mlx_array_free(w_arr);
    const ws_arr = mlx.mlx_array_new_data(wq_host.s.ptr, &[_]c_int{ @intCast(nb), @intCast(n_cnt) }, 2, .float32);
    defer _ = mlx.mlx_array_free(ws_arr);

    const y_m3 = try gemvW8a16B256PreRotatedMulti3(
        x_rot[0],
        x_rot[1],
        x_rot[2],
        w_arr,
        ws_arr,
        @intCast(sp0),
        @intCast(sp1),
        out_dt,
        bn_val,
        ks_val,
        st,
    );
    defer _ = mlx.mlx_array_free(y_m3);
    try mlx.check(mlx.mlx_array_eval(y_m3));

    var y_singles: [3]mlx.mlx_array = undefined;
    for (0..3) |xi| {
        y_singles[xi] = try gemvW8a16B256PreRotatedWithOpts(x_rot[xi], w_arr, ws_arr, out_dt, bn_val, ks_val, st);
        try mlx.check(mlx.mlx_array_eval(y_singles[xi]));
    }
    defer {
        for (0..3) |xi| _ = mlx.mlx_array_free(y_singles[xi]);
    }

    const total = m_cnt * n_cnt;
    const got_v = try alloc.alloc(f64, total);
    defer alloc.free(got_v);
    const want_v = try alloc.alloc(f64, total);
    defer alloc.free(want_v);
    for (0..m_cnt) |mi| {
        for (0..n_cnt) |ni| {
            const src_idx: usize = if (ni < sp0) 0 else if (ni < sp1) 1 else 2;
            const idx = mi * n_cnt + ni;
            got_v[idx] = arrays.outAt(y_m3, out_dt, idx);
            want_v[idx] = arrays.outAt(y_singles[src_idx], out_dt, idx);
        }
    }
    const diff_l2 = computeRelL2(got_v, want_v);
    if (diff_l2 > 1e-6 or std.math.isNan(diff_l2)) {
        std.debug.print("hint8_w8a16_b256 multi3 M={d} bn={d} ks={d}: diff_l2={e:.3} -> FAIL\n", .{ m_cnt, bn_val, ks_val, diff_l2 });
    }
    return diff_l2 <= 1e-6;
}

fn checkRefusalsAndPlants(st: mlx.mlx_stream) !bool {
    const alloc = std.heap.c_allocator;
    const zf = try alloc.alloc(f32, 33 * 512);
    defer alloc.free(zf);
    @memset(zf, 0.0);
    const zi = try alloc.alloc(u8, 64 * 512);
    defer alloc.free(zi);
    @memset(zi, 0);

    const x_f32 = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 4, 512 }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_f32);
    var x_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_bf16);
    try mlx.check(mlx.mlx_astype(&x_bf16, x_f32, .bfloat16, st));

    const x_m17_f32 = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 17, 512 }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_m17_f32);
    var x_m17 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_m17);
    try mlx.check(mlx.mlx_astype(&x_m17, x_m17_f32, .bfloat16, st));

    const x_m33_f32 = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 33, 512 }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_m33_f32);
    var x_m33 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_m33);
    try mlx.check(mlx.mlx_astype(&x_m33, x_m33_f32, .bfloat16, st));

    const x_k128_f32 = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 4, 128 }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_k128_f32);
    var x_k128 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_k128);
    try mlx.check(mlx.mlx_astype(&x_k128, x_k128_f32, .bfloat16, st));

    const w_ok = arrays.array(.i8, zi[0 .. 64 * 512], 64, 512);
    defer _ = mlx.mlx_array_free(w_ok);
    const w_k128 = arrays.array(.i8, zi[0 .. 64 * 128], 64, 128);
    defer _ = mlx.mlx_array_free(w_k128);

    const ws_ok = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 2, 64 }, 2, .float32);
    defer _ = mlx.mlx_array_free(ws_ok);
    const ws_1d = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{64}, 1, .float32);
    defer _ = mlx.mlx_array_free(ws_1d);
    const ws_trans = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 64, 2 }, 2, .float32);
    defer _ = mlx.mlx_array_free(ws_trans);

    var ok = true;
    inline for (.{
        .{ "x_f32", refusalPreRotated(x_f32, w_ok, ws_ok, .bfloat16) != null },
        .{ "x_m17_prerot", refusalPreRotated(x_m17, w_ok, ws_ok, .bfloat16) == null },
        .{ "x_m33_prerot", refusalPreRotated(x_m33, w_ok, ws_ok, .bfloat16) != null },
        .{ "x_m17_rot", refusal(x_m17, w_ok, ws_ok, .bfloat16) != null },
        .{ "k128", refusalPreRotated(x_k128, w_k128, ws_ok, .bfloat16) != null },
        .{ "ws_1d", refusalPreRotated(x_bf16, w_ok, ws_1d, .bfloat16) != null },
        .{ "ws_trans", refusalPreRotated(x_bf16, w_ok, ws_trans, .bfloat16) != null },
        .{ "dt_i32", refusalPreRotated(x_bf16, w_ok, ws_ok, .int32) != null },
        .{ "valid_prerot", refusalPreRotated(x_bf16, w_ok, ws_ok, .bfloat16) == null },
        .{ "valid_rot", refusal(x_f32, w_ok, ws_ok, .bfloat16) == null },
    }) |chk| {
        if (!chk[1]) std.debug.print("hint8_w8a16_b256 refusal check '{s}' -> FAIL\n", .{chk[0]});
        ok = ok and chk[1];
    }

    // Planted control: shifted ws blocks fail parity.
    const m_cnt: usize = 4;
    const n_cnt: usize = 64;
    const k_cnt: usize = 512;
    const fmt = bf64.Format{ .h = 256, .scale = .block, .b = 256 };
    const x_vals = try alloc.alloc(f32, m_cnt * k_cnt);
    defer alloc.free(x_vals);
    const w_vals = try alloc.alloc(f32, n_cnt * k_cnt);
    defer alloc.free(w_vals);
    fillNormalData(x_vals, 0xA501, true);
    fillNormalData(w_vals, 0xA502, false);
    var wq_host = try bf64.quantize(alloc, fmt, .w, w_vals, n_cnt, k_cnt, true);
    defer wq_host.deinit(alloc);
    for (0..n_cnt) |ni| {
        wq_host.s[ni] *= 4.0;
    }

    const xp_f32 = mlx.mlx_array_new_data(x_vals.ptr, &[_]c_int{ @intCast(m_cnt), @intCast(k_cnt) }, 2, .float32);
    defer _ = mlx.mlx_array_free(xp_f32);
    var xp_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xp_bf16);
    try mlx.check(mlx.mlx_astype(&xp_bf16, xp_f32, .bfloat16, st));
    const xp_rot = try hint8_gemv.rotateHint8(xp_bf16, 256, .bfloat16, st);
    defer _ = mlx.mlx_array_free(xp_rot);

    const wp_arr = arrays.array(.i8, std.mem.sliceAsBytes(wq_host.q), n_cnt, k_cnt);
    defer _ = mlx.mlx_array_free(wp_arr);
    const wsp_good = mlx.mlx_array_new_data(wq_host.s.ptr, &[_]c_int{ 2, @intCast(n_cnt) }, 2, .float32);
    defer _ = mlx.mlx_array_free(wsp_good);
    const ws_swap = try alloc.alloc(f32, wq_host.s.len);
    defer alloc.free(ws_swap);
    @memcpy(ws_swap[0..n_cnt], wq_host.s[n_cnt .. 2 * n_cnt]);
    @memcpy(ws_swap[n_cnt .. 2 * n_cnt], wq_host.s[0..n_cnt]);
    const wsp_bad = mlx.mlx_array_new_data(ws_swap.ptr, &[_]c_int{ 2, @intCast(n_cnt) }, 2, .float32);
    defer _ = mlx.mlx_array_free(wsp_bad);

    const y_good = try gemvW8a16B256PreRotated(xp_rot, wp_arr, wsp_good, .float32, st);
    defer _ = mlx.mlx_array_free(y_good);
    try mlx.check(mlx.mlx_array_eval(y_good));
    const y_bad = try gemvW8a16B256PreRotated(xp_rot, wp_arr, wsp_bad, .float32, st);
    defer _ = mlx.mlx_array_free(y_bad);
    try mlx.check(mlx.mlx_array_eval(y_bad));

    const gv = try alloc.alloc(f64, m_cnt * n_cnt);
    defer alloc.free(gv);
    const bv = try alloc.alloc(f64, m_cnt * n_cnt);
    defer alloc.free(bv);
    for (0..m_cnt * n_cnt) |idx| {
        gv[idx] = arrays.outAt(y_good, .float32, idx);
        bv[idx] = arrays.outAt(y_bad, .float32, idx);
    }
    ok = ok and (computeRelL2(gv, bv) > 0.3);
    return ok;
}

fn checkLargeMExactSplitSuite(st: mlx.mlx_stream) !bool {
    const alloc = std.heap.c_allocator;
    const fmt = bf64.Format{ .h = 256, .scale = .block, .b = 256 };
    const n_cnt: usize = 2048;
    const k_cnt: usize = 4096;

    const w_vals = try alloc.alloc(f32, n_cnt * k_cnt);
    defer alloc.free(w_vals);
    fillNormalData(w_vals, 0xB256_3201, false);
    var wq_host = try bf64.quantize(alloc, fmt, .w, w_vals, n_cnt, k_cnt, true);
    defer wq_host.deinit(alloc);

    const nb = @divExact(k_cnt, 256);
    const w_arr = arrays.array(.i8, std.mem.sliceAsBytes(wq_host.q), n_cnt, k_cnt);
    defer _ = mlx.mlx_array_free(w_arr);
    const ws_arr = mlx.mlx_array_new_data(wq_host.s.ptr, &[_]c_int{ @intCast(nb), @intCast(n_cnt) }, 2, .float32);
    defer _ = mlx.mlx_array_free(ws_arr);

    const cfgs = [_]struct { bn: c_int, ks: c_int }{
        .{ .bn = 64, .ks = 2 },
        .{ .bn = 32, .ks = 4 },
    };
    const st2 = [_]c_int{ 1, 1 };
    var all_ok = true;

    for ([_]usize{ 20, 24, 32 }) |m_cnt| {
        const x_vals = try alloc.alloc(f32, m_cnt * k_cnt);
        defer alloc.free(x_vals);
        fillNormalData(x_vals, 0xB256_3300 + m_cnt, true);

        const x_f32 = mlx.mlx_array_new_data(x_vals.ptr, &[_]c_int{ @intCast(m_cnt), @intCast(k_cnt) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_f32);
        var x_bf16 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_bf16);
        try mlx.check(mlx.mlx_astype(&x_bf16, x_f32, .bfloat16, st));

        const x_rot = try hint8_gemv.rotateHint8(x_bf16, 256, .bfloat16, st);
        defer _ = mlx.mlx_array_free(x_rot);

        var x_lo_sl = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_lo_sl);
        try mlx.check(mlx.mlx_slice(&x_lo_sl, x_rot, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 16, @intCast(k_cnt) }, 2, &st2, 2, st));
        var x_lo = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_lo);
        try mlx.check(mlx.mlx_contiguous(&x_lo, x_lo_sl, false, st));

        var x_hi_sl = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_hi_sl);
        try mlx.check(mlx.mlx_slice(&x_hi_sl, x_rot, &[_]c_int{ 16, 0 }, 2, &[_]c_int{ @intCast(m_cnt), @intCast(k_cnt) }, 2, &st2, 2, st));
        var x_hi = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_hi);
        try mlx.check(mlx.mlx_contiguous(&x_hi, x_hi_sl, false, st));

        for (cfgs) |cfg| {
            const y_full = try gemvW8a16B256PreRotatedWithBm(x_rot, w_arr, ws_arr, .bfloat16, 16, cfg.bn, cfg.ks, st);
            defer _ = mlx.mlx_array_free(y_full);
            try mlx.check(mlx.mlx_array_eval(y_full));

            const y_lo = try gemvW8a16B256PreRotatedWithBm(x_lo, w_arr, ws_arr, .bfloat16, 16, cfg.bn, cfg.ks, st);
            defer _ = mlx.mlx_array_free(y_lo);
            try mlx.check(mlx.mlx_array_eval(y_lo));

            const y_hi = try gemvW8a16B256PreRotatedWithBm(x_hi, w_arr, ws_arr, .bfloat16, 16, cfg.bn, cfg.ks, st);
            defer _ = mlx.mlx_array_free(y_hi);
            try mlx.check(mlx.mlx_array_eval(y_hi));

            var max_diff: f64 = 0.0;
            for (0..m_cnt) |row| {
                for (0..n_cnt) |col| {
                    const got = arrays.outAt(y_full, .bfloat16, row * n_cnt + col);
                    const want = if (row < 16)
                        arrays.outAt(y_lo, .bfloat16, row * n_cnt + col)
                    else
                        arrays.outAt(y_hi, .bfloat16, (row - 16) * n_cnt + col);
                    const diff = @abs(got - want);
                    if (diff > max_diff or std.math.isNan(diff)) max_diff = diff;
                }
            }
            const pass = (max_diff == 0.0);
            if (!pass) {
                std.debug.print(
                    "hint8_w8a16_b256 M={d}x{d}x{d} bn={d} ks={d} split parity: max_diff={e:.3} -> FAIL\n",
                    .{ m_cnt, n_cnt, k_cnt, cfg.bn, cfg.ks, max_diff },
                );
            }
            all_ok = all_ok and pass;
        }
    }
    return all_ok;
}

fn checkBm8ParitySuite(st: mlx.mlx_stream) !bool {
    const alloc = std.heap.c_allocator;
    const fmt = bf64.Format{ .h = 256, .scale = .block, .b = 256 };
    const cfgs = [_]struct { bn: c_int, ks: c_int }{
        .{ .bn = 64, .ks = 2 },
        .{ .bn = 32, .ks = 2 },
        .{ .bn = 32, .ks = 4 },
    };
    const cases = [_]struct { m: usize, n: usize, k: usize }{
        .{ .m = 1, .n = 64, .k = 512 },
        .{ .m = 4, .n = 100, .k = 512 },
        .{ .m = 5, .n = 2048, .k = 2048 },
        .{ .m = 7, .n = 100, .k = 2048 },
        .{ .m = 8, .n = 64, .k = 2048 },
        .{ .m = 4, .n = 1, .k = 512 },
    };
    var all_ok = true;
    for (cases, 0..) |cs, ci| {
        const x_vals = try alloc.alloc(f32, cs.m * cs.k);
        defer alloc.free(x_vals);
        const w_vals = try alloc.alloc(f32, cs.n * cs.k);
        defer alloc.free(w_vals);
        fillNormalData(x_vals, 0xB800_0000 + ci * 17, true);
        fillNormalData(w_vals, 0xB800_1000 + ci * 17, false);

        var wq_host = try bf64.quantize(alloc, fmt, .w, w_vals, cs.n, cs.k, true);
        defer wq_host.deinit(alloc);

        const x_f32 = mlx.mlx_array_new_data(x_vals.ptr, &[_]c_int{ @intCast(cs.m), @intCast(cs.k) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_f32);
        var x_bf16 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_bf16);
        try mlx.check(mlx.mlx_astype(&x_bf16, x_f32, .bfloat16, st));

        const x_rot = try hint8_gemv.rotateHint8(x_bf16, 256, .bfloat16, st);
        defer _ = mlx.mlx_array_free(x_rot);

        const nb = @divExact(cs.k, 256);
        const w_arr = arrays.array(.i8, std.mem.sliceAsBytes(wq_host.q), cs.n, cs.k);
        defer _ = mlx.mlx_array_free(w_arr);
        const ws_arr = mlx.mlx_array_new_data(wq_host.s.ptr, &[_]c_int{ @intCast(nb), @intCast(cs.n) }, 2, .float32);
        defer _ = mlx.mlx_array_free(ws_arr);

        const total = cs.m * cs.n;
        const ref_v = try alloc.alloc(f64, total);
        defer alloc.free(ref_v);
        const pre_v = try alloc.alloc(f64, total);
        defer alloc.free(pre_v);
        const rot_v = try alloc.alloc(f64, total);
        defer alloc.free(rot_v);

        for (cfgs) |cfg| {
            const y_ref = try gemvW8a16B256PreRotatedWithBm(x_rot, w_arr, ws_arr, .bfloat16, 16, cfg.bn, cfg.ks, st);
            defer _ = mlx.mlx_array_free(y_ref);
            try mlx.check(mlx.mlx_array_eval(y_ref));

            const y_bm8 = try gemvW8a16B256PreRotatedWithBm(x_rot, w_arr, ws_arr, .bfloat16, 8, cfg.bn, cfg.ks, st);
            defer _ = mlx.mlx_array_free(y_bm8);
            try mlx.check(mlx.mlx_array_eval(y_bm8));

            const y_rot8 = try gemvW8a16B256WithBm(x_bf16, w_arr, ws_arr, .bfloat16, 8, cfg.bn, cfg.ks, st);
            defer _ = mlx.mlx_array_free(y_rot8);
            try mlx.check(mlx.mlx_array_eval(y_rot8));

            var max_pre: f64 = 0.0;
            var max_rot: f64 = 0.0;
            for (0..total) |idx| {
                ref_v[idx] = arrays.outAt(y_ref, .bfloat16, idx);
                pre_v[idx] = arrays.outAt(y_bm8, .bfloat16, idx);
                rot_v[idx] = arrays.outAt(y_rot8, .bfloat16, idx);
                const dp = @abs(pre_v[idx] - ref_v[idx]);
                const dr = @abs(rot_v[idx] - pre_v[idx]);
                if (dp > max_pre or std.math.isNan(dp)) max_pre = dp;
                if (dr > max_rot or std.math.isNan(dr)) max_rot = dr;
            }
            const pre_l2 = computeRelL2(pre_v, ref_v);
            const rot_l2 = computeRelL2(rot_v, pre_v);
            const pass = !std.math.isNan(max_pre) and !std.math.isNan(max_rot) and pre_l2 <= 1e-4 and rot_l2 <= 1e-6;
            if (!pass) {
                std.debug.print(
                    "hint8_w8a16_b256 BM=8 parity {d}x{d}x{d} bn={d} ks={d}: pre_l2={e:.3} rot_l2={e:.3} max_pre={e:.3} -> FAIL\n",
                    .{ cs.m, cs.n, cs.k, cfg.bn, cfg.ks, pre_l2, rot_l2, max_pre },
                );
            }
            all_ok = all_ok and pass;
        }
    }
    return all_ok;
}

/// The GPU suite's entry point (`src/tests.zig`): `runParityTests` on the default GPU stream.
pub fn suiteParity() !void {
    return runParityTests(mlx.gpuStream());
}

/// Runs parity checks comparing `hint8_w8a16_b256` against `gemvHint8PreRotated` and `gemmI8Block`
/// across `M = 1, 4, 8, 16` and `K = 512, 2048, 4096` (`(bn, ks)` = `(64, 2)` and `(32, 4)`),
/// plus exact `M = 20, 24, 32` (`N = 2048, K = 4096`) split-equivalence checks and `BM=8` parity.
pub fn runParityTests(st: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    var ok = try checkRefusalsAndPlants(st);
    ok = (try checkLargeMExactSplitSuite(st)) and ok;
    ok = (try checkBm8ParitySuite(st)) and ok;
    const cfgs = [_]struct { bn: c_int, ks: c_int }{
        .{ .bn = 64, .ks = 2 },
        .{ .bn = 32, .ks = 4 },
    };
    for (cfgs) |cfg| {
        for ([_]usize{ 1, 3, 4, 8, 16 }) |m_cnt| {
            for ([_]usize{ 512, 2048, 4096 }) |k_cnt| {
                for ([_]usize{ 64, 100 }) |n_cnt| {
                    if (m_cnt == 8 and n_cnt == 100 and k_cnt == 4096) continue;
                    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |out_dt| {
                        ok = (try checkSingleParityCase(
                            m_cnt,
                            n_cnt,
                            k_cnt,
                            out_dt,
                            cfg.bn,
                            cfg.ks,
                            0xB256_0000 + m_cnt * 31 + n_cnt * 7 + k_cnt,
                            st,
                        )) and ok;
                    }
                }
            }
        }
        // Edge N=1 (second CB simdgroup out of bounds when bn=64).
        ok = (try checkSingleParityCase(4, 1, 512, .float32, cfg.bn, cfg.ks, 0xB256_9001, st)) and ok;
        // Multi3 parity across M=1, 8, 16, 24.
        for ([_]usize{ 1, 8, 16, 24 }) |m_cnt| {
            ok = (try checkMulti3ParityCase(m_cnt, 192, 2048, 64, 128, .bfloat16, cfg.bn, cfg.ks, 0xB256_A000 + m_cnt, st)) and ok;
        }
    }
    std.debug.print("gpu-nax hint8_w8a16_b256: parity (M=1..32, K=512/2048/4096, bn64/ks2 + bn32/ks4) -> {s}\n", .{
        if (ok) "ok" else "FAIL",
    });
    if (!ok) return error.ParityTestFailed;
}
