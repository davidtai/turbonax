//! Native HINT8 decode GEMV (`M = 1..16`, DRAM-bandwidth optimal): rotates `x [M, K]` (bf16 or f32) in f32 via
//! `splitmix64` signs + radix-2 FWHT (`invSqrt(H_BLK)`) without quantizing activations, then streams pre-rotated
//! HINT8 weights `wq [N, K]` int8 via coalesced `uint4` loads and multiplies by `ws` (`[K / B, N]` f32 block-major,
//! or `[N]` f32 when `B == K`).
//!
//! Imports from the consumer's `sdk`: `mlx`, `mlx_device`.

const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const bf64 = @import("w8a8_block_f64.zig");
const host = @import("../host.zig");
const arrays = @import("../arrays.zig");

pub const SOURCE = @embedFile("hint8_gemv.metal");
pub const HEADER = @embedFile("../mpp.metal");
pub const NARROW_SOURCE = @embedFile("hint8_nax_narrow.metal");
pub const W8A16_NAX_SOURCE = @embedFile("hint8_w8a16_nax.metal");
pub const W8A16_HW_SOURCE = @embedFile("hint8_w8a16_hw.metal");
pub const W8A16_TG_SOURCE = @embedFile("hint8_w8a16_tg.metal");
pub const SGM8_SOURCE = @embedFile("hint8_gemv_sgm8.metal");
pub const SGM8_HEADER: [*:0]const u8 = "#include <metal_simdgroup_matrix>\n";
const SRC_STEP1: [*:0]const u8 = "#define HINT8_STEP 1\n#define IS_ROW_MODE 0\n" ++ SOURCE;
const SRC_STEP3_BLK: [*:0]const u8 = "#define HINT8_STEP 3\n#define IS_ROW_MODE 0\n" ++ SOURCE;
const SRC_STEP3_ROW: [*:0]const u8 = "#define HINT8_STEP 3\n#define IS_ROW_MODE 1\n" ++ SOURCE;
const SRC_STEP4_BLK: [*:0]const u8 = "#define HINT8_STEP 4\n#define IS_ROW_MODE 0\n" ++ SOURCE;
const SRC_STEP4_ROW: [*:0]const u8 = "#define HINT8_STEP 4\n#define IS_ROW_MODE 1\n" ++ SOURCE;
const SRC_STEP7: [*:0]const u8 = "#define HINT8_STEP 7\n#define IS_ROW_MODE 0\n" ++ SOURCE;
const SRC_NARROW_RF_64_4: [*:0]const u8 = "#define NARROW_OP 1\n#define IS_BLOCK 0\n#define BN 64\n#define NSG 4\n" ++ NARROW_SOURCE;
const SRC_NARROW_RF_64_2: [*:0]const u8 = "#define NARROW_OP 1\n#define IS_BLOCK 0\n#define BN 64\n#define NSG 2\n" ++ NARROW_SOURCE;
const SRC_NARROW_RF_32_4: [*:0]const u8 = "#define NARROW_OP 1\n#define IS_BLOCK 0\n#define BN 32\n#define NSG 4\n" ++ NARROW_SOURCE;
const SRC_NARROW_RF_32_2: [*:0]const u8 = "#define NARROW_OP 1\n#define IS_BLOCK 0\n#define BN 32\n#define NSG 2\n" ++ NARROW_SOURCE;
const SRC_NARROW_M3_RF_64_4: [*:0]const u8 = "#define NARROW_OP 1\n#define NARROW_MULTI3 1\n#define IS_BLOCK 0\n#define BN 64\n#define NSG 4\n" ++ NARROW_SOURCE;
const SRC_NARROW_M3_RF_64_2: [*:0]const u8 = "#define NARROW_OP 1\n#define NARROW_MULTI3 1\n#define IS_BLOCK 0\n#define BN 64\n#define NSG 2\n" ++ NARROW_SOURCE;
const SRC_NARROW_M3_RF_32_4: [*:0]const u8 = "#define NARROW_OP 1\n#define NARROW_MULTI3 1\n#define IS_BLOCK 0\n#define BN 32\n#define NSG 4\n" ++ NARROW_SOURCE;
const SRC_NARROW_M3_RF_32_2: [*:0]const u8 = "#define NARROW_OP 1\n#define NARROW_MULTI3 1\n#define IS_BLOCK 0\n#define BN 32\n#define NSG 2\n" ++ NARROW_SOURCE;
const SRC_NARROW_BLK_64_4: [*:0]const u8 = "#define NARROW_OP 1\n#define IS_BLOCK 1\n#define BN 64\n#define NSG 4\n" ++ NARROW_SOURCE;
const SRC_NARROW_BLK_64_2: [*:0]const u8 = "#define NARROW_OP 1\n#define IS_BLOCK 1\n#define BN 64\n#define NSG 2\n" ++ NARROW_SOURCE;
const SRC_NARROW_BLK_32_4: [*:0]const u8 = "#define NARROW_OP 1\n#define IS_BLOCK 1\n#define BN 32\n#define NSG 4\n" ++ NARROW_SOURCE;
const SRC_NARROW_BLK_32_2: [*:0]const u8 = "#define NARROW_OP 1\n#define IS_BLOCK 1\n#define BN 32\n#define NSG 2\n" ++ NARROW_SOURCE;
const SRC_QUANT_SMALL_RF: [*:0]const u8 = "#define NARROW_OP 2\n#define IS_BLOCK 0\n" ++ NARROW_SOURCE;
const SRC_QUANT_SMALL_BLK: [*:0]const u8 = "#define NARROW_OP 2\n#define IS_BLOCK 1\n" ++ NARROW_SOURCE;
const SRC_W8A16_BN64_KS2: [*:0]const u8 = "#define W8A16_MULTI3 0\n#define CB_PER_TG 2\n#define KS_PER_TG 2\n" ++ W8A16_NAX_SOURCE;
const SRC_W8A16_BN32_KS4: [*:0]const u8 = "#define W8A16_MULTI3 0\n#define CB_PER_TG 1\n#define KS_PER_TG 4\n" ++ W8A16_NAX_SOURCE;
const SRC_W8A16_M3_BN64_KS2: [*:0]const u8 = "#define W8A16_MULTI3 1\n#define CB_PER_TG 2\n#define KS_PER_TG 2\n" ++ W8A16_NAX_SOURCE;
const SRC_W8A16_M3_BN32_KS4: [*:0]const u8 = "#define W8A16_MULTI3 1\n#define CB_PER_TG 1\n#define KS_PER_TG 4\n" ++ W8A16_NAX_SOURCE;
const SRC_W8A16_HW_BN64_KS2: [*:0]const u8 = "#define W8A16_MULTI3 0\n#define CB_PER_TG 2\n#define KS_PER_TG 2\n" ++ W8A16_HW_SOURCE;
const SRC_W8A16_HW_BN32_KS4: [*:0]const u8 = "#define W8A16_MULTI3 0\n#define CB_PER_TG 1\n#define KS_PER_TG 4\n" ++ W8A16_HW_SOURCE;
const SRC_W8A16_HW_M3_BN64_KS2: [*:0]const u8 = "#define W8A16_MULTI3 1\n#define CB_PER_TG 2\n#define KS_PER_TG 2\n" ++ W8A16_HW_SOURCE;
const SRC_W8A16_HW_M3_BN32_KS4: [*:0]const u8 = "#define W8A16_MULTI3 1\n#define CB_PER_TG 1\n#define KS_PER_TG 4\n" ++ W8A16_HW_SOURCE;
const SRC_SGM8_SINGLE: [*:0]const u8 = "#define SGM8_MULTI3 0\n" ++ SGM8_SOURCE;
const SRC_SGM8_MULTI3: [*:0]const u8 = "#define SGM8_MULTI3 1\n" ++ SGM8_SOURCE;

pub const max_m: c_int = 16;
pub const narrow_max_m: c_int = 32;
pub const narrow_nsg: c_int = 4;
pub const max_k: c_int = 65536;

var g_gemv_mu: std.c.pthread_mutex_t = .{};
var rot_kernels: [3]?mlx.mlx_fast_metal_kernel = .{ null, null, null };
var gemv_kernels: [24]?mlx.mlx_fast_metal_kernel = @splat(null);
var fused_gemv_kernels: [6]?mlx.mlx_fast_metal_kernel = .{ null, null, null, null, null, null };
var argmax_gemv_kernels: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var block_argmax_gemv_kernels: [8]?mlx.mlx_fast_metal_kernel = @splat(null);
var block_argmax_tg_gemv_kernels: [8]?mlx.mlx_fast_metal_kernel = @splat(null);
var block_argmax_reduce_kernel: ?mlx.mlx_fast_metal_kernel = null;
var multi3_gemv_kernels: [24]?mlx.mlx_fast_metal_kernel = @splat(null);
var narrow_gemm_kernels: [8]?mlx.mlx_fast_metal_kernel = @splat(null);
var narrow_multi3_gemm_kernels: [4]?mlx.mlx_fast_metal_kernel = @splat(null);
var narrow_quant_kernels: [4]?mlx.mlx_fast_metal_kernel = .{ null, null, null, null };
var w8a16_nax_kernels: [4]?mlx.mlx_fast_metal_kernel = .{ null, null, null, null };
var w8a16_hw_kernels: [4]?mlx.mlx_fast_metal_kernel = .{ null, null, null, null };
var w8a16_tg_prerot_kernels: [12]?mlx.mlx_fast_metal_kernel = @splat(null);
var w8a16_tg_fused_kernels: [18]?mlx.mlx_fast_metal_kernel = @splat(null);
var simt_tg_prerot_kernels: [32]?mlx.mlx_fast_metal_kernel = @splat(null);
var simt_tg_fused_kernels: [48]?mlx.mlx_fast_metal_kernel = @splat(null);
var sgm8_kernels: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };

/// Opt-in cooperative TG-SRAM `xs_tg` mode for `M = 2..8` HINT8 GEMV (`TNX_GEMV_M8_TG`):
///   - `off` (`0`, default): standard existing paths (`STEP=2/5` or explicit W8A16 calls).
///   - `nax` (`1`): W8A16 NAX `KS_PER_TG=1` with cooperative `xs_tg` (`hint8_w8a16_tg.metal`).
///   - `simt` (`2`): SIMT cooperative `xs_tg` with `RPL=2..4` (`hint8_gemv.metal` `STEP=8/9`).
pub const GemvM8TgMode = enum(u8) {
    off = 0,
    nax = 1,
    simt = 2,
};

var gemv_m8_tg_cache = std.atomic.Value(u8).init(255);
var gemv_m8_tg_override = std.atomic.Value(u8).init(255);

pub fn parseGemvM8TgMode(raw: ?[]const u8) GemvM8TgMode {
    const val = raw orelse return .off;
    const trimmed = std.mem.trim(u8, val, " \t\r\n");
    if (std.mem.eql(u8, trimmed, "1") or std.ascii.eqlIgnoreCase(trimmed, "nax")) return .nax;
    if (std.mem.eql(u8, trimmed, "2") or std.ascii.eqlIgnoreCase(trimmed, "simt")) return .simt;
    return .off;
}

pub fn gemvM8TgMode() GemvM8TgMode {
    const ov = gemv_m8_tg_override.load(.acquire);
    if (ov != 255) return @enumFromInt(ov);
    const cached = gemv_m8_tg_cache.load(.acquire);
    if (cached != 255) return @enumFromInt(cached);
    const parsed: GemvM8TgMode = if (std.c.getenv("TNX_GEMV_M8_TG")) |raw_ptr|
        parseGemvM8TgMode(std.mem.span(raw_ptr))
    else
        .off;
    gemv_m8_tg_cache.store(@intFromEnum(parsed), .release);
    return parsed;
}

pub fn setGemvM8TgOverrideForTest(mode: ?GemvM8TgMode) void {
    gemv_m8_tg_override.store(if (mode) |m| @intFromEnum(m) else 255, .release);
}

/// Opt-in Wave 95 fast `M = 2..8` barrier-free SIMT HINT8 GEMV mode (`TNX_GEMV_M8_FAST`):
///   - `0` (default): standard baseline (`NSG` as requested, `float4` dot).
///   - `1`: `NSG=1` (1 simdgroup = 32 threads/TG, zero barriers, `BN=4` at `B_BLK=128`) for `N <= 4096`.
///   - `2`: `half4` inner `B_BLK` dot (accumulated in `half`, converted to `float` once per block).
///   - `3`: both `NSG=1` (`N <= 4096`) and `half4` inner `B_BLK` dot.
var gemv_m8_fast_cache = std.atomic.Value(u8).init(255);
var gemv_m8_fast_override = std.atomic.Value(u8).init(255);

pub fn parseGemvM8FastMode(raw: ?[]const u8) u8 {
    const val = raw orelse return 0;
    const trimmed = std.mem.trim(u8, val, " \t\r\n");
    if (std.mem.eql(u8, trimmed, "1")) return 1;
    if (std.mem.eql(u8, trimmed, "2")) return 2;
    if (std.mem.eql(u8, trimmed, "3")) return 3;
    return 0;
}

pub fn gemvM8FastMode() u8 {
    const ov = gemv_m8_fast_override.load(.acquire);
    if (ov != 255) return ov;
    const cached = gemv_m8_fast_cache.load(.acquire);
    if (cached != 255) return cached;
    const parsed: u8 = if (std.c.getenv("TNX_GEMV_M8_FAST")) |raw_ptr|
        parseGemvM8FastMode(std.mem.span(raw_ptr))
    else
        0;
    gemv_m8_fast_cache.store(parsed, .release);
    return parsed;
}

pub fn setGemvM8FastOverrideForTest(mode: ?u8) void {
    gemv_m8_fast_override.store(if (mode) |m| (if (m <= 3) m else 0) else 255, .release);
}

fn stepFastKernelSrc(comptime step: u8, comptime is_row: bool, comptime nsg: u8, comptime rpl: u8, comptime half_dot: bool) [*:0]const u8 {
    return std.fmt.comptimePrint(
        "#define HINT8_STEP {d}\n#define IS_ROW_MODE {d}\n#define GEMV_NSG {d}\n#define GEMV_RPL {d}\n#define GEMV_HALF_DOT {d}\n",
        .{ step, @intFromBool(is_row), nsg, rpl, @intFromBool(half_dot) },
    ) ++ SOURCE;
}

fn stepFastVariantKernel(
    comptime step: u8,
    comptime names: [24][*:0]const u8,
    table: *[24]?mlx.mlx_fast_metal_kernel,
    ins: []const [*:0]const u8,
    outs: []const [*:0]const u8,
    is_row: bool,
    nsg: c_int,
    rpl: c_int,
    half_dot: bool,
) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const nsg_idx: usize = if (nsg == 1) 0 else if (nsg == 2) 1 else 2;
    const slot_idx: usize =
        (@as(usize, @intFromBool(is_row)) * 12) +
        (nsg_idx * 4) +
        (@as(usize, @intFromBool(rpl == 2)) * 2) +
        @as(usize, @intFromBool(half_dot));
    const slot = &table[slot_idx];
    if (slot.*) |kern| return kern;
    const srcs = comptime blk: {
        @setEvalBranchQuota(1_000_000);
        var arr: [24][*:0]const u8 = undefined;
        const nsgs = [_]u8{ 1, 2, 4 };
        for (0..24) |i| {
            const r_flag = i >= 12;
            const rem = i % 12;
            const n_val = nsgs[rem / 4];
            const p_val: u8 = if (((rem / 2) & 1) != 0) 2 else 1;
            const hd_flag = (rem & 1) != 0;
            arr[i] = stepFastKernelSrc(step, r_flag, n_val, p_val, hd_flag);
        }
        break :blk arr;
    };
    const kern = try newKernel(names[slot_idx], ins, outs, srcs[slot_idx]);
    slot.* = kern;
    return kern;
}

fn stepTgKernelSrc(comptime step: u8, comptime is_row: bool, comptime nsg: u8, comptime rpl: u8, comptime use_xs_tg: bool) [*:0]const u8 {
    return std.fmt.comptimePrint(
        "#define HINT8_STEP {d}\n#define IS_ROW_MODE {d}\n#define GEMV_NSG {d}\n#define GEMV_RPL {d}\n#define GEMV_USE_XS_TG {d}\n",
        .{ step, @intFromBool(is_row), nsg, rpl, @intFromBool(use_xs_tg) },
    ) ++ SOURCE;
}

fn stepKernelSrc(comptime step: u8, comptime is_row: bool, comptime nsg: u8, comptime rpl: u8) [*:0]const u8 {
    return std.fmt.comptimePrint(
        "#define HINT8_STEP {d}\n#define IS_ROW_MODE {d}\n#define GEMV_NSG {d}\n#define GEMV_RPL {d}\n",
        .{ step, @intFromBool(is_row), nsg, rpl },
    ) ++ SOURCE;
}

fn stepVariantKernel(
    comptime step: u8,
    comptime names: [8][*:0]const u8,
    table: *[8]?mlx.mlx_fast_metal_kernel,
    ins: []const [*:0]const u8,
    outs: []const [*:0]const u8,
    is_row: bool,
    nsg: c_int,
    rpl: c_int,
) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const slot_idx: usize =
        (@as(usize, @intFromBool(is_row)) << 2) |
        (@as(usize, @intFromBool(nsg == 2)) << 1) |
        @as(usize, @intFromBool(rpl == 2));
    const slot = &table[slot_idx];
    if (slot.*) |kern| return kern;
    const srcs = comptime blk: {
        var arr: [8][*:0]const u8 = undefined;
        for (0..8) |i| {
            const r_flag = (i & 4) != 0;
            const n_val: u8 = if ((i & 2) != 0) 2 else 4;
            const p_val: u8 = if ((i & 1) != 0) 2 else 1;
            arr[i] = stepKernelSrc(step, r_flag, n_val, p_val);
        }
        break :blk arr;
    };
    const kern = try newKernel(names[slot_idx], ins, outs, srcs[slot_idx]);
    slot.* = kern;
    return kern;
}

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

fn narrowGemmKernel(is_block: bool, bn: c_int, nsg: c_int) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const bn_idx: usize = @intFromBool(bn == 32);
    const sg_idx: usize = @intFromBool(nsg == 2);
    const slot_idx: usize = (@as(usize, @intFromBool(is_block)) << 2) | (bn_idx << 1) | sg_idx;
    const slot = &narrow_gemm_kernels[slot_idx];
    if (slot.*) |kern| return kern;
    const names = [8][*:0]const u8{
        "tnx_gemm_i8_narrow_rf_bn64_sg4",
        "tnx_gemm_i8_narrow_rf_bn64_sg2",
        "tnx_gemm_i8_narrow_rf_bn32_sg4",
        "tnx_gemm_i8_narrow_rf_bn32_sg2",
        "tnx_gemm_i8_narrow_b256f_bn64_sg4",
        "tnx_gemm_i8_narrow_b256f_bn64_sg2",
        "tnx_gemm_i8_narrow_b256f_bn32_sg4",
        "tnx_gemm_i8_narrow_b256f_bn32_sg2",
    };
    const srcs = [8][*:0]const u8{
        SRC_NARROW_RF_64_4,
        SRC_NARROW_RF_64_2,
        SRC_NARROW_RF_32_4,
        SRC_NARROW_RF_32_2,
        SRC_NARROW_BLK_64_4,
        SRC_NARROW_BLK_64_2,
        SRC_NARROW_BLK_32_4,
        SRC_NARROW_BLK_32_2,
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

fn narrowMulti3GemmKernel(bn: c_int, nsg: c_int) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const bn_idx: usize = @intFromBool(bn == 32);
    const sg_idx: usize = @intFromBool(nsg == 2);
    const slot_idx: usize = (bn_idx << 1) | sg_idx;
    const slot = &narrow_multi3_gemm_kernels[slot_idx];
    if (slot.*) |kern| return kern;
    const names = [4][*:0]const u8{
        "msv_tnx_i8_narrow_m3_bn64_s4",
        "msv_tnx_i8_narrow_m3_bn64_s2",
        "msv_tnx_i8_narrow_m3_bn32_s4",
        "msv_tnx_i8_narrow_m3_bn32_s2",
    };
    const srcs = [4][*:0]const u8{
        SRC_NARROW_M3_RF_64_4,
        SRC_NARROW_M3_RF_64_2,
        SRC_NARROW_M3_RF_32_4,
        SRC_NARROW_M3_RF_32_2,
    };
    const kern = try newKernelWithHeader(
        names[slot_idx],
        &.{ "xq0", "xq1", "xq2", "wq", "xs0", "xs1", "xs2", "ws" },
        &.{"y"},
        srcs[slot_idx],
        HEADER,
    );
    slot.* = kern;
    return kern;
}

fn narrowQuantKernel(is_block: bool, f32_in: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const slot_idx: usize = (@as(usize, @intFromBool(is_block)) << 1) | @as(usize, @intFromBool(f32_in));
    const slot = &narrow_quant_kernels[slot_idx];
    if (slot.*) |kern| return kern;
    const names = [4][*:0]const u8{
        "tnx_quant_smallm_rf_bf16",
        "tnx_quant_smallm_rf_f32",
        "tnx_quant_smallm_b256f_bf16",
        "tnx_quant_smallm_b256f_f32",
    };
    const kern = try newKernel(
        names[slot_idx],
        &.{"x"},
        &.{ "xq", "xs" },
        if (is_block) SRC_QUANT_SMALL_BLK else SRC_QUANT_SMALL_RF,
    );
    slot.* = kern;
    return kern;
}

fn rotKernel(in_dt: mlx.mlx_dtype) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const idx: usize = switch (in_dt) {
        .bfloat16 => 0,
        .float16 => 1,
        .float32 => 2,
        else => return error.TurboNaxBadShape,
    };
    const slot = &rot_kernels[idx];
    if (slot.*) |kern| return kern;
    const names = [3][*:0]const u8{ "tnx_hint8_rot_bf16", "tnx_hint8_rot_f16", "tnx_hint8_rot_f32" };
    const kern = try newKernel(names[idx], &.{"x"}, &.{"x_rot"}, SRC_STEP1);
    slot.* = kern;
    return kern;
}

fn stepFastVariantNames(comptime prefix: []const u8) [24][*:0]const u8 {
    return comptime blk: {
        @setEvalBranchQuota(500_000);
        var arr: [24][*:0]const u8 = undefined;
        const nsgs = [_]u8{ 1, 2, 4 };
        for (0..24) |i| {
            const rw: []const u8 = if (i >= 12) "row" else "blk";
            const rem = i % 12;
            const n_val = nsgs[rem / 4];
            const p_val: u8 = if (((rem / 2) & 1) != 0) 2 else 1;
            const hd: []const u8 = if ((rem & 1) != 0) "_hd" else "";
            arr[i] = std.fmt.comptimePrint("{s}_{s}_nsg{d}_rpl{d}{s}", .{ prefix, rw, n_val, p_val, hd });
        }
        break :blk arr;
    };
}

fn gemvKernelWithOpts(is_row: bool, nsg: c_int, rpl: c_int, half_dot: bool) !mlx.mlx_fast_metal_kernel {
    const names = comptime stepFastVariantNames("tnx_hint8_gemv");
    return stepFastVariantKernel(2, names, &gemv_kernels, &.{ "x_rot", "wq", "ws" }, &.{"y"}, is_row, nsg, rpl, half_dot);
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
    const kern = try newKernel(
        names[slot_idx],
        &.{ "x", "wq", "ws" },
        &.{"y"},
        if (is_row) SRC_STEP3_ROW else SRC_STEP3_BLK,
    );
    slot.* = kern;
    return kern;
}

fn argmaxGemvKernel(is_row: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const slot = &argmax_gemv_kernels[@intFromBool(is_row)];
    if (slot.*) |kern| return kern;
    const kern = try newKernel(
        if (is_row) "tnx_hint8_gemv_argmax_row" else "tnx_hint8_gemv_argmax_blk",
        &.{ "x_rot", "wq", "ws", "mask" },
        &.{"pmass"},
        if (is_row) SRC_STEP4_ROW else SRC_STEP4_BLK,
    );
    slot.* = kern;
    return kern;
}

fn blockArgmaxGemvKernelWithOpts(is_row: bool, nsg: c_int, rpl: c_int) !mlx.mlx_fast_metal_kernel {
    const names = [8][*:0]const u8{
        "tnx_hint8_gemv_bmax_blk",
        "tnx_hint8_gemv_bmax_blk_rpl2",
        "tnx_hint8_gemv_bmax_blk_nsg2",
        "tnx_hint8_gemv_bmax_blk_nsg2_rpl2",
        "tnx_hint8_gemv_bmax_row",
        "tnx_hint8_gemv_bmax_row_rpl2",
        "tnx_hint8_gemv_bmax_row_nsg2",
        "tnx_hint8_gemv_bmax_row_nsg2_rpl2",
    };
    return stepVariantKernel(6, names, &block_argmax_gemv_kernels, &.{ "x_rot", "wq", "ws", "mask" }, &.{ "out_v", "out_i" }, is_row, nsg, rpl);
}

fn blockArgmaxGemvKernelWithOptsTg(is_row: bool, nsg: u32, rpl: u32, use_xs_tg: bool) !mlx.mlx_fast_metal_kernel {
    if (!use_xs_tg) return blockArgmaxGemvKernelWithOpts(is_row, @intCast(nsg), @intCast(rpl));
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const slot_idx: usize =
        (@as(usize, @intFromBool(is_row)) << 2) |
        (@as(usize, @intFromBool(nsg == 2)) << 1) |
        @as(usize, @intFromBool(rpl == 2));
    const slot = &block_argmax_tg_gemv_kernels[slot_idx];
    if (slot.*) |kern| return kern;
    const names = [8][*:0]const u8{
        "tnx_hint8_gemv_bmax_tg_blk",
        "tnx_hint8_gemv_bmax_tg_blk_rpl2",
        "tnx_hint8_gemv_bmax_tg_blk_nsg2",
        "tnx_hint8_gemv_bmax_tg_blk_nsg2_rpl2",
        "tnx_hint8_gemv_bmax_tg_row",
        "tnx_hint8_gemv_bmax_tg_row_rpl2",
        "tnx_hint8_gemv_bmax_tg_row_nsg2",
        "tnx_hint8_gemv_bmax_tg_row_nsg2_rpl2",
    };
    const srcs = comptime blk: {
        var arr: [8][*:0]const u8 = undefined;
        for (0..8) |i| {
            const r_flag = (i & 4) != 0;
            const n_val: u8 = if ((i & 2) != 0) 2 else 4;
            const p_val: u8 = if ((i & 1) != 0) 2 else 1;
            arr[i] = stepTgKernelSrc(6, r_flag, n_val, p_val, true);
        }
        break :blk arr;
    };
    const kern = try newKernel(names[slot_idx], &.{ "x_rot", "wq", "ws", "mask" }, &.{ "out_v", "out_i" }, srcs[slot_idx]);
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

fn multi3GemvKernelWithOpts(is_row: bool, nsg: c_int, rpl: c_int, half_dot: bool) !mlx.mlx_fast_metal_kernel {
    const names = comptime stepFastVariantNames("tnx_hint8_gemv_multi3");
    return stepFastVariantKernel(5, names, &multi3_gemv_kernels, &.{ "x0", "x1", "x2", "wq", "ws" }, &.{"y"}, is_row, nsg, rpl, half_dot);
}

fn bkToIdx(bk: c_int) ?usize {
    return switch (bk) {
        64 => 0,
        128 => 1,
        256 => 2,
        else => null,
    };
}

fn dtToIdx(dt: mlx.mlx_dtype) ?usize {
    return switch (dt) {
        .bfloat16 => 0,
        .float16 => 1,
        .float32 => 2,
        else => null,
    };
}

fn w8a16TgKernel(multi3: bool, is_row: bool, fused_rot: bool, in_dt: mlx.mlx_dtype, bk: c_int) !mlx.mlx_fast_metal_kernel {
    const bk_idx = bkToIdx(bk) orelse return error.TurboNaxBadShape;
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    if (!fused_rot) {
        const slot_idx = (@as(usize, @intFromBool(multi3)) * 6) + (@as(usize, @intFromBool(is_row)) * 3) + bk_idx;
        const slot = &w8a16_tg_prerot_kernels[slot_idx];
        if (slot.*) |kern| return kern;
        const srcs = comptime blk: {
            var arr: [12][*:0]const u8 = undefined;
            const bks = [_]u16{ 64, 128, 256 };
            for (0..2) |m3| {
                for (0..2) |rw| {
                    for (bks, 0..) |bk_v, bi| {
                        const i = m3 * 6 + rw * 3 + bi;
                        arr[i] = std.fmt.comptimePrint(
                            "#define W8A16_MULTI3 {d}\n#define IS_ROW_MODE {d}\n#define FUSED_ROT 0\n#define TILE_N 16\n#define NSG 2\n#define BK {d}\n",
                            .{ m3, rw, bk_v },
                        ) ++ W8A16_TG_SOURCE;
                    }
                }
            }
            break :blk arr;
        };
        const names = [12][*:0]const u8{
            "tnx_w8a16_tg_blk_64",
            "tnx_w8a16_tg_blk_128",
            "tnx_w8a16_tg_blk_256",
            "tnx_w8a16_tg_row_64",
            "tnx_w8a16_tg_row_128",
            "tnx_w8a16_tg_row_256",
            "tnx_w8a16_tg_m3_blk_64",
            "tnx_w8a16_tg_m3_blk_128",
            "tnx_w8a16_tg_m3_blk_256",
            "tnx_w8a16_tg_m3_row_64",
            "tnx_w8a16_tg_m3_row_128",
            "tnx_w8a16_tg_m3_row_256",
        };
        const single_ins = [_][*:0]const u8{ "x_rot", "wq", "ws" };
        const multi3_ins = [_][*:0]const u8{ "x0", "x1", "x2", "wq", "ws" };
        const ins: []const [*:0]const u8 = if (multi3) &multi3_ins else &single_ins;
        const kern = try newKernelWithHeader(names[slot_idx], ins, &.{"y"}, srcs[slot_idx], HEADER);
        slot.* = kern;
        return kern;
    } else {
        if (multi3) return error.TurboNaxBadShape;
        const dt_idx = dtToIdx(in_dt) orelse return error.TurboNaxBadShape;
        const slot_idx = (@as(usize, @intFromBool(is_row)) * 9) + (dt_idx * 3) + bk_idx;
        const slot = &w8a16_tg_fused_kernels[slot_idx];
        if (slot.*) |kern| return kern;
        const srcs = comptime blk: {
            var arr: [18][*:0]const u8 = undefined;
            const bks = [_]u16{ 64, 128, 256 };
            for (0..2) |rw| {
                for (0..3) |di| {
                    for (bks, 0..) |bk_v, bi| {
                        const i = rw * 9 + di * 3 + bi;
                        arr[i] = std.fmt.comptimePrint(
                            "#define W8A16_MULTI3 0\n#define IS_ROW_MODE {d}\n#define FUSED_ROT 1\n#define TILE_N 16\n#define NSG 2\n#define BK {d}\n",
                            .{ rw, bk_v },
                        ) ++ W8A16_TG_SOURCE;
                    }
                }
            }
            break :blk arr;
        };
        const names = [18][*:0]const u8{
            "tnx_w8a16_tg_f_blk_bf16_64",
            "tnx_w8a16_tg_f_blk_bf16_128",
            "tnx_w8a16_tg_f_blk_bf16_256",
            "tnx_w8a16_tg_f_blk_f16_64",
            "tnx_w8a16_tg_f_blk_f16_128",
            "tnx_w8a16_tg_f_blk_f16_256",
            "tnx_w8a16_tg_f_blk_f32_64",
            "tnx_w8a16_tg_f_blk_f32_128",
            "tnx_w8a16_tg_f_blk_f32_256",
            "tnx_w8a16_tg_f_row_bf16_64",
            "tnx_w8a16_tg_f_row_bf16_128",
            "tnx_w8a16_tg_f_row_bf16_256",
            "tnx_w8a16_tg_f_row_f16_64",
            "tnx_w8a16_tg_f_row_f16_128",
            "tnx_w8a16_tg_f_row_f16_256",
            "tnx_w8a16_tg_f_row_f32_64",
            "tnx_w8a16_tg_f_row_f32_128",
            "tnx_w8a16_tg_f_row_f32_256",
        };
        const kern = try newKernelWithHeader(names[slot_idx], &.{ "x", "wq", "ws" }, &.{"y"}, srcs[slot_idx], HEADER);
        slot.* = kern;
        return kern;
    }
}

fn simtTgKernel(multi3: bool, is_row: bool, fused_rot: bool, in_dt: mlx.mlx_dtype, nsg: c_int, rpl: c_int, lpr: c_int) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const lpr_bit: usize = @intFromBool(lpr == 4);
    const nsg_bit: usize = @intFromBool(nsg == 2);
    const rpl_bit: usize = @intFromBool(rpl == 4);
    const row_bit: usize = @intFromBool(is_row);
    if (!fused_rot) {
        const slot_idx = (@as(usize, @intFromBool(multi3)) << 4) | (lpr_bit << 3) | (row_bit << 2) | (nsg_bit << 1) | rpl_bit;
        const slot = &simt_tg_prerot_kernels[slot_idx];
        if (slot.*) |kern| return kern;
        const srcs = comptime blk: {
            var arr: [32][*:0]const u8 = undefined;
            for (0..32) |i| {
                const st: u8 = if ((i & 16) != 0) 9 else 8;
                const lp: u8 = if ((i & 8) != 0) 4 else 8;
                const rw: u8 = if ((i & 4) != 0) 1 else 0;
                const ns: u8 = if ((i & 2) != 0) 2 else 4;
                const rp: u8 = if ((i & 1) != 0) 4 else 2;
                arr[i] = std.fmt.comptimePrint(
                    "#define HINT8_STEP {d}\n#define IS_ROW_MODE {d}\n#define FUSED_ROT 0\n#define GEMV_NSG {d}\n#define GEMV_RPL {d}\n#define GEMV_LPR {d}\n",
                    .{ st, rw, ns, rp, lp },
                ) ++ SOURCE;
            }
            break :blk arr;
        };
        const names = comptime blk: {
            var arr: [32][*:0]const u8 = undefined;
            for (0..32) |i| {
                const st: u8 = if ((i & 16) != 0) 9 else 8;
                const lp: u8 = if ((i & 8) != 0) 4 else 8;
                const rw: []const u8 = if ((i & 4) != 0) "row" else "blk";
                const ns: u8 = if ((i & 2) != 0) 2 else 4;
                const rp: u8 = if ((i & 1) != 0) 4 else 2;
                arr[i] = std.fmt.comptimePrint("tnx_simt_tg_s{d}_{s}_nsg{d}_rpl{d}_lpr{d}", .{ st, rw, ns, rp, lp });
            }
            break :blk arr;
        };
        const single_ins = [_][*:0]const u8{ "x_rot", "wq", "ws" };
        const multi3_ins = [_][*:0]const u8{ "x0", "x1", "x2", "wq", "ws" };
        const ins: []const [*:0]const u8 = if (multi3) &multi3_ins else &single_ins;
        const kern = try newKernel(names[slot_idx], ins, &.{"y"}, srcs[slot_idx]);
        slot.* = kern;
        return kern;
    } else {
        if (multi3) return error.TurboNaxBadShape;
        const dt_idx = dtToIdx(in_dt) orelse return error.TurboNaxBadShape;
        const slot_idx = (dt_idx << 4) | (lpr_bit << 3) | (row_bit << 2) | (nsg_bit << 1) | rpl_bit;
        const slot = &simt_tg_fused_kernels[slot_idx];
        if (slot.*) |kern| return kern;
        const srcs = comptime blk: {
            @setEvalBranchQuota(2_000_000);
            var arr: [48][*:0]const u8 = undefined;
            for (0..48) |i| {
                const lp: u8 = if ((i & 8) != 0) 4 else 8;
                const rw: u8 = if ((i & 4) != 0) 1 else 0;
                const ns: u8 = if ((i & 2) != 0) 2 else 4;
                const rp: u8 = if ((i & 1) != 0) 4 else 2;
                arr[i] = std.fmt.comptimePrint(
                    "#define HINT8_STEP 8\n#define IS_ROW_MODE {d}\n#define FUSED_ROT 1\n#define GEMV_NSG {d}\n#define GEMV_RPL {d}\n#define GEMV_LPR {d}\n",
                    .{ rw, ns, rp, lp },
                ) ++ SOURCE;
            }
            break :blk arr;
        };
        const names = comptime blk: {
            @setEvalBranchQuota(2_000_000);
            var arr: [48][*:0]const u8 = undefined;
            const dts = [3][]const u8{ "bf16", "f16", "f32" };
            for (0..48) |i| {
                const di = i >> 4;
                const lp: u8 = if ((i & 8) != 0) 4 else 8;
                const rw: []const u8 = if ((i & 4) != 0) "row" else "blk";
                const ns: u8 = if ((i & 2) != 0) 2 else 4;
                const rp: u8 = if ((i & 1) != 0) 4 else 2;
                arr[i] = std.fmt.comptimePrint("tnx_simt_tg_f_{s}_{s}_nsg{d}_rpl{d}_lpr{d}", .{ dts[di], rw, ns, rp, lp });
            }
            break :blk arr;
        };
        const kern = try newKernel(names[slot_idx], &.{ "x", "wq", "ws" }, &.{"y"}, srcs[slot_idx]);
        slot.* = kern;
        return kern;
    }
}

/// Why `rotateHint8X` refuses a call, or null when it takes it.
pub fn refusalRotate(x: mlx.mlx_array) ?[]const u8 {
    const xs = mlx.getShape(x);
    if (xs.len != 2) return "x must be [M, K]";
    const m = xs[0];
    const k = xs[1];
    if (m < 1 or m > max_m) return "M must be 1 to 16";
    if (k < 64 or @rem(k, 64) != 0 or k > max_k) return "K must be a multiple of 64 from 64 to 65536";
    const f = bf64.Format.hint8(@intCast(k)) orelse return "K has no HINT8 format";
    if (f.h != 64 and f.h != 128 and f.h != 256) return "HINT8 block size must be 64, 128 or 256";
    const xdt = mlx.mlx_array_dtype(x);
    if (xdt != .bfloat16 and xdt != .float32) return "x must be bf16 or f32";
    return null;
}

/// Shared check between `refusal` (taking bf16/f32 `x`) and `refusalPreRotated` (taking f32 `x_rot`).
fn refusalCommon(xs: []const c_int, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype) ?[]const u8 {
    const wqs = mlx.getShape(wq);
    if (xs.len != 2 or wqs.len != 2 or xs[1] != wqs[1]) return "x and wq must be [M, K] and [N, K]";
    const m = xs[0];
    const n = wqs[0];
    const k = xs[1];
    if (m < 1 or m > max_m) return "M must be 1 to 16";
    if (n < 1) return "N must be at least 1";
    if (k < 64 or @rem(k, 64) != 0 or k > max_k) return "K must be a multiple of 64 from 64 to 65536";
    const f = bf64.Format.hint8(@intCast(k)) orelse return "K has no HINT8 format";
    if (f.h != 64 and f.h != 128 and f.h != 256) return "HINT8 block size must be 64, 128 or 256";
    if (mlx.mlx_array_dtype(wq) != .int8) return "wq must be int8";
    if (mlx.mlx_array_dtype(ws) != .float32) return "ws must be f32";
    const wss = mlx.getShape(ws);
    const is_row_ws = (wss.len == 1 and wss[0] == n);
    if (!is_row_ws) {
        switch (f.scale) {
            .row => return "ws must be [N] when K <= 256",
            .block => {
                const nb = @divExact(k, @as(c_int, @intCast(f.b)));
                if (wss.len != 2 or wss[0] != nb or wss[1] != n) return "ws must be [N] or [K / B, N]";
            },
        }
    }
    if (out != .bfloat16 and out != .float16 and out != .float32) return "the output must be bf16, f16 or f32";
    return null;
}

/// Why `gemvHint8` refuses a call, or null when it takes it.
pub fn refusal(x: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype) ?[]const u8 {
    if (refusalRotate(x)) |why| {
        const xs = mlx.getShape(x);
        const wqs = mlx.getShape(wq);
        if (xs.len != 2 or wqs.len != 2 or xs[1] != wqs[1]) return "x and wq must be [M, K] and [N, K]";
        return why;
    }
    return refusalCommon(mlx.getShape(x), wq, ws, out);
}

/// Why `gemvHint8PreRotated` refuses a call, or null when it takes it.
pub fn refusalPreRotated(x_rot: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype) ?[]const u8 {
    const xdt = mlx.mlx_array_dtype(x_rot);
    if (xdt != .bfloat16 and xdt != .float32) return "x_rot must be bf16 or f32";
    return refusalCommon(mlx.getShape(x_rot), wq, ws, out);
}

/// Why `rotateHint8` refuses a call, or null when it takes it.
pub fn refusalRotateHint8(x: mlx.mlx_array, h_blk: c_int) ?[]const u8 {
    const xs = mlx.getShape(x);
    if (xs.len != 2) return "x must be [M, K]";
    const m = xs[0];
    const k = xs[1];
    if (m < 1) return "M must be at least 1";
    if (h_blk != 64 and h_blk != 128 and h_blk != 256) return "HINT8 block size must be 64, 128 or 256";
    if (k < h_blk or @rem(k, h_blk) != 0 or k > max_k) return "K must be a multiple of h_blk up to 65536";
    const xdt = mlx.mlx_array_dtype(x);
    if (xdt != .bfloat16 and xdt != .float16 and xdt != .float32) return "x must be bf16, f16 or f32";
    return null;
}

/// Rotates `x [M, K]` in f32 via `splitmix64` signs + FWHT(`h_blk`) -> `x_rot [M, K]` in `out_dt`.
pub fn rotateHint8(x: mlx.mlx_array, h_blk: c_int, out_dt: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    if (refusalRotateHint8(x, h_blk)) |why| {
        std.debug.print("turbonax: rotateHint8 refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    if (out_dt != .bfloat16 and out_dt != .float16 and out_dt != .float32) return error.TurboNaxBadShape;
    const xs = mlx.getShape(x);
    return rotateX(x, xs[0], xs[1], h_blk, out_dt, s);
}

/// Pre-rotates `x [M, K]` (bf16 or f32) -> `x_rot [M, K]` in `out_dt` so shared-input projections
/// can launch `gemvHint8PreRotated` without re-rotating `x`. Caller frees the returned array.
pub fn rotateHint8XWithDtype(x: mlx.mlx_array, out_dt: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    if (refusalRotate(x)) |why| {
        std.debug.print("turbonax: rotateHint8X refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    if (out_dt != .bfloat16 and out_dt != .float16 and out_dt != .float32) return error.TurboNaxBadShape;
    const xs = mlx.getShape(x);
    const m = xs[0];
    const k = xs[1];
    const f = bf64.Format.hint8(@intCast(k)).?;
    return rotateX(x, m, k, @intCast(f.h), out_dt, s);
}

/// Pre-rotates `x [M, K]` (bf16 or f32) -> `x_rot [M, K]` (bf16) so multiple shared-input projections
/// can launch `gemvHint8PreRotated` without re-rotating `x`. Caller frees the returned array.
pub fn rotateHint8X(x: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    return rotateHint8XWithDtype(x, .bfloat16, s);
}

fn rotateX(x: mlx.mlx_array, m: c_int, k: c_int, h_blk: c_int, out_dt: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    const kern = try rotKernel(mlx.mlx_array_dtype(x));
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const osh = [_]c_int{ m, k };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &osh, osh.len, out_dt));
    const nb = @divExact(k, h_blk);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @divTrunc(nb + 3, 4) * 128, m, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "H_BLK", h_blk));
    const invb: u32 = @bitCast(bf64.invSqrt(@intCast(h_blk)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "INVB", @bitCast(invb)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "OT", out_dt));
    const ins = [_]mlx.mlx_array{x};
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    var x_rot = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(x_rot);
    try mlx.check(mlx.mlx_vector_array_get(&x_rot, ov, 0));
    return x_rot;
}

fn resolveM8Fast(tg_mode: GemvM8TgMode, m: c_int, n: c_int, base_nsg: c_int) struct { nsg: c_int, half_dot: bool } {
    if (tg_mode == .off and m >= 2 and m <= 8) {
        const fm = gemvM8FastMode();
        return .{
            .nsg = if ((fm & 1) != 0 and n <= 4096) 1 else base_nsg,
            .half_dot = (fm & 2) != 0,
        };
    }
    return .{ .nsg = base_nsg, .half_dot = false };
}

fn runGemv(x_rot: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, m: c_int, n: c_int, b_blk: c_int, nsg: c_int, rpl: c_int, half_dot: bool, is_row: c_int, out: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    const use_nsg: c_int = if (nsg == 1 or nsg == 2) nsg else 4;
    const use_rpl: c_int = if (rpl == 2) 2 else 1;
    const kern = try gemvKernelWithOpts(is_row != 0, use_nsg, use_rpl, half_dot);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const osh = [_]c_int{ m, n };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &osh, osh.len, out));
    const lpr = @divExact(b_blk, 16);
    const bn = use_nsg * @divExact(32, lpr) * use_rpl;
    const tg_x = use_nsg * 32;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @divTrunc(n + bn - 1, bn) * tg_x, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg_x, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM", m));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "B_BLK", b_blk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "XT", mlx.mlx_array_dtype(x_rot)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "TY", out));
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

fn runGemvFused(x: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, m: c_int, n: c_int, h_blk: c_int, is_row: c_int, out: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    const kern = try fusedGemvKernel(mlx.mlx_array_dtype(x), is_row != 0);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const osh = [_]c_int{ m, n };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &osh, osh.len, out));
    const lpr = @divExact(h_blk, 16);
    const bn = 4 * @divExact(32, lpr);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @divTrunc(n + bn - 1, bn) * 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM", m));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "B_BLK", h_blk));
    const invb: u32 = @bitCast(bf64.invSqrt(@intCast(h_blk)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "INVB", @bitCast(invb)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "TY", out));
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

fn resolveRowBBlk(f: bf64.Format, m: c_int, n: c_int, k: c_int, is_row: bool, row_b_blk_override: ?c_int) c_int {
    const default_b: c_int = @intCast(f.h);
    if (!is_row) return default_b;
    if (row_b_blk_override) |ov| {
        if (ov == -2) {
            if (m >= 4 and n > 16384 and default_b == 256 and @rem(k, 128) == 0) return 128;
            return default_b;
        }
        if ((ov == 64 or ov == 128 or ov == 256) and @rem(k, ov) == 0) return ov;
    }
    // Wave 43 bit-exact default: use B_BLK=128 (LPR=8, ROWS_SG=4, BN=16) at M >= 4 unless trunk256 (-2) or 64/128/256 is requested.
    if (m >= 4 and default_b == 256 and @rem(k, 128) == 0) return 128;
    return default_b;
}

fn resolveTgNaxBk(f: bf64.Format, k: c_int, is_row: bool, fused_rot: bool, row_b_blk_override: ?c_int) c_int {
    if (fused_rot) return @intCast(f.h);
    if (!is_row) return @intCast(f.h);
    if (row_b_blk_override) |ov| {
        if ((ov == 64 or ov == 128 or ov == 256) and @rem(k, ov) == 0) return ov;
    }
    if (@rem(k, 128) == 0) return 128;
    return 64;
}

fn resolveTgSimtCfg(f: bf64.Format, n: c_int, k: c_int, is_row: bool, fused_rot: bool, row_b_blk_override: ?c_int) struct { b_blk: c_int, lpr: c_int, nsg: c_int, rpl: c_int } {
    var b_blk: c_int = @intCast(f.h);
    if (is_row) {
        if (row_b_blk_override) |ov| {
            if ((ov == 64 or ov == 128 or ov == 256) and @rem(k, ov) == 0) {
                b_blk = ov;
            } else if (ov == -2) {
                b_blk = if (n > 16384 and @rem(k, 128) == 0) 128 else if (@rem(k, 256) == 0) 256 else if (@rem(k, 128) == 0) 128 else 64;
            }
        } else if (n <= 4096 and @rem(k, 256) == 0) {
            b_blk = 256;
        } else if (@rem(k, 128) == 0) {
            b_blk = 128;
        } else {
            b_blk = 64;
        }
    }
    if (fused_rot) {
        const h_blk: c_int = @intCast(f.h);
        if (b_blk < h_blk or @rem(b_blk, h_blk) != 0) b_blk = h_blk;
    }
    const lpr: c_int = if (b_blk == 64) 4 else 8;
    const nsg: c_int = if (b_blk == 64) 2 else 4;
    return .{ .b_blk = b_blk, .lpr = lpr, .nsg = nsg, .rpl = 2 };
}

fn runW8a16Tg(
    multi3: bool,
    fused_rot: bool,
    ins: []const mlx.mlx_array,
    m: c_int,
    n: c_int,
    k: c_int,
    f: bf64.Format,
    is_row: bool,
    row_b_blk_override: ?c_int,
    out: mlx.mlx_dtype,
    splits: ?[2]c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const bk = resolveTgNaxBk(f, k, is_row, fused_rot, row_b_blk_override);
    const in_dt = mlx.mlx_array_dtype(ins[0]);
    const kern = try w8a16TgKernel(multi3, is_row, fused_rot, in_dt, bk);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const osh = [_]c_int{ m, n };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &osh, osh.len, out));
    const bn: c_int = 32; // NSG=2 * TILE_N=16
    const tg_x: c_int = 64;
    const grid_tgs = @divTrunc(n + bn - 1, bn);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_tgs * tg_x, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg_x, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", out));
    if (fused_rot) {
        const invb: u32 = @bitCast(bf64.invSqrt(@intCast(bk)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "INVB", @bitCast(invb)));
    }
    if (splits) |sp| {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N_SPLIT0", sp[0]));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N_SPLIT1", sp[1]));
    }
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

fn runSimtTg(
    multi3: bool,
    fused_rot: bool,
    ins: []const mlx.mlx_array,
    m: c_int,
    n: c_int,
    k: c_int,
    f: bf64.Format,
    is_row: bool,
    row_b_blk_override: ?c_int,
    xt_dt: mlx.mlx_dtype,
    out: mlx.mlx_dtype,
    splits: ?[2]c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const p = resolveTgSimtCfg(f, n, k, is_row, fused_rot, row_b_blk_override);
    const in_dt = mlx.mlx_array_dtype(ins[0]);
    const kern = try simtTgKernel(multi3, is_row, fused_rot, in_dt, p.nsg, p.rpl, p.lpr);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const osh = [_]c_int{ m, n };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &osh, osh.len, out));
    const rows_sg = @divExact(32, p.lpr);
    const bn = p.nsg * rows_sg * p.rpl;
    const tg_x = p.nsg * 32;
    const grid_tgs = @divTrunc(n + bn - 1, bn);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_tgs * tg_x, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg_x, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM", m));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "B_BLK", p.b_blk));
    if (fused_rot) {
        const h_blk: c_int = @intCast(f.h);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "H_BLK", h_blk));
        const invb: u32 = @bitCast(bf64.invSqrt(@intCast(h_blk)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "INVB", @bitCast(invb)));
    }
    if (splits) |sp| {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N0", sp[0]));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N01", sp[1]));
    }
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "XT", xt_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "TY", out));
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

/// Why `gemvHint8WithXRotTG` refuses a call, or null when it takes it.
pub fn refusalGemvHint8WithXRotTG(x: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, fused_rot: bool) ?[]const u8 {
    const xdt = mlx.mlx_array_dtype(x);
    if (fused_rot) {
        if (xdt != .bfloat16 and xdt != .float16 and xdt != .float32) return "x must be bf16, f16 or f32";
    } else {
        if (xdt != .bfloat16 and xdt != .float32) return "x_rot must be bf16 or f32";
    }
    if (refusalCommon(mlx.getShape(x), wq, ws, out)) |why| return why;
    const m = mlx.getShape(x)[0];
    if (m < 2 or m > 8) return "M must be 2 to 8";
    return null;
}

/// High-bandwidth `M = 2..8` cooperative TG-SRAM `xs_tg` HINT8 GEMV supporting both pre-rotated `x_rot`
/// (`fused_rot = false`) and single-launch fused H64/H128/H256 rotation (`fused_rot = true`), for
/// `.nax` (W8A16 `KS_PER_TG=1`, `bf16` `xs_tg`) or `.simt` (cooperative `xs_tg` + `RPL=2`).
pub fn gemvHint8WithXRotTG(
    x: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    out: mlx.mlx_dtype,
    mode: GemvM8TgMode,
    fused_rot: bool,
    row_b_blk_override: ?c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (refusalGemvHint8WithXRotTG(x, wq, ws, out, fused_rot)) |why| {
        std.debug.print("turbonax: gemvHint8WithXRotTG refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const xs = mlx.getShape(x);
    const wqs = mlx.getShape(wq);
    const m = xs[0];
    const n = wqs[0];
    const k = xs[1];
    const f = bf64.Format.hint8(@intCast(k)).?;
    const is_row = mlx.getShape(ws).len == 1;
    return switch (mode) {
        .off => blk_off: {
            const b_blk = resolveRowBBlk(f, m, n, k, is_row, row_b_blk_override);
            if (fused_rot) {
                const xr = try rotateHint8XWithDtype(x, .bfloat16, s);
                defer _ = mlx.mlx_array_free(xr);
                break :blk_off runGemv(xr, wq, ws, m, n, b_blk, 4, 1, false, @intFromBool(is_row), out, s);
            }
            break :blk_off runGemv(x, wq, ws, m, n, b_blk, 4, 1, false, @intFromBool(is_row), out, s);
        },
        .nax => blk_nax: {
            if (!fused_rot and mlx.mlx_array_dtype(x) != .bfloat16) {
                std.debug.print("turbonax: gemvHint8WithXRotTG(.nax, fused_rot=false) refused: x_rot must be bf16\n", .{});
                return error.TurboNaxBadShape;
            }
            if (fused_rot and row_b_blk_override != null and row_b_blk_override != @as(c_int, @intCast(f.h))) {
                const xr = try rotateHint8(x, @intCast(f.h), .bfloat16, s);
                defer _ = mlx.mlx_array_free(xr);
                break :blk_nax runW8a16Tg(false, false, &.{ xr, wq, ws }, m, n, k, f, is_row, row_b_blk_override, out, null, s);
            }
            break :blk_nax runW8a16Tg(false, fused_rot, &.{ x, wq, ws }, m, n, k, f, is_row, row_b_blk_override, out, null, s);
        },
        .simt => blk_simt: {
            const xt_dt: mlx.mlx_dtype = if (fused_rot) .bfloat16 else mlx.mlx_array_dtype(x);
            if (fused_rot and row_b_blk_override != null and row_b_blk_override.? > 0 and row_b_blk_override.? < @as(c_int, @intCast(f.h))) {
                const xr = try rotateHint8(x, @intCast(f.h), .bfloat16, s);
                defer _ = mlx.mlx_array_free(xr);
                break :blk_simt runSimtTg(false, false, &.{ xr, wq, ws }, m, n, k, f, is_row, row_b_blk_override, .bfloat16, out, null, s);
            }
            break :blk_simt runSimtTg(false, fused_rot, &.{ x, wq, ws }, m, n, k, f, is_row, row_b_blk_override, xt_dt, out, null, s);
        },
    };
}

/// High-bandwidth `M = 2..8` cooperative TG-SRAM `xs_tg` Multi3 GEMV over pre-rotated `x0, x1, x2`.
pub fn gemvHint8TgPreRotatedMulti3(
    x0: mlx.mlx_array,
    x1: mlx.mlx_array,
    x2: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    n0: c_int,
    n01: c_int,
    out: mlx.mlx_dtype,
    mode: GemvM8TgMode,
    row_b_blk_override: ?c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (refusalPreRotatedMulti3(x0, x1, x2, wq, ws, n0, n01, out)) |why| {
        std.debug.print("turbonax: gemvHint8TgPreRotatedMulti3 refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const xs = mlx.getShape(x0);
    const wqs = mlx.getShape(wq);
    const m = xs[0];
    const n = wqs[0];
    const k = xs[1];
    if (m < 2 or m > 8) {
        std.debug.print("turbonax: gemvHint8TgPreRotatedMulti3 refused: M must be 2 to 8\n", .{});
        return error.TurboNaxBadShape;
    }
    const f = bf64.Format.hint8(@intCast(k)).?;
    const is_row = mlx.getShape(ws).len == 1;
    return switch (mode) {
        .off => gemvHint8PreRotatedMulti3(x0, x1, x2, wq, ws, n0, n01, out, row_b_blk_override, s),
        .nax => blk_nax: {
            if (mlx.mlx_array_dtype(x0) != .bfloat16 or @rem(n0, 16) != 0 or @rem(n01, 16) != 0) {
                std.debug.print("turbonax: gemvHint8TgPreRotatedMulti3(.nax) refused: x0..2 must be bf16 and n0/n01 multiples of 16\n", .{});
                return error.TurboNaxBadShape;
            }
            break :blk_nax runW8a16Tg(true, false, &.{ x0, x1, x2, wq, ws }, m, n, k, f, is_row, row_b_blk_override, out, .{ n0, n01 }, s);
        },
        .simt => runSimtTg(true, false, &.{ x0, x1, x2, wq, ws }, m, n, k, f, is_row, row_b_blk_override, mlx.mlx_array_dtype(x0), out, .{ n0, n01 }, s),
    };
}

/// Native HINT8 decode GEMV consuming pre-rotated `x_rot [M, K]` (bf16 or f32) with optional row `B_BLK` override, `NSG` (`2` or `4`), and `RPL` (`1` or `2`).
pub fn gemvHint8PreRotatedWithOptsRpl(x_rot: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, row_b_blk_override: ?c_int, nsg: c_int, rpl: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    if (refusalPreRotated(x_rot, wq, ws, out)) |why| {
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
    const tg_mode = gemvM8TgMode();
    if (tg_mode != .off and m >= 2 and m <= 8) {
        if (tg_mode == .nax and mlx.mlx_array_dtype(x_rot) == .bfloat16) {
            return runW8a16Tg(false, false, &.{ x_rot, wq, ws }, m, n, k, f, is_row, row_b_blk_override, out, null, s);
        }
        if (tg_mode == .simt) {
            return runSimtTg(false, false, &.{ x_rot, wq, ws }, m, n, k, f, is_row, row_b_blk_override, mlx.mlx_array_dtype(x_rot), out, null, s);
        }
    }
    const b_blk = resolveRowBBlk(f, m, n, k, is_row, row_b_blk_override);
    const fast = resolveM8Fast(tg_mode, m, n, nsg);
    return runGemv(x_rot, wq, ws, m, n, b_blk, fast.nsg, rpl, fast.half_dot, @intFromBool(is_row), out, s);
}

/// Native HINT8 decode GEMV consuming pre-rotated `x_rot [M, K]` (bf16 or f32) with optional row `B_BLK` override and `NSG` (`2` or `4`).
pub fn gemvHint8PreRotatedWithOptsNsg(x_rot: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, row_b_blk_override: ?c_int, nsg: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    return gemvHint8PreRotatedWithOptsRpl(x_rot, wq, ws, out, row_b_blk_override, nsg, 1, s);
}

/// Native HINT8 decode GEMV consuming pre-rotated `x_rot [M, K]` (bf16 or f32) with optional row `B_BLK` override.
pub fn gemvHint8PreRotatedWithOpts(x_rot: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, row_b_blk_override: ?c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    return gemvHint8PreRotatedWithOptsNsg(x_rot, wq, ws, out, row_b_blk_override, 4, s);
}

/// Native HINT8 decode GEMV consuming pre-rotated `x_rot [M, K]` (bf16 or f32) from `rotateHint8X`.
pub fn gemvHint8PreRotated(x_rot: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    return gemvHint8PreRotatedWithOpts(x_rot, wq, ws, out, null, s);
}

/// Native HINT8 decode GEMV (`M = 1..16`) with explicit `x_rot_dt` and optional row `B_BLK` override (`64|128|256`).
/// Caller frees the returned array.
pub fn gemvHint8WithOpts(x: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, x_rot_dt: mlx.mlx_dtype, row_b_blk_override: ?c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    if (refusal(x, wq, ws, out)) |why| {
        std.debug.print("turbonax: gemvHint8 refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const xs = mlx.getShape(x);
    const wqs = mlx.getShape(wq);
    const m = xs[0];
    const n = wqs[0];
    const k = xs[1];
    const f = bf64.Format.hint8(@intCast(k)).?;
    const is_row = mlx.getShape(ws).len == 1;
    const tg_mode = gemvM8TgMode();
    if (tg_mode != .off and m >= 2 and m <= 8 and x_rot_dt == .bfloat16) {
        return gemvHint8WithXRotTG(x, wq, ws, out, tg_mode, true, row_b_blk_override, s);
    }
    const b_blk = resolveRowBBlk(f, m, n, k, is_row, row_b_blk_override);
    const x_rot = try rotateHint8XWithDtype(x, x_rot_dt, s);
    defer _ = mlx.mlx_array_free(x_rot);
    if (tg_mode == .simt and m >= 2 and m <= 8) {
        return runSimtTg(false, false, &.{ x_rot, wq, ws }, m, n, k, f, is_row, row_b_blk_override, x_rot_dt, out, null, s);
    }
    const fast = resolveM8Fast(tg_mode, m, n, 4);
    return runGemv(x_rot, wq, ws, m, n, b_blk, fast.nsg, 1, fast.half_dot, @intFromBool(is_row), out, s);
}

/// Native HINT8 decode GEMV (`M = 1..16`): rotates `x` [M, K] (bf16 or f32) via `rotateHint8X` (`bf16` `x_rot`)
/// and streams `wq` [N, K] int8 + `ws` (`[K / B, N]` or `[N]`) f32 through the zero-barrier STEP=2 kernel;
/// `out` bf16, f16 or f32. Caller frees the returned array.
pub fn gemvHint8(x: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    return gemvHint8WithOpts(x, wq, ws, out, .bfloat16, null, s);
}

/// Experimental single-launch fused HINT8 decode GEMV (`M = 1..16`, TG SRAM FWHT per B-block).
pub fn gemvHint8Fused(x: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    if (refusal(x, wq, ws, out)) |why| {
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
    if (refusal(x, wq, ws, out)) |why| return why;
    if (vocab < 1 or vocab > mlx.getShape(wq)[0]) return "vocab must be 1..N";
    if (shards < 1 or shards > 4096) return "shards must be 1..4096";
    return null;
}

/// Fused HINT8 LM-head GEMV (`M = 1..16`) + softcap + optional suppress mask + sharded argmax -> `[M, shards, 4]` f32.
pub fn gemvHint8Argmax(
    x: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    out: mlx.mlx_dtype,
    vocab: c_int,
    softcap: f32,
    mask_opt: ?mlx.mlx_array,
    shards: c_int,
    row_b_blk_override: ?c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (refusalArgmax(x, wq, ws, out, vocab, shards)) |why| {
        std.debug.print("turbonax: gemvHint8Argmax refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const xs = mlx.getShape(x);
    const wqs = mlx.getShape(wq);
    const m = xs[0];
    const k = xs[1];
    const f = bf64.Format.hint8(@intCast(k)).?;
    const is_row = mlx.getShape(ws).len == 1;
    const b_blk = resolveRowBBlk(f, m, wqs[0], k, is_row, row_b_blk_override);
    const x_rot = try rotateHint8XWithDtype(x, .bfloat16, s);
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

    const kern = try argmaxGemvKernel(is_row);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const osh = [_]c_int{ m, shards, 4 };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &osh, osh.len, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, shards * 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM", m));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "B_BLK", b_blk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HAS_MASK", @intFromBool(has_mask)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SHARDS", shards));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "VOCAB", vocab));
    const cap_bits: u32 = if (softcap > 0.0) @bitCast(softcap) else 0;
    const inv_cap_bits: u32 = if (softcap > 0.0) @bitCast(@as(f32, 1.0) / softcap) else 0;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SOFTCAP_BITS", @bitCast(cap_bits)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "INV_SOFTCAP_BITS", @bitCast(inv_cap_bits)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "XT", mlx.mlx_array_dtype(x_rot)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "TY", out));
    const ins = [_]mlx.mlx_array{ x_rot, wq, ws, mask_arr };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    var pmass = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(pmass);
    try mlx.check(mlx.mlx_vector_array_get(&pmass, ov, 0));
    return pmass;
}

/// Stage-1 output buffers (`out_v [M, num_tgs]` f32, `out_i [M, num_tgs]` i32) from `STEP == 6`.
pub const ArgmaxStage1Result = struct {
    out_v: mlx.mlx_array,
    out_i: mlx.mlx_array,
    num_tgs: c_int,
};

/// Why `gemvHint8PreRotatedArgmaxWithOptsRpl` refuses a call, or null when it takes it.
pub fn refusalPreRotatedArgmax(x_rot: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, vocab: c_int, shards: c_int) ?[]const u8 {
    if (refusalPreRotated(x_rot, wq, ws, out)) |why| return why;
    if (vocab < 1 or vocab > mlx.getShape(wq)[0]) return "vocab must be 1..N";
    if (shards < 1 or shards > 4096) return "shards must be 1..4096";
    return null;
}

/// Why `gemvHint8PreRotatedArgmaxStage1WithOpts` refuses a call, or null when it takes it.
pub fn refusalPreRotatedArgmaxStage1(x_rot: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, vocab: c_int) ?[]const u8 {
    return refusalPreRotatedArgmax(x_rot, wq, ws, out, vocab, 1);
}

/// Why `gemvHint8BlockArgmaxStage1WithOpts` refuses a call, or null when it takes it.
pub fn refusalBlockArgmaxStage1(x: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, vocab: c_int) ?[]const u8 {
    return refusalArgmax(x, wq, ws, out, vocab, 1);
}

/// Stage-1 coalesced STEP=6 LM-head GEMV (`M = 1..16`) over pre-rotated `x_rot [M, K]` (bf16 or f32) + per-block argmax
/// -> `out_v [M, num_tgs]` f32 and `out_i [M, num_tgs]` int32, with explicit `NSG`, `RPL`, and `use_xs_tg`.
/// Caller frees `out_v` and `out_i`.
pub fn gemvHint8PreRotatedArgmaxStage1WithOpts(
    x_rot: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    out: mlx.mlx_dtype,
    vocab: c_int,
    softcap: f32,
    mask_opt: ?mlx.mlx_array,
    row_b_blk_override: ?c_int,
    nsg: c_int,
    rpl: c_int,
    use_xs_tg: bool,
    s: mlx.mlx_stream,
) !ArgmaxStage1Result {
    if (refusalPreRotatedArgmaxStage1(x_rot, wq, ws, out, vocab)) |why| {
        std.debug.print("turbonax: gemvHint8PreRotatedArgmaxStage1WithOpts refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const xs = mlx.getShape(x_rot);
    const wqs = mlx.getShape(wq);
    const m = xs[0];
    const k = xs[1];
    const f = bf64.Format.hint8(@intCast(k)).?;
    const is_row = mlx.getShape(ws).len == 1;
    const b_blk = resolveRowBBlk(f, m, wqs[0], k, is_row, row_b_blk_override);

    var dummy_val: bool = false;
    const has_mask = mask_opt != null;
    const mask_arr = mask_opt orelse mlx.mlx_array_new_data(&dummy_val, &.{1}, 1, .bool_);
    defer if (!has_mask) {
        _ = mlx.mlx_array_free(mask_arr);
    };
    if (has_mask and (mlx.mlx_array_dtype(mask_arr) != .bool_ or mlx.getShape(mask_arr).len != 1 or mlx.getShape(mask_arr)[0] < vocab)) {
        return error.TurboNaxBadShape;
    }

    const use_nsg: c_int = if (nsg == 2) 2 else 4;
    const use_rpl: c_int = if (rpl == 2) 2 else 1;
    const lpr = @divExact(b_blk, 16);
    const bn = use_nsg * @divExact(32, lpr) * use_rpl;
    const tg_x = use_nsg * 32;
    const num_tgs = @divTrunc(vocab + bn - 1, bn);

    const kern1 = try blockArgmaxGemvKernelWithOptsTg(is_row, @intCast(use_nsg), @intCast(use_rpl), use_xs_tg);
    const cfg1 = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg1);
    const osh_b = [_]c_int{ m, num_tgs };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg1, &osh_b, osh_b.len, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg1, &osh_b, osh_b.len, .int32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg1, num_tgs * tg_x, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg1, tg_x, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg1, "BM", m));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg1, "B_BLK", b_blk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg1, "HAS_MASK", @intFromBool(has_mask)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg1, "VOCAB", vocab));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg1, "NUM_TGS", num_tgs));
    const cap_bits: u32 = if (softcap > 0.0) @bitCast(softcap) else 0;
    const inv_cap_bits: u32 = if (softcap > 0.0) @bitCast(@as(f32, 1.0) / softcap) else 0;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg1, "SOFTCAP_BITS", @bitCast(cap_bits)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg1, "INV_SOFTCAP_BITS", @bitCast(inv_cap_bits)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg1, "XT", mlx.mlx_array_dtype(x_rot)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg1, "TY", out));
    const ins1 = [_]mlx.mlx_array{ x_rot, wq, ws, mask_arr };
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
    return .{
        .out_v = out_v,
        .out_i = out_i,
        .num_tgs = num_tgs,
    };
}

/// Coalesced STEP=2-layout LM-head GEMV (`M = 1..16`) over pre-rotated `x_rot [M, K]` (bf16 or f32) + per-block argmax
/// + stage-2 shard reduce -> `[M, shards, 4]` f32, with explicit `NSG`, `RPL`, and `use_xs_tg`.
pub fn gemvHint8PreRotatedArgmaxWithOptsTg(
    x_rot: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    out: mlx.mlx_dtype,
    vocab: c_int,
    softcap: f32,
    mask_opt: ?mlx.mlx_array,
    shards: c_int,
    row_b_blk_override: ?c_int,
    nsg: c_int,
    rpl: c_int,
    use_xs_tg: bool,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (refusalPreRotatedArgmax(x_rot, wq, ws, out, vocab, shards)) |why| {
        std.debug.print("turbonax: gemvHint8PreRotatedArgmaxWithOptsTg refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const stage1 = try gemvHint8PreRotatedArgmaxStage1WithOpts(
        x_rot,
        wq,
        ws,
        out,
        vocab,
        softcap,
        mask_opt,
        row_b_blk_override,
        nsg,
        rpl,
        use_xs_tg,
        s,
    );
    defer _ = mlx.mlx_array_free(stage1.out_v);
    defer _ = mlx.mlx_array_free(stage1.out_i);

    const m = mlx.getShape(x_rot)[0];
    const kern2 = try blockArgmaxReduceKernel();
    const cfg2 = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg2);
    const osh2 = [_]c_int{ m, shards, 4 };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg2, &osh2, osh2.len, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg2, shards * 256, m, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg2, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg2, "VOCAB", vocab));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg2, "NUM_TGS", stage1.num_tgs));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg2, "SHARDS", shards));
    const ins2 = [_]mlx.mlx_array{ stage1.out_v, stage1.out_i };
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

/// Coalesced STEP=2-layout LM-head GEMV (`M = 1..16`) over pre-rotated `x_rot [M, K]` (bf16 or f32) + per-block argmax
/// + stage-2 shard reduce -> `[M, shards, 4]` f32, with explicit `NSG` (`2` or `4`) and `RPL` (`1` or `2`).
pub fn gemvHint8PreRotatedArgmaxWithOptsRpl(
    x_rot: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    out: mlx.mlx_dtype,
    vocab: c_int,
    softcap: f32,
    mask_opt: ?mlx.mlx_array,
    shards: c_int,
    row_b_blk_override: ?c_int,
    nsg: c_int,
    rpl: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return gemvHint8PreRotatedArgmaxWithOptsTg(x_rot, wq, ws, out, vocab, softcap, mask_opt, shards, row_b_blk_override, nsg, rpl, false, s);
}

/// Stage-1 coalesced STEP=6 LM-head GEMV (`M = 1..16`) + per-block argmax -> `out_v [M, num_tgs]` f32 and
/// `out_i [M, num_tgs]` int32, with explicit `NSG`, `RPL`, and `use_xs_tg`. Caller frees `out_v` and `out_i`.
pub fn gemvHint8BlockArgmaxStage1WithOpts(
    x: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    out: mlx.mlx_dtype,
    vocab: c_int,
    softcap: f32,
    mask_opt: ?mlx.mlx_array,
    row_b_blk_override: ?c_int,
    nsg: c_int,
    rpl: c_int,
    use_xs_tg: bool,
    s: mlx.mlx_stream,
) !ArgmaxStage1Result {
    if (refusalBlockArgmaxStage1(x, wq, ws, out, vocab)) |why| {
        std.debug.print("turbonax: gemvHint8BlockArgmaxStage1WithOpts refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const x_rot = try rotateHint8XWithDtype(x, .bfloat16, s);
    defer _ = mlx.mlx_array_free(x_rot);
    return gemvHint8PreRotatedArgmaxStage1WithOpts(x_rot, wq, ws, out, vocab, softcap, mask_opt, row_b_blk_override, nsg, rpl, use_xs_tg, s);
}

/// Coalesced STEP=2-layout LM-head GEMV (`M = 1..16`) + per-block argmax + stage-2 shard reduce -> `[M, shards, 4]` f32
/// with explicit `NSG`, `RPL`, and `use_xs_tg`.
pub fn gemvHint8BlockArgmaxWithOptsTg(
    x: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    out: mlx.mlx_dtype,
    vocab: c_int,
    softcap: f32,
    mask_opt: ?mlx.mlx_array,
    shards: c_int,
    row_b_blk_override: ?c_int,
    nsg: c_int,
    rpl: c_int,
    use_xs_tg: bool,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (refusalArgmax(x, wq, ws, out, vocab, shards)) |why| {
        std.debug.print("turbonax: gemvHint8BlockArgmaxWithOptsTg refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const x_rot = try rotateHint8XWithDtype(x, .bfloat16, s);
    defer _ = mlx.mlx_array_free(x_rot);
    return gemvHint8PreRotatedArgmaxWithOptsTg(x_rot, wq, ws, out, vocab, softcap, mask_opt, shards, row_b_blk_override, nsg, rpl, use_xs_tg, s);
}

/// Coalesced STEP=2-layout LM-head GEMV (`M = 1..16`) + per-block argmax + stage-2 shard reduce -> `[M, shards, 4]` f32
/// with explicit `NSG` (`2` or `4`) and `RPL` (`1` or `2`).
pub fn gemvHint8BlockArgmaxWithOptsRpl(
    x: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    out: mlx.mlx_dtype,
    vocab: c_int,
    softcap: f32,
    mask_opt: ?mlx.mlx_array,
    shards: c_int,
    row_b_blk_override: ?c_int,
    nsg: c_int,
    rpl: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return gemvHint8BlockArgmaxWithOptsTg(x, wq, ws, out, vocab, softcap, mask_opt, shards, row_b_blk_override, nsg, rpl, false, s);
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
    row_b_blk_override: ?c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return gemvHint8BlockArgmaxWithOptsRpl(x, wq, ws, out, vocab, softcap, mask_opt, shards, row_b_blk_override, 4, 1, s);
}

/// Why `gemvHint8PreRotatedMulti3` refuses a call, or null when it takes it.
pub fn refusalPreRotatedMulti3(
    x0: mlx.mlx_array,
    x1: mlx.mlx_array,
    x2: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    n0: c_int,
    n01: c_int,
    out: mlx.mlx_dtype,
) ?[]const u8 {
    if (refusalPreRotated(x0, wq, ws, out)) |why| return why;
    const s0 = mlx.getShape(x0);
    const s1 = mlx.getShape(x1);
    const s2 = mlx.getShape(x2);
    if (s1.len != 2 or s2.len != 2 or s1[0] != s0[0] or s1[1] != s0[1] or s2[0] != s0[0] or s2[1] != s0[1]) {
        return "x0, x1, x2 shapes must match [M, K]";
    }
    const dt0 = mlx.mlx_array_dtype(x0);
    if (mlx.mlx_array_dtype(x1) != dt0 or mlx.mlx_array_dtype(x2) != dt0) return "x0, x1, x2 dtypes must match";
    const n_tot = mlx.getShape(wq)[0];
    if (n0 < 0 or n01 < n0 or n01 > n_tot) return "invalid N0 / N01 split";
    return null;
}

/// Multi-input pre-rotated HINT8 GEMV reading `x0` for rows `[0, n0)`, `x1` for `[n0, n01)`, `x2` for `[n01, N)`
/// with explicit `NSG` (`2` or `4`) and `RPL` (`1` or `2`).
pub fn gemvHint8Multi3PreRotatedWithOptsNsgRpl(
    x0: mlx.mlx_array,
    x1: mlx.mlx_array,
    x2: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    n0: c_int,
    n01: c_int,
    out: mlx.mlx_dtype,
    row_b_blk_override: ?c_int,
    nsg: c_int,
    rpl: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (refusalPreRotatedMulti3(x0, x1, x2, wq, ws, n0, n01, out)) |why| {
        std.debug.print("turbonax: gemvHint8Multi3PreRotatedWithOptsNsgRpl refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const xs = mlx.getShape(x0);
    const wqs = mlx.getShape(wq);
    const m = xs[0];
    const n = wqs[0];
    const k = xs[1];
    const f = bf64.Format.hint8(@intCast(k)).?;
    const is_row = mlx.getShape(ws).len == 1;
    const tg_mode = gemvM8TgMode();
    if (tg_mode != .off and m >= 2 and m <= 8) {
        if (tg_mode == .nax and mlx.mlx_array_dtype(x0) == .bfloat16 and @rem(n0, 16) == 0 and @rem(n01, 16) == 0) {
            return runW8a16Tg(true, false, &.{ x0, x1, x2, wq, ws }, m, n, k, f, is_row, row_b_blk_override, out, .{ n0, n01 }, s);
        }
        if (tg_mode == .simt) {
            return runSimtTg(true, false, &.{ x0, x1, x2, wq, ws }, m, n, k, f, is_row, row_b_blk_override, mlx.mlx_array_dtype(x0), out, .{ n0, n01 }, s);
        }
    }
    const b_blk = resolveRowBBlk(f, m, n, k, is_row, row_b_blk_override);
    const fast = resolveM8Fast(tg_mode, m, n, nsg);
    const use_nsg: c_int = if (fast.nsg == 1 or fast.nsg == 2) fast.nsg else 4;
    const use_rpl: c_int = if (rpl == 2) 2 else 1;
    const kern = try multi3GemvKernelWithOpts(is_row, use_nsg, use_rpl, fast.half_dot);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const osh = [_]c_int{ m, n };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &osh, osh.len, out));
    const lpr = @divExact(b_blk, 16);
    const bn = use_nsg * @divExact(32, lpr) * use_rpl;
    const tg_x = use_nsg * 32;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @divTrunc(n + bn - 1, bn) * tg_x, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg_x, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM", m));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "B_BLK", b_blk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N0", n0));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N01", n01));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "XT", mlx.mlx_array_dtype(x0)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "TY", out));
    const ins = [_]mlx.mlx_array{ x0, x1, x2, wq, ws };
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

/// Multi-input pre-rotated HINT8 GEMV reading `x0` for rows `[0, n0)`, `x1` for `[n0, n01)`, `x2` for `[n01, N)`
/// with explicit `NSG` (`2` or `4`).
pub fn gemvHint8Multi3PreRotatedWithOptsNsg(
    x0: mlx.mlx_array,
    x1: mlx.mlx_array,
    x2: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    n0: c_int,
    n01: c_int,
    out: mlx.mlx_dtype,
    row_b_blk_override: ?c_int,
    nsg: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return gemvHint8Multi3PreRotatedWithOptsNsgRpl(x0, x1, x2, wq, ws, n0, n01, out, row_b_blk_override, nsg, 1, s);
}

/// Multi-input pre-rotated HINT8 GEMV reading `x0` for rows `[0, n0)`, `x1` for `[n0, n01)`, `x2` for `[n01, N)`.
pub fn gemvHint8PreRotatedMulti3(
    x0: mlx.mlx_array,
    x1: mlx.mlx_array,
    x2: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    n0: c_int,
    n01: c_int,
    out: mlx.mlx_dtype,
    row_b_blk_override: ?c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return gemvHint8Multi3PreRotatedWithOptsNsg(x0, x1, x2, wq, ws, n0, n01, out, row_b_blk_override, 4, s);
}

// ── W8A16 NAX GEMV (`M = 1..16`, `bf16` pre-rotated activations x `int8` RF weights) ──

fn w8a16Kernel(
    table: *[4]?mlx.mlx_fast_metal_kernel,
    names: *const [4][*:0]const u8,
    srcs: *const [4][*:0]const u8,
    multi3: bool,
    bn: c_int,
    ks: c_int,
) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const cfg_idx: usize = @intFromBool(bn == 32 and ks == 4);
    const slot_idx: usize = (@as(usize, @intFromBool(multi3)) << 1) | cfg_idx;
    const slot = &table[slot_idx];
    if (slot.*) |kern| return kern;
    const single_ins = [_][*:0]const u8{ "x_rot", "wq", "ws" };
    const multi3_ins = [_][*:0]const u8{ "x0", "x1", "x2", "wq", "ws" };
    const ins: []const [*:0]const u8 = if (multi3) &multi3_ins else &single_ins;
    const kern = try newKernelWithHeader(names[slot_idx], ins, &.{"y"}, srcs[slot_idx], HEADER);
    slot.* = kern;
    return kern;
}

fn w8a16NaxKernel(multi3: bool, bn: c_int, ks: c_int) !mlx.mlx_fast_metal_kernel {
    const names = [4][*:0]const u8{
        "tnx_hint8_w8a16_nax_bn64_ks2",
        "tnx_hint8_w8a16_nax_bn32_ks4",
        "tnx_hint8_w8a16_nax_m3_bn64_ks2",
        "tnx_hint8_w8a16_nax_m3_bn32_ks4",
    };
    const srcs = [4][*:0]const u8{
        SRC_W8A16_BN64_KS2,
        SRC_W8A16_BN32_KS4,
        SRC_W8A16_M3_BN64_KS2,
        SRC_W8A16_M3_BN32_KS4,
    };
    return w8a16Kernel(&w8a16_nax_kernels, &names, &srcs, multi3, bn, ks);
}

fn w8a16HwKernel(multi3: bool, bn: c_int, ks: c_int) !mlx.mlx_fast_metal_kernel {
    const names = [4][*:0]const u8{
        "tnx_hint8_w8a16_hw_bn64_ks2",
        "tnx_hint8_w8a16_hw_bn32_ks4",
        "tnx_hint8_w8a16_hw_m3_bn64_ks2",
        "tnx_hint8_w8a16_hw_m3_bn32_ks4",
    };
    const srcs = [4][*:0]const u8{
        SRC_W8A16_HW_BN64_KS2,
        SRC_W8A16_HW_BN32_KS4,
        SRC_W8A16_HW_M3_BN64_KS2,
        SRC_W8A16_HW_M3_BN32_KS4,
    };
    return w8a16Kernel(&w8a16_hw_kernels, &names, &srcs, multi3, bn, ks);
}

fn validW8a16NaxCfg(bn: c_int, ks: c_int) bool {
    return (bn == 64 and ks == 2) or (bn == 32 and ks == 4);
}

fn runW8a16(
    is_hw: bool,
    ins: []const mlx.mlx_array,
    m: c_int,
    n: c_int,
    out: mlx.mlx_dtype,
    bn: c_int,
    ks: c_int,
    splits: ?[2]c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const kern = if (is_hw) try w8a16HwKernel(splits != null, bn, ks) else try w8a16NaxKernel(splits != null, bn, ks);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const osh = [_]c_int{ m, n };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &osh, osh.len, out));
    const grid_tgs = @divTrunc(n + bn - 1, bn);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_tgs * 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", out));
    if (!is_hw) {
        const max_m_t: c_int = if (m <= 8) 8 else 16;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "MAX_M", max_m_t));
    }
    if (splits) |sp| {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N_SPLIT0", sp[0]));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N_SPLIT1", sp[1]));
    }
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

/// Why `gemvHint8W8a16NaxPreRotated` refuses a call, or null when it takes it.
pub fn refusalW8a16NaxPreRotated(x_rot: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype) ?[]const u8 {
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

/// W8A16 NAX GEMV (`M = 1..16`) over pre-rotated `x_rot [M, K]` (`bfloat16`), `wq [N, K]` (`int8`), and `ws [N]` (`f32`).
/// Supported `(bn, ks)`: `(64, 2)` or `(32, 4)`. Caller frees the returned `[M, N]` array.
pub fn gemvHint8W8a16NaxPreRotated(
    x_rot: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    out: mlx.mlx_dtype,
    bn: c_int,
    ks: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (!validW8a16NaxCfg(bn, ks)) {
        std.debug.print("turbonax: gemvHint8W8a16NaxPreRotated refused: (bn, ks) must be (64, 2) or (32, 4)\n", .{});
        return error.TurboNaxBadShape;
    }
    if (refusalW8a16NaxPreRotated(x_rot, wq, ws, out)) |why| {
        std.debug.print("turbonax: gemvHint8W8a16NaxPreRotated refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const xs = mlx.getShape(x_rot);
    const wqs = mlx.getShape(wq);
    return runW8a16(false, &.{ x_rot, wq, ws }, xs[0], wqs[0], out, bn, ks, null, s);
}

/// Why `gemvHint8W8a16NaxPreRotatedMulti3` refuses a call, or null when it takes it.
pub fn refusalW8a16NaxPreRotatedMulti3(
    x0: mlx.mlx_array,
    x1: mlx.mlx_array,
    x2: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    n_split0: c_int,
    n_split1: c_int,
    out: mlx.mlx_dtype,
) ?[]const u8 {
    if (refusalW8a16NaxPreRotated(x0, wq, ws, out)) |why| return why;
    if (mlx.mlx_array_dtype(x1) != .bfloat16 or mlx.mlx_array_dtype(x2) != .bfloat16) {
        return "x0, x1, x2 must be bf16";
    }
    const s0 = mlx.getShape(x0);
    const s1 = mlx.getShape(x1);
    const s2 = mlx.getShape(x2);
    if (s1.len != 2 or s2.len != 2 or s1[0] != s0[0] or s1[1] != s0[1] or s2[0] != s0[0] or s2[1] != s0[1]) {
        return "x0, x1, x2 shapes must match [M, K]";
    }
    const n_tot = mlx.getShape(wq)[0];
    if (n_split0 <= 0 or n_split1 < n_split0 or n_split1 > n_tot) return "invalid n_split0 / n_split1 split";
    if (@rem(n_split0, 32) != 0 or @rem(n_split1, 32) != 0) return "n_split0 and n_split1 must be multiples of 32";
    return null;
}

/// Multi-input W8A16 NAX GEMV (`M = 1..16`) reading `x0` for `[0, n_split0)`, `x1` for `[n_split0, n_split1)`,
/// and `x2` for `[n_split1, N)`. Supported `(bn, ks)`: `(64, 2)` or `(32, 4)`. Caller frees the returned `[M, N]` array.
pub fn gemvHint8W8a16NaxPreRotatedMulti3(
    x0: mlx.mlx_array,
    x1: mlx.mlx_array,
    x2: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    n_split0: c_int,
    n_split1: c_int,
    out: mlx.mlx_dtype,
    bn: c_int,
    ks: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (!validW8a16NaxCfg(bn, ks)) {
        std.debug.print("turbonax: gemvHint8W8a16NaxPreRotatedMulti3 refused: (bn, ks) must be (64, 2) or (32, 4)\n", .{});
        return error.TurboNaxBadShape;
    }
    if (refusalW8a16NaxPreRotatedMulti3(x0, x1, x2, wq, ws, n_split0, n_split1, out)) |why| {
        std.debug.print("turbonax: gemvHint8W8a16NaxPreRotatedMulti3 refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const xs = mlx.getShape(x0);
    const wqs = mlx.getShape(wq);
    return runW8a16(false, &.{ x0, x1, x2, wq, ws }, xs[0], wqs[0], out, bn, ks, .{ n_split0, n_split1 }, s);
}

/// Why `gemvHint8W8a16HwPreRotated` refuses a call, or null when it takes it.
pub fn refusalW8a16HwPreRotated(x_rot: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype) ?[]const u8 {
    return refusalW8a16NaxPreRotated(x_rot, wq, ws, out);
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
    if (!validW8a16NaxCfg(bn, ks)) {
        std.debug.print("turbonax: gemvHint8W8a16HwPreRotated refused: (bn, ks) must be (64, 2) or (32, 4)\n", .{});
        return error.TurboNaxBadShape;
    }
    if (refusalW8a16HwPreRotated(x_rot, wq, ws, out)) |why| {
        std.debug.print("turbonax: gemvHint8W8a16HwPreRotated refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const xs = mlx.getShape(x_rot);
    const wqs = mlx.getShape(wq);
    return runW8a16(true, &.{ x_rot, wq, ws }, xs[0], wqs[0], out, bn, ks, null, s);
}

/// Why `gemvHint8W8a16HwPreRotatedMulti3` refuses a call, or null when it takes it.
pub fn refusalW8a16HwPreRotatedMulti3(
    x0: mlx.mlx_array,
    x1: mlx.mlx_array,
    x2: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    n_split0: c_int,
    n_split1: c_int,
    out: mlx.mlx_dtype,
) ?[]const u8 {
    return refusalW8a16NaxPreRotatedMulti3(x0, x1, x2, wq, ws, n_split0, n_split1, out);
}

/// Multi-input direct hardware `bfloat x int8_t -> float` W8A16 NAX GEMV (`M = 1..16`) reading `x0` for `[0, n_split0)`,
/// `x1` for `[n_split0, n_split1)`, and `x2` for `[n_split1, N)`. Supported `(bn, ks)`: `(64, 2)` or `(32, 4)`.
/// Caller frees the returned `[M, N]` array.
pub fn gemvHint8W8a16HwPreRotatedMulti3(
    x0: mlx.mlx_array,
    x1: mlx.mlx_array,
    x2: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    n_split0: c_int,
    n_split1: c_int,
    out: mlx.mlx_dtype,
    bn: c_int,
    ks: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (!validW8a16NaxCfg(bn, ks)) {
        std.debug.print("turbonax: gemvHint8W8a16HwPreRotatedMulti3 refused: (bn, ks) must be (64, 2) or (32, 4)\n", .{});
        return error.TurboNaxBadShape;
    }
    if (refusalW8a16HwPreRotatedMulti3(x0, x1, x2, wq, ws, n_split0, n_split1, out)) |why| {
        std.debug.print("turbonax: gemvHint8W8a16HwPreRotatedMulti3 refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const xs = mlx.getShape(x0);
    const wqs = mlx.getShape(wq);
    return runW8a16(true, &.{ x0, x1, x2, wq, ws }, xs[0], wqs[0], out, bn, ks, .{ n_split0, n_split1 }, s);
}

// ── `M = 2..8` 8x8 simdgroup_matrix W8A16 GEMV (RF weights) ──────────────────────────────────────────────

fn sgm8Kernel(multi3: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const slot_idx: usize = @intFromBool(multi3);
    const slot = &sgm8_kernels[slot_idx];
    if (slot.*) |kern| return kern;
    const single_ins = [_][*:0]const u8{ "x_rot", "wq", "ws" };
    const multi3_ins = [_][*:0]const u8{ "x0", "x1", "x2", "wq", "ws" };
    const ins: []const [*:0]const u8 = if (multi3) &multi3_ins else &single_ins;
    const name: [*:0]const u8 = if (multi3) "msv_tnx_hint8_gemv_sgm8_m3_rf" else "msv_tnx_hint8_gemv_sgm8_rf";
    const src: [*:0]const u8 = if (multi3) SRC_SGM8_MULTI3 else SRC_SGM8_SINGLE;
    const kern = try newKernelWithHeader(name, ins, &.{"y"}, src, SGM8_HEADER);
    slot.* = kern;
    return kern;
}

/// Why `gemvHint8Sgm8` refuses a call, or null when it takes it.
pub fn refusalSgm8(x_rot: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype) ?[]const u8 {
    const xt = mlx.mlx_array_dtype(x_rot);
    if (xt != .bfloat16 and xt != .float32) return "x_rot must be bf16 or f32";
    const xs = mlx.getShape(x_rot);
    const wqs = mlx.getShape(wq);
    if (xs.len != 2 or wqs.len != 2 or xs[1] != wqs[1]) return "x_rot and wq must be [M, K] and [N, K]";
    const m = xs[0];
    const n = wqs[0];
    const k = xs[1];
    if (m < 2 or m > 8) return "M must be 2 to 8";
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

fn runSgm8(
    ins: []const mlx.mlx_array,
    m: c_int,
    n: c_int,
    xt: mlx.mlx_dtype,
    out: mlx.mlx_dtype,
    splits: ?[2]c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const kern = try sgm8Kernel(splits != null);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const osh = [_]c_int{ m, n };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &osh, osh.len, out));
    const grid_tgs = @divTrunc(n + 31, 32);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_tgs * 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "XT", xt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "TY", out));
    if (splits) |sp| {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N_SPLIT0", sp[0]));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N_SPLIT1", sp[1]));
    }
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

/// 8x8 simdgroup_matrix W8A16 GEMV (`M = 2..8`) over pre-rotated `x_rot [M, K]`, RF `wq [N, K]`, and `ws [N]`.
pub fn gemvHint8Sgm8(
    x_rot: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    out: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (refusalSgm8(x_rot, wq, ws, out)) |why| {
        std.debug.print("turbonax: gemvHint8Sgm8 refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const xs = mlx.getShape(x_rot);
    const wqs = mlx.getShape(wq);
    return runSgm8(&.{ x_rot, wq, ws }, xs[0], wqs[0], mlx.mlx_array_dtype(x_rot), out, null, s);
}

/// Why `gemvHint8Sgm8Multi3` refuses a call, or null when it takes it.
pub fn refusalSgm8Multi3(
    x0: mlx.mlx_array,
    x1: mlx.mlx_array,
    x2: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    n_split0: c_int,
    n_split1: c_int,
    out: mlx.mlx_dtype,
) ?[]const u8 {
    if (refusalSgm8(x0, wq, ws, out)) |why| return why;
    const dt0 = mlx.mlx_array_dtype(x0);
    if (mlx.mlx_array_dtype(x1) != dt0 or mlx.mlx_array_dtype(x2) != dt0) return "x0, x1, x2 dtypes must match";
    const s0 = mlx.getShape(x0);
    const s1 = mlx.getShape(x1);
    const s2 = mlx.getShape(x2);
    if (s1.len != 2 or s2.len != 2 or s1[0] != s0[0] or s1[1] != s0[1] or s2[0] != s0[0] or s2[1] != s0[1]) {
        return "x0, x1, x2 shapes must match [M, K]";
    }
    const n_tot = mlx.getShape(wq)[0];
    if (n_split0 <= 0 or n_split1 < n_split0 or n_split1 > n_tot) return "invalid n_split0 / n_split1 split";
    if (@rem(n_split0, 32) != 0 or @rem(n_split1, 32) != 0) return "n_split0 and n_split1 must be multiples of 32";
    return null;
}

/// Multi-input 8x8 simdgroup_matrix W8A16 GEMV (`M = 2..8`) reading `x0` for `[0, n_split0)`, `x1` for `[n_split0, n_split1)`,
/// and `x2` for `[n_split1, N)`. Caller frees the returned `[M, N]` array.
pub fn gemvHint8Sgm8Multi3(
    x0: mlx.mlx_array,
    x1: mlx.mlx_array,
    x2: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    n_split0: c_int,
    n_split1: c_int,
    out: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (refusalSgm8Multi3(x0, x1, x2, wq, ws, n_split0, n_split1, out)) |why| {
        std.debug.print("turbonax: gemvHint8Sgm8Multi3 refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const xs = mlx.getShape(x0);
    const wqs = mlx.getShape(wq);
    return runSgm8(&.{ x0, x1, x2, wq, ws }, xs[0], wqs[0], mlx.mlx_array_dtype(x0), out, .{ n_split0, n_split1 }, s);
}

// ── M = 1..32 NAX Narrow INT8xINT8 (`gemmI8Narrow`) & Fused Small-M Quantizer (`quantizeActSmallM`) ──

/// Output of `quantizeActSmallM`: int8 codes `q [M, K]` and f32 scales `s` (`[M]` for RF, `[M, K / 256]` for B256F).
pub const QuantSmallM = struct {
    q: mlx.mlx_array,
    s: mlx.mlx_array,

    pub fn deinit(qa: *QuantSmallM) void {
        _ = mlx.mlx_array_free(qa.q);
        _ = mlx.mlx_array_free(qa.s);
    }
};

/// Why `quantizeActSmallM` refuses a call, or null when it takes it.
pub fn refusalQuantActSmallM(x: mlx.mlx_array) ?[]const u8 {
    const xsh = mlx.getShape(x);
    if (xsh.len != 2) return "x must be [M, K]";
    const m = xsh[0];
    const k = xsh[1];
    if (m < 1 or m > narrow_max_m) return "M must be 1 to 32";
    if (k < 256 or @rem(k, 256) != 0 or k > max_k) return "K must be a multiple of 256 from 256 to 65536";
    const xdt = mlx.mlx_array_dtype(x);
    if (xdt != .bfloat16 and xdt != .float32) return "x must be bf16 or f32";
    return null;
}

/// Fused single-pass H=256 activation rotation + quantization for `M <= 32` (`x` `[M, K]` bf16 or f32 ->
/// `xq` `[M, K]` int8, `xs` `[M]` f32 when `!block_scaled` or `[M, K / 256]` f32 when `block_scaled`).
/// Uses the exact `splitmix64` sign table of `w8a8_block_f64` bit for bit. Caller frees result with `deinit()`.
pub fn quantizeActSmallM(x: mlx.mlx_array, block_scaled: bool, s: mlx.mlx_stream) !QuantSmallM {
    if (refusalQuantActSmallM(x)) |why| {
        std.debug.print("turbonax: quantizeActSmallM refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const xsh = mlx.getShape(x);
    const m = xsh[0];
    const k = xsh[1];
    const nb = @divExact(k, 256);
    const kern = try narrowQuantKernel(block_scaled, mlx.mlx_array_dtype(x) == .float32);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const qsh = [_]c_int{ m, k };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &qsh, qsh.len, .int8));
    if (block_scaled) {
        const ssh_blk = [_]c_int{ m, nb };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &ssh_blk, ssh_blk.len, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, nb * 32, m, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1));
    } else {
        const ssh_row = [_]c_int{m};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &ssh_row, ssh_row.len, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, m * 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", k));
    }
    const ins = [_]mlx.mlx_array{x};
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    var q_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(q_out);
    var s_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(s_out);
    try mlx.check(mlx.mlx_vector_array_get(&q_out, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&s_out, ov, 1));
    return .{ .q = q_out, .s = s_out };
}

/// Why `gemmI8NarrowWithOpts` refuses a call, or null when it takes it.
pub fn refusalGemmI8NarrowWithOpts(xq: mlx.mlx_array, xs: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, bn: c_int, nsg: c_int) ?[]const u8 {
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
    if (xss.len != wss.len) return "xs and ws must both be 1D (RF) or 2D (B256F)";
    if (xss.len == 1) {
        if (xss[0] != m or wss[0] != n) return "RF scales must be xs [M] and ws [N]";
    } else if (xss.len == 2) {
        const nb = @divExact(k, 256);
        if (xss[0] != m or xss[1] != nb or wss[0] != n or wss[1] != nb) return "B256F scales must be xs [M, K/256] and ws [N, K/256]";
    } else {
        return "xs and ws must be [M]/[N] or [M, K/256]/[N, K/256]";
    }
    if (out != .bfloat16 and out != .float16 and out != .float32) return "the output must be bf16, f16 or f32";
    const tm: i64 = @divTrunc(m + 15, 16);
    const tn: i64 = @divExact(n, bn);
    if (tm * tn * @as(i64, nsg) * 32 > std.math.maxInt(c_int)) return "the grid is too large";
    return null;
}

/// Why `gemmI8Narrow` refuses a call, or null when it takes it.
pub fn refusalGemmI8Narrow(xq: mlx.mlx_array, xs: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype) ?[]const u8 {
    return refusalGemmI8NarrowWithOpts(xq, xs, wq, ws, out, 64, narrow_nsg);
}

/// Narrow M=1..32 INT8xINT8 NAX GEMM (`16 x BN`, `BN = 32|64`, `NSG = 2|4` using Apple NAX `matmul2d(16, BN, 32)`):
/// supports RF (`xs [M]`, `ws [N]`) and B256F (`xs [M, K/256]`, `ws [N, K/256]`).
/// `M` bounds-checked in registers (zero extra pad kernel), `K % 256 == 0`, `N % BN == 0`.
/// Caller frees the returned `[M, N]` array.
pub fn gemmI8NarrowWithOpts(xq: mlx.mlx_array, xs: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, bn: c_int, nsg: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    if (refusalGemmI8NarrowWithOpts(xq, xs, wq, ws, out, bn, nsg)) |why| {
        std.debug.print("turbonax: gemmI8Narrow refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const xqs = mlx.getShape(xq);
    const wqs = mlx.getShape(wq);
    const m = xqs[0];
    const n = wqs[0];
    const is_block = (mlx.getShape(xs).len == 2);
    const kern = try narrowGemmKernel(is_block, bn, nsg);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const osh = [_]c_int{ m, n };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &osh, osh.len, out));
    const tm: c_int = @divTrunc(m + 15, 16);
    const tn: c_int = @divExact(n, bn);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tm * tn * nsg * 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, nsg * 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", out));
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

/// Narrow M=1..32 INT8xINT8 NAX GEMM (`16 x 64`, 4 SGs/TG using `matmul2d(16, 64, 32)`):
/// supports RF (`xs [M]`, `ws [N]`) and B256F (`xs [M, K/256]`, `ws [N, K/256]`).
/// `M` bounds-checked in registers (zero extra pad kernel), `K % 256 == 0`, `N % 64 == 0`.
/// Caller frees the returned `[M, N]` array.
pub fn gemmI8Narrow(xq: mlx.mlx_array, xs: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    return gemmI8NarrowWithOpts(xq, xs, wq, ws, out, 64, narrow_nsg, s);
}

/// Why `gemmI8NarrowMulti3` refuses a call, or null when it takes it.
pub fn refusalGemmI8NarrowMulti3(xq0: mlx.mlx_array, xs0: mlx.mlx_array, xq1: mlx.mlx_array, xs1: mlx.mlx_array, xq2: mlx.mlx_array, xs2: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, split0: c_int, split1: c_int, out: mlx.mlx_dtype, bn: c_int, nsg: c_int) ?[]const u8 {
    if (bn != 32 and bn != 64) return "BN must be 32 or 64";
    if (nsg != 2 and nsg != 4) return "NSG must be 2 or 4";
    const x0s = mlx.getShape(xq0);
    const x1s = mlx.getShape(xq1);
    const x2s = mlx.getShape(xq2);
    const wqs = mlx.getShape(wq);
    if (x0s.len != 2 or x1s.len != 2 or x2s.len != 2 or wqs.len != 2) return "xq0..2 and wq must be 2D";
    const m = x0s[0];
    const k = x0s[1];
    const n = wqs[0];
    if (x1s[0] != m or x1s[1] != k or x2s[0] != m or x2s[1] != k or wqs[1] != k) return "xq0..2 must match [M, K] and wq [N, K]";
    if (m < 1 or m > narrow_max_m) return "M must be 1 to 32";
    if (n < bn or @rem(n, bn) != 0) return "N must be a positive multiple of BN";
    if (split0 <= 0 or split1 <= split0 or split1 >= n or @rem(split0, bn) != 0 or @rem(split1, bn) != 0) return "split0/split1 must be strictly increasing positive BN multiples < N";
    if (k < 256 or @rem(k, 256) != 0 or k > max_k) return "K must be a multiple of 256 from 256 to 65536";
    if (mlx.mlx_array_dtype(xq0) != .int8 or mlx.mlx_array_dtype(xq1) != .int8 or mlx.mlx_array_dtype(xq2) != .int8 or mlx.mlx_array_dtype(wq) != .int8) return "xq0..2 and wq must be int8";
    if (mlx.mlx_array_dtype(xs0) != .float32 or mlx.mlx_array_dtype(xs1) != .float32 or mlx.mlx_array_dtype(xs2) != .float32 or mlx.mlx_array_dtype(ws) != .float32) return "xs0..2 and ws must be f32";
    const s0s = mlx.getShape(xs0);
    const s1s = mlx.getShape(xs1);
    const s2s = mlx.getShape(xs2);
    const wss = mlx.getShape(ws);
    if (s0s.len != 1 or s1s.len != 1 or s2s.len != 1 or wss.len != 1) return "xs0..2 and ws must be 1D (RF)";
    if (s0s[0] != m or s1s[0] != m or s2s[0] != m or wss[0] != n) return "RF scales must be xs0..2 [M] and ws [N]";
    if (out != .bfloat16 and out != .float16 and out != .float32) return "the output must be bf16, f16 or f32";
    const tm: i64 = @divTrunc(m + 15, 16);
    const tn: i64 = @divExact(n, bn);
    if (tm * tn * @as(i64, nsg) * 32 > std.math.maxInt(c_int)) return "the grid is too large";
    return null;
}

/// Narrow M=1..32 multi-stream RF INT8xINT8 NAX GEMM (`16 x BN`, `BN = 32|64`, `NSG = 2|4`):
/// computes `y[m, n]` using `(xq0, xs0)` for `n < split0`, `(xq1, xs1)` for `split0 <= n < split1`,
/// and `(xq2, xs2)` for `n >= split1`. Caller frees the returned `[M, N]` array.
pub fn gemmI8NarrowMulti3(xq0: mlx.mlx_array, xs0: mlx.mlx_array, xq1: mlx.mlx_array, xs1: mlx.mlx_array, xq2: mlx.mlx_array, xs2: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, split0: c_int, split1: c_int, out: mlx.mlx_dtype, bn: c_int, nsg: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    if (refusalGemmI8NarrowMulti3(xq0, xs0, xq1, xs1, xq2, xs2, wq, ws, split0, split1, out, bn, nsg)) |why| {
        std.debug.print("turbonax: gemmI8NarrowMulti3 refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const xqs = mlx.getShape(xq0);
    const wqs = mlx.getShape(wq);
    const m = xqs[0];
    const n = wqs[0];
    const kern = try narrowMulti3GemmKernel(bn, nsg);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const osh = [_]c_int{ m, n };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &osh, osh.len, out));
    const tm: c_int = @divTrunc(m + 15, 16);
    const tn: c_int = @divExact(n, bn);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tm * tn * nsg * 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, nsg * 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", out));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SPLIT0", split0));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SPLIT1", split1));
    const ins = [_]mlx.mlx_array{ xq0, xq1, xq2, wq, xs0, xs1, xs2, ws };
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

// ── MLX-free host oracle & GPU correctness tests ──

fn errHandler(text: [*:0]const u8, _: ?*anyopaque) callconv(.c) void {
    std.debug.print("[mlx] {s}\n", .{std.mem.span(text)});
}

fn fwht64(row: []f64, h: u32) void {
    const hh: usize = h;
    var base: usize = 0;
    while (base < row.len) : (base += hh) {
        const blk = row[base..][0..hh];
        var bit: usize = 1;
        while (bit < hh) : (bit <<= 1) {
            for (0..hh) |idx| {
                if (idx & bit != 0) continue;
                const p = blk[idx];
                const r = blk[idx + bit];
                blk[idx] = p + r;
                blk[idx + bit] = p - r;
            }
        }
    }
    const c = 1.0 / @sqrt(@as(f64, @floatFromInt(h)));
    for (row) |*v| v.* *= c;
}

/// Forward H_h * D in float64.
fn rotateRowF64(row: []f64, h: u32, with_signs: bool) void {
    if (with_signs) {
        for (row, 0..) |*v, idx| v.* *= bf64.sign(idx);
    }
    fwht64(row, h);
}

/// Inverse (H_h * D)^T = D * H_h in float64.
fn unrotateRowF64(row: []f64, h: u32) void {
    fwht64(row, h);
    for (row, 0..) |*v, idx| v.* *= bf64.sign(idx);
}

fn fillNormalBf16F32(buf: []f32, seed: u64, as_bf16: bool) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (buf) |*v| {
        const val = rng.floatNorm(f32);
        v.* = if (as_bf16) host.bf16Value(host.bf16Bits(val)) else val;
    }
}

const RefVals = struct {
    ref: []f64,
    mag: []f64,

    fn deinit(rv: *RefVals, a: std.mem.Allocator) void {
        a.free(rv.ref);
        a.free(rv.mag);
    }
};

fn computeF64Ref(a: std.mem.Allocator, f: bf64.Format, x_vals: []const f32, m: usize, wq: *const bf64.Quant) !RefVals {
    const k = wq.k;
    const n = wq.rows;
    const ref = try a.alloc(f64, m * n);
    errdefer a.free(ref);
    const mag = try a.alloc(f64, m * n);
    errdefer a.free(mag);
    const x_rot = try a.alloc(f64, m * k);
    defer a.free(x_rot);
    for (0..m) |mi| {
        const dst = x_rot[mi * k ..][0..k];
        const src = x_vals[mi * k ..][0..k];
        for (dst, src) |*d, v| d.* = v;
        rotateRowF64(dst, f.h, true);
    }
    const nb = wq.nb;
    const bsize = wq.b;
    const V = 8;
    for (0..m) |mi| {
        const xr = x_rot[mi * k ..][0..k];
        for (0..n) |ni| {
            const wr = wq.q[ni * k ..][0..k];
            var acc: f64 = 0;
            var msum: f64 = 0;
            for (0..nb) |bi| {
                const ws_val: f64 = wq.scaleAt(ni, bi);
                var bacc: @Vector(V, f64) = @splat(0);
                var bmag: @Vector(V, f64) = @splat(0);
                var c: usize = 0;
                const off = bi * bsize;
                while (c + V <= bsize) : (c += V) {
                    const xv: @Vector(V, f64) = xr[off + c ..][0..V].*;
                    const qv: @Vector(V, i8) = wr[off + c ..][0..V].*;
                    var wv: @Vector(V, f64) = undefined;
                    inline for (0..V) |vi| wv[vi] = @floatFromInt(qv[vi]);
                    const prod = xv * wv;
                    bacc += prod;
                    bmag += @abs(prod);
                }
                acc += @reduce(.Add, bacc) * ws_val;
                msum += @reduce(.Add, bmag) * @abs(ws_val);
            }
            ref[mi * n + ni] = acc;
            mag[mi * n + ni] = msum;
        }
    }
    return .{ .ref = ref, .mag = mag };
}

fn relL2(got: []const f64, ref: []const f64) f64 {
    var err_sq: f64 = 0;
    var ref_sq: f64 = 0;
    for (got, ref) |g, r| {
        const d = g - r;
        err_sq += d * d;
        ref_sq += r * r;
    }
    return if (ref_sq > 0) @sqrt(err_sq / ref_sq) else @sqrt(err_sq);
}

fn runHostOracle() !void {
    const ta = std.testing.allocator;
    const ks = [_]usize{ 64, 128, 256, 1152, 2304, 3072 };
    const m: usize = 4;
    const n: usize = 8;

    for (ks, 0..) |k, ki| {
        const f = bf64.Format.hint8(k) orelse return error.InvalidHint8K;
        const x_vals = try ta.alloc(f32, m * k);
        defer ta.free(x_vals);
        const w_orig = try ta.alloc(f32, n * k);
        defer ta.free(w_orig);
        fillNormalBf16F32(x_vals, 0xA100 + ki, true);
        fillNormalBf16F32(w_orig, 0xB200 + ki, false);

        var wq = try bf64.quantize(ta, f, .w, w_orig, n, k, true);
        defer wq.deinit(ta);

        // Unrotated dequantized weight in f64: D * H_h * (s_w * q_w).
        const w_deq = try ta.alloc(f64, n * k);
        defer ta.free(w_deq);
        for (0..n) |ni| {
            const row_deq = w_deq[ni * k ..][0..k];
            for (0..k) |ci| {
                const bi = ci / wq.b;
                row_deq[ci] = @as(f64, @floatFromInt(wq.q[ni * k + ci])) * wq.scaleAt(ni, bi);
            }
            unrotateRowF64(row_deq, f.h);
        }

        // Unrotated dot product x . w_dequant in f64, and unquantized x . w_orig in f64.
        const dot_unrot = try ta.alloc(f64, m * n);
        defer ta.free(dot_unrot);
        const dot_orig = try ta.alloc(f64, m * n);
        defer ta.free(dot_orig);
        for (0..m) |mi| {
            for (0..n) |ni| {
                var s_deq: f64 = 0;
                var s_orig: f64 = 0;
                for (0..k) |ci| {
                    const xv: f64 = x_vals[mi * k + ci];
                    s_deq += xv * w_deq[ni * k + ci];
                    s_orig += xv * @as(f64, w_orig[ni * k + ci]);
                }
                dot_unrot[mi * n + ni] = s_deq;
                dot_orig[mi * n + ni] = s_orig;
            }
        }

        // Exact f64 rotated dot product: (H_h D x) . (s_w * q_w).
        var rv_f64 = try computeF64Ref(ta, f, x_vals, m, &wq);
        defer rv_f64.deinit(ta);
        const l2_ortho = relL2(rv_f64.ref, dot_unrot);
        try std.testing.expect(l2_ortho < 1e-12);

        // f32 rotated dot product (matching kernel's f32 rotation precision).
        const dot_rot_f32 = try ta.alloc(f64, m * n);
        defer ta.free(dot_rot_f32);
        const x_rot32 = try ta.alloc(f32, k);
        defer ta.free(x_rot32);
        for (0..m) |mi| {
            @memcpy(x_rot32, x_vals[mi * k ..][0..k]);
            bf64.rotateRow(x_rot32, f.h);
            for (0..n) |ni| {
                var acc: f64 = 0;
                for (0..wq.nb) |bi| {
                    var bsum: f64 = 0;
                    const off = bi * wq.b;
                    for (0..wq.b) |ci| {
                        bsum += @as(f64, x_rot32[off + ci]) * @as(f64, @floatFromInt(wq.q[ni * k + off + ci]));
                    }
                    acc += bsum * wq.scaleAt(ni, bi);
                }
                dot_rot_f32[mi * n + ni] = acc;
            }
        }
        const l2_f32 = relL2(dot_rot_f32, dot_unrot);
        const l2_orig = relL2(dot_rot_f32, dot_orig);
        try std.testing.expect(l2_f32 < 1e-5);
        try std.testing.expect(l2_orig < 0.02);

        // Planted corruptions at K = 2304 (block-scaled) and K = 128 (row-scaled).
        if (k == 2304 or k == 128) {
            const bad = try ta.alloc(f64, m * n);
            defer ta.free(bad);

            // 1. Planted sign corruption: drop splitmix64 signs on x rotation.
            const x_nosign = try ta.alloc(f64, k);
            defer ta.free(x_nosign);
            for (0..m) |mi| {
                for (0..k) |ci| x_nosign[ci] = x_vals[mi * k + ci];
                rotateRowF64(x_nosign, f.h, false);
                for (0..n) |ni| {
                    var acc: f64 = 0;
                    for (0..wq.nb) |bi| {
                        var bsum: f64 = 0;
                        const off = bi * wq.b;
                        for (0..wq.b) |ci| bsum += x_nosign[off + ci] * @as(f64, @floatFromInt(wq.q[ni * k + off + ci]));
                        acc += bsum * wq.scaleAt(ni, bi);
                    }
                    bad[mi * n + ni] = acc;
                }
            }
            try std.testing.expect(relL2(bad, dot_unrot) > 0.5);

            // 2. Planted scale corruption: wrong block / row scale index.
            for (0..m) |mi| {
                for (0..k) |ci| x_nosign[ci] = x_vals[mi * k + ci];
                rotateRowF64(x_nosign, f.h, true);
                for (0..n) |ni| {
                    var acc: f64 = 0;
                    for (0..wq.nb) |bi| {
                        var bsum: f64 = 0;
                        const off = bi * wq.b;
                        for (0..wq.b) |ci| bsum += x_nosign[off + ci] * @as(f64, @floatFromInt(wq.q[ni * k + off + ci]));
                        const wrong_s = if (wq.nb > 1) wq.scaleAt(ni, (bi + 1) % wq.nb) else wq.scaleAt((ni + 1) % n, 0);
                        acc += bsum * wrong_s;
                    }
                    bad[mi * n + ni] = acc;
                }
            }
            try std.testing.expect(relL2(bad, dot_unrot) > 0.1);

            // 3. Planted off-by-one corruption in wq K indexing.
            for (0..m) |mi| {
                for (0..k) |ci| x_nosign[ci] = x_vals[mi * k + ci];
                rotateRowF64(x_nosign, f.h, true);
                for (0..n) |ni| {
                    var acc: f64 = 0;
                    for (0..wq.nb) |bi| {
                        var bsum: f64 = 0;
                        const off = bi * wq.b;
                        for (0..wq.b) |ci| {
                            const shifted = (off + ci + 1) % k;
                            bsum += x_nosign[off + ci] * @as(f64, @floatFromInt(wq.q[ni * k + shifted]));
                        }
                        acc += bsum * wq.scaleAt(ni, bi);
                    }
                    bad[mi * n + ni] = acc;
                }
            }
            try std.testing.expect(relL2(bad, dot_unrot) > 0.5);
        }
    }

    const rf_fmt = bf64.Format.hint8(2304).?;
    for ([_]c_int{ 1, 2, 3 }) |m_small| {
        try std.testing.expectEqual(@as(c_int, 256), resolveRowBBlk(rf_fmt, m_small, 2304, 2304, true, null));
    }
    for ([_]c_int{ 4, 5, 7, 8 }) |m_med| {
        try std.testing.expectEqual(@as(c_int, 128), resolveRowBBlk(rf_fmt, m_med, 2304, 2304, true, null));
        try std.testing.expectEqual(@as(c_int, 256), resolveRowBBlk(rf_fmt, m_med, 2304, 2304, true, 256));
        try std.testing.expectEqual(@as(c_int, 256), resolveRowBBlk(rf_fmt, m_med, 2304, 2304, false, null));
    }
}

const Metrics = struct {
    rel_l2: f64,
    max_abs: f64,
    max_ref: f64,
    bound_misses: usize,
    count: usize,
};

fn evalMetrics(y: mlx.mlx_array, out_dt: mlx.mlx_dtype, rv: *const RefVals, k: usize) Metrics {
    var err_sq: f64 = 0;
    var ref_sq: f64 = 0;
    var max_abs: f64 = 0;
    var max_ref: f64 = 0;
    var misses: usize = 0;
    const u = std.math.pow(f64, 2, -24);
    const out_eps: f64 = switch (out_dt) {
        .float32 => 0.0,
        .float16 => std.math.pow(f64, 2, -10),
        else => std.math.pow(f64, 2, -7),
    };
    for (0..rv.ref.len) |idx| {
        const got = arrays.outAt(y, out_dt, idx);
        const r = rv.ref[idx];
        const diff = @abs(got - r);
        err_sq += diff * diff;
        ref_sq += r * r;
        max_abs = @max(max_abs, diff);
        max_ref = @max(max_ref, @abs(r));
        const bound = 8.0 * @as(f64, @floatFromInt(k)) * u * rv.mag[idx] + out_eps * @abs(r) + 1e-6;
        if (!(diff <= bound)) misses += 1;
    }
    return .{
        .rel_l2 = if (ref_sq > 0) @sqrt(err_sq / ref_sq) else @sqrt(err_sq),
        .max_abs = max_abs,
        .max_ref = max_ref,
        .bound_misses = misses,
        .count = rv.ref.len,
    };
}

fn checkCase(m: usize, n: usize, k: usize, x_f32: bool, force_row: bool, out_dt: mlx.mlx_dtype, seed: u64, s: mlx.mlx_stream) !bool {
    const a = std.heap.c_allocator;
    const f = if (force_row) (bf64.Format.hint8Row(k) orelse return error.InvalidHint8K) else (bf64.Format.hint8(k) orelse return error.InvalidHint8K);
    const x_vals = try a.alloc(f32, m * k);
    defer a.free(x_vals);
    const w_orig = try a.alloc(f32, n * k);
    defer a.free(w_orig);
    fillNormalBf16F32(x_vals, seed, !x_f32);
    fillNormalBf16F32(w_orig, seed + 1, false);

    var wq = try bf64.quantize(a, f, .w, w_orig, n, k, true);
    defer wq.deinit(a);

    var rv = try computeF64Ref(a, f, x_vals, m, &wq);
    defer rv.deinit(a);

    const x_f32_arr = mlx.mlx_array_new_data(x_vals.ptr, &[_]c_int{ @intCast(m), @intCast(k) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_f32_arr);
    var x_arr = x_f32_arr;
    var x_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_bf16);
    if (!x_f32) {
        try mlx.check(mlx.mlx_astype(&x_bf16, x_f32_arr, .bfloat16, s));
        x_arr = x_bf16;
    }

    const w_arr = arrays.array(.i8, std.mem.sliceAsBytes(wq.q), n, k);
    defer _ = mlx.mlx_array_free(w_arr);
    const ws_shape_row = [_]c_int{@intCast(n)};
    const ws_shape_blk = [_]c_int{ @intCast(wq.nb), @intCast(n) };
    const ws_arr = if (f.scale == .row)
        mlx.mlx_array_new_data(wq.s.ptr, &ws_shape_row, 1, .float32)
    else
        mlx.mlx_array_new_data(wq.s.ptr, &ws_shape_blk, 2, .float32);
    defer _ = mlx.mlx_array_free(ws_arr);

    const y = try gemvHint8(x_arr, w_arr, ws_arr, out_dt, s);
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_array_eval(y));

    const x_rot = try rotateHint8X(x_arr, s);
    defer _ = mlx.mlx_array_free(x_rot);
    const y_pre = try gemvHint8PreRotated(x_rot, w_arr, ws_arr, out_dt, s);
    defer _ = mlx.mlx_array_free(y_pre);
    try mlx.check(mlx.mlx_array_eval(y_pre));

    const y_f32rot = try gemvHint8WithOpts(x_arr, w_arr, ws_arr, out_dt, .float32, null, s);
    defer _ = mlx.mlx_array_free(y_f32rot);
    try mlx.check(mlx.mlx_array_eval(y_f32rot));

    const met = evalMetrics(y_f32rot, out_dt, &rv, k);
    const met_bf = evalMetrics(y, out_dt, &rv, k);
    const met_pre = evalMetrics(y_pre, out_dt, &rv, k);
    const y_bf_v = try a.alloc(f64, rv.ref.len);
    defer a.free(y_bf_v);
    const y_pre_v = try a.alloc(f64, rv.ref.len);
    defer a.free(y_pre_v);
    const y_f32_v = try a.alloc(f64, rv.ref.len);
    defer a.free(y_f32_v);
    for (0..rv.ref.len) |idx| {
        y_bf_v[idx] = arrays.outAt(y, out_dt, idx);
        y_pre_v[idx] = arrays.outAt(y_pre, out_dt, idx);
        y_f32_v[idx] = arrays.outAt(y_f32rot, out_dt, idx);
    }
    const agree_l2 = relL2(y_bf_v, y_pre_v);
    const bf_vs_f32_l2 = relL2(y_bf_v, y_f32_v);
    const agree_lim: f64 = if (out_dt == .float32) 1e-5 else 5e-3;
    const l2_lim: f64 = switch (out_dt) {
        .float32 => 1e-4,
        .float16 => 2e-3,
        else => 5e-3,
    };
    var row128_ok = true;
    var row128_l2: f64 = 0;
    if (force_row and @rem(k, 128) == 0) {
        const y_r128 = try gemvHint8WithOpts(x_arr, w_arr, ws_arr, out_dt, .bfloat16, 128, s);
        defer _ = mlx.mlx_array_free(y_r128);
        try mlx.check(mlx.mlx_array_eval(y_r128));
        const y_r128_v = try a.alloc(f64, rv.ref.len);
        defer a.free(y_r128_v);
        for (0..rv.ref.len) |idx| y_r128_v[idx] = arrays.outAt(y_r128, out_dt, idx);
        row128_l2 = relL2(y_r128_v, y_bf_v);
        row128_ok = row128_l2 <= 5e-3;
    }
    const pass = met.bound_misses == 0 and met.rel_l2 <= l2_lim and
        met_bf.rel_l2 <= 5e-3 and met_pre.rel_l2 <= 5e-3 and
        agree_l2 <= agree_lim and bf_vs_f32_l2 <= 5e-3 and row128_ok;
    const out_name = switch (out_dt) {
        .bfloat16 => "bf16",
        .float16 => "f16",
        else => "f32",
    };
    if (!pass) {
        std.debug.print("gpu-nax hint8_gemv {d}x{d}x{d} in={s} out={s}: f32_l2={e:.3} bf_l2={e:.3} bf_vs_f32={e:.3} r128={e:.3} agree_l2={e:.3} misses={d}/{d} -> FAIL\n", .{
            m, n, k, if (x_f32) "f32" else "bf16", out_name, met.rel_l2, met_bf.rel_l2, bf_vs_f32_l2, row128_l2, agree_l2, met.bound_misses, met.count,
        });
    }
    return pass;
}

fn checkPlantsAndRefusals(s: mlx.mlx_stream) !bool {
    const a = std.heap.c_allocator;
    var ok = true;

    // Planted corruptions on GPU at M = 4, N = 64, K = 2304.
    {
        const m: usize = 4;
        const n: usize = 64;
        const k: usize = 2304;
        const f = bf64.Format.hint8(k).?;
        const x_vals = try a.alloc(f32, m * k);
        defer a.free(x_vals);
        const w_orig = try a.alloc(f32, n * k);
        defer a.free(w_orig);
        fillNormalBf16F32(x_vals, 0xC100, true);
        fillNormalBf16F32(w_orig, 0xC200, false);

        var wq = try bf64.quantize(a, f, .w, w_orig, n, k, true);
        defer wq.deinit(a);
        var rv = try computeF64Ref(a, f, x_vals, m, &wq);
        defer rv.deinit(a);

        const x_arr = mlx.mlx_array_new_data(x_vals.ptr, &[_]c_int{ @intCast(m), @intCast(k) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_arr);
        const w_arr = arrays.array(.i8, std.mem.sliceAsBytes(wq.q), n, k);
        defer _ = mlx.mlx_array_free(w_arr);
        const ws_arr = mlx.mlx_array_new_data(wq.s.ptr, &[_]c_int{ @intCast(wq.nb), @intCast(n) }, 2, .float32);
        defer _ = mlx.mlx_array_free(ws_arr);

        // Plant 1: x rows shifted by 1.
        const x_shift = try a.alloc(f32, m * k);
        defer a.free(x_shift);
        @memcpy(x_shift[0 .. (m - 1) * k], x_vals[k..]);
        @memcpy(x_shift[(m - 1) * k ..], x_vals[0..k]);
        const xs_arr = mlx.mlx_array_new_data(x_shift.ptr, &[_]c_int{ @intCast(m), @intCast(k) }, 2, .float32);
        defer _ = mlx.mlx_array_free(xs_arr);
        const y_p1 = try gemvHint8(xs_arr, w_arr, ws_arr, .float32, s);
        defer _ = mlx.mlx_array_free(y_p1);
        try mlx.check(mlx.mlx_array_eval(y_p1));
        const m1 = evalMetrics(y_p1, .float32, &rv, k);
        ok = ok and (m1.rel_l2 > 0.5);

        // Plant 2: scales shifted by 1 block.
        const ws_shift = try a.alloc(f32, wq.s.len);
        defer a.free(ws_shift);
        @memcpy(ws_shift[0 .. (wq.nb - 1) * n], wq.s[n..]);
        @memcpy(ws_shift[(wq.nb - 1) * n ..], wq.s[0..n]);
        const wss_arr = mlx.mlx_array_new_data(ws_shift.ptr, &[_]c_int{ @intCast(wq.nb), @intCast(n) }, 2, .float32);
        defer _ = mlx.mlx_array_free(wss_arr);
        const y_p2 = try gemvHint8(x_arr, w_arr, wss_arr, .float32, s);
        defer _ = mlx.mlx_array_free(y_p2);
        try mlx.check(mlx.mlx_array_eval(y_p2));
        const m2 = evalMetrics(y_p2, .float32, &rv, k);
        ok = ok and (m2.rel_l2 > 0.1);

        // Plant 3: unrotated weights (rotate = false).
        var wq_unrot = try bf64.quantize(a, f, .w, w_orig, n, k, false);
        defer wq_unrot.deinit(a);
        const wu_arr = arrays.array(.i8, std.mem.sliceAsBytes(wq_unrot.q), n, k);
        defer _ = mlx.mlx_array_free(wu_arr);
        const wsu_arr = mlx.mlx_array_new_data(wq_unrot.s.ptr, &[_]c_int{ @intCast(wq_unrot.nb), @intCast(n) }, 2, .float32);
        defer _ = mlx.mlx_array_free(wsu_arr);
        const y_p3 = try gemvHint8(x_arr, wu_arr, wsu_arr, .float32, s);
        defer _ = mlx.mlx_array_free(y_p3);
        try mlx.check(mlx.mlx_array_eval(y_p3));
        const m3 = evalMetrics(y_p3, .float32, &rv, k);
        ok = ok and (m3.rel_l2 > 0.5);
    }

    // Refusal checks by name.
    {
        const zeros_f32 = try a.alloc(f32, 17 * 1152);
        defer a.free(zeros_f32);
        @memset(zeros_f32, 0);
        const zeros_i8 = try a.alloc(u8, 64 * 1152);
        defer a.free(zeros_i8);
        @memset(zeros_i8, 0);

        const x_ok = mlx.mlx_array_new_data(zeros_f32.ptr, &[_]c_int{ 4, 1152 }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_ok);
        const x_m17 = mlx.mlx_array_new_data(zeros_f32.ptr, &[_]c_int{ 17, 1152 }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_m17);
        const x_k100 = mlx.mlx_array_new_data(zeros_f32.ptr, &[_]c_int{ 4, 100 }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_k100);
        const x_i8 = arrays.array(.i8, zeros_i8[0 .. 4 * 1152], 4, 1152);
        defer _ = mlx.mlx_array_free(x_i8);

        const w_ok = arrays.array(.i8, zeros_i8[0 .. 64 * 1152], 64, 1152);
        defer _ = mlx.mlx_array_free(w_ok);
        const w_k100 = arrays.array(.i8, zeros_i8[0 .. 64 * 100], 64, 100);
        defer _ = mlx.mlx_array_free(w_k100);
        const w_f32 = mlx.mlx_array_new_data(zeros_f32.ptr, &[_]c_int{ 64, 1152 }, 2, .float32);
        defer _ = mlx.mlx_array_free(w_f32);

        const ws_ok = mlx.mlx_array_new_data(zeros_f32.ptr, &[_]c_int{ 9, 64 }, 2, .float32);
        defer _ = mlx.mlx_array_free(ws_ok);
        const ws_row = mlx.mlx_array_new_data(zeros_f32.ptr, &[_]c_int{64}, 1, .float32);
        defer _ = mlx.mlx_array_free(ws_row);
        const ws_bad_row = mlx.mlx_array_new_data(zeros_f32.ptr, &[_]c_int{32}, 1, .float32);
        defer _ = mlx.mlx_array_free(ws_bad_row);

        const x_r128 = mlx.mlx_array_new_data(zeros_f32.ptr, &[_]c_int{ 4, 128 }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_r128);
        const w_r128 = arrays.array(.i8, zeros_i8[0 .. 64 * 128], 64, 128);
        defer _ = mlx.mlx_array_free(w_r128);
        const ws_blk128 = mlx.mlx_array_new_data(zeros_f32.ptr, &[_]c_int{ 1, 64 }, 2, .float32);
        defer _ = mlx.mlx_array_free(ws_blk128);

        var ws_bf16 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ws_bf16);
        try mlx.check(mlx.mlx_astype(&ws_bf16, ws_ok, .bfloat16, s));

        ok = ok and (refusal(x_m17, w_ok, ws_ok, .bfloat16) != null);
        ok = ok and (refusal(x_k100, w_k100, ws_row, .bfloat16) != null);
        ok = ok and (refusal(x_i8, w_ok, ws_ok, .bfloat16) != null);
        ok = ok and (refusal(x_ok, w_f32, ws_ok, .bfloat16) != null);
        ok = ok and (refusal(x_ok, w_ok, ws_bad_row, .bfloat16) != null);
        ok = ok and (refusal(x_r128, w_r128, ws_blk128, .bfloat16) != null);
        ok = ok and (refusal(x_ok, w_ok, ws_bf16, .bfloat16) != null);
        ok = ok and (refusal(x_ok, w_ok, ws_ok, .int32) != null);
        ok = ok and (refusal(x_ok, w_ok, ws_ok, .bfloat16) == null);
        ok = ok and (refusal(x_ok, w_ok, ws_row, .bfloat16) == null);
        ok = ok and (refusal(x_r128, w_r128, ws_row, .float32) == null);
    }

    return ok;
}

fn runGemvHint8Correctness() !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    mlx.mlx_set_error_handler(errHandler, null, null);
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var ok = true;
    const ms = [_]usize{ 1, 4, 8 };
    const ks = [_]usize{ 64, 128, 1152, 2304, 3072 };
    const ns = [_]usize{ 64, 1024, 2304 };
    const outs = [_]mlx.mlx_dtype{ .bfloat16, .float32 };

    var idx: u64 = 0;
    for (ms) |m| {
        for (ks) |k| {
            for (ns) |n| {
                for (outs) |out_dt| {
                    ok = (try checkCase(m, n, k, false, false, out_dt, 0xD000 + idx * 4, s)) and ok;
                    idx += 1;
                }
            }
        }
    }

    // f32 input coverage, M = 16 ceiling, f16 output, edge/small-N, and full-row I8-H256-RF (K > 256) coverage.
    ok = (try checkCase(1, 64, 64, true, false, .float32, 0xE001, s)) and ok;
    ok = (try checkCase(4, 1024, 1152, true, false, .bfloat16, 0xE002, s)) and ok;
    ok = (try checkCase(8, 2304, 2304, true, false, .float32, 0xE003, s)) and ok;
    ok = (try checkCase(16, 1024, 2304, false, false, .bfloat16, 0xE004, s)) and ok;
    ok = (try checkCase(16, 64, 128, true, false, .float32, 0xE005, s)) and ok;
    ok = (try checkCase(3, 200, 1152, false, false, .float16, 0xE006, s)) and ok;
    ok = (try checkCase(1, 1, 64, false, false, .float32, 0xE007, s)) and ok;
    ok = (try checkCase(1, 8600, 2304, false, true, .bfloat16, 0xE008, s)) and ok;
    ok = (try checkCase(4, 1024, 2304, true, true, .float32, 0xE009, s)) and ok;
    ok = (try checkCase(7, 2304, 2304, false, true, .bfloat16, 0xE00B, s)) and ok;
    ok = (try checkCase(8, 2304, 2304, false, true, .bfloat16, 0xE00C, s)) and ok;
    ok = (try checkCase(7, 2304, 2304, false, false, .bfloat16, 0xE00D, s)) and ok;
    ok = (try checkCase(16, 2304, 3072, false, true, .bfloat16, 0xE00A, s)) and ok;

    ok = (try checkPlantsAndRefusals(s)) and ok;
    ok = (try checkMulti3NsgAndArgmaxSoftcap(s)) and ok;
    ok = (try checkRpl2Parity(s)) and ok;
    std.debug.print("gpu-nax hint8_gemv: {d} grid cases + f32/M=16/edge + plants/refusals + multi3_nsg/argmax + rpl2 -> {s}\n", .{
        idx, if (ok) "ok" else "FAIL",
    });
    try std.testing.expect(ok);
}

fn checkMulti3NsgCase(
    m: usize,
    n: usize,
    n0: usize,
    n01: usize,
    k: usize,
    x_f32: bool,
    force_row: bool,
    out_dt: mlx.mlx_dtype,
    seed: u64,
    s: mlx.mlx_stream,
) !bool {
    const a = std.heap.c_allocator;
    const f = if (force_row) (bf64.Format.hint8Row(k) orelse return error.InvalidHint8K) else (bf64.Format.hint8(k) orelse return error.InvalidHint8K);
    const x0_vals = try a.alloc(f32, m * k);
    defer a.free(x0_vals);
    const x1_vals = try a.alloc(f32, m * k);
    defer a.free(x1_vals);
    const x2_vals = try a.alloc(f32, m * k);
    defer a.free(x2_vals);
    const w_orig = try a.alloc(f32, n * k);
    defer a.free(w_orig);
    fillNormalBf16F32(x0_vals, seed, !x_f32);
    fillNormalBf16F32(x1_vals, seed + 17, !x_f32);
    fillNormalBf16F32(x2_vals, seed + 31, !x_f32);
    fillNormalBf16F32(w_orig, seed + 53, false);

    var wq = try bf64.quantize(a, f, .w, w_orig, n, k, true);
    defer wq.deinit(a);

    const rot_dt: mlx.mlx_dtype = if (x_f32) .float32 else .bfloat16;
    const x0_arr = mlx.mlx_array_new_data(x0_vals.ptr, &[_]c_int{ @intCast(m), @intCast(k) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x0_arr);
    const x1_arr = mlx.mlx_array_new_data(x1_vals.ptr, &[_]c_int{ @intCast(m), @intCast(k) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x1_arr);
    const x2_arr = mlx.mlx_array_new_data(x2_vals.ptr, &[_]c_int{ @intCast(m), @intCast(k) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x2_arr);

    const xr0 = try rotateHint8XWithDtype(x0_arr, rot_dt, s);
    defer _ = mlx.mlx_array_free(xr0);
    const xr1 = try rotateHint8XWithDtype(x1_arr, rot_dt, s);
    defer _ = mlx.mlx_array_free(xr1);
    const xr2 = try rotateHint8XWithDtype(x2_arr, rot_dt, s);
    defer _ = mlx.mlx_array_free(xr2);

    const w_arr = arrays.array(.i8, std.mem.sliceAsBytes(wq.q), n, k);
    defer _ = mlx.mlx_array_free(w_arr);
    const ws_shape_row = [_]c_int{@intCast(n)};
    const ws_shape_blk = [_]c_int{ @intCast(wq.nb), @intCast(n) };
    const ws_arr = if (f.scale == .row)
        mlx.mlx_array_new_data(wq.s.ptr, &ws_shape_row, 1, .float32)
    else
        mlx.mlx_array_new_data(wq.s.ptr, &ws_shape_blk, 2, .float32);
    defer _ = mlx.mlx_array_free(ws_arr);

    const y_nsg4 = try gemvHint8Multi3PreRotatedWithOptsNsg(xr0, xr1, xr2, w_arr, ws_arr, @intCast(n0), @intCast(n01), out_dt, null, 4, s);
    defer _ = mlx.mlx_array_free(y_nsg4);
    const y_nsg2 = try gemvHint8Multi3PreRotatedWithOptsNsg(xr0, xr1, xr2, w_arr, ws_arr, @intCast(n0), @intCast(n01), out_dt, null, 2, s);
    defer _ = mlx.mlx_array_free(y_nsg2);
    const y_def = try gemvHint8PreRotatedMulti3(xr0, xr1, xr2, w_arr, ws_arr, @intCast(n0), @intCast(n01), out_dt, null, s);
    defer _ = mlx.mlx_array_free(y_def);

    const y_s0 = try gemvHint8PreRotated(xr0, w_arr, ws_arr, out_dt, s);
    defer _ = mlx.mlx_array_free(y_s0);
    const y_s1 = try gemvHint8PreRotated(xr1, w_arr, ws_arr, out_dt, s);
    defer _ = mlx.mlx_array_free(y_s1);
    const y_s2 = try gemvHint8PreRotated(xr2, w_arr, ws_arr, out_dt, s);
    defer _ = mlx.mlx_array_free(y_s2);

    try mlx.check(mlx.mlx_array_eval(y_nsg4));
    try mlx.check(mlx.mlx_array_eval(y_nsg2));
    try mlx.check(mlx.mlx_array_eval(y_def));
    try mlx.check(mlx.mlx_array_eval(y_s0));
    try mlx.check(mlx.mlx_array_eval(y_s1));
    try mlx.check(mlx.mlx_array_eval(y_s2));

    var bad: usize = 0;
    for (0..m) |mi| {
        for (0..n) |ni| {
            const idx_mn = mi * n + ni;
            const v4 = arrays.outAt(y_nsg4, out_dt, idx_mn);
            const v2 = arrays.outAt(y_nsg2, out_dt, idx_mn);
            const vd = arrays.outAt(y_def, out_dt, idx_mn);
            const y_ref = if (ni < n0) y_s0 else if (ni < n01) y_s1 else y_s2;
            const vr = arrays.outAt(y_ref, out_dt, idx_mn);
            if (v4 != v2 or v4 != vd or v4 != vr) bad += 1;
        }
    }
    if (bad > 0) {
        std.debug.print("gpu-nax hint8_gemv multi3_nsg2 m={d} n={d} k={d} f32={} row={}: {d} mismatches -> FAIL\n", .{
            m, n, k, x_f32, force_row, bad,
        });
    }
    return bad == 0;
}

fn checkArgmaxSoftcapParityCase(
    m: usize,
    vocab: usize,
    k: usize,
    force_row: bool,
    out_dt: mlx.mlx_dtype,
    softcap: f32,
    shards: c_int,
    with_mask: bool,
    seed: u64,
    s: mlx.mlx_stream,
) !bool {
    const a = std.heap.c_allocator;
    const f = if (force_row) (bf64.Format.hint8Row(k) orelse return error.InvalidHint8K) else (bf64.Format.hint8(k) orelse return error.InvalidHint8K);
    const x_vals = try a.alloc(f32, m * k);
    defer a.free(x_vals);
    const w_orig = try a.alloc(f32, vocab * k);
    defer a.free(w_orig);
    fillNormalBf16F32(x_vals, seed, true);
    fillNormalBf16F32(w_orig, seed + 1, false);

    var wq = try bf64.quantize(a, f, .w, w_orig, vocab, k, true);
    defer wq.deinit(a);

    const x_f32 = mlx.mlx_array_new_data(x_vals.ptr, &[_]c_int{ @intCast(m), @intCast(k) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_f32);
    var x_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_bf16);
    try mlx.check(mlx.mlx_astype(&x_bf16, x_f32, .bfloat16, s));

    const w_arr = arrays.array(.i8, std.mem.sliceAsBytes(wq.q), vocab, k);
    defer _ = mlx.mlx_array_free(w_arr);
    const ws_shape_row = [_]c_int{@intCast(vocab)};
    const ws_shape_blk = [_]c_int{ @intCast(wq.nb), @intCast(vocab) };
    const ws_arr = if (f.scale == .row)
        mlx.mlx_array_new_data(wq.s.ptr, &ws_shape_row, 1, .float32)
    else
        mlx.mlx_array_new_data(wq.s.ptr, &ws_shape_blk, 2, .float32);
    defer _ = mlx.mlx_array_free(ws_arr);

    const logits = try gemvHint8(x_bf16, w_arr, ws_arr, out_dt, s);
    defer _ = mlx.mlx_array_free(logits);
    try mlx.check(mlx.mlx_array_eval(logits));

    const mask_u8 = try a.alloc(u8, vocab);
    defer a.free(mask_u8);
    @memset(mask_u8, 0);
    if (with_mask) {
        // Suppress the unmasked global argmax per row plus a contiguous prefix so both kernels change winners.
        for (0..@min(vocab, 64)) |ni| mask_u8[ni] = 1;
        for (0..m) |mi| {
            var best_v: f32 = -std.math.inf(f32);
            var best_i: usize = 0;
            for (0..vocab) |ni| {
                const v: f32 = @floatCast(arrays.outAt(logits, out_dt, mi * vocab + ni));
                if (v > best_v) {
                    best_v = v;
                    best_i = ni;
                }
            }
            mask_u8[best_i] = 1;
        }
    }
    const mask_arr = mlx.mlx_array_new_data(mask_u8.ptr, &[_]c_int{@intCast(vocab)}, 1, .bool_);
    defer _ = mlx.mlx_array_free(mask_arr);
    const mask_opt: ?mlx.mlx_array = if (with_mask) mask_arr else null;

    const pm4 = try gemvHint8Argmax(x_bf16, w_arr, ws_arr, out_dt, @intCast(vocab), softcap, mask_opt, shards, null, s);
    defer _ = mlx.mlx_array_free(pm4);
    const pm6 = try gemvHint8BlockArgmax(x_bf16, w_arr, ws_arr, out_dt, @intCast(vocab), softcap, mask_opt, shards, null, s);
    defer _ = mlx.mlx_array_free(pm6);
    try mlx.check(mlx.mlx_array_eval(pm4));
    try mlx.check(mlx.mlx_array_eval(pm6));

    const p4 = mlx.mlx_array_data_float32(pm4) orelse return error.NoHostData;
    const p6 = mlx.mlx_array_data_float32(pm6) orelse return error.NoHostData;

    const sh_u: usize = @intCast(shards);
    var ok = true;
    for (0..m) |mi| {
        var ref_v: f32 = -std.math.inf(f32);
        var ref_i: i32 = @intCast(vocab);
        for (0..vocab) |ni| {
            if (with_mask and mask_u8[ni] != 0) continue;
            const raw: f32 = @floatCast(arrays.outAt(logits, out_dt, mi * vocab + ni));
            const val: f32 = if (softcap > 0.0) softcap * std.math.tanh(raw / softcap) else raw;
            const ni_i: i32 = @intCast(ni);
            if (!std.math.isNan(val) and val != -std.math.inf(f32)) {
                if (val > ref_v or (val == ref_v and ni_i < ref_i)) {
                    ref_v = val;
                    ref_i = ni_i;
                }
            }
        }

        var val4: f32 = -std.math.inf(f32);
        var idx4: i32 = @intCast(vocab);
        var val6: f32 = -std.math.inf(f32);
        var idx6: i32 = @intCast(vocab);
        for (0..sh_u) |si| {
            const at = (mi * sh_u + si) * 4;
            const sv4 = p4[at + 0];
            const si4: i32 = @bitCast(p4[at + 3]);
            if (sv4 > val4 or (sv4 == val4 and si4 < idx4)) {
                val4 = sv4;
                idx4 = si4;
            }
            const sv6 = p6[at + 0];
            const si6: i32 = @bitCast(p6[at + 3]);
            if (sv6 > val6 or (sv6 == val6 and si6 < idx6)) {
                val6 = sv6;
                idx6 = si6;
            }
        }
        const match4 = (idx4 == ref_i) and (@abs(val4 - ref_v) <= 1e-4);
        const match6 = (idx6 == ref_i) and (@abs(val6 - ref_v) <= 1e-4);
        if (!match4 or !match6) {
            std.debug.print("gpu-nax hint8_argmax softcap={d} shards={d} mask={} m={d} row={}: ref=({e:.5},{d}) s4=({e:.5},{d}) s6=({e:.5},{d}) -> FAIL\n", .{
                softcap, shards, with_mask, mi, force_row, ref_v, ref_i, val4, idx4, val6, idx6,
            });
            ok = false;
        }
    }
    return ok;
}

fn checkMulti3NsgAndArgmaxSoftcap(s: mlx.mlx_stream) !bool {
    var ok = true;
    // Multi3 NSG=2 vs NSG=4 parity (aligned & edge N, bf16 & f32 x_rot, block & row scales, M=1,4,8).
    for ([_]usize{ 1, 4, 8 }) |m| {
        ok = (try checkMulti3NsgCase(m, 192, 64, 128, 2304, false, false, .bfloat16, 0x7100 + m, s)) and ok;
        ok = (try checkMulti3NsgCase(m, 200, 53, 131, 2304, false, true, .bfloat16, 0x7200 + m, s)) and ok;
        ok = (try checkMulti3NsgCase(m, 192, 64, 128, 256, true, true, .float32, 0x7300 + m, s)) and ok;
    }

    // STEP 4 / STEP 6 softcap + mask argmax parity.
    for ([_]usize{ 1, 4 }) |m| {
        for ([_]bool{ false, true }) |force_row| {
            for ([_]f32{ 0.0, 30.0 }) |cap| {
                for ([_]bool{ false, true }) |with_mask| {
                    ok = (try checkArgmaxSoftcapParityCase(m, 640, 2304, force_row, .bfloat16, cap, 4, with_mask, 0x7400 + m + @as(u64, @intFromBool(force_row)) * 8 + @as(u64, @intFromBool(with_mask)) * 16, s)) and ok;
                }
            }
        }
    }
    ok = (try checkArgmaxSoftcapParityCase(2, 640, 2304, true, .bfloat16, 30.0, 1, false, 0x7500, s)) and ok;
    return ok;
}

test "gpu-nax: hint8_gemv multi3 nsg2 parity and argmax softcap parity" {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    mlx.mlx_set_error_handler(errHandler, null, null);
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    try std.testing.expect(try checkMulti3NsgAndArgmaxSoftcap(s));
}

fn checkMaxAbsExact(a_arr: mlx.mlx_array, b_arr: mlx.mlx_array, out_dt: mlx.mlx_dtype, count: usize) struct { max_abs: f64, bad: usize } {
    var max_abs: f64 = 0.0;
    var bad: usize = 0;
    for (0..count) |idx| {
        const va = arrays.outAt(a_arr, out_dt, idx);
        const vb = arrays.outAt(b_arr, out_dt, idx);
        const d = @abs(va - vb);
        if (std.math.isNan(d)) {
            bad += 1;
        } else {
            max_abs = @max(max_abs, d);
            if (d != 0.0) bad += 1;
        }
    }
    return .{ .max_abs = max_abs, .bad = bad };
}

fn checkRpl2SingleCase(
    m: usize,
    n: usize,
    k: usize,
    x_f32: bool,
    force_row: bool,
    row_b_blk_override: ?c_int,
    out_dt: mlx.mlx_dtype,
    nsg: c_int,
    seed: u64,
    s: mlx.mlx_stream,
) !bool {
    const a = std.heap.c_allocator;
    const f = if (force_row) (bf64.Format.hint8Row(k) orelse return error.InvalidHint8K) else (bf64.Format.hint8(k) orelse return error.InvalidHint8K);
    const x_vals = try a.alloc(f32, m * k);
    defer a.free(x_vals);
    const w_orig = try a.alloc(f32, n * k);
    defer a.free(w_orig);
    fillNormalBf16F32(x_vals, seed, !x_f32);
    fillNormalBf16F32(w_orig, seed + 1, false);

    var wq = try bf64.quantize(a, f, .w, w_orig, n, k, true);
    defer wq.deinit(a);

    const rot_dt: mlx.mlx_dtype = if (x_f32) .float32 else .bfloat16;
    const x_f32_arr = mlx.mlx_array_new_data(x_vals.ptr, &[_]c_int{ @intCast(m), @intCast(k) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_f32_arr);
    const xr = try rotateHint8XWithDtype(x_f32_arr, rot_dt, s);
    defer _ = mlx.mlx_array_free(xr);

    const w_arr = arrays.array(.i8, std.mem.sliceAsBytes(wq.q), n, k);
    defer _ = mlx.mlx_array_free(w_arr);
    const ws_shape_row = [_]c_int{@intCast(n)};
    const ws_shape_blk = [_]c_int{ @intCast(wq.nb), @intCast(n) };
    const ws_arr = if (f.scale == .row)
        mlx.mlx_array_new_data(wq.s.ptr, &ws_shape_row, 1, .float32)
    else
        mlx.mlx_array_new_data(wq.s.ptr, &ws_shape_blk, 2, .float32);
    defer _ = mlx.mlx_array_free(ws_arr);

    const y1 = try gemvHint8PreRotatedWithOptsRpl(xr, w_arr, ws_arr, out_dt, row_b_blk_override, nsg, 1, s);
    defer _ = mlx.mlx_array_free(y1);
    const y2 = try gemvHint8PreRotatedWithOptsRpl(xr, w_arr, ws_arr, out_dt, row_b_blk_override, nsg, 2, s);
    defer _ = mlx.mlx_array_free(y2);
    try mlx.check(mlx.mlx_array_eval(y1));
    try mlx.check(mlx.mlx_array_eval(y2));

    const res = checkMaxAbsExact(y2, y1, out_dt, m * n);
    if (res.bad > 0 or res.max_abs != 0.0) {
        std.debug.print("gpu-nax hint8_gemv rpl2_single m={d} n={d} k={d} nsg={d} row={} f32={} out={d}: bad={d} max_abs={e:.3} -> FAIL\n", .{
            m, n, k, nsg, force_row, x_f32, @intFromEnum(out_dt), res.bad, res.max_abs,
        });
        return false;
    }
    return true;
}

fn checkRpl2Multi3Case(
    m: usize,
    n: usize,
    n0: usize,
    n01: usize,
    k: usize,
    x_f32: bool,
    force_row: bool,
    row_b_blk_override: ?c_int,
    out_dt: mlx.mlx_dtype,
    nsg: c_int,
    seed: u64,
    s: mlx.mlx_stream,
) !bool {
    const a = std.heap.c_allocator;
    const f = if (force_row) (bf64.Format.hint8Row(k) orelse return error.InvalidHint8K) else (bf64.Format.hint8(k) orelse return error.InvalidHint8K);
    const x0_vals = try a.alloc(f32, m * k);
    defer a.free(x0_vals);
    const x1_vals = try a.alloc(f32, m * k);
    defer a.free(x1_vals);
    const x2_vals = try a.alloc(f32, m * k);
    defer a.free(x2_vals);
    const w_orig = try a.alloc(f32, n * k);
    defer a.free(w_orig);
    fillNormalBf16F32(x0_vals, seed, !x_f32);
    fillNormalBf16F32(x1_vals, seed + 17, !x_f32);
    fillNormalBf16F32(x2_vals, seed + 31, !x_f32);
    fillNormalBf16F32(w_orig, seed + 53, false);

    var wq = try bf64.quantize(a, f, .w, w_orig, n, k, true);
    defer wq.deinit(a);

    const rot_dt: mlx.mlx_dtype = if (x_f32) .float32 else .bfloat16;
    const x0_arr = mlx.mlx_array_new_data(x0_vals.ptr, &[_]c_int{ @intCast(m), @intCast(k) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x0_arr);
    const x1_arr = mlx.mlx_array_new_data(x1_vals.ptr, &[_]c_int{ @intCast(m), @intCast(k) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x1_arr);
    const x2_arr = mlx.mlx_array_new_data(x2_vals.ptr, &[_]c_int{ @intCast(m), @intCast(k) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x2_arr);

    const xr0 = try rotateHint8XWithDtype(x0_arr, rot_dt, s);
    defer _ = mlx.mlx_array_free(xr0);
    const xr1 = try rotateHint8XWithDtype(x1_arr, rot_dt, s);
    defer _ = mlx.mlx_array_free(xr1);
    const xr2 = try rotateHint8XWithDtype(x2_arr, rot_dt, s);
    defer _ = mlx.mlx_array_free(xr2);

    const w_arr = arrays.array(.i8, std.mem.sliceAsBytes(wq.q), n, k);
    defer _ = mlx.mlx_array_free(w_arr);
    const ws_shape_row = [_]c_int{@intCast(n)};
    const ws_shape_blk = [_]c_int{ @intCast(wq.nb), @intCast(n) };
    const ws_arr = if (f.scale == .row)
        mlx.mlx_array_new_data(wq.s.ptr, &ws_shape_row, 1, .float32)
    else
        mlx.mlx_array_new_data(wq.s.ptr, &ws_shape_blk, 2, .float32);
    defer _ = mlx.mlx_array_free(ws_arr);

    const y1 = try gemvHint8Multi3PreRotatedWithOptsNsgRpl(xr0, xr1, xr2, w_arr, ws_arr, @intCast(n0), @intCast(n01), out_dt, row_b_blk_override, nsg, 1, s);
    defer _ = mlx.mlx_array_free(y1);
    const y2 = try gemvHint8Multi3PreRotatedWithOptsNsgRpl(xr0, xr1, xr2, w_arr, ws_arr, @intCast(n0), @intCast(n01), out_dt, row_b_blk_override, nsg, 2, s);
    defer _ = mlx.mlx_array_free(y2);
    try mlx.check(mlx.mlx_array_eval(y1));
    try mlx.check(mlx.mlx_array_eval(y2));

    const res = checkMaxAbsExact(y2, y1, out_dt, m * n);
    if (res.bad > 0 or res.max_abs != 0.0) {
        std.debug.print("gpu-nax hint8_gemv rpl2_multi3 m={d} n={d} ({d}/{d}) k={d} nsg={d} row={} f32={} out={d}: bad={d} max_abs={e:.3} -> FAIL\n", .{
            m, n, n0, n01, k, nsg, force_row, x_f32, @intFromEnum(out_dt), res.bad, res.max_abs,
        });
        return false;
    }
    return true;
}

fn checkRpl2ArgmaxCase(
    m: usize,
    n_tot: usize,
    vocab: usize,
    k: usize,
    x_f32: bool,
    force_row: bool,
    row_b_blk_override: ?c_int,
    out_dt: mlx.mlx_dtype,
    softcap: f32,
    shards: c_int,
    with_mask: bool,
    nsg: c_int,
    seed: u64,
    s: mlx.mlx_stream,
) !bool {
    const a = std.heap.c_allocator;
    const f = if (force_row) (bf64.Format.hint8Row(k) orelse return error.InvalidHint8K) else (bf64.Format.hint8(k) orelse return error.InvalidHint8K);
    const x_vals = try a.alloc(f32, m * k);
    defer a.free(x_vals);
    const w_orig = try a.alloc(f32, n_tot * k);
    defer a.free(w_orig);
    fillNormalBf16F32(x_vals, seed, !x_f32);
    fillNormalBf16F32(w_orig, seed + 1, false);

    var wq = try bf64.quantize(a, f, .w, w_orig, n_tot, k, true);
    defer wq.deinit(a);

    const rot_dt: mlx.mlx_dtype = if (x_f32) .float32 else .bfloat16;
    const x_f32_arr = mlx.mlx_array_new_data(x_vals.ptr, &[_]c_int{ @intCast(m), @intCast(k) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_f32_arr);
    const xr = try rotateHint8XWithDtype(x_f32_arr, rot_dt, s);
    defer _ = mlx.mlx_array_free(xr);

    const w_arr = arrays.array(.i8, std.mem.sliceAsBytes(wq.q), n_tot, k);
    defer _ = mlx.mlx_array_free(w_arr);
    const ws_shape_row = [_]c_int{@intCast(n_tot)};
    const ws_shape_blk = [_]c_int{ @intCast(wq.nb), @intCast(n_tot) };
    const ws_arr = if (f.scale == .row)
        mlx.mlx_array_new_data(wq.s.ptr, &ws_shape_row, 1, .float32)
    else
        mlx.mlx_array_new_data(wq.s.ptr, &ws_shape_blk, 2, .float32);
    defer _ = mlx.mlx_array_free(ws_arr);

    const mask_u8 = try a.alloc(u8, vocab);
    defer a.free(mask_u8);
    @memset(mask_u8, 0);
    if (with_mask) {
        for (0..vocab) |ni| {
            if ((ni % 3) == 0) mask_u8[ni] = 1;
        }
        // Keep at least one unmasked token when vocab == 1.
        if (vocab == 1) mask_u8[0] = 0;
    }
    const mask_arr = mlx.mlx_array_new_data(mask_u8.ptr, &[_]c_int{@intCast(vocab)}, 1, .bool_);
    defer _ = mlx.mlx_array_free(mask_arr);
    const mask_opt: ?mlx.mlx_array = if (with_mask) mask_arr else null;

    const pm1 = try gemvHint8PreRotatedArgmaxWithOptsRpl(xr, w_arr, ws_arr, out_dt, @intCast(vocab), softcap, mask_opt, shards, row_b_blk_override, nsg, 1, s);
    defer _ = mlx.mlx_array_free(pm1);
    const pm2 = try gemvHint8PreRotatedArgmaxWithOptsRpl(xr, w_arr, ws_arr, out_dt, @intCast(vocab), softcap, mask_opt, shards, row_b_blk_override, nsg, 2, s);
    defer _ = mlx.mlx_array_free(pm2);
    try mlx.check(mlx.mlx_array_eval(pm1));
    try mlx.check(mlx.mlx_array_eval(pm2));

    const p1 = mlx.mlx_array_data_float32(pm1) orelse return error.NoHostData;
    const p2 = mlx.mlx_array_data_float32(pm2) orelse return error.NoHostData;
    const sh_u: usize = @intCast(shards);
    var ok = true;
    for (0..m) |mi| {
        var val1: f32 = -std.math.inf(f32);
        var idx1: i32 = @intCast(vocab);
        var val2: f32 = -std.math.inf(f32);
        var idx2: i32 = @intCast(vocab);
        for (0..sh_u) |si| {
            const at = (mi * sh_u + si) * 4;
            const sv1 = p1[at + 0];
            const si1: i32 = @bitCast(p1[at + 3]);
            if (sv1 > val1 or (sv1 == val1 and si1 < idx1)) {
                val1 = sv1;
                idx1 = si1;
            }
            const sv2 = p2[at + 0];
            const si2: i32 = @bitCast(p2[at + 3]);
            if (sv2 > val2 or (sv2 == val2 and si2 < idx2)) {
                val2 = sv2;
                idx2 = si2;
            }
        }
        const diff = @abs(@as(f64, val2) - @as(f64, val1));
        if (idx1 != idx2 or std.math.isNan(diff) or diff != 0.0) {
            std.debug.print("gpu-nax hint8_gemv rpl2_argmax m={d} row={d} vocab={d}/{d} nsg={d} cap={d} mask={} shards={d}: rpl1=({e:.6},{d}) rpl2=({e:.6},{d}) diff={e:.3} -> FAIL\n", .{
                m, mi, vocab, n_tot, nsg, softcap, with_mask, shards, val1, idx1, val2, idx2, diff,
            });
            ok = false;
        }
    }
    return ok;
}

fn checkBlockArgmaxXsTgParity(s: mlx.mlx_stream) !bool {
    const a = std.heap.c_allocator;
    const max_vocab: usize = 131072;
    const k: usize = 2304;
    const m_max: usize = 8;
    const f_blk = bf64.Format.hint8(k) orelse return error.InvalidHint8K;
    const nb: usize = @divExact(k, f_blk.b);

    const x_host = try a.alloc(f32, m_max * k);
    defer a.free(x_host);
    fillNormalBf16F32(x_host, 0xD1000001, true);
    const x_full_f32 = mlx.mlx_array_new_data(x_host.ptr, &[_]c_int{ @intCast(m_max), @intCast(k) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_full_f32);
    var x_full_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_full_bf);
    try mlx.check(mlx.mlx_astype(&x_full_bf, x_full_f32, .bfloat16, s));
    try mlx.check(mlx.mlx_array_eval(x_full_bf));

    const w_host = try a.alloc(i8, max_vocab * k);
    defer a.free(w_host);
    for (w_host, 0..) |*p, idx| {
        p.* = @as(i8, @intCast(@as(isize, @intCast((idx * 23 + 11) % 241)) - 120));
    }
    const w_full = arrays.array(.i8, std.mem.sliceAsBytes(w_host), max_vocab, k);
    defer _ = mlx.mlx_array_free(w_full);
    try mlx.check(mlx.mlx_array_eval(w_full));

    const ws_row_host = try a.alloc(f32, max_vocab);
    defer a.free(ws_row_host);
    for (ws_row_host, 0..) |*p, idx| p.* = 0.01 + @as(f32, @floatFromInt(idx % 19)) * 0.0015;
    const ws_row_full = mlx.mlx_array_new_data(ws_row_host.ptr, &[_]c_int{@intCast(max_vocab)}, 1, .float32);
    defer _ = mlx.mlx_array_free(ws_row_full);
    try mlx.check(mlx.mlx_array_eval(ws_row_full));

    const ws_blk_131k_host = try a.alloc(f32, nb * max_vocab);
    defer a.free(ws_blk_131k_host);
    for (ws_blk_131k_host, 0..) |*p, idx| p.* = 0.008 + @as(f32, @floatFromInt((idx * 7) % 23)) * 0.0012;
    const ws_blk_131k = mlx.mlx_array_new_data(ws_blk_131k_host.ptr, &[_]c_int{ @intCast(nb), @intCast(max_vocab) }, 2, .float32);
    defer _ = mlx.mlx_array_free(ws_blk_131k);
    try mlx.check(mlx.mlx_array_eval(ws_blk_131k));

    const small_vocab: usize = 999;
    const ws_blk_999_host = try a.alloc(f32, nb * small_vocab);
    defer a.free(ws_blk_999_host);
    for (0..nb) |bi| {
        @memcpy(
            ws_blk_999_host[bi * small_vocab .. (bi + 1) * small_vocab],
            ws_blk_131k_host[bi * max_vocab .. bi * max_vocab + small_vocab],
        );
    }
    const ws_blk_999 = mlx.mlx_array_new_data(ws_blk_999_host.ptr, &[_]c_int{ @intCast(nb), @intCast(small_vocab) }, 2, .float32);
    defer _ = mlx.mlx_array_free(ws_blk_999);
    try mlx.check(mlx.mlx_array_eval(ws_blk_999));

    const mask_host = try a.alloc(u8, max_vocab);
    defer a.free(mask_host);
    for (mask_host, 0..) |*p, idx| p.* = @intFromBool((idx % 3) == 0);
    const mask_full = mlx.mlx_array_new_data(mask_host.ptr, &[_]c_int{@intCast(max_vocab)}, 1, .bool_);
    defer _ = mlx.mlx_array_free(mask_full);
    try mlx.check(mlx.mlx_array_eval(mask_full));

    var ok = true;
    const vocabs = [_]usize{ 999, 131072 };
    const ms = [_]usize{ 2, 4, 8 };
    const nsgs = [_]c_int{ 2, 4 };
    const rpls = [_]c_int{ 1, 2 };
    const shards: c_int = 4;

    for (vocabs) |vocab| {
        var w_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w_s);
        try mlx.check(mlx.mlx_slice(&w_s, w_full, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ @intCast(vocab), @intCast(k) }, 2, &[_]c_int{ 1, 1 }, 2, s));
        var ws_row_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ws_row_s);
        try mlx.check(mlx.mlx_slice(&ws_row_s, ws_row_full, &[_]c_int{0}, 1, &[_]c_int{@intCast(vocab)}, 1, &[_]c_int{1}, 1, s));
        var mask_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mask_s);
        try mlx.check(mlx.mlx_slice(&mask_s, mask_full, &[_]c_int{0}, 1, &[_]c_int{@intCast(vocab)}, 1, &[_]c_int{1}, 1, s));
        const ws_blk_s = if (vocab == 999) ws_blk_999 else ws_blk_131k;
        try mlx.check(mlx.mlx_array_eval(w_s));
        try mlx.check(mlx.mlx_array_eval(ws_row_s));
        try mlx.check(mlx.mlx_array_eval(mask_s));

        for (ms) |m| {
            var x_s = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x_s);
            try mlx.check(mlx.mlx_slice(&x_s, x_full_bf, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ @intCast(m), @intCast(k) }, 2, &[_]c_int{ 1, 1 }, 2, s));
            const xr = try rotateHint8XWithDtype(x_s, .bfloat16, s);
            defer _ = mlx.mlx_array_free(xr);

            for ([_]bool{ false, true }) |is_row| {
                const ws_arr = if (is_row) ws_row_s else ws_blk_s;
                for (nsgs) |nsg| {
                    for (rpls) |rpl| {
                        // 1. Stage-1 bit-exact parity: (out_v, out_i, num_tgs)
                        const st_ref = try gemvHint8PreRotatedArgmaxStage1WithOpts(xr, w_s, ws_arr, .bfloat16, @intCast(vocab), 0.0, mask_s, 128, nsg, rpl, false, s);
                        defer _ = mlx.mlx_array_free(st_ref.out_v);
                        defer _ = mlx.mlx_array_free(st_ref.out_i);
                        const st_tg = try gemvHint8PreRotatedArgmaxStage1WithOpts(xr, w_s, ws_arr, .bfloat16, @intCast(vocab), 0.0, mask_s, 128, nsg, rpl, true, s);
                        defer _ = mlx.mlx_array_free(st_tg.out_v);
                        defer _ = mlx.mlx_array_free(st_tg.out_i);
                        try mlx.check(mlx.mlx_array_eval(st_ref.out_v));
                        try mlx.check(mlx.mlx_array_eval(st_ref.out_i));
                        try mlx.check(mlx.mlx_array_eval(st_tg.out_v));
                        try mlx.check(mlx.mlx_array_eval(st_tg.out_i));

                        if (st_ref.num_tgs != st_tg.num_tgs) {
                            std.debug.print("gpu-nax hint8_gemv xs_tg stage1 num_tgs mismatch m={d} vocab={d} row={} nsg={d} rpl={d}: {} vs {}\n", .{
                                m, vocab, is_row, nsg, rpl, st_ref.num_tgs, st_tg.num_tgs,
                            });
                            ok = false;
                        } else {
                            const n_el: usize = m * @as(usize, @intCast(st_ref.num_tgs));
                            const rv = mlx.mlx_array_data_float32(st_ref.out_v) orelse return error.NoHostData;
                            const tv = mlx.mlx_array_data_float32(st_tg.out_v) orelse return error.NoHostData;
                            const ri = mlx.mlx_array_data_int32(st_ref.out_i) orelse return error.NoHostData;
                            const ti = mlx.mlx_array_data_int32(st_tg.out_i) orelse return error.NoHostData;
                            for (0..n_el) |idx| {
                                const rv_bits: u32 = @bitCast(rv[idx]);
                                const tv_bits: u32 = @bitCast(tv[idx]);
                                if (rv_bits != tv_bits or ri[idx] != ti[idx]) {
                                    std.debug.print("gpu-nax hint8_gemv xs_tg stage1 mismatch m={d} vocab={d} row={} nsg={d} rpl={d} idx={d}: ref=({e:.6},{d}) tg=({e:.6},{d}) -> FAIL\n", .{
                                        m, vocab, is_row, nsg, rpl, idx, rv[idx], ri[idx], tv[idx], ti[idx],
                                    });
                                    ok = false;
                                    break;
                                }
                            }
                        }

                        // 2. Full 2-stage pmass bit-exact parity (pmass[0] and pmass[3])
                        const pm_ref = try gemvHint8PreRotatedArgmaxWithOptsTg(xr, w_s, ws_arr, .bfloat16, @intCast(vocab), 0.0, mask_s, shards, 128, nsg, rpl, false, s);
                        defer _ = mlx.mlx_array_free(pm_ref);
                        const pm_tg = try gemvHint8PreRotatedArgmaxWithOptsTg(xr, w_s, ws_arr, .bfloat16, @intCast(vocab), 0.0, mask_s, shards, 128, nsg, rpl, true, s);
                        defer _ = mlx.mlx_array_free(pm_tg);
                        try mlx.check(mlx.mlx_array_eval(pm_ref));
                        try mlx.check(mlx.mlx_array_eval(pm_tg));
                        const pr = mlx.mlx_array_data_float32(pm_ref) orelse return error.NoHostData;
                        const pt = mlx.mlx_array_data_float32(pm_tg) orelse return error.NoHostData;
                        const sh_u: usize = @intCast(shards);
                        for (0..m) |mi| {
                            for (0..sh_u) |si| {
                                const at = (mi * sh_u + si) * 4;
                                const pv0_r: u32 = @bitCast(pr[at + 0]);
                                const pv0_t: u32 = @bitCast(pt[at + 0]);
                                const pi3_r: i32 = @bitCast(pr[at + 3]);
                                const pi3_t: i32 = @bitCast(pt[at + 3]);
                                if (pv0_r != pv0_t or pi3_r != pi3_t) {
                                    std.debug.print("gpu-nax hint8_gemv xs_tg pmass mismatch m={d} vocab={d} row={} nsg={d} rpl={d} row={d} shard={d}: ref=({e:.6},{d}) tg=({e:.6},{d}) -> FAIL\n", .{
                                        m, vocab, is_row, nsg, rpl, mi, si, pr[at + 0], pi3_r, pt[at + 0], pi3_t,
                                    });
                                    ok = false;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Also verify unrotated wrappers gemvHint8BlockArgmaxStage1WithOpts + gemvHint8BlockArgmaxWithOptsTg and refusals.
    {
        var w_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w_s);
        try mlx.check(mlx.mlx_slice(&w_s, w_full, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 999, @intCast(k) }, 2, &[_]c_int{ 1, 1 }, 2, s));
        var ws_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ws_s);
        try mlx.check(mlx.mlx_slice(&ws_s, ws_row_full, &[_]c_int{0}, 1, &[_]c_int{999}, 1, &[_]c_int{1}, 1, s));
        var mask_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mask_s);
        try mlx.check(mlx.mlx_slice(&mask_s, mask_full, &[_]c_int{0}, 1, &[_]c_int{999}, 1, &[_]c_int{1}, 1, s));
        var x_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_s);
        try mlx.check(mlx.mlx_slice(&x_s, x_full_bf, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 4, @intCast(k) }, 2, &[_]c_int{ 1, 1 }, 2, s));

        ok = ok and (refusalBlockArgmaxStage1(x_s, w_s, ws_s, .bfloat16, 0) != null);
        ok = ok and (refusalBlockArgmaxStage1(x_s, w_s, ws_s, .bfloat16, 1000) != null);
        ok = ok and (refusalBlockArgmaxStage1(x_s, w_s, ws_s, .bfloat16, 999) == null);

        const st_ref = try gemvHint8BlockArgmaxStage1WithOpts(x_s, w_s, ws_s, .bfloat16, 999, 30.0, mask_s, 128, 4, 2, false, s);
        defer _ = mlx.mlx_array_free(st_ref.out_v);
        defer _ = mlx.mlx_array_free(st_ref.out_i);
        const st_tg = try gemvHint8BlockArgmaxStage1WithOpts(x_s, w_s, ws_s, .bfloat16, 999, 30.0, mask_s, 128, 4, 2, true, s);
        defer _ = mlx.mlx_array_free(st_tg.out_v);
        defer _ = mlx.mlx_array_free(st_tg.out_i);
        try mlx.check(mlx.mlx_array_eval(st_ref.out_v));
        try mlx.check(mlx.mlx_array_eval(st_ref.out_i));
        try mlx.check(mlx.mlx_array_eval(st_tg.out_v));
        try mlx.check(mlx.mlx_array_eval(st_tg.out_i));
        const rv = mlx.mlx_array_data_float32(st_ref.out_v) orelse return error.NoHostData;
        const tv = mlx.mlx_array_data_float32(st_tg.out_v) orelse return error.NoHostData;
        const ri = mlx.mlx_array_data_int32(st_ref.out_i) orelse return error.NoHostData;
        const ti = mlx.mlx_array_data_int32(st_tg.out_i) orelse return error.NoHostData;
        const n_el: usize = 4 * @as(usize, @intCast(st_ref.num_tgs));
        for (0..n_el) |idx| {
            if (@as(u32, @bitCast(rv[idx])) != @as(u32, @bitCast(tv[idx])) or ri[idx] != ti[idx]) ok = false;
        }

        const pm_ref = try gemvHint8BlockArgmaxWithOptsTg(x_s, w_s, ws_s, .bfloat16, 999, 30.0, mask_s, shards, 128, 4, 2, false, s);
        defer _ = mlx.mlx_array_free(pm_ref);
        const pm_tg = try gemvHint8BlockArgmaxWithOptsTg(x_s, w_s, ws_s, .bfloat16, 999, 30.0, mask_s, shards, 128, 4, 2, true, s);
        defer _ = mlx.mlx_array_free(pm_tg);
        try mlx.check(mlx.mlx_array_eval(pm_ref));
        try mlx.check(mlx.mlx_array_eval(pm_tg));
        const pr = mlx.mlx_array_data_float32(pm_ref) orelse return error.NoHostData;
        const pt = mlx.mlx_array_data_float32(pm_tg) orelse return error.NoHostData;
        for (0..4 * @as(usize, @intCast(shards))) |slot| {
            const at = slot * 4;
            const pi3_r: i32 = @bitCast(pr[at + 3]);
            const pi3_t: i32 = @bitCast(pt[at + 3]);
            if (@as(u32, @bitCast(pr[at + 0])) != @as(u32, @bitCast(pt[at + 0])) or pi3_r != pi3_t) ok = false;
        }
    }

    return ok;
}

fn checkRpl2Parity(s: mlx.mlx_stream) !bool {
    var ok = true;
    const ms = [_]usize{ 1, 4, 8, 12, 16 };
    const nsgs = [_]c_int{ 2, 4 };

    // 1. STEP 2 (single pre-rotated GEMV): M = 1, 4, 8, 12, 16; even & odd N; NSG = 2, 4; block & row; bf16 & f32.
    for (ms) |m| {
        for (nsgs) |nsg| {
            ok = (try checkRpl2SingleCase(m, 192, 2304, false, false, null, .bfloat16, nsg, 0xA100 + m + @as(u64, @intCast(nsg)), s)) and ok;
            ok = (try checkRpl2SingleCase(m, 199, 2304, false, true, null, .bfloat16, nsg, 0xA200 + m + @as(u64, @intCast(nsg)), s)) and ok;
            ok = (try checkRpl2SingleCase(m, 201, 2304, false, true, 256, .float16, nsg, 0xA300 + m + @as(u64, @intCast(nsg)), s)) and ok;
            ok = (try checkRpl2SingleCase(m, 33, 1152, true, false, null, .float32, nsg, 0xA400 + m + @as(u64, @intCast(nsg)), s)) and ok;
        }
    }
    ok = (try checkRpl2SingleCase(4, 1, 256, false, true, null, .bfloat16, 4, 0xA501, s)) and ok;
    ok = (try checkRpl2SingleCase(4, 1, 256, false, false, null, .float32, 2, 0xA502, s)) and ok;

    // 2. STEP 5 (Multi3 pre-rotated GEMV): M = 1, 4, 8, 12, 16; even & odd N and per-head splits; NSG = 2, 4.
    for (ms) |m| {
        for (nsgs) |nsg| {
            ok = (try checkRpl2Multi3Case(m, 192, 64, 128, 2304, false, false, null, .bfloat16, nsg, 0xB100 + m + @as(u64, @intCast(nsg)), s)) and ok;
            ok = (try checkRpl2Multi3Case(m, 201, 53, 131, 2304, false, true, null, .bfloat16, nsg, 0xB200 + m + @as(u64, @intCast(nsg)), s)) and ok;
            ok = (try checkRpl2Multi3Case(m, 199, 53, 130, 2304, false, true, 256, .float16, nsg, 0xB300 + m + @as(u64, @intCast(nsg)), s)) and ok;
            ok = (try checkRpl2Multi3Case(m, 129, 31, 77, 1152, true, false, null, .float32, nsg, 0xB400 + m + @as(u64, @intCast(nsg)), s)) and ok;
        }
    }
    ok = (try checkRpl2Multi3Case(8, 3, 1, 2, 256, false, true, null, .bfloat16, 2, 0xB501, s)) and ok;

    // 3. STEP 6 (Argmax pre-rotated GEMV): M = 1, 4, 8, 12, 16; even & odd vocab (== N_TOT and < N_TOT); NSG = 2, 4; softcap + mask.
    for (ms) |m| {
        for (nsgs) |nsg| {
            const cap: f32 = if ((m % 8) == 0) 30.0 else 0.0;
            const with_mask = (nsg == 2);
            ok = (try checkRpl2ArgmaxCase(m, 640, 640, 2304, false, false, null, .bfloat16, cap, 4, with_mask, nsg, 0xC100 + m + @as(u64, @intCast(nsg)), s)) and ok;
            ok = (try checkRpl2ArgmaxCase(m, 650, 641, 2304, false, true, null, .bfloat16, 30.0, 4, !with_mask, nsg, 0xC200 + m + @as(u64, @intCast(nsg)), s)) and ok;
            ok = (try checkRpl2ArgmaxCase(m, 199, 199, 1152, true, false, null, .float32, 0.0, 1, true, nsg, 0xC300 + m + @as(u64, @intCast(nsg)), s)) and ok;
        }
    }
    ok = (try checkRpl2ArgmaxCase(4, 1, 1, 256, false, true, null, .bfloat16, 30.0, 4, true, 4, 0xC401, s)) and ok;
    // Also verify unrotated wrapper gemvHint8BlockArgmaxWithOptsRpl matches gemvHint8BlockArgmax at M=8, odd vocab.
    {
        const a = std.heap.c_allocator;
        const m: usize = 8;
        const vocab: usize = 333;
        const k: usize = 2304;
        const f = bf64.Format.hint8Row(k).?;
        const x_vals = try a.alloc(f32, m * k);
        defer a.free(x_vals);
        const w_orig = try a.alloc(f32, vocab * k);
        defer a.free(w_orig);
        fillNormalBf16F32(x_vals, 0xC501, true);
        fillNormalBf16F32(w_orig, 0xC502, false);
        var wq = try bf64.quantize(a, f, .w, w_orig, vocab, k, true);
        defer wq.deinit(a);
        const x_f32_arr = mlx.mlx_array_new_data(x_vals.ptr, &[_]c_int{ @intCast(m), @intCast(k) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_f32_arr);
        var x_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_bf);
        try mlx.check(mlx.mlx_astype(&x_bf, x_f32_arr, .bfloat16, s));
        const w_arr = arrays.array(.i8, std.mem.sliceAsBytes(wq.q), vocab, k);
        defer _ = mlx.mlx_array_free(w_arr);
        const ws_arr = mlx.mlx_array_new_data(wq.s.ptr, &[_]c_int{@intCast(vocab)}, 1, .float32);
        defer _ = mlx.mlx_array_free(ws_arr);
        ok = ok and (refusalPreRotatedArgmax(x_bf, w_arr, ws_arr, .bfloat16, 0, 1) != null);
        ok = ok and (refusalPreRotatedArgmax(x_bf, w_arr, ws_arr, .bfloat16, @intCast(vocab + 1), 1) != null);
        ok = ok and (refusalPreRotatedArgmax(x_bf, w_arr, ws_arr, .bfloat16, @intCast(vocab), 4) == null);
        const pm1 = try gemvHint8BlockArgmax(x_bf, w_arr, ws_arr, .bfloat16, @intCast(vocab), 30.0, null, 1, null, s);
        defer _ = mlx.mlx_array_free(pm1);
        const pm2 = try gemvHint8BlockArgmaxWithOptsRpl(x_bf, w_arr, ws_arr, .bfloat16, @intCast(vocab), 30.0, null, 1, null, 4, 2, s);
        defer _ = mlx.mlx_array_free(pm2);
        try mlx.check(mlx.mlx_array_eval(pm1));
        try mlx.check(mlx.mlx_array_eval(pm2));
        const p1 = mlx.mlx_array_data_float32(pm1) orelse return error.NoHostData;
        const p2 = mlx.mlx_array_data_float32(pm2) orelse return error.NoHostData;
        for (0..m) |mi| {
            const at = mi * 4;
            const idx1: i32 = @bitCast(p1[at + 3]);
            const idx2: i32 = @bitCast(p2[at + 3]);
            if (p1[at + 0] != p2[at + 0] or idx1 != idx2) ok = false;
        }
    }
    ok = (try checkBlockArgmaxXsTgParity(s)) and ok;
    return ok;
}

fn runBlockArgmaxXsTgCorrectness() !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    mlx.mlx_set_error_handler(errHandler, null, null);
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const ok = try checkBlockArgmaxXsTgParity(s);
    std.debug.print("gpu-nax hint8_gemv block_argmax use_xs_tg exact parity (M=2/4/8, VOCAB=999/131072, IS_ROW=0/1, NSG=2/4, RPL=1/2, mask) -> {s}\n", .{
        if (ok) "ok" else "FAIL",
    });
    try std.testing.expect(ok);
}

test "gpu-nax: hint8_gemv block_argmax use_xs_tg exact parity" {
    try runBlockArgmaxXsTgCorrectness();
}

fn runRpl2Correctness() !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    mlx.mlx_set_error_handler(errHandler, null, null);
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const ok = try checkRpl2Parity(s);
    std.debug.print("gpu-nax hint8_gemv rpl2: single + multi3 + argmax (M=1/4/8/12/16, even/odd N, NSG=2/4, max_abs==0.0) -> {s}\n", .{
        if (ok) "ok" else "FAIL",
    });
    try std.testing.expect(ok);
}

test "gpu-nax: hint8_gemv rpl2 exact parity" {
    try runRpl2Correctness();
}

test "hint8_gemv resolveRowBBlk preserves Wave 43 default and supports trunk256 (-2)" {
    const f = bf64.Format.hint8(2304).?;
    // Default (null): Wave 43 bit-exact B_BLK=128 at M >= 4 across all N.
    try std.testing.expectEqual(@as(c_int, 256), resolveRowBBlk(f, 1, 2304, 2304, true, null));
    try std.testing.expectEqual(@as(c_int, 128), resolveRowBBlk(f, 8, 2304, 2304, true, null));
    try std.testing.expectEqual(@as(c_int, 128), resolveRowBBlk(f, 8, 8640, 2304, true, null));
    try std.testing.expectEqual(@as(c_int, 128), resolveRowBBlk(f, 8, 152064, 2304, true, null));
    // Opt-in trunk256 (-2): keep B_BLK=256 for N <= 16384, switch to 128 only for N > 16384.
    try std.testing.expectEqual(@as(c_int, 256), resolveRowBBlk(f, 8, 2304, 2304, true, -2));
    try std.testing.expectEqual(@as(c_int, 256), resolveRowBBlk(f, 8, 8640, 2304, true, -2));
    try std.testing.expectEqual(@as(c_int, 256), resolveRowBBlk(f, 8, 16384, 2304, true, -2));
    try std.testing.expectEqual(@as(c_int, 128), resolveRowBBlk(f, 8, 152064, 2304, true, -2));
    // Explicit overrides.
    try std.testing.expectEqual(@as(c_int, 256), resolveRowBBlk(f, 8, 152064, 2304, true, 256));
    try std.testing.expectEqual(@as(c_int, 128), resolveRowBBlk(f, 8, 2304, 2304, true, 128));
}

fn outKind(dt: mlx.mlx_dtype) bf64.Out {
    return switch (dt) {
        .bfloat16 => .bf16,
        .float16 => .f16,
        else => .f32,
    };
}

fn checkNarrowQuant(m_cnt: usize, k_cnt: usize, is_block: bool, as_f32: bool, seed: u64, s: mlx.mlx_stream) !bool {
    const alloc = std.heap.c_allocator;
    const x_vals = try alloc.alloc(f32, m_cnt * k_cnt);
    defer alloc.free(x_vals);
    fillNormalBf16F32(x_vals, seed, !as_f32);
    if (m_cnt >= 3) {
        x_vals[0 * k_cnt + 17] = if (as_f32) 1000.0 else host.bf16Value(host.bf16Bits(1000.0));
        @memset(x_vals[1 * k_cnt + 0 ..][0..256], 0);
        for (x_vals[2 * k_cnt ..][0..256]) |*vp| {
            vp.* = if (as_f32) vp.* * 3.0 else host.bf16Value(host.bf16Bits(vp.* * 3.0));
        }
    }

    var want = try bf64.quantizeActSmallMOracle(alloc, x_vals, m_cnt, k_cnt, is_block);
    defer want.deinit(alloc);

    const x32 = mlx.mlx_array_new_data(x_vals.ptr, &[_]c_int{ @intCast(m_cnt), @intCast(k_cnt) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x32);
    var x_in = x32;
    var x_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_bf);
    if (!as_f32) {
        try mlx.check(mlx.mlx_astype(&x_bf, x32, .bfloat16, s));
        x_in = x_bf;
    }

    var got = try quantizeActSmallM(x_in, is_block, s);
    defer got.deinit();
    try mlx.check(mlx.mlx_array_eval(got.q));
    try mlx.check(mlx.mlx_array_eval(got.s));

    var q32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q32);
    try mlx.check(mlx.mlx_astype(&q32, got.q, .int32, s));
    try mlx.check(mlx.mlx_array_eval(q32));

    const q_got = (mlx.mlx_array_data_int32(q32) orelse return error.NoHostData)[0 .. m_cnt * k_cnt];
    const s_got = (mlx.mlx_array_data_float32(got.s) orelse return error.NoHostData)[0..want.s.len];
    var bad: usize = 0;
    for (q_got, want.q) |qg, qw| bad += @intFromBool(qg != qw);
    for (s_got, want.s) |sg_v, sw_v| bad += @intFromBool(@as(u32, @bitCast(sg_v)) != @as(u32, @bitCast(sw_v)));
    if (bad > 0) {
        std.debug.print("gpu-nax quantizeActSmallM {d}x{d} block={} f32={}: {d} mismatches -> FAIL\n", .{ m_cnt, k_cnt, is_block, as_f32, bad });
    }
    return bad == 0;
}

fn checkNarrowGemmOpts(m_cnt: usize, n_cnt: usize, k_cnt: usize, is_block: bool, out_dt: mlx.mlx_dtype, bn: c_int, nsg: c_int, seed: u64, s: mlx.mlx_stream) !bool {
    const alloc = std.heap.c_allocator;
    const x_vals = try alloc.alloc(f32, m_cnt * k_cnt);
    defer alloc.free(x_vals);
    const w_vals = try alloc.alloc(f32, n_cnt * k_cnt);
    defer alloc.free(w_vals);
    fillNormalBf16F32(x_vals, seed, true);
    fillNormalBf16F32(w_vals, seed + 1, false);

    var xq_host = try bf64.quantizeActSmallMOracle(alloc, x_vals, m_cnt, k_cnt, is_block);
    defer xq_host.deinit(alloc);
    var wq_host = try bf64.quantizeActSmallMOracle(alloc, w_vals, n_cnt, k_cnt, is_block);
    defer wq_host.deinit(alloc);

    const x_f32 = mlx.mlx_array_new_data(x_vals.ptr, &[_]c_int{ @intCast(m_cnt), @intCast(k_cnt) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_f32);
    var x_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_bf);
    try mlx.check(mlx.mlx_astype(&x_bf, x_f32, .bfloat16, s));

    var q_act = try quantizeActSmallM(x_bf, is_block, s);
    defer q_act.deinit();

    const w_arr = arrays.array(.i8, std.mem.sliceAsBytes(wq_host.q), n_cnt, k_cnt);
    defer _ = mlx.mlx_array_free(w_arr);
    const nb_cnt = k_cnt / 256;
    const ws_row_sh = [_]c_int{@intCast(n_cnt)};
    const ws_blk_sh = [_]c_int{ @intCast(n_cnt), @intCast(nb_cnt) };
    const ws_arr = if (is_block)
        mlx.mlx_array_new_data(wq_host.s.ptr, &ws_blk_sh, 2, .float32)
    else
        mlx.mlx_array_new_data(wq_host.s.ptr, &ws_row_sh, 1, .float32);
    defer _ = mlx.mlx_array_free(ws_arr);

    const y = try gemmI8NarrowWithOpts(q_act.q, q_act.s, w_arr, ws_arr, out_dt, bn, nsg, s);
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_array_eval(y));

    const out_kind = outKind(out_dt);
    const V = 8;
    var bit_bad: usize = 0;
    var err_sq: f64 = 0;
    var ref_sq: f64 = 0;
    for (0..m_cnt) |row_i| {
        const xr = x_vals[row_i * k_cnt ..][0..k_cnt];
        for (0..n_cnt) |col_i| {
            const want_val = bf64.roundOut(out_kind, bf64.foldNarrowRowMajor(&xq_host, row_i, &wq_host, col_i, is_block, @intCast(nsg)));
            const got_val = arrays.outAt(y, out_dt, row_i * n_cnt + col_i);
            if (got_val != want_val) bit_bad += 1;

            const wr = w_vals[col_i * k_cnt ..][0..k_cnt];
            var bacc: @Vector(V, f64) = @splat(0);
            var k_i: usize = 0;
            while (k_i + V <= k_cnt) : (k_i += V) {
                const xv_vec: @Vector(V, f64) = @floatCast(@as(@Vector(V, f32), xr[k_i..][0..V].*));
                const wv_vec: @Vector(V, f64) = @floatCast(@as(@Vector(V, f32), wr[k_i..][0..V].*));
                bacc += xv_vec * wv_vec;
            }
            var f64_dot = @reduce(.Add, bacc);
            while (k_i < k_cnt) : (k_i += 1) f64_dot += @as(f64, xr[k_i]) * @as(f64, wr[k_i]);
            const diff = got_val - f64_dot;
            err_sq += diff * diff;
            ref_sq += f64_dot * f64_dot;
        }
    }
    const rel_l2 = if (ref_sq > 0) @sqrt(err_sq / ref_sq) else @sqrt(err_sq);
    const pass = bit_bad == 0 and rel_l2 < 0.03;
    if (!pass) {
        std.debug.print("gpu-nax gemmI8Narrow {d}x{d}x{d} bn={d} nsg={d} block={} out={}: bit_bad={d} rel_l2={e:.3} -> FAIL\n", .{
            m_cnt, n_cnt, k_cnt, bn, nsg, is_block, @intFromEnum(out_dt), bit_bad, rel_l2,
        });
    }
    return pass;
}

fn checkNarrowGemm(m_cnt: usize, n_cnt: usize, k_cnt: usize, is_block: bool, out_dt: mlx.mlx_dtype, seed: u64, s: mlx.mlx_stream) !bool {
    return checkNarrowGemmOpts(m_cnt, n_cnt, k_cnt, is_block, out_dt, 64, narrow_nsg, seed, s);
}

fn checkNarrowPlantsAndRefusals(s: mlx.mlx_stream) !bool {
    const alloc = std.heap.c_allocator;
    var ok = true;

    // Planted corruptions on M=7, N=64, K=2304 (B256F)
    {
        const m_cnt: usize = 7;
        const n_cnt: usize = 64;
        const k_cnt: usize = 2304;
        const nb_cnt = k_cnt / 256;
        const x_vals = try alloc.alloc(f32, m_cnt * k_cnt);
        defer alloc.free(x_vals);
        const w_vals = try alloc.alloc(f32, n_cnt * k_cnt);
        defer alloc.free(w_vals);
        fillNormalBf16F32(x_vals, 0xF100, true);
        fillNormalBf16F32(w_vals, 0xF200, false);

        var xq_h = try bf64.quantizeActSmallMOracle(alloc, x_vals, m_cnt, k_cnt, true);
        defer xq_h.deinit(alloc);
        var wq_h = try bf64.quantizeActSmallMOracle(alloc, w_vals, n_cnt, k_cnt, true);
        defer wq_h.deinit(alloc);

        const xq_arr = arrays.array(.i8, std.mem.sliceAsBytes(xq_h.q), m_cnt, k_cnt);
        defer _ = mlx.mlx_array_free(xq_arr);
        const xs_arr = mlx.mlx_array_new_data(xq_h.s.ptr, &[_]c_int{ @intCast(m_cnt), @intCast(nb_cnt) }, 2, .float32);
        defer _ = mlx.mlx_array_free(xs_arr);
        const wq_arr = arrays.array(.i8, std.mem.sliceAsBytes(wq_h.q), n_cnt, k_cnt);
        defer _ = mlx.mlx_array_free(wq_arr);
        const ws_arr = mlx.mlx_array_new_data(wq_h.s.ptr, &[_]c_int{ @intCast(n_cnt), @intCast(nb_cnt) }, 2, .float32);
        defer _ = mlx.mlx_array_free(ws_arr);

        // Plant 1: shift xq rows by 1
        const xq_shift = try alloc.alloc(i8, xq_h.q.len);
        defer alloc.free(xq_shift);
        @memcpy(xq_shift[0 .. (m_cnt - 1) * k_cnt], xq_h.q[k_cnt..]);
        @memcpy(xq_shift[(m_cnt - 1) * k_cnt ..], xq_h.q[0..k_cnt]);
        const xqs_arr = arrays.array(.i8, std.mem.sliceAsBytes(xq_shift), m_cnt, k_cnt);
        defer _ = mlx.mlx_array_free(xqs_arr);
        const y_p1 = try gemmI8Narrow(xqs_arr, xs_arr, wq_arr, ws_arr, .float32, s);
        defer _ = mlx.mlx_array_free(y_p1);
        try mlx.check(mlx.mlx_array_eval(y_p1));

        var err_p1: usize = 0;
        for (0..m_cnt) |row_i| {
            for (0..n_cnt) |col_i| {
                const want_v = bf64.foldNarrowRowMajor(&xq_h, row_i, &wq_h, col_i, true, @intCast(narrow_nsg));
                if (arrays.outAt(y_p1, .float32, row_i * n_cnt + col_i) != want_v) err_p1 += 1;
            }
        }
        ok = ok and (err_p1 * 2 > m_cnt * n_cnt);

        // Plant 2: shift ws blocks by 1
        const ws_shift = try alloc.alloc(f32, wq_h.s.len);
        defer alloc.free(ws_shift);
        for (0..n_cnt) |col_i| {
            for (0..nb_cnt) |blk_i| {
                ws_shift[col_i * nb_cnt + blk_i] = wq_h.s[col_i * nb_cnt + (blk_i + 1) % nb_cnt];
            }
        }
        const wss_arr = mlx.mlx_array_new_data(ws_shift.ptr, &[_]c_int{ @intCast(n_cnt), @intCast(nb_cnt) }, 2, .float32);
        defer _ = mlx.mlx_array_free(wss_arr);
        const y_p2 = try gemmI8Narrow(xq_arr, xs_arr, wq_arr, wss_arr, .float32, s);
        defer _ = mlx.mlx_array_free(y_p2);
        try mlx.check(mlx.mlx_array_eval(y_p2));

        var err_p2: usize = 0;
        for (0..m_cnt) |row_i| {
            for (0..n_cnt) |col_i| {
                const want_v = bf64.foldNarrowRowMajor(&xq_h, row_i, &wq_h, col_i, true, @intCast(narrow_nsg));
                if (arrays.outAt(y_p2, .float32, row_i * n_cnt + col_i) != want_v) err_p2 += 1;
            }
        }
        ok = ok and (err_p2 * 2 > m_cnt * n_cnt);
    }

    // Refusals by name
    {
        const zf = try alloc.alloc(f32, 33 * 256);
        defer alloc.free(zf);
        @memset(zf, 0);
        const zi = try alloc.alloc(u8, 65 * 256);
        defer alloc.free(zi);
        @memset(zi, 0);

        const x_ok = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 8, 256 }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_ok);
        const x_m33 = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 33, 256 }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_m33);
        const x_k128 = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 8, 128 }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_k128);

        const xq_ok = arrays.array(.i8, zi[0 .. 8 * 256], 8, 256);
        defer _ = mlx.mlx_array_free(xq_ok);
        const xq_m33 = arrays.array(.i8, zi[0 .. 33 * 256], 33, 256);
        defer _ = mlx.mlx_array_free(xq_m33);
        const wq_ok = arrays.array(.i8, zi[0 .. 64 * 256], 64, 256);
        defer _ = mlx.mlx_array_free(wq_ok);
        const wq_n65 = arrays.array(.i8, zi[0 .. 65 * 256], 65, 256);
        defer _ = mlx.mlx_array_free(wq_n65);
        const wq_n32 = arrays.array(.i8, zi[0 .. 32 * 256], 32, 256);
        defer _ = mlx.mlx_array_free(wq_n32);

        const xs_rf = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{8}, 1, .float32);
        defer _ = mlx.mlx_array_free(xs_rf);
        const ws_rf = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{64}, 1, .float32);
        defer _ = mlx.mlx_array_free(ws_rf);
        const ws_rf32 = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{32}, 1, .float32);
        defer _ = mlx.mlx_array_free(ws_rf32);
        const xs_blk = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 8, 1 }, 2, .float32);
        defer _ = mlx.mlx_array_free(xs_blk);
        const ws_blk = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 64, 1 }, 2, .float32);
        defer _ = mlx.mlx_array_free(ws_blk);

        ok = ok and (refusalQuantActSmallM(x_m33) != null);
        ok = ok and (refusalQuantActSmallM(x_k128) != null);
        ok = ok and (refusalQuantActSmallM(xq_ok) != null);
        ok = ok and (refusalQuantActSmallM(x_ok) == null);

        ok = ok and (refusalGemmI8Narrow(xq_m33, xs_rf, wq_ok, ws_rf, .bfloat16) != null);
        ok = ok and (refusalGemmI8Narrow(xq_ok, xs_rf, wq_n65, ws_rf, .bfloat16) != null);
        ok = ok and (refusalGemmI8Narrow(xq_ok, xs_rf, wq_ok, ws_blk, .bfloat16) != null);
        ok = ok and (refusalGemmI8Narrow(xq_ok, xs_rf, wq_ok, ws_rf, .int32) != null);
        ok = ok and (refusalGemmI8Narrow(xq_ok, xs_rf, wq_ok, ws_rf, .bfloat16) == null);
        ok = ok and (refusalGemmI8Narrow(xq_ok, xs_blk, wq_ok, ws_blk, .float16) == null);

        ok = ok and (refusalGemmI8NarrowWithOpts(xq_ok, xs_rf, wq_ok, ws_rf, .bfloat16, 48, 4) != null);
        ok = ok and (refusalGemmI8NarrowWithOpts(xq_ok, xs_rf, wq_ok, ws_rf, .bfloat16, 32, 3) != null);
        ok = ok and (refusalGemmI8NarrowWithOpts(xq_ok, xs_rf, wq_n32, ws_rf32, .bfloat16, 64, 4) != null);
        ok = ok and (refusalGemmI8NarrowWithOpts(xq_ok, xs_rf, wq_n32, ws_rf32, .bfloat16, 32, 4) == null);
        ok = ok and (refusalGemmI8NarrowWithOpts(xq_ok, xs_rf, wq_n32, ws_rf32, .bfloat16, 32, 2) == null);
    }

    return ok;
}

fn runNarrowCorrectness() !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    mlx.mlx_set_error_handler(errHandler, null, null);
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var ok = true;
    for ([_]usize{ 1, 7, 16, 17, 32 }) |m_cnt| {
        for ([_]usize{ 256, 2304, 3072 }) |k_cnt| {
            for ([_]bool{ false, true }) |is_block| {
                for ([_]bool{ false, true }) |as_f32| {
                    ok = (try checkNarrowQuant(m_cnt, k_cnt, is_block, as_f32, 0x9000 + m_cnt * 32 + k_cnt, s)) and ok;
                }
            }
        }
    }

    for ([_]usize{ 1, 7, 16, 17, 32 }) |m_cnt| {
        for ([_]usize{ 64, 1024 }) |n_cnt| {
            for ([_]usize{ 256, 2304, 3072 }) |k_cnt| {
                for ([_]bool{ false, true }) |is_block| {
                    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |out_dt| {
                        ok = (try checkNarrowGemm(m_cnt, n_cnt, k_cnt, is_block, out_dt, 0xA000 + m_cnt * 64 + n_cnt + k_cnt + @intFromBool(is_block), s)) and ok;
                    }
                }
            }
        }
    }
    ok = (try checkNarrowGemm(8, 2304, 3072, false, .bfloat16, 0xB000, s)) and ok;
    ok = (try checkNarrowGemm(8, 2304, 3072, true, .float32, 0xB001, s)) and ok;
    ok = (try checkNarrowGemm(7, 2304, 2304, true, .float16, 0xB002, s)) and ok;
    ok = (try checkNarrowGemm(17, 1024, 3072, false, .float16, 0xB003, s)) and ok;
    ok = (try checkNarrowGemm(32, 2304, 2304, true, .bfloat16, 0xB004, s)) and ok;

    // Test BN=32 (NSG=2/4) and BN=64 (NSG=2) parameterizations bit-for-bit against oracle.
    for ([_]struct { bn: c_int, nsg: c_int }{
        .{ .bn = 32, .nsg = 4 },
        .{ .bn = 32, .nsg = 2 },
        .{ .bn = 64, .nsg = 2 },
    }) |cfg| {
        const n_list = if (cfg.bn == 32) [_]usize{ 32, 64, 2304 } else [_]usize{ 64, 128, 2304 };
        for ([_]usize{ 1, 7, 8, 16, 17 }) |m_cnt| {
            for (n_list) |n_cnt| {
                for ([_]usize{ 256, 2048, 2304 }) |k_cnt| {
                    if (k_cnt == 256 and cfg.nsg == 4 and (m_cnt == 7 or m_cnt == 17)) continue; // keep matrix compact
                    for ([_]bool{ false, true }) |is_block| {
                        for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |out_dt| {
                            ok = (try checkNarrowGemmOpts(m_cnt, n_cnt, k_cnt, is_block, out_dt, cfg.bn, cfg.nsg, 0xC000 + m_cnt * 64 + n_cnt + k_cnt + @as(usize, @intCast(cfg.bn)) + @as(usize, @intCast(cfg.nsg)) + @intFromBool(is_block), s)) and ok;
                        }
                    }
                }
            }
        }
    }
    ok = (try checkNarrowPlantsAndRefusals(s)) and ok;

    std.debug.print("gpu-nax hint8_nax_narrow: quantizeActSmallM + gemmI8Narrow (M=1..32, RF/B256F, plants/refusals) -> {s}\n", .{
        if (ok) "ok" else "FAIL",
    });
    try std.testing.expect(ok);
}

fn checkRotateHint8Case(m_cnt: usize, k_cnt: usize, h_blk: usize, x_f32: bool, out_dt: mlx.mlx_dtype, seed: u64, s: mlx.mlx_stream) !bool {
    const a = std.heap.c_allocator;
    const x_vals = try a.alloc(f32, m_cnt * k_cnt);
    defer a.free(x_vals);
    fillNormalBf16F32(x_vals, seed, !x_f32);

    const x_f32_arr = mlx.mlx_array_new_data(x_vals.ptr, &[_]c_int{ @intCast(m_cnt), @intCast(k_cnt) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_f32_arr);
    var x_arr = x_f32_arr;
    var x_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_bf16);
    if (!x_f32) {
        try mlx.check(mlx.mlx_astype(&x_bf16, x_f32_arr, .bfloat16, s));
        x_arr = x_bf16;
    }

    const y = try rotateHint8(x_arr, @intCast(h_blk), out_dt, s);
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_array_eval(y));

    const ref_row = try a.alloc(f32, k_cnt);
    defer a.free(ref_row);
    var err_sq: f64 = 0;
    var ref_sq: f64 = 0;
    const tol: f64 = if (out_dt == .bfloat16) 1e-2 else 1e-5;
    for (0..m_cnt) |mi| {
        @memcpy(ref_row, x_vals[mi * k_cnt ..][0..k_cnt]);
        bf64.rotateRow(ref_row, @intCast(h_blk));
        for (0..k_cnt) |ki| {
            const want = arrays.roundTo(out_dt, ref_row[ki]);
            const got = arrays.outAt(y, out_dt, mi * k_cnt + ki);
            const diff = got - want;
            err_sq += diff * diff;
            ref_sq += want * want;
        }
    }
    const rel_l2 = if (ref_sq > 0) @sqrt(err_sq / ref_sq) else @sqrt(err_sq);
    if (rel_l2 > tol) {
        std.debug.print("gpu-nax rotateHint8 {d}x{d} H={d} in_f32={} out={d}: rel_l2={e:.3} -> FAIL\n", .{
            m_cnt, k_cnt, h_blk, x_f32, @intFromEnum(out_dt), rel_l2,
        });
        return false;
    }
    return true;
}

fn runRotateHint8Correctness() !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    mlx.mlx_set_error_handler(errHandler, null, null);
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var ok = true;
    for ([_]usize{ 1, 8, 64 }) |m_cnt| {
        for ([_]struct { k: usize, h: usize }{
            .{ .k = 1152, .h = 64 },
            .{ .k = 2304, .h = 256 },
        }) |kh| {
            for ([_]bool{ false, true }) |x_f32| {
                for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |out_dt| {
                    ok = (try checkRotateHint8Case(m_cnt, kh.k, kh.h, x_f32, out_dt, 0x7000 + m_cnt * 13 + kh.k, s)) and ok;
                }
            }
        }
    }

    // Refusal checks on M, h_blk, K alignment, dtype.
    var z: [256]f32 = @splat(0);
    const x_bad_k = mlx.mlx_array_new_data(&z, &[_]c_int{ 1, 100 }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_bad_k);
    const x_ok = mlx.mlx_array_new_data(&z, &[_]c_int{ 1, 256 }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_ok);
    ok = ok and (refusalRotateHint8(x_bad_k, 64) != null);
    ok = ok and (refusalRotateHint8(x_ok, 32) != null);
    ok = ok and (refusalRotateHint8(x_ok, 64) == null);
    ok = ok and (refusalRotateHint8(x_ok, 256) == null);

    std.debug.print("gpu-nax rotateHint8: M=1/8/64 K=1152/2304 H=64/256 bf16+f32 -> {s}\n", .{if (ok) "ok" else "FAIL"});
    try std.testing.expect(ok);
}

const W8a16Kind = enum { nax, hw };

fn w8a16RefusalSingle(kind: W8a16Kind, x_rot: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype) ?[]const u8 {
    return switch (kind) {
        .nax => refusalW8a16NaxPreRotated(x_rot, wq, ws, out),
        .hw => refusalW8a16HwPreRotated(x_rot, wq, ws, out),
    };
}

fn w8a16RefusalMulti3(kind: W8a16Kind, x0: mlx.mlx_array, x1: mlx.mlx_array, x2: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, n_split0: c_int, n_split1: c_int, out: mlx.mlx_dtype) ?[]const u8 {
    return switch (kind) {
        .nax => refusalW8a16NaxPreRotatedMulti3(x0, x1, x2, wq, ws, n_split0, n_split1, out),
        .hw => refusalW8a16HwPreRotatedMulti3(x0, x1, x2, wq, ws, n_split0, n_split1, out),
    };
}

fn w8a16RunSingle(kind: W8a16Kind, x_rot: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, bn: c_int, ks: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    return switch (kind) {
        .nax => gemvHint8W8a16NaxPreRotated(x_rot, wq, ws, out, bn, ks, s),
        .hw => gemvHint8W8a16HwPreRotated(x_rot, wq, ws, out, bn, ks, s),
    };
}

fn w8a16RunMulti3(kind: W8a16Kind, x0: mlx.mlx_array, x1: mlx.mlx_array, x2: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, n_split0: c_int, n_split1: c_int, out: mlx.mlx_dtype, bn: c_int, ks: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    return switch (kind) {
        .nax => gemvHint8W8a16NaxPreRotatedMulti3(x0, x1, x2, wq, ws, n_split0, n_split1, out, bn, ks, s),
        .hw => gemvHint8W8a16HwPreRotatedMulti3(x0, x1, x2, wq, ws, n_split0, n_split1, out, bn, ks, s),
    };
}

fn checkW8a16Refusals(kind: W8a16Kind, s: mlx.mlx_stream) !bool {
    const a = std.heap.c_allocator;
    const zf = try a.alloc(f32, 17 * 192);
    defer a.free(zf);
    @memset(zf, 0);
    const zi = try a.alloc(u8, 128 * 192);
    defer a.free(zi);
    @memset(zi, 0);

    const x_f32 = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 4, 128 }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_f32);
    var x_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_bf16);
    try mlx.check(mlx.mlx_astype(&x_bf16, x_f32, .bfloat16, s));

    const x_m17_f32 = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 17, 128 }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_m17_f32);
    var x_m17 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_m17);
    try mlx.check(mlx.mlx_astype(&x_m17, x_m17_f32, .bfloat16, s));

    const x_k100_f32 = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 4, 100 }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_k100_f32);
    var x_k100 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_k100);
    try mlx.check(mlx.mlx_astype(&x_k100, x_k100_f32, .bfloat16, s));

    const x_m2_f32 = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 2, 128 }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_m2_f32);
    var x_m2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_m2);
    try mlx.check(mlx.mlx_astype(&x_m2, x_m2_f32, .bfloat16, s));

    const w_ok = arrays.array(.i8, zi[0 .. 128 * 128], 128, 128);
    defer _ = mlx.mlx_array_free(w_ok);
    const w_k100 = arrays.array(.i8, zi[0 .. 128 * 100], 128, 100);
    defer _ = mlx.mlx_array_free(w_k100);
    const w_f32 = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 128, 128 }, 2, .float32);
    defer _ = mlx.mlx_array_free(w_f32);

    const ws_ok = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{128}, 1, .float32);
    defer _ = mlx.mlx_array_free(ws_ok);
    const ws_2d = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 1, 128 }, 2, .float32);
    defer _ = mlx.mlx_array_free(ws_2d);
    const ws_bad_len = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{64}, 1, .float32);
    defer _ = mlx.mlx_array_free(ws_bad_len);
    var ws_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ws_bf16);
    try mlx.check(mlx.mlx_astype(&ws_bf16, ws_ok, .bfloat16, s));

    var ok = true;
    // Single refusals.
    ok = ok and (w8a16RefusalSingle(kind, x_f32, w_ok, ws_ok, .bfloat16) != null);
    ok = ok and (w8a16RefusalSingle(kind, x_m17, w_ok, ws_ok, .bfloat16) != null);
    ok = ok and (w8a16RefusalSingle(kind, x_k100, w_k100, ws_ok, .bfloat16) != null);
    ok = ok and (w8a16RefusalSingle(kind, x_bf16, w_f32, ws_ok, .bfloat16) != null);
    ok = ok and (w8a16RefusalSingle(kind, x_bf16, w_ok, ws_2d, .bfloat16) != null);
    ok = ok and (w8a16RefusalSingle(kind, x_bf16, w_ok, ws_bad_len, .bfloat16) != null);
    ok = ok and (w8a16RefusalSingle(kind, x_bf16, w_ok, ws_bf16, .bfloat16) != null);
    ok = ok and (w8a16RefusalSingle(kind, x_bf16, w_ok, ws_ok, .int32) != null);
    ok = ok and (w8a16RefusalSingle(kind, x_bf16, w_ok, ws_ok, .bfloat16) == null);
    ok = ok and (w8a16RefusalSingle(kind, x_bf16, w_ok, ws_ok, .float16) == null);
    ok = ok and (w8a16RefusalSingle(kind, x_bf16, w_ok, ws_ok, .float32) == null);

    // Multi3 refusals.
    ok = ok and (w8a16RefusalMulti3(kind, x_f32, x_bf16, x_bf16, w_ok, ws_ok, 32, 64, .bfloat16) != null);
    ok = ok and (w8a16RefusalMulti3(kind, x_bf16, x_f32, x_bf16, w_ok, ws_ok, 32, 64, .bfloat16) != null);
    ok = ok and (w8a16RefusalMulti3(kind, x_bf16, x_bf16, x_f32, w_ok, ws_ok, 32, 64, .bfloat16) != null);
    ok = ok and (w8a16RefusalMulti3(kind, x_bf16, x_m2, x_bf16, w_ok, ws_ok, 32, 64, .bfloat16) != null);
    ok = ok and (w8a16RefusalMulti3(kind, x_bf16, x_bf16, x_m2, w_ok, ws_ok, 32, 64, .bfloat16) != null);
    ok = ok and (w8a16RefusalMulti3(kind, x_bf16, x_bf16, x_bf16, w_ok, ws_ok, 0, 64, .bfloat16) != null);
    ok = ok and (w8a16RefusalMulti3(kind, x_bf16, x_bf16, x_bf16, w_ok, ws_ok, 16, 64, .bfloat16) != null);
    ok = ok and (w8a16RefusalMulti3(kind, x_bf16, x_bf16, x_bf16, w_ok, ws_ok, 32, 80, .bfloat16) != null);
    ok = ok and (w8a16RefusalMulti3(kind, x_bf16, x_bf16, x_bf16, w_ok, ws_ok, 64, 32, .bfloat16) != null);
    ok = ok and (w8a16RefusalMulti3(kind, x_bf16, x_bf16, x_bf16, w_ok, ws_ok, 64, 160, .bfloat16) != null);
    ok = ok and (w8a16RefusalMulti3(kind, x_bf16, x_bf16, x_bf16, w_ok, ws_ok, 32, 96, .bfloat16) == null);
    ok = ok and (w8a16RefusalMulti3(kind, x_bf16, x_bf16, x_bf16, w_ok, ws_ok, 64, 64, .bfloat16) == null);
    ok = ok and (w8a16RefusalMulti3(kind, x_bf16, x_bf16, x_bf16, w_ok, ws_ok, 64, 128, .float32) == null);

    // Invalid (bn, ks) config rejected.
    if (w8a16RunSingle(kind, x_bf16, w_ok, ws_ok, .bfloat16, 64, 4, s)) |y_bad| {
        _ = mlx.mlx_array_free(y_bad);
        ok = false;
    } else |err| {
        ok = ok and (err == error.TurboNaxBadShape);
    }
    if (w8a16RunMulti3(kind, x_bf16, x_bf16, x_bf16, w_ok, ws_ok, 32, 96, .bfloat16, 32, 2, s)) |y_bad| {
        _ = mlx.mlx_array_free(y_bad);
        ok = false;
    } else |err| {
        ok = ok and (err == error.TurboNaxBadShape);
    }
    return ok;
}

fn checkW8a16SingleCase(
    kind: W8a16Kind,
    m_cnt: usize,
    n_cnt: usize,
    k_cnt: usize,
    out_dt: mlx.mlx_dtype,
    bn: c_int,
    ks: c_int,
    seed: u64,
    s: mlx.mlx_stream,
) !bool {
    const a = std.heap.c_allocator;
    const f = bf64.Format.hint8Row(k_cnt) orelse return error.InvalidHint8K;
    const x_vals = try a.alloc(f32, m_cnt * k_cnt);
    defer a.free(x_vals);
    const w_orig = try a.alloc(f32, n_cnt * k_cnt);
    defer a.free(w_orig);
    fillNormalBf16F32(x_vals, seed, true);
    fillNormalBf16F32(w_orig, seed + 1, false);

    var wq = try bf64.quantize(a, f, .w, w_orig, n_cnt, k_cnt, true);
    defer wq.deinit(a);
    var rv = try computeF64Ref(a, f, x_vals, m_cnt, &wq);
    defer rv.deinit(a);

    const x_f32 = mlx.mlx_array_new_data(x_vals.ptr, &[_]c_int{ @intCast(m_cnt), @intCast(k_cnt) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_f32);
    var x_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_bf16);
    try mlx.check(mlx.mlx_astype(&x_bf16, x_f32, .bfloat16, s));

    const x_rot = try rotateHint8(x_bf16, @intCast(f.h), .bfloat16, s);
    defer _ = mlx.mlx_array_free(x_rot);
    const w_arr = arrays.array(.i8, std.mem.sliceAsBytes(wq.q), n_cnt, k_cnt);
    defer _ = mlx.mlx_array_free(w_arr);
    const ws_arr = mlx.mlx_array_new_data(wq.s.ptr, &[_]c_int{@intCast(n_cnt)}, 1, .float32);
    defer _ = mlx.mlx_array_free(ws_arr);

    const y_nax = try w8a16RunSingle(kind, x_rot, w_arr, ws_arr, out_dt, bn, ks, s);
    defer _ = mlx.mlx_array_free(y_nax);
    try mlx.check(mlx.mlx_array_eval(y_nax));

    const y_ref = try gemvHint8PreRotated(x_rot, w_arr, ws_arr, out_dt, s);
    defer _ = mlx.mlx_array_free(y_ref);
    try mlx.check(mlx.mlx_array_eval(y_ref));

    const met = evalMetrics(y_nax, out_dt, &rv, k_cnt);
    const y_nax_v = try a.alloc(f64, rv.ref.len);
    defer a.free(y_nax_v);
    const y_ref_v = try a.alloc(f64, rv.ref.len);
    defer a.free(y_ref_v);
    for (0..rv.ref.len) |idx| {
        y_nax_v[idx] = arrays.outAt(y_nax, out_dt, idx);
        y_ref_v[idx] = arrays.outAt(y_ref, out_dt, idx);
    }
    const agree_l2 = relL2(y_nax_v, y_ref_v);
    const agree_lim: f64 = if (out_dt == .float32) 1e-4 else 5e-3;
    const pass = met.rel_l2 <= 5e-3 and agree_l2 <= agree_lim;
    if (!pass) {
        std.debug.print("gpu-nax w8a16_{s} {d}x{d}x{d} bn={d} ks={d} out={d}: rel_l2={e:.3} agree_l2={e:.3} -> FAIL\n", .{
            @tagName(kind), m_cnt, n_cnt, k_cnt, bn, ks, @intFromEnum(out_dt), met.rel_l2, agree_l2,
        });
    }
    return pass;
}

fn checkW8a16Multi3Case(
    kind: W8a16Kind,
    m_cnt: usize,
    n_cnt: usize,
    k_cnt: usize,
    n_split0: usize,
    n_split1: usize,
    out_dt: mlx.mlx_dtype,
    bn: c_int,
    ks: c_int,
    seed: u64,
    s: mlx.mlx_stream,
) !bool {
    const a = std.heap.c_allocator;
    const f = bf64.Format.hint8Row(k_cnt) orelse return error.InvalidHint8K;
    var x_vals: [3][]f32 = undefined;
    for (0..3) |xi| {
        x_vals[xi] = try a.alloc(f32, m_cnt * k_cnt);
        fillNormalBf16F32(x_vals[xi], seed + xi * 17, true);
    }
    defer {
        for (0..3) |xi| a.free(x_vals[xi]);
    }

    const w_orig = try a.alloc(f32, n_cnt * k_cnt);
    defer a.free(w_orig);
    fillNormalBf16F32(w_orig, seed + 99, false);

    var wq = try bf64.quantize(a, f, .w, w_orig, n_cnt, k_cnt, true);
    defer wq.deinit(a);

    var x_rot: [3]mlx.mlx_array = undefined;
    for (0..3) |xi| {
        const xf = mlx.mlx_array_new_data(x_vals[xi].ptr, &[_]c_int{ @intCast(m_cnt), @intCast(k_cnt) }, 2, .float32);
        defer _ = mlx.mlx_array_free(xf);
        var xb = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xb);
        try mlx.check(mlx.mlx_astype(&xb, xf, .bfloat16, s));
        x_rot[xi] = try rotateHint8(xb, @intCast(f.h), .bfloat16, s);
    }
    defer {
        for (0..3) |xi| _ = mlx.mlx_array_free(x_rot[xi]);
    }

    const w_arr = arrays.array(.i8, std.mem.sliceAsBytes(wq.q), n_cnt, k_cnt);
    defer _ = mlx.mlx_array_free(w_arr);
    const ws_arr = mlx.mlx_array_new_data(wq.s.ptr, &[_]c_int{@intCast(n_cnt)}, 1, .float32);
    defer _ = mlx.mlx_array_free(ws_arr);

    const y_m3 = try w8a16RunMulti3(
        kind,
        x_rot[0],
        x_rot[1],
        x_rot[2],
        w_arr,
        ws_arr,
        @intCast(n_split0),
        @intCast(n_split1),
        out_dt,
        bn,
        ks,
        s,
    );
    defer _ = mlx.mlx_array_free(y_m3);
    try mlx.check(mlx.mlx_array_eval(y_m3));

    var y_singles: [3]mlx.mlx_array = undefined;
    for (0..3) |xi| {
        y_singles[xi] = try w8a16RunSingle(kind, x_rot[xi], w_arr, ws_arr, out_dt, bn, ks, s);
        try mlx.check(mlx.mlx_array_eval(y_singles[xi]));
    }
    defer {
        for (0..3) |xi| _ = mlx.mlx_array_free(y_singles[xi]);
    }

    const got_v = try a.alloc(f64, m_cnt * n_cnt);
    defer a.free(got_v);
    const want_v = try a.alloc(f64, m_cnt * n_cnt);
    defer a.free(want_v);
    for (0..m_cnt) |mi| {
        for (0..n_cnt) |ni| {
            const src_idx: usize = if (ni < n_split0) 0 else if (ni < n_split1) 1 else 2;
            const idx = mi * n_cnt + ni;
            got_v[idx] = arrays.outAt(y_m3, out_dt, idx);
            want_v[idx] = arrays.outAt(y_singles[src_idx], out_dt, idx);
        }
    }
    const diff_l2 = relL2(got_v, want_v);
    const pass = diff_l2 <= 1e-6;
    if (!pass) {
        std.debug.print("gpu-nax w8a16_{s}_multi3 {d}x{d}x{d} ({d}/{d}) bn={d} ks={d} out={d}: diff_l2={e:.3} -> FAIL\n", .{
            @tagName(kind), m_cnt, n_cnt, k_cnt, n_split0, n_split1, bn, ks, @intFromEnum(out_dt), diff_l2,
        });
    }
    return pass;
}

fn checkW8a16Plants(kind: W8a16Kind, s: mlx.mlx_stream) !bool {
    const a = std.heap.c_allocator;
    const m_cnt: usize = 4;
    const n_cnt: usize = 64;
    const k_cnt: usize = 2304;
    const f = bf64.Format.hint8Row(k_cnt).?;
    const x_vals = try a.alloc(f32, m_cnt * k_cnt);
    defer a.free(x_vals);
    const w_orig = try a.alloc(f32, n_cnt * k_cnt);
    defer a.free(w_orig);
    fillNormalBf16F32(x_vals, 0xE100, true);
    fillNormalBf16F32(w_orig, 0xE200, false);

    var wq = try bf64.quantize(a, f, .w, w_orig, n_cnt, k_cnt, true);
    defer wq.deinit(a);
    var rv = try computeF64Ref(a, f, x_vals, m_cnt, &wq);
    defer rv.deinit(a);

    // Plant: x rows shifted by 1.
    const x_shift = try a.alloc(f32, m_cnt * k_cnt);
    defer a.free(x_shift);
    @memcpy(x_shift[0 .. (m_cnt - 1) * k_cnt], x_vals[k_cnt..]);
    @memcpy(x_shift[(m_cnt - 1) * k_cnt ..], x_vals[0..k_cnt]);
    const xs_f32 = mlx.mlx_array_new_data(x_shift.ptr, &[_]c_int{ @intCast(m_cnt), @intCast(k_cnt) }, 2, .float32);
    defer _ = mlx.mlx_array_free(xs_f32);
    var xs_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xs_bf);
    try mlx.check(mlx.mlx_astype(&xs_bf, xs_f32, .bfloat16, s));
    const xs_rot = try rotateHint8(xs_bf, @intCast(f.h), .bfloat16, s);
    defer _ = mlx.mlx_array_free(xs_rot);

    const w_arr = arrays.array(.i8, std.mem.sliceAsBytes(wq.q), n_cnt, k_cnt);
    defer _ = mlx.mlx_array_free(w_arr);
    const ws_arr = mlx.mlx_array_new_data(wq.s.ptr, &[_]c_int{@intCast(n_cnt)}, 1, .float32);
    defer _ = mlx.mlx_array_free(ws_arr);

    const y_p1 = try w8a16RunSingle(kind, xs_rot, w_arr, ws_arr, .float32, 64, 2, s);
    defer _ = mlx.mlx_array_free(y_p1);
    try mlx.check(mlx.mlx_array_eval(y_p1));
    const m1 = evalMetrics(y_p1, .float32, &rv, k_cnt);
    return m1.rel_l2 > 0.5;
}

fn runW8a16Correctness(kind: W8a16Kind) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    mlx.mlx_set_error_handler(errHandler, null, null);
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var ok = try checkW8a16Refusals(kind, s);
    const cfgs = [_]struct { bn: c_int, ks: c_int }{
        .{ .bn = 64, .ks = 2 },
        .{ .bn = 32, .ks = 4 },
    };
    for (cfgs) |cfg| {
        for ([_]usize{ 1, 8, 9, 16 }) |m_cnt| {
            for ([_]usize{ 32, 100, 1024 }) |n_cnt| {
                for ([_]usize{ 64, 1152, 2304 }) |k_cnt| {
                    if (m_cnt == 9 and n_cnt == 1024 and k_cnt == 1152) continue;
                    for ([_]mlx.mlx_dtype{ .bfloat16, .float16, .float32 }) |out_dt| {
                        if (out_dt == .float16 and n_cnt == 1024) continue;
                        ok = (try checkW8a16SingleCase(kind, m_cnt, n_cnt, k_cnt, out_dt, cfg.bn, cfg.ks, 0x8100 + m_cnt * 13 + n_cnt + k_cnt, s)) and ok;
                    }
                }
            }
        }
        // Edge N=1 (cb=1 OOB when bn=64).
        ok = (try checkW8a16SingleCase(kind, 4, 1, 128, .float32, cfg.bn, cfg.ks, 0x8201, s)) and ok;
        // Multi3 across M=1, 8, 16 and both even/edge N.
        for ([_]usize{ 1, 8, 16 }) |m_cnt| {
            ok = (try checkW8a16Multi3Case(kind, m_cnt, 192, 2304, 64, 128, .bfloat16, cfg.bn, cfg.ks, 0x8300 + m_cnt, s)) and ok;
            ok = (try checkW8a16Multi3Case(kind, m_cnt, 200, 128, 32, 96, .float32, cfg.bn, cfg.ks, 0x8400 + m_cnt, s)) and ok;
        }
    }
    ok = (try checkW8a16Plants(kind, s)) and ok;
    std.debug.print("gpu-nax hint8_w8a16_{s}: single + multi3 (bn64/ks2 + bn32/ks4, M=1..16, refusals + plants) -> {s}\n", .{ @tagName(kind), if (ok) "ok" else "FAIL" });
    try std.testing.expect(ok);
}

fn runW8a16NaxCorrectness() !void {
    return runW8a16Correctness(.nax);
}

fn runW8a16HwCorrectness() !void {
    return runW8a16Correctness(.hw);
}

fn checkM8TgModeCase(
    mode: GemvM8TgMode,
    fused_rot: bool,
    force_row: bool,
    m_cnt: usize,
    n_cnt: usize,
    k_cnt: usize,
    out_dt: mlx.mlx_dtype,
    row_b_blk_override: ?c_int,
    seed: u64,
    s: mlx.mlx_stream,
) !bool {
    const a = std.heap.c_allocator;
    const f = if (force_row) (bf64.Format.hint8Row(k_cnt) orelse return error.InvalidHint8K) else (bf64.Format.hint8(k_cnt) orelse return error.InvalidHint8K);
    const x_vals = try a.alloc(f32, m_cnt * k_cnt);
    defer a.free(x_vals);
    const w_orig = try a.alloc(f32, n_cnt * k_cnt);
    defer a.free(w_orig);
    fillNormalBf16F32(x_vals, seed, true);
    fillNormalBf16F32(w_orig, seed + 1, false);

    var wq = try bf64.quantize(a, f, .w, w_orig, n_cnt, k_cnt, true);
    defer wq.deinit(a);
    var rv = try computeF64Ref(a, f, x_vals, m_cnt, &wq);
    defer rv.deinit(a);

    const x_f32 = mlx.mlx_array_new_data(x_vals.ptr, &[_]c_int{ @intCast(m_cnt), @intCast(k_cnt) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_f32);
    var x_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_bf16);
    try mlx.check(mlx.mlx_astype(&x_bf16, x_f32, .bfloat16, s));

    const x_rot = try rotateHint8(x_bf16, @intCast(f.h), .bfloat16, s);
    defer _ = mlx.mlx_array_free(x_rot);
    const w_arr = arrays.array(.i8, std.mem.sliceAsBytes(wq.q), n_cnt, k_cnt);
    defer _ = mlx.mlx_array_free(w_arr);
    const ws_shape_row = [_]c_int{@intCast(n_cnt)};
    const ws_shape_blk = [_]c_int{ @intCast(wq.nb), @intCast(n_cnt) };
    const ws_arr = if (f.scale == .row)
        mlx.mlx_array_new_data(wq.s.ptr, &ws_shape_row, 1, .float32)
    else
        mlx.mlx_array_new_data(wq.s.ptr, &ws_shape_blk, 2, .float32);
    defer _ = mlx.mlx_array_free(ws_arr);

    const x_in = if (fused_rot) x_bf16 else x_rot;
    const y_tg = try gemvHint8WithXRotTG(x_in, w_arr, ws_arr, out_dt, mode, fused_rot, row_b_blk_override, s);
    defer _ = mlx.mlx_array_free(y_tg);
    try mlx.check(mlx.mlx_array_eval(y_tg));

    const y_ref = try gemvHint8PreRotated(x_rot, w_arr, ws_arr, out_dt, s);
    defer _ = mlx.mlx_array_free(y_ref);
    try mlx.check(mlx.mlx_array_eval(y_ref));

    const met = evalMetrics(y_tg, out_dt, &rv, k_cnt);
    const y_tg_v = try a.alloc(f64, rv.ref.len);
    defer a.free(y_tg_v);
    const y_ref_v = try a.alloc(f64, rv.ref.len);
    defer a.free(y_ref_v);
    for (0..rv.ref.len) |idx| {
        y_tg_v[idx] = arrays.outAt(y_tg, out_dt, idx);
        y_ref_v[idx] = arrays.outAt(y_ref, out_dt, idx);
    }
    const agree_l2 = relL2(y_tg_v, y_ref_v);
    const agree_lim: f64 = if (out_dt == .float32) 1e-4 else 5e-3;
    const pass = met.rel_l2 <= 5e-3 and agree_l2 <= agree_lim;
    if (!pass) {
        std.debug.print("gpu-nax m8_tg_{s} fused={} row={} {d}x{d}x{d} out={d}: rel_l2={e:.3} agree_l2={e:.3} -> FAIL\n", .{
            @tagName(mode), fused_rot, force_row, m_cnt, n_cnt, k_cnt, @intFromEnum(out_dt), met.rel_l2, agree_l2,
        });
    }
    return pass;
}

fn checkM8TgMulti3Case(
    mode: GemvM8TgMode,
    force_row: bool,
    m_cnt: usize,
    n_cnt: usize,
    k_cnt: usize,
    n0: usize,
    n01: usize,
    out_dt: mlx.mlx_dtype,
    seed: u64,
    s: mlx.mlx_stream,
) !bool {
    const a = std.heap.c_allocator;
    const f = if (force_row) (bf64.Format.hint8Row(k_cnt) orelse return error.InvalidHint8K) else (bf64.Format.hint8(k_cnt) orelse return error.InvalidHint8K);
    var x_vals: [3][]f32 = undefined;
    for (0..3) |xi| {
        x_vals[xi] = try a.alloc(f32, m_cnt * k_cnt);
        fillNormalBf16F32(x_vals[xi], seed + xi * 17, true);
    }
    defer for (0..3) |xi| a.free(x_vals[xi]);

    const w_orig = try a.alloc(f32, n_cnt * k_cnt);
    defer a.free(w_orig);
    fillNormalBf16F32(w_orig, seed + 99, false);

    var wq = try bf64.quantize(a, f, .w, w_orig, n_cnt, k_cnt, true);
    defer wq.deinit(a);

    var x_rot: [3]mlx.mlx_array = undefined;
    for (0..3) |xi| {
        const xf = mlx.mlx_array_new_data(x_vals[xi].ptr, &[_]c_int{ @intCast(m_cnt), @intCast(k_cnt) }, 2, .float32);
        defer _ = mlx.mlx_array_free(xf);
        var xb = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xb);
        try mlx.check(mlx.mlx_astype(&xb, xf, .bfloat16, s));
        x_rot[xi] = try rotateHint8(xb, @intCast(f.h), .bfloat16, s);
    }
    defer {
        for (0..3) |xi| _ = mlx.mlx_array_free(x_rot[xi]);
    }

    const w_arr = arrays.array(.i8, std.mem.sliceAsBytes(wq.q), n_cnt, k_cnt);
    defer _ = mlx.mlx_array_free(w_arr);
    const ws_shape_row = [_]c_int{@intCast(n_cnt)};
    const ws_shape_blk = [_]c_int{ @intCast(wq.nb), @intCast(n_cnt) };
    const ws_arr = if (f.scale == .row)
        mlx.mlx_array_new_data(wq.s.ptr, &ws_shape_row, 1, .float32)
    else
        mlx.mlx_array_new_data(wq.s.ptr, &ws_shape_blk, 2, .float32);
    defer _ = mlx.mlx_array_free(ws_arr);

    const y_m3 = try gemvHint8TgPreRotatedMulti3(
        x_rot[0],
        x_rot[1],
        x_rot[2],
        w_arr,
        ws_arr,
        @intCast(n0),
        @intCast(n01),
        out_dt,
        mode,
        null,
        s,
    );
    defer _ = mlx.mlx_array_free(y_m3);

    const y_ref = try gemvHint8PreRotatedMulti3(x_rot[0], x_rot[1], x_rot[2], w_arr, ws_arr, @intCast(n0), @intCast(n01), out_dt, null, s);
    defer _ = mlx.mlx_array_free(y_ref);

    var y_m3_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y_m3_f32);
    try mlx.check(mlx.mlx_astype(&y_m3_f32, y_m3, .float32, s));
    var y_ref_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y_ref_f32);
    try mlx.check(mlx.mlx_astype(&y_ref_f32, y_ref, .float32, s));
    try mlx.check(mlx.mlx_array_eval(y_m3_f32));
    try mlx.check(mlx.mlx_array_eval(y_ref_f32));

    const got_p = mlx.mlx_array_data_float32(y_m3_f32) orelse return error.NoHostData;
    const ref_p = mlx.mlx_array_data_float32(y_ref_f32) orelse return error.NoHostData;
    var diff2: f64 = 0.0;
    var norm2: f64 = 0.0;
    for (0..m_cnt * n_cnt) |idx| {
        const g: f64 = got_p[idx];
        const r: f64 = ref_p[idx];
        const d = g - r;
        diff2 += d * d;
        norm2 += r * r;
    }
    const rel = @sqrt(diff2 / @max(norm2, 1e-12));
    const lim: f64 = if (out_dt == .float32) 1e-4 else 5e-3;
    const pass = rel <= lim and !std.math.isNan(rel);
    if (!pass) {
        std.debug.print("gpu-nax m8_tg_{s}_multi3 row={} {d}x{d}x{d} ({d}/{d}) out={d}: rel_l2={e:.3} -> FAIL\n", .{
            @tagName(mode), force_row, m_cnt, n_cnt, k_cnt, n0, n01, @intFromEnum(out_dt), rel,
        });
    }
    return pass;
}

fn checkM8TgLargeParityAndTiming(s: mlx.mlx_stream) !bool {
    const a = std.heap.c_allocator;
    const m_max: usize = 8;
    const n_max: usize = 151936;
    const k_max: usize = 2304;

    const x_host = try a.alloc(f32, m_max * k_max);
    defer a.free(x_host);
    fillNormalBf16F32(x_host, 0xCAFE0001, true);
    const x_f32 = mlx.mlx_array_new_data(x_host.ptr, &[_]c_int{ @intCast(m_max), @intCast(k_max) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_f32);
    var x_bf_full = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_bf_full);
    try mlx.check(mlx.mlx_astype(&x_bf_full, x_f32, .bfloat16, s));

    const w_host = try a.alloc(i8, n_max * k_max);
    defer a.free(w_host);
    for (w_host, 0..) |*p, idx| {
        p.* = @as(i8, @intCast(@as(isize, @intCast((idx * 17 + 5) % 241)) - 120));
    }
    const w_full = arrays.array(.i8, std.mem.sliceAsBytes(w_host), n_max, k_max);
    defer _ = mlx.mlx_array_free(w_full);

    const ws_host = try a.alloc(f32, n_max);
    defer a.free(ws_host);
    for (ws_host, 0..) |*p, idx| p.* = 0.01 + @as(f32, @floatFromInt(idx % 17)) * 0.002;
    const ws_full = mlx.mlx_array_new_data(ws_host.ptr, &[_]c_int{@intCast(n_max)}, 1, .float32);
    defer _ = mlx.mlx_array_free(ws_full);
    try mlx.check(mlx.mlx_array_eval(x_bf_full));
    try mlx.check(mlx.mlx_array_eval(w_full));
    try mlx.check(mlx.mlx_array_eval(ws_full));

    const ShapeSpec = struct { name: []const u8, n: c_int, k: c_int };
    const shapes = [_]ShapeSpec{
        .{ .name = "o_proj", .n = 2304, .k = 2048 },
        .{ .name = "join_qkv", .n = 8640, .k = 2304 },
        .{ .name = "lm_head", .n = 151936, .k = 2304 },
    };

    var ok = true;
    for (shapes) |sh| {
        var w_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w_s);
        try mlx.check(mlx.mlx_slice(&w_s, w_full, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ sh.n, sh.k }, 2, &[_]c_int{ 1, 1 }, 2, s));
        var ws_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ws_s);
        try mlx.check(mlx.mlx_slice(&ws_s, ws_full, &[_]c_int{0}, 1, &[_]c_int{sh.n}, 1, &[_]c_int{1}, 1, s));
        try mlx.check(mlx.mlx_array_eval(w_s));
        try mlx.check(mlx.mlx_array_eval(ws_s));

        for ([_]c_int{ 2, 5, 8 }) |m| {
            var x_s = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x_s);
            try mlx.check(mlx.mlx_slice(&x_s, x_bf_full, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ m, sh.k }, 2, &[_]c_int{ 1, 1 }, 2, s));
            const xr = try rotateHint8X(x_s, s);
            defer _ = mlx.mlx_array_free(xr);
            try mlx.check(mlx.mlx_array_eval(xr));

            const y_ref = try gemvHint8PreRotated(xr, w_s, ws_s, .float32, s);
            defer _ = mlx.mlx_array_free(y_ref);
            try mlx.check(mlx.mlx_array_eval(y_ref));
            const ref_p = mlx.mlx_array_data_float32(y_ref) orelse return error.NoHostData;
            const elems: usize = @intCast(m * sh.n);

            for ([_]GemvM8TgMode{ .nax, .simt }) |mode| {
                for ([_]bool{ false, true }) |fused_rot| {
                    const y_got = try gemvHint8WithXRotTG(if (fused_rot) x_s else xr, w_s, ws_s, .float32, mode, fused_rot, null, s);
                    defer _ = mlx.mlx_array_free(y_got);
                    try mlx.check(mlx.mlx_array_eval(y_got));
                    const got_p = mlx.mlx_array_data_float32(y_got) orelse return error.NoHostData;
                    var diff2: f64 = 0.0;
                    var norm2: f64 = 0.0;
                    for (0..elems) |idx| {
                        const d = @as(f64, got_p[idx]) - @as(f64, ref_p[idx]);
                        diff2 += d * d;
                        norm2 += @as(f64, ref_p[idx]) * @as(f64, ref_p[idx]);
                    }
                    const rel = @sqrt(diff2 / @max(norm2, 1e-12));
                    if (!(rel <= 1e-4)) {
                        std.debug.print("gpu-nax m8_tg large {s} m={d} n={d} k={d} mode={s} fused={}: rel={e:.3} -> FAIL\n", .{
                            sh.name, m, sh.n, sh.k, @tagName(mode), fused_rot, rel,
                        });
                        ok = false;
                    }
                }
            }

            // Also verify env-override dispatch via gemvHint8 and gemvHint8PreRotated at M=8
            if (m == 8 and sh.n == 2304) {
                defer setGemvM8TgOverrideForTest(null);
                for ([_]GemvM8TgMode{ .nax, .simt }) |mode| {
                    setGemvM8TgOverrideForTest(mode);
                    const y_env_pre = try gemvHint8PreRotated(xr, w_s, ws_s, .float32, s);
                    defer _ = mlx.mlx_array_free(y_env_pre);
                    const y_env_raw = try gemvHint8(x_s, w_s, ws_s, .float32, s);
                    defer _ = mlx.mlx_array_free(y_env_raw);
                    try mlx.check(mlx.mlx_array_eval(y_env_pre));
                    try mlx.check(mlx.mlx_array_eval(y_env_raw));
                    const p_pre = mlx.mlx_array_data_float32(y_env_pre) orelse return error.NoHostData;
                    const p_raw = mlx.mlx_array_data_float32(y_env_raw) orelse return error.NoHostData;
                    var diff2: f64 = 0.0;
                    var norm2: f64 = 0.0;
                    for (0..elems) |idx| {
                        const d1 = @as(f64, p_pre[idx]) - @as(f64, ref_p[idx]);
                        const d2 = @as(f64, p_raw[idx]) - @as(f64, ref_p[idx]);
                        diff2 += d1 * d1 + d2 * d2;
                        norm2 += @as(f64, ref_p[idx]) * @as(f64, ref_p[idx]);
                    }
                    const rel = @sqrt(diff2 / @max(norm2, 1e-12));
                    if (!(rel <= 1e-4)) ok = false;
                }
            }
        }

        // Quick M=8 Metal latency micro-timing check vs baseline STEP=2 (batched 8x per eval)
        {
            var x_8 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x_8);
            try mlx.check(mlx.mlx_slice(&x_8, x_bf_full, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 8, sh.k }, 2, &[_]c_int{ 1, 1 }, 2, s));
            const xr_8 = try rotateHint8X(x_8, s);
            defer _ = mlx.mlx_array_free(xr_8);
            try mlx.check(mlx.mlx_array_eval(xr_8));

            const batch: usize = 8;
            var ys: [batch]mlx.mlx_array = undefined;
            const modes_t = [_]struct { label: []const u8, mode: GemvM8TgMode }{
                .{ .label = "base", .mode = .off },
                .{ .label = "tg1_nax", .mode = .nax },
                .{ .label = "tg2_simt", .mode = .simt },
            };
            var us_res: [3]f64 = .{ 0, 0, 0 };
            for (modes_t, 0..) |mt, mi| {
                const yw = if (mt.mode == .off)
                    try gemvHint8PreRotated(xr_8, w_s, ws_s, .bfloat16, s)
                else
                    try gemvHint8WithXRotTG(xr_8, w_s, ws_s, .bfloat16, mt.mode, false, null, s);
                try mlx.check(mlx.mlx_array_eval(yw));
                _ = mlx.mlx_array_free(yw);

                var sum_ns: f64 = 0.0;
                for (0..3) |_| {
                    for (0..batch) |bi| {
                        ys[bi] = if (mt.mode == .off)
                            try gemvHint8PreRotated(xr_8, w_s, ws_s, .bfloat16, s)
                        else
                            try gemvHint8WithXRotTG(xr_8, w_s, ws_s, .bfloat16, mt.mode, false, null, s);
                    }
                    const v = mlx.mlx_vector_array_new_data(&ys, ys.len);
                    defer _ = mlx.mlx_vector_array_free(v);
                    const t0 = std.Io.Timestamp.now(std.testing.io, .awake);
                    try mlx.check(mlx.mlx_async_eval(v));
                    try mlx.check(mlx.mlx_array_eval(ys[batch - 1]));
                    const t1 = std.Io.Timestamp.now(std.testing.io, .awake);
                    sum_ns += @floatFromInt(t0.durationTo(t1).nanoseconds);
                    for (0..batch) |bi| _ = mlx.mlx_array_free(ys[bi]);
                }
                us_res[mi] = (sum_ns / (3.0 * @as(f64, @floatFromInt(batch)))) / 1e3;
            }
            std.debug.print("gpu-nax m8_tg timing [{s} 8x{d}x{d}]: base={d:.1} us, tg1_nax={d:.1} us, tg2_simt={d:.1} us\n", .{
                sh.name, sh.n, sh.k, us_res[0], us_res[1], us_res[2],
            });
        }
    }

    return ok;
}

fn checkM8TgRefusalsAndPlants(s: mlx.mlx_stream) !bool {
    const a = std.heap.c_allocator;
    const zf = try a.alloc(f32, 9 * 128);
    defer a.free(zf);
    @memset(zf, 0);
    const zi = try a.alloc(u8, 64 * 128);
    defer a.free(zi);
    @memset(zi, 0);

    const x_m1 = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 1, 128 }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_m1);
    const x_m9 = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 9, 128 }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_m9);
    const x_m5_f32 = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 5, 128 }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_m5_f32);
    var x_m5_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_m5_bf16);
    try mlx.check(mlx.mlx_astype(&x_m5_bf16, x_m5_f32, .bfloat16, s));
    var x_m5_f16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_m5_f16);
    try mlx.check(mlx.mlx_astype(&x_m5_f16, x_m5_f32, .float16, s));

    const w_ok = arrays.array(.i8, zi[0 .. 64 * 128], 64, 128);
    defer _ = mlx.mlx_array_free(w_ok);
    const ws_ok = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{64}, 1, .float32);
    defer _ = mlx.mlx_array_free(ws_ok);

    var ok = true;
    ok = ok and (parseGemvM8TgMode(null) == .off);
    ok = ok and (parseGemvM8TgMode("0") == .off);
    ok = ok and (parseGemvM8TgMode("1") == .nax);
    ok = ok and (parseGemvM8TgMode("nax") == .nax);
    ok = ok and (parseGemvM8TgMode("2") == .simt);
    ok = ok and (parseGemvM8TgMode("simt") == .simt);
    ok = ok and (parseGemvM8TgMode("bad") == .off);

    ok = ok and (refusalGemvHint8WithXRotTG(x_m1, w_ok, ws_ok, .bfloat16, false) != null);
    ok = ok and (refusalGemvHint8WithXRotTG(x_m9, w_ok, ws_ok, .bfloat16, false) != null);
    ok = ok and (refusalGemvHint8WithXRotTG(x_m5_f16, w_ok, ws_ok, .bfloat16, false) != null);
    ok = ok and (refusalGemvHint8WithXRotTG(x_m5_f16, w_ok, ws_ok, .bfloat16, true) == null);
    ok = ok and (refusalGemvHint8WithXRotTG(x_m5_bf16, w_ok, ws_ok, .bfloat16, false) == null);
    ok = ok and (refusalGemvHint8WithXRotTG(x_m5_f32, w_ok, ws_ok, .bfloat16, false) == null);
    ok = ok and (refusalGemvHint8WithXRotTG(x_m5_bf16, w_ok, ws_ok, .int32, false) != null);

    // Plant: x rows shifted by 1 must fail.
    const m_cnt: usize = 5;
    const n_cnt: usize = 64;
    const k_cnt: usize = 2048;
    const f = bf64.Format.hint8Row(k_cnt).?;
    const x_vals = try a.alloc(f32, m_cnt * k_cnt);
    defer a.free(x_vals);
    const w_orig = try a.alloc(f32, n_cnt * k_cnt);
    defer a.free(w_orig);
    fillNormalBf16F32(x_vals, 0xD100, true);
    fillNormalBf16F32(w_orig, 0xD200, false);
    var wq = try bf64.quantize(a, f, .w, w_orig, n_cnt, k_cnt, true);
    defer wq.deinit(a);
    var rv = try computeF64Ref(a, f, x_vals, m_cnt, &wq);
    defer rv.deinit(a);

    const x_shift = try a.alloc(f32, m_cnt * k_cnt);
    defer a.free(x_shift);
    @memcpy(x_shift[0 .. (m_cnt - 1) * k_cnt], x_vals[k_cnt..]);
    @memcpy(x_shift[(m_cnt - 1) * k_cnt ..], x_vals[0..k_cnt]);
    const xs_f32 = mlx.mlx_array_new_data(x_shift.ptr, &[_]c_int{ @intCast(m_cnt), @intCast(k_cnt) }, 2, .float32);
    defer _ = mlx.mlx_array_free(xs_f32);
    var xs_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xs_bf);
    try mlx.check(mlx.mlx_astype(&xs_bf, xs_f32, .bfloat16, s));
    const w_arr = arrays.array(.i8, std.mem.sliceAsBytes(wq.q), n_cnt, k_cnt);
    defer _ = mlx.mlx_array_free(w_arr);
    const ws_arr = mlx.mlx_array_new_data(wq.s.ptr, &[_]c_int{@intCast(n_cnt)}, 1, .float32);
    defer _ = mlx.mlx_array_free(ws_arr);

    for ([_]GemvM8TgMode{ .nax, .simt }) |mode| {
        const y_p = try gemvHint8WithXRotTG(xs_bf, w_arr, ws_arr, .float32, mode, true, null, s);
        defer _ = mlx.mlx_array_free(y_p);
        try mlx.check(mlx.mlx_array_eval(y_p));
        const m_p = evalMetrics(y_p, .float32, &rv, k_cnt);
        ok = ok and (m_p.rel_l2 > 0.5);
    }

    return ok;
}

fn runM8TgCorrectness() !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    mlx.mlx_set_error_handler(errHandler, null, null);
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var ok = try checkM8TgRefusalsAndPlants(s);

    // Full oracle parity across M=2, 5, 8; row-scaled & block-scaled; pre-rotated & fused_rot; K=64, 1152, 2048, 2304; edge N.
    for ([_]GemvM8TgMode{ .nax, .simt }) |mode| {
        for ([_]usize{ 2, 5, 8 }) |m| {
            for ([_]bool{ false, true }) |fused_rot| {
                for ([_]bool{ false, true }) |force_row| {
                    ok = (try checkM8TgModeCase(mode, fused_rot, force_row, m, 2304, 2048, .bfloat16, null, 0x9100 + m, s)) and ok;
                    ok = (try checkM8TgModeCase(mode, fused_rot, force_row, m, 199, 1152, .float32, null, 0x9200 + m, s)) and ok;
                }
            }
            ok = (try checkM8TgModeCase(mode, false, true, m, 1, 64, .float16, null, 0x9300 + m, s)) and ok;
            ok = (try checkM8TgModeCase(mode, true, true, m, 64, 64, .bfloat16, null, 0x9400 + m, s)) and ok;

            // Multi3 parity (aligned and SG-aligned splits for nax; arbitrary unaligned splits for simt).
            ok = (try checkM8TgMulti3Case(mode, true, m, 384, 2304, 128, 256, .bfloat16, 0x9500 + m, s)) and ok;
            ok = (try checkM8TgMulti3Case(mode, false, m, 200, 1152, 48, 128, .float32, 0x9600 + m, s)) and ok;
            if (mode == .simt) {
                ok = (try checkM8TgMulti3Case(mode, true, m, 201, 2304, 53, 131, .bfloat16, 0x9700 + m, s)) and ok;
            }
        }
    }

    // Large target shapes: o_proj (2304x2048), join_qkv (8640x2304), lm_head (151936x2304) at M=2, 5, 8 + timing.
    ok = (try checkM8TgLargeParityAndTiming(s)) and ok;

    std.debug.print("gpu-nax hint8_gemv_m8_tg: M=2/5/8 (o_proj + join_qkv + lm_head, nax + simt, fused_rot, multi3, blk+row) -> {s}\n", .{
        if (ok) "ok" else "FAIL",
    });
    try std.testing.expect(ok);
}

test "hint8_gemv parseGemvM8TgMode" {
    try std.testing.expectEqual(GemvM8TgMode.off, parseGemvM8TgMode(null));
    try std.testing.expectEqual(GemvM8TgMode.off, parseGemvM8TgMode("0"));
    try std.testing.expectEqual(GemvM8TgMode.nax, parseGemvM8TgMode("1"));
    try std.testing.expectEqual(GemvM8TgMode.nax, parseGemvM8TgMode(" nax "));
    try std.testing.expectEqual(GemvM8TgMode.simt, parseGemvM8TgMode("2"));
    try std.testing.expectEqual(GemvM8TgMode.simt, parseGemvM8TgMode("SIMT"));
    try std.testing.expectEqual(GemvM8TgMode.off, parseGemvM8TgMode("unknown"));
}

test "gpu-nax: hint8_gemv m8 tg" {
    try runM8TgCorrectness();
}

fn checkRelL2AndNoNan(got_arr: mlx.mlx_array, ref_p: [*]const f32, elems: usize, lim: f64, label: []const u8) !bool {
    var got_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(got_f32);
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    try mlx.check(mlx.mlx_astype(&got_f32, got_arr, .float32, s));
    try mlx.check(mlx.mlx_array_eval(got_f32));
    const got_p = mlx.mlx_array_data_float32(got_f32) orelse return error.NoHostData;
    var diff2: f64 = 0.0;
    var norm2: f64 = 0.0;
    for (0..elems) |idx| {
        const g = got_p[idx];
        if (std.math.isNan(g) or std.math.isInf(g)) {
            std.debug.print("gpu-nax m8_fast {s}: NaN/Inf at idx {d}\n", .{ label, idx });
            return false;
        }
        const d = @as(f64, g) - @as(f64, ref_p[idx]);
        diff2 += d * d;
        norm2 += @as(f64, ref_p[idx]) * @as(f64, ref_p[idx]);
    }
    const rel = @sqrt(diff2 / @max(norm2, 1e-12));
    if (std.math.isNan(rel) or rel > lim) {
        std.debug.print("gpu-nax m8_fast {s}: rel_l2={e:.3} > {e:.3} -> FAIL\n", .{ label, rel, lim });
        return false;
    }
    return true;
}

fn runM8FastCorrectness() !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    mlx.mlx_set_error_handler(errHandler, null, null);
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    defer setGemvM8FastOverrideForTest(null);
    defer setGemvM8TgOverrideForTest(null);
    setGemvM8TgOverrideForTest(.off);

    const a = std.heap.c_allocator;
    const m_max: usize = 9;
    const n_max: usize = 151936;
    const k_max: usize = 2304;

    const x_host = try a.alloc(f32, 3 * m_max * k_max);
    defer a.free(x_host);
    fillNormalBf16F32(x_host, 0xFACE0001, true);
    const x_full_f32 = mlx.mlx_array_new_data(x_host.ptr, &[_]c_int{ @intCast(3 * m_max), @intCast(k_max) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_full_f32);
    var x_full_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_full_bf);
    try mlx.check(mlx.mlx_astype(&x_full_bf, x_full_f32, .bfloat16, s));

    const w_host = try a.alloc(i8, n_max * k_max);
    defer a.free(w_host);
    for (w_host, 0..) |*p, idx| {
        p.* = @as(i8, @intCast(@as(isize, @intCast((idx * 19 + 7) % 241)) - 120));
    }
    const w_full = arrays.array(.i8, std.mem.sliceAsBytes(w_host), n_max, k_max);
    defer _ = mlx.mlx_array_free(w_full);

    const ws_host = try a.alloc(f32, n_max);
    defer a.free(ws_host);
    for (ws_host, 0..) |*p, idx| p.* = 0.01 + @as(f32, @floatFromInt(idx % 17)) * 0.002;
    const ws_full = mlx.mlx_array_new_data(ws_host.ptr, &[_]c_int{@intCast(n_max)}, 1, .float32);
    defer _ = mlx.mlx_array_free(ws_full);
    try mlx.check(mlx.mlx_array_eval(x_full_bf));
    try mlx.check(mlx.mlx_array_eval(w_full));
    try mlx.check(mlx.mlx_array_eval(ws_full));

    const ShapeSpec = struct { name: []const u8, n: c_int, k: c_int, multi3: bool };
    const shapes = [_]ShapeSpec{
        .{ .name = "o_proj", .n = 2304, .k = 2048, .multi3 = false },
        .{ .name = "join_qkv", .n = 8640, .k = 2304, .multi3 = true },
        .{ .name = "lm_head", .n = 151936, .k = 2304, .multi3 = false },
    };

    var ok = true;
    for (shapes) |sh| {
        var w_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w_s);
        try mlx.check(mlx.mlx_slice(&w_s, w_full, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ sh.n, sh.k }, 2, &[_]c_int{ 1, 1 }, 2, s));
        var ws_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ws_s);
        try mlx.check(mlx.mlx_slice(&ws_s, ws_full, &[_]c_int{0}, 1, &[_]c_int{sh.n}, 1, &[_]c_int{1}, 1, s));
        try mlx.check(mlx.mlx_array_eval(w_s));
        try mlx.check(mlx.mlx_array_eval(ws_s));

        for ([_]c_int{ 2, 5, 8 }) |m| {
            var x0_s = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x0_s);
            try mlx.check(mlx.mlx_slice(&x0_s, x_full_bf, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ m, sh.k }, 2, &[_]c_int{ 1, 1 }, 2, s));
            const xr0 = try rotateHint8X(x0_s, s);
            defer _ = mlx.mlx_array_free(xr0);

            var x1_s = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x1_s);
            try mlx.check(mlx.mlx_slice(&x1_s, x_full_bf, &[_]c_int{ 9, 0 }, 2, &[_]c_int{ 9 + m, sh.k }, 2, &[_]c_int{ 1, 1 }, 2, s));
            const xr1 = try rotateHint8X(x1_s, s);
            defer _ = mlx.mlx_array_free(xr1);

            var x2_s = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x2_s);
            try mlx.check(mlx.mlx_slice(&x2_s, x_full_bf, &[_]c_int{ 18, 0 }, 2, &[_]c_int{ 18 + m, sh.k }, 2, &[_]c_int{ 1, 1 }, 2, s));
            const xr2 = try rotateHint8X(x2_s, s);
            defer _ = mlx.mlx_array_free(xr2);

            setGemvM8FastOverrideForTest(0);
            const y_ref = try gemvHint8PreRotated(xr0, w_s, ws_s, .float32, s);
            defer _ = mlx.mlx_array_free(y_ref);
            try mlx.check(mlx.mlx_array_eval(y_ref));
            const ref_p = mlx.mlx_array_data_float32(y_ref) orelse return error.NoHostData;
            const elems: usize = @intCast(m * sh.n);

            const y_ref_bf = try gemvHint8PreRotated(xr0, w_s, ws_s, .bfloat16, s);
            defer _ = mlx.mlx_array_free(y_ref_bf);
            var y_ref_bf_f32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(y_ref_bf_f32);
            try mlx.check(mlx.mlx_astype(&y_ref_bf_f32, y_ref_bf, .float32, s));
            try mlx.check(mlx.mlx_array_eval(y_ref_bf_f32));
            const ref_bf_p = mlx.mlx_array_data_float32(y_ref_bf_f32) orelse return error.NoHostData;

            var y_m3_ref = mlx.mlx_array_new();
            defer if (sh.multi3) {
                _ = mlx.mlx_array_free(y_m3_ref);
            };
            var m3_ref_p: [*]const f32 = undefined;
            if (sh.multi3) {
                y_m3_ref = try gemvHint8Multi3PreRotatedWithOptsNsgRpl(xr0, xr1, xr2, w_s, ws_s, 6592, 7616, .float32, null, 4, 1, s);
                try mlx.check(mlx.mlx_array_eval(y_m3_ref));
                m3_ref_p = mlx.mlx_array_data_float32(y_m3_ref) orelse return error.NoHostData;
            }

            for ([_]u8{ 1, 2, 3 }) |fm| {
                setGemvM8FastOverrideForTest(fm);
                const lim: f64 = if ((fm & 2) != 0) 2e-3 else 1e-4;
                const y_pre_f32 = try gemvHint8PreRotatedWithOptsRpl(xr0, w_s, ws_s, .float32, null, 4, 1, s);
                defer _ = mlx.mlx_array_free(y_pre_f32);
                ok = (try checkRelL2AndNoNan(y_pre_f32, ref_p, elems, lim, sh.name)) and ok;

                const y_pre_bf = try gemvHint8PreRotatedWithOptsRpl(xr0, w_s, ws_s, .bfloat16, null, 4, 1, s);
                defer _ = mlx.mlx_array_free(y_pre_bf);
                ok = (try checkRelL2AndNoNan(y_pre_bf, ref_bf_p, elems, 2e-3, sh.name)) and ok;

                const y_rpl2 = try gemvHint8PreRotatedWithOptsRpl(xr0, w_s, ws_s, .float32, null, 4, 2, s);
                defer _ = mlx.mlx_array_free(y_rpl2);
                ok = (try checkRelL2AndNoNan(y_rpl2, ref_p, elems, lim, sh.name)) and ok;

                const y_with = try gemvHint8WithOpts(x0_s, w_s, ws_s, .float32, .bfloat16, null, s);
                defer _ = mlx.mlx_array_free(y_with);
                ok = (try checkRelL2AndNoNan(y_with, ref_p, elems, lim, sh.name)) and ok;

                if (sh.multi3) {
                    const y_m3 = try gemvHint8Multi3PreRotatedWithOptsNsgRpl(xr0, xr1, xr2, w_s, ws_s, 6592, 7616, .float32, null, 4, 1, s);
                    defer _ = mlx.mlx_array_free(y_m3);
                    ok = (try checkRelL2AndNoNan(y_m3, m3_ref_p, elems, lim, "join_qkv_m3")) and ok;
                }
            }
        }
    }

    // Narrow Multi3 (N=384 <= 4096) + block-scaled + float32 x_rot + M=1/M=9 unaffected check.
    {
        const n_nar: c_int = 384;
        const k_nar: c_int = 2304;
        var w_n = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w_n);
        try mlx.check(mlx.mlx_slice(&w_n, w_full, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ n_nar, k_nar }, 2, &[_]c_int{ 1, 1 }, 2, s));
        var ws_n = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ws_n);
        try mlx.check(mlx.mlx_slice(&ws_n, ws_full, &[_]c_int{0}, 1, &[_]c_int{n_nar}, 1, &[_]c_int{1}, 1, s));

        for ([_]c_int{ 1, 5, 9 }) |m| {
            var x0_n = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x0_n);
            try mlx.check(mlx.mlx_slice(&x0_n, x_full_bf, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ m, k_nar }, 2, &[_]c_int{ 1, 1 }, 2, s));
            const xr0 = try rotateHint8X(x0_n, s);
            defer _ = mlx.mlx_array_free(xr0);

            var x1_n = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x1_n);
            try mlx.check(mlx.mlx_slice(&x1_n, x_full_bf, &[_]c_int{ 9, 0 }, 2, &[_]c_int{ 9 + m, k_nar }, 2, &[_]c_int{ 1, 1 }, 2, s));
            const xr1 = try rotateHint8X(x1_n, s);
            defer _ = mlx.mlx_array_free(xr1);

            var x2_n = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x2_n);
            try mlx.check(mlx.mlx_slice(&x2_n, x_full_bf, &[_]c_int{ 18, 0 }, 2, &[_]c_int{ 18 + m, k_nar }, 2, &[_]c_int{ 1, 1 }, 2, s));
            const xr2 = try rotateHint8X(x2_n, s);
            defer _ = mlx.mlx_array_free(xr2);

            setGemvM8FastOverrideForTest(0);
            const y_ref = try gemvHint8Multi3PreRotatedWithOptsNsgRpl(xr0, xr1, xr2, w_n, ws_n, 128, 256, .float32, null, 4, 1, s);
            defer _ = mlx.mlx_array_free(y_ref);
            try mlx.check(mlx.mlx_array_eval(y_ref));
            const ref_p = mlx.mlx_array_data_float32(y_ref) orelse return error.NoHostData;
            const elems: usize = @intCast(m * n_nar);

            setGemvM8FastOverrideForTest(3);
            const y_fast = try gemvHint8Multi3PreRotatedWithOptsNsgRpl(xr0, xr1, xr2, w_n, ws_n, 128, 256, .float32, null, 4, 1, s);
            defer _ = mlx.mlx_array_free(y_fast);
            const lim: f64 = if (m >= 2 and m <= 8) 2e-3 else 1e-4;
            ok = (try checkRelL2AndNoNan(y_fast, ref_p, elems, lim, "narrow_m3")) and ok;

            if (m == 1 or m == 9) {
                const y_f32_fast = try gemvHint8Multi3PreRotatedWithOptsNsgRpl(xr0, xr1, xr2, w_n, ws_n, 128, 256, .float32, null, 4, 1, s);
                defer _ = mlx.mlx_array_free(y_f32_fast);
                var eq = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(eq);
                try mlx.check(mlx.mlx_array_equal(&eq, y_f32_fast, y_ref, false, s));
                try mlx.check(mlx.mlx_array_eval(eq));
                var same = false;
                try mlx.check(mlx.mlx_array_item_bool(&same, eq));
                ok = ok and same;
            }
        }
    }

    std.debug.print("gpu-nax hint8_gemv_m8_fast: TNX_GEMV_M8_FAST=1/2/3 M=2/5/8 (o_proj + join_qkv + lm_head, single + multi3) -> {s}\n", .{
        if (ok) "ok" else "FAIL",
    });
    try std.testing.expect(ok);
}

test "hint8_gemv parseGemvM8FastMode" {
    try std.testing.expectEqual(@as(u8, 0), parseGemvM8FastMode(null));
    try std.testing.expectEqual(@as(u8, 0), parseGemvM8FastMode("0"));
    try std.testing.expectEqual(@as(u8, 1), parseGemvM8FastMode("1"));
    try std.testing.expectEqual(@as(u8, 2), parseGemvM8FastMode(" 2 "));
    try std.testing.expectEqual(@as(u8, 3), parseGemvM8FastMode("3"));
    try std.testing.expectEqual(@as(u8, 0), parseGemvM8FastMode("4"));
    try std.testing.expectEqual(@as(u8, 0), parseGemvM8FastMode("bad"));
}

test "gpu-nax: hint8_gemv m8 fast" {
    try runM8FastCorrectness();
}

pub const suite = struct {
    pub const hostOracle = runHostOracle;
    pub const gemvHint8Correctness = runGemvHint8Correctness;
    pub const gemvHint8Rpl2Correctness = runRpl2Correctness;
    pub const gemvHint8M8TgCorrectness = runM8TgCorrectness;
    pub const gemvHint8M8FastCorrectness = runM8FastCorrectness;
    pub const rotateHint8Correctness = runRotateHint8Correctness;
    pub const gemmI8NarrowCorrectness = runNarrowCorrectness;
    pub const gemvHint8W8a16NaxCorrectness = runW8a16NaxCorrectness;
    pub const gemvHint8W8a16HwCorrectness = runW8a16HwCorrectness;
};
