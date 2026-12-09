//! The retrofit converters: a packed 8-bit or 4-bit weight to `I8-H<h>-RF` (and the block form `I8-H<h>-B<b>F`) on
//! the GPU, in one pass with no dequantized copy in device memory. A `hint8-rf` pack's writer and a consumer's
//! load-time path call the same kernels, so a pack's tensors and a load's buffers are the same bits.
//!
//! - `convertBank`: an expert bank `[E, N, K]` (NVFP4, MXFP8 or 8-bit affine) to `I8-H<h>-RF`, one SIMD group a row
//!   (`hint8_convert_bank.metal`).
//! - `convertLinear`: a linear `[N, K]` (8-bit affine or MXFP8) to `I8-H<h>-RF` (`.row`) or `I8-H<h>-B<b>F` (`.block`,
//!   the HINT8 block format at K), `hint8_convert_linear.metal`.
//!
//! Each dequantizes a row by `pack/retrofit.zig`'s formulas (docs/int8-formats.md, "Retrofit sources"), then
//! multiplies by the splitmix64 signs, runs the radix-2 FWHT and quantizes as the formats' quantizer does, so its codes
//! and scales are `retrofit.reference`'s bit for bit (`suite.convertCorrectness`). Imports from the consumer's `sdk`: `mlx`.
const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const bf64 = @import("w8a8_block_f64.zig");
const lib = @import("../root.zig");
const sources = @import("../sources.zig");

pub const BankSource = enum(usize) { nvfp4 = 0, mxfp8 = 1, affine8 = 2 };

var g_mu: std.c.pthread_mutex_t = .{};
var bank_kernels: [3]?mlx.mlx_fast_metal_kernel = .{ null, null, null };
var linear_kernels: [8]?mlx.mlx_fast_metal_kernel = @splat(null);
var dummy_gs: mlx.mlx_array = .{};

const e2m1_header: [*:0]const u8 =
    "constant constexpr float k_h8m_e2m1[16] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f };\n";

fn bankKernel(src: BankSource) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    const slot = &bank_kernels[@intFromEnum(src)];
    if (slot.*) |k| return k;
    const mode_def = switch (src) {
        .nvfp4 => "#define KERNEL_MODE 1\n",
        .mxfp8 => "#define KERNEL_MODE 2\n",
        .affine8 => "#define KERNEL_MODE 4\n",
    };
    const a = std.heap.c_allocator;
    const full = try std.fmt.allocPrintSentinel(a, "{s}{s}", .{ mode_def, sources.convert_bank }, 0);
    defer a.free(full);
    const in_nv = [_][*:0]const u8{ "W", "SC", "GS", "SIGNS" };
    const in_mx = [_][*:0]const u8{ "W", "SC" };
    const in_a8 = [_][*:0]const u8{ "W", "SC", "BI" };
    const outs = [_][*:0]const u8{ "Q", "S" };
    const iv = switch (src) {
        .nvfp4 => mlx.mlx_vector_string_new_data(&in_nv, in_nv.len),
        .mxfp8 => mlx.mlx_vector_string_new_data(&in_mx, in_mx.len),
        .affine8 => mlx.mlx_vector_string_new_data(&in_a8, in_a8.len),
    };
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const name: [*:0]const u8 = switch (src) {
        .nvfp4 => "tnx_h8_nvfp4_to_rf",
        .mxfp8 => "tnx_h8_mxfp8_to_rf",
        .affine8 => "tnx_h8_affine8_to_rf",
    };
    const k = mlx.mlx_fast_metal_kernel_new(name, iv, ov, full.ptr, if (src == .nvfp4) e2m1_header else "", true, false);
    if (k.ctx == null) return error.TurboNaxKernelRefused;
    slot.* = k;
    return k;
}

fn dummyGs() !mlx.mlx_array {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (dummy_gs.ctx != null) return dummy_gs;
    const buf: [16]f32 = @splat(1.0);
    dummy_gs = mlx.mlx_array_new_data(&buf, &[_]c_int{16}, 1, .float32);
    try mlx.check(mlx.mlx_array_eval(dummy_gs));
    return dummy_gs;
}

/// Why `convertBank` refuses, or null: `w` [E, N, K / 8] (NVFP4) or [E, N, K / 4] u32, `sc` [E, N, K / 16] u8 e4m3
/// (NVFP4), [E, N, K / 32] u8 ue8m0 (MXFP8) or [E, N, K / g] bf16 or f16 (affine-8, `bi` the same or null); h 256
/// or 64 dividing K. f32 affine scales are refused: the retrofit definition (`pack/retrofit.zig`) covers 16-bit affine
/// scales only (with f32 scales q * s may round).
pub fn refusalBank(src: BankSource, w: mlx.mlx_array, sc: mlx.mlx_array, bi: ?mlx.mlx_array, k: c_int, h: c_int) ?[]const u8 {
    if (h != 256 and h != 64) return "h must be 256 or 64";
    if (k < h or @rem(k, h) != 0 or k > lib.max_k) return "K must be a multiple of h, up to 65536";
    const ws = mlx.getShape(w);
    const ss = mlx.getShape(sc);
    if (ws.len != 3 or ss.len != 3 or ws[0] != ss[0] or ws[1] != ss[1]) return "w and sc must be [E, N, *] with the same E and N";
    if (mlx.mlx_array_dtype(w) != .uint32) return "w must be u32 words";
    switch (src) {
        .nvfp4 => {
            if (ws[2] * 8 != k or ss[2] * 16 != k) return "NVFP4: w must be [E, N, K / 8] and sc [E, N, K / 16]";
            if (mlx.mlx_array_dtype(sc) != .uint8) return "NVFP4: sc must be u8 e4m3 codes";
        },
        .mxfp8 => {
            if (ws[2] * 4 != k or ss[2] * 32 != k) return "MXFP8: w must be [E, N, K / 4] and sc [E, N, K / 32]";
            if (mlx.mlx_array_dtype(sc) != .uint8) return "MXFP8: sc must be u8 ue8m0 exponents";
        },
        .affine8 => {
            if (ws[2] * 4 != k or ss[2] < 1 or @rem(k, ss[2]) != 0) return "affine-8: w must be [E, N, K / 4] and sc [E, N, K / g]";
            const g = @divExact(k, ss[2]);
            if (g < 16 or @rem(g, @divExact(h, 32)) != 0) return "affine-8: the group must be at least 16 and a multiple of h / 32";
            const dt = mlx.mlx_array_dtype(sc);
            if (dt == .float32) return "affine-8: f32 scales are outside the retrofit definition (16-bit scales only)";
            if (dt != .bfloat16 and dt != .float16) return "affine-8: sc must be bf16 or f16";
            if (bi) |b| {
                const bs = mlx.getShape(b);
                if (bs.len != 3 or bs[0] != ss[0] or bs[1] != ss[1] or bs[2] != ss[2] or mlx.mlx_array_dtype(b) != dt) return "affine-8: bi must be sc's shape and dtype";
            }
        },
    }
    return null;
}

/// An expert bank to `I8-H<h>-RF`: codes [E, N, K] int8, scales [E, N] f32 (lazy on `s`; the caller evaluates and
/// frees). `nsg` overrides the SIMD groups a threadgroup, 1 to 32 (null: the kernel's own rule). A per-expert global
/// scale of an NVFP4 source is not applied (it stays the source's multiplier). Refuses by name (`refusalBank`).
pub fn convertBank(src: BankSource, w: mlx.mlx_array, sc: mlx.mlx_array, bi: ?mlx.mlx_array, k: c_int, h: c_int, nsg: ?c_int, s: mlx.mlx_stream) !lib.QuantI8 {
    if (refusalBank(src, w, sc, bi, k, h)) |why| {
        std.debug.print("turbonax: convertBank refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    if (nsg) |g| {
        if (g < 1 or g > 32) {
            std.debug.print("turbonax: convertBank refused: nsg must be 1 to 32\n", .{});
            return error.TurboNaxBadShape;
        }
    }
    const sh = mlx.getShape(w);
    const n_exp = sh[0];
    const n_out = sh[1];
    var w_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w_c);
    try mlx.check(mlx.mlx_contiguous(&w_c, w, false, s));
    var sc_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc_c);
    try mlx.check(mlx.mlx_contiguous(&sc_c, sc, false, s));
    var bi_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bi_c);
    const has_bias = src == .affine8 and bi != null;
    if (has_bias) try mlx.check(mlx.mlx_contiguous(&bi_c, bi.?, false, s));

    const kern = try bankKernel(src);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const q_sh = [_]c_int{ n_exp, n_out, k };
    const s_sh = [_]c_int{ n_exp, n_out };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &q_sh, q_sh.len, .int8));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &s_sh, s_sh.len, .float32));
    const total_rows: c_int = n_exp * n_out;
    const nseg_rr: c_int = @divExact(k, 32);
    const row_nsg: c_int = nsg orelse if (nseg_rr > 36 and k <= 4096)
        @max(@as(c_int, 1), @min(@as(c_int, 8), @divTrunc(@as(c_int, 32768), k * 4)))
    else
        8;
    const tg_threads: c_int = row_nsg * 32;
    const n_tgs: c_int = @divTrunc(total_rows + row_nsg - 1, row_nsg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, n_tgs * tg_threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg_threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", k));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "H", h));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "B", h));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ROW_NSG", row_nsg));
    const invb_bits: u32 = @bitCast(bf64.invSqrt(@intCast(h)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "INVB", @as(c_int, @bitCast(invb_bits))));
    switch (src) {
        .nvfp4 => try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HAS_GS", 0)),
        .mxfp8 => {},
        .affine8 => {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", mlx.mlx_array_dtype(sc_c)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "G", @divExact(k, mlx.getShape(sc)[2])));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HAS_BIAS", @intFromBool(has_bias)));
        },
    }
    const iv = switch (src) {
        .nvfp4 => blk: {
            const ins = [_]mlx.mlx_array{ w_c, sc_c, try dummyGs(), try lib.signTable(k) };
            break :blk mlx.mlx_vector_array_new_data(&ins, ins.len);
        },
        .mxfp8 => blk: {
            const ins = [_]mlx.mlx_array{ w_c, sc_c };
            break :blk mlx.mlx_vector_array_new_data(&ins, ins.len);
        },
        .affine8 => blk: {
            const ins = [_]mlx.mlx_array{ w_c, sc_c, if (has_bias) bi_c else sc_c };
            break :blk mlx.mlx_vector_array_new_data(&ins, ins.len);
        },
    };
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    var out: lib.QuantI8 = .{ .q = mlx.mlx_array_new(), .s = mlx.mlx_array_new() };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.q, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.s, ov, 1));
    return out;
}

pub const Layout = enum { row, block };

const linear_defines = [8][*:0]const u8{
    "#define IS_MXFP8_MODE 0\n#define IS_ROW_MODE 0\n#define USE_ROT_SMEM 0\n",
    "#define IS_MXFP8_MODE 0\n#define IS_ROW_MODE 1\n#define USE_ROT_SMEM 0\n",
    "#define IS_MXFP8_MODE 0\n#define IS_ROW_MODE 2\n#define USE_ROT_SMEM 0\n",
    "#define IS_MXFP8_MODE 0\n#define IS_ROW_MODE 2\n#define USE_ROT_SMEM 1\n",
    "#define IS_MXFP8_MODE 1\n#define IS_ROW_MODE 0\n#define USE_ROT_SMEM 0\n",
    "#define IS_MXFP8_MODE 1\n#define IS_ROW_MODE 1\n#define USE_ROT_SMEM 0\n",
    "#define IS_MXFP8_MODE 1\n#define IS_ROW_MODE 2\n#define USE_ROT_SMEM 0\n",
    "#define IS_MXFP8_MODE 1\n#define IS_ROW_MODE 2\n#define USE_ROT_SMEM 1\n",
};

const linear_names = [8][*:0]const u8{
    "tnx_linear8_to_hint8_v0", "tnx_linear8_to_hint8_v1", "tnx_linear8_to_hint8_v2", "tnx_linear8_to_hint8_v3",
    "tnx_linear8_to_hint8_v4", "tnx_linear8_to_hint8_v5", "tnx_linear8_to_hint8_v6", "tnx_linear8_to_hint8_v7",
};

fn linearKernel(mxfp8: bool, row_flag: c_int, rot_smem: bool) !mlx.mlx_fast_metal_kernel {
    const row_slot: usize = if (row_flag == 2) (if (rot_smem) 3 else 2) else @intCast(row_flag);
    const idx: usize = (if (mxfp8) @as(usize, 4) else 0) + row_slot;
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (linear_kernels[idx]) |k| return k;
    const ins = [_][*:0]const u8{ "W", "S", "BI" };
    const outs = [_][*:0]const u8{ "Q", "WS" };
    const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new(linear_names[idx], iv, ov, sources.convert_linear, linear_defines[idx], true, false);
    if (k.ctx == null) return error.TurboNaxKernelRefused;
    linear_kernels[idx] = k;
    return k;
}

/// The format `convertLinear` writes at K: `.row` the full-row `I8-H<h>-RF` at the largest power-of-two h <= 256
/// dividing K, `.block` the HINT8 format at K (`lib.hint8Format`).
pub fn linearFormat(k: usize, layout: Layout) ?bf64.Format {
    return switch (layout) {
        .row => bf64.Format.hint8Row(k),
        .block => lib.hint8Format(k),
    };
}

/// Why `convertLinear` refuses, or null: `w` [N, K / 4] u32, `scales` [N, K / g] (bf16 or f16 for affine-8, f32 refused; u8
/// ue8m0 with g 32 for MXFP8), `biases` affine-8 only, `scales`' shape and dtype.
pub fn refusalLinear(w: mlx.mlx_array, scales: mlx.mlx_array, biases: ?mlx.mlx_array, group_size: usize, mxfp8: bool, layout: Layout) ?[]const u8 {
    const ws = mlx.getShape(w);
    if (ws.len != 2 or mlx.mlx_array_dtype(w) != .uint32) return "w must be [N, K / 4] u32";
    const cols: usize = @as(usize, @intCast(ws[1])) * 4;
    const fmt = linearFormat(cols, layout) orelse return "K has no HINT8 format";
    const b_eff: usize = if (fmt.scale == .row) @min(cols, fmt.h) else fmt.b;
    const rr: usize = @max(fmt.h, @max(b_eff, 32)) / 32;
    if (rr != 2 and rr != 4 and rr != 8) return "the format's segment must be 64, 128 or 256 wide";
    if (group_size < 16 or (group_size % rr) != 0 or (cols % group_size) != 0) return "the group must divide K, be at least 16 and a multiple of the segment / 32";
    if (mxfp8) {
        if (group_size != 32 or mlx.mlx_array_dtype(scales) != .uint8) return "MXFP8: scales must be u8 ue8m0 with group 32";
        if (biases != null) return "MXFP8 takes no biases";
    } else switch (mlx.mlx_array_dtype(scales)) {
        .bfloat16, .float16 => {},
        .float32 => return "affine-8: f32 scales are outside the retrofit definition (16-bit scales only)",
        else => return "affine-8: scales must be bf16 or f16",
    }
    const ss = mlx.getShape(scales);
    if (ss.len != 2 or ss[0] != ws[0] or @as(usize, @intCast(ss[1])) * group_size != cols) return "scales must be [N, K / g]";
    if (biases) |b| {
        const bs = mlx.getShape(b);
        if (bs.len != 2 or bs[0] != ss[0] or bs[1] != ss[1] or mlx.mlx_array_dtype(b) != mlx.mlx_array_dtype(scales)) return "biases must be scales' shape and dtype";
    }
    return null;
}

/// A linear to `linearFormat(K, layout)`: codes [N, K] int8, scales [N] (row) or block-major [K / b, N] f32 (lazy on
/// `s`; the caller evaluates and frees). Refuses by name (`refusalLinear`).
pub fn convertLinear(w: mlx.mlx_array, scales: mlx.mlx_array, biases: ?mlx.mlx_array, group_size: usize, mxfp8: bool, layout: Layout, s: mlx.mlx_stream) !lib.QuantI8 {
    if (refusalLinear(w, scales, biases, group_size, mxfp8, layout)) |why| {
        std.debug.print("turbonax: convertLinear refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const ws = mlx.getShape(w);
    const rows: usize = @intCast(ws[0]);
    const cols: usize = @as(usize, @intCast(ws[1])) * 4;
    const fmt = linearFormat(cols, layout).?;
    const b_eff: usize = if (fmt.scale == .row) @min(cols, fmt.h) else fmt.b;
    const sg_width: usize = @max(fmt.h, @max(b_eff, 32));
    const has_bias = !mxfp8 and biases != null;

    var w_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w_c);
    try mlx.check(mlx.mlx_contiguous(&w_c, w, false, s));
    var s_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(s_c);
    try mlx.check(mlx.mlx_contiguous(&s_c, scales, false, s));
    var b_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_c);
    if (has_bias) try mlx.check(mlx.mlx_contiguous(&b_c, biases.?, false, s));

    const row_flag: c_int = if (fmt.scale == .row) (if (cols > fmt.h) 2 else 1) else 0;
    const rot_smem = row_flag == 2 and cols <= 4096;
    const kern = try linearKernel(mxfp8, row_flag, rot_smem);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const q_sh = [_]c_int{ @intCast(rows), @intCast(cols) };
    const ws_blk = [_]c_int{ @intCast(cols / b_eff), @intCast(rows) };
    const ws_row = [_]c_int{@intCast(rows)};
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &q_sh, 2, .int8));
    if (row_flag != 0) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &ws_row, 1, .float32)) else try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &ws_blk, 2, .float32));
    const nseg: usize = cols / sg_width;
    const n_tgs: usize = if (row_flag == 2) rows else (rows * nseg + 7) / 8;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @intCast(n_tgs * 256), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", if (mxfp8) .uint8 else mlx.mlx_array_dtype(scales)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N", @intCast(rows)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", @intCast(cols)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "G", @intCast(group_size)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "H", @intCast(fmt.h)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "B", @intCast(b_eff)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HAS_BIAS", @intFromBool(has_bias)));
    const invb_bits: u32 = if (fmt.h == 0) 0 else @bitCast(bf64.invSqrt(fmt.h));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "INVB", @bitCast(invb_bits)));
    const ins = [_]mlx.mlx_array{ w_c, s_c, if (has_bias) b_c else s_c };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    var out: lib.QuantI8 = .{ .q = mlx.mlx_array_new(), .s = mlx.mlx_array_new() };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.q, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.s, ov, 1));
    return out;
}
