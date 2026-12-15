//! Native HINT8 decode GEMV (`M = 1..16`), Hadamard vector rotation, small-M quantizer (`M = 1..64`), and
//! narrow INT8xINT8 NAX GEMM (`BM x BN`):
//!   - `rotateHint8*`: `x [M, K]` -> `x_rot [M, K]` via `splitmix64` signs + radix-2 FWHT (`invSqrt(H_BLK)`).
//!   - `gemvHint8*`: unquantized-activation W8A16 decode GEMV (`M = 1..16`, single and Multi3) streaming
//!     coalesced `uint4` loads of `wq [N, K]` int8 with `ws` (`[K / B, N]` or `[N]` f32).
//!   - `quantizeActSmallM` + `gemmI8Narrow*`: fused small-M H=256 quantizer and `BM x BN` (`BM = 16|32|64`,
//!     `BN = 32|64|128`, `NSG = 2|4`) INT8xINT8 NAX GEMM for `M = 1..64` over RF and row-major B256F scales.
//!
//! Imports from the consumer's `sdk`: `mlx`, `mlx_device`.

const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const bf64 = @import("w8a8_block_f64.zig");
const lib = @import("../root.zig");

pub const SOURCE = @embedFile("hint8_gemv.metal");
pub const HEADER = @embedFile("../mpp.metal");
pub const NARROW_SOURCE = @embedFile("hint8_nax_narrow.metal");
pub const suite = @import("hint8_gemv_test.zig");

pub const max_m: c_int = 16;
pub const narrow_max_m: c_int = 64;
pub const narrow_nsg: c_int = 4;
const max_k = lib.max_k;

var g_gemv_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_gemv_fast_mode_atomic: std.atomic.Value(i8) = std.atomic.Value(i8).init(-1);
var rot_kernels: [3]?mlx.mlx_fast_metal_kernel = .{ null, null, null };
var gemv_kernels: [8]?mlx.mlx_fast_metal_kernel = @splat(null);
var gemv_fast_kernels: [8]?mlx.mlx_fast_metal_kernel = @splat(null);
var narrow_gemm_kernels: [36]?mlx.mlx_fast_metal_kernel = @splat(null);
var narrow_gemm_m3_kernels: [36]?mlx.mlx_fast_metal_kernel = @splat(null);
var narrow_quant_kernels: [4]?mlx.mlx_fast_metal_kernel = .{ null, null, null, null };

const RotCfgKey = struct {
    m: c_int,
    k: c_int,
    h_blk: c_int,
    invb: u32,
    out_dt: mlx.mlx_dtype,
};
const GemvCfgKey = struct {
    multi3: bool,
    m: c_int,
    n: c_int,
    b_blk: c_int,
    eff_nsg: c_int,
    eff_rpt: c_int,
    n0: c_int,
    n01: c_int,
    x_dt: mlx.mlx_dtype,
    out_dt: mlx.mlx_dtype,
};
var g_rot_cfgs: std.AutoHashMapUnmanaged(RotCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_gemv_cfgs: std.AutoHashMapUnmanaged(GemvCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};

fn applyKernel1Cached(
    kern: mlx.mlx_fast_metal_kernel,
    ins: []const mlx.mlx_array,
    cfg: mlx.mlx_fast_metal_kernel_config,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

const IntTArg = struct { name: [*:0]const u8, val: c_int };
const DtTArg = struct { name: [*:0]const u8, val: mlx.mlx_dtype };

fn newKernelWithDefines(
    name: [*:0]const u8,
    ins: []const [*:0]const u8,
    outs: []const [*:0]const u8,
    defs: []const u8,
    base_src: []const u8,
    header: [*:0]const u8,
) !mlx.mlx_fast_metal_kernel {
    const a = std.heap.c_allocator;
    const buf = try a.allocSentinel(u8, defs.len + base_src.len, 0);
    defer a.free(buf);
    @memcpy(buf[0..defs.len], defs);
    @memcpy(buf[defs.len..], base_src);
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const kern = mlx.mlx_fast_metal_kernel_new(name, iv, ov, buf.ptr, header, true, false);
    if (kern.ctx == null) return error.TurboNaxKernelRefused;
    return kern;
}

fn applyKernel(
    comptime n_out: usize,
    kern: mlx.mlx_fast_metal_kernel,
    ins: []const mlx.mlx_array,
    out_shapes: [n_out][]const c_int,
    out_dts: [n_out]mlx.mlx_dtype,
    grid: [3]c_int,
    tg: [3]c_int,
    int_targs: []const IntTArg,
    dt_targs: []const DtTArg,
    s: mlx.mlx_stream,
) ![n_out]mlx.mlx_array {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    inline for (0..n_out) |i| {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, out_shapes[i].ptr, out_shapes[i].len, out_dts[i]));
    }
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid[0], grid[1], grid[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg[0], tg[1], tg[2]));
    for (int_targs) |ta| {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, ta.name, ta.val));
    }
    for (dt_targs) |ta| {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, ta.name, ta.val));
    }
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    var res: [n_out]mlx.mlx_array = undefined;
    var count: usize = 0;
    errdefer for (0..count) |i| {
        _ = mlx.mlx_array_free(res[i]);
    };
    inline for (0..n_out) |i| {
        res[i] = mlx.mlx_array_new();
        var freed = false;
        errdefer if (!freed) {
            _ = mlx.mlx_array_free(res[i]);
        };
        try mlx.check(mlx.mlx_vector_array_get(&res[i], ov, @intCast(i)));
        freed = true;
        count += 1;
    }
    return res;
}

fn applyKernel1(
    kern: mlx.mlx_fast_metal_kernel,
    ins: []const mlx.mlx_array,
    osh: []const c_int,
    out_dt: mlx.mlx_dtype,
    grid: [3]c_int,
    tg: [3]c_int,
    int_targs: []const IntTArg,
    dt_targs: []const DtTArg,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return (try applyKernel(1, kern, ins, .{osh}, .{out_dt}, grid, tg, int_targs, dt_targs, s))[0];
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
    if (rot_kernels[idx]) |kern| return kern;
    const names = [3][*:0]const u8{ "tnx_hint8_rot_bf16", "tnx_hint8_rot_f16", "tnx_hint8_rot_f32" };
    const kern = try newKernelWithDefines(names[idx], &.{"x"}, &.{"x_rot"}, "#define HINT8_STEP 1\n", SOURCE, "");
    rot_kernels[idx] = kern;
    return kern;
}

fn gemvKernel(multi3: bool, is_row: bool, nsg: c_int) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const slot_idx: usize =
        (@as(usize, @intFromBool(multi3)) << 2) |
        (@as(usize, @intFromBool(is_row)) << 1) |
        @as(usize, @intFromBool(nsg == 2));
    if (gemv_kernels[slot_idx]) |kern| return kern;
    const names = [8][*:0]const u8{
        "tnx_hint8_gemv_blk_nsg4",
        "tnx_hint8_gemv_blk_nsg2",
        "tnx_hint8_gemv_row_nsg4",
        "tnx_hint8_gemv_row_nsg2",
        "tnx_hint8_gemv_m3_blk_nsg4",
        "tnx_hint8_gemv_m3_blk_nsg2",
        "tnx_hint8_gemv_m3_row_nsg4",
        "tnx_hint8_gemv_m3_row_nsg2",
    };
    const step: u8 = if (multi3) 5 else 2;
    var def_buf: [128]u8 = undefined;
    const defs = std.fmt.bufPrint(
        &def_buf,
        "#define HINT8_STEP {d}\n#define IS_ROW_MODE {d}\n#define GEMV_NSG {d}\n",
        .{ step, @intFromBool(is_row), nsg },
    ) catch unreachable;
    const ins: []const [*:0]const u8 = if (multi3)
        &.{ "x0", "x1", "x2", "wq", "ws" }
    else
        &.{ "x_rot", "wq", "ws" };
    const kern = try newKernelWithDefines(names[slot_idx], ins, &.{"y"}, defs, SOURCE, "");
    gemv_kernels[slot_idx] = kern;
    return kern;
}

/// Clears cached `TNX_H8_GEMV_FAST` env mode so unit tests calling `setenv` take effect immediately.
pub fn reloadGemvFastEnv() void {
    g_gemv_fast_mode_atomic.store(-1, .monotonic);
}

fn envGemvFastMode() u8 {
    const cached = g_gemv_fast_mode_atomic.load(.monotonic);
    if (cached >= 0) return @intCast(cached);
    const val: u8 = if (std.c.getenv("TNX_H8_GEMV_FAST")) |raw| blk_m: {
        const parsed = std.fmt.parseInt(u8, std.mem.sliceTo(raw, 0), 10) catch 0;
        break :blk_m if (parsed >= 1 and parsed <= 5) parsed else 0;
    } else 0;
    g_gemv_fast_mode_atomic.store(@intCast(val), .monotonic);
    return val;
}

fn resolveGemvFastMode(raw_mode: u8, m: c_int, n: c_int, k: c_int, from_env: bool) u8 {
    if (raw_mode == 0) return 0;
    if (raw_mode == 5) {
        if (n >= 65536) {
            if (from_env and k < 2048) return 0;
            return if (m <= 6) 1 else 0;
        }
        if (m >= 2 and m <= 8 and n >= 512 and k >= 512 and @rem(k, 256) == 0) return 5;
        if (from_env and (n < 2048 or k < 2048)) return 0;
        if (m == 1) return 3;
        return 0;
    }
    if (from_env and (m < 1 or m > 8 or n < 2048 or k < 2048)) return 0;
    if (raw_mode != 4) return raw_mode;
    if (n >= 65536 and m <= 6) return 1;
    if (m == 1 and n < 65536) return 3;
    return 0;
}

fn gemvFastKernel(is_row: bool, fast_mode: u8) !mlx.mlx_fast_metal_kernel {
    const mode_idx: usize = switch (fast_mode) {
        1 => 0,
        2 => 1,
        3 => 2,
        5 => 3,
        else => return error.TurboNaxBadShape,
    };
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const slot_idx: usize = (@as(usize, @intFromBool(is_row)) * 4) + mode_idx;
    if (gemv_fast_kernels[slot_idx]) |kern| return kern;
    const names = [8][*:0]const u8{
        "tnx_hint8_gemv_blk_fast1",
        "tnx_hint8_gemv_blk_fast2",
        "tnx_hint8_gemv_blk_fast3",
        "tnx_hint8_gemv_blk_fast5",
        "tnx_hint8_gemv_row_fast1",
        "tnx_hint8_gemv_row_fast2",
        "tnx_hint8_gemv_row_fast3",
        "tnx_hint8_gemv_row_fast5",
    };
    const nsg_v: c_int = switch (fast_mode) {
        2 => 8,
        else => 4,
    };
    const rpt_v: c_int = switch (fast_mode) {
        1, 2 => 2,
        else => 1,
    };
    const pair_v: c_int = if (fast_mode == 3) 1 else 0;
    const smem_x_v: c_int = if (fast_mode == 5) 1 else 0;
    var def_buf: [224]u8 = undefined;
    const defs = std.fmt.bufPrint(
        &def_buf,
        "#define HINT8_STEP 2\n#define IS_ROW_MODE {d}\n#define GEMV_NSG {d}\n#define GEMV_RPT {d}\n#define GEMV_PAIR {d}\n#define GEMV_SMEM_X {d}\n",
        .{ @intFromBool(is_row), nsg_v, rpt_v, pair_v, smem_x_v },
    ) catch unreachable;
    const kern = try newKernelWithDefines(names[slot_idx], &.{ "x_rot", "wq", "ws" }, &.{"y"}, defs, SOURCE, "");
    gemv_fast_kernels[slot_idx] = kern;
    return kern;
}

/// Selects the narrow GEMM M-tile (`BM`) for `(m, n, bn, nsg)`: `BM=16` for `M <= 16`, `BM=32` for `M = 17..32`,
/// and `BM=64` for `M = 33..64`. The tile depends on M alone. `RF` output is the same at every tile (int32 sums);
/// `B256F` folds NSG slices apart at `BM=16` and one block after another at `BM=32/64`, so its bits at M 17..32 differ
/// from the `BM=16` kernel's.
pub fn selectNarrowBmFor(m: c_int, _: c_int, _: c_int, _: c_int) c_int {
    if (m <= 16) return 16;
    if (m <= 32) return 32;
    return 64;
}

fn narrowGemmKernelWithMulti3(multi3: bool, is_block: bool, bm: c_int, bn: c_int, nsg: c_int) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const bm_idx: usize = if (bm == 64) 2 else if (bm == 32) 1 else 0;
    const bn_idx: usize = if (bn == 128) 2 else if (bn == 32) 1 else 0;
    const slot_idx: usize =
        (bm_idx * 12) +
        (@as(usize, @intFromBool(is_block)) * 6) +
        (bn_idx * 2) +
        @as(usize, @intFromBool(nsg == 2));
    const table = if (multi3) &narrow_gemm_m3_kernels else &narrow_gemm_kernels;
    if (table[slot_idx]) |kern| return kern;
    var name_buf: [64]u8 = undefined;
    const name_s = std.fmt.bufPrint(
        &name_buf,
        "tnx_gemm_i8_narrow{s}_{s}_bm{d}_bn{d}_sg{d}",
        .{
            if (multi3) "_m3" else "",
            if (is_block) "b256f" else "rf",
            bm,
            bn,
            nsg,
        },
    ) catch unreachable;
    name_buf[name_s.len] = 0;
    const name: [*:0]const u8 = name_buf[0..name_s.len :0];
    const op: u8 = if (multi3) 3 else 1;
    var def_buf: [160]u8 = undefined;
    const defs = std.fmt.bufPrint(
        &def_buf,
        "#define NARROW_OP {d}\n#define IS_BLOCK {d}\n#define BM {d}\n#define BN {d}\n#define NSG {d}\n",
        .{ op, @intFromBool(is_block), bm, bn, nsg },
    ) catch unreachable;
    const ins: []const [*:0]const u8 = if (multi3)
        &.{ "xq0", "xs0", "xq1", "xs1", "xq2", "xs2", "wq", "ws" }
    else
        &.{ "xq", "wq", "xs", "ws" };
    const kern = try newKernelWithDefines(name, ins, &.{"y"}, defs, NARROW_SOURCE, HEADER);
    table[slot_idx] = kern;
    return kern;
}

fn narrowQuantKernel(is_block: bool, f32_in: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    const slot_idx: usize = (@as(usize, @intFromBool(is_block)) << 1) | @as(usize, @intFromBool(f32_in));
    if (narrow_quant_kernels[slot_idx]) |kern| return kern;
    const names = [4][*:0]const u8{
        "tnx_quant_smallm_rf_bf16",
        "tnx_quant_smallm_rf_f32",
        "tnx_quant_smallm_b256f_bf16",
        "tnx_quant_smallm_b256f_f32",
    };
    var def_buf: [96]u8 = undefined;
    const defs = std.fmt.bufPrint(&def_buf, "#define NARROW_OP 2\n#define IS_BLOCK {d}\n#define IN_F32 {d}\n", .{ @intFromBool(is_block), @intFromBool(f32_in) }) catch unreachable;
    const kern = try newKernelWithDefines(names[slot_idx], &.{"x"}, &.{ "xq", "xs" }, defs, NARROW_SOURCE, "");
    narrow_quant_kernels[slot_idx] = kern;
    return kern;
}

// ── Refusals ──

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
    if (@divTrunc(@as(i64, n) + 7, 8) * 128 > std.math.maxInt(c_int)) return "the grid is too large";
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

/// Why `gemvHint8PreRotatedWithOptsNsg` refuses a call, or null when it takes it.
pub fn refusalPreRotatedNsg(x_rot: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, nsg: c_int) ?[]const u8 {
    if (nsg != 2 and nsg != 4) return "NSG must be 2 or 4";
    return refusalPreRotated(x_rot, wq, ws, out);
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

/// Why `gemvHint8Multi3PreRotatedWithOptsNsg` refuses a call, or null when it takes it.
pub fn refusalPreRotatedMulti3Nsg(
    x0: mlx.mlx_array,
    x1: mlx.mlx_array,
    x2: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    n0: c_int,
    n01: c_int,
    out: mlx.mlx_dtype,
    nsg: c_int,
) ?[]const u8 {
    if (nsg != 2 and nsg != 4) return "NSG must be 2 or 4";
    return refusalPreRotatedMulti3(x0, x1, x2, wq, ws, n0, n01, out);
}
fn refusalRotateHint8(x: mlx.mlx_array, h_blk: c_int) ?[]const u8 {
    const xs = mlx.getShape(x);
    if (xs.len != 2) return "x must be [M, K]";
    if (xs[0] < 1) return "M must be at least 1";
    if (h_blk != 64 and h_blk != 128 and h_blk != 256) return "HINT8 block size must be 64, 128 or 256";
    if (xs[1] < h_blk or @rem(xs[1], h_blk) != 0 or xs[1] > max_k) return "K must be a multiple of h_blk up to 65536";
    const xdt = mlx.mlx_array_dtype(x);
    if (xdt != .bfloat16 and xdt != .float16 and xdt != .float32) return "x must be bf16, f16 or f32";
    return null;
}

// ── Vector Hadamard Rotation & W8A16 Decode GEMV ──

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

/// Pre-rotates `x [M, K]` (bf16 or f32) -> `x_rot [M, K]` in `out_dt` so shared-input projections rotate once.
pub fn rotateHint8XWithDtype(x: mlx.mlx_array, out_dt: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    if (refusalRotate(x)) |why| {
        std.debug.print("turbonax: rotateHint8X refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    if (out_dt != .bfloat16 and out_dt != .float16 and out_dt != .float32) return error.TurboNaxBadShape;
    const xs = mlx.getShape(x);
    const f = bf64.Format.hint8(@intCast(xs[1])).?;
    return rotateX(x, xs[0], xs[1], @intCast(f.h), out_dt, s);
}

/// Pre-rotates `x [M, K]` (bf16 or f32) -> `x_rot [M, K]` (bf16) so shared-input projections rotate once.
pub fn rotateHint8X(x: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    return rotateHint8XWithDtype(x, .bfloat16, s);
}

fn rotateX(x: mlx.mlx_array, m: c_int, k: c_int, h_blk: c_int, out_dt: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    const kern = try rotKernel(mlx.mlx_array_dtype(x));
    const nb = @divExact(k, h_blk);
    const invb: u32 = @bitCast(bf64.invSqrt(@intCast(h_blk)));
    const key = RotCfgKey{ .m = m, .k = k, .h_blk = h_blk, .invb = invb, .out_dt = out_dt };
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    const cfg = g_rot_cfgs.get(key) orelse blk_c: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ m, k }, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divTrunc(nb + 3, 4) * 128, m, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "H_BLK", h_blk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INVB", @bitCast(invb)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OT", out_dt));
        try g_rot_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_c c;
    };
    _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    return applyKernel1Cached(kern, &.{x}, cfg, s);
}

/// The GEMV's inner block B_BLK: the format's block, except on row-scaled weights with a 256 block at M >= 4, where
/// 128 (8 lanes a row, 4 rows a SIMD group) keeps more rows in flight. B_BLK sets how a row's K is split over lanes, so
/// one row's f32 sum, and so its output bits, can differ between M <= 3 and M >= 4 on those weights. `hint8_decode`'s
/// row-scaled GEMVs take the same rule.
pub fn resolveRowBBlk(f: bf64.Format, m: c_int, k: c_int, is_row: bool) c_int {
    const default_b: c_int = @intCast(f.h);
    if (!is_row) return default_b;
    if (m >= 4 and default_b == 256 and @rem(k, 128) == 0) return 128;
    return default_b;
}

fn runGemvCommonWithFastMode(
    multi3: bool,
    ins: []const mlx.mlx_array,
    m: c_int,
    n: c_int,
    k: c_int,
    nsg: c_int,
    n0: c_int,
    n01: c_int,
    x_dt: mlx.mlx_dtype,
    out_dt: mlx.mlx_dtype,
    is_row: bool,
    fast_mode_override: ?u8,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const f = bf64.Format.hint8(@intCast(k)).?;
    const b_blk = resolveRowBBlk(f, m, k, is_row);
    const from_env = (fast_mode_override == null);
    const raw_fast_mode: u8 = if (fast_mode_override) |ov|
        (if (!multi3 and ov >= 1 and ov <= 5) ov else 0)
    else blk_fm: {
        if (multi3 or m < 1 or m > 8) break :blk_fm 0;
        break :blk_fm envGemvFastMode();
    };
    const fast_mode: u8 = resolveGemvFastMode(raw_fast_mode, m, n, k, from_env);
    const eff_nsg: c_int = switch (fast_mode) {
        1, 3, 5 => 4,
        2 => 8,
        else => nsg,
    };
    const eff_rpt: c_int = switch (fast_mode) {
        1, 2 => 2,
        else => 1,
    };
    const kern = if (fast_mode != 0)
        try gemvFastKernel(is_row, fast_mode)
    else
        try gemvKernel(multi3, is_row, nsg);
    const lpr = @divExact(b_blk, 16);
    const bn = eff_nsg * @divExact(32, lpr) * eff_rpt;
    const tg_x = eff_nsg * 32;
    const grid_x: i64 = @divTrunc(@as(i64, n) + bn - 1, bn) * tg_x;
    if (grid_x > std.math.maxInt(c_int)) return error.TurboNaxBadShape;
    const key = GemvCfgKey{
        .multi3 = multi3,
        .m = m,
        .n = n,
        .b_blk = b_blk,
        .eff_nsg = eff_nsg,
        .eff_rpt = eff_rpt,
        .n0 = if (multi3) n0 else 0,
        .n01 = if (multi3) n01 else 0,
        .x_dt = x_dt,
        .out_dt = out_dt,
    };
    _ = std.c.pthread_mutex_lock(&g_gemv_mu);
    const cfg = g_gemv_cfgs.get(key) orelse blk_c: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ m, n }, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @intCast(grid_x), 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg_x, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM", m));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "B_BLK", b_blk));
        if (multi3) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N0", n0));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N01", n01));
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", x_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "TY", out_dt));
        try g_gemv_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_c c;
    };
    _ = std.c.pthread_mutex_unlock(&g_gemv_mu);
    return applyKernel1Cached(kern, ins, cfg, s);
}

fn runGemvCommon(
    multi3: bool,
    ins: []const mlx.mlx_array,
    m: c_int,
    n: c_int,
    k: c_int,
    nsg: c_int,
    n0: c_int,
    n01: c_int,
    x_dt: mlx.mlx_dtype,
    out_dt: mlx.mlx_dtype,
    is_row: bool,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return runGemvCommonWithFastMode(multi3, ins, m, n, k, nsg, n0, n01, x_dt, out_dt, is_row, null, s);
}

/// Native HINT8 decode GEMV consuming pre-rotated `x_rot [M, K]` (bf16 or f32) with explicit `fast_mode`
/// (`0` = default `NSG`, `1` = `ROWS_SG=4, NSG=4`, `2` = `ROWS_SG=4, NSG=8`, `3` = `ROWS_SG=2, NSG=4` paired prefetch,
/// `4` = auto-scoped, `5` = `GEMV_SMEM_X` 2-block prefetch + cooperative threadgroup `x_smem` for `2<=M<=8, N>=512, K>=512`).
pub fn gemvHint8PreRotatedWithFastMode(x_rot: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, nsg: c_int, fast_mode: u8, s: mlx.mlx_stream) !mlx.mlx_array {
    if (fast_mode > 5) return error.TurboNaxBadShape;
    if (refusalPreRotatedNsg(x_rot, wq, ws, out, nsg)) |why| {
        std.debug.print("turbonax: gemvHint8PreRotated refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const xs = mlx.getShape(x_rot);
    const wqs = mlx.getShape(wq);
    return runGemvCommonWithFastMode(false, &.{ x_rot, wq, ws }, xs[0], wqs[0], xs[1], nsg, 0, 0, mlx.mlx_array_dtype(x_rot), out, mlx.getShape(ws).len == 1, fast_mode, s);
}

/// Native HINT8 decode GEMV consuming pre-rotated `x_rot [M, K]` (bf16 or f32) with explicit `NSG` (`2` or `4`;
/// `refusalPreRotatedNsg` refuses any other value).
pub fn gemvHint8PreRotatedWithOptsNsg(x_rot: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, nsg: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    if (refusalPreRotatedNsg(x_rot, wq, ws, out, nsg)) |why| {
        std.debug.print("turbonax: gemvHint8PreRotated refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const xs = mlx.getShape(x_rot);
    const wqs = mlx.getShape(wq);
    return runGemvCommon(false, &.{ x_rot, wq, ws }, xs[0], wqs[0], xs[1], nsg, 0, 0, mlx.mlx_array_dtype(x_rot), out, mlx.getShape(ws).len == 1, s);
}

/// Native HINT8 decode GEMV consuming pre-rotated `x_rot [M, K]` (bf16 or f32) from `rotateHint8X`.
pub fn gemvHint8PreRotated(x_rot: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    return gemvHint8PreRotatedWithOptsNsg(x_rot, wq, ws, out, 4, s);
}

/// Native HINT8 decode GEMV (`M = 1..16`): rotates `x [M, K]` (bf16 or f32) via `rotateHint8X`, which rounds `x_rot`
/// to bf16 (an f32 `x` loses precision there), and streams `wq [N, K]` int8 + `ws` (`[K / B, N]` or `[N]`) f32;
/// `out` bf16, f16 or f32.
pub fn gemvHint8(x: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    if (refusal(x, wq, ws, out)) |why| {
        std.debug.print("turbonax: gemvHint8 refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const x_rot = try rotateHint8XWithDtype(x, .bfloat16, s);
    defer _ = mlx.mlx_array_free(x_rot);
    return gemvHint8PreRotated(x_rot, wq, ws, out, s);
}

/// Multi-input pre-rotated HINT8 GEMV reading `x0` for rows `[0, n0)`, `x1` for `[n0, n01)`, `x2` for `[n01, N)`
/// with explicit `NSG` (`2` or `4`; `refusalPreRotatedMulti3Nsg` refuses any other value).
pub fn gemvHint8Multi3PreRotatedWithOptsNsg(
    x0: mlx.mlx_array,
    x1: mlx.mlx_array,
    x2: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    n0: c_int,
    n01: c_int,
    out: mlx.mlx_dtype,
    nsg: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (refusalPreRotatedMulti3Nsg(x0, x1, x2, wq, ws, n0, n01, out, nsg)) |why| {
        std.debug.print("turbonax: gemvHint8Multi3PreRotatedWithOptsNsg refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const xs = mlx.getShape(x0);
    const wqs = mlx.getShape(wq);
    return runGemvCommon(true, &.{ x0, x1, x2, wq, ws }, xs[0], wqs[0], xs[1], nsg, n0, n01, mlx.mlx_array_dtype(x0), out, mlx.getShape(ws).len == 1, s);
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
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return gemvHint8Multi3PreRotatedWithOptsNsg(x0, x1, x2, wq, ws, n0, n01, out, 4, s);
}

// ── M = 1..64 NAX Narrow INT8xINT8 (`gemmI8Narrow`) & Small-M Quantizer (`quantizeActSmallM`) ──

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
    if (m < 1 or m > narrow_max_m) return "M must be 1 to 64";
    if (k < 256 or @rem(k, 256) != 0 or k > max_k) return "K must be a multiple of 256 from 256 to 65536";
    const xdt = mlx.mlx_array_dtype(x);
    if (xdt != .bfloat16 and xdt != .float32) return "x must be bf16 or f32";
    return null;
}

/// Fused single-pass H=256 activation rotation + quantization for `M <= 64` (`x` `[M, K]` bf16 or f32 ->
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
    const nsg_q: c_int = if (nb <= 16) nb else 16;
    const kern = try narrowQuantKernel(block_scaled, mlx.mlx_array_dtype(x) == .float32);
    const qsh = [_]c_int{ m, k };
    const ssh_blk = [_]c_int{ m, nb };
    const ssh_row = [_]c_int{m};
    const int_targs = [_]IntTArg{
        .{ .name = "K", .val = k },
        .{ .name = "NSG_Q", .val = nsg_q },
    };
    const res = try applyKernel(
        2,
        kern,
        &.{x},
        .{ &qsh, if (block_scaled) &ssh_blk else &ssh_row },
        .{ .int8, .float32 },
        if (block_scaled) .{ nb * 32, m, 1 } else .{ m * nsg_q * 32, 1, 1 },
        if (block_scaled) .{ 32, 1, 1 } else .{ nsg_q * 32, 1, 1 },
        if (block_scaled) &[_]IntTArg{} else &int_targs,
        &.{},
        s,
    );
    return .{ .q = res[0], .s = res[1] };
}

/// Why `gemmI8NarrowWithOpts` refuses a call, or null when it takes it.
pub fn refusalGemmI8NarrowWithOpts(xq: mlx.mlx_array, xs: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, bn: c_int, nsg: c_int) ?[]const u8 {
    if (bn != 32 and bn != 64 and bn != 128) return "BN must be 32, 64, or 128";
    if (nsg != 2 and nsg != 4) return "NSG must be 2 or 4";
    const xqs = mlx.getShape(xq);
    const wqs = mlx.getShape(wq);
    if (xqs.len != 2 or wqs.len != 2 or xqs[1] != wqs[1]) return "xq and wq must be [M, K] and [N, K]";
    const m = xqs[0];
    const n = wqs[0];
    const k = xqs[1];
    if (m < 1 or m > narrow_max_m) return "M must be 1 to 64";
    const bm = selectNarrowBmFor(m, n, bn, nsg);
    if (bn == 128 and nsg > 2 and bm == 16) return "BN=128 requires NSG == 2";
    if (bm == 16) {
        if (n < bn or @rem(n, bn) != 0) return "N must be a positive multiple of BN";
    } else {
        if (n < bn or (@rem(n, bn) != 0 and (bn != 128 or @rem(n, 64) != 0))) {
            return "N must be a positive multiple of BN (or 64 when BN=128 and M>16)";
        }
    }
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
    const eff_nsg: c_int = if (bm == 64 and bn == 128) 4 else nsg;
    const tm: i64 = @divTrunc(m + bm - 1, bm);
    const tn: i64 = if (bm == 16) @divExact(n, bn) else @divTrunc(@as(i64, n) + bn - 1, bn);
    if (tm * tn * @as(i64, eff_nsg) * 32 > std.math.maxInt(c_int)) return "the grid is too large";
    return null;
}

/// Narrow M=1..64 INT8xINT8 NAX GEMM (`BM x BN`, `BM=16` for `M<=16`, `BM=32` for `M=17..32`, `BM=64` for `M=33..64`;
/// `BN = 32|64|128`, `NSG = 2|4`): supports RF (`xs [M]`, `ws [N]`) and row-major B256F (`xs [M, K/256]`, `ws [N, K/256]`).
/// `BN=128` requires `NSG=2` when `BM=16` and promotes to `NSG=4` at `BM=64`. `K % 256 == 0`, `N >= BN` with `N % BN == 0`
/// (or `N % 64 == 0` when `BN=128` and `M > 16`). Caller frees the returned `[M, N]` array.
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
    const bm = selectNarrowBmFor(m, n, bn, nsg);
    const eff_nsg: c_int = if (bm == 64 and bn == 128) 4 else nsg;
    const kern = try narrowGemmKernelWithMulti3(false, is_block, bm, bn, eff_nsg);
    const tm: c_int = @divTrunc(m + bm - 1, bm);
    const tn: c_int = if (bm == 16) @divExact(n, bn) else @intCast(@divTrunc(@as(i64, n) + bn - 1, bn));
    return applyKernel1(
        kern,
        &.{ xq, wq, xs, ws },
        &.{ m, n },
        out,
        .{ tm * tn * eff_nsg * 32, 1, 1 },
        .{ eff_nsg * 32, 1, 1 },
        &.{},
        &.{.{ .name = "T", .val = out }},
        s,
    );
}

/// Narrow M=1..64 INT8xINT8 NAX GEMM (`BM x 64`, 4 SGs/TG):
/// supports RF (`xs [M]`, `ws [N]`) and B256F (`xs [M, K/256]`, `ws [N, K/256]`).
/// `M` bounds-checked in registers at `BM=16` and by edge guards at `BM=32/64`, `K % 256 == 0`, `N % 64 == 0`.
/// Caller frees the returned `[M, N]` array.
pub fn gemmI8Narrow(xq: mlx.mlx_array, xs: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    return gemmI8NarrowWithOpts(xq, xs, wq, ws, out, 64, narrow_nsg, s);
}

/// Why `gemmI8NarrowMulti3WithOpts` refuses a call, or null when it takes it.
pub fn refusalGemmI8NarrowMulti3WithOpts(
    xq0: mlx.mlx_array,
    xs0: mlx.mlx_array,
    xq1: mlx.mlx_array,
    xs1: mlx.mlx_array,
    xq2: mlx.mlx_array,
    xs2: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    n0: c_int,
    n01: c_int,
    out: mlx.mlx_dtype,
    bn: c_int,
    nsg: c_int,
) ?[]const u8 {
    if (refusalGemmI8NarrowWithOpts(xq0, xs0, wq, ws, out, bn, nsg)) |why| return why;
    const x0s = mlx.getShape(xq0);
    const xs0s = mlx.getShape(xs0);
    for ([_]mlx.mlx_array{ xq1, xq2 }) |xq_i| {
        if (mlx.mlx_array_dtype(xq_i) != .int8) return "xq1/xq2 must be int8";
        if (!std.mem.eql(c_int, x0s, mlx.getShape(xq_i))) return "xq0/xq1/xq2 must have identical shape";
    }
    for ([_]mlx.mlx_array{ xs1, xs2 }) |xs_i| {
        if (mlx.mlx_array_dtype(xs_i) != .float32) return "xs1/xs2 must be f32";
        if (!std.mem.eql(c_int, xs0s, mlx.getShape(xs_i))) return "xs0/xs1/xs2 must have identical shape";
    }
    const n = mlx.getShape(wq)[0];
    if (n0 <= 0 or n01 <= n0 or n01 >= n) return "multi3 split points must satisfy 0 < n0 < n01 < N";
    if (@rem(n0, bn) != 0 or @rem(n01, bn) != 0) return "multi3 split points n0 and n01 must be multiples of BN";
    return null;
}

/// Why `gemmI8NarrowMulti3` refuses a call, or null when it takes it.
pub fn refusalGemmI8NarrowMulti3(
    xq0: mlx.mlx_array,
    xs0: mlx.mlx_array,
    xq1: mlx.mlx_array,
    xs1: mlx.mlx_array,
    xq2: mlx.mlx_array,
    xs2: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    n0: c_int,
    n01: c_int,
    out: mlx.mlx_dtype,
) ?[]const u8 {
    return refusalGemmI8NarrowMulti3WithOpts(xq0, xs0, xq1, xs1, xq2, xs2, wq, ws, n0, n01, out, 64, narrow_nsg);
}

/// Multi-input narrow M=1..64 INT8xINT8 NAX GEMM (`BM x BN`, `BN = 32|64|128`, `NSG = 2|4`) reading `(xq0, xs0)`
/// for columns `[0, n0)`, `(xq1, xs1)` for `[n0, n01)`, and `(xq2, xs2)` for `[n01, N)` in one launch.
/// Split points must satisfy `0 < n0 < n01 < N` and be multiples of `BN`. Caller frees the returned `[M, N]` array.
pub fn gemmI8NarrowMulti3WithOpts(
    xq0: mlx.mlx_array,
    xs0: mlx.mlx_array,
    xq1: mlx.mlx_array,
    xs1: mlx.mlx_array,
    xq2: mlx.mlx_array,
    xs2: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    n0: c_int,
    n01: c_int,
    out: mlx.mlx_dtype,
    bn: c_int,
    nsg: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (refusalGemmI8NarrowMulti3WithOpts(xq0, xs0, xq1, xs1, xq2, xs2, wq, ws, n0, n01, out, bn, nsg)) |why| {
        std.debug.print("turbonax: gemmI8NarrowMulti3 refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const xqs = mlx.getShape(xq0);
    const wqs = mlx.getShape(wq);
    const m = xqs[0];
    const n = wqs[0];
    const is_block = (mlx.getShape(xs0).len == 2);
    const bm = selectNarrowBmFor(m, n, bn, nsg);
    const eff_nsg: c_int = if (bm == 64 and bn == 128) 4 else nsg;
    const kern = try narrowGemmKernelWithMulti3(true, is_block, bm, bn, eff_nsg);
    const tm: c_int = @divTrunc(m + bm - 1, bm);
    const tn: c_int = if (bm == 16) @divExact(n, bn) else @intCast(@divTrunc(@as(i64, n) + bn - 1, bn));
    return applyKernel1(
        kern,
        &.{ xq0, xs0, xq1, xs1, xq2, xs2, wq, ws },
        &.{ m, n },
        out,
        .{ tm * tn * eff_nsg * 32, 1, 1 },
        .{ eff_nsg * 32, 1, 1 },
        &.{ .{ .name = "N0", .val = n0 }, .{ .name = "N01", .val = n01 } },
        &.{.{ .name = "T", .val = out }},
        s,
    );
}

/// Multi-input narrow M=1..64 INT8xINT8 NAX GEMM (`BM x 64`, 4 SGs/TG) reading `(xq0, xs0)` for `[0, n0)`,
/// `(xq1, xs1)` for `[n0, n01)`, and `(xq2, xs2)` for `[n01, N)` in one launch.
pub fn gemmI8NarrowMulti3(
    xq0: mlx.mlx_array,
    xs0: mlx.mlx_array,
    xq1: mlx.mlx_array,
    xs1: mlx.mlx_array,
    xq2: mlx.mlx_array,
    xs2: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    n0: c_int,
    n01: c_int,
    out: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return gemmI8NarrowMulti3WithOpts(xq0, xs0, xq1, xs1, xq2, xs2, wq, ws, n0, n01, out, 64, narrow_nsg, s);
}

// ── Parity & Microbench for TNX_H8_GEMV_FAST (`1`, `2`, `3`, `4`) ──

fn nowMsGemv() f64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) / 1_000_000.0;
}

const DiffStats = struct {
    max_abs: f64,
    bit_diffs: usize,
};

fn compareGemvOutputs(a_arr: mlx.mlx_array, b_arr: mlx.mlx_array, out_dt: mlx.mlx_dtype, count: usize) !DiffStats {
    var max_abs: f64 = 0.0;
    var bit_diffs: usize = 0;
    if (out_dt == .float32) {
        const pa = (mlx.mlx_array_data_float32(a_arr) orelse return error.NoHostData)[0..count];
        const pb = (mlx.mlx_array_data_float32(b_arr) orelse return error.NoHostData)[0..count];
        for (0..count) |idx| {
            const va = pa[idx];
            const vb = pb[idx];
            if (@as(u32, @bitCast(va)) != @as(u32, @bitCast(vb))) bit_diffs += 1;
            const d = @abs(@as(f64, va) - @as(f64, vb));
            if (d > max_abs) max_abs = d;
        }
    } else if (out_dt == .bfloat16) {
        const pa = (mlx.mlx_array_data_bfloat16(a_arr) orelse return error.NoHostData)[0..count];
        const pb = (mlx.mlx_array_data_bfloat16(b_arr) orelse return error.NoHostData)[0..count];
        for (0..count) |idx| {
            if (pa[idx] != pb[idx]) bit_diffs += 1;
            const fa: f32 = @bitCast(@as(u32, pa[idx]) << 16);
            const fb: f32 = @bitCast(@as(u32, pb[idx]) << 16);
            const d = @abs(@as(f64, fa) - @as(f64, fb));
            if (d > max_abs) max_abs = d;
        }
    } else {
        const pa = (mlx.mlx_array_data_float16(a_arr) orelse return error.NoHostData)[0..count];
        const pb = (mlx.mlx_array_data_float16(b_arr) orelse return error.NoHostData)[0..count];
        for (0..count) |idx| {
            if (@as(u16, @bitCast(pa[idx])) != @as(u16, @bitCast(pb[idx]))) bit_diffs += 1;
            const d = @abs(@as(f64, @floatCast(pa[idx])) - @as(f64, @floatCast(pb[idx])));
            if (d > max_abs) max_abs = d;
        }
    }
    return .{ .max_abs = max_abs, .bit_diffs = bit_diffs };
}

fn benchFastGemvShape(
    n_cnt: usize,
    k_cnt: usize,
    out_dt: mlx.mlx_dtype,
    ms_list: []const usize,
    run_bench: bool,
    seed: u64,
    s: mlx.mlx_stream,
) !bool {
    const alloc = std.heap.c_allocator;
    const nb = k_cnt / 256;
    const wq_buf = try alloc.alloc(i8, n_cnt * k_cnt);
    defer alloc.free(wq_buf);
    const ws_buf = try alloc.alloc(f32, nb * n_cnt);
    defer alloc.free(ws_buf);

    var prng = std.Random.DefaultPrng.init(seed);
    prng.fill(std.mem.sliceAsBytes(wq_buf));
    const rng = prng.random();
    for (ws_buf) |*wv| wv.* = 0.004 + 0.012 * rng.float(f32);

    const wq_arr = mlx.mlx_array_new_data(wq_buf.ptr, &[_]c_int{ @intCast(n_cnt), @intCast(k_cnt) }, 2, .int8);
    defer _ = mlx.mlx_array_free(wq_arr);
    const ws_arr = mlx.mlx_array_new_data(ws_buf.ptr, &[_]c_int{ @intCast(nb), @intCast(n_cnt) }, 2, .float32);
    defer _ = mlx.mlx_array_free(ws_arr);

    const dt_label: []const u8 = switch (out_dt) {
        .float32 => "f32",
        .bfloat16 => "bf16",
        else => "f16",
    };
    const out_elem_bytes: f64 = if (out_dt == .float32) 4.0 else 2.0;

    var all_ok = true;
    for (ms_list) |m_cnt| {
        const x_buf = try alloc.alloc(f32, m_cnt * k_cnt);
        defer alloc.free(x_buf);
        for (x_buf) |*xv| xv.* = rng.floatNorm(f32) * 0.5;

        const x_f32 = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_cnt), @intCast(k_cnt) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_f32);
        var x_bf16 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_bf16);
        try mlx.check(mlx.mlx_astype(&x_bf16, x_f32, .bfloat16, s));
        const x_rot = try rotateHint8X(x_bf16, s);
        defer _ = mlx.mlx_array_free(x_rot);

        const ev_in = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ x_rot, wq_arr, ws_arr }, 3);
        defer _ = mlx.mlx_vector_array_free(ev_in);
        try mlx.check(mlx.mlx_eval(ev_in));

        const y_ref = try gemvHint8PreRotatedWithFastMode(x_rot, wq_arr, ws_arr, out_dt, 4, 0, s);
        defer _ = mlx.mlx_array_free(y_ref);
        try mlx.check(mlx.mlx_array_eval(y_ref));

        const bytes: f64 = @as(f64, @floatFromInt(n_cnt * k_cnt)) +
            @as(f64, @floatFromInt(nb * n_cnt * 4)) +
            @as(f64, @floatFromInt(m_cnt * k_cnt * 2)) +
            @as(f64, @floatFromInt(m_cnt * n_cnt)) * out_elem_bytes;

        for ([_]u8{ 0, 1, 2, 3, 4 }) |mode| {
            var stats = DiffStats{ .max_abs = 0.0, .bit_diffs = 0 };
            if (mode != 0) {
                const y_got = try gemvHint8PreRotatedWithFastMode(x_rot, wq_arr, ws_arr, out_dt, 4, mode, s);
                defer _ = mlx.mlx_array_free(y_got);
                try mlx.check(mlx.mlx_array_eval(y_got));
                stats = try compareGemvOutputs(y_ref, y_got, out_dt, m_cnt * n_cnt);
                if (stats.max_abs > 1e-5 or (mode == 4 and stats.bit_diffs != 0)) {
                    all_ok = false;
                    std.debug.print("[hint8_gemv] PARITY FAIL M={d} {d}x{d} ({s}) mode={d}: max_abs={e:.3} bit_diffs={d}\n", .{
                        m_cnt, n_cnt, k_cnt, dt_label, mode, stats.max_abs, stats.bit_diffs,
                    });
                }
            }
            if (run_bench) {
                const warm: usize = 2;
                const iters: usize = 5;
                for (0..warm) |_| {
                    const yw = try gemvHint8PreRotatedWithFastMode(x_rot, wq_arr, ws_arr, out_dt, 4, mode, s);
                    try mlx.check(mlx.mlx_array_eval(yw));
                    _ = mlx.mlx_array_free(yw);
                }
                const t0 = nowMsGemv();
                for (0..iters) |_| {
                    const yt = try gemvHint8PreRotatedWithFastMode(x_rot, wq_arr, ws_arr, out_dt, 4, mode, s);
                    try mlx.check(mlx.mlx_array_eval(yt));
                    _ = mlx.mlx_array_free(yt);
                }
                const ms = (nowMsGemv() - t0) / @as(f64, @floatFromInt(iters));
                const gb_s = bytes / (ms * 1_000_000.0);
                std.debug.print("[hint8_gemv] M={d} {d}x{d} ({s}) mode={d}: {d:.3} ms ({d:.1} GB/s, {d:.1}% 819GB/s) max_abs={e:.2} bit_diffs={d}\n", .{
                    m_cnt, n_cnt, k_cnt, dt_label, mode, ms, gb_s, 100.0 * gb_s / 819.0, stats.max_abs, stats.bit_diffs,
                });
            }
        }
    }
    return all_ok;
}

/// The GPU suite's entry point: `runParityTests` on the default GPU stream.
pub fn suiteParity() !void {
    return runParityTests(mlx.gpuStream());
}

/// Parity + microbench for `TNX_H8_GEMV_FAST=1,2,3,4` on Qwen4 dense trunk & card LM-head shapes
/// (`248320x2048` f32, `12288x2048` bf16, `2048x4096` bf16 at `M = 1, 4, 8`, plus odd-N edge tail).
pub fn runParityTests(s: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    var ok = true;
    const ms_all = [_]usize{ 1, 4, 8 };
    const ms_edge = [_]usize{ 1, 4 };
    ok = (try benchFastGemvShape(2053, 2048, .float32, &ms_edge, false, 0xF101, s)) and ok;
    ok = (try benchFastGemvShape(2053, 2048, .bfloat16, &ms_edge, false, 0xF102, s)) and ok;
    ok = (try benchFastGemvShape(12288, 2048, .bfloat16, &ms_all, true, 0xF201, s)) and ok;
    ok = (try benchFastGemvShape(2048, 4096, .bfloat16, &ms_all, true, 0xF202, s)) and ok;
    ok = (try benchFastGemvShape(248320, 2048, .float32, &ms_all, true, 0xF203, s)) and ok;
    std.debug.print("gpu-nax hint8_gemv: TNX_H8_GEMV_FAST=1,2,3,4 parity & bench -> {s}\n", .{
        if (ok) "ok" else "FAIL",
    });
    if (!ok) return error.ParityTestFailed;
}

const GemvTestEnvC = struct {
    extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
    extern "c" fn unsetenv(name: [*:0]const u8) c_int;
};

fn checkFast5ShapeCase(
    m_cnt: usize,
    n_cnt: usize,
    k_cnt: usize,
    x_dt: mlx.mlx_dtype,
    out_dt: mlx.mlx_dtype,
    is_row: bool,
    seed: u64,
    s: mlx.mlx_stream,
) !bool {
    const alloc = std.heap.c_allocator;
    const nb = k_cnt / 256;
    const wq_buf = try alloc.alloc(i8, n_cnt * k_cnt);
    defer alloc.free(wq_buf);
    const ws_len: usize = if (is_row) n_cnt else nb * n_cnt;
    const ws_buf = try alloc.alloc(f32, ws_len);
    defer alloc.free(ws_buf);
    const x_buf = try alloc.alloc(f32, m_cnt * k_cnt);
    defer alloc.free(x_buf);

    var prng = std.Random.DefaultPrng.init(seed);
    prng.fill(std.mem.sliceAsBytes(wq_buf));
    const rng = prng.random();
    for (ws_buf) |*wv| wv.* = 0.004 + 0.012 * rng.float(f32);
    for (x_buf) |*xv| xv.* = rng.floatNorm(f32) * 0.5;

    const wq_arr = mlx.mlx_array_new_data(wq_buf.ptr, &[_]c_int{ @intCast(n_cnt), @intCast(k_cnt) }, 2, .int8);
    defer _ = mlx.mlx_array_free(wq_arr);
    const ws_row_sh = [_]c_int{@intCast(n_cnt)};
    const ws_blk_sh = [_]c_int{ @intCast(nb), @intCast(n_cnt) };
    const ws_arr = if (is_row)
        mlx.mlx_array_new_data(ws_buf.ptr, &ws_row_sh, 1, .float32)
    else
        mlx.mlx_array_new_data(ws_buf.ptr, &ws_blk_sh, 2, .float32);
    defer _ = mlx.mlx_array_free(ws_arr);

    const x_f32 = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_cnt), @intCast(k_cnt) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_f32);
    const x_rot = try rotateHint8XWithDtype(x_f32, x_dt, s);
    defer _ = mlx.mlx_array_free(x_rot);

    const ev_in = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ x_rot, wq_arr, ws_arr }, 3);
    defer _ = mlx.mlx_vector_array_free(ev_in);
    try mlx.check(mlx.mlx_eval(ev_in));

    const y_ref = try gemvHint8PreRotatedWithFastMode(x_rot, wq_arr, ws_arr, out_dt, 4, 0, s);
    defer _ = mlx.mlx_array_free(y_ref);
    const y_f5_a = try gemvHint8PreRotatedWithFastMode(x_rot, wq_arr, ws_arr, out_dt, 4, 5, s);
    defer _ = mlx.mlx_array_free(y_f5_a);
    const y_f5_b = try gemvHint8PreRotatedWithFastMode(x_rot, wq_arr, ws_arr, out_dt, 4, 5, s);
    defer _ = mlx.mlx_array_free(y_f5_b);
    const y_env = try gemvHint8PreRotated(x_rot, wq_arr, ws_arr, out_dt, s);
    defer _ = mlx.mlx_array_free(y_env);

    const ev_out = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ y_ref, y_f5_a, y_f5_b, y_env }, 4);
    defer _ = mlx.mlx_vector_array_free(ev_out);
    try mlx.check(mlx.mlx_eval(ev_out));

    const count = m_cnt * n_cnt;
    const st_a = try compareGemvOutputs(y_ref, y_f5_a, out_dt, count);
    const st_rep = try compareGemvOutputs(y_f5_a, y_f5_b, out_dt, count);
    const st_env = try compareGemvOutputs(y_ref, y_env, out_dt, count);
    if (st_a.bit_diffs != 0 or st_a.max_abs != 0.0 or st_rep.bit_diffs != 0 or st_env.bit_diffs != 0) {
        std.debug.print("[hint8_gemv] FAST5 PARITY FAIL M={d} {d}x{d} x_dt={d} out_dt={d} row={}: a_bits={d} max={e:.3} rep_bits={d} env_bits={d}\n", .{
            m_cnt, n_cnt, k_cnt, @intFromEnum(x_dt), @intFromEnum(out_dt), is_row, st_a.bit_diffs, st_a.max_abs, st_rep.bit_diffs, st_env.bit_diffs,
        });
        return false;
    }
    return true;
}

/// Wave 31B 0-ULP parity & repeat determinism suite for `TNX_H8_GEMV_FAST=5` (`GEMV_SMEM_X`):
/// tests `M in {1, 2, 6, 7, 8}` x `(N, K) in {(2048, 4096), (12288, 2048), (9856, 2048), (1024, 2048), (2048, 512), (2051, 2048)}`
/// (including odd-N partial-TG barriers, bf16/f32 x_rot, block/row scales, and fallback dispatch rules).
pub fn suiteGemvFast5Parity() !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;

    // Verify dispatch routing and fallback rules for fast_mode=5 vs fast_mode=4.
    try std.testing.expectEqual(@as(u8, 5), resolveGemvFastMode(5, 6, 12288, 2048, true));
    try std.testing.expectEqual(@as(u8, 5), resolveGemvFastMode(5, 8, 2048, 4096, true));
    try std.testing.expectEqual(@as(u8, 5), resolveGemvFastMode(5, 7, 1024, 2048, true));
    try std.testing.expectEqual(@as(u8, 5), resolveGemvFastMode(5, 6, 2048, 512, true));
    try std.testing.expectEqual(@as(u8, 5), resolveGemvFastMode(5, 2, 2051, 2048, true));
    try std.testing.expectEqual(@as(u8, 3), resolveGemvFastMode(5, 1, 12288, 2048, true));
    try std.testing.expectEqual(@as(u8, 0), resolveGemvFastMode(5, 1, 1024, 2048, true));
    try std.testing.expectEqual(@as(u8, 1), resolveGemvFastMode(5, 6, 248320, 2048, true));
    try std.testing.expectEqual(@as(u8, 0), resolveGemvFastMode(5, 7, 248320, 2048, true));
    try std.testing.expectEqual(@as(u8, 0), resolveGemvFastMode(5, 6, 256, 2048, true));
    try std.testing.expectEqual(@as(u8, 0), resolveGemvFastMode(5, 6, 2048, 384, true));

    const prev_env: ?[]u8 = if (std.c.getenv("TNX_H8_GEMV_FAST")) |raw_v| blk_sv: {
        const sp = std.mem.span(raw_v);
        const dup = try alloc.alloc(u8, sp.len + 1);
        @memcpy(dup[0..sp.len], sp);
        dup[sp.len] = 0;
        break :blk_sv dup;
    } else null;
    defer {
        if (prev_env) |p| {
            _ = GemvTestEnvC.setenv("TNX_H8_GEMV_FAST", @ptrCast(p.ptr), 1);
            alloc.free(p);
        } else {
            _ = GemvTestEnvC.unsetenv("TNX_H8_GEMV_FAST");
        }
        reloadGemvFastEnv();
    }

    _ = GemvTestEnvC.setenv("TNX_H8_GEMV_FAST", "5", 1);
    reloadGemvFastEnv();

    const Shape = struct { n: usize, k: usize };
    const shapes = [_]Shape{
        .{ .n = 2048, .k = 4096 },
        .{ .n = 12288, .k = 2048 },
        .{ .n = 9856, .k = 2048 },
        .{ .n = 1024, .k = 2048 },
        .{ .n = 2048, .k = 512 },
        .{ .n = 2051, .k = 2048 },
    };
    const ms_f5 = [_]usize{ 1, 2, 6, 7, 8 };

    var ok = true;
    var case_seed: u64 = 0x31B0;
    for (shapes) |sh| {
        for (ms_f5) |m_val| {
            ok = (try checkFast5ShapeCase(m_val, sh.n, sh.k, .bfloat16, .bfloat16, false, case_seed, s)) and ok;
            case_seed += 17;
        }
    }
    // Also exercise f32 x_rot, f32 output, and row-scaled (B_BLK=128 at M>=4, B_BLK=256 at M<4) on odd-N tail.
    for ([_]usize{ 2, 7, 8 }) |m_edge| {
        ok = (try checkFast5ShapeCase(m_edge, 2051, 2048, .float32, .float32, false, case_seed, s)) and ok;
        case_seed += 17;
        ok = (try checkFast5ShapeCase(m_edge, 2051, 2048, .bfloat16, .bfloat16, true, case_seed, s)) and ok;
        case_seed += 17;
    }

    std.debug.print("gpu-nax hint8_gemv: Wave 31B TNX_H8_GEMV_FAST=5 0-ULP parity & determinism -> {s}\n", .{
        if (ok) "ok" else "FAIL",
    });
    if (!ok) return error.ParityTestFailed;
}
