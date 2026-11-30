//! Batched bf16 GEMMs: y[b] = x[b] . w[b] for every batch b in one launch (the grid's z), the sums in f32, y = T(sum)
//! as MLX's batched matmul writes it (the same products; only the order of each sum's terms differs). Every operand is
//! read in place through its strides, so the heads of a projection's output and a slice of a stacked weight go in as
//! the views they are, with no copy:
//!
//!   - `x`: bf16 [B, M, K] or [1, B, M, K], any strides (each a row's K values one apart is the fast case);
//!   - `w`: bf16 [B, N, K] (`.nk`: y = x . w^T, a linear layer's layout) or [B, K, N] (`.kn`: y = x . w), any strides;
//!   - `y`: [B, M, N] (`.bmn`) or [M, B * N] (`.mbn`: row m holds batch b's outputs at columns b * N, the heads of a row
//!     side by side as a following projection reads them), contiguous, in `out` (bf16, f16 or f32).
//!
//! M is any row count (one pipeline serves every M); N and K are the weight's (K a multiple of 64); B up to 1024.
//! `bmmBf16` takes its kernel config from the tuning table (src/tune.zig's `bmm_rows`); `bmmWith` takes one given.
//! An operand's row and column strides must be from 0 to 2^31 - 1 (bmm.metal reads them as int; any view of an array
//! under 2^31 elements has such strides); `refusal` checks them as MLX reports them.

const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const lib = @import("../root.zig");
const tune = @import("../tune.zig");
const sources = @import("../sources.zig");

const Config = tune.Config;

/// The Metal text (src/batched/bmm.metal).
pub const source = @embedFile("bmm.metal");

/// The weight's layout: [B, N, K] (y = x . w^T) or [B, K, N] (y = x . w).
pub const WLayout = enum { nk, kn };
/// The output's layout: [B, M, N], or [M, B * N] (each row's batches side by side).
pub const OutLayout = enum { bmn, mbn };

pub const max_batches: c_int = 1024;

pub const Dims = struct { b: c_int, m: c_int, n: c_int, k: c_int };

/// The batches, rows, output width and depth of a call, or null when x and w are not shaped for one.
pub fn dims(x: mlx.mlx_array, w: mlx.mlx_array, wl: WLayout) ?Dims {
    const xs = mlx.getShape(x);
    const ws = mlx.getShape(w);
    const x3: []const c_int = switch (xs.len) {
        3 => xs,
        4 => if (xs[0] == 1) xs[1..] else return null,
        else => return null,
    };
    if (ws.len != 3 or ws[0] != x3[0]) return null;
    const n, const k = switch (wl) {
        .nk => .{ ws[1], ws[2] },
        .kn => .{ ws[2], ws[1] },
    };
    if (k != x3[2]) return null;
    return .{ .b = x3[0], .m = x3[1], .n = n, .k = k };
}

/// The config `bmmBf16` takes for this machine and shape.
pub fn configFor(m: c_int, n: c_int, k: c_int) Config {
    return tune.pick(&tune.bmm_rows, lib.machine(), .bf16, m, n, k);
}

/// The batched GEMM with the table's config (see the file comment).
pub fn bmmBf16(x: mlx.mlx_array, w: mlx.mlx_array, wl: WLayout, ol: OutLayout, out: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    const d = dims(x, w, wl) orelse return error.TurboNaxBadShape;
    return bmmWith(configFor(d.m, d.n, d.k), x, w, wl, ol, out, s);
}

/// Why `bmmWith` refuses a call, or null when it takes it.
pub fn refusal(cfg: Config, x: mlx.mlx_array, w: mlx.mlx_array, wl: WLayout, out: mlx.mlx_dtype) ?[]const u8 {
    const d = dims(x, w, wl) orelse return "x must be [B, M, K] or [1, B, M, K] and w [B, N, K] (nk) or [B, K, N] (kn)";
    if (d.b < 1 or d.b > max_batches) return "B must be from 1 to 1024";
    if (d.m < 1 or d.n < 1) return "M and N must be at least 1";
    if (d.k < 64 or @rem(d.k, 64) != 0 or d.k > lib.max_k) return "K must be a multiple of 64 from 64 to 65536";
    if (cfg.mode != 0 and cfg.mode != 1) return "the config's mode must be 0 or 1";
    if (cfg.bm < 16 or cfg.bn < 16 or cfg.nsg < 1 or cfg.swz < 0 or cfg.swz > 8 or cfg.bk < 16) return "the config is out of range";
    if (cfg.split != 1) return "the batched GEMM takes no split-K (the batches fill the grid)";
    if (cfg.mode == 1 and @rem(d.k, cfg.bk) != 0) return "K must be a multiple of the config's slice depth";
    if (lib.threadgroups(cfg, d.m, d.n) * cfg.nsg * 32 > std.math.maxInt(c_int)) return "the grid is too large";
    if (@as(i64, d.b) * d.m * d.n > std.math.maxInt(c_int)) return "B x M x N is too large";
    if (out != .bfloat16 and out != .float16 and out != .float32) return "the output must be bf16, f16 or f32";
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(w) != .bfloat16) return "x and w must be bf16";
    if (!innerStridesFit(x) or !innerStridesFit(w)) return "x's and w's last two strides must be from 0 to 2^31 - 1";
    return null;
}

/// Whether an array's last two strides (bmm.metal's int row and column strides; its batch stride is 64-bit) fit.
fn innerStridesFit(a: mlx.mlx_array) bool {
    const nd = mlx.mlx_array_ndim(a);
    if (nd < 2) return false;
    const st = mlx.mlx_array_strides(a)[nd - 2 .. nd];
    for (st) |v| if (v > std.math.maxInt(c_int)) return false;
    return true;
}

/// One batched GEMM with an explicit config (a consumer's benches and the tests; `bmmBf16` picks from the table).
/// Refuses by name (`refusal`) with error.TurboNaxBadShape.
pub fn bmmWith(cfg: Config, x: mlx.mlx_array, w: mlx.mlx_array, wl: WLayout, ol: OutLayout, out: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    if (refusal(cfg, x, w, wl, out)) |why| {
        std.debug.print("turbonax: refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const d = dims(x, w, wl).?;
    const kern = try kernelFor(cfg, wl, ol);
    const c = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    const sh_bmn = [_]c_int{ d.b, d.m, d.n };
    const sh_mbn = [_]c_int{ d.m, d.b * d.n };
    const osh: []const c_int = if (ol == .bmn) &sh_bmn else &sh_mbn;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, osh.ptr, osh.len, out));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @intCast(lib.threadgroups(cfg, d.m, d.n) * cfg.nsg * 32), 1, d.b));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, cfg.nsg * 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", d.n));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", d.k));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "B", d.b));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out));
    const ins = [2]mlx.mlx_array{ x, w };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, c, s));
    var y = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    return y;
}

// ── the kernel of each (config, layouts), made once a process ──

const Made = struct { cfg: Config, wl: WLayout, ol: OutLayout, kernel: mlx.mlx_fast_metal_kernel };
var made: [256]Made = undefined;
var n_made: usize = 0;

/// The `#define` lines of a config and layouts (bmm.metal's file comment); the caller frees them.
pub fn defines(a: std.mem.Allocator, cfg: Config, wl: WLayout, ol: OutLayout) ![]u8 {
    return std.fmt.allocPrint(a, "#define MODE {d}\n#define BM {d}\n#define BN {d}\n#define NSG {d}\n#define BK {d}\n#define SWZ {d}\n#define ORDER2D {d}\n#define WKN {d}\n#define YMBN {d}\n", .{
        cfg.mode, cfg.bm, cfg.bn, cfg.nsg, cfg.bk, cfg.swz, @intFromBool(cfg.two), @intFromBool(wl == .kn), @intFromBool(ol == .mbn),
    });
}

/// The kernel's name: one name a text (MLX caches its libraries by name).
pub fn kernelName(a: std.mem.Allocator, cfg: Config, wl: WLayout, ol: OutLayout) ![:0]u8 {
    return std.fmt.allocPrintSentinel(a, "turbonax_bmm_bf16_{s}_{s}_m{d}_{d}x{d}_sg{d}_bk{d}_s{d}{s}", .{
        @tagName(wl), @tagName(ol), cfg.mode, cfg.bm, cfg.bn, cfg.nsg, cfg.bk, cfg.swz, if (cfg.two) "_2d" else "",
    }, 0);
}

fn kernelFor(cfg: Config, wl: WLayout, ol: OutLayout) !mlx.mlx_fast_metal_kernel {
    for (made[0..n_made]) |e| if (e.wl == wl and e.ol == ol and std.meta.eql(e.cfg, cfg)) return e.kernel;
    if (n_made == made.len) return error.TurboNaxTooManyKernels;
    const a = std.heap.c_allocator;
    const defs = try defines(a, cfg, wl, ol);
    defer a.free(defs);
    const src = try std.fmt.allocPrintSentinel(a, "{s}{s}", .{ defs, source }, 0);
    defer a.free(src);
    const name = try kernelName(a, cfg, wl, ol);
    defer a.free(name);
    const ins = [_][*:0]const u8{ "x", "w" };
    const outs = [_][*:0]const u8{"y"};
    const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    // Not row-contiguous: the views stay views (bmm.metal reads x_strides and w_strides).
    const k = mlx.mlx_fast_metal_kernel_new(name.ptr, iv, ov, src.ptr, sources.header, false, false);
    if (k.ctx == null) return error.TurboNaxKernelRefused;
    made[n_made] = .{ .cfg = cfg, .wl = wl, .ol = ol, .kernel = k };
    n_made += 1;
    return k;
}
