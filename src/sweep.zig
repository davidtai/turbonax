//! The format sweep and the compute-only ceiling: the measurements behind README.md's format table. They steer; they
//! decide nothing, and no served path runs their kernels.
//!
//!   - `sat(f)`: format f's matmul2d GEMM (kernels/sat_gemm.metal) over a sweep of tile shapes, simdgroup counts, K
//!     steps, device or threadgroup-staged loads and tile orders, at M = N = K = 4096 and 8192 (every config) and
//!     16384 (the five best at 8192). Every timed config is checked against the float64 product: all outputs of a 256 x
//!     256 x 512 product, and 64 sampled outputs of the timed run itself. Each row also gives the operand bytes the
//!     tiles request a second (A read once a tile column, B once a tile row).
//!   - `peak(f)`: the matrix units' rate with no memory term (kernels/sat_peak.metal): one tile pair loaded once, the
//!     op looped, threadgroup ops and per-simdgroup ops at 4 to 16 simdgroups; threadgroup 0's tile is checked against
//!     ITERS times its float64 product.
//!   - `mlxRef()`: MLX's own bf16 matmul at the sweep's sizes, the reference row.
//!
//! Times are GPU timestamps (src/gputime.zig: each rep its own evaluation), 2 warm-ups then 11 reps, median and best.
//! One format a test, so a runner can give each its own process; a kernel that fails to compile is reported and
//! skipped (the MLX error handler here prints instead of exiting).

const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const lib = @import("root.zig");
const host = @import("host.zig");
const arrays = @import("arrays.zig");
const gputime = @import("gputime.zig");
const sources = @import("sources.zig");

const Elem = host.Elem;
const gpa = std.heap.c_allocator;

fn bits(k: Elem) c_int {
    return @intCast(host.bitsOf(k));
}

fn typeName(k: Elem) []const u8 {
    return switch (k) {
        .bf16 => "bfloat",
        .f16 => "half",
        .i8 => "int8_t",
        .i4 => "int4b_format",
        .fp4 => "metal_fp4_e2m1_format",
        .e4m3 => "metal_fp8_e4m3_format",
        .e5m2 => "metal_fp8_e5m2_format",
    };
}

fn ptrName(k: Elem) []const u8 {
    return switch (k) {
        .bf16 => "bfloat",
        .f16 => "half",
        .i8 => "int8_t",
        else => "uchar",
    };
}

fn needName(k: Elem) ?[]const u8 {
    return switch (k) {
        .i4 => "__HAVE_INT4B_FORMAT_TYPE__",
        .fp4 => "__HAVE_METAL_FP4_E2M1_FORMAT_TYPE__",
        .e4m3 => "__HAVE_METAL_FP8_E4M3_FORMAT_TYPE__",
        .e5m2 => "__HAVE_METAL_FP8_E5M2_FORMAT_TYPE__",
        else => null,
    };
}

/// An operand pair: `mx` adds native ue8m0 block scales (32-deep) on B, and on A unless A is half.
pub const Format = struct { name: []const u8, a: Elem, b: Elem, mx: bool = false };

/// The formats, in the tests' order (src/tests.zig numbers them from 1).
pub const formats = [_]Format{
    .{ .name = "bf16xbf16", .a = .bf16, .b = .bf16 },
    .{ .name = "halfxhalf", .a = .f16, .b = .f16 },
    .{ .name = "int8xint8", .a = .i8, .b = .i8 },
    .{ .name = "int8xint4", .a = .i8, .b = .i4 },
    .{ .name = "halfxfp4", .a = .f16, .b = .fp4 },
    .{ .name = "fp4xfp4", .a = .fp4, .b = .fp4 },
    .{ .name = "e4m3xe4m3", .a = .e4m3, .b = .e4m3 },
    .{ .name = "e5m2xe5m2", .a = .e5m2, .b = .e5m2 },
    .{ .name = "halfxmxfp4", .a = .f16, .b = .fp4, .mx = true },
    .{ .name = "mxfp4xmxfp4", .a = .fp4, .b = .fp4, .mx = true },
};

fn hasAScale(f: Format) bool {
    return f.mx and f.a != .f16;
}

/// A sweep config: MODE 0 device tensors with the library's K loop, 1 device tensors and a BK-deep K loop, 2 BK-deep
/// steps staged in threadgroup memory, double-buffered.
const Config = struct { mode: u8, bm: c_int, bn: c_int, nsg: c_int, bk: c_int, swz: c_int, two: bool = false };

const tg_mem: c_int = 32768;

/// The deepest power-of-two step (16..128) whose double-buffered A and B steps fit threadgroup memory, at least 32
/// with a 4-bit operand (a format tensor's extent 0 is a multiple of 32), each row a whole number of 16 bytes.
fn stagedBk(f: Format, bm: c_int, bn: c_int) c_int {
    var bk: c_int = 128;
    while (bk >= 16) : (bk = @divExact(bk, 2)) {
        const ra = @divTrunc(bk * bits(f.a), 8);
        const rb = @divTrunc(bk * bits(f.b), 8);
        const four = bits(f.a) == 4 or bits(f.b) == 4;
        if (four and bk < 32) break;
        if (@rem(ra, 16) != 0 or @rem(rb, 16) != 0) continue;
        if (2 * (bm * ra + bn * rb) <= tg_mem) return bk;
    }
    return 0;
}

/// Called at comptime only.
fn configs(comptime f: Format) []const Config {
    @setEvalBranchQuota(100_000);
    var out: []const Config = &.{};
    const d = [_][3]c_int{ .{ 64, 128, 4 }, .{ 64, 128, 8 }, .{ 128, 128, 8 }, .{ 128, 128, 16 }, .{ 128, 256, 16 }, .{ 256, 128, 16 } };
    for (d) |x| for ([_]c_int{ 0, 3 }) |sw| {
        out = out ++ &[_]Config{.{ .mode = 0, .bm = x[0], .bn = x[1], .nsg = x[2], .bk = 0, .swz = sw }};
    };
    for ([_][3]c_int{ .{ 128, 128, 8 }, .{ 128, 256, 16 } }) |x|
        out = out ++ &[_]Config{.{ .mode = 1, .bm = x[0], .bn = x[1], .nsg = x[2], .bk = 64, .swz = 3 }};
    // 2D tile blocks (8 x 8, and 4 x 4 for the 64-row tiles).
    for (d) |x|
        out = out ++ &[_]Config{.{ .mode = 0, .bm = x[0], .bn = x[1], .nsg = x[2], .bk = 0, .swz = 3, .two = true }};
    for ([_][3]c_int{ .{ 64, 128, 4 }, .{ 64, 128, 8 } }) |x|
        out = out ++ &[_]Config{.{ .mode = 0, .bm = x[0], .bn = x[1], .nsg = x[2], .bk = 0, .swz = 2, .two = true }};
    if (!f.mx) for ([_][3]c_int{ .{ 64, 128, 4 }, .{ 128, 128, 8 }, .{ 128, 128, 16 }, .{ 128, 256, 16 }, .{ 256, 128, 16 } }) |x| {
        const bk = stagedBk(f, x[0], x[1]);
        if (bk > 0) out = out ++ &[_]Config{.{ .mode = 2, .bm = x[0], .bn = x[1], .nsg = x[2], .bk = bk, .swz = 3 }};
    };
    return out;
}

/// The NEED_TYPE expression: the compile has every type the format names. Called at comptime only.
fn need(comptime f: Format) []const u8 {
    var out: []const u8 = "1";
    for ([_]Elem{ f.a, f.b }) |k| if (needName(k)) |n| {
        out = out ++ " && " ++ n;
    };
    if (f.mx) out = out ++ " && __HAVE_TENSOR_MULTIPLANE__ && __HAVE_METAL_FP8_UE8M0_FORMAT_TYPE__";
    return out;
}

/// Called at comptime only.
fn defines(comptime f: Format, comptime c: Config) [:0]const u8 {
    @setEvalBranchQuota(1_000_000);
    const tc = if (f.a == .i8) "int32_t" else "float";
    return std.fmt.comptimePrint("#define TA {s}\n#define TB {s}\n#define TC {s}\n#define AP {s}\n#define BP {s}\n#define ABITS {d}\n#define BBITS {d}\n#define ASCALE {d}\n#define BSCALE {d}\n#define NEED_TYPE ({s})\n#define MODE {d}\n#define BM {d}\n#define BN {d}\n#define NSG {d}\n#define BK {d}\n#define SWZ {d}\n#define TWOD {d}\n", .{
        typeName(f.a), typeName(f.b), tc, ptrName(f.a), ptrName(f.b), bits(f.a), bits(f.b),
        @intFromBool(hasAScale(f)), @intFromBool(f.mx), need(f), c.mode, c.bm, c.bn, c.nsg, if (c.bk == 0) 32 else c.bk, c.swz, @intFromBool(c.two),
    }) ++ sources.sat_gemm;
}

fn errHandler(text: [*:0]const u8, _: ?*anyopaque) callconv(.c) void {
    std.debug.print("[mlx] {s}\n", .{std.mem.span(text)});
}

/// One format's operands on the host and as MLX arrays: A [rows_a, K], B [rows_b, K], and with `mx` their scale
/// planes (a half A's plane is made and bound but never read: `as` is null for it).
const Operands = struct {
    a: []u8,
    b: []u8,
    sa: ?[]u8 = null,
    sb: ?[]u8 = null,
    /// The scales the reference applies.
    as: ?[]const u8 = null,
    bs: ?[]const u8 = null,
    arrs: [4]mlx.mlx_array = .{ .{}, .{}, .{}, .{} },
    count: usize = 2,

    fn init(f: Format, rows_a: usize, rows_b: usize, kdim: usize, seed: u64, small: bool) !Operands {
        const a = try gpa.alloc(u8, host.sizeOf(f.a, rows_a, kdim));
        errdefer gpa.free(a);
        const b = try gpa.alloc(u8, host.sizeOf(f.b, rows_b, kdim));
        errdefer gpa.free(b);
        host.fill(f.a, a, seed, small);
        host.fill(f.b, b, seed + 1, small);
        var o: Operands = .{ .a = a, .b = b };
        if (f.mx) {
            const sa = try gpa.alloc(u8, rows_a * (kdim / 32));
            errdefer gpa.free(sa);
            const sb = try gpa.alloc(u8, rows_b * (kdim / 32));
            host.fillScales(sa, seed + 2);
            host.fillScales(sb, seed + 3);
            o.sa = sa;
            o.sb = sb;
            o.as = if (hasAScale(f)) sa else null;
            o.bs = sb;
            o.arrs[2] = scaleArray(sa, rows_a, kdim / 32);
            o.arrs[3] = scaleArray(sb, rows_b, kdim / 32);
            o.count = 4;
        }
        o.arrs[0] = arrays.array(f.a, a, rows_a, kdim);
        o.arrs[1] = arrays.array(f.b, b, rows_b, kdim);
        return o;
    }

    fn deinit(o: *Operands) void {
        for (o.arrs[0..o.count]) |x| _ = mlx.mlx_array_free(x);
        gpa.free(o.a);
        gpa.free(o.b);
        if (o.sa) |x| gpa.free(x);
        if (o.sb) |x| gpa.free(x);
    }

    fn inputs(o: *const Operands) []const mlx.mlx_array {
        return o.arrs[0..o.count];
    }
};

fn scaleArray(buf: []const u8, rows: usize, cols: usize) mlx.mlx_array {
    const sh = [_]c_int{ @intCast(rows), @intCast(cols) };
    return mlx.mlx_array_new_data(buf.ptr, &sh, sh.len, .uint8);
}

const Out = struct { f: ?[*]const f32 = null, i: ?[*]const i32 = null };

fn outOf(y: mlx.mlx_array, int_out: bool) Out {
    return if (int_out) .{ .i = mlx.mlx_array_data_int32(y) } else .{ .f = mlx.mlx_array_data_float32(y) };
}

fn firstOut(o: Out) f64 {
    return if (o.i) |p| @floatFromInt(p[0]) else o.f.?[0];
}

/// Output (i, j) against `iters` times the float64 dot product; exact for int32 outputs.
fn checkOne(f: Format, o: *const Operands, out: Out, n: usize, kdim: usize, i: usize, j: usize, lo: bool, iters: f64) bool {
    const d = host.dot(f.a, o.a, o.as, f.b, o.b, o.bs, kdim, i, j, lo);
    if (out.i) |p| return @as(f64, @floatFromInt(p[i * n + j])) == d.ref * iters;
    const got: f64 = out.f.?[i * n + j];
    return @abs(got - d.ref * iters) <= 1e-3 * d.mag * iters + 1e-6;
}

/// Checks 64 sampled outputs (every one with `all`), trying the low-nibble-first order, then the other; returns the
/// order that passed ("lo", "hi", "-" for no nibbles) or null.
fn check(f: Format, o: *const Operands, out: Out, m: usize, n: usize, kdim: usize, all: bool, seed: u64, iters: f64) ?[]const u8 {
    const nib = bits(f.a) == 4 or bits(f.b) == 4;
    for ([_]bool{ true, false }) |lo| {
        var ok = true;
        if (all) {
            outer: for (0..m) |i| for (0..n) |j| if (!checkOne(f, o, out, n, kdim, i, j, lo, iters)) {
                ok = false;
                break :outer;
            };
        } else {
            var prng = std.Random.DefaultPrng.init(seed);
            const r = prng.random();
            for (0..64) |_| if (!checkOne(f, o, out, n, kdim, r.uintLessThan(usize, m), r.uintLessThan(usize, n), lo, iters)) {
                ok = false;
                break;
            };
        }
        if (ok) return if (!nib) "-" else if (lo) "lo" else "hi";
        if (!nib) return null;
    }
    return null;
}

/// The compiled kernel of each (format, slot): slots 0..31 are the sweep's configs, 32 and up the peak's. Keyed by the
/// format's place in `formats`, so two formats in one process never share a kernel.
var kernels: [formats.len][64]?mlx.mlx_fast_metal_kernel = @splat(@as([64]?mlx.mlx_fast_metal_kernel, @splat(null)));

fn slot(comptime f: Format, comptime i: usize) *?mlx.mlx_fast_metal_kernel {
    const fi = comptime for (formats, 0..) |g, n| {
        if (std.mem.eql(u8, g.name, f.name)) break n;
    } else @compileError("not a sweep format: " ++ f.name);
    return &kernels[fi][i];
}

fn newKernel(name: [*:0]const u8, f: Format, src: [*:0]const u8) ?mlx.mlx_fast_metal_kernel {
    const ins: []const [*:0]const u8 = if (f.mx) &.{ "a", "w", "asc", "wsc" } else &.{ "a", "w" };
    const outs = [_][*:0]const u8{"out"};
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new(name, iv, ov, src, sources.header, true, false);
    return if (k.ctx == null) null else k;
}

fn kernelFor(comptime f: Format, comptime c: Config, comptime ci: usize) ?mlx.mlx_fast_metal_kernel {
    const p = slot(f, ci);
    if (p.*) |k| return k;
    const k = newKernel(std.fmt.comptimePrint("turbonax_sat_{s}_{d}", .{ f.name, ci }), f, (comptime defines(f, c)).ptr) orelse return null;
    p.* = k;
    return k;
}

fn run(kern: mlx.mlx_fast_metal_kernel, c: Config, ins: []const mlx.mlx_array, int_out: bool, m: c_int, n: c_int, kdim: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const osh = [_]c_int{ m, n };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &osh, osh.len, if (int_out) .int32 else .float32));
    const tiles = @divExact(m, c.bm) * @divExact(n, c.bn);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tiles * c.nsg * 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, c.nsg * 32, 1, 1));
    for ([_]struct { n: [*:0]const u8, v: c_int }{ .{ .n = "M", .v = m }, .{ .n = "N", .v = n }, .{ .n = "K", .v = kdim } }) |a|
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, a.n, a.v));
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&o, ov, 0));
    return o;
}

/// GPU ns of evaluating `y` alone.
fn gpuNs(y: mlx.mlx_array) !f64 {
    _ = gputime.read();
    try mlx.check(mlx.mlx_array_eval(y));
    return gputime.read();
}

const Timing = struct { med: f64, best: f64 };

fn timing(xs: []f64) Timing {
    std.mem.sort(f64, xs, {}, std.sort.asc(f64));
    return .{ .med = xs[xs.len / 2], .best = xs[0] };
}

/// One (format, config, size) on `o` (size x size operands): 2 warm-ups, 11 timed reps, the sampled check on the
/// last; prints the row; the checked median TFLOP/s (0 when it failed).
fn measure(comptime f: Format, comptime c: Config, comptime ci: usize, o: *const Operands, size: c_int, s: mlx.mlx_stream) !f64 {
    const int_out = f.a == .i8;
    const kern = kernelFor(f, c, ci) orelse {
        std.debug.print("gpu-nax sat {s} cfg {d} {d}^3: kernel REFUSED\n", .{ f.name, ci, size });
        return 0;
    };
    var ts: [11]f64 = undefined;
    var verdict: ?[]const u8 = null;
    var sentinel = false;
    for (0..2 + ts.len) |r| {
        const y = run(kern, c, o.inputs(), int_out, size, size, size, s) catch {
            std.debug.print("gpu-nax sat {s} cfg {d} {d}^3: FAILED to run\n", .{ f.name, ci, size });
            return 0;
        };
        defer _ = mlx.mlx_array_free(y);
        const ns = gpuNs(y) catch {
            std.debug.print("gpu-nax sat {s} cfg {d} {d}^3: FAILED to run (compile or dispatch; the MLX message above)\n", .{ f.name, ci, size });
            return 0;
        };
        if (r >= 2) ts[r - 2] = ns;
        if (r == 1 + ts.len) {
            const out = outOf(y, int_out);
            if (firstOut(out) == -12345) {
                sentinel = true;
            } else verdict = check(f, o, out, @intCast(size), @intCast(size), @intCast(size), false, 7500 + ci, 1);
        }
    }
    if (sentinel) {
        std.debug.print("gpu-nax sat {s} cfg {d}: operand type not in this Metal compile\n", .{ f.name, ci });
        return 0;
    }
    const t = timing(&ts);
    const sz: f64 = @floatFromInt(size);
    const flops = 2 * sz * sz * sz;
    const tm: f64 = @floatFromInt(@divExact(size, c.bm));
    const tn: f64 = @floatFromInt(@divExact(size, c.bn));
    const req = sz * sz * (@as(f64, @floatFromInt(bits(f.a))) / 8 * tn + @as(f64, @floatFromInt(bits(f.b))) / 8 * tm);
    const mode = [_][]const u8{ "device", "device-kloop", "tg-staged" };
    std.debug.print("gpu-nax sat {s} {d}^3 cfg {d} [{s} {d}x{d} sg{d} bk{d} swz{d}{s}]: median {d:.3} ms {d:.1} TFLOP/s, best {d:.3} ms {d:.1}; operands requested {d:.0} GB/s; check {s}\n", .{
        f.name,               size,                 ci, mode[c.mode], c.bm, c.bn, c.nsg, c.bk, c.swz, if (c.two) " 2d" else "", t.med / 1e6, flops / t.med / 1e3, t.best / 1e6, flops / t.best / 1e3, req / t.med,
        verdict orelse "FAIL",
    });
    return if (verdict != null) flops / t.med / 1e3 else 0;
}

/// The 256 x 256 x 512 product checked in full (every output).
fn smallCheck(comptime f: Format, comptime c: Config, comptime ci: usize, o: *const Operands, s: mlx.mlx_stream) bool {
    const kern = kernelFor(f, c, ci) orelse return false;
    const y = run(kern, c, o.inputs(), f.a == .i8, 256, 256, 512, s) catch return false;
    defer _ = mlx.mlx_array_free(y);
    mlx.check(mlx.mlx_array_eval(y)) catch return false;
    const out = outOf(y, f.a == .i8);
    if (firstOut(out) == -12345) return false;
    const v = check(f, o, out, 256, 256, 512, true, 0, 1);
    std.debug.print("gpu-nax sat {s} cfg {d}: 256x256x512 full check {s}\n", .{ f.name, ci, v orelse "FAIL" });
    return v != null;
}

/// See the file comment.
pub fn sat(comptime f: Format) !void {
    if (!lib.nax()) return error.SkipZigTest;
    mlx.mlx_set_error_handler(errHandler, null, null);
    if (!gputime.install()) return error.SkipZigTest;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    std.debug.print("gpu-nax sat {s}: machine {s}\n", .{ f.name, lib.machine() });
    const cs = comptime configs(f);
    var ok_small: [cs.len]bool = @splat(false);
    {
        var small = try Operands.init(f, 256, 256, 512, 7600, false);
        defer small.deinit();
        inline for (cs, 0..) |c, ci| ok_small[ci] = smallCheck(f, c, ci, &small, s);
    }
    var at8k: [cs.len]f64 = @splat(0);
    var best: [3]f64 = @splat(0);
    for ([_]c_int{ 4096, 8192 }, 0..) |size, si| {
        var o = try Operands.init(f, @intCast(size), @intCast(size), @intCast(size), 7100 + si, false);
        defer o.deinit();
        inline for (cs, 0..) |c, ci| {
            if (ok_small[ci]) {
                const r = try measure(f, c, ci, &o, size, s);
                best[si] = @max(best[si], r);
                if (si == 1) at8k[ci] = r;
            }
        }
    }
    var order: [cs.len]usize = undefined;
    for (&order, 0..) |*x, i| x.* = i;
    std.mem.sort(usize, &order, &at8k, struct {
        fn gt(r: *[cs.len]f64, x: usize, y: usize) bool {
            return r[x] > r[y];
        }
    }.gt);
    {
        var o = try Operands.init(f, 16384, 16384, 16384, 7300, false);
        defer o.deinit();
        inline for (cs, 0..) |c, ci| {
            const top = for (order[0..@min(5, cs.len)]) |x| {
                if (x == ci and at8k[ci] > 0) break true;
            } else false;
            if (top) best[2] = @max(best[2], try measure(f, c, ci, &o, 16384, s));
        }
    }
    std.debug.print("gpu-nax sat {s} BEST checked median TFLOP/s: 4096 {d:.1}, 8192 {d:.1}, 16384 {d:.1}; 16384 vs 8192 {d:.1}% ({s})\n", .{
        f.name, best[0], best[1], best[2], (best[2] / @max(best[1], 1e-9) - 1) * 100, if (@abs(best[2] / @max(best[1], 1e-9) - 1) <= 0.03) "plateau" else "NOT plateaued",
    });
}

/// See the file comment.
pub fn mlxRef() !void {
    if (!lib.nax()) return error.SkipZigTest;
    mlx.mlx_set_error_handler(errHandler, null, null);
    if (!gputime.install()) return error.SkipZigTest;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const f: Format = .{ .name = "ref", .a = .bf16, .b = .bf16 };
    for ([_]c_int{ 4096, 8192, 16384 }) |size| {
        const n: usize = @intCast(size);
        var o = try Operands.init(f, n, n, n, 8100, false);
        defer o.deinit();
        var wt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wt);
        try mlx.check(mlx.mlx_transpose(&wt, o.arrs[1], s));
        var ts: [11]f64 = undefined;
        var checked = false;
        for (0..2 + ts.len) |r| {
            var y = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(y);
            try mlx.check(mlx.mlx_matmul(&y, o.arrs[0], wt, s));
            const ns = try gpuNs(y);
            if (r >= 2) ts[r - 2] = ns;
            if (r == 1 + ts.len) {
                // 64 sampled outputs against the float64 product (the bf16 output's own rounding allowed).
                var prng = std.Random.DefaultPrng.init(8300);
                const rr = prng.random();
                checked = true;
                for (0..64) |_| {
                    const i = rr.uintLessThan(usize, n);
                    const j = rr.uintLessThan(usize, n);
                    const d = host.dot(.bf16, o.a, null, .bf16, o.b, null, n, i, j, true);
                    const got = arrays.outAt(y, .bfloat16, i * n + j);
                    if (@abs(got - d.ref) > 1e-3 * d.mag + arrays.relUlp(.bfloat16) / 2 * @abs(d.ref) + 1e-6) checked = false;
                }
            }
        }
        const t = timing(&ts);
        const sz: f64 = @floatFromInt(size);
        std.debug.print("gpu-nax sat MLX bf16 matmul {d}^3: median {d:.3} ms {d:.1} TFLOP/s, best {d:.3} ms {d:.1}; check {s}\n", .{
            size, t.med / 1e6, 2 * sz * sz * sz / t.med / 1e3, t.best / 1e6, 2 * sz * sz * sz / t.best / 1e3, if (checked) "ok" else "FAIL",
        });
    }
}

// ── the matrix units' ceiling: one tile pair loaded once, the op looped ITERS times (kernels/sat_peak.metal) ──

const PConfig = struct { persg: bool, bm: c_int, bn: c_int, nsg: c_int, sgm: c_int = 0, sgn: c_int = 0 };

/// The deepest K step (16..128) whose single A and B tiles fit threadgroup memory (at least 32 with a 4-bit operand).
fn peakBk(f: Format, bm: c_int, bn: c_int) c_int {
    var bk: c_int = 128;
    while (bk >= 16) : (bk = @divExact(bk, 2)) {
        const ra = @divTrunc(bk * bits(f.a), 8);
        const rb = @divTrunc(bk * bits(f.b), 8);
        if ((bits(f.a) == 4 or bits(f.b) == 4) and bk < 32) break;
        if (@rem(ra, 16) != 0 or @rem(rb, 16) != 0) continue;
        if (bm * ra + bn * rb <= tg_mem) return bk;
    }
    return 0;
}

const pconfigs = [_]PConfig{
    .{ .persg = false, .bm = 64, .bn = 128, .nsg = 4 },
    .{ .persg = false, .bm = 64, .bn = 128, .nsg = 8 },
    .{ .persg = false, .bm = 128, .bn = 128, .nsg = 8 },
    .{ .persg = false, .bm = 128, .bn = 128, .nsg = 16 },
    .{ .persg = false, .bm = 128, .bn = 256, .nsg = 16 },
    .{ .persg = false, .bm = 256, .bn = 128, .nsg = 16 },
    .{ .persg = true, .bm = 64, .bn = 128, .nsg = 4, .sgm = 32, .sgn = 64 },
    .{ .persg = true, .bm = 128, .bn = 128, .nsg = 8, .sgm = 32, .sgn = 64 },
    .{ .persg = true, .bm = 128, .bn = 128, .nsg = 16, .sgm = 32, .sgn = 32 },
    .{ .persg = true, .bm = 128, .bn = 256, .nsg = 16, .sgm = 32, .sgn = 64 },
    .{ .persg = true, .bm = 256, .bn = 128, .nsg = 16, .sgm = 16, .sgn = 128 },
};

/// Threadgroups a run (many waves on every core).
const peak_tgs: c_int = 2048;

/// About 2^31 tile FLOPs a threadgroup, at least 64 iterations. (The seed harness computed 1 << 31 in a c_int, which
/// wrapped negative, so every config ran the floor of 64.)
fn peakIters(c: PConfig, bk: c_int) c_int {
    return @intCast(@max(64, @divTrunc(@as(i64, 1) << 31, 2 * @as(i64, c.bm) * c.bn * bk)));
}

/// Called at comptime only.
fn peakDefines(comptime f: Format, comptime c: PConfig, comptime bk: c_int) [:0]const u8 {
    @setEvalBranchQuota(1_000_000);
    const tc = if (f.a == .i8) "int32_t" else "float";
    return std.fmt.comptimePrint("#define TA {s}\n#define TB {s}\n#define TC {s}\n#define AP {s}\n#define BP {s}\n#define ABITS {d}\n#define BBITS {d}\n#define ASCALE {d}\n#define BSCALE {d}\n#define NEED_TYPE ({s})\n#define PERSG {d}\n#define BM {d}\n#define BN {d}\n#define NSG {d}\n#define SGM {d}\n#define SGN {d}\n#define BK {d}\n", .{
        typeName(f.a), typeName(f.b), tc, ptrName(f.a), ptrName(f.b), bits(f.a), bits(f.b),
        @intFromBool(hasAScale(f)), @intFromBool(f.mx), need(f), @intFromBool(c.persg), c.bm, c.bn, c.nsg, @max(c.sgm, 16), @max(c.sgn, 16), bk,
    }) ++ sources.sat_peak;
}

fn peakOne(comptime f: Format, comptime c: PConfig, comptime ci: usize, s: mlx.mlx_stream) !f64 {
    const bk = comptime peakBk(f, c.bm, c.bn);
    if (bk == 0) return 0;
    const iters = comptime peakIters(c, bk);
    const int_out = f.a == .i8;
    const p = slot(f, 32 + ci);
    const kern = p.* orelse blk: {
        const k = newKernel(std.fmt.comptimePrint("turbonax_peak_{s}_{d}", .{ f.name, ci }), f, (comptime peakDefines(f, c, bk)).ptr) orelse {
            std.debug.print("gpu-nax peak {s} cfg {d}: kernel REFUSED\n", .{ f.name, ci });
            return 0;
        };
        p.* = k;
        break :blk k;
    };
    // Small integers for int8 (the looped sums stay inside int32).
    var o = try Operands.init(f, @intCast(c.bm), @intCast(c.bn), @intCast(bk), 9100 + ci, true);
    defer o.deinit();
    var ts: [11]f64 = undefined;
    var verdict: ?[]const u8 = null;
    for (0..2 + ts.len) |r| {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        const osh = [_]c_int{peak_tgs * c.bm * c.bn};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &osh, osh.len, if (int_out) .int32 else .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, peak_tgs * c.nsg * 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, c.nsg * 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ITERS", iters));
        const ins = o.inputs();
        const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        if (mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s) != 0) {
            std.debug.print("gpu-nax peak {s} cfg {d}: FAILED to run\n", .{ f.name, ci });
            return 0;
        }
        var y = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(y);
        try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
        const ns = gpuNs(y) catch {
            std.debug.print("gpu-nax peak {s} cfg {d}: FAILED to run (compile or dispatch; the MLX message above)\n", .{ f.name, ci });
            return 0;
        };
        if (r >= 2) ts[r - 2] = ns;
        if (r == 1 + ts.len) {
            // Threadgroup 0's tile: ITERS times A x B^T, every output.
            const out = outOf(y, int_out);
            if (firstOut(out) == -12345) {
                std.debug.print("gpu-nax peak {s}: operand type not in this Metal compile\n", .{f.name});
                return 0;
            }
            verdict = check(f, &o, out, @intCast(c.bm), @intCast(c.bn), @intCast(bk), true, 0, @floatFromInt(iters));
        }
    }
    const t = timing(&ts);
    const flops = 2.0 * @as(f64, @floatFromInt(c.bm)) * @as(f64, @floatFromInt(c.bn)) * @as(f64, @floatFromInt(bk)) * @as(f64, @floatFromInt(iters)) * @as(f64, @floatFromInt(peak_tgs));
    std.debug.print("gpu-nax peak {s} cfg {d} [{s} {d}x{d}x{d} sg{d}{s}{d}x{d}, {d} iters, {d} threadgroups]: median {d:.3} ms {d:.1} TFLOP/s, best {d:.1}; check {s}\n", .{
        f.name, ci, if (c.persg) "per-simdgroup" else "threadgroup op", c.bm, c.bn, bk, c.nsg, if (c.persg) " ops " else " ", c.sgm, c.sgn, iters, peak_tgs, t.med / 1e6, flops / t.med / 1e3, flops / t.best / 1e3, verdict orelse "FAIL",
    });
    return if (verdict != null) flops / t.med / 1e3 else 0;
}

/// See the file comment.
pub fn peak(comptime f: Format) !void {
    if (!lib.nax()) return error.SkipZigTest;
    mlx.mlx_set_error_handler(errHandler, null, null);
    if (!gputime.install()) return error.SkipZigTest;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    std.debug.print("gpu-nax peak {s}: machine {s}\n", .{ f.name, lib.machine() });
    var best: f64 = 0;
    // The MX forms keep their operands in device tensors (their scale planes), so no threadgroup-memory limit.
    inline for (pconfigs, 0..) |c, ci| best = @max(best, try peakOne(f, c, ci, s));
    std.debug.print("gpu-nax peak {s} CEILING (best checked median, no memory term): {d:.1} TFLOP/s\n", .{ f.name, best });
}
