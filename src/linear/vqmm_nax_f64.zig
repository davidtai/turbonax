//! Float64 reference for the verify GEMM's NAX m16 tile (vqmm_nax.zig `launch`): y [16, N] = x16 [16, K] .
//! dequant(w)^T over an affine bank (MLX's own quantize of a bf16 matrix: codes, bf16 scales and biases), x bf16. The
//! kernel stages each weight as T(float(q) * scale + bias) (one rounding to bf16), multiplies through matmul2d into f32,
//! sums its 8 K-chunk partials as a tree and rounds the output to T. The float64 reference uses the operands the kernel
//! reads: x as stored, each weight as MLX's f32 dequantize rounded to bf16.
//!
//! The bound of an output y with float64 reference r, term magnitude m = sum_k |x_k w_k| and largest term t:
//!   |y - r| <= 2^-8 |r| + 2 K u m + 2^-7 t,
//! 2^-8 the bf16 output (its rounding within half that), u = 2^-24 (the f32 sums, n u doubled), and 2^-7 t for a weight
//! whose bf16 rounding falls the other way (the kernel's float(q) * scale + bias against MLX's f32 dequantize: one f32
//! ulp apart at most, so only a value on a bf16 rounding boundary differs, by one bf16 ulp).
//!
//! Planted controls the check must reject: the next column's weights (row n + 1), the next row's x (row i + 1), and the
//! last of the 8 K-chunk partials dropped (an eighth of the terms). A plant passes only when most of its outputs fail
//! the bound.

const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const vqmm = @import("vqmm_nax.zig");

const gpa = std.testing.allocator;
/// The tile height the NAX lane dispatches.
const ROWS: usize = 16;

fn requireNax() !void {
    mlx.installErrorHandler();
    if (mlx.noGpuBackend() or !sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
}

fn readF32(a: mlx.mlx_array, s: mlx.mlx_stream) ![]f32 {
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, a, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f));
    const len: usize = mlx.mlx_array_size(f);
    const out = try gpa.alloc(f32, len);
    @memcpy(out, (mlx.mlx_array_data_float32(f) orelse return error.NoHostData)[0..len]);
    return out;
}

fn bf16(x: f32) f32 {
    const b: u32 = @bitCast(x);
    return @bitCast((b +% 0x7fff +% ((b >> 16) & 1)) & 0xffff0000);
}

fn randBf16(rows: usize, cols: usize, sd: f32, seed: u64, s: mlx.mlx_stream) !mlx.mlx_array {
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, seed));
    var a = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(a);
    try mlx.check(mlx.mlx_random_normal(&a, &[_]c_int{ @intCast(rows), @intCast(cols) }, 2, .bfloat16, 0, sd, key, s));
    return a;
}

const Case = struct { n: usize, k: usize, bits: u32, gs: u32 };
const Plant = enum { none, next_col, next_row, drop_chunk };
const Tally = struct { miss: usize = 0, changed: usize = 0 };

fn tally(c: Case, xh: []const f32, wh: []const f32, y: []const f32, plant: Plant) Tally {
    const u = std.math.pow(f64, 2, -24);
    const e8 = std.math.pow(f64, 2, -8);
    const kk = if (plant == .drop_chunk) c.k - c.k / 8 else c.k;
    var t: Tally = .{};
    for (0..ROWS) |i| {
        const xi = if (plant == .next_row) (i + 1) % ROWS else i;
        for (0..c.n) |j| {
            const wj = if (plant == .next_col) (j + 1) % c.n else j;
            var acc: f64 = 0;
            var mag: f64 = 0;
            var top: f64 = 0;
            for (xh[xi * c.k ..][0..kk], wh[wj * c.k ..][0..kk]) |a, b| {
                const p = @as(f64, a) * b;
                acc += p;
                mag += @abs(p);
                top = @max(top, @abs(p));
            }
            t.changed += 1;
            const bound = e8 * @abs(acc) + 2.0 * @as(f64, @floatFromInt(c.k)) * u * mag + 2.0 * e8 * top;
            if (!(@abs(y[i * c.n + j] - acc) <= bound)) t.miss += 1;
        }
    }
    return t;
}

fn runCase(c: Case, seed: u64) !void {
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const x = try randBf16(ROWS, c.k, 1.0, seed, s);
    defer _ = mlx.mlx_array_free(x);
    const wf = try randBf16(c.n, c.k, 0.05, seed + 1, s);
    defer _ = mlx.mlx_array_free(wf);
    var qv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(qv);
    try mlx.check(mlx.mlx_quantize(&qv, wf, mlx.mlx_optional_int.some(@intCast(c.gs)), mlx.mlx_optional_int.some(@intCast(c.bits)), "affine", .{}, s));
    var bank: [3]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new() };
    defer for (bank) |a| {
        _ = mlx.mlx_array_free(a);
    };
    for (&bank, 0..) |*a, i| try mlx.check(mlx.mlx_vector_array_get(a, qv, i));
    var d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(d);
    try mlx.check(mlx.mlx_dequantize(&d, bank[0], bank[1], bank[2], mlx.mlx_optional_int.some(@intCast(c.gs)), mlx.mlx_optional_int.some(@intCast(c.bits)), "affine", .{}, .{ .value = .float32, .has_value = true }, s));
    const wh = try readF32(d, s);
    defer gpa.free(wh);
    for (wh) |*v| v.* = bf16(v.*);
    const xh = try readF32(x, s);
    defer gpa.free(xh);
    const n_arr = mlx.mlx_array_new_int(@intCast(c.n));
    defer _ = mlx.mlx_array_free(n_arr);
    const ya = try vqmm.launch(s, x, bank[0], bank[1], bank[2], n_arr, c.bits, c.gs, @intCast(ROWS), @intCast(c.k), @intCast(c.n), .bfloat16);
    defer _ = mlx.mlx_array_free(ya);
    const y = try readF32(ya, s);
    defer gpa.free(y);
    const ok = tally(c, xh, wh, y, .none);
    if (ok.miss != 0) std.debug.print("vqmm_nax f64 {any}: {d} of {d} outputs past the bound\n", .{ c, ok.miss, ok.changed });
    try std.testing.expectEqual(@as(usize, 0), ok.miss);
    for ([_]Plant{ .next_col, .next_row, .drop_chunk }) |p| {
        const pt = tally(c, xh, wh, y, p);
        if (pt.miss * 2 < pt.changed) std.debug.print("vqmm_nax f64 {any}: plant {s} caught only {d} of {d}\n", .{ c, @tagName(p), pt.miss, pt.changed });
        try std.testing.expect(pt.miss * 2 >= pt.changed);
    }
}

fn caseFloat64() !void {
    try requireNax();
    try runCase(.{ .n = 512, .k = 1024, .bits = 4, .gs = 64 }, 41);
    try runCase(.{ .n = 512, .k = 2048, .bits = 8, .gs = 32 }, 43);
    try runCase(.{ .n = 544, .k = 1024, .bits = 6, .gs = 64 }, 45);
    try runCase(.{ .n = 512, .k = 1024, .bits = 5, .gs = 32 }, 47);
    try runCase(.{ .n = 512, .k = 1024, .bits = 4, .gs = 128 }, 49);
}

pub const suite = struct {
    pub const testFloat64 = caseFloat64;
};
