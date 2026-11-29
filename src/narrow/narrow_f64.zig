//! Float64 reference for the 32-column GEMM (narrow.zig `gemmN32`): y [L, 32] = x [L, K] . w [32, K]^T, x and w bf16
//! as stored (MLX random normal in bf16), the kernel's sums in f32 (its products of two bf16 values are exact in f32),
//! rounded once to `out`. Each output is checked against the dot product in float64 of the same bf16 operands.
//!
//! The bound of an output y with float64 reference r and term magnitude m = sum_k |x_k w_k|:
//!   |y - r| <= 2 K u m + e_out |r|,
//! u = 2^-24 (the f32 sums: at most K - 1 roundings each within u of the running magnitude, n u doubled), e_out = 0
//! for an f32 output and 2^-8 for a bf16 one (its rounding, within half that).
//!
//! Planted controls the check must reject: the next head's weights (w row j + 1), the next row's x (row i + 1), and the
//! last 256 K values dropped (their sum is about 8x the bound or more). A
//! plant passes only when most of its outputs fail the bound.

const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const narrow = @import("narrow.zig");

const gpa = std.testing.allocator;
const N: usize = 32;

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

fn randBf16(rows: usize, cols: usize, sd: f32, seed: u64, s: mlx.mlx_stream) !mlx.mlx_array {
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, seed));
    var a = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(a);
    try mlx.check(mlx.mlx_random_normal(&a, &[_]c_int{ @intCast(rows), @intCast(cols) }, 2, .bfloat16, 0, sd, key, s));
    return a;
}

const Plant = enum { none, next_head, next_row, drop_step };
const Tally = struct { miss: usize = 0, changed: usize = 0 };

fn tally(xh: []const f32, wh: []const f32, y: []const f32, rows: usize, k: usize, e_out: f64, plant: Plant) Tally {
    const u = std.math.pow(f64, 2, -24);
    const kk = if (plant == .drop_step) k - 256 else k;
    var t: Tally = .{};
    for (0..rows) |i| {
        const xi = if (plant == .next_row) (i + 1) % rows else i;
        for (0..N) |j| {
            const wj = if (plant == .next_head) (j + 1) % N else j;
            var acc: f64 = 0;
            var mag: f64 = 0;
            for (xh[xi * k ..][0..kk], wh[wj * k ..][0..kk]) |a, b| {
                const p = @as(f64, a) * b;
                acc += p;
                mag += @abs(p);
            }
            t.changed += 1;
            const bound = 2.0 * @as(f64, @floatFromInt(k)) * u * mag + e_out * @abs(acc);
            if (!(@abs(y[i * N + j] - acc) <= bound)) t.miss += 1;
        }
    }
    return t;
}

fn runCase(rows: usize, k: usize, out: mlx.mlx_dtype, seed: u64) !void {
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const x = try randBf16(rows, k, 1.0, seed, s);
    defer _ = mlx.mlx_array_free(x);
    const w = try randBf16(N, k, 0.05, seed + 1, s);
    defer _ = mlx.mlx_array_free(w);
    const xh = try readF32(x, s);
    defer gpa.free(xh);
    const wh = try readF32(w, s);
    defer gpa.free(wh);
    const ya = (try narrow.gemmN32(x, w, out, s)) orelse return error.KernelDeclined;
    defer _ = mlx.mlx_array_free(ya);
    const y = try readF32(ya, s);
    defer gpa.free(y);
    const e_out: f64 = if (out == .float32) 0 else std.math.pow(f64, 2, -8);
    const ok = tally(xh, wh, y, rows, k, e_out, .none);
    if (ok.miss != 0) std.debug.print("narrow f64 L={d} K={d}: {d} of {d} outputs past the bound\n", .{ rows, k, ok.miss, ok.changed });
    try std.testing.expectEqual(@as(usize, 0), ok.miss);
    for ([_]Plant{ .next_head, .next_row, .drop_step }) |p| {
        const pt = tally(xh, wh, y, rows, k, e_out, p);
        if (pt.miss * 2 < pt.changed) std.debug.print("narrow f64 L={d} K={d}: plant {s} caught only {d} of {d}\n", .{ rows, k, @tagName(p), pt.miss, pt.changed });
        try std.testing.expect(pt.miss * 2 >= pt.changed);
    }
}

fn caseFloat64() !void {
    try requireNax();
    // DeepSeek-V4.1's indexer head weights (K 5,120): a partial last 16-row threadgroup, f32 and bf16 outputs.
    try runCase(37, 5120, .float32, 3);
    try runCase(300, 5120, .bfloat16, 5);
    // Another K (1,024: an eighth of K is 128, four 32-steps a simdgroup).
    try runCase(64, 1024, .float32, 7);
}

pub const suite = struct {
    pub const testFloat64 = caseFloat64;
};
