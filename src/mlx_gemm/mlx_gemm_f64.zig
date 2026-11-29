//! Float64 reference for MLX's fused NAX GEMM at nt (mlx_gemm.zig `launch`): y f32 [M, N] = a [M, K] b [N, K]^T, a and
//! b bf16 as stored, each element cast to the MMA's type as it loads (f32 or bf16: a bf16 value either way, so every
//! product is exact in f32), the sums in f32 (one running sum over K, or `blocked`: each BK block apart, then the
//! blocks), the accumulators rounded to `out_r` and widened. Each output is checked against the dot product in float64
//! of the same bf16 operands.
//!
//! The bound of an output y with float64 reference r and term magnitude m = sum_k |a_k b_k|:
//!   |y - r| <= 2 K u m + e_out |r|,
//! u = 2^-24 (the f32 sums, n u doubled), e_out = 0 for out_r f32 and 2^-8 for out_r bf16.
//!
//! Shapes: deepseek_v41's router (N 384, K 5,120) with the MMA in f32 and in bf16 (single and blocked sums), and its
//! wo_a group GEMM (N 1,024, K 4,096) with the accumulators rounded to bf16, at row counts on and off the 64-row tile.
//! The host reference covers every `step`-th row and the last row of each call (the kernel's tiles are the same at
//! every row; the stride keeps the float64 work small).
//!
//! Planted controls the check must reject: the next column's weights (b row j + 1), the next row's a (row i + 1), and
//! the last 256-wide K block dropped (its sum is about 8x the bound or more). A plant passes only when most of its
//! outputs fail the bound.

const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const mg = @import("mlx_gemm.zig");

const gpa = std.testing.allocator;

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

const Case = struct { m: usize, n: usize, k: usize, mma: mlx.mlx_dtype, out_r: mlx.mlx_dtype, blocked: bool, step: usize };
const Plant = enum { none, next_col, next_row, drop_block };
const Tally = struct { miss: usize = 0, changed: usize = 0 };

fn checked(c: Case, i: usize) bool {
    return i % c.step == 0 or i == c.m - 1;
}

fn tally(c: Case, ah: []const f32, bh: []const f32, y: []const f32, plant: Plant) Tally {
    const u = std.math.pow(f64, 2, -24);
    const e_out: f64 = if (c.out_r == .float32) 0 else std.math.pow(f64, 2, -8);
    const kk = if (plant == .drop_block) c.k - 256 else c.k;
    var t: Tally = .{};
    for (0..c.m) |i| {
        if (!checked(c, i)) continue;
        const ai = if (plant == .next_row) (i + 1) % c.m else i;
        for (0..c.n) |j| {
            const bj = if (plant == .next_col) (j + 1) % c.n else j;
            var acc: f64 = 0;
            var mag: f64 = 0;
            for (ah[ai * c.k ..][0..kk], bh[bj * c.k ..][0..kk]) |a, b| {
                const p = @as(f64, a) * b;
                acc += p;
                mag += @abs(p);
            }
            t.changed += 1;
            const bound = 2.0 * @as(f64, @floatFromInt(c.k)) * u * mag + e_out * @abs(acc);
            if (!(@abs(y[i * c.n + j] - acc) <= bound)) t.miss += 1;
        }
    }
    return t;
}

fn runCase(c: Case, seed: u64) !void {
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const a = try randBf16(c.m, c.k, 1.0, seed, s);
    defer _ = mlx.mlx_array_free(a);
    const b = try randBf16(c.n, c.k, 0.02, seed + 1, s);
    defer _ = mlx.mlx_array_free(b);
    const ah = try readF32(a, s);
    defer gpa.free(ah);
    const bh = try readF32(b, s);
    defer gpa.free(bh);
    const mnk = mg.shapeOf(a, b) orelse return error.KernelDeclined;
    const ya = try mg.launch(s, a, b, c.mma, c.out_r, mg.tile, mnk, c.blocked);
    defer _ = mlx.mlx_array_free(ya);
    const y = try readF32(ya, s);
    defer gpa.free(y);
    const ok = tally(c, ah, bh, y, .none);
    if (ok.miss != 0) std.debug.print("mlx_gemm f64 {any}: {d} of {d} outputs past the bound\n", .{ c, ok.miss, ok.changed });
    try std.testing.expectEqual(@as(usize, 0), ok.miss);
    for ([_]Plant{ .next_col, .next_row, .drop_block }) |p| {
        const pt = tally(c, ah, bh, y, p);
        if (pt.miss * 2 < pt.changed) std.debug.print("mlx_gemm f64 {any}: plant {s} caught only {d} of {d}\n", .{ c, @tagName(p), pt.miss, pt.changed });
        try std.testing.expect(pt.miss * 2 >= pt.changed);
    }
}

fn caseFloat64() !void {
    try requireNax();
    // The router (x bf16 [rows, 5,120], gate_w bf16 [384, 5,120]): the MMA in f32 at 40 rows (off the 64-row tile),
    // in bf16 at 200 rows, single and blocked sums.
    try runCase(.{ .m = 40, .n = 384, .k = 5120, .mma = .float32, .out_r = .float32, .blocked = false, .step = 5 }, 21);
    try runCase(.{ .m = 200, .n = 384, .k = 5120, .mma = .bfloat16, .out_r = .float32, .blocked = false, .step = 25 }, 23);
    try runCase(.{ .m = 200, .n = 384, .k = 5120, .mma = .bfloat16, .out_r = .float32, .blocked = true, .step = 25 }, 25);
    // The wo_a group GEMM (N 1,024, K 4,096) at 128 rows (two whole tiles) and 100, the accumulators rounded to bf16.
    try runCase(.{ .m = 128, .n = 1024, .k = 4096, .mma = .bfloat16, .out_r = .bfloat16, .blocked = false, .step = 32 }, 27);
    try runCase(.{ .m = 100, .n = 1024, .k = 4096, .mma = .bfloat16, .out_r = .float32, .blocked = true, .step = 25 }, 29);
}

pub const suite = struct {
    pub const testFloat64 = caseFloat64;
};
