//! Float64 reference for the row-exact lane GEMM (lane_qmm.zig `qmm`, `tileInPlace`): y [R, N] = x [R, K] . dequant(w)^T
//! over an affine bank (MLX's own quantize of a bf16 matrix: codes, bf16 scales and biases), x bf16, y bf16.
//!
//! The lane kernels (NARROW, COOP; MLX's layout or the tiled one, 1..128 rows) never round a weight: per group they run
//! P = x . codes through matmul2d (each product exact in f32) and form C = s P + b XS in f32, XS the row's sum over the
//! group, the groups and K slices summed in f32. Their reference is sum_k x_k (s q_k + b) in float64 with s, b the bf16
//! scales and biases and q the codes, decoded on the host from the packed words (each row one little-endian bit stream).
//! Not MLX's dequantize: affine dequantize computes s q + b in the scales' dtype (bf16) and only then casts to the asked
//! dtype (mlx/ops.cpp `dequantize`: astype(affine_dequantize(...))), a bf16 rounding a weight the kernel never makes.
//! Bound, with M' = sum_k |x_k| (|s q_k| + |b|) (the magnitudes the s P and b XS terms carry):
//!   |y - r| <= 2^-8 |r| + 2 K u M',
//! 2^-8 the bf16 output, u = 2^-24 (the f32 sums, n u doubled).
//!
//! A tiled weight past 128 rows takes PREFILL (MLX's NAX qmm with the tiled addressing), which stages each weight as
//! bf16(float(q) * s + b) and sums bf16 x times bf16 w in f32. Its reference uses those weights, f32 s q + b rounded to
//! bf16 on the host; bound,
//! with m = sum_k |x_k w_k| and t the largest term:
//!   |y - r| <= 2^-8 |r| + 2 K u m + 2^-7 t,
//! 2^-7 t for a weight whose bf16 rounding falls the other way (one f32 ulp between the kernel's dequantize and MLX's).
//!
//! Planted controls the check must reject: the next column's weights (row n + 1), the next row's x (row i + 1; calls
//! of two rows or more), and the last group of K dropped. A plant passes only when most of its outputs fail the bound.
//! The int8 prefill (lossy, opt-in per owner) is not covered here; lane_qmm.zig's own test pins it.

const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const lane = @import("lane_qmm.zig");

const gpa = std.testing.allocator;
/// The owner the tiled cases register their weights under (released at the end).
const OWNER: usize = 0xF64;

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

/// A quantized bank [N, K] (evaluated, so `tileInPlace` can re-order its buffers) and its values on the host from its
/// codes, scales and biases: s q + b computed in float64 and rounded once to f32 (`w`, within 2^-24 of it), the weights
/// PREFILL stages (`w16`: bf16 of the f32 s q + b) and |s q| + |b| per weight (`amp`).
const Bank = struct {
    a: [3]mlx.mlx_array,
    w: []f32,
    w16: []f32,
    amp: []f32,

    fn init(n: usize, k: usize, bits: u32, gs: u32, seed: u64, s: mlx.mlx_stream) !Bank {
        const wf = try randBf16(n, k, 0.05, seed, s);
        defer _ = mlx.mlx_array_free(wf);
        var qv = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(qv);
        try mlx.check(mlx.mlx_quantize(&qv, wf, mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(@intCast(bits)), "affine", .{}, s));
        var a: [3]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new() };
        errdefer for (a) |x| {
            _ = mlx.mlx_array_free(x);
        };
        for (&a, 0..) |*x, i| {
            try mlx.check(mlx.mlx_vector_array_get(x, qv, i));
            try mlx.check(mlx.mlx_array_eval(x.*));
        }
        const sh = try readF32(a[1], s);
        defer gpa.free(sh);
        const bh = try readF32(a[2], s);
        defer gpa.free(bh);
        const words = (mlx.mlx_array_data_uint32(a[0]) orelse return error.NoHostData)[0 .. n * k * bits / 32];
        const w = try gpa.alloc(f32, n * k);
        errdefer gpa.free(w);
        const w16 = try gpa.alloc(f32, w.len);
        errdefer gpa.free(w16);
        const amp = try gpa.alloc(f32, w.len);
        const groups = k / gs;
        const row_words = k * bits / 32;
        for (0..n) |j| for (0..k) |kk| {
            const at = j * k + kk;
            // Code kk of row j: bits [kk bits, kk bits + bits) of the row's little-endian stream.
            const bit = kk * bits;
            const lo: u64 = words[j * row_words + bit / 32];
            const hi: u64 = if (bit / 32 + 1 < row_words) words[j * row_words + bit / 32 + 1] else 0;
            const q: f64 = @floatFromInt(((lo | (hi << 32)) >> @intCast(bit % 32)) & ((@as(u64, 1) << @intCast(bits)) - 1));
            const sc: f64 = sh[j * groups + kk / gs];
            const b: f64 = bh[j * groups + kk / gs];
            w[at] = @floatCast(sc * q + b);
            const sf: f32 = @floatCast(sc);
            const bfv: f32 = @floatCast(b);
            w16[at] = bf16(@as(f32, @floatCast(q)) * sf + bfv);
            amp[at] = @floatCast(@abs(sc * q) + @abs(b));
        };
        return .{ .a = a, .w = w, .w16 = w16, .amp = amp };
    }

    fn deinit(self: Bank) void {
        for (self.a) |x| _ = mlx.mlx_array_free(x);
        gpa.free(self.w);
        gpa.free(self.w16);
        gpa.free(self.amp);
    }
};

const Path = enum { lane, prefill };
const Plant = enum { none, next_col, next_row, drop_group };
const Tally = struct { miss: usize = 0, changed: usize = 0 };

/// Rows the host checks: every row up to 33, else every 8th and the last.
fn checked(rows: usize, i: usize) bool {
    return rows <= 33 or i % 8 == 0 or i == rows - 1;
}

fn tally(bank: *const Bank, path: Path, xh: []const f32, y: []const f32, rows: usize, n: usize, k: usize, gs: usize, plant: Plant) Tally {
    const u = std.math.pow(f64, 2, -24);
    const e8 = std.math.pow(f64, 2, -8);
    const kk = if (plant == .drop_group) k - gs else k;
    const wv = if (path == .lane) bank.w else bank.w16;
    var t: Tally = .{};
    for (0..rows) |i| {
        if (!checked(rows, i)) continue;
        const xi = if (plant == .next_row) (i + 1) % rows else i;
        for (0..n) |j| {
            const wj = if (plant == .next_col) (j + 1) % n else j;
            var acc: f64 = 0;
            var mag: f64 = 0;
            var top: f64 = 0;
            const xr = xh[xi * k ..][0..kk];
            for (xr, wv[wj * k ..][0..kk], bank.amp[wj * k ..][0..kk]) |a, b, am| {
                const p = @as(f64, a) * b;
                acc += p;
                top = @max(top, @abs(p));
                mag += if (path == .lane) @abs(@as(f64, a)) * am else @abs(p);
            }
            const fk: f64 = @floatFromInt(k);
            const bound = e8 * @abs(acc) + 2.0 * fk * u * mag + (if (path == .prefill) 2.0 * e8 * top else 0.0);
            t.changed += 1;
            if (!(@abs(y[i * n + j] - acc) <= bound)) t.miss += 1;
        }
    }
    return t;
}

fn check(bank: *const Bank, path: Path, x: mlx.mlx_array, ya: mlx.mlx_array, rows: usize, n: usize, k: usize, gs: usize, s: mlx.mlx_stream) !void {
    const xh = try readF32(x, s);
    defer gpa.free(xh);
    const y = try readF32(ya, s);
    defer gpa.free(y);
    const ok = tally(bank, path, xh, y, rows, n, k, gs, .none);
    if (ok.miss != 0) std.debug.print("lane_qmm f64 {s} R={d} N={d} K={d} gs={d}: {d} of {d} outputs past the bound\n", .{ @tagName(path), rows, n, k, gs, ok.miss, ok.changed });
    try std.testing.expectEqual(@as(usize, 0), ok.miss);
    for ([_]Plant{ .next_col, .next_row, .drop_group }) |p| {
        if (p == .next_row and rows < 2) continue;
        const pt = tally(bank, path, xh, y, rows, n, k, gs, p);
        if (pt.miss * 2 < pt.changed) std.debug.print("lane_qmm f64 {s} R={d} N={d}: plant {s} caught only {d} of {d}\n", .{ @tagName(path), rows, n, @tagName(p), pt.miss, pt.changed });
        try std.testing.expect(pt.miss * 2 >= pt.changed);
    }
}

/// MLX's layout (no tiling): the lane kernels at 1, 5, 33 and 128 rows.
fn runPlain(n: usize, k: usize, bits: u32, gs: u32, seed: u64) !void {
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const bank = try Bank.init(n, k, bits, gs, seed, s);
    defer bank.deinit();
    for ([_]usize{ 1, 5, 33, 128 }, 0..) |rows, ri| {
        const x = try randBf16(rows, k, 1.0, seed + 10 + @as(u64, ri), s);
        defer _ = mlx.mlx_array_free(x);
        const ya = (try lane.qmm(x, bank.a[0], bank.a[1], bank.a[2], bits, gs, s)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_array_free(ya);
        try check(&bank, .lane, x, ya, rows, n, k, gs, s);
    }
}

/// A weight tiled in place: the tiled lane kernels at `lane_rows` and PREFILL at `prompt_rows` (past 128).
fn runTiled(n: usize, k: usize, bits: u32, lane_rows: usize, prompt_rows: usize, seed: u64) !void {
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const bank = try Bank.init(n, k, bits, 64, seed, s);
    defer bank.deinit();
    defer lane.release(OWNER);
    try std.testing.expect(try lane.tileInPlace(OWNER, bank.a[0], bank.a[1], bank.a[2], bits, 64, &.{}, s) > 0);
    for ([_]usize{ lane_rows, prompt_rows }, [_]Path{ .lane, .prefill }, 0..) |rows, path, ri| {
        const x = try randBf16(rows, k, 1.0, seed + 20 + @as(u64, ri), s);
        defer _ = mlx.mlx_array_free(x);
        const ya = (try lane.qmm(x, bank.a[0], bank.a[1], bank.a[2], bits, 64, s)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_array_free(ya);
        try check(&bank, path, x, ya, rows, n, k, 64, s);
    }
}

fn caseFloat64() !void {
    try requireNax();
    // 4-bit g64 at N 256 (COOP), 8-bit g64 at N 96 (NARROW), 5-bit g32 and 6-bit g64 (codes widened per group).
    try runPlain(256, 1024, 4, 64, 61);
    try runPlain(96, 1024, 8, 64, 63);
    try runPlain(128, 512, 5, 32, 65);
    try runPlain(128, 1024, 6, 64, 67);
    // Tiled in place: 4-bit (64-column tiles) and 6-bit (32-column tiles), a lane call and a prompt call each.
    try runTiled(256, 1024, 4, 16, 200, 71);
    try runTiled(96, 1024, 6, 7, 150, 73);
}

pub const suite = struct {
    pub const testFloat64 = caseFloat64;
};
