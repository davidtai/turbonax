//! The retrofit sources' dequantize (docs/int8-formats.md, "Retrofit sources"): how a row of an NVFP4, MXFP8 or 8-bit affine
//! source becomes the f32 row that `I8-H<h>-RF` quantizes, exactly as the converters (`hint8_convert`) compute it, and
//! the reference built on it: this dequantize, then the formats' oracle (`w8a8_block_f64.quantize`). MLX-free; `zig
//! build test` runs its tests.
//!
//! | source | packed | x[k] in f32 |
//! |---|---|---|
//! | NVFP4 | u32 words of 8 e2m1 nibbles (nibble k mod 8 at bits 4(k mod 8)), u8 e4m3 scales a 16 | e4m3(s[k/16]) * e2m1(c[k]) (exact) |
//! | MXFP8 | u32 words of 4 e4m3 bytes (byte k mod 4 at bits 8(k mod 4)), u8 ue8m0 scales a 32 | 2^(e[k/32] - 127) * e4m3(b[k]) (exact; e = 0 is 2^-127) |
//! | affine-8 | u32 words of 4 u8 codes, 16-bit scales s and biases b a group of G | u8(q[k]) * s + b, one rounding (q * s is exact) |
//!
//! - A per-tensor or per-expert global scale of the source is not applied: it stays the source's multiplier.
//! - NaN codes (e4m3 0x7F, 0xFF) are outside the definition and refused.
//! - Affine-8 with f32 scales is outside the definition (q * s may round there); the converters refuse them.
const std = @import("std");
const bf64 = @import("w8a8_block_f64");
const hint8_format = @import("hint8_format");

pub const Source = hint8_format.RetrofitSource;

pub const e2m1 = [16]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0 };

/// An e4m3 code's value (sign, 4 exponent bits at bias 7, 3 mantissa bits; subnormal at exponent 0), or null for NaN.
pub fn e4m3(b: u8) ?f32 {
    if ((b & 0x7F) == 0x7F) return null;
    const sign: f32 = if ((b & 0x80) != 0) -1.0 else 1.0;
    const e: i32 = (b >> 3) & 0xF;
    const m: f32 = @floatFromInt(b & 0x7);
    const v: f32 = if (e == 0) std.math.ldexp(m / 8.0, -6) else std.math.ldexp(1.0 + m / 8.0, e - 7);
    return sign * v;
}

/// A ue8m0 scale's value: 2^(e - 127), with e = 0 as 2^-127 (f32 bits 0x00400000).
pub fn ue8m0(e: u8) f32 {
    return @bitCast(if (e == 0) @as(u32, 0x400000) else @as(u32, e) << 23);
}

pub const Error = error{ RetrofitNaN, RetrofitShape };

/// One NVFP4 row of K values: `words` [K / 8], `scales` [K / 16] (e4m3 codes).
pub fn nvfp4Row(words: []const u32, scales: []const u8, out: []f32) Error!void {
    if (words.len * 8 != out.len or scales.len * 16 != out.len) return error.RetrofitShape;
    for (out, 0..) |*x, k| {
        const s = e4m3(scales[k / 16]) orelse return error.RetrofitNaN;
        const c: u32 = (words[k / 8] >> @intCast(4 * (k % 8))) & 15;
        x.* = s * e2m1[c];
    }
}

/// One MXFP8 row of K values: `words` [K / 4] (e4m3 bytes), `scales` [K / 32] (ue8m0).
pub fn mxfp8Row(words: []const u32, scales: []const u8, out: []f32) Error!void {
    if (words.len * 4 != out.len or scales.len * 32 != out.len) return error.RetrofitShape;
    for (out, 0..) |*x, k| {
        const b: u8 = @truncate(words[k / 4] >> @intCast(8 * (k % 4)));
        x.* = ue8m0(scales[k / 32]) * (e4m3(b) orelse return error.RetrofitNaN);
    }
}

/// One affine-8 row of K values: `words` [K / 4] (u8 codes), `scales` and `biases` [K / G] as f32 values of 16-bit
/// numbers (`biases` null: no bias).
pub fn affine8Row(words: []const u32, scales: []const f32, biases: ?[]const f32, g: usize, out: []f32) Error!void {
    if (words.len * 4 != out.len or g == 0 or scales.len * g != out.len) return error.RetrofitShape;
    if (biases) |bi| if (bi.len != scales.len) return error.RetrofitShape;
    for (out, 0..) |*x, k| {
        const q: f32 = @floatFromInt((words[k / 4] >> @intCast(8 * (k % 4))) & 0xFF);
        const b: f32 = if (biases) |bi| bi[k / g] else 0.0;
        x.* = q * scales[k / g] + b;
    }
}

/// The reference codes and scales of `rows` dequantized rows `x` [rows, K] at `I8-H<h>-RF` (side w): the formats'
/// oracle. The caller frees the result (`deinit(a)`).
pub fn reference(a: std.mem.Allocator, x: []const f32, rows: usize, k: usize, h: u32) !bf64.Quant {
    return bf64.quantize(a, .{ .h = h, .scale = .row }, .w, x, rows, k, true);
}

// ── tests ──

const testing = std.testing;

fn vectorRow(a: std.mem.Allocator, k: usize, seed: i64) ![]f32 {
    const x = try a.alloc(f32, k);
    for (x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@mod(@as(i64, @intCast(i)) * 73 + seed, 255) - 127)) / 16.0;
    return x;
}

test "pack retrofit: the I8-H256-RF and I8-H64-RF test vectors give their codes, scales and digest" {
    const a = testing.allocator;
    const Case = struct { k: usize, h: u32, seed: i64, scale: u32, head: [16]i8, tail: [8]i8, sum: i64, abs_sum: i64 };
    const cases = [_]Case{
        .{ .k = 256, .h = 256, .seed = 11, .scale = 0x3DDEFDFC, .head = .{ 36, 48, -8, 6, 9, 70, -20, -10, -62, 6, -66, 82, -88, -57, 69, 9 }, .tail = .{ 40, 18, -38, -69, -96, 51, -10, 3 }, .sum = 1077, .abs_sum = 8739 },
        .{ .k = 128, .h = 64, .seed = 5, .scale = 0x3DEE3C79, .head = .{ 83, 7, -50, 50, -4, 28, 19, 11, -45, 29, 29, 23, -61, -22, -4, 25 }, .tail = .{ -17, 13, 57, 57, -6, -47, 45, 0 }, .sum = 699, .abs_sum = 4017 },
    };
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    for (cases) |c| {
        const x = try vectorRow(a, c.k, c.seed);
        defer a.free(x);
        var q = try reference(a, x, 1, c.k, c.h);
        defer q.deinit(a);
        try testing.expectEqual(c.scale, @as(u32, @bitCast(q.s[0])));
        var sum: i64 = 0;
        var abs_sum: i64 = 0;
        for (q.q[0..c.k], 0..) |v, i| {
            if (i < 16) try testing.expectEqual(c.head[i], @as(i8, @intCast(v)));
            if (i >= c.k - 8) try testing.expectEqual(c.tail[i - (c.k - 8)], @as(i8, @intCast(v)));
            sum += v;
            abs_sum += @abs(v);
        }
        try testing.expectEqual(c.sum, sum);
        try testing.expectEqual(c.abs_sum, abs_sum);
        hasher.update(std.mem.sliceAsBytes(x));
        for (q.q[0..c.k]) |v| hasher.update(&[_]u8{@bitCast(@as(i8, @intCast(v)))});
        hasher.update(std.mem.asBytes(&q.s[0]));
    }
    var d: [32]u8 = undefined;
    hasher.final(&d);
    try testing.expectEqualStrings("d0545341b3f0d5306b3813a14f71ed43fb2256cc66bd679fdbd50b7e7f667b16", &std.fmt.bytesToHex(d, .lower));
}

test "pack retrofit: e4m3, ue8m0 and e2m1 decode to their values; NaN codes and bad shapes are refused" {
    try testing.expectEqual(@as(f32, 448.0), e4m3(0x7E).?);
    try testing.expectEqual(@as(f32, -448.0), e4m3(0xFE).?);
    try testing.expectEqual(@as(f32, 1.0), e4m3(0x38).?);
    try testing.expectEqual(std.math.ldexp(@as(f32, 1.0), -9), e4m3(0x01).?);
    try testing.expectEqual(@as(?f32, null), e4m3(0x7F));
    try testing.expectEqual(@as(?f32, null), e4m3(0xFF));
    try testing.expectEqual(@as(f32, 1.0), ue8m0(127));
    try testing.expectEqual(std.math.ldexp(@as(f32, 1.0), -127), ue8m0(0));
    try testing.expectEqual(@as(f32, 4.0), ue8m0(129));
    var out: [16]f32 = undefined;
    // NVFP4: nibbles 0..7 then 8..15 in two words, one scale 2.0 (e4m3 0x40).
    try nvfp4Row(&.{ 0x76543210, 0xFEDCBA98 }, &.{0x40}, &out);
    for (out, 0..) |v, i| try testing.expectEqual(2.0 * e2m1[i], v);
    // MXFP8: bytes 0x38 (1.0) under 2^1, and 0xB8 (-1.0).
    var out8: [32]f32 = undefined;
    const w8: [8]u32 = @splat(0xB838B838);
    try mxfp8Row(&w8, &.{128}, &out8);
    try testing.expectEqual(@as(f32, 2.0), out8[0]);
    try testing.expectEqual(@as(f32, -2.0), out8[1]);
    // Affine-8: q 255 * 0.5 + 1.0.
    var out_a: [4]f32 = undefined;
    try affine8Row(&.{0xFF00FF00}, &.{0.5}, &.{1.0}, 4, &out_a);
    try testing.expectEqualSlices(f32, &.{ 1.0, 128.5, 1.0, 128.5 }, &out_a);
    try testing.expectError(error.RetrofitNaN, nvfp4Row(&.{ 0, 0 }, &.{0x7F}, &out));
    try testing.expectError(error.RetrofitShape, mxfp8Row(&w8, &.{128}, &out));
}
