//! The correctness tests' operands and references (int8 and bf16, the library's two kinds). Operands are made on the
//! CPU from a seed, so a reference reads the same bytes the GPU reads: exact integer sums for int8 x int8, float64 dot
//! products for bf16. No MLX here (src/arrays.zig makes the arrays).

const std = @import("std");

/// An operand element format, as stored.
pub const Elem = enum { bf16, i8 };

/// The bytes of `rows` rows of `cols` values of `k`.
pub fn sizeOf(k: Elem, rows: usize, cols: usize) usize {
    return rows * cols * @as(usize, if (k == .bf16) 2 else 1);
}

/// bf16 bits of `v`, rounded to nearest even.
pub fn bf16Bits(v: f32) u16 {
    const u: u32 = @bitCast(v);
    return @truncate((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
}

pub fn bf16Value(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

/// Fills `buf` with random values of `k`, as stored: normal bf16; int8 from -127 to 127.
pub fn fill(k: Elem, buf: []u8, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    switch (k) {
        .bf16 => {
            var i: usize = 0;
            while (i + 1 < buf.len) : (i += 2) std.mem.writeInt(u16, buf[i..][0..2], bf16Bits(r.floatNorm(f32)), .little);
        },
        .i8 => {
            for (buf) |*b| b.* = @bitCast(r.intRangeAtMost(i8, -127, 127));
        },
    }
}

/// Random f32 values in [lo, lo + span).
pub fn fillF32(buf: []f32, seed: u64, lo: f32, span: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    for (buf) |*v| v.* = lo + span * r.float(f32);
}

/// The float64 dot product of row i of bf16 `a` and row j of bf16 `b` (both [*, kdim]) and the sum of its terms'
/// magnitudes.
pub const Dot = struct { ref: f64, mag: f64 };

pub fn dotBf16(a: []const u8, b: []const u8, kdim: usize, i: usize, j: usize) Dot {
    var ref: f64 = 0;
    var mag: f64 = 0;
    for (0..kdim) |c| {
        const x: f64 = bf16Value(std.mem.readInt(u16, a[2 * (i * kdim + c) ..][0..2], .little));
        const y: f64 = bf16Value(std.mem.readInt(u16, b[2 * (j * kdim + c) ..][0..2], .little));
        ref += x * y;
        mag += @abs(x * y);
    }
    return .{ .ref = ref, .mag = mag };
}

/// The exact integer sum of row i of int8 `a` and row j of int8 `b` (both [*, kdim]).
pub fn sumI8(a: []const u8, b: []const u8, kdim: usize, i: usize, j: usize) i64 {
    var acc: i64 = 0;
    const ra = a[i * kdim ..][0..kdim];
    const rb = b[j * kdim ..][0..kdim];
    for (ra, rb) |x, y| acc += @as(i64, @as(i8, @bitCast(x))) * @as(i64, @as(i8, @bitCast(y)));
    return acc;
}

test "turbonax host: bf16 rounds to nearest even; the int8 sum and the bf16 dot product" {
    try std.testing.expectEqual(@as(u16, 0x3F80), bf16Bits(1.0));
    try std.testing.expectEqual(@as(u16, 0x3F80), bf16Bits(@bitCast(@as(u32, 0x3F808000)))); // a tie: stays even
    try std.testing.expectEqual(@as(u16, 0x3F82), bf16Bits(@bitCast(@as(u32, 0x3F818000)))); // a tie: up to even
    const a = [_]u8{ 0x7F, 0x81 }; // 127, -127
    const b = [_]u8{ 0x02, 0x03 }; // 2, 3
    try std.testing.expectEqual(@as(i64, 127 * 2 - 127 * 3), sumI8(&a, &b, 2, 0, 0));
    const x = [_]u8{ 0x80, 0x3F, 0x00, 0x40 }; // 1.0, 2.0
    const d = dotBf16(&x, &x, 2, 0, 0);
    try std.testing.expectEqual(@as(f64, 5), d.ref);
}
