//! Host-side operands and references for the tests and benches. Operands are made on the CPU from a seed, so a
//! reference reads the same bytes the GPU reads. The references are float64
//! dot products (integer sums for int8 x int8) over the stored values. No MLX here (src/arrays.zig makes the arrays).

const std = @import("std");

/// An operand element format, as stored: bf16, half, int8, int4 (`int4b_format`), fp4 e2m1, fp8 e4m3 and e5m2. The
/// 4-bit formats hold two values a byte.
pub const Elem = enum { bf16, f16, i8, i4, fp4, e4m3, e5m2 };

pub fn bitsOf(k: Elem) usize {
    return switch (k) {
        .bf16, .f16 => 16,
        .i8, .e4m3, .e5m2 => 8,
        .i4, .fp4 => 4,
    };
}

/// The bytes of `rows` rows of `cols` values of `k`.
pub fn sizeOf(k: Elem, rows: usize, cols: usize) usize {
    return rows * cols * bitsOf(k) / 8;
}

/// bf16 bits of `v`, rounded to nearest even.
pub fn bf16Bits(v: f32) u16 {
    const u: u32 = @bitCast(v);
    return @truncate((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
}

pub fn bf16Value(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

/// Fills `buf` with random values of `k`, as stored: normal bf16 and half; int8 from -127 to 127 (from -8 to 8 with
/// `small`, so long loops of sums stay inside int32); random bytes for the 4-bit formats; fp8 bytes below 0x70 (finite,
/// |v| < 128 for e4m3 and < 32768 for e5m2).
pub fn fill(k: Elem, buf: []u8, seed: u64, small: bool) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    switch (k) {
        .bf16, .f16 => {
            var i: usize = 0;
            while (i + 1 < buf.len) : (i += 2) {
                const v = r.floatNorm(f32);
                const bits: u16 = if (k == .bf16) bf16Bits(v) else @bitCast(@as(f16, @floatCast(v)));
                std.mem.writeInt(u16, buf[i..][0..2], bits, .little);
            }
        },
        .i8 => {
            const lim: i8 = if (small) 8 else 127;
            for (buf) |*b| b.* = @bitCast(r.intRangeAtMost(i8, -lim, lim));
        },
        .i4, .fp4 => r.bytes(buf),
        .e4m3, .e5m2 => {
            for (buf) |*b| b.* = r.uintLessThan(u8, 0x70);
        },
    }
}

/// ue8m0 block-scale bytes from 2^-7 to 2^7, one a 32-deep block.
pub fn fillScales(buf: []u8, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    for (buf) |*b| b.* = 120 + r.uintLessThan(u8, 15);
}

/// Random f32 values in [lo, lo + span).
pub fn fillF32(buf: []f32, seed: u64, lo: f32, span: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    for (buf) |*v| v.* = lo + span * r.float(f32);
}

const e2m1 = [8]f64{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };

fn fp8(b: u8, e5: bool) f64 {
    const s: f64 = if (b & 0x80 != 0) -1 else 1;
    if (e5) {
        const e: i32 = (b >> 2) & 31;
        const m: f64 = @floatFromInt(b & 3);
        return s * if (e == 0) m / 4 * std.math.pow(f64, 2, -14) else (1 + m / 4) * std.math.pow(f64, 2, @floatFromInt(e - 15));
    }
    const e: i32 = (b >> 3) & 15;
    const m: f64 = @floatFromInt(b & 7);
    return s * if (e == 0) m / 8 * std.math.pow(f64, 2, -6) else (1 + m / 8) * std.math.pow(f64, 2, @floatFromInt(e - 7));
}

/// Element (row, col) of a stored [rows, cols] operand of `k`; `lo` puts element 2j in byte j's low nibble.
pub fn elem(k: Elem, p: []const u8, cols: usize, row: usize, col: usize, lo: bool) f64 {
    const i = row * cols + col;
    return switch (k) {
        .bf16 => bf16Value(std.mem.readInt(u16, p[2 * i ..][0..2], .little)),
        .f16 => @as(f16, @bitCast(std.mem.readInt(u16, p[2 * i ..][0..2], .little))),
        .i8 => @floatFromInt(@as(i8, @bitCast(p[i]))),
        .e4m3 => fp8(p[i], false),
        .e5m2 => fp8(p[i], true),
        .i4, .fp4 => blk: {
            const byte = p[i / 2];
            const nib: u8 = if ((i % 2 == 0) == lo) byte & 15 else byte >> 4;
            if (k == .i4) break :blk @floatFromInt(@as(i8, @bitCast(nib << 4)) >> 4);
            const v = e2m1[nib & 7];
            break :blk if (nib & 8 != 0) -v else v;
        },
    };
}

/// The scale of element (row, col) from ue8m0 bytes, one a 32-deep block (1 without scales).
pub fn mxScale(p: ?[]const u8, kdim: usize, row: usize, col: usize) f64 {
    const s = p orelse return 1;
    return std.math.pow(f64, 2, @as(f64, @floatFromInt(s[row * (kdim / 32) + col / 32])) - 127);
}

/// The float64 dot product of row i of `a` and row j of `b` (both [*, kdim]) and the sum of its terms' magnitudes.
pub const Dot = struct { ref: f64, mag: f64 };

pub fn dot(ka: Elem, a: []const u8, as: ?[]const u8, kb: Elem, b: []const u8, bs: ?[]const u8, kdim: usize, i: usize, j: usize, lo: bool) Dot {
    var ref: f64 = 0;
    var mag: f64 = 0;
    for (0..kdim) |c| {
        const x = elem(ka, a, kdim, i, c, lo) * mxScale(as, kdim, i, c);
        const y = elem(kb, b, kdim, j, c, lo) * mxScale(bs, kdim, j, c);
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

test "turbonax host: bf16 rounds to nearest even; int4 and fp4 nibbles decode" {
    try std.testing.expectEqual(@as(u16, 0x3F80), bf16Bits(1.0));
    try std.testing.expectEqual(@as(u16, 0x3F80), bf16Bits(@bitCast(@as(u32, 0x3F808000)))); // a tie: stays even
    try std.testing.expectEqual(@as(u16, 0x3F82), bf16Bits(@bitCast(@as(u32, 0x3F818000)))); // a tie: up to even
    const p = [_]u8{0xF1};
    try std.testing.expectEqual(@as(f64, 1), elem(.i4, &p, 2, 0, 0, true));
    try std.testing.expectEqual(@as(f64, -1), elem(.i4, &p, 2, 0, 1, true));
    try std.testing.expectEqual(@as(f64, 0.5), elem(.fp4, &p, 2, 0, 0, true));
    try std.testing.expectEqual(@as(f64, -6), elem(.fp4, &p, 2, 0, 1, true));
}
