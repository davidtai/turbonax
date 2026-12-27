// SPDX-License-Identifier: Apache-2.0
//! Served HINT8 format definitions (`I8-H256-B256F`, `I8-H<h>-RF`, `Scale`, `Format`, `parse`,
//! `armsFor`) and retrofit source tags (`RetrofitSource`), exported by `turbonax_quant`.
//!
//! Host float64 oracles and planted-control studies live under `tests/ref/{w8a8_block_f64,retrofit}.zig`
//! and re-export these single-owner types.

const std = @import("std");

/// The scale term's kind: one f32 scale per row over all of K (`R`), or one f32 scale per row per K-block (`B`).
pub const Scale = enum { row, block };

/// Operand side for split formats (`B<b>F/RF`): activations (`.x`) take block scales, weights (`.w`) take per-row scales.
pub const Side = enum { x, w };

/// Largest power-of-two Hadamard block size in 32 .. 256 that divides `k`, or null.
pub fn maxHad(k: usize) ?u32 {
    if (k < 32) return null;
    const tz: u5 = @intCast(@min(@ctz(k), 8));
    const h: u32 = @as(u32, 1) << tz;
    return if (h >= 32) h else null;
}

/// One format name. `h` 0 is `R0` (no rotation).
pub const Format = struct {
    h: u32 = 0,
    scale: Scale,
    /// The K-block of `B` (0 for `R`).
    b: u32 = 0,
    /// `B<b>F/RF`: the weights take one f32 scale per row.
    wrow: bool = false,

    /// HINT8 at reduction depth `k`: 256-block integer quantization with Hadamard rotation (`I8-H256-B256F` when
    /// 256 | k and k > 256; layer-width `I8-H<k>-RF` when k <= 256 is a power of two; `I8-H<b>-B<b>F` at the largest
    /// power of two b <= 256 dividing k otherwise, e.g. `I8-H128-B128F` at k = 1,152).
    pub fn hint8(k: usize) ?Format {
        const h = maxHad(k) orelse return null;
        if (k == h) return .{ .h = h, .scale = .row };
        return .{ .h = h, .scale = .block, .b = h };
    }

    /// Full-row-scaled HINT8 (`I8-H<h>-RF`) at the largest power-of-two rotation h <= 256 dividing `k`.
    pub fn hint8Row(k: usize) ?Format {
        const h = maxHad(k) orelse return null;
        return .{ .h = h, .scale = .row };
    }

    /// The format's family (1 row-scaled RF, 2 block-scaled B<b>F), 0 for split or unrotated variants.
    pub fn family(f: Format) u8 {
        return switch (f.scale) {
            .row => if (f.h != 0) 1 else 0,
            .block => if (!f.wrow and f.h != 0) 2 else 0,
        };
    }

    /// The name, e.g. `I8-H256-B256F` or `I8-H256-B256F/RF`.
    pub fn name(f: Format, buf: []u8) []const u8 {
        return f.write(buf, false) catch "?";
    }

    /// The code form, e.g. `i8_h256_b256f` or `i8_h256_b256f_rf`.
    pub fn code(f: Format, buf: []u8) []const u8 {
        return f.write(buf, true) catch "?";
    }

    fn write(f: Format, buf: []u8, lower: bool) ![]const u8 {
        var w: std.Io.Writer = .fixed(buf);
        const sep: u8 = if (lower) '_' else '-';
        try w.writeAll(if (lower) "i8" else "I8");
        try w.writeByte(sep);
        if (f.h == 0) try w.writeAll(if (lower) "r0" else "R0") else try w.print("{s}{d}", .{ if (lower) "h" else "H", f.h });
        try w.writeByte(sep);
        switch (f.scale) {
            .row => try w.writeAll(if (lower) "rf" else "RF"),
            .block => {
                try w.print("{s}{d}{s}", .{ if (lower) "b" else "B", f.b, if (lower) "f" else "F" });
                if (f.wrow) try w.writeAll(if (lower) "_rf" else "/RF");
            },
        }
        return w.buffered();
    }

    /// Why the name is not valid at reduction depth `k`, or null.
    pub fn invalid(f: Format, k: usize) ?[]const u8 {
        if (k == 0) return "K must be at least 1";
        if (f.h != 0 and (!std.math.isPowerOfTwo(f.h) or f.h < 2 or f.h > 256 or k % f.h != 0))
            return "the rotation size must be a power of two up to 256 that divides K";
        switch (f.scale) {
            .row => {
                if (f.wrow or f.b != 0) return "R takes no block";
                if (k > 133144) return "R needs K <= 133144";
            },
            .block => {
                if (f.b != 32 and f.b != 64 and f.b != 128 and f.b != 256)
                    return "the K-block must be 32, 64, 128 or 256";
                if (k % f.b != 0) return "the K-block must divide K";
            },
        }
        return null;
    }
};

/// Parse a format in code form (`i8_h256_b256f`, `i8_h128_b128f_rf`, `i8_h256_rf`), or null.
pub fn parse(text: []const u8) ?Format {
    var it = std.mem.splitScalar(u8, text, '_');
    if (!std.mem.eql(u8, it.next() orelse return null, "i8")) return null;
    const rot = it.next() orelse return null;
    var f: Format = .{ .scale = .row };
    if (std.mem.eql(u8, rot, "r0")) {
        f.h = 0;
    } else {
        if (rot.len < 2 or rot[0] != 'h') return null;
        f.h = std.fmt.parseInt(u32, rot[1..], 10) catch return null;
    }
    const sc = it.next() orelse return null;
    if (std.mem.eql(u8, sc, "rf")) {
        if (it.next() != null) return null;
        return f;
    }
    if (sc.len < 3 or sc[0] != 'b' or sc[sc.len - 1] != 'f') return null;
    f.scale = .block;
    f.b = std.fmt.parseInt(u32, sc[1 .. sc.len - 1], 10) catch return null;
    if (it.next()) |wr| {
        if (!std.mem.eql(u8, wr, "rf")) return null;
        f.wrow = true;
    }
    if (it.next() != null) return null;
    return f;
}

/// The benchmark arms at reduction depth `k` into `buf` (names invalid at `k` are omitted, e.g. H256/B256 at K 1,152):
///   - HINT8 `I8-H256-B256F`, then `I8-H128-B128F`, `I8-H64-B64F`, `I8-H32-B32F`;
///   - row-scaled `I8-H256-RF` (or `I8-H128-RF` where 256 does not divide K);
///   - split `I8-H256-B256F/RF`, `I8-H128-B128F/RF` and `I8-H256-B128F`;
///   - unrotated references `I8-R0-B256F`, `I8-R0-B128F`, `I8-R0-B64F`, `I8-R0-RF`.
pub fn armsFor(k: usize, buf: []Format) []Format {
    var count: usize = 0;
    const add = struct {
        fn one(b: []Format, idx: *usize, f: Format, kk: usize) void {
            if (f.invalid(kk) != null or idx.* == b.len) return;
            for (b[0..idx.*]) |prev| if (std.meta.eql(prev, f)) return;
            b[idx.*] = f;
            idx.* += 1;
        }
    }.one;
    for ([_]u32{ 256, 128, 64, 32 }) |blk| add(buf, &count, .{ .h = blk, .scale = .block, .b = blk }, k);
    if (k % 256 == 0) add(buf, &count, .{ .h = 256, .scale = .row }, k) else add(buf, &count, .{ .h = 128, .scale = .row }, k);
    add(buf, &count, .{ .h = 256, .scale = .block, .b = 256, .wrow = true }, k);
    add(buf, &count, .{ .h = 128, .scale = .block, .b = 128, .wrow = true }, k);
    add(buf, &count, .{ .h = 256, .scale = .block, .b = 128 }, k);
    add(buf, &count, .{ .h = 0, .scale = .block, .b = 256 }, k);
    add(buf, &count, .{ .h = 0, .scale = .block, .b = 128 }, k);
    add(buf, &count, .{ .h = 0, .scale = .block, .b = 64 }, k);
    add(buf, &count, .{ .h = 0, .scale = .row }, k);
    return buf[0..count];
}

/// Source weight quantization format accepted by HINT8 retrofit converters.
pub const RetrofitSource = enum { nvfp4, mxfp8, affine8 };

test "hint8_format: Format.hint8, parse, name/code round-trip, invalid, and RetrofitSource" {
    const f_2048 = Format.hint8(2048) orelse return error.MissingHint8;
    try std.testing.expectEqual(@as(u32, 256), f_2048.h);
    try std.testing.expectEqual(Scale.block, f_2048.scale);
    try std.testing.expectEqual(@as(u32, 256), f_2048.b);
    try std.testing.expectEqual(@as(u8, 2), f_2048.family());
    var buf: [32]u8 = undefined;
    try std.testing.expectEqualStrings("I8-H256-B256F", f_2048.name(&buf));
    try std.testing.expectEqualStrings("i8_h256_b256f", f_2048.code(&buf));
    try std.testing.expectEqual(f_2048, parse("i8_h256_b256f").?);
    try std.testing.expectEqual(@as(?[]const u8, null), f_2048.invalid(2048));
    try std.testing.expect(f_2048.invalid(1152) != null);

    const f_rf = Format.hint8Row(1152) orelse return error.MissingHint8Row;
    try std.testing.expectEqual(@as(u32, 128), f_rf.h);
    try std.testing.expectEqual(Scale.row, f_rf.scale);
    try std.testing.expectEqual(@as(u8, 1), f_rf.family());
    try std.testing.expectEqual(f_rf, parse("i8_h128_rf").?);

    var arms_buf: [16]Format = undefined;
    const arms = armsFor(2048, &arms_buf);
    try std.testing.expect(arms.len >= 4);
    try std.testing.expectEqual(f_2048, arms[0]);

    const src: RetrofitSource = .mxfp8;
    try std.testing.expectEqual(RetrofitSource.mxfp8, src);
}
