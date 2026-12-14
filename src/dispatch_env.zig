//! Environment parsing for kernel dispatch. Callers own caching and alias precedence.
const std = @import("std");

/// Exact, lowercase booleans. GDN historically treats padded values as invalid.
pub fn flag(name: [*:0]const u8, fallback: bool) bool {
    const raw = std.c.getenv(name) orelse return fallback;
    return parseFlag(std.mem.span(raw), fallback);
}

fn parseFlag(value: []const u8, fallback: bool) bool {
    if (std.mem.eql(u8, value, "1") or std.mem.eql(u8, value, "true")) return true;
    if (std.mem.eql(u8, value, "0") or std.mem.eql(u8, value, "false")) return false;
    return fallback;
}

/// QSA accepts a leading 0 or 1 even if more bytes follow.
pub fn leadingFlag(name: [*:0]const u8) ?bool {
    const raw = std.c.getenv(name) orelse return null;
    return parseLeadingFlag(raw[0]);
}

fn parseLeadingFlag(first: u8) ?bool {
    return switch (first) {
        '0' => false,
        '1' => true,
        else => null,
    };
}

/// HC and HINT4L single-digit modes allow surrounding whitespace but no signs or padding.
pub fn mode(name: [*:0]const u8, comptime allowed: []const u8, fallback: u8) u8 {
    const raw = std.c.getenv(name) orelse return fallback;
    return parseMode(std.mem.span(raw), allowed, fallback);
}

pub fn parseMode(raw: []const u8, comptime allowed: []const u8, fallback: u8) u8 {
    const value = std.mem.trim(u8, raw, " \t\r\n");
    if (value.len != 1 or std.mem.indexOfScalar(u8, allowed, value[0]) == null) return fallback;
    return value[0] - '0';
}

test "dispatch flags preserve default-on and default-off behavior" {
    for ([_][]const u8{ "1", "true" }) |value| try std.testing.expect(parseFlag(value, false));
    for ([_][]const u8{ "0", "false" }) |value| try std.testing.expect(!parseFlag(value, true));
    for ([_][]const u8{ "", "TRUE", " 1", "false ", "2" }) |value| {
        try std.testing.expect(parseFlag(value, true));
        try std.testing.expect(!parseFlag(value, false));
    }
}

test "dispatch modes preserve sparse choices and reject integer spellings" {
    for ([_][]const u8{ "", " ", "1", "4", "05", "+5", "-1", "5x" }) |value| {
        try std.testing.expectEqual(@as(u8, 2), parseMode(value, "025", 2));
    }
    try std.testing.expectEqual(@as(u8, 5), parseMode(" \t5\r\n", "025", 2));
    try std.testing.expectEqual(@as(u8, 0), parseMode("0", "025", 2));
    try std.testing.expectEqual(@as(u8, 1), parseMode("3", "124", 1));
    try std.testing.expectEqual(@as(u8, 2), parseMode("3", "124", 2));
    try std.testing.expectEqual(@as(u8, 8), parseMode("8", "012345678", 0));
}

test "QSA reads the first byte while HC requires an exact trimmed digit" {
    try std.testing.expect(parseLeadingFlag('1') == true);
    try std.testing.expect(parseLeadingFlag('0') == false);
    try std.testing.expect(parseLeadingFlag(' ') == null);
    try std.testing.expect(parseLeadingFlag(0) == null);
    try std.testing.expectEqual(@as(u8, 0), parseMode("1x", "01", 0));
    try std.testing.expectEqual(@as(u8, 1), parseMode(" 1 ", "01", 0));
    try std.testing.expectEqual(@as(u8, 1), parseMode("false", "01", 1));
}
