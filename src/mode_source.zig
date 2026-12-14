//! MLX copies a custom kernel's source at each apply. At kernel creation,
//! opt-in trim inactive members of these three known mode chains (`TNX_MODE_SOURCE=1`
//! to enable, `=2` for verbose logging; default OFF to preserve shared Metal libs).
//! Retain the common prologue and the final arm through EOF (including all enclosing directives).
const std = @import("std");

pub fn forKernel(src: [:0]const u8, header: [*:0]const u8, comptime key: []const u8, comptime last: []const u8) ?[:0]u8 {
    const flag = std.c.getenv("TNX_MODE_SOURCE") orelse return null;
    if (flag[0] != '1' and flag[0] != '2') return null;
    const verbose = (flag[0] == '2');
    const body = select(src, std.mem.span(header), key, last) orelse return null;
    if (verbose) std.debug.print("[MODE_SOURCE] {s} {d} -> {d}\n", .{ key, src.len, body.len });
    return body;
}

fn select(src: []const u8, hdr: []const u8, comptime key: []const u8, comptime last: []const u8) ?[:0]u8 {
    const define = "#define " ++ key ++ " ";
    const first = "\n#if " ++ key ++ " == 1\n";
    const next = "\n#elif " ++ key ++ " == ";
    const tail = next ++ last ++ "\n";
    const off = std.mem.find(u8, hdr, define) orelse return null;
    const val = hdr[off + define.len ..];
    const mode = val[0 .. std.mem.findScalar(u8, val, '\n') orelse return null];
    if (mode.len == 0 or mode.len > 2 or std.mem.findNone(u8, mode, "0123456789") != null) return null;
    const begin = std.mem.find(u8, src, first) orelse return null;
    const end = std.mem.findLast(u8, src, tail) orelse return null;
    if (end <= begin) return null;
    const a = std.heap.c_allocator;
    if (std.mem.eql(u8, mode, last)) {
        return std.fmt.allocPrintSentinel(a, "{s}\n#if {s}", .{ src[0..begin], src[end + "\n#elif ".len ..] }, 0) catch null;
    }
    var buf: [96]u8 = undefined;
    const start = if (std.mem.eql(u8, mode, "1")) begin + first.len else blk: {
        const marker = std.fmt.bufPrint(&buf, next ++ "{s}\n", .{mode}) catch return null;
        const i = std.mem.findPos(u8, src, begin, marker) orelse return null;
        break :blk i + marker.len;
    };
    if (start > end) return null;
    const stop = std.mem.findPos(u8, src, start, next) orelse return null;
    if (stop > end) return null;
    return std.fmt.allocPrintSentinel(a, "{s}\n#if " ++ key ++ " == {s}\n{s}{s}", .{
        src[0..begin], mode, src[start..stop], src[end..],
    }, 0) catch null;
}

test "mode source keeps common prelude nested conditionals and trailing cleanup" {
    const src = "pre\n#if K == 1\nbad\n#elif K == 2\n#if V\nok\n#endif\n#elif K == 3\nmore\n#endif\npost";
    const chosen1 = select(src, "#define K 1\n", "K", "3") orelse return error.MissingMode;
    defer std.heap.c_allocator.free(chosen1);
    try std.testing.expectEqualStrings("pre\n#if K == 1\nbad\n#elif K == 3\nmore\n#endif\npost", chosen1);
    const chosen2 = select(src, "#define K 2\n", "K", "3") orelse return error.MissingMode;
    defer std.heap.c_allocator.free(chosen2);
    try std.testing.expectEqualStrings("pre\n#if K == 2\n#if V\nok\n#endif\n#elif K == 3\nmore\n#endif\npost", chosen2);
    const chosen3 = select(src, "#define K 3\n", "K", "3") orelse return error.MissingMode;
    defer std.heap.c_allocator.free(chosen3);
    try std.testing.expectEqualStrings("pre\n#if K == 3\nmore\n#endif\npost", chosen3);
    try std.testing.expect(select(src, "#define K 4\n", "K", "3") == null);
}
