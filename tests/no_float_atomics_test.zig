// SPDX-License-Identifier: Apache-2.0
//! Permanent CI guard: zero `atomic_float` anywhere in `groups/**/*.qkh.hpp`.
//! Float atomics are nondeterministic across repeated GPU runs and are forbidden in TurboNAX.

const std = @import("std");

test "audit: zero atomic_float anywhere in groups/**/*.qkh.hpp" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const cwd = std.Io.Dir.cwd();

    var dir = try cwd.openDir(io, "groups", .{ .iterate = true });
    defer dir.close(io);

    var walker = try dir.walk(allocator);
    defer walker.deinit();

    var checked: usize = 0;
    while (try walker.next(io)) |ent| {
        if (ent.kind != .file) continue;
        if (!std.mem.endsWith(u8, ent.path, ".qkh.hpp")) continue;
        const rel = try std.fmt.allocPrint(allocator, "groups/{s}", .{ent.path});
        defer allocator.free(rel);
        const src = try cwd.readFileAlloc(io, rel, allocator, .limited(4 * 1024 * 1024));
        defer allocator.free(src);
        checked += 1;

        var line_no: usize = 1;
        var it = std.mem.splitScalar(u8, src, '\n');
        while (it.next()) |raw_line| : (line_no += 1) {
            const line = if (std.mem.indexOf(u8, raw_line, "//")) |cpos| raw_line[0..cpos] else raw_line;
            if (std.mem.indexOf(u8, line, "atomic_float") != null) {
                std.debug.print("FAIL: forbidden nondeterministic atomic_float in {s}:{d}: {s}\n", .{ rel, line_no, line });
                return error.NondeterministicFloatAtomicForbidden;
            }
        }
    }
    try std.testing.expect(checked >= 50);
}
