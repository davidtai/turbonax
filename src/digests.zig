//! The Metal texts' digests: `src/digests.txt` holds the sha256 of every .metal file under src/ (`shasum -a 256`
//! format, paths from src/), so a consumer can name the exact kernel bytes a pin ships, and a text cannot change
//! without its line changing in the same commit. MLX-free; `zig build test` runs it.

const std = @import("std");

const Listed = struct { path: []const u8, digest: []const u8, text: []const u8 };

const listed: []const Listed = blk: {
    @setEvalBranchQuota(1_000_000);
    var out: []const Listed = &.{};
    var lines = std.mem.tokenizeScalar(u8, @embedFile("digests.txt"), '\n');
    while (lines.next()) |line| out = out ++ [_]Listed{.{ .path = line[66..], .digest = line[0..64], .text = @embedFile(line[66..]) }};
    const final = out[0..out.len].*;
    break :blk &final;
};

test "every kernel file still has the bytes digests.txt records" {
    for (listed) |f| {
        var h: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(f.text, &h, .{});
        const hex = std.fmt.bytesToHex(h, .lower);
        if (!std.mem.eql(u8, &hex, f.digest)) {
            std.debug.print("kernel text changed; its digests.txt line is now:\n{s}  {s}\n", .{ &hex, f.path });
            return error.KernelDigestMismatch;
        }
    }
}

test "every .metal file under src/ is in digests.txt" {
    const io = std.testing.io;
    var dir = try std.Io.Dir.cwd().openDir(io, "src", .{ .iterate = true });
    defer dir.close(io);
    var walker = try dir.walk(std.testing.allocator);
    defer walker.deinit();
    while (try walker.next(io)) |e| {
        if (e.kind != .file or !std.mem.endsWith(u8, e.path, ".metal")) continue;
        for (listed) |f| {
            if (std.mem.eql(u8, f.path, e.path)) break;
        } else {
            std.debug.print("src/{s} is missing from src/digests.txt\n", .{e.path});
            return error.KernelFileUnlisted;
        }
    }
}
