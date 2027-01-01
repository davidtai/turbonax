// SPDX-License-Identifier: Apache-2.0
//! `qpk` builds with the quicksilver of `quickpack.yaml` and `quickpack.lock`, plain `zig build` with the one of
//! `build.zig.zon`. This test keeps the version of this package and the commit of quicksilver equal in all three.

const std = @import("std");

const REV_KEY = "repo: quicksilver-ai/quicksilver\n    rev: ";

fn valueAfter(text: []const u8, key: []const u8) ![]const u8 {
    const at = std.mem.indexOf(u8, text, key) orelse return error.MissingKey;
    return std.mem.sliceTo(text[at + key.len ..], '\n');
}

fn checkFiles(manifest: []const u8, lock: []const u8, zon: []const u8) !void {
    var buf: [256]u8 = undefined;
    const version = try valueAfter(manifest, "\n  version: ");
    if (std.mem.indexOf(u8, zon, try std.fmt.bufPrint(&buf, "\n    .version = \"{s}\",", .{version})) == null)
        return error.VersionsDiffer;

    const rev = try valueAfter(manifest, REV_KEY);
    if (rev.len != 40) return error.NotAFullCommit;
    if (std.mem.indexOf(u8, zon, try std.fmt.bufPrint(&buf, "/quicksilver-ai/quicksilver.git#{s}\"", .{rev})) == null)
        return error.QuicksilverCommitsDiffer;

    var commits: usize = 0;
    var lines = std.mem.tokenizeScalar(u8, lock, '\n');
    while (lines.next()) |line| {
        const commit = std.mem.cutPrefix(u8, std.mem.trimStart(u8, line, " "), "commit: ") orelse continue;
        if (!std.mem.eql(u8, commit, rev)) return error.LockIsOld;
        commits += 1;
    }
    if (commits == 0) return error.LockIsOld;
}

fn read(path: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(std.testing.io, path, std.testing.allocator, .limited(1024 * 1024));
}

test "package manifest: version and quicksilver commit are the same in quickpack.yaml, quickpack.lock and build.zig.zon" {
    const alloc = std.testing.allocator;
    const manifest = try read("quickpack.yaml");
    defer alloc.free(manifest);
    const lock = try read("quickpack.lock");
    defer alloc.free(lock);
    const zon = try read("build.zig.zon");
    defer alloc.free(zon);
    checkFiles(manifest, lock, zon) catch |err| {
        std.debug.print("{t}: set the commit in quickpack.yaml and build.zig.zon, then run `qpk lock`\n", .{err});
        return err;
    };
}

test "package manifest: the check catches another version, another commit, a short commit and an old lock" {
    const a: [40]u8 = @splat('a');
    const b: [40]u8 = @splat('b');
    const manifest = "package:\n  version: 3.0.0\nlibs:\n  quicksilver:\n    " ++ REV_KEY ++ a ++ "\n";
    const zon = ".{\n    .version = \"3.0.0\",\n    .url = \"git+https://github.com/quicksilver-ai/quicksilver.git#" ++ a ++ "\",\n}\n";
    const lock = "packages:\n        commit: " ++ a ++ "\n";
    try checkFiles(manifest, lock, zon);

    const other_version = ".{\n    .version = \"3.0.1\",\n    .url = \"git+https://github.com/quicksilver-ai/quicksilver.git#" ++ a ++ "\",\n}\n";
    const other_commit = ".{\n    .version = \"3.0.0\",\n    .url = \"git+https://github.com/quicksilver-ai/quicksilver.git#" ++ b ++ "\",\n}\n";
    try std.testing.expectError(error.VersionsDiffer, checkFiles(manifest, lock, other_version));
    try std.testing.expectError(error.QuicksilverCommitsDiffer, checkFiles(manifest, lock, other_commit));
    try std.testing.expectError(error.LockIsOld, checkFiles(manifest, lock ++ "        commit: " ++ b ++ "\n", zon));
    try std.testing.expectError(error.LockIsOld, checkFiles(manifest, "packages:\n", zon));
    try std.testing.expectError(error.NotAFullCommit, checkFiles("package:\n  version: 3.0.0\n    " ++ REV_KEY ++ "aaaa\n", lock, zon));
}
