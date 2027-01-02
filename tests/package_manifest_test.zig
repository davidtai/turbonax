// SPDX-License-Identifier: Apache-2.0
//! `qpk` installs the packages that `quickpack.yaml` names, and `build.zig.zon` says where the build finds them. This test
//! keeps the version of this package and the list of packages equal in `quickpack.yaml`, `quickpack.lock` and `build.zig.zon`.

const std = @import("std");

fn valueAfter(text: []const u8, key: []const u8) ![]const u8 {
    const at = std.mem.indexOf(u8, text, key) orelse return error.MissingKey;
    return std.mem.sliceTo(text[at + key.len ..], '\n');
}

fn has(text: []const u8, comptime fmt: []const u8, args: anytype) !bool {
    var buf: [256]u8 = undefined;
    return std.mem.indexOf(u8, text, try std.fmt.bufPrint(&buf, fmt, args)) != null;
}

fn checkFiles(manifest: []const u8, lock: []const u8, zon: []const u8) !void {
    if (!try has(zon, "\n    .version = \"{s}\",", .{try valueAfter(manifest, "\n  version: ")})) return error.VersionsDiffer;

    const at = std.mem.indexOf(u8, manifest, "\nlibs:\n") orelse return error.NoPackages;
    var packages: usize = 0;
    var lines = std.mem.splitScalar(u8, manifest[at + "\nlibs:\n".len ..], '\n');
    while (lines.next()) |line| {
        if (line.len > 0 and line[0] != ' ') break;
        if (line.len < 4 or line[2] == ' ' or line[2] == '#') continue;
        const name = std.mem.cutSuffix(u8, line[2..], ":") orelse return error.BadName;
        packages += 1;
        var buf: [64]u8 = undefined;
        const zig_name = buf[0..std.mem.replacementSize(u8, name, "-", "_")];
        _ = std.mem.replace(u8, name, "-", "_", zig_name);
        if (!try has(zon, " .{s} = .{{ .path = \"../{s}\" }},", .{ zig_name, name })) return error.PackagesDiffer;
        if (!try has(zon, " .own_{s} = .{{ .path = \".quickpack/libs/{s}\" }},", .{ zig_name, name })) return error.PackagesDiffer;
        if (!try has(lock, "\n      {s}:\n", .{name})) return error.LockIsOld;
    }
    if (packages == 0) return error.NoPackages;
    if (std.mem.count(u8, zon, ".path = \"") != 2 * packages) return error.PackagesDiffer;
}

fn read(path: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(std.testing.io, path, std.testing.allocator, .limited(1024 * 1024));
}

test "package manifest: version and packages are the same in quickpack.yaml, quickpack.lock and build.zig.zon" {
    const alloc = std.testing.allocator;
    const manifest = try read("quickpack.yaml");
    defer alloc.free(manifest);
    const lock = try read("quickpack.lock");
    defer alloc.free(lock);
    const zon = try read("build.zig.zon");
    defer alloc.free(zon);
    checkFiles(manifest, lock, zon) catch |err| {
        std.debug.print("{t}: change quickpack.yaml and build.zig.zon together, then run `qpk lock`\n", .{err});
        return err;
    };
}

test "package manifest: the check catches another version, a missing or extra package, and an old lock" {
    const manifest = "package:\n  version: 3.0.0\nlibs:\n  # A comment.\n  qs-a:\n    source: github\n";
    const version = ".{\n    .version = \"3.0.0\",\n";
    const a = "        .qs_a = .{ .path = \"../qs-a\" },\n";
    const own_a = "        .own_qs_a = .{ .path = \".quickpack/libs/qs-a\" },\n";
    const lock = "    packages:\n      qs-a:\n        kind: libs\n";
    try checkFiles(manifest, lock, version ++ a ++ own_a);

    try std.testing.expectError(error.VersionsDiffer, checkFiles(manifest, lock, ".{\n    .version = \"3.0.1\",\n" ++ a ++ own_a));
    try std.testing.expectError(error.PackagesDiffer, checkFiles(manifest, lock, version ++ a));
    try std.testing.expectError(error.PackagesDiffer, checkFiles(manifest, lock, version ++ own_a));
    try std.testing.expectError(error.PackagesDiffer, checkFiles(manifest, lock, version ++ a ++ own_a ++ "        .b = .{ .path = \"../b\" },\n"));
    try std.testing.expectError(error.LockIsOld, checkFiles(manifest, "    packages:\n", version ++ a ++ own_a));
    try std.testing.expectError(error.NoPackages, checkFiles("package:\n  version: 3.0.0\nlibs:\n", lock, version));
}
