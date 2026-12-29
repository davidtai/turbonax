// SPDX-License-Identifier: Apache-2.0
//! Guards `tests/ref/v1/`, the v1 kernel texts that GPU gates still compare with (`zig build test`, no GPU):
//!   - every file has the bytes that `ORIGIN.txt` records, and every file there is listed;
//!   - a text that derives from MLX keeps its Apple copyright and MIT header, and NOTICE names it;
//!   - nothing outside `tests/` reads the folder, except `NOTICE` (attribution list) and
//!     `scripts/gen_served_dispatch_table.py` (test-table generator checking v1 define rules).

const std = @import("std");

const DIR = "tests/ref/v1";
/// How a path to the folder looks from anywhere in the repository.
const NEEDLE = "ref/v1";

const Entry = struct { digest: []const u8, path: []const u8, mlx: bool };

/// One line of `ORIGIN.txt`, or null for a comment.
fn parseLine(line: []const u8) !?Entry {
    if (line.len == 0 or line[0] == '#') return null;
    var it = std.mem.tokenizeSequence(u8, line, "  ");
    const digest = it.next() orelse return error.BadOriginLine;
    const path = it.next() orelse return error.BadOriginLine;
    const class = it.next() orelse return error.BadOriginLine;
    const origin = it.next() orelse return error.BadOriginLine;
    if (digest.len != 64 or origin.len == 0) return error.BadOriginLine;
    const mlx = if (std.mem.eql(u8, class, "mlx")) true else if (std.mem.eql(u8, class, "own")) false else return error.BadOriginLine;
    return .{ .digest = digest, .path = path, .mlx = mlx };
}

fn digestMatches(text: []const u8, digest: []const u8) bool {
    var h: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(text, &h, .{});
    return std.mem.eql(u8, &std.fmt.bytesToHex(h, .lower), digest);
}

/// Whether the first 14 lines carry Apple's copyright and the MIT license.
fn hasMlxHeader(text: []const u8) bool {
    var lines = std.mem.splitScalar(u8, text, '\n');
    var apple = false;
    var mit = false;
    for (0..14) |_| {
        const line = lines.next() orelse break;
        if (std.mem.indexOf(u8, line, "Copyright") != null and std.mem.indexOf(u8, line, "Apple Inc.") != null) apple = true;
        if (std.mem.indexOf(u8, line, "MIT") != null) mit = true;
    }
    return apple and mit;
}

fn checkEntry(e: Entry, text: []const u8, notice: []const u8) !void {
    if (!digestMatches(text, e.digest)) return error.V1ReferenceChanged;
    if (!e.mlx) return;
    if (!hasMlxHeader(text)) return error.MissingMlxAttributionHeader;
    var buf: [256]u8 = undefined;
    if (std.mem.indexOf(u8, notice, try std.fmt.bufPrint(&buf, "{s}/{s}", .{ DIR, e.path })) == null) return error.MissingNoticeEntry;
}

fn checkOutsideText(text: []const u8) !void {
    if (std.mem.indexOf(u8, text, NEEDLE) != null) return error.V1ReferenceUsedOutsideTests;
}

fn read(path: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(std.testing.io, path, std.testing.allocator, .limited(64 * 1024 * 1024));
}

test "v1 reference: every listed text is unchanged, attributed, and every text is listed" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const origin = try read(DIR ++ "/ORIGIN.txt");
    defer alloc.free(origin);
    const notice = try read("NOTICE");
    defer alloc.free(notice);

    var listed: std.StringHashMapUnmanaged(void) = .empty;
    defer listed.deinit(alloc);
    var lines = std.mem.splitScalar(u8, origin, '\n');
    while (lines.next()) |line| {
        const e = (try parseLine(line)) orelse continue;
        const path = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ DIR, e.path });
        defer alloc.free(path);
        const text = try read(path);
        defer alloc.free(text);
        checkEntry(e, text, notice) catch |err| {
            std.debug.print("{s}: {t}\n", .{ path, err });
            return err;
        };
        try listed.put(alloc, e.path, {});
    }

    var dir = try std.Io.Dir.cwd().openDir(io, DIR, .{ .iterate = true });
    defer dir.close(io);
    var walker = try dir.walk(alloc);
    defer walker.deinit();
    var found: usize = 0;
    while (try walker.next(io)) |f| {
        if (f.kind != .file or std.mem.eql(u8, f.path, "ORIGIN.txt")) continue;
        if (!listed.contains(f.path)) {
            std.debug.print("{s}/{s} is missing from ORIGIN.txt\n", .{ DIR, f.path });
            return error.V1ReferenceUnlisted;
        }
        found += 1;
    }
    try std.testing.expect(found > 0);
    try std.testing.expectEqual(listed.count(), found);
}

test "v1 reference: nothing outside tests/ names the folder" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var files: usize = 0;
    for ([_][]const u8{ "groups", "tools", "scripts", "docs", ".github" }) |root| {
        var dir = std.Io.Dir.cwd().openDir(io, root, .{ .iterate = true }) catch |err| {
            // A package holds only the `.paths` of build.zig.zon, and these two are not among them.
            const unpackaged = std.mem.eql(u8, root, "docs") or std.mem.eql(u8, root, ".github");
            if (err == error.FileNotFound and unpackaged) continue;
            return err;
        };
        defer dir.close(io);
        var walker = try dir.walk(alloc);
        defer walker.deinit();
        while (try walker.next(io)) |f| {
            if (f.kind != .file) continue;
            const path = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ root, f.path });
            defer alloc.free(path);
            if (std.mem.eql(u8, path, "scripts/gen_served_dispatch_table.py")) continue;
            const text = try read(path);
            defer alloc.free(text);
            checkOutsideText(text) catch |err| {
                std.debug.print("{s} names the v1 reference folder; only tests/ may\n", .{path});
                return err;
            };
            files += 1;
        }
    }
    for ([_][]const u8{ "build.zig", "build.zig.zon", "README.md" }) |path| {
        const text = try read(path);
        defer alloc.free(text);
        try checkOutsideText(text);
        files += 1;
    }
    // An empty walk would pass without a check.
    try std.testing.expect(files > 100);
}

test "v1 reference: the checks catch a changed text, a lost header, a lost NOTICE line, a use outside tests and a bad line" {
    const text = "// Copyright (c) 2024 Apple Inc.\n// MIT\nkernel void k() {}\n";
    var h: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(text, &h, .{});
    const hex = std.fmt.bytesToHex(h, .lower);
    const good: Entry = .{ .digest = &hex, .path = "a/k.metal", .mlx = true };
    try checkEntry(good, text, "tests/ref/v1/a/k.metal");
    try std.testing.expectError(error.V1ReferenceChanged, checkEntry(good, text ++ " ", "tests/ref/v1/a/k.metal"));
    try std.testing.expectError(error.MissingNoticeEntry, checkEntry(good, text, "nothing"));

    const bare = "kernel void k() {}\n";
    std.crypto.hash.sha2.Sha256.hash(bare, &h, .{});
    const bare_hex = std.fmt.bytesToHex(h, .lower);
    try std.testing.expectError(error.MissingMlxAttributionHeader, checkEntry(.{ .digest = &bare_hex, .path = "a/k.metal", .mlx = true }, bare, "tests/ref/v1/a/k.metal"));

    try std.testing.expectError(error.V1ReferenceUsedOutsideTests, checkOutsideText("b.path(\"tests/ref/v1/a/k.metal\")"));
    try checkOutsideText("b.path(\"tests/ref/w8a8_block_f64.zig\")");
    try std.testing.expectEqual(@as(?Entry, null), try parseLine("# a comment"));
    try std.testing.expectError(error.BadOriginLine, parseLine("abc  a/k.metal  own  src/a"));
}
