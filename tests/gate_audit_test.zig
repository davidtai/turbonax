// SPDX-License-Identifier: Apache-2.0
//! A gate that measured nothing must not report a pass.
//!
//! `tools/strict_test_runner.zig` fails a run with no tests and a test that returns `error.SkipZigTest`. It cannot
//! see a test that returns early without an error, and it does nothing for a binary that is built without it. This
//! audit refuses both:
//!   1. In `build.zig`, an `addTest(` call that does not name a `.test_runner` (outside `addStrictTest`).
//!   2. In `tests/**/*.zig`, a bare `return` in a statement, or in a block, that depends on the device or on the
//!      environment (`device_signals`). Return `error.SkipZigTest` or the real error.
//!
//! `tests/ref/` is not covered: it holds the v1 code that the gates use as their reference.
//! The check reads text. A condition that is first stored in a variable is not found.

const std = @import("std");
const source_scan = @import("source_scan.zig");

const device_signals = [_][]const u8{
    "supportsNax",
    "NaxDevice(",
    "NaxMetal(",
    "isMetal(",
    "nax(",
    "vt.kind",
    "Context.init(",
    "getenv(",
};

const Exception = struct { file: []const u8, text: []const u8 };

/// Phase 1 of this gate already ran all rows when the variable stops it before the timing phase.
const exceptions = [_]Exception{
    .{ .file = "tests/gpu_128_speed_gate.zig", .text = "getenv(\"TNX_128_SMOKE_ONLY\")" },
};

const Result = struct { refused: usize = 0, excepted: usize = 0 };

fn lineOf(src: []const u8, at: usize) usize {
    return std.mem.countScalar(u8, src[0..at], '\n') + 1;
}

fn wordAt(code: []const u8, at: usize, word: []const u8) bool {
    if (!std.mem.startsWith(u8, code[at..], word)) return false;
    if (at > 0 and source_scan.isIdentChar(code[at - 1])) return false;
    const end = at + word.len;
    return end == code.len or !source_scan.isIdentChar(code[end]);
}

fn skipSpace(code: []const u8, from: usize) usize {
    var i = from;
    while (i < code.len and std.ascii.isWhitespace(code[i])) i += 1;
    return i;
}

/// True when the `}` at `close` ends a statement, so that the text after it is a new one.
fn closesStatement(code: []const u8, close: usize) bool {
    const next = skipSpace(code, close + 1);
    if (next == code.len) return true;
    if (!source_scan.isIdentChar(code[next])) return false;
    for ([_][]const u8{ "else", "catch", "orelse", "and", "or" }) |word| {
        if (wordAt(code, next, word)) return false;
    }
    return true;
}

const Statement = struct { start: usize, open: ?usize };

/// The statement that `end` belongs to: its start, and the `{` of the block around it.
fn statementBefore(code: []const u8, end: usize) Statement {
    var i = end;
    var depth: usize = 0;
    while (i > 0) {
        i -= 1;
        switch (code[i]) {
            '}' => {
                if (depth == 0 and closesStatement(code, i)) {
                    return .{ .start = i + 1, .open = enclosingBrace(code, i + 1) };
                }
                depth += 1;
            },
            '{' => {
                if (depth == 0) return .{ .start = i + 1, .open = i };
                depth -= 1;
            },
            ';' => if (depth == 0) return .{ .start = i + 1, .open = enclosingBrace(code, i + 1) },
            else => {},
        }
    }
    return .{ .start = 0, .open = null };
}

fn enclosingBrace(code: []const u8, from: usize) ?usize {
    var i = from;
    var depth: usize = 0;
    while (i > 0) {
        i -= 1;
        if (code[i] == '}') depth += 1;
        if (code[i] == '{') {
            if (depth == 0) return i;
            depth -= 1;
        }
    }
    return null;
}

fn hasSignal(text: []const u8) bool {
    for (device_signals) |signal| {
        if (std.mem.indexOf(u8, text, signal) != null) return true;
    }
    return false;
}

fn isDeclaration(head: []const u8) bool {
    for (0..head.len) |i| {
        if (wordAt(head, i, "fn") or wordAt(head, i, "test")) return true;
    }
    return false;
}

/// The statement, or the head of a block around it, that ties the `return` at `at` to the device or the environment.
fn deviceCondition(code: []const u8, at: usize) ?[2]usize {
    var end = at;
    while (true) {
        const st = statementBefore(code, end);
        const text = code[st.start..end];
        if (end != at and isDeclaration(text)) return null;
        if (hasSignal(text)) return .{ st.start, end };
        end = st.open orelse return null;
    }
}

fn auditTestSource(allocator: std.mem.Allocator, rel: []const u8, src: []const u8, quiet: bool) !Result {
    const code = try source_scan.stripCommentsAndStrings(allocator, src);
    defer allocator.free(code);
    var result: Result = .{};
    var i: usize = 0;
    while (std.mem.indexOfPos(u8, code, i, "return")) |at| {
        i = at + "return".len;
        if (!wordAt(code, at, "return")) continue;
        const next = skipSpace(code, i);
        if (next < code.len and std.mem.indexOfScalar(u8, ";,}", code[next]) == null) continue;
        const range = deviceCondition(code, at) orelse continue;
        const excepted = for (exceptions) |e| {
            if (std.mem.eql(u8, e.file, rel) and
                std.mem.indexOf(u8, src[range[0]..range[1]], e.text) != null) break true;
        } else false;
        if (excepted) {
            result.excepted += 1;
            continue;
        }
        result.refused += 1;
        if (!quiet) std.debug.print(
            "FAIL: {s}:{d}: this return reports a pass on a device or an environment that the test did not cover\n",
            .{ rel, lineOf(src, at) },
        );
    }
    return result;
}

fn auditBuildSource(allocator: std.mem.Allocator, src: []const u8, quiet: bool) !usize {
    const code = try source_scan.stripCommentsAndStrings(allocator, src);
    defer allocator.free(code);
    const owner: [2]usize = blk: {
        const at = std.mem.indexOf(u8, code, "fn addStrictTest(") orelse break :blk .{ 0, 0 };
        const open = std.mem.indexOfScalarPos(u8, code, at, '{') orelse return error.UnbalancedSource;
        break :blk .{ at, source_scan.findMatchingBrace(code, open) orelse return error.UnbalancedSource };
    };
    var refused: usize = 0;
    var i: usize = 0;
    while (std.mem.indexOfPos(u8, code, i, "addTest(")) |at| {
        i = at + "addTest(".len;
        if (at > 0 and source_scan.isIdentChar(code[at - 1])) continue;
        if (at > owner[0] and at < owner[1]) continue;
        var depth: usize = 1;
        const end = for (code[i..], i..) |c, k| {
            if (c == '(') depth += 1;
            if (c == ')') depth -= 1;
            if (depth == 0) break k;
        } else return error.UnbalancedSource;
        if (std.mem.indexOf(u8, code[i..end], ".test_runner") != null) continue;
        refused += 1;
        if (!quiet) std.debug.print(
            "FAIL: build.zig:{d}: addTest without a test runner; use addStrictTest\n",
            .{lineOf(src, at)},
        );
    }
    return refused;
}

test "gate audit: every test binary in build.zig has a named test runner" {
    const allocator = std.testing.allocator;
    const src = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, "build.zig", allocator, .limited(4 * 1024 * 1024));
    defer allocator.free(src);
    try std.testing.expect(std.mem.count(u8, src, "addStrictTest(b,") >= 40);
    try std.testing.expectEqual(@as(usize, 0), try auditBuildSource(allocator, src, false));
}

test "gate audit: no test returns early without an error because of the device or the environment" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const cwd = std.Io.Dir.cwd();
    var dir = try cwd.openDir(io, "tests", .{ .iterate = true });
    defer dir.close(io);
    var walker = try dir.walk(allocator);
    defer walker.deinit();

    var checked: usize = 0;
    var total: Result = .{};
    while (try walker.next(io)) |ent| {
        if (ent.kind != .file or !std.mem.endsWith(u8, ent.path, ".zig")) continue;
        if (std.mem.startsWith(u8, ent.path, "ref/")) continue;
        const rel = try std.fmt.allocPrint(allocator, "tests/{s}", .{ent.path});
        defer allocator.free(rel);
        const src = try cwd.readFileAlloc(io, rel, allocator, .limited(4 * 1024 * 1024));
        defer allocator.free(src);
        const r = try auditTestSource(allocator, rel, src, false);
        checked += 1;
        total.refused += r.refused;
        total.excepted += r.excepted;
    }
    try std.testing.expect(checked >= 40);
    try std.testing.expectEqual(@as(usize, 0), total.refused);
    // An exception that no longer matches must be removed.
    try std.testing.expectEqual(exceptions.len, total.excepted);
}

fn expectRefused(expected: usize, src: []const u8) !void {
    const r = try auditTestSource(std.testing.allocator, "tests/fake.zig", src, true);
    errdefer std.debug.print("source:\n{s}\n", .{src});
    try std.testing.expectEqual(expected, r.refused);
    try std.testing.expectEqual(@as(usize, 0), r.excepted);
}

test "gate audit: self-test, every silent form is refused" {
    try expectRefused(1,
        \\test "a" {
        \\    if (!ctx.dev.info.supportsNax()) return;
        \\}
    );
    try expectRefused(1,
        \\fn a() !void {
        \\    var ctx = qs.Context.init(allocator) catch |err| {
        \\        std.debug.print("SKIP {s};\n", .{@errorName(err)});
        \\        return;
        \\    };
        \\}
    );
    try expectRefused(1,
        \\test "a" {
        \\    var ctx = qs.Context.init(allocator) catch |err| {
        \\        if (err == error.DeviceUnavailable) return;
        \\        return err;
        \\    };
        \\}
    );
    try expectRefused(1,
        \\test "a" {
        \\    var ctx = qs.Context.init(.{ .x = 1 }) catch return;
        \\}
    );
    try expectRefused(1,
        \\test "a" {
        \\    var ctx = qs.Context.init(alloc) catch |err| switch (err) {
        \\        error.NoMetalDevice => return,
        \\        else => return err,
        \\    };
        \\}
    );
    try expectRefused(1,
        \\test "a" {
        \\    if (ctx.dev.vt.kind == .metal) {
        \\        try run();
        \\    } else return;
        \\}
    );
    try expectRefused(1,
        \\test "a" {
        \\    if (std.c.getenv("FAST") != null) { return; }
        \\}
    );
    try expectRefused(3,
        \\test "a" {
        \\    if (!nax(&ctx)) return;
        \\    if (!isMetal(&ctx)) return;
        \\    if (!requireNaxDevice(&ctx)) return;
        \\}
    );
    // The exception holds for its own file only.
    try expectRefused(1,
        \\test "a" {
        \\    if (std.c.getenv("TNX_128_SMOKE_ONLY") != null) return;
        \\}
    );
}

test "gate audit: self-test, ordinary returns are accepted" {
    try expectRefused(0,
        \\test "a" {
        \\    var ctx = try qs.Context.init(allocator);
        \\    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;
        \\    if (ctx.dev.info.supportsNax()) {
        \\        try run();
        \\    }
        \\    const g = gate orelse return;
        \\    if (!run_timing) return;
        \\}
        \\fn isNaxMetal(ctx: *qs.Context) void {
        \\    if (ctx.n == 0) return;
        \\}
        \\// if (!ctx.dev.info.supportsNax()) return;
        \\const s = "if (!ctx.dev.info.supportsNax()) return;";
    );
}

test "gate audit: self-test, addTest needs a runner" {
    const allocator = std.testing.allocator;
    try std.testing.expectEqual(@as(usize, 1), try auditBuildSource(allocator,
        \\fn addStrictTest(b: *std.Build, options: Options) *Compile {
        \\    return b.addTest(opts);
        \\}
        \\const good = b.addTest(.{ .root_module = m(b.path("a")), .test_runner = runner });
        \\const strict = addStrictTest(b, .{ .root_module = m });
        \\const bad = b.addTest(.{ .root_module = m(b.path("a")), .filters = f });
        \\const other = .{ .test_runner = runner };
    , true));
}
