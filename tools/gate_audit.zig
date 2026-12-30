// SPDX-License-Identifier: Apache-2.0
//! A gate that measured nothing must not report a pass.
//!
//! `tools/strict_test_runner.zig` fails a run with no tests and a test that returns `error.SkipZigTest`. It cannot
//! see a test that returns early without an error or a test that no filter selects, and it does nothing for a binary
//! that is built without it. This audit refuses all three:
//!   1. In `build.zig`, an `addTest(` or `Compile.create(` call outside `addStrictTest`, whatever runner it names: the
//!      value may be null.
//!   2. In `tests/**/*.zig`, a bare `return` in a statement, or in a block, that depends on the device or on the
//!      environment (`device_signals`), directly or through a local variable. Return `error.SkipZigTest` or the
//!      real error.
//!   3. In `tests/**/*.zig`, a test whose name has none of the `.filters` texts of `build.zig`, in a file where
//!      another test has one. A file without any is run whole.
//!
//! `tests/ref/` is not covered: it holds the v1 code that the gates use as their reference.
//! Other repositories use this file as the module `gate_audit`. The check reads text; it does not follow a
//! condition into another function.

const std = @import("std");
pub const source_scan = @import("source_scan.zig");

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

/// A device value that is stored in a variable makes that variable a signal in its file. Opening the device does
/// not: the context that it returns is used in every statement of a gate.
const opens_device = "Context.init(";

/// A return that is right as it is: the file, and a part of its condition.
pub const Exception = struct { file: []const u8, text: []const u8 };

pub const Config = struct {
    exceptions: []const Exception = &.{},
    /// The audit fails if it finds fewer, because then it looked in the wrong place.
    min_strict_tests: usize,
    min_test_files: usize,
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

fn hasSignal(text: []const u8, variables: []const []const u8) bool {
    for (device_signals) |signal| {
        if (std.mem.indexOf(u8, text, signal) != null) return true;
    }
    for (variables) |name| {
        for (0..text.len) |i| {
            if (wordAt(text, i, name)) return true;
        }
    }
    return false;
}

/// The names of the variables in `code` that are set from a device signal.
fn deviceVariables(allocator: std.mem.Allocator, code: []const u8) ![]const []const u8 {
    var names: std.ArrayList([]const u8) = .empty;
    errdefer names.deinit(allocator);
    for (0..code.len) |i| {
        if (!wordAt(code, i, "const") and !wordAt(code, i, "var")) continue;
        const name_start = skipSpace(code, std.mem.indexOfScalarPos(u8, code, i, ' ') orelse continue);
        var name_end = name_start;
        while (name_end < code.len and source_scan.isIdentChar(code[name_end])) name_end += 1;
        if (name_end == name_start) continue;
        const equals = skipSpace(code, name_end);
        if (equals >= code.len or (code[equals] != '=' and code[equals] != ':')) continue;
        var depth: usize = 0;
        const end = for (code[equals..], equals..) |c, k| {
            if (c == '{' or c == '(') depth += 1;
            if (c == '}' or c == ')') depth = if (depth == 0) break k else depth - 1;
            if (c == ';' and depth == 0) break k;
        } else code.len;
        const value = code[equals..end];
        if (std.mem.indexOf(u8, value, "struct") != null or std.mem.indexOf(u8, value, opens_device) != null) continue;
        if (hasSignal(value, &.{})) try names.append(allocator, code[name_start..name_end]);
    }
    return names.toOwnedSlice(allocator);
}

fn isDeclaration(head: []const u8) bool {
    for (0..head.len) |i| {
        if (wordAt(head, i, "fn") or wordAt(head, i, "test")) return true;
    }
    return false;
}

/// The statement, or the head of a block around it, that ties the `return` at `at` to the device or the environment.
fn deviceCondition(code: []const u8, at: usize, variables: []const []const u8) ?[2]usize {
    var end = at;
    while (true) {
        const st = statementBefore(code, end);
        const text = code[st.start..end];
        if (end != at and isDeclaration(text)) return null;
        if (hasSignal(text, variables)) return .{ st.start, end };
        end = st.open orelse return null;
    }
}

fn auditTestSource(
    allocator: std.mem.Allocator,
    exceptions: []const Exception,
    rel: []const u8,
    src: []const u8,
    quiet: bool,
) !Result {
    const code = try source_scan.stripCommentsAndStrings(allocator, src);
    defer allocator.free(code);
    const variables = try deviceVariables(allocator, code);
    defer allocator.free(variables);
    var result: Result = .{};
    var i: usize = 0;
    while (std.mem.indexOfPos(u8, code, i, "return")) |at| {
        i = at + "return".len;
        if (!wordAt(code, at, "return")) continue;
        const next = skipSpace(code, i);
        if (next < code.len and std.mem.indexOfScalar(u8, ";,}", code[next]) == null) continue;
        const range = deviceCondition(code, at, variables) orelse continue;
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
    for ([_][]const u8{ "addTest(", "Compile.create(" }) |call| {
        var i: usize = 0;
        while (std.mem.indexOfPos(u8, code, i, call)) |at| {
            i = at + call.len;
            if (at > 0 and source_scan.isIdentChar(code[at - 1])) continue;
            if (at > owner[0] and at < owner[1]) continue;
            refused += 1;
            if (!quiet) std.debug.print(
                "FAIL: build.zig:{d}: {s}...) can make a test program without the strict runner; use addStrictTest\n",
                .{ lineOf(src, at), call },
            );
        }
    }
    return refused;
}

/// Every test binary in `build.zig` comes from `addStrictTest`.
pub fn expectStrictRunners(allocator: std.mem.Allocator, io: std.Io, config: Config) !void {
    const src = try std.Io.Dir.cwd().readFileAlloc(io, "build.zig", allocator, .limited(4 * 1024 * 1024));
    defer allocator.free(src);
    try std.testing.expect(std.mem.count(u8, src, "addStrictTest(b,") >= config.min_strict_tests);
    try std.testing.expectEqual(@as(usize, 0), try auditBuildSource(allocator, src, false));
}

/// Calls `visitor.visit(path, source)` for every `.zig` file in `tests/` outside `tests/ref/`.
fn visitTestSources(allocator: std.mem.Allocator, io: std.Io, config: Config, visitor: anytype) !void {
    const cwd = std.Io.Dir.cwd();
    var dir = try cwd.openDir(io, "tests", .{ .iterate = true });
    defer dir.close(io);
    var walker = try dir.walk(allocator);
    defer walker.deinit();

    var checked: usize = 0;
    while (try walker.next(io)) |ent| {
        if (ent.kind != .file or !std.mem.endsWith(u8, ent.path, ".zig")) continue;
        if (std.mem.startsWith(u8, ent.path, "ref/")) continue;
        const rel = try std.fmt.allocPrint(allocator, "tests/{s}", .{ent.path});
        defer allocator.free(rel);
        const src = try cwd.readFileAlloc(io, rel, allocator, .limited(4 * 1024 * 1024));
        defer allocator.free(src);
        try visitor.visit(rel, src);
        checked += 1;
    }
    try std.testing.expect(checked >= config.min_test_files);
}

/// No test in `tests/` returns early without an error because of the device or the environment.
pub fn expectNoSilentReturns(allocator: std.mem.Allocator, io: std.Io, config: Config) !void {
    const Visitor = struct {
        allocator: std.mem.Allocator,
        exceptions: []const Exception,
        total: Result = .{},

        fn visit(v: *@This(), rel: []const u8, src: []const u8) !void {
            const r = try auditTestSource(v.allocator, v.exceptions, rel, src, false);
            v.total.refused += r.refused;
            v.total.excepted += r.excepted;
        }
    };
    var visitor: Visitor = .{ .allocator = allocator, .exceptions = config.exceptions };
    try visitTestSources(allocator, io, config, &visitor);
    try std.testing.expectEqual(@as(usize, 0), visitor.total.refused);
    // An exception that no longer matches must be removed.
    try std.testing.expectEqual(config.exceptions.len, visitor.total.excepted);
}

/// The texts in the `.filters = ...` lines of `build_src`. They point into it.
fn filterTexts(allocator: std.mem.Allocator, build_src: []const u8) ![]const []const u8 {
    var texts: std.ArrayList([]const u8) = .empty;
    errdefer texts.deinit(allocator);
    var lines = std.mem.splitScalar(u8, build_src, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, std.mem.trimStart(u8, line, " "), ".filters = ")) continue;
        var parts = std.mem.splitScalar(u8, line, '"');
        _ = parts.next();
        while (parts.next()) |text| {
            try texts.append(allocator, text);
            _ = parts.next();
        }
    }
    return texts.toOwnedSlice(allocator);
}

fn hasFilterText(name: []const u8, filters: []const []const u8) bool {
    for (filters) |text| {
        if (std.mem.indexOf(u8, name, text) != null) return true;
    }
    return false;
}

fn isNamedTest(line: []const u8) bool {
    return std.mem.startsWith(u8, line, "test \"");
}

/// The number of tests in `src` that no filter selects, if a filter selects another test of it.
fn auditSelection(filters: []const []const u8, rel: []const u8, src: []const u8, quiet: bool) usize {
    var lines = std.mem.splitScalar(u8, src, '\n');
    while (lines.next()) |line| {
        if (isNamedTest(line) and hasFilterText(line, filters)) break;
    } else return 0;

    lines.reset();
    var left_out: usize = 0;
    var line_no: usize = 0;
    while (lines.next()) |line| {
        line_no += 1;
        if (!isNamedTest(line) or hasFilterText(line, filters)) continue;
        left_out += 1;
        if (!quiet) std.debug.print(
            "FAIL: {s}:{d}: no .filters text in build.zig selects this test, so no step runs it\n",
            .{ rel, line_no },
        );
    }
    return left_out;
}

/// A step can run every test in `tests/`: no file is run through filters that leave out one of its tests.
pub fn expectEveryTestSelected(allocator: std.mem.Allocator, io: std.Io, config: Config) !void {
    const build_src = try std.Io.Dir.cwd().readFileAlloc(io, "build.zig", allocator, .limited(4 * 1024 * 1024));
    defer allocator.free(build_src);
    const filters = try filterTexts(allocator, build_src);
    defer allocator.free(filters);
    try std.testing.expect(filters.len > 0);

    const Visitor = struct {
        filters: []const []const u8,
        left_out: usize = 0,

        fn visit(v: *@This(), rel: []const u8, src: []const u8) !void {
            v.left_out += auditSelection(v.filters, rel, src, false);
        }
    };
    var visitor: Visitor = .{ .filters = filters };
    try visitTestSources(allocator, io, config, &visitor);
    try std.testing.expectEqual(@as(usize, 0), visitor.left_out);
}

const test_exceptions = [_]Exception{.{ .file = "tests/other.zig", .text = "getenv(\"SMOKE_ONLY\")" }};

fn expectRefused(expected: usize, src: []const u8) !void {
    const r = try auditTestSource(std.testing.allocator, &test_exceptions, "tests/fake.zig", src, true);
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
    // A condition that is stored first is followed.
    try expectRefused(2,
        \\test "a" {
        \\    const has_nax = ctx.dev.vt.kind == .metal and ctx.dev.info.supportsNax();
        \\    const fast: bool = if (std.c.getenv("FAST")) |p| blk: {
        \\        break :blk p[0] == '1';
        \\    } else false;
        \\    if (!has_nax) return;
        \\    if (fast) return;
        \\}
    );
    // The exception holds for its own file only.
    const smoke =
        \\test "a" {
        \\    if (std.c.getenv("SMOKE_ONLY") != null) return;
        \\}
    ;
    try expectRefused(1, smoke);
    const own = try auditTestSource(std.testing.allocator, &test_exceptions, "tests/other.zig", smoke, true);
    try std.testing.expectEqual(Result{ .refused = 0, .excepted = 1 }, own);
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

test "gate audit: self-test, a test that the filters of its file leave out is refused" {
    const filters = try filterTexts(std.testing.allocator,
        \\    .name = "not-a-filter:",
        \\    .filters = &.{"gpu-a-parity:"},
        \\    .filters = &.{ "gpu-a-gate:", "host:" },
        \\    .filters = v2_filters,
    );
    defer std.testing.allocator.free(filters);
    try std.testing.expectEqual(@as(usize, 3), filters.len);

    try std.testing.expectEqual(@as(usize, 2), auditSelection(filters, "tests/fake.zig",
        \\test "gpu-a-parity: bits" {}
        \\test "gpu-a-gate: speed" {}
        \\test "gpu-a-gate-3rows: speed" {}
        \\test "host: contract" {}
        \\test "gpu-a-paired: speed" {}
    , true));
    // No filter names a test of this file, so its program runs all of them.
    try std.testing.expectEqual(@as(usize, 0), auditSelection(filters, "tests/fake.zig",
        \\test "gpu-b-parity: bits" {}
        \\test "not-a-filter: text" {}
    , true));
}

test "gate audit: self-test, only addStrictTest makes a test program" {
    const allocator = std.testing.allocator;
    try std.testing.expectEqual(@as(usize, 3), try auditBuildSource(allocator,
        \\fn addStrictTest(b: *std.Build, options: Options) *Compile {
        \\    return b.addTest(opts);
        \\}
        \\const strict = addStrictTest(b, .{ .root_module = m });
        \\const maybe_null = b.addTest(.{ .root_module = m(b.path("a")), .test_runner = runner });
        \\const bad = b.addTest(.{ .root_module = m(b.path("a")), .filters = f });
        \\const direct = std.Build.Step.Compile.create(b, .{ .kind = .@"test", .root_module = m });
        \\const other = .{ .test_runner = runner };
    , true));
}
