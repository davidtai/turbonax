// SPDX-License-Identifier: Apache-2.0
//! Permanent CI guard enforcing single-owner function-constant pipeline binding across `groups/**/*.zig`:
//!   1. Single owner: no file under `groups/` outside `groups/common/fc_pipeline.zig` may call
//!      `.getOrCompileStaticFc(` or `.bindSpecializedPipeline(` directly.
//!   2. No FC pipeline bound via unspecialized `.bindPipeline(` inside the same function: any
//!      non-test function touching function constants (`FnConstants`, `compileStaticFc`,
//!      `compilePipelineFc`, `compileAndValidatePipelineFc`, `getOrCompileBundleFc`,
//!      `requireBundleFc`) may only contain `.bindPipeline(` inside an explicit
//!      `comptime require_fc` dual-mode dispatcher alongside `requireAndBindSpecialized(` and
//!      `getOrCompileBundle(`.
//!   3. Cross-function static-FC guard: in any file that compiles static-FC pipelines
//!      (`compileStaticFc`, `compilePipelineFc`, `compileAndValidatePipelineFc`), any non-test
//!      function calling `.bindPipeline(` must obtain an unspecialized pipeline in that same
//!      function (catching split helper/caller bugs where a helper compiles with FCs and callers
//!      bind with `enc.bindPipeline`).

const std = @import("std");

const AuditError = error{
    DirectStaticFcCompileOutsideOwner,
    DirectBindSpecializedOutsideOwner,
    FcPipelineBoundWithUnspecializedBindPipeline,
    StaticFcFileUncheckedBindPipeline,
};

fn isIdentChar(ch: u8) bool {
    return (ch >= 'a' and ch <= 'z') or
        (ch >= 'A' and ch <= 'Z') or
        (ch >= '0' and ch <= '9') or
        ch == '_';
}

/// Replaces comments (`// ...`) and string/char literals with spaces while preserving newlines
/// so brace matching and identifier scanning never trigger on comments or string contents.
fn stripCommentsAndStrings(allocator: std.mem.Allocator, src: []const u8) ![]u8 {
    var out = try allocator.alloc(u8, src.len);
    var i: usize = 0;
    while (i < src.len) {
        const ch = src[i];
        if (ch == '/' and i + 1 < src.len and src[i + 1] == '/') {
            while (i < src.len and src[i] != '\n') : (i += 1) out[i] = ' ';
            continue;
        }
        if (ch == '\\' and i + 1 < src.len and src[i + 1] == '\\') {
            while (i < src.len and src[i] != '\n') : (i += 1) out[i] = ' ';
            continue;
        }
        if (ch == '"' or ch == '\'') {
            const q = ch;
            out[i] = ' ';
            i += 1;
            while (i < src.len) {
                const c = src[i];
                out[i] = if (c == '\n') '\n' else ' ';
                i += 1;
                if (c == '\\' and i < src.len) {
                    out[i] = if (src[i] == '\n') '\n' else ' ';
                    i += 1;
                } else if (c == q) {
                    break;
                }
            }
            continue;
        }
        out[i] = ch;
        i += 1;
    }
    return out;
}

fn findMatchingBrace(code: []const u8, open_idx: usize) ?usize {
    var depth: usize = 0;
    var i: usize = open_idx;
    while (i < code.len) : (i += 1) {
        if (code[i] == '{') {
            depth += 1;
        } else if (code[i] == '}') {
            if (depth == 0) return null;
            depth -= 1;
            if (depth == 0) return i;
        }
    }
    return null;
}

/// Blanks out top-level `test ... { ... }` blocks (preserving newlines) so unit tests are
/// excluded from production-dispatcher checks.
fn maskTestBlocks(code: []u8) void {
    var i: usize = 0;
    var depth: usize = 0;
    while (i < code.len) {
        if (code[i] == '{') {
            depth += 1;
            i += 1;
            continue;
        }
        if (code[i] == '}') {
            if (depth > 0) depth -= 1;
            i += 1;
            continue;
        }
        if (depth == 0 and i + 4 <= code.len and std.mem.eql(u8, code[i .. i + 4], "test")) {
            const prev_ok = (i == 0) or !isIdentChar(code[i - 1]);
            const next_ok = (i + 4 == code.len) or !isIdentChar(code[i + 4]);
            if (prev_ok and next_ok) {
                if (std.mem.indexOfScalarPos(u8, code, i + 4, '{')) |open_idx| {
                    if (findMatchingBrace(code, open_idx)) |close_idx| {
                        for (code[i .. close_idx + 1]) |*b| {
                            if (b.* != '\n') b.* = ' ';
                        }
                        i = close_idx + 1;
                        continue;
                    }
                }
            }
        }
        i += 1;
    }
}

fn containsAny(haystack: []const u8, needles: []const []const u8) bool {
    for (needles) |n| {
        if (std.mem.indexOf(u8, haystack, n) != null) return true;
    }
    return false;
}

fn containsStaticFcCompile(haystack: []const u8) bool {
    return containsAny(haystack, &.{
        "compileStaticFc(",
        "compilePipelineFc(",
        "compileAndValidatePipelineFc(",
        "getOrCompileStaticFc(",
    });
}

fn containsAnyFcSignal(haystack: []const u8) bool {
    return containsAny(haystack, &.{
        "FnConstants",
        "compileStaticFc(",
        "compilePipelineFc(",
        "compileAndValidatePipelineFc(",
        "getOrCompileStaticFc(",
        "getOrCompileBundleFc(",
        "requireBundleFc(",
    });
}

fn containsUnspecializedCompile(haystack: []const u8) bool {
    return containsAny(haystack, &.{
        "getOrCompileBundle(",
        "getOrCompile(",
        "compileAndValidatePipeline(",
    });
}

/// Legacy pre-`fc_pipeline` thin wrappers already audited on `main` to route static FCs
/// strictly through `bindSpecializedPipeline` (zero new files may be added here).
fn isLegacyStaticFcWrapper(rel: []const u8) bool {
    return std.mem.eql(u8, rel, "groups/attn/src/common.zig") or
        std.mem.eql(u8, rel, "groups/gemm_gather/src/common.zig");
}

fn auditSource(allocator: std.mem.Allocator, rel: []const u8, src: []const u8) !void {
    if (std.mem.eql(u8, rel, "groups/common/fc_pipeline.zig")) return;

    const code = try stripCommentsAndStrings(allocator, src);
    defer allocator.free(code);
    maskTestBlocks(code);

    // Rule 1: Single owner for static FC compile and bindSpecializedPipeline.
    if (!isLegacyStaticFcWrapper(rel)) {
        if (std.mem.indexOf(u8, code, ".getOrCompileStaticFc(") != null) {
            std.debug.print(
                "FAIL: direct `.getOrCompileStaticFc(` outside `groups/common/fc_pipeline.zig` in {s}\n",
                .{rel},
            );
            return error.DirectStaticFcCompileOutsideOwner;
        }
        if (std.mem.indexOf(u8, code, ".bindSpecializedPipeline(") != null) {
            std.debug.print(
                "FAIL: direct `.bindSpecializedPipeline(` outside `groups/common/fc_pipeline.zig` in {s}\n",
                .{rel},
            );
            return error.DirectBindSpecializedOutsideOwner;
        }
    }

    const file_has_static_fc = containsStaticFcCompile(code);

    // Scan each `fn <name>(...) ... { ... }` body.
    var i: usize = 0;
    while (i + 2 < code.len) : (i += 1) {
        if (!(code[i] == 'f' and code[i + 1] == 'n')) continue;
        const prev_ok = (i == 0) or !isIdentChar(code[i - 1]);
        const next_ok = !isIdentChar(code[i + 2]);
        if (!prev_ok or !next_ok) continue;

        // Parse optional function name (skip anonymous function types like `fn (...) ...`).
        var p = i + 2;
        while (p < code.len and (code[p] == ' ' or code[p] == '\t' or code[p] == '\n' or code[p] == '\r')) : (p += 1) {}
        if (p >= code.len or !isIdentChar(code[p])) continue;
        const name_start = p;
        while (p < code.len and isIdentChar(code[p])) : (p += 1) {}
        const fn_name = code[name_start..p];

        // Find the opening `{` of the function body (before any `;` declaration terminator).
        var q = p;
        var paren_depth: usize = 0;
        var open_idx: ?usize = null;
        while (q < code.len) : (q += 1) {
            if (code[q] == '(') {
                paren_depth += 1;
            } else if (code[q] == ')') {
                if (paren_depth > 0) paren_depth -= 1;
            } else if (paren_depth == 0) {
                if (code[q] == ';') break;
                if (code[q] == '{') {
                    open_idx = q;
                    break;
                }
            }
        }
        const body_open = open_idx orelse continue;
        const body_close = findMatchingBrace(code, body_open) orelse continue;
        const body = code[body_open .. body_close + 1];

        if (std.mem.indexOf(u8, body, ".bindPipeline(") != null) {
            // Rule 2: Function mixes FC APIs with unspecialized `.bindPipeline(`.
            if (containsAnyFcSignal(body)) {
                const is_dual_mode =
                    std.mem.indexOf(u8, body, "require_fc") != null and
                    std.mem.indexOf(u8, body, "requireAndBindSpecialized(") != null and
                    std.mem.indexOf(u8, body, "getOrCompileBundle(") != null;
                if (!is_dual_mode) {
                    std.debug.print(
                        "FAIL: FC pipeline bound via unspecialized `.bindPipeline(` in {s} fn `{s}`\n",
                        .{ rel, fn_name },
                    );
                    return error.FcPipelineBoundWithUnspecializedBindPipeline;
                }
            }

            // Rule 3: In a file that compiles static-FC pipelines, any function calling
            // `.bindPipeline(` must compile an unspecialized pipeline in that same function
            // (except `groups/attn/src/common.zig`'s thin `bindPipeline` wrapper for non-FC kernels).
            if (file_has_static_fc) {
                const is_attn_wrapper =
                    std.mem.eql(u8, rel, "groups/attn/src/common.zig") and
                    std.mem.eql(u8, fn_name, "bindPipeline");
                if (!is_attn_wrapper and !containsUnspecializedCompile(body)) {
                    std.debug.print(
                        "FAIL: static-FC file calls `.bindPipeline(` without local unspecialized compile in {s} fn `{s}`\n",
                        .{ rel, fn_name },
                    );
                    return error.StaticFcFileUncheckedBindPipeline;
                }
            }
        }

        i = body_close;
    }
}

test "audit: all groups/**/*.zig enforce single-owner fc_pipeline binding" {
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
        if (!std.mem.endsWith(u8, ent.path, ".zig")) continue;
        const rel = try std.fmt.allocPrint(allocator, "groups/{s}", .{ent.path});
        defer allocator.free(rel);
        const src = try cwd.readFileAlloc(io, rel, allocator, .limited(4 * 1024 * 1024));
        defer allocator.free(src);
        checked += 1;
        try auditSource(allocator, rel, src);
    }
    try std.testing.expect(checked >= 40);
}

test "audit: self-tests catch every forbidden FC pipeline binding pattern" {
    const allocator = std.testing.allocator;

    // Mutant 1: direct getOrCompileStaticFc outside groups/common/fc_pipeline.zig.
    try std.testing.expectError(
        error.DirectStaticFcCompileOutsideOwner,
        auditSource(allocator, "groups/fake/src/dispatch.zig",
            \\fn encodeBad(cache: anytype, enc: anytype, fc: anytype) !void {
            \\    const pso = try cache.getOrCompileStaticFc(dev, lang, src, name, mm, &fc);
            \\    try fc_pipeline.bindChecked(enc, ticket, bundle, pso, &fc, 256);
            \\}
        ),
    );

    // Mutant 2: direct bindSpecializedPipeline outside groups/common/fc_pipeline.zig.
    try std.testing.expectError(
        error.DirectBindSpecializedOutsideOwner,
        auditSource(allocator, "groups/fake/src/dispatch.zig",
            \\fn encodeBad(enc: anytype, pso: anytype, fc: anytype) !void {
            \\    try enc.bindSpecializedPipeline(ticket, pso, &fc);
            \\}
        ),
    );

    // Mutant 3 (#178 / #181 / #185 pattern): compileStaticFc + enc.bindPipeline in same function.
    try std.testing.expectError(
        error.FcPipelineBoundWithUnspecializedBindPipeline,
        auditSource(allocator, "groups/fake/src/dispatch.zig",
            \\fn encodeBad(dev: anytype, cache: anytype, enc: anytype) !void {
            \\    var fc: qs.FnConstants = .none;
            \\    const pso = try fc_pipeline.compileStaticFc(dev, cache, bundle, &fc);
            \\    try enc.bindPipeline(v.ticket(), pso);
            \\}
        ),
    );

    // Mutant 4 (#182 helper-split pattern): helper calls compileStaticFc, caller calls enc.bindPipeline.
    try std.testing.expectError(
        error.StaticFcFileUncheckedBindPipeline,
        auditSource(allocator, "groups/fake/src/dispatch.zig",
            \\fn compileHelper(dev: anytype, cache: anytype, fc: anytype) !qs.Pipeline {
            \\    return fc_pipeline.compileStaticFc(dev, cache, bundle, fc);
            \\}
            \\fn encodeWithPso(enc: anytype, pso: qs.Pipeline) !void {
            \\    try enc.bindPipeline(v.ticket(), pso);
            \\}
        ),
    );

    // Mutant 5: requireBundleFc + enc.bindPipeline without require_fc dual-mode split.
    try std.testing.expectError(
        error.FcPipelineBoundWithUnspecializedBindPipeline,
        auditSource(allocator, "groups/fake/src/dispatch.zig",
            \\fn encodeBad(dev: anytype, cache: anytype, enc: anytype) !void {
            \\    const pso = try cache.requireBundleFc(dev, bundle, &fc);
            \\    try enc.bindPipeline(v.ticket(), pso);
            \\}
        ),
    );

    // Positive control 1: canonical fc_pipeline compileStaticFc + bindChecked passes.
    try auditSource(allocator, "groups/fake/src/dispatch.zig",
        \\fn compileHelper(dev: anytype, cache: anytype, fc: anytype) !qs.Pipeline {
        \\    return fc_pipeline.compileStaticFc(dev, cache, bundle, fc);
        \\}
        \\fn encodeGood(enc: anytype, pso: qs.Pipeline, expected_fc: anytype) !void {
        \\    try fc_pipeline.bindChecked(enc, v.ticket(), bundle, pso, &expected_fc, 256);
        \\}
    );

    // Positive control 2: explicit comptime require_fc dual-mode dispatcher passes.
    try auditSource(allocator, "groups/fake/src/dispatch.zig",
        \\fn dispatchDual(comptime require_fc: bool, dev: anytype, cache: anytype, enc: anytype) !void {
        \\    const pso = if (comptime require_fc) blk: {
        \\        const fc = try buildFc();
        \\        break :blk try fusion.params.requireAndBindSpecialized(root, dev, cache, enc, v.ticket(), bundle, &fc, &p);
        \\    } else blk: {
        \\        const pso_rt = try cache.getOrCompileBundle(dev, bundle);
        \\        try enc.bindPipeline(v.ticket(), pso_rt);
        \\        break :blk pso_rt;
        \\    };
        \\    _ = pso;
        \\}
    );

    // Positive control 3: static-FC file with a separate unspecialized function using getOrCompileBundle passes.
    try auditSource(allocator, "groups/fake/src/dispatch.zig",
        \\fn encodeFc(dev: anytype, cache: anytype, enc: anytype, fc: anytype) !void {
        \\    _ = try fc_pipeline.compileAndBind(dev, cache, enc, v.ticket(), bundle, &fc, 256);
        \\}
        \\fn encodePlain(dev: anytype, cache: anytype, enc: anytype) !void {
        \\    const pso = try cache.getOrCompileBundle(dev, plain_bundle);
        \\    try enc.bindPipeline(v.ticket(), pso);
        \\}
    );
}
