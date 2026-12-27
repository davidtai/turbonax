// SPDX-License-Identifier: Apache-2.0
//! Shared v1-vs-v2 refusal-parity grid helper (test code only).
//!
//! Enforces that v1's refusal predicate is the specification for every ported v2 kernel:
//! callers run v1's host-only refusal function and v2's `op_contract.validate()` over the
//! same boundary shape grid (at, just under, and just over every limit) and pass the paired
//! outcomes to `checkRefusalGrid`.
//!
//! Deliberate differences between v1 and v2 are permitted only as explicit named entries in
//! `AllowedDiff` with an exact `(v1_ok, v2_ok)` direction and non-empty reason.
//!
//! `checkRefusalGrid` fails closed on:
//! - an empty outcomes slice (`error.EmptyRefusalGrid`),
//! - any unallowlisted disagreement (`error.RefusalParityMismatch`),
//! - any direction mismatch on an allowlisted entry (`error.RefusalDirectionMismatch`),
//! - any stale/unexercised `AllowedDiff` entry (`error.StaleAllowedRefusalDiff`),
//! - any duplicate case name in `outcomes` or `allowed` (`error.DuplicateRefusalCase`),
//! - any empty `name` or empty `reason`, or no-op `AllowedDiff` (`error.InvalidRefusalEntry`).
//!
//! Every unallowlisted disagreement, direction mismatch, and stale entry is reported before
//! returning an error so red-first runs prove every failing row in a single pass.
//!
//! `FrozenRow` and `writeFrozenTable` allow v1's grid answers to be emitted directly from
//! test execution into a frozen table before v1 is removed, never typed by hand.

const std = @import("std");

pub const MAX_ALLOWED_DIFFS: usize = 256;

pub const AllowedDiff = struct {
    name: []const u8,
    v1_ok: bool,
    v2_ok: bool,
    reason: []const u8,
};

pub const GridOutcome = struct {
    name: []const u8,
    v1_ok: bool,
    v2_ok: bool,
};

pub const FrozenRow = struct {
    name: []const u8,
    v1_ok: bool,
};

pub const AuditCounts = struct {
    mismatches: usize = 0,
    direction_mismatches: usize = 0,
    stale_allowed: usize = 0,

    pub fn totalFailures(self: AuditCounts) usize {
        return self.mismatches + self.direction_mismatches + self.stale_allowed;
    }
};

pub const CheckError = error{
    EmptyRefusalGrid,
    RefusalParityMismatch,
    RefusalDirectionMismatch,
    StaleAllowedRefusalDiff,
    DuplicateRefusalCase,
    InvalidRefusalEntry,
    TooManyAllowedDiffs,
};

/// Scan the entire grid, report every unallowlisted disagreement, direction mismatch, and
/// stale `AllowedDiff` entry, and return their exact counts. Structural errors (empty grid,
/// duplicate names, invalid entries) fail closed immediately.
pub fn auditRefusalGrid(outcomes: []const GridOutcome, allowed: []const AllowedDiff) CheckError!AuditCounts {
    if (outcomes.len == 0) return error.EmptyRefusalGrid;
    if (allowed.len > MAX_ALLOWED_DIFFS) return error.TooManyAllowedDiffs;

    for (allowed, 0..) |a, i| {
        if (a.name.len == 0 or a.reason.len == 0) return error.InvalidRefusalEntry;
        if (a.v1_ok == a.v2_ok) return error.InvalidRefusalEntry;
        for (allowed[0..i]) |prev| {
            if (std.mem.eql(u8, prev.name, a.name)) {
                std.debug.print("[refusal-parity] FAIL duplicate AllowedDiff '{s}'\n", .{a.name});
                return error.DuplicateRefusalCase;
            }
        }
    }

    for (outcomes, 0..) |o, i| {
        if (o.name.len == 0) return error.InvalidRefusalEntry;
        for (outcomes[0..i]) |prev| {
            if (std.mem.eql(u8, prev.name, o.name)) {
                std.debug.print("[refusal-parity] FAIL duplicate GridOutcome '{s}'\n", .{o.name});
                return error.DuplicateRefusalCase;
            }
        }
    }

    var hit_buf: [MAX_ALLOWED_DIFFS]bool = @splat(false);
    const hits = hit_buf[0..allowed.len];
    var counts: AuditCounts = .{};

    for (outcomes) |o| {
        if (o.v1_ok == o.v2_ok) continue;
        var matched = false;
        for (allowed, 0..) |a, i| {
            if (std.mem.eql(u8, a.name, o.name)) {
                hits[i] = true;
                matched = true;
                if (a.v1_ok != o.v1_ok or a.v2_ok != o.v2_ok) {
                    std.debug.print(
                        "[refusal-parity] FAIL '{s}': direction mismatch (got v1={} v2={}, allowed v1={} v2={})\n",
                        .{ o.name, o.v1_ok, o.v2_ok, a.v1_ok, a.v2_ok },
                    );
                    counts.direction_mismatches += 1;
                }
                break;
            }
        }
        if (!matched) {
            std.debug.print(
                "[refusal-parity] FAIL '{s}': unallowlisted v1={} vs v2={} disagreement\n",
                .{ o.name, o.v1_ok, o.v2_ok },
            );
            counts.mismatches += 1;
        }
    }

    for (allowed, 0..) |a, i| {
        if (!hits[i]) {
            std.debug.print("[refusal-parity] FAIL stale AllowedDiff '{s}' (never hit)\n", .{a.name});
            counts.stale_allowed += 1;
        }
    }

    return counts;
}

/// Shared v1-vs-v2 refusal grid checker.
/// Reports every disagreement, direction mismatch, and stale `AllowedDiff` entry across the
/// full grid before returning an error.
pub fn checkRefusalGrid(outcomes: []const GridOutcome, allowed: []const AllowedDiff) CheckError!void {
    const counts = try auditRefusalGrid(outcomes, allowed);
    if (counts.direction_mismatches > 0) return error.RefusalDirectionMismatch;
    if (counts.mismatches > 0) return error.RefusalParityMismatch;
    if (counts.stale_allowed > 0) return error.StaleAllowedRefusalDiff;
}

/// Emit v1's live grid outcomes as a deterministic Zig `FrozenRow` table so v1 answers
/// can be frozen directly from test execution before v1 is removed.
pub fn writeFrozenTable(writer: *std.Io.Writer, table_name: []const u8, outcomes: []const GridOutcome) std.Io.Writer.Error!void {
    try writer.print("pub const {s} = [_]refusal_grid.FrozenRow{{\n", .{table_name});
    for (outcomes) |o| {
        try writer.print("    .{{ .name = \"{f}\", .v1_ok = {} }},\n", .{
            std.zig.fmtString(o.name),
            o.v1_ok,
        });
    }
    try writer.writeAll("};\n");
}

test "refusal_grid: exact agreement and exact AllowedDiff pass" {
    const outcomes = [_]GridOutcome{
        .{ .name = "ok_match", .v1_ok = true, .v2_ok = true },
        .{ .name = "refuse_match", .v1_ok = false, .v2_ok = false },
        .{ .name = "strict_align", .v1_ok = true, .v2_ok = false },
    };
    const allowed = [_]AllowedDiff{
        .{ .name = "strict_align", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces alignment strictly" },
    };
    try checkRefusalGrid(&outcomes, &allowed);
}

test "refusal_grid: rejects empty outcomes slice" {
    try std.testing.expectError(error.EmptyRefusalGrid, checkRefusalGrid(&.{}, &.{}));
}

test "refusal_grid: rejects unallowlisted mismatch" {
    const bad = [_]GridOutcome{
        .{ .name = "unexpected_accept", .v1_ok = false, .v2_ok = true },
    };
    try std.testing.expectError(error.RefusalParityMismatch, checkRefusalGrid(&bad, &.{}));
}

test "refusal_grid: reports all disagreements, direction mismatches, and stale entries before failing" {
    const multi_bad = [_]GridOutcome{
        .{ .name = "bad_row_1", .v1_ok = false, .v2_ok = true },
        .{ .name = "ok_row", .v1_ok = true, .v2_ok = true },
        .{ .name = "bad_row_2", .v1_ok = true, .v2_ok = false },
        .{ .name = "flipped_row", .v1_ok = true, .v2_ok = false },
    };
    const allowed = [_]AllowedDiff{
        .{ .name = "flipped_row", .v1_ok = false, .v2_ok = true, .reason = "wrong direction" },
        .{ .name = "stale_row", .v1_ok = false, .v2_ok = true, .reason = "never exercised" },
    };
    const counts = try auditRefusalGrid(&multi_bad, &allowed);
    try std.testing.expectEqual(@as(usize, 2), counts.mismatches);
    try std.testing.expectEqual(@as(usize, 1), counts.direction_mismatches);
    try std.testing.expectEqual(@as(usize, 1), counts.stale_allowed);
    try std.testing.expectEqual(@as(usize, 4), counts.totalFailures());
    try std.testing.expectError(error.RefusalDirectionMismatch, checkRefusalGrid(&multi_bad, &allowed));

    const two_mismatches = [_]GridOutcome{
        .{ .name = "m1", .v1_ok = false, .v2_ok = true },
        .{ .name = "m2", .v1_ok = true, .v2_ok = false },
    };
    const c2 = try auditRefusalGrid(&two_mismatches, &.{});
    try std.testing.expectEqual(@as(usize, 2), c2.mismatches);
    try std.testing.expectError(error.RefusalParityMismatch, checkRefusalGrid(&two_mismatches, &.{}));
}

test "refusal_grid: rejects AllowedDiff direction mismatch" {
    const flipped = [_]GridOutcome{
        .{ .name = "dir_case", .v1_ok = true, .v2_ok = false },
    };
    const allowed = [_]AllowedDiff{
        .{ .name = "dir_case", .v1_ok = false, .v2_ok = true, .reason = "opposite direction" },
    };
    try std.testing.expectError(error.RefusalDirectionMismatch, checkRefusalGrid(&flipped, &allowed));
}

test "refusal_grid: rejects stale AllowedDiff" {
    const ok = [_]GridOutcome{
        .{ .name = "same_row", .v1_ok = true, .v2_ok = true },
    };
    const stale = [_]AllowedDiff{
        .{ .name = "never_hit", .v1_ok = false, .v2_ok = true, .reason = "stale" },
    };
    try std.testing.expectError(error.StaleAllowedRefusalDiff, checkRefusalGrid(&ok, &stale));
}

test "refusal_grid: rejects duplicate names and invalid entries" {
    const one_ok = [_]GridOutcome{
        .{ .name = "ok", .v1_ok = true, .v2_ok = true },
    };
    const dup_outcomes = [_]GridOutcome{
        .{ .name = "dup", .v1_ok = true, .v2_ok = true },
        .{ .name = "dup", .v1_ok = false, .v2_ok = false },
    };
    try std.testing.expectError(error.DuplicateRefusalCase, checkRefusalGrid(&dup_outcomes, &.{}));

    const dup_allowed = [_]AllowedDiff{
        .{ .name = "x", .v1_ok = false, .v2_ok = true, .reason = "r1" },
        .{ .name = "x", .v1_ok = false, .v2_ok = true, .reason = "r2" },
    };
    try std.testing.expectError(error.DuplicateRefusalCase, checkRefusalGrid(&one_ok, &dup_allowed));

    const empty_reason = [_]AllowedDiff{
        .{ .name = "x", .v1_ok = false, .v2_ok = true, .reason = "" },
    };
    try std.testing.expectError(error.InvalidRefusalEntry, checkRefusalGrid(&one_ok, &empty_reason));

    const noop_allowed = [_]AllowedDiff{
        .{ .name = "x", .v1_ok = true, .v2_ok = true, .reason = "not a difference" },
    };
    try std.testing.expectError(error.InvalidRefusalEntry, checkRefusalGrid(&one_ok, &noop_allowed));
}

test "refusal_grid: writeFrozenTable emits deterministic Zig rows" {
    const outcomes = [_]GridOutcome{
        .{ .name = "case_ok", .v1_ok = true, .v2_ok = true },
        .{ .name = "case_no", .v1_ok = false, .v2_ok = true },
    };
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try writeFrozenTable(&out.writer, "FROZEN_DEMO", &outcomes);
    const expected =
        \\pub const FROZEN_DEMO = [_]refusal_grid.FrozenRow{
        \\    .{ .name = "case_ok", .v1_ok = true },
        \\    .{ .name = "case_no", .v1_ok = false },
        \\};
        \\
    ;
    try std.testing.expectEqualStrings(expected, out.written());
}
