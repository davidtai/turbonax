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
//! - any unallowlisted disagreement (`error.RefusalParityMismatch`),
//! - any direction mismatch on an allowlisted entry (`error.RefusalDirectionMismatch`),
//! - any stale/unexercised `AllowedDiff` entry (`error.StaleAllowedRefusalDiff`),
//! - any duplicate case name in `outcomes` or `allowed` (`error.DuplicateRefusalCase`),
//! - any empty `name` or empty `reason` (`error.InvalidRefusalEntry`).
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

pub const CheckError = error{
    RefusalParityMismatch,
    RefusalDirectionMismatch,
    StaleAllowedRefusalDiff,
    DuplicateRefusalCase,
    InvalidRefusalEntry,
    TooManyAllowedDiffs,
};

/// Shared v1-vs-v2 refusal grid checker.
/// Fails closed if any case disagrees without an exact matching `AllowedDiff` entry,
/// if any `AllowedDiff` entry was never exercised, or if names are empty or duplicated.
pub fn checkRefusalGrid(outcomes: []const GridOutcome, allowed: []const AllowedDiff) CheckError!void {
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

    for (outcomes) |o| {
        if (o.v1_ok == o.v2_ok) continue;
        var matched = false;
        for (allowed, 0..) |a, i| {
            if (std.mem.eql(u8, a.name, o.name)) {
                if (a.v1_ok != o.v1_ok or a.v2_ok != o.v2_ok) {
                    std.debug.print(
                        "[refusal-parity] FAIL '{s}': direction mismatch (got v1={} v2={}, allowed v1={} v2={})\n",
                        .{ o.name, o.v1_ok, o.v2_ok, a.v1_ok, a.v2_ok },
                    );
                    return error.RefusalDirectionMismatch;
                }
                hits[i] = true;
                matched = true;
                break;
            }
        }
        if (!matched) {
            std.debug.print(
                "[refusal-parity] FAIL '{s}': unallowlisted v1={} vs v2={} disagreement\n",
                .{ o.name, o.v1_ok, o.v2_ok },
            );
            return error.RefusalParityMismatch;
        }
    }

    for (allowed, 0..) |a, i| {
        if (!hits[i]) {
            std.debug.print("[refusal-parity] FAIL stale AllowedDiff '{s}' (never hit)\n", .{a.name});
            return error.StaleAllowedRefusalDiff;
        }
    }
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

test "refusal_grid: rejects unallowlisted mismatch" {
    const bad = [_]GridOutcome{
        .{ .name = "unexpected_accept", .v1_ok = false, .v2_ok = true },
    };
    try std.testing.expectError(error.RefusalParityMismatch, checkRefusalGrid(&bad, &.{}));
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
    const dup_outcomes = [_]GridOutcome{
        .{ .name = "dup", .v1_ok = true, .v2_ok = true },
        .{ .name = "dup", .v1_ok = false, .v2_ok = false },
    };
    try std.testing.expectError(error.DuplicateRefusalCase, checkRefusalGrid(&dup_outcomes, &.{}));

    const dup_allowed = [_]AllowedDiff{
        .{ .name = "x", .v1_ok = false, .v2_ok = true, .reason = "r1" },
        .{ .name = "x", .v1_ok = false, .v2_ok = true, .reason = "r2" },
    };
    try std.testing.expectError(error.DuplicateRefusalCase, checkRefusalGrid(&.{}, &dup_allowed));

    const empty_reason = [_]AllowedDiff{
        .{ .name = "x", .v1_ok = false, .v2_ok = true, .reason = "" },
    };
    try std.testing.expectError(error.InvalidRefusalEntry, checkRefusalGrid(&.{}, &empty_reason));

    const noop_allowed = [_]AllowedDiff{
        .{ .name = "x", .v1_ok = true, .v2_ok = true, .reason = "not a difference" },
    };
    try std.testing.expectError(error.InvalidRefusalEntry, checkRefusalGrid(&.{}, &noop_allowed));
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
