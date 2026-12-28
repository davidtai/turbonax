// SPDX-License-Identifier: Apache-2.0
//! Paired speed and bit gate of `RowExactAffineQmvCore` for 1 to 16 rows: the base checkout
//! (`turbonax_main`, at most 4 rows in one weight pass) against this checkout (up to 8 rows).

const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const mb_dir = b.option([]const u8, "microbench", "The directory of the standard timer (core.zig)") orelse
        std.process.fatal("-Dmicrobench=<dir> is required", .{});

    const new = b.dependency("turbonax", .{ .target = target, .optimize = optimize });
    const old = b.dependency("turbonax_main", .{ .target = target, .optimize = optimize });
    const qs = b.dependency("quicksilver", .{ .target = target, .optimize = optimize, .@"precompile-metal" = false });

    const timer = b.createModule(.{
        .root_source_file = .{ .cwd_relative = b.pathJoin(&.{ mb_dir, "core.zig" }) },
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    for ([_][]const u8{ "CoreFoundation", "Metal", "Foundation" }) |fw| timer.linkFramework(fw, .{});

    const gate = b.createModule(.{
        .root_source_file = b.path("gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs.module("quicksilver") },
            .{ .name = "old_bf16", .module = old.module("turbonax_nax_bf16") },
            .{ .name = "new_bf16", .module = new.module("turbonax_nax_bf16") },
            .{ .name = "microbench_core", .module = timer },
        },
    });
    for ([_][]const u8{ "sources", "bits", "paired" }) |part| {
        b.installArtifact(b.addTest(.{
            .name = b.fmt("rows-{s}", .{part}),
            .root_module = gate,
            .filters = &.{b.fmt("rows-{s}:", .{part})},
            .test_runner = .{ .path = new.path("tools/strict_test_runner.zig"), .mode = .server },
        }));
    }
}
