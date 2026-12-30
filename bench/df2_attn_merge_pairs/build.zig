// SPDX-License-Identifier: Apache-2.0
//! Bit and speed gate of the DFlash2 attention merge: the base checkout (`turbonax_main`) against this one.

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
            .{ .name = "old_dflash2", .module = old.module("turbonax_dflash2") },
            .{ .name = "new_dflash2", .module = new.module("turbonax_dflash2") },
            .{ .name = "microbench_core", .module = timer },
        },
    });
    for ([_][]const u8{ "bits", "paired" }) |part| {
        b.installArtifact(b.addTest(.{
            .name = b.fmt("df2-merge-{s}", .{part}),
            .root_module = gate,
            .filters = &.{b.fmt("df2-merge-{s}:", .{part})},
            .test_runner = .{ .path = new.path("tools/strict_test_runner.zig"), .mode = .server },
        }));
    }
}
