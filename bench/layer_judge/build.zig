// SPDX-License-Identifier: Apache-2.0
//! Whole-layer cold-DRAM judge for one-row (`M = 1`) HINT GDN+MoE kernel rewrites.
//!
//! Compares two `turbonax` trees (`base/` vs `cand/` symlinks or checkouts) inside one
//! `PairedGate` binary (`lti-paired-gate-5900b634.tgz`):
//!   - `layer-judge-codesize`: exact AGX Mach-O `__TEXT,__text` bytes + occupancy before vs after.
//!   - `layer-judge-bits`:     0-ULP bit-exact parity over 8 chained cold layers (base, copy, cand).
//!   - `layer-judge-control`:  disjoint MSL+PSO + `rt_jit=0` proof for changed roles.
//!   - `layer-judge-paired`:   cold-DRAM PairedGate (`base vs copy` control, `layer` cand vs base,
//!                             and optional `alone` cand vs base solo-regression guard).

const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const mb_dir = b.option([]const u8, "microbench", "Path to llm-test-infra/microbench (core.zig)") orelse
        std.process.fatal("-Dmicrobench=<dir> is required", .{});

    const base_dep = b.dependency("turbonax_base", .{ .target = target, .optimize = optimize, .@"precompile-metal" = false });
    const cand_dep = b.dependency("turbonax_cand", .{ .target = target, .optimize = optimize, .@"precompile-metal" = false });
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
            .{ .name = "base_hc", .module = base_dep.module("turbonax_hc") },
            .{ .name = "base_gdn", .module = base_dep.module("turbonax_gdn") },
            .{ .name = "base_qsa", .module = base_dep.module("turbonax_qsa") },
            .{ .name = "base_quant", .module = base_dep.module("turbonax_quant") },
            .{ .name = "base_nax_int8", .module = base_dep.module("turbonax_nax_int8") },
            .{ .name = "cand_hc", .module = cand_dep.module("turbonax_hc") },
            .{ .name = "cand_gdn", .module = cand_dep.module("turbonax_gdn") },
            .{ .name = "cand_qsa", .module = cand_dep.module("turbonax_qsa") },
            .{ .name = "cand_quant", .module = cand_dep.module("turbonax_quant") },
            .{ .name = "cand_nax_int8", .module = cand_dep.module("turbonax_nax_int8") },
            .{ .name = "microbench_core", .module = timer },
        },
    });

    for ([_][]const u8{ "codesize", "bits", "control", "paired" }) |part| {
        b.installArtifact(b.addTest(.{
            .name = b.fmt("layer-judge-{s}", .{part}),
            .root_module = gate,
            .filters = &.{b.fmt("layer-judge-{s}:", .{part})},
            .test_runner = .{ .path = base_dep.path("tools/strict_test_runner.zig"), .mode = .server },
        }));
    }
}
