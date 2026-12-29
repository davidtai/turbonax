// SPDX-License-Identifier: Apache-2.0
//! `tools/gate_audit.zig` on this repository.

const std = @import("std");
const gate_audit = @import("gate_audit");

const config: gate_audit.Config = .{
    .min_strict_tests = 40,
    .min_test_files = 40,
    .exceptions = &.{
        // Phase 1 of this gate already ran all rows when the variable stops it before the timing phase.
        .{ .file = "tests/gpu_128_speed_gate.zig", .text = "getenv(\"TNX_128_SMOKE_ONLY\")" },
    },
};

test "gate audit: every test binary in build.zig comes from addStrictTest" {
    try gate_audit.expectStrictRunners(std.testing.allocator, std.testing.io, config);
}

test "gate audit: no test returns early without an error because of the device or the environment" {
    try gate_audit.expectNoSilentReturns(std.testing.allocator, std.testing.io, config);
}
