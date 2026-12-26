// SPDX-License-Identifier: Apache-2.0
//! `turbonax_bmm` — Composable Metal 4.0 KGDAG group for batched BF16 NAX GEMMs (`BmmBf16Core`).

const std = @import("std");
const fusion = @import("quickgroup_fusion");

pub const graphs = @import("graphs.zig");
pub const dispatch = @import("dispatch.zig");

pub const WLayout = dispatch.WLayout;
pub const OutLayout = dispatch.OutLayout;
pub const Schedule = dispatch.Schedule;
pub const Config = dispatch.Config;
pub const BmmSpec = dispatch.BmmSpec;
pub const DispatchError = dispatch.DispatchError;
pub const configFor = dispatch.configFor;
pub const configForArch = dispatch.configForArch;
pub const threadgroupsX = dispatch.threadgroupsX;
pub const encodeBmmBf16 = dispatch.encodeBmmBf16;
pub const allServedBundles = dispatch.allServedBundles;

test "turbonax_bmm: all 30 composable graphs validate comptime" {
    try std.testing.expectEqual(@as(usize, 30), graphs.GRAPHS.len);
    inline for (graphs.GRAPHS) |entry| {
        const abi = comptime fusion.params.deriveRootAbiLayout(entry.graph.single, .metal);
        try std.testing.expectEqual(@as(usize, 3), abi.buffers.len);
    }
}

test {
    _ = dispatch;
}
