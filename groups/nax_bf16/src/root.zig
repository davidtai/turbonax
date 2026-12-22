// SPDX-License-Identifier: Apache-2.0
//! `turbonax-nax-bf16` — Generic Standard BF16 Apple Metal 4.0 NAX composable kernel group.
//!
//! Covers dense BM=64, narrow small-M / in-TG Split-K BM=16 decode, and BM=32 MoE grouped-GEMM
//! (+ weighted scatter-add) over swappable BF16, MLX affine Q4/Q8/Q2 G64, FP8-E4M3, 2D 128x128
//! FP8-Block128, GGUF Q4_0/Q8_0, and OCP MXFP4->BF16 weight loaders.
//! All dispatches are CBC `op_contract` validated with zero hidden GPU allocations.

const std = @import("std");
const fusion = @import("quickgroup_fusion");

pub const graphs = @import("graphs.zig");
pub const dispatch = @import("dispatch.zig");
pub const moe_dispatch = @import("moe_dispatch.zig");
pub const q4_row_inv = @import("q4_row_inv_dispatch.zig");
pub const sigtab_gates = @import("sigtab_gates_dispatch.zig");

pub const NaxBf16GemmParams = graphs.NaxBf16GemmParams;
pub const NaxBf16MoeParams = graphs.NaxBf16MoeParams;
pub const Q4RowInvParams = graphs.Q4RowInvParams;
pub const SigtabGateMulParams = graphs.SigtabGateMulParams;
pub const SigtabStridedGateMulParams = graphs.SigtabStridedGateMulParams;
pub const SigtabSwigluParams = graphs.SigtabSwigluParams;
pub const SigtabSwigluJoinedParams = graphs.SigtabSwigluJoinedParams;

pub const LaunchGeometry = struct {
    grid_x: u32,
    grid_y: u32,
    grid_z: u32,
    tg_x: u32,
    tg_y: u32,
    tg_z: u32,
};

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

pub fn launchGeometry(tile: fusion.contract.MatmulTileConfig, m: u32, n: u32) LaunchGeometry {
    const tm = ceilDiv(m, @as(u32, tile.bm));
    const tn = ceilDiv(n, @as(u32, tile.bn));
    const tg_x: u32 = @as(u32, tile.nsg) * 32;
    if (tile.swz > 0) {
        return .{
            .grid_x = tm * tn * @as(u32, tile.split_k),
            .grid_y = 1,
            .grid_z = 1,
            .tg_x = tg_x,
            .tg_y = 1,
            .tg_z = 1,
        };
    }
    return .{
        .grid_x = tn,
        .grid_y = tm,
        .grid_z = @as(u32, tile.split_k),
        .tg_x = tg_x,
        .tg_y = 1,
        .tg_z = 1,
    };
}

test "turbonax-nax-bf16: all 14 graphs validate comptime and have exact ABI sizes" {
    try std.testing.expectEqual(@as(usize, 14), graphs.GRAPHS.len);
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(NaxBf16GemmParams));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(NaxBf16MoeParams));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(Q4RowInvParams));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(SigtabGateMulParams));
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(SigtabStridedGateMulParams));
    try std.testing.expectEqual(@as(usize, 4), @sizeOf(SigtabSwigluParams));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(SigtabSwigluJoinedParams));
    inline for (graphs.GRAPHS) |entry| {
        const abi = comptime fusion.params.deriveRootAbiLayout(entry.graph.single, .metal);
        try std.testing.expect(abi.buffers.len >= 3 and abi.buffers.len <= 10);
    }
}

test {
    _ = dispatch;
    _ = moe_dispatch;
    _ = q4_row_inv;
    _ = sigtab_gates;
}
