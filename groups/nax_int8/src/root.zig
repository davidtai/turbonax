// SPDX-License-Identifier: Apache-2.0
//! `turbonax-nax-int8` — Generic Fast 8-bit Apple Metal 4.0 NAX composable kernel group.
//!
//! Covers:
//! - Dense & narrow INT8 NAX (`Int8B256`, `Int8RowScale`, `Hint8Packed`, `Hint4lG16`,
//!   `Hint4mG32`, `GgufQ80`, lossless FTZ-safe `Mxfp4Int8` FG=32, + Residual/Bias epilogues)
//! - Wave-31B 0-ULP ping-pong `x_smem` Decode GEMV (`NaxInt8GemvCore`) across all 5 formats
//! - Composable MoE Grouped-GEMM (`NaxInt8MoeCore`) + weighted atomic f32 scatter-add across all 5 formats.
//! All dispatches are CBC `op_contract` validated with zero hidden GPU allocations.

const std = @import("std");
const fusion = @import("quickgroup_fusion");

pub const graphs = @import("graphs.zig");
pub const dispatch = @import("dispatch.zig");
pub const hint4l_unpack = @import("hint4l_unpack_dispatch.zig");
pub const lm_head_argmax = @import("lm_head_argmax_dispatch.zig");
pub const moe_router = @import("moe_router_dispatch.zig");
pub const moe_det_i32 = @import("moe_det_i32_dispatch.zig");

pub const NaxInt8GemmParams = graphs.NaxInt8GemmParams;
pub const NaxInt8MoeParams = graphs.NaxInt8MoeParams;
pub const Hint4lUnpackParams = graphs.Hint4lUnpackParams;
pub const LmHeadHint8ArgmaxParams = graphs.LmHeadHint8ArgmaxParams;
pub const LmHeadQ4G64ArgmaxParams = graphs.LmHeadQ4G64ArgmaxParams;
pub const BlockArgmaxReduceParams = graphs.BlockArgmaxReduceParams;
pub const MoeRouterParams = graphs.MoeRouterParams;
pub const MoePairTilesParams = graphs.MoePairTilesParams;
pub const MoeDetI32FinalizeParams = graphs.MoeDetI32FinalizeParams;
pub const MoeDet5HashBuildParams = graphs.MoeDet5HashBuildParams;

test "turbonax-nax-int8: all 47 graphs validate comptime and derive exact ABI layouts" {
    try std.testing.expectEqual(@as(usize, 47), graphs.GRAPHS.len);
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(NaxInt8GemmParams));
    try std.testing.expectEqual(@as(usize, 20), @sizeOf(NaxInt8MoeParams));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(Hint4lUnpackParams));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(LmHeadHint8ArgmaxParams));
    try std.testing.expectEqual(@as(usize, 28), @sizeOf(LmHeadQ4G64ArgmaxParams));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(BlockArgmaxReduceParams));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(MoeRouterParams));
    try std.testing.expectEqual(@as(usize, 4), @sizeOf(MoePairTilesParams));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(MoeDetI32FinalizeParams));
    try std.testing.expectEqual(@as(usize, 4), @sizeOf(MoeDet5HashBuildParams));
    inline for (graphs.GRAPHS) |entry| {
        const abi = comptime fusion.params.deriveRootAbiLayout(entry.graph.single, .metal);
        try std.testing.expect(abi.buffers.len >= 3 and abi.buffers.len <= 14);
    }
}

test {
    _ = dispatch;
    _ = hint4l_unpack;
    _ = lm_head_argmax;
    _ = moe_router;
    _ = moe_det_i32;
}
