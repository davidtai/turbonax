// SPDX-License-Identifier: Apache-2.0
//! `turbonax-qwen4` — Qwen4 model-specific composable kernel group (pure Quicksilver).
//!
//! Mirrored `shared/` + `bf16/` + `int8/` split:
//! - `shared`: `GdnChunkInplaceCore`, `HcMixCore`, `PleConvCore`
//! - `bf16`:   `Qwen4Bf16RmsNormResidualCore` (`NaxBf16RmsNormResidualStore`), `Qwen4Bf16GdnNormGateCore`
//! - `int8`:   `H256RotQuantCore`, `Qwen4AttnGateRotQuantCore`
//! All dispatches are CBC `op_contract` validated with zero hidden GPU allocations.

const std = @import("std");
const fusion = @import("quickgroup_fusion");

pub const graphs = @import("graphs.zig");
pub const shared = @import("shared.zig");
pub const bf16 = @import("bf16.zig");
pub const int8 = @import("int8.zig");

pub const GdnChunkParams = graphs.GdnChunkParams;
pub const HcMixParams = graphs.HcMixParams;
pub const PleConvParams = graphs.PleConvParams;
pub const Bf16RmsNormResidualParams = graphs.Bf16RmsNormResidualParams;
pub const Bf16GdnNormGateParams = graphs.Bf16GdnNormGateParams;
pub const H256RotQuantParams = graphs.H256RotQuantParams;
pub const AttnGateRotQuantParams = graphs.AttnGateRotQuantParams;
pub const AttnGateMulRotParams = graphs.AttnGateMulRotParams;
pub const StridedAttnGateQuantParams = graphs.StridedAttnGateQuantParams;
pub const GdnNormGateRotParams = graphs.GdnNormGateRotParams;
pub const GdnNormGateQuantParams = graphs.GdnNormGateQuantParams;
pub const RmsNormRotParams = graphs.RmsNormRotParams;
pub const H256RotParams = graphs.H256RotParams;

test "turbonax-qwen4: all 18 graphs validate comptime and derive exact ABI layouts" {
    try std.testing.expectEqual(@as(usize, 18), graphs.GRAPHS.len);
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(GdnChunkParams));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(HcMixParams));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(PleConvParams));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(Bf16RmsNormResidualParams));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(Bf16GdnNormGateParams));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(H256RotQuantParams));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(AttnGateRotQuantParams));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(AttnGateMulRotParams));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(StridedAttnGateQuantParams));
    try std.testing.expectEqual(@as(usize, 20), @sizeOf(GdnNormGateRotParams));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(GdnNormGateQuantParams));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(RmsNormRotParams));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(H256RotParams));
    inline for (graphs.GRAPHS) |entry| {
        const abi = comptime fusion.params.deriveRootAbiLayout(entry.graph.single, .metal);
        try std.testing.expect(abi.buffers.len >= 2 and abi.buffers.len <= 10);
    }
}

test {
    _ = shared;
    _ = bf16;
    _ = int8;
}
