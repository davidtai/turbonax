// SPDX-License-Identifier: Apache-2.0
//! Composable Metal 4.0 Attention & DiT KGDAG kernel group (`turbonax_attn`, Package A).

const std = @import("std");
const qs = @import("quicksilver");

pub const common = @import("common.zig");
pub const graphs = @import("graphs.zig");
pub const nax_attention = @import("nax_attention.zig");
pub const lane_attn = @import("lane_attn.zig");
pub const qkv_mpp = @import("qkv_mpp.zig");
pub const int8_attn = @import("int8_attn.zig");

pub const AttnDenseNaxParams = graphs.AttnDenseNaxParams;
pub const AttnDenseNax256Q8Params = graphs.AttnDenseNax256Q8Params;
pub const AttnLanePartialParams = graphs.AttnLanePartialParams;
pub const AttnLaneTailParams = graphs.AttnLaneTailParams;
pub const AttnLaneMergeParams = graphs.AttnLaneMergeParams;
pub const AttnQkvMppParams = graphs.AttnQkvMppParams;
pub const AttnInt8QuantParams = graphs.AttnInt8QuantParams;
pub const AttnInt8VprepParams = graphs.AttnInt8VprepParams;
pub const AttnFlashInt8D128Params = graphs.AttnFlashInt8D128Params;

/// Complete list of AOT-precompiled bundles in `turbonax_attn` (57 graphs, zero runtime JIT).
pub fn allServedBundles() []const qs.KernelBundle {
    const S = struct {
        const a = nax_attention.allServedBundles();
        const b = lane_attn.allServedBundles();
        const c = qkv_mpp.allServedBundles();
        const d = int8_attn.allServedBundles();
        const combined = blk: {
            var arr: [a.len + b.len + c.len + d.len]qs.KernelBundle = undefined;
            @memcpy(arr[0..a.len], a);
            @memcpy(arr[a.len .. a.len + b.len], b);
            @memcpy(arr[a.len + b.len .. a.len + b.len + c.len], c);
            @memcpy(arr[a.len + b.len + c.len ..], d);
            break :blk arr;
        };
    };
    return &S.combined;
}

test "turbonax_attn: all 57 Package A graphs have AOT bundles" {
    try std.testing.expectEqual(graphs.GRAPHS.len, allServedBundles().len);
    try std.testing.expectEqual(@as(usize, 57), graphs.GRAPHS.len);
}

test {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(common);
    std.testing.refAllDecls(graphs);
    std.testing.refAllDecls(nax_attention);
    std.testing.refAllDecls(lane_attn);
    std.testing.refAllDecls(qkv_mpp);
    std.testing.refAllDecls(int8_attn);
}
