// SPDX-License-Identifier: Apache-2.0
//! Composable Metal 4.0 MLX-affine quantized BF16 kernel group (`turbonax_nax_bf16`).

const std = @import("std");
const qs = @import("quicksilver");

pub const graphs = @import("graphs.zig");
pub const affine_matmul = @import("affine_matmul.zig");
pub const embed_gather = @import("embed_gather.zig");

pub const AffineFormat = graphs.AffineFormat;

/// Complete list of AOT-precompiled bundles in `turbonax_nax_bf16` (zero runtime JIT).
pub fn allServedBundles() []const qs.KernelBundle {
    const S = struct {
        const mm = affine_matmul.allServedBundles();
        const emb = embed_gather.allServedBundles();
        const combined = blk: {
            var arr: [mm.len + emb.len]qs.KernelBundle = undefined;
            @memcpy(arr[0..mm.len], mm);
            @memcpy(arr[mm.len..], emb);
            break :blk arr;
        };
    };
    return &S.combined;
}

test {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(graphs);
    std.testing.refAllDecls(affine_matmul);
    std.testing.refAllDecls(embed_gather);
}
