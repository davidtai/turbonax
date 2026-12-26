// SPDX-License-Identifier: Apache-2.0
//! Thin MLX -> `v1_refusal` descriptor adapter for `src/` v1 wrappers.
//! Keeps `src/v1_refusal.zig` free of `sdk`/`mlx` dependencies while guaranteeing
//! every v1 entry point delegates directly to the single pure-Zig refusal spec.

const sdk = @import("sdk");
const mlx = sdk.mlx;
const v1_refusal = @import("v1_refusal.zig");

pub fn toDType(dt: mlx.mlx_dtype) v1_refusal.DType {
    return switch (dt) {
        .bfloat16 => .bfloat16,
        .float16 => .float16,
        .float32 => .float32,
        .int8 => .int8,
        .uint8 => .uint8,
        .int32 => .int32,
        .uint32 => .uint32,
        else => .other,
    };
}

pub fn toDesc(a: mlx.mlx_array, buf: *[8]i32) v1_refusal.ArrayDesc {
    if (a.ctx == null) return .{ .shape = &.{}, .dtype = .other };
    const sh = mlx.getShape(a);
    if (sh.len > buf.len) return .{ .shape = &.{}, .dtype = toDType(mlx.mlx_array_dtype(a)) };
    for (sh, 0..) |d, i| buf[i] = @intCast(d);
    return .{ .shape = buf[0..sh.len], .dtype = toDType(mlx.mlx_array_dtype(a)) };
}

pub fn optDesc(opt: ?mlx.mlx_array, buf: *[8]i32) ?v1_refusal.ArrayDesc {
    const a = opt orelse return null;
    return toDesc(a, buf);
}
