//! MLX arrays of host operands (src/host.zig), and the outputs read back.

const std = @import("std");
const mlx = @import("sdk").mlx;
const host = @import("host.zig");

const Elem = host.Elem;

/// An MLX array of `buf` (a copy): [rows, cols] of bf16, half or int8; the other formats as [rows, bytes a row] uint8.
pub fn array(k: Elem, buf: []const u8, rows: usize, cols: usize) mlx.mlx_array {
    const sh = [_]c_int{ @intCast(rows), @intCast(switch (k) {
        .bf16, .f16, .i8 => cols,
        else => cols * host.bitsOf(k) / 8,
    }) };
    const dt: mlx.mlx_dtype = switch (k) {
        .bf16 => .bfloat16,
        .f16 => .float16,
        .i8 => .int8,
        else => .uint8,
    };
    return mlx.mlx_array_new_data(buf.ptr, &sh, sh.len, dt);
}

/// An MLX f32 vector of `buf` (a copy).
pub fn vector(buf: []const f32) mlx.mlx_array {
    const sh = [_]c_int{@intCast(buf.len)};
    return mlx.mlx_array_new_data(buf.ptr, &sh, sh.len, .float32);
}

/// Output `idx` of an evaluated f32, bf16 or f16 array, as f64.
pub fn outAt(y: mlx.mlx_array, dt: mlx.mlx_dtype, idx: usize) f64 {
    return switch (dt) {
        .bfloat16 => host.bf16Value((mlx.mlx_array_data_bfloat16(y) orelse unreachable)[idx]),
        .float16 => (mlx.mlx_array_data_float16(y) orelse unreachable)[idx],
        else => (mlx.mlx_array_data_float32(y) orelse unreachable)[idx],
    };
}

/// `v` rounded to the output type, as f64.
pub fn roundTo(dt: mlx.mlx_dtype, v: f32) f64 {
    return switch (dt) {
        .bfloat16 => host.bf16Value(host.bf16Bits(v)),
        .float16 => @as(f16, @floatCast(v)),
        else => v,
    };
}

/// One unit in the last place of the output type, relative (bf16 2^-7, f16 2^-10, f32 2^-23).
pub fn relUlp(dt: mlx.mlx_dtype) f64 {
    return switch (dt) {
        .bfloat16 => std.math.pow(f64, 2, -7),
        .float16 => std.math.pow(f64, 2, -10),
        else => std.math.pow(f64, 2, -23),
    };
}
