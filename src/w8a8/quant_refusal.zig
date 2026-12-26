// SPDX-License-Identifier: Apache-2.0
//! Host-only (MLX-free) v1 refusal predicates for F3 quant & rotation entry points:
//!   - `refusalQuant` (`src/root.zig:quantizeI8`)
//!   - `refusalQuantWithRot` (`src/root.zig:quantizeI8WithRot`)
//!   - `refusalQuantActSmallM` (`src/w8a8/hint8_gemv.zig:quantizeActSmallM`)
//!   - `refusalRotateHint8` (`src/w8a8/hint8_gemv.zig:rotateHint8`)
//!   - `refusalRotate` (`src/w8a8/hint8_gemv.zig:rotateHint8X*`)
//!
//! Delegated verbatim by v1 entry points and called directly by the host refusal-parity
//! test (`tests/f3_quant_refusal_parity_test.zig`).

const std = @import("std");
const bf64 = @import("w8a8_block_f64");

pub const max_k: c_int = 65_536;
pub const rot_max_m: c_int = 16;
pub const narrow_max_m: c_int = 64;

pub const DType = enum(u8) {
    bfloat16,
    float16,
    float32,
    int8,
    uint8,
    int32,
    uint32,
    other,
};

pub fn fromMlxDType(dt: anytype) DType {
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

/// Host-only refusal predicate for `src/root.zig:quantizeI8` (word-for-word v1 spec).
pub fn refusalQuant(x_shape: []const c_int, x_dt: DType, f: bf64.Format) ?[]const u8 {
    if (x_shape.len != 2 or x_shape[0] < 1) return "x must be [M, K] with M at least 1";
    if (x_shape[0] > @divTrunc(std.math.maxInt(c_int), 256)) return "M is too large for the quantization grid";
    if (x_dt != .bfloat16 and x_dt != .float32) return "x must be bf16 or f32";
    if (x_shape[1] < 64 or @rem(x_shape[1], 64) != 0 or x_shape[1] > max_k) return "K must be a multiple of 64 from 64 to 65536";
    if (f.h > 256) return "the rotation must be at most 256";
    if (f.invalid(@intCast(x_shape[1]))) |why| return why;
    return null;
}

/// Host-only refusal predicate for `src/root.zig:quantizeI8WithRot` (word-for-word v1 spec).
pub fn refusalQuantWithRot(x_shape: []const c_int, x_dt: DType, f: bf64.Format, rot_dt: DType) ?[]const u8 {
    if (refusalQuant(x_shape, x_dt, f)) |why| return why;
    if (rot_dt != .bfloat16 and rot_dt != .float32) return "rot_dt must be bf16 or f32";
    return null;
}

/// Host-only refusal predicate for `src/w8a8/hint8_gemv.zig:quantizeActSmallM` (word-for-word v1 spec).
pub fn refusalQuantActSmallM(x_shape: []const c_int, x_dt: DType) ?[]const u8 {
    if (x_shape.len != 2) return "x must be [M, K]";
    const m = x_shape[0];
    const k = x_shape[1];
    if (m < 1 or m > narrow_max_m) return "M must be 1 to 64";
    if (k < 256 or @rem(k, 256) != 0 or k > max_k) return "K must be a multiple of 256 from 256 to 65536";
    if (x_dt != .bfloat16 and x_dt != .float32) return "x must be bf16 or f32";
    return null;
}

/// Host-only refusal predicate for `src/w8a8/hint8_gemv.zig:rotateHint8` (word-for-word v1 spec).
pub fn refusalRotateHint8(x_shape: []const c_int, x_dt: DType, h_blk: c_int, out_dt: DType) ?[]const u8 {
    if (x_shape.len != 2) return "x must be [M, K]";
    if (x_shape[0] < 1) return "M must be at least 1";
    if (h_blk != 64 and h_blk != 128 and h_blk != 256) return "HINT8 block size must be 64, 128 or 256";
    if (x_shape[1] < h_blk or @rem(x_shape[1], h_blk) != 0 or x_shape[1] > max_k) return "K must be a multiple of h_blk up to 65536";
    if (x_dt != .bfloat16 and x_dt != .float16 and x_dt != .float32) return "x must be bf16, f16 or f32";
    if (out_dt != .bfloat16 and out_dt != .float16 and out_dt != .float32) return "the output must be bf16, f16 or f32";
    return null;
}

/// Host-only refusal predicate for `src/w8a8/hint8_gemv.zig:rotateHint8X*` (word-for-word v1 spec).
pub fn refusalRotate(x_shape: []const c_int, x_dt: DType, out_dt: DType) ?[]const u8 {
    if (x_shape.len != 2) return "x must be [M, K]";
    const m = x_shape[0];
    const k = x_shape[1];
    if (m < 1 or m > rot_max_m) return "M must be 1 to 16";
    if (k < 64 or @rem(k, 64) != 0 or k > max_k) return "K must be a multiple of 64 from 64 to 65536";
    const f = bf64.Format.hint8(@intCast(k)) orelse return "K has no HINT8 format";
    if (f.h != 64 and f.h != 128 and f.h != 256) return "HINT8 block size must be 64, 128 or 256";
    if (x_dt != .bfloat16 and x_dt != .float32) return "x must be bf16 or f32";
    if (out_dt != .bfloat16 and out_dt != .float16 and out_dt != .float32) return "the output must be bf16, f16 or f32";
    return null;
}
