// SPDX-License-Identifier: Apache-2.0
//! Host-only refusal specification for v1 `src/mlx_gemm/mlx_gemm.zig` (`shapeOf`).
//!
//! Pure Zig with no MLX dependency so both the v1 launcher (`mlx_gemm.zig`) and host
//! refusal-parity tests call the exact same predicate.

pub const DType = enum { bfloat16, float16, float32, other };

/// A type the launch reads and widens to float exactly as astype does (`static_cast<float>`).
pub fn floatType(dt: DType) bool {
    return dt == .bfloat16 or dt == .float16 or dt == .float32;
}

/// Verbatim refusal check of `src/mlx_gemm/mlx_gemm.zig` `shapeOf`.
pub fn shapeOfDims(a_dt: DType, b_dt: DType, as_: []const c_int, bs: []const c_int) ?[3]u32 {
    if (!floatType(a_dt) or !floatType(b_dt)) return null;
    if (as_.len != 2 or bs.len != 2 or as_[1] != bs[1] or as_[0] < 1 or bs[0] < 1 or as_[1] < 1) return null;
    return .{ @intCast(as_[0]), @intCast(bs[0]), @intCast(as_[1]) };
}
