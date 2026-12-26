// SPDX-License-Identifier: Apache-2.0
//! Host-only refusal specification for v1 `src/narrow/narrow.zig` (`gemmN32`).
//!
//! Pure Zig with no MLX dependency so both the v1 launcher (`narrow.zig`) and host
//! refusal-parity tests call the exact same predicate.

pub const DType = enum { bfloat16, float16, float32, other };

/// The columns the kernel's layout serves, and the K step it needs (8 simdgroups x 32).
pub const n: c_int = 32;
pub const k_step: c_int = 256;

/// Verbatim refusal check of `src/narrow/narrow.zig` `gemmN32`.
pub fn gemmN32Accepts(x_dt: DType, w_dt: DType, out_dt: DType, xs: []const c_int, ws: []const c_int) bool {
    if (x_dt != .bfloat16 or w_dt != .bfloat16) return false;
    if (out_dt != .bfloat16 and out_dt != .float16 and out_dt != .float32) return false;
    if (ws.len != 2 or xs.len != 2 or ws[0] != n or ws[1] != xs[1] or xs[0] < 1 or @rem(xs[1], k_step) != 0) return false;
    return true;
}
