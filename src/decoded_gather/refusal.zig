// SPDX-License-Identifier: Apache-2.0
//! Host-only refusal specification for v1 `src/decoded_gather/decoded_gather.zig`
//! (`gather_nax` / `gather_nax_gu` bodies).
//!
//! Pure Zig with no MLX dependency so both `decoded_gather.zig` (`TILE_ROWS`) and host
//! refusal-parity tests share the exact same limits.

pub const DType = enum { bfloat16, float16, other };

/// Rows per tile (shared with `src/decoded_gather/decoded_gather.zig`).
pub const TILE_ROWS: c_int = 64;

/// Host-only check of the `gather_nax` / `gather_nax_gu` header invariants:
/// 16-bit float (`bf16`/`f16`), `pairs >= TILE_ROWS`, positive `K`/`N`/`E`,
/// `K` a multiple of 64 (`2 * UNIT`), and `N` a multiple of 128 (`BODY`) or 64 (`BODY_GU`).
pub fn accepts(dt: DType, pairs: c_int, k: c_int, n: c_int, e: c_int, is_gu: bool) bool {
    if (dt != .bfloat16 and dt != .float16) return false;
    if (pairs < TILE_ROWS or k <= 0 or n <= 0 or e <= 0) return false;
    if (@rem(k, 64) != 0) return false;
    const n_mult: c_int = if (is_gu) 64 else 128;
    if (@rem(n, n_mult) != 0) return false;
    return true;
}
