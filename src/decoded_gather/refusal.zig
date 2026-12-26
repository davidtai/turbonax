// SPDX-License-Identifier: Apache-2.0
//! Written contract specification for `decoded_gather` (`gather_nax` / `gather_nax_gu` bodies).
//!
//! Note: v1 `src/decoded_gather/decoded_gather.zig` provides only Metal body constants
//! (`BODY`, `BODY_GU`, `TILE_ROWS = 64`) and GPU tests — it has no v1 launcher or refusal
//! function, so v1 never calls `accepts` (only `TILE_ROWS` is imported by `decoded_gather.zig`).
//! The real launch refusal lives in the external consumer. `accepts` encodes the written
//! header-comment specification at `src/decoded_gather/decoded_gather.zig:2-17` assuming
//! `UNIT = 32` (`K % 64 == 0`); any frozen table for `decoded_gather` therefore comes from
//! this written specification rather than a v1 runtime launcher.

pub const DType = enum { bfloat16, float16, other };

/// Rows per tile (shared with `src/decoded_gather/decoded_gather.zig`).
pub const TILE_ROWS: c_int = 64;

/// Written header-comment specification for `gather_nax` / `gather_nax_gu` (`UNIT = 32`):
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
