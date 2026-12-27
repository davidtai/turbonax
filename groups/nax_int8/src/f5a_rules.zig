// SPDX-License-Identifier: Apache-2.0
//! Single-owner pure-Zig parameter derivation rules shared by BOTH v1 (`src/w8a8/hint8_{gemv,decode}.zig`)
//! and v2 (`groups/nax_int8/src/f5a_dispatch.zig`) so v2 derives exact v1 inner block sizes, FWHT sizes,
//! and Q4-G64 staging modes from tensor shapes/dtypes with zero caller-chosen drift.

const hint8_format = @import("hint8_format");

/// Derives v1's HINT8 GEMV inner block size `B_BLK` (`src/w8a8/hint8_gemv.zig:resolveRowBBlk`).
/// Returns `null` when `k` has no valid HINT8 format or `f.h` is not in `{64, 128, 256}`.
/// In row mode on 256-block weights with `M >= 4` and `K % 128 == 0`, switches `256 -> 128`
/// (8 lanes/row, 4 rows/SG) matching v1's reduction tree bit-for-bit.
pub fn resolveRowBBlk(m: u32, k: u32, is_row: bool) ?u32 {
    if (k < 64 or (k % 64) != 0) return null;
    const f = hint8_format.Format.hint8(k) orelse return null;
    if (f.h != 64 and f.h != 128 and f.h != 256) return null;
    const default_b: u32 = @intCast(f.h);
    if (!is_row) return default_b;
    if (m >= 4 and default_b == 256 and (k % 128) == 0) return 128;
    return default_b;
}

/// Derives v1's HINT8 format scale block width `f.b` (used for `ws` shape `[K / f.b, N]` in block mode)
/// and FWHT rotation width `f.h` (used by STEP 3 `gemvHint8Fused`, `src/w8a8/hint8_decode.zig:1207`).
pub const Hint8FormatDims = struct {
    h_blk: u32,
    scale_blk: u32,
    row_only_scale: bool,
};

pub fn resolveHint8FormatDims(k: u32) ?Hint8FormatDims {
    if (k < 64 or (k % 64) != 0) return null;
    const f = hint8_format.Format.hint8(k) orelse return null;
    if (f.h != 64 and f.h != 128 and f.h != 256) return null;
    return .{
        .h_blk = @intCast(f.h),
        .scale_blk = @intCast(f.b),
        .row_only_scale = (f.scale == .row),
    };
}

/// Derives v1's STEP 18 affine Q4-G64 GEMV staging mode (`src/w8a8/hint8_decode.zig:2416-2423`):
///   - `0`: unstaged (`x` is f32 or `M * K * 2 > 16384`)
///   - `1`: staged `x_tg` without `x_sum64` (`M * K * 2 <= 16384` and `x_bytes + sum_bytes > 16384`)
///   - `2`: staged `x_tg` + `x_sum64` (`x_bytes + sum_bytes <= 16384`)
pub fn resolveQ4G64Mode(m: u32, k: u32, x_is_f32: bool) u8 {
    const x_bytes: u64 = @as(u64, m) * @as(u64, k) * 2;
    const sum_bytes: u64 = @as(u64, m) * @as(u64, k / 64) * 4;
    if (x_is_f32 or x_bytes > 16384) return 0;
    if (x_bytes + sum_bytes <= 16384) return 2;
    return 1;
}
