// SPDX-License-Identifier: Apache-2.0
//! Single-owner pure-Zig parameter and grid derivation rules for F3 quant & rotation kernels,
//! shared by BOTH v1 (`src/root.zig`, `src/w8a8/hint8_gemv.zig`) and v2
//! (`groups/quant/src/f3_dispatch.zig`) so callers pass only tensors + model-level `Format`/`Side`
//! and never choose scheduling modes, threadgroup widths, or grids directly.

const std = @import("std");
const hint8_format = @import("hint8_format");

pub const Format = hint8_format.Format;
pub const Side = hint8_format.Side;

pub const QUANT_TG_THREADS: u32 = 256;
pub const QUANT_FAST_MIN_M: u32 = 512;
pub const ROT_NSG: u32 = 4;
pub const ROT_TG_THREADS: u32 = ROT_NSG * 32; // 128
pub const SMALLM_MAX_NSG: u32 = 16;

/// Reads `TNX_QUANT_FAST` from the process environment (`"1"` or `"true"` -> `1`, else `0`).
/// Mode `2` (RPT=4) has zero served callers across Qwen4, DeepSeek, and Inkling 2 and is not used.
pub fn quantFastModeEnv() u8 {
    if (std.c.getenv("TNX_QUANT_FAST")) |ptr| {
        const val = std.mem.span(ptr);
        if (std.mem.eql(u8, val, "1") or std.mem.eql(u8, val, "true")) return 1;
    }
    return 0;
}

/// Resolved schedule and launch geometry for `quantizeI8` / `quantizeI8WithRot`.
pub const QuantPlan = struct {
    h_val: u32,
    b_val: u32,
    /// `0` (1 row/TG R1) or `1` (8 rows/TG fast path; only when `b == 256`, `h == 256`,
    /// `k % 256 == 0`, `m >= 512`, and `TNX_QUANT_FAST` enables it).
    fast_mode: u8,
    sg: u32,
    nseg: u32,
    /// Threadgroup count grid for v2 `dispatchThreadgroups`.
    grid_tg: [3]u32,
    /// Thread count grid for v1 `dispatchThreads` (`grid_tg[0] * 256`).
    v1_grid_threads: [3]u32,
    tg_threads: u32,
};

/// Pure derivation of `(h_val, b_val, fast_mode, sg, nseg, grid)` with explicit `fast_env`
/// (`0` or `1`; any other value collapses to `0`).
pub fn resolveQuantPlanWithFast(
    m: u32,
    k: u32,
    format: Format,
    side: Side,
    fast_env: u8,
) ?QuantPlan {
    if (m == 0 or k < 64 or (k % 64) != 0) return null;
    if (format.h > 256) return null;
    if (format.invalid(k) != null) return null;

    const per_row = format.scale == .row or (format.scale == .block and format.wrow and side == .w);
    const b_val: u32 = if (per_row) 0 else format.b;
    const h_val: u32 = format.h;
    const fast_mode: u8 = if (b_val == 256 and h_val == 256 and (k % 256) == 0 and m >= QUANT_FAST_MIN_M and fast_env == 1) 1 else 0;

    const sg0: u32 = if (h_val > 32) h_val else 32;
    const sg: u32 = if (b_val > sg0) b_val else sg0;
    if ((k % sg) != 0) return null;
    const nseg: u32 = k / sg;

    const gx_tg: u32 = if (fast_mode == 1) (m + 7) / 8 else m;
    const gy_tg: u32 = if (b_val > 0) (nseg + 7) / 8 else 1;
    return .{
        .h_val = h_val,
        .b_val = b_val,
        .fast_mode = fast_mode,
        .sg = sg,
        .nseg = nseg,
        .grid_tg = .{ gx_tg, gy_tg, 1 },
        .v1_grid_threads = .{ gx_tg * QUANT_TG_THREADS, gy_tg, 1 },
        .tg_threads = QUANT_TG_THREADS,
    };
}

/// Derives the `quantizeI8` / `quantizeI8WithRot` plan using `quantFastModeEnv()`.
pub fn resolveQuantPlan(m: u32, k: u32, format: Format, side: Side) ?QuantPlan {
    return resolveQuantPlanWithFast(m, k, format, side, quantFastModeEnv());
}

/// Resolved schedule and launch geometry for `quantizeActSmallM` (`RF` and `B256F`).
pub const SmallMPlan = struct {
    nb: u32,
    nsg_q: u32,
    grid_tg: [3]u32,
    v1_grid_threads: [3]u32,
    tg_threads: u32,
};

/// Single-owner derivation of `(nb, nsg_q, grid, tg)` for `quantizeActSmallM`.
pub fn resolveSmallMPlan(m: u32, k: u32, is_block: bool) ?SmallMPlan {
    if (m == 0 or k < 256 or (k % 256) != 0) return null;
    const nb: u32 = k / 256;
    const nsg_q: u32 = if (nb <= SMALLM_MAX_NSG) nb else SMALLM_MAX_NSG;
    if (is_block) {
        return .{
            .nb = nb,
            .nsg_q = nsg_q,
            .grid_tg = .{ nb, m, 1 },
            .v1_grid_threads = .{ nb * 32, m, 1 },
            .tg_threads = 32,
        };
    }
    const tg = nsg_q * 32;
    return .{
        .nb = nb,
        .nsg_q = nsg_q,
        .grid_tg = .{ m, 1, 1 },
        .v1_grid_threads = .{ m * tg, 1, 1 },
        .tg_threads = tg,
    };
}

/// Resolved schedule and launch geometry for STEP 1 rotation (`rotateHint8` / `rotateHint8X*`).
pub const RotatePlan = struct {
    h_blk: u32,
    nb: u32,
    grid_tg: [3]u32,
    v1_grid_threads: [3]u32,
    tg_threads: u32,
};

/// Derives STEP 1 rotation geometry for an explicit Hadamard block size `h_blk in {64, 128, 256}`.
pub fn resolveRotateHPlan(m: u32, k: u32, h_blk: u32) ?RotatePlan {
    if (m == 0) return null;
    if (h_blk != 64 and h_blk != 128 and h_blk != 256) return null;
    if (k < h_blk or (k % h_blk) != 0) return null;
    const nb: u32 = k / h_blk;
    const gx_tg: u32 = (nb + ROT_NSG - 1) / ROT_NSG;
    return .{
        .h_blk = h_blk,
        .nb = nb,
        .grid_tg = .{ gx_tg, m, 1 },
        .v1_grid_threads = .{ gx_tg * ROT_TG_THREADS, m, 1 },
        .tg_threads = ROT_TG_THREADS,
    };
}

/// Derives `h_blk` from `Format.hint8(k)` (matching v1 `rotateHint8X` / `rotateHint8XWithDtype`).
pub fn resolveRotateXPlan(m: u32, k: u32) ?RotatePlan {
    if (k < 64 or (k % 64) != 0) return null;
    const f = Format.hint8(k) orelse return null;
    return resolveRotateHPlan(m, k, f.h);
}

/// Derives `h_blk` from an explicit model weight `Format` (e.g. Inkling 2 `I8-H64-RF` at `K=1152`)
/// or from `Format.hint8(k)` when `format == null`.
pub fn resolveRotatePlan(m: u32, k: u32, format: ?Format) ?RotatePlan {
    if (format) |f| {
        if (f.invalid(k) != null) return null;
        return resolveRotateHPlan(m, k, f.h);
    }
    return resolveRotateXPlan(m, k);
}

test "f3_rules: quant plan derivation matches v1 rules" {
    const f_b256 = Format{ .h = 256, .scale = .block, .b = 256 };
    const f_split = Format{ .h = 256, .scale = .block, .b = 256, .wrow = true };

    // M=511 stays R1 even when TNX_QUANT_FAST=1; M=512 switches to fast_mode=1.
    const p511 = resolveQuantPlanWithFast(511, 2048, f_b256, .x, 1).?;
    try std.testing.expectEqual(@as(u8, 0), p511.fast_mode);
    try std.testing.expectEqual([3]u32{ 511, 1, 1 }, p511.grid_tg);

    const p512 = resolveQuantPlanWithFast(512, 5120, f_b256, .x, 1).?;
    try std.testing.expectEqual(@as(u8, 1), p512.fast_mode);
    try std.testing.expectEqual([3]u32{ 64, 3, 1 }, p512.grid_tg);
    try std.testing.expectEqual([3]u32{ 64 * 256, 3, 1 }, p512.v1_grid_threads);

    // Unserved mode 2 is ignored (collapses to 0).
    const p_m2 = resolveQuantPlanWithFast(512, 2048, f_b256, .x, 2).?;
    try std.testing.expectEqual(@as(u8, 0), p_m2.fast_mode);

    // Split B256F/RF format: side=.w derives per-row b_val=0 and fast_mode=0.
    const p_w = resolveQuantPlanWithFast(1024, 2048, f_split, .w, 1).?;
    try std.testing.expectEqual(@as(u32, 0), p_w.b_val);
    try std.testing.expectEqual(@as(u8, 0), p_w.fast_mode);
    try std.testing.expectEqual([3]u32{ 1024, 1, 1 }, p_w.grid_tg);
}

test "f3_rules: small-M and rotate plan derivation" {
    const sm_rf_9 = resolveSmallMPlan(8, 2304, false).?;
    try std.testing.expectEqual(@as(u32, 9), sm_rf_9.nb);
    try std.testing.expectEqual(@as(u32, 9), sm_rf_9.nsg_q);
    try std.testing.expectEqual(@as(u32, 9 * 32), sm_rf_9.tg_threads);

    const sm_rf_cap = resolveSmallMPlan(4, 16384, false).?;
    try std.testing.expectEqual(@as(u32, 64), sm_rf_cap.nb);
    try std.testing.expectEqual(@as(u32, 16), sm_rf_cap.nsg_q);

    const sm_blk = resolveSmallMPlan(16, 512, true).?;
    try std.testing.expectEqual([3]u32{ 2, 16, 1 }, sm_blk.grid_tg);
    try std.testing.expectEqual(@as(u32, 32), sm_blk.tg_threads);

    const rx_2048 = resolveRotatePlan(16, 2048, null).?;
    try std.testing.expectEqual(@as(u32, 256), rx_2048.h_blk);
    try std.testing.expectEqual([3]u32{ 2, 16, 1 }, rx_2048.grid_tg);

    const rf_1152 = resolveRotatePlan(16, 1152, .{ .h = 64, .scale = .row }).?;
    try std.testing.expectEqual(@as(u32, 64), rf_1152.h_blk);
    try std.testing.expectEqual(@as(u32, 18), rf_1152.nb);
    try std.testing.expectEqual([3]u32{ 5, 16, 1 }, rf_1152.grid_tg);
}
