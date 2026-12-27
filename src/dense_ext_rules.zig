// SPDX-License-Identifier: Apache-2.0
//! Single-owner pure-Zig schedule, grid, and refusal derivation rules shared by BOTH
//! v1 (`src/root.zig:blockConfigFor`, `src/root.zig:refusalBlock`,
//! `src/w8a8/hint8_gemv.zig`, `src/w8a8/hint8_decode.zig`) and v2
//! (`groups/dense_int8/src/f4_ext_dispatch.zig`, `narrow_fused_dispatch.zig`).
//!
//! Every F4-B tile, split-K factor, swizzle, 2D-order, `BM/BN/NSG`, scale layout, grid size,
//! and refusal predicate comes from this module so callers pass only tensors and model-level
//! routing (`FoldRoute`, `NarrowRoute`) with zero caller-supplied tile or meta overrides.

const std = @import("std");
pub const rf_rules = @import("dense_rf_rules.zig");
pub const tune = rf_rules.tune;
pub const refusal = @import("dense_ext_v1_refusal.zig");
const w8a8 = @import("w8a8_block_f64");

pub const B256_FMT: w8a8.Format = .{ .h = 256, .scale = .block, .b = 256, .wrow = false };

/// Model-level caller routing for B256F (`WROW=0, FB=256`) block-fold GEMMs (`DenseInt8FoldExtCore`).
pub const FoldRoute = enum(u8) {
    /// Standard `tune.pick(&tune.block_rows, machineKey(arch), .int8, m, n, k)` table lookup.
    block_rows,
    /// `tune.qwen4SmallMBlockConfig(5, ...)` small-M Law-3 preset (`M=16..256`), falling through to `block_rows`.
    small_m_mode5,
    /// `tune.qwen4SmallMBlockConfig(6, ...)` small-M preset (`M=16..512`), falling through to `block_rows`.
    small_m_mode6,
    /// `tune.qwen4SmallMBlockConfig(7, ...)` small-M preset (`M=16..512`, M=129..256 fix), falling through to `block_rows`.
    small_m_mode7,
};

/// Base `block_rows` lookup shared by v1 `src/root.zig:blockConfigFor` and v2 `foldConfigFor`.
pub fn blockBaseConfigFor(arch: []const u8, f: w8a8.Format, m: c_int, n: c_int, k: c_int) ?tune.Config {
    const key = tune.machineKey(arch);
    const t = tune.pick(&tune.block_rows, key, .int8, m, n, k);
    return tune.withFormat(if (t.mode == 2 or t.mode == 3) t else tune.block_fallback, f);
}

/// Single-owner B256F (`WROW=0, FB=256`) MODE 2 schedule selector for `DenseInt8FoldExtCore`
/// and `DenseFoldDet5Dn`.
pub fn foldConfigFor(arch: []const u8, m: c_int, n: c_int, k: c_int, route: FoldRoute) tune.Config {
    const small_m: ?tune.Config = switch (route) {
        .block_rows => null,
        .small_m_mode5 => tune.qwen4SmallMBlockConfig(5, B256_FMT, m, n, k),
        .small_m_mode6 => tune.qwen4SmallMBlockConfig(6, B256_FMT, m, n, k),
        .small_m_mode7 => tune.qwen4SmallMBlockConfig(7, B256_FMT, m, n, k),
    };
    return small_m orelse blockBaseConfigFor(arch, B256_FMT, m, n, k).?;
}

pub fn toBlockRefusalConfig(cfg: tune.Config) refusal.BlockConfig {
    return .{
        .mode = @intCast(cfg.mode),
        .fold = @intCast(cfg.fold),
        .fb = @intCast(cfg.fb),
        .wrow = cfg.wrow,
        .bm = @intCast(cfg.bm),
        .bn = @intCast(cfg.bn),
        .nsg = @intCast(cfg.nsg),
        .swz = @intCast(cfg.swz),
        .two = cfg.two,
        .split = @intCast(cfg.split),
    };
}

/// Single-owner per-slice threadgroup count (`no_dead_tg = false`), delegating to `dense_rf_rules`.
pub fn sliceThreadgroups64(cfg: tune.Config, m: u32, n: u32) u64 {
    return rf_rules.sliceThreadgroups64(cfg, m, n);
}

pub fn sliceThreadgroups(cfg: tune.Config, m: u32, n: u32) u32 {
    return rf_rules.sliceThreadgroups(cfg, m, n);
}

/// Model-level caller routing for narrow M=1..64 INT8xINT8 NAX GEMMs (`DenseInt8NarrowExtCore`).
pub const NarrowRoute = enum(u8) {
    /// Standard narrow GEMM (`plugins/inkling2_hint8/src/inkling2/hint8_trunk.zig:482`):
    /// `BN=64, NSG=4`, `BM=selectNarrowBm(m)`, RF or row-major B256F scales (`ws_blk_major=false`).
    default,
    /// Inkling 2 batched DFlash2 draft (`plugins/inkling2_hint8/src/inkling2/dflash2.zig:345-360`):
    /// `m > 16 and n <= 2304 and n % 32 == 0` -> `BN=32, NSG=2`;
    /// `m > 16 and 2304 < n <= 32768` or `n % 128 == 0` -> `BN=128, NSG=2` (promotes to `NSG=4` at `BM=64`).
    dflash_batch,
    /// Qwen4 small-M B256F narrow GEMM (`plugins/qwen4_hint8/src/hint8_linear.zig:433,442,1088`,
    /// `attn.zig:1444,1446`): `BM=16 (M<=32), NSG=4, BN = (N <= 2048 ? 32 : 64)`, block-major `ws` (`ws_blk_major=true`),
    /// row-major `xs` (`xs_blk_major=false`).
    b256f_small_m,
};

pub const NarrowSchedule = struct {
    bm: u32,
    bn: u32,
    nsg: u32,
    eff_nsg: u32,
    ws_blk_major: bool,
};

/// Single-owner narrow GEMM schedule selector derived from `(m, n, route)`.
/// Returns `null` when `route` does not accept the shape (e.g. `.b256f_small_m` with `m > 32`,
/// or `.dflash_batch` with an unsupported width).
pub fn narrowConfigFor(m: u32, n: u32, route: NarrowRoute) ?NarrowSchedule {
    if (m == 0 or n == 0) return null;
    return switch (route) {
        .default => blk: {
            if (m > 64) break :blk null;
            const bm: u32 = @intCast(refusal.selectNarrowBm(@intCast(m)));
            break :blk .{ .bm = bm, .bn = 64, .nsg = 4, .eff_nsg = 4, .ws_blk_major = false };
        },
        .dflash_batch => blk: {
            if (m > 64) break :blk null;
            const bm: u32 = @intCast(refusal.selectNarrowBm(@intCast(m)));
            const bn: u32 = if (m > 16 and n <= 2304 and (n % 32) == 0)
                32
            else if (m > 16 and n > 2304 and n <= 32768)
                128
            else if ((n % 128) == 0)
                128
            else
                break :blk null;
            const eff_nsg: u32 = if (bm == 64 and bn == 128) 4 else 2;
            break :blk .{ .bm = bm, .bn = bn, .nsg = 2, .eff_nsg = eff_nsg, .ws_blk_major = false };
        },
        .b256f_small_m => blk: {
            if (m > 32) break :blk null;
            const bn: u32 = if (n <= 2048) 32 else 64;
            break :blk .{ .bm = 16, .bn = bn, .nsg = 4, .eff_nsg = 4, .ws_blk_major = true };
        },
    };
}

fn ceilDivU64(a: u64, b: u64) u64 {
    return (a + b - 1) / b;
}

pub fn narrowGridTgs(sched: NarrowSchedule, m: u32, n: u32) u64 {
    const tm = ceilDivU64(m, sched.bm);
    const tn = if (sched.bm == 16) @as(u64, n / sched.bn) else ceilDivU64(n, sched.bn);
    return tm * tn;
}

test "dense_ext_rules: foldConfigFor and narrowConfigFor cover all live routes" {
    // Fold routes
    const f_br = foldConfigFor("applegpu_g17d", 64, 128, 512, .block_rows);
    try std.testing.expect(f_br.mode == 2 and f_br.fold == 1 and f_br.fb == 256 and !f_br.wrow and f_br.bm == 64 and f_br.bn == 128 and f_br.nsg == 8);
    const f_m5 = foldConfigFor("applegpu_g17d", 128, 1024, 2048, .small_m_mode5);
    try std.testing.expect(f_m5.bm == 32 and f_m5.bn == 32 and f_m5.nsg == 4 and f_m5.split == 1);
    const f_m6_sp = foldConfigFor("applegpu_g17d", 32, 2048, 4096, .small_m_mode6);
    try std.testing.expect(f_m6_sp.bm == 32 and f_m6_sp.bn == 64 and f_m6_sp.nsg == 4 and f_m6_sp.split == 4);
    const f_m6_64x32 = foldConfigFor("applegpu_g17d", 128, 2048, 512, .small_m_mode6);
    try std.testing.expect(f_m6_64x32.bm == 64 and f_m6_64x32.bn == 32 and f_m6_64x32.nsg == 4 and f_m6_64x32.split == 1);
    const f_m7_64x64 = foldConfigFor("applegpu_g17d", 192, 2048, 512, .small_m_mode7);
    try std.testing.expect(f_m7_64x64.bm == 64 and f_m7_64x64.bn == 64 and f_m7_64x64.nsg == 4 and f_m7_64x64.split == 1);
    const f_hc = foldConfigFor("applegpu_g17d", 64, 256, 8192, .block_rows);
    try std.testing.expect(f_hc.bm == 128 and f_hc.bn == 64 and f_hc.nsg == 8 and f_hc.split == 2);
    const f_256 = foldConfigFor("applegpu_g17d", 2048, 8640, 2304, .block_rows);
    try std.testing.expect(f_256.bm == 256 and f_256.bn == 64 and f_256.nsg == 8 and f_256.split == 1);

    // Narrow routes
    const n_def16 = narrowConfigFor(16, 128, .default).?;
    try std.testing.expect(n_def16.bm == 16 and n_def16.bn == 64 and n_def16.eff_nsg == 4 and !n_def16.ws_blk_major);
    const n_df16 = narrowConfigFor(16, 256, .dflash_batch).?;
    try std.testing.expect(n_df16.bm == 16 and n_df16.bn == 128 and n_df16.eff_nsg == 2);
    const n_df32_s = narrowConfigFor(24, 1024, .dflash_batch).?;
    try std.testing.expect(n_df32_s.bm == 32 and n_df32_s.bn == 32 and n_df32_s.eff_nsg == 2);
    const n_df64_w = narrowConfigFor(48, 4096, .dflash_batch).?;
    try std.testing.expect(n_df64_w.bm == 64 and n_df64_w.bn == 128 and n_df64_w.eff_nsg == 4);
    const n_b256_32 = narrowConfigFor(24, 2048, .b256f_small_m).?;
    try std.testing.expect(n_b256_32.bm == 16 and n_b256_32.bn == 32 and n_b256_32.eff_nsg == 4 and n_b256_32.ws_blk_major);
    const n_b256_64 = narrowConfigFor(24, 4096, .b256f_small_m).?;
    try std.testing.expect(n_b256_64.bm == 16 and n_b256_64.bn == 64 and n_b256_64.eff_nsg == 4 and n_b256_64.ws_blk_major);
    try std.testing.expectEqual(@as(?NarrowSchedule, null), narrowConfigFor(33, 2048, .b256f_small_m));
}
