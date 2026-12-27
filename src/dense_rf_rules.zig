// SPDX-License-Identifier: Apache-2.0
//! Single-owner pure-Zig parameter and schedule derivation rules shared by BOTH
//! v1 (`src/root.zig:configFor`, `src/root.zig:refusal`, `src/root.zig:gemmWith`)
//! and v2 (`groups/dense_int8/src/rf_dispatch.zig`).
//!
//! Every tile, split-K factor, swizzle, 2D-order, mode, grid size, and refusal check
//! for `gemm.metal` MODE 0/1 comes from this module so callers pass only tensors and
//! model-level routing (`RfRoute`) with zero duplicated tile or grid formulas.

const std = @import("std");
pub const tune = @import("tune.zig");
pub const refusal = @import("dense_rf_v1_refusal.zig");
pub const ext = @import("dense_ext_rules.zig");

/// Model-level caller routing for `gemm.metal` MODE 0/1 (`DenseInt8RfGemmCore`).
pub const RfRoute = enum(u8) {
    /// Standard `tune.pick(&tune.rows, tune.machineKey(arch), kind, m, n, k)` table lookup.
    default,
    /// Inkling 2 step router (`plugins/inkling2_hint8/src/inkling2/kernels.zig:4348`):
    /// BF16 -> F32 small-M split-K (`tune.router_small_m`, 32x32_sg4 split=9).
    router_small_m,
    /// Inkling 2 batched DFlash2 draft (`plugins/inkling2_hint8/src/inkling2/dflash2.zig:324-332`):
    /// INT8 `32x128`/`64x128` tile for `16 < m <= 128` on head-wide (`n > 32768`) or
    /// narrow split-K (`n <= 2304, k >= 4096`), falling through to `tune.rows` otherwise.
    dflash_batch,
};

/// Exact port of `plugins/inkling2_hint8/src/inkling2/dflash2.zig:324-332` (`batchGemmConfig`).
/// Returns `null` where the standard `tune.rows` table pick serves.
pub fn dflashBatchConfig(m: c_int, n: c_int, k: c_int) ?tune.Config {
    if (m > 16 and n > 32768) {
        if (m <= 32) return .{ .mode = 0, .bm = 32, .bn = 128, .nsg = 4, .bk = 64, .swz = 0, .two = false, .split = 1 };
        if (m <= 128) return .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 0, .two = false, .split = 1 };
    }
    if (m > 16 and m <= 128 and n <= 2304 and k >= 4096) {
        return .{ .mode = 0, .bm = if (m <= 32) 32 else 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 0, .two = false, .split = 4 };
    }
    return null;
}

/// Single-owner MODE 0/1 schedule selector called by both v1 (`src/root.zig:configFor`)
/// and v2 (`groups/dense_int8/src/rf_dispatch.zig`).
/// Returns `null` only when `route` is incompatible with `kind` (e.g. `.router_small_m`
/// with `.int8`, or `.dflash_batch` with `.bf16`).
pub fn rfConfigFor(arch: []const u8, kind: tune.Kind, m: c_int, n: c_int, k: c_int, route: RfRoute) ?tune.Config {
    const key = tune.machineKey(arch);
    return switch (route) {
        .default => tune.pick(&tune.rows, key, kind, m, n, k),
        .router_small_m => if (kind == .bf16) tune.router_small_m else null,
        .dflash_batch => if (kind == .int8)
            (dflashBatchConfig(m, n, k) orelse tune.pick(&tune.rows, key, .int8, m, n, k))
        else
            null,
    };
}

/// Convert `tune.Config` into the MLX-free refusal/grid config struct (`dense_rf_v1_refusal.GemmConfig`).
pub fn toRefusalConfig(cfg: tune.Config) refusal.GemmConfig {
    return .{
        .mode = @intCast(cfg.mode),
        .fold = @intCast(cfg.fold),
        .bm = @intCast(cfg.bm),
        .bn = @intCast(cfg.bn),
        .nsg = @intCast(cfg.nsg),
        .bk = @intCast(cfg.bk),
        .swz = @intCast(cfg.swz),
        .two = cfg.two,
        .split = @intCast(cfg.split),
    };
}

/// Single-owner per-slice threadgroup count for `gemm.metal` MODE 0/1 (`no_dead_tg = false`),
/// delegating directly to `dense_rf_v1_refusal.gemmThreadgroups`.
pub fn sliceThreadgroups64(cfg: tune.Config, m: u32, n: u32) u64 {
    const tgs = refusal.gemmThreadgroups(toRefusalConfig(cfg), @intCast(m), @intCast(n), false);
    return @intCast(tgs);
}

pub fn sliceThreadgroups(cfg: tune.Config, m: u32, n: u32) u32 {
    return @intCast(sliceThreadgroups64(cfg, m, n));
}

test "dense_rf_rules: all tune.rows, router_small_m, dflashBatchConfig, and fallback keep bk==64 and fold==0" {
    for (tune.rows) |r| {
        try std.testing.expectEqual(@as(c_int, 64), r.cfg.bk);
        try std.testing.expectEqual(@as(c_int, 0), r.cfg.fold);
        try std.testing.expect(r.cfg.mode == 0 or r.cfg.mode == 1);
    }
    try std.testing.expectEqual(@as(c_int, 64), tune.fallback.bk);
    try std.testing.expectEqual(@as(c_int, 0), tune.fallback.fold);
    try std.testing.expectEqual(@as(c_int, 64), tune.router_small_m.bk);
    try std.testing.expectEqual(@as(c_int, 0), tune.router_small_m.fold);

    // Route kind checks
    try std.testing.expectEqual(@as(?tune.Config, null), rfConfigFor("applegpu_g17d", .int8, 16, 128, 2304, .router_small_m));
    try std.testing.expectEqual(@as(?tune.Config, null), rfConfigFor("applegpu_g17d", .bf16, 24, 2304, 4096, .dflash_batch));

    // router_small_m
    const rt = rfConfigFor("applegpu_g17d", .bf16, 16, 128, 2304, .router_small_m).?;
    try std.testing.expectEqualDeep(tune.router_small_m, rt);

    // dflash_batch matches dflash2.zig:324-332
    const df_lm32 = rfConfigFor("applegpu_g17d", .int8, 24, 201024, 2304, .dflash_batch).?;
    try std.testing.expect(df_lm32.bm == 32 and df_lm32.bn == 128 and df_lm32.nsg == 4 and df_lm32.split == 1 and df_lm32.bk == 64 and df_lm32.fold == 0);
    const df_lm64 = rfConfigFor("applegpu_g17d", .int8, 64, 201024, 2304, .dflash_batch).?;
    try std.testing.expect(df_lm64.bm == 64 and df_lm64.bn == 128 and df_lm64.nsg == 4 and df_lm64.split == 1 and df_lm64.bk == 64 and df_lm64.fold == 0);
    const df_sp32 = rfConfigFor("applegpu_g17d", .int8, 24, 2304, 4096, .dflash_batch).?;
    try std.testing.expect(df_sp32.bm == 32 and df_sp32.bn == 128 and df_sp32.nsg == 4 and df_sp32.split == 4 and df_sp32.bk == 64 and df_sp32.fold == 0);
    const df_sp64 = rfConfigFor("applegpu_g17d", .int8, 64, 2304, 4096, .dflash_batch).?;
    try std.testing.expect(df_sp64.bm == 64 and df_sp64.bn == 128 and df_sp64.nsg == 4 and df_sp64.split == 4 and df_sp64.bk == 64 and df_sp64.fold == 0);
    // dflash_batch falls back to tune.rows outside its batched band
    const df_fb = rfConfigFor("applegpu_g17d", .int8, 16, 201024, 2304, .dflash_batch).?;
    try std.testing.expectEqualDeep(tune.pick(&tune.rows, "applegpu_g17d", .int8, 16, 201024, 2304), df_fb);

    // machineKey normalization inside rfConfigFor
    try std.testing.expectEqualDeep(
        rfConfigFor("applegpu_g17d", .int8, 256, 2304, 3072, .default).?,
        rfConfigFor("applegpu_g17s", .int8, 256, 2304, 3072, .default).?,
    );
    try std.testing.expectEqualDeep(tune.fallback, rfConfigFor("", .int8, 64, 128, 256, .default).?);
}

test {
    _ = ext;
}
