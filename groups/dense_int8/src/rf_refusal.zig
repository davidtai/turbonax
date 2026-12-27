// SPDX-License-Identifier: Apache-2.0
//! Host-only v1 refusal specification for `src/root.zig:refusal` (`gemm.metal` MODE 0/1).
//!
//! Zero MLX C dependency so both `src/root.zig:refusal` and the host refusal-parity grid
//! test (`tests/f4_rf_refusal_parity_test.zig`) execute the exact same predicate.

const std = @import("std");

/// Single-owner maximum K for `gemm.metal` MODE 0/1 (shared by `src/root.zig` and host tests).
pub const max_k: i32 = 65536;

pub const DType = enum {
    bfloat16,
    float16,
    float32,
    int8,
    int32,
    other,
};

pub const ArrayDesc = struct {
    shape: []const i32,
    dtype: DType,
};

pub const GemmKind = enum { bf16, int8 };

pub const GemmConfig = struct {
    mode: i32 = 0,
    fold: i32 = 0,
    bm: i32,
    bn: i32,
    nsg: i32,
    bk: i32 = 64,
    swz: i32 = 0,
    two: bool = false,
    split: i32 = 1,
};

fn ceilDiv(a: i64, b: i64) i64 {
    return @divTrunc(a + b - 1, b);
}

pub fn gemmThreadgroups(cfg: GemmConfig, m: i32, n: i32, no_dead_tg: bool) i64 {
    const tm = ceilDiv(m, cfg.bm);
    const tn = ceilDiv(n, cfg.bn);
    if (no_dead_tg) return tm * tn;
    const g = @min(@as(i64, 1) << @intCast(cfg.swz), tm);
    if (cfg.two) {
        const gc = @min(@as(i64, 1) << @intCast(cfg.swz), tn);
        return ceilDiv(tm, g) * g * ceilDiv(tn, gc) * gc;
    }
    return ceilDiv(tm, g) * g * tn;
}

/// Verbatim from `src/root.zig:refusal`, taking a lazy `no_dead_tg` provider so env-var validation
/// runs only at the grid check (matching base `src/root.zig` evaluation order).
pub fn refusalGemmMode01Lazy(
    kind: GemmKind,
    cfg: GemmConfig,
    x: ArrayDesc,
    w: ArrayDesc,
    xs: ?ArrayDesc,
    ws: ?ArrayDesc,
    out: DType,
    no_dead_tg_fn: *const fn () bool,
) ?[]const u8 {
    if (x.shape.len != 2 or w.shape.len != 2 or x.shape[1] != w.shape[1]) return "x and w must be [M, K] and [N, K]";
    const m = x.shape[0];
    const n = w.shape[0];
    const k = x.shape[1];
    if (m < 1 or n < 1) return "M and N must be at least 1";
    if (k < 64 or @rem(k, 64) != 0 or k > max_k) return "K must be a multiple of 64 from 64 to 65536";
    if (cfg.mode != 0 and cfg.mode != 1) return "the config's mode must be 0 or 1";
    if (cfg.fold != 0) return "a fold config goes through gemmI8Block";
    if (cfg.bm < 16 or cfg.bn < 16 or cfg.nsg < 1 or cfg.swz < 0 or cfg.swz > 8 or cfg.bk < 16 or cfg.split < 1 or cfg.split > 16) return "the config is out of range";
    if (@rem(k, cfg.split) != 0 or @rem(@divTrunc(k, cfg.split), 64) != 0) return "K / split must be a multiple of 64";
    if (cfg.mode == 1 and @rem(@divTrunc(k, cfg.split), cfg.bk) != 0) return "K / split must be a multiple of the config's slice depth";
    if (gemmThreadgroups(cfg, m, n, no_dead_tg_fn()) * cfg.split * cfg.nsg * 32 > std.math.maxInt(i32)) return "the grid is too large";
    if (@as(i64, m) * cfg.split > std.math.maxInt(i32)) return "M x split is too large";
    if (cfg.split > 1 and @as(i64, m) * n > std.math.maxInt(i32) - 256) return "M x N is too large for split-K";
    if (out != .bfloat16 and out != .float16 and out != .float32) return "the output must be bf16, f16 or f32";
    const want: DType = if (kind == .int8) .int8 else .bfloat16;
    if (x.dtype != want or w.dtype != want) return "x and w must be int8 (gemmI8) or bf16 (gemmBf16)";
    if (kind == .int8) {
        const a = xs orelse return "gemmI8 needs xs and ws";
        const b = ws orelse return "gemmI8 needs xs and ws";
        if (a.shape.len != 1 or a.shape[0] != m or b.shape.len != 1 or b.shape[0] != n) return "xs must be [M] and ws [N]";
        if (a.dtype != .float32 or b.dtype != .float32) return "xs and ws must be f32";
    }
    return null;
}

fn returnFalse() bool {
    return false;
}

fn returnTrue() bool {
    return true;
}

/// Convenience host-only entry point with an explicit `no_dead_tg` boolean.
pub fn refusalGemmMode01(
    kind: GemmKind,
    cfg: GemmConfig,
    x: ArrayDesc,
    w: ArrayDesc,
    xs: ?ArrayDesc,
    ws: ?ArrayDesc,
    out: DType,
    no_dead_tg: bool,
) ?[]const u8 {
    return refusalGemmMode01Lazy(kind, cfg, x, w, xs, ws, out, if (no_dead_tg) &returnTrue else &returnFalse);
}
