// SPDX-License-Identifier: Apache-2.0
//! Host-only v1 refusal specifications for F4-B (`gemmI8Block`, `FinalDn`, `gemmI8Narrow*`,
//! `gemmI8NarrowMulti3*`, `gemmI8NarrowB256F*`, `gemmI8NarrowFused`).
//!
//! Zero MLX C dependency so both v1 entry points (`src/root.zig`, `src/w8a8/hint8_gemv.zig`,
//! `src/w8a8/hint8_decode.zig`) and `tests/f4_ext_refusal_parity_test.zig` execute the exact
//! same predicate.

const std = @import("std");
const rf_v1 = @import("dense_rf_v1_refusal.zig");

pub const DType = enum {
    bfloat16,
    float16,
    float32,
    int8,
    int32,
    uint32,
    other,
};
pub const ArrayDesc = struct {
    shape: []const i32,
    dtype: DType,
};
pub const max_k: i32 = rf_v1.max_k;

pub const BlockConfig = struct {
    mode: i32 = 2,
    fold: i32 = 1,
    fb: i32 = 256,
    wrow: bool = false,
    bm: i32,
    bn: i32,
    nsg: i32,
    swz: i32 = 0,
    two: bool = false,
    split: i32 = 1,
};

fn ceilDiv(a: i64, b: i64) i64 {
    return @divTrunc(a + b - 1, b);
}

fn blockThreadgroups(cfg: BlockConfig, m: i32, n: i32, no_dead_tg: bool) i64 {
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

/// Verbatim from `src/root.zig:refusalBlock`.
pub fn refusalBlock(
    cfg: BlockConfig,
    x: ArrayDesc,
    w: ArrayDesc,
    xs: ArrayDesc,
    ws: ArrayDesc,
    out: DType,
    no_dead_tg: bool,
) ?[]const u8 {
    if (x.shape.len != 2 or w.shape.len != 2 or x.shape[1] != w.shape[1]) return "x and w must be [M, K] and [N, K]";
    const m = x.shape[0];
    const n = w.shape[0];
    const k = x.shape[1];
    if (m < 1 or n < 1) return "M and N must be at least 1";
    if (k < 64 or @rem(k, 64) != 0 or k > max_k) return "K must be a multiple of 64 from 64 to 65536";
    if (x.dtype != .int8 or w.dtype != .int8) return "x and w must be int8";
    if (out != .bfloat16 and out != .float16 and out != .float32) return "the output must be bf16, f16 or f32";
    if (cfg.mode != 2 and cfg.mode != 3) return "a fold config's mode must be 2 (layout C) or 3 (layout S)";
    if (cfg.fold != 1) return "the fold must be 1 (B or B/R)";
    if (cfg.fb != 32 and cfg.fb != 64 and cfg.fb != 128 and cfg.fb != 256) return "the K-block must be 32, 64, 128 or 256";
    if (cfg.split < 1 or cfg.split > 16) return "the split must be 1 to 16";
    if (@rem(k, cfg.split) != 0 or @rem(@divTrunc(k, cfg.split), cfg.fb) != 0) return "K / split must be a multiple of the K-block";
    if (cfg.mode == 3) {
        if (cfg.bm != 64 or cfg.bn != 128 or cfg.nsg != 8 or cfg.split != 1 or cfg.two) return "layout S is one 64 x 128 tile of 8 SIMD groups, no split";
        if (@rem(n, 64) != 0) return "layout S needs N a multiple of 64";
        if (ceilDiv(m, 64) > std.math.maxInt(i32) or ceilDiv(n, 128) * 256 > std.math.maxInt(i32)) return "the grid is too large";
    } else {
        if (cfg.bm < 16 or cfg.bn < 16 or cfg.nsg < 1 or cfg.swz < 0 or cfg.swz > 8 or cfg.split < 1 or cfg.split > 16) return "the config is out of range";
        if (@rem(cfg.bm * cfg.bn, 32 * cfg.nsg) != 0) return "the tile must split evenly over the threads";
        const cap = @divTrunc(cfg.bm * cfg.bn, 32 * cfg.nsg);
        if (cap > 64) return "too many sums a thread for the fold (64 at most)";
        if (blockThreadgroups(cfg, m, n, no_dead_tg) * cfg.split * cfg.nsg * 32 > std.math.maxInt(i32)) return "the grid is too large";
        if (@as(i64, m) * cfg.split > std.math.maxInt(i32)) return "M x split is too large";
        if (cfg.split > 1 and @as(i64, m) * n > std.math.maxInt(i32) - 256) return "M x N is too large for split-K";
    }
    const nb = @divExact(k, cfg.fb);
    if (xs.dtype != .float32 or ws.dtype != .float32) return "B's scales must be f32";
    if (xs.shape.len != 2 or xs.shape[0] != nb or xs.shape[1] != m) return "B's xs must be [K / fb, M]";
    if (cfg.wrow) {
        if (ws.shape.len != 1 or ws.shape[0] != n) return "B/R's ws must be [N]";
    } else if (ws.shape.len != 2 or ws.shape[0] != nb or ws.shape[1] != n) return "B's ws must be [K / fb, N]";
    return null;
}

/// Verbatim `FinalDn` guard from `src/root.zig:gemmI8BlockCore`.
pub fn refusalFinalDn(
    cfg: BlockConfig,
    x: ArrayDesc,
    w: ArrayDesc,
    xs: ArrayDesc,
    ws: ArrayDesc,
    dn_acc: ArrayDesc,
    dn_keys: ArrayDesc,
    dn_vals: ArrayDesc,
    dn_bloom: ArrayDesc,
    dn_stat: ArrayDesc,
    dn_gate: ArrayDesc,
    out: DType,
    no_dead_tg: bool,
) ?[]const u8 {
    if (refusalBlock(cfg, x, w, xs, ws, out, no_dead_tg)) |why| return why;
    const m = x.shape[0];
    const n = w.shape[0];
    const k = x.shape[1];
    if (cfg.mode != 2 or cfg.split != 1 or cfg.wrow or cfg.fb != 256 or out != .bfloat16 or k != 512 or n != 2048 or m > 1048576) {
        return "FinalDn requires mode 2, split 1, B256F, bf16, K=512, N=2048, M<=1048576";
    }
    const descs = [_]ArrayDesc{ dn_acc, dn_keys, dn_vals, dn_bloom, dn_stat, dn_gate };
    const dts = [_]DType{ .int32, .uint32, .int32, .uint32, .uint32, .bfloat16 };
    const counts = [_]i32{ m, 524288, 524288, 4096, 1, m };
    for (descs, dts, counts, 0..) |d, dt, count, i| {
        if (d.dtype != dt) return "FinalDn aux dtype mismatch";
        if (i == 0) {
            if (d.shape.len != 2 or d.shape[0] != count or d.shape[1] != n) return "FinalDn dn_acc shape mismatch";
        } else if (d.shape.len != 1 or d.shape[0] != count) return "FinalDn aux shape mismatch";
    }
    return null;
}

pub fn selectNarrowBm(m: i32) i32 {
    if (m <= 16) return 16;
    if (m <= 32) return 32;
    return 64;
}

/// Verbatim from `src/w8a8/hint8_gemv.zig:refusalGemmI8NarrowWithOpts`.
pub fn refusalGemmI8NarrowWithOpts(
    xq: ArrayDesc,
    xs: ArrayDesc,
    wq: ArrayDesc,
    ws: ArrayDesc,
    out: DType,
    bn: i32,
    nsg: i32,
) ?[]const u8 {
    if (bn != 32 and bn != 64 and bn != 128) return "BN must be 32, 64, or 128";
    if (nsg != 2 and nsg != 4) return "NSG must be 2 or 4";
    if (xq.shape.len != 2 or wq.shape.len != 2 or xq.shape[1] != wq.shape[1]) return "xq and wq must be [M, K] and [N, K]";
    const m = xq.shape[0];
    const n = wq.shape[0];
    const k = xq.shape[1];
    if (m < 1 or m > 64) return "M must be 1 to 64";
    const bm = selectNarrowBm(m);
    if (bn == 128 and nsg > 2 and bm == 16) return "BN=128 requires NSG == 2";
    if (bm == 16) {
        if (n < bn or @rem(n, bn) != 0) return "N must be a positive multiple of BN";
    } else {
        if (n < bn or (@rem(n, bn) != 0 and (bn != 128 or @rem(n, 64) != 0))) {
            return "N must be a positive multiple of BN (or 64 when BN=128 and M>16)";
        }
    }
    if (k < 256 or @rem(k, 256) != 0 or k > max_k) return "K must be a multiple of 256 from 256 to 65536";
    if (xq.dtype != .int8 or wq.dtype != .int8) return "xq and wq must be int8";
    if (xs.dtype != .float32 or ws.dtype != .float32) return "xs and ws must be f32";
    if (xs.shape.len != ws.shape.len) return "xs and ws must both be 1D (RF) or 2D (B256F)";
    if (xs.shape.len == 1) {
        if (xs.shape[0] != m or ws.shape[0] != n) return "RF scales must be xs [M] and ws [N]";
    } else if (xs.shape.len == 2) {
        const nb = @divExact(k, 256);
        if (xs.shape[0] != m or xs.shape[1] != nb or ws.shape[0] != n or ws.shape[1] != nb) return "B256F scales must be xs [M, K/256] and ws [N, K/256]";
    } else {
        return "xs and ws must be [M]/[N] or [M, K/256]/[N, K/256]";
    }
    if (out != .bfloat16 and out != .float16 and out != .float32) return "the output must be bf16, f16 or f32";
    const eff_nsg: i32 = if (bm == 64 and bn == 128) 4 else nsg;
    const tm: i64 = @divTrunc(m + bm - 1, bm);
    const tn: i64 = if (bm == 16) @divExact(n, bn) else @divTrunc(@as(i64, n) + bn - 1, bn);
    if (tm * tn * @as(i64, eff_nsg) * 32 > std.math.maxInt(i32)) return "the grid is too large";
    return null;
}

/// Verbatim from `src/w8a8/hint8_gemv.zig:refusalGemmI8NarrowMulti3WithOpts`.
pub fn refusalGemmI8NarrowMulti3WithOpts(
    xq0: ArrayDesc,
    xs0: ArrayDesc,
    xq1: ArrayDesc,
    xs1: ArrayDesc,
    xq2: ArrayDesc,
    xs2: ArrayDesc,
    wq: ArrayDesc,
    ws: ArrayDesc,
    n0: i32,
    n01: i32,
    out: DType,
    bn: i32,
    nsg: i32,
) ?[]const u8 {
    if (refusalGemmI8NarrowWithOpts(xq0, xs0, wq, ws, out, bn, nsg)) |why| return why;
    for ([_]ArrayDesc{ xq1, xq2 }) |xq_i| {
        if (xq_i.dtype != .int8) return "xq1/xq2 must be int8";
        if (!std.mem.eql(i32, xq0.shape, xq_i.shape)) return "xq0/xq1/xq2 must have identical shape";
    }
    for ([_]ArrayDesc{ xs1, xs2 }) |xs_i| {
        if (xs_i.dtype != .float32) return "xs1/xs2 must be f32";
        if (!std.mem.eql(i32, xs0.shape, xs_i.shape)) return "xs0/xs1/xs2 must have identical shape";
    }
    const n = wq.shape[0];
    if (n0 <= 0 or n01 <= n0 or n01 >= n) return "multi3 split points must satisfy 0 < n0 < n01 < N";
    if (@rem(n0, bn) != 0 or @rem(n01, bn) != 0) return "multi3 split points n0 and n01 must be multiples of BN";
    return null;
}

/// Verbatim from `src/w8a8/hint8_decode.zig:refusalGemmI8NarrowB256FImpl`.
pub fn refusalGemmI8NarrowB256F(
    xq: ArrayDesc,
    xs: ArrayDesc,
    wq: ArrayDesc,
    ws: ArrayDesc,
    out: DType,
    bn: i32,
    nsg: i32,
    xs_blk_major: bool,
) ?[]const u8 {
    if (bn != 32 and bn != 64) return "BN must be 32 or 64";
    if (nsg != 2 and nsg != 4) return "NSG must be 2 or 4";
    if (xq.shape.len != 2 or wq.shape.len != 2 or xq.shape[1] != wq.shape[1]) return "xq and wq must be [M, K] and [N, K]";
    const m = xq.shape[0];
    const n = wq.shape[0];
    const k = xq.shape[1];
    if (m < 1 or m > 32) return "M must be 1 to 32";
    if (n < bn or @rem(n, bn) != 0) return "N must be a positive multiple of BN";
    if (k < 256 or @rem(k, 256) != 0 or k > max_k) return "K must be a multiple of 256 from 256 to 65536";
    if (xq.dtype != .int8 or wq.dtype != .int8) return "xq and wq must be int8";
    if (xs.dtype != .float32 or ws.dtype != .float32) return "xs and ws must be f32";
    const nb = @divExact(k, 256);
    if (xs_blk_major) {
        if (xs.shape.len != 2 or xs.shape[0] != nb or xs.shape[1] != m) return "xs must be [K/256, M]";
    } else {
        if (xs.shape.len != 2 or xs.shape[0] != m or xs.shape[1] != nb) return "xs must be [M, K/256]";
    }
    if (ws.shape.len != 2 or ws.shape[0] != nb or ws.shape[1] != n) return "ws must be [K/256, N]";
    if (out != .bfloat16 and out != .float16 and out != .float32) return "the output must be bf16, f16 or f32";
    const tm: i64 = @divTrunc(m + 15, 16);
    const tn: i64 = @divExact(n, bn);
    if (tm * tn * @as(i64, nsg) * 32 > std.math.maxInt(i32)) return "the grid is too large";
    return null;
}

/// Verbatim from `src/w8a8/hint8_decode.zig:refusalGemmI8NarrowFused`.
pub fn refusalGemmI8NarrowFused(
    x: ArrayDesc,
    wq: ArrayDesc,
    ws: ArrayDesc,
    out: DType,
) ?[]const u8 {
    if (x.shape.len != 2 or wq.shape.len != 2 or x.shape[1] != wq.shape[1]) return "x and wq must be [M, K] and [N, K]";
    const m = x.shape[0];
    const n = wq.shape[0];
    const k = x.shape[1];
    if (m < 1 or m > 16) return "M must be 1 to 16";
    if (n < 64 or @rem(n, 64) != 0) return "N must be a positive multiple of 64";
    if (k < 256 or @rem(k, 256) != 0 or k > max_k) return "K must be a multiple of 256 from 256 to 65536";
    if (x.dtype != .bfloat16 and x.dtype != .float16 and x.dtype != .float32) return "x must be bf16, f16 or f32";
    if (wq.dtype != .int8) return "wq must be int8";
    if (ws.dtype != .float32) return "ws must be f32";
    if (ws.shape.len != 1 or ws.shape[0] != n) return "ws must be [N]";
    if (out != .bfloat16 and out != .float16 and out != .float32) return "the output must be bf16, f16 or f32";
    const tn: i64 = @divExact(n, 64);
    if (tn * 4 * 32 > std.math.maxInt(i32)) return "the grid is too large";
    return null;
}
