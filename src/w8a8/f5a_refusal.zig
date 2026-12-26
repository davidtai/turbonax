// SPDX-License-Identifier: Apache-2.0
//! Pure-Zig v1 Refusal Specification for Package E F5a (`nax_int8` GEMV & MoE).
//!
//! Zero `sdk` / `mlx` dependencies so BOTH v1 wrappers (`src/w8a8/{hint8_moe,hint8_gemv,hint8_decode}.zig`)
//! AND host contract parity tests (`tests/f5a_gemv_moe_refusal_test.zig`) execute the exact same
//! refusal logic over shape/dtype metadata without requiring `libmlx`.

const std = @import("std");
const bf64 = @import("w8a8_block_f64");

pub const max_k: i32 = 65536;
pub const max_m: i32 = 16;

pub const DType = enum {
    bfloat16,
    float16,
    float32,
    int8,
    uint8,
    int32,
    uint32,
    other,
};

pub const ArrayDesc = struct {
    shape: []const i32,
    dtype: DType,
};

fn isFloatDt(dt: DType) bool {
    return dt == .bfloat16 or dt == .float16 or dt == .float32;
}

/// Exact v1 HINT8 MoE cooperative GEMM refusal (`src/w8a8/hint8_moe.zig:coopGemmB256`).
pub fn refusalMoeCoopB256(total_pairs: i32, max_tiles: i32, n: i32, k: i32, fg: i32, out_dt: DType) ?[]const u8 {
    if (fg != 128 and fg != 256) return "fg must be 128 or 256";
    if (total_pairs < 1 or max_tiles < 1 or n < 128 or @rem(n, 128) != 0) return "bad coop dims";
    if (k < fg or @rem(k, fg) != 0) return "K must be multiple of fg";
    if (!isFloatDt(out_dt)) return "out_dt must be float";
    return null;
}

/// Exact v1 HINT8 MoE gather-GEMV refusal (`src/w8a8/hint8_moe.zig:moeGemvB256`).
pub fn refusalMoeGemvB256(total_pairs: i32, n: i32, k: i32, topk: i32, is_stage1: bool, out_dt: DType) ?[]const u8 {
    if (total_pairs < 1 or n < 1 or k < 512 or @rem(k, 512) != 0) return "bad moe gemv dims";
    if (is_stage1 and topk < 1) return "stage1 requires topk >= 1";
    if (!isFloatDt(out_dt)) return "out_dt must be float";
    return null;
}

fn refusalHint8GemvCommon(xs: []const i32, wq: ArrayDesc, ws: ArrayDesc, out: DType) ?[]const u8 {
    if (xs.len != 2 or wq.shape.len != 2 or xs[1] != wq.shape[1]) return "x and wq must be [M, K] and [N, K]";
    const m = xs[0];
    const n = wq.shape[0];
    const k = xs[1];
    if (m < 1 or m > max_m) return "M must be 1 to 16";
    if (n < 1) return "N must be at least 1";
    if (k < 64 or @rem(k, 64) != 0 or k > max_k) return "K must be a multiple of 64 from 64 to 65536";
    const f = bf64.Format.hint8(@intCast(k)) orelse return "K has no HINT8 format";
    if (f.h != 64 and f.h != 128 and f.h != 256) return "HINT8 block size must be 64, 128 or 256";
    if (wq.dtype != .int8) return "wq must be int8";
    if (ws.dtype != .float32) return "ws must be f32";
    const is_row_ws = (ws.shape.len == 1 and ws.shape[0] == n);
    if (!is_row_ws) {
        switch (f.scale) {
            .row => return "ws must be [N] when K <= 256",
            .block => {
                const nb = @divExact(k, @as(i32, @intCast(f.b)));
                if (ws.shape.len != 2 or ws.shape[0] != nb or ws.shape[1] != n) return "ws must be [N] or [K / B, N]";
            },
        }
    }
    if (!isFloatDt(out)) return "the output must be bf16, f16 or f32";
    if (@divTrunc(@as(i64, n) + 7, 8) * 128 > std.math.maxInt(i32)) return "the grid is too large";
    return null;
}

pub fn refusalRotateX(x: ArrayDesc) ?[]const u8 {
    if (x.shape.len != 2) return "x must be [M, K]";
    const m = x.shape[0];
    const k = x.shape[1];
    if (m < 1 or m > max_m) return "M must be 1 to 16";
    if (k < 64 or @rem(k, 64) != 0 or k > max_k) return "K must be a multiple of 64 from 64 to 65536";
    const f = bf64.Format.hint8(@intCast(k)) orelse return "K has no HINT8 format";
    if (f.h != 64 and f.h != 128 and f.h != 256) return "HINT8 block size must be 64, 128 or 256";
    if (x.dtype != .bfloat16 and x.dtype != .float32) return "x must be bf16 or f32";
    return null;
}

pub fn refusalHint8Gemv(x: ArrayDesc, wq: ArrayDesc, ws: ArrayDesc, out: DType) ?[]const u8 {
    if (refusalRotateX(x)) |why| {
        if (x.shape.len != 2 or wq.shape.len != 2 or x.shape[1] != wq.shape[1]) return "x and wq must be [M, K] and [N, K]";
        return why;
    }
    return refusalHint8GemvCommon(x.shape, wq, ws, out);
}

pub fn refusalGemvPreRotated(x_rot: ArrayDesc, wq: ArrayDesc, ws: ArrayDesc, out: DType) ?[]const u8 {
    if (x_rot.dtype != .bfloat16 and x_rot.dtype != .float32) return "x_rot must be bf16 or f32";
    return refusalHint8GemvCommon(x_rot.shape, wq, ws, out);
}

pub fn refusalGemvPreRotatedNsg(x_rot: ArrayDesc, wq: ArrayDesc, ws: ArrayDesc, out: DType, nsg: i32) ?[]const u8 {
    if (nsg != 2 and nsg != 4) return "NSG must be 2 or 4";
    return refusalGemvPreRotated(x_rot, wq, ws, out);
}

pub fn refusalGemvPreRotatedMulti3(
    x0: ArrayDesc,
    x1: ArrayDesc,
    x2: ArrayDesc,
    wq: ArrayDesc,
    ws: ArrayDesc,
    n0: i32,
    n01: i32,
    out: DType,
) ?[]const u8 {
    if (refusalGemvPreRotated(x0, wq, ws, out)) |why| return why;
    if (x1.shape.len != 2 or x2.shape.len != 2 or !std.mem.eql(i32, x0.shape, x1.shape) or !std.mem.eql(i32, x0.shape, x2.shape)) {
        return "x0, x1, x2 shapes must match [M, K]";
    }
    if (x1.dtype != x0.dtype or x2.dtype != x0.dtype) return "x0, x1, x2 dtypes must match";
    const n_tot = wq.shape[0];
    if (n0 < 0 or n01 < n0 or n01 > n_tot) return "invalid N0 / N01 split";
    return null;
}

pub fn refusalGemvPreRotatedMulti3Nsg(
    x0: ArrayDesc,
    x1: ArrayDesc,
    x2: ArrayDesc,
    wq: ArrayDesc,
    ws: ArrayDesc,
    n0: i32,
    n01: i32,
    out: DType,
    nsg: i32,
) ?[]const u8 {
    if (nsg != 2 and nsg != 4) return "NSG must be 2 or 4";
    return refusalGemvPreRotatedMulti3(x0, x1, x2, wq, ws, n0, n01, out);
}

pub fn refusalGemvI8B256SmallM(xq: ArrayDesc, xs: ArrayDesc, wq: ArrayDesc, ws: ArrayDesc, out: DType) ?[]const u8 {
    if (xq.shape.len != 2 or wq.shape.len != 2 or xq.shape[1] != wq.shape[1]) return "xq and wq must be [M, K] and [N, K]";
    const m = xq.shape[0];
    const n = wq.shape[0];
    const k = xq.shape[1];
    if (m < 1 or m > max_m) return "M must be 1 to 16";
    if (n < 1) return "N must be at least 1";
    if (k < 256 or @rem(k, 256) != 0 or k > max_k) return "K must be a multiple of 256 from 256 to 65536";
    if (xq.dtype != .int8 or wq.dtype != .int8) return "xq and wq must be int8";
    if (xs.dtype != .float32 or ws.dtype != .float32) return "xs and ws must be f32";
    const nb = @divExact(k, 256);
    if (xs.shape.len != 2 or xs.shape[0] != m or xs.shape[1] != nb) return "xs must be [M, K/256]";
    if (ws.shape.len != 2 or ws.shape[0] != nb or ws.shape[1] != n) return "ws must be [K/256, N]";
    if (!isFloatDt(out)) return "the output must be bf16, f16 or f32";
    return null;
}

pub fn refusalGemvI8B256SmallMNsg(xq: ArrayDesc, xs: ArrayDesc, wq: ArrayDesc, ws: ArrayDesc, out: DType, nsg: i32) ?[]const u8 {
    if (nsg != 2 and nsg != 4) return "NSG must be 2 or 4";
    return refusalGemvI8B256SmallM(xq, xs, wq, ws, out);
}

pub fn refusalSwigluRotS11(x_gu: ArrayDesc, wq: ArrayDesc, ws: ArrayDesc, out: DType) ?[]const u8 {
    if (x_gu.shape.len != 2 or wq.shape.len != 2 or ws.shape.len != 2) return "inputs must be 2D";
    const m = x_gu.shape[0];
    const k_gu = x_gu.shape[1];
    const n = wq.shape[0];
    const k = wq.shape[1];
    if (m < 1 or m > 4 or n < 1 or k != 512 or k_gu != 1024) return "bad STEP 11 dims";
    if (ws.shape[0] != 2 or ws.shape[1] != n) return "ws must be [2, N]";
    if (!isFloatDt(x_gu.dtype) or wq.dtype != .int8 or ws.dtype != .float32) return "bad STEP 11 dtypes";
    if (!isFloatDt(out)) return "out must be float";
    return null;
}

pub fn refusalQ4G64PreRotated(x_rot: ArrayDesc, w: ArrayDesc, scales: ArrayDesc, biases: ArrayDesc, out_dt: DType) ?[]const u8 {
    if (x_rot.shape.len != 2 or w.shape.len != 2 or scales.shape.len != 2 or biases.shape.len != 2) return "x_rot, w, scales, biases must be 2D";
    const m = x_rot.shape[0];
    const k = x_rot.shape[1];
    const n = w.shape[0];
    if (m < 1 or m > max_m) return "M must be 1 to 16";
    if (n < 1) return "N must be at least 1";
    if (k < 256 or @rem(k, 256) != 0 or k > max_k) return "K must be a multiple of 256 from 256 to 65536";
    if (w.shape[1] != @divExact(k, 8)) return "w must be [N, K/8]";
    const ng64 = @divExact(k, 64);
    if (scales.shape[0] != n or scales.shape[1] != ng64 or biases.shape[0] != n or biases.shape[1] != ng64) {
        return "scales and biases must be [N, K/64]";
    }
    if (!isFloatDt(x_rot.dtype)) return "x_rot must be bf16, f16, or f32";
    if (w.dtype != .uint32) return "w must be uint32";
    if (!isFloatDt(scales.dtype) or !isFloatDt(biases.dtype)) {
        return "scales and biases must be bf16, f16, or f32";
    }
    if (!isFloatDt(out_dt)) return "out_dt must be bf16, f16, or f32";
    if (@divTrunc(@as(i64, n) + 15, 16) * 128 > std.math.maxInt(i32)) return "grid is too large";
    return null;
}
