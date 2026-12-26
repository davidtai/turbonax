// SPDX-License-Identifier: Apache-2.0
//! Pure-Zig v1 Refusal Specification for Package E F5b (`nax_int8` LM Head: S6, S7, S9, S10, S12, S13, S15, S16, S17).
//!
//! Zero `sdk` / `mlx` dependencies so BOTH v1 (`src/w8a8/hint8_decode.zig`) AND the
//! host contract refusal parity test (`tests/f5b_lmhead_refusal_test.zig`) run the exact
//! same refusal logic without requiring `libmlx`.

const std = @import("std");
const f5a = @import("f5a_refusal.zig");

pub const DType = f5a.DType;
pub const ArrayDesc = f5a.ArrayDesc;
pub const max_m: i32 = f5a.max_m; // 16
pub const q2_max_m: i32 = 1024;

pub const MaskDesc = struct {
    shape: []const i32,
    is_bool: bool,
};

fn isFloatOutDt(dt: DType) bool {
    return dt == .bfloat16 or dt == .float16 or dt == .float32;
}

/// Exact v1 STEP 6/7 `gemvHint8BlockArgmax` refusal (`src/w8a8/hint8_decode.zig:refusalArgmax`).
pub fn refusalArgmax(x: ArrayDesc, wq: ArrayDesc, ws: ArrayDesc, out: DType, vocab: i32, shards: i32) ?[]const u8 {
    if (f5a.refusalHint8Gemv(x, wq, ws, out)) |why| return why;
    if (vocab < 1 or vocab > wq.shape[0]) return "vocab must be 1..N";
    if (shards < 1 or shards > 4096) return "shards must be 1..4096";
    return null;
}

/// Exact v1 STEP 9 `quantizeHint8ToQ4G64` refusal (`src/w8a8/hint8_decode.zig:1395`).
pub fn refusalHint8ToQ4G64(wq: ArrayDesc, ws: ArrayDesc) ?[]const u8 {
    if (wq.shape.len != 2 or ws.shape.len != 2) return "wq and ws must be 2D";
    if (wq.dtype != .int8 or ws.dtype != .float32) return "wq must be int8 and ws float32";
    const n = wq.shape[0];
    const k = wq.shape[1];
    if (n < 1 or k < 256 or @rem(k, 256) != 0) return "N>=1 and K>=256 multiple of 256";
    if (ws.shape[0] != @divExact(k, 256) or ws.shape[1] != n) return "ws shape must be [K/256, N]";
    return null;
}

/// Exact v1 STEP 10 `gemvQ4G64BlockArgmax` refusal (`src/w8a8/hint8_decode.zig:1438`).
pub fn refusalQ4G64BlockArgmax(
    x: ArrayDesc,
    wq_q4: ArrayDesc,
    ws_q4: ArrayDesc,
    vocab: i32,
    shards: i32,
    mask_opt: ?MaskDesc,
) ?[]const u8 {
    if (x.shape.len != 2 or wq_q4.shape.len != 2 or ws_q4.shape.len != 2) return "x, wq_q4, ws_q4 must be 2D";
    const m = x.shape[0];
    const k = x.shape[1];
    if (m < 1 or m > max_m or k < 256 or @rem(k, 256) != 0) return "M in 1..16 and K>=256 multiple of 256";
    if (wq_q4.shape[1] != @divExact(k, 2) or ws_q4.shape[0] != wq_q4.shape[0] or ws_q4.shape[1] != @divExact(k, 64)) return "wq_q4/ws_q4 shape mismatch";
    if (vocab < 1 or vocab > wq_q4.shape[0] or shards < 1) return "vocab in 1..N and shards>=1";
    if (wq_q4.dtype != .uint8 or ws_q4.dtype != .float16) return "wq_q4 uint8 and ws_q4 float16 required";
    if (mask_opt) |mk| {
        if (!mk.is_bool or mk.shape.len != 1 or mk.shape[0] < vocab) return "mask must be 1D bool with len >= vocab";
    }
    return null;
}

/// Exact v1 STEP 12/13 `gemvQ4G64TopK` refusal (`src/w8a8/hint8_decode.zig:1533`).
pub fn refusalQ4G64TopK(
    x: ArrayDesc,
    w_q4: ArrayDesc,
    s_q4: ArrayDesc,
    out_dt: DType,
    vocab: i32,
    top_k: i32,
    mask_opt: ?MaskDesc,
) ?[]const u8 {
    if (x.shape.len != 2 or w_q4.shape.len != 2 or s_q4.shape.len != 2) return "x, w_q4, s_q4 must be 2D";
    const m = x.shape[0];
    const k = x.shape[1];
    if (m < 1 or m > max_m or k < 256 or @rem(k, 256) != 0) return "M in 1..16 and K>=256 multiple of 256";
    if (w_q4.shape[1] != @divExact(k, 2) or s_q4.shape[0] != w_q4.shape[0] or s_q4.shape[1] != @divExact(k, 64)) return "w_q4/s_q4 shape mismatch";
    if (vocab < 1 or vocab > w_q4.shape[0] or top_k < 1 or top_k > 8 or top_k > vocab) return "vocab in 1..N and top_k in 1..min(8, vocab)";
    if (w_q4.dtype != .uint8 or s_q4.dtype != .float16) return "w_q4 uint8 and s_q4 float16 required";
    if (!isFloatOutDt(out_dt)) return "out_dt must be bf16/f16/f32";
    if (mask_opt) |mk| {
        if (!mk.is_bool or mk.shape.len != 1 or mk.shape[0] < vocab) return "mask must be 1D bool with len >= vocab";
    }
    return null;
}

/// Exact v1 STEP 15 `q2Pass1ScanImpl` refusal (`src/w8a8/hint8_decode.zig:1850`, M in 1..1024!).
pub fn refusalQ2Pass1(
    x: ArrayDesc,
    q2_w: ArrayDesc,
    q2_s: ArrayDesc,
    q2_b: ArrayDesc,
    out_dt: DType,
    vocab: i32,
    top_k_p1_in: ?i32,
    stage_x: u8,
    sum64_tg: bool,
    mask_opt: ?MaskDesc,
) ?[]const u8 {
    if (x.shape.len != 2 or q2_w.shape.len != 2 or q2_s.shape.len != 2 or q2_b.shape.len != 2) return "x, q2_w, q2_s, q2_b must be 2D";
    const m = x.shape[0];
    const k = x.shape[1];
    if (m < 1 or m > q2_max_m or k < 256 or @rem(k, 256) != 0) return "M in 1..1024 and K>=256 multiple of 256";
    if (stage_x > 2 or (stage_x == 1 and (m > 7 or k > 2048)) or (stage_x == 2 and (m > 8 or k > 2048))) return "stage_x out of bounds";
    if (sum64_tg and k > 2048) return "sum64_tg requires K <= 2048";
    if (q2_w.shape[1] != @divExact(k, 4) or q2_s.shape[0] != q2_w.shape[0] or q2_s.shape[1] != @divExact(k, 64) or q2_b.shape[0] != q2_w.shape[0] or q2_b.shape[1] != @divExact(k, 64)) return "q2_w/q2_s/q2_b shape mismatch";
    if (vocab < 1 or vocab > q2_w.shape[0]) return "vocab must be 1..N";
    if (top_k_p1_in) |tk| {
        if (tk < 1 or tk > 32) return "top_k_p1 must be 1..32";
    }
    if (q2_w.dtype != .uint8 or q2_s.dtype != .float16 or q2_b.dtype != .float16) return "q2_w u8 and q2_s/q2_b f16 required";
    if (!isFloatOutDt(out_dt)) return "out_dt must be bf16/f16/f32";
    if (mask_opt) |mk| {
        if (!mk.is_bool or mk.shape.len != 1 or mk.shape[0] < vocab) return "mask must be 1D bool with len >= vocab";
    }
    return null;
}

/// Exact v1 STEP 17 `q2Top32RerankPass2WithOpts` refusal (`src/w8a8/hint8_decode.zig:2094`).
pub fn refusalQ2Top32RerankPass2(
    x_rot: ArrayDesc,
    h8_q: ArrayDesc,
    h8_s: ArrayDesc,
    vocab: i32,
    top_k_p1: i32,
    top_k: i32,
    need_lse: bool,
    return_topk: bool,
) ?[]const u8 {
    if (x_rot.shape.len != 2 or h8_q.shape.len != 2) return "x_rot and h8_q must be 2D";
    const k = x_rot.shape[1];
    if (vocab < 1 or h8_q.shape[1] != k or h8_q.shape[0] < vocab) return "vocab/h8_q shape mismatch";
    if (top_k_p1 < 1 or top_k_p1 > 32) return "top_k_p1 must be 1..32";
    const eff_return_topk = need_lse or return_topk;
    if (eff_return_topk and (top_k < 1 or top_k > 32 or top_k > vocab)) return "top_k must be 1..min(32, vocab)";
    if (h8_q.dtype != .int8 or h8_s.dtype != .float32) return "h8_q int8 and h8_s float32 required";
    if (k < 256 or @rem(k, 256) != 0) return "K must be >=256 multiple of 256";
    const is_row = (h8_s.shape.len == 1 and h8_s.shape[0] == h8_q.shape[0]);
    if (!is_row and (h8_s.shape.len != 2 or h8_s.shape[0] != @divExact(k, 256) or h8_s.shape[1] != h8_q.shape[0])) return "h8_s shape mismatch";
    return null;
}
