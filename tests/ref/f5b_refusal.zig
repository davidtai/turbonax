// SPDX-License-Identifier: Apache-2.0
//! Pure-Zig v1 Refusal Specification for Package E F5b (`nax_int8` Q2-G64 LM Head: STEP 15 & STEP 17).
//!
//! Zero `sdk` / `mlx` dependencies so BOTH v1 (`src/w8a8/hint8_decode.zig`) AND the
//! host contract refusal parity test (`tests/f5b_lmhead_refusal_test.zig`) run the exact
//! same refusal logic without requiring `libmlx`.

const f5a = @import("f5a_refusal.zig");

pub const DType = f5a.DType;
pub const ArrayDesc = f5a.ArrayDesc;
pub const q2_max_m: i32 = 1024;

pub const MaskDesc = struct {
    shape: []const i32,
    is_bool: bool,
};

fn isFloatOutDt(dt: DType) bool {
    return dt == .bfloat16 or dt == .float16 or dt == .float32;
}

/// Exact v1 STEP 15 `q2Pass1ScanImpl` refusal (`src/w8a8/hint8_decode.zig:1850`, M in 1..1024).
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
