// SPDX-License-Identifier: Apache-2.0
//! Pure-Zig v1 refusal specification for `src/w8a8/bf16_moe.zig`.
//!
//! Zero `sdk`/`mlx` dependencies so BOTH `src/w8a8/bf16_moe.zig` AND the host
//! v1-vs-v2 refusal-parity grid test (`tests/bf16_moe_decode_refusal_test.zig`)
//! call the exact same refusal functions without requiring `libmlx`.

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

/// Exact v1 Stage-1 refusal (`src/w8a8/bf16_moe.zig:moeGemvBf16Stage1Swiglu`).
pub fn refusalS1(
    x: ArrayDesc,
    w: ArrayDesc,
    inds: ArrayDesc,
    total_pairs: i32,
    inter: i32,
    k: i32,
    topk: i32,
) ?[]const u8 {
    if (total_pairs < 1 or inter < 1 or k < 256 or @rem(k, 256) != 0 or topk < 1) return "bad S1 dims";
    if (x.dtype != .bfloat16 or w.dtype != .bfloat16) return "x and w must be bf16";
    if (inds.dtype != .uint32 and inds.dtype != .int32) return "inds must be u32 or i32";
    return null;
}

/// Exact v1 Stage-2 refusal (`src/w8a8/bf16_moe.zig:launchBf16Stage2Wsum`).
/// Note: v1 exposes Stage 2 via two separate public entry points (`moeGemvBf16Stage2Wsum`
/// and `moeGemvBf16Stage2WsumShared`), so `(shared_opt != null) != (gate_opt != null)` is
/// an added host guard against half-populated callers.
pub fn refusalS2(
    act: ArrayDesc,
    w_dn: ArrayDesc,
    inds: ArrayDesc,
    scores: ArrayDesc,
    shared_opt: ?ArrayDesc,
    gate_opt: ?ArrayDesc,
    m_rows: i32,
    k_out: i32,
    inter: i32,
    topk: i32,
) ?[]const u8 {
    if (m_rows < 1 or topk < 1 or k_out < 1 or inter < 256 or @rem(inter, 256) != 0) return "bad S2 dims";
    if (act.dtype != .bfloat16 or w_dn.dtype != .bfloat16) return "act and w_dn must be bf16";
    if (inds.dtype != .uint32 and inds.dtype != .int32) return "inds must be u32 or i32";
    if (scores.dtype != .float32 and scores.dtype != .bfloat16 and scores.dtype != .float16) return "scores must be f32/bf16/f16";
    if ((shared_opt != null) != (gate_opt != null)) return "shared and gate must both be present or null";
    if (shared_opt) |sh| {
        const gt = gate_opt.?;
        if (sh.dtype != .bfloat16) return "shared must be bf16";
        if (gt.dtype != .float32 and gt.dtype != .bfloat16 and gt.dtype != .float16) return "gate must be f32/bf16/f16";
    }
    return null;
}
