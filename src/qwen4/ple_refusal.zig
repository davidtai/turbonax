// SPDX-License-Identifier: Apache-2.0
//! Pure-Zig v1 refusal rules for `src/qwen4/ple.zig` (zero `sdk`/`mlx` dependencies).
//! Called directly by the v1 launch functions in `src/qwen4/ple.zig` and tested against
//! v2 `op_contract.validate()` via `groups/common/refusal_grid.zig` in `tests/ple_ext_refusal_test.zig`.

const std = @import("std");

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

/// Exact v1 Mode 1 GateNorm refusal (`src/qwen4/ple.zig:launchGateNorm`).
pub fn refusalGateNorm(m_rows: i32, hc: i32, hidden: i32) ?[]const u8 {
    if (m_rows < 1 or hc < 1 or hc > 8 or hidden < 256 or hidden > 4096 or @rem(hidden, 256) != 0) {
        return "bad PLE GateNorm dims";
    }
    return null;
}

/// Exact v1 Mode 3 V2 GateNorm refusal (`src/qwen4/ple.zig:pleGateNormJoinedV2`).
pub fn refusalGateNormV2(m_rows: i32, hc: i32, hidden: i32, has_prev_out: bool, has_prev_inj: bool) ?[]const u8 {
    if (refusalGateNorm(m_rows, hc, hidden)) |why| return why;
    if (has_prev_out != has_prev_inj) return "prev_out and prev_inj must both be present or null";
    return null;
}

/// Exact v1 Mode 2 OutOnly / ForkTree refusal (`src/qwen4/ple.zig:pleDilatedConvAddOutOnlyImpl`).
/// Note: adds a checked i64 overflow guard on `(k_size - 1) * dilation` before i32 cast.
pub fn refusalDilatedConvOutOnly(
    batch: i32,
    seq_len: i32,
    c_tot: i32,
    k_size: i32,
    dilation: i32,
    row_map_opt: ?ArrayDesc,
    lane_modes_opt: ?ArrayDesc,
) ?[]const u8 {
    if (batch < 1 or seq_len < 1 or c_tot < 4 or @rem(c_tot, 4) != 0 or k_size < 1 or k_size > 8 or dilation < 1) {
        return "bad PLE C2 dims";
    }
    const prod = @as(i64, k_size - 1) * @as(i64, dilation);
    if (prod > std.math.maxInt(i32)) return "state_len overflows i32";
    if (lane_modes_opt != null and seq_len > 4) return "FORK_TREE requires seq_len <= 4";
    if (row_map_opt) |rm| {
        if (rm.shape.len != 1 or rm.shape[0] != batch or rm.dtype != .int32) return "row_map must be [batch] i32";
    }
    if (lane_modes_opt) |lm| {
        if (lm.shape.len != 1 or lm.shape[0] != batch or lm.dtype != .int32) return "lane_modes must be [batch] i32";
    }
    return null;
}

/// Exact v1 Mode 4 V2 DilatedConv refusal (`src/qwen4/ple.zig:pleDilatedConvAddV2`).
/// Note: adds a checked i64 overflow guard on `(k_size - 1) * dilation` before i32 cast.
pub fn refusalDilatedConvV2(batch: i32, seq_len: i32, c_tot: i32, k_size: i32, dilation: i32) ?[]const u8 {
    if (batch < 1 or seq_len < 1 or c_tot < 4 or @rem(c_tot, 4) != 0 or k_size < 2 or k_size > 8 or dilation < 1) {
        return "bad PLE C4 dims";
    }
    const state_len = @as(i64, k_size - 1) * @as(i64, dilation);
    if (state_len > std.math.maxInt(i32)) return "state_len overflows i32";
    if (seq_len < state_len) return "seq_len must be >= state_len";
    return null;
}

/// Exact v1 Mode 6 CommitBatch / PathPack refusal (`src/qwen4/ple.zig:pleCommitBatchImpl`).
pub fn refusalCommitBatch(
    prev_conv_opt: ?ArrayDesc,
    gvn_bat: ArrayDesc,
    path_lens: ArrayDesc,
    row_map_opt: ?ArrayDesc,
    state_cap: i32,
    state_len: i32,
    c_tot: i32,
) ?[]const u8 {
    if (state_cap < 1 or state_cap > 256 or state_len < 1 or state_len > 64 or c_tot < 4 or @rem(c_tot, 4) != 0) {
        return "bad PLE C6 dims";
    }
    if (gvn_bat.shape.len != 3 or gvn_bat.shape[0] < 1 or gvn_bat.shape[0] > state_cap or gvn_bat.shape[1] < 1 or gvn_bat.shape[2] != c_tot) {
        return "bad PLE C6 gvn shape";
    }
    if (gvn_bat.dtype != .bfloat16) return "gvn_bat must be bf16";
    const batch = gvn_bat.shape[0];
    if (row_map_opt == null and state_cap != batch) {
        return "without row_map, state_cap must equal batch";
    }
    if (prev_conv_opt) |pc| {
        if (pc.shape.len != 3 or pc.shape[0] != state_cap or pc.shape[1] != state_len or pc.shape[2] != c_tot or pc.dtype != .bfloat16) {
            return "prev_conv must be [state_cap, state_len, c_tot] bf16";
        }
    }
    if (path_lens.shape.len != 1 or path_lens.shape[0] != batch or path_lens.dtype != .int32) {
        return "path_lens must be [batch] i32";
    }
    if (row_map_opt) |rm| {
        if (rm.shape.len != 1 or rm.shape[0] != batch or rm.dtype != .int32) return "row_map must be [batch] i32";
    }
    return null;
}
