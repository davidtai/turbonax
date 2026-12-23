// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `msv_gdn_decode_replay`
//! (`GdnDecodeReplayCore`, graph `gdn_decode_replay_bf16`).
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Whenever any input tensor
//! (`state_in`, `pk`, `pv`, `pg`, `path`, `n_path`, `conv_in`, `conv_rows`) was written earlier
//! in the same compute encoder, the caller MUST issue `enc.memoryBarrierBuffers()` before calling
//! `encodeDecodeReplay`, and again before any downstream kernel reads `state_out` or `conv_out`.
//!
//! ## Device-data preconditions (caller responsibility)
//! Because `path`, `n_path`, and `conv_rows` reside in device memory, the host contract cannot
//! inspect their element values. Callers MUST guarantee:
//!   - `0 <= n_path[0] <= path.shape[0]`
//!   - `0 <= path[i] < pk.shape[0]` for every `0 <= i < n_path[0]`
//!   - `0 <= conv_rows[r] < conv_in.shape[1]` for every `r in 0..3`

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const TG_THREADS: u32 = 128; // (32, 4, 1)
pub const SUPPORTED_HK: u32 = graphs.SUPPORTED_HK;
pub const SUPPORTED_HV: u32 = graphs.SUPPORTED_HV;
pub const SUPPORTED_DK: u32 = graphs.SUPPORTED_DK;
pub const SUPPORTED_DV: u32 = graphs.SUPPORTED_DV;
pub const SUPPORTED_CONV_DIM: u32 = graphs.SUPPORTED_CONV_DIM;
pub const SUPPORTED_CONV_STATE_ROWS: u32 = graphs.SUPPORTED_CONV_STATE_ROWS;
pub const MAX_T_WINDOW: u32 = graphs.SUPPORTED_REPLAY_MAX_T; // 12 (served max T and path.len)

pub const DecodeReplaySpec = struct {
    /// Initial SSM state `[1, HV, DV, DK]`, BF16, row-contiguous.
    state_in: qs.Tensor,
    /// Prework keys `[T, HK, DK]`, F32, row-contiguous.
    pk: qs.Tensor,
    /// Prework values `[T, HV, DV]`, F32, row-contiguous.
    pv: qs.Tensor,
    /// Prework (g, beta) pairs `[T, HV, 2]`, F32, row-contiguous.
    pg: qs.Tensor,
    /// Replay path step indices `[N_PATH]`, I32, row-contiguous.
    /// Caller MUST guarantee `0 <= path[i] < T` for all `0 <= i < n_path[0]`.
    path: qs.Tensor,
    /// Replay path length `[1]`, I32, row-contiguous.
    /// Caller MUST guarantee `0 <= n_path[0] <= N_PATH`.
    n_path: qs.Tensor,
    /// Conv input window `[1, T + 3, C]` (`1 <= T <= MAX_T_WINDOW`), BF16, row-contiguous.
    conv_in: qs.Tensor,
    /// Conv rows to copy `[3]`, I32, row-contiguous.
    /// Caller MUST guarantee `0 <= conv_rows[r] < conv_rows_in` for all `r in 0..3`.
    conv_rows: qs.Tensor,
    /// Output SSM state `[1, HV, DV, DK]`, BF16, row-contiguous, non-aliasing.
    state_out: qs.Tensor,
    /// Output conv state `[1, 3, C]`, BF16, row-contiguous, non-aliasing.
    conv_out: qs.Tensor,
};

pub const DecodeReplayArg = enum(u8) {
    state_in,
    pk,
    pv,
    pg,
    path,
    n_path,
    conv_in,
    conv_rows,
    state_out,
    conv_out,
};

pub const DecodeReplayDims = struct {
    t_window: u32,
    n_path_cap: u32,
    conv_rows_in: u32,
};

fn validateDecodeReplayDims(
    facts: *const op_contract.Facts(DecodeReplayArg),
    _: void,
) op_contract.Error!op_contract.Need(DecodeReplayArg, DecodeReplayDims) {
    const si = facts.get(.state_in) orelse return error.InvalidShape;
    const pk = facts.get(.pk) orelse return error.InvalidShape;
    const pv = facts.get(.pv) orelse return error.InvalidShape;
    const pg = facts.get(.pg) orelse return error.InvalidShape;
    const path = facts.get(.path) orelse return error.InvalidShape;
    const n_path = facts.get(.n_path) orelse return error.InvalidShape;
    const ci = facts.get(.conv_in) orelse return error.InvalidShape;
    const cr = facts.get(.conv_rows) orelse return error.InvalidShape;
    const so = facts.get(.state_out) orelse return error.InvalidShape;
    const co = facts.get(.conv_out) orelse return error.InvalidShape;

    if (si.shape[0] != 1 or si.shape[1] != SUPPORTED_HV or si.shape[2] != SUPPORTED_DV or si.shape[3] != SUPPORTED_DK) return error.InvalidShape;
    if (so.shape[0] != 1 or so.shape[1] != SUPPORTED_HV or so.shape[2] != SUPPORTED_DV or so.shape[3] != SUPPORTED_DK) return error.InvalidShape;

    const t_win = try op_contract.checkedPosDimU32(pk.shape[0]);
    if (t_win > MAX_T_WINDOW) return error.InvalidShape;
    if (pk.shape[1] != SUPPORTED_HK or pk.shape[2] != SUPPORTED_DK) return error.InvalidShape;
    if (pv.shape[0] != pk.shape[0] or pv.shape[1] != SUPPORTED_HV or pv.shape[2] != SUPPORTED_DV) return error.InvalidShape;
    if (pg.shape[0] != pk.shape[0] or pg.shape[1] != SUPPORTED_HV or pg.shape[2] != 2) return error.InvalidShape;

    const path_len = try op_contract.checkedPosDimU32(path.shape[0]);
    if (path_len > MAX_T_WINDOW) return error.InvalidShape;
    if (n_path.shape[0] != 1) return error.InvalidShape;
    const conv_rows_in = try op_contract.checkedPosDimU32(ci.shape[1]);
    if (ci.shape[0] != 1 or conv_rows_in != t_win + SUPPORTED_CONV_STATE_ROWS or ci.shape[2] != SUPPORTED_CONV_DIM) return error.InvalidShape;
    if (cr.shape[0] != SUPPORTED_CONV_STATE_ROWS) return error.InvalidShape;
    if (co.shape[0] != 1 or co.shape[1] != SUPPORTED_CONV_STATE_ROWS or co.shape[2] != SUPPORTED_CONV_DIM) return error.InvalidShape;

    const state_elems: u64 = @as(u64, SUPPORTED_HV) * SUPPORTED_DV * SUPPORTED_DK;
    return .{
        .dims = .{ .t_window = t_win, .n_path_cap = path_len, .conv_rows_in = conv_rows_in },
        .elems = .init(.{
            .state_in = state_elems,
            .pk = try op_contract.checkedMulU64(t_win, @as(u64, SUPPORTED_HK) * SUPPORTED_DK),
            .pv = try op_contract.checkedMulU64(t_win, @as(u64, SUPPORTED_HV) * SUPPORTED_DV),
            .pg = try op_contract.checkedMulU64(t_win, @as(u64, SUPPORTED_HV) * 2),
            .path = path_len,
            .n_path = 1,
            .conv_in = try op_contract.checkedMulU64(conv_rows_in, SUPPORTED_CONV_DIM),
            .conv_rows = SUPPORTED_CONV_STATE_ROWS,
            .state_out = state_elems,
            .conv_out = @as(u64, SUPPORTED_CONV_STATE_ROWS) * SUPPORTED_CONV_DIM,
        }),
    };
}

fn roArg(comptime rank: op_contract.Rank, comptime dt: qs.DType) op_contract.ArgContract(common.Route) {
    return .{
        .role = .buffer_ro,
        .required = true,
        .rank = rank,
        .dtypes = op_contract.DTypeSet.only(dt),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    };
}

fn woArg(comptime rank: op_contract.Rank, comptime dt: qs.DType) op_contract.ArgContract(common.Route) {
    return .{
        .role = .buffer_wo,
        .required = true,
        .rank = rank,
        .dtypes = op_contract.DTypeSet.only(dt),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    };
}

/// Fail-closed contract for `gdn_decode_replay_bf16`.
/// Caller MUST issue `enc.memoryBarrierBuffers()` before calling `encodeDecodeReplay` whenever
/// any input tensor was written earlier in the same compute encoder, and again before downstream reads.
pub const DECODE_REPLAY_CONTRACT: op_contract.OpContract(DecodeReplayArg, common.Route, void, DecodeReplayDims) = .{
    .args = .init(.{
        .state_in = roArg(op_contract.Rank.exact(4), .bfloat16),
        .pk = roArg(op_contract.Rank.exact(3), .float32),
        .pv = roArg(op_contract.Rank.exact(3), .float32),
        .pg = roArg(op_contract.Rank.exact(3), .float32),
        .path = roArg(op_contract.Rank.exact(1), .int32),
        .n_path = roArg(op_contract.Rank.exact(1), .int32),
        .conv_in = roArg(op_contract.Rank.exact(3), .bfloat16),
        .conv_rows = roArg(op_contract.Rank.exact(1), .int32),
        .state_out = woArg(op_contract.Rank.exact(4), .bfloat16),
        .conv_out = woArg(op_contract.Rank.exact(3), .bfloat16),
    }),
    .kernels = .init(.{
        .metal = &.{fusion_gen.gdn_decode_replay_bf16_metal_fn},
    }),
    .dims = validateDecodeReplayDims,
};

/// Encodes `gdn_decode_replay_bf16` on a caller-owned `qs.Encoder`.
/// Caller MUST issue `enc.memoryBarrierBuffers()` before this call whenever any input tensor was
/// produced earlier in the same compute encoder, and again before any downstream kernel reads
/// `state_out` or `conv_out`. Caller MUST also ensure device indices satisfy `0 <= n_path[0] <= path.len`,
/// `0 <= path[i] < T`, and `0 <= conv_rows[r] < conv_in.shape[1]`.
pub fn encodeDecodeReplay(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: DecodeReplaySpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(DecodeReplayArg) = .init(.{
        .state_in = spec.state_in.facts(),
        .pk = spec.pk.facts(),
        .pv = spec.pv.facts(),
        .pg = spec.pg.facts(),
        .path = spec.path.facts(),
        .n_path = spec.n_path.facts(),
        .conv_in = spec.conv_in.facts(),
        .conv_rows = spec.conv_rows.facts(),
        .state_out = spec.state_out.facts(),
        .conv_out = spec.conv_out.facts(),
    });
    const v = try op_contract.validate(&DECODE_REPLAY_CONTRACT, .metal, &facts, {});
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.gdn_decode_replay_bf16_metal_fn,
        .msl_source = fusion_gen.gdn_decode_replay_bf16_metal_msl,
        .math_mode = fusion_gen.gdn_decode_replay_bf16_metal_math_mode,
    };
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = 0,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < TG_THREADS) return error.OccupancyFloorFailed;

    const root = graphs.graph_gdn_decode_replay_bf16.single;
    const grid: [3]u32 = .{ 1, SUPPORTED_DV / 4, SUPPORTED_HV };
    const tg: [3]u32 = .{ SIMD_WIDTH, 4, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.state_in, comptime common.bufSlot(root, "state_in"));
    try enc.setTensorReadOnly(spec.pk, comptime common.bufSlot(root, "pk"));
    try enc.setTensorReadOnly(spec.pv, comptime common.bufSlot(root, "pv"));
    try enc.setTensorReadOnly(spec.pg, comptime common.bufSlot(root, "pg"));
    try enc.setTensorReadOnly(spec.path, comptime common.bufSlot(root, "path"));
    try enc.setTensorReadOnly(spec.n_path, comptime common.bufSlot(root, "n_path"));
    try enc.setTensorReadOnly(spec.conv_in, comptime common.bufSlot(root, "conv_in"));
    try enc.setTensorReadOnly(spec.conv_rows, comptime common.bufSlot(root, "conv_rows"));
    try enc.setTensor(spec.state_out, comptime common.bufSlot(root, "state_out"));
    try enc.setTensor(spec.conv_out, comptime common.bufSlot(root, "conv_out"));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = common.graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

test "gdn/decode_replay: comptime ABI slots and fail-closed contract" {
    const root = graphs.graph_gdn_decode_replay_bf16.single;
    const abi = comptime @import("quickgroup_fusion").params.deriveRootAbiLayout(root, .metal);
    try std.testing.expectEqual(@as(u32, 0), comptime common.bufSlot(root, "state_in"));
    try std.testing.expectEqual(@as(u32, 8), comptime common.bufSlot(root, "state_out"));
    try std.testing.expectEqual(@as(u32, 9), comptime common.bufSlot(root, "conv_out"));
    try std.testing.expect(!abi.hasParamsBinding());
    try std.testing.expectEqual(@as(usize, 10), abi.buffers.len);
    try std.testing.expectEqual(@import("quickgroup_fusion").contract.AddrSpace.constant, abi.buffers[4].addr_space);
    try std.testing.expectEqual(@import("quickgroup_fusion").contract.AddrSpace.constant, abi.buffers[5].addr_space);
    try std.testing.expectEqual(@import("quickgroup_fusion").contract.AddrSpace.constant, abi.buffers[7].addr_space);

    const ok: op_contract.Facts(DecodeReplayArg) = .init(.{
        .state_in = common.makeFakeFacts(&.{ 1, 32, 128, 128 }, .bfloat16, 1),
        .pk = common.makeFakeFacts(&.{ 4, 16, 128 }, .float32, 2),
        .pv = common.makeFakeFacts(&.{ 4, 32, 128 }, .float32, 3),
        .pg = common.makeFakeFacts(&.{ 4, 32, 2 }, .float32, 4),
        .path = common.makeFakeFacts(&.{3}, .int32, 5),
        .n_path = common.makeFakeFacts(&.{1}, .int32, 6),
        .conv_in = common.makeFakeFacts(&.{ 1, 7, 8192 }, .bfloat16, 7),
        .conv_rows = common.makeFakeFacts(&.{3}, .int32, 8),
        .state_out = common.makeFakeFacts(&.{ 1, 32, 128, 128 }, .bfloat16, 9),
        .conv_out = common.makeFakeFacts(&.{ 1, 3, 8192 }, .bfloat16, 10),
    });
    const v = try op_contract.validate(&DECODE_REPLAY_CONTRACT, .metal, &ok, {});
    try std.testing.expectEqual(@as(u32, 4), v.dims.t_window);

    // Fail-closed: aliasing state_out with state_in or wrong HV.
    var bad_alias = ok;
    bad_alias.set(.state_out, common.makeFakeFacts(&.{ 1, 32, 128, 128 }, .bfloat16, 1));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODE_REPLAY_CONTRACT, .metal, &bad_alias, {}));

    var bad_hv = ok;
    bad_hv.set(.state_in, common.makeFakeFacts(&.{ 1, 16, 128, 128 }, .bfloat16, 1));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODE_REPLAY_CONTRACT, .metal, &bad_hv, {}));

    // Accepts exact max boundary: T = 12, path.len = 12, conv_rows_in = 15.
    var max_ok = ok;
    max_ok.set(.pk, common.makeFakeFacts(&.{ 12, 16, 128 }, .float32, 2));
    max_ok.set(.pv, common.makeFakeFacts(&.{ 12, 32, 128 }, .float32, 3));
    max_ok.set(.pg, common.makeFakeFacts(&.{ 12, 32, 2 }, .float32, 4));
    max_ok.set(.path, common.makeFakeFacts(&.{12}, .int32, 5));
    max_ok.set(.conv_in, common.makeFakeFacts(&.{ 1, 15, 8192 }, .bfloat16, 7));
    _ = try op_contract.validate(&DECODE_REPLAY_CONTRACT, .metal, &max_ok, {});

    // Refuses T > 12 (MAX_T_WINDOW).
    var bad_t = max_ok;
    bad_t.set(.pk, common.makeFakeFacts(&.{ 13, 16, 128 }, .float32, 2));
    bad_t.set(.pv, common.makeFakeFacts(&.{ 13, 32, 128 }, .float32, 3));
    bad_t.set(.pg, common.makeFakeFacts(&.{ 13, 32, 2 }, .float32, 4));
    bad_t.set(.conv_in, common.makeFakeFacts(&.{ 1, 16, 8192 }, .bfloat16, 7));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODE_REPLAY_CONTRACT, .metal, &bad_t, {}));

    // Refuses path.len > 12 (MAX_T_WINDOW).
    var bad_path = max_ok;
    bad_path.set(.path, common.makeFakeFacts(&.{13}, .int32, 5));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODE_REPLAY_CONTRACT, .metal, &bad_path, {}));

    // Refuses conv_rows_in != T + 3 (e.g. 3 or 8 when T = 4).
    var bad_conv = ok;
    bad_conv.set(.conv_in, common.makeFakeFacts(&.{ 1, 3, 8192 }, .bfloat16, 7));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODE_REPLAY_CONTRACT, .metal, &bad_conv, {}));
}
