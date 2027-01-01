// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for PLE Layer-2 kernels (`turbonax_hc`):
//!   - `encodePleGateNormJoined`    (`ple_gate_norm_joined_bf16`, L103, M in 1..1024)
//!   - `encodePleDilatedConvAdd`    (`ple_dilated_conv_add[_noprev]_bf16`, L110 / L296, S in 1..64)
//!   - `encodePleGateNormConvAddV2` (`ple_gate_norm_conv_add_v2[_write]_bf16`, L753 / L311, S in 9..32768)
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Whenever inputs were written
//! earlier in the same compute encoder, the caller MUST issue `enc.memoryBarrierBuffers()`
//! before calling the consumer encoder (e.g. between `encodePleGateNormJoined` and
//! `encodePleDilatedConvAdd`), and again before downstream layers read `out` or `new_state`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const TG_THREADS: u32 = graphs.PLE_TG_THREADS;
pub const SUPPORTED_HC: u32 = graphs.SUPPORTED_HC;
pub const SUPPORTED_HIDDEN: u32 = graphs.SUPPORTED_HIDDEN;
pub const SUPPORTED_K: u32 = graphs.SUPPORTED_K;
pub const JOINED_COLS: u32 = graphs.PLE_JOINED_COLS;
pub const K_SIZE: u32 = graphs.PLE_K_SIZE;
pub const DILATION: u32 = graphs.PLE_DILATION;
pub const STATE_LEN: u32 = graphs.PLE_STATE_LEN;
pub const T_TILE: u32 = graphs.PLE_T_TILE;

pub const JOINED_MIN_M: u32 = graphs.PLE_JOINED_MIN_M;
pub const JOINED_MAX_M: u32 = graphs.PLE_JOINED_MAX_M;
pub const CONV_MIN_S: u32 = graphs.PLE_CONV_MIN_S;
pub const CONV_MAX_S: u32 = graphs.PLE_CONV_MAX_S;
pub const V2_MIN_S: u32 = graphs.PLE_V2_MIN_S;
pub const V2_MAX_S: u32 = graphs.PLE_V2_MAX_S;

fn parseStreamRows(f: op_contract.ArgFacts) op_contract.Error!u32 {
    if (f.ndim == 2) {
        if (f.shape[1] != @as(i32, @intCast(SUPPORTED_K))) return error.InvalidShape;
        return op_contract.checkedPosDimU32(f.shape[0]);
    }
    if (f.ndim == 3) {
        if (f.shape[0] == 1 and f.shape[2] == @as(i32, @intCast(SUPPORTED_K))) {
            return op_contract.checkedPosDimU32(f.shape[1]);
        }
        if (f.shape[1] == @as(i32, @intCast(SUPPORTED_HC)) and f.shape[2] == @as(i32, @intCast(SUPPORTED_HIDDEN))) {
            return op_contract.checkedPosDimU32(f.shape[0]);
        }
    }
    return error.InvalidShape;
}

fn checkJoinedShape(f: op_contract.ArgFacts, rows: u32) op_contract.Error!void {
    const r_i: i32 = @intCast(rows);
    const jc_i: i32 = @intCast(JOINED_COLS);
    if (f.ndim == 2) {
        if (f.shape[0] != r_i or f.shape[1] != jc_i) return error.InvalidShape;
        return;
    }
    if (f.ndim == 3) {
        if (f.shape[0] == 1 and f.shape[1] == r_i and f.shape[2] == jc_i) return;
        if (f.shape[0] == r_i and f.shape[1] == @as(i32, @intCast(SUPPORTED_HC + 1)) and f.shape[2] == @as(i32, @intCast(SUPPORTED_HIDDEN))) return;
    }
    return error.InvalidShape;
}

fn checkNormWeightShape(f: op_contract.ArgFacts) op_contract.Error!void {
    if (f.ndim == 1) {
        if (f.shape[0] != @as(i32, @intCast(SUPPORTED_K))) return error.InvalidShape;
        return;
    }
    if (f.ndim == 2) {
        if (f.shape[0] != @as(i32, @intCast(SUPPORTED_HC)) or f.shape[1] != @as(i32, @intCast(SUPPORTED_HIDDEN))) return error.InvalidShape;
        return;
    }
    return error.InvalidShape;
}

fn checkStateShape(f: op_contract.ArgFacts) op_contract.Error!void {
    const sl_i: i32 = @intCast(STATE_LEN);
    const k_i: i32 = @intCast(SUPPORTED_K);
    if (f.ndim == 2) {
        if (f.shape[0] != sl_i or f.shape[1] != k_i) return error.InvalidShape;
        return;
    }
    if (f.ndim == 3) {
        if (f.shape[0] != 1 or f.shape[1] != sl_i or f.shape[2] != k_i) return error.InvalidShape;
        return;
    }
    return error.InvalidShape;
}

fn checkConvWShape(f: op_contract.ArgFacts) op_contract.Error!void {
    const k_i: i32 = @intCast(SUPPORTED_K);
    const ks_i: i32 = @intCast(K_SIZE);
    if (f.ndim == 2) {
        if (f.shape[0] != k_i or f.shape[1] != ks_i) return error.InvalidShape;
        return;
    }
    if (f.ndim == 3) {
        if (f.shape[0] != k_i or f.shape[1] != ks_i or f.shape[2] != 1) return error.InvalidShape;
        return;
    }
    return error.InvalidShape;
}

fn checkPrevOutShape(f: op_contract.ArgFacts, rows: u32) op_contract.Error!void {
    const r_i: i32 = @intCast(rows);
    const h_i: i32 = @intCast(SUPPORTED_HIDDEN);
    if (f.ndim == 2) {
        if (f.shape[0] != r_i or f.shape[1] != h_i) return error.InvalidShape;
        return;
    }
    if (f.ndim == 3) {
        if (f.shape[0] != 1 or f.shape[1] != r_i or f.shape[2] != h_i) return error.InvalidShape;
        return;
    }
    return error.InvalidShape;
}

fn checkPrevInjShape(f: op_contract.ArgFacts, rows: u32) op_contract.Error!void {
    const r_i: i32 = @intCast(rows);
    const hc_i: i32 = @intCast(SUPPORTED_HC);
    if (f.ndim == 2) {
        if (f.shape[0] != r_i or f.shape[1] != hc_i) return error.InvalidShape;
        return;
    }
    if (f.ndim == 3) {
        if (f.shape[0] != 1 or f.shape[1] != r_i or f.shape[2] != hc_i) return error.InvalidShape;
        return;
    }
    if (f.ndim == 4) {
        if (f.shape[0] != 1 or f.shape[1] != r_i or f.shape[2] != hc_i or f.shape[3] != 1) return error.InvalidShape;
        return;
    }
    return error.InvalidShape;
}

// =============================================================================
// 1. `PleGateNormJoinedCore` (`PLE_MODE == 1`, `HAS_JOINED == 1`, L103)
// =============================================================================

pub const PleGateNormJoinedSpec = struct {
    j_out: qs.Tensor,
    stream_in: qs.Tensor,
    norm_key: qs.Tensor,
    norm_query: qs.Tensor,
    norm_conv: qs.Tensor,
    gv: qs.Tensor,
    gvn: qs.Tensor,
    eps: f32 = @bitCast(graphs.SUPPORTED_EPS_BITS),
};

pub const PleGateNormJoinedArg = enum(u8) { j_out, stream_in, norm_key, norm_query, norm_conv, gv, gvn };
pub const PleEpsExtra = struct {
    eps: f32 = @bitCast(graphs.SUPPORTED_EPS_BITS),
};
pub const PleGateNormJoinedDims = struct {
    m_rows: u32,
};

fn validatePleGateNormJoinedDims(
    facts: *const op_contract.Facts(PleGateNormJoinedArg),
    extra: PleEpsExtra,
) op_contract.Error!op_contract.Need(PleGateNormJoinedArg, PleGateNormJoinedDims) {
    if (@as(u32, @bitCast(extra.eps)) != graphs.SUPPORTED_EPS_BITS) return error.InvalidShape;

    const jf = facts.get(.j_out) orelse return error.InvalidShape;
    const sf = facts.get(.stream_in) orelse return error.InvalidShape;
    const nkf = facts.get(.norm_key) orelse return error.InvalidShape;
    const nqf = facts.get(.norm_query) orelse return error.InvalidShape;
    const ncf = facts.get(.norm_conv) orelse return error.InvalidShape;
    const gvf = facts.get(.gv) orelse return error.InvalidShape;
    const gvnf = facts.get(.gvn) orelse return error.InvalidShape;

    const m = try parseStreamRows(sf);
    if (m < JOINED_MIN_M or m > JOINED_MAX_M) return error.InvalidShape;
    try checkJoinedShape(jf, m);
    try checkNormWeightShape(nkf);
    try checkNormWeightShape(nqf);
    try checkNormWeightShape(ncf);
    if (try parseStreamRows(gvf) != m) return error.InvalidShape;
    if (try parseStreamRows(gvnf) != m) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(jf, 8) or
        !op_contract.isByteOffsetAligned(sf, 8) or
        !op_contract.isByteOffsetAligned(nkf, 8) or
        !op_contract.isByteOffsetAligned(nqf, 8) or
        !op_contract.isByteOffsetAligned(ncf, 8) or
        !op_contract.isByteOffsetAligned(gvf, 8) or
        !op_contract.isByteOffsetAligned(gvnf, 8))
    {
        return error.InvalidShape;
    }

    const s_elems = try op_contract.checkedMulU64(m, SUPPORTED_K);
    const j_elems = try op_contract.checkedMulU64(m, JOINED_COLS);
    return .{
        .dims = .{ .m_rows = m },
        .elems = .init(.{
            .j_out = j_elems,
            .stream_in = s_elems,
            .norm_key = SUPPORTED_K,
            .norm_query = SUPPORTED_K,
            .norm_conv = SUPPORTED_K,
            .gv = s_elems,
            .gvn = s_elems,
        }),
    };
}

pub const PLE_GATE_NORM_JOINED_CONTRACT: op_contract.OpContract(
    PleGateNormJoinedArg,
    common.Route,
    PleEpsExtra,
    PleGateNormJoinedDims,
) = .{
    .args = .init(.{
        .j_out = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(2, 3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .stream_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(2, 3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .norm_key = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .norm_query = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .norm_conv = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .gv = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(2, 3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .gvn = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(2, 3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.ple_gate_norm_joined_bf16_metal_fn} }),
    .dims = validatePleGateNormJoinedDims,
};

pub const PLE_GATE_NORM_JOINED_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.ple_gate_norm_joined_bf16_metal_fn,
    .msl_source = fusion_gen.ple_gate_norm_joined_bf16_metal_msl,
    .math_mode = fusion_gen.ple_gate_norm_joined_bf16_metal_math_mode,
};

pub fn pleGateNormJoinedBundle() qs.KernelBundle {
    return PLE_GATE_NORM_JOINED_BUNDLE;
}

pub fn encodePleGateNormJoinedWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: PleGateNormJoinedSpec,
) common.DispatchError!common.DispatchResult {
    const bundle = PLE_GATE_NORM_JOINED_BUNDLE;
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.UnvalidatedDispatch;

    const facts: op_contract.Facts(PleGateNormJoinedArg) = .init(.{
        .j_out = spec.j_out.facts(),
        .stream_in = spec.stream_in.facts(),
        .norm_key = spec.norm_key.facts(),
        .norm_query = spec.norm_query.facts(),
        .norm_conv = spec.norm_conv.facts(),
        .gv = spec.gv.facts(),
        .gvn = spec.gvn.facts(),
    });
    const v = try op_contract.validate(&PLE_GATE_NORM_JOINED_CONTRACT, .metal, &facts, .{ .eps = spec.eps });

    if (pso.max_tg_threads < TG_THREADS or pso.simd_width != SIMD_WIDTH) {
        return error.OccupancyFloorFailed;
    }

    const root = graphs.graph_ple_gate_norm_joined_bf16.single;
    const p = graphs.PleGateNormParams{ .m_rows = v.dims.m_rows };
    const grid: [3]u32 = .{ SUPPORTED_HC, v.dims.m_rows, 1 };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.j_out, comptime common.bufSlot(root, "j_out"));
    try enc.setTensorReadOnly(spec.stream_in, comptime common.bufSlot(root, "stream_in"));
    try enc.setTensorReadOnly(spec.norm_key, comptime common.bufSlot(root, "norm_key"));
    try enc.setTensorReadOnly(spec.norm_query, comptime common.bufSlot(root, "norm_query"));
    try enc.setTensorReadOnly(spec.norm_conv, comptime common.bufSlot(root, "norm_conv"));
    try enc.setTensor(spec.gv, comptime common.bufSlot(root, "gv"));
    try enc.setTensor(spec.gvn, comptime common.bufSlot(root, "gvn"));
    try enc.setValue(graphs.PleGateNormParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = graphs.PLE_GATE_NORM_SMEM_BYTES,
        },
    };
}

pub fn encodePleGateNormJoined(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: PleGateNormJoinedSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, PLE_GATE_NORM_JOINED_BUNDLE);
    return encodePleGateNormJoinedWithPso(enc, pso, spec);
}

// =============================================================================
// 2. `PleDilatedConvAddCore` (`PLE_MODE == 2`, L110 & L296)
// =============================================================================

pub const PleDilatedConvAddSpec = struct {
    prev_state: ?qs.Tensor = null,
    gvn: qs.Tensor,
    gv: qs.Tensor,
    stream_in: qs.Tensor,
    conv_w: qs.Tensor,
    out: qs.Tensor,
    new_state: qs.Tensor,
};

pub const PleDilatedConvAddArg = enum(u8) { prev_state, gvn, gv, stream_in, conv_w, out, new_state };
pub const PleDilatedConvAddDims = struct {
    seq_len: u32,
    has_prev: bool,
};

fn validatePleDilatedConvAddDims(
    facts: *const op_contract.Facts(PleDilatedConvAddArg),
    _: void,
) op_contract.Error!op_contract.Need(PleDilatedConvAddArg, PleDilatedConvAddDims) {
    const gvnf = facts.get(.gvn) orelse return error.InvalidShape;
    const gvf = facts.get(.gv) orelse return error.InvalidShape;
    const sf = facts.get(.stream_in) orelse return error.InvalidShape;
    const cwf = facts.get(.conv_w) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;
    const nsf = facts.get(.new_state) orelse return error.InvalidShape;

    const s_len = try parseStreamRows(gvnf);
    if (s_len < CONV_MIN_S or s_len > CONV_MAX_S) return error.InvalidShape;
    if (try parseStreamRows(gvf) != s_len) return error.InvalidShape;
    if (try parseStreamRows(sf) != s_len) return error.InvalidShape;
    if (try parseStreamRows(of) != s_len) return error.InvalidShape;
    try checkConvWShape(cwf);
    try checkStateShape(nsf);

    const has_prev = facts.get(.prev_state) != null;
    if (facts.get(.prev_state)) |pf| {
        try checkStateShape(pf);
        if (!op_contract.isByteOffsetAligned(pf, 8)) return error.InvalidShape;
    }

    if (!op_contract.isByteOffsetAligned(gvnf, 8) or
        !op_contract.isByteOffsetAligned(gvf, 8) or
        !op_contract.isByteOffsetAligned(sf, 8) or
        !op_contract.isByteOffsetAligned(cwf, 8) or
        !op_contract.isByteOffsetAligned(of, 8) or
        !op_contract.isByteOffsetAligned(nsf, 8))
    {
        return error.InvalidShape;
    }

    const s_elems = try op_contract.checkedMulU64(s_len, SUPPORTED_K);
    const st_elems: u64 = @as(u64, STATE_LEN) * SUPPORTED_K;
    return .{
        .dims = .{ .seq_len = s_len, .has_prev = has_prev },
        .elems = .init(.{
            .prev_state = if (has_prev) st_elems else 0,
            .gvn = s_elems,
            .gv = s_elems,
            .stream_in = s_elems,
            .conv_w = @as(u64, SUPPORTED_K) * K_SIZE,
            .out = s_elems,
            .new_state = st_elems,
        }),
    };
}

pub const PLE_DILATED_CONV_ADD_CONTRACT: op_contract.OpContract(
    PleDilatedConvAddArg,
    common.Route,
    void,
    PleDilatedConvAddDims,
) = .{
    .args = .init(.{
        .prev_state = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.range(2, 3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .gvn = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(2, 3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .gv = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(2, 3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .stream_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(2, 3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .conv_w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(2, 3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(2, 3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .new_state = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(2, 3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        fusion_gen.ple_dilated_conv_add_bf16_metal_fn,
        fusion_gen.ple_dilated_conv_add_noprev_bf16_metal_fn,
    } }),
    .dims = validatePleDilatedConvAddDims,
};

pub fn pleDilatedConvAddBundle(has_prev: bool) qs.KernelBundle {
    if (has_prev) {
        return .{
            .fn_name_z = fusion_gen.ple_dilated_conv_add_bf16_metal_fn,
            .msl_source = fusion_gen.ple_dilated_conv_add_bf16_metal_msl,
            .math_mode = fusion_gen.ple_dilated_conv_add_bf16_metal_math_mode,
        };
    }
    return .{
        .fn_name_z = fusion_gen.ple_dilated_conv_add_noprev_bf16_metal_fn,
        .msl_source = fusion_gen.ple_dilated_conv_add_noprev_bf16_metal_msl,
        .math_mode = fusion_gen.ple_dilated_conv_add_noprev_bf16_metal_math_mode,
    };
}

pub fn encodePleDilatedConvAddWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: PleDilatedConvAddSpec,
) common.DispatchError!common.DispatchResult {
    const has_prev = spec.prev_state != null;
    const bundle = pleDilatedConvAddBundle(has_prev);
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.UnvalidatedDispatch;

    const facts: op_contract.Facts(PleDilatedConvAddArg) = .init(.{
        .prev_state = if (spec.prev_state) |t| t.facts() else null,
        .gvn = spec.gvn.facts(),
        .gv = spec.gv.facts(),
        .stream_in = spec.stream_in.facts(),
        .conv_w = spec.conv_w.facts(),
        .out = spec.out.facts(),
        .new_state = spec.new_state.facts(),
    });
    const v = try op_contract.validate(&PLE_DILATED_CONV_ADD_CONTRACT, .metal, &facts, {});

    if (pso.max_tg_threads < TG_THREADS or pso.simd_width != SIMD_WIDTH) {
        return error.OccupancyFloorFailed;
    }

    const p = graphs.PleDilatedConvAddParams{ .seq_len = v.dims.seq_len };
    const n_c4 = SUPPORTED_K / 4;
    const grid: [3]u32 = .{ common.ceilDiv(n_c4, TG_THREADS), @max(v.dims.seq_len, STATE_LEN), 1 };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    if (v.dims.has_prev) {
        const root = graphs.graph_ple_dilated_conv_add_bf16.single;
        try enc.setTensorReadOnly(spec.prev_state.?, comptime common.bufSlot(root, "prev_state"));
        try enc.setTensorReadOnly(spec.gvn, comptime common.bufSlot(root, "gvn"));
        try enc.setTensorReadOnly(spec.gv, comptime common.bufSlot(root, "gv"));
        try enc.setTensorReadOnly(spec.stream_in, comptime common.bufSlot(root, "stream_in"));
        try enc.setTensorReadOnly(spec.conv_w, comptime common.bufSlot(root, "conv_w"));
        try enc.setTensor(spec.out, comptime common.bufSlot(root, "out"));
        try enc.setTensor(spec.new_state, comptime common.bufSlot(root, "new_state"));
        try enc.setValue(graphs.PleDilatedConvAddParams, &p, comptime common.paramsSlot(root));
    } else {
        const root = graphs.graph_ple_dilated_conv_add_noprev_bf16.single;
        try enc.setTensorReadOnly(spec.gvn, comptime common.bufSlot(root, "gvn"));
        try enc.setTensorReadOnly(spec.gv, comptime common.bufSlot(root, "gv"));
        try enc.setTensorReadOnly(spec.stream_in, comptime common.bufSlot(root, "stream_in"));
        try enc.setTensorReadOnly(spec.conv_w, comptime common.bufSlot(root, "conv_w"));
        try enc.setTensor(spec.out, comptime common.bufSlot(root, "out"));
        try enc.setTensor(spec.new_state, comptime common.bufSlot(root, "new_state"));
        try enc.setValue(graphs.PleDilatedConvAddParams, &p, comptime common.paramsSlot(root));
    }
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = graphs.PLE_CONV_ADD_SMEM_BYTES,
        },
    };
}

pub fn encodePleDilatedConvAdd(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: PleDilatedConvAddSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, pleDilatedConvAddBundle(spec.prev_state != null));
    return encodePleDilatedConvAddWithPso(enc, pso, spec);
}

// =============================================================================
// 3. `PleGateNormConvAddV2Core` (`PLE_MODE == 5`, L311 & L753)
// =============================================================================

pub const PleGateNormConvAddV2Spec = struct {
    j_out: qs.Tensor,
    stream_in: qs.Tensor,
    norm_key: qs.Tensor,
    norm_query: qs.Tensor,
    norm_conv: qs.Tensor,
    conv_w: qs.Tensor,
    prev_state: ?qs.Tensor = null,
    prev_out: ?qs.Tensor = null,
    prev_inj: ?qs.Tensor = null,
    out: qs.Tensor,
    new_state: qs.Tensor,
    eps: f32 = @bitCast(graphs.SUPPORTED_EPS_BITS),
};

pub const PleGateNormConvAddV2Arg = enum(u8) {
    j_out,
    stream_in,
    norm_key,
    norm_query,
    norm_conv,
    conv_w,
    prev_state,
    prev_out,
    prev_inj,
    out,
    new_state,
};

pub const PleGateNormConvAddV2Dims = struct {
    seq_len: u32,
    has_write: bool,
    has_prev: bool,
};

fn validatePleGateNormConvAddV2Dims(
    facts: *const op_contract.Facts(PleGateNormConvAddV2Arg),
    extra: PleEpsExtra,
) op_contract.Error!op_contract.Need(PleGateNormConvAddV2Arg, PleGateNormConvAddV2Dims) {
    if (@as(u32, @bitCast(extra.eps)) != graphs.SUPPORTED_EPS_BITS) return error.InvalidShape;

    const jf = facts.get(.j_out) orelse return error.InvalidShape;
    const sf = facts.get(.stream_in) orelse return error.InvalidShape;
    const nkf = facts.get(.norm_key) orelse return error.InvalidShape;
    const nqf = facts.get(.norm_query) orelse return error.InvalidShape;
    const ncf = facts.get(.norm_conv) orelse return error.InvalidShape;
    const cwf = facts.get(.conv_w) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;
    const nsf = facts.get(.new_state) orelse return error.InvalidShape;

    const s_len = try parseStreamRows(sf);
    if (s_len < V2_MIN_S or s_len > V2_MAX_S) return error.InvalidShape;
    try checkJoinedShape(jf, s_len);
    try checkNormWeightShape(nkf);
    try checkNormWeightShape(nqf);
    try checkNormWeightShape(ncf);
    try checkConvWShape(cwf);
    if (try parseStreamRows(of) != s_len) return error.InvalidShape;
    try checkStateShape(nsf);

    const has_prev = facts.get(.prev_state) != null;
    if (has_prev) {
        const psf = facts.get(.prev_state).?;
        try checkStateShape(psf);
        if (!op_contract.isByteOffsetAligned(psf, 8)) return error.InvalidShape;
    }

    const has_po = facts.get(.prev_out) != null;
    const has_pi = facts.get(.prev_inj) != null;
    if (has_po != has_pi) return error.InvalidShape;
    if (has_po) {
        const pof = facts.get(.prev_out).?;
        const pif = facts.get(.prev_inj).?;
        try checkPrevOutShape(pof, s_len);
        try checkPrevInjShape(pif, s_len);
        if (!op_contract.isByteOffsetAligned(pof, 8) or !op_contract.isByteOffsetAligned(pif, 2)) {
            return error.InvalidShape;
        }
    }

    if (!op_contract.isByteOffsetAligned(jf, 8) or
        !op_contract.isByteOffsetAligned(sf, 8) or
        !op_contract.isByteOffsetAligned(nkf, 8) or
        !op_contract.isByteOffsetAligned(nqf, 8) or
        !op_contract.isByteOffsetAligned(ncf, 8) or
        !op_contract.isByteOffsetAligned(cwf, 8) or
        !op_contract.isByteOffsetAligned(of, 8) or
        !op_contract.isByteOffsetAligned(nsf, 8))
    {
        return error.InvalidShape;
    }

    const s_elems = try op_contract.checkedMulU64(s_len, SUPPORTED_K);
    const j_elems = try op_contract.checkedMulU64(s_len, JOINED_COLS);
    const st_elems: u64 = @as(u64, STATE_LEN) * SUPPORTED_K;
    return .{
        .dims = .{ .seq_len = s_len, .has_write = has_po, .has_prev = has_prev },
        .elems = .init(.{
            .j_out = j_elems,
            .stream_in = s_elems,
            .norm_key = SUPPORTED_K,
            .norm_query = SUPPORTED_K,
            .norm_conv = SUPPORTED_K,
            .conv_w = @as(u64, SUPPORTED_K) * K_SIZE,
            .prev_state = if (has_prev) st_elems else 0,
            .prev_out = if (has_po) try op_contract.checkedMulU64(s_len, SUPPORTED_HIDDEN) else 0,
            .prev_inj = if (has_po) try op_contract.checkedMulU64(s_len, SUPPORTED_HC) else 0,
            .out = s_elems,
            .new_state = st_elems,
        }),
    };
}

pub const PLE_GATE_NORM_CONV_ADD_V2_CONTRACT: op_contract.OpContract(
    PleGateNormConvAddV2Arg,
    common.Route,
    PleEpsExtra,
    PleGateNormConvAddV2Dims,
) = .{
    .args = .init(.{
        .j_out = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(2, 3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .stream_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(2, 3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .norm_key = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .norm_query = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .norm_conv = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .conv_w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(2, 3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .prev_state = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.range(2, 3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .prev_out = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.range(2, 3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .prev_inj = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.range(2, 4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(2, 3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .new_state = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(2, 3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        fusion_gen.ple_gate_norm_conv_add_v2_bf16_metal_fn,
        fusion_gen.ple_gate_norm_conv_add_v2_write_bf16_metal_fn,
    } }),
    .dims = validatePleGateNormConvAddV2Dims,
};

pub fn pleGateNormConvAddV2Bundle(has_write: bool) qs.KernelBundle {
    if (has_write) {
        return .{
            .fn_name_z = fusion_gen.ple_gate_norm_conv_add_v2_write_bf16_metal_fn,
            .msl_source = fusion_gen.ple_gate_norm_conv_add_v2_write_bf16_metal_msl,
            .math_mode = fusion_gen.ple_gate_norm_conv_add_v2_write_bf16_metal_math_mode,
        };
    }
    return .{
        .fn_name_z = fusion_gen.ple_gate_norm_conv_add_v2_bf16_metal_fn,
        .msl_source = fusion_gen.ple_gate_norm_conv_add_v2_bf16_metal_msl,
        .math_mode = fusion_gen.ple_gate_norm_conv_add_v2_bf16_metal_math_mode,
    };
}

pub fn encodePleGateNormConvAddV2WithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: PleGateNormConvAddV2Spec,
) common.DispatchError!common.DispatchResult {
    const has_write = spec.prev_out != null or spec.prev_inj != null;
    const bundle = pleGateNormConvAddV2Bundle(has_write);
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.UnvalidatedDispatch;

    const facts: op_contract.Facts(PleGateNormConvAddV2Arg) = .init(.{
        .j_out = spec.j_out.facts(),
        .stream_in = spec.stream_in.facts(),
        .norm_key = spec.norm_key.facts(),
        .norm_query = spec.norm_query.facts(),
        .norm_conv = spec.norm_conv.facts(),
        .conv_w = spec.conv_w.facts(),
        .prev_state = if (spec.prev_state) |t| t.facts() else null,
        .prev_out = if (spec.prev_out) |t| t.facts() else null,
        .prev_inj = if (spec.prev_inj) |t| t.facts() else null,
        .out = spec.out.facts(),
        .new_state = spec.new_state.facts(),
    });
    const v = try op_contract.validate(&PLE_GATE_NORM_CONV_ADD_V2_CONTRACT, .metal, &facts, .{ .eps = spec.eps });

    if (pso.max_tg_threads < TG_THREADS or pso.simd_width != SIMD_WIDTH) {
        return error.OccupancyFloorFailed;
    }

    const p = graphs.PleGateNormConvAddV2Params{
        .seq_len = v.dims.seq_len,
        .has_prev = if (v.dims.has_prev) 1 else 0,
    };
    const n_blk = common.ceilDiv(v.dims.seq_len, T_TILE * DILATION);
    const grid: [3]u32 = .{ SUPPORTED_HC, DILATION * n_blk, 1 };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };
    // When `has_prev == 0`, bind `stream_in` (validated RO, >= 9*8192 BF16, 8B-aligned); kernel never reads it.
    const prev_buf = spec.prev_state orelse spec.stream_in;

    try enc.bindPipeline(v.ticket(), pso);
    if (v.dims.has_write) {
        const root = graphs.graph_ple_gate_norm_conv_add_v2_write_bf16.single;
        try enc.setTensorReadOnly(spec.j_out, comptime common.bufSlot(root, "j_out"));
        try enc.setTensorReadOnly(spec.stream_in, comptime common.bufSlot(root, "stream_in"));
        try enc.setTensorReadOnly(spec.norm_key, comptime common.bufSlot(root, "norm_key"));
        try enc.setTensorReadOnly(spec.norm_query, comptime common.bufSlot(root, "norm_query"));
        try enc.setTensorReadOnly(spec.norm_conv, comptime common.bufSlot(root, "norm_conv"));
        try enc.setTensorReadOnly(spec.conv_w, comptime common.bufSlot(root, "conv_w"));
        try enc.setTensorReadOnly(prev_buf, comptime common.bufSlot(root, "prev_state"));
        try enc.setTensorReadOnly(spec.prev_out.?, comptime common.bufSlot(root, "prev_out"));
        try enc.setTensorReadOnly(spec.prev_inj.?, comptime common.bufSlot(root, "prev_inj"));
        try enc.setTensor(spec.out, comptime common.bufSlot(root, "out"));
        try enc.setTensor(spec.new_state, comptime common.bufSlot(root, "new_state"));
        try enc.setValue(graphs.PleGateNormConvAddV2Params, &p, comptime common.paramsSlot(root));
    } else {
        const root = graphs.graph_ple_gate_norm_conv_add_v2_bf16.single;
        try enc.setTensorReadOnly(spec.j_out, comptime common.bufSlot(root, "j_out"));
        try enc.setTensorReadOnly(spec.stream_in, comptime common.bufSlot(root, "stream_in"));
        try enc.setTensorReadOnly(spec.norm_key, comptime common.bufSlot(root, "norm_key"));
        try enc.setTensorReadOnly(spec.norm_query, comptime common.bufSlot(root, "norm_query"));
        try enc.setTensorReadOnly(spec.norm_conv, comptime common.bufSlot(root, "norm_conv"));
        try enc.setTensorReadOnly(spec.conv_w, comptime common.bufSlot(root, "conv_w"));
        try enc.setTensorReadOnly(prev_buf, comptime common.bufSlot(root, "prev_state"));
        try enc.setTensor(spec.out, comptime common.bufSlot(root, "out"));
        try enc.setTensor(spec.new_state, comptime common.bufSlot(root, "new_state"));
        try enc.setValue(graphs.PleGateNormConvAddV2Params, &p, comptime common.paramsSlot(root));
    }
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = graphs.PLE_V2_SMEM_BYTES,
        },
    };
}

pub fn encodePleGateNormConvAddV2(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: PleGateNormConvAddV2Spec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, pleGateNormConvAddV2Bundle(spec.prev_out != null or spec.prev_inj != null));
    return encodePleGateNormConvAddV2WithPso(enc, pso, spec);
}

// ── Host Unit Tests ──────────────────────────────────────────────────────────

fn mkFactsOff(shape: []const usize, dtype: op_contract.DType, buf_id: usize, byte_offset: usize) op_contract.ArgFacts {
    var f = common.makeFakeFacts(shape, dtype, buf_id);
    f.byte_offset = byte_offset;
    return f;
}

test "hc ple host: gate_norm_joined accepts M in 1..1024 and refuses boundaries, eps, misalignment, aliasing" {
    for ([_]usize{ JOINED_MIN_M, 4, 65, 128, 256, 512, JOINED_MAX_M }) |m| {
        const facts: op_contract.Facts(PleGateNormJoinedArg) = .init(.{
            .j_out = mkFactsOff(&.{ 1, m, JOINED_COLS }, .bfloat16, 1, 0),
            .stream_in = mkFactsOff(&.{ 1, m, SUPPORTED_K }, .bfloat16, 2, 0),
            .norm_key = mkFactsOff(&.{SUPPORTED_K}, .bfloat16, 3, 0),
            .norm_query = mkFactsOff(&.{SUPPORTED_K}, .bfloat16, 4, 0),
            .norm_conv = mkFactsOff(&.{SUPPORTED_K}, .bfloat16, 5, 0),
            .gv = mkFactsOff(&.{ 1, m, SUPPORTED_K }, .bfloat16, 6, 0),
            .gvn = mkFactsOff(&.{ 1, m, SUPPORTED_K }, .bfloat16, 7, 0),
        });
        const v = try op_contract.validate(&PLE_GATE_NORM_JOINED_CONTRACT, .metal, &facts, .{});
        try std.testing.expectEqual(@as(u32, @intCast(m)), v.dims.m_rows);
    }

    for ([_]usize{ 0, JOINED_MAX_M + 1 }) |bad_m| {
        const facts: op_contract.Facts(PleGateNormJoinedArg) = .init(.{
            .j_out = mkFactsOff(&.{ 1, bad_m, JOINED_COLS }, .bfloat16, 1, 0),
            .stream_in = mkFactsOff(&.{ 1, bad_m, SUPPORTED_K }, .bfloat16, 2, 0),
            .norm_key = mkFactsOff(&.{SUPPORTED_K}, .bfloat16, 3, 0),
            .norm_query = mkFactsOff(&.{SUPPORTED_K}, .bfloat16, 4, 0),
            .norm_conv = mkFactsOff(&.{SUPPORTED_K}, .bfloat16, 5, 0),
            .gv = mkFactsOff(&.{ 1, bad_m, SUPPORTED_K }, .bfloat16, 6, 0),
            .gvn = mkFactsOff(&.{ 1, bad_m, SUPPORTED_K }, .bfloat16, 7, 0),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&PLE_GATE_NORM_JOINED_CONTRACT, .metal, &facts, .{}));
    }

    {
        const facts: op_contract.Facts(PleGateNormJoinedArg) = .init(.{
            .j_out = mkFactsOff(&.{ 1, 1, JOINED_COLS }, .bfloat16, 1, 0),
            .stream_in = mkFactsOff(&.{ 1, 1, SUPPORTED_K }, .bfloat16, 2, 0),
            .norm_key = mkFactsOff(&.{SUPPORTED_K}, .bfloat16, 3, 0),
            .norm_query = mkFactsOff(&.{SUPPORTED_K}, .bfloat16, 4, 0),
            .norm_conv = mkFactsOff(&.{SUPPORTED_K}, .bfloat16, 5, 0),
            .gv = mkFactsOff(&.{ 1, 1, SUPPORTED_K }, .bfloat16, 6, 0),
            .gvn = mkFactsOff(&.{ 1, 1, SUPPORTED_K }, .bfloat16, 7, 0),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&PLE_GATE_NORM_JOINED_CONTRACT, .metal, &facts, .{ .eps = 1e-5 }));
    }
    {
        const facts: op_contract.Facts(PleGateNormJoinedArg) = .init(.{
            .j_out = mkFactsOff(&.{ 1, 1, JOINED_COLS }, .bfloat16, 1, 2),
            .stream_in = mkFactsOff(&.{ 1, 1, SUPPORTED_K }, .bfloat16, 2, 0),
            .norm_key = mkFactsOff(&.{SUPPORTED_K}, .bfloat16, 3, 0),
            .norm_query = mkFactsOff(&.{SUPPORTED_K}, .bfloat16, 4, 0),
            .norm_conv = mkFactsOff(&.{SUPPORTED_K}, .bfloat16, 5, 0),
            .gv = mkFactsOff(&.{ 1, 1, SUPPORTED_K }, .bfloat16, 6, 0),
            .gvn = mkFactsOff(&.{ 1, 1, SUPPORTED_K }, .bfloat16, 7, 0),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&PLE_GATE_NORM_JOINED_CONTRACT, .metal, &facts, .{}));
    }
    {
        const facts: op_contract.Facts(PleGateNormJoinedArg) = .init(.{
            .j_out = mkFactsOff(&.{ 1, 1, JOINED_COLS }, .bfloat16, 1, 0),
            .stream_in = mkFactsOff(&.{ 1, 1, SUPPORTED_K }, .bfloat16, 2, 0),
            .norm_key = mkFactsOff(&.{SUPPORTED_K}, .bfloat16, 3, 0),
            .norm_query = mkFactsOff(&.{SUPPORTED_K}, .bfloat16, 4, 0),
            .norm_conv = mkFactsOff(&.{SUPPORTED_K}, .bfloat16, 5, 0),
            .gv = mkFactsOff(&.{ 1, 1, SUPPORTED_K }, .bfloat16, 2, 0),
            .gvn = mkFactsOff(&.{ 1, 1, SUPPORTED_K }, .bfloat16, 7, 0),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&PLE_GATE_NORM_JOINED_CONTRACT, .metal, &facts, .{}));
    }
}

test "hc ple host: dilated_conv_add accepts S in 1..64 (prev and noprev) and refuses out-of-domain" {
    for ([_]usize{ CONV_MIN_S, 12, CONV_MAX_S }) |s| {
        const f_prev: op_contract.Facts(PleDilatedConvAddArg) = .init(.{
            .prev_state = mkFactsOff(&.{ 1, STATE_LEN, SUPPORTED_K }, .bfloat16, 1, 0),
            .gvn = mkFactsOff(&.{ 1, s, SUPPORTED_K }, .bfloat16, 2, 0),
            .gv = mkFactsOff(&.{ 1, s, SUPPORTED_K }, .bfloat16, 3, 0),
            .stream_in = mkFactsOff(&.{ 1, s, SUPPORTED_K }, .bfloat16, 4, 0),
            .conv_w = mkFactsOff(&.{ SUPPORTED_K, K_SIZE }, .bfloat16, 5, 0),
            .out = mkFactsOff(&.{ 1, s, SUPPORTED_K }, .bfloat16, 6, 0),
            .new_state = mkFactsOff(&.{ 1, STATE_LEN, SUPPORTED_K }, .bfloat16, 7, 0),
        });
        const vp = try op_contract.validate(&PLE_DILATED_CONV_ADD_CONTRACT, .metal, &f_prev, {});
        try std.testing.expect(vp.dims.has_prev);
        try std.testing.expectEqual(@as(u32, @intCast(s)), vp.dims.seq_len);

        const f_np: op_contract.Facts(PleDilatedConvAddArg) = .init(.{
            .prev_state = null,
            .gvn = mkFactsOff(&.{ 1, s, SUPPORTED_K }, .bfloat16, 2, 0),
            .gv = mkFactsOff(&.{ 1, s, SUPPORTED_K }, .bfloat16, 3, 0),
            .stream_in = mkFactsOff(&.{ 1, s, SUPPORTED_K }, .bfloat16, 4, 0),
            .conv_w = mkFactsOff(&.{ SUPPORTED_K, K_SIZE }, .bfloat16, 5, 0),
            .out = mkFactsOff(&.{ 1, s, SUPPORTED_K }, .bfloat16, 6, 0),
            .new_state = mkFactsOff(&.{ 1, STATE_LEN, SUPPORTED_K }, .bfloat16, 7, 0),
        });
        const vn = try op_contract.validate(&PLE_DILATED_CONV_ADD_CONTRACT, .metal, &f_np, {});
        try std.testing.expect(!vn.dims.has_prev);
    }

    for ([_]usize{ 0, CONV_MAX_S + 1 }) |bad_s| {
        const f_bad: op_contract.Facts(PleDilatedConvAddArg) = .init(.{
            .prev_state = null,
            .gvn = mkFactsOff(&.{ 1, bad_s, SUPPORTED_K }, .bfloat16, 2, 0),
            .gv = mkFactsOff(&.{ 1, bad_s, SUPPORTED_K }, .bfloat16, 3, 0),
            .stream_in = mkFactsOff(&.{ 1, bad_s, SUPPORTED_K }, .bfloat16, 4, 0),
            .conv_w = mkFactsOff(&.{ SUPPORTED_K, K_SIZE }, .bfloat16, 5, 0),
            .out = mkFactsOff(&.{ 1, bad_s, SUPPORTED_K }, .bfloat16, 6, 0),
            .new_state = mkFactsOff(&.{ 1, STATE_LEN, SUPPORTED_K }, .bfloat16, 7, 0),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&PLE_DILATED_CONV_ADD_CONTRACT, .metal, &f_bad, {}));
    }
}

test "hc ple host: gate_norm_conv_add_v2 accepts S in 9..32768 (with/without prev_state) and refuses bad shapes, misalignment, aliasing, half-write" {
    for ([_]usize{ V2_MIN_S, 64, 1279, V2_MAX_S }) |s| {
        const f0: op_contract.Facts(PleGateNormConvAddV2Arg) = .init(.{
            .j_out = mkFactsOff(&.{ 1, s, JOINED_COLS }, .bfloat16, 1, 0),
            .stream_in = mkFactsOff(&.{ 1, s, SUPPORTED_K }, .bfloat16, 2, 0),
            .norm_key = mkFactsOff(&.{SUPPORTED_K}, .bfloat16, 3, 0),
            .norm_query = mkFactsOff(&.{SUPPORTED_K}, .bfloat16, 4, 0),
            .norm_conv = mkFactsOff(&.{SUPPORTED_K}, .bfloat16, 5, 0),
            .conv_w = mkFactsOff(&.{ SUPPORTED_K, K_SIZE }, .bfloat16, 6, 0),
            .prev_state = null,
            .prev_out = null,
            .prev_inj = null,
            .out = mkFactsOff(&.{ 1, s, SUPPORTED_K }, .bfloat16, 7, 0),
            .new_state = mkFactsOff(&.{ 1, STATE_LEN, SUPPORTED_K }, .bfloat16, 8, 0),
        });
        const v0 = try op_contract.validate(&PLE_GATE_NORM_CONV_ADD_V2_CONTRACT, .metal, &f0, .{});
        try std.testing.expect(!v0.dims.has_write);
        try std.testing.expect(!v0.dims.has_prev);

        const f0_prev: op_contract.Facts(PleGateNormConvAddV2Arg) = .init(.{
            .j_out = mkFactsOff(&.{ 1, s, JOINED_COLS }, .bfloat16, 1, 0),
            .stream_in = mkFactsOff(&.{ 1, s, SUPPORTED_K }, .bfloat16, 2, 0),
            .norm_key = mkFactsOff(&.{SUPPORTED_K}, .bfloat16, 3, 0),
            .norm_query = mkFactsOff(&.{SUPPORTED_K}, .bfloat16, 4, 0),
            .norm_conv = mkFactsOff(&.{SUPPORTED_K}, .bfloat16, 5, 0),
            .conv_w = mkFactsOff(&.{ SUPPORTED_K, K_SIZE }, .bfloat16, 6, 0),
            .prev_state = mkFactsOff(&.{ STATE_LEN, SUPPORTED_K }, .bfloat16, 11, 0),
            .prev_out = null,
            .prev_inj = null,
            .out = mkFactsOff(&.{ 1, s, SUPPORTED_K }, .bfloat16, 7, 0),
            .new_state = mkFactsOff(&.{ 1, STATE_LEN, SUPPORTED_K }, .bfloat16, 8, 0),
        });
        const v0p = try op_contract.validate(&PLE_GATE_NORM_CONV_ADD_V2_CONTRACT, .metal, &f0_prev, .{});
        try std.testing.expect(!v0p.dims.has_write);
        try std.testing.expect(v0p.dims.has_prev);

        const f1: op_contract.Facts(PleGateNormConvAddV2Arg) = .init(.{
            .j_out = mkFactsOff(&.{ 1, s, JOINED_COLS }, .bfloat16, 1, 0),
            .stream_in = mkFactsOff(&.{ 1, s, SUPPORTED_K }, .bfloat16, 2, 0),
            .norm_key = mkFactsOff(&.{SUPPORTED_K}, .bfloat16, 3, 0),
            .norm_query = mkFactsOff(&.{SUPPORTED_K}, .bfloat16, 4, 0),
            .norm_conv = mkFactsOff(&.{SUPPORTED_K}, .bfloat16, 5, 0),
            .conv_w = mkFactsOff(&.{ SUPPORTED_K, K_SIZE }, .bfloat16, 6, 0),
            .prev_state = mkFactsOff(&.{ 1, STATE_LEN, SUPPORTED_K }, .bfloat16, 11, 0),
            .prev_out = mkFactsOff(&.{ 1, s, SUPPORTED_HIDDEN }, .bfloat16, 9, 0),
            .prev_inj = mkFactsOff(&.{ 1, s, SUPPORTED_HC, 1 }, .bfloat16, 10, 0),
            .out = mkFactsOff(&.{ 1, s, SUPPORTED_K }, .bfloat16, 7, 0),
            .new_state = mkFactsOff(&.{ 1, STATE_LEN, SUPPORTED_K }, .bfloat16, 8, 0),
        });
        const v1 = try op_contract.validate(&PLE_GATE_NORM_CONV_ADD_V2_CONTRACT, .metal, &f1, .{});
        try std.testing.expect(v1.dims.has_write);
        try std.testing.expect(v1.dims.has_prev);
    }

    for ([_]usize{ V2_MIN_S - 1, V2_MAX_S + 1 }) |bad_s| {
        const fb: op_contract.Facts(PleGateNormConvAddV2Arg) = .init(.{
            .j_out = mkFactsOff(&.{ 1, bad_s, JOINED_COLS }, .bfloat16, 1, 0),
            .stream_in = mkFactsOff(&.{ 1, bad_s, SUPPORTED_K }, .bfloat16, 2, 0),
            .norm_key = mkFactsOff(&.{SUPPORTED_K}, .bfloat16, 3, 0),
            .norm_query = mkFactsOff(&.{SUPPORTED_K}, .bfloat16, 4, 0),
            .norm_conv = mkFactsOff(&.{SUPPORTED_K}, .bfloat16, 5, 0),
            .conv_w = mkFactsOff(&.{ SUPPORTED_K, K_SIZE }, .bfloat16, 6, 0),
            .prev_state = null,
            .prev_out = null,
            .prev_inj = null,
            .out = mkFactsOff(&.{ 1, bad_s, SUPPORTED_K }, .bfloat16, 7, 0),
            .new_state = mkFactsOff(&.{ 1, STATE_LEN, SUPPORTED_K }, .bfloat16, 8, 0),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&PLE_GATE_NORM_CONV_ADD_V2_CONTRACT, .metal, &fb, .{}));
    }

    {
        const fh: op_contract.Facts(PleGateNormConvAddV2Arg) = .init(.{
            .j_out = mkFactsOff(&.{ 1, 64, JOINED_COLS }, .bfloat16, 1, 0),
            .stream_in = mkFactsOff(&.{ 1, 64, SUPPORTED_K }, .bfloat16, 2, 0),
            .norm_key = mkFactsOff(&.{SUPPORTED_K}, .bfloat16, 3, 0),
            .norm_query = mkFactsOff(&.{SUPPORTED_K}, .bfloat16, 4, 0),
            .norm_conv = mkFactsOff(&.{SUPPORTED_K}, .bfloat16, 5, 0),
            .conv_w = mkFactsOff(&.{ SUPPORTED_K, K_SIZE }, .bfloat16, 6, 0),
            .prev_state = null,
            .prev_out = mkFactsOff(&.{ 1, 64, SUPPORTED_HIDDEN }, .bfloat16, 9, 0),
            .prev_inj = null,
            .out = mkFactsOff(&.{ 1, 64, SUPPORTED_K }, .bfloat16, 7, 0),
            .new_state = mkFactsOff(&.{ 1, STATE_LEN, SUPPORTED_K }, .bfloat16, 8, 0),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&PLE_GATE_NORM_CONV_ADD_V2_CONTRACT, .metal, &fh, .{}));
    }

    // prev_state refusal cases: bad shape, wrong dtype, misaligned offset, aliasing new_state or out.
    const bad_prev_cases = [_]struct { f: op_contract.ArgFacts, err: op_contract.Error }{
        .{ .f = mkFactsOff(&.{ 1, STATE_LEN - 1, SUPPORTED_K }, .bfloat16, 11, 0), .err = error.InvalidShape },
        .{ .f = mkFactsOff(&.{ 1, STATE_LEN, SUPPORTED_K / 2 }, .bfloat16, 11, 0), .err = error.InvalidShape },
        .{ .f = mkFactsOff(&.{ 1, STATE_LEN, SUPPORTED_K }, .float32, 11, 0), .err = error.InvalidDType },
        .{ .f = mkFactsOff(&.{ 1, STATE_LEN, SUPPORTED_K }, .bfloat16, 11, 2), .err = error.InvalidShape },
        .{ .f = mkFactsOff(&.{ 1, STATE_LEN, SUPPORTED_K }, .bfloat16, 8, 0), .err = error.InvalidShape }, // aliases new_state
        .{ .f = mkFactsOff(&.{ 1, STATE_LEN, SUPPORTED_K }, .bfloat16, 7, 0), .err = error.InvalidShape }, // aliases out
    };
    for (bad_prev_cases) |bad| {
        const fp: op_contract.Facts(PleGateNormConvAddV2Arg) = .init(.{
            .j_out = mkFactsOff(&.{ 1, 64, JOINED_COLS }, .bfloat16, 1, 0),
            .stream_in = mkFactsOff(&.{ 1, 64, SUPPORTED_K }, .bfloat16, 2, 0),
            .norm_key = mkFactsOff(&.{SUPPORTED_K}, .bfloat16, 3, 0),
            .norm_query = mkFactsOff(&.{SUPPORTED_K}, .bfloat16, 4, 0),
            .norm_conv = mkFactsOff(&.{SUPPORTED_K}, .bfloat16, 5, 0),
            .conv_w = mkFactsOff(&.{ SUPPORTED_K, K_SIZE }, .bfloat16, 6, 0),
            .prev_state = bad.f,
            .prev_out = null,
            .prev_inj = null,
            .out = mkFactsOff(&.{ 1, 64, SUPPORTED_K }, .bfloat16, 7, 0),
            .new_state = mkFactsOff(&.{ 1, STATE_LEN, SUPPORTED_K }, .bfloat16, 8, 0),
        });
        try std.testing.expectError(bad.err, op_contract.validate(&PLE_GATE_NORM_CONV_ADD_V2_CONTRACT, .metal, &fp, .{}));
    }
}

test "hc ple host: WithPso rejects mismatched kernel_id across all 3 PLE dispatchers" {
    var bad_pso: qs.Pipeline = undefined;
    bad_pso.max_tg_threads = 1024;
    bad_pso.simd_width = SIMD_WIDTH;
    bad_pso.kernel_id = op_contract.kernelId("qs_fus__wrong_kernel");
    var dummy_enc: qs.Encoder = undefined;

    const s1: PleGateNormJoinedSpec = undefined;
    try std.testing.expectError(error.UnvalidatedDispatch, encodePleGateNormJoinedWithPso(&dummy_enc, bad_pso, s1));

    var s2: PleDilatedConvAddSpec = undefined;
    s2.prev_state = null;
    try std.testing.expectError(error.UnvalidatedDispatch, encodePleDilatedConvAddWithPso(&dummy_enc, bad_pso, s2));

    var s3: PleGateNormConvAddV2Spec = undefined;
    s3.prev_state = null;
    s3.prev_out = null;
    s3.prev_inj = null;
    try std.testing.expectError(error.UnvalidatedDispatch, encodePleGateNormConvAddV2WithPso(&dummy_enc, bad_pso, s3));
}
