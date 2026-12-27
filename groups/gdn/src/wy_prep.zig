// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `tnx_gdn_wy_prep_prework_fused_v6`
//! (`GdnWyPrepV6Core`, graphs `gdn_wy_prep_v6_{bf16,f32_alog,f32_alog_init}`).
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Whenever any input tensor (`qkv`,
//! `conv_state`, `a_in`, `b_in`, etc.) was written earlier in the same compute encoder, the caller
//! MUST issue `enc.memoryBarrierBuffers()` before calling `encodeWyPrepV6`, and again before
//! `encodeWyStateOutV6Dv8` or any downstream kernel reads `w`, `u`, `a`, `g_cum`, `q_out`, `k_out`,
//! or `conv_out`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const TG_THREADS: u32 = 256;
pub const SUPPORTED_HK: u32 = graphs.SUPPORTED_HK; // 16
pub const SUPPORTED_HV: u32 = graphs.SUPPORTED_HV; // 32
pub const SUPPORTED_DK: u32 = graphs.SUPPORTED_DK; // 128
pub const SUPPORTED_CHUNK_BT: u32 = graphs.SUPPORTED_CHUNK_BT; // 64
pub const MIN_SEQ_LEN: u32 = graphs.SUPPORTED_WY_MIN_SEQ_LEN; // 64 (matches v1 validatePreworkArgsMode)
pub const MAX_BATCH: u32 = graphs.SUPPORTED_WY_MAX_BATCH; // 1
pub const SUPPORTED_QKV_STRIDE: u32 = graphs.SUPPORTED_QKV_STRIDE; // 12288
pub const SUPPORTED_AB_STRIDE: u32 = graphs.SUPPORTED_AB_STRIDE; // 64
pub const SUPPORTED_CONV_DIM: u32 = graphs.SUPPORTED_CONV_DIM; // 8192
pub const SUPPORTED_CONV_TAPS: u32 = graphs.SUPPORTED_CONV_TAPS; // 4
pub const SUPPORTED_CONV_STATE_ROWS: u32 = graphs.SUPPORTED_CONV_STATE_ROWS; // 3

pub const WyPrepSpec = struct {
    /// Joined QKV(Z) `[B, S, 12288]`, BF16, row-contiguous.
    qkv: qs.Tensor,
    /// Optional initial conv state `[B, 3, 8192]`, BF16, row-contiguous (only when `has_conv_init`).
    conv_state: ?qs.Tensor = null,
    /// Depthwise conv weights `[8192, 4]`, BF16, row-contiguous.
    conv_w: qs.Tensor,
    /// Joined AB buffer (or `a_in`) `[B, S, 64]`, BF16, row-contiguous.
    a_in: qs.Tensor,
    /// Joined AB buffer (or `b_in`) `[B, S, 64]`, BF16, row-contiguous (may alias `a_in`).
    b_in: qs.Tensor,
    /// Per-head `A_log` `[32]`, BF16 (main served row) or F32 (warmup rows), row-contiguous.
    a_log: qs.Tensor,
    /// Per-head `dt_bias` `[32]`, BF16, row-contiguous.
    dt_bias: qs.Tensor,
    /// 1-element `q_scale` `[1]`, BF16, row-contiguous.
    q_scale: qs.Tensor,
    /// 1-element `k_scale` `[1]`, BF16, row-contiguous.
    k_scale: qs.Tensor,
    /// Output `W` `[B, HV, n_chunks, 64, 128]`, BF16, row-contiguous.
    w: qs.Tensor,
    /// Output `U` `[B, HV, n_chunks, 64, 128]`, BF16, row-contiguous.
    u: qs.Tensor,
    /// Output `A` `[B, HV, n_chunks, 64, 64]`, BF16, row-contiguous.
    a: qs.Tensor,
    /// Output `g_cum` `[B, HV, n_chunks, 64]`, F32, row-contiguous.
    g_cum: qs.Tensor,
    /// Output `q_out` `[B, n_chunks * 64, HK, 128]`, BF16, row-contiguous.
    q_out: qs.Tensor,
    /// Output `k_out` `[B, n_chunks * 64, HK, 128]`, BF16, row-contiguous.
    k_out: qs.Tensor,
    /// Output trailing conv state `[B, 3, 8192]`, BF16, row-contiguous.
    conv_out: qs.Tensor,
    /// Opt-in exact F32 gate `g = exp(-(exp(a_log) * log1p_exact(exp(a + dt_bias))))` + exact
    /// BF16 sigmoid `beta` (oQ4e prefill; cumulative log-domain decay uses `fast::exp2`).
    /// Defaults to `false` so HINT8/HINT4L callers keep 0-byte AIR parity with existing graphs.
    gate_f32: bool = false,
};

pub const WyPrepArg = enum(u8) {
    qkv,
    conv_state,
    conv_w,
    a_in,
    b_in,
    a_log,
    dt_bias,
    q_scale,
    k_scale,
    w,
    u,
    a,
    g_cum,
    q_out,
    k_out,
    conv_out,
};

pub const WyPrepDims = struct {
    batch: u32,
    seq_len: u32,
    n_chunks: u32,
    a_log_f32: bool,
    has_conv_init: bool,
};

fn validateWyPrepDims(
    facts: *const op_contract.Facts(WyPrepArg),
    _: void,
) op_contract.Error!op_contract.Need(WyPrepArg, WyPrepDims) {
    const qkv = facts.get(.qkv) orelse return error.InvalidShape;
    const cs = facts.get(.conv_state);
    const cw = facts.get(.conv_w) orelse return error.InvalidShape;
    const ai = facts.get(.a_in) orelse return error.InvalidShape;
    const bi = facts.get(.b_in) orelse return error.InvalidShape;
    const al = facts.get(.a_log) orelse return error.InvalidShape;
    const dtb = facts.get(.dt_bias) orelse return error.InvalidShape;
    const qsc = facts.get(.q_scale) orelse return error.InvalidShape;
    const ksc = facts.get(.k_scale) orelse return error.InvalidShape;
    const w = facts.get(.w) orelse return error.InvalidShape;
    const u = facts.get(.u) orelse return error.InvalidShape;
    const a = facts.get(.a) orelse return error.InvalidShape;
    const gc = facts.get(.g_cum) orelse return error.InvalidShape;
    const qo = facts.get(.q_out) orelse return error.InvalidShape;
    const ko = facts.get(.k_out) orelse return error.InvalidShape;
    const co = facts.get(.conv_out) orelse return error.InvalidShape;

    const batch = try op_contract.checkedPosDimU32(qkv.shape[0]);
    if (batch > MAX_BATCH) return error.InvalidShape;
    const seq_len = try op_contract.checkedPosDimU32(qkv.shape[1]);
    if (seq_len < MIN_SEQ_LEN) return error.InvalidShape;
    if (qkv.shape[2] != SUPPORTED_QKV_STRIDE) return error.InvalidShape;
    const n_chunks = common.ceilDiv(seq_len, SUPPORTED_CHUNK_BT);
    if (n_chunks > std.math.maxInt(i32) / SUPPORTED_CHUNK_BT) return error.InvalidShape;
    const s_qk = n_chunks * SUPPORTED_CHUNK_BT;

    const has_conv_init = cs != null;
    const a_log_f32 = al.dtype == .float32;

    if (cs) |csf| {
        if (csf.shape[0] != qkv.shape[0] or csf.shape[1] != SUPPORTED_CONV_STATE_ROWS or csf.shape[2] != SUPPORTED_CONV_DIM) {
            return error.InvalidShape;
        }
    }
    if (cw.shape[0] != SUPPORTED_CONV_DIM or cw.shape[1] != SUPPORTED_CONV_TAPS) return error.InvalidShape;
    if (ai.shape[0] != qkv.shape[0] or ai.shape[1] != qkv.shape[1] or ai.shape[2] != SUPPORTED_AB_STRIDE) return error.InvalidShape;
    if (bi.shape[0] != qkv.shape[0] or bi.shape[1] != qkv.shape[1] or bi.shape[2] != SUPPORTED_AB_STRIDE) return error.InvalidShape;
    if (al.shape[0] != SUPPORTED_HV or dtb.shape[0] != SUPPORTED_HV) return error.InvalidShape;
    if (qsc.shape[0] != 1 or ksc.shape[0] != 1) return error.InvalidShape;

    const nc_i: i32 = @intCast(n_chunks);
    const sqk_i: i32 = @intCast(s_qk);
    if (w.shape[0] != qkv.shape[0] or w.shape[1] != SUPPORTED_HV or w.shape[2] != nc_i or w.shape[3] != SUPPORTED_CHUNK_BT or w.shape[4] != SUPPORTED_DK) return error.InvalidShape;
    if (u.shape[0] != qkv.shape[0] or u.shape[1] != SUPPORTED_HV or u.shape[2] != nc_i or u.shape[3] != SUPPORTED_CHUNK_BT or u.shape[4] != SUPPORTED_DK) return error.InvalidShape;
    if (a.shape[0] != qkv.shape[0] or a.shape[1] != SUPPORTED_HV or a.shape[2] != nc_i or a.shape[3] != SUPPORTED_CHUNK_BT or a.shape[4] != SUPPORTED_CHUNK_BT) return error.InvalidShape;
    if (gc.shape[0] != qkv.shape[0] or gc.shape[1] != SUPPORTED_HV or gc.shape[2] != nc_i or gc.shape[3] != SUPPORTED_CHUNK_BT) return error.InvalidShape;
    if (qo.shape[0] != qkv.shape[0] or qo.shape[1] != sqk_i or qo.shape[2] != SUPPORTED_HK or qo.shape[3] != SUPPORTED_DK) return error.InvalidShape;
    if (ko.shape[0] != qkv.shape[0] or ko.shape[1] != sqk_i or ko.shape[2] != SUPPORTED_HK or ko.shape[3] != SUPPORTED_DK) return error.InvalidShape;
    if (co.shape[0] != qkv.shape[0] or co.shape[1] != SUPPORTED_CONV_STATE_ROWS or co.shape[2] != SUPPORTED_CONV_DIM) return error.InvalidShape;

    const bs = try op_contract.checkedMulU64(batch, seq_len);
    const b_hv_nc = try op_contract.checkedMulU64(try op_contract.checkedMulU64(batch, SUPPORTED_HV), n_chunks);
    const b_sqk = try op_contract.checkedMulU64(batch, s_qk);
    const conv_elems = try op_contract.checkedMulU64(batch, @as(u64, SUPPORTED_CONV_STATE_ROWS) * SUPPORTED_CONV_DIM);

    return .{
        .dims = .{
            .batch = batch,
            .seq_len = seq_len,
            .n_chunks = n_chunks,
            .a_log_f32 = a_log_f32,
            .has_conv_init = has_conv_init,
        },
        .elems = .init(.{
            .qkv = try op_contract.checkedMulU64(bs, SUPPORTED_QKV_STRIDE),
            .conv_state = if (has_conv_init) conv_elems else 0,
            .conv_w = @as(u64, SUPPORTED_CONV_DIM) * SUPPORTED_CONV_TAPS,
            .a_in = try op_contract.checkedMulU64(bs, SUPPORTED_AB_STRIDE),
            .b_in = try op_contract.checkedMulU64(bs, SUPPORTED_AB_STRIDE),
            .a_log = SUPPORTED_HV,
            .dt_bias = SUPPORTED_HV,
            .q_scale = 1,
            .k_scale = 1,
            .w = try op_contract.checkedMulU64(b_hv_nc, @as(u64, SUPPORTED_CHUNK_BT) * SUPPORTED_DK),
            .u = try op_contract.checkedMulU64(b_hv_nc, @as(u64, SUPPORTED_CHUNK_BT) * SUPPORTED_DK),
            .a = try op_contract.checkedMulU64(b_hv_nc, @as(u64, SUPPORTED_CHUNK_BT) * SUPPORTED_CHUNK_BT),
            .g_cum = try op_contract.checkedMulU64(b_hv_nc, SUPPORTED_CHUNK_BT),
            .q_out = try op_contract.checkedMulU64(b_sqk, @as(u64, SUPPORTED_HK) * SUPPORTED_DK),
            .k_out = try op_contract.checkedMulU64(b_sqk, @as(u64, SUPPORTED_HK) * SUPPORTED_DK),
            .conv_out = conv_elems,
        }),
    };
}

fn roArg(comptime rank: op_contract.Rank, comptime dts: op_contract.DTypeSet, comptime req: bool) op_contract.ArgContract(common.Route) {
    return .{
        .role = .buffer_ro,
        .required = req,
        .rank = rank,
        .dtypes = dts,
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

const DT_BF16_OR_F32: op_contract.DTypeSet = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32 });

/// Fail-closed contract for `gdn_wy_prep_v6_{bf16,f32_alog,f32_alog_init}`.
/// Enforces `batch == 1` and `seq_len >= MIN_SEQ_LEN` (64, matching v1 `validatePreworkArgsMode`).
/// Caller MUST issue `enc.memoryBarrierBuffers()` before calling `encodeWyPrepV6` whenever any
/// input tensor was written earlier in the same compute encoder, and again before downstream reads.
pub const WY_PREP_CONTRACT: op_contract.OpContract(WyPrepArg, common.Route, void, WyPrepDims) = .{
    .args = .init(.{
        .qkv = roArg(op_contract.Rank.exact(3), op_contract.DTypeSet.only(.bfloat16), true),
        .conv_state = roArg(op_contract.Rank.exact(3), op_contract.DTypeSet.only(.bfloat16), false),
        .conv_w = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.bfloat16), true),
        .a_in = roArg(op_contract.Rank.exact(3), op_contract.DTypeSet.only(.bfloat16), true),
        .b_in = roArg(op_contract.Rank.exact(3), op_contract.DTypeSet.only(.bfloat16), true),
        .a_log = roArg(op_contract.Rank.exact(1), DT_BF16_OR_F32, true),
        .dt_bias = roArg(op_contract.Rank.exact(1), op_contract.DTypeSet.only(.bfloat16), true),
        .q_scale = roArg(op_contract.Rank.exact(1), op_contract.DTypeSet.only(.bfloat16), true),
        .k_scale = roArg(op_contract.Rank.exact(1), op_contract.DTypeSet.only(.bfloat16), true),
        .w = woArg(op_contract.Rank.exact(5), .bfloat16),
        .u = woArg(op_contract.Rank.exact(5), .bfloat16),
        .a = woArg(op_contract.Rank.exact(5), .bfloat16),
        .g_cum = woArg(op_contract.Rank.exact(4), .float32),
        .q_out = woArg(op_contract.Rank.exact(4), .bfloat16),
        .k_out = woArg(op_contract.Rank.exact(4), .bfloat16),
        .conv_out = woArg(op_contract.Rank.exact(3), .bfloat16),
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.gdn_wy_prep_v6_bf16_metal_fn,
            fusion_gen.gdn_wy_prep_v6_bf16_init_metal_fn,
            fusion_gen.gdn_wy_prep_v6_f32_alog_metal_fn,
            fusion_gen.gdn_wy_prep_v6_f32_alog_init_metal_fn,
            fusion_gen.gdn_wy_prep_v6_bf16_f32_gate_metal_fn,
            fusion_gen.gdn_wy_prep_v6_bf16_init_f32_gate_metal_fn,
            fusion_gen.gdn_wy_prep_v6_f32_alog_f32_gate_metal_fn,
            fusion_gen.gdn_wy_prep_v6_f32_alog_init_f32_gate_metal_fn,
        },
    }),
    .dims = validateWyPrepDims,
};

/// Encodes `gdn_wy_prep_v6_{bf16,f32_alog,f32_alog_init}` on a caller-owned `qs.Encoder`.
/// Caller MUST issue `enc.memoryBarrierBuffers()` before this call whenever any input tensor was
/// produced earlier in the same compute encoder, and again before `encodeWyStateOutV6Dv8` or any
/// downstream kernel reads `w`, `u`, `a`, `g_cum`, `q_out`, `k_out`, or `conv_out`.
pub fn encodeWyPrepV6(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: WyPrepSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    var facts: op_contract.Facts(WyPrepArg) = .init(.{
        .qkv = spec.qkv.facts(),
        .conv_state = if (spec.conv_state) |cs| cs.facts() else null,
        .conv_w = spec.conv_w.facts(),
        .a_in = spec.a_in.facts(),
        .b_in = spec.b_in.facts(),
        .a_log = spec.a_log.facts(),
        .dt_bias = spec.dt_bias.facts(),
        .q_scale = spec.q_scale.facts(),
        .k_scale = spec.k_scale.facts(),
        .w = spec.w.facts(),
        .u = spec.u.facts(),
        .a = spec.a.facts(),
        .g_cum = spec.g_cum.facts(),
        .q_out = spec.q_out.facts(),
        .k_out = spec.k_out.facts(),
        .conv_out = spec.conv_out.facts(),
    });
    const v = try op_contract.validate(&WY_PREP_CONTRACT, .metal, &facts, {});
    const bundle: qs.KernelBundle = if (spec.gate_f32) (if (!v.dims.a_log_f32 and !v.dims.has_conv_init) .{
        .fn_name_z = fusion_gen.gdn_wy_prep_v6_bf16_f32_gate_metal_fn,
        .msl_source = fusion_gen.gdn_wy_prep_v6_bf16_f32_gate_metal_msl,
        .math_mode = fusion_gen.gdn_wy_prep_v6_bf16_f32_gate_metal_math_mode,
    } else if (!v.dims.a_log_f32 and v.dims.has_conv_init) .{
        .fn_name_z = fusion_gen.gdn_wy_prep_v6_bf16_init_f32_gate_metal_fn,
        .msl_source = fusion_gen.gdn_wy_prep_v6_bf16_init_f32_gate_metal_msl,
        .math_mode = fusion_gen.gdn_wy_prep_v6_bf16_init_f32_gate_metal_math_mode,
    } else if (!v.dims.has_conv_init) .{
        .fn_name_z = fusion_gen.gdn_wy_prep_v6_f32_alog_f32_gate_metal_fn,
        .msl_source = fusion_gen.gdn_wy_prep_v6_f32_alog_f32_gate_metal_msl,
        .math_mode = fusion_gen.gdn_wy_prep_v6_f32_alog_f32_gate_metal_math_mode,
    } else .{
        .fn_name_z = fusion_gen.gdn_wy_prep_v6_f32_alog_init_f32_gate_metal_fn,
        .msl_source = fusion_gen.gdn_wy_prep_v6_f32_alog_init_f32_gate_metal_msl,
        .math_mode = fusion_gen.gdn_wy_prep_v6_f32_alog_init_f32_gate_metal_math_mode,
    }) else if (!v.dims.a_log_f32 and !v.dims.has_conv_init) .{
        .fn_name_z = fusion_gen.gdn_wy_prep_v6_bf16_metal_fn,
        .msl_source = fusion_gen.gdn_wy_prep_v6_bf16_metal_msl,
        .math_mode = fusion_gen.gdn_wy_prep_v6_bf16_metal_math_mode,
    } else if (!v.dims.a_log_f32 and v.dims.has_conv_init) .{
        .fn_name_z = fusion_gen.gdn_wy_prep_v6_bf16_init_metal_fn,
        .msl_source = fusion_gen.gdn_wy_prep_v6_bf16_init_metal_msl,
        .math_mode = fusion_gen.gdn_wy_prep_v6_bf16_init_metal_math_mode,
    } else if (!v.dims.has_conv_init) .{
        .fn_name_z = fusion_gen.gdn_wy_prep_v6_f32_alog_metal_fn,
        .msl_source = fusion_gen.gdn_wy_prep_v6_f32_alog_metal_msl,
        .math_mode = fusion_gen.gdn_wy_prep_v6_f32_alog_metal_math_mode,
    } else .{
        .fn_name_z = fusion_gen.gdn_wy_prep_v6_f32_alog_init_metal_fn,
        .msl_source = fusion_gen.gdn_wy_prep_v6_f32_alog_init_metal_msl,
        .math_mode = fusion_gen.gdn_wy_prep_v6_f32_alog_init_metal_math_mode,
    };
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = graphs.WY_PREP_SMEM_BYTES,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < TG_THREADS) return error.OccupancyFloorFailed;

    const p: graphs.WyPrepParams = .{ .seq_len = v.dims.seq_len };
    const grid: [3]u32 = .{ SUPPORTED_HK, v.dims.n_chunks, v.dims.batch };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    if (v.dims.has_conv_init) {
        const root = graphs.graph_gdn_wy_prep_v6_f32_alog_init.single;
        try enc.setTensorReadOnly(spec.qkv, comptime common.bufSlot(root, "qkv"));
        try enc.setTensorReadOnly(spec.conv_state.?, comptime common.bufSlot(root, "conv_state"));
        try enc.setTensorReadOnly(spec.conv_w, comptime common.bufSlot(root, "conv_w"));
        try enc.setTensorReadOnly(spec.a_in, comptime common.bufSlot(root, "a_in"));
        try enc.setTensorReadOnly(spec.b_in, comptime common.bufSlot(root, "b_in"));
        try enc.setTensorReadOnly(spec.a_log, comptime common.bufSlot(root, "a_log"));
        try enc.setTensorReadOnly(spec.dt_bias, comptime common.bufSlot(root, "dt_bias"));
        try enc.setTensorReadOnly(spec.q_scale, comptime common.bufSlot(root, "q_scale"));
        try enc.setTensorReadOnly(spec.k_scale, comptime common.bufSlot(root, "k_scale"));
        try enc.setTensor(spec.w, comptime common.bufSlot(root, "w"));
        try enc.setTensor(spec.u, comptime common.bufSlot(root, "u"));
        try enc.setTensor(spec.a, comptime common.bufSlot(root, "a"));
        try enc.setTensor(spec.g_cum, comptime common.bufSlot(root, "g_cum"));
        try enc.setTensor(spec.q_out, comptime common.bufSlot(root, "q_out"));
        try enc.setTensor(spec.k_out, comptime common.bufSlot(root, "k_out"));
        try enc.setTensor(spec.conv_out, comptime common.bufSlot(root, "conv_out"));
        try enc.setValue(graphs.WyPrepParams, &p, comptime common.paramsSlot(root));
    } else {
        const root = graphs.graph_gdn_wy_prep_v6_bf16.single;
        try enc.setTensorReadOnly(spec.qkv, comptime common.bufSlot(root, "qkv"));
        try enc.setTensorReadOnly(spec.conv_w, comptime common.bufSlot(root, "conv_w"));
        try enc.setTensorReadOnly(spec.a_in, comptime common.bufSlot(root, "a_in"));
        try enc.setTensorReadOnly(spec.b_in, comptime common.bufSlot(root, "b_in"));
        try enc.setTensorReadOnly(spec.a_log, comptime common.bufSlot(root, "a_log"));
        try enc.setTensorReadOnly(spec.dt_bias, comptime common.bufSlot(root, "dt_bias"));
        try enc.setTensorReadOnly(spec.q_scale, comptime common.bufSlot(root, "q_scale"));
        try enc.setTensorReadOnly(spec.k_scale, comptime common.bufSlot(root, "k_scale"));
        try enc.setTensor(spec.w, comptime common.bufSlot(root, "w"));
        try enc.setTensor(spec.u, comptime common.bufSlot(root, "u"));
        try enc.setTensor(spec.a, comptime common.bufSlot(root, "a"));
        try enc.setTensor(spec.g_cum, comptime common.bufSlot(root, "g_cum"));
        try enc.setTensor(spec.q_out, comptime common.bufSlot(root, "q_out"));
        try enc.setTensor(spec.k_out, comptime common.bufSlot(root, "k_out"));
        try enc.setTensor(spec.conv_out, comptime common.bufSlot(root, "conv_out"));
        try enc.setValue(graphs.WyPrepParams, &p, comptime common.paramsSlot(root));
    }
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = common.graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

test "gdn/wy_prep: comptime ABI slots and fail-closed contract" {
    const r0 = graphs.graph_gdn_wy_prep_v6_bf16.single;
    const r1 = graphs.graph_gdn_wy_prep_v6_f32_alog.single;
    const r2 = graphs.graph_gdn_wy_prep_v6_bf16_init.single;
    const r3 = graphs.graph_gdn_wy_prep_v6_f32_alog_init.single;
    const r4 = graphs.graph_gdn_wy_prep_v6_bf16_f32_gate.single;
    const r5 = graphs.graph_gdn_wy_prep_v6_f32_alog_f32_gate.single;
    const r6 = graphs.graph_gdn_wy_prep_v6_bf16_init_f32_gate.single;
    const r7 = graphs.graph_gdn_wy_prep_v6_f32_alog_init_f32_gate.single;
    inline for (.{ r0, r1, r4, r5 }) |root| {
        try std.testing.expectEqual(@as(u32, 0), comptime common.bufSlot(root, "qkv"));
        try std.testing.expectEqual(@as(u32, 1), comptime common.bufSlot(root, "conv_w"));
        try std.testing.expectEqual(@as(u32, 2), comptime common.bufSlot(root, "a_in"));
        try std.testing.expectEqual(@as(u32, 3), comptime common.bufSlot(root, "b_in"));
        try std.testing.expectEqual(@as(u32, 4), comptime common.bufSlot(root, "a_log"));
        try std.testing.expectEqual(@as(u32, 5), comptime common.bufSlot(root, "dt_bias"));
        try std.testing.expectEqual(@as(u32, 6), comptime common.bufSlot(root, "q_scale"));
        try std.testing.expectEqual(@as(u32, 7), comptime common.bufSlot(root, "k_scale"));
        try std.testing.expectEqual(@as(u32, 8), comptime common.bufSlot(root, "w"));
        try std.testing.expectEqual(@as(u32, 9), comptime common.bufSlot(root, "u"));
        try std.testing.expectEqual(@as(u32, 10), comptime common.bufSlot(root, "a"));
        try std.testing.expectEqual(@as(u32, 11), comptime common.bufSlot(root, "g_cum"));
        try std.testing.expectEqual(@as(u32, 12), comptime common.bufSlot(root, "q_out"));
        try std.testing.expectEqual(@as(u32, 13), comptime common.bufSlot(root, "k_out"));
        try std.testing.expectEqual(@as(u32, 14), comptime common.bufSlot(root, "conv_out"));
        try std.testing.expectEqual(@as(u32, 15), comptime common.paramsSlot(root));
    }
    inline for (.{ r2, r3, r6, r7 }) |root| {
        try std.testing.expectEqual(@as(u32, 1), comptime common.bufSlot(root, "conv_state"));
        try std.testing.expectEqual(@as(u32, 15), comptime common.bufSlot(root, "conv_out"));
        try std.testing.expectEqual(@as(u32, 16), comptime common.paramsSlot(root));
    }
    try std.testing.expectEqual(@as(usize, 8), WY_PREP_CONTRACT.kernels.get(.metal).len);

    const ok: op_contract.Facts(WyPrepArg) = .init(.{
        .qkv = common.makeFakeFacts(&.{ 1, 1279, 12288 }, .bfloat16, 1),
        .conv_state = null,
        .conv_w = common.makeFakeFacts(&.{ 8192, 4 }, .bfloat16, 2),
        .a_in = common.makeFakeFacts(&.{ 1, 1279, 64 }, .bfloat16, 3),
        .b_in = common.makeFakeFacts(&.{ 1, 1279, 64 }, .bfloat16, 3),
        .a_log = common.makeFakeFacts(&.{32}, .bfloat16, 4),
        .dt_bias = common.makeFakeFacts(&.{32}, .bfloat16, 5),
        .q_scale = common.makeFakeFacts(&.{1}, .bfloat16, 6),
        .k_scale = common.makeFakeFacts(&.{1}, .bfloat16, 7),
        .w = common.makeFakeFacts(&.{ 1, 32, 20, 64, 128 }, .bfloat16, 8),
        .u = common.makeFakeFacts(&.{ 1, 32, 20, 64, 128 }, .bfloat16, 9),
        .a = common.makeFakeFacts(&.{ 1, 32, 20, 64, 64 }, .bfloat16, 10),
        .g_cum = common.makeFakeFacts(&.{ 1, 32, 20, 64 }, .float32, 11),
        .q_out = common.makeFakeFacts(&.{ 1, 1280, 16, 128 }, .bfloat16, 12),
        .k_out = common.makeFakeFacts(&.{ 1, 1280, 16, 128 }, .bfloat16, 13),
        .conv_out = common.makeFakeFacts(&.{ 1, 3, 8192 }, .bfloat16, 14),
    });
    const v = try op_contract.validate(&WY_PREP_CONTRACT, .metal, &ok, {});
    try std.testing.expectEqual(@as(u32, 20), v.dims.n_chunks);
    try std.testing.expect(!v.dims.a_log_f32);
    try std.testing.expect(!v.dims.has_conv_init);

    // BF16 a_log + conv_state init validates cleanly.
    var bf_init = ok;
    bf_init.set(.conv_state, common.makeFakeFacts(&.{ MAX_BATCH, SUPPORTED_CONV_STATE_ROWS, SUPPORTED_CONV_DIM }, .bfloat16, 99));
    const v_bf_init = try op_contract.validate(&WY_PREP_CONTRACT, .metal, &bf_init, {});
    try std.testing.expect(!v_bf_init.dims.a_log_f32 and v_bf_init.dims.has_conv_init);

    // Refuses seq_len < 64 (v1 validatePreworkArgsMode floor; S < 3 leaves conv_out rows unwritten).
    inline for (.{ 1, 2, 63 }) |bad_s| {
        var short_seq = ok;
        short_seq.set(.qkv, common.makeFakeFacts(&.{ 1, bad_s, 12288 }, .bfloat16, 1));
        short_seq.set(.a_in, common.makeFakeFacts(&.{ 1, bad_s, 64 }, .bfloat16, 3));
        short_seq.set(.b_in, common.makeFakeFacts(&.{ 1, bad_s, 64 }, .bfloat16, 3));
        short_seq.set(.w, common.makeFakeFacts(&.{ 1, 32, 1, 64, 128 }, .bfloat16, 8));
        short_seq.set(.u, common.makeFakeFacts(&.{ 1, 32, 1, 64, 128 }, .bfloat16, 9));
        short_seq.set(.a, common.makeFakeFacts(&.{ 1, 32, 1, 64, 64 }, .bfloat16, 10));
        short_seq.set(.g_cum, common.makeFakeFacts(&.{ 1, 32, 1, 64 }, .float32, 11));
        short_seq.set(.q_out, common.makeFakeFacts(&.{ 1, 64, 16, 128 }, .bfloat16, 12));
        short_seq.set(.k_out, common.makeFakeFacts(&.{ 1, 64, 16, 128 }, .bfloat16, 13));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&WY_PREP_CONTRACT, .metal, &short_seq, {}));
    }

    // Accepts seq_len == 64 (exact floor).
    var s64 = ok;
    s64.set(.qkv, common.makeFakeFacts(&.{ 1, 64, 12288 }, .bfloat16, 1));
    s64.set(.a_in, common.makeFakeFacts(&.{ 1, 64, 64 }, .bfloat16, 3));
    s64.set(.b_in, common.makeFakeFacts(&.{ 1, 64, 64 }, .bfloat16, 3));
    s64.set(.w, common.makeFakeFacts(&.{ 1, 32, 1, 64, 128 }, .bfloat16, 8));
    s64.set(.u, common.makeFakeFacts(&.{ 1, 32, 1, 64, 128 }, .bfloat16, 9));
    s64.set(.a, common.makeFakeFacts(&.{ 1, 32, 1, 64, 64 }, .bfloat16, 10));
    s64.set(.g_cum, common.makeFakeFacts(&.{ 1, 32, 1, 64 }, .float32, 11));
    s64.set(.q_out, common.makeFakeFacts(&.{ 1, 64, 16, 128 }, .bfloat16, 12));
    s64.set(.k_out, common.makeFakeFacts(&.{ 1, 64, 16, 128 }, .bfloat16, 13));
    _ = try op_contract.validate(&WY_PREP_CONTRACT, .metal, &s64, {});

    // Refuses batch > 1 (gate-verified domain is B == 1).
    var b2 = s64;
    b2.set(.qkv, common.makeFakeFacts(&.{ 2, 64, 12288 }, .bfloat16, 1));
    b2.set(.a_in, common.makeFakeFacts(&.{ 2, 64, 64 }, .bfloat16, 3));
    b2.set(.b_in, common.makeFakeFacts(&.{ 2, 64, 64 }, .bfloat16, 3));
    b2.set(.w, common.makeFakeFacts(&.{ 2, 32, 1, 64, 128 }, .bfloat16, 8));
    b2.set(.u, common.makeFakeFacts(&.{ 2, 32, 1, 64, 128 }, .bfloat16, 9));
    b2.set(.a, common.makeFakeFacts(&.{ 2, 32, 1, 64, 64 }, .bfloat16, 10));
    b2.set(.g_cum, common.makeFakeFacts(&.{ 2, 32, 1, 64 }, .float32, 11));
    b2.set(.q_out, common.makeFakeFacts(&.{ 2, 64, 16, 128 }, .bfloat16, 12));
    b2.set(.k_out, common.makeFakeFacts(&.{ 2, 64, 16, 128 }, .bfloat16, 13));
    b2.set(.conv_out, common.makeFakeFacts(&.{ 2, 3, 8192 }, .bfloat16, 14));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&WY_PREP_CONTRACT, .metal, &b2, {}));

    // Refuses unsupported a_log dtype (float16) and wrong qkv stride.
    var bad_alog = ok;
    bad_alog.set(.a_log, common.makeFakeFacts(&.{32}, .float16, 4));
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&WY_PREP_CONTRACT, .metal, &bad_alog, {}));

    var bad_stride = ok;
    bad_stride.set(.qkv, common.makeFakeFacts(&.{ 1, 1279, 8192 }, .bfloat16, 1));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&WY_PREP_CONTRACT, .metal, &bad_stride, {}));
}
