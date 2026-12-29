// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `tnx_gdn_wy_state_out_fused_v6_dv8_smem`
//! (`GdnWyStateOutV6Dv8Core`, 5 graphs covering all served `(StT, S_OUT_T, HAS_SSM_INIT)` rows).
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Whenever `q`, `k`, `w`, `u`, `a`,
//! `g_cum`, or `state_in` was written earlier in the same compute encoder (typically by
//! `encodeWyPrepV6`), the caller MUST issue `enc.memoryBarrierBuffers()` before calling
//! `encodeWyStateOutV6Dv8`, and again before `encodeNormGateQuantPrefill` or any downstream
//! kernel reads `y` or `state_out`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const TG_THREADS: u32 = graphs.SUPPORTED_SERIAL_NSG * SIMD_WIDTH; // 128 (SERIAL_NSG = 4)
pub const SUPPORTED_HK: u32 = graphs.SUPPORTED_HK; // 16
pub const SUPPORTED_HV: u32 = graphs.SUPPORTED_HV; // 32
pub const SUPPORTED_DK: u32 = graphs.SUPPORTED_DK; // 128
pub const SUPPORTED_DV: u32 = graphs.SUPPORTED_DV; // 128
pub const SUPPORTED_CHUNK_BT: u32 = graphs.SUPPORTED_CHUNK_BT; // 64
pub const MIN_SEQ_LEN: u32 = graphs.SUPPORTED_WY_MIN_SEQ_LEN; // 64
pub const MAX_BATCH: u32 = graphs.SUPPORTED_WY_MAX_BATCH; // 1
pub const SUPPORTED_DV_SPLIT: u32 = graphs.SUPPORTED_DV_SPLIT; // 8

pub const WyStateOutSpec = struct {
    /// Prework `q` `[B, n_chunks * 64, HK, 128]`, BF16, row-contiguous.
    q: qs.Tensor,
    /// Prework `k` `[B, n_chunks * 64, HK, 128]`, BF16, row-contiguous.
    k: qs.Tensor,
    /// WY `W` `[B, HV, n_chunks, 64, 128]`, BF16, row-contiguous.
    w: qs.Tensor,
    /// WY `U` `[B, HV, n_chunks, 64, 128]`, BF16, row-contiguous.
    u: qs.Tensor,
    /// Causal `A` `[B, HV, n_chunks, 64, 64]`, BF16, row-contiguous.
    a: qs.Tensor,
    /// Cumulative decay `g_cum` `[B, HV, n_chunks, 64]`, F32, row-contiguous.
    g_cum: qs.Tensor,
    /// Optional initial SSM state `[B, HV, 128, 128]`, matching `state_out.dtype` (`null` -> zero init).
    state_in: ?qs.Tensor = null,
    /// Output `y` `[B, seq_len, HV, 128]`, BF16, row-contiguous, non-aliasing.
    y: qs.Tensor,
    /// Final SSM state `[B, HV, 128, 128]`, BF16 or F32, row-contiguous, non-aliasing.
    state_out: qs.Tensor,
};

pub const WyStateOutArg = enum(u8) { q, k, w, u, a, g_cum, state_in, y, state_out };

pub const WyStateOutDims = struct {
    batch: u32,
    n_chunks: u32,
    seq_len: u32,
    state_f32: bool,
    s_out_tail: bool,
    has_ssm_init: bool,
};

fn validateWyStateOutDims(
    facts: *const op_contract.Facts(WyStateOutArg),
    _: void,
) op_contract.Error!op_contract.Need(WyStateOutArg, WyStateOutDims) {
    const q = facts.get(.q) orelse return error.InvalidShape;
    const k = facts.get(.k) orelse return error.InvalidShape;
    const w = facts.get(.w) orelse return error.InvalidShape;
    const u = facts.get(.u) orelse return error.InvalidShape;
    const a = facts.get(.a) orelse return error.InvalidShape;
    const gc = facts.get(.g_cum) orelse return error.InvalidShape;
    const si = facts.get(.state_in);
    const y = facts.get(.y) orelse return error.InvalidShape;
    const so = facts.get(.state_out) orelse return error.InvalidShape;

    const batch = try op_contract.checkedPosDimU32(gc.shape[0]);
    if (batch > MAX_BATCH) return error.InvalidShape;
    if (gc.shape[1] != SUPPORTED_HV or gc.shape[3] != SUPPORTED_CHUNK_BT) return error.InvalidShape;
    const n_chunks = try op_contract.checkedPosDimU32(gc.shape[2]);
    if (n_chunks > std.math.maxInt(i32) / SUPPORTED_CHUNK_BT) return error.InvalidShape;
    const s_qk = n_chunks * SUPPORTED_CHUNK_BT;
    const seq_len = try op_contract.checkedPosDimU32(y.shape[1]);
    if (seq_len < MIN_SEQ_LEN or seq_len > s_qk or seq_len + SUPPORTED_CHUNK_BT <= s_qk) return error.InvalidShape;

    const state_f32 = so.dtype == .float32;
    const s_out_tail = (seq_len % SUPPORTED_CHUNK_BT) != 0;
    const has_ssm_init = si != null;

    if (si) |sif| {
        if (sif.dtype != so.dtype) return error.InvalidDType;
        if (sif.shape[0] != gc.shape[0] or sif.shape[1] != SUPPORTED_HV or sif.shape[2] != SUPPORTED_DV or sif.shape[3] != SUPPORTED_DK) {
            return error.InvalidShape;
        }
    }
    const sqk_i: i32 = @intCast(s_qk);
    if (q.shape[0] != gc.shape[0] or q.shape[1] != sqk_i or q.shape[2] != SUPPORTED_HK or q.shape[3] != SUPPORTED_DK) return error.InvalidShape;
    if (k.shape[0] != gc.shape[0] or k.shape[1] != sqk_i or k.shape[2] != SUPPORTED_HK or k.shape[3] != SUPPORTED_DK) return error.InvalidShape;
    if (w.shape[0] != gc.shape[0] or w.shape[1] != SUPPORTED_HV or w.shape[2] != gc.shape[2] or w.shape[3] != SUPPORTED_CHUNK_BT or w.shape[4] != SUPPORTED_DK) return error.InvalidShape;
    if (u.shape[0] != gc.shape[0] or u.shape[1] != SUPPORTED_HV or u.shape[2] != gc.shape[2] or u.shape[3] != SUPPORTED_CHUNK_BT or u.shape[4] != SUPPORTED_DK) return error.InvalidShape;
    if (a.shape[0] != gc.shape[0] or a.shape[1] != SUPPORTED_HV or a.shape[2] != gc.shape[2] or a.shape[3] != SUPPORTED_CHUNK_BT or a.shape[4] != SUPPORTED_CHUNK_BT) return error.InvalidShape;
    if (y.shape[0] != gc.shape[0] or y.shape[2] != SUPPORTED_HV or y.shape[3] != SUPPORTED_DV) return error.InvalidShape;
    if (so.shape[0] != gc.shape[0] or so.shape[1] != SUPPORTED_HV or so.shape[2] != SUPPORTED_DV or so.shape[3] != SUPPORTED_DK) return error.InvalidShape;

    const b_sqk = try op_contract.checkedMulU64(batch, s_qk);
    const b_hv_nc = try op_contract.checkedMulU64(try op_contract.checkedMulU64(batch, SUPPORTED_HV), n_chunks);
    const st_elems = try op_contract.checkedMulU64(batch, @as(u64, SUPPORTED_HV) * SUPPORTED_DV * SUPPORTED_DK);
    const y_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(batch, seq_len), @as(u64, SUPPORTED_HV) * SUPPORTED_DV);

    return .{
        .dims = .{
            .batch = batch,
            .n_chunks = n_chunks,
            .seq_len = seq_len,
            .state_f32 = state_f32,
            .s_out_tail = s_out_tail,
            .has_ssm_init = has_ssm_init,
        },
        .elems = .init(.{
            .q = try op_contract.checkedMulU64(b_sqk, @as(u64, SUPPORTED_HK) * SUPPORTED_DK),
            .k = try op_contract.checkedMulU64(b_sqk, @as(u64, SUPPORTED_HK) * SUPPORTED_DK),
            .w = try op_contract.checkedMulU64(b_hv_nc, @as(u64, SUPPORTED_CHUNK_BT) * SUPPORTED_DK),
            .u = try op_contract.checkedMulU64(b_hv_nc, @as(u64, SUPPORTED_CHUNK_BT) * SUPPORTED_DK),
            .a = try op_contract.checkedMulU64(b_hv_nc, @as(u64, SUPPORTED_CHUNK_BT) * SUPPORTED_CHUNK_BT),
            .g_cum = try op_contract.checkedMulU64(b_hv_nc, SUPPORTED_CHUNK_BT),
            .state_in = if (has_ssm_init) st_elems else 0,
            .y = y_elems,
            .state_out = st_elems,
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

fn woArg(comptime rank: op_contract.Rank, comptime dts: op_contract.DTypeSet) op_contract.ArgContract(common.Route) {
    return .{
        .role = .buffer_wo,
        .required = true,
        .rank = rank,
        .dtypes = dts,
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    };
}

const DT_BF16_OR_F32: op_contract.DTypeSet = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32 });

/// Fail-closed contract for `gdn_wy_state_out_v6_dv8_*`.
/// Enforces `batch == 1`, `seq_len >= MIN_SEQ_LEN` (64), and i32-safe `s_qk = n_chunks * 64`.
/// Caller MUST issue `enc.memoryBarrierBuffers()` before calling `encodeWyStateOutV6Dv8` whenever
/// any input tensor was written earlier in the same compute encoder, and again before downstream reads.
pub const WY_STATE_OUT_CONTRACT: op_contract.OpContract(WyStateOutArg, common.Route, void, WyStateOutDims) = .{
    .args = .init(.{
        .q = roArg(op_contract.Rank.exact(4), op_contract.DTypeSet.only(.bfloat16), true),
        .k = roArg(op_contract.Rank.exact(4), op_contract.DTypeSet.only(.bfloat16), true),
        .w = roArg(op_contract.Rank.exact(5), op_contract.DTypeSet.only(.bfloat16), true),
        .u = roArg(op_contract.Rank.exact(5), op_contract.DTypeSet.only(.bfloat16), true),
        .a = roArg(op_contract.Rank.exact(5), op_contract.DTypeSet.only(.bfloat16), true),
        .g_cum = roArg(op_contract.Rank.exact(4), op_contract.DTypeSet.only(.float32), true),
        .state_in = roArg(op_contract.Rank.exact(4), DT_BF16_OR_F32, false),
        .y = woArg(op_contract.Rank.exact(4), op_contract.DTypeSet.only(.bfloat16)),
        .state_out = woArg(op_contract.Rank.exact(4), DT_BF16_OR_F32),
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.gdn_wy_state_out_v6_dv8_bf16_aligned_metal_fn,
            fusion_gen.gdn_wy_state_out_v6_dv8_bf16_aligned_init_metal_fn,
            fusion_gen.gdn_wy_state_out_v6_dv8_bf16_tail_metal_fn,
            fusion_gen.gdn_wy_state_out_v6_dv8_bf16_tail_init_metal_fn,
            fusion_gen.gdn_wy_state_out_v6_dv8_f32_aligned_metal_fn,
            fusion_gen.gdn_wy_state_out_v6_dv8_f32_aligned_init_metal_fn,
            fusion_gen.gdn_wy_state_out_v6_dv8_f32_tail_metal_fn,
            fusion_gen.gdn_wy_state_out_v6_dv8_f32_tail_init_metal_fn,
            fusion_gen.gdn_wy_state_out_v6_dv8_smem10k_f32_tail_metal_fn,
            fusion_gen.gdn_wy_state_out_v6_dv4_nsg8_f32_tail_metal_fn,
        },
    }),
    .dims = validateWyStateOutDims,
};

/// Encodes `gdn_wy_state_out_v6_dv8_*` on a caller-owned `qs.Encoder`.
/// Caller MUST issue `enc.memoryBarrierBuffers()` before this call whenever any input tensor was
/// produced earlier in the same compute encoder (for example by `encodeWyPrepV6`), and again
/// before `encodeNormGateQuantPrefill` or any downstream kernel reads `y` or `state_out`.
pub fn encodeWyStateOutV6Dv8(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: WyStateOutSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(WyStateOutArg) = .init(.{
        .q = spec.q.facts(),
        .k = spec.k.facts(),
        .w = spec.w.facts(),
        .u = spec.u.facts(),
        .a = spec.a.facts(),
        .g_cum = spec.g_cum.facts(),
        .state_in = if (spec.state_in) |si| si.facts() else null,
        .y = spec.y.facts(),
        .state_out = spec.state_out.facts(),
    });
    const v = try op_contract.validate(&WY_STATE_OUT_CONTRACT, .metal, &facts, {});
    const bundle: qs.KernelBundle = if (!v.dims.state_f32) (if (!v.dims.s_out_tail and !v.dims.has_ssm_init) .{
        .fn_name_z = fusion_gen.gdn_wy_state_out_v6_dv8_bf16_aligned_metal_fn,
        .msl_source = fusion_gen.gdn_wy_state_out_v6_dv8_bf16_aligned_metal_msl,
        .math_mode = fusion_gen.gdn_wy_state_out_v6_dv8_bf16_aligned_metal_math_mode,
    } else if (!v.dims.s_out_tail and v.dims.has_ssm_init) .{
        .fn_name_z = fusion_gen.gdn_wy_state_out_v6_dv8_bf16_aligned_init_metal_fn,
        .msl_source = fusion_gen.gdn_wy_state_out_v6_dv8_bf16_aligned_init_metal_msl,
        .math_mode = fusion_gen.gdn_wy_state_out_v6_dv8_bf16_aligned_init_metal_math_mode,
    } else if (!v.dims.has_ssm_init) .{
        .fn_name_z = fusion_gen.gdn_wy_state_out_v6_dv8_bf16_tail_metal_fn,
        .msl_source = fusion_gen.gdn_wy_state_out_v6_dv8_bf16_tail_metal_msl,
        .math_mode = fusion_gen.gdn_wy_state_out_v6_dv8_bf16_tail_metal_math_mode,
    } else .{
        .fn_name_z = fusion_gen.gdn_wy_state_out_v6_dv8_bf16_tail_init_metal_fn,
        .msl_source = fusion_gen.gdn_wy_state_out_v6_dv8_bf16_tail_init_metal_msl,
        .math_mode = fusion_gen.gdn_wy_state_out_v6_dv8_bf16_tail_init_metal_math_mode,
    }) else if (!v.dims.s_out_tail and !v.dims.has_ssm_init) .{
        .fn_name_z = fusion_gen.gdn_wy_state_out_v6_dv8_f32_aligned_metal_fn,
        .msl_source = fusion_gen.gdn_wy_state_out_v6_dv8_f32_aligned_metal_msl,
        .math_mode = fusion_gen.gdn_wy_state_out_v6_dv8_f32_aligned_metal_math_mode,
    } else if (!v.dims.s_out_tail and v.dims.has_ssm_init) .{
        .fn_name_z = fusion_gen.gdn_wy_state_out_v6_dv8_f32_aligned_init_metal_fn,
        .msl_source = fusion_gen.gdn_wy_state_out_v6_dv8_f32_aligned_init_metal_msl,
        .math_mode = fusion_gen.gdn_wy_state_out_v6_dv8_f32_aligned_init_metal_math_mode,
    } else if (!v.dims.has_ssm_init) .{
        .fn_name_z = fusion_gen.gdn_wy_state_out_v6_dv8_f32_tail_metal_fn,
        .msl_source = fusion_gen.gdn_wy_state_out_v6_dv8_f32_tail_metal_msl,
        .math_mode = fusion_gen.gdn_wy_state_out_v6_dv8_f32_tail_metal_math_mode,
    } else .{
        .fn_name_z = fusion_gen.gdn_wy_state_out_v6_dv8_f32_tail_init_metal_fn,
        .msl_source = fusion_gen.gdn_wy_state_out_v6_dv8_f32_tail_init_metal_msl,
        .math_mode = fusion_gen.gdn_wy_state_out_v6_dv8_f32_tail_init_metal_math_mode,
    };
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = graphs.WY_STATE_OUT_SMEM_BYTES,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < TG_THREADS) return error.OccupancyFloorFailed;

    const p: graphs.WyStateOutParams = .{
        .n_chunks = v.dims.n_chunks,
        .seq_len = v.dims.seq_len,
    };
    const grid: [3]u32 = .{ SUPPORTED_HV * SUPPORTED_DV_SPLIT, v.dims.batch, 1 };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    if (v.dims.has_ssm_init) {
        const root = graphs.graph_gdn_wy_state_out_v6_dv8_f32_tail_init.single;
        try enc.setTensorReadOnly(spec.q, comptime common.bufSlot(root, "q"));
        try enc.setTensorReadOnly(spec.k, comptime common.bufSlot(root, "k"));
        try enc.setTensorReadOnly(spec.w, comptime common.bufSlot(root, "w"));
        try enc.setTensorReadOnly(spec.u, comptime common.bufSlot(root, "u"));
        try enc.setTensorReadOnly(spec.a, comptime common.bufSlot(root, "a"));
        try enc.setTensorReadOnly(spec.g_cum, comptime common.bufSlot(root, "g_cum"));
        try enc.setTensorReadOnly(spec.state_in.?, comptime common.bufSlot(root, "state_in"));
        try enc.setTensor(spec.y, comptime common.bufSlot(root, "y"));
        try enc.setTensor(spec.state_out, comptime common.bufSlot(root, "state_out"));
        try enc.setValue(graphs.WyStateOutParams, &p, comptime common.paramsSlot(root));
    } else {
        const root = graphs.graph_gdn_wy_state_out_v6_dv8_bf16_tail.single;
        try enc.setTensorReadOnly(spec.q, comptime common.bufSlot(root, "q"));
        try enc.setTensorReadOnly(spec.k, comptime common.bufSlot(root, "k"));
        try enc.setTensorReadOnly(spec.w, comptime common.bufSlot(root, "w"));
        try enc.setTensorReadOnly(spec.u, comptime common.bufSlot(root, "u"));
        try enc.setTensorReadOnly(spec.a, comptime common.bufSlot(root, "a"));
        try enc.setTensorReadOnly(spec.g_cum, comptime common.bufSlot(root, "g_cum"));
        try enc.setTensor(spec.y, comptime common.bufSlot(root, "y"));
        try enc.setTensor(spec.state_out, comptime common.bufSlot(root, "state_out"));
        try enc.setValue(graphs.WyStateOutParams, &p, comptime common.paramsSlot(root));
    }
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = common.graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

fn encodeCandidateF32Tail(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: WyStateOutSpec,
    bundle: qs.KernelBundle,
    dv_split: u32,
    tg_threads: u32,
    smem_bytes: u32,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(WyStateOutArg) = .init(.{
        .q = spec.q.facts(),
        .k = spec.k.facts(),
        .w = spec.w.facts(),
        .u = spec.u.facts(),
        .a = spec.a.facts(),
        .g_cum = spec.g_cum.facts(),
        .state_in = if (spec.state_in) |si| si.facts() else null,
        .y = spec.y.facts(),
        .state_out = spec.state_out.facts(),
    });
    const v = try op_contract.validate(&WY_STATE_OUT_CONTRACT, .metal, &facts, {});
    if (!v.dims.state_f32 or v.dims.has_ssm_init) return error.InvalidDType;
    if (smem_bytes == graphs.WY_STATE_OUT_SMEM10K_BYTES and (spec.u.byteOffset() % 16) != 0) return error.InvalidShape;
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = smem_bytes,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < tg_threads) return error.OccupancyFloorFailed;

    const p: graphs.WyStateOutParams = .{
        .n_chunks = v.dims.n_chunks,
        .seq_len = v.dims.seq_len,
    };
    const grid: [3]u32 = .{ SUPPORTED_HV * dv_split, v.dims.batch, 1 };
    const tg: [3]u32 = .{ tg_threads, 1, 1 };
    const root = graphs.graph_gdn_wy_state_out_v6_dv8_bf16_tail.single;

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.q, comptime common.bufSlot(root, "q"));
    try enc.setTensorReadOnly(spec.k, comptime common.bufSlot(root, "k"));
    try enc.setTensorReadOnly(spec.w, comptime common.bufSlot(root, "w"));
    try enc.setTensorReadOnly(spec.u, comptime common.bufSlot(root, "u"));
    try enc.setTensorReadOnly(spec.a, comptime common.bufSlot(root, "a"));
    try enc.setTensorReadOnly(spec.g_cum, comptime common.bufSlot(root, "g_cum"));
    try enc.setTensor(spec.y, comptime common.bufSlot(root, "y"));
    try enc.setTensor(spec.state_out, comptime common.bufSlot(root, "state_out"));
    try enc.setValue(graphs.WyStateOutParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = common.graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

pub fn encodeWyStateOutV6Dv8Smem10k(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: WyStateOutSpec,
) common.DispatchError!common.DispatchResult {
    return encodeCandidateF32Tail(dev, cache, enc, spec, .{
        .fn_name_z = fusion_gen.gdn_wy_state_out_v6_dv8_smem10k_f32_tail_metal_fn,
        .msl_source = fusion_gen.gdn_wy_state_out_v6_dv8_smem10k_f32_tail_metal_msl,
        .math_mode = fusion_gen.gdn_wy_state_out_v6_dv8_smem10k_f32_tail_metal_math_mode,
    }, 8, 128, graphs.WY_STATE_OUT_SMEM10K_BYTES);
}

pub fn encodeWyStateOutV6Dv4Nsg8(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: WyStateOutSpec,
) common.DispatchError!common.DispatchResult {
    return encodeCandidateF32Tail(dev, cache, enc, spec, .{
        .fn_name_z = fusion_gen.gdn_wy_state_out_v6_dv4_nsg8_f32_tail_metal_fn,
        .msl_source = fusion_gen.gdn_wy_state_out_v6_dv4_nsg8_f32_tail_metal_msl,
        .math_mode = fusion_gen.gdn_wy_state_out_v6_dv4_nsg8_f32_tail_metal_math_mode,
    }, 4, 256, graphs.WY_STATE_OUT_DV4_SMEM_BYTES);
}

test "gdn/wy_state_out: comptime ABI slots and fail-closed contract" {
    const r0 = graphs.graph_gdn_wy_state_out_v6_dv8_bf16_aligned.single;
    const r1 = graphs.graph_gdn_wy_state_out_v6_dv8_bf16_tail.single;
    const r2 = graphs.graph_gdn_wy_state_out_v6_dv8_f32_aligned.single;
    const r3 = graphs.graph_gdn_wy_state_out_v6_dv8_f32_tail.single;
    inline for (.{ r0, r1, r2, r3 }) |root| {
        try std.testing.expectEqual(@as(u32, 0), comptime common.bufSlot(root, "q"));
        try std.testing.expectEqual(@as(u32, 6), comptime common.bufSlot(root, "y"));
        try std.testing.expectEqual(@as(u32, 7), comptime common.bufSlot(root, "state_out"));
        try std.testing.expectEqual(@as(u32, 8), comptime common.paramsSlot(root));
    }
    const r4 = graphs.graph_gdn_wy_state_out_v6_dv8_bf16_aligned_init.single;
    const r5 = graphs.graph_gdn_wy_state_out_v6_dv8_bf16_tail_init.single;
    const r6 = graphs.graph_gdn_wy_state_out_v6_dv8_f32_aligned_init.single;
    const r7 = graphs.graph_gdn_wy_state_out_v6_dv8_f32_tail_init.single;
    inline for (.{ r4, r5, r6, r7 }) |root| {
        try std.testing.expectEqual(@as(u32, 6), comptime common.bufSlot(root, "state_in"));
        try std.testing.expectEqual(@as(u32, 7), comptime common.bufSlot(root, "y"));
        try std.testing.expectEqual(@as(u32, 8), comptime common.bufSlot(root, "state_out"));
        try std.testing.expectEqual(@as(u32, 9), comptime common.paramsSlot(root));
    }

    const ok: op_contract.Facts(WyStateOutArg) = .init(.{
        .q = common.makeFakeFacts(&.{ MAX_BATCH, 1280, SUPPORTED_HK, SUPPORTED_DK }, .bfloat16, 1),
        .k = common.makeFakeFacts(&.{ MAX_BATCH, 1280, SUPPORTED_HK, SUPPORTED_DK }, .bfloat16, 2),
        .w = common.makeFakeFacts(&.{ MAX_BATCH, SUPPORTED_HV, 20, SUPPORTED_CHUNK_BT, SUPPORTED_DK }, .bfloat16, 3),
        .u = common.makeFakeFacts(&.{ MAX_BATCH, SUPPORTED_HV, 20, SUPPORTED_CHUNK_BT, SUPPORTED_DK }, .bfloat16, 4),
        .a = common.makeFakeFacts(&.{ MAX_BATCH, SUPPORTED_HV, 20, SUPPORTED_CHUNK_BT, SUPPORTED_CHUNK_BT }, .bfloat16, 5),
        .g_cum = common.makeFakeFacts(&.{ MAX_BATCH, SUPPORTED_HV, 20, SUPPORTED_CHUNK_BT }, .float32, 6),
        .state_in = null,
        .y = common.makeFakeFacts(&.{ MAX_BATCH, 1279, SUPPORTED_HV, SUPPORTED_DV }, .bfloat16, 7),
        .state_out = common.makeFakeFacts(&.{ MAX_BATCH, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .bfloat16, 8),
    });
    const v = try op_contract.validate(&WY_STATE_OUT_CONTRACT, .metal, &ok, {});
    try std.testing.expectEqual(@as(u32, 20), v.dims.n_chunks);
    try std.testing.expectEqual(@as(u32, 1279), v.dims.seq_len);
    try std.testing.expect(v.dims.s_out_tail);

    // All 4 BF16 combinations ({aligned, tail} x {no_init, init}) validate cleanly.
    var bf_aligned = ok;
    bf_aligned.set(.y, common.makeFakeFacts(&.{ MAX_BATCH, 1280, SUPPORTED_HV, SUPPORTED_DV }, .bfloat16, 7));
    const va = try op_contract.validate(&WY_STATE_OUT_CONTRACT, .metal, &bf_aligned, {});
    try std.testing.expect(!va.dims.state_f32 and !va.dims.s_out_tail and !va.dims.has_ssm_init);

    var bf_aligned_init = bf_aligned;
    bf_aligned_init.set(.state_in, common.makeFakeFacts(&.{ MAX_BATCH, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .bfloat16, 9));
    const vai = try op_contract.validate(&WY_STATE_OUT_CONTRACT, .metal, &bf_aligned_init, {});
    try std.testing.expect(!vai.dims.state_f32 and !vai.dims.s_out_tail and vai.dims.has_ssm_init);

    var bf_tail_init = ok;
    bf_tail_init.set(.state_in, common.makeFakeFacts(&.{ MAX_BATCH, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .bfloat16, 9));
    const vti = try op_contract.validate(&WY_STATE_OUT_CONTRACT, .metal, &bf_tail_init, {});
    try std.testing.expect(!vti.dims.state_f32 and vti.dims.s_out_tail and vti.dims.has_ssm_init);

    // Mismatched state_in vs state_out dtype fails closed.
    var bad_st_mix = bf_tail_init;
    bad_st_mix.set(.state_in, common.makeFakeFacts(&.{ MAX_BATCH, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .float32, 9));
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&WY_STATE_OUT_CONTRACT, .metal, &bad_st_mix, {}));

    // Refuses batch > MAX_BATCH (gate-verified domain is B == 1).
    var b2 = ok;
    b2.set(.q, common.makeFakeFacts(&.{ MAX_BATCH + 1, 1280, SUPPORTED_HK, SUPPORTED_DK }, .bfloat16, 1));
    b2.set(.k, common.makeFakeFacts(&.{ MAX_BATCH + 1, 1280, SUPPORTED_HK, SUPPORTED_DK }, .bfloat16, 2));
    b2.set(.w, common.makeFakeFacts(&.{ MAX_BATCH + 1, SUPPORTED_HV, 20, SUPPORTED_CHUNK_BT, SUPPORTED_DK }, .bfloat16, 3));
    b2.set(.u, common.makeFakeFacts(&.{ MAX_BATCH + 1, SUPPORTED_HV, 20, SUPPORTED_CHUNK_BT, SUPPORTED_DK }, .bfloat16, 4));
    b2.set(.a, common.makeFakeFacts(&.{ MAX_BATCH + 1, SUPPORTED_HV, 20, SUPPORTED_CHUNK_BT, SUPPORTED_CHUNK_BT }, .bfloat16, 5));
    b2.set(.g_cum, common.makeFakeFacts(&.{ MAX_BATCH + 1, SUPPORTED_HV, 20, SUPPORTED_CHUNK_BT }, .float32, 6));
    b2.set(.y, common.makeFakeFacts(&.{ MAX_BATCH + 1, 1279, SUPPORTED_HV, SUPPORTED_DV }, .bfloat16, 7));
    b2.set(.state_out, common.makeFakeFacts(&.{ MAX_BATCH + 1, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .bfloat16, 8));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&WY_STATE_OUT_CONTRACT, .metal, &b2, {}));

    // Accepts exact MIN_SEQ_LEN (64) and refuses MIN_SEQ_LEN - 1 (63).
    var s_min = ok;
    s_min.set(.q, common.makeFakeFacts(&.{ MAX_BATCH, MIN_SEQ_LEN, SUPPORTED_HK, SUPPORTED_DK }, .bfloat16, 1));
    s_min.set(.k, common.makeFakeFacts(&.{ MAX_BATCH, MIN_SEQ_LEN, SUPPORTED_HK, SUPPORTED_DK }, .bfloat16, 2));
    s_min.set(.w, common.makeFakeFacts(&.{ MAX_BATCH, SUPPORTED_HV, 1, SUPPORTED_CHUNK_BT, SUPPORTED_DK }, .bfloat16, 3));
    s_min.set(.u, common.makeFakeFacts(&.{ MAX_BATCH, SUPPORTED_HV, 1, SUPPORTED_CHUNK_BT, SUPPORTED_DK }, .bfloat16, 4));
    s_min.set(.a, common.makeFakeFacts(&.{ MAX_BATCH, SUPPORTED_HV, 1, SUPPORTED_CHUNK_BT, SUPPORTED_CHUNK_BT }, .bfloat16, 5));
    s_min.set(.g_cum, common.makeFakeFacts(&.{ MAX_BATCH, SUPPORTED_HV, 1, SUPPORTED_CHUNK_BT }, .float32, 6));
    s_min.set(.y, common.makeFakeFacts(&.{ MAX_BATCH, MIN_SEQ_LEN, SUPPORTED_HV, SUPPORTED_DV }, .bfloat16, 7));
    _ = try op_contract.validate(&WY_STATE_OUT_CONTRACT, .metal, &s_min, {});

    var s_under = s_min;
    s_under.set(.y, common.makeFakeFacts(&.{ MAX_BATCH, MIN_SEQ_LEN - 1, SUPPORTED_HV, SUPPORTED_DV }, .bfloat16, 7));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&WY_STATE_OUT_CONTRACT, .metal, &s_under, {}));

    // Refuses huge n_chunks whose s_qk = n_chunks * 64 = 2^31 would overflow i32 (no @intCast trap/UB).
    // Use consistent fake facts with y.shape[1] = 2^31 - 1 so the seq_len window check alone would pass.
    const huge_nc_i: i32 = 1 << 25;
    const huge_s: i32 = std.math.maxInt(i32); // 2^31 - 1, inside (2^31 - 64, 2^31]
    var huge_nc = ok;
    huge_nc.set(.q, common.makeFakeFacts(&.{ 1, huge_s, 16, 128 }, .bfloat16, 1));
    huge_nc.set(.k, common.makeFakeFacts(&.{ 1, huge_s, 16, 128 }, .bfloat16, 2));
    huge_nc.set(.w, common.makeFakeFacts(&.{ 1, 32, huge_nc_i, 64, 128 }, .bfloat16, 3));
    huge_nc.set(.u, common.makeFakeFacts(&.{ 1, 32, huge_nc_i, 64, 128 }, .bfloat16, 4));
    huge_nc.set(.a, common.makeFakeFacts(&.{ 1, 32, huge_nc_i, 64, 64 }, .bfloat16, 5));
    huge_nc.set(.g_cum, common.makeFakeFacts(&.{ 1, 32, huge_nc_i, 64 }, .float32, 6));
    huge_nc.set(.y, common.makeFakeFacts(&.{ 1, huge_s, 32, 128 }, .bfloat16, 7));
    try std.testing.expectError(error.ElementLimitExceeded, op_contract.validate(&WY_STATE_OUT_CONTRACT, .metal, &huge_nc, {}));
}
