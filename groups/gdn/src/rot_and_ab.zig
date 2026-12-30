// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `tnx_gdn_rot_and_ab`
//! (`GdnRotAndAbCore`, graph `gdn_rot_and_ab_2048_32_bf16`).
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Whenever `x` or `w_ab` was written
//! earlier in the same compute encoder, the caller MUST issue `enc.memoryBarrierBuffers()` before
//! calling `encodeRotAndAb`, and again before any downstream kernel reads `x_rot`, `a_out`, or `b_out`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const nax_int8 = @import("turbonax_nax_int8");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const TG_THREADS: u32 = 256;
pub const SUPPORTED_K: u32 = graphs.SUPPORTED_ROT_K; // 2048
pub const SUPPORTED_HV: u32 = graphs.SUPPORTED_HV; // 32
pub const MAX_M_ROWS: u32 = graphs.SUPPORTED_ROT_MAX_M; // 512

pub const RotAndAbSpec = struct {
    /// Input activations `[M, K]`, BF16, row-contiguous.
    x: qs.Tensor,
    /// Pre-transposed joined `a`/`b` weights `[K, 2 * HV]`, BF16, row-contiguous.
    w_ab: qs.Tensor,
    /// Rotated output `[M, K]`, BF16, row-contiguous, non-aliasing.
    x_rot: qs.Tensor,
    /// Projected `a` `[1, M, HV]`, BF16, row-contiguous, non-aliasing.
    a_out: qs.Tensor,
    /// Projected `b` `[1, M, HV]`, BF16, row-contiguous, non-aliasing.
    b_out: qs.Tensor,
};

pub const RotAndAbArg = enum(u8) { x, w_ab, x_rot, a_out, b_out };

pub const RotAndAbDims = struct {
    m_rows: u32,
};

fn validateRotAndAbDims(
    facts: *const op_contract.Facts(RotAndAbArg),
    _: void,
) op_contract.Error!op_contract.Need(RotAndAbArg, RotAndAbDims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const wf = facts.get(.w_ab) orelse return error.InvalidShape;
    const xrf = facts.get(.x_rot) orelse return error.InvalidShape;
    const af = facts.get(.a_out) orelse return error.InvalidShape;
    const bf = facts.get(.b_out) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    if (m > MAX_M_ROWS) return error.InvalidShape;
    if (xf.shape[1] != SUPPORTED_K) return error.InvalidShape;
    if (wf.shape[0] != SUPPORTED_K or wf.shape[1] != 2 * SUPPORTED_HV) return error.InvalidShape;
    if (xrf.shape[0] != xf.shape[0] or xrf.shape[1] != SUPPORTED_K) return error.InvalidShape;
    if (af.shape[0] != 1 or af.shape[1] != xf.shape[0] or af.shape[2] != SUPPORTED_HV) return error.InvalidShape;
    if (bf.shape[0] != 1 or bf.shape[1] != xf.shape[0] or bf.shape[2] != SUPPORTED_HV) return error.InvalidShape;

    return .{
        .dims = .{ .m_rows = m },
        .elems = .init(.{
            .x = try op_contract.checkedMulU64(m, SUPPORTED_K),
            .w_ab = @as(u64, SUPPORTED_K) * (2 * SUPPORTED_HV),
            .x_rot = try op_contract.checkedMulU64(m, SUPPORTED_K),
            .a_out = try op_contract.checkedMulU64(m, SUPPORTED_HV),
            .b_out = try op_contract.checkedMulU64(m, SUPPORTED_HV),
        }),
    };
}

/// Fail-closed contract for `gdn_rot_and_ab_2048_32_bf16`.
/// Caller MUST issue `enc.memoryBarrierBuffers()` before calling `encodeRotAndAb` whenever
/// `x` or `w_ab` was written earlier in the same compute encoder, and again before downstream reads.
pub const ROT_AND_AB_CONTRACT: op_contract.OpContract(RotAndAbArg, common.Route, void, RotAndAbDims) = .{
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_ab = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .x_rot = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .a_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .b_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.gdn_rot_and_ab_2048_32_bf16_metal_fn,
            fusion_gen.gdn_rot_and_ab_parity_2048_32_bf16_metal_fn,
        },
    }),
    .dims = validateRotAndAbDims,
};

fn encodeRotAndAbImpl(
    comptime root: @TypeOf(graphs.graph_gdn_rot_and_ab_2048_32_bf16.single),
    bundle: qs.KernelBundle,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: RotAndAbSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(RotAndAbArg) = .init(.{
        .x = spec.x.facts(),
        .w_ab = spec.w_ab.facts(),
        .x_rot = spec.x_rot.facts(),
        .a_out = spec.a_out.facts(),
        .b_out = spec.b_out.facts(),
    });
    const v = try op_contract.validate(&ROT_AND_AB_CONTRACT, .metal, &facts, {});
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = graphs.ROT_AND_AB_SMEM_BYTES,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < TG_THREADS) return error.OccupancyFloorFailed;

    const p: graphs.RotAndAbParams = .{ .m_rows = v.dims.m_rows };
    const grid: [3]u32 = .{ 1 + (2 * SUPPORTED_HV) / 16, v.dims.m_rows, 1 };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x, comptime common.bufSlot(root, "x"));
    try enc.setTensorReadOnly(spec.w_ab, comptime common.bufSlot(root, "w_ab"));
    try enc.setTensor(spec.x_rot, comptime common.bufSlot(root, "x_rot"));
    try enc.setTensor(spec.a_out, comptime common.bufSlot(root, "a_out"));
    try enc.setTensor(spec.b_out, comptime common.bufSlot(root, "b_out"));
    try enc.setValue(graphs.RotAndAbParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = common.graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

pub const ROT_AND_AB_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.gdn_rot_and_ab_2048_32_bf16_metal_fn,
    .msl_source = fusion_gen.gdn_rot_and_ab_2048_32_bf16_metal_msl,
    .math_mode = fusion_gen.gdn_rot_and_ab_2048_32_bf16_metal_math_mode,
};

pub const ROT_AND_AB_PARITY_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.gdn_rot_and_ab_parity_2048_32_bf16_metal_fn,
    .msl_source = fusion_gen.gdn_rot_and_ab_parity_2048_32_bf16_metal_msl,
    .math_mode = fusion_gen.gdn_rot_and_ab_parity_2048_32_bf16_metal_math_mode,
};

/// Encodes `gdn_rot_and_ab_2048_32_bf16` on a caller-owned `qs.Encoder`.
/// Caller MUST issue `enc.memoryBarrierBuffers()` before this call whenever `x` or `w_ab` was
/// produced earlier in the same compute encoder, and again before any downstream kernel reads
/// `x_rot`, `a_out`, or `b_out`.
pub fn encodeRotAndAb(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: RotAndAbSpec,
) common.DispatchError!common.DispatchResult {
    return encodeRotAndAbImpl(
        graphs.graph_gdn_rot_and_ab_2048_32_bf16.single,
        ROT_AND_AB_BUNDLE,
        dev,
        cache,
        enc,
        spec,
    );
}

/// Encodes `gdn_rot_and_ab_parity_2048_32_bf16` (128-chunk balanced binary-tree A/B reduction
/// matching `GdnVerify1DispCore` 0-ULP across `TL=2..8` with full `N_K_SG` parallelism).
pub fn encodeRotAndAbParity(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: RotAndAbSpec,
) common.DispatchError!common.DispatchResult {
    return encodeRotAndAbImpl(
        graphs.graph_gdn_rot_and_ab_parity_2048_32_bf16.single,
        ROT_AND_AB_PARITY_BUNDLE,
        dev,
        cache,
        enc,
        spec,
    );
}

// ============================================================================
// AB-only parity kernel + single-entry M=1 HINT8 GDN-in (`inlrot_f1` + `ab_only`)
// ============================================================================

pub const AbOnlySpec = struct {
    /// Input activations `[M, K]`, BF16, row-contiguous, 8-byte aligned.
    x: qs.Tensor,
    /// Pre-transposed joined `a`/`b` weights `[K, 2 * HV]`, BF16, row-contiguous.
    w_ab: qs.Tensor,
    /// Projected `a` `[1, M, HV]`, BF16, row-contiguous, non-aliasing.
    a_out: qs.Tensor,
    /// Projected `b` `[1, M, HV]`, BF16, row-contiguous, non-aliasing.
    b_out: qs.Tensor,
};

pub const AbOnlyArg = enum(u8) { x, w_ab, a_out, b_out };

fn validateAbOnlyDims(
    facts: *const op_contract.Facts(AbOnlyArg),
    _: void,
) op_contract.Error!op_contract.Need(AbOnlyArg, RotAndAbDims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const wf = facts.get(.w_ab) orelse return error.InvalidShape;
    const af = facts.get(.a_out) orelse return error.InvalidShape;
    const bf = facts.get(.b_out) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    if (m > MAX_M_ROWS) return error.InvalidShape;
    if (xf.shape[1] != SUPPORTED_K) return error.InvalidShape;
    if (wf.shape[0] != SUPPORTED_K or wf.shape[1] != 2 * SUPPORTED_HV) return error.InvalidShape;
    if (af.shape[0] != 1 or af.shape[1] != xf.shape[0] or af.shape[2] != SUPPORTED_HV) return error.InvalidShape;
    if (bf.shape[0] != 1 or bf.shape[1] != xf.shape[0] or bf.shape[2] != SUPPORTED_HV) return error.InvalidShape;

    // `loadX8` uses 8-byte `vec<bfloat, 4>` loads on `x`; scalar `bfloat` (2-byte) on `w_ab`/`a_out`/`b_out`.
    if (!op_contract.isByteOffsetAligned(xf, 8) or
        !op_contract.isByteOffsetAligned(wf, 2) or
        !op_contract.isByteOffsetAligned(af, 2) or
        !op_contract.isByteOffsetAligned(bf, 2))
    {
        return error.InvalidShape;
    }

    return .{
        .dims = .{ .m_rows = m },
        .elems = .init(.{
            .x = try op_contract.checkedMulU64(m, SUPPORTED_K),
            .w_ab = @as(u64, SUPPORTED_K) * (2 * SUPPORTED_HV),
            .a_out = try op_contract.checkedMulU64(m, SUPPORTED_HV),
            .b_out = try op_contract.checkedMulU64(m, SUPPORTED_HV),
        }),
    };
}

pub const AB_ONLY_PARITY_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.gdn_ab_only_parity_2048_32_bf16_metal_fn,
    .msl_source = fusion_gen.gdn_ab_only_parity_2048_32_bf16_metal_msl,
    .math_mode = fusion_gen.gdn_ab_only_parity_2048_32_bf16_metal_math_mode,
};

/// All served `GdnRotAndAbCore` bundles for AOT `.metallib` capture and startup prewarm.
pub fn allServedBundles() []const qs.KernelBundle {
    const S = struct {
        const list = [_]qs.KernelBundle{
            ROT_AND_AB_BUNDLE,
            ROT_AND_AB_PARITY_BUNDLE,
            AB_ONLY_PARITY_BUNDLE,
        };
    };
    return &S.list;
}

pub const AB_ONLY_CONTRACT: op_contract.OpContract(AbOnlyArg, common.Route, void, RotAndAbDims) = .{
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_ab = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .a_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .b_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{AB_ONLY_PARITY_BUNDLE.fn_name_z},
    }),
    .dims = validateAbOnlyDims,
};

pub fn prewarmAbOnlyParity(
    dev: qs.Device,
    cache: *qs.PipelineCache,
) common.DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, AB_ONLY_PARITY_BUNDLE);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < TG_THREADS) {
        return error.OccupancyFloorFailed;
    }
    return pso;
}

fn requirePreparedAbOnlyParity(
    dev: qs.Device,
    cache: *qs.PipelineCache,
) common.DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const target = AB_ONLY_PARITY_BUNDLE.sourceFor(dev.vt.kind) orelse return error.UnsupportedOperation;
    const pso = cache.findStatic(dev, target.lang, .{
        .source = target.src,
        .name = AB_ONLY_PARITY_BUNDLE.fn_name_z,
        .math_mode = AB_ONLY_PARITY_BUNDLE.math_mode,
    }) orelse return error.PipelineNotPrepared;
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < TG_THREADS) {
        return error.OccupancyFloorFailed;
    }
    return pso;
}

fn encodeAbOnlyParityImpl(
    comptime require_prepared: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: AbOnlySpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const root = graphs.graph_gdn_ab_only_parity_2048_32_bf16.single;
    const facts: op_contract.Facts(AbOnlyArg) = .init(.{
        .x = spec.x.facts(),
        .w_ab = spec.w_ab.facts(),
        .a_out = spec.a_out.facts(),
        .b_out = spec.b_out.facts(),
    });
    const v = try op_contract.validate(&AB_ONLY_CONTRACT, .metal, &facts, {});
    const pso = if (comptime require_prepared)
        try requirePreparedAbOnlyParity(dev, cache)
    else
        try cache.getOrCompileBundle(dev, AB_ONLY_PARITY_BUNDLE);
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = graphs.ROT_AND_AB_SMEM_BYTES,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < TG_THREADS) return error.OccupancyFloorFailed;

    const p: graphs.RotAndAbParams = .{ .m_rows = v.dims.m_rows };
    const grid: [3]u32 = .{ (2 * SUPPORTED_HV) / 16, v.dims.m_rows, 1 };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x, comptime common.bufSlot(root, "x"));
    try enc.setTensorReadOnly(spec.w_ab, comptime common.bufSlot(root, "w_ab"));
    try enc.setTensor(spec.a_out, comptime common.bufSlot(root, "a_out"));
    try enc.setTensor(spec.b_out, comptime common.bufSlot(root, "b_out"));
    try enc.setValue(graphs.RotAndAbParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = common.graphNameFromBundle(AB_ONLY_PARITY_BUNDLE), .grid = grid, .tg = tg, .metrics = metrics };
}

/// Encodes `gdn_ab_only_parity_2048_32_bf16` (4-TG 128-chunk balanced binary-tree A/B parity).
pub fn encodeAbOnlyParity(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: AbOnlySpec,
) common.DispatchError!common.DispatchResult {
    return encodeAbOnlyParityImpl(false, dev, cache, enc, spec);
}

/// Fail-closed prepared-only variant of `encodeAbOnlyParity` (`error.PipelineNotPrepared` on miss;
/// zero runtime JIT).
pub fn encodeAbOnlyParityFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: AbOnlySpec,
) common.DispatchError!common.DispatchResult {
    return encodeAbOnlyParityImpl(true, dev, cache, enc, spec);
}

pub const GdnInTrunkFormat = enum(u8) {
    hint8,
    hint4v2,
    hint5v2,
    hint6v2,
    unsupported,
};

pub const GdnInRoute = enum(u8) {
    /// Concurrent `nax_int8_gemv_inlrot_i8_b256f_fast1_m1_bf16` + `gdn_ab_only_parity_2048_32_bf16`
    /// with zero standalone rotation and zero inter-dispatch barrier.
    inline_rot_m1,
    /// Legacy served `encodeRotAndAbParity` -> barrier -> `encodeGemv`/`encodeHintGemv`.
    rot_and_ab_gemv,
};

pub const GdnInRouteError = error{
    InvalidShape,
    UnsupportedGdnInFormat,
};

/// Single-owner serving policy selecting the `gdn_in` route for `(trunk_format, m_rows)`.
/// Callers (dispatch and prewarm) MUST consult this function rather than branching on format
/// ad hoc: HINT8 at `M == 1` uses `.inline_rot_m1`; `M >= 2` and packed HINT4/5/6 trunks stay
/// on `.rot_and_ab_gemv` until their own gates prove a win; any other format fails closed with
/// `error.UnsupportedGdnInFormat`.
pub fn selectGdnInRoute(fmt: GdnInTrunkFormat, m_rows: u32) GdnInRouteError!GdnInRoute {
    if (m_rows == 0 or m_rows > MAX_M_ROWS) return error.InvalidShape;
    return switch (fmt) {
        .hint8 => if (m_rows == 1) .inline_rot_m1 else .rot_and_ab_gemv,
        .hint4v2, .hint5v2, .hint6v2 => .rot_and_ab_gemv,
        .unsupported => error.UnsupportedGdnInFormat,
    };
}

pub const GdnInInlineRotM1Spec = struct {
    /// Unrotated input activations `[1, 2048]`, BF16, row-contiguous, 16-byte aligned.
    x: qs.Tensor,
    /// Joined INT8 `in_proj_qkvz` weights `[N, 2048]` (`N = 12288`), row-contiguous, 16-byte aligned.
    w_q: qs.Tensor,
    /// Per-256-block FP32 scales `[8, N]`, row-contiguous, 4-byte aligned.
    w_s: qs.Tensor,
    /// Pre-transposed joined `a`/`b` weights `[2048, 64]`, BF16, row-contiguous.
    w_ab: qs.Tensor,
    /// Projected `qkvz` output `[1, N]`, BF16, row-contiguous, non-aliasing.
    qkvz_out: qs.Tensor,
    /// Projected `a` output `[1, 1, 32]`, BF16, row-contiguous, non-aliasing.
    a_out: qs.Tensor,
    /// Projected `b` output `[1, 1, 32]`, BF16, row-contiguous, non-aliasing.
    b_out: qs.Tensor,
};

pub const GdnInInlineRotM1Result = struct {
    qkvz: nax_int8.dispatch.DispatchResult,
    ab: common.DispatchResult,
};

pub const GdnInInlineRotDispatchError = common.DispatchError || nax_int8.dispatch.DispatchError || error{
    UnsupportedGdnInRowCount,
};

const GdnInInlineRotFacts = struct {
    x: op_contract.ArgFacts,
    w_qkvz_q: op_contract.ArgFacts,
    w_qkvz_s: op_contract.ArgFacts,
    w_ab: op_contract.ArgFacts,
    qkvz_out: op_contract.ArgFacts,
    a_out: op_contract.ArgFacts,
    b_out: op_contract.ArgFacts,
};

fn validateGdnInInlineRotM1Facts(f: GdnInInlineRotFacts) (op_contract.Error || error{UnsupportedGdnInRowCount})!void {
    if (f.x.ndim == 2 and f.x.shape[0] > 1 and f.x.shape[0] <= MAX_M_ROWS) {
        return error.UnsupportedGdnInRowCount;
    }

    const gemv_facts: op_contract.Facts(nax_int8.dispatch.GemvArg) = .init(.{
        .x_in = f.x,
        .w_q = f.w_qkvz_q,
        .w_s = f.w_qkvz_s,
        .y_out = f.qkvz_out,
    });
    const vg = try op_contract.validate(&nax_int8.dispatch.GEMV_INLROT_M1_CONTRACT, .metal, &gemv_facts, {});
    if (vg.dims.m != 1 or vg.dims.k != SUPPORTED_K) return error.InvalidShape;

    const ab_facts: op_contract.Facts(AbOnlyArg) = .init(.{
        .x = f.x,
        .w_ab = f.w_ab,
        .a_out = f.a_out,
        .b_out = f.b_out,
    });
    const va = try op_contract.validate(&AB_ONLY_CONTRACT, .metal, &ab_facts, {});
    if (va.dims.m_rows != 1) return error.InvalidShape;

    // Cross-dispatch non-aliasing (both kernels run concurrently with no barrier between them).
    if (try op_contract.overlaps(f.qkvz_out, f.w_ab) or
        try op_contract.overlaps(f.qkvz_out, f.a_out) or
        try op_contract.overlaps(f.qkvz_out, f.b_out) or
        try op_contract.overlaps(f.a_out, f.w_qkvz_q) or
        try op_contract.overlaps(f.a_out, f.w_qkvz_s) or
        try op_contract.overlaps(f.b_out, f.w_qkvz_q) or
        try op_contract.overlaps(f.b_out, f.w_qkvz_s))
    {
        return error.InvalidShape;
    }
}

/// Prewarms both pipelines for `M = 1` HINT8 `gdn_in` (`nax_int8_gemv_inlrot_i8_b256f_fast1_m1_bf16`
/// specialized on `(n_qkvz, k_dim)` + `gdn_ab_only_parity_2048_32_bf16`).
pub fn prewarmGdnInInlineRotM1Fc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    n_qkvz: u32,
    k_dim: u32,
) GdnInInlineRotDispatchError!void {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (k_dim != SUPPORTED_K) return error.InvalidShape;
    _ = try nax_int8.dispatch.prewarmGemvInlineRotM1Fc(dev, cache, n_qkvz, k_dim);
    _ = try prewarmAbOnlyParity(dev, cache);
}

fn encodeGdnInInlineRotM1Impl(
    comptime require_fc: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: GdnInInlineRotM1Spec,
) GdnInInlineRotDispatchError!GdnInInlineRotM1Result {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    try validateGdnInInlineRotM1Facts(.{
        .x = spec.x.facts(),
        .w_qkvz_q = spec.w_q.facts(),
        .w_qkvz_s = spec.w_s.facts(),
        .w_ab = spec.w_ab.facts(),
        .qkvz_out = spec.qkvz_out.facts(),
        .a_out = spec.a_out.facts(),
        .b_out = spec.b_out.facts(),
    });
    // Fail closed atomically before the first launch if either half was not prewarmed.
    if (comptime require_fc) {
        _ = try requirePreparedAbOnlyParity(dev, cache);
        _ = try nax_int8.dispatch.requirePreparedGemvInlineRotM1Fc(
            dev,
            cache,
            @intCast(spec.w_q.shape[0]),
            @intCast(spec.w_q.shape[1]),
        );
    }
    // Launch 4-TG `ab_only` FIRST and `qkvz` SECOND (0 barrier between them) so `ab_only` runs
    // inside wave 1 alongside `qkvz` instead of hanging off the wave-10 tail of `qkvz`.
    const ab_res = try encodeAbOnlyParityImpl(require_fc, dev, cache, enc, .{
        .x = spec.x,
        .w_ab = spec.w_ab,
        .a_out = spec.a_out,
        .b_out = spec.b_out,
    });
    const gemv_spec: nax_int8.dispatch.GemvSpec = .{
        .x_in = spec.x,
        .w_q = spec.w_q,
        .w_s = spec.w_s,
        .y_out = spec.qkvz_out,
    };
    const qkvz_res = if (comptime require_fc)
        try nax_int8.dispatch.encodeGemvInlineRotM1Fc(dev, cache, enc, gemv_spec)
    else
        try nax_int8.dispatch.encodeGemvInlineRotM1(dev, cache, enc, gemv_spec);
    return .{ .qkvz = qkvz_res, .ab = ab_res };
}

/// Fail-closed single-entry `M = 1` HINT8 `gdn_in` encoder (prewarmed FC path).
/// Atomically validates both contracts and cross-dispatch non-aliasing, then encodes inline-FWHT
/// `in_proj_qkvz` (`fast1`, `BN=16`) and 4-TG `gdn_ab_only_parity_2048_32_bf16` concurrently on
/// `enc` with zero barrier between them and zero `x_rot` write.
/// Caller MUST issue `enc.memoryBarrierBuffers()` before downstream `GdnStepSplit4` reads
/// `qkvz_out`, `a_out`, or `b_out`.
pub fn encodeGdnInInlineRotM1Fc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: GdnInInlineRotM1Spec,
) GdnInInlineRotDispatchError!GdnInInlineRotM1Result {
    return encodeGdnInInlineRotM1Impl(true, dev, cache, enc, spec);
}

/// Unspecialized runtime-Params single-entry `M = 1` HINT8 `gdn_in` encoder (for tests and callers
/// without model-fixed FC prewarm).
pub fn encodeGdnInInlineRotM1(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: GdnInInlineRotM1Spec,
) GdnInInlineRotDispatchError!GdnInInlineRotM1Result {
    return encodeGdnInInlineRotM1Impl(false, dev, cache, enc, spec);
}

test "gdn/rot_and_ab: comptime ABI slots and fail-closed contract" {
    const root = graphs.graph_gdn_rot_and_ab_2048_32_bf16.single;
    try std.testing.expectEqual(@as(u32, 0), comptime common.bufSlot(root, "x"));
    try std.testing.expectEqual(@as(u32, 4), comptime common.bufSlot(root, "b_out"));
    try std.testing.expectEqual(@as(u32, 5), comptime common.paramsSlot(root));

    const ok: op_contract.Facts(RotAndAbArg) = .init(.{
        .x = common.makeFakeFacts(&.{ 8, 2048 }, .bfloat16, 1),
        .w_ab = common.makeFakeFacts(&.{ 2048, 64 }, .bfloat16, 2),
        .x_rot = common.makeFakeFacts(&.{ 8, 2048 }, .bfloat16, 3),
        .a_out = common.makeFakeFacts(&.{ 1, 8, 32 }, .bfloat16, 4),
        .b_out = common.makeFakeFacts(&.{ 1, 8, 32 }, .bfloat16, 5),
    });
    const v = try op_contract.validate(&ROT_AND_AB_CONTRACT, .metal, &ok, {});
    try std.testing.expectEqual(@as(u32, 8), v.dims.m_rows);

    var bad_k = ok;
    bad_k.set(.x, common.makeFakeFacts(&.{ 8, 1024 }, .bfloat16, 1));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROT_AND_AB_CONTRACT, .metal, &bad_k, {}));

    // AB-only parity comptime ABI slots + contract checks.
    const ab_root = graphs.graph_gdn_ab_only_parity_2048_32_bf16.single;
    try std.testing.expectEqual(@as(u32, 0), comptime common.bufSlot(ab_root, "x"));
    try std.testing.expectEqual(@as(u32, 1), comptime common.bufSlot(ab_root, "w_ab"));
    try std.testing.expectEqual(@as(u32, 2), comptime common.bufSlot(ab_root, "a_out"));
    try std.testing.expectEqual(@as(u32, 3), comptime common.bufSlot(ab_root, "b_out"));
    try std.testing.expectEqual(@as(u32, 4), comptime common.paramsSlot(ab_root));

    const ab_ok: op_contract.Facts(AbOnlyArg) = .init(.{
        .x = common.makeFakeFacts(&.{ 1, 2048 }, .bfloat16, 1),
        .w_ab = common.makeFakeFacts(&.{ 2048, 64 }, .bfloat16, 2),
        .a_out = common.makeFakeFacts(&.{ 1, 1, 32 }, .bfloat16, 3),
        .b_out = common.makeFakeFacts(&.{ 1, 1, 32 }, .bfloat16, 4),
    });
    const ab_v = try op_contract.validate(&AB_ONLY_CONTRACT, .metal, &ab_ok, {});
    try std.testing.expectEqual(@as(u32, 1), ab_v.dims.m_rows);

    var ab_bad_align = ab_ok;
    var x_unaligned = common.makeFakeFacts(&.{ 1, 2048 }, .bfloat16, 1);
    x_unaligned.byte_offset = 4;
    ab_bad_align.set(.x, x_unaligned);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&AB_ONLY_CONTRACT, .metal, &ab_bad_align, {}));

    var ab_alias = ab_ok;
    ab_alias.set(.b_out, common.makeFakeFacts(&.{ 1, 1, 32 }, .bfloat16, 3));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&AB_ONLY_CONTRACT, .metal, &ab_alias, {}));

    // Single-entry M=1 HINT8 GDN-in validation + cross-dispatch aliasing refusals.
    const gdn_in_ok: GdnInInlineRotFacts = .{
        .x = common.makeFakeFacts(&.{ 1, 2048 }, .bfloat16, 1),
        .w_qkvz_q = common.makeFakeFacts(&.{ 12288, 2048 }, .int8, 2),
        .w_qkvz_s = common.makeFakeFacts(&.{ 8, 12288 }, .float32, 3),
        .w_ab = common.makeFakeFacts(&.{ 2048, 64 }, .bfloat16, 4),
        .qkvz_out = common.makeFakeFacts(&.{ 1, 12288 }, .bfloat16, 5),
        .a_out = common.makeFakeFacts(&.{ 1, 1, 32 }, .bfloat16, 6),
        .b_out = common.makeFakeFacts(&.{ 1, 1, 32 }, .bfloat16, 7),
    };
    try validateGdnInInlineRotM1Facts(gdn_in_ok);

    // M = 2 refused with named error (M >= 2 keeps served RotAndAbParity + Gemv until timed).
    var bad_m2 = gdn_in_ok;
    bad_m2.x = common.makeFakeFacts(&.{ 2, 2048 }, .bfloat16, 1);
    bad_m2.qkvz_out = common.makeFakeFacts(&.{ 2, 12288 }, .bfloat16, 5);
    bad_m2.a_out = common.makeFakeFacts(&.{ 1, 2, 32 }, .bfloat16, 6);
    bad_m2.b_out = common.makeFakeFacts(&.{ 1, 2, 32 }, .bfloat16, 7);
    try std.testing.expectError(error.UnsupportedGdnInRowCount, validateGdnInInlineRotM1Facts(bad_m2));

    // AOT served-bundle list includes AB_ONLY_PARITY_BUNDLE alongside both rot_and_ab bundles.
    const served = allServedBundles();
    try std.testing.expectEqual(@as(usize, 3), served.len);
    var found_ab_only = false;
    for (served) |b| {
        if (std.mem.eql(u8, b.fn_name_z, AB_ONLY_PARITY_BUNDLE.fn_name_z)) found_ab_only = true;
    }
    try std.testing.expect(found_ab_only);

    // Cross-dispatch output aliasing (qkvz_out overlaps a_out in same arena buffer).
    var bad_cross = gdn_in_ok;
    bad_cross.a_out = common.makeFakeFacts(&.{ 1, 1, 32 }, .bfloat16, 5);
    bad_cross.a_out.byte_offset = 128;
    try std.testing.expectError(error.InvalidShape, validateGdnInInlineRotM1Facts(bad_cross));

    // Disjoint sub-views inside the same arena buffer MUST pass.
    var same_arena = gdn_in_ok;
    same_arena.a_out = common.makeFakeFacts(&.{ 1, 1, 32 }, .bfloat16, 5);
    same_arena.a_out.byte_offset = 12288 * 2;
    same_arena.b_out = common.makeFakeFacts(&.{ 1, 1, 32 }, .bfloat16, 5);
    same_arena.b_out.byte_offset = 12288 * 2 + 64;
    try validateGdnInInlineRotM1Facts(same_arena);

    // Single-owner `selectGdnInRoute` policy pinning:
    try std.testing.expectEqual(GdnInRoute.inline_rot_m1, try selectGdnInRoute(.hint8, 1));
    for ([_]u32{ 2, 4, 8, MAX_M_ROWS }) |m| {
        try std.testing.expectEqual(GdnInRoute.rot_and_ab_gemv, try selectGdnInRoute(.hint8, m));
    }
    for ([_]GdnInTrunkFormat{ .hint4v2, .hint5v2, .hint6v2 }) |fmt| {
        for ([_]u32{ 1, 2, 8, MAX_M_ROWS }) |m| {
            try std.testing.expectEqual(GdnInRoute.rot_and_ab_gemv, try selectGdnInRoute(fmt, m));
        }
    }
    try std.testing.expectError(error.InvalidShape, selectGdnInRoute(.hint8, 0));
    try std.testing.expectError(error.InvalidShape, selectGdnInRoute(.hint8, MAX_M_ROWS + 1));
    try std.testing.expectError(error.UnsupportedGdnInFormat, selectGdnInRoute(.unsupported, 1));
    try std.testing.expectError(error.UnsupportedGdnInFormat, selectGdnInRoute(.unsupported, 4));
}
