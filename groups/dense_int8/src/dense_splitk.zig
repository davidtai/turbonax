// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for Split-K `DenseInt8FoldCore` (`SPLIT in {2, 4}`)
//! and `DenseSplitKReduceCore` (plain f32, `WROW=1` B/R f32, `INT8=1` i32 scale epilogues).
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. `encodeDenseFoldSplitKAndReduce`
//! issues `enc.memoryBarrierBuffers()` between the split-K producer and reducer. Callers invoking
//! `encodeDenseFoldSplitK` and `encodeDenseSplitKReduce` separately MUST issue a buffer barrier
//! between them and before any downstream consumer reads `y`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");
const dense_fold = @import("dense_fold.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const FOLD_TG_THREADS: u32 = graphs.FOLD_TG_THREADS;
pub const REDUCE_TG_THREADS: u32 = graphs.SPLITK_REDUCE_TG_THREADS;
pub const FB_BLOCK: u32 = graphs.FB_BLOCK;
pub const MIN_M: u32 = graphs.FOLD_MIN_M;
pub const MAX_M: u32 = graphs.FOLD_MAX_M;
pub const MIN_SPLITS: u32 = graphs.SPLITK_MIN_SPLITS;
pub const MAX_SPLITS: u32 = graphs.SPLITK_MAX_SPLITS;

pub const DenseFoldSplitKSchedule = enum(u8) {
    m2_128x64_sg8_s3,
    m2_64x128_sg8_s3_2d,
    m2_64x128_sg8_s0,
};

pub const DenseFoldSplitKSpec = struct {
    /// Quantized activations `[M, K]`, INT8, row-contiguous.
    x: qs.Tensor,
    /// Quantized weights `[N, K]`, INT8, row-contiguous.
    w: qs.Tensor,
    /// Block-major activation scales `[K / 256, M]`, F32, row-contiguous.
    xs: qs.Tensor,
    /// Block-major weight scales `[K / 256, N]`, F32, row-contiguous.
    ws: qs.Tensor,
    /// Slice partial sums `[n_splits * M, N]`, F32, row-contiguous, non-aliasing.
    part: qs.Tensor,
    /// Split-K factor (`2` or `4`).
    n_splits: u32,
    /// Tile/swizzle schedule.
    schedule: DenseFoldSplitKSchedule = .m2_64x128_sg8_s3_2d,
};

pub const DenseFoldSplitKArg = enum(u8) { x, w, xs, ws, part };

pub const DenseFoldSplitKDims = struct {
    m_rows: u32,
    n_cols: u32,
    k_dim: u32,
    n_splits: u32,
};

fn isSupportedSplitKCombo(sched: DenseFoldSplitKSchedule, k_dim: u32, n_splits: u32) bool {
    return switch (sched) {
        .m2_128x64_sg8_s3 => (n_splits == 2 or n_splits == 4) and (k_dim == 2048 or k_dim == 4096),
        .m2_64x128_sg8_s3_2d => (n_splits == 2 and (k_dim == 1024 or k_dim == 2048 or k_dim == 4096)) or
            (n_splits == 4 and (k_dim == 2048 or k_dim == 4096)),
        .m2_64x128_sg8_s0 => (n_splits == 2 and (k_dim == 1024 or k_dim == 2048)) or
            (n_splits == 4 and k_dim == 2048),
    };
}

const SplitKProducerExtra = struct {
    n_splits: u32,
    schedule: DenseFoldSplitKSchedule,
};

fn validateDenseFoldSplitKDims(
    facts: *const op_contract.Facts(DenseFoldSplitKArg),
    extra: SplitKProducerExtra,
) op_contract.Error!op_contract.Need(DenseFoldSplitKArg, DenseFoldSplitKDims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const wf = facts.get(.w) orelse return error.InvalidShape;
    const xsf = facts.get(.xs) orelse return error.InvalidShape;
    const wsf = facts.get(.ws) orelse return error.InvalidShape;
    const pf = facts.get(.part) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n = try op_contract.checkedPosDimU32(wf.shape[0]);
    if (m < MIN_M or m > MAX_M) return error.InvalidShape;
    if (wf.shape[1] != xf.shape[1]) return error.InvalidShape;
    if (!isSupportedSplitKCombo(extra.schedule, k, extra.n_splits)) return error.InvalidShape;
    const nb = k / FB_BLOCK;

    if (xsf.shape[0] != @as(i32, @intCast(nb)) or xsf.shape[1] != xf.shape[0]) return error.InvalidShape;
    if (wsf.shape[0] != @as(i32, @intCast(nb)) or wsf.shape[1] != wf.shape[0]) return error.InvalidShape;
    const sm = try op_contract.checkedMulU64(extra.n_splits, m);
    if (sm > std.math.maxInt(i32)) return error.InvalidShape;
    if (pf.shape[0] != @as(i32, @intCast(sm)) or pf.shape[1] != wf.shape[0]) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(xsf, 4) or
        !op_contract.isByteOffsetAligned(wsf, 4) or
        !op_contract.isByteOffsetAligned(pf, 4))
    {
        return error.InvalidShape;
    }

    const x_elems = try op_contract.checkedMulU64(m, k);
    const w_elems = try op_contract.checkedMulU64(n, k);
    const xs_elems = try op_contract.checkedMulU64(nb, m);
    const ws_elems = try op_contract.checkedMulU64(nb, n);
    const part_elems = try op_contract.checkedMulU64(sm, n);

    return .{
        .dims = .{ .m_rows = m, .n_cols = n, .k_dim = k, .n_splits = extra.n_splits },
        .elems = .init(.{
            .x = x_elems,
            .w = w_elems,
            .xs = xs_elems,
            .ws = ws_elems,
            .part = part_elems,
        }),
    };
}

pub const DENSE_FOLD_SPLITK_CONTRACT: op_contract.OpContract(
    DenseFoldSplitKArg,
    common.Route,
    SplitKProducerExtra,
    DenseFoldSplitKDims,
) = .{
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xs = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ws = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .part = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.dense_i8_fold_128x64_sg8_s3_k2048_sp2_f32_metal_fn,
            fusion_gen.dense_i8_fold_128x64_sg8_s3_k4096_sp2_f32_metal_fn,
            fusion_gen.dense_i8_fold_128x64_sg8_s3_k2048_sp4_f32_metal_fn,
            fusion_gen.dense_i8_fold_128x64_sg8_s3_k4096_sp4_f32_metal_fn,
            fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k1024_sp2_f32_metal_fn,
            fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k2048_sp2_f32_metal_fn,
            fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k4096_sp2_f32_metal_fn,
            fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k2048_sp4_f32_metal_fn,
            fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k4096_sp4_f32_metal_fn,
            fusion_gen.dense_i8_fold_64x128_sg8_s0_k1024_sp2_f32_metal_fn,
            fusion_gen.dense_i8_fold_64x128_sg8_s0_k2048_sp2_f32_metal_fn,
            fusion_gen.dense_i8_fold_64x128_sg8_s0_k2048_sp4_f32_metal_fn,
        },
    }),
    .dims = validateDenseFoldSplitKDims,
};

pub fn foldSplitKGridTgs(comptime bm: u32, comptime bn: u32, comptime swz: u5, comptime order2d: bool, m: u32, n: u32, n_splits: u32) u32 {
    return dense_fold.foldGridTgs(bm, bn, swz, order2d, m, n) * n_splits;
}

fn dispatchFoldSplitKGraph(
    comptime root: @import("quickgroup_fusion").tree.Root,
    comptime bm: u32,
    comptime bn: u32,
    comptime swz: u5,
    comptime order2d: bool,
    bundle: qs.KernelBundle,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    ticket: anytype,
    spec: DenseFoldSplitKSpec,
    dims: DenseFoldSplitKDims,
) common.DispatchError!common.DispatchResult {
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = graphs.foldSplitSmemBytes(dims.k_dim, dims.n_splits),
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < FOLD_TG_THREADS) return error.OccupancyFloorFailed;

    const grid: [3]u32 = .{ foldSplitKGridTgs(bm, bn, swz, order2d, dims.m_rows, dims.n_cols, dims.n_splits), 1, 1 };
    const tg: [3]u32 = .{ FOLD_TG_THREADS, 1, 1 };
    const p: graphs.DenseFoldParams = .{ .m_rows = dims.m_rows, .n_cols = dims.n_cols, .k_dim = dims.k_dim };

    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(spec.x, comptime common.bufSlot(root, "x"));
    try enc.setTensorReadOnly(spec.w, comptime common.bufSlot(root, "w"));
    try enc.setTensorReadOnly(spec.xs, comptime common.bufSlot(root, "xs"));
    try enc.setTensorReadOnly(spec.ws, comptime common.bufSlot(root, "ws"));
    try enc.setTensor(spec.part, comptime common.bufSlot(root, "part"));
    try enc.setValue(graphs.DenseFoldParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .graph_name = common.graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

pub fn encodeDenseFoldSplitK(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: DenseFoldSplitKSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(DenseFoldSplitKArg) = .init(.{
        .x = spec.x.facts(),
        .w = spec.w.facts(),
        .xs = spec.xs.facts(),
        .ws = spec.ws.facts(),
        .part = spec.part.facts(),
    });
    const v = try op_contract.validate(&DENSE_FOLD_SPLITK_CONTRACT, .metal, &facts, .{
        .n_splits = spec.n_splits,
        .schedule = spec.schedule,
    });

    return switch (spec.schedule) {
        .m2_128x64_sg8_s3 => switch (v.dims.n_splits) {
            2 => switch (v.dims.k_dim) {
                2048 => dispatchFoldSplitKGraph(graphs.graph_dense_i8_fold_128x64_sg8_s3_k2048_sp2_f32.single, 128, 64, 3, false, .{ .fn_name_z = fusion_gen.dense_i8_fold_128x64_sg8_s3_k2048_sp2_f32_metal_fn, .msl_source = fusion_gen.dense_i8_fold_128x64_sg8_s3_k2048_sp2_f32_metal_msl, .math_mode = fusion_gen.dense_i8_fold_128x64_sg8_s3_k2048_sp2_f32_metal_math_mode }, dev, cache, enc, v.ticket(), spec, v.dims),
                4096 => dispatchFoldSplitKGraph(graphs.graph_dense_i8_fold_128x64_sg8_s3_k4096_sp2_f32.single, 128, 64, 3, false, .{ .fn_name_z = fusion_gen.dense_i8_fold_128x64_sg8_s3_k4096_sp2_f32_metal_fn, .msl_source = fusion_gen.dense_i8_fold_128x64_sg8_s3_k4096_sp2_f32_metal_msl, .math_mode = fusion_gen.dense_i8_fold_128x64_sg8_s3_k4096_sp2_f32_metal_math_mode }, dev, cache, enc, v.ticket(), spec, v.dims),
                else => error.InvalidShape,
            },
            4 => switch (v.dims.k_dim) {
                2048 => dispatchFoldSplitKGraph(graphs.graph_dense_i8_fold_128x64_sg8_s3_k2048_sp4_f32.single, 128, 64, 3, false, .{ .fn_name_z = fusion_gen.dense_i8_fold_128x64_sg8_s3_k2048_sp4_f32_metal_fn, .msl_source = fusion_gen.dense_i8_fold_128x64_sg8_s3_k2048_sp4_f32_metal_msl, .math_mode = fusion_gen.dense_i8_fold_128x64_sg8_s3_k2048_sp4_f32_metal_math_mode }, dev, cache, enc, v.ticket(), spec, v.dims),
                4096 => dispatchFoldSplitKGraph(graphs.graph_dense_i8_fold_128x64_sg8_s3_k4096_sp4_f32.single, 128, 64, 3, false, .{ .fn_name_z = fusion_gen.dense_i8_fold_128x64_sg8_s3_k4096_sp4_f32_metal_fn, .msl_source = fusion_gen.dense_i8_fold_128x64_sg8_s3_k4096_sp4_f32_metal_msl, .math_mode = fusion_gen.dense_i8_fold_128x64_sg8_s3_k4096_sp4_f32_metal_math_mode }, dev, cache, enc, v.ticket(), spec, v.dims),
                else => error.InvalidShape,
            },
            else => error.InvalidShape,
        },
        .m2_64x128_sg8_s3_2d => switch (v.dims.n_splits) {
            2 => switch (v.dims.k_dim) {
                1024 => dispatchFoldSplitKGraph(graphs.graph_dense_i8_fold_64x128_sg8_s3_2d_k1024_sp2_f32.single, 64, 128, 3, true, .{ .fn_name_z = fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k1024_sp2_f32_metal_fn, .msl_source = fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k1024_sp2_f32_metal_msl, .math_mode = fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k1024_sp2_f32_metal_math_mode }, dev, cache, enc, v.ticket(), spec, v.dims),
                2048 => dispatchFoldSplitKGraph(graphs.graph_dense_i8_fold_64x128_sg8_s3_2d_k2048_sp2_f32.single, 64, 128, 3, true, .{ .fn_name_z = fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k2048_sp2_f32_metal_fn, .msl_source = fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k2048_sp2_f32_metal_msl, .math_mode = fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k2048_sp2_f32_metal_math_mode }, dev, cache, enc, v.ticket(), spec, v.dims),
                4096 => dispatchFoldSplitKGraph(graphs.graph_dense_i8_fold_64x128_sg8_s3_2d_k4096_sp2_f32.single, 64, 128, 3, true, .{ .fn_name_z = fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k4096_sp2_f32_metal_fn, .msl_source = fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k4096_sp2_f32_metal_msl, .math_mode = fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k4096_sp2_f32_metal_math_mode }, dev, cache, enc, v.ticket(), spec, v.dims),
                else => error.InvalidShape,
            },
            4 => switch (v.dims.k_dim) {
                2048 => dispatchFoldSplitKGraph(graphs.graph_dense_i8_fold_64x128_sg8_s3_2d_k2048_sp4_f32.single, 64, 128, 3, true, .{ .fn_name_z = fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k2048_sp4_f32_metal_fn, .msl_source = fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k2048_sp4_f32_metal_msl, .math_mode = fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k2048_sp4_f32_metal_math_mode }, dev, cache, enc, v.ticket(), spec, v.dims),
                4096 => dispatchFoldSplitKGraph(graphs.graph_dense_i8_fold_64x128_sg8_s3_2d_k4096_sp4_f32.single, 64, 128, 3, true, .{ .fn_name_z = fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k4096_sp4_f32_metal_fn, .msl_source = fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k4096_sp4_f32_metal_msl, .math_mode = fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k4096_sp4_f32_metal_math_mode }, dev, cache, enc, v.ticket(), spec, v.dims),
                else => error.InvalidShape,
            },
            else => error.InvalidShape,
        },
        .m2_64x128_sg8_s0 => switch (v.dims.n_splits) {
            2 => switch (v.dims.k_dim) {
                1024 => dispatchFoldSplitKGraph(graphs.graph_dense_i8_fold_64x128_sg8_s0_k1024_sp2_f32.single, 64, 128, 0, false, .{ .fn_name_z = fusion_gen.dense_i8_fold_64x128_sg8_s0_k1024_sp2_f32_metal_fn, .msl_source = fusion_gen.dense_i8_fold_64x128_sg8_s0_k1024_sp2_f32_metal_msl, .math_mode = fusion_gen.dense_i8_fold_64x128_sg8_s0_k1024_sp2_f32_metal_math_mode }, dev, cache, enc, v.ticket(), spec, v.dims),
                2048 => dispatchFoldSplitKGraph(graphs.graph_dense_i8_fold_64x128_sg8_s0_k2048_sp2_f32.single, 64, 128, 0, false, .{ .fn_name_z = fusion_gen.dense_i8_fold_64x128_sg8_s0_k2048_sp2_f32_metal_fn, .msl_source = fusion_gen.dense_i8_fold_64x128_sg8_s0_k2048_sp2_f32_metal_msl, .math_mode = fusion_gen.dense_i8_fold_64x128_sg8_s0_k2048_sp2_f32_metal_math_mode }, dev, cache, enc, v.ticket(), spec, v.dims),
                else => error.InvalidShape,
            },
            4 => switch (v.dims.k_dim) {
                2048 => dispatchFoldSplitKGraph(graphs.graph_dense_i8_fold_64x128_sg8_s0_k2048_sp4_f32.single, 64, 128, 0, false, .{ .fn_name_z = fusion_gen.dense_i8_fold_64x128_sg8_s0_k2048_sp4_f32_metal_fn, .msl_source = fusion_gen.dense_i8_fold_64x128_sg8_s0_k2048_sp4_f32_metal_msl, .math_mode = fusion_gen.dense_i8_fold_64x128_sg8_s0_k2048_sp4_f32_metal_math_mode }, dev, cache, enc, v.ticket(), spec, v.dims),
                else => error.InvalidShape,
            },
            else => error.InvalidShape,
        },
    };
}

// ── Split-K Reduction (`DenseSplitKReduceCore`, mirrors `src/kernels/reduce.metal`) ──

pub const SplitKReduceMode = enum(u8) {
    /// `WROW=0, INT8=0`: `y[i] = T(sum_{s=0}^{S-1} part_f32[s*M*N + i])`.
    plain_f32,
    /// `WROW=1, INT8=0` (B/R fold): `y[i] = T((sum_{s=0}^{S-1} part_f32[s*M*N + i]) * ws[i % N])`.
    wrow_f32,
    /// `WROW=0, INT8=1` (row INT8): `y[i] = T(float(sum_{s=0}^{S-1} part_i32[s*M*N + i]) * xs[i / N] * ws[i % N])`.
    i32_scale,
};

pub const DenseSplitKReduceSpec = struct {
    /// Partial sums `[n_splits * M, N]` (`float32` for `plain_f32`/`wrow_f32`, `int32` for `i32_scale`).
    part: qs.Tensor,
    /// Row activation scales `[M]` (`float32`), required iff `mode == .i32_scale`.
    xs: ?qs.Tensor = null,
    /// Column weight scales `[N]` (`float32`), required iff `mode == .wrow_f32` or `mode == .i32_scale`.
    ws: ?qs.Tensor = null,
    /// Output `[M, N]` (`bfloat16`, `float16`, or `float32`), row-contiguous, non-aliasing.
    y: qs.Tensor,
    /// Number of splits (`2..16`).
    n_splits: u32,
    /// Reduction epilogue mode.
    mode: SplitKReduceMode = .plain_f32,
};

pub const DenseSplitKReduceArg = enum(u8) { part, xs, ws, y };

pub const DenseSplitKReduceDims = struct {
    m_rows: u32,
    n_cols: u32,
    n_splits: u32,
    total_elems: u32,
    out_dtype: qs.DType,
};

const ReduceExtra = struct {
    n_splits: u32,
    mode: SplitKReduceMode,
};

fn validateSplitKReduceDims(
    facts: *const op_contract.Facts(DenseSplitKReduceArg),
    extra: ReduceExtra,
) op_contract.Error!op_contract.Need(DenseSplitKReduceArg, DenseSplitKReduceDims) {
    if (extra.n_splits < MIN_SPLITS or extra.n_splits > MAX_SPLITS) return error.InvalidShape;
    const pf = facts.get(.part) orelse return error.InvalidShape;
    const yf = facts.get(.y) orelse return error.InvalidShape;
    const xsf = facts.get(.xs);
    const wsf = facts.get(.ws);

    switch (extra.mode) {
        .plain_f32 => {
            if (pf.dtype != .float32) return error.InvalidDType;
            if (xsf != null or wsf != null) return error.InvalidShape;
        },
        .wrow_f32 => {
            if (pf.dtype != .float32) return error.InvalidDType;
            if (xsf != null or wsf == null) return error.InvalidShape;
        },
        .i32_scale => {
            if (pf.dtype != .int32) return error.InvalidDType;
            if (xsf == null or wsf == null) return error.InvalidShape;
        },
    }

    const m = try op_contract.checkedPosDimU32(yf.shape[0]);
    const n = try op_contract.checkedPosDimU32(yf.shape[1]);
    const sm = try op_contract.checkedMulU64(extra.n_splits, m);
    if (sm > std.math.maxInt(i32)) return error.InvalidShape;
    if (pf.shape[0] != @as(i32, @intCast(sm)) or pf.shape[1] != yf.shape[1]) return error.InvalidShape;

    const total64 = try op_contract.checkedMulU64(m, n);
    if (total64 > std.math.maxInt(u32)) return error.InvalidShape;
    const total: u32 = @intCast(total64);

    if (!op_contract.isByteOffsetAligned(pf, 4)) return error.InvalidShape;
    const y_align: usize = if (yf.dtype == .float32) 4 else 2;
    if (!op_contract.isByteOffsetAligned(yf, y_align)) return error.InvalidShape;

    var xs_elems: u64 = 0;
    if (xsf) |xf| {
        if (xf.dtype != .float32 or xf.ndim != 1 or xf.shape[0] != yf.shape[0]) return error.InvalidShape;
        if (!op_contract.isByteOffsetAligned(xf, 4)) return error.InvalidShape;
        xs_elems = m;
    }
    var ws_elems: u64 = 0;
    if (wsf) |wf| {
        if (wf.dtype != .float32 or wf.ndim != 1 or wf.shape[0] != yf.shape[1]) return error.InvalidShape;
        if (!op_contract.isByteOffsetAligned(wf, 4)) return error.InvalidShape;
        ws_elems = n;
    }

    const part_elems = try op_contract.checkedMulU64(sm, n);
    return .{
        .dims = .{
            .m_rows = m,
            .n_cols = n,
            .n_splits = extra.n_splits,
            .total_elems = total,
            .out_dtype = yf.dtype,
        },
        .elems = .init(.{
            .part = part_elems,
            .xs = xs_elems,
            .ws = ws_elems,
            .y = total64,
        }),
    };
}

const REDUCE_PART_DTYPES: op_contract.DTypeSet = op_contract.DTypeSet.fromSlice(&.{ .float32, .int32 });
const REDUCE_OUT_DTYPES: op_contract.DTypeSet = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float16, .float32 });

pub const DENSE_SPLITK_REDUCE_CONTRACT: op_contract.OpContract(
    DenseSplitKReduceArg,
    common.Route,
    ReduceExtra,
    DenseSplitKReduceDims,
) = .{
    .args = .init(.{
        .part = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = REDUCE_PART_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xs = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ws = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = REDUCE_OUT_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.dense_splitk_reduce_f32_bf16_metal_fn,
            fusion_gen.dense_splitk_reduce_f32_f16_metal_fn,
            fusion_gen.dense_splitk_reduce_f32_f32_metal_fn,
            fusion_gen.dense_splitk_reduce_wrow_f32_bf16_metal_fn,
            fusion_gen.dense_splitk_reduce_wrow_f32_f16_metal_fn,
            fusion_gen.dense_splitk_reduce_wrow_f32_f32_metal_fn,
            fusion_gen.dense_splitk_reduce_i32_scale_bf16_metal_fn,
            fusion_gen.dense_splitk_reduce_i32_scale_f16_metal_fn,
            fusion_gen.dense_splitk_reduce_i32_scale_f32_metal_fn,
        },
    }),
    .dims = validateSplitKReduceDims,
};

fn dispatchReduceGraph(
    comptime root: @import("quickgroup_fusion").tree.Root,
    comptime has_xs: bool,
    comptime has_ws: bool,
    bundle: qs.KernelBundle,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    ticket: anytype,
    spec: DenseSplitKReduceSpec,
    dims: DenseSplitKReduceDims,
) common.DispatchError!common.DispatchResult {
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = 0,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < REDUCE_TG_THREADS) return error.OccupancyFloorFailed;

    const grid: [3]u32 = .{ common.ceilDiv(dims.total_elems, REDUCE_TG_THREADS), 1, 1 };
    const tg: [3]u32 = .{ REDUCE_TG_THREADS, 1, 1 };
    const p: graphs.DenseSplitKReduceParams = .{
        .m_rows = dims.m_rows,
        .n_cols = dims.n_cols,
        .n_splits = dims.n_splits,
    };

    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(spec.part, comptime common.bufSlot(root, "part"));
    if (comptime has_xs) {
        try enc.setTensorReadOnly(spec.xs.?, comptime common.bufSlot(root, "xs"));
    }
    if (comptime has_ws) {
        try enc.setTensorReadOnly(spec.ws.?, comptime common.bufSlot(root, "ws"));
    }
    try enc.setTensor(spec.y, comptime common.bufSlot(root, "y"));
    try enc.setValue(graphs.DenseSplitKReduceParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .graph_name = common.graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

pub fn encodeDenseSplitKReduce(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: DenseSplitKReduceSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(DenseSplitKReduceArg) = .init(.{
        .part = spec.part.facts(),
        .xs = if (spec.xs) |t| t.facts() else null,
        .ws = if (spec.ws) |t| t.facts() else null,
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&DENSE_SPLITK_REDUCE_CONTRACT, .metal, &facts, .{
        .n_splits = spec.n_splits,
        .mode = spec.mode,
    });
    return switch (spec.mode) {
        .plain_f32 => switch (v.dims.out_dtype) {
            .bfloat16 => dispatchReduceGraph(graphs.graph_dense_splitk_reduce_f32_bf16.single, false, false, .{ .fn_name_z = fusion_gen.dense_splitk_reduce_f32_bf16_metal_fn, .msl_source = fusion_gen.dense_splitk_reduce_f32_bf16_metal_msl, .math_mode = fusion_gen.dense_splitk_reduce_f32_bf16_metal_math_mode }, dev, cache, enc, v.ticket(), spec, v.dims),
            .float16 => dispatchReduceGraph(graphs.graph_dense_splitk_reduce_f32_f16.single, false, false, .{ .fn_name_z = fusion_gen.dense_splitk_reduce_f32_f16_metal_fn, .msl_source = fusion_gen.dense_splitk_reduce_f32_f16_metal_msl, .math_mode = fusion_gen.dense_splitk_reduce_f32_f16_metal_math_mode }, dev, cache, enc, v.ticket(), spec, v.dims),
            .float32 => dispatchReduceGraph(graphs.graph_dense_splitk_reduce_f32_f32.single, false, false, .{ .fn_name_z = fusion_gen.dense_splitk_reduce_f32_f32_metal_fn, .msl_source = fusion_gen.dense_splitk_reduce_f32_f32_metal_msl, .math_mode = fusion_gen.dense_splitk_reduce_f32_f32_metal_math_mode }, dev, cache, enc, v.ticket(), spec, v.dims),
            else => error.UnsupportedDType,
        },
        .wrow_f32 => switch (v.dims.out_dtype) {
            .bfloat16 => dispatchReduceGraph(graphs.graph_dense_splitk_reduce_wrow_f32_bf16.single, false, true, .{ .fn_name_z = fusion_gen.dense_splitk_reduce_wrow_f32_bf16_metal_fn, .msl_source = fusion_gen.dense_splitk_reduce_wrow_f32_bf16_metal_msl, .math_mode = fusion_gen.dense_splitk_reduce_wrow_f32_bf16_metal_math_mode }, dev, cache, enc, v.ticket(), spec, v.dims),
            .float16 => dispatchReduceGraph(graphs.graph_dense_splitk_reduce_wrow_f32_f16.single, false, true, .{ .fn_name_z = fusion_gen.dense_splitk_reduce_wrow_f32_f16_metal_fn, .msl_source = fusion_gen.dense_splitk_reduce_wrow_f32_f16_metal_msl, .math_mode = fusion_gen.dense_splitk_reduce_wrow_f32_f16_metal_math_mode }, dev, cache, enc, v.ticket(), spec, v.dims),
            .float32 => dispatchReduceGraph(graphs.graph_dense_splitk_reduce_wrow_f32_f32.single, false, true, .{ .fn_name_z = fusion_gen.dense_splitk_reduce_wrow_f32_f32_metal_fn, .msl_source = fusion_gen.dense_splitk_reduce_wrow_f32_f32_metal_msl, .math_mode = fusion_gen.dense_splitk_reduce_wrow_f32_f32_metal_math_mode }, dev, cache, enc, v.ticket(), spec, v.dims),
            else => error.UnsupportedDType,
        },
        .i32_scale => switch (v.dims.out_dtype) {
            .bfloat16 => dispatchReduceGraph(graphs.graph_dense_splitk_reduce_i32_scale_bf16.single, true, true, .{ .fn_name_z = fusion_gen.dense_splitk_reduce_i32_scale_bf16_metal_fn, .msl_source = fusion_gen.dense_splitk_reduce_i32_scale_bf16_metal_msl, .math_mode = fusion_gen.dense_splitk_reduce_i32_scale_bf16_metal_math_mode }, dev, cache, enc, v.ticket(), spec, v.dims),
            .float16 => dispatchReduceGraph(graphs.graph_dense_splitk_reduce_i32_scale_f16.single, true, true, .{ .fn_name_z = fusion_gen.dense_splitk_reduce_i32_scale_f16_metal_fn, .msl_source = fusion_gen.dense_splitk_reduce_i32_scale_f16_metal_msl, .math_mode = fusion_gen.dense_splitk_reduce_i32_scale_f16_metal_math_mode }, dev, cache, enc, v.ticket(), spec, v.dims),
            .float32 => dispatchReduceGraph(graphs.graph_dense_splitk_reduce_i32_scale_f32.single, true, true, .{ .fn_name_z = fusion_gen.dense_splitk_reduce_i32_scale_f32_metal_fn, .msl_source = fusion_gen.dense_splitk_reduce_i32_scale_f32_metal_msl, .math_mode = fusion_gen.dense_splitk_reduce_i32_scale_f32_metal_math_mode }, dev, cache, enc, v.ticket(), spec, v.dims),
            else => error.UnsupportedDType,
        },
    };
}

pub const DenseFoldSplitKAndReduceResult = struct {
    producer: common.DispatchResult,
    reducer: common.DispatchResult,
};

/// Two-pass Split-K B256F GEMM + plain f32 reduction on a single `qs.Encoder` with a buffer barrier between passes.
pub fn encodeDenseFoldSplitKAndReduce(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    producer: DenseFoldSplitKSpec,
    y: qs.Tensor,
) common.DispatchError!DenseFoldSplitKAndReduceResult {
    const prod = try encodeDenseFoldSplitK(dev, cache, enc, producer);
    enc.memoryBarrierBuffers();
    const red = try encodeDenseSplitKReduce(dev, cache, enc, .{
        .part = producer.part,
        .y = y,
        .n_splits = producer.n_splits,
        .mode = .plain_f32,
    });
    return .{ .producer = prod, .reducer = red };
}

test "dense_int8/splitk: producer and reducer contracts validate shapes, dtypes, and aliasing" {
    // Producer valid
    const ok_prod = op_contract.Facts(DenseFoldSplitKArg).init(.{
        .x = common.makeFakeFacts(&.{ 128, 2048 }, .int8, 1),
        .w = common.makeFakeFacts(&.{ 2048, 2048 }, .int8, 2),
        .xs = common.makeFakeFacts(&.{ 8, 128 }, .float32, 3),
        .ws = common.makeFakeFacts(&.{ 8, 2048 }, .float32, 4),
        .part = common.makeFakeFacts(&.{ 256, 2048 }, .float32, 5),
    });
    const pv = try op_contract.validate(&DENSE_FOLD_SPLITK_CONTRACT, .metal, &ok_prod, .{
        .n_splits = 2,
        .schedule = .m2_64x128_sg8_s3_2d,
    });
    try std.testing.expectEqual(@as(u32, 2), pv.dims.n_splits);

    // Producer refuses bad n_splits=3, wrong part rows, alias part==ws
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_FOLD_SPLITK_CONTRACT, .metal, &ok_prod, .{
        .n_splits = 3,
        .schedule = .m2_64x128_sg8_s3_2d,
    }));
    var bad_alias = ok_prod;
    bad_alias.set(.part, common.makeFakeFacts(&.{ 256, 2048 }, .float32, 4));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_FOLD_SPLITK_CONTRACT, .metal, &bad_alias, .{
        .n_splits = 2,
        .schedule = .m2_64x128_sg8_s3_2d,
    }));

    // Reducer plain_f32 valid & refuses ws supplied
    const ok_plain = op_contract.Facts(DenseSplitKReduceArg).init(.{
        .part = common.makeFakeFacts(&.{ 256, 2048 }, .float32, 10),
        .xs = null,
        .ws = null,
        .y = common.makeFakeFacts(&.{ 128, 2048 }, .bfloat16, 11),
    });
    const rv = try op_contract.validate(&DENSE_SPLITK_REDUCE_CONTRACT, .metal, &ok_plain, .{ .n_splits = 2, .mode = .plain_f32 });
    try std.testing.expectEqual(@as(u32, 128 * 2048), rv.dims.total_elems);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_SPLITK_REDUCE_CONTRACT, .metal, &ok_plain, .{ .n_splits = 1, .mode = .plain_f32 }));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_SPLITK_REDUCE_CONTRACT, .metal, &ok_plain, .{ .n_splits = 17, .mode = .plain_f32 }));

    // Reducer wrow_f32 valid & refuses missing ws
    const ok_wrow = op_contract.Facts(DenseSplitKReduceArg).init(.{
        .part = common.makeFakeFacts(&.{ 512, 2048 }, .float32, 10),
        .xs = null,
        .ws = common.makeFakeFacts(&.{2048}, .float32, 12),
        .y = common.makeFakeFacts(&.{ 128, 2048 }, .bfloat16, 11),
    });
    _ = try op_contract.validate(&DENSE_SPLITK_REDUCE_CONTRACT, .metal, &ok_wrow, .{ .n_splits = 4, .mode = .wrow_f32 });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_SPLITK_REDUCE_CONTRACT, .metal, &ok_plain, .{ .n_splits = 2, .mode = .wrow_f32 }));

    // Reducer i32_scale valid & refuses f32 part or missing xs
    const ok_i32 = op_contract.Facts(DenseSplitKReduceArg).init(.{
        .part = common.makeFakeFacts(&.{ 384, 512 }, .int32, 20),
        .xs = common.makeFakeFacts(&.{128}, .float32, 21),
        .ws = common.makeFakeFacts(&.{512}, .float32, 22),
        .y = common.makeFakeFacts(&.{ 128, 512 }, .float32, 23),
    });
    _ = try op_contract.validate(&DENSE_SPLITK_REDUCE_CONTRACT, .metal, &ok_i32, .{ .n_splits = 3, .mode = .i32_scale });
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&DENSE_SPLITK_REDUCE_CONTRACT, .metal, &ok_wrow, .{ .n_splits = 4, .mode = .i32_scale }));
    var alias_y = ok_i32;
    alias_y.set(.y, common.makeFakeFacts(&.{ 128, 512 }, .float32, 20));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_SPLITK_REDUCE_CONTRACT, .metal, &alias_y, .{ .n_splits = 3, .mode = .i32_scale }));
}
