// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `DenseInt8FoldCore`
//! (16 served `turbonax_gemm_fold_m2_*` rows across 4 swizzle schedules, and DeepSeek's F32 heads).
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Whenever `x` or `xs` was written
//! earlier in the same compute encoder, the caller MUST issue `enc.memoryBarrierBuffers()` before
//! calling `encodeDenseFold`, and again before any downstream kernel reads `y`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const TG_THREADS: u32 = graphs.FOLD_TG_THREADS; // 256
pub const FB_BLOCK: u32 = graphs.FB_BLOCK; // 256
pub const MIN_M: u32 = graphs.FOLD_MIN_M;
pub const MAX_M: u32 = graphs.FOLD_MAX_M;
pub const SUPPORTED_SHAPES = graphs.FOLD_SUPPORTED_SHAPES;

pub fn isSupportedShape(n: u32, k: u32) bool {
    for (SUPPORTED_SHAPES) |sh| {
        if (sh.n == n and sh.k == k) return true;
    }
    return false;
}

pub fn isF32HeadK(k: u32) bool {
    return std.mem.indexOfScalar(u32, &graphs.FOLD_F32_K, k) != null;
}

pub const DenseFoldSchedule = enum(u8) {
    /// Selects the M5 Ultra served tile schedule for `(M, N, K)`.
    auto,
    /// `BM=128, BN=64, NSG=8, SWZ=3, ORDER2D=0` (7 served rows).
    m2_128x64_sg8_s3,
    /// `BM=64, BN=128, NSG=8, SWZ=3, ORDER2D=1` (4 served rows).
    m2_64x128_sg8_s3_2d,
    /// `BM=64, BN=128, NSG=8, SWZ=4, ORDER2D=1` (1 served row: L228).
    m2_64x128_sg8_s4_2d,
    /// `BM=64, BN=128, NSG=8, SWZ=0, ORDER2D=0` (4 served rows).
    m2_64x128_sg8_s0,
};

pub const DenseFoldSpec = struct {
    /// Quantized activations `[M, K]`, INT8, row-contiguous.
    x: qs.Tensor,
    /// Quantized weights `[N, K]`, INT8, row-contiguous.
    w: qs.Tensor,
    /// Block-major activation scales `[K / 256, M]`, F32, row-contiguous.
    xs: qs.Tensor,
    /// Block-major weight scales `[K / 256, N]`, F32, row-contiguous.
    ws: qs.Tensor,
    /// Output `[M, N]`, row-contiguous, non-aliasing: F32 for K in `graphs.FOLD_F32_K`, else BF16.
    y: qs.Tensor,
    /// Tile/swizzle schedule (`.auto` picks the served M5 Ultra schedule).
    schedule: DenseFoldSchedule = .auto,
};

pub const DenseFoldArg = enum(u8) { x, w, xs, ws, y };

pub const DenseFoldDims = struct {
    m_rows: u32,
    n_cols: u32,
    k_dim: u32,
    n_blocks: u32,
};

fn validateDenseFoldDims(
    facts: *const op_contract.Facts(DenseFoldArg),
    _: void,
) op_contract.Error!op_contract.Need(DenseFoldArg, DenseFoldDims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const wf = facts.get(.w) orelse return error.InvalidShape;
    const xsf = facts.get(.xs) orelse return error.InvalidShape;
    const wsf = facts.get(.ws) orelse return error.InvalidShape;
    const yf = facts.get(.y) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n = try op_contract.checkedPosDimU32(wf.shape[0]);
    if (m < MIN_M or m > MAX_M) return error.InvalidShape;
    if (wf.shape[1] != xf.shape[1]) return error.InvalidShape;
    const f32_head = isF32HeadK(k);
    // An F32 head takes any N. The contract's element limit on `w` and `y` bounds it, and so keeps the grid in i32 threads.
    if (!f32_head and !isSupportedShape(n, k)) return error.InvalidShape;
    if (yf.dtype != @as(op_contract.DType, if (f32_head) .float32 else .bfloat16)) return error.InvalidDType;
    const nb = k / FB_BLOCK;

    if (xsf.shape[0] != @as(i32, @intCast(nb)) or xsf.shape[1] != xf.shape[0]) return error.InvalidShape;
    if (wsf.shape[0] != @as(i32, @intCast(nb)) or wsf.shape[1] != wf.shape[0]) return error.InvalidShape;
    if (yf.shape[0] != xf.shape[0] or yf.shape[1] != wf.shape[0]) return error.InvalidShape;

    // Element alignment for `xs`/`ws` (4-byte f32) and `y` (2-byte bf16 or 4-byte f32).
    if (!op_contract.isByteOffsetAligned(xsf, 4) or
        !op_contract.isByteOffsetAligned(wsf, 4) or
        !op_contract.isByteOffsetAligned(yf, if (f32_head) 4 else 2))
    {
        return error.InvalidShape;
    }

    const x_elems = try op_contract.checkedMulU64(m, k);
    const w_elems = try op_contract.checkedMulU64(n, k);
    const xs_elems = try op_contract.checkedMulU64(nb, m);
    const ws_elems = try op_contract.checkedMulU64(nb, n);
    const y_elems = try op_contract.checkedMulU64(m, n);

    return .{
        .dims = .{ .m_rows = m, .n_cols = n, .k_dim = k, .n_blocks = nb },
        .elems = .init(.{
            .x = x_elems,
            .w = w_elems,
            .xs = xs_elems,
            .ws = ws_elems,
            .y = y_elems,
        }),
    };
}

/// Fail-closed contract for `DenseInt8FoldCore` (`dense_i8_fold_*_bf16`, `dense_i8_fold_*_f32`).
pub const DENSE_FOLD_CONTRACT: op_contract.OpContract(DenseFoldArg, common.Route, void, DenseFoldDims) = .{
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xs = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ws = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32 }), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.dense_i8_fold_128x64_sg8_s3_k512_bf16_metal_fn,
            fusion_gen.dense_i8_fold_128x64_sg8_s3_k2048_bf16_metal_fn,
            fusion_gen.dense_i8_fold_128x64_sg8_s3_k4096_bf16_metal_fn,
            fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k512_bf16_metal_fn,
            fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k1024_bf16_metal_fn,
            fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k2048_bf16_metal_fn,
            fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k4096_bf16_metal_fn,
            fusion_gen.dense_i8_fold_64x128_sg8_s4_2d_k2048_bf16_metal_fn,
            fusion_gen.dense_i8_fold_64x128_sg8_s0_k1024_bf16_metal_fn,
            fusion_gen.dense_i8_fold_64x128_sg8_s0_k2048_bf16_metal_fn,
            fusion_gen.dense_i8_fold_64x128_sg8_s0_k5120_f32_metal_fn,
            fusion_gen.dense_i8_fold_64x128_sg8_s0_k7168_f32_metal_fn,
            fusion_gen.dense_i8_fold_128x64_sg8_s3_k5120_f32_metal_fn,
            fusion_gen.dense_i8_fold_128x64_sg8_s3_k7168_f32_metal_fn,
        },
    }),
    .dims = validateDenseFoldDims,
};

pub fn resolveAutoSchedule(m: u32, n: u32, k: u32) DenseFoldSchedule {
    // The two generic rows of `tune.block_rows`.
    if (isF32HeadK(k)) return if (m >= 8192) .m2_128x64_sg8_s3 else .m2_64x128_sg8_s0;
    if (k == 1024) return if (m >= 2048) .m2_64x128_sg8_s3_2d else .m2_64x128_sg8_s0;
    if (m >= 2048) {
        if (n == 12288 and k == 2048) return .m2_64x128_sg8_s4_2d;
        if ((n == 2048 and k == 4096) or (n == 2048 and k == 512) or (n == 9856 and k == 2048)) {
            return .m2_64x128_sg8_s3_2d;
        }
        return .m2_128x64_sg8_s3;
    }
    if ((n == 10240 and k == 2048) or (n == 1664 and k == 2048) or (n == 2048 and k == 2048)) {
        return .m2_64x128_sg8_s0;
    }
    return .m2_128x64_sg8_s3;
}

/// Computes the exact padded TG count matching `src/kernels/gemm.metal` (`NO_DEAD_TG == 0, SPLIT == 1`).
pub fn foldGridTgs(comptime bm: u32, comptime bn: u32, comptime swz: u5, comptime order2d: bool, m: u32, n: u32) u32 {
    const tm = common.ceilDiv(m, bm);
    const tn = common.ceilDiv(n, bn);
    const swz_w: u32 = @as(u32, 1) << swz;
    const grp = @min(swz_w, tm);
    const m_groups = common.ceilDiv(tm, grp) * grp;
    if (order2d) {
        const gc = @min(swz_w, tn);
        const bc = common.ceilDiv(tn, gc);
        return m_groups * bc * gc;
    }
    return m_groups * tn;
}

fn dispatchFoldGraph(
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
    spec: DenseFoldSpec,
    dims: DenseFoldDims,
) common.DispatchError!common.DispatchResult {
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = graphs.foldSmemBytes(dims.k_dim),
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < TG_THREADS) return error.OccupancyFloorFailed;

    const grid: [3]u32 = .{ foldGridTgs(bm, bn, swz, order2d, dims.m_rows, dims.n_cols), 1, 1 };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };
    const p: graphs.DenseFoldParams = .{ .m_rows = dims.m_rows, .n_cols = dims.n_cols, .k_dim = dims.k_dim };

    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(spec.x, comptime common.bufSlot(root, "x"));
    try enc.setTensorReadOnly(spec.w, comptime common.bufSlot(root, "w"));
    try enc.setTensorReadOnly(spec.xs, comptime common.bufSlot(root, "xs"));
    try enc.setTensorReadOnly(spec.ws, comptime common.bufSlot(root, "ws"));
    try enc.setTensor(spec.y, comptime common.bufSlot(root, "y"));
    try enc.setValue(graphs.DenseFoldParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .graph_name = common.graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

/// Encodes `DenseInt8FoldCore` on a caller-owned `qs.Encoder`.
pub fn encodeDenseFold(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: DenseFoldSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(DenseFoldArg) = .init(.{
        .x = spec.x.facts(),
        .w = spec.w.facts(),
        .xs = spec.xs.facts(),
        .ws = spec.ws.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&DENSE_FOLD_CONTRACT, .metal, &facts, {});
    const sched = if (spec.schedule == .auto) resolveAutoSchedule(v.dims.m_rows, v.dims.n_cols, v.dims.k_dim) else spec.schedule;
    return switch (sched) {
        .m2_128x64_sg8_s3 => switch (v.dims.k_dim) {
            512 => dispatchFoldGraph(
                graphs.graph_dense_i8_fold_128x64_sg8_s3_k512_bf16.single,
                128,
                64,
                3,
                false,
                .{
                    .fn_name_z = fusion_gen.dense_i8_fold_128x64_sg8_s3_k512_bf16_metal_fn,
                    .msl_source = fusion_gen.dense_i8_fold_128x64_sg8_s3_k512_bf16_metal_msl,
                    .math_mode = fusion_gen.dense_i8_fold_128x64_sg8_s3_k512_bf16_metal_math_mode,
                },
                dev,
                cache,
                enc,
                v.ticket(),
                spec,
                v.dims,
            ),
            2048 => dispatchFoldGraph(
                graphs.graph_dense_i8_fold_128x64_sg8_s3_k2048_bf16.single,
                128,
                64,
                3,
                false,
                .{
                    .fn_name_z = fusion_gen.dense_i8_fold_128x64_sg8_s3_k2048_bf16_metal_fn,
                    .msl_source = fusion_gen.dense_i8_fold_128x64_sg8_s3_k2048_bf16_metal_msl,
                    .math_mode = fusion_gen.dense_i8_fold_128x64_sg8_s3_k2048_bf16_metal_math_mode,
                },
                dev,
                cache,
                enc,
                v.ticket(),
                spec,
                v.dims,
            ),
            4096 => dispatchFoldGraph(
                graphs.graph_dense_i8_fold_128x64_sg8_s3_k4096_bf16.single,
                128,
                64,
                3,
                false,
                .{
                    .fn_name_z = fusion_gen.dense_i8_fold_128x64_sg8_s3_k4096_bf16_metal_fn,
                    .msl_source = fusion_gen.dense_i8_fold_128x64_sg8_s3_k4096_bf16_metal_msl,
                    .math_mode = fusion_gen.dense_i8_fold_128x64_sg8_s3_k4096_bf16_metal_math_mode,
                },
                dev,
                cache,
                enc,
                v.ticket(),
                spec,
                v.dims,
            ),
            5120 => dispatchFoldGraph(
                graphs.graph_dense_i8_fold_128x64_sg8_s3_k5120_f32.single,
                128,
                64,
                3,
                false,
                .{
                    .fn_name_z = fusion_gen.dense_i8_fold_128x64_sg8_s3_k5120_f32_metal_fn,
                    .msl_source = fusion_gen.dense_i8_fold_128x64_sg8_s3_k5120_f32_metal_msl,
                    .math_mode = fusion_gen.dense_i8_fold_128x64_sg8_s3_k5120_f32_metal_math_mode,
                },
                dev,
                cache,
                enc,
                v.ticket(),
                spec,
                v.dims,
            ),
            7168 => dispatchFoldGraph(
                graphs.graph_dense_i8_fold_128x64_sg8_s3_k7168_f32.single,
                128,
                64,
                3,
                false,
                .{
                    .fn_name_z = fusion_gen.dense_i8_fold_128x64_sg8_s3_k7168_f32_metal_fn,
                    .msl_source = fusion_gen.dense_i8_fold_128x64_sg8_s3_k7168_f32_metal_msl,
                    .math_mode = fusion_gen.dense_i8_fold_128x64_sg8_s3_k7168_f32_metal_math_mode,
                },
                dev,
                cache,
                enc,
                v.ticket(),
                spec,
                v.dims,
            ),
            else => error.InvalidShape,
        },
        .m2_64x128_sg8_s3_2d => switch (v.dims.k_dim) {
            512 => dispatchFoldGraph(
                graphs.graph_dense_i8_fold_64x128_sg8_s3_2d_k512_bf16.single,
                64,
                128,
                3,
                true,
                .{
                    .fn_name_z = fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k512_bf16_metal_fn,
                    .msl_source = fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k512_bf16_metal_msl,
                    .math_mode = fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k512_bf16_metal_math_mode,
                },
                dev,
                cache,
                enc,
                v.ticket(),
                spec,
                v.dims,
            ),
            1024 => dispatchFoldGraph(
                graphs.graph_dense_i8_fold_64x128_sg8_s3_2d_k1024_bf16.single,
                64,
                128,
                3,
                true,
                .{
                    .fn_name_z = fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k1024_bf16_metal_fn,
                    .msl_source = fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k1024_bf16_metal_msl,
                    .math_mode = fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k1024_bf16_metal_math_mode,
                },
                dev,
                cache,
                enc,
                v.ticket(),
                spec,
                v.dims,
            ),
            2048 => dispatchFoldGraph(
                graphs.graph_dense_i8_fold_64x128_sg8_s3_2d_k2048_bf16.single,
                64,
                128,
                3,
                true,
                .{
                    .fn_name_z = fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k2048_bf16_metal_fn,
                    .msl_source = fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k2048_bf16_metal_msl,
                    .math_mode = fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k2048_bf16_metal_math_mode,
                },
                dev,
                cache,
                enc,
                v.ticket(),
                spec,
                v.dims,
            ),
            4096 => dispatchFoldGraph(
                graphs.graph_dense_i8_fold_64x128_sg8_s3_2d_k4096_bf16.single,
                64,
                128,
                3,
                true,
                .{
                    .fn_name_z = fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k4096_bf16_metal_fn,
                    .msl_source = fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k4096_bf16_metal_msl,
                    .math_mode = fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k4096_bf16_metal_math_mode,
                },
                dev,
                cache,
                enc,
                v.ticket(),
                spec,
                v.dims,
            ),
            else => error.InvalidShape,
        },
        .m2_64x128_sg8_s4_2d => switch (v.dims.k_dim) {
            2048 => dispatchFoldGraph(
                graphs.graph_dense_i8_fold_64x128_sg8_s4_2d_k2048_bf16.single,
                64,
                128,
                4,
                true,
                .{
                    .fn_name_z = fusion_gen.dense_i8_fold_64x128_sg8_s4_2d_k2048_bf16_metal_fn,
                    .msl_source = fusion_gen.dense_i8_fold_64x128_sg8_s4_2d_k2048_bf16_metal_msl,
                    .math_mode = fusion_gen.dense_i8_fold_64x128_sg8_s4_2d_k2048_bf16_metal_math_mode,
                },
                dev,
                cache,
                enc,
                v.ticket(),
                spec,
                v.dims,
            ),
            else => error.InvalidShape,
        },
        .m2_64x128_sg8_s0 => switch (v.dims.k_dim) {
            1024 => dispatchFoldGraph(
                graphs.graph_dense_i8_fold_64x128_sg8_s0_k1024_bf16.single,
                64,
                128,
                0,
                false,
                .{
                    .fn_name_z = fusion_gen.dense_i8_fold_64x128_sg8_s0_k1024_bf16_metal_fn,
                    .msl_source = fusion_gen.dense_i8_fold_64x128_sg8_s0_k1024_bf16_metal_msl,
                    .math_mode = fusion_gen.dense_i8_fold_64x128_sg8_s0_k1024_bf16_metal_math_mode,
                },
                dev,
                cache,
                enc,
                v.ticket(),
                spec,
                v.dims,
            ),
            2048 => dispatchFoldGraph(
                graphs.graph_dense_i8_fold_64x128_sg8_s0_k2048_bf16.single,
                64,
                128,
                0,
                false,
                .{
                    .fn_name_z = fusion_gen.dense_i8_fold_64x128_sg8_s0_k2048_bf16_metal_fn,
                    .msl_source = fusion_gen.dense_i8_fold_64x128_sg8_s0_k2048_bf16_metal_msl,
                    .math_mode = fusion_gen.dense_i8_fold_64x128_sg8_s0_k2048_bf16_metal_math_mode,
                },
                dev,
                cache,
                enc,
                v.ticket(),
                spec,
                v.dims,
            ),
            5120 => dispatchFoldGraph(
                graphs.graph_dense_i8_fold_64x128_sg8_s0_k5120_f32.single,
                64,
                128,
                0,
                false,
                .{
                    .fn_name_z = fusion_gen.dense_i8_fold_64x128_sg8_s0_k5120_f32_metal_fn,
                    .msl_source = fusion_gen.dense_i8_fold_64x128_sg8_s0_k5120_f32_metal_msl,
                    .math_mode = fusion_gen.dense_i8_fold_64x128_sg8_s0_k5120_f32_metal_math_mode,
                },
                dev,
                cache,
                enc,
                v.ticket(),
                spec,
                v.dims,
            ),
            7168 => dispatchFoldGraph(
                graphs.graph_dense_i8_fold_64x128_sg8_s0_k7168_f32.single,
                64,
                128,
                0,
                false,
                .{
                    .fn_name_z = fusion_gen.dense_i8_fold_64x128_sg8_s0_k7168_f32_metal_fn,
                    .msl_source = fusion_gen.dense_i8_fold_64x128_sg8_s0_k7168_f32_metal_msl,
                    .math_mode = fusion_gen.dense_i8_fold_64x128_sg8_s0_k7168_f32_metal_math_mode,
                },
                dev,
                cache,
                enc,
                v.ticket(),
                spec,
                v.dims,
            ),
            else => error.InvalidShape,
        },
        .auto => unreachable,
    };
}

fn fakeFoldFacts(m: u32, n: u32, k: u32, out: op_contract.DType) op_contract.Facts(DenseFoldArg) {
    return .init(.{
        .x = common.makeFakeFacts(&.{ m, k }, .int8, 1),
        .w = common.makeFakeFacts(&.{ n, k }, .int8, 2),
        .xs = common.makeFakeFacts(&.{ k / FB_BLOCK, m }, .float32, 3),
        .ws = common.makeFakeFacts(&.{ k / FB_BLOCK, n }, .float32, 4),
        .y = common.makeFakeFacts(&.{ m, n }, out, 5),
    });
}

test "dense_int8/fold: F32 heads take any N, only their K, and v1's tile" {
    const tune = @import("rf_dispatch.zig").rf_rules.tune;
    for (graphs.FOLD_F32_K) |k| {
        for ([_]u32{ 1, 143, 65_536, 129_280 }) |n| {
            for ([_]u32{ MIN_M, 8191, 8192, MAX_M }) |m| {
                const f = fakeFoldFacts(m, n, k, .float32);
                if (@as(u64, m) * n <= op_contract.index_limit) {
                    _ = try op_contract.validate(&DENSE_FOLD_CONTRACT, .metal, &f, {});
                } else {
                    try std.testing.expectError(error.ElementLimitExceeded, op_contract.validate(&DENSE_FOLD_CONTRACT, .metal, &f, {}));
                }

                const v1 = tune.pick(&tune.block_rows, "applegpu_g17d", .int8, @intCast(m), @intCast(n), @intCast(k));
                const want: DenseFoldSchedule = if (v1.bm == 128) .m2_128x64_sg8_s3 else .m2_64x128_sg8_s0;
                try std.testing.expectEqual(want, resolveAutoSchedule(m, n, k));
                try std.testing.expectEqual(@as(c_int, if (v1.bm == 128) 3 else 0), v1.swz);
                try std.testing.expect(!v1.two and v1.split == 1 and v1.nsg == 8);
            }
        }
        const bf16_head = fakeFoldFacts(32, 65_536, k, .bfloat16);
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&DENSE_FOLD_CONTRACT, .metal, &bf16_head, {}));

        const over_max_m = fakeFoldFacts(MAX_M + 1, 128, k, .float32);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_FOLD_CONTRACT, .metal, &over_max_m, {}));

        // The largest N whose weights the contract can index, and one more.
        const max_n: u32 = @intCast(op_contract.index_limit / k);
        const largest = fakeFoldFacts(1, max_n, k, .float32);
        _ = try op_contract.validate(&DENSE_FOLD_CONTRACT, .metal, &largest, {});
        const too_many = fakeFoldFacts(1, max_n + 1, k, .float32);
        try std.testing.expectError(error.ElementLimitExceeded, op_contract.validate(&DENSE_FOLD_CONTRACT, .metal, &too_many, {}));
        // The largest grid stays in i32 threads.
        for ([_]u32{ 1, 5120, 8192, MAX_M }) |m| {
            const n: u32 = @intCast(@min(max_n, op_contract.index_limit / m));
            const tgs = @max(foldGridTgs(64, 128, 0, false, m, n), foldGridTgs(128, 64, 3, false, m, n));
            try std.testing.expect(tgs <= std.math.maxInt(i32) / TG_THREADS);
        }

        var unaligned = fakeFoldFacts(32, 65_536, k, .float32);
        var y = common.makeFakeFacts(&.{ 32, 65_536 }, .float32, 5);
        y.byte_offset = 2;
        unaligned.set(.y, y);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_FOLD_CONTRACT, .metal, &unaligned, {}));
    }
    const f32_projection = fakeFoldFacts(32, 2048, 4096, .float32);
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&DENSE_FOLD_CONTRACT, .metal, &f32_projection, {}));
    const other_k = fakeFoldFacts(32, 65_536, 6144, .float32);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_FOLD_CONTRACT, .metal, &other_k, {}));
}

test "dense_int8/fold: contract accepts valid B256F shapes and refuses bad K/scales/aliasing" {
    const ok: op_contract.Facts(DenseFoldArg) = .init(.{
        .x = common.makeFakeFacts(&.{ 1279, 2048 }, .int8, 1),
        .w = common.makeFakeFacts(&.{ 12288, 2048 }, .int8, 2),
        .xs = common.makeFakeFacts(&.{ 8, 1279 }, .float32, 3),
        .ws = common.makeFakeFacts(&.{ 8, 12288 }, .float32, 4),
        .y = common.makeFakeFacts(&.{ 1279, 12288 }, .bfloat16, 5),
    });
    const v = try op_contract.validate(&DENSE_FOLD_CONTRACT, .metal, &ok, {});
    try std.testing.expectEqual(@as(u32, 1279), v.dims.m_rows);
    try std.testing.expectEqual(@as(u32, 12288), v.dims.n_cols);
    try std.testing.expectEqual(@as(u32, 2048), v.dims.k_dim);

    // Grid match vs recorded served TSV:
    // L180: M=1279, N=12288 -> BM=128,BN=64,SWZ=3,1D -> TM=10,GRP=8 -> 16*192 = 3072 TGs (786432 / 256)
    try std.testing.expectEqual(@as(u32, 3072), foldGridTgs(128, 64, 3, false, 1279, 12288));
    // L228: M=17724, N=12288 -> BM=64,BN=128,SWZ=4,2D -> TM=277,GRP=16 -> 288*96 = 27648 TGs (7077888 / 256)
    try std.testing.expectEqual(@as(u32, 27648), foldGridTgs(64, 128, 4, true, 17724, 12288));
    // L276: M=17724, N=9856 -> BM=64,BN=128,SWZ=3,2D -> TM=277,TN=77,GRP=8,GC=8,BC=10 -> 280*80 = 22400 TGs (5734400 / 256)
    try std.testing.expectEqual(@as(u32, 22400), foldGridTgs(64, 128, 3, true, 17724, 9856));

    // Refuse row-major xs [M, nb]
    var bad_xs = ok;
    bad_xs.set(.xs, common.makeFakeFacts(&.{ 1279, 8 }, .float32, 3));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_FOLD_CONTRACT, .metal, &bad_xs, {}));

    // Every served (N, K) in SUPPORTED_SHAPES passes at MIN_M and MAX_M.
    for (SUPPORTED_SHAPES) |sh| {
        const nb = sh.k / FB_BLOCK;
        for ([_]u32{ MIN_M, MAX_M }) |m_val| {
            const f: op_contract.Facts(DenseFoldArg) = .init(.{
                .x = common.makeFakeFacts(&.{ m_val, sh.k }, .int8, 1),
                .w = common.makeFakeFacts(&.{ sh.n, sh.k }, .int8, 2),
                .xs = common.makeFakeFacts(&.{ nb, m_val }, .float32, 3),
                .ws = common.makeFakeFacts(&.{ nb, sh.n }, .float32, 4),
                .y = common.makeFakeFacts(&.{ m_val, sh.n }, .bfloat16, 5),
            });
            _ = try op_contract.validate(&DENSE_FOLD_CONTRACT, .metal, &f, {});
        }
    }

    // Refuse M > MAX_M (one past max) and unserved (N, K)
    const sh0 = SUPPORTED_SHAPES[0];
    const over_max_m: op_contract.Facts(DenseFoldArg) = .init(.{
        .x = common.makeFakeFacts(&.{ MAX_M + 1, sh0.k }, .int8, 1),
        .w = common.makeFakeFacts(&.{ sh0.n, sh0.k }, .int8, 2),
        .xs = common.makeFakeFacts(&.{ sh0.k / FB_BLOCK, MAX_M + 1 }, .float32, 3),
        .ws = common.makeFakeFacts(&.{ sh0.k / FB_BLOCK, sh0.n }, .float32, 4),
        .y = common.makeFakeFacts(&.{ MAX_M + 1, sh0.n }, .bfloat16, 5),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_FOLD_CONTRACT, .metal, &over_max_m, {}));

    const unserved_k: op_contract.Facts(DenseFoldArg) = .init(.{
        .x = common.makeFakeFacts(&.{ MIN_M, 4096 + FB_BLOCK }, .int8, 1),
        .w = common.makeFakeFacts(&.{ 2048, 4096 + FB_BLOCK }, .int8, 2),
        .xs = common.makeFakeFacts(&.{ 17, MIN_M }, .float32, 3),
        .ws = common.makeFakeFacts(&.{ 17, 2048 }, .float32, 4),
        .y = common.makeFakeFacts(&.{ MIN_M, 2048 }, .bfloat16, 5),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_FOLD_CONTRACT, .metal, &unserved_k, {}));

    const unserved_n: op_contract.Facts(DenseFoldArg) = .init(.{
        .x = common.makeFakeFacts(&.{ MIN_M, sh0.k }, .int8, 1),
        .w = common.makeFakeFacts(&.{ sh0.n + 64, sh0.k }, .int8, 2),
        .xs = common.makeFakeFacts(&.{ sh0.k / FB_BLOCK, MIN_M }, .float32, 3),
        .ws = common.makeFakeFacts(&.{ sh0.k / FB_BLOCK, sh0.n + 64 }, .float32, 4),
        .y = common.makeFakeFacts(&.{ MIN_M, sh0.n + 64 }, .bfloat16, 5),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_FOLD_CONTRACT, .metal, &unserved_n, {}));

    // Refuse aliased output
    var alias = ok;
    alias.set(.y, common.makeFakeFacts(&.{ 1279, 12288 }, .bfloat16, 1));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_FOLD_CONTRACT, .metal, &alias, {}));
}
