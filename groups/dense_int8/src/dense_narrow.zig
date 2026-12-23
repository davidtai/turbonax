// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `DenseInt8NarrowCore`
//! (served `L188` `tnx_gemm_i8_narrow_b256f_bmaj_bn64_sg4` + zero-copy block-major `xs` variant).
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Whenever `xq` or `xs` was written
//! earlier in the same compute encoder, the caller MUST issue `enc.memoryBarrierBuffers()` before
//! calling `encodeDenseNarrow`, and again before any downstream kernel reads `y`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const TG_THREADS: u32 = graphs.NARROW_TG_THREADS; // 128
pub const FB_BLOCK: u32 = graphs.FB_BLOCK; // 256
pub const BM: u32 = graphs.NARROW_BM; // 16
pub const BN: u32 = graphs.NARROW_BN; // 64
pub const MIN_M: u32 = graphs.NARROW_MIN_M; // 1
pub const MAX_M: u32 = graphs.NARROW_MAX_M; // 32
pub const SUPPORTED_SHAPES = graphs.NARROW_SUPPORTED_SHAPES;

pub fn isSupportedShape(n: u32, k: u32) bool {
    for (SUPPORTED_SHAPES) |sh| {
        if (sh.n == n and sh.k == k) return true;
    }
    return false;
}

pub const DenseNarrowSpec = struct {
    /// Quantized activations `[M, K]`, INT8, row-contiguous (`1 <= M <= 32`, `K % 256 == 0`).
    xq: qs.Tensor,
    /// Quantized weights `[N, K]`, INT8, row-contiguous (`N >= 64`, `N % 64 == 0`).
    wq: qs.Tensor,
    /// Activation scales: `[M, K / 256]` when `!xs_blk_major` (L188), or `[K / 256, M]` when `xs_blk_major`.
    xs: qs.Tensor,
    /// Block-major weight scales `[K / 256, N]`, F32, row-contiguous.
    ws: qs.Tensor,
    /// Output `[M, N]`, BF16, row-contiguous, non-aliasing.
    y: qs.Tensor,
    /// Layout of `xs`: `false` = row-major `[M, K/256]` (served L188), `true` = block-major `[K/256, M]`.
    xs_blk_major: bool = false,
};

pub const DenseNarrowArg = enum(u8) { xq, wq, xs, ws, y };

pub const DenseNarrowDims = struct {
    m_rows: u32,
    n_cols: u32,
    k_dim: u32,
    n_blocks: u32,
    xs_blk_major: bool,
};

fn validateDenseNarrowDims(
    facts: *const op_contract.Facts(DenseNarrowArg),
    xs_blk_major: bool,
) op_contract.Error!op_contract.Need(DenseNarrowArg, DenseNarrowDims) {
    const xqf = facts.get(.xq) orelse return error.InvalidShape;
    const wqf = facts.get(.wq) orelse return error.InvalidShape;
    const xsf = facts.get(.xs) orelse return error.InvalidShape;
    const wsf = facts.get(.ws) orelse return error.InvalidShape;
    const yf = facts.get(.y) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xqf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xqf.shape[1]);
    const n = try op_contract.checkedPosDimU32(wqf.shape[0]);
    if (m < MIN_M or m > MAX_M) return error.InvalidShape;
    if (wqf.shape[1] != xqf.shape[1]) return error.InvalidShape;
    if (!isSupportedShape(n, k)) return error.InvalidShape;
    const nb = k / FB_BLOCK;

    if (xs_blk_major) {
        if (xsf.shape[0] != @as(i32, @intCast(nb)) or xsf.shape[1] != xqf.shape[0]) return error.InvalidShape;
    } else {
        if (xsf.shape[0] != xqf.shape[0] or xsf.shape[1] != @as(i32, @intCast(nb))) return error.InvalidShape;
    }
    if (wsf.shape[0] != @as(i32, @intCast(nb)) or wsf.shape[1] != wqf.shape[0]) return error.InvalidShape;
    if (yf.shape[0] != xqf.shape[0] or yf.shape[1] != wqf.shape[0]) return error.InvalidShape;

    // 4-byte `uint` vector loads on `xq`, 4-byte `float` on `xs`/`ws`, 2-byte `bfloat` on `y`.
    if (!op_contract.isByteOffsetAligned(xqf, 4) or
        !op_contract.isByteOffsetAligned(xsf, 4) or
        !op_contract.isByteOffsetAligned(wsf, 4) or
        !op_contract.isByteOffsetAligned(yf, 2))
    {
        return error.InvalidShape;
    }

    const x_elems = try op_contract.checkedMulU64(m, k);
    const w_elems = try op_contract.checkedMulU64(n, k);
    const xs_elems = try op_contract.checkedMulU64(nb, m);
    const ws_elems = try op_contract.checkedMulU64(nb, n);
    const y_elems = try op_contract.checkedMulU64(m, n);

    return .{
        .dims = .{ .m_rows = m, .n_cols = n, .k_dim = k, .n_blocks = nb, .xs_blk_major = xs_blk_major },
        .elems = .init(.{
            .xq = x_elems,
            .wq = w_elems,
            .xs = xs_elems,
            .ws = ws_elems,
            .y = y_elems,
        }),
    };
}

/// Fail-closed contract for `DenseInt8NarrowCore` (`dense_i8_narrow_16x64_sg4*_bf16`).
pub const DENSE_NARROW_CONTRACT: op_contract.OpContract(DenseNarrowArg, common.Route, bool, DenseNarrowDims) = .{
    .args = .init(.{
        .xq = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .wq = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xs = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ws = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.dense_i8_narrow_16x64_sg4_bf16_metal_fn,
            fusion_gen.dense_i8_narrow_16x64_sg4_xsbm_bf16_metal_fn,
        },
    }),
    .dims = validateDenseNarrowDims,
};

pub fn narrowGridTgs(m: u32, n: u32) u32 {
    return common.ceilDiv(m, BM) * (n / BN);
}

fn dispatchNarrowGraph(
    comptime root: @import("quickgroup_fusion").tree.Root,
    bundle: qs.KernelBundle,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    ticket: anytype,
    spec: DenseNarrowSpec,
    dims: DenseNarrowDims,
) common.DispatchError!common.DispatchResult {
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = graphs.NARROW_SMEM_BYTES,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < TG_THREADS) return error.OccupancyFloorFailed;

    const grid: [3]u32 = .{ narrowGridTgs(dims.m_rows, dims.n_cols), 1, 1 };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };
    const p: graphs.DenseNarrowParams = .{ .m_rows = dims.m_rows, .n_cols = dims.n_cols, .k_dim = dims.k_dim };

    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(spec.xq, comptime common.bufSlot(root, "xq"));
    try enc.setTensorReadOnly(spec.wq, comptime common.bufSlot(root, "wq"));
    try enc.setTensorReadOnly(spec.xs, comptime common.bufSlot(root, "xs"));
    try enc.setTensorReadOnly(spec.ws, comptime common.bufSlot(root, "ws"));
    try enc.setTensor(spec.y, comptime common.bufSlot(root, "y"));
    try enc.setValue(graphs.DenseNarrowParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .graph_name = common.graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

/// Encodes `DenseInt8NarrowCore` on a caller-owned `qs.Encoder`.
pub fn encodeDenseNarrow(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: DenseNarrowSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(DenseNarrowArg) = .init(.{
        .xq = spec.xq.facts(),
        .wq = spec.wq.facts(),
        .xs = spec.xs.facts(),
        .ws = spec.ws.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&DENSE_NARROW_CONTRACT, .metal, &facts, spec.xs_blk_major);
    if (v.dims.xs_blk_major) {
        return dispatchNarrowGraph(
            graphs.graph_dense_i8_narrow_16x64_sg4_xsbm_bf16.single,
            .{
                .fn_name_z = fusion_gen.dense_i8_narrow_16x64_sg4_xsbm_bf16_metal_fn,
                .msl_source = fusion_gen.dense_i8_narrow_16x64_sg4_xsbm_bf16_metal_msl,
                .math_mode = fusion_gen.dense_i8_narrow_16x64_sg4_xsbm_bf16_metal_math_mode,
            },
            dev,
            cache,
            enc,
            v.ticket(),
            spec,
            v.dims,
        );
    }
    return dispatchNarrowGraph(
        graphs.graph_dense_i8_narrow_16x64_sg4_bf16.single,
        .{
            .fn_name_z = fusion_gen.dense_i8_narrow_16x64_sg4_bf16_metal_fn,
            .msl_source = fusion_gen.dense_i8_narrow_16x64_sg4_bf16_metal_msl,
            .math_mode = fusion_gen.dense_i8_narrow_16x64_sg4_bf16_metal_math_mode,
        },
        dev,
        cache,
        enc,
        v.ticket(),
        spec,
        v.dims,
    );
}

test "dense_int8/narrow: contract validates row-major & block-major xs and refuses M>32/bad N/alias" {
    const ok_row: op_contract.Facts(DenseNarrowArg) = .init(.{
        .xq = common.makeFakeFacts(&.{ 32, 2048 }, .int8, 1),
        .wq = common.makeFakeFacts(&.{ 12288, 2048 }, .int8, 2),
        .xs = common.makeFakeFacts(&.{ 32, 8 }, .float32, 3),
        .ws = common.makeFakeFacts(&.{ 8, 12288 }, .float32, 4),
        .y = common.makeFakeFacts(&.{ 32, 12288 }, .bfloat16, 5),
    });
    const v = try op_contract.validate(&DENSE_NARROW_CONTRACT, .metal, &ok_row, false);
    try std.testing.expectEqual(@as(u32, 32), v.dims.m_rows);
    try std.testing.expectEqual(@as(u32, 384), narrowGridTgs(32, 12288)); // 49152 / 128

    // Block-major xs accepted when xs_blk_major = true, refused when false
    var ok_blk = ok_row;
    ok_blk.set(.xs, common.makeFakeFacts(&.{ 8, 32 }, .float32, 3));
    _ = try op_contract.validate(&DENSE_NARROW_CONTRACT, .metal, &ok_blk, true);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_NARROW_CONTRACT, .metal, &ok_blk, false));

    // Every served (N, K) in SUPPORTED_SHAPES passes at MIN_M and MAX_M (row-major and block-major xs).
    for (SUPPORTED_SHAPES) |sh| {
        const nb = sh.k / FB_BLOCK;
        for ([_]u32{ MIN_M, MAX_M }) |m_val| {
            const f_rm: op_contract.Facts(DenseNarrowArg) = .init(.{
                .xq = common.makeFakeFacts(&.{ m_val, sh.k }, .int8, 1),
                .wq = common.makeFakeFacts(&.{ sh.n, sh.k }, .int8, 2),
                .xs = common.makeFakeFacts(&.{ m_val, nb }, .float32, 3),
                .ws = common.makeFakeFacts(&.{ nb, sh.n }, .float32, 4),
                .y = common.makeFakeFacts(&.{ m_val, sh.n }, .bfloat16, 5),
            });
            _ = try op_contract.validate(&DENSE_NARROW_CONTRACT, .metal, &f_rm, false);

            var f_bm = f_rm;
            f_bm.set(.xs, common.makeFakeFacts(&.{ nb, m_val }, .float32, 3));
            _ = try op_contract.validate(&DENSE_NARROW_CONTRACT, .metal, &f_bm, true);
        }
    }

    // Refuse M > MAX_M (one past max) and unserved (N, K)
    var bad_m = ok_row;
    bad_m.set(.xq, common.makeFakeFacts(&.{ MAX_M + 1, 2048 }, .int8, 1));
    bad_m.set(.xs, common.makeFakeFacts(&.{ MAX_M + 1, 8 }, .float32, 3));
    bad_m.set(.y, common.makeFakeFacts(&.{ MAX_M + 1, 12288 }, .bfloat16, 5));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_NARROW_CONTRACT, .metal, &bad_m, false));

    const sh0 = SUPPORTED_SHAPES[0];
    const unserved_k: op_contract.Facts(DenseNarrowArg) = .init(.{
        .xq = common.makeFakeFacts(&.{ MIN_M, sh0.k + FB_BLOCK }, .int8, 1),
        .wq = common.makeFakeFacts(&.{ sh0.n, sh0.k + FB_BLOCK }, .int8, 2),
        .xs = common.makeFakeFacts(&.{ MIN_M, (sh0.k + FB_BLOCK) / FB_BLOCK }, .float32, 3),
        .ws = common.makeFakeFacts(&.{ (sh0.k + FB_BLOCK) / FB_BLOCK, sh0.n }, .float32, 4),
        .y = common.makeFakeFacts(&.{ MIN_M, sh0.n }, .bfloat16, 5),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_NARROW_CONTRACT, .metal, &unserved_k, false));

    const unserved_n: op_contract.Facts(DenseNarrowArg) = .init(.{
        .xq = common.makeFakeFacts(&.{ MIN_M, sh0.k }, .int8, 1),
        .wq = common.makeFakeFacts(&.{ sh0.n + BN, sh0.k }, .int8, 2),
        .xs = common.makeFakeFacts(&.{ MIN_M, sh0.k / FB_BLOCK }, .float32, 3),
        .ws = common.makeFakeFacts(&.{ sh0.k / FB_BLOCK, sh0.n + BN }, .float32, 4),
        .y = common.makeFakeFacts(&.{ MIN_M, sh0.n + BN }, .bfloat16, 5),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_NARROW_CONTRACT, .metal, &unserved_n, false));

    // Refuse misaligned 4-byte `xq` view
    var bad_align = ok_row;
    var bad_xq = common.makeFakeFacts(&.{ 32, 2048 }, .int8, 1);
    bad_xq.byte_offset = 1;
    bad_align.set(.xq, bad_xq);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_NARROW_CONTRACT, .metal, &bad_align, false));

    // Refuse alias
    var alias = ok_row;
    alias.set(.y, common.makeFakeFacts(&.{ 32, 12288 }, .bfloat16, 2));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_NARROW_CONTRACT, .metal, &alias, false));
}
