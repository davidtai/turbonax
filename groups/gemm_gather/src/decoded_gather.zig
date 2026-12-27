// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `DecodedGatherCore` and `DecodedGatherGuCore`:
//!   - `encodeDecodedGather`: plain gathered MoE NAX GEMM (64 x 128 tiles) over `DecodedF16Unit32` bank.
//!   - `encodeDecodedGatherGu`: paired gate+up gathered MoE NAX GEMM (64 x 64 tiles) with clipped weighted SwiGLU.
//! Bit-identical to `src/decoded_gather/gather_nax.metal` and `gather_nax_gu.metal`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const TILE_ROWS: u32 = graphs.DECODED_GATHER_TILE_ROWS; // 64
pub const TG_THREADS: u32 = graphs.DECODED_GATHER_TG_THREADS; // 128
pub const UNIT: u32 = graphs.DECODED_GATHER_UNIT; // 32

pub const DecodedGatherSpec = struct {
    /// Sorted activations `[pairs >= 64, K]` (bf16 | f16), row-contiguous.
    x: qs.Tensor,
    /// Encoded weight bank `[E, N, ROWB]` uint8 (for f16 reference decoder: `ROWB = 2 * K`).
    w: qs.Tensor,
    /// Expert run starts `[E + 1]` int32.
    offs: qs.Tensor,
    /// Expert tile starts `[E + 1]` int32.
    tiles: qs.Tensor,
    /// Output `[pairs, N]` (same dtype as `x`), row-contiguous.
    out: qs.Tensor,
    /// Optional explicit tile-group upper bound (`>= tiles[E]`); defaults to `ceil(pairs/64) + E`.
    groups: ?u32 = null,
};

pub const DecodedGatherGuSpec = struct {
    /// Sorted activations `[pairs >= 64, K]` (bf16 | f16), row-contiguous.
    x: qs.Tensor,
    /// Gate bank `[E, N, ROWB]` uint8.
    wg: qs.Tensor,
    /// Up bank `[E, N, ROWB]` uint8.
    wu: qs.Tensor,
    /// Expert run starts `[E + 1]` int32.
    offs: qs.Tensor,
    /// Expert tile starts `[E + 1]` int32.
    tiles: qs.Tensor,
    /// Per-pair routing weights `[pairs]` float32.
    wts: qs.Tensor,
    /// Clip limit `[1]` float32 (`<= 0` = no clip).
    lim: qs.Tensor,
    /// Output `[pairs, N]` (same dtype as `x`), row-contiguous.
    out: qs.Tensor,
    /// Optional explicit tile-group upper bound (`>= tiles[E]`); defaults to `ceil(pairs/64) + E`.
    groups: ?u32 = null,
};

pub const PlainArg = enum(u8) { x, w, offs, tiles, out };
pub const GuArg = enum(u8) { x, wg, wu, offs, tiles, wts, lim, out };

pub const DecodedDims = struct {
    n_pairs: u32,
    n_cols: u32,
    k_dim: u32,
    n_experts: u32,
    row_bytes: u32,
    dtype: qs.DType,
};

fn validatePlainDims(
    facts: *const op_contract.Facts(PlainArg),
    _: void,
) op_contract.Error!op_contract.Need(PlainArg, DecodedDims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const wf = facts.get(.w) orelse return error.InvalidShape;
    const offsf = facts.get(.offs) orelse return error.InvalidShape;
    const tilesf = facts.get(.tiles) orelse return error.InvalidShape;
    const outf = facts.get(.out) orelse return error.InvalidShape;

    const pairs = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const e = try op_contract.checkedPosDimU32(wf.shape[0]);
    const n = try op_contract.checkedPosDimU32(wf.shape[1]);
    const rowb = try op_contract.checkedPosDimU32(wf.shape[2]);

    if (pairs < TILE_ROWS) return error.InvalidShape;
    if ((k % (2 * UNIT)) != 0) return error.InvalidShape;
    if ((n % 128) != 0) return error.InvalidShape;
    if (rowb != k * 2) return error.InvalidShape;
    if (offsf.shape[0] != @as(i32, @intCast(e + 1)) or tilesf.shape[0] != @as(i32, @intCast(e + 1))) return error.InvalidShape;
    if (outf.dtype != xf.dtype) return error.InvalidDType;
    if (outf.shape[0] != xf.shape[0] or outf.shape[1] != wf.shape[1]) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(xf, 2) or
        !op_contract.isByteOffsetAligned(wf, 8) or
        !op_contract.isByteOffsetAligned(offsf, 4) or
        !op_contract.isByteOffsetAligned(tilesf, 4) or
        !op_contract.isByteOffsetAligned(outf, 2))
    {
        return error.InvalidShape;
    }

    return .{
        .dims = .{ .n_pairs = pairs, .n_cols = n, .k_dim = k, .n_experts = e, .row_bytes = rowb, .dtype = xf.dtype },
        .elems = .init(.{
            .x = try op_contract.checkedMulU64(pairs, k),
            .w = try op_contract.checkedMulU64(try op_contract.checkedMulU64(e, n), rowb),
            .offs = e + 1,
            .tiles = e + 1,
            .out = try op_contract.checkedMulU64(pairs, n),
        }),
    };
}

fn validateGuDims(
    facts: *const op_contract.Facts(GuArg),
    _: void,
) op_contract.Error!op_contract.Need(GuArg, DecodedDims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const wgf = facts.get(.wg) orelse return error.InvalidShape;
    const wuf = facts.get(.wu) orelse return error.InvalidShape;
    const offsf = facts.get(.offs) orelse return error.InvalidShape;
    const tilesf = facts.get(.tiles) orelse return error.InvalidShape;
    const wtsf = facts.get(.wts) orelse return error.InvalidShape;
    const limf = facts.get(.lim) orelse return error.InvalidShape;
    const outf = facts.get(.out) orelse return error.InvalidShape;

    const pairs = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const e = try op_contract.checkedPosDimU32(wgf.shape[0]);
    const n = try op_contract.checkedPosDimU32(wgf.shape[1]);
    const rowb = try op_contract.checkedPosDimU32(wgf.shape[2]);

    if (pairs < TILE_ROWS) return error.InvalidShape;
    if ((k % (2 * UNIT)) != 0) return error.InvalidShape;
    if ((n % 64) != 0) return error.InvalidShape;
    if (rowb != k * 2) return error.InvalidShape;
    if (wuf.shape[0] != wgf.shape[0] or wuf.shape[1] != wgf.shape[1] or wuf.shape[2] != wgf.shape[2]) return error.InvalidShape;
    if (offsf.shape[0] != @as(i32, @intCast(e + 1)) or tilesf.shape[0] != @as(i32, @intCast(e + 1))) return error.InvalidShape;
    if (wtsf.shape[0] != xf.shape[0] or limf.shape[0] != 1) return error.InvalidShape;
    if (outf.dtype != xf.dtype) return error.InvalidDType;
    if (outf.shape[0] != xf.shape[0] or outf.shape[1] != wgf.shape[1]) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(xf, 2) or
        !op_contract.isByteOffsetAligned(wgf, 8) or
        !op_contract.isByteOffsetAligned(wuf, 8) or
        !op_contract.isByteOffsetAligned(offsf, 4) or
        !op_contract.isByteOffsetAligned(tilesf, 4) or
        !op_contract.isByteOffsetAligned(wtsf, 4) or
        !op_contract.isByteOffsetAligned(limf, 4) or
        !op_contract.isByteOffsetAligned(outf, 2))
    {
        return error.InvalidShape;
    }

    const bank_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(e, n), rowb);
    return .{
        .dims = .{ .n_pairs = pairs, .n_cols = n, .k_dim = k, .n_experts = e, .row_bytes = rowb, .dtype = xf.dtype },
        .elems = .init(.{
            .x = try op_contract.checkedMulU64(pairs, k),
            .wg = bank_elems,
            .wu = bank_elems,
            .offs = e + 1,
            .tiles = e + 1,
            .wts = pairs,
            .lim = 1,
            .out = try op_contract.checkedMulU64(pairs, n),
        }),
    };
}

const PLAIN_KERNELS = [_][:0]const u8{
    fusion_gen.gemm_gather_decoded_f16u32_bf16_metal_fn,
    fusion_gen.gemm_gather_decoded_f16u32_f16_metal_fn,
};

const GU_KERNELS = [_][:0]const u8{
    fusion_gen.gemm_gather_decoded_gu_f16u32_bf16_metal_fn,
    fusion_gen.gemm_gather_decoded_gu_f16u32_f16_metal_fn,
};

const HALF_DTYPES = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float16 });

pub const DECODED_PLAIN_CONTRACT: op_contract.OpContract(PlainArg, common.Route, void, DecodedDims) = .{
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = HALF_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.uint8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .offs = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .tiles = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = HALF_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &PLAIN_KERNELS }),
    .dims = validatePlainDims,
};

pub const DECODED_GU_CONTRACT: op_contract.OpContract(GuArg, common.Route, void, DecodedDims) = .{
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = HALF_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .wg = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.uint8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .wu = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.uint8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .offs = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .tiles = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .wts = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .lim = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = HALF_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &GU_KERNELS }),
    .dims = validateGuDims,
};

fn dispatchPlain(
    comptime root: anytype,
    comptime fn_name: [:0]const u8,
    comptime msl_src: []const u8,
    comptime math_mode: qs.types.MathMode,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    ticket: op_contract.DispatchTicket,
    spec: DecodedGatherSpec,
    dims: DecodedDims,
) common.DispatchError!common.DispatchResult {
    const bundle: qs.KernelBundle = .{ .fn_name_z = fn_name, .msl_source = msl_src, .math_mode = math_mode };
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = graphs.DECODED_GATHER_SMEM_BYTES,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < TG_THREADS) return error.OccupancyFloorFailed;

    const p: graphs.DecodedGatherParams = .{
        .n_pairs = dims.n_pairs,
        .n_cols = dims.n_cols,
        .k_dim = dims.k_dim,
        .n_experts = dims.n_experts,
        .row_bytes = dims.row_bytes,
    };
    const groups = spec.groups orelse (common.ceilDiv(dims.n_pairs, TILE_ROWS) + dims.n_experts);
    const grid: [3]u32 = .{ dims.n_cols / 128, groups, 1 };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(spec.x, comptime common.bufSlot(root, "x"));
    try enc.setTensorReadOnly(spec.w, comptime common.bufSlot(root, "w"));
    try enc.setTensorReadOnly(spec.offs, comptime common.bufSlot(root, "offs"));
    try enc.setTensorReadOnly(spec.tiles, comptime common.bufSlot(root, "tiles"));
    try enc.setTensor(spec.out, comptime common.bufSlot(root, "out"));
    try enc.setValue(graphs.DecodedGatherParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);

    return .{ .graph_name = common.graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

fn dispatchGu(
    comptime root: anytype,
    comptime fn_name: [:0]const u8,
    comptime msl_src: []const u8,
    comptime math_mode: qs.types.MathMode,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    ticket: op_contract.DispatchTicket,
    spec: DecodedGatherGuSpec,
    dims: DecodedDims,
) common.DispatchError!common.DispatchResult {
    const bundle: qs.KernelBundle = .{ .fn_name_z = fn_name, .msl_source = msl_src, .math_mode = math_mode };
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = graphs.DECODED_GATHER_SMEM_BYTES,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < TG_THREADS) return error.OccupancyFloorFailed;

    const p: graphs.DecodedGatherParams = .{
        .n_pairs = dims.n_pairs,
        .n_cols = dims.n_cols,
        .k_dim = dims.k_dim,
        .n_experts = dims.n_experts,
        .row_bytes = dims.row_bytes,
    };
    const groups = spec.groups orelse (common.ceilDiv(dims.n_pairs, TILE_ROWS) + dims.n_experts);
    const grid: [3]u32 = .{ dims.n_cols / 64, groups, 1 };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(spec.x, comptime common.bufSlot(root, "x"));
    try enc.setTensorReadOnly(spec.wg, comptime common.bufSlot(root, "wg"));
    try enc.setTensorReadOnly(spec.wu, comptime common.bufSlot(root, "wu"));
    try enc.setTensorReadOnly(spec.offs, comptime common.bufSlot(root, "offs"));
    try enc.setTensorReadOnly(spec.tiles, comptime common.bufSlot(root, "tiles"));
    try enc.setTensorReadOnly(spec.wts, comptime common.bufSlot(root, "wts"));
    try enc.setTensorReadOnly(spec.lim, comptime common.bufSlot(root, "lim"));
    try enc.setTensor(spec.out, comptime common.bufSlot(root, "out"));
    try enc.setValue(graphs.DecodedGatherParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);

    return .{ .graph_name = common.graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

pub fn encodeDecodedGather(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: DecodedGatherSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(PlainArg) = .init(.{
        .x = spec.x.facts(),
        .w = spec.w.facts(),
        .offs = spec.offs.facts(),
        .tiles = spec.tiles.facts(),
        .out = spec.out.facts(),
    });
    const v = try op_contract.validate(&DECODED_PLAIN_CONTRACT, .metal, &facts, {});
    return switch (v.dims.dtype) {
        .bfloat16 => dispatchPlain(graphs.graph_gemm_gather_decoded_f16u32_bf16.single, fusion_gen.gemm_gather_decoded_f16u32_bf16_metal_fn, fusion_gen.gemm_gather_decoded_f16u32_bf16_metal_msl, fusion_gen.gemm_gather_decoded_f16u32_bf16_metal_math_mode, dev, cache, enc, v.ticket(), spec, v.dims),
        .float16 => dispatchPlain(graphs.graph_gemm_gather_decoded_f16u32_f16.single, fusion_gen.gemm_gather_decoded_f16u32_f16_metal_fn, fusion_gen.gemm_gather_decoded_f16u32_f16_metal_msl, fusion_gen.gemm_gather_decoded_f16u32_f16_metal_math_mode, dev, cache, enc, v.ticket(), spec, v.dims),
        else => error.InvalidDType,
    };
}

pub fn encodeDecodedGatherGu(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: DecodedGatherGuSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(GuArg) = .init(.{
        .x = spec.x.facts(),
        .wg = spec.wg.facts(),
        .wu = spec.wu.facts(),
        .offs = spec.offs.facts(),
        .tiles = spec.tiles.facts(),
        .wts = spec.wts.facts(),
        .lim = spec.lim.facts(),
        .out = spec.out.facts(),
    });
    const v = try op_contract.validate(&DECODED_GU_CONTRACT, .metal, &facts, {});
    return switch (v.dims.dtype) {
        .bfloat16 => dispatchGu(graphs.graph_gemm_gather_decoded_gu_f16u32_bf16.single, fusion_gen.gemm_gather_decoded_gu_f16u32_bf16_metal_fn, fusion_gen.gemm_gather_decoded_gu_f16u32_bf16_metal_msl, fusion_gen.gemm_gather_decoded_gu_f16u32_bf16_metal_math_mode, dev, cache, enc, v.ticket(), spec, v.dims),
        .float16 => dispatchGu(graphs.graph_gemm_gather_decoded_gu_f16u32_f16.single, fusion_gen.gemm_gather_decoded_gu_f16u32_f16_metal_fn, fusion_gen.gemm_gather_decoded_gu_f16u32_f16_metal_msl, fusion_gen.gemm_gather_decoded_gu_f16u32_f16_metal_math_mode, dev, cache, enc, v.ticket(), spec, v.dims),
        else => error.InvalidDType,
    };
}

test "gemm_gather/decoded_gather: contracts validate valid runs and refuse pairs<64 / bad N / aliasing" {
    const ok_p: op_contract.Facts(PlainArg) = .init(.{
        .x = common.makeFakeFacts(&.{ 274, 256 }, .bfloat16, 1),
        .w = common.makeFakeFacts(&.{ 6, 256, 512 }, .uint8, 2),
        .offs = common.makeFakeFacts(&.{7}, .int32, 3),
        .tiles = common.makeFakeFacts(&.{7}, .int32, 4),
        .out = common.makeFakeFacts(&.{ 274, 256 }, .bfloat16, 5),
    });
    const ok = try op_contract.validate(&DECODED_PLAIN_CONTRACT, .metal, &ok_p, {});
    try std.testing.expectEqual(@as(u32, 274), ok.dims.n_pairs);

    const short_p: op_contract.Facts(PlainArg) = .init(.{
        .x = common.makeFakeFacts(&.{ 32, 256 }, .bfloat16, 1),
        .w = common.makeFakeFacts(&.{ 6, 256, 512 }, .uint8, 2),
        .offs = common.makeFakeFacts(&.{7}, .int32, 3),
        .tiles = common.makeFakeFacts(&.{7}, .int32, 4),
        .out = common.makeFakeFacts(&.{ 32, 256 }, .bfloat16, 5),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODED_PLAIN_CONTRACT, .metal, &short_p, {}));

    const ok_gu: op_contract.Facts(GuArg) = .init(.{
        .x = common.makeFakeFacts(&.{ 274, 256 }, .bfloat16, 1),
        .wg = common.makeFakeFacts(&.{ 6, 256, 512 }, .uint8, 2),
        .wu = common.makeFakeFacts(&.{ 6, 256, 512 }, .uint8, 3),
        .offs = common.makeFakeFacts(&.{7}, .int32, 4),
        .tiles = common.makeFakeFacts(&.{7}, .int32, 5),
        .wts = common.makeFakeFacts(&.{274}, .float32, 6),
        .lim = common.makeFakeFacts(&.{1}, .float32, 7),
        .out = common.makeFakeFacts(&.{ 274, 256 }, .bfloat16, 8),
    });
    _ = try op_contract.validate(&DECODED_GU_CONTRACT, .metal, &ok_gu, {});

    // Alignment negative tests (`half4` = 8 B on `w`/`wg`/`wu`): aligned non-zero offset passes, one-element / <8 B offset fails closed.
    const aligned_p: op_contract.Facts(PlainArg) = .init(.{
        .x = common.makeFakeFactsAt(&.{ 274, 256 }, .bfloat16, 1, 2),
        .w = common.makeFakeFactsAt(&.{ 6, 256, 512 }, .uint8, 2, 8),
        .offs = common.makeFakeFactsAt(&.{7}, .int32, 3, 4),
        .tiles = common.makeFakeFactsAt(&.{7}, .int32, 4, 4),
        .out = common.makeFakeFactsAt(&.{ 274, 256 }, .bfloat16, 5, 2),
    });
    _ = try op_contract.validate(&DECODED_PLAIN_CONTRACT, .metal, &aligned_p, {});
    for ([_]usize{ 1, 2, 4, 6 }) |bad_off| {
        var bad_p = ok_p;
        bad_p.set(.w, common.makeFakeFactsAt(&.{ 6, 256, 512 }, .uint8, 2, bad_off));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODED_PLAIN_CONTRACT, .metal, &bad_p, {}));
    }

    const aligned_gu: op_contract.Facts(GuArg) = .init(.{
        .x = common.makeFakeFactsAt(&.{ 274, 256 }, .bfloat16, 1, 2),
        .wg = common.makeFakeFactsAt(&.{ 6, 256, 512 }, .uint8, 2, 8),
        .wu = common.makeFakeFactsAt(&.{ 6, 256, 512 }, .uint8, 3, 8),
        .offs = common.makeFakeFactsAt(&.{7}, .int32, 4, 4),
        .tiles = common.makeFakeFactsAt(&.{7}, .int32, 5, 4),
        .wts = common.makeFakeFactsAt(&.{274}, .float32, 6, 4),
        .lim = common.makeFakeFactsAt(&.{1}, .float32, 7, 4),
        .out = common.makeFakeFactsAt(&.{ 274, 256 }, .bfloat16, 8, 2),
    });
    _ = try op_contract.validate(&DECODED_GU_CONTRACT, .metal, &aligned_gu, {});
    for ([_]usize{ 1, 2, 4, 6 }) |bad_off| {
        var bad_wg = ok_gu;
        bad_wg.set(.wg, common.makeFakeFactsAt(&.{ 6, 256, 512 }, .uint8, 2, bad_off));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODED_GU_CONTRACT, .metal, &bad_wg, {}));

        var bad_wu = ok_gu;
        bad_wu.set(.wu, common.makeFakeFactsAt(&.{ 6, 256, 512 }, .uint8, 3, bad_off));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODED_GU_CONTRACT, .metal, &bad_wu, {}));
    }
}
