// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `DenseInt8NarrowRfCore`
//! (Inkling 2 Mini's 2 served RF narrow INT8xINT8 NAX GEMMs: `16x64_sg4_bf16` and `32x64_sg4_bf16`).
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Whenever `xq`/`xs` were written
//! earlier in the same compute encoder, the caller MUST issue `enc.memoryBarrierBuffers()` before
//! calling `encodeDenseNarrowRf*`, and again before any downstream kernel reads `y`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const narrow_rf_graphs = @import("narrow_rf_graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const BN: u32 = 64;
pub const NSG: u32 = 4;
pub const TG_THREADS: u32 = NSG * SIMD_WIDTH;
pub const MIN_M: u32 = 1;
pub const MAX_M: u32 = 32;
pub const MIN_K: u32 = 256;
pub const MAX_K: u32 = 65536;

pub fn selectNarrowBm(m: u32) u32 {
    return if (m <= 16) 16 else 32;
}

pub const NarrowRfBundleRow = struct {
    bm: u32,
    bundle: qs.KernelBundle,
};

pub const NARROW_RF_TABLE = [_]NarrowRfBundleRow{
    .{ .bm = 16, .bundle = .{ .fn_name_z = fusion_gen.dense_i8_narrow_rf_16x64_sg4_bf16_metal_fn, .msl_source = fusion_gen.dense_i8_narrow_rf_16x64_sg4_bf16_metal_msl, .math_mode = fusion_gen.dense_i8_narrow_rf_16x64_sg4_bf16_metal_math_mode } },
    .{ .bm = 32, .bundle = .{ .fn_name_z = fusion_gen.dense_i8_narrow_rf_32x64_sg4_bf16_metal_fn, .msl_source = fusion_gen.dense_i8_narrow_rf_32x64_sg4_bf16_metal_msl, .math_mode = fusion_gen.dense_i8_narrow_rf_32x64_sg4_bf16_metal_math_mode } },
};

comptime {
    if (NARROW_RF_TABLE.len != narrow_rf_graphs.GRAPHS.len) {
        @compileError("NARROW_RF_TABLE and narrow_rf_graphs.GRAPHS length mismatch");
    }
    const s_ref = narrow_rf_graphs.g_narrow_rf_16x64_sg4_bf16.single;
    for (narrow_rf_graphs.GRAPHS) |entry| {
        const root = entry.graph.single;
        if (common.bufSlot(root, "xq") != common.bufSlot(s_ref, "xq") or
            common.bufSlot(root, "wq") != common.bufSlot(s_ref, "wq") or
            common.bufSlot(root, "xs") != common.bufSlot(s_ref, "xs") or
            common.bufSlot(root, "ws") != common.bufSlot(s_ref, "ws") or
            common.bufSlot(root, "y") != common.bufSlot(s_ref, "y") or
            common.paramsSlot(root) != common.paramsSlot(s_ref))
        {
            @compileError("Narrow RF ABI slot drift");
        }
    }
}

pub fn lookupBundle(bm: u32) ?qs.KernelBundle {
    for (NARROW_RF_TABLE) |row| {
        if (row.bm == bm) return row.bundle;
    }
    return null;
}

pub fn narrowRfGridTgs(m_rows: u32, n_cols: u32, bm: u32) u32 {
    const tm = common.ceilDiv(m_rows, bm);
    const tn = n_cols / BN;
    return tm * tn;
}

pub const DenseNarrowRfSpec = struct {
    /// Quantized activations `[M, K]`, INT8, row-contiguous (`1 <= M <= 32`, `256 <= K <= 65536`, `K % 256 == 0`).
    xq: qs.Tensor,
    /// Quantized weights `[N, K]`, INT8, row-contiguous (`N >= 64`, `N % 64 == 0`).
    wq: qs.Tensor,
    /// Row activation scales `[M]`, F32, row-contiguous.
    xs: qs.Tensor,
    /// Row weight scales `[N]`, F32, row-contiguous.
    ws: qs.Tensor,
    /// Output `[M, N]`, BF16, row-contiguous, non-aliasing.
    y: qs.Tensor,
};

pub const NarrowRfArg = enum(u8) { xq, wq, xs, ws, y };

pub const NarrowRfDims = struct {
    m_rows: u32,
    n_cols: u32,
    k_dim: u32,
    bm: u32,
    grid_tgs: u32,
};

fn validateNarrowRfDims(
    facts: *const op_contract.Facts(NarrowRfArg),
    _: void,
) op_contract.Error!op_contract.Need(NarrowRfArg, NarrowRfDims) {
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
    if (k < MIN_K or k > MAX_K or (k % 256) != 0) return error.InvalidShape;
    if (n < BN or (n % BN) != 0) return error.InvalidShape;

    if (xsf.shape[0] != xqf.shape[0] or wsf.shape[0] != wqf.shape[0]) return error.InvalidShape;
    if (yf.shape[0] != xqf.shape[0] or yf.shape[1] != wqf.shape[0]) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(xqf, 4) or
        !op_contract.isByteOffsetAligned(xsf, 4) or
        !op_contract.isByteOffsetAligned(wsf, 4) or
        !op_contract.isByteOffsetAligned(yf, 2))
    {
        return error.InvalidShape;
    }

    const bm = selectNarrowBm(m);
    const tgs = narrowRfGridTgs(m, n, bm);
    const total_threads = try op_contract.checkedMulU64(tgs, TG_THREADS);
    if (total_threads > std.math.maxInt(i32)) return error.InvalidShape;

    return .{
        .dims = .{
            .m_rows = m,
            .n_cols = n,
            .k_dim = k,
            .bm = bm,
            .grid_tgs = tgs,
        },
        .elems = .init(.{
            .xq = try op_contract.checkedMulU64(m, k),
            .wq = try op_contract.checkedMulU64(n, k),
            .xs = m,
            .ws = n,
            .y = try op_contract.checkedMulU64(m, n),
        }),
    };
}

pub const DENSE_NARROW_RF_CONTRACT: op_contract.OpContract(NarrowRfArg, common.Route, void, NarrowRfDims) = .{
    .args = .init(.{
        .xq = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .wq = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xs = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ws = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.dense_i8_narrow_rf_16x64_sg4_bf16_metal_fn,
            fusion_gen.dense_i8_narrow_rf_32x64_sg4_bf16_metal_fn,
        },
    }),
    .dims = validateNarrowRfDims,
};

pub fn encodeDenseNarrowRfWithPso(
    dev: qs.Device,
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: DenseNarrowRfSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(NarrowRfArg) = .init(.{
        .xq = spec.xq.facts(),
        .wq = spec.wq.facts(),
        .xs = spec.xs.facts(),
        .ws = spec.ws.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&DENSE_NARROW_RF_CONTRACT, .metal, &facts, {});
    const dims = v.dims;
    const bundle = lookupBundle(dims.bm) orelse return error.UnsupportedDType;
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < TG_THREADS) return error.OccupancyFloorFailed;

    const grid = [3]u32{ dims.grid_tgs, 1, 1 };
    const tg = [3]u32{ TG_THREADS, 1, 1 };
    const root = narrow_rf_graphs.g_narrow_rf_16x64_sg4_bf16.single;
    const p: narrow_rf_graphs.SingleParams = .{
        .m_rows = dims.m_rows,
        .n_cols = dims.n_cols,
        .k_dim = dims.k_dim,
    };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.xq, comptime common.bufSlot(root, "xq"));
    try enc.setTensorReadOnly(spec.wq, comptime common.bufSlot(root, "wq"));
    try enc.setTensorReadOnly(spec.xs, comptime common.bufSlot(root, "xs"));
    try enc.setTensorReadOnly(spec.ws, comptime common.bufSlot(root, "ws"));
    try enc.setTensor(spec.y, comptime common.bufSlot(root, "y"));
    try enc.setValue(narrow_rf_graphs.SingleParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = narrow_rf_graphs.smemBytes(dims.bm),
        },
    };
}

pub fn encodeDenseNarrowRf(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: DenseNarrowRfSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(NarrowRfArg) = .init(.{
        .xq = spec.xq.facts(),
        .wq = spec.wq.facts(),
        .xs = spec.xs.facts(),
        .ws = spec.ws.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&DENSE_NARROW_RF_CONTRACT, .metal, &facts, {});
    const bundle = lookupBundle(v.dims.bm) orelse return error.UnsupportedDType;
    const pso = try cache.getOrCompileBundle(dev, bundle);
    return encodeDenseNarrowRfWithPso(dev, enc, pso, spec);
}

// ── Host Unit & Negative Contract Tests ──────────────────────────────────────

test "dense_int8/narrow_rf_dispatch: accepts served Inkling 2 shapes and refuses out-of-scope forms" {
    const valid16 = op_contract.Facts(NarrowRfArg).init(.{
        .xq = common.makeFakeFacts(&.{ 16, 2304 }, .int8, 1),
        .wq = common.makeFakeFacts(&.{ 8640, 2304 }, .int8, 2),
        .xs = common.makeFakeFacts(&.{16}, .float32, 3),
        .ws = common.makeFakeFacts(&.{8640}, .float32, 4),
        .y = common.makeFakeFacts(&.{ 16, 8640 }, .bfloat16, 5),
    });
    const ok16 = try op_contract.validate(&DENSE_NARROW_RF_CONTRACT, .metal, &valid16, {});
    try std.testing.expectEqual(@as(u32, 16), ok16.dims.bm);
    try std.testing.expectEqual(@as(u32, 135), ok16.dims.grid_tgs);

    const valid32 = op_contract.Facts(NarrowRfArg).init(.{
        .xq = common.makeFakeFacts(&.{ 32, 2304 }, .int8, 1),
        .wq = common.makeFakeFacts(&.{ 201024, 2304 }, .int8, 2),
        .xs = common.makeFakeFacts(&.{32}, .float32, 3),
        .ws = common.makeFakeFacts(&.{201024}, .float32, 4),
        .y = common.makeFakeFacts(&.{ 32, 201024 }, .bfloat16, 5),
    });
    const ok32 = try op_contract.validate(&DENSE_NARROW_RF_CONTRACT, .metal, &valid32, {});
    try std.testing.expectEqual(@as(u32, 32), ok32.dims.bm);
    try std.testing.expectEqual(@as(u32, 3141), ok32.dims.grid_tgs);

    // Refuse M > 32 (served NARROW_MAX_M=32).
    var bad_m = valid16;
    bad_m.set(.xq, common.makeFakeFacts(&.{ 33, 2304 }, .int8, 1));
    bad_m.set(.xs, common.makeFakeFacts(&.{33}, .float32, 3));
    bad_m.set(.y, common.makeFakeFacts(&.{ 33, 8640 }, .bfloat16, 5));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_NARROW_RF_CONTRACT, .metal, &bad_m, {}));

    // Refuse K % 256 != 0.
    var bad_k = valid16;
    bad_k.set(.xq, common.makeFakeFacts(&.{ 16, 384 }, .int8, 1));
    bad_k.set(.wq, common.makeFakeFacts(&.{ 8640, 384 }, .int8, 2));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_NARROW_RF_CONTRACT, .metal, &bad_k, {}));

    // Refuse N % 64 != 0.
    var bad_n = valid16;
    bad_n.set(.wq, common.makeFakeFacts(&.{ 96, 2304 }, .int8, 2));
    bad_n.set(.ws, common.makeFakeFacts(&.{96}, .float32, 4));
    bad_n.set(.y, common.makeFakeFacts(&.{ 16, 96 }, .bfloat16, 5));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_NARROW_RF_CONTRACT, .metal, &bad_n, {}));

    // Refuse non-bf16 outputs (f16, f32).
    var bad_f16 = valid16;
    bad_f16.set(.y, common.makeFakeFacts(&.{ 16, 8640 }, .float16, 5));
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&DENSE_NARROW_RF_CONTRACT, .metal, &bad_f16, {}));

    var bad_f32 = valid16;
    bad_f32.set(.y, common.makeFakeFacts(&.{ 16, 8640 }, .float32, 5));
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&DENSE_NARROW_RF_CONTRACT, .metal, &bad_f32, {}));

    // Refuse aliasing y == xq.
    var bad_alias = valid16;
    bad_alias.set(.y, common.makeFakeFacts(&.{ 16, 8640 }, .bfloat16, 1));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_NARROW_RF_CONTRACT, .metal, &bad_alias, {}));

    // Refuse wrong dtype on xs.
    var bad_dt = valid16;
    bad_dt.set(.xs, common.makeFakeFacts(&.{16}, .bfloat16, 3));
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&DENSE_NARROW_RF_CONTRACT, .metal, &bad_dt, {}));
}
