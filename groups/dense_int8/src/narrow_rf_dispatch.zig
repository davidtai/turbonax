// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `DenseInt8NarrowRfCore`
//! (Inkling 2 Mini's served RF narrow INT8xINT8 NAX GEMMs, `M = 1..64`, single-input & Multi-3).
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
pub const MIN_M: u32 = 1;
pub const MAX_M: u32 = 64;
pub const MIN_K: u32 = 256;
pub const MAX_K: u32 = 65536;

pub const NarrowRfBn = enum(u8) { bn32, bn64, bn128 };
pub const NarrowRfNsg = enum(u8) { sg2, sg4 };

pub fn selectNarrowBm(m: u32) u32 {
    if (m <= 16) return 16;
    if (m <= 32) return 32;
    return 64;
}

pub fn bnValue(bn: NarrowRfBn) u32 {
    return switch (bn) {
        .bn32 => 32,
        .bn64 => 64,
        .bn128 => 128,
    };
}

pub fn nsgValue(nsg: NarrowRfNsg) u32 {
    return switch (nsg) {
        .sg2 => 2,
        .sg4 => 4,
    };
}

pub fn effectiveNsg(bm: u32, bn: NarrowRfBn, nsg: NarrowRfNsg) u32 {
    return if (bm == 64 and bn == .bn128) 4 else nsgValue(nsg);
}

pub const NarrowRfBundleRow = struct {
    multi3: bool,
    bm: u32,
    bn: NarrowRfBn,
    nsg: NarrowRfNsg,
    out_dtype: qs.DType,
    bundle: qs.KernelBundle,
};

pub const NARROW_RF_TABLE = [_]NarrowRfBundleRow{
    .{ .multi3 = false, .bm = 16, .bn = .bn64, .nsg = .sg4, .out_dtype = .bfloat16, .bundle = .{ .fn_name_z = fusion_gen.dense_i8_narrow_rf_16x64_sg4_bf16_metal_fn, .msl_source = fusion_gen.dense_i8_narrow_rf_16x64_sg4_bf16_metal_msl, .math_mode = fusion_gen.dense_i8_narrow_rf_16x64_sg4_bf16_metal_math_mode } },
    .{ .multi3 = false, .bm = 16, .bn = .bn64, .nsg = .sg4, .out_dtype = .float16, .bundle = .{ .fn_name_z = fusion_gen.dense_i8_narrow_rf_16x64_sg4_f16_metal_fn, .msl_source = fusion_gen.dense_i8_narrow_rf_16x64_sg4_f16_metal_msl, .math_mode = fusion_gen.dense_i8_narrow_rf_16x64_sg4_f16_metal_math_mode } },
    .{ .multi3 = false, .bm = 16, .bn = .bn64, .nsg = .sg4, .out_dtype = .float32, .bundle = .{ .fn_name_z = fusion_gen.dense_i8_narrow_rf_16x64_sg4_f32_metal_fn, .msl_source = fusion_gen.dense_i8_narrow_rf_16x64_sg4_f32_metal_msl, .math_mode = fusion_gen.dense_i8_narrow_rf_16x64_sg4_f32_metal_math_mode } },
    .{ .multi3 = false, .bm = 32, .bn = .bn64, .nsg = .sg4, .out_dtype = .bfloat16, .bundle = .{ .fn_name_z = fusion_gen.dense_i8_narrow_rf_32x64_sg4_bf16_metal_fn, .msl_source = fusion_gen.dense_i8_narrow_rf_32x64_sg4_bf16_metal_msl, .math_mode = fusion_gen.dense_i8_narrow_rf_32x64_sg4_bf16_metal_math_mode } },
    .{ .multi3 = false, .bm = 32, .bn = .bn64, .nsg = .sg4, .out_dtype = .float16, .bundle = .{ .fn_name_z = fusion_gen.dense_i8_narrow_rf_32x64_sg4_f16_metal_fn, .msl_source = fusion_gen.dense_i8_narrow_rf_32x64_sg4_f16_metal_msl, .math_mode = fusion_gen.dense_i8_narrow_rf_32x64_sg4_f16_metal_math_mode } },
    .{ .multi3 = false, .bm = 32, .bn = .bn64, .nsg = .sg4, .out_dtype = .float32, .bundle = .{ .fn_name_z = fusion_gen.dense_i8_narrow_rf_32x64_sg4_f32_metal_fn, .msl_source = fusion_gen.dense_i8_narrow_rf_32x64_sg4_f32_metal_msl, .math_mode = fusion_gen.dense_i8_narrow_rf_32x64_sg4_f32_metal_math_mode } },
    .{ .multi3 = false, .bm = 64, .bn = .bn64, .nsg = .sg4, .out_dtype = .bfloat16, .bundle = .{ .fn_name_z = fusion_gen.dense_i8_narrow_rf_64x64_sg4_bf16_metal_fn, .msl_source = fusion_gen.dense_i8_narrow_rf_64x64_sg4_bf16_metal_msl, .math_mode = fusion_gen.dense_i8_narrow_rf_64x64_sg4_bf16_metal_math_mode } },
    .{ .multi3 = false, .bm = 64, .bn = .bn64, .nsg = .sg4, .out_dtype = .float16, .bundle = .{ .fn_name_z = fusion_gen.dense_i8_narrow_rf_64x64_sg4_f16_metal_fn, .msl_source = fusion_gen.dense_i8_narrow_rf_64x64_sg4_f16_metal_msl, .math_mode = fusion_gen.dense_i8_narrow_rf_64x64_sg4_f16_metal_math_mode } },
    .{ .multi3 = false, .bm = 64, .bn = .bn64, .nsg = .sg4, .out_dtype = .float32, .bundle = .{ .fn_name_z = fusion_gen.dense_i8_narrow_rf_64x64_sg4_f32_metal_fn, .msl_source = fusion_gen.dense_i8_narrow_rf_64x64_sg4_f32_metal_msl, .math_mode = fusion_gen.dense_i8_narrow_rf_64x64_sg4_f32_metal_math_mode } },
    .{ .multi3 = false, .bm = 16, .bn = .bn32, .nsg = .sg2, .out_dtype = .bfloat16, .bundle = .{ .fn_name_z = fusion_gen.dense_i8_narrow_rf_16x32_sg2_bf16_metal_fn, .msl_source = fusion_gen.dense_i8_narrow_rf_16x32_sg2_bf16_metal_msl, .math_mode = fusion_gen.dense_i8_narrow_rf_16x32_sg2_bf16_metal_math_mode } },
    .{ .multi3 = false, .bm = 32, .bn = .bn32, .nsg = .sg2, .out_dtype = .bfloat16, .bundle = .{ .fn_name_z = fusion_gen.dense_i8_narrow_rf_32x32_sg2_bf16_metal_fn, .msl_source = fusion_gen.dense_i8_narrow_rf_32x32_sg2_bf16_metal_msl, .math_mode = fusion_gen.dense_i8_narrow_rf_32x32_sg2_bf16_metal_math_mode } },
    .{ .multi3 = false, .bm = 64, .bn = .bn32, .nsg = .sg2, .out_dtype = .bfloat16, .bundle = .{ .fn_name_z = fusion_gen.dense_i8_narrow_rf_64x32_sg2_bf16_metal_fn, .msl_source = fusion_gen.dense_i8_narrow_rf_64x32_sg2_bf16_metal_msl, .math_mode = fusion_gen.dense_i8_narrow_rf_64x32_sg2_bf16_metal_math_mode } },
    .{ .multi3 = false, .bm = 16, .bn = .bn128, .nsg = .sg2, .out_dtype = .bfloat16, .bundle = .{ .fn_name_z = fusion_gen.dense_i8_narrow_rf_16x128_sg2_bf16_metal_fn, .msl_source = fusion_gen.dense_i8_narrow_rf_16x128_sg2_bf16_metal_msl, .math_mode = fusion_gen.dense_i8_narrow_rf_16x128_sg2_bf16_metal_math_mode } },
    .{ .multi3 = false, .bm = 32, .bn = .bn128, .nsg = .sg2, .out_dtype = .bfloat16, .bundle = .{ .fn_name_z = fusion_gen.dense_i8_narrow_rf_32x128_sg2_bf16_metal_fn, .msl_source = fusion_gen.dense_i8_narrow_rf_32x128_sg2_bf16_metal_msl, .math_mode = fusion_gen.dense_i8_narrow_rf_32x128_sg2_bf16_metal_math_mode } },
    .{ .multi3 = false, .bm = 64, .bn = .bn128, .nsg = .sg4, .out_dtype = .bfloat16, .bundle = .{ .fn_name_z = fusion_gen.dense_i8_narrow_rf_64x128_sg4_bf16_metal_fn, .msl_source = fusion_gen.dense_i8_narrow_rf_64x128_sg4_bf16_metal_msl, .math_mode = fusion_gen.dense_i8_narrow_rf_64x128_sg4_bf16_metal_math_mode } },
    .{ .multi3 = true, .bm = 16, .bn = .bn64, .nsg = .sg4, .out_dtype = .bfloat16, .bundle = .{ .fn_name_z = fusion_gen.dense_i8_narrow_rf_m3_16x64_sg4_bf16_metal_fn, .msl_source = fusion_gen.dense_i8_narrow_rf_m3_16x64_sg4_bf16_metal_msl, .math_mode = fusion_gen.dense_i8_narrow_rf_m3_16x64_sg4_bf16_metal_math_mode } },
    .{ .multi3 = true, .bm = 32, .bn = .bn64, .nsg = .sg4, .out_dtype = .bfloat16, .bundle = .{ .fn_name_z = fusion_gen.dense_i8_narrow_rf_m3_32x64_sg4_bf16_metal_fn, .msl_source = fusion_gen.dense_i8_narrow_rf_m3_32x64_sg4_bf16_metal_msl, .math_mode = fusion_gen.dense_i8_narrow_rf_m3_32x64_sg4_bf16_metal_math_mode } },
    .{ .multi3 = true, .bm = 64, .bn = .bn64, .nsg = .sg4, .out_dtype = .bfloat16, .bundle = .{ .fn_name_z = fusion_gen.dense_i8_narrow_rf_m3_64x64_sg4_bf16_metal_fn, .msl_source = fusion_gen.dense_i8_narrow_rf_m3_64x64_sg4_bf16_metal_msl, .math_mode = fusion_gen.dense_i8_narrow_rf_m3_64x64_sg4_bf16_metal_math_mode } },
};

comptime {
    if (NARROW_RF_TABLE.len != narrow_rf_graphs.GRAPHS.len) {
        @compileError("NARROW_RF_TABLE and narrow_rf_graphs.GRAPHS length mismatch");
    }
    const s_ref = narrow_rf_graphs.g_narrow_rf_16x64_sg4_bf16.single;
    const m3_ref = narrow_rf_graphs.g_narrow_rf_m3_16x64_sg4_bf16.single;
    for (NARROW_RF_TABLE, narrow_rf_graphs.GRAPHS) |row, entry| {
        const root = entry.graph.single;
        if (row.multi3) {
            if (common.bufSlot(root, "xq0") != common.bufSlot(m3_ref, "xq0") or
                common.bufSlot(root, "xs0") != common.bufSlot(m3_ref, "xs0") or
                common.bufSlot(root, "xq1") != common.bufSlot(m3_ref, "xq1") or
                common.bufSlot(root, "xs1") != common.bufSlot(m3_ref, "xs1") or
                common.bufSlot(root, "xq2") != common.bufSlot(m3_ref, "xq2") or
                common.bufSlot(root, "xs2") != common.bufSlot(m3_ref, "xs2") or
                common.bufSlot(root, "wq") != common.bufSlot(m3_ref, "wq") or
                common.bufSlot(root, "ws") != common.bufSlot(m3_ref, "ws") or
                common.bufSlot(root, "y") != common.bufSlot(m3_ref, "y") or
                common.paramsSlot(root) != common.paramsSlot(m3_ref))
            {
                @compileError("Narrow RF Multi3 ABI slot drift");
            }
        } else {
            if (common.bufSlot(root, "xq") != common.bufSlot(s_ref, "xq") or
                common.bufSlot(root, "wq") != common.bufSlot(s_ref, "wq") or
                common.bufSlot(root, "xs") != common.bufSlot(s_ref, "xs") or
                common.bufSlot(root, "ws") != common.bufSlot(s_ref, "ws") or
                common.bufSlot(root, "y") != common.bufSlot(s_ref, "y") or
                common.paramsSlot(root) != common.paramsSlot(s_ref))
            {
                @compileError("Narrow RF Single ABI slot drift");
            }
        }
    }
}

pub fn lookupBundle(multi3: bool, bm: u32, bn: NarrowRfBn, nsg: NarrowRfNsg, out_dtype: qs.DType) ?qs.KernelBundle {
    const eff_nsg: NarrowRfNsg = if (bm == 64 and bn == .bn128) .sg4 else nsg;
    for (NARROW_RF_TABLE) |row| {
        if (row.multi3 == multi3 and row.bm == bm and row.bn == bn and row.nsg == eff_nsg and row.out_dtype == out_dtype) {
            return row.bundle;
        }
    }
    return null;
}

pub fn narrowRfGridTgs(m_rows: u32, n_cols: u32, bm: u32, bn: u32) u32 {
    const tm = common.ceilDiv(m_rows, bm);
    const tn = if (bm == 16) n_cols / bn else common.ceilDiv(n_cols, bn);
    return tm * tn;
}

// ── Single-input Narrow RF Contract & Dispatch ───────────────────────────────

pub const DenseNarrowRfSpec = struct {
    /// Quantized activations `[M, K]`, INT8, row-contiguous (`1 <= M <= 64`, `256 <= K <= 65536`, `K % 256 == 0`).
    xq: qs.Tensor,
    /// Quantized weights `[N, K]`, INT8, row-contiguous.
    wq: qs.Tensor,
    /// Row activation scales `[M]`, F32, row-contiguous.
    xs: qs.Tensor,
    /// Row weight scales `[N]`, F32, row-contiguous.
    ws: qs.Tensor,
    /// Output `[M, N]`, BF16 / F16 / F32, row-contiguous, non-aliasing.
    y: qs.Tensor,
    bn: NarrowRfBn = .bn64,
    nsg: NarrowRfNsg = .sg4,
};

pub const NarrowRfArg = enum(u8) { xq, wq, xs, ws, y };

pub const NarrowRfMeta = struct {
    bn: NarrowRfBn = .bn64,
    nsg: NarrowRfNsg = .sg4,
};

pub const NarrowRfDims = struct {
    m_rows: u32,
    n_cols: u32,
    k_dim: u32,
    bm: u32,
    bn: u32,
    eff_nsg: u32,
    grid_tgs: u32,
};

fn validateNarrowRfDims(
    facts: *const op_contract.Facts(NarrowRfArg),
    meta: NarrowRfMeta,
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

    const bm = selectNarrowBm(m);
    const bn_u = bnValue(meta.bn);
    if (meta.bn == .bn128 and meta.nsg == .sg4 and bm == 16) return error.InvalidShape;
    if (bm == 16) {
        if (n < bn_u or (n % bn_u) != 0) return error.InvalidShape;
    } else {
        if (n < bn_u or ((n % bn_u) != 0 and (meta.bn != .bn128 or (n % 64) != 0))) return error.InvalidShape;
    }

    if (xsf.shape[0] != xqf.shape[0] or wsf.shape[0] != wqf.shape[0]) return error.InvalidShape;
    if (yf.shape[0] != xqf.shape[0] or yf.shape[1] != wqf.shape[0]) return error.InvalidShape;

    const y_align: usize = if (yf.dtype == .float32) 4 else 2;
    if (!op_contract.isByteOffsetAligned(xqf, 4) or
        !op_contract.isByteOffsetAligned(xsf, 4) or
        !op_contract.isByteOffsetAligned(wsf, 4) or
        !op_contract.isByteOffsetAligned(yf, y_align))
    {
        return error.InvalidShape;
    }

    if (lookupBundle(false, bm, meta.bn, meta.nsg, yf.dtype) == null) return error.InvalidDType;

    const eff_nsg = effectiveNsg(bm, meta.bn, meta.nsg);
    const tgs = narrowRfGridTgs(m, n, bm, bn_u);
    const total_threads = try op_contract.checkedMulU64(tgs, eff_nsg * SIMD_WIDTH);
    if (total_threads > std.math.maxInt(i32)) return error.InvalidShape;

    return .{
        .dims = .{
            .m_rows = m,
            .n_cols = n,
            .k_dim = k,
            .bm = bm,
            .bn = bn_u,
            .eff_nsg = eff_nsg,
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

const OUT_DTYPES: op_contract.DTypeSet = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float16, .float32 });

pub const DENSE_NARROW_RF_CONTRACT: op_contract.OpContract(NarrowRfArg, common.Route, NarrowRfMeta, NarrowRfDims) = .{
    .args = .init(.{
        .xq = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .wq = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xs = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ws = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = OUT_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.dense_i8_narrow_rf_16x64_sg4_bf16_metal_fn,
            fusion_gen.dense_i8_narrow_rf_16x64_sg4_f16_metal_fn,
            fusion_gen.dense_i8_narrow_rf_16x64_sg4_f32_metal_fn,
            fusion_gen.dense_i8_narrow_rf_32x64_sg4_bf16_metal_fn,
            fusion_gen.dense_i8_narrow_rf_32x64_sg4_f16_metal_fn,
            fusion_gen.dense_i8_narrow_rf_32x64_sg4_f32_metal_fn,
            fusion_gen.dense_i8_narrow_rf_64x64_sg4_bf16_metal_fn,
            fusion_gen.dense_i8_narrow_rf_64x64_sg4_f16_metal_fn,
            fusion_gen.dense_i8_narrow_rf_64x64_sg4_f32_metal_fn,
            fusion_gen.dense_i8_narrow_rf_16x32_sg2_bf16_metal_fn,
            fusion_gen.dense_i8_narrow_rf_32x32_sg2_bf16_metal_fn,
            fusion_gen.dense_i8_narrow_rf_64x32_sg2_bf16_metal_fn,
            fusion_gen.dense_i8_narrow_rf_16x128_sg2_bf16_metal_fn,
            fusion_gen.dense_i8_narrow_rf_32x128_sg2_bf16_metal_fn,
            fusion_gen.dense_i8_narrow_rf_64x128_sg4_bf16_metal_fn,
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
    const v = try op_contract.validate(&DENSE_NARROW_RF_CONTRACT, .metal, &facts, .{ .bn = spec.bn, .nsg = spec.nsg });
    const dims = v.dims;
    const bundle = lookupBundle(false, dims.bm, spec.bn, spec.nsg, spec.y.dtype) orelse return error.UnsupportedDType;
    const tg_threads = dims.eff_nsg * SIMD_WIDTH;
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < tg_threads) return error.OccupancyFloorFailed;

    const grid = [3]u32{ dims.grid_tgs, 1, 1 };
    const tg = [3]u32{ tg_threads, 1, 1 };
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
            .static_tg_memory_bytes = narrow_rf_graphs.smemBytes(dims.bm, dims.bn, dims.eff_nsg),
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
    const v = try op_contract.validate(&DENSE_NARROW_RF_CONTRACT, .metal, &facts, .{ .bn = spec.bn, .nsg = spec.nsg });
    const bundle = lookupBundle(false, v.dims.bm, spec.bn, spec.nsg, spec.y.dtype) orelse return error.UnsupportedDType;
    const pso = try cache.getOrCompileBundle(dev, bundle);
    return encodeDenseNarrowRfWithPso(dev, enc, pso, spec);
}

// ── Multi-3 Narrow RF Contract & Dispatch ────────────────────────────────────

pub const DenseNarrowRfMulti3Spec = struct {
    xq0: qs.Tensor,
    xs0: qs.Tensor,
    xq1: qs.Tensor,
    xs1: qs.Tensor,
    xq2: qs.Tensor,
    xs2: qs.Tensor,
    wq: qs.Tensor,
    ws: qs.Tensor,
    y: qs.Tensor,
    n0_end: u32,
    n1_end: u32,
};

pub const NarrowRfMulti3Arg = enum(u8) { xq0, xs0, xq1, xs1, xq2, xs2, wq, ws, y };

pub const NarrowRfMulti3Meta = struct {
    n0_end: u32,
    n1_end: u32,
};

pub const NarrowRfMulti3Dims = struct {
    m_rows: u32,
    n_cols: u32,
    k_dim: u32,
    n0_end: u32,
    n1_end: u32,
    bm: u32,
    grid_tgs: u32,
};

fn validateNarrowRfMulti3Dims(
    facts: *const op_contract.Facts(NarrowRfMulti3Arg),
    meta: NarrowRfMulti3Meta,
) op_contract.Error!op_contract.Need(NarrowRfMulti3Arg, NarrowRfMulti3Dims) {
    const xq0f = facts.get(.xq0) orelse return error.InvalidShape;
    const xs0f = facts.get(.xs0) orelse return error.InvalidShape;
    const xq1f = facts.get(.xq1) orelse return error.InvalidShape;
    const xs1f = facts.get(.xs1) orelse return error.InvalidShape;
    const xq2f = facts.get(.xq2) orelse return error.InvalidShape;
    const xs2f = facts.get(.xs2) orelse return error.InvalidShape;
    const wqf = facts.get(.wq) orelse return error.InvalidShape;
    const wsf = facts.get(.ws) orelse return error.InvalidShape;
    const yf = facts.get(.y) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xq0f.shape[0]);
    const k = try op_contract.checkedPosDimU32(xq0f.shape[1]);
    const n = try op_contract.checkedPosDimU32(wqf.shape[0]);
    if (m < MIN_M or m > MAX_M) return error.InvalidShape;
    if (k < MIN_K or k > MAX_K or (k % 256) != 0) return error.InvalidShape;
    if (n < 64 or (n % 64) != 0) return error.InvalidShape;
    if (wqf.shape[1] != xq0f.shape[1]) return error.InvalidShape;
    if (xq1f.shape[0] != xq0f.shape[0] or xq1f.shape[1] != xq0f.shape[1]) return error.InvalidShape;
    if (xq2f.shape[0] != xq0f.shape[0] or xq2f.shape[1] != xq0f.shape[1]) return error.InvalidShape;
    if (xs0f.shape[0] != xq0f.shape[0] or xs1f.shape[0] != xq0f.shape[0] or xs2f.shape[0] != xq0f.shape[0]) return error.InvalidShape;
    if (wsf.shape[0] != wqf.shape[0]) return error.InvalidShape;
    if (yf.shape[0] != xq0f.shape[0] or yf.shape[1] != wqf.shape[0]) return error.InvalidShape;

    if (meta.n0_end == 0 or meta.n1_end <= meta.n0_end or meta.n1_end >= n) return error.InvalidShape;
    if ((meta.n0_end % 64) != 0 or (meta.n1_end % 64) != 0) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(xq0f, 4) or
        !op_contract.isByteOffsetAligned(xq1f, 4) or
        !op_contract.isByteOffsetAligned(xq2f, 4) or
        !op_contract.isByteOffsetAligned(xs0f, 4) or
        !op_contract.isByteOffsetAligned(xs1f, 4) or
        !op_contract.isByteOffsetAligned(xs2f, 4) or
        !op_contract.isByteOffsetAligned(wsf, 4) or
        !op_contract.isByteOffsetAligned(yf, 2))
    {
        return error.InvalidShape;
    }

    const bm = selectNarrowBm(m);
    const tgs = narrowRfGridTgs(m, n, bm, 64);
    const total_threads = try op_contract.checkedMulU64(tgs, 4 * SIMD_WIDTH);
    if (total_threads > std.math.maxInt(i32)) return error.InvalidShape;

    const x_elems = try op_contract.checkedMulU64(m, k);
    return .{
        .dims = .{
            .m_rows = m,
            .n_cols = n,
            .k_dim = k,
            .n0_end = meta.n0_end,
            .n1_end = meta.n1_end,
            .bm = bm,
            .grid_tgs = tgs,
        },
        .elems = .init(.{
            .xq0 = x_elems,
            .xs0 = m,
            .xq1 = x_elems,
            .xs1 = m,
            .xq2 = x_elems,
            .xs2 = m,
            .wq = try op_contract.checkedMulU64(n, k),
            .ws = n,
            .y = try op_contract.checkedMulU64(m, n),
        }),
    };
}

pub const DENSE_NARROW_RF_MULTI3_CONTRACT: op_contract.OpContract(NarrowRfMulti3Arg, common.Route, NarrowRfMulti3Meta, NarrowRfMulti3Dims) = .{
    .args = .init(.{
        .xq0 = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xs0 = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xq1 = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xs1 = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xq2 = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xs2 = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .wq = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ws = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.dense_i8_narrow_rf_m3_16x64_sg4_bf16_metal_fn,
            fusion_gen.dense_i8_narrow_rf_m3_32x64_sg4_bf16_metal_fn,
            fusion_gen.dense_i8_narrow_rf_m3_64x64_sg4_bf16_metal_fn,
        },
    }),
    .dims = validateNarrowRfMulti3Dims,
};

pub fn encodeDenseNarrowRfMulti3WithPso(
    dev: qs.Device,
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: DenseNarrowRfMulti3Spec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(NarrowRfMulti3Arg) = .init(.{
        .xq0 = spec.xq0.facts(),
        .xs0 = spec.xs0.facts(),
        .xq1 = spec.xq1.facts(),
        .xs1 = spec.xs1.facts(),
        .xq2 = spec.xq2.facts(),
        .xs2 = spec.xs2.facts(),
        .wq = spec.wq.facts(),
        .ws = spec.ws.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&DENSE_NARROW_RF_MULTI3_CONTRACT, .metal, &facts, .{ .n0_end = spec.n0_end, .n1_end = spec.n1_end });
    const dims = v.dims;
    const bundle = lookupBundle(true, dims.bm, .bn64, .sg4, .bfloat16) orelse return error.UnsupportedDType;
    const tg_threads: u32 = 4 * SIMD_WIDTH;
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < tg_threads) return error.OccupancyFloorFailed;

    const grid = [3]u32{ dims.grid_tgs, 1, 1 };
    const tg = [3]u32{ tg_threads, 1, 1 };
    const root = narrow_rf_graphs.g_narrow_rf_m3_16x64_sg4_bf16.single;
    const p: narrow_rf_graphs.Multi3Params = .{
        .m_rows = dims.m_rows,
        .n_cols = dims.n_cols,
        .k_dim = dims.k_dim,
        .n0_end = dims.n0_end,
        .n1_end = dims.n1_end,
    };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.xq0, comptime common.bufSlot(root, "xq0"));
    try enc.setTensorReadOnly(spec.xs0, comptime common.bufSlot(root, "xs0"));
    try enc.setTensorReadOnly(spec.xq1, comptime common.bufSlot(root, "xq1"));
    try enc.setTensorReadOnly(spec.xs1, comptime common.bufSlot(root, "xs1"));
    try enc.setTensorReadOnly(spec.xq2, comptime common.bufSlot(root, "xq2"));
    try enc.setTensorReadOnly(spec.xs2, comptime common.bufSlot(root, "xs2"));
    try enc.setTensorReadOnly(spec.wq, comptime common.bufSlot(root, "wq"));
    try enc.setTensorReadOnly(spec.ws, comptime common.bufSlot(root, "ws"));
    try enc.setTensor(spec.y, comptime common.bufSlot(root, "y"));
    try enc.setValue(narrow_rf_graphs.Multi3Params, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = narrow_rf_graphs.smemBytes(dims.bm, 64, 4),
        },
    };
}

pub fn encodeDenseNarrowRfMulti3(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: DenseNarrowRfMulti3Spec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(NarrowRfMulti3Arg) = .init(.{
        .xq0 = spec.xq0.facts(),
        .xs0 = spec.xs0.facts(),
        .xq1 = spec.xq1.facts(),
        .xs1 = spec.xs1.facts(),
        .xq2 = spec.xq2.facts(),
        .xs2 = spec.xs2.facts(),
        .wq = spec.wq.facts(),
        .ws = spec.ws.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&DENSE_NARROW_RF_MULTI3_CONTRACT, .metal, &facts, .{ .n0_end = spec.n0_end, .n1_end = spec.n1_end });
    const bundle = lookupBundle(true, v.dims.bm, .bn64, .sg4, .bfloat16) orelse return error.UnsupportedDType;
    const pso = try cache.getOrCompileBundle(dev, bundle);
    return encodeDenseNarrowRfMulti3WithPso(dev, enc, pso, spec);
}

// ── Host Unit & Negative Contract Tests ──────────────────────────────────────

test "dense_int8/narrow_rf_dispatch: single-input contract accepts valid Inkling 2 shapes and refuses bad ones" {
    const valid = op_contract.Facts(NarrowRfArg).init(.{
        .xq = common.makeFakeFacts(&.{ 16, 2304 }, .int8, 1),
        .wq = common.makeFakeFacts(&.{ 8640, 2304 }, .int8, 2),
        .xs = common.makeFakeFacts(&.{16}, .float32, 3),
        .ws = common.makeFakeFacts(&.{8640}, .float32, 4),
        .y = common.makeFakeFacts(&.{ 16, 8640 }, .bfloat16, 5),
    });
    const ok = try op_contract.validate(&DENSE_NARROW_RF_CONTRACT, .metal, &valid, .{ .bn = .bn64, .nsg = .sg4 });
    try std.testing.expectEqual(@as(u32, 16), ok.dims.bm);
    try std.testing.expectEqual(@as(u32, 135), ok.dims.grid_tgs);

    // BN=128 allows N % 64 == 0 when M > 16 (Inkling 2 q4 N=6592, 6592 % 128 == 64), refuses at M <= 16.
    const valid_128_tail = op_contract.Facts(NarrowRfArg).init(.{
        .xq = common.makeFakeFacts(&.{ 24, 2304 }, .int8, 1),
        .wq = common.makeFakeFacts(&.{ 6592, 2304 }, .int8, 2),
        .xs = common.makeFakeFacts(&.{24}, .float32, 3),
        .ws = common.makeFakeFacts(&.{6592}, .float32, 4),
        .y = common.makeFakeFacts(&.{ 24, 6592 }, .bfloat16, 5),
    });
    const ok_tail = try op_contract.validate(&DENSE_NARROW_RF_CONTRACT, .metal, &valid_128_tail, .{ .bn = .bn128, .nsg = .sg2 });
    try std.testing.expectEqual(@as(u32, 32), ok_tail.dims.bm);
    try std.testing.expectEqual(@as(u32, 52), ok_tail.dims.grid_tgs);

    var bad_128_m16 = valid_128_tail;
    bad_128_m16.set(.xq, common.makeFakeFacts(&.{ 16, 2304 }, .int8, 1));
    bad_128_m16.set(.xs, common.makeFakeFacts(&.{16}, .float32, 3));
    bad_128_m16.set(.y, common.makeFakeFacts(&.{ 16, 6592 }, .bfloat16, 5));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_NARROW_RF_CONTRACT, .metal, &bad_128_m16, .{ .bn = .bn128, .nsg = .sg2 }));

    // Refuse M > 64.
    var bad_m = valid;
    bad_m.set(.xq, common.makeFakeFacts(&.{ 65, 2304 }, .int8, 1));
    bad_m.set(.xs, common.makeFakeFacts(&.{65}, .float32, 3));
    bad_m.set(.y, common.makeFakeFacts(&.{ 65, 8640 }, .bfloat16, 5));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_NARROW_RF_CONTRACT, .metal, &bad_m, .{ .bn = .bn64, .nsg = .sg4 }));

    // Refuse K % 256 != 0.
    var bad_k = valid;
    bad_k.set(.xq, common.makeFakeFacts(&.{ 16, 384 }, .int8, 1));
    bad_k.set(.wq, common.makeFakeFacts(&.{ 8640, 384 }, .int8, 2));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_NARROW_RF_CONTRACT, .metal, &bad_k, .{ .bn = .bn64, .nsg = .sg4 }));

    // Refuse BN=128 NSG=4 at M<=16.
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_NARROW_RF_CONTRACT, .metal, &valid, .{ .bn = .bn128, .nsg = .sg4 }));

    // Refuse aliasing y == xq.
    var bad_alias = valid;
    bad_alias.set(.y, common.makeFakeFacts(&.{ 16, 8640 }, .bfloat16, 1));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_NARROW_RF_CONTRACT, .metal, &bad_alias, .{ .bn = .bn64, .nsg = .sg4 }));

    // Refuse wrong dtype on xs.
    var bad_dt = valid;
    bad_dt.set(.xs, common.makeFakeFacts(&.{16}, .bfloat16, 3));
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&DENSE_NARROW_RF_CONTRACT, .metal, &bad_dt, .{ .bn = .bn64, .nsg = .sg4 }));
}

test "dense_int8/narrow_rf_dispatch: multi3 contract validates splits and refuses bad splits" {
    const valid = op_contract.Facts(NarrowRfMulti3Arg).init(.{
        .xq0 = common.makeFakeFacts(&.{ 12, 2304 }, .int8, 1),
        .xs0 = common.makeFakeFacts(&.{12}, .float32, 2),
        .xq1 = common.makeFakeFacts(&.{ 12, 2304 }, .int8, 3),
        .xs1 = common.makeFakeFacts(&.{12}, .float32, 4),
        .xq2 = common.makeFakeFacts(&.{ 12, 2304 }, .int8, 5),
        .xs2 = common.makeFakeFacts(&.{12}, .float32, 6),
        .wq = common.makeFakeFacts(&.{ 8640, 2304 }, .int8, 7),
        .ws = common.makeFakeFacts(&.{8640}, .float32, 8),
        .y = common.makeFakeFacts(&.{ 12, 8640 }, .bfloat16, 9),
    });
    const ok = try op_contract.validate(&DENSE_NARROW_RF_MULTI3_CONTRACT, .metal, &valid, .{ .n0_end = 1024, .n1_end = 2048 });
    try std.testing.expectEqual(@as(u32, 16), ok.dims.bm);
    try std.testing.expectEqual(@as(u32, 135), ok.dims.grid_tgs);

    // Refuse non-monotonic, zero, out-of-bounds, and unaligned splits.
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_NARROW_RF_MULTI3_CONTRACT, .metal, &valid, .{ .n0_end = 0, .n1_end = 2048 }));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_NARROW_RF_MULTI3_CONTRACT, .metal, &valid, .{ .n0_end = 2048, .n1_end = 2048 }));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_NARROW_RF_MULTI3_CONTRACT, .metal, &valid, .{ .n0_end = 1024, .n1_end = 8640 }));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_NARROW_RF_MULTI3_CONTRACT, .metal, &valid, .{ .n0_end = 1000, .n1_end = 2048 }));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_NARROW_RF_MULTI3_CONTRACT, .metal, &valid, .{ .n0_end = 1024, .n1_end = 2000 }));
}
