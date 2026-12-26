// SPDX-License-Identifier: Apache-2.0
//! Fail-closed single-table runtime dispatcher for `DenseInt8RfGemmCore` (`gemm.metal` MODE 0/1, 16 graphs).

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const rf_graphs = @import("rf_graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;
const SIMD_WIDTH: u32 = 32;

// Function constant indices matching `groups/dense_int8/kernels/dense_int8_rf_core.qkh.hpp`.
pub const FC_K: u16 = 100;
pub const FC_N: u16 = 101;
pub const FC_SWZ: u16 = 102;
pub const FC_ORDER2D: u16 = 103;
pub const FC_SPLIT: u16 = 104;
pub const FC_NO_DEAD_TG: u16 = 105;
pub const FC_MODE: u16 = 111;

const I8_OR_BF16 = op_contract.DTypeSet.fromSlice(&.{ .int8, .bfloat16 });
const OUT_DTYPES = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32, .int32 });

fn makeBundle(comptime prefix: []const u8) qs.KernelBundle {
    return .{
        .fn_name_z = @field(fusion_gen, prefix ++ "_metal_fn"),
        .msl_source = @field(fusion_gen, prefix ++ "_metal_msl"),
        .math_mode = @field(fusion_gen, prefix ++ "_metal_math_mode"),
    };
}

fn ceilDivU64(a: u64, b: u64) u64 {
    return (a + b - 1) / b;
}

pub fn gemmSliceThreadgroups64(bm: u32, bn: u32, swz: u32, order2d: bool, no_dead_tg: bool, m: u32, n: u32) u64 {
    const tm = ceilDivU64(m, bm);
    const tn = ceilDivU64(n, bn);
    if (no_dead_tg) return tm * tn;
    const swz_s: u6 = @intCast(swz);
    const g = @min(@as(u64, 1) << swz_s, tm);
    if (order2d) {
        const gc = @min(@as(u64, 1) << swz_s, tn);
        return ceilDivU64(tm, g) * g * ceilDivU64(tn, gc) * gc;
    }
    return ceilDivU64(tm, g) * g * tn;
}

pub fn gemmSliceThreadgroups(bm: u32, bn: u32, swz: u32, order2d: bool, no_dead_tg: bool, m: u32, n: u32) u32 {
    return @intCast(gemmSliceThreadgroups64(bm, bn, swz, order2d, no_dead_tg, m, n));
}

pub const GemmMode01Tile = enum(u8) {
    t32x32_sg4,
    t32x128_sg4,
    t64x128_sg4,
    t64x128_sg8,
    t128x64_sg8,
    t128x128_sg8,
    t256x64_sg8,
    t256x128_sg16,
    t128x256_sg16,
};

pub const GemmMode01GraphRow = struct {
    is_int8: bool,
    tile: GemmMode01Tile,
    split_gt1: bool,
    out_dt: op_contract.DType,
    bm: u32,
    bn: u32,
    nsg: u32,
    bundle: qs.KernelBundle,
};

pub const GEMM_MODE01_TABLE = [_]GemmMode01GraphRow{
    .{ .is_int8 = true, .tile = .t32x128_sg4, .split_gt1 = false, .out_dt = .bfloat16, .bm = 32, .bn = 128, .nsg = 4, .bundle = makeBundle("dense_gemm_i8_32x128_bf16") },
    .{ .is_int8 = true, .tile = .t32x128_sg4, .split_gt1 = true, .out_dt = .int32, .bm = 32, .bn = 128, .nsg = 4, .bundle = makeBundle("dense_gemm_i8_32x128_sp") },
    .{ .is_int8 = true, .tile = .t64x128_sg4, .split_gt1 = false, .out_dt = .bfloat16, .bm = 64, .bn = 128, .nsg = 4, .bundle = makeBundle("dense_gemm_i8_64x128_bf16") },
    .{ .is_int8 = true, .tile = .t64x128_sg4, .split_gt1 = true, .out_dt = .int32, .bm = 64, .bn = 128, .nsg = 4, .bundle = makeBundle("dense_gemm_i8_64x128_sp") },
    .{ .is_int8 = true, .tile = .t64x128_sg8, .split_gt1 = false, .out_dt = .bfloat16, .bm = 64, .bn = 128, .nsg = 8, .bundle = makeBundle("dense_gemm_i8_64x128_sg8_bf16") },
    .{ .is_int8 = true, .tile = .t128x64_sg8, .split_gt1 = false, .out_dt = .bfloat16, .bm = 128, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_gemm_i8_128x64_bf16") },
    .{ .is_int8 = true, .tile = .t128x64_sg8, .split_gt1 = true, .out_dt = .int32, .bm = 128, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_gemm_i8_128x64_sp") },
    .{ .is_int8 = true, .tile = .t128x128_sg8, .split_gt1 = false, .out_dt = .bfloat16, .bm = 128, .bn = 128, .nsg = 8, .bundle = makeBundle("dense_gemm_i8_128x128_bf16") },
    .{ .is_int8 = true, .tile = .t128x128_sg8, .split_gt1 = true, .out_dt = .int32, .bm = 128, .bn = 128, .nsg = 8, .bundle = makeBundle("dense_gemm_i8_128x128_sp") },
    .{ .is_int8 = true, .tile = .t256x64_sg8, .split_gt1 = false, .out_dt = .bfloat16, .bm = 256, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_gemm_i8_256x64_bf16") },
    .{ .is_int8 = true, .tile = .t256x128_sg16, .split_gt1 = false, .out_dt = .bfloat16, .bm = 256, .bn = 128, .nsg = 16, .bundle = makeBundle("dense_gemm_i8_256x128_bf16") },
    .{ .is_int8 = true, .tile = .t256x128_sg16, .split_gt1 = true, .out_dt = .int32, .bm = 256, .bn = 128, .nsg = 16, .bundle = makeBundle("dense_gemm_i8_256x128_sp") },
    .{ .is_int8 = true, .tile = .t128x256_sg16, .split_gt1 = false, .out_dt = .bfloat16, .bm = 128, .bn = 256, .nsg = 16, .bundle = makeBundle("dense_gemm_i8_128x256_bf16") },
    .{ .is_int8 = false, .tile = .t32x32_sg4, .split_gt1 = true, .out_dt = .float32, .bm = 32, .bn = 32, .nsg = 4, .bundle = makeBundle("dense_gemm_bf16_32x32_sp") },
    .{ .is_int8 = false, .tile = .t64x128_sg4, .split_gt1 = false, .out_dt = .float32, .bm = 64, .bn = 128, .nsg = 4, .bundle = makeBundle("dense_gemm_bf16_64x128_f32") },
    .{ .is_int8 = false, .tile = .t64x128_sg4, .split_gt1 = true, .out_dt = .float32, .bm = 64, .bn = 128, .nsg = 4, .bundle = makeBundle("dense_gemm_bf16_64x128_sp") },
};

const GEMM_MODE01_KERNELS = blk: {
    var ks: [GEMM_MODE01_TABLE.len][:0]const u8 = undefined;
    for (GEMM_MODE01_TABLE, 0..) |row, i| ks[i] = row.bundle.fn_name_z;
    break :blk ks;
};

comptime {
    const s_ref = rf_graphs.g_gemm_i8_64x128_bf16.single;
    const s_alt = rf_graphs.g_gemm_i8_128x256_bf16.single;
    if (common.bufSlot(s_ref, "x") != common.bufSlot(s_alt, "x") or
        common.bufSlot(s_ref, "w") != common.bufSlot(s_alt, "w") or
        common.bufSlot(s_ref, "xs") != common.bufSlot(s_alt, "xs") or
        common.bufSlot(s_ref, "ws") != common.bufSlot(s_alt, "ws") or
        common.bufSlot(s_ref, "y") != common.bufSlot(s_alt, "y") or
        common.paramsSlot(s_ref) != common.paramsSlot(s_alt))
    {
        @compileError("GEMM_MODE01_TABLE scaled slot mismatch");
    }
    const r_ref = rf_graphs.g_gemm_bf16_64x128_f32.single;
    const r_alt = rf_graphs.g_gemm_i8_64x128_sp.single;
    if (common.bufSlot(r_ref, "x") != common.bufSlot(r_alt, "x") or
        common.bufSlot(r_ref, "w") != common.bufSlot(r_alt, "w") or
        common.bufSlot(r_ref, "y") != common.bufSlot(r_alt, "y") or
        common.paramsSlot(r_ref) != common.paramsSlot(r_alt))
    {
        @compileError("GEMM_MODE01_TABLE raw slot mismatch");
    }
}

pub const GemmMode01Arg = enum { x, w, xs, ws, y };

pub const GemmMode01Meta = struct {
    mode: u8 = 0, // 0 = whole-K, 1 = BK=64 loop
    tile: GemmMode01Tile,
    swz: u8 = 3,
    order2d: bool = false,
    no_dead_tg: bool = false,
    split: u8 = 1,
};

pub const GemmMode01Dims = struct {
    m: u32,
    n: u32,
    k: u32,
    has_scales: bool,
    row_idx: usize,
};

pub const GemmMode01Spec = struct {
    x: qs.Tensor,
    w: qs.Tensor,
    xs: ?qs.Tensor = null,
    ws: ?qs.Tensor = null,
    y: qs.Tensor,
    meta: GemmMode01Meta,
};

fn validateGemmMode01(
    facts: *const op_contract.Facts(GemmMode01Arg),
    meta: GemmMode01Meta,
) op_contract.Error!op_contract.Need(GemmMode01Arg, GemmMode01Dims) {
    if (meta.mode > 1 or meta.swz > 8 or meta.split < 1 or meta.split > 16) return error.InvalidShape;
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const wf = facts.get(.w) orelse return error.InvalidShape;
    const yf = facts.get(.y) orelse return error.InvalidShape;
    if (xf.dtype != wf.dtype) return error.InvalidDType;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n = try op_contract.checkedPosDimU32(wf.shape[0]);
    if (wf.shape[1] != xf.shape[1]) return error.InvalidShape;
    if (k < 64 or (k % 64) != 0 or k > 65536) return error.InvalidShape;
    if ((k % meta.split) != 0 or ((k / meta.split) % 64) != 0) return error.InvalidShape;

    const split_gt1 = meta.split > 1;
    const is_int8 = (xf.dtype == .int8);
    const has_scales = is_int8 and !split_gt1;
    const expected_y_m = try op_contract.checkedMulU64(m, meta.split);
    if (expected_y_m > std.math.maxInt(i32)) return error.InvalidShape;
    if (yf.shape[0] != @as(i32, @intCast(expected_y_m)) or yf.shape[1] != wf.shape[0]) return error.InvalidShape;
    if (split_gt1) {
        const mn = try op_contract.checkedMulU64(m, n);
        if (mn > std.math.maxInt(i32) - 256) return error.InvalidShape;
    }

    if (has_scales) {
        const xsf = facts.get(.xs) orelse return error.InvalidShape;
        const wsf = facts.get(.ws) orelse return error.InvalidShape;
        if (xsf.shape[0] != xf.shape[0] or wsf.shape[0] != wf.shape[0]) return error.InvalidShape;
        if (!op_contract.isByteOffsetAligned(xsf, 4) or !op_contract.isByteOffsetAligned(wsf, 4)) return error.InvalidShape;
    } else {
        if (facts.get(.xs) != null or facts.get(.ws) != null) return error.InvalidShape;
    }
    if (!op_contract.isByteOffsetAligned(xf, xf.dtype.byteSize()) or
        !op_contract.isByteOffsetAligned(wf, wf.dtype.byteSize()) or
        !op_contract.isByteOffsetAligned(yf, yf.dtype.byteSize()))
    {
        return error.InvalidShape;
    }

    var row_idx: ?usize = null;
    for (GEMM_MODE01_TABLE, 0..) |row, i| {
        if (row.is_int8 == is_int8 and row.tile == meta.tile and row.split_gt1 == split_gt1 and row.out_dt == yf.dtype) {
            row_idx = i;
            break;
        }
    }
    const ridx = row_idx orelse return error.InvalidDType;
    const row = &GEMM_MODE01_TABLE[ridx];
    const tgs_per_slice = gemmSliceThreadgroups64(row.bm, row.bn, meta.swz, meta.order2d, meta.no_dead_tg, m, n);
    const total_tgs = try op_contract.checkedMulU64(tgs_per_slice, meta.split);
    const total_threads = try op_contract.checkedMulU64(total_tgs, @as(u64, row.nsg) * SIMD_WIDTH);
    if (total_threads > std.math.maxInt(i32)) return error.InvalidShape;

    return .{
        .dims = .{ .m = m, .n = n, .k = k, .has_scales = has_scales, .row_idx = ridx },
        .elems = .init(.{
            .x = try op_contract.checkedMulU64(m, k),
            .w = try op_contract.checkedMulU64(n, k),
            .xs = if (has_scales) m else 0,
            .ws = if (has_scales) n else 0,
            .y = try op_contract.checkedMulU64(expected_y_m, n),
        }),
    };
}

pub const GEMM_MODE01_CONTRACT: op_contract.OpContract(GemmMode01Arg, common.Route, GemmMode01Meta, GemmMode01Dims) = .{
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = I8_OR_BF16, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = I8_OR_BF16, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xs = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ws = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = OUT_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .index = .init(.{
        .metal = .{ .width = .i64, .counts = .elements },
    }),
    .kernels = .init(.{
        .metal = &GEMM_MODE01_KERNELS,
    }),
    .dims = validateGemmMode01,
};

pub fn makeGemmMode01FnConstants(n_dim: u32, k_dim: u32, meta: GemmMode01Meta) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putInt32(FC_K, @intCast(k_dim));
    try fc.putInt32(FC_N, @intCast(n_dim));
    try fc.putInt32(FC_SWZ, @intCast(meta.swz));
    try fc.putBool(FC_ORDER2D, meta.order2d);
    try fc.putInt32(FC_SPLIT, @intCast(meta.split));
    try fc.putBool(FC_NO_DEAD_TG, meta.no_dead_tg);
    try fc.putInt32(FC_MODE, @intCast(meta.mode));
    return fc;
}

pub fn encodeGemmMode01WithPso(enc: *qs.Encoder, pso: qs.Pipeline, spec: GemmMode01Spec) common.DispatchError!common.DispatchResult {
    const facts: op_contract.Facts(GemmMode01Arg) = .init(.{
        .x = spec.x.facts(),
        .w = spec.w.facts(),
        .xs = if (spec.xs) |t| t.facts() else null,
        .ws = if (spec.ws) |t| t.facts() else null,
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&GEMM_MODE01_CONTRACT, .metal, &facts, spec.meta);
    const row = &GEMM_MODE01_TABLE[v.dims.row_idx];
    const tg_threads = row.nsg * SIMD_WIDTH;
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < tg_threads) return error.OccupancyFloorFailed;

    const p: rf_graphs.MParams = .{ .m_rows = v.dims.m };
    const tgs = gemmSliceThreadgroups(row.bm, row.bn, spec.meta.swz, spec.meta.order2d, spec.meta.no_dead_tg, v.dims.m, v.dims.n) * spec.meta.split;
    const grid: [3]u32 = .{ tgs, 1, 1 };
    const tg: [3]u32 = .{ tg_threads, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    if (v.dims.has_scales) {
        const root = rf_graphs.g_gemm_i8_64x128_bf16.single;
        try enc.setTensorReadOnly(spec.x, comptime common.bufSlot(root, "x"));
        try enc.setTensorReadOnly(spec.w, comptime common.bufSlot(root, "w"));
        try enc.setTensorReadOnly(spec.xs.?, comptime common.bufSlot(root, "xs"));
        try enc.setTensorReadOnly(spec.ws.?, comptime common.bufSlot(root, "ws"));
        try enc.setTensor(spec.y, comptime common.bufSlot(root, "y"));
        try enc.setValue(rf_graphs.MParams, &p, comptime common.paramsSlot(root));
    } else {
        const root = rf_graphs.g_gemm_bf16_64x128_f32.single;
        try enc.setTensorReadOnly(spec.x, comptime common.bufSlot(root, "x"));
        try enc.setTensorReadOnly(spec.w, comptime common.bufSlot(root, "w"));
        try enc.setTensor(spec.y, comptime common.bufSlot(root, "y"));
        try enc.setValue(rf_graphs.MParams, &p, comptime common.paramsSlot(root));
    }
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(row.bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = 0 },
    };
}

pub fn encodeGemmMode01(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: GemmMode01Spec) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(GemmMode01Arg) = .init(.{
        .x = spec.x.facts(),
        .w = spec.w.facts(),
        .xs = if (spec.xs) |t| t.facts() else null,
        .ws = if (spec.ws) |t| t.facts() else null,
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&GEMM_MODE01_CONTRACT, .metal, &facts, spec.meta);
    const row = &GEMM_MODE01_TABLE[v.dims.row_idx];
    const fc = try makeGemmMode01FnConstants(v.dims.n, v.dims.k, spec.meta);
    const pso = try cache.getOrCompileBundleFc(dev, row.bundle, &fc);
    return encodeGemmMode01WithPso(enc, pso, spec);
}

test "dense_int8/rf_dispatch: alignment and contract refusals" {
    const ok_facts: op_contract.Facts(GemmMode01Arg) = .init(.{
        .x = common.makeFakeFacts(&.{ 64, 256 }, .int8, 1),
        .w = common.makeFakeFacts(&.{ 128, 256 }, .int8, 2),
        .xs = common.makeFakeFacts(&.{64}, .float32, 3),
        .ws = common.makeFakeFacts(&.{128}, .float32, 4),
        .y = common.makeFakeFacts(&.{ 64, 128 }, .bfloat16, 5),
    });
    const meta: GemmMode01Meta = .{ .mode = 0, .tile = .t64x128_sg4, .swz = 3, .split = 1 };
    _ = try op_contract.validate(&GEMM_MODE01_CONTRACT, .metal, &ok_facts, meta);

    // Unaligned xs/ws/y refused
    var bad_xs = ok_facts;
    bad_xs.set(.xs, blk: {
        var f = common.makeFakeFacts(&.{64}, .float32, 3);
        f.byte_offset = 2;
        break :blk f;
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&GEMM_MODE01_CONTRACT, .metal, &bad_xs, meta));

    var bad_y = ok_facts;
    bad_y.set(.y, blk: {
        var f = common.makeFakeFacts(&.{ 64, 128 }, .bfloat16, 5);
        f.byte_offset = 1;
        break :blk f;
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&GEMM_MODE01_CONTRACT, .metal, &bad_y, meta));

    // Unaligned bf16 x/w refused
    var bf_ok: op_contract.Facts(GemmMode01Arg) = .init(.{
        .x = common.makeFakeFacts(&.{ 64, 256 }, .bfloat16, 1),
        .w = common.makeFakeFacts(&.{ 128, 256 }, .bfloat16, 2),
        .xs = null,
        .ws = null,
        .y = common.makeFakeFacts(&.{ 64, 128 }, .float32, 3),
    });
    _ = try op_contract.validate(&GEMM_MODE01_CONTRACT, .metal, &bf_ok, meta);
    bf_ok.set(.x, blk: {
        var f = common.makeFakeFacts(&.{ 64, 256 }, .bfloat16, 1);
        f.byte_offset = 1;
        break :blk f;
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&GEMM_MODE01_CONTRACT, .metal, &bf_ok, meta));
}
