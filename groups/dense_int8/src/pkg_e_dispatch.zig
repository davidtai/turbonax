// SPDX-License-Identifier: Apache-2.0
//! Fail-closed single-table runtime dispatchers for Package E `turbonax_dense_int8` kernels:
//!   1. `encodeGemmMode01` (`gemm.metal` MODE 0/1 INT8 & BF16, split/unsplit, 44 graphs)
//!   2. `encodeW8A8FoldSmem` (`w8a8_fold.metal` layout S / mode 3, half-tile `N % 64 == 0`, 6 graphs)
//!   3. `encodeDenseFoldExt` (`gemm.metal` MODE 2 extended + `TNX_FINAL_DN` with `i32 dn_vals`, 45 graphs)
//!   4. `encodeDenseNarrowExt` (`hint8_nax_narrow` NARROW_OP 1/3 + `hint8_decode_narrow` NARROW_OP 1, 84 graphs)
//!   5. `encodeDenseNarrowFused` (`hint8_decode_narrow` NARROW_OP 3, `M=1..16`, all 9 `(x,y)` dtypes, 9 graphs)

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const pkg_e_graphs = @import("pkg_e_graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;
const SIMD_WIDTH: u32 = 32;

// ── Function constant indices matching `groups/dense_int8/kernels/dense_int8_hooks.qkh.hpp` ──
pub const FC_K: u16 = 100;
pub const FC_FB: u16 = 101;
pub const FC_SWZ: u16 = 102;
pub const FC_ORDER2D: u16 = 103;
pub const FC_SPLIT: u16 = 104;
pub const FC_NO_DEAD_TG: u16 = 105;
pub const FC_MODE2_PIPE: u16 = 106;
pub const FC_NSG: u16 = 107;
pub const FC_WS_BLK: u16 = 108;
pub const FC_XS_BLK: u16 = 109;
pub const FC_IS_BLOCK: u16 = 110;
pub const FC_MODE: u16 = 111;

const FLOAT_DTYPES = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float16, .float32 });
const OUT_OR_I32_DTYPES = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float16, .float32, .int32 });
const I8_OR_BF16 = op_contract.DTypeSet.fromSlice(&.{ .int8, .bfloat16 });

fn makeBundle(comptime prefix: []const u8) qs.KernelBundle {
    return .{
        .fn_name_z = @field(fusion_gen, prefix ++ "_metal_fn"),
        .msl_source = @field(fusion_gen, prefix ++ "_metal_msl"),
        .math_mode = @field(fusion_gen, prefix ++ "_metal_math_mode"),
    };
}

pub fn gemmSliceThreadgroups(bm: u32, bn: u32, swz: u32, order2d: bool, no_dead_tg: bool, m: u32, n: u32) u32 {
    const tm = common.ceilDiv(m, bm);
    const tn = common.ceilDiv(n, bn);
    if (no_dead_tg) return tm * tn;
    const swz_s: u5 = @intCast(swz);
    const g = @min(@as(u32, 1) << swz_s, tm);
    if (order2d) {
        const gc = @min(@as(u32, 1) << swz_s, tn);
        return common.ceilDiv(tm, g) * g * common.ceilDiv(tn, gc) * gc;
    }
    return common.ceilDiv(tm, g) * g * tn;
}

// ═════════════════════════════════════════════════════════════════════════════
// 1. Gemm MODE 0/1 (`src/kernels/gemm.metal`, 44 graphs)
// ═════════════════════════════════════════════════════════════════════════════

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
    .{ .is_int8 = true, .tile = .t32x128_sg4, .split_gt1 = false, .out_dt = .float16, .bm = 32, .bn = 128, .nsg = 4, .bundle = makeBundle("dense_gemm_i8_32x128_f16") },
    .{ .is_int8 = true, .tile = .t32x128_sg4, .split_gt1 = false, .out_dt = .float32, .bm = 32, .bn = 128, .nsg = 4, .bundle = makeBundle("dense_gemm_i8_32x128_f32") },
    .{ .is_int8 = true, .tile = .t32x128_sg4, .split_gt1 = true, .out_dt = .int32, .bm = 32, .bn = 128, .nsg = 4, .bundle = makeBundle("dense_gemm_i8_32x128_sp") },
    .{ .is_int8 = true, .tile = .t64x128_sg4, .split_gt1 = false, .out_dt = .bfloat16, .bm = 64, .bn = 128, .nsg = 4, .bundle = makeBundle("dense_gemm_i8_64x128_bf16") },
    .{ .is_int8 = true, .tile = .t64x128_sg4, .split_gt1 = false, .out_dt = .float16, .bm = 64, .bn = 128, .nsg = 4, .bundle = makeBundle("dense_gemm_i8_64x128_f16") },
    .{ .is_int8 = true, .tile = .t64x128_sg4, .split_gt1 = false, .out_dt = .float32, .bm = 64, .bn = 128, .nsg = 4, .bundle = makeBundle("dense_gemm_i8_64x128_f32") },
    .{ .is_int8 = true, .tile = .t64x128_sg4, .split_gt1 = true, .out_dt = .int32, .bm = 64, .bn = 128, .nsg = 4, .bundle = makeBundle("dense_gemm_i8_64x128_sp") },
    .{ .is_int8 = true, .tile = .t64x128_sg8, .split_gt1 = false, .out_dt = .bfloat16, .bm = 64, .bn = 128, .nsg = 8, .bundle = makeBundle("dense_gemm_i8_64x128_sg8_bf16") },
    .{ .is_int8 = true, .tile = .t64x128_sg8, .split_gt1 = false, .out_dt = .float16, .bm = 64, .bn = 128, .nsg = 8, .bundle = makeBundle("dense_gemm_i8_64x128_sg8_f16") },
    .{ .is_int8 = true, .tile = .t64x128_sg8, .split_gt1 = false, .out_dt = .float32, .bm = 64, .bn = 128, .nsg = 8, .bundle = makeBundle("dense_gemm_i8_64x128_sg8_f32") },
    .{ .is_int8 = true, .tile = .t64x128_sg8, .split_gt1 = true, .out_dt = .int32, .bm = 64, .bn = 128, .nsg = 8, .bundle = makeBundle("dense_gemm_i8_64x128_sg8_sp") },
    .{ .is_int8 = true, .tile = .t128x64_sg8, .split_gt1 = false, .out_dt = .bfloat16, .bm = 128, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_gemm_i8_128x64_bf16") },
    .{ .is_int8 = true, .tile = .t128x64_sg8, .split_gt1 = false, .out_dt = .float16, .bm = 128, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_gemm_i8_128x64_f16") },
    .{ .is_int8 = true, .tile = .t128x64_sg8, .split_gt1 = false, .out_dt = .float32, .bm = 128, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_gemm_i8_128x64_f32") },
    .{ .is_int8 = true, .tile = .t128x64_sg8, .split_gt1 = true, .out_dt = .int32, .bm = 128, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_gemm_i8_128x64_sp") },
    .{ .is_int8 = true, .tile = .t128x128_sg8, .split_gt1 = false, .out_dt = .bfloat16, .bm = 128, .bn = 128, .nsg = 8, .bundle = makeBundle("dense_gemm_i8_128x128_bf16") },
    .{ .is_int8 = true, .tile = .t128x128_sg8, .split_gt1 = false, .out_dt = .float16, .bm = 128, .bn = 128, .nsg = 8, .bundle = makeBundle("dense_gemm_i8_128x128_f16") },
    .{ .is_int8 = true, .tile = .t128x128_sg8, .split_gt1 = false, .out_dt = .float32, .bm = 128, .bn = 128, .nsg = 8, .bundle = makeBundle("dense_gemm_i8_128x128_f32") },
    .{ .is_int8 = true, .tile = .t128x128_sg8, .split_gt1 = true, .out_dt = .int32, .bm = 128, .bn = 128, .nsg = 8, .bundle = makeBundle("dense_gemm_i8_128x128_sp") },
    .{ .is_int8 = true, .tile = .t256x64_sg8, .split_gt1 = false, .out_dt = .bfloat16, .bm = 256, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_gemm_i8_256x64_bf16") },
    .{ .is_int8 = true, .tile = .t256x64_sg8, .split_gt1 = false, .out_dt = .float16, .bm = 256, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_gemm_i8_256x64_f16") },
    .{ .is_int8 = true, .tile = .t256x64_sg8, .split_gt1 = false, .out_dt = .float32, .bm = 256, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_gemm_i8_256x64_f32") },
    .{ .is_int8 = true, .tile = .t256x64_sg8, .split_gt1 = true, .out_dt = .int32, .bm = 256, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_gemm_i8_256x64_sp") },
    .{ .is_int8 = true, .tile = .t256x128_sg16, .split_gt1 = false, .out_dt = .bfloat16, .bm = 256, .bn = 128, .nsg = 16, .bundle = makeBundle("dense_gemm_i8_256x128_bf16") },
    .{ .is_int8 = true, .tile = .t256x128_sg16, .split_gt1 = false, .out_dt = .float16, .bm = 256, .bn = 128, .nsg = 16, .bundle = makeBundle("dense_gemm_i8_256x128_f16") },
    .{ .is_int8 = true, .tile = .t256x128_sg16, .split_gt1 = false, .out_dt = .float32, .bm = 256, .bn = 128, .nsg = 16, .bundle = makeBundle("dense_gemm_i8_256x128_f32") },
    .{ .is_int8 = true, .tile = .t256x128_sg16, .split_gt1 = true, .out_dt = .int32, .bm = 256, .bn = 128, .nsg = 16, .bundle = makeBundle("dense_gemm_i8_256x128_sp") },
    .{ .is_int8 = true, .tile = .t128x256_sg16, .split_gt1 = false, .out_dt = .bfloat16, .bm = 128, .bn = 256, .nsg = 16, .bundle = makeBundle("dense_gemm_i8_128x256_bf16") },
    .{ .is_int8 = true, .tile = .t128x256_sg16, .split_gt1 = false, .out_dt = .float16, .bm = 128, .bn = 256, .nsg = 16, .bundle = makeBundle("dense_gemm_i8_128x256_f16") },
    .{ .is_int8 = true, .tile = .t128x256_sg16, .split_gt1 = false, .out_dt = .float32, .bm = 128, .bn = 256, .nsg = 16, .bundle = makeBundle("dense_gemm_i8_128x256_f32") },
    .{ .is_int8 = true, .tile = .t128x256_sg16, .split_gt1 = true, .out_dt = .int32, .bm = 128, .bn = 256, .nsg = 16, .bundle = makeBundle("dense_gemm_i8_128x256_sp") },
    .{ .is_int8 = false, .tile = .t32x32_sg4, .split_gt1 = false, .out_dt = .bfloat16, .bm = 32, .bn = 32, .nsg = 4, .bundle = makeBundle("dense_gemm_bf16_32x32_bf16") },
    .{ .is_int8 = false, .tile = .t32x32_sg4, .split_gt1 = false, .out_dt = .float16, .bm = 32, .bn = 32, .nsg = 4, .bundle = makeBundle("dense_gemm_bf16_32x32_f16") },
    .{ .is_int8 = false, .tile = .t32x32_sg4, .split_gt1 = false, .out_dt = .float32, .bm = 32, .bn = 32, .nsg = 4, .bundle = makeBundle("dense_gemm_bf16_32x32_f32") },
    .{ .is_int8 = false, .tile = .t32x32_sg4, .split_gt1 = true, .out_dt = .float32, .bm = 32, .bn = 32, .nsg = 4, .bundle = makeBundle("dense_gemm_bf16_32x32_sp") },
    .{ .is_int8 = false, .tile = .t64x128_sg4, .split_gt1 = false, .out_dt = .bfloat16, .bm = 64, .bn = 128, .nsg = 4, .bundle = makeBundle("dense_gemm_bf16_64x128_bf16") },
    .{ .is_int8 = false, .tile = .t64x128_sg4, .split_gt1 = false, .out_dt = .float16, .bm = 64, .bn = 128, .nsg = 4, .bundle = makeBundle("dense_gemm_bf16_64x128_f16") },
    .{ .is_int8 = false, .tile = .t64x128_sg4, .split_gt1 = false, .out_dt = .float32, .bm = 64, .bn = 128, .nsg = 4, .bundle = makeBundle("dense_gemm_bf16_64x128_f32") },
    .{ .is_int8 = false, .tile = .t64x128_sg4, .split_gt1 = true, .out_dt = .float32, .bm = 64, .bn = 128, .nsg = 4, .bundle = makeBundle("dense_gemm_bf16_64x128_sp") },
    .{ .is_int8 = false, .tile = .t128x64_sg8, .split_gt1 = false, .out_dt = .bfloat16, .bm = 128, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_gemm_bf16_128x64_bf16") },
    .{ .is_int8 = false, .tile = .t128x64_sg8, .split_gt1 = false, .out_dt = .float16, .bm = 128, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_gemm_bf16_128x64_f16") },
    .{ .is_int8 = false, .tile = .t128x64_sg8, .split_gt1 = false, .out_dt = .float32, .bm = 128, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_gemm_bf16_128x64_f32") },
    .{ .is_int8 = false, .tile = .t128x64_sg8, .split_gt1 = true, .out_dt = .float32, .bm = 128, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_gemm_bf16_128x64_sp") },
};

const GEMM_MODE01_KERNELS = blk: {
    var ks: [GEMM_MODE01_TABLE.len][:0]const u8 = undefined;
    for (GEMM_MODE01_TABLE, 0..) |row, i| ks[i] = row.bundle.fn_name_z;
    break :blk ks;
};

comptime {
    const s_ref = pkg_e_graphs.g_gemm_i8_64x128_bf16.single;
    const s_alt = pkg_e_graphs.g_gemm_i8_128x64_f32.single;
    if (common.bufSlot(s_ref, "x") != common.bufSlot(s_alt, "x") or
        common.bufSlot(s_ref, "w") != common.bufSlot(s_alt, "w") or
        common.bufSlot(s_ref, "xs") != common.bufSlot(s_alt, "xs") or
        common.bufSlot(s_ref, "ws") != common.bufSlot(s_alt, "ws") or
        common.bufSlot(s_ref, "y") != common.bufSlot(s_alt, "y") or
        common.paramsSlot(s_ref) != common.paramsSlot(s_alt))
    {
        @compileError("GEMM_MODE01_TABLE scaled slot mismatch");
    }
    const r_ref = pkg_e_graphs.g_gemm_bf16_64x128_bf16.single;
    const r_alt = pkg_e_graphs.g_gemm_i8_128x64_sp.single;
    if (common.bufSlot(r_ref, "x") != common.bufSlot(r_alt, "x") or
        common.bufSlot(r_ref, "w") != common.bufSlot(r_alt, "w") or
        common.bufSlot(r_ref, "y") != common.bufSlot(r_alt, "y") or
        common.paramsSlot(r_ref) != common.paramsSlot(r_alt))
    {
        @compileError("GEMM_MODE01_TABLE raw slot mismatch");
    }
}

pub const GemmMode01Meta = struct {
    mode: u8 = 0, // 0 or 1
    tile: GemmMode01Tile = .t64x128_sg4,
    swz: u32 = 3,
    order2d: bool = false,
    no_dead_tg: bool = false,
    split: u32 = 1,
};

pub const GemmMode01Spec = struct {
    x: qs.Tensor,
    w: qs.Tensor,
    xs: ?qs.Tensor = null,
    ws: ?qs.Tensor = null,
    y: qs.Tensor,
    meta: GemmMode01Meta = .{},
};

pub const GemmMode01Arg = enum(u8) { x, w, xs, ws, y };
pub const GemmMode01Dims = struct {
    m: u32,
    n: u32,
    k: u32,
    has_scales: bool,
    row_idx: usize,
};

fn validateGemmMode01(facts: *const op_contract.Facts(GemmMode01Arg), meta: GemmMode01Meta) op_contract.Error!op_contract.Need(GemmMode01Arg, GemmMode01Dims) {
    if (meta.mode > 1 or meta.swz > 4 or meta.split < 1 or meta.split > 16) return error.InvalidShape;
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
        .y = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = OUT_OR_I32_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &GEMM_MODE01_KERNELS,
    }),
    .dims = validateGemmMode01,
};

pub fn makeGemmMode01FnConstants(k_dim: u32, meta: GemmMode01Meta) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putInt32(FC_K, @intCast(k_dim));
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
    if (pso.kernel_id != op_contract.kernelId(row.bundle.fn_name_z)) return error.InvalidShape;
    const tg_threads = row.nsg * SIMD_WIDTH;
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < tg_threads) return error.OccupancyFloorFailed;

    const p: pkg_e_graphs.MnParams = .{ .m_rows = v.dims.m, .n_cols = v.dims.n };
    const tgs = gemmSliceThreadgroups(row.bm, row.bn, spec.meta.swz, spec.meta.order2d, spec.meta.no_dead_tg, v.dims.m, v.dims.n) * spec.meta.split;
    const grid: [3]u32 = .{ tgs, 1, 1 };
    const tg: [3]u32 = .{ tg_threads, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    if (v.dims.has_scales) {
        const root = pkg_e_graphs.g_gemm_i8_64x128_bf16.single;
        try enc.setTensorReadOnly(spec.x, comptime common.bufSlot(root, "x"));
        try enc.setTensorReadOnly(spec.w, comptime common.bufSlot(root, "w"));
        try enc.setTensorReadOnly(spec.xs.?, comptime common.bufSlot(root, "xs"));
        try enc.setTensorReadOnly(spec.ws.?, comptime common.bufSlot(root, "ws"));
        try enc.setTensor(spec.y, comptime common.bufSlot(root, "y"));
        try enc.setValue(pkg_e_graphs.MnParams, &p, comptime common.paramsSlot(root));
    } else {
        const root = pkg_e_graphs.g_gemm_bf16_64x128_bf16.single;
        try enc.setTensorReadOnly(spec.x, comptime common.bufSlot(root, "x"));
        try enc.setTensorReadOnly(spec.w, comptime common.bufSlot(root, "w"));
        try enc.setTensor(spec.y, comptime common.bufSlot(root, "y"));
        try enc.setValue(pkg_e_graphs.MnParams, &p, comptime common.paramsSlot(root));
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
    const fc = try makeGemmMode01FnConstants(v.dims.k, spec.meta);
    const src = row.bundle.msl_source orelse return error.UnsupportedOperation;
    const pso = try cache.getOrCompileStaticFc(dev, .msl, src, row.bundle.fn_name_z, row.bundle.math_mode, &fc);
    return encodeGemmMode01WithPso(enc, pso, spec);
}

// ═════════════════════════════════════════════════════════════════════════════
// 3. W8A8FoldSmemCore (`src/w8a8/w8a8_fold.metal` layout S / mode 3, 6 graphs)
// ═════════════════════════════════════════════════════════════════════════════

pub const FoldSmemGraphRow = struct {
    wrow: bool,
    out_dt: op_contract.DType,
    smem: u32,
    bundle: qs.KernelBundle,
};

pub const FOLD_SMEM_TABLE = [_]FoldSmemGraphRow{
    .{ .wrow = false, .out_dt = .bfloat16, .smem = pkg_e_graphs.FOLD_SMEM_W0_BYTES, .bundle = makeBundle("dense_fold_smem_w0_bf16") },
    .{ .wrow = false, .out_dt = .float16, .smem = pkg_e_graphs.FOLD_SMEM_W0_BYTES, .bundle = makeBundle("dense_fold_smem_w0_f16") },
    .{ .wrow = false, .out_dt = .float32, .smem = pkg_e_graphs.FOLD_SMEM_W0_BYTES, .bundle = makeBundle("dense_fold_smem_w0_f32") },
    .{ .wrow = true, .out_dt = .bfloat16, .smem = pkg_e_graphs.FOLD_SMEM_W1_BYTES, .bundle = makeBundle("dense_fold_smem_w1_bf16") },
    .{ .wrow = true, .out_dt = .float16, .smem = pkg_e_graphs.FOLD_SMEM_W1_BYTES, .bundle = makeBundle("dense_fold_smem_w1_f16") },
    .{ .wrow = true, .out_dt = .float32, .smem = pkg_e_graphs.FOLD_SMEM_W1_BYTES, .bundle = makeBundle("dense_fold_smem_w1_f32") },
};

comptime {
    const ref = pkg_e_graphs.g_fold_smem_w0_bf16.single;
    const alt = pkg_e_graphs.g_fold_smem_w1_f32.single;
    if (common.bufSlot(ref, "x") != common.bufSlot(alt, "x") or
        common.bufSlot(ref, "w") != common.bufSlot(alt, "w") or
        common.bufSlot(ref, "xs") != common.bufSlot(alt, "xs") or
        common.bufSlot(ref, "ws") != common.bufSlot(alt, "ws") or
        common.bufSlot(ref, "y") != common.bufSlot(alt, "y") or
        common.paramsSlot(ref) != common.paramsSlot(alt))
    {
        @compileError("FOLD_SMEM_TABLE slot mismatch");
    }
}

pub const W8A8FoldSmemMeta = struct { fb: u32 = 256, wrow: bool = false };
pub const W8A8FoldSmemSpec = struct { x: qs.Tensor, w: qs.Tensor, xs: qs.Tensor, ws: qs.Tensor, y: qs.Tensor, meta: W8A8FoldSmemMeta = .{} };
pub const FoldSmemArg = enum(u8) { x, w, xs, ws, y };
pub const FoldSmemDims = struct { m: u32, n: u32, k: u32, row_idx: usize };

fn isValidFb(fb: u32) bool {
    return fb == 32 or fb == 64 or fb == 128 or fb == 256;
}

fn validateFoldSmem(facts: *const op_contract.Facts(FoldSmemArg), meta: W8A8FoldSmemMeta) op_contract.Error!op_contract.Need(FoldSmemArg, FoldSmemDims) {
    if (!isValidFb(meta.fb)) return error.InvalidShape;
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const wf = facts.get(.w) orelse return error.InvalidShape;
    const xsf = facts.get(.xs) orelse return error.InvalidShape;
    const wsf = facts.get(.ws) orelse return error.InvalidShape;
    const yf = facts.get(.y) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n = try op_contract.checkedPosDimU32(wf.shape[0]);
    if (wf.shape[1] != xf.shape[1]) return error.InvalidShape;
    if (k < 64 or (k % 64) != 0 or (k % meta.fb) != 0 or k > 65536) return error.InvalidShape;
    // Supports half last tile (`N % 64 == 0`, including `N % 128 == 64`):
    if (n < 64 or (n % 64) != 0) return error.InvalidShape;
    if (yf.shape[0] != xf.shape[0] or yf.shape[1] != wf.shape[0]) return error.InvalidShape;

    const nb = k / meta.fb;
    if (xsf.shape[0] != @as(i32, @intCast(nb)) or xsf.shape[1] != xf.shape[0]) return error.InvalidShape;
    const ws_elems: u64 = if (meta.wrow) blk_w: {
        if (wsf.ndim != 1 or wsf.shape[0] != wf.shape[0]) return error.InvalidShape;
        break :blk_w n;
    } else blk_w: {
        if (wsf.ndim != 2 or wsf.shape[0] != @as(i32, @intCast(nb)) or wsf.shape[1] != wf.shape[0]) return error.InvalidShape;
        break :blk_w try op_contract.checkedMulU64(nb, n);
    };

    // Widest accesses: x uint (4B), w uint4 (16B), xs/ws float (4B), y vec<T, 4> (dtype * 4 = 8B/16B).
    if (!op_contract.isByteOffsetAligned(xf, 4) or
        !op_contract.isByteOffsetAligned(wf, 16) or
        !op_contract.isByteOffsetAligned(xsf, 4) or
        !op_contract.isByteOffsetAligned(wsf, 4) or
        !op_contract.isByteOffsetAligned(yf, yf.dtype.byteSize() * 4))
    {
        return error.InvalidShape;
    }

    var row_idx: ?usize = null;
    for (FOLD_SMEM_TABLE, 0..) |row, i| {
        if (row.wrow == meta.wrow and row.out_dt == yf.dtype) {
            row_idx = i;
            break;
        }
    }
    const ridx = row_idx orelse return error.InvalidDType;
    return .{
        .dims = .{ .m = m, .n = n, .k = k, .row_idx = ridx },
        .elems = .init(.{
            .x = try op_contract.checkedMulU64(m, k),
            .w = try op_contract.checkedMulU64(n, k),
            .xs = try op_contract.checkedMulU64(nb, m),
            .ws = ws_elems,
            .y = try op_contract.checkedMulU64(m, n),
        }),
    };
}

pub const FOLD_SMEM_CONTRACT: op_contract.OpContract(FoldSmemArg, common.Route, W8A8FoldSmemMeta, FoldSmemDims) = .{
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xs = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ws = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = FLOAT_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.dense_fold_smem_w0_bf16_metal_fn,
            fusion_gen.dense_fold_smem_w0_f16_metal_fn,
            fusion_gen.dense_fold_smem_w0_f32_metal_fn,
            fusion_gen.dense_fold_smem_w1_bf16_metal_fn,
            fusion_gen.dense_fold_smem_w1_f16_metal_fn,
            fusion_gen.dense_fold_smem_w1_f32_metal_fn,
        },
    }),
    .dims = validateFoldSmem,
};

pub fn makeFoldSmemFnConstants(k_dim: u32, fb: u32) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putInt32(FC_K, @intCast(k_dim));
    try fc.putInt32(FC_FB, @intCast(fb));
    return fc;
}

pub fn encodeW8A8FoldSmemWithPso(enc: *qs.Encoder, pso: qs.Pipeline, spec: W8A8FoldSmemSpec) common.DispatchError!common.DispatchResult {
    const facts: op_contract.Facts(FoldSmemArg) = .init(.{
        .x = spec.x.facts(),
        .w = spec.w.facts(),
        .xs = spec.xs.facts(),
        .ws = spec.ws.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&FOLD_SMEM_CONTRACT, .metal, &facts, spec.meta);
    const row = &FOLD_SMEM_TABLE[v.dims.row_idx];
    if (pso.kernel_id != op_contract.kernelId(row.bundle.fn_name_z)) return error.InvalidShape;
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < 256) return error.OccupancyFloorFailed;

    const root = pkg_e_graphs.g_fold_smem_w0_bf16.single;
    const p: pkg_e_graphs.MnParams = .{ .m_rows = v.dims.m, .n_cols = v.dims.n };
    const grid: [3]u32 = .{ common.ceilDiv(v.dims.n, 128), common.ceilDiv(v.dims.m, 64), 1 };
    const tg: [3]u32 = .{ 256, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x, comptime common.bufSlot(root, "x"));
    try enc.setTensorReadOnly(spec.w, comptime common.bufSlot(root, "w"));
    try enc.setTensorReadOnly(spec.xs, comptime common.bufSlot(root, "xs"));
    try enc.setTensorReadOnly(spec.ws, comptime common.bufSlot(root, "ws"));
    try enc.setTensor(spec.y, comptime common.bufSlot(root, "y"));
    try enc.setValue(pkg_e_graphs.MnParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(row.bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = row.smem },
    };
}

pub fn encodeW8A8FoldSmem(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: W8A8FoldSmemSpec) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(FoldSmemArg) = .init(.{
        .x = spec.x.facts(),
        .w = spec.w.facts(),
        .xs = spec.xs.facts(),
        .ws = spec.ws.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&FOLD_SMEM_CONTRACT, .metal, &facts, spec.meta);
    const row = &FOLD_SMEM_TABLE[v.dims.row_idx];
    const fc = try makeFoldSmemFnConstants(v.dims.k, spec.meta.fb);
    const src = row.bundle.msl_source orelse return error.UnsupportedOperation;
    const pso = try cache.getOrCompileStaticFc(dev, .msl, src, row.bundle.fn_name_z, row.bundle.math_mode, &fc);
    return encodeW8A8FoldSmemWithPso(enc, pso, spec);
}

// ═════════════════════════════════════════════════════════════════════════════
// 4. DenseFoldExt (`src/kernels/gemm.metal` MODE 2 extended + TNX_FINAL_DN, 45 graphs)
// ═════════════════════════════════════════════════════════════════════════════

pub const FoldExtTile = enum(u8) {
    t32x32_sg4,
    t32x64_sg4,
    t64x32_sg4,
    t64x64_sg4,
    t64x128_sg8,
    t128x64_sg8,
    t256x64_sg8,
};

pub const FoldExtGraphRow = struct {
    tile: FoldExtTile,
    wrow: bool,
    split_gt1: bool,
    det5_dn: bool,
    out_dt: op_contract.DType,
    bm: u32,
    bn: u32,
    nsg: u32,
    bundle: qs.KernelBundle,
};

pub const FOLD_EXT_TABLE = [_]FoldExtGraphRow{
    .{ .tile = .t32x32_sg4, .wrow = false, .split_gt1 = false, .det5_dn = false, .out_dt = .bfloat16, .bm = 32, .bn = 32, .nsg = 4, .bundle = makeBundle("dense_fext_32x32_w0_bf16") },
    .{ .tile = .t32x32_sg4, .wrow = false, .split_gt1 = false, .det5_dn = false, .out_dt = .float16, .bm = 32, .bn = 32, .nsg = 4, .bundle = makeBundle("dense_fext_32x32_w0_f16") },
    .{ .tile = .t32x32_sg4, .wrow = false, .split_gt1 = false, .det5_dn = false, .out_dt = .float32, .bm = 32, .bn = 32, .nsg = 4, .bundle = makeBundle("dense_fext_32x32_w0_f32") },
    .{ .tile = .t32x32_sg4, .wrow = false, .split_gt1 = true, .det5_dn = false, .out_dt = .float32, .bm = 32, .bn = 32, .nsg = 4, .bundle = makeBundle("dense_fext_32x32_w0_sp") },
    .{ .tile = .t32x32_sg4, .wrow = false, .split_gt1 = false, .det5_dn = true, .out_dt = .bfloat16, .bm = 32, .bn = 32, .nsg = 4, .bundle = makeBundle("dense_fext_32x32_det5_bf16") },
    .{ .tile = .t32x64_sg4, .wrow = false, .split_gt1 = false, .det5_dn = false, .out_dt = .bfloat16, .bm = 32, .bn = 64, .nsg = 4, .bundle = makeBundle("dense_fext_32x64_w0_bf16") },
    .{ .tile = .t32x64_sg4, .wrow = false, .split_gt1 = false, .det5_dn = false, .out_dt = .float16, .bm = 32, .bn = 64, .nsg = 4, .bundle = makeBundle("dense_fext_32x64_w0_f16") },
    .{ .tile = .t32x64_sg4, .wrow = false, .split_gt1 = false, .det5_dn = false, .out_dt = .float32, .bm = 32, .bn = 64, .nsg = 4, .bundle = makeBundle("dense_fext_32x64_w0_f32") },
    .{ .tile = .t32x64_sg4, .wrow = false, .split_gt1 = true, .det5_dn = false, .out_dt = .float32, .bm = 32, .bn = 64, .nsg = 4, .bundle = makeBundle("dense_fext_32x64_w0_sp") },
    .{ .tile = .t64x32_sg4, .wrow = false, .split_gt1 = false, .det5_dn = false, .out_dt = .bfloat16, .bm = 64, .bn = 32, .nsg = 4, .bundle = makeBundle("dense_fext_64x32_w0_bf16") },
    .{ .tile = .t64x32_sg4, .wrow = false, .split_gt1 = false, .det5_dn = false, .out_dt = .float16, .bm = 64, .bn = 32, .nsg = 4, .bundle = makeBundle("dense_fext_64x32_w0_f16") },
    .{ .tile = .t64x32_sg4, .wrow = false, .split_gt1 = false, .det5_dn = false, .out_dt = .float32, .bm = 64, .bn = 32, .nsg = 4, .bundle = makeBundle("dense_fext_64x32_w0_f32") },
    .{ .tile = .t64x32_sg4, .wrow = false, .split_gt1 = true, .det5_dn = false, .out_dt = .float32, .bm = 64, .bn = 32, .nsg = 4, .bundle = makeBundle("dense_fext_64x32_w0_sp") },
    .{ .tile = .t64x32_sg4, .wrow = false, .split_gt1 = false, .det5_dn = true, .out_dt = .bfloat16, .bm = 64, .bn = 32, .nsg = 4, .bundle = makeBundle("dense_fext_64x32_det5_bf16") },
    .{ .tile = .t64x64_sg4, .wrow = false, .split_gt1 = false, .det5_dn = false, .out_dt = .bfloat16, .bm = 64, .bn = 64, .nsg = 4, .bundle = makeBundle("dense_fext_64x64_w0_bf16") },
    .{ .tile = .t64x64_sg4, .wrow = false, .split_gt1 = false, .det5_dn = false, .out_dt = .float16, .bm = 64, .bn = 64, .nsg = 4, .bundle = makeBundle("dense_fext_64x64_w0_f16") },
    .{ .tile = .t64x64_sg4, .wrow = false, .split_gt1 = false, .det5_dn = false, .out_dt = .float32, .bm = 64, .bn = 64, .nsg = 4, .bundle = makeBundle("dense_fext_64x64_w0_f32") },
    .{ .tile = .t64x64_sg4, .wrow = false, .split_gt1 = true, .det5_dn = false, .out_dt = .float32, .bm = 64, .bn = 64, .nsg = 4, .bundle = makeBundle("dense_fext_64x64_w0_sp") },
    .{ .tile = .t64x64_sg4, .wrow = false, .split_gt1 = false, .det5_dn = true, .out_dt = .bfloat16, .bm = 64, .bn = 64, .nsg = 4, .bundle = makeBundle("dense_fext_64x64_det5_bf16") },
    .{ .tile = .t64x128_sg8, .wrow = false, .split_gt1 = false, .det5_dn = false, .out_dt = .bfloat16, .bm = 64, .bn = 128, .nsg = 8, .bundle = makeBundle("dense_fext_64x128_w0_bf16") },
    .{ .tile = .t64x128_sg8, .wrow = false, .split_gt1 = false, .det5_dn = false, .out_dt = .float16, .bm = 64, .bn = 128, .nsg = 8, .bundle = makeBundle("dense_fext_64x128_w0_f16") },
    .{ .tile = .t64x128_sg8, .wrow = false, .split_gt1 = false, .det5_dn = false, .out_dt = .float32, .bm = 64, .bn = 128, .nsg = 8, .bundle = makeBundle("dense_fext_64x128_w0_f32") },
    .{ .tile = .t128x64_sg8, .wrow = false, .split_gt1 = false, .det5_dn = false, .out_dt = .bfloat16, .bm = 128, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_fext_128x64_w0_bf16") },
    .{ .tile = .t128x64_sg8, .wrow = false, .split_gt1 = false, .det5_dn = false, .out_dt = .float16, .bm = 128, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_fext_128x64_w0_f16") },
    .{ .tile = .t128x64_sg8, .wrow = false, .split_gt1 = false, .det5_dn = false, .out_dt = .float32, .bm = 128, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_fext_128x64_w0_f32") },
    .{ .tile = .t256x64_sg8, .wrow = false, .split_gt1 = false, .det5_dn = false, .out_dt = .bfloat16, .bm = 256, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_fext_256x64_w0_bf16") },
    .{ .tile = .t256x64_sg8, .wrow = false, .split_gt1 = false, .det5_dn = false, .out_dt = .float16, .bm = 256, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_fext_256x64_w0_f16") },
    .{ .tile = .t256x64_sg8, .wrow = false, .split_gt1 = false, .det5_dn = false, .out_dt = .float32, .bm = 256, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_fext_256x64_w0_f32") },
    .{ .tile = .t64x128_sg8, .wrow = true, .split_gt1 = false, .det5_dn = false, .out_dt = .bfloat16, .bm = 64, .bn = 128, .nsg = 8, .bundle = makeBundle("dense_fext_64x128_w1_bf16") },
    .{ .tile = .t64x128_sg8, .wrow = true, .split_gt1 = false, .det5_dn = false, .out_dt = .float16, .bm = 64, .bn = 128, .nsg = 8, .bundle = makeBundle("dense_fext_64x128_w1_f16") },
    .{ .tile = .t64x128_sg8, .wrow = true, .split_gt1 = false, .det5_dn = false, .out_dt = .float32, .bm = 64, .bn = 128, .nsg = 8, .bundle = makeBundle("dense_fext_64x128_w1_f32") },
    .{ .tile = .t128x64_sg8, .wrow = true, .split_gt1 = false, .det5_dn = false, .out_dt = .bfloat16, .bm = 128, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_fext_128x64_w1_bf16") },
    .{ .tile = .t128x64_sg8, .wrow = true, .split_gt1 = false, .det5_dn = false, .out_dt = .float16, .bm = 128, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_fext_128x64_w1_f16") },
    .{ .tile = .t128x64_sg8, .wrow = true, .split_gt1 = false, .det5_dn = false, .out_dt = .float32, .bm = 128, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_fext_128x64_w1_f32") },
    .{ .tile = .t256x64_sg8, .wrow = true, .split_gt1 = false, .det5_dn = false, .out_dt = .bfloat16, .bm = 256, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_fext_256x64_w1_bf16") },
    .{ .tile = .t256x64_sg8, .wrow = true, .split_gt1 = false, .det5_dn = false, .out_dt = .float16, .bm = 256, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_fext_256x64_w1_f16") },
    .{ .tile = .t256x64_sg8, .wrow = true, .split_gt1 = false, .det5_dn = false, .out_dt = .float32, .bm = 256, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_fext_256x64_w1_f32") },
    .{ .tile = .t64x128_sg8, .wrow = false, .split_gt1 = true, .det5_dn = false, .out_dt = .float32, .bm = 64, .bn = 128, .nsg = 8, .bundle = makeBundle("dense_fext_64x128_w0_sp") },
    .{ .tile = .t128x64_sg8, .wrow = false, .split_gt1 = true, .det5_dn = false, .out_dt = .float32, .bm = 128, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_fext_128x64_w0_sp") },
    .{ .tile = .t256x64_sg8, .wrow = false, .split_gt1 = true, .det5_dn = false, .out_dt = .float32, .bm = 256, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_fext_256x64_w0_sp") },
    .{ .tile = .t64x128_sg8, .wrow = true, .split_gt1 = true, .det5_dn = false, .out_dt = .float32, .bm = 64, .bn = 128, .nsg = 8, .bundle = makeBundle("dense_fext_64x128_w1_sp") },
    .{ .tile = .t128x64_sg8, .wrow = true, .split_gt1 = true, .det5_dn = false, .out_dt = .float32, .bm = 128, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_fext_128x64_w1_sp") },
    .{ .tile = .t256x64_sg8, .wrow = true, .split_gt1 = true, .det5_dn = false, .out_dt = .float32, .bm = 256, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_fext_256x64_w1_sp") },
    .{ .tile = .t64x128_sg8, .wrow = false, .split_gt1 = false, .det5_dn = true, .out_dt = .bfloat16, .bm = 64, .bn = 128, .nsg = 8, .bundle = makeBundle("dense_fext_64x128_det5_bf16") },
    .{ .tile = .t128x64_sg8, .wrow = false, .split_gt1 = false, .det5_dn = true, .out_dt = .bfloat16, .bm = 128, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_fext_128x64_det5_bf16") },
};

const FOLD_EXT_KERNELS = blk: {
    var ks: [FOLD_EXT_TABLE.len][:0]const u8 = undefined;
    for (FOLD_EXT_TABLE, 0..) |row, i| ks[i] = row.bundle.fn_name_z;
    break :blk ks;
};

pub const FoldExtMeta = struct {
    tile: FoldExtTile = .t64x128_sg8,
    fb: u32 = 256,
    wrow: bool = false,
    swz: u32 = 3,
    order2d: bool = false,
    no_dead_tg: bool = false,
    mode2_pipe: bool = false,
    split: u32 = 1,
};

pub const Det5DnArgs = struct {
    dn_acc: qs.Tensor,
    dn_keys: qs.Tensor,
    dn_vals: qs.Tensor,
    dn_bloom: qs.Tensor,
    dn_stat: qs.Tensor,
    dn_gate: qs.Tensor,
};

pub const DenseFoldExtSpec = struct {
    x: qs.Tensor,
    w: qs.Tensor,
    xs: qs.Tensor,
    ws: qs.Tensor,
    y: qs.Tensor,
    det5: ?Det5DnArgs = null,
    meta: FoldExtMeta = .{},
};

pub const FoldExtArg = enum(u8) { x, w, xs, ws, y, dn_acc, dn_keys, dn_vals, dn_bloom, dn_stat, dn_gate };
pub const FoldExtDims = struct { m: u32, n: u32, k: u32, has_det5: bool, split_gt1: bool, row_idx: usize };

fn validateFoldExt(facts: *const op_contract.Facts(FoldExtArg), meta: FoldExtMeta) op_contract.Error!op_contract.Need(FoldExtArg, FoldExtDims) {
    if (!isValidFb(meta.fb) or meta.swz > 4 or meta.split < 1 or meta.split > 16) return error.InvalidShape;
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const wf = facts.get(.w) orelse return error.InvalidShape;
    const xsf = facts.get(.xs) orelse return error.InvalidShape;
    const wsf = facts.get(.ws) orelse return error.InvalidShape;
    const yf = facts.get(.y) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n = try op_contract.checkedPosDimU32(wf.shape[0]);
    if (wf.shape[1] != xf.shape[1]) return error.InvalidShape;
    if (k < 64 or (k % 64) != 0 or k > 65536) return error.InvalidShape;
    if ((k % meta.split) != 0 or ((k / meta.split) % meta.fb) != 0) return error.InvalidShape;

    const split_gt1 = meta.split > 1;
    const ym = try op_contract.checkedMulU64(m, meta.split);
    if (ym > std.math.maxInt(i32)) return error.InvalidShape;
    if (yf.shape[0] != @as(i32, @intCast(ym)) or yf.shape[1] != wf.shape[0]) return error.InvalidShape;

    const nb = k / meta.fb;
    if (xsf.shape[0] != @as(i32, @intCast(nb)) or xsf.shape[1] != xf.shape[0]) return error.InvalidShape;
    const ws_elems: u64 = if (meta.wrow) blk_w: {
        if (wsf.ndim != 1 or wsf.shape[0] != wf.shape[0]) return error.InvalidShape;
        break :blk_w n;
    } else blk_w: {
        if (wsf.ndim != 2 or wsf.shape[0] != @as(i32, @intCast(nb)) or wsf.shape[1] != wf.shape[0]) return error.InvalidShape;
        break :blk_w try op_contract.checkedMulU64(nb, n);
    };

    const has_det5 = facts.get(.dn_acc) != null;
    if (has_det5) {
        // Exact v1 final_dn refusal (`src/v1_refusal.zig` / `src/root.zig`): mode=2, split=1, !wrow, fb=256, bf16, K=512, N=2048, M<=1048576.
        if (meta.wrow or split_gt1 or meta.fb != 256 or yf.dtype != .bfloat16 or k != 512 or n != 2048 or m > 1_048_576) return error.InvalidShape;
        const dn_elems = try op_contract.checkedMulU64(m, n);
        if (dn_elems > std.math.maxInt(u32)) return error.InvalidShape;
        const accf = facts.get(.dn_acc) orelse return error.InvalidShape;
        const keysf = facts.get(.dn_keys) orelse return error.InvalidShape;
        const valsf = facts.get(.dn_vals) orelse return error.InvalidShape;
        const blmf = facts.get(.dn_bloom) orelse return error.InvalidShape;
        const stf = facts.get(.dn_stat) orelse return error.InvalidShape;
        const gtf = facts.get(.dn_gate) orelse return error.InvalidShape;
        if (accf.shape[0] != xf.shape[0] or accf.shape[1] != wf.shape[0]) return error.InvalidShape;
        if (keysf.shape[0] != 524288 or valsf.shape[0] != 524288 or blmf.shape[0] != 4096 or stf.shape[0] != 1 or gtf.shape[0] != xf.shape[0]) {
            return error.InvalidShape;
        }
        if (!op_contract.isByteOffsetAligned(accf, 4) or !op_contract.isByteOffsetAligned(keysf, 4) or
            !op_contract.isByteOffsetAligned(valsf, 4) or !op_contract.isByteOffsetAligned(blmf, 4) or
            !op_contract.isByteOffsetAligned(stf, 4) or !op_contract.isByteOffsetAligned(gtf, 2))
        {
            return error.InvalidShape;
        }
    } else {
        if (facts.get(.dn_keys) != null or facts.get(.dn_vals) != null or facts.get(.dn_bloom) != null or
            facts.get(.dn_stat) != null or facts.get(.dn_gate) != null)
        {
            return error.InvalidShape;
        }
    }

    if (!op_contract.isByteOffsetAligned(xsf, 4) or !op_contract.isByteOffsetAligned(wsf, 4) or !op_contract.isByteOffsetAligned(yf, yf.dtype.byteSize())) {
        return error.InvalidShape;
    }

    var row_idx: ?usize = null;
    for (FOLD_EXT_TABLE, 0..) |row, i| {
        if (row.tile == meta.tile and row.wrow == meta.wrow and row.split_gt1 == split_gt1 and row.det5_dn == has_det5 and row.out_dt == yf.dtype) {
            row_idx = i;
            break;
        }
    }
    const ridx = row_idx orelse return error.InvalidDType;
    return .{
        .dims = .{ .m = m, .n = n, .k = k, .has_det5 = has_det5, .split_gt1 = split_gt1, .row_idx = ridx },
        .elems = .init(.{
            .x = try op_contract.checkedMulU64(m, k),
            .w = try op_contract.checkedMulU64(n, k),
            .xs = try op_contract.checkedMulU64(nb, m),
            .ws = ws_elems,
            .y = try op_contract.checkedMulU64(ym, n),
            .dn_acc = if (has_det5) try op_contract.checkedMulU64(m, n) else 0,
            .dn_keys = if (has_det5) 524288 else 0,
            .dn_vals = if (has_det5) 524288 else 0,
            .dn_bloom = if (has_det5) 4096 else 0,
            .dn_stat = if (has_det5) 1 else 0,
            .dn_gate = if (has_det5) m else 0,
        }),
    };
}

pub const FOLD_EXT_CONTRACT: op_contract.OpContract(FoldExtArg, common.Route, FoldExtMeta, FoldExtDims) = .{
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xs = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ws = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = FLOAT_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .dn_acc = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .dn_keys = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .dn_vals = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .dn_bloom = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .dn_stat = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .dn_gate = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &FOLD_EXT_KERNELS,
    }),
    .dims = validateFoldExt,
};

pub fn makeFoldExtFnConstants(k_dim: u32, meta: FoldExtMeta) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putInt32(FC_K, @intCast(k_dim));
    try fc.putInt32(FC_FB, @intCast(meta.fb));
    try fc.putInt32(FC_SWZ, @intCast(meta.swz));
    try fc.putBool(FC_ORDER2D, meta.order2d);
    try fc.putInt32(FC_SPLIT, @intCast(meta.split));
    try fc.putBool(FC_NO_DEAD_TG, meta.no_dead_tg);
    try fc.putBool(FC_MODE2_PIPE, meta.mode2_pipe);
    return fc;
}

pub fn encodeDenseFoldExtWithPso(enc: *qs.Encoder, pso: qs.Pipeline, spec: DenseFoldExtSpec) common.DispatchError!common.DispatchResult {
    const facts: op_contract.Facts(FoldExtArg) = .init(.{
        .x = spec.x.facts(),
        .w = spec.w.facts(),
        .xs = spec.xs.facts(),
        .ws = spec.ws.facts(),
        .y = spec.y.facts(),
        .dn_acc = if (spec.det5) |d| d.dn_acc.facts() else null,
        .dn_keys = if (spec.det5) |d| d.dn_keys.facts() else null,
        .dn_vals = if (spec.det5) |d| d.dn_vals.facts() else null,
        .dn_bloom = if (spec.det5) |d| d.dn_bloom.facts() else null,
        .dn_stat = if (spec.det5) |d| d.dn_stat.facts() else null,
        .dn_gate = if (spec.det5) |d| d.dn_gate.facts() else null,
    });
    const v = try op_contract.validate(&FOLD_EXT_CONTRACT, .metal, &facts, spec.meta);
    const row = &FOLD_EXT_TABLE[v.dims.row_idx];
    if (pso.kernel_id != op_contract.kernelId(row.bundle.fn_name_z)) return error.InvalidShape;
    const tg_threads = row.nsg * SIMD_WIDTH;
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < tg_threads) return error.OccupancyFloorFailed;

    const p: pkg_e_graphs.MnkParams = .{ .m_rows = v.dims.m, .n_cols = v.dims.n, .k_dim = v.dims.k };
    const tgs = gemmSliceThreadgroups(row.bm, row.bn, spec.meta.swz, spec.meta.order2d, spec.meta.no_dead_tg, v.dims.m, v.dims.n) * spec.meta.split;
    const grid: [3]u32 = .{ tgs, 1, 1 };
    const tg: [3]u32 = .{ tg_threads, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    if (v.dims.has_det5) {
        const root = pkg_e_graphs.g_fext_64x128_det5_bf16.single;
        const d5 = spec.det5.?;
        try enc.setTensorReadOnly(spec.x, comptime common.bufSlot(root, "x"));
        try enc.setTensorReadOnly(spec.w, comptime common.bufSlot(root, "w"));
        try enc.setTensorReadOnly(spec.xs, comptime common.bufSlot(root, "xs"));
        try enc.setTensorReadOnly(spec.ws, comptime common.bufSlot(root, "ws"));
        try enc.setTensorReadOnly(d5.dn_acc, comptime common.bufSlot(root, "dn_acc"));
        try enc.setTensorReadOnly(d5.dn_keys, comptime common.bufSlot(root, "dn_keys"));
        try enc.setTensorReadOnly(d5.dn_vals, comptime common.bufSlot(root, "dn_vals"));
        try enc.setTensorReadOnly(d5.dn_bloom, comptime common.bufSlot(root, "dn_bloom"));
        try enc.setTensorReadOnly(d5.dn_stat, comptime common.bufSlot(root, "dn_stat"));
        try enc.setTensorReadOnly(d5.dn_gate, comptime common.bufSlot(root, "dn_gate"));
        try enc.setTensor(spec.y, comptime common.bufSlot(root, "y"));
        try enc.setValue(pkg_e_graphs.MnkParams, &p, comptime common.paramsSlot(root));
    } else if (v.dims.split_gt1) {
        const root = pkg_e_graphs.g_fext_64x128_w0_sp.single;
        try enc.setTensorReadOnly(spec.x, comptime common.bufSlot(root, "x"));
        try enc.setTensorReadOnly(spec.w, comptime common.bufSlot(root, "w"));
        try enc.setTensorReadOnly(spec.xs, comptime common.bufSlot(root, "xs"));
        try enc.setTensorReadOnly(spec.ws, comptime common.bufSlot(root, "ws"));
        try enc.setTensor(spec.y, comptime common.bufSlot(root, "part"));
        try enc.setValue(pkg_e_graphs.MnkParams, &p, comptime common.paramsSlot(root));
    } else {
        const root = pkg_e_graphs.g_fext_64x128_w0_bf16.single;
        try enc.setTensorReadOnly(spec.x, comptime common.bufSlot(root, "x"));
        try enc.setTensorReadOnly(spec.w, comptime common.bufSlot(root, "w"));
        try enc.setTensorReadOnly(spec.xs, comptime common.bufSlot(root, "xs"));
        try enc.setTensorReadOnly(spec.ws, comptime common.bufSlot(root, "ws"));
        try enc.setTensor(spec.y, comptime common.bufSlot(root, "y"));
        try enc.setValue(pkg_e_graphs.MnkParams, &p, comptime common.paramsSlot(root));
    }
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(row.bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = 0 },
    };
}

pub fn encodeDenseFoldExt(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: DenseFoldExtSpec) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(FoldExtArg) = .init(.{
        .x = spec.x.facts(),
        .w = spec.w.facts(),
        .xs = spec.xs.facts(),
        .ws = spec.ws.facts(),
        .y = spec.y.facts(),
        .dn_acc = if (spec.det5) |d| d.dn_acc.facts() else null,
        .dn_keys = if (spec.det5) |d| d.dn_keys.facts() else null,
        .dn_vals = if (spec.det5) |d| d.dn_vals.facts() else null,
        .dn_bloom = if (spec.det5) |d| d.dn_bloom.facts() else null,
        .dn_stat = if (spec.det5) |d| d.dn_stat.facts() else null,
        .dn_gate = if (spec.det5) |d| d.dn_gate.facts() else null,
    });
    const v = try op_contract.validate(&FOLD_EXT_CONTRACT, .metal, &facts, spec.meta);
    const row = &FOLD_EXT_TABLE[v.dims.row_idx];
    const fc = try makeFoldExtFnConstants(v.dims.k, spec.meta);
    const src = row.bundle.msl_source orelse return error.UnsupportedOperation;
    const pso = try cache.getOrCompileStaticFc(dev, .msl, src, row.bundle.fn_name_z, row.bundle.math_mode, &fc);
    return encodeDenseFoldExtWithPso(enc, pso, spec);
}

// ═════════════════════════════════════════════════════════════════════════════
// 5. DenseNarrowExt (`hint8_nax_narrow` 1/3 + `hint8_decode_narrow` 1, 84 graphs)
// ═════════════════════════════════════════════════════════════════════════════

pub const NarrowExtGraphRow = struct {
    bm: u32,
    bn: u32,
    nsg: u32, // 0 = FC-parameterized (BM == 16)
    multi3: bool,
    out_dt: op_contract.DType,
    bundle: qs.KernelBundle,
};

fn makeNarrowExtRows() [84]NarrowExtGraphRow {
    const TInfo = struct { bm: u32, bn: u32, nsg: u32, multi3: bool, tag: []const u8 };
    const tiles = [_]TInfo{
        .{ .bm = 16, .bn = 32, .nsg = 0, .multi3 = false, .tag = "16x32" },
        .{ .bm = 16, .bn = 64, .nsg = 0, .multi3 = false, .tag = "16x64" },
        .{ .bm = 16, .bn = 128, .nsg = 0, .multi3 = false, .tag = "16x128" },
        .{ .bm = 16, .bn = 32, .nsg = 0, .multi3 = true, .tag = "16x32_m3" },
        .{ .bm = 16, .bn = 64, .nsg = 0, .multi3 = true, .tag = "16x64_m3" },
        .{ .bm = 16, .bn = 128, .nsg = 0, .multi3 = true, .tag = "16x128_m3" },
        .{ .bm = 32, .bn = 32, .nsg = 2, .multi3 = false, .tag = "32x32_sg2" },
        .{ .bm = 32, .bn = 32, .nsg = 4, .multi3 = false, .tag = "32x32_sg4" },
        .{ .bm = 32, .bn = 64, .nsg = 2, .multi3 = false, .tag = "32x64_sg2" },
        .{ .bm = 32, .bn = 64, .nsg = 4, .multi3 = false, .tag = "32x64_sg4" },
        .{ .bm = 32, .bn = 128, .nsg = 2, .multi3 = false, .tag = "32x128_sg2" },
        .{ .bm = 32, .bn = 128, .nsg = 4, .multi3 = false, .tag = "32x128_sg4" },
        .{ .bm = 32, .bn = 32, .nsg = 2, .multi3 = true, .tag = "32x32_sg2_m3" },
        .{ .bm = 32, .bn = 32, .nsg = 4, .multi3 = true, .tag = "32x32_sg4_m3" },
        .{ .bm = 32, .bn = 64, .nsg = 2, .multi3 = true, .tag = "32x64_sg2_m3" },
        .{ .bm = 32, .bn = 64, .nsg = 4, .multi3 = true, .tag = "32x64_sg4_m3" },
        .{ .bm = 32, .bn = 128, .nsg = 2, .multi3 = true, .tag = "32x128_sg2_m3" },
        .{ .bm = 32, .bn = 128, .nsg = 4, .multi3 = true, .tag = "32x128_sg4_m3" },
        .{ .bm = 64, .bn = 32, .nsg = 2, .multi3 = false, .tag = "64x32_sg2" },
        .{ .bm = 64, .bn = 32, .nsg = 4, .multi3 = false, .tag = "64x32_sg4" },
        .{ .bm = 64, .bn = 64, .nsg = 2, .multi3 = false, .tag = "64x64_sg2" },
        .{ .bm = 64, .bn = 64, .nsg = 4, .multi3 = false, .tag = "64x64_sg4" },
        .{ .bm = 64, .bn = 128, .nsg = 4, .multi3 = false, .tag = "64x128_sg4" },
        .{ .bm = 64, .bn = 32, .nsg = 2, .multi3 = true, .tag = "64x32_sg2_m3" },
        .{ .bm = 64, .bn = 32, .nsg = 4, .multi3 = true, .tag = "64x32_sg4_m3" },
        .{ .bm = 64, .bn = 64, .nsg = 2, .multi3 = true, .tag = "64x64_sg2_m3" },
        .{ .bm = 64, .bn = 64, .nsg = 4, .multi3 = true, .tag = "64x64_sg4_m3" },
        .{ .bm = 64, .bn = 128, .nsg = 4, .multi3 = true, .tag = "64x128_sg4_m3" },
    };
    const OInfo = struct { tag: []const u8, dt: op_contract.DType };
    const outs = [_]OInfo{
        .{ .tag = "bf16", .dt = .bfloat16 },
        .{ .tag = "f16", .dt = .float16 },
        .{ .tag = "f32", .dt = .float32 },
    };
    var rows: [84]NarrowExtGraphRow = undefined;
    var i: usize = 0;
    inline for (tiles) |t| {
        inline for (outs) |o| {
            rows[i] = .{
                .bm = t.bm,
                .bn = t.bn,
                .nsg = t.nsg,
                .multi3 = t.multi3,
                .out_dt = o.dt,
                .bundle = makeBundle("dense_narrow_ext_" ++ t.tag ++ "_" ++ o.tag),
            };
            i += 1;
        }
    }
    return rows;
}

pub const NARROW_EXT_TABLE = makeNarrowExtRows();

const NARROW_EXT_KERNEL_NAMES: [84][:0]const u8 = blk: {
    var names: [84][:0]const u8 = undefined;
    for (NARROW_EXT_TABLE, 0..) |r, i| names[i] = r.bundle.fn_name_z;
    break :blk names;
};

pub const NarrowExtMeta = struct {
    bm: u32 = 16,
    bn: u32 = 64,
    nsg: u32 = 4,
    is_block: bool = true,
    ws_blk_major: bool = false,
    xs_blk_major: bool = false,
    n0_split: u32 = 0,
    n01_split: u32 = 0,
};

pub const NarrowExtSpec = struct {
    xq: qs.Tensor,
    xs: qs.Tensor,
    xq1: ?qs.Tensor = null,
    xs1: ?qs.Tensor = null,
    xq2: ?qs.Tensor = null,
    xs2: ?qs.Tensor = null,
    wq: qs.Tensor,
    ws: qs.Tensor,
    y: qs.Tensor,
    meta: NarrowExtMeta = .{},
};

pub const NarrowExtArg = enum(u8) { xq, xs, xq1, xs1, xq2, xs2, wq, ws, y };
pub const NarrowExtDims = struct {
    m: u32,
    n: u32,
    k: u32,
    bm: u32,
    bn: u32,
    nsg: u32,
    multi3: bool,
    row_idx: usize,
};

fn validateNarrowExt(facts: *const op_contract.Facts(NarrowExtArg), meta: NarrowExtMeta) op_contract.Error!op_contract.Need(NarrowExtArg, NarrowExtDims) {
    if (meta.bm != 16 and meta.bm != 32 and meta.bm != 64) return error.InvalidShape;
    if (meta.bn != 32 and meta.bn != 64 and meta.bn != 128) return error.InvalidShape;
    if (meta.bm == 16) {
        if (meta.nsg != 1 and meta.nsg != 2 and meta.nsg != 4) return error.InvalidShape;
        if (meta.bn == 128 and meta.nsg > 2) return error.InvalidShape; // v1 static_assert: no 16x128 sg4!
    } else {
        if (meta.nsg != 2 and meta.nsg != 4) return error.InvalidShape;
    }
    // Match v1 (`src/w8a8/hint8_gemv.zig:821`): accept nsg=2 at 64x128 and promote to 4.
    const eff_nsg: u32 = if (meta.bm == 64 and meta.bn == 128) 4 else meta.nsg;

    const xqf = facts.get(.xq) orelse return error.InvalidShape;
    const xsf = facts.get(.xs) orelse return error.InvalidShape;
    const wqf = facts.get(.wq) orelse return error.InvalidShape;
    const wsf = facts.get(.ws) orelse return error.InvalidShape;
    const yf = facts.get(.y) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xqf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xqf.shape[1]);
    const n = try op_contract.checkedPosDimU32(wqf.shape[0]);
    if (m > 64 or wqf.shape[1] != xqf.shape[1]) return error.InvalidShape;
    if (k < 256 or (k % 256) != 0 or k > 65536) return error.InvalidShape;
    if (meta.bm == 16) {
        if (n < meta.bn or (n % meta.bn) != 0) return error.InvalidShape;
    } else {
        if (n < meta.bn or ((n % meta.bn) != 0 and (meta.bn != 128 or (n % 64) != 0))) return error.InvalidShape;
    }
    if (yf.shape[0] != xqf.shape[0] or yf.shape[1] != wqf.shape[0]) return error.InvalidShape;

    const nb = k / 256;
    const xs_elems: u64 = if (!meta.is_block) blk_xs: {
        if (xsf.ndim != 1 or xsf.shape[0] != xqf.shape[0]) return error.InvalidShape;
        break :blk_xs m;
    } else if (meta.xs_blk_major) blk_xs: {
        if (xsf.ndim != 2 or xsf.shape[0] != @as(i32, @intCast(nb)) or xsf.shape[1] != xqf.shape[0]) return error.InvalidShape;
        break :blk_xs try op_contract.checkedMulU64(nb, m);
    } else blk_xs: {
        if (xsf.ndim != 2 or xsf.shape[0] != xqf.shape[0] or xsf.shape[1] != @as(i32, @intCast(nb))) return error.InvalidShape;
        break :blk_xs try op_contract.checkedMulU64(m, nb);
    };
    const ws_elems: u64 = if (!meta.is_block) blk_ws: {
        if (wsf.ndim != 1 or wsf.shape[0] != wqf.shape[0]) return error.InvalidShape;
        break :blk_ws n;
    } else if (meta.ws_blk_major) blk_ws: {
        if (wsf.ndim != 2 or wsf.shape[0] != @as(i32, @intCast(nb)) or wsf.shape[1] != wqf.shape[0]) return error.InvalidShape;
        break :blk_ws try op_contract.checkedMulU64(nb, n);
    } else blk_ws: {
        if (wsf.ndim != 2 or wsf.shape[0] != wqf.shape[0] or wsf.shape[1] != @as(i32, @intCast(nb))) return error.InvalidShape;
        break :blk_ws try op_contract.checkedMulU64(n, nb);
    };

    const multi3 = facts.get(.xq1) != null;
    if (multi3) {
        if (meta.n0_split == 0 or meta.n01_split <= meta.n0_split or meta.n01_split >= n) return error.InvalidShape;
        if ((meta.n0_split % meta.bn) != 0 or (meta.n01_split % meta.bn) != 0) return error.InvalidShape;
        const xq1f = facts.get(.xq1) orelse return error.InvalidShape;
        const xs1f = facts.get(.xs1) orelse return error.InvalidShape;
        const xq2f = facts.get(.xq2) orelse return error.InvalidShape;
        const xs2f = facts.get(.xs2) orelse return error.InvalidShape;
        if (xq1f.shape[0] != xqf.shape[0] or xq1f.shape[1] != xqf.shape[1] or
            xq2f.shape[0] != xqf.shape[0] or xq2f.shape[1] != xqf.shape[1]) return error.InvalidShape;
        if (xs1f.ndim != xsf.ndim or xs1f.shape[0] != xsf.shape[0] or xs1f.shape[1] != xsf.shape[1] or
            xs2f.ndim != xsf.ndim or xs2f.shape[0] != xsf.shape[0] or xs2f.shape[1] != xsf.shape[1]) return error.InvalidShape;
        if (meta.bm == 16 and (!op_contract.isByteOffsetAligned(xq1f, 4) or !op_contract.isByteOffsetAligned(xq2f, 4))) return error.InvalidShape;
        if (!op_contract.isByteOffsetAligned(xs1f, 4) or !op_contract.isByteOffsetAligned(xs2f, 4)) return error.InvalidShape;
    } else {
        if (facts.get(.xs1) != null or facts.get(.xq2) != null or facts.get(.xs2) != null) return error.InvalidShape;
    }

    // Alignment: BM==16 loads xq as uint (4B); scales f32 (4B); y scalar/dT.store (dtype).
    if (meta.bm == 16 and !op_contract.isByteOffsetAligned(xqf, 4)) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(xsf, 4) or !op_contract.isByteOffsetAligned(wsf, 4) or !op_contract.isByteOffsetAligned(yf, yf.dtype.byteSize())) {
        return error.InvalidShape;
    }

    var row_idx: ?usize = null;
    for (NARROW_EXT_TABLE, 0..) |row, i| {
        const nsg_ok = (row.nsg == 0) or (row.nsg == eff_nsg);
        if (row.bm == meta.bm and row.bn == meta.bn and nsg_ok and row.multi3 == multi3 and row.out_dt == yf.dtype) {
            row_idx = i;
            break;
        }
    }
    const ridx = row_idx orelse return error.InvalidDType;
    const xq_elems = try op_contract.checkedMulU64(m, k);
    return .{
        .dims = .{ .m = m, .n = n, .k = k, .bm = meta.bm, .bn = meta.bn, .nsg = eff_nsg, .multi3 = multi3, .row_idx = ridx },
        .elems = .init(.{
            .xq = xq_elems,
            .xs = xs_elems,
            .xq1 = if (multi3) xq_elems else 0,
            .xs1 = if (multi3) xs_elems else 0,
            .xq2 = if (multi3) xq_elems else 0,
            .xs2 = if (multi3) xs_elems else 0,
            .wq = try op_contract.checkedMulU64(n, k),
            .ws = ws_elems,
            .y = try op_contract.checkedMulU64(m, n),
        }),
    };
}

pub const NARROW_EXT_CONTRACT: op_contract.OpContract(NarrowExtArg, common.Route, NarrowExtMeta, NarrowExtDims) = .{
    .args = .init(.{
        .xq = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xs = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xq1 = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xs1 = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xq2 = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xs2 = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .wq = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ws = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = FLOAT_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &NARROW_EXT_KERNEL_NAMES }),
    .dims = validateNarrowExt,
};

pub fn makeNarrowExtFnConstants(dynamic_nsg: bool, meta: NarrowExtMeta) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    if (dynamic_nsg) {
        try fc.putInt32(FC_NSG, @intCast(meta.nsg));
    }
    try fc.putBool(FC_WS_BLK, meta.ws_blk_major);
    try fc.putBool(FC_XS_BLK, meta.xs_blk_major);
    try fc.putBool(FC_IS_BLOCK, meta.is_block);
    return fc;
}

pub fn encodeDenseNarrowExtWithPso(enc: *qs.Encoder, pso: qs.Pipeline, spec: NarrowExtSpec) common.DispatchError!common.DispatchResult {
    const facts: op_contract.Facts(NarrowExtArg) = .init(.{
        .xq = spec.xq.facts(),
        .xs = spec.xs.facts(),
        .xq1 = if (spec.xq1) |t| t.facts() else null,
        .xs1 = if (spec.xs1) |t| t.facts() else null,
        .xq2 = if (spec.xq2) |t| t.facts() else null,
        .xs2 = if (spec.xs2) |t| t.facts() else null,
        .wq = spec.wq.facts(),
        .ws = spec.ws.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&NARROW_EXT_CONTRACT, .metal, &facts, spec.meta);
    const row = &NARROW_EXT_TABLE[v.dims.row_idx];
    if (pso.kernel_id != op_contract.kernelId(row.bundle.fn_name_z)) return error.InvalidShape;
    const tg_threads = v.dims.nsg * SIMD_WIDTH;
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < tg_threads) return error.OccupancyFloorFailed;

    const tm = common.ceilDiv(v.dims.m, v.dims.bm);
    const tn = common.ceilDiv(v.dims.n, v.dims.bn);
    const grid: [3]u32 = .{ tm * tn, 1, 1 };
    const tg: [3]u32 = .{ tg_threads, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    if (v.dims.multi3) {
        const root = pkg_e_graphs.NARROW_EXT_GRAPHS[9].graph.single;
        const p: pkg_e_graphs.MnkM3Params = .{
            .m_rows = v.dims.m,
            .n_cols = v.dims.n,
            .k_dim = v.dims.k,
            .n0_split = spec.meta.n0_split,
            .n01_split = spec.meta.n01_split,
        };
        try enc.setTensorReadOnly(spec.xq, comptime common.bufSlot(root, "xq0"));
        try enc.setTensorReadOnly(spec.xs, comptime common.bufSlot(root, "xs0"));
        try enc.setTensorReadOnly(spec.xq1.?, comptime common.bufSlot(root, "xq1"));
        try enc.setTensorReadOnly(spec.xs1.?, comptime common.bufSlot(root, "xs1"));
        try enc.setTensorReadOnly(spec.xq2.?, comptime common.bufSlot(root, "xq2"));
        try enc.setTensorReadOnly(spec.xs2.?, comptime common.bufSlot(root, "xs2"));
        try enc.setTensorReadOnly(spec.wq, comptime common.bufSlot(root, "wq"));
        try enc.setTensorReadOnly(spec.ws, comptime common.bufSlot(root, "ws"));
        try enc.setTensor(spec.y, comptime common.bufSlot(root, "y"));
        try enc.setValue(pkg_e_graphs.MnkM3Params, &p, comptime common.paramsSlot(root));
    } else {
        const root = pkg_e_graphs.NARROW_EXT_GRAPHS[0].graph.single;
        const p: pkg_e_graphs.MnkParams = .{ .m_rows = v.dims.m, .n_cols = v.dims.n, .k_dim = v.dims.k };
        try enc.setTensorReadOnly(spec.xq, comptime common.bufSlot(root, "xq"));
        try enc.setTensorReadOnly(spec.wq, comptime common.bufSlot(root, "wq"));
        try enc.setTensorReadOnly(spec.xs, comptime common.bufSlot(root, "xs"));
        try enc.setTensorReadOnly(spec.ws, comptime common.bufSlot(root, "ws"));
        try enc.setTensor(spec.y, comptime common.bufSlot(root, "y"));
        try enc.setValue(pkg_e_graphs.MnkParams, &p, comptime common.paramsSlot(root));
    }
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(row.bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = 0 },
    };
}

pub fn encodeDenseNarrowExt(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: NarrowExtSpec) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(NarrowExtArg) = .init(.{
        .xq = spec.xq.facts(),
        .xs = spec.xs.facts(),
        .xq1 = if (spec.xq1) |t| t.facts() else null,
        .xs1 = if (spec.xs1) |t| t.facts() else null,
        .xq2 = if (spec.xq2) |t| t.facts() else null,
        .xs2 = if (spec.xs2) |t| t.facts() else null,
        .wq = spec.wq.facts(),
        .ws = spec.ws.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&NARROW_EXT_CONTRACT, .metal, &facts, spec.meta);
    const row = &NARROW_EXT_TABLE[v.dims.row_idx];
    const fc = try makeNarrowExtFnConstants(row.nsg == 0, spec.meta);
    const src = row.bundle.msl_source orelse return error.UnsupportedOperation;
    const pso = try cache.getOrCompileStaticFc(dev, .msl, src, row.bundle.fn_name_z, row.bundle.math_mode, &fc);
    return encodeDenseNarrowExtWithPso(enc, pso, spec);
}

// ═════════════════════════════════════════════════════════════════════════════
// 6. DenseNarrowFused (`hint8_decode_narrow` NARROW_OP 3, M=1..16, 9 graphs)
// ═════════════════════════════════════════════════════════════════════════════

pub const NarrowFusedGraphRow = struct {
    x_dt: op_contract.DType,
    y_dt: op_contract.DType,
    bundle: qs.KernelBundle,
};

pub const NARROW_FUSED_TABLE = [_]NarrowFusedGraphRow{
    .{ .x_dt = .bfloat16, .y_dt = .bfloat16, .bundle = makeBundle("dense_nf_bf16_bf16") },
    .{ .x_dt = .bfloat16, .y_dt = .float16, .bundle = makeBundle("dense_nf_bf16_f16") },
    .{ .x_dt = .bfloat16, .y_dt = .float32, .bundle = makeBundle("dense_nf_bf16_f32") },
    .{ .x_dt = .float16, .y_dt = .bfloat16, .bundle = makeBundle("dense_nf_f16_bf16") },
    .{ .x_dt = .float16, .y_dt = .float16, .bundle = makeBundle("dense_nf_f16_f16") },
    .{ .x_dt = .float16, .y_dt = .float32, .bundle = makeBundle("dense_nf_f16_f32") },
    .{ .x_dt = .float32, .y_dt = .bfloat16, .bundle = makeBundle("dense_nf_f32_bf16") },
    .{ .x_dt = .float32, .y_dt = .float16, .bundle = makeBundle("dense_nf_f32_f16") },
    .{ .x_dt = .float32, .y_dt = .float32, .bundle = makeBundle("dense_nf_f32_f32") },
};

comptime {
    const ref = pkg_e_graphs.g_nf_bf16_bf16.single;
    const alt = pkg_e_graphs.g_nf_f32_f32.single;
    if (common.bufSlot(ref, "x") != common.bufSlot(alt, "x") or
        common.bufSlot(ref, "wq") != common.bufSlot(alt, "wq") or
        common.bufSlot(ref, "ws") != common.bufSlot(alt, "ws") or
        common.bufSlot(ref, "y") != common.bufSlot(alt, "y") or
        common.paramsSlot(ref) != common.paramsSlot(alt))
    {
        @compileError("NARROW_FUSED_TABLE slot mismatch");
    }
}

pub const NarrowFusedSpec = struct { x: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, y: qs.Tensor };
pub const NarrowFusedArg = enum(u8) { x, wq, ws, y };
pub const NarrowFusedDims = struct { m: u32, n: u32, k: u32, row_idx: usize };

fn validateNarrowFused(facts: *const op_contract.Facts(NarrowFusedArg), _: void) op_contract.Error!op_contract.Need(NarrowFusedArg, NarrowFusedDims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const wqf = facts.get(.wq) orelse return error.InvalidShape;
    const wsf = facts.get(.ws) orelse return error.InvalidShape;
    const yf = facts.get(.y) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n = try op_contract.checkedPosDimU32(wqf.shape[0]);
    if (m > 16 or wqf.shape[1] != xf.shape[1]) return error.InvalidShape;
    if (n < 64 or (n % 64) != 0) return error.InvalidShape;
    if (k < 256 or (k % 256) != 0 or k > 65536) return error.InvalidShape;
    if (wsf.shape[0] != wqf.shape[0] or yf.shape[0] != xf.shape[0] or yf.shape[1] != wqf.shape[0]) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(xf, xf.dtype.byteSize()) or
        !op_contract.isByteOffsetAligned(wsf, 4) or
        !op_contract.isByteOffsetAligned(yf, yf.dtype.byteSize()))
    {
        return error.InvalidShape;
    }

    var row_idx: ?usize = null;
    for (NARROW_FUSED_TABLE, 0..) |row, i| {
        if (row.x_dt == xf.dtype and row.y_dt == yf.dtype) {
            row_idx = i;
            break;
        }
    }
    const ridx = row_idx orelse return error.InvalidDType;
    return .{
        .dims = .{ .m = m, .n = n, .k = k, .row_idx = ridx },
        .elems = .init(.{
            .x = try op_contract.checkedMulU64(m, k),
            .wq = try op_contract.checkedMulU64(n, k),
            .ws = n,
            .y = try op_contract.checkedMulU64(m, n),
        }),
    };
}

pub const NARROW_FUSED_CONTRACT: op_contract.OpContract(NarrowFusedArg, common.Route, void, NarrowFusedDims) = .{
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = FLOAT_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .wq = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ws = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = FLOAT_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.dense_nf_bf16_bf16_metal_fn,
            fusion_gen.dense_nf_bf16_f16_metal_fn,
            fusion_gen.dense_nf_bf16_f32_metal_fn,
            fusion_gen.dense_nf_f16_bf16_metal_fn,
            fusion_gen.dense_nf_f16_f16_metal_fn,
            fusion_gen.dense_nf_f16_f32_metal_fn,
            fusion_gen.dense_nf_f32_bf16_metal_fn,
            fusion_gen.dense_nf_f32_f16_metal_fn,
            fusion_gen.dense_nf_f32_f32_metal_fn,
        },
    }),
    .dims = validateNarrowFused,
};

pub fn encodeDenseNarrowFusedWithPso(enc: *qs.Encoder, pso: qs.Pipeline, spec: NarrowFusedSpec) common.DispatchError!common.DispatchResult {
    const facts: op_contract.Facts(NarrowFusedArg) = .init(.{
        .x = spec.x.facts(),
        .wq = spec.wq.facts(),
        .ws = spec.ws.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&NARROW_FUSED_CONTRACT, .metal, &facts, {});
    const row = &NARROW_FUSED_TABLE[v.dims.row_idx];
    if (pso.kernel_id != op_contract.kernelId(row.bundle.fn_name_z)) return error.InvalidShape;
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < 128) return error.OccupancyFloorFailed;

    const root = pkg_e_graphs.g_nf_bf16_bf16.single;
    const p: pkg_e_graphs.MnkParams = .{ .m_rows = v.dims.m, .n_cols = v.dims.n, .k_dim = v.dims.k };
    const grid: [3]u32 = .{ v.dims.n / 64, 1, 1 };
    const tg: [3]u32 = .{ 128, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x, comptime common.bufSlot(root, "x"));
    try enc.setTensorReadOnly(spec.wq, comptime common.bufSlot(root, "wq"));
    try enc.setTensorReadOnly(spec.ws, comptime common.bufSlot(root, "ws"));
    try enc.setTensor(spec.y, comptime common.bufSlot(root, "y"));
    try enc.setValue(pkg_e_graphs.MnkParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(row.bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = pkg_e_graphs.NARROW_FUSED_SMEM_BYTES },
    };
}

pub fn encodeDenseNarrowFused(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: NarrowFusedSpec) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(NarrowFusedArg) = .init(.{
        .x = spec.x.facts(),
        .wq = spec.wq.facts(),
        .ws = spec.ws.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&NARROW_FUSED_CONTRACT, .metal, &facts, {});
    const row = &NARROW_FUSED_TABLE[v.dims.row_idx];
    const pso = try cache.getOrCompileBundle(dev, row.bundle);
    return encodeDenseNarrowFusedWithPso(enc, pso, spec);
}

// ═════════════════════════════════════════════════════════════════════════════
// Host Contract Tests
// ═════════════════════════════════════════════════════════════════════════════

test "dense_int8/pkg_e: FoldSmem accepts half last tile N=192 and checks vec4 y alignment" {
    const x = common.makeFakeFacts(&.{ 8, 256 }, .int8, 1);
    const w = common.makeFakeFacts(&.{ 192, 256 }, .int8, 2);
    const xs = common.makeFakeFacts(&.{ 4, 8 }, .float32, 3);
    const ws = common.makeFakeFacts(&.{ 4, 192 }, .float32, 4);
    const y = common.makeFakeFacts(&.{ 8, 192 }, .float32, 5);
    const ok: op_contract.Facts(FoldSmemArg) = .init(.{ .x = x, .w = w, .xs = xs, .ws = ws, .y = y });
    _ = try op_contract.validate(&FOLD_SMEM_CONTRACT, .metal, &ok, .{ .fb = 64, .wrow = false });

    var y_bad = y;
    y_bad.byte_offset = 8; // violates 16B float4 store
    const bad: op_contract.Facts(FoldSmemArg) = .init(.{ .x = x, .w = w, .xs = xs, .ws = ws, .y = y_bad });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&FOLD_SMEM_CONTRACT, .metal, &bad, .{ .fb = 64, .wrow = false }));
}

test "dense_int8/pkg_e: NarrowExt rejects 16x128 sg4 and bad swz/split on GemmMode01" {
    const xq = common.makeFakeFacts(&.{ 4, 256 }, .int8, 1);
    const xs = common.makeFakeFacts(&.{4}, .float32, 2);
    const wq = common.makeFakeFacts(&.{ 128, 256 }, .int8, 3);
    const ws = common.makeFakeFacts(&.{128}, .float32, 4);
    const y = common.makeFakeFacts(&.{ 4, 128 }, .bfloat16, 5);
    const f: op_contract.Facts(NarrowExtArg) = .init(.{ .xq = xq, .xs = xs, .xq1 = null, .xs1 = null, .xq2 = null, .xs2 = null, .wq = wq, .ws = ws, .y = y });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&NARROW_EXT_CONTRACT, .metal, &f, .{ .bm = 16, .bn = 128, .nsg = 4, .is_block = false }));
    _ = try op_contract.validate(&NARROW_EXT_CONTRACT, .metal, &f, .{ .bm = 16, .bn = 128, .nsg = 2, .is_block = false });

    // GemmMode01 rejects KL % 64 != 0 (K=192, split=2 -> KL=96) and swz > 4
    const x2 = common.makeFakeFacts(&.{ 4, 192 }, .bfloat16, 1);
    const w2 = common.makeFakeFacts(&.{ 64, 192 }, .bfloat16, 2);
    const y2 = common.makeFakeFacts(&.{ 8, 64 }, .float32, 3);
    const f2: op_contract.Facts(GemmMode01Arg) = .init(.{ .x = x2, .w = w2, .xs = null, .ws = null, .y = y2 });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&GEMM_MODE01_CONTRACT, .metal, &f2, .{ .mode = 1, .split = 2 }));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&GEMM_MODE01_CONTRACT, .metal, &f2, .{ .mode = 0, .swz = 5, .split = 1 }));

    // DET5 rejects m > 1_048_576 and m * n > maxInt(u32) so uint off_dn cannot wrap.
    const x_big = common.makeFakeFacts(&.{ 1_048_577, 256 }, .int8, 1);
    const w_big = common.makeFakeFacts(&.{ 128, 256 }, .int8, 2);
    const xs_big = common.makeFakeFacts(&.{ 1, 1_048_577 }, .float32, 3);
    const ws_big = common.makeFakeFacts(&.{ 1, 128 }, .float32, 4);
    const y_big = common.makeFakeFacts(&.{ 1_048_577, 128 }, .bfloat16, 5);
    const dn_acc = common.makeFakeFacts(&.{ 1_048_577, 128 }, .int32, 6);
    const dn_keys = common.makeFakeFacts(&.{524288}, .uint32, 7);
    const dn_vals = common.makeFakeFacts(&.{524288}, .int32, 8);
    const dn_bloom = common.makeFakeFacts(&.{4096}, .uint32, 9);
    const dn_stat = common.makeFakeFacts(&.{1}, .uint32, 10);
    const dn_gate = common.makeFakeFacts(&.{1_048_577}, .bfloat16, 11);
    const f_det5: op_contract.Facts(FoldExtArg) = .init(.{
        .x = x_big, .w = w_big, .xs = xs_big, .ws = ws_big, .y = y_big,
        .dn_acc = dn_acc, .dn_keys = dn_keys, .dn_vals = dn_vals,
        .dn_bloom = dn_bloom, .dn_stat = dn_stat, .dn_gate = dn_gate,
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&FOLD_EXT_CONTRACT, .metal, &f_det5, .{ .tile = .t64x128_sg8, .fb = 256 }));
}

comptime {
    @setEvalBranchQuota(5_000_000);
    // Comptime ABI slot-equality invariants for FOLD_EXT_TABLE (non-det5, split, and det5 subsets)
    const f_plain_roots = [_]fusion.tree.Root{
        pkg_e_graphs.g_fext_64x128_w0_bf16.single, pkg_e_graphs.g_fext_64x128_w0_f16.single, pkg_e_graphs.g_fext_64x128_w0_f32.single,
        pkg_e_graphs.g_fext_128x64_w0_bf16.single, pkg_e_graphs.g_fext_128x64_w0_f16.single, pkg_e_graphs.g_fext_128x64_w0_f32.single,
        pkg_e_graphs.g_fext_64x128_w1_bf16.single, pkg_e_graphs.g_fext_64x128_w1_f16.single, pkg_e_graphs.g_fext_64x128_w1_f32.single,
        pkg_e_graphs.g_fext_128x64_w1_bf16.single, pkg_e_graphs.g_fext_128x64_w1_f16.single, pkg_e_graphs.g_fext_128x64_w1_f32.single,
    };
    const fp0 = f_plain_roots[0];
    for (f_plain_roots[1..]) |r| {
        if (common.bufSlot(r, "x") != common.bufSlot(fp0, "x") or
            common.bufSlot(r, "w") != common.bufSlot(fp0, "w") or
            common.bufSlot(r, "xs") != common.bufSlot(fp0, "xs") or
            common.bufSlot(r, "ws") != common.bufSlot(fp0, "ws") or
            common.bufSlot(r, "y") != common.bufSlot(fp0, "y") or
            common.paramsSlot(r) != common.paramsSlot(fp0))
            @compileError("FOLD_EXT plain ABI slot mismatch");
    }
    const f_sp_roots = [_]fusion.tree.Root{
        pkg_e_graphs.g_fext_64x128_w0_sp.single, pkg_e_graphs.g_fext_128x64_w0_sp.single,
        pkg_e_graphs.g_fext_64x128_w1_sp.single, pkg_e_graphs.g_fext_128x64_w1_sp.single,
    };
    const fs0 = f_sp_roots[0];
    for (f_sp_roots[1..]) |r| {
        if (common.bufSlot(r, "x") != common.bufSlot(fs0, "x") or
            common.bufSlot(r, "w") != common.bufSlot(fs0, "w") or
            common.bufSlot(r, "xs") != common.bufSlot(fs0, "xs") or
            common.bufSlot(r, "ws") != common.bufSlot(fs0, "ws") or
            common.bufSlot(r, "part") != common.bufSlot(fs0, "part") or
            common.paramsSlot(r) != common.paramsSlot(fs0))
            @compileError("FOLD_EXT split ABI slot mismatch");
    }
    const f_dn0 = pkg_e_graphs.g_fext_64x128_det5_bf16.single;
    const f_dn1 = pkg_e_graphs.g_fext_128x64_det5_bf16.single;
    for ([_][]const u8{ "x", "w", "xs", "ws", "y", "dn_acc", "dn_keys", "dn_vals", "dn_bloom", "dn_stat", "dn_gate" }) |nm| {
        if (common.bufSlot(f_dn1, nm) != common.bufSlot(f_dn0, nm)) @compileError("FOLD_EXT det5 ABI slot mismatch: " ++ nm);
    }
    if (common.paramsSlot(f_dn1) != common.paramsSlot(f_dn0)) @compileError("FOLD_EXT det5 params slot mismatch");

    // Comptime ABI slot-equality invariants for all 84 NARROW_EXT_GRAPHS (single vs multi3)
    const n_s0 = pkg_e_graphs.NARROW_EXT_GRAPHS[0].graph.single;
    const n_m0 = pkg_e_graphs.NARROW_EXT_GRAPHS[9].graph.single;
    for (pkg_e_graphs.NARROW_EXT_GRAPHS, 0..) |entry, idx| {
        const r = entry.graph.single;
        if (NARROW_EXT_TABLE[idx].multi3) {
            for ([_][]const u8{ "xq0", "xs0", "xq1", "xs1", "xq2", "xs2", "wq", "ws", "y" }) |nm| {
                if (common.bufSlot(r, nm) != common.bufSlot(n_m0, nm)) @compileError("NARROW_EXT multi3 ABI slot mismatch: " ++ nm);
            }
            if (common.paramsSlot(r) != common.paramsSlot(n_m0)) @compileError("NARROW_EXT multi3 params slot mismatch");
        } else {
            for ([_][]const u8{ "xq", "wq", "xs", "ws", "y" }) |nm| {
                if (common.bufSlot(r, nm) != common.bufSlot(n_s0, nm)) @compileError("NARROW_EXT single ABI slot mismatch: " ++ nm);
            }
            if (common.paramsSlot(r) != common.paramsSlot(n_s0)) @compileError("NARROW_EXT single params slot mismatch");
        }
    }
}
