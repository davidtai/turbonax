// SPDX-License-Identifier: Apache-2.0
//! Fail-closed single-table runtime dispatcher for `DenseInt8RfGemmCore` (`gemm.metal` MODE 0/1, 30 graphs).
//!
//! All tile, split-K, swizzle, 2D-order, mode, grid, and refusal rules come from the single
//! shared owner `src/dense_rf_rules.zig` (`rfConfigFor`, `sliceThreadgroups`, `refusalGemmMode01`)
//! called by both v1 (`src/root.zig`) and v2. Callers pass only tensors and model-level routing
//! (`RfRoute`); device architecture is derived from `dev.info.archName()` via `tune.machineKey`,
//! and `no_dead_tg` is dropped (no served engine or plugin sets it).
//!
//! All function-constant pipeline compilation and binding routes through the single shared
//! `groups/common/fc_pipeline.zig` owner (`compileStaticFc`, `compileAndBind`, `bindChecked`),
//! enforcing exact `(K, N, SWZ, ORDER2D, SPLIT, MODE)` constant equality, kernel-id match,
//! and occupancy floor on every dispatch.

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const fc_pipeline = @import("fc_pipeline");
pub const rf_rules = @import("dense_rf_rules");
const rf_graphs = @import("rf_graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;
const SIMD_WIDTH: u32 = 32;

/// Single-owner maximum K for `DenseInt8RfGemmCore` MODE 0/1.
pub const MAX_K: u32 = @intCast(rf_rules.refusal.max_k);

// Function constant indices matching `groups/dense_int8/kernels/dense_int8_rf_core.qkh.hpp`.
pub const FC_K: u16 = 100;
pub const FC_N: u16 = 101;
pub const FC_SWZ: u16 = 102;
pub const FC_ORDER2D: u16 = 103;
pub const FC_SPLIT: u16 = 104;
pub const FC_MODE: u16 = 111;

const I8_OR_BF16 = op_contract.DTypeSet.fromSlice(&.{ .int8, .bfloat16 });
const OUT_DTYPES = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float16, .float32, .int32 });

fn makeBundle(comptime prefix: []const u8) qs.KernelBundle {
    return .{
        .fn_name_z = @field(fusion_gen, prefix ++ "_metal_fn"),
        .msl_source = @field(fusion_gen, prefix ++ "_metal_msl"),
        .math_mode = @field(fusion_gen, prefix ++ "_metal_math_mode"),
    };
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

pub fn tileFromConfig(cfg: rf_rules.tune.Config) ?GemmMode01Tile {
    if (cfg.bm == 32 and cfg.bn == 32 and cfg.nsg == 4) return .t32x32_sg4;
    if (cfg.bm == 32 and cfg.bn == 128 and cfg.nsg == 4) return .t32x128_sg4;
    if (cfg.bm == 64 and cfg.bn == 128 and cfg.nsg == 4) return .t64x128_sg4;
    if (cfg.bm == 64 and cfg.bn == 128 and cfg.nsg == 8) return .t64x128_sg8;
    if (cfg.bm == 128 and cfg.bn == 64 and cfg.nsg == 8) return .t128x64_sg8;
    if (cfg.bm == 128 and cfg.bn == 128 and cfg.nsg == 8) return .t128x128_sg8;
    if (cfg.bm == 256 and cfg.bn == 64 and cfg.nsg == 8) return .t256x64_sg8;
    if (cfg.bm == 256 and cfg.bn == 128 and cfg.nsg == 16) return .t256x128_sg16;
    if (cfg.bm == 128 and cfg.bn == 256 and cfg.nsg == 16) return .t128x256_sg16;
    return null;
}

pub const GemmMode01GraphRow = struct {
    is_int8: bool,
    tile: GemmMode01Tile,
    split_gt1: bool,
    out_dt: op_contract.DType,
    bm: u32,
    bn: u32,
    nsg: u32,
    fixed_n: u32 = 0,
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
    .{ .is_int8 = true, .tile = .t128x64_sg8, .split_gt1 = false, .out_dt = .bfloat16, .bm = 128, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_gemm_i8_128x64_bf16") },
    .{ .is_int8 = true, .tile = .t128x64_sg8, .split_gt1 = false, .out_dt = .float16, .bm = 128, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_gemm_i8_128x64_f16") },
    .{ .is_int8 = true, .tile = .t128x64_sg8, .split_gt1 = false, .out_dt = .float32, .bm = 128, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_gemm_i8_128x64_f32") },
    .{ .is_int8 = true, .tile = .t128x64_sg8, .split_gt1 = true, .out_dt = .int32, .bm = 128, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_gemm_i8_128x64_sp") },
    .{ .is_int8 = true, .tile = .t128x128_sg8, .split_gt1 = false, .out_dt = .bfloat16, .bm = 128, .bn = 128, .nsg = 8, .bundle = makeBundle("dense_gemm_i8_128x128_bf16") },
    .{ .is_int8 = true, .tile = .t128x128_sg8, .split_gt1 = false, .out_dt = .float16, .bm = 128, .bn = 128, .nsg = 8, .bundle = makeBundle("dense_gemm_i8_128x128_f16") },
    .{ .is_int8 = true, .tile = .t128x128_sg8, .split_gt1 = false, .out_dt = .float32, .bm = 128, .bn = 128, .nsg = 8, .bundle = makeBundle("dense_gemm_i8_128x128_f32") },
    .{ .is_int8 = true, .tile = .t256x64_sg8, .split_gt1 = false, .out_dt = .bfloat16, .bm = 256, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_gemm_i8_256x64_bf16") },
    .{ .is_int8 = true, .tile = .t256x64_sg8, .split_gt1 = false, .out_dt = .float16, .bm = 256, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_gemm_i8_256x64_f16") },
    .{ .is_int8 = true, .tile = .t256x64_sg8, .split_gt1 = false, .out_dt = .float32, .bm = 256, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_gemm_i8_256x64_f32") },
    .{ .is_int8 = true, .tile = .t256x128_sg16, .split_gt1 = false, .out_dt = .bfloat16, .bm = 256, .bn = 128, .nsg = 16, .bundle = makeBundle("dense_gemm_i8_256x128_bf16") },
    .{ .is_int8 = true, .tile = .t256x128_sg16, .split_gt1 = false, .out_dt = .float16, .bm = 256, .bn = 128, .nsg = 16, .bundle = makeBundle("dense_gemm_i8_256x128_f16") },
    .{ .is_int8 = true, .tile = .t256x128_sg16, .split_gt1 = false, .out_dt = .float32, .bm = 256, .bn = 128, .nsg = 16, .bundle = makeBundle("dense_gemm_i8_256x128_f32") },
    .{ .is_int8 = true, .tile = .t128x256_sg16, .split_gt1 = false, .out_dt = .bfloat16, .bm = 128, .bn = 256, .nsg = 16, .bundle = makeBundle("dense_gemm_i8_128x256_bf16") },
    .{ .is_int8 = true, .tile = .t128x256_sg16, .split_gt1 = false, .out_dt = .float16, .bm = 128, .bn = 256, .nsg = 16, .bundle = makeBundle("dense_gemm_i8_128x256_f16") },
    .{ .is_int8 = true, .tile = .t128x256_sg16, .split_gt1 = false, .out_dt = .float32, .bm = 128, .bn = 256, .nsg = 16, .bundle = makeBundle("dense_gemm_i8_128x256_f32") },
    .{ .is_int8 = false, .tile = .t32x32_sg4, .split_gt1 = true, .out_dt = .float32, .bm = 32, .bn = 32, .nsg = 4, .fixed_n = 128, .bundle = makeBundle("dense_gemm_bf16_32x32_sp") },
    .{ .is_int8 = false, .tile = .t64x128_sg4, .split_gt1 = false, .out_dt = .float32, .bm = 64, .bn = 128, .nsg = 4, .bundle = makeBundle("dense_gemm_bf16_64x128_f32") },
    .{ .is_int8 = false, .tile = .t64x128_sg4, .split_gt1 = true, .out_dt = .float32, .bm = 64, .bn = 128, .nsg = 4, .bundle = makeBundle("dense_gemm_bf16_64x128_sp") },
};

const GEMM_MODE01_KERNELS = blk: {
    var ks: [GEMM_MODE01_TABLE.len][:0]const u8 = undefined;
    for (GEMM_MODE01_TABLE, 0..) |row, i| ks[i] = row.bundle.fn_name_z;
    break :blk ks;
};

comptime {
    @setEvalBranchQuota(400_000);
    if (GEMM_MODE01_TABLE.len != rf_graphs.GRAPHS.len) {
        @compileError("GEMM_MODE01_TABLE and rf_graphs.GRAPHS length mismatch");
    }
    const s_ref = rf_graphs.g_gemm_i8_64x128_bf16.single;
    const r_ref = rf_graphs.g_gemm_bf16_64x128_f32.single;
    for (GEMM_MODE01_TABLE, rf_graphs.GRAPHS) |row, entry| {
        const g = entry.graph.single;
        const has_scales = row.is_int8 and !row.split_gt1;
        if (!std.mem.eql(u8, common.graphNameFromBundle(row.bundle), g.id())) {
            @compileError("GEMM_MODE01_TABLE order mismatch at " ++ g.id());
        }
        if (has_scales) {
            if (common.bufSlot(s_ref, "x") != common.bufSlot(g, "x") or
                common.bufSlot(s_ref, "w") != common.bufSlot(g, "w") or
                common.bufSlot(s_ref, "xs") != common.bufSlot(g, "xs") or
                common.bufSlot(s_ref, "ws") != common.bufSlot(g, "ws") or
                common.bufSlot(s_ref, "y") != common.bufSlot(g, "y") or
                common.paramsSlot(s_ref) != common.paramsSlot(g))
            {
                @compileError("GEMM_MODE01_TABLE scaled slot mismatch at " ++ g.id());
            }
        } else {
            if (common.bufSlot(r_ref, "x") != common.bufSlot(g, "x") or
                common.bufSlot(r_ref, "w") != common.bufSlot(g, "w") or
                common.bufSlot(r_ref, "y") != common.bufSlot(g, "y") or
                common.paramsSlot(r_ref) != common.paramsSlot(g))
            {
                @compileError("GEMM_MODE01_TABLE raw slot mismatch at " ++ g.id());
            }
        }
    }
}

pub const GemmMode01Arg = enum { x, w, xs, ws, y };

/// Contract-level routing + device-derived architecture metadata
/// (contains zero tile/mode/swizzle/split fields; dispatchers populate `arch` from `dev.info.archName()`).
pub const GemmMode01RouteMeta = struct {
    route: rf_rules.RfRoute = .default,
    arch: []const u8,
};

pub const GemmMode01Dims = struct {
    m: u32,
    n: u32,
    k: u32,
    has_scales: bool,
    row_idx: usize,
    cfg: rf_rules.tune.Config,
};

/// Public dispatch specification: tensors plus model-level routing only.
/// Device architecture is derived from `dev.info.archName()` via `tune.machineKey`, and
/// tile, split-K, swizzle, 2D-order, and mode are derived inside `validateGemmMode01`
/// from `dense_rf_rules.rfConfigFor`.
pub const GemmMode01Spec = struct {
    x: qs.Tensor,
    w: qs.Tensor,
    xs: ?qs.Tensor = null,
    ws: ?qs.Tensor = null,
    y: qs.Tensor,
    route: rf_rules.RfRoute = .default,
};

pub fn lookupRowIndex(is_int8: bool, tile: GemmMode01Tile, split_gt1: bool, out_dt: op_contract.DType) ?usize {
    for (GEMM_MODE01_TABLE, 0..) |row, i| {
        if (row.is_int8 == is_int8 and row.tile == tile and row.split_gt1 == split_gt1 and row.out_dt == out_dt) {
            return i;
        }
    }
    return null;
}

fn toRefusalDType(dt: op_contract.DType) rf_rules.refusal.DType {
    return switch (dt) {
        .bfloat16 => .bfloat16,
        .float16 => .float16,
        .float32 => .float32,
        .int8 => .int8,
        .int32 => .int32,
        else => .other,
    };
}

fn validateGemmMode01(
    facts: *const op_contract.Facts(GemmMode01Arg),
    meta: GemmMode01RouteMeta,
) op_contract.Error!op_contract.Need(GemmMode01Arg, GemmMode01Dims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const wf = facts.get(.w) orelse return error.InvalidShape;
    const yf = facts.get(.y) orelse return error.InvalidShape;
    if (xf.dtype != wf.dtype) return error.InvalidDType;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n = try op_contract.checkedPosDimU32(wf.shape[0]);
    if (wf.shape[1] != xf.shape[1]) return error.InvalidShape;

    const is_int8 = (xf.dtype == .int8);
    const kind: rf_rules.tune.Kind = if (is_int8) .int8 else .bf16;
    const cfg = rf_rules.rfConfigFor(meta.arch, kind, @intCast(m), @intCast(n), @intCast(k), meta.route) orelse return error.InvalidDType;
    if (cfg.bk != 64 or cfg.fold != 0) return error.InvalidShape;

    const split_gt1 = cfg.split > 1;
    const has_scales = is_int8 and !split_gt1;

    // Delegate shape, K/split, M*split, M*N, and grid overflow checks to the single v1 refusal owner.
    const x_sh = [_]i32{ xf.shape[0], xf.shape[1] };
    const w_sh = [_]i32{ wf.shape[0], wf.shape[1] };
    const xs_stub_sh = [_]i32{xf.shape[0]};
    const ws_stub_sh = [_]i32{wf.shape[0]};
    const ref_xs: ?rf_rules.refusal.ArrayDesc = if (has_scales) blk_xs: {
        const xsf = facts.get(.xs) orelse return error.InvalidShape;
        break :blk_xs .{ .shape = xsf.shape[0..xsf.ndim], .dtype = toRefusalDType(xsf.dtype) };
    } else if (is_int8) .{ .shape = &xs_stub_sh, .dtype = .float32 } else null;
    const ref_ws: ?rf_rules.refusal.ArrayDesc = if (has_scales) blk_ws: {
        const wsf = facts.get(.ws) orelse return error.InvalidShape;
        break :blk_ws .{ .shape = wsf.shape[0..wsf.ndim], .dtype = toRefusalDType(wsf.dtype) };
    } else if (is_int8) .{ .shape = &ws_stub_sh, .dtype = .float32 } else null;
    const ref_out: rf_rules.refusal.DType = if (split_gt1) .float32 else toRefusalDType(yf.dtype);

    if (rf_rules.refusal.refusalGemmMode01(
        if (is_int8) .int8 else .bf16,
        rf_rules.toRefusalConfig(cfg),
        .{ .shape = &x_sh, .dtype = toRefusalDType(xf.dtype) },
        .{ .shape = &w_sh, .dtype = toRefusalDType(wf.dtype) },
        ref_xs,
        ref_ws,
        ref_out,
        false,
    ) != null) {
        return error.InvalidShape;
    }

    const split_u32: u32 = @intCast(cfg.split);
    const expected_y_m = try op_contract.checkedMulU64(m, split_u32);
    if (yf.shape[0] != @as(i32, @intCast(expected_y_m)) or yf.shape[1] != wf.shape[0]) return error.InvalidShape;

    if (has_scales) {
        const xsf = facts.get(.xs) orelse return error.InvalidShape;
        const wsf = facts.get(.ws) orelse return error.InvalidShape;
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

    const tile = tileFromConfig(cfg) orelse return error.InvalidShape;
    const ridx = lookupRowIndex(is_int8, tile, split_gt1, yf.dtype) orelse return error.InvalidDType;
    if (GEMM_MODE01_TABLE[ridx].fixed_n != 0 and n != GEMM_MODE01_TABLE[ridx].fixed_n) return error.InvalidShape;

    return .{
        .dims = .{ .m = m, .n = n, .k = k, .has_scales = has_scales, .row_idx = ridx, .cfg = cfg },
        .elems = .init(.{
            .x = try op_contract.checkedMulU64(m, k),
            .w = try op_contract.checkedMulU64(n, k),
            .xs = if (has_scales) m else 0,
            .ws = if (has_scales) n else 0,
            .y = try op_contract.checkedMulU64(expected_y_m, n),
        }),
    };
}

pub const GEMM_MODE01_CONTRACT: op_contract.OpContract(GemmMode01Arg, common.Route, GemmMode01RouteMeta, GemmMode01Dims) = .{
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

pub fn makeGemmMode01FnConstants(row: *const GemmMode01GraphRow, n_dim: u32, k_dim: u32, cfg: rf_rules.tune.Config) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putInt32(FC_K, @intCast(k_dim));
    if (row.fixed_n == 0) {
        try fc.putInt32(FC_N, @intCast(n_dim));
    }
    try fc.putInt32(FC_SWZ, @intCast(cfg.swz));
    try fc.putBool(FC_ORDER2D, cfg.two);
    try fc.putInt32(FC_SPLIT, @intCast(cfg.split));
    try fc.putInt32(FC_MODE, @intCast(cfg.mode));
    return fc;
}

/// Prewarm a specialized `DenseInt8RfGemmCore` pipeline in `cache` through `fc_pipeline`.
/// Schedule parameters are derived from `dense_rf_rules.rfConfigFor(dev.info.archName(), kind, m_dim, n_dim, k_dim, route)`.
pub fn prewarmGemmMode01(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    is_int8: bool,
    out_dt: op_contract.DType,
    m_dim: u32,
    n_dim: u32,
    k_dim: u32,
    route: rf_rules.RfRoute,
) common.DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (m_dim == 0 or n_dim == 0 or k_dim < 64 or (k_dim % 64) != 0 or k_dim > MAX_K) return error.InvalidShape;
    const kind: rf_rules.tune.Kind = if (is_int8) .int8 else .bf16;
    const cfg = rf_rules.rfConfigFor(dev.info.archName(), kind, @intCast(m_dim), @intCast(n_dim), @intCast(k_dim), route) orelse return error.InvalidDType;
    if (cfg.bk != 64 or cfg.fold != 0 or (cfg.mode != 0 and cfg.mode != 1)) return error.InvalidShape;
    if (cfg.swz < 0 or cfg.swz > 8 or cfg.split < 1 or cfg.split > 16) return error.InvalidShape;
    const split_u32: u32 = @intCast(cfg.split);
    if ((k_dim % split_u32) != 0 or ((k_dim / split_u32) % 64) != 0) return error.InvalidShape;
    const tile = tileFromConfig(cfg) orelse return error.InvalidShape;
    const ridx = lookupRowIndex(is_int8, tile, cfg.split > 1, out_dt) orelse return error.InvalidDType;
    const row = &GEMM_MODE01_TABLE[ridx];
    if (row.fixed_n != 0 and n_dim != row.fixed_n) return error.InvalidShape;
    const fc = try makeGemmMode01FnConstants(row, n_dim, k_dim, cfg);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, row.bundle, &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < row.nsg * SIMD_WIDTH) return error.OccupancyFloorFailed;
    return pso;
}

fn emitArgsAndLaunch(
    enc: *qs.Encoder,
    ticket: op_contract.DispatchTicket,
    row: *const GemmMode01GraphRow,
    pso: qs.Pipeline,
    dims: GemmMode01Dims,
    spec: GemmMode01Spec,
) common.DispatchError!common.DispatchResult {
    const tg_threads = row.nsg * SIMD_WIDTH;
    const p: rf_graphs.MParams = .{ .m_rows = dims.m };
    const tgs = rf_rules.sliceThreadgroups(dims.cfg, dims.m, dims.n) * @as(u32, @intCast(dims.cfg.split));
    const grid: [3]u32 = .{ tgs, 1, 1 };
    const tg: [3]u32 = .{ tg_threads, 1, 1 };

    if (dims.has_scales) {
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
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(row.bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = 0 },
    };
}

/// Bind an already-compiled `pso` through `fc_pipeline.bindChecked`, enforcing exact kernel-id,
/// occupancy floor, and `(K, N, SWZ, ORDER2D, SPLIT, MODE)` function-constant equality
/// against the validated spec (with device architecture derived from `dev.info.archName()`) before launching.
pub fn encodeGemmMode01WithPso(dev: qs.Device, enc: *qs.Encoder, pso: qs.Pipeline, spec: GemmMode01Spec) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(GemmMode01Arg) = .init(.{
        .x = spec.x.facts(),
        .w = spec.w.facts(),
        .xs = if (spec.xs) |t| t.facts() else null,
        .ws = if (spec.ws) |t| t.facts() else null,
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&GEMM_MODE01_CONTRACT, .metal, &facts, .{ .route = spec.route, .arch = dev.info.archName() });
    const row = &GEMM_MODE01_TABLE[v.dims.row_idx];
    const fc = try makeGemmMode01FnConstants(row, v.dims.n, v.dims.k, v.dims.cfg);
    try fc_pipeline.bindChecked(enc, v.ticket(), row.bundle, pso, &fc, row.nsg * SIMD_WIDTH);
    return emitArgsAndLaunch(enc, v.ticket(), row, pso, v.dims, spec);
}

/// Strict prewarmed dispatch: fails closed on a cache miss (`error.PipelineNotPrepared`)
/// and binds via `fc_pipeline.bindChecked`.
pub fn encodeGemmMode01Fc(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: GemmMode01Spec) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(GemmMode01Arg) = .init(.{
        .x = spec.x.facts(),
        .w = spec.w.facts(),
        .xs = if (spec.xs) |t| t.facts() else null,
        .ws = if (spec.ws) |t| t.facts() else null,
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&GEMM_MODE01_CONTRACT, .metal, &facts, .{ .route = spec.route, .arch = dev.info.archName() });
    const row = &GEMM_MODE01_TABLE[v.dims.row_idx];
    const fc = try makeGemmMode01FnConstants(row, v.dims.n, v.dims.k, v.dims.cfg);
    const pso = try cache.requireBundleFc(dev, row.bundle, &fc);
    try fc_pipeline.bindChecked(enc, v.ticket(), row.bundle, pso, &fc, row.nsg * SIMD_WIDTH);
    return emitArgsAndLaunch(enc, v.ticket(), row, pso, v.dims, spec);
}

/// Compile-or-reuse and bind through `fc_pipeline.compileAndBind` in a single fail-closed step.
pub fn encodeGemmMode01(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: GemmMode01Spec) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(GemmMode01Arg) = .init(.{
        .x = spec.x.facts(),
        .w = spec.w.facts(),
        .xs = if (spec.xs) |t| t.facts() else null,
        .ws = if (spec.ws) |t| t.facts() else null,
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&GEMM_MODE01_CONTRACT, .metal, &facts, .{ .route = spec.route, .arch = dev.info.archName() });
    const row = &GEMM_MODE01_TABLE[v.dims.row_idx];
    const fc = try makeGemmMode01FnConstants(row, v.dims.n, v.dims.k, v.dims.cfg);
    const pso = try fc_pipeline.compileAndBind(dev, cache, enc, v.ticket(), row.bundle, &fc, row.nsg * SIMD_WIDTH);
    return emitArgsAndLaunch(enc, v.ticket(), row, pso, v.dims, spec);
}

fn makeDummyTensor(raw_addr: usize, host_ptr: [*]u8, dims: []const i32, dtype: qs.DType) qs.Tensor {
    return qs.Tensor.initContiguous(@ptrFromInt(raw_addr), 0, host_ptr, dims, dtype) catch unreachable;
}

fn makeDummyDevice(dev_vt: *const std.meta.Child(@FieldType(qs.Device, "vt")), raw: *anyopaque, arch: []const u8) qs.Device {
    var info: qs.DeviceInfo = .{};
    @memcpy(info.arch_name_buf[0..arch.len], arch);
    info.arch_name_len = arch.len;
    return .{ .vt = dev_vt, .raw = raw, .info = info, .env = undefined };
}

test "dense_int8/rf_dispatch: alignment, contract refusals, single-rules derivation, and fc_pipeline mismatch guard" {
    // 1. Valid INT8 unsplit bf16, f16, f32 via default table pick (applegpu_g17d -> 64x128_sg8)
    for ([_]op_contract.DType{ .bfloat16, .float16, .float32 }) |out_dt| {
        const f_ok: op_contract.Facts(GemmMode01Arg) = .init(.{
            .x = common.makeFakeFacts(&.{ 64, 256 }, .int8, 1),
            .w = common.makeFakeFacts(&.{ 128, 256 }, .int8, 2),
            .xs = common.makeFakeFacts(&.{64}, .float32, 3),
            .ws = common.makeFakeFacts(&.{128}, .float32, 4),
            .y = common.makeFakeFacts(&.{ 64, 128 }, out_dt, 5),
        });
        const v = try op_contract.validate(&GEMM_MODE01_CONTRACT, .metal, &f_ok, .{ .arch = "applegpu_g17d" });
        try std.testing.expect(v.dims.has_scales);
        try std.testing.expectEqual(GemmMode01Tile.t64x128_sg8, tileFromConfig(v.dims.cfg).?);
    }

    // 2. Unaligned xs rejected
    var f_bad_align: op_contract.Facts(GemmMode01Arg) = .init(.{
        .x = common.makeFakeFacts(&.{ 64, 256 }, .int8, 1),
        .w = common.makeFakeFacts(&.{ 128, 256 }, .int8, 2),
        .xs = common.makeFakeFacts(&.{64}, .float32, 3),
        .ws = common.makeFakeFacts(&.{128}, .float32, 4),
        .y = common.makeFakeFacts(&.{ 64, 128 }, .bfloat16, 5),
    });
    var xs_unaligned = common.makeFakeFacts(&.{64}, .float32, 3);
    xs_unaligned.byte_offset = 2;
    f_bad_align.set(.xs, xs_unaligned);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&GEMM_MODE01_CONTRACT, .metal, &f_bad_align, .{ .arch = "applegpu_g17d" }));

    // 3. Zero-caller GLM shape (tune.zig:136 int8 128x128 sg16) refused by table
    const f_glm: op_contract.Facts(GemmMode01Arg) = .init(.{
        .x = common.makeFakeFacts(&.{ 2048, 6144 }, .int8, 1),
        .w = common.makeFakeFacts(&.{ 576, 6144 }, .int8, 2),
        .xs = common.makeFakeFacts(&.{2048}, .float32, 3),
        .ws = common.makeFakeFacts(&.{576}, .float32, 4),
        .y = common.makeFakeFacts(&.{ 2048, 576 }, .bfloat16, 5),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&GEMM_MODE01_CONTRACT, .metal, &f_glm, .{ .arch = "applegpu_g17d" }));

    // 4. encodeGemmMode01WithPso derives arch from dev.info.archName() and refuses mismatched N/K FnConstants
    var dummy_vt: std.meta.Child(@FieldType(qs.Encoder, "vt")) = undefined;
    var dummy_raw: u8 = 0;
    var dummy_storage: [16]u8 = @splat(0);
    var dev_vt: std.meta.Child(@FieldType(qs.Device, "vt")) = undefined;
    dev_vt.kind = .metal;
    const dummy_dev = makeDummyDevice(&dev_vt, &dummy_raw, "applegpu_g17s");

    const cfg_right = rf_rules.rfConfigFor("applegpu_g17s", .int8, 64, 2048, 256, .default).?;
    const tile_right = tileFromConfig(cfg_right).?;
    const ridx = lookupRowIndex(true, tile_right, false, .bfloat16).?;
    const row = &GEMM_MODE01_TABLE[ridx];
    const bundle = row.bundle;
    const fc_wrong_n = try makeGemmMode01FnConstants(row, 4096, 256, cfg_right);
    const fc_right_n = try makeGemmMode01FnConstants(row, 2048, 256, cfg_right);

    const pso_wrong_n: qs.Pipeline = .{
        .vt = &dummy_vt,
        .raw = &dummy_raw,
        .max_tg_threads = 256,
        .simd_width = 32,
        .static_tg_memory_bytes = 0,
        .math_mode = .mlx_safe,
        .kernel_id = op_contract.kernelId(bundle.fn_name_z),
        .has_fn_consts = true,
        .fn_consts_hash = qs.PipelineCache.hashFnConstants(&fc_wrong_n),
        .fn_consts = &fc_wrong_n,
    };
    const pso_right_n: qs.Pipeline = .{
        .vt = &dummy_vt,
        .raw = &dummy_raw,
        .max_tg_threads = 256,
        .simd_width = 32,
        .static_tg_memory_bytes = 0,
        .math_mode = .mlx_safe,
        .kernel_id = op_contract.kernelId(bundle.fn_name_z),
        .has_fn_consts = true,
        .fn_consts_hash = qs.PipelineCache.hashFnConstants(&fc_right_n),
        .fn_consts = &fc_right_n,
    };

    var graph = qs.ReplayGraph.init(std.testing.allocator);
    defer graph.deinit();
    var enc: qs.Encoder = .{ .vt = &dummy_vt, .raw = null };
    try enc.attachRecorder(&graph);
    defer enc.end();

    const spec: GemmMode01Spec = .{
        .x = makeDummyTensor(0x1000, &dummy_storage, &.{ 64, 256 }, .int8),
        .w = makeDummyTensor(0x2000, &dummy_storage, &.{ 2048, 256 }, .int8),
        .xs = makeDummyTensor(0x3000, &dummy_storage, &.{64}, .float32),
        .ws = makeDummyTensor(0x4000, &dummy_storage, &.{2048}, .float32),
        .y = makeDummyTensor(0x5000, &dummy_storage, &.{ 64, 2048 }, .bfloat16),
    };

    try std.testing.expectError(error.FnConstParamMismatch, encodeGemmMode01WithPso(dummy_dev, &enc, pso_wrong_n, spec));
    _ = try encodeGemmMode01WithPso(dummy_dev, &enc, pso_right_n, spec);

    // 5. Fallback arch derived from dev.info.archName() == "" picks 128x128_sg8 and rejects g17d's 64x128_sg8 PSO
    const fallback_dev = makeDummyDevice(&dev_vt, &dummy_raw, "");
    try std.testing.expectError(error.UnvalidatedDispatch, encodeGemmMode01WithPso(fallback_dev, &enc, pso_right_n, spec));

    // 6. encodeGemmMode01Fc fails closed on empty cache
    var cache = qs.PipelineCache.init(std.testing.allocator);
    defer cache.deinit();
    try std.testing.expectError(error.PipelineNotPrepared, encodeGemmMode01Fc(dummy_dev, &cache, &enc, spec));
}
