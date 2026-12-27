// SPDX-License-Identifier: Apache-2.0
//! Fail-closed runtime contracts and single-table dispatchers for F4-B (`groups/dense_int8/`, 32 live-caller graphs):
//!   1. `DenseFoldExt` (14 plain/split graphs, `WROW=0, FB=256`, `bf16`/`f32`/`sp_f32`)
//!   2. `DenseFoldDet5Dn` (4 `FinalDn` graphs: `64x32`, `64x64`, `64x128`, `128x64`)
//!   3. `DenseNarrowExt` (9 single-input graphs: B256F + RF, `bf16`, `NSG in {2,4}`)
//!   4. `DenseNarrowMulti3` (3 Multi3 graphs: `16x64`, `32x64`, `64x64`, `NSG=4`, `bf16`)
//!   5. `DenseNarrowFused` (2 graphs: `MAX_M=8` [12,288 B SMEM] & `MAX_M=16` [17,664 B SMEM], `bf16 -> bf16`)
//!
//! All tile, split-K, swizzle, 2D-order, `BM/BN/NSG`, scale-layout, grid, and refusal decisions
//! come from the single shared owner `src/dense_ext_rules.zig` called by BOTH v1 and v2.
//! Callers pass only tensors and model-level routing (`FoldRoute`, `NarrowRoute`, or
//! Multi3 split offsets); device architecture is derived from `dev.info.archName()` via
//! `tune.machineKey`, with zero caller-supplied tile/meta/arch overrides or unused env flags
//! (`no_dead_tg`, `pipe`, `xs_blk_major` dropped).
//!
//! All 4 function-constant families bind exclusively through `groups/common/fc_pipeline.zig`
//! (`compileStaticFc`, `compileAndBind`, `bindChecked`).

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const fc_pipeline = @import("fc_pipeline");
pub const ext_rules = @import("dense_rf_rules").ext;
const f4_graphs = @import("f4_ext_graphs.zig");
const rf_dispatch = @import("rf_dispatch.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;
const SIMD_WIDTH: u32 = 32;

pub const FC_IS_BLOCK: u16 = 107;
pub const FC_WS_BM: u16 = 109;

fn makeBundle(comptime prefix: []const u8) qs.KernelBundle {
    return .{
        .fn_name_z = @field(fusion_gen, prefix ++ "_metal_fn"),
        .msl_source = @field(fusion_gen, prefix ++ "_metal_msl"),
        .math_mode = @field(fusion_gen, prefix ++ "_metal_math_mode"),
    };
}

fn ocToRefusalDType(dt: op_contract.DType) ext_rules.refusal.DType {
    return switch (dt) {
        .bfloat16 => .bfloat16,
        .float16 => .float16,
        .float32 => .float32,
        .int8 => .int8,
        .int32 => .int32,
        .uint32 => .uint32,
        else => .other,
    };
}

fn factsToDesc(f: *const op_contract.ArgFacts) ext_rules.refusal.ArrayDesc {
    return .{
        .shape = f.shape[0..f.ndim],
        .dtype = ocToRefusalDType(f.dtype),
    };
}

// ============================================================================
// Comptime ABI slot-invariance proofs across all 31 live-caller F4-B graphs
// ============================================================================

comptime {
    @setEvalBranchQuota(500_000);
    const fext_ref = f4_graphs.g_fext_64x128_bf16.single;
    const det5_ref = f4_graphs.g_fext_128x64_det5_bf16.single;
    const next_ref = f4_graphs.g_next_16x64_sg4_bf16.single;
    const m3_ref = f4_graphs.g_next_16x64_sg4_m3_bf16.single;
    const nfused_ref = f4_graphs.g_nfused_m8_bf16_bf16.single;

    for (f4_graphs.GRAPHS) |entry| {
        const g = entry.graph.single;
        const id = g.id();
        if (std.mem.indexOf(u8, id, "_det5_") != null) {
            for ([_][]const u8{ "x", "w", "xs", "ws", "dn_acc", "dn_keys", "dn_vals", "dn_bloom", "dn_stat", "dn_gate", "y" }) |slot| {
                if (common.bufSlot(g, slot) != common.bufSlot(det5_ref, slot)) @compileError("FoldDet5 slot mismatch: " ++ id ++ "." ++ slot);
            }
            if (common.paramsSlot(g) != common.paramsSlot(det5_ref)) @compileError("FoldDet5 params slot mismatch: " ++ id);
        } else if (std.mem.startsWith(u8, id, "dense_fext_")) {
            for ([_][]const u8{ "x", "w", "xs", "ws" }) |slot| {
                if (common.bufSlot(g, slot) != common.bufSlot(fext_ref, slot)) @compileError("FoldExt slot mismatch: " ++ id ++ "." ++ slot);
            }
            const out_name: []const u8 = if (std.mem.endsWith(u8, id, "_sp_f32")) "part" else "y";
            if (common.bufSlot(g, out_name) != common.bufSlot(fext_ref, "y")) @compileError("FoldExt output slot mismatch: " ++ id);
            if (common.paramsSlot(g) != common.paramsSlot(fext_ref)) @compileError("FoldExt params slot mismatch: " ++ id);
        } else if (std.mem.indexOf(u8, id, "_m3_") != null) {
            for ([_][]const u8{ "xq0", "xs0", "xq1", "xs1", "xq2", "xs2", "wq", "ws", "y" }) |slot| {
                if (common.bufSlot(g, slot) != common.bufSlot(m3_ref, slot)) @compileError("NarrowM3 slot mismatch: " ++ id ++ "." ++ slot);
            }
            if (common.paramsSlot(g) != common.paramsSlot(m3_ref)) @compileError("NarrowM3 params slot mismatch: " ++ id);
        } else if (std.mem.startsWith(u8, id, "dense_narrow_ext_")) {
            for ([_][]const u8{ "xq", "wq", "xs", "ws", "y" }) |slot| {
                if (common.bufSlot(g, slot) != common.bufSlot(next_ref, slot)) @compileError("NarrowExt slot mismatch: " ++ id ++ "." ++ slot);
            }
            if (common.paramsSlot(g) != common.paramsSlot(next_ref)) @compileError("NarrowExt params slot mismatch: " ++ id);
        } else if (std.mem.startsWith(u8, id, "dense_narrow_fused_")) {
            for ([_][]const u8{ "x", "wq", "ws", "y" }) |slot| {
                if (common.bufSlot(g, slot) != common.bufSlot(nfused_ref, slot)) @compileError("NarrowFused slot mismatch: " ++ id ++ "." ++ slot);
            }
            if (common.paramsSlot(g) != common.paramsSlot(nfused_ref)) @compileError("NarrowFused params slot mismatch: " ++ id);
        } else {
            @compileError("unclassified F4-B graph: " ++ id);
        }
    }
}

// ============================================================================
// 1. DenseFoldExt (14 graphs: WROW=0, FB=256, plain bf16/f32 + split-K f32)
// ============================================================================

pub const FoldExtTile = enum(u8) {
    t32x32_sg4,
    t32x64_sg4,
    t64x32_sg4,
    t64x64_sg4,
    t64x128_sg8,
    t128x64_sg8,
    t256x64_sg8,
};

pub fn foldTileFromConfig(cfg: ext_rules.tune.Config) ?FoldExtTile {
    if (cfg.mode != 2 or cfg.fold != 1 or cfg.fb != 256 or cfg.wrow) return null;
    if (cfg.bm == 32 and cfg.bn == 32 and cfg.nsg == 4) return .t32x32_sg4;
    if (cfg.bm == 32 and cfg.bn == 64 and cfg.nsg == 4) return .t32x64_sg4;
    if (cfg.bm == 64 and cfg.bn == 32 and cfg.nsg == 4) return .t64x32_sg4;
    if (cfg.bm == 64 and cfg.bn == 64 and cfg.nsg == 4) return .t64x64_sg4;
    if (cfg.bm == 64 and cfg.bn == 128 and cfg.nsg == 8) return .t64x128_sg8;
    if (cfg.bm == 128 and cfg.bn == 64 and cfg.nsg == 8) return .t128x64_sg8;
    if (cfg.bm == 256 and cfg.bn == 64 and cfg.nsg == 8) return .t256x64_sg8;
    return null;
}

pub const FoldExtRow = struct {
    tile: FoldExtTile,
    split_gt1: bool,
    out_dt: op_contract.DType,
    bm: u32,
    bn: u32,
    nsg: u32,
    bundle: qs.KernelBundle,
};

pub const FOLD_EXT_TABLE = [_]FoldExtRow{
    .{ .tile = .t32x32_sg4, .split_gt1 = false, .out_dt = .bfloat16, .bm = 32, .bn = 32, .nsg = 4, .bundle = makeBundle("dense_fext_32x32_bf16") },
    .{ .tile = .t32x32_sg4, .split_gt1 = true, .out_dt = .float32, .bm = 32, .bn = 32, .nsg = 4, .bundle = makeBundle("dense_fext_32x32_sp_f32") },
    .{ .tile = .t32x64_sg4, .split_gt1 = true, .out_dt = .float32, .bm = 32, .bn = 64, .nsg = 4, .bundle = makeBundle("dense_fext_32x64_sp_f32") },
    .{ .tile = .t64x32_sg4, .split_gt1 = false, .out_dt = .bfloat16, .bm = 64, .bn = 32, .nsg = 4, .bundle = makeBundle("dense_fext_64x32_bf16") },
    .{ .tile = .t64x32_sg4, .split_gt1 = true, .out_dt = .float32, .bm = 64, .bn = 32, .nsg = 4, .bundle = makeBundle("dense_fext_64x32_sp_f32") },
    .{ .tile = .t64x64_sg4, .split_gt1 = false, .out_dt = .bfloat16, .bm = 64, .bn = 64, .nsg = 4, .bundle = makeBundle("dense_fext_64x64_bf16") },
    .{ .tile = .t64x64_sg4, .split_gt1 = true, .out_dt = .float32, .bm = 64, .bn = 64, .nsg = 4, .bundle = makeBundle("dense_fext_64x64_sp_f32") },
    .{ .tile = .t64x128_sg8, .split_gt1 = false, .out_dt = .bfloat16, .bm = 64, .bn = 128, .nsg = 8, .bundle = makeBundle("dense_fext_64x128_bf16") },
    .{ .tile = .t64x128_sg8, .split_gt1 = false, .out_dt = .float32, .bm = 64, .bn = 128, .nsg = 8, .bundle = makeBundle("dense_fext_64x128_f32") },
    .{ .tile = .t128x64_sg8, .split_gt1 = false, .out_dt = .bfloat16, .bm = 128, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_fext_128x64_bf16") },
    .{ .tile = .t128x64_sg8, .split_gt1 = false, .out_dt = .float32, .bm = 128, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_fext_128x64_f32") },
    .{ .tile = .t128x64_sg8, .split_gt1 = true, .out_dt = .float32, .bm = 128, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_fext_128x64_sp_f32") },
    .{ .tile = .t256x64_sg8, .split_gt1 = false, .out_dt = .bfloat16, .bm = 256, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_fext_256x64_bf16") },
    .{ .tile = .t256x64_sg8, .split_gt1 = false, .out_dt = .float32, .bm = 256, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_fext_256x64_f32") },
};

const FOLD_EXT_KERNELS = blk: {
    var ks: [FOLD_EXT_TABLE.len][:0]const u8 = undefined;
    for (FOLD_EXT_TABLE, 0..) |r, i| ks[i] = r.bundle.fn_name_z;
    break :blk ks;
};

pub const FoldExtArg = enum { x, w, xs, ws, y };

/// Model-level routing + device-derived architecture context for `FOLD_EXT_CONTRACT` and `FOLD_DET5_CONTRACT`.
pub const FoldRouteMeta = struct {
    route: ext_rules.FoldRoute = .block_rows,
    arch: []const u8,
};

pub const FoldExtDims = struct {
    m: u32,
    n: u32,
    k: u32,
    cfg: ext_rules.tune.Config,
    row_idx: usize,
};

pub const FoldExtSpec = struct {
    x: qs.Tensor,
    w: qs.Tensor,
    xs: qs.Tensor,
    ws: qs.Tensor,
    y: qs.Tensor,
    route: ext_rules.FoldRoute = .block_rows,
};

pub fn lookupFoldExtRowIndex(tile: FoldExtTile, split_gt1: bool, out_dt: op_contract.DType) ?usize {
    for (FOLD_EXT_TABLE, 0..) |row, i| {
        if (row.tile == tile and row.split_gt1 == split_gt1 and row.out_dt == out_dt) return i;
    }
    return null;
}

fn validateFoldExt(
    facts: *const op_contract.Facts(FoldExtArg),
    rm: FoldRouteMeta,
) op_contract.Error!op_contract.Need(FoldExtArg, FoldExtDims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const wf = facts.get(.w) orelse return error.InvalidShape;
    const xsf = facts.get(.xs) orelse return error.InvalidShape;
    const wsf = facts.get(.ws) orelse return error.InvalidShape;
    const yf = facts.get(.y) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n = try op_contract.checkedPosDimU32(wf.shape[0]);
    const cfg = ext_rules.foldConfigFor(rm.arch, @intCast(m), @intCast(n), @intCast(k), rm.route);

    if (ext_rules.refusal.refusalBlock(
        ext_rules.toBlockRefusalConfig(cfg),
        factsToDesc(&xf),
        factsToDesc(&wf),
        factsToDesc(&xsf),
        factsToDesc(&wsf),
        ocToRefusalDType(yf.dtype),
        false,
    ) != null) return error.InvalidShape;

    const split: u32 = @intCast(cfg.split);
    const split_gt1 = split > 1;
    const expected_y_m = try op_contract.checkedMulU64(m, split);
    if (expected_y_m > std.math.maxInt(i32)) return error.InvalidShape;
    if (yf.shape[0] != @as(i32, @intCast(expected_y_m)) or yf.shape[1] != wf.shape[0]) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(xsf, 4) or
        !op_contract.isByteOffsetAligned(wsf, 4) or
        !op_contract.isByteOffsetAligned(yf, yf.dtype.byteSize()))
    {
        return error.InvalidShape;
    }

    const tile = foldTileFromConfig(cfg) orelse return error.InvalidShape;
    const ridx = lookupFoldExtRowIndex(tile, split_gt1, yf.dtype) orelse return error.InvalidDType;
    const nb = k / 256;

    return .{
        .dims = .{ .m = m, .n = n, .k = k, .cfg = cfg, .row_idx = ridx },
        .elems = .init(.{
            .x = try op_contract.checkedMulU64(m, k),
            .w = try op_contract.checkedMulU64(n, k),
            .xs = try op_contract.checkedMulU64(nb, m),
            .ws = try op_contract.checkedMulU64(nb, n),
            .y = try op_contract.checkedMulU64(expected_y_m, n),
        }),
    };
}

const BF16_OR_F32 = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32 });

pub const FOLD_EXT_CONTRACT: op_contract.OpContract(FoldExtArg, common.Route, FoldRouteMeta, FoldExtDims) = .{
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xs = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ws = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = BF16_OR_F32, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .index = .init(.{ .metal = .{ .width = .i64, .counts = .elements } }),
    .kernels = .init(.{ .metal = &FOLD_EXT_KERNELS }),
    .dims = validateFoldExt,
};

pub fn makeFoldExtFnConstants(n_dim: u32, k_dim: u32, cfg: ext_rules.tune.Config) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putInt32(rf_dispatch.FC_K, @intCast(k_dim));
    try fc.putInt32(rf_dispatch.FC_N, @intCast(n_dim));
    try fc.putInt32(rf_dispatch.FC_SWZ, @intCast(cfg.swz));
    try fc.putBool(rf_dispatch.FC_ORDER2D, cfg.two);
    try fc.putInt32(rf_dispatch.FC_SPLIT, @intCast(cfg.split));
    return fc;
}

pub fn prewarmFoldExt(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    out_dt: op_contract.DType,
    m_dim: u32,
    n_dim: u32,
    k_dim: u32,
    route: ext_rules.FoldRoute,
) common.DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (m_dim == 0 or n_dim == 0 or k_dim < 256 or (k_dim % 256) != 0 or k_dim > rf_dispatch.MAX_K) return error.InvalidShape;
    const cfg = ext_rules.foldConfigFor(dev.info.archName(), @intCast(m_dim), @intCast(n_dim), @intCast(k_dim), route);
    const split: u32 = @intCast(cfg.split);
    if (split < 1 or split > 16 or (k_dim % split) != 0 or ((k_dim / split) % 256) != 0) return error.InvalidShape;
    const tile = foldTileFromConfig(cfg) orelse return error.InvalidShape;
    const eff_out: op_contract.DType = if (split > 1) .float32 else out_dt;
    const ridx = lookupFoldExtRowIndex(tile, split > 1, eff_out) orelse return error.InvalidDType;
    const row = &FOLD_EXT_TABLE[ridx];
    const fc = try makeFoldExtFnConstants(n_dim, k_dim, cfg);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, row.bundle, &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < row.nsg * SIMD_WIDTH) return error.OccupancyFloorFailed;
    return pso;
}

fn emitFoldExtArgsAndLaunch(
    enc: *qs.Encoder,
    ticket: op_contract.DispatchTicket,
    row: *const FoldExtRow,
    pso: qs.Pipeline,
    dims: FoldExtDims,
    spec: FoldExtSpec,
) common.DispatchError!common.DispatchResult {
    const tg_threads = row.nsg * SIMD_WIDTH;
    const p: f4_graphs.MParams = .{ .m_rows = dims.m };
    const split: u32 = @intCast(dims.cfg.split);
    const tgs = ext_rules.sliceThreadgroups(dims.cfg, dims.m, dims.n) * split;
    const grid: [3]u32 = .{ tgs, 1, 1 };
    const tg: [3]u32 = .{ tg_threads, 1, 1 };
    const root = f4_graphs.g_fext_64x128_bf16.single;

    try enc.setTensorReadOnly(spec.x, comptime common.bufSlot(root, "x"));
    try enc.setTensorReadOnly(spec.w, comptime common.bufSlot(root, "w"));
    try enc.setTensorReadOnly(spec.xs, comptime common.bufSlot(root, "xs"));
    try enc.setTensorReadOnly(spec.ws, comptime common.bufSlot(root, "ws"));
    try enc.setTensor(spec.y, comptime common.bufSlot(root, "y"));
    try enc.setValue(f4_graphs.MParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(row.bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = 16 * (row.bm + row.bn) * 4 },
    };
}

pub fn encodeFoldExtWithPso(dev: qs.Device, enc: *qs.Encoder, pso: qs.Pipeline, spec: FoldExtSpec) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(FoldExtArg) = .init(.{
        .x = spec.x.facts(),
        .w = spec.w.facts(),
        .xs = spec.xs.facts(),
        .ws = spec.ws.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&FOLD_EXT_CONTRACT, .metal, &facts, .{ .route = spec.route, .arch = dev.info.archName() });
    const row = &FOLD_EXT_TABLE[v.dims.row_idx];
    const fc = try makeFoldExtFnConstants(v.dims.n, v.dims.k, v.dims.cfg);
    try fc_pipeline.bindChecked(enc, v.ticket(), row.bundle, pso, &fc, row.nsg * SIMD_WIDTH);
    return emitFoldExtArgsAndLaunch(enc, v.ticket(), row, pso, v.dims, spec);
}

pub fn encodeFoldExtFc(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: FoldExtSpec) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(FoldExtArg) = .init(.{
        .x = spec.x.facts(),
        .w = spec.w.facts(),
        .xs = spec.xs.facts(),
        .ws = spec.ws.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&FOLD_EXT_CONTRACT, .metal, &facts, .{ .route = spec.route, .arch = dev.info.archName() });
    const row = &FOLD_EXT_TABLE[v.dims.row_idx];
    const fc = try makeFoldExtFnConstants(v.dims.n, v.dims.k, v.dims.cfg);
    const pso = try cache.requireBundleFc(dev, row.bundle, &fc);
    try fc_pipeline.bindChecked(enc, v.ticket(), row.bundle, pso, &fc, row.nsg * SIMD_WIDTH);
    return emitFoldExtArgsAndLaunch(enc, v.ticket(), row, pso, v.dims, spec);
}

pub fn encodeFoldExt(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: FoldExtSpec) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(FoldExtArg) = .init(.{
        .x = spec.x.facts(),
        .w = spec.w.facts(),
        .xs = spec.xs.facts(),
        .ws = spec.ws.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&FOLD_EXT_CONTRACT, .metal, &facts, .{ .route = spec.route, .arch = dev.info.archName() });
    const row = &FOLD_EXT_TABLE[v.dims.row_idx];
    const fc = try makeFoldExtFnConstants(v.dims.n, v.dims.k, v.dims.cfg);
    const pso = try fc_pipeline.compileAndBind(dev, cache, enc, v.ticket(), row.bundle, &fc, row.nsg * SIMD_WIDTH);
    return emitFoldExtArgsAndLaunch(enc, v.ticket(), row, pso, v.dims, spec);
}

// ============================================================================
// 2. DenseFoldDet5Dn (`FinalDn`, 4 graphs: 64x32, 64x64, 64x128, 128x64)
// ============================================================================

pub const FoldDet5Row = struct {
    tile: FoldExtTile,
    bm: u32,
    bn: u32,
    nsg: u32,
    bundle: qs.KernelBundle,
};

pub const FOLD_DET5_TABLE = [_]FoldDet5Row{
    .{ .tile = .t64x32_sg4, .bm = 64, .bn = 32, .nsg = 4, .bundle = makeBundle("dense_fext_64x32_det5_bf16") },
    .{ .tile = .t64x64_sg4, .bm = 64, .bn = 64, .nsg = 4, .bundle = makeBundle("dense_fext_64x64_det5_bf16") },
    .{ .tile = .t64x128_sg8, .bm = 64, .bn = 128, .nsg = 8, .bundle = makeBundle("dense_fext_64x128_det5_bf16") },
    .{ .tile = .t128x64_sg8, .bm = 128, .bn = 64, .nsg = 8, .bundle = makeBundle("dense_fext_128x64_det5_bf16") },
};

const FOLD_DET5_KERNELS = blk: {
    var ks: [FOLD_DET5_TABLE.len][:0]const u8 = undefined;
    for (FOLD_DET5_TABLE, 0..) |r, i| ks[i] = r.bundle.fn_name_z;
    break :blk ks;
};

pub const FoldDet5Arg = enum { x, w, xs, ws, dn_acc, dn_keys, dn_vals, dn_bloom, dn_stat, dn_gate, y };

pub const FoldDet5Spec = struct {
    x: qs.Tensor,
    w: qs.Tensor,
    xs: qs.Tensor,
    ws: qs.Tensor,
    dn_acc: qs.Tensor,
    dn_keys: qs.Tensor,
    dn_vals: qs.Tensor,
    dn_bloom: qs.Tensor,
    dn_stat: qs.Tensor,
    dn_gate: qs.Tensor,
    y: qs.Tensor,
    route: ext_rules.FoldRoute = .block_rows,
};

pub fn lookupFoldDet5RowIndex(tile: FoldExtTile) ?usize {
    for (FOLD_DET5_TABLE, 0..) |row, i| {
        if (row.tile == tile) return i;
    }
    return null;
}

fn validateFoldDet5(
    facts: *const op_contract.Facts(FoldDet5Arg),
    rm: FoldRouteMeta,
) op_contract.Error!op_contract.Need(FoldDet5Arg, FoldExtDims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const wf = facts.get(.w) orelse return error.InvalidShape;
    const xsf = facts.get(.xs) orelse return error.InvalidShape;
    const wsf = facts.get(.ws) orelse return error.InvalidShape;
    const accf = facts.get(.dn_acc) orelse return error.InvalidShape;
    const keyf = facts.get(.dn_keys) orelse return error.InvalidShape;
    const valf = facts.get(.dn_vals) orelse return error.InvalidShape;
    const bloomf = facts.get(.dn_bloom) orelse return error.InvalidShape;
    const statf = facts.get(.dn_stat) orelse return error.InvalidShape;
    const gatef = facts.get(.dn_gate) orelse return error.InvalidShape;
    const yf = facts.get(.y) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n = try op_contract.checkedPosDimU32(wf.shape[0]);
    const cfg = ext_rules.foldConfigFor(rm.arch, @intCast(m), @intCast(n), @intCast(k), rm.route);

    if (ext_rules.refusal.refusalFinalDn(
        ext_rules.toBlockRefusalConfig(cfg),
        factsToDesc(&xf),
        factsToDesc(&wf),
        factsToDesc(&xsf),
        factsToDesc(&wsf),
        factsToDesc(&accf),
        factsToDesc(&keyf),
        factsToDesc(&valf),
        factsToDesc(&bloomf),
        factsToDesc(&statf),
        factsToDesc(&gatef),
        ocToRefusalDType(yf.dtype),
        false,
    ) != null) return error.InvalidShape;

    if (yf.shape[0] != xf.shape[0] or yf.shape[1] != wf.shape[0]) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(xsf, 4) or
        !op_contract.isByteOffsetAligned(wsf, 4) or
        !op_contract.isByteOffsetAligned(accf, 4) or
        !op_contract.isByteOffsetAligned(keyf, 4) or
        !op_contract.isByteOffsetAligned(valf, 4) or
        !op_contract.isByteOffsetAligned(bloomf, 4) or
        !op_contract.isByteOffsetAligned(statf, 4) or
        !op_contract.isByteOffsetAligned(gatef, 2) or
        !op_contract.isByteOffsetAligned(yf, 2))
    {
        return error.InvalidShape;
    }

    const tile = foldTileFromConfig(cfg) orelse return error.InvalidShape;
    const ridx = lookupFoldDet5RowIndex(tile) orelse return error.InvalidShape;

    return .{
        .dims = .{ .m = m, .n = n, .k = k, .cfg = cfg, .row_idx = ridx },
        .elems = .init(.{
            .x = try op_contract.checkedMulU64(m, k),
            .w = try op_contract.checkedMulU64(n, k),
            .xs = try op_contract.checkedMulU64(2, m),
            .ws = 2 * 2048,
            .dn_acc = try op_contract.checkedMulU64(m, n),
            .dn_keys = 524288,
            .dn_vals = 524288,
            .dn_bloom = 4096,
            .dn_stat = 1,
            .dn_gate = m,
            .y = try op_contract.checkedMulU64(m, n),
        }),
    };
}

pub const FOLD_DET5_CONTRACT: op_contract.OpContract(FoldDet5Arg, common.Route, FoldRouteMeta, FoldExtDims) = .{
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xs = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ws = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .dn_acc = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .dn_keys = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .dn_vals = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .dn_bloom = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .dn_stat = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .dn_gate = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .index = .init(.{ .metal = .{ .width = .i64, .counts = .elements } }),
    .kernels = .init(.{ .metal = &FOLD_DET5_KERNELS }),
    .dims = validateFoldDet5,
};

pub fn prewarmFoldDet5(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    m_dim: u32,
    route: ext_rules.FoldRoute,
) common.DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (m_dim == 0 or m_dim > 1_048_576) return error.InvalidShape;
    const cfg = ext_rules.foldConfigFor(dev.info.archName(), @intCast(m_dim), 2048, 512, route);
    if (cfg.split != 1) return error.InvalidShape;
    const tile = foldTileFromConfig(cfg) orelse return error.InvalidShape;
    const ridx = lookupFoldDet5RowIndex(tile) orelse return error.InvalidShape;
    const row = &FOLD_DET5_TABLE[ridx];
    const fc = try makeFoldExtFnConstants(2048, 512, cfg);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, row.bundle, &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < row.nsg * SIMD_WIDTH) return error.OccupancyFloorFailed;
    return pso;
}

fn emitFoldDet5ArgsAndLaunch(
    enc: *qs.Encoder,
    ticket: op_contract.DispatchTicket,
    row: *const FoldDet5Row,
    pso: qs.Pipeline,
    dims: FoldExtDims,
    spec: FoldDet5Spec,
) common.DispatchError!common.DispatchResult {
    const tg_threads = row.nsg * SIMD_WIDTH;
    const p: f4_graphs.MParams = .{ .m_rows = dims.m };
    const tgs = ext_rules.sliceThreadgroups(dims.cfg, dims.m, dims.n);
    const grid: [3]u32 = .{ tgs, 1, 1 };
    const tg: [3]u32 = .{ tg_threads, 1, 1 };
    const root = f4_graphs.g_fext_128x64_det5_bf16.single;

    try enc.setTensorReadOnly(spec.x, comptime common.bufSlot(root, "x"));
    try enc.setTensorReadOnly(spec.w, comptime common.bufSlot(root, "w"));
    try enc.setTensorReadOnly(spec.xs, comptime common.bufSlot(root, "xs"));
    try enc.setTensorReadOnly(spec.ws, comptime common.bufSlot(root, "ws"));
    try enc.setTensorReadOnly(spec.dn_acc, comptime common.bufSlot(root, "dn_acc"));
    try enc.setTensorReadOnly(spec.dn_keys, comptime common.bufSlot(root, "dn_keys"));
    try enc.setTensorReadOnly(spec.dn_vals, comptime common.bufSlot(root, "dn_vals"));
    try enc.setTensorReadOnly(spec.dn_bloom, comptime common.bufSlot(root, "dn_bloom"));
    try enc.setTensorReadOnly(spec.dn_stat, comptime common.bufSlot(root, "dn_stat"));
    try enc.setTensorReadOnly(spec.dn_gate, comptime common.bufSlot(root, "dn_gate"));
    try enc.setTensor(spec.y, comptime common.bufSlot(root, "y"));
    try enc.setValue(f4_graphs.MParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(row.bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = 16 * (row.bm + row.bn) * 4 },
    };
}

pub fn encodeFoldDet5WithPso(dev: qs.Device, enc: *qs.Encoder, pso: qs.Pipeline, spec: FoldDet5Spec) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(FoldDet5Arg) = .init(.{
        .x = spec.x.facts(),
        .w = spec.w.facts(),
        .xs = spec.xs.facts(),
        .ws = spec.ws.facts(),
        .dn_acc = spec.dn_acc.facts(),
        .dn_keys = spec.dn_keys.facts(),
        .dn_vals = spec.dn_vals.facts(),
        .dn_bloom = spec.dn_bloom.facts(),
        .dn_stat = spec.dn_stat.facts(),
        .dn_gate = spec.dn_gate.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&FOLD_DET5_CONTRACT, .metal, &facts, .{ .route = spec.route, .arch = dev.info.archName() });
    const row = &FOLD_DET5_TABLE[v.dims.row_idx];
    const fc = try makeFoldExtFnConstants(v.dims.n, v.dims.k, v.dims.cfg);
    try fc_pipeline.bindChecked(enc, v.ticket(), row.bundle, pso, &fc, row.nsg * SIMD_WIDTH);
    return emitFoldDet5ArgsAndLaunch(enc, v.ticket(), row, pso, v.dims, spec);
}

pub fn encodeFoldDet5Fc(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: FoldDet5Spec) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(FoldDet5Arg) = .init(.{
        .x = spec.x.facts(),
        .w = spec.w.facts(),
        .xs = spec.xs.facts(),
        .ws = spec.ws.facts(),
        .dn_acc = spec.dn_acc.facts(),
        .dn_keys = spec.dn_keys.facts(),
        .dn_vals = spec.dn_vals.facts(),
        .dn_bloom = spec.dn_bloom.facts(),
        .dn_stat = spec.dn_stat.facts(),
        .dn_gate = spec.dn_gate.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&FOLD_DET5_CONTRACT, .metal, &facts, .{ .route = spec.route, .arch = dev.info.archName() });
    const row = &FOLD_DET5_TABLE[v.dims.row_idx];
    const fc = try makeFoldExtFnConstants(v.dims.n, v.dims.k, v.dims.cfg);
    const pso = try cache.requireBundleFc(dev, row.bundle, &fc);
    try fc_pipeline.bindChecked(enc, v.ticket(), row.bundle, pso, &fc, row.nsg * SIMD_WIDTH);
    return emitFoldDet5ArgsAndLaunch(enc, v.ticket(), row, pso, v.dims, spec);
}

pub fn encodeFoldDet5(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: FoldDet5Spec) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(FoldDet5Arg) = .init(.{
        .x = spec.x.facts(),
        .w = spec.w.facts(),
        .xs = spec.xs.facts(),
        .ws = spec.ws.facts(),
        .dn_acc = spec.dn_acc.facts(),
        .dn_keys = spec.dn_keys.facts(),
        .dn_vals = spec.dn_vals.facts(),
        .dn_bloom = spec.dn_bloom.facts(),
        .dn_stat = spec.dn_stat.facts(),
        .dn_gate = spec.dn_gate.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&FOLD_DET5_CONTRACT, .metal, &facts, .{ .route = spec.route, .arch = dev.info.archName() });
    const row = &FOLD_DET5_TABLE[v.dims.row_idx];
    const fc = try makeFoldExtFnConstants(v.dims.n, v.dims.k, v.dims.cfg);
    const pso = try fc_pipeline.compileAndBind(dev, cache, enc, v.ticket(), row.bundle, &fc, row.nsg * SIMD_WIDTH);
    return emitFoldDet5ArgsAndLaunch(enc, v.ticket(), row, pso, v.dims, spec);
}

// ============================================================================
// 3. DenseNarrowExt (9 single-input graphs: B256F + RF, bf16)
// ============================================================================

pub const NarrowExtRow = struct {
    bm: u32,
    bn: u32,
    nsg: u32,
    bundle: qs.KernelBundle,
};

pub const NARROW_EXT_TABLE = [_]NarrowExtRow{
    .{ .bm = 16, .bn = 32, .nsg = 4, .bundle = makeBundle("dense_narrow_ext_16x32_sg4_bf16") },
    .{ .bm = 16, .bn = 64, .nsg = 4, .bundle = makeBundle("dense_narrow_ext_16x64_sg4_bf16") },
    .{ .bm = 16, .bn = 128, .nsg = 2, .bundle = makeBundle("dense_narrow_ext_16x128_sg2_bf16") },
    .{ .bm = 32, .bn = 32, .nsg = 2, .bundle = makeBundle("dense_narrow_ext_32x32_sg2_bf16") },
    .{ .bm = 32, .bn = 64, .nsg = 4, .bundle = makeBundle("dense_narrow_ext_32x64_sg4_bf16") },
    .{ .bm = 32, .bn = 128, .nsg = 2, .bundle = makeBundle("dense_narrow_ext_32x128_sg2_bf16") },
    .{ .bm = 64, .bn = 32, .nsg = 2, .bundle = makeBundle("dense_narrow_ext_64x32_sg2_bf16") },
    .{ .bm = 64, .bn = 64, .nsg = 4, .bundle = makeBundle("dense_narrow_ext_64x64_sg4_bf16") },
    .{ .bm = 64, .bn = 128, .nsg = 4, .bundle = makeBundle("dense_narrow_ext_64x128_sg4_bf16") },
};

const NARROW_EXT_KERNELS = blk: {
    var ks: [NARROW_EXT_TABLE.len][:0]const u8 = undefined;
    for (NARROW_EXT_TABLE, 0..) |r, i| ks[i] = r.bundle.fn_name_z;
    break :blk ks;
};

pub const NarrowExtArg = enum { xq, wq, xs, ws, y };

pub const NarrowExtDims = struct {
    m: u32,
    n: u32,
    k: u32,
    sched: ext_rules.NarrowSchedule,
    is_block: bool,
    row_idx: usize,
};

pub const NarrowExtSpec = struct {
    xq: qs.Tensor,
    wq: qs.Tensor,
    xs: qs.Tensor,
    ws: qs.Tensor,
    y: qs.Tensor,
    route: ext_rules.NarrowRoute = .default,
};

pub fn lookupNarrowExtRowIndex(bm: u32, bn: u32, eff_nsg: u32) ?usize {
    for (NARROW_EXT_TABLE, 0..) |row, i| {
        if (row.bm == bm and row.bn == bn and row.nsg == eff_nsg) return i;
    }
    return null;
}

fn validateNarrowExt(
    facts: *const op_contract.Facts(NarrowExtArg),
    route: ext_rules.NarrowRoute,
) op_contract.Error!op_contract.Need(NarrowExtArg, NarrowExtDims) {
    const xqf = facts.get(.xq) orelse return error.InvalidShape;
    const wqf = facts.get(.wq) orelse return error.InvalidShape;
    const xsf = facts.get(.xs) orelse return error.InvalidShape;
    const wsf = facts.get(.ws) orelse return error.InvalidShape;
    const yf = facts.get(.y) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xqf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xqf.shape[1]);
    const n = try op_contract.checkedPosDimU32(wqf.shape[0]);
    const sched = ext_rules.narrowConfigFor(m, n, route) orelse return error.InvalidShape;

    if (sched.ws_blk_major) {
        if (ext_rules.refusal.refusalGemmI8NarrowB256F(
            factsToDesc(&xqf),
            factsToDesc(&xsf),
            factsToDesc(&wqf),
            factsToDesc(&wsf),
            ocToRefusalDType(yf.dtype),
            @intCast(sched.bn),
            @intCast(sched.nsg),
            false,
        ) != null) return error.InvalidShape;
    } else {
        if (ext_rules.refusal.refusalGemmI8NarrowWithOpts(
            factsToDesc(&xqf),
            factsToDesc(&xsf),
            factsToDesc(&wqf),
            factsToDesc(&wsf),
            ocToRefusalDType(yf.dtype),
            @intCast(sched.bn),
            @intCast(sched.nsg),
        ) != null) return error.InvalidShape;
    }

    if (yf.shape[0] != xqf.shape[0] or yf.shape[1] != wqf.shape[0]) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(xsf, 4) or
        !op_contract.isByteOffsetAligned(wsf, 4) or
        !op_contract.isByteOffsetAligned(yf, 2))
    {
        return error.InvalidShape;
    }

    const ridx = lookupNarrowExtRowIndex(sched.bm, sched.bn, sched.eff_nsg) orelse return error.InvalidShape;
    const is_block = (xsf.ndim == 2);
    const nb = k / 256;

    return .{
        .dims = .{ .m = m, .n = n, .k = k, .sched = sched, .is_block = is_block, .row_idx = ridx },
        .elems = .init(.{
            .xq = try op_contract.checkedMulU64(m, k),
            .wq = try op_contract.checkedMulU64(n, k),
            .xs = if (is_block) try op_contract.checkedMulU64(m, nb) else m,
            .ws = if (is_block) try op_contract.checkedMulU64(n, nb) else n,
            .y = try op_contract.checkedMulU64(m, n),
        }),
    };
}

pub const NARROW_EXT_CONTRACT: op_contract.OpContract(NarrowExtArg, common.Route, ext_rules.NarrowRoute, NarrowExtDims) = .{
    .args = .init(.{
        .xq = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .wq = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xs = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ws = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .index = .init(.{ .metal = .{ .width = .i64, .counts = .elements } }),
    .kernels = .init(.{ .metal = &NARROW_EXT_KERNELS }),
    .dims = validateNarrowExt,
};

pub fn makeNarrowExtFnConstants(is_block: bool, ws_bm: bool) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putBool(FC_IS_BLOCK, is_block);
    try fc.putBool(FC_WS_BM, ws_bm);
    return fc;
}

pub fn prewarmNarrowExt(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    m_dim: u32,
    n_dim: u32,
    is_block: bool,
    route: ext_rules.NarrowRoute,
) common.DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const sched = ext_rules.narrowConfigFor(m_dim, n_dim, route) orelse return error.InvalidShape;
    if (!is_block and sched.ws_blk_major) return error.InvalidShape;
    const ridx = lookupNarrowExtRowIndex(sched.bm, sched.bn, sched.eff_nsg) orelse return error.InvalidShape;
    const row = &NARROW_EXT_TABLE[ridx];
    const fc = try makeNarrowExtFnConstants(is_block, sched.ws_blk_major);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, row.bundle, &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < row.nsg * SIMD_WIDTH) return error.OccupancyFloorFailed;
    return pso;
}

fn emitNarrowExtArgsAndLaunch(
    enc: *qs.Encoder,
    ticket: op_contract.DispatchTicket,
    row: *const NarrowExtRow,
    pso: qs.Pipeline,
    dims: NarrowExtDims,
    spec: NarrowExtSpec,
) common.DispatchError!common.DispatchResult {
    const tg_threads = row.nsg * SIMD_WIDTH;
    const tgs: u32 = @intCast(ext_rules.narrowGridTgs(dims.sched, dims.m, dims.n));
    const grid: [3]u32 = .{ tgs, 1, 1 };
    const tg: [3]u32 = .{ tg_threads, 1, 1 };
    const p: f4_graphs.MnkParams = .{ .m_rows = dims.m, .n_cols = dims.n, .k_dim = dims.k };
    const root = f4_graphs.g_next_16x64_sg4_bf16.single;

    try enc.setTensorReadOnly(spec.xq, comptime common.bufSlot(root, "xq"));
    try enc.setTensorReadOnly(spec.wq, comptime common.bufSlot(root, "wq"));
    try enc.setTensorReadOnly(spec.xs, comptime common.bufSlot(root, "xs"));
    try enc.setTensorReadOnly(spec.ws, comptime common.bufSlot(root, "ws"));
    try enc.setTensor(spec.y, comptime common.bufSlot(root, "y"));
    try enc.setValue(f4_graphs.MnkParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(row.bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = if (row.bm == 16) (row.nsg - 1) * 16 * row.bn * 4 else 0,
        },
    };
}

pub fn encodeNarrowExtWithPso(enc: *qs.Encoder, pso: qs.Pipeline, spec: NarrowExtSpec) common.DispatchError!common.DispatchResult {
    const facts: op_contract.Facts(NarrowExtArg) = .init(.{
        .xq = spec.xq.facts(),
        .wq = spec.wq.facts(),
        .xs = spec.xs.facts(),
        .ws = spec.ws.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&NARROW_EXT_CONTRACT, .metal, &facts, spec.route);
    const row = &NARROW_EXT_TABLE[v.dims.row_idx];
    const fc = try makeNarrowExtFnConstants(v.dims.is_block, v.dims.sched.ws_blk_major);
    try fc_pipeline.bindChecked(enc, v.ticket(), row.bundle, pso, &fc, row.nsg * SIMD_WIDTH);
    return emitNarrowExtArgsAndLaunch(enc, v.ticket(), row, pso, v.dims, spec);
}

pub fn encodeNarrowExtFc(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: NarrowExtSpec) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(NarrowExtArg) = .init(.{
        .xq = spec.xq.facts(),
        .wq = spec.wq.facts(),
        .xs = spec.xs.facts(),
        .ws = spec.ws.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&NARROW_EXT_CONTRACT, .metal, &facts, spec.route);
    const row = &NARROW_EXT_TABLE[v.dims.row_idx];
    const fc = try makeNarrowExtFnConstants(v.dims.is_block, v.dims.sched.ws_blk_major);
    const pso = try cache.requireBundleFc(dev, row.bundle, &fc);
    try fc_pipeline.bindChecked(enc, v.ticket(), row.bundle, pso, &fc, row.nsg * SIMD_WIDTH);
    return emitNarrowExtArgsAndLaunch(enc, v.ticket(), row, pso, v.dims, spec);
}

pub fn encodeNarrowExt(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: NarrowExtSpec) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(NarrowExtArg) = .init(.{
        .xq = spec.xq.facts(),
        .wq = spec.wq.facts(),
        .xs = spec.xs.facts(),
        .ws = spec.ws.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&NARROW_EXT_CONTRACT, .metal, &facts, spec.route);
    const row = &NARROW_EXT_TABLE[v.dims.row_idx];
    const fc = try makeNarrowExtFnConstants(v.dims.is_block, v.dims.sched.ws_blk_major);
    const pso = try fc_pipeline.compileAndBind(dev, cache, enc, v.ticket(), row.bundle, &fc, row.nsg * SIMD_WIDTH);
    return emitNarrowExtArgsAndLaunch(enc, v.ticket(), row, pso, v.dims, spec);
}

// ============================================================================
// 4. DenseNarrowMulti3 (3 graphs: 16x64, 32x64, 64x64, NSG=4, bf16)
// ============================================================================

pub const NARROW_M3_TABLE = [_]NarrowExtRow{
    .{ .bm = 16, .bn = 64, .nsg = 4, .bundle = makeBundle("dense_narrow_ext_16x64_sg4_m3_bf16") },
    .{ .bm = 32, .bn = 64, .nsg = 4, .bundle = makeBundle("dense_narrow_ext_32x64_sg4_m3_bf16") },
    .{ .bm = 64, .bn = 64, .nsg = 4, .bundle = makeBundle("dense_narrow_ext_64x64_sg4_m3_bf16") },
};

const NARROW_M3_KERNELS = blk: {
    var ks: [NARROW_M3_TABLE.len][:0]const u8 = undefined;
    for (NARROW_M3_TABLE, 0..) |r, i| ks[i] = r.bundle.fn_name_z;
    break :blk ks;
};

pub const NarrowM3Arg = enum { xq0, xs0, xq1, xs1, xq2, xs2, wq, ws, y };

/// Model-level column split offsets for `NARROW_M3_CONTRACT` (`0 < n0_split < n01_split < N`).
pub const NarrowM3Splits = struct {
    n0_split: u32,
    n01_split: u32,
};

pub const NarrowM3Spec = struct {
    xq0: qs.Tensor,
    xs0: qs.Tensor,
    xq1: qs.Tensor,
    xs1: qs.Tensor,
    xq2: qs.Tensor,
    xs2: qs.Tensor,
    wq: qs.Tensor,
    ws: qs.Tensor,
    y: qs.Tensor,
    n0_split: u32,
    n01_split: u32,
};

fn validateNarrowM3(
    facts: *const op_contract.Facts(NarrowM3Arg),
    splits: NarrowM3Splits,
) op_contract.Error!op_contract.Need(NarrowM3Arg, NarrowExtDims) {
    const xq0 = facts.get(.xq0) orelse return error.InvalidShape;
    const xs0 = facts.get(.xs0) orelse return error.InvalidShape;
    const xq1 = facts.get(.xq1) orelse return error.InvalidShape;
    const xs1 = facts.get(.xs1) orelse return error.InvalidShape;
    const xq2 = facts.get(.xq2) orelse return error.InvalidShape;
    const xs2 = facts.get(.xs2) orelse return error.InvalidShape;
    const wqf = facts.get(.wq) orelse return error.InvalidShape;
    const wsf = facts.get(.ws) orelse return error.InvalidShape;
    const yf = facts.get(.y) orelse return error.InvalidShape;

    if (splits.n0_split > std.math.maxInt(i32) or splits.n01_split > std.math.maxInt(i32)) return error.InvalidShape;
    if (ext_rules.refusal.refusalGemmI8NarrowMulti3WithOpts(
        factsToDesc(&xq0),
        factsToDesc(&xs0),
        factsToDesc(&xq1),
        factsToDesc(&xs1),
        factsToDesc(&xq2),
        factsToDesc(&xs2),
        factsToDesc(&wqf),
        factsToDesc(&wsf),
        @intCast(splits.n0_split),
        @intCast(splits.n01_split),
        ocToRefusalDType(yf.dtype),
        64,
        4,
    ) != null) return error.InvalidShape;

    const m: u32 = @intCast(xq0.shape[0]);
    const k: u32 = @intCast(xq0.shape[1]);
    const n: u32 = @intCast(wqf.shape[0]);
    if (yf.shape[0] != xq0.shape[0] or yf.shape[1] != wqf.shape[0]) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(xs0, 4) or
        !op_contract.isByteOffsetAligned(xs1, 4) or
        !op_contract.isByteOffsetAligned(xs2, 4) or
        !op_contract.isByteOffsetAligned(wsf, 4) or
        !op_contract.isByteOffsetAligned(yf, 2))
    {
        return error.InvalidShape;
    }

    const sched = ext_rules.narrowConfigFor(m, n, .default) orelse return error.InvalidShape;
    const ridx: usize = if (sched.bm == 16) 0 else if (sched.bm == 32) 1 else 2;
    const is_block = (xs0.ndim == 2);
    const nb = k / 256;
    const xs_el: u64 = if (is_block) try op_contract.checkedMulU64(m, nb) else m;
    const xq_el: u64 = try op_contract.checkedMulU64(m, k);
    return .{
        .dims = .{ .m = m, .n = n, .k = k, .sched = sched, .is_block = is_block, .row_idx = ridx },
        .elems = .init(.{
            .xq0 = xq_el,
            .xs0 = xs_el,
            .xq1 = xq_el,
            .xs1 = xs_el,
            .xq2 = xq_el,
            .xs2 = xs_el,
            .wq = try op_contract.checkedMulU64(n, k),
            .ws = if (is_block) try op_contract.checkedMulU64(n, nb) else n,
            .y = try op_contract.checkedMulU64(m, n),
        }),
    };
}

pub const NARROW_M3_CONTRACT: op_contract.OpContract(NarrowM3Arg, common.Route, NarrowM3Splits, NarrowExtDims) = .{
    .args = .init(.{
        .xq0 = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xs0 = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xq1 = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xs1 = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xq2 = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xs2 = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .wq = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ws = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .index = .init(.{ .metal = .{ .width = .i64, .counts = .elements } }),
    .kernels = .init(.{ .metal = &NARROW_M3_KERNELS }),
    .dims = validateNarrowM3,
};

pub fn prewarmNarrowM3(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    m_dim: u32,
    is_block: bool,
) common.DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (m_dim == 0 or m_dim > 64) return error.InvalidShape;
    const bm: u32 = @intCast(ext_rules.refusal.selectNarrowBm(@intCast(m_dim)));
    const ridx: usize = if (bm == 16) 0 else if (bm == 32) 1 else 2;
    const row = &NARROW_M3_TABLE[ridx];
    const fc = try makeNarrowExtFnConstants(is_block, false);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, row.bundle, &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < row.nsg * SIMD_WIDTH) return error.OccupancyFloorFailed;
    return pso;
}

fn emitNarrowM3ArgsAndLaunch(
    enc: *qs.Encoder,
    ticket: op_contract.DispatchTicket,
    row: *const NarrowExtRow,
    pso: qs.Pipeline,
    dims: NarrowExtDims,
    spec: NarrowM3Spec,
) common.DispatchError!common.DispatchResult {
    const tg_threads = row.nsg * SIMD_WIDTH;
    const tgs: u32 = @intCast(ext_rules.narrowGridTgs(dims.sched, dims.m, dims.n));
    const grid: [3]u32 = .{ tgs, 1, 1 };
    const tg: [3]u32 = .{ tg_threads, 1, 1 };
    const p: f4_graphs.MnkM3Params = .{
        .m_rows = dims.m,
        .n_cols = dims.n,
        .k_dim = dims.k,
        .n0_split = spec.n0_split,
        .n01_split = spec.n01_split,
    };
    const root = f4_graphs.g_next_16x64_sg4_m3_bf16.single;

    try enc.setTensorReadOnly(spec.xq0, comptime common.bufSlot(root, "xq0"));
    try enc.setTensorReadOnly(spec.xs0, comptime common.bufSlot(root, "xs0"));
    try enc.setTensorReadOnly(spec.xq1, comptime common.bufSlot(root, "xq1"));
    try enc.setTensorReadOnly(spec.xs1, comptime common.bufSlot(root, "xs1"));
    try enc.setTensorReadOnly(spec.xq2, comptime common.bufSlot(root, "xq2"));
    try enc.setTensorReadOnly(spec.xs2, comptime common.bufSlot(root, "xs2"));
    try enc.setTensorReadOnly(spec.wq, comptime common.bufSlot(root, "wq"));
    try enc.setTensorReadOnly(spec.ws, comptime common.bufSlot(root, "ws"));
    try enc.setTensor(spec.y, comptime common.bufSlot(root, "y"));
    try enc.setValue(f4_graphs.MnkM3Params, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(row.bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = if (row.bm == 16) 12288 else 0,
        },
    };
}

pub fn encodeNarrowM3WithPso(enc: *qs.Encoder, pso: qs.Pipeline, spec: NarrowM3Spec) common.DispatchError!common.DispatchResult {
    const facts: op_contract.Facts(NarrowM3Arg) = .init(.{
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
    const v = try op_contract.validate(&NARROW_M3_CONTRACT, .metal, &facts, .{ .n0_split = spec.n0_split, .n01_split = spec.n01_split });
    const row = &NARROW_M3_TABLE[v.dims.row_idx];
    const fc = try makeNarrowExtFnConstants(v.dims.is_block, false);
    try fc_pipeline.bindChecked(enc, v.ticket(), row.bundle, pso, &fc, row.nsg * SIMD_WIDTH);
    return emitNarrowM3ArgsAndLaunch(enc, v.ticket(), row, pso, v.dims, spec);
}

pub fn encodeNarrowM3Fc(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: NarrowM3Spec) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(NarrowM3Arg) = .init(.{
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
    const v = try op_contract.validate(&NARROW_M3_CONTRACT, .metal, &facts, .{ .n0_split = spec.n0_split, .n01_split = spec.n01_split });
    const row = &NARROW_M3_TABLE[v.dims.row_idx];
    const fc = try makeNarrowExtFnConstants(v.dims.is_block, false);
    const pso = try cache.requireBundleFc(dev, row.bundle, &fc);
    try fc_pipeline.bindChecked(enc, v.ticket(), row.bundle, pso, &fc, row.nsg * SIMD_WIDTH);
    return emitNarrowM3ArgsAndLaunch(enc, v.ticket(), row, pso, v.dims, spec);
}

pub fn encodeNarrowM3(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: NarrowM3Spec) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(NarrowM3Arg) = .init(.{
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
    const v = try op_contract.validate(&NARROW_M3_CONTRACT, .metal, &facts, .{ .n0_split = spec.n0_split, .n01_split = spec.n01_split });
    const row = &NARROW_M3_TABLE[v.dims.row_idx];
    const fc = try makeNarrowExtFnConstants(v.dims.is_block, false);
    const pso = try fc_pipeline.compileAndBind(dev, cache, enc, v.ticket(), row.bundle, &fc, row.nsg * SIMD_WIDTH);
    return emitNarrowM3ArgsAndLaunch(enc, v.ticket(), row, pso, v.dims, spec);
}

// ============================================================================
// 5. DenseNarrowFused (re-exported from `narrow_fused_dispatch.zig`, zero FC signals)
// ============================================================================

const narrow_fused = @import("narrow_fused_dispatch.zig");
pub const NARROW_FUSED_M8_BUNDLE = narrow_fused.NARROW_FUSED_M8_BUNDLE;
pub const NARROW_FUSED_M16_BUNDLE = narrow_fused.NARROW_FUSED_M16_BUNDLE;
pub const NarrowFusedArg = narrow_fused.NarrowFusedArg;
pub const NarrowFusedDims = narrow_fused.NarrowFusedDims;
pub const NarrowFusedSpec = narrow_fused.NarrowFusedSpec;
pub const NARROW_FUSED_CONTRACT = narrow_fused.NARROW_FUSED_CONTRACT;
pub const encodeNarrowFusedWithPso = narrow_fused.encodeNarrowFusedWithPso;
pub const encodeNarrowFused = narrow_fused.encodeNarrowFused;

fn makeDummyTensor(raw_addr: usize, host_ptr: [*]u8, dims: []const i32, dtype: qs.DType) qs.Tensor {
    return qs.Tensor.initContiguous(@ptrFromInt(raw_addr), 0, host_ptr, dims, dtype) catch unreachable;
}

fn makeDummyFcPso(
    dummy_vt: *const std.meta.Child(@FieldType(qs.Encoder, "vt")),
    dummy_raw: *u8,
    bundle: qs.KernelBundle,
    fc: *const qs.FnConstants,
) qs.Pipeline {
    return .{
        .vt = dummy_vt,
        .raw = dummy_raw,
        .max_tg_threads = 256,
        .simd_width = 32,
        .static_tg_memory_bytes = 0,
        .math_mode = .mlx_safe,
        .kernel_id = op_contract.kernelId(bundle.fn_name_z),
        .has_fn_consts = true,
        .fn_consts_hash = qs.PipelineCache.hashFnConstants(fc),
        .fn_consts = fc,
    };
}

test "dense_int8/f4_ext_dispatch: single-rules routing, alignment, fc_pipeline mismatch, and prewarm guards" {
    // 1. FoldExt alignment + route-derived schedule
    var fx: op_contract.Facts(FoldExtArg) = .init(.{
        .x = common.makeFakeFacts(&.{ 64, 512 }, .int8, 1),
        .w = common.makeFakeFacts(&.{ 128, 512 }, .int8, 2),
        .xs = common.makeFakeFacts(&.{ 2, 64 }, .float32, 3),
        .ws = common.makeFakeFacts(&.{ 2, 128 }, .float32, 4),
        .y = common.makeFakeFacts(&.{ 64, 128 }, .bfloat16, 5),
    });
    const vf = try op_contract.validate(&FOLD_EXT_CONTRACT, .metal, &fx, .{ .arch = "applegpu_g17d" });
    try std.testing.expectEqual(@as(c_int, 64), vf.dims.cfg.bm);
    try std.testing.expectEqual(@as(c_int, 128), vf.dims.cfg.bn);
    fx.set(.xs, blk: {
        var f = common.makeFakeFacts(&.{ 2, 64 }, .float32, 3);
        f.byte_offset = 2;
        break :blk f;
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&FOLD_EXT_CONTRACT, .metal, &fx, .{ .arch = "applegpu_g17d" }));

    // 2. NarrowExt route-derived schedule + refusal of b256f_small_m at M=33
    var nx: op_contract.Facts(NarrowExtArg) = .init(.{
        .xq = common.makeFakeFacts(&.{ 16, 256 }, .int8, 1),
        .wq = common.makeFakeFacts(&.{ 64, 256 }, .int8, 2),
        .xs = common.makeFakeFacts(&.{16}, .float32, 3),
        .ws = common.makeFakeFacts(&.{64}, .float32, 4),
        .y = common.makeFakeFacts(&.{ 16, 64 }, .bfloat16, 5),
    });
    const vn = try op_contract.validate(&NARROW_EXT_CONTRACT, .metal, &nx, .default);
    try std.testing.expectEqual(@as(u32, 16), vn.dims.sched.bm);
    try std.testing.expectEqual(@as(u32, 64), vn.dims.sched.bn);
    nx.set(.xq, common.makeFakeFacts(&.{ 33, 256 }, .int8, 1));
    nx.set(.xs, common.makeFakeFacts(&.{ 33, 1 }, .float32, 3));
    nx.set(.ws, common.makeFakeFacts(&.{ 1, 64 }, .float32, 4));
    nx.set(.y, common.makeFakeFacts(&.{ 33, 64 }, .bfloat16, 5));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&NARROW_EXT_CONTRACT, .metal, &nx, .b256f_small_m));

    // 3. NarrowFused M<=8 vs M<=16 and alignment
    var nf: op_contract.Facts(NarrowFusedArg) = .init(.{
        .x = common.makeFakeFacts(&.{ 8, 256 }, .bfloat16, 1),
        .wq = common.makeFakeFacts(&.{ 64, 256 }, .int8, 2),
        .ws = common.makeFakeFacts(&.{64}, .float32, 3),
        .y = common.makeFakeFacts(&.{ 8, 64 }, .bfloat16, 4),
    });
    const v8 = try op_contract.validate(&NARROW_FUSED_CONTRACT, .metal, &nf, {});
    try std.testing.expect(v8.dims.use_m8);
    nf.set(.x, common.makeFakeFacts(&.{ 12, 256 }, .bfloat16, 1));
    nf.set(.y, common.makeFakeFacts(&.{ 12, 64 }, .bfloat16, 4));
    const v16 = try op_contract.validate(&NARROW_FUSED_CONTRACT, .metal, &nf, {});
    try std.testing.expect(!v16.dims.use_m8);
    nf.set(.x, blk: {
        var f = common.makeFakeFacts(&.{ 12, 256 }, .bfloat16, 1);
        f.byte_offset = 1;
        break :blk f;
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&NARROW_FUSED_CONTRACT, .metal, &nf, {}));

    // 4. fc_pipeline mismatch + PipelineNotPrepared guards across all 4 FC families + NarrowFused kernel check
    var dummy_vt: std.meta.Child(@FieldType(qs.Encoder, "vt")) = undefined;
    var dummy_raw: u8 = 0;
    var dummy_storage: [16]u8 = @splat(0);
    var dev_vt: std.meta.Child(@FieldType(qs.Device, "vt")) = undefined;
    dev_vt.kind = .metal;
    var dev_info: qs.DeviceInfo = .{};
    const dev_arch = "applegpu_g17s";
    @memcpy(dev_info.arch_name_buf[0..dev_arch.len], dev_arch);
    dev_info.arch_name_len = dev_arch.len;
    const dummy_dev: qs.Device = .{ .vt = &dev_vt, .raw = &dummy_raw, .info = dev_info, .env = undefined };
    const fallback_dev: qs.Device = .{ .vt = &dev_vt, .raw = &dummy_raw, .info = .{}, .env = undefined };
    var cache = qs.PipelineCache.init(std.testing.allocator);
    defer cache.deinit();

    var graph = qs.ReplayGraph.init(std.testing.allocator);
    defer graph.deinit();
    var enc: qs.Encoder = .{ .vt = &dummy_vt, .raw = null };
    try enc.attachRecorder(&graph);
    defer enc.end();

    // 4a. FoldExt (arch derived from dev.info.archName(); empty arch picks fallback tile)
    {
        const cfg = ext_rules.foldConfigFor("applegpu_g17s", 64, 128, 512, .block_rows);
        const bundle = FOLD_EXT_TABLE[lookupFoldExtRowIndex(foldTileFromConfig(cfg).?, false, .bfloat16).?].bundle;
        const fc_bad = try makeFoldExtFnConstants(256, 512, cfg);
        const fc_ok = try makeFoldExtFnConstants(128, 512, cfg);
        const spec: FoldExtSpec = .{
            .x = makeDummyTensor(0x1000, &dummy_storage, &.{ 64, 512 }, .int8),
            .w = makeDummyTensor(0x2000, &dummy_storage, &.{ 128, 512 }, .int8),
            .xs = makeDummyTensor(0x3000, &dummy_storage, &.{ 2, 64 }, .float32),
            .ws = makeDummyTensor(0x4000, &dummy_storage, &.{ 2, 128 }, .float32),
            .y = makeDummyTensor(0x5000, &dummy_storage, &.{ 64, 128 }, .bfloat16),
        };
        try std.testing.expectError(error.FnConstParamMismatch, encodeFoldExtWithPso(dummy_dev, &enc, makeDummyFcPso(&dummy_vt, &dummy_raw, bundle, &fc_bad), spec));
        _ = try encodeFoldExtWithPso(dummy_dev, &enc, makeDummyFcPso(&dummy_vt, &dummy_raw, bundle, &fc_ok), spec);
        try std.testing.expectError(error.PipelineNotPrepared, encodeFoldExtFc(dummy_dev, &cache, &enc, spec));
        // Empty arch on M=64, N=128, K=512 picks block_fallback (128x64_sg8), whereas g17d picks 64x128_sg8 -> kernel_id mismatch
        try std.testing.expectError(error.UnvalidatedDispatch, encodeFoldExtWithPso(fallback_dev, &enc, makeDummyFcPso(&dummy_vt, &dummy_raw, bundle, &fc_ok), spec));
    }

    // 4b. FoldDet5
    {
        const cfg_ok = ext_rules.foldConfigFor("applegpu_g17s", 64, 2048, 512, .block_rows);
        var cfg_bad = cfg_ok;
        cfg_bad.two = !cfg_ok.two;
        const bundle = FOLD_DET5_TABLE[lookupFoldDet5RowIndex(foldTileFromConfig(cfg_ok).?).?].bundle;
        const fc_bad = try makeFoldExtFnConstants(2048, 512, cfg_bad);
        const fc_ok = try makeFoldExtFnConstants(2048, 512, cfg_ok);
        const spec: FoldDet5Spec = .{
            .x = makeDummyTensor(0x1000, &dummy_storage, &.{ 64, 512 }, .int8),
            .w = makeDummyTensor(0x2000, &dummy_storage, &.{ 2048, 512 }, .int8),
            .xs = makeDummyTensor(0x3000, &dummy_storage, &.{ 2, 64 }, .float32),
            .ws = makeDummyTensor(0x4000, &dummy_storage, &.{ 2, 2048 }, .float32),
            .dn_acc = makeDummyTensor(0x5000, &dummy_storage, &.{ 64, 2048 }, .int32),
            .dn_keys = makeDummyTensor(0x6000, &dummy_storage, &.{524288}, .uint32),
            .dn_vals = makeDummyTensor(0x7000, &dummy_storage, &.{524288}, .int32),
            .dn_bloom = makeDummyTensor(0x8000, &dummy_storage, &.{4096}, .uint32),
            .dn_stat = makeDummyTensor(0x9000, &dummy_storage, &.{1}, .uint32),
            .dn_gate = makeDummyTensor(0xA000, &dummy_storage, &.{64}, .bfloat16),
            .y = makeDummyTensor(0xB000, &dummy_storage, &.{ 64, 2048 }, .bfloat16),
        };
        try std.testing.expectError(error.FnConstParamMismatch, encodeFoldDet5WithPso(dummy_dev, &enc, makeDummyFcPso(&dummy_vt, &dummy_raw, bundle, &fc_bad), spec));
        _ = try encodeFoldDet5WithPso(dummy_dev, &enc, makeDummyFcPso(&dummy_vt, &dummy_raw, bundle, &fc_ok), spec);
        try std.testing.expectError(error.PipelineNotPrepared, encodeFoldDet5Fc(dummy_dev, &cache, &enc, spec));
    }

    // 4c. NarrowExt
    {
        const bundle = NARROW_EXT_TABLE[lookupNarrowExtRowIndex(16, 64, 4).?].bundle;
        const fc_bad = try makeNarrowExtFnConstants(true, false);
        const fc_ok = try makeNarrowExtFnConstants(false, false);
        const spec: NarrowExtSpec = .{
            .xq = makeDummyTensor(0x1000, &dummy_storage, &.{ 16, 256 }, .int8),
            .wq = makeDummyTensor(0x2000, &dummy_storage, &.{ 64, 256 }, .int8),
            .xs = makeDummyTensor(0x3000, &dummy_storage, &.{16}, .float32),
            .ws = makeDummyTensor(0x4000, &dummy_storage, &.{64}, .float32),
            .y = makeDummyTensor(0x5000, &dummy_storage, &.{ 16, 64 }, .bfloat16),
        };
        try std.testing.expectError(error.FnConstParamMismatch, encodeNarrowExtWithPso(&enc, makeDummyFcPso(&dummy_vt, &dummy_raw, bundle, &fc_bad), spec));
        _ = try encodeNarrowExtWithPso(&enc, makeDummyFcPso(&dummy_vt, &dummy_raw, bundle, &fc_ok), spec);
        try std.testing.expectError(error.PipelineNotPrepared, encodeNarrowExtFc(dummy_dev, &cache, &enc, spec));
    }

    // 4d. NarrowM3
    {
        const bundle = NARROW_M3_TABLE[0].bundle;
        const fc_bad = try makeNarrowExtFnConstants(true, false);
        const fc_ok = try makeNarrowExtFnConstants(false, false);
        const spec: NarrowM3Spec = .{
            .xq0 = makeDummyTensor(0x1000, &dummy_storage, &.{ 16, 256 }, .int8),
            .xs0 = makeDummyTensor(0x2000, &dummy_storage, &.{16}, .float32),
            .xq1 = makeDummyTensor(0x3000, &dummy_storage, &.{ 16, 256 }, .int8),
            .xs1 = makeDummyTensor(0x4000, &dummy_storage, &.{16}, .float32),
            .xq2 = makeDummyTensor(0x5000, &dummy_storage, &.{ 16, 256 }, .int8),
            .xs2 = makeDummyTensor(0x6000, &dummy_storage, &.{16}, .float32),
            .wq = makeDummyTensor(0x7000, &dummy_storage, &.{ 192, 256 }, .int8),
            .ws = makeDummyTensor(0x8000, &dummy_storage, &.{192}, .float32),
            .y = makeDummyTensor(0x9000, &dummy_storage, &.{ 16, 192 }, .bfloat16),
            .n0_split = 64,
            .n01_split = 128,
        };
        try std.testing.expectError(error.FnConstParamMismatch, encodeNarrowM3WithPso(&enc, makeDummyFcPso(&dummy_vt, &dummy_raw, bundle, &fc_bad), spec));
        _ = try encodeNarrowM3WithPso(&enc, makeDummyFcPso(&dummy_vt, &dummy_raw, bundle, &fc_ok), spec);
        try std.testing.expectError(error.PipelineNotPrepared, encodeNarrowM3Fc(dummy_dev, &cache, &enc, spec));
    }

    // 4e. NarrowFused wrong M8/M16 kernel rejected
    {
        const pso_m8: qs.Pipeline = .{
            .vt = &dummy_vt,
            .raw = &dummy_raw,
            .max_tg_threads = 256,
            .simd_width = 32,
            .static_tg_memory_bytes = 12288,
            .math_mode = .mlx_safe,
            .kernel_id = op_contract.kernelId(NARROW_FUSED_M8_BUNDLE.fn_name_z),
        };
        const spec_m12: NarrowFusedSpec = .{
            .x = makeDummyTensor(0x1000, &dummy_storage, &.{ 12, 256 }, .bfloat16),
            .wq = makeDummyTensor(0x2000, &dummy_storage, &.{ 64, 256 }, .int8),
            .ws = makeDummyTensor(0x3000, &dummy_storage, &.{64}, .float32),
            .y = makeDummyTensor(0x4000, &dummy_storage, &.{ 12, 64 }, .bfloat16),
        };
        try std.testing.expectError(error.UnvalidatedDispatch, encodeNarrowFusedWithPso(&enc, pso_m8, spec_m12));
    }
}
