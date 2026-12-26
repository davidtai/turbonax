// SPDX-License-Identifier: Apache-2.0
//! Fail-closed `op_contract` Metal 4.0 runtime dispatchers for Package E `groups/nax_int8/` kernels.
//! Single-owner graph tables from `pkg_e_graphs.zig` drive `validate()`, `encode*()`, and the gate.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const g = @import("pkg_e_graphs.zig");
const base_dispatch = @import("dispatch.zig");

const op_contract = qs.op_contract;
pub const DispatchError = base_dispatch.DispatchError;
pub const DispatchResult = base_dispatch.DispatchResult;
pub const Route = base_dispatch.Route;
pub const SIMD_WIDTH: u32 = base_dispatch.SIMD_WIDTH;

const FLOAT_DTYPES = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float16, .float32 });
const BF16_OR_F32 = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32 });
const ALL_RO_U8 = op_contract.DTypeSet.only(.uint8);

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

fn cDtToQs(dt: fusion.contract.DType) op_contract.DType {
    return switch (dt) {
        .bfloat16 => .bfloat16,
        .float16 => .float16,
        .float32 => .float32,
        .int8 => .int8,
        .uint8 => .uint8,
        .int32 => .int32,
        .uint32 => .uint32,
        else => unreachable,
    };
}

fn qsDtToOutCode(dt: op_contract.DType) op_contract.Error!u32 {
    return switch (dt) {
        .bfloat16 => 0,
        .float16 => 1,
        .float32 => 2,
        else => error.InvalidDType,
    };
}

fn elemBytes(dt: op_contract.DType) usize {
    return switch (dt) {
        .int8, .uint8 => 1,
        .bfloat16, .float16 => 2,
        .float32, .int32, .uint32 => 4,
        else => 4,
    };
}

fn invSqrtF32Bits(h_blk: u32) u32 {
    return switch (h_blk) {
        64 => @bitCast(@as(f32, 0.125)),
        128 => @bitCast(@as(f32, @floatCast(1.0 / @sqrt(@as(f64, 128.0))))),
        256 => @bitCast(@as(f32, 0.0625)),
        else => unreachable,
    };
}

pub fn softcapBits(softcap: f32) struct { cap: u32, inv_cap: u32 } {
    // Match v1 (`src/w8a8/hint8_decode.zig:1314,1460`): enable whenever `softcap > 0.0` (incl. +inf -> NaN -> -inf/VOCAB).
    if (softcap > 0.0) {
        return .{ .cap = @bitCast(softcap), .inv_cap = @bitCast(@as(f32, 1.0) / softcap) };
    }
    return .{ .cap = 0, .inv_cap = 0 };
}

fn makeBundle(comptime prefix: []const u8) qs.KernelBundle {
    return .{
        .fn_name_z = @field(fusion_gen, prefix ++ "_metal_fn"),
        .msl_source = @field(fusion_gen, prefix ++ "_metal_msl"),
        .math_mode = @field(fusion_gen, prefix ++ "_metal_math_mode"),
    };
}

fn tableBundles(comptime table: anytype) [table.len]qs.KernelBundle {
    @setEvalBranchQuota(500_000);
    var out: [table.len]qs.KernelBundle = undefined;
    inline for (table, 0..) |e, i| {
        out[i] = makeBundle(e.id);
    }
    return out;
}

fn tableKernelNames(comptime table: anytype) [table.len][:0]const u8 {
    @setEvalBranchQuota(500_000);
    var out: [table.len][:0]const u8 = undefined;
    inline for (table, 0..) |e, i| {
        out[i] = @field(fusion_gen, e.id ++ "_metal_fn");
    }
    return out;
}

fn bufSlot(comptime root: fusion.tree.Root, comptime name: []const u8) u32 {
    @setEvalBranchQuota(500_000);
    const layout = comptime fusion.params.deriveRootAbiLayout(root, .metal);
    for (layout.buffers) |buf| {
        if (std.mem.eql(u8, buf.name, name)) return buf.index;
    }
    @compileError("missing buffer slot " ++ name);
}

fn paramsSlot(comptime root: fusion.tree.Root) u32 {
    @setEvalBranchQuota(500_000);
    const layout = comptime fusion.params.deriveRootAbiLayout(root, .metal);
    return layout.params_buffer_index;
}

fn assertTableSlotsEqual(comptime table: anytype, comptime names: []const []const u8, comptime has_params: bool) void {
    @setEvalBranchQuota(500_000);
    const r0 = table[0].graph.single;
    inline for (table[1..]) |entry| {
        inline for (names) |nm| {
            if (bufSlot(entry.graph.single, nm) != bufSlot(r0, nm)) {
                @compileError("ABI slot mismatch for " ++ nm ++ " in " ++ entry.id);
            }
        }
        if (has_params) {
            if (paramsSlot(entry.graph.single) != paramsSlot(r0)) {
                @compileError("params slot mismatch in " ++ entry.id);
            }
        }
    }
}

fn getPsoFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    bundle: qs.KernelBundle,
    fc: *const qs.FnConstants,
) DispatchError!qs.Pipeline {
    const src = bundle.msl_source orelse return error.UnsupportedOperation;
    return try cache.getOrCompileStaticFc(dev, .msl, src, bundle.fn_name_z, bundle.math_mode, fc);
}

fn makeResult(id: []const u8, grid: [3]u32, tg: [3]u32, pso: qs.Pipeline, smem: u32) DispatchResult {
    return .{
        .graph_name = id,
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = smem,
        },
    };
}

fn roArg(comptime rank: op_contract.Rank, comptime dtypes: op_contract.DTypeSet, comptime required: bool) op_contract.ArgContract(Route) {
    return .{ .role = .buffer_ro, .required = required, .rank = rank, .dtypes = dtypes, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null };
}

fn woArg(comptime rank: op_contract.Rank, comptime dtypes: op_contract.DTypeSet, comptime required: bool) op_contract.ArgContract(Route) {
    return .{ .role = .buffer_wo, .required = required, .rank = rank, .dtypes = dtypes, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null };
}

fn checkWsHint8(wsf: op_contract.ArgFacts, is_row: bool, n: u32, k: u32, b_blk: u32) op_contract.Error!u64 {
    if (!op_contract.isByteOffsetAligned(wsf, 4)) return error.InvalidShape;
    if (is_row) {
        if (wsf.ndim != 1 or wsf.shape[0] != n) return error.InvalidShape;
        return n;
    } else {
        const nb = k / b_blk;
        if (wsf.ndim != 2 or wsf.shape[0] != nb or wsf.shape[1] != n) return error.InvalidShape;
        return op_contract.checkedMulU64(nb, n);
    }
}

// =============================================================================
// 1. hint8_moe.metal mode 3 (`NaxInt8MoeCore` ext)
// =============================================================================
pub const MoeCoopSpec = struct {
    fg: u32,
    mapped: bool,
    n: u32,
    k: u32,
    max_tiles: u32,
    xs_rows: u32,
};

pub const MoeCoopArg = enum { xq, xs, w, ws, tiles, tcount, rmap, y };
const MoeCoopDims = struct { row_idx: usize, n: u32, k: u32, fg: u32, max_tiles: u32, xs_rows: u32, smem: u32 };
pub const MOE_COOP_BUNDLES = tableBundles(g.MOE_COOP_TABLE);
const MOE_COOP_KERNELS = tableKernelNames(g.MOE_COOP_TABLE);
comptime {
    assertTableSlotsEqual(g.MOE_COOP_TABLE[0..3], &.{ "xq", "xs", "w", "ws", "tiles", "tcount", "y" }, true);
    assertTableSlotsEqual(g.MOE_COOP_TABLE[3..6], &.{ "xq", "xs", "w", "ws", "tiles", "tcount", "rmap", "y" }, true);
}

pub fn moeCoopSmemNeeded(mapped: bool, k: u32, fg: u32) u32 {
    const c_a: u32 = if (mapped) 2 * 64 * 128 else 0;
    const c_sc: u32 = (64 + 128) * (k / fg) * 4;
    const ot_b: u32 = 32 * 132 * 4;
    return @max(c_a + c_sc, ot_b);
}

pub fn selectMoeCoopIndex(mapped: bool, out_dt: op_contract.DType) ?usize {
    for (g.MOE_COOP_TABLE, 0..) |e, i| {
        if (e.mapped == mapped and cDtToQs(e.out_dt) == out_dt) return i;
    }
    return null;
}

fn validateMoeCoopDims(facts: *const op_contract.Facts(MoeCoopArg), spec: MoeCoopSpec) op_contract.Error!op_contract.Need(MoeCoopArg, MoeCoopDims) {
    if (spec.fg != 128 and spec.fg != 256) return error.InvalidShape;
    if (spec.k < spec.fg or (spec.k % spec.fg) != 0) return error.InvalidShape;
    if (spec.n < 128 or (spec.n % 128) != 0 or spec.max_tiles == 0 or spec.xs_rows == 0) return error.InvalidShape;
    const xqf = facts.get(.xq).?;
    const xsf = facts.get(.xs).?;
    const wf = facts.get(.w).?;
    const wsf = facts.get(.ws).?;
    const tf = facts.get(.tiles).?;
    const tcf = facts.get(.tcount).?;
    const yf = facts.get(.y).?;
    const ridx = selectMoeCoopIndex(spec.mapped, yf.dtype) orelse return error.InvalidDType;
    const smem = g.MOE_COOP_TABLE[ridx].smem;
    if (moeCoopSmemNeeded(spec.mapped, spec.k, spec.fg) > smem) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(xqf, 16) or !op_contract.isByteOffsetAligned(wf, 16) or
        !op_contract.isByteOffsetAligned(tf, 16) or !op_contract.isByteOffsetAligned(xsf, 4) or
        !op_contract.isByteOffsetAligned(wsf, 4) or !op_contract.isByteOffsetAligned(tcf, 4) or
        !op_contract.isByteOffsetAligned(yf, elemBytes(yf.dtype) * 4)) return error.InvalidShape;

    const kg: u32 = spec.k / spec.fg;
    if (xqf.shape[1] != spec.k or xqf.shape[0] == 0) return error.InvalidShape;
    if (xsf.shape[0] != kg or xsf.shape[1] != spec.xs_rows) return error.InvalidShape;
    if (wf.shape[0] == 0 or wf.shape[1] != spec.n or wf.shape[2] != spec.k) return error.InvalidShape;
    if (wsf.shape[0] != wf.shape[0] or wsf.shape[1] != spec.n or wsf.shape[2] != kg) return error.InvalidShape;
    if (tf.shape[0] < spec.max_tiles or tf.shape[1] != 4) return error.InvalidShape;
    if (tcf.shape[0] < 1) return error.InvalidShape;
    if (yf.shape[0] == 0 or yf.shape[1] != spec.n) return error.InvalidShape;
    var rmap_elems: u64 = 0;
    if (spec.mapped) {
        const rf = facts.get(.rmap) orelse return error.InvalidShape;
        if (!op_contract.isByteOffsetAligned(rf, 4)) return error.InvalidShape;
        if (rf.shape[0] < yf.shape[0]) return error.InvalidShape;
        rmap_elems = try op_contract.checkedPosDimU32(rf.shape[0]);
    }
    return .{
        .dims = .{ .row_idx = ridx, .n = spec.n, .k = spec.k, .fg = spec.fg, .max_tiles = spec.max_tiles, .xs_rows = spec.xs_rows, .smem = smem },
        .elems = .init(.{
            .xq = try op_contract.checkedMulU64(try op_contract.checkedPosDimU32(xqf.shape[0]), spec.k),
            .xs = try op_contract.checkedMulU64(kg, spec.xs_rows),
            .w = try op_contract.checkedMulU64(try op_contract.checkedMulU64(try op_contract.checkedPosDimU32(wf.shape[0]), spec.n), spec.k),
            .ws = try op_contract.checkedMulU64(try op_contract.checkedMulU64(try op_contract.checkedPosDimU32(wsf.shape[0]), spec.n), kg),
            .tiles = try op_contract.checkedMulU64(spec.max_tiles, 4),
            .tcount = 1,
            .rmap = rmap_elems,
            .y = try op_contract.checkedMulU64(try op_contract.checkedPosDimU32(yf.shape[0]), spec.n),
        }),
    };
}

pub const MOE_COOP_CONTRACT: op_contract.OpContract(MoeCoopArg, Route, MoeCoopSpec, MoeCoopDims) = .{
    .args = .init(.{
        .xq = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.int8), true),
        .xs = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.float32), true),
        .w = roArg(op_contract.Rank.exact(3), op_contract.DTypeSet.only(.int8), true),
        .ws = roArg(op_contract.Rank.exact(3), op_contract.DTypeSet.only(.float32), true),
        .tiles = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.uint32), true),
        .tcount = roArg(op_contract.Rank.exact(1), op_contract.DTypeSet.only(.uint32), true),
        .rmap = roArg(op_contract.Rank.exact(1), op_contract.DTypeSet.only(.uint32), false),
        .y = woArg(op_contract.Rank.exact(2), FLOAT_DTYPES, true),
    }),
    .kernels = .init(.{ .metal = &MOE_COOP_KERNELS }),
    .dims = validateMoeCoopDims,
};

pub fn encodeMoeCoopWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: MoeCoopSpec,
    xq: qs.Tensor,
    xs: qs.Tensor,
    w: qs.Tensor,
    ws: qs.Tensor,
    tiles: qs.Tensor,
    tcount: qs.Tensor,
    rmap_opt: ?qs.Tensor,
    y: qs.Tensor,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(MoeCoopArg) = .init(.{
        .xq = xq.facts(),
        .xs = xs.facts(),
        .w = w.facts(),
        .ws = ws.facts(),
        .tiles = tiles.facts(),
        .tcount = tcount.facts(),
        .rmap = if (rmap_opt) |r| r.facts() else null,
        .y = y.facts(),
    });
    const v = try op_contract.validate(&MOE_COOP_CONTRACT, .metal, &facts, spec);
    const bundle = MOE_COOP_BUNDLES[v.dims.row_idx];
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.InvalidShape;
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < 256) return error.OccupancyFloorFailed;

    const p: g.PkgEXsRowsParams = .{ .xs_rows = v.dims.xs_rows };
    try enc.bindPipeline(v.ticket(), pso);
    if (spec.mapped) {
        const r0 = comptime g.MOE_COOP_TABLE[3].graph.single;
        try enc.setTensorReadOnly(xq, comptime bufSlot(r0, "xq"));
        try enc.setTensorReadOnly(xs, comptime bufSlot(r0, "xs"));
        try enc.setTensorReadOnly(w, comptime bufSlot(r0, "w"));
        try enc.setTensorReadOnly(ws, comptime bufSlot(r0, "ws"));
        try enc.setTensorReadOnly(tiles, comptime bufSlot(r0, "tiles"));
        try enc.setTensorReadOnly(tcount, comptime bufSlot(r0, "tcount"));
        try enc.setTensorReadOnly(rmap_opt.?, comptime bufSlot(r0, "rmap"));
        try enc.setTensor(y, comptime bufSlot(r0, "y"));
        try enc.setValue(g.PkgEXsRowsParams, &p, comptime paramsSlot(r0));
    } else {
        const r0 = comptime g.MOE_COOP_TABLE[0].graph.single;
        try enc.setTensorReadOnly(xq, comptime bufSlot(r0, "xq"));
        try enc.setTensorReadOnly(xs, comptime bufSlot(r0, "xs"));
        try enc.setTensorReadOnly(w, comptime bufSlot(r0, "w"));
        try enc.setTensorReadOnly(ws, comptime bufSlot(r0, "ws"));
        try enc.setTensorReadOnly(tiles, comptime bufSlot(r0, "tiles"));
        try enc.setTensorReadOnly(tcount, comptime bufSlot(r0, "tcount"));
        try enc.setTensor(y, comptime bufSlot(r0, "y"));
        try enc.setValue(g.PkgEXsRowsParams, &p, comptime paramsSlot(r0));
    }
    const grid: [3]u32 = .{ v.dims.n / 128, v.dims.max_tiles, 1 };
    const tg: [3]u32 = .{ 256, 1, 1 };
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return makeResult(g.MOE_COOP_TABLE[v.dims.row_idx].id, grid, tg, pso, v.dims.smem);
}

pub fn encodeMoeCoop(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: MoeCoopSpec,
    xq: qs.Tensor,
    xs: qs.Tensor,
    w: qs.Tensor,
    ws: qs.Tensor,
    tiles: qs.Tensor,
    tcount: qs.Tensor,
    rmap_opt: ?qs.Tensor,
    y: qs.Tensor,
) DispatchError!DispatchResult {
    const ridx = selectMoeCoopIndex(spec.mapped, y.dtype) orelse return error.InvalidDType;
    var fc: qs.FnConstants = .none;
    try fc.putUint32(200, spec.n);
    try fc.putUint32(201, spec.k);
    try fc.putUint32(202, spec.fg);
    const pso = try getPsoFc(dev, cache, MOE_COOP_BUNDLES[ridx], &fc);
    return encodeMoeCoopWithPso(enc, pso, spec, xq, xs, w, ws, tiles, tcount, rmap_opt, y);
}

// =============================================================================
// 2. hint8_moe.metal mode 4 (`Hint8MoeV1GemvCore`)
// =============================================================================
pub const MoeGemvSpec = struct {
    total_pairs: u32,
    n: u32,
    k: u32,
    topk: u32,
    is_stage1: bool,
};

pub const MoeGemvArg = enum { x_rot, w, ws, inds, y };
const MoeGemvDims = struct { row_idx: usize, total_pairs: u32, n: u32, k: u32 };
pub const MOE_GEMV_BUNDLES = tableBundles(g.MOE_GEMV_TABLE);
const MOE_GEMV_KERNELS = tableKernelNames(g.MOE_GEMV_TABLE);
comptime {
    assertTableSlotsEqual(g.MOE_GEMV_TABLE, &.{ "x_rot", "w", "ws", "inds", "y" }, false);
}

pub fn selectMoeGemvIndex(out_dt: op_contract.DType) ?usize {
    for (g.MOE_GEMV_TABLE, 0..) |e, i| {
        if (cDtToQs(e.out_dt) == out_dt) return i;
    }
    return null;
}

fn validateMoeGemvDims(facts: *const op_contract.Facts(MoeGemvArg), spec: MoeGemvSpec) op_contract.Error!op_contract.Need(MoeGemvArg, MoeGemvDims) {
    if (spec.k < 512 or (spec.k % 512) != 0) return error.InvalidShape;
    if (spec.n == 0 or spec.total_pairs == 0) return error.InvalidShape;
    if (spec.is_stage1 and spec.topk == 0) return error.InvalidShape;
    const xf = facts.get(.x_rot).?;
    const wf = facts.get(.w).?;
    const wsf = facts.get(.ws).?;
    const indf = facts.get(.inds).?;
    const yf = facts.get(.y).?;
    const ridx = selectMoeGemvIndex(yf.dtype) orelse return error.InvalidDType;
    if (!op_contract.isByteOffsetAligned(xf, 16) or !op_contract.isByteOffsetAligned(wf, 16) or
        !op_contract.isByteOffsetAligned(wsf, 4) or !op_contract.isByteOffsetAligned(indf, 4) or
        !op_contract.isByteOffsetAligned(yf, elemBytes(yf.dtype))) return error.InvalidShape;

    const min_x_rows: u32 = if (spec.is_stage1) ceilDiv(spec.total_pairs, spec.topk) else spec.total_pairs;
    if (xf.shape[0] < min_x_rows or xf.shape[1] != spec.k) return error.InvalidShape;
    if (wf.shape[0] == 0 or wf.shape[1] != spec.n or wf.shape[2] != spec.k) return error.InvalidShape;
    if (wsf.shape[0] != wf.shape[0] or wsf.shape[1] != spec.n or wsf.shape[2] != spec.k / 256) return error.InvalidShape;
    if (indf.shape[0] < spec.total_pairs) return error.InvalidShape;
    if (yf.shape[0] != spec.total_pairs or yf.shape[1] != spec.n) return error.InvalidShape;

    return .{
        .dims = .{ .row_idx = ridx, .total_pairs = spec.total_pairs, .n = spec.n, .k = spec.k },
        .elems = .init(.{
            .x_rot = try op_contract.checkedMulU64(min_x_rows, spec.k),
            .w = try op_contract.checkedMulU64(try op_contract.checkedMulU64(try op_contract.checkedPosDimU32(wf.shape[0]), spec.n), spec.k),
            .ws = try op_contract.checkedMulU64(try op_contract.checkedMulU64(try op_contract.checkedPosDimU32(wsf.shape[0]), spec.n), spec.k / 256),
            .inds = spec.total_pairs,
            .y = try op_contract.checkedMulU64(spec.total_pairs, spec.n),
        }),
    };
}

pub const MOE_GEMV_CONTRACT: op_contract.OpContract(MoeGemvArg, Route, MoeGemvSpec, MoeGemvDims) = .{
    .args = .init(.{
        .x_rot = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.float32), true),
        .w = roArg(op_contract.Rank.exact(3), op_contract.DTypeSet.only(.int8), true),
        .ws = roArg(op_contract.Rank.exact(3), op_contract.DTypeSet.only(.float32), true),
        .inds = roArg(op_contract.Rank.exact(1), op_contract.DTypeSet.only(.uint32), true),
        .y = woArg(op_contract.Rank.exact(2), FLOAT_DTYPES, true),
    }),
    .kernels = .init(.{ .metal = &MOE_GEMV_KERNELS }),
    .dims = validateMoeGemvDims,
};

pub fn encodeMoeGemvWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: MoeGemvSpec,
    x_rot: qs.Tensor,
    w: qs.Tensor,
    ws: qs.Tensor,
    inds: qs.Tensor,
    y: qs.Tensor,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(MoeGemvArg) = .init(.{
        .x_rot = x_rot.facts(),
        .w = w.facts(),
        .ws = ws.facts(),
        .inds = inds.facts(),
        .y = y.facts(),
    });
    const v = try op_contract.validate(&MOE_GEMV_CONTRACT, .metal, &facts, spec);
    const bundle = MOE_GEMV_BUNDLES[v.dims.row_idx];
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.InvalidShape;
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < 256) return error.OccupancyFloorFailed;

    const r0 = comptime g.MOE_GEMV_TABLE[0].graph.single;
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(x_rot, comptime bufSlot(r0, "x_rot"));
    try enc.setTensorReadOnly(w, comptime bufSlot(r0, "w"));
    try enc.setTensorReadOnly(ws, comptime bufSlot(r0, "ws"));
    try enc.setTensorReadOnly(inds, comptime bufSlot(r0, "inds"));
    try enc.setTensor(y, comptime bufSlot(r0, "y"));
    const grid: [3]u32 = .{ ceilDiv(v.dims.n, 8), v.dims.total_pairs, 1 };
    const tg: [3]u32 = .{ 256, 1, 1 };
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return makeResult(g.MOE_GEMV_TABLE[v.dims.row_idx].id, grid, tg, pso, 0);
}

pub fn encodeMoeGemv(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: MoeGemvSpec,
    x_rot: qs.Tensor,
    w: qs.Tensor,
    ws: qs.Tensor,
    inds: qs.Tensor,
    y: qs.Tensor,
) DispatchError!DispatchResult {
    const ridx = selectMoeGemvIndex(y.dtype) orelse return error.InvalidDType;
    var fc: qs.FnConstants = .none;
    try fc.putUint32(200, spec.n);
    try fc.putUint32(201, spec.k);
    try fc.putUint32(203, if (spec.is_stage1) spec.topk else 1);
    try fc.putUint32(204, @intFromBool(spec.is_stage1));
    const pso = try getPsoFc(dev, cache, MOE_GEMV_BUNDLES[ridx], &fc);
    return encodeMoeGemvWithPso(enc, pso, spec, x_rot, w, ws, inds, y);
}

// =============================================================================
// 3. hint8_gemv.metal STEP 2 & SMEM_X (`NaxInt8GemvCore` & `NaxInt8GenericGemvCore` ext)
// =============================================================================
pub const GemvStep2Spec = struct {
    b_blk: u32 = 256,
    is_row_mode: bool = false,
    nsg: u32 = 4,
    fast_mode: u8 = 0, // 0=plain, 1=RPT2, 2=PAIR1, 3=SMEM_X
};

pub const GemvS2Arg = enum { x_rot, wq, ws, y };
const GemvS2Dims = struct { row_idx: usize, m: u32, n: u32, k: u32, smem_x: bool, smem: u32 };
pub const GEMV_S2_BUNDLES = tableBundles(g.GEMV_STEP2_TABLE);
pub const GEMV_SMEMX_BUNDLES = tableBundles(g.GEMV_SMEMX_TABLE);
const GEMV_S2_ALL_KERNELS = tableKernelNames(g.GEMV_STEP2_TABLE) ++ tableKernelNames(g.GEMV_SMEMX_TABLE);
comptime {
    assertTableSlotsEqual(g.GEMV_STEP2_TABLE, &.{ "x_rot", "wq", "ws", "y" }, false);
    assertTableSlotsEqual(g.GEMV_SMEMX_TABLE, &.{ "x_rot", "wq", "ws", "y" }, false);
}

pub fn selectGemvStep2Index(x_dt: op_contract.DType, out_dt: op_contract.DType, m: u32, smem_x: bool) ?usize {
    const tbl = if (smem_x) &g.GEMV_SMEMX_TABLE else &g.GEMV_STEP2_TABLE;
    for (tbl, 0..) |e, i| {
        if (cDtToQs(e.x_dt) == x_dt and cDtToQs(e.out_dt) == out_dt and m >= e.min_m and m <= e.max_m) return i;
    }
    return null;
}

fn validateGemvS2Dims(facts: *const op_contract.Facts(GemvS2Arg), spec: GemvStep2Spec) op_contract.Error!op_contract.Need(GemvS2Arg, GemvS2Dims) {
    if (spec.b_blk != 64 and spec.b_blk != 128 and spec.b_blk != 256) return error.InvalidShape;
    if (spec.nsg != 2 and spec.nsg != 4 and spec.nsg != 8) return error.InvalidShape;
    if (spec.fast_mode > 3) return error.InvalidShape;
    const smem_x = (spec.fast_mode == 3);
    if (smem_x and spec.nsg != 4) return error.InvalidShape;

    const xf = facts.get(.x_rot).?;
    const wqf = facts.get(.wq).?;
    const wsf = facts.get(.ws).?;
    const yf = facts.get(.y).?;
    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n = try op_contract.checkedPosDimU32(wqf.shape[0]);
    if (m < 1 or m > (if (smem_x) @as(u32, 8) else @as(u32, 16))) return error.InvalidShape;
    if (n < 1 or k < spec.b_blk or (k % spec.b_blk) != 0 or k > 65536 or wqf.shape[1] != k) return error.InvalidShape;
    if (yf.shape[0] != m or yf.shape[1] != n) return error.InvalidShape;

    const ridx = selectGemvStep2Index(xf.dtype, yf.dtype, m, smem_x) orelse return error.InvalidDType;
    const smem: u32 = if (smem_x) g.GEMV_SMEMX_TABLE[ridx].smem else 0;
    if (smem_x and 2 * m * spec.b_blk * elemBytes(xf.dtype) > smem) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(xf, 16) or !op_contract.isByteOffsetAligned(wqf, 16) or
        !op_contract.isByteOffsetAligned(yf, elemBytes(yf.dtype))) return error.InvalidShape;
    const ws_elems = try checkWsHint8(wsf, spec.is_row_mode, n, k, spec.b_blk);

    return .{
        .dims = .{ .row_idx = ridx, .m = m, .n = n, .k = k, .smem_x = smem_x, .smem = smem },
        .elems = .init(.{
            .x_rot = try op_contract.checkedMulU64(m, k),
            .wq = try op_contract.checkedMulU64(n, k),
            .ws = ws_elems,
            .y = try op_contract.checkedMulU64(m, n),
        }),
    };
}

pub const GEMV_S2_CONTRACT: op_contract.OpContract(GemvS2Arg, Route, GemvStep2Spec, GemvS2Dims) = .{
    .args = .init(.{
        .x_rot = roArg(op_contract.Rank.exact(2), BF16_OR_F32, true),
        .wq = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.int8), true),
        .ws = roArg(op_contract.Rank.range(1, 2), op_contract.DTypeSet.only(.float32), true),
        .y = woArg(op_contract.Rank.exact(2), FLOAT_DTYPES, true),
    }),
    .kernels = .init(.{ .metal = &GEMV_S2_ALL_KERNELS }),
    .dims = validateGemvS2Dims,
};

pub fn encodeGemvStep2WithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: GemvStep2Spec,
    x_rot: qs.Tensor,
    wq: qs.Tensor,
    ws: qs.Tensor,
    y: qs.Tensor,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(GemvS2Arg) = .init(.{
        .x_rot = x_rot.facts(),
        .wq = wq.facts(),
        .ws = ws.facts(),
        .y = y.facts(),
    });
    const v = try op_contract.validate(&GEMV_S2_CONTRACT, .metal, &facts, spec);
    const bundle = if (v.dims.smem_x) GEMV_SMEMX_BUNDLES[v.dims.row_idx] else GEMV_S2_BUNDLES[v.dims.row_idx];
    const id = if (v.dims.smem_x) g.GEMV_SMEMX_TABLE[v.dims.row_idx].id else g.GEMV_STEP2_TABLE[v.dims.row_idx].id;
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.InvalidShape;
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < spec.nsg * 32) return error.OccupancyFloorFailed;

    try enc.bindPipeline(v.ticket(), pso);
    if (v.dims.smem_x) {
        const r0 = comptime g.GEMV_SMEMX_TABLE[0].graph.single;
        try enc.setTensorReadOnly(x_rot, comptime bufSlot(r0, "x_rot"));
        try enc.setTensorReadOnly(wq, comptime bufSlot(r0, "wq"));
        try enc.setTensorReadOnly(ws, comptime bufSlot(r0, "ws"));
        try enc.setTensor(y, comptime bufSlot(r0, "y"));
    } else {
        const r0 = comptime g.GEMV_STEP2_TABLE[0].graph.single;
        try enc.setTensorReadOnly(x_rot, comptime bufSlot(r0, "x_rot"));
        try enc.setTensorReadOnly(wq, comptime bufSlot(r0, "wq"));
        try enc.setTensorReadOnly(ws, comptime bufSlot(r0, "ws"));
        try enc.setTensor(y, comptime bufSlot(r0, "y"));
    }
    const lpr: u32 = spec.b_blk / 16;
    const rpt: u32 = if (spec.fast_mode == 1) 2 else 1;
    const bn: u32 = spec.nsg * (32 / lpr) * rpt;
    const grid: [3]u32 = .{ ceilDiv(v.dims.n, bn), 1, 1 };
    const tg: [3]u32 = .{ spec.nsg * 32, 1, 1 };
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return makeResult(id, grid, tg, pso, v.dims.smem);
}

pub fn encodeGemvStep2(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: GemvStep2Spec,
    x_rot: qs.Tensor,
    wq: qs.Tensor,
    ws: qs.Tensor,
    y: qs.Tensor,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(GemvS2Arg) = .init(.{
        .x_rot = x_rot.facts(),
        .wq = wq.facts(),
        .ws = ws.facts(),
        .y = y.facts(),
    });
    const v = try op_contract.validate(&GEMV_S2_CONTRACT, .metal, &facts, spec);
    const bundle = if (v.dims.smem_x) GEMV_SMEMX_BUNDLES[v.dims.row_idx] else GEMV_S2_BUNDLES[v.dims.row_idx];
    const max_m = if (v.dims.smem_x) g.GEMV_SMEMX_TABLE[v.dims.row_idx].max_m else g.GEMV_STEP2_TABLE[v.dims.row_idx].max_m;
    var fc: qs.FnConstants = .none;
    try fc.putUint32(205, v.dims.n);
    try fc.putUint32(206, v.dims.k);
    if (max_m > 1) try fc.putUint32(207, v.dims.m);
    try fc.putUint32(208, spec.b_blk);
    try fc.putUint32(209, @intFromBool(spec.is_row_mode));
    if (!v.dims.smem_x) {
        try fc.putUint32(210, spec.nsg);
        try fc.putUint32(211, spec.fast_mode);
    }
    const pso = try getPsoFc(dev, cache, bundle, &fc);
    return encodeGemvStep2WithPso(enc, pso, spec, x_rot, wq, ws, y);
}

// =============================================================================
// 4. hint8_gemv.metal STEP 5 Multi3 (`NaxInt8GemvCore` ext)
// =============================================================================
pub const GemvMulti3Spec = struct {
    b_blk: u32 = 256,
    is_row_mode: bool = false,
    nsg: u32 = 4,
    n0: u32,
    n01: u32,
};

pub const GemvM3Arg = enum { x0, x1, x2, wq, ws, y };
const GemvM3Dims = struct { row_idx: usize, m: u32, n: u32, k: u32 };
const GEMV_M3_BUNDLES = tableBundles(g.GEMV_MULTI3_TABLE);
const GEMV_M3_KERNELS = tableKernelNames(g.GEMV_MULTI3_TABLE);
comptime {
    assertTableSlotsEqual(g.GEMV_MULTI3_TABLE, &.{ "x0", "x1", "x2", "wq", "ws", "y" }, false);
}

pub fn selectGemvMulti3Index(x_dt: op_contract.DType, out_dt: op_contract.DType, m: u32) ?usize {
    for (g.GEMV_MULTI3_TABLE, 0..) |e, i| {
        if (cDtToQs(e.x_dt) == x_dt and cDtToQs(e.out_dt) == out_dt and m >= e.min_m and m <= e.max_m) return i;
    }
    return null;
}

fn validateGemvM3Dims(facts: *const op_contract.Facts(GemvM3Arg), spec: GemvMulti3Spec) op_contract.Error!op_contract.Need(GemvM3Arg, GemvM3Dims) {
    if (spec.b_blk != 64 and spec.b_blk != 128 and spec.b_blk != 256) return error.InvalidShape;
    if (spec.nsg != 2 and spec.nsg != 4 and spec.nsg != 8) return error.InvalidShape;
    const x0f = facts.get(.x0).?;
    const x1f = facts.get(.x1).?;
    const x2f = facts.get(.x2).?;
    const wqf = facts.get(.wq).?;
    const wsf = facts.get(.ws).?;
    const yf = facts.get(.y).?;
    const m = try op_contract.checkedPosDimU32(x0f.shape[0]);
    const k = try op_contract.checkedPosDimU32(x0f.shape[1]);
    const n = try op_contract.checkedPosDimU32(wqf.shape[0]);
    if (m < 1 or m > 16 or n < 3 or k < spec.b_blk or (k % spec.b_blk) != 0 or k > 65536) return error.InvalidShape;
    if (x1f.dtype != x0f.dtype or x2f.dtype != x0f.dtype) return error.InvalidDType;
    if (x1f.shape[0] != m or x1f.shape[1] != k or x2f.shape[0] != m or x2f.shape[1] != k) return error.InvalidShape;
    if (wqf.shape[1] != k or yf.shape[0] != m or yf.shape[1] != n) return error.InvalidShape;
    if (spec.n0 == 0 or spec.n0 >= spec.n01 or spec.n01 >= n) return error.InvalidShape;
    const ridx = selectGemvMulti3Index(x0f.dtype, yf.dtype, m) orelse return error.InvalidDType;
    if (!op_contract.isByteOffsetAligned(x0f, 16) or !op_contract.isByteOffsetAligned(x1f, 16) or
        !op_contract.isByteOffsetAligned(x2f, 16) or !op_contract.isByteOffsetAligned(wqf, 16) or
        !op_contract.isByteOffsetAligned(yf, elemBytes(yf.dtype))) return error.InvalidShape;
    const ws_elems = try checkWsHint8(wsf, spec.is_row_mode, n, k, spec.b_blk);
    const x_elems = try op_contract.checkedMulU64(m, k);
    return .{
        .dims = .{ .row_idx = ridx, .m = m, .n = n, .k = k },
        .elems = .init(.{
            .x0 = x_elems,
            .x1 = x_elems,
            .x2 = x_elems,
            .wq = try op_contract.checkedMulU64(n, k),
            .ws = ws_elems,
            .y = try op_contract.checkedMulU64(m, n),
        }),
    };
}

pub const GEMV_M3_CONTRACT: op_contract.OpContract(GemvM3Arg, Route, GemvMulti3Spec, GemvM3Dims) = .{
    .args = .init(.{
        .x0 = roArg(op_contract.Rank.exact(2), BF16_OR_F32, true),
        .x1 = roArg(op_contract.Rank.exact(2), BF16_OR_F32, true),
        .x2 = roArg(op_contract.Rank.exact(2), BF16_OR_F32, true),
        .wq = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.int8), true),
        .ws = roArg(op_contract.Rank.range(1, 2), op_contract.DTypeSet.only(.float32), true),
        .y = woArg(op_contract.Rank.exact(2), FLOAT_DTYPES, true),
    }),
    .kernels = .init(.{ .metal = &GEMV_M3_KERNELS }),
    .dims = validateGemvM3Dims,
};

pub fn encodeGemvMulti3(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: GemvMulti3Spec,
    x0: qs.Tensor,
    x1: qs.Tensor,
    x2: qs.Tensor,
    wq: qs.Tensor,
    ws: qs.Tensor,
    y: qs.Tensor,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(GemvM3Arg) = .init(.{
        .x0 = x0.facts(),
        .x1 = x1.facts(),
        .x2 = x2.facts(),
        .wq = wq.facts(),
        .ws = ws.facts(),
        .y = y.facts(),
    });
    const v = try op_contract.validate(&GEMV_M3_CONTRACT, .metal, &facts, spec);
    var fc: qs.FnConstants = .none;
    try fc.putUint32(205, v.dims.n);
    try fc.putUint32(206, v.dims.k);
    if (g.GEMV_MULTI3_TABLE[v.dims.row_idx].max_m > 1) try fc.putUint32(207, v.dims.m);
    try fc.putUint32(208, spec.b_blk);
    try fc.putUint32(209, @intFromBool(spec.is_row_mode));
    try fc.putUint32(210, spec.nsg);
    try fc.putUint32(212, spec.n0);
    try fc.putUint32(213, spec.n01);
    const pso = try getPsoFc(dev, cache, GEMV_M3_BUNDLES[v.dims.row_idx], &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < spec.nsg * 32) return error.OccupancyFloorFailed;
    const r0 = comptime g.GEMV_MULTI3_TABLE[0].graph.single;
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(x0, comptime bufSlot(r0, "x0"));
    try enc.setTensorReadOnly(x1, comptime bufSlot(r0, "x1"));
    try enc.setTensorReadOnly(x2, comptime bufSlot(r0, "x2"));
    try enc.setTensorReadOnly(wq, comptime bufSlot(r0, "wq"));
    try enc.setTensorReadOnly(ws, comptime bufSlot(r0, "ws"));
    try enc.setTensor(y, comptime bufSlot(r0, "y"));
    const bn: u32 = spec.nsg * (32 / (spec.b_blk / 16));
    const grid: [3]u32 = .{ ceilDiv(v.dims.n, bn), 1, 1 };
    const tg: [3]u32 = .{ spec.nsg * 32, 1, 1 };
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return makeResult(g.GEMV_MULTI3_TABLE[v.dims.row_idx].id, grid, tg, pso, 0);
}

// =============================================================================
// 5. STEP 3 Fused Rotate + GEMV (`Hint8FusedRotGemvCore`)
// =============================================================================
pub const FusedRotS3Spec = struct {
    b_blk: u32 = 256,
    is_row_mode: bool = false,
};

pub const S3Arg = enum { x, wq, ws, y };
const S3Dims = struct { row_idx: usize, m: u32, n: u32, k: u32, smem: u32 };
const S3_BUNDLES = tableBundles(g.FUSED_ROT_S3_TABLE);
const S3_KERNELS = tableKernelNames(g.FUSED_ROT_S3_TABLE);
comptime {
    assertTableSlotsEqual(g.FUSED_ROT_S3_TABLE, &.{ "x", "wq", "ws", "y" }, false);
}

pub fn selectFusedRotS3Index(x_dt: op_contract.DType, out_dt: op_contract.DType, m: u32) ?usize {
    for (g.FUSED_ROT_S3_TABLE, 0..) |e, i| {
        if (cDtToQs(e.x_dt) == x_dt and cDtToQs(e.out_dt) == out_dt and m >= e.min_m and m <= e.max_m) return i;
    }
    return null;
}

fn validateS3Dims(facts: *const op_contract.Facts(S3Arg), spec: FusedRotS3Spec) op_contract.Error!op_contract.Need(S3Arg, S3Dims) {
    if (spec.b_blk != 64 and spec.b_blk != 128 and spec.b_blk != 256) return error.InvalidShape;
    const xf = facts.get(.x).?;
    const wqf = facts.get(.wq).?;
    const wsf = facts.get(.ws).?;
    const yf = facts.get(.y).?;
    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n = try op_contract.checkedPosDimU32(wqf.shape[0]);
    if (m < 1 or m > 16 or n < 1 or k < spec.b_blk or (k % spec.b_blk) != 0 or k > 65536) return error.InvalidShape;
    if (wqf.shape[1] != k or yf.shape[0] != m or yf.shape[1] != n) return error.InvalidShape;
    const ridx = selectFusedRotS3Index(xf.dtype, yf.dtype, m) orelse return error.InvalidDType;
    const smem = g.FUSED_ROT_S3_TABLE[ridx].smem;
    if (m * spec.b_blk * 4 > smem) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(xf, elemBytes(xf.dtype)) or !op_contract.isByteOffsetAligned(wqf, 16) or
        !op_contract.isByteOffsetAligned(yf, elemBytes(yf.dtype))) return error.InvalidShape;
    const ws_elems = try checkWsHint8(wsf, spec.is_row_mode, n, k, spec.b_blk);
    return .{
        .dims = .{ .row_idx = ridx, .m = m, .n = n, .k = k, .smem = smem },
        .elems = .init(.{
            .x = try op_contract.checkedMulU64(m, k),
            .wq = try op_contract.checkedMulU64(n, k),
            .ws = ws_elems,
            .y = try op_contract.checkedMulU64(m, n),
        }),
    };
}

pub const FUSED_ROT_S3_CONTRACT: op_contract.OpContract(S3Arg, Route, FusedRotS3Spec, S3Dims) = .{
    .args = .init(.{
        .x = roArg(op_contract.Rank.exact(2), FLOAT_DTYPES, true),
        .wq = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.int8), true),
        .ws = roArg(op_contract.Rank.range(1, 2), op_contract.DTypeSet.only(.float32), true),
        .y = woArg(op_contract.Rank.exact(2), FLOAT_DTYPES, true),
    }),
    .kernels = .init(.{ .metal = &S3_KERNELS }),
    .dims = validateS3Dims,
};

pub fn encodeFusedRotS3(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: FusedRotS3Spec,
    x: qs.Tensor,
    wq: qs.Tensor,
    ws: qs.Tensor,
    y: qs.Tensor,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(S3Arg) = .init(.{ .x = x.facts(), .wq = wq.facts(), .ws = ws.facts(), .y = y.facts() });
    const v = try op_contract.validate(&FUSED_ROT_S3_CONTRACT, .metal, &facts, spec);
    var fc: qs.FnConstants = .none;
    try fc.putUint32(205, v.dims.n);
    try fc.putUint32(206, v.dims.k);
    if (g.FUSED_ROT_S3_TABLE[v.dims.row_idx].max_m > 1) try fc.putUint32(207, v.dims.m);
    try fc.putUint32(208, spec.b_blk);
    try fc.putUint32(209, @intFromBool(spec.is_row_mode));
    try fc.putUint32(214, invSqrtF32Bits(spec.b_blk));
    const pso = try getPsoFc(dev, cache, S3_BUNDLES[v.dims.row_idx], &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < 128) return error.OccupancyFloorFailed;
    const r0 = comptime g.FUSED_ROT_S3_TABLE[0].graph.single;
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(x, comptime bufSlot(r0, "x"));
    try enc.setTensorReadOnly(wq, comptime bufSlot(r0, "wq"));
    try enc.setTensorReadOnly(ws, comptime bufSlot(r0, "ws"));
    try enc.setTensor(y, comptime bufSlot(r0, "y"));
    const bn: u32 = 4 * (32 / (spec.b_blk / 16));
    const grid: [3]u32 = .{ ceilDiv(v.dims.n, bn), 1, 1 };
    const tg: [3]u32 = .{ 128, 1, 1 };
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return makeResult(g.FUSED_ROT_S3_TABLE[v.dims.row_idx].id, grid, tg, pso, v.dims.smem);
}

// =============================================================================
// 6. STEP 8 W8A8 B256F Small-M SIMD GEMV (`Hint8I8SmallMGemvCore`)
// =============================================================================
pub const I8SmallMS8Spec = struct {
    nsg: u32 = 4,
};

pub const S8Arg = enum { xq, xs, wq, ws, y };
const S8Dims = struct { row_idx: usize, m: u32, n: u32, k: u32 };
const S8_BUNDLES = tableBundles(g.I8_SMALLM_S8_TABLE);
const S8_KERNELS = tableKernelNames(g.I8_SMALLM_S8_TABLE);
comptime {
    assertTableSlotsEqual(g.I8_SMALLM_S8_TABLE, &.{ "xq", "xs", "wq", "ws", "y" }, false);
}

pub fn selectI8SmallMS8Index(out_dt: op_contract.DType, m: u32) ?usize {
    for (g.I8_SMALLM_S8_TABLE, 0..) |e, i| {
        if (cDtToQs(e.out_dt) == out_dt and m >= e.min_m and m <= e.max_m) return i;
    }
    return null;
}

fn validateS8Dims(facts: *const op_contract.Facts(S8Arg), spec: I8SmallMS8Spec) op_contract.Error!op_contract.Need(S8Arg, S8Dims) {
    if (spec.nsg != 2 and spec.nsg != 4) return error.InvalidShape;
    const xqf = facts.get(.xq).?;
    const xsf = facts.get(.xs).?;
    const wqf = facts.get(.wq).?;
    const wsf = facts.get(.ws).?;
    const yf = facts.get(.y).?;
    const m = try op_contract.checkedPosDimU32(xqf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xqf.shape[1]);
    const n = try op_contract.checkedPosDimU32(wqf.shape[0]);
    if (m < 1 or m > 16 or n < 1 or k < 256 or (k % 256) != 0 or k > 65536) return error.InvalidShape;
    if (wqf.shape[1] != k or xsf.shape[0] != m or xsf.shape[1] != k / 256) return error.InvalidShape;
    if (wsf.shape[0] != k / 256 or wsf.shape[1] != n or yf.shape[0] != m or yf.shape[1] != n) return error.InvalidShape;
    const ridx = selectI8SmallMS8Index(yf.dtype, m) orelse return error.InvalidDType;
    if (!op_contract.isByteOffsetAligned(xqf, 16) or !op_contract.isByteOffsetAligned(xsf, 4) or
        !op_contract.isByteOffsetAligned(wqf, 16) or !op_contract.isByteOffsetAligned(wsf, 4) or
        !op_contract.isByteOffsetAligned(yf, elemBytes(yf.dtype))) return error.InvalidShape;
    return .{
        .dims = .{ .row_idx = ridx, .m = m, .n = n, .k = k },
        .elems = .init(.{
            .xq = try op_contract.checkedMulU64(m, k),
            .xs = try op_contract.checkedMulU64(m, k / 256),
            .wq = try op_contract.checkedMulU64(n, k),
            .ws = try op_contract.checkedMulU64(k / 256, n),
            .y = try op_contract.checkedMulU64(m, n),
        }),
    };
}

pub const I8_SMALLM_S8_CONTRACT: op_contract.OpContract(S8Arg, Route, I8SmallMS8Spec, S8Dims) = .{
    .args = .init(.{
        .xq = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.int8), true),
        .xs = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.float32), true),
        .wq = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.int8), true),
        .ws = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.float32), true),
        .y = woArg(op_contract.Rank.exact(2), FLOAT_DTYPES, true),
    }),
    .kernels = .init(.{ .metal = &S8_KERNELS }),
    .dims = validateS8Dims,
};

pub fn encodeI8SmallMS8(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: I8SmallMS8Spec,
    xq: qs.Tensor,
    xs: qs.Tensor,
    wq: qs.Tensor,
    ws: qs.Tensor,
    y: qs.Tensor,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(S8Arg) = .init(.{ .xq = xq.facts(), .xs = xs.facts(), .wq = wq.facts(), .ws = ws.facts(), .y = y.facts() });
    const v = try op_contract.validate(&I8_SMALLM_S8_CONTRACT, .metal, &facts, spec);
    var fc: qs.FnConstants = .none;
    try fc.putUint32(205, v.dims.n);
    try fc.putUint32(206, v.dims.k);
    if (g.I8_SMALLM_S8_TABLE[v.dims.row_idx].max_m > 1) try fc.putUint32(207, v.dims.m);
    try fc.putUint32(210, spec.nsg);
    const pso = try getPsoFc(dev, cache, S8_BUNDLES[v.dims.row_idx], &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < spec.nsg * 32) return error.OccupancyFloorFailed;
    const r0 = comptime g.I8_SMALLM_S8_TABLE[0].graph.single;
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(xq, comptime bufSlot(r0, "xq"));
    try enc.setTensorReadOnly(xs, comptime bufSlot(r0, "xs"));
    try enc.setTensorReadOnly(wq, comptime bufSlot(r0, "wq"));
    try enc.setTensorReadOnly(ws, comptime bufSlot(r0, "ws"));
    try enc.setTensor(y, comptime bufSlot(r0, "y"));
    const grid: [3]u32 = .{ ceilDiv(v.dims.n, spec.nsg * 2), 1, 1 };
    const tg: [3]u32 = .{ spec.nsg * 32, 1, 1 };
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return makeResult(g.I8_SMALLM_S8_TABLE[v.dims.row_idx].id, grid, tg, pso, 0);
}

// =============================================================================
// 7. STEP 11 SwiGLU + FWHT256 + HINT8 GEMV (`Hint8SwigluRotGemvCore`, K=512, M=1..4)
// =============================================================================
pub const S11Arg = enum { x_gu, wq, ws, y };
const S11Dims = struct { row_idx: usize, m: u32, n: u32 };
const S11_BUNDLES = tableBundles(g.SWIGLU_ROT_S11_TABLE);
const S11_KERNELS = tableKernelNames(g.SWIGLU_ROT_S11_TABLE);
comptime {
    assertTableSlotsEqual(g.SWIGLU_ROT_S11_TABLE, &.{ "x_gu", "wq", "ws", "y" }, false);
}

pub fn selectSwigluRotS11Index(x_dt: op_contract.DType, out_dt: op_contract.DType) ?usize {
    for (g.SWIGLU_ROT_S11_TABLE, 0..) |e, i| {
        if (cDtToQs(e.x_dt) == x_dt and cDtToQs(e.out_dt) == out_dt) return i;
    }
    return null;
}

fn validateS11Dims(facts: *const op_contract.Facts(S11Arg), _: void) op_contract.Error!op_contract.Need(S11Arg, S11Dims) {
    const xf = facts.get(.x_gu).?;
    const wqf = facts.get(.wq).?;
    const wsf = facts.get(.ws).?;
    const yf = facts.get(.y).?;
    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const n = try op_contract.checkedPosDimU32(wqf.shape[0]);
    if (m < 1 or m > 4 or xf.shape[1] != 1024 or n < 1 or wqf.shape[1] != 512) return error.InvalidShape;
    if (wsf.shape[0] != 2 or wsf.shape[1] != n or yf.shape[0] != m or yf.shape[1] != n) return error.InvalidShape;
    const ridx = selectSwigluRotS11Index(xf.dtype, yf.dtype) orelse return error.InvalidDType;
    if (!op_contract.isByteOffsetAligned(xf, elemBytes(xf.dtype) * 4) or !op_contract.isByteOffsetAligned(wqf, 16) or
        !op_contract.isByteOffsetAligned(wsf, 4) or !op_contract.isByteOffsetAligned(yf, elemBytes(yf.dtype))) return error.InvalidShape;
    return .{
        .dims = .{ .row_idx = ridx, .m = m, .n = n },
        .elems = .init(.{
            .x_gu = try op_contract.checkedMulU64(m, 1024),
            .wq = try op_contract.checkedMulU64(n, 512),
            .ws = try op_contract.checkedMulU64(2, n),
            .y = try op_contract.checkedMulU64(m, n),
        }),
    };
}

pub const SWIGLU_ROT_S11_CONTRACT: op_contract.OpContract(S11Arg, Route, void, S11Dims) = .{
    .args = .init(.{
        .x_gu = roArg(op_contract.Rank.exact(2), FLOAT_DTYPES, true),
        .wq = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.int8), true),
        .ws = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.float32), true),
        .y = woArg(op_contract.Rank.exact(2), FLOAT_DTYPES, true),
    }),
    .kernels = .init(.{ .metal = &S11_KERNELS }),
    .dims = validateS11Dims,
};

pub fn encodeSwigluRotS11(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    x_gu: qs.Tensor,
    wq: qs.Tensor,
    ws: qs.Tensor,
    y: qs.Tensor,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(S11Arg) = .init(.{ .x_gu = x_gu.facts(), .wq = wq.facts(), .ws = ws.facts(), .y = y.facts() });
    const v = try op_contract.validate(&SWIGLU_ROT_S11_CONTRACT, .metal, &facts, {});
    var fc: qs.FnConstants = .none;
    try fc.putUint32(205, v.dims.n);
    try fc.putUint32(207, v.dims.m);
    const pso = try getPsoFc(dev, cache, S11_BUNDLES[v.dims.row_idx], &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < 128) return error.OccupancyFloorFailed;
    const r0 = comptime g.SWIGLU_ROT_S11_TABLE[0].graph.single;
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(x_gu, comptime bufSlot(r0, "x_gu"));
    try enc.setTensorReadOnly(wq, comptime bufSlot(r0, "wq"));
    try enc.setTensorReadOnly(ws, comptime bufSlot(r0, "ws"));
    try enc.setTensor(y, comptime bufSlot(r0, "y"));
    const grid: [3]u32 = .{ ceilDiv(v.dims.n, 8), 1, 1 };
    const tg: [3]u32 = .{ 128, 1, 1 };
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return makeResult(g.SWIGLU_ROT_S11_TABLE[v.dims.row_idx].id, grid, tg, pso, 4096);
}

// =============================================================================
// 8. STEP 18 Affine Q4-G64 GEMV (`Hint8Q4G64AffineGemvCore`)
// =============================================================================
pub const Q4AffineS18Spec = struct {
    stage_x: bool = false,
    sum64_tg: bool = false,
};

pub const S18Arg = enum { x_rot, w, scales, biases, y };
const S18Dims = struct { row_idx: usize, m: u32, n: u32, k: u32, smem: u32 };
const S18_BUNDLES = tableBundles(g.Q4_AFFINE_S18_TABLE);
const S18_KERNELS = tableKernelNames(g.Q4_AFFINE_S18_TABLE);
comptime {
    assertTableSlotsEqual(g.Q4_AFFINE_S18_TABLE, &.{ "x_rot", "w", "scales", "biases", "y" }, false);
}

pub fn selectQ4AffineS18Index(x_dt: op_contract.DType, sb_dt: op_contract.DType, out_dt: op_contract.DType, staged: bool) ?usize {
    for (g.Q4_AFFINE_S18_TABLE, 0..) |e, i| {
        if (e.staged == staged and cDtToQs(e.x_dt) == x_dt and cDtToQs(e.sb_dt) == sb_dt and cDtToQs(e.out_dt) == out_dt) return i;
    }
    return null;
}

fn validateS18Dims(facts: *const op_contract.Facts(S18Arg), spec: Q4AffineS18Spec) op_contract.Error!op_contract.Need(S18Arg, S18Dims) {
    if (spec.sum64_tg and !spec.stage_x) return error.InvalidShape;
    const xf = facts.get(.x_rot).?;
    const wf = facts.get(.w).?;
    const sf = facts.get(.scales).?;
    const bf = facts.get(.biases).?;
    const yf = facts.get(.y).?;
    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n = try op_contract.checkedPosDimU32(wf.shape[0]);
    if (m < 1 or m > 16 or n < 1 or k < 256 or (k % 256) != 0 or k > 65536) return error.InvalidShape;
    if (wf.shape[1] != k / 8 or sf.shape[0] != n or sf.shape[1] != k / 64) return error.InvalidShape;
    if (bf.shape[0] != n or bf.shape[1] != k / 64 or yf.shape[0] != m or yf.shape[1] != n) return error.InvalidShape;
    if (sf.dtype != bf.dtype) return error.InvalidDType;

    const ridx = selectQ4AffineS18Index(xf.dtype, sf.dtype, yf.dtype, spec.stage_x) orelse return error.InvalidDType;
    const smem = g.Q4_AFFINE_S18_TABLE[ridx].smem;
    if (spec.stage_x) {
        const smem_x: usize = @as(usize, m) * @as(usize, k / 4) * 8;
        const smem_sum: usize = if (spec.sum64_tg) @as(usize, m) * @as(usize, k / 64) * 4 else 0;
        if (smem_x + smem_sum > smem) return error.InvalidShape;
    }
    // Strict 16-byte alignment for `uint4` weight loads (`hint8_decode.metal:5994,6002`).
    if (!op_contract.isByteOffsetAligned(xf, elemBytes(xf.dtype) * 4) or
        !op_contract.isByteOffsetAligned(wf, 16) or
        !op_contract.isByteOffsetAligned(sf, elemBytes(sf.dtype)) or
        !op_contract.isByteOffsetAligned(bf, elemBytes(bf.dtype)) or
        !op_contract.isByteOffsetAligned(yf, elemBytes(yf.dtype))) return error.InvalidShape;

    const sb_elems = try op_contract.checkedMulU64(n, k / 64);
    return .{
        .dims = .{ .row_idx = ridx, .m = m, .n = n, .k = k, .smem = smem },
        .elems = .init(.{
            .x_rot = try op_contract.checkedMulU64(m, k),
            .w = try op_contract.checkedMulU64(n, k / 8),
            .scales = sb_elems,
            .biases = sb_elems,
            .y = try op_contract.checkedMulU64(m, n),
        }),
    };
}

pub const Q4_AFFINE_S18_CONTRACT: op_contract.OpContract(S18Arg, Route, Q4AffineS18Spec, S18Dims) = .{
    .args = .init(.{
        .x_rot = roArg(op_contract.Rank.exact(2), FLOAT_DTYPES, true),
        .w = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.uint32), true),
        .scales = roArg(op_contract.Rank.exact(2), FLOAT_DTYPES, true),
        .biases = roArg(op_contract.Rank.exact(2), FLOAT_DTYPES, true),
        .y = woArg(op_contract.Rank.exact(2), FLOAT_DTYPES, true),
    }),
    .kernels = .init(.{ .metal = &S18_KERNELS }),
    .dims = validateS18Dims,
};

pub fn encodeQ4AffineS18(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Q4AffineS18Spec,
    x_rot: qs.Tensor,
    w: qs.Tensor,
    scales: qs.Tensor,
    biases: qs.Tensor,
    y: qs.Tensor,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(S18Arg) = .init(.{
        .x_rot = x_rot.facts(),
        .w = w.facts(),
        .scales = scales.facts(),
        .biases = biases.facts(),
        .y = y.facts(),
    });
    const v = try op_contract.validate(&Q4_AFFINE_S18_CONTRACT, .metal, &facts, spec);
    var fc: qs.FnConstants = .none;
    try fc.putUint32(205, v.dims.n);
    try fc.putUint32(206, v.dims.k);
    try fc.putUint32(207, v.dims.m);
    if (spec.stage_x) {
        try fc.putUint32(215, 1);
        try fc.putUint32(216, @intFromBool(spec.sum64_tg));
    }
    const pso = try getPsoFc(dev, cache, S18_BUNDLES[v.dims.row_idx], &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < 128) return error.OccupancyFloorFailed;
    const r0 = comptime g.Q4_AFFINE_S18_TABLE[0].graph.single;
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(x_rot, comptime bufSlot(r0, "x_rot"));
    try enc.setTensorReadOnly(w, comptime bufSlot(r0, "w"));
    try enc.setTensorReadOnly(scales, comptime bufSlot(r0, "scales"));
    try enc.setTensorReadOnly(biases, comptime bufSlot(r0, "biases"));
    try enc.setTensor(y, comptime bufSlot(r0, "y"));
    const grid: [3]u32 = .{ ceilDiv(v.dims.n, 16), 1, 1 };
    const tg: [3]u32 = .{ 128, 1, 1 };
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return makeResult(g.Q4_AFFINE_S18_TABLE[v.dims.row_idx].id, grid, tg, pso, v.dims.smem);
}

// =============================================================================
// 9. LM-Head STEP 6 (`Hint8BlockArgmaxCore`)
// =============================================================================
pub const LmhS6Spec = struct {
    b_blk: u32 = 256,
    vocab: u32,
    is_row_mode: bool = false,
    has_mask: bool = false,
    fast_mode: u8 = 0, // 0..3
    logit_dt: op_contract.DType = .bfloat16,
    softcap: f32 = 0.0,
};

pub const LmhS6Arg = enum { x_rot, wq, ws, mask, out_v, out_i };
const LmhS6Dims = struct { row_idx: usize, m: u32, n_tot: u32, k: u32, num_tgs: u32, nsg: u32, out_dt_code: u32, smem: u32 };
pub const LMH_S6_BUNDLES = tableBundles(g.LMH_S6_TABLE);
const LMH_S6_KERNELS = tableKernelNames(g.LMH_S6_TABLE);
comptime {
    assertTableSlotsEqual(g.LMH_S6_TABLE, &.{ "x_rot", "wq", "ws", "mask", "out_v", "out_i" }, true);
}

pub fn selectLmhS6Index(x_dt: op_contract.DType, m: u32) ?usize {
    for (g.LMH_S6_TABLE, 0..) |e, i| {
        if (cDtToQs(e.x_dt) == x_dt and m >= e.min_m and m <= e.max_m) return i;
    }
    return null;
}

pub fn lmhS6Geometry(b_blk: u32, fast_mode: u8) struct { nsg: u32, bn: u32 } {
    const nsg: u32 = if (fast_mode == 1 or fast_mode == 3) 4 else 8;
    const rpt: u32 = if (fast_mode == 1 or fast_mode == 2) 2 else 1;
    const lpr: u32 = b_blk / 16;
    return .{ .nsg = nsg, .bn = nsg * (32 / lpr) * rpt };
}

fn validateLmhS6Dims(facts: *const op_contract.Facts(LmhS6Arg), spec: LmhS6Spec) op_contract.Error!op_contract.Need(LmhS6Arg, LmhS6Dims) {
    if (spec.b_blk != 64 and spec.b_blk != 128 and spec.b_blk != 256) return error.InvalidShape;
    if (spec.fast_mode > 3) return error.InvalidShape;
    const out_code = try qsDtToOutCode(spec.logit_dt);
    const xf = facts.get(.x_rot).?;
    const wqf = facts.get(.wq).?;
    const wsf = facts.get(.ws).?;
    const mf = facts.get(.mask).?;
    const ovf = facts.get(.out_v).?;
    const oif = facts.get(.out_i).?;
    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n_tot = try op_contract.checkedPosDimU32(wqf.shape[0]);
    if (m < 1 or m > 16 or k < spec.b_blk or (k % spec.b_blk) != 0 or wqf.shape[1] != k) return error.InvalidShape;
    if (spec.vocab == 0 or spec.vocab > n_tot) return error.InvalidShape;
    const geom = lmhS6Geometry(spec.b_blk, spec.fast_mode);
    const num_tgs = ceilDiv(spec.vocab, geom.bn);
    if (ovf.shape[0] != m or ovf.shape[1] != num_tgs or oif.shape[0] != m or oif.shape[1] != num_tgs) return error.InvalidShape;
    if (spec.has_mask and mf.shape[0] < spec.vocab) return error.InvalidShape;
    const ridx = selectLmhS6Index(xf.dtype, m) orelse return error.InvalidDType;
    if (!op_contract.isByteOffsetAligned(xf, 16) or !op_contract.isByteOffsetAligned(wqf, 16) or
        !op_contract.isByteOffsetAligned(ovf, 4) or !op_contract.isByteOffsetAligned(oif, 4)) return error.InvalidShape;
    const ws_elems = try checkWsHint8(wsf, spec.is_row_mode, n_tot, k, spec.b_blk);
    const out_elems = try op_contract.checkedMulU64(m, num_tgs);
    return .{
        .dims = .{ .row_idx = ridx, .m = m, .n_tot = n_tot, .k = k, .num_tgs = num_tgs, .nsg = geom.nsg, .out_dt_code = out_code, .smem = g.LMH_S6_TABLE[ridx].smem },
        .elems = .init(.{
            .x_rot = try op_contract.checkedMulU64(m, k),
            .wq = try op_contract.checkedMulU64(n_tot, k),
            .ws = ws_elems,
            .mask = if (spec.has_mask) spec.vocab else 1,
            .out_v = out_elems,
            .out_i = out_elems,
        }),
    };
}

pub const LMH_S6_CONTRACT: op_contract.OpContract(LmhS6Arg, Route, LmhS6Spec, LmhS6Dims) = .{
    .args = .init(.{
        .x_rot = roArg(op_contract.Rank.exact(2), FLOAT_DTYPES, true),
        .wq = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.int8), true),
        .ws = roArg(op_contract.Rank.range(1, 2), op_contract.DTypeSet.only(.float32), true),
        .mask = roArg(op_contract.Rank.exact(1), ALL_RO_U8, true),
        .out_v = woArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.float32), true),
        .out_i = woArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.int32), true),
    }),
    .kernels = .init(.{ .metal = &LMH_S6_KERNELS }),
    .dims = validateLmhS6Dims,
};

pub fn encodeLmhS6WithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: LmhS6Spec,
    x_rot: qs.Tensor,
    wq: qs.Tensor,
    ws: qs.Tensor,
    mask: qs.Tensor,
    out_v: qs.Tensor,
    out_i: qs.Tensor,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS6Arg) = .init(.{
        .x_rot = x_rot.facts(),
        .wq = wq.facts(),
        .ws = ws.facts(),
        .mask = mask.facts(),
        .out_v = out_v.facts(),
        .out_i = out_i.facts(),
    });
    const v = try op_contract.validate(&LMH_S6_CONTRACT, .metal, &facts, spec);
    if (pso.kernel_id != op_contract.kernelId(LMH_S6_BUNDLES[v.dims.row_idx].fn_name_z)) return error.InvalidShape;
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < v.dims.nsg * 32) return error.OccupancyFloorFailed;
    const sc = softcapBits(spec.softcap);
    const p: g.PkgESoftcapParams = .{ .softcap_bits = sc.cap, .inv_softcap_bits = sc.inv_cap };
    const r0 = comptime g.LMH_S6_TABLE[0].graph.single;
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(x_rot, comptime bufSlot(r0, "x_rot"));
    try enc.setTensorReadOnly(wq, comptime bufSlot(r0, "wq"));
    try enc.setTensorReadOnly(ws, comptime bufSlot(r0, "ws"));
    try enc.setTensorReadOnly(mask, comptime bufSlot(r0, "mask"));
    try enc.setTensor(out_v, comptime bufSlot(r0, "out_v"));
    try enc.setTensor(out_i, comptime bufSlot(r0, "out_i"));
    try enc.setValue(g.PkgESoftcapParams, &p, comptime paramsSlot(r0));
    const grid: [3]u32 = .{ v.dims.num_tgs, 1, 1 };
    const tg: [3]u32 = .{ v.dims.nsg * 32, 1, 1 };
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return makeResult(g.LMH_S6_TABLE[v.dims.row_idx].id, grid, tg, pso, v.dims.smem);
}

pub fn encodeLmhS6(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: LmhS6Spec,
    x_rot: qs.Tensor,
    wq: qs.Tensor,
    ws: qs.Tensor,
    mask: qs.Tensor,
    out_v: qs.Tensor,
    out_i: qs.Tensor,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS6Arg) = .init(.{
        .x_rot = x_rot.facts(),
        .wq = wq.facts(),
        .ws = ws.facts(),
        .mask = mask.facts(),
        .out_v = out_v.facts(),
        .out_i = out_i.facts(),
    });
    const v = try op_contract.validate(&LMH_S6_CONTRACT, .metal, &facts, spec);
    var fc: qs.FnConstants = .none;
    try fc.putUint32(205, v.dims.n_tot);
    try fc.putUint32(206, v.dims.k);
    if (g.LMH_S6_TABLE[v.dims.row_idx].max_m > 1) {
        try fc.putUint32(207, v.dims.m);
        try fc.putUint32(218, v.dims.num_tgs);
    }
    try fc.putUint32(208, spec.b_blk);
    try fc.putUint32(209, @intFromBool(spec.is_row_mode));
    try fc.putUint32(211, spec.fast_mode);
    try fc.putUint32(217, spec.vocab);
    try fc.putUint32(222, @intFromBool(spec.has_mask));
    try fc.putUint32(223, v.dims.out_dt_code);
    const pso = try getPsoFc(dev, cache, LMH_S6_BUNDLES[v.dims.row_idx], &fc);
    return encodeLmhS6WithPso(enc, pso, spec, x_rot, wq, ws, mask, out_v, out_i);
}

// =============================================================================
// 10. LM-Head STEP 7 (`Hint8BlockArgmaxReduceCore`)
// =============================================================================
pub const LmhS7Spec = struct {
    vocab: u32,
    shards: u32,
};

pub const LmhS7Arg = enum { out_v, out_i, pmass };
const LmhS7Dims = struct { m: u32, num_tgs: u32 };
const LMH_S7_BUNDLE = makeBundle("nax_int8_pkg_e_lmh_s7_pass2");

fn validateLmhS7Dims(facts: *const op_contract.Facts(LmhS7Arg), spec: LmhS7Spec) op_contract.Error!op_contract.Need(LmhS7Arg, LmhS7Dims) {
    if (spec.vocab == 0 or spec.shards == 0) return error.InvalidShape;
    const ovf = facts.get(.out_v).?;
    const oif = facts.get(.out_i).?;
    const pf = facts.get(.pmass).?;
    const m = try op_contract.checkedPosDimU32(ovf.shape[0]);
    const num_tgs = try op_contract.checkedPosDimU32(ovf.shape[1]);
    if (m == 0 or num_tgs == 0 or oif.shape[0] != m or oif.shape[1] != num_tgs) return error.InvalidShape;
    if (pf.shape[0] != m or pf.shape[1] != spec.shards or pf.shape[2] != 4) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(ovf, 4) or !op_contract.isByteOffsetAligned(oif, 4) or
        !op_contract.isByteOffsetAligned(pf, 4)) return error.InvalidShape;
    const in_elems = try op_contract.checkedMulU64(m, num_tgs);
    return .{
        .dims = .{ .m = m, .num_tgs = num_tgs },
        .elems = .init(.{
            .out_v = in_elems,
            .out_i = in_elems,
            .pmass = try op_contract.checkedMulU64(try op_contract.checkedMulU64(m, spec.shards), 4),
        }),
    };
}

pub const LMH_S7_CONTRACT: op_contract.OpContract(LmhS7Arg, Route, LmhS7Spec, LmhS7Dims) = .{
    .args = .init(.{
        .out_v = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.float32), true),
        .out_i = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.int32), true),
        .pmass = woArg(op_contract.Rank.exact(3), op_contract.DTypeSet.only(.float32), true),
    }),
    .kernels = .init(.{ .metal = &.{LMH_S7_BUNDLE.fn_name_z} }),
    .dims = validateLmhS7Dims,
};

pub fn encodeLmhS7(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: LmhS7Spec,
    out_v: qs.Tensor,
    out_i: qs.Tensor,
    pmass: qs.Tensor,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS7Arg) = .init(.{ .out_v = out_v.facts(), .out_i = out_i.facts(), .pmass = pmass.facts() });
    const v = try op_contract.validate(&LMH_S7_CONTRACT, .metal, &facts, spec);
    var fc: qs.FnConstants = .none;
    try fc.putUint32(217, spec.vocab);
    try fc.putUint32(218, v.dims.num_tgs);
    try fc.putUint32(219, spec.shards);
    const pso = try getPsoFc(dev, cache, LMH_S7_BUNDLE, &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < 256) return error.OccupancyFloorFailed;
    const r0 = comptime g.graph_lmh_s7_pass2.single;
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(out_v, comptime bufSlot(r0, "out_v"));
    try enc.setTensorReadOnly(out_i, comptime bufSlot(r0, "out_i"));
    try enc.setTensor(pmass, comptime bufSlot(r0, "pmass"));
    const grid: [3]u32 = .{ spec.shards, v.dims.m, 1 };
    const tg: [3]u32 = .{ 256, 1, 1 };
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return makeResult("nax_int8_pkg_e_lmh_s7_pass2", grid, tg, pso, 64);
}

// =============================================================================
// 11. LM-Head STEP 9 (`Hint8ToQ4G64Core`)
// =============================================================================
pub const LmhS9Arg = enum { wq, ws, wq_q4, ws_q4 };
const LmhS9Dims = struct { n: u32, k: u32 };
const LMH_S9_BUNDLE = makeBundle("nax_int8_pkg_e_lmh_s9_h8_to_q4");

fn validateLmhS9Dims(facts: *const op_contract.Facts(LmhS9Arg), _: void) op_contract.Error!op_contract.Need(LmhS9Arg, LmhS9Dims) {
    const wqf = facts.get(.wq).?;
    const wsf = facts.get(.ws).?;
    const q4f = facts.get(.wq_q4).?;
    const s4f = facts.get(.ws_q4).?;
    const n = try op_contract.checkedPosDimU32(wqf.shape[0]);
    const k = try op_contract.checkedPosDimU32(wqf.shape[1]);
    if (n == 0 or k < 256 or (k % 256) != 0) return error.InvalidShape;
    if (wsf.shape[0] != k / 256 or wsf.shape[1] != n) return error.InvalidShape;
    if (q4f.shape[0] != n or q4f.shape[1] != k / 2) return error.InvalidShape;
    if (s4f.shape[0] != n or s4f.shape[1] != k / 64) return error.InvalidShape;
    // Strict 16-byte alignment for `uint4` loads (`wq`) and stores (`wq_q4`).
    if (!op_contract.isByteOffsetAligned(wqf, 16) or !op_contract.isByteOffsetAligned(wsf, 4) or
        !op_contract.isByteOffsetAligned(q4f, 16) or !op_contract.isByteOffsetAligned(s4f, 2)) return error.InvalidShape;
    return .{
        .dims = .{ .n = n, .k = k },
        .elems = .init(.{
            .wq = try op_contract.checkedMulU64(n, k),
            .ws = try op_contract.checkedMulU64(k / 256, n),
            .wq_q4 = try op_contract.checkedMulU64(n, k / 2),
            .ws_q4 = try op_contract.checkedMulU64(n, k / 64),
        }),
    };
}

pub const LMH_S9_CONTRACT: op_contract.OpContract(LmhS9Arg, Route, void, LmhS9Dims) = .{
    .args = .init(.{
        .wq = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.int8), true),
        .ws = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.float32), true),
        .wq_q4 = woArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.uint8), true),
        .ws_q4 = woArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.float16), true),
    }),
    .kernels = .init(.{ .metal = &.{LMH_S9_BUNDLE.fn_name_z} }),
    .dims = validateLmhS9Dims,
};

pub fn encodeLmhS9(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    wq: qs.Tensor,
    ws: qs.Tensor,
    wq_q4: qs.Tensor,
    ws_q4: qs.Tensor,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS9Arg) = .init(.{ .wq = wq.facts(), .ws = ws.facts(), .wq_q4 = wq_q4.facts(), .ws_q4 = ws_q4.facts() });
    const v = try op_contract.validate(&LMH_S9_CONTRACT, .metal, &facts, {});
    var fc: qs.FnConstants = .none;
    try fc.putUint32(205, v.dims.n);
    try fc.putUint32(206, v.dims.k);
    const pso = try getPsoFc(dev, cache, LMH_S9_BUNDLE, &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < 256) return error.OccupancyFloorFailed;
    const r0 = comptime g.graph_lmh_s9_h8_to_q4.single;
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(wq, comptime bufSlot(r0, "wq"));
    try enc.setTensorReadOnly(ws, comptime bufSlot(r0, "ws"));
    try enc.setTensor(wq_q4, comptime bufSlot(r0, "wq_q4"));
    try enc.setTensor(ws_q4, comptime bufSlot(r0, "ws_q4"));
    const total_g = try op_contract.checkedMulU64(v.dims.n, v.dims.k / 64);
    if (total_g > std.math.maxInt(u32)) return error.InvalidShape;
    const grid: [3]u32 = .{ ceilDiv(@intCast(total_g), 256), 1, 1 };
    const tg: [3]u32 = .{ 256, 1, 1 };
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return makeResult("nax_int8_pkg_e_lmh_s9_h8_to_q4", grid, tg, pso, 0);
}

// =============================================================================
// 12. LM-Head STEP 10 (`Q4G64BlockArgmaxCore`) & STEP 12 (`Q4G64TopKPass1Core`)
// =============================================================================
pub const LmhS10Spec = struct {
    vocab: u32,
    has_mask: bool = false,
    logit_dt: op_contract.DType = .bfloat16,
    softcap: f32 = 0.0,
};

pub const LmhS10Arg = enum { x_rot, wq_q4, ws_q4, mask, out_v, out_i };
const LmhS10Dims = struct { row_idx: usize, m: u32, k: u32, num_tgs: u32, out_dt_code: u32, smem: u32 };
const LMH_S10_BUNDLES = tableBundles(g.LMH_S10_TABLE);
const LMH_S10_KERNELS = tableKernelNames(g.LMH_S10_TABLE);
comptime {
    assertTableSlotsEqual(g.LMH_S10_TABLE, &.{ "x_rot", "wq_q4", "ws_q4", "mask", "out_v", "out_i" }, true);
}

pub fn selectLmhS10Index(x_dt: op_contract.DType, m: u32) ?usize {
    for (g.LMH_S10_TABLE, 0..) |e, i| {
        if (cDtToQs(e.x_dt) == x_dt and m >= e.min_m and m <= e.max_m) return i;
    }
    return null;
}

fn validateLmhS10Dims(facts: *const op_contract.Facts(LmhS10Arg), spec: LmhS10Spec) op_contract.Error!op_contract.Need(LmhS10Arg, LmhS10Dims) {
    const out_code = try qsDtToOutCode(spec.logit_dt);
    const xf = facts.get(.x_rot).?;
    const q4f = facts.get(.wq_q4).?;
    const s4f = facts.get(.ws_q4).?;
    const mf = facts.get(.mask).?;
    const ovf = facts.get(.out_v).?;
    const oif = facts.get(.out_i).?;
    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n_tot = try op_contract.checkedPosDimU32(q4f.shape[0]);
    if (m < 1 or m > 16 or k < 256 or (k % 256) != 0) return error.InvalidShape;
    if (q4f.shape[1] != k / 2 or s4f.shape[0] != n_tot or s4f.shape[1] != k / 64) return error.InvalidShape;
    if (spec.vocab == 0 or spec.vocab > n_tot) return error.InvalidShape;
    const num_tgs = ceilDiv(spec.vocab, 32);
    if (ovf.shape[0] != m or ovf.shape[1] != num_tgs or oif.shape[0] != m or oif.shape[1] != num_tgs) return error.InvalidShape;
    if (spec.has_mask and mf.shape[0] < spec.vocab) return error.InvalidShape;
    const ridx = selectLmhS10Index(xf.dtype, m) orelse return error.InvalidDType;
    if (!op_contract.isByteOffsetAligned(xf, elemBytes(xf.dtype) * 4) or !op_contract.isByteOffsetAligned(q4f, 16) or
        !op_contract.isByteOffsetAligned(s4f, 2) or !op_contract.isByteOffsetAligned(ovf, 4) or
        !op_contract.isByteOffsetAligned(oif, 4)) return error.InvalidShape;
    const out_elems = try op_contract.checkedMulU64(m, num_tgs);
    return .{
        .dims = .{ .row_idx = ridx, .m = m, .k = k, .num_tgs = num_tgs, .out_dt_code = out_code, .smem = g.LMH_S10_TABLE[ridx].smem },
        .elems = .init(.{
            .x_rot = try op_contract.checkedMulU64(m, k),
            .wq_q4 = try op_contract.checkedMulU64(n_tot, k / 2),
            .ws_q4 = try op_contract.checkedMulU64(n_tot, k / 64),
            .mask = if (spec.has_mask) spec.vocab else 1,
            .out_v = out_elems,
            .out_i = out_elems,
        }),
    };
}

pub const LMH_S10_CONTRACT: op_contract.OpContract(LmhS10Arg, Route, LmhS10Spec, LmhS10Dims) = .{
    .args = .init(.{
        .x_rot = roArg(op_contract.Rank.exact(2), FLOAT_DTYPES, true),
        .wq_q4 = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.uint8), true),
        .ws_q4 = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.float16), true),
        .mask = roArg(op_contract.Rank.exact(1), ALL_RO_U8, true),
        .out_v = woArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.float32), true),
        .out_i = woArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.int32), true),
    }),
    .kernels = .init(.{ .metal = &LMH_S10_KERNELS }),
    .dims = validateLmhS10Dims,
};

pub fn encodeLmhS10(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: LmhS10Spec,
    x_rot: qs.Tensor,
    wq_q4: qs.Tensor,
    ws_q4: qs.Tensor,
    mask: qs.Tensor,
    out_v: qs.Tensor,
    out_i: qs.Tensor,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS10Arg) = .init(.{
        .x_rot = x_rot.facts(),
        .wq_q4 = wq_q4.facts(),
        .ws_q4 = ws_q4.facts(),
        .mask = mask.facts(),
        .out_v = out_v.facts(),
        .out_i = out_i.facts(),
    });
    const v = try op_contract.validate(&LMH_S10_CONTRACT, .metal, &facts, spec);
    var fc: qs.FnConstants = .none;
    try fc.putUint32(206, v.dims.k);
    if (g.LMH_S10_TABLE[v.dims.row_idx].max_m > 1) {
        try fc.putUint32(207, v.dims.m);
        try fc.putUint32(218, v.dims.num_tgs);
    }
    try fc.putUint32(217, spec.vocab);
    try fc.putUint32(222, @intFromBool(spec.has_mask));
    try fc.putUint32(223, v.dims.out_dt_code);
    const pso = try getPsoFc(dev, cache, LMH_S10_BUNDLES[v.dims.row_idx], &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < 256) return error.OccupancyFloorFailed;
    const sc = softcapBits(spec.softcap);
    const p: g.PkgESoftcapParams = .{ .softcap_bits = sc.cap, .inv_softcap_bits = sc.inv_cap };
    const r0 = comptime g.LMH_S10_TABLE[0].graph.single;
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(x_rot, comptime bufSlot(r0, "x_rot"));
    try enc.setTensorReadOnly(wq_q4, comptime bufSlot(r0, "wq_q4"));
    try enc.setTensorReadOnly(ws_q4, comptime bufSlot(r0, "ws_q4"));
    try enc.setTensorReadOnly(mask, comptime bufSlot(r0, "mask"));
    try enc.setTensor(out_v, comptime bufSlot(r0, "out_v"));
    try enc.setTensor(out_i, comptime bufSlot(r0, "out_i"));
    try enc.setValue(g.PkgESoftcapParams, &p, comptime paramsSlot(r0));
    const grid: [3]u32 = .{ v.dims.num_tgs, 1, 1 };
    const tg: [3]u32 = .{ 256, 1, 1 };
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return makeResult(g.LMH_S10_TABLE[v.dims.row_idx].id, grid, tg, pso, v.dims.smem);
}

pub const LmhS12Spec = struct {
    vocab: u32,
    topk: u32,
    has_mask: bool = false,
    logit_dt: op_contract.DType = .bfloat16,
    softcap: f32 = 0.0,
};

pub const LmhS12Arg = enum { x_rot, wq_q4, ws_q4, mask, out_v, out_i, out_max, out_sum };
const LmhS12Dims = struct { row_idx: usize, m: u32, k: u32, num_tgs: u32, out_dt_code: u32, smem: u32 };
const LMH_S12_BUNDLES = tableBundles(g.LMH_S12_TABLE);
const LMH_S12_KERNELS = tableKernelNames(g.LMH_S12_TABLE);
comptime {
    assertTableSlotsEqual(g.LMH_S12_TABLE, &.{ "x_rot", "wq_q4", "ws_q4", "mask", "out_v", "out_i", "out_max", "out_sum" }, true);
}

pub fn selectLmhS12Index(x_dt: op_contract.DType, m: u32) ?usize {
    for (g.LMH_S12_TABLE, 0..) |e, i| {
        if (cDtToQs(e.x_dt) == x_dt and m >= e.min_m and m <= e.max_m) return i;
    }
    return null;
}

fn validateLmhS12Dims(facts: *const op_contract.Facts(LmhS12Arg), spec: LmhS12Spec) op_contract.Error!op_contract.Need(LmhS12Arg, LmhS12Dims) {
    const out_code = try qsDtToOutCode(spec.logit_dt);
    if (spec.topk < 1 or spec.topk > 8 or spec.topk > spec.vocab) return error.InvalidShape;
    const xf = facts.get(.x_rot).?;
    const q4f = facts.get(.wq_q4).?;
    const s4f = facts.get(.ws_q4).?;
    const mf = facts.get(.mask).?;
    const ovf = facts.get(.out_v).?;
    const oif = facts.get(.out_i).?;
    const omf = facts.get(.out_max).?;
    const osf = facts.get(.out_sum).?;
    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n_tot = try op_contract.checkedPosDimU32(q4f.shape[0]);
    if (m < 1 or m > 16 or k < 256 or (k % 256) != 0) return error.InvalidShape;
    if (q4f.shape[1] != k / 2 or s4f.shape[0] != n_tot or s4f.shape[1] != k / 64) return error.InvalidShape;
    if (spec.vocab == 0 or spec.vocab > n_tot) return error.InvalidShape;
    const num_tgs = ceilDiv(spec.vocab, 32);
    if (ovf.shape[0] != m or ovf.shape[1] != num_tgs or ovf.shape[2] != spec.topk) return error.InvalidShape;
    if (oif.shape[0] != m or oif.shape[1] != num_tgs or oif.shape[2] != spec.topk) return error.InvalidShape;
    if (omf.shape[0] != m or omf.shape[1] != num_tgs or osf.shape[0] != m or osf.shape[1] != num_tgs) return error.InvalidShape;
    if (spec.has_mask and mf.shape[0] < spec.vocab) return error.InvalidShape;
    const ridx = selectLmhS12Index(xf.dtype, m) orelse return error.InvalidDType;
    if (!op_contract.isByteOffsetAligned(xf, elemBytes(xf.dtype) * 4) or !op_contract.isByteOffsetAligned(q4f, 16) or
        !op_contract.isByteOffsetAligned(s4f, 2) or !op_contract.isByteOffsetAligned(ovf, 4) or
        !op_contract.isByteOffsetAligned(oif, 4) or !op_contract.isByteOffsetAligned(omf, 4) or
        !op_contract.isByteOffsetAligned(osf, 4)) return error.InvalidShape;
    const ms_elems = try op_contract.checkedMulU64(m, num_tgs);
    const vk_elems = try op_contract.checkedMulU64(ms_elems, spec.topk);
    return .{
        .dims = .{ .row_idx = ridx, .m = m, .k = k, .num_tgs = num_tgs, .out_dt_code = out_code, .smem = g.LMH_S12_TABLE[ridx].smem },
        .elems = .init(.{
            .x_rot = try op_contract.checkedMulU64(m, k),
            .wq_q4 = try op_contract.checkedMulU64(n_tot, k / 2),
            .ws_q4 = try op_contract.checkedMulU64(n_tot, k / 64),
            .mask = if (spec.has_mask) spec.vocab else 1,
            .out_v = vk_elems,
            .out_i = vk_elems,
            .out_max = ms_elems,
            .out_sum = ms_elems,
        }),
    };
}

pub const LMH_S12_CONTRACT: op_contract.OpContract(LmhS12Arg, Route, LmhS12Spec, LmhS12Dims) = .{
    .args = .init(.{
        .x_rot = roArg(op_contract.Rank.exact(2), FLOAT_DTYPES, true),
        .wq_q4 = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.uint8), true),
        .ws_q4 = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.float16), true),
        .mask = roArg(op_contract.Rank.exact(1), ALL_RO_U8, true),
        .out_v = woArg(op_contract.Rank.exact(3), op_contract.DTypeSet.only(.float32), true),
        .out_i = woArg(op_contract.Rank.exact(3), op_contract.DTypeSet.only(.int32), true),
        .out_max = woArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.float32), true),
        .out_sum = woArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.float32), true),
    }),
    .kernels = .init(.{ .metal = &LMH_S12_KERNELS }),
    .dims = validateLmhS12Dims,
};

pub fn encodeLmhS12(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: LmhS12Spec,
    x_rot: qs.Tensor,
    wq_q4: qs.Tensor,
    ws_q4: qs.Tensor,
    mask: qs.Tensor,
    out_v: qs.Tensor,
    out_i: qs.Tensor,
    out_max: qs.Tensor,
    out_sum: qs.Tensor,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS12Arg) = .init(.{
        .x_rot = x_rot.facts(),
        .wq_q4 = wq_q4.facts(),
        .ws_q4 = ws_q4.facts(),
        .mask = mask.facts(),
        .out_v = out_v.facts(),
        .out_i = out_i.facts(),
        .out_max = out_max.facts(),
        .out_sum = out_sum.facts(),
    });
    const v = try op_contract.validate(&LMH_S12_CONTRACT, .metal, &facts, spec);
    var fc: qs.FnConstants = .none;
    try fc.putUint32(206, v.dims.k);
    if (g.LMH_S12_TABLE[v.dims.row_idx].max_m > 1) try fc.putUint32(207, v.dims.m);
    try fc.putUint32(217, spec.vocab);
    try fc.putUint32(218, v.dims.num_tgs);
    try fc.putUint32(220, spec.topk);
    try fc.putUint32(222, @intFromBool(spec.has_mask));
    try fc.putUint32(223, v.dims.out_dt_code);
    const pso = try getPsoFc(dev, cache, LMH_S12_BUNDLES[v.dims.row_idx], &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < 256) return error.OccupancyFloorFailed;
    const sc = softcapBits(spec.softcap);
    const p: g.PkgESoftcapParams = .{ .softcap_bits = sc.cap, .inv_softcap_bits = sc.inv_cap };
    const r0 = comptime g.LMH_S12_TABLE[0].graph.single;
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(x_rot, comptime bufSlot(r0, "x_rot"));
    try enc.setTensorReadOnly(wq_q4, comptime bufSlot(r0, "wq_q4"));
    try enc.setTensorReadOnly(ws_q4, comptime bufSlot(r0, "ws_q4"));
    try enc.setTensorReadOnly(mask, comptime bufSlot(r0, "mask"));
    try enc.setTensor(out_v, comptime bufSlot(r0, "out_v"));
    try enc.setTensor(out_i, comptime bufSlot(r0, "out_i"));
    try enc.setTensor(out_max, comptime bufSlot(r0, "out_max"));
    try enc.setTensor(out_sum, comptime bufSlot(r0, "out_sum"));
    try enc.setValue(g.PkgESoftcapParams, &p, comptime paramsSlot(r0));
    const grid: [3]u32 = .{ v.dims.num_tgs, 1, 1 };
    const tg: [3]u32 = .{ 256, 1, 1 };
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return makeResult(g.LMH_S12_TABLE[v.dims.row_idx].id, grid, tg, pso, v.dims.smem);
}

// =============================================================================
// 13. LM-Head STEP 13 (`Q4G64TopKPass2Core`, 0 allocas)
// =============================================================================
pub const LmhS13Spec = struct {
    vocab: u32,
    topk: u32,
};

pub const LmhS13Arg = enum { out_v, out_i, out_max, out_sum, top_ids, top_lps };
const LmhS13Dims = struct { m: u32, num_tgs: u32 };
const LMH_S13_BUNDLE = makeBundle("nax_int8_pkg_e_lmh_s13_q4_pass2");

fn validateLmhS13Dims(facts: *const op_contract.Facts(LmhS13Arg), spec: LmhS13Spec) op_contract.Error!op_contract.Need(LmhS13Arg, LmhS13Dims) {
    if (spec.vocab == 0 or spec.topk < 1 or spec.topk > 8 or spec.topk > spec.vocab) return error.InvalidShape;
    const ovf = facts.get(.out_v).?;
    const oif = facts.get(.out_i).?;
    const omf = facts.get(.out_max).?;
    const osf = facts.get(.out_sum).?;
    const tidf = facts.get(.top_ids).?;
    const tlpf = facts.get(.top_lps).?;
    const m = try op_contract.checkedPosDimU32(ovf.shape[0]);
    const num_tgs = try op_contract.checkedPosDimU32(ovf.shape[1]);
    if (m == 0 or num_tgs == 0 or ovf.shape[2] != spec.topk) return error.InvalidShape;
    if (oif.shape[0] != m or oif.shape[1] != num_tgs or oif.shape[2] != spec.topk) return error.InvalidShape;
    if (omf.shape[0] != m or omf.shape[1] != num_tgs or osf.shape[0] != m or osf.shape[1] != num_tgs) return error.InvalidShape;
    if (tidf.shape[0] != m or tidf.shape[1] != spec.topk or tlpf.shape[0] != m or tlpf.shape[1] != spec.topk) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(ovf, 4) or !op_contract.isByteOffsetAligned(oif, 4) or
        !op_contract.isByteOffsetAligned(omf, 4) or !op_contract.isByteOffsetAligned(osf, 4) or
        !op_contract.isByteOffsetAligned(tidf, 4) or !op_contract.isByteOffsetAligned(tlpf, 4)) return error.InvalidShape;
    const ms_elems = try op_contract.checkedMulU64(m, num_tgs);
    const vk_elems = try op_contract.checkedMulU64(ms_elems, spec.topk);
    const tk_elems = try op_contract.checkedMulU64(m, spec.topk);
    return .{
        .dims = .{ .m = m, .num_tgs = num_tgs },
        .elems = .init(.{ .out_v = vk_elems, .out_i = vk_elems, .out_max = ms_elems, .out_sum = ms_elems, .top_ids = tk_elems, .top_lps = tk_elems }),
    };
}

pub const LMH_S13_CONTRACT: op_contract.OpContract(LmhS13Arg, Route, LmhS13Spec, LmhS13Dims) = .{
    .args = .init(.{
        .out_v = roArg(op_contract.Rank.exact(3), op_contract.DTypeSet.only(.float32), true),
        .out_i = roArg(op_contract.Rank.exact(3), op_contract.DTypeSet.only(.int32), true),
        .out_max = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.float32), true),
        .out_sum = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.float32), true),
        .top_ids = woArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.int32), true),
        .top_lps = woArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.float32), true),
    }),
    .kernels = .init(.{ .metal = &.{LMH_S13_BUNDLE.fn_name_z} }),
    .dims = validateLmhS13Dims,
};

pub fn encodeLmhS13(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: LmhS13Spec,
    out_v: qs.Tensor,
    out_i: qs.Tensor,
    out_max: qs.Tensor,
    out_sum: qs.Tensor,
    top_ids: qs.Tensor,
    top_lps: qs.Tensor,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS13Arg) = .init(.{
        .out_v = out_v.facts(),
        .out_i = out_i.facts(),
        .out_max = out_max.facts(),
        .out_sum = out_sum.facts(),
        .top_ids = top_ids.facts(),
        .top_lps = top_lps.facts(),
    });
    const v = try op_contract.validate(&LMH_S13_CONTRACT, .metal, &facts, spec);
    var fc: qs.FnConstants = .none;
    try fc.putUint32(217, spec.vocab);
    try fc.putUint32(218, v.dims.num_tgs);
    try fc.putUint32(220, spec.topk);
    const pso = try getPsoFc(dev, cache, LMH_S13_BUNDLE, &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < 256) return error.OccupancyFloorFailed;
    const r0 = comptime g.graph_lmh_s13_q4_pass2.single;
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(out_v, comptime bufSlot(r0, "out_v"));
    try enc.setTensorReadOnly(out_i, comptime bufSlot(r0, "out_i"));
    try enc.setTensorReadOnly(out_max, comptime bufSlot(r0, "out_max"));
    try enc.setTensorReadOnly(out_sum, comptime bufSlot(r0, "out_sum"));
    try enc.setTensor(top_ids, comptime bufSlot(r0, "top_ids"));
    try enc.setTensor(top_lps, comptime bufSlot(r0, "top_lps"));
    const grid: [3]u32 = .{ 1, v.dims.m, 1 };
    const tg: [3]u32 = .{ 256, 1, 1 };
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return makeResult("nax_int8_pkg_e_lmh_s13_q4_pass2", grid, tg, pso, 576);
}

// =============================================================================
// 14. LM-Head STEP 15 (`Q2G64NaxSmallMCore` extended: W2A16, BN=64 & BN=128, M=1..128)
// =============================================================================
pub const LmhS15Spec = struct {
    bn: u32, // 64 or 128
    need_lse: bool,
    vocab: u32,
    topk_p1: u32, // 1..16
    has_mask: bool = false,
    logit_dt: op_contract.DType = .bfloat16,
    softcap: f32 = 0.0,
};

pub const LmhS15Arg = enum { x_rot, wq_q2, ws_q2, wb_q2, mask, out_v, out_i, out_max, out_sum };
const LmhS15Dims = struct { row_idx: usize, m: u32, k: u32, num_tgs: u32, out_dt_code: u32, smem: u32 };
pub const LMH_S15_BUNDLES = tableBundles(g.LMH_S15_TABLE);
const LMH_S15_KERNELS = tableKernelNames(g.LMH_S15_TABLE);
comptime {
    // Verify BN=64 and BN=128 share identical ABI slots for each need_lse mode
    assertTableSlotsEqual([_]g.LmhS15Entry{ g.LMH_S15_TABLE[0], g.LMH_S15_TABLE[2] }, &.{ "x_rot", "wq_q2", "ws_q2", "wb_q2", "mask", "out_v", "out_i" }, true);
    assertTableSlotsEqual([_]g.LmhS15Entry{ g.LMH_S15_TABLE[1], g.LMH_S15_TABLE[3] }, &.{ "x_rot", "wq_q2", "ws_q2", "wb_q2", "mask", "out_v", "out_i", "out_max", "out_sum" }, true);
}

pub fn selectLmhS15Index(bn: u32, need_lse: bool) ?usize {
    for (g.LMH_S15_TABLE, 0..) |e, i| {
        if (e.bn == bn and e.need_lse == need_lse) return i;
    }
    return null;
}

fn validateLmhS15Dims(facts: *const op_contract.Facts(LmhS15Arg), spec: LmhS15Spec) op_contract.Error!op_contract.Need(LmhS15Arg, LmhS15Dims) {
    const out_code = try qsDtToOutCode(spec.logit_dt);
    if (spec.bn != 64 and spec.bn != 128) return error.InvalidShape;
    if (spec.topk_p1 < 1 or spec.topk_p1 > 16) return error.InvalidShape;
    const ridx = selectLmhS15Index(spec.bn, spec.need_lse) orelse return error.InvalidShape;

    const xf = facts.get(.x_rot).?;
    const q2f = facts.get(.wq_q2).?;
    const s2f = facts.get(.ws_q2).?;
    const b2f = facts.get(.wb_q2).?;
    const mf = facts.get(.mask).?;
    const ovf = facts.get(.out_v).?;
    const oif = facts.get(.out_i).?;
    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n_tot = try op_contract.checkedPosDimU32(q2f.shape[0]);
    // Exact v1 STEP 15 Pass 1 refusal (`src/w8a8/hint8_decode.zig:1869`): M in 1..128, K >= 256 multiple of 256.
    if (m < 1 or m > 128 or k < 256 or (k % 256) != 0) return error.InvalidShape;
    if (q2f.shape[1] != k / 4 or s2f.shape[0] != n_tot or s2f.shape[1] != k / 64) return error.InvalidShape;
    if (b2f.shape[0] != n_tot or b2f.shape[1] != k / 64) return error.InvalidShape;
    if (spec.vocab == 0 or spec.vocab > n_tot) return error.InvalidShape;
    const num_tgs = ceilDiv(spec.vocab, spec.bn);
    const topk1 = (!spec.need_lse) and (spec.topk_p1 == 1);
    const ms_elems = try op_contract.checkedMulU64(m, num_tgs);
    const out_elems = if (topk1) ms_elems else try op_contract.checkedMulU64(ms_elems, spec.topk_p1);
    if (topk1) {
        if (ovf.ndim != 2 or ovf.shape[0] != m or ovf.shape[1] != num_tgs) return error.InvalidShape;
        if (oif.ndim != 2 or oif.shape[0] != m or oif.shape[1] != num_tgs) return error.InvalidShape;
    } else {
        if (ovf.ndim != 3 or ovf.shape[0] != m or ovf.shape[1] != num_tgs or ovf.shape[2] != spec.topk_p1) return error.InvalidShape;
        if (oif.ndim != 3 or oif.shape[0] != m or oif.shape[1] != num_tgs or oif.shape[2] != spec.topk_p1) return error.InvalidShape;
    }

    if (!op_contract.isByteOffsetAligned(xf, 16) or !op_contract.isByteOffsetAligned(q2f, 16) or
        !op_contract.isByteOffsetAligned(s2f, 2) or !op_contract.isByteOffsetAligned(b2f, 2) or
        !op_contract.isByteOffsetAligned(ovf, 4) or !op_contract.isByteOffsetAligned(oif, 4)) return error.InvalidShape;
    if (spec.has_mask and mf.shape[0] < spec.vocab) return error.InvalidShape;

    var lse_elems: u64 = 0;
    if (spec.need_lse) {
        const omf = facts.get(.out_max) orelse return error.InvalidShape;
        const osf = facts.get(.out_sum) orelse return error.InvalidShape;
        if (!op_contract.isByteOffsetAligned(omf, 4) or !op_contract.isByteOffsetAligned(osf, 4)) return error.InvalidShape;
        if (omf.shape[0] != m or omf.shape[1] != num_tgs or osf.shape[0] != m or osf.shape[1] != num_tgs) return error.InvalidShape;
        lse_elems = ms_elems;
    }
    return .{
        .dims = .{ .row_idx = ridx, .m = m, .k = k, .num_tgs = num_tgs, .out_dt_code = out_code, .smem = g.LMH_S15_TABLE[ridx].smem },
        .elems = .init(.{
            .x_rot = try op_contract.checkedMulU64(m, k),
            .wq_q2 = try op_contract.checkedMulU64(n_tot, k / 4),
            .ws_q2 = try op_contract.checkedMulU64(n_tot, k / 64),
            .wb_q2 = try op_contract.checkedMulU64(n_tot, k / 64),
            .mask = if (spec.has_mask) spec.vocab else 1,
            .out_v = out_elems,
            .out_i = out_elems,
            .out_max = lse_elems,
            .out_sum = lse_elems,
        }),
    };
}

pub const LMH_S15_CONTRACT: op_contract.OpContract(LmhS15Arg, Route, LmhS15Spec, LmhS15Dims) = .{
    .args = .init(.{
        .x_rot = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.float16), true),
        .wq_q2 = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.uint8), true),
        .ws_q2 = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.float16), true),
        .wb_q2 = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.float16), true),
        .mask = roArg(op_contract.Rank.exact(1), ALL_RO_U8, true),
        .out_v = woArg(op_contract.Rank.range(2, 3), op_contract.DTypeSet.only(.float32), true),
        .out_i = woArg(op_contract.Rank.range(2, 3), op_contract.DTypeSet.only(.int32), true),
        .out_max = woArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.float32), false),
        .out_sum = woArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.float32), false),
    }),
    .kernels = .init(.{ .metal = &LMH_S15_KERNELS }),
    .dims = validateLmhS15Dims,
};

pub fn encodeLmhS15WithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: LmhS15Spec,
    x_rot: qs.Tensor,
    wq_q2: qs.Tensor,
    ws_q2: qs.Tensor,
    wb_q2: qs.Tensor,
    mask: qs.Tensor,
    out_v: qs.Tensor,
    out_i: qs.Tensor,
    out_max_opt: ?qs.Tensor,
    out_sum_opt: ?qs.Tensor,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS15Arg) = .init(.{
        .x_rot = x_rot.facts(),
        .wq_q2 = wq_q2.facts(),
        .ws_q2 = ws_q2.facts(),
        .wb_q2 = wb_q2.facts(),
        .mask = mask.facts(),
        .out_v = out_v.facts(),
        .out_i = out_i.facts(),
        .out_max = if (out_max_opt) |t| t.facts() else null,
        .out_sum = if (out_sum_opt) |t| t.facts() else null,
    });
    const v = try op_contract.validate(&LMH_S15_CONTRACT, .metal, &facts, spec);
    if (pso.kernel_id != op_contract.kernelId(LMH_S15_BUNDLES[v.dims.row_idx].fn_name_z)) return error.InvalidShape;
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < 128) return error.OccupancyFloorFailed;
    const sc = softcapBits(spec.softcap);
    const p: g.PkgEMRowsSoftcapParams = .{ .m_rows = v.dims.m, .softcap_bits = sc.cap, .inv_softcap_bits = sc.inv_cap };
    try enc.bindPipeline(v.ticket(), pso);
    if (!spec.need_lse) {
        const r0 = comptime g.LMH_S15_TABLE[0].graph.single;
        try enc.setTensorReadOnly(x_rot, comptime bufSlot(r0, "x_rot"));
        try enc.setTensorReadOnly(wq_q2, comptime bufSlot(r0, "wq_q2"));
        try enc.setTensorReadOnly(ws_q2, comptime bufSlot(r0, "ws_q2"));
        try enc.setTensorReadOnly(wb_q2, comptime bufSlot(r0, "wb_q2"));
        try enc.setTensorReadOnly(mask, comptime bufSlot(r0, "mask"));
        try enc.setTensor(out_v, comptime bufSlot(r0, "out_v"));
        try enc.setTensor(out_i, comptime bufSlot(r0, "out_i"));
        try enc.setValue(g.PkgEMRowsSoftcapParams, &p, comptime paramsSlot(r0));
    } else {
        const r0 = comptime g.LMH_S15_TABLE[1].graph.single;
        try enc.setTensorReadOnly(x_rot, comptime bufSlot(r0, "x_rot"));
        try enc.setTensorReadOnly(wq_q2, comptime bufSlot(r0, "wq_q2"));
        try enc.setTensorReadOnly(ws_q2, comptime bufSlot(r0, "ws_q2"));
        try enc.setTensorReadOnly(wb_q2, comptime bufSlot(r0, "wb_q2"));
        try enc.setTensorReadOnly(mask, comptime bufSlot(r0, "mask"));
        try enc.setTensor(out_v, comptime bufSlot(r0, "out_v"));
        try enc.setTensor(out_i, comptime bufSlot(r0, "out_i"));
        try enc.setTensor(out_max_opt.?, comptime bufSlot(r0, "out_max"));
        try enc.setTensor(out_sum_opt.?, comptime bufSlot(r0, "out_sum"));
        try enc.setValue(g.PkgEMRowsSoftcapParams, &p, comptime paramsSlot(r0));
    }
    const grid: [3]u32 = .{ v.dims.num_tgs, 1, 1 };
    const tg: [3]u32 = .{ 128, 1, 1 };
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return makeResult(g.LMH_S15_TABLE[v.dims.row_idx].id, grid, tg, pso, v.dims.smem);
}

pub fn encodeLmhS15(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: LmhS15Spec,
    x_rot: qs.Tensor,
    wq_q2: qs.Tensor,
    ws_q2: qs.Tensor,
    wb_q2: qs.Tensor,
    mask: qs.Tensor,
    out_v: qs.Tensor,
    out_i: qs.Tensor,
    out_max_opt: ?qs.Tensor,
    out_sum_opt: ?qs.Tensor,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS15Arg) = .init(.{
        .x_rot = x_rot.facts(),
        .wq_q2 = wq_q2.facts(),
        .ws_q2 = ws_q2.facts(),
        .wb_q2 = wb_q2.facts(),
        .mask = mask.facts(),
        .out_v = out_v.facts(),
        .out_i = out_i.facts(),
        .out_max = if (out_max_opt) |t| t.facts() else null,
        .out_sum = if (out_sum_opt) |t| t.facts() else null,
    });
    const v = try op_contract.validate(&LMH_S15_CONTRACT, .metal, &facts, spec);
    const topk1 = (!spec.need_lse) and (spec.topk_p1 == 1);
    var fc: qs.FnConstants = .none;
    try fc.putUint32(206, v.dims.k);
    try fc.putUint32(217, spec.vocab);
    try fc.putUint32(218, v.dims.num_tgs);
    try fc.putUint32(221, spec.topk_p1);
    try fc.putUint32(222, @intFromBool(spec.has_mask));
    try fc.putUint32(223, v.dims.out_dt_code);
    if (!spec.need_lse) try fc.putUint32(225, @intFromBool(topk1));
    const pso = try getPsoFc(dev, cache, LMH_S15_BUNDLES[v.dims.row_idx], &fc);
    return encodeLmhS15WithPso(enc, pso, spec, x_rot, wq_q2, ws_q2, wb_q2, mask, out_v, out_i, out_max_opt, out_sum_opt);
}

// =============================================================================
// 14b. LM-Head STEP 15 SIMT GEMV & WideGemv (`Q2G64GemvTop32Core` extended)
// =============================================================================
pub const LmhS15GemvSpec = struct {
    need_lse: bool,
    sum64_tg: bool,
    wide_reg_w: bool = false,
    vocab: u32,
    topk_p1: u32, // 1..32 (1..8 when wide_reg_w)
    has_mask: bool = false,
    logit_dt: op_contract.DType = .bfloat16,
    softcap: f32 = 0.0,
};

pub const LmhS15GemvArg = enum { x_rot, wq_q2, ws_q2, wb_q2, mask, out_v, out_i, out_max, out_sum };
const LmhS15GemvDims = struct { row_idx: usize, m: u32, k: u32, num_tgs: u32, out_dt_code: u32, smem: u32 };
pub const LMH_S15_GEMV_BUNDLES = tableBundles(g.LMH_S15_GEMV_TABLE);
const LMH_S15_GEMV_KERNELS = tableKernelNames(g.LMH_S15_GEMV_TABLE);
comptime {
    assertTableSlotsEqual([_]g.LmhS15GemvEntry{ g.LMH_S15_GEMV_TABLE[0], g.LMH_S15_GEMV_TABLE[2], g.LMH_S15_GEMV_TABLE[4] }, &.{ "x_rot", "wq_q2", "ws_q2", "wb_q2", "mask", "out_v", "out_i" }, true);
    assertTableSlotsEqual([_]g.LmhS15GemvEntry{ g.LMH_S15_GEMV_TABLE[1], g.LMH_S15_GEMV_TABLE[3], g.LMH_S15_GEMV_TABLE[5] }, &.{ "x_rot", "wq_q2", "ws_q2", "wb_q2", "mask", "out_v", "out_i", "out_max", "out_sum" }, true);
}

pub fn selectLmhS15GemvIndex(m: u32, wide_reg_w: bool, need_lse: bool) ?usize {
    const want_tm: u32 = if (!wide_reg_w and m == 1) 1 else 8;
    for (g.LMH_S15_GEMV_TABLE, 0..) |e, i| {
        if (e.tm == want_tm and e.wide_reg_w == wide_reg_w and e.need_lse == need_lse) return i;
    }
    return null;
}

fn validateLmhS15GemvDims(facts: *const op_contract.Facts(LmhS15GemvArg), spec: LmhS15GemvSpec) op_contract.Error!op_contract.Need(LmhS15GemvArg, LmhS15GemvDims) {
    const out_code = try qsDtToOutCode(spec.logit_dt);
    const xf = facts.get(.x_rot).?;
    const q2f = facts.get(.wq_q2).?;
    const s2f = facts.get(.ws_q2).?;
    const b2f = facts.get(.wb_q2).?;
    const mf = facts.get(.mask).?;
    const ovf = facts.get(.out_v).?;
    const oif = facts.get(.out_i).?;
    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n_tot = try op_contract.checkedPosDimU32(q2f.shape[0]);

    // Exact v1 refusal parity (`src/w8a8/hint8_decode.zig:1869-1941`):
    if (m < 1 or m > 128 or k < 256 or (k % 256) != 0) return error.InvalidShape;
    if (spec.sum64_tg and k > 2048) return error.InvalidShape;
    if (spec.wide_reg_w) {
        if (m <= 16 or !spec.sum64_tg or k > 2048 or spec.topk_p1 < 1 or spec.topk_p1 > 8) return error.InvalidShape;
    } else {
        if (spec.topk_p1 < 1 or spec.topk_p1 > 32) return error.InvalidShape;
    }
    if (q2f.shape[1] != k / 4 or s2f.shape[0] != n_tot or s2f.shape[1] != k / 64) return error.InvalidShape;
    if (b2f.shape[0] != n_tot or b2f.shape[1] != k / 64) return error.InvalidShape;
    if (spec.vocab == 0 or spec.vocab > n_tot) return error.InvalidShape;
    const ridx = selectLmhS15GemvIndex(m, spec.wide_reg_w, spec.need_lse) orelse return error.InvalidShape;

    const num_tgs = ceilDiv(spec.vocab, 128);
    const topk1 = (!spec.need_lse) and (spec.topk_p1 == 1);
    const ms_elems = try op_contract.checkedMulU64(m, num_tgs);
    const out_elems = if (topk1) ms_elems else try op_contract.checkedMulU64(ms_elems, spec.topk_p1);
    if (topk1) {
        if (ovf.ndim != 2 or ovf.shape[0] != m or ovf.shape[1] != num_tgs) return error.InvalidShape;
        if (oif.ndim != 2 or oif.shape[0] != m or oif.shape[1] != num_tgs) return error.InvalidShape;
    } else {
        if (ovf.ndim != 3 or ovf.shape[0] != m or ovf.shape[1] != num_tgs or ovf.shape[2] != spec.topk_p1) return error.InvalidShape;
        if (oif.ndim != 3 or oif.shape[0] != m or oif.shape[1] != num_tgs or oif.shape[2] != spec.topk_p1) return error.InvalidShape;
    }

    if (!op_contract.isByteOffsetAligned(xf, 8) or !op_contract.isByteOffsetAligned(q2f, 16) or
        !op_contract.isByteOffsetAligned(s2f, 2) or !op_contract.isByteOffsetAligned(b2f, 2) or
        !op_contract.isByteOffsetAligned(ovf, 4) or !op_contract.isByteOffsetAligned(oif, 4)) return error.InvalidShape;
    if (spec.has_mask and mf.shape[0] < spec.vocab) return error.InvalidShape;

    var lse_elems: u64 = 0;
    if (spec.need_lse) {
        const omf = facts.get(.out_max) orelse return error.InvalidShape;
        const osf = facts.get(.out_sum) orelse return error.InvalidShape;
        if (!op_contract.isByteOffsetAligned(omf, 4) or !op_contract.isByteOffsetAligned(osf, 4)) return error.InvalidShape;
        if (omf.shape[0] != m or omf.shape[1] != num_tgs or osf.shape[0] != m or osf.shape[1] != num_tgs) return error.InvalidShape;
        lse_elems = ms_elems;
    } else {
        if (facts.get(.out_max) != null or facts.get(.out_sum) != null) return error.InvalidShape;
    }
    return .{
        .dims = .{ .row_idx = ridx, .m = m, .k = k, .num_tgs = num_tgs, .out_dt_code = out_code, .smem = g.LMH_S15_GEMV_TABLE[ridx].smem },
        .elems = .init(.{
            .x_rot = try op_contract.checkedMulU64(m, k),
            .wq_q2 = try op_contract.checkedMulU64(n_tot, k / 4),
            .ws_q2 = try op_contract.checkedMulU64(n_tot, k / 64),
            .wb_q2 = try op_contract.checkedMulU64(n_tot, k / 64),
            .mask = if (spec.has_mask) spec.vocab else 1,
            .out_v = out_elems,
            .out_i = out_elems,
            .out_max = lse_elems,
            .out_sum = lse_elems,
        }),
    };
}

pub const LMH_S15_GEMV_CONTRACT: op_contract.OpContract(LmhS15GemvArg, Route, LmhS15GemvSpec, LmhS15GemvDims) = .{
    .args = .init(.{
        .x_rot = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.float16), true),
        .wq_q2 = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.uint8), true),
        .ws_q2 = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.float16), true),
        .wb_q2 = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.float16), true),
        .mask = roArg(op_contract.Rank.exact(1), ALL_RO_U8, true),
        .out_v = woArg(op_contract.Rank.range(2, 3), op_contract.DTypeSet.only(.float32), true),
        .out_i = woArg(op_contract.Rank.range(2, 3), op_contract.DTypeSet.only(.int32), true),
        .out_max = woArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.float32), false),
        .out_sum = woArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.float32), false),
    }),
    .kernels = .init(.{ .metal = &LMH_S15_GEMV_KERNELS }),
    .dims = validateLmhS15GemvDims,
};

pub fn encodeLmhS15GemvWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: LmhS15GemvSpec,
    x_rot: qs.Tensor,
    wq_q2: qs.Tensor,
    ws_q2: qs.Tensor,
    wb_q2: qs.Tensor,
    mask: qs.Tensor,
    out_v: qs.Tensor,
    out_i: qs.Tensor,
    out_max_opt: ?qs.Tensor,
    out_sum_opt: ?qs.Tensor,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS15GemvArg) = .init(.{
        .x_rot = x_rot.facts(),
        .wq_q2 = wq_q2.facts(),
        .ws_q2 = ws_q2.facts(),
        .wb_q2 = wb_q2.facts(),
        .mask = mask.facts(),
        .out_v = out_v.facts(),
        .out_i = out_i.facts(),
        .out_max = if (out_max_opt) |t| t.facts() else null,
        .out_sum = if (out_sum_opt) |t| t.facts() else null,
    });
    const v = try op_contract.validate(&LMH_S15_GEMV_CONTRACT, .metal, &facts, spec);
    if (pso.kernel_id != op_contract.kernelId(LMH_S15_GEMV_BUNDLES[v.dims.row_idx].fn_name_z)) return error.InvalidShape;
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < 256) return error.OccupancyFloorFailed;
    const sc = softcapBits(spec.softcap);
    const p: g.PkgEMRowsSoftcapParams = .{ .m_rows = v.dims.m, .softcap_bits = sc.cap, .inv_softcap_bits = sc.inv_cap };
    try enc.bindPipeline(v.ticket(), pso);
    if (!spec.need_lse) {
        const r0 = comptime g.LMH_S15_GEMV_TABLE[0].graph.single;
        try enc.setTensorReadOnly(x_rot, comptime bufSlot(r0, "x_rot"));
        try enc.setTensorReadOnly(wq_q2, comptime bufSlot(r0, "wq_q2"));
        try enc.setTensorReadOnly(ws_q2, comptime bufSlot(r0, "ws_q2"));
        try enc.setTensorReadOnly(wb_q2, comptime bufSlot(r0, "wb_q2"));
        try enc.setTensorReadOnly(mask, comptime bufSlot(r0, "mask"));
        try enc.setTensor(out_v, comptime bufSlot(r0, "out_v"));
        try enc.setTensor(out_i, comptime bufSlot(r0, "out_i"));
        try enc.setValue(g.PkgEMRowsSoftcapParams, &p, comptime paramsSlot(r0));
    } else {
        const r0 = comptime g.LMH_S15_GEMV_TABLE[1].graph.single;
        try enc.setTensorReadOnly(x_rot, comptime bufSlot(r0, "x_rot"));
        try enc.setTensorReadOnly(wq_q2, comptime bufSlot(r0, "wq_q2"));
        try enc.setTensorReadOnly(ws_q2, comptime bufSlot(r0, "ws_q2"));
        try enc.setTensorReadOnly(wb_q2, comptime bufSlot(r0, "wb_q2"));
        try enc.setTensorReadOnly(mask, comptime bufSlot(r0, "mask"));
        try enc.setTensor(out_v, comptime bufSlot(r0, "out_v"));
        try enc.setTensor(out_i, comptime bufSlot(r0, "out_i"));
        try enc.setTensor(out_max_opt.?, comptime bufSlot(r0, "out_max"));
        try enc.setTensor(out_sum_opt.?, comptime bufSlot(r0, "out_sum"));
        try enc.setValue(g.PkgEMRowsSoftcapParams, &p, comptime paramsSlot(r0));
    }
    const grid: [3]u32 = .{ v.dims.num_tgs, 1, 1 };
    const tg: [3]u32 = .{ 256, 1, 1 };
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return makeResult(g.LMH_S15_GEMV_TABLE[v.dims.row_idx].id, grid, tg, pso, v.dims.smem);
}

pub fn encodeLmhS15Gemv(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: LmhS15GemvSpec,
    x_rot: qs.Tensor,
    wq_q2: qs.Tensor,
    ws_q2: qs.Tensor,
    wb_q2: qs.Tensor,
    mask: qs.Tensor,
    out_v: qs.Tensor,
    out_i: qs.Tensor,
    out_max_opt: ?qs.Tensor,
    out_sum_opt: ?qs.Tensor,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS15GemvArg) = .init(.{
        .x_rot = x_rot.facts(),
        .wq_q2 = wq_q2.facts(),
        .ws_q2 = ws_q2.facts(),
        .wb_q2 = wb_q2.facts(),
        .mask = mask.facts(),
        .out_v = out_v.facts(),
        .out_i = out_i.facts(),
        .out_max = if (out_max_opt) |t| t.facts() else null,
        .out_sum = if (out_sum_opt) |t| t.facts() else null,
    });
    const v = try op_contract.validate(&LMH_S15_GEMV_CONTRACT, .metal, &facts, spec);
    const topk1 = (!spec.need_lse) and (spec.topk_p1 == 1);
    var fc: qs.FnConstants = .none;
    try fc.putUint32(206, v.dims.k);
    if (!spec.wide_reg_w) try fc.putUint32(216, @intFromBool(spec.sum64_tg));
    try fc.putUint32(217, spec.vocab);
    try fc.putUint32(218, v.dims.num_tgs);
    try fc.putUint32(221, spec.topk_p1);
    try fc.putUint32(222, @intFromBool(spec.has_mask));
    try fc.putUint32(223, v.dims.out_dt_code);
    if (!spec.need_lse) try fc.putUint32(225, @intFromBool(topk1));
    const pso = try getPsoFc(dev, cache, LMH_S15_GEMV_BUNDLES[v.dims.row_idx], &fc);
    return encodeLmhS15GemvWithPso(enc, pso, spec, x_rot, wq_q2, ws_q2, wb_q2, mask, out_v, out_i, out_max_opt, out_sum_opt);
}

// =============================================================================
// 15. LM-Head STEP 16 (`Q2G64FastMergeCore`)
// =============================================================================
pub const LmhS16Arg = enum { out_v, out_i, top_ids };
const LmhS16Dims = struct { m: u32, num_tgs: u32 };
const LMH_S16_BUNDLE = makeBundle("nax_int8_pkg_e_lmh_s16_q2_fast_merge");

fn validateLmhS16Dims(facts: *const op_contract.Facts(LmhS16Arg), vocab: u32) op_contract.Error!op_contract.Need(LmhS16Arg, LmhS16Dims) {
    if (vocab == 0) return error.InvalidShape;
    const ovf = facts.get(.out_v).?;
    const oif = facts.get(.out_i).?;
    const tidf = facts.get(.top_ids).?;
    const m = try op_contract.checkedPosDimU32(ovf.shape[0]);
    const num_tgs = try op_contract.checkedPosDimU32(ovf.shape[1]);
    if (m == 0 or num_tgs == 0 or oif.shape[0] != m or oif.shape[1] != num_tgs or tidf.shape[0] != m) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(ovf, 4) or !op_contract.isByteOffsetAligned(oif, 4) or
        !op_contract.isByteOffsetAligned(tidf, 4)) return error.InvalidShape;
    const in_elems = try op_contract.checkedMulU64(m, num_tgs);
    return .{ .dims = .{ .m = m, .num_tgs = num_tgs }, .elems = .init(.{ .out_v = in_elems, .out_i = in_elems, .top_ids = m }) };
}

pub const LMH_S16_CONTRACT: op_contract.OpContract(LmhS16Arg, Route, u32, LmhS16Dims) = .{
    .args = .init(.{
        .out_v = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.float32), true),
        .out_i = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.int32), true),
        .top_ids = woArg(op_contract.Rank.exact(1), op_contract.DTypeSet.only(.int32), true),
    }),
    .kernels = .init(.{ .metal = &.{LMH_S16_BUNDLE.fn_name_z} }),
    .dims = validateLmhS16Dims,
};

pub fn encodeLmhS16(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    vocab: u32,
    out_v: qs.Tensor,
    out_i: qs.Tensor,
    top_ids: qs.Tensor,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS16Arg) = .init(.{ .out_v = out_v.facts(), .out_i = out_i.facts(), .top_ids = top_ids.facts() });
    const v = try op_contract.validate(&LMH_S16_CONTRACT, .metal, &facts, vocab);
    var fc: qs.FnConstants = .none;
    try fc.putUint32(217, vocab);
    try fc.putUint32(218, v.dims.num_tgs);
    const pso = try getPsoFc(dev, cache, LMH_S16_BUNDLE, &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < 256) return error.OccupancyFloorFailed;
    const r0 = comptime g.graph_lmh_s16_q2_fast_merge.single;
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(out_v, comptime bufSlot(r0, "out_v"));
    try enc.setTensorReadOnly(out_i, comptime bufSlot(r0, "out_i"));
    try enc.setTensor(top_ids, comptime bufSlot(r0, "top_ids"));
    const grid: [3]u32 = .{ 1, v.dims.m, 1 };
    const tg: [3]u32 = .{ 256, 1, 1 };
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return makeResult("nax_int8_pkg_e_lmh_s16_q2_fast_merge", grid, tg, pso, 64);
}

// =============================================================================
// 16. LM-Head STEP 17 (`Q2Top32RerankBlkCore` extended)
// =============================================================================
pub const LmhS17Spec = struct {
    mode: g.S17Mode,
    vocab: u32,
    num_tgs: u32,
    topk_p1: u32, // 1..32
    topk: u32 = 1, // 1..32 (for lse/topk)
    rerank_k: u32 = 32, // 16 or 32 (16 only for greedy)
    is_row_mode: bool = false,
    logit_dt: op_contract.DType = .bfloat16,
    softcap: f32 = 0.0,
};

pub const LmhS17Arg = enum { x_rot, wq, ws, out_v, out_i, out_max, out_sum, top_ids, top_lps };
const LmhS17Dims = struct { row_idx: usize, m: u32, n_tot: u32, k: u32, out_dt_code: u32, smem: u32 };
pub const LMH_S17_BUNDLES = tableBundles(g.LMH_S17_TABLE);
const LMH_S17_KERNELS = tableKernelNames(g.LMH_S17_TABLE);
comptime {
    assertTableSlotsEqual([_]g.LmhS17Entry{ g.LMH_S17_TABLE[0], g.LMH_S17_TABLE[3], g.LMH_S17_TABLE[6] }, &.{ "x_rot", "wq", "ws", "out_v", "out_i", "out_max", "out_sum", "top_ids", "top_lps" }, true);
    assertTableSlotsEqual([_]g.LmhS17Entry{ g.LMH_S17_TABLE[1], g.LMH_S17_TABLE[4], g.LMH_S17_TABLE[7] }, &.{ "x_rot", "wq", "ws", "out_v", "out_i", "top_ids", "top_lps" }, true);
    assertTableSlotsEqual([_]g.LmhS17Entry{ g.LMH_S17_TABLE[2], g.LMH_S17_TABLE[5], g.LMH_S17_TABLE[8] }, &.{ "x_rot", "wq", "ws", "out_v", "out_i", "top_ids" }, true);
}

pub fn selectLmhS17Index(x_dt: op_contract.DType, mode: g.S17Mode) ?usize {
    for (g.LMH_S17_TABLE, 0..) |e, i| {
        if (cDtToQs(e.x_dt) == x_dt and e.mode == mode) return i;
    }
    return null;
}

fn validateLmhS17Dims(facts: *const op_contract.Facts(LmhS17Arg), spec: LmhS17Spec) op_contract.Error!op_contract.Need(LmhS17Arg, LmhS17Dims) {
    const out_code = try qsDtToOutCode(spec.logit_dt);
    if (spec.vocab == 0 or spec.num_tgs == 0 or spec.topk_p1 < 1 or spec.topk_p1 > 32) return error.InvalidShape;
    if (spec.rerank_k != 16 and spec.rerank_k != 32) return error.InvalidShape;
    if (spec.rerank_k != 32 and spec.mode != .greedy) return error.InvalidShape;
    if (spec.mode != .greedy and (spec.topk < 1 or spec.topk > 32 or spec.topk > spec.vocab)) return error.InvalidShape;

    const xf = facts.get(.x_rot).?;
    const wqf = facts.get(.wq).?;
    const wsf = facts.get(.ws).?;
    const ovf = facts.get(.out_v).?;
    const oif = facts.get(.out_i).?;
    const tidf = facts.get(.top_ids).?;
    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n_tot = try op_contract.checkedPosDimU32(wqf.shape[0]);
    if (m == 0 or k < 256 or (k % 256) != 0 or wqf.shape[1] != k or spec.vocab > n_tot) return error.InvalidShape;
    const ridx = selectLmhS17Index(xf.dtype, spec.mode) orelse return error.InvalidDType;
    if (!op_contract.isByteOffsetAligned(xf, 16) or !op_contract.isByteOffsetAligned(wqf, 16) or
        !op_contract.isByteOffsetAligned(ovf, 4) or !op_contract.isByteOffsetAligned(oif, 4) or
        !op_contract.isByteOffsetAligned(tidf, 4)) return error.InvalidShape;
    const ws_elems = try checkWsHint8(wsf, spec.is_row_mode, n_tot, k, 256);

    if (ovf.shape[0] != m or ovf.shape[1] != spec.num_tgs or ovf.shape[2] != spec.topk_p1) return error.InvalidShape;
    if (oif.shape[0] != m or oif.shape[1] != spec.num_tgs or oif.shape[2] != spec.topk_p1) return error.InvalidShape;
    const ms_elems = try op_contract.checkedMulU64(m, spec.num_tgs);
    const vk_elems = try op_contract.checkedMulU64(ms_elems, spec.topk_p1);

    var lse_elems: u64 = 0;
    if (spec.mode == .lse) {
        const omf = facts.get(.out_max) orelse return error.InvalidShape;
        const osf = facts.get(.out_sum) orelse return error.InvalidShape;
        if (!op_contract.isByteOffsetAligned(omf, 4) or !op_contract.isByteOffsetAligned(osf, 4)) return error.InvalidShape;
        if (omf.shape[0] != m or omf.shape[1] != spec.num_tgs or osf.shape[0] != m or osf.shape[1] != spec.num_tgs) return error.InvalidShape;
        lse_elems = ms_elems;
    }
    var tid_elems: u64 = 0;
    var tlp_elems: u64 = 0;
    if (spec.mode == .greedy) {
        if (tidf.ndim != 1 or tidf.shape[0] != m) return error.InvalidShape;
        tid_elems = m;
    } else {
        const tlpf = facts.get(.top_lps) orelse return error.InvalidShape;
        if (!op_contract.isByteOffsetAligned(tlpf, 4)) return error.InvalidShape;
        if (tidf.ndim != 2 or tidf.shape[0] != m or tidf.shape[1] != spec.topk) return error.InvalidShape;
        if (tlpf.shape[0] != m or tlpf.shape[1] != spec.topk) return error.InvalidShape;
        tid_elems = try op_contract.checkedMulU64(m, spec.topk);
        tlp_elems = tid_elems;
    }
    return .{
        .dims = .{ .row_idx = ridx, .m = m, .n_tot = n_tot, .k = k, .out_dt_code = out_code, .smem = g.LMH_S17_TABLE[ridx].smem },
        .elems = .init(.{
            .x_rot = try op_contract.checkedMulU64(m, k),
            .wq = try op_contract.checkedMulU64(n_tot, k),
            .ws = ws_elems,
            .out_v = vk_elems,
            .out_i = vk_elems,
            .out_max = lse_elems,
            .out_sum = lse_elems,
            .top_ids = tid_elems,
            .top_lps = tlp_elems,
        }),
    };
}

pub const LMH_S17_CONTRACT: op_contract.OpContract(LmhS17Arg, Route, LmhS17Spec, LmhS17Dims) = .{
    .args = .init(.{
        .x_rot = roArg(op_contract.Rank.exact(2), FLOAT_DTYPES, true),
        .wq = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.int8), true),
        .ws = roArg(op_contract.Rank.range(1, 2), op_contract.DTypeSet.only(.float32), true),
        .out_v = roArg(op_contract.Rank.exact(3), op_contract.DTypeSet.only(.float32), true),
        .out_i = roArg(op_contract.Rank.exact(3), op_contract.DTypeSet.only(.int32), true),
        .out_max = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.float32), false),
        .out_sum = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.float32), false),
        .top_ids = woArg(op_contract.Rank.range(1, 2), op_contract.DTypeSet.only(.int32), true),
        .top_lps = woArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.float32), false),
    }),
    .kernels = .init(.{ .metal = &LMH_S17_KERNELS }),
    .dims = validateLmhS17Dims,
};

pub fn encodeLmhS17WithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: LmhS17Spec,
    x_rot: qs.Tensor,
    wq: qs.Tensor,
    ws: qs.Tensor,
    out_v: qs.Tensor,
    out_i: qs.Tensor,
    out_max_opt: ?qs.Tensor,
    out_sum_opt: ?qs.Tensor,
    top_ids: qs.Tensor,
    top_lps_opt: ?qs.Tensor,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS17Arg) = .init(.{
        .x_rot = x_rot.facts(),
        .wq = wq.facts(),
        .ws = ws.facts(),
        .out_v = out_v.facts(),
        .out_i = out_i.facts(),
        .out_max = if (out_max_opt) |t| t.facts() else null,
        .out_sum = if (out_sum_opt) |t| t.facts() else null,
        .top_ids = top_ids.facts(),
        .top_lps = if (top_lps_opt) |t| t.facts() else null,
    });
    const v = try op_contract.validate(&LMH_S17_CONTRACT, .metal, &facts, spec);
    const bundle = LMH_S17_BUNDLES[v.dims.row_idx];
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.InvalidShape;
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < 256) return error.OccupancyFloorFailed;
    const sc = softcapBits(spec.softcap);
    const p: g.PkgESoftcapParams = .{ .softcap_bits = sc.cap, .inv_softcap_bits = sc.inv_cap };
    try enc.bindPipeline(v.ticket(), pso);
    switch (spec.mode) {
        .lse => {
            const r0 = comptime g.LMH_S17_TABLE[0].graph.single;
            try enc.setTensorReadOnly(x_rot, comptime bufSlot(r0, "x_rot"));
            try enc.setTensorReadOnly(wq, comptime bufSlot(r0, "wq"));
            try enc.setTensorReadOnly(ws, comptime bufSlot(r0, "ws"));
            try enc.setTensorReadOnly(out_v, comptime bufSlot(r0, "out_v"));
            try enc.setTensorReadOnly(out_i, comptime bufSlot(r0, "out_i"));
            try enc.setTensorReadOnly(out_max_opt.?, comptime bufSlot(r0, "out_max"));
            try enc.setTensorReadOnly(out_sum_opt.?, comptime bufSlot(r0, "out_sum"));
            try enc.setTensor(top_ids, comptime bufSlot(r0, "top_ids"));
            try enc.setTensor(top_lps_opt.?, comptime bufSlot(r0, "top_lps"));
            try enc.setValue(g.PkgESoftcapParams, &p, comptime paramsSlot(r0));
        },
        .topk => {
            const r0 = comptime g.LMH_S17_TABLE[1].graph.single;
            try enc.setTensorReadOnly(x_rot, comptime bufSlot(r0, "x_rot"));
            try enc.setTensorReadOnly(wq, comptime bufSlot(r0, "wq"));
            try enc.setTensorReadOnly(ws, comptime bufSlot(r0, "ws"));
            try enc.setTensorReadOnly(out_v, comptime bufSlot(r0, "out_v"));
            try enc.setTensorReadOnly(out_i, comptime bufSlot(r0, "out_i"));
            try enc.setTensor(top_ids, comptime bufSlot(r0, "top_ids"));
            try enc.setTensor(top_lps_opt.?, comptime bufSlot(r0, "top_lps"));
            try enc.setValue(g.PkgESoftcapParams, &p, comptime paramsSlot(r0));
        },
        .greedy => {
            const r0 = comptime g.LMH_S17_TABLE[2].graph.single;
            try enc.setTensorReadOnly(x_rot, comptime bufSlot(r0, "x_rot"));
            try enc.setTensorReadOnly(wq, comptime bufSlot(r0, "wq"));
            try enc.setTensorReadOnly(ws, comptime bufSlot(r0, "ws"));
            try enc.setTensorReadOnly(out_v, comptime bufSlot(r0, "out_v"));
            try enc.setTensorReadOnly(out_i, comptime bufSlot(r0, "out_i"));
            try enc.setTensor(top_ids, comptime bufSlot(r0, "top_ids"));
            try enc.setValue(g.PkgESoftcapParams, &p, comptime paramsSlot(r0));
        },
    }
    const grid: [3]u32 = .{ 1, v.dims.m, 1 };
    const tg: [3]u32 = .{ 256, 1, 1 };
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return makeResult(g.LMH_S17_TABLE[v.dims.row_idx].id, grid, tg, pso, v.dims.smem);
}

pub fn encodeLmhS17(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: LmhS17Spec,
    x_rot: qs.Tensor,
    wq: qs.Tensor,
    ws: qs.Tensor,
    out_v: qs.Tensor,
    out_i: qs.Tensor,
    out_max_opt: ?qs.Tensor,
    out_sum_opt: ?qs.Tensor,
    top_ids: qs.Tensor,
    top_lps_opt: ?qs.Tensor,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS17Arg) = .init(.{
        .x_rot = x_rot.facts(),
        .wq = wq.facts(),
        .ws = ws.facts(),
        .out_v = out_v.facts(),
        .out_i = out_i.facts(),
        .out_max = if (out_max_opt) |t| t.facts() else null,
        .out_sum = if (out_sum_opt) |t| t.facts() else null,
        .top_ids = top_ids.facts(),
        .top_lps = if (top_lps_opt) |t| t.facts() else null,
    });
    const v = try op_contract.validate(&LMH_S17_CONTRACT, .metal, &facts, spec);
    var fc: qs.FnConstants = .none;
    try fc.putUint32(205, v.dims.n_tot);
    try fc.putUint32(206, v.dims.k);
    try fc.putUint32(209, @intFromBool(spec.is_row_mode));
    try fc.putUint32(217, spec.vocab);
    try fc.putUint32(218, spec.num_tgs);
    try fc.putUint32(221, spec.topk_p1);
    try fc.putUint32(223, v.dims.out_dt_code);
    if (spec.mode == .greedy) {
        try fc.putUint32(224, spec.rerank_k);
    } else {
        try fc.putUint32(220, spec.topk);
    }
    const pso = try getPsoFc(dev, cache, LMH_S17_BUNDLES[v.dims.row_idx], &fc);
    return encodeLmhS17WithPso(enc, pso, spec, x_rot, wq, ws, out_v, out_i, out_max_opt, out_sum_opt, top_ids, top_lps_opt);
}

// =============================================================================
// 17. LM-Head STEP 19 (`Q2W2A8RotQuantCore`, fixed grid `{ceilDiv(K/H_BLK, 4), M, 1}`)
// =============================================================================
pub const LmhS19Spec = struct {
    h_blk: u32 = 256,
};

pub const LmhS19Arg = enum { x, x_rot, xq, xs_sum };
const LmhS19Dims = struct { row_idx: usize, m: u32, k: u32 };
pub const LMH_S19_BUNDLES = tableBundles(g.LMH_S19_TABLE);
const LMH_S19_KERNELS = tableKernelNames(g.LMH_S19_TABLE);
comptime {
    assertTableSlotsEqual(g.LMH_S19_TABLE, &.{ "x", "x_rot", "xq", "xs_sum" }, true);
}

pub fn selectLmhS19Index(x_dt: op_contract.DType, out_dt: op_contract.DType) ?usize {
    for (g.LMH_S19_TABLE, 0..) |e, i| {
        if (cDtToQs(e.x_dt) == x_dt and cDtToQs(e.out_dt) == out_dt) return i;
    }
    return null;
}

fn validateLmhS19Dims(facts: *const op_contract.Facts(LmhS19Arg), spec: LmhS19Spec) op_contract.Error!op_contract.Need(LmhS19Arg, LmhS19Dims) {
    if (spec.h_blk != 64 and spec.h_blk != 128 and spec.h_blk != 256) return error.InvalidShape;
    const xf = facts.get(.x).?;
    const xrf = facts.get(.x_rot).?;
    const xqf = facts.get(.xq).?;
    const xssf = facts.get(.xs_sum).?;
    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    if (m == 0 or k < spec.h_blk or (k % spec.h_blk) != 0) return error.InvalidShape;
    if (xrf.shape[0] != m or xrf.shape[1] != k or xqf.shape[0] != m or xqf.shape[1] != k) return error.InvalidShape;
    if (xssf.shape[0] != k / 64 or xssf.shape[1] != m or xssf.shape[2] != 2) return error.InvalidShape;
    const ridx = selectLmhS19Index(xf.dtype, xrf.dtype) orelse return error.InvalidDType;
    const xq_align: usize = if (spec.h_blk == 256) 8 else if (spec.h_blk == 128) 4 else 1;
    if (!op_contract.isByteOffsetAligned(xf, elemBytes(xf.dtype)) or
        !op_contract.isByteOffsetAligned(xrf, elemBytes(xrf.dtype) * 2) or
        !op_contract.isByteOffsetAligned(xqf, xq_align) or
        !op_contract.isByteOffsetAligned(xssf, 8)) return error.InvalidShape;
    const mk = try op_contract.checkedMulU64(m, k);
    return .{
        .dims = .{ .row_idx = ridx, .m = m, .k = k },
        .elems = .init(.{
            .x = mk,
            .x_rot = mk,
            .xq = mk,
            .xs_sum = try op_contract.checkedMulU64(try op_contract.checkedMulU64(k / 64, m), 2),
        }),
    };
}

pub const LMH_S19_CONTRACT: op_contract.OpContract(LmhS19Arg, Route, LmhS19Spec, LmhS19Dims) = .{
    .args = .init(.{
        .x = roArg(op_contract.Rank.exact(2), FLOAT_DTYPES, true),
        .x_rot = woArg(op_contract.Rank.exact(2), FLOAT_DTYPES, true),
        .xq = woArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.int8), true),
        .xs_sum = woArg(op_contract.Rank.exact(3), op_contract.DTypeSet.only(.float32), true),
    }),
    .kernels = .init(.{ .metal = &LMH_S19_KERNELS }),
    .dims = validateLmhS19Dims,
};

pub fn encodeLmhS19WithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: LmhS19Spec,
    x: qs.Tensor,
    x_rot: qs.Tensor,
    xq: qs.Tensor,
    xs_sum: qs.Tensor,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS19Arg) = .init(.{ .x = x.facts(), .x_rot = x_rot.facts(), .xq = xq.facts(), .xs_sum = xs_sum.facts() });
    const v = try op_contract.validate(&LMH_S19_CONTRACT, .metal, &facts, spec);
    const bundle = LMH_S19_BUNDLES[v.dims.row_idx];
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.InvalidShape;
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < 128) return error.OccupancyFloorFailed;
    const p: g.PkgEMRowsParams = .{ .m_rows = v.dims.m };
    const r0 = comptime g.LMH_S19_TABLE[0].graph.single;
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(x, comptime bufSlot(r0, "x"));
    try enc.setTensor(x_rot, comptime bufSlot(r0, "x_rot"));
    try enc.setTensor(xq, comptime bufSlot(r0, "xq"));
    try enc.setTensor(xs_sum, comptime bufSlot(r0, "xs_sum"));
    try enc.setValue(g.PkgEMRowsParams, &p, comptime paramsSlot(r0));
    // Exact v1 grid (`src/w8a8/hint8_decode.zig:1819`): `(ceil(nb / 4) * 128, M, 1)`.
    const nb: u32 = v.dims.k / spec.h_blk;
    const grid: [3]u32 = .{ ceilDiv(nb, 4), v.dims.m, 1 };
    const tg: [3]u32 = .{ 128, 1, 1 };
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return makeResult(g.LMH_S19_TABLE[v.dims.row_idx].id, grid, tg, pso, 0);
}

pub fn encodeLmhS19(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: LmhS19Spec,
    x: qs.Tensor,
    x_rot: qs.Tensor,
    xq: qs.Tensor,
    xs_sum: qs.Tensor,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS19Arg) = .init(.{ .x = x.facts(), .x_rot = x_rot.facts(), .xq = xq.facts(), .xs_sum = xs_sum.facts() });
    const v = try op_contract.validate(&LMH_S19_CONTRACT, .metal, &facts, spec);
    var fc: qs.FnConstants = .none;
    try fc.putUint32(206, v.dims.k);
    try fc.putUint32(208, spec.h_blk);
    try fc.putUint32(214, invSqrtF32Bits(spec.h_blk));
    const pso = try getPsoFc(dev, cache, LMH_S19_BUNDLES[v.dims.row_idx], &fc);
    return encodeLmhS19WithPso(enc, pso, spec, x, x_rot, xq, xs_sum);
}

// =============================================================================
// Host Unit Tests (Negative Contracts, Alignment, SMEM, Softcap, Graph Selection)
// =============================================================================
fn makeFacts(dt: op_contract.DType, dims: []const u32, offset: usize, id: usize) op_contract.ArgFacts {
    var shape: [op_contract.MAX_DIMS]i32 = @splat(0);
    var strides: [op_contract.MAX_DIMS]i64 = @splat(0);
    var stride: i64 = 1;
    var i: usize = dims.len;
    while (i > 0) {
        i -= 1;
        shape[i] = @intCast(dims[i]);
        strides[i] = stride;
        stride *= @as(i64, @intCast(dims[i]));
    }
    return .{
        .buffer_id = id,
        .dtype = dt,
        .ndim = @intCast(dims.len),
        .shape = shape,
        .strides = strides,
        .byte_offset = offset,
    };
}

test "pkg_e nax_int8: softcap normalizes -0.0 and negative to 0" {
    try std.testing.expectEqual(@as(u32, 0), softcapBits(-0.0).cap);
    try std.testing.expectEqual(@as(u32, 0), softcapBits(-5.0).cap);
    try std.testing.expectEqual(@as(u32, 0), softcapBits(0.0).cap);
    try std.testing.expect(softcapBits(30.0).cap != 0);
}

test "pkg_e nax_int8: mode 3 SMEM bound and mode 4 K%512 & inds length" {
    const f3: op_contract.Facts(MoeCoopArg) = .init(.{
        .xq = makeFacts(.int8, &.{ 64, 4096 }, 0, 1),
        .xs = makeFacts(.float32, &.{ 32, 64 }, 0, 2),
        .w = makeFacts(.int8, &.{ 2, 128, 4096 }, 0, 3),
        .ws = makeFacts(.float32, &.{ 2, 128, 32 }, 0, 4),
        .tiles = makeFacts(.uint32, &.{ 1, 4 }, 0, 5),
        .tcount = makeFacts(.uint32, &.{1}, 0, 6),
        .rmap = makeFacts(.uint32, &.{64}, 0, 7),
        .y = makeFacts(.bfloat16, &.{ 64, 128 }, 0, 8),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_COOP_CONTRACT, .metal, &f3, .{ .fg = 128, .mapped = true, .n = 128, .k = 4096, .max_tiles = 1, .xs_rows = 64 }));

    const f4_k256: op_contract.Facts(MoeGemvArg) = .init(.{
        .x_rot = makeFacts(.float32, &.{ 4, 256 }, 0, 1),
        .w = makeFacts(.int8, &.{ 2, 16, 256 }, 0, 2),
        .ws = makeFacts(.float32, &.{ 2, 16, 1 }, 0, 3),
        .inds = makeFacts(.uint32, &.{4}, 0, 4),
        .y = makeFacts(.bfloat16, &.{ 4, 16 }, 0, 5),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_GEMV_CONTRACT, .metal, &f4_k256, .{ .total_pairs = 4, .n = 16, .k = 256, .topk = 2, .is_stage1 = true }));

    const f4_inds: op_contract.Facts(MoeGemvArg) = .init(.{
        .x_rot = makeFacts(.float32, &.{ 4, 512 }, 0, 1),
        .w = makeFacts(.int8, &.{ 2, 16, 512 }, 0, 2),
        .ws = makeFacts(.float32, &.{ 2, 16, 2 }, 0, 3),
        .inds = makeFacts(.uint32, &.{3}, 0, 4),
        .y = makeFacts(.bfloat16, &.{ 4, 16 }, 0, 5),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_GEMV_CONTRACT, .metal, &f4_inds, .{ .total_pairs = 4, .n = 16, .k = 512, .topk = 2, .is_stage1 = true }));
}

test "pkg_e nax_int8: STEP 9 wq_q4 and STEP 18 w strict 16-byte alignment & SMEM" {
    const f9: op_contract.Facts(LmhS9Arg) = .init(.{
        .wq = makeFacts(.int8, &.{ 32, 256 }, 0, 1),
        .ws = makeFacts(.float32, &.{ 1, 32 }, 0, 2),
        .wq_q4 = makeFacts(.uint8, &.{ 32, 128 }, 4, 3),
        .ws_q4 = makeFacts(.float16, &.{ 32, 4 }, 0, 4),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&LMH_S9_CONTRACT, .metal, &f9, {}));

    const f18_align: op_contract.Facts(S18Arg) = .init(.{
        .x_rot = makeFacts(.bfloat16, &.{ 4, 2048 }, 0, 1),
        .w = makeFacts(.uint32, &.{ 32, 256 }, 4, 2),
        .scales = makeFacts(.bfloat16, &.{ 32, 32 }, 0, 3),
        .biases = makeFacts(.bfloat16, &.{ 32, 32 }, 0, 4),
        .y = makeFacts(.bfloat16, &.{ 4, 32 }, 0, 5),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&Q4_AFFINE_S18_CONTRACT, .metal, &f18_align, .{ .stage_x = false }));

    const f18_smem: op_contract.Facts(S18Arg) = .init(.{
        .x_rot = makeFacts(.bfloat16, &.{ 4, 2048 }, 0, 1),
        .w = makeFacts(.uint32, &.{ 32, 256 }, 0, 2),
        .scales = makeFacts(.bfloat16, &.{ 32, 32 }, 0, 3),
        .biases = makeFacts(.bfloat16, &.{ 32, 32 }, 0, 4),
        .y = makeFacts(.bfloat16, &.{ 4, 32 }, 0, 5),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&Q4_AFFINE_S18_CONTRACT, .metal, &f18_smem, .{ .stage_x = true, .sum64_tg = true }));
    _ = try op_contract.validate(&Q4_AFFINE_S18_CONTRACT, .metal, &f18_smem, .{ .stage_x = true, .sum64_tg = false });
}

test "pkg_e nax_int8: BM=1 never picked for M > 1 and STEP 17 rerank_k=16 only for greedy" {
    const idx1 = selectGemvStep2Index(.bfloat16, .bfloat16, 1, false).?;
    const idx2 = selectGemvStep2Index(.bfloat16, .bfloat16, 2, false).?;
    try std.testing.expectEqual(@as(u32, 1), g.GEMV_STEP2_TABLE[idx1].max_m);
    try std.testing.expectEqual(@as(u32, 2), g.GEMV_STEP2_TABLE[idx2].min_m);

    const f17: op_contract.Facts(LmhS17Arg) = .init(.{
        .x_rot = makeFacts(.float16, &.{ 2, 256 }, 0, 1),
        .wq = makeFacts(.int8, &.{ 64, 256 }, 0, 2),
        .ws = makeFacts(.float32, &.{ 1, 64 }, 0, 3),
        .out_v = makeFacts(.float32, &.{ 2, 2, 4 }, 0, 4),
        .out_i = makeFacts(.int32, &.{ 2, 2, 4 }, 0, 5),
        .out_max = makeFacts(.float32, &.{ 2, 2 }, 0, 6),
        .out_sum = makeFacts(.float32, &.{ 2, 2 }, 0, 7),
        .top_ids = makeFacts(.int32, &.{ 2, 4 }, 0, 8),
        .top_lps = makeFacts(.float32, &.{ 2, 4 }, 0, 9),
    });
    try std.testing.expectError(
        error.InvalidShape,
        op_contract.validate(&LMH_S17_CONTRACT, .metal, &f17, .{ .mode = .lse, .vocab = 64, .num_tgs = 2, .topk_p1 = 4, .topk = 4, .rerank_k = 16 }),
    );
}

test "pkg_e nax_int8: STEP 15 SIMT GEMV & WideGemv refusal matches v1 boundaries" {
    const mk = struct {
        fn run(m: u32, k: u32, vocab: u32, topk_p1: u32, need_lse: bool) op_contract.Facts(LmhS15GemvArg) {
            const num_tgs: u32 = (vocab + 127) / 128;
            const topk1 = (!need_lse) and (topk_p1 == 1);
            return .init(.{
                .x_rot = makeFacts(.float16, &.{ m, k }, 0, 1),
                .wq_q2 = makeFacts(.uint8, &.{ vocab, k / 4 }, 0, 2),
                .ws_q2 = makeFacts(.float16, &.{ vocab, k / 64 }, 0, 3),
                .wb_q2 = makeFacts(.float16, &.{ vocab, k / 64 }, 0, 4),
                .mask = makeFacts(.uint8, &.{vocab}, 0, 5),
                .out_v = if (topk1) makeFacts(.float32, &.{ m, num_tgs }, 0, 6) else makeFacts(.float32, &.{ m, num_tgs, topk_p1 }, 0, 6),
                .out_i = if (topk1) makeFacts(.int32, &.{ m, num_tgs }, 0, 7) else makeFacts(.int32, &.{ m, num_tgs, topk_p1 }, 0, 7),
                .out_max = if (need_lse) makeFacts(.float32, &.{ m, num_tgs }, 0, 8) else null,
                .out_sum = if (need_lse) makeFacts(.float32, &.{ m, num_tgs }, 0, 9) else null,
            });
        }
    }.run;

    // K=192 (<256) and K=320 (not %256) refused; K=256 and K=4096 (sum64=false) accepted
    const f_k192 = mk(4, 192, 256, 4, false);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&LMH_S15_GEMV_CONTRACT, .metal, &f_k192, .{ .need_lse = false, .sum64_tg = true, .vocab = 256, .topk_p1 = 4 }));
    const f_k4096 = mk(4, 4096, 256, 4, false);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&LMH_S15_GEMV_CONTRACT, .metal, &f_k4096, .{ .need_lse = false, .sum64_tg = true, .vocab = 256, .topk_p1 = 4 }));
    _ = try op_contract.validate(&LMH_S15_GEMV_CONTRACT, .metal, &f_k4096, .{ .need_lse = false, .sum64_tg = false, .vocab = 256, .topk_p1 = 4 });

    // M=129 (>128) refused; WIDE_REG_W requires M>16, sum64_tg, K<=2048, topk_p1<=8
    const f_m129 = mk(129, 256, 256, 4, false);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&LMH_S15_GEMV_CONTRACT, .metal, &f_m129, .{ .need_lse = false, .sum64_tg = true, .vocab = 256, .topk_p1 = 4 }));
    const f_m16 = mk(16, 256, 256, 4, false);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&LMH_S15_GEMV_CONTRACT, .metal, &f_m16, .{ .need_lse = false, .sum64_tg = true, .wide_reg_w = true, .vocab = 256, .topk_p1 = 4 }));
    const f_m17_k9 = mk(17, 256, 256, 9, false);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&LMH_S15_GEMV_CONTRACT, .metal, &f_m17_k9, .{ .need_lse = false, .sum64_tg = true, .wide_reg_w = true, .vocab = 256, .topk_p1 = 9 }));
    const f_m17 = mk(17, 2048, 256, 8, true);
    _ = try op_contract.validate(&LMH_S15_GEMV_CONTRACT, .metal, &f_m17, .{ .need_lse = true, .sum64_tg = true, .wide_reg_w = true, .vocab = 256, .topk_p1 = 8 });
}
