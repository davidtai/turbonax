// SPDX-License-Identifier: Apache-2.0
//! Fail-closed `op_contract` Metal 4.0 runtime dispatchers for Package E F5a (`groups/nax_int8/` GEMV & MoE).
//! Single-owner graph tables from `f5a_graphs.zig` drive `validate()`, `encode*()`, `encode*WithPso()`, and the gate.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const g = @import("f5a_graphs.zig");
const base_dispatch = @import("dispatch.zig");

const op_contract = qs.op_contract;
pub const DispatchError = base_dispatch.DispatchError;
pub const DispatchResult = base_dispatch.DispatchResult;
pub const Route = base_dispatch.Route;
pub const SIMD_WIDTH: u32 = base_dispatch.SIMD_WIDTH;

const MAX_GRID_Y: u32 = 65535;
const BF16_ONLY = op_contract.DTypeSet.only(.bfloat16);
const F32_ONLY = op_contract.DTypeSet.only(.float32);
const BF16_OR_F32 = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32 });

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
// 1. hint8_moe.metal mode 3 (`NaxInt8MoeCore` ext, 2 graphs: dir_bf16, map_bf16)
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
    if (spec.n < 128 or (spec.n % 128) != 0 or spec.max_tiles == 0 or spec.max_tiles > MAX_GRID_Y or spec.xs_rows == 0) return error.InvalidShape;
    if (spec.n / 128 > MAX_GRID_Y) return error.InvalidShape;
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
        .y = woArg(op_contract.Rank.exact(2), BF16_ONLY, true),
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

    const p: g.F5aXsRowsParams = .{ .xs_rows = v.dims.xs_rows };
    try enc.bindPipeline(v.ticket(), pso);
    if (spec.mapped) {
        const r0 = comptime g.MOE_COOP_TABLE[1].graph.single;
        try enc.setTensorReadOnly(xq, comptime bufSlot(r0, "xq"));
        try enc.setTensorReadOnly(xs, comptime bufSlot(r0, "xs"));
        try enc.setTensorReadOnly(w, comptime bufSlot(r0, "w"));
        try enc.setTensorReadOnly(ws, comptime bufSlot(r0, "ws"));
        try enc.setTensorReadOnly(tiles, comptime bufSlot(r0, "tiles"));
        try enc.setTensorReadOnly(tcount, comptime bufSlot(r0, "tcount"));
        try enc.setTensorReadOnly(rmap_opt.?, comptime bufSlot(r0, "rmap"));
        try enc.setTensor(y, comptime bufSlot(r0, "y"));
        try enc.setValue(g.F5aXsRowsParams, &p, comptime paramsSlot(r0));
    } else {
        const r0 = comptime g.MOE_COOP_TABLE[0].graph.single;
        try enc.setTensorReadOnly(xq, comptime bufSlot(r0, "xq"));
        try enc.setTensorReadOnly(xs, comptime bufSlot(r0, "xs"));
        try enc.setTensorReadOnly(w, comptime bufSlot(r0, "w"));
        try enc.setTensorReadOnly(ws, comptime bufSlot(r0, "ws"));
        try enc.setTensorReadOnly(tiles, comptime bufSlot(r0, "tiles"));
        try enc.setTensorReadOnly(tcount, comptime bufSlot(r0, "tcount"));
        try enc.setTensor(y, comptime bufSlot(r0, "y"));
        try enc.setValue(g.F5aXsRowsParams, &p, comptime paramsSlot(r0));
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
// 2. hint8_moe.metal mode 4 (`Hint8MoeV1GemvCore`, 1 graph: bf16)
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

pub fn selectMoeGemvIndex(out_dt: op_contract.DType) ?usize {
    for (g.MOE_GEMV_TABLE, 0..) |e, i| {
        if (cDtToQs(e.out_dt) == out_dt) return i;
    }
    return null;
}

fn validateMoeGemvDims(facts: *const op_contract.Facts(MoeGemvArg), spec: MoeGemvSpec) op_contract.Error!op_contract.Need(MoeGemvArg, MoeGemvDims) {
    if (spec.k < 512 or (spec.k % 512) != 0) return error.InvalidShape;
    if (spec.n == 0 or spec.total_pairs == 0 or spec.total_pairs > MAX_GRID_Y) return error.InvalidShape;
    if (ceilDiv(spec.n, 8) > MAX_GRID_Y) return error.InvalidShape;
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
        .x_rot = roArg(op_contract.Rank.exact(2), F32_ONLY, true),
        .w = roArg(op_contract.Rank.exact(3), op_contract.DTypeSet.only(.int8), true),
        .ws = roArg(op_contract.Rank.exact(3), F32_ONLY, true),
        .inds = roArg(op_contract.Rank.exact(1), op_contract.DTypeSet.only(.uint32), true),
        .y = woArg(op_contract.Rank.exact(2), BF16_ONLY, true),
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
// 3. hint8_gemv.metal STEP 2 (8 graphs) & SMEM_X (2 graphs)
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
        .ws = roArg(op_contract.Rank.range(1, 2), F32_ONLY, true),
        .y = woArg(op_contract.Rank.exact(2), BF16_OR_F32, true),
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
// 4. hint8_gemv.metal STEP 5 Multi3 (`NaxInt8GemvCore` ext, 2 graphs: bf16_bf16_{bm1,bm16})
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
pub const GEMV_M3_BUNDLES = tableBundles(g.GEMV_MULTI3_TABLE);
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
    if (spec.nsg != 2 and spec.nsg != 4) return error.InvalidShape;
    const x0f = facts.get(.x0).?;
    const x1f = facts.get(.x1).?;
    const x2f = facts.get(.x2).?;
    const wqf = facts.get(.wq).?;
    const wsf = facts.get(.ws).?;
    const yf = facts.get(.y).?;
    const m = try op_contract.checkedPosDimU32(x0f.shape[0]);
    const k = try op_contract.checkedPosDimU32(x0f.shape[1]);
    const n = try op_contract.checkedPosDimU32(wqf.shape[0]);
    if (m < 1 or m > 16 or n < 1 or k < spec.b_blk or (k % spec.b_blk) != 0 or k > 65536) return error.InvalidShape;
    if (x1f.dtype != x0f.dtype or x2f.dtype != x0f.dtype) return error.InvalidDType;
    if (x1f.shape[0] != m or x1f.shape[1] != k or x2f.shape[0] != m or x2f.shape[1] != k) return error.InvalidShape;
    if (wqf.shape[1] != k or yf.shape[0] != m or yf.shape[1] != n) return error.InvalidShape;
    if (spec.n0 > spec.n01 or spec.n01 > n) return error.InvalidShape;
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
        .x0 = roArg(op_contract.Rank.exact(2), BF16_ONLY, true),
        .x1 = roArg(op_contract.Rank.exact(2), BF16_ONLY, true),
        .x2 = roArg(op_contract.Rank.exact(2), BF16_ONLY, true),
        .wq = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.int8), true),
        .ws = roArg(op_contract.Rank.range(1, 2), F32_ONLY, true),
        .y = woArg(op_contract.Rank.exact(2), BF16_ONLY, true),
    }),
    .kernels = .init(.{ .metal = &GEMV_M3_KERNELS }),
    .dims = validateGemvM3Dims,
};

pub fn encodeGemvMulti3WithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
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
    const bundle = GEMV_M3_BUNDLES[v.dims.row_idx];
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.InvalidShape;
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
    return encodeGemvMulti3WithPso(enc, pso, spec, x0, x1, x2, wq, ws, y);
}

// =============================================================================
// 5. STEP 3 Fused Rotate + GEMV (`Hint8FusedRotGemvCore`, 2 graphs: bf16_bf16_{bm1,bm16})
// =============================================================================
pub const FusedRotS3Spec = struct {
    b_blk: u32 = 256,
    is_row_mode: bool = false,
};

pub const S3Arg = enum { x, wq, ws, y };
const S3Dims = struct { row_idx: usize, m: u32, n: u32, k: u32, smem: u32 };
pub const S3_BUNDLES = tableBundles(g.FUSED_ROT_S3_TABLE);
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
        .x = roArg(op_contract.Rank.exact(2), BF16_ONLY, true),
        .wq = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.int8), true),
        .ws = roArg(op_contract.Rank.range(1, 2), F32_ONLY, true),
        .y = woArg(op_contract.Rank.exact(2), BF16_ONLY, true),
    }),
    .kernels = .init(.{ .metal = &S3_KERNELS }),
    .dims = validateS3Dims,
};

pub fn encodeFusedRotS3WithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: FusedRotS3Spec,
    x: qs.Tensor,
    wq: qs.Tensor,
    ws: qs.Tensor,
    y: qs.Tensor,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(S3Arg) = .init(.{ .x = x.facts(), .wq = wq.facts(), .ws = ws.facts(), .y = y.facts() });
    const v = try op_contract.validate(&FUSED_ROT_S3_CONTRACT, .metal, &facts, spec);
    const bundle = S3_BUNDLES[v.dims.row_idx];
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.InvalidShape;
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
    return encodeFusedRotS3WithPso(enc, pso, spec, x, wq, ws, y);
}

// =============================================================================
// 6. STEP 8 W8A8 B256F Small-M SIMD GEMV (`Hint8I8SmallMGemvCore`, 2 graphs: bf16_{bm1,bm16})
// =============================================================================
pub const I8SmallMS8Spec = struct {
    nsg: u32 = 4,
};

pub const S8Arg = enum { xq, xs, wq, ws, y };
const S8Dims = struct { row_idx: usize, m: u32, n: u32, k: u32 };
pub const S8_BUNDLES = tableBundles(g.I8_SMALLM_S8_TABLE);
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
        .xs = roArg(op_contract.Rank.exact(2), F32_ONLY, true),
        .wq = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.int8), true),
        .ws = roArg(op_contract.Rank.exact(2), F32_ONLY, true),
        .y = woArg(op_contract.Rank.exact(2), BF16_ONLY, true),
    }),
    .kernels = .init(.{ .metal = &S8_KERNELS }),
    .dims = validateS8Dims,
};

pub fn encodeI8SmallMS8WithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: I8SmallMS8Spec,
    xq: qs.Tensor,
    xs: qs.Tensor,
    wq: qs.Tensor,
    ws: qs.Tensor,
    y: qs.Tensor,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(S8Arg) = .init(.{ .xq = xq.facts(), .xs = xs.facts(), .wq = wq.facts(), .ws = ws.facts(), .y = y.facts() });
    const v = try op_contract.validate(&I8_SMALLM_S8_CONTRACT, .metal, &facts, spec);
    const bundle = S8_BUNDLES[v.dims.row_idx];
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.InvalidShape;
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
    return encodeI8SmallMS8WithPso(enc, pso, spec, xq, xs, wq, ws, y);
}

// =============================================================================
// 7. STEP 11 SwiGLU + FWHT256 + HINT8 GEMV (`Hint8SwigluRotGemvCore`, 1 graph: bf16_bf16)
// =============================================================================
pub const S11Arg = enum { x_gu, wq, ws, y };
const S11Dims = struct { row_idx: usize, m: u32, n: u32 };
pub const S11_BUNDLES = tableBundles(g.SWIGLU_ROT_S11_TABLE);
const S11_KERNELS = tableKernelNames(g.SWIGLU_ROT_S11_TABLE);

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
        .x_gu = roArg(op_contract.Rank.exact(2), BF16_ONLY, true),
        .wq = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.int8), true),
        .ws = roArg(op_contract.Rank.exact(2), F32_ONLY, true),
        .y = woArg(op_contract.Rank.exact(2), BF16_ONLY, true),
    }),
    .kernels = .init(.{ .metal = &S11_KERNELS }),
    .dims = validateS11Dims,
};

pub fn encodeSwigluRotS11WithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    x_gu: qs.Tensor,
    wq: qs.Tensor,
    ws: qs.Tensor,
    y: qs.Tensor,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(S11Arg) = .init(.{ .x_gu = x_gu.facts(), .wq = wq.facts(), .ws = ws.facts(), .y = y.facts() });
    const v = try op_contract.validate(&SWIGLU_ROT_S11_CONTRACT, .metal, &facts, {});
    const bundle = S11_BUNDLES[v.dims.row_idx];
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.InvalidShape;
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
    return encodeSwigluRotS11WithPso(enc, pso, x_gu, wq, ws, y);
}

// =============================================================================
// 8. STEP 18 Affine Q4-G64 GEMV (`Hint8Q4G64AffineGemvCore`, 1 graph: stg_bf16_bf16_bf16)
// =============================================================================
pub const Q4AffineS18Spec = struct {
    stage_x: bool = true,
    sum64_tg: bool = true,
};

pub const S18Arg = enum { x_rot, w, scales, biases, y };
const S18Dims = struct { row_idx: usize, m: u32, n: u32, k: u32, smem: u32 };
pub const S18_BUNDLES = tableBundles(g.Q4_AFFINE_S18_TABLE);
const S18_KERNELS = tableKernelNames(g.Q4_AFFINE_S18_TABLE);

pub fn selectQ4AffineS18Index(x_dt: op_contract.DType, sb_dt: op_contract.DType, out_dt: op_contract.DType, staged: bool) ?usize {
    for (g.Q4_AFFINE_S18_TABLE, 0..) |e, i| {
        if (e.staged == staged and cDtToQs(e.x_dt) == x_dt and cDtToQs(e.sb_dt) == sb_dt and cDtToQs(e.out_dt) == out_dt) return i;
    }
    return null;
}

fn validateS18Dims(facts: *const op_contract.Facts(S18Arg), spec: Q4AffineS18Spec) op_contract.Error!op_contract.Need(S18Arg, S18Dims) {
    if (!spec.stage_x) return error.InvalidShape;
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
    const smem_x: usize = @as(usize, m) * @as(usize, k / 4) * 8;
    const smem_sum: usize = if (spec.sum64_tg) @as(usize, m) * @as(usize, k / 64) * 4 else 0;
    if (smem_x + smem_sum > smem) return error.InvalidShape;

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
        .x_rot = roArg(op_contract.Rank.exact(2), BF16_ONLY, true),
        .w = roArg(op_contract.Rank.exact(2), op_contract.DTypeSet.only(.uint32), true),
        .scales = roArg(op_contract.Rank.exact(2), BF16_ONLY, true),
        .biases = roArg(op_contract.Rank.exact(2), BF16_ONLY, true),
        .y = woArg(op_contract.Rank.exact(2), BF16_ONLY, true),
    }),
    .kernels = .init(.{ .metal = &S18_KERNELS }),
    .dims = validateS18Dims,
};

pub fn encodeQ4AffineS18WithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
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
    const bundle = S18_BUNDLES[v.dims.row_idx];
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.InvalidShape;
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
    try fc.putUint32(215, 1);
    try fc.putUint32(216, @intFromBool(spec.sum64_tg));
    const pso = try getPsoFc(dev, cache, S18_BUNDLES[v.dims.row_idx], &fc);
    return encodeQ4AffineS18WithPso(enc, pso, spec, x_rot, w, scales, biases, y);
}
