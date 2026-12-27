// SPDX-License-Identifier: Apache-2.0
//! Fail-closed `op_contract` Metal 4.0 runtime dispatchers for Package E F5a (`groups/nax_int8/` GEMV & MoE).
//! Single-owner graph tables from `f5a_graphs.zig` drive `validate()`, `encode*()`, `encode*WithPso()`, and the gate.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const fc_pipeline = @import("fc_pipeline");
const g = @import("f5a_graphs.zig");
const rules = @import("f5a_rules.zig");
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

fn checkWsHint8(wsf: op_contract.ArgFacts, fmt: rules.Hint8FormatDims, n: u32, k: u32) op_contract.Error!struct { is_row: bool, elems: u64 } {
    if (!op_contract.isByteOffsetAligned(wsf, 4)) return error.InvalidShape;
    if (wsf.ndim == 1) {
        if (wsf.shape[0] != n) return error.InvalidShape;
        return .{ .is_row = true, .elems = n };
    }
    if (fmt.row_only_scale) return error.InvalidShape;
    const nb = k / fmt.scale_blk;
    if (wsf.ndim != 2 or wsf.shape[0] != nb or wsf.shape[1] != n) return error.InvalidShape;
    return .{ .is_row = false, .elems = try op_contract.checkedMulU64(nb, n) };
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
    if (spec.fg != 256) return error.InvalidShape;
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

fn moeCoopFnConstants(d: MoeCoopDims) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putUint32(200, d.n);
    try fc.putUint32(201, d.k);
    return fc;
}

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
    const expected_fc = try moeCoopFnConstants(v.dims);
    try fc_pipeline.bindChecked(enc, v.ticket(), bundle, pso, &expected_fc, 256);

    const p: g.F5aXsRowsParams = .{ .xs_rows = v.dims.xs_rows };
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
    const fc = try moeCoopFnConstants(v.dims);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, MOE_COOP_BUNDLES[v.dims.row_idx], &fc);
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

fn moeGemvFnConstants(d: MoeGemvDims, spec: MoeGemvSpec) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putUint32(200, d.n);
    try fc.putUint32(201, d.k);
    try fc.putUint32(203, if (spec.is_stage1) spec.topk else 1);
    try fc.putUint32(204, @intFromBool(spec.is_stage1));
    return fc;
}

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
    const expected_fc = try moeGemvFnConstants(v.dims, spec);
    try fc_pipeline.bindChecked(enc, v.ticket(), bundle, pso, &expected_fc, 256);

    const r0 = comptime g.MOE_GEMV_TABLE[0].graph.single;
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
    const facts: op_contract.Facts(MoeGemvArg) = .init(.{
        .x_rot = x_rot.facts(),
        .w = w.facts(),
        .ws = ws.facts(),
        .inds = inds.facts(),
        .y = y.facts(),
    });
    const v = try op_contract.validate(&MOE_GEMV_CONTRACT, .metal, &facts, spec);
    const fc = try moeGemvFnConstants(v.dims, spec);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, MOE_GEMV_BUNDLES[v.dims.row_idx], &fc);
    return encodeMoeGemvWithPso(enc, pso, spec, x_rot, w, ws, inds, y);
}

// =============================================================================
// 3. hint8_gemv.metal STEP 2 (8 graphs) & SMEM_X (2 graphs, fallback to plain for M=9..16)
// =============================================================================
pub const GemvStep2Spec = struct {
    nsg: u32 = 4,
    fast_mode: u8 = 0, // 0=plain, 1=RPT2, 2=PAIR1, 3=SMEM_X (falls back to plain at M=9..16 like v1)
};

pub const GemvS2Arg = enum { x_rot, wq, ws, y };
const GemvS2Dims = struct { row_idx: usize, m: u32, n: u32, k: u32, b_blk: u32, is_row: bool, smem_x: bool, eff_fast_mode: u8, smem: u32 };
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
    if (spec.nsg != 2 and spec.nsg != 4 and spec.nsg != 8) return error.InvalidShape;
    if (spec.fast_mode > 3) return error.InvalidShape;
    if (spec.fast_mode == 3 and spec.nsg != 4) return error.InvalidShape;

    const xf = facts.get(.x_rot).?;
    const wqf = facts.get(.wq).?;
    const wsf = facts.get(.ws).?;
    const yf = facts.get(.y).?;
    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n = try op_contract.checkedPosDimU32(wqf.shape[0]);
    if (m < 1 or m > 16 or n < 1 or k < 64 or (k % 64) != 0 or k > 65536 or wqf.shape[1] != k) return error.InvalidShape;
    if (yf.shape[0] != m or yf.shape[1] != n) return error.InvalidShape;

    const fmt = rules.resolveHint8FormatDims(k) orelse return error.InvalidShape;
    const ws_info = try checkWsHint8(wsf, fmt, n, k);
    const b_blk = rules.resolveRowBBlk(m, k, ws_info.is_row) orelse return error.InvalidShape;

    // Match v1 `hint8_gemv.zig`: `GEMV_SMEM_X` (fast_mode 3) falls back to plain GEMV for M=9..16.
    const smem_x = (spec.fast_mode == 3 and m <= 8);
    const eff_fast_mode: u8 = if (spec.fast_mode == 3 and m > 8) 0 else spec.fast_mode;
    const ridx = selectGemvStep2Index(xf.dtype, yf.dtype, m, smem_x) orelse return error.InvalidDType;
    const smem: u32 = if (smem_x) g.GEMV_SMEMX_TABLE[ridx].smem else 0;
    if (smem_x and 2 * m * b_blk * elemBytes(xf.dtype) > smem) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(xf, 16) or !op_contract.isByteOffsetAligned(wqf, 16) or
        !op_contract.isByteOffsetAligned(yf, elemBytes(yf.dtype))) return error.InvalidShape;

    return .{
        .dims = .{ .row_idx = ridx, .m = m, .n = n, .k = k, .b_blk = b_blk, .is_row = ws_info.is_row, .smem_x = smem_x, .eff_fast_mode = eff_fast_mode, .smem = smem },
        .elems = .init(.{
            .x_rot = try op_contract.checkedMulU64(m, k),
            .wq = try op_contract.checkedMulU64(n, k),
            .ws = ws_info.elems,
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

fn gemvS2FnConstants(d: GemvS2Dims, spec: GemvStep2Spec) qs.Error!qs.FnConstants {
    const max_m = if (d.smem_x) g.GEMV_SMEMX_TABLE[d.row_idx].max_m else g.GEMV_STEP2_TABLE[d.row_idx].max_m;
    var fc: qs.FnConstants = .none;
    try fc.putUint32(205, d.n);
    try fc.putUint32(206, d.k);
    if (max_m > 1) try fc.putUint32(207, d.m);
    try fc.putUint32(208, d.b_blk);
    try fc.putUint32(209, @intFromBool(d.is_row));
    if (!d.smem_x) {
        try fc.putUint32(210, spec.nsg);
        try fc.putUint32(211, d.eff_fast_mode);
    }
    return fc;
}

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
    const expected_fc = try gemvS2FnConstants(v.dims, spec);
    try fc_pipeline.bindChecked(enc, v.ticket(), bundle, pso, &expected_fc, spec.nsg * 32);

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
    const lpr: u32 = v.dims.b_blk / 16;
    const rpt: u32 = if (v.dims.eff_fast_mode == 1) 2 else 1;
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
    const fc = try gemvS2FnConstants(v.dims, spec);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, bundle, &fc);
    return encodeGemvStep2WithPso(enc, pso, spec, x_rot, wq, ws, y);
}

// =============================================================================
// 4. hint8_gemv.metal STEP 5 Multi3 (`Hint8F5aGemvCore`, 2 graphs: bf16_bf16_{bm1,bm16})
// =============================================================================
pub const GemvMulti3Spec = struct {
    nsg: u32 = 4,
    n0: u32,
    n01: u32,
};

pub const GemvM3Arg = enum { x0, x1, x2, wq, ws, y };
const GemvM3Dims = struct { row_idx: usize, m: u32, n: u32, k: u32, b_blk: u32, is_row: bool };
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
    if (m < 1 or m > 16 or n < 1 or k < 64 or (k % 64) != 0 or k > 65536) return error.InvalidShape;
    if (x1f.dtype != x0f.dtype or x2f.dtype != x0f.dtype) return error.InvalidDType;
    if (x1f.shape[0] != m or x1f.shape[1] != k or x2f.shape[0] != m or x2f.shape[1] != k) return error.InvalidShape;
    if (wqf.shape[1] != k or yf.shape[0] != m or yf.shape[1] != n) return error.InvalidShape;
    if (spec.n0 > spec.n01 or spec.n01 > n) return error.InvalidShape;
    const fmt = rules.resolveHint8FormatDims(k) orelse return error.InvalidShape;
    const ws_info = try checkWsHint8(wsf, fmt, n, k);
    const b_blk = rules.resolveRowBBlk(m, k, ws_info.is_row) orelse return error.InvalidShape;
    const ridx = selectGemvMulti3Index(x0f.dtype, yf.dtype, m) orelse return error.InvalidDType;
    if (!op_contract.isByteOffsetAligned(x0f, 16) or !op_contract.isByteOffsetAligned(x1f, 16) or
        !op_contract.isByteOffsetAligned(x2f, 16) or !op_contract.isByteOffsetAligned(wqf, 16) or
        !op_contract.isByteOffsetAligned(yf, elemBytes(yf.dtype))) return error.InvalidShape;
    const x_elems = try op_contract.checkedMulU64(m, k);
    return .{
        .dims = .{ .row_idx = ridx, .m = m, .n = n, .k = k, .b_blk = b_blk, .is_row = ws_info.is_row },
        .elems = .init(.{
            .x0 = x_elems,
            .x1 = x_elems,
            .x2 = x_elems,
            .wq = try op_contract.checkedMulU64(n, k),
            .ws = ws_info.elems,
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

fn gemvM3FnConstants(d: GemvM3Dims, spec: GemvMulti3Spec) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putUint32(205, d.n);
    try fc.putUint32(206, d.k);
    if (g.GEMV_MULTI3_TABLE[d.row_idx].max_m > 1) try fc.putUint32(207, d.m);
    try fc.putUint32(208, d.b_blk);
    try fc.putUint32(209, @intFromBool(d.is_row));
    try fc.putUint32(210, spec.nsg);
    try fc.putUint32(212, spec.n0);
    try fc.putUint32(213, spec.n01);
    return fc;
}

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
    const expected_fc = try gemvM3FnConstants(v.dims, spec);
    try fc_pipeline.bindChecked(enc, v.ticket(), bundle, pso, &expected_fc, spec.nsg * 32);

    const r0 = comptime g.GEMV_MULTI3_TABLE[0].graph.single;
    try enc.setTensorReadOnly(x0, comptime bufSlot(r0, "x0"));
    try enc.setTensorReadOnly(x1, comptime bufSlot(r0, "x1"));
    try enc.setTensorReadOnly(x2, comptime bufSlot(r0, "x2"));
    try enc.setTensorReadOnly(wq, comptime bufSlot(r0, "wq"));
    try enc.setTensorReadOnly(ws, comptime bufSlot(r0, "ws"));
    try enc.setTensor(y, comptime bufSlot(r0, "y"));
    const bn: u32 = spec.nsg * (32 / (v.dims.b_blk / 16));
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
    const fc = try gemvM3FnConstants(v.dims, spec);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, GEMV_M3_BUNDLES[v.dims.row_idx], &fc);
    return encodeGemvMulti3WithPso(enc, pso, spec, x0, x1, x2, wq, ws, y);
}

// =============================================================================
// 5. STEP 3 Fused Rotate + GEMV (`Hint8FusedRotGemvCore`, 2 graphs: bf16_bf16_{bm1,bm16})
// =============================================================================
pub const FusedRotS3Spec = struct {};

pub const S3Arg = enum { x, wq, ws, y };
const S3Dims = struct { row_idx: usize, m: u32, n: u32, k: u32, h_blk: u32, is_row: bool, smem: u32 };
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

fn validateS3Dims(facts: *const op_contract.Facts(S3Arg), _: FusedRotS3Spec) op_contract.Error!op_contract.Need(S3Arg, S3Dims) {
    const xf = facts.get(.x).?;
    const wqf = facts.get(.wq).?;
    const wsf = facts.get(.ws).?;
    const yf = facts.get(.y).?;
    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n = try op_contract.checkedPosDimU32(wqf.shape[0]);
    if (m < 1 or m > 16 or n < 1 or k < 64 or (k % 64) != 0 or k > 65536) return error.InvalidShape;
    if (wqf.shape[1] != k or yf.shape[0] != m or yf.shape[1] != n) return error.InvalidShape;
    const fmt = rules.resolveHint8FormatDims(k) orelse return error.InvalidShape;
    const ws_info = try checkWsHint8(wsf, fmt, n, k);
    const h_blk = fmt.h_blk;
    const ridx = selectFusedRotS3Index(xf.dtype, yf.dtype, m) orelse return error.InvalidDType;
    const smem = g.FUSED_ROT_S3_TABLE[ridx].smem;
    if (m * h_blk * 4 > smem) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(xf, elemBytes(xf.dtype)) or !op_contract.isByteOffsetAligned(wqf, 16) or
        !op_contract.isByteOffsetAligned(yf, elemBytes(yf.dtype))) return error.InvalidShape;
    return .{
        .dims = .{ .row_idx = ridx, .m = m, .n = n, .k = k, .h_blk = h_blk, .is_row = ws_info.is_row, .smem = smem },
        .elems = .init(.{
            .x = try op_contract.checkedMulU64(m, k),
            .wq = try op_contract.checkedMulU64(n, k),
            .ws = ws_info.elems,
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

fn s3FnConstants(d: S3Dims) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putUint32(205, d.n);
    try fc.putUint32(206, d.k);
    if (g.FUSED_ROT_S3_TABLE[d.row_idx].max_m > 1) try fc.putUint32(207, d.m);
    try fc.putUint32(208, d.h_blk);
    try fc.putUint32(209, @intFromBool(d.is_row));
    try fc.putUint32(214, invSqrtF32Bits(d.h_blk));
    return fc;
}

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
    const expected_fc = try s3FnConstants(v.dims);
    try fc_pipeline.bindChecked(enc, v.ticket(), bundle, pso, &expected_fc, 128);

    const r0 = comptime g.FUSED_ROT_S3_TABLE[0].graph.single;
    try enc.setTensorReadOnly(x, comptime bufSlot(r0, "x"));
    try enc.setTensorReadOnly(wq, comptime bufSlot(r0, "wq"));
    try enc.setTensorReadOnly(ws, comptime bufSlot(r0, "ws"));
    try enc.setTensor(y, comptime bufSlot(r0, "y"));
    const bn: u32 = 4 * (32 / (v.dims.h_blk / 16));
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
    const fc = try s3FnConstants(v.dims);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, S3_BUNDLES[v.dims.row_idx], &fc);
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

fn s8FnConstants(d: S8Dims, spec: I8SmallMS8Spec) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putUint32(205, d.n);
    try fc.putUint32(206, d.k);
    if (g.I8_SMALLM_S8_TABLE[d.row_idx].max_m > 1) try fc.putUint32(207, d.m);
    try fc.putUint32(210, spec.nsg);
    return fc;
}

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
    const expected_fc = try s8FnConstants(v.dims, spec);
    try fc_pipeline.bindChecked(enc, v.ticket(), bundle, pso, &expected_fc, spec.nsg * 32);

    const r0 = comptime g.I8_SMALLM_S8_TABLE[0].graph.single;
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
    const fc = try s8FnConstants(v.dims, spec);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, S8_BUNDLES[v.dims.row_idx], &fc);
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

fn s11FnConstants(d: S11Dims) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putUint32(205, d.n);
    try fc.putUint32(207, d.m);
    return fc;
}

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
    const expected_fc = try s11FnConstants(v.dims);
    try fc_pipeline.bindChecked(enc, v.ticket(), bundle, pso, &expected_fc, 128);

    const r0 = comptime g.SWIGLU_ROT_S11_TABLE[0].graph.single;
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
    const fc = try s11FnConstants(v.dims);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, S11_BUNDLES[v.dims.row_idx], &fc);
    return encodeSwigluRotS11WithPso(enc, pso, x_gu, wq, ws, y);
}

// =============================================================================
// 8. STEP 18 Affine Q4-G64 GEMV (`Hint8Q4G64AffineGemvCore`, 1 graph: stg_bf16_bf16_bf16)
// =============================================================================
pub const Q4AffineS18Spec = struct {};

pub const S18Arg = enum { x_rot, w, scales, biases, y };
const S18Dims = struct { row_idx: usize, m: u32, n: u32, k: u32, sum64_tg: bool, smem: u32 };
pub const S18_BUNDLES = tableBundles(g.Q4_AFFINE_S18_TABLE);
const S18_KERNELS = tableKernelNames(g.Q4_AFFINE_S18_TABLE);

pub fn selectQ4AffineS18Index(x_dt: op_contract.DType, sb_dt: op_contract.DType, out_dt: op_contract.DType, staged: bool) ?usize {
    for (g.Q4_AFFINE_S18_TABLE, 0..) |e, i| {
        if (e.staged == staged and cDtToQs(e.x_dt) == x_dt and cDtToQs(e.sb_dt) == sb_dt and cDtToQs(e.out_dt) == out_dt) return i;
    }
    return null;
}

fn validateS18Dims(facts: *const op_contract.Facts(S18Arg), _: Q4AffineS18Spec) op_contract.Error!op_contract.Need(S18Arg, S18Dims) {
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

    // Derive exact v1 staging mode via shared `f5a_rules.resolveQ4G64Mode` (0 = unstaged -> refused as uncalled).
    const mode_idx = rules.resolveQ4G64Mode(m, k, xf.dtype == .float32);
    if (mode_idx == 0) return error.InvalidShape;
    const sum64_tg = (mode_idx == 2);

    const ridx = selectQ4AffineS18Index(xf.dtype, sf.dtype, yf.dtype, true) orelse return error.InvalidDType;
    const smem = g.Q4_AFFINE_S18_TABLE[ridx].smem;

    if (!op_contract.isByteOffsetAligned(xf, elemBytes(xf.dtype) * 4) or
        !op_contract.isByteOffsetAligned(wf, 16) or
        !op_contract.isByteOffsetAligned(sf, elemBytes(sf.dtype)) or
        !op_contract.isByteOffsetAligned(bf, elemBytes(bf.dtype)) or
        !op_contract.isByteOffsetAligned(yf, elemBytes(yf.dtype))) return error.InvalidShape;

    const sb_elems = try op_contract.checkedMulU64(n, k / 64);
    return .{
        .dims = .{ .row_idx = ridx, .m = m, .n = n, .k = k, .sum64_tg = sum64_tg, .smem = smem },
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

fn s18FnConstants(d: S18Dims) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putUint32(205, d.n);
    try fc.putUint32(206, d.k);
    try fc.putUint32(207, d.m);
    try fc.putUint32(215, 1);
    try fc.putUint32(216, @intFromBool(d.sum64_tg));
    return fc;
}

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
    const expected_fc = try s18FnConstants(v.dims);
    try fc_pipeline.bindChecked(enc, v.ticket(), bundle, pso, &expected_fc, 128);

    const r0 = comptime g.Q4_AFFINE_S18_TABLE[0].graph.single;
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
    const fc = try s18FnConstants(v.dims);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, S18_BUNDLES[v.dims.row_idx], &fc);
    return encodeQ4AffineS18WithPso(enc, pso, spec, x_rot, w, scales, biases, y);
}
