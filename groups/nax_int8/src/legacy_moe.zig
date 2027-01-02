// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatchers for the 6 legacy MoE plugin rows (`Package D`):
//!   - `encodeMoeAddSharedGate`     (`L366`)
//!   - `encodeMoeCoopStage1PreB256` (`L367`)
//!   - `encodeMoeGatherX`           (`L368`)
//!   - `encodeMoeSwigluQuant`       (`L370`)
//!   - `encodeHint4lMoeRegdirectS1` (`L277`)
//!   - `encodeHint4lMoeRegdirectS2` (`L278`)

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const lg = @import("legacy_moe_graphs.zig");
const graphs = @import("graphs.zig");
const dispatch = @import("dispatch.zig");
const hint4l_moe_hybrid = @import("hint4l_moe_hybrid.zig");

pub const HintPromptFormat = hint4l_moe_hybrid.HintPromptFormat;

const op_contract = qs.op_contract;

fn bufSlot(comptime root: fusion.tree.Root, comptime name: []const u8) u32 {
    return comptime blk: {
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        for (abi.buffers) |b| {
            if (std.mem.eql(u8, b.name, name)) break :blk b.index;
        }
        @compileError("missing buffer slot: " ++ name);
    };
}

fn paramsSlot(comptime root: fusion.tree.Root) u32 {
    return comptime fusion.params.deriveRootAbiLayout(root, .metal).params_buffer_index;
}

fn roContig(rank: u8, dt: op_contract.DType) op_contract.ArgContract(dispatch.Route) {
    return .{
        .role = .buffer_ro,
        .required = true,
        .rank = op_contract.Rank.exact(rank),
        .dtypes = op_contract.DTypeSet.only(dt),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    };
}

fn roAtLeast(rank: u8, dt: op_contract.DType) op_contract.ArgContract(dispatch.Route) {
    return .{
        .role = .buffer_ro,
        .required = true,
        .rank = op_contract.Rank.exact(rank),
        .dtypes = op_contract.DTypeSet.only(dt),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .at_least,
        .in_place_with = null,
    };
}

fn woContig(rank: u8, dt: op_contract.DType) op_contract.ArgContract(dispatch.Route) {
    return .{
        .role = .buffer_wo,
        .required = true,
        .rank = op_contract.Rank.exact(rank),
        .dtypes = op_contract.DTypeSet.only(dt),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    };
}

// ── 1. encodeMoeAddSharedGate (`L366`) ──────────────────────────────────────

pub const MoeAddSharedGateSpec = struct {
    routed: qs.Tensor, // [M, K] f32
    shared: qs.Tensor, // [M, K] bf16
    gate: qs.Tensor, // [M] bf16
    out: qs.Tensor, // [M, K] bf16
};

pub const AddSharedArg = enum(u8) { routed, shared, gate, out };
pub const AddSharedDims = struct { m_rows: u32, k_dim: u32 };

fn validateAddSharedDims(
    facts: *const op_contract.Facts(AddSharedArg),
    _: void,
) op_contract.Error!op_contract.Need(AddSharedArg, AddSharedDims) {
    const rf = facts.get(.routed) orelse return error.InvalidShape;
    const sf = facts.get(.shared) orelse return error.InvalidShape;
    const gf = facts.get(.gate) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;
    const m = try op_contract.checkedPosDimU32(rf.shape[0]);
    const k = try op_contract.checkedPosDimU32(rf.shape[1]);
    if (k != graphs.SUPPORTED_K_OUT) return error.InvalidShape;
    if (sf.shape[0] != m or sf.shape[1] != k or of.shape[0] != m or of.shape[1] != k) return error.InvalidShape;
    if (gf.shape[0] != m) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(rf, 16) or !op_contract.isByteOffsetAligned(sf, 16) or
        !op_contract.isByteOffsetAligned(gf, 2) or !op_contract.isByteOffsetAligned(of, 16)) return error.InvalidShape;
    return .{
        .dims = .{ .m_rows = m, .k_dim = k },
        .elems = .init(.{
            .routed = @as(u64, m) * k,
            .shared = @as(u64, m) * k,
            .gate = m,
            .out = @as(u64, m) * k,
        }),
    };
}

pub const ADD_SHARED_CONTRACT: op_contract.OpContract(AddSharedArg, dispatch.Route, void, AddSharedDims) = .{
    .args = .init(.{
        .routed = roContig(2, .float32),
        .shared = roContig(2, .bfloat16),
        .gate = roContig(1, .bfloat16),
        .out = woContig(2, .bfloat16),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_moe_add_shared_gate_bf16_metal_fn} }),
    .dims = validateAddSharedDims,
};

pub fn encodeMoeAddSharedGate(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: MoeAddSharedGateSpec,
) dispatch.DispatchError!dispatch.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(AddSharedArg) = .init(.{
        .routed = spec.routed.facts(),
        .shared = spec.shared.facts(),
        .gate = spec.gate.facts(),
        .out = spec.out.facts(),
    });
    const v = try op_contract.validate(&ADD_SHARED_CONTRACT, .metal, &facts, {});
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.nax_int8_moe_add_shared_gate_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_moe_add_shared_gate_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_moe_add_shared_gate_bf16_metal_math_mode,
    };
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const n_vec: u32 = v.dims.k_dim / 8;
    const tg_x: u32 = @min(@as(u32, 256), n_vec);
    if (pso.simd_width != dispatch.SIMD_WIDTH or pso.max_tg_threads < tg_x) return error.OccupancyFloorFailed;

    const root = lg.graph_nax_int8_moe_add_shared_gate_bf16.single;
    const p: lg.MoeAddSharedGateParams = .{ .m_rows = v.dims.m_rows };
    const grid = [3]u32{ (n_vec + tg_x - 1) / tg_x, v.dims.m_rows, 1 };
    const tg = [3]u32{ tg_x, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.routed, comptime bufSlot(root, "routed"));
    try enc.setTensorReadOnly(spec.shared, comptime bufSlot(root, "shared"));
    try enc.setTensorReadOnly(spec.gate, comptime bufSlot(root, "gate"));
    try enc.setTensor(spec.out, comptime bufSlot(root, "out"));
    try enc.setValue(lg.MoeAddSharedGateParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = "nax_int8_moe_add_shared_gate_bf16",
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = 0 },
    };
}

// ── 2. encodeMoeGatherX (`L368`) ────────────────────────────────────────────

pub const MoeGatherXSpec = struct {
    xq: qs.Tensor, // [M, K] i8
    xs: qs.Tensor, // [KG, M] f32
    rmap: qs.Tensor, // [P] u32
    xq_s: qs.Tensor, // [P, K] i8
    xs_s: qs.Tensor, // [KG, P] f32
};

pub const GatherXArg = enum(u8) { xq, xs, rmap, xq_s, xs_s };
pub const GatherXDims = struct { total_pairs: u32, k_dim: u32, kg: u32, m_rows: u32 };

fn validateGatherXDims(
    facts: *const op_contract.Facts(GatherXArg),
    _: void,
) op_contract.Error!op_contract.Need(GatherXArg, GatherXDims) {
    const xqf = facts.get(.xq) orelse return error.InvalidShape;
    const xsf = facts.get(.xs) orelse return error.InvalidShape;
    const rf = facts.get(.rmap) orelse return error.InvalidShape;
    const xqsf = facts.get(.xq_s) orelse return error.InvalidShape;
    const xssf = facts.get(.xs_s) orelse return error.InvalidShape;
    const m = try op_contract.checkedPosDimU32(xqf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xqf.shape[1]);
    const kg = try op_contract.checkedPosDimU32(xsf.shape[0]);
    const p = try op_contract.checkedPosDimU32(rf.shape[0]);
    if (k != graphs.SUPPORTED_K_OUT or kg != graphs.SUPPORTED_K_OUT / 256 or xsf.shape[1] != m) return error.InvalidShape;
    if (xqsf.shape[0] != p or xqsf.shape[1] != k or xssf.shape[0] != kg or xssf.shape[1] != p) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(xqf, 16) or !op_contract.isByteOffsetAligned(xsf, 4) or
        !op_contract.isByteOffsetAligned(rf, 4) or !op_contract.isByteOffsetAligned(xqsf, 16) or
        !op_contract.isByteOffsetAligned(xssf, 4)) return error.InvalidShape;
    return .{
        .dims = .{ .total_pairs = p, .k_dim = k, .kg = kg, .m_rows = m },
        .elems = .init(.{
            .xq = @as(u64, m) * k,
            .xs = @as(u64, kg) * m,
            .rmap = p,
            .xq_s = @as(u64, p) * k,
            .xs_s = @as(u64, kg) * p,
        }),
    };
}

pub const GATHER_X_CONTRACT: op_contract.OpContract(GatherXArg, dispatch.Route, void, GatherXDims) = .{
    .args = .init(.{
        .xq = roContig(2, .int8),
        .xs = roContig(2, .float32),
        .rmap = roContig(1, .uint32),
        .xq_s = woContig(2, .int8),
        .xs_s = woContig(2, .float32),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_moe_gather_x_i8_metal_fn} }),
    .dims = validateGatherXDims,
};

pub fn encodeMoeGatherX(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: MoeGatherXSpec,
) dispatch.DispatchError!dispatch.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(GatherXArg) = .init(.{
        .xq = spec.xq.facts(),
        .xs = spec.xs.facts(),
        .rmap = spec.rmap.facts(),
        .xq_s = spec.xq_s.facts(),
        .xs_s = spec.xs_s.facts(),
    });
    const v = try op_contract.validate(&GATHER_X_CONTRACT, .metal, &facts, {});
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.nax_int8_moe_gather_x_i8_metal_fn,
        .msl_source = fusion_gen.nax_int8_moe_gather_x_i8_metal_msl,
        .math_mode = fusion_gen.nax_int8_moe_gather_x_i8_metal_math_mode,
    };
    const pso = try cache.getOrCompileBundle(dev, bundle);
    if (pso.simd_width != dispatch.SIMD_WIDTH or pso.max_tg_threads < 256) return error.OccupancyFloorFailed;

    const root = lg.graph_nax_int8_moe_gather_x_i8.single;
    const p: lg.MoeGatherXParams = .{
        .total_pairs = v.dims.total_pairs,
        .m_rows = v.dims.m_rows,
    };
    const grid = [3]u32{ (v.dims.total_pairs + 7) / 8, 1, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.xq, comptime bufSlot(root, "xq"));
    try enc.setTensorReadOnly(spec.xs, comptime bufSlot(root, "xs"));
    try enc.setTensorReadOnly(spec.rmap, comptime bufSlot(root, "rmap"));
    try enc.setTensor(spec.xq_s, comptime bufSlot(root, "xq_s"));
    try enc.setTensor(spec.xs_s, comptime bufSlot(root, "xs_s"));
    try enc.setValue(lg.MoeGatherXParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = "nax_int8_moe_gather_x_i8",
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = 32 },
    };
}

// ── 3. encodeMoeSwigluQuant (`L370`) ────────────────────────────────────────

pub const MoeSwigluQuantSpec = struct {
    y1: qs.Tensor, // [R, 2 * INTER] bf16
    act_q: qs.Tensor, // [R, INTER] i8
    act_s: qs.Tensor, // [INTER / 256, R] f32
    invb_bits: u32 = 0x3D800000,
};

pub const SwigluQuantArg = enum(u8) { y1, act_q, act_s };
pub const SwigluQuantDims = struct { total_rows: u32, inter: u32 };

fn validateSwigluQuantDims(
    facts: *const op_contract.Facts(SwigluQuantArg),
    _: void,
) op_contract.Error!op_contract.Need(SwigluQuantArg, SwigluQuantDims) {
    const yf = facts.get(.y1) orelse return error.InvalidShape;
    const aqf = facts.get(.act_q) orelse return error.InvalidShape;
    const asf = facts.get(.act_s) orelse return error.InvalidShape;
    const rows = try op_contract.checkedPosDimU32(yf.shape[0]);
    const inter = try op_contract.checkedPosDimU32(aqf.shape[1]);
    if (inter != graphs.SUPPORTED_INTER) return error.InvalidShape;
    if (yf.shape[1] != @as(i32, @intCast(2 * inter)) or aqf.shape[0] != rows) return error.InvalidShape;
    if (asf.shape[0] != @as(i32, @intCast(inter / 256)) or asf.shape[1] != rows) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(yf, 16) or !op_contract.isByteOffsetAligned(aqf, 8) or
        !op_contract.isByteOffsetAligned(asf, 4)) return error.InvalidShape;
    return .{
        .dims = .{ .total_rows = rows, .inter = inter },
        .elems = .init(.{
            .y1 = @as(u64, rows) * 2 * inter,
            .act_q = @as(u64, rows) * inter,
            .act_s = @as(u64, inter / 256) * rows,
        }),
    };
}

pub const SWIGLU_QUANT_CONTRACT: op_contract.OpContract(SwigluQuantArg, dispatch.Route, void, SwigluQuantDims) = .{
    .args = .init(.{
        .y1 = roContig(2, .bfloat16),
        .act_q = woContig(2, .int8),
        .act_s = woContig(2, .float32),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_moe_swiglu_quant_bf16_metal_fn} }),
    .dims = validateSwigluQuantDims,
};

pub fn encodeMoeSwigluQuant(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: MoeSwigluQuantSpec,
) dispatch.DispatchError!dispatch.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (spec.invb_bits != 0x3D800000) return error.InvalidShape;
    const facts: op_contract.Facts(SwigluQuantArg) = .init(.{
        .y1 = spec.y1.facts(),
        .act_q = spec.act_q.facts(),
        .act_s = spec.act_s.facts(),
    });
    const v = try op_contract.validate(&SWIGLU_QUANT_CONTRACT, .metal, &facts, {});
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.nax_int8_moe_swiglu_quant_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_moe_swiglu_quant_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_moe_swiglu_quant_bf16_metal_math_mode,
    };
    const pso = try cache.getOrCompileBundle(dev, bundle);
    if (pso.simd_width != dispatch.SIMD_WIDTH or pso.max_tg_threads < 256) return error.OccupancyFloorFailed;

    const root = lg.graph_nax_int8_moe_swiglu_quant_bf16.single;
    const p: lg.MoeSwigluQuantParams = .{
        .total_rows = v.dims.total_rows,
    };
    const grid = [3]u32{ v.dims.total_rows, 1, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.y1, comptime bufSlot(root, "y1"));
    try enc.setTensor(spec.act_q, comptime bufSlot(root, "act_q"));
    try enc.setTensor(spec.act_s, comptime bufSlot(root, "act_s"));
    try enc.setValue(lg.MoeSwigluQuantParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = "nax_int8_moe_swiglu_quant_bf16",
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = 0 },
    };
}

// ── 4. encodeMoeCoopStage1PreB256 (`L367`) ──────────────────────────────────

pub const MoeCoopStage1PreB256Spec = struct {
    xq: qs.Tensor, // [P, 2048] i8
    w_gu: qs.Tensor, // [E, 1024, 2048] i8
    xs: qs.Tensor, // [8, P] f32
    ws_gu: qs.Tensor, // [E, 1024, 8] f32
    tiles: qs.Tensor, // [>=max_tiles, 4] u32
    tcount: qs.Tensor, // [1] u32
    act_q: qs.Tensor, // [P, 512] i8
    act_s: qs.Tensor, // [2, P] f32
    max_tiles: u32,
};

pub const CoopS1PreArg = enum(u8) { xq, w_gu, xs, ws_gu, tiles, tcount, act_q, act_s };
pub const CoopS1PreDims = struct { total_rows: u32, xs_rows: u32 };

fn validateCoopS1PreDims(
    facts: *const op_contract.Facts(CoopS1PreArg),
    max_tiles: u32,
) op_contract.Error!op_contract.Need(CoopS1PreArg, CoopS1PreDims) {
    if (max_tiles == 0) return error.InvalidShape;
    const xqf = facts.get(.xq) orelse return error.InvalidShape;
    const wf = facts.get(.w_gu) orelse return error.InvalidShape;
    const xsf = facts.get(.xs) orelse return error.InvalidShape;
    const wsf = facts.get(.ws_gu) orelse return error.InvalidShape;
    const tf = facts.get(.tiles) orelse return error.InvalidShape;
    const tcf = facts.get(.tcount) orelse return error.InvalidShape;
    const aqf = facts.get(.act_q) orelse return error.InvalidShape;
    const asf = facts.get(.act_s) orelse return error.InvalidShape;

    const k_dim = graphs.SUPPORTED_K_OUT;
    const inter = graphs.SUPPORTED_INTER;
    const rows = try op_contract.checkedPosDimU32(xqf.shape[0]);
    const n_exp = try op_contract.checkedPosDimU32(wf.shape[0]);
    if (xqf.shape[1] != k_dim or xsf.shape[0] != k_dim / 256 or xsf.shape[1] != rows) return error.InvalidShape;
    if (wf.shape[1] != 2 * inter or wf.shape[2] != k_dim) return error.InvalidShape;
    if (wsf.shape[0] != n_exp or wsf.shape[1] != 2 * inter or wsf.shape[2] != k_dim / 256) return error.InvalidShape;
    if (tf.shape[0] < max_tiles or tf.shape[1] != 4 or tcf.shape[0] < 1) return error.InvalidShape;
    if (aqf.shape[0] != rows or aqf.shape[1] != inter) return error.InvalidShape;
    if (asf.shape[0] != inter / 256 or asf.shape[1] != rows) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(xqf, 16) or !op_contract.isByteOffsetAligned(wf, 16) or
        !op_contract.isByteOffsetAligned(xsf, 4) or !op_contract.isByteOffsetAligned(wsf, 16) or
        !op_contract.isByteOffsetAligned(tf, 16) or !op_contract.isByteOffsetAligned(tcf, 4) or
        !op_contract.isByteOffsetAligned(aqf, 8) or !op_contract.isByteOffsetAligned(asf, 4)) return error.InvalidShape;
    return .{
        .dims = .{ .total_rows = rows, .xs_rows = rows },
        .elems = .init(.{
            .xq = @as(u64, rows) * k_dim,
            .w_gu = @as(u64, n_exp) * (2 * inter) * k_dim,
            .xs = @as(u64, k_dim / 256) * rows,
            .ws_gu = @as(u64, n_exp) * (2 * inter) * (k_dim / 256),
            .tiles = @as(u64, max_tiles) * 4,
            .tcount = 1,
            .act_q = @as(u64, rows) * inter,
            .act_s = @as(u64, inter / 256) * rows,
        }),
    };
}

pub const COOP_S1_PRE_CONTRACT: op_contract.OpContract(CoopS1PreArg, dispatch.Route, u32, CoopS1PreDims) = .{
    .args = .init(.{
        .xq = roContig(2, .int8),
        .w_gu = roContig(3, .int8),
        .xs = roContig(2, .float32),
        .ws_gu = roContig(3, .float32),
        .tiles = roAtLeast(2, .uint32),
        .tcount = roAtLeast(1, .uint32),
        .act_q = woContig(2, .int8),
        .act_s = woContig(2, .float32),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_moe_coop_stage1_pre_b256_metal_fn} }),
    .dims = validateCoopS1PreDims,
};

pub fn encodeMoeCoopStage1PreB256(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: MoeCoopStage1PreB256Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) return error.UnsupportedOperation;
    const facts: op_contract.Facts(CoopS1PreArg) = .init(.{
        .xq = spec.xq.facts(),
        .w_gu = spec.w_gu.facts(),
        .xs = spec.xs.facts(),
        .ws_gu = spec.ws_gu.facts(),
        .tiles = spec.tiles.facts(),
        .tcount = spec.tcount.facts(),
        .act_q = spec.act_q.facts(),
        .act_s = spec.act_s.facts(),
    });
    const v = try op_contract.validate(&COOP_S1_PRE_CONTRACT, .metal, &facts, spec.max_tiles);
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.nax_int8_moe_coop_stage1_pre_b256_metal_fn,
        .msl_source = fusion_gen.nax_int8_moe_coop_stage1_pre_b256_metal_msl,
        .math_mode = fusion_gen.nax_int8_moe_coop_stage1_pre_b256_metal_math_mode,
    };
    const pso = try cache.getOrCompileBundle(dev, bundle);
    if (pso.simd_width != dispatch.SIMD_WIDTH or pso.max_tg_threads < 256) return error.OccupancyFloorFailed;

    const root = lg.graph_nax_int8_moe_coop_stage1_pre_b256.single;
    const p: lg.MoeCoopStage1PreB256Params = .{ .total_rows = v.dims.total_rows, .xs_rows = v.dims.xs_rows };
    const grid = [3]u32{ graphs.SUPPORTED_INTER / 256, spec.max_tiles * 2, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.xq, comptime bufSlot(root, "xq"));
    try enc.setTensorReadOnly(spec.w_gu, comptime bufSlot(root, "w_gu"));
    try enc.setTensorReadOnly(spec.xs, comptime bufSlot(root, "xs"));
    try enc.setTensorReadOnly(spec.ws_gu, comptime bufSlot(root, "ws_gu"));
    try enc.setTensorReadOnly(spec.tiles, comptime bufSlot(root, "tiles"));
    try enc.setTensorReadOnly(spec.tcount, comptime bufSlot(root, "tcount"));
    try enc.setTensor(spec.act_q, comptime bufSlot(root, "act_q"));
    try enc.setTensor(spec.act_s, comptime bufSlot(root, "act_s"));
    try enc.setValue(lg.MoeCoopStage1PreB256Params, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = "nax_int8_moe_coop_stage1_pre_b256",
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = 25600 },
    };
}

// ── 5. encodeHint4lMoeRegdirectS1 (`L277`) ──────────────────────────────────

pub const Hint4lMoeRegdirectS1Spec = struct {
    xq: qs.Tensor, // [M, 2048] i8
    w_q: qs.Tensor, // [E, 1024, 1024] u8
    w_m: qs.Tensor, // [E, 1024, 8] u64
    xs: qs.Tensor, // [8, M] f32
    ws: qs.Tensor, // [E, 1024, 8] f32
    tiles: qs.Tensor, // [>=max_tiles, 4] u32
    tile_meta: qs.Tensor, // [>=4] u32
    rmap: qs.Tensor, // [P] u32
    act_sw: qs.Tensor, // [P, 512] bf16
    max_tiles: u32,
};

pub const RegdirS1Arg = enum(u8) { xq, w_q, w_m, xs, ws, tiles, tile_meta, rmap, act_sw };
pub const RegdirS1Dims = struct { xs_rows: u32 };

fn validateRegdirS1Dims(
    facts: *const op_contract.Facts(RegdirS1Arg),
    max_tiles: u32,
) op_contract.Error!op_contract.Need(RegdirS1Arg, RegdirS1Dims) {
    if (max_tiles == 0) return error.InvalidShape;
    const xqf = facts.get(.xq) orelse return error.InvalidShape;
    const wqf = facts.get(.w_q) orelse return error.InvalidShape;
    const wmf = facts.get(.w_m) orelse return error.InvalidShape;
    const xsf = facts.get(.xs) orelse return error.InvalidShape;
    const wsf = facts.get(.ws) orelse return error.InvalidShape;
    const tf = facts.get(.tiles) orelse return error.InvalidShape;
    const tmf = facts.get(.tile_meta) orelse return error.InvalidShape;
    const rf = facts.get(.rmap) orelse return error.InvalidShape;
    const af = facts.get(.act_sw) orelse return error.InvalidShape;

    const k_dim = graphs.SUPPORTED_K_OUT;
    const inter = graphs.SUPPORTED_INTER;
    const kg = k_dim / 256;
    const m = try op_contract.checkedPosDimU32(xqf.shape[0]);
    const n_exp = try op_contract.checkedPosDimU32(wqf.shape[0]);
    const pairs = try op_contract.checkedPosDimU32(rf.shape[0]);
    if (xqf.shape[1] != k_dim or xsf.shape[0] != kg or xsf.shape[1] != m) return error.InvalidShape;
    if (wqf.shape[1] != 2 * inter or wqf.shape[2] != k_dim / 2) return error.InvalidShape;
    if (wmf.shape[0] != n_exp or wmf.shape[1] != 2 * inter or wmf.shape[2] != kg) return error.InvalidShape;
    if (wsf.shape[0] != n_exp or wsf.shape[1] != 2 * inter or wsf.shape[2] != kg) return error.InvalidShape;
    if (tf.shape[0] < max_tiles or tf.shape[1] != 4 or tmf.shape[0] < 2) return error.InvalidShape;
    if (af.shape[0] != pairs or af.shape[1] != inter) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(xqf, 4) or !op_contract.isByteOffsetAligned(wqf, 16) or
        !op_contract.isByteOffsetAligned(wmf, 8) or !op_contract.isByteOffsetAligned(xsf, 4) or
        !op_contract.isByteOffsetAligned(wsf, 4) or !op_contract.isByteOffsetAligned(tf, 16) or
        !op_contract.isByteOffsetAligned(tmf, 4) or !op_contract.isByteOffsetAligned(rf, 4) or
        !op_contract.isByteOffsetAligned(af, 8)) return error.InvalidShape;
    return .{
        .dims = .{ .xs_rows = m },
        .elems = .init(.{
            .xq = @as(u64, m) * k_dim,
            .w_q = @as(u64, n_exp) * (2 * inter) * (k_dim / 2),
            .w_m = @as(u64, n_exp) * (2 * inter) * kg,
            .xs = @as(u64, kg) * m,
            .ws = @as(u64, n_exp) * (2 * inter) * kg,
            .tiles = @as(u64, max_tiles) * 4,
            .tile_meta = 2,
            .rmap = pairs,
            .act_sw = @as(u64, pairs) * inter,
        }),
    };
}

pub const REGDIR_S1_CONTRACT: op_contract.OpContract(RegdirS1Arg, dispatch.Route, u32, RegdirS1Dims) = .{
    .args = .init(.{
        .xq = roContig(2, .int8),
        .w_q = roContig(3, .uint8),
        .w_m = roContig(3, .uint64),
        .xs = roContig(2, .float32),
        .ws = roContig(3, .float32),
        .tiles = roAtLeast(2, .uint32),
        .tile_meta = roAtLeast(1, .uint32),
        .rmap = roContig(1, .uint32),
        .act_sw = woContig(2, .bfloat16),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_hint4l_moe_regdirect_s1_swiglu_bf16_metal_fn} }),
    .dims = validateRegdirS1Dims,
};

pub fn encodeHint4lMoeRegdirectS1(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Hint4lMoeRegdirectS1Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) return error.UnsupportedOperation;
    const facts: op_contract.Facts(RegdirS1Arg) = .init(.{
        .xq = spec.xq.facts(),
        .w_q = spec.w_q.facts(),
        .w_m = spec.w_m.facts(),
        .xs = spec.xs.facts(),
        .ws = spec.ws.facts(),
        .tiles = spec.tiles.facts(),
        .tile_meta = spec.tile_meta.facts(),
        .rmap = spec.rmap.facts(),
        .act_sw = spec.act_sw.facts(),
    });
    const v = try op_contract.validate(&REGDIR_S1_CONTRACT, .metal, &facts, spec.max_tiles);
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.nax_int8_hint4l_moe_regdirect_s1_swiglu_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_hint4l_moe_regdirect_s1_swiglu_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_hint4l_moe_regdirect_s1_swiglu_bf16_metal_math_mode,
    };
    const pso = try cache.getOrCompileBundle(dev, bundle);
    if (pso.simd_width != dispatch.SIMD_WIDTH or pso.max_tg_threads < 128) return error.OccupancyFloorFailed;

    const root = lg.graph_nax_int8_hint4l_moe_regdirect_s1_swiglu_bf16.single;
    const p: lg.Hint4lMoeRegdirectS1Params = .{ .xs_rows = v.dims.xs_rows };
    const grid = [3]u32{ spec.max_tiles, graphs.SUPPORTED_INTER / 32, 1 };
    const tg = [3]u32{ 128, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.xq, comptime bufSlot(root, "xq"));
    try enc.setTensorReadOnly(spec.w_q, comptime bufSlot(root, "w_q"));
    try enc.setTensorReadOnly(spec.w_m, comptime bufSlot(root, "w_m"));
    try enc.setTensorReadOnly(spec.xs, comptime bufSlot(root, "xs"));
    try enc.setTensorReadOnly(spec.ws, comptime bufSlot(root, "ws"));
    try enc.setTensorReadOnly(spec.tiles, comptime bufSlot(root, "tiles"));
    try enc.setTensorReadOnly(spec.tile_meta, comptime bufSlot(root, "tile_meta"));
    try enc.setTensorReadOnly(spec.rmap, comptime bufSlot(root, "rmap"));
    try enc.setTensor(spec.act_sw, comptime bufSlot(root, "act_sw"));
    try enc.setValue(lg.Hint4lMoeRegdirectS1Params, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = "nax_int8_hint4l_moe_regdirect_s1_swiglu_bf16",
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = 0 },
    };
}

// ── 6. encodeHint4lMoeRegdirectS2 (`L278`) ──────────────────────────────────

pub const Hint4lMoeRegdirectS2Spec = struct {
    act_q: qs.Tensor, // [P, 512] i8
    w_dn_q: qs.Tensor, // [E, 2048, 256] u8
    w_dn_m: qs.Tensor, // [E, 2048, 2] u64
    act_s: qs.Tensor, // [2, P] f32
    ws_dn: qs.Tensor, // [E, 2048, 2] f32
    tiles: qs.Tensor, // [>=max_tiles, 4] u32
    tile_meta: qs.Tensor, // [>=4] u32
    sorted_pair: qs.Tensor, // [P] u32
    scores: qs.Tensor, // [P] bf16
    y2_sorted: qs.Tensor, // [P, 2048] bf16
    max_tiles: u32,
};

pub const RegdirS2Arg = enum(u8) { act_q, w_dn_q, w_dn_m, act_s, ws_dn, tiles, tile_meta, sorted_pair, scores, y2_sorted };
pub const RegdirS2Dims = struct { as_stride: u32 };

fn validateRegdirS2Dims(
    facts: *const op_contract.Facts(RegdirS2Arg),
    max_tiles: u32,
) op_contract.Error!op_contract.Need(RegdirS2Arg, RegdirS2Dims) {
    if (max_tiles == 0) return error.InvalidShape;
    const aqf = facts.get(.act_q) orelse return error.InvalidShape;
    const wqf = facts.get(.w_dn_q) orelse return error.InvalidShape;
    const wmf = facts.get(.w_dn_m) orelse return error.InvalidShape;
    const asf = facts.get(.act_s) orelse return error.InvalidShape;
    const wsf = facts.get(.ws_dn) orelse return error.InvalidShape;
    const tf = facts.get(.tiles) orelse return error.InvalidShape;
    const tmf = facts.get(.tile_meta) orelse return error.InvalidShape;
    const spf = facts.get(.sorted_pair) orelse return error.InvalidShape;
    const scf = facts.get(.scores) orelse return error.InvalidShape;
    const yf = facts.get(.y2_sorted) orelse return error.InvalidShape;

    const k_in = graphs.SUPPORTED_INTER;
    const n_out = graphs.SUPPORTED_K_OUT;
    const kg = k_in / 256;
    const pairs = try op_contract.checkedPosDimU32(aqf.shape[0]);
    if (@as(u64, pairs) * k_in > std.math.maxInt(u32)) return error.InvalidShape;
    const n_exp = try op_contract.checkedPosDimU32(wqf.shape[0]);
    if (aqf.shape[1] != k_in or asf.shape[0] != kg or asf.shape[1] != pairs) return error.InvalidShape;
    if (wqf.shape[1] != n_out or wqf.shape[2] != k_in / 2) return error.InvalidShape;
    if (wmf.shape[0] != n_exp or wmf.shape[1] != n_out or wmf.shape[2] != kg) return error.InvalidShape;
    if (wsf.shape[0] != n_exp or wsf.shape[1] != n_out or wsf.shape[2] != kg) return error.InvalidShape;
    if (tf.shape[0] < max_tiles or tf.shape[1] != 4 or tmf.shape[0] < 2) return error.InvalidShape;
    if (spf.shape[0] != pairs or scf.shape[0] != pairs) return error.InvalidShape;
    if (yf.shape[0] != pairs or yf.shape[1] != n_out) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(aqf, 4) or !op_contract.isByteOffsetAligned(wqf, 16) or
        !op_contract.isByteOffsetAligned(wmf, 8) or !op_contract.isByteOffsetAligned(asf, 4) or
        !op_contract.isByteOffsetAligned(wsf, 4) or !op_contract.isByteOffsetAligned(tf, 16) or
        !op_contract.isByteOffsetAligned(tmf, 4) or !op_contract.isByteOffsetAligned(spf, 4) or
        !op_contract.isByteOffsetAligned(scf, 2) or !op_contract.isByteOffsetAligned(yf, 8)) return error.InvalidShape;
    return .{
        .dims = .{ .as_stride = pairs },
        .elems = .init(.{
            .act_q = @as(u64, pairs) * k_in,
            .w_dn_q = @as(u64, n_exp) * n_out * (k_in / 2),
            .w_dn_m = @as(u64, n_exp) * n_out * kg,
            .act_s = @as(u64, kg) * pairs,
            .ws_dn = @as(u64, n_exp) * n_out * kg,
            .tiles = @as(u64, max_tiles) * 4,
            .tile_meta = 2,
            .sorted_pair = pairs,
            .scores = pairs,
            .y2_sorted = @as(u64, pairs) * n_out,
        }),
    };
}

pub const REGDIR_S2_CONTRACT: op_contract.OpContract(RegdirS2Arg, dispatch.Route, u32, RegdirS2Dims) = .{
    .args = .init(.{
        .act_q = roContig(2, .int8),
        .w_dn_q = roContig(3, .uint8),
        .w_dn_m = roContig(3, .uint64),
        .act_s = roContig(2, .float32),
        .ws_dn = roContig(3, .float32),
        .tiles = roAtLeast(2, .uint32),
        .tile_meta = roAtLeast(1, .uint32),
        .sorted_pair = roContig(1, .uint32),
        .scores = roContig(1, .bfloat16),
        .y2_sorted = woContig(2, .bfloat16),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_hint4l_moe_regdirect_s2_sorted_bf16_metal_fn} }),
    .dims = validateRegdirS2Dims,
};

pub fn encodeHint4lMoeRegdirectS2(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Hint4lMoeRegdirectS2Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) return error.UnsupportedOperation;
    const facts: op_contract.Facts(RegdirS2Arg) = .init(.{
        .act_q = spec.act_q.facts(),
        .w_dn_q = spec.w_dn_q.facts(),
        .w_dn_m = spec.w_dn_m.facts(),
        .act_s = spec.act_s.facts(),
        .ws_dn = spec.ws_dn.facts(),
        .tiles = spec.tiles.facts(),
        .tile_meta = spec.tile_meta.facts(),
        .sorted_pair = spec.sorted_pair.facts(),
        .scores = spec.scores.facts(),
        .y2_sorted = spec.y2_sorted.facts(),
    });
    const v = try op_contract.validate(&REGDIR_S2_CONTRACT, .metal, &facts, spec.max_tiles);
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.nax_int8_hint4l_moe_regdirect_s2_sorted_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_hint4l_moe_regdirect_s2_sorted_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_hint4l_moe_regdirect_s2_sorted_bf16_metal_math_mode,
    };
    const pso = try cache.getOrCompileBundle(dev, bundle);
    if (pso.simd_width != dispatch.SIMD_WIDTH or pso.max_tg_threads < 128) return error.OccupancyFloorFailed;

    const root = lg.graph_nax_int8_hint4l_moe_regdirect_s2_sorted_bf16.single;
    const p: lg.Hint4lMoeRegdirectS2Params = .{ .as_stride = v.dims.as_stride };
    const grid = [3]u32{ spec.max_tiles, graphs.SUPPORTED_K_OUT / 64, 1 };
    const tg = [3]u32{ 128, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.act_q, comptime bufSlot(root, "act_q"));
    try enc.setTensorReadOnly(spec.w_dn_q, comptime bufSlot(root, "w_dn_q"));
    try enc.setTensorReadOnly(spec.w_dn_m, comptime bufSlot(root, "w_dn_m"));
    try enc.setTensorReadOnly(spec.act_s, comptime bufSlot(root, "act_s"));
    try enc.setTensorReadOnly(spec.ws_dn, comptime bufSlot(root, "ws_dn"));
    try enc.setTensorReadOnly(spec.tiles, comptime bufSlot(root, "tiles"));
    try enc.setTensorReadOnly(spec.tile_meta, comptime bufSlot(root, "tile_meta"));
    try enc.setTensorReadOnly(spec.sorted_pair, comptime bufSlot(root, "sorted_pair"));
    try enc.setTensorReadOnly(spec.scores, comptime bufSlot(root, "scores"));
    try enc.setTensor(spec.y2_sorted, comptime bufSlot(root, "y2_sorted"));
    try enc.setValue(lg.Hint4lMoeRegdirectS2Params, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = "nax_int8_hint4l_moe_regdirect_s2_sorted_bf16",
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = 0 },
    };
}

// ── 7. encodeHint4v2MoeRegdirectS1 & S2 (`hint4v2-g16-m8` decoder slots) ────

pub const REGDIR_HINT4V2_S1_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint4v2_s16d16_moe_regdirect_s1_swiglu_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint4v2_s16d16_moe_regdirect_s1_swiglu_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint4v2_s16d16_moe_regdirect_s1_swiglu_bf16_metal_math_mode,
};

pub const REGDIR_HINT4V2_S2_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint4v2_s16d16_moe_regdirect_s2_sorted_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint4v2_s16d16_moe_regdirect_s2_sorted_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint4v2_s16d16_moe_regdirect_s2_sorted_bf16_metal_math_mode,
};

/// Both served HINT4v2 RegDirect PSO bundles (`S1`, `S2`) for load-time prewarm (`rt_jit == 0`).
pub fn regdirectHint4v2Bundles() [2]qs.KernelBundle {
    return .{ REGDIR_HINT4V2_S1_BUNDLE, REGDIR_HINT4V2_S2_BUNDLE };
}

pub fn prewarmRegdirectHint4v2(dev: qs.Device, cache: *qs.PipelineCache) dispatch.DispatchError!void {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) return error.UnsupportedOperation;
    for (regdirectHint4v2Bundles()) |b| {
        const pso = try cache.getOrCompileBundle(dev, b);
        if (pso.simd_width != dispatch.SIMD_WIDTH or pso.max_tg_threads < 128) return error.OccupancyFloorFailed;
    }
}

pub const Hint4v2MoeRegdirectS1Spec = struct {
    xq: qs.Tensor, // [M, 2048] i8
    w_q: qs.Tensor, // [E, 1024, 1024] u8
    w_m: qs.Tensor, // [E, 1024, 128] u8 (16B-aligned G16M8 selectors)
    xs: qs.Tensor, // [8, M] f32
    ws: qs.Tensor, // [E, 1024, 8] f32
    tiles: qs.Tensor, // [>=max_tiles, 4] u32
    tile_meta: qs.Tensor, // [>=4] u32
    rmap: qs.Tensor, // [P] u32
    act_sw: qs.Tensor, // [P, 512] bf16
    max_tiles: u32,
};

fn validateRegdirHint4v2S1Dims(
    facts: *const op_contract.Facts(RegdirS1Arg),
    max_tiles: u32,
) op_contract.Error!op_contract.Need(RegdirS1Arg, RegdirS1Dims) {
    if (max_tiles == 0) return error.InvalidShape;
    const xqf = facts.get(.xq) orelse return error.InvalidShape;
    const wqf = facts.get(.w_q) orelse return error.InvalidShape;
    const wmf = facts.get(.w_m) orelse return error.InvalidShape;
    const xsf = facts.get(.xs) orelse return error.InvalidShape;
    const wsf = facts.get(.ws) orelse return error.InvalidShape;
    const tf = facts.get(.tiles) orelse return error.InvalidShape;
    const tmf = facts.get(.tile_meta) orelse return error.InvalidShape;
    const rf = facts.get(.rmap) orelse return error.InvalidShape;
    const af = facts.get(.act_sw) orelse return error.InvalidShape;

    const k_dim = graphs.SUPPORTED_K_OUT;
    const inter = graphs.SUPPORTED_INTER;
    const kg = k_dim / 256;
    const k_m8 = k_dim / 16;
    const m = try op_contract.checkedPosDimU32(xqf.shape[0]);
    const n_exp = try op_contract.checkedPosDimU32(wqf.shape[0]);
    const pairs = try op_contract.checkedPosDimU32(rf.shape[0]);
    if (xqf.shape[1] != k_dim or xsf.shape[0] != kg or xsf.shape[1] != m) return error.InvalidShape;
    if (wqf.shape[1] != 2 * inter or wqf.shape[2] != k_dim / 2) return error.InvalidShape;
    if (wmf.shape[0] != n_exp or wmf.shape[1] != 2 * inter or wmf.shape[2] != k_m8) return error.InvalidShape;
    if (wsf.shape[0] != n_exp or wsf.shape[1] != 2 * inter or wsf.shape[2] != kg) return error.InvalidShape;
    if (tf.shape[0] < max_tiles or tf.shape[1] != 4 or tmf.shape[0] < 2) return error.InvalidShape;
    if (af.shape[0] != pairs or af.shape[1] != inter) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(xqf, 4) or !op_contract.isByteOffsetAligned(wqf, 16) or
        !op_contract.isByteOffsetAligned(wmf, 16) or !op_contract.isByteOffsetAligned(xsf, 4) or
        !op_contract.isByteOffsetAligned(wsf, 4) or !op_contract.isByteOffsetAligned(tf, 16) or
        !op_contract.isByteOffsetAligned(tmf, 4) or !op_contract.isByteOffsetAligned(rf, 4) or
        !op_contract.isByteOffsetAligned(af, 8)) return error.InvalidShape;
    return .{
        .dims = .{ .xs_rows = m },
        .elems = .init(.{
            .xq = @as(u64, m) * k_dim,
            .w_q = @as(u64, n_exp) * (2 * inter) * (k_dim / 2),
            .w_m = @as(u64, n_exp) * (2 * inter) * k_m8,
            .xs = @as(u64, kg) * m,
            .ws = @as(u64, n_exp) * (2 * inter) * kg,
            .tiles = @as(u64, max_tiles) * 4,
            .tile_meta = 2,
            .rmap = pairs,
            .act_sw = @as(u64, pairs) * inter,
        }),
    };
}

pub const REGDIR_HINT4V2_S1_CONTRACT: op_contract.OpContract(RegdirS1Arg, dispatch.Route, u32, RegdirS1Dims) = .{
    .args = .init(.{
        .xq = roContig(2, .int8),
        .w_q = roContig(3, .uint8),
        .w_m = roContig(3, .uint8),
        .xs = roContig(2, .float32),
        .ws = roContig(3, .float32),
        .tiles = roAtLeast(2, .uint32),
        .tile_meta = roAtLeast(1, .uint32),
        .rmap = roContig(1, .uint32),
        .act_sw = woContig(2, .bfloat16),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_hint4v2_s16d16_moe_regdirect_s1_swiglu_bf16_metal_fn} }),
    .dims = validateRegdirHint4v2S1Dims,
};

pub fn encodeHint4v2MoeRegdirectS1WithPso(
    dev: qs.Device,
    pso: qs.Pipeline,
    enc: *qs.Encoder,
    spec: Hint4v2MoeRegdirectS1Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) return error.UnsupportedOperation;
    const facts: op_contract.Facts(RegdirS1Arg) = .init(.{
        .xq = spec.xq.facts(),
        .w_q = spec.w_q.facts(),
        .w_m = spec.w_m.facts(),
        .xs = spec.xs.facts(),
        .ws = spec.ws.facts(),
        .tiles = spec.tiles.facts(),
        .tile_meta = spec.tile_meta.facts(),
        .rmap = spec.rmap.facts(),
        .act_sw = spec.act_sw.facts(),
    });
    const v = try op_contract.validate(&REGDIR_HINT4V2_S1_CONTRACT, .metal, &facts, spec.max_tiles);
    if (pso.simd_width != dispatch.SIMD_WIDTH or pso.max_tg_threads < 128) return error.OccupancyFloorFailed;

    const root = lg.graph_nax_int8_hint4v2_s16d16_moe_regdirect_s1_swiglu_bf16.single;
    const p: lg.Hint4v2MoeRegdirectS1Params = .{ .xs_rows = v.dims.xs_rows };
    const grid = [3]u32{ spec.max_tiles, graphs.SUPPORTED_INTER / 32, 1 };
    const tg = [3]u32{ 128, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.xq, comptime bufSlot(root, "xq"));
    try enc.setTensorReadOnly(spec.w_q, comptime bufSlot(root, "w_q"));
    try enc.setTensorReadOnly(spec.w_m, comptime bufSlot(root, "w_m"));
    try enc.setTensorReadOnly(spec.xs, comptime bufSlot(root, "xs"));
    try enc.setTensorReadOnly(spec.ws, comptime bufSlot(root, "ws"));
    try enc.setTensorReadOnly(spec.tiles, comptime bufSlot(root, "tiles"));
    try enc.setTensorReadOnly(spec.tile_meta, comptime bufSlot(root, "tile_meta"));
    try enc.setTensorReadOnly(spec.rmap, comptime bufSlot(root, "rmap"));
    try enc.setTensor(spec.act_sw, comptime bufSlot(root, "act_sw"));
    try enc.setValue(lg.Hint4v2MoeRegdirectS1Params, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = "nax_int8_hint4v2_s16d16_moe_regdirect_s1_swiglu_bf16",
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = 0 },
    };
}

pub fn encodeHint4v2MoeRegdirectS1(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Hint4v2MoeRegdirectS1Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, REGDIR_HINT4V2_S1_BUNDLE);
    return encodeHint4v2MoeRegdirectS1WithPso(dev, pso, enc, spec);
}

pub const Hint4v2MoeRegdirectS2Spec = struct {
    act_q: qs.Tensor, // [P, 512] i8
    w_dn_q: qs.Tensor, // [E, 2048, 256] u8
    w_dn_m: qs.Tensor, // [E, 2048, 32] u8 (16B-aligned G16M8 selectors)
    act_s: qs.Tensor, // [2, P] f32
    ws_dn: qs.Tensor, // [E, 2048, 2] f32
    tiles: qs.Tensor, // [>=max_tiles, 4] u32
    tile_meta: qs.Tensor, // [>=4] u32
    sorted_pair: qs.Tensor, // [P] u32
    scores: qs.Tensor, // [P] bf16
    y2_sorted: qs.Tensor, // [P, 2048] bf16
    max_tiles: u32,
};

fn validateRegdirHint4v2S2Dims(
    facts: *const op_contract.Facts(RegdirS2Arg),
    max_tiles: u32,
) op_contract.Error!op_contract.Need(RegdirS2Arg, RegdirS2Dims) {
    if (max_tiles == 0) return error.InvalidShape;
    const aqf = facts.get(.act_q) orelse return error.InvalidShape;
    const wqf = facts.get(.w_dn_q) orelse return error.InvalidShape;
    const wmf = facts.get(.w_dn_m) orelse return error.InvalidShape;
    const asf = facts.get(.act_s) orelse return error.InvalidShape;
    const wsf = facts.get(.ws_dn) orelse return error.InvalidShape;
    const tf = facts.get(.tiles) orelse return error.InvalidShape;
    const tmf = facts.get(.tile_meta) orelse return error.InvalidShape;
    const spf = facts.get(.sorted_pair) orelse return error.InvalidShape;
    const scf = facts.get(.scores) orelse return error.InvalidShape;
    const yf = facts.get(.y2_sorted) orelse return error.InvalidShape;

    const k_in = graphs.SUPPORTED_INTER;
    const n_out = graphs.SUPPORTED_K_OUT;
    const kg = k_in / 256;
    const k_m8 = k_in / 16;
    const pairs = try op_contract.checkedPosDimU32(aqf.shape[0]);
    if (@as(u64, pairs) * k_in > std.math.maxInt(u32)) return error.InvalidShape;
    const n_exp = try op_contract.checkedPosDimU32(wqf.shape[0]);
    if (aqf.shape[1] != k_in or asf.shape[0] != kg or asf.shape[1] != pairs) return error.InvalidShape;
    if (wqf.shape[1] != n_out or wqf.shape[2] != k_in / 2) return error.InvalidShape;
    if (wmf.shape[0] != n_exp or wmf.shape[1] != n_out or wmf.shape[2] != k_m8) return error.InvalidShape;
    if (wsf.shape[0] != n_exp or wsf.shape[1] != n_out or wsf.shape[2] != kg) return error.InvalidShape;
    if (tf.shape[0] < max_tiles or tf.shape[1] != 4 or tmf.shape[0] < 2) return error.InvalidShape;
    if (spf.shape[0] != pairs or scf.shape[0] != pairs) return error.InvalidShape;
    if (yf.shape[0] != pairs or yf.shape[1] != n_out) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(aqf, 4) or !op_contract.isByteOffsetAligned(wqf, 16) or
        !op_contract.isByteOffsetAligned(wmf, 16) or !op_contract.isByteOffsetAligned(asf, 4) or
        !op_contract.isByteOffsetAligned(wsf, 4) or !op_contract.isByteOffsetAligned(tf, 16) or
        !op_contract.isByteOffsetAligned(tmf, 4) or !op_contract.isByteOffsetAligned(spf, 4) or
        !op_contract.isByteOffsetAligned(scf, 2) or !op_contract.isByteOffsetAligned(yf, 8)) return error.InvalidShape;
    return .{
        .dims = .{ .as_stride = pairs },
        .elems = .init(.{
            .act_q = @as(u64, pairs) * k_in,
            .w_dn_q = @as(u64, n_exp) * n_out * (k_in / 2),
            .w_dn_m = @as(u64, n_exp) * n_out * k_m8,
            .act_s = @as(u64, kg) * pairs,
            .ws_dn = @as(u64, n_exp) * n_out * kg,
            .tiles = @as(u64, max_tiles) * 4,
            .tile_meta = 2,
            .sorted_pair = pairs,
            .scores = pairs,
            .y2_sorted = @as(u64, pairs) * n_out,
        }),
    };
}

pub const REGDIR_HINT4V2_S2_CONTRACT: op_contract.OpContract(RegdirS2Arg, dispatch.Route, u32, RegdirS2Dims) = .{
    .args = .init(.{
        .act_q = roContig(2, .int8),
        .w_dn_q = roContig(3, .uint8),
        .w_dn_m = roContig(3, .uint8),
        .act_s = roContig(2, .float32),
        .ws_dn = roContig(3, .float32),
        .tiles = roAtLeast(2, .uint32),
        .tile_meta = roAtLeast(1, .uint32),
        .sorted_pair = roContig(1, .uint32),
        .scores = roContig(1, .bfloat16),
        .y2_sorted = woContig(2, .bfloat16),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_hint4v2_s16d16_moe_regdirect_s2_sorted_bf16_metal_fn} }),
    .dims = validateRegdirHint4v2S2Dims,
};

pub fn encodeHint4v2MoeRegdirectS2WithPso(
    dev: qs.Device,
    pso: qs.Pipeline,
    enc: *qs.Encoder,
    spec: Hint4v2MoeRegdirectS2Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) return error.UnsupportedOperation;
    const facts: op_contract.Facts(RegdirS2Arg) = .init(.{
        .act_q = spec.act_q.facts(),
        .w_dn_q = spec.w_dn_q.facts(),
        .w_dn_m = spec.w_dn_m.facts(),
        .act_s = spec.act_s.facts(),
        .ws_dn = spec.ws_dn.facts(),
        .tiles = spec.tiles.facts(),
        .tile_meta = spec.tile_meta.facts(),
        .sorted_pair = spec.sorted_pair.facts(),
        .scores = spec.scores.facts(),
        .y2_sorted = spec.y2_sorted.facts(),
    });
    const v = try op_contract.validate(&REGDIR_HINT4V2_S2_CONTRACT, .metal, &facts, spec.max_tiles);
    if (pso.simd_width != dispatch.SIMD_WIDTH or pso.max_tg_threads < 128) return error.OccupancyFloorFailed;

    const root = lg.graph_nax_int8_hint4v2_s16d16_moe_regdirect_s2_sorted_bf16.single;
    const p: lg.Hint4v2MoeRegdirectS2Params = .{ .as_stride = v.dims.as_stride };
    const grid = [3]u32{ spec.max_tiles, graphs.SUPPORTED_K_OUT / 64, 1 };
    const tg = [3]u32{ 128, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.act_q, comptime bufSlot(root, "act_q"));
    try enc.setTensorReadOnly(spec.w_dn_q, comptime bufSlot(root, "w_dn_q"));
    try enc.setTensorReadOnly(spec.w_dn_m, comptime bufSlot(root, "w_dn_m"));
    try enc.setTensorReadOnly(spec.act_s, comptime bufSlot(root, "act_s"));
    try enc.setTensorReadOnly(spec.ws_dn, comptime bufSlot(root, "ws_dn"));
    try enc.setTensorReadOnly(spec.tiles, comptime bufSlot(root, "tiles"));
    try enc.setTensorReadOnly(spec.tile_meta, comptime bufSlot(root, "tile_meta"));
    try enc.setTensorReadOnly(spec.sorted_pair, comptime bufSlot(root, "sorted_pair"));
    try enc.setTensorReadOnly(spec.scores, comptime bufSlot(root, "scores"));
    try enc.setTensor(spec.y2_sorted, comptime bufSlot(root, "y2_sorted"));
    try enc.setValue(lg.Hint4v2MoeRegdirectS2Params, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = "nax_int8_hint4v2_s16d16_moe_regdirect_s2_sorted_bf16",
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = 0 },
    };
}

pub fn encodeHint4v2MoeRegdirectS2(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Hint4v2MoeRegdirectS2Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, REGDIR_HINT4V2_S2_BUNDLE);
    return encodeHint4v2MoeRegdirectS2WithPso(dev, pso, enc, spec);
}

// ── 8. Format-Parameterized HINT v2 RegDirect S1 & S2 (`hint5v2`/`6v2`/`3v2`/`2v2`) ─

/// Per-format opt-in switches for HINT RegDirect S1/S2.
/// Every new `b256-plane` format defaults to `false` until its server cell clears turning it on.
pub const RegdirectSwitches = struct {
    hint4l: bool = hint4l_moe_hybrid.hintFormatFacts(.hint4l).served_expert_regdirect,
    hint4v2_s16d16: bool = hint4l_moe_hybrid.hintFormatFacts(.hint4v2_s16d16).served_expert_regdirect,
    hint5v2_s16d16: bool = hint4l_moe_hybrid.hintFormatFacts(.hint5v2_s16d16).served_expert_regdirect,
    hint6v2_s16d16: bool = hint4l_moe_hybrid.hintFormatFacts(.hint6v2_s16d16).served_expert_regdirect,
    hint3v2_s16d16: bool = hint4l_moe_hybrid.hintFormatFacts(.hint3v2_s16d16).served_expert_regdirect,
    hint2v2_g8m5: bool = hint4l_moe_hybrid.hintFormatFacts(.hint2v2_g8m5).served_expert_regdirect,

    pub fn isEnabled(self: RegdirectSwitches, fmt: HintPromptFormat) bool {
        return switch (fmt) {
            .hint4l => self.hint4l,
            .hint4v2_s16d16 => self.hint4v2_s16d16,
            .hint5v2_s16d16 => self.hint5v2_s16d16,
            .hint6v2_s16d16 => self.hint6v2_s16d16,
            .hint3v2_s16d16 => self.hint3v2_s16d16,
            .hint2v2_g8m5 => self.hint2v2_g8m5,
        };
    }

    pub fn only(fmt: HintPromptFormat) RegdirectSwitches {
        var s: RegdirectSwitches = .{
            .hint4l = false,
            .hint4v2_s16d16 = false,
            .hint5v2_s16d16 = false,
            .hint6v2_s16d16 = false,
            .hint3v2_s16d16 = false,
            .hint2v2_g8m5 = false,
        };
        switch (fmt) {
            .hint4l => s.hint4l = true,
            .hint4v2_s16d16 => s.hint4v2_s16d16 = true,
            .hint5v2_s16d16 => s.hint5v2_s16d16 = true,
            .hint6v2_s16d16 => s.hint6v2_s16d16 = true,
            .hint3v2_s16d16 => s.hint3v2_s16d16 = true,
            .hint2v2_g8m5 => s.hint2v2_g8m5 = true,
        }
        return s;
    }
};

pub const REGDIR_HINT4L_S1_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint4l_moe_regdirect_s1_swiglu_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint4l_moe_regdirect_s1_swiglu_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint4l_moe_regdirect_s1_swiglu_bf16_metal_math_mode,
};

pub const REGDIR_HINT4L_S2_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint4l_moe_regdirect_s2_sorted_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint4l_moe_regdirect_s2_sorted_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint4l_moe_regdirect_s2_sorted_bf16_metal_math_mode,
};

pub const REGDIR_HINT5V2_S1_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint5v2_s16d16_moe_regdirect_s1_swiglu_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint5v2_s16d16_moe_regdirect_s1_swiglu_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint5v2_s16d16_moe_regdirect_s1_swiglu_bf16_metal_math_mode,
};

pub const REGDIR_HINT5V2_S2_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint5v2_s16d16_moe_regdirect_s2_sorted_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint5v2_s16d16_moe_regdirect_s2_sorted_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint5v2_s16d16_moe_regdirect_s2_sorted_bf16_metal_math_mode,
};

pub const REGDIR_HINT6V2_S1_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint6v2_s16d16_moe_regdirect_s1_swiglu_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint6v2_s16d16_moe_regdirect_s1_swiglu_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint6v2_s16d16_moe_regdirect_s1_swiglu_bf16_metal_math_mode,
};

pub const REGDIR_HINT6V2_S2_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint6v2_s16d16_moe_regdirect_s2_sorted_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint6v2_s16d16_moe_regdirect_s2_sorted_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint6v2_s16d16_moe_regdirect_s2_sorted_bf16_metal_math_mode,
};

pub const REGDIR_HINT3V2_S1_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint3v2_s16d16_moe_regdirect_s1_swiglu_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint3v2_s16d16_moe_regdirect_s1_swiglu_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint3v2_s16d16_moe_regdirect_s1_swiglu_bf16_metal_math_mode,
};

pub const REGDIR_HINT3V2_S2_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint3v2_s16d16_moe_regdirect_s2_sorted_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint3v2_s16d16_moe_regdirect_s2_sorted_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint3v2_s16d16_moe_regdirect_s2_sorted_bf16_metal_math_mode,
};

pub const REGDIR_HINT2V2_S1_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint2v2_g8m5_moe_regdirect_s1_swiglu_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint2v2_g8m5_moe_regdirect_s1_swiglu_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint2v2_g8m5_moe_regdirect_s1_swiglu_bf16_metal_math_mode,
};

pub const REGDIR_HINT2V2_S2_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint2v2_g8m5_moe_regdirect_s2_sorted_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint2v2_g8m5_moe_regdirect_s2_sorted_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint2v2_g8m5_moe_regdirect_s2_sorted_bf16_metal_math_mode,
};

/// Both RegDirect PSO bundles (`S1`, `S2`) for `fmt` (load-time prewarm & build-time AOT capture).
pub fn regdirectBundles(fmt: HintPromptFormat) [2]qs.KernelBundle {
    return switch (fmt) {
        .hint4l => .{ REGDIR_HINT4L_S1_BUNDLE, REGDIR_HINT4L_S2_BUNDLE },
        .hint4v2_s16d16 => .{ REGDIR_HINT4V2_S1_BUNDLE, REGDIR_HINT4V2_S2_BUNDLE },
        .hint5v2_s16d16 => .{ REGDIR_HINT5V2_S1_BUNDLE, REGDIR_HINT5V2_S2_BUNDLE },
        .hint6v2_s16d16 => .{ REGDIR_HINT6V2_S1_BUNDLE, REGDIR_HINT6V2_S2_BUNDLE },
        .hint3v2_s16d16 => .{ REGDIR_HINT3V2_S1_BUNDLE, REGDIR_HINT3V2_S2_BUNDLE },
        .hint2v2_g8m5 => .{ REGDIR_HINT2V2_S1_BUNDLE, REGDIR_HINT2V2_S2_BUNDLE },
    };
}

/// All 12 RegDirect PSO bundles across all 6 HINT formats (`rt_jit == 0` build-time AOT table).
pub fn allRegdirectBundles() [12]qs.KernelBundle {
    return .{
        REGDIR_HINT4L_S1_BUNDLE,  REGDIR_HINT4L_S2_BUNDLE,
        REGDIR_HINT4V2_S1_BUNDLE, REGDIR_HINT4V2_S2_BUNDLE,
        REGDIR_HINT5V2_S1_BUNDLE, REGDIR_HINT5V2_S2_BUNDLE,
        REGDIR_HINT6V2_S1_BUNDLE, REGDIR_HINT6V2_S2_BUNDLE,
        REGDIR_HINT3V2_S1_BUNDLE, REGDIR_HINT3V2_S2_BUNDLE,
        REGDIR_HINT2V2_S1_BUNDLE, REGDIR_HINT2V2_S2_BUNDLE,
    };
}

/// Prewarm RegDirect S1 & S2 PSOs for `fmt` at model load (`rt_jit == 0`), enforcing occupancy floors.
pub fn prewarmRegdirect(dev: qs.Device, cache: *qs.PipelineCache, fmt: HintPromptFormat) dispatch.DispatchError!void {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) return error.UnsupportedOperation;
    for (regdirectBundles(fmt)) |b| {
        const pso = try cache.getOrCompileBundle(dev, b);
        if (pso.simd_width != dispatch.SIMD_WIDTH or pso.max_tg_threads < 128) return error.OccupancyFloorFailed;
    }
}

pub const HintV2MoeRegdirectS1Spec = struct {
    format: HintPromptFormat,
    switches: RegdirectSwitches = .{},
    xq: qs.Tensor, // [M, 2048] i8
    w_q: qs.Tensor, // [E, 1024, format.weightBytesPerRow(2048)] u8
    w_m: qs.Tensor, // [E, 1024, format.msLastDim(2048)] (u8 for v2, u64 for hint4l)
    xs: qs.Tensor, // [8, M] f32
    ws: qs.Tensor, // [E, 1024, 8] f32
    tiles: qs.Tensor, // [>=max_tiles, 4] u32
    tile_meta: qs.Tensor, // [>=4] u32
    rmap: qs.Tensor, // [P] u32
    act_sw: qs.Tensor, // [P, 512] bf16
    max_tiles: u32,
};

pub const HintV2MoeRegdirectS2Spec = struct {
    format: HintPromptFormat,
    switches: RegdirectSwitches = .{},
    act_q: qs.Tensor, // [P, 512] i8
    w_dn_q: qs.Tensor, // [E, 2048, format.weightBytesPerRow(512)] u8
    w_dn_m: qs.Tensor, // [E, 2048, format.msLastDim(512)] (u8 for v2, u64 for hint4l)
    act_s: qs.Tensor, // [2, P] f32
    ws_dn: qs.Tensor, // [E, 2048, 2] f32
    tiles: qs.Tensor, // [>=max_tiles, 4] u32
    tile_meta: qs.Tensor, // [>=4] u32
    sorted_pair: qs.Tensor, // [P] u32
    scores: qs.Tensor, // [P] bf16
    y2_sorted: qs.Tensor, // [P, 2048] bf16
    max_tiles: u32,
};

fn makeRegdirS1Contract(comptime fmt: HintPromptFormat, comptime fn_name: [:0]const u8) op_contract.OpContract(RegdirS1Arg, dispatch.Route, u32, RegdirS1Dims) {
    const f_meta = comptime fmt.facts();
    return .{
        .args = .init(.{
            .xq = roContig(2, .int8),
            .w_q = roContig(3, .uint8),
            .w_m = roContig(3, f_meta.ms_dtype),
            .xs = roContig(2, .float32),
            .ws = roContig(3, .float32),
            .tiles = roAtLeast(2, .uint32),
            .tile_meta = roAtLeast(1, .uint32),
            .rmap = roContig(1, .uint32),
            .act_sw = woContig(2, .bfloat16),
        }),
        .kernels = .init(.{ .metal = &.{fn_name} }),
        .dims = struct {
            fn validate(
                facts: *const op_contract.Facts(RegdirS1Arg),
                max_tiles: u32,
            ) op_contract.Error!op_contract.Need(RegdirS1Arg, RegdirS1Dims) {
                if (max_tiles == 0) return error.InvalidShape;
                const xqf = facts.get(.xq) orelse return error.InvalidShape;
                const wqf = facts.get(.w_q) orelse return error.InvalidShape;
                const wmf = facts.get(.w_m) orelse return error.InvalidShape;
                const xsf = facts.get(.xs) orelse return error.InvalidShape;
                const wsf = facts.get(.ws) orelse return error.InvalidShape;
                const tf = facts.get(.tiles) orelse return error.InvalidShape;
                const tmf = facts.get(.tile_meta) orelse return error.InvalidShape;
                const rf = facts.get(.rmap) orelse return error.InvalidShape;
                const af = facts.get(.act_sw) orelse return error.InvalidShape;

                const k_dim = graphs.SUPPORTED_K_OUT;
                const inter = graphs.SUPPORTED_INTER;
                const kg = k_dim / 256;
                const w_last = comptime fmt.weightBytesPerRow(k_dim);
                const m_last = comptime fmt.msLastDim(k_dim);
                const m = try op_contract.checkedPosDimU32(xqf.shape[0]);
                const n_exp = try op_contract.checkedPosDimU32(wqf.shape[0]);
                const pairs = try op_contract.checkedPosDimU32(rf.shape[0]);
                if (xqf.shape[1] != k_dim or xsf.shape[0] != kg or xsf.shape[1] != m) return error.InvalidShape;
                if (wqf.shape[1] != 2 * inter or wqf.shape[2] != w_last) return error.InvalidShape;
                if (wmf.shape[0] != n_exp or wmf.shape[1] != 2 * inter or wmf.shape[2] != m_last) return error.InvalidShape;
                if (wsf.shape[0] != n_exp or wsf.shape[1] != 2 * inter or wsf.shape[2] != kg) return error.InvalidShape;
                if (tf.shape[0] < max_tiles or tf.shape[1] != 4 or tmf.shape[0] < 2) return error.InvalidShape;
                if (af.shape[0] != pairs or af.shape[1] != inter) return error.InvalidShape;
                if (!op_contract.isByteOffsetAligned(xqf, 4) or !op_contract.isByteOffsetAligned(wqf, f_meta.w_align_bytes) or
                    !op_contract.isByteOffsetAligned(wmf, f_meta.ms_align_bytes) or !op_contract.isByteOffsetAligned(xsf, 4) or
                    !op_contract.isByteOffsetAligned(wsf, 4) or !op_contract.isByteOffsetAligned(tf, 16) or
                    !op_contract.isByteOffsetAligned(tmf, 4) or !op_contract.isByteOffsetAligned(rf, 4) or
                    !op_contract.isByteOffsetAligned(af, 8)) return error.InvalidShape;
                return .{
                    .dims = .{ .xs_rows = m },
                    .elems = .init(.{
                        .xq = @as(u64, m) * k_dim,
                        .w_q = @as(u64, n_exp) * (2 * inter) * w_last,
                        .w_m = @as(u64, n_exp) * (2 * inter) * m_last,
                        .xs = @as(u64, kg) * m,
                        .ws = @as(u64, n_exp) * (2 * inter) * kg,
                        .tiles = @as(u64, max_tiles) * 4,
                        .tile_meta = 2,
                        .rmap = pairs,
                        .act_sw = @as(u64, pairs) * inter,
                    }),
                };
            }
        }.validate,
    };
}

fn makeRegdirS2Contract(comptime fmt: HintPromptFormat, comptime fn_name: [:0]const u8) op_contract.OpContract(RegdirS2Arg, dispatch.Route, u32, RegdirS2Dims) {
    const f_meta = comptime fmt.facts();
    return .{
        .args = .init(.{
            .act_q = roContig(2, .int8),
            .w_dn_q = roContig(3, .uint8),
            .w_dn_m = roContig(3, f_meta.ms_dtype),
            .act_s = roContig(2, .float32),
            .ws_dn = roContig(3, .float32),
            .tiles = roAtLeast(2, .uint32),
            .tile_meta = roAtLeast(1, .uint32),
            .sorted_pair = roContig(1, .uint32),
            .scores = roContig(1, .bfloat16),
            .y2_sorted = woContig(2, .bfloat16),
        }),
        .kernels = .init(.{ .metal = &.{fn_name} }),
        .dims = struct {
            fn validate(
                facts: *const op_contract.Facts(RegdirS2Arg),
                max_tiles: u32,
            ) op_contract.Error!op_contract.Need(RegdirS2Arg, RegdirS2Dims) {
                if (max_tiles == 0) return error.InvalidShape;
                const aqf = facts.get(.act_q) orelse return error.InvalidShape;
                const wqf = facts.get(.w_dn_q) orelse return error.InvalidShape;
                const wmf = facts.get(.w_dn_m) orelse return error.InvalidShape;
                const asf = facts.get(.act_s) orelse return error.InvalidShape;
                const wsf = facts.get(.ws_dn) orelse return error.InvalidShape;
                const tf = facts.get(.tiles) orelse return error.InvalidShape;
                const tmf = facts.get(.tile_meta) orelse return error.InvalidShape;
                const spf = facts.get(.sorted_pair) orelse return error.InvalidShape;
                const scf = facts.get(.scores) orelse return error.InvalidShape;
                const yf = facts.get(.y2_sorted) orelse return error.InvalidShape;

                const k_in = graphs.SUPPORTED_INTER;
                const n_out = graphs.SUPPORTED_K_OUT;
                const kg = k_in / 256;
                const w_last = comptime fmt.weightBytesPerRow(k_in);
                const m_last = comptime fmt.msLastDim(k_in);
                const pairs = try op_contract.checkedPosDimU32(aqf.shape[0]);
                if (@as(u64, pairs) * k_in > std.math.maxInt(u32)) return error.InvalidShape;
                const n_exp = try op_contract.checkedPosDimU32(wqf.shape[0]);
                if (aqf.shape[1] != k_in or asf.shape[0] != kg or asf.shape[1] != pairs) return error.InvalidShape;
                if (wqf.shape[1] != n_out or wqf.shape[2] != w_last) return error.InvalidShape;
                if (wmf.shape[0] != n_exp or wmf.shape[1] != n_out or wmf.shape[2] != m_last) return error.InvalidShape;
                if (wsf.shape[0] != n_exp or wsf.shape[1] != n_out or wsf.shape[2] != kg) return error.InvalidShape;
                if (tf.shape[0] < max_tiles or tf.shape[1] != 4 or tmf.shape[0] < 2) return error.InvalidShape;
                if (spf.shape[0] != pairs or scf.shape[0] != pairs) return error.InvalidShape;
                if (yf.shape[0] != pairs or yf.shape[1] != n_out) return error.InvalidShape;
                if (!op_contract.isByteOffsetAligned(aqf, 4) or !op_contract.isByteOffsetAligned(wqf, f_meta.w_align_bytes) or
                    !op_contract.isByteOffsetAligned(wmf, f_meta.ms_align_bytes) or !op_contract.isByteOffsetAligned(asf, 4) or
                    !op_contract.isByteOffsetAligned(wsf, 4) or !op_contract.isByteOffsetAligned(tf, 16) or
                    !op_contract.isByteOffsetAligned(tmf, 4) or !op_contract.isByteOffsetAligned(spf, 4) or
                    !op_contract.isByteOffsetAligned(scf, 2) or !op_contract.isByteOffsetAligned(yf, 8)) return error.InvalidShape;
                return .{
                    .dims = .{ .as_stride = pairs },
                    .elems = .init(.{
                        .act_q = @as(u64, pairs) * k_in,
                        .w_dn_q = @as(u64, n_exp) * n_out * w_last,
                        .w_dn_m = @as(u64, n_exp) * n_out * m_last,
                        .act_s = @as(u64, kg) * pairs,
                        .ws_dn = @as(u64, n_exp) * n_out * kg,
                        .tiles = @as(u64, max_tiles) * 4,
                        .tile_meta = 2,
                        .sorted_pair = pairs,
                        .scores = pairs,
                        .y2_sorted = @as(u64, pairs) * n_out,
                    }),
                };
            }
        }.validate,
    };
}

pub const REGDIR_HINT5V2_S1_CONTRACT = makeRegdirS1Contract(.hint5v2_s16d16, fusion_gen.nax_int8_hint5v2_s16d16_moe_regdirect_s1_swiglu_bf16_metal_fn);
pub const REGDIR_HINT5V2_S2_CONTRACT = makeRegdirS2Contract(.hint5v2_s16d16, fusion_gen.nax_int8_hint5v2_s16d16_moe_regdirect_s2_sorted_bf16_metal_fn);
pub const REGDIR_HINT6V2_S1_CONTRACT = makeRegdirS1Contract(.hint6v2_s16d16, fusion_gen.nax_int8_hint6v2_s16d16_moe_regdirect_s1_swiglu_bf16_metal_fn);
pub const REGDIR_HINT6V2_S2_CONTRACT = makeRegdirS2Contract(.hint6v2_s16d16, fusion_gen.nax_int8_hint6v2_s16d16_moe_regdirect_s2_sorted_bf16_metal_fn);
pub const REGDIR_HINT3V2_S1_CONTRACT = makeRegdirS1Contract(.hint3v2_s16d16, fusion_gen.nax_int8_hint3v2_s16d16_moe_regdirect_s1_swiglu_bf16_metal_fn);
pub const REGDIR_HINT3V2_S2_CONTRACT = makeRegdirS2Contract(.hint3v2_s16d16, fusion_gen.nax_int8_hint3v2_s16d16_moe_regdirect_s2_sorted_bf16_metal_fn);
pub const REGDIR_HINT2V2_S1_CONTRACT = makeRegdirS1Contract(.hint2v2_g8m5, fusion_gen.nax_int8_hint2v2_g8m5_moe_regdirect_s1_swiglu_bf16_metal_fn);
pub const REGDIR_HINT2V2_S2_CONTRACT = makeRegdirS2Contract(.hint2v2_g8m5, fusion_gen.nax_int8_hint2v2_g8m5_moe_regdirect_s2_sorted_bf16_metal_fn);

fn encodeRegdirS1Typed(
    comptime contract: *const op_contract.OpContract(RegdirS1Arg, dispatch.Route, u32, RegdirS1Dims),
    comptime root: fusion.tree.Root,
    comptime ParamsT: type,
    comptime graph_name: []const u8,
    pso: qs.Pipeline,
    enc: *qs.Encoder,
    spec: HintV2MoeRegdirectS1Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const facts: op_contract.Facts(RegdirS1Arg) = .init(.{
        .xq = spec.xq.facts(),
        .w_q = spec.w_q.facts(),
        .w_m = spec.w_m.facts(),
        .xs = spec.xs.facts(),
        .ws = spec.ws.facts(),
        .tiles = spec.tiles.facts(),
        .tile_meta = spec.tile_meta.facts(),
        .rmap = spec.rmap.facts(),
        .act_sw = spec.act_sw.facts(),
    });
    const v = try op_contract.validate(contract, .metal, &facts, spec.max_tiles);
    if (pso.simd_width != dispatch.SIMD_WIDTH or pso.max_tg_threads < 128) return error.OccupancyFloorFailed;

    const p: ParamsT = .{ .xs_rows = v.dims.xs_rows };
    const grid = [3]u32{ spec.max_tiles, graphs.SUPPORTED_INTER / 32, 1 };
    const tg = [3]u32{ 128, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.xq, comptime bufSlot(root, "xq"));
    try enc.setTensorReadOnly(spec.w_q, comptime bufSlot(root, "w_q"));
    try enc.setTensorReadOnly(spec.w_m, comptime bufSlot(root, "w_m"));
    try enc.setTensorReadOnly(spec.xs, comptime bufSlot(root, "xs"));
    try enc.setTensorReadOnly(spec.ws, comptime bufSlot(root, "ws"));
    try enc.setTensorReadOnly(spec.tiles, comptime bufSlot(root, "tiles"));
    try enc.setTensorReadOnly(spec.tile_meta, comptime bufSlot(root, "tile_meta"));
    try enc.setTensorReadOnly(spec.rmap, comptime bufSlot(root, "rmap"));
    try enc.setTensor(spec.act_sw, comptime bufSlot(root, "act_sw"));
    try enc.setValue(ParamsT, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = graph_name,
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = 0 },
    };
}

fn encodeRegdirS2Typed(
    comptime contract: *const op_contract.OpContract(RegdirS2Arg, dispatch.Route, u32, RegdirS2Dims),
    comptime root: fusion.tree.Root,
    comptime ParamsT: type,
    comptime graph_name: []const u8,
    pso: qs.Pipeline,
    enc: *qs.Encoder,
    spec: HintV2MoeRegdirectS2Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const facts: op_contract.Facts(RegdirS2Arg) = .init(.{
        .act_q = spec.act_q.facts(),
        .w_dn_q = spec.w_dn_q.facts(),
        .w_dn_m = spec.w_dn_m.facts(),
        .act_s = spec.act_s.facts(),
        .ws_dn = spec.ws_dn.facts(),
        .tiles = spec.tiles.facts(),
        .tile_meta = spec.tile_meta.facts(),
        .sorted_pair = spec.sorted_pair.facts(),
        .scores = spec.scores.facts(),
        .y2_sorted = spec.y2_sorted.facts(),
    });
    const v = try op_contract.validate(contract, .metal, &facts, spec.max_tiles);
    if (pso.simd_width != dispatch.SIMD_WIDTH or pso.max_tg_threads < 128) return error.OccupancyFloorFailed;

    const p: ParamsT = .{ .as_stride = v.dims.as_stride };
    const grid = [3]u32{ spec.max_tiles, graphs.SUPPORTED_K_OUT / 64, 1 };
    const tg = [3]u32{ 128, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.act_q, comptime bufSlot(root, "act_q"));
    try enc.setTensorReadOnly(spec.w_dn_q, comptime bufSlot(root, "w_dn_q"));
    try enc.setTensorReadOnly(spec.w_dn_m, comptime bufSlot(root, "w_dn_m"));
    try enc.setTensorReadOnly(spec.act_s, comptime bufSlot(root, "act_s"));
    try enc.setTensorReadOnly(spec.ws_dn, comptime bufSlot(root, "ws_dn"));
    try enc.setTensorReadOnly(spec.tiles, comptime bufSlot(root, "tiles"));
    try enc.setTensorReadOnly(spec.tile_meta, comptime bufSlot(root, "tile_meta"));
    try enc.setTensorReadOnly(spec.sorted_pair, comptime bufSlot(root, "sorted_pair"));
    try enc.setTensorReadOnly(spec.scores, comptime bufSlot(root, "scores"));
    try enc.setTensor(spec.y2_sorted, comptime bufSlot(root, "y2_sorted"));
    try enc.setValue(ParamsT, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = graph_name,
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = 0 },
    };
}

pub fn encodeHintV2MoeRegdirectS1WithPso(
    dev: qs.Device,
    pso: qs.Pipeline,
    enc: *qs.Encoder,
    spec: HintV2MoeRegdirectS1Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) return error.UnsupportedOperation;
    if (!spec.switches.isEnabled(spec.format)) return error.UnsupportedOperation;
    return switch (spec.format) {
        .hint4l => encodeRegdirS1Typed(&REGDIR_S1_CONTRACT, lg.graph_nax_int8_hint4l_moe_regdirect_s1_swiglu_bf16.single, lg.Hint4lMoeRegdirectS1Params, "nax_int8_hint4l_moe_regdirect_s1_swiglu_bf16", pso, enc, spec),
        .hint4v2_s16d16 => encodeRegdirS1Typed(&REGDIR_HINT4V2_S1_CONTRACT, lg.graph_nax_int8_hint4v2_s16d16_moe_regdirect_s1_swiglu_bf16.single, lg.Hint4v2MoeRegdirectS1Params, "nax_int8_hint4v2_s16d16_moe_regdirect_s1_swiglu_bf16", pso, enc, spec),
        .hint5v2_s16d16 => encodeRegdirS1Typed(&REGDIR_HINT5V2_S1_CONTRACT, lg.graph_nax_int8_hint5v2_s16d16_moe_regdirect_s1_swiglu_bf16.single, lg.Hint5v2MoeRegdirectS1Params, "nax_int8_hint5v2_s16d16_moe_regdirect_s1_swiglu_bf16", pso, enc, spec),
        .hint6v2_s16d16 => encodeRegdirS1Typed(&REGDIR_HINT6V2_S1_CONTRACT, lg.graph_nax_int8_hint6v2_s16d16_moe_regdirect_s1_swiglu_bf16.single, lg.Hint6v2MoeRegdirectS1Params, "nax_int8_hint6v2_s16d16_moe_regdirect_s1_swiglu_bf16", pso, enc, spec),
        .hint3v2_s16d16 => encodeRegdirS1Typed(&REGDIR_HINT3V2_S1_CONTRACT, lg.graph_nax_int8_hint3v2_s16d16_moe_regdirect_s1_swiglu_bf16.single, lg.Hint3v2MoeRegdirectS1Params, "nax_int8_hint3v2_s16d16_moe_regdirect_s1_swiglu_bf16", pso, enc, spec),
        .hint2v2_g8m5 => encodeRegdirS1Typed(&REGDIR_HINT2V2_S1_CONTRACT, lg.graph_nax_int8_hint2v2_g8m5_moe_regdirect_s1_swiglu_bf16.single, lg.Hint2v2MoeRegdirectS1Params, "nax_int8_hint2v2_g8m5_moe_regdirect_s1_swiglu_bf16", pso, enc, spec),
    };
}

pub fn encodeHintV2MoeRegdirectS1(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: HintV2MoeRegdirectS1Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) return error.UnsupportedOperation;
    if (!spec.switches.isEnabled(spec.format)) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, regdirectBundles(spec.format)[0]);
    return encodeHintV2MoeRegdirectS1WithPso(dev, pso, enc, spec);
}

pub fn encodeHintV2MoeRegdirectS2WithPso(
    dev: qs.Device,
    pso: qs.Pipeline,
    enc: *qs.Encoder,
    spec: HintV2MoeRegdirectS2Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) return error.UnsupportedOperation;
    if (!spec.switches.isEnabled(spec.format)) return error.UnsupportedOperation;
    return switch (spec.format) {
        .hint4l => encodeRegdirS2Typed(&REGDIR_S2_CONTRACT, lg.graph_nax_int8_hint4l_moe_regdirect_s2_sorted_bf16.single, lg.Hint4lMoeRegdirectS2Params, "nax_int8_hint4l_moe_regdirect_s2_sorted_bf16", pso, enc, spec),
        .hint4v2_s16d16 => encodeRegdirS2Typed(&REGDIR_HINT4V2_S2_CONTRACT, lg.graph_nax_int8_hint4v2_s16d16_moe_regdirect_s2_sorted_bf16.single, lg.Hint4v2MoeRegdirectS2Params, "nax_int8_hint4v2_s16d16_moe_regdirect_s2_sorted_bf16", pso, enc, spec),
        .hint5v2_s16d16 => encodeRegdirS2Typed(&REGDIR_HINT5V2_S2_CONTRACT, lg.graph_nax_int8_hint5v2_s16d16_moe_regdirect_s2_sorted_bf16.single, lg.Hint5v2MoeRegdirectS2Params, "nax_int8_hint5v2_s16d16_moe_regdirect_s2_sorted_bf16", pso, enc, spec),
        .hint6v2_s16d16 => encodeRegdirS2Typed(&REGDIR_HINT6V2_S2_CONTRACT, lg.graph_nax_int8_hint6v2_s16d16_moe_regdirect_s2_sorted_bf16.single, lg.Hint6v2MoeRegdirectS2Params, "nax_int8_hint6v2_s16d16_moe_regdirect_s2_sorted_bf16", pso, enc, spec),
        .hint3v2_s16d16 => encodeRegdirS2Typed(&REGDIR_HINT3V2_S2_CONTRACT, lg.graph_nax_int8_hint3v2_s16d16_moe_regdirect_s2_sorted_bf16.single, lg.Hint3v2MoeRegdirectS2Params, "nax_int8_hint3v2_s16d16_moe_regdirect_s2_sorted_bf16", pso, enc, spec),
        .hint2v2_g8m5 => encodeRegdirS2Typed(&REGDIR_HINT2V2_S2_CONTRACT, lg.graph_nax_int8_hint2v2_g8m5_moe_regdirect_s2_sorted_bf16.single, lg.Hint2v2MoeRegdirectS2Params, "nax_int8_hint2v2_g8m5_moe_regdirect_s2_sorted_bf16", pso, enc, spec),
    };
}

pub fn encodeHintV2MoeRegdirectS2(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: HintV2MoeRegdirectS2Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) return error.UnsupportedOperation;
    if (!spec.switches.isEnabled(spec.format)) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, regdirectBundles(spec.format)[1]);
    return encodeHintV2MoeRegdirectS2WithPso(dev, pso, enc, spec);
}

// ── Host Contract Unit Tests ────────────────────────────────────────────────

fn fakeFacts(shape: []const usize, dtype: op_contract.DType, buf_id: usize) op_contract.ArgFacts {
    var sh: [op_contract.MAX_DIMS]i32 = @splat(0);
    var st: [op_contract.MAX_DIMS]i64 = @splat(0);
    var stride: i64 = 1;
    var i: usize = shape.len;
    while (i > 0) {
        i -= 1;
        sh[i] = @intCast(shape[i]);
        st[i] = stride;
        stride *= @as(i64, @intCast(shape[i]));
    }
    return .{ .dtype = dtype, .ndim = @intCast(shape.len), .shape = sh, .strides = st, .buffer_id = buf_id, .byte_offset = 0 };
}

test "legacy_moe: contract validators accept served shapes and refuse bad boundaries" {
    // 1. L366
    {
        const f = op_contract.Facts(AddSharedArg).init(.{
            .routed = fakeFacts(&.{ 8, 2048 }, .float32, 1),
            .shared = fakeFacts(&.{ 8, 2048 }, .bfloat16, 2),
            .gate = fakeFacts(&.{8}, .bfloat16, 3),
            .out = fakeFacts(&.{ 8, 2048 }, .bfloat16, 4),
        });
        _ = try op_contract.validate(&ADD_SHARED_CONTRACT, .metal, &f, {});
        var bad = f;
        bad.set(.routed, fakeFacts(&.{ 8, 2044 }, .float32, 1));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&ADD_SHARED_CONTRACT, .metal, &bad, {}));
    }
    // 2. L368
    {
        const f = op_contract.Facts(GatherXArg).init(.{
            .xq = fakeFacts(&.{ 8, 2048 }, .int8, 1),
            .xs = fakeFacts(&.{ 8, 8 }, .float32, 2),
            .rmap = fakeFacts(&.{64}, .uint32, 3),
            .xq_s = fakeFacts(&.{ 64, 2048 }, .int8, 4),
            .xs_s = fakeFacts(&.{ 8, 64 }, .float32, 5),
        });
        _ = try op_contract.validate(&GATHER_X_CONTRACT, .metal, &f, {});
        var bad = f;
        bad.set(.xs, fakeFacts(&.{ 7, 8 }, .float32, 2));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GATHER_X_CONTRACT, .metal, &bad, {}));
    }
    // 3. L370
    {
        const f = op_contract.Facts(SwigluQuantArg).init(.{
            .y1 = fakeFacts(&.{ 64, 1024 }, .bfloat16, 1),
            .act_q = fakeFacts(&.{ 64, 512 }, .int8, 2),
            .act_s = fakeFacts(&.{ 2, 64 }, .float32, 3),
        });
        _ = try op_contract.validate(&SWIGLU_QUANT_CONTRACT, .metal, &f, {});
        var bad = f;
        bad.set(.y1, fakeFacts(&.{ 64, 512 }, .bfloat16, 1));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&SWIGLU_QUANT_CONTRACT, .metal, &bad, {}));
    }
    // 4. L367
    {
        const f = op_contract.Facts(CoopS1PreArg).init(.{
            .xq = fakeFacts(&.{ 64, 2048 }, .int8, 1),
            .w_gu = fakeFacts(&.{ 4, 1024, 2048 }, .int8, 2),
            .xs = fakeFacts(&.{ 8, 64 }, .float32, 3),
            .ws_gu = fakeFacts(&.{ 4, 1024, 8 }, .float32, 4),
            .tiles = fakeFacts(&.{ 4, 4 }, .uint32, 5),
            .tcount = fakeFacts(&.{1}, .uint32, 6),
            .act_q = fakeFacts(&.{ 64, 512 }, .int8, 7),
            .act_s = fakeFacts(&.{ 2, 64 }, .float32, 8),
        });
        _ = try op_contract.validate(&COOP_S1_PRE_CONTRACT, .metal, &f, 4);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&COOP_S1_PRE_CONTRACT, .metal, &f, 0));
    }
    // 5. L277
    {
        const f = op_contract.Facts(RegdirS1Arg).init(.{
            .xq = fakeFacts(&.{ 28, 2048 }, .int8, 1),
            .w_q = fakeFacts(&.{ 4, 1024, 1024 }, .uint8, 2),
            .w_m = fakeFacts(&.{ 4, 1024, 8 }, .uint64, 3),
            .xs = fakeFacts(&.{ 8, 28 }, .float32, 4),
            .ws = fakeFacts(&.{ 4, 1024, 8 }, .float32, 5),
            .tiles = fakeFacts(&.{ 8, 4 }, .uint32, 6),
            .tile_meta = fakeFacts(&.{4}, .uint32, 7),
            .rmap = fakeFacts(&.{224}, .uint32, 8),
            .act_sw = fakeFacts(&.{ 224, 512 }, .bfloat16, 9),
        });
        _ = try op_contract.validate(&REGDIR_S1_CONTRACT, .metal, &f, 8);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&REGDIR_S1_CONTRACT, .metal, &f, 0));
    }
    // 6. L278
    {
        const f = op_contract.Facts(RegdirS2Arg).init(.{
            .act_q = fakeFacts(&.{ 224, 512 }, .int8, 1),
            .w_dn_q = fakeFacts(&.{ 4, 2048, 256 }, .uint8, 2),
            .w_dn_m = fakeFacts(&.{ 4, 2048, 2 }, .uint64, 3),
            .act_s = fakeFacts(&.{ 2, 224 }, .float32, 4),
            .ws_dn = fakeFacts(&.{ 4, 2048, 2 }, .float32, 5),
            .tiles = fakeFacts(&.{ 8, 4 }, .uint32, 6),
            .tile_meta = fakeFacts(&.{4}, .uint32, 7),
            .sorted_pair = fakeFacts(&.{224}, .uint32, 8),
            .scores = fakeFacts(&.{224}, .bfloat16, 9),
            .y2_sorted = fakeFacts(&.{ 224, 2048 }, .bfloat16, 10),
        });
        _ = try op_contract.validate(&REGDIR_S2_CONTRACT, .metal, &f, 8);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&REGDIR_S2_CONTRACT, .metal, &f, 0));
    }
    // 7. HINT4v2 RegDirect S1
    {
        const f = op_contract.Facts(RegdirS1Arg).init(.{
            .xq = fakeFacts(&.{ 28, 2048 }, .int8, 1),
            .w_q = fakeFacts(&.{ 4, 1024, 1024 }, .uint8, 2),
            .w_m = fakeFacts(&.{ 4, 1024, 128 }, .uint8, 3),
            .xs = fakeFacts(&.{ 8, 28 }, .float32, 4),
            .ws = fakeFacts(&.{ 4, 1024, 8 }, .float32, 5),
            .tiles = fakeFacts(&.{ 8, 4 }, .uint32, 6),
            .tile_meta = fakeFacts(&.{4}, .uint32, 7),
            .rmap = fakeFacts(&.{224}, .uint32, 8),
            .act_sw = fakeFacts(&.{ 224, 512 }, .bfloat16, 9),
        });
        _ = try op_contract.validate(&REGDIR_HINT4V2_S1_CONTRACT, .metal, &f, 8);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&REGDIR_HINT4V2_S1_CONTRACT, .metal, &f, 0));
        var bad_dt = f;
        bad_dt.set(.w_m, fakeFacts(&.{ 4, 1024, 8 }, .uint64, 3));
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&REGDIR_HINT4V2_S1_CONTRACT, .metal, &bad_dt, 8));
        var bad_sh = f;
        bad_sh.set(.w_m, fakeFacts(&.{ 4, 1024, 64 }, .uint8, 3));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&REGDIR_HINT4V2_S1_CONTRACT, .metal, &bad_sh, 8));
    }
    // 8. HINT4v2 RegDirect S2
    {
        const f = op_contract.Facts(RegdirS2Arg).init(.{
            .act_q = fakeFacts(&.{ 224, 512 }, .int8, 1),
            .w_dn_q = fakeFacts(&.{ 4, 2048, 256 }, .uint8, 2),
            .w_dn_m = fakeFacts(&.{ 4, 2048, 32 }, .uint8, 3),
            .act_s = fakeFacts(&.{ 2, 224 }, .float32, 4),
            .ws_dn = fakeFacts(&.{ 4, 2048, 2 }, .float32, 5),
            .tiles = fakeFacts(&.{ 8, 4 }, .uint32, 6),
            .tile_meta = fakeFacts(&.{4}, .uint32, 7),
            .sorted_pair = fakeFacts(&.{224}, .uint32, 8),
            .scores = fakeFacts(&.{224}, .bfloat16, 9),
            .y2_sorted = fakeFacts(&.{ 224, 2048 }, .bfloat16, 10),
        });
        _ = try op_contract.validate(&REGDIR_HINT4V2_S2_CONTRACT, .metal, &f, 8);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&REGDIR_HINT4V2_S2_CONTRACT, .metal, &f, 0));
        var bad_dt = f;
        bad_dt.set(.w_dn_m, fakeFacts(&.{ 4, 2048, 2 }, .uint64, 3));
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&REGDIR_HINT4V2_S2_CONTRACT, .metal, &bad_dt, 8));
        var bad_sh = f;
        bad_sh.set(.w_dn_m, fakeFacts(&.{ 4, 2048, 16 }, .uint8, 3));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&REGDIR_HINT4V2_S2_CONTRACT, .metal, &bad_sh, 8));
    }
}

fn checkAlign(comptime ContractPtr: anytype, base: anytype, scalars: anytype, comptime arg: anytype, req: usize) !void {
    var ok = base;
    var ok_f = base.get(arg).?;
    ok_f.byte_offset = req;
    ok.set(arg, ok_f);
    _ = try op_contract.validate(ContractPtr, .metal, &ok, scalars);

    var bad = base;
    var bad_f = base.get(arg).?;
    bad_f.byte_offset = req / 2;
    bad.set(arg, bad_f);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(ContractPtr, .metal, &bad, scalars));
}

test "legacy_moe: contract validators enforce byte_offset alignment per slot" {
    // 1. L366
    {
        const f = op_contract.Facts(AddSharedArg).init(.{
            .routed = fakeFacts(&.{ 8, 2048 }, .float32, 1),
            .shared = fakeFacts(&.{ 8, 2048 }, .bfloat16, 2),
            .gate = fakeFacts(&.{8}, .bfloat16, 3),
            .out = fakeFacts(&.{ 8, 2048 }, .bfloat16, 4),
        });
        try checkAlign(&ADD_SHARED_CONTRACT, f, {}, .routed, 16);
        try checkAlign(&ADD_SHARED_CONTRACT, f, {}, .shared, 16);
        try checkAlign(&ADD_SHARED_CONTRACT, f, {}, .gate, 2);
        try checkAlign(&ADD_SHARED_CONTRACT, f, {}, .out, 16);
    }
    // 2. L368
    {
        const f = op_contract.Facts(GatherXArg).init(.{
            .xq = fakeFacts(&.{ 8, 2048 }, .int8, 1),
            .xs = fakeFacts(&.{ 8, 8 }, .float32, 2),
            .rmap = fakeFacts(&.{64}, .uint32, 3),
            .xq_s = fakeFacts(&.{ 64, 2048 }, .int8, 4),
            .xs_s = fakeFacts(&.{ 8, 64 }, .float32, 5),
        });
        try checkAlign(&GATHER_X_CONTRACT, f, {}, .xq, 16);
        try checkAlign(&GATHER_X_CONTRACT, f, {}, .xs, 4);
        try checkAlign(&GATHER_X_CONTRACT, f, {}, .rmap, 4);
        try checkAlign(&GATHER_X_CONTRACT, f, {}, .xq_s, 16);
        try checkAlign(&GATHER_X_CONTRACT, f, {}, .xs_s, 4);
    }
    // 3. L370
    {
        const f = op_contract.Facts(SwigluQuantArg).init(.{
            .y1 = fakeFacts(&.{ 64, 1024 }, .bfloat16, 1),
            .act_q = fakeFacts(&.{ 64, 512 }, .int8, 2),
            .act_s = fakeFacts(&.{ 2, 64 }, .float32, 3),
        });
        try checkAlign(&SWIGLU_QUANT_CONTRACT, f, {}, .y1, 16);
        try checkAlign(&SWIGLU_QUANT_CONTRACT, f, {}, .act_q, 8);
        try checkAlign(&SWIGLU_QUANT_CONTRACT, f, {}, .act_s, 4);
    }
    // 4. L367
    {
        const f = op_contract.Facts(CoopS1PreArg).init(.{
            .xq = fakeFacts(&.{ 64, 2048 }, .int8, 1),
            .w_gu = fakeFacts(&.{ 4, 1024, 2048 }, .int8, 2),
            .xs = fakeFacts(&.{ 8, 64 }, .float32, 3),
            .ws_gu = fakeFacts(&.{ 4, 1024, 8 }, .float32, 4),
            .tiles = fakeFacts(&.{ 4, 4 }, .uint32, 5),
            .tcount = fakeFacts(&.{1}, .uint32, 6),
            .act_q = fakeFacts(&.{ 64, 512 }, .int8, 7),
            .act_s = fakeFacts(&.{ 2, 64 }, .float32, 8),
        });
        try checkAlign(&COOP_S1_PRE_CONTRACT, f, 4, .xq, 16);
        try checkAlign(&COOP_S1_PRE_CONTRACT, f, 4, .w_gu, 16);
        try checkAlign(&COOP_S1_PRE_CONTRACT, f, 4, .xs, 4);
        try checkAlign(&COOP_S1_PRE_CONTRACT, f, 4, .ws_gu, 16);
        try checkAlign(&COOP_S1_PRE_CONTRACT, f, 4, .tiles, 16);
        try checkAlign(&COOP_S1_PRE_CONTRACT, f, 4, .tcount, 4);
        try checkAlign(&COOP_S1_PRE_CONTRACT, f, 4, .act_q, 8);
        try checkAlign(&COOP_S1_PRE_CONTRACT, f, 4, .act_s, 4);
    }
    // 5. L277
    {
        const f = op_contract.Facts(RegdirS1Arg).init(.{
            .xq = fakeFacts(&.{ 28, 2048 }, .int8, 1),
            .w_q = fakeFacts(&.{ 4, 1024, 1024 }, .uint8, 2),
            .w_m = fakeFacts(&.{ 4, 1024, 8 }, .uint64, 3),
            .xs = fakeFacts(&.{ 8, 28 }, .float32, 4),
            .ws = fakeFacts(&.{ 4, 1024, 8 }, .float32, 5),
            .tiles = fakeFacts(&.{ 8, 4 }, .uint32, 6),
            .tile_meta = fakeFacts(&.{4}, .uint32, 7),
            .rmap = fakeFacts(&.{224}, .uint32, 8),
            .act_sw = fakeFacts(&.{ 224, 512 }, .bfloat16, 9),
        });
        try checkAlign(&REGDIR_S1_CONTRACT, f, 8, .xq, 4);
        try checkAlign(&REGDIR_S1_CONTRACT, f, 8, .w_q, 16);
        try checkAlign(&REGDIR_S1_CONTRACT, f, 8, .w_m, 8);
        try checkAlign(&REGDIR_S1_CONTRACT, f, 8, .xs, 4);
        try checkAlign(&REGDIR_S1_CONTRACT, f, 8, .ws, 4);
        try checkAlign(&REGDIR_S1_CONTRACT, f, 8, .tiles, 16);
        try checkAlign(&REGDIR_S1_CONTRACT, f, 8, .tile_meta, 4);
        try checkAlign(&REGDIR_S1_CONTRACT, f, 8, .rmap, 4);
        try checkAlign(&REGDIR_S1_CONTRACT, f, 8, .act_sw, 8);
    }
    // 6. L278
    {
        const f = op_contract.Facts(RegdirS2Arg).init(.{
            .act_q = fakeFacts(&.{ 224, 512 }, .int8, 1),
            .w_dn_q = fakeFacts(&.{ 4, 2048, 256 }, .uint8, 2),
            .w_dn_m = fakeFacts(&.{ 4, 2048, 2 }, .uint64, 3),
            .act_s = fakeFacts(&.{ 2, 224 }, .float32, 4),
            .ws_dn = fakeFacts(&.{ 4, 2048, 2 }, .float32, 5),
            .tiles = fakeFacts(&.{ 8, 4 }, .uint32, 6),
            .tile_meta = fakeFacts(&.{4}, .uint32, 7),
            .sorted_pair = fakeFacts(&.{224}, .uint32, 8),
            .scores = fakeFacts(&.{224}, .bfloat16, 9),
            .y2_sorted = fakeFacts(&.{ 224, 2048 }, .bfloat16, 10),
        });
        try checkAlign(&REGDIR_S2_CONTRACT, f, 8, .act_q, 4);
        try checkAlign(&REGDIR_S2_CONTRACT, f, 8, .w_dn_q, 16);
        try checkAlign(&REGDIR_S2_CONTRACT, f, 8, .w_dn_m, 8);
        try checkAlign(&REGDIR_S2_CONTRACT, f, 8, .act_s, 4);
        try checkAlign(&REGDIR_S2_CONTRACT, f, 8, .ws_dn, 4);
        try checkAlign(&REGDIR_S2_CONTRACT, f, 8, .tiles, 16);
        try checkAlign(&REGDIR_S2_CONTRACT, f, 8, .tile_meta, 4);
        try checkAlign(&REGDIR_S2_CONTRACT, f, 8, .sorted_pair, 4);
        try checkAlign(&REGDIR_S2_CONTRACT, f, 8, .scores, 2);
        try checkAlign(&REGDIR_S2_CONTRACT, f, 8, .y2_sorted, 8);
    }
    // 7. HINT4v2 RegDirect S1
    {
        const f = op_contract.Facts(RegdirS1Arg).init(.{
            .xq = fakeFacts(&.{ 28, 2048 }, .int8, 1),
            .w_q = fakeFacts(&.{ 4, 1024, 1024 }, .uint8, 2),
            .w_m = fakeFacts(&.{ 4, 1024, 128 }, .uint8, 3),
            .xs = fakeFacts(&.{ 8, 28 }, .float32, 4),
            .ws = fakeFacts(&.{ 4, 1024, 8 }, .float32, 5),
            .tiles = fakeFacts(&.{ 8, 4 }, .uint32, 6),
            .tile_meta = fakeFacts(&.{4}, .uint32, 7),
            .rmap = fakeFacts(&.{224}, .uint32, 8),
            .act_sw = fakeFacts(&.{ 224, 512 }, .bfloat16, 9),
        });
        try checkAlign(&REGDIR_HINT4V2_S1_CONTRACT, f, 8, .xq, 4);
        try checkAlign(&REGDIR_HINT4V2_S1_CONTRACT, f, 8, .w_q, 16);
        try checkAlign(&REGDIR_HINT4V2_S1_CONTRACT, f, 8, .w_m, 16);
        try checkAlign(&REGDIR_HINT4V2_S1_CONTRACT, f, 8, .xs, 4);
        try checkAlign(&REGDIR_HINT4V2_S1_CONTRACT, f, 8, .ws, 4);
        try checkAlign(&REGDIR_HINT4V2_S1_CONTRACT, f, 8, .tiles, 16);
        try checkAlign(&REGDIR_HINT4V2_S1_CONTRACT, f, 8, .tile_meta, 4);
        try checkAlign(&REGDIR_HINT4V2_S1_CONTRACT, f, 8, .rmap, 4);
        try checkAlign(&REGDIR_HINT4V2_S1_CONTRACT, f, 8, .act_sw, 8);
    }
    // 8. HINT4v2 RegDirect S2
    {
        const f = op_contract.Facts(RegdirS2Arg).init(.{
            .act_q = fakeFacts(&.{ 224, 512 }, .int8, 1),
            .w_dn_q = fakeFacts(&.{ 4, 2048, 256 }, .uint8, 2),
            .w_dn_m = fakeFacts(&.{ 4, 2048, 32 }, .uint8, 3),
            .act_s = fakeFacts(&.{ 2, 224 }, .float32, 4),
            .ws_dn = fakeFacts(&.{ 4, 2048, 2 }, .float32, 5),
            .tiles = fakeFacts(&.{ 8, 4 }, .uint32, 6),
            .tile_meta = fakeFacts(&.{4}, .uint32, 7),
            .sorted_pair = fakeFacts(&.{224}, .uint32, 8),
            .scores = fakeFacts(&.{224}, .bfloat16, 9),
            .y2_sorted = fakeFacts(&.{ 224, 2048 }, .bfloat16, 10),
        });
        try checkAlign(&REGDIR_HINT4V2_S2_CONTRACT, f, 8, .act_q, 4);
        try checkAlign(&REGDIR_HINT4V2_S2_CONTRACT, f, 8, .w_dn_q, 16);
        try checkAlign(&REGDIR_HINT4V2_S2_CONTRACT, f, 8, .w_dn_m, 16);
        try checkAlign(&REGDIR_HINT4V2_S2_CONTRACT, f, 8, .act_s, 4);
        try checkAlign(&REGDIR_HINT4V2_S2_CONTRACT, f, 8, .ws_dn, 4);
        try checkAlign(&REGDIR_HINT4V2_S2_CONTRACT, f, 8, .tiles, 16);
        try checkAlign(&REGDIR_HINT4V2_S2_CONTRACT, f, 8, .tile_meta, 4);
        try checkAlign(&REGDIR_HINT4V2_S2_CONTRACT, f, 8, .sorted_pair, 4);
        try checkAlign(&REGDIR_HINT4V2_S2_CONTRACT, f, 8, .scores, 2);
        try checkAlign(&REGDIR_HINT4V2_S2_CONTRACT, f, 8, .y2_sorted, 8);
    }
    // 9. HINT5v2 / HINT6v2 / HINT3v2 / HINT2v2 RegDirect S1 & S2 contracts, alignments, and default-off switches
    {
        const defaults: RegdirectSwitches = .{};
        try std.testing.expect(defaults.isEnabled(.hint4l));
        try std.testing.expect(defaults.isEnabled(.hint4v2_s16d16));
        try std.testing.expect(!defaults.isEnabled(.hint5v2_s16d16));
        try std.testing.expect(!defaults.isEnabled(.hint6v2_s16d16));
        try std.testing.expect(!defaults.isEnabled(.hint3v2_s16d16));
        try std.testing.expect(!defaults.isEnabled(.hint2v2_g8m5));

        const cases = [_]struct {
            fmt: HintPromptFormat,
            s1: *const op_contract.OpContract(RegdirS1Arg, dispatch.Route, u32, RegdirS1Dims),
            s2: *const op_contract.OpContract(RegdirS2Arg, dispatch.Route, u32, RegdirS2Dims),
        }{
            .{ .fmt = .hint5v2_s16d16, .s1 = &REGDIR_HINT5V2_S1_CONTRACT, .s2 = &REGDIR_HINT5V2_S2_CONTRACT },
            .{ .fmt = .hint6v2_s16d16, .s1 = &REGDIR_HINT6V2_S1_CONTRACT, .s2 = &REGDIR_HINT6V2_S2_CONTRACT },
            .{ .fmt = .hint3v2_s16d16, .s1 = &REGDIR_HINT3V2_S1_CONTRACT, .s2 = &REGDIR_HINT3V2_S2_CONTRACT },
            .{ .fmt = .hint2v2_g8m5, .s1 = &REGDIR_HINT2V2_S1_CONTRACT, .s2 = &REGDIR_HINT2V2_S2_CONTRACT },
        };
        inline for (cases) |tc| {
            const fm = tc.fmt.facts();
            try std.testing.expect(!fm.served_expert_regdirect);
            const only_sw = RegdirectSwitches.only(tc.fmt);
            try std.testing.expect(only_sw.isEnabled(tc.fmt));
            for (std.enums.values(HintPromptFormat)) |other| {
                if (other != tc.fmt) try std.testing.expect(!only_sw.isEnabled(other));
            }
            const f1 = op_contract.Facts(RegdirS1Arg).init(.{
                .xq = fakeFacts(&.{ 28, 2048 }, .int8, 1),
                .w_q = fakeFacts(&.{ 4, 1024, tc.fmt.weightBytesPerRow(2048) }, .uint8, 2),
                .w_m = fakeFacts(&.{ 4, 1024, tc.fmt.msLastDim(2048) }, .uint8, 3),
                .xs = fakeFacts(&.{ 8, 28 }, .float32, 4),
                .ws = fakeFacts(&.{ 4, 1024, 8 }, .float32, 5),
                .tiles = fakeFacts(&.{ 8, 4 }, .uint32, 6),
                .tile_meta = fakeFacts(&.{4}, .uint32, 7),
                .rmap = fakeFacts(&.{224}, .uint32, 8),
                .act_sw = fakeFacts(&.{ 224, 512 }, .bfloat16, 9),
            });
            _ = try op_contract.validate(tc.s1, .metal, &f1, 8);
            try std.testing.expectError(error.InvalidShape, op_contract.validate(tc.s1, .metal, &f1, 0));
            try checkAlign(tc.s1, f1, 8, .w_q, fm.w_align_bytes);
            try checkAlign(tc.s1, f1, 8, .w_m, fm.ms_align_bytes);
            var bad_w1 = f1;
            bad_w1.set(.w_q, fakeFacts(&.{ 4, 1024, tc.fmt.weightBytesPerRow(2048) - 16 }, .uint8, 2));
            try std.testing.expectError(error.InvalidShape, op_contract.validate(tc.s1, .metal, &bad_w1, 8));

            const f2 = op_contract.Facts(RegdirS2Arg).init(.{
                .act_q = fakeFacts(&.{ 224, 512 }, .int8, 1),
                .w_dn_q = fakeFacts(&.{ 4, 2048, tc.fmt.weightBytesPerRow(512) }, .uint8, 2),
                .w_dn_m = fakeFacts(&.{ 4, 2048, tc.fmt.msLastDim(512) }, .uint8, 3),
                .act_s = fakeFacts(&.{ 2, 224 }, .float32, 4),
                .ws_dn = fakeFacts(&.{ 4, 2048, 2 }, .float32, 5),
                .tiles = fakeFacts(&.{ 8, 4 }, .uint32, 6),
                .tile_meta = fakeFacts(&.{4}, .uint32, 7),
                .sorted_pair = fakeFacts(&.{224}, .uint32, 8),
                .scores = fakeFacts(&.{224}, .bfloat16, 9),
                .y2_sorted = fakeFacts(&.{ 224, 2048 }, .bfloat16, 10),
            });
            _ = try op_contract.validate(tc.s2, .metal, &f2, 8);
            try std.testing.expectError(error.InvalidShape, op_contract.validate(tc.s2, .metal, &f2, 0));
            try checkAlign(tc.s2, f2, 8, .w_dn_q, fm.w_align_bytes);
            try checkAlign(tc.s2, f2, 8, .w_dn_m, fm.ms_align_bytes);
            var bad_m2 = f2;
            bad_m2.set(.w_dn_m, fakeFacts(&.{ 4, 2048, tc.fmt.msLastDim(512) - 4 }, .uint8, 3));
            try std.testing.expectError(error.InvalidShape, op_contract.validate(tc.s2, .metal, &bad_m2, 8));
        }
    }
}

test "hint4v2_lut_s16d16.qkh.hpp matches Hint4v2S16D16Params::decode_sd + HalfBitsDecode across all 4096 entries" {
    const src = fusion_gen.nax_int8_hint4v2_s16d16_moe_regdirect_s1_swiglu_bf16_metal_msl;
    const marker = "TNX_HINT4V2_S16D16_LUT_U8[4096]";
    const start_pos = std.mem.indexOf(u8, src, marker) orelse return error.MissingLutMarker;
    const brace_open = std.mem.indexOfScalarPos(u8, src, start_pos, '{') orelse return error.MissingLutBrace;
    const brace_close = std.mem.indexOfScalarPos(u8, src, brace_open, '}') orelse return error.MissingLutBrace;
    const body = src[brace_open + 1 .. brace_close];

    const kScale: f32 = 0x1.0f06b0p+14;
    const kShift: f32 = 0x1.4a1c1ep+0;

    var count: usize = 0;
    var it = std.mem.tokenizeAny(u8, body, " ,\r\n\t");
    while (it.next()) |tok| {
        try std.testing.expect(std.mem.startsWith(u8, tok, "0x"));
        try std.testing.expect(std.mem.endsWith(u8, tok, "u"));
        const got = try std.fmt.parseInt(u8, tok[2 .. tok.len - 1], 16);
        const sel: u32 = @intCast(count >> 4);
        const code: u32 = @intCast(count & 0xF);
        const s: f32 = @as(f32, @floatFromInt((sel & 0xF) + 13)) * kScale;
        const d: f32 = @mulAdd(f32, @as(f32, @floatFromInt(sel >> 4)), 2.0 * kShift, -15.0 * kShift);
        const hbits: u16 = @intCast(((code & 7) * 384 + 192) | ((code & 8) << 12));
        const hf: f16 = @bitCast(hbits);
        const wf: f32 = @mulAdd(f32, @as(f32, @floatCast(hf)), s, d);
        // IEEE-754 round-to-nearest-even (`rint`), matching Metal `metal::rint`.
        const floor_v = @floor(wf);
        const frac = wf - floor_v;
        const rounded: f32 = if (frac > 0.5)
            floor_v + 1.0
        else if (frac < 0.5)
            floor_v
        else if (@mod(@as(i32, @intFromFloat(floor_v)), 2) != 0)
            floor_v + 1.0
        else
            floor_v;
        const wi: i8 = @intFromFloat(rounded);
        const expected: u8 = @bitCast(wi);
        try std.testing.expectEqual(expected, got);
        count += 1;
    }
    try std.testing.expectEqual(@as(usize, 4096), count);
}
