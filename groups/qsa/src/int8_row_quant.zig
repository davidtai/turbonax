// SPDX-License-Identifier: Apache-2.0
//! Single-owner typed runtime dispatch and Metal PSO occupancy-floor gate for
//! composable Fast 8-bit attention graphs (`turbonax-attn` INT8 lane).
//!
//! Covers both served Fast 8-bit graphs:
//! - QSA NAX INT8 block scorer (`qsa_score_int8`, `NSG=4, K12_MODE=3, OUT_T=f16`)
//! - Per-row 128-wide INT8 index quantizer (`int8_row_quant`, `SG=8, D=128, DIVIDE=1`)

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("bf16_qsa_graphs.zig");

const op_contract = qs.op_contract;

pub const Int8RowQuantParams = graphs.Int8RowQuantParams;

pub const SIMD_WIDTH: u32 = 32;
pub const MAX_STATIC_TG_SRAM_BYTES: u32 = 16384;
pub const QSA_IDX_DIM: u32 = 128;
pub const QSA_HEAD_DIM: u32 = 256;

pub const GraphId = enum(u8) {
    int8_row_quant,
    int8_row_quant_d256,
};

pub const OccupancyContract = struct {
    required_tg_threads: u32,
    required_simdgroups: u32,
    max_static_tg_sram_bytes: u32,
};

pub const PsoMetrics = struct {
    max_total_threads_per_threadgroup: u32,
    thread_execution_width: u32,
    static_tg_memory_bytes: u32,
};

pub const CompiledPipeline = struct {
    pso: qs.Pipeline,
    metrics: PsoMetrics,
};

pub const DispatchResult = struct {
    graph_id: GraphId,
    grid: [3]u32,
    tg: [3]u32,
    metrics: PsoMetrics,
};

pub const OccupancyError = error{
    OccupancyFloorFailed,
    ThreadgroupSramExceeded,
};

pub const DispatchError = qs.Error || OccupancyError;

pub const Route = enum(u8) {
    metal = 0,
};

fn ceilDivPos(a: u32, b: u32) u32 {
    return ((a - 1) / b) + 1;
}

fn bufSlot(comptime root: fusion.tree.Root, comptime name: []const u8) u32 {
    return comptime blk: {
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        for (abi.buffers) |b| {
            if (std.mem.eql(u8, b.name, name)) break :blk b.index;
        }
        @compileError("unknown attn int8 buffer operand: " ++ name);
    };
}

fn paramsSlot(comptime root: fusion.tree.Root) u32 {
    return comptime blk: {
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        if (!abi.hasParamsBinding()) @compileError("graph elides params binding: " ++ root.id());
        break :blk abi.params_buffer_index;
    };
}

pub fn kernelBundle(graph_id: GraphId) qs.KernelBundle {
    return switch (graph_id) {
        .int8_row_quant => .{
            .fn_name_z = fusion_gen.int8_row_quant_metal_fn,
            .msl_source = fusion_gen.int8_row_quant_metal_msl,
            .math_mode = fusion_gen.int8_row_quant_metal_math_mode,
        },
        .int8_row_quant_d256 => .{
            .fn_name_z = fusion_gen.int8_row_quant_d256_metal_fn,
            .msl_source = fusion_gen.int8_row_quant_d256_metal_msl,
            .math_mode = fusion_gen.int8_row_quant_d256_metal_math_mode,
        },
    };
}

pub fn validatePsoOccupancy(metrics: PsoMetrics, contract: OccupancyContract) OccupancyError!void {
    if (contract.required_tg_threads == 0 or contract.required_simdgroups == 0) {
        return error.OccupancyFloorFailed;
    }
    if (metrics.thread_execution_width == 0) return error.OccupancyFloorFailed;
    if ((contract.required_tg_threads % metrics.thread_execution_width) != 0) {
        return error.OccupancyFloorFailed;
    }
    if ((contract.required_tg_threads / metrics.thread_execution_width) != contract.required_simdgroups) {
        return error.OccupancyFloorFailed;
    }
    if (metrics.max_total_threads_per_threadgroup < contract.required_tg_threads) {
        return error.OccupancyFloorFailed;
    }
    if (metrics.static_tg_memory_bytes > contract.max_static_tg_sram_bytes) {
        return error.ThreadgroupSramExceeded;
    }
}

pub fn staticSmemBytes(graph_id: GraphId) u32 {
    return switch (graph_id) {
        .int8_row_quant, .int8_row_quant_d256 => 0,
    };
}

pub fn psoMetrics(pso: qs.Pipeline, fallback_static_tg_bytes: u32) PsoMetrics {
    return .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = pso.staticThreadgroupMemoryLength() orelse fallback_static_tg_bytes,
    };
}

pub fn compileAndValidatePipeline(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    graph_id: GraphId,
    require_nax: bool,
    occupancy: OccupancyContract,
) (qs.Error || OccupancyError)!CompiledPipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (require_nax and !dev.info.supportsNax()) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, kernelBundle(graph_id));
    const metrics = psoMetrics(pso, staticSmemBytes(graph_id));
    try validatePsoOccupancy(metrics, occupancy);
    return .{ .pso = pso, .metrics = metrics };
}

// ── 1. Served QSA NAX INT8 Block Scorer (`QsaNaxScoreI8Core`, NSG=4, f16 out) ──

pub const Int8RowQuantBuffers = struct {
    src: qs.Tensor,
    q_out: qs.Tensor,
    s_out: qs.Tensor,
};

pub const Int8RowQuantArg = enum(u8) {
    src = 0,
    q_out = 1,
    s_out = 2,
};

pub const Int8RowQuantDims = struct {
    n_rows: u32,
};

fn int8RowQuantDims(
    facts: *const op_contract.Facts(Int8RowQuantArg),
    _: void,
) op_contract.Error!op_contract.Need(Int8RowQuantArg, Int8RowQuantDims) {
    const sf = facts.get(.src) orelse return error.InvalidShape;
    const qf = facts.get(.q_out) orelse return error.InvalidShape;
    if (sf.ndim < 2 or sf.ndim > 4 or qf.ndim != sf.ndim) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(sf.shape[sf.ndim - 1]) != QSA_IDX_DIM) return error.InvalidShape;
    var rows64: u64 = 1;
    for (0..sf.ndim - 1) |i| {
        const d = try op_contract.checkedPosDimU32(sf.shape[i]);
        if (try op_contract.checkedPosDimU32(qf.shape[i]) != d) return error.InvalidShape;
        rows64 = try op_contract.checkedMulU64(rows64, d);
    }
    if (try op_contract.checkedPosDimU32(qf.shape[qf.ndim - 1]) != QSA_IDX_DIM) return error.InvalidShape;
    if (rows64 > std.math.maxInt(u32)) return error.InvalidShape;
    const n_rows: u32 = @intCast(rows64);
    const elems = try op_contract.checkedMulU64(rows64, QSA_IDX_DIM);
    return .{
        .dims = .{ .n_rows = n_rows },
        .elems = .init(.{
            .src = elems,
            .q_out = elems,
            .s_out = rows64,
        }),
    };
}

pub const INT8_ROW_QUANT_CONTRACT: op_contract.OpContract(
    Int8RowQuantArg,
    Route,
    void,
    Int8RowQuantDims,
) = .{
    .args = .init(.{
        .src = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(2, 4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .q_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(2, 4), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .s_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(1, 3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.int8_row_quant_metal_fn} }),
    .dims = int8RowQuantDims,
};

pub fn encodeInt8RowQuant(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: Int8RowQuantBuffers,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(Int8RowQuantArg) = .init(.{
        .src = bufs.src.facts(),
        .q_out = bufs.q_out.facts(),
        .s_out = bufs.s_out.facts(),
    });
    const v = try op_contract.validate(&INT8_ROW_QUANT_CONTRACT, .metal, &facts, {});
    const compiled = try compileAndValidatePipeline(dev, cache, .int8_row_quant, false, .{
        .required_tg_threads = 8 * SIMD_WIDTH,
        .required_simdgroups = 8,
        .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_BYTES,
    });
    const params_val: Int8RowQuantParams = .{
        .n_rows = v.dims.n_rows,
    };
    const grid = [3]u32{ ceilDivPos(v.dims.n_rows, 8), 1, 1 };
    const tg = [3]u32{ 8 * SIMD_WIDTH, 1, 1 };
    const root = graphs.graph_int8_row_quant.single;
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, compiled.pso);
    try enc.setTensorReadOnly(bufs.src, comptime bufSlot(root, "src"));
    try enc.setTensor(bufs.q_out, comptime bufSlot(root, "q_out"));
    try enc.setTensor(bufs.s_out, comptime bufSlot(root, "s_out"));
    try enc.setValue(Int8RowQuantParams, &params_val, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .graph_id = .int8_row_quant, .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

fn int8RowQuantD256Dims(
    facts: *const op_contract.Facts(Int8RowQuantArg),
    _: void,
) op_contract.Error!op_contract.Need(Int8RowQuantArg, Int8RowQuantDims) {
    const sf = facts.get(.src) orelse return error.InvalidShape;
    const qf = facts.get(.q_out) orelse return error.InvalidShape;
    if (sf.ndim != qf.ndim or sf.ndim < 2) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(sf.shape[sf.ndim - 1]) != QSA_HEAD_DIM) return error.InvalidShape;
    var rows64: u64 = 1;
    for (0..sf.ndim - 1) |i| {
        const d = try op_contract.checkedPosDimU32(sf.shape[i]);
        if (try op_contract.checkedPosDimU32(qf.shape[i]) != d) return error.InvalidShape;
        rows64 = try op_contract.checkedMulU64(rows64, d);
    }
    if (try op_contract.checkedPosDimU32(qf.shape[qf.ndim - 1]) != QSA_HEAD_DIM) return error.InvalidShape;
    if (rows64 > std.math.maxInt(u32)) return error.InvalidShape;
    const n_rows: u32 = @intCast(rows64);
    const elems = try op_contract.checkedMulU64(rows64, QSA_HEAD_DIM);
    return .{
        .dims = .{ .n_rows = n_rows },
        .elems = .init(.{
            .src = elems,
            .q_out = elems,
            .s_out = rows64,
        }),
    };
}

pub const INT8_ROW_QUANT_D256_CONTRACT: op_contract.OpContract(
    Int8RowQuantArg,
    Route,
    void,
    Int8RowQuantDims,
) = .{
    .args = .init(.{
        .src = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(2, 4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .q_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(2, 4), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .s_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(1, 3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.int8_row_quant_d256_metal_fn} }),
    .dims = int8RowQuantD256Dims,
};

pub fn encodeInt8RowQuantD256(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: Int8RowQuantBuffers,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(Int8RowQuantArg) = .init(.{
        .src = bufs.src.facts(),
        .q_out = bufs.q_out.facts(),
        .s_out = bufs.s_out.facts(),
    });
    const v = try op_contract.validate(&INT8_ROW_QUANT_D256_CONTRACT, .metal, &facts, {});
    const compiled = try compileAndValidatePipeline(dev, cache, .int8_row_quant_d256, false, .{
        .required_tg_threads = 8 * SIMD_WIDTH,
        .required_simdgroups = 8,
        .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_BYTES,
    });
    const params_val: Int8RowQuantParams = .{
        .n_rows = v.dims.n_rows,
    };
    const grid = [3]u32{ ceilDivPos(v.dims.n_rows, 8), 1, 1 };
    const tg = [3]u32{ 8 * SIMD_WIDTH, 1, 1 };
    const root = graphs.graph_int8_row_quant_d256.single;
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, compiled.pso);
    try enc.setTensorReadOnly(bufs.src, comptime bufSlot(root, "src"));
    try enc.setTensor(bufs.q_out, comptime bufSlot(root, "q_out"));
    try enc.setTensor(bufs.s_out, comptime bufSlot(root, "s_out"));
    try enc.setValue(Int8RowQuantParams, &params_val, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .graph_id = .int8_row_quant_d256, .grid = grid, .tg = tg, .metrics = compiled.metrics };
}


comptime {
    @setEvalBranchQuota(20_000);
    op_contract.assertValidDecl(&INT8_ROW_QUANT_CONTRACT);
    op_contract.assertValidDecl(&INT8_ROW_QUANT_D256_CONTRACT);
}

test "qsa int8_row_quant: occupancy gate" {
    try validatePsoOccupancy(
        .{ .max_total_threads_per_threadgroup = 1024, .thread_execution_width = 32, .static_tg_memory_bytes = 16384 },
        .{ .required_tg_threads = 4 * SIMD_WIDTH, .required_simdgroups = 4, .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_BYTES },
    );
    try std.testing.expectError(
        error.ThreadgroupSramExceeded,
        validatePsoOccupancy(
            .{ .max_total_threads_per_threadgroup = 1024, .thread_execution_width = 32, .static_tg_memory_bytes = 16385 },
            .{ .required_tg_threads = 4 * SIMD_WIDTH, .required_simdgroups = 4, .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_BYTES },
        ),
    );

    var dummy: u8 = 0;
    const occ: OccupancyContract = .{ .required_tg_threads = 8 * SIMD_WIDTH, .required_simdgroups = 8, .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_BYTES };
    const pso_ok: qs.Pipeline = .{ .vt = undefined, .raw = @ptrCast(&dummy), .max_tg_threads = 1024, .simd_width = 32, .static_tg_memory_bytes = 256, .math_mode = .mlx_safe };
    const m_ok = psoMetrics(pso_ok, 0);
    try std.testing.expectEqual(@as(u32, 256), m_ok.static_tg_memory_bytes);
    try validatePsoOccupancy(m_ok, occ);

    const pso_over: qs.Pipeline = .{ .vt = undefined, .raw = @ptrCast(&dummy), .max_tg_threads = 1024, .simd_width = 32, .static_tg_memory_bytes = 16385, .math_mode = .mlx_safe };
    try std.testing.expectError(error.ThreadgroupSramExceeded, validatePsoOccupancy(psoMetrics(pso_over, 0), occ));

    const pso_plugin: qs.Pipeline = .{ .vt = undefined, .raw = @ptrCast(&dummy), .max_tg_threads = 1024, .simd_width = 32, .static_tg_memory_bytes = null, .math_mode = .mlx_safe };
    const m_plugin = psoMetrics(pso_plugin, 0);
    try std.testing.expectEqual(@as(u32, 0), m_plugin.static_tg_memory_bytes);
    try validatePsoOccupancy(m_plugin, occ);
    try std.testing.expectError(error.ThreadgroupSramExceeded, validatePsoOccupancy(psoMetrics(pso_plugin, 16385), occ));
}
