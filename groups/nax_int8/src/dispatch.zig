// SPDX-License-Identifier: Apache-2.0
//! Single-owner typed runtime dispatch and Metal PSO occupancy-floor gate for
//! composable Apple Metal 4.0 Fast 8-bit NAX graphs (`turbonax-nax-int8`).
//!
//! Covers:
//! - Dense & narrow INT8 NAX (`NaxMatmulCore`, 11 graphs)
//! - Wave-31B 0-ULP ping-pong `x_smem` Decode GEMV (`NaxInt8GemvCore`, 7 graphs)
//! - Composable MoE Grouped-GEMM + weighted scatter-add (`NaxInt8MoeCore`, 8 graphs)
//!
//! All dispatches validate shapes, dtypes, row-contiguity, extent, and aliasing via
//! Quicksilver's `op_contract` (CBC memory ready; zero internal GPU allocations).

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");

const op_contract = qs.op_contract;

pub const NaxInt8GemmParams = graphs.NaxInt8GemmParams;
pub const NaxInt8MoeParams = graphs.NaxInt8MoeParams;

pub const SIMD_WIDTH: u32 = 32;
pub const MAX_STATIC_TG_SRAM_BYTES: u32 = 16384;

pub const WeightFormat = enum(u8) {
    i8_b256f,
    i8_br,
    hint4l_g16,
    hint4m_g32,
    hint8_packed,
    gguf_q8_0,
    mxfp4_int8,
};

pub const EpilogueKind = enum(u8) {
    none,
    residual_add,
    bias_add,
};

pub const MoeEpilogueKind = enum(u8) {
    grouped_bf16,
    weighted_scatter_f32,
    det_i32_scatter,
    det5_scatter,
};

pub const CoreKind = enum(u8) {
    dense_bm64,
    narrow_m16_bn64,
    narrow_m16_bn32,
};

pub const PsoMetrics = struct {
    max_total_threads_per_threadgroup: u32,
    thread_execution_width: u32,
    static_tg_memory_bytes: u32,
};

pub const OccupancyContract = struct {
    required_tg_threads: u32,
    required_simdgroups: u32,
    max_static_tg_sram_bytes: u32,
};

pub const OccupancyError = error{
    OccupancyFloorFailed,
    ThreadgroupSramExceeded,
};

pub const SelectError = error{
    UnsupportedComposition,
};

pub const DispatchError = qs.Error || SelectError || OccupancyError;

pub const Int8ActSpec = struct {
    x_q: qs.Tensor,
    x_scales: qs.Tensor,
};

pub const Int8B256Weight = struct {
    w_q: qs.Tensor,
    w_s: qs.Tensor,
};

pub const Hint4Weight = struct {
    w_packed: qs.Tensor,
    mscales: qs.Tensor,
    w_s: qs.Tensor,
};

pub const PackedBlockWeight = struct {
    w_packed: qs.Tensor,
};

pub const WeightSpec = union(WeightFormat) {
    i8_b256f: Int8B256Weight,
    i8_br: Int8B256Weight,
    hint4l_g16: Hint4Weight,
    hint4m_g32: Hint4Weight,
    hint8_packed: PackedBlockWeight,
    gguf_q8_0: PackedBlockWeight,
    mxfp4_int8: PackedBlockWeight,

    pub fn format(self: WeightSpec) WeightFormat {
        return std.meta.activeTag(self);
    }
};

pub const EpilogueSpec = union(EpilogueKind) {
    none: void,
    residual_add: qs.Tensor,
    bias_add: qs.Tensor,

    pub fn kind(self: EpilogueSpec) EpilogueKind {
        return std.meta.activeTag(self);
    }
};

pub const MoeRoutingSpec = struct {
    expert_offsets: qs.Tensor,
    token_indices: qs.Tensor,
};

pub const MoeScatterSpec = struct {
    scatter_indices: qs.Tensor,
    route_weights: qs.Tensor,
};

pub const MoeDetI32ScatterSpec = struct {
    scatter_indices: qs.Tensor,
    route_weights: qs.Tensor,
    y_hi: qs.Tensor,
    y_ovf: qs.Tensor,
    y_row_ovf: qs.Tensor,
};

pub const MoeDet5ScatterSpec = struct {
    scatter_indices: qs.Tensor,
    route_weights: qs.Tensor,
    ovf_idx: qs.Tensor, // [262144] u32
    ovf_val: qs.Tensor, // [262144] i32
    ovf_cnt: qs.Tensor, // [1] u32
};

pub const MoeEpilogueSpec = union(MoeEpilogueKind) {
    grouped_bf16: void,
    weighted_scatter_f32: MoeScatterSpec,
    det_i32_scatter: MoeDetI32ScatterSpec,
    det5_scatter: MoeDet5ScatterSpec,

    pub fn kind(self: MoeEpilogueSpec) MoeEpilogueKind {
        return std.meta.activeTag(self);
    }
};

pub const DispatchResult = struct {
    grid: [3]u32,
    tg: [3]u32,
    metrics: PsoMetrics,
};

pub fn psoMetrics(pso: qs.Pipeline) PsoMetrics {
    return .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = 0,
    };
}

pub fn validatePsoOccupancy(metrics: PsoMetrics, contract: OccupancyContract) OccupancyError!void {
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < contract.required_tg_threads) return error.OccupancyFloorFailed;
    if (metrics.static_tg_memory_bytes > contract.max_static_tg_sram_bytes) return error.ThreadgroupSramExceeded;
}

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

fn bufSlot(comptime root: fusion.tree.Root, comptime name: []const u8) u32 {
    return comptime optBufSlot(root, name) orelse @compileError("missing buffer slot: " ++ name);
}

fn optBufSlot(comptime root: fusion.tree.Root, comptime name: []const u8) ?u32 {
    return comptime blk: {
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        for (abi.buffers) |b| {
            if (std.mem.eql(u8, b.name, name)) break :blk b.index;
        }
        break :blk null;
    };
}

fn paramsSlot(comptime root: fusion.tree.Root) u32 {
    return comptime fusion.params.deriveRootAbiLayout(root, .metal).params_buffer_index;
}

fn compileAndValidate(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    bundle: qs.KernelBundle,
    nsg: u32,
) (qs.Error || OccupancyError)!struct { pso: qs.Pipeline, metrics: PsoMetrics } {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics = psoMetrics(pso);
    try validatePsoOccupancy(metrics, .{
        .required_tg_threads = nsg * SIMD_WIDTH,
        .required_simdgroups = nsg,
        .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_BYTES,
    });
    return .{ .pso = pso, .metrics = metrics };
}

// ── Shared op_contract Validation ────────────────────────────────────────────

pub const Arg = enum(u8) {
    x_in = 0,
    x_s = 1,
    w0 = 2,
    w1 = 3,
    w2 = 4,
    epi = 5,
    y_out = 6,
};

pub const Route = enum(u8) { metal = 0 };

pub const DenseScalars = struct {
    weight_format: WeightFormat,
    epilogue: EpilogueKind,
    is_gemv: bool,
};

pub const DenseDims = struct {
    m: u32,
    n: u32,
    k: u32,
};

fn validateDenseDims(facts: *const op_contract.Facts(Arg), sc: DenseScalars) op_contract.Error!op_contract.Need(Arg, DenseDims) {
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;
    const w0f = facts.get(.w0) orelse return error.InvalidShape;
    if (xf.ndim != 2 or yf.ndim != 2) return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const ym = try op_contract.checkedPosDimU32(yf.shape[0]);
    const n = try op_contract.checkedPosDimU32(yf.shape[1]);
    if (ym != m) return error.InvalidShape;

    if (sc.is_gemv) {
        if (xf.dtype != .bfloat16) return error.InvalidDType;
    } else {
        if (xf.dtype != .int8) return error.InvalidDType;
    }

    const fg: u32 = switch (sc.weight_format) {
        .gguf_q8_0, .mxfp4_int8 => 32,
        else => 256,
    };
    if ((k % fg) != 0) return error.InvalidShape;
    const nb: u64 = k / fg;
    const m64: u64 = m;
    const n64: u64 = n;
    const k64: u64 = k;

    var xs_elems: u64 = 0;
    if (!sc.is_gemv) {
        const xsf = facts.get(.x_s) orelse return error.InvalidShape;
        if (xsf.dtype != .float32) return error.InvalidDType;
        xs_elems = try op_contract.checkedMulU64(m64, nb);
    }

    var w0_elems: u64 = 0;
    var w1_elems: u64 = 0;
    var w2_elems: u64 = 0;
    switch (sc.weight_format) {
        .i8_b256f => {
            if (w0f.dtype != .int8) return error.InvalidDType;
            w0_elems = try op_contract.checkedMulU64(n64, k64);
            const w1f = facts.get(.w1) orelse return error.InvalidShape;
            if (w1f.dtype != .float32) return error.InvalidDType;
            w1_elems = try op_contract.checkedMulU64(nb, n64);
        },
        .i8_br => {
            if (w0f.dtype != .int8) return error.InvalidDType;
            w0_elems = try op_contract.checkedMulU64(n64, k64);
            const w1f = facts.get(.w1) orelse return error.InvalidShape;
            if (w1f.dtype != .float32) return error.InvalidDType;
            w1_elems = n64;
        },
        .hint4l_g16, .hint4m_g32 => {
            if (w0f.dtype != .uint8) return error.InvalidDType;
            w0_elems = try op_contract.checkedMulU64(n64, k64 / 2);
            const w1f = facts.get(.w1) orelse return error.InvalidShape;
            const want_ms_dt: qs.DType = if (sc.weight_format == .hint4l_g16) .uint64 else .uint32;
            if (w1f.dtype != want_ms_dt) return error.InvalidDType;
            w1_elems = try op_contract.checkedMulU64(n64, nb);
            const w2f = facts.get(.w2) orelse return error.InvalidShape;
            if (w2f.dtype != .float32) return error.InvalidDType;
            w2_elems = try op_contract.checkedMulU64(nb, n64);
        },
        .hint8_packed => {
            if (w0f.dtype != .uint8) return error.InvalidDType;
            w0_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(n64, nb), 260);
        },
        .gguf_q8_0 => {
            if (w0f.dtype != .uint8) return error.InvalidDType;
            w0_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(n64, nb), 34);
        },
        .mxfp4_int8 => {
            if (w0f.dtype != .uint8) return error.InvalidDType;
            w0_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(n64, nb), 17);
        },
    }

    var epi_elems: u64 = 0;
    switch (sc.epilogue) {
        .none => {},
        .residual_add => {
            const ef = facts.get(.epi) orelse return error.InvalidShape;
            if (ef.dtype != .bfloat16) return error.InvalidDType;
            epi_elems = try op_contract.checkedMulU64(m64, n64);
        },
        .bias_add => {
            const ef = facts.get(.epi) orelse return error.InvalidShape;
            if (ef.dtype != .bfloat16) return error.InvalidDType;
            epi_elems = n64;
        },
    }

    return .{
        .dims = .{ .m = m, .n = n, .k = k },
        .elems = .init(.{
            .x_in = try op_contract.checkedMulU64(m64, k64),
            .x_s = xs_elems,
            .w0 = w0_elems,
            .w1 = w1_elems,
            .w2 = w2_elems,
            .epi = epi_elems,
            .y_out = try op_contract.checkedMulU64(m64, n64),
        }),
    };
}

const SHARED_ARGS: std.enums.EnumArray(Arg, op_contract.ArgContract(Route)) = .init(.{
    .x_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.fromSlice(&.{ .int8, .bfloat16 }), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    .x_s = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    .w0 = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.fromSlice(&.{ .int8, .uint8 }), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    .w1 = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.fromSlice(&.{ .float32, .uint32, .uint64 }), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    .w2 = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    .epi = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    .y_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
});

fn denseContract(comptime sym: [:0]const u8) op_contract.OpContract(Arg, Route, DenseScalars, DenseDims) {
    return .{
        .args = SHARED_ARGS,
        .kernels = .init(.{ .metal = &.{sym} }),
        .dims = validateDenseDims,
    };
}

fn encodeMatmulCommon(
    comptime g: fusion.tree.Graph,
    comptime bundle: qs.KernelBundle,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    x_in: qs.Tensor,
    x_s: ?qs.Tensor,
    weight: WeightSpec,
    epilogue: EpilogueSpec,
    y_out: qs.Tensor,
    is_gemv: bool,
) DispatchError!DispatchResult {
    const root = g.single;
    const tc_bm: u32 = switch (root) {
        .matmul => |m| @as(u32, m.tile_config.bm),
        .gemv => 1,
        else => unreachable,
    };
    const tc_bn: u32 = switch (root) {
        .matmul => |m| @as(u32, m.tile_config.bn),
        .gemv => if (weight.format() == .mxfp4_int8) 64 else 8,
        else => unreachable,
    };
    const tc_nsg: u32 = switch (root) {
        .matmul => |m| @as(u32, m.tile_config.nsg),
        .gemv => 4,
        else => unreachable,
    };
    const tc_swz: u8 = switch (root) {
        .matmul => |m| m.tile_config.swz,
        .gemv => 0,
        else => unreachable,
    };

    var w0: qs.Tensor = undefined;
    var w1: ?qs.Tensor = null;
    var w2: ?qs.Tensor = null;
    switch (weight) {
        .i8_b256f, .i8_br => |w| {
            w0 = w.w_q;
            w1 = w.w_s;
        },
        .hint4l_g16, .hint4m_g32 => |w| {
            w0 = w.w_packed;
            w1 = w.mscales;
            w2 = w.w_s;
        },
        .hint8_packed, .gguf_q8_0, .mxfp4_int8 => |w| {
            w0 = w.w_packed;
        },
    }
    const epi_t: ?qs.Tensor = switch (epilogue) {
        .none => null,
        .residual_add, .bias_add => |t| t,
    };

    const facts: op_contract.Facts(Arg) = .init(.{
        .x_in = x_in.facts(),
        .x_s = if (x_s) |t| t.facts() else null,
        .w0 = w0.facts(),
        .w1 = if (w1) |t| t.facts() else null,
        .w2 = if (w2) |t| t.facts() else null,
        .epi = if (epi_t) |t| t.facts() else null,
        .y_out = y_out.facts(),
    });
    const ct = comptime denseContract(bundle.fn_name_z);
    const v = try op_contract.validate(&ct, .metal, &facts, .{
        .weight_format = weight.format(),
        .epilogue = epilogue.kind(),
        .is_gemv = is_gemv,
    });

    const compiled = try compileAndValidate(dev, cache, bundle, tc_nsg);
    const p: NaxInt8GemmParams = .{ .m_dim = v.dims.m, .n_dim = v.dims.n, .k_dim = v.dims.k };
    const tm = ceilDiv(v.dims.m, tc_bm);
    const tn = ceilDiv(v.dims.n, tc_bn);
    const grid: [3]u32 = if (is_gemv)
        .{ tn, 1, 1 }
    else if (tc_swz > 0 or tc_bm == 16)
        .{ tm * tn, 1, 1 }
    else
        .{ tn, tm, 1 };
    const tg: [3]u32 = .{ tc_nsg * SIMD_WIDTH, 1, 1 };

    try enc.bindPipeline(v.ticket(), compiled.pso);
    try enc.setTensorReadOnly(x_in, comptime bufSlot(root, "x_in"));
    if (comptime optBufSlot(root, "x_scale")) |slot| {
        if (x_s) |t| try enc.setTensorReadOnly(t, slot);
    } else if (comptime optBufSlot(root, "x_s")) |slot| {
        if (x_s) |t| try enc.setTensorReadOnly(t, slot);
    }
    switch (weight) {
        .i8_b256f, .i8_br => |w| {
            if (comptime optBufSlot(root, "w_q")) |slot| try enc.setTensorReadOnly(w.w_q, slot);
            if (comptime optBufSlot(root, "w_s")) |slot| try enc.setTensorReadOnly(w.w_s, slot);
        },
        .hint4l_g16, .hint4m_g32 => |w| {
            if (comptime optBufSlot(root, "w_packed")) |slot| try enc.setTensorReadOnly(w.w_packed, slot);
            if (comptime optBufSlot(root, "mscales")) |slot| try enc.setTensorReadOnly(w.mscales, slot);
            if (comptime optBufSlot(root, "w_s")) |slot| try enc.setTensorReadOnly(w.w_s, slot);
        },
        .hint8_packed, .gguf_q8_0, .mxfp4_int8 => |w| {
            if (comptime optBufSlot(root, "w_packed")) |slot| try enc.setTensorReadOnly(w.w_packed, slot);
        },
    }
    switch (epilogue) {
        .none => {},
        .residual_add => |t| {
            if (comptime optBufSlot(root, "residual")) |slot| try enc.setTensorReadOnly(t, slot);
        },
        .bias_add => |t| {
            if (comptime optBufSlot(root, "bias")) |slot| try enc.setTensorReadOnly(t, slot);
        },
    }
    try enc.setTensor(y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(NaxInt8GemmParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

/// Dispatch any supported dense or narrow INT8 NAX composable graph.
pub fn encodeDense(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    core: CoreKind,
    act: Int8ActSpec,
    weight: WeightSpec,
    epilogue: EpilogueSpec,
    y_out: qs.Tensor,
) DispatchError!DispatchResult {
    switch (core) {
        .dense_bm64 => switch (weight.format()) {
            .i8_b256f => switch (epilogue.kind()) {
                .none => return encodeMatmulCommon(graphs.graph_nax_int8_gemm_i8_b256f_bf16, .{ .fn_name_z = fusion_gen.nax_int8_gemm_i8_b256f_bf16_metal_fn, .msl_source = fusion_gen.nax_int8_gemm_i8_b256f_bf16_metal_msl, .math_mode = fusion_gen.nax_int8_gemm_i8_b256f_bf16_metal_math_mode }, dev, cache, enc, act.x_q, act.x_scales, weight, epilogue, y_out, false),
                .bias_add => return encodeMatmulCommon(graphs.graph_nax_int8_gemm_b256f_bias_bf16, .{ .fn_name_z = fusion_gen.nax_int8_gemm_b256f_bias_bf16_metal_fn, .msl_source = fusion_gen.nax_int8_gemm_b256f_bias_bf16_metal_msl, .math_mode = fusion_gen.nax_int8_gemm_b256f_bias_bf16_metal_math_mode }, dev, cache, enc, act.x_q, act.x_scales, weight, epilogue, y_out, false),
                .residual_add => return error.UnsupportedComposition,
            },
            .i8_br => if (epilogue.kind() == .none)
                return encodeMatmulCommon(graphs.graph_nax_int8_gemm_i8_br_bf16, .{ .fn_name_z = fusion_gen.nax_int8_gemm_i8_br_bf16_metal_fn, .msl_source = fusion_gen.nax_int8_gemm_i8_br_bf16_metal_msl, .math_mode = fusion_gen.nax_int8_gemm_i8_br_bf16_metal_math_mode }, dev, cache, enc, act.x_q, act.x_scales, weight, epilogue, y_out, false)
            else
                return error.UnsupportedComposition,
            .hint4l_g16 => switch (epilogue.kind()) {
                .none => return encodeMatmulCommon(graphs.graph_nax_int8_gemm_hint4l_g16_bf16, .{ .fn_name_z = fusion_gen.nax_int8_gemm_hint4l_g16_bf16_metal_fn, .msl_source = fusion_gen.nax_int8_gemm_hint4l_g16_bf16_metal_msl, .math_mode = fusion_gen.nax_int8_gemm_hint4l_g16_bf16_metal_math_mode }, dev, cache, enc, act.x_q, act.x_scales, weight, epilogue, y_out, false),
                .residual_add => return encodeMatmulCommon(graphs.graph_nax_int8_gemm_hint4l_g16_residual_bf16, .{ .fn_name_z = fusion_gen.nax_int8_gemm_hint4l_g16_residual_bf16_metal_fn, .msl_source = fusion_gen.nax_int8_gemm_hint4l_g16_residual_bf16_metal_msl, .math_mode = fusion_gen.nax_int8_gemm_hint4l_g16_residual_bf16_metal_math_mode }, dev, cache, enc, act.x_q, act.x_scales, weight, epilogue, y_out, false),
                .bias_add => return error.UnsupportedComposition,
            },
            .hint4m_g32 => if (epilogue.kind() == .none)
                return encodeMatmulCommon(graphs.graph_nax_int8_gemm_hint4m_g32_bf16, .{ .fn_name_z = fusion_gen.nax_int8_gemm_hint4m_g32_bf16_metal_fn, .msl_source = fusion_gen.nax_int8_gemm_hint4m_g32_bf16_metal_msl, .math_mode = fusion_gen.nax_int8_gemm_hint4m_g32_bf16_metal_math_mode }, dev, cache, enc, act.x_q, act.x_scales, weight, epilogue, y_out, false)
            else
                return error.UnsupportedComposition,
            .hint8_packed => if (epilogue.kind() == .none)
                return encodeMatmulCommon(graphs.graph_nax_int8_gemm_hint8_packed_bf16, .{ .fn_name_z = fusion_gen.nax_int8_gemm_hint8_packed_bf16_metal_fn, .msl_source = fusion_gen.nax_int8_gemm_hint8_packed_bf16_metal_msl, .math_mode = fusion_gen.nax_int8_gemm_hint8_packed_bf16_metal_math_mode }, dev, cache, enc, act.x_q, act.x_scales, weight, epilogue, y_out, false)
            else
                return error.UnsupportedComposition,
            .gguf_q8_0 => if (epilogue.kind() == .none)
                return encodeMatmulCommon(graphs.graph_nax_int8_gemm_q8_0_bf16, .{ .fn_name_z = fusion_gen.nax_int8_gemm_q8_0_bf16_metal_fn, .msl_source = fusion_gen.nax_int8_gemm_q8_0_bf16_metal_msl, .math_mode = fusion_gen.nax_int8_gemm_q8_0_bf16_metal_math_mode }, dev, cache, enc, act.x_q, act.x_scales, weight, epilogue, y_out, false)
            else
                return error.UnsupportedComposition,
            .mxfp4_int8 => if (epilogue.kind() == .none)
                return encodeMatmulCommon(graphs.graph_nax_int8_gemm_mxfp4_bf16, .{ .fn_name_z = fusion_gen.nax_int8_gemm_mxfp4_bf16_metal_fn, .msl_source = fusion_gen.nax_int8_gemm_mxfp4_bf16_metal_msl, .math_mode = fusion_gen.nax_int8_gemm_mxfp4_bf16_metal_math_mode }, dev, cache, enc, act.x_q, act.x_scales, weight, epilogue, y_out, false)
            else
                return error.UnsupportedComposition,
        },
        .narrow_m16_bn64 => if (weight.format() == .i8_b256f and epilogue.kind() == .none)
            return encodeMatmulCommon(graphs.graph_nax_int8_narrow_m16_bn64_bf16, .{ .fn_name_z = fusion_gen.nax_int8_narrow_m16_bn64_bf16_metal_fn, .msl_source = fusion_gen.nax_int8_narrow_m16_bn64_bf16_metal_msl, .math_mode = fusion_gen.nax_int8_narrow_m16_bn64_bf16_metal_math_mode }, dev, cache, enc, act.x_q, act.x_scales, weight, epilogue, y_out, false)
        else
            return error.UnsupportedComposition,
        .narrow_m16_bn32 => if (weight.format() == .i8_b256f and epilogue.kind() == .none)
            return encodeMatmulCommon(graphs.graph_nax_int8_narrow_m16_bn32_bf16, .{ .fn_name_z = fusion_gen.nax_int8_narrow_m16_bn32_bf16_metal_fn, .msl_source = fusion_gen.nax_int8_narrow_m16_bn32_bf16_metal_msl, .math_mode = fusion_gen.nax_int8_narrow_m16_bn32_bf16_metal_math_mode }, dev, cache, enc, act.x_q, act.x_scales, weight, epilogue, y_out, false)
        else
            return error.UnsupportedComposition,
    }
}

/// Dispatch Wave-31B 0-ULP ping-pong `x_smem` Decode GEMV (`M = 1` or `M <= 4`) over pre-rotated BF16 activations.
pub fn encodeGemv(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    x_rot_bf16: qs.Tensor,
    weight: WeightSpec,
    epilogue: EpilogueSpec,
    y_out: qs.Tensor,
) DispatchError!DispatchResult {
    const m_rows = x_rot_bf16.shape[0];
    if (m_rows <= 0 or m_rows > 4) return error.InvalidShape;
    switch (weight.format()) {
        .i8_b256f => {
            if (epilogue.kind() != .none) return error.UnsupportedComposition;
            if (m_rows == 1) {
                return encodeMatmulCommon(graphs.graph_nax_int8_gemv_i8_b256f_m1_bf16, .{ .fn_name_z = fusion_gen.nax_int8_gemv_i8_b256f_m1_bf16_metal_fn, .msl_source = fusion_gen.nax_int8_gemv_i8_b256f_m1_bf16_metal_msl, .math_mode = fusion_gen.nax_int8_gemv_i8_b256f_m1_bf16_metal_math_mode }, dev, cache, enc, x_rot_bf16, null, weight, epilogue, y_out, true);
            }
            return encodeMatmulCommon(graphs.graph_nax_int8_gemv_i8_b256f_m4_bf16, .{ .fn_name_z = fusion_gen.nax_int8_gemv_i8_b256f_m4_bf16_metal_fn, .msl_source = fusion_gen.nax_int8_gemv_i8_b256f_m4_bf16_metal_msl, .math_mode = fusion_gen.nax_int8_gemv_i8_b256f_m4_bf16_metal_math_mode }, dev, cache, enc, x_rot_bf16, null, weight, epilogue, y_out, true);
        },
        .hint8_packed => {
            if (epilogue.kind() != .none or m_rows != 1) return error.UnsupportedComposition;
            return encodeMatmulCommon(graphs.graph_nax_int8_gemv_hint8_packed_m1_bf16, .{ .fn_name_z = fusion_gen.nax_int8_gemv_hint8_packed_m1_bf16_metal_fn, .msl_source = fusion_gen.nax_int8_gemv_hint8_packed_m1_bf16_metal_msl, .math_mode = fusion_gen.nax_int8_gemv_hint8_packed_m1_bf16_metal_math_mode }, dev, cache, enc, x_rot_bf16, null, weight, epilogue, y_out, true);
        },
        .hint4l_g16 => {
            if (m_rows != 1) return error.UnsupportedComposition;
            switch (epilogue.kind()) {
                .none => return encodeMatmulCommon(graphs.graph_nax_int8_gemv_hint4l_g16_m1_bf16, .{ .fn_name_z = fusion_gen.nax_int8_gemv_hint4l_g16_m1_bf16_metal_fn, .msl_source = fusion_gen.nax_int8_gemv_hint4l_g16_m1_bf16_metal_msl, .math_mode = fusion_gen.nax_int8_gemv_hint4l_g16_m1_bf16_metal_math_mode }, dev, cache, enc, x_rot_bf16, null, weight, epilogue, y_out, true),
                .residual_add => return encodeMatmulCommon(graphs.graph_nax_int8_gemv_hint4l_g16_m1_residual_bf16, .{ .fn_name_z = fusion_gen.nax_int8_gemv_hint4l_g16_m1_residual_bf16_metal_fn, .msl_source = fusion_gen.nax_int8_gemv_hint4l_g16_m1_residual_bf16_metal_msl, .math_mode = fusion_gen.nax_int8_gemv_hint4l_g16_m1_residual_bf16_metal_math_mode }, dev, cache, enc, x_rot_bf16, null, weight, epilogue, y_out, true),
                .bias_add => return error.UnsupportedComposition,
            }
        },
        .hint4m_g32 => {
            if (epilogue.kind() != .none or m_rows != 1) return error.UnsupportedComposition;
            return encodeMatmulCommon(graphs.graph_nax_int8_gemv_hint4m_g32_m1_bf16, .{ .fn_name_z = fusion_gen.nax_int8_gemv_hint4m_g32_m1_bf16_metal_fn, .msl_source = fusion_gen.nax_int8_gemv_hint4m_g32_m1_bf16_metal_msl, .math_mode = fusion_gen.nax_int8_gemv_hint4m_g32_m1_bf16_metal_math_mode }, dev, cache, enc, x_rot_bf16, null, weight, epilogue, y_out, true);
        },
        .mxfp4_int8 => {
            if (epilogue.kind() != .none or m_rows != 1) return error.UnsupportedComposition;
            return encodeMatmulCommon(graphs.graph_nax_int8_gemv_mxfp4_m1_bf16, .{ .fn_name_z = fusion_gen.nax_int8_gemv_mxfp4_m1_bf16_metal_fn, .msl_source = fusion_gen.nax_int8_gemv_mxfp4_m1_bf16_metal_msl, .math_mode = fusion_gen.nax_int8_gemv_mxfp4_m1_bf16_metal_math_mode }, dev, cache, enc, x_rot_bf16, null, weight, epilogue, y_out, true);
        },
        else => return error.UnsupportedComposition,
    }
}

// ── Composable MoE Grouped-GEMM Dispatch ─────────────────────────────────────

pub const MoeArg = enum(u8) {
    expert_offsets = 0,
    token_indices = 1,
    x_in = 2,
    x_s = 3,
    w0 = 4,
    w1 = 5,
    w2 = 6,
    scatter_indices = 7,
    route_weights = 8,
    y_out = 9,
    y_hi = 10,
    y_ovf = 11,
    y_row_ovf = 12,
    ovf_idx = 13,
    ovf_val = 14,
    ovf_cnt = 15,
};

pub const MoeScalars = struct {
    weight_format: WeightFormat,
    epilogue: MoeEpilogueKind,
    max_m_tiles_per_expert: u32,
};

pub const MoeDims = struct {
    num_experts: u32,
    num_tokens: u32,
    total_assignments: u32,
    n: u32,
    k: u32,
    max_m_tiles_per_expert: u32,
};

fn validateMoeDims(facts: *const op_contract.Facts(MoeArg), sc: MoeScalars) op_contract.Error!op_contract.Need(MoeArg, MoeDims) {
    if (sc.max_m_tiles_per_expert == 0) return error.InvalidShape;
    const off_f = facts.get(.expert_offsets) orelse return error.InvalidShape;
    const tok_f = facts.get(.token_indices) orelse return error.InvalidShape;
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const xsf = facts.get(.x_s) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;
    const w0f = facts.get(.w0) orelse return error.InvalidShape;
    if (off_f.ndim != 1 or tok_f.ndim != 1 or xf.ndim != 2 or yf.ndim != 2) return error.InvalidShape;
    const off_len = try op_contract.checkedPosDimU32(off_f.shape[0]);
    if (off_len < 2) return error.InvalidShape;
    const num_experts = off_len - 1;
    const total_assignments = try op_contract.checkedPosDimU32(tok_f.shape[0]);
    const num_tokens = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const y_rows = try op_contract.checkedPosDimU32(yf.shape[0]);
    const n = try op_contract.checkedPosDimU32(yf.shape[1]);
    switch (sc.epilogue) {
        .grouped_bf16 => {
            if (yf.dtype != .bfloat16 or y_rows != total_assignments) return error.InvalidShape;
        },
        .weighted_scatter_f32 => {
            if (yf.dtype != .float32 or y_rows != num_tokens) return error.InvalidShape;
        },
        .det_i32_scatter => {
            if (yf.dtype != .int32 or y_rows != num_tokens) return error.InvalidShape;
            const yhf = facts.get(.y_hi) orelse return error.InvalidShape;
            const yof = facts.get(.y_ovf) orelse return error.InvalidShape;
            const yrf = facts.get(.y_row_ovf) orelse return error.InvalidShape;
            if (yhf.ndim != 2 or yhf.shape[0] != num_tokens or yhf.shape[1] != n) return error.InvalidShape;
            if (yof.shape[0] < 1) return error.InvalidShape;
            if (yrf.shape[0] < ceilDiv(num_tokens, 32)) return error.InvalidShape;
        },
        .det5_scatter => {
            if (yf.dtype != .int32 or y_rows != num_tokens) return error.InvalidShape;
            const oif = facts.get(.ovf_idx) orelse return error.InvalidShape;
            const ovf = facts.get(.ovf_val) orelse return error.InvalidShape;
            const ocf = facts.get(.ovf_cnt) orelse return error.InvalidShape;
            if (oif.shape[0] < 262144 or ovf.shape[0] < 262144) return error.InvalidShape;
            if (ocf.shape[0] < 1) return error.InvalidShape;
        },
    }

    const fg: u32 = if (sc.weight_format == .mxfp4_int8) 32 else 256;
    if ((k % fg) != 0) return error.InvalidShape;
    const nb: u64 = k / fg;
    const e64: u64 = num_experts;
    const nt64: u64 = num_tokens;
    const ta64: u64 = total_assignments;
    const n64: u64 = n;
    const k64: u64 = k;
    const en64 = try op_contract.checkedMulU64(e64, n64);
    if (xsf.dtype != .float32) return error.InvalidDType;

    var w0_elems: u64 = 0;
    var w1_elems: u64 = 0;
    var w2_elems: u64 = 0;
    switch (sc.weight_format) {
        .i8_b256f => {
            if (w0f.dtype != .int8) return error.InvalidDType;
            w0_elems = try op_contract.checkedMulU64(en64, k64);
            const w1f = facts.get(.w1) orelse return error.InvalidShape;
            if (w1f.dtype != .float32) return error.InvalidDType;
            w1_elems = try op_contract.checkedMulU64(en64, nb);
        },
        .hint4l_g16, .hint4m_g32 => {
            if (w0f.dtype != .uint8) return error.InvalidDType;
            w0_elems = try op_contract.checkedMulU64(en64, k64 / 2);
            const w1f = facts.get(.w1) orelse return error.InvalidShape;
            const want_ms_dt: qs.DType = if (sc.weight_format == .hint4l_g16) .uint64 else .uint32;
            if (w1f.dtype != want_ms_dt) return error.InvalidDType;
            w1_elems = try op_contract.checkedMulU64(en64, nb);
            const w2f = facts.get(.w2) orelse return error.InvalidShape;
            if (w2f.dtype != .float32) return error.InvalidDType;
            w2_elems = try op_contract.checkedMulU64(en64, nb);
        },
        .hint8_packed => {
            if (w0f.dtype != .uint8) return error.InvalidDType;
            w0_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(en64, nb), 260);
        },
        .mxfp4_int8 => {
            if (w0f.dtype != .uint8) return error.InvalidDType;
            w0_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(en64, nb), 17);
        },
        else => return error.InvalidShape,
    }

    const scat_elems: u64 = if (sc.epilogue != .grouped_bf16) ta64 else 0;
    const y_elems = try op_contract.checkedMulU64(y_rows, n64);
    const y_hi_elems: u64 = if (sc.epilogue == .det_i32_scatter) y_elems else 0;
    const y_ovf_elems: u64 = if (sc.epilogue == .det_i32_scatter) 1 else 0;
    const y_row_ovf_elems: u64 = if (sc.epilogue == .det_i32_scatter) ceilDiv(num_tokens, 32) else 0;
    const ovf_log_elems: u64 = if (sc.epilogue == .det5_scatter) 262144 else 0;
    const ovf_cnt_elems: u64 = if (sc.epilogue == .det5_scatter) 1 else 0;
    return .{
        .dims = .{ .num_experts = num_experts, .num_tokens = num_tokens, .total_assignments = total_assignments, .n = n, .k = k, .max_m_tiles_per_expert = sc.max_m_tiles_per_expert },
        .elems = .init(.{
            .expert_offsets = off_len,
            .token_indices = ta64,
            .x_in = try op_contract.checkedMulU64(nt64, k64),
            .x_s = try op_contract.checkedMulU64(nt64, nb),
            .w0 = w0_elems,
            .w1 = w1_elems,
            .w2 = w2_elems,
            .scatter_indices = scat_elems,
            .route_weights = scat_elems,
            .y_out = y_elems,
            .y_hi = y_hi_elems,
            .y_ovf = y_ovf_elems,
            .y_row_ovf = y_row_ovf_elems,
            .ovf_idx = ovf_log_elems,
            .ovf_val = ovf_log_elems,
            .ovf_cnt = ovf_cnt_elems,
        }),
    };
}

const MOE_ARGS: std.enums.EnumArray(MoeArg, op_contract.ArgContract(Route)) = .init(.{
    .expert_offsets = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    .token_indices = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    .x_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    .x_s = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    .w0 = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.fromSlice(&.{ .int8, .uint8 }), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    .w1 = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.range(1, 3), .dtypes = op_contract.DTypeSet.fromSlice(&.{ .float32, .uint32, .uint64 }), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    .w2 = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.range(1, 3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    .scatter_indices = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    .route_weights = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    .y_out = .{ .role = .buffer_rw, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32, .int32 }), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    .y_hi = .{ .role = .buffer_rw, .required = false, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    .y_ovf = .{ .role = .buffer_rw, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
    .y_row_ovf = .{ .role = .buffer_rw, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
    .ovf_idx = .{ .role = .buffer_rw, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
    .ovf_val = .{ .role = .buffer_rw, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
    .ovf_cnt = .{ .role = .buffer_rw, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
});

fn moeContract(comptime sym: [:0]const u8) op_contract.OpContract(MoeArg, Route, MoeScalars, MoeDims) {
    return .{
        .args = MOE_ARGS,
        .kernels = .init(.{ .metal = &.{sym} }),
        .dims = validateMoeDims,
    };
}

fn encodeMoeCommon(
    comptime g: fusion.tree.Graph,
    comptime bundle: qs.KernelBundle,
    comptime epilogue_kind: MoeEpilogueKind,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    routing: MoeRoutingSpec,
    act: Int8ActSpec,
    weight: WeightSpec,
    epilogue: MoeEpilogueSpec,
    y_out: qs.Tensor,
    max_m_tiles_per_expert: u32,
) DispatchError!DispatchResult {
    const root = g.single;
    const tc_bn: u32 = @as(u32, root.matmul.tile_config.bn);
    const tc_nsg: u32 = @as(u32, root.matmul.tile_config.nsg);

    var w0: qs.Tensor = undefined;
    var w1: ?qs.Tensor = null;
    var w2: ?qs.Tensor = null;
    switch (weight) {
        .i8_b256f => |w| {
            w0 = w.w_q;
            w1 = w.w_s;
        },
        .hint4l_g16, .hint4m_g32 => |w| {
            w0 = w.w_packed;
            w1 = w.mscales;
            w2 = w.w_s;
        },
        .hint8_packed, .mxfp4_int8 => |w| {
            w0 = w.w_packed;
        },
        else => return error.UnsupportedComposition,
    }
    const scat_idx: ?qs.Tensor = switch (epilogue) {
        .grouped_bf16 => null,
        .weighted_scatter_f32 => |s| s.scatter_indices,
        .det_i32_scatter => |s| s.scatter_indices,
        .det5_scatter => |s| s.scatter_indices,
    };
    const route_w: ?qs.Tensor = switch (epilogue) {
        .grouped_bf16 => null,
        .weighted_scatter_f32 => |s| s.route_weights,
        .det_i32_scatter => |s| s.route_weights,
        .det5_scatter => |s| s.route_weights,
    };
    const y_hi_t: ?qs.Tensor = switch (epilogue) {
        .det_i32_scatter => |s| s.y_hi,
        else => null,
    };
    const y_ovf_t: ?qs.Tensor = switch (epilogue) {
        .det_i32_scatter => |s| s.y_ovf,
        else => null,
    };
    const y_row_ovf_t: ?qs.Tensor = switch (epilogue) {
        .det_i32_scatter => |s| s.y_row_ovf,
        else => null,
    };
    const ovf_idx_t: ?qs.Tensor = switch (epilogue) {
        .det5_scatter => |s| s.ovf_idx,
        else => null,
    };
    const ovf_val_t: ?qs.Tensor = switch (epilogue) {
        .det5_scatter => |s| s.ovf_val,
        else => null,
    };
    const ovf_cnt_t: ?qs.Tensor = switch (epilogue) {
        .det5_scatter => |s| s.ovf_cnt,
        else => null,
    };

    const facts: op_contract.Facts(MoeArg) = .init(.{
        .expert_offsets = routing.expert_offsets.facts(),
        .token_indices = routing.token_indices.facts(),
        .x_in = act.x_q.facts(),
        .x_s = act.x_scales.facts(),
        .w0 = w0.facts(),
        .w1 = if (w1) |t| t.facts() else null,
        .w2 = if (w2) |t| t.facts() else null,
        .scatter_indices = if (scat_idx) |t| t.facts() else null,
        .route_weights = if (route_w) |t| t.facts() else null,
        .y_out = y_out.facts(),
        .y_hi = if (y_hi_t) |t| t.facts() else null,
        .y_ovf = if (y_ovf_t) |t| t.facts() else null,
        .y_row_ovf = if (y_row_ovf_t) |t| t.facts() else null,
        .ovf_idx = if (ovf_idx_t) |t| t.facts() else null,
        .ovf_val = if (ovf_val_t) |t| t.facts() else null,
        .ovf_cnt = if (ovf_cnt_t) |t| t.facts() else null,
    });
    const ct = comptime moeContract(bundle.fn_name_z);
    const v = try op_contract.validate(&ct, .metal, &facts, .{
        .weight_format = weight.format(),
        .epilogue = epilogue.kind(),
        .max_m_tiles_per_expert = max_m_tiles_per_expert,
    });

    const compiled = try compileAndValidate(dev, cache, bundle, tc_nsg);
    const p: NaxInt8MoeParams = .{
        .num_experts = v.dims.num_experts,
        .num_tokens = v.dims.num_tokens,
        .total_assignments = v.dims.total_assignments,
        .n_dim = v.dims.n,
        .k_dim = v.dims.k,
    };
    const grid: [3]u32 = .{ ceilDiv(v.dims.n, tc_bn), v.dims.max_m_tiles_per_expert, v.dims.num_experts };
    const tg: [3]u32 = .{ SIMD_WIDTH, tc_nsg, 1 };

    try enc.bindPipeline(v.ticket(), compiled.pso);
    try enc.setTensorReadOnly(routing.expert_offsets, comptime bufSlot(root, "expert_offsets"));
    try enc.setTensorReadOnly(routing.token_indices, comptime bufSlot(root, "token_indices"));
    try enc.setTensorReadOnly(act.x_q, comptime bufSlot(root, "x_in"));
    if (comptime optBufSlot(root, "x_scale")) |slot| {
        try enc.setTensorReadOnly(act.x_scales, slot);
    } else if (comptime optBufSlot(root, "x_s")) |slot| {
        try enc.setTensorReadOnly(act.x_scales, slot);
    }
    switch (weight) {
        .i8_b256f => |w| {
            if (comptime optBufSlot(root, "w_q")) |slot| try enc.setTensorReadOnly(w.w_q, slot);
            if (comptime optBufSlot(root, "w_s")) |slot| try enc.setTensorReadOnly(w.w_s, slot);
        },
        .hint4l_g16, .hint4m_g32 => |w| {
            if (comptime optBufSlot(root, "w_packed")) |slot| try enc.setTensorReadOnly(w.w_packed, slot);
            if (comptime optBufSlot(root, "mscales")) |slot| try enc.setTensorReadOnly(w.mscales, slot);
            if (comptime optBufSlot(root, "w_s")) |slot| try enc.setTensorReadOnly(w.w_s, slot);
        },
        .hint8_packed, .mxfp4_int8 => |w| {
            if (comptime optBufSlot(root, "w_packed")) |slot| try enc.setTensorReadOnly(w.w_packed, slot);
        },
        else => unreachable,
    }
    switch (epilogue_kind) {
        .grouped_bf16 => {
            try enc.setTensor(y_out, comptime bufSlot(root, "y_out"));
        },
        .weighted_scatter_f32 => {
            const s = epilogue.weighted_scatter_f32;
            try enc.setTensorReadOnly(s.scatter_indices, comptime bufSlot(root, "scatter_indices"));
            try enc.setTensorReadOnly(s.route_weights, comptime bufSlot(root, "route_weights"));
            try enc.setTensor(y_out, comptime bufSlot(root, "y_out"));
        },
        .det_i32_scatter => {
            const s = epilogue.det_i32_scatter;
            try enc.setTensorReadOnly(s.scatter_indices, comptime bufSlot(root, "scatter_indices"));
            try enc.setTensorReadOnly(s.route_weights, comptime bufSlot(root, "route_weights"));
            try enc.setTensor(s.y_hi, comptime bufSlot(root, "y_hi"));
            try enc.setTensor(s.y_ovf, comptime bufSlot(root, "y_ovf"));
            try enc.setTensor(s.y_row_ovf, comptime bufSlot(root, "y_row_ovf"));
            try enc.setTensor(y_out, comptime bufSlot(root, "y_acc"));
        },
        .det5_scatter => {
            const s = epilogue.det5_scatter;
            try enc.setTensorReadOnly(s.scatter_indices, comptime bufSlot(root, "scatter_indices"));
            try enc.setTensorReadOnly(s.route_weights, comptime bufSlot(root, "route_weights"));
            try enc.setTensor(s.ovf_idx, comptime bufSlot(root, "ovf_idx"));
            try enc.setTensor(s.ovf_val, comptime bufSlot(root, "ovf_val"));
            try enc.setTensor(s.ovf_cnt, comptime bufSlot(root, "ovf_cnt"));
            try enc.setTensor(y_out, comptime bufSlot(root, "y_acc"));
        },
    }
    try enc.setValue(NaxInt8MoeParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

/// Dispatch any supported composable INT8 NAX MoE grouped-GEMM graph.
pub fn encodeMoe(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    routing: MoeRoutingSpec,
    act: Int8ActSpec,
    weight: WeightSpec,
    epilogue: MoeEpilogueSpec,
    y_out: qs.Tensor,
    max_m_tiles_per_expert: u32,
) DispatchError!DispatchResult {
    switch (weight.format()) {
        .i8_b256f => switch (epilogue.kind()) {
            .grouped_bf16 => return encodeMoeCommon(graphs.graph_nax_int8_moe_i8_b256f_bf16, .{ .fn_name_z = fusion_gen.nax_int8_moe_i8_b256f_bf16_metal_fn, .msl_source = fusion_gen.nax_int8_moe_i8_b256f_bf16_metal_msl, .math_mode = fusion_gen.nax_int8_moe_i8_b256f_bf16_metal_math_mode }, .grouped_bf16, dev, cache, enc, routing, act, weight, epilogue, y_out, max_m_tiles_per_expert),
            .weighted_scatter_f32 => return encodeMoeCommon(graphs.graph_nax_int8_moe_i8_b256f_scatter_f32, .{ .fn_name_z = fusion_gen.nax_int8_moe_i8_b256f_scatter_f32_metal_fn, .msl_source = fusion_gen.nax_int8_moe_i8_b256f_scatter_f32_metal_msl, .math_mode = fusion_gen.nax_int8_moe_i8_b256f_scatter_f32_metal_math_mode }, .weighted_scatter_f32, dev, cache, enc, routing, act, weight, epilogue, y_out, max_m_tiles_per_expert),
            .det_i32_scatter => return encodeMoeCommon(graphs.graph_nax_int8_moe_i8_b256f_scatter_det_i32, .{ .fn_name_z = fusion_gen.nax_int8_moe_i8_b256f_scatter_det_i32_metal_fn, .msl_source = fusion_gen.nax_int8_moe_i8_b256f_scatter_det_i32_metal_msl, .math_mode = fusion_gen.nax_int8_moe_i8_b256f_scatter_det_i32_metal_math_mode }, .det_i32_scatter, dev, cache, enc, routing, act, weight, epilogue, y_out, max_m_tiles_per_expert),
            .det5_scatter => return encodeMoeCommon(graphs.graph_nax_int8_moe_i8_b256f_scatter_det5, .{ .fn_name_z = fusion_gen.nax_int8_moe_i8_b256f_scatter_det5_metal_fn, .msl_source = fusion_gen.nax_int8_moe_i8_b256f_scatter_det5_metal_msl, .math_mode = fusion_gen.nax_int8_moe_i8_b256f_scatter_det5_metal_math_mode }, .det5_scatter, dev, cache, enc, routing, act, weight, epilogue, y_out, max_m_tiles_per_expert),
        },
        .hint4l_g16 => switch (epilogue.kind()) {
            .grouped_bf16 => return encodeMoeCommon(graphs.graph_nax_int8_moe_hint4l_g16_bf16, .{ .fn_name_z = fusion_gen.nax_int8_moe_hint4l_g16_bf16_metal_fn, .msl_source = fusion_gen.nax_int8_moe_hint4l_g16_bf16_metal_msl, .math_mode = fusion_gen.nax_int8_moe_hint4l_g16_bf16_metal_math_mode }, .grouped_bf16, dev, cache, enc, routing, act, weight, epilogue, y_out, max_m_tiles_per_expert),
            .weighted_scatter_f32 => return encodeMoeCommon(graphs.graph_nax_int8_moe_hint4l_g16_scatter_f32, .{ .fn_name_z = fusion_gen.nax_int8_moe_hint4l_g16_scatter_f32_metal_fn, .msl_source = fusion_gen.nax_int8_moe_hint4l_g16_scatter_f32_metal_msl, .math_mode = fusion_gen.nax_int8_moe_hint4l_g16_scatter_f32_metal_math_mode }, .weighted_scatter_f32, dev, cache, enc, routing, act, weight, epilogue, y_out, max_m_tiles_per_expert),
            .det_i32_scatter => return encodeMoeCommon(graphs.graph_nax_int8_moe_hint4l_g16_scatter_det_i32, .{ .fn_name_z = fusion_gen.nax_int8_moe_hint4l_g16_scatter_det_i32_metal_fn, .msl_source = fusion_gen.nax_int8_moe_hint4l_g16_scatter_det_i32_metal_msl, .math_mode = fusion_gen.nax_int8_moe_hint4l_g16_scatter_det_i32_metal_math_mode }, .det_i32_scatter, dev, cache, enc, routing, act, weight, epilogue, y_out, max_m_tiles_per_expert),
            .det5_scatter => return encodeMoeCommon(graphs.graph_nax_int8_moe_hint4l_g16_scatter_det5, .{ .fn_name_z = fusion_gen.nax_int8_moe_hint4l_g16_scatter_det5_metal_fn, .msl_source = fusion_gen.nax_int8_moe_hint4l_g16_scatter_det5_metal_msl, .math_mode = fusion_gen.nax_int8_moe_hint4l_g16_scatter_det5_metal_math_mode }, .det5_scatter, dev, cache, enc, routing, act, weight, epilogue, y_out, max_m_tiles_per_expert),
        },
        .hint4m_g32 => switch (epilogue.kind()) {
            .grouped_bf16 => return encodeMoeCommon(graphs.graph_nax_int8_moe_hint4m_g32_bf16, .{ .fn_name_z = fusion_gen.nax_int8_moe_hint4m_g32_bf16_metal_fn, .msl_source = fusion_gen.nax_int8_moe_hint4m_g32_bf16_metal_msl, .math_mode = fusion_gen.nax_int8_moe_hint4m_g32_bf16_metal_math_mode }, .grouped_bf16, dev, cache, enc, routing, act, weight, epilogue, y_out, max_m_tiles_per_expert),
            .det_i32_scatter => return encodeMoeCommon(graphs.graph_nax_int8_moe_hint4m_g32_scatter_det_i32, .{ .fn_name_z = fusion_gen.nax_int8_moe_hint4m_g32_scatter_det_i32_metal_fn, .msl_source = fusion_gen.nax_int8_moe_hint4m_g32_scatter_det_i32_metal_msl, .math_mode = fusion_gen.nax_int8_moe_hint4m_g32_scatter_det_i32_metal_math_mode }, .det_i32_scatter, dev, cache, enc, routing, act, weight, epilogue, y_out, max_m_tiles_per_expert),
            .det5_scatter => return encodeMoeCommon(graphs.graph_nax_int8_moe_hint4m_g32_scatter_det5, .{ .fn_name_z = fusion_gen.nax_int8_moe_hint4m_g32_scatter_det5_metal_fn, .msl_source = fusion_gen.nax_int8_moe_hint4m_g32_scatter_det5_metal_msl, .math_mode = fusion_gen.nax_int8_moe_hint4m_g32_scatter_det5_metal_math_mode }, .det5_scatter, dev, cache, enc, routing, act, weight, epilogue, y_out, max_m_tiles_per_expert),
            else => return error.UnsupportedComposition,
        },
        .hint8_packed => if (epilogue.kind() == .grouped_bf16)
            return encodeMoeCommon(graphs.graph_nax_int8_moe_hint8_packed_bf16, .{ .fn_name_z = fusion_gen.nax_int8_moe_hint8_packed_bf16_metal_fn, .msl_source = fusion_gen.nax_int8_moe_hint8_packed_bf16_metal_msl, .math_mode = fusion_gen.nax_int8_moe_hint8_packed_bf16_metal_math_mode }, .grouped_bf16, dev, cache, enc, routing, act, weight, epilogue, y_out, max_m_tiles_per_expert)
        else
            return error.UnsupportedComposition,
        .mxfp4_int8 => switch (epilogue.kind()) {
            .grouped_bf16 => return encodeMoeCommon(graphs.graph_nax_int8_moe_mxfp4_bf16, .{ .fn_name_z = fusion_gen.nax_int8_moe_mxfp4_bf16_metal_fn, .msl_source = fusion_gen.nax_int8_moe_mxfp4_bf16_metal_msl, .math_mode = fusion_gen.nax_int8_moe_mxfp4_bf16_metal_math_mode }, .grouped_bf16, dev, cache, enc, routing, act, weight, epilogue, y_out, max_m_tiles_per_expert),
            .weighted_scatter_f32 => return encodeMoeCommon(graphs.graph_nax_int8_moe_mxfp4_scatter_f32, .{ .fn_name_z = fusion_gen.nax_int8_moe_mxfp4_scatter_f32_metal_fn, .msl_source = fusion_gen.nax_int8_moe_mxfp4_scatter_f32_metal_msl, .math_mode = fusion_gen.nax_int8_moe_mxfp4_scatter_f32_metal_math_mode }, .weighted_scatter_f32, dev, cache, enc, routing, act, weight, epilogue, y_out, max_m_tiles_per_expert),
            else => return error.UnsupportedComposition,
        },
        else => return error.UnsupportedComposition,
    }
}

test "turbonax-nax-int8 dispatch: zero defaults on all public contract structs" {
    inline for (.{
        PsoMetrics,
        OccupancyContract,
        Int8ActSpec,
        Int8B256Weight,
        Hint4Weight,
        PackedBlockWeight,
        MoeRoutingSpec,
        MoeScatterSpec,
        MoeDetI32ScatterSpec,
        DispatchResult,
        DenseScalars,
        DenseDims,
        MoeScalars,
        MoeDims,
    }) |T| {
        const si = @typeInfo(T).@"struct";
        inline for (si.field_attrs) |fa| {
            try std.testing.expect(fa.default_value_ptr == null);
        }
    }
}

test "turbonax-nax-int8 dispatch: validatePsoOccupancy positive and negative cases" {
    const c4: OccupancyContract = .{ .required_tg_threads = 128, .required_simdgroups = 4, .max_static_tg_sram_bytes = 16384 };
    try validatePsoOccupancy(.{ .max_total_threads_per_threadgroup = 1024, .thread_execution_width = 32, .static_tg_memory_bytes = 10752 }, c4);
    try std.testing.expectError(error.ThreadgroupSramExceeded, validatePsoOccupancy(.{ .max_total_threads_per_threadgroup = 1024, .thread_execution_width = 32, .static_tg_memory_bytes = 16385 }, c4));
    try std.testing.expectError(error.OccupancyFloorFailed, validatePsoOccupancy(.{ .max_total_threads_per_threadgroup = 64, .thread_execution_width = 32, .static_tg_memory_bytes = 4096 }, c4));
}
