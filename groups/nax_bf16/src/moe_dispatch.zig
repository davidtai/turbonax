// SPDX-License-Identifier: Apache-2.0
//! Single-owner typed runtime dispatch and Metal PSO occupancy-floor gate for
//! composable Apple Metal 4.0 NAX BF16 MoE Grouped-GEMM graphs (`quickgroup-nax-bf16`).
//!
//! Design invariants:
//! - Zero default field values on all public descriptor and contract structs.
//! - Exhaustive `(MoeWeightFormat, MoeEpilogueKind)` selection table covering all 7
//!   generated MoE grouped-GEMM graphs; unsupported compositions fail closed with
//!   `error.UnsupportedComposition` (zero silent fallback).
//! - Live Metal PSO occupancy-floor gate validates `maxTotalThreadsPerThreadgroup`,
//!   `threadExecutionWidth`, and `staticThreadgroupMemoryLength <= 16384` before
//!   encoding any dispatch.
//! - Buffer binding slots and `NaxBf16MoeParams` layout come directly from the
//!   `quickgroup_fusion` ABI derivation and `qs_fusion_generated` artifacts.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const disp = @import("dispatch.zig");

const op_contract = qs.op_contract;
const graphs = @import("graphs.zig");

pub const NaxBf16MoeParams = graphs.NaxBf16MoeParams;

pub const MoeWeightFormat = enum(u8) {
    dense_bf16_nt,
    mlx_q4_g64,
    fp8_block128,
    mxfp4,
};

pub const MoeEpilogueKind = enum(u8) {
    grouped_bf16,
    /// Retired nondeterministic float-atomic scatter (always refused fail-closed with `error.UnsupportedComposition`).
    weighted_scatter_f32,
    /// Unbounded deterministic Q31.22 (`DET_I32=2`, zero float atomics) hardware integer-atomic scatter.
    det_i32_scatter,
};

pub const MoeGraphId = enum(u8) {
    moe_nt_bf16,
    moe_nt_scatter_det_i32,
    moe_q4_g64_bf16,
    moe_q4_g64_scatter_det_i32,
};

pub const MoeWeightSpec = union(MoeWeightFormat) {
    dense_bf16_nt: disp.DenseWeight,
    mlx_q4_g64: disp.MlxAffineWeight,
    fp8_block128: disp.Fp8Block128Weight,
    mxfp4: disp.BlockQuantWeight,

    pub fn format(self: MoeWeightSpec) MoeWeightFormat {
        return std.meta.activeTag(self);
    }
};

pub const MoeScatterEpilogue = struct {
    scatter_indices: qs.Tensor,
    route_weights: qs.Tensor,
};

pub const MoeDetI32ScatterEpilogue = struct {
    scatter_indices: qs.Tensor,
    route_weights: qs.Tensor,
    y_hi: qs.Tensor,
    y_ovf: qs.Tensor,
    y_row_ovf: qs.Tensor,
};

pub const MoeEpilogueSpec = union(MoeEpilogueKind) {
    grouped_bf16: void,
    weighted_scatter_f32: MoeScatterEpilogue,
    det_i32_scatter: MoeDetI32ScatterEpilogue,

    pub fn kind(self: MoeEpilogueSpec) MoeEpilogueKind {
        return std.meta.activeTag(self);
    }
};

pub const MoeRoutingSpec = struct {
    expert_offsets: qs.Tensor,
    token_indices: qs.Tensor,
};

pub const MoeGraphSelection = struct {
    graph_id: MoeGraphId,
    weight_format: MoeWeightFormat,
    epilogue: MoeEpilogueKind,
    kernel_symbol: [:0]const u8,
    tile: disp.TileSpec,
    occupancy: disp.OccupancyContract,
    static_tg_sram_bytes: u32,
    uses_tgp_staging: bool,
};

pub const MoeDispatchPlan = struct {
    selection: MoeGraphSelection,
    params: NaxBf16MoeParams,
    grid: [3]u32,
    tg: [3]u32,
};

pub const MoeDispatchResult = struct {
    plan: MoeDispatchPlan,
    metrics: disp.PsoMetrics,
};

fn tileFromGraph(comptime g: fusion.tree.Graph, comptime k_quantum: u32) disp.TileSpec {
    const tc = g.single.matmul.tile_config;
    return .{
        .bm = @as(u32, tc.bm),
        .bn = @as(u32, tc.bn),
        .bk = @as(u32, tc.fg),
        .nsg = @as(u32, tc.nsg),
        .k_quantum = k_quantum,
    };
}

fn makeMoeSelection(
    comptime graph_id: MoeGraphId,
    comptime weight_format: MoeWeightFormat,
    comptime epilogue: MoeEpilogueKind,
    comptime kernel_symbol: [:0]const u8,
    comptime g: fusion.tree.Graph,
    comptime k_quantum: u32,
    comptime static_tg_sram_bytes: u32,
    comptime uses_tgp_staging: bool,
) MoeGraphSelection {
    const tile = tileFromGraph(g, k_quantum);
    return .{
        .graph_id = graph_id,
        .weight_format = weight_format,
        .epilogue = epilogue,
        .kernel_symbol = kernel_symbol,
        .tile = tile,
        .occupancy = .{
            .required_tg_threads = tile.nsg * disp.SIMD_WIDTH,
            .required_simdgroups = tile.nsg,
            .max_static_tg_sram_bytes = disp.MAX_STATIC_TG_SRAM_BYTES,
        },
        .static_tg_sram_bytes = static_tg_sram_bytes,
        .uses_tgp_staging = uses_tgp_staging,
    };
}

/// Complete static table of all 4 supported composable NAX BF16 MoE grouped-GEMM graphs.
pub const SUPPORTED_MOE_COMPOSITIONS = [_]MoeGraphSelection{
    makeMoeSelection(.moe_nt_bf16, .dense_bf16_nt, .grouped_bf16, fusion_gen.nax_bf16_moe_nt_bf16_metal_fn, graphs.graph_nax_bf16_moe_nt_bf16, 1, 5120, false),
    makeMoeSelection(.moe_nt_scatter_det_i32, .dense_bf16_nt, .det_i32_scatter, fusion_gen.nax_bf16_moe_nt_scatter_det_i32_metal_fn, graphs.graph_nax_bf16_moe_nt_scatter_det_i32, 1, 5120, false),
    makeMoeSelection(.moe_q4_g64_bf16, .mlx_q4_g64, .grouped_bf16, fusion_gen.nax_bf16_moe_q4_g64_bf16_metal_fn, graphs.graph_nax_bf16_moe_q4_g64_bf16, 64, 15360, true),
    makeMoeSelection(.moe_q4_g64_scatter_det_i32, .mlx_q4_g64, .det_i32_scatter, fusion_gen.nax_bf16_moe_q4_g64_scatter_det_i32_metal_fn, graphs.graph_nax_bf16_moe_q4_g64_scatter_det_i32, 64, 15360, true),
};

comptime {
    if (SUPPORTED_MOE_COMPOSITIONS.len != 4) {
        @compileError("SUPPORTED_MOE_COMPOSITIONS must cover all 4 nax_bf16 MoE graphs");
    }
    for (SUPPORTED_MOE_COMPOSITIONS) |entry| {
        if (entry.tile.bm != 32 or entry.tile.bn != 64 or entry.tile.bk != 32 or entry.tile.nsg != 4) {
            @compileError("nax_bf16 MoE graph tile geometry drifted from BM=32, BN=64, BK=32, NSG=4");
        }
        if (entry.occupancy.required_tg_threads != 128 or
            entry.occupancy.required_simdgroups != 4 or
            entry.occupancy.max_static_tg_sram_bytes != 16384)
        {
            @compileError("nax_bf16 MoE graph occupancy contract drifted from 128 threads / 4 simdgroups / 16384 B");
        }
    }
}

/// Exhaustively select the generated `nax_bf16` MoE grouped-GEMM kernel and occupancy contract.
pub fn selectMoeGraph(weight_format: MoeWeightFormat, epilogue: MoeEpilogueKind) disp.SelectError!MoeGraphSelection {
    return switch (weight_format) {
        .dense_bf16_nt => switch (epilogue) {
            .grouped_bf16 => SUPPORTED_MOE_COMPOSITIONS[0],
            .det_i32_scatter => SUPPORTED_MOE_COMPOSITIONS[1],
            .weighted_scatter_f32 => error.UnsupportedComposition,
        },
        .mlx_q4_g64 => switch (epilogue) {
            .grouped_bf16 => SUPPORTED_MOE_COMPOSITIONS[2],
            .det_i32_scatter => SUPPORTED_MOE_COMPOSITIONS[3],
            .weighted_scatter_f32 => error.UnsupportedComposition,
        },
        .fp8_block128, .mxfp4 => error.UnsupportedComposition,
    };
}

fn ceilDivPos(a: u32, b: u32) u32 {
    return ((a - 1) / b) + 1;
}

/// Plan a typed NAX BF16 MoE grouped-GEMM dispatch with grid `(ceil(N/64), max_m_tiles, E)`.
pub fn planMoeDispatch(
    weight_format: MoeWeightFormat,
    epilogue: MoeEpilogueKind,
    num_experts: u32,
    total_assignments: u32,
    n: u32,
    k: u32,
    max_m_tiles_per_expert: u32,
) disp.PlanError!MoeDispatchPlan {
    const sel = try selectMoeGraph(weight_format, epilogue);
    if (num_experts == 0 or total_assignments == 0 or n == 0 or k == 0 or max_m_tiles_per_expert == 0) {
        return error.InvalidShape;
    }
    if ((k % sel.tile.k_quantum) != 0) {
        return error.InvalidShape;
    }
    return .{
        .selection = sel,
        .params = .{
            .num_experts = num_experts,
            .total_assignments = total_assignments,
            .n_dim = n,
            .k_dim = k,
        },
        .grid = .{
            ceilDivPos(n, sel.tile.bn),
            max_m_tiles_per_expert,
            num_experts,
        },
        .tg = .{
            disp.SIMD_WIDTH,
            sel.tile.nsg,
            1,
        },
    };
}

/// Look up the generated Metal `KernelBundle` for a selected `MoeGraphId`.
pub fn moeKernelBundle(graph_id: MoeGraphId) qs.KernelBundle {
    return switch (graph_id) {
        .moe_nt_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_moe_nt_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_moe_nt_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_moe_nt_bf16_metal_math_mode,
        },
        .moe_nt_scatter_det_i32 => .{
            .fn_name_z = fusion_gen.nax_bf16_moe_nt_scatter_det_i32_metal_fn,
            .msl_source = fusion_gen.nax_bf16_moe_nt_scatter_det_i32_metal_msl,
            .math_mode = fusion_gen.nax_bf16_moe_nt_scatter_det_i32_metal_math_mode,
        },
        .moe_q4_g64_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_moe_q4_g64_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_moe_q4_g64_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_moe_q4_g64_bf16_metal_math_mode,
        },
        .moe_q4_g64_scatter_det_i32 => .{
            .fn_name_z = fusion_gen.nax_bf16_moe_q4_g64_scatter_det_i32_metal_fn,
            .msl_source = fusion_gen.nax_bf16_moe_q4_g64_scatter_det_i32_metal_msl,
            .math_mode = fusion_gen.nax_bf16_moe_q4_g64_scatter_det_i32_metal_math_mode,
        },
    };
}

/// Compile (or fetch from cache) the Metal PSO for `selection` and run the live
/// occupancy-floor gate against `selection.occupancy`.
pub fn compileAndValidateMoePipeline(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    selection: MoeGraphSelection,
) (qs.Error || disp.OccupancyError)!disp.CompiledPipeline {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) {
        return error.UnsupportedOperation;
    }
    const pso = try cache.getOrCompileBundle(dev, moeKernelBundle(selection.graph_id));
    const metrics = disp.psoMetrics(pso, selection.static_tg_sram_bytes);
    try disp.validatePsoOccupancy(metrics, selection.occupancy);
    return .{
        .pso = pso,
        .metrics = metrics,
    };
}

pub const MoeArg = enum(u8) {
    expert_offsets = 0,
    token_indices = 1,
    x_in = 2,
    w0 = 3,
    w1 = 4,
    w2 = 5,
    scatter_indices = 6,
    route_weights = 7,
    y_out = 8,
    y_hi = 9,
    y_ovf = 10,
    y_row_ovf = 11,
};

pub const MoeRoute = enum(u8) {
    metal = 0,
};

pub const MoeContractScalars = struct {
    weight_format: MoeWeightFormat,
    epilogue: MoeEpilogueKind,
    max_m_tiles_per_expert: u32,
};

pub const MoeDims = struct {
    num_experts: u32,
    total_assignments: u32,
    n: u32,
    k: u32,
    max_m_tiles_per_expert: u32,
};

fn validateExpertMatrix(
    wf: op_contract.ArgFacts,
    expected_dtype: qs.types.DType,
    e: u64,
    d1: u64,
    d2: u64,
) op_contract.Error!u64 {
    if (wf.dtype != expected_dtype) return error.InvalidDType;
    const e_d1 = try op_contract.checkedMulU64(e, d1);
    const total = try op_contract.checkedMulU64(e_d1, d2);
    if (wf.ndim == 3) {
        const s0 = try op_contract.checkedPosDimU32(wf.shape[0]);
        const s1 = try op_contract.checkedPosDimU32(wf.shape[1]);
        const s2 = try op_contract.checkedPosDimU32(wf.shape[2]);
        if (@as(u64, s0) != e or @as(u64, s1) != d1 or @as(u64, s2) != d2) return error.InvalidShape;
        return total;
    }
    if (wf.ndim == 2) {
        const s0 = try op_contract.checkedPosDimU32(wf.shape[0]);
        const s1 = try op_contract.checkedPosDimU32(wf.shape[1]);
        if (@as(u64, s0) != e_d1 or @as(u64, s1) != d2) return error.InvalidShape;
        return total;
    }
    if (wf.ndim == 1) {
        const s0 = try op_contract.checkedPosDimU32(wf.shape[0]);
        if (@as(u64, s0) != total) return error.InvalidShape;
        return total;
    }
    return error.InvalidShape;
}

fn moeDims(
    facts: *const op_contract.Facts(MoeArg),
    scalars: MoeContractScalars,
) op_contract.Error!op_contract.Need(MoeArg, MoeDims) {
    if (scalars.max_m_tiles_per_expert == 0) return error.InvalidShape;
    const off_f = facts.get(.expert_offsets) orelse return error.InvalidShape;
    const tok_f = facts.get(.token_indices) orelse return error.InvalidShape;
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const w0f = facts.get(.w0) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;

    if (off_f.ndim != 1 or tok_f.ndim != 1 or xf.ndim != 2 or yf.ndim != 2) return error.InvalidShape;
    const off_len = try op_contract.checkedPosDimU32(off_f.shape[0]);
    if (off_len < 2) return error.InvalidShape;
    const num_experts: u32 = off_len - 1;
    const total_assignments = try op_contract.checkedPosDimU32(tok_f.shape[0]);
    const num_src_rows = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const y_rows = try op_contract.checkedPosDimU32(yf.shape[0]);
    const n = try op_contract.checkedPosDimU32(yf.shape[1]);

    const e64: u64 = num_experts;
    const n64: u64 = n;
    const k64: u64 = k;
    const x_elems = try op_contract.checkedMulU64(@as(u64, num_src_rows), k64);
    const y_elems = try op_contract.checkedMulU64(@as(u64, y_rows), n64);

    var w0_elems: u64 = 0;
    var w1_elems: u64 = 0;
    var w2_elems: u64 = 0;

    switch (scalars.weight_format) {
        .dense_bf16_nt => {
            if (facts.get(.w1) != null or facts.get(.w2) != null) return error.InvalidShape;
            w0_elems = try validateExpertMatrix(w0f, .bfloat16, e64, n64, k64);
        },
        .mlx_q4_g64 => {
            if ((k % 64) != 0) return error.InvalidShape;
            const w1f = facts.get(.w1) orelse return error.InvalidShape;
            const w2f = facts.get(.w2) orelse return error.InvalidShape;
            w0_elems = try validateExpertMatrix(w0f, .uint32, e64, n64, k64 / 8);
            w1_elems = try validateExpertMatrix(w1f, .bfloat16, e64, n64, k64 / 64);
            w2_elems = try validateExpertMatrix(w2f, .bfloat16, e64, n64, k64 / 64);
        },
        .fp8_block128 => {
            if ((k % 32) != 0) return error.InvalidShape;
            if (facts.get(.w2) != null) return error.InvalidShape;
            const w1f = facts.get(.w1) orelse return error.InvalidShape;
            const nb_n: u64 = (n64 + 127) / 128;
            const nb_k: u64 = (k64 + 127) / 128;
            w0_elems = try validateExpertMatrix(w0f, .uint8, e64, n64, k64);
            w1_elems = try validateExpertMatrix(w1f, .float32, e64, nb_n, nb_k);
        },
        .mxfp4 => {
            if ((k % 32) != 0) return error.InvalidShape;
            if (facts.get(.w1) != null or facts.get(.w2) != null) return error.InvalidShape;
            const row_bytes = try op_contract.checkedMulU64(k64 / 32, 17);
            w0_elems = try validateExpertMatrix(w0f, .uint8, e64, n64, row_bytes);
        },
    }

    var scat_elems: u64 = 0;
    var rw_elems: u64 = 0;
    var y_hi_elems: u64 = 0;
    var y_ovf_elems: u64 = 0;
    var y_row_ovf_elems: u64 = 0;
    switch (scalars.epilogue) {
        .grouped_bf16 => {
            if (facts.get(.scatter_indices) != null or facts.get(.route_weights) != null or
                facts.get(.y_hi) != null or facts.get(.y_ovf) != null or facts.get(.y_row_ovf) != null)
            {
                return error.InvalidShape;
            }
            if (yf.dtype != .bfloat16) return error.InvalidDType;
            if (y_rows != total_assignments) return error.InvalidShape;
        },
        .weighted_scatter_f32 => return error.InvalidShape,
        .det_i32_scatter => {
            const scf = facts.get(.scatter_indices) orelse return error.InvalidShape;
            const rwf = facts.get(.route_weights) orelse return error.InvalidShape;
            const yhf = facts.get(.y_hi) orelse return error.InvalidShape;
            const yof = facts.get(.y_ovf) orelse return error.InvalidShape;
            const yrf = facts.get(.y_row_ovf) orelse return error.InvalidShape;
            if (yf.dtype != .int32) return error.InvalidDType;
            // Q31.22 int32 fast-path headroom: each term < 2^27, so <= 15 terms per output row guarantees
            // |y_acc| < 15 * 2^27 < 2^31 (no signed int32 wrap).
            if (@as(u64, total_assignments) > @as(u64, y_rows) * 15) return error.InvalidShape;
            if (scf.ndim != 1 or rwf.ndim != 1) return error.InvalidShape;
            if (try op_contract.checkedPosDimU32(scf.shape[0]) != total_assignments) return error.InvalidShape;
            if (try op_contract.checkedPosDimU32(rwf.shape[0]) != total_assignments) return error.InvalidShape;
            if (yhf.ndim != 2 or try op_contract.checkedPosDimU32(yhf.shape[0]) != y_rows or try op_contract.checkedPosDimU32(yhf.shape[1]) != n) {
                return error.InvalidShape;
            }
            if (yof.ndim != 1 or try op_contract.checkedPosDimU32(yof.shape[0]) < 1) return error.InvalidShape;
            const row_words: u32 = ceilDivPos(y_rows, 32);
            if (yrf.ndim != 1 or try op_contract.checkedPosDimU32(yrf.shape[0]) < row_words) return error.InvalidShape;
            scat_elems = @as(u64, total_assignments);
            rw_elems = @as(u64, total_assignments);
            y_hi_elems = y_elems;
            y_ovf_elems = 1;
            y_row_ovf_elems = @as(u64, row_words);
        },
    }

    return .{
        .dims = .{
            .num_experts = num_experts,
            .total_assignments = total_assignments,
            .n = n,
            .k = k,
            .max_m_tiles_per_expert = scalars.max_m_tiles_per_expert,
        },
        .elems = .init(.{
            .expert_offsets = @as(u64, off_len),
            .token_indices = @as(u64, total_assignments),
            .x_in = x_elems,
            .w0 = w0_elems,
            .w1 = w1_elems,
            .w2 = w2_elems,
            .scatter_indices = scat_elems,
            .route_weights = rw_elems,
            .y_out = y_elems,
            .y_hi = y_hi_elems,
            .y_ovf = y_ovf_elems,
            .y_row_ovf = y_row_ovf_elems,
        }),
    };
}

const SHARED_MOE_CONTRACT_ARGS: std.enums.EnumArray(MoeArg, op_contract.ArgContract(MoeRoute)) = .init(.{
    .expert_offsets = .{
        .role = .buffer_ro,
        .required = true,
        .rank = op_contract.Rank.exact(1),
        .dtypes = op_contract.DTypeSet.only(.uint32),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .token_indices = .{
        .role = .buffer_ro,
        .required = true,
        .rank = op_contract.Rank.exact(1),
        .dtypes = op_contract.DTypeSet.only(.uint32),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .x_in = .{
        .role = .buffer_ro,
        .required = true,
        .rank = op_contract.Rank.exact(2),
        .dtypes = op_contract.DTypeSet.only(.bfloat16),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .w0 = .{
        .role = .buffer_ro,
        .required = true,
        .rank = op_contract.Rank.range(1, 3),
        .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .uint32, .uint8 }),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .w1 = .{
        .role = .buffer_ro,
        .required = false,
        .rank = op_contract.Rank.range(1, 3),
        .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32 }),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .w2 = .{
        .role = .buffer_ro,
        .required = false,
        .rank = op_contract.Rank.range(1, 3),
        .dtypes = op_contract.DTypeSet.only(.bfloat16),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .scatter_indices = .{
        .role = .buffer_ro,
        .required = false,
        .rank = op_contract.Rank.exact(1),
        .dtypes = op_contract.DTypeSet.only(.uint32),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .route_weights = .{
        .role = .buffer_ro,
        .required = false,
        .rank = op_contract.Rank.exact(1),
        .dtypes = op_contract.DTypeSet.only(.float32),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .y_out = .{
        .role = .buffer_rw,
        .required = true,
        .rank = op_contract.Rank.exact(2),
        .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .int32 }),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .y_hi = .{
        .role = .buffer_rw,
        .required = false,
        .rank = op_contract.Rank.exact(2),
        .dtypes = op_contract.DTypeSet.only(.int32),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .y_ovf = .{
        .role = .buffer_rw,
        .required = false,
        .rank = op_contract.Rank.exact(1),
        .dtypes = op_contract.DTypeSet.only(.uint32),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .at_least,
        .in_place_with = null,
    },
    .y_row_ovf = .{
        .role = .buffer_rw,
        .required = false,
        .rank = op_contract.Rank.exact(1),
        .dtypes = op_contract.DTypeSet.only(.uint32),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .at_least,
        .in_place_with = null,
    },
});

/// Build a single-kernel `op_contract` for one composable NAX BF16 MoE grouped-GEMM graph.
pub fn moeGraphContract(comptime graph_id: MoeGraphId) op_contract.OpContract(
    MoeArg,
    MoeRoute,
    MoeContractScalars,
    MoeDims,
) {
    const sym: [:0]const u8 = SUPPORTED_MOE_COMPOSITIONS[@intFromEnum(graph_id)].kernel_symbol;
    return .{
        .args = SHARED_MOE_CONTRACT_ARGS,
        .kernels = .init(.{
            .metal = &.{sym},
        }),
        .dims = moeDims,
    };
}

comptime {
    @setEvalBranchQuota(20_000);
    for (std.enums.values(MoeGraphId)) |gid| {
        const c = moeGraphContract(gid);
        op_contract.assertValidDecl(&c);
    }
}

fn validateForMoeGraph(
    graph_id: MoeGraphId,
    facts: *const op_contract.Facts(MoeArg),
    scalars: MoeContractScalars,
) op_contract.Error!op_contract.Validated(MoeRoute, MoeDims) {
    comptime {
        @setEvalBranchQuota(20_000);
    }
    return switch (graph_id) {
        inline else => |gid| blk: {
            const c = comptime moeGraphContract(gid);
            break :blk op_contract.validate(&c, .metal, facts, scalars);
        },
    };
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

fn bufSlot(comptime root: fusion.tree.Root, comptime name: []const u8) u32 {
    return comptime optBufSlot(root, name) orelse @compileError("unknown nax_bf16 MoE buffer operand: " ++ name);
}

fn paramsSlot(comptime root: fusion.tree.Root) u32 {
    return comptime blk: {
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        break :blk abi.params_buffer_index;
    };
}

fn encodeMoeGraph(
    comptime root: fusion.tree.Root,
    enc: *qs.Encoder,
    v: op_contract.Validated(MoeRoute, MoeDims),
    pso: qs.Pipeline,
    plan: MoeDispatchPlan,
    routing: MoeRoutingSpec,
    x: qs.Tensor,
    weight: MoeWeightSpec,
    epilogue: MoeEpilogueSpec,
    y_out: qs.Tensor,
) qs.Error!void {
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(routing.expert_offsets, comptime bufSlot(root, "expert_offsets"));
    try enc.setTensorReadOnly(routing.token_indices, comptime bufSlot(root, "token_indices"));
    try enc.setTensorReadOnly(x, comptime bufSlot(root, "x_in"));
    switch (weight) {
        .dense_bf16_nt => |w| {
            if (comptime optBufSlot(root, "w_in")) |slot| try enc.setTensorReadOnly(w.weight, slot);
        },
        .mlx_q4_g64 => |w| {
            if (comptime optBufSlot(root, "w_q")) |slot| try enc.setTensorReadOnly(w.qweight, slot);
            if (comptime optBufSlot(root, "w_scales")) |slot| try enc.setTensorReadOnly(w.scales, slot);
            if (comptime optBufSlot(root, "w_biases")) |slot| try enc.setTensorReadOnly(w.biases, slot);
        },
        .fp8_block128 => |w| {
            if (comptime optBufSlot(root, "w_fp8")) |slot| try enc.setTensorReadOnly(w.qweight, slot);
            if (comptime optBufSlot(root, "w_scales")) |slot| try enc.setTensorReadOnly(w.scales, slot);
        },
        .mxfp4 => |w| {
            if (comptime optBufSlot(root, "w_blocks")) |slot| try enc.setTensorReadOnly(w.blocks, slot);
        },
    }
    switch (epilogue) {
        .grouped_bf16 => {
            if (comptime optBufSlot(root, "y_out")) |slot| try enc.setTensor(y_out, slot);
        },
        .weighted_scatter_f32 => unreachable,
        .det_i32_scatter => |sc| {
            if (comptime optBufSlot(root, "scatter_indices")) |slot| try enc.setTensorReadOnly(sc.scatter_indices, slot);
            if (comptime optBufSlot(root, "route_weights")) |slot| try enc.setTensorReadOnly(sc.route_weights, slot);
            if (comptime optBufSlot(root, "y_hi")) |slot| try enc.setTensor(sc.y_hi, slot);
            if (comptime optBufSlot(root, "y_ovf")) |slot| try enc.setTensor(sc.y_ovf, slot);
            if (comptime optBufSlot(root, "y_row_ovf")) |slot| try enc.setTensor(sc.y_row_ovf, slot);
            if (comptime optBufSlot(root, "y_acc")) |slot| try enc.setTensor(y_out, slot);
        },
    }
    try enc.setValue(NaxBf16MoeParams, &plan.params, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, plan.grid, plan.tg);
}

/// Validate MoE grouped-GEMM tensors/routing/aliasing via `op_contract`, compile and
/// occupancy-gate the live Metal PSO, and encode the grouped-GEMM dispatch.
pub fn encodeMoe(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    routing: MoeRoutingSpec,
    x: qs.Tensor,
    weight: MoeWeightSpec,
    epilogue: MoeEpilogueSpec,
    y_out: qs.Tensor,
    max_m_tiles_per_expert: u32,
) disp.DispatchError!MoeDispatchResult {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) {
        return error.UnsupportedOperation;
    }

    const selection = try selectMoeGraph(weight.format(), epilogue.kind());

    const w0_facts: op_contract.ArgFacts = switch (weight) {
        .dense_bf16_nt => |w| w.weight.facts(),
        .mlx_q4_g64 => |w| w.qweight.facts(),
        .fp8_block128 => |w| w.qweight.facts(),
        .mxfp4 => |w| w.blocks.facts(),
    };
    const w1_facts: ?op_contract.ArgFacts = switch (weight) {
        .mlx_q4_g64 => |w| w.scales.facts(),
        .fp8_block128 => |w| w.scales.facts(),
        .dense_bf16_nt, .mxfp4 => null,
    };
    const w2_facts: ?op_contract.ArgFacts = switch (weight) {
        .mlx_q4_g64 => |w| w.biases.facts(),
        .dense_bf16_nt, .fp8_block128, .mxfp4 => null,
    };
    const scat_facts: ?op_contract.ArgFacts = switch (epilogue) {
        .grouped_bf16 => null,
        .weighted_scatter_f32 => |sc| sc.scatter_indices.facts(),
        .det_i32_scatter => |sc| sc.scatter_indices.facts(),
    };
    const rw_facts: ?op_contract.ArgFacts = switch (epilogue) {
        .grouped_bf16 => null,
        .weighted_scatter_f32 => |sc| sc.route_weights.facts(),
        .det_i32_scatter => |sc| sc.route_weights.facts(),
    };
    const y_hi_facts: ?op_contract.ArgFacts = switch (epilogue) {
        .det_i32_scatter => |sc| sc.y_hi.facts(),
        else => null,
    };
    const y_ovf_facts: ?op_contract.ArgFacts = switch (epilogue) {
        .det_i32_scatter => |sc| sc.y_ovf.facts(),
        else => null,
    };
    const y_row_ovf_facts: ?op_contract.ArgFacts = switch (epilogue) {
        .det_i32_scatter => |sc| sc.y_row_ovf.facts(),
        else => null,
    };

    const facts: op_contract.Facts(MoeArg) = .init(.{
        .expert_offsets = routing.expert_offsets.facts(),
        .token_indices = routing.token_indices.facts(),
        .x_in = x.facts(),
        .w0 = w0_facts,
        .w1 = w1_facts,
        .w2 = w2_facts,
        .scatter_indices = scat_facts,
        .route_weights = rw_facts,
        .y_out = y_out.facts(),
        .y_hi = y_hi_facts,
        .y_ovf = y_ovf_facts,
        .y_row_ovf = y_row_ovf_facts,
    });
    const v = try validateForMoeGraph(selection.graph_id, &facts, .{
        .weight_format = weight.format(),
        .epilogue = epilogue.kind(),
        .max_m_tiles_per_expert = max_m_tiles_per_expert,
    });

    const plan = try planMoeDispatch(
        weight.format(),
        epilogue.kind(),
        v.dims.num_experts,
        v.dims.total_assignments,
        v.dims.n,
        v.dims.k,
        v.dims.max_m_tiles_per_expert,
    );
    const compiled = try compileAndValidateMoePipeline(dev, cache, selection);

    switch (selection.graph_id) {
        .moe_nt_bf16 => try encodeMoeGraph(
            graphs.graph_nax_bf16_moe_nt_bf16.single,
            enc,
            v,
            compiled.pso,
            plan,
            routing,
            x,
            weight,
            epilogue,
            y_out,
        ),
        .moe_nt_scatter_det_i32 => try encodeMoeGraph(
            graphs.graph_nax_bf16_moe_nt_scatter_det_i32.single,
            enc,
            v,
            compiled.pso,
            plan,
            routing,
            x,
            weight,
            epilogue,
            y_out,
        ),
        .moe_q4_g64_bf16 => try encodeMoeGraph(
            graphs.graph_nax_bf16_moe_q4_g64_bf16.single,
            enc,
            v,
            compiled.pso,
            plan,
            routing,
            x,
            weight,
            epilogue,
            y_out,
        ),
        .moe_q4_g64_scatter_det_i32 => try encodeMoeGraph(
            graphs.graph_nax_bf16_moe_q4_g64_scatter_det_i32.single,
            enc,
            v,
            compiled.pso,
            plan,
            routing,
            x,
            weight,
            epilogue,
            y_out,
        ),
    }

    return .{
        .plan = plan,
        .metrics = compiled.metrics,
    };
}

// ── Host Unit Tests ──────────────────────────────────────────────────────────

test "nax_bf16 moe dispatch: zero defaults on all public MoE descriptor and contract structs" {
    inline for (.{
        MoeScatterEpilogue,
        MoeDetI32ScatterEpilogue,
        MoeRoutingSpec,
        MoeGraphSelection,
        MoeDispatchPlan,
        MoeDispatchResult,
        MoeContractScalars,
        MoeDims,
        NaxBf16MoeParams,
    }) |T| {
        const si = @typeInfo(T).@"struct";
        inline for (si.field_attrs) |fa| {
            try std.testing.expect(fa.default_value_ptr == null);
        }
    }
}

test "nax_bf16 moe dispatch: selectMoeGraph covers all 4 deterministic compositions and refuses float atomics" {
    var supported: usize = 0;
    var unsupported: usize = 0;
    for (std.enums.values(MoeWeightFormat)) |wf| {
        for (std.enums.values(MoeEpilogueKind)) |ep| {
            if (selectMoeGraph(wf, ep)) |sel| {
                supported += 1;
                const bundle = moeKernelBundle(sel.graph_id);
                try std.testing.expectEqualStrings(sel.kernel_symbol, bundle.fn_name_z);
                try std.testing.expect(bundle.msl_source != null and bundle.msl_source.?.len > 0);
            } else |err| {
                try std.testing.expectEqual(error.UnsupportedComposition, err);
                unsupported += 1;
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 4), supported);
    try std.testing.expectEqual(@as(usize, 8), unsupported);
    try std.testing.expectError(error.UnsupportedComposition, selectMoeGraph(.mlx_q4_g64, .weighted_scatter_f32));
    try std.testing.expectError(error.UnsupportedComposition, selectMoeGraph(.dense_bf16_nt, .weighted_scatter_f32));
    try std.testing.expectError(error.UnsupportedComposition, selectMoeGraph(.fp8_block128, .det_i32_scatter));
}

test "nax_bf16 moe dispatch: planMoeDispatch grid math and op_contract headless validation" {
    const plan = try planMoeDispatch(.mlx_q4_g64, .det_i32_scatter, 4, 24, 135, 128, 2);
    try std.testing.expectEqual([3]u32{ 3, 2, 4 }, plan.grid);
    try std.testing.expectEqual([3]u32{ 32, 4, 1 }, plan.tg);
    try std.testing.expectEqual(@as(u32, 4), plan.params.num_experts);
    try std.testing.expectEqual(@as(u32, 24), plan.params.total_assignments);
    try std.testing.expectEqual(@as(u32, 135), plan.params.n_dim);
    try std.testing.expectEqual(@as(u32, 128), plan.params.k_dim);

    try std.testing.expectError(error.InvalidShape, planMoeDispatch(.mlx_q4_g64, .grouped_bf16, 4, 16, 64, 32, 1));
    try std.testing.expectError(error.InvalidShape, planMoeDispatch(.dense_bf16_nt, .grouped_bf16, 0, 16, 64, 64, 1));
    try std.testing.expectError(error.InvalidShape, planMoeDispatch(.dense_bf16_nt, .grouped_bf16, 4, 16, 64, 64, 0));

    // Headless op_contract check for MoE Q4_G64 grouped_bf16
    const off_t = try qs.Tensor.initContiguous(@ptrFromInt(0x1000), 0, null, &.{5}, .uint32);
    const tok_t = try qs.Tensor.initContiguous(@ptrFromInt(0x2000), 0, null, &.{18}, .uint32);
    const x_t = try qs.Tensor.initContiguous(@ptrFromInt(0x3000), 0, null, &.{ 10, 128 }, .bfloat16);
    const wq_t = try qs.Tensor.initContiguous(@ptrFromInt(0x4000), 0, null, &.{ 4, 135, 16 }, .uint32);
    const ws_t = try qs.Tensor.initContiguous(@ptrFromInt(0x5000), 0, null, &.{ 4, 135, 2 }, .bfloat16);
    const wb_t = try qs.Tensor.initContiguous(@ptrFromInt(0x5800), 0, null, &.{ 4, 135, 2 }, .bfloat16);
    const y_t = try qs.Tensor.initContiguous(@ptrFromInt(0x6000), 0, null, &.{ 18, 135 }, .bfloat16);

    const facts: op_contract.Facts(MoeArg) = .init(.{
        .expert_offsets = off_t.facts(),
        .token_indices = tok_t.facts(),
        .x_in = x_t.facts(),
        .w0 = wq_t.facts(),
        .w1 = ws_t.facts(),
        .w2 = wb_t.facts(),
        .scatter_indices = null,
        .route_weights = null,
        .y_out = y_t.facts(),
        .y_hi = null,
        .y_ovf = null,
        .y_row_ovf = null,
    });
    const c_q4 = comptime moeGraphContract(.moe_q4_g64_bf16);
    const v = try op_contract.validate(&c_q4, .metal, &facts, .{
        .weight_format = .mlx_q4_g64,
        .epilogue = .grouped_bf16,
        .max_m_tiles_per_expert = 1,
    });
    try std.testing.expectEqual(@as(u32, 4), v.dims.num_experts);
    try std.testing.expectEqual(@as(u32, 18), v.dims.total_assignments);
    try std.testing.expectEqual(@as(u32, 135), v.dims.n);
    try std.testing.expectEqual(@as(u32, 128), v.dims.k);
    try op_contract.checkBind(v.ticket(), op_contract.pipelineKernelId(fusion_gen.nax_bf16_moe_q4_g64_bf16_metal_fn));
    try std.testing.expectError(
        error.UnvalidatedDispatch,
        op_contract.checkBind(v.ticket(), op_contract.pipelineKernelId(fusion_gen.nax_bf16_moe_nt_bf16_metal_fn)),
    );

    // Headless op_contract check for MoE Q4_G64 det_i32_scatter (incl. non-aliasing & dtype refusal)
    const scat_t = try qs.Tensor.initContiguous(@ptrFromInt(0x7000), 0, null, &.{18}, .uint32);
    const rw_t = try qs.Tensor.initContiguous(@ptrFromInt(0x8000), 0, null, &.{18}, .float32);
    const y_acc_t = try qs.Tensor.initContiguous(@ptrFromInt(0x9000), 0, null, &.{ 10, 135 }, .int32);
    const y_hi_t = try qs.Tensor.initContiguous(@ptrFromInt(0xA000), 0, null, &.{ 10, 135 }, .int32);
    const y_ovf_t = try qs.Tensor.initContiguous(@ptrFromInt(0xB000), 0, null, &.{1}, .uint32);
    const y_rovf_t = try qs.Tensor.initContiguous(@ptrFromInt(0xC000), 0, null, &.{1}, .uint32);
    const det_facts: op_contract.Facts(MoeArg) = .init(.{
        .expert_offsets = off_t.facts(),
        .token_indices = tok_t.facts(),
        .x_in = x_t.facts(),
        .w0 = wq_t.facts(),
        .w1 = ws_t.facts(),
        .w2 = wb_t.facts(),
        .scatter_indices = scat_t.facts(),
        .route_weights = rw_t.facts(),
        .y_out = y_acc_t.facts(),
        .y_hi = y_hi_t.facts(),
        .y_ovf = y_ovf_t.facts(),
        .y_row_ovf = y_rovf_t.facts(),
    });
    const c_q4_det = comptime moeGraphContract(.moe_q4_g64_scatter_det_i32);
    const vd = try op_contract.validate(&c_q4_det, .metal, &det_facts, .{
        .weight_format = .mlx_q4_g64,
        .epilogue = .det_i32_scatter,
        .max_m_tiles_per_expert = 1,
    });
    try op_contract.checkBind(vd.ticket(), op_contract.pipelineKernelId(fusion_gen.nax_bf16_moe_q4_g64_scatter_det_i32_metal_fn));
    var alias_facts = det_facts;
    alias_facts.set(.y_hi, y_acc_t.facts());
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&c_q4_det, .metal, &alias_facts, .{
        .weight_format = .mlx_q4_g64,
        .epilogue = .det_i32_scatter,
        .max_m_tiles_per_expert = 1,
    }));

    // Q31.22 headroom guard: refuse total_assignments > y_rows * 15 (e.g. 16 assignments for 1 token).
    const y_acc_1 = try qs.Tensor.initContiguous(@ptrFromInt(0xD000), 0, null, &.{ 1, 135 }, .int32);
    const y_hi_1 = try qs.Tensor.initContiguous(@ptrFromInt(0xE000), 0, null, &.{ 1, 135 }, .int32);
    var ovf_topk_facts = det_facts;
    ovf_topk_facts.set(.y_out, y_acc_1.facts());
    ovf_topk_facts.set(.y_hi, y_hi_1.facts());
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&c_q4_det, .metal, &ovf_topk_facts, .{
        .weight_format = .mlx_q4_g64,
        .epilogue = .det_i32_scatter,
        .max_m_tiles_per_expert = 1,
    }));
}
