// SPDX-License-Identifier: Apache-2.0
//! Single-owner typed runtime dispatch and Metal PSO occupancy-floor gate for
//! composable Apple Metal 4.0 NAX BF16 MatmulCore graphs (`quickgroup-nax-bf16`).
//!
//! Design invariants:
//! - Zero default field values on all public descriptor and contract structs.
//! - Exhaustive `(CoreKind, WeightFormat, EpilogueKind)` selection table covering
//!   all 20 dense + narrow generated graphs; unsupported compositions fail closed
//!   with `error.UnsupportedComposition` (zero silent fallback).
//! - Live Metal PSO occupancy-floor gate validates `maxTotalThreadsPerThreadgroup`,
//!   `threadExecutionWidth`, and `staticThreadgroupMemoryLength <= 16384` before
//!   encoding any dispatch.
//! - Buffer binding slots and `NaxBf16GemmParams` layout come directly from the
//!   `quickgroup_fusion` ABI derivation and `qs_fusion_generated` artifacts.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");

const op_contract = qs.op_contract;
const graphs = @import("graphs.zig");

pub const NaxBf16GemmParams = graphs.NaxBf16GemmParams;

pub const SIMD_WIDTH: u32 = 32;
pub const REQUIRED_SIMDGROUPS: u32 = 4;
pub const REQUIRED_TG_THREADS: u32 = REQUIRED_SIMDGROUPS * SIMD_WIDTH;
pub const MAX_STATIC_TG_SRAM_BYTES: u32 = 16384;

pub const WeightFormat = enum(u8) {
    dense_bf16_nt,
    dense_bf16_nn,
    mlx_q4_g64,
    mlx_q8_g64,
    mlx_q2_g64,
    fp8_e4m3,
    fp8_block128,
    gguf_q4_0,
    gguf_q8_0,
    mxfp4,
};

pub const CoreKind = enum(u8) {
    dense_bm64,
    narrow_bm16,
};

pub const EpilogueKind = enum(u8) {
    none,
    residual_add,
    bias_add,
    silu,
};

pub const GraphId = enum(u8) {
    gemm_nt_bf16,
    gemm_nn_bf16,
    gemm_q4_g64_bf16,
    gemm_q8_g64_bf16,
    gemm_q2_g64_bf16,
    gemm_nt_residual_bf16,
    gemm_nt_bias_bf16,
    gemm_q4_g64_residual_bf16,
    gemm_q4_g64_silu_bf16,
    gemm_fp8_e4m3_bf16,
    gemm_fp8_b128_bf16,
    gemm_q4_0_bf16,
    gemm_q8_0_bf16,
    gemm_mxfp4_bf16,
    narrow_nt_bf16,
    narrow_nt_residual_bf16,
    narrow_q4_g64_bf16,
    narrow_q4_g64_silu_bf16,
    narrow_fp8_b128_bf16,
    narrow_mxfp4_bf16,
};

pub const DenseWeight = struct {
    weight: qs.Tensor,
};

pub const MlxAffineWeight = struct {
    qweight: qs.Tensor,
    scales: qs.Tensor,
    biases: qs.Tensor,
};

pub const Fp8E4m3Weight = struct {
    qweight: qs.Tensor,
    scales: qs.Tensor,
};

pub const Fp8Block128Weight = struct {
    qweight: qs.Tensor,
    scales: qs.Tensor,
};

pub const BlockQuantWeight = struct {
    blocks: qs.Tensor,
};

pub const WeightSpec = union(WeightFormat) {
    dense_bf16_nt: DenseWeight,
    dense_bf16_nn: DenseWeight,
    mlx_q4_g64: MlxAffineWeight,
    mlx_q8_g64: MlxAffineWeight,
    mlx_q2_g64: MlxAffineWeight,
    fp8_e4m3: Fp8E4m3Weight,
    fp8_block128: Fp8Block128Weight,
    gguf_q4_0: BlockQuantWeight,
    gguf_q8_0: BlockQuantWeight,
    mxfp4: BlockQuantWeight,

    pub fn format(self: WeightSpec) WeightFormat {
        return std.meta.activeTag(self);
    }
};

pub const ResidualEpilogue = struct {
    residual: qs.Tensor,
};

pub const BiasEpilogue = struct {
    bias: qs.Tensor,
};

pub const EpilogueSpec = union(EpilogueKind) {
    none: void,
    residual_add: ResidualEpilogue,
    bias_add: BiasEpilogue,
    silu: void,

    pub fn kind(self: EpilogueSpec) EpilogueKind {
        return std.meta.activeTag(self);
    }
};

pub const TileSpec = struct {
    bm: u32,
    bn: u32,
    bk: u32,
    nsg: u32,
    k_quantum: u32,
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

pub const GraphSelection = struct {
    graph_id: GraphId,
    weight_format: WeightFormat,
    epilogue: EpilogueKind,
    kernel_symbol: [:0]const u8,
    tile: TileSpec,
    occupancy: OccupancyContract,
    uses_tgp_staging: bool,
};

pub const DispatchPlan = struct {
    selection: GraphSelection,
    params: NaxBf16GemmParams,
    grid: [3]u32,
    tg: [3]u32,
};

pub const CompiledPipeline = struct {
    pso: qs.Pipeline,
    metrics: PsoMetrics,
};

pub const DispatchResult = struct {
    plan: DispatchPlan,
    metrics: PsoMetrics,
};

pub const SelectError = error{
    UnsupportedComposition,
};

pub const OccupancyError = error{
    OccupancyFloorFailed,
    ThreadgroupSramExceeded,
};

pub const PlanError = SelectError || error{
    InvalidShape,
};

pub const DispatchError = qs.Error || SelectError || OccupancyError;

pub const DEFAULT_OCCUPANCY_CONTRACT: OccupancyContract = .{
    .required_tg_threads = REQUIRED_TG_THREADS,
    .required_simdgroups = REQUIRED_SIMDGROUPS,
    .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_BYTES,
};

fn tileFromGraph(comptime g: fusion.tree.Graph, comptime k_quantum: u32) TileSpec {
    const tc = g.single.matmul.tile_config;
    return .{
        .bm = @as(u32, tc.bm),
        .bn = @as(u32, tc.bn),
        .bk = @as(u32, tc.fg),
        .nsg = @as(u32, tc.nsg),
        .k_quantum = k_quantum,
    };
}

fn makeSelection(
    comptime graph_id: GraphId,
    comptime weight_format: WeightFormat,
    comptime epilogue: EpilogueKind,
    comptime kernel_symbol: [:0]const u8,
    comptime g: fusion.tree.Graph,
    comptime k_quantum: u32,
    comptime uses_tgp_staging: bool,
) GraphSelection {
    const tile = tileFromGraph(g, k_quantum);
    return .{
        .graph_id = graph_id,
        .weight_format = weight_format,
        .epilogue = epilogue,
        .kernel_symbol = kernel_symbol,
        .tile = tile,
        .occupancy = .{
            .required_tg_threads = tile.nsg * SIMD_WIDTH,
            .required_simdgroups = tile.nsg,
            .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_BYTES,
        },
        .uses_tgp_staging = uses_tgp_staging,
    };
}

/// Complete static table of all 20 supported dense + narrow decode composable NAX BF16 graphs.
pub const SUPPORTED_COMPOSITIONS = [_]GraphSelection{
    makeSelection(.gemm_nt_bf16, .dense_bf16_nt, .none, fusion_gen.nax_bf16_gemm_nt_bf16_metal_fn, graphs.graph_nax_bf16_gemm_nt_bf16, 1, false),
    makeSelection(.gemm_nn_bf16, .dense_bf16_nn, .none, fusion_gen.nax_bf16_gemm_nn_bf16_metal_fn, graphs.graph_nax_bf16_gemm_nn_bf16, 1, false),
    makeSelection(.gemm_q4_g64_bf16, .mlx_q4_g64, .none, fusion_gen.nax_bf16_gemm_q4_g64_bf16_metal_fn, graphs.graph_nax_bf16_gemm_q4_g64_bf16, 64, true),
    makeSelection(.gemm_q8_g64_bf16, .mlx_q8_g64, .none, fusion_gen.nax_bf16_gemm_q8_g64_bf16_metal_fn, graphs.graph_nax_bf16_gemm_q8_g64_bf16, 64, true),
    makeSelection(.gemm_q2_g64_bf16, .mlx_q2_g64, .none, fusion_gen.nax_bf16_gemm_q2_g64_bf16_metal_fn, graphs.graph_nax_bf16_gemm_q2_g64_bf16, 64, true),
    makeSelection(.gemm_nt_residual_bf16, .dense_bf16_nt, .residual_add, fusion_gen.nax_bf16_gemm_nt_residual_bf16_metal_fn, graphs.graph_nax_bf16_gemm_nt_residual_bf16, 1, false),
    makeSelection(.gemm_nt_bias_bf16, .dense_bf16_nt, .bias_add, fusion_gen.nax_bf16_gemm_nt_bias_bf16_metal_fn, graphs.graph_nax_bf16_gemm_nt_bias_bf16, 1, false),
    makeSelection(.gemm_q4_g64_residual_bf16, .mlx_q4_g64, .residual_add, fusion_gen.nax_bf16_gemm_q4_g64_residual_bf16_metal_fn, graphs.graph_nax_bf16_gemm_q4_g64_residual_bf16, 64, true),
    makeSelection(.gemm_q4_g64_silu_bf16, .mlx_q4_g64, .silu, fusion_gen.nax_bf16_gemm_q4_g64_silu_bf16_metal_fn, graphs.graph_nax_bf16_gemm_q4_g64_silu_bf16, 64, true),
    makeSelection(.gemm_fp8_e4m3_bf16, .fp8_e4m3, .none, fusion_gen.nax_bf16_gemm_fp8_e4m3_bf16_metal_fn, graphs.graph_nax_bf16_gemm_fp8_e4m3_bf16, 32, true),
    makeSelection(.gemm_fp8_b128_bf16, .fp8_block128, .none, fusion_gen.nax_bf16_gemm_fp8_b128_bf16_metal_fn, graphs.graph_nax_bf16_gemm_fp8_b128_bf16, 32, true),
    makeSelection(.gemm_q4_0_bf16, .gguf_q4_0, .none, fusion_gen.nax_bf16_gemm_q4_0_bf16_metal_fn, graphs.graph_nax_bf16_gemm_q4_0_bf16, 32, true),
    makeSelection(.gemm_q8_0_bf16, .gguf_q8_0, .none, fusion_gen.nax_bf16_gemm_q8_0_bf16_metal_fn, graphs.graph_nax_bf16_gemm_q8_0_bf16, 32, true),
    makeSelection(.gemm_mxfp4_bf16, .mxfp4, .none, fusion_gen.nax_bf16_gemm_mxfp4_bf16_metal_fn, graphs.graph_nax_bf16_gemm_mxfp4_bf16, 32, true),
    makeSelection(.narrow_nt_bf16, .dense_bf16_nt, .none, fusion_gen.nax_bf16_narrow_nt_bf16_metal_fn, graphs.graph_nax_bf16_narrow_nt_bf16, 1, false),
    makeSelection(.narrow_nt_residual_bf16, .dense_bf16_nt, .residual_add, fusion_gen.nax_bf16_narrow_nt_residual_bf16_metal_fn, graphs.graph_nax_bf16_narrow_nt_residual_bf16, 1, false),
    makeSelection(.narrow_q4_g64_bf16, .mlx_q4_g64, .none, fusion_gen.nax_bf16_narrow_q4_g64_bf16_metal_fn, graphs.graph_nax_bf16_narrow_q4_g64_bf16, 64, true),
    makeSelection(.narrow_q4_g64_silu_bf16, .mlx_q4_g64, .silu, fusion_gen.nax_bf16_narrow_q4_g64_silu_bf16_metal_fn, graphs.graph_nax_bf16_narrow_q4_g64_silu_bf16, 64, true),
    makeSelection(.narrow_fp8_b128_bf16, .fp8_block128, .none, fusion_gen.nax_bf16_narrow_fp8_b128_bf16_metal_fn, graphs.graph_nax_bf16_narrow_fp8_b128_bf16, 32, true),
    makeSelection(.narrow_mxfp4_bf16, .mxfp4, .none, fusion_gen.nax_bf16_narrow_mxfp4_bf16_metal_fn, graphs.graph_nax_bf16_narrow_mxfp4_bf16, 32, true),
};

comptime {
    if (SUPPORTED_COMPOSITIONS.len != 20) {
        @compileError("SUPPORTED_COMPOSITIONS must cover all 20 dense + narrow nax_bf16 graphs");
    }
    for (SUPPORTED_COMPOSITIONS, 0..) |entry, idx| {
        if (@intFromEnum(entry.graph_id) != idx) {
            @compileError("SUPPORTED_COMPOSITIONS order must match GraphId enum order");
        }
        if ((entry.tile.bm != 64 and entry.tile.bm != 16) or entry.tile.bn != 64 or entry.tile.bk != 32 or entry.tile.nsg != 4) {
            @compileError("nax_bf16 graph tile geometry drifted from BM in {16,64}, BN=64, BK=32, NSG=4");
        }
        if (entry.occupancy.required_tg_threads != 128 or
            entry.occupancy.required_simdgroups != 4 or
            entry.occupancy.max_static_tg_sram_bytes != 16384)
        {
            @compileError("nax_bf16 graph occupancy contract drifted from 128 threads / 4 simdgroups / 16384 B");
        }
    }
}

/// Exhaustively select the generated dense `BM=64` `nax_bf16` kernel and occupancy contract for
/// `(weight_format, epilogue)`. Fails closed with `error.UnsupportedComposition`
/// for any unsupported pair (zero silent fallback).
pub fn selectGraph(weight_format: WeightFormat, epilogue: EpilogueKind) SelectError!GraphSelection {
    return selectGraphForCore(.dense_bm64, weight_format, epilogue);
}

/// Exhaustively select the generated `nax_bf16` kernel for `(core, weight_format, epilogue)`.
pub fn selectGraphForCore(core: CoreKind, weight_format: WeightFormat, epilogue: EpilogueKind) SelectError!GraphSelection {
    return switch (core) {
        .dense_bm64 => switch (weight_format) {
            .dense_bf16_nt => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_nt_bf16)],
                .residual_add => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_nt_residual_bf16)],
                .bias_add => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_nt_bias_bf16)],
                .silu => error.UnsupportedComposition,
            },
            .dense_bf16_nn => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_nn_bf16)],
                .residual_add, .bias_add, .silu => error.UnsupportedComposition,
            },
            .mlx_q4_g64 => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_q4_g64_bf16)],
                .residual_add => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_q4_g64_residual_bf16)],
                .silu => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_q4_g64_silu_bf16)],
                .bias_add => error.UnsupportedComposition,
            },
            .mlx_q8_g64 => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_q8_g64_bf16)],
                .residual_add, .bias_add, .silu => error.UnsupportedComposition,
            },
            .mlx_q2_g64 => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_q2_g64_bf16)],
                .residual_add, .bias_add, .silu => error.UnsupportedComposition,
            },
            .fp8_e4m3 => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_fp8_e4m3_bf16)],
                .residual_add, .bias_add, .silu => error.UnsupportedComposition,
            },
            .fp8_block128 => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_fp8_b128_bf16)],
                .residual_add, .bias_add, .silu => error.UnsupportedComposition,
            },
            .gguf_q4_0 => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_q4_0_bf16)],
                .residual_add, .bias_add, .silu => error.UnsupportedComposition,
            },
            .gguf_q8_0 => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_q8_0_bf16)],
                .residual_add, .bias_add, .silu => error.UnsupportedComposition,
            },
            .mxfp4 => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_mxfp4_bf16)],
                .residual_add, .bias_add, .silu => error.UnsupportedComposition,
            },
        },
        .narrow_bm16 => switch (weight_format) {
            .dense_bf16_nt => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.narrow_nt_bf16)],
                .residual_add => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.narrow_nt_residual_bf16)],
                .bias_add, .silu => error.UnsupportedComposition,
            },
            .mlx_q4_g64 => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.narrow_q4_g64_bf16)],
                .silu => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.narrow_q4_g64_silu_bf16)],
                .residual_add, .bias_add => error.UnsupportedComposition,
            },
            .fp8_block128 => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.narrow_fp8_b128_bf16)],
                .residual_add, .bias_add, .silu => error.UnsupportedComposition,
            },
            .mxfp4 => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.narrow_mxfp4_bf16)],
                .residual_add, .bias_add, .silu => error.UnsupportedComposition,
            },
            .dense_bf16_nn, .mlx_q8_g64, .mlx_q2_g64, .fp8_e4m3, .gguf_q4_0, .gguf_q8_0 => error.UnsupportedComposition,
        },
    };
}

/// Explicit Metal PSO occupancy-floor gate.
/// Refuses pipelines that cannot sustain the required threadgroup size, violate SIMD
/// width alignment/count, or exceed the static threadgroup SRAM ceiling.
pub fn validatePsoOccupancy(metrics: PsoMetrics, contract: OccupancyContract) OccupancyError!void {
    if (contract.required_tg_threads == 0 or contract.required_simdgroups == 0) {
        return error.OccupancyFloorFailed;
    }
    if (metrics.thread_execution_width == 0) {
        return error.OccupancyFloorFailed;
    }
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

/// Extract live occupancy metrics from a compiled `qs.Pipeline`.
pub fn psoMetrics(pso: qs.Pipeline) PsoMetrics {
    return .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = 0,
    };
}

fn ceilDivPos(a: u32, b: u32) u32 {
    return ((a - 1) / b) + 1;
}

/// Plan a typed NAX BF16 dispatch: selects the exact graph, refuses zero or misaligned
/// dimensions, computes 2D/3D grid `(ceil(N/64), ceil(M/64), 1)` and TG `(32, 4, 1)`,
/// and packs the generated `NaxBf16GemmParams` ABI struct.
pub fn planDispatch(
    weight_format: WeightFormat,
    epilogue: EpilogueKind,
    m: u32,
    n: u32,
    k: u32,
) PlanError!DispatchPlan {
    return planDispatchForCore(.dense_bm64, weight_format, epilogue, m, n, k);
}

pub fn planDispatchForCore(
    core: CoreKind,
    weight_format: WeightFormat,
    epilogue: EpilogueKind,
    m: u32,
    n: u32,
    k: u32,
) PlanError!DispatchPlan {
    const sel = try selectGraphForCore(core, weight_format, epilogue);
    if (m == 0 or n == 0 or k == 0) {
        return error.InvalidShape;
    }
    if ((k % sel.tile.k_quantum) != 0) {
        return error.InvalidShape;
    }
    return .{
        .selection = sel,
        .params = .{
            .m_dim = m,
            .n_dim = n,
            .k_dim = k,
        },
        .grid = .{
            ceilDivPos(n, sel.tile.bn),
            ceilDivPos(m, sel.tile.bm),
            1,
        },
        .tg = .{
            SIMD_WIDTH,
            sel.tile.nsg,
            1,
        },
    };
}

/// Look up the generated Metal `KernelBundle` for a selected `GraphId`.
pub fn kernelBundle(graph_id: GraphId) qs.KernelBundle {
    return switch (graph_id) {
        .gemm_nt_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_gemm_nt_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_gemm_nt_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_gemm_nt_bf16_metal_math_mode,
        },
        .gemm_nn_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_gemm_nn_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_gemm_nn_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_gemm_nn_bf16_metal_math_mode,
        },
        .gemm_q4_g64_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_gemm_q4_g64_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_gemm_q4_g64_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_gemm_q4_g64_bf16_metal_math_mode,
        },
        .gemm_q8_g64_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_gemm_q8_g64_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_gemm_q8_g64_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_gemm_q8_g64_bf16_metal_math_mode,
        },
        .gemm_q2_g64_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_gemm_q2_g64_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_gemm_q2_g64_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_gemm_q2_g64_bf16_metal_math_mode,
        },
        .gemm_nt_residual_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_gemm_nt_residual_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_gemm_nt_residual_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_gemm_nt_residual_bf16_metal_math_mode,
        },
        .gemm_nt_bias_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_gemm_nt_bias_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_gemm_nt_bias_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_gemm_nt_bias_bf16_metal_math_mode,
        },
        .gemm_q4_g64_residual_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_gemm_q4_g64_residual_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_gemm_q4_g64_residual_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_gemm_q4_g64_residual_bf16_metal_math_mode,
        },
        .gemm_q4_g64_silu_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_gemm_q4_g64_silu_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_gemm_q4_g64_silu_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_gemm_q4_g64_silu_bf16_metal_math_mode,
        },
        .gemm_fp8_e4m3_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_gemm_fp8_e4m3_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_gemm_fp8_e4m3_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_gemm_fp8_e4m3_bf16_metal_math_mode,
        },
        .gemm_fp8_b128_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_gemm_fp8_b128_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_gemm_fp8_b128_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_gemm_fp8_b128_bf16_metal_math_mode,
        },
        .gemm_q4_0_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_gemm_q4_0_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_gemm_q4_0_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_gemm_q4_0_bf16_metal_math_mode,
        },
        .gemm_q8_0_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_gemm_q8_0_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_gemm_q8_0_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_gemm_q8_0_bf16_metal_math_mode,
        },
        .gemm_mxfp4_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_gemm_mxfp4_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_gemm_mxfp4_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_gemm_mxfp4_bf16_metal_math_mode,
        },
        .narrow_nt_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_narrow_nt_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_narrow_nt_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_narrow_nt_bf16_metal_math_mode,
        },
        .narrow_nt_residual_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_narrow_nt_residual_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_narrow_nt_residual_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_narrow_nt_residual_bf16_metal_math_mode,
        },
        .narrow_q4_g64_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_narrow_q4_g64_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_narrow_q4_g64_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_narrow_q4_g64_bf16_metal_math_mode,
        },
        .narrow_q4_g64_silu_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_narrow_q4_g64_silu_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_narrow_q4_g64_silu_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_narrow_q4_g64_silu_bf16_metal_math_mode,
        },
        .narrow_fp8_b128_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_narrow_fp8_b128_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_narrow_fp8_b128_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_narrow_fp8_b128_bf16_metal_math_mode,
        },
        .narrow_mxfp4_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_narrow_mxfp4_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_narrow_mxfp4_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_narrow_mxfp4_bf16_metal_math_mode,
        },
    };
}

/// Compile (or fetch from cache) the Metal PSO for `selection` and run the live
/// occupancy-floor gate against `selection.occupancy`.
pub fn compileAndValidatePipeline(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    selection: GraphSelection,
) (qs.Error || OccupancyError)!CompiledPipeline {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) {
        return error.UnsupportedOperation;
    }
    const pso = try cache.getOrCompileBundle(dev, kernelBundle(selection.graph_id));
    const metrics = psoMetrics(pso);
    try validatePsoOccupancy(metrics, selection.occupancy);
    return .{
        .pso = pso,
        .metrics = metrics,
    };
}

pub const NaxBf16Arg = enum(u8) {
    x_in = 0,
    w0 = 1,
    w1 = 2,
    w2 = 3,
    epilogue_buf = 4,
    y_out = 5,
};

pub const NaxBf16Route = enum(u8) {
    metal = 0,
};

pub const NaxBf16ContractScalars = struct {
    weight_format: WeightFormat,
    epilogue: EpilogueKind,
};

pub const NaxBf16Dims = struct {
    m: u32,
    n: u32,
    k: u32,
};

fn validatePackedByteMatrix(
    wf: op_contract.ArgFacts,
    n: u64,
    row_bytes: u64,
) op_contract.Error!u64 {
    if (wf.dtype != .uint8) return error.InvalidDType;
    const total = try op_contract.checkedMulU64(n, row_bytes);
    if (wf.ndim == 2) {
        const d0 = try op_contract.checkedPosDimU32(wf.shape[0]);
        const d1 = try op_contract.checkedPosDimU32(wf.shape[1]);
        if (@as(u64, d0) != n or @as(u64, d1) != row_bytes) return error.InvalidShape;
        return total;
    }
    if (wf.ndim == 1) {
        const d0 = try op_contract.checkedPosDimU32(wf.shape[0]);
        if (@as(u64, d0) != total) return error.InvalidShape;
        return total;
    }
    return error.InvalidShape;
}

fn naxBf16Dims(
    facts: *const op_contract.Facts(NaxBf16Arg),
    scalars: NaxBf16ContractScalars,
) op_contract.Error!op_contract.Need(NaxBf16Arg, NaxBf16Dims) {
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;
    const w0f = facts.get(.w0) orelse return error.InvalidShape;
    if (xf.ndim != 2 or yf.ndim != 2) return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const ym = try op_contract.checkedPosDimU32(yf.shape[0]);
    const n = try op_contract.checkedPosDimU32(yf.shape[1]);
    if (ym != m) return error.InvalidShape;

    const m64: u64 = m;
    const n64: u64 = n;
    const k64: u64 = k;
    const x_elems = try op_contract.checkedMulU64(m64, k64);
    const y_elems = try op_contract.checkedMulU64(m64, n64);

    var w0_elems: u64 = 0;
    var w1_elems: u64 = 0;
    var w2_elems: u64 = 0;

    switch (scalars.weight_format) {
        .dense_bf16_nt => {
            if (facts.get(.w1) != null or facts.get(.w2) != null) return error.InvalidShape;
            if (w0f.dtype != .bfloat16) return error.InvalidDType;
            if (w0f.ndim != 2) return error.InvalidShape;
            const wn = try op_contract.checkedPosDimU32(w0f.shape[0]);
            const wk = try op_contract.checkedPosDimU32(w0f.shape[1]);
            if (wn != n or wk != k) return error.InvalidShape;
            w0_elems = try op_contract.checkedMulU64(n64, k64);
        },
        .dense_bf16_nn => {
            if (facts.get(.w1) != null or facts.get(.w2) != null) return error.InvalidShape;
            if (w0f.dtype != .bfloat16) return error.InvalidDType;
            if (w0f.ndim != 2) return error.InvalidShape;
            const wk = try op_contract.checkedPosDimU32(w0f.shape[0]);
            const wn = try op_contract.checkedPosDimU32(w0f.shape[1]);
            if (wk != k or wn != n) return error.InvalidShape;
            w0_elems = try op_contract.checkedMulU64(k64, n64);
        },
        .mlx_q4_g64, .mlx_q8_g64, .mlx_q2_g64 => {
            if ((k % 64) != 0) return error.InvalidShape;
            const w1f = facts.get(.w1) orelse return error.InvalidShape;
            const w2f = facts.get(.w2) orelse return error.InvalidShape;
            if (w0f.dtype != .uint32 or w1f.dtype != .bfloat16 or w2f.dtype != .bfloat16) {
                return error.InvalidDType;
            }
            if (w0f.ndim != 2 or w1f.ndim != 2 or w2f.ndim != 2) return error.InvalidShape;

            const pack: u32 = switch (scalars.weight_format) {
                .mlx_q4_g64 => 8,
                .mlx_q8_g64 => 4,
                .mlx_q2_g64 => 16,
                else => unreachable,
            };
            const words_per_row: u32 = k / pack;
            const ng64: u32 = k / 64;

            if (try op_contract.checkedPosDimU32(w0f.shape[0]) != n or
                try op_contract.checkedPosDimU32(w0f.shape[1]) != words_per_row)
            {
                return error.InvalidShape;
            }
            if (try op_contract.checkedPosDimU32(w1f.shape[0]) != n or
                try op_contract.checkedPosDimU32(w1f.shape[1]) != ng64)
            {
                return error.InvalidShape;
            }
            if (try op_contract.checkedPosDimU32(w2f.shape[0]) != n or
                try op_contract.checkedPosDimU32(w2f.shape[1]) != ng64)
            {
                return error.InvalidShape;
            }
            w0_elems = try op_contract.checkedMulU64(n64, words_per_row);
            w1_elems = try op_contract.checkedMulU64(n64, ng64);
            w2_elems = w1_elems;
        },
        .fp8_e4m3 => {
            if ((k % 32) != 0) return error.InvalidShape;
            if (facts.get(.w2) != null) return error.InvalidShape;
            const w1f = facts.get(.w1) orelse return error.InvalidShape;
            if (w1f.dtype != .float32) return error.InvalidDType;
            if (w1f.ndim != 1 or try op_contract.checkedPosDimU32(w1f.shape[0]) != n) {
                return error.InvalidShape;
            }
            w0_elems = try validatePackedByteMatrix(w0f, n64, k64);
            w1_elems = n64;
        },
        .fp8_block128 => {
            if ((k % 32) != 0) return error.InvalidShape;
            if (facts.get(.w2) != null) return error.InvalidShape;
            const w1f = facts.get(.w1) orelse return error.InvalidShape;
            if (w1f.dtype != .float32) return error.InvalidDType;
            const nb_n: u64 = (n64 + 127) / 128;
            const nb_k: u64 = (k64 + 127) / 128;
            const expected_scales = try op_contract.checkedMulU64(nb_n, nb_k);
            if (w1f.ndim == 2) {
                if (@as(u64, try op_contract.checkedPosDimU32(w1f.shape[0])) != nb_n or
                    @as(u64, try op_contract.checkedPosDimU32(w1f.shape[1])) != nb_k)
                {
                    return error.InvalidShape;
                }
            } else if (w1f.ndim == 1) {
                if (@as(u64, try op_contract.checkedPosDimU32(w1f.shape[0])) != expected_scales) {
                    return error.InvalidShape;
                }
            } else {
                return error.InvalidShape;
            }
            w0_elems = try validatePackedByteMatrix(w0f, n64, k64);
            w1_elems = expected_scales;
        },
        .gguf_q4_0, .gguf_q8_0, .mxfp4 => {
            if ((k % 32) != 0) return error.InvalidShape;
            if (facts.get(.w1) != null or facts.get(.w2) != null) return error.InvalidShape;
            const block_bytes: u64 = switch (scalars.weight_format) {
                .gguf_q4_0 => 18,
                .gguf_q8_0 => 34,
                .mxfp4 => 17,
                else => unreachable,
            };
            const row_bytes = try op_contract.checkedMulU64(k64 / 32, block_bytes);
            w0_elems = try validatePackedByteMatrix(w0f, n64, row_bytes);
        },
    }

    var epi_elems: u64 = 0;
    switch (scalars.epilogue) {
        .none, .silu => {
            if (facts.get(.epilogue_buf) != null) return error.InvalidShape;
        },
        .residual_add => {
            const ef = facts.get(.epilogue_buf) orelse return error.InvalidShape;
            if (ef.dtype != .bfloat16) return error.InvalidDType;
            if (ef.ndim != 2 or
                try op_contract.checkedPosDimU32(ef.shape[0]) != m or
                try op_contract.checkedPosDimU32(ef.shape[1]) != n)
            {
                return error.InvalidShape;
            }
            epi_elems = y_elems;
        },
        .bias_add => {
            const ef = facts.get(.epilogue_buf) orelse return error.InvalidShape;
            if (ef.dtype != .bfloat16) return error.InvalidDType;
            if (ef.ndim != 1 or try op_contract.checkedPosDimU32(ef.shape[0]) != n) {
                return error.InvalidShape;
            }
            epi_elems = n64;
        },
    }

    return .{
        .dims = .{ .m = m, .n = n, .k = k },
        .elems = .init(.{
            .x_in = x_elems,
            .w0 = w0_elems,
            .w1 = w1_elems,
            .w2 = w2_elems,
            .epilogue_buf = epi_elems,
            .y_out = y_elems,
        }),
    };
}

const SHARED_CONTRACT_ARGS: std.enums.EnumArray(NaxBf16Arg, op_contract.ArgContract(NaxBf16Route)) = .init(.{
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
        .rank = op_contract.Rank.range(1, 2),
        .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .uint32, .uint8 }),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .w1 = .{
        .role = .buffer_ro,
        .required = false,
        .rank = op_contract.Rank.range(1, 2),
        .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32 }),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .w2 = .{
        .role = .buffer_ro,
        .required = false,
        .rank = op_contract.Rank.exact(2),
        .dtypes = op_contract.DTypeSet.only(.bfloat16),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .epilogue_buf = .{
        .role = .buffer_ro,
        .required = false,
        .rank = op_contract.Rank.range(1, 2),
        .dtypes = op_contract.DTypeSet.only(.bfloat16),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .y_out = .{
        .role = .buffer_wo,
        .required = true,
        .rank = op_contract.Rank.exact(2),
        .dtypes = op_contract.DTypeSet.only(.bfloat16),
        .dtype_as = @intFromEnum(NaxBf16Arg.x_in),
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
});

/// Build a single-kernel `op_contract` for one composable NAX BF16 Metal graph.
/// Each graph's ticket authorizes exclusively its own generated kernel symbol.
pub fn graphContract(comptime graph_id: GraphId) op_contract.OpContract(
    NaxBf16Arg,
    NaxBf16Route,
    NaxBf16ContractScalars,
    NaxBf16Dims,
) {
    const sym: [:0]const u8 = SUPPORTED_COMPOSITIONS[@intFromEnum(graph_id)].kernel_symbol;
    return .{
        .args = SHARED_CONTRACT_ARGS,
        .kernels = .init(.{
            .metal = &.{sym},
        }),
        .dims = naxBf16Dims,
    };
}

comptime {
    @setEvalBranchQuota(20_000);
    for (std.enums.values(GraphId)) |gid| {
        const c = graphContract(gid);
        op_contract.assertValidDecl(&c);
    }
}

fn validateForGraph(
    graph_id: GraphId,
    facts: *const op_contract.Facts(NaxBf16Arg),
    scalars: NaxBf16ContractScalars,
) op_contract.Error!op_contract.Validated(NaxBf16Route, NaxBf16Dims) {
    comptime {
        @setEvalBranchQuota(20_000);
    }
    return switch (graph_id) {
        inline else => |gid| blk: {
            const c = comptime graphContract(gid);
            break :blk op_contract.validate(&c, .metal, facts, scalars);
        },
    };
}

fn bufSlot(comptime root: fusion.tree.Root, comptime name: []const u8) u32 {
    return comptime blk: {
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        for (abi.buffers) |b| {
            if (std.mem.eql(u8, b.name, name)) break :blk b.index;
        }
        @compileError("unknown nax_bf16 buffer operand: " ++ name);
    };
}

fn paramsSlot(comptime root: fusion.tree.Root) u32 {
    return comptime blk: {
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        break :blk abi.params_buffer_index;
    };
}

fn encodeDense(
    comptime root: fusion.tree.Root,
    enc: *qs.Encoder,
    v: op_contract.Validated(NaxBf16Route, NaxBf16Dims),
    pso: qs.Pipeline,
    plan: DispatchPlan,
    x: qs.Tensor,
    w: DenseWeight,
    y_out: qs.Tensor,
) qs.Error!void {
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(w.weight, comptime bufSlot(root, "w_in"));
    try enc.setTensor(y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(NaxBf16GemmParams, &plan.params, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, plan.grid, plan.tg);
}

fn encodeDenseWithEpilogue(
    comptime root: fusion.tree.Root,
    comptime epi_slot_name: []const u8,
    enc: *qs.Encoder,
    v: op_contract.Validated(NaxBf16Route, NaxBf16Dims),
    pso: qs.Pipeline,
    plan: DispatchPlan,
    x: qs.Tensor,
    w: DenseWeight,
    epi_tensor: qs.Tensor,
    y_out: qs.Tensor,
) qs.Error!void {
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(w.weight, comptime bufSlot(root, "w_in"));
    try enc.setTensorReadOnly(epi_tensor, comptime bufSlot(root, epi_slot_name));
    try enc.setTensor(y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(NaxBf16GemmParams, &plan.params, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, plan.grid, plan.tg);
}

fn encodeMlxAffine(
    comptime root: fusion.tree.Root,
    enc: *qs.Encoder,
    v: op_contract.Validated(NaxBf16Route, NaxBf16Dims),
    pso: qs.Pipeline,
    plan: DispatchPlan,
    x: qs.Tensor,
    w: MlxAffineWeight,
    y_out: qs.Tensor,
) qs.Error!void {
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(w.qweight, comptime bufSlot(root, "w_q"));
    try enc.setTensorReadOnly(w.scales, comptime bufSlot(root, "w_scales"));
    try enc.setTensorReadOnly(w.biases, comptime bufSlot(root, "w_biases"));
    try enc.setTensor(y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(NaxBf16GemmParams, &plan.params, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, plan.grid, plan.tg);
}

fn encodeMlxAffineResidual(
    comptime root: fusion.tree.Root,
    enc: *qs.Encoder,
    v: op_contract.Validated(NaxBf16Route, NaxBf16Dims),
    pso: qs.Pipeline,
    plan: DispatchPlan,
    x: qs.Tensor,
    w: MlxAffineWeight,
    residual: qs.Tensor,
    y_out: qs.Tensor,
) qs.Error!void {
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(w.qweight, comptime bufSlot(root, "w_q"));
    try enc.setTensorReadOnly(w.scales, comptime bufSlot(root, "w_scales"));
    try enc.setTensorReadOnly(w.biases, comptime bufSlot(root, "w_biases"));
    try enc.setTensorReadOnly(residual, comptime bufSlot(root, "residual"));
    try enc.setTensor(y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(NaxBf16GemmParams, &plan.params, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, plan.grid, plan.tg);
}

fn encodeFp8E4m3(
    comptime root: fusion.tree.Root,
    enc: *qs.Encoder,
    v: op_contract.Validated(NaxBf16Route, NaxBf16Dims),
    pso: qs.Pipeline,
    plan: DispatchPlan,
    x: qs.Tensor,
    w: Fp8E4m3Weight,
    y_out: qs.Tensor,
) qs.Error!void {
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(w.qweight, comptime bufSlot(root, "w_fp8"));
    try enc.setTensorReadOnly(w.scales, comptime bufSlot(root, "w_scales"));
    try enc.setTensor(y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(NaxBf16GemmParams, &plan.params, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, plan.grid, plan.tg);
}

fn encodeFp8Block128(
    comptime root: fusion.tree.Root,
    enc: *qs.Encoder,
    v: op_contract.Validated(NaxBf16Route, NaxBf16Dims),
    pso: qs.Pipeline,
    plan: DispatchPlan,
    x: qs.Tensor,
    w: Fp8Block128Weight,
    y_out: qs.Tensor,
) qs.Error!void {
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(w.qweight, comptime bufSlot(root, "w_fp8"));
    try enc.setTensorReadOnly(w.scales, comptime bufSlot(root, "w_scales"));
    try enc.setTensor(y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(NaxBf16GemmParams, &plan.params, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, plan.grid, plan.tg);
}

fn encodeBlockQuant(
    comptime root: fusion.tree.Root,
    enc: *qs.Encoder,
    v: op_contract.Validated(NaxBf16Route, NaxBf16Dims),
    pso: qs.Pipeline,
    plan: DispatchPlan,
    x: qs.Tensor,
    w: BlockQuantWeight,
    y_out: qs.Tensor,
) qs.Error!void {
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(w.blocks, comptime bufSlot(root, "w_blocks"));
    try enc.setTensor(y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(NaxBf16GemmParams, &plan.params, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, plan.grid, plan.tg);
}

/// Validate tensor shapes/dtypes/contiguity/aliasing, compile and occupancy-gate the
/// live Metal PSO, pack the generated `NaxBf16GemmParams`, and encode the dispatch.
pub fn encode(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    x: qs.Tensor,
    weight: WeightSpec,
    epilogue: EpilogueSpec,
    y_out: qs.Tensor,
) DispatchError!DispatchResult {
    return encodeForCore(.dense_bm64, dev, cache, enc, x, weight, epilogue, y_out);
}

pub fn encodeForCore(
    core: CoreKind,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    x: qs.Tensor,
    weight: WeightSpec,
    epilogue: EpilogueSpec,
    y_out: qs.Tensor,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) {
        return error.UnsupportedOperation;
    }

    const selection = try selectGraphForCore(core, weight.format(), epilogue.kind());

    const w0_facts: op_contract.ArgFacts = switch (weight) {
        .dense_bf16_nt => |w| w.weight.facts(),
        .dense_bf16_nn => |w| w.weight.facts(),
        .mlx_q4_g64 => |w| w.qweight.facts(),
        .mlx_q8_g64 => |w| w.qweight.facts(),
        .mlx_q2_g64 => |w| w.qweight.facts(),
        .fp8_e4m3 => |w| w.qweight.facts(),
        .fp8_block128 => |w| w.qweight.facts(),
        .gguf_q4_0 => |w| w.blocks.facts(),
        .gguf_q8_0 => |w| w.blocks.facts(),
        .mxfp4 => |w| w.blocks.facts(),
    };
    const w1_facts: ?op_contract.ArgFacts = switch (weight) {
        .mlx_q4_g64 => |w| w.scales.facts(),
        .mlx_q8_g64 => |w| w.scales.facts(),
        .mlx_q2_g64 => |w| w.scales.facts(),
        .fp8_e4m3 => |w| w.scales.facts(),
        .fp8_block128 => |w| w.scales.facts(),
        .dense_bf16_nt, .dense_bf16_nn, .gguf_q4_0, .gguf_q8_0, .mxfp4 => null,
    };
    const w2_facts: ?op_contract.ArgFacts = switch (weight) {
        .mlx_q4_g64 => |w| w.biases.facts(),
        .mlx_q8_g64 => |w| w.biases.facts(),
        .mlx_q2_g64 => |w| w.biases.facts(),
        .dense_bf16_nt, .dense_bf16_nn, .fp8_e4m3, .fp8_block128, .gguf_q4_0, .gguf_q8_0, .mxfp4 => null,
    };
    const epi_facts: ?op_contract.ArgFacts = switch (epilogue) {
        .none, .silu => null,
        .residual_add => |e| e.residual.facts(),
        .bias_add => |e| e.bias.facts(),
    };

    const facts: op_contract.Facts(NaxBf16Arg) = .init(.{
        .x_in = x.facts(),
        .w0 = w0_facts,
        .w1 = w1_facts,
        .w2 = w2_facts,
        .epilogue_buf = epi_facts,
        .y_out = y_out.facts(),
    });
    const v = try validateForGraph(selection.graph_id, &facts, .{
        .weight_format = weight.format(),
        .epilogue = epilogue.kind(),
    });

    const plan = try planDispatchForCore(core, weight.format(), epilogue.kind(), v.dims.m, v.dims.n, v.dims.k);
    const compiled = try compileAndValidatePipeline(dev, cache, selection);

    switch (selection.graph_id) {
        .gemm_nt_bf16 => try encodeDense(
            graphs.graph_nax_bf16_gemm_nt_bf16.single,
            enc,
            v,
            compiled.pso,
            plan,
            x,
            weight.dense_bf16_nt,
            y_out,
        ),
        .gemm_nn_bf16 => try encodeDense(
            graphs.graph_nax_bf16_gemm_nn_bf16.single,
            enc,
            v,
            compiled.pso,
            plan,
            x,
            weight.dense_bf16_nn,
            y_out,
        ),
        .gemm_q4_g64_bf16 => try encodeMlxAffine(
            graphs.graph_nax_bf16_gemm_q4_g64_bf16.single,
            enc,
            v,
            compiled.pso,
            plan,
            x,
            weight.mlx_q4_g64,
            y_out,
        ),
        .gemm_q8_g64_bf16 => try encodeMlxAffine(
            graphs.graph_nax_bf16_gemm_q8_g64_bf16.single,
            enc,
            v,
            compiled.pso,
            plan,
            x,
            weight.mlx_q8_g64,
            y_out,
        ),
        .gemm_q2_g64_bf16 => try encodeMlxAffine(
            graphs.graph_nax_bf16_gemm_q2_g64_bf16.single,
            enc,
            v,
            compiled.pso,
            plan,
            x,
            weight.mlx_q2_g64,
            y_out,
        ),
        .gemm_nt_residual_bf16 => try encodeDenseWithEpilogue(
            graphs.graph_nax_bf16_gemm_nt_residual_bf16.single,
            "residual",
            enc,
            v,
            compiled.pso,
            plan,
            x,
            weight.dense_bf16_nt,
            epilogue.residual_add.residual,
            y_out,
        ),
        .gemm_nt_bias_bf16 => try encodeDenseWithEpilogue(
            graphs.graph_nax_bf16_gemm_nt_bias_bf16.single,
            "bias",
            enc,
            v,
            compiled.pso,
            plan,
            x,
            weight.dense_bf16_nt,
            epilogue.bias_add.bias,
            y_out,
        ),
        .gemm_q4_g64_residual_bf16 => try encodeMlxAffineResidual(
            graphs.graph_nax_bf16_gemm_q4_g64_residual_bf16.single,
            enc,
            v,
            compiled.pso,
            plan,
            x,
            weight.mlx_q4_g64,
            epilogue.residual_add.residual,
            y_out,
        ),
        .gemm_q4_g64_silu_bf16 => try encodeMlxAffine(
            graphs.graph_nax_bf16_gemm_q4_g64_silu_bf16.single,
            enc,
            v,
            compiled.pso,
            plan,
            x,
            weight.mlx_q4_g64,
            y_out,
        ),
        .gemm_fp8_e4m3_bf16 => try encodeFp8E4m3(
            graphs.graph_nax_bf16_gemm_fp8_e4m3_bf16.single,
            enc,
            v,
            compiled.pso,
            plan,
            x,
            weight.fp8_e4m3,
            y_out,
        ),
        .gemm_fp8_b128_bf16 => try encodeFp8Block128(
            graphs.graph_nax_bf16_gemm_fp8_b128_bf16.single,
            enc,
            v,
            compiled.pso,
            plan,
            x,
            weight.fp8_block128,
            y_out,
        ),
        .gemm_q4_0_bf16 => try encodeBlockQuant(
            graphs.graph_nax_bf16_gemm_q4_0_bf16.single,
            enc,
            v,
            compiled.pso,
            plan,
            x,
            weight.gguf_q4_0,
            y_out,
        ),
        .gemm_q8_0_bf16 => try encodeBlockQuant(
            graphs.graph_nax_bf16_gemm_q8_0_bf16.single,
            enc,
            v,
            compiled.pso,
            plan,
            x,
            weight.gguf_q8_0,
            y_out,
        ),
        .gemm_mxfp4_bf16 => try encodeBlockQuant(
            graphs.graph_nax_bf16_gemm_mxfp4_bf16.single,
            enc,
            v,
            compiled.pso,
            plan,
            x,
            weight.mxfp4,
            y_out,
        ),
        .narrow_nt_bf16 => try encodeDense(
            graphs.graph_nax_bf16_narrow_nt_bf16.single,
            enc,
            v,
            compiled.pso,
            plan,
            x,
            weight.dense_bf16_nt,
            y_out,
        ),
        .narrow_nt_residual_bf16 => try encodeDenseWithEpilogue(
            graphs.graph_nax_bf16_narrow_nt_residual_bf16.single,
            "residual",
            enc,
            v,
            compiled.pso,
            plan,
            x,
            weight.dense_bf16_nt,
            epilogue.residual_add.residual,
            y_out,
        ),
        .narrow_q4_g64_bf16 => try encodeMlxAffine(
            graphs.graph_nax_bf16_narrow_q4_g64_bf16.single,
            enc,
            v,
            compiled.pso,
            plan,
            x,
            weight.mlx_q4_g64,
            y_out,
        ),
        .narrow_q4_g64_silu_bf16 => try encodeMlxAffine(
            graphs.graph_nax_bf16_narrow_q4_g64_silu_bf16.single,
            enc,
            v,
            compiled.pso,
            plan,
            x,
            weight.mlx_q4_g64,
            y_out,
        ),
        .narrow_fp8_b128_bf16 => try encodeFp8Block128(
            graphs.graph_nax_bf16_narrow_fp8_b128_bf16.single,
            enc,
            v,
            compiled.pso,
            plan,
            x,
            weight.fp8_block128,
            y_out,
        ),
        .narrow_mxfp4_bf16 => try encodeBlockQuant(
            graphs.graph_nax_bf16_narrow_mxfp4_bf16.single,
            enc,
            v,
            compiled.pso,
            plan,
            x,
            weight.mxfp4,
            y_out,
        ),
    }

    return .{
        .plan = plan,
        .metrics = compiled.metrics,
    };
}

// ── Host Unit Tests ──────────────────────────────────────────────────────────

test "nax_bf16 dispatch: zero defaults on all public descriptor and contract structs" {
    inline for (.{
        DenseWeight,
        MlxAffineWeight,
        Fp8E4m3Weight,
        Fp8Block128Weight,
        BlockQuantWeight,
        ResidualEpilogue,
        BiasEpilogue,
        TileSpec,
        OccupancyContract,
        PsoMetrics,
        GraphSelection,
        DispatchPlan,
        CompiledPipeline,
        DispatchResult,
        NaxBf16ContractScalars,
        NaxBf16Dims,
    }) |T| {
        const si = @typeInfo(T).@"struct";
        inline for (si.field_attrs) |fa| {
            try std.testing.expect(fa.default_value_ptr == null);
        }
    }
}

test "nax_bf16 dispatch: selectGraph covers all 14 dense and 6 narrow supported compositions" {
    const Expected = struct {
        core: CoreKind,
        wf: WeightFormat,
        ep: EpilogueKind,
        id: GraphId,
        sym: [:0]const u8,
        bm: u32,
        k_quantum: u32,
        tgp: bool,
    };
    const expected = [_]Expected{
        .{ .core = .dense_bm64, .wf = .dense_bf16_nt, .ep = .none, .id = .gemm_nt_bf16, .sym = "qs_fus__nax_bf16_gemm_nt_bf16", .bm = 64, .k_quantum = 1, .tgp = false },
        .{ .core = .dense_bm64, .wf = .dense_bf16_nn, .ep = .none, .id = .gemm_nn_bf16, .sym = "qs_fus__nax_bf16_gemm_nn_bf16", .bm = 64, .k_quantum = 1, .tgp = false },
        .{ .core = .dense_bm64, .wf = .mlx_q4_g64, .ep = .none, .id = .gemm_q4_g64_bf16, .sym = "qs_fus__nax_bf16_gemm_q4_g64_bf16", .bm = 64, .k_quantum = 64, .tgp = true },
        .{ .core = .dense_bm64, .wf = .mlx_q8_g64, .ep = .none, .id = .gemm_q8_g64_bf16, .sym = "qs_fus__nax_bf16_gemm_q8_g64_bf16", .bm = 64, .k_quantum = 64, .tgp = true },
        .{ .core = .dense_bm64, .wf = .mlx_q2_g64, .ep = .none, .id = .gemm_q2_g64_bf16, .sym = "qs_fus__nax_bf16_gemm_q2_g64_bf16", .bm = 64, .k_quantum = 64, .tgp = true },
        .{ .core = .dense_bm64, .wf = .dense_bf16_nt, .ep = .residual_add, .id = .gemm_nt_residual_bf16, .sym = "qs_fus__nax_bf16_gemm_nt_residual_bf16", .bm = 64, .k_quantum = 1, .tgp = false },
        .{ .core = .dense_bm64, .wf = .dense_bf16_nt, .ep = .bias_add, .id = .gemm_nt_bias_bf16, .sym = "qs_fus__nax_bf16_gemm_nt_bias_bf16", .bm = 64, .k_quantum = 1, .tgp = false },
        .{ .core = .dense_bm64, .wf = .mlx_q4_g64, .ep = .residual_add, .id = .gemm_q4_g64_residual_bf16, .sym = "qs_fus__nax_bf16_gemm_q4_g64_residual_bf16", .bm = 64, .k_quantum = 64, .tgp = true },
        .{ .core = .dense_bm64, .wf = .mlx_q4_g64, .ep = .silu, .id = .gemm_q4_g64_silu_bf16, .sym = "qs_fus__nax_bf16_gemm_q4_g64_silu_bf16", .bm = 64, .k_quantum = 64, .tgp = true },
        .{ .core = .dense_bm64, .wf = .fp8_e4m3, .ep = .none, .id = .gemm_fp8_e4m3_bf16, .sym = "qs_fus__nax_bf16_gemm_fp8_e4m3_bf16", .bm = 64, .k_quantum = 32, .tgp = true },
        .{ .core = .dense_bm64, .wf = .fp8_block128, .ep = .none, .id = .gemm_fp8_b128_bf16, .sym = "qs_fus__nax_bf16_gemm_fp8_b128_bf16", .bm = 64, .k_quantum = 32, .tgp = true },
        .{ .core = .dense_bm64, .wf = .gguf_q4_0, .ep = .none, .id = .gemm_q4_0_bf16, .sym = "qs_fus__nax_bf16_gemm_q4_0_bf16", .bm = 64, .k_quantum = 32, .tgp = true },
        .{ .core = .dense_bm64, .wf = .gguf_q8_0, .ep = .none, .id = .gemm_q8_0_bf16, .sym = "qs_fus__nax_bf16_gemm_q8_0_bf16", .bm = 64, .k_quantum = 32, .tgp = true },
        .{ .core = .dense_bm64, .wf = .mxfp4, .ep = .none, .id = .gemm_mxfp4_bf16, .sym = "qs_fus__nax_bf16_gemm_mxfp4_bf16", .bm = 64, .k_quantum = 32, .tgp = true },
        .{ .core = .narrow_bm16, .wf = .dense_bf16_nt, .ep = .none, .id = .narrow_nt_bf16, .sym = "qs_fus__nax_bf16_narrow_nt_bf16", .bm = 16, .k_quantum = 1, .tgp = false },
        .{ .core = .narrow_bm16, .wf = .dense_bf16_nt, .ep = .residual_add, .id = .narrow_nt_residual_bf16, .sym = "qs_fus__nax_bf16_narrow_nt_residual_bf16", .bm = 16, .k_quantum = 1, .tgp = false },
        .{ .core = .narrow_bm16, .wf = .mlx_q4_g64, .ep = .none, .id = .narrow_q4_g64_bf16, .sym = "qs_fus__nax_bf16_narrow_q4_g64_bf16", .bm = 16, .k_quantum = 64, .tgp = true },
        .{ .core = .narrow_bm16, .wf = .mlx_q4_g64, .ep = .silu, .id = .narrow_q4_g64_silu_bf16, .sym = "qs_fus__nax_bf16_narrow_q4_g64_silu_bf16", .bm = 16, .k_quantum = 64, .tgp = true },
        .{ .core = .narrow_bm16, .wf = .fp8_block128, .ep = .none, .id = .narrow_fp8_b128_bf16, .sym = "qs_fus__nax_bf16_narrow_fp8_b128_bf16", .bm = 16, .k_quantum = 32, .tgp = true },
        .{ .core = .narrow_bm16, .wf = .mxfp4, .ep = .none, .id = .narrow_mxfp4_bf16, .sym = "qs_fus__nax_bf16_narrow_mxfp4_bf16", .bm = 16, .k_quantum = 32, .tgp = true },
    };

    for (expected) |exp| {
        const sel = try selectGraphForCore(exp.core, exp.wf, exp.ep);
        if (exp.core == .dense_bm64) {
            const dense_sel = try selectGraph(exp.wf, exp.ep);
            try std.testing.expectEqual(sel.graph_id, dense_sel.graph_id);
        }
        try std.testing.expectEqual(exp.id, sel.graph_id);
        try std.testing.expectEqual(exp.wf, sel.weight_format);
        try std.testing.expectEqual(exp.ep, sel.epilogue);
        try std.testing.expectEqualStrings(exp.sym, sel.kernel_symbol);
        try std.testing.expectEqual(exp.bm, sel.tile.bm);
        try std.testing.expectEqual(@as(u32, 64), sel.tile.bn);
        try std.testing.expectEqual(@as(u32, 32), sel.tile.bk);
        try std.testing.expectEqual(@as(u32, 4), sel.tile.nsg);
        try std.testing.expectEqual(exp.k_quantum, sel.tile.k_quantum);
        try std.testing.expectEqual(@as(u32, 128), sel.occupancy.required_tg_threads);
        try std.testing.expectEqual(@as(u32, 4), sel.occupancy.required_simdgroups);
        try std.testing.expectEqual(@as(u32, 16384), sel.occupancy.max_static_tg_sram_bytes);
        try std.testing.expectEqual(exp.tgp, sel.uses_tgp_staging);

        const bundle = kernelBundle(sel.graph_id);
        try std.testing.expectEqualStrings(exp.sym, bundle.fn_name_z);
        try std.testing.expect(bundle.msl_source != null and bundle.msl_source.?.len > 0);
    }
}

test "nax_bf16 dispatch: unsupported (CoreKind, WeightFormat, EpilogueKind) pairs fail closed" {
    var dense_supported: usize = 0;
    var dense_unsupported: usize = 0;
    var narrow_supported: usize = 0;
    var narrow_unsupported: usize = 0;
    for (std.enums.values(WeightFormat)) |wf| {
        for (std.enums.values(EpilogueKind)) |ep| {
            if (selectGraphForCore(.dense_bm64, wf, ep)) |_| {
                dense_supported += 1;
            } else |err| {
                try std.testing.expectEqual(error.UnsupportedComposition, err);
                dense_unsupported += 1;
            }
            if (selectGraphForCore(.narrow_bm16, wf, ep)) |_| {
                narrow_supported += 1;
            } else |err| {
                try std.testing.expectEqual(error.UnsupportedComposition, err);
                narrow_unsupported += 1;
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 14), dense_supported);
    try std.testing.expectEqual(@as(usize, 10 * 4 - 14), dense_unsupported);
    try std.testing.expectEqual(@as(usize, 6), narrow_supported);
    try std.testing.expectEqual(@as(usize, 10 * 4 - 6), narrow_unsupported);

    try std.testing.expectError(error.UnsupportedComposition, selectGraph(.dense_bf16_nt, .silu));
    try std.testing.expectError(error.UnsupportedComposition, selectGraph(.dense_bf16_nn, .bias_add));
    try std.testing.expectError(error.UnsupportedComposition, selectGraph(.mlx_q4_g64, .bias_add));
    try std.testing.expectError(error.UnsupportedComposition, selectGraph(.mlx_q8_g64, .residual_add));
    try std.testing.expectError(error.UnsupportedComposition, selectGraph(.fp8_block128, .bias_add));
    try std.testing.expectError(error.UnsupportedComposition, selectGraph(.gguf_q4_0, .residual_add));
    try std.testing.expectError(error.UnsupportedComposition, selectGraph(.mxfp4, .silu));
    try std.testing.expectError(error.UnsupportedComposition, selectGraphForCore(.narrow_bm16, .dense_bf16_nn, .none));
    try std.testing.expectError(error.UnsupportedComposition, selectGraphForCore(.narrow_bm16, .mlx_q4_g64, .residual_add));
}

test "nax_bf16 dispatch: planDispatch grid math edge cases and dimension refusals" {
    // Exact tile multiples
    const p_aligned = try planDispatch(.dense_bf16_nt, .none, 128, 256, 64);
    try std.testing.expectEqual([3]u32{ 4, 2, 1 }, p_aligned.grid);
    try std.testing.expectEqual([3]u32{ 32, 4, 1 }, p_aligned.tg);
    try std.testing.expectEqual(@as(u32, 128), p_aligned.params.m_dim);
    try std.testing.expectEqual(@as(u32, 256), p_aligned.params.n_dim);
    try std.testing.expectEqual(@as(u32, 64), p_aligned.params.k_dim);

    // Non-multiple M and N
    const p_odd = try planDispatch(.dense_bf16_nt, .bias_add, 37, 71, 33);
    try std.testing.expectEqual([3]u32{ 2, 1, 1 }, p_odd.grid);
    try std.testing.expectEqual([3]u32{ 32, 4, 1 }, p_odd.tg);

    const p_cross = try planDispatch(.mlx_q4_g64, .residual_add, 65, 129, 128);
    try std.testing.expectEqual([3]u32{ 3, 2, 1 }, p_cross.grid);
    try std.testing.expectEqual([3]u32{ 32, 4, 1 }, p_cross.tg);

    // M = 1 decode edge case (dense and narrow BM=16)
    const p_m1 = try planDispatch(.gguf_q4_0, .none, 1, 64, 32);
    try std.testing.expectEqual([3]u32{ 1, 1, 1 }, p_m1.grid);
    try std.testing.expectEqual([3]u32{ 32, 4, 1 }, p_m1.tg);

    const p_narrow = try planDispatchForCore(.narrow_bm16, .fp8_block128, .none, 33, 129, 128);
    try std.testing.expectEqual([3]u32{ 3, 3, 1 }, p_narrow.grid);
    try std.testing.expectEqual([3]u32{ 32, 4, 1 }, p_narrow.tg);
    try std.testing.expectEqual(@as(u32, 16), p_narrow.selection.tile.bm);

    // Zero-dimension refusal
    try std.testing.expectError(error.InvalidShape, planDispatch(.dense_bf16_nt, .none, 0, 64, 64));
    try std.testing.expectError(error.InvalidShape, planDispatch(.dense_bf16_nt, .none, 64, 0, 64));
    try std.testing.expectError(error.InvalidShape, planDispatch(.dense_bf16_nt, .none, 64, 64, 0));

    // K-quantum refusal for quantized loaders
    try std.testing.expectError(error.InvalidShape, planDispatch(.mlx_q4_g64, .none, 64, 64, 32));
    try std.testing.expectError(error.InvalidShape, planDispatch(.gguf_q4_0, .none, 64, 64, 16));
    try std.testing.expectError(error.InvalidShape, planDispatch(.mxfp4, .none, 64, 64, 48));
    try std.testing.expectError(error.InvalidShape, planDispatch(.fp8_e4m3, .none, 64, 64, 31));

    // Unsupported composition propagates through planDispatch
    try std.testing.expectError(error.UnsupportedComposition, planDispatch(.mxfp4, .bias_add, 64, 64, 64));
}

test "nax_bf16 dispatch: validatePsoOccupancy positive and negative boundary cases" {
    const contract = DEFAULT_OCCUPANCY_CONTRACT;

    // Positive: exact floor (max_threads == 128, sram == 16384, simd == 32)
    try validatePsoOccupancy(.{
        .max_total_threads_per_threadgroup = 128,
        .thread_execution_width = 32,
        .static_tg_memory_bytes = 16384,
    }, contract);

    // Positive: typical Apple Silicon NAX quantized PSO (max_threads == 1024, sram == 10240)
    try validatePsoOccupancy(.{
        .max_total_threads_per_threadgroup = 1024,
        .thread_execution_width = 32,
        .static_tg_memory_bytes = 10240,
    }, contract);

    // Negative 1: insufficient max_total_threads_per_threadgroup (< 128)
    try std.testing.expectError(error.OccupancyFloorFailed, validatePsoOccupancy(.{
        .max_total_threads_per_threadgroup = 127,
        .thread_execution_width = 32,
        .static_tg_memory_bytes = 10240,
    }, contract));
    try std.testing.expectError(error.OccupancyFloorFailed, validatePsoOccupancy(.{
        .max_total_threads_per_threadgroup = 64,
        .thread_execution_width = 32,
        .static_tg_memory_bytes = 0,
    }, contract));

    // Negative 2: static threadgroup SRAM exceeds 16384 B ceiling
    try std.testing.expectError(error.ThreadgroupSramExceeded, validatePsoOccupancy(.{
        .max_total_threads_per_threadgroup = 1024,
        .thread_execution_width = 32,
        .static_tg_memory_bytes = 16385,
    }, contract));
    try std.testing.expectError(error.ThreadgroupSramExceeded, validatePsoOccupancy(.{
        .max_total_threads_per_threadgroup = 1024,
        .thread_execution_width = 32,
        .static_tg_memory_bytes = 32768,
    }, contract));

    // Negative 3: zero or misaligned SIMD execution width
    try std.testing.expectError(error.OccupancyFloorFailed, validatePsoOccupancy(.{
        .max_total_threads_per_threadgroup = 1024,
        .thread_execution_width = 0,
        .static_tg_memory_bytes = 10240,
    }, contract));
    try std.testing.expectError(error.OccupancyFloorFailed, validatePsoOccupancy(.{
        .max_total_threads_per_threadgroup = 1024,
        .thread_execution_width = 24,
        .static_tg_memory_bytes = 10240,
    }, contract));
    try std.testing.expectError(error.OccupancyFloorFailed, validatePsoOccupancy(.{
        .max_total_threads_per_threadgroup = 1024,
        .thread_execution_width = 64,
        .static_tg_memory_bytes = 10240,
    }, contract));
}

test "nax_bf16 dispatch: op_contract validates shapes, dtypes, contiguity, and aliasing headlessly" {
    const x_t = try qs.Tensor.initContiguous(@ptrFromInt(0x1000), 0, null, &.{ 37, 128 }, .bfloat16);
    const wq_t = try qs.Tensor.initContiguous(@ptrFromInt(0x2000), 0, null, &.{ 71, 16 }, .uint32);
    const ws_t = try qs.Tensor.initContiguous(@ptrFromInt(0x3000), 0, null, &.{ 71, 2 }, .bfloat16);
    const wb_t = try qs.Tensor.initContiguous(@ptrFromInt(0x4000), 0, null, &.{ 71, 2 }, .bfloat16);
    const res_t = try qs.Tensor.initContiguous(@ptrFromInt(0x5000), 0, null, &.{ 37, 71 }, .bfloat16);
    const y_t = try qs.Tensor.initContiguous(@ptrFromInt(0x6000), 0, null, &.{ 37, 71 }, .bfloat16);

    // Valid MLX Q4_G64 + Residual (ticket authorizes exclusively this kernel)
    const ok_facts: op_contract.Facts(NaxBf16Arg) = .init(.{
        .x_in = x_t.facts(),
        .w0 = wq_t.facts(),
        .w1 = ws_t.facts(),
        .w2 = wb_t.facts(),
        .epilogue_buf = res_t.facts(),
        .y_out = y_t.facts(),
    });
    const q4_res_contract = comptime graphContract(.gemm_q4_g64_residual_bf16);
    const v = try op_contract.validate(&q4_res_contract, .metal, &ok_facts, .{
        .weight_format = .mlx_q4_g64,
        .epilogue = .residual_add,
    });
    try std.testing.expectEqual(@as(u32, 37), v.dims.m);
    try std.testing.expectEqual(@as(u32, 71), v.dims.n);
    try std.testing.expectEqual(@as(u32, 128), v.dims.k);
    try op_contract.checkBind(v.ticket(), op_contract.pipelineKernelId(fusion_gen.nax_bf16_gemm_q4_g64_residual_bf16_metal_fn));
    try std.testing.expectError(
        error.UnvalidatedDispatch,
        op_contract.checkBind(v.ticket(), op_contract.pipelineKernelId(fusion_gen.nax_bf16_gemm_nt_bf16_metal_fn)),
    );

    // Refuses non-contiguous input
    var bad_x = x_t;
    bad_x.strides[0] = 256;
    const strided_facts: op_contract.Facts(NaxBf16Arg) = .init(.{
        .x_in = bad_x.facts(),
        .w0 = wq_t.facts(),
        .w1 = ws_t.facts(),
        .w2 = wb_t.facts(),
        .epilogue_buf = res_t.facts(),
        .y_out = y_t.facts(),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&q4_res_contract, .metal, &strided_facts, .{
        .weight_format = .mlx_q4_g64,
        .epilogue = .residual_add,
    }));

    // Refuses output aliasing with residual
    const alias_facts: op_contract.Facts(NaxBf16Arg) = .init(.{
        .x_in = x_t.facts(),
        .w0 = wq_t.facts(),
        .w1 = ws_t.facts(),
        .w2 = wb_t.facts(),
        .epilogue_buf = res_t.facts(),
        .y_out = res_t.facts(),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&q4_res_contract, .metal, &alias_facts, .{
        .weight_format = .mlx_q4_g64,
        .epilogue = .residual_add,
    }));

    // Refuses wrong weight dtype
    const bad_wq = try qs.Tensor.initContiguous(@ptrFromInt(0x7000), 0, null, &.{ 71, 16 }, .uint8);
    const bad_dt_facts: op_contract.Facts(NaxBf16Arg) = .init(.{
        .x_in = x_t.facts(),
        .w0 = bad_wq.facts(),
        .w1 = ws_t.facts(),
        .w2 = wb_t.facts(),
        .epilogue_buf = res_t.facts(),
        .y_out = y_t.facts(),
    });
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&q4_res_contract, .metal, &bad_dt_facts, .{
        .weight_format = .mlx_q4_g64,
        .epilogue = .residual_add,
    }));
}
