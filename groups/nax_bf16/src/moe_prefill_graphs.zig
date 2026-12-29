// SPDX-License-Identifier: Apache-2.0
//! Composable Metal 4.0 KGDAG graphs for Compact Active-Tile Affine Q4-G64 MoE Prefill
//! (`turbonax_nax_bf16`).
//!
//! Ten composable graphs spanning 5 cores with zero silent fallback and 0 stack allocas:
//!   1.  `graph_nax_bf16_moe_prefill_route_hist`                 (`NaxBf16MoePrefillRouteHistCore`)
//!   2.  `graph_nax_bf16_moe_prefill_route_scan_tiles`           (`NaxBf16MoePrefillRouteScanTilesCore`, BM=64 verbatim main)
//!   3.  `graph_nax_bf16_moe_prefill_route_scan_tiles_bm128`     (`NaxBf16MoePrefillRouteScanTilesCore`, BM=128)
//!   4.  `graph_nax_bf16_moe_prefill_route_scatter`              (`NaxBf16MoePrefillRouteScatterCore`)
//!   5.  `graph_nax_bf16_moe_compact_q4_g64_gateup_swiglu`       (`NaxBf16MoeCompactQ4G64Core`, Mapped+PairSwiglu, BM=64 verbatim main)
//!   6.  `graph_nax_bf16_moe_compact_q4_g64_gateup_swiglu_bm128` (`NaxBf16MoeCompactQ4G64Core`, Mapped+PairSwiglu, BM=128)
//!   7.  `graph_nax_bf16_moe_compact_q4_g64_down`                (`NaxBf16MoeCompactQ4G64Core`, Direct, BM=64 verbatim main)
//!   8.  `graph_nax_bf16_moe_compact_q4_g64_down_bm128`          (`NaxBf16MoeCompactQ4G64Core`, Direct, BM=128)
//!   9.  `graph_nax_bf16_moe_gather_reduce_plain_bf16`           (`NaxBf16MoeGatherReduceCore`, Plain)
//!   10. `graph_nax_bf16_moe_gather_reduce_shared_bf16`          (`NaxBf16MoeGatherReduceCore`, SharedGate)

const std = @import("std");
const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;

// ── Single-owner geometry constants ─────────────────────────────────────────
pub const ROUTE_BLOCK_SIZE: u32 = 256;
pub const ROUTE_MAX_EXPERTS: u32 = 256;
pub const COMPACT_BM: u32 = 128;
pub const COMPACT_BM64: u32 = 64;
pub const COMPACT_BN: u32 = 64;
pub const COMPACT_GATEUP_BN_HALF: u32 = 32;
pub const COMPACT_BK: u32 = 64;
pub const COMPACT_BKP: u32 = 72; // 64 + 16 / sizeof(bf16)
pub const COMPACT_TG_THREADS: u32 = 256;
pub const COMPACT_BM64_TG_THREADS: u32 = 128;
pub const COMPACT_SMEM_BYTES: u32 = 2 * COMPACT_BN * COMPACT_BKP * 2; // 18,432 B <= 32 KiB (double-buffered BM=128)
pub const COMPACT_BM64_SMEM_BYTES: u32 = COMPACT_BN * COMPACT_BKP * 2; // 9,216 B (single-buffered BM=64)
pub const COMPACT_MAX_STATIC_TG_SRAM_BYTES: u32 = 32768;
pub const GATHER_REDUCE_TG_THREADS: u32 = 256;
pub const GATHER_REDUCE_VEC_W: u32 = 4;
pub const SIGTAB_ELEMS: u32 = 65536;

pub const GraphEntry = struct {
    graph: tree.Graph,
    math_mode: []const u8 = "mlx_safe",
};

const ALL_DTYPES = [_]c.DType{ .float32, .bfloat16, .float16, .int8, .uint8, .uint32, .int32, .uint64 };
const ALL_QUANTS = [_]c.QuantFormat{ .bf16, .fp16, .mlx_q4_g64 };

const ALL_VT: c.ValueTypeSet = .{
    .dtypes = &ALL_DTYPES,
    .quants = &ALL_QUANTS,
};

const ALL_ADDR: c.AddrSpaceSet = .{
    .device_global = true,
    .constant = true,
    .threadgroup = false,
};

const ALL_DOMAINS: c.IndexDomainSet = .{
    .element = true,
    .row = true,
    .col = true,
    .block = true,
    .group = true,
    .tile = true,
    .flat_param = true,
    .indexed_list = true,
    .mask = false,
    .stencil_state = false,
};

const ROOT_OPERAND_CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = ALL_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS,
    .max_buffers = 14,
};

const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };
const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_U32: c.ValueType = .{ .dtype = .uint32 };

const METAL_ONLY_BACKEND: c.BackendImpls = .{
    .metal = .{ .entry_symbol = "qs_fusion_metal", .source_file = "fusion_metal.qk.hpp" },
    .cuda = null,
    .hip = null,
    .rdna4_hsa = null,
};

const FULL_CONTEXT: c.ContextMask = .{
    .row_idx = true,
    .col_idx = true,
    .k_idx = true,
    .batch_idx = true,
    .group_idx = true,
    .lane_idx = true,
    .warp_idx = true,
    .row_len = true,
    .head_idx = true,
};

const ROW_COL_CONTEXT: c.ContextMask = .{
    .row_idx = true,
    .col_idx = true,
    .k_idx = false,
    .batch_idx = false,
    .group_idx = false,
    .lane_idx = false,
    .warp_idx = false,
    .row_len = false,
    .head_idx = false,
};

fn roBuf(comptime name: []const u8, comptime vt: c.ValueType) c.OperandDecl {
    return .{
        .name = name,
        .spec = .{ .buffer_ro = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .row } },
        .required = true,
    };
}

fn woBuf(comptime name: []const u8, comptime vt: c.ValueType) c.OperandDecl {
    return .{
        .name = name,
        .spec = .{ .buffer_wo = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .row } },
        .required = true,
    };
}

fn scalarU32(comptime name: []const u8) c.OperandDecl {
    return .{ .name = name, .spec = .scalar_u32, .required = true };
}

fn refStub(comptime tag: []const u8) tree.CpuRefFn {
    return struct {
        fn run(ctx: *tree.CpuRefContext) anyerror!void {
            try ctx.record(tag);
        }
    }.run;
}

fn makeMapSlots(
    comptime tiles: []const c.TileShape,
    comptime in_vt: c.ValueType,
    comptime mid_vt: c.ValueType,
    comptime store_out_vt: c.ValueType,
) tree.MapSlotContracts {
    return .{
        .in = .{
            .accepted_granularity = .row_segment,
            .accepted_tiles = tiles,
            .accepted_type_pairs = &.{.{ .in = in_vt, .out = mid_vt }},
            .accepted_width_ratio = RATIO_1_1,
            .accepted_transforms = c.TransformSet.only_none,
            .available_context = FULL_CONTEXT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .supports_load_before_prologue = false,
        },
        .store = .{
            .accepted_granularity = .row_segment,
            .accepted_tiles = tiles,
            .accepted_type_pairs = &.{.{ .in = mid_vt, .out = store_out_vt }},
            .accepted_width_ratio = RATIO_1_1,
            .accepted_transforms = c.TransformSet.only_none,
            .available_context = FULL_CONTEXT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .supports_load_before_prologue = false,
        },
    };
}

// =============================================================================
// 1. Deterministic 3-Launch Route Pack + Active-Tile Scan
// =============================================================================

const ROUTE_HDR = "nax_bf16/nax_bf16_moe_prefill_route_core.qkh.hpp";
const TILES_ROUTE = [_]c.TileShape{.{ .m = 1, .n = ROUTE_BLOCK_SIZE, .k = ROUTE_BLOCK_SIZE }};

const SMEM_ROUTE_HIST = [_]c.SmemArrayDecl{
    .{ .name = "hist", .elem_type = .atomic_u32, .count = ROUTE_MAX_EXPERTS },
};

const SMEM_ROUTE_SCAN_TILES = [_]c.SmemArrayDecl{
    .{ .name = "totals", .elem_type = .u32, .count = ROUTE_MAX_EXPERTS },
    .{ .name = "ntiles", .elem_type = .u32, .count = ROUTE_MAX_EXPERTS },
};

const SMEM_ROUTE_SCATTER = [_]c.SmemArrayDecl{
    .{ .name = "keys", .elem_type = .u32, .count = ROUTE_BLOCK_SIZE },
};

pub const MoePrefillRouteHistParams = params.HostParamsType(graph_nax_bf16_moe_prefill_route_hist.single);
pub const MoePrefillRouteScanTilesParams = params.HostParamsType(graph_nax_bf16_moe_prefill_route_scan_tiles.single);
pub const MoePrefillRouteScatterParams = params.HostParamsType(graph_nax_bf16_moe_prefill_route_scatter.single);

const node_route_hist_loader = tree.KernelNode.init(
    "nax_bf16_moe_route_hist_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_ROUTE,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{roBuf("r_inds", VT_U32)},
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = ROUTE_BLOCK_SIZE,
        .cpp_symbol = "NaxBf16MoeRouteHistLoader",
        .cpp_header = ROUTE_HDR,
    },
    refStub("nax_bf16_moe_route_hist_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const node_route_hist_store = tree.KernelNode.init(
    "nax_bf16_moe_route_hist_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_ROUTE,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{woBuf("counts", VT_U32)},
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = ROUTE_BLOCK_SIZE,
        .cpp_symbol = "NaxBf16MoeRouteHistStore",
        .cpp_header = ROUTE_HDR,
    },
    refStub("nax_bf16_moe_route_hist_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_nax_bf16_moe_prefill_route_hist: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initTypedSmem(
            "nax_bf16_moe_prefill_route_hist",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_ROUTE,
                .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{ scalarU32("ta"), scalarU32("num_experts") },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = ROUTE_BLOCK_SIZE,
                .cpp_symbol = "NaxBf16MoePrefillRouteHistCore",
                .cpp_header = ROUTE_HDR,
            },
            ROOT_OPERAND_CONSTRAINTS,
            &SMEM_ROUTE_HIST,
            .minimal_tidx,
            refStub("nax_bf16_moe_prefill_route_hist"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_route_hist_loader, .store = &node_route_hist_store },
            makeMapSlots(&TILES_ROUTE, VT_U32, VT_U32, VT_U32),
        ),
    },
};

const node_route_scan_tiles_store = tree.KernelNode.init(
    "nax_bf16_moe_route_scan_tiles_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_ROUTE,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            woBuf("offsets", VT_U32),
            woBuf("tiles", VT_U32),
            woBuf("tile_count", VT_U32),
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = ROUTE_BLOCK_SIZE,
        .cpp_symbol = "NaxBf16MoeRouteScanTilesStore",
        .cpp_header = ROUTE_HDR,
    },
    refStub("nax_bf16_moe_route_scan_tiles_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

fn makeRouteScanTilesGraph(comptime id: []const u8, comptime bm: u32) tree.Graph {
    comptime {
        if (bm != COMPACT_BM and bm != COMPACT_BM64) @compileError("route scan_tiles bm must be 64 or 128");
    }
    const loader_sym = if (bm == COMPACT_BM)
        "NaxBf16MoeRouteScanTilesBm128Loader"
    else
        "NaxBf16MoeRouteScanTilesLoader";
    const loader_node = comptime tree.KernelNode.init(
        id ++ "_loader",
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_ROUTE,
            .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{roBuf("counts", VT_U32)},
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = ROUTE_BLOCK_SIZE,
            .cpp_symbol = loader_sym,
            .cpp_header = ROUTE_HDR,
        },
        refStub(id ++ "_loader"),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
    return .{
        .single = .{
            .map = tree.MapCore.initTypedSmem(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILES_ROUTE,
                    .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{ scalarU32("num_blocks"), scalarU32("num_experts") },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = ROUTE_BLOCK_SIZE,
                    .cpp_symbol = "NaxBf16MoePrefillRouteScanTilesCore",
                    .cpp_header = ROUTE_HDR,
                },
                ROOT_OPERAND_CONSTRAINTS,
                &SMEM_ROUTE_SCAN_TILES,
                .minimal_tidx,
                refStub(id),
                METAL_ONLY_BACKEND,
                .{ .in = &loader_node, .store = &node_route_scan_tiles_store },
                makeMapSlots(&TILES_ROUTE, VT_U32, VT_U32, VT_U32),
            ),
        },
    };
}

pub const graph_nax_bf16_moe_prefill_route_scan_tiles: tree.Graph = makeRouteScanTilesGraph(
    "nax_bf16_moe_prefill_route_scan_tiles",
    COMPACT_BM64,
);

pub const graph_nax_bf16_moe_prefill_route_scan_tiles_bm128: tree.Graph = makeRouteScanTilesGraph(
    "nax_bf16_moe_prefill_route_scan_tiles_bm128",
    COMPACT_BM,
);

const node_route_scatter_loader = tree.KernelNode.init(
    "nax_bf16_moe_route_scatter_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_ROUTE,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            roBuf("r_inds", VT_U32),
            roBuf("offsets", VT_U32),
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = ROUTE_BLOCK_SIZE,
        .cpp_symbol = "NaxBf16MoeRouteScatterLoader",
        .cpp_header = ROUTE_HDR,
    },
    refStub("nax_bf16_moe_route_scatter_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const node_route_scatter_store = tree.KernelNode.init(
    "nax_bf16_moe_route_scatter_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_ROUTE,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            woBuf("inv_order", VT_U32),
            woBuf("row_map", VT_U32),
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = ROUTE_BLOCK_SIZE,
        .cpp_symbol = "NaxBf16MoeRouteScatterStore",
        .cpp_header = ROUTE_HDR,
    },
    refStub("nax_bf16_moe_route_scatter_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_nax_bf16_moe_prefill_route_scatter: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initTypedSmem(
            "nax_bf16_moe_prefill_route_scatter",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_ROUTE,
                .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{ scalarU32("ta"), scalarU32("num_experts"), scalarU32("topk") },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = ROUTE_BLOCK_SIZE,
                .cpp_symbol = "NaxBf16MoePrefillRouteScatterCore",
                .cpp_header = ROUTE_HDR,
            },
            ROOT_OPERAND_CONSTRAINTS,
            &SMEM_ROUTE_SCATTER,
            .minimal_tidx,
            refStub("nax_bf16_moe_prefill_route_scatter"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_route_scatter_loader, .store = &node_route_scatter_store },
            makeMapSlots(&TILES_ROUTE, VT_U32, VT_U32, VT_U32),
        ),
    },
};

// =============================================================================
// 2. NAX Compact Active-Tile Q4-G64 GEMM (Gate+Up SwiGLU & Down)
// =============================================================================

const COMPACT_HDR = "nax_bf16/nax_bf16_moe_compact_q4g64_core.qkh.hpp";
const TILES_COMPACT_BM128 = [_]c.TileShape{.{ .m = COMPACT_BM, .n = COMPACT_BN, .k = COMPACT_BK }};
const TILES_COMPACT_BM64 = [_]c.TileShape{.{ .m = COMPACT_BM64, .n = COMPACT_BN, .k = COMPACT_BK }};

const SMEM_COMPACT_Q4_BM128 = [_]c.SmemArrayDecl{
    .{ .name = "ws", .elem_type = .bf16, .count = 2 * COMPACT_BN * COMPACT_BKP },
};
const SMEM_COMPACT_Q4_BM64 = [_]c.SmemArrayDecl{
    .{ .name = "ws", .elem_type = .bf16, .count = COMPACT_BN * COMPACT_BKP },
};

pub const MoeCompactQ4G64Params = params.HostParamsType(graph_nax_bf16_moe_compact_q4_g64_gateup_swiglu.single);

fn makeCompactQ4Graph(
    comptime id: []const u8,
    comptime mapped_swiglu: bool,
    comptime bm: u32,
) tree.Graph {
    comptime {
        if (bm != COMPACT_BM and bm != COMPACT_BM64) @compileError("compact Q4 bm must be 64 or 128");
    }
    const tiles: []const c.TileShape = if (bm == COMPACT_BM) &TILES_COMPACT_BM128 else &TILES_COMPACT_BM64;
    const smem: []const c.SmemArrayDecl = if (bm == COMPACT_BM) &SMEM_COMPACT_Q4_BM128 else &SMEM_COMPACT_Q4_BM64;
    const ops_base = [_]c.OperandDecl{
        roBuf("x", VT_BF16),
        roBuf("w_q", VT_U32),
        roBuf("w_s", VT_BF16),
        roBuf("w_b", VT_BF16),
        roBuf("tiles", VT_U32),
        roBuf("tile_count", VT_U32),
    };
    const ops_mapped_swiglu = ops_base ++ [_]c.OperandDecl{
        roBuf("row_map", VT_U32),
        roBuf("sigtab", VT_BF16),
    };
    const in_ops: []const c.OperandDecl = if (mapped_swiglu) &ops_mapped_swiglu else &ops_base;
    const loader_sym = if (mapped_swiglu)
        (if (bm == COMPACT_BM) "NaxBf16MoeCompactQ4GateUpSwigluBm128Loader" else "NaxBf16MoeCompactQ4GateUpSwigluLoader")
    else
        (if (bm == COMPACT_BM) "NaxBf16MoeCompactQ4DownBm128Loader" else "NaxBf16MoeCompactQ4DownLoader");
    const store_sym = if (mapped_swiglu) "NaxBf16MoeCompactQ4GateUpSwigluStore" else "NaxBf16MoeCompactQ4DownStore";

    const loader_node = comptime tree.KernelNode.init(
        id ++ "_loader",
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = tiles,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = in_ops,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = bm,
            .block_k = COMPACT_BK,
            .cpp_symbol = loader_sym,
            .cpp_header = COMPACT_HDR,
        },
        refStub(id ++ "_loader"),
        METAL_ONLY_BACKEND,
        null,
        null,
    );

    const store_node = comptime tree.KernelNode.init(
        id ++ "_store",
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = tiles,
            .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{woBuf("y", VT_BF16)},
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = bm,
            .block_k = COMPACT_BK,
            .cpp_symbol = store_sym,
            .cpp_header = COMPACT_HDR,
        },
        refStub(id ++ "_store"),
        METAL_ONLY_BACKEND,
        null,
        null,
    );

    return .{
        .single = .{
            .map = tree.MapCore.initTypedSmem(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = tiles,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{ scalarU32("n_dim"), scalarU32("k_dim") },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = bm,
                    .block_k = COMPACT_BK,
                    .cpp_symbol = "NaxBf16MoeCompactQ4G64Core",
                    .cpp_header = COMPACT_HDR,
                },
                ROOT_OPERAND_CONSTRAINTS,
                smem,
                .minimal_tidx,
                refStub(id),
                METAL_ONLY_BACKEND,
                .{ .in = &loader_node, .store = &store_node },
                makeMapSlots(tiles, VT_BF16, VT_F32, VT_BF16),
            ),
        },
    };
}

pub const graph_nax_bf16_moe_compact_q4_g64_gateup_swiglu: tree.Graph = makeCompactQ4Graph(
    "nax_bf16_moe_compact_q4_g64_gateup_swiglu",
    true,
    COMPACT_BM64,
);

pub const graph_nax_bf16_moe_compact_q4_g64_gateup_swiglu_bm128: tree.Graph = makeCompactQ4Graph(
    "nax_bf16_moe_compact_q4_g64_gateup_swiglu_bm128",
    true,
    COMPACT_BM,
);

pub const graph_nax_bf16_moe_compact_q4_g64_down: tree.Graph = makeCompactQ4Graph(
    "nax_bf16_moe_compact_q4_g64_down",
    false,
    COMPACT_BM64,
);

pub const graph_nax_bf16_moe_compact_q4_g64_down_bm128: tree.Graph = makeCompactQ4Graph(
    "nax_bf16_moe_compact_q4_g64_down_bm128",
    false,
    COMPACT_BM,
);

// =============================================================================
// 3. Deterministic Gather-Reduce (+ Optional Fused Shared-Expert Gate Tail)
// =============================================================================

const REDUCE_HDR = "nax_bf16/nax_bf16_moe_gather_reduce_core.qkh.hpp";
const TILES_REDUCE = [_]c.TileShape{.{ .m = 1, .n = GATHER_REDUCE_VEC_W, .k = GATHER_REDUCE_VEC_W }};

pub const MoeGatherReduceParams = params.HostParamsType(graph_nax_bf16_moe_gather_reduce_plain_bf16.single);

fn makeGatherReduceGraph(
    comptime id: []const u8,
    comptime with_shared: bool,
) tree.Graph {
    const ops_base = [_]c.OperandDecl{
        roBuf("down_out", VT_BF16),
        roBuf("inv_order", VT_U32),
        roBuf("scores", VT_BF16),
    };
    const ops_shared = ops_base ++ [_]c.OperandDecl{
        roBuf("shared_down", VT_BF16),
        roBuf("gate_logit", VT_BF16),
        roBuf("sigtab", VT_BF16),
    };
    const in_ops: []const c.OperandDecl = if (with_shared) &ops_shared else &ops_base;
    const loader_sym = if (with_shared) "NaxBf16MoeGatherReduceSharedLoader" else "NaxBf16MoeGatherReducePlainLoader";

    const loader_node = comptime tree.KernelNode.init(
        id ++ "_loader",
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_REDUCE,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = in_ops,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = GATHER_REDUCE_VEC_W,
            .cpp_symbol = loader_sym,
            .cpp_header = REDUCE_HDR,
        },
        refStub(id ++ "_loader"),
        METAL_ONLY_BACKEND,
        null,
        null,
    );

    const store_node = comptime tree.KernelNode.init(
        id ++ "_store",
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_REDUCE,
            .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{woBuf("y_out", VT_BF16)},
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = GATHER_REDUCE_VEC_W,
            .cpp_symbol = "NaxBf16MoeGatherReduceStore",
            .cpp_header = REDUCE_HDR,
        },
        refStub(id ++ "_store"),
        METAL_ONLY_BACKEND,
        null,
        null,
    );

    return .{
        .single = .{
            .map = tree.MapCore.initTypedSmem(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILES_REDUCE,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{ scalarU32("m_tokens"), scalarU32("h_dim"), scalarU32("topk") },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = GATHER_REDUCE_VEC_W,
                    .cpp_symbol = "NaxBf16MoeGatherReduceCore",
                    .cpp_header = REDUCE_HDR,
                },
                ROOT_OPERAND_CONSTRAINTS,
                &.{},
                .minimal_tidx,
                refStub(id),
                METAL_ONLY_BACKEND,
                .{ .in = &loader_node, .store = &store_node },
                makeMapSlots(&TILES_REDUCE, VT_BF16, VT_F32, VT_BF16),
            ),
        },
    };
}

pub const graph_nax_bf16_moe_gather_reduce_plain_bf16: tree.Graph = makeGatherReduceGraph(
    "nax_bf16_moe_gather_reduce_plain_bf16",
    false,
);

pub const graph_nax_bf16_moe_gather_reduce_shared_bf16: tree.Graph = makeGatherReduceGraph(
    "nax_bf16_moe_gather_reduce_shared_bf16",
    true,
);

pub const GRAPHS = [_]GraphEntry{
    .{ .graph = graph_nax_bf16_moe_prefill_route_hist },
    .{ .graph = graph_nax_bf16_moe_prefill_route_scan_tiles },
    .{ .graph = graph_nax_bf16_moe_prefill_route_scan_tiles_bm128 },
    .{ .graph = graph_nax_bf16_moe_prefill_route_scatter },
    .{ .graph = graph_nax_bf16_moe_compact_q4_g64_gateup_swiglu },
    .{ .graph = graph_nax_bf16_moe_compact_q4_g64_gateup_swiglu_bm128 },
    .{ .graph = graph_nax_bf16_moe_compact_q4_g64_down },
    .{ .graph = graph_nax_bf16_moe_compact_q4_g64_down_bm128 },
    .{ .graph = graph_nax_bf16_moe_gather_reduce_plain_bf16, .math_mode = "precise" },
    .{ .graph = graph_nax_bf16_moe_gather_reduce_shared_bf16, .math_mode = "precise" },
};

comptime {
    @setEvalBranchQuota(200_000);
    const param_checks = [_]struct { g: tree.Graph, sz: usize }{
        .{ .g = graph_nax_bf16_moe_prefill_route_hist, .sz = @sizeOf(MoePrefillRouteHistParams) },
        .{ .g = graph_nax_bf16_moe_prefill_route_scan_tiles, .sz = @sizeOf(MoePrefillRouteScanTilesParams) },
        .{ .g = graph_nax_bf16_moe_prefill_route_scan_tiles_bm128, .sz = @sizeOf(MoePrefillRouteScanTilesParams) },
        .{ .g = graph_nax_bf16_moe_prefill_route_scatter, .sz = @sizeOf(MoePrefillRouteScatterParams) },
        .{ .g = graph_nax_bf16_moe_compact_q4_g64_gateup_swiglu, .sz = @sizeOf(MoeCompactQ4G64Params) },
        .{ .g = graph_nax_bf16_moe_compact_q4_g64_gateup_swiglu_bm128, .sz = @sizeOf(MoeCompactQ4G64Params) },
        .{ .g = graph_nax_bf16_moe_compact_q4_g64_down, .sz = @sizeOf(MoeCompactQ4G64Params) },
        .{ .g = graph_nax_bf16_moe_compact_q4_g64_down_bm128, .sz = @sizeOf(MoeCompactQ4G64Params) },
        .{ .g = graph_nax_bf16_moe_gather_reduce_plain_bf16, .sz = @sizeOf(MoeGatherReduceParams) },
        .{ .g = graph_nax_bf16_moe_gather_reduce_shared_bf16, .sz = @sizeOf(MoeGatherReduceParams) },
    };
    for (param_checks) |ck| {
        _ = tree.assertValidGraph(ck.g, .fast_lossless, .metal);
        const abi = params.deriveRootAbiLayout(ck.g.single, .metal);
        if (abi.params_size != ck.sz) {
            @compileError("MoE prefill Params ABI size mismatch for " ++ ck.g.single.id());
        }
    }
}
