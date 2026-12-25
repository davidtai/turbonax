// SPDX-License-Identifier: Apache-2.0
//! Composable Metal 4.0 KGDAG graphs for Package C (`turbonax_gemm_gather`):
//!   1. `NarrowGemmN32Core`    — 32-column BF16 NAX GEMM (3 graphs: bf16/f16/f32 out).
//!   2. `MlxGemmNtCore`        — MLX-exact NAX NT GEMM (26 graphs: TA/TB x MMA x single/blocked-K, runtime OUT_R).
//!   3. `DecodedGather{,Gu}Core` — pluggable-decoder gathered MoE NAX GEMM (4 graphs: plain/gu x bf16/f16).
//!   4. `GatherQmmTileScanCore` — parallel expert-run tile scanner (1 graph, runtime BM).
//!   5. `GatherQmmSegDbCore`   — segmented & double-buffered gathered MoE QMM across affine 2/3/4/8-bit
//!                               (g=32/64/128), MXFP4 (g=32), NVFP4 (g=16), plain & paired (60 graphs).
//!   6. `GatherQmmStagedCore`  — register-staged & TG-A-staged FP4 gathered MoE QMM across all 22 staged/wide
//!                               tile configs, plain (+ token-order scatter) & paired (88 graphs).

const std = @import("std");
const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;

pub const GraphEntry = struct {
    graph: tree.Graph,
    unserved_math_mode: ?[]const u8 = "mlx_safe",
};

pub const NARROW_N: u32 = 32;
pub const NARROW_K_STEP: u32 = 256;
pub const NARROW_TG_THREADS: u32 = 256;
pub const NARROW_SMEM_BYTES: u32 = 8 * 16 * 32 * 4; // 16,384 B

pub const MLX_GEMM_BM: u32 = 64;
pub const MLX_GEMM_BN: u32 = 128;
pub const MLX_GEMM_BK: u32 = 256;
pub const MLX_GEMM_WM: u32 = 2;
pub const MLX_GEMM_WN: u32 = 4;
pub const MLX_GEMM_SWZ: u32 = 1;
pub const MLX_GEMM_TG_THREADS: u32 = MLX_GEMM_WM * MLX_GEMM_WN * 32; // 256

pub const DECODED_GATHER_TILE_ROWS: u32 = 64;
pub const DECODED_GATHER_TG_THREADS: u32 = 128;
pub const DECODED_GATHER_UNIT: u32 = 32;
pub const DECODED_GATHER_SMEM_BYTES: u32 = 128 * (2 * DECODED_GATHER_UNIT + 8) * 2; // 18,432 B

pub const GATHER_SCAN_MAX_EXPERTS: u32 = 2048;
pub const GATHER_SCAN_TG_THREADS: u32 = 1024;
pub const GATHER_SCAN_SMEM_BYTES: u32 = (GATHER_SCAN_MAX_EXPERTS + GATHER_SCAN_MAX_EXPERTS + 32) * 4; // 16,512 B

const ALL_DTYPES = [_]c.DType{ .float32, .bfloat16, .float16, .int8, .uint8, .int32, .uint32 };
const ALL_QUANTS = [_]c.QuantFormat{ .bf16, .fp16 };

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
    .max_buffers = 20,
};

const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };
const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_F16: c.ValueType = .{ .dtype = .float16 };
const VT_U8: c.ValueType = .{ .dtype = .uint8 };
const VT_I32: c.ValueType = .{ .dtype = .int32 };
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
    .row_len = true,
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
    return .{
        .name = name,
        .spec = .scalar_u32,
        .required = true,
    };
}

fn refStub(comptime tag: []const u8) tree.CpuRefFn {
    return struct {
        fn run(ctx: *tree.CpuRefContext) anyerror!void {
            try ctx.record(tag);
        }
    }.run;
}

const TILES_STD = [_]c.TileShape{.{ .m = 16, .n = 32, .k = 32 }};

const MAP_SLOTS_F32_OUT: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_STD,
        .accepted_type_pairs = &.{
            .{ .in = VT_BF16, .out = VT_F32 },
            .{ .in = VT_F16, .out = VT_F32 },
            .{ .in = VT_F32, .out = VT_F32 },
            .{ .in = VT_U32, .out = VT_F32 },
        },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_STD,
        .accepted_type_pairs = &.{
            .{ .in = VT_F32, .out = VT_BF16 },
            .{ .in = VT_F32, .out = VT_F16 },
            .{ .in = VT_F32, .out = VT_F32 },
        },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

const MAP_SLOTS_U32: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_STD,
        .accepted_type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_STD,
        .accepted_type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

fn makeLoaderNode(
    comptime id: []const u8,
    comptime cpp_symbol: []const u8,
    comptime cpp_header: []const u8,
    comptime in_vt: c.ValueType,
    comptime out_vt: c.ValueType,
    comptime operands: []const c.OperandDecl,
) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_STD,
            .type_pairs = &.{.{ .in = in_vt, .out = out_vt }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = operands,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 16,
            .block_k = 32,
            .cpp_symbol = cpp_symbol,
            .cpp_header = cpp_header,
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

fn makeStoreNode(
    comptime id: []const u8,
    comptime cpp_symbol: []const u8,
    comptime cpp_header: []const u8,
    comptime in_vt: c.ValueType,
    comptime out_vt: c.ValueType,
    comptime operands: []const c.OperandDecl,
) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_STD,
            .type_pairs = &.{.{ .in = in_vt, .out = out_vt }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = operands,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 16,
            .block_k = 32,
            .cpp_symbol = cpp_symbol,
            .cpp_header = cpp_header,
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

fn makeMapGraph(
    comptime id: []const u8,
    comptime cpp_symbol: []const u8,
    comptime cpp_header: []const u8,
    comptime core_vt: c.ValueType,
    comptime smem_bytes: u32,
    comptime scalars: []const c.OperandDecl,
    comptime in_node: *const tree.KernelNode,
    comptime store_node: *const tree.KernelNode,
    comptime slots: tree.MapSlotContracts,
) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILES_STD,
                    .type_pairs = &.{.{ .in = core_vt, .out = core_vt }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = scalars,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 16,
                    .block_k = 32,
                    .cpp_symbol = cpp_symbol,
                    .cpp_header = cpp_header,
                },
                ROOT_OPERAND_CONSTRAINTS,
                smem_bytes,
                refStub(id),
                METAL_ONLY_BACKEND,
                .{ .in = in_node, .store = store_node },
                slots,
            ),
        },
    };
}

// ═══════════════════════════════════════════════════════════════════════════
// 1. Narrow 32-Column BF16 NAX GEMM (`NarrowGemmN32Core`, 3 graphs)
// ═══════════════════════════════════════════════════════════════════════════

const NARROW_HDR = "gemm_gather/narrow_gemm_n32_core.qkh.hpp";
const NARROW_SCALARS = [_]c.OperandDecl{ scalarU32("l_rows"), scalarU32("k_dim") };
const NARROW_IN_OPS = [_]c.OperandDecl{ roBuf("x", VT_BF16), roBuf("w", VT_BF16) };

const node_narrow_loader = makeLoaderNode("gemm_gather_narrow_bf16_loader", "NarrowGemmN32Bf16Loader", NARROW_HDR, VT_BF16, VT_F32, &NARROW_IN_OPS);
const node_narrow_store_bf16 = makeStoreNode("gemm_gather_narrow_bf16_store", "NarrowGemmN32Bf16Store", NARROW_HDR, VT_F32, VT_BF16, &.{woBuf("y", VT_BF16)});
const node_narrow_store_f16 = makeStoreNode("gemm_gather_narrow_f16_store", "NarrowGemmN32F16Store", NARROW_HDR, VT_F32, VT_F16, &.{woBuf("y", VT_F16)});
const node_narrow_store_f32 = makeStoreNode("gemm_gather_narrow_f32_store", "NarrowGemmN32F32Store", NARROW_HDR, VT_F32, VT_F32, &.{woBuf("y", VT_F32)});

pub const graph_gemm_gather_narrow_n32_bf16 = makeMapGraph("gemm_gather_narrow_n32_bf16", "NarrowGemmN32Core", NARROW_HDR, VT_F32, NARROW_SMEM_BYTES, &NARROW_SCALARS, &node_narrow_loader, &node_narrow_store_bf16, MAP_SLOTS_F32_OUT);
pub const graph_gemm_gather_narrow_n32_f16 = makeMapGraph("gemm_gather_narrow_n32_f16", "NarrowGemmN32Core", NARROW_HDR, VT_F32, NARROW_SMEM_BYTES, &NARROW_SCALARS, &node_narrow_loader, &node_narrow_store_f16, MAP_SLOTS_F32_OUT);
pub const graph_gemm_gather_narrow_n32_f32 = makeMapGraph("gemm_gather_narrow_n32_f32", "NarrowGemmN32Core", NARROW_HDR, VT_F32, NARROW_SMEM_BYTES, &NARROW_SCALARS, &node_narrow_loader, &node_narrow_store_f32, MAP_SLOTS_F32_OUT);

pub const NarrowGemmN32Params = params.HostParamsType(graph_gemm_gather_narrow_n32_bf16.single);

// ═══════════════════════════════════════════════════════════════════════════
// 2. MLX-Exact NAX NT GEMM (`MlxGemmNtCore`, 26 graphs)
// ═══════════════════════════════════════════════════════════════════════════

const MLX_GEMM_HDR = "gemm_gather/mlx_gemm_nt_core.qkh.hpp";
const MLX_GEMM_SCALARS = [_]c.OperandDecl{
    scalarU32("m_rows"),
    scalarU32("n_cols"),
    scalarU32("k_dim"),
    scalarU32("out_round_mode"),
};

const node_mlx_gemm_store_f32 = makeStoreNode("gemm_gather_mlx_gemm_f32_store", "MlxGemmNtF32Store", MLX_GEMM_HDR, VT_F32, VT_F32, &.{woBuf("y", VT_F32)});

fn makeMlxGemmGraph(
    comptime id: []const u8,
    comptime loader_sym: []const u8,
    comptime ta_vt: c.ValueType,
    comptime tb_vt: c.ValueType,
) tree.Graph {
    const ops = comptime [_]c.OperandDecl{ roBuf("a", ta_vt), roBuf("b", tb_vt) };
    const ldr = comptime makeLoaderNode(id ++ "_loader", loader_sym, MLX_GEMM_HDR, ta_vt, VT_F32, &ops);
    return makeMapGraph(id, "MlxGemmNtCore", MLX_GEMM_HDR, VT_F32, 0, &MLX_GEMM_SCALARS, &ldr, &node_mlx_gemm_store_f32, MAP_SLOTS_F32_OUT);
}

pub const graph_gemm_gather_mlx_nt_bf16_bf16_mma_bf16_single = makeMlxGemmGraph("gemm_gather_mlx_nt_bf16_bf16_mma_bf16_single", "MlxGemmBf16Bf16MmaBf16SingleLoader", VT_BF16, VT_BF16);
pub const graph_gemm_gather_mlx_nt_bf16_bf16_mma_bf16_blk = makeMlxGemmGraph("gemm_gather_mlx_nt_bf16_bf16_mma_bf16_blk", "MlxGemmBf16Bf16MmaBf16BlkLoader", VT_BF16, VT_BF16);
pub const graph_gemm_gather_mlx_nt_bf16_bf16_mma_f32_single = makeMlxGemmGraph("gemm_gather_mlx_nt_bf16_bf16_mma_f32_single", "MlxGemmBf16Bf16MmaF32SingleLoader", VT_BF16, VT_BF16);
pub const graph_gemm_gather_mlx_nt_bf16_bf16_mma_f32_blk = makeMlxGemmGraph("gemm_gather_mlx_nt_bf16_bf16_mma_f32_blk", "MlxGemmBf16Bf16MmaF32BlkLoader", VT_BF16, VT_BF16);

pub const graph_gemm_gather_mlx_nt_f16_f16_mma_f16_single = makeMlxGemmGraph("gemm_gather_mlx_nt_f16_f16_mma_f16_single", "MlxGemmF16F16MmaF16SingleLoader", VT_F16, VT_F16);
pub const graph_gemm_gather_mlx_nt_f16_f16_mma_f16_blk = makeMlxGemmGraph("gemm_gather_mlx_nt_f16_f16_mma_f16_blk", "MlxGemmF16F16MmaF16BlkLoader", VT_F16, VT_F16);
pub const graph_gemm_gather_mlx_nt_f16_f16_mma_f32_single = makeMlxGemmGraph("gemm_gather_mlx_nt_f16_f16_mma_f32_single", "MlxGemmF16F16MmaF32SingleLoader", VT_F16, VT_F16);
pub const graph_gemm_gather_mlx_nt_f16_f16_mma_f32_blk = makeMlxGemmGraph("gemm_gather_mlx_nt_f16_f16_mma_f32_blk", "MlxGemmF16F16MmaF32BlkLoader", VT_F16, VT_F16);

pub const graph_gemm_gather_mlx_nt_f32_f32_mma_f32_single = makeMlxGemmGraph("gemm_gather_mlx_nt_f32_f32_mma_f32_single", "MlxGemmF32F32MmaF32SingleLoader", VT_F32, VT_F32);
pub const graph_gemm_gather_mlx_nt_f32_f32_mma_f32_blk = makeMlxGemmGraph("gemm_gather_mlx_nt_f32_f32_mma_f32_blk", "MlxGemmF32F32MmaF32BlkLoader", VT_F32, VT_F32);

pub const graph_gemm_gather_mlx_nt_bf16_f32_mma_f32_single = makeMlxGemmGraph("gemm_gather_mlx_nt_bf16_f32_mma_f32_single", "MlxGemmBf16F32MmaF32SingleLoader", VT_BF16, VT_F32);
pub const graph_gemm_gather_mlx_nt_bf16_f32_mma_f32_blk = makeMlxGemmGraph("gemm_gather_mlx_nt_bf16_f32_mma_f32_blk", "MlxGemmBf16F32MmaF32BlkLoader", VT_BF16, VT_F32);
pub const graph_gemm_gather_mlx_nt_f32_bf16_mma_f32_single = makeMlxGemmGraph("gemm_gather_mlx_nt_f32_bf16_mma_f32_single", "MlxGemmF32Bf16MmaF32SingleLoader", VT_F32, VT_BF16);
pub const graph_gemm_gather_mlx_nt_f32_bf16_mma_f32_blk = makeMlxGemmGraph("gemm_gather_mlx_nt_f32_bf16_mma_f32_blk", "MlxGemmF32Bf16MmaF32BlkLoader", VT_F32, VT_BF16);
pub const graph_gemm_gather_mlx_nt_bf16_f32_mma_bf16_single = makeMlxGemmGraph("gemm_gather_mlx_nt_bf16_f32_mma_bf16_single", "MlxGemmBf16F32MmaBf16SingleLoader", VT_BF16, VT_F32);
pub const graph_gemm_gather_mlx_nt_bf16_f32_mma_bf16_blk = makeMlxGemmGraph("gemm_gather_mlx_nt_bf16_f32_mma_bf16_blk", "MlxGemmBf16F32MmaBf16BlkLoader", VT_BF16, VT_F32);
pub const graph_gemm_gather_mlx_nt_f32_bf16_mma_bf16_single = makeMlxGemmGraph("gemm_gather_mlx_nt_f32_bf16_mma_bf16_single", "MlxGemmF32Bf16MmaBf16SingleLoader", VT_F32, VT_BF16);
pub const graph_gemm_gather_mlx_nt_f32_bf16_mma_bf16_blk = makeMlxGemmGraph("gemm_gather_mlx_nt_f32_bf16_mma_bf16_blk", "MlxGemmF32Bf16MmaBf16BlkLoader", VT_F32, VT_BF16);

pub const graph_gemm_gather_mlx_nt_f16_f32_mma_f32_single = makeMlxGemmGraph("gemm_gather_mlx_nt_f16_f32_mma_f32_single", "MlxGemmF16F32MmaF32SingleLoader", VT_F16, VT_F32);
pub const graph_gemm_gather_mlx_nt_f16_f32_mma_f32_blk = makeMlxGemmGraph("gemm_gather_mlx_nt_f16_f32_mma_f32_blk", "MlxGemmF16F32MmaF32BlkLoader", VT_F16, VT_F32);
pub const graph_gemm_gather_mlx_nt_f32_f16_mma_f32_single = makeMlxGemmGraph("gemm_gather_mlx_nt_f32_f16_mma_f32_single", "MlxGemmF32F16MmaF32SingleLoader", VT_F32, VT_F16);
pub const graph_gemm_gather_mlx_nt_f32_f16_mma_f32_blk = makeMlxGemmGraph("gemm_gather_mlx_nt_f32_f16_mma_f32_blk", "MlxGemmF32F16MmaF32BlkLoader", VT_F32, VT_F16);
pub const graph_gemm_gather_mlx_nt_bf16_f16_mma_f32_single = makeMlxGemmGraph("gemm_gather_mlx_nt_bf16_f16_mma_f32_single", "MlxGemmBf16F16MmaF32SingleLoader", VT_BF16, VT_F16);
pub const graph_gemm_gather_mlx_nt_bf16_f16_mma_f32_blk = makeMlxGemmGraph("gemm_gather_mlx_nt_bf16_f16_mma_f32_blk", "MlxGemmBf16F16MmaF32BlkLoader", VT_BF16, VT_F16);
pub const graph_gemm_gather_mlx_nt_f16_bf16_mma_f32_single = makeMlxGemmGraph("gemm_gather_mlx_nt_f16_bf16_mma_f32_single", "MlxGemmF16Bf16MmaF32SingleLoader", VT_F16, VT_BF16);
pub const graph_gemm_gather_mlx_nt_f16_bf16_mma_f32_blk = makeMlxGemmGraph("gemm_gather_mlx_nt_f16_bf16_mma_f32_blk", "MlxGemmF16Bf16MmaF32BlkLoader", VT_F16, VT_BF16);

pub const MlxGemmNtParams = params.HostParamsType(graph_gemm_gather_mlx_nt_bf16_bf16_mma_bf16_single.single);

// ═══════════════════════════════════════════════════════════════════════════
// 3. Pluggable-Decoder Gathered MoE NAX (`DecodedGather{,Gu}Core`, 4 graphs)
// ═══════════════════════════════════════════════════════════════════════════

const DECODED_HDR = "gemm_gather/decoded_gather_core.qkh.hpp";
const DECODED_SCALARS = [_]c.OperandDecl{
    scalarU32("n_pairs"),
    scalarU32("n_cols"),
    scalarU32("k_dim"),
    scalarU32("n_experts"),
    scalarU32("row_bytes"),
};

const DECODED_PLAIN_BF16_OPS = [_]c.OperandDecl{ roBuf("x", VT_BF16), roBuf("w", VT_U8), roBuf("offs", VT_I32), roBuf("tiles", VT_I32) };
const DECODED_PLAIN_F16_OPS = [_]c.OperandDecl{ roBuf("x", VT_F16), roBuf("w", VT_U8), roBuf("offs", VT_I32), roBuf("tiles", VT_I32) };
const DECODED_GU_BF16_OPS = [_]c.OperandDecl{ roBuf("x", VT_BF16), roBuf("wg", VT_U8), roBuf("wu", VT_U8), roBuf("offs", VT_I32), roBuf("tiles", VT_I32), roBuf("wts", VT_F32), roBuf("lim", VT_F32) };
const DECODED_GU_F16_OPS = [_]c.OperandDecl{ roBuf("x", VT_F16), roBuf("wg", VT_U8), roBuf("wu", VT_U8), roBuf("offs", VT_I32), roBuf("tiles", VT_I32), roBuf("wts", VT_F32), roBuf("lim", VT_F32) };

const node_decoded_f16u32_bf16 = makeLoaderNode("gemm_gather_decoded_f16u32_bf16_loader", "DecodedF16Unit32Bf16Loader", DECODED_HDR, VT_BF16, VT_F32, &DECODED_PLAIN_BF16_OPS);
const node_decoded_f16u32_f16 = makeLoaderNode("gemm_gather_decoded_f16u32_f16_loader", "DecodedF16Unit32F16Loader", DECODED_HDR, VT_F16, VT_F32, &DECODED_PLAIN_F16_OPS);
const node_decoded_gu_f16u32_bf16 = makeLoaderNode("gemm_gather_decoded_gu_f16u32_bf16_loader", "DecodedF16Unit32GuBf16Loader", DECODED_HDR, VT_BF16, VT_F32, &DECODED_GU_BF16_OPS);
const node_decoded_gu_f16u32_f16 = makeLoaderNode("gemm_gather_decoded_gu_f16u32_f16_loader", "DecodedF16Unit32GuF16Loader", DECODED_HDR, VT_F16, VT_F32, &DECODED_GU_F16_OPS);

const node_decoded_store_bf16 = makeStoreNode("gemm_gather_decoded_bf16_store", "DecodedGatherBf16Store", DECODED_HDR, VT_F32, VT_BF16, &.{woBuf("out", VT_BF16)});
const node_decoded_store_f16 = makeStoreNode("gemm_gather_decoded_f16_store", "DecodedGatherF16Store", DECODED_HDR, VT_F32, VT_F16, &.{woBuf("out", VT_F16)});

pub const graph_gemm_gather_decoded_f16u32_bf16 = makeMapGraph("gemm_gather_decoded_f16u32_bf16", "DecodedGatherCore", DECODED_HDR, VT_F32, DECODED_GATHER_SMEM_BYTES, &DECODED_SCALARS, &node_decoded_f16u32_bf16, &node_decoded_store_bf16, MAP_SLOTS_F32_OUT);
pub const graph_gemm_gather_decoded_f16u32_f16 = makeMapGraph("gemm_gather_decoded_f16u32_f16", "DecodedGatherCore", DECODED_HDR, VT_F32, DECODED_GATHER_SMEM_BYTES, &DECODED_SCALARS, &node_decoded_f16u32_f16, &node_decoded_store_f16, MAP_SLOTS_F32_OUT);
pub const graph_gemm_gather_decoded_gu_f16u32_bf16 = makeMapGraph("gemm_gather_decoded_gu_f16u32_bf16", "DecodedGatherGuCore", DECODED_HDR, VT_F32, DECODED_GATHER_SMEM_BYTES, &DECODED_SCALARS, &node_decoded_gu_f16u32_bf16, &node_decoded_store_bf16, MAP_SLOTS_F32_OUT);
pub const graph_gemm_gather_decoded_gu_f16u32_f16 = makeMapGraph("gemm_gather_decoded_gu_f16u32_f16", "DecodedGatherGuCore", DECODED_HDR, VT_F32, DECODED_GATHER_SMEM_BYTES, &DECODED_SCALARS, &node_decoded_gu_f16u32_f16, &node_decoded_store_f16, MAP_SLOTS_F32_OUT);

pub const DecodedGatherParams = params.HostParamsType(graph_gemm_gather_decoded_f16u32_bf16.single);

// ═══════════════════════════════════════════════════════════════════════════
// 4. Gather QMM NAX Tile Scan (`GatherQmmTileScanCore`, 1 graph)
// ═══════════════════════════════════════════════════════════════════════════

const GATHER_QMM_HDR = "gemm_gather/gather_qmm_nax_core.qkh.hpp";
const SCAN_SCALARS = [_]c.OperandDecl{
    scalarU32("m_rows"),
    scalarU32("n_experts"),
    scalarU32("max_tiles"),
    scalarU32("bm"),
};

const node_scan_loader = makeLoaderNode("gemm_gather_qmm_scan_loader", "GatherQmmTileScanLoader", GATHER_QMM_HDR, VT_U32, VT_U32, &.{roBuf("idx", VT_U32)});
const node_scan_store = makeStoreNode("gemm_gather_qmm_scan_store", "GatherQmmTileScanStore", GATHER_QMM_HDR, VT_U32, VT_U32, &.{ woBuf("tiles", VT_U32), woBuf("tile_count", VT_U32) });

pub const graph_gemm_gather_qmm_tile_scan = makeMapGraph("gemm_gather_qmm_tile_scan", "GatherQmmTileScanCore", GATHER_QMM_HDR, VT_U32, GATHER_SCAN_SMEM_BYTES, &SCAN_SCALARS, &node_scan_loader, &node_scan_store, MAP_SLOTS_U32);

pub const GatherQmmTileScanParams = params.HostParamsType(graph_gemm_gather_qmm_tile_scan.single);

// ═══════════════════════════════════════════════════════════════════════════
// 5. Gather QMM NAX Seg / Db (`GatherQmmSegDbCore`, 60 graphs)
// ═══════════════════════════════════════════════════════════════════════════

const SEGDB_PLAIN_SCALARS = [_]c.OperandDecl{
    scalarU32("nw"),
    scalarU32("k_dim"),
    scalarU32("gx"),
    scalarU32("g_shift"),
    scalarU32("has_rmap"),
};

const SEGDB_PAIRED_SCALARS = [_]c.OperandDecl{
    scalarU32("nw"),
    scalarU32("k_dim"),
    scalarU32("gx"),
    scalarU32("g_shift"),
    scalarU32("has_rmap"),
    scalarU32("up_off"),
    scalarU32("epi_mode"),
    scalarU32("esc_mask"),
    scalarU32("weighted"),
    scalarU32("limit_u32"),
};

const SEGDB_AFFINE_PLAIN_OPS = [_]c.OperandDecl{
    roBuf("x", VT_BF16),
    roBuf("w", VT_U32),
    roBuf("scales", VT_BF16),
    roBuf("biases", VT_BF16),
    roBuf("tiles", VT_U32),
    roBuf("tile_count", VT_U32),
    roBuf("rmap", VT_U32),
};

const SEGDB_FP4_PLAIN_OPS = [_]c.OperandDecl{
    roBuf("x", VT_BF16),
    roBuf("w", VT_U32),
    roBuf("scales", VT_U8),
    roBuf("tiles", VT_U32),
    roBuf("tile_count", VT_U32),
    roBuf("rmap", VT_U32),
};

const SEGDB_AFFINE_PAIRED_OPS = [_]c.OperandDecl{
    roBuf("x", VT_BF16),
    roBuf("w", VT_U32),
    roBuf("scales", VT_BF16),
    roBuf("biases", VT_BF16),
    roBuf("up_w", VT_U32),
    roBuf("up_scales", VT_BF16),
    roBuf("up_biases", VT_BF16),
    roBuf("tiles", VT_U32),
    roBuf("tile_count", VT_U32),
    roBuf("rmap", VT_U32),
    roBuf("sigtab", VT_BF16),
    roBuf("gsc", VT_BF16),
    roBuf("usc", VT_BF16),
    roBuf("rw", VT_F32),
    roBuf("row_wt", VT_F32),
};

const SEGDB_FP4_PAIRED_OPS = [_]c.OperandDecl{
    roBuf("x", VT_BF16),
    roBuf("w", VT_U32),
    roBuf("scales", VT_U8),
    roBuf("up_w", VT_U32),
    roBuf("up_scales", VT_U8),
    roBuf("tiles", VT_U32),
    roBuf("tile_count", VT_U32),
    roBuf("rmap", VT_U32),
    roBuf("sigtab", VT_BF16),
    roBuf("gsc", VT_BF16),
    roBuf("usc", VT_BF16),
    roBuf("rw", VT_F32),
    roBuf("row_wt", VT_F32),
};

const node_gather_plain_store = makeStoreNode("gemm_gather_qmm_plain_store", "GatherQmmPlainStore", GATHER_QMM_HDR, VT_F32, VT_BF16, &.{woBuf("y", VT_BF16)});
const node_gather_paired_store = makeStoreNode("gemm_gather_qmm_paired_store", "GatherQmmPairedActStore", GATHER_QMM_HDR, VT_F32, VT_BF16, &.{woBuf("y", VT_BF16)});

pub fn segDbSmemBytes(sched_db: bool, bk: u32, pad: u32) u32 {
    return (if (sched_db) @as(u32, 2) else @as(u32, 1)) * 64 * (bk + 8) * 2 + pad;
}

fn makeSegDbGraph(
    comptime id: []const u8,
    comptime loader_sym: []const u8,
    comptime is_fp4: bool,
    comptime paired: bool,
    comptime sched_db: bool,
    comptime bk: u32,
    comptime pad: u32,
) tree.Graph {
    const ops: []const c.OperandDecl = if (paired)
        (if (is_fp4) &SEGDB_FP4_PAIRED_OPS else &SEGDB_AFFINE_PAIRED_OPS)
    else
        (if (is_fp4) &SEGDB_FP4_PLAIN_OPS else &SEGDB_AFFINE_PLAIN_OPS);
    const scalars: []const c.OperandDecl = if (paired) &SEGDB_PAIRED_SCALARS else &SEGDB_PLAIN_SCALARS;
    const store_node = if (paired) &node_gather_paired_store else &node_gather_plain_store;
    const ldr = comptime makeLoaderNode(id ++ "_loader", loader_sym, GATHER_QMM_HDR, VT_BF16, VT_F32, ops);
    return makeMapGraph(id, "GatherQmmSegDbCore", GATHER_QMM_HDR, VT_F32, segDbSmemBytes(sched_db, bk, pad), scalars, &ldr, store_node, MAP_SLOTS_F32_OUT);
}

pub const SegDbFmt = enum(u8) { affine2, affine3, affine4, affine8, mxfp4, nvfp4 };
pub const SegDbPlanKind = enum(u8) { db32, db64, db96, seg64, seg96_k128, seg128_k128 };

fn segDbFmtTag(comptime f: SegDbFmt) []const u8 {
    return switch (f) {
        .affine2 => "Affine2",
        .affine3 => "Affine3",
        .affine4 => "Affine4",
        .affine8 => "Affine8",
        .mxfp4 => "Mxfp4",
        .nvfp4 => "Nvfp4",
    };
}

fn segDbFmtSlug(comptime f: SegDbFmt) []const u8 {
    return @tagName(f);
}

fn segDbFmtIsFp4(comptime f: SegDbFmt) bool {
    return f == .mxfp4 or f == .nvfp4;
}

fn segDbPlanTag(comptime p: SegDbPlanKind) []const u8 {
    return switch (p) {
        .db32 => "Db32",
        .db64 => "Db64",
        .db96 => "Db96",
        .seg64 => "Seg64",
        .seg96_k128 => "Seg96K128",
        .seg128_k128 => "Seg128K128",
    };
}

fn segDbPlanIsDb(comptime p: SegDbPlanKind) bool {
    return p == .db32 or p == .db64 or p == .db96;
}

fn segDbPlanBk(comptime p: SegDbPlanKind) u32 {
    return switch (p) {
        .db32, .db64, .db96, .seg64 => 64,
        .seg96_k128, .seg128_k128 => 128,
    };
}

fn segDbPlanPad(comptime p: SegDbPlanKind) u32 {
    return if (p == .seg128_k128) 8192 else 0;
}

pub fn segDbGraph(comptime f: SegDbFmt, comptime p: SegDbPlanKind, comptime paired: bool) tree.Graph {
    const id = "gemm_gather_qmm_" ++ segDbFmtSlug(f) ++ "_" ++ @tagName(p) ++ (if (paired) "_paired" else "_plain");
    const sym = "GatherQmm" ++ segDbFmtTag(f) ++ segDbPlanTag(p) ++ "Loader";
    return makeSegDbGraph(id, sym, segDbFmtIsFp4(f), paired, segDbPlanIsDb(p), segDbPlanBk(p), segDbPlanPad(p));
}

pub const GatherQmmPlainParams = params.HostParamsType(segDbGraph(.affine4, .db64, false).single);
pub const GatherQmmPairedParams = params.HostParamsType(segDbGraph(.affine4, .db64, true).single);

// ═══════════════════════════════════════════════════════════════════════════
// 6. Gather QMM NAX Staged FP4 (`GatherQmmStagedCore`, 88 graphs)
// ═══════════════════════════════════════════════════════════════════════════

pub const StagedFp4Fmt = enum(u8) { mxfp4, nvfp4 };

pub const StagedTileSpec = struct {
    slug: []const u8,
    sym: []const u8,
    bm: u32,
    wm: u32,
    wn: u32,
    bn: u32,
    bk: u32,
    tg_a: bool,
};

pub const STAGED_TILES = [_]StagedTileSpec{
    .{ .slug = "b16_w1x2_n64_k64", .sym = "B16W1x2N64K64", .bm = 16, .wm = 1, .wn = 2, .bn = 64, .bk = 64, .tg_a = false },
    .{ .slug = "b32_w1x2_n64_k64", .sym = "B32W1x2N64K64", .bm = 32, .wm = 1, .wn = 2, .bn = 64, .bk = 64, .tg_a = false },
    .{ .slug = "b32_w2x1_n64_k64", .sym = "B32W2x1N64K64", .bm = 32, .wm = 2, .wn = 1, .bn = 64, .bk = 64, .tg_a = false },
    .{ .slug = "b32_w2x2_n64_k64", .sym = "B32W2x2N64K64", .bm = 32, .wm = 2, .wn = 2, .bn = 64, .bk = 64, .tg_a = false },
    .{ .slug = "b64_w4x1_n64_k64", .sym = "B64W4x1N64K64", .bm = 64, .wm = 4, .wn = 1, .bn = 64, .bk = 64, .tg_a = false },
    .{ .slug = "b128_w8x1_n64_k64", .sym = "B128W8x1N64K64", .bm = 128, .wm = 8, .wn = 1, .bn = 64, .bk = 64, .tg_a = false },
    .{ .slug = "b256_w16x1_n64_k64", .sym = "B256W16x1N64K64", .bm = 256, .wm = 16, .wn = 1, .bn = 64, .bk = 64, .tg_a = false },
    .{ .slug = "b64_w4x1_n64_k64_tga", .sym = "B64W4x1N64K64Tga", .bm = 64, .wm = 4, .wn = 1, .bn = 64, .bk = 64, .tg_a = true },
    .{ .slug = "b64_w2x1_n64_k64_tga", .sym = "B64W2x1N64K64Tga", .bm = 64, .wm = 2, .wn = 1, .bn = 64, .bk = 64, .tg_a = true },
    .{ .slug = "b64_w2x2_n64_k64_tga", .sym = "B64W2x2N64K64Tga", .bm = 64, .wm = 2, .wn = 2, .bn = 64, .bk = 64, .tg_a = true },
    .{ .slug = "b128_w8x1_n64_k64_tga", .sym = "B128W8x1N64K64Tga", .bm = 128, .wm = 8, .wn = 1, .bn = 64, .bk = 64, .tg_a = true },
    .{ .slug = "b128_w4x1_n64_k64_tga", .sym = "B128W4x1N64K64Tga", .bm = 128, .wm = 4, .wn = 1, .bn = 64, .bk = 64, .tg_a = true },
    .{ .slug = "b128_w4x2_n64_k64_tga", .sym = "B128W4x2N64K64Tga", .bm = 128, .wm = 4, .wn = 2, .bn = 64, .bk = 64, .tg_a = true },
    .{ .slug = "b64_w4x1_n64_k32", .sym = "B64W4x1N64K32", .bm = 64, .wm = 4, .wn = 1, .bn = 64, .bk = 32, .tg_a = false },
    .{ .slug = "b64_w4x2_n128_k32", .sym = "B64W4x2N128K32", .bm = 64, .wm = 4, .wn = 2, .bn = 128, .bk = 32, .tg_a = false },
    .{ .slug = "b128_w8x2_n128_k32", .sym = "B128W8x2N128K32", .bm = 128, .wm = 8, .wn = 2, .bn = 128, .bk = 32, .tg_a = false },
    .{ .slug = "b128_w4x2_n64_k32", .sym = "B128W4x2N64K32", .bm = 128, .wm = 4, .wn = 2, .bn = 64, .bk = 32, .tg_a = false },
    .{ .slug = "b128_w4x4_n128_k32", .sym = "B128W4x4N128K32", .bm = 128, .wm = 4, .wn = 4, .bn = 128, .bk = 32, .tg_a = false },
    .{ .slug = "b64_w2x2_n64_k32", .sym = "B64W2x2N64K32", .bm = 64, .wm = 2, .wn = 2, .bn = 64, .bk = 32, .tg_a = false },
    .{ .slug = "b64_w2x4_n128_k32", .sym = "B64W2x4N128K32", .bm = 64, .wm = 2, .wn = 4, .bn = 128, .bk = 32, .tg_a = false },
    .{ .slug = "b32_w2x4_n128_k32", .sym = "B32W2x4N128K32", .bm = 32, .wm = 2, .wn = 4, .bn = 128, .bk = 32, .tg_a = false },
    .{ .slug = "b64_w4x4_n256_k16", .sym = "B64W4x4N256K16", .bm = 64, .wm = 4, .wn = 4, .bn = 256, .bk = 16, .tg_a = false },
};

const STAGED_PLAIN_SCALARS = [_]c.OperandDecl{
    scalarU32("nw"),
    scalarU32("k_dim"),
    scalarU32("gx"),
    scalarU32("has_rmap"),
    scalarU32("scat_k"),
};

const STAGED_PAIRED_SCALARS = [_]c.OperandDecl{
    scalarU32("nw"),
    scalarU32("k_dim"),
    scalarU32("gx"),
    scalarU32("has_rmap"),
    scalarU32("up_off"),
    scalarU32("epi_mode"),
    scalarU32("esc_mask"),
    scalarU32("weighted"),
    scalarU32("limit_u32"),
};

const STAGED_FP4_PLAIN_OPS = [_]c.OperandDecl{
    roBuf("x", VT_BF16),
    roBuf("w", VT_U32),
    roBuf("scales", VT_U8),
    roBuf("tiles", VT_U32),
    roBuf("tile_count", VT_U32),
    roBuf("rmap", VT_U32),
    roBuf("ridx", VT_U32),
};

pub fn stagedSmemBytes(comptime spec: StagedTileSpec) u32 {
    return if (spec.tg_a)
        (spec.bn * (spec.bk + 8) + spec.bm * (spec.bk + 8)) * 2
    else
        2 * spec.bn * (spec.bk + 8) * 2;
}

pub fn stagedGraph(comptime f: StagedFp4Fmt, comptime tile_idx: usize, comptime paired: bool) tree.Graph {
    const spec = STAGED_TILES[tile_idx];
    const fmt_slug = @tagName(f);
    const fmt_tag = if (f == .nvfp4) "Nvfp4" else "Mxfp4";
    const id = "gemm_gather_staged_" ++ fmt_slug ++ "_" ++ spec.slug ++ (if (paired) "_paired" else "_plain");
    const sym = "GatherStaged" ++ fmt_tag ++ spec.sym ++ "Loader";
    const ops: []const c.OperandDecl = if (paired) &SEGDB_FP4_PAIRED_OPS else &STAGED_FP4_PLAIN_OPS;
    const scalars: []const c.OperandDecl = if (paired) &STAGED_PAIRED_SCALARS else &STAGED_PLAIN_SCALARS;
    const store_node = if (paired) &node_gather_paired_store else &node_gather_plain_store;
    const ldr = comptime makeLoaderNode(id ++ "_loader", sym, GATHER_QMM_HDR, VT_BF16, VT_F32, ops);
    return makeMapGraph(id, "GatherQmmStagedCore", GATHER_QMM_HDR, VT_F32, stagedSmemBytes(spec), scalars, &ldr, store_node, MAP_SLOTS_F32_OUT);
}

pub const GatherQmmStagedPlainParams = params.HostParamsType(stagedGraph(.nvfp4, 4, false).single);
pub const GatherQmmStagedPairedParams = params.HostParamsType(stagedGraph(.nvfp4, 4, true).single);

// ═══════════════════════════════════════════════════════════════════════════
// Complete Graph Table (182 graphs)
// ═══════════════════════════════════════════════════════════════════════════

const BASE_GRAPHS = [_]GraphEntry{
    // Narrow (3)
    .{ .graph = graph_gemm_gather_narrow_n32_bf16 },
    .{ .graph = graph_gemm_gather_narrow_n32_f16 },
    .{ .graph = graph_gemm_gather_narrow_n32_f32 },
    // MLX GEMM NT (26)
    .{ .graph = graph_gemm_gather_mlx_nt_bf16_bf16_mma_bf16_single },
    .{ .graph = graph_gemm_gather_mlx_nt_bf16_bf16_mma_bf16_blk },
    .{ .graph = graph_gemm_gather_mlx_nt_bf16_bf16_mma_f32_single },
    .{ .graph = graph_gemm_gather_mlx_nt_bf16_bf16_mma_f32_blk },
    .{ .graph = graph_gemm_gather_mlx_nt_f16_f16_mma_f16_single },
    .{ .graph = graph_gemm_gather_mlx_nt_f16_f16_mma_f16_blk },
    .{ .graph = graph_gemm_gather_mlx_nt_f16_f16_mma_f32_single },
    .{ .graph = graph_gemm_gather_mlx_nt_f16_f16_mma_f32_blk },
    .{ .graph = graph_gemm_gather_mlx_nt_f32_f32_mma_f32_single },
    .{ .graph = graph_gemm_gather_mlx_nt_f32_f32_mma_f32_blk },
    .{ .graph = graph_gemm_gather_mlx_nt_bf16_f32_mma_f32_single },
    .{ .graph = graph_gemm_gather_mlx_nt_bf16_f32_mma_f32_blk },
    .{ .graph = graph_gemm_gather_mlx_nt_f32_bf16_mma_f32_single },
    .{ .graph = graph_gemm_gather_mlx_nt_f32_bf16_mma_f32_blk },
    .{ .graph = graph_gemm_gather_mlx_nt_bf16_f32_mma_bf16_single },
    .{ .graph = graph_gemm_gather_mlx_nt_bf16_f32_mma_bf16_blk },
    .{ .graph = graph_gemm_gather_mlx_nt_f32_bf16_mma_bf16_single },
    .{ .graph = graph_gemm_gather_mlx_nt_f32_bf16_mma_bf16_blk },
    .{ .graph = graph_gemm_gather_mlx_nt_f16_f32_mma_f32_single },
    .{ .graph = graph_gemm_gather_mlx_nt_f16_f32_mma_f32_blk },
    .{ .graph = graph_gemm_gather_mlx_nt_f32_f16_mma_f32_single },
    .{ .graph = graph_gemm_gather_mlx_nt_f32_f16_mma_f32_blk },
    .{ .graph = graph_gemm_gather_mlx_nt_bf16_f16_mma_f32_single },
    .{ .graph = graph_gemm_gather_mlx_nt_bf16_f16_mma_f32_blk },
    .{ .graph = graph_gemm_gather_mlx_nt_f16_bf16_mma_f32_single },
    .{ .graph = graph_gemm_gather_mlx_nt_f16_bf16_mma_f32_blk },
    // Decoded Gather (4)
    .{ .graph = graph_gemm_gather_decoded_f16u32_bf16 },
    .{ .graph = graph_gemm_gather_decoded_f16u32_f16 },
    .{ .graph = graph_gemm_gather_decoded_gu_f16u32_bf16 },
    .{ .graph = graph_gemm_gather_decoded_gu_f16u32_f16 },
    // Gather QMM Tile Scan (1)
    .{ .graph = graph_gemm_gather_qmm_tile_scan },
};

const SEGDB_GRAPHS = blk: {
    @setEvalBranchQuota(2_000_000);
    const fmts = [_]SegDbFmt{ .affine2, .affine3, .affine4, .affine8, .mxfp4, .nvfp4 };
    const plain_plans = [_]SegDbPlanKind{ .db32, .db64, .db96, .seg64 };
    const paired_plans = [_]SegDbPlanKind{ .db32, .db64, .db96, .seg64, .seg96_k128, .seg128_k128 };
    var out: [fmts.len * (plain_plans.len + paired_plans.len)]GraphEntry = undefined;
    var idx: usize = 0;
    for (fmts) |f| {
        for (plain_plans) |p| {
            out[idx] = .{ .graph = segDbGraph(f, p, false) };
            idx += 1;
        }
        for (paired_plans) |p| {
            out[idx] = .{ .graph = segDbGraph(f, p, true) };
            idx += 1;
        }
    }
    break :blk out;
};

const STAGED_GRAPHS = blk: {
    @setEvalBranchQuota(4_000_000);
    const fmts = [_]StagedFp4Fmt{ .mxfp4, .nvfp4 };
    var out: [fmts.len * STAGED_TILES.len * 2]GraphEntry = undefined;
    var idx: usize = 0;
    for (fmts) |f| {
        for (0..STAGED_TILES.len) |ti| {
            out[idx] = .{ .graph = stagedGraph(f, ti, false) };
            idx += 1;
            out[idx] = .{ .graph = stagedGraph(f, ti, true) };
            idx += 1;
        }
    }
    break :blk out;
};

pub const GRAPHS = BASE_GRAPHS ++ SEGDB_GRAPHS ++ STAGED_GRAPHS;

test "gemm_gather/graphs: all 182 graphs validate comptime ABI layout" {
    @setEvalBranchQuota(5_000_000);
    try std.testing.expectEqual(@as(usize, 182), GRAPHS.len);
    inline for (GRAPHS) |entry| {
        const root = entry.graph.single;
        const abi = comptime params.deriveRootAbiLayout(root, .metal);
        try std.testing.expect(abi.buffers.len >= 3);
        try std.testing.expect(abi.params_buffer_index == abi.buffers.len);
    }
}
