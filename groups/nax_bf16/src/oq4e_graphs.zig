// SPDX-License-Identifier: Apache-2.0
//! Composable Standard BF16 NAX kernel-group DAG graphs (`turbonax-nax-bf16`).
//!
//! 14 graphs covering dense BM=64, narrow BM=16, and BM=32 MoE grouped-GEMM (+ deterministic
//! `DET_I32` scatter) over BF16 and MLX affine Q4-G64 loaders, row-invariant Q4-G64 GEMV
//! (`bf16`/`f16`/`f32`), and `sigtab` sigmoid-gate / SwiGLU epilogues.

const std = @import("std");
const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;

fn initMatmulCore(
    id: []const u8,
    contract: c.NodeContract,
    operand_constraints: c.OperandConstraints,
    tile_config: c.MatmulTileConfig,
    weight_value_type: ?c.ValueType,
    cpu_ref: tree.CpuRefFn,
    impls: c.BackendImpls,
    slots: tree.GemvSlots,
    slot_contracts: tree.GemvSlotContracts,
) tree.MatmulCore {
    return tree.MatmulCore.init(
        id,
        contract,
        operand_constraints,
        tile_config,
        weight_value_type,
        cpu_ref,
        impls,
        slots,
        slot_contracts,
    );
}

pub const Bf16TileLayout = struct {
    transpose_b: bool,
    align_m: bool,
    align_n: bool,
    align_k: bool,
    wm: u8,
    wn: u8,
};

pub const GraphEntry = struct {
    graph: tree.Graph,
    layout: ?Bf16TileLayout,
    math_mode: []const u8 = "fast",
};

const ALL_DTYPES = [_]c.DType{ .float32, .bfloat16, .float16, .int8, .uint8, .uint32, .int32, .uint64 };
const ALL_QUANTS = [_]c.QuantFormat{
    .bf16,
    .fp16,
    .mlx_q4_g64,
    .mlx_q8_g64,
    .mlx_q2_g64,
    .fp8_e4m3,
    .gguf_q4_0,
    .gguf_q8_0,
    .mxfp4,
};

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
    .indexed_list = false,
    .mask = false,
    .stencil_state = false,
};

const ALL_DOMAINS_WITH_INDEXED: c.IndexDomainSet = .{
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
    .max_buffers = 8,
};

const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };
const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_U8: c.ValueType = .{ .dtype = .uint8 };
const VT_U32: c.ValueType = .{ .dtype = .uint32 };
const VT_I32: c.ValueType = .{ .dtype = .int32 };

const METAL_ONLY_BACKEND: c.BackendImpls = .{
    .metal = .{ .entry_symbol = "qs_fusion_metal", .source_file = "fusion_metal.qk.hpp" },
    .cuda = null,
    .hip = null,
    .rdna4_hsa = null,
};

const ACT_PREPASS_SLOT: c.SlotContract = .{
    .accepted_granularity = .row_segment,
    .accepted_tiles = &TILE_NAX_BF16,
    .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
    .accepted_width_ratio = RATIO_1_1,
    .accepted_transforms = c.TransformSet.only_none,
    .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = true, .warp_idx = true, .row_len = true, .head_idx = false },
    .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 4 },
    .supports_load_before_prologue = false,
};

const TILE_NAX_BF16 = [_]c.TileShape{
    .{ .m = 64, .n = 64, .k = 32 },
    .{ .m = 64, .n = 64, .k = 64 },
    .{ .m = 64, .n = 128, .k = 32 },
    .{ .m = 128, .n = 64, .k = 32 },
    .{ .m = 32, .n = 64, .k = 32 },
    .{ .m = 16, .n = 64, .k = 32 },
    .{ .m = 16, .n = 32, .k = 32 },
    .{ .m = 16, .n = 16, .k = 16 },
};

fn refNaxBf16MatmulCore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_bf16_matmul_core");
}

fn refNaxBf16ActLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_bf16_act_loader");
}

fn refBf16DenseWeightLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("bf16_dense_weight_loader");
}

fn refNaxBf16StoreBf16(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_bf16_store_bf16");
}

fn refQ4RowInvCore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("q4_g64_row_invariant_gemv_core");
}

fn refQ4RowInvActLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("q4_row_inv_act_loader");
}

fn refQ4RowInvStore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("q4_row_inv_store");
}

fn refElemMap1DCore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("elem_map_1d_core");
}

fn refSigtabLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("sigtab_loader");
}

fn refElemStoreBf16Hw(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("elem_store_bf16_hw");
}

pub const node_nax_bf16_act_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_bf16_act_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_BF16,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{
            .row_idx = true,
            .col_idx = true,
            .k_idx = true,
            .batch_idx = false,
            .group_idx = false,
            .lane_idx = false,
            .warp_idx = false,
            .row_len = false,
            .head_idx = false,
        },
        .load_schedule = .default,
        .block_m = 16,
        .block_k = 16,
        .cpp_symbol = "NaxBf16ActLoader",
        .cpp_header = "nax_bf16/nax_bf16_matmul_core.qkh.hpp",
    },
    refNaxBf16ActLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_bf16_dense_weight_loader: tree.KernelNode = tree.KernelNode.init(
    "bf16_dense_weight_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_BF16,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "w_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{
            .row_idx = false,
            .col_idx = true,
            .k_idx = true,
            .batch_idx = false,
            .group_idx = false,
            .lane_idx = false,
            .warp_idx = false,
            .row_len = false,
            .head_idx = false,
        },
        .load_schedule = .default,
        .block_m = 16,
        .block_k = 16,
        .cpp_symbol = "Bf16DenseWeightLoader",
        .cpp_header = "nax_bf16/nax_bf16_matmul_core.qkh.hpp",
    },
    refBf16DenseWeightLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_nax_bf16_store_bf16: tree.KernelNode = tree.KernelNode.init(
    "nax_bf16_store_bf16",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_BF16,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "y_out", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{
            .row_idx = true,
            .col_idx = true,
            .k_idx = false,
            .batch_idx = false,
            .group_idx = false,
            .lane_idx = false,
            .warp_idx = false,
            .row_len = false,
            .head_idx = false,
        },
        .load_schedule = .default,
        .block_m = 16,
        .block_k = 16,
        .cpp_symbol = "NaxBf16StoreBf16",
        .cpp_header = "nax_bf16/nax_bf16_matmul_core.qkh.hpp",
    },
    refNaxBf16StoreBf16,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const NAX_BF16_MATMUL_SLOT_CONTRACTS: tree.GemvSlotContracts = .{
    .act_prepass = ACT_PREPASS_SLOT,
    .act = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILE_NAX_BF16,
        .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = true, .batch_idx = true, .group_idx = true, .lane_idx = true, .warp_idx = true, .row_len = true, .head_idx = false },
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 4 },
        .supports_load_before_prologue = false,
    },
    .weight = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILE_NAX_BF16,
        .accepted_type_pairs = &.{
            .{ .in = VT_BF16, .out = VT_BF16 },
            .{ .in = .{ .quant = .mlx_q4_g64 }, .out = VT_BF16 },
            .{ .in = .{ .quant = .mlx_q8_g64 }, .out = VT_BF16 },
            .{ .in = .{ .quant = .mlx_q2_g64 }, .out = VT_BF16 },
            .{ .in = .{ .quant = .fp8_e4m3 }, .out = VT_BF16 },
            .{ .in = .{ .quant = .gguf_q4_0 }, .out = VT_BF16 },
            .{ .in = .{ .quant = .gguf_q8_0 }, .out = VT_BF16 },
            .{ .in = .{ .quant = .mxfp4 }, .out = VT_BF16 },
        },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = .{ .row_idx = false, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = true, .lane_idx = true, .warp_idx = true, .row_len = false, .head_idx = false },
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 6 },
        .supports_load_before_prologue = false,
    },
    .k_fold = .{
        .accepted_granularity = .block_1d,
        .accepted_tiles = &TILE_NAX_BF16,
        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = true, .lane_idx = true, .warp_idx = true, .row_len = false, .head_idx = false },
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 4 },
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILE_NAX_BF16,
        .accepted_type_pairs = &.{ .{ .in = VT_F32, .out = VT_BF16 }, .{ .in = VT_F32, .out = VT_F32 } },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = true, .group_idx = false, .lane_idx = true, .warp_idx = true, .row_len = true, .head_idx = false },
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 4 },
        .supports_load_before_prologue = false,
    },
};

const NAX_BF16_MATMUL_CORE_CONTRACT: c.NodeContract = .{
    .role = .core_matmul,
    .in_arity = 2,
    .out_arity = 1,
    .granularity = .tile_2d,
    .supported_tiles = &TILE_NAX_BF16,
    .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
    .width_ratio = RATIO_1_1,
    .output_transform = .none,
    .operands = &.{
        .{ .name = "m_dim", .spec = .scalar_u32, .required = true },
        .{ .name = "n_dim", .spec = .scalar_u32, .required = true },
        .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
    },
    .needs_context = c.ContextMask.empty,
    .load_schedule = .default,
    .block_m = 64,
    .block_k = 32,
    .cpp_symbol = "NaxBf16MatmulCore",
    .cpp_header = "nax_bf16/nax_bf16_matmul_core.qkh.hpp",
};

/// Composable Metal 4.0 NAX dense BF16 NT GEMM (`Y[M, N] = X[M, K] @ W[N, K]^T`, `k_fold = null`).
pub const graph_nax_bf16_gemm_nt_bf16: tree.Graph = .{
    .single = .{
        .matmul = initMatmulCore(
            "nax_bf16_gemm_nt_bf16",
            NAX_BF16_MATMUL_CORE_CONTRACT,
            ROOT_OPERAND_CONSTRAINTS,
            .{
                .bm = 64,
                .bn = 64,
                .fg = 32,
                .nsg = 4,
                .sg_b = 1,
                .mode2_pipe = false,
                .paired_n = false,
                .split_k = 1,
                .swz = 0,
                .comptime_n = 0,
                .comptime_k = 0,
                .bf16_layout = null,
            },
            null,
            refNaxBf16MatmulCore,
            METAL_ONLY_BACKEND,
            .{
                .act_prepass = null,
                .act = &node_nax_bf16_act_loader,
                .weight = &node_bf16_dense_weight_loader,
                .k_fold = null,
                .store = &node_nax_bf16_store_bf16,
            },
            NAX_BF16_MATMUL_SLOT_CONTRACTS,
        ),
    },
};

fn refMlxAffineQ4G64WeightLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("mlx_affine_q4_g64_weight_loader");
}

fn makeMlxAffineG64WeightLoaderNode(
    comptime id: []const u8,
    comptime quant: c.QuantFormat,
    comptime cpp_symbol: []const u8,
    comptime cpu_ref: tree.CpuRefFn,
) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .tile_2d,
            .supported_tiles = &TILE_NAX_BF16,
            .type_pairs = &.{.{ .in = .{ .quant = quant }, .out = VT_BF16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                .{ .name = "w_q", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                .{ .name = "w_scales", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .group } }, .required = true },
                .{ .name = "w_biases", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            },
            .needs_context = .{
                .row_idx = false,
                .col_idx = true,
                .k_idx = true,
                .batch_idx = false,
                .group_idx = true,
                .lane_idx = false,
                .warp_idx = false,
                .row_len = false,
                .head_idx = false,
            },
            .load_schedule = .default,
            .block_m = 16,
            .block_k = 32,
            .cpp_symbol = cpp_symbol,
            .cpp_header = "nax_bf16/nax_bf16_mlx_affine_loaders.qkh.hpp",
        },
        cpu_ref,
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

pub const node_mlx_affine_q4_g64_weight_loader: tree.KernelNode = makeMlxAffineG64WeightLoaderNode(
    "mlx_affine_q4_g64_weight_loader",
    .mlx_q4_g64,
    "MlxAffineQ4G64WeightLoader",
    refMlxAffineQ4G64WeightLoader,
);

fn makeNaxBf16QuantGraph(
    comptime id: []const u8,
    comptime weight_loader: *const tree.KernelNode,
) tree.Graph {
    return .{
        .single = .{
            .matmul = initMatmulCore(
                id,
                NAX_BF16_MATMUL_CORE_CONTRACT,
                ROOT_OPERAND_CONSTRAINTS,
                .{
                    .bm = 64,
                    .bn = 64,
                    .fg = 32,
                    .nsg = 4,
                    .sg_b = 1,
                    .mode2_pipe = false,
                    .paired_n = false,
                    .split_k = 1,
                    .swz = 0,
                    .comptime_n = 0,
                    .comptime_k = 0,
                    .bf16_layout = null,
                },
                null,
                refNaxBf16MatmulCore,
                METAL_ONLY_BACKEND,
                .{
                    .act_prepass = null,
                    .act = &node_nax_bf16_act_loader,
                    .weight = weight_loader,
                    .k_fold = null,
                    .store = &node_nax_bf16_store_bf16,
                },
                NAX_BF16_MATMUL_SLOT_CONTRACTS,
            ),
        },
    };
}

/// Composable Metal 4.0 NAX BF16 GEMM with swappable MLX affine Q4_G64 weight loader.
pub const graph_nax_bf16_gemm_q4_g64_bf16: tree.Graph = makeNaxBf16QuantGraph(
    "nax_bf16_gemm_q4_g64_bf16",
    &node_mlx_affine_q4_g64_weight_loader,
);

// ── Narrow Decode Core & MoE Core ───────────────────────────────────────────

fn refNaxBf16NarrowDecodeCore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_bf16_narrow_decode_core");
}

fn refNaxBf16MoeCore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_bf16_moe_core");
}

fn refNaxBf16MoeDetI32ScatterStore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_bf16_moe_det_i32_scatter_store");
}

const NAX_BF16_NARROW_CORE_CONTRACT: c.NodeContract = .{
    .role = .core_matmul,
    .in_arity = 2,
    .out_arity = 1,
    .granularity = .tile_2d,
    .supported_tiles = &TILE_NAX_BF16,
    .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
    .width_ratio = RATIO_1_1,
    .output_transform = .none,
    .operands = &.{
        .{ .name = "m_dim", .spec = .scalar_u32, .required = true },
        .{ .name = "n_dim", .spec = .scalar_u32, .required = true },
        .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
    },
    .needs_context = c.ContextMask.empty,
    .load_schedule = .default,
    .block_m = 16,
    .block_k = 32,
    .cpp_symbol = "NaxBf16NarrowDecodeCore",
    .cpp_header = "nax_bf16/nax_bf16_narrow_core.qkh.hpp",
};

const NAX_BF16_NARROW_TILE_CONFIG: c.MatmulTileConfig = .{
    .bm = 16,
    .bn = 64,
    .fg = 32,
    .nsg = 4,
    .sg_b = 1,
    .mode2_pipe = false,
    .paired_n = false,
    .split_k = 2,
    .swz = 0,
    .comptime_n = 0,
    .comptime_k = 0,
    .bf16_layout = null,
};

fn makeNaxBf16NarrowGraph(
    comptime id: []const u8,
    comptime weight_loader: *const tree.KernelNode,
    comptime store_hook: *const tree.KernelNode,
) tree.Graph {
    return .{
        .single = .{
            .matmul = initMatmulCore(
                id,
                NAX_BF16_NARROW_CORE_CONTRACT,
                ROOT_OPERAND_CONSTRAINTS,
                NAX_BF16_NARROW_TILE_CONFIG,
                null,
                refNaxBf16NarrowDecodeCore,
                METAL_ONLY_BACKEND,
                .{
                    .act_prepass = null,
                    .act = &node_nax_bf16_act_loader,
                    .weight = weight_loader,
                    .k_fold = null,
                    .store = store_hook,
                },
                NAX_BF16_MATMUL_SLOT_CONTRACTS,
            ),
        },
    };
}

/// Composable Metal 4.0 NAX BF16 narrow small-M / Split-K decode GEMM (dense BF16 NT).
pub const graph_nax_bf16_narrow_nt_bf16: tree.Graph = makeNaxBf16NarrowGraph(
    "nax_bf16_narrow_nt_bf16",
    &node_bf16_dense_weight_loader,
    &node_nax_bf16_store_bf16,
);

pub const node_nax_bf16_moe_det_i32_scatter_store: tree.KernelNode = tree.KernelNode.init(
    "nax_bf16_moe_det_i32_scatter_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_BF16,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_I32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "scatter_indices", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
            .{ .name = "route_weights", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "y_acc", .spec = .{ .buffer_rw = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "y_hi", .spec = .{ .buffer_rw = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{
            .row_idx = true,
            .col_idx = true,
            .k_idx = false,
            .batch_idx = false,
            .group_idx = false,
            .lane_idx = false,
            .warp_idx = false,
            .row_len = false,
            .head_idx = false,
        },
        .load_schedule = .default,
        .block_m = 16,
        .block_k = 16,
        .cpp_symbol = "NaxBf16MoeDetI32ScatterStore",
        .cpp_header = "nax_bf16/nax_bf16_moe_core.qkh.hpp",
    },
    refNaxBf16MoeDetI32ScatterStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_nax_bf16_moe_det_i32_ovf_flags: tree.KernelNode = tree.KernelNode.init(
    "nax_bf16_moe_det_i32_ovf_flags",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_BF16,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "y_ovf", .spec = .{ .buffer_rw = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
            .{ .name = "y_row_ovf", .spec = .{ .buffer_rw = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = .{
            .row_idx = true,
            .col_idx = false,
            .k_idx = false,
            .batch_idx = false,
            .group_idx = false,
            .lane_idx = false,
            .warp_idx = false,
            .row_len = false,
            .head_idx = false,
        },
        .load_schedule = .default,
        .block_m = 16,
        .block_k = 16,
        .cpp_symbol = "NaxBf16MoeDetI32OvfFlags",
        .cpp_header = "nax_bf16/nax_bf16_moe_core.qkh.hpp",
    },
    refNaxBf16MoeDetI32ScatterStore,
    METAL_ONLY_BACKEND,
    null,
    &node_nax_bf16_moe_det_i32_scatter_store,
);

const NAX_BF16_MOE_OPERAND_CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = ALL_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS_WITH_INDEXED,
    .max_buffers = 14,
};

pub const NAX_BF16_MOE_SLOT_CONTRACTS: tree.GemvSlotContracts = .{
    .act_prepass = NAX_BF16_MATMUL_SLOT_CONTRACTS.act_prepass,
    .act = NAX_BF16_MATMUL_SLOT_CONTRACTS.act,
    .weight = NAX_BF16_MATMUL_SLOT_CONTRACTS.weight,
    .k_fold = NAX_BF16_MATMUL_SLOT_CONTRACTS.k_fold,
    .store = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILE_NAX_BF16,
        .accepted_type_pairs = &.{
            .{ .in = VT_F32, .out = VT_BF16 },
            .{ .in = VT_F32, .out = VT_F32 },
            .{ .in = VT_F32, .out = VT_U32 },
            .{ .in = VT_U32, .out = VT_I32 },
            .{ .in = VT_F32, .out = VT_I32 },
        },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = NAX_BF16_MATMUL_SLOT_CONTRACTS.store.available_context,
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS_WITH_INDEXED, .max_buffers = 8 },
        .supports_load_before_prologue = false,
    },
};

const NAX_BF16_MOE_CORE_CONTRACT: c.NodeContract = .{
    .role = .core_matmul,
    .in_arity = 2,
    .out_arity = 1,
    .granularity = .tile_2d,
    .supported_tiles = &TILE_NAX_BF16,
    .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
    .width_ratio = RATIO_1_1,
    .output_transform = .none,
    .operands = &.{
        .{ .name = "expert_offsets", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        .{ .name = "token_indices", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        .{ .name = "num_experts", .spec = .scalar_u32, .required = true },
        .{ .name = "total_assignments", .spec = .scalar_u32, .required = true },
        .{ .name = "n_dim", .spec = .scalar_u32, .required = true },
        .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
    },
    .needs_context = c.ContextMask.empty,
    .load_schedule = .default,
    .block_m = 32,
    .block_k = 32,
    .cpp_symbol = "NaxBf16MoeCore",
    .cpp_header = "nax_bf16/nax_bf16_moe_core.qkh.hpp",
};

const NAX_BF16_MOE_TILE_CONFIG: c.MatmulTileConfig = .{
    .bm = 32,
    .bn = 64,
    .fg = 32,
    .nsg = 4,
    .sg_b = 1,
    .mode2_pipe = false,
    .paired_n = false,
    .split_k = 1,
    .swz = 0,
    .comptime_n = 0,
    .comptime_k = 0,
    .bf16_layout = null,
};

fn makeNaxBf16MoeGraph(
    comptime id: []const u8,
    comptime weight_loader: *const tree.KernelNode,
    comptime store_hook: *const tree.KernelNode,
) tree.Graph {
    return .{
        .single = .{
            .matmul = initMatmulCore(
                id,
                NAX_BF16_MOE_CORE_CONTRACT,
                NAX_BF16_MOE_OPERAND_CONSTRAINTS,
                NAX_BF16_MOE_TILE_CONFIG,
                null,
                refNaxBf16MoeCore,
                METAL_ONLY_BACKEND,
                .{
                    .act_prepass = null,
                    .act = &node_nax_bf16_act_loader,
                    .weight = weight_loader,
                    .k_fold = null,
                    .store = store_hook,
                },
                NAX_BF16_MOE_SLOT_CONTRACTS,
            ),
        },
    };
}

/// Composable Metal 4.0 NAX BF16 MoE grouped GEMM (direct BF16 NT, grouped BF16 output).
pub const graph_nax_bf16_moe_nt_bf16: tree.Graph = makeNaxBf16MoeGraph(
    "nax_bf16_moe_nt_bf16",
    &node_bf16_dense_weight_loader,
    &node_nax_bf16_store_bf16,
);

/// Composable Metal 4.0 NAX BF16 MoE grouped GEMM (direct BF16 NT, deterministic Q31.22 DET_I32=2 scatter-add).
pub const graph_nax_bf16_moe_nt_scatter_det_i32: tree.Graph = makeNaxBf16MoeGraph(
    "nax_bf16_moe_nt_scatter_det_i32",
    &node_bf16_dense_weight_loader,
    &node_nax_bf16_moe_det_i32_ovf_flags,
);

/// Composable Metal 4.0 NAX BF16 MoE grouped GEMM (swappable MLX affine Q4_G64, grouped BF16 output).
pub const graph_nax_bf16_moe_q4_g64_bf16: tree.Graph = makeNaxBf16MoeGraph(
    "nax_bf16_moe_q4_g64_bf16",
    &node_mlx_affine_q4_g64_weight_loader,
    &node_nax_bf16_store_bf16,
);

/// Composable Metal 4.0 NAX BF16 MoE grouped GEMM (swappable MLX affine Q4_G64, deterministic Q31.22 DET_I32=2 scatter-add).
pub const graph_nax_bf16_moe_q4_g64_scatter_det_i32: tree.Graph = makeNaxBf16MoeGraph(
    "nax_bf16_moe_q4_g64_scatter_det_i32",
    &node_mlx_affine_q4_g64_weight_loader,
    &node_nax_bf16_moe_det_i32_ovf_flags,
);

// ── Row-Invariant Affine Q4-G64 SIMT GEMV (BF16 / F16 / F32) ─────────────────

const VT_F16: c.ValueType = .{ .dtype = .float16 };

const Q4_ROW_INV_TILES = [_]c.TileShape{
    .{ .m = 1, .n = 8, .k = 64 },
};

const Q4_ROW_INV_COL_CTX: c.ContextMask = .{
    .row_idx = false,
    .col_idx = true,
    .k_idx = false,
    .batch_idx = false,
    .group_idx = false,
    .lane_idx = false,
    .warp_idx = false,
    .row_len = false,
    .head_idx = false,
};

const Q4_ROW_INV_FULL_CTX: c.ContextMask = .{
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

const Q4_ROW_INV_CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = ALL_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS,
    .max_buffers = 8,
};

fn makeQ4RowInvActNode(comptime id: []const u8, comptime vt: c.ValueType, comptime sym: []const u8) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .tile_2d,
            .supported_tiles = &Q4_ROW_INV_TILES,
            .type_pairs = &.{.{ .in = vt, .out = vt }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                .{ .name = "scales", .spec = .{ .buffer_ro = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .group } }, .required = true },
                .{ .name = "biases", .spec = .{ .buffer_ro = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            },
            .needs_context = Q4_ROW_INV_COL_CTX,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 64,
            .cpp_symbol = sym,
            .cpp_header = "nax_bf16/nax_bf16_q4_row_invariant_core.qkh.hpp",
        },
        refQ4RowInvActLoader,
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

fn makeQ4RowInvStoreNode(comptime id: []const u8, comptime vt: c.ValueType, comptime sym: []const u8) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .tile_2d,
            .supported_tiles = &Q4_ROW_INV_TILES,
            .type_pairs = &.{.{ .in = VT_F32, .out = vt }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                .{ .name = "y_out", .spec = .{ .buffer_wo = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            },
            .needs_context = Q4_ROW_INV_COL_CTX,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 64,
            .cpp_symbol = sym,
            .cpp_header = "nax_bf16/nax_bf16_q4_row_invariant_core.qkh.hpp",
        },
        refQ4RowInvStore,
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

const node_q4_row_inv_act_bf16 = makeQ4RowInvActNode("q4_row_inv_act_bf16", VT_BF16, "Q4RowInvActBf16Loader");
const node_q4_row_inv_act_f16 = makeQ4RowInvActNode("q4_row_inv_act_f16", VT_F16, "Q4RowInvActF16Loader");
const node_q4_row_inv_act_f32 = makeQ4RowInvActNode("q4_row_inv_act_f32", VT_F32, "Q4RowInvActF32Loader");

const node_q4_row_inv_store_bf16 = makeQ4RowInvStoreNode("q4_row_inv_store_bf16", VT_BF16, "Q4RowInvStoreBf16");
const node_q4_row_inv_store_f16 = makeQ4RowInvStoreNode("q4_row_inv_store_f16", VT_F16, "Q4RowInvStoreF16");
const node_q4_row_inv_store_f32 = makeQ4RowInvStoreNode("q4_row_inv_store_f32", VT_F32, "Q4RowInvStoreF32");

fn makeQ4RowInvGraph(
    comptime id: []const u8,
    comptime vt: c.ValueType,
    comptime in_node: *const tree.KernelNode,
    comptime store_node: *const tree.KernelNode,
) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .tile_2d,
                    .supported_tiles = &Q4_ROW_INV_TILES,
                    .type_pairs = &.{.{ .in = vt, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        .{ .name = "w_q", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                        .{ .name = "m_dim", .spec = .scalar_u32, .required = true },
                        .{ .name = "n_dim", .spec = .scalar_u32, .required = true },
                        .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 64,
                    .cpp_symbol = "Q4G64RowInvariantGemvCore",
                    .cpp_header = "nax_bf16/nax_bf16_q4_row_invariant_core.qkh.hpp",
                },
                Q4_ROW_INV_CONSTRAINTS,
                0,
                refQ4RowInvCore,
                METAL_ONLY_BACKEND,
                .{ .in = in_node, .store = store_node },
                .{
                    .in = .{
                        .accepted_granularity = .tile_2d,
                        .accepted_tiles = &Q4_ROW_INV_TILES,
                        .accepted_type_pairs = &.{.{ .in = vt, .out = vt }},
                        .accepted_width_ratio = RATIO_1_1,
                        .accepted_transforms = c.TransformSet.only_none,
                        .available_context = Q4_ROW_INV_FULL_CTX,
                        .operand_constraints = Q4_ROW_INV_CONSTRAINTS,
                        .supports_load_before_prologue = false,
                    },
                    .store = .{
                        .accepted_granularity = .tile_2d,
                        .accepted_tiles = &Q4_ROW_INV_TILES,
                        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = vt }},
                        .accepted_width_ratio = RATIO_1_1,
                        .accepted_transforms = c.TransformSet.only_none,
                        .available_context = Q4_ROW_INV_FULL_CTX,
                        .operand_constraints = Q4_ROW_INV_CONSTRAINTS,
                        .supports_load_before_prologue = false,
                    },
                },
            ).withFnConstParams(&.{ "n_dim", "k_dim" }),
        },
    };
}

pub const graph_nax_bf16_q4_g64_row_inv_bf16: tree.Graph = makeQ4RowInvGraph(
    "nax_bf16_q4_g64_row_inv_bf16",
    VT_BF16,
    &node_q4_row_inv_act_bf16,
    &node_q4_row_inv_store_bf16,
);

pub const graph_nax_bf16_q4_g64_row_inv_f16: tree.Graph = makeQ4RowInvGraph(
    "nax_bf16_q4_g64_row_inv_f16",
    VT_F16,
    &node_q4_row_inv_act_f16,
    &node_q4_row_inv_store_f16,
);

pub const graph_nax_bf16_q4_g64_row_inv_f32: tree.Graph = makeQ4RowInvGraph(
    "nax_bf16_q4_g64_row_inv_f32",
    VT_F32,
    &node_q4_row_inv_act_f32,
    &node_q4_row_inv_store_f32,
);

// ============================================================================
// Exact sigtab[65536] BF16 Gates & SwiGLU on Shared Composable ElemMap1DCore
// ============================================================================

const SIGTAB_TILES = [_]c.TileShape{
    .{ .m = 1, .n = 64, .k = 16 },
    .{ .m = 16, .n = 16, .k = 16 },
};

const SIGTAB_CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = ALL_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS,
    .max_buffers = 8,
};

const SIGTAB_COL_CTX: c.ContextMask = .{
    .row_idx = false,
    .col_idx = true,
    .k_idx = false,
    .batch_idx = false,
    .group_idx = false,
    .lane_idx = false,
    .warp_idx = false,
    .row_len = false,
    .head_idx = false,
};

const SIGTAB_FULL_CTX: c.ContextMask = .{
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

const SIGTAB_HDR = "nax_bf16/nax_bf16_sigtab_gates_core.qkh.hpp";

fn makeSigtabLoaderNode(
    comptime id: []const u8,
    comptime sym: []const u8,
    comptime ops: []const c.OperandDecl,
) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .element,
            .supported_tiles = &SIGTAB_TILES,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = ops,
            .needs_context = SIGTAB_COL_CTX,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 1,
            .cpp_symbol = sym,
            .cpp_header = SIGTAB_HDR,
        },
        refSigtabLoader,
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

const node_elem_store_bf16_hw: tree.KernelNode = tree.KernelNode.init(
    "elem_store_bf16_hw",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &SIGTAB_TILES,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "y_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = SIGTAB_COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "ElemStoreBf16Hw",
        .cpp_header = SIGTAB_HDR,
    },
    refElemStoreBf16Hw,
    METAL_ONLY_BACKEND,
    null,
    null,
);

const node_sigtab_sigmoid_gate_mul_loader = makeSigtabLoaderNode(
    "sigtab_sigmoid_gate_mul_bf16_loader",
    "SigtabSigmoidGateMulBf16Loader",
    &.{
        .{ .name = "x", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        .{ .name = "gate", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        .{ .name = "sigtab", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        .{ .name = "group_size", .spec = .scalar_u32, .required = true },
    },
);

const node_sigtab_strided_sigmoid_gate_mul_loader = makeSigtabLoaderNode(
    "sigtab_strided_sigmoid_gate_mul_bf16_loader",
    "SigtabStridedSigmoidGateMulBf16Loader",
    &.{
        .{ .name = "x", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        .{ .name = "gate", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        .{ .name = "sigtab", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        .{ .name = "d_dim", .spec = .scalar_u32, .required = true },
        .{ .name = "h_dim", .spec = .scalar_u32, .required = true },
        .{ .name = "s_dim", .spec = .scalar_u32, .required = true },
        .{ .name = "xs0", .spec = .scalar_u32, .required = true },
        .{ .name = "xs1", .spec = .scalar_u32, .required = true },
        .{ .name = "xs2", .spec = .scalar_u32, .required = true },
        .{ .name = "xs3", .spec = .scalar_u32, .required = true },
        .{ .name = "gs0", .spec = .scalar_u32, .required = true },
        .{ .name = "gs1", .spec = .scalar_u32, .required = true },
        .{ .name = "gs2", .spec = .scalar_u32, .required = true },
        .{ .name = "gs3", .spec = .scalar_u32, .required = true },
    },
);

const node_sigtab_swiglu_loader = makeSigtabLoaderNode(
    "sigtab_swiglu_bf16_loader",
    "SigtabSwigluBf16Loader",
    &.{
        .{ .name = "gate", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        .{ .name = "up", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        .{ .name = "sigtab", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    },
);

const node_sigtab_swiglu_joined_loader = makeSigtabLoaderNode(
    "sigtab_swiglu_joined_bf16_loader",
    "SigtabSwigluJoinedBf16Loader",
    &.{
        .{ .name = "both", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        .{ .name = "sigtab", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        .{ .name = "f_dim", .spec = .scalar_u32, .required = true },
    },
);

fn makeSigtabElemGraph(
    comptime id: []const u8,
    comptime in_node: *const tree.KernelNode,
) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .element,
                    .supported_tiles = &SIGTAB_TILES,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        .{ .name = "n_elems", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 1,
                    .cpp_symbol = "ElemMap1DCore",
                    .cpp_header = SIGTAB_HDR,
                },
                SIGTAB_CONSTRAINTS,
                0,
                refElemMap1DCore,
                METAL_ONLY_BACKEND,
                .{ .in = in_node, .store = &node_elem_store_bf16_hw },
                .{
                    .in = .{
                        .accepted_granularity = .element,
                        .accepted_tiles = &SIGTAB_TILES,
                        .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                        .accepted_width_ratio = RATIO_1_1,
                        .accepted_transforms = c.TransformSet.only_none,
                        .available_context = SIGTAB_FULL_CTX,
                        .operand_constraints = SIGTAB_CONSTRAINTS,
                        .supports_load_before_prologue = false,
                    },
                    .store = .{
                        .accepted_granularity = .element,
                        .accepted_tiles = &SIGTAB_TILES,
                        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
                        .accepted_width_ratio = RATIO_1_1,
                        .accepted_transforms = c.TransformSet.only_none,
                        .available_context = SIGTAB_FULL_CTX,
                        .operand_constraints = SIGTAB_CONSTRAINTS,
                        .supports_load_before_prologue = false,
                    },
                },
            ),
        },
    };
}

pub const graph_nax_bf16_sigtab_sigmoid_gate_mul_bf16: tree.Graph = makeSigtabElemGraph(
    "nax_bf16_sigtab_sigmoid_gate_mul_bf16",
    &node_sigtab_sigmoid_gate_mul_loader,
);

pub const graph_nax_bf16_sigtab_strided_sigmoid_gate_mul_bf16: tree.Graph = makeSigtabElemGraph(
    "nax_bf16_sigtab_strided_sigmoid_gate_mul_bf16",
    &node_sigtab_strided_sigmoid_gate_mul_loader,
);

pub const graph_nax_bf16_sigtab_swiglu_bf16: tree.Graph = makeSigtabElemGraph(
    "nax_bf16_sigtab_swiglu_bf16",
    &node_sigtab_swiglu_loader,
);

pub const graph_nax_bf16_sigtab_swiglu_joined_bf16: tree.Graph = makeSigtabElemGraph(
    "nax_bf16_sigtab_swiglu_joined_bf16",
    &node_sigtab_swiglu_joined_loader,
);

const LAYOUT_DENSE_NT: Bf16TileLayout = .{ .transpose_b = true, .align_m = false, .align_n = false, .align_k = false, .wm = 2, .wn = 2 };
const LAYOUT_NARROW_NT: Bf16TileLayout = .{ .transpose_b = true, .align_m = false, .align_n = false, .align_k = false, .wm = 1, .wn = 2 };
const LAYOUT_MOE_NT: Bf16TileLayout = .{ .transpose_b = true, .align_m = false, .align_n = false, .align_k = false, .wm = 2, .wn = 2 };

pub const NaxBf16GemmParams = params.HostParamsType(graph_nax_bf16_gemm_nt_bf16.single);
pub const NaxBf16MoeParams = params.HostParamsType(graph_nax_bf16_moe_nt_bf16.single);
pub const Q4RowInvParams = params.HostParamsType(graph_nax_bf16_q4_g64_row_inv_bf16.single);
pub const SigtabGateMulParams = params.HostParamsType(graph_nax_bf16_sigtab_sigmoid_gate_mul_bf16.single);
pub const SigtabStridedGateMulParams = params.HostParamsType(graph_nax_bf16_sigtab_strided_sigmoid_gate_mul_bf16.single);
pub const SigtabSwigluParams = params.HostParamsType(graph_nax_bf16_sigtab_swiglu_bf16.single);
pub const SigtabSwigluJoinedParams = params.HostParamsType(graph_nax_bf16_sigtab_swiglu_joined_bf16.single);

pub const GRAPHS = [_]GraphEntry{
    .{ .graph = graph_nax_bf16_gemm_nt_bf16, .layout = LAYOUT_DENSE_NT },
    .{ .graph = graph_nax_bf16_gemm_q4_g64_bf16, .layout = LAYOUT_DENSE_NT },
    .{ .graph = graph_nax_bf16_narrow_nt_bf16, .layout = LAYOUT_NARROW_NT },
    .{ .graph = graph_nax_bf16_moe_nt_bf16, .layout = LAYOUT_MOE_NT },
    .{ .graph = graph_nax_bf16_moe_nt_scatter_det_i32, .layout = LAYOUT_MOE_NT },
    .{ .graph = graph_nax_bf16_moe_q4_g64_bf16, .layout = LAYOUT_MOE_NT },
    .{ .graph = graph_nax_bf16_moe_q4_g64_scatter_det_i32, .layout = LAYOUT_MOE_NT },
    .{ .graph = graph_nax_bf16_q4_g64_row_inv_bf16, .layout = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_bf16_q4_g64_row_inv_f16, .layout = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_bf16_q4_g64_row_inv_f32, .layout = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_bf16_sigtab_sigmoid_gate_mul_bf16, .layout = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_bf16_sigtab_strided_sigmoid_gate_mul_bf16, .layout = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_bf16_sigtab_swiglu_bf16, .layout = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_bf16_sigtab_swiglu_joined_bf16, .layout = null, .math_mode = "mlx_safe" },
};

comptime {
    @setEvalBranchQuota(200_000);
    if (GRAPHS.len != 14) {
        @compileError("oq4e_graphs.GRAPHS count drifted from header comment (expected 14)");
    }
    for (GRAPHS) |entry| {
        _ = tree.assertValidGraph(entry.graph, .fast_lossless, .metal);
    }
}
