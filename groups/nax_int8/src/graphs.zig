// SPDX-License-Identifier: Apache-2.0
//! Composable Fast 8-bit NAX kernel-group DAG graphs (`turbonax-nax-int8`).
//!
//! 26 composable graphs covering:
//! - Dense INT8 NAX (`Int8B256`, `Int8RowScale`, `Hint4lG16`, `Hint4mG32`, `Hint8Packed`,
//!   `GgufQ80`, lossless FTZ-safe `Mxfp4Int8`, plus Residual/Bias epilogues)
//! - Narrow `BM=16` INT8 NAX decode (`BN=64`, `BN=32`)
//! - Wave-31B 0-ULP ping-pong `x_smem` Decode GEMV (`NaxInt8GemvCore`) across all 5 formats
//! - Composable MoE Grouped-GEMM (`NaxInt8MoeCore`) + weighted atomic f32 scatter-add across all 5 formats.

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
    return .{
        .id = id,
        .contract = contract,
        .operand_constraints = operand_constraints,
        .tile_config = tile_config,
        .weight_value_type = weight_value_type,
        .cpu_ref = cpu_ref,
        .impls = impls,
        .slots = slots,
        .slot_contracts = slot_contracts,
    };
}

pub const GemvTileSpec = struct {
    bm: u16,
    bn: u16,
    fg: u16,
    nsg: u16,
};

pub const GraphEntry = struct {
    graph: tree.Graph,
    gemv_tile: ?GemvTileSpec,
    math_mode: []const u8 = "fast",
};

const ALL_DTYPES = [_]c.DType{ .float32, .bfloat16, .float16, .int8, .uint8, .int32, .uint32, .uint64 };
const ALL_QUANTS = [_]c.QuantFormat{
    .bf16,
    .fp16,
    .hint8_h256,
    .hint4l_g16_h256,
    .hint4m_g32_h256,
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

const MOE_OPERAND_CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = ALL_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS_WITH_INDEXED,
    .max_buffers = 14,
};

const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };
const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_I8: c.ValueType = .{ .dtype = .int8 };
const VT_I32_MOE: c.ValueType = .{ .dtype = .int32 };
const VT_U32: c.ValueType = .{ .dtype = .uint32 };
const VT_U64: c.ValueType = .{ .dtype = .uint64 };
const VT_HINT8: c.ValueType = .{ .quant = .hint8_h256 };
const VT_HINT4L: c.ValueType = .{ .quant = .hint4l_g16_h256 };
const VT_HINT4M: c.ValueType = .{ .quant = .hint4m_g32_h256 };
const VT_Q8_0: c.ValueType = .{ .quant = .gguf_q8_0 };
const VT_MXFP4: c.ValueType = .{ .quant = .mxfp4 };

const METAL_ONLY_BACKEND: c.BackendImpls = .{
    .metal = .{ .entry_symbol = "qs_fusion_metal", .source_file = "fusion_metal.qk.hpp" },
    .cuda = null,
    .hip = null,
    .rdna4_hsa = null,
};

const TILE_NAX_I8 = [_]c.TileShape{
    .{ .m = 64, .n = 128, .k = 256 },
    .{ .m = 128, .n = 64, .k = 256 },
    .{ .m = 64, .n = 64, .k = 256 },
    .{ .m = 64, .n = 64, .k = 32 },
    .{ .m = 32, .n = 64, .k = 256 },
    .{ .m = 32, .n = 64, .k = 32 },
    .{ .m = 16, .n = 64, .k = 256 },
    .{ .m = 16, .n = 32, .k = 256 },
    .{ .m = 4, .n = 8, .k = 256 },
    .{ .m = 1, .n = 8, .k = 256 },
    .{ .m = 1, .n = 64, .k = 32 },
};

fn refCore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_int8_core");
}
fn refAct(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_int8_act");
}
fn refWeight(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_int8_weight");
}
fn refKFold(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_int8_kfold");
}
fn refStore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_int8_store");
}

// ── Activation Loaders ───────────────────────────────────────────────────────

pub const node_int8_dense_act_loader: tree.KernelNode = tree.KernelNode.init(
    "int8_dense_act_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = false, .k_idx = true, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 32,
        .cpp_symbol = "Int8DenseActLoader",
        .cpp_header = "nax_int8/nax_int8_k_fold_hooks.qkh.hpp",
    },
    refAct,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_bf16_gemv_act_loader: tree.KernelNode = tree.KernelNode.init(
    "bf16_gemv_act_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = false, .k_idx = true, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "Bf16DenseActLoader",
        .cpp_header = "nax_int8/nax_int8_k_fold_hooks.qkh.hpp",
    },
    refAct,
    METAL_ONLY_BACKEND,
    null,
    null,
);

// ── Swappable Weight Loaders ─────────────────────────────────────────────────

pub const node_int8_tile_weight_loader: tree.KernelNode = tree.KernelNode.init(
    "int8_tile_weight_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "w_q", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{ .row_idx = false, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 256,
        .cpp_symbol = "Int8TileWeightLoader",
        .cpp_header = "nax_int8/nax_int8_k_fold_hooks.qkh.hpp",
    },
    refWeight,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_hint4l_g16_tgp_weight_loader: tree.KernelNode = tree.KernelNode.init(
    "hint4l_g16_tgp_weight_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_HINT4L, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "w_packed", .spec = .{ .buffer_ro = .{ .value_type = VT_HINT4L, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "mscales", .spec = .{ .buffer_ro = .{ .value_type = VT_U64, .addr_space = .device_global, .index_domain = .block } }, .required = true },
        },
        .needs_context = .{ .row_idx = false, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 256,
        .cpp_symbol = "Hint4lG16TgpWeightLoader",
        .cpp_header = "nax_int8/nax_int8_hint_loaders.qkh.hpp",
    },
    refWeight,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_hint4m_g32_tgp_weight_loader: tree.KernelNode = tree.KernelNode.init(
    "hint4m_g32_tgp_weight_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_HINT4M, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "w_packed", .spec = .{ .buffer_ro = .{ .value_type = VT_HINT4M, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "mscales", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .block } }, .required = true },
        },
        .needs_context = .{ .row_idx = false, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 256,
        .cpp_symbol = "Hint4mG32TgpWeightLoader",
        .cpp_header = "nax_int8/nax_int8_hint_loaders.qkh.hpp",
    },
    refWeight,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_hint8_packed_tgp_weight_loader: tree.KernelNode = tree.KernelNode.init(
    "hint8_packed_tgp_weight_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_HINT8, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "w_packed", .spec = .{ .buffer_ro = .{ .value_type = VT_HINT8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{ .row_idx = false, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 256,
        .cpp_symbol = "Hint8PackedTgpWeightLoader",
        .cpp_header = "nax_int8/nax_int8_hint_loaders.qkh.hpp",
    },
    refWeight,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_gguf_q8_0_int8_tgp_weight_loader: tree.KernelNode = tree.KernelNode.init(
    "gguf_q8_0_int8_tgp_weight_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_Q8_0, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "w_packed", .spec = .{ .buffer_ro = .{ .value_type = VT_Q8_0, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{ .row_idx = false, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 32,
        .cpp_symbol = "GgufQ80Int8TgpWeightLoader",
        .cpp_header = "nax_int8/nax_int8_q80_loader.qkh.hpp",
    },
    refWeight,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_mxfp4_int8_tgp_weight_loader: tree.KernelNode = tree.KernelNode.init(
    "mxfp4_int8_tgp_weight_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_MXFP4, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "w_packed", .spec = .{ .buffer_ro = .{ .value_type = VT_MXFP4, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{ .row_idx = false, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 32,
        .cpp_symbol = "Mxfp4Int8TgpWeightLoader",
        .cpp_header = "nax_int8/nax_int8_mxfp4_loader.qkh.hpp",
    },
    refWeight,
    METAL_ONLY_BACKEND,
    null,
    null,
);

// ── K-Block Scale Folds ──────────────────────────────────────────────────────

pub const node_b256f_scale_fold: tree.KernelNode = tree.KernelNode.init(
    "b256f_scale_fold",
    .{
        .role = .k_fold,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .block_1d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_s", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "w_s", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = true, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 256,
        .cpp_symbol = "B256fScaleFold",
        .cpp_header = "nax_int8/nax_int8_k_fold_hooks.qkh.hpp",
    },
    refKFold,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_br_scale_fold: tree.KernelNode = tree.KernelNode.init(
    "br_scale_fold",
    .{
        .role = .k_fold,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .block_1d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_s", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = false, .k_idx = false, .batch_idx = false, .group_idx = true, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 256,
        .cpp_symbol = "RowScaleFold",
        .cpp_header = "nax_int8/nax_int8_k_fold_hooks.qkh.hpp",
    },
    refKFold,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_w8a16_b256f_scale_fold: tree.KernelNode = tree.KernelNode.init(
    "w8a16_b256f_scale_fold",
    .{
        .role = .k_fold,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .block_1d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "w_s", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
        },
        .needs_context = .{ .row_idx = false, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = true, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "W8a16B256fScaleFold",
        .cpp_header = "nax_int8/nax_int8_k_fold_hooks.qkh.hpp",
    },
    refKFold,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_hint8_inline_scale_fold: tree.KernelNode = tree.KernelNode.init(
    "hint8_inline_scale_fold",
    .{
        .role = .k_fold,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .block_1d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_s", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = false, .k_idx = false, .batch_idx = false, .group_idx = true, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 256,
        .cpp_symbol = "Hint8InlineScaleFold",
        .cpp_header = "nax_int8/nax_int8_hint_loaders.qkh.hpp",
    },
    refKFold,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_hint8_gemv_scale_fold: tree.KernelNode = tree.KernelNode.init(
    "hint8_gemv_scale_fold",
    .{
        .role = .k_fold,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .block_1d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{},
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "Hint8GemvScaleFold",
        .cpp_header = "nax_int8/nax_int8_hint_loaders.qkh.hpp",
    },
    refKFold,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_gguf_q8_0_inline_scale_fold: tree.KernelNode = tree.KernelNode.init(
    "gguf_q8_0_inline_scale_fold",
    .{
        .role = .k_fold,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .block_1d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_scale", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = false, .k_idx = false, .batch_idx = false, .group_idx = true, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 32,
        .cpp_symbol = "GgufQ80InlineScaleFold",
        .cpp_header = "nax_int8/nax_int8_k_fold_hooks.qkh.hpp",
    },
    refKFold,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_mxfp4_int8_inline_scale_fold: tree.KernelNode = tree.KernelNode.init(
    "mxfp4_int8_inline_scale_fold",
    .{
        .role = .k_fold,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .block_1d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_scale", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = false, .k_idx = false, .batch_idx = false, .group_idx = true, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 32,
        .cpp_symbol = "Mxfp4Int8InlineScaleFold",
        .cpp_header = "nax_int8/nax_int8_mxfp4_loader.qkh.hpp",
    },
    refKFold,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_mxfp4_gemv_scale_fold: tree.KernelNode = tree.KernelNode.init(
    "mxfp4_gemv_scale_fold",
    .{
        .role = .k_fold,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .block_1d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{},
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "Mxfp4GemvScaleFold",
        .cpp_header = "nax_int8/nax_int8_mxfp4_loader.qkh.hpp",
    },
    refKFold,
    METAL_ONLY_BACKEND,
    null,
    null,
);

// ── Epilogue Stores ──────────────────────────────────────────────────────────

pub const node_nax_store_bf16: tree.KernelNode = tree.KernelNode.init(
    "nax_store_bf16",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "y_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 32,
        .cpp_symbol = "NaxStoreBf16",
        .cpp_header = "nax_int8/nax_int8_epilogues.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_nax_row_scale_store_bf16: tree.KernelNode = tree.KernelNode.init(
    "nax_row_scale_store_bf16",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "w_s", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .col } }, .required = true },
            .{ .name = "y_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 32,
        .cpp_symbol = "NaxRowScaleStoreBf16",
        .cpp_header = "nax_int8/nax_int8_epilogues.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_nax_residual_add_store_bf16: tree.KernelNode = tree.KernelNode.init(
    "nax_residual_add_store_bf16",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "residual", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "y_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 32,
        .cpp_symbol = "NaxResidualAddStoreBf16",
        .cpp_header = "nax_int8/nax_int8_epilogues.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_nax_bias_add_store_bf16: tree.KernelNode = tree.KernelNode.init(
    "nax_bias_add_store_bf16",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "bias", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .col } }, .required = true },
            .{ .name = "y_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 32,
        .cpp_symbol = "NaxBiasAddStoreBf16",
        .cpp_header = "nax_int8/nax_int8_epilogues.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_nax_int8_moe_weighted_scatter_store: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_moe_weighted_scatter_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "scatter_indices", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
            .{ .name = "route_weights", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "y_out", .spec = .{ .buffer_rw = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 32,
        .block_k = 32,
        .cpp_symbol = "NaxInt8MoeWeightedScatterStore",
        .cpp_header = "nax_int8/nax_int8_moe_core.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_nax_int8_moe_det_i32_scatter_store: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_moe_det_i32_scatter_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_I32_MOE }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "scatter_indices", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
            .{ .name = "route_weights", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "y_acc", .spec = .{ .buffer_rw = .{ .value_type = VT_I32_MOE, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "y_hi", .spec = .{ .buffer_rw = .{ .value_type = VT_I32_MOE, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 32,
        .block_k = 32,
        .cpp_symbol = "NaxInt8MoeDetI32ScatterStore",
        .cpp_header = "nax_int8/nax_int8_moe_core.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_nax_int8_moe_det_i32_ovf_flags: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_moe_det_i32_ovf_flags",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "y_ovf", .spec = .{ .buffer_rw = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
            .{ .name = "y_row_ovf", .spec = .{ .buffer_rw = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = false, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 32,
        .block_k = 32,
        .cpp_symbol = "NaxInt8MoeDetI32OvfFlags",
        .cpp_header = "nax_int8/nax_int8_moe_core.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    &node_nax_int8_moe_det_i32_scatter_store,
);

pub const node_nax_int8_moe_det5_scatter_store: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_moe_det5_scatter_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_I32_MOE }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "scatter_indices", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
            .{ .name = "route_weights", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "y_acc", .spec = .{ .buffer_rw = .{ .value_type = VT_I32_MOE, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "ovf_val", .spec = .{ .buffer_rw = .{ .value_type = VT_I32_MOE, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 32,
        .block_k = 32,
        .cpp_symbol = "NaxInt8MoeDet5ScatterStore",
        .cpp_header = "nax_int8/nax_int8_moe_core.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_nax_int8_moe_det5_ovf_log: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_moe_det5_ovf_log",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "ovf_idx", .spec = .{ .buffer_rw = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
            .{ .name = "ovf_cnt", .spec = .{ .buffer_rw = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = false, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 32,
        .block_k = 32,
        .cpp_symbol = "NaxInt8MoeDet5OvfLog",
        .cpp_header = "nax_int8/nax_int8_moe_core.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    &node_nax_int8_moe_det5_scatter_store,
);

// ── Slot & Core Contracts ────────────────────────────────────────────────────

const ACT_PREPASS_SLOT: c.SlotContract = .{
    .accepted_granularity = .row_segment,
    .accepted_tiles = &TILE_NAX_I8,
    .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
    .accepted_width_ratio = RATIO_1_1,
    .accepted_transforms = c.TransformSet.only_none,
    .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = true, .warp_idx = true, .row_len = true, .head_idx = false },
    .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 4 },
    .supports_load_before_prologue = false,
};

const WEIGHT_TYPE_PAIRS = [_]c.TypePair{
    .{ .in = VT_I8, .out = VT_I8 },
    .{ .in = VT_HINT8, .out = VT_I8 },
    .{ .in = VT_HINT4L, .out = VT_I8 },
    .{ .in = VT_HINT4M, .out = VT_I8 },
    .{ .in = VT_Q8_0, .out = VT_I8 },
    .{ .in = VT_MXFP4, .out = VT_I8 },
};

pub const NAX_INT8_SLOT_CONTRACTS: tree.GemvSlotContracts = .{
    .act_prepass = ACT_PREPASS_SLOT,
    .act = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILE_NAX_I8,
        .accepted_type_pairs = &.{ .{ .in = VT_I8, .out = VT_I8 }, .{ .in = VT_BF16, .out = VT_I8 } },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = true, .batch_idx = true, .group_idx = true, .lane_idx = true, .warp_idx = true, .row_len = true, .head_idx = false },
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 4 },
        .supports_load_before_prologue = false,
    },
    .weight = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILE_NAX_I8,
        .accepted_type_pairs = &WEIGHT_TYPE_PAIRS,
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = .{ .row_idx = false, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = true, .lane_idx = true, .warp_idx = true, .row_len = false, .head_idx = false },
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 4 },
        .supports_load_before_prologue = false,
    },
    .k_fold = .{
        .accepted_granularity = .block_1d,
        .accepted_tiles = &TILE_NAX_I8,
        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = true, .lane_idx = true, .warp_idx = true, .row_len = false, .head_idx = false },
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 4 },
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILE_NAX_I8,
        .accepted_type_pairs = &.{
            .{ .in = VT_F32, .out = VT_BF16 },
            .{ .in = VT_F32, .out = VT_F32 },
            .{ .in = VT_F32, .out = VT_U32 },
            .{ .in = VT_U32, .out = VT_I32_MOE },
            .{ .in = VT_F32, .out = VT_I32_MOE },
        },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = true, .group_idx = false, .lane_idx = true, .warp_idx = true, .row_len = true, .head_idx = false },
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS_WITH_INDEXED, .max_buffers = 8 },
        .supports_load_before_prologue = false,
    },
};

const NAX_INT8_MATMUL_CORE_CONTRACT: c.NodeContract = .{
    .role = .core_matmul,
    .in_arity = 2,
    .out_arity = 1,
    .granularity = .tile_2d,
    .supported_tiles = &TILE_NAX_I8,
    .type_pairs = &.{.{ .in = VT_I8, .out = VT_F32 }},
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
    .cpp_symbol = "NaxMatmulCore",
    .cpp_header = "nax_int8/nax_int8_matmul_core.qkh.hpp",
};

const NAX_INT8_GEMV_CORE_CONTRACT: c.NodeContract = .{
    .role = .core_gemv,
    .in_arity = 2,
    .out_arity = 1,
    .granularity = .tile_2d,
    .supported_tiles = &TILE_NAX_I8,
    .type_pairs = &.{.{ .in = VT_I8, .out = VT_F32 }},
    .width_ratio = RATIO_1_1,
    .output_transform = .none,
    .operands = &.{
        .{ .name = "m_dim", .spec = .scalar_u32, .required = true },
        .{ .name = "n_dim", .spec = .scalar_u32, .required = true },
        .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
    },
    .needs_context = c.ContextMask.empty,
    .load_schedule = .default,
    .block_m = 1,
    .block_k = 32,
    .cpp_symbol = "NaxInt8GemvCore",
    .cpp_header = "nax_int8/nax_int8_gemv_core.qkh.hpp",
};

const NAX_INT8_MOE_CORE_CONTRACT: c.NodeContract = .{
    .role = .core_matmul,
    .in_arity = 2,
    .out_arity = 1,
    .granularity = .tile_2d,
    .supported_tiles = &TILE_NAX_I8,
    .type_pairs = &.{.{ .in = VT_I8, .out = VT_F32 }},
    .width_ratio = RATIO_1_1,
    .output_transform = .none,
    .operands = &.{
        .{ .name = "expert_offsets", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        .{ .name = "token_indices", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        .{ .name = "num_experts", .spec = .scalar_u32, .required = true },
        .{ .name = "num_tokens", .spec = .scalar_u32, .required = true },
        .{ .name = "total_assignments", .spec = .scalar_u32, .required = true },
        .{ .name = "n_dim", .spec = .scalar_u32, .required = true },
        .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
    },
    .needs_context = c.ContextMask.empty,
    .load_schedule = .default,
    .block_m = 32,
    .block_k = 32,
    .cpp_symbol = "NaxInt8MoeCore",
    .cpp_header = "nax_int8/nax_int8_moe_core.qkh.hpp",
};

fn makeDenseGraph(
    comptime id: []const u8,
    comptime tile: c.MatmulTileConfig,
    comptime weight: *const tree.KernelNode,
    comptime k_fold: *const tree.KernelNode,
    comptime store: *const tree.KernelNode,
) tree.Graph {
    return .{
        .single = .{
            .matmul = initMatmulCore(
                id,
                NAX_INT8_MATMUL_CORE_CONTRACT,
                ROOT_OPERAND_CONSTRAINTS,
                tile,
                null,
                refCore,
                METAL_ONLY_BACKEND,
                .{
                    .act_prepass = null,
                    .act = &node_int8_dense_act_loader,
                    .weight = weight,
                    .k_fold = k_fold,
                    .store = store,
                },
                NAX_INT8_SLOT_CONTRACTS,
            ),
        },
    };
}

fn makeGemvGraph(
    comptime id: []const u8,
    comptime bm: u16,
    comptime bn: u16,
    comptime fg: u16,
    comptime weight: *const tree.KernelNode,
    comptime k_fold: *const tree.KernelNode,
    comptime store: *const tree.KernelNode,
) tree.Graph {
    _ = bm;
    _ = bn;
    _ = fg;
    return .{
        .single = .{
            .gemv = tree.GemvCore.init(
                id,
                NAX_INT8_GEMV_CORE_CONTRACT,
                ROOT_OPERAND_CONSTRAINTS,
                refCore,
                METAL_ONLY_BACKEND,
                .{
                    .act_prepass = null,
                    .act = &node_bf16_gemv_act_loader,
                    .weight = weight,
                    .k_fold = k_fold,
                    .store = store,
                },
                NAX_INT8_SLOT_CONTRACTS,
            ),
        },
    };
}

fn makeMoeGraph(
    comptime id: []const u8,
    comptime fg: u16,
    comptime weight: *const tree.KernelNode,
    comptime k_fold: *const tree.KernelNode,
    comptime store: *const tree.KernelNode,
) tree.Graph {
    return .{
        .single = .{
            .matmul = initMatmulCore(
                id,
                NAX_INT8_MOE_CORE_CONTRACT,
                MOE_OPERAND_CONSTRAINTS,
                .{
                    .bm = 32,
                    .bn = 64,
                    .fg = fg,
                    .nsg = 4,
                    .sg_b = 4,
                    .mode2_pipe = false,
                    .paired_n = false,
                    .split_k = 1,
                    .swz = 0,
                    .comptime_n = 0,
                    .comptime_k = 0,
                },
                null,
                refCore,
                METAL_ONLY_BACKEND,
                .{
                    .act_prepass = null,
                    .act = &node_int8_dense_act_loader,
                    .weight = weight,
                    .k_fold = k_fold,
                    .store = store,
                },
                NAX_INT8_SLOT_CONTRACTS,
            ),
        },
    };
}

const TILE_DIRECT_64x64: c.MatmulTileConfig = .{ .bm = 64, .bn = 64, .fg = 256, .nsg = 4, .sg_b = 8, .mode2_pipe = false, .paired_n = false, .split_k = 1, .swz = 2, .comptime_n = 0, .comptime_k = 0 };
const TILE_TGP_64x64_FG256: c.MatmulTileConfig = .{ .bm = 64, .bn = 64, .fg = 256, .nsg = 4, .sg_b = 4, .mode2_pipe = false, .paired_n = false, .split_k = 1, .swz = 2, .comptime_n = 0, .comptime_k = 0 };
const TILE_TGP_64x64_FG32: c.MatmulTileConfig = .{ .bm = 64, .bn = 64, .fg = 32, .nsg = 4, .sg_b = 4, .mode2_pipe = false, .paired_n = false, .split_k = 1, .swz = 2, .comptime_n = 0, .comptime_k = 0 };
const TILE_NARROW_16x64: c.MatmulTileConfig = .{ .bm = 16, .bn = 64, .fg = 256, .nsg = 4, .sg_b = 4, .mode2_pipe = false, .paired_n = false, .split_k = 1, .swz = 0, .comptime_n = 0, .comptime_k = 0 };
const TILE_NARROW_16x32: c.MatmulTileConfig = .{ .bm = 16, .bn = 32, .fg = 256, .nsg = 4, .sg_b = 4, .mode2_pipe = false, .paired_n = false, .split_k = 1, .swz = 0, .comptime_n = 0, .comptime_k = 0 };

// ── Dense + Narrow Graphs (11) ───────────────────────────────────────────────

pub const graph_nax_int8_gemm_i8_b256f_bf16 = makeDenseGraph("nax_int8_gemm_i8_b256f_bf16", TILE_DIRECT_64x64, &node_int8_tile_weight_loader, &node_b256f_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_gemm_i8_br_bf16 = makeDenseGraph("nax_int8_gemm_i8_br_bf16", TILE_DIRECT_64x64, &node_int8_tile_weight_loader, &node_br_scale_fold, &node_nax_row_scale_store_bf16);
pub const graph_nax_int8_gemm_hint4l_g16_bf16 = makeDenseGraph("nax_int8_gemm_hint4l_g16_bf16", TILE_TGP_64x64_FG256, &node_hint4l_g16_tgp_weight_loader, &node_b256f_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_gemm_hint4m_g32_bf16 = makeDenseGraph("nax_int8_gemm_hint4m_g32_bf16", TILE_TGP_64x64_FG256, &node_hint4m_g32_tgp_weight_loader, &node_b256f_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_gemm_hint8_packed_bf16 = makeDenseGraph("nax_int8_gemm_hint8_packed_bf16", TILE_TGP_64x64_FG256, &node_hint8_packed_tgp_weight_loader, &node_hint8_inline_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_gemm_q8_0_bf16 = makeDenseGraph("nax_int8_gemm_q8_0_bf16", TILE_TGP_64x64_FG32, &node_gguf_q8_0_int8_tgp_weight_loader, &node_gguf_q8_0_inline_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_gemm_mxfp4_bf16 = makeDenseGraph("nax_int8_gemm_mxfp4_bf16", TILE_TGP_64x64_FG32, &node_mxfp4_int8_tgp_weight_loader, &node_mxfp4_int8_inline_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_gemm_hint4l_g16_residual_bf16 = makeDenseGraph("nax_int8_gemm_hint4l_g16_residual_bf16", TILE_TGP_64x64_FG256, &node_hint4l_g16_tgp_weight_loader, &node_b256f_scale_fold, &node_nax_residual_add_store_bf16);
pub const graph_nax_int8_gemm_b256f_bias_bf16 = makeDenseGraph("nax_int8_gemm_b256f_bias_bf16", TILE_DIRECT_64x64, &node_int8_tile_weight_loader, &node_b256f_scale_fold, &node_nax_bias_add_store_bf16);
pub const graph_nax_int8_narrow_m16_bn64_bf16 = makeDenseGraph("nax_int8_narrow_m16_bn64_bf16", TILE_NARROW_16x64, &node_int8_tile_weight_loader, &node_b256f_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_narrow_m16_bn32_bf16 = makeDenseGraph("nax_int8_narrow_m16_bn32_bf16", TILE_NARROW_16x32, &node_int8_tile_weight_loader, &node_b256f_scale_fold, &node_nax_store_bf16);

// ── Wave-31B 0-ULP Decode GEMV Graphs (7) ────────────────────────────────────

pub const graph_nax_int8_gemv_i8_b256f_m1_bf16 = makeGemvGraph("nax_int8_gemv_i8_b256f_m1_bf16", 1, 8, 256, &node_int8_tile_weight_loader, &node_w8a16_b256f_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_gemv_i8_b256f_m4_bf16 = makeGemvGraph("nax_int8_gemv_i8_b256f_m4_bf16", 4, 8, 256, &node_int8_tile_weight_loader, &node_w8a16_b256f_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_gemv_hint8_packed_m1_bf16 = makeGemvGraph("nax_int8_gemv_hint8_packed_m1_bf16", 1, 8, 256, &node_hint8_packed_tgp_weight_loader, &node_hint8_gemv_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_gemv_hint4l_g16_m1_bf16 = makeGemvGraph("nax_int8_gemv_hint4l_g16_m1_bf16", 1, 8, 256, &node_hint4l_g16_tgp_weight_loader, &node_w8a16_b256f_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_gemv_hint4l_g16_m1_residual_bf16 = makeGemvGraph("nax_int8_gemv_hint4l_g16_m1_residual_bf16", 1, 8, 256, &node_hint4l_g16_tgp_weight_loader, &node_w8a16_b256f_scale_fold, &node_nax_residual_add_store_bf16);
pub const graph_nax_int8_gemv_hint4m_g32_m1_bf16 = makeGemvGraph("nax_int8_gemv_hint4m_g32_m1_bf16", 1, 8, 256, &node_hint4m_g32_tgp_weight_loader, &node_w8a16_b256f_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_gemv_mxfp4_m1_bf16 = makeGemvGraph("nax_int8_gemv_mxfp4_m1_bf16", 1, 64, 32, &node_mxfp4_int8_tgp_weight_loader, &node_mxfp4_gemv_scale_fold, &node_nax_store_bf16);

// ── Composable MoE Grouped-GEMM Graphs (8) ───────────────────────────────────

pub const graph_nax_int8_moe_i8_b256f_bf16 = makeMoeGraph("nax_int8_moe_i8_b256f_bf16", 256, &node_int8_tile_weight_loader, &node_b256f_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_moe_i8_b256f_scatter_f32 = makeMoeGraph("nax_int8_moe_i8_b256f_scatter_f32", 256, &node_int8_tile_weight_loader, &node_b256f_scale_fold, &node_nax_int8_moe_weighted_scatter_store);
pub const graph_nax_int8_moe_hint4l_g16_bf16 = makeMoeGraph("nax_int8_moe_hint4l_g16_bf16", 256, &node_hint4l_g16_tgp_weight_loader, &node_b256f_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_moe_hint4l_g16_scatter_f32 = makeMoeGraph("nax_int8_moe_hint4l_g16_scatter_f32", 256, &node_hint4l_g16_tgp_weight_loader, &node_b256f_scale_fold, &node_nax_int8_moe_weighted_scatter_store);
pub const graph_nax_int8_moe_hint4m_g32_bf16 = makeMoeGraph("nax_int8_moe_hint4m_g32_bf16", 256, &node_hint4m_g32_tgp_weight_loader, &node_b256f_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_moe_hint8_packed_bf16 = makeMoeGraph("nax_int8_moe_hint8_packed_bf16", 256, &node_hint8_packed_tgp_weight_loader, &node_hint8_inline_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_moe_mxfp4_bf16 = makeMoeGraph("nax_int8_moe_mxfp4_bf16", 32, &node_mxfp4_int8_tgp_weight_loader, &node_mxfp4_int8_inline_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_moe_mxfp4_scatter_f32 = makeMoeGraph("nax_int8_moe_mxfp4_scatter_f32", 32, &node_mxfp4_int8_tgp_weight_loader, &node_mxfp4_int8_inline_scale_fold, &node_nax_int8_moe_weighted_scatter_store);
pub const graph_nax_int8_moe_i8_b256f_scatter_det_i32 = makeMoeGraph("nax_int8_moe_i8_b256f_scatter_det_i32", 256, &node_int8_tile_weight_loader, &node_b256f_scale_fold, &node_nax_int8_moe_det_i32_ovf_flags);
pub const graph_nax_int8_moe_hint4l_g16_scatter_det_i32 = makeMoeGraph("nax_int8_moe_hint4l_g16_scatter_det_i32", 256, &node_hint4l_g16_tgp_weight_loader, &node_b256f_scale_fold, &node_nax_int8_moe_det_i32_ovf_flags);
pub const graph_nax_int8_moe_hint4m_g32_scatter_det_i32 = makeMoeGraph("nax_int8_moe_hint4m_g32_scatter_det_i32", 256, &node_hint4m_g32_tgp_weight_loader, &node_b256f_scale_fold, &node_nax_int8_moe_det_i32_ovf_flags);
pub const graph_nax_int8_moe_i8_b256f_scatter_det5 = makeMoeGraph("nax_int8_moe_i8_b256f_scatter_det5", 256, &node_int8_tile_weight_loader, &node_b256f_scale_fold, &node_nax_int8_moe_det5_ovf_log);
pub const graph_nax_int8_moe_hint4l_g16_scatter_det5 = makeMoeGraph("nax_int8_moe_hint4l_g16_scatter_det5", 256, &node_hint4l_g16_tgp_weight_loader, &node_b256f_scale_fold, &node_nax_int8_moe_det5_ovf_log);
pub const graph_nax_int8_moe_hint4m_g32_scatter_det5 = makeMoeGraph("nax_int8_moe_hint4m_g32_scatter_det5", 256, &node_hint4m_g32_tgp_weight_loader, &node_b256f_scale_fold, &node_nax_int8_moe_det5_ovf_log);

// ── HINT4L G16-M8 -> INT8 Unpack with SPLIT2 Row-Slice Support (1) ───────────

const VT_U8: c.ValueType = .{ .dtype = .uint8 };
const UNPACK_COL_CTX: c.ContextMask = .{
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
const UNPACK_FULL_CTX: c.ContextMask = .{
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

const node_hint4l_g16_m8_pack_loader: tree.KernelNode = tree.KernelNode.init(
    "hint4l_g16_m8_pack_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_U8, .out = VT_U8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "w_pack", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "m_scales", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = UNPACK_COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "Hint4lG16M8PackLoader",
        .cpp_header = "nax_int8/nax_int8_hint4l_unpack_core.qkh.hpp",
    },
    refWeight,
    METAL_ONLY_BACKEND,
    null,
    null,
);

const node_hint4l_unpack_i8_store: tree.KernelNode = tree.KernelNode.init(
    "hint4l_unpack_i8_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "q_out", .spec = .{ .buffer_wo = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = UNPACK_COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "Hint4lUnpackI8Store",
        .cpp_header = "nax_int8/nax_int8_hint4l_unpack_core.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_nax_int8_hint4l_g16_m8_unpack_i8: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "nax_int8_hint4l_g16_m8_unpack_i8",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .tile_2d,
                .supported_tiles = &TILE_NAX_I8,
                .type_pairs = &.{.{ .in = VT_U8, .out = VT_I8 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "total_rows", .spec = .scalar_u32, .required = true },
                    .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
                    .{ .name = "row_off", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 16,
                .cpp_symbol = "Hint4lUnpackV43Core",
                .cpp_header = "nax_int8/nax_int8_hint4l_unpack_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            4096,
            refCore,
            METAL_ONLY_BACKEND,
            .{ .in = &node_hint4l_g16_m8_pack_loader, .store = &node_hint4l_unpack_i8_store },
            .{
                .in = .{
                    .accepted_granularity = .tile_2d,
                    .accepted_tiles = &TILE_NAX_I8,
                    .accepted_type_pairs = &.{.{ .in = VT_U8, .out = VT_U8 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = UNPACK_FULL_CTX,
                    .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .tile_2d,
                    .accepted_tiles = &TILE_NAX_I8,
                    .accepted_type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = UNPACK_FULL_CTX,
                    .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

const VT_I32: c.ValueType = .{ .dtype = .int32 };
const VT_F16: c.ValueType = .{ .dtype = .float16 };

// ── LM-Head Block Argmax & Shard Reduction (`HINT8_STEP == 6, 10, 7`) ────────

fn makeLmHeadHint8LoaderNode(comptime id: []const u8, comptime x_vt: c.ValueType, comptime cpp_sym: []const u8) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .tile_2d,
            .supported_tiles = &TILE_NAX_I8,
            .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                .{ .name = "x_rot", .spec = .{ .buffer_ro = .{ .value_type = x_vt, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                .{ .name = "wq", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                .{ .name = "ws", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .block } }, .required = true },
            },
            .needs_context = UNPACK_COL_CTX,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 16,
            .cpp_symbol = cpp_sym,
            .cpp_header = "nax_int8/nax_int8_lm_head_argmax_core.qkh.hpp",
        },
        refAct,
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

fn makeLmHeadQ4LoaderNode(comptime id: []const u8, comptime x_vt: c.ValueType, comptime cpp_sym: []const u8) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .tile_2d,
            .supported_tiles = &TILE_NAX_I8,
            .type_pairs = &.{.{ .in = VT_U8, .out = VT_U8 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                .{ .name = "x_rot", .spec = .{ .buffer_ro = .{ .value_type = x_vt, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                .{ .name = "wq_q4", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                .{ .name = "ws_q4", .spec = .{ .buffer_ro = .{ .value_type = VT_F16, .addr_space = .device_global, .index_domain = .block } }, .required = true },
            },
            .needs_context = UNPACK_COL_CTX,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 16,
            .cpp_symbol = cpp_sym,
            .cpp_header = "nax_int8/nax_int8_lm_head_argmax_core.qkh.hpp",
        },
        refAct,
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

pub const node_lm_head_hint8_b256_loader = makeLmHeadHint8LoaderNode("lm_head_hint8_b256_loader", VT_BF16, "LmHeadHint8B256Loader");
pub const node_lm_head_hint8_b256_bm4_loader = makeLmHeadHint8LoaderNode("lm_head_hint8_b256_bm4_loader", VT_BF16, "LmHeadHint8B256Bm4Loader");
pub const node_lm_head_hint8_b256_bm8_loader = makeLmHeadHint8LoaderNode("lm_head_hint8_b256_bm8_loader", VT_BF16, "LmHeadHint8B256Bm8Loader");
pub const node_lm_head_hint8_b256_bm16_loader = makeLmHeadHint8LoaderNode("lm_head_hint8_b256_bm16_loader", VT_BF16, "LmHeadHint8B256Bm16Loader");
pub const node_lm_head_hint8_b256_gen_loader = makeLmHeadHint8LoaderNode("lm_head_hint8_b256_gen_loader", VT_BF16, "LmHeadHint8B256GenLoader");
pub const node_lm_head_hint8_b256_f16_loader = makeLmHeadHint8LoaderNode("lm_head_hint8_b256_f16_loader", VT_F16, "LmHeadHint8B256F16Loader");
pub const node_lm_head_hint8_b256_f16_bm4_loader = makeLmHeadHint8LoaderNode("lm_head_hint8_b256_f16_bm4_loader", VT_F16, "LmHeadHint8B256F16Bm4Loader");
pub const node_lm_head_hint8_b256_f16_bm8_loader = makeLmHeadHint8LoaderNode("lm_head_hint8_b256_f16_bm8_loader", VT_F16, "LmHeadHint8B256F16Bm8Loader");
pub const node_lm_head_hint8_b256_f16_bm16_loader = makeLmHeadHint8LoaderNode("lm_head_hint8_b256_f16_bm16_loader", VT_F16, "LmHeadHint8B256F16Bm16Loader");
pub const node_lm_head_hint8_b256_f16_gen_loader = makeLmHeadHint8LoaderNode("lm_head_hint8_b256_f16_gen_loader", VT_F16, "LmHeadHint8B256F16GenLoader");

pub const node_lm_head_q4_g64_loader = makeLmHeadQ4LoaderNode("lm_head_q4_g64_loader", VT_BF16, "LmHeadQ4G64Loader");
pub const node_lm_head_q4_g64_bm4_loader = makeLmHeadQ4LoaderNode("lm_head_q4_g64_bm4_loader", VT_BF16, "LmHeadQ4G64Bm4Loader");
pub const node_lm_head_q4_g64_bm8_loader = makeLmHeadQ4LoaderNode("lm_head_q4_g64_bm8_loader", VT_BF16, "LmHeadQ4G64Bm8Loader");
pub const node_lm_head_q4_g64_bm16_loader = makeLmHeadQ4LoaderNode("lm_head_q4_g64_bm16_loader", VT_BF16, "LmHeadQ4G64Bm16Loader");
pub const node_lm_head_q4_g64_gen_loader = makeLmHeadQ4LoaderNode("lm_head_q4_g64_gen_loader", VT_BF16, "LmHeadQ4G64GenLoader");
pub const node_lm_head_q4_g64_f16_loader = makeLmHeadQ4LoaderNode("lm_head_q4_g64_f16_loader", VT_F16, "LmHeadQ4G64F16Loader");
pub const node_lm_head_q4_g64_f16_bm4_loader = makeLmHeadQ4LoaderNode("lm_head_q4_g64_f16_bm4_loader", VT_F16, "LmHeadQ4G64F16Bm4Loader");
pub const node_lm_head_q4_g64_f16_bm8_loader = makeLmHeadQ4LoaderNode("lm_head_q4_g64_f16_bm8_loader", VT_F16, "LmHeadQ4G64F16Bm8Loader");
pub const node_lm_head_q4_g64_f16_bm16_loader = makeLmHeadQ4LoaderNode("lm_head_q4_g64_f16_bm16_loader", VT_F16, "LmHeadQ4G64F16Bm16Loader");
pub const node_lm_head_q4_g64_f16_gen_loader = makeLmHeadQ4LoaderNode("lm_head_q4_g64_f16_gen_loader", VT_F16, "LmHeadQ4G64F16GenLoader");

pub const node_lm_head_block_argmax_idx_store: tree.KernelNode = tree.KernelNode.init(
    "lm_head_block_argmax_idx_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_I32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "out_i", .spec = .{ .buffer_wo = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = UNPACK_COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "LmHeadBlockArgmaxIdxStore",
        .cpp_header = "nax_int8/nax_int8_lm_head_argmax_core.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_lm_head_block_argmax_plain_store: tree.KernelNode = tree.KernelNode.init(
    "lm_head_block_argmax_plain_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "mask", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "out_v", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = UNPACK_COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "LmHeadBlockArgmaxPlainStore",
        .cpp_header = "nax_int8/nax_int8_lm_head_argmax_core.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    &node_lm_head_block_argmax_idx_store,
);

pub const node_lm_head_block_argmax_store: tree.KernelNode = tree.KernelNode.init(
    "lm_head_block_argmax_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "mask", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "out_v", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = UNPACK_COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "LmHeadBlockArgmaxStore",
        .cpp_header = "nax_int8/nax_int8_lm_head_argmax_core.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    &node_lm_head_block_argmax_idx_store,
);

fn makeLmHeadHint8Graph(comptime id: []const u8, comptime loader: *const tree.KernelNode, comptime store: *const tree.KernelNode) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .tile_2d,
                    .supported_tiles = &TILE_NAX_I8,
                    .type_pairs = &.{.{ .in = VT_I8, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                        .{ .name = "vocab", .spec = .scalar_u32, .required = true },
                        .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
                        .{ .name = "n_tot", .spec = .scalar_u32, .required = true },
                        .{ .name = "num_tgs", .spec = .scalar_u32, .required = true },
                        .{ .name = "has_mask", .spec = .scalar_u32, .required = true },
                        .{ .name = "softcap_bits", .spec = .scalar_u32, .required = true },
                        .{ .name = "inv_softcap_bits", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 16,
                    .cpp_symbol = "LmHeadBlockArgmaxCore",
                    .cpp_header = "nax_int8/nax_int8_lm_head_argmax_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                1024,
                refCore,
                METAL_ONLY_BACKEND,
                .{ .in = loader, .store = store },
                .{
                    .in = .{
                        .accepted_granularity = .tile_2d,
                        .accepted_tiles = &TILE_NAX_I8,
                        .accepted_type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
                        .accepted_width_ratio = RATIO_1_1,
                        .accepted_transforms = c.TransformSet.only_none,
                        .available_context = UNPACK_FULL_CTX,
                        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
                        .supports_load_before_prologue = false,
                    },
                    .store = .{
                        .accepted_granularity = .tile_2d,
                        .accepted_tiles = &TILE_NAX_I8,
                        .accepted_type_pairs = &.{ .{ .in = VT_F32, .out = VT_F32 }, .{ .in = VT_F32, .out = VT_I32 } },
                        .accepted_width_ratio = RATIO_1_1,
                        .accepted_transforms = c.TransformSet.only_none,
                        .available_context = UNPACK_FULL_CTX,
                        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
                        .supports_load_before_prologue = false,
                    },
                },
            ),
        },
    };
}

fn makeLmHeadQ4G64Graph(comptime id: []const u8, comptime loader: *const tree.KernelNode, comptime store: *const tree.KernelNode) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .tile_2d,
                    .supported_tiles = &TILE_NAX_I8,
                    .type_pairs = &.{.{ .in = VT_U8, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                        .{ .name = "vocab", .spec = .scalar_u32, .required = true },
                        .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
                        .{ .name = "num_tgs", .spec = .scalar_u32, .required = true },
                        .{ .name = "has_mask", .spec = .scalar_u32, .required = true },
                        .{ .name = "softcap_bits", .spec = .scalar_u32, .required = true },
                        .{ .name = "inv_softcap_bits", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 16,
                    .cpp_symbol = "LmHeadBlockArgmaxCore",
                    .cpp_header = "nax_int8/nax_int8_lm_head_argmax_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                1024,
                refCore,
                METAL_ONLY_BACKEND,
                .{ .in = loader, .store = store },
                .{
                    .in = .{
                        .accepted_granularity = .tile_2d,
                        .accepted_tiles = &TILE_NAX_I8,
                        .accepted_type_pairs = &.{.{ .in = VT_U8, .out = VT_U8 }},
                        .accepted_width_ratio = RATIO_1_1,
                        .accepted_transforms = c.TransformSet.only_none,
                        .available_context = UNPACK_FULL_CTX,
                        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
                        .supports_load_before_prologue = false,
                    },
                    .store = .{
                        .accepted_granularity = .tile_2d,
                        .accepted_tiles = &TILE_NAX_I8,
                        .accepted_type_pairs = &.{ .{ .in = VT_F32, .out = VT_F32 }, .{ .in = VT_F32, .out = VT_I32 } },
                        .accepted_width_ratio = RATIO_1_1,
                        .accepted_transforms = c.TransformSet.only_none,
                        .available_context = UNPACK_FULL_CTX,
                        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
                        .supports_load_before_prologue = false,
                    },
                },
            ),
        },
    };
}

pub const graph_nax_int8_lm_head_hint8_block_argmax: tree.Graph = makeLmHeadHint8Graph("nax_int8_lm_head_hint8_block_argmax", &node_lm_head_hint8_b256_loader, &node_lm_head_block_argmax_plain_store);
pub const graph_nax_int8_lm_head_hint8_block_argmax_bm4: tree.Graph = makeLmHeadHint8Graph("nax_int8_lm_head_hint8_block_argmax_bm4", &node_lm_head_hint8_b256_bm4_loader, &node_lm_head_block_argmax_plain_store);
pub const graph_nax_int8_lm_head_hint8_block_argmax_bm8: tree.Graph = makeLmHeadHint8Graph("nax_int8_lm_head_hint8_block_argmax_bm8", &node_lm_head_hint8_b256_bm8_loader, &node_lm_head_block_argmax_plain_store);
pub const graph_nax_int8_lm_head_hint8_block_argmax_bm16: tree.Graph = makeLmHeadHint8Graph("nax_int8_lm_head_hint8_block_argmax_bm16", &node_lm_head_hint8_b256_bm16_loader, &node_lm_head_block_argmax_plain_store);
pub const graph_nax_int8_lm_head_hint8_block_argmax_gen: tree.Graph = makeLmHeadHint8Graph("nax_int8_lm_head_hint8_block_argmax_gen", &node_lm_head_hint8_b256_gen_loader, &node_lm_head_block_argmax_store);
pub const graph_nax_int8_lm_head_hint8_block_argmax_f16: tree.Graph = makeLmHeadHint8Graph("nax_int8_lm_head_hint8_block_argmax_f16", &node_lm_head_hint8_b256_f16_loader, &node_lm_head_block_argmax_plain_store);
pub const graph_nax_int8_lm_head_hint8_block_argmax_f16_bm4: tree.Graph = makeLmHeadHint8Graph("nax_int8_lm_head_hint8_block_argmax_f16_bm4", &node_lm_head_hint8_b256_f16_bm4_loader, &node_lm_head_block_argmax_plain_store);
pub const graph_nax_int8_lm_head_hint8_block_argmax_f16_bm8: tree.Graph = makeLmHeadHint8Graph("nax_int8_lm_head_hint8_block_argmax_f16_bm8", &node_lm_head_hint8_b256_f16_bm8_loader, &node_lm_head_block_argmax_plain_store);
pub const graph_nax_int8_lm_head_hint8_block_argmax_f16_bm16: tree.Graph = makeLmHeadHint8Graph("nax_int8_lm_head_hint8_block_argmax_f16_bm16", &node_lm_head_hint8_b256_f16_bm16_loader, &node_lm_head_block_argmax_plain_store);
pub const graph_nax_int8_lm_head_hint8_block_argmax_f16_gen: tree.Graph = makeLmHeadHint8Graph("nax_int8_lm_head_hint8_block_argmax_f16_gen", &node_lm_head_hint8_b256_f16_gen_loader, &node_lm_head_block_argmax_store);
pub const graph_nax_int8_lm_head_q4_g64_block_argmax: tree.Graph = makeLmHeadQ4G64Graph("nax_int8_lm_head_q4_g64_block_argmax", &node_lm_head_q4_g64_loader, &node_lm_head_block_argmax_plain_store);
pub const graph_nax_int8_lm_head_q4_g64_block_argmax_bm4: tree.Graph = makeLmHeadQ4G64Graph("nax_int8_lm_head_q4_g64_block_argmax_bm4", &node_lm_head_q4_g64_bm4_loader, &node_lm_head_block_argmax_plain_store);
pub const graph_nax_int8_lm_head_q4_g64_block_argmax_bm8: tree.Graph = makeLmHeadQ4G64Graph("nax_int8_lm_head_q4_g64_block_argmax_bm8", &node_lm_head_q4_g64_bm8_loader, &node_lm_head_block_argmax_plain_store);
pub const graph_nax_int8_lm_head_q4_g64_block_argmax_bm16: tree.Graph = makeLmHeadQ4G64Graph("nax_int8_lm_head_q4_g64_block_argmax_bm16", &node_lm_head_q4_g64_bm16_loader, &node_lm_head_block_argmax_plain_store);
pub const graph_nax_int8_lm_head_q4_g64_block_argmax_gen: tree.Graph = makeLmHeadQ4G64Graph("nax_int8_lm_head_q4_g64_block_argmax_gen", &node_lm_head_q4_g64_gen_loader, &node_lm_head_block_argmax_store);
pub const graph_nax_int8_lm_head_q4_g64_block_argmax_f16: tree.Graph = makeLmHeadQ4G64Graph("nax_int8_lm_head_q4_g64_block_argmax_f16", &node_lm_head_q4_g64_f16_loader, &node_lm_head_block_argmax_plain_store);
pub const graph_nax_int8_lm_head_q4_g64_block_argmax_f16_bm4: tree.Graph = makeLmHeadQ4G64Graph("nax_int8_lm_head_q4_g64_block_argmax_f16_bm4", &node_lm_head_q4_g64_f16_bm4_loader, &node_lm_head_block_argmax_plain_store);
pub const graph_nax_int8_lm_head_q4_g64_block_argmax_f16_bm8: tree.Graph = makeLmHeadQ4G64Graph("nax_int8_lm_head_q4_g64_block_argmax_f16_bm8", &node_lm_head_q4_g64_f16_bm8_loader, &node_lm_head_block_argmax_plain_store);
pub const graph_nax_int8_lm_head_q4_g64_block_argmax_f16_bm16: tree.Graph = makeLmHeadQ4G64Graph("nax_int8_lm_head_q4_g64_block_argmax_f16_bm16", &node_lm_head_q4_g64_f16_bm16_loader, &node_lm_head_block_argmax_plain_store);
pub const graph_nax_int8_lm_head_q4_g64_block_argmax_f16_gen: tree.Graph = makeLmHeadQ4G64Graph("nax_int8_lm_head_q4_g64_block_argmax_f16_gen", &node_lm_head_q4_g64_f16_gen_loader, &node_lm_head_block_argmax_store);

pub const node_block_argmax_pair_loader: tree.KernelNode = tree.KernelNode.init(
    "block_argmax_pair_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "out_v", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "out_i", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = UNPACK_COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "BlockArgmaxPairLoader",
        .cpp_header = "nax_int8/nax_int8_lm_head_argmax_core.qkh.hpp",
    },
    refAct,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_block_argmax_pmass_store: tree.KernelNode = tree.KernelNode.init(
    "block_argmax_pmass_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "pmass", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = UNPACK_COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "BlockArgmaxPmassStore",
        .cpp_header = "nax_int8/nax_int8_lm_head_argmax_core.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_nax_int8_block_argmax_reduce_pmass: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "nax_int8_block_argmax_reduce_pmass",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .tile_2d,
                .supported_tiles = &TILE_NAX_I8,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                    .{ .name = "num_tgs", .spec = .scalar_u32, .required = true },
                    .{ .name = "shards", .spec = .scalar_u32, .required = true },
                    .{ .name = "vocab", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 16,
                .cpp_symbol = "BlockArgmaxReduceCore",
                .cpp_header = "nax_int8/nax_int8_lm_head_argmax_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            64,
            refCore,
            METAL_ONLY_BACKEND,
            .{ .in = &node_block_argmax_pair_loader, .store = &node_block_argmax_pmass_store },
            .{
                .in = .{
                    .accepted_granularity = .tile_2d,
                    .accepted_tiles = &TILE_NAX_I8,
                    .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = UNPACK_FULL_CTX,
                    .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .tile_2d,
                    .accepted_tiles = &TILE_NAX_I8,
                    .accepted_type_pairs = &.{ .{ .in = VT_F32, .out = VT_F32 }, .{ .in = VT_F32, .out = VT_I32 } },
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = UNPACK_FULL_CTX,
                    .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

// ── 1-Launch Fused MoE Routers (`MODE 27` / `MODE 35`) & `PairTiles` (`MODE 28`) ──

pub const node_moe_router_bf16_decode_loader: tree.KernelNode = tree.KernelNode.init(
    "moe_router_bf16_decode_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "w_r", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "w_sg", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = UNPACK_COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "MoeRouterBf16DecodeLoader",
        .cpp_header = "nax_int8/nax_int8_moe_router_core.qkh.hpp",
    },
    refAct,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_moe_router_nax_i8_prefill_loader: tree.KernelNode = tree.KernelNode.init(
    "moe_router_nax_i8_prefill_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "xq", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "xs", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .block } }, .required = true },
            .{ .name = "wr_q", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "wr_s", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .block } }, .required = true },
            .{ .name = "wsg_rot", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = UNPACK_COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "MoeRouterNaxI8PrefillLoader",
        .cpp_header = "nax_int8/nax_int8_moe_router_core.qkh.hpp",
    },
    refAct,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_moe_router_inds_store: tree.KernelNode = tree.KernelNode.init(
    "moe_router_inds_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{ .{ .in = VT_BF16, .out = VT_U32 }, .{ .in = VT_F32, .out = VT_U32 } },
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "inds", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = UNPACK_COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "MoeRouterIndsStore",
        .cpp_header = "nax_int8/nax_int8_moe_router_core.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_moe_router_scores_sg_bf16_store: tree.KernelNode = tree.KernelNode.init(
    "moe_router_scores_sg_bf16_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "scores", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "sg_logit", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = UNPACK_COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "MoeRouterScoresSgBf16Store",
        .cpp_header = "nax_int8/nax_int8_moe_router_core.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    &node_moe_router_inds_store,
);

pub const node_moe_router_scores_sg_f32_store: tree.KernelNode = tree.KernelNode.init(
    "moe_router_scores_sg_f32_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "scores", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "sg_logit", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = UNPACK_COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "MoeRouterScoresSgF32Store",
        .cpp_header = "nax_int8/nax_int8_moe_router_core.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    &node_moe_router_inds_store,
);

const ROUTER_STORE_SLOT: c.SlotContract = .{
    .accepted_granularity = .tile_2d,
    .accepted_tiles = &TILE_NAX_I8,
    .accepted_type_pairs = &.{
        .{ .in = VT_F32, .out = VT_BF16 },
        .{ .in = VT_F32, .out = VT_F32 },
        .{ .in = VT_BF16, .out = VT_U32 },
        .{ .in = VT_F32, .out = VT_U32 },
    },
    .accepted_width_ratio = RATIO_1_1,
    .accepted_transforms = c.TransformSet.only_none,
    .available_context = UNPACK_FULL_CTX,
    .operand_constraints = MOE_OPERAND_CONSTRAINTS,
    .supports_load_before_prologue = false,
};

fn makeMoeRouterDecodeGraph(comptime id: []const u8, comptime store_node: *const tree.KernelNode) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .tile_2d,
                    .supported_tiles = &TILE_NAX_I8,
                    .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                        .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
                        .{ .name = "e_cnt", .spec = .scalar_u32, .required = true },
                        .{ .name = "topk", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 16,
                    .cpp_symbol = "MoeRouterDecodeCore",
                    .cpp_header = "nax_int8/nax_int8_moe_router_core.qkh.hpp",
                },
                MOE_OPERAND_CONSTRAINTS,
                13568,
                refCore,
                METAL_ONLY_BACKEND,
                .{ .in = &node_moe_router_bf16_decode_loader, .store = store_node },
                .{
                    .in = .{
                        .accepted_granularity = .tile_2d,
                        .accepted_tiles = &TILE_NAX_I8,
                        .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                        .accepted_width_ratio = RATIO_1_1,
                        .accepted_transforms = c.TransformSet.only_none,
                        .available_context = UNPACK_FULL_CTX,
                        .operand_constraints = MOE_OPERAND_CONSTRAINTS,
                        .supports_load_before_prologue = false,
                    },
                    .store = ROUTER_STORE_SLOT,
                },
            ),
        },
    };
}

pub const graph_nax_int8_moe_router_decode_bf16: tree.Graph = makeMoeRouterDecodeGraph(
    "nax_int8_moe_router_decode_bf16",
    &node_moe_router_scores_sg_bf16_store,
);

pub const graph_nax_int8_moe_router_decode_f32: tree.Graph = makeMoeRouterDecodeGraph(
    "nax_int8_moe_router_decode_f32",
    &node_moe_router_scores_sg_f32_store,
);

pub const graph_nax_int8_moe_router_prefill_i8_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "nax_int8_moe_router_prefill_i8_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .tile_2d,
                .supported_tiles = &TILE_NAX_I8,
                .type_pairs = &.{.{ .in = VT_I8, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                    .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
                    .{ .name = "e_cnt", .spec = .scalar_u32, .required = true },
                    .{ .name = "topk", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 32,
                .block_k = 256,
                .cpp_symbol = "MoeRouterPrefillI8Core",
                .cpp_header = "nax_int8/nax_int8_moe_router_core.qkh.hpp",
            },
            MOE_OPERAND_CONSTRAINTS,
            16384,
            refCore,
            METAL_ONLY_BACKEND,
            .{ .in = &node_moe_router_nax_i8_prefill_loader, .store = &node_moe_router_scores_sg_bf16_store },
            .{
                .in = .{
                    .accepted_granularity = .tile_2d,
                    .accepted_tiles = &TILE_NAX_I8,
                    .accepted_type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = UNPACK_FULL_CTX,
                    .operand_constraints = MOE_OPERAND_CONSTRAINTS,
                    .supports_load_before_prologue = false,
                },
                .store = ROUTER_STORE_SLOT,
            },
        ),
    },
};

pub const node_moe_tiles_loader: tree.KernelNode = tree.KernelNode.init(
    "moe_tiles_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "tiles", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "tcount", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = UNPACK_COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "MoeTilesLoader",
        .cpp_header = "nax_int8/nax_int8_moe_router_core.qkh.hpp",
    },
    refAct,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_moe_pair_tiles_store: tree.KernelNode = tree.KernelNode.init(
    "moe_pair_tiles_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "ptiles", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "ptcount", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = UNPACK_COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "MoePairTilesStore",
        .cpp_header = "nax_int8/nax_int8_moe_router_core.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_nax_int8_moe_pair_tiles: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "nax_int8_moe_pair_tiles",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .tile_2d,
                .supported_tiles = &TILE_NAX_I8,
                .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "max_tiles", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 16,
                .cpp_symbol = "MoePairTilesCore",
                .cpp_header = "nax_int8/nax_int8_moe_router_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            4208,
            refCore,
            METAL_ONLY_BACKEND,
            .{ .in = &node_moe_tiles_loader, .store = &node_moe_pair_tiles_store },
            .{
                .in = .{
                    .accepted_granularity = .tile_2d,
                    .accepted_tiles = &TILE_NAX_I8,
                    .accepted_type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = UNPACK_FULL_CTX,
                    .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .tile_2d,
                    .accepted_tiles = &TILE_NAX_I8,
                    .accepted_type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = UNPACK_FULL_CTX,
                    .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

// ── Deterministic `DET_I32=2` MoE Stage-2 Finalizer (`FUSED_MOE_MODE == 45`) ─

pub const node_moe_det_i32_acc_loader: tree.KernelNode = tree.KernelNode.init(
    "moe_det_i32_acc_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_I32, .out = VT_I32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "y_acc", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "y_hi", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "y_ovf", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "y_row_ovf", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = UNPACK_COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "MoeDetI32AccLoader",
        .cpp_header = "nax_int8/nax_int8_moe_det_i32_core.qkh.hpp",
    },
    refAct,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_moe_det_i32_plain_bf16_store: tree.KernelNode = tree.KernelNode.init(
    "moe_det_i32_plain_bf16_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "y_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = UNPACK_COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "MoeDetI32PlainBf16Store",
        .cpp_header = "nax_int8/nax_int8_moe_det_i32_core.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_moe_det_i32_shared_gate_bf16_store: tree.KernelNode = tree.KernelNode.init(
    "moe_det_i32_shared_gate_bf16_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "shared", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "gate", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "y_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = UNPACK_COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "MoeDetI32SharedGateBf16Store",
        .cpp_header = "nax_int8/nax_int8_moe_det_i32_core.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_moe_det5_acc_loader: tree.KernelNode = tree.KernelNode.init(
    "moe_det5_acc_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_I32, .out = VT_I32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "y_acc", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "ht_key", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
            .{ .name = "ht_val", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
            .{ .name = "ovf_bloom", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
            .{ .name = "ht_stat", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
        },
        .needs_context = UNPACK_COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "MoeDet5AccLoader",
        .cpp_header = "nax_int8/nax_int8_moe_det_i32_core.qkh.hpp",
    },
    refAct,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_moe_det5_ovf_log_loader: tree.KernelNode = tree.KernelNode.init(
    "moe_det5_ovf_log_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "ovf_idx", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
            .{ .name = "ovf_val", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
            .{ .name = "ovf_cnt", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
        },
        .needs_context = UNPACK_COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "MoeDet5OvfLogLoader",
        .cpp_header = "nax_int8/nax_int8_moe_det_i32_core.qkh.hpp",
    },
    refAct,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_moe_det5_hash_val_store: tree.KernelNode = tree.KernelNode.init(
    "moe_det5_hash_val_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_I32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "ht_val", .spec = .{ .buffer_rw = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
        },
        .needs_context = UNPACK_COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "MoeDet5HashValStore",
        .cpp_header = "nax_int8/nax_int8_moe_det_i32_core.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_moe_det5_hash_meta_store: tree.KernelNode = tree.KernelNode.init(
    "moe_det5_hash_meta_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "ht_key", .spec = .{ .buffer_rw = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
            .{ .name = "ovf_bloom", .spec = .{ .buffer_rw = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
            .{ .name = "ht_stat", .spec = .{ .buffer_rw = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
        },
        .needs_context = UNPACK_COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "MoeDet5HashMetaStore",
        .cpp_header = "nax_int8/nax_int8_moe_det_i32_core.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    &node_moe_det5_hash_val_store,
);

fn makeMoeDetFinalizeGraph(comptime id: []const u8, comptime loader_node: *const tree.KernelNode, comptime store_node: *const tree.KernelNode) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .tile_2d,
                    .supported_tiles = &TILE_NAX_I8,
                    .type_pairs = &.{.{ .in = VT_I32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                        .{ .name = "k_out", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 16,
                    .cpp_symbol = "MoeDetI32FinalizeCore",
                    .cpp_header = "nax_int8/nax_int8_moe_det_i32_core.qkh.hpp",
                },
                MOE_OPERAND_CONSTRAINTS,
                0,
                refCore,
                METAL_ONLY_BACKEND,
                .{ .in = loader_node, .store = store_node },
                .{
                    .in = .{
                        .accepted_granularity = .tile_2d,
                        .accepted_tiles = &TILE_NAX_I8,
                        .accepted_type_pairs = &.{.{ .in = VT_I32, .out = VT_I32 }},
                        .accepted_width_ratio = RATIO_1_1,
                        .accepted_transforms = c.TransformSet.only_none,
                        .available_context = UNPACK_FULL_CTX,
                        .operand_constraints = MOE_OPERAND_CONSTRAINTS,
                        .supports_load_before_prologue = false,
                    },
                    .store = .{
                        .accepted_granularity = .tile_2d,
                        .accepted_tiles = &TILE_NAX_I8,
                        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
                        .accepted_width_ratio = RATIO_1_1,
                        .accepted_transforms = c.TransformSet.only_none,
                        .available_context = UNPACK_FULL_CTX,
                        .operand_constraints = MOE_OPERAND_CONSTRAINTS,
                        .supports_load_before_prologue = false,
                    },
                },
            ),
        },
    };
}

pub const graph_nax_int8_moe_det_i32_finalize_bf16: tree.Graph = makeMoeDetFinalizeGraph(
    "nax_int8_moe_det_i32_finalize_bf16",
    &node_moe_det_i32_acc_loader,
    &node_moe_det_i32_plain_bf16_store,
);

pub const graph_nax_int8_moe_det_i32_finalize_shared_bf16: tree.Graph = makeMoeDetFinalizeGraph(
    "nax_int8_moe_det_i32_finalize_shared_bf16",
    &node_moe_det_i32_acc_loader,
    &node_moe_det_i32_shared_gate_bf16_store,
);

pub const graph_nax_int8_moe_det5_finalize_bf16: tree.Graph = makeMoeDetFinalizeGraph(
    "nax_int8_moe_det5_finalize_bf16",
    &node_moe_det5_acc_loader,
    &node_moe_det_i32_plain_bf16_store,
);

pub const graph_nax_int8_moe_det5_finalize_shared_bf16: tree.Graph = makeMoeDetFinalizeGraph(
    "nax_int8_moe_det5_finalize_shared_bf16",
    &node_moe_det5_acc_loader,
    &node_moe_det_i32_shared_gate_bf16_store,
);

pub const graph_nax_int8_moe_det5_hash_build: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "nax_int8_moe_det5_hash_build",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .tile_2d,
                .supported_tiles = &TILE_NAX_I8,
                .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "max_log", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 16,
                .cpp_symbol = "MoeDet5HashBuildCore",
                .cpp_header = "nax_int8/nax_int8_moe_det_i32_core.qkh.hpp",
            },
            MOE_OPERAND_CONSTRAINTS,
            0,
            refCore,
            METAL_ONLY_BACKEND,
            .{ .in = &node_moe_det5_ovf_log_loader, .store = &node_moe_det5_hash_meta_store },
            .{
                .in = .{
                    .accepted_granularity = .tile_2d,
                    .accepted_tiles = &TILE_NAX_I8,
                    .accepted_type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = UNPACK_FULL_CTX,
                    .operand_constraints = MOE_OPERAND_CONSTRAINTS,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .tile_2d,
                    .accepted_tiles = &TILE_NAX_I8,
                    .accepted_type_pairs = &.{ .{ .in = VT_U32, .out = VT_U32 }, .{ .in = VT_U32, .out = VT_I32 } },
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = UNPACK_FULL_CTX,
                    .operand_constraints = MOE_OPERAND_CONSTRAINTS,
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

pub const NaxInt8GemmParams = params.HostParamsType(graph_nax_int8_gemm_i8_b256f_bf16.single);
pub const NaxInt8MoeParams = params.HostParamsType(graph_nax_int8_moe_i8_b256f_bf16.single);
pub const Hint4lUnpackParams = params.HostParamsType(graph_nax_int8_hint4l_g16_m8_unpack_i8.single);
pub const LmHeadHint8ArgmaxParams = params.HostParamsType(graph_nax_int8_lm_head_hint8_block_argmax.single);
pub const LmHeadQ4G64ArgmaxParams = params.HostParamsType(graph_nax_int8_lm_head_q4_g64_block_argmax.single);
pub const BlockArgmaxReduceParams = params.HostParamsType(graph_nax_int8_block_argmax_reduce_pmass.single);
pub const MoeRouterParams = params.HostParamsType(graph_nax_int8_moe_router_decode_bf16.single);
pub const MoePairTilesParams = params.HostParamsType(graph_nax_int8_moe_pair_tiles.single);
pub const MoeDetI32FinalizeParams = params.HostParamsType(graph_nax_int8_moe_det_i32_finalize_bf16.single);
pub const MoeDet5HashBuildParams = params.HostParamsType(graph_nax_int8_moe_det5_hash_build.single);

pub const GRAPHS = [_]GraphEntry{
    .{ .graph = graph_nax_int8_gemm_i8_b256f_bf16, .gemv_tile = null },
    .{ .graph = graph_nax_int8_gemm_i8_br_bf16, .gemv_tile = null },
    .{ .graph = graph_nax_int8_gemm_hint4l_g16_bf16, .gemv_tile = null },
    .{ .graph = graph_nax_int8_gemm_hint4m_g32_bf16, .gemv_tile = null },
    .{ .graph = graph_nax_int8_gemm_hint8_packed_bf16, .gemv_tile = null },
    .{ .graph = graph_nax_int8_gemm_q8_0_bf16, .gemv_tile = null },
    .{ .graph = graph_nax_int8_gemm_mxfp4_bf16, .gemv_tile = null },
    .{ .graph = graph_nax_int8_gemm_hint4l_g16_residual_bf16, .gemv_tile = null },
    .{ .graph = graph_nax_int8_gemm_b256f_bias_bf16, .gemv_tile = null },
    .{ .graph = graph_nax_int8_narrow_m16_bn64_bf16, .gemv_tile = null },
    .{ .graph = graph_nax_int8_narrow_m16_bn32_bf16, .gemv_tile = null },
    .{ .graph = graph_nax_int8_gemv_i8_b256f_m1_bf16, .gemv_tile = .{ .bm = 1, .bn = 8, .fg = 256, .nsg = 4 } },
    .{ .graph = graph_nax_int8_gemv_i8_b256f_m4_bf16, .gemv_tile = .{ .bm = 4, .bn = 8, .fg = 256, .nsg = 4 } },
    .{ .graph = graph_nax_int8_gemv_hint8_packed_m1_bf16, .gemv_tile = .{ .bm = 1, .bn = 8, .fg = 256, .nsg = 4 } },
    .{ .graph = graph_nax_int8_gemv_hint4l_g16_m1_bf16, .gemv_tile = .{ .bm = 1, .bn = 8, .fg = 256, .nsg = 4 } },
    .{ .graph = graph_nax_int8_gemv_hint4l_g16_m1_residual_bf16, .gemv_tile = .{ .bm = 1, .bn = 8, .fg = 256, .nsg = 4 } },
    .{ .graph = graph_nax_int8_gemv_hint4m_g32_m1_bf16, .gemv_tile = .{ .bm = 1, .bn = 8, .fg = 256, .nsg = 4 } },
    .{ .graph = graph_nax_int8_gemv_mxfp4_m1_bf16, .gemv_tile = .{ .bm = 1, .bn = 64, .fg = 32, .nsg = 4 } },
    .{ .graph = graph_nax_int8_moe_i8_b256f_bf16, .gemv_tile = null },
    .{ .graph = graph_nax_int8_moe_i8_b256f_scatter_f32, .gemv_tile = null },
    .{ .graph = graph_nax_int8_moe_hint4l_g16_bf16, .gemv_tile = null },
    .{ .graph = graph_nax_int8_moe_hint4l_g16_scatter_f32, .gemv_tile = null },
    .{ .graph = graph_nax_int8_moe_hint4m_g32_bf16, .gemv_tile = null },
    .{ .graph = graph_nax_int8_moe_hint8_packed_bf16, .gemv_tile = null },
    .{ .graph = graph_nax_int8_moe_mxfp4_bf16, .gemv_tile = null },
    .{ .graph = graph_nax_int8_moe_mxfp4_scatter_f32, .gemv_tile = null },
    .{ .graph = graph_nax_int8_moe_i8_b256f_scatter_det_i32, .gemv_tile = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_moe_hint4l_g16_scatter_det_i32, .gemv_tile = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_moe_hint4m_g32_scatter_det_i32, .gemv_tile = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_moe_i8_b256f_scatter_det5, .gemv_tile = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_moe_hint4l_g16_scatter_det5, .gemv_tile = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_moe_hint4m_g32_scatter_det5, .gemv_tile = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_hint4l_g16_m8_unpack_i8, .gemv_tile = null },
    .{ .graph = graph_nax_int8_lm_head_hint8_block_argmax, .gemv_tile = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_lm_head_hint8_block_argmax_bm4, .gemv_tile = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_lm_head_hint8_block_argmax_bm8, .gemv_tile = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_lm_head_hint8_block_argmax_bm16, .gemv_tile = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_lm_head_hint8_block_argmax_gen, .gemv_tile = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_lm_head_hint8_block_argmax_f16, .gemv_tile = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_lm_head_hint8_block_argmax_f16_bm4, .gemv_tile = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_lm_head_hint8_block_argmax_f16_bm8, .gemv_tile = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_lm_head_hint8_block_argmax_f16_bm16, .gemv_tile = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_lm_head_hint8_block_argmax_f16_gen, .gemv_tile = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_lm_head_q4_g64_block_argmax, .gemv_tile = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_lm_head_q4_g64_block_argmax_bm4, .gemv_tile = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_lm_head_q4_g64_block_argmax_bm8, .gemv_tile = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_lm_head_q4_g64_block_argmax_bm16, .gemv_tile = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_lm_head_q4_g64_block_argmax_gen, .gemv_tile = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_lm_head_q4_g64_block_argmax_f16, .gemv_tile = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_lm_head_q4_g64_block_argmax_f16_bm4, .gemv_tile = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_lm_head_q4_g64_block_argmax_f16_bm8, .gemv_tile = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_lm_head_q4_g64_block_argmax_f16_bm16, .gemv_tile = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_lm_head_q4_g64_block_argmax_f16_gen, .gemv_tile = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_block_argmax_reduce_pmass, .gemv_tile = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_moe_router_decode_bf16, .gemv_tile = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_moe_router_decode_f32, .gemv_tile = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_moe_router_prefill_i8_bf16, .gemv_tile = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_moe_pair_tiles, .gemv_tile = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_moe_det_i32_finalize_bf16, .gemv_tile = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_moe_det_i32_finalize_shared_bf16, .gemv_tile = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_moe_det5_hash_build, .gemv_tile = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_moe_det5_finalize_bf16, .gemv_tile = null, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_moe_det5_finalize_shared_bf16, .gemv_tile = null, .math_mode = "mlx_safe" },
};

comptime {
    @setEvalBranchQuota(200_000);
    for (GRAPHS) |entry| {
        _ = tree.assertValidGraph(entry.graph, .fast_lossless, .metal);
    }
}
