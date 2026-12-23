// SPDX-License-Identifier: Apache-2.0
//! Composable Fast 8-bit HINT8 Decode GEMV kernel-group DAG graphs (`turbonax-nax-int8`).
//!
//! Covers all 12 served `hint8_gemv` BF16 decode/verify rows (`BM in {1..12}`, `B_BLK=256`):
//! - `nax_int8_gemv_i8_b256f_m1_bf16`: `BM=1, PAIR=true`  (matches `tnx_hint8_gemv_blk_fast3`)
//! - `nax_int8_gemv_i8_b256f_m{2..12}_bf16`: `BM in {2..12}, PAIR=false` (matches `tnx_hint8_gemv_blk_nsg4`)

const std = @import("std");
const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;

pub const MAX_COMPILED_BM: u32 = 12;
/// Single-owner served width for `Fwht256RowCore` (`hint8_moe_swiglu_rot{,_dep}`).
pub const SUPPORTED_INTER: u32 = 512;
/// Single-owner served width for `MoeSumTopkCore` (`hint8_moe_sum_topk_shared*v4`).
pub const SUPPORTED_K_OUT: u32 = 2048;

pub const GemvTileSpec = struct {
    bm: u32,
    bn: u32,
    fg: u32,
    nsg: u32,
    pair: bool,
};

pub const GraphEntry = struct {
    graph: tree.Graph,
    gemv_tile: ?GemvTileSpec = null,
    math_mode: []const u8 = "mlx_safe",
};

const ALL_DTYPES = [_]c.DType{ .float32, .bfloat16, .int8, .uint32 };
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
    .indexed_list = false,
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
const VT_I8: c.ValueType = .{ .dtype = .int8 };
const VT_U32: c.ValueType = .{ .dtype = .uint32 };

const METAL_ONLY_BACKEND: c.BackendImpls = .{
    .metal = .{ .entry_symbol = "qs_fusion_metal", .source_file = "fusion_metal.qk.hpp" },
    .cuda = null,
    .hip = null,
    .rdna4_hsa = null,
};

const TILES_GEMV: [MAX_COMPILED_BM]c.TileShape = blk: {
    var tiles: [MAX_COMPILED_BM]c.TileShape = undefined;
    for (0..MAX_COMPILED_BM) |i| {
        tiles[i] = .{ .m = @intCast(i + 1), .n = 8, .k = 256 };
    }
    break :blk tiles;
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

const COL_CONTEXT: c.ContextMask = .{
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

fn refGemvCore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_int8_gemv_core");
}
fn refActLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("bf16_dense_act_loader");
}
fn refWeightLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("int8_tile_weight_loader");
}
fn refKFold(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("w8a16_b256f_scale_fold");
}
fn refStore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_store_bf16");
}
fn refFwht256Core(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("fwht256_row_core");
}
fn refSwigluPairLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("swiglu_bf16_pair_loader");
}
fn refBf16Vec4Store(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("bf16_vec4_pair_store");
}
fn refSumTopkCore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("moe_sum_topk_core");
}
fn refContigTopkLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("contig_topk8_bf16_loader");
}
fn refInvTopkLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("inv_pair_topk8_bf16_loader");
}
fn refSharedSigmoidGateHook(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("shared_sigmoid_gate_add_hook");
}
fn refBf16Vec8Store(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("bf16_vec8_store");
}

const TILES_FWHT256 = [_]c.TileShape{
    .{ .m = 1, .n = 256, .k = 256 },
};

const TILES_SUM_TOPK = [_]c.TileShape{
    .{ .m = 1, .n = SUPPORTED_K_OUT, .k = 8 },
};

pub const node_swiglu_bf16_pair_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_swiglu_bf16_pair_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_FWHT256,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{
                .name = "y1",
                .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } },
                .required = true,
            },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "SwigluBf16PairLoader",
        .cpp_header = "nax_int8/fwht256_row_core.qkh.hpp",
    },
    refSwigluPairLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_bf16_vec4_pair_store: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_bf16_vec4_pair_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_FWHT256,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{
                .name = "act_rot",
                .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } },
                .required = true,
            },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "Bf16Vec4PairStore",
        .cpp_header = "nax_int8/fwht256_row_core.qkh.hpp",
    },
    refBf16Vec4Store,
    METAL_ONLY_BACKEND,
    null,
    null,
);

const MAP_SLOTS_SWIGLU_ROT: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_FWHT256,
        .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_FWHT256,
        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

pub const graph_nax_int8_moe_swiglu_rot_512_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "nax_int8_moe_swiglu_rot_512_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_FWHT256,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 256,
                .cpp_symbol = "Fwht256RowCore",
                .cpp_header = "nax_int8/fwht256_row_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            0,
            refFwht256Core,
            METAL_ONLY_BACKEND,
            .{
                .in = &node_swiglu_bf16_pair_loader,
                .store = &node_bf16_vec4_pair_store,
            },
            MAP_SLOTS_SWIGLU_ROT,
        ),
    },
};

pub const node_contig_topk8_bf16_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_contig_topk8_bf16_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_SUM_TOPK,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{
                .name = "y_pairs",
                .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } },
                .required = true,
            },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 8,
        .cpp_symbol = "ContigTopk8Bf16Loader",
        .cpp_header = "nax_int8/moe_sum_topk_shared_core.qkh.hpp",
    },
    refContigTopkLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_inv_pair_topk8_bf16_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_inv_pair_topk8_bf16_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_SUM_TOPK,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{
                .name = "y_pairs",
                .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } },
                .required = true,
            },
            .{
                .name = "inv_pair",
                .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } },
                .required = true,
            },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 8,
        .cpp_symbol = "InvPairTopk8Bf16Loader",
        .cpp_header = "nax_int8/moe_sum_topk_shared_core.qkh.hpp",
    },
    refInvTopkLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_shared_sigmoid_gate_add_hook: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_shared_sigmoid_gate_add_hook",
    .{
        .role = .hook_prologue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_SUM_TOPK,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{
                .name = "shared",
                .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } },
                .required = true,
            },
            .{
                .name = "gate",
                .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } },
                .required = true,
            },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 8,
        .cpp_symbol = "SharedSigmoidGateAddHook",
        .cpp_header = "nax_int8/moe_sum_topk_shared_core.qkh.hpp",
    },
    refSharedSigmoidGateHook,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_bf16_vec8_store_with_shared_gate: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_bf16_vec8_store_with_shared_gate",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_SUM_TOPK,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{
                .name = "out",
                .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } },
                .required = true,
            },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 8,
        .cpp_symbol = "Bf16Vec8Store",
        .cpp_header = "nax_int8/moe_sum_topk_shared_core.qkh.hpp",
    },
    refBf16Vec8Store,
    METAL_ONLY_BACKEND,
    &node_shared_sigmoid_gate_add_hook,
    null,
);

const MAP_SLOTS_SUM_TOPK: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_SUM_TOPK,
        .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_SUM_TOPK,
        .accepted_type_pairs = &.{
            .{ .in = VT_F32, .out = VT_F32 },
            .{ .in = VT_F32, .out = VT_BF16 },
        },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

fn makeSumTopkGraph(comptime id: []const u8, comptime loader: *const tree.KernelNode) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILES_SUM_TOPK,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        .{ .name = "m_tokens", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 8,
                    .cpp_symbol = "MoeSumTopkCore",
                    .cpp_header = "nax_int8/moe_sum_topk_shared_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                0,
                refSumTopkCore,
                METAL_ONLY_BACKEND,
                .{
                    .in = loader,
                    .store = &node_bf16_vec8_store_with_shared_gate,
                },
                MAP_SLOTS_SUM_TOPK,
            ),
        },
    };
}

pub const graph_nax_int8_moe_sum_topk_shared_v4_bf16 =
    makeSumTopkGraph("nax_int8_moe_sum_topk_shared_v4_bf16", &node_contig_topk8_bf16_loader);
pub const graph_nax_int8_moe_sum_topk_shared_inv_v4_bf16 =
    makeSumTopkGraph("nax_int8_moe_sum_topk_shared_inv_v4_bf16", &node_inv_pair_topk8_bf16_loader);

pub const node_bf16_act_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_bf16_act_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILES_GEMV,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{
                .name = "x_in",
                .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } },
                .required = true,
            },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "Bf16DenseActLoader",
        .cpp_header = "nax_int8/nax_int8_gemv_core.qkh.hpp",
    },
    refActLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_int8_weight_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_tile_weight_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILES_GEMV,
        .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{
                .name = "w_q",
                .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } },
                .required = true,
            },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "Int8TileWeightLoader",
        .cpp_header = "nax_int8/nax_int8_gemv_core.qkh.hpp",
    },
    refWeightLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_w8a16_b256f_fold: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_w8a16_b256f_scale_fold",
    .{
        .role = .k_fold,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILES_GEMV,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{
                .name = "w_s",
                .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } },
                .required = true,
            },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "W8a16B256fScaleFold",
        .cpp_header = "nax_int8/nax_int8_gemv_core.qkh.hpp",
    },
    refKFold,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_nax_store_bf16: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_store_bf16",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILES_GEMV,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{
                .name = "y_out",
                .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } },
                .required = true,
            },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "NaxStoreBf16",
        .cpp_header = "nax_int8/nax_int8_gemv_core.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

const GEMV_SLOTS_BF16: tree.GemvSlotContracts = .{
    .act_prepass = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILES_GEMV,
        .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .act = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILES_GEMV,
        .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .weight = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILES_GEMV,
        .accepted_type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .k_fold = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILES_GEMV,
        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILES_GEMV,
        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

fn makeGemvGraph(comptime id: []const u8, comptime bm: u32) tree.Graph {
    return .{
        .single = .{
            .gemv = tree.GemvCore.init(
                id,
                .{
                    .role = .core_gemv,
                    .in_arity = 2,
                    .out_arity = 1,
                    .granularity = .tile_2d,
                    .supported_tiles = &.{.{ .m = bm, .n = 8, .k = 256 }},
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
                    .block_m = bm,
                    .block_k = 256,
                    .cpp_symbol = "NaxInt8GemvCore",
                    .cpp_header = "nax_int8/nax_int8_gemv_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                refGemvCore,
                METAL_ONLY_BACKEND,
                .{
                    .act_prepass = null,
                    .act = &node_bf16_act_loader,
                    .weight = &node_int8_weight_loader,
                    .k_fold = &node_w8a16_b256f_fold,
                    .store = &node_nax_store_bf16,
                },
                GEMV_SLOTS_BF16,
            ),
        },
    };
}

pub const GRAPHS: [MAX_COMPILED_BM + 3]GraphEntry = blk: {
    var entries: [MAX_COMPILED_BM + 3]GraphEntry = undefined;
    for (0..MAX_COMPILED_BM) |i| {
        const bm: u32 = @intCast(i + 1);
        const name = std.fmt.comptimePrint("nax_int8_gemv_i8_b256f_m{d}_bf16", .{bm});
        entries[i] = .{
            .graph = makeGemvGraph(name, bm),
            .gemv_tile = .{ .bm = bm, .bn = 8, .fg = 256, .nsg = 4, .pair = (bm == 1) },
            .math_mode = "mlx_safe",
        };
    }
    entries[MAX_COMPILED_BM] = .{
        .graph = graph_nax_int8_moe_swiglu_rot_512_bf16,
        .gemv_tile = null,
        .math_mode = "mlx_safe",
    };
    entries[MAX_COMPILED_BM + 1] = .{
        .graph = graph_nax_int8_moe_sum_topk_shared_v4_bf16,
        .gemv_tile = null,
        .math_mode = "mlx_safe",
    };
    entries[MAX_COMPILED_BM + 2] = .{
        .graph = graph_nax_int8_moe_sum_topk_shared_inv_v4_bf16,
        .gemv_tile = null,
        .math_mode = "mlx_safe",
    };
    break :blk entries;
};

pub const graph_nax_int8_gemv_i8_b256f_m1_bf16 = GRAPHS[0].graph;

pub const GemvParams = extern struct {
    m_dim: u32,
    n_dim: u32,
    k_dim: u32,
};

pub const SwigluRotParams = extern struct {
    m_rows: u32,
};

pub const SumTopkParams = extern struct {
    m_tokens: u32,
};

comptime {
    for (GRAPHS) |entry| {
        const root = entry.graph.single;
        const abi = params.deriveRootAbiLayout(root, .metal);
        const expected_size: usize = switch (root) {
            .gemv => @sizeOf(GemvParams),
            .map => @sizeOf(SumTopkParams),
            else => @compileError("unexpected root kind"),
        };
        if (abi.params_size != expected_size) {
            @compileError("Params ABI size mismatch");
        }
    }
}
