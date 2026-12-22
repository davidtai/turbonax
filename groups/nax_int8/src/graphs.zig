// SPDX-License-Identifier: Apache-2.0
//! Composable Fast 8-bit HINT8 Decode GEMV kernel-group DAG graphs (`turbonax-nax-int8`).
//!
//! Covers all 12 served `hint8_gemv` BF16 decode/verify rows (`BM in {1..12}`, `B_BLK=256`):
//! - `nax_int8_gemv_i8_b256f_m1_bf16`: `BM=1, PAIR=true`  (matches `tnx_hint8_gemv_blk_fast3`)
//! - `nax_int8_gemv_i8_b256f_m{2..12}_bf16`: `BM in {2..12}, PAIR=false` (matches `tnx_hint8_gemv_blk_nsg4`)

const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;

pub const GemvTileSpec = struct {
    bm: u32,
    bn: u32,
    fg: u32,
    nsg: u32,
    pair: bool,
};

pub const GraphEntry = struct {
    graph: tree.Graph,
    gemv_tile: GemvTileSpec,
    math_mode: []const u8 = "mlx_safe",
};

const ALL_DTYPES = [_]c.DType{ .float32, .bfloat16, .int8 };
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

const METAL_ONLY_BACKEND: c.BackendImpls = .{
    .metal = .{ .entry_symbol = "qs_fusion_metal", .source_file = "fusion_metal.qk.hpp" },
    .cuda = null,
    .hip = null,
    .rdna4_hsa = null,
};

const TILES_GEMV = [_]c.TileShape{
    .{ .m = 1, .n = 8, .k = 256 },
    .{ .m = 2, .n = 8, .k = 256 },
    .{ .m = 3, .n = 8, .k = 256 },
    .{ .m = 4, .n = 8, .k = 256 },
    .{ .m = 5, .n = 8, .k = 256 },
    .{ .m = 6, .n = 8, .k = 256 },
    .{ .m = 7, .n = 8, .k = 256 },
    .{ .m = 8, .n = 8, .k = 256 },
    .{ .m = 9, .n = 8, .k = 256 },
    .{ .m = 10, .n = 8, .k = 256 },
    .{ .m = 11, .n = 8, .k = 256 },
    .{ .m = 12, .n = 8, .k = 256 },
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

pub const graph_nax_int8_gemv_i8_b256f_m1_bf16 = makeGemvGraph("nax_int8_gemv_i8_b256f_m1_bf16", 1);
pub const graph_nax_int8_gemv_i8_b256f_m2_bf16 = makeGemvGraph("nax_int8_gemv_i8_b256f_m2_bf16", 2);
pub const graph_nax_int8_gemv_i8_b256f_m3_bf16 = makeGemvGraph("nax_int8_gemv_i8_b256f_m3_bf16", 3);
pub const graph_nax_int8_gemv_i8_b256f_m4_bf16 = makeGemvGraph("nax_int8_gemv_i8_b256f_m4_bf16", 4);
pub const graph_nax_int8_gemv_i8_b256f_m5_bf16 = makeGemvGraph("nax_int8_gemv_i8_b256f_m5_bf16", 5);
pub const graph_nax_int8_gemv_i8_b256f_m6_bf16 = makeGemvGraph("nax_int8_gemv_i8_b256f_m6_bf16", 6);
pub const graph_nax_int8_gemv_i8_b256f_m7_bf16 = makeGemvGraph("nax_int8_gemv_i8_b256f_m7_bf16", 7);
pub const graph_nax_int8_gemv_i8_b256f_m8_bf16 = makeGemvGraph("nax_int8_gemv_i8_b256f_m8_bf16", 8);
pub const graph_nax_int8_gemv_i8_b256f_m9_bf16 = makeGemvGraph("nax_int8_gemv_i8_b256f_m9_bf16", 9);
pub const graph_nax_int8_gemv_i8_b256f_m10_bf16 = makeGemvGraph("nax_int8_gemv_i8_b256f_m10_bf16", 10);
pub const graph_nax_int8_gemv_i8_b256f_m11_bf16 = makeGemvGraph("nax_int8_gemv_i8_b256f_m11_bf16", 11);
pub const graph_nax_int8_gemv_i8_b256f_m12_bf16 = makeGemvGraph("nax_int8_gemv_i8_b256f_m12_bf16", 12);

pub const GRAPHS = [_]GraphEntry{
    .{
        .graph = graph_nax_int8_gemv_i8_b256f_m1_bf16,
        .gemv_tile = .{ .bm = 1, .bn = 8, .fg = 256, .nsg = 4, .pair = true },
        .math_mode = "mlx_safe",
    },
    .{
        .graph = graph_nax_int8_gemv_i8_b256f_m2_bf16,
        .gemv_tile = .{ .bm = 2, .bn = 8, .fg = 256, .nsg = 4, .pair = false },
        .math_mode = "mlx_safe",
    },
    .{
        .graph = graph_nax_int8_gemv_i8_b256f_m3_bf16,
        .gemv_tile = .{ .bm = 3, .bn = 8, .fg = 256, .nsg = 4, .pair = false },
        .math_mode = "mlx_safe",
    },
    .{
        .graph = graph_nax_int8_gemv_i8_b256f_m4_bf16,
        .gemv_tile = .{ .bm = 4, .bn = 8, .fg = 256, .nsg = 4, .pair = false },
        .math_mode = "mlx_safe",
    },
    .{
        .graph = graph_nax_int8_gemv_i8_b256f_m5_bf16,
        .gemv_tile = .{ .bm = 5, .bn = 8, .fg = 256, .nsg = 4, .pair = false },
        .math_mode = "mlx_safe",
    },
    .{
        .graph = graph_nax_int8_gemv_i8_b256f_m6_bf16,
        .gemv_tile = .{ .bm = 6, .bn = 8, .fg = 256, .nsg = 4, .pair = false },
        .math_mode = "mlx_safe",
    },
    .{
        .graph = graph_nax_int8_gemv_i8_b256f_m7_bf16,
        .gemv_tile = .{ .bm = 7, .bn = 8, .fg = 256, .nsg = 4, .pair = false },
        .math_mode = "mlx_safe",
    },
    .{
        .graph = graph_nax_int8_gemv_i8_b256f_m8_bf16,
        .gemv_tile = .{ .bm = 8, .bn = 8, .fg = 256, .nsg = 4, .pair = false },
        .math_mode = "mlx_safe",
    },
    .{
        .graph = graph_nax_int8_gemv_i8_b256f_m9_bf16,
        .gemv_tile = .{ .bm = 9, .bn = 8, .fg = 256, .nsg = 4, .pair = false },
        .math_mode = "mlx_safe",
    },
    .{
        .graph = graph_nax_int8_gemv_i8_b256f_m10_bf16,
        .gemv_tile = .{ .bm = 10, .bn = 8, .fg = 256, .nsg = 4, .pair = false },
        .math_mode = "mlx_safe",
    },
    .{
        .graph = graph_nax_int8_gemv_i8_b256f_m11_bf16,
        .gemv_tile = .{ .bm = 11, .bn = 8, .fg = 256, .nsg = 4, .pair = false },
        .math_mode = "mlx_safe",
    },
    .{
        .graph = graph_nax_int8_gemv_i8_b256f_m12_bf16,
        .gemv_tile = .{ .bm = 12, .bn = 8, .fg = 256, .nsg = 4, .pair = false },
        .math_mode = "mlx_safe",
    },
};

pub const GemvParams = extern struct {
    m_dim: u32,
    n_dim: u32,
    k_dim: u32,
};

comptime {
    for (GRAPHS) |entry| {
        const root = entry.graph.single;
        const abi = params.deriveRootAbiLayout(root, .metal);
        if (abi.params_size != @sizeOf(GemvParams)) {
            @compileError("GemvParams ABI size mismatch");
        }
    }
}
