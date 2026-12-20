// SPDX-License-Identifier: Apache-2.0
//! Composable DeepSeek-V4.1 model-specific kernel-group DAG graphs (`turbonax-ds41`).
//!
//! Mirrored `shared/` + `bf16/` + `int8/` split:
//! - `shared/`: `SinkhornHc4Core`, `EngramLookupGateCore`, `DsaIndexScoreCore`, `DsaIndexTopKCore`
//! - `bf16/`:   `Ds41Bf16MlaKvAbsorbCore`, `Ds41Fp8Block128DequantCore` (`Ds41Fp8Block128Loader`)
//! - `int8/`:   `Ds41Int8H256RfQuantCore`, `Ds41Int8MlaIndexQuantCore`

const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;

pub const GraphEntry = struct {
    graph: tree.Graph,
};

const ALL_DTYPES = [_]c.DType{ .float32, .bfloat16, .float16, .int8, .uint8, .uint32, .int32 };
const ALL_QUANTS = [_]c.QuantFormat{ .bf16, .fp16, .fp8_e4m3 };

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
    .stencil_state = true,
};

const ROOT_OPERAND_CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = ALL_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS,
    .max_buffers = 10,
};

const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };
const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_I8: c.ValueType = .{ .dtype = .int8 };
const VT_U8: c.ValueType = .{ .dtype = .uint8 };
const VT_U32: c.ValueType = .{ .dtype = .uint32 };
const VT_I32: c.ValueType = .{ .dtype = .int32 };
const VT_FP8: c.ValueType = .{ .quant = .fp8_e4m3 };

const METAL_ONLY_BACKEND: c.BackendImpls = .{
    .metal = .{ .entry_symbol = "qs_fusion_metal", .source_file = "fusion_metal.qk.hpp" },
    .cuda = null,
    .hip = null,
    .rdna4_hsa = null,
};

const TILE_DS41 = [_]c.TileShape{
    .{ .m = 1, .n = 32, .k = 32 },
    .{ .m = 1, .n = 128, .k = 128 },
    .{ .m = 4, .n = 256, .k = 256 },
    .{ .m = 64, .n = 64, .k = 32 },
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

const ROW_CONTEXT: c.ContextMask = .{
    .row_idx = true,
    .col_idx = false,
    .k_idx = false,
    .batch_idx = false,
    .group_idx = false,
    .lane_idx = false,
    .warp_idx = false,
    .row_len = false,
    .head_idx = false,
};

const COL_GROUP_CONTEXT: c.ContextMask = .{
    .row_idx = false,
    .col_idx = true,
    .k_idx = false,
    .batch_idx = false,
    .group_idx = true,
    .lane_idx = false,
    .warp_idx = false,
    .row_len = false,
    .head_idx = false,
};

const MAP_SLOTS_DS41: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILE_DS41,
        .accepted_type_pairs = &.{
            .{ .in = VT_BF16, .out = VT_BF16 },
            .{ .in = VT_F32, .out = VT_F32 },
            .{ .in = VT_FP8, .out = VT_BF16 },
        },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILE_DS41,
        .accepted_type_pairs = &.{
            .{ .in = VT_F32, .out = VT_BF16 },
            .{ .in = VT_F32, .out = VT_F32 },
            .{ .in = VT_F32, .out = VT_I8 },
            .{ .in = VT_BF16, .out = VT_BF16 },
            .{ .in = VT_I32, .out = VT_I32 },
        },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

fn refCore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("ds41_core");
}
fn refLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("ds41_loader");
}
fn refStore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("ds41_store");
}

// ── Shared DS4.1 Nodes & Graphs (Sinkhorn HC4, Engram, DSA Index) ────────────

pub const node_sinkhorn_hc4_loader: tree.KernelNode = tree.KernelNode.init(
    "ds41_sinkhorn_hc4_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_DS41,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "SinkhornHc4Loader",
        .cpp_header = "ds41/shared/sinkhorn_hc4.qkh.hpp",
    },
    refLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_sinkhorn_hc4_stream_store: tree.KernelNode = tree.KernelNode.init(
    "ds41_sinkhorn_hc4_stream_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_DS41,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "SinkhornHc4StreamStore",
        .cpp_header = "ds41/shared/sinkhorn_hc4.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_sinkhorn_hc4_routing_store: tree.KernelNode = tree.KernelNode.init(
    "ds41_sinkhorn_hc4_routing_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_DS41,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "pre_out", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "post_out", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "comb_out", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = ROW_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "SinkhornHc4RoutingStore",
        .cpp_header = "ds41/shared/sinkhorn_hc4.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    &node_sinkhorn_hc4_stream_store,
);

pub const graph_ds41_sinkhorn_hc4: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "ds41_sinkhorn_hc4",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .tile_2d,
                .supported_tiles = &TILE_DS41,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "z_in", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
                    .{ .name = "y_branch", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
                    .{ .name = "l_rows", .spec = .scalar_u32, .required = true },
                    .{ .name = "d_dim", .spec = .scalar_u32, .required = true },
                    .{ .name = "iters", .spec = .scalar_u32, .required = true },
                    .{ .name = "eps", .spec = .scalar_f32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 32,
                .cpp_symbol = "SinkhornHc4Core",
                .cpp_header = "ds41/shared/sinkhorn_hc4.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            80,
            refCore,
            METAL_ONLY_BACKEND,
            .{ .in = &node_sinkhorn_hc4_loader, .store = &node_sinkhorn_hc4_routing_store },
            MAP_SLOTS_DS41,
        ),
    },
};

pub const node_engram_lookup_loader: tree.KernelNode = tree.KernelNode.init(
    "ds41_engram_lookup_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_DS41,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "EngramLookupLoader",
        .cpp_header = "ds41/shared/engram.qkh.hpp",
    },
    refLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_engram_lookup_store: tree.KernelNode = tree.KernelNode.init(
    "ds41_engram_lookup_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_DS41,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "EngramLookupStore",
        .cpp_header = "ds41/shared/engram.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_ds41_engram_lookup_gate: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "ds41_engram_lookup_gate",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .tile_2d,
                .supported_tiles = &TILE_DS41,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "table_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                    .{ .name = "row_ids", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
                    .{ .name = "k_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                    .{ .name = "qk_w", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
                    .{ .name = "l_rows", .spec = .scalar_u32, .required = true },
                    .{ .name = "hc", .spec = .scalar_u32, .required = true },
                    .{ .name = "d_dim", .spec = .scalar_u32, .required = true },
                    .{ .name = "n_slots", .spec = .scalar_u32, .required = true },
                    .{ .name = "table_rows", .spec = .scalar_u32, .required = true },
                    .{ .name = "eps", .spec = .scalar_f32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 32,
                .cpp_symbol = "EngramLookupGateCore",
                .cpp_header = "ds41/shared/engram.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            112,
            refCore,
            METAL_ONLY_BACKEND,
            .{ .in = &node_engram_lookup_loader, .store = &node_engram_lookup_store },
            MAP_SLOTS_DS41,
        ),
    },
};

pub const node_dsa_index_score_loader: tree.KernelNode = tree.KernelNode.init(
    "ds41_dsa_index_score_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_DS41,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "q_idx", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "DsaIndexScoreLoader",
        .cpp_header = "ds41/shared/dsa_index.qkh.hpp",
    },
    refLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_dsa_index_score_store: tree.KernelNode = tree.KernelNode.init(
    "ds41_dsa_index_score_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_DS41,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "scores", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "DsaIndexScoreStore",
        .cpp_header = "ds41/shared/dsa_index.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_ds41_dsa_index_score: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "ds41_dsa_index_score",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .tile_2d,
                .supported_tiles = &TILE_DS41,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "k_idx", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                    .{ .name = "w_head", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
                    .{ .name = "l_rows", .spec = .scalar_u32, .required = true },
                    .{ .name = "nb", .spec = .scalar_u32, .required = true },
                    .{ .name = "ih", .spec = .scalar_u32, .required = true },
                    .{ .name = "ihd", .spec = .scalar_u32, .required = true },
                    .{ .name = "p0", .spec = .scalar_u32, .required = true },
                    .{ .name = "ratio", .spec = .scalar_u32, .required = true },
                    .{ .name = "key0", .spec = .scalar_u32, .required = true },
                    .{ .name = "wscale", .spec = .scalar_f32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 32,
                .cpp_symbol = "DsaIndexScoreCore",
                .cpp_header = "ds41/shared/dsa_index.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            0,
            refCore,
            METAL_ONLY_BACKEND,
            .{ .in = &node_dsa_index_score_loader, .store = &node_dsa_index_score_store },
            MAP_SLOTS_DS41,
        ),
    },
};

pub const node_dsa_index_topk_loader: tree.KernelNode = tree.KernelNode.init(
    "ds41_dsa_index_topk_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_DS41,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "scores", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "DsaIndexTopKLoader",
        .cpp_header = "ds41/shared/dsa_index.qkh.hpp",
    },
    refLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_dsa_index_topk_store: tree.KernelNode = tree.KernelNode.init(
    "ds41_dsa_index_topk_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_DS41,
        .type_pairs = &.{.{ .in = VT_I32, .out = VT_I32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "topk_ids", .spec = .{ .buffer_wo = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "DsaIndexTopKStore",
        .cpp_header = "ds41/shared/dsa_index.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_ds41_dsa_index_topk: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "ds41_dsa_index_topk",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .tile_2d,
                .supported_tiles = &TILE_DS41,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_I32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "l_rows", .spec = .scalar_u32, .required = true },
                    .{ .name = "nb", .spec = .scalar_u32, .required = true },
                    .{ .name = "ktop", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 32,
                .cpp_symbol = "DsaIndexTopKCore",
                .cpp_header = "ds41/shared/dsa_index.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            1104,
            refCore,
            METAL_ONLY_BACKEND,
            .{ .in = &node_dsa_index_topk_loader, .store = &node_dsa_index_topk_store },
            MAP_SLOTS_DS41,
        ),
    },
};

// ── BF16 DS4.1 MLA Absorb & FP8-Block128 Dequant Nodes & Graphs ──────────────

pub const node_ds41_bf16_mla_loader: tree.KernelNode = tree.KernelNode.init(
    "ds41_bf16_mla_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_DS41,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "q_nope", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "Ds41Bf16MlaLoader",
        .cpp_header = "ds41/bf16/ds41_bf16_mla.qkh.hpp",
    },
    refLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_ds41_bf16_mla_store: tree.KernelNode = tree.KernelNode.init(
    "ds41_bf16_mla_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_DS41,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "q_absorb", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "Ds41Bf16MlaStore",
        .cpp_header = "ds41/bf16/ds41_bf16_mla.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_ds41_bf16_mla_kv_absorb: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "ds41_bf16_mla_kv_absorb",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .tile_2d,
                .supported_tiles = &TILE_DS41,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "w_uk", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                    .{ .name = "l_rows", .spec = .scalar_u32, .required = true },
                    .{ .name = "h_cnt", .spec = .scalar_u32, .required = true },
                    .{ .name = "d_nope", .spec = .scalar_u32, .required = true },
                    .{ .name = "d_lat", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 32,
                .cpp_symbol = "Ds41Bf16MlaKvAbsorbCore",
                .cpp_header = "ds41/bf16/ds41_bf16_mla.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            0,
            refCore,
            METAL_ONLY_BACKEND,
            .{ .in = &node_ds41_bf16_mla_loader, .store = &node_ds41_bf16_mla_store },
            MAP_SLOTS_DS41,
        ),
    },
};

pub const node_ds41_fp8_block128_loader: tree.KernelNode = tree.KernelNode.init(
    "ds41_fp8_block128_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_DS41,
        .type_pairs = &.{.{ .in = VT_FP8, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "w_fp8", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "w_scales", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
        },
        .needs_context = COL_GROUP_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "Ds41Fp8Block128Loader",
        .cpp_header = "ds41/bf16/ds41_bf16_mla.qkh.hpp",
    },
    refLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_ds41_fp8_block128_store: tree.KernelNode = tree.KernelNode.init(
    "ds41_fp8_block128_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_DS41,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "w_bf16", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "Ds41Fp8Block128Store",
        .cpp_header = "ds41/bf16/ds41_bf16_mla.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_ds41_bf16_fp8_block128_dequant: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "ds41_bf16_fp8_block128_dequant",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .tile_2d,
                .supported_tiles = &TILE_DS41,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "n_dim", .spec = .scalar_u32, .required = true },
                    .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 32,
                .cpp_symbol = "Ds41Fp8Block128DequantCore",
                .cpp_header = "ds41/bf16/ds41_bf16_mla.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            0,
            refCore,
            METAL_ONLY_BACKEND,
            .{ .in = &node_ds41_fp8_block128_loader, .store = &node_ds41_fp8_block128_store },
            MAP_SLOTS_DS41,
        ),
    },
};

// ── Fast 8-bit DS4.1 H256-RF & MLA Index Quantizer Nodes & Graphs ────────────

pub const node_ds41_int8_act_loader: tree.KernelNode = tree.KernelNode.init(
    "ds41_int8_act_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_DS41,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "Ds41Int8ActLoader",
        .cpp_header = "ds41/int8/ds41_int8_hooks.qkh.hpp",
    },
    refLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_ds41_int8_quant_store: tree.KernelNode = tree.KernelNode.init(
    "ds41_int8_quant_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_DS41,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "q_out", .spec = .{ .buffer_wo = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "Ds41Int8QuantStore",
        .cpp_header = "ds41/int8/ds41_int8_hooks.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_ds41_int8_row_scale_store: tree.KernelNode = tree.KernelNode.init(
    "ds41_int8_row_scale_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_DS41,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "s_out", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = ROW_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "Ds41Int8RowScaleStore",
        .cpp_header = "ds41/int8/ds41_int8_hooks.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    &node_ds41_int8_quant_store,
);

pub const graph_ds41_int8_h256_rf_quant: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "ds41_int8_h256_rf_quant",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .tile_2d,
                .supported_tiles = &TILE_DS41,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                    .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
                    .{ .name = "floor_s", .spec = .scalar_f32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 32,
                .cpp_symbol = "Ds41Int8H256RfQuantCore",
                .cpp_header = "ds41/int8/ds41_int8_hooks.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            48,
            refCore,
            METAL_ONLY_BACKEND,
            .{ .in = &node_ds41_int8_act_loader, .store = &node_ds41_int8_row_scale_store },
            MAP_SLOTS_DS41,
        ),
    },
};

pub const graph_ds41_int8_mla_index_quant: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "ds41_int8_mla_index_quant",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .tile_2d,
                .supported_tiles = &TILE_DS41,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "n_rows", .spec = .scalar_u32, .required = true },
                    .{ .name = "d_dim", .spec = .scalar_u32, .required = true },
                    .{ .name = "floor_s", .spec = .scalar_f32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 32,
                .cpp_symbol = "Ds41Int8MlaIndexQuantCore",
                .cpp_header = "ds41/int8/ds41_int8_hooks.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            0,
            refCore,
            METAL_ONLY_BACKEND,
            .{ .in = &node_ds41_int8_act_loader, .store = &node_ds41_int8_row_scale_store },
            MAP_SLOTS_DS41,
        ),
    },
};

// ── Derived Host Params & Graph Catalog ──────────────────────────────────────

pub const SinkhornHc4Params = params.HostParamsType(graph_ds41_sinkhorn_hc4.single);
pub const EngramLookupGateParams = params.HostParamsType(graph_ds41_engram_lookup_gate.single);
pub const DsaIndexScoreParams = params.HostParamsType(graph_ds41_dsa_index_score.single);
pub const DsaIndexTopKParams = params.HostParamsType(graph_ds41_dsa_index_topk.single);
pub const Bf16MlaAbsorbParams = params.HostParamsType(graph_ds41_bf16_mla_kv_absorb.single);
pub const Bf16Fp8Block128Params = params.HostParamsType(graph_ds41_bf16_fp8_block128_dequant.single);
pub const Int8H256RfParams = params.HostParamsType(graph_ds41_int8_h256_rf_quant.single);
pub const Int8MlaIndexQuantParams = params.HostParamsType(graph_ds41_int8_mla_index_quant.single);

pub const GRAPHS = [_]GraphEntry{
    .{ .graph = graph_ds41_sinkhorn_hc4 },
    .{ .graph = graph_ds41_engram_lookup_gate },
    .{ .graph = graph_ds41_dsa_index_score },
    .{ .graph = graph_ds41_dsa_index_topk },
    .{ .graph = graph_ds41_bf16_mla_kv_absorb },
    .{ .graph = graph_ds41_bf16_fp8_block128_dequant },
    .{ .graph = graph_ds41_int8_h256_rf_quant },
    .{ .graph = graph_ds41_int8_mla_index_quant },
};

comptime {
    @setEvalBranchQuota(200_000);
    for (GRAPHS) |entry| {
        const res = tree.validateGraph(entry.graph, .fast_lossless, .metal);
        switch (res) {
            .ok => {},
            .err => |f| @compileError("ds41 graph validation failed on " ++ f.parent ++ " -> " ++ f.child ++ ": " ++ f.reason),
        }
    }
}
