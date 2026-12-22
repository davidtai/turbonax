// SPDX-License-Identifier: Apache-2.0
//! Composable Qwen4 model-specific kernel-group DAG graphs (`turbonax-qwen4`).
//!
//! Mirrored `shared/` + `bf16/` + `int8/` split:
//! - `shared/`: `GdnChunkInplaceCore`, `HcMixCore`, `PleConvCore`
//! - `bf16/`:   `Qwen4Bf16RmsNormResidualCore` (`NaxBf16RmsNormResidualStore`), `Qwen4Bf16GdnNormGateCore`
//! - `int8/`:   `H256RotQuantCore`, `Qwen4AttnGateRotQuantCore`

const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;

pub const GraphEntry = struct {
    graph: tree.Graph,
    math_mode: []const u8 = "fast",
};

const ALL_DTYPES = [_]c.DType{ .float32, .bfloat16, .float16, .int8, .uint8, .uint32, .int32 };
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
const VT_F16: c.ValueType = .{ .dtype = .float16 };
const VT_I8: c.ValueType = .{ .dtype = .int8 };

const METAL_ONLY_BACKEND: c.BackendImpls = .{
    .metal = .{ .entry_symbol = "qs_fusion_metal", .source_file = "fusion_metal.qk.hpp" },
    .cuda = null,
    .hip = null,
    .rdna4_hsa = null,
};

const TILE_QWEN4 = [_]c.TileShape{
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

const MAP_SLOTS_BF16_F32: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILE_QWEN4,
        .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILE_QWEN4,
        .accepted_type_pairs = &.{
            .{ .in = VT_F32, .out = VT_BF16 },
            .{ .in = VT_F32, .out = VT_F16 },
            .{ .in = VT_F32, .out = VT_F32 },
            .{ .in = VT_F32, .out = VT_I8 },
            .{ .in = VT_BF16, .out = VT_BF16 },
        },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

fn refCore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("qwen4_core");
}
fn refLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("qwen4_loader");
}
fn refStore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("qwen4_store");
}

// ── Shared Qwen4 Nodes & Graphs (GDN, HC, PLE) ───────────────────────────────

pub const node_gdn_chunk_loader: tree.KernelNode = tree.KernelNode.init(
    "qwen4_gdn_chunk_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_QWEN4,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "q_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "GdnChunkLoader",
        .cpp_header = "qwen4/shared/gdn_chunk.qkh.hpp",
    },
    refLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_gdn_chunk_state_store: tree.KernelNode = tree.KernelNode.init(
    "qwen4_gdn_chunk_state_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_QWEN4,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "state_io", .spec = .{ .buffer_rw = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .stencil_state } }, .required = true },
            .{ .name = "y_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "GdnChunkStateStore",
        .cpp_header = "qwen4/shared/gdn_chunk.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_qwen4_gdn_chunk_inplace: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_gdn_chunk_inplace",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .tile_2d,
                .supported_tiles = &TILE_QWEN4,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "k_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                    .{ .name = "v_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                    .{ .name = "g_in", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
                    .{ .name = "beta_in", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
                    .{ .name = "b_cnt", .spec = .scalar_u32, .required = true },
                    .{ .name = "seq_len", .spec = .scalar_u32, .required = true },
                    .{ .name = "hk", .spec = .scalar_u32, .required = true },
                    .{ .name = "hv", .spec = .scalar_u32, .required = true },
                    .{ .name = "dk", .spec = .scalar_u32, .required = true },
                    .{ .name = "dv", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 32,
                .cpp_symbol = "GdnChunkInplaceCore",
                .cpp_header = "qwen4/shared/gdn_chunk.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            0,
            refCore,
            METAL_ONLY_BACKEND,
            .{ .in = &node_gdn_chunk_loader, .store = &node_gdn_chunk_state_store },
            MAP_SLOTS_BF16_F32,
        ),
    },
};

pub const node_hc_mix_loader: tree.KernelNode = tree.KernelNode.init(
    "qwen4_hc_mix_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_QWEN4,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "h_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "HcMixLoader",
        .cpp_header = "qwen4/shared/hc.qkh.hpp",
    },
    refLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_hc_mix_store: tree.KernelNode = tree.KernelNode.init(
    "qwen4_hc_mix_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_QWEN4,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "h_next", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "mixed_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "HcMixStore",
        .cpp_header = "qwen4/shared/hc.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_qwen4_hc_mix: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_hc_mix",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .tile_2d,
                .supported_tiles = &TILE_QWEN4,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "branch_out", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
                    .{ .name = "inj_w", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
                    .{ .name = "mix_w", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
                    .{ .name = "norm_w", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
                    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                    .{ .name = "hc", .spec = .scalar_u32, .required = true },
                    .{ .name = "hidden", .spec = .scalar_u32, .required = true },
                    .{ .name = "eps", .spec = .scalar_f32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 32,
                .cpp_symbol = "HcMixCore",
                .cpp_header = "qwen4/shared/hc.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            64,
            refCore,
            METAL_ONLY_BACKEND,
            .{ .in = &node_hc_mix_loader, .store = &node_hc_mix_store },
            MAP_SLOTS_BF16_F32,
        ),
    },
};

pub const node_ple_conv_loader: tree.KernelNode = tree.KernelNode.init(
    "qwen4_ple_conv_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_QWEN4,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "gvn_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "PleConvLoader",
        .cpp_header = "qwen4/shared/ple.qkh.hpp",
    },
    refLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_ple_conv_store: tree.KernelNode = tree.KernelNode.init(
    "qwen4_ple_conv_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_QWEN4,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "next_state", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .stencil_state } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "PleConvStore",
        .cpp_header = "qwen4/shared/ple.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_qwen4_ple_conv: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_ple_conv",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .tile_2d,
                .supported_tiles = &TILE_QWEN4,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "prev_state", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .stencil_state } }, .required = true },
                    .{ .name = "conv_w", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .col } }, .required = true },
                    .{ .name = "gv_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                    .{ .name = "stream_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                    .{ .name = "b_cnt", .spec = .scalar_u32, .required = true },
                    .{ .name = "seq_len", .spec = .scalar_u32, .required = true },
                    .{ .name = "c_tot", .spec = .scalar_u32, .required = true },
                    .{ .name = "k_size", .spec = .scalar_u32, .required = true },
                    .{ .name = "dilation", .spec = .scalar_u32, .required = true },
                    .{ .name = "has_prev", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 32,
                .cpp_symbol = "PleConvCore",
                .cpp_header = "qwen4/shared/ple.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            0,
            refCore,
            METAL_ONLY_BACKEND,
            .{ .in = &node_ple_conv_loader, .store = &node_ple_conv_store },
            MAP_SLOTS_BF16_F32,
        ),
    },
};

// ── BF16 Qwen4 Epilogue Nodes & Graphs ───────────────────────────────────────

pub const node_qwen4_bf16_act_loader: tree.KernelNode = tree.KernelNode.init(
    "qwen4_bf16_act_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_QWEN4,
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
        .cpp_symbol = "Qwen4Bf16ActLoader",
        .cpp_header = "qwen4/bf16/qwen4_bf16_epilogues.qkh.hpp",
    },
    refLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_nax_bf16_rms_norm_residual_store: tree.KernelNode = tree.KernelNode.init(
    "qwen4_bf16_rms_norm_residual_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_QWEN4,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "residual_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "norm_w", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .col } }, .required = true },
            .{ .name = "res_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "norm_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "NaxBf16RmsNormResidualStore",
        .cpp_header = "qwen4/bf16/qwen4_bf16_epilogues.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_qwen4_bf16_rms_norm_residual: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_bf16_rms_norm_residual",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .tile_2d,
                .supported_tiles = &TILE_QWEN4,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                    .{ .name = "d_dim", .spec = .scalar_u32, .required = true },
                    .{ .name = "eps", .spec = .scalar_f32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 32,
                .cpp_symbol = "Qwen4Bf16RmsNormResidualCore",
                .cpp_header = "qwen4/bf16/qwen4_bf16_epilogues.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            48,
            refCore,
            METAL_ONLY_BACKEND,
            .{ .in = &node_qwen4_bf16_act_loader, .store = &node_nax_bf16_rms_norm_residual_store },
            MAP_SLOTS_BF16_F32,
        ),
    },
};

pub const node_qwen4_bf16_gdn_loader: tree.KernelNode = tree.KernelNode.init(
    "qwen4_bf16_gdn_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_QWEN4,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "y_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "Qwen4Bf16GdnLoader",
        .cpp_header = "qwen4/bf16/qwen4_bf16_epilogues.qkh.hpp",
    },
    refLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_qwen4_bf16_gdn_store: tree.KernelNode = tree.KernelNode.init(
    "qwen4_bf16_gdn_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_QWEN4,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "y_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "Qwen4Bf16GdnStore",
        .cpp_header = "qwen4/bf16/qwen4_bf16_epilogues.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_qwen4_bf16_gdn_norm_gate: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_bf16_gdn_norm_gate",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .tile_2d,
                .supported_tiles = &TILE_QWEN4,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "z_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                    .{ .name = "norm_w", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .col } }, .required = true },
                    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                    .{ .name = "hv", .spec = .scalar_u32, .required = true },
                    .{ .name = "head_dim", .spec = .scalar_u32, .required = true },
                    .{ .name = "eps", .spec = .scalar_f32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 32,
                .cpp_symbol = "Qwen4Bf16GdnNormGateCore",
                .cpp_header = "qwen4/bf16/qwen4_bf16_epilogues.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            0,
            refCore,
            METAL_ONLY_BACKEND,
            .{ .in = &node_qwen4_bf16_gdn_loader, .store = &node_qwen4_bf16_gdn_store },
            MAP_SLOTS_BF16_F32,
        ),
    },
};

// ── Fast 8-bit Qwen4 H256 + B256F Quantizer Nodes & Graphs ───────────────────

pub const node_h256_act_loader: tree.KernelNode = tree.KernelNode.init(
    "qwen4_h256_act_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_QWEN4,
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
        .cpp_symbol = "H256ActLoader",
        .cpp_header = "qwen4/int8/qwen4_int8_epilogues.qkh.hpp",
    },
    refLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_qwen4_attn_gate_loader: tree.KernelNode = tree.KernelNode.init(
    "qwen4_attn_gate_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_QWEN4,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "attn_out", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "Qwen4AttnGateLoader",
        .cpp_header = "qwen4/int8/qwen4_int8_epilogues.qkh.hpp",
    },
    refLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_h256_b256f_quant_store: tree.KernelNode = tree.KernelNode.init(
    "qwen4_h256_b256f_quant_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_QWEN4,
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
        .cpp_symbol = "H256B256fQuantStore",
        .cpp_header = "qwen4/int8/qwen4_int8_epilogues.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_h256_b256f_scale_store: tree.KernelNode = tree.KernelNode.init(
    "qwen4_h256_b256f_scale_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_QWEN4,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "s_out", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
        },
        .needs_context = ROW_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "H256B256fScaleStore",
        .cpp_header = "qwen4/int8/qwen4_int8_epilogues.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    &node_h256_b256f_quant_store,
);

pub const graph_qwen4_int8_h256_rot_quant: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_int8_h256_rot_quant",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .tile_2d,
                .supported_tiles = &TILE_QWEN4,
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
                .cpp_symbol = "Fwht256BlockCore",
                .cpp_header = "qwen4/int8/qwen4_int8_epilogues.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            0,
            refCore,
            METAL_ONLY_BACKEND,
            .{ .in = &node_h256_act_loader, .store = &node_h256_b256f_scale_store },
            MAP_SLOTS_BF16_F32,
        ),
    },
};

pub const graph_qwen4_int8_attn_gate_rot_quant: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_int8_attn_gate_rot_quant",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .tile_2d,
                .supported_tiles = &TILE_QWEN4,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "gate_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                    .{ .name = "h_cnt", .spec = .scalar_u32, .required = true },
                    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                    .{ .name = "floor_s", .spec = .scalar_f32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 32,
                .cpp_symbol = "Fwht256BlockCore",
                .cpp_header = "qwen4/int8/qwen4_int8_epilogues.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            0,
            refCore,
            METAL_ONLY_BACKEND,
            .{ .in = &node_qwen4_attn_gate_loader, .store = &node_h256_b256f_scale_store },
            MAP_SLOTS_BF16_F32,
        ),
    },
};

pub const node_qwen4_strided_attn_gate_loader: tree.KernelNode = tree.KernelNode.init(
    "qwen4_strided_attn_gate_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_QWEN4,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "attn_out", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "q_proj", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "Qwen4StridedAttnGateLoader",
        .cpp_header = "qwen4/int8/qwen4_int8_epilogues.qkh.hpp",
    },
    refLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_fwht256_store_bf16: tree.KernelNode = tree.KernelNode.init(
    "qwen4_fwht256_store_bf16",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_QWEN4,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_rot_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "Fwht256StoreBf16",
        .cpp_header = "qwen4/int8/qwen4_int8_epilogues.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_fwht256_store_f16: tree.KernelNode = tree.KernelNode.init(
    "qwen4_fwht256_store_f16",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_QWEN4,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_rot_out", .spec = .{ .buffer_wo = .{ .value_type = VT_F16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "Fwht256StoreF16",
        .cpp_header = "qwen4/int8/qwen4_int8_epilogues.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_fwht256_store_f32: tree.KernelNode = tree.KernelNode.init(
    "qwen4_fwht256_store_f32",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_QWEN4,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_rot_out", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "Fwht256StoreF32",
        .cpp_header = "qwen4/int8/qwen4_int8_epilogues.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

fn makeAttnGateMulRotGraph(comptime id: []const u8, comptime store_node: *const tree.KernelNode) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .tile_2d,
                    .supported_tiles = &TILE_QWEN4,
                    .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        .{ .name = "h_cnt", .spec = .scalar_u32, .required = true },
                        .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                        .{ .name = "q_stride", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 32,
                    .cpp_symbol = "Fwht256BlockCore",
                    .cpp_header = "qwen4/int8/qwen4_int8_epilogues.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                0,
                refCore,
                METAL_ONLY_BACKEND,
                .{ .in = &node_qwen4_strided_attn_gate_loader, .store = store_node },
                MAP_SLOTS_BF16_F32,
            ),
        },
    };
}

pub const graph_qwen4_int8_attn_gate_mul_rot_bf16: tree.Graph = makeAttnGateMulRotGraph(
    "qwen4_int8_attn_gate_mul_rot_bf16",
    &node_fwht256_store_bf16,
);

pub const graph_qwen4_int8_attn_gate_mul_rot_f16: tree.Graph = makeAttnGateMulRotGraph(
    "qwen4_int8_attn_gate_mul_rot_f16",
    &node_fwht256_store_f16,
);

pub const graph_qwen4_int8_attn_gate_mul_rot_f32: tree.Graph = makeAttnGateMulRotGraph(
    "qwen4_int8_attn_gate_mul_rot_f32",
    &node_fwht256_store_f32,
);

// EPI_MODE == 4: strided q_proj attnGateMulQuantPrefill on shared Fwht256BlockCore (0 new core code)
pub const graph_qwen4_int8_strided_attn_gate_quant: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_int8_strided_attn_gate_quant",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .tile_2d,
                .supported_tiles = &TILE_QWEN4,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "h_cnt", .spec = .scalar_u32, .required = true },
                    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                    .{ .name = "q_stride", .spec = .scalar_u32, .required = true },
                    .{ .name = "floor_s", .spec = .scalar_f32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 32,
                .cpp_symbol = "Fwht256BlockCore",
                .cpp_header = "qwen4/int8/qwen4_int8_epilogues.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            0,
            refCore,
            METAL_ONLY_BACKEND,
            .{ .in = &node_qwen4_strided_attn_gate_loader, .store = &node_h256_b256f_scale_store },
            MAP_SLOTS_BF16_F32,
        ),
    },
};

// EPI_MODE == 1 (bf16/f16) & EPI_MODE == 3 (B256F quant): GDN per-head RMSNorm(128) * nw * sigmoid(z) -> FWHT-256
pub const node_qwen4_gdn_head128_loader: tree.KernelNode = tree.KernelNode.init(
    "qwen4_gdn_head128_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_QWEN4,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "y_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "z_buf", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "norm_w", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "Qwen4GdnHead128Loader",
        .cpp_header = "qwen4/int8/qwen4_int8_epilogues.qkh.hpp",
    },
    refLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

fn makeGdnNormGateRotGraph(comptime id: []const u8, comptime store_node: *const tree.KernelNode) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .tile_2d,
                    .supported_tiles = &TILE_QWEN4,
                    .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        .{ .name = "hv", .spec = .scalar_u32, .required = true },
                        .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                        .{ .name = "z_stride", .spec = .scalar_u32, .required = true },
                        .{ .name = "z_off", .spec = .scalar_u32, .required = true },
                        .{ .name = "eps_bits", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 32,
                    .cpp_symbol = "Fwht256BlockCore",
                    .cpp_header = "qwen4/int8/qwen4_int8_epilogues.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                0,
                refCore,
                METAL_ONLY_BACKEND,
                .{ .in = &node_qwen4_gdn_head128_loader, .store = store_node },
                MAP_SLOTS_BF16_F32,
            ),
        },
    };
}

pub const graph_qwen4_int8_gdn_norm_gate_rot_bf16: tree.Graph = makeGdnNormGateRotGraph(
    "qwen4_int8_gdn_norm_gate_rot_bf16",
    &node_fwht256_store_bf16,
);

pub const graph_qwen4_int8_gdn_norm_gate_rot_f16: tree.Graph = makeGdnNormGateRotGraph(
    "qwen4_int8_gdn_norm_gate_rot_f16",
    &node_fwht256_store_f16,
);

pub const graph_qwen4_int8_gdn_norm_gate_quant: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_int8_gdn_norm_gate_quant",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .tile_2d,
                .supported_tiles = &TILE_QWEN4,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "hv", .spec = .scalar_u32, .required = true },
                    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                    .{ .name = "z_stride", .spec = .scalar_u32, .required = true },
                    .{ .name = "z_off", .spec = .scalar_u32, .required = true },
                    .{ .name = "eps_bits", .spec = .scalar_u32, .required = true },
                    .{ .name = "floor_s", .spec = .scalar_f32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 32,
                .cpp_symbol = "Fwht256BlockCore",
                .cpp_header = "qwen4/int8/qwen4_int8_epilogues.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            0,
            refCore,
            METAL_ONLY_BACKEND,
            .{ .in = &node_qwen4_gdn_head128_loader, .store = &node_h256_b256f_scale_store },
            MAP_SLOTS_BF16_F32,
        ),
    },
};

// EPI_MODE == 9: fused RMSNorm(norm_dim) + per-row_dim H=256 FWHT rotation (bf16 & f16)
pub const node_qwen4_rms_norm_rot_loader: tree.KernelNode = tree.KernelNode.init(
    "qwen4_rms_norm_rot_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_QWEN4,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "norm_w", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "Qwen4RmsNormRotLoader",
        .cpp_header = "qwen4/int8/qwen4_int8_epilogues.qkh.hpp",
    },
    refLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

fn makeRmsNormRotGraph(comptime id: []const u8, comptime store_node: *const tree.KernelNode) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .tile_2d,
                    .supported_tiles = &TILE_QWEN4,
                    .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                        .{ .name = "norm_dim", .spec = .scalar_u32, .required = true },
                        .{ .name = "row_dim", .spec = .scalar_u32, .required = true },
                        .{ .name = "eps_bits", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 32,
                    .cpp_symbol = "RmsNormFwht256Core",
                    .cpp_header = "qwen4/int8/qwen4_int8_epilogues.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                144,
                refCore,
                METAL_ONLY_BACKEND,
                .{ .in = &node_qwen4_rms_norm_rot_loader, .store = store_node },
                MAP_SLOTS_BF16_F32,
            ),
        },
    };
}

pub const graph_qwen4_int8_rms_norm_rot_bf16: tree.Graph = makeRmsNormRotGraph(
    "qwen4_int8_rms_norm_rot_bf16",
    &node_fwht256_store_bf16,
);

pub const graph_qwen4_int8_rms_norm_rot_f16: tree.Graph = makeRmsNormRotGraph(
    "qwen4_int8_rms_norm_rot_f16",
    &node_fwht256_store_f16,
);

// HINT8_STEP == 1: pure H=256 FWHT rotation -> BF16 / F16 (0 new C++ core code: composes
// `H256ActLoader` + `Fwht256Store{Bf16,F16}` directly onto `Fwht256BlockCore`).
fn makeH256RotGraph(comptime id: []const u8, comptime store_node: *const tree.KernelNode) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .tile_2d,
                    .supported_tiles = &TILE_QWEN4,
                    .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                        .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 32,
                    .cpp_symbol = "Fwht256BlockCore",
                    .cpp_header = "qwen4/int8/qwen4_int8_epilogues.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                0,
                refCore,
                METAL_ONLY_BACKEND,
                .{ .in = &node_h256_act_loader, .store = store_node },
                MAP_SLOTS_BF16_F32,
            ),
        },
    };
}

pub const graph_qwen4_int8_h256_rot_bf16: tree.Graph = makeH256RotGraph(
    "qwen4_int8_h256_rot_bf16",
    &node_fwht256_store_bf16,
);

pub const graph_qwen4_int8_h256_rot_f16: tree.Graph = makeH256RotGraph(
    "qwen4_int8_h256_rot_f16",
    &node_fwht256_store_f16,
);

// ── Derived Host Params & Graph Catalog ──────────────────────────────────────

pub const GdnChunkParams = params.HostParamsType(graph_qwen4_gdn_chunk_inplace.single);
pub const HcMixParams = params.HostParamsType(graph_qwen4_hc_mix.single);
pub const PleConvParams = params.HostParamsType(graph_qwen4_ple_conv.single);
pub const Bf16RmsNormResidualParams = params.HostParamsType(graph_qwen4_bf16_rms_norm_residual.single);
pub const Bf16GdnNormGateParams = params.HostParamsType(graph_qwen4_bf16_gdn_norm_gate.single);
pub const H256RotQuantParams = params.HostParamsType(graph_qwen4_int8_h256_rot_quant.single);
pub const AttnGateRotQuantParams = params.HostParamsType(graph_qwen4_int8_attn_gate_rot_quant.single);
pub const AttnGateMulRotParams = params.HostParamsType(graph_qwen4_int8_attn_gate_mul_rot_bf16.single);
pub const StridedAttnGateQuantParams = params.HostParamsType(graph_qwen4_int8_strided_attn_gate_quant.single);
pub const GdnNormGateRotParams = params.HostParamsType(graph_qwen4_int8_gdn_norm_gate_rot_bf16.single);
pub const GdnNormGateQuantParams = params.HostParamsType(graph_qwen4_int8_gdn_norm_gate_quant.single);
pub const RmsNormRotParams = params.HostParamsType(graph_qwen4_int8_rms_norm_rot_bf16.single);
pub const H256RotParams = params.HostParamsType(graph_qwen4_int8_h256_rot_bf16.single);

pub const GRAPHS = [_]GraphEntry{
    .{ .graph = graph_qwen4_gdn_chunk_inplace },
    .{ .graph = graph_qwen4_hc_mix },
    .{ .graph = graph_qwen4_ple_conv },
    .{ .graph = graph_qwen4_bf16_rms_norm_residual },
    .{ .graph = graph_qwen4_bf16_gdn_norm_gate },
    .{ .graph = graph_qwen4_int8_h256_rot_quant },
    .{ .graph = graph_qwen4_int8_attn_gate_rot_quant },
    .{ .graph = graph_qwen4_int8_attn_gate_mul_rot_bf16, .math_mode = "mlx_safe" },
    .{ .graph = graph_qwen4_int8_attn_gate_mul_rot_f16, .math_mode = "mlx_safe" },
    .{ .graph = graph_qwen4_int8_attn_gate_mul_rot_f32, .math_mode = "mlx_safe" },
    .{ .graph = graph_qwen4_int8_strided_attn_gate_quant, .math_mode = "mlx_safe" },
    .{ .graph = graph_qwen4_int8_gdn_norm_gate_rot_bf16, .math_mode = "mlx_safe" },
    .{ .graph = graph_qwen4_int8_gdn_norm_gate_rot_f16, .math_mode = "mlx_safe" },
    .{ .graph = graph_qwen4_int8_gdn_norm_gate_quant, .math_mode = "mlx_safe" },
    .{ .graph = graph_qwen4_int8_rms_norm_rot_bf16, .math_mode = "mlx_safe" },
    .{ .graph = graph_qwen4_int8_rms_norm_rot_f16, .math_mode = "mlx_safe" },
    .{ .graph = graph_qwen4_int8_h256_rot_bf16, .math_mode = "mlx_safe" },
    .{ .graph = graph_qwen4_int8_h256_rot_f16, .math_mode = "mlx_safe" },
};

comptime {
    @setEvalBranchQuota(200_000);
    for (GRAPHS) |entry| {
        const res = tree.validateGraph(entry.graph, .fast_lossless, .metal);
        switch (res) {
            .ok => {},
            .err => |f| @compileError("qwen4 graph validation failed on " ++ f.parent ++ " -> " ++ f.child ++ ": " ++ f.reason),
        }
    }
}
