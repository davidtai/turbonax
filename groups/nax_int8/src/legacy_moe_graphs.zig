// SPDX-License-Identifier: Apache-2.0
//! Composable KGDAG graph definitions for the 6 legacy MoE plugin rows (`Package D`):
//!   - `nax_int8_moe_add_shared_gate_bf16`             (`L366`, `FUSED_MOE_MODE == 14`)
//!   - `nax_int8_moe_coop_stage1_pre_b256`             (`L367`, `FUSED_MOE_MODE == 20`)
//!   - `nax_int8_moe_gather_x_i8`                      (`L368`, `FUSED_MOE_MODE == 19`)
//!   - `nax_int8_moe_swiglu_quant_bf16`                (`L370`, `FUSED_MOE_MODE == 3`)
//!   - `nax_int8_hint4l_moe_regdirect_s1_swiglu_bf16`  (`L277`, `HINT4_MOE_MODE == 36`)
//!   - `nax_int8_hint4l_moe_regdirect_s2_sorted_bf16`  (`L278`, `HINT4_MOE_MODE == 37`)

const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;

const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_I8: c.ValueType = .{ .dtype = .int8 };
const VT_U8: c.ValueType = .{ .dtype = .uint8 };
const VT_U32: c.ValueType = .{ .dtype = .uint32 };
const VT_U64: c.ValueType = .{ .dtype = .uint64 };
const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };

const ALL_DTYPES = [_]c.DType{ .float32, .bfloat16, .int8, .uint8, .uint32, .uint64 };
const ALL_QUANTS = [_]c.QuantFormat{.bf16};
const ALL_VT: c.ValueTypeSet = .{ .dtypes = &ALL_DTYPES, .quants = &ALL_QUANTS };
const ALL_ADDR: c.AddrSpaceSet = .{ .device_global = true, .constant = true, .threadgroup = false };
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

const ROOT_CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = ALL_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS,
    .max_buffers = 16,
};

const METAL_ONLY: c.BackendImpls = .{
    .metal = .{ .entry_symbol = "qs_fusion_metal", .source_file = "fusion_metal.qk.hpp" },
    .cuda = null,
    .hip = null,
    .rdna4_hsa = null,
};

const TILES = [_]c.TileShape{
    .{ .m = 1, .n = 256, .k = 256 },
};

const COL_CTX: c.ContextMask = .{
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

const FULL_CTX: c.ContextMask = .{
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

const ALL_TYPE_PAIRS = [_]c.TypePair{
    .{ .in = VT_BF16, .out = VT_BF16 },
    .{ .in = VT_BF16, .out = VT_F32 },
    .{ .in = VT_F32, .out = VT_F32 },
    .{ .in = VT_F32, .out = VT_BF16 },
    .{ .in = VT_F32, .out = VT_I8 },
    .{ .in = VT_I8, .out = VT_I8 },
    .{ .in = VT_I8, .out = VT_BF16 },
};

const MAP_SLOTS: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES,
        .accepted_type_pairs = &ALL_TYPE_PAIRS,
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CTX,
        .operand_constraints = ROOT_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES,
        .accepted_type_pairs = &ALL_TYPE_PAIRS,
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CTX,
        .operand_constraints = ROOT_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

fn bufRo(comptime name: []const u8, comptime vt: c.ValueType) c.OperandDecl {
    return .{
        .name = name,
        .spec = .{ .buffer_ro = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .element } },
        .required = true,
    };
}

fn bufWo(comptime name: []const u8, comptime vt: c.ValueType) c.OperandDecl {
    return .{
        .name = name,
        .spec = .{ .buffer_wo = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .element } },
        .required = true,
    };
}

fn makeRef(comptime tag: []const u8) *const fn (*tree.CpuRefContext) anyerror!void {
    return struct {
        fn run(ctx: *tree.CpuRefContext) anyerror!void {
            try ctx.record(tag);
        }
    }.run;
}

// ── 1. MoeAddSharedGateCore (L366) ──────────────────────────────────────────

pub const node_moe_add_shared_gate_loader: tree.KernelNode = tree.KernelNode.init(
    "moe_add_shared_gate_f32_bf16_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufRo("routed", VT_F32),
            bufRo("shared", VT_BF16),
            bufRo("gate", VT_BF16),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "MoeAddSharedGateF32Bf16Loader",
        .cpp_header = "nax_int8/moe_add_shared_gate_core.qkh.hpp",
    },
    makeRef("moe_add_shared_gate_loader"),
    METAL_ONLY,
    null,
    null,
);

pub const node_moe_add_shared_gate_store: tree.KernelNode = tree.KernelNode.init(
    "moe_add_shared_gate_bf16_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufWo("out", VT_BF16),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "MoeAddSharedGateBf16Store",
        .cpp_header = "nax_int8/moe_add_shared_gate_core.qkh.hpp",
    },
    makeRef("moe_add_shared_gate_store"),
    METAL_ONLY,
    null,
    null,
);

pub const graph_nax_int8_moe_add_shared_gate_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "nax_int8_moe_add_shared_gate_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES,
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
                .cpp_symbol = "MoeAddSharedGateCore",
                .cpp_header = "nax_int8/moe_add_shared_gate_core.qkh.hpp",
            },
            ROOT_CONSTRAINTS,
            0,
            makeRef("moe_add_shared_gate_core"),
            METAL_ONLY,
            .{ .in = &node_moe_add_shared_gate_loader, .store = &node_moe_add_shared_gate_store },
            MAP_SLOTS,
        ),
    },
};

// ── 2. MoeGatherXCore (L368) ────────────────────────────────────────────────

pub const node_moe_gather_x_loader: tree.KernelNode = tree.KernelNode.init(
    "moe_gather_x_i8_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES,
        .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufRo("xq", VT_I8),
            bufRo("xs", VT_F32),
            bufRo("rmap", VT_U32),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "MoeGatherXI8Loader",
        .cpp_header = "nax_int8/moe_gather_x_core.qkh.hpp",
    },
    makeRef("moe_gather_x_loader"),
    METAL_ONLY,
    null,
    null,
);

pub const node_moe_gather_x_store: tree.KernelNode = tree.KernelNode.init(
    "moe_gather_x_i8_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES,
        .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufWo("xq_s", VT_I8),
            bufWo("xs_s", VT_F32),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "MoeGatherXI8Store",
        .cpp_header = "nax_int8/moe_gather_x_core.qkh.hpp",
    },
    makeRef("moe_gather_x_store"),
    METAL_ONLY,
    null,
    null,
);

pub const graph_nax_int8_moe_gather_x_i8: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "nax_int8_moe_gather_x_i8",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES,
                .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "total_pairs", .spec = .scalar_u32, .required = true },
                    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 256,
                .cpp_symbol = "MoeGatherXCore",
                .cpp_header = "nax_int8/moe_gather_x_core.qkh.hpp",
            },
            ROOT_CONSTRAINTS,
            32,
            makeRef("moe_gather_x_core"),
            METAL_ONLY,
            .{ .in = &node_moe_gather_x_loader, .store = &node_moe_gather_x_store },
            MAP_SLOTS,
        ),
    },
};

// ── 3. MoeSwigluQuantCore (L370) ────────────────────────────────────────────

pub const node_moe_swiglu_quant_loader: tree.KernelNode = tree.KernelNode.init(
    "moe_swiglu_quant_bf16_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufRo("y1", VT_BF16),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "MoeSwigluQuantBf16Loader",
        .cpp_header = "nax_int8/moe_swiglu_quant_core.qkh.hpp",
    },
    makeRef("moe_swiglu_quant_loader"),
    METAL_ONLY,
    null,
    null,
);

pub const node_moe_swiglu_quant_store: tree.KernelNode = tree.KernelNode.init(
    "moe_swiglu_quant_i8_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES,
        .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufWo("act_q", VT_I8),
            bufWo("act_s", VT_F32),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "MoeSwigluQuantI8Store",
        .cpp_header = "nax_int8/moe_swiglu_quant_core.qkh.hpp",
    },
    makeRef("moe_swiglu_quant_store"),
    METAL_ONLY,
    null,
    null,
);

pub const graph_nax_int8_moe_swiglu_quant_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "nax_int8_moe_swiglu_quant_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_I8 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "total_rows", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 256,
                .cpp_symbol = "MoeSwigluQuantCore",
                .cpp_header = "nax_int8/moe_swiglu_quant_core.qkh.hpp",
            },
            ROOT_CONSTRAINTS,
            0,
            makeRef("moe_swiglu_quant_core"),
            METAL_ONLY,
            .{ .in = &node_moe_swiglu_quant_loader, .store = &node_moe_swiglu_quant_store },
            MAP_SLOTS,
        ),
    },
};

// ── 4. MoeCoopStage1PreB256Core (L367) ──────────────────────────────────────

pub const node_moe_coop_s1_pre_loader: tree.KernelNode = tree.KernelNode.init(
    "moe_coop_stage1_pre_b256_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES,
        .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufRo("xq", VT_I8),
            bufRo("w_gu", VT_I8),
            bufRo("xs", VT_F32),
            bufRo("ws_gu", VT_F32),
            bufRo("tiles", VT_U32),
            bufRo("tcount", VT_U32),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "MoeCoopStage1PreB256Loader",
        .cpp_header = "nax_int8/moe_coop_stage1_pre_b256_core.qkh.hpp",
    },
    makeRef("moe_coop_s1_pre_loader"),
    METAL_ONLY,
    null,
    null,
);

pub const node_moe_coop_s1_pre_store: tree.KernelNode = tree.KernelNode.init(
    "moe_coop_stage1_pre_b256_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES,
        .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufWo("act_q", VT_I8),
            bufWo("act_s", VT_F32),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "MoeCoopStage1PreB256Store",
        .cpp_header = "nax_int8/moe_coop_stage1_pre_b256_core.qkh.hpp",
    },
    makeRef("moe_coop_s1_pre_store"),
    METAL_ONLY,
    null,
    null,
);

pub const graph_nax_int8_moe_coop_stage1_pre_b256: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "nax_int8_moe_coop_stage1_pre_b256",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES,
                .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "total_rows", .spec = .scalar_u32, .required = true },
                    .{ .name = "xs_rows", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 256,
                .cpp_symbol = "MoeCoopStage1PreB256Core",
                .cpp_header = "nax_int8/moe_coop_stage1_pre_b256_core.qkh.hpp",
            },
            ROOT_CONSTRAINTS,
            25600,
            makeRef("moe_coop_stage1_pre_b256_core"),
            METAL_ONLY,
            .{ .in = &node_moe_coop_s1_pre_loader, .store = &node_moe_coop_s1_pre_store },
            MAP_SLOTS,
        ),
    },
};

// ── 5. Hint4lMoeRegdirectS1Core (L277) ──────────────────────────────────────

pub const node_hint4l_regdirect_s1_loader: tree.KernelNode = tree.KernelNode.init(
    "hint4l_moe_regdirect_s1_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES,
        .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufRo("xq", VT_I8),
            bufRo("w_q", VT_U8),
            bufRo("w_m", VT_U64),
            bufRo("xs", VT_F32),
            bufRo("ws", VT_F32),
            bufRo("tiles", VT_U32),
            bufRo("tile_meta", VT_U32),
            bufRo("rmap", VT_U32),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "Hint4lMoeRegdirectS1Loader",
        .cpp_header = "nax_int8/hint4l_moe_regdirect_s1_core.qkh.hpp",
    },
    makeRef("hint4l_regdirect_s1_loader"),
    METAL_ONLY,
    null,
    null,
);

pub const node_hint4l_regdirect_s1_store: tree.KernelNode = tree.KernelNode.init(
    "hint4l_moe_regdirect_s1_bf16_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufWo("act_sw", VT_BF16),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "Hint4lMoeRegdirectS1Bf16Store",
        .cpp_header = "nax_int8/hint4l_moe_regdirect_s1_core.qkh.hpp",
    },
    makeRef("hint4l_regdirect_s1_store"),
    METAL_ONLY,
    null,
    null,
);

pub const graph_nax_int8_hint4l_moe_regdirect_s1_swiglu_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "nax_int8_hint4l_moe_regdirect_s1_swiglu_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES,
                .type_pairs = &.{.{ .in = VT_I8, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "xs_rows", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 256,
                .cpp_symbol = "Hint4lMoeRegdirectS1Core",
                .cpp_header = "nax_int8/hint4l_moe_regdirect_s1_core.qkh.hpp",
            },
            ROOT_CONSTRAINTS,
            0,
            makeRef("hint4l_moe_regdirect_s1_core"),
            METAL_ONLY,
            .{ .in = &node_hint4l_regdirect_s1_loader, .store = &node_hint4l_regdirect_s1_store },
            MAP_SLOTS,
        ),
    },
};

// ── 6. Hint4lMoeRegdirectS2Core (L278) ──────────────────────────────────────

pub const node_hint4l_regdirect_s2_loader: tree.KernelNode = tree.KernelNode.init(
    "hint4l_moe_regdirect_s2_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES,
        .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufRo("act_q", VT_I8),
            bufRo("w_dn_q", VT_U8),
            bufRo("w_dn_m", VT_U64),
            bufRo("act_s", VT_F32),
            bufRo("ws_dn", VT_F32),
            bufRo("tiles", VT_U32),
            bufRo("tile_meta", VT_U32),
            bufRo("sorted_pair", VT_U32),
            bufRo("scores", VT_BF16),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "Hint4lMoeRegdirectS2Loader",
        .cpp_header = "nax_int8/hint4l_moe_regdirect_s2_core.qkh.hpp",
    },
    makeRef("hint4l_regdirect_s2_loader"),
    METAL_ONLY,
    null,
    null,
);

pub const node_hint4l_regdirect_s2_store: tree.KernelNode = tree.KernelNode.init(
    "hint4l_moe_regdirect_s2_bf16_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufWo("y2_sorted", VT_BF16),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "Hint4lMoeRegdirectS2Bf16Store",
        .cpp_header = "nax_int8/hint4l_moe_regdirect_s2_core.qkh.hpp",
    },
    makeRef("hint4l_regdirect_s2_store"),
    METAL_ONLY,
    null,
    null,
);

pub const graph_nax_int8_hint4l_moe_regdirect_s2_sorted_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "nax_int8_hint4l_moe_regdirect_s2_sorted_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES,
                .type_pairs = &.{.{ .in = VT_I8, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "as_stride", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 256,
                .cpp_symbol = "Hint4lMoeRegdirectS2Core",
                .cpp_header = "nax_int8/hint4l_moe_regdirect_s2_core.qkh.hpp",
            },
            ROOT_CONSTRAINTS,
            0,
            makeRef("hint4l_moe_regdirect_s2_core"),
            METAL_ONLY,
            .{ .in = &node_hint4l_regdirect_s2_loader, .store = &node_hint4l_regdirect_s2_store },
            MAP_SLOTS,
        ),
    },
};

// ── 7. Hint4v2S16D16MoeRegdirectS1 & S2 (decoder slots on L277/L278 cores) ──

pub const node_hint4v2_s16d16_regdirect_s1_loader: tree.KernelNode = tree.KernelNode.init(
    "hint4v2_s16d16_moe_regdirect_s1_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES,
        .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufRo("xq", VT_I8),
            bufRo("w_q", VT_U8),
            bufRo("w_m", VT_U8),
            bufRo("xs", VT_F32),
            bufRo("ws", VT_F32),
            bufRo("tiles", VT_U32),
            bufRo("tile_meta", VT_U32),
            bufRo("rmap", VT_U32),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "Hint4v2S16D16MoeRegdirectS1Loader",
        .cpp_header = "nax_int8/hint4l_moe_regdirect_s1_core.qkh.hpp",
    },
    makeRef("hint4v2_s16d16_regdirect_s1_loader"),
    METAL_ONLY,
    null,
    null,
);

pub const graph_nax_int8_hint4v2_s16d16_moe_regdirect_s1_swiglu_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "nax_int8_hint4v2_s16d16_moe_regdirect_s1_swiglu_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES,
                .type_pairs = &.{.{ .in = VT_I8, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "xs_rows", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 256,
                .cpp_symbol = "Hint4lMoeRegdirectS1Core",
                .cpp_header = "nax_int8/hint4l_moe_regdirect_s1_core.qkh.hpp",
            },
            ROOT_CONSTRAINTS,
            0,
            makeRef("hint4l_moe_regdirect_s1_core"),
            METAL_ONLY,
            .{ .in = &node_hint4v2_s16d16_regdirect_s1_loader, .store = &node_hint4l_regdirect_s1_store },
            MAP_SLOTS,
        ),
    },
};

pub const node_hint4v2_s16d16_regdirect_s2_loader: tree.KernelNode = tree.KernelNode.init(
    "hint4v2_s16d16_moe_regdirect_s2_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES,
        .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufRo("act_q", VT_I8),
            bufRo("w_dn_q", VT_U8),
            bufRo("w_dn_m", VT_U8),
            bufRo("act_s", VT_F32),
            bufRo("ws_dn", VT_F32),
            bufRo("tiles", VT_U32),
            bufRo("tile_meta", VT_U32),
            bufRo("sorted_pair", VT_U32),
            bufRo("scores", VT_BF16),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "Hint4v2S16D16MoeRegdirectS2Loader",
        .cpp_header = "nax_int8/hint4l_moe_regdirect_s2_core.qkh.hpp",
    },
    makeRef("hint4v2_s16d16_regdirect_s2_loader"),
    METAL_ONLY,
    null,
    null,
);

pub const graph_nax_int8_hint4v2_s16d16_moe_regdirect_s2_sorted_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "nax_int8_hint4v2_s16d16_moe_regdirect_s2_sorted_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES,
                .type_pairs = &.{.{ .in = VT_I8, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "as_stride", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 256,
                .cpp_symbol = "Hint4lMoeRegdirectS2Core",
                .cpp_header = "nax_int8/hint4l_moe_regdirect_s2_core.qkh.hpp",
            },
            ROOT_CONSTRAINTS,
            0,
            makeRef("hint4l_moe_regdirect_s2_core"),
            METAL_ONLY,
            .{ .in = &node_hint4v2_s16d16_regdirect_s2_loader, .store = &node_hint4l_regdirect_s2_store },
            MAP_SLOTS,
        ),
    },
};

// ── 8. HINT5v2 / HINT6v2 / HINT3v2 / HINT2v2 `b256-plane` RegDirect S1 & S2 ─

fn makeHintV2RegdirectS1Loader(
    comptime node_name: []const u8,
    comptime cpp_symbol: []const u8,
) tree.KernelNode {
    return tree.KernelNode.init(
        node_name,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES,
            .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                bufRo("xq", VT_I8),
                bufRo("w_q", VT_U8),
                bufRo("w_m", VT_U8),
                bufRo("xs", VT_F32),
                bufRo("ws", VT_F32),
                bufRo("tiles", VT_U32),
                bufRo("tile_meta", VT_U32),
                bufRo("rmap", VT_U32),
            },
            .needs_context = COL_CTX,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 256,
            .cpp_symbol = cpp_symbol,
            .cpp_header = "nax_int8/hint4l_moe_regdirect_s1_core.qkh.hpp",
        },
        makeRef(node_name),
        METAL_ONLY,
        null,
        null,
    );
}

fn makeHintV2RegdirectS1Graph(
    comptime graph_id: []const u8,
    comptime loader: *const tree.KernelNode,
) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                graph_id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILES,
                    .type_pairs = &.{.{ .in = VT_I8, .out = VT_BF16 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        .{ .name = "xs_rows", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 256,
                    .cpp_symbol = "Hint4lMoeRegdirectS1Core",
                    .cpp_header = "nax_int8/hint4l_moe_regdirect_s1_core.qkh.hpp",
                },
                ROOT_CONSTRAINTS,
                0,
                makeRef("hint4l_moe_regdirect_s1_core"),
                METAL_ONLY,
                .{ .in = loader, .store = &node_hint4l_regdirect_s1_store },
                MAP_SLOTS,
            ),
        },
    };
}

fn makeHintV2RegdirectS2Loader(
    comptime node_name: []const u8,
    comptime cpp_symbol: []const u8,
) tree.KernelNode {
    return tree.KernelNode.init(
        node_name,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES,
            .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                bufRo("act_q", VT_I8),
                bufRo("w_dn_q", VT_U8),
                bufRo("w_dn_m", VT_U8),
                bufRo("act_s", VT_F32),
                bufRo("ws_dn", VT_F32),
                bufRo("tiles", VT_U32),
                bufRo("tile_meta", VT_U32),
                bufRo("sorted_pair", VT_U32),
                bufRo("scores", VT_BF16),
            },
            .needs_context = COL_CTX,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 256,
            .cpp_symbol = cpp_symbol,
            .cpp_header = "nax_int8/hint4l_moe_regdirect_s2_core.qkh.hpp",
        },
        makeRef(node_name),
        METAL_ONLY,
        null,
        null,
    );
}

fn makeHintV2RegdirectS2Graph(
    comptime graph_id: []const u8,
    comptime loader: *const tree.KernelNode,
) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                graph_id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILES,
                    .type_pairs = &.{.{ .in = VT_I8, .out = VT_BF16 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        .{ .name = "as_stride", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 256,
                    .cpp_symbol = "Hint4lMoeRegdirectS2Core",
                    .cpp_header = "nax_int8/hint4l_moe_regdirect_s2_core.qkh.hpp",
                },
                ROOT_CONSTRAINTS,
                0,
                makeRef("hint4l_moe_regdirect_s2_core"),
                METAL_ONLY,
                .{ .in = loader, .store = &node_hint4l_regdirect_s2_store },
                MAP_SLOTS,
            ),
        },
    };
}

pub const node_hint5v2_s16d16_regdirect_s1_loader = makeHintV2RegdirectS1Loader("hint5v2_s16d16_moe_regdirect_s1_loader", "Hint5v2S16D16MoeRegdirectS1Loader");
pub const node_hint5v2_s16d16_regdirect_s2_loader = makeHintV2RegdirectS2Loader("hint5v2_s16d16_moe_regdirect_s2_loader", "Hint5v2S16D16MoeRegdirectS2Loader");
pub const graph_nax_int8_hint5v2_s16d16_moe_regdirect_s1_swiglu_bf16 = makeHintV2RegdirectS1Graph("nax_int8_hint5v2_s16d16_moe_regdirect_s1_swiglu_bf16", &node_hint5v2_s16d16_regdirect_s1_loader);
pub const graph_nax_int8_hint5v2_s16d16_moe_regdirect_s2_sorted_bf16 = makeHintV2RegdirectS2Graph("nax_int8_hint5v2_s16d16_moe_regdirect_s2_sorted_bf16", &node_hint5v2_s16d16_regdirect_s2_loader);

pub const node_hint6v2_s16d16_regdirect_s1_loader = makeHintV2RegdirectS1Loader("hint6v2_s16d16_moe_regdirect_s1_loader", "Hint6v2S16D16MoeRegdirectS1Loader");
pub const node_hint6v2_s16d16_regdirect_s2_loader = makeHintV2RegdirectS2Loader("hint6v2_s16d16_moe_regdirect_s2_loader", "Hint6v2S16D16MoeRegdirectS2Loader");
pub const graph_nax_int8_hint6v2_s16d16_moe_regdirect_s1_swiglu_bf16 = makeHintV2RegdirectS1Graph("nax_int8_hint6v2_s16d16_moe_regdirect_s1_swiglu_bf16", &node_hint6v2_s16d16_regdirect_s1_loader);
pub const graph_nax_int8_hint6v2_s16d16_moe_regdirect_s2_sorted_bf16 = makeHintV2RegdirectS2Graph("nax_int8_hint6v2_s16d16_moe_regdirect_s2_sorted_bf16", &node_hint6v2_s16d16_regdirect_s2_loader);

pub const node_hint3v2_s16d16_regdirect_s1_loader = makeHintV2RegdirectS1Loader("hint3v2_s16d16_moe_regdirect_s1_loader", "Hint3v2S16D16MoeRegdirectS1Loader");
pub const node_hint3v2_s16d16_regdirect_s2_loader = makeHintV2RegdirectS2Loader("hint3v2_s16d16_moe_regdirect_s2_loader", "Hint3v2S16D16MoeRegdirectS2Loader");
pub const graph_nax_int8_hint3v2_s16d16_moe_regdirect_s1_swiglu_bf16 = makeHintV2RegdirectS1Graph("nax_int8_hint3v2_s16d16_moe_regdirect_s1_swiglu_bf16", &node_hint3v2_s16d16_regdirect_s1_loader);
pub const graph_nax_int8_hint3v2_s16d16_moe_regdirect_s2_sorted_bf16 = makeHintV2RegdirectS2Graph("nax_int8_hint3v2_s16d16_moe_regdirect_s2_sorted_bf16", &node_hint3v2_s16d16_regdirect_s2_loader);

pub const node_hint2v2_g8m5_regdirect_s1_loader = makeHintV2RegdirectS1Loader("hint2v2_g8m5_moe_regdirect_s1_loader", "Hint2v2G8M5MoeRegdirectS1Loader");
pub const node_hint2v2_g8m5_regdirect_s2_loader = makeHintV2RegdirectS2Loader("hint2v2_g8m5_moe_regdirect_s2_loader", "Hint2v2G8M5MoeRegdirectS2Loader");
pub const graph_nax_int8_hint2v2_g8m5_moe_regdirect_s1_swiglu_bf16 = makeHintV2RegdirectS1Graph("nax_int8_hint2v2_g8m5_moe_regdirect_s1_swiglu_bf16", &node_hint2v2_g8m5_regdirect_s1_loader);
pub const graph_nax_int8_hint2v2_g8m5_moe_regdirect_s2_sorted_bf16 = makeHintV2RegdirectS2Graph("nax_int8_hint2v2_g8m5_moe_regdirect_s2_sorted_bf16", &node_hint2v2_g8m5_regdirect_s2_loader);

pub const GraphEntry = struct {
    graph: tree.Graph,
    served_base_name: ?[]const u8 = null,
    unserved_math_mode: ?[]const u8 = null,
};

pub const GRAPHS = [_]GraphEntry{
    .{ .graph = graph_nax_int8_moe_add_shared_gate_bf16, .served_base_name = "hint8_moe_add_shared_gate" },
    .{ .graph = graph_nax_int8_moe_gather_x_i8, .served_base_name = "hint8_moe_gather_x" },
    .{ .graph = graph_nax_int8_moe_swiglu_quant_bf16, .served_base_name = "hint8_moe_swiglu_quant" },
    .{ .graph = graph_nax_int8_moe_coop_stage1_pre_b256, .served_base_name = "hint8_moe_coop_stage1_pre_b256" },
    .{ .graph = graph_nax_int8_hint4l_moe_regdirect_s1_swiglu_bf16, .served_base_name = "hint4l_moe_regdirect_s1_swiglu" },
    .{ .graph = graph_nax_int8_hint4l_moe_regdirect_s2_sorted_bf16, .served_base_name = "hint4l_moe_regdirect_s2_sorted" },
    .{ .graph = graph_nax_int8_hint4v2_s16d16_moe_regdirect_s1_swiglu_bf16, .served_base_name = null, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_hint4v2_s16d16_moe_regdirect_s2_sorted_bf16, .served_base_name = null, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_hint5v2_s16d16_moe_regdirect_s1_swiglu_bf16, .served_base_name = null, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_hint5v2_s16d16_moe_regdirect_s2_sorted_bf16, .served_base_name = null, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_hint6v2_s16d16_moe_regdirect_s1_swiglu_bf16, .served_base_name = null, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_hint6v2_s16d16_moe_regdirect_s2_sorted_bf16, .served_base_name = null, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_hint3v2_s16d16_moe_regdirect_s1_swiglu_bf16, .served_base_name = null, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_hint3v2_s16d16_moe_regdirect_s2_sorted_bf16, .served_base_name = null, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_hint2v2_g8m5_moe_regdirect_s1_swiglu_bf16, .served_base_name = null, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_hint2v2_g8m5_moe_regdirect_s2_sorted_bf16, .served_base_name = null, .unserved_math_mode = "mlx_safe" },
};

pub const MoeAddSharedGateParams = params.HostParamsType(graph_nax_int8_moe_add_shared_gate_bf16.single);
pub const MoeGatherXParams = params.HostParamsType(graph_nax_int8_moe_gather_x_i8.single);
pub const MoeSwigluQuantParams = params.HostParamsType(graph_nax_int8_moe_swiglu_quant_bf16.single);
pub const MoeCoopStage1PreB256Params = params.HostParamsType(graph_nax_int8_moe_coop_stage1_pre_b256.single);
pub const Hint4lMoeRegdirectS1Params = params.HostParamsType(graph_nax_int8_hint4l_moe_regdirect_s1_swiglu_bf16.single);
pub const Hint4lMoeRegdirectS2Params = params.HostParamsType(graph_nax_int8_hint4l_moe_regdirect_s2_sorted_bf16.single);
pub const Hint4v2MoeRegdirectS1Params = params.HostParamsType(graph_nax_int8_hint4v2_s16d16_moe_regdirect_s1_swiglu_bf16.single);
pub const Hint4v2MoeRegdirectS2Params = params.HostParamsType(graph_nax_int8_hint4v2_s16d16_moe_regdirect_s2_sorted_bf16.single);
pub const Hint5v2MoeRegdirectS1Params = params.HostParamsType(graph_nax_int8_hint5v2_s16d16_moe_regdirect_s1_swiglu_bf16.single);
pub const Hint5v2MoeRegdirectS2Params = params.HostParamsType(graph_nax_int8_hint5v2_s16d16_moe_regdirect_s2_sorted_bf16.single);
pub const Hint6v2MoeRegdirectS1Params = params.HostParamsType(graph_nax_int8_hint6v2_s16d16_moe_regdirect_s1_swiglu_bf16.single);
pub const Hint6v2MoeRegdirectS2Params = params.HostParamsType(graph_nax_int8_hint6v2_s16d16_moe_regdirect_s2_sorted_bf16.single);
pub const Hint3v2MoeRegdirectS1Params = params.HostParamsType(graph_nax_int8_hint3v2_s16d16_moe_regdirect_s1_swiglu_bf16.single);
pub const Hint3v2MoeRegdirectS2Params = params.HostParamsType(graph_nax_int8_hint3v2_s16d16_moe_regdirect_s2_sorted_bf16.single);
pub const Hint2v2MoeRegdirectS1Params = params.HostParamsType(graph_nax_int8_hint2v2_g8m5_moe_regdirect_s1_swiglu_bf16.single);
pub const Hint2v2MoeRegdirectS2Params = params.HostParamsType(graph_nax_int8_hint2v2_g8m5_moe_regdirect_s2_sorted_bf16.single);

comptime {
    @setEvalBranchQuota(200_000);
    const checks = [_]struct { g: tree.Graph, sz: usize }{
        .{ .g = graph_nax_int8_moe_add_shared_gate_bf16, .sz = @sizeOf(MoeAddSharedGateParams) },
        .{ .g = graph_nax_int8_moe_gather_x_i8, .sz = @sizeOf(MoeGatherXParams) },
        .{ .g = graph_nax_int8_moe_swiglu_quant_bf16, .sz = @sizeOf(MoeSwigluQuantParams) },
        .{ .g = graph_nax_int8_moe_coop_stage1_pre_b256, .sz = @sizeOf(MoeCoopStage1PreB256Params) },
        .{ .g = graph_nax_int8_hint4l_moe_regdirect_s1_swiglu_bf16, .sz = @sizeOf(Hint4lMoeRegdirectS1Params) },
        .{ .g = graph_nax_int8_hint4l_moe_regdirect_s2_sorted_bf16, .sz = @sizeOf(Hint4lMoeRegdirectS2Params) },
        .{ .g = graph_nax_int8_hint4v2_s16d16_moe_regdirect_s1_swiglu_bf16, .sz = @sizeOf(Hint4v2MoeRegdirectS1Params) },
        .{ .g = graph_nax_int8_hint4v2_s16d16_moe_regdirect_s2_sorted_bf16, .sz = @sizeOf(Hint4v2MoeRegdirectS2Params) },
        .{ .g = graph_nax_int8_hint5v2_s16d16_moe_regdirect_s1_swiglu_bf16, .sz = @sizeOf(Hint5v2MoeRegdirectS1Params) },
        .{ .g = graph_nax_int8_hint5v2_s16d16_moe_regdirect_s2_sorted_bf16, .sz = @sizeOf(Hint5v2MoeRegdirectS2Params) },
        .{ .g = graph_nax_int8_hint6v2_s16d16_moe_regdirect_s1_swiglu_bf16, .sz = @sizeOf(Hint6v2MoeRegdirectS1Params) },
        .{ .g = graph_nax_int8_hint6v2_s16d16_moe_regdirect_s2_sorted_bf16, .sz = @sizeOf(Hint6v2MoeRegdirectS2Params) },
        .{ .g = graph_nax_int8_hint3v2_s16d16_moe_regdirect_s1_swiglu_bf16, .sz = @sizeOf(Hint3v2MoeRegdirectS1Params) },
        .{ .g = graph_nax_int8_hint3v2_s16d16_moe_regdirect_s2_sorted_bf16, .sz = @sizeOf(Hint3v2MoeRegdirectS2Params) },
        .{ .g = graph_nax_int8_hint2v2_g8m5_moe_regdirect_s1_swiglu_bf16, .sz = @sizeOf(Hint2v2MoeRegdirectS1Params) },
        .{ .g = graph_nax_int8_hint2v2_g8m5_moe_regdirect_s2_sorted_bf16, .sz = @sizeOf(Hint2v2MoeRegdirectS2Params) },
    };
    for (checks) |ck| {
        const abi = params.deriveRootAbiLayout(ck.g.single, .metal);
        if (abi.params_size != ck.sz) {
            @compileError("Legacy MoE Params ABI size mismatch for " ++ ck.g.single.id());
        }
    }
}
