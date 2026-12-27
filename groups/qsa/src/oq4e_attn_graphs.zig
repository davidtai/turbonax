// SPDX-License-Identifier: Apache-2.0
//! Composable KGDAG graph definitions for oQ4e dense full-attention decode (`groups/qsa`):
//!   - `qsa_oq4e_prep_qk_bf16`                (F32 1+w Q/K RMSNorm + MRoPE + KV append + gate sigmoid)
//!   - `qsa_oq4e_dense_sdpa_p1_chains_bf16`   (Plan 1 `< 1024` keys 4-key prefetch chains)
//!   - `qsa_oq4e_dense_sdpa_p1_combine_bf16`  (Plan 1 closing reduction + BF16 gate multiply)
//!   - `qsa_oq4e_dense_sdpa_p2_chains_bf16`   (Plan 2 `1024..16383` keys 128-block chains)
//!   - `qsa_oq4e_dense_sdpa_p2_combine_bf16`  (Plan 2 closing reduction + BF16 gate multiply)

const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;

pub const PREP_QK_SMEM_BYTES: u32 = 656; // 16 + 128 + 512 (16B aligned)
pub const P1_COMBINE_SMEM_BYTES: u32 = 64 * 32 * 4; // 8192 B (D=256 split 4x64, 0-bank-conflict transpose)
pub const P2_COMBINE_SMEM_BYTES: u32 = 64 * 32 * 4; // 8192 B (D=256 split 4x64, 0-bank-conflict transpose)

pub const AttnOq4ePrepQkParams = params.HostParamsType(graph_qsa_oq4e_prep_qk_bf16.single);

pub const AttnOq4eDenseSdpaChainsParams = params.HostParamsType(graph_qsa_oq4e_dense_sdpa_p1_chains_bf16.single);

pub const AttnOq4eDenseSdpaCombineParams = params.HostParamsType(graph_qsa_oq4e_dense_sdpa_p1_combine_bf16.single);

pub const AttnOq4eGateMulParams = params.HostParamsType(graph_qsa_oq4e_attn_gate_mul_bf16.single);

const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_F32: c.ValueType = .{ .dtype = .float32 };
const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };

const ALL_DTYPES = [_]c.DType{ .float32, .bfloat16 };
const ALL_QUANTS = [_]c.QuantFormat{ .bf16 };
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

const CONSTRAINTS: c.OperandConstraints = .{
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

fn makeSlots(
    comptime in_in: c.ValueType,
    comptime in_out: c.ValueType,
    comptime st_in: c.ValueType,
    comptime st_out: c.ValueType,
) tree.MapSlotContracts {
    return .{
        .in = .{
            .accepted_granularity = .row_segment,
            .accepted_tiles = &TILES,
            .accepted_type_pairs = &.{.{ .in = in_in, .out = in_out }},
            .accepted_width_ratio = RATIO_1_1,
            .accepted_transforms = c.TransformSet.only_none,
            .available_context = FULL_CTX,
            .operand_constraints = CONSTRAINTS,
            .supports_load_before_prologue = false,
        },
        .store = .{
            .accepted_granularity = .row_segment,
            .accepted_tiles = &TILES,
            .accepted_type_pairs = &.{.{ .in = st_in, .out = st_out }},
            .accepted_width_ratio = RATIO_1_1,
            .accepted_transforms = c.TransformSet.only_none,
            .available_context = FULL_CTX,
            .operand_constraints = CONSTRAINTS,
            .supports_load_before_prologue = false,
        },
    };
}

fn refStub(comptime tag: []const u8) *const fn (*tree.CpuRefContext) anyerror!void {
    return struct {
        fn run(ctx: *tree.CpuRefContext) anyerror!void {
            try ctx.record(tag);
        }
    }.run;
}

const CORE_HDR = "qsa/qsa_oq4e_attn_decode_core.qkh.hpp";

// ── Prep Q/K Graph ──────────────────────────────────────────────────────────

const node_prep_in = tree.KernelNode.init(
    "qsa_oq4e_prep_qk_in",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "q_proj", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "k_proj", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "v_proj", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "q_scale", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .col } }, .required = true },
            .{ .name = "k_scale", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .col } }, .required = true },
            .{ .name = "inv_freq", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .col } }, .required = true },
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "AttnOq4ePrepQkLoader",
        .cpp_header = CORE_HDR,
    },
    refStub("AttnOq4ePrepQkLoader"),
    METAL_ONLY,
    null,
    null,
);

const node_prep_store = tree.KernelNode.init(
    "qsa_oq4e_prep_qk_store",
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
            .{ .name = "queries", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "kv_k_cache", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "kv_v_cache", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "gate_sig", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "AttnOq4ePrepQkStore",
        .cpp_header = CORE_HDR,
    },
    refStub("AttnOq4ePrepQkStore"),
    METAL_ONLY,
    null,
    null,
);

pub const graph_qsa_oq4e_prep_qk_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qsa_oq4e_prep_qk_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "q_len", .spec = .scalar_u32, .required = true },
                    .{ .name = "kv_pos", .spec = .scalar_u32, .required = true },
                    .{ .name = "kv_max_seq", .spec = .scalar_u32, .required = true },
                    .{ .name = "eps", .spec = .scalar_f32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 256,
                .cpp_symbol = "AttnOq4ePrepQkCore",
                .cpp_header = CORE_HDR,
            },
            CONSTRAINTS,
            PREP_QK_SMEM_BYTES,
            refStub("AttnOq4ePrepQkCore"),
            METAL_ONLY,
            .{ .in = &node_prep_in, .store = &node_prep_store },
            makeSlots(VT_BF16, VT_BF16, VT_F32, VT_BF16),
        ),
    },
};

// ── Dense SDPA Chains Graphs (Plan 1 & Plan 2) ──────────────────────────────

fn makeChainsLoader(comptime id: []const u8, comptime sym: []const u8) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                .{ .name = "queries", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
                .{ .name = "keys", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
                .{ .name = "values", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            },
            .needs_context = COL_CTX,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 256,
            .cpp_symbol = sym,
            .cpp_header = CORE_HDR,
        },
        refStub(sym),
        METAL_ONLY,
        null,
        null,
    );
}

const node_p1_chains_in = makeChainsLoader("qsa_oq4e_sdpa_p1_chains_in", "AttnDenseSdpaPlan1ChainsHook");
const node_p2_chains_in = makeChainsLoader("qsa_oq4e_sdpa_p2_chains_in", "AttnDenseSdpaPlan2ChainsHook");

const node_p1_chains_store = tree.KernelNode.init(
    "qsa_oq4e_sdpa_p1_chains_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "maxs", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "sums", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "outs", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "AttnDenseSdpaPlan1ChainsStore",
        .cpp_header = CORE_HDR,
    },
    refStub("AttnDenseSdpaPlan1ChainsStore"),
    METAL_ONLY,
    null,
    null,
);

const node_p2_chains_store = tree.KernelNode.init(
    "qsa_oq4e_sdpa_p2_chains_store",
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
            .{ .name = "partials", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "sums", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "maxs", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "AttnDenseSdpaPlan2ChainsStore",
        .cpp_header = CORE_HDR,
    },
    refStub("AttnDenseSdpaPlan2ChainsStore"),
    METAL_ONLY,
    null,
    null,
);

fn makeChainsGraph(
    comptime id: []const u8,
    comptime in_node: *const tree.KernelNode,
    comptime store_node: *const tree.KernelNode,
    comptime out_vt: c.ValueType,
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
                    .supported_tiles = &TILES,
                    .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        .{ .name = "rows", .spec = .scalar_u32, .required = true },
                        .{ .name = "n_keys", .spec = .scalar_u32, .required = true },
                        .{ .name = "kv_max_seq", .spec = .scalar_u32, .required = true },
                        .{ .name = "h_total", .spec = .scalar_u32, .required = true },
                        .{ .name = "scale", .spec = .scalar_f32, .required = true },
                        .{ .name = "q_row_off", .spec = .scalar_u32, .required = true },
                        .{ .name = "q_total_rows", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 256,
                    .cpp_symbol = "AttnOq4eDenseSdpaChainsCore",
                    .cpp_header = CORE_HDR,
                },
                CONSTRAINTS,
                0,
                refStub("AttnOq4eDenseSdpaChainsCore"),
                METAL_ONLY,
                .{ .in = in_node, .store = store_node },
                makeSlots(VT_BF16, VT_BF16, VT_F32, out_vt),
            ),
        },
    };
}

pub const graph_qsa_oq4e_dense_sdpa_p1_chains_bf16 = makeChainsGraph("qsa_oq4e_dense_sdpa_p1_chains_bf16", &node_p1_chains_in, &node_p1_chains_store, VT_F32);
pub const graph_qsa_oq4e_dense_sdpa_p2_chains_bf16 = makeChainsGraph("qsa_oq4e_dense_sdpa_p2_chains_bf16", &node_p2_chains_in, &node_p2_chains_store, VT_BF16);

// ── Dense SDPA Combine + Gate Graphs (Plan 1 & Plan 2) ──────────────────────

const node_p1_combine_in = tree.KernelNode.init(
    "qsa_oq4e_sdpa_p1_combine_in",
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
            .{ .name = "maxs", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "sums", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "outs", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "gate_sig", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "AttnDenseSdpaPlan1CombineHook",
        .cpp_header = CORE_HDR,
    },
    refStub("AttnDenseSdpaPlan1CombineHook"),
    METAL_ONLY,
    null,
    null,
);

const node_p2_combine_in = tree.KernelNode.init(
    "qsa_oq4e_sdpa_p2_combine_in",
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
            .{ .name = "partials", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "sums", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "maxs", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "gate_sig", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "AttnDenseSdpaPlan2CombineHook",
        .cpp_header = CORE_HDR,
    },
    refStub("AttnDenseSdpaPlan2CombineHook"),
    METAL_ONLY,
    null,
    null,
);

const node_combine_store = tree.KernelNode.init(
    "qsa_oq4e_sdpa_combine_store",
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
            .{ .name = "out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "AttnDenseSdpaCombineStore",
        .cpp_header = CORE_HDR,
    },
    refStub("AttnDenseSdpaCombineStore"),
    METAL_ONLY,
    null,
    null,
);

fn makeCombineGraph(
    comptime id: []const u8,
    comptime in_node: *const tree.KernelNode,
    comptime smem_bytes: u32,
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
                    .supported_tiles = &TILES,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        .{ .name = "h_total", .spec = .scalar_u32, .required = true },
                        .{ .name = "out_row_off", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 256,
                    .cpp_symbol = "AttnOq4eDenseSdpaCombineCore",
                    .cpp_header = CORE_HDR,
                },
                CONSTRAINTS,
                smem_bytes,
                refStub("AttnOq4eDenseSdpaCombineCore"),
                METAL_ONLY,
                .{ .in = in_node, .store = &node_combine_store },
                makeSlots(VT_F32, VT_F32, VT_F32, VT_BF16),
            ),
        },
    };
}

pub const graph_qsa_oq4e_dense_sdpa_p1_combine_bf16 = makeCombineGraph("qsa_oq4e_dense_sdpa_p1_combine_bf16", &node_p1_combine_in, P1_COMBINE_SMEM_BYTES);
pub const graph_qsa_oq4e_dense_sdpa_p2_combine_bf16 = makeCombineGraph("qsa_oq4e_dense_sdpa_p2_combine_bf16", &node_p2_combine_in, P2_COMBINE_SMEM_BYTES);

// ── Unrotated BF16 Attention Transpose + Sigmoid-Gate Graph (Sparse QSA / MTP) ─

const node_gate_mul_in = tree.KernelNode.init(
    "qsa_oq4e_attn_gate_mul_in",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "attn_out", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "gate_sig", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "AttnOq4eGateMulLoader",
        .cpp_header = CORE_HDR,
    },
    refStub("AttnOq4eGateMulLoader"),
    METAL_ONLY,
    null,
    null,
);

const node_gate_mul_store = tree.KernelNode.init(
    "qsa_oq4e_attn_gate_mul_store",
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
            .{ .name = "out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "AttnOq4eGateMulStore",
        .cpp_header = CORE_HDR,
    },
    refStub("AttnOq4eGateMulStore"),
    METAL_ONLY,
    null,
    null,
);

pub const graph_qsa_oq4e_attn_gate_mul_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qsa_oq4e_attn_gate_mul_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 256,
                .cpp_symbol = "QsaOq4eAttnGateMulCore",
                .cpp_header = CORE_HDR,
            },
            CONSTRAINTS,
            0,
            refStub("QsaOq4eAttnGateMulCore"),
            METAL_ONLY,
            .{ .in = &node_gate_mul_in, .store = &node_gate_mul_store },
            makeSlots(VT_BF16, VT_BF16, VT_F32, VT_BF16),
        ),
    },
};
