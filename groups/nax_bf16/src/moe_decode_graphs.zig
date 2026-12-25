// SPDX-License-Identifier: Apache-2.0
//! Composable Metal 4.0 KGDAG graphs for MLX-exact two-launch oQ4e MoE decode (`turbonax_nax_bf16`).
//!
//! Two composable `MapCore`s cover every oQ4e decode / verify-window variant (`M = 1..16`)
//! via swappable loader, policy, and combine-store hooks:
//!   - Launch 1 (`MlxAffineMoeDecodeGateUpCore`, 0 B SMEM, `.mlx_safe`):
//!       1. `nax_bf16_moe_dec_gu_q4g64_sh_q8g128_g_q8g64_bf16`       (`M=1`, routed Q4-G64 + shared Q8-G128 + gate Q8-G64)
//!       2. `nax_bf16_moe_dec_gu_q4g64_sh_q8g128_g_bf16_bf16`        (`M=1`, routed Q4-G64 + shared Q8-G128 + gate BF16 split-8)
//!       3. `nax_bf16_moe_dec_gu_q4g64_routed_bf16`                  (`M=1`, routed Q4-G64 only, external shared & gate)
//!       4. `nax_bf16_moe_dec_gu_dedup_q4g64_sh_q8g128_g_q8g64_bf16` (`M=2..16`, shared+routed weight dedup + gate Q8-G64)
//!       5. `nax_bf16_moe_dec_gu_dedup_q4g64_sh_q8g128_g_bf16_bf16`  (`M=2..16`, shared+routed weight dedup + gate BF16 split-8)
//!       6. `nax_bf16_moe_dec_gu_dedup_q4g64_routed_bf16`            (`M=2..16`, routed weight dedup, external shared & gate)
//!   - Launch 2 (`MlxAffineMoeDecodeDownCombineCore`, 32..288 B SMEM, `.mlx_safe`):
//!       7. `nax_bf16_moe_dec_dn_q4g64_fast_sh_q8g128_rps2_bf16`       (`M=1`, `NI%512==0`, folded shared + inline gate)
//!       8. `nax_bf16_moe_dec_dn_q4g64_fast_sh_q8g128_rps4_bf16`       (non-dedup `rps4`, `NI%512==0`, folded shared + inline gate)
//!       9. `nax_bf16_moe_dec_dn_q4g64_fast_ext_rps2_bf16`             (`M=1`, `NI%512==0`, external shared + gate)
//!      10. `nax_bf16_moe_dec_dn_q4g64_fast_ext_rps4_bf16`             (non-dedup `rps4`, `NI%512==0`, external shared + gate)
//!      11. `nax_bf16_moe_dec_dn_q4g64_gen_sh_q8g128_rps2_bf16`        (`M=1`, `NI%512!=0`, folded shared + inline gate)
//!      12. `nax_bf16_moe_dec_dn_q4g64_gen_sh_q8g128_rps4_bf16`        (non-dedup `rps4`, `NI%512!=0`, folded shared + inline gate)
//!      13. `nax_bf16_moe_dec_dn_dedup_q4g64_fast_sh_q8g128_rps2_bf16` (`M=2..16`, dedup, `NI%512==0`, folded shared + inline gate)
//!      14. `nax_bf16_moe_dec_dn_dedup_q4g64_fast_ext_rps2_bf16`       (`M=2..16`, dedup, `NI%512==0`, external shared + gate)
//!      15. `nax_bf16_moe_dec_dn_dedup_q4g64_gen_sh_q8g128_rps2_bf16`  (`M=2..16`, dedup, `NI%512!=0`, folded shared + inline gate)

const std = @import("std");
const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;

pub const MOE_DEC_MAX_ROWS: u32 = 16;
pub const MOE_DEC_TOPK: u32 = 8;
pub const MOE_DEC_GU_NSG: u32 = 2;
pub const MOE_DEC_GU_RPS: u32 = 2;
pub const MOE_DEC_GU_ROWS: u32 = MOE_DEC_GU_NSG * MOE_DEC_GU_RPS;

const ALL_DTYPES = [_]c.DType{ .float32, .bfloat16, .float16, .uint32, .int32 };
const ALL_QUANTS = [_]c.QuantFormat{ .bf16, .mlx_q4_g64, .mlx_q8_g64 };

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

const ROOT_CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = ALL_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS,
    .max_buffers = 18,
};

const SLOT_IN_CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = ALL_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS,
    .max_buffers = 16,
};

const SLOT_STORE_CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = ALL_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS,
    .max_buffers = 6,
};

const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };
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

const WEIGHT_CONTEXT: c.ContextMask = .{
    .row_idx = false,
    .col_idx = true,
    .k_idx = true,
    .batch_idx = false,
    .group_idx = true,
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

const TILE_MOE_DEC = [_]c.TileShape{
    .{ .m = 1, .n = 4, .k = 64 },
    .{ .m = 1, .n = 2, .k = 64 },
};

const AFFINE_LDR_HDR = "nax_bf16/nax_bf16_mlx_affine_loaders.qkh.hpp";
const MOE_DEC_HDR = "nax_bf16/nax_bf16_moe_decode_core.qkh.hpp";

fn roBuf(comptime name: []const u8, comptime vt: c.ValueType, comptime domain: c.IndexDomain) c.OperandDecl {
    return .{
        .name = name,
        .spec = .{ .buffer_ro = .{ .value_type = vt, .addr_space = .device_global, .index_domain = domain } },
        .required = true,
    };
}

fn woBuf(comptime name: []const u8, comptime vt: c.ValueType, comptime domain: c.IndexDomain) c.OperandDecl {
    return .{
        .name = name,
        .spec = .{ .buffer_wo = .{ .value_type = vt, .addr_space = .device_global, .index_domain = domain } },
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

const MOE_DEC_MAP_SLOTS: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILE_MOE_DEC,
        .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = SLOT_IN_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILE_MOE_DEC,
        .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = SLOT_STORE_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

// ── Launch 1 Nodes ──

const node_gate_q8_g64: tree.KernelNode = tree.KernelNode.init(
    "moe_dec_gate_q8_g64",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_MOE_DEC,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            roBuf("g_w_q", VT_U32, .row),
            roBuf("g_w_scales", VT_BF16, .group),
            roBuf("g_w_biases", VT_BF16, .group),
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 64,
        .cpp_symbol = "MlxAffineQ8G64GateLoader",
        .cpp_header = MOE_DEC_HDR,
    },
    refStub("moe_dec_gate_q8_g64"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const node_gate_bf16_split8: tree.KernelNode = tree.KernelNode.init(
    "moe_dec_gate_bf16_split8",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_MOE_DEC,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            roBuf("g_w", VT_BF16, .row),
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 64,
        .cpp_symbol = "Bf16Split8GateLoader",
        .cpp_header = MOE_DEC_HDR,
    },
    refStub("moe_dec_gate_bf16_split8"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const node_gate_none: tree.KernelNode = tree.KernelNode.init(
    "moe_dec_gate_none",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_MOE_DEC,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{},
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 64,
        .cpp_symbol = "NoGateLoader",
        .cpp_header = MOE_DEC_HDR,
    },
    refStub("moe_dec_gate_none"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

fn makeGateUpGraph(
    comptime id: []const u8,
    comptime fold_shared: bool,
    comptime dedup_rows: bool,
    comptime gate_node: *const tree.KernelNode,
) tree.Graph {
    const shared_sym = if (dedup_rows)
        (if (fold_shared) "MlxAffineMoeDecodeDedupSharedGateUpLoader" else "MlxAffineMoeDecodeDedupRoutedGateUpLoader")
    else
        (if (fold_shared) "MlxAffineQ8G128SharedGateUpLoader" else "NoSharedGateUpLoader");
    const Chain = struct {
        const shared_node = tree.KernelNode.init(
            id ++ "_shared",
            .{
                .role = .hook_epilogue,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_MOE_DEC,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = if (fold_shared) &.{
                    roBuf("sg_w_q", VT_U32, .row),
                    roBuf("sg_w_scales", VT_BF16, .group),
                    roBuf("sg_w_biases", VT_BF16, .group),
                    roBuf("su_w_q", VT_U32, .row),
                    roBuf("su_w_scales", VT_BF16, .group),
                    roBuf("su_w_biases", VT_BF16, .group),
                } else &.{},
                .needs_context = if (fold_shared) COL_CONTEXT else c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 64,
                .cpp_symbol = shared_sym,
                .cpp_header = MOE_DEC_HDR,
            },
            refStub(id ++ "_shared"),
            METAL_ONLY_BACKEND,
            null,
            null,
        );

        const routed_node = tree.KernelNode.init(
            id ++ "_routed",
            .{
                .role = .source_loader,
                .in_arity = 0,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_MOE_DEC,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    roBuf("w_q", VT_U32, .tile),
                    roBuf("w_scales", VT_BF16, .group),
                    roBuf("w_biases", VT_BF16, .group),
                },
                .needs_context = WEIGHT_CONTEXT,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 64,
                .cpp_symbol = "MlxAffineQ4G64WeightLoader",
                .cpp_header = AFFINE_LDR_HDR,
            },
            refStub(id ++ "_routed"),
            METAL_ONLY_BACKEND,
            null,
            &shared_node,
        );

        const store_node = tree.KernelNode.init(
            id ++ "_store",
            .{
                .role = .hook_epilogue,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_MOE_DEC,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    woBuf("y_out", VT_BF16, .row),
                },
                .needs_context = COL_CONTEXT,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 64,
                .cpp_symbol = "MlxMoeDecodeSwigluStore",
                .cpp_header = MOE_DEC_HDR,
            },
            refStub(id ++ "_store"),
            METAL_ONLY_BACKEND,
            null,
            gate_node,
        );
    };

    return .{ .single = .{ .map = tree.MapCore.initMinimalMetal(
        id,
        .{
            .role = .core_map,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILE_MOE_DEC,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                roBuf("x_in", VT_BF16, .row),
                roBuf("rhs", VT_U32, .indexed_list),
                scalarU32("m_dim"),
                scalarU32("k_dim"),
                scalarU32("ni_dim"),
                scalarU32("ns_dim"),
                scalarU32("topk"),
                scalarU32("num_experts"),
            },
            .needs_context = c.ContextMask.empty,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 64,
            .cpp_symbol = "MlxAffineMoeDecodeGateUpCore",
            .cpp_header = MOE_DEC_HDR,
        },
        ROOT_CONSTRAINTS,
        0,
        refStub(id),
        METAL_ONLY_BACKEND,
        .{
            .in = &Chain.routed_node,
            .store = &Chain.store_node,
        },
        MOE_DEC_MAP_SLOTS,
    ) } };
}

pub const graph_moe_dec_gu_q4g64_sh_q8g128_g_q8g64_bf16 = makeGateUpGraph(
    "nax_bf16_moe_dec_gu_q4g64_sh_q8g128_g_q8g64_bf16",
    true,
    false,
    &node_gate_q8_g64,
);

pub const graph_moe_dec_gu_q4g64_sh_q8g128_g_bf16_bf16 = makeGateUpGraph(
    "nax_bf16_moe_dec_gu_q4g64_sh_q8g128_g_bf16_bf16",
    true,
    false,
    &node_gate_bf16_split8,
);

pub const graph_moe_dec_gu_q4g64_routed_bf16 = makeGateUpGraph(
    "nax_bf16_moe_dec_gu_q4g64_routed_bf16",
    false,
    false,
    &node_gate_none,
);

pub const graph_moe_dec_gu_dedup_q4g64_sh_q8g128_g_q8g64_bf16 = makeGateUpGraph(
    "nax_bf16_moe_dec_gu_dedup_q4g64_sh_q8g128_g_q8g64_bf16",
    true,
    true,
    &node_gate_q8_g64,
);

pub const graph_moe_dec_gu_dedup_q4g64_sh_q8g128_g_bf16_bf16 = makeGateUpGraph(
    "nax_bf16_moe_dec_gu_dedup_q4g64_sh_q8g128_g_bf16_bf16",
    true,
    true,
    &node_gate_bf16_split8,
);

pub const graph_moe_dec_gu_dedup_q4g64_routed_bf16 = makeGateUpGraph(
    "nax_bf16_moe_dec_gu_dedup_q4g64_routed_bf16",
    false,
    true,
    &node_gate_none,
);

// ── Launch 2 Nodes ──

fn makeDownPolicyNode(comptime id: []const u8, comptime sym: []const u8) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILE_MOE_DEC,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{},
            .needs_context = c.ContextMask.empty,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 64,
            .cpp_symbol = sym,
            .cpp_header = MOE_DEC_HDR,
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

const node_dn_policy_fast_rps2 = makeDownPolicyNode("moe_dec_dn_pol_fast_rps2", "MoeDecodeDownFastRps2Topk8Policy");
const node_dn_policy_fast_rps4 = makeDownPolicyNode("moe_dec_dn_pol_fast_rps4", "MoeDecodeDownFastRps4Topk8Policy");
const node_dn_policy_gen_rps2 = makeDownPolicyNode("moe_dec_dn_pol_gen_rps2", "MoeDecodeDownGenRps2Topk8Policy");
const node_dn_policy_gen_rps4 = makeDownPolicyNode("moe_dec_dn_pol_gen_rps4", "MoeDecodeDownGenRps4Topk8Policy");
const node_dn_policy_dedup_fast_rps2 = makeDownPolicyNode("moe_dec_dn_pol_dedup_fast_rps2", "MoeDecodeDownDedupFastRps2Topk8Policy");
const node_dn_policy_dedup_gen_rps2 = makeDownPolicyNode("moe_dec_dn_pol_dedup_gen_rps2", "MoeDecodeDownDedupGenRps2Topk8Policy");

fn makeDownCombineGraph(
    comptime id: []const u8,
    comptime fold_shared: bool,
    comptime policy_node: *const tree.KernelNode,
    comptime inline_gate: bool,
    comptime smem_bytes: u32,
) tree.Graph {
    const Chain = struct {
        const shared_node = tree.KernelNode.init(
            id ++ "_shared",
            .{
                .role = .hook_epilogue,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_MOE_DEC,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = if (fold_shared) &.{
                    roBuf("sd_w_q", VT_U32, .row),
                    roBuf("sd_w_scales", VT_BF16, .group),
                    roBuf("sd_w_biases", VT_BF16, .group),
                } else &.{},
                .needs_context = if (fold_shared) COL_CONTEXT else c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 64,
                .cpp_symbol = if (fold_shared) "MlxAffineQ8G128SharedDownLoader" else "NoSharedDownLoader",
                .cpp_header = MOE_DEC_HDR,
            },
            refStub(id ++ "_shared"),
            METAL_ONLY_BACKEND,
            null,
            null,
        );

        const routed_node = tree.KernelNode.init(
            id ++ "_routed",
            .{
                .role = .source_loader,
                .in_arity = 0,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_MOE_DEC,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    roBuf("w_q", VT_U32, .tile),
                    roBuf("w_scales", VT_BF16, .group),
                    roBuf("w_biases", VT_BF16, .group),
                },
                .needs_context = WEIGHT_CONTEXT,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 64,
                .cpp_symbol = "MlxAffineQ4G64WeightLoader",
                .cpp_header = AFFINE_LDR_HDR,
            },
            refStub(id ++ "_routed"),
            METAL_ONLY_BACKEND,
            null,
            &shared_node,
        );

        const store_node = tree.KernelNode.init(
            id ++ "_store",
            .{
                .role = .hook_epilogue,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_MOE_DEC,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = if (inline_gate) &.{
                    woBuf("y_out", VT_BF16, .row),
                } else &.{
                    roBuf("sh_in", VT_BF16, .row),
                    roBuf("sg_logit", VT_BF16, .row),
                    woBuf("y_out", VT_BF16, .row),
                },
                .needs_context = COL_CONTEXT,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 64,
                .cpp_symbol = if (inline_gate) "MlxMoeCombineInlineGateStore" else "MlxMoeCombineExternalSharedStore",
                .cpp_header = MOE_DEC_HDR,
            },
            refStub(id ++ "_store"),
            METAL_ONLY_BACKEND,
            null,
            policy_node,
        );
    };

    return .{ .single = .{ .map = tree.MapCore.initMinimalMetal(
        id,
        .{
            .role = .core_map,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILE_MOE_DEC,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                roBuf("x_in", VT_BF16, .row),
                roBuf("rhs", VT_U32, .indexed_list),
                roBuf("scores", VT_BF16, .row),
                scalarU32("m_dim"),
                scalarU32("k_dim"),
                scalarU32("ks_dim"),
                scalarU32("n_dim"),
                scalarU32("num_experts"),
            },
            .needs_context = c.ContextMask.empty,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 64,
            .cpp_symbol = "MlxAffineMoeDecodeDownCombineCore",
            .cpp_header = MOE_DEC_HDR,
        },
        ROOT_CONSTRAINTS,
        smem_bytes,
        refStub(id),
        METAL_ONLY_BACKEND,
        .{
            .in = &Chain.routed_node,
            .store = &Chain.store_node,
        },
        MOE_DEC_MAP_SLOTS,
    ) } };
}

pub const graph_moe_dec_dn_q4g64_fast_sh_q8g128_rps2_bf16 = makeDownCombineGraph(
    "nax_bf16_moe_dec_dn_q4g64_fast_sh_q8g128_rps2_bf16",
    true,
    &node_dn_policy_fast_rps2,
    true,
    48,
);

pub const graph_moe_dec_dn_q4g64_fast_sh_q8g128_rps4_bf16 = makeDownCombineGraph(
    "nax_bf16_moe_dec_dn_q4g64_fast_sh_q8g128_rps4_bf16",
    true,
    &node_dn_policy_fast_rps4,
    true,
    80,
);

pub const graph_moe_dec_dn_q4g64_fast_ext_rps2_bf16 = makeDownCombineGraph(
    "nax_bf16_moe_dec_dn_q4g64_fast_ext_rps2_bf16",
    false,
    &node_dn_policy_fast_rps2,
    false,
    32,
);

pub const graph_moe_dec_dn_q4g64_fast_ext_rps4_bf16 = makeDownCombineGraph(
    "nax_bf16_moe_dec_dn_q4g64_fast_ext_rps4_bf16",
    false,
    &node_dn_policy_fast_rps4,
    false,
    64,
);

pub const graph_moe_dec_dn_q4g64_gen_sh_q8g128_rps2_bf16 = makeDownCombineGraph(
    "nax_bf16_moe_dec_dn_q4g64_gen_sh_q8g128_rps2_bf16",
    true,
    &node_dn_policy_gen_rps2,
    true,
    48,
);

pub const graph_moe_dec_dn_q4g64_gen_sh_q8g128_rps4_bf16 = makeDownCombineGraph(
    "nax_bf16_moe_dec_dn_q4g64_gen_sh_q8g128_rps4_bf16",
    true,
    &node_dn_policy_gen_rps4,
    true,
    80,
);

pub const graph_moe_dec_dn_dedup_q4g64_fast_sh_q8g128_rps2_bf16 = makeDownCombineGraph(
    "nax_bf16_moe_dec_dn_dedup_q4g64_fast_sh_q8g128_rps2_bf16",
    true,
    &node_dn_policy_dedup_fast_rps2,
    true,
    288,
);

pub const graph_moe_dec_dn_dedup_q4g64_fast_ext_rps2_bf16 = makeDownCombineGraph(
    "nax_bf16_moe_dec_dn_dedup_q4g64_fast_ext_rps2_bf16",
    false,
    &node_dn_policy_dedup_fast_rps2,
    false,
    256,
);

pub const graph_moe_dec_dn_dedup_q4g64_gen_sh_q8g128_rps2_bf16 = makeDownCombineGraph(
    "nax_bf16_moe_dec_dn_dedup_q4g64_gen_sh_q8g128_rps2_bf16",
    true,
    &node_dn_policy_dedup_gen_rps2,
    true,
    288,
);

pub const MoeDecodeGateUpParams = params.HostParamsType(graph_moe_dec_gu_q4g64_sh_q8g128_g_q8g64_bf16.single);
pub const MoeDecodeDownParams = params.HostParamsType(graph_moe_dec_dn_q4g64_fast_sh_q8g128_rps2_bf16.single);

pub const GraphItem = struct {
    graph: tree.Graph,
    math_mode: []const u8 = "mlx_safe",
};

pub const GRAPHS = [_]GraphItem{
    .{ .graph = graph_moe_dec_gu_q4g64_sh_q8g128_g_q8g64_bf16 },
    .{ .graph = graph_moe_dec_gu_q4g64_sh_q8g128_g_bf16_bf16 },
    .{ .graph = graph_moe_dec_gu_q4g64_routed_bf16 },
    .{ .graph = graph_moe_dec_gu_dedup_q4g64_sh_q8g128_g_q8g64_bf16 },
    .{ .graph = graph_moe_dec_gu_dedup_q4g64_sh_q8g128_g_bf16_bf16 },
    .{ .graph = graph_moe_dec_gu_dedup_q4g64_routed_bf16 },
    .{ .graph = graph_moe_dec_dn_q4g64_fast_sh_q8g128_rps2_bf16 },
    .{ .graph = graph_moe_dec_dn_q4g64_fast_sh_q8g128_rps4_bf16 },
    .{ .graph = graph_moe_dec_dn_q4g64_fast_ext_rps2_bf16 },
    .{ .graph = graph_moe_dec_dn_q4g64_fast_ext_rps4_bf16 },
    .{ .graph = graph_moe_dec_dn_q4g64_gen_sh_q8g128_rps2_bf16 },
    .{ .graph = graph_moe_dec_dn_q4g64_gen_sh_q8g128_rps4_bf16 },
    .{ .graph = graph_moe_dec_dn_dedup_q4g64_fast_sh_q8g128_rps2_bf16 },
    .{ .graph = graph_moe_dec_dn_dedup_q4g64_fast_ext_rps2_bf16 },
    .{ .graph = graph_moe_dec_dn_dedup_q4g64_gen_sh_q8g128_rps2_bf16 },
};

comptime {
    @setEvalBranchQuota(200_000);
    for (GRAPHS) |entry| {
        _ = tree.assertValidGraph(entry.graph, .fast_lossless, .metal);
        _ = params.deriveRootAbiLayout(entry.graph.single, .metal);
    }
}
