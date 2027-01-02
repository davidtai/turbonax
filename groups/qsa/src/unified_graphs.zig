// SPDX-License-Identifier: Apache-2.0
//! Composable Metal 4.0 Unified QSA KGDAG graph definitions (`groups/qsa`, Epic `qwen4#208` Slice 3b):
//!   1. `QsaDecodeMergeGateCore` (2 graphs, `M in 1..8`, swappable `bf16` / `fwht256_rot` stores):
//!      - `qsa_decode_merge_gate_bf16`
//!      - `qsa_decode_merge_gate_rot_bf16`
//!   2. `AttnGateEpilogueUnifiedCore` (2 graphs, standalone prefill/decode/verify gate+epilogue):
//!      - `qsa_attn_gate_epi_bf16`
//!      - `qsa_attn_gate_epi_rot_bf16`
//!   3. `AttnDenseSdpaUnifiedChainsCore` + `AttnDenseSdpaUnifiedCombineCore` (7 graphs,
//!      `M in 1..8`, lifted verbatim from `AttnOq4eDenseSdpaChainsCore` / `CombineCore`):
//!      - `qsa_dense_sdpa_u_p{1,2}_chains_bf16`      (linear causal, contiguous KV, `64*M`/`256*M` TGs, `0 B` SMEM)
//!      - `qsa_dense_sdpa_u_p1_sep_chains_bf16`      (linear causal, separate `k_cand`/`v_cand`)
//!      - `qsa_dense_sdpa_u_p1_sep_tree_chains_bf16` (DFlash2 tree mask, separate `k_cand`/`v_cand`)
//!      - `qsa_dense_sdpa_u_p1_combine_{bf16,rot_bf16}` + `qsa_dense_sdpa_u_p2_combine_bf16`
//!   4. `QsaPoolKPrepWithTailCore` (4 graphs, fused pool-K prep + in-place `raw_tail` update):
//!      - `qsa_pool_k_prep_with_tail{,_angles,_dyn}_bf16` (one request)
//!      - `qsa_pool_k_prep_with_tail_requests_bf16` (many requests, with `qsa_kv_append_requests_bf16`)
//!   5. `QsaAttnPrepJoinedDirectKvCore` (1 graph, 2D-grid joined QKV prep with direct KV-cache write):
//!      - `qsa_attn_prep_joined_direct_kv_kraw_idxq_bf16`

const fusion = @import("quickgroup_fusion");
const decoder_hooks = @import("quant_decoder_hooks");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;

pub const HQ: u32 = 16;
pub const HKV: u32 = 2;
pub const GQA: u32 = 8;
pub const HEAD_DIM: u32 = 256;
pub const OUT_DIM: u32 = HQ * HEAD_DIM; // 4096
pub const IDX_HEADS: u32 = 4;
pub const IDX_DIM: u32 = 128;
pub const ROPE_DIM: u32 = 64;
pub const STANDALONE_Q_STRIDE: u32 = 8192;
pub const JOINED_Q_STRIDE: u32 = 9856;
/// Rule 2: M/SQ strictly restricted to 1..8 (single owner in Slice 1 `quant_decoder_hooks`).
pub const MAX_VERIFY_ROWS: u32 = decoder_hooks.MAX_DECODE_VERIFY_M;
/// Rule 1: single-owner reduction orders from Slice 1 `quant_decoder_hooks`.
pub const MERGE_GATE_REDUCTION_ORDER: decoder_hooks.ReductionOrder = .qsa_merge_gate_simd32;
pub const DENSE_VERIFY_REDUCTION_ORDER: decoder_hooks.ReductionOrder = .qsa_dense_verify_coop_asc;
pub const DENSE_SDPA_TWO_PASS_KEYS: u32 = 1024;
pub const DENSE_SDPA_MAX_KEYS: u32 = 16384;
pub const DENSE_SDPA_P1_BLOCKS: u32 = 32;
pub const DENSE_SDPA_P2_BLOCKS: u32 = 128;
pub const MAX_DENSE_VERIFY_KV_POS: u32 = 2051; // kv_pos < 2052
pub const MAX_MERGE_SPLITS: u32 = 128;

pub const MERGE_GATE_BF16_SMEM_BYTES: u32 = 528;
pub const MERGE_GATE_FWHT_SMEM_BYTES: u32 = 1040;
pub const DENSE_SDPA_COMBINE_BF16_SMEM_BYTES: u32 = 64 * 32 * 4; // 8192 B (4-way D-split swizzled transpose)
pub const DENSE_SDPA_COMBINE_FWHT_SMEM_BYTES: u32 = DENSE_SDPA_COMBINE_BF16_SMEM_BYTES + 512; // 8704 B (swizzled transpose + stage[256] bf16)
pub const ATTN_PREP_JOINED_DIRECT_KV_SMEM_BYTES: u32 = 16;

pub const UnifiedGraphEntry = struct {
    graph: tree.Graph,
    unserved_math_mode: []const u8 = "mlx_safe",
};

const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_I32: c.ValueType = .{ .dtype = .int32 };
const VT_U32: c.ValueType = .{ .dtype = .uint32 };
const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };

const ALL_DTYPES = [_]c.DType{ .float32, .bfloat16, .int32, .uint32 };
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
    .{ .m = 1, .n = HEAD_DIM, .k = IDX_DIM },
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
};

const MAP_SLOTS: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES,
        .accepted_type_pairs = &ALL_TYPE_PAIRS,
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CTX,
        .operand_constraints = CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES,
        .accepted_type_pairs = &ALL_TYPE_PAIRS,
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CTX,
        .operand_constraints = CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

fn refStub(comptime tag: []const u8) *const fn (*tree.CpuRefContext) anyerror!void {
    return struct {
        fn run(ctx: *tree.CpuRefContext) anyerror!void {
            try ctx.record(tag);
        }
    }.run;
}

fn bufRo(comptime name: []const u8, comptime vt: c.ValueType) c.OperandDecl {
    return .{
        .name = name,
        .spec = .{ .buffer_ro = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .row } },
        .required = true,
    };
}

fn bufWo(comptime name: []const u8, comptime vt: c.ValueType) c.OperandDecl {
    return .{
        .name = name,
        .spec = .{ .buffer_wo = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .row } },
        .required = true,
    };
}

fn bufRw(comptime name: []const u8, comptime vt: c.ValueType) c.OperandDecl {
    return .{
        .name = name,
        .spec = .{ .buffer_rw = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .row } },
        .required = true,
    };
}

const MERGE_GATE_HDR = "qsa/qsa_merge_gate_unified_core.qkh.hpp";
const DENSE_SDPA_UNIFIED_HDR = "qsa/qsa_dense_sdpa_unified_core.qkh.hpp";
const POOL_K_TAIL_HDR = "qsa/qsa_pool_k_prep_with_tail_core.qkh.hpp";
const KV_APPEND_REQUESTS_HDR = "qsa/qsa_kv_append_requests_core.qkh.hpp";
const PREP_DIRECT_KV_HDR = "qsa/qsa_attn_prep_joined_direct_kv_core.qkh.hpp";

// ── Shared Swappable Output Epilogue Store Nodes (2 stores, 1 owner) ─────────

pub const node_attn_out_bf16_store: tree.KernelNode = tree.KernelNode.init(
    "qsa_attn_out_bf16_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{bufWo("out", VT_BF16)},
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "AttnOutBf16Store",
        .cpp_header = MERGE_GATE_HDR,
    },
    refStub("AttnOutBf16Store"),
    METAL_ONLY,
    null,
    null,
);

pub const node_attn_out_fwht256_rot_store: tree.KernelNode = tree.KernelNode.init(
    "qsa_attn_out_fwht256_rot_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{bufWo("x_rot", VT_BF16)},
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "AttnOutFwht256RotStore",
        .cpp_header = MERGE_GATE_HDR,
    },
    refStub("AttnOutFwht256RotStore"),
    METAL_ONLY,
    null,
    null,
);

// ── 1. `QsaDecodeMergeGateCore` Graphs (2 epilogue variants) ─────────────────

pub const node_qsa_decode_merge_gate_loader: tree.KernelNode = tree.KernelNode.init(
    "qsa_decode_merge_gate_loader",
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
            bufRo("pacc", VT_F32),
            bufRo("pml", VT_F32),
            bufRo("gate_in", VT_BF16),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "QsaDecodeMergeGateLoader",
        .cpp_header = MERGE_GATE_HDR,
    },
    refStub("QsaDecodeMergeGateLoader"),
    METAL_ONLY,
    null,
    null,
);

fn makeMergeGateGraph(
    comptime id: []const u8,
    comptime store: *const tree.KernelNode,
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
                        .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = HEAD_DIM,
                    .cpp_symbol = "QsaDecodeMergeGateCore",
                    .cpp_header = MERGE_GATE_HDR,
                },
                CONSTRAINTS,
                smem_bytes,
                refStub("QsaDecodeMergeGateCore"),
                METAL_ONLY,
                .{ .in = &node_qsa_decode_merge_gate_loader, .store = store },
                MAP_SLOTS,
            ),
        },
    };
}

pub const graph_qsa_decode_merge_gate_bf16 =
    makeMergeGateGraph("qsa_decode_merge_gate_bf16", &node_attn_out_bf16_store, MERGE_GATE_BF16_SMEM_BYTES);
pub const graph_qsa_decode_merge_gate_rot_bf16 =
    makeMergeGateGraph("qsa_decode_merge_gate_rot_bf16", &node_attn_out_fwht256_rot_store, MERGE_GATE_FWHT_SMEM_BYTES);

// ── 2. `AttnGateEpilogueUnifiedCore` Graphs (2 epilogue variants) ────────────

pub const node_qsa_attn_gate_epi_loader: tree.KernelNode = tree.KernelNode.init(
    "qsa_attn_gate_epi_loader",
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
            bufRo("attn_out", VT_BF16),
            bufRo("gate_in", VT_BF16),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "AttnGateEpilogueLoader",
        .cpp_header = MERGE_GATE_HDR,
    },
    refStub("AttnGateEpilogueLoader"),
    METAL_ONLY,
    null,
    null,
);

fn makeGateEpiGraph(comptime id: []const u8, comptime store: *const tree.KernelNode) tree.Graph {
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
                        .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = HEAD_DIM,
                    .cpp_symbol = "AttnGateEpilogueUnifiedCore",
                    .cpp_header = MERGE_GATE_HDR,
                },
                CONSTRAINTS,
                0,
                refStub("AttnGateEpilogueUnifiedCore"),
                METAL_ONLY,
                .{ .in = &node_qsa_attn_gate_epi_loader, .store = store },
                MAP_SLOTS,
            ),
        },
    };
}

pub const graph_qsa_attn_gate_epi_bf16 = makeGateEpiGraph("qsa_attn_gate_epi_bf16", &node_attn_out_bf16_store);
pub const graph_qsa_attn_gate_epi_rot_bf16 = makeGateEpiGraph("qsa_attn_gate_epi_rot_bf16", &node_attn_out_fwht256_rot_store);

// ── 3. Unified Split-K Dense SDPA Chains & Combine Graphs (14 graphs) ────────

fn makeDenseSdpaChainsLoader(
    comptime id: []const u8,
    comptime sym: []const u8,
    comptime has_tree: bool,
    comptime has_sep_cand: bool,
) tree.KernelNode {
    const ops = if (has_sep_cand and has_tree)
        &[_]c.OperandDecl{
            bufRo("queries", VT_BF16),
            bufRo("keys", VT_BF16),
            bufRo("values", VT_BF16),
            bufRo("k_cand", VT_BF16),
            bufRo("v_cand", VT_BF16),
            bufRo("tree_mask", VT_U32),
        }
    else if (has_sep_cand)
        &[_]c.OperandDecl{
            bufRo("queries", VT_BF16),
            bufRo("keys", VT_BF16),
            bufRo("values", VT_BF16),
            bufRo("k_cand", VT_BF16),
            bufRo("v_cand", VT_BF16),
        }
    else if (has_tree)
        &[_]c.OperandDecl{
            bufRo("queries", VT_BF16),
            bufRo("keys", VT_BF16),
            bufRo("values", VT_BF16),
            bufRo("tree_mask", VT_U32),
        }
    else
        &[_]c.OperandDecl{
            bufRo("queries", VT_BF16),
            bufRo("keys", VT_BF16),
            bufRo("values", VT_BF16),
        };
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
            .operands = ops,
            .needs_context = COL_CTX,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = HEAD_DIM,
            .cpp_symbol = sym,
            .cpp_header = DENSE_SDPA_UNIFIED_HDR,
        },
        refStub(sym),
        METAL_ONLY,
        null,
        null,
    );
}

pub const node_qsa_dense_sdpa_u_p1_chains_in = makeDenseSdpaChainsLoader("qsa_dense_sdpa_u_p1_chains_in", "AttnDenseSdpaUnifiedP1ChainsHook", false, false);
pub const node_qsa_dense_sdpa_u_p2_chains_in = makeDenseSdpaChainsLoader("qsa_dense_sdpa_u_p2_chains_in", "AttnDenseSdpaUnifiedP2ChainsHook", false, false);
pub const node_qsa_dense_sdpa_u_p1_sep_chains_in = makeDenseSdpaChainsLoader("qsa_dense_sdpa_u_p1_sep_chains_in", "AttnDenseSdpaUnifiedP1SepChainsHook", false, true);
pub const node_qsa_dense_sdpa_u_p1_sep_tree_chains_in = makeDenseSdpaChainsLoader("qsa_dense_sdpa_u_p1_sep_tree_chains_in", "AttnDenseSdpaUnifiedP1SepTreeChainsHook", true, true);

pub const node_qsa_dense_sdpa_u_p1_chains_store: tree.KernelNode = tree.KernelNode.init(
    "qsa_dense_sdpa_u_p1_chains_store",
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
            bufWo("maxs", VT_F32),
            bufWo("sums", VT_F32),
            bufWo("outs", VT_F32),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "AttnDenseSdpaUnifiedP1ChainsStore",
        .cpp_header = DENSE_SDPA_UNIFIED_HDR,
    },
    refStub("AttnDenseSdpaUnifiedP1ChainsStore"),
    METAL_ONLY,
    null,
    null,
);

pub const node_qsa_dense_sdpa_u_p2_chains_store: tree.KernelNode = tree.KernelNode.init(
    "qsa_dense_sdpa_u_p2_chains_store",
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
            bufWo("partials", VT_BF16),
            bufWo("sums", VT_F32),
            bufWo("maxs", VT_F32),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "AttnDenseSdpaUnifiedP2ChainsStore",
        .cpp_header = DENSE_SDPA_UNIFIED_HDR,
    },
    refStub("AttnDenseSdpaUnifiedP2ChainsStore"),
    METAL_ONLY,
    null,
    null,
);

fn makeDenseSdpaChainsGraph(
    comptime id: []const u8,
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
                    .granularity = .row_segment,
                    .supported_tiles = &TILES,
                    .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        .{ .name = "rows", .spec = .scalar_u32, .required = true },
                        .{ .name = "n_keys", .spec = .scalar_u32, .required = true },
                        .{ .name = "kv_pos", .spec = .scalar_u32, .required = true },
                        .{ .name = "kv_max_seq", .spec = .scalar_u32, .required = true },
                        .{ .name = "cand_kv_cap", .spec = .scalar_u32, .required = true },
                        .{ .name = "h_total", .spec = .scalar_u32, .required = true },
                        .{ .name = "scale", .spec = .scalar_f32, .required = true },
                        .{ .name = "q_row_off", .spec = .scalar_u32, .required = true },
                        .{ .name = "q_total_rows", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = HEAD_DIM,
                    .cpp_symbol = "AttnDenseSdpaUnifiedChainsCore",
                    .cpp_header = DENSE_SDPA_UNIFIED_HDR,
                },
                CONSTRAINTS,
                0,
                refStub("AttnDenseSdpaUnifiedChainsCore"),
                METAL_ONLY,
                .{ .in = in_node, .store = store_node },
                MAP_SLOTS,
            ),
        },
    };
}

pub const graph_qsa_dense_sdpa_u_p1_chains_bf16 =
    makeDenseSdpaChainsGraph("qsa_dense_sdpa_u_p1_chains_bf16", &node_qsa_dense_sdpa_u_p1_chains_in, &node_qsa_dense_sdpa_u_p1_chains_store);
pub const graph_qsa_dense_sdpa_u_p2_chains_bf16 =
    makeDenseSdpaChainsGraph("qsa_dense_sdpa_u_p2_chains_bf16", &node_qsa_dense_sdpa_u_p2_chains_in, &node_qsa_dense_sdpa_u_p2_chains_store);
pub const graph_qsa_dense_sdpa_u_p1_sep_chains_bf16 =
    makeDenseSdpaChainsGraph("qsa_dense_sdpa_u_p1_sep_chains_bf16", &node_qsa_dense_sdpa_u_p1_sep_chains_in, &node_qsa_dense_sdpa_u_p1_chains_store);
pub const graph_qsa_dense_sdpa_u_p1_sep_tree_chains_bf16 =
    makeDenseSdpaChainsGraph("qsa_dense_sdpa_u_p1_sep_tree_chains_bf16", &node_qsa_dense_sdpa_u_p1_sep_tree_chains_in, &node_qsa_dense_sdpa_u_p1_chains_store);

pub const node_qsa_dense_sdpa_u_p1_combine_in: tree.KernelNode = tree.KernelNode.init(
    "qsa_dense_sdpa_u_p1_combine_in",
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
            bufRo("maxs", VT_F32),
            bufRo("sums", VT_F32),
            bufRo("outs", VT_F32),
            bufRo("gate_in", VT_BF16),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "AttnDenseSdpaUnifiedP1CombineHook",
        .cpp_header = DENSE_SDPA_UNIFIED_HDR,
    },
    refStub("AttnDenseSdpaUnifiedP1CombineHook"),
    METAL_ONLY,
    null,
    null,
);

pub const node_qsa_dense_sdpa_u_p2_combine_in: tree.KernelNode = tree.KernelNode.init(
    "qsa_dense_sdpa_u_p2_combine_in",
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
            bufRo("partials", VT_BF16),
            bufRo("sums", VT_F32),
            bufRo("maxs", VT_F32),
            bufRo("gate_in", VT_BF16),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "AttnDenseSdpaUnifiedP2CombineHook",
        .cpp_header = DENSE_SDPA_UNIFIED_HDR,
    },
    refStub("AttnDenseSdpaUnifiedP2CombineHook"),
    METAL_ONLY,
    null,
    null,
);

fn makeDenseSdpaCombineGraph(
    comptime id: []const u8,
    comptime in_node: *const tree.KernelNode,
    comptime store_node: *const tree.KernelNode,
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
                        .{ .name = "out_total_rows", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = HEAD_DIM,
                    .cpp_symbol = "AttnDenseSdpaUnifiedCombineCore",
                    .cpp_header = DENSE_SDPA_UNIFIED_HDR,
                },
                CONSTRAINTS,
                smem_bytes,
                refStub("AttnDenseSdpaUnifiedCombineCore"),
                METAL_ONLY,
                .{ .in = in_node, .store = store_node },
                MAP_SLOTS,
            ),
        },
    };
}

pub const graph_qsa_dense_sdpa_u_p1_combine_bf16 =
    makeDenseSdpaCombineGraph("qsa_dense_sdpa_u_p1_combine_bf16", &node_qsa_dense_sdpa_u_p1_combine_in, &node_attn_out_bf16_store, DENSE_SDPA_COMBINE_BF16_SMEM_BYTES);
pub const graph_qsa_dense_sdpa_u_p1_combine_rot_bf16 =
    makeDenseSdpaCombineGraph("qsa_dense_sdpa_u_p1_combine_rot_bf16", &node_qsa_dense_sdpa_u_p1_combine_in, &node_attn_out_fwht256_rot_store, DENSE_SDPA_COMBINE_FWHT_SMEM_BYTES);
pub const graph_qsa_dense_sdpa_u_p2_combine_bf16 =
    makeDenseSdpaCombineGraph("qsa_dense_sdpa_u_p2_combine_bf16", &node_qsa_dense_sdpa_u_p2_combine_in, &node_attn_out_bf16_store, DENSE_SDPA_COMBINE_BF16_SMEM_BYTES);

// ── 4. `QsaPoolKPrepWithTailCore` Graph ──────────────────────────────────────

pub const node_qsa_pool_k_tail_loader: tree.KernelNode = tree.KernelNode.init(
    "qsa_pool_k_tail_loader",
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
            bufRw("raw_tail", VT_BF16),
            bufRo("k_raw", VT_BF16),
            bufRo("norm_w", VT_BF16),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = IDX_DIM,
        .cpp_symbol = "QsaPoolKPrepWithTailLoader",
        .cpp_header = POOL_K_TAIL_HDR,
    },
    refStub("QsaPoolKPrepWithTailLoader"),
    METAL_ONLY,
    null,
    null,
);

pub const node_qsa_pool_k_tail_store: tree.KernelNode = tree.KernelNode.init(
    "qsa_pool_k_tail_store",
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
            bufRw("k_pool", VT_BF16),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = IDX_DIM,
        .cpp_symbol = "QsaPoolKPrepWithTailStore",
        .cpp_header = POOL_K_TAIL_HDR,
    },
    refStub("QsaPoolKPrepWithTailStore"),
    METAL_ONLY,
    null,
    null,
);

pub const graph_qsa_pool_k_prep_with_tail_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qsa_pool_k_prep_with_tail_bf16",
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
                    .{ .name = "t_len", .spec = .scalar_u32, .required = true },
                    .{ .name = "k_commit", .spec = .scalar_u32, .required = true },
                    .{ .name = "n_blocks", .spec = .scalar_u32, .required = true },
                    .{ .name = "rem", .spec = .scalar_u32, .required = true },
                    .{ .name = "nb_cached", .spec = .scalar_u32, .required = true },
                    .{ .name = "pos_base", .spec = .scalar_u32, .required = true },
                    .{ .name = "eps_bits", .spec = .scalar_u32, .required = true },
                    .{ .name = "log2_base_bits", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = IDX_DIM,
                .cpp_symbol = "QsaPoolKPrepWithTailCore",
                .cpp_header = POOL_K_TAIL_HDR,
            },
            CONSTRAINTS,
            0,
            refStub("QsaPoolKPrepWithTailCore"),
            METAL_ONLY,
            .{ .in = &node_qsa_pool_k_tail_loader, .store = &node_qsa_pool_k_tail_store },
            MAP_SLOTS,
        ),
    },
};

pub const node_qsa_pool_k_tail_angles_loader: tree.KernelNode = tree.KernelNode.init(
    "qsa_pool_k_tail_angles_loader",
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
            bufRw("raw_tail", VT_BF16),
            bufRo("k_raw", VT_BF16),
            bufRo("norm_w", VT_BF16),
            bufRo("angles", VT_F32),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = IDX_DIM,
        .cpp_symbol = "QsaPoolKPrepWithTailAnglesLoader",
        .cpp_header = POOL_K_TAIL_HDR,
    },
    refStub("QsaPoolKPrepWithTailAnglesLoader"),
    METAL_ONLY,
    null,
    null,
);

pub const graph_qsa_pool_k_prep_with_tail_angles_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qsa_pool_k_prep_with_tail_angles_bf16",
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
                    .{ .name = "t_len", .spec = .scalar_u32, .required = true },
                    .{ .name = "k_commit", .spec = .scalar_u32, .required = true },
                    .{ .name = "n_blocks", .spec = .scalar_u32, .required = true },
                    .{ .name = "rem", .spec = .scalar_u32, .required = true },
                    .{ .name = "nb_cached", .spec = .scalar_u32, .required = true },
                    .{ .name = "eps_bits", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = IDX_DIM,
                .cpp_symbol = "QsaPoolKPrepWithTailCore",
                .cpp_header = POOL_K_TAIL_HDR,
            },
            CONSTRAINTS,
            0,
            refStub("QsaPoolKPrepWithTailCore"),
            METAL_ONLY,
            .{ .in = &node_qsa_pool_k_tail_angles_loader, .store = &node_qsa_pool_k_tail_store },
            MAP_SLOTS,
        ),
    },
};

pub const node_qsa_pool_k_tail_dyn_loader: tree.KernelNode = tree.KernelNode.init(
    "qsa_pool_k_tail_dyn_loader",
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
            bufRw("raw_tail", VT_BF16),
            bufRo("k_raw", VT_BF16),
            bufRo("norm_w", VT_BF16),
            bufRo("n_path", VT_I32),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = IDX_DIM,
        .cpp_symbol = "QsaPoolKPrepWithTailDynLoader",
        .cpp_header = POOL_K_TAIL_HDR,
    },
    refStub("QsaPoolKPrepWithTailDynLoader"),
    METAL_ONLY,
    null,
    null,
);

pub const graph_qsa_pool_k_prep_with_tail_dyn_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qsa_pool_k_prep_with_tail_dyn_bf16",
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
                    .{ .name = "t_len", .spec = .scalar_u32, .required = true },
                    .{ .name = "active_len", .spec = .scalar_u32, .required = true },
                    .{ .name = "nb_cached", .spec = .scalar_u32, .required = true },
                    .{ .name = "pool_cap", .spec = .scalar_u32, .required = true },
                    .{ .name = "pos_base", .spec = .scalar_u32, .required = true },
                    .{ .name = "eps_bits", .spec = .scalar_u32, .required = true },
                    .{ .name = "log2_base_bits", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = IDX_DIM,
                .cpp_symbol = "QsaPoolKPrepWithTailCore",
                .cpp_header = POOL_K_TAIL_HDR,
            },
            CONSTRAINTS,
            0,
            refStub("QsaPoolKPrepWithTailCore"),
            METAL_ONLY,
            .{ .in = &node_qsa_pool_k_tail_dyn_loader, .store = &node_qsa_pool_k_tail_store },
            MAP_SLOTS,
        ),
    },
};

// ── 4b. Commit for many requests in one launch (`many_requests.zig`) ─────────

pub const node_qsa_pool_k_tail_requests_loader: tree.KernelNode = tree.KernelNode.init(
    "qsa_pool_k_tail_requests_loader",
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
            bufRw("raw_tail", VT_BF16),
            bufRo("k_raw", VT_BF16),
            bufRo("norm_w", VT_BF16),
            bufRo("requests", VT_U32),
            bufRo("acc_lens", VT_I32),
            bufRo("path", VT_I32),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = IDX_DIM,
        .cpp_symbol = "QsaPoolKPrepWithTailRequestsLoader",
        .cpp_header = POOL_K_TAIL_HDR,
    },
    refStub("QsaPoolKPrepWithTailRequestsLoader"),
    METAL_ONLY,
    null,
    null,
);

pub const graph_qsa_pool_k_prep_with_tail_requests_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qsa_pool_k_prep_with_tail_requests_bf16",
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
                    .{ .name = "tail_cap", .spec = .scalar_u32, .required = true },
                    .{ .name = "pool_cap", .spec = .scalar_u32, .required = true },
                    .{ .name = "eps_bits", .spec = .scalar_u32, .required = true },
                    .{ .name = "log2_base_bits", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = IDX_DIM,
                .cpp_symbol = "QsaPoolKPrepWithTailCore",
                .cpp_header = POOL_K_TAIL_HDR,
            },
            CONSTRAINTS,
            0,
            refStub("QsaPoolKPrepWithTailCore"),
            METAL_ONLY,
            .{ .in = &node_qsa_pool_k_tail_requests_loader, .store = &node_qsa_pool_k_tail_store },
            MAP_SLOTS,
        ),
    },
};

pub const node_qsa_kv_append_requests_loader: tree.KernelNode = tree.KernelNode.init(
    "qsa_kv_append_requests_loader",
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
            bufRo("k_new", VT_BF16),
            bufRo("v_new", VT_BF16),
            bufRo("requests", VT_U32),
            bufRo("acc_lens", VT_I32),
            bufRo("path", VT_I32),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "QsaKvAppendRequestsLoader",
        .cpp_header = KV_APPEND_REQUESTS_HDR,
    },
    refStub("QsaKvAppendRequestsLoader"),
    METAL_ONLY,
    null,
    null,
);

pub const node_qsa_kv_append_requests_store: tree.KernelNode = tree.KernelNode.init(
    "qsa_kv_append_requests_store",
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
            bufRw("k_pool", VT_BF16),
            bufRw("v_pool", VT_BF16),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "QsaKvAppendRequestsStore",
        .cpp_header = KV_APPEND_REQUESTS_HDR,
    },
    refStub("QsaKvAppendRequestsStore"),
    METAL_ONLY,
    null,
    null,
);

pub const graph_qsa_kv_append_requests_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qsa_kv_append_requests_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "hkv", .spec = .scalar_u32, .required = true },
                    .{ .name = "m_tot", .spec = .scalar_u32, .required = true },
                    .{ .name = "kv_cap", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = HEAD_DIM,
                .cpp_symbol = "QsaKvAppendRequestsCore",
                .cpp_header = KV_APPEND_REQUESTS_HDR,
            },
            CONSTRAINTS,
            0,
            refStub("QsaKvAppendRequestsCore"),
            METAL_ONLY,
            .{ .in = &node_qsa_kv_append_requests_loader, .store = &node_qsa_kv_append_requests_store },
            MAP_SLOTS,
        ),
    },
};

// ── 5. `QsaAttnPrepJoinedDirectKvCore` Graph (`kraw_idxq`) ────────────────────

pub const node_qsa_prep_direct_kv_kraw_idxq_loader: tree.KernelNode = tree.KernelNode.init(
    "qsa_prep_direct_kv_kraw_idxq_loader",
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
            bufRo("j_all", VT_BF16),
            bufRo("qw", VT_BF16),
            bufRo("kw", VT_BF16),
            bufRo("iqw", VT_BF16),
            bufRo("angles", VT_F32),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "QsaAttnPrepJoinedDirectKvKrawIdxQLoader",
        .cpp_header = PREP_DIRECT_KV_HDR,
    },
    refStub("QsaAttnPrepJoinedDirectKvKrawIdxQLoader"),
    METAL_ONLY,
    null,
    null,
);

pub const node_qsa_prep_direct_kv_kraw_idxq_store: tree.KernelNode = tree.KernelNode.init(
    "qsa_prep_direct_kv_kraw_idxq_store",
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
            bufWo("oq", VT_BF16),
            bufRw("kv_k_cache", VT_BF16),
            bufRw("kv_v_cache", VT_BF16),
            bufWo("ok_raw", VT_BF16),
            bufWo("oq_idx", VT_BF16),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "QsaAttnPrepJoinedDirectKvKrawIdxQStore",
        .cpp_header = PREP_DIRECT_KV_HDR,
    },
    refStub("QsaAttnPrepJoinedDirectKvKrawIdxQStore"),
    METAL_ONLY,
    null,
    null,
);

fn makePrepDirectKvGraph(
    comptime id: []const u8,
    comptime loader: *const tree.KernelNode,
    comptime store: *const tree.KernelNode,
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
                        .{ .name = "seq_len", .spec = .scalar_u32, .required = true },
                        .{ .name = "kv_write_off", .spec = .scalar_u32, .required = true },
                        .{ .name = "kv_max_seq", .spec = .scalar_u32, .required = true },
                        .{ .name = "eps_bits", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = HEAD_DIM,
                    .cpp_symbol = "QsaAttnPrepJoinedDirectKvCore",
                    .cpp_header = PREP_DIRECT_KV_HDR,
                },
                CONSTRAINTS,
                ATTN_PREP_JOINED_DIRECT_KV_SMEM_BYTES,
                refStub("QsaAttnPrepJoinedDirectKvCore"),
                METAL_ONLY,
                .{ .in = loader, .store = store },
                MAP_SLOTS,
            ),
        },
    };
}

pub const graph_qsa_attn_prep_joined_direct_kv_kraw_idxq_bf16 = makePrepDirectKvGraph(
    "qsa_attn_prep_joined_direct_kv_kraw_idxq_bf16",
    &node_qsa_prep_direct_kv_kraw_idxq_loader,
    &node_qsa_prep_direct_kv_kraw_idxq_store,
);

// ── Single-owner graph registry & ABI-derived host Params types ──────────────

pub const GRAPHS = [_]UnifiedGraphEntry{
    .{ .graph = graph_qsa_decode_merge_gate_bf16 },
    .{ .graph = graph_qsa_decode_merge_gate_rot_bf16 },
    .{ .graph = graph_qsa_attn_gate_epi_bf16 },
    .{ .graph = graph_qsa_attn_gate_epi_rot_bf16 },
    .{ .graph = graph_qsa_dense_sdpa_u_p1_chains_bf16 },
    .{ .graph = graph_qsa_dense_sdpa_u_p2_chains_bf16 },
    .{ .graph = graph_qsa_dense_sdpa_u_p1_sep_chains_bf16 },
    .{ .graph = graph_qsa_dense_sdpa_u_p1_sep_tree_chains_bf16 },
    .{ .graph = graph_qsa_dense_sdpa_u_p1_combine_bf16 },
    .{ .graph = graph_qsa_dense_sdpa_u_p1_combine_rot_bf16 },
    .{ .graph = graph_qsa_dense_sdpa_u_p2_combine_bf16 },
    .{ .graph = graph_qsa_pool_k_prep_with_tail_bf16 },
    .{ .graph = graph_qsa_pool_k_prep_with_tail_angles_bf16 },
    .{ .graph = graph_qsa_pool_k_prep_with_tail_dyn_bf16 },
    .{ .graph = graph_qsa_pool_k_prep_with_tail_requests_bf16 },
    .{ .graph = graph_qsa_kv_append_requests_bf16 },
    .{ .graph = graph_qsa_attn_prep_joined_direct_kv_kraw_idxq_bf16 },
};

pub const DecodeMergeGateParams = params.HostParamsType(graph_qsa_decode_merge_gate_bf16.single);
pub const AttnGateEpiParams = params.HostParamsType(graph_qsa_attn_gate_epi_bf16.single);
pub const DenseSdpaUnifiedChainsParams = params.HostParamsType(graph_qsa_dense_sdpa_u_p1_chains_bf16.single);
pub const DenseSdpaUnifiedCombineParams = params.HostParamsType(graph_qsa_dense_sdpa_u_p1_combine_bf16.single);
pub const PoolKPrepWithTailParams = params.HostParamsType(graph_qsa_pool_k_prep_with_tail_bf16.single);
pub const PoolKPrepWithTailAnglesParams = params.HostParamsType(graph_qsa_pool_k_prep_with_tail_angles_bf16.single);
pub const PoolKPrepWithTailDynParams = params.HostParamsType(graph_qsa_pool_k_prep_with_tail_dyn_bf16.single);
pub const PoolKPrepWithTailRequestsParams = params.HostParamsType(graph_qsa_pool_k_prep_with_tail_requests_bf16.single);
pub const KvAppendRequestsParams = params.HostParamsType(graph_qsa_kv_append_requests_bf16.single);
pub const AttnPrepJoinedDirectKvParams = params.HostParamsType(graph_qsa_attn_prep_joined_direct_kv_kraw_idxq_bf16.single);

comptime {
    if (GRAPHS.len != 17) @compileError("unified_graphs.GRAPHS must contain exactly 17 unified QSA graphs");
    const checks = [_]struct { g: tree.Graph, sz: usize }{
        .{ .g = graph_qsa_decode_merge_gate_bf16, .sz = @sizeOf(DecodeMergeGateParams) },
        .{ .g = graph_qsa_decode_merge_gate_rot_bf16, .sz = @sizeOf(DecodeMergeGateParams) },
        .{ .g = graph_qsa_attn_gate_epi_bf16, .sz = @sizeOf(AttnGateEpiParams) },
        .{ .g = graph_qsa_attn_gate_epi_rot_bf16, .sz = @sizeOf(AttnGateEpiParams) },
        .{ .g = graph_qsa_dense_sdpa_u_p1_chains_bf16, .sz = @sizeOf(DenseSdpaUnifiedChainsParams) },
        .{ .g = graph_qsa_dense_sdpa_u_p2_chains_bf16, .sz = @sizeOf(DenseSdpaUnifiedChainsParams) },
        .{ .g = graph_qsa_dense_sdpa_u_p1_sep_chains_bf16, .sz = @sizeOf(DenseSdpaUnifiedChainsParams) },
        .{ .g = graph_qsa_dense_sdpa_u_p1_sep_tree_chains_bf16, .sz = @sizeOf(DenseSdpaUnifiedChainsParams) },
        .{ .g = graph_qsa_dense_sdpa_u_p1_combine_bf16, .sz = @sizeOf(DenseSdpaUnifiedCombineParams) },
        .{ .g = graph_qsa_dense_sdpa_u_p1_combine_rot_bf16, .sz = @sizeOf(DenseSdpaUnifiedCombineParams) },
        .{ .g = graph_qsa_dense_sdpa_u_p2_combine_bf16, .sz = @sizeOf(DenseSdpaUnifiedCombineParams) },
        .{ .g = graph_qsa_pool_k_prep_with_tail_bf16, .sz = @sizeOf(PoolKPrepWithTailParams) },
        .{ .g = graph_qsa_pool_k_prep_with_tail_angles_bf16, .sz = @sizeOf(PoolKPrepWithTailAnglesParams) },
        .{ .g = graph_qsa_pool_k_prep_with_tail_dyn_bf16, .sz = @sizeOf(PoolKPrepWithTailDynParams) },
        .{ .g = graph_qsa_pool_k_prep_with_tail_requests_bf16, .sz = @sizeOf(PoolKPrepWithTailRequestsParams) },
        .{ .g = graph_qsa_kv_append_requests_bf16, .sz = @sizeOf(KvAppendRequestsParams) },
        .{ .g = graph_qsa_attn_prep_joined_direct_kv_kraw_idxq_bf16, .sz = @sizeOf(AttnPrepJoinedDirectKvParams) },
    };
    for (checks) |ck| {
        @setEvalBranchQuota(200_000);
        const abi = params.deriveRootAbiLayout(ck.g.single, .metal);
        if (abi.params_size != ck.sz) {
            @compileError("Unified QSA Params ABI size mismatch for " ++ ck.g.single.id());
        }
    }
}
