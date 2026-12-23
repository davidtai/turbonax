// SPDX-License-Identifier: Apache-2.0
//! Composable Attention & KV kernel-group DAG graphs (`turbonax-attn`).
//!
//! Strictly separates Standard BF16 (`bf16/` — 7 graphs) and Fast 8-bit (`int8/` — 2 graphs):
//! - Standard BF16 (QSA sparse attention):
//!   - `qsa_score_bf16` (`SparseBlockScoreCore`, BF16 index scorer for Qwen4 BF16 route)
//!   - `qsa_gather_prefill_bf16` (`SparseGatherSdpaPrefillCore`, BF16 sparse prefill)
//!   - `qsa_select_topk` (`SparseSelectPackedCore`, served `tnx_qsa_select_packed` `TGS=512 K=512 DIGITS=11`)
//!   - `qsa_gather_decode_partial_bf16` (`SparseDecodePartsCore`, served `tnx_qsa_decode_parts` `GQA=8 CH=32`)
//!   - `qsa_gather_decode_merge_bf16` (`SparseDecodeMergeCore`, served `tnx_qsa_decode_merge` `NS=65`)
//!   - `qsa_tree_decode_batch_bf16` (`SparseTreeDecSoloMultiQCore`, served `tnx_qsa_tree_dec_solo_multiq` `GQA=8 NS=40 W=4`)
//!   - `qsa_score_decode_pooled_bf16` (`SparseScoreDecodePooledCore`, served `tnx_qsa_score_decode_extra`)
//! - Fast 8-bit:
//!   - `qsa_score_int8` (`SparseNaxScoreI8Core`, served `tnx_qsa_score_i8` `NSG=4 K12_MODE=3 OUT_T=f16`)
//!   - `int8_row_quant` (`Int8RowQuantCore`, served `msv_int8_quant_rows_contig` `SG=8 D=128 DIVIDE=1`)

const std = @import("std");
const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;

pub const Precision = enum(u8) {
    bf16,
    int8,
};

pub const GraphEntry = struct {
    graph: tree.Graph,
    precision: Precision,
    math_mode: []const u8 = "precise",
};

const ALL_DTYPES = [_]c.DType{ .float32, .bfloat16, .float16, .int8, .uint8, .uint32, .int32, .uint64 };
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
    .stencil_state = false,
};

const ROOT_CONSTRAINTS_12: c.OperandConstraints = .{
    .allowed_value_types = ALL_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS,
    .max_buffers = 12,
};

const SLOT_OPERAND_CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = ALL_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS,
    .max_buffers = 4,
};

const TILE_ATTN = [_]c.TileShape{
    .{ .m = 16, .n = 16, .k = 16 },
};

const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };

const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_F16: c.ValueType = .{ .dtype = .float16 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_I8: c.ValueType = .{ .dtype = .int8 };
const VT_I32: c.ValueType = .{ .dtype = .int32 };
const VT_U32: c.ValueType = .{ .dtype = .uint32 };
const VT_U8: c.ValueType = .{ .dtype = .uint8 };

const CTX_COL_ONLY: c.ContextMask = .{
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

const CTX_SLOT_AVAIL: c.ContextMask = .{
    .row_idx = true,
    .col_idx = true,
    .k_idx = false,
    .batch_idx = true,
    .group_idx = true,
    .lane_idx = true,
    .warp_idx = true,
    .row_len = true,
    .head_idx = true,
};

const METAL_ONLY_BACKEND: c.BackendImpls = .{
    .metal = .{ .entry_symbol = "qs_fusion_metal", .source_file = "fusion_metal.qk.hpp" },
    .cuda = null,
    .hip = null,
    .rdna4_hsa = null,
};

fn makeSlotContracts(
    comptime in_vt: c.ValueType,
    comptime core_out_vt: c.ValueType,
    comptime store_out_vt: c.ValueType,
) tree.MapSlotContracts {
    return .{
        .in = .{
            .accepted_granularity = .row_segment,
            .accepted_tiles = &TILE_ATTN,
            .accepted_type_pairs = &.{.{ .in = in_vt, .out = in_vt }},
            .accepted_width_ratio = RATIO_1_1,
            .accepted_transforms = c.TransformSet.only_none,
            .available_context = CTX_SLOT_AVAIL,
            .operand_constraints = SLOT_OPERAND_CONSTRAINTS,
            .supports_load_before_prologue = false,
        },
        .store = .{
            .accepted_granularity = .row_segment,
            .accepted_tiles = &TILE_ATTN,
            .accepted_type_pairs = &.{.{ .in = core_out_vt, .out = store_out_vt }},
            .accepted_width_ratio = RATIO_1_1,
            .accepted_transforms = c.TransformSet.only_none,
            .available_context = CTX_SLOT_AVAIL,
            .operand_constraints = SLOT_OPERAND_CONSTRAINTS,
            .supports_load_before_prologue = false,
        },
    };
}

fn makeLoaderNode(
    comptime id: []const u8,
    comptime vt: c.ValueType,
    comptime buf_name: []const u8,
    comptime domain: c.IndexDomain,
    comptime cpp_symbol: []const u8,
    comptime cpp_header: []const u8,
    comptime cpu_ref: tree.CpuRefFn,
) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILE_ATTN,
            .type_pairs = &.{.{ .in = vt, .out = vt }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                .{ .name = buf_name, .spec = .{ .buffer_ro = .{ .value_type = vt, .addr_space = .device_global, .index_domain = domain } }, .required = true },
            },
            .needs_context = CTX_COL_ONLY,
            .load_schedule = .default,
            .block_m = 16,
            .block_k = 16,
            .cpp_symbol = cpp_symbol,
            .cpp_header = cpp_header,
        },
        cpu_ref,
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

fn makeStoreNode(
    comptime id: []const u8,
    comptime vt: c.ValueType,
    comptime buf_name: []const u8,
    comptime domain: c.IndexDomain,
    comptime cpp_symbol: []const u8,
    comptime cpp_header: []const u8,
    comptime cpu_ref: tree.CpuRefFn,
) tree.KernelNode {
    return makeConvertStoreNode(id, vt, vt, buf_name, domain, cpp_symbol, cpp_header, cpu_ref);
}

fn makeConvertStoreNode(
    comptime id: []const u8,
    comptime in_vt: c.ValueType,
    comptime out_vt: c.ValueType,
    comptime buf_name: []const u8,
    comptime domain: c.IndexDomain,
    comptime cpp_symbol: []const u8,
    comptime cpp_header: []const u8,
    comptime cpu_ref: tree.CpuRefFn,
) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILE_ATTN,
            .type_pairs = &.{.{ .in = in_vt, .out = out_vt }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                .{ .name = buf_name, .spec = .{ .buffer_wo = .{ .value_type = out_vt, .addr_space = .device_global, .index_domain = domain } }, .required = true },
            },
            .needs_context = CTX_COL_ONLY,
            .load_schedule = .default,
            .block_m = 16,
            .block_k = 16,
            .cpp_symbol = cpp_symbol,
            .cpp_header = cpp_header,
        },
        cpu_ref,
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

fn makeMapGraph(
    comptime id: []const u8,
    comptime in_vt: c.ValueType,
    comptime out_vt: c.ValueType,
    comptime root_operands: []const c.OperandDecl,
    comptime root_constraints: c.OperandConstraints,
    comptime smem_bytes: u32,
    comptime cpp_symbol: []const u8,
    comptime cpp_header: []const u8,
    comptime cpu_ref: tree.CpuRefFn,
    comptime in_node: *const tree.KernelNode,
    comptime store_node: *const tree.KernelNode,
) tree.Graph {
    return makeMapGraphConvert(id, in_vt, out_vt, out_vt, root_operands, root_constraints, smem_bytes, cpp_symbol, cpp_header, cpu_ref, in_node, store_node);
}

fn makeMapGraphConvert(
    comptime id: []const u8,
    comptime in_vt: c.ValueType,
    comptime core_out_vt: c.ValueType,
    comptime store_out_vt: c.ValueType,
    comptime root_operands: []const c.OperandDecl,
    comptime root_constraints: c.OperandConstraints,
    comptime smem_bytes: u32,
    comptime cpp_symbol: []const u8,
    comptime cpp_header: []const u8,
    comptime cpu_ref: tree.CpuRefFn,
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
                    .supported_tiles = &TILE_ATTN,
                    .type_pairs = &.{.{ .in = in_vt, .out = core_out_vt }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = root_operands,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 16,
                    .block_k = 16,
                    .cpp_symbol = cpp_symbol,
                    .cpp_header = cpp_header,
                },
                root_constraints,
                smem_bytes,
                cpu_ref,
                METAL_ONLY_BACKEND,
                .{
                    .in = in_node,
                    .store = store_node,
                },
                makeSlotContracts(in_vt, core_out_vt, store_out_vt),
            ),
        },
    };
}

fn makeRefFn(comptime tag: []const u8) tree.CpuRefFn {
    return struct {
        fn run(ctx: *tree.CpuRefContext) anyerror!void {
            try ctx.record(tag);
        }
    }.run;
}

// ── 1. QSA BF16 Prefill Helpers (`qsa_score_bf16`, `qsa_gather_prefill_bf16`) ──

pub const node_sparse_score_bf16_policy: tree.KernelNode = makeLoaderNode(
    "sparse_score_bf16_policy",
    VT_BF16,
    "q_idx",
    .tile,
    "SparseScoreBf16Policy",
    "attn/bf16/qsa.qkh.hpp",
    makeRefFn("sparse_score_bf16_policy"),
);

pub const node_sparse_score_store: tree.KernelNode = makeStoreNode(
    "sparse_score_store",
    VT_F32,
    "scores",
    .tile,
    "SparseScoreStore",
    "attn/bf16/qsa.qkh.hpp",
    makeRefFn("sparse_score_store"),
);

pub const node_sparse_gather_bf16_loader: tree.KernelNode = makeLoaderNode(
    "sparse_gather_bf16_loader",
    VT_BF16,
    "q",
    .tile,
    "SparseGatherBf16Loader",
    "attn/bf16/qsa.qkh.hpp",
    makeRefFn("sparse_gather_bf16_loader"),
);

pub const node_sparse_gather_bf16_store: tree.KernelNode = makeStoreNode(
    "sparse_gather_bf16_store",
    VT_BF16,
    "out",
    .tile,
    "SparseGatherBf16Store",
    "attn/bf16/qsa.qkh.hpp",
    makeRefFn("sparse_gather_bf16_store"),
);

const QSA_SCORE_BF16_OPERANDS = [_]c.OperandDecl{
    .{ .name = "k_pool", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "nb", .spec = .scalar_u32, .required = true },
    .{ .name = "s_len", .spec = .scalar_u32, .required = true },
    .{ .name = "h_idx", .spec = .scalar_u32, .required = true },
    .{ .name = "blk_size", .spec = .scalar_u32, .required = true },
    .{ .name = "q_offset", .spec = .scalar_u32, .required = true },
    .{ .name = "is_causal", .spec = .scalar_u32, .required = true },
};

const QSA_GATHER_PREFILL_OPERANDS = [_]c.OperandDecl{
    .{ .name = "k", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "v", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "blk_ids", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
    .{ .name = "hq", .spec = .scalar_u32, .required = true },
    .{ .name = "hkv", .spec = .scalar_u32, .required = true },
    .{ .name = "s_len", .spec = .scalar_u32, .required = true },
    .{ .name = "kv_len", .spec = .scalar_u32, .required = true },
    .{ .name = "d_head", .spec = .scalar_u32, .required = true },
    .{ .name = "ktop", .spec = .scalar_u32, .required = true },
    .{ .name = "blk_size", .spec = .scalar_u32, .required = true },
    .{ .name = "q_offset", .spec = .scalar_u32, .required = true },
    .{ .name = "local_tail", .spec = .scalar_u32, .required = true },
    .{ .name = "scale", .spec = .scalar_f32, .required = true },
    .{ .name = "k_s1", .spec = .scalar_u32, .required = true },
    .{ .name = "k_s2", .spec = .scalar_u32, .required = true },
    .{ .name = "v_s1", .spec = .scalar_u32, .required = true },
    .{ .name = "v_s2", .spec = .scalar_u32, .required = true },
};

pub const graph_qsa_score_bf16: tree.Graph = makeMapGraph(
    "qsa_score_bf16",
    VT_BF16,
    VT_F32,
    &QSA_SCORE_BF16_OPERANDS,
    ROOT_CONSTRAINTS_12,
    0,
    "SparseBlockScoreCore",
    "attn/bf16/qsa.qkh.hpp",
    makeRefFn("sparse_block_score_core"),
    &node_sparse_score_bf16_policy,
    &node_sparse_score_store,
);

pub const graph_qsa_gather_prefill_bf16: tree.Graph = makeMapGraph(
    "qsa_gather_prefill_bf16",
    VT_BF16,
    VT_BF16,
    &QSA_GATHER_PREFILL_OPERANDS,
    ROOT_CONSTRAINTS_12,
    0,
    "SparseGatherSdpaPrefillCore",
    "attn/bf16/qsa.qkh.hpp",
    makeRefFn("sparse_gather_sdpa_prefill_core"),
    &node_sparse_gather_bf16_loader,
    &node_sparse_gather_bf16_store,
);

// ── 2. Served Qwen4 QSA Cores (`attn/bf16/qsa_served.qkh.hpp`) ───────────────

pub const node_qsa_select_packed_loader: tree.KernelNode = makeLoaderNode(
    "qsa_select_packed_score_loader",
    VT_F32,
    "scores",
    .tile,
    "SparseSelectPackedScoreLoader",
    "attn/bf16/qsa_served.qkh.hpp",
    makeRefFn("qsa_select_packed_score_loader"),
);

pub const node_qsa_select_packed_store: tree.KernelNode = makeStoreNode(
    "qsa_select_packed_id_store",
    VT_I32,
    "ids",
    .indexed_list,
    "SparseSelectPackedIdStore",
    "attn/bf16/qsa_served.qkh.hpp",
    makeRefFn("qsa_select_packed_id_store"),
);

const QSA_SELECT_TOPK_OPERANDS = [_]c.OperandDecl{
    .{ .name = "seq_len", .spec = .scalar_u32, .required = true },
    .{ .name = "nb", .spec = .scalar_u32, .required = true },
    .{ .name = "q_offset", .spec = .scalar_u32, .required = true },
    .{ .name = "ratio", .spec = .scalar_u32, .required = true },
};

pub const graph_qsa_select_topk: tree.Graph = makeMapGraph(
    "qsa_select_topk",
    VT_F32,
    VT_I32,
    &QSA_SELECT_TOPK_OPERANDS,
    ROOT_CONSTRAINTS_12,
    8352,
    "SparseSelectPackedCore",
    "attn/bf16/qsa_served.qkh.hpp",
    makeRefFn("qsa_select_packed_core"),
    &node_qsa_select_packed_loader,
    &node_qsa_select_packed_store,
);

pub const node_qsa_nax_score_i8_loader: tree.KernelNode = makeLoaderNode(
    "qsa_nax_score_i8_loader",
    VT_I8,
    "q_q",
    .tile,
    "SparseNaxScoreI8Loader",
    "attn/bf16/qsa_served.qkh.hpp",
    makeRefFn("qsa_nax_score_i8_loader"),
);

pub const node_qsa_nax_score_i8_store: tree.KernelNode = makeConvertStoreNode(
    "qsa_nax_score_i8_half_store",
    VT_F32,
    VT_F16,
    "out",
    .tile,
    "SparseNaxScoreI8HalfStore",
    "attn/bf16/qsa_served.qkh.hpp",
    makeRefFn("qsa_nax_score_i8_half_store"),
);

const QSA_SCORE_INT8_OPERANDS = [_]c.OperandDecl{
    .{ .name = "q_s", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
    .{ .name = "pool_q", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "pool_s", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
    .{ .name = "q_tot_rows", .spec = .scalar_u32, .required = true },
    .{ .name = "q_row_off", .spec = .scalar_u32, .required = true },
    .{ .name = "nb", .spec = .scalar_u32, .required = true },
    .{ .name = "rows", .spec = .scalar_u32, .required = true },
    .{ .name = "causal_off", .spec = .scalar_u32, .required = true },
    .{ .name = "causal_ratio", .spec = .scalar_u32, .required = true },
    .{ .name = "nsh", .spec = .scalar_u32, .required = true },
};

pub const graph_qsa_score_int8: tree.Graph = makeMapGraphConvert(
    "qsa_score_int8",
    VT_I8,
    VT_F32,
    VT_F16,
    &QSA_SCORE_INT8_OPERANDS,
    ROOT_CONSTRAINTS_12,
    4224,
    "SparseNaxScoreI8Core",
    "attn/bf16/qsa_served.qkh.hpp",
    makeRefFn("qsa_nax_score_i8_core"),
    &node_qsa_nax_score_i8_loader,
    &node_qsa_nax_score_i8_store,
);

pub const node_qsa_decode_parts_loader: tree.KernelNode = makeLoaderNode(
    "qsa_decode_parts_kv_loader",
    VT_BF16,
    "q",
    .tile,
    "SparseDecodePartsKvLoader",
    "attn/bf16/qsa_served.qkh.hpp",
    makeRefFn("qsa_decode_parts_kv_loader"),
);

pub const node_qsa_decode_parts_store: tree.KernelNode = makeStoreNode(
    "qsa_decode_parts_store",
    VT_F32,
    "pacc",
    .tile,
    "SparseDecodePartsStore",
    "attn/bf16/qsa_served.qkh.hpp",
    makeRefFn("qsa_decode_parts_store"),
);

const QSA_GATHER_DECODE_PARTIAL_OPERANDS = [_]c.OperandDecl{
    .{ .name = "k", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "v", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "blocks", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
    .{ .name = "pml", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
    .{ .name = "ratio", .spec = .scalar_u32, .required = true },
    .{ .name = "k_len", .spec = .scalar_u32, .required = true },
    .{ .name = "kb", .spec = .scalar_u32, .required = true },
    .{ .name = "scale", .spec = .scalar_f32, .required = true },
    .{ .name = "ns", .spec = .scalar_u32, .required = true },
    .{ .name = "q_s1", .spec = .scalar_u32, .required = true },
    .{ .name = "q_s3", .spec = .scalar_u32, .required = true },
    .{ .name = "k_s1", .spec = .scalar_u32, .required = true },
    .{ .name = "k_s2", .spec = .scalar_u32, .required = true },
    .{ .name = "k_s3", .spec = .scalar_u32, .required = true },
    .{ .name = "v_s1", .spec = .scalar_u32, .required = true },
    .{ .name = "v_s2", .spec = .scalar_u32, .required = true },
    .{ .name = "v_s3", .spec = .scalar_u32, .required = true },
    .{ .name = "bl_s2", .spec = .scalar_u32, .required = true },
};

pub const graph_qsa_gather_decode_partial_bf16: tree.Graph = makeMapGraph(
    "qsa_gather_decode_partial_bf16",
    VT_BF16,
    VT_F32,
    &QSA_GATHER_DECODE_PARTIAL_OPERANDS,
    ROOT_CONSTRAINTS_12,
    0,
    "SparseDecodePartsCore",
    "attn/bf16/qsa_served.qkh.hpp",
    makeRefFn("qsa_decode_parts_core"),
    &node_qsa_decode_parts_loader,
    &node_qsa_decode_parts_store,
);

pub const node_qsa_decode_merge_loader: tree.KernelNode = makeLoaderNode(
    "qsa_decode_merge_loader",
    VT_F32,
    "pacc",
    .tile,
    "SparseDecodeMergeLoader",
    "attn/bf16/qsa_served.qkh.hpp",
    makeRefFn("qsa_decode_merge_loader"),
);

pub const node_qsa_decode_merge_store: tree.KernelNode = makeConvertStoreNode(
    "qsa_decode_merge_bf16_store",
    VT_F32,
    VT_BF16,
    "out",
    .tile,
    "SparseDecodeMergeBf16Store",
    "attn/bf16/qsa_served.qkh.hpp",
    makeRefFn("qsa_decode_merge_bf16_store"),
);

const QSA_GATHER_DECODE_MERGE_OPERANDS = [_]c.OperandDecl{
    .{ .name = "pml", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
};

pub const graph_qsa_gather_decode_merge_bf16: tree.Graph = makeMapGraphConvert(
    "qsa_gather_decode_merge_bf16",
    VT_F32,
    VT_F32,
    VT_BF16,
    &QSA_GATHER_DECODE_MERGE_OPERANDS,
    ROOT_CONSTRAINTS_12,
    272,
    "SparseDecodeMergeCore",
    "attn/bf16/qsa_served.qkh.hpp",
    makeRefFn("qsa_decode_merge_core"),
    &node_qsa_decode_merge_loader,
    &node_qsa_decode_merge_store,
);

pub const node_qsa_tree_dec_solo_loader_w2: tree.KernelNode = makeLoaderNode("qsa_tree_dec_solo_multiq_loader_w2", VT_BF16, "qb", .tile, "SparseTreeDecSoloMultiQLoaderW2", "attn/bf16/qsa_served.qkh.hpp", makeRefFn("qsa_tree_dec_solo_multiq_loader_w2"));
pub const node_qsa_tree_dec_solo_loader_w3: tree.KernelNode = makeLoaderNode("qsa_tree_dec_solo_multiq_loader_w3", VT_BF16, "qb", .tile, "SparseTreeDecSoloMultiQLoaderW3", "attn/bf16/qsa_served.qkh.hpp", makeRefFn("qsa_tree_dec_solo_multiq_loader_w3"));
pub const node_qsa_tree_dec_solo_loader: tree.KernelNode = makeLoaderNode(
    "qsa_tree_dec_solo_multiq_loader",
    VT_BF16,
    "qb",
    .tile,
    "SparseTreeDecSoloMultiQLoader",
    "attn/bf16/qsa_served.qkh.hpp",
    makeRefFn("qsa_tree_dec_solo_multiq_loader"),
);
pub const node_qsa_tree_dec_solo_loader_w5: tree.KernelNode = makeLoaderNode("qsa_tree_dec_solo_multiq_loader_w5", VT_BF16, "qb", .tile, "SparseTreeDecSoloMultiQLoaderW5", "attn/bf16/qsa_served.qkh.hpp", makeRefFn("qsa_tree_dec_solo_multiq_loader_w5"));
pub const node_qsa_tree_dec_solo_loader_w6: tree.KernelNode = makeLoaderNode("qsa_tree_dec_solo_multiq_loader_w6", VT_BF16, "qb", .tile, "SparseTreeDecSoloMultiQLoaderW6", "attn/bf16/qsa_served.qkh.hpp", makeRefFn("qsa_tree_dec_solo_multiq_loader_w6"));
pub const node_qsa_tree_dec_solo_loader_w7: tree.KernelNode = makeLoaderNode("qsa_tree_dec_solo_multiq_loader_w7", VT_BF16, "qb", .tile, "SparseTreeDecSoloMultiQLoaderW7", "attn/bf16/qsa_served.qkh.hpp", makeRefFn("qsa_tree_dec_solo_multiq_loader_w7"));
pub const node_qsa_tree_dec_solo_loader_w8: tree.KernelNode = makeLoaderNode("qsa_tree_dec_solo_multiq_loader_w8", VT_BF16, "qb", .tile, "SparseTreeDecSoloMultiQLoaderW8", "attn/bf16/qsa_served.qkh.hpp", makeRefFn("qsa_tree_dec_solo_multiq_loader_w8"));

pub const node_qsa_tree_dec_solo_store: tree.KernelNode = makeStoreNode(
    "qsa_tree_dec_solo_multiq_store",
    VT_F32,
    "pacc",
    .tile,
    "SparseTreeDecSoloMultiQStore",
    "attn/bf16/qsa_served.qkh.hpp",
    makeRefFn("qsa_tree_dec_solo_multiq_store"),
);

const QSA_TREE_DECODE_BATCH_OPERANDS = [_]c.OperandDecl{
    .{ .name = "nkb", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "nvb", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "blkb", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
    .{ .name = "ancb", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
    .{ .name = "metab", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
    .{ .name = "hk0", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "hv0", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "pml", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
    .{ .name = "q_st1", .spec = .scalar_u32, .required = true },
    .{ .name = "q_st2", .spec = .scalar_u32, .required = true },
    .{ .name = "q_st3", .spec = .scalar_u32, .required = true },
    .{ .name = "nk_st1", .spec = .scalar_u32, .required = true },
    .{ .name = "nk_st2", .spec = .scalar_u32, .required = true },
    .{ .name = "nk_st3", .spec = .scalar_u32, .required = true },
    .{ .name = "nv_st1", .spec = .scalar_u32, .required = true },
    .{ .name = "nv_st2", .spec = .scalar_u32, .required = true },
    .{ .name = "nv_st3", .spec = .scalar_u32, .required = true },
    .{ .name = "hk_st1", .spec = .scalar_u32, .required = true },
    .{ .name = "hk_st2", .spec = .scalar_u32, .required = true },
    .{ .name = "hk_st3", .spec = .scalar_u32, .required = true },
    .{ .name = "hv_st1", .spec = .scalar_u32, .required = true },
    .{ .name = "hv_st2", .spec = .scalar_u32, .required = true },
    .{ .name = "hv_st3", .spec = .scalar_u32, .required = true },
};

pub const graph_qsa_tree_decode_batch_bf16_w2: tree.Graph = makeMapGraph("qsa_tree_decode_batch_bf16_w2", VT_BF16, VT_F32, &QSA_TREE_DECODE_BATCH_OPERANDS, ROOT_CONSTRAINTS_12, 11024, "SparseTreeDecSoloMultiQCore", "attn/bf16/qsa_served.qkh.hpp", makeRefFn("qsa_tree_dec_solo_multiq_core_w2"), &node_qsa_tree_dec_solo_loader_w2, &node_qsa_tree_dec_solo_store);
pub const graph_qsa_tree_decode_batch_bf16_w3: tree.Graph = makeMapGraph("qsa_tree_decode_batch_bf16_w3", VT_BF16, VT_F32, &QSA_TREE_DECODE_BATCH_OPERANDS, ROOT_CONSTRAINTS_12, 11136, "SparseTreeDecSoloMultiQCore", "attn/bf16/qsa_served.qkh.hpp", makeRefFn("qsa_tree_dec_solo_multiq_core_w3"), &node_qsa_tree_dec_solo_loader_w3, &node_qsa_tree_dec_solo_store);
pub const graph_qsa_tree_decode_batch_bf16: tree.Graph = makeMapGraph(
    "qsa_tree_decode_batch_bf16",
    VT_BF16,
    VT_F32,
    &QSA_TREE_DECODE_BATCH_OPERANDS,
    ROOT_CONSTRAINTS_12,
    11248,
    "SparseTreeDecSoloMultiQCore",
    "attn/bf16/qsa_served.qkh.hpp",
    makeRefFn("qsa_tree_dec_solo_multiq_core"),
    &node_qsa_tree_dec_solo_loader,
    &node_qsa_tree_dec_solo_store,
);
pub const graph_qsa_tree_decode_batch_bf16_w5: tree.Graph = makeMapGraph("qsa_tree_decode_batch_bf16_w5", VT_BF16, VT_F32, &QSA_TREE_DECODE_BATCH_OPERANDS, ROOT_CONSTRAINTS_12, 13408, "SparseTreeDecSoloMultiQCore", "attn/bf16/qsa_served.qkh.hpp", makeRefFn("qsa_tree_dec_solo_multiq_core_w5"), &node_qsa_tree_dec_solo_loader_w5, &node_qsa_tree_dec_solo_store);
pub const graph_qsa_tree_decode_batch_bf16_w6: tree.Graph = makeMapGraph("qsa_tree_decode_batch_bf16_w6", VT_BF16, VT_F32, &QSA_TREE_DECODE_BATCH_OPERANDS, ROOT_CONSTRAINTS_12, 15552, "SparseTreeDecSoloMultiQCore", "attn/bf16/qsa_served.qkh.hpp", makeRefFn("qsa_tree_dec_solo_multiq_core_w6"), &node_qsa_tree_dec_solo_loader_w6, &node_qsa_tree_dec_solo_store);
pub const graph_qsa_tree_decode_batch_bf16_w7: tree.Graph = makeMapGraph("qsa_tree_decode_batch_bf16_w7", VT_BF16, VT_F32, &QSA_TREE_DECODE_BATCH_OPERANDS, ROOT_CONSTRAINTS_12, 17712, "SparseTreeDecSoloMultiQCore", "attn/bf16/qsa_served.qkh.hpp", makeRefFn("qsa_tree_dec_solo_multiq_core_w7"), &node_qsa_tree_dec_solo_loader_w7, &node_qsa_tree_dec_solo_store);
pub const graph_qsa_tree_decode_batch_bf16_w8: tree.Graph = makeMapGraph("qsa_tree_decode_batch_bf16_w8", VT_BF16, VT_F32, &QSA_TREE_DECODE_BATCH_OPERANDS, ROOT_CONSTRAINTS_12, 19872, "SparseTreeDecSoloMultiQCore", "attn/bf16/qsa_served.qkh.hpp", makeRefFn("qsa_tree_dec_solo_multiq_core_w8"), &node_qsa_tree_dec_solo_loader_w8, &node_qsa_tree_dec_solo_store);

// ── 3. Single-Launch Pooled GroupKvPool QSA Decode Scorer (`QSA_KERNEL == 43`) ──

pub const node_qsa_pooled_kv_loader: tree.KernelNode = makeLoaderNode(
    "qsa_pooled_kv_loader",
    VT_BF16,
    "q_bat",
    .tile,
    "SparsePooledKvLoader",
    "attn/bf16/qsa_pooled_decode.qkh.hpp",
    makeRefFn("qsa_pooled_kv_loader"),
);

pub const node_qsa_pooled_score_store: tree.KernelNode = makeStoreNode(
    "qsa_pooled_score_store",
    VT_F32,
    "out_bat",
    .tile,
    "SparsePooledScoreStore",
    "attn/bf16/qsa_pooled_decode.qkh.hpp",
    makeRefFn("qsa_pooled_score_store"),
);

const QSA_SCORE_DECODE_POOLED_OPERANDS = [_]c.OperandDecl{
    .{ .name = "kraw_bat", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "pooled_k_pool", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "raw_tail_pool", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "knorm_b", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
    .{ .name = "gids_b", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
    .{ .name = "vflags_b", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
    .{ .name = "slot_rows", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
    .{ .name = "meta_b", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
    .{ .name = "dep_in", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
    .{ .name = "max_rows", .spec = .scalar_u32, .required = true },
};

pub const graph_qsa_score_decode_pooled_bf16: tree.Graph = makeMapGraph(
    "qsa_score_decode_pooled_bf16",
    VT_BF16,
    VT_F32,
    &QSA_SCORE_DECODE_POOLED_OPERANDS,
    ROOT_CONSTRAINTS_12,
    0,
    "SparseScoreDecodePooledCore",
    "attn/bf16/qsa_pooled_decode.qkh.hpp",
    makeRefFn("sparse_score_decode_pooled_core"),
    &node_qsa_pooled_kv_loader,
    &node_qsa_pooled_score_store,
);

// ── 4. Per-Row 128-Wide INT8 Quantizer ───────────────────────────────────────

pub const node_int8_row_quant_loader: tree.KernelNode = makeLoaderNode(
    "int8_row_quant_loader",
    VT_BF16,
    "src",
    .row,
    "Int8RowQuantLoader",
    "attn/int8/int8_attn.qkh.hpp",
    makeRefFn("int8_row_quant_loader"),
);

pub const node_int8_row_quant_store: tree.KernelNode = makeConvertStoreNode(
    "int8_row_quant_store",
    VT_F32,
    VT_I8,
    "q_out",
    .row,
    "Int8RowQuantStore",
    "attn/int8/int8_attn.qkh.hpp",
    makeRefFn("int8_row_quant_store"),
);

const INT8_ROW_QUANT_OPERANDS = [_]c.OperandDecl{
    .{ .name = "s_out", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
    .{ .name = "n_rows", .spec = .scalar_u32, .required = true },
};

pub const graph_int8_row_quant: tree.Graph = makeMapGraphConvert(
    "int8_row_quant",
    VT_BF16,
    VT_F32,
    VT_I8,
    &INT8_ROW_QUANT_OPERANDS,
    ROOT_CONSTRAINTS_12,
    0,
    "Int8RowQuantCore",
    "attn/int8/int8_attn.qkh.hpp",
    makeRefFn("int8_row_quant_core"),
    &node_int8_row_quant_loader,
    &node_int8_row_quant_store,
);

pub const graph_int8_row_quant_d256: tree.Graph = makeMapGraphConvert(
    "int8_row_quant_d256",
    VT_BF16,
    VT_F32,
    VT_I8,
    &INT8_ROW_QUANT_OPERANDS,
    ROOT_CONSTRAINTS_12,
    0,
    "Int8RowQuant256Core",
    "attn/int8/int8_attn.qkh.hpp",
    makeRefFn("int8_row_quant_d256_core"),
    &node_int8_row_quant_loader,
    &node_int8_row_quant_store,
);

// ── Derived Host ABI Params Structs ──────────────────────────────────────────

pub const QsaScoreParams = params.HostParamsType(graph_qsa_score_bf16.single);
pub const QsaScoreInt8Params = params.HostParamsType(graph_qsa_score_int8.single);
pub const QsaSelectTopKParams = params.HostParamsType(graph_qsa_select_topk.single);
pub const QsaGatherPrefillParams = params.HostParamsType(graph_qsa_gather_prefill_bf16.single);
pub const QsaGatherDecodePartialParams = params.HostParamsType(graph_qsa_gather_decode_partial_bf16.single);
pub const QsaTreeDecodeBatchParams = params.HostParamsType(graph_qsa_tree_decode_batch_bf16.single);
pub const Int8RowQuantParams = params.HostParamsType(graph_int8_row_quant.single);
pub const QsaScoreDecodePooledParams = params.HostParamsType(graph_qsa_score_decode_pooled_bf16.single);

// ── Graph Catalogs (7 BF16 + 2 INT8 = 9 Total) ──────────────────────────────

pub const BF16_GRAPHS = [_]GraphEntry{
    .{ .graph = graph_qsa_score_bf16, .precision = .bf16 },
    .{ .graph = graph_qsa_select_topk, .precision = .bf16, .math_mode = "mlx_safe" },
    .{ .graph = graph_qsa_gather_prefill_bf16, .precision = .bf16 },
    .{ .graph = graph_qsa_gather_decode_partial_bf16, .precision = .bf16, .math_mode = "mlx_safe" },
    .{ .graph = graph_qsa_gather_decode_merge_bf16, .precision = .bf16, .math_mode = "mlx_safe" },
    .{ .graph = graph_qsa_tree_decode_batch_bf16_w2, .precision = .bf16, .math_mode = "mlx_safe" },
    .{ .graph = graph_qsa_tree_decode_batch_bf16_w3, .precision = .bf16, .math_mode = "mlx_safe" },
    .{ .graph = graph_qsa_tree_decode_batch_bf16, .precision = .bf16, .math_mode = "mlx_safe" },
    .{ .graph = graph_qsa_tree_decode_batch_bf16_w5, .precision = .bf16, .math_mode = "mlx_safe" },
    .{ .graph = graph_qsa_tree_decode_batch_bf16_w6, .precision = .bf16, .math_mode = "mlx_safe" },
    .{ .graph = graph_qsa_tree_decode_batch_bf16_w7, .precision = .bf16, .math_mode = "mlx_safe" },
    .{ .graph = graph_qsa_tree_decode_batch_bf16_w8, .precision = .bf16, .math_mode = "mlx_safe" },
    .{ .graph = graph_qsa_score_decode_pooled_bf16, .precision = .bf16, .math_mode = "mlx_safe" },
};

pub const INT8_GRAPHS = [_]GraphEntry{
    .{ .graph = graph_qsa_score_int8, .precision = .int8, .math_mode = "mlx_safe" },
    .{ .graph = graph_int8_row_quant, .precision = .int8, .math_mode = "mlx_safe" },
    .{ .graph = graph_int8_row_quant_d256, .precision = .int8, .math_mode = "mlx_safe" },
};

pub const GRAPHS = BF16_GRAPHS ++ INT8_GRAPHS;

comptime {
    @setEvalBranchQuota(200_000);
    for (GRAPHS) |entry| {
        _ = tree.assertValidGraph(entry.graph, .fast_lossless, .metal);
    }

    if (@sizeOf(QsaScoreParams) != 24) @compileError("QsaScoreParams ABI size drift");
    if (@sizeOf(QsaScoreInt8Params) != 28) @compileError("QsaScoreInt8Params ABI size drift");
    if (@sizeOf(QsaSelectTopKParams) != 16) @compileError("QsaSelectTopKParams ABI size drift");
    if (@sizeOf(QsaGatherPrefillParams) != 56) @compileError("QsaGatherPrefillParams ABI size drift");
    if (@sizeOf(QsaGatherDecodePartialParams) != 56) @compileError("QsaGatherDecodePartialParams ABI size drift");
    if (@sizeOf(QsaTreeDecodeBatchParams) != 60) @compileError("QsaTreeDecodeBatchParams ABI size drift");
    if (@sizeOf(Int8RowQuantParams) != 4) @compileError("Int8RowQuantParams ABI size drift");

    const merge_abi = params.deriveRootAbiLayout(graph_qsa_gather_decode_merge_bf16.single, .metal);
    if (merge_abi.hasParamsBinding() or merge_abi.buffers.len != 3) {
        @compileError("qsa_gather_decode_merge_bf16 must have 3 buffers and elide params binding");
    }
}
