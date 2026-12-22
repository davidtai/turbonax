// SPDX-License-Identifier: Apache-2.0
//! Composable Attention & KV kernel-group DAG graphs (`turbonax-attn`).
//!
//! Strictly separates Standard BF16 (`bf16/` — 13 graphs) and Fast 8-bit (`int8/` — 4 graphs):
//! - Standard BF16:
//!   - NAX prefill attention (`NaxPrefillAttnCore`): `dk128_wn1`, `dk128_wn2`, `dk192_wn1`, `dk192_wn2`
//!   - Lane decode attention (`LaneAttnPartialCore`, `LaneAttnTailCore`, `LaneAttnMergeCore`)
//!   - QSA sparse attention (`SparseBlockScoreCore` BF16, `SparseSelectTopKCore`,
//!     `SparseGatherSdpaPrefillCore`, `SparseGatherSdpaDecodePartialCore`,
//!     `SparseGatherSdpaDecodeMergeCore`, `SparseTreeDecodeBatchCore`)
//! - Fast 8-bit:
//!   - NAX Q8 prefill attention (`NaxPrefillAttnCore` + `NaxAttnInt8Dk256Wn2Policy`, DK=DV=256)
//!   - NAX Q8 per-tile / mean-smoothed quantizer (`NaxAttnQ8QuantCore`)
//!   - QSA sparse block scorer INT8 (`SparseBlockScoreCore` + `SparseScoreInt8Policy`)
//!   - Per-row 128-wide INT8 index quantizer (`Int8RowQuantCore`)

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

/// 28-word device-resident runtime configuration descriptor consumed by `NaxPrefillAttnCore`.
/// Matches `run_nax_prefill` `cfg[0..27]` verbatim (112 bytes).
pub const NaxPrefillCfg = extern struct {
    b: i32,
    h: i32,
    d: i32,
    q_len: i32,
    k_len: i32,
    gqa_factor: i32,
    scale_bits: i32,
    nq: i32,
    nk: i32,
    nq_aligned: i32,
    nk_aligned: i32,
    q_len_rem: i32,
    k_len_rem: i32,
    q_len_off: i32,
    kb_begin: i32,
    kb_end: i32,
    window: i32,
    flags: i32,
    pad: i32,
    q_s0: i32,
    q_s1: i32,
    q_s2: i32,
    k_s0: i32,
    k_s1: i32,
    k_s2: i32,
    v_s0: i32,
    v_s1: i32,
    v_s2: i32,

    pub const FLAG_CAUSAL: u32 = 1 << 0;
    pub const FLAG_HAS_SINKS: u32 = 1 << 1;
    pub const FLAG_FIRST_PASS: u32 = 1 << 2;
    pub const FLAG_LAST_PASS: u32 = 1 << 3;
    pub const FLAG_ALIGN_Q: u32 = 1 << 4;
    pub const FLAG_ALIGN_K: u32 = 1 << 5;
};

/// 8-word global header at `meta[0..7]` for `SparseTreeDecodeBatchCore` (32 bytes).
pub const QsaTreeDecodeMetaHeader = extern struct {
    b_cnt: i32,
    n_splits: i32,
    hq_cnt: i32,
    hkv_cnt: i32,
    d_head: i32,
    total_q: i32,
    scale_bits: i32,
    pad: i32,
};

/// 8-word per-lane descriptor at `meta[8 + lane * 8 ..]` for `SparseTreeDecodeBatchCore` (32 bytes).
pub const QsaTreeDecodeLaneMeta = extern struct {
    q_row_off: i32,
    n_q: i32,
    kv_hist_len: i32,
    n_new_kv: i32,
    blk_row_off: i32,
    ktop: i32,
    blk_size: i32,
    anc_mask_packed: i32,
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

const ROOT_CONSTRAINTS_TREE_BATCH: c.OperandConstraints = .{
    .allowed_value_types = ALL_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS,
    .max_buffers = 26,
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
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_I8: c.ValueType = .{ .dtype = .int8 };
const VT_I32: c.ValueType = .{ .dtype = .int32 };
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

// ── CPU trace stubs for composition-order validation ─────────────────────────

fn makeRefFn(comptime tag: []const u8) tree.CpuRefFn {
    return struct {
        fn run(ctx: *tree.CpuRefContext) anyerror!void {
            try ctx.record(tag);
        }
    }.run;
}

// ── 1. NAX Prefill Attention (BF16 x4 + INT8 x1) ─────────────────────────────

pub const node_nax_attn_bf16_dk128_wn1_policy: tree.KernelNode = makeLoaderNode(
    "nax_attn_bf16_dk128_wn1_policy",
    VT_BF16,
    "q",
    .tile,
    "NaxAttnBf16Dk128Wn1Policy",
    "attn/bf16/nax_attention.qkh.hpp",
    makeRefFn("nax_attn_bf16_dk128_wn1_policy"),
);

pub const node_nax_attn_bf16_dk128_wn2_policy: tree.KernelNode = makeLoaderNode(
    "nax_attn_bf16_dk128_wn2_policy",
    VT_BF16,
    "q",
    .tile,
    "NaxAttnBf16Dk128Wn2Policy",
    "attn/bf16/nax_attention.qkh.hpp",
    makeRefFn("nax_attn_bf16_dk128_wn2_policy"),
);

pub const node_nax_attn_bf16_dk192_wn1_policy: tree.KernelNode = makeLoaderNode(
    "nax_attn_bf16_dk192_wn1_policy",
    VT_BF16,
    "q",
    .tile,
    "NaxAttnBf16Dk192Wn1Policy",
    "attn/bf16/nax_attention.qkh.hpp",
    makeRefFn("nax_attn_bf16_dk192_wn1_policy"),
);

pub const node_nax_attn_bf16_dk192_wn2_policy: tree.KernelNode = makeLoaderNode(
    "nax_attn_bf16_dk192_wn2_policy",
    VT_BF16,
    "q",
    .tile,
    "NaxAttnBf16Dk192Wn2Policy",
    "attn/bf16/nax_attention.qkh.hpp",
    makeRefFn("nax_attn_bf16_dk192_wn2_policy"),
);

pub const node_nax_attn_int8_dk256_wn2_policy: tree.KernelNode = makeLoaderNode(
    "nax_attn_int8_dk256_wn2_policy",
    VT_BF16,
    "q",
    .tile,
    "NaxAttnInt8Dk256Wn2Policy",
    "attn/int8/nax_attention_q8.qkh.hpp",
    makeRefFn("nax_attn_int8_dk256_wn2_policy"),
);

pub const node_nax_attn_int8_dk256_wn2_gen_policy: tree.KernelNode = makeLoaderNode(
    "nax_attn_int8_dk256_wn2_gen_policy",
    VT_BF16,
    "q",
    .tile,
    "NaxAttnInt8Dk256Wn2GenPolicy",
    "attn/int8/nax_attention_q8.qkh.hpp",
    makeRefFn("nax_attn_int8_dk256_wn2_gen_policy"),
);

pub const node_nax_attn_bf16_store: tree.KernelNode = makeConvertStoreNode(
    "nax_attn_bf16_store",
    VT_F32,
    VT_BF16,
    "out",
    .tile,
    "NaxAttnBf16Store",
    "attn/bf16/nax_attention.qkh.hpp",
    makeRefFn("nax_attn_bf16_store"),
);

const NAX_PREFILL_BF16_ROOT_OPERANDS = [_]c.OperandDecl{
    .{ .name = "k", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "v", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "sinks", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
    .{ .name = "state_in", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "cfg", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
    .{ .name = "state_out", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
};

const NAX_PREFILL_INT8_ROOT_OPERANDS = [_]c.OperandDecl{
    .{ .name = "k", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "v", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "sinks", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
    .{ .name = "state_in", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "cfg", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
    .{ .name = "state_out", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "qi", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "ki", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "qs", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .block } }, .required = true },
    .{ .name = "ks", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .block } }, .required = true },
};

pub const graph_nax_prefill_bf16_dk128_wn1: tree.Graph = makeMapGraphConvert(
    "nax_prefill_bf16_dk128_wn1",
    VT_BF16,
    VT_F32,
    VT_BF16,
    &NAX_PREFILL_BF16_ROOT_OPERANDS,
    ROOT_CONSTRAINTS_12,
    0,
    "NaxPrefillAttnCore",
    "attn/bf16/nax_attention.qkh.hpp",
    makeRefFn("nax_prefill_attn_core"),
    &node_nax_attn_bf16_dk128_wn1_policy,
    &node_nax_attn_bf16_store,
);

pub const graph_nax_prefill_bf16_dk128_wn2: tree.Graph = makeMapGraphConvert(
    "nax_prefill_bf16_dk128_wn2",
    VT_BF16,
    VT_F32,
    VT_BF16,
    &NAX_PREFILL_BF16_ROOT_OPERANDS,
    ROOT_CONSTRAINTS_12,
    8192,
    "NaxPrefillAttnCore",
    "attn/bf16/nax_attention.qkh.hpp",
    makeRefFn("nax_prefill_attn_core"),
    &node_nax_attn_bf16_dk128_wn2_policy,
    &node_nax_attn_bf16_store,
);

pub const graph_nax_prefill_bf16_dk192_wn1: tree.Graph = makeMapGraphConvert(
    "nax_prefill_bf16_dk192_wn1",
    VT_BF16,
    VT_F32,
    VT_BF16,
    &NAX_PREFILL_BF16_ROOT_OPERANDS,
    ROOT_CONSTRAINTS_12,
    0,
    "NaxPrefillAttnCore",
    "attn/bf16/nax_attention.qkh.hpp",
    makeRefFn("nax_prefill_attn_core"),
    &node_nax_attn_bf16_dk192_wn1_policy,
    &node_nax_attn_bf16_store,
);

pub const graph_nax_prefill_bf16_dk192_wn2: tree.Graph = makeMapGraphConvert(
    "nax_prefill_bf16_dk192_wn2",
    VT_BF16,
    VT_F32,
    VT_BF16,
    &NAX_PREFILL_BF16_ROOT_OPERANDS,
    ROOT_CONSTRAINTS_12,
    8192,
    "NaxPrefillAttnCore",
    "attn/bf16/nax_attention.qkh.hpp",
    makeRefFn("nax_prefill_attn_core"),
    &node_nax_attn_bf16_dk192_wn2_policy,
    &node_nax_attn_bf16_store,
);

pub const graph_nax_prefill_int8_dk256_wn2: tree.Graph = makeMapGraphConvert(
    "nax_prefill_int8_dk256_wn2",
    VT_BF16,
    VT_F32,
    VT_BF16,
    &NAX_PREFILL_INT8_ROOT_OPERANDS,
    ROOT_CONSTRAINTS_12,
    16384,
    "NaxPrefillAttnCore",
    "attn/bf16/nax_attention.qkh.hpp",
    makeRefFn("nax_prefill_attn_core"),
    &node_nax_attn_int8_dk256_wn2_policy,
    &node_nax_attn_bf16_store,
);

pub const graph_nax_prefill_int8_dk256_wn2_gen: tree.Graph = makeMapGraphConvert(
    "nax_prefill_int8_dk256_wn2_gen",
    VT_BF16,
    VT_F32,
    VT_BF16,
    &NAX_PREFILL_INT8_ROOT_OPERANDS,
    ROOT_CONSTRAINTS_12,
    16384,
    "NaxPrefillAttnCore",
    "attn/bf16/nax_attention.qkh.hpp",
    makeRefFn("nax_prefill_attn_core"),
    &node_nax_attn_int8_dk256_wn2_gen_policy,
    &node_nax_attn_bf16_store,
);

// ── 2. Lane Decode Attention (BF16 x3) ───────────────────────────────────────

pub const node_lane_attn_bf16_loader: tree.KernelNode = makeLoaderNode(
    "lane_attn_bf16_loader",
    VT_BF16,
    "q",
    .tile,
    "LaneAttnBf16Loader",
    "attn/bf16/lane_attn.qkh.hpp",
    makeRefFn("lane_attn_bf16_loader"),
);

pub const node_lane_attn_partial_store: tree.KernelNode = makeStoreNode(
    "lane_attn_partial_store",
    VT_F32,
    "po",
    .tile,
    "LaneAttnPartialStore",
    "attn/bf16/lane_attn.qkh.hpp",
    makeRefFn("lane_attn_partial_store"),
);

pub const node_lane_attn_merge_loader: tree.KernelNode = makeLoaderNode(
    "lane_attn_merge_loader",
    VT_F32,
    "poa",
    .tile,
    "LaneAttnMergeLoader",
    "attn/bf16/lane_attn.qkh.hpp",
    makeRefFn("lane_attn_merge_loader"),
);

pub const node_lane_attn_merge_store: tree.KernelNode = makeStoreNode(
    "lane_attn_merge_store",
    VT_BF16,
    "out",
    .tile,
    "LaneAttnMergeStore",
    "attn/bf16/lane_attn.qkh.hpp",
    makeRefFn("lane_attn_merge_store"),
);

const LANE_ATTN_PARTIAL_OPERANDS = [_]c.OperandDecl{
    .{ .name = "k", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "v", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "pm", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
    .{ .name = "pl", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
    .{ .name = "gqa", .spec = .scalar_u32, .required = true },
    .{ .name = "sg", .spec = .scalar_u32, .required = true },
    .{ .name = "prefix_tiles", .spec = .scalar_u32, .required = true },
    .{ .name = "n_chunks", .spec = .scalar_u32, .required = true },
    .{ .name = "window_rows", .spec = .scalar_u32, .required = true },
    .{ .name = "sga", .spec = .scalar_u32, .required = true },
    .{ .name = "scale", .spec = .scalar_f32, .required = true },
    .{ .name = "k_s1", .spec = .scalar_i32, .required = true },
    .{ .name = "k_s2", .spec = .scalar_i32, .required = true },
    .{ .name = "v_s1", .spec = .scalar_i32, .required = true },
    .{ .name = "v_s2", .spec = .scalar_i32, .required = true },
};

const LANE_ATTN_TAIL_OPERANDS = [_]c.OperandDecl{
    .{ .name = "k", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "v", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "paths", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
    .{ .name = "depths", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
    .{ .name = "poa", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "pma", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
    .{ .name = "pla", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
    .{ .name = "pm", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
    .{ .name = "pl", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
    .{ .name = "gqa", .spec = .scalar_u32, .required = true },
    .{ .name = "prefix_len", .spec = .scalar_u32, .required = true },
    .{ .name = "prefix_tiles", .spec = .scalar_u32, .required = true },
    .{ .name = "window_rows", .spec = .scalar_u32, .required = true },
    .{ .name = "ncb", .spec = .scalar_u32, .required = true },
    .{ .name = "ca", .spec = .scalar_u32, .required = true },
    .{ .name = "rpa", .spec = .scalar_u32, .required = true },
    .{ .name = "maxd", .spec = .scalar_u32, .required = true },
    .{ .name = "scale", .spec = .scalar_f32, .required = true },
    .{ .name = "k_s1", .spec = .scalar_i32, .required = true },
    .{ .name = "k_s2", .spec = .scalar_i32, .required = true },
    .{ .name = "v_s1", .spec = .scalar_i32, .required = true },
    .{ .name = "v_s2", .spec = .scalar_i32, .required = true },
};

const LANE_ATTN_MERGE_OPERANDS = [_]c.OperandDecl{
    .{ .name = "pma", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
    .{ .name = "pla", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
    .{ .name = "pob", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "pmb", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
    .{ .name = "plb", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
    .{ .name = "gqa", .spec = .scalar_u32, .required = true },
    .{ .name = "prefix_tiles", .spec = .scalar_u32, .required = true },
    .{ .name = "window_rows", .spec = .scalar_u32, .required = true },
    .{ .name = "ncb", .spec = .scalar_u32, .required = true },
    .{ .name = "ca", .spec = .scalar_u32, .required = true },
    .{ .name = "rpa", .spec = .scalar_u32, .required = true },
};

pub const graph_lane_attn_partial_bf16: tree.Graph = makeMapGraph(
    "lane_attn_partial_bf16",
    VT_BF16,
    VT_F32,
    &LANE_ATTN_PARTIAL_OPERANDS,
    ROOT_CONSTRAINTS_12,
    0,
    "LaneAttnPartialCore",
    "attn/bf16/lane_attn.qkh.hpp",
    makeRefFn("lane_attn_partial_core"),
    &node_lane_attn_bf16_loader,
    &node_lane_attn_partial_store,
);

pub const graph_lane_attn_tail_bf16: tree.Graph = makeMapGraph(
    "lane_attn_tail_bf16",
    VT_BF16,
    VT_F32,
    &LANE_ATTN_TAIL_OPERANDS,
    ROOT_CONSTRAINTS_12,
    18432,
    "LaneAttnTailCore",
    "attn/bf16/lane_attn.qkh.hpp",
    makeRefFn("lane_attn_tail_core"),
    &node_lane_attn_bf16_loader,
    &node_lane_attn_partial_store,
);

pub const graph_lane_attn_merge_bf16: tree.Graph = makeMapGraph(
    "lane_attn_merge_bf16",
    VT_F32,
    VT_BF16,
    &LANE_ATTN_MERGE_OPERANDS,
    ROOT_CONSTRAINTS_12,
    0,
    "LaneAttnMergeCore",
    "attn/bf16/lane_attn.qkh.hpp",
    makeRefFn("lane_attn_merge_core"),
    &node_lane_attn_merge_loader,
    &node_lane_attn_merge_store,
);

// ── 3. QSA Sparse Attention (BF16 x6 + INT8 x1) ──────────────────────────────

pub const node_sparse_score_bf16_policy: tree.KernelNode = makeLoaderNode(
    "sparse_score_bf16_policy",
    VT_BF16,
    "q_idx",
    .tile,
    "SparseScoreBf16Policy",
    "attn/bf16/qsa.qkh.hpp",
    makeRefFn("sparse_score_bf16_policy"),
);

pub const node_sparse_score_int8_policy: tree.KernelNode = makeLoaderNode(
    "sparse_score_int8_policy",
    VT_I8,
    "q_idx",
    .tile,
    "SparseScoreInt8Policy",
    "attn/int8/int8_attn.qkh.hpp",
    makeRefFn("sparse_score_int8_policy"),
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

pub const node_sparse_select_loader: tree.KernelNode = makeLoaderNode(
    "sparse_select_loader",
    VT_F32,
    "scores",
    .tile,
    "SparseSelectLoader",
    "attn/bf16/qsa.qkh.hpp",
    makeRefFn("sparse_select_loader"),
);

pub const node_sparse_select_store: tree.KernelNode = makeStoreNode(
    "sparse_select_store",
    VT_I32,
    "ids",
    .indexed_list,
    "SparseSelectStore",
    "attn/bf16/qsa.qkh.hpp",
    makeRefFn("sparse_select_store"),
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

pub const node_sparse_partial_float_store: tree.KernelNode = makeStoreNode(
    "sparse_partial_float_store",
    VT_F32,
    "pacc",
    .tile,
    "SparsePartialFloatStore",
    "attn/bf16/qsa.qkh.hpp",
    makeRefFn("sparse_partial_float_store"),
);

pub const node_sparse_merge_float_loader: tree.KernelNode = makeLoaderNode(
    "sparse_merge_float_loader",
    VT_F32,
    "pacc",
    .tile,
    "SparseMergeFloatLoader",
    "attn/bf16/qsa.qkh.hpp",
    makeRefFn("sparse_merge_float_loader"),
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

const QSA_SCORE_INT8_OPERANDS = [_]c.OperandDecl{
    .{ .name = "k_pool", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "q_scale", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
    .{ .name = "k_scale", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
    .{ .name = "nb", .spec = .scalar_u32, .required = true },
    .{ .name = "s_len", .spec = .scalar_u32, .required = true },
    .{ .name = "h_idx", .spec = .scalar_u32, .required = true },
    .{ .name = "blk_size", .spec = .scalar_u32, .required = true },
    .{ .name = "q_offset", .spec = .scalar_u32, .required = true },
    .{ .name = "is_causal", .spec = .scalar_u32, .required = true },
};

const QSA_SELECT_TOPK_OPERANDS = [_]c.OperandDecl{
    .{ .name = "n_rows", .spec = .scalar_u32, .required = true },
    .{ .name = "nb", .spec = .scalar_u32, .required = true },
    .{ .name = "ktop", .spec = .scalar_u32, .required = true },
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
};

const QSA_GATHER_DECODE_PARTIAL_OPERANDS = [_]c.OperandDecl{
    .{ .name = "k", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "v", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "blk_ids", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
    .{ .name = "pml", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
    .{ .name = "n_splits", .spec = .scalar_u32, .required = true },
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
};

const QSA_GATHER_DECODE_MERGE_OPERANDS = [_]c.OperandDecl{
    .{ .name = "pml", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
    .{ .name = "n_splits", .spec = .scalar_u32, .required = true },
    .{ .name = "hq", .spec = .scalar_u32, .required = true },
    .{ .name = "s_len", .spec = .scalar_u32, .required = true },
    .{ .name = "d_head", .spec = .scalar_u32, .required = true },
};

const QSA_TREE_DECODE_BATCH_OPERANDS = [_]c.OperandDecl{
    .{ .name = "nk", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "nv", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "blk", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
    .{ .name = "meta", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
    .{ .name = "tk0", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "tk1", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "tk2", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "tk3", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "tk4", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "tk5", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "tk6", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "tk7", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "tk8", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "tk9", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "tv0", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "tv1", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "tv2", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "tv3", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "tv4", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "tv5", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "tv6", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "tv7", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "tv8", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "tv9", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "pml", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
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

pub const graph_qsa_score_int8: tree.Graph = makeMapGraph(
    "qsa_score_int8",
    VT_I8,
    VT_F32,
    &QSA_SCORE_INT8_OPERANDS,
    ROOT_CONSTRAINTS_12,
    0,
    "SparseBlockScoreCore",
    "attn/bf16/qsa.qkh.hpp",
    makeRefFn("sparse_block_score_core"),
    &node_sparse_score_int8_policy,
    &node_sparse_score_store,
);

pub const graph_qsa_select_topk: tree.Graph = makeMapGraph(
    "qsa_select_topk",
    VT_F32,
    VT_I32,
    &QSA_SELECT_TOPK_OPERANDS,
    ROOT_CONSTRAINTS_12,
    1104,
    "SparseSelectTopKCore",
    "attn/bf16/qsa.qkh.hpp",
    makeRefFn("sparse_select_topk_core"),
    &node_sparse_select_loader,
    &node_sparse_select_store,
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

pub const graph_qsa_gather_decode_partial_bf16: tree.Graph = makeMapGraph(
    "qsa_gather_decode_partial_bf16",
    VT_BF16,
    VT_F32,
    &QSA_GATHER_DECODE_PARTIAL_OPERANDS,
    ROOT_CONSTRAINTS_12,
    0,
    "SparseGatherSdpaDecodePartialCore",
    "attn/bf16/qsa.qkh.hpp",
    makeRefFn("sparse_gather_sdpa_decode_partial_core"),
    &node_sparse_gather_bf16_loader,
    &node_sparse_partial_float_store,
);

pub const graph_qsa_gather_decode_merge_bf16: tree.Graph = makeMapGraph(
    "qsa_gather_decode_merge_bf16",
    VT_F32,
    VT_BF16,
    &QSA_GATHER_DECODE_MERGE_OPERANDS,
    ROOT_CONSTRAINTS_12,
    0,
    "SparseGatherSdpaDecodeMergeCore",
    "attn/bf16/qsa.qkh.hpp",
    makeRefFn("sparse_gather_sdpa_decode_merge_core"),
    &node_sparse_merge_float_loader,
    &node_sparse_gather_bf16_store,
);

pub const graph_qsa_tree_decode_batch_bf16: tree.Graph = makeMapGraph(
    "qsa_tree_decode_batch_bf16",
    VT_BF16,
    VT_F32,
    &QSA_TREE_DECODE_BATCH_OPERANDS,
    ROOT_CONSTRAINTS_TREE_BATCH,
    0,
    "SparseTreeDecodeBatchCore",
    "attn/bf16/qsa.qkh.hpp",
    makeRefFn("sparse_tree_decode_batch_core"),
    &node_sparse_gather_bf16_loader,
    &node_sparse_partial_float_store,
);

// ── 3b. Single-Launch Pooled GroupKvPool QSA Decode Scorer (`QSA_KERNEL == 43`) ──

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
    makeRefFn("qsa_score_decode_pooled_core"),
    &node_qsa_pooled_kv_loader,
    &node_qsa_pooled_score_store,
);

// ── 4. Fast 8-bit Attention Quantizers (INT8 x2) ─────────────────────────────

pub const node_nax_attn_q8_quant_loader: tree.KernelNode = makeLoaderNode(
    "nax_attn_q8_quant_loader",
    VT_BF16,
    "src",
    .tile,
    "NaxAttnQ8QuantLoader",
    "attn/int8/nax_attention_q8.qkh.hpp",
    makeRefFn("nax_attn_q8_quant_loader"),
);

pub const node_nax_attn_q8_quant_store: tree.KernelNode = makeConvertStoreNode(
    "nax_attn_q8_quant_store",
    VT_F32,
    VT_I8,
    "q_out",
    .tile,
    "NaxAttnQ8QuantStore",
    "attn/int8/nax_attention_q8.qkh.hpp",
    makeRefFn("nax_attn_q8_quant_store"),
);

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

const NAX_ATTN_Q8_QUANT_OPERANDS = [_]c.OperandDecl{
    .{ .name = "s_out", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .block } }, .required = true },
    .{ .name = "heads", .spec = .scalar_u32, .required = true },
    .{ .name = "seq_len", .spec = .scalar_u32, .required = true },
    .{ .name = "tile_rows", .spec = .scalar_u32, .required = true },
    .{ .name = "subtract_mean", .spec = .scalar_u32, .required = true },
};

const INT8_ROW_QUANT_OPERANDS = [_]c.OperandDecl{
    .{ .name = "s_out", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
    .{ .name = "n_rows", .spec = .scalar_u32, .required = true },
};

pub const graph_nax_attn_q8_quant: tree.Graph = makeMapGraphConvert(
    "nax_attn_q8_quant",
    VT_BF16,
    VT_F32,
    VT_I8,
    &NAX_ATTN_Q8_QUANT_OPERANDS,
    ROOT_CONSTRAINTS_12,
    4096,
    "NaxAttnQ8QuantCore",
    "attn/int8/nax_attention_q8.qkh.hpp",
    makeRefFn("nax_attn_q8_quant_core"),
    &node_nax_attn_q8_quant_loader,
    &node_nax_attn_q8_quant_store,
);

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

// ── Derived Host ABI Params Structs ──────────────────────────────────────────

pub const LaneAttnPartialParams = params.HostParamsType(graph_lane_attn_partial_bf16.single);
pub const LaneAttnTailParams = params.HostParamsType(graph_lane_attn_tail_bf16.single);
pub const LaneAttnMergeParams = params.HostParamsType(graph_lane_attn_merge_bf16.single);
pub const QsaScoreParams = params.HostParamsType(graph_qsa_score_bf16.single);
pub const QsaSelectTopKParams = params.HostParamsType(graph_qsa_select_topk.single);
pub const QsaGatherPrefillParams = params.HostParamsType(graph_qsa_gather_prefill_bf16.single);
pub const QsaGatherDecodePartialParams = params.HostParamsType(graph_qsa_gather_decode_partial_bf16.single);
pub const QsaGatherDecodeMergeParams = params.HostParamsType(graph_qsa_gather_decode_merge_bf16.single);
pub const NaxAttnQ8QuantParams = params.HostParamsType(graph_nax_attn_q8_quant.single);
pub const Int8RowQuantParams = params.HostParamsType(graph_int8_row_quant.single);
pub const QsaScoreDecodePooledParams = params.HostParamsType(graph_qsa_score_decode_pooled_bf16.single);

// ── Graph Catalogs (14 BF16 + 4 INT8 = 18 Total) ────────────────────────────

pub const BF16_GRAPHS = [_]GraphEntry{
    .{ .graph = graph_nax_prefill_bf16_dk128_wn1, .precision = .bf16 },
    .{ .graph = graph_nax_prefill_bf16_dk128_wn2, .precision = .bf16 },
    .{ .graph = graph_nax_prefill_bf16_dk192_wn1, .precision = .bf16 },
    .{ .graph = graph_nax_prefill_bf16_dk192_wn2, .precision = .bf16 },
    .{ .graph = graph_lane_attn_partial_bf16, .precision = .bf16 },
    .{ .graph = graph_lane_attn_tail_bf16, .precision = .bf16 },
    .{ .graph = graph_lane_attn_merge_bf16, .precision = .bf16 },
    .{ .graph = graph_qsa_score_bf16, .precision = .bf16 },
    .{ .graph = graph_qsa_select_topk, .precision = .bf16 },
    .{ .graph = graph_qsa_gather_prefill_bf16, .precision = .bf16 },
    .{ .graph = graph_qsa_gather_decode_partial_bf16, .precision = .bf16 },
    .{ .graph = graph_qsa_gather_decode_merge_bf16, .precision = .bf16 },
    .{ .graph = graph_qsa_tree_decode_batch_bf16, .precision = .bf16 },
    .{ .graph = graph_qsa_score_decode_pooled_bf16, .precision = .bf16, .math_mode = "mlx_safe" },
};

pub const INT8_GRAPHS = [_]GraphEntry{
    .{ .graph = graph_nax_prefill_int8_dk256_wn2, .precision = .int8, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_prefill_int8_dk256_wn2_gen, .precision = .int8, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_attn_q8_quant, .precision = .int8 },
    .{ .graph = graph_qsa_score_int8, .precision = .int8 },
    .{ .graph = graph_int8_row_quant, .precision = .int8 },
};

pub const GRAPHS = BF16_GRAPHS ++ INT8_GRAPHS;

comptime {
    @setEvalBranchQuota(200_000);
    for (GRAPHS) |entry| {
        _ = tree.assertValidGraph(entry.graph, .fast_lossless, .metal);
    }

    // Verify exact C++ ABI sizes for all host-marshaled structs.
    if (@sizeOf(NaxPrefillCfg) != 28 * 4) @compileError("NaxPrefillCfg must be 28 int32 words (112 bytes)");
    if (@sizeOf(QsaTreeDecodeMetaHeader) != 8 * 4) @compileError("QsaTreeDecodeMetaHeader must be 8 int32 words (32 bytes)");
    if (@sizeOf(QsaTreeDecodeLaneMeta) != 8 * 4) @compileError("QsaTreeDecodeLaneMeta must be 8 int32 words (32 bytes)");
    if (@sizeOf(LaneAttnPartialParams) != 44) @compileError("LaneAttnPartialParams ABI size drift");
    if (@sizeOf(LaneAttnTailParams) != 52) @compileError("LaneAttnTailParams ABI size drift");
    if (@sizeOf(LaneAttnMergeParams) != 24) @compileError("LaneAttnMergeParams ABI size drift");
    if (@sizeOf(QsaScoreParams) != 24) @compileError("QsaScoreParams ABI size drift");
    if (@sizeOf(QsaSelectTopKParams) != 12) @compileError("QsaSelectTopKParams ABI size drift");
    if (@sizeOf(QsaGatherPrefillParams) != 40) @compileError("QsaGatherPrefillParams ABI size drift");
    if (@sizeOf(QsaGatherDecodePartialParams) != 44) @compileError("QsaGatherDecodePartialParams ABI size drift");
    if (@sizeOf(QsaGatherDecodeMergeParams) != 16) @compileError("QsaGatherDecodeMergeParams ABI size drift");
    if (@sizeOf(NaxAttnQ8QuantParams) != 16) @compileError("NaxAttnQ8QuantParams ABI size drift");
    if (@sizeOf(Int8RowQuantParams) != 4) @compileError("Int8RowQuantParams ABI size drift");

    // Verify BF16 and INT8 QsaScoreParams layouts are identical.
    const score_i8_params = params.HostParamsType(graph_qsa_score_int8.single);
    if (@sizeOf(score_i8_params) != @sizeOf(QsaScoreParams)) {
        @compileError("qsa_score_int8 Params size drifted from qsa_score_bf16");
    }

    // Verify zero-scalar graphs elide the params buffer binding cleanly and respect Metal's 30-buffer cap.
    const prefill_bf16_abi = params.deriveRootAbiLayout(graph_nax_prefill_bf16_dk128_wn1.single, .metal);
    if (prefill_bf16_abi.hasParamsBinding() or prefill_bf16_abi.buffers.len != 8) {
        @compileError("nax_prefill_bf16 must have 8 buffers and elide params binding");
    }
    const prefill_int8_abi = params.deriveRootAbiLayout(graph_nax_prefill_int8_dk256_wn2.single, .metal);
    if (prefill_int8_abi.hasParamsBinding() or prefill_int8_abi.buffers.len != 12) {
        @compileError("nax_prefill_int8_dk256_wn2 must have 12 buffers and elide params binding");
    }
    const tree_batch_abi = params.deriveRootAbiLayout(graph_qsa_tree_decode_batch_bf16.single, .metal);
    if (tree_batch_abi.hasParamsBinding() or tree_batch_abi.buffers.len != 27) {
        @compileError("qsa_tree_decode_batch_bf16 must have 27 buffers (<= 30 cap) and elide params binding");
    }
}
