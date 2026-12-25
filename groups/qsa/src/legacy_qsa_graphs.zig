// SPDX-License-Identifier: Apache-2.0
//! Composable KGDAG graph definitions for the 6 legacy QSA plugin rows (`Package D`):
//!   - `qsa_attn_prefill_qkv_prep_bf16`        (`L222`, `QSA_KERNEL == 26`, `K26_QUANT_Q == 0`)
//!   - `qsa_tree_decode_parts_tree_bf16`       (`L275`, `QSA_KERNEL == 16`, `TREE_MODE == 1`)
//!   - `qsa_tree_decode_parts_linear_bf16`     (`QSA_KERNEL == 16`, `TREE_MODE == 0`)
//!   - `qsa_select_split_local_f32_t512_k512_d8` (`L351`, `QSA_KERNEL == 3`)
//!   - `qsa_select_split_merge_f32_t1024_k512_d8` (`L352`, `QSA_KERNEL == 4`)
//!   - `qsa_small_s_parts_bf16_nsg1_bk16_ns16` (`L353`, `QSA_KERNEL == 9`)
//!   - `qsa_dense_causal_nax_i8_paired_m0_bf16` (`L760`, `QSA_KERNEL == 27`, `K27_MODE == 0, XCHG_I16 == 0`)

const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;

pub const HEAD_DIM: u32 = 256;

const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_I8: c.ValueType = .{ .dtype = .int8 };
const VT_I32: c.ValueType = .{ .dtype = .int32 };
const VT_U32: c.ValueType = .{ .dtype = .uint32 };
const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };

const ALL_DTYPES = [_]c.DType{ .float32, .bfloat16, .float16, .int8, .int32, .uint32 };
const ALL_QUANTS = [_]c.QuantFormat{ .bf16, .fp16 };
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
    .{ .m = 1, .n = HEAD_DIM, .k = HEAD_DIM },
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
    .{ .in = VT_F32, .out = VT_I32 },
    .{ .in = VT_I8, .out = VT_I8 },
    .{ .in = VT_I8, .out = VT_F32 },
    .{ .in = VT_I8, .out = VT_BF16 },
    .{ .in = VT_I32, .out = VT_I32 },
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

// ── 1. QsaAttnPrefillQkvPrepBf16Core (L222) ─────────────────────────────────

pub const node_qsa_prefill_qkv_prep_bf16_loader: tree.KernelNode = tree.KernelNode.init(
    "qsa_prefill_qkv_prep_bf16_loader",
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
            bufRo("q_proj", VT_BF16),
            bufRo("k_proj", VT_BF16),
            bufRo("v_proj", VT_BF16),
            bufRo("qw", VT_BF16),
            bufRo("kw", VT_BF16),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "QsaAttnPrefillQkvPrepBf16Loader",
        .cpp_header = "qsa/qsa_attn_prefill_qkv_prep_bf16_core.qkh.hpp",
    },
    makeRef("qsa_prefill_qkv_prep_bf16_loader"),
    METAL_ONLY,
    null,
    null,
);

pub const node_qsa_prefill_qkv_prep_bf16_store: tree.KernelNode = tree.KernelNode.init(
    "qsa_prefill_qkv_prep_bf16_store",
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
            bufWo("oq", VT_BF16),
            bufWo("ok", VT_BF16),
            bufWo("ov", VT_BF16),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "QsaAttnPrefillQkvPrepBf16Store",
        .cpp_header = "qsa/qsa_attn_prefill_qkv_prep_bf16_core.qkh.hpp",
    },
    makeRef("qsa_prefill_qkv_prep_bf16_store"),
    METAL_ONLY,
    null,
    null,
);

pub const graph_qsa_attn_prefill_qkv_prep_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qsa_attn_prefill_qkv_prep_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "seq_len", .spec = .scalar_u32, .required = true },
                    .{ .name = "offset", .spec = .scalar_i32, .required = true },
                    .{ .name = "rope_dim", .spec = .scalar_u32, .required = true },
                    .{ .name = "rope_theta", .spec = .scalar_f32, .required = true },
                    .{ .name = "eps", .spec = .scalar_f32, .required = true },
                    .{ .name = "hq", .spec = .scalar_u32, .required = true },
                    .{ .name = "hk", .spec = .scalar_u32, .required = true },
                    .{ .name = "q_s1", .spec = .scalar_u32, .required = true },
                    .{ .name = "q_s2", .spec = .scalar_u32, .required = true },
                    .{ .name = "k_s1", .spec = .scalar_u32, .required = true },
                    .{ .name = "k_s2", .spec = .scalar_u32, .required = true },
                    .{ .name = "v_s1", .spec = .scalar_u32, .required = true },
                    .{ .name = "v_s2", .spec = .scalar_u32, .required = true },
                    .{ .name = "qw_s0", .spec = .scalar_u32, .required = true },
                    .{ .name = "kw_s0", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = HEAD_DIM,
                .cpp_symbol = "QsaAttnPrefillQkvPrepBf16Core",
                .cpp_header = "qsa/qsa_attn_prefill_qkv_prep_bf16_core.qkh.hpp",
            },
            ROOT_CONSTRAINTS,
            512,
            makeRef("qsa_attn_prefill_qkv_prep_bf16_core"),
            METAL_ONLY,
            .{ .in = &node_qsa_prefill_qkv_prep_bf16_loader, .store = &node_qsa_prefill_qkv_prep_bf16_store },
            MAP_SLOTS,
        ),
    },
};

// ── 2. QsaSmallSPartsCore (L353) ────────────────────────────────────────────

pub const node_qsa_small_s_parts_loader: tree.KernelNode = tree.KernelNode.init(
    "qsa_small_s_parts_bf16_nsg1_bk16_ns16_loader",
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
            bufRo("q", VT_BF16),
            bufRo("k", VT_BF16),
            bufRo("v", VT_BF16),
            bufRo("blocks", VT_I32),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "QsaSmallSPartsBf16Nsg1Bk16Ns16Loader",
        .cpp_header = "qsa/qsa_small_s_parts_core.qkh.hpp",
    },
    makeRef("qsa_small_s_parts_loader"),
    METAL_ONLY,
    null,
    null,
);

pub const node_qsa_small_s_parts_store: tree.KernelNode = tree.KernelNode.init(
    "qsa_small_s_parts_store",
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
            bufWo("pacc", VT_F32),
            bufWo("pml", VT_F32),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "QsaSmallSPartsStore",
        .cpp_header = "qsa/qsa_small_s_parts_core.qkh.hpp",
    },
    makeRef("qsa_small_s_parts_store"),
    METAL_ONLY,
    null,
    null,
);

pub const graph_qsa_small_s_parts_bf16_nsg1_bk16_ns16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qsa_small_s_parts_bf16_nsg1_bk16_ns16",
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
                    .{ .name = "hq", .spec = .scalar_u32, .required = true },
                    .{ .name = "hk", .spec = .scalar_u32, .required = true },
                    .{ .name = "offset", .spec = .scalar_i32, .required = true },
                    .{ .name = "ratio", .spec = .scalar_u32, .required = true },
                    .{ .name = "k_len", .spec = .scalar_u32, .required = true },
                    .{ .name = "kb", .spec = .scalar_u32, .required = true },
                    .{ .name = "scale", .spec = .scalar_f32, .required = true },
                    .{ .name = "q_s1", .spec = .scalar_u32, .required = true },
                    .{ .name = "q_s2", .spec = .scalar_u32, .required = true },
                    .{ .name = "q_s3", .spec = .scalar_u32, .required = true },
                    .{ .name = "k_s1", .spec = .scalar_u32, .required = true },
                    .{ .name = "k_s2", .spec = .scalar_u32, .required = true },
                    .{ .name = "k_s3", .spec = .scalar_u32, .required = true },
                    .{ .name = "v_s1", .spec = .scalar_u32, .required = true },
                    .{ .name = "v_s2", .spec = .scalar_u32, .required = true },
                    .{ .name = "v_s3", .spec = .scalar_u32, .required = true },
                    .{ .name = "bl_s1", .spec = .scalar_u32, .required = true },
                    .{ .name = "bl_s2", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = HEAD_DIM,
                .cpp_symbol = "QsaSmallSPartsCore",
                .cpp_header = "qsa/qsa_small_s_parts_core.qkh.hpp",
            },
            ROOT_CONSTRAINTS,
            12304,
            makeRef("qsa_small_s_parts_core"),
            METAL_ONLY,
            .{ .in = &node_qsa_small_s_parts_loader, .store = &node_qsa_small_s_parts_store },
            MAP_SLOTS,
        ),
    },
};

// ── 3. QsaTreeDecodePartsCore (L275, tree & linear) ─────────────────────────

fn makeTreeDecodePartsLoader(comptime id: []const u8, comptime sym: []const u8) tree.KernelNode {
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
                bufRo("q", VT_BF16),
                bufRo("hk", VT_BF16),
                bufRo("hv", VT_BF16),
                bufRo("nk", VT_BF16),
                bufRo("nv", VT_BF16),
                bufRo("blocks", VT_I32),
                bufRo("anc_mask", VT_U32),
            },
            .needs_context = COL_CTX,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = HEAD_DIM,
            .cpp_symbol = sym,
            .cpp_header = "qsa/qsa_tree_decode_parts_core.qkh.hpp",
        },
        makeRef(id),
        METAL_ONLY,
        null,
        null,
    );
}

pub const node_qsa_tree_decode_parts_tree_loader = makeTreeDecodePartsLoader(
    "qsa_tree_decode_parts_tree_bf16_loader",
    "QsaTreeDecodePartsTreeBf16Loader",
);
pub const node_qsa_tree_decode_parts_linear_loader = makeTreeDecodePartsLoader(
    "qsa_tree_decode_parts_linear_bf16_loader",
    "QsaTreeDecodePartsLinearBf16Loader",
);

pub const node_qsa_tree_decode_parts_store: tree.KernelNode = tree.KernelNode.init(
    "qsa_tree_decode_parts_store",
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
            bufWo("pacc", VT_F32),
            bufWo("pml", VT_F32),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "QsaTreeDecodePartsStore",
        .cpp_header = "qsa/qsa_tree_decode_parts_core.qkh.hpp",
    },
    makeRef("qsa_tree_decode_parts_store"),
    METAL_ONLY,
    null,
    null,
);

fn makeTreeDecodePartsGraph(comptime id: []const u8, comptime loader: *const tree.KernelNode) tree.Graph {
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
                        .{ .name = "q_len", .spec = .scalar_u32, .required = true },
                        .{ .name = "nk_len", .spec = .scalar_u32, .required = true },
                        .{ .name = "p0", .spec = .scalar_i32, .required = true },
                        .{ .name = "ratio", .spec = .scalar_u32, .required = true },
                        .{ .name = "kb", .spec = .scalar_u32, .required = true },
                        .{ .name = "scale", .spec = .scalar_f32, .required = true },
                        .{ .name = "nb_blk_limit", .spec = .scalar_i32, .required = true },
                        .{ .name = "ns", .spec = .scalar_u32, .required = true },
                        .{ .name = "ch", .spec = .scalar_u32, .required = true },
                        .{ .name = "q_s1", .spec = .scalar_u32, .required = true },
                        .{ .name = "q_s2", .spec = .scalar_u32, .required = true },
                        .{ .name = "q_s3", .spec = .scalar_u32, .required = true },
                        .{ .name = "hk_s1", .spec = .scalar_u32, .required = true },
                        .{ .name = "hk_s2", .spec = .scalar_u32, .required = true },
                        .{ .name = "hk_s3", .spec = .scalar_u32, .required = true },
                        .{ .name = "hv_s1", .spec = .scalar_u32, .required = true },
                        .{ .name = "hv_s2", .spec = .scalar_u32, .required = true },
                        .{ .name = "hv_s3", .spec = .scalar_u32, .required = true },
                        .{ .name = "nk_s1", .spec = .scalar_u32, .required = true },
                        .{ .name = "nk_s2", .spec = .scalar_u32, .required = true },
                        .{ .name = "nk_s3", .spec = .scalar_u32, .required = true },
                        .{ .name = "nv_s1", .spec = .scalar_u32, .required = true },
                        .{ .name = "nv_s2", .spec = .scalar_u32, .required = true },
                        .{ .name = "nv_s3", .spec = .scalar_u32, .required = true },
                        .{ .name = "bl_s1", .spec = .scalar_u32, .required = true },
                        .{ .name = "bl_s2", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = HEAD_DIM,
                    .cpp_symbol = "QsaTreeDecodePartsCore",
                    .cpp_header = "qsa/qsa_tree_decode_parts_core.qkh.hpp",
                },
                ROOT_CONSTRAINTS,
                8352,
                makeRef("qsa_tree_decode_parts_core"),
                METAL_ONLY,
                .{ .in = loader, .store = &node_qsa_tree_decode_parts_store },
                MAP_SLOTS,
            ),
        },
    };
}

pub const graph_qsa_tree_decode_parts_tree_bf16 =
    makeTreeDecodePartsGraph("qsa_tree_decode_parts_tree_bf16", &node_qsa_tree_decode_parts_tree_loader);
pub const graph_qsa_tree_decode_parts_linear_bf16 =
    makeTreeDecodePartsGraph("qsa_tree_decode_parts_linear_bf16", &node_qsa_tree_decode_parts_linear_loader);

// ── 4. QsaSelectSplitCore (L351 local & L352 merge) ─────────────────────────

pub const node_qsa_select_split_local_loader: tree.KernelNode = tree.KernelNode.init(
    "qsa_select_split_local_f32_t512_k512_d8_loader",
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
            bufRo("scores", VT_F32),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "QsaSelectSplitLocalF32T512K512D8Loader",
        .cpp_header = "qsa/qsa_select_split_core.qkh.hpp",
    },
    makeRef("qsa_select_split_local_loader"),
    METAL_ONLY,
    null,
    null,
);

pub const node_qsa_select_split_merge_loader: tree.KernelNode = tree.KernelNode.init(
    "qsa_select_split_merge_f32_t1024_k512_d8_loader",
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
            bufRo("scores", VT_F32),
            bufRo("local_ids", VT_I32),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "QsaSelectSplitMergeF32T1024K512D8Loader",
        .cpp_header = "qsa/qsa_select_split_core.qkh.hpp",
    },
    makeRef("qsa_select_split_merge_loader"),
    METAL_ONLY,
    null,
    null,
);

pub const node_qsa_select_split_store: tree.KernelNode = tree.KernelNode.init(
    "qsa_select_split_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES,
        .type_pairs = &.{.{ .in = VT_I32, .out = VT_I32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufWo("ids", VT_I32),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "QsaSelectSplitStore",
        .cpp_header = "qsa/qsa_select_split_core.qkh.hpp",
    },
    makeRef("qsa_select_split_store"),
    METAL_ONLY,
    null,
    null,
);

pub const graph_qsa_select_split_local_f32_t512_k512_d8: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qsa_select_split_local_f32_t512_k512_d8",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_I32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "seq_len", .spec = .scalar_u32, .required = true },
                    .{ .name = "nb", .spec = .scalar_u32, .required = true },
                    .{ .name = "offset", .spec = .scalar_i32, .required = true },
                    .{ .name = "ratio", .spec = .scalar_u32, .required = true },
                    .{ .name = "n_groups", .spec = .scalar_u32, .required = true },
                    .{ .name = "nc", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = HEAD_DIM,
                .cpp_symbol = "QsaSelectSplitCore",
                .cpp_header = "qsa/qsa_select_split_core.qkh.hpp",
            },
            ROOT_CONSTRAINTS,
            3104,
            makeRef("qsa_select_split_core"),
            METAL_ONLY,
            .{ .in = &node_qsa_select_split_local_loader, .store = &node_qsa_select_split_store },
            MAP_SLOTS,
        ),
    },
};

pub const graph_qsa_select_split_merge_f32_t1024_k512_d8: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qsa_select_split_merge_f32_t1024_k512_d8",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_I32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "seq_len", .spec = .scalar_u32, .required = true },
                    .{ .name = "nb", .spec = .scalar_u32, .required = true },
                    .{ .name = "offset", .spec = .scalar_i32, .required = true },
                    .{ .name = "ratio", .spec = .scalar_u32, .required = true },
                    .{ .name = "n_groups", .spec = .scalar_u32, .required = true },
                    .{ .name = "nc", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = HEAD_DIM,
                .cpp_symbol = "QsaSelectSplitCore",
                .cpp_header = "qsa/qsa_select_split_core.qkh.hpp",
            },
            ROOT_CONSTRAINTS,
            4128,
            makeRef("qsa_select_split_core"),
            METAL_ONLY,
            .{ .in = &node_qsa_select_split_merge_loader, .store = &node_qsa_select_split_store },
            MAP_SLOTS,
        ),
    },
};

// ── 5. QsaDenseCausalNaxI8PairedCore (L760) ─────────────────────────────────

pub const node_qsa_dense_causal_nax_i8_loader: tree.KernelNode = tree.KernelNode.init(
    "qsa_dense_causal_nax_i8_loader",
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
            bufRo("q_q", VT_I8),
            bufRo("q_s", VT_F32),
            bufRo("k_q", VT_I8),
            bufRo("k_s", VT_F32),
            bufRo("v_q", VT_I8),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "QsaDenseCausalNaxI8Loader",
        .cpp_header = "qsa/qsa_dense_causal_nax_i8_paired_core.qkh.hpp",
    },
    makeRef("qsa_dense_causal_nax_i8_loader"),
    METAL_ONLY,
    null,
    null,
);

pub const node_qsa_dense_causal_vm_scale_bf16_store: tree.KernelNode = tree.KernelNode.init(
    "qsa_dense_causal_vm_scale_bf16_store",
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
            bufRo("vm", VT_F32),
            bufWo("out", VT_BF16),
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "QsaDenseCausalVmScaleBf16Store",
        .cpp_header = "qsa/qsa_dense_causal_nax_i8_paired_core.qkh.hpp",
    },
    makeRef("qsa_dense_causal_vm_scale_bf16_store"),
    METAL_ONLY,
    null,
    null,
);

pub const graph_qsa_dense_causal_nax_i8_paired_m0_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qsa_dense_causal_nax_i8_paired_m0_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES,
                .type_pairs = &.{.{ .in = VT_I8, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "q_len", .spec = .scalar_u32, .required = true },
                    .{ .name = "offset", .spec = .scalar_i32, .required = true },
                    .{ .name = "k_len", .spec = .scalar_u32, .required = true },
                    .{ .name = "scale", .spec = .scalar_f32, .required = true },
                    .{ .name = "vm_s1", .spec = .scalar_u32, .required = true },
                    .{ .name = "vm_s2", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = HEAD_DIM,
                .cpp_symbol = "QsaDenseCausalNaxI8PairedCore",
                .cpp_header = "qsa/qsa_dense_causal_nax_i8_paired_core.qkh.hpp",
            },
            ROOT_CONSTRAINTS,
            4352,
            makeRef("qsa_dense_causal_nax_i8_paired_core"),
            METAL_ONLY,
            .{ .in = &node_qsa_dense_causal_nax_i8_loader, .store = &node_qsa_dense_causal_vm_scale_bf16_store },
            MAP_SLOTS,
        ),
    },
};

pub const GraphEntry = struct {
    graph: tree.Graph,
    served_base_name: ?[]const u8 = null,
};

pub const GRAPHS = [_]GraphEntry{
    .{ .graph = graph_qsa_attn_prefill_qkv_prep_bf16, .served_base_name = "tnx_attn_prefill_qkv_prep" },
    .{ .graph = graph_qsa_small_s_parts_bf16_nsg1_bk16_ns16, .served_base_name = "tnx_qsa_small_s_parts" },
    .{ .graph = graph_qsa_tree_decode_parts_tree_bf16, .served_base_name = "tnx_qsa_tree_decode_parts" },
    .{ .graph = graph_qsa_tree_decode_parts_linear_bf16, .served_base_name = "tnx_qsa_tree_decode_parts" },
    .{ .graph = graph_qsa_select_split_local_f32_t512_k512_d8, .served_base_name = "tnx_qsa_select_split_local" },
    .{ .graph = graph_qsa_select_split_merge_f32_t1024_k512_d8, .served_base_name = "tnx_qsa_select_split_merge" },
    .{ .graph = graph_qsa_dense_causal_nax_i8_paired_m0_bf16, .served_base_name = "tnx_qsa_dense_causal_nax_i8_paired" },
};

pub const AttnPrefillQkvPrepBf16Params = params.HostParamsType(graph_qsa_attn_prefill_qkv_prep_bf16.single);
pub const SmallSPartsParams = params.HostParamsType(graph_qsa_small_s_parts_bf16_nsg1_bk16_ns16.single);
pub const TreeDecodePartsParams = params.HostParamsType(graph_qsa_tree_decode_parts_tree_bf16.single);
pub const SelectSplitParams = params.HostParamsType(graph_qsa_select_split_local_f32_t512_k512_d8.single);
pub const DenseCausalNaxI8PairedParams = params.HostParamsType(graph_qsa_dense_causal_nax_i8_paired_m0_bf16.single);

comptime {
    @setEvalBranchQuota(200_000);
    const checks = [_]struct { g: tree.Graph, sz: usize }{
        .{ .g = graph_qsa_attn_prefill_qkv_prep_bf16, .sz = @sizeOf(AttnPrefillQkvPrepBf16Params) },
        .{ .g = graph_qsa_small_s_parts_bf16_nsg1_bk16_ns16, .sz = @sizeOf(SmallSPartsParams) },
        .{ .g = graph_qsa_tree_decode_parts_tree_bf16, .sz = @sizeOf(TreeDecodePartsParams) },
        .{ .g = graph_qsa_tree_decode_parts_linear_bf16, .sz = @sizeOf(TreeDecodePartsParams) },
        .{ .g = graph_qsa_select_split_local_f32_t512_k512_d8, .sz = @sizeOf(SelectSplitParams) },
        .{ .g = graph_qsa_select_split_merge_f32_t1024_k512_d8, .sz = @sizeOf(SelectSplitParams) },
        .{ .g = graph_qsa_dense_causal_nax_i8_paired_m0_bf16, .sz = @sizeOf(DenseCausalNaxI8PairedParams) },
    };
    for (checks) |ck| {
        const abi = params.deriveRootAbiLayout(ck.g.single, .metal);
        if (abi.params_size != ck.sz) {
            @compileError("Legacy QSA Params ABI size mismatch for " ++ ck.g.single.id());
        }
    }
}
