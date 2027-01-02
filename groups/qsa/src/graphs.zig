// SPDX-License-Identifier: Apache-2.0
//! Composable Metal 4.0 QSA (Query-Sparse Attention) KGDAG graphs (`turbonax_qsa`).
//!
//! Single owner of ALL served QSA compile-time constants (exported as `#define TNX_QSA_*` by
//! `turbonax-fusion-gen` and read by `scripts/gen_served_dispatch_table.py`).
//!
//! Covers all 15 served QSA prefill, selection, and S=1 decode rows:
//!   - `qsa_prep_idx_q_bf16`                      (L234: `tnx_qsa_prep_idx_q`)
//!   - `qsa_kvstats_part_bf16`                    (L254: `tnx_qsa_kvstats_part`)
//!   - `qsa_kvstats_merge_f32`                    (L253: `tnx_qsa_kvstats_merge`)
//!   - `qsa_kvprep_256_blk_bf16`                  (L257: `tnx_qsa_kvprep_256`, `BLK_KV=1`)
//!   - `qsa_kvprep_256_flat_bf16`                 (L761: `tnx_qsa_kvprep_256`, `BLK_KV=0`)
//!   - `qsa_score_i8_nax_nsg4_f16`                (L263: `tnx_qsa_score_i8`, `NSGVAL=4, K12_MODE=3, OUT_T=half`)
//!   - `qsa_select_packed_f16_t512_k512_d8`       (L274: `half,  512, 512, 8,  1, 16`)
//!   - `qsa_select_packed_f32_t512_k512_d11`      (L51:  `float, 512, 512, 11, 1, 16`)
//!   - `qsa_select_packed_f32_t512_k64_d11`       (L237: `float, 512, 64,  11, 1, 16`)
//!   - `qsa_select_packed_f16_t128_k512_d8`       (L308: `half,  128, 512, 8,  1, 32`)
//!   - `qsa_select_packed_f16_t512_k512_d11`      (L350: `half,  512, 512, 11, 1, 16`)
//!   - `qsa_prefill_nax_i8_paired_m11_bf16`       (L258: `tnx_qsa_prefill_nax_i8_paired`, `K21_MODE=11`)
//!   - `qsa_decode_parts_gqa8_ch32_bf16`          (L262: `tnx_qsa_decode_parts`, `GQA=8, CH=32, RATIO_DIV_CH=1`)
//!   - `qsa_decode_merge_ns65_bf16`               (L271: `tnx_qsa_decode_merge`, `NS=65`)
//!   - `qsa_decode_merge_ns64_bf16`               (L759: `tnx_qsa_decode_merge`, `NS=64`)

const std = @import("std");
const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;

pub const IDX_HEADS: u32 = 4;
pub const IDX_DIM: u32 = 128;
pub const HEAD_DIM: u32 = 256;
pub const GQA_SERVED: u32 = 8;
pub const RATIO_SERVED: u32 = 4;
pub const DECODE_CH: u32 = 32;
pub const DECODE_NS_64: u32 = 64;
pub const DECODE_NS_65: u32 = 65;
pub const PREFILL_TOPK_CAP: u32 = 512;
pub const PREFILL_CAP_R: u32 = 514;

// Single-owner `mlxserve_qk_norm_rope_256` geometry constants (L123 S=1, L243 S=8, L242 S=32).
pub const QK256_HQ: u32 = 16;
pub const QK256_HK: u32 = 2;
pub const QK256_HEAD_DIM: u32 = 256;
pub const QK256_ROPE_DIMS: u32 = 64;
pub const QK256_MIN_SEQ: u32 = 1;
pub const QK256_MAX_SEQ: u32 = 32;
pub const QK256_TG_THREADS: u32 = 64;
pub const QK256_SMEM_BYTES: u32 = 16;

comptime {
    if (IDX_HEADS != 4) @compileError("QSA served graphs require IDX_HEADS == 4");
    if (IDX_DIM != 128) @compileError("QSA served graphs require IDX_DIM == 128");
    if (HEAD_DIM != 256) @compileError("QSA served graphs require HEAD_DIM == 256");
    if (GQA_SERVED != 8) @compileError("QSA served graphs require GQA_SERVED == 8");
    if (RATIO_SERVED != 4) @compileError("QSA served graphs require RATIO_SERVED == 4");
    if (DECODE_CH != 32) @compileError("QSA served decode graphs require DECODE_CH == 32");
    if (PREFILL_CAP_R != 514) @compileError("QsaPrefillNaxI8PairedCore requires PREFILL_CAP_R == 514");
    if (QK256_HQ != 16 or QK256_HK != 2 or QK256_HEAD_DIM != 256 or QK256_ROPE_DIMS != 64) {
        @compileError("QsaQkNormRope256Core requires HQ=16, HK=2, HD=256, RD=64");
    }
    if (QK256_SMEM_BYTES < 8 or (QK256_SMEM_BYTES % 16) != 0) {
        @compileError("QsaQkNormRope256Core requires 16-byte aligned SMEM >= 8 bytes");
    }
}

const bf16_qsa_graphs = @import("bf16_qsa_graphs.zig");
const oq4e_attn_graphs = @import("oq4e_attn_graphs.zig");
pub const legacy_qsa_graphs = @import("legacy_qsa_graphs.zig");
pub const unified_graphs = @import("unified_graphs.zig");

pub const GraphEntry = struct {
    graph: tree.Graph,
    served_base_name: ?[]const u8 = null,
    unserved_math_mode: ?[]const u8 = null,
};

const ALL_DTYPES = [_]c.DType{ .float32, .float16, .bfloat16, .int8, .int32, .uint32 };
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
    .max_buffers = 16,
};

const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };
const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_F16: c.ValueType = .{ .dtype = .float16 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_I8: c.ValueType = .{ .dtype = .int8 };
const VT_I32: c.ValueType = .{ .dtype = .int32 };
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

fn makeRef(comptime tag: []const u8) *const fn (*tree.CpuRefContext) anyerror!void {
    return struct {
        fn run(ctx: *tree.CpuRefContext) anyerror!void {
            try ctx.record(tag);
        }
    }.run;
}

const TILES_QSA = [_]c.TileShape{
    .{ .m = 1, .n = HEAD_DIM, .k = IDX_DIM },
};

const ALL_TYPE_PAIRS = [_]c.TypePair{
    .{ .in = VT_BF16, .out = VT_BF16 },
    .{ .in = VT_BF16, .out = VT_F32 },
    .{ .in = VT_F32, .out = VT_F32 },
    .{ .in = VT_F32, .out = VT_BF16 },
    .{ .in = VT_F32, .out = VT_F16 },
    .{ .in = VT_F32, .out = VT_I8 },
    .{ .in = VT_F16, .out = VT_F16 },
    .{ .in = VT_I8, .out = VT_I8 },
    .{ .in = VT_I32, .out = VT_I32 },
};

const MAP_SLOTS_QSA: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_QSA,
        .accepted_type_pairs = &ALL_TYPE_PAIRS,
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_QSA,
        .accepted_type_pairs = &ALL_TYPE_PAIRS,
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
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

// ── 1. QsaPrepIdxQCore (L234) ────────────────────────────────────────────────

pub const node_qsa_rms_norm_rope64_hook: tree.KernelNode = tree.KernelNode.init(
    "qsa_rms_norm_rope64_hook",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufRo("q_norm", VT_BF16),
            bufRo("pos", VT_I32),
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = IDX_DIM,
        .cpp_symbol = "QsaRmsNormRope64Hook",
        .cpp_header = "qsa/qsa_prep_idx_q_core.qkh.hpp",
    },
    makeRef("qsa_rms_norm_rope64_hook"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_qsa_idx_q_slice_loader: tree.KernelNode = tree.KernelNode.init(
    "qsa_idx_q_slice_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{bufRo("qk", VT_BF16)},
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = IDX_DIM,
        .cpp_symbol = "QsaIdxQSliceLoader",
        .cpp_header = "qsa/qsa_prep_idx_q_core.qkh.hpp",
    },
    makeRef("qsa_idx_q_slice_loader"),
    METAL_ONLY_BACKEND,
    null,
    &node_qsa_rms_norm_rope64_hook,
);

pub const node_qsa_idx_q_transpose_store: tree.KernelNode = tree.KernelNode.init(
    "qsa_idx_q_transpose_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{bufWo("out", VT_BF16)},
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = IDX_DIM,
        .cpp_symbol = "QsaIdxQTransposeStore",
        .cpp_header = "qsa/qsa_prep_idx_q_core.qkh.hpp",
    },
    makeRef("qsa_idx_q_transpose_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_qsa_prep_idx_q_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qsa_prep_idx_q_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_QSA,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "n_q", .spec = .scalar_u32, .required = true },
                    .{ .name = "rope_dims", .spec = .scalar_u32, .required = true },
                    .{ .name = "rope_theta", .spec = .scalar_f32, .required = true },
                    .{ .name = "eps", .spec = .scalar_f32, .required = true },
                    .{ .name = "use_offset", .spec = .scalar_u32, .required = true },
                    .{ .name = "offset", .spec = .scalar_i32, .required = true },
                    .{ .name = "qk_s1", .spec = .scalar_u32, .required = true },
                    .{ .name = "qk_s2", .spec = .scalar_u32, .required = true },
                    .{ .name = "pos_s0", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = IDX_DIM,
                .cpp_symbol = "QsaPrepIdxQCore",
                .cpp_header = "qsa/qsa_prep_idx_q_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            0,
            makeRef("qsa_prep_idx_q_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_qsa_idx_q_slice_loader, .store = &node_qsa_idx_q_transpose_store },
            MAP_SLOTS_QSA,
        ).withFnConstParams(&.{ "rope_dims", "use_offset", "qk_s1", "qk_s2", "pos_s0" }),
    },
};

pub const node_qsa_rms_norm_rope64_angles_hook: tree.KernelNode = tree.KernelNode.init(
    "qsa_rms_norm_rope64_angles_hook",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufRo("q_norm", VT_BF16),
            bufRo("angles", VT_F32),
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = IDX_DIM,
        .cpp_symbol = "QsaRmsNormRope64AnglesHook",
        .cpp_header = "qsa/qsa_prep_idx_q_core.qkh.hpp",
    },
    makeRef("qsa_rms_norm_rope64_angles_hook"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_qsa_idx_q_slice_angles_loader: tree.KernelNode = tree.KernelNode.init(
    "qsa_idx_q_slice_angles_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{bufRo("qk", VT_BF16)},
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = IDX_DIM,
        .cpp_symbol = "QsaIdxQSliceLoader",
        .cpp_header = "qsa/qsa_prep_idx_q_core.qkh.hpp",
    },
    makeRef("qsa_idx_q_slice_angles_loader"),
    METAL_ONLY_BACKEND,
    null,
    &node_qsa_rms_norm_rope64_angles_hook,
);

pub const graph_qsa_prep_idx_q_angles_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qsa_prep_idx_q_angles_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_QSA,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "n_q", .spec = .scalar_u32, .required = true },
                    .{ .name = "eps", .spec = .scalar_f32, .required = true },
                    .{ .name = "qk_s1", .spec = .scalar_u32, .required = true },
                    .{ .name = "qk_s2", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = IDX_DIM,
                .cpp_symbol = "QsaPrepIdxQCore",
                .cpp_header = "qsa/qsa_prep_idx_q_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            0,
            makeRef("qsa_prep_idx_q_angles_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_qsa_idx_q_slice_angles_loader, .store = &node_qsa_idx_q_transpose_store },
            MAP_SLOTS_QSA,
        ).withFnConstParams(&.{ "qk_s1", "qk_s2" }),
    },
};

// ── 2. QsaKvStatsPartCore (L254), QsaKvStatsMergeCore (L253), QsaKvPrep256Core (L257, L761) ──

pub const node_qsa_kv_strided_bf16_loader: tree.KernelNode = tree.KernelNode.init(
    "qsa_kv_strided_bf16_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{ bufRo("k", VT_BF16), bufRo("v", VT_BF16) },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "QsaKvStridedBf16Loader",
        .cpp_header = "qsa/qsa_kvprep_core.qkh.hpp",
    },
    makeRef("qsa_kv_strided_bf16_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_qsa_kvstats_part_store: tree.KernelNode = tree.KernelNode.init(
    "qsa_kvstats_part_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{bufWo("part", VT_F32)},
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "QsaKvStatsPartStore",
        .cpp_header = "qsa/qsa_kvprep_core.qkh.hpp",
    },
    makeRef("qsa_kvstats_part_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_qsa_kvstats_part_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qsa_kvstats_part_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_QSA,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "hkv", .spec = .scalar_u32, .required = true },
                    .{ .name = "k_len", .spec = .scalar_u32, .required = true },
                    .{ .name = "n_splits", .spec = .scalar_u32, .required = true },
                    .{ .name = "k_s1", .spec = .scalar_u32, .required = true },
                    .{ .name = "k_s2", .spec = .scalar_u32, .required = true },
                    .{ .name = "k_s3", .spec = .scalar_u32, .required = true },
                    .{ .name = "v_s1", .spec = .scalar_u32, .required = true },
                    .{ .name = "v_s2", .spec = .scalar_u32, .required = true },
                    .{ .name = "v_s3", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = HEAD_DIM,
                .cpp_symbol = "QsaKvStatsPartCore",
                .cpp_header = "qsa/qsa_kvprep_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            8 * HEAD_DIM * 4,
            makeRef("qsa_kvstats_part_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_qsa_kv_strided_bf16_loader, .store = &node_qsa_kvstats_part_store },
            MAP_SLOTS_QSA,
        ),
    },
};

pub const node_qsa_kvstats_part_loader: tree.KernelNode = tree.KernelNode.init(
    "qsa_kvstats_part_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{bufRo("part", VT_F32)},
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "QsaKvStatsPartLoader",
        .cpp_header = "qsa/qsa_kvprep_core.qkh.hpp",
    },
    makeRef("qsa_kvstats_part_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_qsa_kvstats_merge_store: tree.KernelNode = tree.KernelNode.init(
    "qsa_kvstats_merge_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{ bufWo("k_mu", VT_F32), bufWo("vm", VT_F32) },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "QsaKvStatsMergeStore",
        .cpp_header = "qsa/qsa_kvprep_core.qkh.hpp",
    },
    makeRef("qsa_kvstats_merge_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_qsa_kvstats_merge_f32: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qsa_kvstats_merge_f32",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_QSA,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "hkv", .spec = .scalar_u32, .required = true },
                    .{ .name = "k_len", .spec = .scalar_u32, .required = true },
                    .{ .name = "n_splits", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = HEAD_DIM,
                .cpp_symbol = "QsaKvStatsMergeCore",
                .cpp_header = "qsa/qsa_kvprep_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            0,
            makeRef("qsa_kvstats_merge_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_qsa_kvstats_part_loader, .store = &node_qsa_kvstats_merge_store },
            MAP_SLOTS_QSA,
        ),
    },
};

pub const node_qsa_kvprep_bf16_loader: tree.KernelNode = tree.KernelNode.init(
    "qsa_kvprep_bf16_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufRo("k", VT_BF16),
            bufRo("v", VT_BF16),
            bufRo("k_mu", VT_F32),
            bufRo("vm", VT_F32),
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "QsaKvPrepBf16Loader",
        .cpp_header = "qsa/qsa_kvprep_core.qkh.hpp",
    },
    makeRef("qsa_kvprep_bf16_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

fn makeKvPrepStoreNode(comptime id: []const u8, comptime sym: []const u8) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_QSA,
            .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                bufWo("kq", VT_I8),
                bufWo("ks", VT_F32),
                bufWo("vq", VT_I8),
            },
            .needs_context = COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = HEAD_DIM,
            .cpp_symbol = sym,
            .cpp_header = "qsa/qsa_kvprep_core.qkh.hpp",
        },
        makeRef(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

pub const node_qsa_kv_block_packed_store = makeKvPrepStoreNode("qsa_kv_block_packed_store", "QsaKvBlockPackedStore");
pub const node_qsa_kv_flat_store = makeKvPrepStoreNode("qsa_kv_flat_store", "QsaKvFlatStore");

fn makeKvPrepGraph(comptime id: []const u8, comptime store: *const tree.KernelNode) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILES_QSA,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_I8 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        .{ .name = "hkv", .spec = .scalar_u32, .required = true },
                        .{ .name = "kv_len", .spec = .scalar_u32, .required = true },
                        .{ .name = "k_s1", .spec = .scalar_u32, .required = true },
                        .{ .name = "k_s2", .spec = .scalar_u32, .required = true },
                        .{ .name = "k_s3", .spec = .scalar_u32, .required = true },
                        .{ .name = "v_s1", .spec = .scalar_u32, .required = true },
                        .{ .name = "v_s2", .spec = .scalar_u32, .required = true },
                        .{ .name = "v_s3", .spec = .scalar_u32, .required = true },
                        .{ .name = "mu_s1", .spec = .scalar_u32, .required = true },
                        .{ .name = "mu_s2", .spec = .scalar_u32, .required = true },
                        .{ .name = "vm_s1", .spec = .scalar_u32, .required = true },
                        .{ .name = "vm_s2", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = HEAD_DIM,
                    .cpp_symbol = "QsaKvPrep256Core",
                    .cpp_header = "qsa/qsa_kvprep_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                0,
                makeRef("qsa_kvprep_256_core"),
                METAL_ONLY_BACKEND,
                .{ .in = &node_qsa_kvprep_bf16_loader, .store = store },
                MAP_SLOTS_QSA,
            ),
        },
    };
}

pub const graph_qsa_kvprep_256_blk_bf16 = makeKvPrepGraph("qsa_kvprep_256_blk_bf16", &node_qsa_kv_block_packed_store);
pub const graph_qsa_kvprep_256_flat_bf16 = makeKvPrepGraph("qsa_kvprep_256_flat_bf16", &node_qsa_kv_flat_store);

// ── 3. QsaScoreI8NaxCore (L263) ──────────────────────────────────────────────

pub const node_qsa_score_i8_loader: tree.KernelNode = tree.KernelNode.init(
    "qsa_score_i8_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufRo("q_q", VT_I8),
            bufRo("q_s", VT_F32),
            bufRo("pool_q", VT_I8),
            bufRo("pool_s", VT_F32),
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = IDX_DIM,
        .cpp_symbol = "QsaScoreI8Loader",
        .cpp_header = "qsa/qsa_score_i8_core.qkh.hpp",
    },
    makeRef("qsa_score_i8_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_qsa_score_half_store: tree.KernelNode = tree.KernelNode.init(
    "qsa_score_half_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{bufWo("out", VT_F16)},
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = IDX_DIM,
        .cpp_symbol = "QsaScoreHalfStore",
        .cpp_header = "qsa/qsa_score_i8_core.qkh.hpp",
    },
    makeRef("qsa_score_half_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_qsa_score_i8_nax_nsg4_f16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qsa_score_i8_nax_nsg4_f16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_QSA,
                .type_pairs = &.{.{ .in = VT_I8, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "q_tot_rows", .spec = .scalar_u32, .required = true },
                    .{ .name = "q_row_off", .spec = .scalar_u32, .required = true },
                    .{ .name = "nb", .spec = .scalar_u32, .required = true },
                    .{ .name = "rows", .spec = .scalar_u32, .required = true },
                    .{ .name = "nsh", .spec = .scalar_u32, .required = true },
                    .{ .name = "causal_off", .spec = .scalar_i32, .required = true },
                    .{ .name = "causal_ratio", .spec = .scalar_i32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = IDX_DIM,
                .cpp_symbol = "QsaScoreI8NaxCore",
                .cpp_header = "qsa/qsa_score_i8_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            4096 + 128,
            makeRef("qsa_score_i8_nax_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_qsa_score_i8_loader, .store = &node_qsa_score_half_store },
            MAP_SLOTS_QSA,
        ),
    },
};

// ── 4. QsaSelectPackedCore (ALL 5 served rows: L274, L51, L237, L308, L350) ──

pub const node_qsa_select_id_store: tree.KernelNode = tree.KernelNode.init(
    "qsa_select_id_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_I32, .out = VT_I32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{bufWo("ids", VT_I32)},
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = IDX_DIM,
        .cpp_symbol = "QsaSelectIdStore",
        .cpp_header = "qsa/qsa_select_packed_core.qkh.hpp",
    },
    makeRef("qsa_select_id_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

fn makeSelectLoader(comptime id: []const u8, comptime sym: []const u8, comptime vt: c.ValueType) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_QSA,
            .type_pairs = &.{.{ .in = vt, .out = vt }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{bufRo("scores", vt)},
            .needs_context = COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = IDX_DIM,
            .cpp_symbol = sym,
            .cpp_header = "qsa/qsa_select_packed_core.qkh.hpp",
        },
        makeRef(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

pub const SelectPolicyConfig = struct {
    tgs: u32,
    topk: u32,
    digits: u32,
    items_thr: u32,
};

pub const SELECT_F16_T512_K512_D8: SelectPolicyConfig = .{ .tgs = 512, .topk = 512, .digits = 8, .items_thr = 16 };
pub const SELECT_F32_T512_K512_D11: SelectPolicyConfig = .{ .tgs = 512, .topk = 512, .digits = 11, .items_thr = 16 };
pub const SELECT_F16_T128_K512_D8: SelectPolicyConfig = .{ .tgs = 128, .topk = 512, .digits = 8, .items_thr = 32 };
pub const SELECT_F16_T512_K512_D11: SelectPolicyConfig = .{ .tgs = 512, .topk = 512, .digits = 11, .items_thr = 16 };

pub const node_qsa_select_f16_t512_k512_d8_loader = makeSelectLoader("qsa_select_f16_t512_k512_d8_loader", "QsaSelectHalf512K512D8Loader", VT_F16);
pub const node_qsa_select_f32_t512_k512_d11_loader = makeSelectLoader("qsa_select_f32_t512_k512_d11_loader", "QsaSelectF32T512K512D11Loader", VT_F32);
pub const node_qsa_select_f16_t128_k512_d8_loader = makeSelectLoader("qsa_select_f16_t128_k512_d8_loader", "QsaSelectHalf128K512D8Loader", VT_F16);
pub const node_qsa_select_f16_t512_k512_d11_loader = makeSelectLoader("qsa_select_f16_t512_k512_d11_loader", "QsaSelectHalf512K512D11Loader", VT_F16);

pub fn selectSmemBytes(comptime tgs: u32, comptime digits: u32) u32 {
    const bins: u32 = if (digits == 8) 256 else 2048;
    const nbanks: u32 = if (digits == 8) 2 else 1;
    const hist_db: u32 = if (digits == 8 and tgs >= 64) 2 else 1;
    const hist_b: u32 = hist_db * nbanks * bins * 4;
    const nsimd: u32 = tgs / 32;
    const sgs_b: u32 = ((2 * nsimd * 4) + 15) & ~@as(u32, 15);
    return hist_b + sgs_b + 32;
}

fn makeSelectGraph(
    comptime id: []const u8,
    comptime loader: *const tree.KernelNode,
    comptime in_vt: c.ValueType,
    comptime tgs: u32,
    comptime digits: u32,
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
                    .supported_tiles = &TILES_QSA,
                    .type_pairs = &.{.{ .in = in_vt, .out = VT_I32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        .{ .name = "seq_len", .spec = .scalar_u32, .required = true },
                        .{ .name = "nb", .spec = .scalar_u32, .required = true },
                        .{ .name = "q_offset", .spec = .scalar_i32, .required = true },
                        .{ .name = "ratio", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = IDX_DIM,
                    .cpp_symbol = "QsaSelectPackedCore",
                    .cpp_header = "qsa/qsa_select_packed_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                selectSmemBytes(tgs, digits),
                makeRef("qsa_select_packed_core"),
                METAL_ONLY_BACKEND,
                .{ .in = loader, .store = &node_qsa_select_id_store },
                MAP_SLOTS_QSA,
            ).withFnConstParams(&.{"ratio"}),
        },
    };
}

pub const graph_qsa_select_packed_f16_t512_k512_d8 =
    makeSelectGraph("qsa_select_packed_f16_t512_k512_d8", &node_qsa_select_f16_t512_k512_d8_loader, VT_F16, SELECT_F16_T512_K512_D8.tgs, SELECT_F16_T512_K512_D8.digits);
pub const graph_qsa_select_packed_f32_t512_k512_d11 =
    makeSelectGraph("qsa_select_packed_f32_t512_k512_d11", &node_qsa_select_f32_t512_k512_d11_loader, VT_F32, SELECT_F32_T512_K512_D11.tgs, SELECT_F32_T512_K512_D11.digits);
pub const graph_qsa_select_packed_f16_t128_k512_d8 =
    makeSelectGraph("qsa_select_packed_f16_t128_k512_d8", &node_qsa_select_f16_t128_k512_d8_loader, VT_F16, SELECT_F16_T128_K512_D8.tgs, SELECT_F16_T128_K512_D8.digits);
pub const graph_qsa_select_packed_f16_t512_k512_d11 =
    makeSelectGraph("qsa_select_packed_f16_t512_k512_d11", &node_qsa_select_f16_t512_k512_d11_loader, VT_F16, SELECT_F16_T512_K512_D11.tgs, SELECT_F16_T512_K512_D11.digits);

/// The f32 policy for many requests in one launch (`many_requests.zig`).
pub const node_qsa_select_requests_loader: tree.KernelNode = tree.KernelNode.init(
    "qsa_select_requests_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufRo("scores", VT_F32),
            bufRo("requests", VT_U32),
            bufRo("extra_blocks", VT_U32),
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = IDX_DIM,
        .cpp_symbol = "QsaSelectF32T512K512D11RequestsLoader",
        .cpp_header = "qsa/qsa_select_packed_core.qkh.hpp",
    },
    makeRef("qsa_select_requests_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_qsa_select_packed_requests_f32: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qsa_select_packed_requests_f32",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_QSA,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_I32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "w_max", .spec = .scalar_u32, .required = true },
                    .{ .name = "nb_max", .spec = .scalar_u32, .required = true },
                    .{ .name = "ratio", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = IDX_DIM,
                .cpp_symbol = "QsaSelectPackedCore",
                .cpp_header = "qsa/qsa_select_packed_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            selectSmemBytes(SELECT_F32_T512_K512_D11.tgs, SELECT_F32_T512_K512_D11.digits),
            makeRef("qsa_select_packed_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_qsa_select_requests_loader, .store = &node_qsa_select_id_store },
            MAP_SLOTS_QSA,
        ).withFnConstParams(&.{"ratio"}),
    },
};

// ── 4b. QsaSelectSplitLocalCore + QsaSelectSplitMergeCore (16-way split radix) ─

pub const SELECT_SPLIT_G: u32 = 16;
pub const SELECT_SPLIT_TOPK: u32 = 512;
pub const SELECT_SPLIT_LOCAL_TGS: u32 = 512;
pub const SELECT_SPLIT_MERGE_TGS: u32 = 1024;
pub const SELECT_SPLIT_DIGITS: u32 = 8;

pub fn selectSplitLocalSmemBytes() u32 {
    const hist_b: u32 = 2 * 256 * 4;
    const nsimd: u32 = SELECT_SPLIT_LOCAL_TGS / 32;
    const sgs_b: u32 = ((2 * nsimd * 4) + 15) & ~@as(u32, 15);
    return hist_b + sgs_b + 32;
}

pub fn selectSplitMergeSmemBytes() u32 {
    const hist_b: u32 = 2 * 256 * 4;
    const nsimd: u32 = SELECT_SPLIT_MERGE_TGS / 32;
    const sgs_b: u32 = ((2 * nsimd * 4) + 15) & ~@as(u32, 15);
    return hist_b + sgs_b + 32;
}

fn makeSelectSplitLoader(comptime id: []const u8, comptime sym: []const u8, comptime vt: c.ValueType, comptime operands: []const c.OperandDecl) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_QSA,
            .type_pairs = &.{.{ .in = vt, .out = vt }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = operands,
            .needs_context = COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = IDX_DIM,
            .cpp_symbol = sym,
            .cpp_header = "qsa/qsa_select_split_core.qkh.hpp",
        },
        makeRef(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

pub const node_qsa_select_split_local_f32_g16_t512_k512_d8_loader =
    makeSelectSplitLoader("qsa_select_split_local_f32_g16_t512_k512_d8_loader", "QsaSelectSplitLocalF32G16T512K512D8Loader", VT_F32, &.{bufRo("scores", VT_F32)});
pub const node_qsa_select_split_local_f16_g16_t512_k512_d8_loader =
    makeSelectSplitLoader("qsa_select_split_local_f16_g16_t512_k512_d8_loader", "QsaSelectSplitLocalF16G16T512K512D8Loader", VT_F16, &.{bufRo("scores", VT_F16)});

pub const node_qsa_select_split_merge_f32_g16_t1024_k512_d8_loader =
    makeSelectSplitLoader("qsa_select_split_merge_f32_g16_t1024_k512_d8_loader", "QsaSelectSplitMergeF32G16T1024K512D8Loader", VT_F32, &.{ bufRo("scores", VT_F32), bufRo("local_ids", VT_I32) });
pub const node_qsa_select_split_merge_f16_g16_t1024_k512_d8_loader =
    makeSelectSplitLoader("qsa_select_split_merge_f16_g16_t1024_k512_d8_loader", "QsaSelectSplitMergeF16G16T1024K512D8Loader", VT_F16, &.{ bufRo("scores", VT_F16), bufRo("local_ids", VT_I32) });

/// The f32 split for many requests in one launch per stage (`many_requests.zig`).
pub const node_qsa_select_split_local_requests_loader =
    makeSelectSplitLoader("qsa_select_split_local_requests_loader", "QsaSelectSplitLocalF32RequestsLoader", VT_F32, &.{ bufRo("scores", VT_F32), bufRo("requests", VT_U32), bufRo("extra_blocks", VT_U32) });
pub const node_qsa_select_split_merge_requests_loader =
    makeSelectSplitLoader("qsa_select_split_merge_requests_loader", "QsaSelectSplitMergeF32RequestsLoader", VT_F32, &.{ bufRo("scores", VT_F32), bufRo("local_ids", VT_I32), bufRo("requests", VT_U32) });

pub const node_qsa_select_split_local_store: tree.KernelNode = tree.KernelNode.init(
    "qsa_select_split_local_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_I32, .out = VT_I32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{bufWo("local_ids", VT_I32)},
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = IDX_DIM,
        .cpp_symbol = "QsaSelectSplitLocalStore",
        .cpp_header = "qsa/qsa_select_split_core.qkh.hpp",
    },
    makeRef("qsa_select_split_local_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_qsa_select_split_merge_store: tree.KernelNode = tree.KernelNode.init(
    "qsa_select_split_merge_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_I32, .out = VT_I32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{bufWo("ids", VT_I32)},
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = IDX_DIM,
        .cpp_symbol = "QsaSelectSplitMergeStore",
        .cpp_header = "qsa/qsa_select_split_core.qkh.hpp",
    },
    makeRef("qsa_select_split_merge_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const SELECT_SPLIT_LOCAL_OPERANDS = [_]c.OperandDecl{
    .{ .name = "seq_len", .spec = .scalar_u32, .required = true },
    .{ .name = "nb", .spec = .scalar_u32, .required = true },
    .{ .name = "q_offset", .spec = .scalar_i32, .required = true },
    .{ .name = "ratio", .spec = .scalar_u32, .required = true },
};
const SELECT_SPLIT_MERGE_OPERANDS = [_]c.OperandDecl{
    .{ .name = "seq_len", .spec = .scalar_u32, .required = true },
    .{ .name = "nb", .spec = .scalar_u32, .required = true },
};

fn makeSelectSplitLocalGraph(
    comptime id: []const u8,
    comptime loader: *const tree.KernelNode,
    comptime in_vt: c.ValueType,
    comptime operands: []const c.OperandDecl,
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
                    .supported_tiles = &TILES_QSA,
                    .type_pairs = &.{.{ .in = in_vt, .out = VT_I32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = operands,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = IDX_DIM,
                    .cpp_symbol = "QsaSelectSplitLocalCore",
                    .cpp_header = "qsa/qsa_select_split_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                selectSplitLocalSmemBytes(),
                makeRef("qsa_select_split_local_core"),
                METAL_ONLY_BACKEND,
                .{ .in = loader, .store = &node_qsa_select_split_local_store },
                MAP_SLOTS_QSA,
            ),
        },
    };
}

fn makeSelectSplitMergeGraph(
    comptime id: []const u8,
    comptime loader: *const tree.KernelNode,
    comptime in_vt: c.ValueType,
    comptime operands: []const c.OperandDecl,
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
                    .supported_tiles = &TILES_QSA,
                    .type_pairs = &.{.{ .in = in_vt, .out = VT_I32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = operands,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = IDX_DIM,
                    .cpp_symbol = "QsaSelectSplitMergeCore",
                    .cpp_header = "qsa/qsa_select_split_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                selectSplitMergeSmemBytes(),
                makeRef("qsa_select_split_merge_core"),
                METAL_ONLY_BACKEND,
                .{ .in = loader, .store = &node_qsa_select_split_merge_store },
                MAP_SLOTS_QSA,
            ),
        },
    };
}

pub const graph_qsa_select_split_local_f32_g16_t512_k512_d8 =
    makeSelectSplitLocalGraph("qsa_select_split_local_f32_g16_t512_k512_d8", &node_qsa_select_split_local_f32_g16_t512_k512_d8_loader, VT_F32, &SELECT_SPLIT_LOCAL_OPERANDS);
pub const graph_qsa_select_split_local_f16_g16_t512_k512_d8 =
    makeSelectSplitLocalGraph("qsa_select_split_local_f16_g16_t512_k512_d8", &node_qsa_select_split_local_f16_g16_t512_k512_d8_loader, VT_F16, &SELECT_SPLIT_LOCAL_OPERANDS);
pub const graph_qsa_select_split_merge_f32_g16_t1024_k512_d8 =
    makeSelectSplitMergeGraph("qsa_select_split_merge_f32_g16_t1024_k512_d8", &node_qsa_select_split_merge_f32_g16_t1024_k512_d8_loader, VT_F32, &SELECT_SPLIT_MERGE_OPERANDS);
pub const graph_qsa_select_split_merge_f16_g16_t1024_k512_d8 =
    makeSelectSplitMergeGraph("qsa_select_split_merge_f16_g16_t1024_k512_d8", &node_qsa_select_split_merge_f16_g16_t1024_k512_d8_loader, VT_F16, &SELECT_SPLIT_MERGE_OPERANDS);

pub const graph_qsa_select_split_local_requests_f32 =
    makeSelectSplitLocalGraph("qsa_select_split_local_requests_f32", &node_qsa_select_split_local_requests_loader, VT_F32, &.{
        .{ .name = "w_max", .spec = .scalar_u32, .required = true },
        .{ .name = "nb_max", .spec = .scalar_u32, .required = true },
        .{ .name = "ratio", .spec = .scalar_u32, .required = true },
    });
pub const graph_qsa_select_split_merge_requests_f32 =
    makeSelectSplitMergeGraph("qsa_select_split_merge_requests_f32", &node_qsa_select_split_merge_requests_loader, VT_F32, &.{
        .{ .name = "w_max", .spec = .scalar_u32, .required = true },
        .{ .name = "nb_max", .spec = .scalar_u32, .required = true },
    });

// ── 5. QsaPrefillNaxI8PairedCore (L258, K21_MODE=11) ─────────────────────────

pub const node_qsa_paired_blk_kv_i8_loader: tree.KernelNode = tree.KernelNode.init(
    "qsa_paired_blk_kv_i8_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufRo("q_q", VT_I8),
            bufRo("q_s", VT_F32),
            bufRo("k_q", VT_I8),
            bufRo("k_s", VT_F32),
            bufRo("v_q", VT_I8),
            bufRo("blocks", VT_I32),
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "QsaPairedBlkKvI8Loader",
        .cpp_header = "qsa/qsa_prefill_nax_i8_paired_core.qkh.hpp",
    },
    makeRef("qsa_paired_blk_kv_i8_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_qsa_prefill_vm_scale_bf16_store: tree.KernelNode = tree.KernelNode.init(
    "qsa_prefill_vm_scale_bf16_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufRo("vm", VT_F32),
            bufWo("out", VT_BF16),
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "QsaPrefillVmScaleBf16Store",
        .cpp_header = "qsa/qsa_prefill_nax_i8_paired_core.qkh.hpp",
    },
    makeRef("qsa_prefill_vm_scale_bf16_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_qsa_prefill_nax_i8_paired_m11_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qsa_prefill_nax_i8_paired_m11_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_QSA,
                .type_pairs = &.{.{ .in = VT_I8, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "q_len", .spec = .scalar_u32, .required = true },
                    .{ .name = "offset", .spec = .scalar_i32, .required = true },
                    .{ .name = "k_len", .spec = .scalar_u32, .required = true },
                    .{ .name = "kb", .spec = .scalar_u32, .required = true },
                    .{ .name = "scale", .spec = .scalar_f32, .required = true },
                    .{ .name = "h_blk_stride", .spec = .scalar_u32, .required = true },
                    .{ .name = "bl_s1", .spec = .scalar_u32, .required = true },
                    .{ .name = "bl_s2", .spec = .scalar_u32, .required = true },
                    .{ .name = "vm_s1", .spec = .scalar_u32, .required = true },
                    .{ .name = "vm_s2", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = HEAD_DIM,
                .cpp_symbol = "QsaPrefillNaxI8PairedCore",
                .cpp_header = "qsa/qsa_prefill_nax_i8_paired_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            12592,
            makeRef("qsa_prefill_nax_i8_paired_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_qsa_paired_blk_kv_i8_loader, .store = &node_qsa_prefill_vm_scale_bf16_store },
            MAP_SLOTS_QSA,
        ).withFnConstParams(&.{ "kb", "bl_s1", "bl_s2", "vm_s1", "vm_s2" }),
    },
};

// ── 6. QsaDecodePartsCore (L262) & QsaDecodeMergeCore (L271 NS=65, L759 NS=64) ──

pub const node_qsa_decode_kv_bf16_loader: tree.KernelNode = tree.KernelNode.init(
    "qsa_decode_kv_bf16_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufRo("q", VT_BF16),
            bufRo("k", VT_BF16),
            bufRo("v", VT_BF16),
            bufRo("blocks", VT_I32),
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "QsaDecodeKvBf16Loader",
        .cpp_header = "qsa/qsa_decode_core.qkh.hpp",
    },
    makeRef("qsa_decode_kv_bf16_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_qsa_decode_kv_bf16_batched_loader: tree.KernelNode = tree.KernelNode.init(
    "qsa_decode_kv_bf16_batched_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufRo("q", VT_BF16),
            bufRo("k", VT_BF16),
            bufRo("v", VT_BF16),
            bufRo("blocks", VT_I32),
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "QsaDecodeKvBf16BatchedLoader",
        .cpp_header = "qsa/qsa_decode_core.qkh.hpp",
    },
    makeRef("qsa_decode_kv_bf16_batched_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_qsa_decode_kv_bf16_tree_loader: tree.KernelNode = tree.KernelNode.init(
    "qsa_decode_kv_bf16_tree_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufRo("q", VT_BF16),
            bufRo("k", VT_BF16),
            bufRo("v", VT_BF16),
            bufRo("nk", VT_BF16),
            bufRo("nv", VT_BF16),
            bufRo("blocks", VT_I32),
            bufRo("ancb", VT_U32),
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "QsaDecodeKvBf16TreeLoader",
        .cpp_header = "qsa/qsa_decode_core.qkh.hpp",
    },
    makeRef("qsa_decode_kv_bf16_tree_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

/// Many requests in one launch (`many_requests.zig`).
pub const node_qsa_decode_kv_bf16_requests_loader: tree.KernelNode = tree.KernelNode.init(
    "qsa_decode_kv_bf16_requests_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufRo("q", VT_BF16),
            bufRo("k", VT_BF16),
            bufRo("v", VT_BF16),
            bufRo("nk", VT_BF16),
            bufRo("nv", VT_BF16),
            bufRo("blocks", VT_I32),
            bufRo("ancb", VT_U32),
            bufRo("requests", VT_U32),
            bufRo("extra_blocks", VT_U32),
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "QsaDecodeKvBf16RequestsLoader",
        .cpp_header = "qsa/qsa_decode_core.qkh.hpp",
    },
    makeRef("qsa_decode_kv_bf16_requests_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_qsa_decode_partial_store: tree.KernelNode = tree.KernelNode.init(
    "qsa_decode_partial_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufWo("pacc", VT_F32),
            bufWo("pml", VT_F32),
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "QsaDecodePartialStore",
        .cpp_header = "qsa/qsa_decode_core.qkh.hpp",
    },
    makeRef("qsa_decode_partial_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_qsa_decode_parts_gqa8_ch32_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qsa_decode_parts_gqa8_ch32_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_QSA,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "ratio", .spec = .scalar_u32, .required = true },
                    .{ .name = "k_len", .spec = .scalar_u32, .required = true },
                    .{ .name = "kb", .spec = .scalar_u32, .required = true },
                    .{ .name = "scale", .spec = .scalar_f32, .required = true },
                    .{ .name = "ns", .spec = .scalar_u32, .required = true },
                    .{ .name = "bl_s2", .spec = .scalar_u32, .required = true },
                    .{ .name = "q_s1", .spec = .scalar_u32, .required = true },
                    .{ .name = "q_s3", .spec = .scalar_u32, .required = true },
                    .{ .name = "k_s1", .spec = .scalar_u32, .required = true },
                    .{ .name = "k_s2", .spec = .scalar_u32, .required = true },
                    .{ .name = "k_s3", .spec = .scalar_u32, .required = true },
                    .{ .name = "v_s1", .spec = .scalar_u32, .required = true },
                    .{ .name = "v_s2", .spec = .scalar_u32, .required = true },
                    .{ .name = "v_s3", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = HEAD_DIM,
                .cpp_symbol = "QsaDecodePartsCore",
                .cpp_header = "qsa/qsa_decode_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            0,
            makeRef("qsa_decode_parts_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_qsa_decode_kv_bf16_loader, .store = &node_qsa_decode_partial_store },
            MAP_SLOTS_QSA,
        ).withFnConstParams(&.{ "ratio", "kb", "bl_s2", "q_s1", "q_s3", "k_s2", "k_s3", "v_s2", "v_s3" }),
    },
};

pub const graph_qsa_decode_parts_batched_gqa8_ch32_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qsa_decode_parts_batched_gqa8_ch32_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_QSA,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "ratio", .spec = .scalar_u32, .required = true },
                    .{ .name = "k_len", .spec = .scalar_u32, .required = true },
                    .{ .name = "kb", .spec = .scalar_u32, .required = true },
                    .{ .name = "scale", .spec = .scalar_f32, .required = true },
                    .{ .name = "ns", .spec = .scalar_u32, .required = true },
                    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                    .{ .name = "hq", .spec = .scalar_u32, .required = true },
                    .{ .name = "bl_s1", .spec = .scalar_u32, .required = true },
                    .{ .name = "bl_s2", .spec = .scalar_u32, .required = true },
                    .{ .name = "q_s1", .spec = .scalar_u32, .required = true },
                    .{ .name = "q_s2", .spec = .scalar_u32, .required = true },
                    .{ .name = "q_s3", .spec = .scalar_u32, .required = true },
                    .{ .name = "k_s1", .spec = .scalar_u32, .required = true },
                    .{ .name = "k_s2", .spec = .scalar_u32, .required = true },
                    .{ .name = "k_s3", .spec = .scalar_u32, .required = true },
                    .{ .name = "v_s1", .spec = .scalar_u32, .required = true },
                    .{ .name = "v_s2", .spec = .scalar_u32, .required = true },
                    .{ .name = "v_s3", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = HEAD_DIM,
                .cpp_symbol = "QsaDecodePartsCore",
                .cpp_header = "qsa/qsa_decode_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            0,
            makeRef("qsa_decode_parts_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_qsa_decode_kv_bf16_batched_loader, .store = &node_qsa_decode_partial_store },
            MAP_SLOTS_QSA,
        ),
    },
};

pub const graph_qsa_decode_parts_tree_gqa8_ch32_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qsa_decode_parts_tree_gqa8_ch32_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_QSA,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "ratio", .spec = .scalar_u32, .required = true },
                    .{ .name = "p0", .spec = .scalar_u32, .required = true },
                    .{ .name = "nk_len", .spec = .scalar_u32, .required = true },
                    .{ .name = "nb_blk_limit", .spec = .scalar_u32, .required = true },
                    .{ .name = "tree_mode", .spec = .scalar_u32, .required = true },
                    .{ .name = "kb", .spec = .scalar_u32, .required = true },
                    .{ .name = "scale", .spec = .scalar_f32, .required = true },
                    .{ .name = "ns", .spec = .scalar_u32, .required = true },
                    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                    .{ .name = "hq", .spec = .scalar_u32, .required = true },
                    .{ .name = "bl_s1", .spec = .scalar_u32, .required = true },
                    .{ .name = "bl_s2", .spec = .scalar_u32, .required = true },
                    .{ .name = "q_s1", .spec = .scalar_u32, .required = true },
                    .{ .name = "q_s2", .spec = .scalar_u32, .required = true },
                    .{ .name = "q_s3", .spec = .scalar_u32, .required = true },
                    .{ .name = "k_s1", .spec = .scalar_u32, .required = true },
                    .{ .name = "k_s2", .spec = .scalar_u32, .required = true },
                    .{ .name = "k_s3", .spec = .scalar_u32, .required = true },
                    .{ .name = "v_s1", .spec = .scalar_u32, .required = true },
                    .{ .name = "v_s2", .spec = .scalar_u32, .required = true },
                    .{ .name = "v_s3", .spec = .scalar_u32, .required = true },
                    .{ .name = "nk_s1", .spec = .scalar_u32, .required = true },
                    .{ .name = "nk_s2", .spec = .scalar_u32, .required = true },
                    .{ .name = "nk_s3", .spec = .scalar_u32, .required = true },
                    .{ .name = "nv_s1", .spec = .scalar_u32, .required = true },
                    .{ .name = "nv_s2", .spec = .scalar_u32, .required = true },
                    .{ .name = "nv_s3", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = HEAD_DIM,
                .cpp_symbol = "QsaDecodePartsCore",
                .cpp_header = "qsa/qsa_decode_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            0,
            makeRef("qsa_decode_parts_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_qsa_decode_kv_bf16_tree_loader, .store = &node_qsa_decode_partial_store },
            MAP_SLOTS_QSA,
        ),
    },
};

pub const graph_qsa_decode_parts_requests_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qsa_decode_parts_requests_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_QSA,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "ratio", .spec = .scalar_u32, .required = true },
                    .{ .name = "n_requests", .spec = .scalar_u32, .required = true },
                    .{ .name = "kb", .spec = .scalar_u32, .required = true },
                    .{ .name = "scale", .spec = .scalar_f32, .required = true },
                    .{ .name = "ns", .spec = .scalar_u32, .required = true },
                    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                    .{ .name = "hq", .spec = .scalar_u32, .required = true },
                    .{ .name = "bl_s1", .spec = .scalar_u32, .required = true },
                    .{ .name = "bl_s2", .spec = .scalar_u32, .required = true },
                    .{ .name = "q_s1", .spec = .scalar_u32, .required = true },
                    .{ .name = "q_s2", .spec = .scalar_u32, .required = true },
                    .{ .name = "q_s3", .spec = .scalar_u32, .required = true },
                    .{ .name = "k_s0", .spec = .scalar_u32, .required = true },
                    .{ .name = "k_s1", .spec = .scalar_u32, .required = true },
                    .{ .name = "k_s2", .spec = .scalar_u32, .required = true },
                    .{ .name = "k_s3", .spec = .scalar_u32, .required = true },
                    .{ .name = "v_s0", .spec = .scalar_u32, .required = true },
                    .{ .name = "v_s1", .spec = .scalar_u32, .required = true },
                    .{ .name = "v_s2", .spec = .scalar_u32, .required = true },
                    .{ .name = "v_s3", .spec = .scalar_u32, .required = true },
                    .{ .name = "nk_s1", .spec = .scalar_u32, .required = true },
                    .{ .name = "nk_s2", .spec = .scalar_u32, .required = true },
                    .{ .name = "nk_s3", .spec = .scalar_u32, .required = true },
                    .{ .name = "nv_s1", .spec = .scalar_u32, .required = true },
                    .{ .name = "nv_s2", .spec = .scalar_u32, .required = true },
                    .{ .name = "nv_s3", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = HEAD_DIM,
                .cpp_symbol = "QsaDecodePartsCore",
                .cpp_header = "qsa/qsa_decode_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            0,
            makeRef("qsa_decode_parts_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_qsa_decode_kv_bf16_requests_loader, .store = &node_qsa_decode_partial_store },
            MAP_SLOTS_QSA,
        ),
    },
};

fn makeDecodeMergeLoader(comptime id: []const u8, comptime sym: []const u8) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_QSA,
            .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                bufRo("pacc", VT_F32),
                bufRo("pml", VT_F32),
            },
            .needs_context = COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = HEAD_DIM,
            .cpp_symbol = sym,
            .cpp_header = "qsa/qsa_decode_core.qkh.hpp",
        },
        makeRef(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

pub const node_qsa_decode_merge_ns65_loader = makeDecodeMergeLoader("qsa_decode_merge_ns65_loader", "QsaDecodeMergeNs65Loader");
pub const node_qsa_decode_merge_ns64_loader = makeDecodeMergeLoader("qsa_decode_merge_ns64_loader", "QsaDecodeMergeNs64Loader");

pub const node_qsa_decode_merge_bf16_store: tree.KernelNode = tree.KernelNode.init(
    "qsa_decode_merge_bf16_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{bufWo("out", VT_BF16)},
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "QsaDecodeMergeBf16Store",
        .cpp_header = "qsa/qsa_decode_core.qkh.hpp",
    },
    makeRef("qsa_decode_merge_bf16_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

fn makeDecodeMergeGraph(comptime id: []const u8, comptime loader: *const tree.KernelNode, comptime ns: u32) tree.Graph {
    const smem: u32 = ((ns + 1) * 4 + 15) & ~@as(u32, 15);
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILES_QSA,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        .{ .name = "hq", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = HEAD_DIM,
                    .cpp_symbol = "QsaDecodeMergeCore",
                    .cpp_header = "qsa/qsa_decode_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                smem,
                makeRef("qsa_decode_merge_core"),
                METAL_ONLY_BACKEND,
                .{ .in = loader, .store = &node_qsa_decode_merge_bf16_store },
                MAP_SLOTS_QSA,
            ),
        },
    };
}

pub const graph_qsa_decode_merge_ns65_bf16 =
    makeDecodeMergeGraph("qsa_decode_merge_ns65_bf16", &node_qsa_decode_merge_ns65_loader, DECODE_NS_65);
pub const graph_qsa_decode_merge_ns64_bf16 =
    makeDecodeMergeGraph("qsa_decode_merge_ns64_bf16", &node_qsa_decode_merge_ns64_loader, DECODE_NS_64);

// ── 9. Prefill Attention Gate-Mul + FWHT-256 + INT8 Quant (`L215`/`L729`) ────

pub const node_qsa_fwht256_hook: tree.KernelNode = tree.KernelNode.init(
    "qsa_fwht256_transform_hook",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{},
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "Fwht256TransformHook",
        .cpp_header = "nax_int8/fwht256_row_core.qkh.hpp",
    },
    makeRef("qsa_fwht256_transform_hook"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_qsa_attn_gate_mul_loader: tree.KernelNode = tree.KernelNode.init(
    "qsa_attn_gate_mul_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufRo("attn_out", VT_BF16),
            bufRo("q_proj", VT_BF16),
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "AttnGateMulLoader",
        .cpp_header = "qsa/qsa_attn_gate_mul_quant_core.qkh.hpp",
    },
    makeRef("qsa_attn_gate_mul_loader"),
    METAL_ONLY_BACKEND,
    null,
    &node_qsa_fwht256_hook,
);

pub const node_qsa_attn_quant_i8_store: tree.KernelNode = tree.KernelNode.init(
    "qsa_attn_quant_i8_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufWo("xq", VT_I8),
            bufWo("xs", VT_F32),
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "AttnQuantI8Store",
        .cpp_header = "qsa/qsa_attn_gate_mul_quant_core.qkh.hpp",
    },
    makeRef("qsa_attn_quant_i8_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_qsa_attn_gate_mul_quant_prefill_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qsa_attn_gate_mul_quant_prefill_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_QSA,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                    .{ .name = "q_stride", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = HEAD_DIM,
                .cpp_symbol = "QsaAttnGateMulQuantPrefillCore",
                .cpp_header = "qsa/qsa_attn_gate_mul_quant_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            0,
            makeRef("qsa_attn_gate_mul_quant_prefill_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_qsa_attn_gate_mul_loader, .store = &node_qsa_attn_quant_i8_store },
            MAP_SLOTS_QSA,
        ),
    },
};

// ── 10. Prefill Attention Q/K/V Prep + Q INT8 Quant (`L267`, `QSA_KERNEL==31`) ─

pub const node_qsa_attn_rms_norm_rope64_hook: tree.KernelNode = tree.KernelNode.init(
    "qsa_attn_rms_norm_rope64_hook",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufRo("q_norm", VT_BF16),
            bufRo("k_norm", VT_BF16),
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "AttnRmsNormRope64Hook",
        .cpp_header = "qsa/qsa_attn_prefill_qkv_prep_core.qkh.hpp",
    },
    makeRef("qsa_attn_rms_norm_rope64_hook"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_qsa_attn_qkv_strided_loader: tree.KernelNode = tree.KernelNode.init(
    "qsa_attn_qkv_strided_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufRo("q_proj", VT_BF16),
            bufRo("k_proj", VT_BF16),
            bufRo("v_proj", VT_BF16),
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "AttnQkvStridedLoader",
        .cpp_header = "qsa/qsa_attn_prefill_qkv_prep_core.qkh.hpp",
    },
    makeRef("qsa_attn_qkv_strided_loader"),
    METAL_ONLY_BACKEND,
    null,
    &node_qsa_attn_rms_norm_rope64_hook,
);

pub const node_qsa_attn_qkv_prep_store: tree.KernelNode = tree.KernelNode.init(
    "qsa_attn_qkv_prep_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufWo("q_q", VT_I8),
            bufWo("q_s", VT_F32),
            bufWo("ok", VT_BF16),
            bufWo("ov", VT_BF16),
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "AttnQkvPrepStore",
        .cpp_header = "qsa/qsa_attn_prefill_qkv_prep_core.qkh.hpp",
    },
    makeRef("qsa_attn_qkv_prep_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_qsa_attn_qkv_prep_kv_bf16_store: tree.KernelNode = tree.KernelNode.init(
    "qsa_attn_qkv_prep_kv_bf16_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufWo("oq", VT_BF16),
            bufWo("ok", VT_BF16),
            bufWo("ov", VT_BF16),
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "AttnQkvPrepBf16Store",
        .cpp_header = "qsa/qsa_attn_prefill_qkv_prep_core.qkh.hpp",
    },
    makeRef("qsa_attn_qkv_prep_kv_bf16_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

fn makeAttnPrefillQkvPrepGraph(
    comptime id: []const u8,
    comptime ref_tag: []const u8,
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
                    .supported_tiles = &TILES_QSA,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        .{ .name = "seq_len", .spec = .scalar_u32, .required = true },
                        .{ .name = "offset", .spec = .scalar_i32, .required = true },
                        .{ .name = "rope_dims", .spec = .scalar_u32, .required = true },
                        .{ .name = "rope_theta", .spec = .scalar_f32, .required = true },
                        .{ .name = "eps", .spec = .scalar_f32, .required = true },
                        .{ .name = "hq", .spec = .scalar_u32, .required = true },
                        .{ .name = "hk", .spec = .scalar_u32, .required = true },
                        .{ .name = "q_s1", .spec = .scalar_u32, .required = true },
                        .{ .name = "q_s2", .spec = .scalar_u32, .required = true },
                        .{ .name = "k_s1", .spec = .scalar_u32, .required = true },
                        .{ .name = "k_s2", .spec = .scalar_u32, .required = true },
                        .{ .name = "k_col_off", .spec = .scalar_u32, .required = true },
                        .{ .name = "v_s1", .spec = .scalar_u32, .required = true },
                        .{ .name = "v_s2", .spec = .scalar_u32, .required = true },
                        .{ .name = "v_col_off", .spec = .scalar_u32, .required = true },
                        .{ .name = "kv_cap", .spec = .scalar_u32, .required = true },
                        .{ .name = "kv_write_off", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = HEAD_DIM,
                    .cpp_symbol = "QsaAttnPrefillQkvPrepQuantCore",
                    .cpp_header = "qsa/qsa_attn_prefill_qkv_prep_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                512,
                makeRef(ref_tag),
                METAL_ONLY_BACKEND,
                .{ .in = &node_qsa_attn_qkv_strided_loader, .store = store },
                MAP_SLOTS_QSA,
            ),
        },
    };
}

pub const graph_qsa_attn_prefill_qkv_prep_quant_bf16 = makeAttnPrefillQkvPrepGraph(
    "qsa_attn_prefill_qkv_prep_quant_bf16",
    "qsa_attn_prefill_qkv_prep_quant_core",
    &node_qsa_attn_qkv_prep_store,
);

pub const graph_qsa_attn_prefill_qkv_prep_kv_bf16 = makeAttnPrefillQkvPrepGraph(
    "qsa_attn_prefill_qkv_prep_kv_bf16",
    "qsa_attn_prefill_qkv_prep_kv_bf16_core",
    &node_qsa_attn_qkv_prep_kv_bf16_store,
);

pub const node_qsa_attn_rms_norm_rope64_angles_hook: tree.KernelNode = tree.KernelNode.init(
    "qsa_attn_rms_norm_rope64_angles_hook",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufRo("q_norm", VT_BF16),
            bufRo("k_norm", VT_BF16),
            bufRo("angles", VT_F32),
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "AttnRmsNormRope64AnglesHook",
        .cpp_header = "qsa/qsa_attn_prefill_qkv_prep_core.qkh.hpp",
    },
    makeRef("qsa_attn_rms_norm_rope64_angles_hook"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_qsa_attn_qkv_strided_angles_loader: tree.KernelNode = tree.KernelNode.init(
    "qsa_attn_qkv_strided_angles_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufRo("q_proj", VT_BF16),
            bufRo("k_proj", VT_BF16),
            bufRo("v_proj", VT_BF16),
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "AttnQkvStridedLoader",
        .cpp_header = "qsa/qsa_attn_prefill_qkv_prep_core.qkh.hpp",
    },
    makeRef("qsa_attn_qkv_strided_angles_loader"),
    METAL_ONLY_BACKEND,
    null,
    &node_qsa_attn_rms_norm_rope64_angles_hook,
);

fn makeAttnPrefillQkvPrepAnglesGraph(
    comptime id: []const u8,
    comptime ref_tag: []const u8,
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
                    .supported_tiles = &TILES_QSA,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        .{ .name = "seq_len", .spec = .scalar_u32, .required = true },
                        .{ .name = "eps", .spec = .scalar_f32, .required = true },
                        .{ .name = "hq", .spec = .scalar_u32, .required = true },
                        .{ .name = "hk", .spec = .scalar_u32, .required = true },
                        .{ .name = "q_s1", .spec = .scalar_u32, .required = true },
                        .{ .name = "q_s2", .spec = .scalar_u32, .required = true },
                        .{ .name = "k_s1", .spec = .scalar_u32, .required = true },
                        .{ .name = "k_s2", .spec = .scalar_u32, .required = true },
                        .{ .name = "k_col_off", .spec = .scalar_u32, .required = true },
                        .{ .name = "v_s1", .spec = .scalar_u32, .required = true },
                        .{ .name = "v_s2", .spec = .scalar_u32, .required = true },
                        .{ .name = "v_col_off", .spec = .scalar_u32, .required = true },
                        .{ .name = "kv_cap", .spec = .scalar_u32, .required = true },
                        .{ .name = "kv_write_off", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = HEAD_DIM,
                    .cpp_symbol = "QsaAttnPrefillQkvPrepQuantCore",
                    .cpp_header = "qsa/qsa_attn_prefill_qkv_prep_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                512,
                makeRef(ref_tag),
                METAL_ONLY_BACKEND,
                .{ .in = &node_qsa_attn_qkv_strided_angles_loader, .store = store },
                MAP_SLOTS_QSA,
            ),
        },
    };
}

pub const graph_qsa_attn_prefill_qkv_prep_quant_angles_bf16 = makeAttnPrefillQkvPrepAnglesGraph(
    "qsa_attn_prefill_qkv_prep_quant_angles_bf16",
    "qsa_attn_prefill_qkv_prep_quant_angles_core",
    &node_qsa_attn_qkv_prep_store,
);

pub const graph_qsa_attn_prefill_qkv_prep_kv_angles_bf16 = makeAttnPrefillQkvPrepAnglesGraph(
    "qsa_attn_prefill_qkv_prep_kv_angles_bf16",
    "qsa_attn_prefill_qkv_prep_kv_angles_core",
    &node_qsa_attn_qkv_prep_kv_bf16_store,
);

// ── 11. QsaQkNormRope256Core (L123 S=1, L243 S=8, L242 S=32) ────────────────

pub const node_qsa_qk_norm_rope_256_loader: tree.KernelNode = tree.KernelNode.init(
    "qsa_qk_norm_rope_256_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufRo("q", VT_BF16),
            bufRo("k", VT_BF16),
            bufRo("qw", VT_BF16),
            bufRo("kw", VT_BF16),
            bufRo("angles", VT_F32),
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = QK256_HEAD_DIM,
        .cpp_symbol = "QsaQkNormRope256Loader",
        .cpp_header = "qsa/qsa_qk_norm_rope_256_core.qkh.hpp",
    },
    makeRef("qsa_qk_norm_rope_256_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_qsa_qk_norm_rope_256_store: tree.KernelNode = tree.KernelNode.init(
    "qsa_qk_norm_rope_256_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufWo("oq", VT_BF16),
            bufWo("ok", VT_BF16),
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = QK256_HEAD_DIM,
        .cpp_symbol = "QsaQkNormRope256Store",
        .cpp_header = "qsa/qsa_qk_norm_rope_256_core.qkh.hpp",
    },
    makeRef("qsa_qk_norm_rope_256_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_qsa_qk_norm_rope_256_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qsa_qk_norm_rope_256_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_QSA,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "seq_len", .spec = .scalar_u32, .required = true },
                    .{ .name = "eps_bits", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = QK256_HEAD_DIM,
                .cpp_symbol = "QsaQkNormRope256Core",
                .cpp_header = "qsa/qsa_qk_norm_rope_256_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            QK256_SMEM_BYTES,
            makeRef("qsa_qk_norm_rope_256_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_qsa_qk_norm_rope_256_loader, .store = &node_qsa_qk_norm_rope_256_store },
            MAP_SLOTS_QSA,
        ),
    },
};

// ── 13. Verify/Decode QSA Block Score (`L113`+ base, `L89`+ extra) ───────────

pub const node_qsa_score_decode_loader: tree.KernelNode = tree.KernelNode.init(
    "qsa_score_decode_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufRo("q", VT_BF16),
            bufRo("pool", VT_BF16),
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = IDX_DIM,
        .cpp_symbol = "QsaScoreDecodeLoader",
        .cpp_header = "qsa/qsa_score_decode_core.qkh.hpp",
    },
    makeRef("qsa_score_decode_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_qsa_score_decode_extra_loader: tree.KernelNode = tree.KernelNode.init(
    "qsa_score_decode_extra_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufRo("q", VT_BF16),
            bufRo("pool", VT_BF16),
            bufRo("tail", VT_BF16),
            bufRo("kraw", VT_BF16),
            bufRo("knorm", VT_BF16),
            bufRo("gids", VT_I32),
            bufRo("vflags", VT_I32),
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = IDX_DIM,
        .cpp_symbol = "QsaScoreDecodeExtraLoader",
        .cpp_header = "qsa/qsa_score_decode_core.qkh.hpp",
    },
    makeRef("qsa_score_decode_extra_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_qsa_score_decode_store: tree.KernelNode = tree.KernelNode.init(
    "qsa_score_decode_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufWo("out", VT_F32),
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = IDX_DIM,
        .cpp_symbol = "QsaScoreDecodeStore",
        .cpp_header = "qsa/qsa_score_decode_core.qkh.hpp",
    },
    makeRef("qsa_score_decode_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_qsa_score_decode_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qsa_score_decode_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_QSA,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "n_q", .spec = .scalar_u32, .required = true },
                    .{ .name = "nb_hist", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = IDX_DIM,
                .cpp_symbol = "QsaScoreDecodeCore",
                .cpp_header = "qsa/qsa_score_decode_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            0,
            makeRef("qsa_score_decode_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_qsa_score_decode_loader, .store = &node_qsa_score_decode_store },
            MAP_SLOTS_QSA,
        ),
    },
};

pub const graph_qsa_score_decode_extra_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qsa_score_decode_extra_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_QSA,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "n_q", .spec = .scalar_u32, .required = true },
                    .{ .name = "nb_hist", .spec = .scalar_u32, .required = true },
                    .{ .name = "n_extra", .spec = .scalar_u32, .required = true },
                    .{ .name = "ratio", .spec = .scalar_u32, .required = true },
                    .{ .name = "n_htail", .spec = .scalar_u32, .required = true },
                    .{ .name = "rope_dims", .spec = .scalar_u32, .required = true },
                    .{ .name = "abs_blk0", .spec = .scalar_i32, .required = true },
                    .{ .name = "rope_theta_bits", .spec = .scalar_u32, .required = true },
                    .{ .name = "eps_bits", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = IDX_DIM,
                .cpp_symbol = "QsaScoreDecodeCore",
                .cpp_header = "qsa/qsa_score_decode_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            0,
            makeRef("qsa_score_decode_extra_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_qsa_score_decode_extra_loader, .store = &node_qsa_score_decode_store },
            MAP_SLOTS_QSA,
        ),
    },
};

/// Many requests in one launch (`many_requests.zig`).
pub const node_qsa_score_decode_requests_loader: tree.KernelNode = tree.KernelNode.init(
    "qsa_score_decode_requests_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufRo("q", VT_BF16),
            bufRo("pool", VT_BF16),
            bufRo("tail", VT_BF16),
            bufRo("kraw", VT_BF16),
            bufRo("knorm", VT_BF16),
            bufRo("gids", VT_I32),
            bufRo("vflags", VT_I32),
            bufRo("requests", VT_U32),
            bufRo("extra_blocks", VT_U32),
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = IDX_DIM,
        .cpp_symbol = "QsaScoreDecodeRequestsLoader",
        .cpp_header = "qsa/qsa_score_decode_core.qkh.hpp",
    },
    makeRef("qsa_score_decode_requests_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_qsa_score_decode_requests_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qsa_score_decode_requests_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_QSA,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "m_tot", .spec = .scalar_u32, .required = true },
                    .{ .name = "w_max", .spec = .scalar_u32, .required = true },
                    .{ .name = "nb_max", .spec = .scalar_u32, .required = true },
                    .{ .name = "pool_cap", .spec = .scalar_u32, .required = true },
                    .{ .name = "tail_cap", .spec = .scalar_u32, .required = true },
                    .{ .name = "max_extra", .spec = .scalar_u32, .required = true },
                    .{ .name = "rope_dims", .spec = .scalar_u32, .required = true },
                    .{ .name = "rope_theta_bits", .spec = .scalar_u32, .required = true },
                    .{ .name = "eps_bits", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = IDX_DIM,
                .cpp_symbol = "QsaScoreDecodeCore",
                .cpp_header = "qsa/qsa_score_decode_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            0,
            makeRef("qsa_score_decode_requests_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_qsa_score_decode_requests_loader, .store = &node_qsa_score_decode_store },
            MAP_SLOTS_QSA,
        ),
    },
};

// ── 14. Verify Small-S Split-KV Merge (`L49`, `QSA_KERNEL == 10`) ────────────

pub const SMALL_S_MERGE_SMEM_BYTES: u32 = 528;

pub const node_qsa_small_s_merge_loader: tree.KernelNode = tree.KernelNode.init(
    "qsa_small_s_merge_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufRo("pacc", VT_F32),
            bufRo("pml", VT_F32),
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "QsaSmallSMergeLoader",
        .cpp_header = "qsa/qsa_small_s_merge_core.qkh.hpp",
    },
    makeRef("qsa_small_s_merge_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_qsa_small_s_merge_store: tree.KernelNode = tree.KernelNode.init(
    "qsa_small_s_merge_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufWo("out", VT_BF16),
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "QsaSmallSMergeStore",
        .cpp_header = "qsa/qsa_small_s_merge_core.qkh.hpp",
    },
    makeRef("qsa_small_s_merge_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_qsa_small_s_merge_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qsa_small_s_merge_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_QSA,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "q_len", .spec = .scalar_u32, .required = true },
                    .{ .name = "n_splits", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = HEAD_DIM,
                .cpp_symbol = "QsaSmallSMergeCore",
                .cpp_header = "qsa/qsa_small_s_merge_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            SMALL_S_MERGE_SMEM_BYTES,
            makeRef("qsa_small_s_merge_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_qsa_small_s_merge_loader, .store = &node_qsa_small_s_merge_store },
            MAP_SLOTS_QSA,
        ),
    },
};

// ── 15. Verify Multi-Q Solo Tree/Chain SDPA Partials (`L83`+, `QSA_KERNEL == 37`) ──

pub const TREE_SOLO_NS: u32 = 40;
pub const TREE_SOLO_SUPPORTED_MAX_WS = [_]u32{ 2, 3, 4, 5, 6, 8 };

pub fn treeSoloSmemBytes(comptime max_w: u32) u32 {
    const union_bytes: u32 = if (max_w * 2048 > 8192) max_w * 2048 else 8192;
    const raw: u32 = union_bytes + 2560 + max_w * 108 + 56;
    return ((raw + 15) / 16) * 16;
}

fn makeTreeSoloLoader(comptime id: []const u8, comptime sym: []const u8) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_QSA,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                bufRo("qb", VT_BF16),
                bufRo("nkb", VT_BF16),
                bufRo("nvb", VT_BF16),
                bufRo("blkb", VT_I32),
                bufRo("ancb", VT_U32),
                bufRo("hk0", VT_BF16),
                bufRo("hv0", VT_BF16),
            },
            .needs_context = COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = HEAD_DIM,
            .cpp_symbol = sym,
            .cpp_header = "qsa/qsa_tree_dec_solo_multiq_core.qkh.hpp",
        },
        makeRef(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

pub const node_qsa_tree_solo_w2_loader = makeTreeSoloLoader("qsa_tree_solo_w2_loader", "QsaTreeDecSoloW2Loader");
pub const node_qsa_tree_solo_w3_loader = makeTreeSoloLoader("qsa_tree_solo_w3_loader", "QsaTreeDecSoloW3Loader");
pub const node_qsa_tree_solo_w4_loader = makeTreeSoloLoader("qsa_tree_solo_w4_loader", "QsaTreeDecSoloW4Loader");
pub const node_qsa_tree_solo_w5_loader = makeTreeSoloLoader("qsa_tree_solo_w5_loader", "QsaTreeDecSoloW5Loader");
pub const node_qsa_tree_solo_w6_loader = makeTreeSoloLoader("qsa_tree_solo_w6_loader", "QsaTreeDecSoloW6Loader");
pub const node_qsa_tree_solo_w8_loader = makeTreeSoloLoader("qsa_tree_solo_w8_loader", "QsaTreeDecSoloW8Loader");

pub const node_qsa_tree_solo_store: tree.KernelNode = tree.KernelNode.init(
    "qsa_tree_solo_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_QSA,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            bufWo("pacc", VT_F32),
            bufWo("pml", VT_F32),
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = HEAD_DIM,
        .cpp_symbol = "QsaTreeDecSoloMultiqStore",
        .cpp_header = "qsa/qsa_tree_dec_solo_multiq_core.qkh.hpp",
    },
    makeRef("qsa_tree_solo_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

fn makeTreeSoloGraph(comptime id: []const u8, comptime loader: *const tree.KernelNode, comptime max_w: u32) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILES_QSA,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        .{ .name = "ratio", .spec = .scalar_u32, .required = true },
                        .{ .name = "scale_bits", .spec = .scalar_u32, .required = true },
                        .{ .name = "m_chunk", .spec = .scalar_u32, .required = true },
                        .{ .name = "bl_s2", .spec = .scalar_u32, .required = true },
                        .{ .name = "chunk_row0", .spec = .scalar_u32, .required = true },
                        .{ .name = "row_off", .spec = .scalar_u32, .required = true },
                        .{ .name = "q_len", .spec = .scalar_u32, .required = true },
                        .{ .name = "p0", .spec = .scalar_u32, .required = true },
                        .{ .name = "nb_blk_limit", .spec = .scalar_u32, .required = true },
                        .{ .name = "nk_len", .spec = .scalar_u32, .required = true },
                        .{ .name = "tree_mode", .spec = .scalar_u32, .required = true },
                        .{ .name = "kb", .spec = .scalar_u32, .required = true },
                        .{ .name = "q_st1", .spec = .scalar_u32, .required = true },
                        .{ .name = "q_st2", .spec = .scalar_u32, .required = true },
                        .{ .name = "nk_st1", .spec = .scalar_u32, .required = true },
                        .{ .name = "nk_st2", .spec = .scalar_u32, .required = true },
                        .{ .name = "nv_st1", .spec = .scalar_u32, .required = true },
                        .{ .name = "nv_st2", .spec = .scalar_u32, .required = true },
                        .{ .name = "hk_st1", .spec = .scalar_u32, .required = true },
                        .{ .name = "hk_st2", .spec = .scalar_u32, .required = true },
                        .{ .name = "hv_st1", .spec = .scalar_u32, .required = true },
                        .{ .name = "hv_st2", .spec = .scalar_u32, .required = true },
                        .{ .name = "n_splits", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = HEAD_DIM,
                    .cpp_symbol = "QsaTreeDecSoloMultiqCore",
                    .cpp_header = "qsa/qsa_tree_dec_solo_multiq_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                treeSoloSmemBytes(max_w),
                makeRef("qsa_tree_dec_solo_multiq_core"),
                METAL_ONLY_BACKEND,
                .{ .in = loader, .store = &node_qsa_tree_solo_store },
                MAP_SLOTS_QSA,
            ),
        },
    };
}

pub const graph_qsa_tree_dec_solo_multiq_w2_bf16 = makeTreeSoloGraph("qsa_tree_dec_solo_multiq_w2_bf16", &node_qsa_tree_solo_w2_loader, 2);
pub const graph_qsa_tree_dec_solo_multiq_w3_bf16 = makeTreeSoloGraph("qsa_tree_dec_solo_multiq_w3_bf16", &node_qsa_tree_solo_w3_loader, 3);
pub const graph_qsa_tree_dec_solo_multiq_w4_bf16 = makeTreeSoloGraph("qsa_tree_dec_solo_multiq_w4_bf16", &node_qsa_tree_solo_w4_loader, 4);
pub const graph_qsa_tree_dec_solo_multiq_w5_bf16 = makeTreeSoloGraph("qsa_tree_dec_solo_multiq_w5_bf16", &node_qsa_tree_solo_w5_loader, 5);
pub const graph_qsa_tree_dec_solo_multiq_w6_bf16 = makeTreeSoloGraph("qsa_tree_dec_solo_multiq_w6_bf16", &node_qsa_tree_solo_w6_loader, 6);
pub const graph_qsa_tree_dec_solo_multiq_w8_bf16 = makeTreeSoloGraph("qsa_tree_dec_solo_multiq_w8_bf16", &node_qsa_tree_solo_w8_loader, 8);

const SERVED_GRAPHS = [_]GraphEntry{
    .{ .graph = graph_qsa_prep_idx_q_bf16 },
    .{ .graph = graph_qsa_prep_idx_q_angles_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_qsa_kvstats_part_bf16 },
    .{ .graph = graph_qsa_kvstats_merge_f32 },
    .{ .graph = graph_qsa_kvprep_256_blk_bf16 },
    .{ .graph = graph_qsa_kvprep_256_flat_bf16 },
    .{ .graph = graph_qsa_score_i8_nax_nsg4_f16 },
    .{ .graph = graph_qsa_select_packed_f16_t512_k512_d8 },
    .{ .graph = graph_qsa_select_packed_f32_t512_k512_d11 },
    .{ .graph = graph_qsa_select_packed_f16_t128_k512_d8 },
    .{ .graph = graph_qsa_select_packed_f16_t512_k512_d11 },
    .{ .graph = graph_qsa_select_split_local_f32_g16_t512_k512_d8 },
    .{ .graph = graph_qsa_select_split_local_f16_g16_t512_k512_d8 },
    .{ .graph = graph_qsa_select_split_merge_f32_g16_t1024_k512_d8 },
    .{ .graph = graph_qsa_select_split_merge_f16_g16_t1024_k512_d8 },
    .{ .graph = graph_qsa_prefill_nax_i8_paired_m11_bf16 },
    .{ .graph = graph_qsa_decode_parts_gqa8_ch32_bf16 },
    .{ .graph = graph_qsa_decode_parts_batched_gqa8_ch32_bf16 },
    .{ .graph = graph_qsa_decode_parts_tree_gqa8_ch32_bf16 },
    .{ .graph = graph_qsa_decode_merge_ns65_bf16 },
    .{ .graph = graph_qsa_decode_merge_ns64_bf16 },
    .{ .graph = graph_qsa_attn_gate_mul_quant_prefill_bf16 },
    .{ .graph = graph_qsa_attn_prefill_qkv_prep_quant_bf16 },
    .{ .graph = graph_qsa_attn_prefill_qkv_prep_kv_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_qsa_attn_prefill_qkv_prep_quant_angles_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_qsa_attn_prefill_qkv_prep_kv_angles_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_qsa_qk_norm_rope_256_bf16 },
    .{ .graph = graph_qsa_score_decode_bf16, .served_base_name = "tnx_qsa_score_decode" },
    .{ .graph = graph_qsa_score_decode_extra_bf16, .served_base_name = "tnx_qsa_score_decode_extra" },
    .{ .graph = graph_qsa_score_decode_requests_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_qsa_select_packed_requests_f32, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_qsa_select_split_local_requests_f32, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_qsa_select_split_merge_requests_f32, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_qsa_decode_parts_requests_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_qsa_small_s_merge_bf16, .served_base_name = "tnx_qsa_small_s_merge" },
    .{ .graph = graph_qsa_tree_dec_solo_multiq_w2_bf16, .served_base_name = "tnx_qsa_tree_dec_solo_multiq" },
    .{ .graph = graph_qsa_tree_dec_solo_multiq_w3_bf16, .served_base_name = "tnx_qsa_tree_dec_solo_multiq" },
    .{ .graph = graph_qsa_tree_dec_solo_multiq_w4_bf16, .served_base_name = "tnx_qsa_tree_dec_solo_multiq" },
    .{ .graph = graph_qsa_tree_dec_solo_multiq_w5_bf16, .served_base_name = "tnx_qsa_tree_dec_solo_multiq" },
    .{ .graph = graph_qsa_tree_dec_solo_multiq_w6_bf16, .served_base_name = "tnx_qsa_tree_dec_solo_multiq" },
    .{ .graph = graph_qsa_tree_dec_solo_multiq_w8_bf16, .served_base_name = "tnx_qsa_tree_dec_solo_multiq" },
};

const OQ4E_ATTN_GRAPHS = [_]GraphEntry{
    .{ .graph = oq4e_attn_graphs.graph_qsa_oq4e_prep_qk_bf16 },
};

const LEGACY_QSA_GRAPHS = blk: {
    var out: [legacy_qsa_graphs.GRAPHS.len]GraphEntry = undefined;
    for (legacy_qsa_graphs.GRAPHS, 0..) |e, i| {
        out[i] = .{
            .graph = e.graph,
            .served_base_name = e.served_base_name,
        };
    }
    break :blk out;
};

const UNIFIED_QSA_GRAPHS = blk: {
    var out: [unified_graphs.GRAPHS.len]GraphEntry = undefined;
    for (unified_graphs.GRAPHS, 0..) |e, i| {
        out[i] = .{
            .graph = e.graph,
            .unserved_math_mode = e.unserved_math_mode,
        };
    }
    break :blk out;
};

pub const GRAPHS = SERVED_GRAPHS ++ OQ4E_ATTN_GRAPHS ++ LEGACY_QSA_GRAPHS ++ UNIFIED_QSA_GRAPHS ++ blk: {
    var out: [bf16_qsa_graphs.GRAPHS.len]GraphEntry = undefined;
    for (bf16_qsa_graphs.GRAPHS, 0..) |e, i| {
        out[i] = .{
            .graph = e.graph,
            .unserved_math_mode = e.math_mode,
        };
    }
    break :blk out;
};

// ── Single-source ABI-derived host Params types ─────────────────────────────

pub const PrepIdxQParams = params.HostParamsType(graph_qsa_prep_idx_q_bf16.single);
pub const PrepIdxQAnglesParams = params.HostParamsType(graph_qsa_prep_idx_q_angles_bf16.single);
pub const KvStatsPartParams = params.HostParamsType(graph_qsa_kvstats_part_bf16.single);
pub const KvStatsMergeParams = params.HostParamsType(graph_qsa_kvstats_merge_f32.single);
pub const KvPrep256Params = params.HostParamsType(graph_qsa_kvprep_256_blk_bf16.single);
pub const ScoreI8Params = params.HostParamsType(graph_qsa_score_i8_nax_nsg4_f16.single);
pub const SelectPackedParams = params.HostParamsType(graph_qsa_select_packed_f16_t512_k512_d8.single);
pub const SelectSplitLocalParams = params.HostParamsType(graph_qsa_select_split_local_f32_g16_t512_k512_d8.single);
pub const SelectSplitMergeParams = params.HostParamsType(graph_qsa_select_split_merge_f32_g16_t1024_k512_d8.single);
pub const PrefillNaxI8PairedParams = params.HostParamsType(graph_qsa_prefill_nax_i8_paired_m11_bf16.single);
pub const DecodePartsParams = params.HostParamsType(graph_qsa_decode_parts_gqa8_ch32_bf16.single);
pub const DecodePartsBatchedParams = params.HostParamsType(graph_qsa_decode_parts_batched_gqa8_ch32_bf16.single);
pub const DecodePartsTreeParams = params.HostParamsType(graph_qsa_decode_parts_tree_gqa8_ch32_bf16.single);
pub const DecodeMergeParams = params.HostParamsType(graph_qsa_decode_merge_ns65_bf16.single);
pub const AttnGateMulQuantPrefillParams = params.HostParamsType(graph_qsa_attn_gate_mul_quant_prefill_bf16.single);
pub const AttnPrefillQkvPrepQuantParams = params.HostParamsType(graph_qsa_attn_prefill_qkv_prep_quant_bf16.single);
pub const AttnPrefillQkvPrepKvBf16Params = params.HostParamsType(graph_qsa_attn_prefill_qkv_prep_kv_bf16.single);
pub const AttnPrefillQkvPrepQuantAnglesParams = params.HostParamsType(graph_qsa_attn_prefill_qkv_prep_quant_angles_bf16.single);
pub const AttnPrefillQkvPrepKvBf16AnglesParams = params.HostParamsType(graph_qsa_attn_prefill_qkv_prep_kv_angles_bf16.single);
pub const QkNormRope256Params = params.HostParamsType(graph_qsa_qk_norm_rope_256_bf16.single);
pub const ScoreDecodeParams = params.HostParamsType(graph_qsa_score_decode_bf16.single);
pub const ScoreDecodeExtraParams = params.HostParamsType(graph_qsa_score_decode_extra_bf16.single);
pub const ScoreDecodeRequestsParams = params.HostParamsType(graph_qsa_score_decode_requests_bf16.single);
pub const SelectPackedRequestsParams = params.HostParamsType(graph_qsa_select_packed_requests_f32.single);
pub const SelectSplitLocalRequestsParams = params.HostParamsType(graph_qsa_select_split_local_requests_f32.single);
pub const SelectSplitMergeRequestsParams = params.HostParamsType(graph_qsa_select_split_merge_requests_f32.single);
pub const DecodePartsRequestsParams = params.HostParamsType(graph_qsa_decode_parts_requests_bf16.single);
pub const SmallSMergeParams = params.HostParamsType(graph_qsa_small_s_merge_bf16.single);
pub const TreeDecSoloMultiqParams = params.HostParamsType(graph_qsa_tree_dec_solo_multiq_w2_bf16.single);

comptime {
    const checks = [_]struct { g: tree.Graph, sz: usize }{
        .{ .g = graph_qsa_prep_idx_q_bf16, .sz = @sizeOf(PrepIdxQParams) },
        .{ .g = graph_qsa_prep_idx_q_angles_bf16, .sz = @sizeOf(PrepIdxQAnglesParams) },
        .{ .g = graph_qsa_kvstats_part_bf16, .sz = @sizeOf(KvStatsPartParams) },
        .{ .g = graph_qsa_kvstats_merge_f32, .sz = @sizeOf(KvStatsMergeParams) },
        .{ .g = graph_qsa_kvprep_256_blk_bf16, .sz = @sizeOf(KvPrep256Params) },
        .{ .g = graph_qsa_kvprep_256_flat_bf16, .sz = @sizeOf(KvPrep256Params) },
        .{ .g = graph_qsa_score_i8_nax_nsg4_f16, .sz = @sizeOf(ScoreI8Params) },
        .{ .g = graph_qsa_select_packed_f16_t512_k512_d8, .sz = @sizeOf(SelectPackedParams) },
        .{ .g = graph_qsa_select_packed_f32_t512_k512_d11, .sz = @sizeOf(SelectPackedParams) },
        .{ .g = graph_qsa_select_packed_f16_t128_k512_d8, .sz = @sizeOf(SelectPackedParams) },
        .{ .g = graph_qsa_select_packed_f16_t512_k512_d11, .sz = @sizeOf(SelectPackedParams) },
        .{ .g = graph_qsa_select_split_local_f32_g16_t512_k512_d8, .sz = @sizeOf(SelectSplitLocalParams) },
        .{ .g = graph_qsa_select_split_local_f16_g16_t512_k512_d8, .sz = @sizeOf(SelectSplitLocalParams) },
        .{ .g = graph_qsa_select_split_merge_f32_g16_t1024_k512_d8, .sz = @sizeOf(SelectSplitMergeParams) },
        .{ .g = graph_qsa_select_split_merge_f16_g16_t1024_k512_d8, .sz = @sizeOf(SelectSplitMergeParams) },
        .{ .g = graph_qsa_prefill_nax_i8_paired_m11_bf16, .sz = @sizeOf(PrefillNaxI8PairedParams) },
        .{ .g = graph_qsa_decode_parts_gqa8_ch32_bf16, .sz = @sizeOf(DecodePartsParams) },
        .{ .g = graph_qsa_decode_parts_batched_gqa8_ch32_bf16, .sz = @sizeOf(DecodePartsBatchedParams) },
        .{ .g = graph_qsa_decode_parts_tree_gqa8_ch32_bf16, .sz = @sizeOf(DecodePartsTreeParams) },
        .{ .g = graph_qsa_decode_merge_ns65_bf16, .sz = @sizeOf(DecodeMergeParams) },
        .{ .g = graph_qsa_decode_merge_ns64_bf16, .sz = @sizeOf(DecodeMergeParams) },
        .{ .g = graph_qsa_attn_gate_mul_quant_prefill_bf16, .sz = @sizeOf(AttnGateMulQuantPrefillParams) },
        .{ .g = graph_qsa_attn_prefill_qkv_prep_quant_bf16, .sz = @sizeOf(AttnPrefillQkvPrepQuantParams) },
        .{ .g = graph_qsa_attn_prefill_qkv_prep_kv_bf16, .sz = @sizeOf(AttnPrefillQkvPrepKvBf16Params) },
        .{ .g = graph_qsa_attn_prefill_qkv_prep_quant_angles_bf16, .sz = @sizeOf(AttnPrefillQkvPrepQuantAnglesParams) },
        .{ .g = graph_qsa_attn_prefill_qkv_prep_kv_angles_bf16, .sz = @sizeOf(AttnPrefillQkvPrepKvBf16AnglesParams) },
        .{ .g = graph_qsa_qk_norm_rope_256_bf16, .sz = @sizeOf(QkNormRope256Params) },
        .{ .g = graph_qsa_score_decode_bf16, .sz = @sizeOf(ScoreDecodeParams) },
        .{ .g = graph_qsa_score_decode_extra_bf16, .sz = @sizeOf(ScoreDecodeExtraParams) },
        .{ .g = graph_qsa_score_decode_requests_bf16, .sz = @sizeOf(ScoreDecodeRequestsParams) },
        .{ .g = graph_qsa_select_packed_requests_f32, .sz = @sizeOf(SelectPackedRequestsParams) },
        .{ .g = graph_qsa_select_split_local_requests_f32, .sz = @sizeOf(SelectSplitLocalRequestsParams) },
        .{ .g = graph_qsa_select_split_merge_requests_f32, .sz = @sizeOf(SelectSplitMergeRequestsParams) },
        .{ .g = graph_qsa_decode_parts_requests_bf16, .sz = @sizeOf(DecodePartsRequestsParams) },
        .{ .g = graph_qsa_small_s_merge_bf16, .sz = @sizeOf(SmallSMergeParams) },
        .{ .g = graph_qsa_tree_dec_solo_multiq_w2_bf16, .sz = @sizeOf(TreeDecSoloMultiqParams) },
        .{ .g = graph_qsa_tree_dec_solo_multiq_w3_bf16, .sz = @sizeOf(TreeDecSoloMultiqParams) },
        .{ .g = graph_qsa_tree_dec_solo_multiq_w4_bf16, .sz = @sizeOf(TreeDecSoloMultiqParams) },
        .{ .g = graph_qsa_tree_dec_solo_multiq_w5_bf16, .sz = @sizeOf(TreeDecSoloMultiqParams) },
        .{ .g = graph_qsa_tree_dec_solo_multiq_w6_bf16, .sz = @sizeOf(TreeDecSoloMultiqParams) },
        .{ .g = graph_qsa_tree_dec_solo_multiq_w8_bf16, .sz = @sizeOf(TreeDecSoloMultiqParams) },
        .{ .g = oq4e_attn_graphs.graph_qsa_oq4e_prep_qk_bf16, .sz = @sizeOf(oq4e_attn_graphs.AttnOq4ePrepQkParams) },
    };
    for (checks) |ck| {
        @setEvalBranchQuota(200_000);
        const abi = params.deriveRootAbiLayout(ck.g.single, .metal);
        if (abi.params_size != ck.sz) {
            @compileError("QSA Params ABI size mismatch for " ++ ck.g.single.id());
        }
    }
}
