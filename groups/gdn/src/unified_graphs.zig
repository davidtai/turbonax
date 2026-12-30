// SPDX-License-Identifier: Apache-2.0
//! Unified GatedDeltaNet (GDN) KGDAG Graphs (`Epic quicksilver-ai/qwen4#208` Slice 3a).
//!
//! Single-owner graph definitions for:
//!   1. `GdnNormGateUnifiedCore` (4 graphs; replaces 4 legacy norm-gate cores after cutover):
//!      - `gdn_norm_gate_unified_bf16` (`GdnOutBf16Store`, oQ4e BF16 with strided `z_off`/`z_stride`)
//!      - `gdn_norm_gate_unified_fwht256_rot_bf16` (`GdnOutFwht256RotStore`, HINT8/HINT4L decode/verify)
//!      - `gdn_norm_gate_unified_fwht256_quant_rps{1,4}_bf16` (`GdnOutFwht256QuantI8Store`, HINT8/HINT4L prefill + generic)
//!   2. `GdnStepSplit4Core` (`DV_SPLIT = 4`, 128 TGs, TG = 256, 0 stack allocas, `TL` strictly in `1..8`):
//!      - HINT8/HINT4L `DecodeLinear`:        `gdn_step_split4_dec_bf16_tl{1,8}` (2 graphs)
//!      - HINT8/HINT4L `VerifyFusedAbLinear`: `gdn_step_split4_ver_lin_bf16_tl{2..8}` (7 graphs)
//!      - HINT8/HINT4L `VerifyFusedAbTree`:   `gdn_step_split4_ver_tree_bf16_tl{3..8}` (6 graphs)
//!      (oQ4e keeps 1-dispatch `GdnOq4eDecodeStepCore`.)

const std = @import("std");
// Move-C layout rule: all `quickgroup_fusion` imports grouped in one block.
const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;
const decoder_hooks = @import("quant_decoder_hooks");

pub const SUPPORTED_HK: u32 = 16;
pub const SUPPORTED_HV: u32 = 32;
pub const SUPPORTED_DK: u32 = 128;
pub const SUPPORTED_DV: u32 = 128;
pub const SUPPORTED_CONV_DIM: u32 = (2 * SUPPORTED_HK + SUPPORTED_HV) * SUPPORTED_DK; // 8192
pub const SUPPORTED_FWHT_BLOCK: u32 = decoder_hooks.outEpilogue(.fwht256_rot_bf16).fwht_block; // 256
pub const DEFAULT_QUANT_SCALE_FLOOR: f32 = decoder_hooks.DEFAULT_QUANT_SCALE_FLOOR; // 1e-20
pub const STEP_SPLIT4_DV_SPLIT: u32 = 4;
pub const STEP_SPLIT4_DV_TILE: u32 = SUPPORTED_DV / STEP_SPLIT4_DV_SPLIT; // 32
pub const STEP_SPLIT4_ROW_SMEM_BYTES: u32 =
    (SUPPORTED_DK * 2) + (SUPPORTED_DK * 2) + (STEP_SPLIT4_DV_TILE * 2) + 8; // 584
pub const STEP_SPLIT4_AB_SMEM_BYTES: u32 = 8 * 2 * 4; // 64
pub const DECODE_1DISP_TL1_SMEM_BYTES: u32 =
    (SUPPORTED_DK * 2) + (SUPPORTED_DK * 2) + (2 * SUPPORTED_DV * 2) + 16; // 1040

/// Rule 1 (as code): single-owner reduction order from Slice 1 `quant_decoder_hooks`.
pub const STEP_REDUCTION_ORDER: decoder_hooks.ReductionOrder = .gdn_32lane_float4_simd_sum;

/// Rule 2: strictly `TL in 1..8` (`decoder_hooks.MAX_DECODE_VERIFY_M`, zero unreachable `9..16` widths).
pub const STEP_MAX_TL: u32 = decoder_hooks.MAX_DECODE_VERIFY_M;
pub const DEC_BF16_TLS = [_]u32{ 1, 8 };
pub const VER_LIN_BF16_TLS = [_]u32{ 2, 3, 4, 5, 6, 7, 8 };
pub const VER_TREE_BF16_TLS = [_]u32{ 3, 4, 5, 6, 7, 8 };

comptime {
    for (DEC_BF16_TLS) |tl| {
        if (!decoder_hooks.decodeVerifyMValid(tl)) @compileError("DEC_BF16_TLS violates Rule 2 (1..8)");
    }
    for (VER_LIN_BF16_TLS) |tl| {
        if (!decoder_hooks.decodeVerifyMValid(tl)) @compileError("VER_LIN_BF16_TLS violates Rule 2 (1..8)");
    }
    for (VER_TREE_BF16_TLS) |tl| {
        if (!decoder_hooks.decodeVerifyMValid(tl)) @compileError("VER_TREE_BF16_TLS violates Rule 2 (1..8)");
    }
}

pub fn stepDecSmemBytes(comptime tl: u32) u32 {
    return ((tl * STEP_SPLIT4_ROW_SMEM_BYTES + 15) / 16) * 16;
}

pub fn stepVerSmemBytes(comptime tl: u32) u32 {
    return ((tl * STEP_SPLIT4_ROW_SMEM_BYTES + STEP_SPLIT4_AB_SMEM_BYTES + 15) / 16) * 16;
}

pub const GraphEntry = struct {
    graph: tree.Graph,
    served_pipeline_prefix: ?[]const u8 = null,
    unserved_math_mode: ?[]const u8 = null,
};

const ALL_DTYPES = [_]c.DType{ .float32, .bfloat16, .int8, .int32, .uint32 };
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
const ROOT_OPERAND_CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = ALL_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS,
    .max_buffers = 24,
};

const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };
const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_I8: c.ValueType = .{ .dtype = .int8 };
const VT_I32: c.ValueType = .{ .dtype = .int32 };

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

const ROW_COL_CONTEXT: c.ContextMask = .{
    .row_idx = true,
    .col_idx = true,
    .k_idx = false,
    .batch_idx = false,
    .group_idx = false,
    .lane_idx = false,
    .warp_idx = false,
    .row_len = false,
    .head_idx = false,
};

fn roBuf(comptime name: []const u8, comptime vt: c.ValueType) c.OperandDecl {
    return .{
        .name = name,
        .spec = .{ .buffer_ro = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .row } },
        .required = true,
    };
}

fn woBuf(comptime name: []const u8, comptime vt: c.ValueType) c.OperandDecl {
    return .{
        .name = name,
        .spec = .{ .buffer_wo = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .row } },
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

fn makeMapSlots(
    comptime tiles: []const c.TileShape,
    comptime in_vt: c.ValueType,
    comptime store_out_vt: c.ValueType,
) tree.MapSlotContracts {
    return .{
        .in = .{
            .accepted_granularity = .row_segment,
            .accepted_tiles = tiles,
            .accepted_type_pairs = &.{.{ .in = in_vt, .out = VT_F32 }},
            .accepted_width_ratio = RATIO_1_1,
            .accepted_transforms = c.TransformSet.only_none,
            .available_context = FULL_CONTEXT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .supports_load_before_prologue = false,
        },
        .store = .{
            .accepted_granularity = .row_segment,
            .accepted_tiles = tiles,
            .accepted_type_pairs = &.{.{ .in = VT_F32, .out = store_out_vt }},
            .accepted_width_ratio = RATIO_1_1,
            .accepted_transforms = c.TransformSet.only_none,
            .available_context = FULL_CONTEXT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .supports_load_before_prologue = false,
        },
    };
}

// ============================================================================
// 1. GdnNormGateUnifiedCore (4 graphs: BF16, FWHT256-Rot, FWHT256-Quant RPS1/4)
// ============================================================================

const NG_HDR = "gdn/gdn_norm_gate_unified_core.qkh.hpp";
const TILES_NG = [_]c.TileShape{.{ .m = 1, .n = SUPPORTED_FWHT_BLOCK, .k = SUPPORTED_FWHT_BLOCK }};

pub const node_gdn_ng_unified_loader: tree.KernelNode = tree.KernelNode.init(
    "gdn_ng_unified_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_NG,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            roBuf("y_in", VT_BF16),
            roBuf("z_buf", VT_BF16),
            roBuf("norm_w", VT_BF16),
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = SUPPORTED_FWHT_BLOCK,
        .cpp_symbol = "GdnNormGateUnifiedLoader",
        .cpp_header = NG_HDR,
    },
    refStub("gdn_ng_unified_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_gdn_out_bf16_store: tree.KernelNode = tree.KernelNode.init(
    "gdn_out_bf16_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_NG,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            woBuf("y_out", VT_BF16),
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = SUPPORTED_FWHT_BLOCK,
        .cpp_symbol = "GdnOutBf16Store",
        .cpp_header = NG_HDR,
    },
    refStub("gdn_out_bf16_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_gdn_out_fwht256_rot_store: tree.KernelNode = tree.KernelNode.init(
    "gdn_out_fwht256_rot_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_NG,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            woBuf("x_rot", VT_BF16),
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = SUPPORTED_FWHT_BLOCK,
        .cpp_symbol = "GdnOutFwht256RotStore",
        .cpp_header = NG_HDR,
    },
    refStub("gdn_out_fwht256_rot_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

fn makeNgQuantStore(comptime id: []const u8, comptime sym: []const u8) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_NG,
            .type_pairs = &.{.{ .in = VT_F32, .out = VT_I8 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                woBuf("xq", VT_I8),
                woBuf("xs", VT_F32),
            },
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = SUPPORTED_FWHT_BLOCK,
            .cpp_symbol = sym,
            .cpp_header = NG_HDR,
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

pub const node_gdn_out_fwht256_quant_rps1_store =
    makeNgQuantStore("gdn_out_fwht256_quant_rps1_store", "GdnOutFwht256QuantI8Rps1Store");
pub const node_gdn_out_fwht256_quant_rps4_store =
    makeNgQuantStore("gdn_out_fwht256_quant_rps4_store", "GdnOutFwht256QuantI8Rps4Store");

pub const graph_gdn_norm_gate_unified_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "gdn_norm_gate_unified_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_NG,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                    .{ .name = "hv", .spec = .scalar_u32, .required = true },
                    .{ .name = "head_dim", .spec = .scalar_u32, .required = true },
                    .{ .name = "z_off", .spec = .scalar_u32, .required = true },
                    .{ .name = "z_stride", .spec = .scalar_u32, .required = true },
                    .{ .name = "eps_bits", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = SUPPORTED_FWHT_BLOCK,
                .cpp_symbol = "GdnNormGateUnifiedCore",
                .cpp_header = NG_HDR,
            },
            ROOT_OPERAND_CONSTRAINTS,
            0,
            refStub("gdn_norm_gate_unified_core"),
            METAL_ONLY_BACKEND,
            .{
                .in = &node_gdn_ng_unified_loader,
                .store = &node_gdn_out_bf16_store,
            },
            makeMapSlots(&TILES_NG, VT_BF16, VT_BF16),
        ).withFnConstParams(&.{ "hv", "head_dim", "z_off", "z_stride", "eps_bits" }),
    },
};

pub const graph_gdn_norm_gate_unified_fwht256_rot_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "gdn_norm_gate_unified_fwht256_rot_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_NG,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                    .{ .name = "hv", .spec = .scalar_u32, .required = true },
                    .{ .name = "z_off", .spec = .scalar_u32, .required = true },
                    .{ .name = "z_stride", .spec = .scalar_u32, .required = true },
                    .{ .name = "eps_bits", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = SUPPORTED_FWHT_BLOCK,
                .cpp_symbol = "GdnNormGateUnifiedCore",
                .cpp_header = NG_HDR,
            },
            ROOT_OPERAND_CONSTRAINTS,
            0,
            refStub("gdn_norm_gate_unified_core"),
            METAL_ONLY_BACKEND,
            .{
                .in = &node_gdn_ng_unified_loader,
                .store = &node_gdn_out_fwht256_rot_store,
            },
            makeMapSlots(&TILES_NG, VT_BF16, VT_BF16),
        ).withFnConstParams(&.{ "hv", "z_off", "z_stride", "eps_bits" }),
    },
};

fn makeNgQuantGraph(comptime id: []const u8, comptime store: *const tree.KernelNode) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILES_NG,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                        .{ .name = "hv", .spec = .scalar_u32, .required = true },
                        .{ .name = "z_off", .spec = .scalar_u32, .required = true },
                        .{ .name = "z_stride", .spec = .scalar_u32, .required = true },
                        .{ .name = "eps_bits", .spec = .scalar_u32, .required = true },
                        .{ .name = "floor_s_bits", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = SUPPORTED_FWHT_BLOCK,
                    .cpp_symbol = "GdnNormGateUnifiedCore",
                    .cpp_header = NG_HDR,
                },
                ROOT_OPERAND_CONSTRAINTS,
                0,
                refStub("gdn_norm_gate_unified_core"),
                METAL_ONLY_BACKEND,
                .{
                    .in = &node_gdn_ng_unified_loader,
                    .store = store,
                },
                makeMapSlots(&TILES_NG, VT_BF16, VT_I8),
            ).withFnConstParams(&.{ "hv", "z_off", "z_stride", "eps_bits", "floor_s_bits" }),
        },
    };
}

pub const graph_gdn_norm_gate_unified_fwht256_quant_rps1_bf16 =
    makeNgQuantGraph("gdn_norm_gate_unified_fwht256_quant_rps1_bf16", &node_gdn_out_fwht256_quant_rps1_store);
pub const graph_gdn_norm_gate_unified_fwht256_quant_rps4_bf16 =
    makeNgQuantGraph("gdn_norm_gate_unified_fwht256_quant_rps4_bf16", &node_gdn_out_fwht256_quant_rps4_store);

// ============================================================================
// 2. GdnStepSplit4Core (`DV_SPLIT = 4`, 128 TGs, TG = 256, TL strictly in 1..8)
// ============================================================================

const STEP_HDR = "gdn/gdn_step_unified_core.qkh.hpp";
const TILES_STEP = [_]c.TileShape{
    .{ .m = 1, .n = SUPPORTED_DK, .k = SUPPORTED_DK },
    .{ .m = 2, .n = SUPPORTED_DK, .k = SUPPORTED_DK },
    .{ .m = 3, .n = SUPPORTED_DK, .k = SUPPORTED_DK },
    .{ .m = 4, .n = SUPPORTED_DK, .k = SUPPORTED_DK },
    .{ .m = 5, .n = SUPPORTED_DK, .k = SUPPORTED_DK },
    .{ .m = 6, .n = SUPPORTED_DK, .k = SUPPORTED_DK },
    .{ .m = 7, .n = SUPPORTED_DK, .k = SUPPORTED_DK },
    .{ .m = 8, .n = SUPPORTED_DK, .k = SUPPORTED_DK },
};

// ── Mode 0: DecodeLinear (precomputed a_in/b_in, StT in {bf16, f32}) ──
fn makeStepDecLoader(comptime id: []const u8, comptime sym: []const u8, comptime tl: u32, comptime state_vt: c.ValueType) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_STEP,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                roBuf("qkv", VT_BF16),
                roBuf("a_in", VT_BF16),
                roBuf("b_in", VT_BF16),
                roBuf("conv_state", VT_BF16),
                roBuf("state_in", state_vt),
                roBuf("conv_w", VT_BF16),
                roBuf("a_log", VT_BF16),
                roBuf("dt_bias", VT_BF16),
                roBuf("q_scale", VT_BF16),
                roBuf("k_scale", VT_BF16),
            },
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = tl,
            .block_k = SUPPORTED_DK,
            .cpp_symbol = sym,
            .cpp_header = STEP_HDR,
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

fn makeStepDecStore(comptime id: []const u8, comptime state_vt: c.ValueType) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_STEP,
            .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                woBuf("y_out", VT_BF16),
                woBuf("conv_out", VT_BF16),
                woBuf("state_out", state_vt),
            },
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = SUPPORTED_DK,
            .cpp_symbol = "GdnStepSplit4YStore",
            .cpp_header = STEP_HDR,
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

const node_step_dec_bf16_store = makeStepDecStore("gdn_step_split4_dec_bf16_store", VT_BF16);

const node_step_dec_bf16_tl1_loader = makeStepDecLoader("gdn_step_split4_dec_bf16_tl1_loader", "GdnStepSplit4DecBf16Tl1Loader", 1, VT_BF16);
const node_step_dec_bf16_tl8_loader = makeStepDecLoader("gdn_step_split4_dec_bf16_tl8_loader", "GdnStepSplit4DecBf16Tl8Loader", 8, VT_BF16);

const STEP_DEC_FN_CONSTS = [_][]const u8{ "qs_stride", "ab_stride", "a_off", "b_off" };

fn makeStepDecGraph(
    comptime id: []const u8,
    comptime loader: *const tree.KernelNode,
    comptime store: *const tree.KernelNode,
    comptime tl: u32,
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
                    .supported_tiles = &TILES_STEP,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        .{ .name = "qs_stride", .spec = .scalar_u32, .required = true },
                        .{ .name = "ab_stride", .spec = .scalar_u32, .required = true },
                        .{ .name = "a_off", .spec = .scalar_u32, .required = true },
                        .{ .name = "b_off", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = tl,
                    .block_k = SUPPORTED_DK,
                    .cpp_symbol = "GdnStepSplit4Core",
                    .cpp_header = STEP_HDR,
                },
                ROOT_OPERAND_CONSTRAINTS,
                stepDecSmemBytes(tl),
                refStub("gdn_step_split4_core"),
                METAL_ONLY_BACKEND,
                .{ .in = loader, .store = store },
                makeMapSlots(&TILES_STEP, VT_BF16, VT_BF16),
            ).withFnConstParams(&STEP_DEC_FN_CONSTS),
        },
    };
}

pub const graph_gdn_step_split4_dec_bf16_tl1 = makeStepDecGraph("gdn_step_split4_dec_bf16_tl1", &node_step_dec_bf16_tl1_loader, &node_step_dec_bf16_store, 1);
pub const graph_gdn_step_split4_dec_bf16_tl8 = makeStepDecGraph("gdn_step_split4_dec_bf16_tl8", &node_step_dec_bf16_tl8_loader, &node_step_dec_bf16_store, 8);

// ── Mode 1: VerifyFusedAbLinear (TL=2..8, BF16 state, read-only live state) ──
fn makeStepVerLinLoader(comptime id: []const u8, comptime sym: []const u8, comptime tl: u32) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_STEP,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                roBuf("qkv", VT_BF16),
                roBuf("x_in", VT_BF16),
                roBuf("w_ab", VT_BF16),
                roBuf("conv_state", VT_BF16),
                roBuf("state_in", VT_BF16),
                roBuf("conv_w", VT_BF16),
                roBuf("a_log", VT_BF16),
                roBuf("dt_bias", VT_BF16),
                roBuf("q_scale", VT_BF16),
                roBuf("k_scale", VT_BF16),
            },
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = tl,
            .block_k = SUPPORTED_DK,
            .cpp_symbol = sym,
            .cpp_header = STEP_HDR,
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

const node_step_ver_lin_bf16_store: tree.KernelNode = tree.KernelNode.init(
    "gdn_step_split4_ver_lin_bf16_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_STEP,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            woBuf("y_out", VT_BF16),
            woBuf("pk", VT_F32),
            woBuf("pv", VT_F32),
            woBuf("pg", VT_F32),
            woBuf("conv_in", VT_BF16),
            woBuf("conv_out", VT_BF16),
            woBuf("state_out", VT_BF16),
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 2,
        .block_k = SUPPORTED_DK,
        .cpp_symbol = "GdnStepSplit4YStore",
        .cpp_header = STEP_HDR,
    },
    refStub("gdn_step_split4_ver_lin_bf16_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const node_step_ver_lin_bf16_tl2_loader = makeStepVerLinLoader("gdn_step_split4_ver_lin_bf16_tl2_loader", "GdnStepSplit4VerLinBf16Tl2Loader", 2);
const node_step_ver_lin_bf16_tl3_loader = makeStepVerLinLoader("gdn_step_split4_ver_lin_bf16_tl3_loader", "GdnStepSplit4VerLinBf16Tl3Loader", 3);
const node_step_ver_lin_bf16_tl4_loader = makeStepVerLinLoader("gdn_step_split4_ver_lin_bf16_tl4_loader", "GdnStepSplit4VerLinBf16Tl4Loader", 4);
const node_step_ver_lin_bf16_tl5_loader = makeStepVerLinLoader("gdn_step_split4_ver_lin_bf16_tl5_loader", "GdnStepSplit4VerLinBf16Tl5Loader", 5);
const node_step_ver_lin_bf16_tl6_loader = makeStepVerLinLoader("gdn_step_split4_ver_lin_bf16_tl6_loader", "GdnStepSplit4VerLinBf16Tl6Loader", 6);
const node_step_ver_lin_bf16_tl7_loader = makeStepVerLinLoader("gdn_step_split4_ver_lin_bf16_tl7_loader", "GdnStepSplit4VerLinBf16Tl7Loader", 7);
const node_step_ver_lin_bf16_tl8_loader = makeStepVerLinLoader("gdn_step_split4_ver_lin_bf16_tl8_loader", "GdnStepSplit4VerLinBf16Tl8Loader", 8);

// ── Mode 2: VerifyFusedAbTree (DFlash2 TL=3..8, DV_SPLIT=4, 128 TGs, 0 allocas) ──
fn makeStepVerTreeLoader(comptime id: []const u8, comptime sym: []const u8, comptime tl: u32) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_STEP,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                roBuf("qkv", VT_BF16),
                roBuf("x_in", VT_BF16),
                roBuf("w_ab", VT_BF16),
                roBuf("conv_state", VT_BF16),
                roBuf("state_in", VT_BF16),
                roBuf("conv_w", VT_BF16),
                roBuf("a_log", VT_BF16),
                roBuf("dt_bias", VT_BF16),
                roBuf("q_scale", VT_BF16),
                roBuf("k_scale", VT_BF16),
                roBuf("parents", VT_I32),
            },
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = tl,
            .block_k = SUPPORTED_DK,
            .cpp_symbol = sym,
            .cpp_header = STEP_HDR,
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

const node_step_ver_tree_bf16_store: tree.KernelNode = tree.KernelNode.init(
    "gdn_step_split4_ver_tree_bf16_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_STEP,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            woBuf("y_out", VT_BF16),
            woBuf("pk", VT_F32),
            woBuf("pv", VT_F32),
            woBuf("pg", VT_F32),
            woBuf("conv_in", VT_BF16),
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 3,
        .block_k = SUPPORTED_DK,
        .cpp_symbol = "GdnStepSplit4YStore",
        .cpp_header = STEP_HDR,
    },
    refStub("gdn_step_split4_ver_tree_bf16_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const node_step_ver_tree_bf16_tl3_loader = makeStepVerTreeLoader("gdn_step_split4_ver_tree_bf16_tl3_loader", "GdnStepSplit4VerTreeBf16Tl3Loader", 3);
const node_step_ver_tree_bf16_tl4_loader = makeStepVerTreeLoader("gdn_step_split4_ver_tree_bf16_tl4_loader", "GdnStepSplit4VerTreeBf16Tl4Loader", 4);
const node_step_ver_tree_bf16_tl5_loader = makeStepVerTreeLoader("gdn_step_split4_ver_tree_bf16_tl5_loader", "GdnStepSplit4VerTreeBf16Tl5Loader", 5);
const node_step_ver_tree_bf16_tl6_loader = makeStepVerTreeLoader("gdn_step_split4_ver_tree_bf16_tl6_loader", "GdnStepSplit4VerTreeBf16Tl6Loader", 6);
const node_step_ver_tree_bf16_tl7_loader = makeStepVerTreeLoader("gdn_step_split4_ver_tree_bf16_tl7_loader", "GdnStepSplit4VerTreeBf16Tl7Loader", 7);
const node_step_ver_tree_bf16_tl8_loader = makeStepVerTreeLoader("gdn_step_split4_ver_tree_bf16_tl8_loader", "GdnStepSplit4VerTreeBf16Tl8Loader", 8);

fn makeStepVerGraph(
    comptime id: []const u8,
    comptime loader: *const tree.KernelNode,
    comptime store: *const tree.KernelNode,
    comptime tl: u32,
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
                    .supported_tiles = &TILES_STEP,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        .{ .name = "qs_stride", .spec = .scalar_u32, .required = true },
                        .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = tl,
                    .block_k = SUPPORTED_DK,
                    .cpp_symbol = "GdnStepSplit4Core",
                    .cpp_header = STEP_HDR,
                },
                ROOT_OPERAND_CONSTRAINTS,
                stepVerSmemBytes(tl),
                refStub("gdn_step_split4_core"),
                METAL_ONLY_BACKEND,
                .{ .in = loader, .store = store },
                makeMapSlots(&TILES_STEP, VT_BF16, VT_BF16),
            ),
        },
    };
}

pub const graph_gdn_step_split4_ver_lin_bf16_tl2 = makeStepVerGraph("gdn_step_split4_ver_lin_bf16_tl2", &node_step_ver_lin_bf16_tl2_loader, &node_step_ver_lin_bf16_store, 2);
pub const graph_gdn_step_split4_ver_lin_bf16_tl3 = makeStepVerGraph("gdn_step_split4_ver_lin_bf16_tl3", &node_step_ver_lin_bf16_tl3_loader, &node_step_ver_lin_bf16_store, 3);
pub const graph_gdn_step_split4_ver_lin_bf16_tl4 = makeStepVerGraph("gdn_step_split4_ver_lin_bf16_tl4", &node_step_ver_lin_bf16_tl4_loader, &node_step_ver_lin_bf16_store, 4);
pub const graph_gdn_step_split4_ver_lin_bf16_tl5 = makeStepVerGraph("gdn_step_split4_ver_lin_bf16_tl5", &node_step_ver_lin_bf16_tl5_loader, &node_step_ver_lin_bf16_store, 5);
pub const graph_gdn_step_split4_ver_lin_bf16_tl6 = makeStepVerGraph("gdn_step_split4_ver_lin_bf16_tl6", &node_step_ver_lin_bf16_tl6_loader, &node_step_ver_lin_bf16_store, 6);
pub const graph_gdn_step_split4_ver_lin_bf16_tl7 = makeStepVerGraph("gdn_step_split4_ver_lin_bf16_tl7", &node_step_ver_lin_bf16_tl7_loader, &node_step_ver_lin_bf16_store, 7);
pub const graph_gdn_step_split4_ver_lin_bf16_tl8 = makeStepVerGraph("gdn_step_split4_ver_lin_bf16_tl8", &node_step_ver_lin_bf16_tl8_loader, &node_step_ver_lin_bf16_store, 8);

pub const graph_gdn_step_split4_ver_tree_bf16_tl3 = makeStepVerGraph("gdn_step_split4_ver_tree_bf16_tl3", &node_step_ver_tree_bf16_tl3_loader, &node_step_ver_tree_bf16_store, 3);
pub const graph_gdn_step_split4_ver_tree_bf16_tl4 = makeStepVerGraph("gdn_step_split4_ver_tree_bf16_tl4", &node_step_ver_tree_bf16_tl4_loader, &node_step_ver_tree_bf16_store, 4);
pub const graph_gdn_step_split4_ver_tree_bf16_tl5 = makeStepVerGraph("gdn_step_split4_ver_tree_bf16_tl5", &node_step_ver_tree_bf16_tl5_loader, &node_step_ver_tree_bf16_store, 5);
pub const graph_gdn_step_split4_ver_tree_bf16_tl6 = makeStepVerGraph("gdn_step_split4_ver_tree_bf16_tl6", &node_step_ver_tree_bf16_tl6_loader, &node_step_ver_tree_bf16_store, 6);
pub const graph_gdn_step_split4_ver_tree_bf16_tl7 = makeStepVerGraph("gdn_step_split4_ver_tree_bf16_tl7", &node_step_ver_tree_bf16_tl7_loader, &node_step_ver_tree_bf16_store, 7);
pub const graph_gdn_step_split4_ver_tree_bf16_tl8 = makeStepVerGraph("gdn_step_split4_ver_tree_bf16_tl8", &node_step_ver_tree_bf16_tl8_loader, &node_step_ver_tree_bf16_store, 8);

// ============================================================================
// 3. GdnDecode1DispCore (TL == 1 fused 1-dispatch, 16 TGs, 1,040 B SMEM)
// ============================================================================

const D1D_HDR = "gdn/gdn_decode_1disp_core.qkh.hpp";
const TILES_D1D_TL1 = [_]c.TileShape{.{ .m = 1, .n = SUPPORTED_DK, .k = SUPPORTED_DK }};

pub const node_gdn_d1d_tl1_loader: tree.KernelNode = tree.KernelNode.init(
    "gdn_d1d_tl1_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_D1D_TL1,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            roBuf("qkv", VT_BF16),
            roBuf("a_in", VT_BF16),
            roBuf("b_in", VT_BF16),
            roBuf("conv_state", VT_BF16),
            roBuf("state_in", VT_BF16),
            roBuf("conv_w", VT_BF16),
            roBuf("a_log", VT_BF16),
            roBuf("dt_bias", VT_BF16),
            roBuf("q_scale", VT_BF16),
            roBuf("k_scale", VT_BF16),
            roBuf("z_buf", VT_BF16),
            roBuf("norm_w", VT_BF16),
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = SUPPORTED_DK,
        .cpp_symbol = "GdnDecode1DispBf16Tl1Loader",
        .cpp_header = D1D_HDR,
    },
    refStub("gdn_d1d_tl1_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_gdn_d1d_tl1_store: tree.KernelNode = tree.KernelNode.init(
    "gdn_d1d_tl1_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_D1D_TL1,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            woBuf("x_rot", VT_BF16),
            woBuf("conv_out", VT_BF16),
            woBuf("state_out", VT_BF16),
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = SUPPORTED_DK,
        .cpp_symbol = "GdnDecode1DispBf16Store",
        .cpp_header = D1D_HDR,
    },
    refStub("gdn_d1d_tl1_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const D1D_TL1_FN_CONSTS = [_][]const u8{
    "qs_stride",
    "ab_stride",
    "a_off",
    "b_off",
    "z_off",
    "z_stride",
    "eps_bits",
};

pub const graph_gdn_decode_1disp_tl1_fwht256_rot_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "gdn_decode_1disp_tl1_fwht256_rot_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_D1D_TL1,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "qs_stride", .spec = .scalar_u32, .required = true },
                    .{ .name = "ab_stride", .spec = .scalar_u32, .required = true },
                    .{ .name = "a_off", .spec = .scalar_u32, .required = true },
                    .{ .name = "b_off", .spec = .scalar_u32, .required = true },
                    .{ .name = "z_off", .spec = .scalar_u32, .required = true },
                    .{ .name = "z_stride", .spec = .scalar_u32, .required = true },
                    .{ .name = "eps_bits", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = SUPPORTED_DK,
                .cpp_symbol = "GdnDecode1DispCore",
                .cpp_header = D1D_HDR,
            },
            ROOT_OPERAND_CONSTRAINTS,
            DECODE_1DISP_TL1_SMEM_BYTES,
            refStub("gdn_decode_1disp_core"),
            METAL_ONLY_BACKEND,
            .{
                .in = &node_gdn_d1d_tl1_loader,
                .store = &node_gdn_d1d_tl1_store,
            },
            makeMapSlots(&TILES_D1D_TL1, VT_BF16, VT_BF16),
        ).withFnConstParams(&D1D_TL1_FN_CONSTS),
    },
};

// ============================================================================
// Registered Unified GDN Graph Table (20 graphs) + ABI Params Types
// ============================================================================

pub const GRAPHS = [_]GraphEntry{
    .{ .graph = graph_gdn_norm_gate_unified_bf16 },
    .{ .graph = graph_gdn_norm_gate_unified_fwht256_rot_bf16 },
    .{ .graph = graph_gdn_norm_gate_unified_fwht256_quant_rps1_bf16 },
    .{ .graph = graph_gdn_norm_gate_unified_fwht256_quant_rps4_bf16 },
    .{ .graph = graph_gdn_step_split4_dec_bf16_tl1 },
    .{ .graph = graph_gdn_step_split4_dec_bf16_tl8 },
    .{ .graph = graph_gdn_step_split4_ver_lin_bf16_tl2 },
    .{ .graph = graph_gdn_step_split4_ver_lin_bf16_tl3 },
    .{ .graph = graph_gdn_step_split4_ver_lin_bf16_tl4 },
    .{ .graph = graph_gdn_step_split4_ver_lin_bf16_tl5 },
    .{ .graph = graph_gdn_step_split4_ver_lin_bf16_tl6 },
    .{ .graph = graph_gdn_step_split4_ver_lin_bf16_tl7 },
    .{ .graph = graph_gdn_step_split4_ver_lin_bf16_tl8 },
    .{ .graph = graph_gdn_step_split4_ver_tree_bf16_tl3 },
    .{ .graph = graph_gdn_step_split4_ver_tree_bf16_tl4 },
    .{ .graph = graph_gdn_step_split4_ver_tree_bf16_tl5 },
    .{ .graph = graph_gdn_step_split4_ver_tree_bf16_tl6 },
    .{ .graph = graph_gdn_step_split4_ver_tree_bf16_tl7 },
    .{ .graph = graph_gdn_step_split4_ver_tree_bf16_tl8 },
    .{ .graph = graph_gdn_decode_1disp_tl1_fwht256_rot_bf16 },
};

pub const NormGateUnifiedBf16Params = params.HostParamsType(graph_gdn_norm_gate_unified_bf16.single);
pub const NormGateUnifiedRotParams = params.HostParamsType(graph_gdn_norm_gate_unified_fwht256_rot_bf16.single);
pub const NormGateUnifiedQuantParams = params.HostParamsType(graph_gdn_norm_gate_unified_fwht256_quant_rps1_bf16.single);
pub const StepSplit4DecParams = params.HostParamsType(graph_gdn_step_split4_dec_bf16_tl1.single);
pub const StepSplit4VerParams = params.HostParamsType(graph_gdn_step_split4_ver_lin_bf16_tl2.single);
pub const Decode1DispTl1Params = params.HostParamsType(graph_gdn_decode_1disp_tl1_fwht256_rot_bf16.single);

comptime {
    @setEvalBranchQuota(500_000);
    for (GRAPHS) |entry| {
        const root = entry.graph.single;
        const abi = params.deriveRootAbiLayout(root, .metal);
        const rid = root.id();
        const expected_size: usize = if (std.mem.eql(u8, rid, "gdn_norm_gate_unified_bf16"))
            @sizeOf(NormGateUnifiedBf16Params)
        else if (std.mem.eql(u8, rid, "gdn_norm_gate_unified_fwht256_rot_bf16"))
            @sizeOf(NormGateUnifiedRotParams)
        else if (std.mem.startsWith(u8, rid, "gdn_norm_gate_unified_fwht256_quant_"))
            @sizeOf(NormGateUnifiedQuantParams)
        else if (std.mem.startsWith(u8, rid, "gdn_step_split4_dec_"))
            @sizeOf(StepSplit4DecParams)
        else if (std.mem.startsWith(u8, rid, "gdn_step_split4_ver_"))
            @sizeOf(StepSplit4VerParams)
        else if (std.mem.eql(u8, rid, "gdn_decode_1disp_tl1_fwht256_rot_bf16"))
            @sizeOf(Decode1DispTl1Params)
        else
            @compileError("unexpected unified GDN graph id: " ++ rid);
        if (abi.params_size != expected_size) {
            @compileError("Unified GDN Params ABI size mismatch for " ++ rid);
        }
    }
}
