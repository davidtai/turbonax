// SPDX-License-Identifier: Apache-2.0
//! Composable GatedDeltaNet (GDN) Metal 4.0 kernel-group DAG graphs (`turbonax-gdn`).
//!
//! Single-owner geometry/shape constants and KGDAG definitions covering the 10 surviving
//! prefill/replay served Qwen4 GDN pipeline rows across the 4 target kernels:
//!   1. `msv_gdn_decode_replay`                   -> `gdn_decode_replay_bf16` (1 row)
//!   2. `tnx_gdn_rot_and_ab`                      -> `gdn_rot_and_ab_2048_32_bf16` (1 row)
//!   3. `tnx_gdn_wy_prep_prework_fused_v6`        -> `gdn_wy_prep_v6_{bf16,f32_alog,f32_alog_init}` (3 rows)
//!   4. `tnx_gdn_wy_state_out_fused_v6_dv8_smem`  -> `gdn_wy_state_out_v6_dv8_{bf16_tail,f32_aligned,f32_aligned_init,f32_tail,f32_tail_init}` (5 rows)

const std = @import("std");
const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;

// ── Single-owner GDN geometry constants (re-exported to dispatchers and generator) ──
pub const SUPPORTED_HK: u32 = 16;
pub const SUPPORTED_HV: u32 = 32;
pub const SUPPORTED_DK: u32 = 128;
pub const SUPPORTED_DV: u32 = 128;
pub const SUPPORTED_CONV_DIM: u32 = (2 * SUPPORTED_HK + SUPPORTED_HV) * SUPPORTED_DK; // 8192
pub const SUPPORTED_CONV_TAPS: u32 = 4;
pub const SUPPORTED_CONV_STATE_ROWS: u32 = 3;
pub const SUPPORTED_CHUNK_BT: u32 = 64;
pub const SUPPORTED_WY_MIN_SEQ_LEN: u32 = SUPPORTED_CHUNK_BT; // v1 validatePreworkArgsMode requires S >= 64
pub const SUPPORTED_DV_SPLIT: u32 = 8;
pub const SUPPORTED_SERIAL_NSG: u32 = 4;
pub const SUPPORTED_SEG_G: u32 = 8;
pub const SUPPORTED_QKV_STRIDE: u32 = 12288;
pub const SUPPORTED_QKV_OFF: u32 = 0;
pub const SUPPORTED_Z_OFF: u32 = 8192;
pub const SUPPORTED_Z_STRIDE: u32 = 12288;
pub const SUPPORTED_AB_STRIDE: u32 = 64;
pub const SUPPORTED_A_OFF: u32 = 0;
pub const SUPPORTED_B_OFF: u32 = 32;
pub const SUPPORTED_EPS_BITS: u32 = 897988541; // 1e-6f
pub const SUPPORTED_ROT_K: u32 = 2048;
pub const SUPPORTED_ROT_MAX_M: u32 = 512;
pub const SUPPORTED_FWHT_BLOCK: u32 = 256;
pub const SUPPORTED_REPLAY_MAX_T: u32 = 12; // served maximum decode_replay window & path length
pub const SUPPORTED_WY_MAX_BATCH: u32 = 1;

// Single-owner threadgroup shared-memory allocations (fed to MapCore, Metal static_asserts, and dispatch metrics).
pub const ROT_AND_AB_SMEM_BYTES: u32 = SUPPORTED_ROT_K * 2 + 8 * 2 * 16 * 4; // 5120
pub const WY_PREP_SMEM_BYTES: u32 = 16384;
pub const WY_STATE_OUT_SMEM_BYTES: u32 = 8192;
pub const OQ4E_STEP_S1_SMEM_BYTES: u32 = ((1 * 1030 + 15) / 16) * 16; // 1040
pub const OQ4E_STEP_S4_SMEM_BYTES: u32 = ((4 * 1030 + 15) / 16) * 16; // 4128
pub const OQ4E_STEP_S16_SMEM_BYTES: u32 = ((16 * 1030 + 15) / 16) * 16; // 16480

comptime {
    // Mirror v1 Metal static_asserts and host preconditions directly on the single-owner constants.
    if (SUPPORTED_DK != 128) @compileError("GDN cores require SUPPORTED_DK == 128");
    if (SUPPORTED_DV != 128 or (SUPPORTED_DV % 4) != 0) @compileError("GDN cores require SUPPORTED_DV == 128 and DV % 4 == 0");
    if (SUPPORTED_HK < 1 or SUPPORTED_HV < SUPPORTED_HK or (SUPPORTED_HV % SUPPORTED_HK) != 0) {
        @compileError("GDN cores require HV >= HK >= 1 and HV % HK == 0");
    }
    if (SUPPORTED_CONV_TAPS != 4 or SUPPORTED_CONV_STATE_ROWS != 3) {
        @compileError("GDN conv1d cores require CONV_TAPS == 4 and CONV_STATE_ROWS == 3");
    }
    if (SUPPORTED_CONV_STATE_ROWS * SUPPORTED_CONV_DIM > 32 * SUPPORTED_DV * SUPPORTED_HV) {
        @compileError("decode_replay conv copy requires 3 * CONV_DIM <= 32 * DV * HV");
    }
    if (SUPPORTED_CHUNK_BT != 64 or SUPPORTED_WY_MIN_SEQ_LEN != SUPPORTED_CHUNK_BT) {
        @compileError("GDN WY cores require CHUNK_BT == 64 and WY_MIN_SEQ_LEN == 64");
    }
    if (SUPPORTED_DV_SPLIT != 8 or SUPPORTED_SERIAL_NSG != 4) {
        @compileError("wy_state_out_v6_dv8_smem requires DV_SPLIT == 8 and SERIAL_NSG == 4");
    }
    if (SUPPORTED_ROT_K < 256 or (SUPPORTED_ROT_K % 256) != 0 or SUPPORTED_ROT_K > 4096) {
        @compileError("rot_and_ab requires K in [256, 4096] and K % 256 == 0");
    }
    if (SUPPORTED_HV < 8 or (SUPPORTED_HV % 8) != 0 or (SUPPORTED_HV % 2) != 0) {
        @compileError("rot_and_ab and norm_gate_quant require HV >= 8 and HV % 8 == 0");
    }
    if (((SUPPORTED_ROT_K / 16) % 4) != 0 or SUPPORTED_FWHT_BLOCK != 256) {
        @compileError("rot_and_ab requires K_CHUNK % 4 == 0 and FWHT_BLOCK == 256");
    }
    if ((SUPPORTED_QKV_OFF % 4) != 0 or (SUPPORTED_QKV_STRIDE % 4) != 0 or SUPPORTED_QKV_OFF + SUPPORTED_CONV_DIM > SUPPORTED_QKV_STRIDE) {
        @compileError("wy_prep vec4 loads require QKV_OFF % 4 == 0, QKV_STRIDE % 4 == 0, and QKV_OFF + CONV_DIM <= QKV_STRIDE");
    }
    if ((SUPPORTED_Z_OFF % 8) != 0 or (SUPPORTED_Z_STRIDE % 8) != 0 or SUPPORTED_Z_OFF + SUPPORTED_HV * SUPPORTED_DV > SUPPORTED_Z_STRIDE) {
        @compileError("norm_gate_quant uint4 z_buf loads require Z_OFF % 8 == 0, Z_STRIDE % 8 == 0, and Z_OFF + HV*DV <= Z_STRIDE");
    }
    if (SUPPORTED_A_OFF + SUPPORTED_HV > SUPPORTED_AB_STRIDE or SUPPORTED_B_OFF + SUPPORTED_HV > SUPPORTED_AB_STRIDE) {
        @compileError("wy_prep requires A_OFF + HV <= AB_STRIDE and B_OFF + HV <= AB_STRIDE");
    }
}

pub const GraphEntry = struct {
    graph: tree.Graph,
    served_pipeline_prefix: ?[]const u8 = null,
    unserved_math_mode: ?[]const u8 = null,
};

const ALL_DTYPES = [_]c.DType{ .float32, .bfloat16, .int8, .int32, .uint32 };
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

fn constBuf(comptime name: []const u8, comptime vt: c.ValueType) c.OperandDecl {
    return .{
        .name = name,
        .spec = .{ .buffer_ro = .{ .value_type = vt, .addr_space = .constant, .index_domain = .row } },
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

fn rwBuf(comptime name: []const u8, comptime vt: c.ValueType) c.OperandDecl {
    return .{
        .name = name,
        .spec = .{ .buffer_rw = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .row } },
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
// 1. GdnDecodeReplayCore (`msv_gdn_decode_replay`)
// ============================================================================

const TILES_REPLAY = [_]c.TileShape{.{ .m = 1, .n = SUPPORTED_DK, .k = SUPPORTED_DK }};

pub const node_gdn_replay_bf16_loader: tree.KernelNode = tree.KernelNode.init(
    "gdn_replay_bf16_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_REPLAY,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            roBuf("state_in", VT_BF16),
            roBuf("pk", VT_F32),
            roBuf("pv", VT_F32),
            roBuf("pg", VT_F32),
            constBuf("path", VT_I32),
            constBuf("n_path", VT_I32),
            roBuf("conv_in", VT_BF16),
            constBuf("conv_rows", VT_I32),
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = SUPPORTED_DK,
        .cpp_symbol = "GdnReplayBf16Loader",
        .cpp_header = "gdn/gdn_decode_replay_core.qkh.hpp",
    },
    refStub("gdn_replay_bf16_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_gdn_replay_bf16_store: tree.KernelNode = tree.KernelNode.init(
    "gdn_replay_bf16_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_REPLAY,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            woBuf("state_out", VT_BF16),
            woBuf("conv_out", VT_BF16),
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = SUPPORTED_DK,
        .cpp_symbol = "GdnReplayBf16Store",
        .cpp_header = "gdn/gdn_decode_replay_core.qkh.hpp",
    },
    refStub("gdn_replay_bf16_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_gdn_decode_replay_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "gdn_decode_replay_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_REPLAY,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{},
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = SUPPORTED_DK,
                .cpp_symbol = "GdnDecodeReplayCore",
                .cpp_header = "gdn/gdn_decode_replay_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            0,
            refStub("gdn_decode_replay_core"),
            METAL_ONLY_BACKEND,
            .{
                .in = &node_gdn_replay_bf16_loader,
                .store = &node_gdn_replay_bf16_store,
            },
            makeMapSlots(&TILES_REPLAY, VT_BF16, VT_BF16),
        ),
    },
};

// ============================================================================
// 2. GdnRotAndAbCore (`tnx_gdn_rot_and_ab`)
// ============================================================================

const TILES_ROT_AB = [_]c.TileShape{.{ .m = 1, .n = SUPPORTED_ROT_K, .k = SUPPORTED_ROT_K }};

pub const node_gdn_rot_ab_bf16_loader: tree.KernelNode = tree.KernelNode.init(
    "gdn_rot_ab_bf16_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_ROT_AB,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            roBuf("x", VT_BF16),
            roBuf("w_ab", VT_BF16),
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = SUPPORTED_ROT_K,
        .cpp_symbol = "GdnRotAbBf16Loader",
        .cpp_header = "gdn/gdn_rot_and_ab_core.qkh.hpp",
    },
    refStub("gdn_rot_ab_bf16_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_gdn_rot_ab_bf16_store: tree.KernelNode = tree.KernelNode.init(
    "gdn_rot_ab_bf16_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_ROT_AB,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            woBuf("x_rot", VT_BF16),
            woBuf("a_out", VT_BF16),
            woBuf("b_out", VT_BF16),
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = SUPPORTED_ROT_K,
        .cpp_symbol = "GdnRotAbBf16Store",
        .cpp_header = "gdn/gdn_rot_and_ab_core.qkh.hpp",
    },
    refStub("gdn_rot_ab_bf16_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_gdn_rot_ab_parity_bf16_loader: tree.KernelNode = tree.KernelNode.init(
    "gdn_rot_ab_parity_bf16_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_ROT_AB,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            roBuf("x", VT_BF16),
            roBuf("w_ab", VT_BF16),
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = SUPPORTED_ROT_K,
        .cpp_symbol = "GdnRotAbParityBf16Loader",
        .cpp_header = "gdn/gdn_rot_and_ab_core.qkh.hpp",
    },
    refStub("gdn_rot_ab_parity_bf16_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_gdn_rot_and_ab_2048_32_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "gdn_rot_and_ab_2048_32_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_ROT_AB,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = SUPPORTED_ROT_K,
                .cpp_symbol = "GdnRotAndAbCore",
                .cpp_header = "gdn/gdn_rot_and_ab_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            ROT_AND_AB_SMEM_BYTES,
            refStub("gdn_rot_and_ab_core"),
            METAL_ONLY_BACKEND,
            .{
                .in = &node_gdn_rot_ab_bf16_loader,
                .store = &node_gdn_rot_ab_bf16_store,
            },
            makeMapSlots(&TILES_ROT_AB, VT_BF16, VT_BF16),
        ),
    },
};

pub const graph_gdn_rot_and_ab_parity_2048_32_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "gdn_rot_and_ab_parity_2048_32_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_ROT_AB,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = SUPPORTED_ROT_K,
                .cpp_symbol = "GdnRotAndAbCore",
                .cpp_header = "gdn/gdn_rot_and_ab_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            ROT_AND_AB_SMEM_BYTES,
            refStub("gdn_rot_and_ab_core"),
            METAL_ONLY_BACKEND,
            .{
                .in = &node_gdn_rot_ab_parity_bf16_loader,
                .store = &node_gdn_rot_ab_bf16_store,
            },
            makeMapSlots(&TILES_ROT_AB, VT_BF16, VT_BF16),
        ),
    },
};

pub const node_gdn_ab_only_parity_bf16_loader: tree.KernelNode = tree.KernelNode.init(
    "gdn_ab_only_parity_bf16_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_ROT_AB,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            roBuf("x", VT_BF16),
            roBuf("w_ab", VT_BF16),
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = SUPPORTED_ROT_K,
        .cpp_symbol = "GdnAbOnlyParityBf16Loader",
        .cpp_header = "gdn/gdn_rot_and_ab_core.qkh.hpp",
    },
    refStub("gdn_ab_only_parity_bf16_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_gdn_ab_only_bf16_store: tree.KernelNode = tree.KernelNode.init(
    "gdn_ab_only_bf16_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_ROT_AB,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            woBuf("a_out", VT_BF16),
            woBuf("b_out", VT_BF16),
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = SUPPORTED_ROT_K,
        .cpp_symbol = "GdnAbOnlyBf16Store",
        .cpp_header = "gdn/gdn_rot_and_ab_core.qkh.hpp",
    },
    refStub("gdn_ab_only_bf16_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_gdn_ab_only_parity_2048_32_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "gdn_ab_only_parity_2048_32_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_ROT_AB,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = SUPPORTED_ROT_K,
                .cpp_symbol = "GdnRotAndAbCore",
                .cpp_header = "gdn/gdn_rot_and_ab_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            ROT_AND_AB_SMEM_BYTES,
            refStub("gdn_rot_and_ab_core"),
            METAL_ONLY_BACKEND,
            .{
                .in = &node_gdn_ab_only_parity_bf16_loader,
                .store = &node_gdn_ab_only_bf16_store,
            },
            makeMapSlots(&TILES_ROT_AB, VT_BF16, VT_BF16),
        ),
    },
};

// ============================================================================
// 3. GdnWyPrepV6Core (`tnx_gdn_wy_prep_prework_fused_v6`, 4 variants)
// ============================================================================

const TILES_WY_PREP = [_]c.TileShape{.{ .m = SUPPORTED_CHUNK_BT, .n = SUPPORTED_DK, .k = SUPPORTED_DK }};

fn makeWyPrepLoader(
    comptime id: []const u8,
    comptime sym: []const u8,
    comptime a_log_vt: c.ValueType,
    comptime has_conv_init: bool,
) tree.KernelNode {
    const ops_no_init = [_]c.OperandDecl{
        roBuf("qkv", VT_BF16),
        roBuf("conv_w", VT_BF16),
        roBuf("a_in", VT_BF16),
        roBuf("b_in", VT_BF16),
        roBuf("a_log", a_log_vt),
        roBuf("dt_bias", VT_BF16),
        roBuf("q_scale", VT_BF16),
        roBuf("k_scale", VT_BF16),
    };
    const ops_init = [_]c.OperandDecl{
        roBuf("qkv", VT_BF16),
        roBuf("conv_state", VT_BF16),
        roBuf("conv_w", VT_BF16),
        roBuf("a_in", VT_BF16),
        roBuf("b_in", VT_BF16),
        roBuf("a_log", a_log_vt),
        roBuf("dt_bias", VT_BF16),
        roBuf("q_scale", VT_BF16),
        roBuf("k_scale", VT_BF16),
    };
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_WY_PREP,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = if (has_conv_init) &ops_init else &ops_no_init,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = SUPPORTED_CHUNK_BT,
            .block_k = SUPPORTED_DK,
            .cpp_symbol = sym,
            .cpp_header = "gdn/gdn_wy_prep_v6_core.qkh.hpp",
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

pub const node_gdn_wy_prep_bf16_loader = makeWyPrepLoader("gdn_wy_prep_bf16_loader", "GdnWyPrepBf16NoInitLoader", VT_BF16, false);
pub const node_gdn_wy_prep_bf16_init_loader = makeWyPrepLoader("gdn_wy_prep_bf16_init_loader", "GdnWyPrepBf16InitLoader", VT_BF16, true);
pub const node_gdn_wy_prep_f32_alog_loader = makeWyPrepLoader("gdn_wy_prep_f32_alog_loader", "GdnWyPrepF32ALogNoInitLoader", VT_F32, false);
pub const node_gdn_wy_prep_f32_alog_init_loader = makeWyPrepLoader("gdn_wy_prep_f32_alog_init_loader", "GdnWyPrepF32ALogInitLoader", VT_F32, true);
pub const node_gdn_wy_prep_bf16_f32_gate_loader = makeWyPrepLoader("gdn_wy_prep_bf16_f32_gate_loader", "GdnWyPrepBf16NoInitF32GateLoader", VT_BF16, false);
pub const node_gdn_wy_prep_bf16_init_f32_gate_loader = makeWyPrepLoader("gdn_wy_prep_bf16_init_f32_gate_loader", "GdnWyPrepBf16InitF32GateLoader", VT_BF16, true);
pub const node_gdn_wy_prep_f32_alog_f32_gate_loader = makeWyPrepLoader("gdn_wy_prep_f32_alog_f32_gate_loader", "GdnWyPrepF32ALogNoInitF32GateLoader", VT_F32, false);
pub const node_gdn_wy_prep_f32_alog_init_f32_gate_loader = makeWyPrepLoader("gdn_wy_prep_f32_alog_init_f32_gate_loader", "GdnWyPrepF32ALogInitF32GateLoader", VT_F32, true);

pub const node_gdn_wy_prep_store: tree.KernelNode = tree.KernelNode.init(
    "gdn_wy_prep_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_WY_PREP,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            woBuf("w", VT_BF16),
            woBuf("u", VT_BF16),
            woBuf("a", VT_BF16),
            woBuf("g_cum", VT_F32),
            woBuf("q_out", VT_BF16),
            woBuf("k_out", VT_BF16),
            woBuf("conv_out", VT_BF16),
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = SUPPORTED_CHUNK_BT,
        .block_k = SUPPORTED_DK,
        .cpp_symbol = "GdnWyPrepStore",
        .cpp_header = "gdn/gdn_wy_prep_v6_core.qkh.hpp",
    },
    refStub("gdn_wy_prep_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

fn makeWyPrepGraph(comptime id: []const u8, comptime loader: *const tree.KernelNode) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILES_WY_PREP,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        .{ .name = "seq_len", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = SUPPORTED_CHUNK_BT,
                    .block_k = SUPPORTED_DK,
                    .cpp_symbol = "GdnWyPrepV6Core",
                    .cpp_header = "gdn/gdn_wy_prep_v6_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                WY_PREP_SMEM_BYTES,
                refStub("gdn_wy_prep_v6_core"),
                METAL_ONLY_BACKEND,
                .{
                    .in = loader,
                    .store = &node_gdn_wy_prep_store,
                },
                makeMapSlots(&TILES_WY_PREP, VT_BF16, VT_BF16),
            ),
        },
    };
}

pub const graph_gdn_wy_prep_v6_bf16 = makeWyPrepGraph("gdn_wy_prep_v6_bf16", &node_gdn_wy_prep_bf16_loader);
pub const graph_gdn_wy_prep_v6_bf16_init = makeWyPrepGraph("gdn_wy_prep_v6_bf16_init", &node_gdn_wy_prep_bf16_init_loader);
pub const graph_gdn_wy_prep_v6_f32_alog = makeWyPrepGraph("gdn_wy_prep_v6_f32_alog", &node_gdn_wy_prep_f32_alog_loader);
pub const graph_gdn_wy_prep_v6_f32_alog_init = makeWyPrepGraph("gdn_wy_prep_v6_f32_alog_init", &node_gdn_wy_prep_f32_alog_init_loader);
pub const graph_gdn_wy_prep_v6_bf16_f32_gate = makeWyPrepGraph("gdn_wy_prep_v6_bf16_f32_gate", &node_gdn_wy_prep_bf16_f32_gate_loader);
pub const graph_gdn_wy_prep_v6_bf16_init_f32_gate = makeWyPrepGraph("gdn_wy_prep_v6_bf16_init_f32_gate", &node_gdn_wy_prep_bf16_init_f32_gate_loader);
pub const graph_gdn_wy_prep_v6_f32_alog_f32_gate = makeWyPrepGraph("gdn_wy_prep_v6_f32_alog_f32_gate", &node_gdn_wy_prep_f32_alog_f32_gate_loader);
pub const graph_gdn_wy_prep_v6_f32_alog_init_f32_gate = makeWyPrepGraph("gdn_wy_prep_v6_f32_alog_init_f32_gate", &node_gdn_wy_prep_f32_alog_init_f32_gate_loader);

// ============================================================================
// 5. GdnWyStateOutV6Dv8Core (`tnx_gdn_wy_state_out_fused_v6_dv8_smem`, 5 variants)
// ============================================================================

const TILES_WY_SO = [_]c.TileShape{.{ .m = SUPPORTED_CHUNK_BT, .n = SUPPORTED_DV / SUPPORTED_DV_SPLIT, .k = SUPPORTED_DK }};

fn makeWyStateOutLoader(
    comptime id: []const u8,
    comptime sym: []const u8,
    comptime state_vt: c.ValueType,
    comptime has_ssm_init: bool,
) tree.KernelNode {
    const ops_no_init = [_]c.OperandDecl{
        roBuf("q", VT_BF16),
        roBuf("k", VT_BF16),
        roBuf("w", VT_BF16),
        roBuf("u", VT_BF16),
        roBuf("a", VT_BF16),
        roBuf("g_cum", VT_F32),
    };
    const ops_init = [_]c.OperandDecl{
        roBuf("q", VT_BF16),
        roBuf("k", VT_BF16),
        roBuf("w", VT_BF16),
        roBuf("u", VT_BF16),
        roBuf("a", VT_BF16),
        roBuf("g_cum", VT_F32),
        roBuf("state_in", state_vt),
    };
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_WY_SO,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = if (has_ssm_init) &ops_init else &ops_no_init,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = SUPPORTED_CHUNK_BT,
            .block_k = SUPPORTED_DK,
            .cpp_symbol = sym,
            .cpp_header = "gdn/gdn_wy_state_out_v6_dv8_core.qkh.hpp",
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

fn makeWyStateOutStore(
    comptime id: []const u8,
    comptime sym: []const u8,
    comptime state_vt: c.ValueType,
) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_WY_SO,
            .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                woBuf("y", VT_BF16),
                woBuf("state_out", state_vt),
            },
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = SUPPORTED_CHUNK_BT,
            .block_k = SUPPORTED_DK,
            .cpp_symbol = sym,
            .cpp_header = "gdn/gdn_wy_state_out_v6_dv8_core.qkh.hpp",
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

pub const node_gdn_wy_so_bf16_noinit_loader = makeWyStateOutLoader("gdn_wy_so_bf16_noinit_loader", "GdnWyStateOutBf16NoInitLoader", VT_BF16, false);
pub const node_gdn_wy_so_bf16_init_loader = makeWyStateOutLoader("gdn_wy_so_bf16_init_loader", "GdnWyStateOutBf16InitLoader", VT_BF16, true);
pub const node_gdn_wy_so_f32_noinit_loader = makeWyStateOutLoader("gdn_wy_so_f32_noinit_loader", "GdnWyStateOutF32NoInitLoader", VT_F32, false);
pub const node_gdn_wy_so_f32_init_loader = makeWyStateOutLoader("gdn_wy_so_f32_init_loader", "GdnWyStateOutF32InitLoader", VT_F32, true);

pub const node_gdn_wy_so_bf16_aligned_store = makeWyStateOutStore("gdn_wy_so_bf16_aligned_store", "GdnWyStateOutBf16AlignedStore", VT_BF16);
pub const node_gdn_wy_so_bf16_tail_store = makeWyStateOutStore("gdn_wy_so_bf16_tail_store", "GdnWyStateOutBf16TailStore", VT_BF16);
pub const node_gdn_wy_so_f32_aligned_store = makeWyStateOutStore("gdn_wy_so_f32_aligned_store", "GdnWyStateOutF32AlignedStore", VT_F32);
pub const node_gdn_wy_so_f32_tail_store = makeWyStateOutStore("gdn_wy_so_f32_tail_store", "GdnWyStateOutF32TailStore", VT_F32);

fn makeWyStateOutGraph(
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
                    .supported_tiles = &TILES_WY_SO,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        .{ .name = "n_chunks", .spec = .scalar_u32, .required = true },
                        .{ .name = "seq_len", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = SUPPORTED_CHUNK_BT,
                    .block_k = SUPPORTED_DK,
                    .cpp_symbol = "GdnWyStateOutV6Dv8Core",
                    .cpp_header = "gdn/gdn_wy_state_out_v6_dv8_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                WY_STATE_OUT_SMEM_BYTES,
                refStub("gdn_wy_state_out_v6_dv8_core"),
                METAL_ONLY_BACKEND,
                .{
                    .in = loader,
                    .store = store,
                },
                makeMapSlots(&TILES_WY_SO, VT_BF16, VT_BF16),
            ),
        },
    };
}

pub const graph_gdn_wy_state_out_v6_dv8_bf16_aligned = makeWyStateOutGraph(
    "gdn_wy_state_out_v6_dv8_bf16_aligned",
    &node_gdn_wy_so_bf16_noinit_loader,
    &node_gdn_wy_so_bf16_aligned_store,
);
pub const graph_gdn_wy_state_out_v6_dv8_bf16_aligned_init = makeWyStateOutGraph(
    "gdn_wy_state_out_v6_dv8_bf16_aligned_init",
    &node_gdn_wy_so_bf16_init_loader,
    &node_gdn_wy_so_bf16_aligned_store,
);
pub const graph_gdn_wy_state_out_v6_dv8_bf16_tail = makeWyStateOutGraph(
    "gdn_wy_state_out_v6_dv8_bf16_tail",
    &node_gdn_wy_so_bf16_noinit_loader,
    &node_gdn_wy_so_bf16_tail_store,
);
pub const graph_gdn_wy_state_out_v6_dv8_bf16_tail_init = makeWyStateOutGraph(
    "gdn_wy_state_out_v6_dv8_bf16_tail_init",
    &node_gdn_wy_so_bf16_init_loader,
    &node_gdn_wy_so_bf16_tail_store,
);
pub const graph_gdn_wy_state_out_v6_dv8_f32_aligned = makeWyStateOutGraph(
    "gdn_wy_state_out_v6_dv8_f32_aligned",
    &node_gdn_wy_so_f32_noinit_loader,
    &node_gdn_wy_so_f32_aligned_store,
);
pub const graph_gdn_wy_state_out_v6_dv8_f32_aligned_init = makeWyStateOutGraph(
    "gdn_wy_state_out_v6_dv8_f32_aligned_init",
    &node_gdn_wy_so_f32_init_loader,
    &node_gdn_wy_so_f32_aligned_store,
);
pub const graph_gdn_wy_state_out_v6_dv8_f32_tail = makeWyStateOutGraph(
    "gdn_wy_state_out_v6_dv8_f32_tail",
    &node_gdn_wy_so_f32_noinit_loader,
    &node_gdn_wy_so_f32_tail_store,
);
pub const graph_gdn_wy_state_out_v6_dv8_f32_tail_init = makeWyStateOutGraph(
    "gdn_wy_state_out_v6_dv8_f32_tail_init",
    &node_gdn_wy_so_f32_init_loader,
    &node_gdn_wy_so_f32_tail_store,
);

// ============================================================================
// 6. Runtime-Shape GDN Generic Core (`chunk_inplace`)
// ============================================================================

pub const node_gdn_chunk_inplace_loader: tree.KernelNode = tree.KernelNode.init(
    "gdn_chunk_inplace_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_REPLAY,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            roBuf("q_in", VT_BF16),
            roBuf("k_in", VT_BF16),
            roBuf("v_in", VT_BF16),
            roBuf("g_in", VT_F32),
            roBuf("beta_in", VT_F32),
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = SUPPORTED_DK,
        .cpp_symbol = "GdnChunkInplaceLoader",
        .cpp_header = "gdn/gdn_chunk_inplace_core.qkh.hpp",
    },
    refStub("gdn_chunk_inplace_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_gdn_chunk_inplace_store: tree.KernelNode = tree.KernelNode.init(
    "gdn_chunk_inplace_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_REPLAY,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            rwBuf("state_io", VT_F32),
            woBuf("y_out", VT_BF16),
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = SUPPORTED_DK,
        .cpp_symbol = "GdnChunkInplaceStore",
        .cpp_header = "gdn/gdn_chunk_inplace_core.qkh.hpp",
    },
    refStub("gdn_chunk_inplace_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_gdn_chunk_inplace_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "gdn_chunk_inplace_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_REPLAY,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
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
                .block_k = SUPPORTED_DK,
                .cpp_symbol = "GdnChunkInplaceCore",
                .cpp_header = "gdn/gdn_chunk_inplace_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            0,
            refStub("gdn_chunk_inplace_core"),
            METAL_ONLY_BACKEND,
            .{
                .in = &node_gdn_chunk_inplace_loader,
                .store = &node_gdn_chunk_inplace_store,
            },
            makeMapSlots(&TILES_REPLAY, VT_BF16, VT_BF16),
        ),
    },
};

// ============================================================================
// Registered GDN graph table + ABI params structs
// ============================================================================

// ── oQ4e Single-Dispatch GDN Decode/Verify Step (`GdnOq4eDecodeStepCore`, S=1..16, F32 state) ──

const OQ4E_STEP_TILES = [_]c.TileShape{
    .{ .m = 1, .n = SUPPORTED_DV, .k = SUPPORTED_DK },
};

const OQ4E_STEP_HDR = "gdn/gdn_oq4e_decode_step_core.qkh.hpp";

fn makeOq4eStepLoader(comptime id: []const u8, comptime sym: []const u8) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &OQ4E_STEP_TILES,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                .{ .name = "qkv", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
                .{ .name = "z_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
                .{ .name = "b_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
                .{ .name = "a_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
                .{ .name = "conv_state", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
                .{ .name = "conv_w", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .col } }, .required = true },
                .{ .name = "a_log", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .col } }, .required = true },
                .{ .name = "dt_bias", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .col } }, .required = true },
                .{ .name = "state_in", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                .{ .name = "norm_w", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .col } }, .required = true },
            },
            .needs_context = .{
                .row_idx = false,
                .col_idx = true,
                .k_idx = false,
                .batch_idx = false,
                .group_idx = false,
                .lane_idx = false,
                .warp_idx = false,
                .row_len = false,
                .head_idx = false,
            },
            .load_schedule = .default,
            .block_m = 1,
            .block_k = SUPPORTED_DK,
            .cpp_symbol = sym,
            .cpp_header = OQ4E_STEP_HDR,
        },
        refStub(sym),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

const node_gdn_oq4e_step_s1_loader = makeOq4eStepLoader("gdn_oq4e_step_s1_loader", "GdnOq4eStepS1Loader");
const node_gdn_oq4e_step_s4_loader = makeOq4eStepLoader("gdn_oq4e_step_s4_loader", "GdnOq4eStepS4Loader");
const node_gdn_oq4e_step_s16_loader = makeOq4eStepLoader("gdn_oq4e_step_s16_loader", "GdnOq4eStepS16Loader");

const node_gdn_oq4e_step_store = tree.KernelNode.init(
    "gdn_oq4e_step_f32_state_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &OQ4E_STEP_TILES,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "conv_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "state_out", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = .{
            .row_idx = false,
            .col_idx = true,
            .k_idx = false,
            .batch_idx = false,
            .group_idx = false,
            .lane_idx = false,
            .warp_idx = false,
            .row_len = false,
            .head_idx = false,
        },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = SUPPORTED_DK,
        .cpp_symbol = "GdnOq4eStepF32StateStore",
        .cpp_header = OQ4E_STEP_HDR,
    },
    refStub("GdnOq4eStepF32StateStore"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

fn makeOq4eStepGraph(comptime id: []const u8, comptime loader: *const tree.KernelNode, comptime smem_bytes: u32) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &OQ4E_STEP_TILES,
                    .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        .{ .name = "s_steps", .spec = .scalar_u32, .required = true },
                        .{ .name = "q_scale", .spec = .scalar_f32, .required = true },
                        .{ .name = "eps", .spec = .scalar_f32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = SUPPORTED_DK,
                    .cpp_symbol = "GdnOq4eDecodeStepCore",
                    .cpp_header = OQ4E_STEP_HDR,
                },
                ROOT_OPERAND_CONSTRAINTS,
                smem_bytes,
                refStub("GdnOq4eDecodeStepCore"),
                METAL_ONLY_BACKEND,
                .{ .in = loader, .store = &node_gdn_oq4e_step_store },
                makeMapSlots(&OQ4E_STEP_TILES, VT_BF16, VT_BF16),
            ),
        },
    };
}

pub const graph_gdn_oq4e_decode_step_s1_f32 = makeOq4eStepGraph("gdn_oq4e_decode_step_s1_f32", &node_gdn_oq4e_step_s1_loader, OQ4E_STEP_S1_SMEM_BYTES);
pub const graph_gdn_oq4e_decode_step_s4_f32 = makeOq4eStepGraph("gdn_oq4e_decode_step_s4_f32", &node_gdn_oq4e_step_s4_loader, OQ4E_STEP_S4_SMEM_BYTES);
pub const graph_gdn_oq4e_decode_step_s16_f32 = makeOq4eStepGraph("gdn_oq4e_decode_step_s16_f32", &node_gdn_oq4e_step_s16_loader, OQ4E_STEP_S16_SMEM_BYTES);

pub const Oq4eDecodeStepParams = params.HostParamsType(graph_gdn_oq4e_decode_step_s1_f32.single);

pub const unified = @import("unified_graphs.zig");
pub const pool = @import("pool_graphs.zig");
pub const lazy_verify = @import("lazy_verify_graphs.zig");

const LEGACY_GRAPHS = [_]GraphEntry{
    .{ .graph = graph_gdn_decode_replay_bf16 },
    .{ .graph = graph_gdn_rot_and_ab_2048_32_bf16 },
    .{ .graph = graph_gdn_rot_and_ab_parity_2048_32_bf16 },
    .{ .graph = graph_gdn_ab_only_parity_2048_32_bf16 },
    .{ .graph = graph_gdn_wy_prep_v6_bf16 },
    .{ .graph = graph_gdn_wy_prep_v6_bf16_init },
    .{ .graph = graph_gdn_wy_prep_v6_f32_alog },
    .{ .graph = graph_gdn_wy_prep_v6_f32_alog_init },
    .{ .graph = graph_gdn_wy_prep_v6_bf16_f32_gate },
    .{ .graph = graph_gdn_wy_prep_v6_bf16_init_f32_gate },
    .{ .graph = graph_gdn_wy_prep_v6_f32_alog_f32_gate },
    .{ .graph = graph_gdn_wy_prep_v6_f32_alog_init_f32_gate },
    .{ .graph = graph_gdn_wy_state_out_v6_dv8_bf16_aligned },
    .{ .graph = graph_gdn_wy_state_out_v6_dv8_bf16_aligned_init },
    .{ .graph = graph_gdn_wy_state_out_v6_dv8_bf16_tail },
    .{ .graph = graph_gdn_wy_state_out_v6_dv8_bf16_tail_init },
    .{ .graph = graph_gdn_wy_state_out_v6_dv8_f32_aligned },
    .{ .graph = graph_gdn_wy_state_out_v6_dv8_f32_aligned_init },
    .{ .graph = graph_gdn_wy_state_out_v6_dv8_f32_tail },
    .{ .graph = graph_gdn_wy_state_out_v6_dv8_f32_tail_init },
    .{ .graph = graph_gdn_oq4e_decode_step_s1_f32 },
    .{ .graph = graph_gdn_oq4e_decode_step_s4_f32 },
    .{ .graph = graph_gdn_oq4e_decode_step_s16_f32 },
    .{ .graph = graph_gdn_chunk_inplace_bf16, .unserved_math_mode = "fast" },
};

pub const GRAPHS = LEGACY_GRAPHS ++ blk: {
    var ext: [unified.GRAPHS.len + pool.GRAPHS.len + lazy_verify.GRAPHS.len]GraphEntry = undefined;
    for (unified.GRAPHS, 0..) |e, i| {
        ext[i] = .{
            .graph = e.graph,
            .served_pipeline_prefix = e.served_pipeline_prefix,
            .unserved_math_mode = e.unserved_math_mode,
        };
    }
    for (pool.GRAPHS, 0..) |e, i| {
        ext[unified.GRAPHS.len + i] = .{
            .graph = e.graph,
            .served_pipeline_prefix = e.served_pipeline_prefix,
            .unserved_math_mode = e.unserved_math_mode,
        };
    }
    for (lazy_verify.GRAPHS, 0..) |e, i| {
        ext[unified.GRAPHS.len + pool.GRAPHS.len + i] = .{
            .graph = e.graph,
            .served_pipeline_prefix = e.served_pipeline_prefix,
            .unserved_math_mode = e.unserved_math_mode,
        };
    }
    break :blk ext;
};

pub const RotAndAbParams = params.HostParamsType(graph_gdn_rot_and_ab_2048_32_bf16.single);

pub const WyPrepParams = params.HostParamsType(graph_gdn_wy_prep_v6_bf16.single);

pub const GdnChunkParams = params.HostParamsType(graph_gdn_chunk_inplace_bf16.single);

pub const WyStateOutParams = params.HostParamsType(graph_gdn_wy_state_out_v6_dv8_bf16_aligned.single);

comptime {
    @setEvalBranchQuota(1_000_000);
    for (GRAPHS) |entry| {
        const root = entry.graph.single;
        const abi = params.deriveRootAbiLayout(root, .metal);
        const rid = root.id();
        if (std.mem.eql(u8, rid, "gdn_decode_replay_bf16")) {
            if (abi.hasParamsBinding()) {
                @compileError("gdn_decode_replay_bf16 must elide QS_PARAM binding (zero scalar params)");
            }
            continue;
        }
        const expected_size: usize = if (std.mem.startsWith(u8, rid, "gdn_wy_state_out_"))
            @sizeOf(WyStateOutParams)
        else if (std.mem.eql(u8, rid, "gdn_chunk_inplace_bf16"))
            @sizeOf(GdnChunkParams)
        else if (std.mem.startsWith(u8, rid, "gdn_oq4e_decode_step_"))
            @sizeOf(Oq4eDecodeStepParams)
        else if (std.mem.eql(u8, rid, "gdn_norm_gate_unified_bf16"))
            @sizeOf(unified.NormGateUnifiedBf16Params)
        else if (std.mem.eql(u8, rid, "gdn_norm_gate_unified_fwht256_rot_bf16"))
            @sizeOf(unified.NormGateUnifiedRotParams)
        else if (std.mem.startsWith(u8, rid, "gdn_norm_gate_unified_fwht256_quant_"))
            @sizeOf(unified.NormGateUnifiedQuantParams)
        else if (std.mem.startsWith(u8, rid, "gdn_step_split4_dec_"))
            @sizeOf(unified.StepSplit4DecParams)
        else if (std.mem.startsWith(u8, rid, "gdn_step_split4_ver_"))
            @sizeOf(unified.StepSplit4VerParams)
        else if (std.mem.eql(u8, rid, "gdn_decode_1disp_tl1_fwht256_rot_bf16"))
            @sizeOf(unified.Decode1DispTl1Params)
        else if (std.mem.startsWith(u8, rid, "gdn_decode_replay_pool_"))
            @sizeOf(pool.DecodeReplayPoolParams)
        else if (std.mem.eql(u8, rid, "gdn_decode_1disp_tl1_pool_fwht256_rot_bf16"))
            @sizeOf(pool.Decode1DispPoolRotParams)
        else if (std.mem.eql(u8, rid, "gdn_decode_1disp_tl1_pool_fwht256_quant_bf16"))
            @sizeOf(pool.Decode1DispPoolQuantParams)
        else if (std.mem.startsWith(u8, rid, "gdn_lazy_verify_pool_") and std.mem.endsWith(u8, rid, "_rot_bf16"))
            @sizeOf(lazy_verify.LazyVerifyPoolRotParams)
        else if (std.mem.startsWith(u8, rid, "gdn_lazy_verify_pool_") and std.mem.endsWith(u8, rid, "_quant_bf16"))
            @sizeOf(lazy_verify.LazyVerifyPoolQuantParams)
        else
            @sizeOf(u32);
        if (abi.params_size != expected_size) {
            @compileError("GDN Params ABI size mismatch for " ++ rid);
        }
    }
}
