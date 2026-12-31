// SPDX-License-Identifier: Apache-2.0
//! Pooled Multi-Request GatedDeltaNet (GDN) KGDAG Graphs (PR 1: Commit + Plain Decode).
//!
//! Single-owner graph definitions extending `main`'s existing served cores (`GdnDecodeReplayCore`
//! and `GdnDecode1DispCore`) with `groups/common/request_table.qkh.hpp` pool-block loaders/stores
//! (`B = 1..256`, `P = 1..256`, `0` new cores, `0 B` AIR diff on solo `M = 1` shaders):
//!   1. `gdn_decode_replay_pool_bf16`               (`GdnDecodeReplayCore`, BF16 `pk`/`pv`, 1 PSO `tl_cap = 1..16`)
//!   2. `gdn_decode_replay_pool_f32_bf16`           (`GdnDecodeReplayCore`, F32 `pk`/`pv`, 1 PSO `tl_cap = 1..16`)
//!   3. `gdn_decode_1disp_tl1_pool_fwht256_rot_bf16`   (`GdnDecode1DispCore`, BF16 `x_rot`, `M <= 16` / general)
//!   4. `gdn_decode_1disp_tl1_pool_fwht256_quant_bf16` (`GdnDecode1DispCore`, NaN-safe INT8 `xq`/`xs`, `M >= 17`)

const std = @import("std");
const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;
const unified = @import("unified_graphs.zig");

pub const SUPPORTED_HK: u32 = unified.SUPPORTED_HK; // 16
pub const SUPPORTED_HV: u32 = unified.SUPPORTED_HV; // 32
pub const SUPPORTED_DK: u32 = unified.SUPPORTED_DK; // 128
pub const SUPPORTED_DV: u32 = unified.SUPPORTED_DV; // 128
pub const SUPPORTED_CONV_DIM: u32 = unified.SUPPORTED_CONV_DIM; // 8192
pub const DECODE_1DISP_TL1_SMEM_BYTES: u32 = unified.DECODE_1DISP_TL1_SMEM_BYTES; // 1040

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
// 1. Pooled Batched Commit on `GdnDecodeReplayCore` (`EPI_MODE == 14` launch form)
// ============================================================================

pub const REPLAY_FLAG_INPLACE_STATE: u32 = 1;
pub const REPLAY_FLAG_LINEAR_PATH: u32 = 2;

const REPLAY_HDR = "gdn/gdn_decode_replay_core.qkh.hpp";
const TILES_REPLAY = [_]c.TileShape{.{ .m = 1, .n = SUPPORTED_DK, .k = SUPPORTED_DK }};

fn makeReplayPoolLoader(comptime id: []const u8, comptime sym: []const u8, comptime pk_vt: c.ValueType) tree.KernelNode {
    return tree.KernelNode.init(
        id,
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
                roBuf("pk", pk_vt),
                roBuf("pv", pk_vt),
                roBuf("pg", VT_F32),
                roBuf("conv_in", VT_BF16),
                roBuf("req_table", VT_U32),
                roBuf("acc_lens", VT_I32),
                roBuf("path", VT_I32),
            },
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = SUPPORTED_DK,
            .cpp_symbol = sym,
            .cpp_header = REPLAY_HDR,
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

pub const node_gdn_replay_pool_bf16_loader =
    makeReplayPoolLoader("gdn_replay_pool_bf16_loader", "GdnReplayPoolBf16Loader", VT_BF16);
pub const node_gdn_replay_pool_f32_loader =
    makeReplayPoolLoader("gdn_replay_pool_f32_loader", "GdnReplayPoolF32Loader", VT_F32);

pub const node_gdn_replay_pool_store: tree.KernelNode = tree.KernelNode.init(
    "gdn_replay_pool_store",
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
        .cpp_symbol = "GdnReplayPoolStore",
        .cpp_header = REPLAY_HDR,
    },
    refStub("gdn_replay_pool_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

fn makeReplayPoolGraph(comptime id: []const u8, comptime loader: *const tree.KernelNode) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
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
                        .{ .name = "tl_cap", .spec = .scalar_u32, .required = true },
                        .{ .name = "flags", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = SUPPORTED_DK,
                    .cpp_symbol = "GdnDecodeReplayCore",
                    .cpp_header = REPLAY_HDR,
                },
                ROOT_OPERAND_CONSTRAINTS,
                0,
                refStub("gdn_decode_replay_core"),
                METAL_ONLY_BACKEND,
                .{
                    .in = loader,
                    .store = &node_gdn_replay_pool_store,
                },
                makeMapSlots(&TILES_REPLAY, VT_BF16, VT_BF16),
            ),
        },
    };
}

pub const graph_gdn_decode_replay_pool_bf16 =
    makeReplayPoolGraph("gdn_decode_replay_pool_bf16", &node_gdn_replay_pool_bf16_loader);
pub const graph_gdn_decode_replay_pool_f32_bf16 =
    makeReplayPoolGraph("gdn_decode_replay_pool_f32_bf16", &node_gdn_replay_pool_f32_loader);

// ============================================================================
// 2. Pooled Batched Plain Decode on `GdnDecode1DispCore` (BF16 Rot & INT8 Quant)
// ============================================================================

const D1D_HDR = "gdn/gdn_decode_1disp_core.qkh.hpp";
const TILES_D1D = [_]c.TileShape{.{ .m = 1, .n = SUPPORTED_DK, .k = SUPPORTED_DK }};

pub const node_gdn_d1d_pool_loader: tree.KernelNode = tree.KernelNode.init(
    "gdn_d1d_pool_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_D1D,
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
            roBuf("req_table", VT_U32),
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = SUPPORTED_DK,
        .cpp_symbol = "GdnDecode1DispPoolLoader",
        .cpp_header = D1D_HDR,
    },
    refStub("gdn_d1d_pool_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_gdn_d1d_pool_rot_store: tree.KernelNode = tree.KernelNode.init(
    "gdn_d1d_pool_rot_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_D1D,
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
        .cpp_symbol = "GdnDecode1DispPoolRotStore",
        .cpp_header = D1D_HDR,
    },
    refStub("gdn_d1d_pool_rot_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_gdn_d1d_pool_quant_store: tree.KernelNode = tree.KernelNode.init(
    "gdn_d1d_pool_quant_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_D1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            woBuf("xq", VT_I8),
            woBuf("xs", VT_F32),
            woBuf("conv_out", VT_BF16),
            woBuf("state_out", VT_BF16),
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = SUPPORTED_DK,
        .cpp_symbol = "GdnDecode1DispPoolQuantI8Store",
        .cpp_header = D1D_HDR,
    },
    refStub("gdn_d1d_pool_quant_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const D1D_POOL_ROT_FN_CONSTS = [_][]const u8{
    "qs_stride",
    "ab_stride",
    "a_off",
    "b_off",
    "z_off",
    "z_stride",
    "eps_bits",
};

const D1D_POOL_QUANT_FN_CONSTS = [_][]const u8{
    "qs_stride",
    "ab_stride",
    "a_off",
    "b_off",
    "z_off",
    "z_stride",
    "eps_bits",
    "floor_s_bits",
};

pub const graph_gdn_decode_1disp_tl1_pool_fwht256_rot_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "gdn_decode_1disp_tl1_pool_fwht256_rot_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_D1D,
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
                .in = &node_gdn_d1d_pool_loader,
                .store = &node_gdn_d1d_pool_rot_store,
            },
            makeMapSlots(&TILES_D1D, VT_BF16, VT_BF16),
        ).withFnConstParams(&D1D_POOL_ROT_FN_CONSTS),
    },
};

pub const graph_gdn_decode_1disp_tl1_pool_fwht256_quant_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "gdn_decode_1disp_tl1_pool_fwht256_quant_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_D1D,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "m_tot", .spec = .scalar_u32, .required = true },
                    .{ .name = "qs_stride", .spec = .scalar_u32, .required = true },
                    .{ .name = "ab_stride", .spec = .scalar_u32, .required = true },
                    .{ .name = "a_off", .spec = .scalar_u32, .required = true },
                    .{ .name = "b_off", .spec = .scalar_u32, .required = true },
                    .{ .name = "z_off", .spec = .scalar_u32, .required = true },
                    .{ .name = "z_stride", .spec = .scalar_u32, .required = true },
                    .{ .name = "eps_bits", .spec = .scalar_u32, .required = true },
                    .{ .name = "floor_s_bits", .spec = .scalar_u32, .required = true },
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
                .in = &node_gdn_d1d_pool_loader,
                .store = &node_gdn_d1d_pool_quant_store,
            },
            makeMapSlots(&TILES_D1D, VT_BF16, VT_I8),
        ).withFnConstParams(&D1D_POOL_QUANT_FN_CONSTS),
    },
};

// ============================================================================
// Registered Pooled GDN Graph Table (4 graphs) + ABI Params Types
// ============================================================================

pub const GRAPHS = [_]GraphEntry{
    .{ .graph = graph_gdn_decode_replay_pool_bf16 },
    .{ .graph = graph_gdn_decode_replay_pool_f32_bf16 },
    .{ .graph = graph_gdn_decode_1disp_tl1_pool_fwht256_rot_bf16 },
    .{ .graph = graph_gdn_decode_1disp_tl1_pool_fwht256_quant_bf16 },
};

pub const DecodeReplayPoolParams = params.HostParamsType(graph_gdn_decode_replay_pool_bf16.single);
pub const Decode1DispPoolRotParams = params.HostParamsType(graph_gdn_decode_1disp_tl1_pool_fwht256_rot_bf16.single);
pub const Decode1DispPoolQuantParams = params.HostParamsType(graph_gdn_decode_1disp_tl1_pool_fwht256_quant_bf16.single);

comptime {
    @setEvalBranchQuota(500_000);
    for (GRAPHS) |entry| {
        const root = entry.graph.single;
        const abi = params.deriveRootAbiLayout(root, .metal);
        const rid = root.id();
        const expected_size: usize = if (std.mem.startsWith(u8, rid, "gdn_decode_replay_pool_"))
            @sizeOf(DecodeReplayPoolParams)
        else if (std.mem.eql(u8, rid, "gdn_decode_1disp_tl1_pool_fwht256_rot_bf16"))
            @sizeOf(Decode1DispPoolRotParams)
        else if (std.mem.eql(u8, rid, "gdn_decode_1disp_tl1_pool_fwht256_quant_bf16"))
            @sizeOf(Decode1DispPoolQuantParams)
        else
            @compileError("unexpected pooled GDN graph id: " ++ rid);
        if (abi.params_size != expected_size) {
            @compileError("Pooled GDN Params ABI size mismatch for " ++ rid);
        }
    }
}
