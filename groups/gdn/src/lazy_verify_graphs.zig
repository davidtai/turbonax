// SPDX-License-Identifier: Apache-2.0
//! Pooled Multi-Request GatedDeltaNet (GDN) Lazy-Commit Verify KGDAG Graphs (PR 2).
//!
//! Single-owner graph definitions extending `GdnDecode1DispCore` with `EPI_MODE == 11`
//! 1-dispatch pooled verify + lazy commit inside (`Grid = (1, 16, B)`, `TG = (32, 8, 1)`,
//! `DV_SLICE = 4`, `sl + 1` state prefetch, SMEM-staged `prev_k/g/b`, `0` new cores,
//! `0 B` AIR diff on solo `M = 1` and PR 1 shaders):
//!   1. `gdn_lazy_verify_pool_tl4_fwht256_rot_bf16`   (`TL <= 4`, BF16 `x_rot`, `M_ver <= 16`)
//!   2. `gdn_lazy_verify_pool_tl4_fwht256_quant_bf16` (`TL <= 4`, NaN-safe INT8 `xq`/`xs`, `M_ver >= 17`)
//!   3. `gdn_lazy_verify_pool_tl8_fwht256_rot_bf16`   (`TL <= 8`, BF16 `x_rot`, `M_ver <= 16`)
//!   4. `gdn_lazy_verify_pool_tl8_fwht256_quant_bf16` (`TL <= 8`, NaN-safe INT8 `xq`/`xs`, `M_ver >= 17`)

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
pub const SUPPORTED_K_DIM: u32 = 2048;

// Exact `GdnDecode1DispCore::LazyVerifySmem<kTl>` byte counts (16-byte aligned).
pub const LAZY_VERIFY_TL4_SMEM_BYTES: u32 = 4 * 128 * 2 + 4 * 128 * 2 + 4 * 256 * 2 + 4 * 8 + 4 * 8 + 4 * 128 * 2 + 4 * 8 + 4 * 8; // 5248
pub const LAZY_VERIFY_TL8_SMEM_BYTES: u32 = 8 * 128 * 2 + 8 * 128 * 2 + 8 * 256 * 2 + 8 * 8 + 8 * 8 + 4 * 128 * 2 + 4 * 8 + 4 * 8; // 9408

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
    .max_buffers = 28,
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

pub const LAZY_VERIFY_FLAG_INPLACE: u32 = 1;
pub const LAZY_VERIFY_FLAG_LINEAR_PREV_PATH: u32 = 2;

const D1D_HDR = "gdn/gdn_decode_1disp_core.qkh.hpp";
const TILES_LV = [_]c.TileShape{.{ .m = 1, .n = SUPPORTED_DK, .k = SUPPORTED_DK }};

const LV_LOADER_OPERANDS = [_]c.OperandDecl{
    roBuf("qkv", VT_BF16),
    roBuf("x_in", VT_BF16),
    roBuf("w_ab", VT_BF16),
    roBuf("state_in", VT_BF16),
    roBuf("prev_pk", VT_BF16),
    roBuf("prev_pv", VT_BF16),
    roBuf("prev_pg", VT_F32),
    roBuf("prev_conv_in", VT_BF16),
    roBuf("prev_acc", VT_I32),
    roBuf("prev_path", VT_I32),
    roBuf("conv_w", VT_BF16),
    roBuf("a_log", VT_BF16),
    roBuf("dt_bias", VT_BF16),
    roBuf("q_scale", VT_BF16),
    roBuf("k_scale", VT_BF16),
    roBuf("z_buf", VT_BF16),
    roBuf("norm_w", VT_BF16),
    roBuf("req_table", VT_U32),
};

fn makeLazyVerifyLoaderNode(comptime name: []const u8, comptime cpp_sym: []const u8) tree.KernelNode {
    return tree.KernelNode.init(
        name,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_LV,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &LV_LOADER_OPERANDS,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = SUPPORTED_DK,
            .cpp_symbol = cpp_sym,
            .cpp_header = D1D_HDR,
        },
        refStub(name),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

pub const node_gdn_lazy_verify_tl4_loader = makeLazyVerifyLoaderNode("gdn_lazy_verify_tl4_loader", "GdnLazyVerifyPoolTl4Loader");
pub const node_gdn_lazy_verify_tl8_loader = makeLazyVerifyLoaderNode("gdn_lazy_verify_tl8_loader", "GdnLazyVerifyPoolTl8Loader");

pub const node_gdn_lazy_verify_rot_store: tree.KernelNode = tree.KernelNode.init(
    "gdn_lazy_verify_rot_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_LV,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            woBuf("state_out", VT_BF16),
            woBuf("cur_pk", VT_BF16),
            woBuf("cur_pv", VT_BF16),
            woBuf("cur_pg", VT_F32),
            woBuf("cur_conv_in", VT_BF16),
            woBuf("x_rot", VT_BF16),
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = SUPPORTED_DK,
        .cpp_symbol = "GdnDecode1DispPoolRotStore",
        .cpp_header = D1D_HDR,
    },
    refStub("gdn_lazy_verify_rot_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_gdn_lazy_verify_quant_store: tree.KernelNode = tree.KernelNode.init(
    "gdn_lazy_verify_quant_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_LV,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            woBuf("state_out", VT_BF16),
            woBuf("cur_pk", VT_BF16),
            woBuf("cur_pv", VT_BF16),
            woBuf("cur_pg", VT_F32),
            woBuf("cur_conv_in", VT_BF16),
            woBuf("xq", VT_I8),
            woBuf("xs", VT_F32),
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = SUPPORTED_DK,
        .cpp_symbol = "GdnDecode1DispPoolQuantI8Store",
        .cpp_header = D1D_HDR,
    },
    refStub("gdn_lazy_verify_quant_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const LV_ROT_FN_CONSTS = [_][]const u8{
    "k_dim",
    "qs_stride",
    "z_off",
    "z_stride",
    "eps_bits",
};

const LV_QUANT_FN_CONSTS = [_][]const u8{
    "k_dim",
    "qs_stride",
    "z_off",
    "z_stride",
    "eps_bits",
    "floor_s_bits",
};

fn makeLazyVerifyRotGraph(
    comptime id: []const u8,
    comptime loader: *const tree.KernelNode,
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
                    .supported_tiles = &TILES_LV,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        .{ .name = "m_tot", .spec = .scalar_u32, .required = true },
                        .{ .name = "prev_tl_cap", .spec = .scalar_u32, .required = true },
                        .{ .name = "flags", .spec = .scalar_u32, .required = true },
                        .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
                        .{ .name = "qs_stride", .spec = .scalar_u32, .required = true },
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
                smem_bytes,
                refStub("gdn_decode_1disp_core"),
                METAL_ONLY_BACKEND,
                .{
                    .in = loader,
                    .store = &node_gdn_lazy_verify_rot_store,
                },
                makeMapSlots(&TILES_LV, VT_BF16, VT_BF16),
            ).withFnConstParams(&LV_ROT_FN_CONSTS),
        },
    };
}

fn makeLazyVerifyQuantGraph(
    comptime id: []const u8,
    comptime loader: *const tree.KernelNode,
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
                    .supported_tiles = &TILES_LV,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        .{ .name = "m_tot", .spec = .scalar_u32, .required = true },
                        .{ .name = "prev_tl_cap", .spec = .scalar_u32, .required = true },
                        .{ .name = "flags", .spec = .scalar_u32, .required = true },
                        .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
                        .{ .name = "qs_stride", .spec = .scalar_u32, .required = true },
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
                smem_bytes,
                refStub("gdn_decode_1disp_core"),
                METAL_ONLY_BACKEND,
                .{
                    .in = loader,
                    .store = &node_gdn_lazy_verify_quant_store,
                },
                makeMapSlots(&TILES_LV, VT_BF16, VT_I8),
            ).withFnConstParams(&LV_QUANT_FN_CONSTS),
        },
    };
}

pub const graph_gdn_lazy_verify_pool_tl4_fwht256_rot_bf16 =
    makeLazyVerifyRotGraph("gdn_lazy_verify_pool_tl4_fwht256_rot_bf16", &node_gdn_lazy_verify_tl4_loader, LAZY_VERIFY_TL4_SMEM_BYTES);
pub const graph_gdn_lazy_verify_pool_tl4_fwht256_quant_bf16 =
    makeLazyVerifyQuantGraph("gdn_lazy_verify_pool_tl4_fwht256_quant_bf16", &node_gdn_lazy_verify_tl4_loader, LAZY_VERIFY_TL4_SMEM_BYTES);
pub const graph_gdn_lazy_verify_pool_tl8_fwht256_rot_bf16 =
    makeLazyVerifyRotGraph("gdn_lazy_verify_pool_tl8_fwht256_rot_bf16", &node_gdn_lazy_verify_tl8_loader, LAZY_VERIFY_TL8_SMEM_BYTES);
pub const graph_gdn_lazy_verify_pool_tl8_fwht256_quant_bf16 =
    makeLazyVerifyQuantGraph("gdn_lazy_verify_pool_tl8_fwht256_quant_bf16", &node_gdn_lazy_verify_tl8_loader, LAZY_VERIFY_TL8_SMEM_BYTES);

pub const GRAPHS = [_]GraphEntry{
    .{ .graph = graph_gdn_lazy_verify_pool_tl4_fwht256_rot_bf16 },
    .{ .graph = graph_gdn_lazy_verify_pool_tl4_fwht256_quant_bf16 },
    .{ .graph = graph_gdn_lazy_verify_pool_tl8_fwht256_rot_bf16 },
    .{ .graph = graph_gdn_lazy_verify_pool_tl8_fwht256_quant_bf16 },
};

pub const LazyVerifyPoolRotParams = params.HostParamsType(graph_gdn_lazy_verify_pool_tl4_fwht256_rot_bf16.single);
pub const LazyVerifyPoolQuantParams = params.HostParamsType(graph_gdn_lazy_verify_pool_tl4_fwht256_quant_bf16.single);

comptime {
    if (@sizeOf(LazyVerifyPoolRotParams) != @sizeOf(params.HostParamsType(graph_gdn_lazy_verify_pool_tl8_fwht256_rot_bf16.single))) {
        @compileError("TL4 and TL8 LazyVerifyPoolRotParams must have identical ABI size");
    }
    if (@sizeOf(LazyVerifyPoolQuantParams) != @sizeOf(params.HostParamsType(graph_gdn_lazy_verify_pool_tl8_fwht256_quant_bf16.single))) {
        @compileError("TL4 and TL8 LazyVerifyPoolQuantParams must have identical ABI size");
    }
}
