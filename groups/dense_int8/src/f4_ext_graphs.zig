// SPDX-License-Identifier: Apache-2.0
//! Live-caller F4-B KGDAG graph registrations (32 graphs):
//!   - 18 `DenseInt8FoldExtCore` (`WROW=0, FB=256`, 14 plain/split + 4 `FinalDn`: `64x32`, `64x64`, `64x128`, `128x64`)
//!   - 12 `DenseInt8NarrowExtCore` (9 single-input + 3 Multi3, `bf16`, `BM in {16,32,64}`, `BN in {32,64,128}`, `NSG in {2,4}`)
//!   - 2  `DenseInt8NarrowFusedCore` (`MAX_M=8` [12,288 B SMEM] & `MAX_M=16` [17,664 B SMEM], `16x64_sg4`, `bf16 -> bf16`)

const std = @import("std");
const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;
const graphs = @import("graphs.zig");

const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };
const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_I8: c.ValueType = .{ .dtype = .int8 };
const VT_I32: c.ValueType = .{ .dtype = .int32 };
const VT_U32: c.ValueType = .{ .dtype = .uint32 };

const EXT_DTYPES = [_]c.DType{ .float32, .bfloat16, .int8, .int32, .uint32 };
const EXT_QUANTS = [_]c.QuantFormat{.bf16};

const EXT_CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = .{ .dtypes = &EXT_DTYPES, .quants = &EXT_QUANTS },
    .allowed_addr_spaces = .{ .device_global = true, .constant = true, .threadgroup = false },
    .allowed_index_domains = .{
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
    },
    .max_buffers = 12,
};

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
    .row_len = true,
    .head_idx = false,
};

const TILES_DENSE = [_]c.TileShape{.{ .m = 1, .n = graphs.FB_BLOCK, .k = graphs.FB_BLOCK }};

const HDR_FOLD_EXT = "dense_int8/dense_int8_fold_ext_core.qkh.hpp";
const HDR_NARROW_EXT = "dense_int8/dense_int8_narrow_ext_core.qkh.hpp";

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

fn scalarU32(comptime name: []const u8) c.OperandDecl {
    return .{ .name = name, .spec = .scalar_u32, .required = true };
}

fn refStub(comptime tag: []const u8) tree.CpuRefFn {
    return struct {
        fn run(ctx: *tree.CpuRefContext) anyerror!void {
            try ctx.record(tag);
        }
    }.run;
}

fn makeSlots(comptime in_vt: c.ValueType, comptime out_vt: c.ValueType) tree.MapSlotContracts {
    return .{
        .in = .{
            .accepted_granularity = .row_segment,
            .accepted_tiles = &TILES_DENSE,
            .accepted_type_pairs = &.{.{ .in = in_vt, .out = VT_F32 }},
            .accepted_width_ratio = RATIO_1_1,
            .accepted_transforms = c.TransformSet.only_none,
            .available_context = FULL_CONTEXT,
            .operand_constraints = EXT_CONSTRAINTS,
            .supports_load_before_prologue = false,
        },
        .store = .{
            .accepted_granularity = .row_segment,
            .accepted_tiles = &TILES_DENSE,
            .accepted_type_pairs = &.{.{ .in = VT_F32, .out = out_vt }},
            .accepted_width_ratio = RATIO_1_1,
            .accepted_transforms = c.TransformSet.only_none,
            .available_context = ROW_COL_CONTEXT,
            .operand_constraints = EXT_CONSTRAINTS,
            .supports_load_before_prologue = false,
        },
    };
}

fn makeLoader(
    comptime id: []const u8,
    comptime cpp_sym: []const u8,
    comptime hdr: []const u8,
    comptime in_vt: c.ValueType,
    comptime ops: []const c.OperandDecl,
) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_DENSE,
            .type_pairs = &.{.{ .in = in_vt, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = ops,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = graphs.FB_BLOCK,
            .cpp_symbol = cpp_sym,
            .cpp_header = hdr,
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

fn makeStore(
    comptime id: []const u8,
    comptime cpp_sym: []const u8,
    comptime hdr: []const u8,
    comptime out_vt: c.ValueType,
    comptime ops: []const c.OperandDecl,
) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_DENSE,
            .type_pairs = &.{.{ .in = VT_F32, .out = out_vt }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = ops,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = graphs.FB_BLOCK,
            .cpp_symbol = cpp_sym,
            .cpp_header = hdr,
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

fn makeExtGraph(
    comptime id: []const u8,
    comptime core_sym: []const u8,
    comptime core_hdr: []const u8,
    comptime smem_bytes: u32,
    comptime in_vt: c.ValueType,
    comptime out_vt: c.ValueType,
    comptime loader: *const tree.KernelNode,
    comptime store: *const tree.KernelNode,
    comptime core_ops: []const c.OperandDecl,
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
                    .supported_tiles = &TILES_DENSE,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = core_ops,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = graphs.FB_BLOCK,
                    .cpp_symbol = core_sym,
                    .cpp_header = core_hdr,
                },
                EXT_CONSTRAINTS,
                smem_bytes,
                refStub(id),
                METAL_ONLY_BACKEND,
                .{ .in = loader, .store = store },
                makeSlots(in_vt, out_vt),
            ),
        },
    };
}

// ----------------------------------------------------------------------------
// 1. DenseInt8FoldExtCore (17 graphs, WROW=0, FB=256)
// ----------------------------------------------------------------------------

const OPS_M = [_]c.OperandDecl{scalarU32("m_rows")};
const OPS_MNK = [_]c.OperandDecl{ scalarU32("m_rows"), scalarU32("n_cols"), scalarU32("k_dim") };
const OPS_MNK_M3 = [_]c.OperandDecl{
    scalarU32("m_rows"),
    scalarU32("n_cols"),
    scalarU32("k_dim"),
    scalarU32("n0_split"),
    scalarU32("n01_split"),
};

const FOLD_OPS = [_]c.OperandDecl{ roBuf("x", VT_I8), roBuf("w", VT_I8), roBuf("xs", VT_F32), roBuf("ws", VT_F32) };
const DET5_DN_STORE_OPS = [_]c.OperandDecl{
    roBuf("dn_acc", VT_I32),
    roBuf("dn_keys", VT_U32),
    roBuf("dn_vals", VT_I32),
    roBuf("dn_bloom", VT_U32),
    roBuf("dn_stat", VT_U32),
    roBuf("dn_gate", VT_BF16),
    woBuf("y", VT_BF16),
};

const st_fext_bf16 = makeStore("dense_fext_bf16_store", "DenseFoldBf16Store", HDR_FOLD_EXT, VT_BF16, &.{woBuf("y", VT_BF16)});
const st_fext_f32 = makeStore("dense_fext_f32_store", "DenseFoldF32Store", HDR_FOLD_EXT, VT_F32, &.{woBuf("y", VT_F32)});
const st_fext_sp_f32 = makeStore("dense_fext_sp_f32_store", "DenseFoldSplitF32Store", HDR_FOLD_EXT, VT_F32, &.{woBuf("part", VT_F32)});
const st_fext_det5_bf16 = makeStore("dense_fext_det5_bf16_store", "DenseFoldDet5DnBf16Store", HDR_FOLD_EXT, VT_BF16, &DET5_DN_STORE_OPS);

const ld_fext_32x32 = makeLoader("dense_fext_32x32_ld", "DenseFoldExt32x32Sg4Loader", HDR_FOLD_EXT, VT_I8, &FOLD_OPS);
const ld_fext_32x32_sp = makeLoader("dense_fext_32x32_sp_ld", "DenseFoldExt32x32Sg4SpLoader", HDR_FOLD_EXT, VT_I8, &FOLD_OPS);
const ld_fext_32x64_sp = makeLoader("dense_fext_32x64_sp_ld", "DenseFoldExt32x64Sg4SpLoader", HDR_FOLD_EXT, VT_I8, &FOLD_OPS);
const ld_fext_64x32 = makeLoader("dense_fext_64x32_ld", "DenseFoldExt64x32Sg4Loader", HDR_FOLD_EXT, VT_I8, &FOLD_OPS);
const ld_fext_64x32_sp = makeLoader("dense_fext_64x32_sp_ld", "DenseFoldExt64x32Sg4SpLoader", HDR_FOLD_EXT, VT_I8, &FOLD_OPS);
const ld_fext_64x64 = makeLoader("dense_fext_64x64_ld", "DenseFoldExt64x64Sg4Loader", HDR_FOLD_EXT, VT_I8, &FOLD_OPS);
const ld_fext_64x64_sp = makeLoader("dense_fext_64x64_sp_ld", "DenseFoldExt64x64Sg4SpLoader", HDR_FOLD_EXT, VT_I8, &FOLD_OPS);
const ld_fext_64x128 = makeLoader("dense_fext_64x128_ld", "DenseFoldExt64x128Sg8Loader", HDR_FOLD_EXT, VT_I8, &FOLD_OPS);
const ld_fext_128x64 = makeLoader("dense_fext_128x64_ld", "DenseFoldExt128x64Sg8Loader", HDR_FOLD_EXT, VT_I8, &FOLD_OPS);
const ld_fext_128x64_sp = makeLoader("dense_fext_128x64_sp_ld", "DenseFoldExt128x64Sg8SpLoader", HDR_FOLD_EXT, VT_I8, &FOLD_OPS);
const ld_fext_256x64 = makeLoader("dense_fext_256x64_ld", "DenseFoldExt256x64Sg8Loader", HDR_FOLD_EXT, VT_I8, &FOLD_OPS);

fn foldExtSmem(comptime bm: u32, comptime bn: u32) u32 {
    return 16 * (bm + bn) * 4;
}

pub const g_fext_32x32_bf16 = makeExtGraph("dense_fext_32x32_bf16", "DenseInt8FoldExtCore", HDR_FOLD_EXT, foldExtSmem(32, 32), VT_I8, VT_BF16, &ld_fext_32x32, &st_fext_bf16, &OPS_M);
pub const g_fext_32x32_sp_f32 = makeExtGraph("dense_fext_32x32_sp_f32", "DenseInt8FoldExtCore", HDR_FOLD_EXT, foldExtSmem(32, 32), VT_I8, VT_F32, &ld_fext_32x32_sp, &st_fext_sp_f32, &OPS_M);
pub const g_fext_32x64_sp_f32 = makeExtGraph("dense_fext_32x64_sp_f32", "DenseInt8FoldExtCore", HDR_FOLD_EXT, foldExtSmem(32, 64), VT_I8, VT_F32, &ld_fext_32x64_sp, &st_fext_sp_f32, &OPS_M);
pub const g_fext_64x32_bf16 = makeExtGraph("dense_fext_64x32_bf16", "DenseInt8FoldExtCore", HDR_FOLD_EXT, foldExtSmem(64, 32), VT_I8, VT_BF16, &ld_fext_64x32, &st_fext_bf16, &OPS_M);
pub const g_fext_64x32_sp_f32 = makeExtGraph("dense_fext_64x32_sp_f32", "DenseInt8FoldExtCore", HDR_FOLD_EXT, foldExtSmem(64, 32), VT_I8, VT_F32, &ld_fext_64x32_sp, &st_fext_sp_f32, &OPS_M);
pub const g_fext_64x32_det5_bf16 = makeExtGraph("dense_fext_64x32_det5_bf16", "DenseInt8FoldExtCore", HDR_FOLD_EXT, foldExtSmem(64, 32), VT_I8, VT_BF16, &ld_fext_64x32, &st_fext_det5_bf16, &OPS_M);
pub const g_fext_64x64_bf16 = makeExtGraph("dense_fext_64x64_bf16", "DenseInt8FoldExtCore", HDR_FOLD_EXT, foldExtSmem(64, 64), VT_I8, VT_BF16, &ld_fext_64x64, &st_fext_bf16, &OPS_M);
pub const g_fext_64x64_sp_f32 = makeExtGraph("dense_fext_64x64_sp_f32", "DenseInt8FoldExtCore", HDR_FOLD_EXT, foldExtSmem(64, 64), VT_I8, VT_F32, &ld_fext_64x64_sp, &st_fext_sp_f32, &OPS_M);
pub const g_fext_64x64_det5_bf16 = makeExtGraph("dense_fext_64x64_det5_bf16", "DenseInt8FoldExtCore", HDR_FOLD_EXT, foldExtSmem(64, 64), VT_I8, VT_BF16, &ld_fext_64x64, &st_fext_det5_bf16, &OPS_M);
pub const g_fext_64x128_bf16 = makeExtGraph("dense_fext_64x128_bf16", "DenseInt8FoldExtCore", HDR_FOLD_EXT, foldExtSmem(64, 128), VT_I8, VT_BF16, &ld_fext_64x128, &st_fext_bf16, &OPS_M);
pub const g_fext_64x128_f32 = makeExtGraph("dense_fext_64x128_f32", "DenseInt8FoldExtCore", HDR_FOLD_EXT, foldExtSmem(64, 128), VT_I8, VT_F32, &ld_fext_64x128, &st_fext_f32, &OPS_M);
pub const g_fext_64x128_det5_bf16 = makeExtGraph("dense_fext_64x128_det5_bf16", "DenseInt8FoldExtCore", HDR_FOLD_EXT, foldExtSmem(64, 128), VT_I8, VT_BF16, &ld_fext_64x128, &st_fext_det5_bf16, &OPS_M);
pub const g_fext_128x64_bf16 = makeExtGraph("dense_fext_128x64_bf16", "DenseInt8FoldExtCore", HDR_FOLD_EXT, foldExtSmem(128, 64), VT_I8, VT_BF16, &ld_fext_128x64, &st_fext_bf16, &OPS_M);
pub const g_fext_128x64_f32 = makeExtGraph("dense_fext_128x64_f32", "DenseInt8FoldExtCore", HDR_FOLD_EXT, foldExtSmem(128, 64), VT_I8, VT_F32, &ld_fext_128x64, &st_fext_f32, &OPS_M);
pub const g_fext_128x64_sp_f32 = makeExtGraph("dense_fext_128x64_sp_f32", "DenseInt8FoldExtCore", HDR_FOLD_EXT, foldExtSmem(128, 64), VT_I8, VT_F32, &ld_fext_128x64_sp, &st_fext_sp_f32, &OPS_M);
pub const g_fext_128x64_det5_bf16 = makeExtGraph("dense_fext_128x64_det5_bf16", "DenseInt8FoldExtCore", HDR_FOLD_EXT, foldExtSmem(128, 64), VT_I8, VT_BF16, &ld_fext_128x64, &st_fext_det5_bf16, &OPS_M);
pub const g_fext_256x64_bf16 = makeExtGraph("dense_fext_256x64_bf16", "DenseInt8FoldExtCore", HDR_FOLD_EXT, foldExtSmem(256, 64), VT_I8, VT_BF16, &ld_fext_256x64, &st_fext_bf16, &OPS_M);
pub const g_fext_256x64_f32 = makeExtGraph("dense_fext_256x64_f32", "DenseInt8FoldExtCore", HDR_FOLD_EXT, foldExtSmem(256, 64), VT_I8, VT_F32, &ld_fext_256x64, &st_fext_f32, &OPS_M);

// ----------------------------------------------------------------------------
// 2. DenseInt8NarrowExtCore (12 graphs: 9 single + 3 Multi3)
// ----------------------------------------------------------------------------

const NARROW_SINGLE_OPS = [_]c.OperandDecl{ roBuf("xq", VT_I8), roBuf("wq", VT_I8), roBuf("xs", VT_F32), roBuf("ws", VT_F32) };
const NARROW_M3_OPS = [_]c.OperandDecl{
    roBuf("xq0", VT_I8),
    roBuf("xs0", VT_F32),
    roBuf("xq1", VT_I8),
    roBuf("xs1", VT_F32),
    roBuf("xq2", VT_I8),
    roBuf("xs2", VT_F32),
    roBuf("wq", VT_I8),
    roBuf("ws", VT_F32),
};

const st_next_bf16 = makeStore("dense_next_bf16_store", "DenseNarrowBf16Store", HDR_NARROW_EXT, VT_BF16, &.{woBuf("y", VT_BF16)});

const ld_next_16x32_sg4 = makeLoader("dense_next_16x32_sg4_ld", "DenseNarrowExt16x32Sg4Loader", HDR_NARROW_EXT, VT_I8, &NARROW_SINGLE_OPS);
const ld_next_16x64_sg4 = makeLoader("dense_next_16x64_sg4_ld", "DenseNarrowExt16x64Sg4Loader", HDR_NARROW_EXT, VT_I8, &NARROW_SINGLE_OPS);
const ld_next_16x128_sg2 = makeLoader("dense_next_16x128_sg2_ld", "DenseNarrowExt16x128Sg2Loader", HDR_NARROW_EXT, VT_I8, &NARROW_SINGLE_OPS);
const ld_next_32x32_sg2 = makeLoader("dense_next_32x32_sg2_ld", "DenseNarrowExt32x32Sg2Loader", HDR_NARROW_EXT, VT_I8, &NARROW_SINGLE_OPS);
const ld_next_32x64_sg4 = makeLoader("dense_next_32x64_sg4_ld", "DenseNarrowExt32x64Sg4Loader", HDR_NARROW_EXT, VT_I8, &NARROW_SINGLE_OPS);
const ld_next_32x128_sg2 = makeLoader("dense_next_32x128_sg2_ld", "DenseNarrowExt32x128Sg2Loader", HDR_NARROW_EXT, VT_I8, &NARROW_SINGLE_OPS);
const ld_next_64x32_sg2 = makeLoader("dense_next_64x32_sg2_ld", "DenseNarrowExt64x32Sg2Loader", HDR_NARROW_EXT, VT_I8, &NARROW_SINGLE_OPS);
const ld_next_64x64_sg4 = makeLoader("dense_next_64x64_sg4_ld", "DenseNarrowExt64x64Sg4Loader", HDR_NARROW_EXT, VT_I8, &NARROW_SINGLE_OPS);
const ld_next_64x128_sg4 = makeLoader("dense_next_64x128_sg4_ld", "DenseNarrowExt64x128Sg4Loader", HDR_NARROW_EXT, VT_I8, &NARROW_SINGLE_OPS);
const ld_next_16x64_sg4_m3 = makeLoader("dense_next_16x64_sg4_m3_ld", "DenseNarrowExt16x64Sg4M3Loader", HDR_NARROW_EXT, VT_I8, &NARROW_M3_OPS);
const ld_next_32x64_sg4_m3 = makeLoader("dense_next_32x64_sg4_m3_ld", "DenseNarrowExt32x64Sg4M3Loader", HDR_NARROW_EXT, VT_I8, &NARROW_M3_OPS);
const ld_next_64x64_sg4_m3 = makeLoader("dense_next_64x64_sg4_m3_ld", "DenseNarrowExt64x64Sg4M3Loader", HDR_NARROW_EXT, VT_I8, &NARROW_M3_OPS);

fn narrowBm16Smem(comptime bn: u32, comptime nsg: u32) u32 {
    return (nsg - 1) * 16 * bn * 4;
}

pub const g_next_16x32_sg4_bf16 = makeExtGraph("dense_narrow_ext_16x32_sg4_bf16", "DenseInt8NarrowExtCore", HDR_NARROW_EXT, narrowBm16Smem(32, 4), VT_I8, VT_BF16, &ld_next_16x32_sg4, &st_next_bf16, &OPS_MNK);
pub const g_next_16x64_sg4_bf16 = makeExtGraph("dense_narrow_ext_16x64_sg4_bf16", "DenseInt8NarrowExtCore", HDR_NARROW_EXT, narrowBm16Smem(64, 4), VT_I8, VT_BF16, &ld_next_16x64_sg4, &st_next_bf16, &OPS_MNK);
pub const g_next_16x128_sg2_bf16 = makeExtGraph("dense_narrow_ext_16x128_sg2_bf16", "DenseInt8NarrowExtCore", HDR_NARROW_EXT, narrowBm16Smem(128, 2), VT_I8, VT_BF16, &ld_next_16x128_sg2, &st_next_bf16, &OPS_MNK);
pub const g_next_32x32_sg2_bf16 = makeExtGraph("dense_narrow_ext_32x32_sg2_bf16", "DenseInt8NarrowExtCore", HDR_NARROW_EXT, 0, VT_I8, VT_BF16, &ld_next_32x32_sg2, &st_next_bf16, &OPS_MNK);
pub const g_next_32x64_sg4_bf16 = makeExtGraph("dense_narrow_ext_32x64_sg4_bf16", "DenseInt8NarrowExtCore", HDR_NARROW_EXT, 0, VT_I8, VT_BF16, &ld_next_32x64_sg4, &st_next_bf16, &OPS_MNK);
pub const g_next_32x128_sg2_bf16 = makeExtGraph("dense_narrow_ext_32x128_sg2_bf16", "DenseInt8NarrowExtCore", HDR_NARROW_EXT, 0, VT_I8, VT_BF16, &ld_next_32x128_sg2, &st_next_bf16, &OPS_MNK);
pub const g_next_64x32_sg2_bf16 = makeExtGraph("dense_narrow_ext_64x32_sg2_bf16", "DenseInt8NarrowExtCore", HDR_NARROW_EXT, 0, VT_I8, VT_BF16, &ld_next_64x32_sg2, &st_next_bf16, &OPS_MNK);
pub const g_next_64x64_sg4_bf16 = makeExtGraph("dense_narrow_ext_64x64_sg4_bf16", "DenseInt8NarrowExtCore", HDR_NARROW_EXT, 0, VT_I8, VT_BF16, &ld_next_64x64_sg4, &st_next_bf16, &OPS_MNK);
pub const g_next_64x128_sg4_bf16 = makeExtGraph("dense_narrow_ext_64x128_sg4_bf16", "DenseInt8NarrowExtCore", HDR_NARROW_EXT, 0, VT_I8, VT_BF16, &ld_next_64x128_sg4, &st_next_bf16, &OPS_MNK);
pub const g_next_16x64_sg4_m3_bf16 = makeExtGraph("dense_narrow_ext_16x64_sg4_m3_bf16", "DenseInt8NarrowExtCore", HDR_NARROW_EXT, narrowBm16Smem(64, 4), VT_I8, VT_BF16, &ld_next_16x64_sg4_m3, &st_next_bf16, &OPS_MNK_M3);
pub const g_next_32x64_sg4_m3_bf16 = makeExtGraph("dense_narrow_ext_32x64_sg4_m3_bf16", "DenseInt8NarrowExtCore", HDR_NARROW_EXT, 0, VT_I8, VT_BF16, &ld_next_32x64_sg4_m3, &st_next_bf16, &OPS_MNK_M3);
pub const g_next_64x64_sg4_m3_bf16 = makeExtGraph("dense_narrow_ext_64x64_sg4_m3_bf16", "DenseInt8NarrowExtCore", HDR_NARROW_EXT, 0, VT_I8, VT_BF16, &ld_next_64x64_sg4_m3, &st_next_bf16, &OPS_MNK_M3);

// ----------------------------------------------------------------------------
// 3. DenseInt8NarrowFusedCore (2 graphs: MAX_M=8 [12,288 B] & MAX_M=16 [17,664 B])
// ----------------------------------------------------------------------------

const NARROW_FUSED_OPS = [_]c.OperandDecl{ roBuf("x", VT_BF16), roBuf("wq", VT_I8), roBuf("ws", VT_F32) };
const ld_nfused_m8 = makeLoader("dense_nfused_m8_bf16_ld", "DenseNarrowFusedM8Bf16Loader", HDR_NARROW_EXT, VT_BF16, &NARROW_FUSED_OPS);
const ld_nfused_m16 = makeLoader("dense_nfused_m16_bf16_ld", "DenseNarrowFusedM16Bf16Loader", HDR_NARROW_EXT, VT_BF16, &NARROW_FUSED_OPS);
const st_nfused_bf16 = makeStore("dense_nfused_bf16_store", "DenseNarrowFusedBf16Store", HDR_NARROW_EXT, VT_BF16, &.{woBuf("y", VT_BF16)});

pub const g_nfused_m8_bf16_bf16 = makeExtGraph("dense_narrow_fused_m8_bf16_bf16", "DenseInt8NarrowFusedCore", HDR_NARROW_EXT, 12288, VT_BF16, VT_BF16, &ld_nfused_m8, &st_nfused_bf16, &OPS_MNK);
pub const g_nfused_m16_bf16_bf16 = makeExtGraph("dense_narrow_fused_m16_bf16_bf16", "DenseInt8NarrowFusedCore", HDR_NARROW_EXT, 17664, VT_BF16, VT_BF16, &ld_nfused_m16, &st_nfused_bf16, &OPS_MNK);

pub const MParams = params.HostParamsType(g_fext_64x128_bf16.single);
pub const MnkParams = params.HostParamsType(g_next_16x64_sg4_bf16.single);
pub const MnkM3Params = params.HostParamsType(g_next_16x64_sg4_m3_bf16.single);

pub const GRAPHS = [_]graphs.GraphEntry{
    .{ .graph = g_fext_32x32_bf16 },
    .{ .graph = g_fext_32x32_sp_f32 },
    .{ .graph = g_fext_32x64_sp_f32 },
    .{ .graph = g_fext_64x32_bf16 },
    .{ .graph = g_fext_64x32_sp_f32 },
    .{ .graph = g_fext_64x32_det5_bf16 },
    .{ .graph = g_fext_64x64_bf16 },
    .{ .graph = g_fext_64x64_sp_f32 },
    .{ .graph = g_fext_64x64_det5_bf16 },
    .{ .graph = g_fext_64x128_bf16 },
    .{ .graph = g_fext_64x128_f32 },
    .{ .graph = g_fext_64x128_det5_bf16 },
    .{ .graph = g_fext_128x64_bf16 },
    .{ .graph = g_fext_128x64_f32 },
    .{ .graph = g_fext_128x64_sp_f32 },
    .{ .graph = g_fext_128x64_det5_bf16 },
    .{ .graph = g_fext_256x64_bf16 },
    .{ .graph = g_fext_256x64_f32 },
    .{ .graph = g_next_16x32_sg4_bf16 },
    .{ .graph = g_next_16x64_sg4_bf16 },
    .{ .graph = g_next_16x128_sg2_bf16 },
    .{ .graph = g_next_32x32_sg2_bf16 },
    .{ .graph = g_next_32x64_sg4_bf16 },
    .{ .graph = g_next_32x128_sg2_bf16 },
    .{ .graph = g_next_64x32_sg2_bf16 },
    .{ .graph = g_next_64x64_sg4_bf16 },
    .{ .graph = g_next_64x128_sg4_bf16 },
    .{ .graph = g_next_16x64_sg4_m3_bf16 },
    .{ .graph = g_next_32x64_sg4_m3_bf16 },
    .{ .graph = g_next_64x64_sg4_m3_bf16 },
    .{ .graph = g_nfused_m8_bf16_bf16 },
    .{ .graph = g_nfused_m16_bf16_bf16 },
};

test "dense_int8/f4_ext_graphs: all 32 F4-B graphs validate comptime ABI layout" {
    @setEvalBranchQuota(400_000);
    inline for (GRAPHS) |entry| {
        const root = entry.graph.single;
        const abi = comptime params.deriveRootAbiLayout(root, .metal);
        const rid = root.id();
        const expected_slot: u32 = if (std.mem.indexOf(u8, rid, "_det5_") != null)
            11
        else if (std.mem.indexOf(u8, rid, "_m3_") != null)
            9
        else if (std.mem.startsWith(u8, rid, "dense_narrow_fused_"))
            4
        else
            5;
        try std.testing.expectEqual(expected_slot, abi.params_buffer_index);
    }
}
