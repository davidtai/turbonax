// SPDX-License-Identifier: Apache-2.0
//! Package E KGDAG graph registrations for `turbonax_dense_int8`:
//!   1. `DenseInt8RfGemmCore`: `gemm.metal` MODE 0/1 (44 graphs: BF16 32x32/64x128/128x64 + INT8 32x128/64x128_sg4/64x128_sg8/128x64/128x128/256x64/256x128/128x256)
//!   2. `W8A8FoldSmemCore`: `w8a8_fold.metal` layout S / config mode 3 (6 graphs, half-tile `N % 64 == 0`)
//!   3. `DenseInt8FoldCore` extended: `gemm.metal` MODE 2 (WROW=0/1, SPLIT=1/>1, `TNX_FINAL_DN` with `i32 dn_vals`, 45 graphs incl. 256x64/sg8 & small-M 32x32/32x64/64x32/64x64 sg4)
//!   4. `DenseInt8NarrowCore` extended: `hint8_nax_narrow` NARROW_OP 1/3 + `hint8_decode_narrow` NARROW_OP 1 (84 graphs)
//!   5. `DenseInt8NarrowCore` fused: `hint8_decode_narrow` NARROW_OP 3 (`M=1..16`, all 9 `(x, y)` dtypes, 9 graphs)

const std = @import("std");
const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;
const graphs = @import("graphs.zig");

const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };
const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_F16: c.ValueType = .{ .dtype = .float16 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_I8: c.ValueType = .{ .dtype = .int8 };
const VT_I32: c.ValueType = .{ .dtype = .int32 };
const VT_U32: c.ValueType = .{ .dtype = .uint32 };

const ALL_DTYPES = [_]c.DType{ .float32, .bfloat16, .float16, .int8, .int32, .uint32 };
const ALL_QUANTS = [_]c.QuantFormat{ .bf16, .fp16 };

// 16 buffers max (needed for 11-buffer `TNX_FINAL_DN` and 9-buffer Multi3 narrow graphs)
const PKG_E_CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = .{ .dtypes = &ALL_DTYPES, .quants = &ALL_QUANTS },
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
    .max_buffers = 16,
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

pub const FOLD_SMEM_W0_BYTES: u32 = 2 * 128 * 80 + 2 * 2 * 128 * 4; // 22,528 B
pub const FOLD_SMEM_W1_BYTES: u32 = 2 * 128 * 80; // 20,480 B
pub const NARROW_FUSED_SMEM_BYTES: u32 = 17664;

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
            .operand_constraints = PKG_E_CONSTRAINTS,
            .supports_load_before_prologue = false,
        },
        .store = .{
            .accepted_granularity = .row_segment,
            .accepted_tiles = &TILES_DENSE,
            .accepted_type_pairs = &.{.{ .in = VT_F32, .out = out_vt }},
            .accepted_width_ratio = RATIO_1_1,
            .accepted_transforms = c.TransformSet.only_none,
            .available_context = FULL_CONTEXT,
            .operand_constraints = PKG_E_CONSTRAINTS,
            .supports_load_before_prologue = false,
        },
    };
}

fn makeLoader(
    comptime id: []const u8,
    comptime cpp_symbol: []const u8,
    comptime cpp_header: []const u8,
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
            .cpp_symbol = cpp_symbol,
            .cpp_header = cpp_header,
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

fn makeStore(
    comptime id: []const u8,
    comptime cpp_symbol: []const u8,
    comptime cpp_header: []const u8,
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
            .cpp_symbol = cpp_symbol,
            .cpp_header = cpp_header,
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

fn makeGraph(
    comptime id: []const u8,
    comptime core_symbol: []const u8,
    comptime core_header: []const u8,
    comptime smem_bytes: u32,
    comptime in_vt: c.ValueType,
    comptime out_vt: c.ValueType,
    comptime in_node: *const tree.KernelNode,
    comptime store_node: *const tree.KernelNode,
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
                    .cpp_symbol = core_symbol,
                    .cpp_header = core_header,
                },
                PKG_E_CONSTRAINTS,
                smem_bytes,
                refStub(id),
                METAL_ONLY_BACKEND,
                .{ .in = in_node, .store = store_node },
                makeSlots(in_vt, out_vt),
            ),
        },
    };
}

const OPS_MNK = [_]c.OperandDecl{ scalarU32("m_rows"), scalarU32("n_cols"), scalarU32("k_dim") };
const OPS_MN = [_]c.OperandDecl{ scalarU32("m_rows"), scalarU32("n_cols") };
const OPS_MNK_M3 = [_]c.OperandDecl{ scalarU32("m_rows"), scalarU32("n_cols"), scalarU32("k_dim"), scalarU32("n0_split"), scalarU32("n01_split") };

const OPS_I8_SCALED = [_]c.OperandDecl{ roBuf("x", VT_I8), roBuf("w", VT_I8), roBuf("xs", VT_F32), roBuf("ws", VT_F32) };
const OPS_I8_RAW = [_]c.OperandDecl{ roBuf("x", VT_I8), roBuf("w", VT_I8) };
const OPS_BF16_RAW = [_]c.OperandDecl{ roBuf("x", VT_BF16), roBuf("w", VT_BF16) };

const OPS_NARROW_1 = [_]c.OperandDecl{ roBuf("xq", VT_I8), roBuf("wq", VT_I8), roBuf("xs", VT_F32), roBuf("ws", VT_F32) };
const OPS_NARROW_M3 = [_]c.OperandDecl{
    roBuf("xq0", VT_I8), roBuf("xs0", VT_F32),
    roBuf("xq1", VT_I8), roBuf("xs1", VT_F32),
    roBuf("xq2", VT_I8), roBuf("xs2", VT_F32),
    roBuf("wq", VT_I8),  roBuf("ws", VT_F32),
};

const OPS_DET5_DN_STORE = [_]c.OperandDecl{
    roBuf("dn_acc", VT_I32),
    roBuf("dn_keys", VT_U32),
    roBuf("dn_vals", VT_I32), // int32_t matching src/root.zig:581 & gemm.metal:309
    roBuf("dn_bloom", VT_U32),
    roBuf("dn_stat", VT_U32),
    roBuf("dn_gate", VT_BF16),
    woBuf("y", VT_BF16),
};

const HDR_HOOKS = "dense_int8/dense_int8_hooks.qkh.hpp";
const HDR_FOLD = "dense_int8/dense_int8_fold_core.qkh.hpp";
const HDR_NARROW = "dense_int8/dense_int8_narrow_core.qkh.hpp";
const HDR_PKGE = "dense_int8/dense_int8_pkg_e_core.qkh.hpp";

// ── Shared stores ──
const st_rf_plain_bf16 = makeStore("dense_rf_plain_bf16_store", "DenseRfPlainBf16Store", HDR_PKGE, VT_BF16, &.{woBuf("y", VT_BF16)});
const st_rf_plain_f16 = makeStore("dense_rf_plain_f16_store", "DenseRfPlainF16Store", HDR_PKGE, VT_F16, &.{woBuf("y", VT_F16)});
const st_rf_plain_f32 = makeStore("dense_rf_plain_f32_store", "DenseRfPlainF32Store", HDR_PKGE, VT_F32, &.{woBuf("y", VT_F32)});
const st_rf_split_i32 = makeStore("dense_rf_split_i32_store", "DenseRfSplitI32Store", HDR_PKGE, VT_I32, &.{woBuf("y", VT_I32)});
const st_rf_split_f32 = makeStore("dense_rf_split_f32_store", "DenseRfSplitF32Store", HDR_PKGE, VT_F32, &.{woBuf("y", VT_F32)});

const st_fold_bf16 = makeStore("dense_fold_ext_bf16_store", "DenseFoldBf16Store", HDR_HOOKS, VT_BF16, &.{woBuf("y", VT_BF16)});
const st_fold_f16 = makeStore("dense_fold_ext_f16_store", "DenseFoldF16Store", HDR_HOOKS, VT_F16, &.{woBuf("y", VT_F16)});
const st_fold_f32 = makeStore("dense_fold_ext_f32_store", "DenseFoldF32Store", HDR_HOOKS, VT_F32, &.{woBuf("y", VT_F32)});
const st_fold_wrow_bf16 = makeStore("dense_fold_wrow_bf16_store", "DenseFoldWrowBf16Store", HDR_HOOKS, VT_BF16, &.{woBuf("y", VT_BF16)});
const st_fold_wrow_f16 = makeStore("dense_fold_wrow_f16_store", "DenseFoldWrowF16Store", HDR_HOOKS, VT_F16, &.{woBuf("y", VT_F16)});
const st_fold_wrow_f32 = makeStore("dense_fold_wrow_f32_store", "DenseFoldWrowF32Store", HDR_HOOKS, VT_F32, &.{woBuf("y", VT_F32)});
const st_fold_split_f32 = makeStore("dense_fold_ext_split_f32_store", "DenseFoldSplitF32Store", HDR_HOOKS, VT_F32, &.{woBuf("part", VT_F32)});
const st_fold_det5_dn_bf16 = makeStore("dense_fold_det5_dn_bf16_store", "DenseFoldDet5DnBf16Store", HDR_HOOKS, VT_BF16, &OPS_DET5_DN_STORE);

const st_narrow_bf16 = makeStore("dense_narrow_ext_bf16_store", "DenseNarrowBf16Store", HDR_HOOKS, VT_BF16, &.{woBuf("y", VT_BF16)});
const st_narrow_f16 = makeStore("dense_narrow_ext_f16_store", "DenseNarrowF16Store", HDR_HOOKS, VT_F16, &.{woBuf("y", VT_F16)});
const st_narrow_f32 = makeStore("dense_narrow_ext_f32_store", "DenseNarrowF32Store", HDR_HOOKS, VT_F32, &.{woBuf("y", VT_F32)});

// ── 1. DenseInt8RfGemmCore (44 gemm.metal MODE 0/1 graphs) ──
const ld_gemm_i8_32x128 = makeLoader("dense_gemm_i8_32x128_ld", "DenseGemmI8_32x128Sg4Loader", HDR_PKGE, VT_I8, &OPS_I8_SCALED);
const ld_gemm_i8_64x128 = makeLoader("dense_gemm_i8_64x128_ld", "DenseGemmI8_64x128Sg4Loader", HDR_PKGE, VT_I8, &OPS_I8_SCALED);
const ld_gemm_i8_64x128_sg8 = makeLoader("dense_gemm_i8_64x128_sg8_ld", "DenseGemmI8_64x128Sg8Loader", HDR_PKGE, VT_I8, &OPS_I8_SCALED);
const ld_gemm_i8_128x64 = makeLoader("dense_gemm_i8_128x64_ld", "DenseGemmI8_128x64Sg8Loader", HDR_PKGE, VT_I8, &OPS_I8_SCALED);
const ld_gemm_i8_128x128 = makeLoader("dense_gemm_i8_128x128_ld", "DenseGemmI8_128x128Sg8Loader", HDR_PKGE, VT_I8, &OPS_I8_SCALED);
const ld_gemm_i8_256x64 = makeLoader("dense_gemm_i8_256x64_ld", "DenseGemmI8_256x64Sg8Loader", HDR_PKGE, VT_I8, &OPS_I8_SCALED);
const ld_gemm_i8_256x128 = makeLoader("dense_gemm_i8_256x128_ld", "DenseGemmI8_256x128Sg16Loader", HDR_PKGE, VT_I8, &OPS_I8_SCALED);
const ld_gemm_i8_128x256 = makeLoader("dense_gemm_i8_128x256_ld", "DenseGemmI8_128x256Sg16Loader", HDR_PKGE, VT_I8, &OPS_I8_SCALED);
const ld_gemm_i8_32x128_sp = makeLoader("dense_gemm_i8_32x128_sp_ld", "DenseGemmI8_32x128Sg4SpLoader", HDR_PKGE, VT_I8, &OPS_I8_RAW);
const ld_gemm_i8_64x128_sp = makeLoader("dense_gemm_i8_64x128_sp_ld", "DenseGemmI8_64x128Sg4SpLoader", HDR_PKGE, VT_I8, &OPS_I8_RAW);
const ld_gemm_i8_64x128_sg8_sp = makeLoader("dense_gemm_i8_64x128_sg8_sp_ld", "DenseGemmI8_64x128Sg8SpLoader", HDR_PKGE, VT_I8, &OPS_I8_RAW);
const ld_gemm_i8_128x64_sp = makeLoader("dense_gemm_i8_128x64_sp_ld", "DenseGemmI8_128x64Sg8SpLoader", HDR_PKGE, VT_I8, &OPS_I8_RAW);
const ld_gemm_i8_128x128_sp = makeLoader("dense_gemm_i8_128x128_sp_ld", "DenseGemmI8_128x128Sg8SpLoader", HDR_PKGE, VT_I8, &OPS_I8_RAW);
const ld_gemm_i8_256x64_sp = makeLoader("dense_gemm_i8_256x64_sp_ld", "DenseGemmI8_256x64Sg8SpLoader", HDR_PKGE, VT_I8, &OPS_I8_RAW);
const ld_gemm_i8_256x128_sp = makeLoader("dense_gemm_i8_256x128_sp_ld", "DenseGemmI8_256x128Sg16SpLoader", HDR_PKGE, VT_I8, &OPS_I8_RAW);
const ld_gemm_i8_128x256_sp = makeLoader("dense_gemm_i8_128x256_sp_ld", "DenseGemmI8_128x256Sg16SpLoader", HDR_PKGE, VT_I8, &OPS_I8_RAW);
const ld_gemm_bf16_32x32 = makeLoader("dense_gemm_bf16_32x32_ld", "DenseGemmBf16_32x32Sg4Loader", HDR_PKGE, VT_BF16, &OPS_BF16_RAW);
const ld_gemm_bf16_64x128 = makeLoader("dense_gemm_bf16_64x128_ld", "DenseGemmBf16_64x128Sg4Loader", HDR_PKGE, VT_BF16, &OPS_BF16_RAW);
const ld_gemm_bf16_128x64 = makeLoader("dense_gemm_bf16_128x64_ld", "DenseGemmBf16_128x64Sg8Loader", HDR_PKGE, VT_BF16, &OPS_BF16_RAW);
const ld_gemm_bf16_32x32_sp = makeLoader("dense_gemm_bf16_32x32_sp_ld", "DenseGemmBf16_32x32Sg4SpLoader", HDR_PKGE, VT_BF16, &OPS_BF16_RAW);
const ld_gemm_bf16_64x128_sp = makeLoader("dense_gemm_bf16_64x128_sp_ld", "DenseGemmBf16_64x128Sg4SpLoader", HDR_PKGE, VT_BF16, &OPS_BF16_RAW);
const ld_gemm_bf16_128x64_sp = makeLoader("dense_gemm_bf16_128x64_sp_ld", "DenseGemmBf16_128x64Sg8SpLoader", HDR_PKGE, VT_BF16, &OPS_BF16_RAW);

pub const g_gemm_i8_32x128_bf16 = makeGraph("dense_gemm_i8_32x128_bf16", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_I8, VT_BF16, &ld_gemm_i8_32x128, &st_rf_plain_bf16, &OPS_MN);
pub const g_gemm_i8_32x128_f16 = makeGraph("dense_gemm_i8_32x128_f16", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_I8, VT_F16, &ld_gemm_i8_32x128, &st_rf_plain_f16, &OPS_MN);
pub const g_gemm_i8_32x128_f32 = makeGraph("dense_gemm_i8_32x128_f32", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_I8, VT_F32, &ld_gemm_i8_32x128, &st_rf_plain_f32, &OPS_MN);
pub const g_gemm_i8_32x128_sp = makeGraph("dense_gemm_i8_32x128_sp", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_I8, VT_I32, &ld_gemm_i8_32x128_sp, &st_rf_split_i32, &OPS_MN);
pub const g_gemm_i8_64x128_bf16 = makeGraph("dense_gemm_i8_64x128_bf16", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_I8, VT_BF16, &ld_gemm_i8_64x128, &st_rf_plain_bf16, &OPS_MN);
pub const g_gemm_i8_64x128_f16 = makeGraph("dense_gemm_i8_64x128_f16", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_I8, VT_F16, &ld_gemm_i8_64x128, &st_rf_plain_f16, &OPS_MN);
pub const g_gemm_i8_64x128_f32 = makeGraph("dense_gemm_i8_64x128_f32", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_I8, VT_F32, &ld_gemm_i8_64x128, &st_rf_plain_f32, &OPS_MN);
pub const g_gemm_i8_64x128_sp = makeGraph("dense_gemm_i8_64x128_sp", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_I8, VT_I32, &ld_gemm_i8_64x128_sp, &st_rf_split_i32, &OPS_MN);
pub const g_gemm_i8_64x128_sg8_bf16 = makeGraph("dense_gemm_i8_64x128_sg8_bf16", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_I8, VT_BF16, &ld_gemm_i8_64x128_sg8, &st_rf_plain_bf16, &OPS_MN);
pub const g_gemm_i8_64x128_sg8_f16 = makeGraph("dense_gemm_i8_64x128_sg8_f16", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_I8, VT_F16, &ld_gemm_i8_64x128_sg8, &st_rf_plain_f16, &OPS_MN);
pub const g_gemm_i8_64x128_sg8_f32 = makeGraph("dense_gemm_i8_64x128_sg8_f32", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_I8, VT_F32, &ld_gemm_i8_64x128_sg8, &st_rf_plain_f32, &OPS_MN);
pub const g_gemm_i8_64x128_sg8_sp = makeGraph("dense_gemm_i8_64x128_sg8_sp", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_I8, VT_I32, &ld_gemm_i8_64x128_sg8_sp, &st_rf_split_i32, &OPS_MN);
pub const g_gemm_i8_128x64_bf16 = makeGraph("dense_gemm_i8_128x64_bf16", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_I8, VT_BF16, &ld_gemm_i8_128x64, &st_rf_plain_bf16, &OPS_MN);
pub const g_gemm_i8_128x64_f16 = makeGraph("dense_gemm_i8_128x64_f16", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_I8, VT_F16, &ld_gemm_i8_128x64, &st_rf_plain_f16, &OPS_MN);
pub const g_gemm_i8_128x64_f32 = makeGraph("dense_gemm_i8_128x64_f32", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_I8, VT_F32, &ld_gemm_i8_128x64, &st_rf_plain_f32, &OPS_MN);
pub const g_gemm_i8_128x64_sp = makeGraph("dense_gemm_i8_128x64_sp", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_I8, VT_I32, &ld_gemm_i8_128x64_sp, &st_rf_split_i32, &OPS_MN);
pub const g_gemm_i8_128x128_bf16 = makeGraph("dense_gemm_i8_128x128_bf16", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_I8, VT_BF16, &ld_gemm_i8_128x128, &st_rf_plain_bf16, &OPS_MN);
pub const g_gemm_i8_128x128_f16 = makeGraph("dense_gemm_i8_128x128_f16", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_I8, VT_F16, &ld_gemm_i8_128x128, &st_rf_plain_f16, &OPS_MN);
pub const g_gemm_i8_128x128_f32 = makeGraph("dense_gemm_i8_128x128_f32", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_I8, VT_F32, &ld_gemm_i8_128x128, &st_rf_plain_f32, &OPS_MN);
pub const g_gemm_i8_128x128_sp = makeGraph("dense_gemm_i8_128x128_sp", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_I8, VT_I32, &ld_gemm_i8_128x128_sp, &st_rf_split_i32, &OPS_MN);
pub const g_gemm_i8_256x64_bf16 = makeGraph("dense_gemm_i8_256x64_bf16", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_I8, VT_BF16, &ld_gemm_i8_256x64, &st_rf_plain_bf16, &OPS_MN);
pub const g_gemm_i8_256x64_f16 = makeGraph("dense_gemm_i8_256x64_f16", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_I8, VT_F16, &ld_gemm_i8_256x64, &st_rf_plain_f16, &OPS_MN);
pub const g_gemm_i8_256x64_f32 = makeGraph("dense_gemm_i8_256x64_f32", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_I8, VT_F32, &ld_gemm_i8_256x64, &st_rf_plain_f32, &OPS_MN);
pub const g_gemm_i8_256x64_sp = makeGraph("dense_gemm_i8_256x64_sp", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_I8, VT_I32, &ld_gemm_i8_256x64_sp, &st_rf_split_i32, &OPS_MN);
pub const g_gemm_i8_256x128_bf16 = makeGraph("dense_gemm_i8_256x128_bf16", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_I8, VT_BF16, &ld_gemm_i8_256x128, &st_rf_plain_bf16, &OPS_MN);
pub const g_gemm_i8_256x128_f16 = makeGraph("dense_gemm_i8_256x128_f16", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_I8, VT_F16, &ld_gemm_i8_256x128, &st_rf_plain_f16, &OPS_MN);
pub const g_gemm_i8_256x128_f32 = makeGraph("dense_gemm_i8_256x128_f32", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_I8, VT_F32, &ld_gemm_i8_256x128, &st_rf_plain_f32, &OPS_MN);
pub const g_gemm_i8_256x128_sp = makeGraph("dense_gemm_i8_256x128_sp", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_I8, VT_I32, &ld_gemm_i8_256x128_sp, &st_rf_split_i32, &OPS_MN);
pub const g_gemm_i8_128x256_bf16 = makeGraph("dense_gemm_i8_128x256_bf16", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_I8, VT_BF16, &ld_gemm_i8_128x256, &st_rf_plain_bf16, &OPS_MN);
pub const g_gemm_i8_128x256_f16 = makeGraph("dense_gemm_i8_128x256_f16", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_I8, VT_F16, &ld_gemm_i8_128x256, &st_rf_plain_f16, &OPS_MN);
pub const g_gemm_i8_128x256_f32 = makeGraph("dense_gemm_i8_128x256_f32", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_I8, VT_F32, &ld_gemm_i8_128x256, &st_rf_plain_f32, &OPS_MN);
pub const g_gemm_i8_128x256_sp = makeGraph("dense_gemm_i8_128x256_sp", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_I8, VT_I32, &ld_gemm_i8_128x256_sp, &st_rf_split_i32, &OPS_MN);
pub const g_gemm_bf16_32x32_bf16 = makeGraph("dense_gemm_bf16_32x32_bf16", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_BF16, VT_BF16, &ld_gemm_bf16_32x32, &st_rf_plain_bf16, &OPS_MN);
pub const g_gemm_bf16_32x32_f16 = makeGraph("dense_gemm_bf16_32x32_f16", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_BF16, VT_F16, &ld_gemm_bf16_32x32, &st_rf_plain_f16, &OPS_MN);
pub const g_gemm_bf16_32x32_f32 = makeGraph("dense_gemm_bf16_32x32_f32", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_BF16, VT_F32, &ld_gemm_bf16_32x32, &st_rf_plain_f32, &OPS_MN);
pub const g_gemm_bf16_32x32_sp = makeGraph("dense_gemm_bf16_32x32_sp", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_BF16, VT_F32, &ld_gemm_bf16_32x32_sp, &st_rf_split_f32, &OPS_MN);
pub const g_gemm_bf16_64x128_bf16 = makeGraph("dense_gemm_bf16_64x128_bf16", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_BF16, VT_BF16, &ld_gemm_bf16_64x128, &st_rf_plain_bf16, &OPS_MN);
pub const g_gemm_bf16_64x128_f16 = makeGraph("dense_gemm_bf16_64x128_f16", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_BF16, VT_F16, &ld_gemm_bf16_64x128, &st_rf_plain_f16, &OPS_MN);
pub const g_gemm_bf16_64x128_f32 = makeGraph("dense_gemm_bf16_64x128_f32", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_BF16, VT_F32, &ld_gemm_bf16_64x128, &st_rf_plain_f32, &OPS_MN);
pub const g_gemm_bf16_64x128_sp = makeGraph("dense_gemm_bf16_64x128_sp", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_BF16, VT_F32, &ld_gemm_bf16_64x128_sp, &st_rf_split_f32, &OPS_MN);
pub const g_gemm_bf16_128x64_bf16 = makeGraph("dense_gemm_bf16_128x64_bf16", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_BF16, VT_BF16, &ld_gemm_bf16_128x64, &st_rf_plain_bf16, &OPS_MN);
pub const g_gemm_bf16_128x64_f16 = makeGraph("dense_gemm_bf16_128x64_f16", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_BF16, VT_F16, &ld_gemm_bf16_128x64, &st_rf_plain_f16, &OPS_MN);
pub const g_gemm_bf16_128x64_f32 = makeGraph("dense_gemm_bf16_128x64_f32", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_BF16, VT_F32, &ld_gemm_bf16_128x64, &st_rf_plain_f32, &OPS_MN);
pub const g_gemm_bf16_128x64_sp = makeGraph("dense_gemm_bf16_128x64_sp", "DenseInt8RfGemmCore", HDR_PKGE, 0, VT_BF16, VT_F32, &ld_gemm_bf16_128x64_sp, &st_rf_split_f32, &OPS_MN);

// ── 2. W8A8FoldSmemCore (`w8a8_fold.metal` mode 3, 6 graphs) ──
const ld_fold_smem_w0 = makeLoader("dense_fold_smem_w0_ld", "W8A8FoldSmemW0Loader", HDR_PKGE, VT_I8, &OPS_I8_SCALED);
const ld_fold_smem_w1 = makeLoader("dense_fold_smem_w1_ld", "W8A8FoldSmemW1Loader", HDR_PKGE, VT_I8, &OPS_I8_SCALED);

pub const g_fold_smem_w0_bf16 = makeGraph("dense_fold_smem_w0_bf16", "W8A8FoldSmemCore", HDR_PKGE, FOLD_SMEM_W0_BYTES, VT_I8, VT_BF16, &ld_fold_smem_w0, &st_rf_plain_bf16, &OPS_MN);
pub const g_fold_smem_w0_f16 = makeGraph("dense_fold_smem_w0_f16", "W8A8FoldSmemCore", HDR_PKGE, FOLD_SMEM_W0_BYTES, VT_I8, VT_F16, &ld_fold_smem_w0, &st_rf_plain_f16, &OPS_MN);
pub const g_fold_smem_w0_f32 = makeGraph("dense_fold_smem_w0_f32", "W8A8FoldSmemCore", HDR_PKGE, FOLD_SMEM_W0_BYTES, VT_I8, VT_F32, &ld_fold_smem_w0, &st_rf_plain_f32, &OPS_MN);
pub const g_fold_smem_w1_bf16 = makeGraph("dense_fold_smem_w1_bf16", "W8A8FoldSmemCore", HDR_PKGE, FOLD_SMEM_W1_BYTES, VT_I8, VT_BF16, &ld_fold_smem_w1, &st_rf_plain_bf16, &OPS_MN);
pub const g_fold_smem_w1_f16 = makeGraph("dense_fold_smem_w1_f16", "W8A8FoldSmemCore", HDR_PKGE, FOLD_SMEM_W1_BYTES, VT_I8, VT_F16, &ld_fold_smem_w1, &st_rf_plain_f16, &OPS_MN);
pub const g_fold_smem_w1_f32 = makeGraph("dense_fold_smem_w1_f32", "W8A8FoldSmemCore", HDR_PKGE, FOLD_SMEM_W1_BYTES, VT_I8, VT_F32, &ld_fold_smem_w1, &st_rf_plain_f32, &OPS_MN);

// ── 3. DenseInt8FoldCore extended (`gemm.metal` MODE 2, 45 graphs) ──
const FOLD_EXT_W0_32x32_SMEM: u32 = 16 * (32 + 32) * 4; // 4,096 B
const FOLD_EXT_W0_32x64_SMEM: u32 = 16 * (32 + 64) * 4; // 6,144 B
const FOLD_EXT_W0_64x64_SMEM: u32 = 16 * (64 + 64) * 4; // 8,192 B
const FOLD_EXT_W0_SMEM: u32 = 16 * (64 + 128) * 4; // 12,288 B
const FOLD_EXT_W0_256x64_SMEM: u32 = 16 * (256 + 64) * 4; // 20,480 B
const FOLD_EXT_W1_64_SMEM: u32 = 16 * 64 * 4; // 4,096 B
const FOLD_EXT_W1_128_SMEM: u32 = 16 * 128 * 4; // 8,192 B
const FOLD_EXT_W1_256_SMEM: u32 = 16 * 256 * 4; // 16,384 B

const ld_fext_32x32_w0 = makeLoader("dense_fext_32x32_w0_ld", "DenseFoldExt32x32W0Loader", HDR_HOOKS, VT_I8, &OPS_I8_SCALED);
const ld_fext_32x32_w0_sp = makeLoader("dense_fext_32x32_w0_sp_ld", "DenseFoldExt32x32W0SpLoader", HDR_HOOKS, VT_I8, &OPS_I8_SCALED);
const ld_fext_32x64_w0 = makeLoader("dense_fext_32x64_w0_ld", "DenseFoldExt32x64W0Loader", HDR_HOOKS, VT_I8, &OPS_I8_SCALED);
const ld_fext_32x64_w0_sp = makeLoader("dense_fext_32x64_w0_sp_ld", "DenseFoldExt32x64W0SpLoader", HDR_HOOKS, VT_I8, &OPS_I8_SCALED);
const ld_fext_64x32_w0 = makeLoader("dense_fext_64x32_w0_ld", "DenseFoldExt64x32W0Loader", HDR_HOOKS, VT_I8, &OPS_I8_SCALED);
const ld_fext_64x32_w0_sp = makeLoader("dense_fext_64x32_w0_sp_ld", "DenseFoldExt64x32W0SpLoader", HDR_HOOKS, VT_I8, &OPS_I8_SCALED);
const ld_fext_64x64_w0 = makeLoader("dense_fext_64x64_w0_ld", "DenseFoldExt64x64W0Loader", HDR_HOOKS, VT_I8, &OPS_I8_SCALED);
const ld_fext_64x64_w0_sp = makeLoader("dense_fext_64x64_w0_sp_ld", "DenseFoldExt64x64W0SpLoader", HDR_HOOKS, VT_I8, &OPS_I8_SCALED);
const ld_fext_64x128_w0 = makeLoader("dense_fext_64x128_w0_ld", "DenseFoldExt64x128W0Loader", HDR_HOOKS, VT_I8, &OPS_I8_SCALED);
const ld_fext_128x64_w0 = makeLoader("dense_fext_128x64_w0_ld", "DenseFoldExt128x64W0Loader", HDR_HOOKS, VT_I8, &OPS_I8_SCALED);
const ld_fext_256x64_w0 = makeLoader("dense_fext_256x64_w0_ld", "DenseFoldExt256x64W0Loader", HDR_HOOKS, VT_I8, &OPS_I8_SCALED);
const ld_fext_64x128_w1 = makeLoader("dense_fext_64x128_w1_ld", "DenseFoldExt64x128W1Loader", HDR_HOOKS, VT_I8, &OPS_I8_SCALED);
const ld_fext_128x64_w1 = makeLoader("dense_fext_128x64_w1_ld", "DenseFoldExt128x64W1Loader", HDR_HOOKS, VT_I8, &OPS_I8_SCALED);
const ld_fext_256x64_w1 = makeLoader("dense_fext_256x64_w1_ld", "DenseFoldExt256x64W1Loader", HDR_HOOKS, VT_I8, &OPS_I8_SCALED);
const ld_fext_64x128_w0_sp = makeLoader("dense_fext_64x128_w0_sp_ld", "DenseFoldExt64x128W0SpLoader", HDR_HOOKS, VT_I8, &OPS_I8_SCALED);
const ld_fext_128x64_w0_sp = makeLoader("dense_fext_128x64_w0_sp_ld", "DenseFoldExt128x64W0SpLoader", HDR_HOOKS, VT_I8, &OPS_I8_SCALED);
const ld_fext_256x64_w0_sp = makeLoader("dense_fext_256x64_w0_sp_ld", "DenseFoldExt256x64W0SpLoader", HDR_HOOKS, VT_I8, &OPS_I8_SCALED);
const ld_fext_64x128_w1_sp = makeLoader("dense_fext_64x128_w1_sp_ld", "DenseFoldExt64x128W1SpLoader", HDR_HOOKS, VT_I8, &OPS_I8_SCALED);
const ld_fext_128x64_w1_sp = makeLoader("dense_fext_128x64_w1_sp_ld", "DenseFoldExt128x64W1SpLoader", HDR_HOOKS, VT_I8, &OPS_I8_SCALED);
const ld_fext_256x64_w1_sp = makeLoader("dense_fext_256x64_w1_sp_ld", "DenseFoldExt256x64W1SpLoader", HDR_HOOKS, VT_I8, &OPS_I8_SCALED);

pub const g_fext_32x32_w0_bf16 = makeGraph("dense_fext_32x32_w0_bf16", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W0_32x32_SMEM, VT_I8, VT_BF16, &ld_fext_32x32_w0, &st_fold_bf16, &OPS_MNK);
pub const g_fext_32x32_w0_f16 = makeGraph("dense_fext_32x32_w0_f16", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W0_32x32_SMEM, VT_I8, VT_F16, &ld_fext_32x32_w0, &st_fold_f16, &OPS_MNK);
pub const g_fext_32x32_w0_f32 = makeGraph("dense_fext_32x32_w0_f32", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W0_32x32_SMEM, VT_I8, VT_F32, &ld_fext_32x32_w0, &st_fold_f32, &OPS_MNK);
pub const g_fext_32x32_w0_sp = makeGraph("dense_fext_32x32_w0_sp", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W0_32x32_SMEM, VT_I8, VT_F32, &ld_fext_32x32_w0_sp, &st_fold_split_f32, &OPS_MNK);
pub const g_fext_32x32_det5_bf16 = makeGraph("dense_fext_32x32_det5_bf16", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W0_32x32_SMEM, VT_I8, VT_BF16, &ld_fext_32x32_w0, &st_fold_det5_dn_bf16, &OPS_MNK);
pub const g_fext_32x64_w0_bf16 = makeGraph("dense_fext_32x64_w0_bf16", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W0_32x64_SMEM, VT_I8, VT_BF16, &ld_fext_32x64_w0, &st_fold_bf16, &OPS_MNK);
pub const g_fext_32x64_w0_f16 = makeGraph("dense_fext_32x64_w0_f16", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W0_32x64_SMEM, VT_I8, VT_F16, &ld_fext_32x64_w0, &st_fold_f16, &OPS_MNK);
pub const g_fext_32x64_w0_f32 = makeGraph("dense_fext_32x64_w0_f32", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W0_32x64_SMEM, VT_I8, VT_F32, &ld_fext_32x64_w0, &st_fold_f32, &OPS_MNK);
pub const g_fext_32x64_w0_sp = makeGraph("dense_fext_32x64_w0_sp", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W0_32x64_SMEM, VT_I8, VT_F32, &ld_fext_32x64_w0_sp, &st_fold_split_f32, &OPS_MNK);
pub const g_fext_64x32_w0_bf16 = makeGraph("dense_fext_64x32_w0_bf16", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W0_32x64_SMEM, VT_I8, VT_BF16, &ld_fext_64x32_w0, &st_fold_bf16, &OPS_MNK);
pub const g_fext_64x32_w0_f16 = makeGraph("dense_fext_64x32_w0_f16", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W0_32x64_SMEM, VT_I8, VT_F16, &ld_fext_64x32_w0, &st_fold_f16, &OPS_MNK);
pub const g_fext_64x32_w0_f32 = makeGraph("dense_fext_64x32_w0_f32", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W0_32x64_SMEM, VT_I8, VT_F32, &ld_fext_64x32_w0, &st_fold_f32, &OPS_MNK);
pub const g_fext_64x32_w0_sp = makeGraph("dense_fext_64x32_w0_sp", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W0_32x64_SMEM, VT_I8, VT_F32, &ld_fext_64x32_w0_sp, &st_fold_split_f32, &OPS_MNK);
pub const g_fext_64x32_det5_bf16 = makeGraph("dense_fext_64x32_det5_bf16", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W0_32x64_SMEM, VT_I8, VT_BF16, &ld_fext_64x32_w0, &st_fold_det5_dn_bf16, &OPS_MNK);
pub const g_fext_64x64_w0_bf16 = makeGraph("dense_fext_64x64_w0_bf16", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W0_64x64_SMEM, VT_I8, VT_BF16, &ld_fext_64x64_w0, &st_fold_bf16, &OPS_MNK);
pub const g_fext_64x64_w0_f16 = makeGraph("dense_fext_64x64_w0_f16", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W0_64x64_SMEM, VT_I8, VT_F16, &ld_fext_64x64_w0, &st_fold_f16, &OPS_MNK);
pub const g_fext_64x64_w0_f32 = makeGraph("dense_fext_64x64_w0_f32", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W0_64x64_SMEM, VT_I8, VT_F32, &ld_fext_64x64_w0, &st_fold_f32, &OPS_MNK);
pub const g_fext_64x64_w0_sp = makeGraph("dense_fext_64x64_w0_sp", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W0_64x64_SMEM, VT_I8, VT_F32, &ld_fext_64x64_w0_sp, &st_fold_split_f32, &OPS_MNK);
pub const g_fext_64x64_det5_bf16 = makeGraph("dense_fext_64x64_det5_bf16", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W0_64x64_SMEM, VT_I8, VT_BF16, &ld_fext_64x64_w0, &st_fold_det5_dn_bf16, &OPS_MNK);
pub const g_fext_64x128_w0_bf16 = makeGraph("dense_fext_64x128_w0_bf16", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W0_SMEM, VT_I8, VT_BF16, &ld_fext_64x128_w0, &st_fold_bf16, &OPS_MNK);
pub const g_fext_64x128_w0_f16 = makeGraph("dense_fext_64x128_w0_f16", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W0_SMEM, VT_I8, VT_F16, &ld_fext_64x128_w0, &st_fold_f16, &OPS_MNK);
pub const g_fext_64x128_w0_f32 = makeGraph("dense_fext_64x128_w0_f32", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W0_SMEM, VT_I8, VT_F32, &ld_fext_64x128_w0, &st_fold_f32, &OPS_MNK);
pub const g_fext_128x64_w0_bf16 = makeGraph("dense_fext_128x64_w0_bf16", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W0_SMEM, VT_I8, VT_BF16, &ld_fext_128x64_w0, &st_fold_bf16, &OPS_MNK);
pub const g_fext_128x64_w0_f16 = makeGraph("dense_fext_128x64_w0_f16", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W0_SMEM, VT_I8, VT_F16, &ld_fext_128x64_w0, &st_fold_f16, &OPS_MNK);
pub const g_fext_128x64_w0_f32 = makeGraph("dense_fext_128x64_w0_f32", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W0_SMEM, VT_I8, VT_F32, &ld_fext_128x64_w0, &st_fold_f32, &OPS_MNK);
pub const g_fext_256x64_w0_bf16 = makeGraph("dense_fext_256x64_w0_bf16", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W0_256x64_SMEM, VT_I8, VT_BF16, &ld_fext_256x64_w0, &st_fold_bf16, &OPS_MNK);
pub const g_fext_256x64_w0_f16 = makeGraph("dense_fext_256x64_w0_f16", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W0_256x64_SMEM, VT_I8, VT_F16, &ld_fext_256x64_w0, &st_fold_f16, &OPS_MNK);
pub const g_fext_256x64_w0_f32 = makeGraph("dense_fext_256x64_w0_f32", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W0_256x64_SMEM, VT_I8, VT_F32, &ld_fext_256x64_w0, &st_fold_f32, &OPS_MNK);
pub const g_fext_64x128_w1_bf16 = makeGraph("dense_fext_64x128_w1_bf16", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W1_64_SMEM, VT_I8, VT_BF16, &ld_fext_64x128_w1, &st_fold_wrow_bf16, &OPS_MNK);
pub const g_fext_64x128_w1_f16 = makeGraph("dense_fext_64x128_w1_f16", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W1_64_SMEM, VT_I8, VT_F16, &ld_fext_64x128_w1, &st_fold_wrow_f16, &OPS_MNK);
pub const g_fext_64x128_w1_f32 = makeGraph("dense_fext_64x128_w1_f32", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W1_64_SMEM, VT_I8, VT_F32, &ld_fext_64x128_w1, &st_fold_wrow_f32, &OPS_MNK);
pub const g_fext_128x64_w1_bf16 = makeGraph("dense_fext_128x64_w1_bf16", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W1_128_SMEM, VT_I8, VT_BF16, &ld_fext_128x64_w1, &st_fold_wrow_bf16, &OPS_MNK);
pub const g_fext_128x64_w1_f16 = makeGraph("dense_fext_128x64_w1_f16", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W1_128_SMEM, VT_I8, VT_F16, &ld_fext_128x64_w1, &st_fold_wrow_f16, &OPS_MNK);
pub const g_fext_128x64_w1_f32 = makeGraph("dense_fext_128x64_w1_f32", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W1_128_SMEM, VT_I8, VT_F32, &ld_fext_128x64_w1, &st_fold_wrow_f32, &OPS_MNK);
pub const g_fext_256x64_w1_bf16 = makeGraph("dense_fext_256x64_w1_bf16", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W1_256_SMEM, VT_I8, VT_BF16, &ld_fext_256x64_w1, &st_fold_wrow_bf16, &OPS_MNK);
pub const g_fext_256x64_w1_f16 = makeGraph("dense_fext_256x64_w1_f16", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W1_256_SMEM, VT_I8, VT_F16, &ld_fext_256x64_w1, &st_fold_wrow_f16, &OPS_MNK);
pub const g_fext_256x64_w1_f32 = makeGraph("dense_fext_256x64_w1_f32", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W1_256_SMEM, VT_I8, VT_F32, &ld_fext_256x64_w1, &st_fold_wrow_f32, &OPS_MNK);
pub const g_fext_64x128_w0_sp = makeGraph("dense_fext_64x128_w0_sp", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W0_SMEM, VT_I8, VT_F32, &ld_fext_64x128_w0_sp, &st_fold_split_f32, &OPS_MNK);
pub const g_fext_128x64_w0_sp = makeGraph("dense_fext_128x64_w0_sp", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W0_SMEM, VT_I8, VT_F32, &ld_fext_128x64_w0_sp, &st_fold_split_f32, &OPS_MNK);
pub const g_fext_256x64_w0_sp = makeGraph("dense_fext_256x64_w0_sp", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W0_256x64_SMEM, VT_I8, VT_F32, &ld_fext_256x64_w0_sp, &st_fold_split_f32, &OPS_MNK);
pub const g_fext_64x128_w1_sp = makeGraph("dense_fext_64x128_w1_sp", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W1_64_SMEM, VT_I8, VT_F32, &ld_fext_64x128_w1_sp, &st_fold_split_f32, &OPS_MNK);
pub const g_fext_128x64_w1_sp = makeGraph("dense_fext_128x64_w1_sp", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W1_128_SMEM, VT_I8, VT_F32, &ld_fext_128x64_w1_sp, &st_fold_split_f32, &OPS_MNK);
pub const g_fext_256x64_w1_sp = makeGraph("dense_fext_256x64_w1_sp", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W1_256_SMEM, VT_I8, VT_F32, &ld_fext_256x64_w1_sp, &st_fold_split_f32, &OPS_MNK);
pub const g_fext_64x128_det5_bf16 = makeGraph("dense_fext_64x128_det5_bf16", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W0_SMEM, VT_I8, VT_BF16, &ld_fext_64x128_w0, &st_fold_det5_dn_bf16, &OPS_MNK);
pub const g_fext_128x64_det5_bf16 = makeGraph("dense_fext_128x64_det5_bf16", "DenseInt8FoldCore", HDR_FOLD, FOLD_EXT_W0_SMEM, VT_I8, VT_BF16, &ld_fext_128x64_w0, &st_fold_det5_dn_bf16, &OPS_MNK);

// ── 4. DenseInt8NarrowCore extended (84 graphs) ──
const NarrowTileSpec = struct {
    tag: []const u8,
    loader_sym: []const u8,
    smem: u32,
    multi3: bool,
};

const NARROW_TILES = [_]NarrowTileSpec{
    // BM=16 (NSG in {1,2,4} via FC; BN=128 capped at NSG<=2)
    .{ .tag = "16x32", .loader_sym = "DenseNarrow16x32Loader", .smem = 3 * 16 * 32 * 4, .multi3 = false },
    .{ .tag = "16x64", .loader_sym = "DenseNarrow16x64Loader", .smem = 3 * 16 * 64 * 4, .multi3 = false },
    .{ .tag = "16x128", .loader_sym = "DenseNarrow16x128Loader", .smem = 1 * 16 * 128 * 4, .multi3 = false },
    .{ .tag = "16x32_m3", .loader_sym = "DenseNarrow16x32M3Loader", .smem = 3 * 16 * 32 * 4, .multi3 = true },
    .{ .tag = "16x64_m3", .loader_sym = "DenseNarrow16x64M3Loader", .smem = 3 * 16 * 64 * 4, .multi3 = true },
    .{ .tag = "16x128_m3", .loader_sym = "DenseNarrow16x128M3Loader", .smem = 1 * 16 * 128 * 4, .multi3 = true },
    // BM=32 (smem = 0)
    .{ .tag = "32x32_sg2", .loader_sym = "DenseNarrow32x32Sg2Loader", .smem = 0, .multi3 = false },
    .{ .tag = "32x32_sg4", .loader_sym = "DenseNarrow32x32Sg4Loader", .smem = 0, .multi3 = false },
    .{ .tag = "32x64_sg2", .loader_sym = "DenseNarrow32x64Sg2Loader", .smem = 0, .multi3 = false },
    .{ .tag = "32x64_sg4", .loader_sym = "DenseNarrow32x64Sg4Loader", .smem = 0, .multi3 = false },
    .{ .tag = "32x128_sg2", .loader_sym = "DenseNarrow32x128Sg2Loader", .smem = 0, .multi3 = false },
    .{ .tag = "32x128_sg4", .loader_sym = "DenseNarrow32x128Sg4Loader", .smem = 0, .multi3 = false },
    .{ .tag = "32x32_sg2_m3", .loader_sym = "DenseNarrow32x32Sg2M3Loader", .smem = 0, .multi3 = true },
    .{ .tag = "32x32_sg4_m3", .loader_sym = "DenseNarrow32x32Sg4M3Loader", .smem = 0, .multi3 = true },
    .{ .tag = "32x64_sg2_m3", .loader_sym = "DenseNarrow32x64Sg2M3Loader", .smem = 0, .multi3 = true },
    .{ .tag = "32x64_sg4_m3", .loader_sym = "DenseNarrow32x64Sg4M3Loader", .smem = 0, .multi3 = true },
    .{ .tag = "32x128_sg2_m3", .loader_sym = "DenseNarrow32x128Sg2M3Loader", .smem = 0, .multi3 = true },
    .{ .tag = "32x128_sg4_m3", .loader_sym = "DenseNarrow32x128Sg4M3Loader", .smem = 0, .multi3 = true },
    // BM=64 (smem = 0; 64x128 requires NSG=4)
    .{ .tag = "64x32_sg2", .loader_sym = "DenseNarrow64x32Sg2Loader", .smem = 0, .multi3 = false },
    .{ .tag = "64x32_sg4", .loader_sym = "DenseNarrow64x32Sg4Loader", .smem = 0, .multi3 = false },
    .{ .tag = "64x64_sg2", .loader_sym = "DenseNarrow64x64Sg2Loader", .smem = 0, .multi3 = false },
    .{ .tag = "64x64_sg4", .loader_sym = "DenseNarrow64x64Sg4Loader", .smem = 0, .multi3 = false },
    .{ .tag = "64x128_sg4", .loader_sym = "DenseNarrow64x128Sg4Loader", .smem = 0, .multi3 = false },
    .{ .tag = "64x32_sg2_m3", .loader_sym = "DenseNarrow64x32Sg2M3Loader", .smem = 0, .multi3 = true },
    .{ .tag = "64x32_sg4_m3", .loader_sym = "DenseNarrow64x32Sg4M3Loader", .smem = 0, .multi3 = true },
    .{ .tag = "64x64_sg2_m3", .loader_sym = "DenseNarrow64x64Sg2M3Loader", .smem = 0, .multi3 = true },
    .{ .tag = "64x64_sg4_m3", .loader_sym = "DenseNarrow64x64Sg4M3Loader", .smem = 0, .multi3 = true },
    .{ .tag = "64x128_sg4_m3", .loader_sym = "DenseNarrow64x128Sg4M3Loader", .smem = 0, .multi3 = true },
};

const OutSpec = struct { tag: []const u8, vt: c.ValueType, store: *const tree.KernelNode };
const NARROW_OUTS = [_]OutSpec{
    .{ .tag = "bf16", .vt = VT_BF16, .store = &st_narrow_bf16 },
    .{ .tag = "f16", .vt = VT_F16, .store = &st_narrow_f16 },
    .{ .tag = "f32", .vt = VT_F32, .store = &st_narrow_f32 },
};

pub const NARROW_EXT_GRAPHS: [NARROW_TILES.len * NARROW_OUTS.len]graphs.GraphEntry = blk: {
    @setEvalBranchQuota(500_000);
    var arr: [NARROW_TILES.len * NARROW_OUTS.len]graphs.GraphEntry = undefined;
    var k: usize = 0;
    for (NARROW_TILES) |t| {
        const ld = makeLoader(
            "dense_narrow_ext_" ++ t.tag ++ "_ld",
            t.loader_sym,
            HDR_HOOKS,
            VT_I8,
            if (t.multi3) &OPS_NARROW_M3 else &OPS_NARROW_1,
        );
        for (NARROW_OUTS) |o| {
            arr[k] = .{
                .graph = makeGraph(
                    "dense_narrow_ext_" ++ t.tag ++ "_" ++ o.tag,
                    "DenseInt8NarrowCore",
                    HDR_NARROW,
                    t.smem,
                    VT_I8,
                    o.vt,
                    &ld,
                    o.store,
                    if (t.multi3) &OPS_MNK_M3 else &OPS_MNK,
                ),
            };
            k += 1;
        }
    }
    break :blk arr;
};

// ── 5. DenseInt8NarrowCore fused (`hint8_decode_narrow` NARROW_OP 3, 9 graphs, unified single body) ──
const OPS_NF_BF16 = [_]c.OperandDecl{ roBuf("x", VT_BF16), roBuf("wq", VT_I8), roBuf("ws", VT_F32) };
const OPS_NF_F16 = [_]c.OperandDecl{ roBuf("x", VT_F16), roBuf("wq", VT_I8), roBuf("ws", VT_F32) };
const OPS_NF_F32 = [_]c.OperandDecl{ roBuf("x", VT_F32), roBuf("wq", VT_I8), roBuf("ws", VT_F32) };

const ld_nf_bf16 = makeLoader("dense_nf_bf16_ld", "DenseNarrowFusedBf16Loader", HDR_NARROW, VT_BF16, &OPS_NF_BF16);
const ld_nf_f16 = makeLoader("dense_nf_f16_ld", "DenseNarrowFusedF16Loader", HDR_NARROW, VT_F16, &OPS_NF_F16);
const ld_nf_f32 = makeLoader("dense_nf_f32_ld", "DenseNarrowFusedF32Loader", HDR_NARROW, VT_F32, &OPS_NF_F32);

const st_narrow_wrow_bf16 = makeStore("dense_narrow_wrow_bf16_store", "DenseNarrowWrowBf16Store", HDR_HOOKS, VT_BF16, &.{woBuf("y", VT_BF16)});
const st_narrow_wrow_f16 = makeStore("dense_narrow_wrow_f16_store", "DenseNarrowWrowF16Store", HDR_HOOKS, VT_F16, &.{woBuf("y", VT_F16)});
const st_narrow_wrow_f32 = makeStore("dense_narrow_wrow_f32_store", "DenseNarrowWrowF32Store", HDR_HOOKS, VT_F32, &.{woBuf("y", VT_F32)});

pub const g_nf_bf16_bf16 = makeGraph("dense_nf_bf16_bf16", "DenseInt8NarrowCore", HDR_NARROW, NARROW_FUSED_SMEM_BYTES, VT_BF16, VT_BF16, &ld_nf_bf16, &st_narrow_wrow_bf16, &OPS_MNK);
pub const g_nf_bf16_f16 = makeGraph("dense_nf_bf16_f16", "DenseInt8NarrowCore", HDR_NARROW, NARROW_FUSED_SMEM_BYTES, VT_BF16, VT_F16, &ld_nf_bf16, &st_narrow_wrow_f16, &OPS_MNK);
pub const g_nf_bf16_f32 = makeGraph("dense_nf_bf16_f32", "DenseInt8NarrowCore", HDR_NARROW, NARROW_FUSED_SMEM_BYTES, VT_BF16, VT_F32, &ld_nf_bf16, &st_narrow_wrow_f32, &OPS_MNK);
pub const g_nf_f16_bf16 = makeGraph("dense_nf_f16_bf16", "DenseInt8NarrowCore", HDR_NARROW, NARROW_FUSED_SMEM_BYTES, VT_F16, VT_BF16, &ld_nf_f16, &st_narrow_wrow_bf16, &OPS_MNK);
pub const g_nf_f16_f16 = makeGraph("dense_nf_f16_f16", "DenseInt8NarrowCore", HDR_NARROW, NARROW_FUSED_SMEM_BYTES, VT_F16, VT_F16, &ld_nf_f16, &st_narrow_wrow_f16, &OPS_MNK);
pub const g_nf_f16_f32 = makeGraph("dense_nf_f16_f32", "DenseInt8NarrowCore", HDR_NARROW, NARROW_FUSED_SMEM_BYTES, VT_F16, VT_F32, &ld_nf_f16, &st_narrow_wrow_f32, &OPS_MNK);
pub const g_nf_f32_bf16 = makeGraph("dense_nf_f32_bf16", "DenseInt8NarrowCore", HDR_NARROW, NARROW_FUSED_SMEM_BYTES, VT_F32, VT_BF16, &ld_nf_f32, &st_narrow_wrow_bf16, &OPS_MNK);
pub const g_nf_f32_f16 = makeGraph("dense_nf_f32_f16", "DenseInt8NarrowCore", HDR_NARROW, NARROW_FUSED_SMEM_BYTES, VT_F32, VT_F16, &ld_nf_f32, &st_narrow_wrow_f16, &OPS_MNK);
pub const g_nf_f32_f32 = makeGraph("dense_nf_f32_f32", "DenseInt8NarrowCore", HDR_NARROW, NARROW_FUSED_SMEM_BYTES, VT_F32, VT_F32, &ld_nf_f32, &st_narrow_wrow_f32, &OPS_MNK);

pub const MnParams = params.HostParamsType(g_gemm_i8_64x128_bf16.single);
pub const MnkParams = params.HostParamsType(g_nf_bf16_bf16.single);
pub const MnkM3Params = params.HostParamsType(NARROW_EXT_GRAPHS[9].graph.single);

pub const BASE_PKG_E_GRAPHS = [_]graphs.GraphEntry{
    .{ .graph = g_gemm_i8_32x128_bf16 },
    .{ .graph = g_gemm_i8_32x128_f16 },
    .{ .graph = g_gemm_i8_32x128_f32 },
    .{ .graph = g_gemm_i8_32x128_sp },
    .{ .graph = g_gemm_i8_64x128_bf16 },
    .{ .graph = g_gemm_i8_64x128_f16 },
    .{ .graph = g_gemm_i8_64x128_f32 },
    .{ .graph = g_gemm_i8_64x128_sp },
    .{ .graph = g_gemm_i8_64x128_sg8_bf16 },
    .{ .graph = g_gemm_i8_64x128_sg8_f16 },
    .{ .graph = g_gemm_i8_64x128_sg8_f32 },
    .{ .graph = g_gemm_i8_64x128_sg8_sp },
    .{ .graph = g_gemm_i8_128x64_bf16 },
    .{ .graph = g_gemm_i8_128x64_f16 },
    .{ .graph = g_gemm_i8_128x64_f32 },
    .{ .graph = g_gemm_i8_128x64_sp },
    .{ .graph = g_gemm_i8_128x128_bf16 },
    .{ .graph = g_gemm_i8_128x128_f16 },
    .{ .graph = g_gemm_i8_128x128_f32 },
    .{ .graph = g_gemm_i8_128x128_sp },
    .{ .graph = g_gemm_i8_256x64_bf16 },
    .{ .graph = g_gemm_i8_256x64_f16 },
    .{ .graph = g_gemm_i8_256x64_f32 },
    .{ .graph = g_gemm_i8_256x64_sp },
    .{ .graph = g_gemm_i8_256x128_bf16 },
    .{ .graph = g_gemm_i8_256x128_f16 },
    .{ .graph = g_gemm_i8_256x128_f32 },
    .{ .graph = g_gemm_i8_256x128_sp },
    .{ .graph = g_gemm_i8_128x256_bf16 },
    .{ .graph = g_gemm_i8_128x256_f16 },
    .{ .graph = g_gemm_i8_128x256_f32 },
    .{ .graph = g_gemm_i8_128x256_sp },
    .{ .graph = g_gemm_bf16_32x32_bf16 },
    .{ .graph = g_gemm_bf16_32x32_f16 },
    .{ .graph = g_gemm_bf16_32x32_f32 },
    .{ .graph = g_gemm_bf16_32x32_sp },
    .{ .graph = g_gemm_bf16_64x128_bf16 },
    .{ .graph = g_gemm_bf16_64x128_f16 },
    .{ .graph = g_gemm_bf16_64x128_f32 },
    .{ .graph = g_gemm_bf16_64x128_sp },
    .{ .graph = g_gemm_bf16_128x64_bf16 },
    .{ .graph = g_gemm_bf16_128x64_f16 },
    .{ .graph = g_gemm_bf16_128x64_f32 },
    .{ .graph = g_gemm_bf16_128x64_sp },
    .{ .graph = g_fold_smem_w0_bf16 },
    .{ .graph = g_fold_smem_w0_f16 },
    .{ .graph = g_fold_smem_w0_f32 },
    .{ .graph = g_fold_smem_w1_bf16 },
    .{ .graph = g_fold_smem_w1_f16 },
    .{ .graph = g_fold_smem_w1_f32 },
    .{ .graph = g_fext_32x32_w0_bf16 },
    .{ .graph = g_fext_32x32_w0_f16 },
    .{ .graph = g_fext_32x32_w0_f32 },
    .{ .graph = g_fext_32x32_w0_sp },
    .{ .graph = g_fext_32x32_det5_bf16 },
    .{ .graph = g_fext_32x64_w0_bf16 },
    .{ .graph = g_fext_32x64_w0_f16 },
    .{ .graph = g_fext_32x64_w0_f32 },
    .{ .graph = g_fext_32x64_w0_sp },
    .{ .graph = g_fext_64x32_w0_bf16 },
    .{ .graph = g_fext_64x32_w0_f16 },
    .{ .graph = g_fext_64x32_w0_f32 },
    .{ .graph = g_fext_64x32_w0_sp },
    .{ .graph = g_fext_64x32_det5_bf16 },
    .{ .graph = g_fext_64x64_w0_bf16 },
    .{ .graph = g_fext_64x64_w0_f16 },
    .{ .graph = g_fext_64x64_w0_f32 },
    .{ .graph = g_fext_64x64_w0_sp },
    .{ .graph = g_fext_64x64_det5_bf16 },
    .{ .graph = g_fext_64x128_w0_bf16 },
    .{ .graph = g_fext_64x128_w0_f16 },
    .{ .graph = g_fext_64x128_w0_f32 },
    .{ .graph = g_fext_128x64_w0_bf16 },
    .{ .graph = g_fext_128x64_w0_f16 },
    .{ .graph = g_fext_128x64_w0_f32 },
    .{ .graph = g_fext_256x64_w0_bf16 },
    .{ .graph = g_fext_256x64_w0_f16 },
    .{ .graph = g_fext_256x64_w0_f32 },
    .{ .graph = g_fext_64x128_w1_bf16 },
    .{ .graph = g_fext_64x128_w1_f16 },
    .{ .graph = g_fext_64x128_w1_f32 },
    .{ .graph = g_fext_128x64_w1_bf16 },
    .{ .graph = g_fext_128x64_w1_f16 },
    .{ .graph = g_fext_128x64_w1_f32 },
    .{ .graph = g_fext_256x64_w1_bf16 },
    .{ .graph = g_fext_256x64_w1_f16 },
    .{ .graph = g_fext_256x64_w1_f32 },
    .{ .graph = g_fext_64x128_w0_sp },
    .{ .graph = g_fext_128x64_w0_sp },
    .{ .graph = g_fext_256x64_w0_sp },
    .{ .graph = g_fext_64x128_w1_sp },
    .{ .graph = g_fext_128x64_w1_sp },
    .{ .graph = g_fext_256x64_w1_sp },
    .{ .graph = g_fext_64x128_det5_bf16 },
    .{ .graph = g_fext_128x64_det5_bf16 },
    .{ .graph = g_nf_bf16_bf16 },
    .{ .graph = g_nf_bf16_f16 },
    .{ .graph = g_nf_bf16_f32 },
    .{ .graph = g_nf_f16_bf16 },
    .{ .graph = g_nf_f16_f16 },
    .{ .graph = g_nf_f16_f32 },
    .{ .graph = g_nf_f32_bf16 },
    .{ .graph = g_nf_f32_f16 },
    .{ .graph = g_nf_f32_f32 },
};

pub const PKG_E_GRAPHS = BASE_PKG_E_GRAPHS ++ NARROW_EXT_GRAPHS;
