// SPDX-License-Identifier: Apache-2.0
//! Composable Dense B256F Int8 NAX GEMM Metal 4.0 KGDAG graphs (`turbonax_dense_int8`).
//!
//! Single-owner geometry constants and KGDAG definitions covering all 17 recorded served
//! Qwen4 dense INT8xINT8 GEMM rows:
//!   - `DenseInt8FoldCore` (`src/kernels/gemm.metal` MODE 2, FB=256, WROW=0, SPLIT=1, 16 rows):
//!       1. `dense_i8_fold_128x64_sg8_s3_bf16`    (7 rows: L139, L140, L180, L227, L354, L364, L777)
//!       2. `dense_i8_fold_64x128_sg8_s3_2d_bf16` (4 rows: L214, L216, L276, L781)
//!       3. `dense_i8_fold_64x128_sg8_s4_2d_bf16` (1 row:  L228)
//!       4. `dense_i8_fold_64x128_sg8_s0_bf16`    (4 rows: L312, L778, L779, L780)
//!   - `DenseInt8NarrowCore` (`src/w8a8/hint8_decode_narrow.metal` NARROW_OP 1, IS_BLOCK=1,
//!     WS_BLK_MAJOR=1, BM=16, BN=64, NSG=4, 1 served row + block-major xs variant):
//!       5. `dense_i8_narrow_16x64_sg4_bf16`      (1 row:  L188, row-major xs [M, K/256])
//!       6. `dense_i8_narrow_16x64_sg4_xsbm_bf16` (zero-copy block-major xs [K/256, M])

const std = @import("std");
const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;

pub const DenseShapeNk = struct { n: u32, k: u32 };

pub const FB_BLOCK: u32 = 256;
pub const FOLD_NSG: u32 = 8;
pub const FOLD_TG_THREADS: u32 = FOLD_NSG * 32; // 256
pub const FOLD_MIN_M: u32 = 1;
pub const FOLD_MAX_M: u32 = 70_892; // max recorded served M (L354)
/// Scale staging of `DenseInt8FoldCore`: all K-blocks up to 16, else chunks of 8 (`kSgB`).
pub fn foldSmemBytes(k_dim: u32) u32 {
    const n_blocks = k_dim / FB_BLOCK;
    return (if (n_blocks <= 16) n_blocks else 8) * (128 + 64) * 4;
}
pub fn foldSplitSmemBytes(k_dim: u32, n_splits: u32) u32 {
    return ((k_dim / n_splits) / FB_BLOCK) * (128 + 64) * 4;
}
pub const SPLITK_REDUCE_TG_THREADS: u32 = 256;
pub const SPLITK_MIN_SPLITS: u32 = 2;
pub const SPLITK_MAX_SPLITS: u32 = 16;
/// Single-owner served `(N, K)` domain for `DenseInt8FoldCore` (all 16 recorded served rows).
pub const FOLD_SUPPORTED_SHAPES = [_]DenseShapeNk{
    .{ .n = 1664, .k = 2048 },
    .{ .n = 2048, .k = 512 },
    .{ .n = 2048, .k = 2048 },
    .{ .n = 2048, .k = 4096 },
    .{ .n = 9856, .k = 2048 },
    .{ .n = 10240, .k = 1024 },
    .{ .n = 10240, .k = 2048 },
    .{ .n = 12288, .k = 2048 },
};
/// K of DeepSeek's LM head and draft head: F32 output, any N (the draft vocabulary sets it).
pub const FOLD_F32_K = [_]u32{ 5120, 7168 };

pub const NARROW_BM: u32 = 16;
pub const NARROW_BN: u32 = 64;
pub const NARROW_NSG: u32 = 4;
pub const NARROW_TG_THREADS: u32 = NARROW_NSG * 32; // 128
pub const NARROW_MIN_M: u32 = 1;
pub const NARROW_MAX_M: u32 = 32; // max recorded served M (L188)
/// Single-owner served `(N, K)` domain for `DenseInt8NarrowCore` (served L188).
pub const NARROW_SUPPORTED_SHAPES = [_]DenseShapeNk{
    .{ .n = 9856, .k = 2048 },
    .{ .n = 10240, .k = 2048 },
    .{ .n = 12288, .k = 2048 },
};
pub const NARROW_SMEM_BYTES: u32 = (NARROW_NSG - 1) * NARROW_BM * NARROW_BN * 4; // 12,288 B

pub const GraphEntry = struct {
    graph: tree.Graph,
};

const ALL_DTYPES = [_]c.DType{ .float32, .bfloat16, .float16, .int8, .int32, .uint32 };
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
    .max_buffers = 8,
};

const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };
const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_F16: c.ValueType = .{ .dtype = .float16 };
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
    .row_len = true,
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

fn scalarU32(comptime name: []const u8) c.OperandDecl {
    return .{
        .name = name,
        .spec = .scalar_u32,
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

pub const DenseFoldParams = params.HostParamsType(graph_dense_i8_fold_128x64_sg8_s3_k512_bf16.single);

pub const DenseNarrowParams = params.HostParamsType(graph_dense_i8_narrow_16x64_sg4_bf16.single);

pub const DenseSplitKReduceParams = params.HostParamsType(graph_dense_splitk_reduce_f32_bf16.single);

const TILES_DENSE = [_]c.TileShape{.{ .m = 1, .n = FB_BLOCK, .k = FB_BLOCK }};

const DENSE_MAP_SLOTS: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_DENSE,
        .accepted_type_pairs = &.{.{ .in = VT_I8, .out = VT_F32 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_DENSE,
        .accepted_type_pairs = &.{
            .{ .in = VT_F32, .out = VT_BF16 },
            .{ .in = VT_F32, .out = VT_F32 },
        },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

const SPLITK_REDUCE_F32_SLOTS: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_DENSE,
        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_DENSE,
        .accepted_type_pairs = &.{
            .{ .in = VT_F32, .out = VT_BF16 },
            .{ .in = VT_F32, .out = VT_F16 },
            .{ .in = VT_F32, .out = VT_F32 },
        },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

const SPLITK_REDUCE_I32_SLOTS: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_DENSE,
        .accepted_type_pairs = &.{.{ .in = VT_I32, .out = VT_I32 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_DENSE,
        .accepted_type_pairs = &.{
            .{ .in = VT_I32, .out = VT_BF16 },
            .{ .in = VT_I32, .out = VT_F16 },
            .{ .in = VT_I32, .out = VT_F32 },
        },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

fn makeLoaderNode(
    comptime id: []const u8,
    comptime cpp_symbol: []const u8,
    comptime operands: []const c.OperandDecl,
) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_DENSE,
            .type_pairs = &.{.{ .in = VT_I8, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = operands,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = FB_BLOCK,
            .cpp_symbol = cpp_symbol,
            .cpp_header = "dense_int8/dense_int8_hooks.qkh.hpp",
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

fn makeStoreNode(
    comptime id: []const u8,
    comptime cpp_symbol: []const u8,
    comptime out_vt: c.ValueType,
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
            .operands = &.{woBuf("y", out_vt)},
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = FB_BLOCK,
            .cpp_symbol = cpp_symbol,
            .cpp_header = "dense_int8/dense_int8_hooks.qkh.hpp",
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

const FOLD_IN_OPS = [_]c.OperandDecl{
    roBuf("x", VT_I8),
    roBuf("w", VT_I8),
    roBuf("xs", VT_F32),
    roBuf("ws", VT_F32),
};

const NARROW_IN_OPS = [_]c.OperandDecl{
    roBuf("xq", VT_I8),
    roBuf("wq", VT_I8),
    roBuf("xs", VT_F32),
    roBuf("ws", VT_F32),
};

pub const node_fold_128x64_s3_k512 = makeLoaderNode("dense_fold_128x64_s3_k512_loader", "DenseFold128x64S3K512Loader", &FOLD_IN_OPS);
pub const node_fold_128x64_s3_k2048 = makeLoaderNode("dense_fold_128x64_s3_k2048_loader", "DenseFold128x64S3K2048Loader", &FOLD_IN_OPS);
pub const node_fold_128x64_s3_k4096 = makeLoaderNode("dense_fold_128x64_s3_k4096_loader", "DenseFold128x64S3K4096Loader", &FOLD_IN_OPS);
pub const node_fold_64x128_s3_2d_k512 = makeLoaderNode("dense_fold_64x128_s3_2d_k512_loader", "DenseFold64x128S3_2DK512Loader", &FOLD_IN_OPS);
pub const node_fold_64x128_s3_2d_k1024 = makeLoaderNode("dense_fold_64x128_s3_2d_k1024_loader", "DenseFold64x128S3_2DK1024Loader", &FOLD_IN_OPS);
pub const node_fold_64x128_s3_2d_k2048 = makeLoaderNode("dense_fold_64x128_s3_2d_k2048_loader", "DenseFold64x128S3_2DK2048Loader", &FOLD_IN_OPS);
pub const node_fold_64x128_s3_2d_k4096 = makeLoaderNode("dense_fold_64x128_s3_2d_k4096_loader", "DenseFold64x128S3_2DK4096Loader", &FOLD_IN_OPS);
pub const node_fold_64x128_s4_2d_k2048 = makeLoaderNode("dense_fold_64x128_s4_2d_k2048_loader", "DenseFold64x128S4_2DK2048Loader", &FOLD_IN_OPS);
pub const node_fold_64x128_s0_k1024 = makeLoaderNode("dense_fold_64x128_s0_k1024_loader", "DenseFold64x128S0K1024Loader", &FOLD_IN_OPS);
pub const node_fold_64x128_s0_k2048 = makeLoaderNode("dense_fold_64x128_s0_k2048_loader", "DenseFold64x128S0K2048Loader", &FOLD_IN_OPS);
pub const node_fold_store_bf16 = makeStoreNode("dense_fold_bf16_store", "DenseFoldBf16Store", VT_BF16);

pub const node_fold_64x128_s0_k5120 = makeLoaderNode("dense_fold_64x128_s0_k5120_loader", "DenseFold64x128S0K5120Loader", &FOLD_IN_OPS);
pub const node_fold_64x128_s0_k7168 = makeLoaderNode("dense_fold_64x128_s0_k7168_loader", "DenseFold64x128S0K7168Loader", &FOLD_IN_OPS);
pub const node_fold_128x64_s3_k5120 = makeLoaderNode("dense_fold_128x64_s3_k5120_loader", "DenseFold128x64S3K5120Loader", &FOLD_IN_OPS);
pub const node_fold_128x64_s3_k7168 = makeLoaderNode("dense_fold_128x64_s3_k7168_loader", "DenseFold128x64S3K7168Loader", &FOLD_IN_OPS);
pub const node_fold_store_f32 = makeStoreNode("dense_fold_f32_store", "DenseFoldF32Store", VT_F32);

pub const node_fold_128x64_s3_k2048_sp2 = makeLoaderNode("dense_fold_128x64_s3_k2048_sp2_loader", "DenseFold128x64S3K2048Sp2Loader", &FOLD_IN_OPS);
pub const node_fold_128x64_s3_k4096_sp2 = makeLoaderNode("dense_fold_128x64_s3_k4096_sp2_loader", "DenseFold128x64S3K4096Sp2Loader", &FOLD_IN_OPS);
pub const node_fold_128x64_s3_k2048_sp4 = makeLoaderNode("dense_fold_128x64_s3_k2048_sp4_loader", "DenseFold128x64S3K2048Sp4Loader", &FOLD_IN_OPS);
pub const node_fold_128x64_s3_k4096_sp4 = makeLoaderNode("dense_fold_128x64_s3_k4096_sp4_loader", "DenseFold128x64S3K4096Sp4Loader", &FOLD_IN_OPS);
pub const node_fold_64x128_s3_2d_k1024_sp2 = makeLoaderNode("dense_fold_64x128_s3_2d_k1024_sp2_loader", "DenseFold64x128S3_2DK1024Sp2Loader", &FOLD_IN_OPS);
pub const node_fold_64x128_s3_2d_k2048_sp2 = makeLoaderNode("dense_fold_64x128_s3_2d_k2048_sp2_loader", "DenseFold64x128S3_2DK2048Sp2Loader", &FOLD_IN_OPS);
pub const node_fold_64x128_s3_2d_k4096_sp2 = makeLoaderNode("dense_fold_64x128_s3_2d_k4096_sp2_loader", "DenseFold64x128S3_2DK4096Sp2Loader", &FOLD_IN_OPS);
pub const node_fold_64x128_s3_2d_k2048_sp4 = makeLoaderNode("dense_fold_64x128_s3_2d_k2048_sp4_loader", "DenseFold64x128S3_2DK2048Sp4Loader", &FOLD_IN_OPS);
pub const node_fold_64x128_s3_2d_k4096_sp4 = makeLoaderNode("dense_fold_64x128_s3_2d_k4096_sp4_loader", "DenseFold64x128S3_2DK4096Sp4Loader", &FOLD_IN_OPS);
pub const node_fold_64x128_s0_k1024_sp2 = makeLoaderNode("dense_fold_64x128_s0_k1024_sp2_loader", "DenseFold64x128S0K1024Sp2Loader", &FOLD_IN_OPS);
pub const node_fold_64x128_s0_k2048_sp2 = makeLoaderNode("dense_fold_64x128_s0_k2048_sp2_loader", "DenseFold64x128S0K2048Sp2Loader", &FOLD_IN_OPS);
pub const node_fold_64x128_s0_k2048_sp4 = makeLoaderNode("dense_fold_64x128_s0_k2048_sp4_loader", "DenseFold64x128S0K2048Sp4Loader", &FOLD_IN_OPS);

pub const node_fold_store_split_f32: tree.KernelNode = tree.KernelNode.init(
    "dense_fold_split_f32_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_DENSE,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{woBuf("part", VT_F32)},
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = FB_BLOCK,
        .cpp_symbol = "DenseFoldSplitF32Store",
        .cpp_header = "dense_int8/dense_int8_hooks.qkh.hpp",
    },
    refStub("dense_fold_split_f32_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

fn makeSplitKReduceLoaderNode(
    comptime id: []const u8,
    comptime cpp_symbol: []const u8,
    comptime vt: c.ValueType,
) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_DENSE,
            .type_pairs = &.{.{ .in = vt, .out = vt }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{roBuf("part", vt)},
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = FB_BLOCK,
            .cpp_symbol = cpp_symbol,
            .cpp_header = "dense_int8/dense_splitk_reduce_core.qkh.hpp",
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

fn makeSplitKReduceStoreNode(
    comptime id: []const u8,
    comptime cpp_symbol: []const u8,
    comptime in_vt: c.ValueType,
    comptime out_vt: c.ValueType,
    comptime operands: []const c.OperandDecl,
) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_DENSE,
            .type_pairs = &.{.{ .in = in_vt, .out = out_vt }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = operands,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = FB_BLOCK,
            .cpp_symbol = cpp_symbol,
            .cpp_header = "dense_int8/dense_splitk_reduce_core.qkh.hpp",
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

pub const node_splitk_part_f32_loader = makeSplitKReduceLoaderNode("dense_splitk_part_f32_loader", "SplitKPartF32Loader", VT_F32);
pub const node_splitk_part_i32_loader = makeSplitKReduceLoaderNode("dense_splitk_part_i32_loader", "SplitKPartI32Loader", VT_I32);

pub const node_splitk_plain_bf16_store = makeSplitKReduceStoreNode("dense_splitk_plain_bf16_store", "SplitKReducePlainBf16Store", VT_F32, VT_BF16, &.{woBuf("y", VT_BF16)});
pub const node_splitk_plain_f16_store = makeSplitKReduceStoreNode("dense_splitk_plain_f16_store", "SplitKReducePlainF16Store", VT_F32, VT_F16, &.{woBuf("y", VT_F16)});
pub const node_splitk_plain_f32_store = makeSplitKReduceStoreNode("dense_splitk_plain_f32_store", "SplitKReducePlainF32Store", VT_F32, VT_F32, &.{woBuf("y", VT_F32)});

pub const node_splitk_wrow_bf16_store = makeSplitKReduceStoreNode("dense_splitk_wrow_bf16_store", "SplitKReduceWrowBf16Store", VT_F32, VT_BF16, &.{ roBuf("ws", VT_F32), woBuf("y", VT_BF16) });
pub const node_splitk_wrow_f16_store = makeSplitKReduceStoreNode("dense_splitk_wrow_f16_store", "SplitKReduceWrowF16Store", VT_F32, VT_F16, &.{ roBuf("ws", VT_F32), woBuf("y", VT_F16) });
pub const node_splitk_wrow_f32_store = makeSplitKReduceStoreNode("dense_splitk_wrow_f32_store", "SplitKReduceWrowF32Store", VT_F32, VT_F32, &.{ roBuf("ws", VT_F32), woBuf("y", VT_F32) });

pub const node_splitk_i32_scale_bf16_store = makeSplitKReduceStoreNode("dense_splitk_i32_scale_bf16_store", "SplitKReduceI32ScaleBf16Store", VT_I32, VT_BF16, &.{ roBuf("xs", VT_F32), roBuf("ws", VT_F32), woBuf("y", VT_BF16) });
pub const node_splitk_i32_scale_f16_store = makeSplitKReduceStoreNode("dense_splitk_i32_scale_f16_store", "SplitKReduceI32ScaleF16Store", VT_I32, VT_F16, &.{ roBuf("xs", VT_F32), roBuf("ws", VT_F32), woBuf("y", VT_F16) });
pub const node_splitk_i32_scale_f32_store = makeSplitKReduceStoreNode("dense_splitk_i32_scale_f32_store", "SplitKReduceI32ScaleF32Store", VT_I32, VT_F32, &.{ roBuf("xs", VT_F32), roBuf("ws", VT_F32), woBuf("y", VT_F32) });

pub const node_narrow_row_xs = makeLoaderNode("dense_narrow_row_xs_loader", "DenseNarrowRowXsLoader", &NARROW_IN_OPS);
pub const node_narrow_blk_xs = makeLoaderNode("dense_narrow_blk_xs_loader", "DenseNarrowBlkXsLoader", &NARROW_IN_OPS);
pub const node_narrow_store_bf16 = makeStoreNode("dense_narrow_bf16_store", "DenseNarrowBf16Store", VT_BF16);

fn makeDenseGraph(
    comptime id: []const u8,
    comptime cpp_symbol: []const u8,
    comptime cpp_header: []const u8,
    comptime smem_bytes: u32,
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
                    .supported_tiles = &TILES_DENSE,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{ scalarU32("m_rows"), scalarU32("n_cols"), scalarU32("k_dim") },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = FB_BLOCK,
                    .cpp_symbol = cpp_symbol,
                    .cpp_header = cpp_header,
                },
                ROOT_OPERAND_CONSTRAINTS,
                smem_bytes,
                refStub(id),
                METAL_ONLY_BACKEND,
                .{ .in = in_node, .store = store_node },
                DENSE_MAP_SLOTS,
            ),
        },
    };
}

pub const graph_dense_i8_fold_128x64_sg8_s3_k512_bf16 = makeDenseGraph(
    "dense_i8_fold_128x64_sg8_s3_k512_bf16",
    "DenseInt8FoldCore",
    "dense_int8/dense_int8_fold_core.qkh.hpp",
    foldSmemBytes(512),
    &node_fold_128x64_s3_k512,
    &node_fold_store_bf16,
);

pub const graph_dense_i8_fold_128x64_sg8_s3_k2048_bf16 = makeDenseGraph(
    "dense_i8_fold_128x64_sg8_s3_k2048_bf16",
    "DenseInt8FoldCore",
    "dense_int8/dense_int8_fold_core.qkh.hpp",
    foldSmemBytes(2048),
    &node_fold_128x64_s3_k2048,
    &node_fold_store_bf16,
);

pub const graph_dense_i8_fold_128x64_sg8_s3_k4096_bf16 = makeDenseGraph(
    "dense_i8_fold_128x64_sg8_s3_k4096_bf16",
    "DenseInt8FoldCore",
    "dense_int8/dense_int8_fold_core.qkh.hpp",
    foldSmemBytes(4096),
    &node_fold_128x64_s3_k4096,
    &node_fold_store_bf16,
);

pub const graph_dense_i8_fold_64x128_sg8_s3_2d_k512_bf16 = makeDenseGraph(
    "dense_i8_fold_64x128_sg8_s3_2d_k512_bf16",
    "DenseInt8FoldCore",
    "dense_int8/dense_int8_fold_core.qkh.hpp",
    foldSmemBytes(512),
    &node_fold_64x128_s3_2d_k512,
    &node_fold_store_bf16,
);

pub const graph_dense_i8_fold_64x128_sg8_s3_2d_k1024_bf16 = makeDenseGraph(
    "dense_i8_fold_64x128_sg8_s3_2d_k1024_bf16",
    "DenseInt8FoldCore",
    "dense_int8/dense_int8_fold_core.qkh.hpp",
    foldSmemBytes(1024),
    &node_fold_64x128_s3_2d_k1024,
    &node_fold_store_bf16,
);

pub const graph_dense_i8_fold_64x128_sg8_s3_2d_k2048_bf16 = makeDenseGraph(
    "dense_i8_fold_64x128_sg8_s3_2d_k2048_bf16",
    "DenseInt8FoldCore",
    "dense_int8/dense_int8_fold_core.qkh.hpp",
    foldSmemBytes(2048),
    &node_fold_64x128_s3_2d_k2048,
    &node_fold_store_bf16,
);

pub const graph_dense_i8_fold_64x128_sg8_s3_2d_k4096_bf16 = makeDenseGraph(
    "dense_i8_fold_64x128_sg8_s3_2d_k4096_bf16",
    "DenseInt8FoldCore",
    "dense_int8/dense_int8_fold_core.qkh.hpp",
    foldSmemBytes(4096),
    &node_fold_64x128_s3_2d_k4096,
    &node_fold_store_bf16,
);

pub const graph_dense_i8_fold_64x128_sg8_s4_2d_k2048_bf16 = makeDenseGraph(
    "dense_i8_fold_64x128_sg8_s4_2d_k2048_bf16",
    "DenseInt8FoldCore",
    "dense_int8/dense_int8_fold_core.qkh.hpp",
    foldSmemBytes(2048),
    &node_fold_64x128_s4_2d_k2048,
    &node_fold_store_bf16,
);

pub const graph_dense_i8_fold_64x128_sg8_s0_k1024_bf16 = makeDenseGraph(
    "dense_i8_fold_64x128_sg8_s0_k1024_bf16",
    "DenseInt8FoldCore",
    "dense_int8/dense_int8_fold_core.qkh.hpp",
    foldSmemBytes(1024),
    &node_fold_64x128_s0_k1024,
    &node_fold_store_bf16,
);

pub const graph_dense_i8_fold_64x128_sg8_s0_k2048_bf16 = makeDenseGraph(
    "dense_i8_fold_64x128_sg8_s0_k2048_bf16",
    "DenseInt8FoldCore",
    "dense_int8/dense_int8_fold_core.qkh.hpp",
    foldSmemBytes(2048),
    &node_fold_64x128_s0_k2048,
    &node_fold_store_bf16,
);

pub const graph_dense_i8_fold_64x128_sg8_s0_k5120_f32 = makeDenseGraph(
    "dense_i8_fold_64x128_sg8_s0_k5120_f32",
    "DenseInt8FoldCore",
    "dense_int8/dense_int8_fold_core.qkh.hpp",
    foldSmemBytes(5120),
    &node_fold_64x128_s0_k5120,
    &node_fold_store_f32,
);

pub const graph_dense_i8_fold_64x128_sg8_s0_k7168_f32 = makeDenseGraph(
    "dense_i8_fold_64x128_sg8_s0_k7168_f32",
    "DenseInt8FoldCore",
    "dense_int8/dense_int8_fold_core.qkh.hpp",
    foldSmemBytes(7168),
    &node_fold_64x128_s0_k7168,
    &node_fold_store_f32,
);

pub const graph_dense_i8_fold_128x64_sg8_s3_k5120_f32 = makeDenseGraph(
    "dense_i8_fold_128x64_sg8_s3_k5120_f32",
    "DenseInt8FoldCore",
    "dense_int8/dense_int8_fold_core.qkh.hpp",
    foldSmemBytes(5120),
    &node_fold_128x64_s3_k5120,
    &node_fold_store_f32,
);

pub const graph_dense_i8_fold_128x64_sg8_s3_k7168_f32 = makeDenseGraph(
    "dense_i8_fold_128x64_sg8_s3_k7168_f32",
    "DenseInt8FoldCore",
    "dense_int8/dense_int8_fold_core.qkh.hpp",
    foldSmemBytes(7168),
    &node_fold_128x64_s3_k7168,
    &node_fold_store_f32,
);

// Kept runtime params: M5 Ultra qwen4#73 proof measured +3.6% to +4.2% regression with compile-time N/K.
pub const graph_dense_i8_narrow_16x64_sg4_bf16 = makeDenseGraph(
    "dense_i8_narrow_16x64_sg4_bf16",
    "DenseInt8NarrowCore",
    "dense_int8/dense_int8_narrow_core.qkh.hpp",
    NARROW_SMEM_BYTES,
    &node_narrow_row_xs,
    &node_narrow_store_bf16,
);

pub const graph_dense_i8_narrow_16x64_sg4_xsbm_bf16 = makeDenseGraph(
    "dense_i8_narrow_16x64_sg4_xsbm_bf16",
    "DenseInt8NarrowCore",
    "dense_int8/dense_int8_narrow_core.qkh.hpp",
    NARROW_SMEM_BYTES,
    &node_narrow_blk_xs,
    &node_narrow_store_bf16,
);

// Split-K (`SPLIT in {2, 4}`) B256F producer graphs writing `[SPLIT * M, N]` f32 partials.
pub const graph_dense_i8_fold_128x64_sg8_s3_k2048_sp2_f32 = makeDenseGraph(
    "dense_i8_fold_128x64_sg8_s3_k2048_sp2_f32",
    "DenseInt8FoldCore",
    "dense_int8/dense_int8_fold_core.qkh.hpp",
    foldSplitSmemBytes(2048, 2),
    &node_fold_128x64_s3_k2048_sp2,
    &node_fold_store_split_f32,
);
pub const graph_dense_i8_fold_128x64_sg8_s3_k4096_sp2_f32 = makeDenseGraph(
    "dense_i8_fold_128x64_sg8_s3_k4096_sp2_f32",
    "DenseInt8FoldCore",
    "dense_int8/dense_int8_fold_core.qkh.hpp",
    foldSplitSmemBytes(4096, 2),
    &node_fold_128x64_s3_k4096_sp2,
    &node_fold_store_split_f32,
);
pub const graph_dense_i8_fold_128x64_sg8_s3_k2048_sp4_f32 = makeDenseGraph(
    "dense_i8_fold_128x64_sg8_s3_k2048_sp4_f32",
    "DenseInt8FoldCore",
    "dense_int8/dense_int8_fold_core.qkh.hpp",
    foldSplitSmemBytes(2048, 4),
    &node_fold_128x64_s3_k2048_sp4,
    &node_fold_store_split_f32,
);
pub const graph_dense_i8_fold_128x64_sg8_s3_k4096_sp4_f32 = makeDenseGraph(
    "dense_i8_fold_128x64_sg8_s3_k4096_sp4_f32",
    "DenseInt8FoldCore",
    "dense_int8/dense_int8_fold_core.qkh.hpp",
    foldSplitSmemBytes(4096, 4),
    &node_fold_128x64_s3_k4096_sp4,
    &node_fold_store_split_f32,
);
pub const graph_dense_i8_fold_64x128_sg8_s3_2d_k1024_sp2_f32 = makeDenseGraph(
    "dense_i8_fold_64x128_sg8_s3_2d_k1024_sp2_f32",
    "DenseInt8FoldCore",
    "dense_int8/dense_int8_fold_core.qkh.hpp",
    foldSplitSmemBytes(1024, 2),
    &node_fold_64x128_s3_2d_k1024_sp2,
    &node_fold_store_split_f32,
);
pub const graph_dense_i8_fold_64x128_sg8_s3_2d_k2048_sp2_f32 = makeDenseGraph(
    "dense_i8_fold_64x128_sg8_s3_2d_k2048_sp2_f32",
    "DenseInt8FoldCore",
    "dense_int8/dense_int8_fold_core.qkh.hpp",
    foldSplitSmemBytes(2048, 2),
    &node_fold_64x128_s3_2d_k2048_sp2,
    &node_fold_store_split_f32,
);
pub const graph_dense_i8_fold_64x128_sg8_s3_2d_k4096_sp2_f32 = makeDenseGraph(
    "dense_i8_fold_64x128_sg8_s3_2d_k4096_sp2_f32",
    "DenseInt8FoldCore",
    "dense_int8/dense_int8_fold_core.qkh.hpp",
    foldSplitSmemBytes(4096, 2),
    &node_fold_64x128_s3_2d_k4096_sp2,
    &node_fold_store_split_f32,
);
pub const graph_dense_i8_fold_64x128_sg8_s3_2d_k2048_sp4_f32 = makeDenseGraph(
    "dense_i8_fold_64x128_sg8_s3_2d_k2048_sp4_f32",
    "DenseInt8FoldCore",
    "dense_int8/dense_int8_fold_core.qkh.hpp",
    foldSplitSmemBytes(2048, 4),
    &node_fold_64x128_s3_2d_k2048_sp4,
    &node_fold_store_split_f32,
);
pub const graph_dense_i8_fold_64x128_sg8_s3_2d_k4096_sp4_f32 = makeDenseGraph(
    "dense_i8_fold_64x128_sg8_s3_2d_k4096_sp4_f32",
    "DenseInt8FoldCore",
    "dense_int8/dense_int8_fold_core.qkh.hpp",
    foldSplitSmemBytes(4096, 4),
    &node_fold_64x128_s3_2d_k4096_sp4,
    &node_fold_store_split_f32,
);
pub const graph_dense_i8_fold_64x128_sg8_s0_k1024_sp2_f32 = makeDenseGraph(
    "dense_i8_fold_64x128_sg8_s0_k1024_sp2_f32",
    "DenseInt8FoldCore",
    "dense_int8/dense_int8_fold_core.qkh.hpp",
    foldSplitSmemBytes(1024, 2),
    &node_fold_64x128_s0_k1024_sp2,
    &node_fold_store_split_f32,
);
pub const graph_dense_i8_fold_64x128_sg8_s0_k2048_sp2_f32 = makeDenseGraph(
    "dense_i8_fold_64x128_sg8_s0_k2048_sp2_f32",
    "DenseInt8FoldCore",
    "dense_int8/dense_int8_fold_core.qkh.hpp",
    foldSplitSmemBytes(2048, 2),
    &node_fold_64x128_s0_k2048_sp2,
    &node_fold_store_split_f32,
);
pub const graph_dense_i8_fold_64x128_sg8_s0_k2048_sp4_f32 = makeDenseGraph(
    "dense_i8_fold_64x128_sg8_s0_k2048_sp4_f32",
    "DenseInt8FoldCore",
    "dense_int8/dense_int8_fold_core.qkh.hpp",
    foldSplitSmemBytes(2048, 4),
    &node_fold_64x128_s0_k2048_sp4,
    &node_fold_store_split_f32,
);

fn makeSplitKReduceGraph(
    comptime id: []const u8,
    comptime acc_vt: c.ValueType,
    comptime in_node: *const tree.KernelNode,
    comptime store_node: *const tree.KernelNode,
    comptime slots: tree.MapSlotContracts,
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
                    .type_pairs = &.{.{ .in = acc_vt, .out = acc_vt }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{ scalarU32("m_rows"), scalarU32("n_cols"), scalarU32("n_splits") },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = FB_BLOCK,
                    .cpp_symbol = "DenseSplitKReduceCore",
                    .cpp_header = "dense_int8/dense_splitk_reduce_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                0,
                refStub(id),
                METAL_ONLY_BACKEND,
                .{ .in = in_node, .store = store_node },
                slots,
            ),
        },
    };
}

pub const graph_dense_splitk_reduce_f32_bf16 = makeSplitKReduceGraph("dense_splitk_reduce_f32_bf16", VT_F32, &node_splitk_part_f32_loader, &node_splitk_plain_bf16_store, SPLITK_REDUCE_F32_SLOTS);
pub const graph_dense_splitk_reduce_f32_f16 = makeSplitKReduceGraph("dense_splitk_reduce_f32_f16", VT_F32, &node_splitk_part_f32_loader, &node_splitk_plain_f16_store, SPLITK_REDUCE_F32_SLOTS);
pub const graph_dense_splitk_reduce_f32_f32 = makeSplitKReduceGraph("dense_splitk_reduce_f32_f32", VT_F32, &node_splitk_part_f32_loader, &node_splitk_plain_f32_store, SPLITK_REDUCE_F32_SLOTS);
pub const graph_dense_splitk_reduce_wrow_f32_bf16 = makeSplitKReduceGraph("dense_splitk_reduce_wrow_f32_bf16", VT_F32, &node_splitk_part_f32_loader, &node_splitk_wrow_bf16_store, SPLITK_REDUCE_F32_SLOTS);
pub const graph_dense_splitk_reduce_wrow_f32_f16 = makeSplitKReduceGraph("dense_splitk_reduce_wrow_f32_f16", VT_F32, &node_splitk_part_f32_loader, &node_splitk_wrow_f16_store, SPLITK_REDUCE_F32_SLOTS);
pub const graph_dense_splitk_reduce_wrow_f32_f32 = makeSplitKReduceGraph("dense_splitk_reduce_wrow_f32_f32", VT_F32, &node_splitk_part_f32_loader, &node_splitk_wrow_f32_store, SPLITK_REDUCE_F32_SLOTS);
pub const graph_dense_splitk_reduce_i32_scale_bf16 = makeSplitKReduceGraph("dense_splitk_reduce_i32_scale_bf16", VT_I32, &node_splitk_part_i32_loader, &node_splitk_i32_scale_bf16_store, SPLITK_REDUCE_I32_SLOTS);
pub const graph_dense_splitk_reduce_i32_scale_f16 = makeSplitKReduceGraph("dense_splitk_reduce_i32_scale_f16", VT_I32, &node_splitk_part_i32_loader, &node_splitk_i32_scale_f16_store, SPLITK_REDUCE_I32_SLOTS);
pub const graph_dense_splitk_reduce_i32_scale_f32 = makeSplitKReduceGraph("dense_splitk_reduce_i32_scale_f32", VT_I32, &node_splitk_part_i32_loader, &node_splitk_i32_scale_f32_store, SPLITK_REDUCE_I32_SLOTS);

pub const rf_graphs = @import("rf_graphs.zig");
pub const narrow_rf_graphs = @import("narrow_rf_graphs.zig");

pub const GRAPHS = [_]GraphEntry{
    .{ .graph = graph_dense_i8_fold_128x64_sg8_s3_k512_bf16 },
    .{ .graph = graph_dense_i8_fold_128x64_sg8_s3_k2048_bf16 },
    .{ .graph = graph_dense_i8_fold_128x64_sg8_s3_k4096_bf16 },
    .{ .graph = graph_dense_i8_fold_64x128_sg8_s3_2d_k512_bf16 },
    .{ .graph = graph_dense_i8_fold_64x128_sg8_s3_2d_k1024_bf16 },
    .{ .graph = graph_dense_i8_fold_64x128_sg8_s3_2d_k2048_bf16 },
    .{ .graph = graph_dense_i8_fold_64x128_sg8_s3_2d_k4096_bf16 },
    .{ .graph = graph_dense_i8_fold_64x128_sg8_s4_2d_k2048_bf16 },
    .{ .graph = graph_dense_i8_fold_64x128_sg8_s0_k1024_bf16 },
    .{ .graph = graph_dense_i8_fold_64x128_sg8_s0_k2048_bf16 },
    .{ .graph = graph_dense_i8_fold_64x128_sg8_s0_k5120_f32 },
    .{ .graph = graph_dense_i8_fold_64x128_sg8_s0_k7168_f32 },
    .{ .graph = graph_dense_i8_fold_128x64_sg8_s3_k5120_f32 },
    .{ .graph = graph_dense_i8_fold_128x64_sg8_s3_k7168_f32 },
    .{ .graph = graph_dense_i8_narrow_16x64_sg4_bf16 },
    .{ .graph = graph_dense_i8_narrow_16x64_sg4_xsbm_bf16 },
    .{ .graph = graph_dense_i8_fold_128x64_sg8_s3_k2048_sp2_f32 },
    .{ .graph = graph_dense_i8_fold_128x64_sg8_s3_k4096_sp2_f32 },
    .{ .graph = graph_dense_i8_fold_128x64_sg8_s3_k2048_sp4_f32 },
    .{ .graph = graph_dense_i8_fold_128x64_sg8_s3_k4096_sp4_f32 },
    .{ .graph = graph_dense_i8_fold_64x128_sg8_s3_2d_k1024_sp2_f32 },
    .{ .graph = graph_dense_i8_fold_64x128_sg8_s3_2d_k2048_sp2_f32 },
    .{ .graph = graph_dense_i8_fold_64x128_sg8_s3_2d_k4096_sp2_f32 },
    .{ .graph = graph_dense_i8_fold_64x128_sg8_s3_2d_k2048_sp4_f32 },
    .{ .graph = graph_dense_i8_fold_64x128_sg8_s3_2d_k4096_sp4_f32 },
    .{ .graph = graph_dense_i8_fold_64x128_sg8_s0_k1024_sp2_f32 },
    .{ .graph = graph_dense_i8_fold_64x128_sg8_s0_k2048_sp2_f32 },
    .{ .graph = graph_dense_i8_fold_64x128_sg8_s0_k2048_sp4_f32 },
    .{ .graph = graph_dense_splitk_reduce_f32_bf16 },
    .{ .graph = graph_dense_splitk_reduce_f32_f16 },
    .{ .graph = graph_dense_splitk_reduce_f32_f32 },
    .{ .graph = graph_dense_splitk_reduce_wrow_f32_bf16 },
    .{ .graph = graph_dense_splitk_reduce_wrow_f32_f16 },
    .{ .graph = graph_dense_splitk_reduce_wrow_f32_f32 },
    .{ .graph = graph_dense_splitk_reduce_i32_scale_bf16 },
    .{ .graph = graph_dense_splitk_reduce_i32_scale_f16 },
    .{ .graph = graph_dense_splitk_reduce_i32_scale_f32 },
} ++ rf_graphs.GRAPHS ++ narrow_rf_graphs.GRAPHS;

test "dense_int8/graphs: all graphs validate comptime ABI layout" {
    @setEvalBranchQuota(200_000);
    inline for (GRAPHS) |entry| {
        const root = entry.graph.single;
        const abi = comptime params.deriveRootAbiLayout(root, .metal);
        const rid = root.id();
        const expected_slot: u32 = if (std.mem.startsWith(u8, rid, "dense_splitk_reduce_i32_scale_"))
            4
        else if (std.mem.startsWith(u8, rid, "dense_splitk_reduce_wrow_"))
            3
        else if (std.mem.startsWith(u8, rid, "dense_splitk_reduce_f32_"))
            2
        else if (std.mem.startsWith(u8, rid, "dense_gemm_bf16_") or std.mem.endsWith(u8, rid, "_sp"))
            3
        else
            5;
        try std.testing.expectEqual(expected_slot, abi.params_buffer_index);
    }
}
