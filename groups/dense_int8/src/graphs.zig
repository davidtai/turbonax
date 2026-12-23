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
pub fn foldSmemBytes(k_dim: u32) u32 {
    return (k_dim / FB_BLOCK) * (128 + 64) * 4;
}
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
    math_mode: []const u8 = "mlx_safe",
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
const VT_I8: c.ValueType = .{ .dtype = .int8 };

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

pub const DenseFoldParams = extern struct {
    m_rows: u32,
    n_cols: u32,
    k_dim: u32,
};

pub const DenseNarrowParams = extern struct {
    m_rows: u32,
    n_cols: u32,
    k_dim: u32,
};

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
        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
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
) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_DENSE,
            .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{woBuf("y", VT_BF16)},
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
pub const node_fold_store_bf16 = makeStoreNode("dense_fold_bf16_store", "DenseFoldBf16Store");

pub const node_narrow_row_xs = makeLoaderNode("dense_narrow_row_xs_loader", "DenseNarrowRowXsLoader", &NARROW_IN_OPS);
pub const node_narrow_blk_xs = makeLoaderNode("dense_narrow_blk_xs_loader", "DenseNarrowBlkXsLoader", &NARROW_IN_OPS);
pub const node_narrow_store_bf16 = makeStoreNode("dense_narrow_bf16_store", "DenseNarrowBf16Store");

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
    .{ .graph = graph_dense_i8_narrow_16x64_sg4_bf16 },
    .{ .graph = graph_dense_i8_narrow_16x64_sg4_xsbm_bf16 },
};

test "dense_int8/graphs: all 12 graphs validate comptime ABI layout" {
    @setEvalBranchQuota(200_000);
    inline for (GRAPHS) |entry| {
        const root = entry.graph.single;
        const abi = comptime params.deriveRootAbiLayout(root, .metal);
        try std.testing.expectEqual(@as(u32, 5), abi.params_buffer_index);
    }
}
