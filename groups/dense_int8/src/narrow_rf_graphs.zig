// SPDX-License-Identifier: Apache-2.0
//! Composable KGDAG graphs for `DenseInt8NarrowRfCore` (`groups/dense_int8/`).
//!
//! Covers Inkling 2 Mini's served RF narrow INT8xINT8 NAX GEMM surface (`hint8_nax_narrow.metal`
//! `NARROW_OP in {1, 3}`, `IS_BLOCK == 0`, `M = 1..64`):
//!   - Primary served `BN=64, NSG=4` (`BM in {16, 32, 64}`) x `{bf16, f16, f32}` (9 graphs)
//!   - DFlash2 batched `BN=32, NSG=2` (`BM in {16, 32, 64}`) `bf16` (3 graphs)
//!   - DFlash2 batched `BN=128` (`BM=16/32 NSG=2`, `BM=64 NSG=4`) `bf16` (3 graphs)
//!   - Multi-3 combined QKV `BN=64, NSG=4` (`BM in {16, 32, 64}`) `bf16` (3 graphs)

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

const NARROW_RF_DTYPES = [_]c.DType{ .float32, .float16, .bfloat16, .int8 };
const NARROW_RF_QUANTS = [_]c.QuantFormat{.bf16};

const NARROW_RF_CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = .{ .dtypes = &NARROW_RF_DTYPES, .quants = &NARROW_RF_QUANTS },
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
    .max_buffers = 10,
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
const HDR_NARROW_RF = "dense_int8/dense_int8_narrow_rf_core.qkh.hpp";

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

fn makeSlots(comptime out_vt: c.ValueType) tree.MapSlotContracts {
    return .{
        .in = .{
            .accepted_granularity = .row_segment,
            .accepted_tiles = &TILES_DENSE,
            .accepted_type_pairs = &.{.{ .in = VT_I8, .out = VT_F32 }},
            .accepted_width_ratio = RATIO_1_1,
            .accepted_transforms = c.TransformSet.only_none,
            .available_context = FULL_CONTEXT,
            .operand_constraints = NARROW_RF_CONSTRAINTS,
            .supports_load_before_prologue = false,
        },
        .store = .{
            .accepted_granularity = .row_segment,
            .accepted_tiles = &TILES_DENSE,
            .accepted_type_pairs = &.{.{ .in = VT_F32, .out = out_vt }},
            .accepted_width_ratio = RATIO_1_1,
            .accepted_transforms = c.TransformSet.only_none,
            .available_context = ROW_COL_CONTEXT,
            .operand_constraints = NARROW_RF_CONSTRAINTS,
            .supports_load_before_prologue = false,
        },
    };
}

fn makeLoader(comptime id: []const u8, comptime cpp_sym: []const u8, comptime ops: []const c.OperandDecl) tree.KernelNode {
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
            .operands = ops,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = graphs.FB_BLOCK,
            .cpp_symbol = cpp_sym,
            .cpp_header = HDR_NARROW_RF,
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

fn makeStore(comptime id: []const u8, comptime cpp_sym: []const u8, comptime out_vt: c.ValueType) tree.KernelNode {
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
            .block_k = graphs.FB_BLOCK,
            .cpp_symbol = cpp_sym,
            .cpp_header = HDR_NARROW_RF,
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

pub fn smemBytes(bm: u32, bn: u32, nsg: u32) u32 {
    return if (bm == 16) (nsg - 1) * 16 * bn * 4 else 0;
}

const OPS_SINGLE_SCALARS = [_]c.OperandDecl{
    scalarU32("m_rows"),
    scalarU32("n_cols"),
    scalarU32("k_dim"),
};

const OPS_MULTI3_SCALARS = [_]c.OperandDecl{
    scalarU32("m_rows"),
    scalarU32("n_cols"),
    scalarU32("k_dim"),
    scalarU32("n0_end"),
    scalarU32("n1_end"),
};

const OPS_SINGLE_BUFS = [_]c.OperandDecl{
    roBuf("xq", VT_I8),
    roBuf("wq", VT_I8),
    roBuf("xs", VT_F32),
    roBuf("ws", VT_F32),
};

const OPS_MULTI3_BUFS = [_]c.OperandDecl{
    roBuf("xq0", VT_I8),
    roBuf("xs0", VT_F32),
    roBuf("xq1", VT_I8),
    roBuf("xs1", VT_F32),
    roBuf("xq2", VT_I8),
    roBuf("xs2", VT_F32),
    roBuf("wq", VT_I8),
    roBuf("ws", VT_F32),
};

fn makeNarrowRfGraph(
    comptime id: []const u8,
    comptime out_vt: c.ValueType,
    comptime smem: u32,
    comptime core_scalars: []const c.OperandDecl,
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
                    .supported_tiles = &TILES_DENSE,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = core_scalars,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = graphs.FB_BLOCK,
                    .cpp_symbol = "DenseInt8NarrowRfCore",
                    .cpp_header = HDR_NARROW_RF,
                },
                NARROW_RF_CONSTRAINTS,
                smem,
                refStub(id),
                METAL_ONLY_BACKEND,
                .{ .in = loader, .store = store },
                makeSlots(out_vt),
            ),
        },
    };
}

const st_bf16 = makeStore("dense_narrow_rf_bf16_store", "DenseNarrowRfBf16Store", VT_BF16);
const st_f16 = makeStore("dense_narrow_rf_f16_store", "DenseNarrowRfF16Store", VT_F16);
const st_f32 = makeStore("dense_narrow_rf_f32_store", "DenseNarrowRfF32Store", VT_F32);

const ld_16x64_sg4 = makeLoader("dense_narrow_rf_16x64_sg4_ld", "DenseNarrowRf16x64Sg4Loader", &OPS_SINGLE_BUFS);
const ld_32x64_sg4 = makeLoader("dense_narrow_rf_32x64_sg4_ld", "DenseNarrowRf32x64Sg4Loader", &OPS_SINGLE_BUFS);
const ld_64x64_sg4 = makeLoader("dense_narrow_rf_64x64_sg4_ld", "DenseNarrowRf64x64Sg4Loader", &OPS_SINGLE_BUFS);
const ld_16x32_sg2 = makeLoader("dense_narrow_rf_16x32_sg2_ld", "DenseNarrowRf16x32Sg2Loader", &OPS_SINGLE_BUFS);
const ld_32x32_sg2 = makeLoader("dense_narrow_rf_32x32_sg2_ld", "DenseNarrowRf32x32Sg2Loader", &OPS_SINGLE_BUFS);
const ld_64x32_sg2 = makeLoader("dense_narrow_rf_64x32_sg2_ld", "DenseNarrowRf64x32Sg2Loader", &OPS_SINGLE_BUFS);
const ld_16x128_sg2 = makeLoader("dense_narrow_rf_16x128_sg2_ld", "DenseNarrowRf16x128Sg2Loader", &OPS_SINGLE_BUFS);
const ld_32x128_sg2 = makeLoader("dense_narrow_rf_32x128_sg2_ld", "DenseNarrowRf32x128Sg2Loader", &OPS_SINGLE_BUFS);
const ld_64x128_sg4 = makeLoader("dense_narrow_rf_64x128_sg4_ld", "DenseNarrowRf64x128Sg4Loader", &OPS_SINGLE_BUFS);
const ld_m3_16x64_sg4 = makeLoader("dense_narrow_rf_m3_16x64_sg4_ld", "DenseNarrowRfM3_16x64Sg4Loader", &OPS_MULTI3_BUFS);
const ld_m3_32x64_sg4 = makeLoader("dense_narrow_rf_m3_32x64_sg4_ld", "DenseNarrowRfM3_32x64Sg4Loader", &OPS_MULTI3_BUFS);
const ld_m3_64x64_sg4 = makeLoader("dense_narrow_rf_m3_64x64_sg4_ld", "DenseNarrowRfM3_64x64Sg4Loader", &OPS_MULTI3_BUFS);

// Primary served BN=64, NSG=4 (BM in {16, 32, 64}) x {bf16, f16, f32}
pub const g_narrow_rf_16x64_sg4_bf16 = makeNarrowRfGraph("dense_i8_narrow_rf_16x64_sg4_bf16", VT_BF16, smemBytes(16, 64, 4), &OPS_SINGLE_SCALARS, &ld_16x64_sg4, &st_bf16);
pub const g_narrow_rf_16x64_sg4_f16 = makeNarrowRfGraph("dense_i8_narrow_rf_16x64_sg4_f16", VT_F16, smemBytes(16, 64, 4), &OPS_SINGLE_SCALARS, &ld_16x64_sg4, &st_f16);
pub const g_narrow_rf_16x64_sg4_f32 = makeNarrowRfGraph("dense_i8_narrow_rf_16x64_sg4_f32", VT_F32, smemBytes(16, 64, 4), &OPS_SINGLE_SCALARS, &ld_16x64_sg4, &st_f32);
pub const g_narrow_rf_32x64_sg4_bf16 = makeNarrowRfGraph("dense_i8_narrow_rf_32x64_sg4_bf16", VT_BF16, smemBytes(32, 64, 4), &OPS_SINGLE_SCALARS, &ld_32x64_sg4, &st_bf16);
pub const g_narrow_rf_32x64_sg4_f16 = makeNarrowRfGraph("dense_i8_narrow_rf_32x64_sg4_f16", VT_F16, smemBytes(32, 64, 4), &OPS_SINGLE_SCALARS, &ld_32x64_sg4, &st_f16);
pub const g_narrow_rf_32x64_sg4_f32 = makeNarrowRfGraph("dense_i8_narrow_rf_32x64_sg4_f32", VT_F32, smemBytes(32, 64, 4), &OPS_SINGLE_SCALARS, &ld_32x64_sg4, &st_f32);
pub const g_narrow_rf_64x64_sg4_bf16 = makeNarrowRfGraph("dense_i8_narrow_rf_64x64_sg4_bf16", VT_BF16, smemBytes(64, 64, 4), &OPS_SINGLE_SCALARS, &ld_64x64_sg4, &st_bf16);
pub const g_narrow_rf_64x64_sg4_f16 = makeNarrowRfGraph("dense_i8_narrow_rf_64x64_sg4_f16", VT_F16, smemBytes(64, 64, 4), &OPS_SINGLE_SCALARS, &ld_64x64_sg4, &st_f16);
pub const g_narrow_rf_64x64_sg4_f32 = makeNarrowRfGraph("dense_i8_narrow_rf_64x64_sg4_f32", VT_F32, smemBytes(64, 64, 4), &OPS_SINGLE_SCALARS, &ld_64x64_sg4, &st_f32);

// DFlash2 batched BN=32 NSG=2 and BN=128 NSG=2 (BM=64 promotes to NSG=4)
pub const g_narrow_rf_16x32_sg2_bf16 = makeNarrowRfGraph("dense_i8_narrow_rf_16x32_sg2_bf16", VT_BF16, smemBytes(16, 32, 2), &OPS_SINGLE_SCALARS, &ld_16x32_sg2, &st_bf16);
pub const g_narrow_rf_32x32_sg2_bf16 = makeNarrowRfGraph("dense_i8_narrow_rf_32x32_sg2_bf16", VT_BF16, smemBytes(32, 32, 2), &OPS_SINGLE_SCALARS, &ld_32x32_sg2, &st_bf16);
pub const g_narrow_rf_64x32_sg2_bf16 = makeNarrowRfGraph("dense_i8_narrow_rf_64x32_sg2_bf16", VT_BF16, smemBytes(64, 32, 2), &OPS_SINGLE_SCALARS, &ld_64x32_sg2, &st_bf16);
pub const g_narrow_rf_16x128_sg2_bf16 = makeNarrowRfGraph("dense_i8_narrow_rf_16x128_sg2_bf16", VT_BF16, smemBytes(16, 128, 2), &OPS_SINGLE_SCALARS, &ld_16x128_sg2, &st_bf16);
pub const g_narrow_rf_32x128_sg2_bf16 = makeNarrowRfGraph("dense_i8_narrow_rf_32x128_sg2_bf16", VT_BF16, smemBytes(32, 128, 2), &OPS_SINGLE_SCALARS, &ld_32x128_sg2, &st_bf16);
pub const g_narrow_rf_64x128_sg4_bf16 = makeNarrowRfGraph("dense_i8_narrow_rf_64x128_sg4_bf16", VT_BF16, smemBytes(64, 128, 4), &OPS_SINGLE_SCALARS, &ld_64x128_sg4, &st_bf16);

// Multi-3 combined QKV BN=64 NSG=4
pub const g_narrow_rf_m3_16x64_sg4_bf16 = makeNarrowRfGraph("dense_i8_narrow_rf_m3_16x64_sg4_bf16", VT_BF16, smemBytes(16, 64, 4), &OPS_MULTI3_SCALARS, &ld_m3_16x64_sg4, &st_bf16);
pub const g_narrow_rf_m3_32x64_sg4_bf16 = makeNarrowRfGraph("dense_i8_narrow_rf_m3_32x64_sg4_bf16", VT_BF16, smemBytes(32, 64, 4), &OPS_MULTI3_SCALARS, &ld_m3_32x64_sg4, &st_bf16);
pub const g_narrow_rf_m3_64x64_sg4_bf16 = makeNarrowRfGraph("dense_i8_narrow_rf_m3_64x64_sg4_bf16", VT_BF16, smemBytes(64, 64, 4), &OPS_MULTI3_SCALARS, &ld_m3_64x64_sg4, &st_bf16);

pub const SingleParams = params.HostParamsType(g_narrow_rf_16x64_sg4_bf16.single);
pub const Multi3Params = params.HostParamsType(g_narrow_rf_m3_16x64_sg4_bf16.single);

pub const GRAPHS = [_]graphs.GraphEntry{
    .{ .graph = g_narrow_rf_16x64_sg4_bf16 },
    .{ .graph = g_narrow_rf_16x64_sg4_f16 },
    .{ .graph = g_narrow_rf_16x64_sg4_f32 },
    .{ .graph = g_narrow_rf_32x64_sg4_bf16 },
    .{ .graph = g_narrow_rf_32x64_sg4_f16 },
    .{ .graph = g_narrow_rf_32x64_sg4_f32 },
    .{ .graph = g_narrow_rf_64x64_sg4_bf16 },
    .{ .graph = g_narrow_rf_64x64_sg4_f16 },
    .{ .graph = g_narrow_rf_64x64_sg4_f32 },
    .{ .graph = g_narrow_rf_16x32_sg2_bf16 },
    .{ .graph = g_narrow_rf_32x32_sg2_bf16 },
    .{ .graph = g_narrow_rf_64x32_sg2_bf16 },
    .{ .graph = g_narrow_rf_16x128_sg2_bf16 },
    .{ .graph = g_narrow_rf_32x128_sg2_bf16 },
    .{ .graph = g_narrow_rf_64x128_sg4_bf16 },
    .{ .graph = g_narrow_rf_m3_16x64_sg4_bf16 },
    .{ .graph = g_narrow_rf_m3_32x64_sg4_bf16 },
    .{ .graph = g_narrow_rf_m3_64x64_sg4_bf16 },
};

test "dense_int8/narrow_rf_graphs: all 18 narrow-RF graphs validate comptime ABI layout" {
    @setEvalBranchQuota(200_000);
    inline for (GRAPHS) |entry| {
        const root = entry.graph.single;
        const abi = comptime params.deriveRootAbiLayout(root, .metal);
        const is_m3 = comptime std.mem.indexOf(u8, root.id(), "_m3_") != null;
        const expected_slot: u32 = if (is_m3) 9 else 5;
        try std.testing.expectEqual(expected_slot, abi.params_buffer_index);
    }
}
