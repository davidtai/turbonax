// SPDX-License-Identifier: Apache-2.0
//! Caller-backed `DenseInt8RfGemmCore` KGDAG graph registrations (`gemm.metal` MODE 0/1, 32 graphs):
//!   - 24 unsplit `int8` RF graphs (8 tiles x `{bf16, f16, f32}`) covering all `tune.rows` + batched draft tiles
//!   - 5 split-K `int8` RF graphs (`i32` partials, paired with `DenseSplitKReduce` `{bf16, f16, f32}`)
//!   - 3 `bf16 -> f32` graphs covering router (`64x128_sg4` unsplit/split + `32x32_sg4` split-K)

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

const RF_DTYPES = [_]c.DType{ .float32, .float16, .bfloat16, .int8, .int32 };
const RF_QUANTS = [_]c.QuantFormat{.bf16};

const RF_CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = .{ .dtypes = &RF_DTYPES, .quants = &RF_QUANTS },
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
    .max_buffers = 8,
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

const HDR_RF = "dense_int8/dense_int8_rf_core.qkh.hpp";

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
            .operand_constraints = RF_CONSTRAINTS,
            .supports_load_before_prologue = false,
        },
        .store = .{
            .accepted_granularity = .row_segment,
            .accepted_tiles = &TILES_DENSE,
            .accepted_type_pairs = &.{.{ .in = VT_F32, .out = out_vt }},
            .accepted_width_ratio = RATIO_1_1,
            .accepted_transforms = c.TransformSet.only_none,
            .available_context = ROW_COL_CONTEXT,
            .operand_constraints = RF_CONSTRAINTS,
            .supports_load_before_prologue = false,
        },
    };
}

fn makeLoader(comptime id: []const u8, comptime cpp_sym: []const u8, comptime in_vt: c.ValueType, comptime ops: []const c.OperandDecl) tree.KernelNode {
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
            .cpp_header = HDR_RF,
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

fn makeStore(comptime id: []const u8, comptime cpp_sym: []const u8, comptime out_vt: c.ValueType, comptime ops: []const c.OperandDecl) tree.KernelNode {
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
            .cpp_header = HDR_RF,
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

fn makeRfGraph(
    comptime id: []const u8,
    comptime in_vt: c.ValueType,
    comptime out_vt: c.ValueType,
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
                    .operands = &OPS_M,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = graphs.FB_BLOCK,
                    .cpp_symbol = "DenseInt8RfGemmCore",
                    .cpp_header = HDR_RF,
                },
                RF_CONSTRAINTS,
                0,
                refStub(id),
                METAL_ONLY_BACKEND,
                .{ .in = loader, .store = store },
                makeSlots(in_vt, out_vt),
            ),
        },
    };
}

const OPS_M = [_]c.OperandDecl{scalarU32("m_rows")};
const OPS_I8_SCALED = [_]c.OperandDecl{ roBuf("x", VT_I8), roBuf("w", VT_I8), roBuf("xs", VT_F32), roBuf("ws", VT_F32) };
const OPS_I8_RAW = [_]c.OperandDecl{ roBuf("x", VT_I8), roBuf("w", VT_I8) };
const OPS_BF16_RAW = [_]c.OperandDecl{ roBuf("x", VT_BF16), roBuf("w", VT_BF16) };

const st_rf_plain_bf16 = makeStore("dense_rf_plain_bf16_store", "DenseRfPlainBf16Store", VT_BF16, &.{woBuf("y", VT_BF16)});
const st_rf_plain_f16 = makeStore("dense_rf_plain_f16_store", "DenseRfPlainF16Store", VT_F16, &.{woBuf("y", VT_F16)});
const st_rf_plain_f32 = makeStore("dense_rf_plain_f32_store", "DenseRfPlainF32Store", VT_F32, &.{woBuf("y", VT_F32)});
const st_rf_split_i32 = makeStore("dense_rf_split_i32_store", "DenseRfSplitI32Store", VT_I32, &.{woBuf("y", VT_I32)});
const st_rf_split_f32 = makeStore("dense_rf_split_f32_store", "DenseRfSplitF32Store", VT_F32, &.{woBuf("y", VT_F32)});

const ld_gemm_i8_32x128 = makeLoader("dense_gemm_i8_32x128_ld", "DenseGemmI8_32x128Sg4Loader", VT_I8, &OPS_I8_SCALED);
const ld_gemm_i8_64x128 = makeLoader("dense_gemm_i8_64x128_ld", "DenseGemmI8_64x128Sg4Loader", VT_I8, &OPS_I8_SCALED);
const ld_gemm_i8_64x128_sg8 = makeLoader("dense_gemm_i8_64x128_sg8_ld", "DenseGemmI8_64x128Sg8Loader", VT_I8, &OPS_I8_SCALED);
const ld_gemm_i8_128x64 = makeLoader("dense_gemm_i8_128x64_ld", "DenseGemmI8_128x64Sg8Loader", VT_I8, &OPS_I8_SCALED);
const ld_gemm_i8_128x128 = makeLoader("dense_gemm_i8_128x128_ld", "DenseGemmI8_128x128Sg8Loader", VT_I8, &OPS_I8_SCALED);
const ld_gemm_i8_256x64 = makeLoader("dense_gemm_i8_256x64_ld", "DenseGemmI8_256x64Sg8Loader", VT_I8, &OPS_I8_SCALED);
const ld_gemm_i8_256x128 = makeLoader("dense_gemm_i8_256x128_ld", "DenseGemmI8_256x128Sg16Loader", VT_I8, &OPS_I8_SCALED);
const ld_gemm_i8_128x256 = makeLoader("dense_gemm_i8_128x256_ld", "DenseGemmI8_128x256Sg16Loader", VT_I8, &OPS_I8_SCALED);
const ld_gemm_i8_32x128_sp = makeLoader("dense_gemm_i8_32x128_sp_ld", "DenseGemmI8_32x128Sg4SpLoader", VT_I8, &OPS_I8_RAW);
const ld_gemm_i8_64x128_sp = makeLoader("dense_gemm_i8_64x128_sp_ld", "DenseGemmI8_64x128Sg4SpLoader", VT_I8, &OPS_I8_RAW);
const ld_gemm_i8_128x64_sp = makeLoader("dense_gemm_i8_128x64_sp_ld", "DenseGemmI8_128x64Sg8SpLoader", VT_I8, &OPS_I8_RAW);
const ld_gemm_i8_128x128_sp = makeLoader("dense_gemm_i8_128x128_sp_ld", "DenseGemmI8_128x128Sg8SpLoader", VT_I8, &OPS_I8_RAW);
const ld_gemm_i8_256x128_sp = makeLoader("dense_gemm_i8_256x128_sp_ld", "DenseGemmI8_256x128Sg16SpLoader", VT_I8, &OPS_I8_RAW);
const ld_gemm_bf16_32x32_sp = makeLoader("dense_gemm_bf16_32x32_sp_ld", "DenseGemmBf16_32x32Sg4SpLoader", VT_BF16, &OPS_BF16_RAW);
const ld_gemm_bf16_64x128 = makeLoader("dense_gemm_bf16_64x128_ld", "DenseGemmBf16_64x128Sg4Loader", VT_BF16, &OPS_BF16_RAW);
const ld_gemm_bf16_64x128_sp = makeLoader("dense_gemm_bf16_64x128_sp_ld", "DenseGemmBf16_64x128Sg4SpLoader", VT_BF16, &OPS_BF16_RAW);

// 29 INT8 RF graphs (8 unsplit tiles x {bf16, f16, f32} + 5 split-K i32)
pub const g_gemm_i8_32x128_bf16 = makeRfGraph("dense_gemm_i8_32x128_bf16", VT_I8, VT_BF16, &ld_gemm_i8_32x128, &st_rf_plain_bf16);
pub const g_gemm_i8_32x128_f16 = makeRfGraph("dense_gemm_i8_32x128_f16", VT_I8, VT_F16, &ld_gemm_i8_32x128, &st_rf_plain_f16);
pub const g_gemm_i8_32x128_f32 = makeRfGraph("dense_gemm_i8_32x128_f32", VT_I8, VT_F32, &ld_gemm_i8_32x128, &st_rf_plain_f32);
pub const g_gemm_i8_32x128_sp = makeRfGraph("dense_gemm_i8_32x128_sp", VT_I8, VT_I32, &ld_gemm_i8_32x128_sp, &st_rf_split_i32);
pub const g_gemm_i8_64x128_bf16 = makeRfGraph("dense_gemm_i8_64x128_bf16", VT_I8, VT_BF16, &ld_gemm_i8_64x128, &st_rf_plain_bf16);
pub const g_gemm_i8_64x128_f16 = makeRfGraph("dense_gemm_i8_64x128_f16", VT_I8, VT_F16, &ld_gemm_i8_64x128, &st_rf_plain_f16);
pub const g_gemm_i8_64x128_f32 = makeRfGraph("dense_gemm_i8_64x128_f32", VT_I8, VT_F32, &ld_gemm_i8_64x128, &st_rf_plain_f32);
pub const g_gemm_i8_64x128_sp = makeRfGraph("dense_gemm_i8_64x128_sp", VT_I8, VT_I32, &ld_gemm_i8_64x128_sp, &st_rf_split_i32);
pub const g_gemm_i8_64x128_sg8_bf16 = makeRfGraph("dense_gemm_i8_64x128_sg8_bf16", VT_I8, VT_BF16, &ld_gemm_i8_64x128_sg8, &st_rf_plain_bf16);
pub const g_gemm_i8_64x128_sg8_f16 = makeRfGraph("dense_gemm_i8_64x128_sg8_f16", VT_I8, VT_F16, &ld_gemm_i8_64x128_sg8, &st_rf_plain_f16);
pub const g_gemm_i8_64x128_sg8_f32 = makeRfGraph("dense_gemm_i8_64x128_sg8_f32", VT_I8, VT_F32, &ld_gemm_i8_64x128_sg8, &st_rf_plain_f32);
pub const g_gemm_i8_128x64_bf16 = makeRfGraph("dense_gemm_i8_128x64_bf16", VT_I8, VT_BF16, &ld_gemm_i8_128x64, &st_rf_plain_bf16);
pub const g_gemm_i8_128x64_f16 = makeRfGraph("dense_gemm_i8_128x64_f16", VT_I8, VT_F16, &ld_gemm_i8_128x64, &st_rf_plain_f16);
pub const g_gemm_i8_128x64_f32 = makeRfGraph("dense_gemm_i8_128x64_f32", VT_I8, VT_F32, &ld_gemm_i8_128x64, &st_rf_plain_f32);
pub const g_gemm_i8_128x64_sp = makeRfGraph("dense_gemm_i8_128x64_sp", VT_I8, VT_I32, &ld_gemm_i8_128x64_sp, &st_rf_split_i32);
pub const g_gemm_i8_128x128_bf16 = makeRfGraph("dense_gemm_i8_128x128_bf16", VT_I8, VT_BF16, &ld_gemm_i8_128x128, &st_rf_plain_bf16);
pub const g_gemm_i8_128x128_f16 = makeRfGraph("dense_gemm_i8_128x128_f16", VT_I8, VT_F16, &ld_gemm_i8_128x128, &st_rf_plain_f16);
pub const g_gemm_i8_128x128_f32 = makeRfGraph("dense_gemm_i8_128x128_f32", VT_I8, VT_F32, &ld_gemm_i8_128x128, &st_rf_plain_f32);
pub const g_gemm_i8_128x128_sp = makeRfGraph("dense_gemm_i8_128x128_sp", VT_I8, VT_I32, &ld_gemm_i8_128x128_sp, &st_rf_split_i32);
pub const g_gemm_i8_256x64_bf16 = makeRfGraph("dense_gemm_i8_256x64_bf16", VT_I8, VT_BF16, &ld_gemm_i8_256x64, &st_rf_plain_bf16);
pub const g_gemm_i8_256x64_f16 = makeRfGraph("dense_gemm_i8_256x64_f16", VT_I8, VT_F16, &ld_gemm_i8_256x64, &st_rf_plain_f16);
pub const g_gemm_i8_256x64_f32 = makeRfGraph("dense_gemm_i8_256x64_f32", VT_I8, VT_F32, &ld_gemm_i8_256x64, &st_rf_plain_f32);
pub const g_gemm_i8_256x128_bf16 = makeRfGraph("dense_gemm_i8_256x128_bf16", VT_I8, VT_BF16, &ld_gemm_i8_256x128, &st_rf_plain_bf16);
pub const g_gemm_i8_256x128_f16 = makeRfGraph("dense_gemm_i8_256x128_f16", VT_I8, VT_F16, &ld_gemm_i8_256x128, &st_rf_plain_f16);
pub const g_gemm_i8_256x128_f32 = makeRfGraph("dense_gemm_i8_256x128_f32", VT_I8, VT_F32, &ld_gemm_i8_256x128, &st_rf_plain_f32);
pub const g_gemm_i8_256x128_sp = makeRfGraph("dense_gemm_i8_256x128_sp", VT_I8, VT_I32, &ld_gemm_i8_256x128_sp, &st_rf_split_i32);
pub const g_gemm_i8_128x256_bf16 = makeRfGraph("dense_gemm_i8_128x256_bf16", VT_I8, VT_BF16, &ld_gemm_i8_128x256, &st_rf_plain_bf16);
pub const g_gemm_i8_128x256_f16 = makeRfGraph("dense_gemm_i8_128x256_f16", VT_I8, VT_F16, &ld_gemm_i8_128x256, &st_rf_plain_f16);
pub const g_gemm_i8_128x256_f32 = makeRfGraph("dense_gemm_i8_128x256_f32", VT_I8, VT_F32, &ld_gemm_i8_128x256, &st_rf_plain_f32);

// 3 BF16 -> F32 router graphs
pub const g_gemm_bf16_32x32_sp = makeRfGraph("dense_gemm_bf16_32x32_sp", VT_BF16, VT_F32, &ld_gemm_bf16_32x32_sp, &st_rf_split_f32);
pub const g_gemm_bf16_64x128_f32 = makeRfGraph("dense_gemm_bf16_64x128_f32", VT_BF16, VT_F32, &ld_gemm_bf16_64x128, &st_rf_plain_f32);
pub const g_gemm_bf16_64x128_sp = makeRfGraph("dense_gemm_bf16_64x128_sp", VT_BF16, VT_F32, &ld_gemm_bf16_64x128_sp, &st_rf_split_f32);

pub const MParams = params.HostParamsType(g_gemm_i8_64x128_bf16.single);

pub const GRAPHS = [_]graphs.GraphEntry{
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
    .{ .graph = g_gemm_i8_256x128_bf16 },
    .{ .graph = g_gemm_i8_256x128_f16 },
    .{ .graph = g_gemm_i8_256x128_f32 },
    .{ .graph = g_gemm_i8_256x128_sp },
    .{ .graph = g_gemm_i8_128x256_bf16 },
    .{ .graph = g_gemm_i8_128x256_f16 },
    .{ .graph = g_gemm_i8_128x256_f32 },
    .{ .graph = g_gemm_bf16_32x32_sp },
    .{ .graph = g_gemm_bf16_64x128_f32 },
    .{ .graph = g_gemm_bf16_64x128_sp },
};

test "dense_int8/rf_graphs: all 32 RF graphs validate comptime ABI layout" {
    @setEvalBranchQuota(200_000);
    inline for (GRAPHS) |entry| {
        const root = entry.graph.single;
        const abi = comptime params.deriveRootAbiLayout(root, .metal);
        const rid = root.id();
        const is_raw = std.mem.endsWith(u8, rid, "_sp") or std.mem.startsWith(u8, rid, "dense_gemm_bf16_");
        const expected_slot: u32 = if (is_raw) 3 else 5;
        try std.testing.expectEqual(expected_slot, abi.params_buffer_index);
    }
}
