// SPDX-License-Identifier: Apache-2.0
//! Composable KGDAG graphs for `DenseInt8NarrowRfCore` (`groups/dense_int8/`).
//!
//! Covers the 2 narrow RF INT8xINT8 NAX GEMM forms launched by Inkling 2 Mini's served config
//! (`hint8_nax_narrow.metal` `NARROW_OP == 1`, `IS_BLOCK == 0`, `BN == 64`, `NSG == 4`, `bf16`):
//!   - `dense_i8_narrow_rf_16x64_sg4_bf16` (`M = 1..16`)
//!   - `dense_i8_narrow_rf_32x64_sg4_bf16` (`M = 17..32`)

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

const NARROW_RF_DTYPES = [_]c.DType{ .float32, .bfloat16, .int8 };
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
    .max_buffers = 6,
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

const SLOTS_BF16: tree.MapSlotContracts = .{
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
        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = ROW_COL_CONTEXT,
        .operand_constraints = NARROW_RF_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

const OPS_SINGLE_SCALARS = [_]c.OperandDecl{
    scalarU32("m_rows"),
    scalarU32("n_cols"),
    scalarU32("k_dim"),
};

const OPS_SINGLE_BUFS = [_]c.OperandDecl{
    roBuf("xq", VT_I8),
    roBuf("wq", VT_I8),
    roBuf("xs", VT_F32),
    roBuf("ws", VT_F32),
};

fn makeLoader(comptime id: []const u8, comptime cpp_sym: []const u8) tree.KernelNode {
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
            .operands = &OPS_SINGLE_BUFS,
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

const st_bf16 = tree.KernelNode.init(
    "dense_narrow_rf_bf16_store",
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
        .block_k = graphs.FB_BLOCK,
        .cpp_symbol = "DenseNarrowRfBf16Store",
        .cpp_header = HDR_NARROW_RF,
    },
    refStub("dense_narrow_rf_bf16_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub fn smemBytes(bm: u32) u32 {
    return if (bm == 16) 3 * 16 * 64 * 4 else 0;
}

fn makeNarrowRfGraph(
    comptime id: []const u8,
    comptime smem: u32,
    comptime loader: *const tree.KernelNode,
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
                    .operands = &OPS_SINGLE_SCALARS,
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
                .{ .in = loader, .store = &st_bf16 },
                SLOTS_BF16,
            ),
        },
    };
}

const ld_16x64_sg4 = makeLoader("dense_narrow_rf_16x64_sg4_ld", "DenseNarrowRf16x64Sg4Loader");
const ld_32x64_sg4 = makeLoader("dense_narrow_rf_32x64_sg4_ld", "DenseNarrowRf32x64Sg4Loader");

pub const g_narrow_rf_16x64_sg4_bf16 = makeNarrowRfGraph("dense_i8_narrow_rf_16x64_sg4_bf16", smemBytes(16), &ld_16x64_sg4);
pub const g_narrow_rf_32x64_sg4_bf16 = makeNarrowRfGraph("dense_i8_narrow_rf_32x64_sg4_bf16", smemBytes(32), &ld_32x64_sg4);

pub const SingleParams = params.HostParamsType(g_narrow_rf_16x64_sg4_bf16.single);

pub const GRAPHS = [_]graphs.GraphEntry{
    .{ .graph = g_narrow_rf_16x64_sg4_bf16 },
    .{ .graph = g_narrow_rf_32x64_sg4_bf16 },
};

test "dense_int8/narrow_rf_graphs: both served narrow-RF graphs validate comptime ABI layout" {
    @setEvalBranchQuota(200_000);
    inline for (GRAPHS) |entry| {
        const root = entry.graph.single;
        const abi = comptime params.deriveRootAbiLayout(root, .metal);
        try std.testing.expectEqual(@as(u32, 5), abi.params_buffer_index);
    }
}
