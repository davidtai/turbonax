// SPDX-License-Identifier: Apache-2.0
//! Composable KGDAG graph definitions for `RowExactBf16GemvCore` (dense BF16 row-exact GEMV,
//! `M = 1..16`, `K % 128 == 0`, 0-ULP parity with Stock MLX `M = 1` MoE router GEMV).

const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;

pub const DOT1_SMEM_BYTES: u32 = 64; // 16 * sizeof(float)
pub const SPLITK8_SMEM_BYTES: u32 = 32; // 8 * sizeof(float)
pub const RowExactBf16Params = params.HostParamsType(graph_bf16_splitk8.single);

const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_F32: c.ValueType = .{ .dtype = .float32 };
const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };

const ALL_DTYPES = [_]c.DType{ .float32, .bfloat16 };
const ALL_QUANTS = [_]c.QuantFormat{ .bf16 };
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

const CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = ALL_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS,
    .max_buffers = 8,
};

const METAL_ONLY: c.BackendImpls = .{
    .metal = .{ .entry_symbol = "qs_fusion_metal", .source_file = "fusion_metal.qk.hpp" },
    .cuda = null,
    .hip = null,
    .rdna4_hsa = null,
};

const TILES = [_]c.TileShape{
    .{ .m = 1, .n = 8, .k = 128 },
};

const COL_CTX: c.ContextMask = .{
    .row_idx = false,
    .col_idx = true,
    .k_idx = false,
    .batch_idx = false,
    .group_idx = false,
    .lane_idx = false,
    .warp_idx = false,
    .row_len = false,
    .head_idx = false,
};

const FULL_CTX: c.ContextMask = .{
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

const SLOTS: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILES,
        .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CTX,
        .operand_constraints = CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILES,
        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CTX,
        .operand_constraints = CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

fn refStub(comptime tag: []const u8) *const fn (*tree.CpuRefContext) anyerror!void {
    return struct {
        fn run(ctx: *tree.CpuRefContext) anyerror!void {
            try ctx.record(tag);
        }
    }.run;
}

const CORE_HDR = "nax_bf16/nax_bf16_row_exact_bf16_gemv_core.qkh.hpp";

fn makeLoader(comptime id: []const u8, comptime sym: []const u8) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .tile_2d,
            .supported_tiles = &TILES,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            },
            .needs_context = COL_CTX,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 128,
            .cpp_symbol = sym,
            .cpp_header = CORE_HDR,
        },
        refStub(sym),
        METAL_ONLY,
        null,
        null,
    );
}

const node_store_bf16 = tree.KernelNode.init(
    "re_bf16_store_bf16",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILES,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "y_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 128,
        .cpp_symbol = "RowExactBf16StoreBf16",
        .cpp_header = CORE_HDR,
    },
    refStub("RowExactBf16StoreBf16"),
    METAL_ONLY,
    null,
    null,
);

fn makeGraph(comptime id: []const u8, comptime loader: *const tree.KernelNode, comptime smem_bytes: u32) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .tile_2d,
                    .supported_tiles = &TILES,
                    .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        .{ .name = "w_nk", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                        .{ .name = "m_dim", .spec = .scalar_u32, .required = true },
                        .{ .name = "n_dim", .spec = .scalar_u32, .required = true },
                        .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 128,
                    .cpp_symbol = "RowExactBf16GemvCore",
                    .cpp_header = CORE_HDR,
                },
                CONSTRAINTS,
                smem_bytes,
                refStub("RowExactBf16GemvCore"),
                METAL_ONLY,
                .{ .in = loader, .store = &node_store_bf16 },
                SLOTS,
            ),
        },
    };
}

const node_dot1 = makeLoader("re_bf16_dot1", "RowExactBf16Dot1Loader");
const node_splitk8 = makeLoader("re_bf16_splitk8", "RowExactBf16SplitK8Loader");
const node_r1_rps1 = makeLoader("re_bf16_r1_rps1", "RowExactBf16R1Rps1Loader");
const node_r1_rps4 = makeLoader("re_bf16_r1_rps4", "RowExactBf16R1Rps4Loader");
const node_r2_rps4 = makeLoader("re_bf16_r2_rps4", "RowExactBf16R2Rps4Loader");
const node_r4_rps4 = makeLoader("re_bf16_r4_rps4", "RowExactBf16R4Rps4Loader");
const node_r5_rps2 = makeLoader("re_bf16_r5_rps2", "RowExactBf16R5Rps2Loader");
const node_r6_rps2 = makeLoader("re_bf16_r6_rps2", "RowExactBf16R6Rps2Loader");
const node_r7_rps2 = makeLoader("re_bf16_r7_rps2", "RowExactBf16R7Rps2Loader");
const node_r8_rps2 = makeLoader("re_bf16_r8_rps2", "RowExactBf16R8Rps2Loader");

pub const graph_bf16_dot1 = makeGraph("nax_bf16_row_exact_bf16_dot1_bf16", &node_dot1, DOT1_SMEM_BYTES);
pub const graph_bf16_splitk8 = makeGraph("nax_bf16_row_exact_bf16_splitk8_bf16", &node_splitk8, SPLITK8_SMEM_BYTES);
pub const graph_bf16_r1_rps1 = makeGraph("nax_bf16_row_exact_bf16_r1_rps1_bf16", &node_r1_rps1, 0);
pub const graph_bf16_r1_rps4 = makeGraph("nax_bf16_row_exact_bf16_r1_rps4_bf16", &node_r1_rps4, 0);
pub const graph_bf16_r2_rps4 = makeGraph("nax_bf16_row_exact_bf16_r2_rps4_bf16", &node_r2_rps4, 0);
pub const graph_bf16_r4_rps4 = makeGraph("nax_bf16_row_exact_bf16_r4_rps4_bf16", &node_r4_rps4, 0);
pub const graph_bf16_r5_rps2 = makeGraph("nax_bf16_row_exact_bf16_r5_rps2_bf16", &node_r5_rps2, 0);
pub const graph_bf16_r6_rps2 = makeGraph("nax_bf16_row_exact_bf16_r6_rps2_bf16", &node_r6_rps2, 0);
pub const graph_bf16_r7_rps2 = makeGraph("nax_bf16_row_exact_bf16_r7_rps2_bf16", &node_r7_rps2, 0);
pub const graph_bf16_r8_rps2 = makeGraph("nax_bf16_row_exact_bf16_r8_rps2_bf16", &node_r8_rps2, 0);

pub const ALL_GRAPHS = [_]tree.Graph{
    graph_bf16_dot1,
    graph_bf16_splitk8,
    graph_bf16_r1_rps1,
    graph_bf16_r1_rps4,
    graph_bf16_r2_rps4,
    graph_bf16_r4_rps4,
    graph_bf16_r5_rps2,
    graph_bf16_r6_rps2,
    graph_bf16_r7_rps2,
    graph_bf16_r8_rps2,
};
