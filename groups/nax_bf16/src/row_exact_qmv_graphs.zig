// SPDX-License-Identifier: Apache-2.0
//! Composable KGDAG graph definitions for `RowExactAffineQmvCore` (oQ4e Q8-G64 & Q6-G64).
//!
//! Covers single-projection narrow/multi-row Q8-G64 (`out_proj`, `o_proj`),
//! 4-projection grouped Q8-G64 (GDN `qkv/z/b/a`, full attention `q/k/v/idx_qk`),
//! and single-projection Q6-G64 (`lm_head`, both BF16 and BF16-rounded F32 stores).

const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;

pub const RowExactSingleParams = params.HostParamsType(graph_q8_g64_r1_rps1_bf16.single);

pub const RowExactGroup4Params = params.HostParamsType(graph_group4_q8_g64_r1_rps2_bf16.single);

const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_U32: c.ValueType = .{ .dtype = .uint32 };
const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };

const ALL_DTYPES = [_]c.DType{ .float32, .bfloat16, .uint32 };
const ALL_QUANTS = [_]c.QuantFormat{.bf16};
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
    .max_buffers = 24,
};

const METAL_ONLY: c.BackendImpls = .{
    .metal = .{ .entry_symbol = "qs_fusion_metal", .source_file = "fusion_metal.qk.hpp" },
    .cuda = null,
    .hip = null,
    .rdna4_hsa = null,
};

const TILES = [_]c.TileShape{
    .{ .m = 1, .n = 8, .k = 256 },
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

fn makeSlots(comptime out_vt: c.ValueType) tree.MapSlotContracts {
    return .{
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
            .accepted_type_pairs = &.{.{ .in = VT_F32, .out = out_vt }},
            .accepted_width_ratio = RATIO_1_1,
            .accepted_transforms = c.TransformSet.only_none,
            .available_context = FULL_CTX,
            .operand_constraints = CONSTRAINTS,
            .supports_load_before_prologue = false,
        },
    };
}

fn refSingleLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("RowExactSingleLoader");
}
fn refGroup4Loader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("RowExactGroup4Loader");
}
fn refStore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("RowExactStore");
}
fn refCore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("RowExactAffineQmvCore");
}

const CORE_HDR = "nax_bf16/nax_bf16_row_exact_qmv_core.qkh.hpp";

fn makeSingleLoader(comptime id: []const u8, comptime sym: []const u8) tree.KernelNode {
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
                .{ .name = "scales", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .group } }, .required = true },
                .{ .name = "biases", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            },
            .needs_context = COL_CTX,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 256,
            .cpp_symbol = sym,
            .cpp_header = CORE_HDR,
        },
        refSingleLoader,
        METAL_ONLY,
        null,
        null,
    );
}

fn makeGroup4Loader(comptime id: []const u8, comptime sym: []const u8) tree.KernelNode {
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
                .{ .name = "s0", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .group } }, .required = true },
                .{ .name = "b0", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .group } }, .required = true },
                .{ .name = "s1", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .group } }, .required = true },
                .{ .name = "b1", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .group } }, .required = true },
                .{ .name = "s2", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .group } }, .required = true },
                .{ .name = "b2", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .group } }, .required = true },
                .{ .name = "s3", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .group } }, .required = true },
                .{ .name = "b3", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            },
            .needs_context = COL_CTX,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 256,
            .cpp_symbol = sym,
            .cpp_header = CORE_HDR,
        },
        refGroup4Loader,
        METAL_ONLY,
        null,
        null,
    );
}

const node_store_bf16 = tree.KernelNode.init(
    "row_exact_store_bf16",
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
        .block_k = 256,
        .cpp_symbol = "RowExactStoreBf16",
        .cpp_header = CORE_HDR,
    },
    refStore,
    METAL_ONLY,
    null,
    null,
);

const node_store_bf16_as_f32 = tree.KernelNode.init(
    "row_exact_store_bf16_as_f32",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILES,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "y_out", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "RowExactStoreBf16AsF32",
        .cpp_header = CORE_HDR,
    },
    refStore,
    METAL_ONLY,
    null,
    null,
);

const node_group4_store_bf16 = tree.KernelNode.init(
    "row_exact_group4_store_bf16",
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
            .{ .name = "y0", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "y1", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "y2", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "y3", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = COL_CTX,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "RowExactGroup4StoreBf16",
        .cpp_header = CORE_HDR,
    },
    refStore,
    METAL_ONLY,
    null,
    null,
);

fn makeSingleGraph(
    comptime id: []const u8,
    comptime loader: *const tree.KernelNode,
    comptime store: *const tree.KernelNode,
    comptime out_vt: c.ValueType,
    comptime fn_const_params: []const []const u8,
) tree.Graph {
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
                        .{ .name = "w_q", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                        .{ .name = "m_dim", .spec = .scalar_u32, .required = true },
                        .{ .name = "n_dim", .spec = .scalar_u32, .required = true },
                        .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 256,
                    .cpp_symbol = "RowExactAffineQmvCore",
                    .cpp_header = CORE_HDR,
                },
                CONSTRAINTS,
                0,
                refCore,
                METAL_ONLY,
                .{ .in = loader, .store = store },
                makeSlots(out_vt),
            ).withFnConstParams(fn_const_params),
        },
    };
}

fn makeGroup4Graph(
    comptime id: []const u8,
    comptime loader: *const tree.KernelNode,
    comptime fn_const_params: []const []const u8,
) tree.Graph {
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
                        .{ .name = "w0", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                        .{ .name = "w1", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                        .{ .name = "w2", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                        .{ .name = "w3", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                        .{ .name = "m_dim", .spec = .scalar_u32, .required = true },
                        .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
                        .{ .name = "n0_dim", .spec = .scalar_u32, .required = true },
                        .{ .name = "n1_dim", .spec = .scalar_u32, .required = true },
                        .{ .name = "n2_dim", .spec = .scalar_u32, .required = true },
                        .{ .name = "n3_dim", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 256,
                    .cpp_symbol = "RowExactAffineQmvCore",
                    .cpp_header = CORE_HDR,
                },
                CONSTRAINTS,
                0,
                refCore,
                METAL_ONLY,
                .{ .in = loader, .store = &node_group4_store_bf16 },
                makeSlots(VT_BF16),
            ).withFnConstParams(fn_const_params),
        },
    };
}

// Loader instances
const node_q8_r1_rps1 = makeSingleLoader("re_q8_g64_r1_rps1", "RowExactQ8G64R1Rps1Loader");
const node_q8_r1_rps4 = makeSingleLoader("re_q8_g64_r1_rps4", "RowExactQ8G64R1Rps4Loader");
const node_q8_r2_rps2 = makeSingleLoader("re_q8_g64_r2_rps2", "RowExactQ8G64R2Rps2Loader");
const node_q8_r4_rps2 = makeSingleLoader("re_q8_g64_r4_rps2", "RowExactQ8G64R4Rps2Loader");
const node_q8_r5_rps2 = makeSingleLoader("re_q8_g64_r5_rps2", "RowExactQ8G64R5Rps2Loader");
const node_q8_r6_rps2 = makeSingleLoader("re_q8_g64_r6_rps2", "RowExactQ8G64R6Rps2Loader");
const node_q8_r7_rps2 = makeSingleLoader("re_q8_g64_r7_rps2", "RowExactQ8G64R7Rps2Loader");
const node_q8_r8_rps2 = makeSingleLoader("re_q8_g64_r8_rps2", "RowExactQ8G64R8Rps2Loader");

const node_q6_r1_rps4 = makeSingleLoader("re_q6_g64_r1_rps4", "RowExactQ6G64R1Rps4Loader");
const node_q6_r2_rps4 = makeSingleLoader("re_q6_g64_r2_rps4", "RowExactQ6G64R2Rps4Loader");
const node_q6_r3_rps4 = makeSingleLoader("re_q6_g64_r3_rps4", "RowExactQ6G64R3Rps4Loader");
const node_q6_r4_rps4 = makeSingleLoader("re_q6_g64_r4_rps4", "RowExactQ6G64R4Rps4Loader");
const node_q6_r4_rps2 = makeSingleLoader("re_q6_g64_r4_rps2", "RowExactQ6G64R4Rps2Loader");
const node_q6_r5_rps2 = makeSingleLoader("re_q6_g64_r5_rps2", "RowExactQ6G64R5Rps2Loader");
const node_q6_r6_rps2 = makeSingleLoader("re_q6_g64_r6_rps2", "RowExactQ6G64R6Rps2Loader");
const node_q6_r7_rps2 = makeSingleLoader("re_q6_g64_r7_rps2", "RowExactQ6G64R7Rps2Loader");
const node_q6_r8_rps2 = makeSingleLoader("re_q6_g64_r8_rps2", "RowExactQ6G64R8Rps2Loader");

const node_g4_q8_r1_rps2 = makeGroup4Loader("re_g4_q8_g64_r1_rps2", "RowExactGroup4Q8G64R1Rps2Loader");
const node_g4_q8_r1_rps4 = makeGroup4Loader("re_g4_q8_g64_r1_rps4", "RowExactGroup4Q8G64R1Rps4Loader");
const node_g4_q8_r2_rps4 = makeGroup4Loader("re_g4_q8_g64_r2_rps4", "RowExactGroup4Q8G64R2Rps4Loader");
const node_g4_q8_r4_rps4_m4 = makeGroup4Loader("re_g4_q8_g64_r4_rps4_m4", "RowExactGroup4Q8G64R4Rps4M4Loader");
const node_g4_q8_r4_rps4 = makeGroup4Loader("re_g4_q8_g64_r4_rps4", "RowExactGroup4Q8G64R4Rps4Loader");
const node_g4_q8_r4_rps2 = makeGroup4Loader("re_g4_q8_g64_r4_rps2", "RowExactGroup4Q8G64R4Rps2Loader");
const node_g4_q8_r5_rps2 = makeGroup4Loader("re_g4_q8_g64_r5_rps2", "RowExactGroup4Q8G64R5Rps2Loader");
const node_g4_q8_r6_rps2 = makeGroup4Loader("re_g4_q8_g64_r6_rps2", "RowExactGroup4Q8G64R6Rps2Loader");
const node_g4_q8_r7_rps2 = makeGroup4Loader("re_g4_q8_g64_r7_rps2", "RowExactGroup4Q8G64R7Rps2Loader");
const node_g4_q8_r8_rps2 = makeGroup4Loader("re_g4_q8_g64_r8_rps2", "RowExactGroup4Q8G64R8Rps2Loader");

const SINGLE_Q8_FN_CONSTS = [_][]const u8{ "n_dim", "k_dim" };
const GROUP4_M1_FN_CONSTS = [_][]const u8{ "k_dim", "n0_dim", "n1_dim", "n2_dim", "n3_dim" };

// Single Q8-G64 BF16 graphs (all widths specialized via optional Metal function constants; qwen4#73 proof: -17.9%/-2.0%/-1.4%).
pub const graph_q8_g64_r1_rps1_bf16 = makeSingleGraph("nax_bf16_row_exact_q8_g64_r1_rps1_bf16", &node_q8_r1_rps1, &node_store_bf16, VT_BF16, &SINGLE_Q8_FN_CONSTS);
pub const graph_q8_g64_r1_rps4_bf16 = makeSingleGraph("nax_bf16_row_exact_q8_g64_r1_rps4_bf16", &node_q8_r1_rps4, &node_store_bf16, VT_BF16, &SINGLE_Q8_FN_CONSTS);
pub const graph_q8_g64_r2_rps2_bf16 = makeSingleGraph("nax_bf16_row_exact_q8_g64_r2_rps2_bf16", &node_q8_r2_rps2, &node_store_bf16, VT_BF16, &SINGLE_Q8_FN_CONSTS);
pub const graph_q8_g64_r4_rps2_bf16 = makeSingleGraph("nax_bf16_row_exact_q8_g64_r4_rps2_bf16", &node_q8_r4_rps2, &node_store_bf16, VT_BF16, &SINGLE_Q8_FN_CONSTS);
pub const graph_q8_g64_r5_rps2_bf16 = makeSingleGraph("nax_bf16_row_exact_q8_g64_r5_rps2_bf16", &node_q8_r5_rps2, &node_store_bf16, VT_BF16, &SINGLE_Q8_FN_CONSTS);
pub const graph_q8_g64_r6_rps2_bf16 = makeSingleGraph("nax_bf16_row_exact_q8_g64_r6_rps2_bf16", &node_q8_r6_rps2, &node_store_bf16, VT_BF16, &SINGLE_Q8_FN_CONSTS);
pub const graph_q8_g64_r7_rps2_bf16 = makeSingleGraph("nax_bf16_row_exact_q8_g64_r7_rps2_bf16", &node_q8_r7_rps2, &node_store_bf16, VT_BF16, &SINGLE_Q8_FN_CONSTS);
pub const graph_q8_g64_r8_rps2_bf16 = makeSingleGraph("nax_bf16_row_exact_q8_g64_r8_rps2_bf16", &node_q8_r8_rps2, &node_store_bf16, VT_BF16, &SINGLE_Q8_FN_CONSTS);

// Group4 Q8-G64 BF16 graphs: M=1 pipeline specialized (-1.6%); M=2..16 kept runtime (M5 Ultra qwen4#73 proof measured +5.8% at M=4 / +2.4% at M=8 regression with compile-time dims).
pub const graph_group4_q8_g64_r1_rps2_bf16 = makeGroup4Graph("nax_bf16_row_exact_group4_q8_g64_r1_rps2_bf16", &node_g4_q8_r1_rps2, &GROUP4_M1_FN_CONSTS);
pub const graph_group4_q8_g64_r1_rps4_bf16 = makeGroup4Graph("nax_bf16_row_exact_group4_q8_g64_r1_rps4_bf16", &node_g4_q8_r1_rps4, &GROUP4_M1_FN_CONSTS);
pub const graph_group4_q8_g64_r2_rps4_bf16 = makeGroup4Graph("nax_bf16_row_exact_group4_q8_g64_r2_rps4_bf16", &node_g4_q8_r2_rps4, &.{});
pub const graph_group4_q8_g64_r4_rps4_m4_bf16 = makeGroup4Graph("nax_bf16_row_exact_group4_q8_g64_r4_rps4_m4_bf16", &node_g4_q8_r4_rps4_m4, &.{});
pub const graph_group4_q8_g64_r4_rps4_bf16 = makeGroup4Graph("nax_bf16_row_exact_group4_q8_g64_r4_rps4_bf16", &node_g4_q8_r4_rps4, &.{});
pub const graph_group4_q8_g64_r4_rps2_bf16 = makeGroup4Graph("nax_bf16_row_exact_group4_q8_g64_r4_rps2_bf16", &node_g4_q8_r4_rps2, &.{});
pub const graph_group4_q8_g64_r5_rps2_bf16 = makeGroup4Graph("nax_bf16_row_exact_group4_q8_g64_r5_rps2_bf16", &node_g4_q8_r5_rps2, &.{});
pub const graph_group4_q8_g64_r6_rps2_bf16 = makeGroup4Graph("nax_bf16_row_exact_group4_q8_g64_r6_rps2_bf16", &node_g4_q8_r6_rps2, &.{});
pub const graph_group4_q8_g64_r7_rps2_bf16 = makeGroup4Graph("nax_bf16_row_exact_group4_q8_g64_r7_rps2_bf16", &node_g4_q8_r7_rps2, &.{});
pub const graph_group4_q8_g64_r8_rps2_bf16 = makeGroup4Graph("nax_bf16_row_exact_group4_q8_g64_r8_rps2_bf16", &node_g4_q8_r8_rps2, &.{});

// Single Q6-G64 BF16 graphs
pub const graph_q6_g64_r1_rps4_bf16 = makeSingleGraph("nax_bf16_row_exact_q6_g64_r1_rps4_bf16", &node_q6_r1_rps4, &node_store_bf16, VT_BF16, &.{});
pub const graph_q6_g64_r2_rps4_bf16 = makeSingleGraph("nax_bf16_row_exact_q6_g64_r2_rps4_bf16", &node_q6_r2_rps4, &node_store_bf16, VT_BF16, &.{});
pub const graph_q6_g64_r3_rps4_bf16 = makeSingleGraph("nax_bf16_row_exact_q6_g64_r3_rps4_bf16", &node_q6_r3_rps4, &node_store_bf16, VT_BF16, &.{});
pub const graph_q6_g64_r4_rps4_bf16 = makeSingleGraph("nax_bf16_row_exact_q6_g64_r4_rps4_bf16", &node_q6_r4_rps4, &node_store_bf16, VT_BF16, &.{});
pub const graph_q6_g64_r5_rps2_bf16 = makeSingleGraph("nax_bf16_row_exact_q6_g64_r5_rps2_bf16", &node_q6_r5_rps2, &node_store_bf16, VT_BF16, &.{});
pub const graph_q6_g64_r6_rps2_bf16 = makeSingleGraph("nax_bf16_row_exact_q6_g64_r6_rps2_bf16", &node_q6_r6_rps2, &node_store_bf16, VT_BF16, &.{});
pub const graph_q6_g64_r7_rps2_bf16 = makeSingleGraph("nax_bf16_row_exact_q6_g64_r7_rps2_bf16", &node_q6_r7_rps2, &node_store_bf16, VT_BF16, &.{});
pub const graph_q6_g64_r8_rps2_bf16 = makeSingleGraph("nax_bf16_row_exact_q6_g64_r8_rps2_bf16", &node_q6_r8_rps2, &node_store_bf16, VT_BF16, &.{});

// Single Q6-G64 BF16-rounded F32 graphs (direct logits_f32 without separate cast).
// Kept runtime-Params: M5 Ultra Tier-2 proof measured zero gain for Q6 lm_head (no constant without a gain).
pub const graph_q6_g64_r1_rps4_f32 = makeSingleGraph("nax_bf16_row_exact_q6_g64_r1_rps4_f32", &node_q6_r1_rps4, &node_store_bf16_as_f32, VT_F32, &.{});
pub const graph_q6_g64_r2_rps4_f32 = makeSingleGraph("nax_bf16_row_exact_q6_g64_r2_rps4_f32", &node_q6_r2_rps4, &node_store_bf16_as_f32, VT_F32, &.{});
pub const graph_q6_g64_r3_rps4_f32 = makeSingleGraph("nax_bf16_row_exact_q6_g64_r3_rps4_f32", &node_q6_r3_rps4, &node_store_bf16_as_f32, VT_F32, &.{});
pub const graph_q6_g64_r4_rps4_f32 = makeSingleGraph("nax_bf16_row_exact_q6_g64_r4_rps4_f32", &node_q6_r4_rps4, &node_store_bf16_as_f32, VT_F32, &.{});
pub const graph_q6_g64_r4_rps2_f32 = makeSingleGraph("nax_bf16_row_exact_q6_g64_r4_rps2_f32", &node_q6_r4_rps2, &node_store_bf16_as_f32, VT_F32, &.{});
pub const graph_q6_g64_r5_rps2_f32 = makeSingleGraph("nax_bf16_row_exact_q6_g64_r5_rps2_f32", &node_q6_r5_rps2, &node_store_bf16_as_f32, VT_F32, &.{});
pub const graph_q6_g64_r6_rps2_f32 = makeSingleGraph("nax_bf16_row_exact_q6_g64_r6_rps2_f32", &node_q6_r6_rps2, &node_store_bf16_as_f32, VT_F32, &.{});
pub const graph_q6_g64_r7_rps2_f32 = makeSingleGraph("nax_bf16_row_exact_q6_g64_r7_rps2_f32", &node_q6_r7_rps2, &node_store_bf16_as_f32, VT_F32, &.{});
pub const graph_q6_g64_r8_rps2_f32 = makeSingleGraph("nax_bf16_row_exact_q6_g64_r8_rps2_f32", &node_q6_r8_rps2, &node_store_bf16_as_f32, VT_F32, &.{});

pub const ALL_GRAPHS = [_]tree.Graph{
    graph_q8_g64_r1_rps1_bf16,
    graph_q8_g64_r1_rps4_bf16,
    graph_q8_g64_r2_rps2_bf16,
    graph_q8_g64_r4_rps2_bf16,
    graph_q8_g64_r5_rps2_bf16,
    graph_q8_g64_r6_rps2_bf16,
    graph_q8_g64_r7_rps2_bf16,
    graph_q8_g64_r8_rps2_bf16,
    graph_group4_q8_g64_r1_rps2_bf16,
    graph_group4_q8_g64_r1_rps4_bf16,
    graph_group4_q8_g64_r2_rps4_bf16,
    graph_group4_q8_g64_r4_rps4_m4_bf16,
    graph_group4_q8_g64_r4_rps4_bf16,
    graph_group4_q8_g64_r4_rps2_bf16,
    graph_group4_q8_g64_r5_rps2_bf16,
    graph_group4_q8_g64_r6_rps2_bf16,
    graph_group4_q8_g64_r7_rps2_bf16,
    graph_group4_q8_g64_r8_rps2_bf16,
    graph_q6_g64_r1_rps4_bf16,
    graph_q6_g64_r2_rps4_bf16,
    graph_q6_g64_r3_rps4_bf16,
    graph_q6_g64_r4_rps4_bf16,
    graph_q6_g64_r5_rps2_bf16,
    graph_q6_g64_r6_rps2_bf16,
    graph_q6_g64_r7_rps2_bf16,
    graph_q6_g64_r8_rps2_bf16,
    graph_q6_g64_r1_rps4_f32,
    graph_q6_g64_r2_rps4_f32,
    graph_q6_g64_r3_rps4_f32,
    graph_q6_g64_r4_rps4_f32,
    graph_q6_g64_r4_rps2_f32,
    graph_q6_g64_r5_rps2_f32,
    graph_q6_g64_r6_rps2_f32,
    graph_q6_g64_r7_rps2_f32,
    graph_q6_g64_r8_rps2_f32,
};
