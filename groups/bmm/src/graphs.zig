// SPDX-License-Identifier: Apache-2.0
//! Composable KGDAG graph definitions for `BmmBf16Core` (batched BF16 NAX GEMM over strided views).

const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;

pub const BmmBf16Params = params.HostParamsType(graph_m0_128x128_sg16_nk_bf16.single);

const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_F16: c.ValueType = .{ .dtype = .float16 };
const VT_F32: c.ValueType = .{ .dtype = .float32 };
const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };

const ALL_DTYPES = [_]c.DType{ .float32, .bfloat16, .float16 };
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
    .{ .m = 64, .n = 128, .k = 64 },
    .{ .m = 128, .n = 128, .k = 64 },
    .{ .m = 256, .n = 128, .k = 64 },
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

const CORE_HDR = "bmm/bmm_bf16_core.qkh.hpp";

fn refLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("BmmTileLoader");
}
fn refStore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("BmmStore");
}
fn refCore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("BmmBf16Core");
}

const LOADER_OPERANDS = [_]c.OperandDecl{
    .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "w_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
};

const CORE_OPERANDS = [_]c.OperandDecl{
    .{ .name = "b_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "m_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "n_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "x_sb_lo", .spec = .scalar_u32, .required = true },
    .{ .name = "x_sb_hi", .spec = .scalar_u32, .required = true },
    .{ .name = "x_sm", .spec = .scalar_u32, .required = true },
    .{ .name = "x_sk", .spec = .scalar_u32, .required = true },
    .{ .name = "w_sb_lo", .spec = .scalar_u32, .required = true },
    .{ .name = "w_sb_hi", .spec = .scalar_u32, .required = true },
    .{ .name = "w_s1", .spec = .scalar_u32, .required = true },
    .{ .name = "w_s2", .spec = .scalar_u32, .required = true },
    .{ .name = "y_sb_lo", .spec = .scalar_u32, .required = true },
    .{ .name = "y_sb_hi", .spec = .scalar_u32, .required = true },
    .{ .name = "y_sr", .spec = .scalar_u32, .required = true },
    .{ .name = "swz", .spec = .scalar_u32, .required = true },
    .{ .name = "order_2d", .spec = .scalar_u32, .required = true },
};

fn makeLoaderNode(comptime id: []const u8, comptime sym: []const u8) tree.KernelNode {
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
            .operands = &LOADER_OPERANDS,
            .needs_context = FULL_CTX,
            .load_schedule = .default,
            .block_m = 64,
            .block_k = 64,
            .cpp_symbol = sym,
            .cpp_header = CORE_HDR,
        },
        refLoader,
        METAL_ONLY,
        null,
        null,
    );
}

fn makeStoreNode(comptime id: []const u8, comptime sym: []const u8, comptime out_vt: c.ValueType) tree.KernelNode {
    const ops = comptime [_]c.OperandDecl{
        .{ .name = "y_out", .spec = .{ .buffer_wo = .{ .value_type = out_vt, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    };
    return tree.KernelNode.init(
        id,
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .tile_2d,
            .supported_tiles = &TILES,
            .type_pairs = &.{.{ .in = VT_F32, .out = out_vt }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &ops,
            .needs_context = FULL_CTX,
            .load_schedule = .default,
            .block_m = 64,
            .block_k = 64,
            .cpp_symbol = sym,
            .cpp_header = CORE_HDR,
        },
        refStore,
        METAL_ONLY,
        null,
        null,
    );
}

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

const store_bf16 = makeStoreNode("bmm_store_bf16", "BmmStoreBf16", VT_BF16);
const store_f16 = makeStoreNode("bmm_store_f16", "BmmStoreF16", VT_F16);
const store_f32 = makeStoreNode("bmm_store_f32", "BmmStoreF32", VT_F32);

fn makeGraph(
    comptime id: []const u8,
    comptime loader_node: tree.KernelNode,
    comptime store_node: tree.KernelNode,
    comptime out_vt: c.ValueType,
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
                    .operands = &CORE_OPERANDS,
                    .needs_context = FULL_CTX,
                    .load_schedule = .default,
                    .block_m = 64,
                    .block_k = 64,
                    .cpp_symbol = "BmmBf16Core",
                    .cpp_header = CORE_HDR,
                },
                CONSTRAINTS,
                0,
                refCore,
                METAL_ONLY,
                .{ .in = &loader_node, .store = &store_node },
                makeSlots(out_vt),
            ),
        },
    };
}

const ld_m0_128_sg16_nk = makeLoaderNode("bmm_ld_m0_128_sg16_nk", "BmmM0_128x128_Sg16_Nk");
const ld_m0_128_sg16_kn = makeLoaderNode("bmm_ld_m0_128_sg16_kn", "BmmM0_128x128_Sg16_Kn");
const ld_m0_256_sg16_nk = makeLoaderNode("bmm_ld_m0_256_sg16_nk", "BmmM0_256x128_Sg16_Nk");
const ld_m0_256_sg16_kn = makeLoaderNode("bmm_ld_m0_256_sg16_kn", "BmmM0_256x128_Sg16_Kn");
const ld_m0_64_sg4_nk = makeLoaderNode("bmm_ld_m0_64_sg4_nk", "BmmM0_64x128_Sg4_Nk");
const ld_m0_64_sg4_kn = makeLoaderNode("bmm_ld_m0_64_sg4_kn", "BmmM0_64x128_Sg4_Kn");
const ld_m0_128_sg8_nk = makeLoaderNode("bmm_ld_m0_128_sg8_nk", "BmmM0_128x128_Sg8_Nk");
const ld_m0_128_sg8_kn = makeLoaderNode("bmm_ld_m0_128_sg8_kn", "BmmM0_128x128_Sg8_Kn");
const ld_m1_64_sg4_nk = makeLoaderNode("bmm_ld_m1_64_sg4_nk", "BmmM1_64x128_Sg4_Nk");
const ld_m1_64_sg4_kn = makeLoaderNode("bmm_ld_m1_64_sg4_kn", "BmmM1_64x128_Sg4_Kn");

pub const graph_m0_128x128_sg16_nk_bf16 = makeGraph("bmm_bf16_m0_128x128_sg16_nk_bf16", ld_m0_128_sg16_nk, store_bf16, VT_BF16);
pub const graph_m0_128x128_sg16_nk_f16 = makeGraph("bmm_bf16_m0_128x128_sg16_nk_f16", ld_m0_128_sg16_nk, store_f16, VT_F16);
pub const graph_m0_128x128_sg16_nk_f32 = makeGraph("bmm_bf16_m0_128x128_sg16_nk_f32", ld_m0_128_sg16_nk, store_f32, VT_F32);
pub const graph_m0_128x128_sg16_kn_bf16 = makeGraph("bmm_bf16_m0_128x128_sg16_kn_bf16", ld_m0_128_sg16_kn, store_bf16, VT_BF16);
pub const graph_m0_128x128_sg16_kn_f16 = makeGraph("bmm_bf16_m0_128x128_sg16_kn_f16", ld_m0_128_sg16_kn, store_f16, VT_F16);
pub const graph_m0_128x128_sg16_kn_f32 = makeGraph("bmm_bf16_m0_128x128_sg16_kn_f32", ld_m0_128_sg16_kn, store_f32, VT_F32);

pub const graph_m0_256x128_sg16_nk_bf16 = makeGraph("bmm_bf16_m0_256x128_sg16_nk_bf16", ld_m0_256_sg16_nk, store_bf16, VT_BF16);
pub const graph_m0_256x128_sg16_nk_f16 = makeGraph("bmm_bf16_m0_256x128_sg16_nk_f16", ld_m0_256_sg16_nk, store_f16, VT_F16);
pub const graph_m0_256x128_sg16_nk_f32 = makeGraph("bmm_bf16_m0_256x128_sg16_nk_f32", ld_m0_256_sg16_nk, store_f32, VT_F32);
pub const graph_m0_256x128_sg16_kn_bf16 = makeGraph("bmm_bf16_m0_256x128_sg16_kn_bf16", ld_m0_256_sg16_kn, store_bf16, VT_BF16);
pub const graph_m0_256x128_sg16_kn_f16 = makeGraph("bmm_bf16_m0_256x128_sg16_kn_f16", ld_m0_256_sg16_kn, store_f16, VT_F16);
pub const graph_m0_256x128_sg16_kn_f32 = makeGraph("bmm_bf16_m0_256x128_sg16_kn_f32", ld_m0_256_sg16_kn, store_f32, VT_F32);

pub const graph_m0_64x128_sg4_nk_bf16 = makeGraph("bmm_bf16_m0_64x128_sg4_nk_bf16", ld_m0_64_sg4_nk, store_bf16, VT_BF16);
pub const graph_m0_64x128_sg4_nk_f16 = makeGraph("bmm_bf16_m0_64x128_sg4_nk_f16", ld_m0_64_sg4_nk, store_f16, VT_F16);
pub const graph_m0_64x128_sg4_nk_f32 = makeGraph("bmm_bf16_m0_64x128_sg4_nk_f32", ld_m0_64_sg4_nk, store_f32, VT_F32);
pub const graph_m0_64x128_sg4_kn_bf16 = makeGraph("bmm_bf16_m0_64x128_sg4_kn_bf16", ld_m0_64_sg4_kn, store_bf16, VT_BF16);
pub const graph_m0_64x128_sg4_kn_f16 = makeGraph("bmm_bf16_m0_64x128_sg4_kn_f16", ld_m0_64_sg4_kn, store_f16, VT_F16);
pub const graph_m0_64x128_sg4_kn_f32 = makeGraph("bmm_bf16_m0_64x128_sg4_kn_f32", ld_m0_64_sg4_kn, store_f32, VT_F32);

pub const graph_m0_128x128_sg8_nk_bf16 = makeGraph("bmm_bf16_m0_128x128_sg8_nk_bf16", ld_m0_128_sg8_nk, store_bf16, VT_BF16);
pub const graph_m0_128x128_sg8_nk_f16 = makeGraph("bmm_bf16_m0_128x128_sg8_nk_f16", ld_m0_128_sg8_nk, store_f16, VT_F16);
pub const graph_m0_128x128_sg8_nk_f32 = makeGraph("bmm_bf16_m0_128x128_sg8_nk_f32", ld_m0_128_sg8_nk, store_f32, VT_F32);
pub const graph_m0_128x128_sg8_kn_bf16 = makeGraph("bmm_bf16_m0_128x128_sg8_kn_bf16", ld_m0_128_sg8_kn, store_bf16, VT_BF16);
pub const graph_m0_128x128_sg8_kn_f16 = makeGraph("bmm_bf16_m0_128x128_sg8_kn_f16", ld_m0_128_sg8_kn, store_f16, VT_F16);
pub const graph_m0_128x128_sg8_kn_f32 = makeGraph("bmm_bf16_m0_128x128_sg8_kn_f32", ld_m0_128_sg8_kn, store_f32, VT_F32);

pub const graph_m1_64x128_sg4_nk_bf16 = makeGraph("bmm_bf16_m1_64x128_sg4_nk_bf16", ld_m1_64_sg4_nk, store_bf16, VT_BF16);
pub const graph_m1_64x128_sg4_nk_f16 = makeGraph("bmm_bf16_m1_64x128_sg4_nk_f16", ld_m1_64_sg4_nk, store_f16, VT_F16);
pub const graph_m1_64x128_sg4_nk_f32 = makeGraph("bmm_bf16_m1_64x128_sg4_nk_f32", ld_m1_64_sg4_nk, store_f32, VT_F32);
pub const graph_m1_64x128_sg4_kn_bf16 = makeGraph("bmm_bf16_m1_64x128_sg4_kn_bf16", ld_m1_64_sg4_kn, store_bf16, VT_BF16);
pub const graph_m1_64x128_sg4_kn_f16 = makeGraph("bmm_bf16_m1_64x128_sg4_kn_f16", ld_m1_64_sg4_kn, store_f16, VT_F16);
pub const graph_m1_64x128_sg4_kn_f32 = makeGraph("bmm_bf16_m1_64x128_sg4_kn_f32", ld_m1_64_sg4_kn, store_f32, VT_F32);

pub const GraphEntry = struct {
    graph: tree.Graph,
    unserved_math_mode: ?[]const u8 = "mlx_safe",
};

pub const GRAPHS = [_]GraphEntry{
    .{ .graph = graph_m0_128x128_sg16_nk_bf16 },
    .{ .graph = graph_m0_128x128_sg16_nk_f16 },
    .{ .graph = graph_m0_128x128_sg16_nk_f32 },
    .{ .graph = graph_m0_128x128_sg16_kn_bf16 },
    .{ .graph = graph_m0_128x128_sg16_kn_f16 },
    .{ .graph = graph_m0_128x128_sg16_kn_f32 },
    .{ .graph = graph_m0_256x128_sg16_nk_bf16 },
    .{ .graph = graph_m0_256x128_sg16_nk_f16 },
    .{ .graph = graph_m0_256x128_sg16_nk_f32 },
    .{ .graph = graph_m0_256x128_sg16_kn_bf16 },
    .{ .graph = graph_m0_256x128_sg16_kn_f16 },
    .{ .graph = graph_m0_256x128_sg16_kn_f32 },
    .{ .graph = graph_m0_64x128_sg4_nk_bf16 },
    .{ .graph = graph_m0_64x128_sg4_nk_f16 },
    .{ .graph = graph_m0_64x128_sg4_nk_f32 },
    .{ .graph = graph_m0_64x128_sg4_kn_bf16 },
    .{ .graph = graph_m0_64x128_sg4_kn_f16 },
    .{ .graph = graph_m0_64x128_sg4_kn_f32 },
    .{ .graph = graph_m0_128x128_sg8_nk_bf16 },
    .{ .graph = graph_m0_128x128_sg8_nk_f16 },
    .{ .graph = graph_m0_128x128_sg8_nk_f32 },
    .{ .graph = graph_m0_128x128_sg8_kn_bf16 },
    .{ .graph = graph_m0_128x128_sg8_kn_f16 },
    .{ .graph = graph_m0_128x128_sg8_kn_f32 },
    .{ .graph = graph_m1_64x128_sg4_nk_bf16 },
    .{ .graph = graph_m1_64x128_sg4_nk_f16 },
    .{ .graph = graph_m1_64x128_sg4_nk_f32 },
    .{ .graph = graph_m1_64x128_sg4_kn_bf16 },
    .{ .graph = graph_m1_64x128_sg4_kn_f16 },
    .{ .graph = graph_m1_64x128_sg4_kn_f32 },
};

comptime {
    @setEvalBranchQuota(200_000);
    for (GRAPHS) |entry| {
        _ = tree.assertValidGraph(entry.graph, .fast_lossless, .metal);
    }
    if (@sizeOf(BmmBf16Params) != 68) @compileError("BmmBf16Params must be 17 u32 words (68 bytes)");
}
