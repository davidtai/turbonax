// SPDX-License-Identifier: Apache-2.0
//! Composable Standard BF16 NAX Dense NT Matmul kernel-group DAG graphs (`turbonax-nax-bf16`).
//!
//! Single-owner domain bounds for `encodeBf16Dense`:
//!   - `MIN_M .. MAX_M` (`1..65536`), with `M <= NARROW_MAX_M` (`16`) routed to `bm16` and `M > 16` to `bm64`.
//!   - `MIN_N .. MAX_N` (`1..65536`)
//!   - `MIN_K .. MAX_K` (`64..65536`, multiples of `ALIGN_K = 64`, matching v1 `src/root.zig`).

const std = @import("std");
const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;

pub const ServedShape = struct {
    name: []const u8,
    n: u32,
    k: u32,
};

/// Single-owner served Qwen4 BF16 dense NT projection table (`in_proj_ab`, `ple_proj`).
pub const SERVED_SHAPES = [_]ServedShape{
    .{ .name = "in_proj_ab", .n = 64, .k = 2048 },
    .{ .name = "ple_proj", .n = 256, .k = 2048 },
};

pub const MIN_M: u32 = 1;
pub const NARROW_MAX_M: u32 = 16;
pub const MAX_M: u32 = 18432;
pub const ALIGN_K: u32 = 64;

pub const BM_NARROW: u32 = 16;
pub const BM_DENSE: u32 = 64;
pub const BN_TILE: u32 = 64;
pub const NSG_TILE: u32 = 4;
pub const SWZ_DENSE: u32 = 3;

comptime {
    if (MIN_M == 0 or NARROW_MAX_M < MIN_M or MAX_M < NARROW_MAX_M)
        @compileError("invalid M domain bounds");
    for (SERVED_SHAPES) |sh| {
        if (sh.n == 0 or sh.k == 0 or (sh.k % ALIGN_K) != 0)
            @compileError("invalid served BF16 shape");
    }
}

pub const GraphEntry = struct {
    graph: tree.Graph,
    math_mode: []const u8 = "mlx_safe",
};

const ALL_DTYPES = [_]c.DType{ .float32, .bfloat16 };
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

const METAL_ONLY_BACKEND: c.BackendImpls = .{
    .metal = .{ .entry_symbol = "qs_fusion_metal", .source_file = "fusion_metal.qk.hpp" },
    .cuda = null,
    .hip = null,
    .rdna4_hsa = null,
};

const TILES_BF16 = [_]c.TileShape{
    .{ .m = BM_NARROW, .n = BN_TILE, .k = ALIGN_K },
    .{ .m = BM_DENSE, .n = BN_TILE, .k = ALIGN_K },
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
    .head_idx = false,
};

const COL_CONTEXT: c.ContextMask = .{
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

fn refCore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_bf16_gemm_core");
}
fn refAct(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_bf16_act_loader");
}
fn refWeight(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("bf16_dense_weight_loader");
}
fn refStore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_bf16_store_bf16");
}

pub const node_nax_bf16_act_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_bf16_act_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILES_BF16,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = BM_NARROW,
        .block_k = ALIGN_K,
        .cpp_symbol = "NaxBf16ActLoader",
        .cpp_header = "nax_bf16/nax_bf16_gemm_core.qkh.hpp",
    },
    refAct,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_bf16_dense_weight_loader: tree.KernelNode = tree.KernelNode.init(
    "bf16_dense_weight_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILES_BF16,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "w_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = BM_NARROW,
        .block_k = ALIGN_K,
        .cpp_symbol = "Bf16DenseWeightLoader",
        .cpp_header = "nax_bf16/nax_bf16_gemm_core.qkh.hpp",
    },
    refWeight,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_nax_bf16_store_bf16: tree.KernelNode = tree.KernelNode.init(
    "nax_bf16_store_bf16",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILES_BF16,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "y_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = BM_NARROW,
        .block_k = ALIGN_K,
        .cpp_symbol = "NaxBf16StoreBf16",
        .cpp_header = "nax_bf16/nax_bf16_gemm_core.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

const BF16_MATMUL_SLOTS: tree.GemvSlotContracts = .{
    .act_prepass = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILES_BF16,
        .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .act = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILES_BF16,
        .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .weight = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILES_BF16,
        .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .k_fold = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILES_BF16,
        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILES_BF16,
        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

fn makeBf16GemmGraph(
    comptime id: []const u8,
    comptime bm: u16,
    comptime bn: u16,
    comptime nsg: u8,
    comptime swz: u8,
) tree.Graph {
    return .{
        .single = .{
            .matmul = .{
                .id = id,
                .contract = .{
                    .role = .core_matmul,
                    .in_arity = 2,
                    .out_arity = 1,
                    .granularity = .tile_2d,
                    .supported_tiles = &.{.{ .m = bm, .n = bn, .k = ALIGN_K }},
                    .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        .{ .name = "m_dim", .spec = .scalar_u32, .required = true },
                        .{ .name = "n_dim", .spec = .scalar_u32, .required = true },
                        .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = bm,
                    .block_k = ALIGN_K,
                    .cpp_symbol = "NaxBf16GemmCore",
                    .cpp_header = "nax_bf16/nax_bf16_gemm_core.qkh.hpp",
                },
                .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
                .tile_config = .{
                    .bm = bm,
                    .bn = bn,
                    .fg = ALIGN_K,
                    .nsg = nsg,
                    .sg_b = 1,
                    .mode2_pipe = false,
                    .paired_n = false,
                    .split_k = 1,
                    .swz = swz,
                    .comptime_n = 0,
                    .comptime_k = 0,
                    .bf16_layout = null,
                },
                .weight_value_type = null,
                .cpu_ref = refCore,
                .impls = METAL_ONLY_BACKEND,
                .slots = .{
                    .act_prepass = null,
                    .act = &node_nax_bf16_act_loader,
                    .weight = &node_bf16_dense_weight_loader,
                    .k_fold = null,
                    .store = &node_nax_bf16_store_bf16,
                },
                .slot_contracts = BF16_MATMUL_SLOTS,
            },
        },
    };
}

pub const graph_nax_bf16_gemm_nt_bm16_bf16 = makeBf16GemmGraph(
    "nax_bf16_gemm_nt_bm16_bf16",
    BM_NARROW,
    BN_TILE,
    NSG_TILE,
    0,
);

pub const graph_nax_bf16_gemm_nt_bm64_bf16 = makeBf16GemmGraph(
    "nax_bf16_gemm_nt_bm64_bf16",
    BM_DENSE,
    BN_TILE,
    NSG_TILE,
    SWZ_DENSE,
);

pub const GRAPHS = [_]GraphEntry{
    .{ .graph = graph_nax_bf16_gemm_nt_bm16_bf16, .math_mode = "mlx_safe" },
    .{ .graph = graph_nax_bf16_gemm_nt_bm64_bf16, .math_mode = "mlx_safe" },
};

pub const Bf16GemmParams = extern struct {
    m_dim: u32,
    n_dim: u32,
    k_dim: u32,
};

comptime {
    for (GRAPHS) |entry| {
        const abi = params.deriveRootAbiLayout(entry.graph.single, .metal);
        if (abi.params_size != @sizeOf(Bf16GemmParams)) {
            @compileError("Bf16GemmParams ABI size mismatch");
        }
    }
}
