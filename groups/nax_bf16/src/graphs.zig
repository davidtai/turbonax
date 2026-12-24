// SPDX-License-Identifier: Apache-2.0
//! Composable Metal 4.0 KGDAG graphs for parameterized MLX affine quantized BF16 matmul
//! and row-selective embedding gather (`turbonax_nax_bf16`).
//!
//! Single-owner parameterized loader family (`BITS in {4, 6, 8}`, `GROUP_SIZE in {32, 64, 128}`)
//! shared across all five composable cores:
//!   1. `NaxBf16MatmulCore`        — Prefill NAX staged (double-buffered, `WM=4, WN=1`),
//!                                    Split-K (`f32` partials), and TGP (`BM=32/64, WM=2, WN=2`)
//!   2. `NaxBf16SplitKAccumCore`   — Split-K `f32 -> bf16` reduction
//!   3. `MlxAffineQmvFastCore` / `MlxAffineQmvGeneralCore` — `M = 1` fast & general QMV
//!   4. `MlxAffineQmvWideCore`     — `M = 2..16` non-NAX multi-row QMV (`VECS_PER_TG in {2..8}`,
//!                                    weights unpacked ONCE per block of rows)
//!   5. `MlxAffineQmvNaxCore`      — `M = 4..16`/`6..16` NAX small-M (`WK=8, BN=32`, weights
//!                                    unpacked ONCE across up to 16 rows into 16x32x16 NAX MMA)
//!   6. `MlxAffineEmbedGatherCore` — Row-selective embedding gather reading only the `M`
//!                                    requested rows from `[V, K]` quantized embedding tables.

const std = @import("std");
const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;

// ── Single-owner geometry & domain constants ──
pub const SUPPORTED_BITS = [_]u32{ 4, 6, 8 };
pub const SUPPORTED_GROUP_SIZES = [_]u32{ 32, 64, 128 };

pub const QMM_NAX_BM: u32 = 64;
pub const QMM_NAX_BM32: u32 = 32;
pub const QMM_NAX_BN: u32 = 64;
pub const QMM_NAX_BK: u32 = 64;
pub const QMM_NAX_NSG: u32 = 4;
pub const QMM_NAX_TGP_STRIDE: u32 = QMM_NAX_BK + 8; // 72
pub const QMM_NAX_STAGED_SMEM_BYTES: u32 = 2 * QMM_NAX_BN * QMM_NAX_TGP_STRIDE * 2; // 18,432 B
pub const QMM_NAX_TGP_SMEM_BYTES: u32 = QMM_NAX_BN * QMM_NAX_TGP_STRIDE * 2; // 9,216 B

pub const QMV_WIDE_MIN_VECS: u32 = 2;
pub const QMV_WIDE_MAX_VECS: u32 = 8;
pub const QMV_NAX_MAX_M: u32 = 16;
pub const QMV_NAX_WK: u32 = 8;
pub const QMV_NAX_BN: u32 = 32;
pub const QMV_NAX_BK: u32 = 128;
pub const QMV_NAX_SMEM_BYTES: u32 = (QMV_NAX_WK - 1) * 16 * QMV_NAX_BN * 4; // 14,336 B

pub const EMBED_TG_THREADS: u32 = 128;

pub const AffineFormat = struct {
    bits: u32,
    group_size: u32,

    pub fn isSupportedParameter(self: AffineFormat) bool {
        const b_ok = self.bits == 4 or self.bits == 6 or self.bits == 8;
        const g_ok = self.group_size == 32 or self.group_size == 64 or self.group_size == 128;
        return b_ok and g_ok;
    }

    pub fn packFactor8(self: AffineFormat) u32 {
        return if (self.bits == 6) 4 else 8 / self.bits;
    }

    pub fn packFactor32(self: AffineFormat) u32 {
        return if (self.bits == 6) 4 else 32 / self.bits;
    }

    pub fn bytesPerPack8(self: AffineFormat) u32 {
        return if (self.bits == 6) 3 else 1;
    }

    /// `qmv_fast` K alignment (`quantized.cpp:481`, `packs_per_thread * pack_factor_32 * 32`):
    /// Q4 -> 512, Q6 -> 256, Q8 -> 256.
    pub fn qmvFastKAlignment(self: AffineFormat) u32 {
        const pack_32: u32 = if (self.bits == 6) 4 else 32 / self.bits;
        return pack_32 * 2 * 32;
    }

    pub fn packedWordsPerRow(self: AffineFormat, k: u32) u32 {
        return (k * self.bits) / 32;
    }

    pub fn groupsPerRow(self: AffineFormat, k: u32) u32 {
        return k / self.group_size;
    }
};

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
    .max_buffers = 12,
};

const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };
const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_U32: c.ValueType = .{ .dtype = .uint32 };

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
    .row_len = false,
    .head_idx = false,
};

fn roBuf(comptime name: []const u8, comptime vt: c.ValueType, comptime domain: c.IndexDomain) c.OperandDecl {
    return .{
        .name = name,
        .spec = .{ .buffer_ro = .{ .value_type = vt, .addr_space = .device_global, .index_domain = domain } },
        .required = true,
    };
}

fn woBuf(comptime name: []const u8, comptime vt: c.ValueType, comptime domain: c.IndexDomain) c.OperandDecl {
    return .{
        .name = name,
        .spec = .{ .buffer_wo = .{ .value_type = vt, .addr_space = .device_global, .index_domain = domain } },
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

// ── Host parameter structs (ABI-verified at comptime in dispatchers) ──
pub const MatmulParams = extern struct {
    m_dim: u32,
    n_dim: u32,
    k_dim: u32,
};

pub const MatmulSplitKParams = extern struct {
    m_dim: u32,
    n_dim: u32,
    k_dim: u32,
    k_partition_size: u32,
};

pub const SplitKAccumParams = extern struct {
    m_dim: u32,
    n_dim: u32,
    k_partitions: u32,
};

pub const QmvParams = extern struct {
    m_dim: u32,
    n_dim: u32,
    k_dim: u32,
};

pub const EmbedGatherParams = extern struct {
    m_dim: u32,
    vocab_dim: u32,
    k_dim: u32,
};

// ── 1. Parameterized MLX Affine Weight Loader Family (bits in {4,6,8} x gs in {32,64,128}) ──

const TILE_NAX_BF16 = [_]c.TileShape{
    .{ .m = 64, .n = 64, .k = 64 },
    .{ .m = 32, .n = 64, .k = 64 },
};

const TILE_ROW = [_]c.TileShape{
    .{ .m = 1, .n = 32, .k = 32 },
    .{ .m = 1, .n = 64, .k = 64 },
    .{ .m = 1, .n = 128, .k = 128 },
};

fn loaderCppSymbol(comptime bits: u32, comptime gs: u32) []const u8 {
    return std.fmt.comptimePrint("MlxAffineQ{d}G{d}WeightLoader", .{ bits, gs });
}

fn makeMatmulWeightLoaderNode(comptime bits: u32, comptime gs: u32) tree.KernelNode {
    const id = std.fmt.comptimePrint("mlx_affine_q{d}_g{d}_weight_loader", .{ bits, gs });
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .tile_2d,
            .supported_tiles = &TILE_NAX_BF16,
            .type_pairs = &.{.{ .in = VT_U32, .out = VT_BF16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                roBuf("w_q", VT_U32, .tile),
                roBuf("w_scales", VT_BF16, .group),
                roBuf("w_biases", VT_BF16, .group),
            },
            .needs_context = .{
                .row_idx = false,
                .col_idx = true,
                .k_idx = true,
                .batch_idx = false,
                .group_idx = true,
                .lane_idx = true,
                .warp_idx = true,
                .row_len = false,
                .head_idx = false,
            },
            .load_schedule = .default,
            .block_m = 64,
            .block_k = 64,
            .cpp_symbol = loaderCppSymbol(bits, gs),
            .cpp_header = "nax_bf16/nax_bf16_mlx_affine_loaders.qkh.hpp",
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

fn makeMapWeightHookNode(
    comptime id_prefix: []const u8,
    comptime bits: u32,
    comptime gs: u32,
    comptime in_vt: c.ValueType,
) tree.KernelNode {
    const id = std.fmt.comptimePrint("{s}_q{d}_g{d}_weight_hook", .{ id_prefix, bits, gs });
    return tree.KernelNode.init(
        id,
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILE_ROW,
            .type_pairs = &.{.{ .in = in_vt, .out = VT_BF16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                roBuf("w_q", VT_U32, .row),
                roBuf("w_scales", VT_BF16, .group),
                roBuf("w_biases", VT_BF16, .group),
            },
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = @intCast(gs),
            .cpp_symbol = loaderCppSymbol(bits, gs),
            .cpp_header = "nax_bf16/nax_bf16_mlx_affine_loaders.qkh.hpp",
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

// All 9 parameterized loader nodes (single-owner `MlxAffineLoaderImpl<BITS, GROUP_SIZE>`).
pub const node_mlx_q4_g32_weight_loader = makeMatmulWeightLoaderNode(4, 32);
pub const node_mlx_q4_g64_weight_loader = makeMatmulWeightLoaderNode(4, 64);
pub const node_mlx_q4_g128_weight_loader = makeMatmulWeightLoaderNode(4, 128);
pub const node_mlx_q6_g32_weight_loader = makeMatmulWeightLoaderNode(6, 32);
pub const node_mlx_q6_g64_weight_loader = makeMatmulWeightLoaderNode(6, 64);
pub const node_mlx_q6_g128_weight_loader = makeMatmulWeightLoaderNode(6, 128);
pub const node_mlx_q8_g32_weight_loader = makeMatmulWeightLoaderNode(8, 32);
pub const node_mlx_q8_g64_weight_loader = makeMatmulWeightLoaderNode(8, 64);
pub const node_mlx_q8_g128_weight_loader = makeMatmulWeightLoaderNode(8, 128);

fn matmulWeightLoaderPtr(comptime bits: u32, comptime gs: u32) *const tree.KernelNode {
    return switch (bits) {
        4 => switch (gs) {
            32 => &node_mlx_q4_g32_weight_loader,
            64 => &node_mlx_q4_g64_weight_loader,
            128 => &node_mlx_q4_g128_weight_loader,
            else => @compileError("unsupported group_size"),
        },
        6 => switch (gs) {
            32 => &node_mlx_q6_g32_weight_loader,
            64 => &node_mlx_q6_g64_weight_loader,
            128 => &node_mlx_q6_g128_weight_loader,
            else => @compileError("unsupported group_size"),
        },
        8 => switch (gs) {
            32 => &node_mlx_q8_g32_weight_loader,
            64 => &node_mlx_q8_g64_weight_loader,
            128 => &node_mlx_q8_g128_weight_loader,
            else => @compileError("unsupported group_size"),
        },
        else => @compileError("unsupported bits"),
    };
}

// ── 2. Prefill NAX MatmulCore Nodes & Graphs ──

pub const node_nax_bf16_act_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_bf16_act_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_BF16,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{roBuf("x_in", VT_BF16, .tile)},
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 64,
        .cpp_symbol = "NaxBf16ActLoader",
        .cpp_header = "nax_bf16/nax_bf16_mlx_affine_loaders.qkh.hpp",
    },
    refStub("nax_bf16_act_loader"),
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
        .supported_tiles = &TILE_NAX_BF16,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{woBuf("y_out", VT_BF16, .tile)},
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 64,
        .cpp_symbol = "NaxBf16StoreBf16",
        .cpp_header = "nax_bf16/nax_bf16_matmul_core.qkh.hpp",
    },
    refStub("nax_bf16_store_bf16"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_nax_bf16_store_splitk_f32: tree.KernelNode = tree.KernelNode.init(
    "nax_bf16_store_splitk_f32",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_BF16,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            woBuf("y_out", VT_F32, .tile),
            scalarU32("k_partition_size"),
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 64,
        .cpp_symbol = "NaxBf16StoreSplitKF32",
        .cpp_header = "nax_bf16/nax_bf16_matmul_core.qkh.hpp",
    },
    refStub("nax_bf16_store_splitk_f32"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const NAX_BF16_MATMUL_SLOTS: tree.GemvSlotContracts = .{
    .act_prepass = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILE_NAX_BF16,
        .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .act = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILE_NAX_BF16,
        .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .weight = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILE_NAX_BF16,
        .accepted_type_pairs = &.{.{ .in = VT_U32, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .k_fold = .{
        .accepted_granularity = .block_1d,
        .accepted_tiles = &TILE_NAX_BF16,
        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILE_NAX_BF16,
        .accepted_type_pairs = &.{ .{ .in = VT_F32, .out = VT_BF16 }, .{ .in = VT_F32, .out = VT_F32 } },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

const NAX_BF16_MATMUL_CORE_CONTRACT: c.NodeContract = .{
    .role = .core_matmul,
    .in_arity = 2,
    .out_arity = 1,
    .granularity = .tile_2d,
    .supported_tiles = &TILE_NAX_BF16,
    .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
    .width_ratio = RATIO_1_1,
    .output_transform = .none,
    .operands = &.{
        scalarU32("m_dim"),
        scalarU32("n_dim"),
        scalarU32("k_dim"),
    },
    .needs_context = c.ContextMask.empty,
    .load_schedule = .default,
    .block_m = 64,
    .block_k = 64,
    .cpp_symbol = "NaxBf16MatmulCore",
    .cpp_header = "nax_bf16/nax_bf16_matmul_core.qkh.hpp",
};

const MatmulVariant = enum {
    staged,
    splitk,
    tgp_bm64,
    tgp_bm32,
};

fn makeMatmulGraph(comptime bits: u32, comptime gs: u32, comptime variant: MatmulVariant) tree.Graph {
    const id = switch (variant) {
        .staged => std.fmt.comptimePrint("nax_bf16_qmm_q{d}_g{d}_staged_bf16", .{ bits, gs }),
        .splitk => std.fmt.comptimePrint("nax_bf16_qmm_q{d}_g{d}_splitk_f32", .{ bits, gs }),
        .tgp_bm64 => std.fmt.comptimePrint("nax_bf16_qmm_q{d}_g{d}_tgp_bm64_bf16", .{ bits, gs }),
        .tgp_bm32 => std.fmt.comptimePrint("nax_bf16_qmm_q{d}_g{d}_tgp_bm32_bf16", .{ bits, gs }),
    };
    const bm: u16 = if (variant == .tgp_bm32) 32 else 64;
    const wm: u8 = if (variant == .staged or variant == .splitk) 4 else 2;
    const wn: u8 = if (variant == .staged or variant == .splitk) 1 else 2;
    const align_n = (variant == .staged or variant == .splitk);
    const store_node: *const tree.KernelNode = if (variant == .splitk) &node_nax_bf16_store_splitk_f32 else &node_nax_bf16_store_bf16;

    return .{ .single = .{ .matmul = tree.MatmulCore.init(
        id,
        NAX_BF16_MATMUL_CORE_CONTRACT,
        ROOT_OPERAND_CONSTRAINTS,
        .{
            .bm = bm,
            .bn = 64,
            .fg = 64,
            .nsg = 4,
            .sg_b = 4,
            .mode2_pipe = false,
            .paired_n = false,
            .split_k = 1,
            .swz = 0,
            .comptime_n = 0,
            .comptime_k = 0,
            .bf16_layout = .{
                .transpose_b = true,
                .align_m = false,
                .align_n = align_n,
                .align_k = true,
                .wm = wm,
                .wn = wn,
            },
        },
        null,
        refStub(id),
        METAL_ONLY_BACKEND,
        .{
            .act_prepass = null,
            .act = &node_nax_bf16_act_loader,
            .weight = matmulWeightLoaderPtr(bits, gs),
            .k_fold = null,
            .store = store_node,
        },
        NAX_BF16_MATMUL_SLOTS,
    ) } };
}

// ── 3. Split-K Accumulator Graph (`NaxBf16SplitKAccumCore`) ──

const SPLITK_ACCUM_SLOTS: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILE_ROW,
        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILE_ROW,
        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

const node_splitk_accum_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_bf16_splitk_accum_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_ROW,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{roBuf("c_split", VT_F32, .row)},
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "NaxBf16SplitKAccumLoader",
        .cpp_header = "nax_bf16/nax_bf16_matmul_core.qkh.hpp",
    },
    refStub("nax_bf16_splitk_accum_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const node_splitk_accum_store: tree.KernelNode = tree.KernelNode.init(
    "nax_bf16_splitk_accum_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_ROW,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{woBuf("y_out", VT_BF16, .row)},
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "NaxBf16StoreBf16",
        .cpp_header = "nax_bf16/nax_bf16_matmul_core.qkh.hpp",
    },
    refStub("nax_bf16_splitk_accum_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_splitk_accum_bf16: tree.Graph = .{ .single = .{ .map = tree.MapCore.initMinimalMetal(
    "nax_bf16_qmm_splitk_accum_bf16",
    .{
        .role = .core_map,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_ROW,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            scalarU32("m_dim"),
            scalarU32("n_dim"),
            scalarU32("k_partitions"),
        },
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "NaxBf16SplitKAccumCore",
        .cpp_header = "nax_bf16/nax_bf16_matmul_core.qkh.hpp",
    },
    ROOT_OPERAND_CONSTRAINTS,
    0,
    refStub("nax_bf16_qmm_splitk_accum_bf16"),
    METAL_ONLY_BACKEND,
    .{
        .in = &node_splitk_accum_loader,
        .store = &node_splitk_accum_store,
    },
    SPLITK_ACCUM_SLOTS,
) } };

// ── 4. Small-M QMV Cores (`QmvFast`, `QmvGeneral`, `QmvWide`, `QmvNax`) ──

const QMV_MAP_SLOTS: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILE_ROW,
        .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILE_ROW,
        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

fn makeQmvInNode(comptime bits: u32, comptime gs: u32) tree.KernelNode {
    const HookHolder = struct {
        const hook = makeMapWeightHookNode("qmv", bits, gs, VT_BF16);
    };
    const id = std.fmt.comptimePrint("qmv_act_q{d}_g{d}_loader", .{ bits, gs });
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILE_ROW,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{roBuf("x_in", VT_BF16, .row)},
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = @intCast(gs),
            .cpp_symbol = "NaxBf16ActLoader",
            .cpp_header = "nax_bf16/nax_bf16_mlx_affine_loaders.qkh.hpp",
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        &HookHolder.hook,
    );
}

const node_qmv_store_bf16: tree.KernelNode = tree.KernelNode.init(
    "mlx_affine_qmv_store_bf16",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_ROW,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{woBuf("y_out", VT_BF16, .row)},
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "MlxAffineQmvStoreBf16",
        .cpp_header = "nax_bf16/nax_bf16_qmv_core.qkh.hpp",
    },
    refStub("mlx_affine_qmv_store_bf16"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

fn makeQmvWideStoreNode(comptime vecs: u32) tree.KernelNode {
    const id = std.fmt.comptimePrint("mlx_affine_qmv_wide_store_v{d}", .{vecs});
    const sym = std.fmt.comptimePrint("MlxAffineQmvWideStoreV{d}", .{vecs});
    return tree.KernelNode.init(
        id,
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILE_ROW,
            .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{woBuf("y_out", VT_BF16, .row)},
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 32,
            .cpp_symbol = sym,
            .cpp_header = "nax_bf16/nax_bf16_qmv_core.qkh.hpp",
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

const node_qmv_wide_store_v2 = makeQmvWideStoreNode(2);
const node_qmv_wide_store_v3 = makeQmvWideStoreNode(3);
const node_qmv_wide_store_v4 = makeQmvWideStoreNode(4);
const node_qmv_wide_store_v5 = makeQmvWideStoreNode(5);
const node_qmv_wide_store_v6 = makeQmvWideStoreNode(6);
const node_qmv_wide_store_v7 = makeQmvWideStoreNode(7);
const node_qmv_wide_store_v8 = makeQmvWideStoreNode(8);

fn qmvWideStorePtr(comptime vecs: u32) *const tree.KernelNode {
    return switch (vecs) {
        2 => &node_qmv_wide_store_v2,
        3 => &node_qmv_wide_store_v3,
        4 => &node_qmv_wide_store_v4,
        5 => &node_qmv_wide_store_v5,
        6 => &node_qmv_wide_store_v6,
        7 => &node_qmv_wide_store_v7,
        8 => &node_qmv_wide_store_v8,
        else => @compileError("vecs must be in 2..8"),
    };
}

fn makeQmvGraph(
    comptime id: []const u8,
    comptime core_sym: []const u8,
    comptime bits: u32,
    comptime gs: u32,
    comptime store_node: *const tree.KernelNode,
    comptime smem_bytes: u32,
) tree.Graph {
    const InHolder = struct {
        const node = makeQmvInNode(bits, gs);
    };
    return .{ .single = .{ .map = tree.MapCore.initMinimalMetal(
        id,
        .{
            .role = .core_map,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILE_ROW,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                scalarU32("m_dim"),
                scalarU32("n_dim"),
                scalarU32("k_dim"),
            },
            .needs_context = c.ContextMask.empty,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = @intCast(gs),
            .cpp_symbol = core_sym,
            .cpp_header = "nax_bf16/nax_bf16_qmv_core.qkh.hpp",
        },
        ROOT_OPERAND_CONSTRAINTS,
        smem_bytes,
        refStub(id),
        METAL_ONLY_BACKEND,
        .{
            .in = &InHolder.node,
            .store = store_node,
        },
        QMV_MAP_SLOTS,
    ) } };
}

// ── 5. Row-Selective Embedding Gather (`MlxAffineEmbedGatherCore`) ──

const EMBED_MAP_SLOTS: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILE_ROW,
        .accepted_type_pairs = &.{ .{ .in = VT_U32, .out = VT_BF16 }, .{ .in = VT_BF16, .out = VT_BF16 } },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILE_ROW,
        .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

const node_embed_store_bf16: tree.KernelNode = tree.KernelNode.init(
    "mlx_affine_embed_store_bf16",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_ROW,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{woBuf("out", VT_BF16, .row)},
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "MlxAffineEmbedStoreBf16",
        .cpp_header = "nax_bf16/nax_bf16_embed_gather_core.qkh.hpp",
    },
    refStub("mlx_affine_embed_store_bf16"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

fn makeEmbedGatherGraph(comptime bits: u32, comptime gs: u32) tree.Graph {
    const id = std.fmt.comptimePrint("nax_bf16_embed_gather_q{d}_g{d}_bf16", .{ bits, gs });
    const InHolder = struct {
        const hook = makeMapWeightHookNode("embed", bits, gs, VT_BF16);
        const tok_id = std.fmt.comptimePrint("embed_tok_q{d}_g{d}_loader", .{ bits, gs });
        const node = tree.KernelNode.init(
            tok_id,
            .{
                .role = .source_loader,
                .in_arity = 0,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_ROW,
                .type_pairs = &.{.{ .in = VT_U32, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{roBuf("tokens", VT_U32, .row)},
                .needs_context = ROW_COL_CONTEXT,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = @intCast(gs),
                .cpp_symbol = "MlxAffineEmbedTokLoader",
                .cpp_header = "nax_bf16/nax_bf16_embed_gather_core.qkh.hpp",
            },
            refStub(tok_id),
            METAL_ONLY_BACKEND,
            null,
            &hook,
        );
    };
    return .{ .single = .{ .map = tree.MapCore.initMinimalMetal(
        id,
        .{
            .role = .core_map,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILE_ROW,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                scalarU32("m_dim"),
                scalarU32("vocab_dim"),
                scalarU32("k_dim"),
            },
            .needs_context = c.ContextMask.empty,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = @intCast(gs),
            .cpp_symbol = "MlxAffineEmbedGatherCore",
            .cpp_header = "nax_bf16/nax_bf16_embed_gather_core.qkh.hpp",
        },
        ROOT_OPERAND_CONSTRAINTS,
        0,
        refStub(id),
        METAL_ONLY_BACKEND,
        .{
            .in = &InHolder.node,
            .store = &node_embed_store_bf16,
        },
        EMBED_MAP_SLOTS,
    ) } };
}

fn makeFullFormatSuite(comptime bits: u32, comptime gs: u32) [15]GraphEntry {
    return .{
        .{ .graph = makeMatmulGraph(bits, gs, .staged) },
        .{ .graph = makeMatmulGraph(bits, gs, .splitk) },
        .{ .graph = makeMatmulGraph(bits, gs, .tgp_bm64) },
        .{ .graph = makeMatmulGraph(bits, gs, .tgp_bm32) },
        .{ .graph = makeQmvGraph(std.fmt.comptimePrint("nax_bf16_qmv_fast_q{d}_g{d}_bf16", .{ bits, gs }), "MlxAffineQmvFastCore", bits, gs, &node_qmv_store_bf16, 0) },
        .{ .graph = makeQmvGraph(std.fmt.comptimePrint("nax_bf16_qmv_q{d}_g{d}_bf16", .{ bits, gs }), "MlxAffineQmvGeneralCore", bits, gs, &node_qmv_store_bf16, 0) },
        .{ .graph = makeQmvGraph(std.fmt.comptimePrint("nax_bf16_qmv_wide_q{d}_g{d}_v2_bf16", .{ bits, gs }), "MlxAffineQmvWideCore", bits, gs, qmvWideStorePtr(2), 0) },
        .{ .graph = makeQmvGraph(std.fmt.comptimePrint("nax_bf16_qmv_wide_q{d}_g{d}_v3_bf16", .{ bits, gs }), "MlxAffineQmvWideCore", bits, gs, qmvWideStorePtr(3), 0) },
        .{ .graph = makeQmvGraph(std.fmt.comptimePrint("nax_bf16_qmv_wide_q{d}_g{d}_v4_bf16", .{ bits, gs }), "MlxAffineQmvWideCore", bits, gs, qmvWideStorePtr(4), 0) },
        .{ .graph = makeQmvGraph(std.fmt.comptimePrint("nax_bf16_qmv_wide_q{d}_g{d}_v5_bf16", .{ bits, gs }), "MlxAffineQmvWideCore", bits, gs, qmvWideStorePtr(5), 0) },
        .{ .graph = makeQmvGraph(std.fmt.comptimePrint("nax_bf16_qmv_wide_q{d}_g{d}_v6_bf16", .{ bits, gs }), "MlxAffineQmvWideCore", bits, gs, qmvWideStorePtr(6), 0) },
        .{ .graph = makeQmvGraph(std.fmt.comptimePrint("nax_bf16_qmv_wide_q{d}_g{d}_v7_bf16", .{ bits, gs }), "MlxAffineQmvWideCore", bits, gs, qmvWideStorePtr(7), 0) },
        .{ .graph = makeQmvGraph(std.fmt.comptimePrint("nax_bf16_qmv_wide_q{d}_g{d}_v8_bf16", .{ bits, gs }), "MlxAffineQmvWideCore", bits, gs, qmvWideStorePtr(8), 0) },
        .{ .graph = makeQmvGraph(std.fmt.comptimePrint("nax_bf16_qmv_nax_q{d}_g{d}_bf16", .{ bits, gs }), "MlxAffineQmvNaxCore", bits, gs, &node_qmv_store_bf16, QMV_NAX_SMEM_BYTES) },
        .{ .graph = makeEmbedGatherGraph(bits, gs) },
    };
}

// Q4-G32 representative suite proving `bits=4, group_size=32` on every core.
const Q4_G32_SUITE = [_]GraphEntry{
    .{ .graph = makeMatmulGraph(4, 32, .staged) },
    .{ .graph = makeQmvGraph("nax_bf16_qmv_fast_q4_g32_bf16", "MlxAffineQmvFastCore", 4, 32, &node_qmv_store_bf16, 0) },
    .{ .graph = makeQmvGraph("nax_bf16_qmv_wide_q4_g32_v4_bf16", "MlxAffineQmvWideCore", 4, 32, qmvWideStorePtr(4), 0) },
    .{ .graph = makeQmvGraph("nax_bf16_qmv_nax_q4_g32_bf16", "MlxAffineQmvNaxCore", 4, 32, &node_qmv_store_bf16, QMV_NAX_SMEM_BYTES) },
    .{ .graph = makeEmbedGatherGraph(4, 32) },
};

// Full oQ4e suites (Q8-G64, Q8-G128, Q6-G64) + Q4-G32 proof suite + shared splitk_accum.
pub const Q8_G64_SUITE = makeFullFormatSuite(8, 64);
pub const Q8_G128_SUITE = makeFullFormatSuite(8, 128);
pub const Q6_G64_SUITE = makeFullFormatSuite(6, 64);

pub const GRAPHS = Q8_G64_SUITE ++ Q8_G128_SUITE ++ Q6_G64_SUITE ++ Q4_G32_SUITE ++ [_]GraphEntry{
    .{ .graph = graph_splitk_accum_bf16 },
};

// Comptime graph validation & ABI layout checks.
comptime {
    @setEvalBranchQuota(800_000);
    for (GRAPHS) |entry| {
        switch (tree.validateGraph(entry.graph, .fast_lossless, .metal)) {
            .ok => {},
            .err => |ve| @compileError("invalid nax_bf16 KGDAG graph: " ++ ve.parent ++ " -> " ++ ve.child),
        }
        _ = params.deriveRootAbiLayout(entry.graph.single, .metal);
    }
}
