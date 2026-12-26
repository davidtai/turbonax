// SPDX-License-Identifier: Apache-2.0
//! Composable Metal 4.0 KGDAG graphs for row-selective MLX affine quantized BF16 embedding
//! gather (`turbonax_nax_bf16`) and single-owner format geometry shared with `affine_matmul.zig`.
//!
//! Matmul schedules route directly to Apple MLX 0.33.0's own vendored Metal kernels
//! (`qs.metal_units`) through `affine_matmul.zig`'s fail-closed `op_contract` dispatcher.
//! `MlxAffineEmbedGatherCore` is kept as a Metal 4.0 KGDAG kernel because it fuses row gather
//! and `affine_dequantize` into one dispatch (reading only the `M` requested rows from `[V, K]`).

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

pub const QMV_WIDE_MIN_VECS: u32 = 2;
pub const QMV_WIDE_MAX_VECS: u32 = 8;
pub const QMV_NAX_MAX_M: u32 = 16;
pub const QMV_NAX_WK: u32 = 8;
pub const QMV_NAX_BN: u32 = 32;

pub const EMBED_TG_THREADS: u32 = 128;
pub const DEQUANT_TG_THREADS: u32 = 256;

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

const oq4e = @import("oq4e_graphs.zig");
pub const moe_decode = @import("moe_decode_graphs.zig");
const row_exact = @import("row_exact_qmv_graphs.zig");
const row_exact_bf16 = @import("row_exact_bf16_gemv_graphs.zig");
pub const moe_prefill = @import("moe_prefill_graphs.zig");

pub const Bf16TileLayout = oq4e.Bf16TileLayout;
pub const graph_nax_bf16_gemm_nt_bf16 = oq4e.graph_nax_bf16_gemm_nt_bf16;
pub const graph_nax_bf16_gemm_q4_g64_bf16 = oq4e.graph_nax_bf16_gemm_q4_g64_bf16;
pub const graph_nax_bf16_narrow_nt_bf16 = oq4e.graph_nax_bf16_narrow_nt_bf16;
pub const graph_nax_bf16_moe_nt_bf16 = oq4e.graph_nax_bf16_moe_nt_bf16;
pub const graph_nax_bf16_moe_nt_scatter_det_i32 = oq4e.graph_nax_bf16_moe_nt_scatter_det_i32;
pub const graph_nax_bf16_moe_q4_g64_bf16 = oq4e.graph_nax_bf16_moe_q4_g64_bf16;
pub const graph_nax_bf16_moe_q4_g64_scatter_det_i32 = oq4e.graph_nax_bf16_moe_q4_g64_scatter_det_i32;
pub const graph_nax_bf16_q4_g64_row_inv_bf16 = oq4e.graph_nax_bf16_q4_g64_row_inv_bf16;
pub const graph_nax_bf16_q4_g64_row_inv_f16 = oq4e.graph_nax_bf16_q4_g64_row_inv_f16;
pub const graph_nax_bf16_q4_g64_row_inv_f32 = oq4e.graph_nax_bf16_q4_g64_row_inv_f32;
pub const graph_nax_bf16_sigtab_sigmoid_gate_mul_bf16 = oq4e.graph_nax_bf16_sigtab_sigmoid_gate_mul_bf16;
pub const graph_nax_bf16_sigtab_strided_sigmoid_gate_mul_bf16 = oq4e.graph_nax_bf16_sigtab_strided_sigmoid_gate_mul_bf16;
pub const graph_nax_bf16_sigtab_swiglu_bf16 = oq4e.graph_nax_bf16_sigtab_swiglu_bf16;
pub const graph_nax_bf16_sigtab_swiglu_joined_bf16 = oq4e.graph_nax_bf16_sigtab_swiglu_joined_bf16;

pub const NaxBf16GemmParams = oq4e.NaxBf16GemmParams;
pub const NaxBf16MoeParams = oq4e.NaxBf16MoeParams;
pub const Q4RowInvParams = oq4e.Q4RowInvParams;
pub const SigtabGateMulParams = oq4e.SigtabGateMulParams;
pub const SigtabStridedGateMulParams = oq4e.SigtabStridedGateMulParams;
pub const SigtabSwigluParams = oq4e.SigtabSwigluParams;
pub const SigtabSwigluJoinedParams = oq4e.SigtabSwigluJoinedParams;

pub const GraphEntry = struct {
    graph: tree.Graph,
    layout: ?Bf16TileLayout = null,
    unserved_math_mode: ?[]const u8 = null,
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

// ── Host parameter structs (single-source ABI-derived from KGDAG graphs) ──
pub const EmbedGatherParams = params.HostParamsType(graph_embed_q8_g64_bf16.single);

pub const AffineDequantParams = params.HostParamsType(graph_dequant_q8_g64_bf16.single);

const TILE_ROW = [_]c.TileShape{
    .{ .m = 1, .n = 32, .k = 32 },
    .{ .m = 1, .n = 64, .k = 64 },
    .{ .m = 1, .n = 128, .k = 128 },
};

fn loaderCppSymbol(comptime bits: u32, comptime gs: u32) []const u8 {
    return std.fmt.comptimePrint("MlxAffineQ{d}G{d}WeightLoader", .{ bits, gs });
}

fn makeEmbedWeightHookNode(comptime bits: u32, comptime gs: u32) tree.KernelNode {
    const id = std.fmt.comptimePrint("mlx_affine_embed_q{d}_g{d}_weight_hook", .{ bits, gs });
    return tree.KernelNode.init(
        id,
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILE_ROW,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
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

// ── Row-Selective Embedding Gather (`MlxAffineEmbedGatherCore`) ──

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
        const hook = makeEmbedWeightHookNode(bits, gs);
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

pub const graph_embed_q8_g64_bf16 = makeEmbedGatherGraph(8, 64);
pub const graph_embed_q8_g128_bf16 = makeEmbedGatherGraph(8, 128);
pub const graph_embed_q6_g64_bf16 = makeEmbedGatherGraph(6, 64);
pub const graph_embed_q4_g32_bf16 = makeEmbedGatherGraph(4, 32);

// ── Vectorized Flat 1D Affine Dequantization (`MlxAffineDequantCore`) ──

const node_dequant_store_bf16: tree.KernelNode = tree.KernelNode.init(
    "mlx_affine_dequant_store_bf16",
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
        .block_k = 64,
        .cpp_symbol = "MlxAffineDequantStoreBf16",
        .cpp_header = "nax_bf16/nax_bf16_affine_dequant_core.qkh.hpp",
    },
    refStub("mlx_affine_dequant_store_bf16"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

fn makeAffineDequantGraph(comptime bits: u32, comptime gs: u32) tree.Graph {
    const id = std.fmt.comptimePrint("nax_bf16_affine_dequant_q{d}_g{d}_bf16", .{ bits, gs });
    const InHolder = struct {
        const loader_id = std.fmt.comptimePrint("dequant_w_q{d}_g{d}_loader", .{ bits, gs });
        const node = tree.KernelNode.init(
            loader_id,
            .{
                .role = .source_loader,
                .in_arity = 0,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_ROW,
                .type_pairs = &.{.{ .in = VT_U32, .out = VT_BF16 }},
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
            refStub(loader_id),
            METAL_ONLY_BACKEND,
            null,
            null,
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
                scalarU32("total_packs16"),
            },
            .needs_context = c.ContextMask.empty,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = @intCast(gs),
            .cpp_symbol = "MlxAffineDequantCore",
            .cpp_header = "nax_bf16/nax_bf16_affine_dequant_core.qkh.hpp",
        },
        ROOT_OPERAND_CONSTRAINTS,
        0,
        refStub(id),
        METAL_ONLY_BACKEND,
        .{
            .in = &InHolder.node,
            .store = &node_dequant_store_bf16,
        },
        EMBED_MAP_SLOTS,
    ) } };
}

pub const graph_dequant_q4_g32_bf16 = makeAffineDequantGraph(4, 32);
pub const graph_dequant_q4_g64_bf16 = makeAffineDequantGraph(4, 64);
pub const graph_dequant_q4_g128_bf16 = makeAffineDequantGraph(4, 128);
pub const graph_dequant_q6_g32_bf16 = makeAffineDequantGraph(6, 32);
pub const graph_dequant_q6_g64_bf16 = makeAffineDequantGraph(6, 64);
pub const graph_dequant_q6_g128_bf16 = makeAffineDequantGraph(6, 128);
pub const graph_dequant_q8_g32_bf16 = makeAffineDequantGraph(8, 32);
pub const graph_dequant_q8_g64_bf16 = makeAffineDequantGraph(8, 64);
pub const graph_dequant_q8_g128_bf16 = makeAffineDequantGraph(8, 128);

const EMBED_GRAPHS = [_]GraphEntry{
    .{ .graph = graph_embed_q8_g64_bf16 },
    .{ .graph = graph_embed_q8_g128_bf16 },
    .{ .graph = graph_embed_q6_g64_bf16 },
    .{ .graph = graph_embed_q4_g32_bf16 },
    .{ .graph = graph_dequant_q4_g32_bf16 },
    .{ .graph = graph_dequant_q4_g64_bf16 },
    .{ .graph = graph_dequant_q4_g128_bf16 },
    .{ .graph = graph_dequant_q6_g32_bf16 },
    .{ .graph = graph_dequant_q6_g64_bf16 },
    .{ .graph = graph_dequant_q6_g128_bf16 },
    .{ .graph = graph_dequant_q8_g32_bf16 },
    .{ .graph = graph_dequant_q8_g64_bf16 },
    .{ .graph = graph_dequant_q8_g128_bf16 },
};

pub const GRAPHS = EMBED_GRAPHS ++ blk: {
    var out: [oq4e.GRAPHS.len + moe_decode.GRAPHS.len + row_exact.ALL_GRAPHS.len + row_exact_bf16.ALL_GRAPHS.len + moe_prefill.GRAPHS.len]GraphEntry = undefined;
    for (oq4e.GRAPHS, 0..) |e, i| {
        out[i] = .{
            .graph = e.graph,
            .layout = e.layout,
            .unserved_math_mode = e.math_mode,
        };
    }
    for (moe_decode.GRAPHS, 0..) |e, i| {
        out[oq4e.GRAPHS.len + i] = .{
            .graph = e.graph,
            .layout = null,
            .unserved_math_mode = e.math_mode,
        };
    }
    for (row_exact.ALL_GRAPHS, 0..) |g, i| {
        out[oq4e.GRAPHS.len + moe_decode.GRAPHS.len + i] = .{
            .graph = g,
        };
    }
    for (row_exact_bf16.ALL_GRAPHS, 0..) |g, i| {
        out[oq4e.GRAPHS.len + moe_decode.GRAPHS.len + row_exact.ALL_GRAPHS.len + i] = .{
            .graph = g,
        };
    }
    for (moe_prefill.GRAPHS, 0..) |e, i| {
        out[oq4e.GRAPHS.len + moe_decode.GRAPHS.len + row_exact.ALL_GRAPHS.len + row_exact_bf16.ALL_GRAPHS.len + i] = .{
            .graph = e.graph,
            .layout = null,
            .unserved_math_mode = e.math_mode,
        };
    }
    break :blk out;
};

// Comptime graph validation & ABI layout checks.
comptime {
    @setEvalBranchQuota(200_000);
    for (GRAPHS) |entry| {
        switch (tree.validateGraph(entry.graph, .fast_lossless, .metal)) {
            .ok => {},
            .err => |ve| @compileError("invalid nax_bf16 KGDAG graph: " ++ ve.parent ++ " -> " ++ ve.child),
        }
        _ = params.deriveRootAbiLayout(entry.graph.single, .metal);
    }
}
