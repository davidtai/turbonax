// SPDX-License-Identifier: Apache-2.0
//! Package E KGDAG graphs for BF16 MoE Decode GEMV (`src/w8a8/bf16_moe.metal`, modes 1 & 2).
//!
//! Covers all 26 v1 dtype combinations:
//!   - 2x `Bf16MoeDecodeS1SwigluCore` (`BF16_MOE_MODE == 1`, `inds` uint32/int32)
//!   - 6x `Bf16MoeDecodeS2WsumCore` plain (`BF16_MOE_MODE == 2`, `WITH_SHARED == 0`,
//!     `inds` uint32/int32 x `scores` f32/bf16/f16)
//!   - 18x `Bf16MoeDecodeS2WsumCore` shared (`BF16_MOE_MODE == 2`, `WITH_SHARED == 1`,
//!     `inds` uint32/int32 x `scores` f32/bf16/f16 x independent `gate` f32/bf16/f16)
//!
//! All model-fixed shapes (`K`, `INTER`, `K_OUT`, `TOPK`, `K_TOP`) are bound via fail-closed Metal
//! function constants (`tnx_fc_bf16_moe_*`, indices `0..5`). Zero runtime `Params` struct.

const std = @import("std");
const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;

pub const S1_NSG: u32 = 8;
pub const S1_TG_THREADS: u32 = S1_NSG * 32; // 256
pub const S1_BN: u32 = 8; // 1 col/SG * 8 SGs (v1 src/w8a8/bf16_moe.zig:88)
pub const S2_NSG: u32 = 8;
pub const S2_TG_THREADS: u32 = S2_NSG * 32; // 256
pub const S2_BN: u32 = 8; // 1 col/SG * 8 SGs (v1 src/w8a8/bf16_moe.zig:163)
pub const MAX_GRID_Y: u32 = 65535;

pub const GraphEntry = struct {
    graph: tree.Graph,
    math_mode: ?[]const u8 = null,
};

const ALL_DTYPES = [_]c.DType{ .float32, .bfloat16, .float16, .int32, .uint32 };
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

const ROOT_CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = ALL_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS,
    .max_buffers = 8,
};

const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };
const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_F16: c.ValueType = .{ .dtype = .float16 };
const VT_U32: c.ValueType = .{ .dtype = .uint32 };
const VT_I32: c.ValueType = .{ .dtype = .int32 };

const METAL_ONLY: c.BackendImpls = .{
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

const TILES = [_]c.TileShape{.{ .m = 1, .n = 8, .k = 256 }};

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

fn refStub(comptime tag: []const u8) tree.CpuRefFn {
    return struct {
        fn run(ctx: *tree.CpuRefContext) anyerror!void {
            try ctx.record(tag);
        }
    }.run;
}

const SLOTS: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES,
        .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES,
        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

const HDR = "nax_bf16/bf16_moe_decode_gemv_core.qkh.hpp";

fn makeS1Graph(comptime id: []const u8, comptime loader_sym: []const u8, comptime ind_vt: c.ValueType) tree.Graph {
    const H = struct {
        const loader = tree.KernelNode.init(
            id ++ "_loader",
            .{
                .role = .source_loader,
                .in_arity = 0,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    roBuf("x", VT_BF16),
                    roBuf("w", VT_BF16),
                    roBuf("inds", ind_vt),
                },
                .needs_context = ROW_COL_CONTEXT,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 256,
                .cpp_symbol = loader_sym,
                .cpp_header = HDR,
            },
            refStub(id ++ "_loader"),
            METAL_ONLY,
            null,
            null,
        );
        const store = tree.KernelNode.init(
            id ++ "_store",
            .{
                .role = .hook_epilogue,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{woBuf("act", VT_BF16)},
                .needs_context = ROW_COL_CONTEXT,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 256,
                .cpp_symbol = "Bf16MoeS1SwigluStore",
                .cpp_header = HDR,
            },
            refStub(id ++ "_store"),
            METAL_ONLY,
            null,
            null,
        );
    };
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILES,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{},
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 256,
                    .cpp_symbol = "Bf16MoeDecodeS1SwigluCore",
                    .cpp_header = HDR,
                },
                ROOT_CONSTRAINTS,
                0,
                refStub(id),
                METAL_ONLY,
                .{ .in = &H.loader, .store = &H.store },
                SLOTS,
            ),
        },
    };
}

fn makeS2Graph(
    comptime id: []const u8,
    comptime loader_sym: []const u8,
    comptime store_sym: []const u8,
    comptime ind_vt: c.ValueType,
    comptime score_vt: c.ValueType,
    comptime gate_vt_opt: ?c.ValueType,
) tree.Graph {
    const H = struct {
        const loader = tree.KernelNode.init(
            id ++ "_loader",
            .{
                .role = .source_loader,
                .in_arity = 0,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    roBuf("act", VT_BF16),
                    roBuf("w_dn", VT_BF16),
                    roBuf("inds", ind_vt),
                    roBuf("scores", score_vt),
                },
                .needs_context = ROW_COL_CONTEXT,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 256,
                .cpp_symbol = loader_sym,
                .cpp_header = HDR,
            },
            refStub(id ++ "_loader"),
            METAL_ONLY,
            null,
            null,
        );
        const store_ops: []const c.OperandDecl = if (gate_vt_opt) |gvt|
            &.{ roBuf("shared", VT_BF16), roBuf("gate", gvt), woBuf("out", VT_BF16) }
        else
            &.{woBuf("out", VT_BF16)};
        const store = tree.KernelNode.init(
            id ++ "_store",
            .{
                .role = .hook_epilogue,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = store_ops,
                .needs_context = ROW_COL_CONTEXT,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 256,
                .cpp_symbol = store_sym,
                .cpp_header = HDR,
            },
            refStub(id ++ "_store"),
            METAL_ONLY,
            null,
            null,
        );
    };
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILES,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{},
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 256,
                    .cpp_symbol = "Bf16MoeDecodeS2WsumCore",
                    .cpp_header = HDR,
                },
                ROOT_CONSTRAINTS,
                128,
                refStub(id),
                METAL_ONLY,
                .{ .in = &H.loader, .store = &H.store },
                SLOTS,
            ),
        },
    };
}

// ── Registered Package E BF16 MoE Decode Graphs (26 graphs) ──
pub const graph_bf16_moe_dec_s1_u32 = makeS1Graph("nax_bf16_moe_dec_s1_u32", "Bf16MoeS1IndU32Loader", VT_U32);
pub const graph_bf16_moe_dec_s1_i32 = makeS1Graph("nax_bf16_moe_dec_s1_i32", "Bf16MoeS1IndI32Loader", VT_I32);

pub const graph_bf16_moe_dec_s2_plain_u32_f32 = makeS2Graph("nax_bf16_moe_dec_s2_plain_u32_f32", "Bf16MoeS2U32F32Loader", "Bf16MoeS2PlainStore", VT_U32, VT_F32, null);
pub const graph_bf16_moe_dec_s2_plain_u32_bf16 = makeS2Graph("nax_bf16_moe_dec_s2_plain_u32_bf16", "Bf16MoeS2U32Bf16Loader", "Bf16MoeS2PlainStore", VT_U32, VT_BF16, null);
pub const graph_bf16_moe_dec_s2_plain_u32_f16 = makeS2Graph("nax_bf16_moe_dec_s2_plain_u32_f16", "Bf16MoeS2U32F16Loader", "Bf16MoeS2PlainStore", VT_U32, VT_F16, null);
pub const graph_bf16_moe_dec_s2_plain_i32_f32 = makeS2Graph("nax_bf16_moe_dec_s2_plain_i32_f32", "Bf16MoeS2I32F32Loader", "Bf16MoeS2PlainStore", VT_I32, VT_F32, null);
pub const graph_bf16_moe_dec_s2_plain_i32_bf16 = makeS2Graph("nax_bf16_moe_dec_s2_plain_i32_bf16", "Bf16MoeS2I32Bf16Loader", "Bf16MoeS2PlainStore", VT_I32, VT_BF16, null);
pub const graph_bf16_moe_dec_s2_plain_i32_f16 = makeS2Graph("nax_bf16_moe_dec_s2_plain_i32_f16", "Bf16MoeS2I32F16Loader", "Bf16MoeS2PlainStore", VT_I32, VT_F16, null);

// Shared S2: {u32, i32} inds x {f32, bf16, f16} scores x independent {f32, bf16, f16} gate
pub const graph_bf16_moe_dec_s2_shared_u32_f32_gf32 = makeS2Graph("nax_bf16_moe_dec_s2_shared_u32_f32_gf32", "Bf16MoeS2U32F32Loader", "Bf16MoeS2SharedF32Store", VT_U32, VT_F32, VT_F32);
pub const graph_bf16_moe_dec_s2_shared_u32_f32_gbf16 = makeS2Graph("nax_bf16_moe_dec_s2_shared_u32_f32_gbf16", "Bf16MoeS2U32F32Loader", "Bf16MoeS2SharedBf16Store", VT_U32, VT_F32, VT_BF16);
pub const graph_bf16_moe_dec_s2_shared_u32_f32_gf16 = makeS2Graph("nax_bf16_moe_dec_s2_shared_u32_f32_gf16", "Bf16MoeS2U32F32Loader", "Bf16MoeS2SharedF16Store", VT_U32, VT_F32, VT_F16);
pub const graph_bf16_moe_dec_s2_shared_u32_bf16_gf32 = makeS2Graph("nax_bf16_moe_dec_s2_shared_u32_bf16_gf32", "Bf16MoeS2U32Bf16Loader", "Bf16MoeS2SharedF32Store", VT_U32, VT_BF16, VT_F32);
pub const graph_bf16_moe_dec_s2_shared_u32_bf16_gbf16 = makeS2Graph("nax_bf16_moe_dec_s2_shared_u32_bf16_gbf16", "Bf16MoeS2U32Bf16Loader", "Bf16MoeS2SharedBf16Store", VT_U32, VT_BF16, VT_BF16);
pub const graph_bf16_moe_dec_s2_shared_u32_bf16_gf16 = makeS2Graph("nax_bf16_moe_dec_s2_shared_u32_bf16_gf16", "Bf16MoeS2U32Bf16Loader", "Bf16MoeS2SharedF16Store", VT_U32, VT_BF16, VT_F16);
pub const graph_bf16_moe_dec_s2_shared_u32_f16_gf32 = makeS2Graph("nax_bf16_moe_dec_s2_shared_u32_f16_gf32", "Bf16MoeS2U32F16Loader", "Bf16MoeS2SharedF32Store", VT_U32, VT_F16, VT_F32);
pub const graph_bf16_moe_dec_s2_shared_u32_f16_gbf16 = makeS2Graph("nax_bf16_moe_dec_s2_shared_u32_f16_gbf16", "Bf16MoeS2U32F16Loader", "Bf16MoeS2SharedBf16Store", VT_U32, VT_F16, VT_BF16);
pub const graph_bf16_moe_dec_s2_shared_u32_f16_gf16 = makeS2Graph("nax_bf16_moe_dec_s2_shared_u32_f16_gf16", "Bf16MoeS2U32F16Loader", "Bf16MoeS2SharedF16Store", VT_U32, VT_F16, VT_F16);

pub const graph_bf16_moe_dec_s2_shared_i32_f32_gf32 = makeS2Graph("nax_bf16_moe_dec_s2_shared_i32_f32_gf32", "Bf16MoeS2I32F32Loader", "Bf16MoeS2SharedF32Store", VT_I32, VT_F32, VT_F32);
pub const graph_bf16_moe_dec_s2_shared_i32_f32_gbf16 = makeS2Graph("nax_bf16_moe_dec_s2_shared_i32_f32_gbf16", "Bf16MoeS2I32F32Loader", "Bf16MoeS2SharedBf16Store", VT_I32, VT_F32, VT_BF16);
pub const graph_bf16_moe_dec_s2_shared_i32_f32_gf16 = makeS2Graph("nax_bf16_moe_dec_s2_shared_i32_f32_gf16", "Bf16MoeS2I32F32Loader", "Bf16MoeS2SharedF16Store", VT_I32, VT_F32, VT_F16);
pub const graph_bf16_moe_dec_s2_shared_i32_bf16_gf32 = makeS2Graph("nax_bf16_moe_dec_s2_shared_i32_bf16_gf32", "Bf16MoeS2I32Bf16Loader", "Bf16MoeS2SharedF32Store", VT_I32, VT_BF16, VT_F32);
pub const graph_bf16_moe_dec_s2_shared_i32_bf16_gbf16 = makeS2Graph("nax_bf16_moe_dec_s2_shared_i32_bf16_gbf16", "Bf16MoeS2I32Bf16Loader", "Bf16MoeS2SharedBf16Store", VT_I32, VT_BF16, VT_BF16);
pub const graph_bf16_moe_dec_s2_shared_i32_bf16_gf16 = makeS2Graph("nax_bf16_moe_dec_s2_shared_i32_bf16_gf16", "Bf16MoeS2I32Bf16Loader", "Bf16MoeS2SharedF16Store", VT_I32, VT_BF16, VT_F16);
pub const graph_bf16_moe_dec_s2_shared_i32_f16_gf32 = makeS2Graph("nax_bf16_moe_dec_s2_shared_i32_f16_gf32", "Bf16MoeS2I32F16Loader", "Bf16MoeS2SharedF32Store", VT_I32, VT_F16, VT_F32);
pub const graph_bf16_moe_dec_s2_shared_i32_f16_gbf16 = makeS2Graph("nax_bf16_moe_dec_s2_shared_i32_f16_gbf16", "Bf16MoeS2I32F16Loader", "Bf16MoeS2SharedBf16Store", VT_I32, VT_F16, VT_BF16);
pub const graph_bf16_moe_dec_s2_shared_i32_f16_gf16 = makeS2Graph("nax_bf16_moe_dec_s2_shared_i32_f16_gf16", "Bf16MoeS2I32F16Loader", "Bf16MoeS2SharedF16Store", VT_I32, VT_F16, VT_F16);

pub const GRAPHS = [_]GraphEntry{
    .{ .graph = graph_bf16_moe_dec_s1_u32 },
    .{ .graph = graph_bf16_moe_dec_s1_i32 },
    .{ .graph = graph_bf16_moe_dec_s2_plain_u32_f32 },
    .{ .graph = graph_bf16_moe_dec_s2_plain_u32_bf16 },
    .{ .graph = graph_bf16_moe_dec_s2_plain_u32_f16 },
    .{ .graph = graph_bf16_moe_dec_s2_plain_i32_f32 },
    .{ .graph = graph_bf16_moe_dec_s2_plain_i32_bf16 },
    .{ .graph = graph_bf16_moe_dec_s2_plain_i32_f16 },
    .{ .graph = graph_bf16_moe_dec_s2_shared_u32_f32_gf32 },
    .{ .graph = graph_bf16_moe_dec_s2_shared_u32_f32_gbf16 },
    .{ .graph = graph_bf16_moe_dec_s2_shared_u32_f32_gf16 },
    .{ .graph = graph_bf16_moe_dec_s2_shared_u32_bf16_gf32 },
    .{ .graph = graph_bf16_moe_dec_s2_shared_u32_bf16_gbf16 },
    .{ .graph = graph_bf16_moe_dec_s2_shared_u32_bf16_gf16 },
    .{ .graph = graph_bf16_moe_dec_s2_shared_u32_f16_gf32 },
    .{ .graph = graph_bf16_moe_dec_s2_shared_u32_f16_gbf16 },
    .{ .graph = graph_bf16_moe_dec_s2_shared_u32_f16_gf16 },
    .{ .graph = graph_bf16_moe_dec_s2_shared_i32_f32_gf32 },
    .{ .graph = graph_bf16_moe_dec_s2_shared_i32_f32_gbf16 },
    .{ .graph = graph_bf16_moe_dec_s2_shared_i32_f32_gf16 },
    .{ .graph = graph_bf16_moe_dec_s2_shared_i32_bf16_gf32 },
    .{ .graph = graph_bf16_moe_dec_s2_shared_i32_bf16_gbf16 },
    .{ .graph = graph_bf16_moe_dec_s2_shared_i32_bf16_gf16 },
    .{ .graph = graph_bf16_moe_dec_s2_shared_i32_f16_gf32 },
    .{ .graph = graph_bf16_moe_dec_s2_shared_i32_f16_gbf16 },
    .{ .graph = graph_bf16_moe_dec_s2_shared_i32_f16_gf16 },
};

comptime {
    @setEvalBranchQuota(200_000);
    for (GRAPHS) |entry| {
        const abi = params.deriveRootAbiLayout(entry.graph.single, .metal);
        if (abi.hasParamsBinding()) @compileError("bf16_moe_decode graphs must elide Params binding");
    }
}
