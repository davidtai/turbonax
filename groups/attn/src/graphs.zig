// SPDX-License-Identifier: Apache-2.0
//! Composable Metal 4.0 KGDAG graphs for TurboNAX Package A (`turbonax_attn`):
//!   - NAX Dense Prefill Attention (`dk128_dv128_wn{1,2}`, `dk192_dv128_wn{1,2}`, `bf16` & `f16`)
//!   - NAX 256-Q8 Prefill Attention (`wm4`, `bf16` & `f16`)
//!   - BF16 Split-KV Lane Decode/Verify Attention (`partial`, `tail`, `merge`, `D=256`, chain & tree)
//!   - Packed-KV Affine MPP Attention (`DK=256`, `N=32`, `BITS in {4, 8}`, `GS in {32, 64, 128, 256}`,
//!     `MPAD in {8, 16, 24, 32, 40, 48, 56}`, `bf16` & `f16`)
//!   - DiT / Shared Block-INT8 Quantizer (`D in {128, 256}`, `ROWS in {1, 16, 32, 64}`, `bf16` & `f16`)
//!   - DiT Per-Channel INT8 V-Prep (`D=128`, `bf16` & `f16`)
//!   - DiT General Flash-INT8 SDPA (`D=128`, `bf16` & `f16`)

const std = @import("std");
const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;

pub const GraphEntry = struct {
    graph: tree.Graph,
    metal_min_u16: bool = false,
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
    .indexed_list = true,
    .mask = true,
    .stencil_state = true,
};

const ROOT_OPERAND_CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = ALL_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS,
    .max_buffers = 16,
};

const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };
const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_F16: c.ValueType = .{ .dtype = .float16 };
const VT_I8: c.ValueType = .{ .dtype = .int8 };
const VT_I32: c.ValueType = .{ .dtype = .int32 };
const VT_U32: c.ValueType = .{ .dtype = .uint32 };

const TILE_ATTN = [_]c.TileShape{
    .{ .m = 16, .n = 32, .k = 128 },
    .{ .m = 16, .n = 64, .k = 256 },
    .{ .m = 1, .n = 128, .k = 128 },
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
    return .{ .name = name, .spec = .scalar_u32, .required = true };
}

fn scalarI32(comptime name: []const u8) c.OperandDecl {
    return .{ .name = name, .spec = .scalar_i32, .required = true };
}

fn scalarF32(comptime name: []const u8) c.OperandDecl {
    return .{ .name = name, .spec = .scalar_f32, .required = true };
}

fn refStub(comptime tag: []const u8) tree.CpuRefFn {
    return struct {
        fn run(ctx: *tree.CpuRefContext) anyerror!void {
            try ctx.record(tag);
        }
    }.run;
}

fn makeHookNode(
    comptime id: []const u8,
    comptime role: c.NodeRole,
    comptime in_arity: u8,
    comptime out_arity: u8,
    comptime in_vt: c.ValueType,
    comptime out_vt: c.ValueType,
    comptime operands: []const c.OperandDecl,
    comptime cpp_symbol: []const u8,
    comptime cpp_header: []const u8,
    comptime prologue: ?*const tree.KernelNode,
    comptime epilogue: ?*const tree.KernelNode,
) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = role,
            .in_arity = in_arity,
            .out_arity = out_arity,
            .granularity = .tile_2d,
            .supported_tiles = &TILE_ATTN,
            .type_pairs = &.{.{ .in = in_vt, .out = out_vt }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = operands,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 16,
            .block_k = 128,
            .cpp_symbol = cpp_symbol,
            .cpp_header = cpp_header,
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        prologue,
        epilogue,
    );
}

const ALL_TYPE_PAIRS = [_]c.TypePair{
    .{ .in = VT_BF16, .out = VT_BF16 },
    .{ .in = VT_F16, .out = VT_F16 },
    .{ .in = VT_F32, .out = VT_F32 },
    .{ .in = VT_I8, .out = VT_I8 },
    .{ .in = VT_BF16, .out = VT_F32 },
    .{ .in = VT_F16, .out = VT_F32 },
    .{ .in = VT_F32, .out = VT_BF16 },
    .{ .in = VT_F32, .out = VT_F16 },
    .{ .in = VT_F32, .out = VT_I8 },
    .{ .in = VT_I8, .out = VT_F32 },
};

const MAP_SLOTS_ATTN: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILE_ATTN,
        .accepted_type_pairs = &ALL_TYPE_PAIRS,
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILE_ATTN,
        .accepted_type_pairs = &ALL_TYPE_PAIRS,
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

fn makeMapGraph(
    comptime id: []const u8,
    comptime core_symbol: []const u8,
    comptime core_header: []const u8,
    comptime in_vt: c.ValueType,
    comptime out_vt: c.ValueType,
    comptime operands: []const c.OperandDecl,
    comptime smem_bytes: u32,
    comptime metal_attrs: c.MetalAttrProfile,
    comptime in_node: *const tree.KernelNode,
    comptime store_node: *const tree.KernelNode,
) tree.Graph {
    return .{
        .single = .{
            .map = .{
                .id = id,
                .contract = .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .tile_2d,
                    .supported_tiles = &TILE_ATTN,
                    .type_pairs = &.{.{ .in = in_vt, .out = out_vt }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = operands,
                    .needs_context = FULL_CONTEXT,
                    .load_schedule = .default,
                    .block_m = 16,
                    .block_k = 128,
                    .cpp_symbol = core_symbol,
                    .cpp_header = core_header,
                },
                .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
                .smem_bytes = smem_bytes,
                .smem_decls = &.{},
                .metal_attrs = metal_attrs,
                .metal_std = .metal4_0,
                .consumed_slots = tree.MapConsumedSlots.standard,
                .cpu_ref = refStub(id),
                .impls = METAL_ONLY_BACKEND,
                .index_slots = tree.MapIndexSlots.none,
                .index_slot_contracts = tree.MapIndexSlotContracts.default_contracts,
                .slots = .{ .in = in_node, .store = store_node },
                .slot_contracts = MAP_SLOTS_ATTN,
            },
        },
    };
}

// ── Shared prologue & epilogue hook nodes ──

const node_nax_tile_bf16_prologue = makeHookNode(
    "attn_nax_tile_bf16_prologue",
    .source_loader,
    0,
    1,
    VT_BF16,
    VT_BF16,
    &.{},
    "AttnNaxTilePrologue",
    "attn/attn_tiles.qkh.hpp",
    null,
    null,
);

const node_nax_tile_f16_prologue = makeHookNode(
    "attn_nax_tile_f16_prologue",
    .source_loader,
    0,
    1,
    VT_F16,
    VT_F16,
    &.{},
    "AttnNaxTileF16Prologue",
    "attn/attn_tiles.qkh.hpp",
    null,
    null,
);

const node_nax_tile_i8_prologue = makeHookNode(
    "attn_nax_tile_i8_prologue",
    .source_loader,
    0,
    1,
    VT_I8,
    VT_I8,
    &.{},
    "AttnNaxTileI8Prologue",
    "attn/attn_tiles.qkh.hpp",
    null,
    null,
);

const node_causal_window_bf16_hook = makeHookNode(
    "attn_causal_window_bf16_hook",
    .hook_epilogue,
    1,
    1,
    VT_BF16,
    VT_BF16,
    &.{},
    "AttnCausalWindowScoreBf16Hook",
    "attn/attn_score_hooks.qkh.hpp",
    null,
    null,
);

const node_causal_window_f16_hook = makeHookNode(
    "attn_causal_window_f16_hook",
    .hook_epilogue,
    1,
    1,
    VT_F16,
    VT_F16,
    &.{},
    "AttnCausalWindowScoreF16Hook",
    "attn/attn_score_hooks.qkh.hpp",
    null,
    null,
);

const node_causal_window_i8_hook = makeHookNode(
    "attn_causal_window_i8_hook",
    .hook_epilogue,
    1,
    1,
    VT_I8,
    VT_I8,
    &.{},
    "AttnCausalWindowScoreI8Hook",
    "attn/attn_score_hooks.qkh.hpp",
    null,
    null,
);

const node_tree_path_resolver_hook = makeHookNode(
    "attn_tree_path_resolver_hook",
    .hook_epilogue,
    1,
    1,
    VT_BF16,
    VT_BF16,
    &.{},
    "AttnTreePathResolverHook",
    "attn/attn_score_hooks.qkh.hpp",
    null,
    null,
);

// ══════════════════════════════════════════════════════════════════════════════
// 1. NAX Dense Prefill Attention (`dk128/192, dv128, wn1/2, bf16/f16`)
// ══════════════════════════════════════════════════════════════════════════════

const DENSE_NAX_SCALARS = [_]c.OperandDecl{
    scalarI32("H"),
    scalarI32("gqa_factor"),
    scalarF32("scale"),
    scalarI32("NQ"),
    scalarI32("NK"),
    scalarI32("NQ_aligned"),
    scalarI32("NK_aligned"),
    scalarI32("qL_rem"),
    scalarI32("kL_rem"),
    scalarI32("qL_off"),
    scalarI32("kb_begin"),
    scalarI32("kb_end"),
    scalarI32("window"),
    scalarU32("flags"),
    scalarU32("q_str0_lo"),
    scalarU32("q_str0_hi"),
    scalarU32("q_str1_lo"),
    scalarU32("q_str1_hi"),
    scalarU32("q_str2_lo"),
    scalarU32("q_str2_hi"),
    scalarU32("k_str0_lo"),
    scalarU32("k_str0_hi"),
    scalarU32("k_str1_lo"),
    scalarU32("k_str1_hi"),
    scalarU32("k_str2_lo"),
    scalarU32("k_str2_hi"),
    scalarU32("v_str0_lo"),
    scalarU32("v_str0_hi"),
    scalarU32("v_str1_lo"),
    scalarU32("v_str1_hi"),
    scalarU32("v_str2_lo"),
    scalarU32("v_str2_hi"),
    scalarU32("o_str0_lo"),
    scalarU32("o_str0_hi"),
    scalarU32("o_str1_lo"),
    scalarU32("o_str1_hi"),
    scalarU32("o_str2_lo"),
    scalarU32("o_str2_hi"),
};

fn makeDenseNaxLoader(comptime id: []const u8, comptime sym: []const u8, comptime vt: c.ValueType) tree.KernelNode {
    const pro = if (vt.dtype == .float16) &node_nax_tile_f16_prologue else &node_nax_tile_bf16_prologue;
    const epi = if (vt.dtype == .float16) &node_causal_window_f16_hook else &node_causal_window_bf16_hook;
    return makeHookNode(
        id,
        .hook_epilogue,
        1,
        1,
        vt,
        vt,
        &.{
            roBuf("q", vt, .tile),
            roBuf("k", vt, .tile),
            roBuf("v", vt, .tile),
            roBuf("sinks", vt, .row),
            roBuf("state_in", VT_F32, .row),
        },
        sym,
        "attn/attn_dense_nax_core.qkh.hpp",
        pro,
        epi,
    );
}

const node_dense_nax_bf16_store = makeHookNode(
    "attn_dense_nax_bf16_store",
    .hook_epilogue,
    1,
    1,
    VT_F32,
    VT_BF16,
    &.{
        woBuf("out", VT_BF16, .tile),
        woBuf("state_out", VT_F32, .stencil_state),
    },
    "AttnDenseNaxBf16Store",
    "attn/attn_dense_nax_core.qkh.hpp",
    null,
    null,
);

const node_dense_nax_f16_store = makeHookNode(
    "attn_dense_nax_f16_store",
    .hook_epilogue,
    1,
    1,
    VT_F32,
    VT_F16,
    &.{
        woBuf("out", VT_F16, .tile),
        woBuf("state_out", VT_F32, .stencil_state),
    },
    "AttnDenseNaxF16Store",
    "attn/attn_dense_nax_core.qkh.hpp",
    null,
    null,
);

const node_dense_dk128_dv128_wn1_bf16_loader = makeDenseNaxLoader("attn_dense_dk128_dv128_wn1_bf16_loader", "AttnDenseNaxDk128Dv128Wn1Bf16Loader", VT_BF16);
const node_dense_dk128_dv128_wn2_bf16_loader = makeDenseNaxLoader("attn_dense_dk128_dv128_wn2_bf16_loader", "AttnDenseNaxDk128Dv128Wn2Bf16Loader", VT_BF16);
const node_dense_dk192_dv128_wn1_bf16_loader = makeDenseNaxLoader("attn_dense_dk192_dv128_wn1_bf16_loader", "AttnDenseNaxDk192Dv128Wn1Bf16Loader", VT_BF16);
const node_dense_dk192_dv128_wn2_bf16_loader = makeDenseNaxLoader("attn_dense_dk192_dv128_wn2_bf16_loader", "AttnDenseNaxDk192Dv128Wn2Bf16Loader", VT_BF16);

const node_dense_dk128_dv128_wn1_f16_loader = makeDenseNaxLoader("attn_dense_dk128_dv128_wn1_f16_loader", "AttnDenseNaxDk128Dv128Wn1F16Loader", VT_F16);
const node_dense_dk128_dv128_wn2_f16_loader = makeDenseNaxLoader("attn_dense_dk128_dv128_wn2_f16_loader", "AttnDenseNaxDk128Dv128Wn2F16Loader", VT_F16);
const node_dense_dk192_dv128_wn1_f16_loader = makeDenseNaxLoader("attn_dense_dk192_dv128_wn1_f16_loader", "AttnDenseNaxDk192Dv128Wn1F16Loader", VT_F16);
const node_dense_dk192_dv128_wn2_f16_loader = makeDenseNaxLoader("attn_dense_dk192_dv128_wn2_f16_loader", "AttnDenseNaxDk192Dv128Wn2F16Loader", VT_F16);

fn makeDenseNaxGraph(comptime id: []const u8, comptime loader: *const tree.KernelNode, comptime vt: c.ValueType, comptime smem_bytes: u32) tree.Graph {
    const store = if (vt.dtype == .float16) &node_dense_nax_f16_store else &node_dense_nax_bf16_store;
    return makeMapGraph(
        id,
        "AttnDenseNaxCore",
        "attn/attn_dense_nax_core.qkh.hpp",
        vt,
        VT_F32,
        &DENSE_NAX_SCALARS,
        smem_bytes,
        .minimal,
        loader,
        store,
    );
}

pub const graph_attn_dense_nax_dk128_dv128_wn1_bf16 = makeDenseNaxGraph("attn_dense_nax_dk128_dv128_wn1_bf16", &node_dense_dk128_dv128_wn1_bf16_loader, VT_BF16, 0);
pub const graph_attn_dense_nax_dk128_dv128_wn2_bf16 = makeDenseNaxGraph("attn_dense_nax_dk128_dv128_wn2_bf16", &node_dense_dk128_dv128_wn2_bf16_loader, VT_BF16, 8192);
pub const graph_attn_dense_nax_dk192_dv128_wn1_bf16 = makeDenseNaxGraph("attn_dense_nax_dk192_dv128_wn1_bf16", &node_dense_dk192_dv128_wn1_bf16_loader, VT_BF16, 0);
pub const graph_attn_dense_nax_dk192_dv128_wn2_bf16 = makeDenseNaxGraph("attn_dense_nax_dk192_dv128_wn2_bf16", &node_dense_dk192_dv128_wn2_bf16_loader, VT_BF16, 8192);

pub const graph_attn_dense_nax_dk128_dv128_wn1_f16 = makeDenseNaxGraph("attn_dense_nax_dk128_dv128_wn1_f16", &node_dense_dk128_dv128_wn1_f16_loader, VT_F16, 0);
pub const graph_attn_dense_nax_dk128_dv128_wn2_f16 = makeDenseNaxGraph("attn_dense_nax_dk128_dv128_wn2_f16", &node_dense_dk128_dv128_wn2_f16_loader, VT_F16, 8192);
pub const graph_attn_dense_nax_dk192_dv128_wn1_f16 = makeDenseNaxGraph("attn_dense_nax_dk192_dv128_wn1_f16", &node_dense_dk192_dv128_wn1_f16_loader, VT_F16, 0);
pub const graph_attn_dense_nax_dk192_dv128_wn2_f16 = makeDenseNaxGraph("attn_dense_nax_dk192_dv128_wn2_f16", &node_dense_dk192_dv128_wn2_f16_loader, VT_F16, 8192);

pub const AttnDenseNaxParams = params.HostParamsType(graph_attn_dense_nax_dk128_dv128_wn1_bf16.single);

// ══════════════════════════════════════════════════════════════════════════════
// 2. NAX 256-Q8 Prefill Attention (`wm4, bf16/f16`)
// ══════════════════════════════════════════════════════════════════════════════

const DENSE_256Q8_SCALARS = [_]c.OperandDecl{
    scalarI32("H"),
    scalarI32("qL"),
    scalarI32("kL"),
    scalarI32("gqa_factor"),
    scalarF32("scale"),
    scalarI32("NQ"),
    scalarI32("NK"),
    scalarI32("NQ_aligned"),
    scalarI32("NK_aligned"),
    scalarI32("qL_rem"),
    scalarI32("kL_rem"),
    scalarI32("qL_off"),
    scalarI32("kb_begin"),
    scalarI32("kb_end"),
    scalarI32("window"),
    scalarU32("flags"),
    scalarU32("v_str0_lo"),
    scalarU32("v_str0_hi"),
    scalarU32("v_str1_lo"),
    scalarU32("v_str1_hi"),
    scalarU32("v_str2_lo"),
    scalarU32("v_str2_hi"),
    scalarU32("o_str0_lo"),
    scalarU32("o_str0_hi"),
    scalarU32("o_str1_lo"),
    scalarU32("o_str1_hi"),
    scalarU32("o_str2_lo"),
    scalarU32("o_str2_hi"),
};

fn make256Q8Loader(comptime id: []const u8, comptime sym: []const u8, comptime vt: c.ValueType) tree.KernelNode {
    return makeHookNode(
        id,
        .hook_epilogue,
        1,
        1,
        VT_I8,
        VT_I8,
        &.{
            roBuf("qi", VT_I8, .tile),
            roBuf("ki", VT_I8, .tile),
            roBuf("qs", VT_F32, .row),
            roBuf("ks", VT_F32, .row),
            roBuf("v", vt, .tile),
            roBuf("sinks", vt, .row),
            roBuf("state_in", VT_F32, .row),
        },
        sym,
        "attn/attn_dense_nax_256q8_core.qkh.hpp",
        &node_nax_tile_i8_prologue,
        &node_causal_window_i8_hook,
    );
}

const node_256q8_wm4_bf16_loader = make256Q8Loader("attn_256q8_wm4_bf16_loader", "AttnDenseNax256Q8Wm4Bf16Loader", VT_BF16);
const node_256q8_wm4_f16_loader = make256Q8Loader("attn_256q8_wm4_f16_loader", "AttnDenseNax256Q8Wm4F16Loader", VT_F16);

const node_256q8_bf16_store = makeHookNode(
    "attn_256q8_bf16_store",
    .hook_epilogue,
    1,
    1,
    VT_F32,
    VT_BF16,
    &.{
        woBuf("out", VT_BF16, .tile),
        woBuf("state_out", VT_F32, .stencil_state),
    },
    "AttnDenseNax256Q8Bf16Store",
    "attn/attn_dense_nax_256q8_core.qkh.hpp",
    null,
    null,
);

const node_256q8_f16_store = makeHookNode(
    "attn_256q8_f16_store",
    .hook_epilogue,
    1,
    1,
    VT_F32,
    VT_F16,
    &.{
        woBuf("out", VT_F16, .tile),
        woBuf("state_out", VT_F32, .stencil_state),
    },
    "AttnDenseNax256Q8F16Store",
    "attn/attn_dense_nax_256q8_core.qkh.hpp",
    null,
    null,
);

pub const graph_attn_dense_nax_256q8_wm4_bf16 = makeMapGraph(
    "attn_dense_nax_256q8_wm4_bf16",
    "AttnDenseNax256Q8Core",
    "attn/attn_dense_nax_256q8_core.qkh.hpp",
    VT_I8,
    VT_F32,
    &DENSE_256Q8_SCALARS,
    16384,
    .minimal,
    &node_256q8_wm4_bf16_loader,
    &node_256q8_bf16_store,
);

pub const graph_attn_dense_nax_256q8_wm4_f16 = makeMapGraph(
    "attn_dense_nax_256q8_wm4_f16",
    "AttnDenseNax256Q8Core",
    "attn/attn_dense_nax_256q8_core.qkh.hpp",
    VT_I8,
    VT_F32,
    &DENSE_256Q8_SCALARS,
    16384,
    .minimal,
    &node_256q8_wm4_f16_loader,
    &node_256q8_f16_store,
);

pub const AttnDenseNax256Q8Params = params.HostParamsType(graph_attn_dense_nax_256q8_wm4_bf16.single);

// ══════════════════════════════════════════════════════════════════════════════
// 3. BF16 Split-KV Lane Attention (`partial`, `tail`, `merge`, `D=256`)
// ══════════════════════════════════════════════════════════════════════════════

const node_lane_partial_loader = makeHookNode(
    "attn_lane_partial_loader_d256",
    .hook_epilogue,
    1,
    1,
    VT_BF16,
    VT_BF16,
    &.{
        roBuf("q", VT_BF16, .tile),
        roBuf("k", VT_BF16, .tile),
        roBuf("v", VT_BF16, .tile),
    },
    "AttnLanePartialLoaderD256",
    "attn/attn_lane_bf16_core.qkh.hpp",
    &node_nax_tile_bf16_prologue,
    null,
);

const node_lane_tail_loader = makeHookNode(
    "attn_lane_tail_loader_d256",
    .hook_epilogue,
    1,
    1,
    VT_BF16,
    VT_BF16,
    &.{
        roBuf("q", VT_BF16, .tile),
        roBuf("k", VT_BF16, .tile),
        roBuf("v", VT_BF16, .tile),
        roBuf("paths", VT_I32, .indexed_list),
        roBuf("depths", VT_I32, .indexed_list),
        roBuf("poa", VT_F32, .row),
        roBuf("pma", VT_F32, .row),
        roBuf("pla", VT_F32, .row),
    },
    "AttnLaneTailLoaderD256",
    "attn/attn_lane_bf16_core.qkh.hpp",
    &node_nax_tile_bf16_prologue,
    &node_tree_path_resolver_hook,
);

const node_lane_partial_store = makeHookNode(
    "attn_lane_partial_store",
    .hook_epilogue,
    1,
    1,
    VT_F32,
    VT_F32,
    &.{
        woBuf("po", VT_F32, .row),
        woBuf("pm", VT_F32, .row),
        woBuf("pl", VT_F32, .row),
    },
    "AttnLanePartialStore",
    "attn/attn_lane_bf16_core.qkh.hpp",
    null,
    null,
);

const node_lane_merge_loader = makeHookNode(
    "attn_lane_merge_loader_d256",
    .source_loader,
    0,
    1,
    VT_F32,
    VT_F32,
    &.{
        roBuf("poa", VT_F32, .row),
        roBuf("pma", VT_F32, .row),
        roBuf("pla", VT_F32, .row),
        roBuf("pob", VT_F32, .row),
        roBuf("pmb", VT_F32, .row),
        roBuf("plb", VT_F32, .row),
    },
    "AttnLaneMergeD256Loader",
    "attn/attn_lane_bf16_core.qkh.hpp",
    null,
    null,
);

const node_lane_merge_store = makeHookNode(
    "attn_lane_merge_bf16_store",
    .hook_epilogue,
    1,
    1,
    VT_F32,
    VT_BF16,
    &.{woBuf("out", VT_BF16, .row)},
    "AttnLaneMergeBf16Store",
    "attn/attn_lane_bf16_core.qkh.hpp",
    null,
    null,
);

pub const graph_attn_lane_partial_d256_bf16 = makeMapGraph(
    "attn_lane_partial_d256_bf16",
    "AttnLanePartialBf16Core",
    "attn/attn_lane_bf16_core.qkh.hpp",
    VT_BF16,
    VT_F32,
    &.{
        scalarF32("scale"),
        scalarI32("L"),
        scalarI32("nch"),
        scalarI32("nq"),
        scalarI32("sga"),
        scalarI32("gqa"),
        scalarI32("sg"),
        scalarU32("k_sh_lo"),
        scalarU32("k_sh_hi"),
        scalarU32("k_ss_lo"),
        scalarU32("k_ss_hi"),
        scalarU32("v_sh_lo"),
        scalarU32("v_sh_hi"),
        scalarU32("v_ss_lo"),
        scalarU32("v_ss_hi"),
    },
    0,
    .minimal,
    &node_lane_partial_loader,
    &node_lane_partial_store,
);

pub const graph_attn_lane_tail_d256_bf16 = makeMapGraph(
    "attn_lane_tail_d256_bf16",
    "AttnLaneTailBf16Core",
    "attn/attn_lane_bf16_core.qkh.hpp",
    VT_BF16,
    VT_F32,
    &.{
        scalarF32("scale"),
        scalarI32("P"),
        scalarI32("PT"),
        scalarI32("W"),
        scalarI32("ncb"),
        scalarI32("ca"),
        scalarI32("rpa"),
        scalarI32("gqa"),
        scalarI32("maxd"),
        scalarI32("tsg"),
        scalarU32("k_sh_lo"),
        scalarU32("k_sh_hi"),
        scalarU32("k_ss_lo"),
        scalarU32("k_ss_hi"),
        scalarU32("v_sh_lo"),
        scalarU32("v_sh_hi"),
        scalarU32("v_ss_lo"),
        scalarU32("v_ss_hi"),
    },
    18432,
    .minimal_tidx,
    &node_lane_tail_loader,
    &node_lane_partial_store,
);

pub const graph_attn_lane_merge_d256_bf16 = makeMapGraph(
    "attn_lane_merge_d256_bf16",
    "AttnLaneMergeBf16Core",
    "attn/attn_lane_bf16_core.qkh.hpp",
    VT_F32,
    VT_F32,
    &.{
        scalarI32("hkv"),
        scalarI32("gqa"),
        scalarI32("w"),
        scalarI32("pt"),
        scalarI32("ck"),
        scalarI32("ncb"),
        scalarI32("ca"),
        scalarI32("rpa"),
    },
    0,
    .minimal,
    &node_lane_merge_loader,
    &node_lane_merge_store,
);

pub const AttnLanePartialParams = params.HostParamsType(graph_attn_lane_partial_d256_bf16.single);
pub const AttnLaneTailParams = params.HostParamsType(graph_attn_lane_tail_d256_bf16.single);
pub const AttnLaneMergeParams = params.HostParamsType(graph_attn_lane_merge_d256_bf16.single);

// ══════════════════════════════════════════════════════════════════════════════
// 4. Packed-KV Affine MPP Attention (`DK=256, N=32, BITS={4,8}, MPAD={8..56}, bf16/f16`)
// ══════════════════════════════════════════════════════════════════════════════

const QKV_MPP_SCALARS = [_]c.OperandDecl{
    scalarU32("nsplit"),
    scalarI32("tk"),
    scalarI32("gqa"),
    scalarI32("tq"),
    scalarI32("gs"),
    scalarF32("scale"),
    scalarU32("kq_sh_lo"),
    scalarU32("kq_sh_hi"),
    scalarU32("kq_ss_lo"),
    scalarU32("kq_ss_hi"),
    scalarU32("ks_sh_lo"),
    scalarU32("ks_sh_hi"),
    scalarU32("ks_ss_lo"),
    scalarU32("ks_ss_hi"),
    scalarU32("vq_sh_lo"),
    scalarU32("vq_sh_hi"),
    scalarU32("vq_ss_lo"),
    scalarU32("vq_ss_hi"),
    scalarU32("vs_sh_lo"),
    scalarU32("vs_sh_hi"),
    scalarU32("vs_ss_lo"),
    scalarU32("vs_ss_hi"),
};

const node_qkv_mpp_store = makeHookNode(
    "attn_qkv_mpp_partial_store",
    .hook_epilogue,
    1,
    1,
    VT_F32,
    VT_F32,
    &.{
        woBuf("m_out", VT_F32, .row),
        woBuf("l_out", VT_F32, .row),
        woBuf("o_out", VT_F32, .row),
    },
    "AttnQkvMppPartialStore",
    "attn/attn_qkv_mpp_core.qkh.hpp",
    null,
    null,
);

fn qkvMppSmemBytes(comptime mpad: u32) u32 {
    // tile[32*256]*2 (16384) + scores[mpad*32]*4 + probs[mpad*32]*4 + (rmax+rsum+pscale)[mpad]*4
    const raw: u32 = 16384 + 2 * (mpad * 32 * 4) + 3 * (mpad * 4);
    return (raw + 15) & ~@as(u32, 15);
}

fn makeQkvMppGraph(comptime bits: u32, comptime mpad: u32, comptime is_f16: bool) tree.Graph {
    const vt = if (is_f16) VT_F16 else VT_BF16;
    const dtype_tag = if (is_f16) "f16" else "bf16";
    const dtype_sym = if (is_f16) "F16" else "Bf16";
    const pro = if (is_f16) &node_nax_tile_f16_prologue else &node_nax_tile_bf16_prologue;
    const loader_id = std.fmt.comptimePrint("attn_qkv_mpp_b{d}_m{d}_{s}_loader", .{ bits, mpad, dtype_tag });
    const loader_sym = std.fmt.comptimePrint("AttnQkvMppB{d}M{d}{s}Loader", .{ bits, mpad, dtype_sym });
    const graph_id = std.fmt.comptimePrint("attn_qkv_mpp_b{d}_m{d}_{s}", .{ bits, mpad, dtype_tag });
    const Holder = struct {
        const loader = makeHookNode(
            loader_id,
            .hook_epilogue,
            1,
            1,
            vt,
            vt,
            &.{
                roBuf("q", vt, .tile),
                roBuf("kq", VT_U32, .tile),
                roBuf("ksc", vt, .group),
                roBuf("kbi", vt, .group),
                roBuf("vq", VT_U32, .tile),
                roBuf("vsc", vt, .group),
                roBuf("vbi", vt, .group),
            },
            loader_sym,
            "attn/attn_qkv_mpp_core.qkh.hpp",
            pro,
            null,
        );
    };
    return makeMapGraph(
        graph_id,
        "AttnQkvMppCore",
        "attn/attn_qkv_mpp_core.qkh.hpp",
        vt,
        VT_F32,
        &QKV_MPP_SCALARS,
        qkvMppSmemBytes(mpad),
        .minimal_tidx,
        &Holder.loader,
        &node_qkv_mpp_store,
    );
}

pub const graph_attn_qkv_mpp_b4_m8_bf16 = makeQkvMppGraph(4, 8, false);
pub const graph_attn_qkv_mpp_b4_m16_bf16 = makeQkvMppGraph(4, 16, false);
pub const graph_attn_qkv_mpp_b4_m24_bf16 = makeQkvMppGraph(4, 24, false);
pub const graph_attn_qkv_mpp_b4_m32_bf16 = makeQkvMppGraph(4, 32, false);
pub const graph_attn_qkv_mpp_b4_m40_bf16 = makeQkvMppGraph(4, 40, false);
pub const graph_attn_qkv_mpp_b4_m48_bf16 = makeQkvMppGraph(4, 48, false);
pub const graph_attn_qkv_mpp_b4_m56_bf16 = makeQkvMppGraph(4, 56, false);

pub const graph_attn_qkv_mpp_b8_m8_bf16 = makeQkvMppGraph(8, 8, false);
pub const graph_attn_qkv_mpp_b8_m16_bf16 = makeQkvMppGraph(8, 16, false);
pub const graph_attn_qkv_mpp_b8_m24_bf16 = makeQkvMppGraph(8, 24, false);
pub const graph_attn_qkv_mpp_b8_m32_bf16 = makeQkvMppGraph(8, 32, false);
pub const graph_attn_qkv_mpp_b8_m40_bf16 = makeQkvMppGraph(8, 40, false);
pub const graph_attn_qkv_mpp_b8_m48_bf16 = makeQkvMppGraph(8, 48, false);
pub const graph_attn_qkv_mpp_b8_m56_bf16 = makeQkvMppGraph(8, 56, false);

pub const graph_attn_qkv_mpp_b4_m8_f16 = makeQkvMppGraph(4, 8, true);
pub const graph_attn_qkv_mpp_b4_m16_f16 = makeQkvMppGraph(4, 16, true);
pub const graph_attn_qkv_mpp_b4_m24_f16 = makeQkvMppGraph(4, 24, true);
pub const graph_attn_qkv_mpp_b4_m32_f16 = makeQkvMppGraph(4, 32, true);
pub const graph_attn_qkv_mpp_b4_m40_f16 = makeQkvMppGraph(4, 40, true);
pub const graph_attn_qkv_mpp_b4_m48_f16 = makeQkvMppGraph(4, 48, true);
pub const graph_attn_qkv_mpp_b4_m56_f16 = makeQkvMppGraph(4, 56, true);

pub const graph_attn_qkv_mpp_b8_m8_f16 = makeQkvMppGraph(8, 8, true);
pub const graph_attn_qkv_mpp_b8_m16_f16 = makeQkvMppGraph(8, 16, true);
pub const graph_attn_qkv_mpp_b8_m24_f16 = makeQkvMppGraph(8, 24, true);
pub const graph_attn_qkv_mpp_b8_m32_f16 = makeQkvMppGraph(8, 32, true);
pub const graph_attn_qkv_mpp_b8_m40_f16 = makeQkvMppGraph(8, 40, true);
pub const graph_attn_qkv_mpp_b8_m48_f16 = makeQkvMppGraph(8, 48, true);
pub const graph_attn_qkv_mpp_b8_m56_f16 = makeQkvMppGraph(8, 56, true);

pub const AttnQkvMppParams = params.HostParamsType(graph_attn_qkv_mpp_b4_m8_bf16.single);

// ══════════════════════════════════════════════════════════════════════════════
// 5. DiT / Shared Block-INT8 Quantizer (`int8_attn_quant.metal`, 12 graphs)
// ══════════════════════════════════════════════════════════════════════════════

const INT8_QUANT_SCALARS = [_]c.OperandDecl{
    scalarU32("B"),
    scalarU32("H"),
    scalarU32("L"),
    scalarU32("sg_per_tg"),
    scalarU32("contig"),
    scalarF32("eps"),
    scalarU32("s0_lo"),
    scalarU32("s0_hi"),
    scalarU32("s1_lo"),
    scalarU32("s1_hi"),
    scalarU32("s2_lo"),
    scalarU32("s2_hi"),
    scalarU32("s3_lo"),
    scalarU32("s3_hi"),
};

const node_i8_quant_store = makeHookNode(
    "attn_int8_quant_store",
    .hook_epilogue,
    1,
    1,
    VT_F32,
    VT_I8,
    &.{
        woBuf("q", VT_I8, .row),
        woBuf("scales", VT_F32, .stencil_state),
    },
    "AttnInt8QuantStore",
    "attn/attn_int8_quant_core.qkh.hpp",
    null,
    null,
);

fn makeI8QuantGraph(comptime id: []const u8, comptime loader_sym: []const u8, comptime vt: c.ValueType) tree.Graph {
    const loader_id = std.fmt.comptimePrint("{s}_loader", .{id});
    const Holder = struct {
        const loader = makeHookNode(
            loader_id,
            .source_loader,
            0,
            1,
            vt,
            VT_F32,
            &.{
                roBuf("x", vt, .row),
                roBuf("mean", vt, .row),
            },
            loader_sym,
            "attn/attn_int8_quant_core.qkh.hpp",
            null,
            null,
        );
    };
    return makeMapGraph(
        id,
        "AttnInt8QuantCore",
        "attn/attn_int8_quant_core.qkh.hpp",
        VT_F32,
        VT_F32,
        &INT8_QUANT_SCALARS,
        0,
        .minimal,
        &Holder.loader,
        &node_i8_quant_store,
    );
}

pub const graph_attn_int8_quant_q1_d128_bf16 = makeI8QuantGraph("attn_int8_quant_q1_d128_bf16", "AttnInt8QuantQ1D128Bf16Loader", VT_BF16);
pub const graph_attn_int8_quant_k32_d128_mean_bf16 = makeI8QuantGraph("attn_int8_quant_k32_d128_mean_bf16", "AttnInt8QuantK32D128MeanBf16Loader", VT_BF16);
pub const graph_attn_int8_quant_q16_d128_mul_bf16 = makeI8QuantGraph("attn_int8_quant_q16_d128_mul_bf16", "AttnInt8QuantQ16D128MulBf16Loader", VT_BF16);
pub const graph_attn_int8_quant_k32_d128_mul_bf16 = makeI8QuantGraph("attn_int8_quant_k32_d128_mul_bf16", "AttnInt8QuantK32D128MulBf16Loader", VT_BF16);
pub const graph_attn_int8_quant_q64_d256_bf16 = makeI8QuantGraph("attn_int8_quant_q64_d256_bf16", "AttnInt8QuantQ64D256Bf16Loader", VT_BF16);
pub const graph_attn_int8_quant_k32_d256_mean_bf16 = makeI8QuantGraph("attn_int8_quant_k32_d256_mean_bf16", "AttnInt8QuantK32D256MeanBf16Loader", VT_BF16);

pub const graph_attn_int8_quant_q1_d128_f16 = makeI8QuantGraph("attn_int8_quant_q1_d128_f16", "AttnInt8QuantQ1D128F16Loader", VT_F16);
pub const graph_attn_int8_quant_k32_d128_mean_f16 = makeI8QuantGraph("attn_int8_quant_k32_d128_mean_f16", "AttnInt8QuantK32D128MeanF16Loader", VT_F16);
pub const graph_attn_int8_quant_q16_d128_mul_f16 = makeI8QuantGraph("attn_int8_quant_q16_d128_mul_f16", "AttnInt8QuantQ16D128MulF16Loader", VT_F16);
pub const graph_attn_int8_quant_k32_d128_mul_f16 = makeI8QuantGraph("attn_int8_quant_k32_d128_mul_f16", "AttnInt8QuantK32D128MulF16Loader", VT_F16);
pub const graph_attn_int8_quant_q64_d256_f16 = makeI8QuantGraph("attn_int8_quant_q64_d256_f16", "AttnInt8QuantQ64D256F16Loader", VT_F16);
pub const graph_attn_int8_quant_k32_d256_mean_f16 = makeI8QuantGraph("attn_int8_quant_k32_d256_mean_f16", "AttnInt8QuantK32D256MeanF16Loader", VT_F16);

pub const AttnInt8QuantParams = params.HostParamsType(graph_attn_int8_quant_q1_d128_bf16.single);

// ══════════════════════════════════════════════════════════════════════════════
// 6. DiT Per-Channel INT8 V-Prep (`int8_attn_vprep.metal`, 2 graphs)
// ══════════════════════════════════════════════════════════════════════════════

const node_i8_vprep_bf16_loader = makeHookNode(
    "attn_int8_vprep_d128_bf16_loader",
    .source_loader,
    0,
    1,
    VT_BF16,
    VT_F32,
    &.{
        roBuf("v", VT_BF16, .row),
        roBuf("vm", VT_F32, .row),
    },
    "AttnInt8VprepD128Bf16Loader",
    "attn/attn_int8_vprep_core.qkh.hpp",
    null,
    null,
);

const node_i8_vprep_f16_loader = makeHookNode(
    "attn_int8_vprep_d128_f16_loader",
    .source_loader,
    0,
    1,
    VT_F16,
    VT_F32,
    &.{
        roBuf("v", VT_F16, .row),
        roBuf("vm", VT_F32, .row),
    },
    "AttnInt8VprepD128F16Loader",
    "attn/attn_int8_vprep_core.qkh.hpp",
    null,
    null,
);

const node_i8_vprep_store = makeHookNode(
    "attn_int8_vprep_store",
    .hook_epilogue,
    1,
    1,
    VT_F32,
    VT_I8,
    &.{woBuf("vi", VT_I8, .row)},
    "AttnInt8VprepStore",
    "attn/attn_int8_vprep_core.qkh.hpp",
    null,
    null,
);

pub const graph_attn_int8_vprep_d128_bf16 = makeMapGraph(
    "attn_int8_vprep_d128_bf16",
    "AttnInt8VprepCore",
    "attn/attn_int8_vprep_core.qkh.hpp",
    VT_F32,
    VT_F32,
    &.{ scalarU32("kvh"), scalarU32("L") },
    0,
    .minimal,
    &node_i8_vprep_bf16_loader,
    &node_i8_vprep_store,
);

pub const graph_attn_int8_vprep_d128_f16 = makeMapGraph(
    "attn_int8_vprep_d128_f16",
    "AttnInt8VprepCore",
    "attn/attn_int8_vprep_core.qkh.hpp",
    VT_F32,
    VT_F32,
    &.{ scalarU32("kvh"), scalarU32("L") },
    0,
    .minimal,
    &node_i8_vprep_f16_loader,
    &node_i8_vprep_store,
);

pub const AttnInt8VprepParams = params.HostParamsType(graph_attn_int8_vprep_d128_bf16.single);

// ══════════════════════════════════════════════════════════════════════════════
// 7. DiT General Flash-INT8 SDPA (`int8_attn.metal`, 2 graphs)
// ══════════════════════════════════════════════════════════════════════════════

const node_flash_i8_loader = makeHookNode(
    "attn_flash_int8_d128_qkv_loader",
    .hook_epilogue,
    1,
    1,
    VT_I8,
    VT_I8,
    &.{
        roBuf("qi", VT_I8, .tile),
        roBuf("ki", VT_I8, .tile),
        roBuf("vi", VT_I8, .tile),
        roBuf("qs", VT_F32, .row),
        roBuf("ks", VT_F32, .row),
        roBuf("vm", VT_F32, .row),
    },
    "AttnFlashInt8D128QkvLoader",
    "attn/attn_flash_int8_d128_core.qkh.hpp",
    &node_nax_tile_i8_prologue,
    null,
);

const node_flash_i8_bf16_store = makeHookNode(
    "attn_flash_int8_bf16_store",
    .hook_epilogue,
    1,
    1,
    VT_F32,
    VT_BF16,
    &.{woBuf("out", VT_BF16, .tile)},
    "AttnFlashInt8Bf16Store",
    "attn/attn_flash_int8_d128_core.qkh.hpp",
    null,
    null,
);

const node_flash_i8_f16_store = makeHookNode(
    "attn_flash_int8_f16_store",
    .hook_epilogue,
    1,
    1,
    VT_F32,
    VT_F16,
    &.{woBuf("out", VT_F16, .tile)},
    "AttnFlashInt8F16Store",
    "attn/attn_flash_int8_d128_core.qkh.hpp",
    null,
    null,
);

const FLASH_I8_SCALARS = [_]c.OperandDecl{
    scalarI32("H"),
    scalarI32("LQ"),
    scalarI32("L"),
    scalarI32("KVH"),
    scalarF32("scale_log2e"),
};

pub const graph_attn_flash_int8_d128_bf16 = makeMapGraph(
    "attn_flash_int8_d128_bf16",
    "AttnFlashInt8D128Core",
    "attn/attn_flash_int8_d128_core.qkh.hpp",
    VT_I8,
    VT_F32,
    &FLASH_I8_SCALARS,
    0,
    .minimal,
    &node_flash_i8_loader,
    &node_flash_i8_bf16_store,
);

pub const graph_attn_flash_int8_d128_f16 = makeMapGraph(
    "attn_flash_int8_d128_f16",
    "AttnFlashInt8D128Core",
    "attn/attn_flash_int8_d128_core.qkh.hpp",
    VT_I8,
    VT_F32,
    &FLASH_I8_SCALARS,
    0,
    .minimal,
    &node_flash_i8_loader,
    &node_flash_i8_f16_store,
);

pub const AttnFlashInt8D128Params = params.HostParamsType(graph_attn_flash_int8_d128_bf16.single);

// ══════════════════════════════════════════════════════════════════════════════
// Complete Package A Graph Registry (57 graphs)
// ══════════════════════════════════════════════════════════════════════════════

pub const GRAPHS = [_]GraphEntry{
    // 1. NAX Dense Prefill Attention (8 graphs)
    .{ .graph = graph_attn_dense_nax_dk128_dv128_wn1_bf16 },
    .{ .graph = graph_attn_dense_nax_dk128_dv128_wn2_bf16 },
    .{ .graph = graph_attn_dense_nax_dk192_dv128_wn1_bf16 },
    .{ .graph = graph_attn_dense_nax_dk192_dv128_wn2_bf16, .metal_min_u16 = true },
    .{ .graph = graph_attn_dense_nax_dk128_dv128_wn1_f16 },
    .{ .graph = graph_attn_dense_nax_dk128_dv128_wn2_f16 },
    .{ .graph = graph_attn_dense_nax_dk192_dv128_wn1_f16 },
    .{ .graph = graph_attn_dense_nax_dk192_dv128_wn2_f16, .metal_min_u16 = true },
    // 2. NAX 256-Q8 Prefill Attention (2 graphs)
    .{ .graph = graph_attn_dense_nax_256q8_wm4_bf16 },
    .{ .graph = graph_attn_dense_nax_256q8_wm4_f16 },
    // 3. BF16 Split-KV Lane Attention (3 graphs)
    .{ .graph = graph_attn_lane_partial_d256_bf16, .metal_min_u16 = true },
    .{ .graph = graph_attn_lane_tail_d256_bf16 },
    .{ .graph = graph_attn_lane_merge_d256_bf16 },
    // 4. Packed-KV Affine MPP Attention (28 graphs)
    .{ .graph = graph_attn_qkv_mpp_b4_m8_bf16 },
    .{ .graph = graph_attn_qkv_mpp_b4_m16_bf16 },
    .{ .graph = graph_attn_qkv_mpp_b4_m24_bf16 },
    .{ .graph = graph_attn_qkv_mpp_b4_m32_bf16 },
    .{ .graph = graph_attn_qkv_mpp_b4_m40_bf16 },
    .{ .graph = graph_attn_qkv_mpp_b4_m48_bf16 },
    .{ .graph = graph_attn_qkv_mpp_b4_m56_bf16 },
    .{ .graph = graph_attn_qkv_mpp_b8_m8_bf16 },
    .{ .graph = graph_attn_qkv_mpp_b8_m16_bf16 },
    .{ .graph = graph_attn_qkv_mpp_b8_m24_bf16 },
    .{ .graph = graph_attn_qkv_mpp_b8_m32_bf16 },
    .{ .graph = graph_attn_qkv_mpp_b8_m40_bf16 },
    .{ .graph = graph_attn_qkv_mpp_b8_m48_bf16 },
    .{ .graph = graph_attn_qkv_mpp_b8_m56_bf16 },
    .{ .graph = graph_attn_qkv_mpp_b4_m8_f16 },
    .{ .graph = graph_attn_qkv_mpp_b4_m16_f16 },
    .{ .graph = graph_attn_qkv_mpp_b4_m24_f16 },
    .{ .graph = graph_attn_qkv_mpp_b4_m32_f16 },
    .{ .graph = graph_attn_qkv_mpp_b4_m40_f16 },
    .{ .graph = graph_attn_qkv_mpp_b4_m48_f16 },
    .{ .graph = graph_attn_qkv_mpp_b4_m56_f16 },
    .{ .graph = graph_attn_qkv_mpp_b8_m8_f16 },
    .{ .graph = graph_attn_qkv_mpp_b8_m16_f16 },
    .{ .graph = graph_attn_qkv_mpp_b8_m24_f16 },
    .{ .graph = graph_attn_qkv_mpp_b8_m32_f16 },
    .{ .graph = graph_attn_qkv_mpp_b8_m40_f16 },
    .{ .graph = graph_attn_qkv_mpp_b8_m48_f16 },
    .{ .graph = graph_attn_qkv_mpp_b8_m56_f16 },
    // 5. DiT / Shared Block-INT8 Quantizer (12 graphs)
    .{ .graph = graph_attn_int8_quant_q1_d128_bf16 },
    .{ .graph = graph_attn_int8_quant_k32_d128_mean_bf16 },
    .{ .graph = graph_attn_int8_quant_q16_d128_mul_bf16 },
    .{ .graph = graph_attn_int8_quant_k32_d128_mul_bf16 },
    .{ .graph = graph_attn_int8_quant_q64_d256_bf16 },
    .{ .graph = graph_attn_int8_quant_k32_d256_mean_bf16 },
    .{ .graph = graph_attn_int8_quant_q1_d128_f16 },
    .{ .graph = graph_attn_int8_quant_k32_d128_mean_f16 },
    .{ .graph = graph_attn_int8_quant_q16_d128_mul_f16 },
    .{ .graph = graph_attn_int8_quant_k32_d128_mul_f16 },
    .{ .graph = graph_attn_int8_quant_q64_d256_f16 },
    .{ .graph = graph_attn_int8_quant_k32_d256_mean_f16 },
    // 6. DiT Per-Channel INT8 V-Prep (2 graphs)
    .{ .graph = graph_attn_int8_vprep_d128_bf16 },
    .{ .graph = graph_attn_int8_vprep_d128_f16 },
    // 7. DiT General Flash-INT8 SDPA (2 graphs)
    .{ .graph = graph_attn_flash_int8_d128_bf16 },
    .{ .graph = graph_attn_flash_int8_d128_f16 },
};
