// SPDX-License-Identifier: Apache-2.0
//! Composable Metal 4.0 KGDAG registrations for DFlash2 drafter & selector kernels (`groups/dflash2/`).
//!
//! Covers all 9 served DFlash2 dispatches from the Qwen4-35B-A3B DFlash2 recording:
//!   - `L38`/`L39`: `dflash2_dyn_conv_v2_s{0,1}_bf16`
//!   - `L24`:       `dflash2_kv_norm_rope_bf16`
//!   - `L65`:       `dflash2_qkv_norm_rope_bf16`
//!   - `L66`:       `dflash2_swiglu_bf16`
//!   - `L64`:       `dflash2_attn_part_bf16`
//!   - `L63`:       `dflash2_attn_merge_bf16`
//!   - `L117`:      `dflash2_edges_probs_bf16`
//!   - `L172`:      `dflash2_scatter_probs_f32`
//!   - `L174`:      `dflash2_sampled_select_bf16`

const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;

// ── Single-owner DFlash2 served geometry constants ──
pub const SUPPORTED_HIDDEN: u32 = 2048;
pub const SUPPORTED_CONV_KS: u32 = 2;
pub const SUPPORTED_CONV_GS: u32 = 16;
pub const SUPPORTED_CONV_GROUPS: u32 = SUPPORTED_HIDDEN / SUPPORTED_CONV_GS; // 128
pub const SUPPORTED_DYN_CONV_FIXED_LBS = [_]u32{ 2, 3, 4, 8 };
pub const SUPPORTED_HQ: u32 = 16;
pub const SUPPORTED_HKV: u32 = 2;
pub const SUPPORTED_HEAD_DIM: u32 = 128;
pub const SUPPORTED_INTER: u32 = 6144;
pub const SUPPORTED_SELECTOR_RANK: u32 = 256;
pub const SUPPORTED_SELECTOR_MAX_K: u32 = 64;
pub const SUPPORTED_ATTN_MAX_Q_LEN: u32 = 8;
pub const SUPPORTED_SAMPLED_MAX_BATCH: u32 = 16;
pub const SUPPORTED_OVERLAP_MAX_ROWS: u32 = 32;
pub const SUPPORTED_WINDOW: u32 = 2048;

pub const ATTN_PART_SMEM_BYTES: u32 = 10496;
pub const EDGES_PROBS_SMEM_BYTES: u32 = 256;
pub const SCATTER_PROBS_SMEM_BYTES: u32 = 528;
pub const SAMPLED_SELECT_SMEM_BYTES: u32 = 1040;

pub const GraphEntry = struct {
    graph: tree.Graph,
    served_base_name: ?[]const u8 = null,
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
    .max_buffers = 20,
};

const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };
const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_I32: c.ValueType = .{ .dtype = .int32 };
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

fn scalarI32(comptime name: []const u8) c.OperandDecl {
    return .{ .name = name, .spec = .scalar_i32, .required = true };
}

fn refStub(comptime tag: []const u8) tree.CpuRefFn {
    return struct {
        fn run(ctx: *tree.CpuRefContext) anyerror!void {
            try ctx.record(tag);
        }
    }.run;
}

fn makeSimpleMapGraph(
    comptime id: []const u8,
    comptime header: []const u8,
    comptime loader_sym: []const u8,
    comptime store_sym: []const u8,
    comptime core_sym: []const u8,
    comptime in_ops: []const c.OperandDecl,
    comptime out_ops: []const c.OperandDecl,
    comptime core_ops: []const c.OperandDecl,
    comptime smem_bytes: u32,
    comptime tile_n: u32,
    comptime tile_k: u32,
    comptime in_vt: c.ValueType,
    comptime out_vt: c.ValueType,
) tree.Graph {
    const tiles = [_]c.TileShape{.{ .m = 1, .n = tile_n, .k = tile_k }};
    const slots: tree.MapSlotContracts = .{
        .in = .{
            .accepted_granularity = .row_segment,
            .accepted_tiles = &tiles,
            .accepted_type_pairs = &.{.{ .in = in_vt, .out = in_vt }},
            .accepted_width_ratio = RATIO_1_1,
            .accepted_transforms = c.TransformSet.only_none,
            .available_context = FULL_CONTEXT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .supports_load_before_prologue = false,
        },
        .store = .{
            .accepted_granularity = .row_segment,
            .accepted_tiles = &tiles,
            .accepted_type_pairs = &.{.{ .in = out_vt, .out = out_vt }},
            .accepted_width_ratio = RATIO_1_1,
            .accepted_transforms = c.TransformSet.only_none,
            .available_context = FULL_CONTEXT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .supports_load_before_prologue = false,
        },
    };
    const loader_node = comptime tree.KernelNode.init(
        id ++ "_loader",
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &tiles,
            .type_pairs = &.{.{ .in = in_vt, .out = in_vt }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = in_ops,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = tile_k,
            .cpp_symbol = loader_sym,
            .cpp_header = header,
        },
        refStub(id ++ "_loader"),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
    const store_node = comptime tree.KernelNode.init(
        id ++ "_store",
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &tiles,
            .type_pairs = &.{.{ .in = out_vt, .out = out_vt }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = out_ops,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = tile_k,
            .cpp_symbol = store_sym,
            .cpp_header = header,
        },
        refStub(id ++ "_store"),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &tiles,
                    .type_pairs = &.{.{ .in = in_vt, .out = out_vt }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = core_ops,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = tile_k,
                    .cpp_symbol = core_sym,
                    .cpp_header = header,
                },
                ROOT_OPERAND_CONSTRAINTS,
                smem_bytes,
                refStub(id),
                METAL_ONLY_BACKEND,
                .{ .in = &loader_node, .store = &store_node },
                slots,
            ),
        },
    };
}

const COL_ONLY_CONTEXT: c.ContextMask = .{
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

fn elemRoBuf(comptime name: []const u8, comptime vt: c.ValueType) c.OperandDecl {
    return .{
        .name = name,
        .spec = .{ .buffer_ro = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .element } },
        .required = true,
    };
}

fn makeSharedMapGraphWithHeader(
    comptime id: []const u8,
    comptime loader_header: []const u8,
    comptime loader_sym: []const u8,
    comptime in_ops: []const c.OperandDecl,
    comptime in_vt: c.ValueType,
) tree.Graph {
    const map_contract = fusion.graphs.graph_smoke_map_identity.single.map.contract;
    const tiles = map_contract.supported_tiles;
    const loader_node = comptime tree.KernelNode.init(
        id ++ "_loader",
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .element,
            .supported_tiles = tiles,
            .type_pairs = &.{.{ .in = in_vt, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = in_ops,
            .needs_context = COL_ONLY_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 1,
            .cpp_symbol = loader_sym,
            .cpp_header = loader_header,
        },
        refStub(id ++ "_loader"),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
    const in_slot: c.SlotContract = .{
        .accepted_granularity = .element,
        .accepted_tiles = tiles,
        .accepted_type_pairs = &.{.{ .in = in_vt, .out = VT_F32 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    };
    return .{
        .single = .{
            .map = .{
                .id = id,
                .contract = map_contract,
                .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
                .smem_bytes = 0,
                .smem_decls = &.{},
                .metal_attrs = .full,
                .metal_std = .metal3_2,
                .fn_const_params = &.{},
                .consumed_slots = tree.MapConsumedSlots.standard,
                .index_slots = tree.MapIndexSlots.none,
                .index_slot_contracts = tree.MapIndexSlotContracts.default_contracts,
                .cpu_ref = refStub(id),
                .impls = METAL_ONLY_BACKEND,
                .slots = .{
                    .in = &loader_node,
                    .store = &fusion.graphs.node_store_bf16_hw_elem,
                },
                .slot_contracts = .{
                    .in = in_slot,
                    .store = fusion.graphs.graph_drf04_swiglu.single.map.slot_contracts.store,
                },
            },
        },
    };
}

fn makeSharedMapGraph(
    comptime id: []const u8,
    comptime loader_sym: []const u8,
    comptime in_ops: []const c.OperandDecl,
    comptime in_vt: c.ValueType,
) tree.Graph {
    return makeSharedMapGraphWithHeader(id, "dflash2/dflash2_map_hooks.qkh.hpp", loader_sym, in_ops, in_vt);
}

fn cloneSharedMapWithId(comptime base: tree.MapCore, comptime id: []const u8) tree.Graph {
    var m = base;
    m.id = id;
    return .{ .single = .{ .map = m } };
}

// ── 1. DynConv V2 (L38 stage=0, L39 stage=1) on shared qs_cores::MapCore + StoreBf16HwElem ──
pub const graph_dflash2_dyn_conv_v2_s0_bf16 = makeSharedMapGraph(
    "dflash2_dyn_conv_v2_s0_bf16",
    "Dflash2DynConvV2S0Loader",
    &.{ elemRoBuf("x", VT_BF16), elemRoBuf("dyn_flat", VT_BF16), elemRoBuf("base", VT_BF16), scalarU32("lb_len") },
    VT_BF16,
);

pub const graph_dflash2_dyn_conv_v2_s1_bf16 = makeSharedMapGraph(
    "dflash2_dyn_conv_v2_s1_bf16",
    "Dflash2DynConvV2S1Loader",
    &.{ elemRoBuf("x", VT_BF16), elemRoBuf("dyn_flat", VT_BF16), elemRoBuf("base", VT_BF16), elemRoBuf("res", VT_BF16), scalarU32("lb_len") },
    VT_BF16,
);

// Served fixed-length DynConv V2 specializations (`L in {2, 3, 4, 8}`, MapCore `total_elems` only, no `lb_len`).
fn makeDynConvFixedGraph(comptime id: []const u8, comptime loader_sym: []const u8, comptime stage: u32) tree.Graph {
    const in_ops: []const c.OperandDecl = if (stage == 0)
        &.{ elemRoBuf("x", VT_BF16), elemRoBuf("dyn_flat", VT_BF16), elemRoBuf("base", VT_BF16) }
    else
        &.{ elemRoBuf("x", VT_BF16), elemRoBuf("dyn_flat", VT_BF16), elemRoBuf("base", VT_BF16), elemRoBuf("res", VT_BF16) };
    return makeSharedMapGraph(id, loader_sym, in_ops, VT_BF16);
}

pub const graph_dflash2_dyn_conv_v2_s0_lb2_bf16 = makeDynConvFixedGraph("dflash2_dyn_conv_v2_s0_lb2_bf16", "Dflash2DynConvV2S0Lb2Loader", 0);
pub const graph_dflash2_dyn_conv_v2_s0_lb3_bf16 = makeDynConvFixedGraph("dflash2_dyn_conv_v2_s0_lb3_bf16", "Dflash2DynConvV2S0Lb3Loader", 0);
pub const graph_dflash2_dyn_conv_v2_s0_lb4_bf16 = makeDynConvFixedGraph("dflash2_dyn_conv_v2_s0_lb4_bf16", "Dflash2DynConvV2S0Lb4Loader", 0);
pub const graph_dflash2_dyn_conv_v2_s0_lb8_bf16 = makeDynConvFixedGraph("dflash2_dyn_conv_v2_s0_lb8_bf16", "Dflash2DynConvV2S0Lb8Loader", 0);
pub const graph_dflash2_dyn_conv_v2_s1_lb2_bf16 = makeDynConvFixedGraph("dflash2_dyn_conv_v2_s1_lb2_bf16", "Dflash2DynConvV2S1Lb2Loader", 1);
pub const graph_dflash2_dyn_conv_v2_s1_lb3_bf16 = makeDynConvFixedGraph("dflash2_dyn_conv_v2_s1_lb3_bf16", "Dflash2DynConvV2S1Lb3Loader", 1);
pub const graph_dflash2_dyn_conv_v2_s1_lb4_bf16 = makeDynConvFixedGraph("dflash2_dyn_conv_v2_s1_lb4_bf16", "Dflash2DynConvV2S1Lb4Loader", 1);
pub const graph_dflash2_dyn_conv_v2_s1_lb8_bf16 = makeDynConvFixedGraph("dflash2_dyn_conv_v2_s1_lb8_bf16", "Dflash2DynConvV2S1Lb8Loader", 1);

// Packed ragged multi-request DynConv V2 (`row_pos[t]` = local index within request, 0 at start).
pub const graph_dflash2_dyn_conv_v2_s0_ragged_bf16 = makeSharedMapGraphWithHeader(
    "dflash2_dyn_conv_v2_s0_ragged_bf16",
    "dflash2/dflash2_ragged_hooks.qkh.hpp",
    "Dflash2DynConvV2S0RaggedLoader",
    &.{ elemRoBuf("x", VT_BF16), elemRoBuf("dyn_flat", VT_BF16), elemRoBuf("base", VT_BF16), elemRoBuf("row_pos", VT_U32) },
    VT_BF16,
);

pub const graph_dflash2_dyn_conv_v2_s1_ragged_bf16 = makeSharedMapGraphWithHeader(
    "dflash2_dyn_conv_v2_s1_ragged_bf16",
    "dflash2/dflash2_ragged_hooks.qkh.hpp",
    "Dflash2DynConvV2S1RaggedLoader",
    &.{ elemRoBuf("x", VT_BF16), elemRoBuf("dyn_flat", VT_BF16), elemRoBuf("base", VT_BF16), elemRoBuf("res", VT_BF16), elemRoBuf("row_pos", VT_U32) },
    VT_BF16,
);

// ── 2. KV Norm+RoPE (L24 contiguous + circular-ring store hook) on dedicated Dflash2KvNormRopeCore ──
pub const graph_dflash2_kv_norm_rope_bf16 = makeSimpleMapGraph(
    "dflash2_kv_norm_rope_bf16",
    "dflash2/dflash2_kv_norm_rope_core.qkh.hpp",
    "Dflash2KvNormRopeLoader",
    "Dflash2KvNormRopeStore",
    "Dflash2KvNormRopeCore",
    &.{ roBuf("kv", VT_BF16), roBuf("k_norm", VT_BF16), roBuf("pos_arr", VT_I32) },
    &.{ woBuf("k_out", VT_BF16), woBuf("v_out", VT_BF16) },
    &.{ scalarU32("eps_bits"), scalarU32("log_theta_bits") },
    0,
    SUPPORTED_HEAD_DIM,
    2 * SUPPORTED_HKV * SUPPORTED_HEAD_DIM,
    VT_BF16,
    VT_BF16,
);

pub const graph_dflash2_kv_norm_rope_ring_bf16 = makeSimpleMapGraph(
    "dflash2_kv_norm_rope_ring_bf16",
    "dflash2/dflash2_kv_norm_rope_core.qkh.hpp",
    "Dflash2KvNormRopeLoader",
    "Dflash2KvNormRopeRingStore",
    "Dflash2KvNormRopeCore",
    &.{ roBuf("kv", VT_BF16), roBuf("k_norm", VT_BF16), roBuf("pos_arr", VT_I32) },
    &.{ woBuf("k_ring", VT_BF16), woBuf("v_ring", VT_BF16), scalarU32("write_start"), scalarU32("ring_cap") },
    &.{ scalarU32("eps_bits"), scalarU32("log_theta_bits") },
    0,
    SUPPORTED_HEAD_DIM,
    2 * SUPPORTED_HKV * SUPPORTED_HEAD_DIM,
    VT_BF16,
    VT_BF16,
);

// ── 3. QKV Norm+RoPE (L65) on shared qs_cores::HeadNormRopeCore AS-IS ──
pub const graph_dflash2_qkv_norm_rope_bf16 = cloneSharedMapWithId(
    fusion.graphs.graph_drf05_qkv_norm_rope.single.map,
    "dflash2_qkv_norm_rope_bf16",
);

const node_qkv_split_pos_array_store: tree.KernelNode = blk: {
    var n = fusion.graphs.node_qkv_split_store;
    n.id = "dflash2_qkv_split_pos_array_store";
    n.contract.cpp_symbol = "Dflash2QkvSplitPosArrayStore";
    n.contract.cpp_header = "dflash2/dflash2_ragged_hooks.qkh.hpp";
    break :blk n;
};

// Packed ragged QKV Norm+RoPE on shared `qs_cores::HeadNormRopeCore` (`kPosMode = 1`, reads `pos_arr[t]`).
pub const graph_dflash2_qkv_norm_rope_ragged_bf16: tree.Graph = blk: {
    var m = fusion.graphs.graph_drf05_qkv_norm_rope.single.map;
    m.id = "dflash2_qkv_norm_rope_ragged_bf16";
    m.slots.store = &node_qkv_split_pos_array_store;
    break :blk .{ .single = .{ .map = m } };
};

// ── 4. SwiGLU (L66) on shared qs_cores::MapCore + drf04_hooks AS-IS ──
pub const graph_dflash2_swiglu_bf16 = cloneSharedMapWithId(
    fusion.graphs.graph_drf04_swiglu.single.map,
    "dflash2_swiglu_bf16",
);

// ── 5. Split-K Attention Part (L64) & Merge (L63) ──
pub const graph_dflash2_attn_part_bf16 = makeSimpleMapGraph(
    "dflash2_attn_part_bf16",
    "dflash2/dflash2_attn_core.qkh.hpp",
    "Dflash2AttnPartLoader",
    "Dflash2AttnPartStore",
    "Dflash2AttnPartCore",
    &.{ roBuf("q", VT_BF16), roBuf("kb", VT_BF16), roBuf("vb", VT_BF16), roBuf("k_ctx", VT_BF16), roBuf("v_ctx", VT_BF16), roBuf("meta", VT_I32) },
    &.{ woBuf("part", VT_F32), woBuf("ml", VT_F32) },
    &.{ scalarU32("q_len"), scalarU32("is_causal") },
    ATTN_PART_SMEM_BYTES,
    SUPPORTED_HEAD_DIM,
    SUPPORTED_HEAD_DIM,
    VT_BF16,
    VT_F32,
);

// Pooled multi-request DFlash2 Split-K Attention Part (per-request `splits_i`/`kps_i`, packed ragged rows).
pub const graph_dflash2_attn_part_pool_bf16 = makeSimpleMapGraph(
    "dflash2_attn_part_pool_bf16",
    "dflash2/dflash2_attn_core.qkh.hpp",
    "Dflash2AttnPartPoolLoader",
    "Dflash2AttnPartStore",
    "Dflash2AttnPartCore",
    &.{
        roBuf("q", VT_BF16),
        roBuf("kb", VT_BF16),
        roBuf("vb", VT_BF16),
        roBuf("k_ctx", VT_BF16),
        roBuf("v_ctx", VT_BF16),
        roBuf("req_table", VT_U32),
        roBuf("attn_meta", VT_I32),
    },
    &.{ woBuf("part", VT_F32), woBuf("ml", VT_F32) },
    &.{ scalarU32("total_rows"), scalarU32("ring_cap"), scalarU32("window"), scalarU32("is_causal") },
    ATTN_PART_SMEM_BYTES,
    SUPPORTED_HEAD_DIM,
    SUPPORTED_HEAD_DIM,
    VT_BF16,
    VT_F32,
);

// Pooled multi-request DFlash2 Single-Pass Attention (`splits == 1` across all requests -> direct BF16 `out`).
pub const graph_dflash2_attn_part_pool_sp_bf16 = makeSimpleMapGraph(
    "dflash2_attn_part_pool_sp_bf16",
    "dflash2/dflash2_attn_core.qkh.hpp",
    "Dflash2AttnPartPoolLoader",
    "Dflash2AttnPartPoolSpStore",
    "Dflash2AttnPartCore",
    &.{
        roBuf("q", VT_BF16),
        roBuf("kb", VT_BF16),
        roBuf("vb", VT_BF16),
        roBuf("k_ctx", VT_BF16),
        roBuf("v_ctx", VT_BF16),
        roBuf("req_table", VT_U32),
        roBuf("attn_meta", VT_I32),
    },
    &.{woBuf("out", VT_BF16)},
    &.{ scalarU32("total_rows"), scalarU32("ring_cap"), scalarU32("window"), scalarU32("is_causal") },
    ATTN_PART_SMEM_BYTES,
    SUPPORTED_HEAD_DIM,
    SUPPORTED_HEAD_DIM,
    VT_BF16,
    VT_BF16,
);

// Split-K Attention Merge (L63) on shared qs_cores::MapCore + Dflash2AttnMergeLoader + StoreBf16HwElem.
pub const graph_dflash2_attn_merge_bf16 = makeSharedMapGraph(
    "dflash2_attn_merge_bf16",
    "Dflash2AttnMergeLoader",
    &.{ elemRoBuf("part", VT_F32), elemRoBuf("ml", VT_F32), scalarU32("splits"), scalarU32("rows") },
    VT_F32,
);

// Single-source ABI-derived host Params types for all DFlash2 graphs.
pub const DynConvGenericParams = params.HostParamsType(graph_dflash2_dyn_conv_v2_s0_bf16.single);
pub const DynConvFixedParams = params.HostParamsType(graph_dflash2_dyn_conv_v2_s0_lb2_bf16.single);
pub const KvNormRopeHostParams = params.HostParamsType(graph_dflash2_kv_norm_rope_bf16.single);
pub const KvNormRopeRingHostParams = params.HostParamsType(graph_dflash2_kv_norm_rope_ring_bf16.single);
pub const QkvNormRopeHostParams = params.HostParamsType(graph_dflash2_qkv_norm_rope_bf16.single);
pub const SwigluHostParams = params.HostParamsType(graph_dflash2_swiglu_bf16.single);
pub const AttnPartHostParams = params.HostParamsType(graph_dflash2_attn_part_bf16.single);
pub const AttnPartPoolHostParams = params.HostParamsType(graph_dflash2_attn_part_pool_bf16.single);
pub const AttnPartPoolSpHostParams = params.HostParamsType(graph_dflash2_attn_part_pool_sp_bf16.single);
pub const AttnMergeHostParams = params.HostParamsType(graph_dflash2_attn_merge_bf16.single);
pub const EdgesProbsHostParams = params.HostParamsType(graph_dflash2_edges_probs_bf16.single);
pub const EdgesProbsBatchHostParams = params.HostParamsType(graph_dflash2_edges_probs_batch_bf16.single);
pub const ScatterProbsHostParams = params.HostParamsType(graph_dflash2_scatter_probs_f32.single);
pub const SampledSelectHostParams = params.HostParamsType(graph_dflash2_sampled_select_bf16.single);
pub const OverlapVerdictHostParams = params.HostParamsType(graph_dflash2_overlap_verdict_i32.single);

// ── 6. Selector Kernels: Edges Probs (L117), Scatter Probs (L172), Sampled Select (L174) ──
pub const graph_dflash2_edges_probs_bf16 = makeSimpleMapGraph(
    "dflash2_edges_probs_bf16",
    "dflash2/dflash2_selector_core.qkh.hpp",
    "Dflash2EdgesProbsLoader",
    "Dflash2EdgesProbsStore",
    "Dflash2EdgesProbsCore",
    &.{ roBuf("cands", VT_I32), roBuf("unary", VT_F32), roBuf("hp", VT_BF16), roBuf("pred", VT_BF16), roBuf("succ", VT_BF16), roBuf("anchor", VT_I32) },
    &.{woBuf("probs", VT_F32)},
    &.{ scalarU32("k_sel"), scalarU32("true_mass"), scalarU32("vocab_size") },
    EDGES_PROBS_SMEM_BYTES,
    SUPPORTED_SELECTOR_MAX_K,
    SUPPORTED_SELECTOR_RANK,
    VT_F32,
    VT_F32,
);

// Batched packed-ragged Edges Probs across `B` requests (`RequestTable` + per-request `anchor[B]`).
pub const graph_dflash2_edges_probs_batch_bf16 = makeSimpleMapGraph(
    "dflash2_edges_probs_batch_bf16",
    "dflash2/dflash2_selector_core.qkh.hpp",
    "Dflash2EdgesProbsBatchLoader",
    "Dflash2EdgesProbsStore",
    "Dflash2EdgesProbsCore",
    &.{
        roBuf("cands", VT_I32),
        roBuf("unary", VT_F32),
        roBuf("hp", VT_BF16),
        roBuf("pred", VT_BF16),
        roBuf("succ", VT_BF16),
        roBuf("anchor", VT_I32),
        roBuf("req_table", VT_U32),
    },
    &.{woBuf("probs", VT_F32)},
    &.{ scalarU32("k_sel"), scalarU32("true_mass"), scalarU32("vocab_size") },
    EDGES_PROBS_SMEM_BYTES,
    SUPPORTED_SELECTOR_MAX_K,
    SUPPORTED_SELECTOR_RANK,
    VT_F32,
    VT_F32,
);

pub const graph_dflash2_scatter_probs_f32 = makeSimpleMapGraph(
    "dflash2_scatter_probs_f32",
    "dflash2/dflash2_selector_core.qkh.hpp",
    "Dflash2ScatterProbsLoader",
    "Dflash2ScatterProbsStore",
    "Dflash2ScatterProbsCore",
    &.{ roBuf("ids", VT_I32), roBuf("probs", VT_F32) },
    &.{woBuf("out", VT_F32)},
    &.{ scalarU32("k_sel"), scalarU32("vocab_size") },
    SCATTER_PROBS_SMEM_BYTES,
    256,
    SUPPORTED_SELECTOR_MAX_K,
    VT_F32,
    VT_F32,
);

pub const graph_dflash2_sampled_select_bf16 = makeSimpleMapGraph(
    "dflash2_sampled_select_bf16",
    "dflash2/dflash2_selector_core.qkh.hpp",
    "Dflash2SampledSelectLoader",
    "Dflash2SampledSelectStore",
    "Dflash2SampledSelectCore",
    &.{
        roBuf("cands", VT_I32),
        roBuf("unary", VT_F32),
        roBuf("hp", VT_BF16),
        roBuf("pred", VT_BF16),
        roBuf("succ", VT_BF16),
        roBuf("anchor", VT_I32),
        roBuf("inv_temps", VT_F32),
        roBuf("fmeta", VT_F32),
        roBuf("seeds", VT_U32),
    },
    &.{ woBuf("picks", VT_I32), woBuf("out_probs", VT_F32), woBuf("chosen_q", VT_F32) },
    &.{ scalarU32("eff"), scalarU32("k_sel"), scalarU32("top_k"), scalarU32("true_mass"), scalarU32("vocab_size") },
    SAMPLED_SELECT_SMEM_BYTES,
    SUPPORTED_SELECTOR_MAX_K,
    SUPPORTED_SELECTOR_RANK,
    VT_F32,
    VT_F32,
);

pub const graph_dflash2_overlap_verdict_i32 = makeSimpleMapGraph(
    "dflash2_overlap_verdict_i32",
    "dflash2/dflash2_selector_core.qkh.hpp",
    "Dflash2OverlapVerdictLoader",
    "Dflash2OverlapVerdictStore",
    "Dflash2OverlapVerdictCore",
    &.{ roBuf("want", VT_I32), roBuf("tree", VT_I32) },
    &.{ woBuf("path", VT_I32), woBuf("info", VT_I32), woBuf("pos", VT_I32), woBuf("meta", VT_I32), woBuf("ids", VT_I32), woBuf("aid", VT_I32), woBuf("vidx", VT_I32) },
    &.{
        scalarU32("w_len"),
        scalarU32("p_len"),
        scalarU32("q_len"),
        scalarI32("max_accept"),
        scalarI32("vocab"),
        scalarI32("p0"),
        scalarI32("head"),
        scalarI32("cap"),
        scalarI32("kps"),
        scalarI32("window"),
        scalarI32("mask_token"),
        scalarI32("n_chains"),
        scalarI32("cur_ctx_len"),
    },
    0,
    SUPPORTED_OVERLAP_MAX_ROWS,
    SUPPORTED_OVERLAP_MAX_ROWS,
    VT_I32,
    VT_I32,
);

pub const GRAPHS = [_]GraphEntry{
    .{ .graph = graph_dflash2_dyn_conv_v2_s0_bf16 },
    .{ .graph = graph_dflash2_dyn_conv_v2_s1_bf16 },
    .{ .graph = graph_dflash2_dyn_conv_v2_s0_lb2_bf16, .served_base_name = "msv_q4dflash2_dyn_conv_v2" },
    .{ .graph = graph_dflash2_dyn_conv_v2_s0_lb3_bf16, .served_base_name = "msv_q4dflash2_dyn_conv_v2" },
    .{ .graph = graph_dflash2_dyn_conv_v2_s0_lb4_bf16, .served_base_name = "msv_q4dflash2_dyn_conv_v2" },
    .{ .graph = graph_dflash2_dyn_conv_v2_s0_lb8_bf16, .served_base_name = "msv_q4dflash2_dyn_conv_v2" },
    .{ .graph = graph_dflash2_dyn_conv_v2_s1_lb2_bf16, .served_base_name = "msv_q4dflash2_dyn_conv_v2" },
    .{ .graph = graph_dflash2_dyn_conv_v2_s1_lb3_bf16, .served_base_name = "msv_q4dflash2_dyn_conv_v2" },
    .{ .graph = graph_dflash2_dyn_conv_v2_s1_lb4_bf16, .served_base_name = "msv_q4dflash2_dyn_conv_v2" },
    .{ .graph = graph_dflash2_dyn_conv_v2_s1_lb8_bf16, .served_base_name = "msv_q4dflash2_dyn_conv_v2" },
    .{ .graph = graph_dflash2_dyn_conv_v2_s0_ragged_bf16, .served_base_name = "msv_q4dflash2_dyn_conv_v2" },
    .{ .graph = graph_dflash2_dyn_conv_v2_s1_ragged_bf16, .served_base_name = "msv_q4dflash2_dyn_conv_v2" },
    .{ .graph = graph_dflash2_kv_norm_rope_bf16, .served_base_name = "msv_q4dflash2_kv_norm_rope" },
    .{ .graph = graph_dflash2_kv_norm_rope_ring_bf16 },
    .{ .graph = graph_dflash2_qkv_norm_rope_bf16, .served_base_name = "msv_q4dflash2_qkv_norm_rope" },
    .{ .graph = graph_dflash2_qkv_norm_rope_ragged_bf16, .served_base_name = "msv_q4dflash2_qkv_norm_rope" },
    .{ .graph = graph_dflash2_swiglu_bf16, .served_base_name = "msv_q4dflash2_swiglu" },
    .{ .graph = graph_dflash2_attn_part_bf16, .served_base_name = "msv_q4dflash2_attn_part" },
    .{ .graph = graph_dflash2_attn_part_pool_bf16, .served_base_name = "msv_q4dflash2_attn_part" },
    .{ .graph = graph_dflash2_attn_part_pool_sp_bf16, .served_base_name = "msv_q4dflash2_attn_part" },
    .{ .graph = graph_dflash2_attn_merge_bf16, .served_base_name = "msv_q4dflash2_attn_merge" },
    .{ .graph = graph_dflash2_edges_probs_bf16, .served_base_name = "msv_q4dflash2_edges_probs" },
    .{ .graph = graph_dflash2_edges_probs_batch_bf16, .served_base_name = "msv_q4dflash2_edges_probs" },
    .{ .graph = graph_dflash2_scatter_probs_f32, .served_base_name = "msv_q4dflash2_scatter_probs" },
    .{ .graph = graph_dflash2_sampled_select_bf16, .served_base_name = "msv_q4dflash2_sampled_select" },
    .{ .graph = graph_dflash2_overlap_verdict_i32, .served_base_name = "msv_q4dflash2_overlap_verdict" },
};

comptime {
    @setEvalBranchQuota(200_000);
    for (GRAPHS) |entry| {
        const abi = params.deriveRootAbiLayout(entry.graph.single, .metal);
        if (abi.buffers.len == 0) @compileError("expected at least 1 buffer in dflash2 graph");
    }
    const fixed_dyn_graphs = [_]tree.Graph{
        graph_dflash2_dyn_conv_v2_s0_lb2_bf16,
        graph_dflash2_dyn_conv_v2_s0_lb3_bf16,
        graph_dflash2_dyn_conv_v2_s0_lb4_bf16,
        graph_dflash2_dyn_conv_v2_s0_lb8_bf16,
        graph_dflash2_dyn_conv_v2_s1_lb2_bf16,
        graph_dflash2_dyn_conv_v2_s1_lb3_bf16,
        graph_dflash2_dyn_conv_v2_s1_lb4_bf16,
        graph_dflash2_dyn_conv_v2_s1_lb8_bf16,
    };
    for (fixed_dyn_graphs) |g| {
        if (params.deriveRootAbiLayout(g.single, .metal).params_size != @sizeOf(DynConvFixedParams)) {
            @compileError("fixed-length dyn_conv graph must carry MapCore total_elems only (no lb_len)");
        }
    }
    if (params.deriveRootAbiLayout(graph_dflash2_dyn_conv_v2_s1_bf16.single, .metal).params_size != @sizeOf(DynConvGenericParams)) {
        @compileError("generic dyn_conv s1 params size must match s0");
    }
    if (!@import("std").mem.eql(u8, graph_dflash2_swiglu_bf16.single.contract().cpp_symbol, "MapCore")) {
        @compileError("dflash2_swiglu_bf16 must use shared MapCore");
    }
    if (!@import("std").mem.eql(u8, graph_dflash2_qkv_norm_rope_bf16.single.contract().cpp_symbol, "HeadNormRopeCore")) {
        @compileError("dflash2_qkv_norm_rope_bf16 must use shared HeadNormRopeCore");
    }
    if (!@import("std").mem.eql(u8, graph_dflash2_attn_merge_bf16.single.contract().cpp_symbol, "MapCore")) {
        @compileError("dflash2_attn_merge_bf16 must use shared MapCore");
    }
}
