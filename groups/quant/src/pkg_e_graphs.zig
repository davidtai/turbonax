// SPDX-License-Identifier: Apache-2.0
//! Package E KGDAG graph registrations for `turbonax_quant`:
//!   1. `QuantSmallMRfCore` (`rq.metal` / `hint8_nax_narrow.metal` NARROW_OP 2 IS_BLOCK 0): 2 graphs (`bf16`, `f32`)
//!   2. `QuantSmallMB256Core` generic (`hint8_nax_narrow.metal` NARROW_OP 2 IS_BLOCK 1): 2 graphs (`bf16`, `f32`)
//!   3. `QuantGeneralCore` (`w8a8_quant.metal`, `H/B in {0,32,64,128,256}`, `EMIT_ROT in {none,bf16,f32}`): 24 graphs
//!   4. `Hint8RotCore` STEP 1 extended (`H_BLK in {64,128,256}`, `x,out in {bf16,f16,f32}`): 24 new graphs (+ 3 existing = 27)

const std = @import("std");
const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;
const graphs = @import("graphs.zig");

const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };
const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_F16: c.ValueType = .{ .dtype = .float16 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_I8: c.ValueType = .{ .dtype = .int8 };

const ALL_DTYPES = [_]c.DType{ .float32, .float16, .bfloat16, .int8, .uint8, .uint32 };
const ALL_QUANTS = [_]c.QuantFormat{ .bf16, .fp16 };

const ROOT_OPERAND_CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = .{ .dtypes = &ALL_DTYPES, .quants = &ALL_QUANTS },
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
    .max_buffers = 8,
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

const TILES_QUANT = [_]c.TileShape{.{ .m = 1, .n = graphs.FWHT_BLOCK, .k = graphs.FWHT_BLOCK }};

pub const SMALLM_RF_SMEM_BYTES: u32 = 64;
pub const QUANT_GEN_SMEM_BYTES: u32 = 32;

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

fn makeExtMapSlots(comptime store_out_vt: c.ValueType) tree.MapSlotContracts {
    return .{
        .in = .{
            .accepted_granularity = .row_segment,
            .accepted_tiles = &TILES_QUANT,
            .accepted_type_pairs = &.{
                .{ .in = VT_BF16, .out = VT_F32 },
                .{ .in = VT_F16, .out = VT_F32 },
                .{ .in = VT_F32, .out = VT_F32 },
            },
            .accepted_width_ratio = RATIO_1_1,
            .accepted_transforms = c.TransformSet.only_none,
            .available_context = FULL_CONTEXT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .supports_load_before_prologue = false,
        },
        .store = .{
            .accepted_granularity = .row_segment,
            .accepted_tiles = &TILES_QUANT,
            .accepted_type_pairs = &.{.{ .in = VT_F32, .out = store_out_vt }},
            .accepted_width_ratio = RATIO_1_1,
            .accepted_transforms = c.TransformSet.only_none,
            .available_context = FULL_CONTEXT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .supports_load_before_prologue = false,
        },
    };
}

fn makeFwhtNode(comptime id: []const u8, comptime cpp_symbol: []const u8) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_QUANT,
            .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{},
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = graphs.FWHT_BLOCK,
            .cpp_symbol = cpp_symbol,
            .cpp_header = "quant/quant_h256_hooks.qkh.hpp",
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

fn makeLoaderNode(
    comptime id: []const u8,
    comptime cpp_symbol: []const u8,
    comptime in_vt: c.ValueType,
    comptime epilogue: ?*const tree.KernelNode,
) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_QUANT,
            .type_pairs = &.{.{ .in = in_vt, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{roBuf("x", in_vt)},
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = graphs.FWHT_BLOCK,
            .cpp_symbol = cpp_symbol,
            .cpp_header = "quant/quant_h256_hooks.qkh.hpp",
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        epilogue,
    );
}

fn makeGenStoreNode(comptime id: []const u8, comptime cpp_symbol: []const u8, comptime rot_vt: ?c.ValueType) tree.KernelNode {
    const ops: []const c.OperandDecl = if (rot_vt) |rvt|
        &.{ woBuf("q", VT_I8), woBuf("s", VT_F32), woBuf("x_rot", rvt) }
    else
        &.{ woBuf("q", VT_I8), woBuf("s", VT_F32) };
    return tree.KernelNode.init(
        id,
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_QUANT,
            .type_pairs = &.{.{ .in = VT_F32, .out = VT_I8 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = ops,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = graphs.FWHT_BLOCK,
            .cpp_symbol = cpp_symbol,
            .cpp_header = "quant/quant_h256_hooks.qkh.hpp",
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

fn makeCoreGraph(
    comptime id: []const u8,
    comptime cpp_symbol: []const u8,
    comptime cpp_header: []const u8,
    comptime smem_bytes: u32,
    comptime in_node: *const tree.KernelNode,
    comptime store_node: *const tree.KernelNode,
    comptime store_vt: c.ValueType,
    comptime core_operands: []const c.OperandDecl,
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
                    .supported_tiles = &TILES_QUANT,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = core_operands,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = graphs.FWHT_BLOCK,
                    .cpp_symbol = cpp_symbol,
                    .cpp_header = cpp_header,
                },
                ROOT_OPERAND_CONSTRAINTS,
                smem_bytes,
                refStub(id),
                METAL_ONLY_BACKEND,
                .{ .in = in_node, .store = store_node },
                makeExtMapSlots(store_vt),
            ),
        },
    };
}

// ── FWHT hooks for H in {64, 128} ──
pub const node_fwht_h64 = makeFwhtNode("quant_fwht_h64_hook", "QuantFwhtH64Hook");
pub const node_fwht_h128 = makeFwhtNode("quant_fwht_h128_hook", "QuantFwhtH128Hook");

// ── Loaders for Small-M & STEP 1 Rot ──
pub const node_in_f16_h256 = makeLoaderNode("quant_f16_vec8_h256_loader", "QuantF16Vec8Loader", VT_F16, &graphs.node_fwht256_runtime_k);
pub const node_in_f32_h256 = makeLoaderNode("quant_f32_vec8_h256_loader", "QuantF32Vec8Loader", VT_F32, &graphs.node_fwht256_runtime_k);

pub const node_in_bf16_h128 = makeLoaderNode("quant_bf16_vec8_h128_loader", "QuantBf16Vec8Loader", VT_BF16, &node_fwht_h128);
pub const node_in_f16_h128 = makeLoaderNode("quant_f16_vec8_h128_loader", "QuantF16Vec8Loader", VT_F16, &node_fwht_h128);
pub const node_in_f32_h128 = makeLoaderNode("quant_f32_vec8_h128_loader", "QuantF32Vec8Loader", VT_F32, &node_fwht_h128);

pub const node_in_bf16_h64 = makeLoaderNode("quant_bf16_vec8_h64_loader", "QuantBf16Vec8Loader", VT_BF16, &node_fwht_h64);
pub const node_in_f16_h64 = makeLoaderNode("quant_f16_vec8_h64_loader", "QuantF16Vec8Loader", VT_F16, &node_fwht_h64);
pub const node_in_f32_h64 = makeLoaderNode("quant_f32_vec8_h64_loader", "QuantF32Vec8Loader", VT_F32, &node_fwht_h64);

// ── General w8a8_quant loaders & stores ──
pub const node_gen_bf16_rr1 = makeLoaderNode("quant_gen_bf16_rr1_loader", "QuantGenBf16Rr1Loader", VT_BF16, null);
pub const node_gen_bf16_rr2 = makeLoaderNode("quant_gen_bf16_rr2_loader", "QuantGenBf16Rr2Loader", VT_BF16, null);
pub const node_gen_bf16_rr4 = makeLoaderNode("quant_gen_bf16_rr4_loader", "QuantGenBf16Rr4Loader", VT_BF16, null);
pub const node_gen_bf16_rr8 = makeLoaderNode("quant_gen_bf16_rr8_loader", "QuantGenBf16Rr8Loader", VT_BF16, null);
pub const node_gen_f32_rr1 = makeLoaderNode("quant_gen_f32_rr1_loader", "QuantGenF32Rr1Loader", VT_F32, null);
pub const node_gen_f32_rr2 = makeLoaderNode("quant_gen_f32_rr2_loader", "QuantGenF32Rr2Loader", VT_F32, null);
pub const node_gen_f32_rr4 = makeLoaderNode("quant_gen_f32_rr4_loader", "QuantGenF32Rr4Loader", VT_F32, null);
pub const node_gen_f32_rr8 = makeLoaderNode("quant_gen_f32_rr8_loader", "QuantGenF32Rr8Loader", VT_F32, null);
pub const node_gen_rf_bf16 = makeLoaderNode("quant_gen_rf_bf16_loader", "QuantGenRfBf16Loader", VT_BF16, null);
pub const node_gen_rf_f32 = makeLoaderNode("quant_gen_rf_f32_loader", "QuantGenRfF32Loader", VT_F32, null);

pub const node_store_gen_plain = makeGenStoreNode("quant_gen_plain_store", "QuantGenPlainStore", null);
pub const node_store_gen_rot_bf16 = makeGenStoreNode("quant_gen_rot_bf16_store", "QuantGenRotBf16Store", VT_BF16);
pub const node_store_gen_rot_f32 = makeGenStoreNode("quant_gen_rot_f32_store", "QuantGenRotF32Store", VT_F32);

// ── 1. Small-M RF (2 graphs, unified into `QuantGeneralCore` via `QuantGenRf*Loader`) ──
pub const graph_quant_smallm_rf_bf16 = makeCoreGraph(
    "quant_smallm_rf_bf16",
    "QuantGeneralCore",
    "quant/quant_b256_core.qkh.hpp",
    SMALLM_RF_SMEM_BYTES,
    &node_gen_rf_bf16,
    &node_store_gen_plain,
    VT_I8,
    &.{scalarU32("m_rows")},
);
pub const graph_quant_smallm_rf_f32 = makeCoreGraph(
    "quant_smallm_rf_f32",
    "QuantGeneralCore",
    "quant/quant_b256_core.qkh.hpp",
    SMALLM_RF_SMEM_BYTES,
    &node_gen_rf_f32,
    &node_store_gen_plain,
    VT_I8,
    &.{scalarU32("m_rows")},
);

// ── 2. Small-M B256F generic (2 graphs, arbitrary K % 256 == 0, bf16/f32) ──
pub const graph_quant_smallm_b256_generic_bf16 = makeCoreGraph(
    "quant_smallm_b256_generic_bf16",
    "QuantSmallMB256Core",
    "quant/quant_b256_core.qkh.hpp",
    0,
    &graphs.node_in_bf16_runtime_k,
    &graphs.node_store_quant_rm,
    VT_I8,
    &.{ scalarU32("m_rows"), scalarU32("k_dim") },
);
pub const graph_quant_smallm_b256_generic_f32 = makeCoreGraph(
    "quant_smallm_b256_generic_f32",
    "QuantSmallMB256Core",
    "quant/quant_b256_core.qkh.hpp",
    0,
    &node_in_f32_h256,
    &graphs.node_store_quant_rm,
    VT_I8,
    &.{ scalarU32("m_rows"), scalarU32("k_dim") },
);

// ── 3. General w8a8_quant (8 plain + 16 EMIT_ROT = 24 graphs) ──
const GEN_CORE_OPS = [_]c.OperandDecl{ roBuf("sgn", VT_F32), scalarU32("m_rows") };

fn makeGenGraph(
    comptime id: []const u8,
    comptime in_node: *const tree.KernelNode,
    comptime store_node: *const tree.KernelNode,
) tree.Graph {
    return makeCoreGraph(
        id,
        "QuantGeneralCore",
        "quant/quant_b256_core.qkh.hpp",
        QUANT_GEN_SMEM_BYTES,
        in_node,
        store_node,
        VT_I8,
        &GEN_CORE_OPS,
    );
}

pub const graph_quant_gen_bf16_rr1 = makeGenGraph("quant_gen_bf16_rr1", &node_gen_bf16_rr1, &node_store_gen_plain);
pub const graph_quant_gen_bf16_rr2 = makeGenGraph("quant_gen_bf16_rr2", &node_gen_bf16_rr2, &node_store_gen_plain);
pub const graph_quant_gen_bf16_rr4 = makeGenGraph("quant_gen_bf16_rr4", &node_gen_bf16_rr4, &node_store_gen_plain);
pub const graph_quant_gen_bf16_rr8 = makeGenGraph("quant_gen_bf16_rr8", &node_gen_bf16_rr8, &node_store_gen_plain);
pub const graph_quant_gen_f32_rr1 = makeGenGraph("quant_gen_f32_rr1", &node_gen_f32_rr1, &node_store_gen_plain);
pub const graph_quant_gen_f32_rr2 = makeGenGraph("quant_gen_f32_rr2", &node_gen_f32_rr2, &node_store_gen_plain);
pub const graph_quant_gen_f32_rr4 = makeGenGraph("quant_gen_f32_rr4", &node_gen_f32_rr4, &node_store_gen_plain);
pub const graph_quant_gen_f32_rr8 = makeGenGraph("quant_gen_f32_rr8", &node_gen_f32_rr8, &node_store_gen_plain);

pub const graph_quant_gen_rot_bf16_bf16_rr1 = makeGenGraph("quant_gen_rot_bf16_bf16_rr1", &node_gen_bf16_rr1, &node_store_gen_rot_bf16);
pub const graph_quant_gen_rot_bf16_bf16_rr2 = makeGenGraph("quant_gen_rot_bf16_bf16_rr2", &node_gen_bf16_rr2, &node_store_gen_rot_bf16);
pub const graph_quant_gen_rot_bf16_bf16_rr4 = makeGenGraph("quant_gen_rot_bf16_bf16_rr4", &node_gen_bf16_rr4, &node_store_gen_rot_bf16);
pub const graph_quant_gen_rot_bf16_bf16_rr8 = makeGenGraph("quant_gen_rot_bf16_bf16_rr8", &node_gen_bf16_rr8, &node_store_gen_rot_bf16);
pub const graph_quant_gen_rot_bf16_f32_rr1 = makeGenGraph("quant_gen_rot_bf16_f32_rr1", &node_gen_bf16_rr1, &node_store_gen_rot_f32);
pub const graph_quant_gen_rot_bf16_f32_rr2 = makeGenGraph("quant_gen_rot_bf16_f32_rr2", &node_gen_bf16_rr2, &node_store_gen_rot_f32);
pub const graph_quant_gen_rot_bf16_f32_rr4 = makeGenGraph("quant_gen_rot_bf16_f32_rr4", &node_gen_bf16_rr4, &node_store_gen_rot_f32);
pub const graph_quant_gen_rot_bf16_f32_rr8 = makeGenGraph("quant_gen_rot_bf16_f32_rr8", &node_gen_bf16_rr8, &node_store_gen_rot_f32);

pub const graph_quant_gen_rot_f32_bf16_rr1 = makeGenGraph("quant_gen_rot_f32_bf16_rr1", &node_gen_f32_rr1, &node_store_gen_rot_bf16);
pub const graph_quant_gen_rot_f32_bf16_rr2 = makeGenGraph("quant_gen_rot_f32_bf16_rr2", &node_gen_f32_rr2, &node_store_gen_rot_bf16);
pub const graph_quant_gen_rot_f32_bf16_rr4 = makeGenGraph("quant_gen_rot_f32_bf16_rr4", &node_gen_f32_rr4, &node_store_gen_rot_bf16);
pub const graph_quant_gen_rot_f32_bf16_rr8 = makeGenGraph("quant_gen_rot_f32_bf16_rr8", &node_gen_f32_rr8, &node_store_gen_rot_bf16);
pub const graph_quant_gen_rot_f32_f32_rr1 = makeGenGraph("quant_gen_rot_f32_f32_rr1", &node_gen_f32_rr1, &node_store_gen_rot_f32);
pub const graph_quant_gen_rot_f32_f32_rr2 = makeGenGraph("quant_gen_rot_f32_f32_rr2", &node_gen_f32_rr2, &node_store_gen_rot_f32);
pub const graph_quant_gen_rot_f32_f32_rr4 = makeGenGraph("quant_gen_rot_f32_f32_rr4", &node_gen_f32_rr4, &node_store_gen_rot_f32);
pub const graph_quant_gen_rot_f32_f32_rr8 = makeGenGraph("quant_gen_rot_f32_f32_rr8", &node_gen_f32_rr8, &node_store_gen_rot_f32);

// ── 4. Extended STEP 1 Rotate (`Hint8RotCore`: 24 new graphs) ──
fn makeRotExtGraph(
    comptime id: []const u8,
    comptime in_node: *const tree.KernelNode,
    comptime store_node: *const tree.KernelNode,
    comptime store_vt: c.ValueType,
) tree.Graph {
    return makeCoreGraph(
        id,
        "Hint8RotCore",
        "quant/hint8_rot_core.qkh.hpp",
        0,
        in_node,
        store_node,
        store_vt,
        &.{ scalarU32("m_rows"), scalarU32("k_dim") },
    );
}

// H=256 (f16, f32 inputs; bf16 already in graphs.zig as quant_hint8_rot_generic_*)
pub const graph_quant_rot_f16_bf16_h256 = makeRotExtGraph("quant_rot_f16_bf16_h256", &node_in_f16_h256, &graphs.node_store_rot_bf16, VT_BF16);
pub const graph_quant_rot_f16_f16_h256 = makeRotExtGraph("quant_rot_f16_f16_h256", &node_in_f16_h256, &graphs.node_store_rot_f16, VT_F16);
pub const graph_quant_rot_f16_f32_h256 = makeRotExtGraph("quant_rot_f16_f32_h256", &node_in_f16_h256, &graphs.node_store_rot_f32, VT_F32);
pub const graph_quant_rot_f32_bf16_h256 = makeRotExtGraph("quant_rot_f32_bf16_h256", &node_in_f32_h256, &graphs.node_store_rot_bf16, VT_BF16);
pub const graph_quant_rot_f32_f16_h256 = makeRotExtGraph("quant_rot_f32_f16_h256", &node_in_f32_h256, &graphs.node_store_rot_f16, VT_F16);
pub const graph_quant_rot_f32_f32_h256 = makeRotExtGraph("quant_rot_f32_f32_h256", &node_in_f32_h256, &graphs.node_store_rot_f32, VT_F32);

// H=128 (9 combos)
pub const graph_quant_rot_bf16_bf16_h128 = makeRotExtGraph("quant_rot_bf16_bf16_h128", &node_in_bf16_h128, &graphs.node_store_rot_bf16, VT_BF16);
pub const graph_quant_rot_bf16_f16_h128 = makeRotExtGraph("quant_rot_bf16_f16_h128", &node_in_bf16_h128, &graphs.node_store_rot_f16, VT_F16);
pub const graph_quant_rot_bf16_f32_h128 = makeRotExtGraph("quant_rot_bf16_f32_h128", &node_in_bf16_h128, &graphs.node_store_rot_f32, VT_F32);
pub const graph_quant_rot_f16_bf16_h128 = makeRotExtGraph("quant_rot_f16_bf16_h128", &node_in_f16_h128, &graphs.node_store_rot_bf16, VT_BF16);
pub const graph_quant_rot_f16_f16_h128 = makeRotExtGraph("quant_rot_f16_f16_h128", &node_in_f16_h128, &graphs.node_store_rot_f16, VT_F16);
pub const graph_quant_rot_f16_f32_h128 = makeRotExtGraph("quant_rot_f16_f32_h128", &node_in_f16_h128, &graphs.node_store_rot_f32, VT_F32);
pub const graph_quant_rot_f32_bf16_h128 = makeRotExtGraph("quant_rot_f32_bf16_h128", &node_in_f32_h128, &graphs.node_store_rot_bf16, VT_BF16);
pub const graph_quant_rot_f32_f16_h128 = makeRotExtGraph("quant_rot_f32_f16_h128", &node_in_f32_h128, &graphs.node_store_rot_f16, VT_F16);
pub const graph_quant_rot_f32_f32_h128 = makeRotExtGraph("quant_rot_f32_f32_h128", &node_in_f32_h128, &graphs.node_store_rot_f32, VT_F32);

// H=64 (9 combos)
pub const graph_quant_rot_bf16_bf16_h64 = makeRotExtGraph("quant_rot_bf16_bf16_h64", &node_in_bf16_h64, &graphs.node_store_rot_bf16, VT_BF16);
pub const graph_quant_rot_bf16_f16_h64 = makeRotExtGraph("quant_rot_bf16_f16_h64", &node_in_bf16_h64, &graphs.node_store_rot_f16, VT_F16);
pub const graph_quant_rot_bf16_f32_h64 = makeRotExtGraph("quant_rot_bf16_f32_h64", &node_in_bf16_h64, &graphs.node_store_rot_f32, VT_F32);
pub const graph_quant_rot_f16_bf16_h64 = makeRotExtGraph("quant_rot_f16_bf16_h64", &node_in_f16_h64, &graphs.node_store_rot_bf16, VT_BF16);
pub const graph_quant_rot_f16_f16_h64 = makeRotExtGraph("quant_rot_f16_f16_h64", &node_in_f16_h64, &graphs.node_store_rot_f16, VT_F16);
pub const graph_quant_rot_f16_f32_h64 = makeRotExtGraph("quant_rot_f16_f32_h64", &node_in_f16_h64, &graphs.node_store_rot_f32, VT_F32);
pub const graph_quant_rot_f32_bf16_h64 = makeRotExtGraph("quant_rot_f32_bf16_h64", &node_in_f32_h64, &graphs.node_store_rot_bf16, VT_BF16);
pub const graph_quant_rot_f32_f16_h64 = makeRotExtGraph("quant_rot_f32_f16_h64", &node_in_f32_h64, &graphs.node_store_rot_f16, VT_F16);
pub const graph_quant_rot_f32_f32_h64 = makeRotExtGraph("quant_rot_f32_f32_h64", &node_in_f32_h64, &graphs.node_store_rot_f32, VT_F32);

pub const SmallMRfParams = params.HostParamsType(graph_quant_smallm_rf_bf16.single);
pub const SmallMB256GenericParams = params.HostParamsType(graph_quant_smallm_b256_generic_bf16.single);
pub const QuantGenParams = params.HostParamsType(graph_quant_gen_bf16_rr1.single);
pub const RotExtParams = params.HostParamsType(graph_quant_rot_f16_bf16_h256.single);

pub const PKG_E_GRAPHS = [_]graphs.GraphEntry{
    .{ .graph = graph_quant_smallm_rf_bf16 },
    .{ .graph = graph_quant_smallm_rf_f32 },
    .{ .graph = graph_quant_smallm_b256_generic_bf16 },
    .{ .graph = graph_quant_smallm_b256_generic_f32 },
    .{ .graph = graph_quant_gen_bf16_rr1 },
    .{ .graph = graph_quant_gen_bf16_rr2 },
    .{ .graph = graph_quant_gen_bf16_rr4 },
    .{ .graph = graph_quant_gen_bf16_rr8 },
    .{ .graph = graph_quant_gen_f32_rr1 },
    .{ .graph = graph_quant_gen_f32_rr2 },
    .{ .graph = graph_quant_gen_f32_rr4 },
    .{ .graph = graph_quant_gen_f32_rr8 },
    .{ .graph = graph_quant_gen_rot_bf16_bf16_rr1 },
    .{ .graph = graph_quant_gen_rot_bf16_bf16_rr2 },
    .{ .graph = graph_quant_gen_rot_bf16_bf16_rr4 },
    .{ .graph = graph_quant_gen_rot_bf16_bf16_rr8 },
    .{ .graph = graph_quant_gen_rot_bf16_f32_rr1 },
    .{ .graph = graph_quant_gen_rot_bf16_f32_rr2 },
    .{ .graph = graph_quant_gen_rot_bf16_f32_rr4 },
    .{ .graph = graph_quant_gen_rot_bf16_f32_rr8 },
    .{ .graph = graph_quant_gen_rot_f32_bf16_rr1 },
    .{ .graph = graph_quant_gen_rot_f32_bf16_rr2 },
    .{ .graph = graph_quant_gen_rot_f32_bf16_rr4 },
    .{ .graph = graph_quant_gen_rot_f32_bf16_rr8 },
    .{ .graph = graph_quant_gen_rot_f32_f32_rr1 },
    .{ .graph = graph_quant_gen_rot_f32_f32_rr2 },
    .{ .graph = graph_quant_gen_rot_f32_f32_rr4 },
    .{ .graph = graph_quant_gen_rot_f32_f32_rr8 },
    .{ .graph = graph_quant_rot_f16_bf16_h256 },
    .{ .graph = graph_quant_rot_f16_f16_h256 },
    .{ .graph = graph_quant_rot_f16_f32_h256 },
    .{ .graph = graph_quant_rot_f32_bf16_h256 },
    .{ .graph = graph_quant_rot_f32_f16_h256 },
    .{ .graph = graph_quant_rot_f32_f32_h256 },
    .{ .graph = graph_quant_rot_bf16_bf16_h128 },
    .{ .graph = graph_quant_rot_bf16_f16_h128 },
    .{ .graph = graph_quant_rot_bf16_f32_h128 },
    .{ .graph = graph_quant_rot_f16_bf16_h128 },
    .{ .graph = graph_quant_rot_f16_f16_h128 },
    .{ .graph = graph_quant_rot_f16_f32_h128 },
    .{ .graph = graph_quant_rot_f32_bf16_h128 },
    .{ .graph = graph_quant_rot_f32_f16_h128 },
    .{ .graph = graph_quant_rot_f32_f32_h128 },
    .{ .graph = graph_quant_rot_bf16_bf16_h64 },
    .{ .graph = graph_quant_rot_bf16_f16_h64 },
    .{ .graph = graph_quant_rot_bf16_f32_h64 },
    .{ .graph = graph_quant_rot_f16_bf16_h64 },
    .{ .graph = graph_quant_rot_f16_f16_h64 },
    .{ .graph = graph_quant_rot_f16_f32_h64 },
    .{ .graph = graph_quant_rot_f32_bf16_h64 },
    .{ .graph = graph_quant_rot_f32_f16_h64 },
    .{ .graph = graph_quant_rot_f32_f32_h64 },
};
