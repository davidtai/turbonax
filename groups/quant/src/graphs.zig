// SPDX-License-Identifier: Apache-2.0
//! Composable H=256 FWHT Rotation & Block-256 Symmetric Int8 Quantization Metal 4.0 KGDAG graphs (`turbonax-quant`).
//!
//! Single-owner geometry constants and KGDAG definitions covering all 8 recorded served
//! Qwen4 quant & rotation pipeline rows (47,339 total served calls):
//!   1. `tnx_hint8_rot_bf16` (OT=bf16/f16/f32) -> `quant_hint8_rot_{bf16,f16,f32}` (L5, L90, L194)
//!   2. `turbonax_quant_bf16` (K=2048, K=1024) -> `quant_b256_bf16`                (L127, L782)
//!   3. `turbonax_quant_fast_bf16` (K=2048)    -> `quant_b256_fast_bf16`           (L128)
//!   4. `tnx_quant_smallm_b256f_bf16`          -> `quant_smallm_b256_bf16`         (L191)
//!   5. `hint8_moe_rot_quant256_fast2` (K=512) -> `quant_moe_rot256_fast2_bf16`    (L149)

const std = @import("std");
const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;

// ── Single-owner Quant/Rot geometry constants ──
pub const FWHT_BLOCK: u32 = 256;
pub const ROT_NSG: u32 = 4;
pub const ROT_TG_THREADS: u32 = ROT_NSG * 32; // 128
pub const QUANT_NSG: u32 = 8;
pub const QUANT_TG_THREADS: u32 = QUANT_NSG * 32; // 256
pub const QUANT_GENERIC_NSG: u32 = 4;
pub const QUANT_GENERIC_TG_THREADS: u32 = QUANT_GENERIC_NSG * 32; // 128
pub const QUANT_SMALLM_TG_THREADS: u32 = 32; // 1 SG
pub const QUANT_FAST_RPT: u32 = 8;
pub const QUANT_FAST_MIN_M: u32 = 2048;
pub const MOE_ROT_QUANT_RPS: u32 = 8;
pub const MOE_ROT_QUANT_TG_ROWS: u32 = QUANT_NSG * MOE_ROT_QUANT_RPS; // 64
pub const MOE_ROT_QUANT_MIN_M: u32 = 8192;
pub const FLOOR_S: f32 = 1e-20;
pub const CONVERT_NSG: u32 = 8;
pub const CONVERT_TG_THREADS: u32 = CONVERT_NSG * 32; // 256
pub const CONVERT_ROW_SMEM_BYTES: u32 = 32; // sg_max[8] only (rotates stay in registers for K <= 4096)
pub const CONVERT_MAX_K: u32 = 65_536;

comptime {
    if (FWHT_BLOCK != 256) @compileError("turbonax_quant cores require FWHT_BLOCK == 256");
    if (ROT_TG_THREADS != 128 or QUANT_TG_THREADS != 256 or QUANT_SMALLM_TG_THREADS != 32) {
        @compileError("turbonax_quant threadgroup sizes must match Metal cores");
    }
    if (QUANT_FAST_RPT != 8 or MOE_ROT_QUANT_RPS != 8 or MOE_ROT_QUANT_TG_ROWS != 64) {
        @compileError("turbonax_quant rows-per-threadgroup constants must match Metal cores");
    }
}

pub const GraphEntry = struct {
    graph: tree.Graph,
    unserved_math_mode: ?[]const u8 = null,
};

const ALL_DTYPES = [_]c.DType{ .float32, .float16, .bfloat16, .int8, .uint8, .uint32 };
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
const VT_F16: c.ValueType = .{ .dtype = .float16 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_I8: c.ValueType = .{ .dtype = .int8 };
const VT_U8: c.ValueType = .{ .dtype = .uint8 };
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
    .row_len = true,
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
    return .{
        .name = name,
        .spec = .scalar_u32,
        .required = true,
    };
}

fn scalarF32(comptime name: []const u8) c.OperandDecl {
    return .{
        .name = name,
        .spec = .scalar_f32,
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

pub const QuantParams = params.HostParamsType(graph_quant_hint8_rot_bf16.single);

pub const QuantRotGenericParams = params.HostParamsType(graph_quant_hint8_rot_generic_bf16.single);

pub const QuantB256GenericParams = params.HostParamsType(graph_quant_b256_generic_bf16.single);

pub const ConvertParams = params.HostParamsType(graph_quant_convert_nvfp4_block_h256.single);

const TILES_QUANT = [_]c.TileShape{.{ .m = 1, .n = FWHT_BLOCK, .k = FWHT_BLOCK }};

fn makeMapSlots(comptime store_out_vt: c.ValueType) tree.MapSlotContracts {
    return .{
        .in = .{
            .accepted_granularity = .row_segment,
            .accepted_tiles = &TILES_QUANT,
            .accepted_type_pairs = &.{ .{ .in = VT_BF16, .out = VT_F32 }, .{ .in = VT_F32, .out = VT_F32 } },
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

// ── Composed KGDAG Hook Nodes ──

fn makeFwhtFixedKNode(comptime id: []const u8, comptime cpp_symbol: []const u8) tree.KernelNode {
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
            .block_k = FWHT_BLOCK,
            .cpp_symbol = cpp_symbol,
            .cpp_header = "quant/quant_h256_hooks.qkh.hpp",
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

fn makeLoaderFixedKNode(comptime id: []const u8, comptime fwht_node: *const tree.KernelNode) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_QUANT,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{roBuf("x", VT_BF16)},
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = FWHT_BLOCK,
            .cpp_symbol = "QuantBf16Vec8Loader",
            .cpp_header = "quant/quant_h256_hooks.qkh.hpp",
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        fwht_node,
    );
}

pub const node_fwht256_k512 = makeFwhtFixedKNode("quant_fwht256_k512_hook", "QuantFwht256K512Hook");
pub const node_fwht256_k1024 = makeFwhtFixedKNode("quant_fwht256_k1024_hook", "QuantFwht256K1024Hook");
pub const node_fwht256_k2048 = makeFwhtFixedKNode("quant_fwht256_k2048_hook", "QuantFwht256K2048Hook");
pub const node_fwht256_runtime_k = makeFwhtFixedKNode("quant_fwht256_runtime_k_hook", "QuantFwht256RuntimeKHook");

pub const node_in_bf16_k512 = makeLoaderFixedKNode("quant_bf16_vec8_k512_loader", &node_fwht256_k512);
pub const node_in_bf16_k1024 = makeLoaderFixedKNode("quant_bf16_vec8_k1024_loader", &node_fwht256_k1024);
pub const node_in_bf16_k2048 = makeLoaderFixedKNode("quant_bf16_vec8_k2048_loader", &node_fwht256_k2048);
pub const node_in_bf16_runtime_k = makeLoaderFixedKNode("quant_bf16_vec8_runtime_k_loader", &node_fwht256_runtime_k);

fn makeRotOutStoreNode(comptime id: []const u8, comptime cpp_symbol: []const u8, comptime out_vt: c.ValueType) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_QUANT,
            .type_pairs = &.{.{ .in = VT_F32, .out = out_vt }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{woBuf("x_rot", out_vt)},
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = FWHT_BLOCK,
            .cpp_symbol = cpp_symbol,
            .cpp_header = "quant/quant_h256_hooks.qkh.hpp",
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

fn makeQuantStoreNode(comptime id: []const u8, comptime cpp_symbol: []const u8) tree.KernelNode {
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
            .operands = &.{ woBuf("q", VT_I8), woBuf("s", VT_F32) },
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = FWHT_BLOCK,
            .cpp_symbol = cpp_symbol,
            .cpp_header = "quant/quant_h256_hooks.qkh.hpp",
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

pub const node_store_rot_bf16 = makeRotOutStoreNode("rot_out_bf16_store", "RotOutBf16Store", VT_BF16);
pub const node_store_rot_f16 = makeRotOutStoreNode("rot_out_f16_store", "RotOutF16Store", VT_F16);
pub const node_store_rot_f32 = makeRotOutStoreNode("rot_out_f32_store", "RotOutF32Store", VT_F32);
pub const node_store_quant_bm = makeQuantStoreNode("quant_block_major_store", "QuantBlockMajorStore");
pub const node_store_quant_rm = makeQuantStoreNode("quant_row_major_store", "QuantRowMajorStore");

fn makeQuantGraphWithOperandsAndFnConsts(
    comptime id: []const u8,
    comptime cpp_symbol: []const u8,
    comptime cpp_header: []const u8,
    comptime in_node: *const tree.KernelNode,
    comptime store_node: *const tree.KernelNode,
    comptime store_vt: c.ValueType,
    comptime core_operands: []const c.OperandDecl,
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
                    .granularity = .row_segment,
                    .supported_tiles = &TILES_QUANT,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = core_operands,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = FWHT_BLOCK,
                    .cpp_symbol = cpp_symbol,
                    .cpp_header = cpp_header,
                },
                ROOT_OPERAND_CONSTRAINTS,
                0,
                refStub(id),
                METAL_ONLY_BACKEND,
                .{ .in = in_node, .store = store_node },
                makeMapSlots(store_vt),
            ).withFnConstParams(fn_const_params),
        },
    };
}

fn makeQuantGraphWithOperands(
    comptime id: []const u8,
    comptime cpp_symbol: []const u8,
    comptime cpp_header: []const u8,
    comptime in_node: *const tree.KernelNode,
    comptime store_node: *const tree.KernelNode,
    comptime store_vt: c.ValueType,
    comptime core_operands: []const c.OperandDecl,
) tree.Graph {
    return makeQuantGraphWithOperandsAndFnConsts(id, cpp_symbol, cpp_header, in_node, store_node, store_vt, core_operands, &.{});
}

fn makeQuantGraph(
    comptime id: []const u8,
    comptime cpp_symbol: []const u8,
    comptime cpp_header: []const u8,
    comptime in_node: *const tree.KernelNode,
    comptime store_node: *const tree.KernelNode,
    comptime store_vt: c.ValueType,
) tree.Graph {
    return makeQuantGraphWithOperands(
        id,
        cpp_symbol,
        cpp_header,
        in_node,
        store_node,
        store_vt,
        &.{scalarU32("m_rows")},
    );
}

// ── 8 Compile-Time-K Registered Graphs (1:1 with all 8 served rows) ──

pub const graph_quant_hint8_rot_bf16 = makeQuantGraph("quant_hint8_rot_bf16", "Hint8RotCore", "quant/hint8_rot_core.qkh.hpp", &node_in_bf16_k2048, &node_store_rot_bf16, VT_BF16);
pub const graph_quant_hint8_rot_f16 = makeQuantGraph("quant_hint8_rot_f16", "Hint8RotCore", "quant/hint8_rot_core.qkh.hpp", &node_in_bf16_k2048, &node_store_rot_f16, VT_F16);
pub const graph_quant_hint8_rot_f32 = makeQuantGraph("quant_hint8_rot_f32", "Hint8RotCore", "quant/hint8_rot_core.qkh.hpp", &node_in_bf16_k2048, &node_store_rot_f32, VT_F32);
pub const graph_quant_b256_k2048_bf16 = makeQuantGraph("quant_b256_k2048_bf16", "QuantB256R1Core", "quant/quant_b256_core.qkh.hpp", &node_in_bf16_k2048, &node_store_quant_bm, VT_I8);
pub const graph_quant_b256_k1024_bf16 = makeQuantGraph("quant_b256_k1024_bf16", "QuantB256R1Core", "quant/quant_b256_core.qkh.hpp", &node_in_bf16_k1024, &node_store_quant_bm, VT_I8);
pub const graph_quant_b256_fast_bf16 = makeQuantGraph("quant_b256_fast_bf16", "QuantB256FastCore", "quant/quant_b256_core.qkh.hpp", &node_in_bf16_k2048, &node_store_quant_bm, VT_I8);
pub const graph_quant_smallm_b256_bf16 = makeQuantGraph("quant_smallm_b256_bf16", "QuantSmallMB256Core", "quant/quant_b256_core.qkh.hpp", &node_in_bf16_k2048, &node_store_quant_rm, VT_I8);
pub const graph_quant_moe_rot256_fast2_bf16 = makeQuantGraph("quant_moe_rot256_fast2_bf16", "QuantMoeRot256Fast2Core", "quant/quant_b256_core.qkh.hpp", &node_in_bf16_k512, &node_store_quant_bm, VT_I8);

// ── 4 Runtime-K Generic Graphs (arbitrary K >= 256, K % 256 == 0) ──
// Specialize model-fixed `k_dim` via Metal function constants (M5 Ultra Tier-2 proof: 7-15% faster
// across K=4096 and K=512 at M=1 and M=8); token count `m_rows` stays runtime.

const GENERIC_K_FN_CONSTS = [_][]const u8{"k_dim"};

pub const graph_quant_hint8_rot_generic_bf16 = makeQuantGraphWithOperandsAndFnConsts("quant_hint8_rot_generic_bf16", "Hint8RotCore", "quant/hint8_rot_core.qkh.hpp", &node_in_bf16_runtime_k, &node_store_rot_bf16, VT_BF16, &.{ scalarU32("m_rows"), scalarU32("k_dim") }, &GENERIC_K_FN_CONSTS);
pub const graph_quant_hint8_rot_generic_f16 = makeQuantGraphWithOperandsAndFnConsts("quant_hint8_rot_generic_f16", "Hint8RotCore", "quant/hint8_rot_core.qkh.hpp", &node_in_bf16_runtime_k, &node_store_rot_f16, VT_F16, &.{ scalarU32("m_rows"), scalarU32("k_dim") }, &GENERIC_K_FN_CONSTS);
pub const graph_quant_hint8_rot_generic_f32 = makeQuantGraphWithOperandsAndFnConsts("quant_hint8_rot_generic_f32", "Hint8RotCore", "quant/hint8_rot_core.qkh.hpp", &node_in_bf16_runtime_k, &node_store_rot_f32, VT_F32, &.{ scalarU32("m_rows"), scalarU32("k_dim") }, &GENERIC_K_FN_CONSTS);
pub const graph_quant_b256_generic_bf16 = makeQuantGraphWithOperandsAndFnConsts("quant_b256_generic_bf16", "QuantB256GenericCore", "quant/quant_b256_core.qkh.hpp", &node_in_bf16_runtime_k, &node_store_quant_bm, VT_I8, &.{ scalarU32("m_rows"), scalarU32("k_dim"), scalarF32("floor_s") }, &GENERIC_K_FN_CONSTS);

// ── 24 Retrofit HINT8 Weight Converter Graphs (`Hint8ConvertBlockCore` & `Hint8ConvertRowCore`) ──

fn makeConvertMapSlots() tree.MapSlotContracts {
    return .{
        .in = .{
            .accepted_granularity = .row_segment,
            .accepted_tiles = &TILES_QUANT,
            .accepted_type_pairs = &.{.{ .in = VT_U32, .out = VT_F32 }},
            .accepted_width_ratio = RATIO_1_1,
            .accepted_transforms = c.TransformSet.only_none,
            .available_context = FULL_CONTEXT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .supports_load_before_prologue = false,
        },
        .store = .{
            .accepted_granularity = .row_segment,
            .accepted_tiles = &TILES_QUANT,
            .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_I8 }},
            .accepted_width_ratio = RATIO_1_1,
            .accepted_transforms = c.TransformSet.only_none,
            .available_context = FULL_CONTEXT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .supports_load_before_prologue = false,
        },
    };
}

fn makeConvertLoaderNode(
    comptime id: []const u8,
    comptime cpp_symbol: []const u8,
    comptime operands: []const c.OperandDecl,
) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_QUANT,
            .type_pairs = &.{.{ .in = VT_U32, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = operands,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = FWHT_BLOCK,
            .cpp_symbol = cpp_symbol,
            .cpp_header = "quant/hint8_convert_core.qkh.hpp",
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

fn makeConvertStoreNode(comptime id: []const u8, comptime cpp_symbol: []const u8) tree.KernelNode {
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
            .operands = &.{ woBuf("q", VT_I8), woBuf("s", VT_F32) },
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = FWHT_BLOCK,
            .cpp_symbol = cpp_symbol,
            .cpp_header = "quant/hint8_convert_core.qkh.hpp",
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

const OPS_CONVERT_U8 = [_]c.OperandDecl{ roBuf("w", VT_U32), roBuf("sc", VT_U8) };
const OPS_CONVERT_A8_BF16 = [_]c.OperandDecl{ roBuf("w", VT_U32), roBuf("sc", VT_BF16), roBuf("bi", VT_BF16) };
const OPS_CONVERT_A8_F16 = [_]c.OperandDecl{ roBuf("w", VT_U32), roBuf("sc", VT_F16), roBuf("bi", VT_F16) };

pub const node_conv_nvfp4_h64 = makeConvertLoaderNode("convert_nvfp4_h64_loader", "ConvertNvfp4H64Loader", &OPS_CONVERT_U8);
pub const node_conv_nvfp4_h128 = makeConvertLoaderNode("convert_nvfp4_h128_loader", "ConvertNvfp4H128Loader", &OPS_CONVERT_U8);
pub const node_conv_nvfp4_h256 = makeConvertLoaderNode("convert_nvfp4_h256_loader", "ConvertNvfp4H256Loader", &OPS_CONVERT_U8);
pub const node_conv_mxfp8_h64 = makeConvertLoaderNode("convert_mxfp8_h64_loader", "ConvertMxfp8H64Loader", &OPS_CONVERT_U8);
pub const node_conv_mxfp8_h128 = makeConvertLoaderNode("convert_mxfp8_h128_loader", "ConvertMxfp8H128Loader", &OPS_CONVERT_U8);
pub const node_conv_mxfp8_h256 = makeConvertLoaderNode("convert_mxfp8_h256_loader", "ConvertMxfp8H256Loader", &OPS_CONVERT_U8);
pub const node_conv_a8_bf16_h64 = makeConvertLoaderNode("convert_a8_bf16_h64_loader", "ConvertAffine8Bf16H64Loader", &OPS_CONVERT_A8_BF16);
pub const node_conv_a8_bf16_h128 = makeConvertLoaderNode("convert_a8_bf16_h128_loader", "ConvertAffine8Bf16H128Loader", &OPS_CONVERT_A8_BF16);
pub const node_conv_a8_bf16_h256 = makeConvertLoaderNode("convert_a8_bf16_h256_loader", "ConvertAffine8Bf16H256Loader", &OPS_CONVERT_A8_BF16);
pub const node_conv_a8_f16_h64 = makeConvertLoaderNode("convert_a8_f16_h64_loader", "ConvertAffine8F16H64Loader", &OPS_CONVERT_A8_F16);
pub const node_conv_a8_f16_h128 = makeConvertLoaderNode("convert_a8_f16_h128_loader", "ConvertAffine8F16H128Loader", &OPS_CONVERT_A8_F16);
pub const node_conv_a8_f16_h256 = makeConvertLoaderNode("convert_a8_f16_h256_loader", "ConvertAffine8F16H256Loader", &OPS_CONVERT_A8_F16);

pub const node_store_convert_block = makeConvertStoreNode("convert_block_store", "ConvertBlockStore");
pub const node_store_convert_row = makeConvertStoreNode("convert_row_store", "ConvertRowStore");

fn makeConvertGraph(
    comptime id: []const u8,
    comptime cpp_symbol: []const u8,
    comptime smem_bytes: u32,
    comptime in_node: *const tree.KernelNode,
    comptime store_node: *const tree.KernelNode,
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
                    .operands = &.{
                        scalarU32("n_rows"),
                        scalarU32("k_dim"),
                        scalarU32("g_mul"),
                        scalarU32("n_groups"),
                        scalarU32("has_bias"),
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = FWHT_BLOCK,
                    .cpp_symbol = cpp_symbol,
                    .cpp_header = "quant/hint8_convert_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                smem_bytes,
                refStub(id),
                METAL_ONLY_BACKEND,
                .{ .in = in_node, .store = store_node },
                makeConvertMapSlots(),
            ),
        },
    };
}

pub const graph_quant_convert_nvfp4_block_h64 = makeConvertGraph("quant_convert_nvfp4_block_h64", "Hint8ConvertBlockCore", 0, &node_conv_nvfp4_h64, &node_store_convert_block);
pub const graph_quant_convert_nvfp4_block_h128 = makeConvertGraph("quant_convert_nvfp4_block_h128", "Hint8ConvertBlockCore", 0, &node_conv_nvfp4_h128, &node_store_convert_block);
pub const graph_quant_convert_nvfp4_block_h256 = makeConvertGraph("quant_convert_nvfp4_block_h256", "Hint8ConvertBlockCore", 0, &node_conv_nvfp4_h256, &node_store_convert_block);
pub const graph_quant_convert_nvfp4_row_h64 = makeConvertGraph("quant_convert_nvfp4_row_h64", "Hint8ConvertRowCore", CONVERT_ROW_SMEM_BYTES, &node_conv_nvfp4_h64, &node_store_convert_row);
pub const graph_quant_convert_nvfp4_row_h128 = makeConvertGraph("quant_convert_nvfp4_row_h128", "Hint8ConvertRowCore", CONVERT_ROW_SMEM_BYTES, &node_conv_nvfp4_h128, &node_store_convert_row);
pub const graph_quant_convert_nvfp4_row_h256 = makeConvertGraph("quant_convert_nvfp4_row_h256", "Hint8ConvertRowCore", CONVERT_ROW_SMEM_BYTES, &node_conv_nvfp4_h256, &node_store_convert_row);

pub const graph_quant_convert_mxfp8_block_h64 = makeConvertGraph("quant_convert_mxfp8_block_h64", "Hint8ConvertBlockCore", 0, &node_conv_mxfp8_h64, &node_store_convert_block);
pub const graph_quant_convert_mxfp8_block_h128 = makeConvertGraph("quant_convert_mxfp8_block_h128", "Hint8ConvertBlockCore", 0, &node_conv_mxfp8_h128, &node_store_convert_block);
pub const graph_quant_convert_mxfp8_block_h256 = makeConvertGraph("quant_convert_mxfp8_block_h256", "Hint8ConvertBlockCore", 0, &node_conv_mxfp8_h256, &node_store_convert_block);
pub const graph_quant_convert_mxfp8_row_h64 = makeConvertGraph("quant_convert_mxfp8_row_h64", "Hint8ConvertRowCore", CONVERT_ROW_SMEM_BYTES, &node_conv_mxfp8_h64, &node_store_convert_row);
pub const graph_quant_convert_mxfp8_row_h128 = makeConvertGraph("quant_convert_mxfp8_row_h128", "Hint8ConvertRowCore", CONVERT_ROW_SMEM_BYTES, &node_conv_mxfp8_h128, &node_store_convert_row);
pub const graph_quant_convert_mxfp8_row_h256 = makeConvertGraph("quant_convert_mxfp8_row_h256", "Hint8ConvertRowCore", CONVERT_ROW_SMEM_BYTES, &node_conv_mxfp8_h256, &node_store_convert_row);

pub const graph_quant_convert_affine8_bf16_block_h64 = makeConvertGraph("quant_convert_affine8_bf16_block_h64", "Hint8ConvertBlockCore", 0, &node_conv_a8_bf16_h64, &node_store_convert_block);
pub const graph_quant_convert_affine8_bf16_block_h128 = makeConvertGraph("quant_convert_affine8_bf16_block_h128", "Hint8ConvertBlockCore", 0, &node_conv_a8_bf16_h128, &node_store_convert_block);
pub const graph_quant_convert_affine8_bf16_block_h256 = makeConvertGraph("quant_convert_affine8_bf16_block_h256", "Hint8ConvertBlockCore", 0, &node_conv_a8_bf16_h256, &node_store_convert_block);
pub const graph_quant_convert_affine8_bf16_row_h64 = makeConvertGraph("quant_convert_affine8_bf16_row_h64", "Hint8ConvertRowCore", CONVERT_ROW_SMEM_BYTES, &node_conv_a8_bf16_h64, &node_store_convert_row);
pub const graph_quant_convert_affine8_bf16_row_h128 = makeConvertGraph("quant_convert_affine8_bf16_row_h128", "Hint8ConvertRowCore", CONVERT_ROW_SMEM_BYTES, &node_conv_a8_bf16_h128, &node_store_convert_row);
pub const graph_quant_convert_affine8_bf16_row_h256 = makeConvertGraph("quant_convert_affine8_bf16_row_h256", "Hint8ConvertRowCore", CONVERT_ROW_SMEM_BYTES, &node_conv_a8_bf16_h256, &node_store_convert_row);

pub const graph_quant_convert_affine8_f16_block_h64 = makeConvertGraph("quant_convert_affine8_f16_block_h64", "Hint8ConvertBlockCore", 0, &node_conv_a8_f16_h64, &node_store_convert_block);
pub const graph_quant_convert_affine8_f16_block_h128 = makeConvertGraph("quant_convert_affine8_f16_block_h128", "Hint8ConvertBlockCore", 0, &node_conv_a8_f16_h128, &node_store_convert_block);
pub const graph_quant_convert_affine8_f16_block_h256 = makeConvertGraph("quant_convert_affine8_f16_block_h256", "Hint8ConvertBlockCore", 0, &node_conv_a8_f16_h256, &node_store_convert_block);
pub const graph_quant_convert_affine8_f16_row_h64 = makeConvertGraph("quant_convert_affine8_f16_row_h64", "Hint8ConvertRowCore", CONVERT_ROW_SMEM_BYTES, &node_conv_a8_f16_h64, &node_store_convert_row);
pub const graph_quant_convert_affine8_f16_row_h128 = makeConvertGraph("quant_convert_affine8_f16_row_h128", "Hint8ConvertRowCore", CONVERT_ROW_SMEM_BYTES, &node_conv_a8_f16_h128, &node_store_convert_row);
pub const graph_quant_convert_affine8_f16_row_h256 = makeConvertGraph("quant_convert_affine8_f16_row_h256", "Hint8ConvertRowCore", CONVERT_ROW_SMEM_BYTES, &node_conv_a8_f16_h256, &node_store_convert_row);

pub const f3 = @import("f3_graphs.zig");

const BASE_GRAPHS = [_]GraphEntry{
    .{ .graph = graph_quant_hint8_rot_bf16 },
    .{ .graph = graph_quant_hint8_rot_f16 },
    .{ .graph = graph_quant_hint8_rot_f32 },
    .{ .graph = graph_quant_b256_k2048_bf16 },
    .{ .graph = graph_quant_b256_k1024_bf16 },
    .{ .graph = graph_quant_b256_fast_bf16 },
    .{ .graph = graph_quant_smallm_b256_bf16 },
    .{ .graph = graph_quant_moe_rot256_fast2_bf16 },
    .{ .graph = graph_quant_hint8_rot_generic_bf16 },
    .{ .graph = graph_quant_hint8_rot_generic_f16 },
    .{ .graph = graph_quant_hint8_rot_generic_f32 },
    .{ .graph = graph_quant_b256_generic_bf16, .unserved_math_mode = "fast" },
    .{ .graph = graph_quant_convert_nvfp4_block_h64 },
    .{ .graph = graph_quant_convert_nvfp4_block_h128 },
    .{ .graph = graph_quant_convert_nvfp4_block_h256 },
    .{ .graph = graph_quant_convert_nvfp4_row_h64 },
    .{ .graph = graph_quant_convert_nvfp4_row_h128 },
    .{ .graph = graph_quant_convert_nvfp4_row_h256 },
    .{ .graph = graph_quant_convert_mxfp8_block_h64 },
    .{ .graph = graph_quant_convert_mxfp8_block_h128 },
    .{ .graph = graph_quant_convert_mxfp8_block_h256 },
    .{ .graph = graph_quant_convert_mxfp8_row_h64 },
    .{ .graph = graph_quant_convert_mxfp8_row_h128 },
    .{ .graph = graph_quant_convert_mxfp8_row_h256 },
    .{ .graph = graph_quant_convert_affine8_bf16_block_h64 },
    .{ .graph = graph_quant_convert_affine8_bf16_block_h128 },
    .{ .graph = graph_quant_convert_affine8_bf16_block_h256 },
    .{ .graph = graph_quant_convert_affine8_bf16_row_h64 },
    .{ .graph = graph_quant_convert_affine8_bf16_row_h128 },
    .{ .graph = graph_quant_convert_affine8_bf16_row_h256 },
    .{ .graph = graph_quant_convert_affine8_f16_block_h64 },
    .{ .graph = graph_quant_convert_affine8_f16_block_h128 },
    .{ .graph = graph_quant_convert_affine8_f16_block_h256 },
    .{ .graph = graph_quant_convert_affine8_f16_row_h64 },
    .{ .graph = graph_quant_convert_affine8_f16_row_h128 },
    .{ .graph = graph_quant_convert_affine8_f16_row_h256 },
};

pub const GRAPHS = BASE_GRAPHS ++ f3.F3_GRAPHS;

test "quant/graphs: all 65 graphs validate comptime ABI layout" {
    @setEvalBranchQuota(200_000);
    try std.testing.expectEqual(@as(usize, 65), GRAPHS.len);
    inline for (GRAPHS) |entry| {
        const root = entry.graph.single;
        const abi = comptime params.deriveRootAbiLayout(root, .metal);
        try std.testing.expect(abi.params_buffer_index >= 2);
        const rid = root.id();
        const expected_sz: usize = if (std.mem.startsWith(u8, rid, "quant_hint8_rot_generic_") or
            std.mem.startsWith(u8, rid, "quant_hint8_rot_h64_") or
            std.mem.startsWith(u8, rid, "quant_hint8_rot_h256_") or
            std.mem.startsWith(u8, rid, "quant_smallm_b256_generic_") or
            std.mem.startsWith(u8, rid, "quant_smallm_rf_") or
            std.mem.startsWith(u8, rid, "quant_b256_r1_") or
            std.mem.startsWith(u8, rid, "quant_b256_fast_gen_") or
            std.mem.startsWith(u8, rid, "quant_b256_fast_rot_") or
            std.mem.startsWith(u8, rid, "quant_r0_b256_") or
            std.mem.startsWith(u8, rid, "quant_rf_"))
            @sizeOf(QuantRotGenericParams)
        else if (std.mem.eql(u8, rid, "quant_b256_generic_bf16"))
            @sizeOf(QuantB256GenericParams)
        else if (std.mem.startsWith(u8, rid, "quant_convert_"))
            @sizeOf(ConvertParams)
        else
            @sizeOf(QuantParams);
        try std.testing.expectEqual(expected_sz, abi.params_size);
    }
}
