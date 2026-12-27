// SPDX-License-Identifier: Apache-2.0
//! Option-B caller-backed F3 (`quant`) KGDAG graphs (`turbonax_quant`).
//!
//! Every graph below has a named caller across served Qwen4 (`qwen4_hint8`),
//! DeepSeek (`ds41_hint8`), or Inkling 2 (`inkling2_hint8`), and instantiates
//! one of the 4 single-body cores (`QuantB256R1Core`, `QuantB256FastCore`,
//! `QuantSmallMB256Core`, `QuantRowRfCore`, `Hint8RotCore`) with `k_dim`
//! specialized via `fn_const_params`:
//!   1. Small-M (`quantizeActSmallM`, bf16 only, H=256):
//!      - `quant_smallm_b256_generic_bf16` (B256F runtime-K, `qwen4_hint8`)
//!      - `quant_smallm_rf_bf16`           (RF single-pass, `inkling2_hint8`)
//!   2. General B=256 (`w8a8_quant` B=256, reusing `QuantB256R1Core` & `QuantB256FastCore`;
//!      `H=256, bf16, fast_mode=0, no-rot` routes to existing `quant_b256_generic_bf16`):
//!      - `quant_b256_r1_gen_f32`, `quant_b256_fast_gen_{bf16,f32}`
//!      - `quant_b256_r1_rot_bf16_{bf16,f32}`, `quant_b256_fast_rot_bf16_{bf16,f32}`
//!      - `quant_r0_b256_r1_{bf16,f32}`
//!   3. General B=0 (`w8a8_quant` B=0, single-pass 0-alloca `QuantRowRfCore`):
//!      - `quant_rf_h256_{bf16,f32}`, `quant_rf_h256_rot_bf16_{bf16,f32}`
//!      - `quant_rf_h64_f32`
//!      - `quant_rf_r0_{bf16,f32}_rr8` (`qwen4_hint8` `matmulWithPreRotatedNax2d`, `K % 256 == 0`)
//!   4. STEP 1 Rotate (`hint8_gemv` STEP 1):
//!      - `quant_hint8_rot_h64_{bf16,f16,f32}`, `quant_hint8_rot_h64_{f16_f16,f32_f32}` (Inkling 2 `rotateHint8Arr`)
//!      - `quant_hint8_rot_h256_{f16,f32}_{bf16,f16,f32}` (Qwen4 `ActCache` / `hint8_moe` + Inkling 2)

const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;
const graphs = @import("graphs.zig");

pub const ROW_RF_SMEM_BYTES: u32 = 32; // red[8] floats
pub const SMALLM_RF_SMEM_BYTES: u32 = 64; // red[16] floats
pub const F3_MAX_K: u32 = 16_384;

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
const K_DIM_FN_CONSTS = [_][]const u8{"k_dim"};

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

fn makeMapSlots(comptime store_out_vt: c.ValueType) tree.MapSlotContracts {
    return .{
        .in = .{
            .accepted_granularity = .row_segment,
            .accepted_tiles = &TILES_QUANT,
            .accepted_type_pairs = &.{ .{ .in = VT_BF16, .out = VT_F32 }, .{ .in = VT_F16, .out = VT_F32 }, .{ .in = VT_F32, .out = VT_F32 } },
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

fn makeRotHookNode(comptime id: []const u8, comptime cpp_symbol: []const u8) tree.KernelNode {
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
    comptime rot_node: *const tree.KernelNode,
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
        rot_node,
    );
}

fn makeQuantStoreNode(
    comptime id: []const u8,
    comptime cpp_symbol: []const u8,
    comptime rot_out_vt: ?c.ValueType,
) tree.KernelNode {
    const ops: []const c.OperandDecl = if (rot_out_vt) |rvt|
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

fn makeF3Graph(
    comptime id: []const u8,
    comptime cpp_symbol: []const u8,
    comptime cpp_header: []const u8,
    comptime smem_bytes: u32,
    comptime in_node: *const tree.KernelNode,
    comptime store_node: *const tree.KernelNode,
    comptime store_vt: c.ValueType,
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
                    .operands = &.{ scalarU32("m_rows"), scalarU32("k_dim") },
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
                makeMapSlots(store_vt),
            ).withFnConstParams(&K_DIM_FN_CONSTS),
        },
    };
}

// ── Rotation Hooks ──
pub const node_fwht256_lut_runtime_k = makeRotHookNode("quant_fwht256_lut_runtime_k_hook", "QuantFwht256LutRuntimeKHook");
pub const node_fwht64_runtime_k = makeRotHookNode("quant_fwht64_runtime_k_hook", "QuantFwht64RuntimeKHook");
pub const node_id_rr8_runtime_k = makeRotHookNode("quant_id_rr8_runtime_k_hook", "QuantIdentityRuntimeKHook");

// ── Loader Chains ──
pub const node_in_bf16_fwht256_lut_rt = makeLoaderNode("quant_bf16_vec8_fwht256_lut_rt_loader", "QuantBf16Vec8Loader", VT_BF16, &node_fwht256_lut_runtime_k);
pub const node_in_f16_fwht256_rt = makeLoaderNode("quant_f16_vec8_fwht256_rt_loader", "QuantF16Vec8Loader", VT_F16, &node_fwht256_lut_runtime_k);
pub const node_in_f32_fwht256_rt = makeLoaderNode("quant_f32_vec8_fwht256_rt_loader", "QuantF32Vec8Loader", VT_F32, &node_fwht256_lut_runtime_k);
pub const node_in_bf16_id_rr8_rt = makeLoaderNode("quant_bf16_vec8_id_rt_loader", "QuantBf16Vec8Loader", VT_BF16, &node_id_rr8_runtime_k);
pub const node_in_f32_id_rr8_rt = makeLoaderNode("quant_f32_vec8_id_rt_loader", "QuantF32Vec8Loader", VT_F32, &node_id_rr8_runtime_k);
pub const node_in_bf16_fwht64_rt = makeLoaderNode("quant_bf16_vec2_fwht64_rt_loader", "QuantBf16Vec2Loader", VT_BF16, &node_fwht64_runtime_k);
pub const node_in_f16_fwht64_rt = makeLoaderNode("quant_f16_vec2_fwht64_rt_loader", "QuantF16Vec2Loader", VT_F16, &node_fwht64_runtime_k);
pub const node_in_f32_fwht64_rt = makeLoaderNode("quant_f32_vec2_fwht64_rt_loader", "QuantF32Vec2Loader", VT_F32, &node_fwht64_runtime_k);

// ── Store Nodes ──
pub const node_store_bm_rot_bf16 = makeQuantStoreNode("quant_bm_rot_bf16_store", "QuantBlockMajorRotBf16Store", VT_BF16);
pub const node_store_bm_rot_f32 = makeQuantStoreNode("quant_bm_rot_f32_store", "QuantBlockMajorRotF32Store", VT_F32);
pub const node_store_row_rf = makeQuantStoreNode("quant_row_rf_store", "QuantRowRfStore", null);
pub const node_store_row_rf_rot_bf16 = makeQuantStoreNode("quant_row_rf_rot_bf16_store", "QuantRowRfRotBf16Store", VT_BF16);
pub const node_store_row_rf_rot_f32 = makeQuantStoreNode("quant_row_rf_rot_f32_store", "QuantRowRfRotF32Store", VT_F32);
pub const node_store_smallm_rf = makeQuantStoreNode("quant_smallm_rf_store", "QuantSmallMRfStore", null);

pub const F3QuantParams = params.HostParamsType(graph_quant_smallm_b256_generic_bf16.single);

// ── 1. Small-M (2 graphs) ──
pub const graph_quant_smallm_b256_generic_bf16 = makeF3Graph("quant_smallm_b256_generic_bf16", "QuantSmallMB256Core", "quant/quant_b256_core.qkh.hpp", 0, &node_in_bf16_fwht256_lut_rt, &graphs.node_store_quant_rm, VT_I8);
pub const graph_quant_smallm_rf_bf16 = makeF3Graph("quant_smallm_rf_bf16", "QuantRowRfCore", "quant/quant_b256_core.qkh.hpp", SMALLM_RF_SMEM_BYTES, &node_in_bf16_fwht256_lut_rt, &node_store_smallm_rf, VT_I8);

// ── 2. General B=256 (9 graphs; H=256 bf16 fast_mode=0 routes to existing `quant_b256_generic_bf16`) ──
pub const graph_quant_b256_r1_gen_f32 = makeF3Graph("quant_b256_r1_gen_f32", "QuantB256R1Core", "quant/quant_b256_core.qkh.hpp", 0, &node_in_f32_fwht256_rt, &graphs.node_store_quant_bm, VT_I8);
pub const graph_quant_b256_fast_gen_bf16 = makeF3Graph("quant_b256_fast_gen_bf16", "QuantB256FastCore", "quant/quant_b256_core.qkh.hpp", 0, &node_in_bf16_fwht256_lut_rt, &graphs.node_store_quant_bm, VT_I8);
pub const graph_quant_b256_fast_gen_f32 = makeF3Graph("quant_b256_fast_gen_f32", "QuantB256FastCore", "quant/quant_b256_core.qkh.hpp", 0, &node_in_f32_fwht256_rt, &graphs.node_store_quant_bm, VT_I8);
pub const graph_quant_b256_r1_rot_bf16_bf16 = makeF3Graph("quant_b256_r1_rot_bf16_bf16", "QuantB256R1Core", "quant/quant_b256_core.qkh.hpp", 0, &node_in_bf16_fwht256_lut_rt, &node_store_bm_rot_bf16, VT_I8);
pub const graph_quant_b256_r1_rot_bf16_f32 = makeF3Graph("quant_b256_r1_rot_bf16_f32", "QuantB256R1Core", "quant/quant_b256_core.qkh.hpp", 0, &node_in_bf16_fwht256_lut_rt, &node_store_bm_rot_f32, VT_I8);
pub const graph_quant_b256_fast_rot_bf16_bf16 = makeF3Graph("quant_b256_fast_rot_bf16_bf16", "QuantB256FastCore", "quant/quant_b256_core.qkh.hpp", 0, &node_in_bf16_fwht256_lut_rt, &node_store_bm_rot_bf16, VT_I8);
pub const graph_quant_b256_fast_rot_bf16_f32 = makeF3Graph("quant_b256_fast_rot_bf16_f32", "QuantB256FastCore", "quant/quant_b256_core.qkh.hpp", 0, &node_in_bf16_fwht256_lut_rt, &node_store_bm_rot_f32, VT_I8);
pub const graph_quant_r0_b256_r1_bf16 = makeF3Graph("quant_r0_b256_r1_bf16", "QuantB256R1Core", "quant/quant_b256_core.qkh.hpp", 0, &node_in_bf16_id_rr8_rt, &graphs.node_store_quant_bm, VT_I8);
pub const graph_quant_r0_b256_r1_f32 = makeF3Graph("quant_r0_b256_r1_f32", "QuantB256R1Core", "quant/quant_b256_core.qkh.hpp", 0, &node_in_f32_id_rr8_rt, &graphs.node_store_quant_bm, VT_I8);

// ── 3. General B=0 Row-Scaled RF (7 graphs) ──
pub const graph_quant_rf_h256_bf16 = makeF3Graph("quant_rf_h256_bf16", "QuantRowRfCore", "quant/quant_b256_core.qkh.hpp", ROW_RF_SMEM_BYTES, &node_in_bf16_fwht256_lut_rt, &node_store_row_rf, VT_I8);
pub const graph_quant_rf_h256_f32 = makeF3Graph("quant_rf_h256_f32", "QuantRowRfCore", "quant/quant_b256_core.qkh.hpp", ROW_RF_SMEM_BYTES, &node_in_f32_fwht256_rt, &node_store_row_rf, VT_I8);
pub const graph_quant_rf_h256_rot_bf16_bf16 = makeF3Graph("quant_rf_h256_rot_bf16_bf16", "QuantRowRfCore", "quant/quant_b256_core.qkh.hpp", ROW_RF_SMEM_BYTES, &node_in_bf16_fwht256_lut_rt, &node_store_row_rf_rot_bf16, VT_I8);
pub const graph_quant_rf_h256_rot_bf16_f32 = makeF3Graph("quant_rf_h256_rot_bf16_f32", "QuantRowRfCore", "quant/quant_b256_core.qkh.hpp", ROW_RF_SMEM_BYTES, &node_in_bf16_fwht256_lut_rt, &node_store_row_rf_rot_f32, VT_I8);
pub const graph_quant_rf_h64_f32 = makeF3Graph("quant_rf_h64_f32", "QuantRowRfCore", "quant/quant_b256_core.qkh.hpp", ROW_RF_SMEM_BYTES, &node_in_f32_fwht64_rt, &node_store_row_rf, VT_I8);
pub const graph_quant_rf_r0_bf16_rr8 = makeF3Graph("quant_rf_r0_bf16_rr8", "QuantRowRfCore", "quant/quant_b256_core.qkh.hpp", ROW_RF_SMEM_BYTES, &node_in_bf16_id_rr8_rt, &node_store_row_rf, VT_I8);
pub const graph_quant_rf_r0_f32_rr8 = makeF3Graph("quant_rf_r0_f32_rr8", "QuantRowRfCore", "quant/quant_b256_core.qkh.hpp", ROW_RF_SMEM_BYTES, &node_in_f32_id_rr8_rt, &node_store_row_rf, VT_I8);

// ── 4. STEP 1 Rotate H=64 & H=256 non-bf16 inputs (11 graphs) ──
pub const graph_quant_hint8_rot_h64_bf16 = makeF3Graph("quant_hint8_rot_h64_bf16", "Hint8RotCore", "quant/hint8_rot_core.qkh.hpp", 0, &node_in_bf16_fwht64_rt, &graphs.node_store_rot_bf16, VT_BF16);
pub const graph_quant_hint8_rot_h64_f16 = makeF3Graph("quant_hint8_rot_h64_f16", "Hint8RotCore", "quant/hint8_rot_core.qkh.hpp", 0, &node_in_bf16_fwht64_rt, &graphs.node_store_rot_f16, VT_F16);
pub const graph_quant_hint8_rot_h64_f32 = makeF3Graph("quant_hint8_rot_h64_f32", "Hint8RotCore", "quant/hint8_rot_core.qkh.hpp", 0, &node_in_bf16_fwht64_rt, &graphs.node_store_rot_f32, VT_F32);
pub const graph_quant_hint8_rot_h64_f16_f16 = makeF3Graph("quant_hint8_rot_h64_f16_f16", "Hint8RotCore", "quant/hint8_rot_core.qkh.hpp", 0, &node_in_f16_fwht64_rt, &graphs.node_store_rot_f16, VT_F16);
pub const graph_quant_hint8_rot_h64_f32_f32 = makeF3Graph("quant_hint8_rot_h64_f32_f32", "Hint8RotCore", "quant/hint8_rot_core.qkh.hpp", 0, &node_in_f32_fwht64_rt, &graphs.node_store_rot_f32, VT_F32);
pub const graph_quant_hint8_rot_h256_f16_bf16 = makeF3Graph("quant_hint8_rot_h256_f16_bf16", "Hint8RotCore", "quant/hint8_rot_core.qkh.hpp", 0, &node_in_f16_fwht256_rt, &graphs.node_store_rot_bf16, VT_BF16);
pub const graph_quant_hint8_rot_h256_f16_f16 = makeF3Graph("quant_hint8_rot_h256_f16_f16", "Hint8RotCore", "quant/hint8_rot_core.qkh.hpp", 0, &node_in_f16_fwht256_rt, &graphs.node_store_rot_f16, VT_F16);
pub const graph_quant_hint8_rot_h256_f16_f32 = makeF3Graph("quant_hint8_rot_h256_f16_f32", "Hint8RotCore", "quant/hint8_rot_core.qkh.hpp", 0, &node_in_f16_fwht256_rt, &graphs.node_store_rot_f32, VT_F32);
pub const graph_quant_hint8_rot_h256_f32_bf16 = makeF3Graph("quant_hint8_rot_h256_f32_bf16", "Hint8RotCore", "quant/hint8_rot_core.qkh.hpp", 0, &node_in_f32_fwht256_rt, &graphs.node_store_rot_bf16, VT_BF16);
pub const graph_quant_hint8_rot_h256_f32_f16 = makeF3Graph("quant_hint8_rot_h256_f32_f16", "Hint8RotCore", "quant/hint8_rot_core.qkh.hpp", 0, &node_in_f32_fwht256_rt, &graphs.node_store_rot_f16, VT_F16);
pub const graph_quant_hint8_rot_h256_f32_f32 = makeF3Graph("quant_hint8_rot_h256_f32_f32", "Hint8RotCore", "quant/hint8_rot_core.qkh.hpp", 0, &node_in_f32_fwht256_rt, &graphs.node_store_rot_f32, VT_F32);

pub const F3_GRAPHS = [_]graphs.GraphEntry{
    .{ .graph = graph_quant_smallm_b256_generic_bf16 },
    .{ .graph = graph_quant_smallm_rf_bf16 },
    .{ .graph = graph_quant_b256_r1_gen_f32 },
    .{ .graph = graph_quant_b256_fast_gen_bf16 },
    .{ .graph = graph_quant_b256_fast_gen_f32 },
    .{ .graph = graph_quant_b256_r1_rot_bf16_bf16 },
    .{ .graph = graph_quant_b256_r1_rot_bf16_f32 },
    .{ .graph = graph_quant_b256_fast_rot_bf16_bf16 },
    .{ .graph = graph_quant_b256_fast_rot_bf16_f32 },
    .{ .graph = graph_quant_r0_b256_r1_bf16 },
    .{ .graph = graph_quant_r0_b256_r1_f32 },
    .{ .graph = graph_quant_rf_h256_bf16 },
    .{ .graph = graph_quant_rf_h256_f32 },
    .{ .graph = graph_quant_rf_h256_rot_bf16_bf16 },
    .{ .graph = graph_quant_rf_h256_rot_bf16_f32 },
    .{ .graph = graph_quant_rf_h64_f32 },
    .{ .graph = graph_quant_rf_r0_bf16_rr8 },
    .{ .graph = graph_quant_rf_r0_f32_rr8 },
    .{ .graph = graph_quant_hint8_rot_h64_bf16 },
    .{ .graph = graph_quant_hint8_rot_h64_f16 },
    .{ .graph = graph_quant_hint8_rot_h64_f32 },
    .{ .graph = graph_quant_hint8_rot_h64_f16_f16 },
    .{ .graph = graph_quant_hint8_rot_h64_f32_f32 },
    .{ .graph = graph_quant_hint8_rot_h256_f16_bf16 },
    .{ .graph = graph_quant_hint8_rot_h256_f16_f16 },
    .{ .graph = graph_quant_hint8_rot_h256_f16_f32 },
    .{ .graph = graph_quant_hint8_rot_h256_f32_bf16 },
    .{ .graph = graph_quant_hint8_rot_h256_f32_f16 },
    .{ .graph = graph_quant_hint8_rot_h256_f32_f32 },
};
