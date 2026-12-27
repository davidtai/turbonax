// SPDX-License-Identifier: Apache-2.0
//! Composable Hyper-Connection (HC) Metal 4.0 kernel-group DAG graphs (`turbonax_hc`).
//!
//! Single-owner geometry/shape constants and KGDAG definitions covering 29 recorded served
//! Qwen4 HC pipeline rows (101,135 / 108,282 = 93.4% of all served HC calls, including 100%
//! of single-stream prefill `m=17786` and single-stream decode/verify `m=1..8`) across 5 cores:
//!   1. `HcL1FastCore` (`HC_MODE 18`)           -> 8 graphs (`{no_write,write} x {no_inj,inj} x {row0,row1}`)
//!   2. `HcL2U2vCore` (`HC_MODE 17 U2V=3`)      -> 16 graphs (`BM=1..8 x {no_inj,inj}`)
//!   3. `HcPrefillDownCore` (`HC_MODE 15`)      -> 3 graphs (`{no_write_inj, write_inj, no_write_no_inj}`)
//!   4. `HcSiluQuantRfPartCore` (`HC_MODE 5`)   -> 2 graphs (`{inj, no_inj}`)
//!   5. `HcUpMixPrefillFromHCore` (`HC_MODE 6`) -> 2 graphs (`{bn128_swz1, bn32_swz0}`)

const std = @import("std");
const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;

// ── Single-owner HC geometry constants (re-exported to dispatchers, generator, and table) ──
pub const SUPPORTED_HC: u32 = 4;
pub const SUPPORTED_HIDDEN: u32 = 2048;
pub const SUPPORTED_K: u32 = SUPPORTED_HC * SUPPORTED_HIDDEN; // 8192
pub const SUPPORTED_N_DOWN: u32 = 256;
pub const SUPPORTED_EPS_BITS: u32 = 897988541; // 1e-6f
pub const SUPPORTED_L1_NSG: u32 = 8;
pub const SUPPORTED_L1_N_RG: u32 = SUPPORTED_N_DOWN / SUPPORTED_L1_NSG; // 32
pub const SUPPORTED_L1_TOTAL_TGS: u32 = SUPPORTED_HC * (SUPPORTED_L1_N_RG + 1); // 132
pub const SUPPORTED_L2_NSG: u32 = 8;
pub const SUPPORTED_L2_MAX_BM: u32 = 8;
pub const SUPPORTED_L2_GROUPS: u32 = SUPPORTED_HIDDEN / (SUPPORTED_L2_NSG * 2); // 128
pub const SUPPORTED_PREFILL_BM: u32 = 32;
pub const SUPPORTED_PREFILL_DOWN_NSG: u32 = 8;
pub const SUPPORTED_PREFILL_SPLIT_K: u32 = 4;
pub const SUPPORTED_PREFILL_UP_NSG: u32 = 4;

// Single-owner threadgroup shared-memory sizes.
pub const L1_FAST_SMEM_BYTES: u32 = 4160;
pub const PREFILL_DOWN_SMEM_BYTES: u32 = 9984;
pub const UP_MIX_BN128_SMEM_BYTES: u32 = 3712;
pub const UP_MIX_BN32_SMEM_BYTES: u32 = 1408;

// Single-owner affine Q8-G64 decode HC geometry constants (2-launch fused decode, 1 <= M <= 16).
pub const AFFINE_Q8G64_GROUP_SIZE: u32 = 64;
pub const AFFINE_Q8G64_PACK_FACTOR: u32 = 4;
pub const AFFINE_Q8G64_PARTS_COLS: u32 = SUPPORTED_N_DOWN + SUPPORTED_HC; // 260
pub const AFFINE_Q8G64_MAX_M: u32 = 16;
pub const AFFINE_Q8G64_L1_TG_THREADS: u32 = 256;
pub const AFFINE_Q8G64_L2_TG_THREADS: u32 = 320;
pub const AFFINE_Q8G64_L1_SMEM_BYTES: u32 = SUPPORTED_HIDDEN * 2 + 8 * 4; // 4128
pub const AFFINE_Q8G64_L2_NO32_SMEM_BYTES: u32 = SUPPORTED_N_DOWN * 2 + 32 * 33 * 4; // 4736
pub const AFFINE_Q8G64_L2_NO64_SMEM_BYTES: u32 = SUPPORTED_N_DOWN * 2 + 64 * 33 * 4; // 8960
pub const AFFINE_Q8G64_L2_NO128_SMEM_BYTES: u32 = SUPPORTED_N_DOWN * 2 + 128 * 33 * 4; // 17408

// Single-owner affine Q8-G64 prefill HC geometry constants (any M >= 1).
pub const AFFINE_Q8G64_PREFILL_NORM_TG_THREADS: u32 = SUPPORTED_HIDDEN / 4; // 512
pub const AFFINE_Q8G64_PREFILL_NORM_SMEM_BYTES: u32 = 32 * 4 + 64 * 4; // 384 (partial[32] + ipart[64])
pub const AFFINE_Q8G64_PREFILL_UPMIX_TG_THREADS: u32 = 128;
pub const AFFINE_Q8G64_PREFILL_UPMIX_BM: u32 = 64;
pub const AFFINE_Q8G64_PREFILL_UPMIX_H_TILE: u32 = 16;
pub const AFFINE_Q8G64_PREFILL_UPMIX_BKP: u32 = 72; // 64 + 16 / sizeof(bf16)
pub const AFFINE_Q8G64_PREFILL_UPMIX_SMEM_BYTES: u32 = 64 * 72 * 2 + 64 * 16 * 2; // 11264
pub const SIGTAB_ELEMS: u32 = 65536;

// Single-owner PLE Layer-2 geometry constants (L103, L110, L296, L311, L753).
pub const PLE_K_SIZE: u32 = 4;
pub const PLE_DILATION: u32 = 3;
pub const PLE_STATE_LEN: u32 = (PLE_K_SIZE - 1) * PLE_DILATION; // 9
pub const PLE_T_TILE: u32 = 32;
pub const PLE_NSG: u32 = 8;
pub const PLE_TG_THREADS: u32 = 256;
pub const PLE_JOINED_COLS: u32 = (SUPPORTED_HC + 1) * SUPPORTED_HIDDEN; // 10240
pub const PLE_GATE_NORM_SMEM_BYTES: u32 = 128; // 4 * NSG * sizeof(float)
pub const PLE_CONV_ADD_SMEM_BYTES: u32 = 0;
pub const PLE_V2_SMEM_BYTES: u32 = 128;
pub const HC_MIX_SMEM_BYTES: u32 = 64;
pub const PLE_JOINED_MIN_M: u32 = 1;
pub const PLE_JOINED_MAX_M: u32 = 64;
pub const PLE_CONV_MIN_S: u32 = 1;
pub const PLE_CONV_MAX_S: u32 = 64;
pub const PLE_V2_MIN_S: u32 = PLE_STATE_LEN; // 9
pub const PLE_V2_MAX_S: u32 = 32768;

comptime {
    if (SUPPORTED_HC != 4) @compileError("HC v2 cores require SUPPORTED_HC == 4");
    if (SUPPORTED_HIDDEN != 2048) @compileError("HC v2 cores require SUPPORTED_HIDDEN == 2048");
    if (SUPPORTED_N_DOWN != 256) @compileError("HC v2 cores require SUPPORTED_N_DOWN == 256");
    if (SUPPORTED_L1_TOTAL_TGS != 132) @compileError("HcL1FastCore expects 132 TGs");
    if (SUPPORTED_L2_GROUPS != 128) @compileError("HcL2U2vCore expects 128 column TGs");
    if (SUPPORTED_PREFILL_BM != 32 or SUPPORTED_PREFILL_SPLIT_K != 4) {
        @compileError("HcPrefillDownCore expects BM == 32 and SPLIT_K == 4");
    }
    if (PLE_K_SIZE != 4 or PLE_DILATION != 3 or PLE_STATE_LEN != 9 or PLE_T_TILE != 32) {
        @compileError("PLE v2 cores require K_SIZE=4, DILATION=3, STATE_LEN=9, T_TILE=32");
    }
}

pub const GraphEntry = struct {
    graph: tree.Graph,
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
    .max_buffers = 20,
};

const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };
const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_F16: c.ValueType = .{ .dtype = .float16 };
const VT_I8: c.ValueType = .{ .dtype = .int8 };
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

fn makeMapSlots(
    comptime tiles: []const c.TileShape,
    comptime in_vt: c.ValueType,
    comptime store_out_vt: c.ValueType,
) tree.MapSlotContracts {
    return .{
        .in = .{
            .accepted_granularity = .row_segment,
            .accepted_tiles = tiles,
            .accepted_type_pairs = &.{.{ .in = in_vt, .out = VT_F32 }},
            .accepted_width_ratio = RATIO_1_1,
            .accepted_transforms = c.TransformSet.only_none,
            .available_context = FULL_CONTEXT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .supports_load_before_prologue = false,
        },
        .store = .{
            .accepted_granularity = .row_segment,
            .accepted_tiles = tiles,
            .accepted_type_pairs = &.{.{ .in = VT_F32, .out = store_out_vt }},
            .accepted_width_ratio = RATIO_1_1,
            .accepted_transforms = c.TransformSet.only_none,
            .available_context = FULL_CONTEXT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .supports_load_before_prologue = false,
        },
    };
}

// =============================================================================
// 1. Core 1: HcL1FastCore (HC_MODE 18, 8 graphs: {no_write,write} x {no_inj,inj} x {row0,row1})
// =============================================================================

pub const HcL1Params = params.HostParamsType(graph_hc_l1_fast_noinj_row0.single);

const TILES_L1 = [_]c.TileShape{.{ .m = 1, .n = SUPPORTED_N_DOWN, .k = SUPPORTED_K }};

fn makeHcL1Graph(
    comptime id: []const u8,
    comptime loader_sym: []const u8,
    comptime store_sym: []const u8,
    comptime with_write: bool,
    comptime with_inj: bool,
) tree.Graph {
    const ops_base = [_]c.OperandDecl{
        roBuf("h_in", VT_BF16),
        roBuf("norm_w", VT_BF16),
        roBuf("down_q", VT_I8),
        roBuf("down_s", VT_F32),
    };
    const ops_inj = [_]c.OperandDecl{roBuf("inj_w", VT_BF16)};
    const ops_wr = [_]c.OperandDecl{
        roBuf("prev_out", VT_BF16),
        roBuf("prev_inj", VT_BF16),
    };
    const in_ops: []const c.OperandDecl = if (with_write and with_inj)
        &(ops_base ++ ops_inj ++ ops_wr)
    else if (with_write)
        &(ops_base ++ ops_wr)
    else if (with_inj)
        &(ops_base ++ ops_inj)
    else
        &ops_base;

    const out_nw = [_]c.OperandDecl{
        woBuf("n4", VT_BF16),
        woBuf("down_part", VT_F32),
        woBuf("inj_part", VT_F32),
    };
    const out_wr = [_]c.OperandDecl{
        woBuf("h_next", VT_BF16),
        woBuf("n4", VT_BF16),
        woBuf("down_part", VT_F32),
        woBuf("inj_part", VT_F32),
    };

    const loader_node = comptime tree.KernelNode.init(
        id ++ "_loader",
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_L1,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = in_ops,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = SUPPORTED_K,
            .cpp_symbol = loader_sym,
            .cpp_header = "hc/hc_l1_fast_core.qkh.hpp",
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
            .supported_tiles = &TILES_L1,
            .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = if (with_write) &out_wr else &out_nw,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = SUPPORTED_K,
            .cpp_symbol = store_sym,
            .cpp_header = "hc/hc_l1_fast_core.qkh.hpp",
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
                    .supported_tiles = &TILES_L1,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{scalarU32("m_rows")},
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = SUPPORTED_K,
                    .cpp_symbol = "HcL1FastCore",
                    .cpp_header = "hc/hc_l1_fast_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                L1_FAST_SMEM_BYTES,
                refStub("hc_l1_fast_core"),
                METAL_ONLY_BACKEND,
                .{ .in = &loader_node, .store = &store_node },
                makeMapSlots(&TILES_L1, VT_BF16, VT_BF16),
            ),
        },
    };
}

pub const graph_hc_l1_fast_noinj_row0 = makeHcL1Graph("hc_l1_fast_noinj_row0", "HcL1NoWriteNoInjRow0Loader", "HcL1NoWriteNoInjStore", false, false);
pub const graph_hc_l1_fast_noinj_row1 = makeHcL1Graph("hc_l1_fast_noinj_row1", "HcL1NoWriteNoInjRow1Loader", "HcL1NoWriteNoInjStore", false, false);
pub const graph_hc_l1_fast_inj_row0 = makeHcL1Graph("hc_l1_fast_inj_row0", "HcL1NoWriteWithInjRow0Loader", "HcL1NoWriteWithInjStore", false, true);
pub const graph_hc_l1_fast_inj_row1 = makeHcL1Graph("hc_l1_fast_inj_row1", "HcL1NoWriteWithInjRow1Loader", "HcL1NoWriteWithInjStore", false, true);
pub const graph_hc_l1_fast_write_noinj_row0 = makeHcL1Graph("hc_l1_fast_write_noinj_row0", "HcL1WriteNoInjRow0Loader", "HcL1WriteNoInjStore", true, false);
pub const graph_hc_l1_fast_write_noinj_row1 = makeHcL1Graph("hc_l1_fast_write_noinj_row1", "HcL1WriteNoInjRow1Loader", "HcL1WriteNoInjStore", true, false);
pub const graph_hc_l1_fast_write_inj_row0 = makeHcL1Graph("hc_l1_fast_write_inj_row0", "HcL1WriteWithInjRow0Loader", "HcL1WriteWithInjStore", true, true);
pub const graph_hc_l1_fast_write_inj_row1 = makeHcL1Graph("hc_l1_fast_write_inj_row1", "HcL1WriteWithInjRow1Loader", "HcL1WriteWithInjStore", true, true);

// =============================================================================
// 2. Core 2: HcL2U2vCore (HC_MODE 17 U2V=3, 16 graphs: BM=1..8 x {no_inj, inj})
// =============================================================================

pub const HcL2U2vParams = params.HostParamsType(graph_hc_l2_u2v_bm1.single);

fn makeHcL2Graph(comptime bm: u32, comptime with_inj: bool) tree.Graph {
    const tiles = [_]c.TileShape{.{ .m = bm, .n = SUPPORTED_HIDDEN, .k = SUPPORTED_N_DOWN }};
    const suffix = if (with_inj) "WithInj" else "NoInj";
    const id_suffix = if (with_inj) "_inj" else "";
    const id = std.fmt.comptimePrint("hc_l2_u2v_bm{d}{s}", .{ bm, id_suffix });

    const in_noinj = [_]c.OperandDecl{
        roBuf("down_part", VT_F32),
        roBuf("up_q", VT_I8),
        roBuf("up_s", VT_F32),
        roBuf("n4", VT_BF16),
    };
    const in_inj = in_noinj ++ [_]c.OperandDecl{roBuf("inj_part", VT_F32)};
    const out_noinj = [_]c.OperandDecl{woBuf("mixed", VT_BF16)};
    const out_inj = out_noinj ++ [_]c.OperandDecl{woBuf("inj", VT_BF16)};

    const loader_node = comptime tree.KernelNode.init(
        id ++ "_loader",
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &tiles,
            .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = if (with_inj) &in_inj else &in_noinj,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = bm,
            .block_k = SUPPORTED_N_DOWN,
            .cpp_symbol = std.fmt.comptimePrint("HcL2U2vBm{d}{s}Loader", .{ bm, suffix }),
            .cpp_header = "hc/hc_l2_u2v_core.qkh.hpp",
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
            .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = if (with_inj) &out_inj else &out_noinj,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = bm,
            .block_k = SUPPORTED_N_DOWN,
            .cpp_symbol = std.fmt.comptimePrint("HcL2U2vBm{d}{s}Store", .{ bm, suffix }),
            .cpp_header = "hc/hc_l2_u2v_core.qkh.hpp",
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
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{ scalarU32("n_parts"), scalarU32("inj_dim2") },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = bm,
                    .block_k = SUPPORTED_N_DOWN,
                    .cpp_symbol = "HcL2U2vCore",
                    .cpp_header = "hc/hc_l2_u2v_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                bm * 256 * 2,
                refStub("hc_l2_u2v_core"),
                METAL_ONLY_BACKEND,
                .{ .in = &loader_node, .store = &store_node },
                makeMapSlots(&tiles, VT_F32, VT_BF16),
            ).withFnConstParams(if (with_inj) &.{ "n_parts", "inj_dim2" } else &.{"n_parts"}),
        },
    };
}

pub const graph_hc_l2_u2v_bm1 = makeHcL2Graph(1, false);
pub const graph_hc_l2_u2v_bm2 = makeHcL2Graph(2, false);
pub const graph_hc_l2_u2v_bm3 = makeHcL2Graph(3, false);
pub const graph_hc_l2_u2v_bm4 = makeHcL2Graph(4, false);
pub const graph_hc_l2_u2v_bm5 = makeHcL2Graph(5, false);
pub const graph_hc_l2_u2v_bm6 = makeHcL2Graph(6, false);
pub const graph_hc_l2_u2v_bm7 = makeHcL2Graph(7, false);
pub const graph_hc_l2_u2v_bm8 = makeHcL2Graph(8, false);
pub const graph_hc_l2_u2v_bm1_inj = makeHcL2Graph(1, true);
pub const graph_hc_l2_u2v_bm2_inj = makeHcL2Graph(2, true);
pub const graph_hc_l2_u2v_bm3_inj = makeHcL2Graph(3, true);
pub const graph_hc_l2_u2v_bm4_inj = makeHcL2Graph(4, true);
pub const graph_hc_l2_u2v_bm5_inj = makeHcL2Graph(5, true);
pub const graph_hc_l2_u2v_bm6_inj = makeHcL2Graph(6, true);
pub const graph_hc_l2_u2v_bm7_inj = makeHcL2Graph(7, true);
pub const graph_hc_l2_u2v_bm8_inj = makeHcL2Graph(8, true);

// =============================================================================
// 3. Core 3: HcPrefillDownCore (HC_MODE 15 split f16, 3 graphs)
// =============================================================================

pub const HcPrefillDownParams = params.HostParamsType(graph_hc_prefill_down_split_inj_f16.single);

const TILES_PREFILL_DOWN = [_]c.TileShape{.{ .m = SUPPORTED_PREFILL_BM, .n = SUPPORTED_N_DOWN, .k = SUPPORTED_K }};

fn makeHcPrefillDownGraph(
    comptime id: []const u8,
    comptime loader_sym: []const u8,
    comptime store_sym: []const u8,
    comptime with_write: bool,
    comptime with_inj: bool,
) tree.Graph {
    const ops_base = [_]c.OperandDecl{
        roBuf("h_in", VT_BF16),
        roBuf("norm_w", VT_BF16),
        roBuf("down_q", VT_I8),
        roBuf("down_s", VT_F32),
    };
    const ops_inj = [_]c.OperandDecl{roBuf("inj_w", VT_BF16)};
    const ops_wr = [_]c.OperandDecl{
        roBuf("prev_out", VT_BF16),
        roBuf("prev_inj", VT_BF16),
    };
    const in_ops: []const c.OperandDecl = if (with_write and with_inj)
        &(ops_base ++ ops_inj ++ ops_wr)
    else if (with_inj)
        &(ops_base ++ ops_inj)
    else
        &ops_base;

    const out_base = [_]c.OperandDecl{
        woBuf("inv_rms", VT_F32),
        woBuf("down_part", VT_F16),
    };
    const out_wr = [_]c.OperandDecl{woBuf("h_next", VT_BF16)};
    const out_inj = [_]c.OperandDecl{woBuf("inj_part", VT_F32)};
    const out_ops: []const c.OperandDecl = if (with_write and with_inj)
        &(out_wr ++ out_base ++ out_inj)
    else if (with_inj)
        &(out_base ++ out_inj)
    else
        &out_base;

    const loader_node = comptime tree.KernelNode.init(
        id ++ "_loader",
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_PREFILL_DOWN,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = in_ops,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = SUPPORTED_PREFILL_BM,
            .block_k = SUPPORTED_K,
            .cpp_symbol = loader_sym,
            .cpp_header = "hc/hc_prefill_down_core.qkh.hpp",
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
            .supported_tiles = &TILES_PREFILL_DOWN,
            .type_pairs = &.{.{ .in = VT_F32, .out = VT_F16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = out_ops,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = SUPPORTED_PREFILL_BM,
            .block_k = SUPPORTED_K,
            .cpp_symbol = store_sym,
            .cpp_header = "hc/hc_prefill_down_core.qkh.hpp",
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
                    .supported_tiles = &TILES_PREFILL_DOWN,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{scalarU32("m_rows")},
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = SUPPORTED_PREFILL_BM,
                    .block_k = SUPPORTED_K,
                    .cpp_symbol = "HcPrefillDownCore",
                    .cpp_header = "hc/hc_prefill_down_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                PREFILL_DOWN_SMEM_BYTES,
                refStub("hc_prefill_down_core"),
                METAL_ONLY_BACKEND,
                .{ .in = &loader_node, .store = &store_node },
                makeMapSlots(&TILES_PREFILL_DOWN, VT_BF16, VT_F16),
            ),
        },
    };
}

pub const graph_hc_prefill_down_split_inj_f16 = makeHcPrefillDownGraph("hc_prefill_down_split_inj_f16", "HcPrefillDownNoWriteWithInjLoader", "HcPrefillDownNoWriteWithInjStore", false, true);
pub const graph_hc_prefill_write_down_split_inj_f16 = makeHcPrefillDownGraph("hc_prefill_write_down_split_inj_f16", "HcPrefillDownWriteWithInjLoader", "HcPrefillDownWriteWithInjStore", true, true);
pub const graph_hc_prefill_down_split_noinj_f16 = makeHcPrefillDownGraph("hc_prefill_down_split_noinj_f16", "HcPrefillDownNoWriteNoInjLoader", "HcPrefillDownNoWriteNoInjStore", false, false);

// =============================================================================
// 4. Core 4: HcSiluQuantRfPartCore (HC_MODE 5 split f16, 2 graphs)
// =============================================================================

pub const HcSiluQuantRfPartParams = params.HostParamsType(graph_hc_silu_quant_rf_part_inj_f16.single);

const TILES_SILU_QUANT = [_]c.TileShape{.{ .m = 4, .n = SUPPORTED_N_DOWN, .k = SUPPORTED_N_DOWN }};

fn makeHcSiluQuantGraph(comptime id: []const u8, comptime with_inj: bool) tree.Graph {
    const in_noinj = [_]c.OperandDecl{roBuf("down_part", VT_F16)};
    const in_inj = in_noinj ++ [_]c.OperandDecl{roBuf("inj_part", VT_F32)};
    const out_noinj = [_]c.OperandDecl{
        woBuf("act_q", VT_I8),
        woBuf("act_s", VT_F32),
    };
    const out_inj = out_noinj ++ [_]c.OperandDecl{woBuf("inj", VT_BF16)};

    const loader_node = comptime tree.KernelNode.init(
        id ++ "_loader",
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_SILU_QUANT,
            .type_pairs = &.{.{ .in = VT_F16, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = if (with_inj) &in_inj else &in_noinj,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 4,
            .block_k = SUPPORTED_N_DOWN,
            .cpp_symbol = if (with_inj) "HcSiluQuantRfPartWithInjLoader" else "HcSiluQuantRfPartNoInjLoader",
            .cpp_header = "hc/hc_silu_quant_rf_part_core.qkh.hpp",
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
            .supported_tiles = &TILES_SILU_QUANT,
            .type_pairs = &.{.{ .in = VT_F32, .out = VT_I8 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = if (with_inj) &out_inj else &out_noinj,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 4,
            .block_k = SUPPORTED_N_DOWN,
            .cpp_symbol = if (with_inj) "HcSiluQuantRfPartWithInjStore" else "HcSiluQuantRfPartNoInjStore",
            .cpp_header = "hc/hc_silu_quant_rf_part_core.qkh.hpp",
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
                    .supported_tiles = &TILES_SILU_QUANT,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{ scalarU32("m_rows"), scalarU32("sk_cnt") },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 4,
                    .block_k = SUPPORTED_N_DOWN,
                    .cpp_symbol = "HcSiluQuantRfPartCore",
                    .cpp_header = "hc/hc_silu_quant_rf_part_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                0,
                refStub("hc_silu_quant_rf_part_core"),
                METAL_ONLY_BACKEND,
                .{ .in = &loader_node, .store = &store_node },
                makeMapSlots(&TILES_SILU_QUANT, VT_F16, VT_I8),
            ),
        },
    };
}

pub const graph_hc_silu_quant_rf_part_inj_f16 = makeHcSiluQuantGraph("hc_silu_quant_rf_part_inj_f16", true);
pub const graph_hc_silu_quant_rf_part_f16 = makeHcSiluQuantGraph("hc_silu_quant_rf_part_f16", false);

// =============================================================================
// 5. Core 5: HcUpMixPrefillFromHCore (HC_MODE 6 FROM_H=1, 2 graphs: BN=128 SWZ=1 & BN=32 SWZ=0)
// =============================================================================

pub const HcUpMixPrefillParams = params.HostParamsType(graph_hc_up_mix_prefill_from_h_bn128_swz1.single);

fn makeHcUpMixGraph(
    comptime id: []const u8,
    comptime bn: u32,
    comptime smem: u32,
    comptime loader_sym: []const u8,
    comptime store_sym: []const u8,
) tree.Graph {
    const tiles = [_]c.TileShape{.{ .m = SUPPORTED_PREFILL_BM, .n = bn, .k = SUPPORTED_N_DOWN }};
    const in_ops = [_]c.OperandDecl{
        roBuf("act_q", VT_I8),
        roBuf("act_s", VT_F32),
        roBuf("up_q", VT_I8),
        roBuf("up_s", VT_F32),
        roBuf("h_cur", VT_BF16),
        roBuf("norm_w", VT_BF16),
        roBuf("inv_rms", VT_F32),
    };
    const out_ops = [_]c.OperandDecl{woBuf("mixed", VT_BF16)};

    const loader_node = comptime tree.KernelNode.init(
        id ++ "_loader",
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &tiles,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &in_ops,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = SUPPORTED_PREFILL_BM,
            .block_k = SUPPORTED_N_DOWN,
            .cpp_symbol = loader_sym,
            .cpp_header = "hc/hc_up_mix_prefill_from_h_core.qkh.hpp",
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
            .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &out_ops,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = SUPPORTED_PREFILL_BM,
            .block_k = SUPPORTED_N_DOWN,
            .cpp_symbol = store_sym,
            .cpp_header = "hc/hc_up_mix_prefill_from_h_core.qkh.hpp",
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
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{scalarU32("m_rows")},
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = SUPPORTED_PREFILL_BM,
                    .block_k = SUPPORTED_N_DOWN,
                    .cpp_symbol = "HcUpMixPrefillFromHCore",
                    .cpp_header = "hc/hc_up_mix_prefill_from_h_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                smem,
                refStub("hc_up_mix_prefill_from_h_core"),
                METAL_ONLY_BACKEND,
                .{ .in = &loader_node, .store = &store_node },
                makeMapSlots(&tiles, VT_BF16, VT_BF16),
            ),
        },
    };
}

pub const graph_hc_up_mix_prefill_from_h_bn128_swz1 = makeHcUpMixGraph(
    "hc_up_mix_prefill_from_h_bn128_swz1",
    128,
    UP_MIX_BN128_SMEM_BYTES,
    "HcUpMixPrefillBn128Swz1Loader",
    "HcUpMixPrefillBn128Store",
);
pub const graph_hc_up_mix_prefill_from_h_bn32_swz0 = makeHcUpMixGraph(
    "hc_up_mix_prefill_from_h_bn32_swz0",
    32,
    UP_MIX_BN32_SMEM_BYTES,
    "HcUpMixPrefillBn32Swz0Loader",
    "HcUpMixPrefillBn32Store",
);

// =============================================================================
// 6. PLE Layer-2 Cores (`PLE_MODE` 1, 2, 5 — 5 graphs covering L103, L110, L296, L311, L753)
// =============================================================================

pub const PleGateNormParams = params.HostParamsType(graph_ple_gate_norm_joined_bf16.single);

pub const PleDilatedConvAddParams = params.HostParamsType(graph_ple_dilated_conv_add_bf16.single);

pub const PleGateNormConvAddV2Params = params.HostParamsType(graph_ple_gate_norm_conv_add_v2_bf16.single);

const TILES_PLE = [_]c.TileShape{.{ .m = 1, .n = SUPPORTED_K, .k = SUPPORTED_HIDDEN }};

fn makePleGateNormJoinedGraph() tree.Graph {
    const in_ops = [_]c.OperandDecl{
        roBuf("j_out", VT_BF16),
        roBuf("stream_in", VT_BF16),
        roBuf("norm_key", VT_BF16),
        roBuf("norm_query", VT_BF16),
        roBuf("norm_conv", VT_BF16),
    };
    const out_ops = [_]c.OperandDecl{
        woBuf("gv", VT_BF16),
        woBuf("gvn", VT_BF16),
    };
    const loader_node = comptime tree.KernelNode.init(
        "ple_gate_norm_joined_bf16_loader",
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_PLE,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &in_ops,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = SUPPORTED_HIDDEN,
            .cpp_symbol = "PleGateNormJoinedLoader",
            .cpp_header = "hc/ple_core.qkh.hpp",
        },
        refStub("ple_gate_norm_joined_bf16_loader"),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
    const store_node = comptime tree.KernelNode.init(
        "ple_gate_norm_joined_bf16_store",
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_PLE,
            .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &out_ops,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = SUPPORTED_HIDDEN,
            .cpp_symbol = "PleGateNormJoinedStore",
            .cpp_header = "hc/ple_core.qkh.hpp",
        },
        refStub("ple_gate_norm_joined_bf16_store"),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                "ple_gate_norm_joined_bf16",
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILES_PLE,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{scalarU32("m_rows")},
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = SUPPORTED_HIDDEN,
                    .cpp_symbol = "PleGateNormJoinedCore",
                    .cpp_header = "hc/ple_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                PLE_GATE_NORM_SMEM_BYTES,
                refStub("ple_gate_norm_joined_core"),
                METAL_ONLY_BACKEND,
                .{ .in = &loader_node, .store = &store_node },
                makeMapSlots(&TILES_PLE, VT_BF16, VT_BF16),
            ),
        },
    };
}

fn makePleDilatedConvAddGraph(
    comptime id: []const u8,
    comptime loader_sym: []const u8,
    comptime has_prev: bool,
) tree.Graph {
    const ops_prev = [_]c.OperandDecl{
        roBuf("prev_state", VT_BF16),
        roBuf("gvn", VT_BF16),
        roBuf("gv", VT_BF16),
        roBuf("stream_in", VT_BF16),
        roBuf("conv_w", VT_BF16),
    };
    const ops_noprev = [_]c.OperandDecl{
        roBuf("gvn", VT_BF16),
        roBuf("gv", VT_BF16),
        roBuf("stream_in", VT_BF16),
        roBuf("conv_w", VT_BF16),
    };
    const out_ops = [_]c.OperandDecl{
        woBuf("out", VT_BF16),
        woBuf("new_state", VT_BF16),
    };
    const loader_node = comptime tree.KernelNode.init(
        id ++ "_loader",
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_PLE,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = if (has_prev) &ops_prev else &ops_noprev,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = SUPPORTED_HIDDEN,
            .cpp_symbol = loader_sym,
            .cpp_header = "hc/ple_core.qkh.hpp",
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
            .supported_tiles = &TILES_PLE,
            .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &out_ops,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = SUPPORTED_HIDDEN,
            .cpp_symbol = "PleDilatedConvAddStore",
            .cpp_header = "hc/ple_core.qkh.hpp",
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
                    .supported_tiles = &TILES_PLE,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{scalarU32("seq_len")},
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = SUPPORTED_HIDDEN,
                    .cpp_symbol = "PleDilatedConvAddCore",
                    .cpp_header = "hc/ple_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                PLE_CONV_ADD_SMEM_BYTES,
                refStub("ple_dilated_conv_add_core"),
                METAL_ONLY_BACKEND,
                .{ .in = &loader_node, .store = &store_node },
                makeMapSlots(&TILES_PLE, VT_BF16, VT_BF16),
            ),
        },
    };
}

fn makePleV2Graph(
    comptime id: []const u8,
    comptime loader_sym: []const u8,
    comptime has_write: bool,
) tree.Graph {
    const ops_base = [_]c.OperandDecl{
        roBuf("j_out", VT_BF16),
        roBuf("stream_in", VT_BF16),
        roBuf("norm_key", VT_BF16),
        roBuf("norm_query", VT_BF16),
        roBuf("norm_conv", VT_BF16),
        roBuf("conv_w", VT_BF16),
    };
    const ops_write = ops_base ++ [_]c.OperandDecl{
        roBuf("prev_out", VT_BF16),
        roBuf("prev_inj", VT_BF16),
    };
    const out_ops = [_]c.OperandDecl{
        woBuf("out", VT_BF16),
        woBuf("new_state", VT_BF16),
    };
    const loader_node = comptime tree.KernelNode.init(
        id ++ "_loader",
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_PLE,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = if (has_write) &ops_write else &ops_base,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = SUPPORTED_HIDDEN,
            .cpp_symbol = loader_sym,
            .cpp_header = "hc/ple_core.qkh.hpp",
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
            .supported_tiles = &TILES_PLE,
            .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &out_ops,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = SUPPORTED_HIDDEN,
            .cpp_symbol = "PleV2Store",
            .cpp_header = "hc/ple_core.qkh.hpp",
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
                    .supported_tiles = &TILES_PLE,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{scalarU32("seq_len")},
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = SUPPORTED_HIDDEN,
                    .cpp_symbol = "PleGateNormConvAddV2Core",
                    .cpp_header = "hc/ple_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                PLE_V2_SMEM_BYTES,
                refStub("ple_gate_norm_conv_add_v2_core"),
                METAL_ONLY_BACKEND,
                .{ .in = &loader_node, .store = &store_node },
                makeMapSlots(&TILES_PLE, VT_BF16, VT_BF16),
            ),
        },
    };
}

pub const graph_ple_gate_norm_joined_bf16 = makePleGateNormJoinedGraph();
pub const graph_ple_dilated_conv_add_bf16 = makePleDilatedConvAddGraph(
    "ple_dilated_conv_add_bf16",
    "PleDilatedConvAddPrevLoader",
    true,
);
pub const graph_ple_dilated_conv_add_noprev_bf16 = makePleDilatedConvAddGraph(
    "ple_dilated_conv_add_noprev_bf16",
    "PleDilatedConvAddNoPrevLoader",
    false,
);
pub const graph_ple_gate_norm_conv_add_v2_bf16 = makePleV2Graph(
    "ple_gate_norm_conv_add_v2_bf16",
    "PleV2NoWriteLoader",
    false,
);
pub const graph_ple_gate_norm_conv_add_v2_write_bf16 = makePleV2Graph(
    "ple_gate_norm_conv_add_v2_write_bf16",
    "PleV2WriteLoader",
    true,
);

// =============================================================================
// 7. Affine Q8-G64 2-Launch Decode HC Cores (12 L1 + 6 L2 = 18 graphs, 1 <= M <= 16)
// =============================================================================

pub const HcAffineQ8G64L1Params = params.HostParamsType(graph_hc_affine_q8g64_l1_noinj_rps1.single);

pub const HcAffineQ8G64L2Params = params.HostParamsType(graph_hc_affine_q8g64_l2_noinj_no32.single);

const SMEM_AFFINE_Q8G64_L1 = [_]c.SmemArrayDecl{
    .{ .name = "xs", .elem_type = .bf16, .count = SUPPORTED_HIDDEN },
    .{ .name = "npart", .elem_type = .f32, .count = 8 },
};

const SMEM_AFFINE_Q8G64_L2_NO32 = [_]c.SmemArrayDecl{
    .{ .name = "acts", .elem_type = .bf16, .count = SUPPORTED_N_DOWN },
    .{ .name = "q", .elem_type = .f32, .count = 32 * 33 },
};

const SMEM_AFFINE_Q8G64_L2_NO64 = [_]c.SmemArrayDecl{
    .{ .name = "acts", .elem_type = .bf16, .count = SUPPORTED_N_DOWN },
    .{ .name = "q", .elem_type = .f32, .count = 64 * 33 },
};

const SMEM_AFFINE_Q8G64_L2_NO128 = [_]c.SmemArrayDecl{
    .{ .name = "acts", .elem_type = .bf16, .count = SUPPORTED_N_DOWN },
    .{ .name = "q", .elem_type = .f32, .count = 128 * 33 },
};

fn makeHcAffineQ8G64L1Graph(
    comptime with_write: bool,
    comptime with_inj: bool,
    comptime rps: u32,
) tree.Graph {
    const id_wr = if (with_write) "_write" else "";
    const id_inj = if (with_inj) "_inj" else "_noinj";
    const id = std.fmt.comptimePrint("hc_affine_q8g64_l1{s}{s}_rps{d}", .{ id_wr, id_inj, rps });
    const sym_wr = if (with_write) "Write" else "NoWrite";
    const sym_inj = if (with_inj) "WithInj" else "NoInj";
    const loader_sym = std.fmt.comptimePrint("HcAffineQ8L1{s}{s}Rps{d}Loader", .{ sym_wr, sym_inj, rps });
    const store_sym = std.fmt.comptimePrint("HcAffineQ8L1{s}Store", .{sym_wr});

    const ops_base = [_]c.OperandDecl{
        roBuf("h_in", VT_BF16),
        roBuf("norm_w", VT_BF16),
        roBuf("down_w", VT_U32),
        roBuf("down_s", VT_BF16),
        roBuf("down_b", VT_BF16),
    };
    const ops_inj = [_]c.OperandDecl{
        roBuf("inject_w", VT_U32),
        roBuf("inject_s", VT_BF16),
        roBuf("inject_b", VT_BF16),
    };
    const ops_wr = [_]c.OperandDecl{
        roBuf("prev_out", VT_BF16),
        roBuf("prev_inj", VT_BF16),
    };
    const in_ops: []const c.OperandDecl = if (with_write and with_inj)
        &(ops_base ++ ops_inj ++ ops_wr)
    else if (with_write)
        &(ops_base ++ ops_wr)
    else if (with_inj)
        &(ops_base ++ ops_inj)
    else
        &ops_base;

    const out_nw = [_]c.OperandDecl{
        woBuf("xn", VT_BF16),
        woBuf("parts", VT_F32),
    };
    const out_wr = [_]c.OperandDecl{
        woBuf("h_next", VT_BF16),
        woBuf("xn", VT_BF16),
        woBuf("parts", VT_F32),
    };

    const loader_node = comptime tree.KernelNode.init(
        id ++ "_loader",
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_L1,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = in_ops,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = SUPPORTED_K,
            .cpp_symbol = loader_sym,
            .cpp_header = "hc/hc_affine_q8g64_l1_core.qkh.hpp",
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
            .supported_tiles = &TILES_L1,
            .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = if (with_write) &out_wr else &out_nw,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = SUPPORTED_K,
            .cpp_symbol = store_sym,
            .cpp_header = "hc/hc_affine_q8g64_l1_core.qkh.hpp",
        },
        refStub(id ++ "_store"),
        METAL_ONLY_BACKEND,
        null,
        null,
    );

    return .{
        .single = .{
            .map = tree.MapCore.initTypedSmem(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILES_L1,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{ scalarF32("eps"), scalarF32("norm_add") },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = SUPPORTED_K,
                    .cpp_symbol = "HcAffineQ8G64L1Core",
                    .cpp_header = "hc/hc_affine_q8g64_l1_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                &SMEM_AFFINE_Q8G64_L1,
                .minimal_tidx,
                refStub("hc_affine_q8g64_l1_core"),
                METAL_ONLY_BACKEND,
                .{ .in = &loader_node, .store = &store_node },
                makeMapSlots(&TILES_L1, VT_BF16, VT_BF16),
            ),
        },
    };
}

fn makeHcAffineQ8G64L2Graph(
    comptime with_inj: bool,
    comptime no: u32,
) tree.Graph {
    const tiles = [_]c.TileShape{.{ .m = 1, .n = no, .k = SUPPORTED_N_DOWN }};
    const id_inj = if (with_inj) "_inj" else "_noinj";
    const id = std.fmt.comptimePrint("hc_affine_q8g64_l2{s}_no{d}", .{ id_inj, no });
    const sym_inj = if (with_inj) "WithInj" else "NoInj";
    const loader_sym = std.fmt.comptimePrint("HcAffineQ8L2{s}No{d}Loader", .{ sym_inj, no });
    const store_sym = std.fmt.comptimePrint("HcAffineQ8L2{s}Store", .{sym_inj});
    const smem_decls: []const c.SmemArrayDecl = switch (no) {
        32 => &SMEM_AFFINE_Q8G64_L2_NO32,
        64 => &SMEM_AFFINE_Q8G64_L2_NO64,
        128 => &SMEM_AFFINE_Q8G64_L2_NO128,
        else => @compileError("unsupported NO for HcAffineQ8G64L2Core"),
    };

    const in_ops = [_]c.OperandDecl{
        roBuf("xn", VT_BF16),
        roBuf("parts", VT_F32),
        roBuf("up_w", VT_U32),
        roBuf("up_s", VT_BF16),
        roBuf("up_b", VT_BF16),
    };
    const out_noinj = [_]c.OperandDecl{woBuf("mixed", VT_BF16)};
    const out_inj = out_noinj ++ [_]c.OperandDecl{woBuf("inj", VT_BF16)};

    const loader_node = comptime tree.KernelNode.init(
        id ++ "_loader",
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &tiles,
            .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &in_ops,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = SUPPORTED_N_DOWN,
            .cpp_symbol = loader_sym,
            .cpp_header = "hc/hc_affine_q8g64_l2_core.qkh.hpp",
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
            .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = if (with_inj) &out_inj else &out_noinj,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = SUPPORTED_N_DOWN,
            .cpp_symbol = store_sym,
            .cpp_header = "hc/hc_affine_q8g64_l2_core.qkh.hpp",
        },
        refStub(id ++ "_store"),
        METAL_ONLY_BACKEND,
        null,
        null,
    );

    return .{
        .single = .{
            .map = tree.MapCore.initTypedSmem(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &tiles,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{scalarF32("inv_hc")},
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = SUPPORTED_N_DOWN,
                    .cpp_symbol = "HcAffineQ8G64L2Core",
                    .cpp_header = "hc/hc_affine_q8g64_l2_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                smem_decls,
                .minimal_tidx,
                refStub("hc_affine_q8g64_l2_core"),
                METAL_ONLY_BACKEND,
                .{ .in = &loader_node, .store = &store_node },
                makeMapSlots(&tiles, VT_F32, VT_BF16),
            ),
        },
    };
}

// Kept runtime-Params: M5 Ultra Tier-2 proof measured zero gain for HC affine Q8-G64 L1/L2.
pub const graph_hc_affine_q8g64_l1_noinj_rps1 = makeHcAffineQ8G64L1Graph(false, false, 1);
pub const graph_hc_affine_q8g64_l1_noinj_rps2 = makeHcAffineQ8G64L1Graph(false, false, 2);
pub const graph_hc_affine_q8g64_l1_noinj_rps4 = makeHcAffineQ8G64L1Graph(false, false, 4);
pub const graph_hc_affine_q8g64_l1_inj_rps1 = makeHcAffineQ8G64L1Graph(false, true, 1);
pub const graph_hc_affine_q8g64_l1_inj_rps2 = makeHcAffineQ8G64L1Graph(false, true, 2);
pub const graph_hc_affine_q8g64_l1_inj_rps4 = makeHcAffineQ8G64L1Graph(false, true, 4);
pub const graph_hc_affine_q8g64_l1_write_noinj_rps1 = makeHcAffineQ8G64L1Graph(true, false, 1);
pub const graph_hc_affine_q8g64_l1_write_noinj_rps2 = makeHcAffineQ8G64L1Graph(true, false, 2);
pub const graph_hc_affine_q8g64_l1_write_noinj_rps4 = makeHcAffineQ8G64L1Graph(true, false, 4);
pub const graph_hc_affine_q8g64_l1_write_inj_rps1 = makeHcAffineQ8G64L1Graph(true, true, 1);
pub const graph_hc_affine_q8g64_l1_write_inj_rps2 = makeHcAffineQ8G64L1Graph(true, true, 2);
pub const graph_hc_affine_q8g64_l1_write_inj_rps4 = makeHcAffineQ8G64L1Graph(true, true, 4);

pub const graph_hc_affine_q8g64_l2_noinj_no32 = makeHcAffineQ8G64L2Graph(false, 32);
pub const graph_hc_affine_q8g64_l2_noinj_no64 = makeHcAffineQ8G64L2Graph(false, 64);
pub const graph_hc_affine_q8g64_l2_noinj_no128 = makeHcAffineQ8G64L2Graph(false, 128);
pub const graph_hc_affine_q8g64_l2_inj_no32 = makeHcAffineQ8G64L2Graph(true, 32);
pub const graph_hc_affine_q8g64_l2_inj_no64 = makeHcAffineQ8G64L2Graph(true, 64);
pub const graph_hc_affine_q8g64_l2_inj_no128 = makeHcAffineQ8G64L2Graph(true, 128);

// =============================================================================
// 9. Generic Runtime-Shape PLE Conv & HC Mix Cores (`ple_conv_bf16`, `hc_mix_bf16`)
// =============================================================================

pub const PleConvParams = params.HostParamsType(graph_ple_conv_bf16.single);

pub const HcMixParams = params.HostParamsType(graph_hc_mix_bf16.single);

fn makePleConvGraph() tree.Graph {
    const in_ops = [_]c.OperandDecl{
        roBuf("gvn_in", VT_BF16),
        roBuf("prev_state", VT_BF16),
        roBuf("conv_w", VT_BF16),
        roBuf("gv_in", VT_BF16),
        roBuf("stream_in", VT_BF16),
    };
    const out_ops = [_]c.OperandDecl{
        woBuf("out", VT_BF16),
        woBuf("next_state", VT_BF16),
    };
    const loader_node = comptime tree.KernelNode.init(
        "ple_conv_bf16_loader",
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_PLE,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &in_ops,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = SUPPORTED_HIDDEN,
            .cpp_symbol = "PleConvLoader",
            .cpp_header = "hc/ple_conv_core.qkh.hpp",
        },
        refStub("ple_conv_bf16_loader"),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
    const store_node = comptime tree.KernelNode.init(
        "ple_conv_bf16_store",
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_PLE,
            .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &out_ops,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = SUPPORTED_HIDDEN,
            .cpp_symbol = "PleConvStore",
            .cpp_header = "hc/ple_conv_core.qkh.hpp",
        },
        refStub("ple_conv_bf16_store"),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                "ple_conv_bf16",
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILES_PLE,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        scalarU32("b_cnt"),
                        scalarU32("seq_len"),
                        scalarU32("c_tot"),
                        scalarU32("k_size"),
                        scalarU32("dilation"),
                        scalarU32("has_prev"),
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = SUPPORTED_HIDDEN,
                    .cpp_symbol = "PleConvCore",
                    .cpp_header = "hc/ple_conv_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                0,
                refStub("ple_conv_core"),
                METAL_ONLY_BACKEND,
                .{ .in = &loader_node, .store = &store_node },
                makeMapSlots(&TILES_PLE, VT_BF16, VT_BF16),
            ),
        },
    };
}

fn makeHcMixGraph() tree.Graph {
    const in_ops = [_]c.OperandDecl{
        roBuf("h_in", VT_BF16),
        roBuf("branch_out", VT_BF16),
        roBuf("inj_w", VT_BF16),
        roBuf("mix_w", VT_F32),
        roBuf("norm_w", VT_BF16),
    };
    const out_ops = [_]c.OperandDecl{
        woBuf("h_next", VT_BF16),
        woBuf("mixed_out", VT_BF16),
    };
    const loader_node = comptime tree.KernelNode.init(
        "hc_mix_bf16_loader",
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_PLE,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &in_ops,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = SUPPORTED_HIDDEN,
            .cpp_symbol = "HcMixLoader",
            .cpp_header = "hc/hc_mix_core.qkh.hpp",
        },
        refStub("hc_mix_bf16_loader"),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
    const store_node = comptime tree.KernelNode.init(
        "hc_mix_bf16_store",
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_PLE,
            .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &out_ops,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = SUPPORTED_HIDDEN,
            .cpp_symbol = "HcMixStore",
            .cpp_header = "hc/hc_mix_core.qkh.hpp",
        },
        refStub("hc_mix_bf16_store"),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                "hc_mix_bf16",
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILES_PLE,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        scalarU32("m_rows"),
                        scalarU32("hc"),
                        scalarU32("hidden"),
                        scalarF32("eps"),
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = SUPPORTED_HIDDEN,
                    .cpp_symbol = "HcMixCore",
                    .cpp_header = "hc/hc_mix_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                HC_MIX_SMEM_BYTES,
                refStub("hc_mix_core"),
                METAL_ONLY_BACKEND,
                .{ .in = &loader_node, .store = &store_node },
                makeMapSlots(&TILES_PLE, VT_BF16, VT_BF16),
            ),
        },
    };
}

pub const graph_ple_conv_bf16 = makePleConvGraph();
pub const graph_hc_mix_bf16 = makeHcMixGraph();

// =============================================================================
// 10. Affine Q8-G64 Prefill HC Cores (4 Norm+Inject + 1 NAX Up+Mix = 5 graphs, any M >= 1)
// =============================================================================

pub const HcAffineQ8G64PrefillNormParams = params.HostParamsType(graph_hc_affine_q8g64_prefill_norm_noinj.single);
pub const HcAffineQ8G64PrefillUpMixParams = params.HostParamsType(graph_hc_affine_q8g64_prefill_upmix.single);

const SMEM_AFFINE_Q8G64_PREFILL_NORM = [_]c.SmemArrayDecl{
    .{ .name = "partial", .elem_type = .f32, .count = 32 },
    .{ .name = "ipart", .elem_type = .f32, .count = 64 },
};

const SMEM_AFFINE_Q8G64_PREFILL_UPMIX = [_]c.SmemArrayDecl{
    .{ .name = "ws", .elem_type = .bf16, .count = 64 * AFFINE_Q8G64_PREFILL_UPMIX_BKP },
    .{ .name = "half01", .elem_type = .bf16, .count = 64 * AFFINE_Q8G64_PREFILL_UPMIX_H_TILE },
};

fn makeHcAffineQ8G64PrefillNormGraph(
    comptime with_write: bool,
    comptime with_inj: bool,
) tree.Graph {
    const id_wr = if (with_write) "_write" else "";
    const id_inj = if (with_inj) "_inj" else "_noinj";
    const id = "hc_affine_q8g64_prefill_norm" ++ id_wr ++ id_inj;
    const sym_wr = if (with_write) "Write" else "NoWrite";
    const sym_inj = if (with_inj) "WithInj" else "NoInj";
    const loader_sym = "HcAffinePrefillNorm" ++ sym_wr ++ sym_inj ++ "Loader";
    const store_sym = "HcAffinePrefillNorm" ++ sym_wr ++ sym_inj ++ "Store";

    const ops_base = [_]c.OperandDecl{
        roBuf("h_in", VT_BF16),
        roBuf("norm_w", VT_BF16),
    };
    const ops_inj = [_]c.OperandDecl{
        roBuf("inject_w", VT_U32),
        roBuf("inject_s", VT_BF16),
        roBuf("inject_b", VT_BF16),
        roBuf("sigtab", VT_BF16),
    };
    const ops_wr = [_]c.OperandDecl{
        roBuf("prev_out", VT_BF16),
        roBuf("prev_inj", VT_BF16),
    };
    const in_ops: []const c.OperandDecl = if (with_write and with_inj)
        &(ops_base ++ ops_inj ++ ops_wr)
    else if (with_write)
        &(ops_base ++ ops_wr)
    else if (with_inj)
        &(ops_base ++ ops_inj)
    else
        &ops_base;

    const out_base = [_]c.OperandDecl{woBuf("xn", VT_BF16)};
    const out_wr = [_]c.OperandDecl{woBuf("h_next", VT_BF16)};
    const out_inj = [_]c.OperandDecl{woBuf("inj", VT_BF16)};
    const out_ops: []const c.OperandDecl = if (with_write and with_inj)
        &(out_base ++ out_wr ++ out_inj)
    else if (with_write)
        &(out_base ++ out_wr)
    else if (with_inj)
        &(out_base ++ out_inj)
    else
        &out_base;

    const loader_node = comptime tree.KernelNode.init(
        id ++ "_loader",
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_L1,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = in_ops,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = SUPPORTED_K,
            .cpp_symbol = loader_sym,
            .cpp_header = "hc/hc_affine_q8g64_prefill_norm_core.qkh.hpp",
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
            .supported_tiles = &TILES_L1,
            .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = out_ops,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = SUPPORTED_K,
            .cpp_symbol = store_sym,
            .cpp_header = "hc/hc_affine_q8g64_prefill_norm_core.qkh.hpp",
        },
        refStub(id ++ "_store"),
        METAL_ONLY_BACKEND,
        null,
        null,
    );

    return .{
        .single = .{
            .map = tree.MapCore.initTypedSmem(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILES_L1,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{scalarF32("eps")},
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = SUPPORTED_K,
                    .cpp_symbol = "HcAffineQ8G64PrefillNormCore",
                    .cpp_header = "hc/hc_affine_q8g64_prefill_norm_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                &SMEM_AFFINE_Q8G64_PREFILL_NORM,
                .minimal_tidx,
                refStub("hc_affine_q8g64_prefill_norm_core"),
                METAL_ONLY_BACKEND,
                .{ .in = &loader_node, .store = &store_node },
                makeMapSlots(&TILES_L1, VT_BF16, VT_BF16),
            ),
        },
    };
}

fn makeHcAffineQ8G64PrefillUpMixGraph() tree.Graph {
    const tiles = [_]c.TileShape{.{ .m = AFFINE_Q8G64_PREFILL_UPMIX_BM, .n = AFFINE_Q8G64_PREFILL_UPMIX_H_TILE, .k = SUPPORTED_N_DOWN }};
    const id = "hc_affine_q8g64_prefill_upmix";
    const in_ops = [_]c.OperandDecl{
        roBuf("act", VT_BF16),
        roBuf("up_w", VT_U32),
        roBuf("up_s", VT_BF16),
        roBuf("up_b", VT_BF16),
        roBuf("xn", VT_BF16),
        roBuf("sigtab", VT_BF16),
    };
    const out_ops = [_]c.OperandDecl{woBuf("mixed", VT_BF16)};

    const loader_node = comptime tree.KernelNode.init(
        id ++ "_loader",
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &tiles,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &in_ops,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = AFFINE_Q8G64_PREFILL_UPMIX_BM,
            .block_k = SUPPORTED_N_DOWN,
            .cpp_symbol = "HcAffineQ8PrefillUpMixLoader",
            .cpp_header = "hc/hc_affine_q8g64_prefill_upmix_core.qkh.hpp",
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
            .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &out_ops,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = AFFINE_Q8G64_PREFILL_UPMIX_BM,
            .block_k = SUPPORTED_N_DOWN,
            .cpp_symbol = "HcAffineQ8PrefillUpMixStore",
            .cpp_header = "hc/hc_affine_q8g64_prefill_upmix_core.qkh.hpp",
        },
        refStub(id ++ "_store"),
        METAL_ONLY_BACKEND,
        null,
        null,
    );

    return .{
        .single = .{
            .map = tree.MapCore.initTypedSmem(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &tiles,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{scalarU32("m_rows")},
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = AFFINE_Q8G64_PREFILL_UPMIX_BM,
                    .block_k = SUPPORTED_N_DOWN,
                    .cpp_symbol = "HcAffineQ8G64PrefillUpMixCore",
                    .cpp_header = "hc/hc_affine_q8g64_prefill_upmix_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                &SMEM_AFFINE_Q8G64_PREFILL_UPMIX,
                .minimal_tidx,
                refStub("hc_affine_q8g64_prefill_upmix_core"),
                METAL_ONLY_BACKEND,
                .{ .in = &loader_node, .store = &store_node },
                makeMapSlots(&tiles, VT_BF16, VT_BF16),
            ),
        },
    };
}

pub const graph_hc_affine_q8g64_prefill_norm_noinj = makeHcAffineQ8G64PrefillNormGraph(false, false);
pub const graph_hc_affine_q8g64_prefill_norm_inj = makeHcAffineQ8G64PrefillNormGraph(false, true);
pub const graph_hc_affine_q8g64_prefill_norm_write_noinj = makeHcAffineQ8G64PrefillNormGraph(true, false);
pub const graph_hc_affine_q8g64_prefill_norm_write_inj = makeHcAffineQ8G64PrefillNormGraph(true, true);
pub const graph_hc_affine_q8g64_prefill_upmix = makeHcAffineQ8G64PrefillUpMixGraph();

pub const ple_ext_graphs = @import("ple_ext_graphs.zig");
pub const unified_graphs = @import("unified_graphs.zig");

// ── Package D legacy HC plugin cores (`HC_MODE 21, 22, 23, 8, 3`) ─────────
pub const SMALLM_NORM_QUANT_NOINJ_SMEM_BYTES: u32 = 32;
pub const SMALLM_NORM_QUANT_INJ_SMEM_BYTES: u32 = 160;
pub const SMALLM_DOWN_BM32_SMEM_BYTES: u32 = (4 * 32 + 4 * 32) * 4; // 1024
pub const SMALLM_DOWN_BM64_SMEM_BYTES: u32 = (4 * 64 + 4 * 32) * 4; // 1536
pub const NORM_ROT_DOWN_BM1_SMEM_BYTES: u32 = 1 * 4 * 4 + 1 * SUPPORTED_HIDDEN * 2; // 4112
pub const NORM_ROT_DOWN_BM2_SMEM_BYTES: u32 = 2 * 4 * 4 + 2 * SUPPORTED_HIDDEN * 2; // 8224
pub const SILU_ROT_UP_MIX2_BM1_SMEM_BYTES: u32 = 1 * 256 * 2; // 512
pub const SILU_ROT_UP_MIX2_BM4_SMEM_BYTES: u32 = 4 * 256 * 2; // 2048

fn makeHcSmallMNormQuantGraph(comptime with_write: bool, comptime with_inj: bool) tree.Graph {
    const id_str = if (with_write)
        (if (with_inj) "hc_smallm_norm_quant_write_inj_bf16" else "hc_smallm_norm_quant_write_bf16")
    else
        (if (with_inj) "hc_smallm_norm_quant_inj_bf16" else "hc_smallm_norm_quant_bf16");
    const loader_sym = if (with_write)
        (if (with_inj) "HcSmallMNormQuantWriteInjLoader" else "HcSmallMNormQuantWriteNoInjLoader")
    else
        (if (with_inj) "HcSmallMNormQuantNoWriteInjLoader" else "HcSmallMNormQuantNoWriteNoInjLoader");
    const store_sym = if (with_write)
        (if (with_inj) "HcSmallMNormQuantWriteInjStore" else "HcSmallMNormQuantWriteNoInjStore")
    else
        (if (with_inj) "HcSmallMNormQuantNoWriteInjStore" else "HcSmallMNormQuantNoWriteNoInjStore");
    const in_ops_00 = [_]c.OperandDecl{ roBuf("h_in", VT_BF16), roBuf("norm_w", VT_BF16) };
    const in_ops_01 = [_]c.OperandDecl{ roBuf("h_in", VT_BF16), roBuf("norm_w", VT_BF16), roBuf("inj_w", VT_BF16) };
    const in_ops_10 = [_]c.OperandDecl{ roBuf("h_in", VT_BF16), roBuf("norm_w", VT_BF16), roBuf("prev_out", VT_BF16), roBuf("prev_inj", VT_BF16) };
    const in_ops_11 = [_]c.OperandDecl{ roBuf("h_in", VT_BF16), roBuf("norm_w", VT_BF16), roBuf("inj_w", VT_BF16), roBuf("prev_out", VT_BF16), roBuf("prev_inj", VT_BF16) };
    const out_ops_00 = [_]c.OperandDecl{ woBuf("inv_rms", VT_F32), woBuf("xq", VT_I8), woBuf("xs", VT_F32) };
    const out_ops_01 = [_]c.OperandDecl{ woBuf("inv_rms", VT_F32), woBuf("xq", VT_I8), woBuf("xs", VT_F32), woBuf("inj_part", VT_F32) };
    const out_ops_10 = [_]c.OperandDecl{ woBuf("h_next", VT_BF16), woBuf("inv_rms", VT_F32), woBuf("xq", VT_I8), woBuf("xs", VT_F32) };
    const out_ops_11 = [_]c.OperandDecl{ woBuf("h_next", VT_BF16), woBuf("inv_rms", VT_F32), woBuf("xq", VT_I8), woBuf("xs", VT_F32), woBuf("inj_part", VT_F32) };
    const in_ops: []const c.OperandDecl = if (with_write) (if (with_inj) &in_ops_11 else &in_ops_10) else (if (with_inj) &in_ops_01 else &in_ops_00);
    const out_ops: []const c.OperandDecl = if (with_write) (if (with_inj) &out_ops_11 else &out_ops_10) else (if (with_inj) &out_ops_01 else &out_ops_00);
    const loader_node = comptime tree.KernelNode.init(
        id_str ++ "_loader",
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_PLE,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = in_ops,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = SUPPORTED_K,
            .cpp_symbol = loader_sym,
            .cpp_header = "hc/hc_smallm_norm_quant_core.qkh.hpp",
        },
        refStub(id_str ++ "_loader"),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
    const store_node = comptime tree.KernelNode.init(
        id_str ++ "_store",
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_PLE,
            .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = out_ops,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = SUPPORTED_K,
            .cpp_symbol = store_sym,
            .cpp_header = "hc/hc_smallm_norm_quant_core.qkh.hpp",
        },
        refStub(id_str ++ "_store"),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id_str,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILES_PLE,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{scalarU32("m_rows")},
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = SUPPORTED_K,
                    .cpp_symbol = "HcSmallMNormQuantCore",
                    .cpp_header = "hc/hc_smallm_norm_quant_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                if (with_inj) SMALLM_NORM_QUANT_INJ_SMEM_BYTES else SMALLM_NORM_QUANT_NOINJ_SMEM_BYTES,
                refStub("hc_smallm_norm_quant_core"),
                METAL_ONLY_BACKEND,
                .{ .in = &loader_node, .store = &store_node },
                makeMapSlots(&TILES_PLE, VT_BF16, VT_F32),
            ),
        },
    };
}

fn makeHcSmallMDownSplitKF16Graph(comptime bm: u32, comptime split_k: u32) tree.Graph {
    const id_str = switch (split_k) {
        0 => if (bm == 32) "hc_smallm_down_splitk_f16_bm32" else "hc_smallm_down_splitk_f16_bm64",
        16 => if (bm == 32) "hc_smallm_down_splitk_f16_bm32_sk16" else "hc_smallm_down_splitk_f16_bm64_sk16",
        8 => if (bm == 64) "hc_smallm_down_splitk_f16_bm64_sk8" else @compileError("unsupported bm for sk8"),
        else => @compileError("unsupported split_k"),
    };
    const loader_sym = switch (split_k) {
        0 => if (bm == 32) "HcSmallMDownSplitKBm32Bn32Nsg4Loader" else "HcSmallMDownSplitKBm64Bn32Nsg4Loader",
        16 => if (bm == 32) "HcSmallMDownSplitKBm32Bn32Nsg4Sk16Loader" else "HcSmallMDownSplitKBm64Bn32Nsg4Sk16Loader",
        8 => "HcSmallMDownSplitKBm64Bn32Nsg4Sk8Loader",
        else => @compileError("unsupported split_k"),
    };
    const store_sym = if (bm == 32) "HcSmallMDownSplitKBm32Bn32F16Store" else "HcSmallMDownSplitKBm64Bn32F16Store";
    const core_ops_dyn = [_]c.OperandDecl{ scalarU32("m_rows"), scalarU32("split_k") };
    const core_ops_fix = [_]c.OperandDecl{scalarU32("m_rows")};
    const core_ops: []const c.OperandDecl = if (split_k == 0) &core_ops_dyn else &core_ops_fix;
    const in_ops = [_]c.OperandDecl{
        roBuf("xq", VT_I8),
        roBuf("xs", VT_F32),
        roBuf("down_q", VT_I8),
        roBuf("down_s", VT_F32),
    };
    const out_ops = [_]c.OperandDecl{woBuf("down_part", VT_F16)};
    const loader_node = comptime tree.KernelNode.init(
        id_str ++ "_loader",
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_PLE,
            .type_pairs = &.{.{ .in = VT_I8, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &in_ops,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = bm,
            .block_k = SUPPORTED_K,
            .cpp_symbol = loader_sym,
            .cpp_header = "hc/hc_smallm_down_splitk_core.qkh.hpp",
        },
        refStub(id_str ++ "_loader"),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
    const store_node = comptime tree.KernelNode.init(
        id_str ++ "_store",
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_PLE,
            .type_pairs = &.{.{ .in = VT_F32, .out = VT_F16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &out_ops,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = bm,
            .block_k = SUPPORTED_N_DOWN,
            .cpp_symbol = store_sym,
            .cpp_header = "hc/hc_smallm_down_splitk_core.qkh.hpp",
        },
        refStub(id_str ++ "_store"),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id_str,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILES_PLE,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = core_ops,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = bm,
                    .block_k = SUPPORTED_K,
                    .cpp_symbol = "HcSmallMDownSplitKCore",
                    .cpp_header = "hc/hc_smallm_down_splitk_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                if (bm == 32) SMALLM_DOWN_BM32_SMEM_BYTES else SMALLM_DOWN_BM64_SMEM_BYTES,
                refStub("hc_smallm_down_splitk_core"),
                METAL_ONLY_BACKEND,
                .{ .in = &loader_node, .store = &store_node },
                makeMapSlots(&TILES_PLE, VT_I8, VT_F16),
            ),
        },
    };
}

fn makeHcSmallMSiluQuantRfF16Graph(comptime with_inj: bool, comptime sk_cnt: u32) tree.Graph {
    const id_str = if (with_inj)
        (if (sk_cnt == 0) "hc_smallm_silu_quant_rf_inj_f16" else @compileError("unsupported fixed sk_cnt for inj"))
    else
        (if (sk_cnt == 16) "hc_smallm_silu_quant_rf_sk16_f16" else "hc_smallm_silu_quant_rf_f16");
    const loader_sym = if (with_inj)
        "HcSmallMSiluQuantRfInjLoader"
    else
        (if (sk_cnt == 16) "HcSmallMSiluQuantRfNoInjSk16Loader" else "HcSmallMSiluQuantRfNoInjLoader");
    const store_sym = if (with_inj) "HcSmallMSiluQuantRfInjStore" else "HcSmallMSiluQuantRfNoInjStore";
    const core_ops_dyn = [_]c.OperandDecl{ scalarU32("m_rows"), scalarU32("sk_cnt") };
    const core_ops_fixed = [_]c.OperandDecl{scalarU32("m_rows")};
    const in_ops_0 = [_]c.OperandDecl{roBuf("down_part", VT_F16)};
    const in_ops_1 = [_]c.OperandDecl{ roBuf("down_part", VT_F16), roBuf("inj_part", VT_F32) };
    const out_ops_0 = [_]c.OperandDecl{ woBuf("act_q", VT_I8), woBuf("act_s", VT_F32) };
    const out_ops_1 = [_]c.OperandDecl{ woBuf("act_q", VT_I8), woBuf("act_s", VT_F32), woBuf("inj", VT_BF16) };
    const loader_node = comptime tree.KernelNode.init(
        id_str ++ "_loader",
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_PLE,
            .type_pairs = &.{.{ .in = VT_F16, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = if (with_inj) &in_ops_1 else &in_ops_0,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = SUPPORTED_N_DOWN,
            .cpp_symbol = loader_sym,
            .cpp_header = "hc/hc_smallm_silu_quant_rf_core.qkh.hpp",
        },
        refStub(id_str ++ "_loader"),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
    const store_node = comptime tree.KernelNode.init(
        id_str ++ "_store",
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_PLE,
            .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = if (with_inj) &out_ops_1 else &out_ops_0,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = SUPPORTED_N_DOWN,
            .cpp_symbol = store_sym,
            .cpp_header = "hc/hc_smallm_silu_quant_rf_core.qkh.hpp",
        },
        refStub(id_str ++ "_store"),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id_str,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILES_PLE,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = if (sk_cnt > 0) &core_ops_fixed else &core_ops_dyn,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = SUPPORTED_N_DOWN,
                    .cpp_symbol = "HcSmallMSiluQuantRfCore",
                    .cpp_header = "hc/hc_smallm_silu_quant_rf_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                0,
                refStub("hc_smallm_silu_quant_rf_core"),
                METAL_ONLY_BACKEND,
                .{ .in = &loader_node, .store = &store_node },
                makeMapSlots(&TILES_PLE, VT_F16, VT_F32),
            ),
        },
    };
}

fn makeHcNormRotDownGraph(comptime bm: u32, comptime with_write: bool) tree.Graph {
    const id_str = if (with_write)
        (if (bm == 1) "hc_norm_rot_down_write_bm1_bf16" else "hc_norm_rot_down_write_bm2_bf16")
    else
        (if (bm == 1) "hc_norm_rot_down_bm1_bf16" else "hc_norm_rot_down_bm2_bf16");
    const loader_sym = if (with_write)
        (if (bm == 1) "HcNormRotDownBm1WriteLoader" else "HcNormRotDownBm2WriteLoader")
    else
        (if (bm == 1) "HcNormRotDownBm1NoWriteLoader" else "HcNormRotDownBm2NoWriteLoader");
    const store_sym = if (with_write) "HcNormRotDownWriteStore" else "HcNormRotDownNoWriteStore";
    const in_ops_0 = [_]c.OperandDecl{
        roBuf("h_in", VT_BF16),
        roBuf("norm_w", VT_BF16),
        roBuf("down_q", VT_I8),
        roBuf("down_s", VT_F32),
        roBuf("inj_w", VT_BF16),
    };
    const in_ops_1 = [_]c.OperandDecl{
        roBuf("h_in", VT_BF16),
        roBuf("norm_w", VT_BF16),
        roBuf("down_q", VT_I8),
        roBuf("down_s", VT_F32),
        roBuf("inj_w", VT_BF16),
        roBuf("prev_out", VT_BF16),
        roBuf("prev_inj", VT_BF16),
    };
    const out_ops_0 = [_]c.OperandDecl{ woBuf("n4", VT_BF16), woBuf("down_part", VT_F32), woBuf("inj_part", VT_F32) };
    const out_ops_1 = [_]c.OperandDecl{ woBuf("h_next", VT_BF16), woBuf("n4", VT_BF16), woBuf("down_part", VT_F32), woBuf("inj_part", VT_F32) };
    const loader_node = comptime tree.KernelNode.init(
        id_str ++ "_loader",
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_PLE,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = if (with_write) &in_ops_1 else &in_ops_0,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = bm,
            .block_k = SUPPORTED_K,
            .cpp_symbol = loader_sym,
            .cpp_header = "hc/hc_norm_rot_down_core.qkh.hpp",
        },
        refStub(id_str ++ "_loader"),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
    const store_node = comptime tree.KernelNode.init(
        id_str ++ "_store",
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_PLE,
            .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = if (with_write) &out_ops_1 else &out_ops_0,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = bm,
            .block_k = SUPPORTED_N_DOWN,
            .cpp_symbol = store_sym,
            .cpp_header = "hc/hc_norm_rot_down_core.qkh.hpp",
        },
        refStub(id_str ++ "_store"),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id_str,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILES_PLE,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{scalarU32("m_rows")},
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = bm,
                    .block_k = SUPPORTED_K,
                    .cpp_symbol = "HcNormRotDownCore",
                    .cpp_header = "hc/hc_norm_rot_down_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                if (bm == 1) NORM_ROT_DOWN_BM1_SMEM_BYTES else NORM_ROT_DOWN_BM2_SMEM_BYTES,
                refStub("hc_norm_rot_down_core"),
                METAL_ONLY_BACKEND,
                .{ .in = &loader_node, .store = &store_node },
                makeMapSlots(&TILES_PLE, VT_BF16, VT_F32),
            ),
        },
    };
}

fn makeHcSiluRotUpMix2Graph(comptime bm: u32, comptime with_inj: bool) tree.Graph {
    const id_str = if (with_inj)
        (if (bm == 1) "hc_silu_rot_up_mix2_inj_bm1_bf16" else "hc_silu_rot_up_mix2_inj_bm4_bf16")
    else
        (if (bm == 1) "hc_silu_rot_up_mix2_bm1_bf16" else "hc_silu_rot_up_mix2_bm4_bf16");
    const loader_sym = if (with_inj)
        (if (bm == 1) "HcSiluRotUpMix2Bm1InjLoader" else "HcSiluRotUpMix2Bm4InjLoader")
    else
        (if (bm == 1) "HcSiluRotUpMix2Bm1NoInjLoader" else "HcSiluRotUpMix2Bm4NoInjLoader");
    const store_sym = if (with_inj) "HcSiluRotUpMix2InjStore" else "HcSiluRotUpMix2NoInjStore";
    const in_ops_0 = [_]c.OperandDecl{ roBuf("down_part", VT_F32), roBuf("up_q", VT_I8), roBuf("up_s", VT_F32), roBuf("n4", VT_BF16) };
    const in_ops_1 = [_]c.OperandDecl{ roBuf("down_part", VT_F32), roBuf("up_q", VT_I8), roBuf("up_s", VT_F32), roBuf("n4", VT_BF16), roBuf("inj_part", VT_F32) };
    const out_ops_0 = [_]c.OperandDecl{woBuf("mixed", VT_BF16)};
    const out_ops_1 = [_]c.OperandDecl{ woBuf("mixed", VT_BF16), woBuf("inj", VT_BF16) };
    const loader_node = comptime tree.KernelNode.init(
        id_str ++ "_loader",
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_PLE,
            .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = if (with_inj) &in_ops_1 else &in_ops_0,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = bm,
            .block_k = SUPPORTED_N_DOWN,
            .cpp_symbol = loader_sym,
            .cpp_header = "hc/hc_silu_rot_up_mix2_core.qkh.hpp",
        },
        refStub(id_str ++ "_loader"),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
    const store_node = comptime tree.KernelNode.init(
        id_str ++ "_store",
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_PLE,
            .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = if (with_inj) &out_ops_1 else &out_ops_0,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = bm,
            .block_k = SUPPORTED_HIDDEN,
            .cpp_symbol = store_sym,
            .cpp_header = "hc/hc_silu_rot_up_mix2_core.qkh.hpp",
        },
        refStub(id_str ++ "_store"),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id_str,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILES_PLE,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{scalarU32("m_rows")},
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = bm,
                    .block_k = SUPPORTED_N_DOWN,
                    .cpp_symbol = "HcSiluRotUpMix2Core",
                    .cpp_header = "hc/hc_silu_rot_up_mix2_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                if (bm == 1) SILU_ROT_UP_MIX2_BM1_SMEM_BYTES else SILU_ROT_UP_MIX2_BM4_SMEM_BYTES,
                refStub("hc_silu_rot_up_mix2_core"),
                METAL_ONLY_BACKEND,
                .{ .in = &loader_node, .store = &store_node },
                makeMapSlots(&TILES_PLE, VT_F32, VT_BF16),
            ),
        },
    };
}

pub const graph_hc_smallm_norm_quant_bf16 = makeHcSmallMNormQuantGraph(false, false);
pub const graph_hc_smallm_norm_quant_inj_bf16 = makeHcSmallMNormQuantGraph(false, true);
pub const graph_hc_smallm_norm_quant_write_bf16 = makeHcSmallMNormQuantGraph(true, false);
pub const graph_hc_smallm_norm_quant_write_inj_bf16 = makeHcSmallMNormQuantGraph(true, true);
pub const graph_hc_smallm_down_splitk_f16_bm32 = makeHcSmallMDownSplitKF16Graph(32, 0);
pub const graph_hc_smallm_down_splitk_f16_bm64 = makeHcSmallMDownSplitKF16Graph(64, 0);
pub const graph_hc_smallm_down_splitk_f16_bm32_sk16 = makeHcSmallMDownSplitKF16Graph(32, 16);
pub const graph_hc_smallm_down_splitk_f16_bm64_sk16 = makeHcSmallMDownSplitKF16Graph(64, 16);
pub const graph_hc_smallm_down_splitk_f16_bm64_sk8 = makeHcSmallMDownSplitKF16Graph(64, 8);
pub const graph_hc_smallm_silu_quant_rf_f16 = makeHcSmallMSiluQuantRfF16Graph(false, 0);
pub const graph_hc_smallm_silu_quant_rf_sk16_f16 = makeHcSmallMSiluQuantRfF16Graph(false, 16);
pub const graph_hc_smallm_silu_quant_rf_inj_f16 = makeHcSmallMSiluQuantRfF16Graph(true, 0);
pub const graph_hc_norm_rot_down_bm1_bf16 = makeHcNormRotDownGraph(1, false);
pub const graph_hc_norm_rot_down_bm2_bf16 = makeHcNormRotDownGraph(2, false);
pub const graph_hc_norm_rot_down_write_bm1_bf16 = makeHcNormRotDownGraph(1, true);
pub const graph_hc_norm_rot_down_write_bm2_bf16 = makeHcNormRotDownGraph(2, true);
pub const graph_hc_silu_rot_up_mix2_bm1_bf16 = makeHcSiluRotUpMix2Graph(1, false);
pub const graph_hc_silu_rot_up_mix2_bm4_bf16 = makeHcSiluRotUpMix2Graph(4, false);
pub const graph_hc_silu_rot_up_mix2_inj_bm1_bf16 = makeHcSiluRotUpMix2Graph(1, true);
pub const graph_hc_silu_rot_up_mix2_inj_bm4_bf16 = makeHcSiluRotUpMix2Graph(4, true);

pub const HcSmallMNormQuantParams = params.HostParamsType(graph_hc_smallm_norm_quant_bf16.single);
pub const HcSmallMDownSplitKParams = params.HostParamsType(graph_hc_smallm_down_splitk_f16_bm32.single);
pub const HcSmallMDownSplitKFixedParams = params.HostParamsType(graph_hc_smallm_down_splitk_f16_bm32_sk16.single);
pub const HcSmallMSiluQuantRfParams = params.HostParamsType(graph_hc_smallm_silu_quant_rf_f16.single);
pub const HcSmallMSiluQuantRfFixedParams = params.HostParamsType(graph_hc_smallm_silu_quant_rf_sk16_f16.single);
pub const HcNormRotDownParams = params.HostParamsType(graph_hc_norm_rot_down_bm1_bf16.single);
pub const HcSiluRotUpMix2Params = params.HostParamsType(graph_hc_silu_rot_up_mix2_bm1_bf16.single);

const SERVED_GRAPHS = [_]GraphEntry{
    .{ .graph = graph_hc_l1_fast_noinj_row0 },
    .{ .graph = graph_hc_l1_fast_noinj_row1 },
    .{ .graph = graph_hc_l1_fast_inj_row0 },
    .{ .graph = graph_hc_l1_fast_inj_row1 },
    .{ .graph = graph_hc_l1_fast_write_noinj_row0 },
    .{ .graph = graph_hc_l1_fast_write_noinj_row1 },
    .{ .graph = graph_hc_l1_fast_write_inj_row0 },
    .{ .graph = graph_hc_l1_fast_write_inj_row1 },
    .{ .graph = graph_hc_l2_u2v_bm1 },
    .{ .graph = graph_hc_l2_u2v_bm2 },
    .{ .graph = graph_hc_l2_u2v_bm3 },
    .{ .graph = graph_hc_l2_u2v_bm4 },
    .{ .graph = graph_hc_l2_u2v_bm5 },
    .{ .graph = graph_hc_l2_u2v_bm6 },
    .{ .graph = graph_hc_l2_u2v_bm7 },
    .{ .graph = graph_hc_l2_u2v_bm8 },
    .{ .graph = graph_hc_l2_u2v_bm1_inj },
    .{ .graph = graph_hc_l2_u2v_bm2_inj },
    .{ .graph = graph_hc_l2_u2v_bm3_inj },
    .{ .graph = graph_hc_l2_u2v_bm4_inj },
    .{ .graph = graph_hc_l2_u2v_bm5_inj },
    .{ .graph = graph_hc_l2_u2v_bm6_inj },
    .{ .graph = graph_hc_l2_u2v_bm7_inj },
    .{ .graph = graph_hc_l2_u2v_bm8_inj },
    .{ .graph = graph_hc_prefill_down_split_inj_f16 },
    .{ .graph = graph_hc_prefill_write_down_split_inj_f16 },
    .{ .graph = graph_hc_prefill_down_split_noinj_f16 },
    .{ .graph = graph_hc_silu_quant_rf_part_inj_f16 },
    .{ .graph = graph_hc_silu_quant_rf_part_f16 },
    .{ .graph = graph_hc_up_mix_prefill_from_h_bn128_swz1 },
    .{ .graph = graph_hc_up_mix_prefill_from_h_bn32_swz0 },
    .{ .graph = graph_ple_gate_norm_joined_bf16 },
    .{ .graph = graph_ple_dilated_conv_add_bf16 },
    .{ .graph = graph_ple_dilated_conv_add_noprev_bf16 },
    .{ .graph = graph_ple_gate_norm_conv_add_v2_bf16 },
    .{ .graph = graph_ple_gate_norm_conv_add_v2_write_bf16 },
    .{ .graph = graph_hc_affine_q8g64_l1_noinj_rps1 },
    .{ .graph = graph_hc_affine_q8g64_l1_noinj_rps2 },
    .{ .graph = graph_hc_affine_q8g64_l1_noinj_rps4 },
    .{ .graph = graph_hc_affine_q8g64_l1_inj_rps1 },
    .{ .graph = graph_hc_affine_q8g64_l1_inj_rps2 },
    .{ .graph = graph_hc_affine_q8g64_l1_inj_rps4 },
    .{ .graph = graph_hc_affine_q8g64_l1_write_noinj_rps1 },
    .{ .graph = graph_hc_affine_q8g64_l1_write_noinj_rps2 },
    .{ .graph = graph_hc_affine_q8g64_l1_write_noinj_rps4 },
    .{ .graph = graph_hc_affine_q8g64_l1_write_inj_rps1 },
    .{ .graph = graph_hc_affine_q8g64_l1_write_inj_rps2 },
    .{ .graph = graph_hc_affine_q8g64_l1_write_inj_rps4 },
    .{ .graph = graph_hc_affine_q8g64_l2_noinj_no32 },
    .{ .graph = graph_hc_affine_q8g64_l2_noinj_no64 },
    .{ .graph = graph_hc_affine_q8g64_l2_noinj_no128 },
    .{ .graph = graph_hc_affine_q8g64_l2_inj_no32 },
    .{ .graph = graph_hc_affine_q8g64_l2_inj_no64 },
    .{ .graph = graph_hc_affine_q8g64_l2_inj_no128 },
    .{ .graph = graph_ple_conv_bf16 },
    .{ .graph = graph_hc_mix_bf16, .unserved_math_mode = "fast" },
    .{ .graph = graph_hc_affine_q8g64_prefill_norm_noinj },
    .{ .graph = graph_hc_affine_q8g64_prefill_norm_inj },
    .{ .graph = graph_hc_affine_q8g64_prefill_norm_write_noinj },
    .{ .graph = graph_hc_affine_q8g64_prefill_norm_write_inj },
    .{ .graph = graph_hc_affine_q8g64_prefill_upmix },
    .{ .graph = graph_hc_smallm_norm_quant_bf16 },
    .{ .graph = graph_hc_smallm_norm_quant_inj_bf16 },
    .{ .graph = graph_hc_smallm_norm_quant_write_bf16 },
    .{ .graph = graph_hc_smallm_norm_quant_write_inj_bf16 },
    .{ .graph = graph_hc_smallm_down_splitk_f16_bm32 },
    .{ .graph = graph_hc_smallm_down_splitk_f16_bm64 },
    .{ .graph = graph_hc_smallm_down_splitk_f16_bm32_sk16 },
    .{ .graph = graph_hc_smallm_down_splitk_f16_bm64_sk16 },
    .{ .graph = graph_hc_smallm_down_splitk_f16_bm64_sk8 },
    .{ .graph = graph_hc_smallm_silu_quant_rf_f16 },
    .{ .graph = graph_hc_smallm_silu_quant_rf_sk16_f16 },
    .{ .graph = graph_hc_smallm_silu_quant_rf_inj_f16 },
    .{ .graph = graph_hc_norm_rot_down_bm1_bf16 },
    .{ .graph = graph_hc_norm_rot_down_bm2_bf16 },
    .{ .graph = graph_hc_norm_rot_down_write_bm1_bf16 },
    .{ .graph = graph_hc_norm_rot_down_write_bm2_bf16 },
    .{ .graph = graph_hc_silu_rot_up_mix2_bm1_bf16 },
    .{ .graph = graph_hc_silu_rot_up_mix2_bm4_bf16 },
    .{ .graph = graph_hc_silu_rot_up_mix2_inj_bm1_bf16 },
    .{ .graph = graph_hc_silu_rot_up_mix2_inj_bm4_bf16 },
};

pub const GRAPHS = SERVED_GRAPHS ++ blk: {
    var ext: [ple_ext_graphs.GRAPHS.len + unified_graphs.GRAPHS.len]GraphEntry = undefined;
    for (ple_ext_graphs.GRAPHS, 0..) |e, i| {
        ext[i] = .{ .graph = e.graph, .unserved_math_mode = e.unserved_math_mode };
    }
    for (unified_graphs.GRAPHS, 0..) |e, i| {
        ext[ple_ext_graphs.GRAPHS.len + i] = .{ .graph = e.graph, .unserved_math_mode = e.unserved_math_mode };
    }
    break :blk ext;
};

comptime {
    const param_checks = [_]struct { g: tree.Graph, sz: usize }{
        .{ .g = graph_ple_gate_norm_joined_bf16, .sz = @sizeOf(PleGateNormParams) },
        .{ .g = graph_ple_dilated_conv_add_bf16, .sz = @sizeOf(PleDilatedConvAddParams) },
        .{ .g = graph_ple_dilated_conv_add_noprev_bf16, .sz = @sizeOf(PleDilatedConvAddParams) },
        .{ .g = graph_ple_gate_norm_conv_add_v2_bf16, .sz = @sizeOf(PleGateNormConvAddV2Params) },
        .{ .g = graph_ple_gate_norm_conv_add_v2_write_bf16, .sz = @sizeOf(PleGateNormConvAddV2Params) },
        .{ .g = graph_hc_affine_q8g64_l1_noinj_rps1, .sz = @sizeOf(HcAffineQ8G64L1Params) },
        .{ .g = graph_hc_affine_q8g64_l1_noinj_rps2, .sz = @sizeOf(HcAffineQ8G64L1Params) },
        .{ .g = graph_hc_affine_q8g64_l1_noinj_rps4, .sz = @sizeOf(HcAffineQ8G64L1Params) },
        .{ .g = graph_hc_affine_q8g64_l1_inj_rps1, .sz = @sizeOf(HcAffineQ8G64L1Params) },
        .{ .g = graph_hc_affine_q8g64_l1_inj_rps2, .sz = @sizeOf(HcAffineQ8G64L1Params) },
        .{ .g = graph_hc_affine_q8g64_l1_inj_rps4, .sz = @sizeOf(HcAffineQ8G64L1Params) },
        .{ .g = graph_hc_affine_q8g64_l1_write_noinj_rps1, .sz = @sizeOf(HcAffineQ8G64L1Params) },
        .{ .g = graph_hc_affine_q8g64_l1_write_noinj_rps2, .sz = @sizeOf(HcAffineQ8G64L1Params) },
        .{ .g = graph_hc_affine_q8g64_l1_write_noinj_rps4, .sz = @sizeOf(HcAffineQ8G64L1Params) },
        .{ .g = graph_hc_affine_q8g64_l1_write_inj_rps1, .sz = @sizeOf(HcAffineQ8G64L1Params) },
        .{ .g = graph_hc_affine_q8g64_l1_write_inj_rps2, .sz = @sizeOf(HcAffineQ8G64L1Params) },
        .{ .g = graph_hc_affine_q8g64_l1_write_inj_rps4, .sz = @sizeOf(HcAffineQ8G64L1Params) },
        .{ .g = graph_hc_affine_q8g64_l2_noinj_no32, .sz = @sizeOf(HcAffineQ8G64L2Params) },
        .{ .g = graph_hc_affine_q8g64_l2_noinj_no64, .sz = @sizeOf(HcAffineQ8G64L2Params) },
        .{ .g = graph_hc_affine_q8g64_l2_noinj_no128, .sz = @sizeOf(HcAffineQ8G64L2Params) },
        .{ .g = graph_hc_affine_q8g64_l2_inj_no32, .sz = @sizeOf(HcAffineQ8G64L2Params) },
        .{ .g = graph_hc_affine_q8g64_l2_inj_no64, .sz = @sizeOf(HcAffineQ8G64L2Params) },
        .{ .g = graph_hc_affine_q8g64_l2_inj_no128, .sz = @sizeOf(HcAffineQ8G64L2Params) },
        .{ .g = graph_ple_conv_bf16, .sz = @sizeOf(PleConvParams) },
        .{ .g = graph_hc_mix_bf16, .sz = @sizeOf(HcMixParams) },
        .{ .g = graph_hc_affine_q8g64_prefill_norm_noinj, .sz = @sizeOf(HcAffineQ8G64PrefillNormParams) },
        .{ .g = graph_hc_affine_q8g64_prefill_norm_inj, .sz = @sizeOf(HcAffineQ8G64PrefillNormParams) },
        .{ .g = graph_hc_affine_q8g64_prefill_norm_write_noinj, .sz = @sizeOf(HcAffineQ8G64PrefillNormParams) },
        .{ .g = graph_hc_affine_q8g64_prefill_norm_write_inj, .sz = @sizeOf(HcAffineQ8G64PrefillNormParams) },
        .{ .g = graph_hc_affine_q8g64_prefill_upmix, .sz = @sizeOf(HcAffineQ8G64PrefillUpMixParams) },
        .{ .g = graph_hc_smallm_norm_quant_bf16, .sz = @sizeOf(HcSmallMNormQuantParams) },
        .{ .g = graph_hc_smallm_norm_quant_inj_bf16, .sz = @sizeOf(HcSmallMNormQuantParams) },
        .{ .g = graph_hc_smallm_norm_quant_write_bf16, .sz = @sizeOf(HcSmallMNormQuantParams) },
        .{ .g = graph_hc_smallm_norm_quant_write_inj_bf16, .sz = @sizeOf(HcSmallMNormQuantParams) },
        .{ .g = graph_hc_smallm_down_splitk_f16_bm32, .sz = @sizeOf(HcSmallMDownSplitKParams) },
        .{ .g = graph_hc_smallm_down_splitk_f16_bm64, .sz = @sizeOf(HcSmallMDownSplitKParams) },
        .{ .g = graph_hc_smallm_down_splitk_f16_bm32_sk16, .sz = @sizeOf(HcSmallMDownSplitKFixedParams) },
        .{ .g = graph_hc_smallm_down_splitk_f16_bm64_sk16, .sz = @sizeOf(HcSmallMDownSplitKFixedParams) },
        .{ .g = graph_hc_smallm_down_splitk_f16_bm64_sk8, .sz = @sizeOf(HcSmallMDownSplitKFixedParams) },
        .{ .g = graph_hc_smallm_silu_quant_rf_f16, .sz = @sizeOf(HcSmallMSiluQuantRfParams) },
        .{ .g = graph_hc_smallm_silu_quant_rf_sk16_f16, .sz = @sizeOf(HcSmallMSiluQuantRfFixedParams) },
        .{ .g = graph_hc_smallm_silu_quant_rf_inj_f16, .sz = @sizeOf(HcSmallMSiluQuantRfParams) },
        .{ .g = graph_hc_norm_rot_down_bm1_bf16, .sz = @sizeOf(HcNormRotDownParams) },
        .{ .g = graph_hc_norm_rot_down_bm2_bf16, .sz = @sizeOf(HcNormRotDownParams) },
        .{ .g = graph_hc_norm_rot_down_write_bm1_bf16, .sz = @sizeOf(HcNormRotDownParams) },
        .{ .g = graph_hc_norm_rot_down_write_bm2_bf16, .sz = @sizeOf(HcNormRotDownParams) },
        .{ .g = graph_hc_silu_rot_up_mix2_bm1_bf16, .sz = @sizeOf(HcSiluRotUpMix2Params) },
        .{ .g = graph_hc_silu_rot_up_mix2_bm4_bf16, .sz = @sizeOf(HcSiluRotUpMix2Params) },
        .{ .g = graph_hc_silu_rot_up_mix2_inj_bm1_bf16, .sz = @sizeOf(HcSiluRotUpMix2Params) },
        .{ .g = graph_hc_silu_rot_up_mix2_inj_bm4_bf16, .sz = @sizeOf(HcSiluRotUpMix2Params) },
    };
    for (param_checks) |ck| {
        @setEvalBranchQuota(200_000);
        const abi = params.deriveRootAbiLayout(ck.g.single, .metal);
        if (abi.params_size != ck.sz) {
            @compileError("HC Params ABI size mismatch for " ++ ck.g.single.id());
        }
    }
}

test "hc graphs: all 115 composable KGDAG graphs derive valid Metal 4.0 ABI layouts" {
    inline for (GRAPHS) |entry| {
        const abi = comptime blk: {
            @setEvalBranchQuota(200_000);
            break :blk params.deriveRootAbiLayout(entry.graph.single, .metal);
        };
        try std.testing.expect(abi.buffers.len >= 3);
        try std.testing.expect(abi.params_size >= 4);
    }
}
