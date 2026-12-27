// SPDX-License-Identifier: Apache-2.0
//! Epic `quicksilver-ai/qwen4#208` Slice 4: Unified MoE Decode (`M = 1`) +
//! Verify-Width Expert-Dedup (`M = 2..8` ONLY) KGDAG Graph Definitions (`groups/nax_int8/`).
//!
//! All 16 graphs instantiate 6 canonical composable `MapCore`s across HINT8, HINT4L, and oQ4e:
//!   - Decode (`M = 1`, 0 scalar params, model shapes via Metal `[[function_constant]]`):
//!       1. `nax_int8_moe_unified_decode_s1_hint8_bf16`       (`MoeUnifiedDecodeS1Core`, `Fwht256RotEpilogue`)
//!       2. `nax_int8_moe_unified_decode_s1_hint4l_bf16`      (`MoeUnifiedDecodeS1Core`, `Fwht256RotEpilogue`)
//!       3. `nax_int8_moe_unified_decode_s1_oq4e_bf16`        (`MoeUnifiedDecodeS1Core`, `Bf16IdentityEpilogue`)
//!       4. `nax_int8_moe_unified_mid_fwht256_bf16`           (`MoeUnifiedMidFwht256Core`, `M = 1..8`)
//!       5. `nax_int8_moe_unified_decode_s2_hint8_bf16`       (`MoeUnifiedDecodeS2WsumCore`)
//!       6. `nax_int8_moe_unified_decode_s2_hint4l_bf16`      (`MoeUnifiedDecodeS2WsumCore`)
//!       7. `nax_int8_moe_unified_decode_s2_oq4e_bf16`        (`MoeUnifiedDecodeS2WsumCore`)
//!   - Verify (`M = 2..8` ONLY; S1 & S2 have 0 scalar params via `FC_S1_M`/`FC_S2_M`):
//!       8. `nax_int8_moe_unified_verify_route_pack`          (`MoeVerifyRoutePackCore`, quant-agnostic)
//!       9. `nax_int8_moe_unified_verify_s1_hint8_bf16`       (`MoeUnifiedVerifyS1Core`, `Fwht256RotEpilogue`)
//!      10. `nax_int8_moe_unified_verify_s1_hint4l_bf16`      (`MoeUnifiedVerifyS1Core`, `Fwht256RotEpilogue`)
//!      11. `nax_int8_moe_unified_verify_s1_oq4e_bf16`        (`MoeUnifiedVerifyS1Core`, `Bf16IdentityEpilogue`)
//!      12. `nax_int8_moe_unified_verify_s2_hint8_m2_4_bf16`  (`MoeUnifiedVerifyS2WsumCore`, `P24`, 7.25 KiB)
//!      13. `nax_int8_moe_unified_verify_s2_hint8_m5_8_bf16`  (`MoeUnifiedVerifyS2WsumCore`, `P56`, 15.25 KiB)
//!      14. `nax_int8_moe_unified_verify_s2_hint4l_m2_4_bf16` (`MoeUnifiedVerifyS2WsumCore`, `P24`, 7.25 KiB)
//!      15. `nax_int8_moe_unified_verify_s2_hint4l_m5_8_bf16` (`MoeUnifiedVerifyS2WsumCore`, `P56`, 15.25 KiB)
//!      16. `nax_int8_moe_unified_verify_s2_oq4e_bf16`        (`MoeUnifiedVerifyS2WsumCore`, `TG = 320`)

// Move-C layout: all `quickgroup_fusion` imports grouped in ONE block.
const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;
const decoder_hooks = @import("quant_decoder_hooks");

pub const GraphEntry = struct {
    graph: tree.Graph,
    unserved_math_mode: ?[]const u8 = null,
};

pub const Pack = enum(u8) {
    hint8,
    hint4l,
    oq4e,
};

/// Single-owner served constants (Rule 2: derived from `decoder_hooks.MAX_DECODE_VERIFY_M == 8`).
pub const TOPK: u32 = 8;
pub const VERIFY_MIN_M: u32 = 2;
pub const VERIFY_MAX_M: u32 = decoder_hooks.MAX_DECODE_VERIFY_M; // 8 per kernel slice
pub const VERIFY_MAX_PAIRS: u32 = VERIFY_MAX_M * TOPK; // 64
pub const MAX_EXPERTS: u32 = 256;

pub const S1_HINT4L_N_TILE: u32 = 2;
pub const S1_HINT8_N_TILE: u32 = 8;
pub const S1_OQ4E_N_TILE: u32 = 4;
pub const S1_HINT4L_TG: u32 = 64;
pub const S1_HINT8_TG: u32 = 64;
pub const S1_OQ4E_TG: u32 = 64;

pub const MID_FWHT_N_TILE: u32 = 256;
pub const MID_FWHT_TG: u32 = 32;

pub const S2_HINT8_DECODE_TG: u32 = 64;
pub const S2_HINT8_COLS_PER_TG: u32 = 8;
pub const S2_HINT4L_DECODE_TG: u32 = 256;
pub const S2_HINT4L_DECODE_COLS_PER_TG: u32 = 8;
pub const S2_HINT4L_VERIFY_TG: u32 = 64;
pub const S2_HINT4L_VERIFY_COLS_PER_TG: u32 = 2;
pub const S2_OQ4E_TG: u32 = 320;
pub const S2_OQ4E_COLS_PER_TG: u32 = 2;
pub const VERIFY_ROUTE_PACK_TG: u32 = 128;

pub const SMEM_DECODE_S1_HINT: u32 = 0;
pub const SMEM_DECODE_S1_OQ4E: u32 = 0;
pub const SMEM_MID_FWHT: u32 = 0;
pub const SMEM_DECODE_S2_HINT8: u32 = 64;
pub const SMEM_DECODE_S2_HINT4L: u32 = 1088;
pub const SMEM_DECODE_S2_OQ4E: u32 = 800;

pub const SMEM_VERIFY_ROUTE_PACK: u32 = 768;
pub const SMEM_VERIFY_S1_HINT: u32 = 0;
pub const SMEM_VERIFY_S1_OQ4E: u32 = 0;
pub const SMEM_VERIFY_S2_HINT_M2_4: u32 = 7424;
pub const SMEM_VERIFY_S2_HINT_M5_8: u32 = 15616;
pub const SMEM_VERIFY_S2_OQ4E: u32 = 6400;

pub const FC_S1_K: u32 = 0;
pub const FC_S1_INTER: u32 = 1;
pub const FC_S1_NS: u32 = 2;
pub const FC_S1_E: u32 = 3;
pub const FC_S1_M: u32 = 4;

pub const FC_S2_H: u32 = 10;
pub const FC_S2_INTER: u32 = 11;
pub const FC_S2_NS: u32 = 12;
pub const FC_S2_E: u32 = 13;
pub const FC_S2_M: u32 = 14;

pub const FC_MID_INTER: u32 = 20;
pub const FC_MID_NS: u32 = 21;

const DECODE_HDR = "nax_int8/moe_unified_decode_core.qkh.hpp";
const VERIFY_HDR = "nax_int8/moe_unified_verify_core.qkh.hpp";

const ALL_DTYPES = [_]c.DType{ .float32, .bfloat16, .float16, .int8, .uint8, .int32, .uint32, .uint64 };
const ALL_QUANTS = [_]c.QuantFormat{ .bf16, .fp16 };

const ALL_VT: c.ValueTypeSet = .{ .dtypes = &ALL_DTYPES, .quants = &ALL_QUANTS };
const ALL_ADDR: c.AddrSpaceSet = .{ .device_global = true, .constant = true, .threadgroup = false };
const ALL_DOMAINS: c.IndexDomainSet = .{
    .element = true,
    .row = true,
    .col = true,
    .block = true,
    .group = true,
    .tile = true,
    .flat_param = true,
    .indexed_list = true,
    .mask = false,
    .stencil_state = false,
};
const ROOT_CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = ALL_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS,
    .max_buffers = 24,
};

const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };
const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_I8: c.ValueType = .{ .dtype = .int8 };
const VT_U8: c.ValueType = .{ .dtype = .uint8 };
const VT_U32: c.ValueType = .{ .dtype = .uint32 };
const VT_U64: c.ValueType = .{ .dtype = .uint64 };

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

const TILES = [_]c.TileShape{.{ .m = 1, .n = 256, .k = 256 }};

fn roBuf(comptime name: []const u8, comptime vt: c.ValueType, comptime dom: c.IndexDomain) c.OperandDecl {
    return .{ .name = name, .spec = .{ .buffer_ro = .{ .value_type = vt, .addr_space = .device_global, .index_domain = dom } }, .required = true };
}

fn woBuf(comptime name: []const u8, comptime vt: c.ValueType, comptime dom: c.IndexDomain) c.OperandDecl {
    return .{ .name = name, .spec = .{ .buffer_wo = .{ .value_type = vt, .addr_space = .device_global, .index_domain = dom } }, .required = true };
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

fn makeSlots(comptime vt: c.ValueType) tree.MapSlotContracts {
    return .{
        .in = .{
            .accepted_granularity = .row_segment,
            .accepted_tiles = &TILES,
            .accepted_type_pairs = &.{.{ .in = vt, .out = vt }},
            .accepted_width_ratio = RATIO_1_1,
            .accepted_transforms = c.TransformSet.only_none,
            .available_context = FULL_CONTEXT,
            .operand_constraints = ROOT_CONSTRAINTS,
            .supports_load_before_prologue = false,
        },
        .store = .{
            .accepted_granularity = .row_segment,
            .accepted_tiles = &TILES,
            .accepted_type_pairs = &.{.{ .in = vt, .out = vt }},
            .accepted_width_ratio = RATIO_1_1,
            .accepted_transforms = c.TransformSet.only_none,
            .available_context = FULL_CONTEXT,
            .operand_constraints = ROOT_CONSTRAINTS,
            .supports_load_before_prologue = false,
        },
    };
}

const SLOTS_BF16 = makeSlots(VT_BF16);
const SLOTS_U32 = makeSlots(VT_U32);

// ── Shared Operand Lists ─────────────────────────────────────────────────────

const OPS_ROUTED_HINT8 = [_]c.OperandDecl{
    roBuf("w_q", VT_I8, .tile),
    roBuf("w_s", VT_F32, .group),
};
const OPS_ROUTED_HINT4L = [_]c.OperandDecl{
    roBuf("w_q", VT_U8, .tile),
    roBuf("w_ms", VT_U64, .group),
    roBuf("w_s", VT_F32, .group),
};
const OPS_ROUTED_OQ4E = [_]c.OperandDecl{
    roBuf("w_q", VT_U32, .tile),
    roBuf("w_scales", VT_BF16, .group),
    roBuf("w_biases", VT_BF16, .group),
};

const OPS_SHARED_S1_I8 = [_]c.OperandDecl{
    roBuf("w_sgu", VT_I8, .tile),
    roBuf("ws_sgu", VT_F32, .group),
};
const OPS_SHARED_S1_OQ4E = [_]c.OperandDecl{
    roBuf("sg_w_q", VT_U32, .tile),
    roBuf("sg_w_scales", VT_BF16, .group),
    roBuf("sg_w_biases", VT_BF16, .group),
    roBuf("su_w_q", VT_U32, .tile),
    roBuf("su_w_scales", VT_BF16, .group),
    roBuf("su_w_biases", VT_BF16, .group),
    roBuf("g_w_q", VT_U32, .tile),
    roBuf("g_w_scales", VT_BF16, .group),
    roBuf("g_w_biases", VT_BF16, .group),
};

const OPS_SHARED_S2_I8 = [_]c.OperandDecl{
    roBuf("w_sdn", VT_I8, .tile),
    roBuf("ws_sdn", VT_F32, .group),
};
const OPS_SHARED_S2_OQ4E = [_]c.OperandDecl{
    roBuf("sd_w_q", VT_U32, .tile),
    roBuf("sd_w_scales", VT_BF16, .group),
    roBuf("sd_w_biases", VT_BF16, .group),
};

const OPS_CORE_DECODE_S1 = [_]c.OperandDecl{
    roBuf("x_in", VT_BF16, .row),
    roBuf("inds", VT_U32, .indexed_list),
};
const OPS_CORE_DECODE_S2 = [_]c.OperandDecl{
    roBuf("act_in", VT_BF16, .row),
    roBuf("inds", VT_U32, .indexed_list),
    roBuf("scores", VT_BF16, .row),
    roBuf("gate", VT_BF16, .row),
};
const OPS_CORE_VERIFY_S1 = [_]c.OperandDecl{
    roBuf("x_in", VT_BF16, .row),
    roBuf("u_exp", VT_U32, .indexed_list),
    roBuf("u_off", VT_U32, .indexed_list),
    roBuf("u_pairs", VT_U32, .indexed_list),
    roBuf("u_meta", VT_U32, .indexed_list),
};
const OPS_CORE_VERIFY_S2_HINT = [_]c.OperandDecl{
    roBuf("act_in", VT_BF16, .row),
    roBuf("inds", VT_U32, .indexed_list),
    roBuf("scores", VT_BF16, .row),
    roBuf("gate", VT_BF16, .row),
};
const OPS_CORE_VERIFY_S2_OQ4E = [_]c.OperandDecl{
    roBuf("act_in", VT_BF16, .row),
    roBuf("u_exp", VT_U32, .indexed_list),
    roBuf("u_off", VT_U32, .indexed_list),
    roBuf("u_pairs", VT_U32, .indexed_list),
    roBuf("u_meta", VT_U32, .indexed_list),
    roBuf("scores", VT_BF16, .row),
    roBuf("gate", VT_BF16, .row),
};

const OPS_S1_ACT_STORE = [_]c.OperandDecl{
    woBuf("act_out", VT_BF16, .row),
};
const OPS_S1_OQ4E_STORE = [_]c.OperandDecl{
    woBuf("act_out", VT_BF16, .row),
    woBuf("gate_out", VT_BF16, .row),
};
const OPS_S1_SW_F32_STORE = [_]c.OperandDecl{
    woBuf("sw_out", VT_F32, .row),
};
const OPS_MID_SW_F32_LOAD = [_]c.OperandDecl{
    roBuf("sw_in", VT_F32, .row),
};
const OPS_S2_OUT_STORE = [_]c.OperandDecl{
    woBuf("out", VT_BF16, .row),
};

// ── Graph Builders (Parameterized by RoutedDecoder, SharedDecoder, MidEpilogue) ─

fn makeUnifiedS1Graph(
    comptime id: []const u8,
    comptime core_hdr: []const u8,
    comptime core_sym: []const u8,
    comptime routed_sym: []const u8,
    comptime routed_ops: []const c.OperandDecl,
    comptime shared_sym: []const u8,
    comptime shared_ops: []const c.OperandDecl,
    comptime mid_kind: decoder_hooks.OutEpilogueKind,
    comptime core_ops: []const c.OperandDecl,
    comptime smem: u32,
) tree.Graph {
    const mid_desc = comptime decoder_hooks.outEpilogue(mid_kind);
    const Chain = struct {
        const shared_node = tree.KernelNode.init(
            id ++ "_shared",
            .{
                .role = .hook_epilogue,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = shared_ops,
                .needs_context = COL_CONTEXT,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 256,
                .cpp_symbol = shared_sym,
                .cpp_header = DECODE_HDR,
            },
            refStub(id ++ "_shared"),
            METAL_ONLY,
            null,
            null,
        );

        const routed_node = tree.KernelNode.init(
            id ++ "_routed",
            .{
                .role = .source_loader,
                .in_arity = 0,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = routed_ops,
                .needs_context = COL_CONTEXT,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 256,
                .cpp_symbol = routed_sym,
                .cpp_header = DECODE_HDR,
            },
            refStub(id ++ "_routed"),
            METAL_ONLY,
            null,
            &shared_node,
        );

        const mid_node = tree.KernelNode.init(
            id ++ "_mid",
            .{
                .role = .hook_epilogue,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{},
                .needs_context = COL_CONTEXT,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 256,
                .cpp_symbol = mid_desc.cpp_symbol,
                .cpp_header = mid_desc.header,
            },
            refStub(id ++ "_mid"),
            METAL_ONLY,
            null,
            null,
        );

        const store_node = tree.KernelNode.init(
            id ++ "_store",
            .{
                .role = .hook_epilogue,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = if (mid_kind == .fwht256_rot_bf16) &OPS_S1_SW_F32_STORE else &OPS_S1_OQ4E_STORE,
                .needs_context = COL_CONTEXT,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 256,
                .cpp_symbol = if (mid_kind == .fwht256_rot_bf16) "MoeUnifiedS1SwF32Store" else "MoeUnifiedS1Oq4eStore",
                .cpp_header = DECODE_HDR,
            },
            refStub(id ++ "_store"),
            METAL_ONLY,
            null,
            &mid_node,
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
                    .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = core_ops,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 256,
                    .cpp_symbol = core_sym,
                    .cpp_header = core_hdr,
                },
                ROOT_CONSTRAINTS,
                smem,
                refStub(id),
                METAL_ONLY,
                .{ .in = &Chain.routed_node, .store = &Chain.store_node },
                SLOTS_BF16,
            ),
        },
    };
}

fn makeUnifiedS2Graph(
    comptime id: []const u8,
    comptime core_hdr: []const u8,
    comptime core_sym: []const u8,
    comptime routed_sym: []const u8,
    comptime routed_ops: []const c.OperandDecl,
    comptime shared_sym: []const u8,
    comptime shared_ops: []const c.OperandDecl,
    comptime store_sym: []const u8,
    comptime core_ops: []const c.OperandDecl,
    comptime smem: u32,
) tree.Graph {
    const Chain = struct {
        const shared_node = tree.KernelNode.init(
            id ++ "_shared",
            .{
                .role = .hook_epilogue,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = shared_ops,
                .needs_context = COL_CONTEXT,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 256,
                .cpp_symbol = shared_sym,
                .cpp_header = DECODE_HDR,
            },
            refStub(id ++ "_shared"),
            METAL_ONLY,
            null,
            null,
        );

        const routed_node = tree.KernelNode.init(
            id ++ "_routed",
            .{
                .role = .source_loader,
                .in_arity = 0,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = routed_ops,
                .needs_context = COL_CONTEXT,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 256,
                .cpp_symbol = routed_sym,
                .cpp_header = DECODE_HDR,
            },
            refStub(id ++ "_routed"),
            METAL_ONLY,
            null,
            &shared_node,
        );

        const epi_desc = decoder_hooks.outEpilogue(.bf16_identity);
        const epi_node = tree.KernelNode.init(
            id ++ "_epi",
            .{
                .role = .hook_epilogue,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{},
                .needs_context = COL_CONTEXT,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 256,
                .cpp_symbol = epi_desc.cpp_symbol,
                .cpp_header = epi_desc.header,
            },
            refStub(id ++ "_epi"),
            METAL_ONLY,
            null,
            null,
        );

        const store_node = tree.KernelNode.init(
            id ++ "_store",
            .{
                .role = .hook_epilogue,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &OPS_S2_OUT_STORE,
                .needs_context = COL_CONTEXT,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 256,
                .cpp_symbol = store_sym,
                .cpp_header = DECODE_HDR,
            },
            refStub(id ++ "_store"),
            METAL_ONLY,
            null,
            &epi_node,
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
                    .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = core_ops,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 256,
                    .cpp_symbol = core_sym,
                    .cpp_header = core_hdr,
                },
                ROOT_CONSTRAINTS,
                smem,
                refStub(id),
                METAL_ONLY,
                .{ .in = &Chain.routed_node, .store = &Chain.store_node },
                SLOTS_BF16,
            ),
        },
    };
}

fn makeVerifyRoutePackGraph(comptime id: []const u8) tree.Graph {
    const Nodes = struct {
        const loader = tree.KernelNode.init(
            id ++ "_loader",
            .{
                .role = .source_loader,
                .in_arity = 0,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES,
                .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{roBuf("inds", VT_U32, .indexed_list)},
                .needs_context = COL_CONTEXT,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 64,
                .cpp_symbol = "MoeVerifyRoutePackLoader",
                .cpp_header = VERIFY_HDR,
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
                .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    woBuf("u_exp", VT_U32, .indexed_list),
                    woBuf("u_off", VT_U32, .indexed_list),
                    woBuf("u_pairs", VT_U32, .indexed_list),
                    woBuf("u_meta", VT_U32, .indexed_list),
                },
                .needs_context = COL_CONTEXT,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 64,
                .cpp_symbol = "MoeVerifyRoutePackStore",
                .cpp_header = VERIFY_HDR,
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
                    .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{scalarU32("m_rows")},
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 64,
                    .cpp_symbol = "MoeVerifyRoutePackCore",
                    .cpp_header = VERIFY_HDR,
                },
                ROOT_CONSTRAINTS,
                SMEM_VERIFY_ROUTE_PACK,
                refStub(id),
                METAL_ONLY,
                .{ .in = &Nodes.loader, .store = &Nodes.store },
                SLOTS_U32,
            ),
        },
    };
}

fn makeMidFwht256Graph(comptime id: []const u8) tree.Graph {
    const mid_desc = comptime decoder_hooks.outEpilogue(.fwht256_rot_bf16);
    const Nodes = struct {
        const loader = tree.KernelNode.init(
            id ++ "_loader",
            .{
                .role = .source_loader,
                .in_arity = 0,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &OPS_MID_SW_F32_LOAD,
                .needs_context = COL_CONTEXT,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 256,
                .cpp_symbol = "MoeUnifiedMidSwF32Loader",
                .cpp_header = DECODE_HDR,
            },
            refStub(id ++ "_loader"),
            METAL_ONLY,
            null,
            null,
        );
        const mid_node = tree.KernelNode.init(
            id ++ "_mid",
            .{
                .role = .hook_epilogue,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{},
                .needs_context = COL_CONTEXT,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 256,
                .cpp_symbol = mid_desc.cpp_symbol,
                .cpp_header = mid_desc.header,
            },
            refStub(id ++ "_mid"),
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
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &OPS_S1_ACT_STORE,
                .needs_context = COL_CONTEXT,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 256,
                .cpp_symbol = "MoeUnifiedS1ActStore",
                .cpp_header = DECODE_HDR,
            },
            refStub(id ++ "_store"),
            METAL_ONLY,
            null,
            &mid_node,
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
                    .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{scalarU32("m_rows")},
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 256,
                    .cpp_symbol = "MoeUnifiedMidFwht256Core",
                    .cpp_header = DECODE_HDR,
                },
                ROOT_CONSTRAINTS,
                SMEM_MID_FWHT,
                refStub(id),
                METAL_ONLY,
                .{ .in = &Nodes.loader, .store = &Nodes.store },
                SLOTS_BF16,
            ),
        },
    };
}

// ── Instantiated 16 Unified MoE Graphs ───────────────────────────────────────

pub const graph_decode_s1_hint8 = makeUnifiedS1Graph(
    "nax_int8_moe_unified_decode_s1_hint8_bf16",
    DECODE_HDR,
    "MoeUnifiedDecodeS1Core",
    "MoeHint8Decoder",
    &OPS_ROUTED_HINT8,
    "MoeHint8SharedDecoder",
    &OPS_SHARED_S1_I8,
    .fwht256_rot_bf16,
    &OPS_CORE_DECODE_S1,
    SMEM_DECODE_S1_HINT,
);
pub const graph_decode_s1_hint4l = makeUnifiedS1Graph(
    "nax_int8_moe_unified_decode_s1_hint4l_bf16",
    DECODE_HDR,
    "MoeUnifiedDecodeS1Core",
    "MoeHint4lDecoder",
    &OPS_ROUTED_HINT4L,
    "MoeHint4lSharedI8Decoder",
    &OPS_SHARED_S1_I8,
    .fwht256_rot_bf16,
    &OPS_CORE_DECODE_S1,
    SMEM_DECODE_S1_HINT,
);
pub const graph_decode_s1_oq4e = makeUnifiedS1Graph(
    "nax_int8_moe_unified_decode_s1_oq4e_bf16",
    DECODE_HDR,
    "MoeUnifiedDecodeS1Core",
    "MoeAffineQ4G64Decoder",
    &OPS_ROUTED_OQ4E,
    "MoeAffineQ8G128SharedDecoder",
    &OPS_SHARED_S1_OQ4E,
    .bf16_identity,
    &OPS_CORE_DECODE_S1,
    SMEM_DECODE_S1_OQ4E,
);

pub const graph_mid_fwht256 = makeMidFwht256Graph("nax_int8_moe_unified_mid_fwht256_bf16");

pub const graph_decode_s2_hint8 = makeUnifiedS2Graph(
    "nax_int8_moe_unified_decode_s2_hint8_bf16",
    DECODE_HDR,
    "MoeUnifiedDecodeS2WsumCore",
    "MoeHint8Decoder",
    &OPS_ROUTED_HINT8,
    "MoeHint8SharedDecoder",
    &OPS_SHARED_S2_I8,
    "MoeUnifiedBf16OutStore",
    &OPS_CORE_DECODE_S2,
    SMEM_DECODE_S2_HINT8,
);
pub const graph_decode_s2_hint4l = makeUnifiedS2Graph(
    "nax_int8_moe_unified_decode_s2_hint4l_bf16",
    DECODE_HDR,
    "MoeUnifiedDecodeS2WsumCore",
    "MoeHint4lDecoder",
    &OPS_ROUTED_HINT4L,
    "MoeHint4lSharedI8Decoder",
    &OPS_SHARED_S2_I8,
    "MoeUnifiedBf16OutStore",
    &OPS_CORE_DECODE_S2,
    SMEM_DECODE_S2_HINT4L,
);
pub const graph_decode_s2_oq4e = makeUnifiedS2Graph(
    "nax_int8_moe_unified_decode_s2_oq4e_bf16",
    DECODE_HDR,
    "MoeUnifiedDecodeS2WsumCore",
    "MoeAffineQ4G64Decoder",
    &OPS_ROUTED_OQ4E,
    "MoeAffineQ8G128SharedDecoder",
    &OPS_SHARED_S2_OQ4E,
    "MoeUnifiedBf16OutStore",
    &OPS_CORE_DECODE_S2,
    SMEM_DECODE_S2_OQ4E,
);

pub const graph_verify_route_pack = makeVerifyRoutePackGraph("nax_int8_moe_unified_verify_route_pack");

pub const graph_verify_s1_hint8 = makeUnifiedS1Graph(
    "nax_int8_moe_unified_verify_s1_hint8_bf16",
    VERIFY_HDR,
    "MoeUnifiedVerifyS1Core",
    "MoeHint8Decoder",
    &OPS_ROUTED_HINT8,
    "MoeHint8SharedDecoder",
    &OPS_SHARED_S1_I8,
    .fwht256_rot_bf16,
    &OPS_CORE_VERIFY_S1,
    SMEM_VERIFY_S1_HINT,
);
pub const graph_verify_s1_hint4l = makeUnifiedS1Graph(
    "nax_int8_moe_unified_verify_s1_hint4l_bf16",
    VERIFY_HDR,
    "MoeUnifiedVerifyS1Core",
    "MoeHint4lDecoder",
    &OPS_ROUTED_HINT4L,
    "MoeHint4lSharedI8Decoder",
    &OPS_SHARED_S1_I8,
    .fwht256_rot_bf16,
    &OPS_CORE_VERIFY_S1,
    SMEM_VERIFY_S1_HINT,
);
pub const graph_verify_s1_oq4e = makeUnifiedS1Graph(
    "nax_int8_moe_unified_verify_s1_oq4e_bf16",
    VERIFY_HDR,
    "MoeUnifiedVerifyS1Core",
    "MoeAffineQ4G64Decoder",
    &OPS_ROUTED_OQ4E,
    "MoeAffineQ8G128SharedDecoder",
    &OPS_SHARED_S1_OQ4E,
    .bf16_identity,
    &OPS_CORE_VERIFY_S1,
    SMEM_VERIFY_S1_OQ4E,
);

pub const graph_verify_s2_hint8_m2_4 = makeUnifiedS2Graph(
    "nax_int8_moe_unified_verify_s2_hint8_m2_4_bf16",
    VERIFY_HDR,
    "MoeUnifiedVerifyS2WsumCore",
    "MoeHint8Decoder",
    &OPS_ROUTED_HINT8,
    "MoeHint8SharedDecoder",
    &OPS_SHARED_S2_I8,
    "MoeUnifiedVerifyS2OutStoreP24",
    &OPS_CORE_VERIFY_S2_HINT,
    SMEM_VERIFY_S2_HINT_M2_4,
);
pub const graph_verify_s2_hint8_m5_8 = makeUnifiedS2Graph(
    "nax_int8_moe_unified_verify_s2_hint8_m5_8_bf16",
    VERIFY_HDR,
    "MoeUnifiedVerifyS2WsumCore",
    "MoeHint8Decoder",
    &OPS_ROUTED_HINT8,
    "MoeHint8SharedDecoder",
    &OPS_SHARED_S2_I8,
    "MoeUnifiedVerifyS2OutStoreP56",
    &OPS_CORE_VERIFY_S2_HINT,
    SMEM_VERIFY_S2_HINT_M5_8,
);
pub const graph_verify_s2_hint4l_m2_4 = makeUnifiedS2Graph(
    "nax_int8_moe_unified_verify_s2_hint4l_m2_4_bf16",
    VERIFY_HDR,
    "MoeUnifiedVerifyS2WsumCore",
    "MoeHint4lDecoder",
    &OPS_ROUTED_HINT4L,
    "MoeHint4lSharedI8Decoder",
    &OPS_SHARED_S2_I8,
    "MoeUnifiedVerifyS2OutStoreP24",
    &OPS_CORE_VERIFY_S2_HINT,
    SMEM_VERIFY_S2_HINT_M2_4,
);
pub const graph_verify_s2_hint4l_m5_8 = makeUnifiedS2Graph(
    "nax_int8_moe_unified_verify_s2_hint4l_m5_8_bf16",
    VERIFY_HDR,
    "MoeUnifiedVerifyS2WsumCore",
    "MoeHint4lDecoder",
    &OPS_ROUTED_HINT4L,
    "MoeHint4lSharedI8Decoder",
    &OPS_SHARED_S2_I8,
    "MoeUnifiedVerifyS2OutStoreP56",
    &OPS_CORE_VERIFY_S2_HINT,
    SMEM_VERIFY_S2_HINT_M5_8,
);
pub const graph_verify_s2_oq4e = makeUnifiedS2Graph(
    "nax_int8_moe_unified_verify_s2_oq4e_bf16",
    VERIFY_HDR,
    "MoeUnifiedVerifyS2WsumCore",
    "MoeAffineQ4G64Decoder",
    &OPS_ROUTED_OQ4E,
    "MoeAffineQ8G128SharedDecoder",
    &OPS_SHARED_S2_OQ4E,
    "MoeUnifiedBf16OutStore",
    &OPS_CORE_VERIFY_S2_OQ4E,
    SMEM_VERIFY_S2_OQ4E,
);

pub const MoeUnifiedVerifyParams = params.HostParamsType(graph_verify_route_pack.single);

pub const GRAPHS = [_]GraphEntry{
    .{ .graph = graph_decode_s1_hint8, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s1_hint4l, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s1_oq4e, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_mid_fwht256, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s2_hint8, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s2_hint4l, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s2_oq4e, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_verify_route_pack, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_verify_s1_hint8, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_verify_s1_hint4l, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_verify_s1_oq4e, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_verify_s2_hint8_m2_4, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_verify_s2_hint8_m5_8, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_verify_s2_hint4l_m2_4, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_verify_s2_hint4l_m5_8, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_verify_s2_oq4e, .unserved_math_mode = "mlx_safe" },
};

comptime {
    if (GRAPHS.len != 16) @compileError("moe_unified_graphs must register exactly 16 graphs");
}
