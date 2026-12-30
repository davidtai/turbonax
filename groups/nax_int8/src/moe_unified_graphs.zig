// SPDX-License-Identifier: Apache-2.0
//! Epic `quicksilver-ai/qwen4#208` Slice 4: Unified MoE Decode (`M = 1`) +
//! Form-2 Verify (`M = 1..16`, HINT8 & HINT4L) KGDAG Graph Definitions (`groups/nax_int8/`).
//!
//! All 7 surviving graphs instantiate 3 canonical composable `MapCore`s across HINT8, HINT4L, and oQ4e:
//!   1. `nax_int8_moe_unified_decode_s1_hint8_bf16`  (`MoeUnifiedDecodeS1Core`, Form 2 `M = 1..16`, `Fwht256RotEpilogue`)
//!   2. `nax_int8_moe_unified_decode_s1_hint4l_bf16` (`MoeUnifiedDecodeS1Core`, Form 2 `M = 1..16`, `Fwht256RotEpilogue`)
//!   3. `nax_int8_moe_unified_decode_s1_oq4e_bf16`   (`MoeUnifiedDecodeS1Core`, Form 1 `M = 1`, `Bf16IdentityEpilogue`)
//!   4. `nax_int8_moe_unified_mid_fwht256_bf16`      (`MoeUnifiedMidFwht256Core`, Form 2 `M = 1..16`, HINT8 & HINT4L)
//!   5. `nax_int8_moe_unified_decode_s2_hint8_bf16`  (`MoeUnifiedDecodeS2WsumCore`, Form 2 `M = 1..16`)
//!   6. `nax_int8_moe_unified_decode_s2_hint4l_bf16` (`MoeUnifiedDecodeS2WsumCore`, Form 2 `M = 1..16`)
//!   7. `nax_int8_moe_unified_decode_s2_oq4e_bf16`   (`MoeUnifiedDecodeS2WsumCore`, Form 1 `M = 1`)
//!
//! Form-1 oQ4e multi-row verify (`M = 2..16`) dispatches verbatim `turbonax_nax_bf16.moe_decode`
//! without adding or duplicating any `groups/nax_bf16/` graphs.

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
    /// HINT4v2 (16s x 16d, 4.625 bpw): 8-bit scale + shift selector (`w_ms` u8 `[E, N, K/16]`).
    hint4v2_s16d16,
    /// HINT5v2 (16s x 16d, 5.625 bpw, `b256-plane`): `w_q` u8 `[E, N, K*5/8]`, `w_ms` u8 `[E, N, K/16]`.
    hint5v2_s16d16,
    /// HINT6v2 (16s x 16d, 6.625 bpw, `b256-plane`): `w_q` u8 `[E, N, K*6/8]`, `w_ms` u8 `[E, N, K/16]`.
    hint6v2_s16d16,
    /// HINT3v2 (16s x 16d, 3.625 bpw, `b256-plane`): `w_q` u8 `[E, N, K*3/8]`, `w_ms` u8 `[E, N, K/16]`.
    hint3v2_s16d16,
    /// HINT2v2 (G8, 4s x 8d, 2.750 bpw, `b256-plane`): `w_q` u8 `[E, N, K/4]`, `w_ms` u8 `[E, N, (K/256)*20]`.
    hint2v2_g8m5,
};

/// Single-owner served constants for unified MoE decode (`M = 1`) and verify (`M = 2..16`).
pub const TOPK: u32 = 8;
pub const VERIFY_MIN_M: u32 = 2;
pub const VERIFY_DISPATCH_MAX_M: u32 = 16;
pub const MAX_EXPERTS: u32 = 256;

pub const S1_HINT4L_N_TILE: u32 = 2;
pub const S1_HINT4V2_S16D16_VERIFY_N_TILE: u32 = 4;
pub const S1_HINT8_N_TILE: u32 = 8;
pub const S1_OQ4E_N_TILE: u32 = 4;
pub const S1_HINT4L_TG: u32 = 64;
pub const S1_HINT4V2_S16D16_VERIFY_TG: u32 = 128;
pub const S1_HINT8_TG: u32 = 64;
pub const S1_OQ4E_TG: u32 = 64;

pub const MID_FWHT_N_TILE: u32 = 256;
pub const MID_FWHT_TG: u32 = 32;

pub const S2_HINT8_DECODE_TG: u32 = 64;
pub const S2_HINT8_COLS_PER_TG: u32 = 8;
pub const S2_HINT4L_DECODE_TG: u32 = 256;
pub const S2_HINT4L_DECODE_COLS_PER_TG: u32 = 8;
pub const S2_MID_FUSED_M1_TG: u32 = 128;
pub const S2_MID_FUSED_M1_COLS_PER_TG: u32 = 4;
pub const S2_OQ4E_TG: u32 = 320;
pub const S2_OQ4E_COLS_PER_TG: u32 = 2;

pub const SMEM_DECODE_S1_HINT8: u32 = 0;
pub const SMEM_DECODE_S1_HINT4L: u32 = 1024;
pub const SMEM_DECODE_S1_HINT4V2: u32 = 0;
pub const SMEM_DECODE_S1_OQ4E: u32 = 0;
pub const SMEM_MID_FWHT: u32 = 0;
pub const SMEM_DECODE_S2_HINT8: u32 = 64;
pub const SMEM_DECODE_S2_HINT4L: u32 = 1088;
pub const SMEM_DECODE_S2_HINT4V2: u32 = 64;
pub const SMEM_DECODE_S2_MID_FUSED: u32 = 64 + 9216;
pub const FUSED_MID_S2_MAX_DIM: u32 = 512;
pub const SMEM_DECODE_S2_OQ4E: u32 = 800;

pub const FC_S1_K: u32 = 0;
pub const FC_S1_INTER: u32 = 1;
pub const FC_S1_NS: u32 = 2;
pub const FC_S1_E: u32 = 3;
pub const FC_S1_M: u32 = 4;
pub const FC_S1_H4_COLS: u32 = 5;

pub const FC_S2_H: u32 = 10;
pub const FC_S2_INTER: u32 = 11;
pub const FC_S2_NS: u32 = 12;
pub const FC_S2_E: u32 = 13;
pub const FC_S2_M: u32 = 14;

pub const FC_MID_INTER: u32 = 20;
pub const FC_MID_NS: u32 = 21;

const DECODE_HDR = "nax_int8/moe_unified_decode_core.qkh.hpp";
const ROUTER_INLINE_HDR = "nax_int8/moe_router_topk_inline.qkh.hpp";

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
const OPS_ROUTED_HINT4V2_M8 = [_]c.OperandDecl{
    roBuf("w_q", VT_U8, .tile),
    roBuf("w_ms", VT_U8, .group),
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
const OPS_SHARED_S1_HINTV2 = [_]c.OperandDecl{
    roBuf("w_sgu", VT_U8, .tile),
    roBuf("ms_sgu", VT_U8, .group),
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
const OPS_SHARED_S2_HINTV2 = [_]c.OperandDecl{
    roBuf("w_sdn", VT_U8, .tile),
    roBuf("ms_sdn", VT_U8, .group),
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
const OPS_CORE_DECODE_S1_FUSED_ROUTER = [_]c.OperandDecl{
    roBuf("x_in", VT_BF16, .row),
};
const OPS_ROUTER_PROLOGUE = [_]c.OperandDecl{
    .{ .name = "r_logits", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .constant, .index_domain = .row } }, .required = true },
    woBuf("inds", VT_U32, .indexed_list),
    woBuf("scores", VT_BF16, .row),
};
const OPS_CORE_DECODE_S2 = [_]c.OperandDecl{
    roBuf("act_in", VT_BF16, .row),
    roBuf("inds", VT_U32, .indexed_list),
    roBuf("scores", VT_BF16, .row),
    roBuf("gate", VT_BF16, .row),
};
const OPS_CORE_DECODE_S2_MID_FUSED = [_]c.OperandDecl{
    roBuf("act_in", VT_F32, .row),
    roBuf("inds", VT_U32, .indexed_list),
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
    comptime routed_sym: []const u8,
    comptime routed_ops: []const c.OperandDecl,
    comptime shared_sym: []const u8,
    comptime shared_ops: []const c.OperandDecl,
    comptime mid_kind: decoder_hooks.OutEpilogueKind,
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
                    .operands = &OPS_CORE_DECODE_S1,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 256,
                    .cpp_symbol = "MoeUnifiedDecodeS1Core",
                    .cpp_header = DECODE_HDR,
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

fn makeUnifiedS1FusedRouterGraph(
    comptime id: []const u8,
    comptime routed_sym: []const u8,
    comptime routed_ops: []const c.OperandDecl,
    comptime shared_sym: []const u8,
    comptime shared_ops: []const c.OperandDecl,
    comptime router_sym: []const u8,
    comptime mid_kind: decoder_hooks.OutEpilogueKind,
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

        const router_node = tree.KernelNode.init(
            id ++ "_router",
            .{
                .role = .hook_prologue,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &OPS_ROUTER_PROLOGUE,
                .needs_context = COL_CONTEXT,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 256,
                .cpp_symbol = router_sym,
                .cpp_header = ROUTER_INLINE_HDR,
            },
            refStub(id ++ "_router"),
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
            &router_node,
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
                    .operands = &OPS_CORE_DECODE_S1_FUSED_ROUTER,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 256,
                    .cpp_symbol = "MoeUnifiedDecodeS1Core",
                    .cpp_header = DECODE_HDR,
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

fn makeUnifiedS2GraphImpl(
    comptime id: []const u8,
    comptime routed_sym: []const u8,
    comptime routed_ops: []const c.OperandDecl,
    comptime shared_sym: []const u8,
    comptime shared_ops: []const c.OperandDecl,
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
                .cpp_symbol = "MoeUnifiedBf16OutStore",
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
                    .cpp_symbol = "MoeUnifiedDecodeS2WsumCore",
                    .cpp_header = DECODE_HDR,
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
    comptime routed_sym: []const u8,
    comptime routed_ops: []const c.OperandDecl,
    comptime shared_sym: []const u8,
    comptime shared_ops: []const c.OperandDecl,
    comptime smem: u32,
) tree.Graph {
    return makeUnifiedS2GraphImpl(id, routed_sym, routed_ops, shared_sym, shared_ops, &OPS_CORE_DECODE_S2, smem);
}

fn makeUnifiedS2MidFusedGraph(
    comptime id: []const u8,
    comptime routed_sym: []const u8,
    comptime routed_ops: []const c.OperandDecl,
    comptime shared_sym: []const u8,
    comptime shared_ops: []const c.OperandDecl,
) tree.Graph {
    return makeUnifiedS2GraphImpl(id, routed_sym, routed_ops, shared_sym, shared_ops, &OPS_CORE_DECODE_S2_MID_FUSED, SMEM_DECODE_S2_MID_FUSED);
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

// ── Instantiated 22 Unified MoE Graphs (13 base + 9 HINT5/HINT6/HINT3 v2) ────

pub const graph_decode_s1_hint8 = makeUnifiedS1Graph(
    "nax_int8_moe_unified_decode_s1_hint8_bf16",
    "MoeHint8Decoder",
    &OPS_ROUTED_HINT8,
    "MoeHint8SharedDecoder",
    &OPS_SHARED_S1_I8,
    .fwht256_rot_bf16,
    SMEM_DECODE_S1_HINT8,
);
pub const graph_decode_s1_hint4l = makeUnifiedS1Graph(
    "nax_int8_moe_unified_decode_s1_hint4l_bf16",
    "MoeHint4lDecoder",
    &OPS_ROUTED_HINT4L,
    "MoeHint4lSharedI8Decoder",
    &OPS_SHARED_S1_I8,
    .fwht256_rot_bf16,
    SMEM_DECODE_S1_HINT4L,
);
pub const graph_decode_s1_hint2v2_g8m5 = makeUnifiedS1Graph(
    "nax_int8_moe_unified_decode_s1_hint2v2_g8m5_bf16",
    "MoeHint2v2G8M5Decoder",
    &OPS_ROUTED_HINT4V2_M8,
    "MoeHint4lSharedI8Decoder",
    &OPS_SHARED_S1_I8,
    .fwht256_rot_bf16,
    SMEM_DECODE_S1_HINT4V2,
);
pub const graph_decode_s1_hint4v2_s16d16 = makeUnifiedS1Graph(
    "nax_int8_moe_unified_decode_s1_hint4v2_s16d16_bf16",
    "MoeHint4v2S16D16S1PrefetchDecoder",
    &OPS_ROUTED_HINT4V2_M8,
    "MoeHint4lSharedI8Decoder",
    &OPS_SHARED_S1_I8,
    .fwht256_rot_bf16,
    SMEM_DECODE_S1_HINT4V2,
);
pub const graph_decode_s1_hint5v2_s16d16 = makeUnifiedS1Graph(
    "nax_int8_moe_unified_decode_s1_hint5v2_s16d16_bf16",
    "MoeHint5v2S16D16Decoder",
    &OPS_ROUTED_HINT4V2_M8,
    "MoeHint4lSharedI8Decoder",
    &OPS_SHARED_S1_I8,
    .fwht256_rot_bf16,
    SMEM_DECODE_S1_HINT4V2,
);
pub const graph_decode_s1_hint6v2_s16d16 = makeUnifiedS1Graph(
    "nax_int8_moe_unified_decode_s1_hint6v2_s16d16_bf16",
    "MoeHint6v2S16D16Decoder",
    &OPS_ROUTED_HINT4V2_M8,
    "MoeHint4lSharedI8Decoder",
    &OPS_SHARED_S1_I8,
    .fwht256_rot_bf16,
    SMEM_DECODE_S1_HINT4V2,
);
pub const graph_decode_s1_hint3v2_s16d16 = makeUnifiedS1Graph(
    "nax_int8_moe_unified_decode_s1_hint3v2_s16d16_bf16",
    "MoeHint3v2S16D16Decoder",
    &OPS_ROUTED_HINT4V2_M8,
    "MoeHint4lSharedI8Decoder",
    &OPS_SHARED_S1_I8,
    .fwht256_rot_bf16,
    SMEM_DECODE_S1_HINT4V2,
);
pub const graph_decode_s1_oq4e = makeUnifiedS1Graph(
    "nax_int8_moe_unified_decode_s1_oq4e_bf16",
    "MoeAffineQ4G64Decoder",
    &OPS_ROUTED_OQ4E,
    "MoeAffineQ8G128SharedDecoder",
    &OPS_SHARED_S1_OQ4E,
    .bf16_identity,
    SMEM_DECODE_S1_OQ4E,
);

pub const graph_decode_s1_router_hint8 = makeUnifiedS1FusedRouterGraph(
    "nax_int8_moe_unified_decode_s1_router_hint8_bf16",
    "MoeHint8Decoder",
    &OPS_ROUTED_HINT8,
    "MoeHint8SharedDecoder",
    &OPS_SHARED_S1_I8,
    "MoeS1RouterHintPrologue",
    .fwht256_rot_bf16,
    SMEM_DECODE_S1_HINT8,
);
pub const graph_decode_s1_router_hint4l = makeUnifiedS1FusedRouterGraph(
    "nax_int8_moe_unified_decode_s1_router_hint4l_bf16",
    "MoeHint4lDecoder",
    &OPS_ROUTED_HINT4L,
    "MoeHint4lSharedI8Decoder",
    &OPS_SHARED_S1_I8,
    "MoeS1RouterHintPrologue",
    .fwht256_rot_bf16,
    SMEM_DECODE_S1_HINT4L,
);
pub const graph_decode_s1_router_hint2v2_g8m5 = makeUnifiedS1FusedRouterGraph(
    "nax_int8_moe_unified_decode_s1_router_hint2v2_g8m5_bf16",
    "MoeHint2v2G8M5Decoder",
    &OPS_ROUTED_HINT4V2_M8,
    "MoeHint4lSharedI8Decoder",
    &OPS_SHARED_S1_I8,
    "MoeS1RouterHintPrologue",
    .fwht256_rot_bf16,
    SMEM_DECODE_S1_HINT4V2,
);
pub const graph_decode_s1_router_hint4v2_s16d16 = makeUnifiedS1FusedRouterGraph(
    "nax_int8_moe_unified_decode_s1_router_hint4v2_s16d16_bf16",
    "MoeHint4v2S16D16S1PrefetchDecoder",
    &OPS_ROUTED_HINT4V2_M8,
    "MoeHint4lSharedI8Decoder",
    &OPS_SHARED_S1_I8,
    "MoeS1RouterHintPrologue",
    .fwht256_rot_bf16,
    SMEM_DECODE_S1_HINT4V2,
);
pub const graph_decode_s1_router_hint5v2_s16d16 = makeUnifiedS1FusedRouterGraph(
    "nax_int8_moe_unified_decode_s1_router_hint5v2_s16d16_bf16",
    "MoeHint5v2S16D16Decoder",
    &OPS_ROUTED_HINT4V2_M8,
    "MoeHint4lSharedI8Decoder",
    &OPS_SHARED_S1_I8,
    "MoeS1RouterHintPrologue",
    .fwht256_rot_bf16,
    SMEM_DECODE_S1_HINT4V2,
);
pub const graph_decode_s1_router_hint6v2_s16d16 = makeUnifiedS1FusedRouterGraph(
    "nax_int8_moe_unified_decode_s1_router_hint6v2_s16d16_bf16",
    "MoeHint6v2S16D16Decoder",
    &OPS_ROUTED_HINT4V2_M8,
    "MoeHint4lSharedI8Decoder",
    &OPS_SHARED_S1_I8,
    "MoeS1RouterHintPrologue",
    .fwht256_rot_bf16,
    SMEM_DECODE_S1_HINT4V2,
);
pub const graph_decode_s1_router_hint3v2_s16d16 = makeUnifiedS1FusedRouterGraph(
    "nax_int8_moe_unified_decode_s1_router_hint3v2_s16d16_bf16",
    "MoeHint3v2S16D16Decoder",
    &OPS_ROUTED_HINT4V2_M8,
    "MoeHint4lSharedI8Decoder",
    &OPS_SHARED_S1_I8,
    "MoeS1RouterHintPrologue",
    .fwht256_rot_bf16,
    SMEM_DECODE_S1_HINT4V2,
);
pub const graph_decode_s1_router_oq4e = makeUnifiedS1FusedRouterGraph(
    "nax_int8_moe_unified_decode_s1_router_oq4e_bf16",
    "MoeAffineQ4G64Decoder",
    &OPS_ROUTED_OQ4E,
    "MoeAffineQ8G128SharedDecoder",
    &OPS_SHARED_S1_OQ4E,
    "MoeS1RouterOq4ePrologue",
    .bf16_identity,
    SMEM_DECODE_S1_OQ4E,
);

pub const graph_mid_fwht256 = makeMidFwht256Graph("nax_int8_moe_unified_mid_fwht256_bf16");

pub const graph_decode_s2_hint8 = makeUnifiedS2Graph(
    "nax_int8_moe_unified_decode_s2_hint8_bf16",
    "MoeHint8Decoder",
    &OPS_ROUTED_HINT8,
    "MoeHint8SharedDecoder",
    &OPS_SHARED_S2_I8,
    SMEM_DECODE_S2_HINT8,
);
pub const graph_decode_s2_hint4l = makeUnifiedS2Graph(
    "nax_int8_moe_unified_decode_s2_hint4l_bf16",
    "MoeHint4lDecoder",
    &OPS_ROUTED_HINT4L,
    "MoeHint4lSharedI8Decoder",
    &OPS_SHARED_S2_I8,
    SMEM_DECODE_S2_HINT4L,
);
pub const graph_decode_s2_hint2v2_g8m5 = makeUnifiedS2Graph(
    "nax_int8_moe_unified_decode_s2_hint2v2_g8m5_bf16",
    "MoeHint2v2G8M5Decoder",
    &OPS_ROUTED_HINT4V2_M8,
    "MoeHint4lSharedI8Decoder",
    &OPS_SHARED_S2_I8,
    SMEM_DECODE_S2_HINT4V2,
);
pub const graph_decode_s2_hint4v2_s16d16 = makeUnifiedS2Graph(
    "nax_int8_moe_unified_decode_s2_hint4v2_s16d16_bf16",
    "MoeHint4v2S16D16Decoder",
    &OPS_ROUTED_HINT4V2_M8,
    "MoeHint4lSharedI8Decoder",
    &OPS_SHARED_S2_I8,
    SMEM_DECODE_S2_HINT4V2,
);
pub const graph_decode_s2_hint5v2_s16d16 = makeUnifiedS2Graph(
    "nax_int8_moe_unified_decode_s2_hint5v2_s16d16_bf16",
    "MoeHint5v2S16D16Decoder",
    &OPS_ROUTED_HINT4V2_M8,
    "MoeHint4lSharedI8Decoder",
    &OPS_SHARED_S2_I8,
    SMEM_DECODE_S2_HINT4V2,
);
pub const graph_decode_s2_hint6v2_s16d16 = makeUnifiedS2Graph(
    "nax_int8_moe_unified_decode_s2_hint6v2_s16d16_bf16",
    "MoeHint6v2S16D16Decoder",
    &OPS_ROUTED_HINT4V2_M8,
    "MoeHint4lSharedI8Decoder",
    &OPS_SHARED_S2_I8,
    SMEM_DECODE_S2_HINT4V2,
);
pub const graph_decode_s2_hint3v2_s16d16 = makeUnifiedS2Graph(
    "nax_int8_moe_unified_decode_s2_hint3v2_s16d16_bf16",
    "MoeHint3v2S16D16Decoder",
    &OPS_ROUTED_HINT4V2_M8,
    "MoeHint4lSharedI8Decoder",
    &OPS_SHARED_S2_I8,
    SMEM_DECODE_S2_HINT4V2,
);
pub const graph_decode_s2_oq4e = makeUnifiedS2Graph(
    "nax_int8_moe_unified_decode_s2_oq4e_bf16",
    "MoeAffineQ4G64Decoder",
    &OPS_ROUTED_OQ4E,
    "MoeAffineQ8G128SharedDecoder",
    &OPS_SHARED_S2_OQ4E,
    SMEM_DECODE_S2_OQ4E,
);

// ── 6 Served HINTv2 Trunk Shared-Expert Unified MoE Graphs ((H4,H6) = HINT6-E4-P4 and
// (H3,H5) = HINT5-E3-P4, each x {S1, S1_router, S2}) ──
// SharedDecoder C++ templates for H4/H5/H6 stay in `moe_unified_decode_core.qkh.hpp` so
// (H2,H4) (HINT4-E2-P4) plugs in without a second core.
pub const graph_decode_s1_h4_sh6 = makeUnifiedS1Graph(
    "nax_int8_moe_unified_decode_s1_hint4v2_s16d16_sh_hint6v2_bf16",
    "MoeHint4v2S16D16Decoder",
    &OPS_ROUTED_HINT4V2_M8,
    "MoeHint6v2S16D16SharedDecoder",
    &OPS_SHARED_S1_HINTV2,
    .fwht256_rot_bf16,
    SMEM_DECODE_S1_HINT4V2,
);

pub const graph_decode_s1_router_h4_sh6 = makeUnifiedS1FusedRouterGraph(
    "nax_int8_moe_unified_decode_s1_router_hint4v2_s16d16_sh_hint6v2_bf16",
    "MoeHint4v2S16D16Decoder",
    &OPS_ROUTED_HINT4V2_M8,
    "MoeHint6v2S16D16SharedDecoder",
    &OPS_SHARED_S1_HINTV2,
    "MoeS1RouterHintPrologue",
    .fwht256_rot_bf16,
    SMEM_DECODE_S1_HINT4V2,
);

pub const graph_decode_s2_h4_sh6 = makeUnifiedS2Graph(
    "nax_int8_moe_unified_decode_s2_hint4v2_s16d16_sh_hint6v2_bf16",
    "MoeHint4v2S16D16Decoder",
    &OPS_ROUTED_HINT4V2_M8,
    "MoeHint6v2S16D16SharedDecoder",
    &OPS_SHARED_S2_HINTV2,
    SMEM_DECODE_S2_HINT4V2,
);

pub const graph_decode_s1_h3_sh5 = makeUnifiedS1Graph(
    "nax_int8_moe_unified_decode_s1_hint3v2_s16d16_sh_hint5v2_bf16",
    "MoeHint3v2S16D16Decoder",
    &OPS_ROUTED_HINT4V2_M8,
    "MoeHint5v2S16D16SharedDecoder",
    &OPS_SHARED_S1_HINTV2,
    .fwht256_rot_bf16,
    SMEM_DECODE_S1_HINT4V2,
);

pub const graph_decode_s1_router_h3_sh5 = makeUnifiedS1FusedRouterGraph(
    "nax_int8_moe_unified_decode_s1_router_hint3v2_s16d16_sh_hint5v2_bf16",
    "MoeHint3v2S16D16Decoder",
    &OPS_ROUTED_HINT4V2_M8,
    "MoeHint5v2S16D16SharedDecoder",
    &OPS_SHARED_S1_HINTV2,
    "MoeS1RouterHintPrologue",
    .fwht256_rot_bf16,
    SMEM_DECODE_S1_HINT4V2,
);

pub const graph_decode_s2_h3_sh5 = makeUnifiedS2Graph(
    "nax_int8_moe_unified_decode_s2_hint3v2_s16d16_sh_hint5v2_bf16",
    "MoeHint3v2S16D16Decoder",
    &OPS_ROUTED_HINT4V2_M8,
    "MoeHint5v2S16D16SharedDecoder",
    &OPS_SHARED_S2_HINTV2,
    SMEM_DECODE_S2_HINT4V2,
);

pub const graph_decode_s1_h2_sh4 = makeUnifiedS1Graph(
    "nax_int8_moe_unified_decode_s1_hint2v2_g8m5_sh_hint4v2_bf16",
    "MoeHint2v2G8M5Decoder",
    &OPS_ROUTED_HINT4V2_M8,
    "MoeHint4v2S16D16SharedDecoder",
    &OPS_SHARED_S1_HINTV2,
    .fwht256_rot_bf16,
    SMEM_DECODE_S1_HINT4V2,
);

pub const graph_decode_s1_router_h2_sh4 = makeUnifiedS1FusedRouterGraph(
    "nax_int8_moe_unified_decode_s1_router_hint2v2_g8m5_sh_hint4v2_bf16",
    "MoeHint2v2G8M5Decoder",
    &OPS_ROUTED_HINT4V2_M8,
    "MoeHint4v2S16D16SharedDecoder",
    &OPS_SHARED_S1_HINTV2,
    "MoeS1RouterHintPrologue",
    .fwht256_rot_bf16,
    SMEM_DECODE_S1_HINT4V2,
);

pub const graph_decode_s2_h2_sh4 = makeUnifiedS2Graph(
    "nax_int8_moe_unified_decode_s2_hint2v2_g8m5_sh_hint4v2_bf16",
    "MoeHint2v2G8M5Decoder",
    &OPS_ROUTED_HINT4V2_M8,
    "MoeHint4v2S16D16SharedDecoder",
    &OPS_SHARED_S2_HINTV2,
    SMEM_DECODE_S2_HINT4V2,
);

// Served M=1 S2-fused MidFwht256 graph for HINT8-E4-P4 (reads f32 sw_out directly, 9,280 B SMEM).
pub const graph_decode_s2_mid_hint4v2_s16d16 = makeUnifiedS2MidFusedGraph(
    "nax_int8_moe_unified_decode_s2_mid_hint4v2_s16d16_bf16",
    "MoeHint4v2S16D16MidFusedDecoder",
    &OPS_ROUTED_HINT4V2_M8,
    "MoeHint4lSharedI8Decoder",
    &OPS_SHARED_S2_I8,
);

// The same for the packed shared-expert pairs (HINT6-E4-P4, HINT5-E3-P4, HINT4-E2-P4), M=1 only.
pub const graph_decode_s2_mid_h4_sh6 = makeUnifiedS2MidFusedGraph(
    "nax_int8_moe_unified_decode_s2_mid_hint4v2_s16d16_sh_hint6v2_bf16",
    "MoeHint4v2S16D16MidFusedDecoder",
    &OPS_ROUTED_HINT4V2_M8,
    "MoeHint6v2S16D16SharedDecoder",
    &OPS_SHARED_S2_HINTV2,
);

pub const graph_decode_s2_mid_h3_sh5 = makeUnifiedS2MidFusedGraph(
    "nax_int8_moe_unified_decode_s2_mid_hint3v2_s16d16_sh_hint5v2_bf16",
    "MoeHint3v2S16D16MidFusedDecoder",
    &OPS_ROUTED_HINT4V2_M8,
    "MoeHint5v2S16D16SharedDecoder",
    &OPS_SHARED_S2_HINTV2,
);

pub const graph_decode_s2_mid_h2_sh4 = makeUnifiedS2MidFusedGraph(
    "nax_int8_moe_unified_decode_s2_mid_hint2v2_g8m5_sh_hint4v2_bf16",
    "MoeHint2v2G8M5MidFusedDecoder",
    &OPS_ROUTED_HINT4V2_M8,
    "MoeHint4v2S16D16SharedDecoder",
    &OPS_SHARED_S2_HINTV2,
);

pub const MoeUnifiedMidFwhtParams = params.HostParamsType(graph_mid_fwht256.single);

pub const GRAPHS = [_]GraphEntry{
    .{ .graph = graph_decode_s1_hint8, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s1_hint4l, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s1_hint4v2_s16d16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s1_hint5v2_s16d16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s1_hint6v2_s16d16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s1_hint3v2_s16d16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s1_hint2v2_g8m5, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s1_oq4e, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s1_router_hint8, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s1_router_hint4l, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s1_router_hint4v2_s16d16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s1_router_hint5v2_s16d16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s1_router_hint6v2_s16d16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s1_router_hint3v2_s16d16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s1_router_hint2v2_g8m5, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s1_router_oq4e, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_mid_fwht256, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s2_hint8, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s2_hint4l, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s2_hint4v2_s16d16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s2_hint5v2_s16d16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s2_hint6v2_s16d16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s2_hint3v2_s16d16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s2_hint2v2_g8m5, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s2_oq4e, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s1_h4_sh6, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s1_router_h4_sh6, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s2_h4_sh6, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s1_h3_sh5, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s1_router_h3_sh5, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s2_h3_sh5, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s1_h2_sh4, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s1_router_h2_sh4, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s2_h2_sh4, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s2_mid_hint4v2_s16d16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s2_mid_h4_sh6, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s2_mid_h3_sh5, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_decode_s2_mid_h2_sh4, .unserved_math_mode = "mlx_safe" },
};

comptime {
    if (GRAPHS.len != 38) @compileError("moe_unified_graphs must register exactly 38 graphs");
}
