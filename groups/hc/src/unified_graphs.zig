// SPDX-License-Identifier: Apache-2.0
//! Composable KGDAG graphs for Unified Hyper-Connections (`HcL1UnifiedCore` + `HcL2UnifiedCore`,
//! `BM = 1..8`, `grid.z == 1`) across served HC weight formats (`HINT8-B256F`, `AffineQ8G64`).
//!
//! Note: HINT4L checkpoints store all 81 HC blocks as INT8 on disk (`qwen4` `model_weights.zig:1935-1970`)
//! and therefore dispatch through the `.hint8` HC graphs; the 6 dead `.hint4l` HC graphs were dropped.
//!
//! 12 graphs total (8 L1 + 4 L2), specialized over `BM = 1..8` via static Metal function
//! constant `tnx_fc_hc_unified_rows [[function_constant(0)]]` bound through `fc_pipeline`:
//!   - 8x `HcL1UnifiedCore`: `{hint8, q8g64} x {no_write, write} x {no_inj, inj}` (128/132 TGs)
//!   - 4x `HcL2UnifiedCore`: `{hint8, q8g64} x {no_inj, inj}` (128 TGs; FWHT-256 rotation
//!     stays in `encodeHint8Rot` on SLC-resident `mixed` rather than starving the 2 MiB `up_w`
//!     GEMV down to 8 TGs on 80-core M5 Ultra).

const std = @import("std");
// Move-C layout rule: all `quickgroup_fusion` imports grouped in one place.
const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const decoder_hooks = @import("quant_decoder_hooks");
const params = fusion.params;

pub const SUPPORTED_HC: u32 = 4;
pub const SUPPORTED_HIDDEN: u32 = 2048;
pub const SUPPORTED_K: u32 = SUPPORTED_HC * SUPPORTED_HIDDEN; // 8192
pub const SUPPORTED_N_DOWN: u32 = 256;
pub const SUPPORTED_EPS_BITS: u32 = 897988541; // 1e-6f
/// Rule 2: strictly 1..8 only (single owner in Slice 1 `quant_decoder_hooks`, zero 9..16 variants).
pub const MAX_BM: u32 = decoder_hooks.MAX_DECODE_VERIFY_M;
pub const MAX_M_ROWS_NATIVE16: u32 = 16;
pub const TG_THREADS: u32 = 256;
pub const L2_16_TG_THREADS: u32 = 128; // NSG = 4 (8 cols/TG, 256 TGs = 3.20 waves on 80c)
pub const L2_AFFINE_PRE243_TG_THREADS: u32 = 320;

pub const L1_HINT_TGS: u32 = 132;
pub const L1_AFFINE_NOINJ_TGS: u32 = 128;
pub const L1_AFFINE_INJ_TGS: u32 = 132;
pub const L2_ID_TGS: u32 = 128;
pub const L2_16_TGS: u32 = 256;
pub const L2_AFFINE_TGS_PER_ROW: u32 = SUPPORTED_K / 32; // 256 (8 hidden cols x 4 streams per TG)

pub const L1_SMEM_BYTES: u32 = 4160; // red[16] f32 (64 B) + stage[2048] bf16 (4096 B)
pub const L2_ID_SMEM_BYTES: u32 = 4096; // act_tg[8 * 256] bf16 (ZERO qw SMEM for HINT8!)
pub const L2_AFFINE_SMEM_BYTES: u32 = 512 + 32 * 33 * 4; // 4736 (acts[256] bf16 + q[32 * 33] f32; 3.7x smaller than 17408 B)
pub const L2_AFFINE_PRE243_SMEM_BYTES: u32 = SUPPORTED_N_DOWN * 2 + 128 * 33 * 4; // 17408 (pre-#243 M=3/6 NO-tiled core)

pub const AFFINE_GROUP_SIZE: u32 = 64;
pub const AFFINE_PACK_FACTOR: u32 = 4;
pub const AFFINE_PARTS_COLS: u32 = SUPPORTED_N_DOWN + SUPPORTED_HC; // 260

pub const FC_SLOT_ROWS: u32 = 0;
pub const FC_SLOT_ROW_PAR: u32 = 1;
pub const FC_SLOT_RPS: u32 = 2;
pub const FC_SLOT_NO: u32 = 3;

pub const GraphEntry = struct {
    graph: tree.Graph,
    unserved_math_mode: ?[]const u8 = null,
};

pub const HcQuant = enum(u8) {
    hint8,
    q8g64,
    hint4v2,
    hint5v2,
    hint6v2,

    pub fn isHintV2(self: HcQuant) bool {
        return switch (self) {
            .hint4v2, .hint5v2, .hint6v2 => true,
            .hint8, .q8g64 => false,
        };
    }
};

const ALL_DTYPES = [_]c.DType{ .float32, .bfloat16, .int8, .uint8, .uint32 };
const ALL_QUANTS = [_]c.QuantFormat{.bf16};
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
    .indexed_list = false,
    .mask = false,
    .stencil_state = false,
};
const ROOT_CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = ALL_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS,
    .max_buffers = 16,
};

const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };
const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_I8: c.ValueType = .{ .dtype = .int8 };
const VT_U8: c.ValueType = .{ .dtype = .uint8 };
const VT_U32: c.ValueType = .{ .dtype = .uint32 };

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

const TILES_L1 = [_]c.TileShape{.{ .m = MAX_BM, .n = SUPPORTED_N_DOWN, .k = SUPPORTED_K }};
const TILES_L2 = [_]c.TileShape{.{ .m = MAX_BM, .n = SUPPORTED_HIDDEN, .k = SUPPORTED_N_DOWN }};
const TILES_L2_16 = [_]c.TileShape{.{ .m = MAX_M_ROWS_NATIVE16, .n = SUPPORTED_HIDDEN, .k = SUPPORTED_N_DOWN }};

const HDR = "hc/hc_unified_core.qkh.hpp";
const HDR_HINTV2 = "hc/hc_unified_hintv2_decoders.qkh.hpp";

fn roBuf(comptime name: []const u8, comptime vt: c.ValueType) c.OperandDecl {
    return .{ .name = name, .spec = .{ .buffer_ro = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .row } }, .required = true };
}
fn woBuf(comptime name: []const u8, comptime vt: c.ValueType) c.OperandDecl {
    return .{ .name = name, .spec = .{ .buffer_wo = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .row } }, .required = true };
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
            .operand_constraints = ROOT_CONSTRAINTS,
            .supports_load_before_prologue = false,
        },
        .store = .{
            .accepted_granularity = .row_segment,
            .accepted_tiles = tiles,
            .accepted_type_pairs = &.{.{ .in = VT_F32, .out = store_out_vt }},
            .accepted_width_ratio = RATIO_1_1,
            .accepted_transforms = c.TransformSet.only_none,
            .available_context = FULL_CONTEXT,
            .operand_constraints = ROOT_CONSTRAINTS,
            .supports_load_before_prologue = false,
        },
    };
}

// =============================================================================
// 1. Unified L1 Graphs (`HcL1UnifiedCore`, 8 graphs)
// =============================================================================

fn makeUnifiedL1Graph(
    comptime quant: HcQuant,
    comptime with_write: bool,
    comptime with_inj: bool,
) tree.Graph {
    const q_id = switch (quant) {
        .hint8 => "hint8",
        .q8g64 => "q8g64",
        .hint4v2 => "hint4v2",
        .hint5v2 => "hint5v2",
        .hint6v2 => "hint6v2",
    };
    const q_sym = switch (quant) {
        .hint8 => "HcHint8L1",
        .q8g64 => "HcAffineQ8G64L1",
        .hint4v2 => "HcHint4v2L1",
        .hint5v2 => "HcHint5v2L1",
        .hint6v2 => "HcHint6v2L1",
    };
    const id_wr = if (with_write) "_write" else "";
    const id_inj = if (with_inj) "_inj" else "_noinj";
    const id = "hc_unified_l1_" ++ q_id ++ id_wr ++ id_inj;

    const sym_wr = if (with_write) "Write" else "NoWrite";
    const sym_inj = if (with_inj) "WithInj" else "NoInj";
    const decoder_sym = q_sym ++ sym_wr ++ sym_inj ++ "Decoder";
    const store_sym = switch (quant) {
        .hint8, .hint4v2, .hint5v2, .hint6v2 => "HcUnifiedHintL1" ++ sym_wr ++ sym_inj ++ "Store",
        .q8g64 => "HcUnifiedAffineL1" ++ sym_wr ++ "Store",
    };

    const ops_h8 = [_]c.OperandDecl{ roBuf("h_in", VT_BF16), roBuf("norm_w", VT_BF16), roBuf("down_q", VT_I8), roBuf("down_s", VT_F32) };
    const ops_hv2 = [_]c.OperandDecl{ roBuf("h_in", VT_BF16), roBuf("norm_w", VT_BF16), roBuf("down_q", VT_U8), roBuf("down_ms", VT_U8), roBuf("down_s", VT_F32) };
    const ops_q8 = [_]c.OperandDecl{ roBuf("h_in", VT_BF16), roBuf("norm_w", VT_BF16), roBuf("down_w", VT_U32), roBuf("down_s", VT_BF16), roBuf("down_b", VT_BF16) };

    const ops_inj_hint = [_]c.OperandDecl{roBuf("inj_w", VT_BF16)};
    const ops_inj_q8 = [_]c.OperandDecl{ roBuf("inject_w", VT_U32), roBuf("inject_s", VT_BF16), roBuf("inject_b", VT_BF16) };
    const ops_wr = [_]c.OperandDecl{ roBuf("prev_out", VT_BF16), roBuf("prev_inj", VT_BF16) };

    const in_ops: []const c.OperandDecl = switch (quant) {
        .hint8 => if (with_write and with_inj) &(ops_h8 ++ ops_inj_hint ++ ops_wr) else if (with_write) &(ops_h8 ++ ops_wr) else if (with_inj) &(ops_h8 ++ ops_inj_hint) else &ops_h8,
        .hint4v2, .hint5v2, .hint6v2 => if (with_write and with_inj) &(ops_hv2 ++ ops_inj_hint ++ ops_wr) else if (with_write) &(ops_hv2 ++ ops_wr) else if (with_inj) &(ops_hv2 ++ ops_inj_hint) else &ops_hv2,
        .q8g64 => if (with_write and with_inj) &(ops_q8 ++ ops_inj_q8 ++ ops_wr) else if (with_write) &(ops_q8 ++ ops_wr) else if (with_inj) &(ops_q8 ++ ops_inj_q8) else &ops_q8,
    };

    const out_hint_nw = [_]c.OperandDecl{ woBuf("n4", VT_BF16), woBuf("down_part", VT_F32), woBuf("inj_part", VT_F32) };
    const out_hint_wr = [_]c.OperandDecl{ woBuf("h_next", VT_BF16), woBuf("n4", VT_BF16), woBuf("down_part", VT_F32), woBuf("inj_part", VT_F32) };
    const out_q8_nw = [_]c.OperandDecl{ woBuf("xn", VT_BF16), woBuf("parts", VT_F32) };
    const out_q8_wr = [_]c.OperandDecl{ woBuf("h_next", VT_BF16), woBuf("xn", VT_BF16), woBuf("parts", VT_F32) };

    const out_ops: []const c.OperandDecl = switch (quant) {
        .hint8, .hint4v2, .hint5v2, .hint6v2 => if (with_write) &out_hint_wr else &out_hint_nw,
        .q8g64 => if (with_write) &out_q8_wr else &out_q8_nw,
    };

    const core_ops_hint = [_]c.OperandDecl{scalarU32("m_rows")};
    const core_ops_q8 = [_]c.OperandDecl{ scalarU32("m_rows"), scalarF32("eps"), scalarF32("norm_add") };
    const core_ops: []const c.OperandDecl = switch (quant) {
        .hint8, .hint4v2, .hint5v2, .hint6v2 => &core_ops_hint,
        .q8g64 => &core_ops_q8,
    };
    const loader_hdr = if (quant.isHintV2()) HDR_HINTV2 else HDR;

    const H = struct {
        const loader = tree.KernelNode.init(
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
                .block_m = MAX_BM,
                .block_k = SUPPORTED_K,
                .cpp_symbol = decoder_sym,
                .cpp_header = loader_hdr,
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
                .supported_tiles = &TILES_L1,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = out_ops,
                .needs_context = ROW_COL_CONTEXT,
                .load_schedule = .default,
                .block_m = MAX_BM,
                .block_k = SUPPORTED_K,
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
                    .supported_tiles = &TILES_L1,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = core_ops,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = MAX_BM,
                    .block_k = SUPPORTED_K,
                    .cpp_symbol = "HcL1UnifiedCore",
                    .cpp_header = HDR,
                },
                ROOT_CONSTRAINTS,
                L1_SMEM_BYTES,
                refStub("hc_l1_unified_core"),
                METAL_ONLY,
                .{ .in = &H.loader, .store = &H.store },
                makeMapSlots(&TILES_L1, VT_BF16, VT_BF16),
            ),
        },
    };
}

// =============================================================================
// 2. Unified L2 Graphs (`HcL2UnifiedCore`, 4 graphs, always 128 TGs for HINT8)
// =============================================================================

fn makeUnifiedL2Graph(
    comptime quant: HcQuant,
    comptime with_inj: bool,
    comptime native16: bool,
) tree.Graph {
    if (native16 and quant == .q8g64) {
        @compileError("q8g64 uses HcL2UnifiedCore grid.z=M across M=1..16 (no native16 variant)");
    }
    const q_id = switch (quant) {
        .hint8 => "hint8",
        .q8g64 => "q8g64",
        .hint4v2 => "hint4v2",
        .hint5v2 => "hint5v2",
        .hint6v2 => "hint6v2",
    };
    const q_sym = switch (quant) {
        .hint8 => "HcHint8L2",
        .q8g64 => "HcAffineQ8G64L2",
        .hint4v2 => "HcHint4v2L2",
        .hint5v2 => "HcHint5v2L2",
        .hint6v2 => "HcHint6v2L2",
    };
    const id_inj = if (with_inj) "_inj" else "_noinj";
    const id_16 = if (native16) "_16" else "";
    const id = "hc_unified_l2" ++ id_16 ++ "_" ++ q_id ++ id_inj;
    const core_sym = if (native16) "HcL2Unified16Core" else "HcL2UnifiedCore";
    const block_m: u32 = if (native16) MAX_M_ROWS_NATIVE16 else MAX_BM;
    const tiles = if (native16) &TILES_L2_16 else &TILES_L2;

    const sym_inj = if (with_inj) "WithInj" else "NoInj";
    const decoder_sym = q_sym ++ sym_inj ++ "Decoder";
    const store_sym = "HcUnifiedL2" ++ sym_inj ++ "IdStore";

    const in_h8_base = [_]c.OperandDecl{ roBuf("down_part", VT_F32), roBuf("up_q", VT_I8), roBuf("up_s", VT_F32), roBuf("n4", VT_BF16) };
    const in_h8_inj = in_h8_base ++ [_]c.OperandDecl{roBuf("inj_part", VT_F32)};

    const in_hv2_base = [_]c.OperandDecl{ roBuf("down_part", VT_F32), roBuf("up_q", VT_U8), roBuf("up_ms", VT_U8), roBuf("up_s", VT_F32), roBuf("n4", VT_BF16) };
    const in_hv2_inj = in_hv2_base ++ [_]c.OperandDecl{roBuf("inj_part", VT_F32)};

    const in_q8 = [_]c.OperandDecl{ roBuf("xn", VT_BF16), roBuf("parts", VT_F32), roBuf("up_w", VT_U32), roBuf("up_s", VT_BF16), roBuf("up_b", VT_BF16) };

    const in_ops: []const c.OperandDecl = switch (quant) {
        .hint8 => if (with_inj) &in_h8_inj else &in_h8_base,
        .hint4v2, .hint5v2, .hint6v2 => if (with_inj) &in_hv2_inj else &in_hv2_base,
        .q8g64 => &in_q8,
    };

    const out_id_ni = [_]c.OperandDecl{woBuf("mixed", VT_BF16)};
    const out_id_in = [_]c.OperandDecl{ woBuf("mixed", VT_BF16), woBuf("inj", VT_BF16) };
    const out_ops: []const c.OperandDecl = if (with_inj) &out_id_in else &out_id_ni;

    const core_ops_hint = [_]c.OperandDecl{scalarU32("m_rows")};
    const core_ops_q8 = [_]c.OperandDecl{ scalarU32("m_rows"), scalarF32("inv_hc") };
    const core_ops: []const c.OperandDecl = switch (quant) {
        .hint8, .hint4v2, .hint5v2, .hint6v2 => &core_ops_hint,
        .q8g64 => &core_ops_q8,
    };
    const loader_hdr = if (quant.isHintV2()) HDR_HINTV2 else HDR;

    const H = struct {
        const loader = tree.KernelNode.init(
            id ++ "_loader",
            .{
                .role = .source_loader,
                .in_arity = 0,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = tiles,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = in_ops,
                .needs_context = ROW_COL_CONTEXT,
                .load_schedule = .default,
                .block_m = block_m,
                .block_k = SUPPORTED_N_DOWN,
                .cpp_symbol = decoder_sym,
                .cpp_header = loader_hdr,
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
                .supported_tiles = tiles,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = out_ops,
                .needs_context = ROW_COL_CONTEXT,
                .load_schedule = .default,
                .block_m = block_m,
                .block_k = SUPPORTED_N_DOWN,
                .cpp_symbol = store_sym,
                .cpp_header = HDR,
            },
            refStub(id ++ "_store"),
            METAL_ONLY,
            null,
            null,
        );
    };

    const smem_bytes: u32 = if (quant == .q8g64) L2_AFFINE_SMEM_BYTES else L2_ID_SMEM_BYTES;
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = tiles,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = core_ops,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = block_m,
                    .block_k = SUPPORTED_N_DOWN,
                    .cpp_symbol = core_sym,
                    .cpp_header = HDR,
                },
                ROOT_CONSTRAINTS,
                smem_bytes,
                refStub(if (native16) "hc_l2_unified_16_core" else "hc_l2_unified_core"),
                METAL_ONLY,
                .{ .in = &H.loader, .store = &H.store },
                makeMapSlots(tiles, VT_F32, VT_BF16),
            ),
        },
    };
}

fn makeUnifiedL2Pre243Graph(comptime with_inj: bool) tree.Graph {
    const id_inj = if (with_inj) "_inj" else "_noinj";
    const id = "hc_unified_l2_q8g64_pre243" ++ id_inj;
    const sym_inj = if (with_inj) "WithInj" else "NoInj";
    const decoder_sym = "HcAffineQ8G64L2" ++ sym_inj ++ "Decoder";
    const store_sym = "HcUnifiedL2" ++ sym_inj ++ "IdStore";

    const in_ops = [_]c.OperandDecl{ roBuf("xn", VT_BF16), roBuf("parts", VT_F32), roBuf("up_w", VT_U32), roBuf("up_s", VT_BF16), roBuf("up_b", VT_BF16) };
    const out_id_ni = [_]c.OperandDecl{woBuf("mixed", VT_BF16)};
    const out_id_in = [_]c.OperandDecl{ woBuf("mixed", VT_BF16), woBuf("inj", VT_BF16) };
    const out_ops: []const c.OperandDecl = if (with_inj) &out_id_in else &out_id_ni;
    const core_ops = [_]c.OperandDecl{ scalarU32("m_rows"), scalarF32("inv_hc") };

    const H = struct {
        const loader = tree.KernelNode.init(
            id ++ "_loader",
            .{
                .role = .source_loader,
                .in_arity = 0,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_L2,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &in_ops,
                .needs_context = ROW_COL_CONTEXT,
                .load_schedule = .default,
                .block_m = MAX_BM,
                .block_k = SUPPORTED_N_DOWN,
                .cpp_symbol = decoder_sym,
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
                .supported_tiles = &TILES_L2,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = out_ops,
                .needs_context = ROW_COL_CONTEXT,
                .load_schedule = .default,
                .block_m = MAX_BM,
                .block_k = SUPPORTED_N_DOWN,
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
                    .supported_tiles = &TILES_L2,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &core_ops,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = MAX_BM,
                    .block_k = SUPPORTED_N_DOWN,
                    .cpp_symbol = "HcL2UnifiedPre243Core",
                    .cpp_header = HDR,
                },
                ROOT_CONSTRAINTS,
                L2_AFFINE_PRE243_SMEM_BYTES,
                refStub("hc_l2_unified_pre243_core"),
                METAL_ONLY,
                .{ .in = &H.loader, .store = &H.store },
                makeMapSlots(&TILES_L2, VT_F32, VT_BF16),
            ),
        },
    };
}

// ── 20 Unified L1 graphs (4x HINT8 + 4x oQ4e Q8-G64 + 12x HINT4/5/6v2) ──
pub const graph_hc_unified_l1_hint8_noinj = makeUnifiedL1Graph(.hint8, false, false);
pub const graph_hc_unified_l1_hint8_inj = makeUnifiedL1Graph(.hint8, false, true);
pub const graph_hc_unified_l1_hint8_write_noinj = makeUnifiedL1Graph(.hint8, true, false);
pub const graph_hc_unified_l1_hint8_write_inj = makeUnifiedL1Graph(.hint8, true, true);

pub const graph_hc_unified_l1_q8g64_noinj = makeUnifiedL1Graph(.q8g64, false, false);
pub const graph_hc_unified_l1_q8g64_inj = makeUnifiedL1Graph(.q8g64, false, true);
pub const graph_hc_unified_l1_q8g64_write_noinj = makeUnifiedL1Graph(.q8g64, true, false);
pub const graph_hc_unified_l1_q8g64_write_inj = makeUnifiedL1Graph(.q8g64, true, true);

pub const graph_hc_unified_l1_hint4v2_noinj = makeUnifiedL1Graph(.hint4v2, false, false);
pub const graph_hc_unified_l1_hint4v2_inj = makeUnifiedL1Graph(.hint4v2, false, true);
pub const graph_hc_unified_l1_hint4v2_write_noinj = makeUnifiedL1Graph(.hint4v2, true, false);
pub const graph_hc_unified_l1_hint4v2_write_inj = makeUnifiedL1Graph(.hint4v2, true, true);

pub const graph_hc_unified_l1_hint5v2_noinj = makeUnifiedL1Graph(.hint5v2, false, false);
pub const graph_hc_unified_l1_hint5v2_inj = makeUnifiedL1Graph(.hint5v2, false, true);
pub const graph_hc_unified_l1_hint5v2_write_noinj = makeUnifiedL1Graph(.hint5v2, true, false);
pub const graph_hc_unified_l1_hint5v2_write_inj = makeUnifiedL1Graph(.hint5v2, true, true);

pub const graph_hc_unified_l1_hint6v2_noinj = makeUnifiedL1Graph(.hint6v2, false, false);
pub const graph_hc_unified_l1_hint6v2_inj = makeUnifiedL1Graph(.hint6v2, false, true);
pub const graph_hc_unified_l1_hint6v2_write_noinj = makeUnifiedL1Graph(.hint6v2, true, false);
pub const graph_hc_unified_l1_hint6v2_write_inj = makeUnifiedL1Graph(.hint6v2, true, true);

// ── 20 Unified L2 graphs (2x HINT8 M=1..8 + 2x HINT8 M=9..16 + 2x oQ4e Q8-G64 #243 + 2x oQ4e Q8-G64 pre-#243 M=3/6 + 6x HINT4/5/6v2 M=1..8 + 6x HINT4/5/6v2 M=9..16) ──
pub const graph_hc_unified_l2_hint8_noinj = makeUnifiedL2Graph(.hint8, false, false);
pub const graph_hc_unified_l2_hint8_inj = makeUnifiedL2Graph(.hint8, true, false);
pub const graph_hc_unified_l2_16_hint8_noinj = makeUnifiedL2Graph(.hint8, false, true);
pub const graph_hc_unified_l2_16_hint8_inj = makeUnifiedL2Graph(.hint8, true, true);

pub const graph_hc_unified_l2_q8g64_noinj = makeUnifiedL2Graph(.q8g64, false, false);
pub const graph_hc_unified_l2_q8g64_inj = makeUnifiedL2Graph(.q8g64, true, false);

pub const graph_hc_unified_l2_q8g64_pre243_noinj = makeUnifiedL2Pre243Graph(false);
pub const graph_hc_unified_l2_q8g64_pre243_inj = makeUnifiedL2Pre243Graph(true);

pub const graph_hc_unified_l2_hint4v2_noinj = makeUnifiedL2Graph(.hint4v2, false, false);
pub const graph_hc_unified_l2_hint4v2_inj = makeUnifiedL2Graph(.hint4v2, true, false);
pub const graph_hc_unified_l2_hint5v2_noinj = makeUnifiedL2Graph(.hint5v2, false, false);
pub const graph_hc_unified_l2_hint5v2_inj = makeUnifiedL2Graph(.hint5v2, true, false);
pub const graph_hc_unified_l2_hint6v2_noinj = makeUnifiedL2Graph(.hint6v2, false, false);
pub const graph_hc_unified_l2_hint6v2_inj = makeUnifiedL2Graph(.hint6v2, true, false);

pub const graph_hc_unified_l2_16_hint4v2_noinj = makeUnifiedL2Graph(.hint4v2, false, true);
pub const graph_hc_unified_l2_16_hint4v2_inj = makeUnifiedL2Graph(.hint4v2, true, true);
pub const graph_hc_unified_l2_16_hint5v2_noinj = makeUnifiedL2Graph(.hint5v2, false, true);
pub const graph_hc_unified_l2_16_hint5v2_inj = makeUnifiedL2Graph(.hint5v2, true, true);
pub const graph_hc_unified_l2_16_hint6v2_noinj = makeUnifiedL2Graph(.hint6v2, false, true);
pub const graph_hc_unified_l2_16_hint6v2_inj = makeUnifiedL2Graph(.hint6v2, true, true);

pub const HcUnifiedL1HintParams = params.HostParamsType(graph_hc_unified_l1_hint8_noinj.single);
pub const HcUnifiedL1AffineParams = params.HostParamsType(graph_hc_unified_l1_q8g64_noinj.single);
pub const HcUnifiedL2HintParams = params.HostParamsType(graph_hc_unified_l2_hint8_noinj.single);
pub const HcUnifiedL2AffineParams = params.HostParamsType(graph_hc_unified_l2_q8g64_noinj.single);

pub const GRAPHS = [_]GraphEntry{
    .{ .graph = graph_hc_unified_l1_hint8_noinj },
    .{ .graph = graph_hc_unified_l1_hint8_inj },
    .{ .graph = graph_hc_unified_l1_hint8_write_noinj },
    .{ .graph = graph_hc_unified_l1_hint8_write_inj },
    .{ .graph = graph_hc_unified_l1_q8g64_noinj },
    .{ .graph = graph_hc_unified_l1_q8g64_inj },
    .{ .graph = graph_hc_unified_l1_q8g64_write_noinj },
    .{ .graph = graph_hc_unified_l1_q8g64_write_inj },
    .{ .graph = graph_hc_unified_l1_hint4v2_noinj, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_hc_unified_l1_hint4v2_inj, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_hc_unified_l1_hint4v2_write_noinj, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_hc_unified_l1_hint4v2_write_inj, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_hc_unified_l1_hint5v2_noinj, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_hc_unified_l1_hint5v2_inj, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_hc_unified_l1_hint5v2_write_noinj, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_hc_unified_l1_hint5v2_write_inj, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_hc_unified_l1_hint6v2_noinj, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_hc_unified_l1_hint6v2_inj, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_hc_unified_l1_hint6v2_write_noinj, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_hc_unified_l1_hint6v2_write_inj, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_hc_unified_l2_hint8_noinj },
    .{ .graph = graph_hc_unified_l2_hint8_inj },
    .{ .graph = graph_hc_unified_l2_16_hint8_noinj },
    .{ .graph = graph_hc_unified_l2_16_hint8_inj },
    .{ .graph = graph_hc_unified_l2_q8g64_noinj },
    .{ .graph = graph_hc_unified_l2_q8g64_inj },
    .{ .graph = graph_hc_unified_l2_q8g64_pre243_noinj },
    .{ .graph = graph_hc_unified_l2_q8g64_pre243_inj },
    .{ .graph = graph_hc_unified_l2_hint4v2_noinj, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_hc_unified_l2_hint4v2_inj, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_hc_unified_l2_hint5v2_noinj, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_hc_unified_l2_hint5v2_inj, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_hc_unified_l2_hint6v2_noinj, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_hc_unified_l2_hint6v2_inj, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_hc_unified_l2_16_hint4v2_noinj, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_hc_unified_l2_16_hint4v2_inj, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_hc_unified_l2_16_hint5v2_noinj, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_hc_unified_l2_16_hint5v2_inj, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_hc_unified_l2_16_hint6v2_noinj, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_hc_unified_l2_16_hint6v2_inj, .unserved_math_mode = "mlx_safe" },
};

comptime {
    @setEvalBranchQuota(2_000_000);
    if (GRAPHS.len != 40) @compileError("unified_graphs.GRAPHS must contain exactly 40 unified HC graphs (20 L1 + 20 L2)");
    if (@sizeOf(HcUnifiedL1HintParams) != 4) @compileError("HcUnifiedL1HintParams must be 4 bytes");
    if (@sizeOf(HcUnifiedL1AffineParams) != 12) @compileError("HcUnifiedL1AffineParams must be 12 bytes");
    if (@sizeOf(HcUnifiedL2HintParams) != 4) @compileError("HcUnifiedL2HintParams must be 4 bytes");
    if (@sizeOf(HcUnifiedL2AffineParams) != 8) @compileError("HcUnifiedL2AffineParams must be 8 bytes");
    if (@sizeOf(params.HostParamsType(graph_hc_unified_l2_16_hint8_noinj.single)) != @sizeOf(HcUnifiedL2HintParams)) {
        @compileError("native16 L2 params size must match HcUnifiedL2HintParams");
    }
    if (@sizeOf(params.HostParamsType(graph_hc_unified_l2_q8g64_pre243_noinj.single)) != @sizeOf(HcUnifiedL2AffineParams)) {
        @compileError("pre243 L2 params size must match HcUnifiedL2AffineParams");
    }
    for (GRAPHS) |entry| {
        const abi = params.deriveRootAbiLayout(entry.graph.single, .metal);
        if (abi.buffers.len < 5) @compileError("unified HC graph missing buffers");
        if (abi.params_size < 4) @compileError("unified HC graph missing params");
    }
}

test "hc unified_graphs: all 14 unified KGDAG graphs derive valid Metal 4.0 ABI layouts" {
    inline for (GRAPHS) |entry| {
        const abi = comptime blk: {
            @setEvalBranchQuota(200_000);
            break :blk params.deriveRootAbiLayout(entry.graph.single, .metal);
        };
        try std.testing.expect(abi.buffers.len >= 5);
        try std.testing.expect(abi.params_size >= 4);
    }
}
