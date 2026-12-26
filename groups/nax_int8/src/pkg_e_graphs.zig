// SPDX-License-Identifier: Apache-2.0
//! Package E KGDAG graphs for `groups/nax_int8/` (150 graphs, zero copied cores):
//!   1. `hint8_moe.metal` modes 3 (`NaxInt8MoeCore` ext, 6 graphs) & 4 (`Hint8MoeV1GemvCore`, 3 graphs)
//!   2. `hint8_gemv.metal` STEP 2 (`NaxInt8GemvCore` ext, 12 graphs), `GEMV_SMEM_X=1` (`NaxInt8GenericGemvCore` ext, 12 graphs),
//!      STEP 5 Multi3 (`NaxInt8GemvCore` ext, 12 graphs)
//!   3. `hint8_decode.metal` STEP 3 (`Hint8FusedRotGemvCore`, 18 graphs), STEP 8 (`Hint8I8SmallMGemvCore`, 6 graphs),
//!      STEP 11 (`Hint8SwigluRotGemvCore`, 9 graphs), STEP 18 (`Hint8Q4G64AffineGemvCore`, 18 graphs)
//!   4. `hint8_decode.metal` LM-head STEP 6 (6), STEP 7 (1), STEP 9 (1), STEP 10 (6), STEP 12 (6), STEP 13 (1),
//!      STEP 15 (`Q2G64NaxSmallMCore` ext 8 + `Q2G64GemvTop32Core` ext SIMT/WideGemv 6), STEP 16 (1),
//!      STEP 17 (`Q2Top32RerankBlkCore` ext, 9), STEP 19 (9)
//! Note: `HINT8_STEP == 4` is dead in v1 (wrapper removed in commit `de2605a`, zero callers in `src/`).

const std = @import("std");
const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;

pub const GraphEntry = struct {
    graph: tree.Graph,
    unserved_math_mode: ?[]const u8 = null,
};

const ALL_DTYPES = [_]c.DType{ .float32, .bfloat16, .float16, .int8, .uint8, .int32, .uint32 };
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
    .indexed_list = false,
    .mask = false,
    .stencil_state = false,
};
const ROOT_CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = ALL_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS,
    .max_buffers = 14,
};

const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };
const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_F16: c.ValueType = .{ .dtype = .float16 };
const VT_I8: c.ValueType = .{ .dtype = .int8 };
const VT_U8: c.ValueType = .{ .dtype = .uint8 };
const VT_I32: c.ValueType = .{ .dtype = .int32 };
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

const TILES = [_]c.TileShape{.{ .m = 1, .n = 256, .k = 256 }};

fn roBuf(comptime name: []const u8, comptime vt: c.ValueType) c.OperandDecl {
    return .{ .name = name, .spec = .{ .buffer_ro = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .row } }, .required = true };
}
fn woBuf(comptime name: []const u8, comptime vt: c.ValueType) c.OperandDecl {
    return .{ .name = name, .spec = .{ .buffer_wo = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .row } }, .required = true };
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

fn makeSlots(comptime in_vt: c.ValueType, comptime out_vt: c.ValueType) tree.MapSlotContracts {
    return .{
        .in = .{
            .accepted_granularity = .row_segment,
            .accepted_tiles = &TILES,
            .accepted_type_pairs = &.{.{ .in = in_vt, .out = VT_F32 }},
            .accepted_width_ratio = RATIO_1_1,
            .accepted_transforms = c.TransformSet.only_none,
            .available_context = FULL_CONTEXT,
            .operand_constraints = ROOT_CONSTRAINTS,
            .supports_load_before_prologue = false,
        },
        .store = .{
            .accepted_granularity = .row_segment,
            .accepted_tiles = &TILES,
            .accepted_type_pairs = &.{.{ .in = VT_F32, .out = out_vt }},
            .accepted_width_ratio = RATIO_1_1,
            .accepted_transforms = c.TransformSet.only_none,
            .available_context = FULL_CONTEXT,
            .operand_constraints = ROOT_CONSTRAINTS,
            .supports_load_before_prologue = false,
        },
    };
}

fn makeMapGraph(
    comptime id: []const u8,
    comptime hdr: []const u8,
    comptime core_sym: []const u8,
    comptime loader_sym: []const u8,
    comptime store_sym: []const u8,
    comptime in_vt: c.ValueType,
    comptime out_vt: c.ValueType,
    comptime in_ops: []const c.OperandDecl,
    comptime out_ops: []const c.OperandDecl,
    comptime core_ops: []const c.OperandDecl,
    comptime smem: u32,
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
                .type_pairs = &.{.{ .in = in_vt, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = in_ops,
                .needs_context = ROW_COL_CONTEXT,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 256,
                .cpp_symbol = loader_sym,
                .cpp_header = hdr,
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
                .type_pairs = &.{.{ .in = VT_F32, .out = out_vt }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = out_ops,
                .needs_context = ROW_COL_CONTEXT,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 256,
                .cpp_symbol = store_sym,
                .cpp_header = hdr,
            },
            refStub(id ++ "_store"),
            METAL_ONLY,
            null,
            null,
        );
    };
    return .{ .single = .{ .map = tree.MapCore.initMinimalMetal(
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
            .operands = core_ops,
            .needs_context = c.ContextMask.empty,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 256,
            .cpp_symbol = core_sym,
            .cpp_header = hdr,
        },
        ROOT_CONSTRAINTS,
        smem,
        refStub(id),
        METAL_ONLY,
        .{ .in = &H.loader, .store = &H.store },
        makeSlots(in_vt, out_vt),
    ) } };
}

const HDR_MOE = "nax_int8/nax_int8_moe_core.qkh.hpp";
const HDR_GEMV = "nax_int8/nax_int8_gemv_core.qkh.hpp";
const HDR_GGEMV = "nax_int8/nax_int8_generic_gemv_core.qkh.hpp";
const HDR_DEC = "nax_int8/nax_int8_pkg_e_decode_core.qkh.hpp";
const HDR_Q2 = "nax_int8/q2_lm_head_core.qkh.hpp";
const HDR_LMH = "nax_int8/nax_int8_pkg_e_lmh_core.qkh.hpp";

const PARAM_NONE = [_]c.OperandDecl{};
const PARAM_XSROWS = [_]c.OperandDecl{scalarU32("xs_rows")};
const PARAM_MROWS = [_]c.OperandDecl{scalarU32("m_rows")};
const PARAM_SOFTCAP = [_]c.OperandDecl{ scalarU32("softcap_bits"), scalarU32("inv_softcap_bits") };
const PARAM_MROWS_SOFTCAP = [_]c.OperandDecl{ scalarU32("m_rows"), scalarU32("softcap_bits"), scalarU32("inv_softcap_bits") };

const Y_BF16 = [_]c.OperandDecl{woBuf("y", VT_BF16)};
const Y_F16 = [_]c.OperandDecl{woBuf("y", VT_F16)};
const Y_F32 = [_]c.OperandDecl{woBuf("y", VT_F32)};

fn vtOf(comptime dt: c.DType) c.ValueType {
    return .{ .dtype = dt };
}
fn yOps(comptime dt: c.DType) []const c.OperandDecl {
    return switch (dt) {
        .bfloat16 => &Y_BF16,
        .float16 => &Y_F16,
        .float32 => &Y_F32,
        else => @compileError("unsupported y dtype"),
    };
}
fn dtTag(comptime dt: c.DType) []const u8 {
    return switch (dt) {
        .bfloat16 => "bf16",
        .float16 => "f16",
        .float32 => "f32",
        else => @compileError("unsupported dtype"),
    };
}
fn gemvStoreSym(comptime dt: c.DType) []const u8 {
    return switch (dt) {
        .bfloat16 => "H8GemvExtStoreBf16",
        .float16 => "H8GemvExtStoreF16",
        .float32 => "H8GemvExtStoreF32",
        else => @compileError("unsupported store dtype"),
    };
}
fn moeStoreSym(comptime dt: c.DType) []const u8 {
    return switch (dt) {
        .bfloat16 => "Hint8MoeV1StoreBf16",
        .float16 => "Hint8MoeV1StoreF16",
        .float32 => "Hint8MoeV1StoreF32",
        else => @compileError("unsupported moe store dtype"),
    };
}

// =============================================================================
// 1. hint8_moe.metal modes 3 & 4 (`NaxInt8MoeCore` ext + `Hint8MoeV1GemvCore`)
// =============================================================================
const OPS_MOE_COOP_DIR = [_]c.OperandDecl{
    roBuf("xq", VT_I8), roBuf("xs", VT_F32), roBuf("w", VT_I8), roBuf("ws", VT_F32),
    roBuf("tiles", VT_U32), roBuf("tcount", VT_U32),
};
const OPS_MOE_COOP_MAP = OPS_MOE_COOP_DIR ++ [_]c.OperandDecl{roBuf("rmap", VT_U32)};
const OPS_MOE_GEMV = [_]c.OperandDecl{
    roBuf("x_rot", VT_F32), roBuf("w", VT_I8), roBuf("ws", VT_F32), roBuf("inds", VT_U32),
};

pub const MoeCoopEntry = struct {
    id: [:0]const u8,
    mapped: bool,
    out_dt: c.DType,
    smem: u32,
    graph: tree.Graph,
};

fn makeMoeCoopEntry(comptime mapped: bool, comptime out_dt: c.DType) MoeCoopEntry {
    const id = "nax_int8_pkg_e_moe_coop_" ++ (if (mapped) "map_" else "dir_") ++ dtTag(out_dt);
    const smem: u32 = if (mapped) 32768 else 24576;
    return .{
        .id = id,
        .mapped = mapped,
        .out_dt = out_dt,
        .smem = smem,
        .graph = makeMapGraph(
            id,
            HDR_MOE,
            "NaxInt8MoeCore",
            if (mapped) "Hint8MoeV1CoopMappedLoader" else "Hint8MoeV1CoopDirectLoader",
            moeStoreSym(out_dt),
            VT_I8,
            vtOf(out_dt),
            if (mapped) &OPS_MOE_COOP_MAP else &OPS_MOE_COOP_DIR,
            yOps(out_dt),
            &PARAM_XSROWS,
            smem,
        ),
    };
}

pub const MOE_COOP_TABLE = [_]MoeCoopEntry{
    makeMoeCoopEntry(false, .bfloat16),
    makeMoeCoopEntry(false, .float16),
    makeMoeCoopEntry(false, .float32),
    makeMoeCoopEntry(true, .bfloat16),
    makeMoeCoopEntry(true, .float16),
    makeMoeCoopEntry(true, .float32),
};

pub const MoeGemvEntry = struct {
    id: [:0]const u8,
    out_dt: c.DType,
    graph: tree.Graph,
};

fn makeMoeGemvEntry(comptime out_dt: c.DType) MoeGemvEntry {
    const id = "nax_int8_pkg_e_moe_gemv_" ++ dtTag(out_dt);
    return .{
        .id = id,
        .out_dt = out_dt,
        .graph = makeMapGraph(
            id,
            HDR_MOE,
            "Hint8MoeV1GemvCore",
            "Hint8MoeV1GemvLoader",
            moeStoreSym(out_dt),
            VT_F32,
            vtOf(out_dt),
            &OPS_MOE_GEMV,
            yOps(out_dt),
            &PARAM_NONE,
            0,
        ),
    };
}

pub const MOE_GEMV_TABLE = [_]MoeGemvEntry{
    makeMoeGemvEntry(.bfloat16),
    makeMoeGemvEntry(.float16),
    makeMoeGemvEntry(.float32),
};

// =============================================================================
// 2. hint8_gemv.metal STEP 2, SMEM_X, STEP 5 Multi3 (`NaxInt8GemvCore` & `NaxInt8GenericGemvCore` ext)
// =============================================================================
const OPS_GEMV_BF16 = [_]c.OperandDecl{ roBuf("x_rot", VT_BF16), roBuf("wq", VT_I8), roBuf("ws", VT_F32) };
const OPS_GEMV_F32 = [_]c.OperandDecl{ roBuf("x_rot", VT_F32), roBuf("wq", VT_I8), roBuf("ws", VT_F32) };
const OPS_M3_BF16 = [_]c.OperandDecl{ roBuf("x0", VT_BF16), roBuf("x1", VT_BF16), roBuf("x2", VT_BF16), roBuf("wq", VT_I8), roBuf("ws", VT_F32) };
const OPS_M3_F32 = [_]c.OperandDecl{ roBuf("x0", VT_F32), roBuf("x1", VT_F32), roBuf("x2", VT_F32), roBuf("wq", VT_I8), roBuf("ws", VT_F32) };

pub const GemvExtEntry = struct {
    id: [:0]const u8,
    x_dt: c.DType,
    out_dt: c.DType,
    min_m: u32,
    max_m: u32,
    smem: u32,
    graph: tree.Graph,
};

fn makeGemvStep2Entry(comptime x_dt: c.DType, comptime out_dt: c.DType, comptime bm1: bool) GemvExtEntry {
    const id = "nax_int8_pkg_e_gemv_s2_" ++ dtTag(x_dt) ++ "_" ++ dtTag(out_dt) ++ (if (bm1) "_bm1" else "_bm16");
    const loader = if (x_dt == .bfloat16)
        (if (bm1) "H8GemvExtBf16Bm1Loader" else "H8GemvExtBf16Bm16Loader")
    else
        (if (bm1) "H8GemvExtF32Bm1Loader" else "H8GemvExtF32Bm16Loader");
    return .{
        .id = id,
        .x_dt = x_dt,
        .out_dt = out_dt,
        .min_m = if (bm1) 1 else 2,
        .max_m = if (bm1) 1 else 16,
        .smem = 0,
        .graph = makeMapGraph(
            id,
            HDR_GEMV,
            "NaxInt8GemvCore",
            loader,
            gemvStoreSym(out_dt),
            vtOf(x_dt),
            vtOf(out_dt),
            if (x_dt == .bfloat16) &OPS_GEMV_BF16 else &OPS_GEMV_F32,
            yOps(out_dt),
            &PARAM_NONE,
            0,
        ),
    };
}

pub const GEMV_STEP2_TABLE = [_]GemvExtEntry{
    makeGemvStep2Entry(.bfloat16, .bfloat16, true),
    makeGemvStep2Entry(.bfloat16, .float16, true),
    makeGemvStep2Entry(.bfloat16, .float32, true),
    makeGemvStep2Entry(.float32, .bfloat16, true),
    makeGemvStep2Entry(.float32, .float16, true),
    makeGemvStep2Entry(.float32, .float32, true),
    makeGemvStep2Entry(.bfloat16, .bfloat16, false),
    makeGemvStep2Entry(.bfloat16, .float16, false),
    makeGemvStep2Entry(.bfloat16, .float32, false),
    makeGemvStep2Entry(.float32, .bfloat16, false),
    makeGemvStep2Entry(.float32, .float16, false),
    makeGemvStep2Entry(.float32, .float32, false),
};

fn makeGemvSmemXEntry(comptime x_dt: c.DType, comptime out_dt: c.DType, comptime bm1: bool) GemvExtEntry {
    const id = "nax_int8_pkg_e_gemv_smemx_" ++ dtTag(x_dt) ++ "_" ++ dtTag(out_dt) ++ (if (bm1) "_bm1" else "_bm8");
    const loader = if (x_dt == .bfloat16)
        (if (bm1) "H8GemvSmemXBf16Bm1Loader" else "H8GemvSmemXBf16Bm8Loader")
    else
        (if (bm1) "H8GemvSmemXF32Bm1Loader" else "H8GemvSmemXF32Bm8Loader");
    const elem_sz: u32 = if (x_dt == .bfloat16) 2 else 4;
    const smem: u32 = 2 * (if (bm1) @as(u32, 1) else @as(u32, 8)) * 256 * elem_sz;
    return .{
        .id = id,
        .x_dt = x_dt,
        .out_dt = out_dt,
        .min_m = if (bm1) 1 else 2,
        .max_m = if (bm1) 1 else 8,
        .smem = smem,
        .graph = makeMapGraph(
            id,
            HDR_GGEMV,
            "NaxInt8GenericGemvCore",
            loader,
            gemvStoreSym(out_dt),
            vtOf(x_dt),
            vtOf(out_dt),
            if (x_dt == .bfloat16) &OPS_GEMV_BF16 else &OPS_GEMV_F32,
            yOps(out_dt),
            &PARAM_NONE,
            smem,
        ),
    };
}

pub const GEMV_SMEMX_TABLE = [_]GemvExtEntry{
    makeGemvSmemXEntry(.bfloat16, .bfloat16, true),
    makeGemvSmemXEntry(.bfloat16, .float16, true),
    makeGemvSmemXEntry(.bfloat16, .float32, true),
    makeGemvSmemXEntry(.float32, .bfloat16, true),
    makeGemvSmemXEntry(.float32, .float16, true),
    makeGemvSmemXEntry(.float32, .float32, true),
    makeGemvSmemXEntry(.bfloat16, .bfloat16, false),
    makeGemvSmemXEntry(.bfloat16, .float16, false),
    makeGemvSmemXEntry(.bfloat16, .float32, false),
    makeGemvSmemXEntry(.float32, .bfloat16, false),
    makeGemvSmemXEntry(.float32, .float16, false),
    makeGemvSmemXEntry(.float32, .float32, false),
};

fn makeGemvMulti3Entry(comptime x_dt: c.DType, comptime out_dt: c.DType, comptime bm1: bool) GemvExtEntry {
    const id = "nax_int8_pkg_e_gemv_m3_" ++ dtTag(x_dt) ++ "_" ++ dtTag(out_dt) ++ (if (bm1) "_bm1" else "_bm16");
    const loader = if (x_dt == .bfloat16)
        (if (bm1) "H8GemvM3Bf16Bm1Loader" else "H8GemvM3Bf16Bm16Loader")
    else
        (if (bm1) "H8GemvM3F32Bm1Loader" else "H8GemvM3F32Bm16Loader");
    return .{
        .id = id,
        .x_dt = x_dt,
        .out_dt = out_dt,
        .min_m = if (bm1) 1 else 2,
        .max_m = if (bm1) 1 else 16,
        .smem = 0,
        .graph = makeMapGraph(
            id,
            HDR_GEMV,
            "NaxInt8GemvCore",
            loader,
            gemvStoreSym(out_dt),
            vtOf(x_dt),
            vtOf(out_dt),
            if (x_dt == .bfloat16) &OPS_M3_BF16 else &OPS_M3_F32,
            yOps(out_dt),
            &PARAM_NONE,
            0,
        ),
    };
}

pub const GEMV_MULTI3_TABLE = [_]GemvExtEntry{
    makeGemvMulti3Entry(.bfloat16, .bfloat16, true),
    makeGemvMulti3Entry(.bfloat16, .float16, true),
    makeGemvMulti3Entry(.bfloat16, .float32, true),
    makeGemvMulti3Entry(.float32, .bfloat16, true),
    makeGemvMulti3Entry(.float32, .float16, true),
    makeGemvMulti3Entry(.float32, .float32, true),
    makeGemvMulti3Entry(.bfloat16, .bfloat16, false),
    makeGemvMulti3Entry(.bfloat16, .float16, false),
    makeGemvMulti3Entry(.bfloat16, .float32, false),
    makeGemvMulti3Entry(.float32, .bfloat16, false),
    makeGemvMulti3Entry(.float32, .float16, false),
    makeGemvMulti3Entry(.float32, .float32, false),
};

// =============================================================================
// 3. Unique Decode GEMV Cores (STEP 3, STEP 8, STEP 11, STEP 18)
// =============================================================================
const OPS_S3_BF16 = [_]c.OperandDecl{ roBuf("x", VT_BF16), roBuf("wq", VT_I8), roBuf("ws", VT_F32) };
const OPS_S3_F16 = [_]c.OperandDecl{ roBuf("x", VT_F16), roBuf("wq", VT_I8), roBuf("ws", VT_F32) };
const OPS_S3_F32 = [_]c.OperandDecl{ roBuf("x", VT_F32), roBuf("wq", VT_I8), roBuf("ws", VT_F32) };
const OPS_S8 = [_]c.OperandDecl{ roBuf("xq", VT_I8), roBuf("xs", VT_F32), roBuf("wq", VT_I8), roBuf("ws", VT_F32) };
const OPS_S11_BF16 = [_]c.OperandDecl{ roBuf("x_gu", VT_BF16), roBuf("wq", VT_I8), roBuf("ws", VT_F32) };
const OPS_S11_F16 = [_]c.OperandDecl{ roBuf("x_gu", VT_F16), roBuf("wq", VT_I8), roBuf("ws", VT_F32) };
const OPS_S11_F32 = [_]c.OperandDecl{ roBuf("x_gu", VT_F32), roBuf("wq", VT_I8), roBuf("ws", VT_F32) };

fn makeS3Entry(comptime x_dt: c.DType, comptime out_dt: c.DType, comptime bm1: bool) GemvExtEntry {
    const id = "nax_int8_pkg_e_s3_frot_" ++ dtTag(x_dt) ++ "_" ++ dtTag(out_dt) ++ (if (bm1) "_bm1" else "_bm16");
    const loader = switch (x_dt) {
        .bfloat16 => if (bm1) "H8FusedRotBf16Bm1Loader" else "H8FusedRotBf16Bm16Loader",
        .float16 => if (bm1) "H8FusedRotF16Bm1Loader" else "H8FusedRotF16Bm16Loader",
        .float32 => if (bm1) "H8FusedRotF32Bm1Loader" else "H8FusedRotF32Bm16Loader",
        else => @compileError("bad x_dt"),
    };
    const in_ops = switch (x_dt) {
        .bfloat16 => &OPS_S3_BF16,
        .float16 => &OPS_S3_F16,
        .float32 => &OPS_S3_F32,
        else => @compileError("bad x_dt"),
    };
    const smem: u32 = if (bm1) 1024 else 16384;
    return .{
        .id = id,
        .x_dt = x_dt,
        .out_dt = out_dt,
        .min_m = if (bm1) 1 else 2,
        .max_m = if (bm1) 1 else 16,
        .smem = smem,
        .graph = makeMapGraph(id, HDR_DEC, "Hint8FusedRotGemvCore", loader, gemvStoreSym(out_dt), vtOf(x_dt), vtOf(out_dt), in_ops, yOps(out_dt), &PARAM_NONE, smem),
    };
}

pub const FUSED_ROT_S3_TABLE = [_]GemvExtEntry{
    makeS3Entry(.bfloat16, .bfloat16, true),
    makeS3Entry(.bfloat16, .float16, true),
    makeS3Entry(.bfloat16, .float32, true),
    makeS3Entry(.float16, .bfloat16, true),
    makeS3Entry(.float16, .float16, true),
    makeS3Entry(.float16, .float32, true),
    makeS3Entry(.float32, .bfloat16, true),
    makeS3Entry(.float32, .float16, true),
    makeS3Entry(.float32, .float32, true),
    makeS3Entry(.bfloat16, .bfloat16, false),
    makeS3Entry(.bfloat16, .float16, false),
    makeS3Entry(.bfloat16, .float32, false),
    makeS3Entry(.float16, .bfloat16, false),
    makeS3Entry(.float16, .float16, false),
    makeS3Entry(.float16, .float32, false),
    makeS3Entry(.float32, .bfloat16, false),
    makeS3Entry(.float32, .float16, false),
    makeS3Entry(.float32, .float32, false),
};

pub const I8SmallMEntry = struct {
    id: [:0]const u8,
    out_dt: c.DType,
    min_m: u32,
    max_m: u32,
    graph: tree.Graph,
};

fn makeS8Entry(comptime out_dt: c.DType, comptime bm1: bool) I8SmallMEntry {
    const id = "nax_int8_pkg_e_s8_i8sm_" ++ dtTag(out_dt) ++ (if (bm1) "_bm1" else "_bm16");
    return .{
        .id = id,
        .out_dt = out_dt,
        .min_m = if (bm1) 1 else 2,
        .max_m = if (bm1) 1 else 16,
        .graph = makeMapGraph(
            id,
            HDR_DEC,
            "Hint8I8SmallMGemvCore",
            if (bm1) "H8I8SmallMBm1Loader" else "H8I8SmallMBm16Loader",
            gemvStoreSym(out_dt),
            VT_I8,
            vtOf(out_dt),
            &OPS_S8,
            yOps(out_dt),
            &PARAM_NONE,
            0,
        ),
    };
}

pub const I8_SMALLM_S8_TABLE = [_]I8SmallMEntry{
    makeS8Entry(.bfloat16, true),
    makeS8Entry(.float16, true),
    makeS8Entry(.float32, true),
    makeS8Entry(.bfloat16, false),
    makeS8Entry(.float16, false),
    makeS8Entry(.float32, false),
};

fn makeS11Entry(comptime x_dt: c.DType, comptime out_dt: c.DType) GemvExtEntry {
    const id = "nax_int8_pkg_e_s11_swiglu_" ++ dtTag(x_dt) ++ "_" ++ dtTag(out_dt);
    const loader = switch (x_dt) {
        .bfloat16 => "H8SwigluRotBf16Loader",
        .float16 => "H8SwigluRotF16Loader",
        .float32 => "H8SwigluRotF32Loader",
        else => @compileError("bad x_dt"),
    };
    const in_ops = switch (x_dt) {
        .bfloat16 => &OPS_S11_BF16,
        .float16 => &OPS_S11_F16,
        .float32 => &OPS_S11_F32,
        else => @compileError("bad x_dt"),
    };
    return .{
        .id = id,
        .x_dt = x_dt,
        .out_dt = out_dt,
        .min_m = 1,
        .max_m = 4,
        .smem = 4096,
        .graph = makeMapGraph(id, HDR_DEC, "Hint8SwigluRotGemvCore", loader, gemvStoreSym(out_dt), vtOf(x_dt), vtOf(out_dt), in_ops, yOps(out_dt), &PARAM_NONE, 4096),
    };
}

pub const SWIGLU_ROT_S11_TABLE = [_]GemvExtEntry{
    makeS11Entry(.bfloat16, .bfloat16),
    makeS11Entry(.bfloat16, .float16),
    makeS11Entry(.bfloat16, .float32),
    makeS11Entry(.float16, .bfloat16),
    makeS11Entry(.float16, .float16),
    makeS11Entry(.float16, .float32),
    makeS11Entry(.float32, .bfloat16),
    makeS11Entry(.float32, .float16),
    makeS11Entry(.float32, .float32),
};

pub const Q4AffS18Entry = struct {
    id: [:0]const u8,
    x_dt: c.DType,
    sb_dt: c.DType,
    out_dt: c.DType,
    staged: bool,
    smem: u32,
    graph: tree.Graph,
};

fn q4AffOps(comptime x_dt: c.DType, comptime sb_dt: c.DType) []const c.OperandDecl {
    const S = struct {
        const ops = [_]c.OperandDecl{
            roBuf("x_rot", vtOf(x_dt)),
            roBuf("w", VT_U32),
            roBuf("scales", vtOf(sb_dt)),
            roBuf("biases", vtOf(sb_dt)),
        };
    };
    return &S.ops;
}

fn q4AffLoader(comptime x_dt: c.DType, comptime sb_dt: c.DType, comptime staged: bool) []const u8 {
    if (!staged) {
        if (x_dt == .bfloat16 and sb_dt == .bfloat16) return "H8Q4AffDirBfBfLoader";
        if (x_dt == .bfloat16 and sb_dt == .float16) return "H8Q4AffDirBfF16Loader";
        if (x_dt == .float16 and sb_dt == .float16) return "H8Q4AffDirF16F16Loader";
        if (x_dt == .float16 and sb_dt == .bfloat16) return "H8Q4AffDirF16BfLoader";
        if (x_dt == .float32 and sb_dt == .float32) return "H8Q4AffDirF32F32Loader";
        if (x_dt == .float32 and sb_dt == .bfloat16) return "H8Q4AffDirF32BfLoader";
    } else {
        if (x_dt == .bfloat16 and sb_dt == .bfloat16) return "H8Q4AffStgBfBfLoader";
        if (x_dt == .bfloat16 and sb_dt == .float16) return "H8Q4AffStgBfF16Loader";
        if (x_dt == .float16 and sb_dt == .float16) return "H8Q4AffStgF16F16Loader";
        if (x_dt == .float16 and sb_dt == .bfloat16) return "H8Q4AffStgF16BfLoader";
    }
    @compileError("unsupported Q4 affine (x_dt, sb_dt, staged)");
}

fn makeS18Entry(comptime x_dt: c.DType, comptime sb_dt: c.DType, comptime out_dt: c.DType, comptime staged: bool) Q4AffS18Entry {
    const id = "nax_int8_pkg_e_s18_q4aff_" ++ (if (staged) "stg_" else "dir_") ++ dtTag(x_dt) ++ "_" ++ dtTag(sb_dt) ++ "_" ++ dtTag(out_dt);
    const smem: u32 = if (staged) 16384 else 0;
    return .{
        .id = id,
        .x_dt = x_dt,
        .sb_dt = sb_dt,
        .out_dt = out_dt,
        .staged = staged,
        .smem = smem,
        .graph = makeMapGraph(
            id,
            HDR_DEC,
            "Hint8Q4G64AffineGemvCore",
            q4AffLoader(x_dt, sb_dt, staged),
            gemvStoreSym(out_dt),
            vtOf(x_dt),
            vtOf(out_dt),
            q4AffOps(x_dt, sb_dt),
            yOps(out_dt),
            &PARAM_NONE,
            smem,
        ),
    };
}

pub const Q4_AFFINE_S18_TABLE = [_]Q4AffS18Entry{
    // Direct (smem = 0, STAGE_X=0, SUM64=0)
    makeS18Entry(.bfloat16, .bfloat16, .bfloat16, false),
    makeS18Entry(.bfloat16, .bfloat16, .float16, false),
    makeS18Entry(.bfloat16, .bfloat16, .float32, false),
    makeS18Entry(.float16, .float16, .float16, false),
    makeS18Entry(.float16, .float16, .bfloat16, false),
    makeS18Entry(.float16, .float16, .float32, false),
    makeS18Entry(.float32, .float32, .float32, false),
    makeS18Entry(.float32, .bfloat16, .bfloat16, false),
    makeS18Entry(.bfloat16, .float16, .bfloat16, false),
    makeS18Entry(.bfloat16, .float16, .float32, false),
    makeS18Entry(.float16, .bfloat16, .bfloat16, false),
    // Staged (smem = 16384, STAGE_X=1, SUM64 in {0, 1})
    makeS18Entry(.bfloat16, .bfloat16, .bfloat16, true),
    makeS18Entry(.bfloat16, .bfloat16, .float16, true),
    makeS18Entry(.bfloat16, .bfloat16, .float32, true),
    makeS18Entry(.float16, .float16, .float16, true),
    makeS18Entry(.float16, .float16, .bfloat16, true),
    makeS18Entry(.float16, .float16, .float32, true),
    makeS18Entry(.bfloat16, .float16, .bfloat16, true),
    makeS18Entry(.bfloat16, .float16, .float32, true),
    makeS18Entry(.float16, .bfloat16, .bfloat16, true),
};

// =============================================================================
// 4. LM-Head Cores (STEP 6, 7, 9, 10, 12, 13, 15, 16, 17, 19; STEP 4 dead/dropped)
// =============================================================================
const OUT_VI = [_]c.OperandDecl{ woBuf("out_v", VT_F32), woBuf("out_i", VT_I32) };
const OUT_VIMS = [_]c.OperandDecl{ woBuf("out_v", VT_F32), woBuf("out_i", VT_I32), woBuf("out_max", VT_F32), woBuf("out_sum", VT_F32) };
const OUT_PMASS = [_]c.OperandDecl{woBuf("pmass", VT_F32)};
const OUT_Q4 = [_]c.OperandDecl{ woBuf("wq_q4", VT_U8), woBuf("ws_q4", VT_F16) };
const OUT_TOPK = [_]c.OperandDecl{ woBuf("top_ids", VT_I32), woBuf("top_lps", VT_F32) };
const OUT_TOPIDS = [_]c.OperandDecl{woBuf("top_ids", VT_I32)};

pub const LmhXRotEntry = struct {
    id: [:0]const u8,
    x_dt: c.DType,
    min_m: u32,
    max_m: u32,
    smem: u32,
    graph: tree.Graph,
};

fn lmhXRotLoader(comptime x_dt: c.DType, comptime bm1: bool) []const u8 {
    return switch (x_dt) {
        .float16 => if (bm1) "LmhXRotF16Bm1Loader" else "LmhXRotF16Bm16Loader",
        .bfloat16 => if (bm1) "LmhXRotBf16Bm1Loader" else "LmhXRotBf16Bm16Loader",
        .float32 => if (bm1) "LmhXRotF32Bm1Loader" else "LmhXRotF32Bm16Loader",
        else => @compileError("bad lmh x_dt"),
    };
}

fn s6Ops(comptime x_dt: c.DType) []const c.OperandDecl {
    const S = struct {
        const ops = [_]c.OperandDecl{ roBuf("x_rot", vtOf(x_dt)), roBuf("wq", VT_I8), roBuf("ws", VT_F32), roBuf("mask", VT_U8) };
    };
    return &S.ops;
}

fn makeS6Entry(comptime x_dt: c.DType, comptime bm1: bool) LmhXRotEntry {
    const id = "nax_int8_pkg_e_lmh_s6_" ++ dtTag(x_dt) ++ (if (bm1) "_bm1" else "_bm16");
    const smem: u32 = if (bm1) 64 else 1024;
    return .{
        .id = id,
        .x_dt = x_dt,
        .min_m = if (bm1) 1 else 2,
        .max_m = if (bm1) 1 else 16,
        .smem = smem,
        .graph = makeMapGraph(id, HDR_LMH, "Hint8BlockArgmaxCore", lmhXRotLoader(x_dt, bm1), "LmhOutVStore", vtOf(x_dt), VT_F32, s6Ops(x_dt), &OUT_VI, &PARAM_SOFTCAP, smem),
    };
}

pub const LMH_S6_TABLE = [_]LmhXRotEntry{
    makeS6Entry(.float16, true),
    makeS6Entry(.bfloat16, true),
    makeS6Entry(.float32, true),
    makeS6Entry(.float16, false),
    makeS6Entry(.bfloat16, false),
    makeS6Entry(.float32, false),
};

const OPS_S7_S16 = [_]c.OperandDecl{ roBuf("out_v", VT_F32), roBuf("out_i", VT_I32) };
pub const graph_lmh_s7_pass2 = makeMapGraph("nax_int8_pkg_e_lmh_s7_pass2", HDR_LMH, "Hint8BlockArgmaxReduceCore", "LmhOutVLoader", "LmhPmassStore", VT_F32, VT_F32, &OPS_S7_S16, &OUT_PMASS, &PARAM_NONE, 64);

const OPS_S9 = [_]c.OperandDecl{ roBuf("wq", VT_I8), roBuf("ws", VT_F32) };
pub const graph_lmh_s9_h8_to_q4 = makeMapGraph("nax_int8_pkg_e_lmh_s9_h8_to_q4", HDR_LMH, "Hint8ToQ4G64Core", "LmhWqI8Loader", "LmhQ4Store", VT_I8, VT_U8, &OPS_S9, &OUT_Q4, &PARAM_NONE, 0);

fn q4LmhOps(comptime x_dt: c.DType) []const c.OperandDecl {
    const S = struct {
        const ops = [_]c.OperandDecl{ roBuf("x_rot", vtOf(x_dt)), roBuf("wq_q4", VT_U8), roBuf("ws_q4", VT_F16), roBuf("mask", VT_U8) };
    };
    return &S.ops;
}

fn makeS10Entry(comptime x_dt: c.DType, comptime bm1: bool) LmhXRotEntry {
    const id = "nax_int8_pkg_e_lmh_s10_" ++ dtTag(x_dt) ++ (if (bm1) "_bm1" else "_bm16");
    const smem: u32 = if (bm1) 64 else 1024;
    return .{
        .id = id,
        .x_dt = x_dt,
        .min_m = if (bm1) 1 else 2,
        .max_m = if (bm1) 1 else 16,
        .smem = smem,
        .graph = makeMapGraph(id, HDR_LMH, "Q4G64BlockArgmaxCore", lmhXRotLoader(x_dt, bm1), "LmhOutVStore", vtOf(x_dt), VT_F32, q4LmhOps(x_dt), &OUT_VI, &PARAM_SOFTCAP, smem),
    };
}

pub const LMH_S10_TABLE = [_]LmhXRotEntry{
    makeS10Entry(.float16, true),
    makeS10Entry(.bfloat16, true),
    makeS10Entry(.float32, true),
    makeS10Entry(.float16, false),
    makeS10Entry(.bfloat16, false),
    makeS10Entry(.float32, false),
};

fn makeS12Entry(comptime x_dt: c.DType, comptime bm1: bool) LmhXRotEntry {
    const id = "nax_int8_pkg_e_lmh_s12_" ++ dtTag(x_dt) ++ (if (bm1) "_bm1" else "_bm16");
    const smem: u32 = if (bm1) 256 else 4096;
    return .{
        .id = id,
        .x_dt = x_dt,
        .min_m = if (bm1) 1 else 2,
        .max_m = if (bm1) 1 else 16,
        .smem = smem,
        .graph = makeMapGraph(id, HDR_LMH, "Q4G64TopKPass1Core", lmhXRotLoader(x_dt, bm1), "LmhOutVStore", vtOf(x_dt), VT_F32, q4LmhOps(x_dt), &OUT_VIMS, &PARAM_SOFTCAP, smem),
    };
}

pub const LMH_S12_TABLE = [_]LmhXRotEntry{
    makeS12Entry(.float16, true),
    makeS12Entry(.bfloat16, true),
    makeS12Entry(.float32, true),
    makeS12Entry(.float16, false),
    makeS12Entry(.bfloat16, false),
    makeS12Entry(.float32, false),
};

const OPS_S13 = [_]c.OperandDecl{ roBuf("out_v", VT_F32), roBuf("out_i", VT_I32), roBuf("out_max", VT_F32), roBuf("out_sum", VT_F32) };
pub const graph_lmh_s13_q4_pass2 = makeMapGraph("nax_int8_pkg_e_lmh_s13_q4_pass2", HDR_LMH, "Q4G64TopKPass2Core", "LmhOutVLoader", "LmhTopIdsStore", VT_F32, VT_I32, &OPS_S13, &OUT_TOPK, &PARAM_NONE, 576);

// STEP 15 (`Q2G64NaxSmallMCore` extended: W2A16, BN=64 & BN=128, M=1..128; Q2_WIDE_NAX_I8 dropped as unused)
const OPS_S15_W2A16 = [_]c.OperandDecl{ roBuf("x_rot", VT_F16), roBuf("wq_q2", VT_U8), roBuf("ws_q2", VT_F16), roBuf("wb_q2", VT_F16), roBuf("mask", VT_U8) };

pub const LmhS15Entry = struct {
    id: [:0]const u8,
    bn: u32,
    need_lse: bool,
    smem: u32,
    graph: tree.Graph,
};

fn makeS15Entry(comptime bn: u32, comptime need_lse: bool) LmhS15Entry {
    const id = "nax_int8_pkg_e_lmh_s15_w2a16_" ++ (if (bn == 64) "bn64_" else "bn128_") ++ (if (need_lse) "lse" else "nolse");
    const loader = if (bn == 64)
        (if (need_lse) "Q2NaxExtW2A16Bn64LseLoader" else "Q2NaxExtW2A16Bn64NoLseLoader")
    else
        (if (need_lse) "Q2NaxExtW2A16Bn128LseLoader" else "Q2NaxExtW2A16Bn128NoLseLoader");
    const smem: u32 = if (bn == 64) 9216 else 18432;
    return .{
        .id = id,
        .bn = bn,
        .need_lse = need_lse,
        .smem = smem,
        .graph = makeMapGraph(
            id,
            HDR_Q2,
            "Q2G64NaxSmallMCore",
            loader,
            "Q2G64Pass1Store",
            VT_F16,
            VT_F32,
            &OPS_S15_W2A16,
            if (need_lse) &OUT_VIMS else &OUT_VI,
            &PARAM_MROWS_SOFTCAP,
            smem,
        ),
    };
}

pub const LMH_S15_TABLE = [_]LmhS15Entry{
    makeS15Entry(64, false),
    makeS15Entry(64, true),
    makeS15Entry(128, false),
    makeS15Entry(128, true),
};

// STEP 15 SIMT GEMV & WideGemv (`Q2G64GemvTop32Core` extended: STAGE_X=0, SUM64_TG=0|1, M=1..128, WIDE_REG_W=0|1)
pub const LmhS15GemvEntry = struct {
    id: [:0]const u8,
    tm: u32, // 1 or 8
    wide_reg_w: bool,
    need_lse: bool,
    smem: u32,
    graph: tree.Graph,
};

fn makeS15GemvEntry(comptime tm: u32, comptime wide_reg_w: bool, comptime need_lse: bool) LmhS15GemvEntry {
    const mtag = if (wide_reg_w) "widereg_" else if (tm == 1) "tm1_" else "tm8_";
    const id = "nax_int8_pkg_e_lmh_s15_gemv_" ++ mtag ++ (if (need_lse) "lse" else "nolse");
    const loader = if (wide_reg_w)
        (if (need_lse) "Q2GemvExtWideRegLseLoader" else "Q2GemvExtWideRegNoLseLoader")
    else if (tm == 1)
        (if (need_lse) "Q2GemvExtTm1LseLoader" else "Q2GemvExtTm1NoLseLoader")
    else
        (if (need_lse) "Q2GemvExtTm8LseLoader" else "Q2GemvExtTm8NoLseLoader");
    const smem: u32 = if (wide_reg_w) (if (need_lse) 27648 else 26624) else tm * 384;
    return .{
        .id = id,
        .tm = tm,
        .wide_reg_w = wide_reg_w,
        .need_lse = need_lse,
        .smem = smem,
        .graph = makeMapGraph(
            id,
            HDR_Q2,
            "Q2G64GemvTop32Core",
            loader,
            "Q2G64Pass1Store",
            VT_F16,
            VT_F32,
            &OPS_S15_W2A16,
            if (need_lse) &OUT_VIMS else &OUT_VI,
            &PARAM_MROWS_SOFTCAP,
            smem,
        ),
    };
}

pub const LMH_S15_GEMV_TABLE = [_]LmhS15GemvEntry{
    makeS15GemvEntry(1, false, false),
    makeS15GemvEntry(1, false, true),
    makeS15GemvEntry(8, false, false),
    makeS15GemvEntry(8, false, true),
    makeS15GemvEntry(8, true, false),
    makeS15GemvEntry(8, true, true),
};

pub const graph_lmh_s16_q2_fast_merge = makeMapGraph("nax_int8_pkg_e_lmh_s16_q2_fast_merge", HDR_LMH, "Q2G64FastMergeCore", "LmhOutVLoader", "LmhTopIdsStore", VT_F32, VT_I32, &OPS_S7_S16, &OUT_TOPIDS, &PARAM_NONE, 64);

// STEP 17 (`Q2Top32RerankBlkCore` extended: {f16, bf16, f32} x {lse, topk, greedy})
pub const S17Mode = enum(u8) { lse, topk, greedy };

pub const LmhS17Entry = struct {
    id: [:0]const u8,
    x_dt: c.DType,
    mode: S17Mode,
    smem: u32,
    graph: tree.Graph,
};

fn s17Ops(comptime x_dt: c.DType, comptime need_lse: bool) []const c.OperandDecl {
    if (need_lse) {
        const S = struct {
            const ops = [_]c.OperandDecl{
                roBuf("x_rot", vtOf(x_dt)), roBuf("wq", VT_I8), roBuf("ws", VT_F32),
                roBuf("out_v", VT_F32), roBuf("out_i", VT_I32), roBuf("out_max", VT_F32), roBuf("out_sum", VT_F32),
            };
        };
        return &S.ops;
    } else {
        const S = struct {
            const ops = [_]c.OperandDecl{
                roBuf("x_rot", vtOf(x_dt)), roBuf("wq", VT_I8), roBuf("ws", VT_F32),
                roBuf("out_v", VT_F32), roBuf("out_i", VT_I32),
            };
        };
        return &S.ops;
    }
}

fn s17Loader(comptime x_dt: c.DType, comptime mode: S17Mode) []const u8 {
    return switch (x_dt) {
        .float16 => switch (mode) {
            .lse => "Q2RerankExtF16LseLoader",
            .topk => "Q2RerankExtF16TopKLoader",
            .greedy => "Q2RerankExtF16GreedyLoader",
        },
        .bfloat16 => switch (mode) {
            .lse => "Q2RerankExtBf16LseLoader",
            .topk => "Q2RerankExtBf16TopKLoader",
            .greedy => "Q2RerankExtBf16GreedyLoader",
        },
        .float32 => switch (mode) {
            .lse => "Q2RerankExtF32LseLoader",
            .topk => "Q2RerankExtF32TopKLoader",
            .greedy => "Q2RerankExtF32GreedyLoader",
        },
        else => @compileError("bad s17 x_dt"),
    };
}

fn makeS17Entry(comptime x_dt: c.DType, comptime mode: S17Mode) LmhS17Entry {
    const mtag = switch (mode) {
        .lse => "lse",
        .topk => "topk",
        .greedy => "greedy",
    };
    const id = "nax_int8_pkg_e_lmh_s17_" ++ dtTag(x_dt) ++ "_" ++ mtag;
    const smem: u32 = if (mode == .lse) 2512 else 2304;
    return .{
        .id = id,
        .x_dt = x_dt,
        .mode = mode,
        .smem = smem,
        .graph = makeMapGraph(
            id,
            HDR_Q2,
            "Q2Top32RerankBlkCore",
            s17Loader(x_dt, mode),
            "Q2Top32RerankExtStore",
            vtOf(x_dt),
            VT_I32,
            s17Ops(x_dt, mode == .lse),
            if (mode == .greedy) &OUT_TOPIDS else &OUT_TOPK,
            &PARAM_SOFTCAP,
            smem,
        ),
    };
}

pub const LMH_S17_TABLE = [_]LmhS17Entry{
    makeS17Entry(.float16, .lse),
    makeS17Entry(.float16, .topk),
    makeS17Entry(.float16, .greedy),
    makeS17Entry(.bfloat16, .lse),
    makeS17Entry(.bfloat16, .topk),
    makeS17Entry(.bfloat16, .greedy),
    makeS17Entry(.float32, .lse),
    makeS17Entry(.float32, .topk),
    makeS17Entry(.float32, .greedy),
};

// STEP 19 (`Q2W2A8RotQuantCore`: all 9 (x_dt, out_dt) pairs, incl. bf16 -> f16!)
pub const LmhS19Entry = struct {
    id: [:0]const u8,
    x_dt: c.DType,
    out_dt: c.DType,
    graph: tree.Graph,
};

fn s19InOps(comptime x_dt: c.DType) []const c.OperandDecl {
    const S = struct {
        const ops = [_]c.OperandDecl{roBuf("x", vtOf(x_dt))};
    };
    return &S.ops;
}

fn s19OutOps(comptime out_dt: c.DType) []const c.OperandDecl {
    const S = struct {
        const ops = [_]c.OperandDecl{ woBuf("x_rot", vtOf(out_dt)), woBuf("xq", VT_I8), woBuf("xs_sum", VT_F32) };
    };
    return &S.ops;
}

fn makeS19Entry(comptime x_dt: c.DType, comptime out_dt: c.DType) LmhS19Entry {
    const id = "nax_int8_pkg_e_lmh_s19_" ++ dtTag(x_dt) ++ "_" ++ dtTag(out_dt);
    const loader = switch (x_dt) {
        .bfloat16 => "LmhS19Xbf16Loader",
        .float16 => "LmhS19Xf16Loader",
        .float32 => "LmhS19Xf32Loader",
        else => @compileError("bad s19 x_dt"),
    };
    const store = switch (out_dt) {
        .bfloat16 => "LmhS19OutBf16Store",
        .float16 => "LmhS19OutF16Store",
        .float32 => "LmhS19OutF32Store",
        else => @compileError("bad s19 out_dt"),
    };
    return .{
        .id = id,
        .x_dt = x_dt,
        .out_dt = out_dt,
        .graph = makeMapGraph(id, HDR_LMH, "Q2W2A8RotQuantCore", loader, store, vtOf(x_dt), VT_I8, s19InOps(x_dt), s19OutOps(out_dt), &PARAM_MROWS, 0),
    };
}

pub const LMH_S19_TABLE = [_]LmhS19Entry{
    makeS19Entry(.bfloat16, .bfloat16),
    makeS19Entry(.bfloat16, .float16),
    makeS19Entry(.bfloat16, .float32),
    makeS19Entry(.float16, .bfloat16),
    makeS19Entry(.float16, .float16),
    makeS19Entry(.float16, .float32),
    makeS19Entry(.float32, .bfloat16),
    makeS19Entry(.float32, .float16),
    makeS19Entry(.float32, .float32),
};

// Host param structs (comptime-verified identical across all graphs sharing each param layout)
pub const PkgEXsRowsParams = params.HostParamsType(MOE_COOP_TABLE[0].graph.single);
pub const PkgEMRowsParams = params.HostParamsType(LMH_S19_TABLE[0].graph.single);
pub const PkgESoftcapParams = params.HostParamsType(LMH_S6_TABLE[0].graph.single);
pub const PkgEMRowsSoftcapParams = params.HostParamsType(LMH_S15_TABLE[0].graph.single);

pub const GRAPHS = blk: {
    const total = MOE_COOP_TABLE.len + MOE_GEMV_TABLE.len +
        GEMV_STEP2_TABLE.len + GEMV_SMEMX_TABLE.len + GEMV_MULTI3_TABLE.len +
        FUSED_ROT_S3_TABLE.len + I8_SMALLM_S8_TABLE.len + SWIGLU_ROT_S11_TABLE.len + Q4_AFFINE_S18_TABLE.len +
        LMH_S6_TABLE.len + 2 + LMH_S10_TABLE.len + LMH_S12_TABLE.len + 1 + LMH_S15_TABLE.len + LMH_S15_GEMV_TABLE.len + 1 +
        LMH_S17_TABLE.len + LMH_S19_TABLE.len;
    var out: [total]GraphEntry = undefined;
    var idx: usize = 0;
    for (MOE_COOP_TABLE) |e| { out[idx] = .{ .graph = e.graph }; idx += 1; }
    for (MOE_GEMV_TABLE) |e| { out[idx] = .{ .graph = e.graph }; idx += 1; }
    for (GEMV_STEP2_TABLE) |e| { out[idx] = .{ .graph = e.graph }; idx += 1; }
    for (GEMV_SMEMX_TABLE) |e| { out[idx] = .{ .graph = e.graph }; idx += 1; }
    for (GEMV_MULTI3_TABLE) |e| { out[idx] = .{ .graph = e.graph }; idx += 1; }
    for (FUSED_ROT_S3_TABLE) |e| { out[idx] = .{ .graph = e.graph }; idx += 1; }
    for (I8_SMALLM_S8_TABLE) |e| { out[idx] = .{ .graph = e.graph }; idx += 1; }
    for (SWIGLU_ROT_S11_TABLE) |e| { out[idx] = .{ .graph = e.graph }; idx += 1; }
    for (Q4_AFFINE_S18_TABLE) |e| { out[idx] = .{ .graph = e.graph }; idx += 1; }
    for (LMH_S6_TABLE) |e| { out[idx] = .{ .graph = e.graph }; idx += 1; }
    out[idx] = .{ .graph = graph_lmh_s7_pass2 }; idx += 1;
    out[idx] = .{ .graph = graph_lmh_s9_h8_to_q4 }; idx += 1;
    for (LMH_S10_TABLE) |e| { out[idx] = .{ .graph = e.graph }; idx += 1; }
    for (LMH_S12_TABLE) |e| { out[idx] = .{ .graph = e.graph }; idx += 1; }
    out[idx] = .{ .graph = graph_lmh_s13_q4_pass2 }; idx += 1;
    for (LMH_S15_TABLE) |e| { out[idx] = .{ .graph = e.graph }; idx += 1; }
    for (LMH_S15_GEMV_TABLE) |e| { out[idx] = .{ .graph = e.graph }; idx += 1; }
    out[idx] = .{ .graph = graph_lmh_s16_q2_fast_merge }; idx += 1;
    for (LMH_S17_TABLE) |e| { out[idx] = .{ .graph = e.graph }; idx += 1; }
    for (LMH_S19_TABLE) |e| { out[idx] = .{ .graph = e.graph }; idx += 1; }
    break :blk out;
};

comptime {
    @setEvalBranchQuota(1_000_000);
    for (GRAPHS) |entry| {
        _ = params.deriveRootAbiLayout(entry.graph.single, .metal);
    }
}
