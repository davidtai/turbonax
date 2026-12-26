// SPDX-License-Identifier: Apache-2.0
//! Caller-scoped Package E F5a KGDAG graphs for `groups/nax_int8/` (21 graphs, zero copied cores):
//!   1. `hint8_moe.metal` mode 3 (`NaxInt8MoeCore` ext, 2 graphs: `dir_bf16`, `map_bf16`)
//!   2. `hint8_moe.metal` mode 4 (`Hint8MoeV1GemvCore`, 1 graph: `bf16`)
//!   3. `hint8_gemv.metal` STEP 2 (`NaxInt8GemvCore` ext, 8 graphs: `{bf16,f32} x {bf16,f32} x {bm1,bm16}`)
//!   4. `hint8_gemv.metal` `GEMV_SMEM_X` (`NaxInt8GenericGemvCore` ext, 2 graphs: `bf16_f32_{bm1,bm8}`)
//!   5. `hint8_gemv.metal` STEP 5 Multi3 (`NaxInt8GemvCore` ext, 2 graphs: `bf16_bf16_{bm1,bm16}`)
//!   6. `hint8_decode.metal` STEP 3 (`Hint8FusedRotGemvCore`, 2 graphs: `bf16_bf16_{bm1,bm16}`)
//!   7. `hint8_decode.metal` STEP 8 (`Hint8I8SmallMGemvCore`, 2 graphs: `bf16_{bm1,bm16}`)
//!   8. `hint8_decode.metal` STEP 11 (`Hint8SwigluRotGemvCore`, 1 graph: `bf16_bf16`)
//!   9. `hint8_decode.metal` STEP 18 (`Hint8Q4G64AffineGemvCore`, 1 graph: `stg_bf16_bf16_bf16`)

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
const VT_I8: c.ValueType = .{ .dtype = .int8 };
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
const HDR_DEC = "nax_int8/nax_int8_f5a_decode_core.qkh.hpp";

const PARAM_NONE = [_]c.OperandDecl{};
const PARAM_XSROWS = [_]c.OperandDecl{scalarU32("xs_rows")};

const Y_BF16 = [_]c.OperandDecl{woBuf("y", VT_BF16)};
const Y_F32 = [_]c.OperandDecl{woBuf("y", VT_F32)};

fn vtOf(comptime dt: c.DType) c.ValueType {
    return .{ .dtype = dt };
}
fn yOps(comptime dt: c.DType) []const c.OperandDecl {
    return switch (dt) {
        .bfloat16 => &Y_BF16,
        .float32 => &Y_F32,
        else => @compileError("unsupported y dtype"),
    };
}
fn dtTag(comptime dt: c.DType) []const u8 {
    return switch (dt) {
        .bfloat16 => "bf16",
        .float32 => "f32",
        else => @compileError("unsupported dtype"),
    };
}
fn gemvStoreSym(comptime dt: c.DType) []const u8 {
    return switch (dt) {
        .bfloat16 => "H8GemvExtStoreBf16",
        .float32 => "H8GemvExtStoreF32",
        else => @compileError("unsupported store dtype"),
    };
}

// =============================================================================
// 1. hint8_moe.metal modes 3 & 4 (`NaxInt8MoeCore` ext: 2 graphs, `Hint8MoeV1GemvCore`: 1 graph)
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

fn makeMoeCoopEntry(comptime mapped: bool) MoeCoopEntry {
    const id = "nax_int8_f5a_moe_coop_" ++ (if (mapped) "map_bf16" else "dir_bf16");
    const smem: u32 = if (mapped) 32768 else 24576;
    return .{
        .id = id,
        .mapped = mapped,
        .out_dt = .bfloat16,
        .smem = smem,
        .graph = makeMapGraph(
            id,
            HDR_MOE,
            "NaxInt8MoeCore",
            if (mapped) "Hint8MoeV1CoopMappedLoader" else "Hint8MoeV1CoopDirectLoader",
            "Hint8MoeV1StoreBf16",
            VT_I8,
            VT_BF16,
            if (mapped) &OPS_MOE_COOP_MAP else &OPS_MOE_COOP_DIR,
            &Y_BF16,
            &PARAM_XSROWS,
            smem,
        ),
    };
}

pub const MOE_COOP_TABLE = [_]MoeCoopEntry{
    makeMoeCoopEntry(false),
    makeMoeCoopEntry(true),
};

pub const MoeGemvEntry = struct {
    id: [:0]const u8,
    out_dt: c.DType,
    graph: tree.Graph,
};

pub const MOE_GEMV_TABLE = [_]MoeGemvEntry{
    .{
        .id = "nax_int8_f5a_moe_gemv_bf16",
        .out_dt = .bfloat16,
        .graph = makeMapGraph(
            "nax_int8_f5a_moe_gemv_bf16",
            HDR_MOE,
            "Hint8MoeV1GemvCore",
            "Hint8MoeV1GemvLoader",
            "Hint8MoeV1StoreBf16",
            VT_F32,
            VT_BF16,
            &OPS_MOE_GEMV,
            &Y_BF16,
            &PARAM_NONE,
            0,
        ),
    },
};

// =============================================================================
// 2. hint8_gemv.metal STEP 2 (8 graphs), SMEM_X (2 graphs), STEP 5 Multi3 (2 graphs)
// =============================================================================
const OPS_GEMV_BF16 = [_]c.OperandDecl{ roBuf("x_rot", VT_BF16), roBuf("wq", VT_I8), roBuf("ws", VT_F32) };
const OPS_GEMV_F32 = [_]c.OperandDecl{ roBuf("x_rot", VT_F32), roBuf("wq", VT_I8), roBuf("ws", VT_F32) };
const OPS_M3_BF16 = [_]c.OperandDecl{ roBuf("x0", VT_BF16), roBuf("x1", VT_BF16), roBuf("x2", VT_BF16), roBuf("wq", VT_I8), roBuf("ws", VT_F32) };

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
    const id = "nax_int8_f5a_gemv_s2_" ++ dtTag(x_dt) ++ "_" ++ dtTag(out_dt) ++ (if (bm1) "_bm1" else "_bm16");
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
    makeGemvStep2Entry(.bfloat16, .float32, true),
    makeGemvStep2Entry(.float32, .bfloat16, true),
    makeGemvStep2Entry(.float32, .float32, true),
    makeGemvStep2Entry(.bfloat16, .bfloat16, false),
    makeGemvStep2Entry(.bfloat16, .float32, false),
    makeGemvStep2Entry(.float32, .bfloat16, false),
    makeGemvStep2Entry(.float32, .float32, false),
};

fn makeGemvSmemXEntry(comptime bm1: bool) GemvExtEntry {
    const id = "nax_int8_f5a_gemv_smemx_bf16_f32_" ++ (if (bm1) "bm1" else "bm8");
    const smem: u32 = 2 * (if (bm1) @as(u32, 1) else @as(u32, 8)) * 256 * 2;
    return .{
        .id = id,
        .x_dt = .bfloat16,
        .out_dt = .float32,
        .min_m = if (bm1) 1 else 2,
        .max_m = if (bm1) 1 else 8,
        .smem = smem,
        .graph = makeMapGraph(
            id,
            HDR_GGEMV,
            "NaxInt8GenericGemvCore",
            if (bm1) "H8GemvSmemXBf16Bm1Loader" else "H8GemvSmemXBf16Bm8Loader",
            "H8GemvExtStoreF32",
            VT_BF16,
            VT_F32,
            &OPS_GEMV_BF16,
            &Y_F32,
            &PARAM_NONE,
            smem,
        ),
    };
}

pub const GEMV_SMEMX_TABLE = [_]GemvExtEntry{
    makeGemvSmemXEntry(true),
    makeGemvSmemXEntry(false),
};

fn makeGemvMulti3Entry(comptime bm1: bool) GemvExtEntry {
    const id = "nax_int8_f5a_gemv_m3_bf16_bf16_" ++ (if (bm1) "bm1" else "bm16");
    return .{
        .id = id,
        .x_dt = .bfloat16,
        .out_dt = .bfloat16,
        .min_m = if (bm1) 1 else 2,
        .max_m = if (bm1) 1 else 16,
        .smem = 0,
        .graph = makeMapGraph(
            id,
            HDR_GEMV,
            "NaxInt8GemvCore",
            if (bm1) "H8GemvM3Bf16Bm1Loader" else "H8GemvM3Bf16Bm16Loader",
            "H8GemvExtStoreBf16",
            VT_BF16,
            VT_BF16,
            &OPS_M3_BF16,
            &Y_BF16,
            &PARAM_NONE,
            0,
        ),
    };
}

pub const GEMV_MULTI3_TABLE = [_]GemvExtEntry{
    makeGemvMulti3Entry(true),
    makeGemvMulti3Entry(false),
};

// =============================================================================
// 3. Unique Decode GEMV Cores (STEP 3: 2, STEP 8: 2, STEP 11: 1, STEP 18: 1)
// =============================================================================
const OPS_S3_BF16 = [_]c.OperandDecl{ roBuf("x", VT_BF16), roBuf("wq", VT_I8), roBuf("ws", VT_F32) };
const OPS_S8 = [_]c.OperandDecl{ roBuf("xq", VT_I8), roBuf("xs", VT_F32), roBuf("wq", VT_I8), roBuf("ws", VT_F32) };
const OPS_S11_BF16 = [_]c.OperandDecl{ roBuf("x_gu", VT_BF16), roBuf("wq", VT_I8), roBuf("ws", VT_F32) };
const OPS_S18_STG = [_]c.OperandDecl{
    roBuf("x_rot", VT_BF16), roBuf("w", VT_U32), roBuf("scales", VT_BF16), roBuf("biases", VT_BF16),
};

fn makeS3Entry(comptime bm1: bool) GemvExtEntry {
    const id = "nax_int8_f5a_s3_frot_bf16_bf16_" ++ (if (bm1) "bm1" else "bm16");
    const smem: u32 = if (bm1) 1024 else 16384;
    return .{
        .id = id,
        .x_dt = .bfloat16,
        .out_dt = .bfloat16,
        .min_m = if (bm1) 1 else 2,
        .max_m = if (bm1) 1 else 16,
        .smem = smem,
        .graph = makeMapGraph(
            id,
            HDR_DEC,
            "Hint8FusedRotGemvCore",
            if (bm1) "H8FusedRotBf16Bm1Loader" else "H8FusedRotBf16Bm16Loader",
            "H8GemvExtStoreBf16",
            VT_BF16,
            VT_BF16,
            &OPS_S3_BF16,
            &Y_BF16,
            &PARAM_NONE,
            smem,
        ),
    };
}

pub const FUSED_ROT_S3_TABLE = [_]GemvExtEntry{
    makeS3Entry(true),
    makeS3Entry(false),
};

pub const I8SmallMEntry = struct {
    id: [:0]const u8,
    out_dt: c.DType,
    min_m: u32,
    max_m: u32,
    graph: tree.Graph,
};

fn makeS8Entry(comptime bm1: bool) I8SmallMEntry {
    const id = "nax_int8_f5a_s8_i8sm_bf16_" ++ (if (bm1) "bm1" else "bm16");
    return .{
        .id = id,
        .out_dt = .bfloat16,
        .min_m = if (bm1) 1 else 2,
        .max_m = if (bm1) 1 else 16,
        .graph = makeMapGraph(
            id,
            HDR_DEC,
            "Hint8I8SmallMGemvCore",
            if (bm1) "H8I8SmallMBm1Loader" else "H8I8SmallMBm16Loader",
            "H8GemvExtStoreBf16",
            VT_I8,
            VT_BF16,
            &OPS_S8,
            &Y_BF16,
            &PARAM_NONE,
            0,
        ),
    };
}

pub const I8_SMALLM_S8_TABLE = [_]I8SmallMEntry{
    makeS8Entry(true),
    makeS8Entry(false),
};

pub const SWIGLU_ROT_S11_TABLE = [_]GemvExtEntry{
    .{
        .id = "nax_int8_f5a_s11_swiglu_bf16_bf16",
        .x_dt = .bfloat16,
        .out_dt = .bfloat16,
        .min_m = 1,
        .max_m = 4,
        .smem = 4096,
        .graph = makeMapGraph(
            "nax_int8_f5a_s11_swiglu_bf16_bf16",
            HDR_DEC,
            "Hint8SwigluRotGemvCore",
            "H8SwigluRotBf16Loader",
            "H8GemvExtStoreBf16",
            VT_BF16,
            VT_BF16,
            &OPS_S11_BF16,
            &Y_BF16,
            &PARAM_NONE,
            4096,
        ),
    },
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

pub const Q4_AFFINE_S18_TABLE = [_]Q4AffS18Entry{
    .{
        .id = "nax_int8_f5a_s18_q4aff_stg_bf16_bf16_bf16",
        .x_dt = .bfloat16,
        .sb_dt = .bfloat16,
        .out_dt = .bfloat16,
        .staged = true,
        .smem = 16384,
        .graph = makeMapGraph(
            "nax_int8_f5a_s18_q4aff_stg_bf16_bf16_bf16",
            HDR_DEC,
            "Hint8Q4G64AffineGemvCore",
            "H8Q4AffStgBfBfLoader",
            "H8GemvExtStoreBf16",
            VT_BF16,
            VT_BF16,
            &OPS_S18_STG,
            &Y_BF16,
            &PARAM_NONE,
            16384,
        ),
    },
};

pub const F5aXsRowsParams = params.HostParamsType(MOE_COOP_TABLE[0].graph.single);

pub const TOTAL_GRAPHS: usize =
    MOE_COOP_TABLE.len +
    MOE_GEMV_TABLE.len +
    GEMV_STEP2_TABLE.len +
    GEMV_SMEMX_TABLE.len +
    GEMV_MULTI3_TABLE.len +
    FUSED_ROT_S3_TABLE.len +
    I8_SMALLM_S8_TABLE.len +
    SWIGLU_ROT_S11_TABLE.len +
    Q4_AFFINE_S18_TABLE.len;

comptime {
    if (TOTAL_GRAPHS != 21) @compileError("F5a must register exactly 21 caller-backed graphs");
}

pub const GRAPHS: [TOTAL_GRAPHS]GraphEntry = blk: {
    @setEvalBranchQuota(500_000);
    var out: [TOTAL_GRAPHS]GraphEntry = undefined;
    var i: usize = 0;
    for (MOE_COOP_TABLE) |e| {
        out[i] = .{ .graph = e.graph };
        i += 1;
    }
    for (MOE_GEMV_TABLE) |e| {
        out[i] = .{ .graph = e.graph };
        i += 1;
    }
    for (GEMV_STEP2_TABLE) |e| {
        out[i] = .{ .graph = e.graph };
        i += 1;
    }
    for (GEMV_SMEMX_TABLE) |e| {
        out[i] = .{ .graph = e.graph };
        i += 1;
    }
    for (GEMV_MULTI3_TABLE) |e| {
        out[i] = .{ .graph = e.graph };
        i += 1;
    }
    for (FUSED_ROT_S3_TABLE) |e| {
        out[i] = .{ .graph = e.graph };
        i += 1;
    }
    for (I8_SMALLM_S8_TABLE) |e| {
        out[i] = .{ .graph = e.graph };
        i += 1;
    }
    for (SWIGLU_ROT_S11_TABLE) |e| {
        out[i] = .{ .graph = e.graph };
        i += 1;
    }
    for (Q4_AFFINE_S18_TABLE) |e| {
        out[i] = .{ .graph = e.graph };
        i += 1;
    }
    if (i != TOTAL_GRAPHS) @compileError("F5a GRAPHS count mismatch");
    break :blk out;
};
