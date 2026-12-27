// SPDX-License-Identifier: Apache-2.0
//! Package E F5b KGDAG graphs for `groups/nax_int8/` Q2-G64 LM Head (28 shipped caller-backed graphs):
//!   - STEP 15 NAX (`Q2G64NaxSmallMCore` ext, 6 graphs): `{bn64,m128_bn64,bn128} x {nolse,lse}` (`M <= 1024`, 0 allocas)
//!   - STEP 15 GEMV (`Q2G64GemvTop32Core` ext, 18 graphs): `{bm1..bm8,wide} x {nolse,lse}` (compile-time BM matching v1)
//!   - STEP 17 (`Q2Top32RerankBlkCore` ext, 4 graphs): `f16_{greedy_k16,greedy_k32,topk_nolse,topk_lse}` (`0 allocas`, exact v1 SMEM)

const std = @import("std");
const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;

pub const GraphEntry = struct {
    graph: tree.Graph,
    unserved_math_mode: ?[]const u8 = "mlx_safe",
};

const ALL_DTYPES = [_]c.DType{ .float32, .float16, .bfloat16, .int8, .uint8, .int32, .uint32 };
const ALL_QUANTS = [_]c.QuantFormat{};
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
const VT_F16: c.ValueType = .{ .dtype = .float16 };
const VT_I8: c.ValueType = .{ .dtype = .int8 };
const VT_U8: c.ValueType = .{ .dtype = .uint8 };
const VT_I32: c.ValueType = .{ .dtype = .int32 };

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
const TILES = [_]c.TileShape{.{ .m = 1, .n = 32, .k = 256 }};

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
                .cpp_header = if (std.mem.eql(u8, hdr, HDR_Q2_EXT)) HDR_Q2_CORE else hdr,
            },
            refStub(id ++ "_store"),
            METAL_ONLY,
            null,
            null,
        );
    };
    const core_hdr = if (std.mem.eql(u8, core_sym, "Q2G64NaxSmallMLseCore") or std.mem.eql(u8, core_sym, "Q2G64NaxBn128Core")) HDR_Q2_EXT else if (std.mem.eql(u8, hdr, HDR_Q2_EXT)) HDR_Q2_CORE else hdr;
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
            .cpp_header = core_hdr,
        },
        ROOT_CONSTRAINTS,
        smem,
        refStub(id),
        METAL_ONLY,
        .{ .in = &H.loader, .store = &H.store },
        makeSlots(in_vt, out_vt),
    ) } };
}

const HDR_Q2_EXT = "nax_int8/nax_int8_f5b_q2_ext.qkh.hpp";
const HDR_Q2_CORE = "nax_int8/q2_lm_head_core.qkh.hpp";

const PARAM_SOFTCAP = [_]c.OperandDecl{ scalarU32("softcap_bits"), scalarU32("inv_softcap_bits") };
const PARAM_MROWS_SOFTCAP = [_]c.OperandDecl{ scalarU32("m_rows"), scalarU32("softcap_bits"), scalarU32("inv_softcap_bits") };

const OUT_VI = [_]c.OperandDecl{ woBuf("out_v", VT_F32), woBuf("out_i", VT_I32) };
const OUT_VIMS = [_]c.OperandDecl{
    woBuf("out_v", VT_F32), woBuf("out_i", VT_I32), woBuf("out_max", VT_F32), woBuf("out_sum", VT_F32),
};
const OUT_TOPK = [_]c.OperandDecl{ woBuf("top_ids", VT_I32), woBuf("top_lps", VT_F32) };

// =============================================================================
// 1. STEP 15 Q2-G64 Pass 1 unified table (10 graphs ordered by `f5a_rules.Q2Pass1Route x {nolse,lse}`)
// =============================================================================
const OPS_S15 = [_]c.OperandDecl{
    roBuf("x_rot", VT_F16), roBuf("wq_q2", VT_U8), roBuf("ws_q2", VT_F16), roBuf("wb_q2", VT_F16), roBuf("mask", VT_U8),
};

pub const LmhS15Entry = struct {
    id: [:0]const u8,
    uses_nax: bool,
    uses_sum64_fc: bool,
    need_lse: bool,
    smem: u32,
    graph: tree.Graph,
};

fn makeS15NaxEntry(comptime tag: []const u8, comptime core_sym: []const u8, comptime loader: []const u8, comptime smem: u32, comptime need_lse: bool) LmhS15Entry {
    const id = "nax_int8_f5b_s15_nax_" ++ tag ++ "_" ++ (if (need_lse) "lse" else "nolse");
    return .{
        .id = id,
        .uses_nax = true,
        .uses_sum64_fc = false,
        .need_lse = need_lse,
        .smem = smem,
        .graph = makeMapGraph(
            id, HDR_Q2_EXT, core_sym, loader, "Q2G64Pass1Store",
            VT_F16, VT_F32, &OPS_S15, if (need_lse) &OUT_VIMS else &OUT_VI, &PARAM_MROWS_SOFTCAP, smem,
        ),
    };
}

fn makeS15GemvEntry(comptime tag: []const u8, comptime loader_base: []const u8, comptime bm: u32, comptime need_lse: bool) LmhS15Entry {
    const id = "nax_int8_f5b_s15_gemv_" ++ tag ++ "_" ++ (if (need_lse) "lse" else "nolse");
    const loader = loader_base ++ (if (need_lse) "LseLoader" else "NoLseLoader");
    const smem: u32 = bm * 384;
    return .{
        .id = id,
        .uses_nax = false,
        .uses_sum64_fc = true,
        .need_lse = need_lse,
        .smem = smem,
        .graph = makeMapGraph(
            id, HDR_Q2_EXT, "Q2G64GemvTop32Core", loader, "Q2G64Pass1Store",
            VT_F16, VT_F32, &OPS_S15, if (need_lse) &OUT_VIMS else &OUT_VI, &PARAM_MROWS_SOFTCAP, smem,
        ),
    };
}

/// STEP 15 table (24 graphs):
///   0..1: `nax_smallm_bn64`, 2..3: `nax_m128_bn64`, 4..5: `nax_bn128`,
///   6..21: `gemv_bm1..bm8` (`M = 1..8`, exact v1 single-chunk `Q2_WIDE_M == 0`),
///   22..23: `gemv_wide` (`M = 9..1024`, `TM = 8`, exact v1 `Q2_WIDE_M == 1`).
pub const LMH_S15_TABLE = [_]LmhS15Entry{
    makeS15NaxEntry("bn64", "Q2G64NaxSmallMCore", "Q2NaxExtBn64NoLseLoader", 9216, false),
    makeS15NaxEntry("bn64", "Q2G64NaxSmallMLseCore", "Q2NaxExtBn64LseLoader", 9216, true),
    makeS15NaxEntry("m128_bn64", "Q2G64NaxSmallMCore", "Q2NaxExtM128Bn64NoLseLoader", 9216, false),
    makeS15NaxEntry("m128_bn64", "Q2G64NaxSmallMCore", "Q2NaxExtM128Bn64LseLoader", 9216, true),
    makeS15NaxEntry("bn128", "Q2G64NaxBn128Core", "Q2NaxExtBn128NoLseLoader", 18432, false),
    makeS15NaxEntry("bn128", "Q2G64NaxBn128Core", "Q2NaxExtBn128LseLoader", 18432, true),
    makeS15GemvEntry("bm1", "Q2GemvExtBm1", 1, false),
    makeS15GemvEntry("bm1", "Q2GemvExtBm1", 1, true),
    makeS15GemvEntry("bm2", "Q2GemvExtBm2", 2, false),
    makeS15GemvEntry("bm2", "Q2GemvExtBm2", 2, true),
    makeS15GemvEntry("bm3", "Q2GemvExtBm3", 3, false),
    makeS15GemvEntry("bm3", "Q2GemvExtBm3", 3, true),
    makeS15GemvEntry("bm4", "Q2GemvExtBm4", 4, false),
    makeS15GemvEntry("bm4", "Q2GemvExtBm4", 4, true),
    makeS15GemvEntry("bm5", "Q2GemvExtBm5", 5, false),
    makeS15GemvEntry("bm5", "Q2GemvExtBm5", 5, true),
    makeS15GemvEntry("bm6", "Q2GemvExtBm6", 6, false),
    makeS15GemvEntry("bm6", "Q2GemvExtBm6", 6, true),
    makeS15GemvEntry("bm7", "Q2GemvExtBm7", 7, false),
    makeS15GemvEntry("bm7", "Q2GemvExtBm7", 7, true),
    makeS15GemvEntry("bm8", "Q2GemvExtBm8", 8, false),
    makeS15GemvEntry("bm8", "Q2GemvExtBm8", 8, true),
    makeS15GemvEntry("wide", "Q2GemvExtWide", 8, false),
    makeS15GemvEntry("wide", "Q2GemvExtWide", 8, true),
};

// =============================================================================
// 2. STEP 17 (`Q2Top32RerankBlkCore` ext: 4 caller-backed f16 graphs)
// =============================================================================
const OUT_TOPIDS = [_]c.OperandDecl{woBuf("top_ids", VT_I32)};

const OPS_S17_NOLSE = [_]c.OperandDecl{
    roBuf("x_rot", VT_F16), roBuf("wq", VT_I8), roBuf("ws", VT_F32), roBuf("out_v", VT_F32), roBuf("out_i", VT_I32),
};
const OPS_S17_LSE = OPS_S17_NOLSE ++ [_]c.OperandDecl{ roBuf("out_max", VT_F32), roBuf("out_sum", VT_F32) };

pub const LmhS17Entry = struct {
    id: [:0]const u8,
    need_lse: bool,
    return_topk: bool,
    rerank_k: u32,
    smem: u32,
    graph: tree.Graph,
};

fn makeS17Entry(comptime need_lse: bool, comptime return_topk: bool, comptime rerank_k: u32) LmhS17Entry {
    const tag = if (need_lse) "topk_lse" else if (return_topk) "topk_nolse" else if (rerank_k == 16) "greedy_k16" else "greedy_k32";
    const id = "nax_int8_f5b_s17_rerank_f16_" ++ tag;
    const loader = if (need_lse)
        "Q2RerankExtF16TopKLseLoader"
    else if (return_topk)
        "Q2RerankExtF16TopKNoLseLoader"
    else if (rerank_k == 16)
        "Q2RerankExtF16GreedyK16Loader"
    else
        "Q2RerankExtF16GreedyK32Loader";
    const smem: u32 = if (need_lse) 2512 else if (rerank_k == 16) 1152 else 2304;
    return .{
        .id = id,
        .need_lse = need_lse,
        .return_topk = return_topk,
        .rerank_k = rerank_k,
        .smem = smem,
        .graph = makeMapGraph(
            id, HDR_Q2_EXT, "Q2Top32RerankBlkCore", loader, "Q2Top32RerankStore",
            VT_F16, VT_I32,
            if (need_lse) &OPS_S17_LSE else &OPS_S17_NOLSE,
            if (need_lse or return_topk) &OUT_TOPK else &OUT_TOPIDS,
            &PARAM_SOFTCAP, smem,
        ),
    };
}

pub const LMH_S17_TABLE = [_]LmhS17Entry{
    makeS17Entry(false, false, 16),
    makeS17Entry(false, false, 32),
    makeS17Entry(false, true, 32),
    makeS17Entry(true, true, 32),
};

// =============================================================================
// Host Params Types & Aggregate F5b Graph Table (Exact 14 shipped caller-backed graphs)
// =============================================================================
pub const F5bSoftcapParams = params.HostParamsType(LMH_S17_TABLE[0].graph.single);
pub const F5bMRowsSoftcapParams = params.HostParamsType(LMH_S15_TABLE[0].graph.single);

pub const TOTAL_GRAPHS: usize = LMH_S15_TABLE.len + LMH_S17_TABLE.len;

pub const GRAPHS: [TOTAL_GRAPHS]GraphEntry = blk: {
    @setEvalBranchQuota(500_000);
    var out: [TOTAL_GRAPHS]GraphEntry = undefined;
    var idx: usize = 0;
    for (LMH_S15_TABLE) |e| { out[idx] = .{ .graph = e.graph }; idx += 1; }
    for (LMH_S17_TABLE) |e| { out[idx] = .{ .graph = e.graph }; idx += 1; }
    if (idx != TOTAL_GRAPHS) @compileError("f5b_graphs.GRAPHS count mismatch");
    break :blk out;
};

comptime {
    if (TOTAL_GRAPHS != 28) @compileError("f5b_graphs must contain exact 28 shipped caller-backed Q2 LM-head graphs");
    if (@sizeOf(F5bSoftcapParams) != 8) @compileError("F5bSoftcapParams must be 8 bytes");
    if (@sizeOf(F5bMRowsSoftcapParams) != 12) @compileError("F5bMRowsSoftcapParams must be 12 bytes");
}
