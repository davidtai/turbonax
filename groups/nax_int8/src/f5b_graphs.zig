// SPDX-License-Identifier: Apache-2.0
//! Package E F5b KGDAG graphs for `groups/nax_int8/` LM Head (exact 25 caller-backed graphs):
//!   - STEP 6  (`Hint8BlockArgmaxCore`, 2 graphs): `f16_{bm1,bm16}` (calls `NaxInt8GemvCore::compute_rpt{1,2}_accum`)
//!   - STEP 7  (`Hint8BlockArgmaxReduceCore`, 1 graph): `s7_argmax_reduce`
//!   - STEP 9  (`Hint8ToQ4G64Core`, 1 graph): `s9_hint8_to_q4`
//!   - STEP 10 (`Q4G64BlockArgmaxCore`, 2 graphs): `f16_{bm1,bm16}`
//!   - STEP 12 (`Q4G64TopKPass1Core`, 2 graphs): `f16_{bm1,bm16}`
//!   - STEP 13 (`Q4G64TopKPass2Core`, 1 graph): `s13_q4_topk_p2`
//!   - STEP 15 NAX (`Q2G64NaxSmallMCore` ext, 6 graphs): `{bn64,m128_bn64,bn128} x {nolse,lse}` (`M <= 1024`)
//!   - STEP 15 GEMV (`Q2G64GemvTop32Core` ext, 6 graphs): `{widereg,tm1,tm8} x {nolse,lse}` (`0 allocas`)
//!   - STEP 16 (`Q2G64FastMergeCore`, 1 graph): `s16_q2_fast_merge`
//!   - STEP 17 (`Q2Top32RerankBlkCore` ext, 3 graphs): `f16_{greedy,topk_nolse,topk_lse}`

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
                .cpp_header = hdr,
            },
            refStub(id ++ "_store"),
            METAL_ONLY,
            null,
            null,
        );
    };
    const core_hdr = if (std.mem.eql(u8, hdr, HDR_Q2_EXT)) HDR_Q2_CORE else hdr;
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

const HDR_LMH = "nax_int8/nax_int8_f5b_lmh_core.qkh.hpp";
const HDR_Q2_EXT = "nax_int8/nax_int8_f5b_q2_ext.qkh.hpp";
const HDR_Q2_CORE = "nax_int8/q2_lm_head_core.qkh.hpp";

const PARAM_NONE = [_]c.OperandDecl{};
const PARAM_SOFTCAP = [_]c.OperandDecl{ scalarU32("softcap_bits"), scalarU32("inv_softcap_bits") };
const PARAM_MROWS_SOFTCAP = [_]c.OperandDecl{ scalarU32("m_rows"), scalarU32("softcap_bits"), scalarU32("inv_softcap_bits") };

// =============================================================================
// 1. STEP 6: Hint8BlockArgmaxCore (2 graphs: f16 x bm1/bm16)
// =============================================================================
const OPS_S6 = [_]c.OperandDecl{
    roBuf("x_rot", VT_F16), roBuf("wq", VT_I8), roBuf("ws", VT_F32), roBuf("mask", VT_U8),
};
const OUT_VI = [_]c.OperandDecl{ woBuf("out_v", VT_F32), woBuf("out_i", VT_I32) };

pub const LmhBmEntry = struct {
    id: [:0]const u8,
    bm1: bool,
    smem: u32,
    graph: tree.Graph,
};

fn makeS6Entry(comptime bm1: bool) LmhBmEntry {
    const id = "nax_int8_f5b_s6_blk_argmax_f16_" ++ (if (bm1) "bm1" else "bm16");
    const smem: u32 = if (bm1) 64 else 1024;
    return .{
        .id = id,
        .bm1 = bm1,
        .smem = smem,
        .graph = makeMapGraph(
            id, HDR_LMH, "Hint8BlockArgmaxCore",
            if (bm1) "LmhXRotF16Bm1Loader" else "LmhXRotF16Bm16Loader",
            "LmhOutVStore",
            VT_F16, VT_F32, &OPS_S6, &OUT_VI, &PARAM_SOFTCAP, smem,
        ),
    };
}

pub const LMH_S6_TABLE = [_]LmhBmEntry{
    makeS6Entry(true),
    makeS6Entry(false),
};

// =============================================================================
// 2. STEP 7 (1 graph) & STEP 9 (1 graph)
// =============================================================================
const OPS_S7_S16 = [_]c.OperandDecl{ roBuf("out_v", VT_F32), roBuf("out_i", VT_I32) };
const OUT_PMASS = [_]c.OperandDecl{woBuf("pmass", VT_F32)};
pub const graph_f5b_s7_argmax_reduce = makeMapGraph(
    "nax_int8_f5b_s7_argmax_reduce", HDR_LMH, "Hint8BlockArgmaxReduceCore",
    "LmhOutVLoader", "LmhPmassStore",
    VT_F32, VT_F32, &OPS_S7_S16, &OUT_PMASS, &PARAM_NONE, 64,
);

const OPS_S9 = [_]c.OperandDecl{ roBuf("wq", VT_I8), roBuf("ws", VT_F32) };
const OUT_S9 = [_]c.OperandDecl{ woBuf("wq_q4", VT_U8), woBuf("ws_q4", VT_F16) };
pub const graph_f5b_s9_hint8_to_q4 = makeMapGraph(
    "nax_int8_f5b_s9_hint8_to_q4", HDR_LMH, "Hint8ToQ4G64Core",
    "LmhWqI8Loader", "LmhQ4Store",
    VT_I8, VT_U8, &OPS_S9, &OUT_S9, &PARAM_NONE, 0,
);

// =============================================================================
// 3. STEP 10 (2 graphs), STEP 12 (2 graphs), STEP 13 (1 graph)
// =============================================================================
const OPS_Q4 = [_]c.OperandDecl{
    roBuf("x_rot", VT_F16), roBuf("wq_q4", VT_U8), roBuf("ws_q4", VT_F16), roBuf("mask", VT_U8),
};
const OUT_VIMS = [_]c.OperandDecl{
    woBuf("out_v", VT_F32), woBuf("out_i", VT_I32), woBuf("out_max", VT_F32), woBuf("out_sum", VT_F32),
};

fn makeS10Entry(comptime bm1: bool) LmhBmEntry {
    const id = "nax_int8_f5b_s10_q4_argmax_f16_" ++ (if (bm1) "bm1" else "bm16");
    const smem: u32 = if (bm1) 64 else 1024;
    return .{
        .id = id,
        .bm1 = bm1,
        .smem = smem,
        .graph = makeMapGraph(
            id, HDR_LMH, "Q4G64BlockArgmaxCore",
            if (bm1) "LmhXRotF16Bm1Loader" else "LmhXRotF16Bm16Loader",
            "LmhOutVStore",
            VT_F16, VT_F32, &OPS_Q4, &OUT_VI, &PARAM_SOFTCAP, smem,
        ),
    };
}

pub const LMH_S10_TABLE = [_]LmhBmEntry{
    makeS10Entry(true),
    makeS10Entry(false),
};

fn makeS12Entry(comptime bm1: bool) LmhBmEntry {
    const id = "nax_int8_f5b_s12_q4_topk_p1_f16_" ++ (if (bm1) "bm1" else "bm16");
    const smem: u32 = if (bm1) 256 else 4096;
    return .{
        .id = id,
        .bm1 = bm1,
        .smem = smem,
        .graph = makeMapGraph(
            id, HDR_LMH, "Q4G64TopKPass1Core",
            if (bm1) "LmhXRotF16Bm1Loader" else "LmhXRotF16Bm16Loader",
            "LmhOutVStore",
            VT_F16, VT_F32, &OPS_Q4, &OUT_VIMS, &PARAM_SOFTCAP, smem,
        ),
    };
}

pub const LMH_S12_TABLE = [_]LmhBmEntry{
    makeS12Entry(true),
    makeS12Entry(false),
};

const OPS_S13 = [_]c.OperandDecl{
    roBuf("out_v", VT_F32), roBuf("out_i", VT_I32), roBuf("out_max", VT_F32), roBuf("out_sum", VT_F32),
};
const OUT_TOPK = [_]c.OperandDecl{ woBuf("top_ids", VT_I32), woBuf("top_lps", VT_F32) };
pub const graph_f5b_s13_q4_topk_p2 = makeMapGraph(
    "nax_int8_f5b_s13_q4_topk_p2", HDR_LMH, "Q4G64TopKPass2Core",
    "LmhOutVLoader", "LmhTopIdsStore",
    VT_F32, VT_I32, &OPS_S13, &OUT_TOPK, &PARAM_NONE, 576,
);

// =============================================================================
// 4. STEP 15 Q2-G64 Pass 1 unified table (12 graphs ordered by `f5a_rules.Q2Pass1Route x {nolse,lse}`)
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

fn makeS15NaxEntry(comptime tag: []const u8, comptime loader: []const u8, comptime smem: u32, comptime need_lse: bool) LmhS15Entry {
    const id = "nax_int8_f5b_s15_nax_" ++ tag ++ "_" ++ (if (need_lse) "lse" else "nolse");
    return .{
        .id = id,
        .uses_nax = true,
        .uses_sum64_fc = false,
        .need_lse = need_lse,
        .smem = smem,
        .graph = makeMapGraph(
            id, HDR_Q2_EXT, "Q2G64NaxSmallMCore", loader, "Q2G64Pass1Store",
            VT_F16, VT_F32, &OPS_S15, if (need_lse) &OUT_VIMS else &OUT_VI, &PARAM_MROWS_SOFTCAP, smem,
        ),
    };
}

fn makeS15GemvEntry(comptime tm: u32, comptime wide_reg_w: bool, comptime need_lse: bool) LmhS15Entry {
    const mtag = if (wide_reg_w) "widereg_" else if (tm == 1) "tm1_" else "tm8_";
    const id = "nax_int8_f5b_s15_gemv_" ++ mtag ++ (if (need_lse) "lse" else "nolse");
    const loader = if (wide_reg_w)
        (if (need_lse) "Q2GemvExtWideRegLseLoader" else "Q2GemvExtWideRegNoLseLoader")
    else if (tm == 1)
        (if (need_lse) "Q2GemvExtTm1LseLoader" else "Q2GemvExtTm1NoLseLoader")
    else
        (if (need_lse) "Q2GemvExtTm8LseLoader" else "Q2GemvExtTm8NoLseLoader");
    const smem: u32 = if (wide_reg_w) (if (need_lse) 27648 else 26624) else tm * 384;
    return .{
        .id = id,
        .uses_nax = false,
        .uses_sum64_fc = !wide_reg_w,
        .need_lse = need_lse,
        .smem = smem,
        .graph = makeMapGraph(
            id, HDR_Q2_EXT, "Q2G64GemvTop32Core", loader, "Q2G64Pass1Store",
            VT_F16, VT_F32, &OPS_S15, if (need_lse) &OUT_VIMS else &OUT_VI, &PARAM_MROWS_SOFTCAP, smem,
        ),
    };
}

/// Ordered identically to `f5a_rules.Q2Pass1Route` (`@intFromEnum(route) * 2 + @intFromBool(need_lse)`):
///   0..1: `nax_smallm_bn64`, 2..3: `nax_m128_bn64`, 4..5: `nax_bn128`,
///   6..7: `simt_widereg`, 8..9: `simt_tm1`, 10..11: `simt_tm8`.
pub const LMH_S15_TABLE = [_]LmhS15Entry{
    makeS15NaxEntry("bn64", "Q2NaxExtBn64NoLseLoader", 9216, false),
    makeS15NaxEntry("bn64", "Q2NaxExtBn64LseLoader", 9216, true),
    makeS15NaxEntry("m128_bn64", "Q2NaxExtM128Bn64NoLseLoader", 9216, false),
    makeS15NaxEntry("m128_bn64", "Q2NaxExtM128Bn64LseLoader", 9216, true),
    makeS15NaxEntry("bn128", "Q2NaxExtBn128NoLseLoader", 18432, false),
    makeS15NaxEntry("bn128", "Q2NaxExtBn128LseLoader", 18432, true),
    makeS15GemvEntry(8, true, false),
    makeS15GemvEntry(8, true, true),
    makeS15GemvEntry(1, false, false),
    makeS15GemvEntry(1, false, true),
    makeS15GemvEntry(8, false, false),
    makeS15GemvEntry(8, false, true),
};

// =============================================================================
// 5. STEP 16 (1 graph) & STEP 17 (`Q2Top32RerankBlkCore` ext: 3 caller-backed f16 graphs)
// =============================================================================
const OUT_TOPIDS = [_]c.OperandDecl{woBuf("top_ids", VT_I32)};
pub const graph_f5b_s16_q2_fast_merge = makeMapGraph(
    "nax_int8_f5b_s16_q2_fast_merge", HDR_LMH, "Q2G64FastMergeCore",
    "LmhOutVLoader", "LmhTopIdsStore",
    VT_F32, VT_I32, &OPS_S7_S16, &OUT_TOPIDS, &PARAM_NONE, 64,
);

const OPS_S17_NOLSE = [_]c.OperandDecl{
    roBuf("x_rot", VT_F16), roBuf("wq", VT_I8), roBuf("ws", VT_F32), roBuf("out_v", VT_F32), roBuf("out_i", VT_I32),
};
const OPS_S17_LSE = OPS_S17_NOLSE ++ [_]c.OperandDecl{ roBuf("out_max", VT_F32), roBuf("out_sum", VT_F32) };

pub const LmhS17Entry = struct {
    id: [:0]const u8,
    need_lse: bool,
    return_topk: bool,
    smem: u32,
    graph: tree.Graph,
};

fn makeS17Entry(comptime need_lse: bool, comptime return_topk: bool) LmhS17Entry {
    const tag = if (need_lse) "topk_lse" else if (return_topk) "topk_nolse" else "greedy";
    const id = "nax_int8_f5b_s17_rerank_f16_" ++ tag;
    const loader = if (need_lse)
        "Q2RerankExtF16TopKLseLoader"
    else if (return_topk)
        "Q2RerankExtF16TopKNoLseLoader"
    else
        "Q2RerankExtF16GreedyLoader";
    const smem: u32 = if (need_lse) 2512 else 2304;
    return .{
        .id = id,
        .need_lse = need_lse,
        .return_topk = return_topk,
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
    makeS17Entry(false, false),
    makeS17Entry(false, true),
    makeS17Entry(true, true),
};

// =============================================================================
// Host Params Types & Aggregate F5b Graph Table (Exact 25 graphs)
// =============================================================================
pub const F5bSoftcapParams = params.HostParamsType(LMH_S6_TABLE[0].graph.single);
pub const F5bMRowsSoftcapParams = params.HostParamsType(LMH_S15_TABLE[0].graph.single);

pub const TOTAL_GRAPHS: usize =
    LMH_S6_TABLE.len + 1 + 1 + LMH_S10_TABLE.len + LMH_S12_TABLE.len + 1 +
    LMH_S15_TABLE.len + 1 + LMH_S17_TABLE.len;

pub const GRAPHS: [TOTAL_GRAPHS]GraphEntry = blk: {
    @setEvalBranchQuota(500_000);
    var out: [TOTAL_GRAPHS]GraphEntry = undefined;
    var idx: usize = 0;
    for (LMH_S6_TABLE) |e| { out[idx] = .{ .graph = e.graph }; idx += 1; }
    out[idx] = .{ .graph = graph_f5b_s7_argmax_reduce }; idx += 1;
    out[idx] = .{ .graph = graph_f5b_s9_hint8_to_q4 }; idx += 1;
    for (LMH_S10_TABLE) |e| { out[idx] = .{ .graph = e.graph }; idx += 1; }
    for (LMH_S12_TABLE) |e| { out[idx] = .{ .graph = e.graph }; idx += 1; }
    out[idx] = .{ .graph = graph_f5b_s13_q4_topk_p2 }; idx += 1;
    for (LMH_S15_TABLE) |e| { out[idx] = .{ .graph = e.graph }; idx += 1; }
    out[idx] = .{ .graph = graph_f5b_s16_q2_fast_merge }; idx += 1;
    for (LMH_S17_TABLE) |e| { out[idx] = .{ .graph = e.graph }; idx += 1; }
    if (idx != TOTAL_GRAPHS) @compileError("f5b_graphs.GRAPHS count mismatch");
    break :blk out;
};

comptime {
    if (TOTAL_GRAPHS != 25) @compileError("f5b_graphs must contain exact 25 caller-backed LM-head graphs");
    if (@sizeOf(F5bSoftcapParams) != 8) @compileError("F5bSoftcapParams must be 8 bytes");
    if (@sizeOf(F5bMRowsSoftcapParams) != 12) @compileError("F5bMRowsSoftcapParams must be 12 bytes");
}
