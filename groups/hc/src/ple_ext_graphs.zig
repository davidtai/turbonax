// SPDX-License-Identifier: Apache-2.0
//! Package E KGDAG graphs for unserved PLE modes (`src/qwen4/ple.metal` modes 1 unjoined,
//! 2 out-only/row-map/fork-tree, 3 V2 gate-norm, 4 V2 dilated conv, 6 batched commit).
//!
//! All 26 graphs reuse the single-owner cores in `hc/ple_core.qkh.hpp`:
//!   - 6x `PleGateNormJoinedCore`: mode 1 unjoined (`c1`, `c2`) + mode 3 V2 (`nw`/`wr` x `c1`/`c2`)
//!   - 8x `PleDilatedConvAddCore`: mode 2 out-only (`has_prev` x `row_map` x `fork_tree`)
//!   - 4x `PleDilatedConvV2Core`:  mode 4 V2 conv (`has_prev` x `max_k in {4, 8}`)
//!   - 8x `PleCommitBatchCore`:    mode 6 commit (`has_prev` x `row_map` x `path_pack`)

const std = @import("std");
const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;

pub const PLE_EXT_TG_THREADS: u32 = 256;
pub const PLE_EXT_GN_SMEM_BYTES: u32 = 128;

pub const GraphEntry = struct {
    graph: tree.Graph,
    unserved_math_mode: ?[]const u8 = null,
};

const ALL_DTYPES = [_]c.DType{ .float32, .bfloat16, .int32, .uint32 };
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
    .max_buffers = 10,
};

const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };
const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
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

const SLOTS: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES,
        .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES,
        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

const HDR = "hc/ple_core.qkh.hpp";

fn makePleGraph(
    comptime id: []const u8,
    comptime core_sym: []const u8,
    comptime loader_sym: []const u8,
    comptime store_sym: []const u8,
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
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = in_ops,
                .needs_context = ROW_COL_CONTEXT,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 256,
                .cpp_symbol = loader_sym,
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
                .supported_tiles = &TILES,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = out_ops,
                .needs_context = ROW_COL_CONTEXT,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 256,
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
                    .cpp_header = HDR,
                },
                ROOT_CONSTRAINTS,
                smem,
                refStub(id),
                METAL_ONLY,
                .{ .in = &H.loader, .store = &H.store },
                SLOTS,
            ),
        },
    };
}

// ── 1. GateNorm Mode 1 unjoined & Mode 3 V2 (reuses `PleGateNormJoinedCore`) ──
const OPS_GN_SEP = [_]c.OperandDecl{
    roBuf("key_in", VT_BF16), roBuf("val_in", VT_BF16), roBuf("stream_in", VT_BF16),
    roBuf("norm_key", VT_BF16), roBuf("norm_query", VT_BF16), roBuf("norm_conv", VT_BF16),
};
const OPS_GN_V2_NW = [_]c.OperandDecl{
    roBuf("j_out", VT_BF16), roBuf("stream_in", VT_BF16),
    roBuf("norm_key", VT_BF16), roBuf("norm_query", VT_BF16), roBuf("norm_conv", VT_BF16),
};
const OPS_GN_V2_WR = OPS_GN_V2_NW ++ [_]c.OperandDecl{ roBuf("prev_out", VT_BF16), roBuf("prev_inj", VT_BF16) };
const OUT_GN_M1 = [_]c.OperandDecl{ woBuf("gv", VT_BF16), woBuf("gvn", VT_BF16) };
const OUT_GN_M3 = [_]c.OperandDecl{ woBuf("stream_gv", VT_BF16), woBuf("gvn", VT_BF16) };
const PARAM_MROWS = [_]c.OperandDecl{scalarU32("m_rows")};

pub const graph_ple_gn_unjoined_c1 = makePleGraph("ple_ext_gn_unjoined_c1", "PleGateNormJoinedCore", "PleGnSepC1Loader", "PleGateNormJoinedStore", &OPS_GN_SEP, &OUT_GN_M1, &PARAM_MROWS, PLE_EXT_GN_SMEM_BYTES);
pub const graph_ple_gn_unjoined_c2 = makePleGraph("ple_ext_gn_unjoined_c2", "PleGateNormJoinedCore", "PleGnSepC2Loader", "PleGateNormJoinedStore", &OPS_GN_SEP, &OUT_GN_M1, &PARAM_MROWS, PLE_EXT_GN_SMEM_BYTES);
pub const graph_ple_gn_v2_nw_c1 = makePleGraph("ple_ext_gn_v2_nw_c1", "PleGateNormJoinedCore", "PleGnV2NoWriteC1Loader", "PleGateNormV2Store", &OPS_GN_V2_NW, &OUT_GN_M3, &PARAM_MROWS, PLE_EXT_GN_SMEM_BYTES);
pub const graph_ple_gn_v2_wr_c1 = makePleGraph("ple_ext_gn_v2_wr_c1", "PleGateNormJoinedCore", "PleGnV2WriteC1Loader", "PleGateNormV2Store", &OPS_GN_V2_WR, &OUT_GN_M3, &PARAM_MROWS, PLE_EXT_GN_SMEM_BYTES);
pub const graph_ple_gn_v2_nw_c2 = makePleGraph("ple_ext_gn_v2_nw_c2", "PleGateNormJoinedCore", "PleGnV2NoWriteC2Loader", "PleGateNormV2Store", &OPS_GN_V2_NW, &OUT_GN_M3, &PARAM_MROWS, PLE_EXT_GN_SMEM_BYTES);
pub const graph_ple_gn_v2_wr_c2 = makePleGraph("ple_ext_gn_v2_wr_c2", "PleGateNormJoinedCore", "PleGnV2WriteC2Loader", "PleGateNormV2Store", &OPS_GN_V2_WR, &OUT_GN_M3, &PARAM_MROWS, PLE_EXT_GN_SMEM_BYTES);

// ── 2. DilatedConv Mode 2 out-only / row-map / fork-tree (reuses `PleDilatedConvAddCore`) ──
const OPS_C2_BASE = [_]c.OperandDecl{ roBuf("gvn", VT_BF16), roBuf("gv", VT_BF16), roBuf("stream_in", VT_BF16), roBuf("conv_w", VT_BF16) };
const OPS_C2_PREV = OPS_C2_BASE ++ [_]c.OperandDecl{roBuf("prev_state", VT_BF16)};
const OPS_C2_MAP = OPS_C2_BASE ++ [_]c.OperandDecl{roBuf("row_map", VT_I32)};
const OPS_C2_PM = OPS_C2_PREV ++ [_]c.OperandDecl{roBuf("row_map", VT_I32)};
const OPS_C2_FORK = OPS_C2_BASE ++ [_]c.OperandDecl{roBuf("lane_modes", VT_I32)};
const OPS_C2_PF = OPS_C2_PREV ++ [_]c.OperandDecl{roBuf("lane_modes", VT_I32)};
const OPS_C2_MF = OPS_C2_MAP ++ [_]c.OperandDecl{roBuf("lane_modes", VT_I32)};
const OPS_C2_PMF = OPS_C2_PM ++ [_]c.OperandDecl{roBuf("lane_modes", VT_I32)};
const OUT_C2 = [_]c.OperandDecl{woBuf("out", VT_BF16)};
const PARAM_SEQLEN = [_]c.OperandDecl{scalarU32("seq_len")};

pub const graph_ple_c2_np_nm_lin = makePleGraph("ple_ext_c2_np_nm_lin", "PleDilatedConvAddCore", "PleC2NoPrevNoMapLinLoader", "PleDilatedConvAddStore", &OPS_C2_BASE, &OUT_C2, &PARAM_SEQLEN, 0);
pub const graph_ple_c2_p_nm_lin = makePleGraph("ple_ext_c2_p_nm_lin", "PleDilatedConvAddCore", "PleC2PrevNoMapLinLoader", "PleDilatedConvAddStore", &OPS_C2_PREV, &OUT_C2, &PARAM_SEQLEN, 0);
pub const graph_ple_c2_np_m_lin = makePleGraph("ple_ext_c2_np_m_lin", "PleDilatedConvAddCore", "PleC2NoPrevMapLinLoader", "PleDilatedConvAddStore", &OPS_C2_MAP, &OUT_C2, &PARAM_SEQLEN, 0);
pub const graph_ple_c2_p_m_lin = makePleGraph("ple_ext_c2_p_m_lin", "PleDilatedConvAddCore", "PleC2PrevMapLinLoader", "PleDilatedConvAddStore", &OPS_C2_PM, &OUT_C2, &PARAM_SEQLEN, 0);
pub const graph_ple_c2_np_nm_fork = makePleGraph("ple_ext_c2_np_nm_fork", "PleDilatedConvAddCore", "PleC2NoPrevNoMapForkLoader", "PleDilatedConvAddStore", &OPS_C2_FORK, &OUT_C2, &PARAM_SEQLEN, 0);
pub const graph_ple_c2_p_nm_fork = makePleGraph("ple_ext_c2_p_nm_fork", "PleDilatedConvAddCore", "PleC2PrevNoMapForkLoader", "PleDilatedConvAddStore", &OPS_C2_PF, &OUT_C2, &PARAM_SEQLEN, 0);
pub const graph_ple_c2_np_m_fork = makePleGraph("ple_ext_c2_np_m_fork", "PleDilatedConvAddCore", "PleC2NoPrevMapForkLoader", "PleDilatedConvAddStore", &OPS_C2_MF, &OUT_C2, &PARAM_SEQLEN, 0);
pub const graph_ple_c2_p_m_fork = makePleGraph("ple_ext_c2_p_m_fork", "PleDilatedConvAddCore", "PleC2PrevMapForkLoader", "PleDilatedConvAddStore", &OPS_C2_PMF, &OUT_C2, &PARAM_SEQLEN, 0);

// ── 3. DilatedConv Mode 4 V2 (`PleDilatedConvV2Core`) ──
const OPS_C4_BASE = [_]c.OperandDecl{ roBuf("gvn", VT_BF16), roBuf("stream_gv", VT_BF16), roBuf("conv_w", VT_BF16) };
const OPS_C4_PREV = OPS_C4_BASE ++ [_]c.OperandDecl{roBuf("prev_state", VT_BF16)};
const OUT_C4 = [_]c.OperandDecl{ woBuf("out", VT_BF16), woBuf("new_state", VT_BF16) };

pub const graph_ple_c4_np_k4 = makePleGraph("ple_ext_c4_np_k4", "PleDilatedConvV2Core", "PleC4NoPrevK4Loader", "PleDilatedConvAddStore", &OPS_C4_BASE, &OUT_C4, &PARAM_SEQLEN, 0);
pub const graph_ple_c4_p_k4 = makePleGraph("ple_ext_c4_p_k4", "PleDilatedConvV2Core", "PleC4PrevK4Loader", "PleDilatedConvAddStore", &OPS_C4_PREV, &OUT_C4, &PARAM_SEQLEN, 0);
pub const graph_ple_c4_np_k8 = makePleGraph("ple_ext_c4_np_k8", "PleDilatedConvV2Core", "PleC4NoPrevK8Loader", "PleDilatedConvAddStore", &OPS_C4_BASE, &OUT_C4, &PARAM_SEQLEN, 0);
pub const graph_ple_c4_p_k8 = makePleGraph("ple_ext_c4_p_k8", "PleDilatedConvV2Core", "PleC4PrevK8Loader", "PleDilatedConvAddStore", &OPS_C4_PREV, &OUT_C4, &PARAM_SEQLEN, 0);

// ── 4. CommitBatch Mode 6 (`PleCommitBatchCore`) ──
const OPS_C6_BASE = [_]c.OperandDecl{ roBuf("gvn", VT_BF16), roBuf("path_lens", VT_I32) };
const OPS_C6_PREV = OPS_C6_BASE ++ [_]c.OperandDecl{roBuf("prev_conv", VT_BF16)};
const OPS_C6_MAP = OPS_C6_BASE ++ [_]c.OperandDecl{roBuf("row_map", VT_I32)};
const OPS_C6_PM = OPS_C6_PREV ++ [_]c.OperandDecl{roBuf("row_map", VT_I32)};
const OUT_C6 = [_]c.OperandDecl{woBuf("next_conv", VT_BF16)};
const PARAM_WLEN = [_]c.OperandDecl{scalarU32("w_len")};

pub const graph_ple_c6_np_nm_lin = makePleGraph("ple_ext_c6_np_nm_lin", "PleCommitBatchCore", "PleC6NoPrevNoMapLinLoader", "PleDilatedConvAddStore", &OPS_C6_BASE, &OUT_C6, &PARAM_WLEN, 0);
pub const graph_ple_c6_p_nm_lin = makePleGraph("ple_ext_c6_p_nm_lin", "PleCommitBatchCore", "PleC6PrevNoMapLinLoader", "PleDilatedConvAddStore", &OPS_C6_PREV, &OUT_C6, &PARAM_WLEN, 0);
pub const graph_ple_c6_np_m_lin = makePleGraph("ple_ext_c6_np_m_lin", "PleCommitBatchCore", "PleC6NoPrevMapLinLoader", "PleDilatedConvAddStore", &OPS_C6_MAP, &OUT_C6, &PARAM_WLEN, 0);
pub const graph_ple_c6_p_m_lin = makePleGraph("ple_ext_c6_p_m_lin", "PleCommitBatchCore", "PleC6PrevMapLinLoader", "PleDilatedConvAddStore", &OPS_C6_PM, &OUT_C6, &PARAM_WLEN, 0);
pub const graph_ple_c6_np_nm_pack = makePleGraph("ple_ext_c6_np_nm_pack", "PleCommitBatchCore", "PleC6NoPrevNoMapPackLoader", "PleDilatedConvAddStore", &OPS_C6_BASE, &OUT_C6, &PARAM_WLEN, 0);
pub const graph_ple_c6_p_nm_pack = makePleGraph("ple_ext_c6_p_nm_pack", "PleCommitBatchCore", "PleC6PrevNoMapPackLoader", "PleDilatedConvAddStore", &OPS_C6_PREV, &OUT_C6, &PARAM_WLEN, 0);
pub const graph_ple_c6_np_m_pack = makePleGraph("ple_ext_c6_np_m_pack", "PleCommitBatchCore", "PleC6NoPrevMapPackLoader", "PleDilatedConvAddStore", &OPS_C6_MAP, &OUT_C6, &PARAM_WLEN, 0);
pub const graph_ple_c6_p_m_pack = makePleGraph("ple_ext_c6_p_m_pack", "PleCommitBatchCore", "PleC6PrevMapPackLoader", "PleDilatedConvAddStore", &OPS_C6_PM, &OUT_C6, &PARAM_WLEN, 0);

pub const PleExtMRowsParams = params.HostParamsType(graph_ple_gn_unjoined_c1.single);
pub const PleExtSeqLenParams = params.HostParamsType(graph_ple_c2_np_nm_lin.single);
pub const PleExtWLenParams = params.HostParamsType(graph_ple_c6_np_nm_lin.single);

pub const GRAPHS = [_]GraphEntry{
    .{ .graph = graph_ple_gn_unjoined_c1 },
    .{ .graph = graph_ple_gn_unjoined_c2 },
    .{ .graph = graph_ple_gn_v2_nw_c1 },
    .{ .graph = graph_ple_gn_v2_wr_c1 },
    .{ .graph = graph_ple_gn_v2_nw_c2 },
    .{ .graph = graph_ple_gn_v2_wr_c2 },
    .{ .graph = graph_ple_c2_np_nm_lin },
    .{ .graph = graph_ple_c2_p_nm_lin },
    .{ .graph = graph_ple_c2_np_m_lin },
    .{ .graph = graph_ple_c2_p_m_lin },
    .{ .graph = graph_ple_c2_np_nm_fork },
    .{ .graph = graph_ple_c2_p_nm_fork },
    .{ .graph = graph_ple_c2_np_m_fork },
    .{ .graph = graph_ple_c2_p_m_fork },
    .{ .graph = graph_ple_c4_np_k4 },
    .{ .graph = graph_ple_c4_p_k4 },
    .{ .graph = graph_ple_c4_np_k8 },
    .{ .graph = graph_ple_c4_p_k8 },
    .{ .graph = graph_ple_c6_np_nm_lin },
    .{ .graph = graph_ple_c6_p_nm_lin },
    .{ .graph = graph_ple_c6_np_m_lin },
    .{ .graph = graph_ple_c6_p_m_lin },
    .{ .graph = graph_ple_c6_np_nm_pack },
    .{ .graph = graph_ple_c6_p_nm_pack },
    .{ .graph = graph_ple_c6_np_m_pack },
    .{ .graph = graph_ple_c6_p_m_pack },
};

comptime {
    @setEvalBranchQuota(300_000);
    for (GRAPHS) |entry| {
        const abi = params.deriveRootAbiLayout(entry.graph.single, .metal);
        if (abi.params_size != 4) @compileError("PLE ext graphs must have 4-byte params struct");
    }
}
