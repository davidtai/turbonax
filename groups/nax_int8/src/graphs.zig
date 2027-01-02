// SPDX-License-Identifier: Apache-2.0
//! Composable Fast 8-bit HINT8 Decode GEMV kernel-group DAG graphs (`turbonax-nax-int8`).
//!
//! Covers all 16 served `hint8_gemv` BF16 decode/verify rows (`BM in {1..16}`, `B_BLK=256`):
//! - `nax_int8_gemv_i8_b256f_m1_bf16`: `BM=1, PAIR=true`  (matches `tnx_hint8_gemv_blk_fast3`)
//! - `nax_int8_gemv_i8_b256f_m{2..16}_bf16`: `BM in {2..16}, PAIR=false` (matches `tnx_hint8_gemv_blk_nsg4`)

const std = @import("std");
const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;

pub const GemvServedShape = struct {
    name: []const u8,
    n: u32,
    k: u32,
};

/// Single-owner served LM-head shape table (`N >= LARGE_N_FAST1_THRESHOLD` or `TY == float32`).
pub const LM_HEAD_SHAPES = [_]GemvServedShape{
    .{ .name = "lm_head", .n = 248320, .k = 2048 },
};

pub const MIN_GEMV_M: u32 = 1;
pub const MAX_COMPILED_BM: u32 = 16;
pub const MAX_COMPILED_F32_BM: u32 = 8;
pub const FAST1_MAX_BM: u32 = 6;
/// Served large-N `fast1` BF16 widths (`RPT=2, BN=16`). `BM=2` regressed on M5 Ultra and `BM=3` stays on FP32 alongside it.
pub const FAST1_BF16_BMS = [_]u32{ 1, 4, 5, 6 };
pub const LARGE_N_FAST1_THRESHOLD: u32 = 65536;
pub const MAX_SERVED_NSG4_N: u32 = LARGE_N_FAST1_THRESHOLD - 1;
pub const MIN_GEMV_N: u32 = 1;
pub const ALIGN_GEMV_K: u32 = 256;
pub const MIN_GEMV_K: u32 = ALIGN_GEMV_K;
pub const MAX_GEMV_K: u32 = 4096;
/// Single-owner served width for `Fwht256RowCore` (`hint8_moe_swiglu_rot{,_dep}`).
pub const SUPPORTED_INTER: u32 = 512;
/// Single-owner served width for `MoeSumTopkCore` and `MoeRotRouterGateCore`.
pub const SUPPORTED_K_OUT: u32 = 2048;
/// Single-owner served expert count for MoE routing and grouping cores.
pub const SUPPORTED_EXPERTS: u32 = 256;
/// Single-owner served top-K expert count for MoE softmax routing (`L12`, `L29`).
pub const SUPPORTED_TOPK: u32 = 8;
/// Single-owner served small-M route pair capacity for `MoeGroupSmallMCore` (`1 <= total_pairs <= 1024`).
pub const ROUTE_SMALL_M_MAX_PAIRS: u32 = 1024;
/// Single-owner threadgroup shared-memory budget for `MoeGroupSmallMCore` (bytes).
pub const ROUTE_SMALL_M_SMEM_BYTES: u32 = (SUPPORTED_EXPERTS * 3 + 16 + ROUTE_SMALL_M_MAX_PAIRS) * 4;
/// Single-owner served small-M hybrid route pair capacity for `MoeGroupSmallMHybridCore` (`L164`, matches v1 `MOE_ROUTE_MAX_PAIRS`).
pub const ROUTE_HYBRID_MAX_PAIRS: u32 = 8192;
/// Single-owner served domain bounds for Inline 4-bit HINT4L-G16 Coop Stage-1 (K-outer `ko32_f2` & `ko64_f1`)
/// & Stage-2 (`bm64`).
/// Upper limits are pinned by M5 Ultra 40-layer Qwen4 crossover measurements (>= 1% margin
/// against both served v4_3 and server unpack):
///   - Stage 1 (`ko32_f2` <= 2,048, `ko64_f1` 2,049..5,120): +11.4% (+8.56 ms/40L) at 4,096;
///     +3.6% (+3.18 ms/40L) at 5,120; -0.6% (-0.57 ms/40L) at 5,632 -> 5,120.
///   - Stage 2 (`bm64`):    +2.7% (+1.40 ms/40L) at 7,168; 7,680 is +0.4% (< 1%) -> 7,168.
pub const STAGE1_HINT4L_MIN_M: u32 = 512;
pub const STAGE1_HINT4L_KO32_MAX_M: u32 = 2048;
pub const STAGE1_HINT4L_MAX_M: u32 = 5120;
pub const STAGE2_HINT4L_MIN_M: u32 = 512;
pub const STAGE2_HINT4L_BM32_MAX_M: u32 = 1004;
pub const STAGE2_HINT4L_MAX_M: u32 = 7168;
/// Single-owner served hot-expert threshold for `MoeGroupSmallMHybridCore` (`L164`, `T_HOT = 4`).
pub const ROUTE_HYBRID_T_HOT: u32 = 4;
/// Single-owner threadgroup shared-memory budget for `MoeGroupSmallMHybridCore` (`HINT4_MOE_MODE == 23`).
pub const ROUTE_HYBRID_SMEM_BYTES: u32 = 16384;
/// Single-owner threadgroup shared-memory budgets for `MoeRouterSoftmaxCore` (`rk[256]` + optional `gp[8]`).
pub const ROUTER_SOFTMAX_SMEM_BYTES: u32 = SUPPORTED_EXPERTS * 4; // 1024 B
pub const ROUTER_SOFTMAX_GATE_SMEM_BYTES: u32 = SUPPORTED_EXPERTS * 4 + 8 * 4; // 1056 B
/// Single-owner served small-M batch cap for decode MoE router kernels (`L28`, `L29`, `L12`).
pub const ROUTER_MAX_M: u32 = 16;
/// Single-owner prefill router top-K & B256F quantization group width.
pub const PREFILL_ROUTER_TOPK: u32 = 8;
pub const PREFILL_ROUTER_FG: u32 = 256;
pub const PREFILL_ROUTER_BM: u32 = 32;
pub const PREFILL_ROUTER_NSG: u32 = 8;
pub const PREFILL_ROUTER_SPLITN_BN: u32 = 32;
pub const PREFILL_ROUTER_SPLITN_NSG: u32 = 4;
pub const PREFILL_ROUTER_SPLITN_MAX_M: u32 = 1024;
/// Single-owner HINT8 B256 prefill routing parameters (`L369`, `L159`, `L160`, `L161`).
pub const ROUTE_B256_BM: u32 = 64;
pub const ROUTE_B256_NTG: u32 = 16;
pub const ROUTE_B256_SINGLE_TG_MAX_PAIRS: u32 = 8192;
/// Single-owner HINT4L parallel prefill routing parameters (`L303`, `L313`, `L314`).
pub const ROUTE_PAR_TILE_BM: u32 = 32;
pub const ROUTE_PAR_HOT_MIN_M: u32 = 17;
pub const ROUTE_PAR_FAST_MAX_PAIRS: u32 = 512;
pub const ROUTE_PAR_MAX_PAIRS: u32 = 8192;
/// Single-owner constants for HINT8 MoE Stage-2 DET5 overflow table & finalize (`L154`, `L158`, `L316`).
pub const DET5_HT_SIZE: u32 = 524288;
pub const DET5_MAX_OVF: u32 = 262144;
pub const DET5_BLOOM_WORDS: u32 = 4096;
pub const DET5_MAX_PROBE: u32 = 128;
pub const DET5_HASH_MUL: u32 = 2654435761;
pub const DET5_K_OUT: u32 = 2048;
pub const DET5_VEC_W: u32 = 8;
pub const DET5_MAX_M: u32 = 65536;
/// Single-owner max-tiles cap shared by all Coop/Direct B256 contracts (`moe_coop_b256.zig`)
/// and the prompt regime picker (`selectHintPromptPath`).
pub const COOP_B256_MAX_TILES: u32 = 8192;
/// Exact maximum `M` for `E = SUPPORTED_EXPERTS`, `TOPK = PREFILL_ROUTER_TOPK` whose worst-case
/// `b256MaxTiles(M * TOPK) = ceil(M * TOPK / ROUTE_B256_BM) + SUPPORTED_EXPERTS` fits in
/// `COOP_B256_MAX_TILES` (`((8192 - 256) * 64) / 8 = 63488`).
pub const COOP_B256_MAX_M: u32 = ((COOP_B256_MAX_TILES - SUPPORTED_EXPERTS) * ROUTE_B256_BM) / PREFILL_ROUTER_TOPK;
/// Single-owner Prefill Coop B256 Stage-1 parameters (`L157` single-W, `L315` split-W).
pub const COOP_S1_BM: u32 = 64;
pub const COOP_S1_BN: u32 = 64;
pub const COOP_S1_NSG: u32 = 8;
pub const COOP_S1_FG: u32 = 256;
pub const COOP_S1_BK: u32 = 128;
pub const COOP_S1_SMEM_BYTES: u32 = COOP_S1_BM * COOP_S1_BK + COOP_S1_BM * 4 + (SUPPORTED_K_OUT / COOP_S1_FG) * (2 * COOP_S1_BN + COOP_S1_BM) * 4; // 14592 B
/// Prefill Coop B256 Stage-1 inline 4-bit HINT4L-G16 K-outer (`BN=32, NSG=4`) tile geometry & SMEM:
///   - `ko32_f2` (`BM=32, BN=32, F=2, NSG=4`): `4096 + 8192 + 2048 + 512 = 14848 B <= 16 KiB`
///   - `ko64_f1` (`BM=64, BN=32, F=1, NSG=4`): `8192 + 8192 + 2048 + 512 = 18944 B <= 32 KiB`
pub const COOP_S1_KOUTER_BN: u32 = 32;
pub const COOP_S1_KOUTER_NSG: u32 = 4;
pub const COOP_S1_HINT4L_KO32_BM: u32 = 32;
pub const COOP_S1_HINT4L_KO32_FOLD: u32 = 2;
pub const COOP_S1_HINT4L_KO32_SMEM_BYTES: u32 = COOP_S1_HINT4L_KO32_BM * COOP_S1_BK + 2 * COOP_S1_KOUTER_BN * COOP_S1_BK + 2 * (SUPPORTED_K_OUT / COOP_S1_FG) * COOP_S1_KOUTER_BN * 4 + 2 * COOP_S1_HINT4L_KO32_FOLD * COOP_S1_HINT4L_KO32_BM * 4; // 14848 B
pub const COOP_S1_HINT4L_KO64_BM: u32 = 64;
pub const COOP_S1_HINT4L_KO64_FOLD: u32 = 1;
pub const COOP_S1_HINT4L_KO64_SMEM_BYTES: u32 = COOP_S1_HINT4L_KO64_BM * COOP_S1_BK + 2 * COOP_S1_KOUTER_BN * COOP_S1_BK + 2 * (SUPPORTED_K_OUT / COOP_S1_FG) * COOP_S1_KOUTER_BN * 4 + 2 * COOP_S1_HINT4L_KO64_FOLD * COOP_S1_HINT4L_KO64_BM * 4; // 18944 B
/// Single-owner Prefill Coop B256 Stage-2 DET5 parameters (`L187` BM=32, `L213` BM=64).
pub const COOP_S2_BM_IN: u32 = 64;
pub const COOP_S2_BN: u32 = 128;
pub const COOP_S2_NSG: u32 = 8;
pub const COOP_S2_OT_ROWS: u32 = 32;
pub const COOP_S2_FG: u32 = 256;
pub const COOP_S2_MAX_OVF: u32 = 262144;
pub const COOP_S2_BM32_SMEM_BYTES: u32 = COOP_S2_OT_ROWS * (COOP_S2_BN + 1) * 4 + 32 * 8; // 16768 B
pub const COOP_S2_BM64_SMEM_BYTES: u32 = COOP_S2_OT_ROWS * (COOP_S2_BN + 1) * 4 + 64 * 8; // 17024 B
/// Prefill Coop B256 Stage-2 DET5 inline 4-bit HINT4L-G16 SMEM stages `wb` (`BN * BK`)
/// after `xs_t + ws_t` in Phase 1, overlapping Phase 2 `ot[32][BN+1]`:
///   - `BM=32`: `(32+128)*2*4 + 16384 + 32*8 = 17920 B <= 32768 B`
///   - `BM=64`: `(64+128)*2*4 + 16384 + 64*8 = 18432 B <= 32768 B`
pub const COOP_S2_HINT4L_BK: u32 = 128;
pub const COOP_S2_HINT4L_BM32_SMEM_BYTES: u32 = (32 + COOP_S2_BN) * (SUPPORTED_INTER / COOP_S2_FG) * 4 + COOP_S2_BN * COOP_S2_HINT4L_BK + 32 * 8; // 17920 B
pub const COOP_S2_HINT4L_BM64_SMEM_BYTES: u32 = (64 + COOP_S2_BN) * (SUPPORTED_INTER / COOP_S2_FG) * 4 + COOP_S2_BN * COOP_S2_HINT4L_BK + 64 * 8; // 18432 B
/// Single-owner constants for Decode HINT4L-G16 MoE Stage-1 (`L79`, `L95`, `L35`) & Stage-2 (`L80`, `L96`, `L36`).
pub const H4_DECODE_S1_K: u32 = 2048;
pub const H4_DECODE_S1_N: u32 = 1024;
pub const H4_DECODE_S1_TOPK: u32 = 8;
pub const H4_DECODE_S1_FAST_ROWS_SG: u32 = 2;
pub const H4_DECODE_S1_SGS: u32 = 2;
pub const H4_DECODE_S1_MAX_M: u32 = 3;
pub const H4_DECODE_S2_K_OUT: u32 = 2048;
pub const H4_DECODE_S2_INTER: u32 = 512;
pub const H4_DECODE_S2_TOPK: u32 = 8;
pub const H4_DECODE_S2_SMEM_BYTES: u32 = 1536;
pub const H4_DECODE_MAX_M: u32 = 3;

comptime {
    if (SUPPORTED_INTER == 0 or (SUPPORTED_INTER % 256) != 0 or SUPPORTED_INTER > 16384)
        @compileError("SUPPORTED_INTER must be a positive multiple of 256 <= 16384");
    if (SUPPORTED_EXPERTS != 256)
        @compileError("MoeGroupSmallMHybridCore/MoeRouterSoftmaxCore require SUPPORTED_EXPERTS == 256 == TG threads");
    if (SUPPORTED_TOPK == 0 or SUPPORTED_TOPK > 32 or SUPPORTED_TOPK > SUPPORTED_EXPERTS)
        @compileError("MoeRouterSoftmaxCore requires SUPPORTED_TOPK in 1..32 and <= SUPPORTED_EXPERTS");
    if (SUPPORTED_K_OUT == 0 or (SUPPORTED_K_OUT % 256) != 0 or SUPPORTED_K_OUT > 4096)
        @compileError("MoeRotRouterGateCore requires SUPPORTED_K_OUT % 256 == 0 and <= 4096");
    if ((SUPPORTED_EXPERTS % 8) != 0)
        @compileError("MoeRotRouterGateCore requires SUPPORTED_EXPERTS % 8 == 0");
    if (((SUPPORTED_K_OUT / 32) % 4) != 0)
        @compileError("MoeRotRouterGateCore requires K_CHUNK = SUPPORTED_K_OUT / 32 to be a multiple of 4");
    if (ROUTE_SMALL_M_MAX_PAIRS == 0 or ROUTE_SMALL_M_MAX_PAIRS > 4096)
        @compileError("ROUTE_SMALL_M_MAX_PAIRS must be in 1..4096");
    if (ROUTE_HYBRID_MAX_PAIRS == 0 or ROUTE_HYBRID_MAX_PAIRS > 8192)
        @compileError("ROUTE_HYBRID_MAX_PAIRS must be in 1..8192");
    if (STAGE1_HINT4L_MIN_M == 0 or STAGE1_HINT4L_MIN_M > STAGE1_HINT4L_KO32_MAX_M or STAGE1_HINT4L_KO32_MAX_M > STAGE1_HINT4L_MAX_M or STAGE1_HINT4L_MAX_M > 5120)
        @compileError("STAGE1_HINT4L_MIN_M..STAGE1_HINT4L_KO32_MAX_M..STAGE1_HINT4L_MAX_M must be a valid subrange of 1..5120");
    if (STAGE2_HINT4L_MIN_M == 0 or STAGE2_HINT4L_MIN_M > STAGE2_HINT4L_BM32_MAX_M or STAGE2_HINT4L_BM32_MAX_M > STAGE2_HINT4L_MAX_M or STAGE2_HINT4L_MAX_M > 7168)
        @compileError("STAGE2_HINT4L_MIN_M..STAGE2_HINT4L_BM32_MAX_M..STAGE2_HINT4L_MAX_M must be a valid subrange of 1..7168");
    const max_m_tiles = (COOP_B256_MAX_M * PREFILL_ROUTER_TOPK + ROUTE_B256_BM - 1) / ROUTE_B256_BM + SUPPORTED_EXPERTS;
    const over_m_tiles = ((COOP_B256_MAX_M + 1) * PREFILL_ROUTER_TOPK + ROUTE_B256_BM - 1) / ROUTE_B256_BM + SUPPORTED_EXPERTS;
    if (max_m_tiles != COOP_B256_MAX_TILES or over_m_tiles <= COOP_B256_MAX_TILES or COOP_B256_MAX_M > DET5_MAX_M)
        @compileError("COOP_B256_MAX_M must be the exact highest M fitting COOP_B256_MAX_TILES within DET5_MAX_M");
    if (ROUTE_HYBRID_T_HOT == 0 or ROUTE_HYBRID_T_HOT > 64)
        @compileError("ROUTE_HYBRID_T_HOT must be in 1..64");
    if (ROUTE_HYBRID_SMEM_BYTES != 16384)
        @compileError("ROUTE_HYBRID_SMEM_BYTES must be 16384");
}

pub const GemvTileSpec = struct {
    bm: u32,
    bn: u32,
    fg: u32,
    nsg: u32,
    rpt: u32 = 1,
    pair: bool,
    out_f32: bool = false,
};

const generic_graphs = @import("generic_graphs.zig");
const w8a16_graphs = @import("w8a16_graphs.zig");
pub const legacy_moe_graphs = @import("legacy_moe_graphs.zig");
const f5a_graphs = @import("f5a_graphs.zig");
const f5b_graphs = @import("f5b_graphs.zig");
pub const moe_unified_graphs = @import("moe_unified_graphs.zig");

pub const GraphEntry = struct {
    graph: tree.Graph,
    gemv_tile: ?GemvTileSpec = null,
    served_base_name: ?[]const u8 = null,
    unserved_math_mode: ?[]const u8 = null,
};

const ALL_DTYPES = [_]c.DType{ .float32, .bfloat16, .float16, .int8, .uint8, .uint32, .int32, .uint64 };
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

const COOP_B256_OPERAND_CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = ALL_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS,
    .max_buffers = 16,
};
const H4_DECODE_OPERAND_CONSTRAINTS: c.OperandConstraints = COOP_B256_OPERAND_CONSTRAINTS;

const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };
const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_F16: c.ValueType = .{ .dtype = .float16 };
const VT_I8: c.ValueType = .{ .dtype = .int8 };
const VT_U8: c.ValueType = .{ .dtype = .uint8 };
const VT_U32: c.ValueType = .{ .dtype = .uint32 };
const VT_I32: c.ValueType = .{ .dtype = .int32 };
const VT_U64: c.ValueType = .{ .dtype = .uint64 };

const METAL_ONLY_BACKEND: c.BackendImpls = .{
    .metal = .{ .entry_symbol = "qs_fusion_metal", .source_file = "fusion_metal.qk.hpp" },
    .cuda = null,
    .hip = null,
    .rdna4_hsa = null,
};

const TILES_GEMV: [MAX_COMPILED_BM + FAST1_MAX_BM]c.TileShape = blk: {
    var tiles: [MAX_COMPILED_BM + FAST1_MAX_BM]c.TileShape = undefined;
    for (0..MAX_COMPILED_BM) |i| {
        tiles[i] = .{ .m = @intCast(i + 1), .n = 8, .k = 256 };
    }
    for (0..FAST1_MAX_BM) |i| {
        tiles[MAX_COMPILED_BM + i] = .{ .m = @intCast(i + 1), .n = 16, .k = 256 };
    }
    break :blk tiles;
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

fn refGemvCore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_int8_gemv_core");
}
fn refActLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("bf16_dense_act_loader");
}
fn refWeightLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("int8_tile_weight_loader");
}
fn refKFold(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("w8a16_b256f_scale_fold");
}
fn refStore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_store_bf16");
}
fn refStoreF32(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_store_f32");
}
fn refFwht256Core(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("fwht256_row_core");
}
fn refSwigluPairLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("swiglu_bf16_pair_loader");
}
fn refBf16Vec4Store(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("bf16_vec4_pair_store");
}
fn refSumTopkCore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("moe_sum_topk_core");
}
fn refContigTopkLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("contig_topk8_bf16_loader");
}
fn refInvTopkLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("inv_pair_topk8_bf16_loader");
}
fn refSharedSigmoidGateHook(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("shared_sigmoid_gate_add_hook");
}
fn refBf16Vec8Store(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("bf16_vec8_store");
}
fn refFwht256TransformHook(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("fwht256_transform_hook");
}
fn refRotRouterGateCore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("moe_rot_router_gate_core");
}
fn refRotRouterGateInputLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("rot_router_gate_input_loader");
}
fn refRouterGateLogitsStoreHook(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("router_gate_logits_store_hook");
}
fn refXRotBf16Vec8Store(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("xrot_bf16_vec8_store");
}
fn refRouteIndsU32Loader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("route_inds_u32_loader");
}
fn refDescCountSortPolicyHook(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("desc_count_sort_policy_hook");
}
fn refRouteGroupedStore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("route_grouped_store");
}
fn refGroupSmallMCore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("moe_group_small_m_core");
}

const TILES_FWHT256 = [_]c.TileShape{
    .{ .m = 1, .n = 256, .k = 256 },
};

const TILES_SUM_TOPK = [_]c.TileShape{
    .{ .m = 1, .n = SUPPORTED_K_OUT, .k = 8 },
};

const TILES_ROT_ROUTER_GATE = [_]c.TileShape{
    .{ .m = 1, .n = SUPPORTED_EXPERTS, .k = SUPPORTED_K_OUT },
};

const TILES_GROUP_SMALL_M = [_]c.TileShape{
    .{ .m = 1, .n = SUPPORTED_EXPERTS, .k = ROUTE_SMALL_M_MAX_PAIRS },
};

const TILES_GROUP_SMALL_M_HYBRID = [_]c.TileShape{
    .{ .m = 1, .n = SUPPORTED_EXPERTS, .k = ROUTE_HYBRID_MAX_PAIRS },
};

pub const node_swiglu_bf16_pair_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_swiglu_bf16_pair_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_FWHT256,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{
                .name = "y1",
                .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } },
                .required = true,
            },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "SwigluBf16PairLoader",
        .cpp_header = "nax_int8/fwht256_row_core.qkh.hpp",
    },
    refSwigluPairLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_bf16_vec4_pair_store: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_bf16_vec4_pair_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_FWHT256,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{
                .name = "act_rot",
                .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } },
                .required = true,
            },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "Bf16Vec4PairStore",
        .cpp_header = "nax_int8/fwht256_row_core.qkh.hpp",
    },
    refBf16Vec4Store,
    METAL_ONLY_BACKEND,
    null,
    null,
);

const MAP_SLOTS_SWIGLU_ROT: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_FWHT256,
        .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_FWHT256,
        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

pub const graph_nax_int8_moe_swiglu_rot_512_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "nax_int8_moe_swiglu_rot_512_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_FWHT256,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 256,
                .cpp_symbol = "Fwht256RowCore",
                .cpp_header = "nax_int8/fwht256_row_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            0,
            refFwht256Core,
            METAL_ONLY_BACKEND,
            .{
                .in = &node_swiglu_bf16_pair_loader,
                .store = &node_bf16_vec4_pair_store,
            },
            MAP_SLOTS_SWIGLU_ROT,
        ),
    },
};

pub const node_contig_topk8_bf16_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_contig_topk8_bf16_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_SUM_TOPK,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{
                .name = "y_pairs",
                .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } },
                .required = true,
            },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 8,
        .cpp_symbol = "ContigTopk8Bf16Loader",
        .cpp_header = "nax_int8/moe_sum_topk_shared_core.qkh.hpp",
    },
    refContigTopkLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_contig_topk8_bf16_tg32_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_contig_topk8_bf16_tg32_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_SUM_TOPK,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{
                .name = "y_pairs",
                .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } },
                .required = true,
            },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 8,
        .cpp_symbol = "ContigTopk8Bf16Tg32Loader",
        .cpp_header = "nax_int8/moe_sum_topk_shared_core.qkh.hpp",
    },
    refContigTopkLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_inv_pair_topk8_bf16_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_inv_pair_topk8_bf16_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_SUM_TOPK,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{
                .name = "y_pairs",
                .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } },
                .required = true,
            },
            .{
                .name = "inv_pair",
                .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } },
                .required = true,
            },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 8,
        .cpp_symbol = "InvPairTopk8Bf16Loader",
        .cpp_header = "nax_int8/moe_sum_topk_shared_core.qkh.hpp",
    },
    refInvTopkLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_shared_sigmoid_gate_add_hook: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_shared_sigmoid_gate_add_hook",
    .{
        .role = .hook_prologue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_SUM_TOPK,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{
                .name = "shared",
                .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } },
                .required = true,
            },
            .{
                .name = "gate",
                .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } },
                .required = true,
            },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 8,
        .cpp_symbol = "SharedSigmoidGateAddHook",
        .cpp_header = "nax_int8/moe_sum_topk_shared_core.qkh.hpp",
    },
    refSharedSigmoidGateHook,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_bf16_vec8_store_with_shared_gate: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_bf16_vec8_store_with_shared_gate",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_SUM_TOPK,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{
                .name = "out",
                .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } },
                .required = true,
            },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 8,
        .cpp_symbol = "Bf16Vec8Store",
        .cpp_header = "nax_int8/moe_sum_topk_shared_core.qkh.hpp",
    },
    refBf16Vec8Store,
    METAL_ONLY_BACKEND,
    &node_shared_sigmoid_gate_add_hook,
    null,
);

const MAP_SLOTS_SUM_TOPK: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_SUM_TOPK,
        .accepted_type_pairs = &.{
            .{ .in = VT_BF16, .out = VT_F32 },
            .{ .in = VT_F32, .out = VT_F32 },
        },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_SUM_TOPK,
        .accepted_type_pairs = &.{
            .{ .in = VT_F32, .out = VT_F32 },
            .{ .in = VT_F32, .out = VT_BF16 },
        },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

fn makeSumTopkGraph(comptime id: []const u8, comptime loader: *const tree.KernelNode) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILES_SUM_TOPK,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        .{ .name = "m_tokens", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 8,
                    .cpp_symbol = "MoeSumTopkCore",
                    .cpp_header = "nax_int8/moe_sum_topk_shared_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                0,
                refSumTopkCore,
                METAL_ONLY_BACKEND,
                .{
                    .in = loader,
                    .store = &node_bf16_vec8_store_with_shared_gate,
                },
                MAP_SLOTS_SUM_TOPK,
            ),
        },
    };
}

pub const graph_nax_int8_moe_sum_topk_shared_v4_bf16 =
    makeSumTopkGraph("nax_int8_moe_sum_topk_shared_v4_bf16", &node_contig_topk8_bf16_loader);
pub const graph_nax_int8_moe_sum_topk_shared_v4_tg32_bf16 =
    makeSumTopkGraph("nax_int8_moe_sum_topk_shared_v4_tg32_bf16", &node_contig_topk8_bf16_tg32_loader);
pub const graph_nax_int8_moe_sum_topk_shared_inv_v4_bf16 =
    makeSumTopkGraph("nax_int8_moe_sum_topk_shared_inv_v4_bf16", &node_inv_pair_topk8_bf16_loader);

// ── PR #3c: MoeRotRouterGateCore (4-stage KGDAG reusing Fwht256TransformHook) ──

pub const node_fwht256_transform_hook: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_fwht256_transform_hook",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_ROT_ROUTER_GATE,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{},
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = SUPPORTED_K_OUT,
        .cpp_symbol = "Fwht256TransformHook",
        .cpp_header = "nax_int8/fwht256_row_core.qkh.hpp",
    },
    refFwht256TransformHook,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_rot_router_gate_input_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_rot_router_gate_input_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_ROT_ROUTER_GATE,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "w_r", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "w_sg", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .col } }, .required = true },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = SUPPORTED_K_OUT,
        .cpp_symbol = "RotRouterGateInputLoader",
        .cpp_header = "nax_int8/moe_rot_router_gate_core.qkh.hpp",
    },
    refRotRouterGateInputLoader,
    METAL_ONLY_BACKEND,
    null,
    &node_fwht256_transform_hook,
);

pub const node_router_gate_logits_store_hook: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_router_gate_logits_store_hook",
    .{
        .role = .hook_prologue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_ROT_ROUTER_GATE,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "r_logits", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "sg_logit", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = SUPPORTED_K_OUT,
        .cpp_symbol = "RouterGateLogitsStoreHook",
        .cpp_header = "nax_int8/moe_rot_router_gate_core.qkh.hpp",
    },
    refRouterGateLogitsStoreHook,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_xrot_bf16_vec8_store: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_xrot_bf16_vec8_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_ROT_ROUTER_GATE,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_rot", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = SUPPORTED_K_OUT,
        .cpp_symbol = "XRotBf16Vec8Store",
        .cpp_header = "nax_int8/moe_rot_router_gate_core.qkh.hpp",
    },
    refXRotBf16Vec8Store,
    METAL_ONLY_BACKEND,
    &node_router_gate_logits_store_hook,
    null,
);

const MAP_SLOTS_ROT_ROUTER_GATE: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_ROT_ROUTER_GATE,
        .accepted_type_pairs = &.{
            .{ .in = VT_BF16, .out = VT_F32 },
            .{ .in = VT_F32, .out = VT_F32 },
        },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_ROT_ROUTER_GATE,
        .accepted_type_pairs = &.{
            .{ .in = VT_F32, .out = VT_F32 },
            .{ .in = VT_F32, .out = VT_BF16 },
        },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

pub const graph_nax_int8_moe_rot_router_gate_k2048_e256_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "nax_int8_moe_rot_router_gate_k2048_e256_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_ROT_ROUTER_GATE,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = SUPPORTED_K_OUT,
                .cpp_symbol = "MoeRotRouterGateCore",
                .cpp_header = "nax_int8/moe_rot_router_gate_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            SUPPORTED_K_OUT * 2 + 1024,
            refRotRouterGateCore,
            METAL_ONLY_BACKEND,
            .{
                .in = &node_rot_router_gate_input_loader,
                .store = &node_xrot_bf16_vec8_store,
            },
            MAP_SLOTS_ROT_ROUTER_GATE,
        ),
    },
};

pub const node_rot_router_gate_ek_input_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_rot_router_gate_ek_input_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_ROT_ROUTER_GATE,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "w_r", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "w_sg", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .col } }, .required = true },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = SUPPORTED_K_OUT,
        .cpp_symbol = "RotRouterGateEkInputLoader",
        .cpp_header = "nax_int8/moe_rot_router_gate_ek_core.qkh.hpp",
    },
    refRotRouterGateInputLoader,
    METAL_ONLY_BACKEND,
    null,
    &node_fwht256_transform_hook,
);

/// `graph_nax_int8_moe_rot_router_gate_k2048_e256_bf16` on the stored `[E, K]` router matrix.
pub const graph_nax_int8_moe_rot_router_gate_ek_e256_k2048_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "nax_int8_moe_rot_router_gate_ek_e256_k2048_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_ROT_ROUTER_GATE,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{},
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = SUPPORTED_K_OUT,
                .cpp_symbol = "MoeRotRouterGateEkCore",
                .cpp_header = "nax_int8/moe_rot_router_gate_ek_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            0,
            refRotRouterGateCore,
            METAL_ONLY_BACKEND,
            .{
                .in = &node_rot_router_gate_ek_input_loader,
                .store = &node_xrot_bf16_vec8_store,
            },
            MAP_SLOTS_ROT_ROUTER_GATE,
        ),
    },
};

// ── Decode Router Softmax (`L29`: plain; `L12`: fused shared-expert gate) ──

const TILES_ROUTER_SOFTMAX = [_]c.TileShape{.{ .m = 1, .n = SUPPORTED_EXPERTS, .k = SUPPORTED_EXPERTS }};

fn refRouterStub(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_int8_router_sort");
}

pub const node_no_shared_gate_hook: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_no_shared_gate_hook",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_ROUTER_SOFTMAX,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{},
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = SUPPORTED_EXPERTS,
        .cpp_symbol = "NoSharedGateHook",
        .cpp_header = "nax_int8/moe_router_softmax_core.qkh.hpp",
    },
    refRouterStub,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_shared_gate_dot_hook: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_shared_gate_dot_hook",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_ROUTER_SOFTMAX,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{},
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = SUPPORTED_EXPERTS,
        .cpp_symbol = "SharedGateDotHook",
        .cpp_header = "nax_int8/moe_router_softmax_core.qkh.hpp",
    },
    refRouterStub,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_router_logits_bf16_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_router_logits_bf16_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_ROUTER_SOFTMAX,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "logits", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .constant, .index_domain = .row } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = SUPPORTED_EXPERTS,
        .cpp_symbol = "RouterLogitsBf16Loader",
        .cpp_header = "nax_int8/moe_router_softmax_core.qkh.hpp",
    },
    refRouterStub,
    METAL_ONLY_BACKEND,
    null,
    &node_no_shared_gate_hook,
);

pub const node_router_logits_and_gate_bf16_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_router_logits_and_gate_bf16_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_ROUTER_SOFTMAX,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "logits", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .constant, .index_domain = .row } }, .required = true },
            .{ .name = "gx", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "gw", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .constant, .index_domain = .row } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = SUPPORTED_EXPERTS,
        .cpp_symbol = "RouterLogitsAndGateBf16Loader",
        .cpp_header = "nax_int8/moe_router_softmax_core.qkh.hpp",
    },
    refRouterStub,
    METAL_ONLY_BACKEND,
    null,
    &node_shared_gate_dot_hook,
);

pub const node_router_topk_store: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_router_topk_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_ROUTER_SOFTMAX,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "inds", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "scores", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = SUPPORTED_TOPK,
        .cpp_symbol = "RouterTopkStore",
        .cpp_header = "nax_int8/moe_router_softmax_core.qkh.hpp",
    },
    refRouterStub,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_router_topk_gate_store: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_router_topk_gate_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_ROUTER_SOFTMAX,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "inds", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "scores", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "glogit", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = SUPPORTED_TOPK,
        .cpp_symbol = "RouterTopkGateStore",
        .cpp_header = "nax_int8/moe_router_softmax_core.qkh.hpp",
    },
    refRouterStub,
    METAL_ONLY_BACKEND,
    null,
    null,
);

const MAP_SLOTS_ROUTER_SOFTMAX: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_ROUTER_SOFTMAX,
        .accepted_type_pairs = &.{
            .{ .in = VT_BF16, .out = VT_F32 },
            .{ .in = VT_F32, .out = VT_F32 },
        },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_ROUTER_SOFTMAX,
        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

pub const graph_nax_int8_moe_router_softmax_e256_k8_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "nax_int8_moe_router_softmax_e256_k8_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_ROUTER_SOFTMAX,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{},
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = SUPPORTED_EXPERTS,
                .cpp_symbol = "MoeRouterSoftmaxCore",
                .cpp_header = "nax_int8/moe_router_softmax_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            ROUTER_SOFTMAX_SMEM_BYTES,
            refRouterStub,
            METAL_ONLY_BACKEND,
            .{
                .in = &node_router_logits_bf16_loader,
                .store = &node_router_topk_store,
            },
            MAP_SLOTS_ROUTER_SOFTMAX,
        ),
    },
};

pub const graph_nax_int8_moe_router_softmax_gate_k2048_e256_k8_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "nax_int8_moe_router_softmax_gate_k2048_e256_k8_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_ROUTER_SOFTMAX,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{},
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = SUPPORTED_EXPERTS,
                .cpp_symbol = "MoeRouterSoftmaxCore",
                .cpp_header = "nax_int8/moe_router_softmax_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            ROUTER_SOFTMAX_GATE_SMEM_BYTES,
            refRouterStub,
            METAL_ONLY_BACKEND,
            .{
                .in = &node_router_logits_and_gate_bf16_loader,
                .store = &node_router_topk_gate_store,
            },
            MAP_SLOTS_ROUTER_SOFTMAX,
        ),
    },
};

// ── Small-M Descending Grouping (`hint8_moe_group_small_m_desc`, E=256, 1..1024 pairs) ──

const MAP_SLOTS_GROUP_SMALL_M: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_GROUP_SMALL_M,
        .accepted_type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_GROUP_SMALL_M,
        .accepted_type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

pub const node_desc_count_sort_policy_hook: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_desc_count_sort_policy_hook",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_GROUP_SMALL_M,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{},
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = ROUTE_SMALL_M_MAX_PAIRS,
        .cpp_symbol = "DescCountSortPolicyHook",
        .cpp_header = "nax_int8/moe_group_small_m_core.qkh.hpp",
    },
    refDescCountSortPolicyHook,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_route_inds_u32_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_route_inds_u32_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_GROUP_SMALL_M,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "inds", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = ROUTE_SMALL_M_MAX_PAIRS,
        .cpp_symbol = "RouteIndsU32Loader",
        .cpp_header = "nax_int8/moe_group_small_m_core.qkh.hpp",
    },
    refRouteIndsU32Loader,
    METAL_ONLY_BACKEND,
    null,
    &node_desc_count_sort_policy_hook,
);

pub const node_route_grouped_store: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_route_grouped_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_GROUP_SMALL_M,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "active_exp", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "exp_off", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "num_active", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "sorted_pair", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = ROUTE_SMALL_M_MAX_PAIRS,
        .cpp_symbol = "RouteGroupedStore",
        .cpp_header = "nax_int8/moe_group_small_m_core.qkh.hpp",
    },
    refRouteGroupedStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_nax_int8_moe_group_small_m_desc_e256: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "nax_int8_moe_group_small_m_desc_e256",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_GROUP_SMALL_M,
                .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "total_pairs", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = ROUTE_SMALL_M_MAX_PAIRS,
                .cpp_symbol = "MoeGroupSmallMCore",
                .cpp_header = "nax_int8/moe_group_small_m_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            ROUTE_SMALL_M_SMEM_BYTES,
            refGroupSmallMCore,
            METAL_ONLY_BACKEND,
            .{
                .in = &node_route_inds_u32_loader,
                .store = &node_route_grouped_store,
            },
            MAP_SLOTS_GROUP_SMALL_M,
        ),
    },
};

// ── Small-M Hybrid Grouping (`L164`: `hint4l_moe_group_small_m_hybrid`, E=256, T_HOT=4) ──

const MAP_SLOTS_GROUP_SMALL_M_HYBRID: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_GROUP_SMALL_M_HYBRID,
        .accepted_type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_GROUP_SMALL_M_HYBRID,
        .accepted_type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

pub const node_route_inds_u32_direct_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_route_inds_u32_direct_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_GROUP_SMALL_M_HYBRID,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "inds", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = ROUTE_HYBRID_MAX_PAIRS,
        .cpp_symbol = "RouteIndsU32Loader",
        .cpp_header = "nax_int8/moe_group_small_m_hybrid_core.qkh.hpp",
    },
    refRouteIndsU32Loader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_route_hybrid_store: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_route_hybrid_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_GROUP_SMALL_M_HYBRID,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "active_exp", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "exp_off", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "num_active", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "sorted_pair", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "inv_pair", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "hot_tiles", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "hot_meta", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = ROUTE_HYBRID_MAX_PAIRS,
        .cpp_symbol = "RouteHybridStore",
        .cpp_header = "nax_int8/moe_group_small_m_hybrid_core.qkh.hpp",
    },
    refRouterStub,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_nax_int8_moe_group_small_m_hybrid_e256_th4: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "nax_int8_moe_group_small_m_hybrid_e256_th4",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_GROUP_SMALL_M_HYBRID,
                .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "total_pairs", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = ROUTE_HYBRID_MAX_PAIRS,
                .cpp_symbol = "MoeGroupSmallMHybridCore",
                .cpp_header = "nax_int8/moe_group_small_m_hybrid_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            ROUTE_HYBRID_SMEM_BYTES,
            refRouterStub,
            METAL_ONLY_BACKEND,
            .{
                .in = &node_route_inds_u32_direct_loader,
                .store = &node_route_hybrid_store,
            },
            MAP_SLOTS_GROUP_SMALL_M_HYBRID,
        ),
    },
};

// ── HINT8 MoE DET5 Overflow Table Build & Finalize (`L154`, `L158`, `L316`) ──

const TILES_DET5 = [_]c.TileShape{.{ .m = 1, .n = DET5_VEC_W, .k = DET5_K_OUT }};

const DET5_OPERAND_CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = ALL_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS,
    .max_buffers = 12,
};

const MAP_SLOTS_DET5_BUILD: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_DET5,
        .accepted_type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = DET5_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_DET5,
        .accepted_type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = DET5_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

const MAP_SLOTS_DET5_FIN_BF16: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_DET5,
        .accepted_type_pairs = &.{ .{ .in = VT_I32, .out = VT_F32 }, .{ .in = VT_F32, .out = VT_F32 } },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = DET5_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_DET5,
        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = DET5_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

const MAP_SLOTS_DET5_FIN_F32: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_DET5,
        .accepted_type_pairs = &.{ .{ .in = VT_I32, .out = VT_F32 }, .{ .in = VT_F32, .out = VT_F32 } },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = DET5_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_DET5,
        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = DET5_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

pub const node_det5_ovf_log_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_det5_ovf_log_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_DET5,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "ovf_idx", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "ovf_val", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "ovf_cnt", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .constant, .index_domain = .element } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = DET5_K_OUT,
        .cpp_symbol = "Det5OvfLogLoader",
        .cpp_header = "nax_int8/moe_det5_finalize_core.qkh.hpp",
    },
    refRouterStub,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_det5_table_store: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_det5_table_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_DET5,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "ht_key", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "ht_val", .spec = .{ .buffer_wo = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "ovf_bloom", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "ht_stat", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = DET5_K_OUT,
        .cpp_symbol = "Det5TableStore",
        .cpp_header = "nax_int8/moe_det5_finalize_core.qkh.hpp",
    },
    refRouterStub,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_nax_int8_moe_det5_build_table: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "nax_int8_moe_det5_build_table",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_DET5,
                .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{},
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = DET5_K_OUT,
                .cpp_symbol = "MoeDet5BuildTableCore",
                .cpp_header = "nax_int8/moe_det5_finalize_core.qkh.hpp",
            },
            DET5_OPERAND_CONSTRAINTS,
            0,
            refRouterStub,
            METAL_ONLY_BACKEND,
            .{
                .in = &node_det5_ovf_log_loader,
                .store = &node_det5_table_store,
            },
            MAP_SLOTS_DET5_BUILD,
        ),
    },
};

pub const node_det5_shared_bf16_policy: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_det5_shared_bf16_policy",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_DET5,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "shared", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "gate", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = DET5_K_OUT,
        .cpp_symbol = "Det5SharedBf16PolicyHook",
        .cpp_header = "nax_int8/moe_det5_finalize_core.qkh.hpp",
    },
    refRouterStub,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_det5_no_shared_policy: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_det5_no_shared_policy",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_DET5,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{},
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = DET5_K_OUT,
        .cpp_symbol = "Det5NoSharedPolicyHook",
        .cpp_header = "nax_int8/moe_det5_finalize_core.qkh.hpp",
    },
    refRouterStub,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_det5_acc_shared_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_det5_acc_shared_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_DET5,
        .type_pairs = &.{.{ .in = VT_I32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "y_acc", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "ht_key", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "ht_val", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "ovf_bloom", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "ht_stat", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .constant, .index_domain = .element } }, .required = true },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = DET5_K_OUT,
        .cpp_symbol = "Det5AccLoader",
        .cpp_header = "nax_int8/moe_det5_finalize_core.qkh.hpp",
    },
    refRouterStub,
    METAL_ONLY_BACKEND,
    null,
    &node_det5_shared_bf16_policy,
);

pub const node_det5_acc_noshared_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_det5_acc_noshared_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_DET5,
        .type_pairs = &.{.{ .in = VT_I32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "y_acc", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "ht_key", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "ht_val", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "ovf_bloom", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "ht_stat", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .constant, .index_domain = .element } }, .required = true },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = DET5_K_OUT,
        .cpp_symbol = "Det5AccLoader",
        .cpp_header = "nax_int8/moe_det5_finalize_core.qkh.hpp",
    },
    refRouterStub,
    METAL_ONLY_BACKEND,
    null,
    &node_det5_no_shared_policy,
);

pub const node_det5_out_bf16_store: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_det5_out_bf16_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_DET5,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "y", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = DET5_K_OUT,
        .cpp_symbol = "Det5OutBf16Store",
        .cpp_header = "nax_int8/moe_det5_finalize_core.qkh.hpp",
    },
    refRouterStub,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_det5_out_f32_store: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_det5_out_f32_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_DET5,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "y", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = DET5_K_OUT,
        .cpp_symbol = "Det5OutF32Store",
        .cpp_header = "nax_int8/moe_det5_finalize_core.qkh.hpp",
    },
    refRouterStub,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_nax_int8_moe_det_i32_fin_det5_shared_k2048_v8_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "nax_int8_moe_det_i32_fin_det5_shared_k2048_v8_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_DET5,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = DET5_K_OUT,
                .cpp_symbol = "MoeDetI32FinDet5Core",
                .cpp_header = "nax_int8/moe_det5_finalize_core.qkh.hpp",
            },
            DET5_OPERAND_CONSTRAINTS,
            0,
            refRouterStub,
            METAL_ONLY_BACKEND,
            .{
                .in = &node_det5_acc_shared_loader,
                .store = &node_det5_out_bf16_store,
            },
            MAP_SLOTS_DET5_FIN_BF16,
        ),
    },
};

pub const graph_nax_int8_moe_det_i32_fin_det5_k2048_v8_f32: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "nax_int8_moe_det_i32_fin_det5_k2048_v8_f32",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_DET5,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = DET5_K_OUT,
                .cpp_symbol = "MoeDetI32FinDet5Core",
                .cpp_header = "nax_int8/moe_det5_finalize_core.qkh.hpp",
            },
            DET5_OPERAND_CONSTRAINTS,
            0,
            refRouterStub,
            METAL_ONLY_BACKEND,
            .{
                .in = &node_det5_acc_noshared_loader,
                .store = &node_det5_out_f32_store,
            },
            MAP_SLOTS_DET5_FIN_F32,
        ),
    },
};

pub const node_bf16_act_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_bf16_act_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILES_GEMV,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{
                .name = "x_in",
                .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } },
                .required = true,
            },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "Bf16DenseActLoader",
        .cpp_header = "nax_int8/nax_int8_gemv_core.qkh.hpp",
    },
    refActLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

const TILES_GEMV_INLROT_M1 = [_]c.TileShape{
    .{ .m = 1, .n = 16, .k = 256 },
};

pub const node_bf16_inline_fwht256_act_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_bf16_inline_fwht256_act_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILES_GEMV_INLROT_M1,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{
                .name = "x_in",
                .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } },
                .required = true,
            },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "Bf16InlineFwht256ActLoader",
        .cpp_header = "nax_int8/nax_int8_inline_fwht_act.qkh.hpp",
    },
    refActLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_int8_weight_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_tile_weight_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILES_GEMV,
        .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{
                .name = "w_q",
                .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } },
                .required = true,
            },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "Int8TileWeightLoader",
        .cpp_header = "nax_int8/nax_int8_gemv_core.qkh.hpp",
    },
    refWeightLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

fn makeHintV2WeightLoaderNode(comptime id: []const u8, comptime cpp_symbol: []const u8) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .tile_2d,
            .supported_tiles = &TILES_GEMV,
            .type_pairs = &.{.{ .in = VT_U8, .out = VT_U8 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                .{
                    .name = "w_q",
                    .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .tile } },
                    .required = true,
                },
                .{
                    .name = "w_ms",
                    .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .group } },
                    .required = true,
                },
            },
            .needs_context = COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 256,
            .cpp_symbol = cpp_symbol,
            .cpp_header = "nax_int8/nax_int8_gemv_core.qkh.hpp",
        },
        refWeightLoader,
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

pub const node_hint4v2_weight_loader = makeHintV2WeightLoaderNode("nax_int8_hint4v2_gemv_weight_loader", "Hint4v2GemvWeightLoader");
pub const node_hint5v2_weight_loader = makeHintV2WeightLoaderNode("nax_int8_hint5v2_gemv_weight_loader", "Hint5v2GemvWeightLoader");
pub const node_hint6v2_weight_loader = makeHintV2WeightLoaderNode("nax_int8_hint6v2_gemv_weight_loader", "Hint6v2GemvWeightLoader");

pub const node_w8a16_b256f_fold: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_w8a16_b256f_scale_fold",
    .{
        .role = .k_fold,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILES_GEMV,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{
                .name = "w_s",
                .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } },
                .required = true,
            },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "W8a16B256fScaleFold",
        .cpp_header = "nax_int8/nax_int8_gemv_core.qkh.hpp",
    },
    refKFold,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_nax_store_bf16: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_store_bf16",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILES_GEMV,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{
                .name = "y_out",
                .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } },
                .required = true,
            },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "NaxStoreBf16",
        .cpp_header = "nax_int8/nax_int8_gemv_core.qkh.hpp",
    },
    refStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_nax_store_f32: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_store_f32",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILES_GEMV,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{
                .name = "y_out",
                .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } },
                .required = true,
            },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "NaxStoreF32",
        .cpp_header = "nax_int8/nax_int8_gemv_core.qkh.hpp",
    },
    refStoreF32,
    METAL_ONLY_BACKEND,
    null,
    null,
);

const GEMV_SLOTS_BF16: tree.GemvSlotContracts = .{
    .act_prepass = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILES_GEMV,
        .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .act = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILES_GEMV,
        .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .weight = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILES_GEMV,
        .accepted_type_pairs = &.{
            .{ .in = VT_I8, .out = VT_I8 },
            .{ .in = VT_U8, .out = VT_U8 },
        },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .k_fold = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILES_GEMV,
        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILES_GEMV,
        .accepted_type_pairs = &.{
            .{ .in = VT_F32, .out = VT_BF16 },
            .{ .in = VT_F32, .out = VT_F32 },
        },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

fn makeGemvGraphWithActAndWeight(
    comptime id: []const u8,
    comptime bm: u32,
    comptime bn: u32,
    comptime act_node: *const tree.KernelNode,
    comptime weight_node: *const tree.KernelNode,
    comptime store_node: *const tree.KernelNode,
) tree.Graph {
    return .{
        .single = .{
            .gemv = tree.GemvCore.init(
                id,
                .{
                    .role = .core_gemv,
                    .in_arity = 2,
                    .out_arity = 1,
                    .granularity = .tile_2d,
                    .supported_tiles = &.{.{ .m = bm, .n = bn, .k = 256 }},
                    .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        .{ .name = "m_dim", .spec = .scalar_u32, .required = true },
                        .{ .name = "n_dim", .spec = .scalar_u32, .required = true },
                        .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = bm,
                    .block_k = 256,
                    .cpp_symbol = "NaxInt8GemvCore",
                    .cpp_header = "nax_int8/nax_int8_gemv_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                refGemvCore,
                METAL_ONLY_BACKEND,
                .{
                    .act_prepass = null,
                    .act = act_node,
                    .weight = weight_node,
                    .k_fold = &node_w8a16_b256f_fold,
                    .store = store_node,
                },
                GEMV_SLOTS_BF16,
            ).withFnConstParams(&.{ "n_dim", "k_dim" }),
        },
    };
}

fn makeGemvGraphWithWeight(
    comptime id: []const u8,
    comptime bm: u32,
    comptime bn: u32,
    comptime weight_node: *const tree.KernelNode,
    comptime store_node: *const tree.KernelNode,
) tree.Graph {
    return makeGemvGraphWithActAndWeight(id, bm, bn, &node_bf16_act_loader, weight_node, store_node);
}

pub const graph_nax_int8_gemv_inlrot_i8_b256f_fast1_m1_bf16: tree.Graph =
    makeGemvGraphWithActAndWeight(
        "nax_int8_gemv_inlrot_i8_b256f_fast1_m1_bf16",
        1,
        16,
        &node_bf16_inline_fwht256_act_loader,
        &node_int8_weight_loader,
        &node_nax_store_bf16,
    );

fn makeGemvGraph(
    comptime id: []const u8,
    comptime bm: u32,
    comptime bn: u32,
    comptime store_node: *const tree.KernelNode,
) tree.Graph {
    return makeGemvGraphWithWeight(id, bm, bn, &node_int8_weight_loader, store_node);
}

// ── PR #8: Prefill INT8 MoE Router (`L132`, `L300`/`L751`, `L301`/`L752`),
//           HINT8 B256 Route (`L369`, `L159`, `L160`, `L161`), and
//           HINT4L Parallel Route (`L303`, `L313`, `L314`) ───────────────────

const TILES_PREFILL_ROUTER = [_]c.TileShape{.{ .m = PREFILL_ROUTER_BM, .n = SUPPORTED_EXPERTS, .k = SUPPORTED_K_OUT }};
const TILES_ROUTE_B256 = [_]c.TileShape{.{ .m = 1, .n = SUPPORTED_EXPERTS, .k = ROUTE_B256_SINGLE_TG_MAX_PAIRS }};
const TILES_ROUTE_PAR = [_]c.TileShape{.{ .m = 1, .n = SUPPORTED_EXPERTS, .k = ROUTE_PAR_MAX_PAIRS }};

fn refPrefillRouterSort(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_int8_prefill_router_sort");
}

pub const node_splitk1_policy_hook: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_splitk1_policy_hook",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_PREFILL_ROUTER,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{},
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = PREFILL_ROUTER_BM,
        .block_k = SUPPORTED_K_OUT,
        .cpp_symbol = "SplitK1PolicyHook",
        .cpp_header = "nax_int8/moe_router_prefill_i8_core.qkh.hpp",
    },
    refPrefillRouterSort,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_splitk4_policy_hook: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_splitk4_policy_hook",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_PREFILL_ROUTER,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{},
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = PREFILL_ROUTER_BM,
        .block_k = SUPPORTED_K_OUT,
        .cpp_symbol = "SplitK4PolicyHook",
        .cpp_header = "nax_int8/moe_router_prefill_i8_core.qkh.hpp",
    },
    refPrefillRouterSort,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_router_prefill_i8_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_router_prefill_i8_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_PREFILL_ROUTER,
        .type_pairs = &.{.{ .in = VT_I8, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "xq", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "xs", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "wr_q", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "wr_s", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "wsg_rot", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .col } }, .required = true },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = PREFILL_ROUTER_BM,
        .block_k = SUPPORTED_K_OUT,
        .cpp_symbol = "RouterPrefillI8Loader",
        .cpp_header = "nax_int8/moe_router_prefill_i8_core.qkh.hpp",
    },
    refPrefillRouterSort,
    METAL_ONLY_BACKEND,
    null,
    null,
);

fn makeSplitNGemmLoader(comptime id: []const u8, comptime hook: *const tree.KernelNode) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_PREFILL_ROUTER,
            .type_pairs = &.{.{ .in = VT_I8, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                .{ .name = "xq", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .row } }, .required = true },
                .{ .name = "xs", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                .{ .name = "wr_q", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                .{ .name = "wr_s", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            },
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = PREFILL_ROUTER_BM,
            .block_k = SUPPORTED_K_OUT,
            .cpp_symbol = "RouterSplitNGemmI8Loader",
            .cpp_header = "nax_int8/moe_router_prefill_i8_core.qkh.hpp",
        },
        refPrefillRouterSort,
        METAL_ONLY_BACKEND,
        null,
        hook,
    );
}

pub const node_router_splitn_gemm_sk1_loader = makeSplitNGemmLoader("nax_int8_router_splitn_gemm_sk1_loader", &node_splitk1_policy_hook);
pub const node_router_splitn_gemm_sk4_loader = makeSplitNGemmLoader("nax_int8_router_splitn_gemm_sk4_loader", &node_splitk4_policy_hook);

fn makeSplitNSoftmaxLoader(comptime id: []const u8, comptime hook: *const tree.KernelNode) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_PREFILL_ROUTER,
            .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                .{ .name = "logits", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
                .{ .name = "xq", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .row } }, .required = true },
                .{ .name = "xs", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                .{ .name = "wsg_rot", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .col } }, .required = true },
            },
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = PREFILL_ROUTER_BM,
            .block_k = SUPPORTED_K_OUT,
            .cpp_symbol = "RouterSplitNSoftmaxI8Loader",
            .cpp_header = "nax_int8/moe_router_prefill_i8_core.qkh.hpp",
        },
        refPrefillRouterSort,
        METAL_ONLY_BACKEND,
        null,
        hook,
    );
}

pub const node_router_splitn_softmax_sk1_loader = makeSplitNSoftmaxLoader("nax_int8_router_splitn_softmax_sk1_loader", &node_splitk1_policy_hook);
pub const node_router_splitn_softmax_sk4_loader = makeSplitNSoftmaxLoader("nax_int8_router_splitn_softmax_sk4_loader", &node_splitk4_policy_hook);

pub const node_router_logits_f32_store: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_router_logits_f32_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_PREFILL_ROUTER,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "logits", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = PREFILL_ROUTER_BM,
        .block_k = SUPPORTED_K_OUT,
        .cpp_symbol = "RouterLogitsF32Store",
        .cpp_header = "nax_int8/moe_router_prefill_i8_core.qkh.hpp",
    },
    refPrefillRouterSort,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_router_prefill_topk_gate_store: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_router_prefill_topk_gate_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_PREFILL_ROUTER,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "inds", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "scores", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "sg_logit", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = PREFILL_ROUTER_BM,
        .block_k = SUPPORTED_K_OUT,
        .cpp_symbol = "RouterPrefillTopkGateStore",
        .cpp_header = "nax_int8/moe_router_prefill_i8_core.qkh.hpp",
    },
    refPrefillRouterSort,
    METAL_ONLY_BACKEND,
    null,
    null,
);

const MAP_SLOTS_PREFILL_ROUTER: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_PREFILL_ROUTER,
        .accepted_type_pairs = &.{
            .{ .in = VT_I8, .out = VT_F32 },
            .{ .in = VT_F32, .out = VT_F32 },
        },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_PREFILL_ROUTER,
        .accepted_type_pairs = &.{
            .{ .in = VT_F32, .out = VT_F32 },
            .{ .in = VT_F32, .out = VT_BF16 },
        },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

pub const graph_nax_int8_moe_router_topk_gate_prefill_i8_k2048_e256_k8_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "nax_int8_moe_router_topk_gate_prefill_i8_k2048_e256_k8_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_PREFILL_ROUTER,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = PREFILL_ROUTER_BM,
                .block_k = SUPPORTED_K_OUT,
                .cpp_symbol = "MoeRouterTopkGatePrefillI8Core",
                .cpp_header = "nax_int8/moe_router_prefill_i8_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            16384,
            refPrefillRouterSort,
            METAL_ONLY_BACKEND,
            .{
                .in = &node_router_prefill_i8_loader,
                .store = &node_router_prefill_topk_gate_store,
            },
            MAP_SLOTS_PREFILL_ROUTER,
        ),
    },
};

fn makeRouterSplitNGemmGraph(comptime id: []const u8, comptime loader: *const tree.KernelNode, comptime smem: u32) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILES_PREFILL_ROUTER,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = PREFILL_ROUTER_BM,
                    .block_k = SUPPORTED_K_OUT,
                    .cpp_symbol = "MoeRouterSplitNGemmI8Core",
                    .cpp_header = "nax_int8/moe_router_prefill_i8_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                smem,
                refPrefillRouterSort,
                METAL_ONLY_BACKEND,
                .{
                    .in = loader,
                    .store = &node_router_logits_f32_store,
                },
                MAP_SLOTS_PREFILL_ROUTER,
            ),
        },
    };
}

pub const graph_nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk4 =
    makeRouterSplitNGemmGraph("nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk4", &node_router_splitn_gemm_sk4_loader, 512);
pub const graph_nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk1 =
    makeRouterSplitNGemmGraph("nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk1", &node_router_splitn_gemm_sk1_loader, 2048);

fn makeRouterSplitNSoftmaxGraph(comptime id: []const u8, comptime loader: *const tree.KernelNode) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILES_PREFILL_ROUTER,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = PREFILL_ROUTER_BM,
                    .block_k = SUPPORTED_K_OUT,
                    .cpp_symbol = "MoeRouterSplitNSoftmaxI8Core",
                    .cpp_header = "nax_int8/moe_router_prefill_i8_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                0,
                refPrefillRouterSort,
                METAL_ONLY_BACKEND,
                .{
                    .in = loader,
                    .store = &node_router_prefill_topk_gate_store,
                },
                MAP_SLOTS_PREFILL_ROUTER,
            ),
        },
    };
}

pub const graph_nax_int8_moe_router_splitn_softmax_i8_k2048_e256_k8_sk4_bf16 =
    makeRouterSplitNSoftmaxGraph("nax_int8_moe_router_splitn_softmax_i8_k2048_e256_k8_sk4_bf16", &node_router_splitn_softmax_sk4_loader);
pub const graph_nax_int8_moe_router_splitn_softmax_i8_k2048_e256_k8_sk1_bf16 =
    makeRouterSplitNSoftmaxGraph("nax_int8_moe_router_splitn_softmax_i8_k2048_e256_k8_sk1_bf16", &node_router_splitn_softmax_sk1_loader);

// ── HINT8 B256 Prefill Route (`L369`, `L159`, `L160`, `L161`) ────────────────

pub const node_route_b256_inds_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_route_b256_inds_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_ROUTE_B256,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "inds", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = ROUTE_B256_SINGLE_TG_MAX_PAIRS,
        .cpp_symbol = "RouteB256IndsLoader",
        .cpp_header = "nax_int8/moe_route_b256_core.qkh.hpp",
    },
    refPrefillRouterSort,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_route_b256_tg_cnt_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_route_b256_tg_cnt_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_ROUTE_B256,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "tg_cnt", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = ROUTE_B256_SINGLE_TG_MAX_PAIRS,
        .cpp_symbol = "RouteB256TgCntLoader",
        .cpp_header = "nax_int8/moe_route_b256_core.qkh.hpp",
    },
    refPrefillRouterSort,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_route_b256_scatter_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_route_b256_scatter_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_ROUTE_B256,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "inds", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "tg_base", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "sg_off", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = ROUTE_B256_SINGLE_TG_MAX_PAIRS,
        .cpp_symbol = "RouteB256ScatterLoader",
        .cpp_header = "nax_int8/moe_route_b256_core.qkh.hpp",
    },
    refPrefillRouterSort,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_route_tiles_b256_store: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_route_tiles_b256_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_ROUTE_B256,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "tiles", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "tcount", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "rmap", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "order", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = ROUTE_B256_SINGLE_TG_MAX_PAIRS,
        .cpp_symbol = "RouteTilesB256Store",
        .cpp_header = "nax_int8/moe_route_b256_core.qkh.hpp",
    },
    refPrefillRouterSort,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_route_hist_b256_store: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_route_hist_b256_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_ROUTE_B256,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "tg_cnt", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "sg_off", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = ROUTE_B256_SINGLE_TG_MAX_PAIRS,
        .cpp_symbol = "RouteHistB256Store",
        .cpp_header = "nax_int8/moe_route_b256_core.qkh.hpp",
    },
    refPrefillRouterSort,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_route_scan_b256_store: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_route_scan_b256_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_ROUTE_B256,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "tiles", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "tcount", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "tg_base", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = ROUTE_B256_SINGLE_TG_MAX_PAIRS,
        .cpp_symbol = "RouteScanB256Store",
        .cpp_header = "nax_int8/moe_route_b256_core.qkh.hpp",
    },
    refPrefillRouterSort,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_route_scatter_b256_store: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_route_scatter_b256_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_ROUTE_B256,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "rmap", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "order", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = ROUTE_B256_SINGLE_TG_MAX_PAIRS,
        .cpp_symbol = "RouteScatterB256Store",
        .cpp_header = "nax_int8/moe_route_b256_core.qkh.hpp",
    },
    refPrefillRouterSort,
    METAL_ONLY_BACKEND,
    null,
    null,
);

const MAP_SLOTS_ROUTE_B256: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_ROUTE_B256,
        .accepted_type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_ROUTE_B256,
        .accepted_type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

const SMEM_ROUTE_TILES_B256 = [_]c.SmemArrayDecl{
    .{ .name = "sg_cnt", .elem_type = .atomic_u32, .count = 16 * 256 },
    .{ .name = "sort_cnt", .elem_type = .u32, .count = 256 },
    .{ .name = "sort_ex", .elem_type = .u32, .count = 256 },
    .{ .name = "warp_e", .elem_type = .u32, .count = 8 },
    .{ .name = "warp_t", .elem_type = .u32, .count = 8 },
};

const SMEM_ROUTE_HIST_SCATTER_B256 = [_]c.SmemArrayDecl{
    .{ .name = "sg_cnt", .elem_type = .atomic_u32, .count = 16 * 256 },
};

const SMEM_ROUTE_SCAN_B256 = [_]c.SmemArrayDecl{
    .{ .name = "sort_cnt", .elem_type = .u32, .count = 256 },
    .{ .name = "sort_ex", .elem_type = .u32, .count = 256 },
    .{ .name = "warp_e", .elem_type = .u32, .count = 8 },
    .{ .name = "warp_t", .elem_type = .u32, .count = 8 },
};

pub const graph_nax_int8_moe_route_tiles_b256_e256_k8_bm64: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initTypedSmem(
            "nax_int8_moe_route_tiles_b256_e256_k8_bm64",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_ROUTE_B256,
                .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{.{ .name = "total_pairs", .spec = .scalar_u32, .required = true }},
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = ROUTE_B256_SINGLE_TG_MAX_PAIRS,
                .cpp_symbol = "MoeRouteTilesB256Core",
                .cpp_header = "nax_int8/moe_route_b256_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            &SMEM_ROUTE_TILES_B256,
            .minimal_tidx,
            refPrefillRouterSort,
            METAL_ONLY_BACKEND,
            .{ .in = &node_route_b256_inds_loader, .store = &node_route_tiles_b256_store },
            MAP_SLOTS_ROUTE_B256,
        ),
    },
};

pub const graph_nax_int8_moe_route_hist_b256_e256_ntg16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initTypedSmem(
            "nax_int8_moe_route_hist_b256_e256_ntg16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_ROUTE_B256,
                .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{.{ .name = "total_pairs", .spec = .scalar_u32, .required = true }},
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = ROUTE_B256_SINGLE_TG_MAX_PAIRS,
                .cpp_symbol = "MoeRouteHistB256Core",
                .cpp_header = "nax_int8/moe_route_b256_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            &SMEM_ROUTE_HIST_SCATTER_B256,
            .minimal_tidx,
            refPrefillRouterSort,
            METAL_ONLY_BACKEND,
            .{ .in = &node_route_b256_inds_loader, .store = &node_route_hist_b256_store },
            MAP_SLOTS_ROUTE_B256,
        ),
    },
};

pub const graph_nax_int8_moe_route_scan_b256_e256_bm64_ntg16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initTypedSmem(
            "nax_int8_moe_route_scan_b256_e256_bm64_ntg16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_ROUTE_B256,
                .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{},
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = ROUTE_B256_SINGLE_TG_MAX_PAIRS,
                .cpp_symbol = "MoeRouteScanB256Core",
                .cpp_header = "nax_int8/moe_route_b256_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            &SMEM_ROUTE_SCAN_B256,
            .minimal_tidx,
            refPrefillRouterSort,
            METAL_ONLY_BACKEND,
            .{ .in = &node_route_b256_tg_cnt_loader, .store = &node_route_scan_b256_store },
            MAP_SLOTS_ROUTE_B256,
        ),
    },
};

pub const graph_nax_int8_moe_route_scatter_b256_e256_k8_ntg16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initTypedSmem(
            "nax_int8_moe_route_scatter_b256_e256_k8_ntg16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_ROUTE_B256,
                .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{.{ .name = "total_pairs", .spec = .scalar_u32, .required = true }},
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = ROUTE_B256_SINGLE_TG_MAX_PAIRS,
                .cpp_symbol = "MoeRouteScatterB256Core",
                .cpp_header = "nax_int8/moe_route_b256_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            &SMEM_ROUTE_HIST_SCATTER_B256,
            .minimal_tidx,
            refPrefillRouterSort,
            METAL_ONLY_BACKEND,
            .{ .in = &node_route_b256_scatter_loader, .store = &node_route_scatter_b256_store },
            MAP_SLOTS_ROUTE_B256,
        ),
    },
};

// ── HINT4L Parallel Prefill Route (`L303`, `L313`, `L314`) ──────────────────

pub const node_route_par_single_pass_hook: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_route_par_single_pass_hook",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_ROUTE_PAR,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{},
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = ROUTE_PAR_MAX_PAIRS,
        .cpp_symbol = "RouteParSinglePassHook",
        .cpp_header = "nax_int8/moe_route_par_core.qkh.hpp",
    },
    refPrefillRouterSort,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_route_par_two_pass_hook: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_route_par_two_pass_hook",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_ROUTE_PAR,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{},
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = ROUTE_PAR_MAX_PAIRS,
        .cpp_symbol = "RouteParTwoPassHook",
        .cpp_header = "nax_int8/moe_route_par_core.qkh.hpp",
    },
    refPrefillRouterSort,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_route_par_inds_pass1_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_route_par_inds_pass1_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_ROUTE_PAR,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "inds", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = ROUTE_PAR_MAX_PAIRS,
        .cpp_symbol = "RouteParIndsLoader",
        .cpp_header = "nax_int8/moe_route_par_core.qkh.hpp",
    },
    refPrefillRouterSort,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_route_par_inds_fast_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_route_par_inds_fast_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_ROUTE_PAR,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "inds", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = ROUTE_PAR_MAX_PAIRS,
        .cpp_symbol = "RouteParIndsLoader",
        .cpp_header = "nax_int8/moe_route_par_core.qkh.hpp",
    },
    refPrefillRouterSort,
    METAL_ONLY_BACKEND,
    null,
    &node_route_par_single_pass_hook,
);

pub const node_route_par_pass2_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_route_par_pass2_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_ROUTE_PAR,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "inds", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "local_rank", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "block_hist", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = ROUTE_PAR_MAX_PAIRS,
        .cpp_symbol = "RouteParPass2Loader",
        .cpp_header = "nax_int8/moe_route_par_core.qkh.hpp",
    },
    refPrefillRouterSort,
    METAL_ONLY_BACKEND,
    null,
    &node_route_par_two_pass_hook,
);

pub const node_route_par_pass1_store: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_route_par_pass1_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_ROUTE_PAR,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "local_rank", .spec = .{ .buffer_wo = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "block_hist", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = ROUTE_PAR_MAX_PAIRS,
        .cpp_symbol = "RouteParPass1Store",
        .cpp_header = "nax_int8/moe_route_par_core.qkh.hpp",
    },
    refPrefillRouterSort,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_route_par_inv_store: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_route_par_inv_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_ROUTE_PAR,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "sorted_pair", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "rmap", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "tiles", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "tile_meta", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "inv_pair", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = ROUTE_PAR_MAX_PAIRS,
        .cpp_symbol = "RouteParInvStore",
        .cpp_header = "nax_int8/moe_route_par_core.qkh.hpp",
    },
    refPrefillRouterSort,
    METAL_ONLY_BACKEND,
    null,
    null,
);

const MAP_SLOTS_ROUTE_PAR: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_ROUTE_PAR,
        .accepted_type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_ROUTE_PAR,
        .accepted_type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

pub const graph_nax_int8_moe_route_par_pass1_e256: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "nax_int8_moe_route_par_pass1_e256",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_ROUTE_PAR,
                .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{.{ .name = "total_pairs", .spec = .scalar_u32, .required = true }},
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = ROUTE_PAR_MAX_PAIRS,
                .cpp_symbol = "MoeRouteParPass1Core",
                .cpp_header = "nax_int8/moe_route_par_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            8192,
            refPrefillRouterSort,
            METAL_ONLY_BACKEND,
            .{ .in = &node_route_par_inds_pass1_loader, .store = &node_route_par_pass1_store },
            MAP_SLOTS_ROUTE_PAR,
        ),
    },
};

fn makeRouteParGraph(comptime id: []const u8, comptime loader: *const tree.KernelNode, comptime smem: u32) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILES_ROUTE_PAR,
                    .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{.{ .name = "total_pairs", .spec = .scalar_u32, .required = true }},
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = ROUTE_PAR_MAX_PAIRS,
                    .cpp_symbol = "MoeRouteParCore",
                    .cpp_header = "nax_int8/moe_route_par_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                smem,
                refPrefillRouterSort,
                METAL_ONLY_BACKEND,
                .{ .in = loader, .store = &node_route_par_inv_store },
                MAP_SLOTS_ROUTE_PAR,
            ),
        },
    };
}

const SMEM_ROUTE_PAR_FAST = [_]c.SmemArrayDecl{
    .{ .name = "masks", .elem_type = .atomic_u32, .count = 16 * 256 },
    .{ .name = "exp_off", .elem_type = .u32, .count = 256 },
    .{ .name = "w_pair", .elem_type = .u32, .count = 8 },
    .{ .name = "w_tbig", .elem_type = .u32, .count = 8 },
    .{ .name = "w_tsml", .elem_type = .u32, .count = 8 },
    .{ .name = "w_act", .elem_type = .u32, .count = 8 },
};

pub const graph_nax_int8_moe_route_par_fast_inv_e256_bm32_k8_h17: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initTypedSmem(
            "nax_int8_moe_route_par_fast_inv_e256_bm32_k8_h17",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_ROUTE_PAR,
                .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{.{ .name = "total_pairs", .spec = .scalar_u32, .required = true }},
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = ROUTE_PAR_MAX_PAIRS,
                .cpp_symbol = "MoeRouteParFastCore",
                .cpp_header = "nax_int8/moe_route_par_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            &SMEM_ROUTE_PAR_FAST,
            .minimal_tidx,
            refPrefillRouterSort,
            METAL_ONLY_BACKEND,
            .{ .in = &node_route_par_inds_fast_loader, .store = &node_route_par_inv_store },
            MAP_SLOTS_ROUTE_PAR,
        ),
    },
};
pub const graph_nax_int8_moe_route_par_pass2_inv_e256_bm32_k8_h17 =
    makeRouteParGraph("nax_int8_moe_route_par_pass2_inv_e256_bm32_k8_h17", &node_route_par_pass2_loader, 1152);

// ── Prefill Coop B256 Stage-1 (L157, L315) & Stage-2 DET5 (L187, L213) ───────

const refCoopB256 = refPrefillRouterSort;

const TILES_COOP_S1 = [_]c.TileShape{.{ .m = COOP_S1_BM, .n = COOP_S1_BN, .k = COOP_S1_BK }};
const TILES_COOP_S2 = [_]c.TileShape{
    .{ .m = 32, .n = COOP_S2_BN, .k = COOP_S2_FG },
    .{ .m = 64, .n = COOP_S2_BN, .k = COOP_S2_FG },
};

pub const node_coop_s1_single_w_hook: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_coop_s1_single_w_hook",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_COOP_S1,
        .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{},
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = COOP_S1_BM,
        .block_k = SUPPORTED_K_OUT,
        .cpp_symbol = "Stage1SingleWeightHook",
        .cpp_header = "nax_int8/moe_coop_stage1_b256_core.qkh.hpp",
    },
    refCoopB256,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_coop_s1_split_w_hook: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_coop_s1_split_w_hook",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_COOP_S1,
        .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{},
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = COOP_S1_BM,
        .block_k = SUPPORTED_K_OUT,
        .cpp_symbol = "Stage1SplitWeightHook",
        .cpp_header = "nax_int8/moe_coop_stage1_b256_core.qkh.hpp",
    },
    refCoopB256,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_coop_s1_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_coop_s1_loader",
    .{
        .role = .hook_prologue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_COOP_S1,
        .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "xq", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "w_gu", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "xs", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "ws_gu", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "tiles", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "tcount", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .constant, .index_domain = .flat_param } }, .required = true },
            .{ .name = "rmap", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = COOP_S1_BM,
        .block_k = SUPPORTED_K_OUT,
        .cpp_symbol = "MoeCoopStage1Loader",
        .cpp_header = "nax_int8/moe_coop_stage1_b256_core.qkh.hpp",
    },
    refCoopB256,
    METAL_ONLY_BACKEND,
    null,
    &node_coop_s1_single_w_hook,
);

pub const node_coop_s1_splitw_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_coop_s1_splitw_loader",
    .{
        .role = .hook_prologue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_COOP_S1,
        .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "xq", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "w_lo", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "w_hi", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "xs", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "ws_gu", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "tiles", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "tcount", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .constant, .index_domain = .flat_param } }, .required = true },
            .{ .name = "rmap", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = COOP_S1_BM,
        .block_k = SUPPORTED_K_OUT,
        .cpp_symbol = "MoeCoopStage1SplitWLoader",
        .cpp_header = "nax_int8/moe_coop_stage1_b256_core.qkh.hpp",
    },
    refCoopB256,
    METAL_ONLY_BACKEND,
    null,
    &node_coop_s1_split_w_hook,
);

pub const node_coop_s1_hint4l_hook: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_coop_s1_hint4l_kouter_hook",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_COOP_S1,
        .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{},
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = COOP_S1_BM,
        .block_k = SUPPORTED_K_OUT,
        .cpp_symbol = "Stage1Hint4lKOuterWeightHook",
        .cpp_header = "nax_int8/moe_coop_stage1_b256_core.qkh.hpp",
    },
    refCoopB256,
    METAL_ONLY_BACKEND,
    null,
    null,
);

fn makeCoopS1Hint4WeightHook(comptime id: []const u8, comptime sym: []const u8) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_COOP_S1,
            .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{},
            .needs_context = c.ContextMask.empty,
            .load_schedule = .default,
            .block_m = COOP_S1_BM,
            .block_k = SUPPORTED_K_OUT,
            .cpp_symbol = sym,
            .cpp_header = "nax_int8/moe_coop_stage1_b256_core.qkh.hpp",
        },
        refCoopB256,
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

pub const node_coop_s1_hint4v2_s16d16_hook = makeCoopS1Hint4WeightHook(
    "nax_int8_coop_s1_hint4v2_s16d16_kouter_hook",
    "Stage1Hint4v2S16D16KOuterWeightHook",
);
pub const node_coop_s1_hint2v2_g8m5_hook = makeCoopS1Hint4WeightHook(
    "nax_int8_coop_s1_hint2v2_g8m5_kouter_hook",
    "Stage1Hint2v2G8M5KOuterWeightHook",
);
pub const node_coop_s1_hint5v2_s16d16_hook = makeCoopS1Hint4WeightHook(
    "nax_int8_coop_s1_hint5v2_s16d16_kouter_hook",
    "Stage1Hint5v2S16D16KOuterWeightHook",
);
pub const node_coop_s1_hint6v2_s16d16_hook = makeCoopS1Hint4WeightHook(
    "nax_int8_coop_s1_hint6v2_s16d16_kouter_hook",
    "Stage1Hint6v2S16D16KOuterWeightHook",
);
pub const node_coop_s1_hint3v2_s16d16_hook = makeCoopS1Hint4WeightHook(
    "nax_int8_coop_s1_hint3v2_s16d16_kouter_hook",
    "Stage1Hint3v2S16D16KOuterWeightHook",
);

const COOP_S1_HINT4L_LOADER_OPERANDS = [_]c.OperandDecl{
    .{ .name = "xq", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "w_gu_pack", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "ms_gu", .spec = .{ .buffer_ro = .{ .value_type = VT_U64, .addr_space = .device_global, .index_domain = .group } }, .required = true },
    .{ .name = "xs", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
    .{ .name = "ws_gu", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
    .{ .name = "tiles", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "tcount", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .constant, .index_domain = .flat_param } }, .required = true },
    .{ .name = "rmap", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
};

const COOP_S1_HINT4V2_M8_LOADER_OPERANDS = [_]c.OperandDecl{
    .{ .name = "xq", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "w_gu_pack", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "ms_gu", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .group } }, .required = true },
    .{ .name = "xs", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
    .{ .name = "ws_gu", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
    .{ .name = "tiles", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "tcount", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .constant, .index_domain = .flat_param } }, .required = true },
    .{ .name = "rmap", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
};

fn makeCoopS1Hint4Loader(
    comptime id: []const u8,
    comptime sym: []const u8,
    comptime ops: []const c.OperandDecl,
    comptime hook: *const tree.KernelNode,
) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .hook_prologue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_COOP_S1,
            .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = ops,
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = COOP_S1_BM,
            .block_k = SUPPORTED_K_OUT,
            .cpp_symbol = sym,
            .cpp_header = "nax_int8/moe_coop_stage1_b256_core.qkh.hpp",
        },
        refCoopB256,
        METAL_ONLY_BACKEND,
        null,
        hook,
    );
}

pub const node_coop_s1_hint4l_ko32_f2_loader = makeCoopS1Hint4Loader(
    "nax_int8_coop_s1_hint4l_ko32_f2_loader",
    "MoeCoopStage1Hint4lKo32F2Loader",
    &COOP_S1_HINT4L_LOADER_OPERANDS,
    &node_coop_s1_hint4l_hook,
);
pub const node_coop_s1_hint4l_ko64_f1_loader = makeCoopS1Hint4Loader(
    "nax_int8_coop_s1_hint4l_ko64_f1_loader",
    "MoeCoopStage1Hint4lKo64F1Loader",
    &COOP_S1_HINT4L_LOADER_OPERANDS,
    &node_coop_s1_hint4l_hook,
);
pub const node_coop_s1_hint4v2_s16d16_ko32_f2_loader = makeCoopS1Hint4Loader(
    "nax_int8_coop_s1_hint4v2_s16d16_ko32_f2_loader",
    "MoeCoopStage1Hint4lKo32F2Loader",
    &COOP_S1_HINT4V2_M8_LOADER_OPERANDS,
    &node_coop_s1_hint4v2_s16d16_hook,
);
pub const node_coop_s1_hint4v2_s16d16_ko64_f1_loader = makeCoopS1Hint4Loader(
    "nax_int8_coop_s1_hint4v2_s16d16_ko64_f1_loader",
    "MoeCoopStage1Hint4lKo64F1Loader",
    &COOP_S1_HINT4V2_M8_LOADER_OPERANDS,
    &node_coop_s1_hint4v2_s16d16_hook,
);
pub const node_coop_s1_hint2v2_g8m5_ko32_f2_loader = makeCoopS1Hint4Loader(
    "nax_int8_coop_s1_hint2v2_g8m5_ko32_f2_loader",
    "MoeCoopStage1Hint4lKo32F2Loader",
    &COOP_S1_HINT4V2_M8_LOADER_OPERANDS,
    &node_coop_s1_hint2v2_g8m5_hook,
);
pub const node_coop_s1_hint2v2_g8m5_ko64_f1_loader = makeCoopS1Hint4Loader(
    "nax_int8_coop_s1_hint2v2_g8m5_ko64_f1_loader",
    "MoeCoopStage1Hint4lKo64F1Loader",
    &COOP_S1_HINT4V2_M8_LOADER_OPERANDS,
    &node_coop_s1_hint2v2_g8m5_hook,
);
pub const node_coop_s1_hint5v2_s16d16_ko32_f2_loader = makeCoopS1Hint4Loader(
    "nax_int8_coop_s1_hint5v2_s16d16_ko32_f2_loader",
    "MoeCoopStage1Hint4lKo32F2Loader",
    &COOP_S1_HINT4V2_M8_LOADER_OPERANDS,
    &node_coop_s1_hint5v2_s16d16_hook,
);
pub const node_coop_s1_hint5v2_s16d16_ko64_f1_loader = makeCoopS1Hint4Loader(
    "nax_int8_coop_s1_hint5v2_s16d16_ko64_f1_loader",
    "MoeCoopStage1Hint4lKo64F1Loader",
    &COOP_S1_HINT4V2_M8_LOADER_OPERANDS,
    &node_coop_s1_hint5v2_s16d16_hook,
);
pub const node_coop_s1_hint6v2_s16d16_ko32_f2_loader = makeCoopS1Hint4Loader(
    "nax_int8_coop_s1_hint6v2_s16d16_ko32_f2_loader",
    "MoeCoopStage1Hint4lKo32F2Loader",
    &COOP_S1_HINT4V2_M8_LOADER_OPERANDS,
    &node_coop_s1_hint6v2_s16d16_hook,
);
pub const node_coop_s1_hint6v2_s16d16_ko64_f1_loader = makeCoopS1Hint4Loader(
    "nax_int8_coop_s1_hint6v2_s16d16_ko64_f1_loader",
    "MoeCoopStage1Hint4lKo64F1Loader",
    &COOP_S1_HINT4V2_M8_LOADER_OPERANDS,
    &node_coop_s1_hint6v2_s16d16_hook,
);
pub const node_coop_s1_hint3v2_s16d16_ko32_f2_loader = makeCoopS1Hint4Loader(
    "nax_int8_coop_s1_hint3v2_s16d16_ko32_f2_loader",
    "MoeCoopStage1Hint4lKo32F2Loader",
    &COOP_S1_HINT4V2_M8_LOADER_OPERANDS,
    &node_coop_s1_hint3v2_s16d16_hook,
);
pub const node_coop_s1_hint3v2_s16d16_ko64_f1_loader = makeCoopS1Hint4Loader(
    "nax_int8_coop_s1_hint3v2_s16d16_ko64_f1_loader",
    "MoeCoopStage1Hint4lKo64F1Loader",
    &COOP_S1_HINT4V2_M8_LOADER_OPERANDS,
    &node_coop_s1_hint3v2_s16d16_hook,
);

pub const node_coop_s1_store: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_coop_s1_bf16_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_COOP_S1,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "act_sw", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = COOP_S1_BM,
        .block_k = SUPPORTED_INTER,
        .cpp_symbol = "MoeCoopStage1Bf16Store",
        .cpp_header = "nax_int8/moe_coop_stage1_b256_core.qkh.hpp",
    },
    refCoopB256,
    METAL_ONLY_BACKEND,
    null,
    null,
);

const MAP_SLOTS_COOP_S1: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_COOP_S1,
        .accepted_type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = COOP_B256_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_COOP_S1,
        .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = COOP_B256_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

pub const graph_nax_int8_moe_coop_stage1_direct_b256_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "nax_int8_moe_coop_stage1_direct_b256_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_COOP_S1,
                .type_pairs = &.{.{ .in = VT_I8, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{.{ .name = "m_rows", .spec = .scalar_u32, .required = true }},
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = COOP_S1_BM,
                .block_k = SUPPORTED_K_OUT,
                .cpp_symbol = "MoeCoopStage1DirectB256Core",
                .cpp_header = "nax_int8/moe_coop_stage1_b256_core.qkh.hpp",
            },
            COOP_B256_OPERAND_CONSTRAINTS,
            COOP_S1_SMEM_BYTES,
            refCoopB256,
            METAL_ONLY_BACKEND,
            .{ .in = &node_coop_s1_loader, .store = &node_coop_s1_store },
            MAP_SLOTS_COOP_S1,
        ),
    },
};

pub const graph_nax_int8_moe_coop_stage1_direct_b256_splitw_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "nax_int8_moe_coop_stage1_direct_b256_splitw_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_COOP_S1,
                .type_pairs = &.{.{ .in = VT_I8, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                    .{ .name = "e_half", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = COOP_S1_BM,
                .block_k = SUPPORTED_K_OUT,
                .cpp_symbol = "MoeCoopStage1DirectB256Core",
                .cpp_header = "nax_int8/moe_coop_stage1_b256_core.qkh.hpp",
            },
            COOP_B256_OPERAND_CONSTRAINTS,
            COOP_S1_SMEM_BYTES,
            refCoopB256,
            METAL_ONLY_BACKEND,
            .{ .in = &node_coop_s1_splitw_loader, .store = &node_coop_s1_store },
            MAP_SLOTS_COOP_S1,
        ),
    },
};

fn makeCoopS1Hint4Graph(comptime id: []const u8, comptime loader: *const tree.KernelNode, comptime smem: u32) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILES_COOP_S1,
                    .type_pairs = &.{.{ .in = VT_I8, .out = VT_BF16 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{.{ .name = "m_rows", .spec = .scalar_u32, .required = true }},
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = COOP_S1_BM,
                    .block_k = SUPPORTED_K_OUT,
                    .cpp_symbol = "MoeCoopStage1DirectB256Core",
                    .cpp_header = "nax_int8/moe_coop_stage1_b256_core.qkh.hpp",
                },
                COOP_B256_OPERAND_CONSTRAINTS,
                smem,
                refCoopB256,
                METAL_ONLY_BACKEND,
                .{ .in = loader, .store = &node_coop_s1_store },
                MAP_SLOTS_COOP_S1,
            ),
        },
    };
}

pub const graph_nax_int8_moe_coop_stage1_hint4l_ko32_f2_b256_bf16 =
    makeCoopS1Hint4Graph("nax_int8_moe_coop_stage1_hint4l_ko32_f2_b256_bf16", &node_coop_s1_hint4l_ko32_f2_loader, COOP_S1_HINT4L_KO32_SMEM_BYTES);
pub const graph_nax_int8_moe_coop_stage1_hint4l_ko64_f1_b256_bf16 =
    makeCoopS1Hint4Graph("nax_int8_moe_coop_stage1_hint4l_ko64_f1_b256_bf16", &node_coop_s1_hint4l_ko64_f1_loader, COOP_S1_HINT4L_KO64_SMEM_BYTES);
pub const graph_nax_int8_moe_coop_stage1_hint4v2_s16d16_ko32_f2_b256_bf16 =
    makeCoopS1Hint4Graph("nax_int8_moe_coop_stage1_hint4v2_s16d16_ko32_f2_b256_bf16", &node_coop_s1_hint4v2_s16d16_ko32_f2_loader, COOP_S1_HINT4L_KO32_SMEM_BYTES);
pub const graph_nax_int8_moe_coop_stage1_hint4v2_s16d16_ko64_f1_b256_bf16 =
    makeCoopS1Hint4Graph("nax_int8_moe_coop_stage1_hint4v2_s16d16_ko64_f1_b256_bf16", &node_coop_s1_hint4v2_s16d16_ko64_f1_loader, COOP_S1_HINT4L_KO64_SMEM_BYTES);
pub const graph_nax_int8_moe_coop_stage1_hint2v2_g8m5_ko32_f2_b256_bf16 =
    makeCoopS1Hint4Graph("nax_int8_moe_coop_stage1_hint2v2_g8m5_ko32_f2_b256_bf16", &node_coop_s1_hint2v2_g8m5_ko32_f2_loader, COOP_S1_HINT4L_KO32_SMEM_BYTES);
pub const graph_nax_int8_moe_coop_stage1_hint2v2_g8m5_ko64_f1_b256_bf16 =
    makeCoopS1Hint4Graph("nax_int8_moe_coop_stage1_hint2v2_g8m5_ko64_f1_b256_bf16", &node_coop_s1_hint2v2_g8m5_ko64_f1_loader, COOP_S1_HINT4L_KO64_SMEM_BYTES);
pub const graph_nax_int8_moe_coop_stage1_hint5v2_s16d16_ko32_f2_b256_bf16 =
    makeCoopS1Hint4Graph("nax_int8_moe_coop_stage1_hint5v2_s16d16_ko32_f2_b256_bf16", &node_coop_s1_hint5v2_s16d16_ko32_f2_loader, COOP_S1_HINT4L_KO32_SMEM_BYTES);
pub const graph_nax_int8_moe_coop_stage1_hint5v2_s16d16_ko64_f1_b256_bf16 =
    makeCoopS1Hint4Graph("nax_int8_moe_coop_stage1_hint5v2_s16d16_ko64_f1_b256_bf16", &node_coop_s1_hint5v2_s16d16_ko64_f1_loader, COOP_S1_HINT4L_KO64_SMEM_BYTES);
pub const graph_nax_int8_moe_coop_stage1_hint6v2_s16d16_ko32_f2_b256_bf16 =
    makeCoopS1Hint4Graph("nax_int8_moe_coop_stage1_hint6v2_s16d16_ko32_f2_b256_bf16", &node_coop_s1_hint6v2_s16d16_ko32_f2_loader, COOP_S1_HINT4L_KO32_SMEM_BYTES);
pub const graph_nax_int8_moe_coop_stage1_hint6v2_s16d16_ko64_f1_b256_bf16 =
    makeCoopS1Hint4Graph("nax_int8_moe_coop_stage1_hint6v2_s16d16_ko64_f1_b256_bf16", &node_coop_s1_hint6v2_s16d16_ko64_f1_loader, COOP_S1_HINT4L_KO64_SMEM_BYTES);
pub const graph_nax_int8_moe_coop_stage1_hint3v2_s16d16_ko32_f2_b256_bf16 =
    makeCoopS1Hint4Graph("nax_int8_moe_coop_stage1_hint3v2_s16d16_ko32_f2_b256_bf16", &node_coop_s1_hint3v2_s16d16_ko32_f2_loader, COOP_S1_HINT4L_KO32_SMEM_BYTES);
pub const graph_nax_int8_moe_coop_stage1_hint3v2_s16d16_ko64_f1_b256_bf16 =
    makeCoopS1Hint4Graph("nax_int8_moe_coop_stage1_hint3v2_s16d16_ko64_f1_b256_bf16", &node_coop_s1_hint3v2_s16d16_ko64_f1_loader, COOP_S1_HINT4L_KO64_SMEM_BYTES);

pub const node_coop_s2_bm32_hook: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_coop_s2_bm32_hook",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_COOP_S2,
        .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{},
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 32,
        .block_k = SUPPORTED_INTER,
        .cpp_symbol = "Stage2Bm32PolicyHook",
        .cpp_header = "nax_int8/moe_coop_stage2_det5_b256_core.qkh.hpp",
    },
    refCoopB256,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_coop_s2_bm64_hook: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_coop_s2_bm64_hook",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_COOP_S2,
        .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{},
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 64,
        .block_k = SUPPORTED_INTER,
        .cpp_symbol = "Stage2Bm64PolicyHook",
        .cpp_header = "nax_int8/moe_coop_stage2_det5_b256_core.qkh.hpp",
    },
    refCoopB256,
    METAL_ONLY_BACKEND,
    null,
    null,
);

fn makeCoopS2Loader(comptime id: []const u8, comptime bm_hook: *const tree.KernelNode, comptime bm: u32) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .hook_prologue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_COOP_S2,
            .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                .{ .name = "act_q", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                .{ .name = "w_dn", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                .{ .name = "act_s", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
                .{ .name = "ws_dn", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
                .{ .name = "tiles", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "tcount", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .constant, .index_domain = .flat_param } }, .required = true },
                .{ .name = "order", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "scores", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = bm,
            .block_k = SUPPORTED_INTER,
            .cpp_symbol = "MoeCoopStage2Det5Loader",
            .cpp_header = "nax_int8/moe_coop_stage2_det5_b256_core.qkh.hpp",
        },
        refCoopB256,
        METAL_ONLY_BACKEND,
        null,
        bm_hook,
    );
}

pub const node_coop_s2_bm32_loader = makeCoopS2Loader("nax_int8_coop_s2_bm32_loader", &node_coop_s2_bm32_hook, 32);
pub const node_coop_s2_bm64_loader = makeCoopS2Loader("nax_int8_coop_s2_bm64_loader", &node_coop_s2_bm64_hook, 64);

fn makeCoopS2Hint4PolicyHook(comptime id: []const u8, comptime sym: []const u8, comptime bm: u32) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_COOP_S2,
            .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{},
            .needs_context = c.ContextMask.empty,
            .load_schedule = .default,
            .block_m = bm,
            .block_k = SUPPORTED_INTER,
            .cpp_symbol = sym,
            .cpp_header = "nax_int8/moe_coop_stage2_det5_b256_core.qkh.hpp",
        },
        refCoopB256,
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

pub const node_coop_s2_bm32_hint4l_hook = makeCoopS2Hint4PolicyHook("nax_int8_coop_s2_bm32_hint4l_hook", "Stage2Bm32Hint4lPolicyHook", 32);
pub const node_coop_s2_bm64_hint4l_hook = makeCoopS2Hint4PolicyHook("nax_int8_coop_s2_bm64_hint4l_hook", "Stage2Bm64Hint4lPolicyHook", 64);
pub const node_coop_s2_bm32_hint4v2_s16d16_hook = makeCoopS2Hint4PolicyHook("nax_int8_coop_s2_bm32_hint4v2_s16d16_hook", "Stage2Bm32Hint4v2S16D16PolicyHook", 32);
pub const node_coop_s2_bm64_hint4v2_s16d16_hook = makeCoopS2Hint4PolicyHook("nax_int8_coop_s2_bm64_hint4v2_s16d16_hook", "Stage2Bm64Hint4v2S16D16PolicyHook", 64);
pub const node_coop_s2_bm32_hint2v2_g8m5_hook = makeCoopS2Hint4PolicyHook("nax_int8_coop_s2_bm32_hint2v2_g8m5_hook", "Stage2Bm32Hint2v2G8M5PolicyHook", 32);
pub const node_coop_s2_bm64_hint2v2_g8m5_hook = makeCoopS2Hint4PolicyHook("nax_int8_coop_s2_bm64_hint2v2_g8m5_hook", "Stage2Bm64Hint2v2G8M5PolicyHook", 64);
pub const node_coop_s2_bm32_hint5v2_s16d16_hook = makeCoopS2Hint4PolicyHook("nax_int8_coop_s2_bm32_hint5v2_s16d16_hook", "Stage2Bm32Hint5v2S16D16PolicyHook", 32);
pub const node_coop_s2_bm64_hint5v2_s16d16_hook = makeCoopS2Hint4PolicyHook("nax_int8_coop_s2_bm64_hint5v2_s16d16_hook", "Stage2Bm64Hint5v2S16D16PolicyHook", 64);
pub const node_coop_s2_bm32_hint6v2_s16d16_hook = makeCoopS2Hint4PolicyHook("nax_int8_coop_s2_bm32_hint6v2_s16d16_hook", "Stage2Bm32Hint6v2S16D16PolicyHook", 32);
pub const node_coop_s2_bm64_hint6v2_s16d16_hook = makeCoopS2Hint4PolicyHook("nax_int8_coop_s2_bm64_hint6v2_s16d16_hook", "Stage2Bm64Hint6v2S16D16PolicyHook", 64);
pub const node_coop_s2_bm32_hint3v2_s16d16_hook = makeCoopS2Hint4PolicyHook("nax_int8_coop_s2_bm32_hint3v2_s16d16_hook", "Stage2Bm32Hint3v2S16D16PolicyHook", 32);
pub const node_coop_s2_bm64_hint3v2_s16d16_hook = makeCoopS2Hint4PolicyHook("nax_int8_coop_s2_bm64_hint3v2_s16d16_hook", "Stage2Bm64Hint3v2S16D16PolicyHook", 64);

fn makeCoopS2Hint4lLoader(comptime id: []const u8, comptime bm_hook: *const tree.KernelNode, comptime bm: u32, comptime ms_vt: c.ValueType) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .hook_prologue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_COOP_S2,
            .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                .{ .name = "act_q", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                .{ .name = "w_dn_pack", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                .{ .name = "ms_dn", .spec = .{ .buffer_ro = .{ .value_type = ms_vt, .addr_space = .device_global, .index_domain = .group } }, .required = true },
                .{ .name = "act_s", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
                .{ .name = "ws_dn", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
                .{ .name = "tiles", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "tcount", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .constant, .index_domain = .flat_param } }, .required = true },
                .{ .name = "order", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "scores", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = bm,
            .block_k = SUPPORTED_INTER,
            .cpp_symbol = "MoeCoopStage2Det5Hint4lLoader",
            .cpp_header = "nax_int8/moe_coop_stage2_det5_b256_core.qkh.hpp",
        },
        refCoopB256,
        METAL_ONLY_BACKEND,
        null,
        bm_hook,
    );
}

pub const node_coop_s2_bm32_hint4l_loader = makeCoopS2Hint4lLoader("nax_int8_coop_s2_bm32_hint4l_loader", &node_coop_s2_bm32_hint4l_hook, 32, VT_U64);
pub const node_coop_s2_bm64_hint4l_loader = makeCoopS2Hint4lLoader("nax_int8_coop_s2_bm64_hint4l_loader", &node_coop_s2_bm64_hint4l_hook, 64, VT_U64);
pub const node_coop_s2_bm32_hint4v2_s16d16_loader = makeCoopS2Hint4lLoader("nax_int8_coop_s2_bm32_hint4v2_s16d16_loader", &node_coop_s2_bm32_hint4v2_s16d16_hook, 32, VT_U8);
pub const node_coop_s2_bm64_hint4v2_s16d16_loader = makeCoopS2Hint4lLoader("nax_int8_coop_s2_bm64_hint4v2_s16d16_loader", &node_coop_s2_bm64_hint4v2_s16d16_hook, 64, VT_U8);
pub const node_coop_s2_bm32_hint2v2_g8m5_loader = makeCoopS2Hint4lLoader("nax_int8_coop_s2_bm32_hint2v2_g8m5_loader", &node_coop_s2_bm32_hint2v2_g8m5_hook, 32, VT_U8);
pub const node_coop_s2_bm64_hint2v2_g8m5_loader = makeCoopS2Hint4lLoader("nax_int8_coop_s2_bm64_hint2v2_g8m5_loader", &node_coop_s2_bm64_hint2v2_g8m5_hook, 64, VT_U8);
pub const node_coop_s2_bm32_hint5v2_s16d16_loader = makeCoopS2Hint4lLoader("nax_int8_coop_s2_bm32_hint5v2_s16d16_loader", &node_coop_s2_bm32_hint5v2_s16d16_hook, 32, VT_U8);
pub const node_coop_s2_bm64_hint5v2_s16d16_loader = makeCoopS2Hint4lLoader("nax_int8_coop_s2_bm64_hint5v2_s16d16_loader", &node_coop_s2_bm64_hint5v2_s16d16_hook, 64, VT_U8);
pub const node_coop_s2_bm32_hint6v2_s16d16_loader = makeCoopS2Hint4lLoader("nax_int8_coop_s2_bm32_hint6v2_s16d16_loader", &node_coop_s2_bm32_hint6v2_s16d16_hook, 32, VT_U8);
pub const node_coop_s2_bm64_hint6v2_s16d16_loader = makeCoopS2Hint4lLoader("nax_int8_coop_s2_bm64_hint6v2_s16d16_loader", &node_coop_s2_bm64_hint6v2_s16d16_hook, 64, VT_U8);
pub const node_coop_s2_bm32_hint3v2_s16d16_loader = makeCoopS2Hint4lLoader("nax_int8_coop_s2_bm32_hint3v2_s16d16_loader", &node_coop_s2_bm32_hint3v2_s16d16_hook, 32, VT_U8);
pub const node_coop_s2_bm64_hint3v2_s16d16_loader = makeCoopS2Hint4lLoader("nax_int8_coop_s2_bm64_hint3v2_s16d16_loader", &node_coop_s2_bm64_hint3v2_s16d16_hook, 64, VT_U8);

pub const node_coop_s2_store: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_coop_s2_det5_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_COOP_S2,
        .type_pairs = &.{.{ .in = VT_I32, .out = VT_I32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "y", .spec = .{ .buffer_rw = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "ovf_idx", .spec = .{ .buffer_rw = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "ovf_val", .spec = .{ .buffer_rw = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "ovf_cnt", .spec = .{ .buffer_rw = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 64,
        .block_k = SUPPORTED_K_OUT,
        .cpp_symbol = "MoeCoopStage2Det5Store",
        .cpp_header = "nax_int8/moe_coop_stage2_det5_b256_core.qkh.hpp",
    },
    refCoopB256,
    METAL_ONLY_BACKEND,
    null,
    null,
);

const MAP_SLOTS_COOP_S2: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_COOP_S2,
        .accepted_type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = COOP_B256_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_COOP_S2,
        .accepted_type_pairs = &.{.{ .in = VT_I32, .out = VT_I32 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = COOP_B256_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

fn makeCoopS2Graph(comptime id: []const u8, comptime loader: *const tree.KernelNode, comptime bm: u32, comptime smem: u32) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILES_COOP_S2,
                    .type_pairs = &.{.{ .in = VT_I8, .out = VT_I32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{.{ .name = "total_pairs", .spec = .scalar_u32, .required = true }},
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = bm,
                    .block_k = SUPPORTED_INTER,
                    .cpp_symbol = "MoeCoopStage2Det5B256Core",
                    .cpp_header = "nax_int8/moe_coop_stage2_det5_b256_core.qkh.hpp",
                },
                COOP_B256_OPERAND_CONSTRAINTS,
                smem,
                refCoopB256,
                METAL_ONLY_BACKEND,
                .{ .in = loader, .store = &node_coop_s2_store },
                MAP_SLOTS_COOP_S2,
            ),
        },
    };
}

pub const graph_nax_int8_moe_coop_stage2_det5_rc_b256_bm32 =
    makeCoopS2Graph("nax_int8_moe_coop_stage2_det5_rc_b256_bm32", &node_coop_s2_bm32_loader, 32, COOP_S2_BM32_SMEM_BYTES);
pub const graph_nax_int8_moe_coop_stage2_det5_rc_b256_bm64 =
    makeCoopS2Graph("nax_int8_moe_coop_stage2_det5_rc_b256_bm64", &node_coop_s2_bm64_loader, 64, COOP_S2_BM64_SMEM_BYTES);
pub const graph_nax_int8_moe_coop_stage2_det5_rc_b256_hint4l_bm32 =
    makeCoopS2Graph("nax_int8_moe_coop_stage2_det5_rc_b256_hint4l_bm32", &node_coop_s2_bm32_hint4l_loader, 32, COOP_S2_HINT4L_BM32_SMEM_BYTES);
pub const graph_nax_int8_moe_coop_stage2_det5_rc_b256_hint4l_bm64 =
    makeCoopS2Graph("nax_int8_moe_coop_stage2_det5_rc_b256_hint4l_bm64", &node_coop_s2_bm64_hint4l_loader, 64, COOP_S2_HINT4L_BM64_SMEM_BYTES);
pub const graph_nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32 =
    makeCoopS2Graph("nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32", &node_coop_s2_bm32_hint4v2_s16d16_loader, 32, COOP_S2_HINT4L_BM32_SMEM_BYTES);
pub const graph_nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm64 =
    makeCoopS2Graph("nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm64", &node_coop_s2_bm64_hint4v2_s16d16_loader, 64, COOP_S2_HINT4L_BM64_SMEM_BYTES);
pub const graph_nax_int8_moe_coop_stage2_det5_rc_b256_hint2v2_g8m5_bm32 =
    makeCoopS2Graph("nax_int8_moe_coop_stage2_det5_rc_b256_hint2v2_g8m5_bm32", &node_coop_s2_bm32_hint2v2_g8m5_loader, 32, COOP_S2_HINT4L_BM32_SMEM_BYTES);
pub const graph_nax_int8_moe_coop_stage2_det5_rc_b256_hint2v2_g8m5_bm64 =
    makeCoopS2Graph("nax_int8_moe_coop_stage2_det5_rc_b256_hint2v2_g8m5_bm64", &node_coop_s2_bm64_hint2v2_g8m5_loader, 64, COOP_S2_HINT4L_BM64_SMEM_BYTES);
pub const graph_nax_int8_moe_coop_stage2_det5_rc_b256_hint5v2_s16d16_bm32 =
    makeCoopS2Graph("nax_int8_moe_coop_stage2_det5_rc_b256_hint5v2_s16d16_bm32", &node_coop_s2_bm32_hint5v2_s16d16_loader, 32, COOP_S2_HINT4L_BM32_SMEM_BYTES);
pub const graph_nax_int8_moe_coop_stage2_det5_rc_b256_hint5v2_s16d16_bm64 =
    makeCoopS2Graph("nax_int8_moe_coop_stage2_det5_rc_b256_hint5v2_s16d16_bm64", &node_coop_s2_bm64_hint5v2_s16d16_loader, 64, COOP_S2_HINT4L_BM64_SMEM_BYTES);
pub const graph_nax_int8_moe_coop_stage2_det5_rc_b256_hint6v2_s16d16_bm32 =
    makeCoopS2Graph("nax_int8_moe_coop_stage2_det5_rc_b256_hint6v2_s16d16_bm32", &node_coop_s2_bm32_hint6v2_s16d16_loader, 32, COOP_S2_HINT4L_BM32_SMEM_BYTES);
pub const graph_nax_int8_moe_coop_stage2_det5_rc_b256_hint6v2_s16d16_bm64 =
    makeCoopS2Graph("nax_int8_moe_coop_stage2_det5_rc_b256_hint6v2_s16d16_bm64", &node_coop_s2_bm64_hint6v2_s16d16_loader, 64, COOP_S2_HINT4L_BM64_SMEM_BYTES);
pub const graph_nax_int8_moe_coop_stage2_det5_rc_b256_hint3v2_s16d16_bm32 =
    makeCoopS2Graph("nax_int8_moe_coop_stage2_det5_rc_b256_hint3v2_s16d16_bm32", &node_coop_s2_bm32_hint3v2_s16d16_loader, 32, COOP_S2_HINT4L_BM32_SMEM_BYTES);
pub const graph_nax_int8_moe_coop_stage2_det5_rc_b256_hint3v2_s16d16_bm64 =
    makeCoopS2Graph("nax_int8_moe_coop_stage2_det5_rc_b256_hint3v2_s16d16_bm64", &node_coop_s2_bm64_hint3v2_s16d16_loader, 64, COOP_S2_HINT4L_BM64_SMEM_BYTES);

// ── Decode HINT4L-G16 MoE Stage-1 (L79, L95, L35) & Stage-2 (L80, L96, L36) ─

const refHint4lDecode = refPrefillRouterSort;

const TILES_H4_DECODE_S1 = [_]c.TileShape{
    .{ .m = 1, .n = H4_DECODE_S1_FAST_ROWS_SG * H4_DECODE_S1_SGS, .k = H4_DECODE_S1_K },
    .{ .m = 2, .n = H4_DECODE_S1_FAST_ROWS_SG * H4_DECODE_S1_SGS, .k = H4_DECODE_S1_K },
    .{ .m = 3, .n = H4_DECODE_S1_FAST_ROWS_SG * H4_DECODE_S1_SGS, .k = H4_DECODE_S1_K },
    .{ .m = 4, .n = H4_DECODE_S1_FAST_ROWS_SG * H4_DECODE_S1_SGS, .k = H4_DECODE_S1_K },
    .{ .m = 5, .n = H4_DECODE_S1_FAST_ROWS_SG * H4_DECODE_S1_SGS, .k = H4_DECODE_S1_K },
    .{ .m = 6, .n = H4_DECODE_S1_FAST_ROWS_SG * H4_DECODE_S1_SGS, .k = H4_DECODE_S1_K },
    .{ .m = 7, .n = H4_DECODE_S1_FAST_ROWS_SG * H4_DECODE_S1_SGS, .k = H4_DECODE_S1_K },
    .{ .m = 8, .n = H4_DECODE_S1_FAST_ROWS_SG * H4_DECODE_S1_SGS, .k = H4_DECODE_S1_K },
};
const TILES_H4_DECODE_S2 = [_]c.TileShape{
    .{ .m = 1, .n = 8, .k = H4_DECODE_S2_INTER },
    .{ .m = 2, .n = 8, .k = H4_DECODE_S2_INTER },
    .{ .m = 3, .n = 8, .k = H4_DECODE_S2_INTER },
};

// ── Hybrid Cold HINT4L-G16 MoE Stage-1 and Stage-2 (`M = 17..511`) ──

const TILES_H4_GROUPED_S1 = [_]c.TileShape{.{ .m = 1, .n = H4_DECODE_S1_N, .k = H4_DECODE_S1_K }};
const TILES_H4_GROUPED_S2 = [_]c.TileShape{.{ .m = 1, .n = H4_DECODE_S2_K_OUT, .k = H4_DECODE_S2_INTER }};

const MAP_SLOTS_H4_GROUPED_S1: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_H4_GROUPED_S1,
        .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = H4_DECODE_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_H4_GROUPED_S1,
        .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = H4_DECODE_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

pub const node_h4_grouped_s1_store: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_h4_grouped_s1_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_H4_GROUPED_S1,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "y", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = H4_DECODE_S1_N,
        .cpp_symbol = "Hint4lGroupedS1Bf16Store",
        .cpp_header = "nax_int8/hint4l_moe_grouped_s1_core.qkh.hpp",
    },
    refHint4lDecode,
    METAL_ONLY_BACKEND,
    null,
    null,
);

fn makeH4GroupedS1Loader(comptime id: []const u8, comptime sym: []const u8, comptime ms_vt: c.ValueType) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_H4_GROUPED_S1,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                .{ .name = "x_rot", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
                .{ .name = "w", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                .{ .name = "ms", .spec = .{ .buffer_ro = .{ .value_type = ms_vt, .addr_space = .device_global, .index_domain = .group } }, .required = true },
                .{ .name = "ws", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
                .{ .name = "active_exp", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "exp_off", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "num_active", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .constant, .index_domain = .element } }, .required = true },
                .{ .name = "sorted_pair", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = H4_DECODE_S1_K,
            .cpp_symbol = sym,
            .cpp_header = "nax_int8/hint4l_moe_grouped_s1_core.qkh.hpp",
        },
        refHint4lDecode,
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

fn makeH4GroupedS1Graph(comptime id: []const u8, comptime loader: *const tree.KernelNode) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILES_H4_GROUPED_S1,
                    .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{},
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = H4_DECODE_S1_K,
                    .cpp_symbol = "Hint4lMoeGroupedS1Core",
                    .cpp_header = "nax_int8/hint4l_moe_grouped_s1_core.qkh.hpp",
                },
                H4_DECODE_OPERAND_CONSTRAINTS,
                0,
                refHint4lDecode,
                METAL_ONLY_BACKEND,
                .{ .in = loader, .store = &node_h4_grouped_s1_store },
                MAP_SLOTS_H4_GROUPED_S1,
            ),
        },
    };
}

pub const node_h4_grouped_s1_loader = makeH4GroupedS1Loader("nax_int8_h4_grouped_s1_loader", "Hint4lGroupedS1Bf16Loader", VT_U64);
pub const node_h4v2_s16d16_grouped_s1_loader = makeH4GroupedS1Loader("nax_int8_h4v2_s16d16_grouped_s1_loader", "Hint4v2S16D16GroupedS1Bf16Loader", VT_U8);

pub const graph_nax_int8_hint4l_moe_grouped_gemv_fast_bf16 =
    makeH4GroupedS1Graph("nax_int8_hint4l_moe_grouped_gemv_fast_bf16", &node_h4_grouped_s1_loader);
pub const graph_nax_int8_hint4v2_s16d16_moe_grouped_gemv_fast_bf16 =
    makeH4GroupedS1Graph("nax_int8_hint4v2_s16d16_moe_grouped_gemv_fast_bf16", &node_h4v2_s16d16_grouped_s1_loader);

pub const node_h4_cold_s1_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_h4_cold_s1_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_H4_GROUPED_S1,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_rot", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "w", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "ms", .spec = .{ .buffer_ro = .{ .value_type = VT_U64, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "ws", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "active_exp", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "exp_off", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "num_active", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .constant, .index_domain = .element } }, .required = true },
            .{ .name = "sorted_pair", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "hot_meta", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .constant, .index_domain = .element } }, .required = true },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = H4_DECODE_S1_K,
        .cpp_symbol = "Hint4lColdS1Bf16Loader",
        .cpp_header = "nax_int8/hint4l_moe_grouped_s1_core.qkh.hpp",
    },
    refHint4lDecode,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_h4_cold_s1_store: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_h4_cold_s1_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_H4_GROUPED_S1,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "y", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = H4_DECODE_S1_N,
        .cpp_symbol = "Hint4lColdS1Bf16Store",
        .cpp_header = "nax_int8/hint4l_moe_grouped_s1_core.qkh.hpp",
    },
    refHint4lDecode,
    METAL_ONLY_BACKEND,
    null,
    null,
);

fn makeH4ColdS1Loader(comptime id: []const u8, comptime sym: []const u8, comptime ms_vt: c.ValueType) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_H4_GROUPED_S1,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                .{ .name = "x_rot", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
                .{ .name = "w", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                .{ .name = "ms", .spec = .{ .buffer_ro = .{ .value_type = ms_vt, .addr_space = .device_global, .index_domain = .group } }, .required = true },
                .{ .name = "ws", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
                .{ .name = "active_exp", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "exp_off", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "num_active", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .constant, .index_domain = .element } }, .required = true },
                .{ .name = "sorted_pair", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "hot_meta", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .constant, .index_domain = .element } }, .required = true },
            },
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = H4_DECODE_S1_K,
            .cpp_symbol = sym,
            .cpp_header = "nax_int8/hint4l_moe_grouped_s1_core.qkh.hpp",
        },
        refHint4lDecode,
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

fn makeH4ColdS1Graph(comptime id: []const u8, comptime loader: *const tree.KernelNode) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILES_H4_GROUPED_S1,
                    .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{},
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = H4_DECODE_S1_K,
                    .cpp_symbol = "Hint4lMoeGroupedS1Core",
                    .cpp_header = "nax_int8/hint4l_moe_grouped_s1_core.qkh.hpp",
                },
                H4_DECODE_OPERAND_CONSTRAINTS,
                0,
                refHint4lDecode,
                METAL_ONLY_BACKEND,
                .{ .in = loader, .store = &node_h4_cold_s1_store },
                MAP_SLOTS_H4_GROUPED_S1,
            ),
        },
    };
}

pub const node_h2v2_g8m5_cold_s1_loader = makeH4ColdS1Loader("nax_int8_h2v2_g8m5_cold_s1_loader", "Hint2v2G8M5ColdS1Bf16Loader", VT_U8);
pub const node_h4v2_s16d16_cold_s1_loader = makeH4ColdS1Loader("nax_int8_h4v2_s16d16_cold_s1_loader", "Hint4v2S16D16ColdS1Bf16Loader", VT_U8);
pub const node_h5v2_s16d16_cold_s1_loader = makeH4ColdS1Loader("nax_int8_h5v2_s16d16_cold_s1_loader", "Hint5v2S16D16ColdS1Bf16Loader", VT_U8);
pub const node_h6v2_s16d16_cold_s1_loader = makeH4ColdS1Loader("nax_int8_h6v2_s16d16_cold_s1_loader", "Hint6v2S16D16ColdS1Bf16Loader", VT_U8);
pub const node_h3v2_s16d16_cold_s1_loader = makeH4ColdS1Loader("nax_int8_h3v2_s16d16_cold_s1_loader", "Hint3v2S16D16ColdS1Bf16Loader", VT_U8);

pub const graph_nax_int8_hint2v2_g8m5_moe_s1_sorted_out_cold_bf16 =
    makeH4ColdS1Graph("nax_int8_hint2v2_g8m5_moe_s1_sorted_out_cold_bf16", &node_h2v2_g8m5_cold_s1_loader);
pub const graph_nax_int8_hint4l_moe_s1_sorted_out_cold_bf16 =
    makeH4ColdS1Graph("nax_int8_hint4l_moe_s1_sorted_out_cold_bf16", &node_h4_cold_s1_loader);
pub const graph_nax_int8_hint4v2_s16d16_moe_s1_sorted_out_cold_bf16 =
    makeH4ColdS1Graph("nax_int8_hint4v2_s16d16_moe_s1_sorted_out_cold_bf16", &node_h4v2_s16d16_cold_s1_loader);
pub const graph_nax_int8_hint5v2_s16d16_moe_s1_sorted_out_cold_bf16 =
    makeH4ColdS1Graph("nax_int8_hint5v2_s16d16_moe_s1_sorted_out_cold_bf16", &node_h5v2_s16d16_cold_s1_loader);
pub const graph_nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16 =
    makeH4ColdS1Graph("nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16", &node_h6v2_s16d16_cold_s1_loader);
pub const graph_nax_int8_hint3v2_s16d16_moe_s1_sorted_out_cold_bf16 =
    makeH4ColdS1Graph("nax_int8_hint3v2_s16d16_moe_s1_sorted_out_cold_bf16", &node_h3v2_s16d16_cold_s1_loader);

const MAP_SLOTS_H4_GROUPED_S2: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_H4_GROUPED_S2,
        .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = H4_DECODE_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_H4_GROUPED_S2,
        .accepted_type_pairs = &.{
            .{ .in = VT_BF16, .out = VT_BF16 },
            .{ .in = VT_BF16, .out = VT_F32 },
        },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = H4_DECODE_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

pub const node_h4_grouped_s2_store: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_h4_grouped_s2_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_H4_GROUPED_S2,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "y", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = H4_DECODE_S2_K_OUT,
        .cpp_symbol = "Hint4lGroupedS2Bf16Store",
        .cpp_header = "nax_int8/hint4l_moe_grouped_s2_core.qkh.hpp",
    },
    refHint4lDecode,
    METAL_ONLY_BACKEND,
    null,
    null,
);

fn makeH4GroupedS2Loader(comptime id: []const u8, comptime sym: []const u8, comptime ms_vt: c.ValueType) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_H4_GROUPED_S2,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                .{ .name = "x_rot", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
                .{ .name = "w", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                .{ .name = "ms", .spec = .{ .buffer_ro = .{ .value_type = ms_vt, .addr_space = .device_global, .index_domain = .group } }, .required = true },
                .{ .name = "ws", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
                .{ .name = "active_exp", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "exp_off", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "num_active", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .constant, .index_domain = .element } }, .required = true },
                .{ .name = "sorted_pair", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "scores", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = H4_DECODE_S2_INTER,
            .cpp_symbol = sym,
            .cpp_header = "nax_int8/hint4l_moe_grouped_s2_core.qkh.hpp",
        },
        refHint4lDecode,
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

fn makeH4GroupedS2Graph(comptime id: []const u8, comptime loader: *const tree.KernelNode) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILES_H4_GROUPED_S2,
                    .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{},
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = H4_DECODE_S2_INTER,
                    .cpp_symbol = "Hint4lMoeGroupedS2Core",
                    .cpp_header = "nax_int8/hint4l_moe_grouped_s2_core.qkh.hpp",
                },
                H4_DECODE_OPERAND_CONSTRAINTS,
                0,
                refHint4lDecode,
                METAL_ONLY_BACKEND,
                .{ .in = loader, .store = &node_h4_grouped_s2_store },
                MAP_SLOTS_H4_GROUPED_S2,
            ),
        },
    };
}

pub const node_h4_grouped_s2_loader = makeH4GroupedS2Loader("nax_int8_h4_grouped_s2_loader", "Hint4lGroupedS2Bf16Loader", VT_U64);
pub const node_h4v2_s16d16_grouped_s2_loader = makeH4GroupedS2Loader("nax_int8_h4v2_s16d16_grouped_s2_loader", "Hint4v2S16D16GroupedS2Bf16Loader", VT_U8);

pub const graph_nax_int8_hint4l_moe_s2_reuse2_bf16 =
    makeH4GroupedS2Graph("nax_int8_hint4l_moe_s2_reuse2_bf16", &node_h4_grouped_s2_loader);
pub const graph_nax_int8_hint4v2_s16d16_moe_s2_reuse2_bf16 =
    makeH4GroupedS2Graph("nax_int8_hint4v2_s16d16_moe_s2_reuse2_bf16", &node_h4v2_s16d16_grouped_s2_loader);

pub const node_h4_cold_s2_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_h4_cold_s2_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_H4_GROUPED_S2,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_rot", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "w", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "ms", .spec = .{ .buffer_ro = .{ .value_type = VT_U64, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "ws", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "active_exp", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "exp_off", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "num_active", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .constant, .index_domain = .element } }, .required = true },
            .{ .name = "sorted_pair", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "scores", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "hot_meta", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .constant, .index_domain = .element } }, .required = true },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = H4_DECODE_S2_INTER,
        .cpp_symbol = "Hint4lColdS2Bf16Loader",
        .cpp_header = "nax_int8/hint4l_moe_grouped_s2_core.qkh.hpp",
    },
    refHint4lDecode,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_h4_cold_s2_store: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_h4_cold_s2_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_H4_GROUPED_S2,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "y", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = H4_DECODE_S2_K_OUT,
        .cpp_symbol = "Hint4lColdS2Bf16Store",
        .cpp_header = "nax_int8/hint4l_moe_grouped_s2_core.qkh.hpp",
    },
    refHint4lDecode,
    METAL_ONLY_BACKEND,
    null,
    null,
);

fn makeH4ColdS2Loader(comptime id: []const u8, comptime sym: []const u8, comptime ms_vt: c.ValueType) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_H4_GROUPED_S2,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                .{ .name = "x_rot", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
                .{ .name = "w", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                .{ .name = "ms", .spec = .{ .buffer_ro = .{ .value_type = ms_vt, .addr_space = .device_global, .index_domain = .group } }, .required = true },
                .{ .name = "ws", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
                .{ .name = "active_exp", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "exp_off", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "num_active", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .constant, .index_domain = .element } }, .required = true },
                .{ .name = "sorted_pair", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "scores", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "hot_meta", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .constant, .index_domain = .element } }, .required = true },
            },
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = H4_DECODE_S2_INTER,
            .cpp_symbol = sym,
            .cpp_header = "nax_int8/hint4l_moe_grouped_s2_core.qkh.hpp",
        },
        refHint4lDecode,
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

fn makeH4ColdS2Graph(comptime id: []const u8, comptime loader: *const tree.KernelNode) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILES_H4_GROUPED_S2,
                    .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{},
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = H4_DECODE_S2_INTER,
                    .cpp_symbol = "Hint4lMoeGroupedS2Core",
                    .cpp_header = "nax_int8/hint4l_moe_grouped_s2_core.qkh.hpp",
                },
                H4_DECODE_OPERAND_CONSTRAINTS,
                0,
                refHint4lDecode,
                METAL_ONLY_BACKEND,
                .{ .in = loader, .store = &node_h4_cold_s2_store },
                MAP_SLOTS_H4_GROUPED_S2,
            ),
        },
    };
}

pub const node_h2v2_g8m5_cold_s2_loader = makeH4ColdS2Loader("nax_int8_h2v2_g8m5_cold_s2_loader", "Hint2v2G8M5ColdS2Bf16Loader", VT_U8);
pub const node_h4v2_s16d16_cold_s2_loader = makeH4ColdS2Loader("nax_int8_h4v2_s16d16_cold_s2_loader", "Hint4v2S16D16ColdS2Bf16Loader", VT_U8);
pub const node_h5v2_s16d16_cold_s2_loader = makeH4ColdS2Loader("nax_int8_h5v2_s16d16_cold_s2_loader", "Hint5v2S16D16ColdS2Bf16Loader", VT_U8);
pub const node_h6v2_s16d16_cold_s2_loader = makeH4ColdS2Loader("nax_int8_h6v2_s16d16_cold_s2_loader", "Hint6v2S16D16ColdS2Bf16Loader", VT_U8);
pub const node_h3v2_s16d16_cold_s2_loader = makeH4ColdS2Loader("nax_int8_h3v2_s16d16_cold_s2_loader", "Hint3v2S16D16ColdS2Bf16Loader", VT_U8);

pub const graph_nax_int8_hint2v2_g8m5_moe_s2_reuse2_sorted_io_cold_bf16 =
    makeH4ColdS2Graph("nax_int8_hint2v2_g8m5_moe_s2_reuse2_sorted_io_cold_bf16", &node_h2v2_g8m5_cold_s2_loader);
pub const graph_nax_int8_hint4l_moe_s2_reuse2_sorted_io_cold_bf16 =
    makeH4ColdS2Graph("nax_int8_hint4l_moe_s2_reuse2_sorted_io_cold_bf16", &node_h4_cold_s2_loader);
pub const graph_nax_int8_hint4v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16 =
    makeH4ColdS2Graph("nax_int8_hint4v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16", &node_h4v2_s16d16_cold_s2_loader);
pub const graph_nax_int8_hint5v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16 =
    makeH4ColdS2Graph("nax_int8_hint5v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16", &node_h5v2_s16d16_cold_s2_loader);
pub const graph_nax_int8_hint6v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16 =
    makeH4ColdS2Graph("nax_int8_hint6v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16", &node_h6v2_s16d16_cold_s2_loader);
pub const graph_nax_int8_hint3v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16 =
    makeH4ColdS2Graph("nax_int8_hint3v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16", &node_h3v2_s16d16_cold_s2_loader);

// ── Wave 11 Hot BF16 NAX MoE Stage-1 (`MODE 24`) & Stage-2 (`MODE 25`) ──

pub const H4_HOT_WS_SMEM_BYTES: u32 = 16384;

pub const node_h4_hot_s1_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_h4_hot_s1_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_H4_GROUPED_S1,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_rot", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "w", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "ms", .spec = .{ .buffer_ro = .{ .value_type = VT_U64, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "ws", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "hot_tiles", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "hot_meta", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .constant, .index_domain = .element } }, .required = true },
            .{ .name = "sorted_pair", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = H4_DECODE_S1_K,
        .cpp_symbol = "Hint4lHotS1Bf16Loader",
        .cpp_header = "nax_int8/hint4l_moe_hot_s1_ws_bf16_core.qkh.hpp",
    },
    refHint4lDecode,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_h4_hot_s1_store: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_h4_hot_s1_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_H4_GROUPED_S1,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "y", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = H4_DECODE_S1_N,
        .cpp_symbol = "Hint4lHotS1Bf16Store",
        .cpp_header = "nax_int8/hint4l_moe_hot_s1_ws_bf16_core.qkh.hpp",
    },
    refHint4lDecode,
    METAL_ONLY_BACKEND,
    null,
    null,
);

fn makeH4HotS1Loader(comptime id: []const u8, comptime sym: []const u8, comptime ms_vt: c.ValueType) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_H4_GROUPED_S1,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                .{ .name = "x_rot", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
                .{ .name = "w", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                .{ .name = "ms", .spec = .{ .buffer_ro = .{ .value_type = ms_vt, .addr_space = .device_global, .index_domain = .group } }, .required = true },
                .{ .name = "ws", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
                .{ .name = "hot_tiles", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "hot_meta", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .constant, .index_domain = .element } }, .required = true },
                .{ .name = "sorted_pair", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = H4_DECODE_S1_K,
            .cpp_symbol = sym,
            .cpp_header = "nax_int8/hint4l_moe_hot_s1_ws_bf16_core.qkh.hpp",
        },
        refHint4lDecode,
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

fn makeH4HotS1Graph(comptime id: []const u8, comptime loader: *const tree.KernelNode) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILES_H4_GROUPED_S1,
                    .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{},
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = H4_DECODE_S1_K,
                    .cpp_symbol = "Hint4lMoeHotS1WsBf16Core",
                    .cpp_header = "nax_int8/hint4l_moe_hot_s1_ws_bf16_core.qkh.hpp",
                },
                H4_DECODE_OPERAND_CONSTRAINTS,
                H4_HOT_WS_SMEM_BYTES,
                refHint4lDecode,
                METAL_ONLY_BACKEND,
                .{ .in = loader, .store = &node_h4_hot_s1_store },
                MAP_SLOTS_H4_GROUPED_S1,
            ),
        },
    };
}

pub const node_h2v2_g8m5_hot_s1_loader = makeH4HotS1Loader("nax_int8_h2v2_g8m5_hot_s1_loader", "Hint2v2G8M5HotS1Bf16Loader", VT_U8);
pub const node_h4v2_s16d16_hot_s1_loader = makeH4HotS1Loader("nax_int8_h4v2_s16d16_hot_s1_loader", "Hint4v2S16D16HotS1Bf16Loader", VT_U8);
pub const node_h5v2_s16d16_hot_s1_loader = makeH4HotS1Loader("nax_int8_h5v2_s16d16_hot_s1_loader", "Hint5v2S16D16HotS1Bf16Loader", VT_U8);
pub const node_h6v2_s16d16_hot_s1_loader = makeH4HotS1Loader("nax_int8_h6v2_s16d16_hot_s1_loader", "Hint6v2S16D16HotS1Bf16Loader", VT_U8);
pub const node_h3v2_s16d16_hot_s1_loader = makeH4HotS1Loader("nax_int8_h3v2_s16d16_hot_s1_loader", "Hint3v2S16D16HotS1Bf16Loader", VT_U8);

pub const graph_nax_int8_hint2v2_g8m5_moe_hot_s1_ws_bf16 =
    makeH4HotS1Graph("nax_int8_hint2v2_g8m5_moe_hot_s1_ws_bf16", &node_h2v2_g8m5_hot_s1_loader);
pub const graph_nax_int8_hint4l_moe_hot_s1_ws_bf16 =
    makeH4HotS1Graph("nax_int8_hint4l_moe_hot_s1_ws_bf16", &node_h4_hot_s1_loader);
pub const graph_nax_int8_hint4v2_s16d16_moe_hot_s1_ws_bf16 =
    makeH4HotS1Graph("nax_int8_hint4v2_s16d16_moe_hot_s1_ws_bf16", &node_h4v2_s16d16_hot_s1_loader);
pub const graph_nax_int8_hint5v2_s16d16_moe_hot_s1_ws_bf16 =
    makeH4HotS1Graph("nax_int8_hint5v2_s16d16_moe_hot_s1_ws_bf16", &node_h5v2_s16d16_hot_s1_loader);
pub const graph_nax_int8_hint6v2_s16d16_moe_hot_s1_ws_bf16 =
    makeH4HotS1Graph("nax_int8_hint6v2_s16d16_moe_hot_s1_ws_bf16", &node_h6v2_s16d16_hot_s1_loader);
pub const graph_nax_int8_hint3v2_s16d16_moe_hot_s1_ws_bf16 =
    makeH4HotS1Graph("nax_int8_hint3v2_s16d16_moe_hot_s1_ws_bf16", &node_h3v2_s16d16_hot_s1_loader);

pub const node_h4_hot_s2_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_h4_hot_s2_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_H4_GROUPED_S2,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "act_rot", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "w", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "ms", .spec = .{ .buffer_ro = .{ .value_type = VT_U64, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "ws", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "hot_tiles", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "hot_meta", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .constant, .index_domain = .element } }, .required = true },
            .{ .name = "sorted_pair", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "scores", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = H4_DECODE_S2_INTER,
        .cpp_symbol = "Hint4lHotS2Bf16Loader",
        .cpp_header = "nax_int8/hint4l_moe_hot_s2_ws_bf16_core.qkh.hpp",
    },
    refHint4lDecode,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_h4_hot_s2_store: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_h4_hot_s2_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_H4_GROUPED_S2,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "y", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = H4_DECODE_S2_K_OUT,
        .cpp_symbol = "Hint4lHotS2Bf16Store",
        .cpp_header = "nax_int8/hint4l_moe_hot_s2_ws_bf16_core.qkh.hpp",
    },
    refHint4lDecode,
    METAL_ONLY_BACKEND,
    null,
    null,
);

fn makeH4HotS2Loader(comptime id: []const u8, comptime sym: []const u8, comptime ms_vt: c.ValueType) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_H4_GROUPED_S2,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                .{ .name = "act_rot", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
                .{ .name = "w", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                .{ .name = "ms", .spec = .{ .buffer_ro = .{ .value_type = ms_vt, .addr_space = .device_global, .index_domain = .group } }, .required = true },
                .{ .name = "ws", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
                .{ .name = "hot_tiles", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "hot_meta", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .constant, .index_domain = .element } }, .required = true },
                .{ .name = "sorted_pair", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "scores", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            .needs_context = ROW_COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = H4_DECODE_S2_INTER,
            .cpp_symbol = sym,
            .cpp_header = "nax_int8/hint4l_moe_hot_s2_ws_bf16_core.qkh.hpp",
        },
        refHint4lDecode,
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

fn makeH4HotS2Graph(comptime id: []const u8, comptime loader: *const tree.KernelNode) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILES_H4_GROUPED_S2,
                    .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{},
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = H4_DECODE_S2_INTER,
                    .cpp_symbol = "Hint4lMoeHotS2WsBf16Core",
                    .cpp_header = "nax_int8/hint4l_moe_hot_s2_ws_bf16_core.qkh.hpp",
                },
                H4_DECODE_OPERAND_CONSTRAINTS,
                H4_HOT_WS_SMEM_BYTES,
                refHint4lDecode,
                METAL_ONLY_BACKEND,
                .{ .in = loader, .store = &node_h4_hot_s2_store },
                MAP_SLOTS_H4_GROUPED_S2,
            ),
        },
    };
}

pub const node_h2v2_g8m5_hot_s2_loader = makeH4HotS2Loader("nax_int8_h2v2_g8m5_hot_s2_loader", "Hint2v2G8M5HotS2Bf16Loader", VT_U8);
pub const node_h4v2_s16d16_hot_s2_loader = makeH4HotS2Loader("nax_int8_h4v2_s16d16_hot_s2_loader", "Hint4v2S16D16HotS2Bf16Loader", VT_U8);
pub const node_h5v2_s16d16_hot_s2_loader = makeH4HotS2Loader("nax_int8_h5v2_s16d16_hot_s2_loader", "Hint5v2S16D16HotS2Bf16Loader", VT_U8);
pub const node_h6v2_s16d16_hot_s2_loader = makeH4HotS2Loader("nax_int8_h6v2_s16d16_hot_s2_loader", "Hint6v2S16D16HotS2Bf16Loader", VT_U8);
pub const node_h3v2_s16d16_hot_s2_loader = makeH4HotS2Loader("nax_int8_h3v2_s16d16_hot_s2_loader", "Hint3v2S16D16HotS2Bf16Loader", VT_U8);

pub const graph_nax_int8_hint2v2_g8m5_moe_hot_s2_ws_bf16 =
    makeH4HotS2Graph("nax_int8_hint2v2_g8m5_moe_hot_s2_ws_bf16", &node_h2v2_g8m5_hot_s2_loader);
pub const graph_nax_int8_hint4l_moe_hot_s2_ws_bf16 =
    makeH4HotS2Graph("nax_int8_hint4l_moe_hot_s2_ws_bf16", &node_h4_hot_s2_loader);
pub const graph_nax_int8_hint4v2_s16d16_moe_hot_s2_ws_bf16 =
    makeH4HotS2Graph("nax_int8_hint4v2_s16d16_moe_hot_s2_ws_bf16", &node_h4v2_s16d16_hot_s2_loader);
pub const graph_nax_int8_hint5v2_s16d16_moe_hot_s2_ws_bf16 =
    makeH4HotS2Graph("nax_int8_hint5v2_s16d16_moe_hot_s2_ws_bf16", &node_h5v2_s16d16_hot_s2_loader);
pub const graph_nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16 =
    makeH4HotS2Graph("nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16", &node_h6v2_s16d16_hot_s2_loader);
pub const graph_nax_int8_hint3v2_s16d16_moe_hot_s2_ws_bf16 =
    makeH4HotS2Graph("nax_int8_hint3v2_s16d16_moe_hot_s2_ws_bf16", &node_h3v2_s16d16_hot_s2_loader);

// ── Prefill Shared-Expert Dense Stage-1 SwiGLU + FWHT-256 + INT8 Quant (`L142`) ──

pub const DENSE_S1_SMEM_BYTES: u32 = 8704;

pub const node_dense_s1_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_dense_s1_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_ROT_ROUTER_GATE,
        .type_pairs = &.{.{ .in = VT_I8, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "xq", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "w_gu", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "xs", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "ws_gu", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 32,
        .block_k = SUPPORTED_K_OUT,
        .cpp_symbol = "MoeDenseStage1Loader",
        .cpp_header = "nax_int8/moe_dense_stage1_b256_core.qkh.hpp",
    },
    refHint4lDecode,
    METAL_ONLY_BACKEND,
    null,
    &node_fwht256_transform_hook,
);

pub const node_dense_s1_quant_store: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_dense_s1_quant_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILES_ROT_ROUTER_GATE,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "act_q", .spec = .{ .buffer_wo = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "act_s", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
        },
        .needs_context = ROW_COL_CONTEXT,
        .load_schedule = .default,
        .block_m = 32,
        .block_k = SUPPORTED_INTER,
        .cpp_symbol = "MoeDenseStage1QuantStore",
        .cpp_header = "nax_int8/moe_dense_stage1_b256_core.qkh.hpp",
    },
    refHint4lDecode,
    METAL_ONLY_BACKEND,
    null,
    null,
);

const MAP_SLOTS_DENSE_S1: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_ROT_ROUTER_GATE,
        .accepted_type_pairs = &.{ .{ .in = VT_I8, .out = VT_F32 }, .{ .in = VT_F32, .out = VT_F32 } },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_ROT_ROUTER_GATE,
        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_I8 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

pub const graph_nax_int8_moe_dense_stage1_swiglu_quant_b256_k2048_i512: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "nax_int8_moe_dense_stage1_swiglu_quant_b256_k2048_i512",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILES_ROT_ROUTER_GATE,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 32,
                .block_k = SUPPORTED_K_OUT,
                .cpp_symbol = "MoeDenseStage1SwigluQuantB256Core",
                .cpp_header = "nax_int8/moe_dense_stage1_b256_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            DENSE_S1_SMEM_BYTES,
            refHint4lDecode,
            METAL_ONLY_BACKEND,
            .{ .in = &node_dense_s1_loader, .store = &node_dense_s1_quant_store },
            MAP_SLOTS_DENSE_S1,
        ),
    },
};

// ── Q2-G64 LM-Head + HINT8 Top-32 Rerank (`L750`, `L115`..`L758`) ──

pub const Q2_NAX_SMALLM_SMEM_BYTES: u32 = 4 * 16 * 72 * 2; // 9,216 B
pub const Q2_WIDE_NAX_SMEM_BYTES: u32 = 4 * 32 * 72 * 2; // 18,432 B
pub const Q2_WIDE_NAX_M128_BN64_SMEM_BYTES: u32 = 64 * 72 * 2; // 9,216 B
pub const Q2_GEMV_BM1_SMEM_BYTES: u32 = 1 * 4480;
pub const Q2_GEMV_BM2_SMEM_BYTES: u32 = 2 * 4480;
pub const Q2_GEMV_BM3_SMEM_BYTES: u32 = 3 * 4480;
pub const Q2_RERANK_LSE_SMEM_BYTES: u32 = 2512;
pub const Q2_RERANK_NOLSE_K16_SMEM_BYTES: u32 = 1152;
pub const Q2_TOP_K_P1: u32 = 4;

pub const Hint8ToQ2Params = params.HostParamsType(graph_nax_int8_hint8_to_q2_g64.single);

pub const Q2NaxSmallMParams = params.HostParamsType(graph_nax_int8_q2_g64_nax_smallm_lse0_f16.single);

pub const Q2GemvTop32Params = params.HostParamsType(graph_nax_int8_q2_g64_gemv_top32_bm1_lse0_f16.single);

pub const Q2RerankBlkParams = params.HostParamsType(graph_nax_int8_q2_top32_rerank_blk_lse_f16.single);

fn q2RoBuf(comptime name: []const u8, comptime vt: c.ValueType) c.OperandDecl {
    return .{
        .name = name,
        .spec = .{ .buffer_ro = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .row } },
        .required = true,
    };
}

fn q2WoBuf(comptime name: []const u8, comptime vt: c.ValueType) c.OperandDecl {
    return .{
        .name = name,
        .spec = .{ .buffer_wo = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .row } },
        .required = true,
    };
}

fn q2U32Param(comptime name: []const u8) c.OperandDecl {
    return .{ .name = name, .spec = .scalar_u32, .required = true };
}

fn makeQ2MapGraphWithFnConstsAndHeader(
    comptime id: []const u8,
    comptime loader_sym: []const u8,
    comptime store_sym: []const u8,
    comptime core_sym: []const u8,
    comptime core_header: []const u8,
    comptime in_ops: []const c.OperandDecl,
    comptime out_ops: []const c.OperandDecl,
    comptime core_ops: []const c.OperandDecl,
    comptime smem_bytes: u32,
    comptime in_vt: c.ValueType,
    comptime out_vt: c.ValueType,
    comptime fn_const_params: []const []const u8,
) tree.Graph {
    const tiles = [_]c.TileShape{.{ .m = 1, .n = 64, .k = SUPPORTED_K_OUT }};
    const slots: tree.MapSlotContracts = .{
        .in = .{
            .accepted_granularity = .row_segment,
            .accepted_tiles = &tiles,
            .accepted_type_pairs = &.{.{ .in = in_vt, .out = in_vt }},
            .accepted_width_ratio = RATIO_1_1,
            .accepted_transforms = c.TransformSet.only_none,
            .available_context = FULL_CONTEXT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .supports_load_before_prologue = false,
        },
        .store = .{
            .accepted_granularity = .row_segment,
            .accepted_tiles = &tiles,
            .accepted_type_pairs = &.{.{ .in = out_vt, .out = out_vt }},
            .accepted_width_ratio = RATIO_1_1,
            .accepted_transforms = c.TransformSet.only_none,
            .available_context = FULL_CONTEXT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .supports_load_before_prologue = false,
        },
    };
    const loader_node = comptime tree.KernelNode.init(
        id ++ "_loader",
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &tiles,
            .type_pairs = &.{.{ .in = in_vt, .out = in_vt }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = in_ops,
            .needs_context = COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = SUPPORTED_K_OUT,
            .cpp_symbol = loader_sym,
            .cpp_header = "nax_int8/q2_lm_head_core.qkh.hpp",
        },
        refHint4lDecode,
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
            .type_pairs = &.{.{ .in = out_vt, .out = out_vt }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = out_ops,
            .needs_context = COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = SUPPORTED_K_OUT,
            .cpp_symbol = store_sym,
            .cpp_header = "nax_int8/q2_lm_head_core.qkh.hpp",
        },
        refHint4lDecode,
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
                    .type_pairs = &.{.{ .in = in_vt, .out = out_vt }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = core_ops,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = SUPPORTED_K_OUT,
                    .cpp_symbol = core_sym,
                    .cpp_header = core_header,
                },
                ROOT_OPERAND_CONSTRAINTS,
                smem_bytes,
                refHint4lDecode,
                METAL_ONLY_BACKEND,
                .{ .in = &loader_node, .store = &store_node },
                slots,
            ).withFnConstParams(fn_const_params),
        },
    };
}

fn makeQ2MapGraphWithFnConsts(
    comptime id: []const u8,
    comptime loader_sym: []const u8,
    comptime store_sym: []const u8,
    comptime core_sym: []const u8,
    comptime in_ops: []const c.OperandDecl,
    comptime out_ops: []const c.OperandDecl,
    comptime core_ops: []const c.OperandDecl,
    comptime smem_bytes: u32,
    comptime in_vt: c.ValueType,
    comptime out_vt: c.ValueType,
    comptime fn_const_params: []const []const u8,
) tree.Graph {
    return makeQ2MapGraphWithFnConstsAndHeader(id, loader_sym, store_sym, core_sym, "nax_int8/q2_lm_head_core.qkh.hpp", in_ops, out_ops, core_ops, smem_bytes, in_vt, out_vt, fn_const_params);
}

fn makeQ2WideMapGraph(
    comptime id: []const u8,
    comptime loader_sym: []const u8,
    comptime store_sym: []const u8,
    comptime core_sym: []const u8,
    comptime in_ops: []const c.OperandDecl,
    comptime out_ops: []const c.OperandDecl,
    comptime core_ops: []const c.OperandDecl,
    comptime smem_bytes: u32,
    comptime in_vt: c.ValueType,
    comptime out_vt: c.ValueType,
) tree.Graph {
    return makeQ2MapGraphWithFnConstsAndHeader(id, loader_sym, store_sym, core_sym, "nax_int8/q2_wide_nax_core.qkh.hpp", in_ops, out_ops, core_ops, smem_bytes, in_vt, out_vt, &.{});
}

fn makeQ2MapGraph(
    comptime id: []const u8,
    comptime loader_sym: []const u8,
    comptime store_sym: []const u8,
    comptime core_sym: []const u8,
    comptime in_ops: []const c.OperandDecl,
    comptime out_ops: []const c.OperandDecl,
    comptime core_ops: []const c.OperandDecl,
    comptime smem_bytes: u32,
    comptime in_vt: c.ValueType,
    comptime out_vt: c.ValueType,
) tree.Graph {
    return makeQ2MapGraphWithFnConsts(id, loader_sym, store_sym, core_sym, in_ops, out_ops, core_ops, smem_bytes, in_vt, out_vt, &.{});
}

pub const graph_nax_int8_hint8_to_q2_g64 = makeQ2MapGraph(
    "nax_int8_hint8_to_q2_g64",
    "Hint8ToQ2G64Loader",
    "Hint8ToQ2G64Store",
    "Hint8ToQ2G64Core",
    &.{ q2RoBuf("wq", VT_I8), q2RoBuf("ws", VT_F32) },
    &.{ q2WoBuf("wq_q2", VT_U8), q2WoBuf("ws_q2", VT_F16), q2WoBuf("wb_q2", VT_F16) },
    &.{ q2U32Param("n_rows"), q2U32Param("k_dim") },
    0,
    VT_I8,
    VT_U8,
);

fn makeHintV2ToQ2Graph(comptime id: []const u8, comptime loader_sym: []const u8) tree.Graph {
    return makeQ2MapGraph(
        id,
        loader_sym,
        "Hint8ToQ2G64Store",
        "Hint8ToQ2G64Core",
        &.{ q2RoBuf("wq", VT_U8), q2RoBuf("w_ms", VT_U8), q2RoBuf("ws", VT_F32) },
        &.{ q2WoBuf("wq_q2", VT_U8), q2WoBuf("ws_q2", VT_F16), q2WoBuf("wb_q2", VT_F16) },
        &.{ q2U32Param("n_rows"), q2U32Param("k_dim") },
        0,
        VT_U8,
        VT_U8,
    );
}

pub const graph_nax_int8_hint4v2_to_q2_g64 = makeHintV2ToQ2Graph("nax_int8_hint4v2_to_q2_g64", "Hint4v2ToQ2G64Loader");
pub const graph_nax_int8_hint5v2_to_q2_g64 = makeHintV2ToQ2Graph("nax_int8_hint5v2_to_q2_g64", "Hint5v2ToQ2G64Loader");
pub const graph_nax_int8_hint6v2_to_q2_g64 = makeHintV2ToQ2Graph("nax_int8_hint6v2_to_q2_g64", "Hint6v2ToQ2G64Loader");

const q2_p1_in_ops = [_]c.OperandDecl{
    q2RoBuf("x_rot", VT_F16),
    q2RoBuf("wq_q2", VT_U8),
    q2RoBuf("ws_q2", VT_F16),
    q2RoBuf("wb_q2", VT_F16),
    q2RoBuf("mask", VT_U8),
};
const q2_p1_out_lse0 = [_]c.OperandDecl{ q2WoBuf("out_v", VT_F32), q2WoBuf("out_i", VT_I32) };
const q2_p1_out_lse1 = [_]c.OperandDecl{ q2WoBuf("out_v", VT_F32), q2WoBuf("out_i", VT_I32), q2WoBuf("out_max", VT_F32), q2WoBuf("out_sum", VT_F32) };
const q2_nax_core_ops = [_]c.OperandDecl{ q2U32Param("m_rows"), q2U32Param("k_dim"), q2U32Param("vocab"), q2U32Param("num_tgs"), q2U32Param("has_mask") };
const q2_gemv_core_ops = [_]c.OperandDecl{ q2U32Param("k_dim"), q2U32Param("vocab"), q2U32Param("num_tgs"), q2U32Param("has_mask") };

pub const graph_nax_int8_q2_g64_nax_smallm_lse0_f16 = makeQ2MapGraph(
    "nax_int8_q2_g64_nax_smallm_lse0_f16",
    "Q2G64NaxSmallMLse0Loader",
    "Q2G64Pass1Store",
    "Q2G64NaxSmallMCore",
    &q2_p1_in_ops,
    &q2_p1_out_lse0,
    &q2_nax_core_ops,
    Q2_NAX_SMALLM_SMEM_BYTES,
    VT_F16,
    VT_F32,
);

pub const graph_nax_int8_q2_g64_nax_smallm_lse1_f16 = makeQ2MapGraph(
    "nax_int8_q2_g64_nax_smallm_lse1_f16",
    "Q2G64NaxSmallMLse1Loader",
    "Q2G64Pass1Store",
    "Q2G64NaxSmallMCore",
    &q2_p1_in_ops,
    &q2_p1_out_lse1,
    &q2_nax_core_ops,
    Q2_NAX_SMALLM_SMEM_BYTES,
    VT_F16,
    VT_F32,
);

pub const graph_nax_int8_q2_g64_wide_nax_lse0_f16 = makeQ2WideMapGraph(
    "nax_int8_q2_g64_wide_nax_lse0_f16",
    "Q2G64NaxSmallMLse0Loader",
    "Q2G64Pass1Store",
    "Q2G64WideNaxCore",
    &q2_p1_in_ops,
    &q2_p1_out_lse0,
    &q2_nax_core_ops,
    Q2_WIDE_NAX_SMEM_BYTES,
    VT_F16,
    VT_F32,
);

pub const graph_nax_int8_q2_g64_wide_nax_lse1_f16 = makeQ2WideMapGraph(
    "nax_int8_q2_g64_wide_nax_lse1_f16",
    "Q2G64NaxSmallMLse1Loader",
    "Q2G64Pass1Store",
    "Q2G64WideNaxCore",
    &q2_p1_in_ops,
    &q2_p1_out_lse1,
    &q2_nax_core_ops,
    Q2_WIDE_NAX_SMEM_BYTES,
    VT_F16,
    VT_F32,
);

pub const graph_nax_int8_q2_g64_wide_nax_m128_bn64_lse0_f16 = makeQ2WideMapGraph(
    "nax_int8_q2_g64_wide_nax_m128_bn64_lse0_f16",
    "Q2G64NaxSmallMLse0Loader",
    "Q2G64Pass1Store",
    "Q2G64WideNaxM128Bn64Core",
    &q2_p1_in_ops,
    &q2_p1_out_lse0,
    &q2_nax_core_ops,
    Q2_WIDE_NAX_M128_BN64_SMEM_BYTES,
    VT_F16,
    VT_F32,
);

pub const graph_nax_int8_q2_g64_wide_nax_m128_bn64_lse1_f16 = makeQ2WideMapGraph(
    "nax_int8_q2_g64_wide_nax_m128_bn64_lse1_f16",
    "Q2G64NaxSmallMLse1Loader",
    "Q2G64Pass1Store",
    "Q2G64WideNaxM128Bn64Core",
    &q2_p1_in_ops,
    &q2_p1_out_lse1,
    &q2_nax_core_ops,
    Q2_WIDE_NAX_M128_BN64_SMEM_BYTES,
    VT_F16,
    VT_F32,
);

// Kept runtime-Params: M5 Ultra Tier-2 proof measured zero gain for Q2 Pass-1 (gemv_top32 & nax_smallm).
pub const graph_nax_int8_q2_g64_gemv_top32_bm1_lse0_f16 = makeQ2MapGraph("nax_int8_q2_g64_gemv_top32_bm1_lse0_f16", "Q2G64GemvBm1Lse0Loader", "Q2G64Pass1Store", "Q2G64GemvTop32Core", &q2_p1_in_ops, &q2_p1_out_lse0, &q2_gemv_core_ops, Q2_GEMV_BM1_SMEM_BYTES, VT_F16, VT_F32);
pub const graph_nax_int8_q2_g64_gemv_top32_bm1_lse1_f16 = makeQ2MapGraph("nax_int8_q2_g64_gemv_top32_bm1_lse1_f16", "Q2G64GemvBm1Lse1Loader", "Q2G64Pass1Store", "Q2G64GemvTop32Core", &q2_p1_in_ops, &q2_p1_out_lse1, &q2_gemv_core_ops, Q2_GEMV_BM1_SMEM_BYTES, VT_F16, VT_F32);

const Q2_RERANK_LSE_FN_CONSTS = [_][]const u8{ "vocab", "num_tgs", "n_tot", "k_dim", "topk" };

// Specialized via Metal function constants (M5 Ultra Tier-2 proof: 2-6% faster for Q2 rerank LSE).
pub const graph_nax_int8_q2_top32_rerank_blk_lse_f16 = makeQ2MapGraphWithFnConsts(
    "nax_int8_q2_top32_rerank_blk_lse_f16",
    "Q2Top32RerankBlkLseLoader",
    "Q2Top32RerankStore",
    "Q2Top32RerankBlkCore",
    &.{ q2RoBuf("x_rot", VT_F16), q2RoBuf("wq", VT_I8), q2RoBuf("ws", VT_F32), q2RoBuf("out_v", VT_F32), q2RoBuf("out_i", VT_I32), q2RoBuf("out_max", VT_F32), q2RoBuf("out_sum", VT_F32) },
    &.{ q2WoBuf("top_ids", VT_I32), q2WoBuf("top_lps", VT_F32) },
    &.{ q2U32Param("vocab"), q2U32Param("num_tgs"), q2U32Param("n_tot"), q2U32Param("k_dim"), q2U32Param("topk") },
    Q2_RERANK_LSE_SMEM_BYTES,
    VT_F16,
    VT_I32,
    &Q2_RERANK_LSE_FN_CONSTS,
);

// Kept runtime-Params: M5 Ultra Tier-2 proof showed gain on LSE rerank only (nolse_k16 unchanged).
pub const graph_nax_int8_q2_top32_rerank_blk_nolse_k16_f16 = makeQ2MapGraph(
    "nax_int8_q2_top32_rerank_blk_nolse_k16_f16",
    "Q2Top32RerankBlkNoLseK16Loader",
    "Q2Top32RerankStore",
    "Q2Top32RerankBlkCore",
    &.{ q2RoBuf("x_rot", VT_F16), q2RoBuf("wq", VT_I8), q2RoBuf("ws", VT_F32), q2RoBuf("out_v", VT_F32), q2RoBuf("out_i", VT_I32) },
    &.{q2WoBuf("top_ids", VT_I32)},
    &.{ q2U32Param("vocab"), q2U32Param("num_tgs"), q2U32Param("n_tot"), q2U32Param("k_dim"), q2U32Param("topk") },
    Q2_RERANK_NOLSE_K16_SMEM_BYTES,
    VT_F16,
    VT_I32,
);

pub const graph_nax_int8_q2_top32_rerank_blk_lse_bf16 = makeQ2MapGraphWithFnConsts(
    "nax_int8_q2_top32_rerank_blk_lse_bf16",
    "Q2Top32RerankBlkLseBf16Loader",
    "Q2Top32RerankStore",
    "Q2Top32RerankBlkCore",
    &.{ q2RoBuf("x_rot", VT_BF16), q2RoBuf("wq", VT_I8), q2RoBuf("ws", VT_F32), q2RoBuf("out_v", VT_F32), q2RoBuf("out_i", VT_I32), q2RoBuf("out_max", VT_F32), q2RoBuf("out_sum", VT_F32) },
    &.{ q2WoBuf("top_ids", VT_I32), q2WoBuf("top_lps", VT_F32) },
    &.{ q2U32Param("vocab"), q2U32Param("num_tgs"), q2U32Param("n_tot"), q2U32Param("k_dim"), q2U32Param("topk") },
    Q2_RERANK_LSE_SMEM_BYTES,
    VT_BF16,
    VT_I32,
    &Q2_RERANK_LSE_FN_CONSTS,
);

pub const graph_nax_int8_q2_top32_rerank_blk_nolse_k16_bf16 = makeQ2MapGraph(
    "nax_int8_q2_top32_rerank_blk_nolse_k16_bf16",
    "Q2Top32RerankBlkNoLseK16Bf16Loader",
    "Q2Top32RerankStore",
    "Q2Top32RerankBlkCore",
    &.{ q2RoBuf("x_rot", VT_BF16), q2RoBuf("wq", VT_I8), q2RoBuf("ws", VT_F32), q2RoBuf("out_v", VT_F32), q2RoBuf("out_i", VT_I32) },
    &.{q2WoBuf("top_ids", VT_I32)},
    &.{ q2U32Param("vocab"), q2U32Param("num_tgs"), q2U32Param("n_tot"), q2U32Param("k_dim"), q2U32Param("topk") },
    Q2_RERANK_NOLSE_K16_SMEM_BYTES,
    VT_BF16,
    VT_I32,
);

fn makeHintV2Q2RerankLseGraph(comptime id: []const u8, comptime loader_sym: []const u8, comptime x_vt: c.ValueType) tree.Graph {
    return makeQ2MapGraphWithFnConsts(
        id,
        loader_sym,
        "Q2Top32RerankStore",
        "Q2Top32RerankBlkCore",
        &.{ q2RoBuf("x_rot", x_vt), q2RoBuf("wq", VT_U8), q2RoBuf("w_ms", VT_U8), q2RoBuf("ws", VT_F32), q2RoBuf("out_v", VT_F32), q2RoBuf("out_i", VT_I32), q2RoBuf("out_max", VT_F32), q2RoBuf("out_sum", VT_F32) },
        &.{ q2WoBuf("top_ids", VT_I32), q2WoBuf("top_lps", VT_F32) },
        &.{ q2U32Param("vocab"), q2U32Param("num_tgs"), q2U32Param("n_tot"), q2U32Param("k_dim"), q2U32Param("topk") },
        Q2_RERANK_LSE_SMEM_BYTES,
        x_vt,
        VT_I32,
        &Q2_RERANK_LSE_FN_CONSTS,
    );
}

fn makeHintV2Q2RerankNoLseGraph(comptime id: []const u8, comptime loader_sym: []const u8, comptime x_vt: c.ValueType) tree.Graph {
    return makeQ2MapGraph(
        id,
        loader_sym,
        "Q2Top32RerankStore",
        "Q2Top32RerankBlkCore",
        &.{ q2RoBuf("x_rot", x_vt), q2RoBuf("wq", VT_U8), q2RoBuf("w_ms", VT_U8), q2RoBuf("ws", VT_F32), q2RoBuf("out_v", VT_F32), q2RoBuf("out_i", VT_I32) },
        &.{q2WoBuf("top_ids", VT_I32)},
        &.{ q2U32Param("vocab"), q2U32Param("num_tgs"), q2U32Param("n_tot"), q2U32Param("k_dim"), q2U32Param("topk") },
        Q2_RERANK_NOLSE_K16_SMEM_BYTES,
        x_vt,
        VT_I32,
    );
}

pub const graph_nax_int8_q2_top32_rerank_blk_hint4v2_lse_f16 = makeHintV2Q2RerankLseGraph("nax_int8_q2_top32_rerank_blk_hint4v2_lse_f16", "Q2Top32RerankBlkHint4v2LseLoader", VT_F16);
pub const graph_nax_int8_q2_top32_rerank_blk_hint4v2_nolse_k16_f16 = makeHintV2Q2RerankNoLseGraph("nax_int8_q2_top32_rerank_blk_hint4v2_nolse_k16_f16", "Q2Top32RerankBlkHint4v2NoLseK16Loader", VT_F16);
pub const graph_nax_int8_q2_top32_rerank_blk_hint4v2_lse_bf16 = makeHintV2Q2RerankLseGraph("nax_int8_q2_top32_rerank_blk_hint4v2_lse_bf16", "Q2Top32RerankBlkHint4v2LseBf16Loader", VT_BF16);
pub const graph_nax_int8_q2_top32_rerank_blk_hint4v2_nolse_k16_bf16 = makeHintV2Q2RerankNoLseGraph("nax_int8_q2_top32_rerank_blk_hint4v2_nolse_k16_bf16", "Q2Top32RerankBlkHint4v2NoLseK16Bf16Loader", VT_BF16);

pub const graph_nax_int8_q2_top32_rerank_blk_hint5v2_lse_f16 = makeHintV2Q2RerankLseGraph("nax_int8_q2_top32_rerank_blk_hint5v2_lse_f16", "Q2Top32RerankBlkHint5v2LseLoader", VT_F16);
pub const graph_nax_int8_q2_top32_rerank_blk_hint5v2_nolse_k16_f16 = makeHintV2Q2RerankNoLseGraph("nax_int8_q2_top32_rerank_blk_hint5v2_nolse_k16_f16", "Q2Top32RerankBlkHint5v2NoLseK16Loader", VT_F16);
pub const graph_nax_int8_q2_top32_rerank_blk_hint5v2_lse_bf16 = makeHintV2Q2RerankLseGraph("nax_int8_q2_top32_rerank_blk_hint5v2_lse_bf16", "Q2Top32RerankBlkHint5v2LseBf16Loader", VT_BF16);
pub const graph_nax_int8_q2_top32_rerank_blk_hint5v2_nolse_k16_bf16 = makeHintV2Q2RerankNoLseGraph("nax_int8_q2_top32_rerank_blk_hint5v2_nolse_k16_bf16", "Q2Top32RerankBlkHint5v2NoLseK16Bf16Loader", VT_BF16);

pub const graph_nax_int8_q2_top32_rerank_blk_hint6v2_lse_f16 = makeHintV2Q2RerankLseGraph("nax_int8_q2_top32_rerank_blk_hint6v2_lse_f16", "Q2Top32RerankBlkHint6v2LseLoader", VT_F16);
pub const graph_nax_int8_q2_top32_rerank_blk_hint6v2_nolse_k16_f16 = makeHintV2Q2RerankNoLseGraph("nax_int8_q2_top32_rerank_blk_hint6v2_nolse_k16_f16", "Q2Top32RerankBlkHint6v2NoLseK16Loader", VT_F16);
pub const graph_nax_int8_q2_top32_rerank_blk_hint6v2_lse_bf16 = makeHintV2Q2RerankLseGraph("nax_int8_q2_top32_rerank_blk_hint6v2_lse_bf16", "Q2Top32RerankBlkHint6v2LseBf16Loader", VT_BF16);
pub const graph_nax_int8_q2_top32_rerank_blk_hint6v2_nolse_k16_bf16 = makeHintV2Q2RerankNoLseGraph("nax_int8_q2_top32_rerank_blk_hint6v2_nolse_k16_bf16", "Q2Top32RerankBlkHint6v2NoLseK16Bf16Loader", VT_BF16);

fn makeHint4v2UnpackGraph(
    comptime id: []const u8,
    comptime loader_sym: []const u8,
    comptime ms_vt: c.ValueType,
) tree.Graph {
    const tiles = [_]c.TileShape{.{ .m = 1, .n = 64, .k = SUPPORTED_K_OUT }};
    const slots: tree.MapSlotContracts = .{
        .in = .{
            .accepted_granularity = .row_segment,
            .accepted_tiles = &tiles,
            .accepted_type_pairs = &.{.{ .in = VT_U8, .out = VT_U8 }},
            .accepted_width_ratio = RATIO_1_1,
            .accepted_transforms = c.TransformSet.only_none,
            .available_context = FULL_CONTEXT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .supports_load_before_prologue = false,
        },
        .store = .{
            .accepted_granularity = .row_segment,
            .accepted_tiles = &tiles,
            .accepted_type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
            .accepted_width_ratio = RATIO_1_1,
            .accepted_transforms = c.TransformSet.only_none,
            .available_context = FULL_CONTEXT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .supports_load_before_prologue = false,
        },
    };
    const in_ops = [_]c.OperandDecl{
        q2RoBuf("w_pack", VT_U8),
        q2RoBuf("m_scales", ms_vt),
    };
    const out_ops = [_]c.OperandDecl{
        q2WoBuf("q_out", VT_I8),
    };
    const core_ops = [_]c.OperandDecl{
        q2U32Param("total_rows"),
        q2U32Param("k_dim"),
        q2U32Param("grid_blocks"),
    };
    const loader_node = comptime tree.KernelNode.init(
        id ++ "_loader",
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &tiles,
            .type_pairs = &.{.{ .in = VT_U8, .out = VT_U8 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &in_ops,
            .needs_context = COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = SUPPORTED_K_OUT,
            .cpp_symbol = loader_sym,
            .cpp_header = "nax_int8/hint4v2_unpack_core.qkh.hpp",
        },
        refHint4lDecode,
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
            .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &out_ops,
            .needs_context = COL_CONTEXT,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = SUPPORTED_K_OUT,
            .cpp_symbol = "Hint4v2UnpackStore",
            .cpp_header = "nax_int8/hint4v2_unpack_core.qkh.hpp",
        },
        refHint4lDecode,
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
                    .type_pairs = &.{.{ .in = VT_U8, .out = VT_I8 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &core_ops,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = SUPPORTED_K_OUT,
                    .cpp_symbol = "Hint4v2UnpackG16Core",
                    .cpp_header = "nax_int8/hint4v2_unpack_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                0,
                refHint4lDecode,
                METAL_ONLY_BACKEND,
                .{ .in = &loader_node, .store = &store_node },
                slots,
            ),
        },
    };
}

pub const graph_nax_int8_hint2v2_g8m5_unpack_g16_i8 = makeHint4v2UnpackGraph(
    "nax_int8_hint2v2_g8m5_unpack_g16_i8",
    "Hint2v2G8M5UnpackLoader",
    VT_U8,
);
pub const graph_nax_int8_hint4v2_s16d16_unpack_g16_i8 = makeHint4v2UnpackGraph(
    "nax_int8_hint4v2_s16d16_unpack_g16_i8",
    "Hint4v2S16D16UnpackLoader",
    VT_U8,
);
pub const graph_nax_int8_hint5v2_s16d16_unpack_g16_i8 = makeHint4v2UnpackGraph(
    "nax_int8_hint5v2_s16d16_unpack_g16_i8",
    "Hint5v2S16D16UnpackLoader",
    VT_U8,
);
pub const graph_nax_int8_hint6v2_s16d16_unpack_g16_i8 = makeHint4v2UnpackGraph(
    "nax_int8_hint6v2_s16d16_unpack_g16_i8",
    "Hint6v2S16D16UnpackLoader",
    VT_U8,
);
pub const graph_nax_int8_hint3v2_s16d16_unpack_g16_i8 = makeHint4v2UnpackGraph(
    "nax_int8_hint3v2_s16d16_unpack_g16_i8",
    "Hint3v2S16D16UnpackLoader",
    VT_U8,
);

pub const Hint4v2UnpackParams = params.HostParamsType(graph_nax_int8_hint4v2_s16d16_unpack_g16_i8.single);

const NSG4_F32_COUNT: u32 = MAX_COMPILED_F32_BM - FAST1_MAX_BM; // BM=7..8 -> 2
const FAST1_BF16_COUNT: u32 = FAST1_BF16_BMS.len; // BM in {1, 4, 5, 6} served in BF16 at N=248320 (`RPT=2, BN=16`)
const TOTAL_GEMV_GRAPHS: u32 = MAX_COMPILED_BM + FAST1_BF16_COUNT + FAST1_MAX_BM + NSG4_F32_COUNT; // 16 + 4 + 6 + 2 = 28
const HINTV2_GEMV_WIDTH_COUNT: u32 = 3; // HINT4v2, HINT5v2, HINT6v2
const TOTAL_HINTV2_GEMV_GRAPHS: u32 = HINTV2_GEMV_WIDTH_COUNT * TOTAL_GEMV_GRAPHS; // 84

const ExtraGraphSpec = struct {
    graph: tree.Graph,
    served_base_name: ?[]const u8 = null,
    unserved_math_mode: ?[]const u8 = null,
};

const EXTRA_GRAPHS = [_]ExtraGraphSpec{
    .{ .graph = graph_nax_int8_moe_swiglu_rot_512_bf16 },
    .{ .graph = graph_nax_int8_moe_sum_topk_shared_v4_bf16 },
    .{ .graph = graph_nax_int8_moe_sum_topk_shared_v4_tg32_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_moe_sum_topk_shared_inv_v4_bf16 },
    .{ .graph = graph_nax_int8_moe_group_small_m_desc_e256 },
    .{ .graph = graph_nax_int8_moe_rot_router_gate_k2048_e256_bf16 },
    .{ .graph = graph_nax_int8_moe_rot_router_gate_ek_e256_k2048_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_moe_router_softmax_e256_k8_bf16 },
    .{ .graph = graph_nax_int8_moe_router_softmax_gate_k2048_e256_k8_bf16 },
    .{ .graph = graph_nax_int8_moe_group_small_m_hybrid_e256_th4 },
    .{ .graph = graph_nax_int8_moe_router_topk_gate_prefill_i8_k2048_e256_k8_bf16 },
    .{ .graph = graph_nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk4 },
    .{ .graph = graph_nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk1 },
    .{ .graph = graph_nax_int8_moe_router_splitn_softmax_i8_k2048_e256_k8_sk4_bf16 },
    .{ .graph = graph_nax_int8_moe_router_splitn_softmax_i8_k2048_e256_k8_sk1_bf16 },
    .{ .graph = graph_nax_int8_moe_route_tiles_b256_e256_k8_bm64 },
    .{ .graph = graph_nax_int8_moe_route_hist_b256_e256_ntg16 },
    .{ .graph = graph_nax_int8_moe_route_scan_b256_e256_bm64_ntg16 },
    .{ .graph = graph_nax_int8_moe_route_scatter_b256_e256_k8_ntg16 },
    .{ .graph = graph_nax_int8_moe_route_par_fast_inv_e256_bm32_k8_h17 },
    .{ .graph = graph_nax_int8_moe_route_par_pass1_e256 },
    .{ .graph = graph_nax_int8_moe_route_par_pass2_inv_e256_bm32_k8_h17 },
    .{ .graph = graph_nax_int8_moe_det5_build_table },
    .{ .graph = graph_nax_int8_moe_det_i32_fin_det5_shared_k2048_v8_bf16 },
    .{ .graph = graph_nax_int8_moe_det_i32_fin_det5_k2048_v8_f32 },
    .{ .graph = graph_nax_int8_moe_coop_stage1_direct_b256_bf16 },
    .{ .graph = graph_nax_int8_moe_coop_stage1_direct_b256_splitw_bf16 },
    .{ .graph = graph_nax_int8_moe_coop_stage1_hint4l_ko32_f2_b256_bf16 },
    .{ .graph = graph_nax_int8_moe_coop_stage1_hint4l_ko64_f1_b256_bf16 },
    .{ .graph = graph_nax_int8_moe_coop_stage1_hint4v2_s16d16_ko32_f2_b256_bf16 },
    .{ .graph = graph_nax_int8_moe_coop_stage1_hint4v2_s16d16_ko64_f1_b256_bf16 },
    .{ .graph = graph_nax_int8_moe_coop_stage1_hint2v2_g8m5_ko32_f2_b256_bf16 },
    .{ .graph = graph_nax_int8_moe_coop_stage1_hint2v2_g8m5_ko64_f1_b256_bf16 },
    .{ .graph = graph_nax_int8_moe_coop_stage1_hint5v2_s16d16_ko32_f2_b256_bf16 },
    .{ .graph = graph_nax_int8_moe_coop_stage1_hint5v2_s16d16_ko64_f1_b256_bf16 },
    .{ .graph = graph_nax_int8_moe_coop_stage1_hint6v2_s16d16_ko32_f2_b256_bf16 },
    .{ .graph = graph_nax_int8_moe_coop_stage1_hint6v2_s16d16_ko64_f1_b256_bf16 },
    .{ .graph = graph_nax_int8_moe_coop_stage1_hint3v2_s16d16_ko32_f2_b256_bf16 },
    .{ .graph = graph_nax_int8_moe_coop_stage1_hint3v2_s16d16_ko64_f1_b256_bf16 },
    .{ .graph = graph_nax_int8_moe_coop_stage2_det5_rc_b256_bm32 },
    .{ .graph = graph_nax_int8_moe_coop_stage2_det5_rc_b256_bm64 },
    .{ .graph = graph_nax_int8_moe_coop_stage2_det5_rc_b256_hint4l_bm32 },
    .{ .graph = graph_nax_int8_moe_coop_stage2_det5_rc_b256_hint4l_bm64 },
    .{ .graph = graph_nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32 },
    .{ .graph = graph_nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm64 },
    .{ .graph = graph_nax_int8_moe_coop_stage2_det5_rc_b256_hint2v2_g8m5_bm32 },
    .{ .graph = graph_nax_int8_moe_coop_stage2_det5_rc_b256_hint2v2_g8m5_bm64 },
    .{ .graph = graph_nax_int8_moe_coop_stage2_det5_rc_b256_hint5v2_s16d16_bm32 },
    .{ .graph = graph_nax_int8_moe_coop_stage2_det5_rc_b256_hint5v2_s16d16_bm64 },
    .{ .graph = graph_nax_int8_moe_coop_stage2_det5_rc_b256_hint6v2_s16d16_bm32 },
    .{ .graph = graph_nax_int8_moe_coop_stage2_det5_rc_b256_hint6v2_s16d16_bm64 },
    .{ .graph = graph_nax_int8_moe_coop_stage2_det5_rc_b256_hint3v2_s16d16_bm32 },
    .{ .graph = graph_nax_int8_moe_coop_stage2_det5_rc_b256_hint3v2_s16d16_bm64 },
    .{ .graph = graph_nax_int8_hint4l_moe_grouped_gemv_fast_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_hint4v2_s16d16_moe_grouped_gemv_fast_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_hint4l_moe_s2_reuse2_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_hint4v2_s16d16_moe_s2_reuse2_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_hint4l_moe_s1_sorted_out_cold_bf16, .served_base_name = "hint4l_moe_s1_sorted_out_cold" },
    .{ .graph = graph_nax_int8_hint4v2_s16d16_moe_s1_sorted_out_cold_bf16 },
    .{ .graph = graph_nax_int8_hint2v2_g8m5_moe_s1_sorted_out_cold_bf16 },
    .{ .graph = graph_nax_int8_hint5v2_s16d16_moe_s1_sorted_out_cold_bf16 },
    .{ .graph = graph_nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16 },
    .{ .graph = graph_nax_int8_hint3v2_s16d16_moe_s1_sorted_out_cold_bf16 },
    .{ .graph = graph_nax_int8_hint4l_moe_s2_reuse2_sorted_io_cold_bf16, .served_base_name = "hint4l_moe_s2_reuse2_sorted_io_cold" },
    .{ .graph = graph_nax_int8_hint4v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16 },
    .{ .graph = graph_nax_int8_hint2v2_g8m5_moe_s2_reuse2_sorted_io_cold_bf16 },
    .{ .graph = graph_nax_int8_hint5v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16 },
    .{ .graph = graph_nax_int8_hint6v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16 },
    .{ .graph = graph_nax_int8_hint3v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16 },
    .{ .graph = graph_nax_int8_hint4l_moe_hot_s1_ws_bf16, .served_base_name = "hint4l_moe_hot_s1_ws_bf16" },
    .{ .graph = graph_nax_int8_hint4v2_s16d16_moe_hot_s1_ws_bf16 },
    .{ .graph = graph_nax_int8_hint2v2_g8m5_moe_hot_s1_ws_bf16 },
    .{ .graph = graph_nax_int8_hint5v2_s16d16_moe_hot_s1_ws_bf16 },
    .{ .graph = graph_nax_int8_hint6v2_s16d16_moe_hot_s1_ws_bf16 },
    .{ .graph = graph_nax_int8_hint3v2_s16d16_moe_hot_s1_ws_bf16 },
    .{ .graph = graph_nax_int8_hint4l_moe_hot_s2_ws_bf16, .served_base_name = "hint4l_moe_hot_s2_ws_bf16" },
    .{ .graph = graph_nax_int8_hint4v2_s16d16_moe_hot_s2_ws_bf16 },
    .{ .graph = graph_nax_int8_hint2v2_g8m5_moe_hot_s2_ws_bf16 },
    .{ .graph = graph_nax_int8_hint5v2_s16d16_moe_hot_s2_ws_bf16 },
    .{ .graph = graph_nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16 },
    .{ .graph = graph_nax_int8_hint3v2_s16d16_moe_hot_s2_ws_bf16 },
    .{ .graph = graph_nax_int8_hint4v2_s16d16_unpack_g16_i8 },
    .{ .graph = graph_nax_int8_hint2v2_g8m5_unpack_g16_i8 },
    .{ .graph = graph_nax_int8_hint5v2_s16d16_unpack_g16_i8 },
    .{ .graph = graph_nax_int8_hint6v2_s16d16_unpack_g16_i8 },
    .{ .graph = graph_nax_int8_hint3v2_s16d16_unpack_g16_i8 },
    .{ .graph = graph_nax_int8_moe_dense_stage1_swiglu_quant_b256_k2048_i512, .served_base_name = "hint8_moe_dense_stage1_swiglu_quant_b256" },
    .{ .graph = graph_nax_int8_hint8_to_q2_g64, .served_base_name = "tnx_hint8_to_q2_g64" },
    .{ .graph = graph_nax_int8_q2_g64_nax_smallm_lse0_f16, .served_base_name = "tnx_q2_g64_nax_smallm_lse0_k10" },
    .{ .graph = graph_nax_int8_q2_g64_nax_smallm_lse1_f16, .served_base_name = "tnx_q2_g64_nax_smallm_lse1_k10" },
    .{ .graph = graph_nax_int8_q2_g64_wide_nax_lse0_f16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_q2_g64_wide_nax_lse1_f16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_q2_g64_wide_nax_m128_bn64_lse0_f16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_q2_g64_wide_nax_m128_bn64_lse1_f16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_q2_g64_gemv_top32_bm1_lse0_f16, .served_base_name = "tnx_q2_g64_gemv_top32_lse0_k10_sx1_sg1" },
    .{ .graph = graph_nax_int8_q2_g64_gemv_top32_bm1_lse1_f16, .served_base_name = "tnx_q2_g64_gemv_top32_lse1_k10_sx1_sg1" },
    .{ .graph = graph_nax_int8_q2_top32_rerank_blk_lse_f16, .served_base_name = "tnx_q2_top32_rerank_blk_lse" },
    .{ .graph = graph_nax_int8_q2_top32_rerank_blk_nolse_k16_f16, .served_base_name = "tnx_q2_top32_rerank_blk_nolse_k16" },
    .{ .graph = graph_nax_int8_q2_top32_rerank_blk_lse_bf16 },
    .{ .graph = graph_nax_int8_q2_top32_rerank_blk_nolse_k16_bf16 },
    .{ .graph = graph_nax_int8_hint4v2_to_q2_g64, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_hint5v2_to_q2_g64, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_hint6v2_to_q2_g64, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_q2_top32_rerank_blk_hint4v2_lse_f16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_q2_top32_rerank_blk_hint4v2_nolse_k16_f16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_q2_top32_rerank_blk_hint4v2_lse_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_q2_top32_rerank_blk_hint4v2_nolse_k16_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_q2_top32_rerank_blk_hint5v2_lse_f16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_q2_top32_rerank_blk_hint5v2_nolse_k16_f16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_q2_top32_rerank_blk_hint5v2_lse_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_q2_top32_rerank_blk_hint5v2_nolse_k16_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_q2_top32_rerank_blk_hint6v2_lse_f16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_q2_top32_rerank_blk_hint6v2_nolse_k16_f16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_q2_top32_rerank_blk_hint6v2_lse_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_nax_int8_q2_top32_rerank_blk_hint6v2_nolse_k16_bf16, .unserved_math_mode = "mlx_safe" },
};

const INLROT_GEMV_GRAPHS = [_]GraphEntry{
    .{
        .graph = graph_nax_int8_gemv_inlrot_i8_b256f_fast1_m1_bf16,
        .gemv_tile = .{ .bm = 1, .bn = 16, .fg = 256, .nsg = 4, .rpt = 2, .pair = false, .out_f32 = false },
        .unserved_math_mode = "mlx_safe",
    },
};

pub const GRAPHS: [TOTAL_GEMV_GRAPHS + TOTAL_HINTV2_GEMV_GRAPHS + INLROT_GEMV_GRAPHS.len + EXTRA_GRAPHS.len + generic_graphs.GRAPHS.len + w8a16_graphs.GRAPHS.len + legacy_moe_graphs.GRAPHS.len + f5a_graphs.GRAPHS.len + f5b_graphs.GRAPHS.len + moe_unified_graphs.GRAPHS.len]GraphEntry = blk: {
    @setEvalBranchQuota(200_000);
    var entries: [TOTAL_GEMV_GRAPHS + TOTAL_HINTV2_GEMV_GRAPHS + INLROT_GEMV_GRAPHS.len + EXTRA_GRAPHS.len + generic_graphs.GRAPHS.len + w8a16_graphs.GRAPHS.len + legacy_moe_graphs.GRAPHS.len + f5a_graphs.GRAPHS.len + f5b_graphs.GRAPHS.len + moe_unified_graphs.GRAPHS.len]GraphEntry = undefined;
    var idx: usize = 0;
    // 1..16: small/medium-N BF16 (`BM=1` fast3 PAIR=true, `BM=2..16` nsg4 RPT=1); `BM=7..16` also serve the LM head
    for (0..MAX_COMPILED_BM) |i| {
        const bm: u32 = @intCast(i + 1);
        const name = std.fmt.comptimePrint("nax_int8_gemv_i8_b256f_m{d}_bf16", .{bm});
        entries[idx] = .{
            .graph = makeGemvGraph(name, bm, 8, &node_nax_store_bf16),
            .gemv_tile = .{ .bm = bm, .bn = 8, .fg = 256, .nsg = 4, .rpt = 1, .pair = (bm == 1), .out_f32 = false },
        };
        idx += 1;
    }
    // {1, 4, 5, 6}: large-N `fast1` BF16 (`RPT=2, BN=16, PAIR=false`, `NaxStoreBf16`)
    for (FAST1_BF16_BMS) |bm| {
        const name = std.fmt.comptimePrint("nax_int8_gemv_i8_b256f_fast1_m{d}_bf16", .{bm});
        entries[idx] = .{
            .graph = makeGemvGraph(name, bm, 16, &node_nax_store_bf16),
            .gemv_tile = .{ .bm = bm, .bn = 16, .fg = 256, .nsg = 4, .rpt = 2, .pair = false, .out_f32 = false },
        };
        idx += 1;
    }
    // 1..6: large-N `fast1` F32 (`RPT=2, BN=16, PAIR=false`, `NaxStoreF32`)
    for (0..FAST1_MAX_BM) |i| {
        const bm: u32 = @intCast(i + 1);
        const name = std.fmt.comptimePrint("nax_int8_gemv_i8_b256f_fast1_m{d}_f32", .{bm});
        entries[idx] = .{
            .graph = makeGemvGraph(name, bm, 16, &node_nax_store_f32),
            .gemv_tile = .{ .bm = bm, .bn = 16, .fg = 256, .nsg = 4, .rpt = 2, .pair = false, .out_f32 = true },
        };
        idx += 1;
    }
    // 7..8: large-N `nsg4` F32 (`RPT=1, BN=8, PAIR=false`, `NaxStoreF32`)
    for (FAST1_MAX_BM..MAX_COMPILED_F32_BM) |i| {
        const bm: u32 = @intCast(i + 1);
        const name = std.fmt.comptimePrint("nax_int8_gemv_i8_b256f_m{d}_f32", .{bm});
        entries[idx] = .{
            .graph = makeGemvGraph(name, bm, 8, &node_nax_store_f32),
            .gemv_tile = .{ .bm = bm, .bn = 8, .fg = 256, .nsg = 4, .rpt = 1, .pair = false, .out_f32 = true },
        };
        idx += 1;
    }
    // 2D trunk HINT4v2 / HINT5v2 / HINT6v2 (`[N, K/16]` row-major `w_ms`, strict `.mlx_safe`)
    const HintV2GemvWidth = struct {
        tag: []const u8,
        weight_node: *const tree.KernelNode,
    };
    const hintv2_widths = [_]HintV2GemvWidth{
        .{ .tag = "hint4v2", .weight_node = &node_hint4v2_weight_loader },
        .{ .tag = "hint5v2", .weight_node = &node_hint5v2_weight_loader },
        .{ .tag = "hint6v2", .weight_node = &node_hint6v2_weight_loader },
    };
    for (hintv2_widths) |hw| {
        for (0..MAX_COMPILED_BM) |i| {
            const bm: u32 = @intCast(i + 1);
            const name = std.fmt.comptimePrint("nax_int8_gemv_{s}_b256f_m{d}_bf16", .{ hw.tag, bm });
            entries[idx] = .{
                .graph = makeGemvGraphWithWeight(name, bm, 8, hw.weight_node, &node_nax_store_bf16),
                .gemv_tile = .{ .bm = bm, .bn = 8, .fg = 256, .nsg = 4, .rpt = 1, .pair = (bm == 1), .out_f32 = false },
                .unserved_math_mode = "mlx_safe",
            };
            idx += 1;
        }
        for (FAST1_BF16_BMS) |bm| {
            const name = std.fmt.comptimePrint("nax_int8_gemv_{s}_b256f_fast1_m{d}_bf16", .{ hw.tag, bm });
            entries[idx] = .{
                .graph = makeGemvGraphWithWeight(name, bm, 16, hw.weight_node, &node_nax_store_bf16),
                .gemv_tile = .{ .bm = bm, .bn = 16, .fg = 256, .nsg = 4, .rpt = 2, .pair = false, .out_f32 = false },
                .unserved_math_mode = "mlx_safe",
            };
            idx += 1;
        }
        for (0..FAST1_MAX_BM) |i| {
            const bm: u32 = @intCast(i + 1);
            const name = std.fmt.comptimePrint("nax_int8_gemv_{s}_b256f_fast1_m{d}_f32", .{ hw.tag, bm });
            entries[idx] = .{
                .graph = makeGemvGraphWithWeight(name, bm, 16, hw.weight_node, &node_nax_store_f32),
                .gemv_tile = .{ .bm = bm, .bn = 16, .fg = 256, .nsg = 4, .rpt = 2, .pair = false, .out_f32 = true },
                .unserved_math_mode = "mlx_safe",
            };
            idx += 1;
        }
        for (FAST1_MAX_BM..MAX_COMPILED_F32_BM) |i| {
            const bm: u32 = @intCast(i + 1);
            const name = std.fmt.comptimePrint("nax_int8_gemv_{s}_b256f_m{d}_f32", .{ hw.tag, bm });
            entries[idx] = .{
                .graph = makeGemvGraphWithWeight(name, bm, 8, hw.weight_node, &node_nax_store_f32),
                .gemv_tile = .{ .bm = bm, .bn = 8, .fg = 256, .nsg = 4, .rpt = 1, .pair = false, .out_f32 = true },
                .unserved_math_mode = "mlx_safe",
            };
            idx += 1;
        }
    }
    for (INLROT_GEMV_GRAPHS) |ig| {
        entries[idx] = ig;
        idx += 1;
    }
    for (EXTRA_GRAPHS) |eg| {
        entries[idx] = .{
            .graph = eg.graph,
            .gemv_tile = null,
            .served_base_name = eg.served_base_name,
            .unserved_math_mode = eg.unserved_math_mode,
        };
        idx += 1;
    }
    for (generic_graphs.GRAPHS) |gg| {
        entries[idx] = .{
            .graph = gg.graph,
            .gemv_tile = if (gg.gemv_tile) |gt| .{
                .bm = gt.bm,
                .bn = gt.bn,
                .fg = gt.fg,
                .nsg = gt.nsg,
                .rpt = 1,
                .pair = false,
                .out_f32 = false,
            } else null,
            .unserved_math_mode = gg.math_mode,
        };
        idx += 1;
    }
    for (w8a16_graphs.GRAPHS) |wg| {
        entries[idx] = .{
            .graph = wg.graph,
            .gemv_tile = null,
            .served_base_name = wg.served_base_name,
            .unserved_math_mode = wg.unserved_math_mode,
        };
        idx += 1;
    }
    for (legacy_moe_graphs.GRAPHS) |lg| {
        entries[idx] = .{
            .graph = lg.graph,
            .gemv_tile = null,
            .served_base_name = lg.served_base_name,
            .unserved_math_mode = lg.unserved_math_mode,
        };
        idx += 1;
    }
    for (f5a_graphs.GRAPHS) |fg| {
        entries[idx] = .{
            .graph = fg.graph,
            .gemv_tile = null,
            .served_base_name = null,
            .unserved_math_mode = fg.unserved_math_mode,
        };
        idx += 1;
    }
    for (f5b_graphs.GRAPHS) |fg| {
        entries[idx] = .{
            .graph = fg.graph,
            .gemv_tile = null,
            .served_base_name = null,
            .unserved_math_mode = fg.unserved_math_mode,
        };
        idx += 1;
    }
    for (moe_unified_graphs.GRAPHS) |ug| {
        entries[idx] = .{
            .graph = ug.graph,
            .gemv_tile = null,
            .served_base_name = null,
            .unserved_math_mode = ug.unserved_math_mode,
        };
        idx += 1;
    }
    if (idx != entries.len) @compileError("GRAPHS entry count mismatch");
    break :blk entries;
};

pub const graph_nax_int8_gemv_i8_b256f_m1_bf16 = GRAPHS[0].graph;
pub const graph_nax_int8_gemv_hint4v2_b256f_m1_bf16 = GRAPHS[TOTAL_GEMV_GRAPHS].graph;

pub const GemvParams = params.HostParamsType(graph_nax_int8_gemv_i8_b256f_m1_bf16.single);

pub const SwigluRotParams = params.HostParamsType(graph_nax_int8_moe_swiglu_rot_512_bf16.single);

pub const SumTopkParams = params.HostParamsType(graph_nax_int8_moe_sum_topk_shared_inv_v4_bf16.single);

pub const MoeGroupSmallMParams = params.HostParamsType(graph_nax_int8_moe_group_small_m_hybrid_e256_th4.single);

pub const MoeRotRouterGateParams = params.HostParamsType(graph_nax_int8_moe_rot_router_gate_k2048_e256_bf16.single);

pub const MoeCoopStage1SplitWParams = params.HostParamsType(graph_nax_int8_moe_coop_stage1_direct_b256_splitw_bf16.single);

comptime {
    @setEvalBranchQuota(500_000);
    for (GRAPHS) |entry| {
        const root = entry.graph.single;
        const abi = params.deriveRootAbiLayout(root, .metal);
        const rid = root.id();
        if (std.mem.startsWith(u8, rid, "nax_int8_moe_router_softmax") or
            std.mem.eql(u8, rid, "nax_int8_hint4l_moe_grouped_gemv_fast_bf16") or
            std.mem.eql(u8, rid, "nax_int8_hint4v2_s16d16_moe_grouped_gemv_fast_bf16") or
            std.mem.eql(u8, rid, "nax_int8_hint4l_moe_s2_reuse2_bf16") or
            std.mem.eql(u8, rid, "nax_int8_hint4v2_s16d16_moe_s2_reuse2_bf16") or
            std.mem.eql(u8, rid, "nax_int8_hint4l_moe_s1_sorted_out_cold_bf16") or
            std.mem.eql(u8, rid, "nax_int8_hint4v2_s16d16_moe_s1_sorted_out_cold_bf16") or
            std.mem.eql(u8, rid, "nax_int8_hint2v2_g8m5_moe_s1_sorted_out_cold_bf16") or
            std.mem.eql(u8, rid, "nax_int8_hint5v2_s16d16_moe_s1_sorted_out_cold_bf16") or
            std.mem.eql(u8, rid, "nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16") or
            std.mem.eql(u8, rid, "nax_int8_hint3v2_s16d16_moe_s1_sorted_out_cold_bf16") or
            std.mem.eql(u8, rid, "nax_int8_hint4l_moe_s2_reuse2_sorted_io_cold_bf16") or
            std.mem.eql(u8, rid, "nax_int8_hint4v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16") or
            std.mem.eql(u8, rid, "nax_int8_hint2v2_g8m5_moe_s2_reuse2_sorted_io_cold_bf16") or
            std.mem.eql(u8, rid, "nax_int8_hint5v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16") or
            std.mem.eql(u8, rid, "nax_int8_hint6v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16") or
            std.mem.eql(u8, rid, "nax_int8_hint3v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16") or
            std.mem.eql(u8, rid, "nax_int8_hint4l_moe_hot_s1_ws_bf16") or
            std.mem.eql(u8, rid, "nax_int8_hint4v2_s16d16_moe_hot_s1_ws_bf16") or
            std.mem.eql(u8, rid, "nax_int8_hint2v2_g8m5_moe_hot_s1_ws_bf16") or
            std.mem.eql(u8, rid, "nax_int8_hint5v2_s16d16_moe_hot_s1_ws_bf16") or
            std.mem.eql(u8, rid, "nax_int8_hint6v2_s16d16_moe_hot_s1_ws_bf16") or
            std.mem.eql(u8, rid, "nax_int8_hint3v2_s16d16_moe_hot_s1_ws_bf16") or
            std.mem.eql(u8, rid, "nax_int8_hint4l_moe_hot_s2_ws_bf16") or
            std.mem.eql(u8, rid, "nax_int8_hint4v2_s16d16_moe_hot_s2_ws_bf16") or
            std.mem.eql(u8, rid, "nax_int8_hint2v2_g8m5_moe_hot_s2_ws_bf16") or
            std.mem.eql(u8, rid, "nax_int8_hint5v2_s16d16_moe_hot_s2_ws_bf16") or
            std.mem.eql(u8, rid, "nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16") or
            std.mem.eql(u8, rid, "nax_int8_hint3v2_s16d16_moe_hot_s2_ws_bf16") or
            std.mem.eql(u8, rid, "nax_int8_moe_det5_build_table") or
            std.mem.eql(u8, rid, "nax_int8_moe_rot_router_gate_ek_e256_k2048_bf16") or
            std.mem.eql(u8, rid, "nax_int8_moe_route_scan_b256_e256_bm64_ntg16") or
            std.mem.startsWith(u8, rid, "nax_int8_moe_unified_decode_") or
            (std.mem.startsWith(u8, rid, "nax_int8_f5a_") and !std.mem.startsWith(u8, rid, "nax_int8_f5a_moe_coop_")))
        {
            if (abi.hasParamsBinding()) {
                @compileError("zero-param graphs must elide QS_PARAM binding");
            }
            continue;
        }
        const expected_size: usize = if (std.mem.eql(u8, rid, "nax_int8_moe_unified_mid_fwht256_bf16"))
            @sizeOf(moe_unified_graphs.MoeUnifiedMidFwhtParams)
        else if (std.mem.startsWith(u8, rid, "nax_int8_f5a_moe_coop_"))
            @sizeOf(f5a_graphs.F5aXsRowsParams)
        else if (std.mem.startsWith(u8, rid, "nax_int8_f5b_s15_"))
            @sizeOf(f5b_graphs.F5bMRowsSoftcapParams)
        else if (std.mem.startsWith(u8, rid, "nax_int8_f5b_"))
            @sizeOf(f5b_graphs.F5bSoftcapParams)
        else if (std.mem.eql(u8, rid, "nax_int8_hint2v2_g8m5_unpack_g16_i8") or
            std.mem.eql(u8, rid, "nax_int8_hint4v2_s16d16_unpack_g16_i8") or
            std.mem.eql(u8, rid, "nax_int8_hint5v2_s16d16_unpack_g16_i8") or
            std.mem.eql(u8, rid, "nax_int8_hint6v2_s16d16_unpack_g16_i8") or
            std.mem.eql(u8, rid, "nax_int8_hint3v2_s16d16_unpack_g16_i8"))
            @sizeOf(Hint4v2UnpackParams)
        else if (std.mem.eql(u8, rid, "nax_int8_moe_coop_stage1_direct_b256_splitw_bf16"))
            @sizeOf(MoeCoopStage1SplitWParams)
        else if (std.mem.eql(u8, rid, "nax_int8_hint8_to_q2_g64") or
            std.mem.eql(u8, rid, "nax_int8_hint4v2_to_q2_g64") or
            std.mem.eql(u8, rid, "nax_int8_hint5v2_to_q2_g64") or
            std.mem.eql(u8, rid, "nax_int8_hint6v2_to_q2_g64"))
            @sizeOf(Hint8ToQ2Params)
        else if (std.mem.startsWith(u8, rid, "nax_int8_q2_g64_nax_smallm_") or
            std.mem.startsWith(u8, rid, "nax_int8_q2_g64_wide_nax_"))
            @sizeOf(Q2NaxSmallMParams)
        else if (std.mem.startsWith(u8, rid, "nax_int8_q2_g64_gemv_top32_"))
            @sizeOf(Q2GemvTop32Params)
        else if (std.mem.startsWith(u8, rid, "nax_int8_q2_top32_rerank_blk_"))
            @sizeOf(Q2RerankBlkParams)
        else if (std.mem.startsWith(u8, rid, "nax_int8_gemm_") or
            std.mem.startsWith(u8, rid, "nax_int8_narrow_"))
            @sizeOf(generic_graphs.NaxInt8GemmParams)
        else if (std.mem.startsWith(u8, rid, "nax_int8_moe_i8_b256f_") or
            std.mem.startsWith(u8, rid, "nax_int8_moe_hint4l_g16_"))
            @sizeOf(generic_graphs.NaxInt8MoeParams)
        else if (std.mem.startsWith(u8, rid, "nax_int8_moe_det_i32_finalize_") or
            std.mem.startsWith(u8, rid, "nax_int8_moe_det5_finalize_"))
            @sizeOf(generic_graphs.MoeDetI32FinalizeParams)
        else if (std.mem.eql(u8, rid, "nax_int8_moe_det5_hash_build"))
            @sizeOf(generic_graphs.MoeDet5HashBuildParams)
        else if (std.mem.startsWith(u8, rid, "nax_int8_w8a16_b256_m3_") or
            std.mem.startsWith(u8, rid, "nax_int8_w8a16_hw_m3_"))
            @sizeOf(w8a16_graphs.W8A16Multi3Params)
        else if (std.mem.startsWith(u8, rid, "nax_int8_w8a16_"))
            @sizeOf(w8a16_graphs.W8A16Params)
        else if (std.mem.eql(u8, rid, "nax_int8_moe_add_shared_gate_bf16"))
            @sizeOf(legacy_moe_graphs.MoeAddSharedGateParams)
        else if (std.mem.eql(u8, rid, "nax_int8_moe_gather_x_i8"))
            @sizeOf(legacy_moe_graphs.MoeGatherXParams)
        else if (std.mem.eql(u8, rid, "nax_int8_moe_swiglu_quant_bf16"))
            @sizeOf(legacy_moe_graphs.MoeSwigluQuantParams)
        else if (std.mem.eql(u8, rid, "nax_int8_moe_coop_stage1_pre_b256"))
            @sizeOf(legacy_moe_graphs.MoeCoopStage1PreB256Params)
        else if (std.mem.eql(u8, rid, "nax_int8_hint4l_moe_regdirect_s1_swiglu_bf16"))
            @sizeOf(legacy_moe_graphs.Hint4lMoeRegdirectS1Params)
        else if (std.mem.eql(u8, rid, "nax_int8_hint4l_moe_regdirect_s2_sorted_bf16"))
            @sizeOf(legacy_moe_graphs.Hint4lMoeRegdirectS2Params)
        else if (std.mem.eql(u8, rid, "nax_int8_hint4v2_s16d16_moe_regdirect_s1_swiglu_bf16"))
            @sizeOf(legacy_moe_graphs.Hint4v2MoeRegdirectS1Params)
        else if (std.mem.eql(u8, rid, "nax_int8_hint4v2_s16d16_moe_regdirect_s2_sorted_bf16"))
            @sizeOf(legacy_moe_graphs.Hint4v2MoeRegdirectS2Params)
        else if (std.mem.eql(u8, rid, "nax_int8_hint5v2_s16d16_moe_regdirect_s1_swiglu_bf16"))
            @sizeOf(legacy_moe_graphs.Hint5v2MoeRegdirectS1Params)
        else if (std.mem.eql(u8, rid, "nax_int8_hint5v2_s16d16_moe_regdirect_s2_sorted_bf16"))
            @sizeOf(legacy_moe_graphs.Hint5v2MoeRegdirectS2Params)
        else if (std.mem.eql(u8, rid, "nax_int8_hint6v2_s16d16_moe_regdirect_s1_swiglu_bf16"))
            @sizeOf(legacy_moe_graphs.Hint6v2MoeRegdirectS1Params)
        else if (std.mem.eql(u8, rid, "nax_int8_hint6v2_s16d16_moe_regdirect_s2_sorted_bf16"))
            @sizeOf(legacy_moe_graphs.Hint6v2MoeRegdirectS2Params)
        else if (std.mem.eql(u8, rid, "nax_int8_hint3v2_s16d16_moe_regdirect_s1_swiglu_bf16"))
            @sizeOf(legacy_moe_graphs.Hint3v2MoeRegdirectS1Params)
        else if (std.mem.eql(u8, rid, "nax_int8_hint3v2_s16d16_moe_regdirect_s2_sorted_bf16"))
            @sizeOf(legacy_moe_graphs.Hint3v2MoeRegdirectS2Params)
        else if (std.mem.eql(u8, rid, "nax_int8_hint2v2_g8m5_moe_regdirect_s1_swiglu_bf16"))
            @sizeOf(legacy_moe_graphs.Hint2v2MoeRegdirectS1Params)
        else if (std.mem.eql(u8, rid, "nax_int8_hint2v2_g8m5_moe_regdirect_s2_sorted_bf16"))
            @sizeOf(legacy_moe_graphs.Hint2v2MoeRegdirectS2Params)
        else switch (root) {
            .gemv => @sizeOf(GemvParams),
            .map => @sizeOf(SumTopkParams),
            else => @compileError("unexpected root kind"),
        };
        if (abi.params_size != expected_size) {
            @compileError("Params ABI size mismatch");
        }
        if (!abi.hasParamsBinding()) {
            @compileError("expected params binding presence");
        }
    }
}
