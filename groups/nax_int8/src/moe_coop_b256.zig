// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for composable Prefill Coop B256 HINT8/HINT4L MoE
//! Stage-1 (`L157` single-W, `L315` split-W, inline 4-bit HINT4L-G16 `f1`) and Stage-2 DET5 (`L187` BM=32, `L213` BM=64):
//!   1. `nax_int8_moe_coop_stage1_direct_b256_bf16`           (`L157`, MODE 36 single-W)
//!   2. `nax_int8_moe_coop_stage1_direct_b256_splitw_bf16`    (`L315`, MODE 36 split-W)
//!   3. `nax_int8_moe_coop_stage1_hint4l_ko32_f2_b256_bf16`   (inline 4-bit HINT4L-G16 K-outer BM=32 BN=32 F=2 4SG)
//!   4. `nax_int8_moe_coop_stage1_hint4l_ko64_f1_b256_bf16`   (inline 4-bit HINT4L-G16 K-outer BM=64 BN=32 F=1 4SG)
//!   5. `nax_int8_moe_coop_stage2_det5_rc_b256_bm32`          (`L187`, MODE 2 DET5 RC BM=32, SUB_N=2)
//!   6. `nax_int8_moe_coop_stage2_det5_rc_b256_bm64`          (`L213`, MODE 2 DET5 RC BM=64, SUB_N=1)
//!
//! ## Single-owner Domain & Ordering Contracts
//! All allowed bounds (`STAGE1_DOMAIN`, `STAGE1_SPLITW_DOMAIN`, `STAGE2_BM32_DOMAIN`,
//! `STAGE2_BM64_DOMAIN`) are owned here and imported directly by `tests/gpu_moe_coop_b256_gate.zig`.
//!
//! Ordering:
//!   - Caller MUST issue `enc.memoryBarrierBuffers()` after any producer of inputs (`xq`/`xs`/
//!     `tiles`/`tcount`/`rmap`/`act_q`/`act_s`/`order`/`scores`) and before any consumer of outputs.
//!   - Stage 2 DET5 outputs (`y`, `ovf_idx`, `ovf_val`, `ovf_cnt`) MUST be zero-initialized before
//!     `encodeMoeCoopStage2Det5B256` because the kernel accumulates into them with relaxed atomics.

const std = @import("std");
const qs = @import("quicksilver");
const op_contract = qs.op_contract;
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const dispatch = @import("dispatch.zig");
const hint4l_moe_hybrid = @import("hint4l_moe_hybrid.zig");

pub const HintPromptFormat = hint4l_moe_hybrid.HintPromptFormat;
const validateHint4Ms = hint4l_moe_hybrid.validateHint4Ms;
const DT_U64_OR_U8 = op_contract.DTypeSet.fromSlice(&.{ .uint64, .uint8 });

pub const K_DIM: u32 = graphs.SUPPORTED_K_OUT; // 2048
pub const INTER_DIM: u32 = graphs.SUPPORTED_INTER; // 512
pub const TOPK: u32 = graphs.SUPPORTED_TOPK; // 8
pub const S1_BM: u32 = graphs.COOP_S1_BM; // 64
pub const S1_BN: u32 = graphs.COOP_S1_BN; // 64
pub const S1_NSG: u32 = graphs.COOP_S1_NSG; // 8
pub const S1_FG: u32 = graphs.COOP_S1_FG; // 256
pub const S1_KG: u32 = K_DIM / S1_FG; // 8
pub const S1_NT: u32 = S1_NSG * 32; // 256
pub const S1_N_TILES: u32 = INTER_DIM / S1_BN; // 8
pub const S1_KOUTER_BN: u32 = graphs.COOP_S1_KOUTER_BN; // 32
pub const S1_KOUTER_NSG: u32 = graphs.COOP_S1_KOUTER_NSG; // 4
pub const S1_KOUTER_NT: u32 = S1_KOUTER_NSG * 32; // 128
pub const S1_KOUTER_N_TILES: u32 = INTER_DIM / S1_KOUTER_BN; // 16
pub const STAGE1_HINT4L_KO32_MAX_M: u32 = graphs.STAGE1_HINT4L_KO32_MAX_M;

pub const Stage1Hint4lVariant = enum(u8) {
    ko32_f2,
    ko64_f1,
};

/// Single-owner inline Stage-1 K-outer variant selector:
///   - `m_rows <= STAGE1_HINT4L_KO32_MAX_M` -> `ko32_f2` (BM=32, BN=32, F=2, 4SG, 14,848 B <= 16 KiB)
///   - `m_rows >  STAGE1_HINT4L_KO32_MAX_M` -> `ko64_f1` (BM=64, BN=32, F=1, 4SG, 18,944 B)
pub fn selectStage1Hint4lVariant(m_rows: u32) Stage1Hint4lVariant {
    return if (m_rows <= STAGE1_HINT4L_KO32_MAX_M) .ko32_f2 else .ko64_f1;
}

pub const S2_BM_IN: u32 = graphs.COOP_S2_BM_IN; // 64
pub const S2_BN: u32 = graphs.COOP_S2_BN; // 128
pub const S2_NSG: u32 = graphs.COOP_S2_NSG; // 8
pub const S2_FG: u32 = graphs.COOP_S2_FG; // 256
pub const S2_KG: u32 = INTER_DIM / S2_FG; // 2
pub const S2_NT: u32 = S2_NSG * 32; // 256
pub const S2_N_BLOCKS: u32 = K_DIM / S2_BN; // 16
pub const S2_MAX_OVF: u32 = graphs.COOP_S2_MAX_OVF; // 262144

/// Single-owner allowed-domain struct for Coop Stage-1 (`L157` & `L315`).
pub const CoopStage1Domain = struct {
    min_m: u32,
    max_m: u32,
    min_e: u32,
    max_e: u32,
    /// Optional pinned split point (`w_lo.shape[0]`) for split-W variants.
    pinned_e_half: ?u32 = null,
    min_total_pairs: u32,
    max_total_pairs: u32,
    min_max_tiles: u32,
    max_max_tiles: u32,
    k_dim: u32 = K_DIM,
    inter: u32 = INTER_DIM,
    xq_align_bytes: usize = 16,
    ws_gu_align_bytes: usize = 4,
    tiles_align_bytes: usize = 16,
    /// Apple Metal MPP tensor operands (`w_gu`/`w_lo`/`w_hi`/`act_sw`) require 16-byte alignment.
    mpp_align_bytes: usize = 16,
};

pub const STAGE1_DOMAIN: CoopStage1Domain = .{
    .min_m = 1,
    .max_m = graphs.COOP_B256_MAX_M,
    .min_e = 1,
    .max_e = graphs.SUPPORTED_EXPERTS,
    .min_total_pairs = 1,
    .max_total_pairs = graphs.COOP_B256_MAX_M * TOPK,
    .min_max_tiles = 1,
    .max_max_tiles = graphs.COOP_B256_MAX_TILES,
};

pub const STAGE1_SPLITW_DOMAIN: CoopStage1Domain = .{
    .min_m = 1,
    .max_m = graphs.COOP_B256_MAX_M,
    .min_e = 2,
    .max_e = 2,
    .pinned_e_half = 1,
    .min_total_pairs = 1,
    .max_total_pairs = graphs.COOP_B256_MAX_M * TOPK,
    .min_max_tiles = 1,
    .max_max_tiles = graphs.COOP_B256_MAX_TILES,
};

/// Single-owner allowed domain for Inline 4-bit HINT4L-G16 Coop Stage-1 (`f1` dual-`wb`):
/// upper bound pinned by M5 Ultra crossover measurement (`graphs.STAGE1_HINT4L_MAX_M`).
pub const STAGE1_HINT4L_DOMAIN: CoopStage1Domain = .{
    .min_m = graphs.STAGE1_HINT4L_MIN_M,
    .max_m = graphs.STAGE1_HINT4L_MAX_M,
    .min_e = 1,
    .max_e = graphs.SUPPORTED_EXPERTS,
    .min_total_pairs = graphs.STAGE1_HINT4L_MIN_M * TOPK,
    .max_total_pairs = graphs.STAGE1_HINT4L_MAX_M * TOPK,
    .min_max_tiles = 1,
    .max_max_tiles = graphs.COOP_B256_MAX_TILES,
};

/// Single-owner allowed-domain struct for Coop Stage-2 DET5 (`L187` BM=32 & `L213` BM=64).
pub const CoopStage2Domain = struct {
    bm: u32,
    sub_n: u32,
    min_m: u32,
    max_m: u32,
    min_e: u32,
    max_e: u32,
    min_max_tiles: u32,
    max_max_tiles: u32,
    k_in: u32 = INTER_DIM,
    n_out: u32 = K_DIM,
    topk: u32 = TOPK,
    max_ovf: u32 = S2_MAX_OVF,
    ws_dn_align_bytes: usize = 8,
    tiles_align_bytes: usize = 16,
    /// Apple Metal MPP tensor operands (`act_q`/`w_dn`) require 16-byte alignment.
    mpp_align_bytes: usize = 16,
};

pub const STAGE2_BM32_DOMAIN: CoopStage2Domain = .{
    .bm = 32,
    .sub_n = 2,
    .min_m = 1,
    .max_m = graphs.COOP_B256_MAX_M,
    .min_e = 1,
    .max_e = graphs.SUPPORTED_EXPERTS,
    .min_max_tiles = 1,
    .max_max_tiles = graphs.COOP_B256_MAX_TILES,
};

pub const STAGE2_BM64_DOMAIN: CoopStage2Domain = .{
    .bm = 64,
    .sub_n = 1,
    .min_m = 1,
    .max_m = graphs.COOP_B256_MAX_M,
    .min_e = 1,
    .max_e = graphs.SUPPORTED_EXPERTS,
    .min_max_tiles = 1,
    .max_max_tiles = graphs.COOP_B256_MAX_TILES,
};

/// Single-owner allowed domains for Inline 4-bit HINT4L-G16 Coop Stage-2 DET5
/// (upper bound pinned by M5 Ultra crossover measurement: `graphs.STAGE2_HINT4L_MAX_M`).
pub const STAGE2_HINT4L_BM32_DOMAIN: CoopStage2Domain = .{
    .bm = 32,
    .sub_n = 2,
    .min_m = graphs.STAGE2_HINT4L_MIN_M,
    .max_m = graphs.STAGE2_HINT4L_MAX_M,
    .min_e = 1,
    .max_e = graphs.SUPPORTED_EXPERTS,
    .min_max_tiles = 1,
    .max_max_tiles = graphs.COOP_B256_MAX_TILES,
};

pub const STAGE2_HINT4L_BM64_DOMAIN: CoopStage2Domain = .{
    .bm = 64,
    .sub_n = 1,
    .min_m = graphs.STAGE2_HINT4L_MIN_M,
    .max_m = graphs.STAGE2_HINT4L_MAX_M,
    .min_e = 1,
    .max_e = graphs.SUPPORTED_EXPERTS,
    .min_max_tiles = 1,
    .max_max_tiles = graphs.COOP_B256_MAX_TILES,
};

pub const Stage2BmVariant = enum(u8) { bm32, bm64 };

pub const STAGE2_HINT4L_BM32_MAX_M: u32 = graphs.STAGE2_HINT4L_BM32_MAX_M;

/// Single-owner inline Stage-2 DET5 BM variant selector:
///   - `m_rows <= STAGE2_HINT4L_BM32_MAX_M` (1004) -> `.bm32`
///   - `m_rows >  STAGE2_HINT4L_BM32_MAX_M` (1005+) -> `.bm64`
pub fn selectStage2Hint4lVariant(m_rows: u32) Stage2BmVariant {
    return if (m_rows <= STAGE2_HINT4L_BM32_MAX_M) .bm32 else .bm64;
}

fn bufSlot(comptime root: anytype, comptime name: []const u8) u32 {
    const abi = comptime blk: {
        @setEvalBranchQuota(200_000);
        break :blk fusion.params.deriveRootAbiLayout(root, .metal);
    };
    inline for (abi.buffers) |b| {
        if (std.mem.eql(u8, b.name, name)) return b.index;
    }
    @compileError("missing ABI buffer operand: " ++ name);
}

fn paramsSlot(comptime root: anytype) u32 {
    const abi = comptime blk: {
        @setEvalBranchQuota(200_000);
        break :blk fusion.params.deriveRootAbiLayout(root, .metal);
    };
    return abi.params_buffer_index;
}

fn graphNameFromBundle(bundle: qs.KernelBundle) []const u8 {
    const raw: []const u8 = bundle.fn_name_z;
    return if (std.mem.startsWith(u8, raw, "qs_fus__")) raw[8..] else if (std.mem.startsWith(u8, raw, "qs_")) raw[3..] else raw;
}

// ── 1. Stage-1 Single-W (`L157`) ────────────────────────────────────────────

pub const CoopStage1Spec = struct {
    /// `[M, 2048]` int8, 16-byte aligned (`uint4` loads).
    xq: qs.Tensor,
    /// `[E, 1024, 2048]` int8.
    w_gu: qs.Tensor,
    /// `[8, M]` f32.
    xs: qs.Tensor,
    /// `[E, 1024, 8]` f32.
    ws_gu: qs.Tensor,
    /// `[max_tiles, 4]` u32, 16-byte aligned (`uint4` loads).
    tiles: qs.Tensor,
    /// `[1]` u32 (`constant`).
    tcount: qs.Tensor,
    /// `[total_pairs]` u32.
    rmap: qs.Tensor,
    /// `[total_pairs, 512]` bf16.
    act_sw: qs.Tensor,
};

pub const CoopStage1Arg = enum(u8) { xq, w_gu, xs, ws_gu, tiles, tcount, rmap, act_sw };

pub const CoopStage1Dims = struct {
    m_rows: u32,
    e_cnt: u32,
    total_pairs: u32,
    max_tiles: u32,
};

fn validateCoopStage1Dims(
    facts: *const op_contract.Facts(CoopStage1Arg),
    _: void,
) op_contract.Error!op_contract.Need(CoopStage1Arg, CoopStage1Dims) {
    const dom = STAGE1_DOMAIN;
    const xqf = facts.get(.xq) orelse return error.InvalidShape;
    const wgf = facts.get(.w_gu) orelse return error.InvalidShape;
    const xsf = facts.get(.xs) orelse return error.InvalidShape;
    const wsf = facts.get(.ws_gu) orelse return error.InvalidShape;
    const tlf = facts.get(.tiles) orelse return error.InvalidShape;
    const tcf = facts.get(.tcount) orelse return error.InvalidShape;
    const rmf = facts.get(.rmap) orelse return error.InvalidShape;
    const outf = facts.get(.act_sw) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xqf.shape[0]);
    if (m < dom.min_m or m > dom.max_m) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(xqf.shape[1]) != dom.k_dim) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(xqf, dom.xq_align_bytes) or
        !op_contract.isByteOffsetAligned(wgf, dom.mpp_align_bytes) or
        !op_contract.isByteOffsetAligned(wsf, dom.ws_gu_align_bytes) or
        !op_contract.isByteOffsetAligned(tlf, dom.tiles_align_bytes) or
        !op_contract.isByteOffsetAligned(outf, dom.mpp_align_bytes))
        return error.InvalidShape;

    const e = try op_contract.checkedPosDimU32(wgf.shape[0]);
    if (e < dom.min_e or e > dom.max_e) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(wgf.shape[1]) != 2 * dom.inter or
        try op_contract.checkedPosDimU32(wgf.shape[2]) != dom.k_dim)
        return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(xsf.shape[0]) != S1_KG or
        try op_contract.checkedPosDimU32(xsf.shape[1]) != m)
        return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(wsf.shape[0]) != e or
        try op_contract.checkedPosDimU32(wsf.shape[1]) != 2 * dom.inter or
        try op_contract.checkedPosDimU32(wsf.shape[2]) != S1_KG)
        return error.InvalidShape;

    const max_tiles = try op_contract.checkedPosDimU32(tlf.shape[0]);
    if (max_tiles < dom.min_max_tiles or max_tiles > dom.max_max_tiles) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(tlf.shape[1]) != 4) return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(tcf.shape[0]) != 1) return error.InvalidShape;

    const total_pairs = try op_contract.checkedPosDimU32(rmf.shape[0]);
    if (total_pairs < dom.min_total_pairs or total_pairs > dom.max_total_pairs) return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(outf.shape[0]) != total_pairs or
        try op_contract.checkedPosDimU32(outf.shape[1]) != dom.inter)
        return error.InvalidShape;

    return .{
        .dims = .{ .m_rows = m, .e_cnt = e, .total_pairs = total_pairs, .max_tiles = max_tiles },
        .elems = .init(.{
            .xq = @as(usize, m) * @as(usize, dom.k_dim),
            .w_gu = @as(usize, e) * @as(usize, 2 * dom.inter) * @as(usize, dom.k_dim),
            .xs = @as(usize, S1_KG) * @as(usize, m),
            .ws_gu = @as(usize, e) * @as(usize, 2 * dom.inter) * @as(usize, S1_KG),
            .tiles = @as(usize, max_tiles) * 4,
            .tcount = 1,
            .rmap = @as(usize, total_pairs),
            .act_sw = @as(usize, total_pairs) * @as(usize, dom.inter),
        }),
    };
}

pub const COOP_STAGE1_CONTRACT: op_contract.OpContract(CoopStage1Arg, dispatch.Route, void, CoopStage1Dims) = .{
    .args = .init(.{
        .xq = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_gu = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xs = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ws_gu = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .tiles = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .tcount = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .rmap = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .act_sw = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_moe_coop_stage1_direct_b256_bf16_metal_fn} }),
    .dims = validateCoopStage1Dims,
};

pub const COOP_STAGE1_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_coop_stage1_direct_b256_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_coop_stage1_direct_b256_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_coop_stage1_direct_b256_bf16_metal_math_mode,
};

pub fn encodeMoeCoopStage1DirectB256WithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: CoopStage1Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const facts: op_contract.Facts(CoopStage1Arg) = .init(.{
        .xq = spec.xq.facts(),
        .w_gu = spec.w_gu.facts(),
        .xs = spec.xs.facts(),
        .ws_gu = spec.ws_gu.facts(),
        .tiles = spec.tiles.facts(),
        .tcount = spec.tcount.facts(),
        .rmap = spec.rmap.facts(),
        .act_sw = spec.act_sw.facts(),
    });
    const v = try op_contract.validate(&COOP_STAGE1_CONTRACT, .metal, &facts, {});
    const tg: [3]u32 = .{ S1_NT, 1, 1 };
    if (pso.max_tg_threads < tg[0]) return error.InvalidShape;
    const grid: [3]u32 = .{ v.dims.max_tiles, S1_N_TILES, 1 };
    const p: graphs.MoeRotRouterGateParams = .{ .m_rows = v.dims.m_rows };
    const root = graphs.graph_nax_int8_moe_coop_stage1_direct_b256_bf16.single;

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.xq, comptime bufSlot(root, "xq"));
    try enc.setTensorReadOnly(spec.w_gu, comptime bufSlot(root, "w_gu"));
    try enc.setTensorReadOnly(spec.xs, comptime bufSlot(root, "xs"));
    try enc.setTensorReadOnly(spec.ws_gu, comptime bufSlot(root, "ws_gu"));
    try enc.setTensorReadOnly(spec.tiles, comptime bufSlot(root, "tiles"));
    try enc.setTensorReadOnly(spec.tcount, comptime bufSlot(root, "tcount"));
    try enc.setTensorReadOnly(spec.rmap, comptime bufSlot(root, "rmap"));
    try enc.setTensor(spec.act_sw, comptime bufSlot(root, "act_sw"));
    try enc.setValue(graphs.MoeRotRouterGateParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = graphNameFromBundle(COOP_STAGE1_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = graphs.COOP_S1_SMEM_BYTES,
        },
    };
}

pub fn encodeMoeCoopStage1DirectB256(
    dev: qs.Device,
    pipelines: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: CoopStage1Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try pipelines.getOrCompileBundle(dev, COOP_STAGE1_BUNDLE);
    return encodeMoeCoopStage1DirectB256WithPso(enc, pso, spec);
}

// ── 2. Stage-1 Split-W (`L315`) ─────────────────────────────────────────────

pub const CoopStage1SplitWSpec = struct {
    /// `[M, 2048]` int8, 16-byte aligned (`uint4` loads).
    xq: qs.Tensor,
    /// `[e_half, 1024, 2048]` int8 (`1 <= e_half < E`).
    w_lo: qs.Tensor,
    /// `[E - e_half, 1024, 2048]` int8.
    w_hi: qs.Tensor,
    /// `[8, M]` f32.
    xs: qs.Tensor,
    /// `[E, 1024, 8]` f32.
    ws_gu: qs.Tensor,
    /// `[max_tiles, 4]` u32, 16-byte aligned (`uint4` loads).
    tiles: qs.Tensor,
    /// `[1]` u32 (`constant`).
    tcount: qs.Tensor,
    /// `[total_pairs]` u32.
    rmap: qs.Tensor,
    /// `[total_pairs, 512]` bf16.
    act_sw: qs.Tensor,
};

pub const CoopStage1SplitWArg = enum(u8) { xq, w_lo, w_hi, xs, ws_gu, tiles, tcount, rmap, act_sw };

pub const CoopStage1SplitWDims = struct {
    m_rows: u32,
    e_cnt: u32,
    e_half: u32,
    total_pairs: u32,
    max_tiles: u32,
};

fn validateCoopStage1SplitWDims(
    facts: *const op_contract.Facts(CoopStage1SplitWArg),
    _: void,
) op_contract.Error!op_contract.Need(CoopStage1SplitWArg, CoopStage1SplitWDims) {
    const dom = STAGE1_SPLITW_DOMAIN;
    const xqf = facts.get(.xq) orelse return error.InvalidShape;
    const wlof = facts.get(.w_lo) orelse return error.InvalidShape;
    const whif = facts.get(.w_hi) orelse return error.InvalidShape;
    const xsf = facts.get(.xs) orelse return error.InvalidShape;
    const wsf = facts.get(.ws_gu) orelse return error.InvalidShape;
    const tlf = facts.get(.tiles) orelse return error.InvalidShape;
    const tcf = facts.get(.tcount) orelse return error.InvalidShape;
    const rmf = facts.get(.rmap) orelse return error.InvalidShape;
    const outf = facts.get(.act_sw) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xqf.shape[0]);
    if (m < dom.min_m or m > dom.max_m) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(xqf.shape[1]) != dom.k_dim) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(xqf, dom.xq_align_bytes) or
        !op_contract.isByteOffsetAligned(wlof, dom.mpp_align_bytes) or
        !op_contract.isByteOffsetAligned(whif, dom.mpp_align_bytes) or
        !op_contract.isByteOffsetAligned(wsf, dom.ws_gu_align_bytes) or
        !op_contract.isByteOffsetAligned(tlf, dom.tiles_align_bytes) or
        !op_contract.isByteOffsetAligned(outf, dom.mpp_align_bytes))
        return error.InvalidShape;

    const e_lo = try op_contract.checkedPosDimU32(wlof.shape[0]);
    const e_hi = try op_contract.checkedPosDimU32(whif.shape[0]);
    if (dom.pinned_e_half) |req_e_half| {
        if (e_lo != req_e_half) return error.InvalidShape;
    }
    const e = std.math.add(u32, e_lo, e_hi) catch return error.InvalidShape;
    if (e < dom.min_e or e > dom.max_e) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(wlof.shape[1]) != 2 * dom.inter or
        try op_contract.checkedPosDimU32(wlof.shape[2]) != dom.k_dim)
        return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(whif.shape[1]) != 2 * dom.inter or
        try op_contract.checkedPosDimU32(whif.shape[2]) != dom.k_dim)
        return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(xsf.shape[0]) != S1_KG or
        try op_contract.checkedPosDimU32(xsf.shape[1]) != m)
        return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(wsf.shape[0]) != e or
        try op_contract.checkedPosDimU32(wsf.shape[1]) != 2 * dom.inter or
        try op_contract.checkedPosDimU32(wsf.shape[2]) != S1_KG)
        return error.InvalidShape;

    const max_tiles = try op_contract.checkedPosDimU32(tlf.shape[0]);
    if (max_tiles < dom.min_max_tiles or max_tiles > dom.max_max_tiles) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(tlf.shape[1]) != 4) return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(tcf.shape[0]) != 1) return error.InvalidShape;

    const total_pairs = try op_contract.checkedPosDimU32(rmf.shape[0]);
    if (total_pairs < dom.min_total_pairs or total_pairs > dom.max_total_pairs) return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(outf.shape[0]) != total_pairs or
        try op_contract.checkedPosDimU32(outf.shape[1]) != dom.inter)
        return error.InvalidShape;

    return .{
        .dims = .{ .m_rows = m, .e_cnt = e, .e_half = e_lo, .total_pairs = total_pairs, .max_tiles = max_tiles },
        .elems = .init(.{
            .xq = @as(usize, m) * @as(usize, dom.k_dim),
            .w_lo = @as(usize, e_lo) * @as(usize, 2 * dom.inter) * @as(usize, dom.k_dim),
            .w_hi = @as(usize, e_hi) * @as(usize, 2 * dom.inter) * @as(usize, dom.k_dim),
            .xs = @as(usize, S1_KG) * @as(usize, m),
            .ws_gu = @as(usize, e) * @as(usize, 2 * dom.inter) * @as(usize, S1_KG),
            .tiles = @as(usize, max_tiles) * 4,
            .tcount = 1,
            .rmap = @as(usize, total_pairs),
            .act_sw = @as(usize, total_pairs) * @as(usize, dom.inter),
        }),
    };
}

pub const COOP_STAGE1_SPLITW_CONTRACT: op_contract.OpContract(CoopStage1SplitWArg, dispatch.Route, void, CoopStage1SplitWDims) = .{
    .args = .init(.{
        .xq = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_lo = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_hi = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xs = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ws_gu = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .tiles = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .tcount = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .rmap = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .act_sw = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_moe_coop_stage1_direct_b256_splitw_bf16_metal_fn} }),
    .dims = validateCoopStage1SplitWDims,
};

pub const COOP_STAGE1_SPLITW_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_coop_stage1_direct_b256_splitw_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_coop_stage1_direct_b256_splitw_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_coop_stage1_direct_b256_splitw_bf16_metal_math_mode,
};

pub fn encodeMoeCoopStage1DirectB256SplitWWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: CoopStage1SplitWSpec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const facts: op_contract.Facts(CoopStage1SplitWArg) = .init(.{
        .xq = spec.xq.facts(),
        .w_lo = spec.w_lo.facts(),
        .w_hi = spec.w_hi.facts(),
        .xs = spec.xs.facts(),
        .ws_gu = spec.ws_gu.facts(),
        .tiles = spec.tiles.facts(),
        .tcount = spec.tcount.facts(),
        .rmap = spec.rmap.facts(),
        .act_sw = spec.act_sw.facts(),
    });
    const v = try op_contract.validate(&COOP_STAGE1_SPLITW_CONTRACT, .metal, &facts, {});
    const tg: [3]u32 = .{ S1_NT, 1, 1 };
    if (pso.max_tg_threads < tg[0]) return error.InvalidShape;
    const grid: [3]u32 = .{ v.dims.max_tiles, S1_N_TILES, 1 };
    const p: graphs.MoeCoopStage1SplitWParams = .{
        .m_rows = v.dims.m_rows,
        .e_half = v.dims.e_half,
    };
    const root = graphs.graph_nax_int8_moe_coop_stage1_direct_b256_splitw_bf16.single;

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.xq, comptime bufSlot(root, "xq"));
    try enc.setTensorReadOnly(spec.w_lo, comptime bufSlot(root, "w_lo"));
    try enc.setTensorReadOnly(spec.w_hi, comptime bufSlot(root, "w_hi"));
    try enc.setTensorReadOnly(spec.xs, comptime bufSlot(root, "xs"));
    try enc.setTensorReadOnly(spec.ws_gu, comptime bufSlot(root, "ws_gu"));
    try enc.setTensorReadOnly(spec.tiles, comptime bufSlot(root, "tiles"));
    try enc.setTensorReadOnly(spec.tcount, comptime bufSlot(root, "tcount"));
    try enc.setTensorReadOnly(spec.rmap, comptime bufSlot(root, "rmap"));
    try enc.setTensor(spec.act_sw, comptime bufSlot(root, "act_sw"));
    try enc.setValue(graphs.MoeCoopStage1SplitWParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = graphNameFromBundle(COOP_STAGE1_SPLITW_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = graphs.COOP_S1_SMEM_BYTES,
        },
    };
}

pub fn encodeMoeCoopStage1DirectB256SplitW(
    dev: qs.Device,
    pipelines: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: CoopStage1SplitWSpec,
) dispatch.DispatchError!dispatch.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try pipelines.getOrCompileBundle(dev, COOP_STAGE1_SPLITW_BUNDLE);
    return encodeMoeCoopStage1DirectB256SplitWWithPso(enc, pso, spec);
}

// ── 2b. Stage-1 Inline 4-bit HINT4L-G16 (`f1`, zero unpack pass) ────────────

pub const CoopStage1Hint4lSpec = struct {
    /// `[M, 2048]` int8, 16-byte aligned (`uint4` loads).
    xq: qs.Tensor,
    /// `[E, 1024, 1024]` uint8 packed 4-bit HINT4L-G16 weights, 16-byte aligned.
    w_gu_pack: qs.Tensor,
    /// `[E, 1024, 8]` u64 (8B aligned, HINT4L) or `[E, 1024, 128]` u8 (16B aligned, HINT4v2).
    ms_gu: qs.Tensor,
    /// `[8, M]` f32 activation scales.
    xs: qs.Tensor,
    /// `[E, 1024, 8]` f32 weight scales, 4-byte aligned.
    ws_gu: qs.Tensor,
    /// `[max_tiles, 4]` u32 (`uint4(row_s0, ex, tr0, 0)`), 16-byte aligned.
    tiles: qs.Tensor,
    /// `[1]` u32 (`constant`).
    tcount: qs.Tensor,
    /// `[total_pairs]` u32 (`token_id` per sorted row).
    rmap: qs.Tensor,
    /// `[total_pairs, 512]` bf16 SwiGLU output, 16-byte aligned (MPP store).
    act_sw: qs.Tensor,
    format: HintPromptFormat = .hint4l,
};

pub const CoopStage1Hint4lArg = enum(u8) { xq, w_gu_pack, ms_gu, xs, ws_gu, tiles, tcount, rmap, act_sw };

fn validateCoopStage1Hint4lDims(
    facts: *const op_contract.Facts(CoopStage1Hint4lArg),
    fmt: HintPromptFormat,
) op_contract.Error!op_contract.Need(CoopStage1Hint4lArg, CoopStage1Dims) {
    const dom = STAGE1_HINT4L_DOMAIN;
    const xqf = facts.get(.xq) orelse return error.InvalidShape;
    const wpf = facts.get(.w_gu_pack) orelse return error.InvalidShape;
    const msf = facts.get(.ms_gu) orelse return error.InvalidShape;
    const xsf = facts.get(.xs) orelse return error.InvalidShape;
    const wsf = facts.get(.ws_gu) orelse return error.InvalidShape;
    const tlf = facts.get(.tiles) orelse return error.InvalidShape;
    const tcf = facts.get(.tcount) orelse return error.InvalidShape;
    const rmf = facts.get(.rmap) orelse return error.InvalidShape;
    const outf = facts.get(.act_sw) orelse return error.InvalidShape;

    try hint4l_moe_hybrid.requireServedPromptFormat(fmt);
    const m = try op_contract.checkedPosDimU32(xqf.shape[0]);
    if (m < dom.min_m or m > dom.max_m) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(xqf.shape[1]) != dom.k_dim) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(xqf, dom.xq_align_bytes) or
        !op_contract.isByteOffsetAligned(wpf, fmt.wAlignBytes()) or
        !op_contract.isByteOffsetAligned(wsf, dom.ws_gu_align_bytes) or
        !op_contract.isByteOffsetAligned(tlf, dom.tiles_align_bytes) or
        !op_contract.isByteOffsetAligned(outf, dom.mpp_align_bytes))
        return error.InvalidShape;

    const e = try op_contract.checkedPosDimU32(wpf.shape[0]);
    if (e < dom.min_e or e > dom.max_e) return error.InvalidShape;
    const w_row_bytes: u32 = fmt.weightBytesPerRow(dom.k_dim);
    if (try op_contract.checkedPosDimU32(wpf.shape[1]) != 2 * dom.inter or
        try op_contract.checkedPosDimU32(wpf.shape[2]) != w_row_bytes)
        return error.InvalidShape;

    const ms_elems = try validateHint4Ms(msf, e, 2 * dom.inter, dom.k_dim, fmt);

    if (try op_contract.checkedPosDimU32(xsf.shape[0]) != S1_KG or
        try op_contract.checkedPosDimU32(xsf.shape[1]) != m)
        return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(wsf.shape[0]) != e or
        try op_contract.checkedPosDimU32(wsf.shape[1]) != 2 * dom.inter or
        try op_contract.checkedPosDimU32(wsf.shape[2]) != S1_KG)
        return error.InvalidShape;

    const max_tiles = try op_contract.checkedPosDimU32(tlf.shape[0]);
    if (max_tiles < dom.min_max_tiles or max_tiles > dom.max_max_tiles) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(tlf.shape[1]) != 4) return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(tcf.shape[0]) != 1) return error.InvalidShape;

    const total_pairs = try op_contract.checkedPosDimU32(rmf.shape[0]);
    const exp_pairs = std.math.mul(u32, m, TOPK) catch return error.InvalidShape;
    if (total_pairs != exp_pairs or total_pairs < dom.min_total_pairs or total_pairs > dom.max_total_pairs) {
        return error.InvalidShape;
    }

    if (try op_contract.checkedPosDimU32(outf.shape[0]) != total_pairs or
        try op_contract.checkedPosDimU32(outf.shape[1]) != dom.inter)
        return error.InvalidShape;

    return .{
        .dims = .{ .m_rows = m, .e_cnt = e, .total_pairs = total_pairs, .max_tiles = max_tiles },
        .elems = .init(.{
            .xq = @as(usize, m) * @as(usize, dom.k_dim),
            .w_gu_pack = @as(usize, e) * @as(usize, 2 * dom.inter) * @as(usize, w_row_bytes),
            .ms_gu = @intCast(ms_elems),
            .xs = @as(usize, S1_KG) * @as(usize, m),
            .ws_gu = @as(usize, e) * @as(usize, 2 * dom.inter) * @as(usize, S1_KG),
            .tiles = @as(usize, max_tiles) * 4,
            .tcount = 1,
            .rmap = @as(usize, total_pairs),
            .act_sw = @as(usize, total_pairs) * @as(usize, dom.inter),
        }),
    };
}

pub const COOP_STAGE1_HINT4L_KO32_CONTRACT: op_contract.OpContract(CoopStage1Hint4lArg, dispatch.Route, HintPromptFormat, CoopStage1Dims) = .{
    .args = .init(.{
        .xq = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_gu_pack = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.uint8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ms_gu = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = DT_U64_OR_U8, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xs = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ws_gu = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .tiles = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .tcount = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .rmap = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .act_sw = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        fusion_gen.nax_int8_moe_coop_stage1_hint4l_ko32_f2_b256_bf16_metal_fn,
        fusion_gen.nax_int8_moe_coop_stage1_hint2v2_g8m5_ko32_f2_b256_bf16_metal_fn,
        fusion_gen.nax_int8_moe_coop_stage1_hint4v2_s16d16_ko32_f2_b256_bf16_metal_fn,
        fusion_gen.nax_int8_moe_coop_stage1_hint5v2_s16d16_ko32_f2_b256_bf16_metal_fn,
        fusion_gen.nax_int8_moe_coop_stage1_hint6v2_s16d16_ko32_f2_b256_bf16_metal_fn,
        fusion_gen.nax_int8_moe_coop_stage1_hint3v2_s16d16_ko32_f2_b256_bf16_metal_fn,
    } }),
    .dims = validateCoopStage1Hint4lDims,
};

pub const COOP_STAGE1_HINT4L_KO64_CONTRACT: op_contract.OpContract(CoopStage1Hint4lArg, dispatch.Route, HintPromptFormat, CoopStage1Dims) = .{
    .args = COOP_STAGE1_HINT4L_KO32_CONTRACT.args,
    .kernels = .init(.{ .metal = &.{
        fusion_gen.nax_int8_moe_coop_stage1_hint4l_ko64_f1_b256_bf16_metal_fn,
        fusion_gen.nax_int8_moe_coop_stage1_hint2v2_g8m5_ko64_f1_b256_bf16_metal_fn,
        fusion_gen.nax_int8_moe_coop_stage1_hint4v2_s16d16_ko64_f1_b256_bf16_metal_fn,
        fusion_gen.nax_int8_moe_coop_stage1_hint5v2_s16d16_ko64_f1_b256_bf16_metal_fn,
        fusion_gen.nax_int8_moe_coop_stage1_hint6v2_s16d16_ko64_f1_b256_bf16_metal_fn,
        fusion_gen.nax_int8_moe_coop_stage1_hint3v2_s16d16_ko64_f1_b256_bf16_metal_fn,
    } }),
    .dims = validateCoopStage1Hint4lDims,
};

pub const COOP_STAGE1_HINT4L_CONTRACT = COOP_STAGE1_HINT4L_KO32_CONTRACT;

pub const COOP_STAGE1_HINT4L_KO32_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_coop_stage1_hint4l_ko32_f2_b256_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_coop_stage1_hint4l_ko32_f2_b256_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_coop_stage1_hint4l_ko32_f2_b256_bf16_metal_math_mode,
};

pub const COOP_STAGE1_HINT4L_KO64_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_coop_stage1_hint4l_ko64_f1_b256_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_coop_stage1_hint4l_ko64_f1_b256_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_coop_stage1_hint4l_ko64_f1_b256_bf16_metal_math_mode,
};

pub const COOP_STAGE1_HINT4V2_S16D16_KO32_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_coop_stage1_hint4v2_s16d16_ko32_f2_b256_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_coop_stage1_hint4v2_s16d16_ko32_f2_b256_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_coop_stage1_hint4v2_s16d16_ko32_f2_b256_bf16_metal_math_mode,
};

pub const COOP_STAGE1_HINT4V2_S16D16_KO64_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_coop_stage1_hint4v2_s16d16_ko64_f1_b256_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_coop_stage1_hint4v2_s16d16_ko64_f1_b256_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_coop_stage1_hint4v2_s16d16_ko64_f1_b256_bf16_metal_math_mode,
};

pub const COOP_STAGE1_HINT2V2_G8M5_KO32_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_coop_stage1_hint2v2_g8m5_ko32_f2_b256_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_coop_stage1_hint2v2_g8m5_ko32_f2_b256_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_coop_stage1_hint2v2_g8m5_ko32_f2_b256_bf16_metal_math_mode,
};

pub const COOP_STAGE1_HINT2V2_G8M5_KO64_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_coop_stage1_hint2v2_g8m5_ko64_f1_b256_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_coop_stage1_hint2v2_g8m5_ko64_f1_b256_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_coop_stage1_hint2v2_g8m5_ko64_f1_b256_bf16_metal_math_mode,
};

pub const COOP_STAGE1_HINT5V2_S16D16_KO32_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_coop_stage1_hint5v2_s16d16_ko32_f2_b256_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_coop_stage1_hint5v2_s16d16_ko32_f2_b256_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_coop_stage1_hint5v2_s16d16_ko32_f2_b256_bf16_metal_math_mode,
};

pub const COOP_STAGE1_HINT5V2_S16D16_KO64_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_coop_stage1_hint5v2_s16d16_ko64_f1_b256_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_coop_stage1_hint5v2_s16d16_ko64_f1_b256_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_coop_stage1_hint5v2_s16d16_ko64_f1_b256_bf16_metal_math_mode,
};

pub const COOP_STAGE1_HINT6V2_S16D16_KO32_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_coop_stage1_hint6v2_s16d16_ko32_f2_b256_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_coop_stage1_hint6v2_s16d16_ko32_f2_b256_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_coop_stage1_hint6v2_s16d16_ko32_f2_b256_bf16_metal_math_mode,
};

pub const COOP_STAGE1_HINT6V2_S16D16_KO64_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_coop_stage1_hint6v2_s16d16_ko64_f1_b256_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_coop_stage1_hint6v2_s16d16_ko64_f1_b256_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_coop_stage1_hint6v2_s16d16_ko64_f1_b256_bf16_metal_math_mode,
};

pub const COOP_STAGE1_HINT3V2_S16D16_KO32_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_coop_stage1_hint3v2_s16d16_ko32_f2_b256_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_coop_stage1_hint3v2_s16d16_ko32_f2_b256_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_coop_stage1_hint3v2_s16d16_ko32_f2_b256_bf16_metal_math_mode,
};

pub const COOP_STAGE1_HINT3V2_S16D16_KO64_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_coop_stage1_hint3v2_s16d16_ko64_f1_b256_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_coop_stage1_hint3v2_s16d16_ko64_f1_b256_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_coop_stage1_hint3v2_s16d16_ko64_f1_b256_bf16_metal_math_mode,
};

pub fn stage1Hint4Bundle(fmt: HintPromptFormat, variant: Stage1Hint4lVariant) qs.KernelBundle {
    return switch (fmt) {
        .hint4l => switch (variant) {
            .ko32_f2 => COOP_STAGE1_HINT4L_KO32_BUNDLE,
            .ko64_f1 => COOP_STAGE1_HINT4L_KO64_BUNDLE,
        },
        .hint4v2_s16d16 => switch (variant) {
            .ko32_f2 => COOP_STAGE1_HINT4V2_S16D16_KO32_BUNDLE,
            .ko64_f1 => COOP_STAGE1_HINT4V2_S16D16_KO64_BUNDLE,
        },
        .hint2v2_g8m5 => switch (variant) {
            .ko32_f2 => COOP_STAGE1_HINT2V2_G8M5_KO32_BUNDLE,
            .ko64_f1 => COOP_STAGE1_HINT2V2_G8M5_KO64_BUNDLE,
        },
        .hint5v2_s16d16 => switch (variant) {
            .ko32_f2 => COOP_STAGE1_HINT5V2_S16D16_KO32_BUNDLE,
            .ko64_f1 => COOP_STAGE1_HINT5V2_S16D16_KO64_BUNDLE,
        },
        .hint6v2_s16d16 => switch (variant) {
            .ko32_f2 => COOP_STAGE1_HINT6V2_S16D16_KO32_BUNDLE,
            .ko64_f1 => COOP_STAGE1_HINT6V2_S16D16_KO64_BUNDLE,
        },
        .hint3v2_s16d16 => switch (variant) {
            .ko32_f2 => COOP_STAGE1_HINT3V2_S16D16_KO32_BUNDLE,
            .ko64_f1 => COOP_STAGE1_HINT3V2_S16D16_KO64_BUNDLE,
        },
    };
}

pub fn stage1Hint4lBundle(variant: Stage1Hint4lVariant) qs.KernelBundle {
    return stage1Hint4Bundle(.hint4l, variant);
}

pub fn stage1Hint4lSmemBytes(variant: Stage1Hint4lVariant) u32 {
    return switch (variant) {
        .ko32_f2 => graphs.COOP_S1_HINT4L_KO32_SMEM_BYTES,
        .ko64_f1 => graphs.COOP_S1_HINT4L_KO64_SMEM_BYTES,
    };
}

pub fn encodeMoeCoopStage1Hint4lB256VariantWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: CoopStage1Hint4lSpec,
    variant: Stage1Hint4lVariant,
) dispatch.DispatchError!dispatch.DispatchResult {
    try hint4l_moe_hybrid.requireServedPromptFormatDispatch(spec.format);
    const facts: op_contract.Facts(CoopStage1Hint4lArg) = .init(.{
        .xq = spec.xq.facts(),
        .w_gu_pack = spec.w_gu_pack.facts(),
        .ms_gu = spec.ms_gu.facts(),
        .xs = spec.xs.facts(),
        .ws_gu = spec.ws_gu.facts(),
        .tiles = spec.tiles.facts(),
        .tcount = spec.tcount.facts(),
        .rmap = spec.rmap.facts(),
        .act_sw = spec.act_sw.facts(),
    });
    const v = switch (variant) {
        .ko32_f2 => try op_contract.validate(&COOP_STAGE1_HINT4L_KO32_CONTRACT, .metal, &facts, spec.format),
        .ko64_f1 => try op_contract.validate(&COOP_STAGE1_HINT4L_KO64_CONTRACT, .metal, &facts, spec.format),
    };
    const bundle = stage1Hint4Bundle(spec.format, variant);
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.UnvalidatedDispatch;
    if (pso.simd_width != 32) return error.OccupancyFloorFailed;
    const tg: [3]u32 = .{ S1_KOUTER_NT, 1, 1 };
    if (pso.max_tg_threads < tg[0]) return error.OccupancyFloorFailed;
    // SLC-friendly n-inner grid `(16, max_tiles, 1)`: all 16 BN=32 output blocks of each tile run together.
    const grid: [3]u32 = .{ S1_KOUTER_N_TILES, v.dims.max_tiles, 1 };
    const p: graphs.MoeRotRouterGateParams = .{ .m_rows = v.dims.m_rows };
    const root = graphs.graph_nax_int8_moe_coop_stage1_hint4l_ko32_f2_b256_bf16.single;
    comptime {
        const roots = [_]fusion.tree.Root{
            graphs.graph_nax_int8_moe_coop_stage1_hint4l_ko64_f1_b256_bf16.single,
            graphs.graph_nax_int8_moe_coop_stage1_hint4v2_s16d16_ko32_f2_b256_bf16.single,
            graphs.graph_nax_int8_moe_coop_stage1_hint4v2_s16d16_ko64_f1_b256_bf16.single,
            graphs.graph_nax_int8_moe_coop_stage1_hint2v2_g8m5_ko32_f2_b256_bf16.single,
            graphs.graph_nax_int8_moe_coop_stage1_hint2v2_g8m5_ko64_f1_b256_bf16.single,
            graphs.graph_nax_int8_moe_coop_stage1_hint5v2_s16d16_ko32_f2_b256_bf16.single,
            graphs.graph_nax_int8_moe_coop_stage1_hint5v2_s16d16_ko64_f1_b256_bf16.single,
            graphs.graph_nax_int8_moe_coop_stage1_hint6v2_s16d16_ko32_f2_b256_bf16.single,
            graphs.graph_nax_int8_moe_coop_stage1_hint6v2_s16d16_ko64_f1_b256_bf16.single,
            graphs.graph_nax_int8_moe_coop_stage1_hint3v2_s16d16_ko32_f2_b256_bf16.single,
            graphs.graph_nax_int8_moe_coop_stage1_hint3v2_s16d16_ko64_f1_b256_bf16.single,
        };
        for (roots) |r| {
            if (paramsSlot(r) != paramsSlot(root)) @compileError("Stage-1 HINT4 params slot mismatch");
            for ([_][]const u8{ "xq", "w_gu_pack", "ms_gu", "xs", "ws_gu", "tiles", "tcount", "rmap", "act_sw" }) |nm| {
                if (bufSlot(r, nm) != bufSlot(root, nm)) @compileError("Stage-1 HINT4 buffer slot mismatch: " ++ nm);
            }
        }
    }

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.xq, comptime bufSlot(root, "xq"));
    try enc.setTensorReadOnly(spec.w_gu_pack, comptime bufSlot(root, "w_gu_pack"));
    try enc.setTensorReadOnly(spec.ms_gu, comptime bufSlot(root, "ms_gu"));
    try enc.setTensorReadOnly(spec.xs, comptime bufSlot(root, "xs"));
    try enc.setTensorReadOnly(spec.ws_gu, comptime bufSlot(root, "ws_gu"));
    try enc.setTensorReadOnly(spec.tiles, comptime bufSlot(root, "tiles"));
    try enc.setTensorReadOnly(spec.tcount, comptime bufSlot(root, "tcount"));
    try enc.setTensorReadOnly(spec.rmap, comptime bufSlot(root, "rmap"));
    try enc.setTensor(spec.act_sw, comptime bufSlot(root, "act_sw"));
    try enc.setValue(graphs.MoeRotRouterGateParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = stage1Hint4lSmemBytes(variant),
        },
    };
}

pub fn encodeMoeCoopStage1Hint4lB256Variant(
    dev: qs.Device,
    pipelines: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: CoopStage1Hint4lSpec,
    variant: Stage1Hint4lVariant,
) dispatch.DispatchError!dispatch.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    try hint4l_moe_hybrid.requireServedPromptFormatDispatch(spec.format);
    const pso = try pipelines.getOrCompileBundle(dev, stage1Hint4Bundle(spec.format, variant));
    return encodeMoeCoopStage1Hint4lB256VariantWithPso(enc, pso, spec, variant);
}

pub fn encodeMoeCoopStage1Hint4lB256WithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: CoopStage1Hint4lSpec,
) dispatch.DispatchError!dispatch.DispatchResult {
    try hint4l_moe_hybrid.requireServedPromptFormatDispatch(spec.format);
    const m_rows = op_contract.checkedPosDimU32(spec.xq.facts().shape[0]) catch return error.InvalidShape;
    const variant = selectStage1Hint4lVariant(m_rows);
    return encodeMoeCoopStage1Hint4lB256VariantWithPso(enc, pso, spec, variant);
}

pub fn encodeMoeCoopStage1Hint4lB256(
    dev: qs.Device,
    pipelines: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: CoopStage1Hint4lSpec,
) dispatch.DispatchError!dispatch.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    try hint4l_moe_hybrid.requireServedPromptFormatDispatch(spec.format);
    const m_rows = op_contract.checkedPosDimU32(spec.xq.facts().shape[0]) catch return error.InvalidShape;
    const variant = selectStage1Hint4lVariant(m_rows);
    return encodeMoeCoopStage1Hint4lB256Variant(dev, pipelines, enc, spec, variant);
}

// ── 3. Stage-2 DET5 Row-Checked (`L187` BM=32, `L213` BM=64) ────────────────

pub const CoopStage2Det5Spec = struct {
    /// `[total_pairs, 512]` int8 (`total_pairs == M * 8`).
    act_q: qs.Tensor,
    /// `[E, 2048, 512]` int8.
    w_dn: qs.Tensor,
    /// `[2, total_pairs]` f32.
    act_s: qs.Tensor,
    /// `[E, 2048, 2]` f32, 8-byte aligned (`float2` loads).
    ws_dn: qs.Tensor,
    /// `[max_tiles, 4]` u32, 16-byte aligned (`uint4` loads).
    tiles: qs.Tensor,
    /// `[1]` u32 (`constant`).
    tcount: qs.Tensor,
    /// `[total_pairs]` u32.
    order: qs.Tensor,
    /// `[total_pairs]` bf16.
    scores: qs.Tensor,
    /// `[M, 2048]` int32 (pre-zeroed atomic Q31.22 accumulator).
    y: qs.Tensor,
    /// `[262144]` u32 (pre-zeroed overflow index log).
    ovf_idx: qs.Tensor,
    /// `[262144]` int32 (pre-zeroed overflow hi-value log).
    ovf_val: qs.Tensor,
    /// `[1]` u32 (pre-zeroed overflow counter & NaN flag bit 31).
    ovf_cnt: qs.Tensor,
    variant: Stage2BmVariant,
};

pub const CoopStage2Det5Arg = enum(u8) {
    act_q,
    w_dn,
    act_s,
    ws_dn,
    tiles,
    tcount,
    order,
    scores,
    y,
    ovf_idx,
    ovf_val,
    ovf_cnt,
};

pub const CoopStage2Det5Dims = struct {
    m_rows: u32,
    e_cnt: u32,
    total_pairs: u32,
    max_tiles: u32,
    sub_n: u32,
};

fn validateCoopStage2Dims(
    facts: *const op_contract.Facts(CoopStage2Det5Arg),
    variant: Stage2BmVariant,
) op_contract.Error!op_contract.Need(CoopStage2Det5Arg, CoopStage2Det5Dims) {
    const dom = switch (variant) {
        .bm32 => STAGE2_BM32_DOMAIN,
        .bm64 => STAGE2_BM64_DOMAIN,
    };
    const aqf = facts.get(.act_q) orelse return error.InvalidShape;
    const wdf = facts.get(.w_dn) orelse return error.InvalidShape;
    const asf = facts.get(.act_s) orelse return error.InvalidShape;
    const wsf = facts.get(.ws_dn) orelse return error.InvalidShape;
    const tlf = facts.get(.tiles) orelse return error.InvalidShape;
    const tcf = facts.get(.tcount) orelse return error.InvalidShape;
    const odf = facts.get(.order) orelse return error.InvalidShape;
    const scf = facts.get(.scores) orelse return error.InvalidShape;
    const yf = facts.get(.y) orelse return error.InvalidShape;
    const oif = facts.get(.ovf_idx) orelse return error.InvalidShape;
    const ovf = facts.get(.ovf_val) orelse return error.InvalidShape;
    const ocf = facts.get(.ovf_cnt) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(yf.shape[0]);
    if (m < dom.min_m or m > dom.max_m) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(yf.shape[1]) != dom.n_out) return error.InvalidShape;
    const total_pairs = std.math.mul(u32, m, dom.topk) catch return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(aqf.shape[0]) != total_pairs or
        try op_contract.checkedPosDimU32(aqf.shape[1]) != dom.k_in)
        return error.InvalidShape;

    const e = try op_contract.checkedPosDimU32(wdf.shape[0]);
    if (e < dom.min_e or e > dom.max_e) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(wdf.shape[1]) != dom.n_out or
        try op_contract.checkedPosDimU32(wdf.shape[2]) != dom.k_in)
        return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(asf.shape[0]) != S2_KG or
        try op_contract.checkedPosDimU32(asf.shape[1]) != total_pairs)
        return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(wsf.shape[0]) != e or
        try op_contract.checkedPosDimU32(wsf.shape[1]) != dom.n_out or
        try op_contract.checkedPosDimU32(wsf.shape[2]) != S2_KG)
        return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(aqf, dom.mpp_align_bytes) or
        !op_contract.isByteOffsetAligned(wdf, dom.mpp_align_bytes) or
        !op_contract.isByteOffsetAligned(wsf, dom.ws_dn_align_bytes) or
        !op_contract.isByteOffsetAligned(tlf, dom.tiles_align_bytes))
        return error.InvalidShape;

    const max_tiles = try op_contract.checkedPosDimU32(tlf.shape[0]);
    if (max_tiles < dom.min_max_tiles or max_tiles > dom.max_max_tiles) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(tlf.shape[1]) != 4) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(tcf.shape[0]) != 1) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(odf.shape[0]) != total_pairs) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(scf.shape[0]) != total_pairs) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(oif.shape[0]) != dom.max_ovf) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(ovf.shape[0]) != dom.max_ovf) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(ocf.shape[0]) != 1) return error.InvalidShape;

    return .{
        .dims = .{
            .m_rows = m,
            .e_cnt = e,
            .total_pairs = total_pairs,
            .max_tiles = max_tiles,
            .sub_n = dom.sub_n,
        },
        .elems = .init(.{
            .act_q = @as(usize, total_pairs) * @as(usize, dom.k_in),
            .w_dn = @as(usize, e) * @as(usize, dom.n_out) * @as(usize, dom.k_in),
            .act_s = @as(usize, S2_KG) * @as(usize, total_pairs),
            .ws_dn = @as(usize, e) * @as(usize, dom.n_out) * @as(usize, S2_KG),
            .tiles = @as(usize, max_tiles) * 4,
            .tcount = 1,
            .order = @as(usize, total_pairs),
            .scores = @as(usize, total_pairs),
            .y = @as(usize, m) * @as(usize, dom.n_out),
            .ovf_idx = @as(usize, dom.max_ovf),
            .ovf_val = @as(usize, dom.max_ovf),
            .ovf_cnt = 1,
        }),
    };
}

pub const COOP_STAGE2_DET5_CONTRACT: op_contract.OpContract(CoopStage2Det5Arg, dispatch.Route, Stage2BmVariant, CoopStage2Det5Dims) = .{
    .args = .init(.{
        .act_q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_dn = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .act_s = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ws_dn = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .tiles = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .tcount = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .order = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .scores = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y = .{ .role = .buffer_rw, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ovf_idx = .{ .role = .buffer_rw, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ovf_val = .{ .role = .buffer_rw, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ovf_cnt = .{ .role = .buffer_rw, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_bm32_metal_fn,
        fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_bm64_metal_fn,
    } }),
    .dims = validateCoopStage2Dims,
};

pub const COOP_STAGE2_BM32_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_bm32_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_bm32_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_bm32_metal_math_mode,
};

pub const COOP_STAGE2_BM64_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_bm64_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_bm64_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_bm64_metal_math_mode,
};

pub fn encodeMoeCoopStage2Det5B256WithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: CoopStage2Det5Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const facts: op_contract.Facts(CoopStage2Det5Arg) = .init(.{
        .act_q = spec.act_q.facts(),
        .w_dn = spec.w_dn.facts(),
        .act_s = spec.act_s.facts(),
        .ws_dn = spec.ws_dn.facts(),
        .tiles = spec.tiles.facts(),
        .tcount = spec.tcount.facts(),
        .order = spec.order.facts(),
        .scores = spec.scores.facts(),
        .y = spec.y.facts(),
        .ovf_idx = spec.ovf_idx.facts(),
        .ovf_val = spec.ovf_val.facts(),
        .ovf_cnt = spec.ovf_cnt.facts(),
    });
    const v = try op_contract.validate(&COOP_STAGE2_DET5_CONTRACT, .metal, &facts, spec.variant);
    const tg: [3]u32 = .{ S2_NT, 1, 1 };
    if (pso.max_tg_threads < tg[0]) return error.InvalidShape;
    const grid: [3]u32 = .{ v.dims.max_tiles * v.dims.sub_n, S2_N_BLOCKS, 1 };
    const p: graphs.MoeGroupSmallMParams = .{ .total_pairs = v.dims.total_pairs };
    const root = graphs.graph_nax_int8_moe_coop_stage2_det5_rc_b256_bm64.single;
    comptime {
        const r32 = graphs.graph_nax_int8_moe_coop_stage2_det5_rc_b256_bm32.single;
        const r64 = graphs.graph_nax_int8_moe_coop_stage2_det5_rc_b256_bm64.single;
        if (paramsSlot(r32) != paramsSlot(r64)) @compileError("Stage-2 BM32/BM64 params slot mismatch");
        for ([_][]const u8{ "act_q", "w_dn", "act_s", "ws_dn", "tiles", "tcount", "order", "scores", "y", "ovf_idx", "ovf_val", "ovf_cnt" }) |nm| {
            if (bufSlot(r32, nm) != bufSlot(r64, nm)) @compileError("Stage-2 BM32/BM64 buffer slot mismatch: " ++ nm);
        }
    }

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.act_q, comptime bufSlot(root, "act_q"));
    try enc.setTensorReadOnly(spec.w_dn, comptime bufSlot(root, "w_dn"));
    try enc.setTensorReadOnly(spec.act_s, comptime bufSlot(root, "act_s"));
    try enc.setTensorReadOnly(spec.ws_dn, comptime bufSlot(root, "ws_dn"));
    try enc.setTensorReadOnly(spec.tiles, comptime bufSlot(root, "tiles"));
    try enc.setTensorReadOnly(spec.tcount, comptime bufSlot(root, "tcount"));
    try enc.setTensorReadOnly(spec.order, comptime bufSlot(root, "order"));
    try enc.setTensorReadOnly(spec.scores, comptime bufSlot(root, "scores"));
    try enc.setTensor(spec.y, comptime bufSlot(root, "y"));
    try enc.setTensor(spec.ovf_idx, comptime bufSlot(root, "ovf_idx"));
    try enc.setTensor(spec.ovf_val, comptime bufSlot(root, "ovf_val"));
    try enc.setTensor(spec.ovf_cnt, comptime bufSlot(root, "ovf_cnt"));
    try enc.setValue(graphs.MoeGroupSmallMParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    const bundle = switch (spec.variant) {
        .bm32 => COOP_STAGE2_BM32_BUNDLE,
        .bm64 => COOP_STAGE2_BM64_BUNDLE,
    };
    return .{
        .graph_name = graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = if (spec.variant == .bm32) graphs.COOP_S2_BM32_SMEM_BYTES else graphs.COOP_S2_BM64_SMEM_BYTES,
        },
    };
}

pub fn encodeMoeCoopStage2Det5B256(
    dev: qs.Device,
    pipelines: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: CoopStage2Det5Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const bundle = switch (spec.variant) {
        .bm32 => COOP_STAGE2_BM32_BUNDLE,
        .bm64 => COOP_STAGE2_BM64_BUNDLE,
    };
    const pso = try pipelines.getOrCompileBundle(dev, bundle);
    return encodeMoeCoopStage2Det5B256WithPso(enc, pso, spec);
}

// ── 3b. Stage-2 DET5 Inline 4-bit HINT4L-G16 (`bm32` & `bm64`, zero unpack) ─

pub const CoopStage2Det5Hint4lSpec = struct {
    /// `[total_pairs, 512]` int8 (`total_pairs == M * 8`), 16-byte aligned.
    act_q: qs.Tensor,
    /// `[E, 2048, 256]` uint8 packed 4-bit HINT4L-G16 weights, 16-byte aligned.
    w_dn_pack: qs.Tensor,
    /// `[E, 2048, 2]` uint64 4-bit-per-16-col metadata bitmaps, 8-byte aligned.
    ms_dn: qs.Tensor,
    /// `[2, total_pairs]` f32.
    act_s: qs.Tensor,
    /// `[E, 2048, 2]` f32, 8-byte aligned (`float2` loads).
    ws_dn: qs.Tensor,
    /// `[max_tiles, 4]` u32, 16-byte aligned (`uint4` loads).
    tiles: qs.Tensor,
    /// `[1]` u32 (`constant`).
    tcount: qs.Tensor,
    /// `[total_pairs]` u32.
    order: qs.Tensor,
    /// `[total_pairs]` bf16.
    scores: qs.Tensor,
    /// `[M, 2048]` int32 (pre-zeroed atomic Q31.22 accumulator).
    y: qs.Tensor,
    /// `[262144]` u32 (pre-zeroed overflow index log).
    ovf_idx: qs.Tensor,
    /// `[262144]` int32 (pre-zeroed overflow hi-value log).
    ovf_val: qs.Tensor,
    /// `[1]` u32 (pre-zeroed overflow counter & NaN flag bit 31).
    ovf_cnt: qs.Tensor,
    variant: Stage2BmVariant,
    format: HintPromptFormat = .hint4l,
};

pub const Stage2Hint4Meta = struct {
    variant: Stage2BmVariant,
    format: HintPromptFormat = .hint4l,
};

pub const CoopStage2Det5Hint4lArg = enum(u8) {
    act_q,
    w_dn_pack,
    ms_dn,
    act_s,
    ws_dn,
    tiles,
    tcount,
    order,
    scores,
    y,
    ovf_idx,
    ovf_val,
    ovf_cnt,
};

fn validateCoopStage2Hint4lDims(
    facts: *const op_contract.Facts(CoopStage2Det5Hint4lArg),
    meta: Stage2Hint4Meta,
) op_contract.Error!op_contract.Need(CoopStage2Det5Hint4lArg, CoopStage2Det5Dims) {
    const dom = switch (meta.variant) {
        .bm32 => STAGE2_HINT4L_BM32_DOMAIN,
        .bm64 => STAGE2_HINT4L_BM64_DOMAIN,
    };
    const aqf = facts.get(.act_q) orelse return error.InvalidShape;
    const wpf = facts.get(.w_dn_pack) orelse return error.InvalidShape;
    const msf = facts.get(.ms_dn) orelse return error.InvalidShape;
    const asf = facts.get(.act_s) orelse return error.InvalidShape;
    const wsf = facts.get(.ws_dn) orelse return error.InvalidShape;
    const tlf = facts.get(.tiles) orelse return error.InvalidShape;
    const tcf = facts.get(.tcount) orelse return error.InvalidShape;
    const odf = facts.get(.order) orelse return error.InvalidShape;
    const scf = facts.get(.scores) orelse return error.InvalidShape;
    const yf = facts.get(.y) orelse return error.InvalidShape;
    const oif = facts.get(.ovf_idx) orelse return error.InvalidShape;
    const ovf = facts.get(.ovf_val) orelse return error.InvalidShape;
    const ocf = facts.get(.ovf_cnt) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(yf.shape[0]);
    if (m < dom.min_m or m > dom.max_m) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(yf.shape[1]) != dom.n_out) return error.InvalidShape;
    const total_pairs = std.math.mul(u32, m, dom.topk) catch return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(aqf.shape[0]) != total_pairs or
        try op_contract.checkedPosDimU32(aqf.shape[1]) != dom.k_in)
        return error.InvalidShape;

    try hint4l_moe_hybrid.requireServedPromptFormat(meta.format);
    const e = try op_contract.checkedPosDimU32(wpf.shape[0]);
    if (e < dom.min_e or e > dom.max_e) return error.InvalidShape;
    const w_row_bytes: u32 = meta.format.weightBytesPerRow(dom.k_in);
    if (try op_contract.checkedPosDimU32(wpf.shape[1]) != dom.n_out or
        try op_contract.checkedPosDimU32(wpf.shape[2]) != w_row_bytes)
        return error.InvalidShape;

    const ms_elems = try validateHint4Ms(msf, e, dom.n_out, dom.k_in, meta.format);

    if (try op_contract.checkedPosDimU32(asf.shape[0]) != S2_KG or
        try op_contract.checkedPosDimU32(asf.shape[1]) != total_pairs)
        return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(wsf.shape[0]) != e or
        try op_contract.checkedPosDimU32(wsf.shape[1]) != dom.n_out or
        try op_contract.checkedPosDimU32(wsf.shape[2]) != S2_KG)
        return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(aqf, dom.mpp_align_bytes) or
        !op_contract.isByteOffsetAligned(wpf, meta.format.wAlignBytes()) or
        !op_contract.isByteOffsetAligned(wsf, dom.ws_dn_align_bytes) or
        !op_contract.isByteOffsetAligned(tlf, dom.tiles_align_bytes))
        return error.InvalidShape;

    const max_tiles = try op_contract.checkedPosDimU32(tlf.shape[0]);
    if (max_tiles < dom.min_max_tiles or max_tiles > dom.max_max_tiles) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(tlf.shape[1]) != 4) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(tcf.shape[0]) != 1) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(odf.shape[0]) != total_pairs) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(scf.shape[0]) != total_pairs) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(oif.shape[0]) != dom.max_ovf) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(ovf.shape[0]) != dom.max_ovf) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(ocf.shape[0]) != 1) return error.InvalidShape;

    return .{
        .dims = .{
            .m_rows = m,
            .e_cnt = e,
            .total_pairs = total_pairs,
            .max_tiles = max_tiles,
            .sub_n = dom.sub_n,
        },
        .elems = .init(.{
            .act_q = @as(usize, total_pairs) * @as(usize, dom.k_in),
            .w_dn_pack = @as(usize, e) * @as(usize, dom.n_out) * @as(usize, w_row_bytes),
            .ms_dn = @intCast(ms_elems),
            .act_s = @as(usize, S2_KG) * @as(usize, total_pairs),
            .ws_dn = @as(usize, e) * @as(usize, dom.n_out) * @as(usize, S2_KG),
            .tiles = @as(usize, max_tiles) * 4,
            .tcount = 1,
            .order = @as(usize, total_pairs),
            .scores = @as(usize, total_pairs),
            .y = @as(usize, m) * @as(usize, dom.n_out),
            .ovf_idx = @as(usize, dom.max_ovf),
            .ovf_val = @as(usize, dom.max_ovf),
            .ovf_cnt = 1,
        }),
    };
}

pub const COOP_STAGE2_DET5_HINT4L_CONTRACT: op_contract.OpContract(CoopStage2Det5Hint4lArg, dispatch.Route, Stage2Hint4Meta, CoopStage2Det5Dims) = .{
    .args = .init(.{
        .act_q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_dn_pack = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.uint8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ms_dn = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = DT_U64_OR_U8, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .act_s = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ws_dn = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .tiles = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .tcount = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .order = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .scores = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y = .{ .role = .buffer_rw, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ovf_idx = .{ .role = .buffer_rw, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ovf_val = .{ .role = .buffer_rw, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ovf_cnt = .{ .role = .buffer_rw, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint4l_bm32_metal_fn,
        fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint4l_bm64_metal_fn,
        fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32_metal_fn,
        fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm64_metal_fn,
        fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint2v2_g8m5_bm32_metal_fn,
        fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint2v2_g8m5_bm64_metal_fn,
        fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint5v2_s16d16_bm32_metal_fn,
        fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint5v2_s16d16_bm64_metal_fn,
        fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint6v2_s16d16_bm32_metal_fn,
        fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint6v2_s16d16_bm64_metal_fn,
        fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint3v2_s16d16_bm32_metal_fn,
        fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint3v2_s16d16_bm64_metal_fn,
    } }),
    .dims = validateCoopStage2Hint4lDims,
};

pub const COOP_STAGE2_HINT4L_BM32_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint4l_bm32_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint4l_bm32_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint4l_bm32_metal_math_mode,
};

pub const COOP_STAGE2_HINT4L_BM64_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint4l_bm64_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint4l_bm64_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint4l_bm64_metal_math_mode,
};

pub const COOP_STAGE2_HINT4V2_S16D16_BM32_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32_metal_math_mode,
};

pub const COOP_STAGE2_HINT4V2_S16D16_BM64_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm64_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm64_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm64_metal_math_mode,
};

pub const COOP_STAGE2_HINT2V2_G8M5_BM32_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint2v2_g8m5_bm32_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint2v2_g8m5_bm32_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint2v2_g8m5_bm32_metal_math_mode,
};

pub const COOP_STAGE2_HINT2V2_G8M5_BM64_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint2v2_g8m5_bm64_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint2v2_g8m5_bm64_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint2v2_g8m5_bm64_metal_math_mode,
};

pub const COOP_STAGE2_HINT5V2_S16D16_BM32_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint5v2_s16d16_bm32_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint5v2_s16d16_bm32_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint5v2_s16d16_bm32_metal_math_mode,
};

pub const COOP_STAGE2_HINT5V2_S16D16_BM64_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint5v2_s16d16_bm64_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint5v2_s16d16_bm64_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint5v2_s16d16_bm64_metal_math_mode,
};

pub const COOP_STAGE2_HINT6V2_S16D16_BM32_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint6v2_s16d16_bm32_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint6v2_s16d16_bm32_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint6v2_s16d16_bm32_metal_math_mode,
};

pub const COOP_STAGE2_HINT6V2_S16D16_BM64_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint6v2_s16d16_bm64_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint6v2_s16d16_bm64_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint6v2_s16d16_bm64_metal_math_mode,
};

pub const COOP_STAGE2_HINT3V2_S16D16_BM32_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint3v2_s16d16_bm32_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint3v2_s16d16_bm32_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint3v2_s16d16_bm32_metal_math_mode,
};

pub const COOP_STAGE2_HINT3V2_S16D16_BM64_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint3v2_s16d16_bm64_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint3v2_s16d16_bm64_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_coop_stage2_det5_rc_b256_hint3v2_s16d16_bm64_metal_math_mode,
};

pub fn stage2Hint4Bundle(fmt: HintPromptFormat, variant: Stage2BmVariant) qs.KernelBundle {
    return switch (fmt) {
        .hint4l => switch (variant) {
            .bm32 => COOP_STAGE2_HINT4L_BM32_BUNDLE,
            .bm64 => COOP_STAGE2_HINT4L_BM64_BUNDLE,
        },
        .hint4v2_s16d16 => switch (variant) {
            .bm32 => COOP_STAGE2_HINT4V2_S16D16_BM32_BUNDLE,
            .bm64 => COOP_STAGE2_HINT4V2_S16D16_BM64_BUNDLE,
        },
        .hint2v2_g8m5 => switch (variant) {
            .bm32 => COOP_STAGE2_HINT2V2_G8M5_BM32_BUNDLE,
            .bm64 => COOP_STAGE2_HINT2V2_G8M5_BM64_BUNDLE,
        },
        .hint5v2_s16d16 => switch (variant) {
            .bm32 => COOP_STAGE2_HINT5V2_S16D16_BM32_BUNDLE,
            .bm64 => COOP_STAGE2_HINT5V2_S16D16_BM64_BUNDLE,
        },
        .hint6v2_s16d16 => switch (variant) {
            .bm32 => COOP_STAGE2_HINT6V2_S16D16_BM32_BUNDLE,
            .bm64 => COOP_STAGE2_HINT6V2_S16D16_BM64_BUNDLE,
        },
        .hint3v2_s16d16 => switch (variant) {
            .bm32 => COOP_STAGE2_HINT3V2_S16D16_BM32_BUNDLE,
            .bm64 => COOP_STAGE2_HINT3V2_S16D16_BM64_BUNDLE,
        },
    };
}

/// All 4 inline Coop B256 prompt bundles (`S1 ko32_f2`, `S1 ko64_f1`, `S2 bm32`, `S2 bm64`) for one format.
pub fn coopPromptBundles(fmt: HintPromptFormat) [4]qs.KernelBundle {
    return .{
        stage1Hint4Bundle(fmt, .ko32_f2),
        stage1Hint4Bundle(fmt, .ko64_f1),
        stage2Hint4Bundle(fmt, .bm32),
        stage2Hint4Bundle(fmt, .bm64),
    };
}

/// Prewarm all 4 inline Coop B256 prompt PSOs for `fmt` at load (`rt_jit == 0`).
pub fn prewarmCoopPrompt(dev: qs.Device, cache: *qs.PipelineCache, fmt: HintPromptFormat) dispatch.DispatchError!void {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    try hint4l_moe_hybrid.requireServedPromptFormatDispatch(fmt);
    for (coopPromptBundles(fmt)) |b| {
        _ = try cache.getOrCompileBundle(dev, b);
    }
}

pub fn encodeMoeCoopStage2Det5Hint4lB256WithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: CoopStage2Det5Hint4lSpec,
) dispatch.DispatchError!dispatch.DispatchResult {
    try hint4l_moe_hybrid.requireServedPromptFormatDispatch(spec.format);
    const facts: op_contract.Facts(CoopStage2Det5Hint4lArg) = .init(.{
        .act_q = spec.act_q.facts(),
        .w_dn_pack = spec.w_dn_pack.facts(),
        .ms_dn = spec.ms_dn.facts(),
        .act_s = spec.act_s.facts(),
        .ws_dn = spec.ws_dn.facts(),
        .tiles = spec.tiles.facts(),
        .tcount = spec.tcount.facts(),
        .order = spec.order.facts(),
        .scores = spec.scores.facts(),
        .y = spec.y.facts(),
        .ovf_idx = spec.ovf_idx.facts(),
        .ovf_val = spec.ovf_val.facts(),
        .ovf_cnt = spec.ovf_cnt.facts(),
    });
    const v = try op_contract.validate(&COOP_STAGE2_DET5_HINT4L_CONTRACT, .metal, &facts, .{ .variant = spec.variant, .format = spec.format });
    const bundle = stage2Hint4Bundle(spec.format, spec.variant);
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.UnvalidatedDispatch;
    if (pso.simd_width != 32) return error.OccupancyFloorFailed;
    const tg: [3]u32 = .{ S2_NT, 1, 1 };
    if (pso.max_tg_threads < tg[0]) return error.OccupancyFloorFailed;
    const grid: [3]u32 = .{ v.dims.max_tiles * v.dims.sub_n, S2_N_BLOCKS, 1 };
    const p: graphs.MoeGroupSmallMParams = .{ .total_pairs = v.dims.total_pairs };
    const root = graphs.graph_nax_int8_moe_coop_stage2_det5_rc_b256_hint4l_bm64.single;
    comptime {
        const roots = [_]fusion.tree.Root{
            graphs.graph_nax_int8_moe_coop_stage2_det5_rc_b256_hint4l_bm32.single,
            graphs.graph_nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32.single,
            graphs.graph_nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm64.single,
            graphs.graph_nax_int8_moe_coop_stage2_det5_rc_b256_hint2v2_g8m5_bm32.single,
            graphs.graph_nax_int8_moe_coop_stage2_det5_rc_b256_hint2v2_g8m5_bm64.single,
            graphs.graph_nax_int8_moe_coop_stage2_det5_rc_b256_hint5v2_s16d16_bm32.single,
            graphs.graph_nax_int8_moe_coop_stage2_det5_rc_b256_hint5v2_s16d16_bm64.single,
            graphs.graph_nax_int8_moe_coop_stage2_det5_rc_b256_hint6v2_s16d16_bm32.single,
            graphs.graph_nax_int8_moe_coop_stage2_det5_rc_b256_hint6v2_s16d16_bm64.single,
            graphs.graph_nax_int8_moe_coop_stage2_det5_rc_b256_hint3v2_s16d16_bm32.single,
            graphs.graph_nax_int8_moe_coop_stage2_det5_rc_b256_hint3v2_s16d16_bm64.single,
        };
        for (roots) |r| {
            if (paramsSlot(r) != paramsSlot(root)) @compileError("Stage-2 HINT4 params slot mismatch");
            for ([_][]const u8{ "act_q", "w_dn_pack", "ms_dn", "act_s", "ws_dn", "tiles", "tcount", "order", "scores", "y", "ovf_idx", "ovf_val", "ovf_cnt" }) |nm| {
                if (bufSlot(r, nm) != bufSlot(root, nm)) @compileError("Stage-2 HINT4 buffer slot mismatch: " ++ nm);
            }
        }
    }

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.act_q, comptime bufSlot(root, "act_q"));
    try enc.setTensorReadOnly(spec.w_dn_pack, comptime bufSlot(root, "w_dn_pack"));
    try enc.setTensorReadOnly(spec.ms_dn, comptime bufSlot(root, "ms_dn"));
    try enc.setTensorReadOnly(spec.act_s, comptime bufSlot(root, "act_s"));
    try enc.setTensorReadOnly(spec.ws_dn, comptime bufSlot(root, "ws_dn"));
    try enc.setTensorReadOnly(spec.tiles, comptime bufSlot(root, "tiles"));
    try enc.setTensorReadOnly(spec.tcount, comptime bufSlot(root, "tcount"));
    try enc.setTensorReadOnly(spec.order, comptime bufSlot(root, "order"));
    try enc.setTensorReadOnly(spec.scores, comptime bufSlot(root, "scores"));
    try enc.setTensor(spec.y, comptime bufSlot(root, "y"));
    try enc.setTensor(spec.ovf_idx, comptime bufSlot(root, "ovf_idx"));
    try enc.setTensor(spec.ovf_val, comptime bufSlot(root, "ovf_val"));
    try enc.setTensor(spec.ovf_cnt, comptime bufSlot(root, "ovf_cnt"));
    try enc.setValue(graphs.MoeGroupSmallMParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = if (spec.variant == .bm32) graphs.COOP_S2_HINT4L_BM32_SMEM_BYTES else graphs.COOP_S2_HINT4L_BM64_SMEM_BYTES,
        },
    };
}

pub fn encodeMoeCoopStage2Det5Hint4lB256(
    dev: qs.Device,
    pipelines: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: CoopStage2Det5Hint4lSpec,
) dispatch.DispatchError!dispatch.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    try hint4l_moe_hybrid.requireServedPromptFormatDispatch(spec.format);
    const bundle = stage2Hint4Bundle(spec.format, spec.variant);
    const pso = try pipelines.getOrCompileBundle(dev, bundle);
    return encodeMoeCoopStage2Det5Hint4lB256WithPso(enc, pso, spec);
}

// ── Host Contract Boundary & Refusal Tests ──────────────────────────────────

fn makeFacts(shape: []const usize, dtype: op_contract.DType, buf_id: usize, byte_offset: usize) op_contract.ArgFacts {
    var sh: [op_contract.MAX_DIMS]i32 = @splat(0);
    var st: [op_contract.MAX_DIMS]i64 = @splat(0);
    var stride: i64 = 1;
    var i: usize = shape.len;
    while (i > 0) {
        i -= 1;
        sh[i] = @intCast(shape[i]);
        st[i] = stride;
        stride *= @as(i64, @intCast(shape[i]));
    }
    return .{
        .dtype = dtype,
        .ndim = @intCast(shape.len),
        .shape = sh,
        .strides = st,
        .buffer_id = buf_id,
        .byte_offset = byte_offset,
    };
}

test "host: Coop Stage-1 contracts accept min/max domain bounds and refuse one-past + alignment" {
    const dom = STAGE1_DOMAIN;
    try std.testing.expectEqual(graphs.COOP_B256_MAX_M, dom.max_m);
    try std.testing.expectEqual(graphs.COOP_B256_MAX_M * TOPK, dom.max_total_pairs);
    try std.testing.expectEqual(graphs.COOP_B256_MAX_M, STAGE1_SPLITW_DOMAIN.max_m);
    try std.testing.expectEqual(graphs.COOP_B256_MAX_M * TOPK, STAGE1_SPLITW_DOMAIN.max_total_pairs);
    for ([_]struct { m: u32, e: u32, pairs: u32, tiles: u32 }{
        .{ .m = dom.min_m, .e = dom.min_e, .pairs = dom.min_total_pairs, .tiles = dom.min_max_tiles },
        .{ .m = graphs.COOP_B256_MAX_M, .e = dom.max_e, .pairs = graphs.COOP_B256_MAX_M * TOPK, .tiles = dom.max_max_tiles },
    }) |tc| {
        const f = op_contract.Facts(CoopStage1Arg).init(.{
            .xq = makeFacts(&.{ tc.m, K_DIM }, .int8, 1, 0),
            .w_gu = makeFacts(&.{ tc.e, 2 * INTER_DIM, K_DIM }, .int8, 2, 0),
            .xs = makeFacts(&.{ S1_KG, tc.m }, .float32, 3, 0),
            .ws_gu = makeFacts(&.{ tc.e, 2 * INTER_DIM, S1_KG }, .float32, 4, 0),
            .tiles = makeFacts(&.{ tc.tiles, 4 }, .uint32, 5, 0),
            .tcount = makeFacts(&.{1}, .uint32, 6, 0),
            .rmap = makeFacts(&.{tc.pairs}, .uint32, 7, 0),
            .act_sw = makeFacts(&.{ tc.pairs, INTER_DIM }, .bfloat16, 8, 0),
        });
        const v = try op_contract.validate(&COOP_STAGE1_CONTRACT, .metal, &f, {});
        try std.testing.expectEqual(tc.m, v.dims.m_rows);
    }

    // One-past COOP_B256_MAX_M (63489) MUST fail closed on both Single-W and Split-W Direct contracts.
    const bad_m = op_contract.Facts(CoopStage1Arg).init(.{
        .xq = makeFacts(&.{ graphs.COOP_B256_MAX_M + 1, K_DIM }, .int8, 1, 0),
        .w_gu = makeFacts(&.{ 2, 2 * INTER_DIM, K_DIM }, .int8, 2, 0),
        .xs = makeFacts(&.{ S1_KG, graphs.COOP_B256_MAX_M + 1 }, .float32, 3, 0),
        .ws_gu = makeFacts(&.{ 2, 2 * INTER_DIM, S1_KG }, .float32, 4, 0),
        .tiles = makeFacts(&.{ 1, 4 }, .uint32, 5, 0),
        .tcount = makeFacts(&.{1}, .uint32, 6, 0),
        .rmap = makeFacts(&.{8}, .uint32, 7, 0),
        .act_sw = makeFacts(&.{ 8, INTER_DIM }, .bfloat16, 8, 0),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&COOP_STAGE1_CONTRACT, .metal, &bad_m, {}));

    const bad_m_sw = op_contract.Facts(CoopStage1SplitWArg).init(.{
        .xq = makeFacts(&.{ graphs.COOP_B256_MAX_M + 1, K_DIM }, .int8, 1, 0),
        .w_lo = makeFacts(&.{ 1, 2 * INTER_DIM, K_DIM }, .int8, 2, 0),
        .w_hi = makeFacts(&.{ 1, 2 * INTER_DIM, K_DIM }, .int8, 3, 0),
        .xs = makeFacts(&.{ S1_KG, graphs.COOP_B256_MAX_M + 1 }, .float32, 4, 0),
        .ws_gu = makeFacts(&.{ 2, 2 * INTER_DIM, S1_KG }, .float32, 5, 0),
        .tiles = makeFacts(&.{ 1, 4 }, .uint32, 6, 0),
        .tcount = makeFacts(&.{1}, .uint32, 7, 0),
        .rmap = makeFacts(&.{8}, .uint32, 8, 0),
        .act_sw = makeFacts(&.{ 8, INTER_DIM }, .bfloat16, 9, 0),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&COOP_STAGE1_SPLITW_CONTRACT, .metal, &bad_m_sw, {}));

    // Misaligned Stage-1 single-W operands (`xq`, `w_gu`, `ws_gu`, `tiles`, `act_sw`) MUST all fail closed.
    for ([_]struct { xq_off: usize, wgu_off: usize, ws_off: usize, tl_off: usize, out_off: usize }{
        .{ .xq_off = 4, .wgu_off = 0, .ws_off = 0, .tl_off = 0, .out_off = 0 },
        .{ .xq_off = 0, .wgu_off = 8, .ws_off = 0, .tl_off = 0, .out_off = 0 },
        .{ .xq_off = 0, .wgu_off = 0, .ws_off = 2, .tl_off = 0, .out_off = 0 },
        .{ .xq_off = 0, .wgu_off = 0, .ws_off = 0, .tl_off = 4, .out_off = 0 },
        .{ .xq_off = 0, .wgu_off = 0, .ws_off = 0, .tl_off = 0, .out_off = 8 },
    }) |al| {
        const bad_align = op_contract.Facts(CoopStage1Arg).init(.{
            .xq = makeFacts(&.{ 8, K_DIM }, .int8, 1, al.xq_off),
            .w_gu = makeFacts(&.{ 2, 2 * INTER_DIM, K_DIM }, .int8, 2, al.wgu_off),
            .xs = makeFacts(&.{ S1_KG, 8 }, .float32, 3, 0),
            .ws_gu = makeFacts(&.{ 2, 2 * INTER_DIM, S1_KG }, .float32, 4, al.ws_off),
            .tiles = makeFacts(&.{ 1, 4 }, .uint32, 5, al.tl_off),
            .tcount = makeFacts(&.{1}, .uint32, 6, 0),
            .rmap = makeFacts(&.{8}, .uint32, 7, 0),
            .act_sw = makeFacts(&.{ 8, INTER_DIM }, .bfloat16, 8, al.out_off),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&COOP_STAGE1_CONTRACT, .metal, &bad_align, {}));
    }

    // Split-W: pinned strictly to served E=2, e_half=1 (w_lo=1, w_hi=1).
    const sw_ok = op_contract.Facts(CoopStage1SplitWArg).init(.{
        .xq = makeFacts(&.{ 8, K_DIM }, .int8, 1, 0),
        .w_lo = makeFacts(&.{ 1, 2 * INTER_DIM, K_DIM }, .int8, 2, 0),
        .w_hi = makeFacts(&.{ 1, 2 * INTER_DIM, K_DIM }, .int8, 3, 0),
        .xs = makeFacts(&.{ S1_KG, 8 }, .float32, 4, 0),
        .ws_gu = makeFacts(&.{ 2, 2 * INTER_DIM, S1_KG }, .float32, 5, 0),
        .tiles = makeFacts(&.{ 65, 4 }, .uint32, 6, 0),
        .tcount = makeFacts(&.{1}, .uint32, 7, 0),
        .rmap = makeFacts(&.{64}, .uint32, 8, 0),
        .act_sw = makeFacts(&.{ 64, INTER_DIM }, .bfloat16, 9, 0),
    });
    const sw_v = try op_contract.validate(&COOP_STAGE1_SPLITW_CONTRACT, .metal, &sw_ok, {});
    try std.testing.expectEqual(@as(u32, 1), sw_v.dims.e_half);
    try std.testing.expectEqual(@as(u32, 2), sw_v.dims.e_cnt);

    // Refuse non-served E / e_half splits on split-W (E=3 e_half=1, E=3 e_half=2, E=4 e_half=2, E=256 e_half=128).
    for ([_]struct { e_lo: u32, e_hi: u32 }{
        .{ .e_lo = 1, .e_hi = 2 },
        .{ .e_lo = 2, .e_hi = 1 },
        .{ .e_lo = 2, .e_hi = 2 },
        .{ .e_lo = 128, .e_hi = 128 },
    }) |sp| {
        const sw_bad_e = op_contract.Facts(CoopStage1SplitWArg).init(.{
            .xq = makeFacts(&.{ 8, K_DIM }, .int8, 1, 0),
            .w_lo = makeFacts(&.{ sp.e_lo, 2 * INTER_DIM, K_DIM }, .int8, 2, 0),
            .w_hi = makeFacts(&.{ sp.e_hi, 2 * INTER_DIM, K_DIM }, .int8, 3, 0),
            .xs = makeFacts(&.{ S1_KG, 8 }, .float32, 4, 0),
            .ws_gu = makeFacts(&.{ sp.e_lo + sp.e_hi, 2 * INTER_DIM, S1_KG }, .float32, 5, 0),
            .tiles = makeFacts(&.{ 65, 4 }, .uint32, 6, 0),
            .tcount = makeFacts(&.{1}, .uint32, 7, 0),
            .rmap = makeFacts(&.{64}, .uint32, 8, 0),
            .act_sw = makeFacts(&.{ 64, INTER_DIM }, .bfloat16, 9, 0),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&COOP_STAGE1_SPLITW_CONTRACT, .metal, &sw_bad_e, {}));
    }

    // Refuse misaligned Stage-1 split-W operands (`w_lo`, `w_hi`, `ws_gu`, `act_sw`).
    for ([_]struct { lo_off: usize, hi_off: usize, ws_off: usize, out_off: usize }{
        .{ .lo_off = 8, .hi_off = 0, .ws_off = 0, .out_off = 0 },
        .{ .lo_off = 0, .hi_off = 8, .ws_off = 0, .out_off = 0 },
        .{ .lo_off = 0, .hi_off = 0, .ws_off = 2, .out_off = 0 },
        .{ .lo_off = 0, .hi_off = 0, .ws_off = 0, .out_off = 8 },
    }) |al| {
        const sw_bad_al = op_contract.Facts(CoopStage1SplitWArg).init(.{
            .xq = makeFacts(&.{ 8, K_DIM }, .int8, 1, 0),
            .w_lo = makeFacts(&.{ 1, 2 * INTER_DIM, K_DIM }, .int8, 2, al.lo_off),
            .w_hi = makeFacts(&.{ 1, 2 * INTER_DIM, K_DIM }, .int8, 3, al.hi_off),
            .xs = makeFacts(&.{ S1_KG, 8 }, .float32, 4, 0),
            .ws_gu = makeFacts(&.{ 2, 2 * INTER_DIM, S1_KG }, .float32, 5, al.ws_off),
            .tiles = makeFacts(&.{ 65, 4 }, .uint32, 6, 0),
            .tcount = makeFacts(&.{1}, .uint32, 7, 0),
            .rmap = makeFacts(&.{64}, .uint32, 8, 0),
            .act_sw = makeFacts(&.{ 64, INTER_DIM }, .bfloat16, 9, al.out_off),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&COOP_STAGE1_SPLITW_CONTRACT, .metal, &sw_bad_al, {}));
    }
}

test "host: Coop Stage-2 DET5 contracts accept min/max bounds for BM32 & BM64 and refuse one-past + alignment" {
    for ([_]Stage2BmVariant{ .bm32, .bm64 }) |variant| {
        const dom = if (variant == .bm32) STAGE2_BM32_DOMAIN else STAGE2_BM64_DOMAIN;
        try std.testing.expectEqual(graphs.COOP_B256_MAX_M, dom.max_m);
        for ([_]struct { m: u32, e: u32, tiles: u32 }{
            .{ .m = dom.min_m, .e = dom.min_e, .tiles = dom.min_max_tiles },
            .{ .m = graphs.COOP_B256_MAX_M, .e = dom.max_e, .tiles = dom.max_max_tiles },
        }) |tc| {
            const tp: usize = @as(usize, tc.m) * TOPK;
            const f = op_contract.Facts(CoopStage2Det5Arg).init(.{
                .act_q = makeFacts(&.{ tp, INTER_DIM }, .int8, 1, 0),
                .w_dn = makeFacts(&.{ tc.e, K_DIM, INTER_DIM }, .int8, 2, 0),
                .act_s = makeFacts(&.{ S2_KG, tp }, .float32, 3, 0),
                .ws_dn = makeFacts(&.{ tc.e, K_DIM, S2_KG }, .float32, 4, 0),
                .tiles = makeFacts(&.{ tc.tiles, 4 }, .uint32, 5, 0),
                .tcount = makeFacts(&.{1}, .uint32, 6, 0),
                .order = makeFacts(&.{tp}, .uint32, 7, 0),
                .scores = makeFacts(&.{tp}, .bfloat16, 8, 0),
                .y = makeFacts(&.{ tc.m, K_DIM }, .int32, 9, 0),
                .ovf_idx = makeFacts(&.{S2_MAX_OVF}, .uint32, 10, 0),
                .ovf_val = makeFacts(&.{S2_MAX_OVF}, .int32, 11, 0),
                .ovf_cnt = makeFacts(&.{1}, .uint32, 12, 0),
            });
            const v = try op_contract.validate(&COOP_STAGE2_DET5_CONTRACT, .metal, &f, variant);
            try std.testing.expectEqual(dom.sub_n, v.dims.sub_n);
        }

        // One-past COOP_B256_MAX_M (63489) MUST fail closed for both BM32 and BM64.
        {
            const bad_m: usize = graphs.COOP_B256_MAX_M + 1;
            const bad_tp: usize = bad_m * TOPK;
            const bad_m_f = op_contract.Facts(CoopStage2Det5Arg).init(.{
                .act_q = makeFacts(&.{ bad_tp, INTER_DIM }, .int8, 1, 0),
                .w_dn = makeFacts(&.{ 2, K_DIM, INTER_DIM }, .int8, 2, 0),
                .act_s = makeFacts(&.{ S2_KG, bad_tp }, .float32, 3, 0),
                .ws_dn = makeFacts(&.{ 2, K_DIM, S2_KG }, .float32, 4, 0),
                .tiles = makeFacts(&.{ 65, 4 }, .uint32, 5, 0),
                .tcount = makeFacts(&.{1}, .uint32, 6, 0),
                .order = makeFacts(&.{bad_tp}, .uint32, 7, 0),
                .scores = makeFacts(&.{bad_tp}, .bfloat16, 8, 0),
                .y = makeFacts(&.{ bad_m, K_DIM }, .int32, 9, 0),
                .ovf_idx = makeFacts(&.{S2_MAX_OVF}, .uint32, 10, 0),
                .ovf_val = makeFacts(&.{S2_MAX_OVF}, .int32, 11, 0),
                .ovf_cnt = makeFacts(&.{1}, .uint32, 12, 0),
            });
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&COOP_STAGE2_DET5_CONTRACT, .metal, &bad_m_f, variant));
        }

        // Refuse misaligned MPP (`act_q`, `w_dn`), `ws_dn` (8 B), and `tiles` (16 B) offsets.
        for ([_]struct { aq_off: usize, wdn_off: usize, ws_off: usize, tl_off: usize }{
            .{ .aq_off = 8, .wdn_off = 0, .ws_off = 0, .tl_off = 0 },
            .{ .aq_off = 0, .wdn_off = 8, .ws_off = 0, .tl_off = 0 },
            .{ .aq_off = 0, .wdn_off = 0, .ws_off = 4, .tl_off = 0 },
            .{ .aq_off = 0, .wdn_off = 0, .ws_off = 0, .tl_off = 4 },
        }) |al| {
            const bad_al = op_contract.Facts(CoopStage2Det5Arg).init(.{
                .act_q = makeFacts(&.{ 64, INTER_DIM }, .int8, 1, al.aq_off),
                .w_dn = makeFacts(&.{ 2, K_DIM, INTER_DIM }, .int8, 2, al.wdn_off),
                .act_s = makeFacts(&.{ S2_KG, 64 }, .float32, 3, 0),
                .ws_dn = makeFacts(&.{ 2, K_DIM, S2_KG }, .float32, 4, al.ws_off),
                .tiles = makeFacts(&.{ 65, 4 }, .uint32, 5, al.tl_off),
                .tcount = makeFacts(&.{1}, .uint32, 6, 0),
                .order = makeFacts(&.{64}, .uint32, 7, 0),
                .scores = makeFacts(&.{64}, .bfloat16, 8, 0),
                .y = makeFacts(&.{ 8, K_DIM }, .int32, 9, 0),
                .ovf_idx = makeFacts(&.{S2_MAX_OVF}, .uint32, 10, 0),
                .ovf_val = makeFacts(&.{S2_MAX_OVF}, .int32, 11, 0),
                .ovf_cnt = makeFacts(&.{1}, .uint32, 12, 0),
            });
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&COOP_STAGE2_DET5_CONTRACT, .metal, &bad_al, variant));
        }

        const bad_tiles = op_contract.Facts(CoopStage2Det5Arg).init(.{
            .act_q = makeFacts(&.{ 64, INTER_DIM }, .int8, 1, 0),
            .w_dn = makeFacts(&.{ 2, K_DIM, INTER_DIM }, .int8, 2, 0),
            .act_s = makeFacts(&.{ S2_KG, 64 }, .float32, 3, 0),
            .ws_dn = makeFacts(&.{ 2, K_DIM, S2_KG }, .float32, 4, 0),
            .tiles = makeFacts(&.{ dom.max_max_tiles + 1, 4 }, .uint32, 5, 0),
            .tcount = makeFacts(&.{1}, .uint32, 6, 0),
            .order = makeFacts(&.{64}, .uint32, 7, 0),
            .scores = makeFacts(&.{64}, .bfloat16, 8, 0),
            .y = makeFacts(&.{ 8, K_DIM }, .int32, 9, 0),
            .ovf_idx = makeFacts(&.{S2_MAX_OVF}, .uint32, 10, 0),
            .ovf_val = makeFacts(&.{S2_MAX_OVF}, .int32, 11, 0),
            .ovf_cnt = makeFacts(&.{1}, .uint32, 12, 0),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&COOP_STAGE2_DET5_CONTRACT, .metal, &bad_tiles, variant));
    }
}

test "host: Coop Stage-1 HINT4L inline contract accepts min/max bounds and refuses one-past, alignment, dtype, aliasing" {
    const dom = STAGE1_HINT4L_DOMAIN;
    try std.testing.expectEqual(@as(u32, 512), dom.min_m);
    try std.testing.expectEqual(@as(u32, 2048), STAGE1_HINT4L_KO32_MAX_M);
    try std.testing.expectEqual(@as(u32, 5120), dom.max_m);
    try std.testing.expectEqual(graphs.STAGE1_HINT4L_MIN_M, dom.min_m);
    try std.testing.expectEqual(graphs.STAGE1_HINT4L_MAX_M, dom.max_m);
    try std.testing.expectEqual(Stage1Hint4lVariant.ko32_f2, selectStage1Hint4lVariant(dom.min_m));
    try std.testing.expectEqual(Stage1Hint4lVariant.ko32_f2, selectStage1Hint4lVariant(STAGE1_HINT4L_KO32_MAX_M));
    if (STAGE1_HINT4L_KO32_MAX_M < dom.max_m) {
        try std.testing.expectEqual(Stage1Hint4lVariant.ko64_f1, selectStage1Hint4lVariant(STAGE1_HINT4L_KO32_MAX_M + 1));
        try std.testing.expectEqual(Stage1Hint4lVariant.ko64_f1, selectStage1Hint4lVariant(dom.max_m));
    }
    // Verify both K-outer graphs share identical ABI slot layout (so shared binding works).
    comptime {
        const r32 = graphs.graph_nax_int8_moe_coop_stage1_hint4l_ko32_f2_b256_bf16.single;
        const r64 = graphs.graph_nax_int8_moe_coop_stage1_hint4l_ko64_f1_b256_bf16.single;
        for ([_][]const u8{ "xq", "w_gu_pack", "ms_gu", "xs", "ws_gu", "tiles", "tcount", "rmap", "act_sw" }) |nm| {
            if (bufSlot(r32, nm) != bufSlot(r64, nm)) @compileError("ABI slot mismatch between ko32_f2 and ko64_f1");
        }
        if (paramsSlot(r32) != paramsSlot(r64)) @compileError("params slot mismatch between ko32_f2 and ko64_f1");
    }
    for ([_]struct { m: u32, e: u32, tiles: u32 }{
        .{ .m = dom.min_m, .e = dom.min_e, .tiles = dom.min_max_tiles },
        .{ .m = STAGE1_HINT4L_KO32_MAX_M, .e = dom.max_e, .tiles = 512 },
        .{ .m = dom.max_m, .e = dom.max_e, .tiles = dom.max_max_tiles },
    }) |tc| {
        const pairs = tc.m * TOPK;
        const f = op_contract.Facts(CoopStage1Hint4lArg).init(.{
            .xq = makeFacts(&.{ tc.m, K_DIM }, .int8, 1, 0),
            .w_gu_pack = makeFacts(&.{ tc.e, 2 * INTER_DIM, K_DIM / 2 }, .uint8, 2, 0),
            .ms_gu = makeFacts(&.{ tc.e, 2 * INTER_DIM, S1_KG }, .uint64, 3, 0),
            .xs = makeFacts(&.{ S1_KG, tc.m }, .float32, 4, 0),
            .ws_gu = makeFacts(&.{ tc.e, 2 * INTER_DIM, S1_KG }, .float32, 5, 0),
            .tiles = makeFacts(&.{ tc.tiles, 4 }, .uint32, 6, 0),
            .tcount = makeFacts(&.{1}, .uint32, 7, 0),
            .rmap = makeFacts(&.{pairs}, .uint32, 8, 0),
            .act_sw = makeFacts(&.{ pairs, INTER_DIM }, .bfloat16, 9, 0),
        });
        const v32 = try op_contract.validate(&COOP_STAGE1_HINT4L_KO32_CONTRACT, .metal, &f, .hint4l);
        const v64 = try op_contract.validate(&COOP_STAGE1_HINT4L_KO64_CONTRACT, .metal, &f, .hint4l);
        try std.testing.expectEqual(tc.m, v32.dims.m_rows);
        try std.testing.expectEqual(tc.m, v64.dims.m_rows);
        try std.testing.expectEqual(tc.e, v32.dims.e_cnt);
        try std.testing.expectEqual(pairs, v32.dims.total_pairs);
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&COOP_STAGE1_HINT4L_KO32_CONTRACT, .metal, &f, .hint4v2_s16d16));

        const f_m8 = op_contract.Facts(CoopStage1Hint4lArg).init(.{
            .xq = makeFacts(&.{ tc.m, K_DIM }, .int8, 1, 0),
            .w_gu_pack = makeFacts(&.{ tc.e, 2 * INTER_DIM, K_DIM / 2 }, .uint8, 2, 0),
            .ms_gu = makeFacts(&.{ tc.e, 2 * INTER_DIM, K_DIM / 16 }, .uint8, 3, 0),
            .xs = makeFacts(&.{ S1_KG, tc.m }, .float32, 4, 0),
            .ws_gu = makeFacts(&.{ tc.e, 2 * INTER_DIM, S1_KG }, .float32, 5, 0),
            .tiles = makeFacts(&.{ tc.tiles, 4 }, .uint32, 6, 0),
            .tcount = makeFacts(&.{1}, .uint32, 7, 0),
            .rmap = makeFacts(&.{pairs}, .uint32, 8, 0),
            .act_sw = makeFacts(&.{ pairs, INTER_DIM }, .bfloat16, 9, 0),
        });
        _ = try op_contract.validate(&COOP_STAGE1_HINT4L_KO32_CONTRACT, .metal, &f_m8, .hint4v2_s16d16);
        _ = try op_contract.validate(&COOP_STAGE1_HINT4L_KO64_CONTRACT, .metal, &f_m8, .hint4v2_s16d16);
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&COOP_STAGE1_HINT4L_KO32_CONTRACT, .metal, &f_m8, .hint4l));
    }

    // Refuse 8-byte ms_gu offset for s16d16 (requires 16B alignment).
    {
        const bad_m8_al = op_contract.Facts(CoopStage1Hint4lArg).init(.{
            .xq = makeFacts(&.{ dom.min_m, K_DIM }, .int8, 1, 0),
            .w_gu_pack = makeFacts(&.{ 2, 2 * INTER_DIM, K_DIM / 2 }, .uint8, 2, 0),
            .ms_gu = makeFacts(&.{ 2, 2 * INTER_DIM, K_DIM / 16 }, .uint8, 3, 8),
            .xs = makeFacts(&.{ S1_KG, dom.min_m }, .float32, 4, 0),
            .ws_gu = makeFacts(&.{ 2, 2 * INTER_DIM, S1_KG }, .float32, 5, 0),
            .tiles = makeFacts(&.{ 64, 4 }, .uint32, 6, 0),
            .tcount = makeFacts(&.{1}, .uint32, 7, 0),
            .rmap = makeFacts(&.{dom.min_m * TOPK}, .uint32, 8, 0),
            .act_sw = makeFacts(&.{ dom.min_m * TOPK, INTER_DIM }, .bfloat16, 9, 0),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&COOP_STAGE1_HINT4L_KO32_CONTRACT, .metal, &bad_m8_al, .hint4v2_s16d16));
    }

    // Refuse M < min_m (511) and M > max_m (5121).
    for ([_]u32{ dom.min_m - 1, dom.max_m + 1 }) |bad_mv| {
        const bp = bad_mv * TOPK;
        const bad_m = op_contract.Facts(CoopStage1Hint4lArg).init(.{
            .xq = makeFacts(&.{ bad_mv, K_DIM }, .int8, 1, 0),
            .w_gu_pack = makeFacts(&.{ 256, 2 * INTER_DIM, K_DIM / 2 }, .uint8, 2, 0),
            .ms_gu = makeFacts(&.{ 256, 2 * INTER_DIM, S1_KG }, .uint64, 3, 0),
            .xs = makeFacts(&.{ S1_KG, bad_mv }, .float32, 4, 0),
            .ws_gu = makeFacts(&.{ 256, 2 * INTER_DIM, S1_KG }, .float32, 5, 0),
            .tiles = makeFacts(&.{ 64, 4 }, .uint32, 6, 0),
            .tcount = makeFacts(&.{1}, .uint32, 7, 0),
            .rmap = makeFacts(&.{bp}, .uint32, 8, 0),
            .act_sw = makeFacts(&.{ bp, INTER_DIM }, .bfloat16, 9, 0),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&COOP_STAGE1_HINT4L_CONTRACT, .metal, &bad_m, .hint4l));
    }

    // Refuse total_pairs != M * 8.
    const bad_pairs = op_contract.Facts(CoopStage1Hint4lArg).init(.{
        .xq = makeFacts(&.{ dom.min_m, K_DIM }, .int8, 1, 0),
        .w_gu_pack = makeFacts(&.{ 256, 2 * INTER_DIM, K_DIM / 2 }, .uint8, 2, 0),
        .ms_gu = makeFacts(&.{ 256, 2 * INTER_DIM, S1_KG }, .uint64, 3, 0),
        .xs = makeFacts(&.{ S1_KG, dom.min_m }, .float32, 4, 0),
        .ws_gu = makeFacts(&.{ 256, 2 * INTER_DIM, S1_KG }, .float32, 5, 0),
        .tiles = makeFacts(&.{ 64, 4 }, .uint32, 6, 0),
        .tcount = makeFacts(&.{1}, .uint32, 7, 0),
        .rmap = makeFacts(&.{dom.min_m * TOPK + 1}, .uint32, 8, 0),
        .act_sw = makeFacts(&.{ dom.min_m * TOPK + 1, INTER_DIM }, .bfloat16, 9, 0),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&COOP_STAGE1_HINT4L_CONTRACT, .metal, &bad_pairs, .hint4l));

    const bad_e = op_contract.Facts(CoopStage1Hint4lArg).init(.{
        .xq = makeFacts(&.{ dom.min_m, K_DIM }, .int8, 1, 0),
        .w_gu_pack = makeFacts(&.{ dom.max_e + 1, 2 * INTER_DIM, K_DIM / 2 }, .uint8, 2, 0),
        .ms_gu = makeFacts(&.{ dom.max_e + 1, 2 * INTER_DIM, S1_KG }, .uint64, 3, 0),
        .xs = makeFacts(&.{ S1_KG, dom.min_m }, .float32, 4, 0),
        .ws_gu = makeFacts(&.{ dom.max_e + 1, 2 * INTER_DIM, S1_KG }, .float32, 5, 0),
        .tiles = makeFacts(&.{ 64, 4 }, .uint32, 6, 0),
        .tcount = makeFacts(&.{1}, .uint32, 7, 0),
        .rmap = makeFacts(&.{dom.min_m * TOPK}, .uint32, 8, 0),
        .act_sw = makeFacts(&.{ dom.min_m * TOPK, INTER_DIM }, .bfloat16, 9, 0),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&COOP_STAGE1_HINT4L_CONTRACT, .metal, &bad_e, .hint4l));

    // Refuse misaligned operands (`xq` 16B, `w_gu_pack` 16B, `ms_gu` 8B, `ws_gu` 4B, `tiles` 16B, `act_sw` 16B).
    for ([_]struct { xq_off: usize, wp_off: usize, ms_off: usize, ws_off: usize, tl_off: usize, out_off: usize }{
        .{ .xq_off = 4, .wp_off = 0, .ms_off = 0, .ws_off = 0, .tl_off = 0, .out_off = 0 },
        .{ .xq_off = 0, .wp_off = 8, .ms_off = 0, .ws_off = 0, .tl_off = 0, .out_off = 0 },
        .{ .xq_off = 0, .wp_off = 0, .ms_off = 4, .ws_off = 0, .tl_off = 0, .out_off = 0 },
        .{ .xq_off = 0, .wp_off = 0, .ms_off = 0, .ws_off = 2, .tl_off = 0, .out_off = 0 },
        .{ .xq_off = 0, .wp_off = 0, .ms_off = 0, .ws_off = 0, .tl_off = 4, .out_off = 0 },
        .{ .xq_off = 0, .wp_off = 0, .ms_off = 0, .ws_off = 0, .tl_off = 0, .out_off = 8 },
    }) |al| {
        const bad_al = op_contract.Facts(CoopStage1Hint4lArg).init(.{
            .xq = makeFacts(&.{ dom.min_m, K_DIM }, .int8, 1, al.xq_off),
            .w_gu_pack = makeFacts(&.{ 2, 2 * INTER_DIM, K_DIM / 2 }, .uint8, 2, al.wp_off),
            .ms_gu = makeFacts(&.{ 2, 2 * INTER_DIM, S1_KG }, .uint64, 3, al.ms_off),
            .xs = makeFacts(&.{ S1_KG, dom.min_m }, .float32, 4, 0),
            .ws_gu = makeFacts(&.{ 2, 2 * INTER_DIM, S1_KG }, .float32, 5, al.ws_off),
            .tiles = makeFacts(&.{ 64, 4 }, .uint32, 6, al.tl_off),
            .tcount = makeFacts(&.{1}, .uint32, 7, 0),
            .rmap = makeFacts(&.{dom.min_m * TOPK}, .uint32, 8, 0),
            .act_sw = makeFacts(&.{ dom.min_m * TOPK, INTER_DIM }, .bfloat16, 9, al.out_off),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&COOP_STAGE1_HINT4L_CONTRACT, .metal, &bad_al, .hint4l));
    }

    // Refuse 8-byte misaligned `ms_gu` (16B) and 2-byte misaligned `ws_gu` (4B) under `.hint4v2_s16d16`.
    {
        const ok_s16_al = op_contract.Facts(CoopStage1Hint4lArg).init(.{
            .xq = makeFacts(&.{ dom.min_m, K_DIM }, .int8, 1, 0),
            .w_gu_pack = makeFacts(&.{ 2, 2 * INTER_DIM, K_DIM / 2 }, .uint8, 2, 0),
            .ms_gu = makeFacts(&.{ 2, 2 * INTER_DIM, K_DIM / 16 }, .uint8, 3, 0),
            .xs = makeFacts(&.{ S1_KG, dom.min_m }, .float32, 4, 0),
            .ws_gu = makeFacts(&.{ 2, 2 * INTER_DIM, S1_KG }, .float32, 5, 0),
            .tiles = makeFacts(&.{ 64, 4 }, .uint32, 6, 0),
            .tcount = makeFacts(&.{1}, .uint32, 7, 0),
            .rmap = makeFacts(&.{dom.min_m * TOPK}, .uint32, 8, 0),
            .act_sw = makeFacts(&.{ dom.min_m * TOPK, INTER_DIM }, .bfloat16, 9, 0),
        });
        _ = try op_contract.validate(&COOP_STAGE1_HINT4L_CONTRACT, .metal, &ok_s16_al, .hint4v2_s16d16);
        var bad_s16_ms = ok_s16_al;
        bad_s16_ms.set(.ms_gu, makeFacts(&.{ 2, 2 * INTER_DIM, K_DIM / 16 }, .uint8, 3, 8));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&COOP_STAGE1_HINT4L_CONTRACT, .metal, &bad_s16_ms, .hint4v2_s16d16));
        var bad_s16_ws = ok_s16_al;
        bad_s16_ws.set(.ws_gu, makeFacts(&.{ 2, 2 * INTER_DIM, S1_KG }, .float32, 5, 2));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&COOP_STAGE1_HINT4L_CONTRACT, .metal, &bad_s16_ws, .hint4v2_s16d16));

        // Served HINT2v2, HINT3v2, HINT5v2 & HINT6v2 prompt widths accept exact `K*B/8` width and refuse wrong
        // width and misaligned `w_gu_pack`/`ms_gu` (including HINT2's 4 B `ms_gu` accept / 2 B `ms_gu` refuse)
        // on both KO32 and KO64 contracts.
        for ([_]HintPromptFormat{ .hint2v2_g8m5, .hint3v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 }) |fmt| {
            try hint4l_moe_hybrid.requireServedPromptFormatDispatch(fmt);
            const wb: usize = fmt.weightBytesPerRow(K_DIM);
            const mb: usize = fmt.msLastDim(K_DIM);
            const bad_ms_al: usize = fmt.facts().ms_align_bytes / 2;
            var ok_w = ok_s16_al;
            ok_w.set(.w_gu_pack, makeFacts(&.{ 2, 2 * INTER_DIM, wb }, .uint8, 2, 0));
            ok_w.set(.ms_gu, makeFacts(&.{ 2, 2 * INTER_DIM, mb }, .uint8, 3, 0));
            _ = try op_contract.validate(&COOP_STAGE1_HINT4L_KO32_CONTRACT, .metal, &ok_w, fmt);
            _ = try op_contract.validate(&COOP_STAGE1_HINT4L_KO64_CONTRACT, .metal, &ok_w, fmt);
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&COOP_STAGE1_HINT4L_KO32_CONTRACT, .metal, &ok_s16_al, fmt));
            var bad_w8 = ok_w;
            bad_w8.set(.w_gu_pack, makeFacts(&.{ 2, 2 * INTER_DIM, wb }, .uint8, 2, 8));
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&COOP_STAGE1_HINT4L_KO32_CONTRACT, .metal, &bad_w8, fmt));
            var bad_m = ok_w;
            bad_m.set(.ms_gu, makeFacts(&.{ 2, 2 * INTER_DIM, mb }, .uint8, 3, bad_ms_al));
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&COOP_STAGE1_HINT4L_KO32_CONTRACT, .metal, &bad_m, fmt));
            if (fmt == .hint2v2_g8m5) {
                var ok_m4 = ok_w;
                ok_m4.set(.ms_gu, makeFacts(&.{ 2, 2 * INTER_DIM, mb }, .uint8, 3, 4));
                _ = try op_contract.validate(&COOP_STAGE1_HINT4L_KO32_CONTRACT, .metal, &ok_m4, fmt);
                _ = try op_contract.validate(&COOP_STAGE1_HINT4L_KO64_CONTRACT, .metal, &ok_m4, fmt);
            }
        }
    }

    // Refuse wrong dtype (int8 instead of uint8 for w_gu_pack) and output aliasing.
    const bad_dt = op_contract.Facts(CoopStage1Hint4lArg).init(.{
        .xq = makeFacts(&.{ dom.min_m, K_DIM }, .int8, 1, 0),
        .w_gu_pack = makeFacts(&.{ 2, 2 * INTER_DIM, K_DIM / 2 }, .int8, 2, 0),
        .ms_gu = makeFacts(&.{ 2, 2 * INTER_DIM, S1_KG }, .uint64, 3, 0),
        .xs = makeFacts(&.{ S1_KG, dom.min_m }, .float32, 4, 0),
        .ws_gu = makeFacts(&.{ 2, 2 * INTER_DIM, S1_KG }, .float32, 5, 0),
        .tiles = makeFacts(&.{ 64, 4 }, .uint32, 6, 0),
        .tcount = makeFacts(&.{1}, .uint32, 7, 0),
        .rmap = makeFacts(&.{dom.min_m * TOPK}, .uint32, 8, 0),
        .act_sw = makeFacts(&.{ dom.min_m * TOPK, INTER_DIM }, .bfloat16, 9, 0),
    });
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&COOP_STAGE1_HINT4L_CONTRACT, .metal, &bad_dt, .hint4l));

    const bad_alias = op_contract.Facts(CoopStage1Hint4lArg).init(.{
        .xq = makeFacts(&.{ dom.min_m, K_DIM }, .int8, 1, 0),
        .w_gu_pack = makeFacts(&.{ 2, 2 * INTER_DIM, K_DIM / 2 }, .uint8, 2, 0),
        .ms_gu = makeFacts(&.{ 2, 2 * INTER_DIM, S1_KG }, .uint64, 3, 0),
        .xs = makeFacts(&.{ S1_KG, dom.min_m }, .float32, 4, 0),
        .ws_gu = makeFacts(&.{ 2, 2 * INTER_DIM, S1_KG }, .float32, 5, 0),
        .tiles = makeFacts(&.{ 64, 4 }, .uint32, 6, 0),
        .tcount = makeFacts(&.{1}, .uint32, 7, 0),
        .rmap = makeFacts(&.{dom.min_m * TOPK}, .uint32, 8, 0),
        .act_sw = makeFacts(&.{ dom.min_m * TOPK, INTER_DIM }, .bfloat16, 1, 0),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&COOP_STAGE1_HINT4L_CONTRACT, .metal, &bad_alias, .hint4l));
}

test "host: Coop Stage-2 DET5 HINT4L inline contract accepts min/max bounds for BM32 & BM64 and refuses one-past, alignment, dtype, aliasing" {
    for ([_]Stage2BmVariant{ .bm32, .bm64 }) |variant| {
        const dom = if (variant == .bm32) STAGE2_HINT4L_BM32_DOMAIN else STAGE2_HINT4L_BM64_DOMAIN;
        const m_h4l: Stage2Hint4Meta = .{ .variant = variant, .format = .hint4l };
        const m_s16: Stage2Hint4Meta = .{ .variant = variant, .format = .hint4v2_s16d16 };
        try std.testing.expectEqual(@as(u32, 512), dom.min_m);
        try std.testing.expectEqual(@as(u32, 7168), dom.max_m);
        try std.testing.expectEqual(graphs.STAGE2_HINT4L_MIN_M, dom.min_m);
        try std.testing.expectEqual(graphs.STAGE2_HINT4L_MAX_M, dom.max_m);
        for ([_]struct { m: u32, e: u32, tiles: u32 }{
            .{ .m = dom.min_m, .e = dom.min_e, .tiles = dom.min_max_tiles },
            .{ .m = 1004, .e = dom.max_e, .tiles = 512 },
            .{ .m = dom.max_m, .e = dom.max_e, .tiles = dom.max_max_tiles },
        }) |tc| {
            const tp: usize = @as(usize, tc.m) * TOPK;
            const f = op_contract.Facts(CoopStage2Det5Hint4lArg).init(.{
                .act_q = makeFacts(&.{ tp, INTER_DIM }, .int8, 1, 0),
                .w_dn_pack = makeFacts(&.{ tc.e, K_DIM, INTER_DIM / 2 }, .uint8, 2, 0),
                .ms_dn = makeFacts(&.{ tc.e, K_DIM, S2_KG }, .uint64, 3, 0),
                .act_s = makeFacts(&.{ S2_KG, tp }, .float32, 4, 0),
                .ws_dn = makeFacts(&.{ tc.e, K_DIM, S2_KG }, .float32, 5, 0),
                .tiles = makeFacts(&.{ tc.tiles, 4 }, .uint32, 6, 0),
                .tcount = makeFacts(&.{1}, .uint32, 7, 0),
                .order = makeFacts(&.{tp}, .uint32, 8, 0),
                .scores = makeFacts(&.{tp}, .bfloat16, 9, 0),
                .y = makeFacts(&.{ tc.m, K_DIM }, .int32, 10, 0),
                .ovf_idx = makeFacts(&.{S2_MAX_OVF}, .uint32, 11, 0),
                .ovf_val = makeFacts(&.{S2_MAX_OVF}, .int32, 12, 0),
                .ovf_cnt = makeFacts(&.{1}, .uint32, 13, 0),
            });
            const v = try op_contract.validate(&COOP_STAGE2_DET5_HINT4L_CONTRACT, .metal, &f, m_h4l);
            try std.testing.expectEqual(dom.sub_n, v.dims.sub_n);
            try std.testing.expectEqual(tc.m, v.dims.m_rows);
            try std.testing.expectError(error.InvalidDType, op_contract.validate(&COOP_STAGE2_DET5_HINT4L_CONTRACT, .metal, &f, m_s16));

            const f_m8 = op_contract.Facts(CoopStage2Det5Hint4lArg).init(.{
                .act_q = makeFacts(&.{ tp, INTER_DIM }, .int8, 1, 0),
                .w_dn_pack = makeFacts(&.{ tc.e, K_DIM, INTER_DIM / 2 }, .uint8, 2, 0),
                .ms_dn = makeFacts(&.{ tc.e, K_DIM, INTER_DIM / 16 }, .uint8, 3, 0),
                .act_s = makeFacts(&.{ S2_KG, tp }, .float32, 4, 0),
                .ws_dn = makeFacts(&.{ tc.e, K_DIM, S2_KG }, .float32, 5, 0),
                .tiles = makeFacts(&.{ tc.tiles, 4 }, .uint32, 6, 0),
                .tcount = makeFacts(&.{1}, .uint32, 7, 0),
                .order = makeFacts(&.{tp}, .uint32, 8, 0),
                .scores = makeFacts(&.{tp}, .bfloat16, 9, 0),
                .y = makeFacts(&.{ tc.m, K_DIM }, .int32, 10, 0),
                .ovf_idx = makeFacts(&.{S2_MAX_OVF}, .uint32, 11, 0),
                .ovf_val = makeFacts(&.{S2_MAX_OVF}, .int32, 12, 0),
                .ovf_cnt = makeFacts(&.{1}, .uint32, 13, 0),
            });
            _ = try op_contract.validate(&COOP_STAGE2_DET5_HINT4L_CONTRACT, .metal, &f_m8, m_s16);
            try std.testing.expectError(error.InvalidDType, op_contract.validate(&COOP_STAGE2_DET5_HINT4L_CONTRACT, .metal, &f_m8, m_h4l));
        }

        // Refuse M < min_m (511) and M > max_m (7169).
        for ([_]u32{ dom.min_m - 1, dom.max_m + 1 }) |bad_mv| {
            const tp: usize = @as(usize, bad_mv) * TOPK;
            const bad_m = op_contract.Facts(CoopStage2Det5Hint4lArg).init(.{
                .act_q = makeFacts(&.{ tp, INTER_DIM }, .int8, 1, 0),
                .w_dn_pack = makeFacts(&.{ 256, K_DIM, INTER_DIM / 2 }, .uint8, 2, 0),
                .ms_dn = makeFacts(&.{ 256, K_DIM, S2_KG }, .uint64, 3, 0),
                .act_s = makeFacts(&.{ S2_KG, tp }, .float32, 4, 0),
                .ws_dn = makeFacts(&.{ 256, K_DIM, S2_KG }, .float32, 5, 0),
                .tiles = makeFacts(&.{ 64, 4 }, .uint32, 6, 0),
                .tcount = makeFacts(&.{1}, .uint32, 7, 0),
                .order = makeFacts(&.{tp}, .uint32, 8, 0),
                .scores = makeFacts(&.{tp}, .bfloat16, 9, 0),
                .y = makeFacts(&.{ bad_mv, K_DIM }, .int32, 10, 0),
                .ovf_idx = makeFacts(&.{S2_MAX_OVF}, .uint32, 11, 0),
                .ovf_val = makeFacts(&.{S2_MAX_OVF}, .int32, 12, 0),
                .ovf_cnt = makeFacts(&.{1}, .uint32, 13, 0),
            });
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&COOP_STAGE2_DET5_HINT4L_CONTRACT, .metal, &bad_m, m_h4l));
        }

        // Refuse misaligned operands (`act_q` 16B, `w_dn_pack` 16B, `ms_dn` 8B, `ws_dn` 8B, `tiles` 16B).
        const tp: usize = @as(usize, dom.min_m) * TOPK;
        for ([_]struct { aq: usize, wp: usize, ms: usize, ws: usize, tl: usize }{
            .{ .aq = 8, .wp = 0, .ms = 0, .ws = 0, .tl = 0 },
            .{ .aq = 0, .wp = 8, .ms = 0, .ws = 0, .tl = 0 },
            .{ .aq = 0, .wp = 0, .ms = 4, .ws = 0, .tl = 0 },
            .{ .aq = 0, .wp = 0, .ms = 0, .ws = 4, .tl = 0 },
            .{ .aq = 0, .wp = 0, .ms = 0, .ws = 0, .tl = 4 },
        }) |al| {
            const bad_al = op_contract.Facts(CoopStage2Det5Hint4lArg).init(.{
                .act_q = makeFacts(&.{ tp, INTER_DIM }, .int8, 1, al.aq),
                .w_dn_pack = makeFacts(&.{ 2, K_DIM, INTER_DIM / 2 }, .uint8, 2, al.wp),
                .ms_dn = makeFacts(&.{ 2, K_DIM, S2_KG }, .uint64, 3, al.ms),
                .act_s = makeFacts(&.{ S2_KG, tp }, .float32, 4, 0),
                .ws_dn = makeFacts(&.{ 2, K_DIM, S2_KG }, .float32, 5, al.ws),
                .tiles = makeFacts(&.{ 64, 4 }, .uint32, 6, al.tl),
                .tcount = makeFacts(&.{1}, .uint32, 7, 0),
                .order = makeFacts(&.{tp}, .uint32, 8, 0),
                .scores = makeFacts(&.{tp}, .bfloat16, 9, 0),
                .y = makeFacts(&.{ dom.min_m, K_DIM }, .int32, 10, 0),
                .ovf_idx = makeFacts(&.{S2_MAX_OVF}, .uint32, 11, 0),
                .ovf_val = makeFacts(&.{S2_MAX_OVF}, .int32, 12, 0),
                .ovf_cnt = makeFacts(&.{1}, .uint32, 13, 0),
            });
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&COOP_STAGE2_DET5_HINT4L_CONTRACT, .metal, &bad_al, m_h4l));
        }

        // Refuse 8-byte misaligned `ms_dn` under `.hint4v2_s16d16` (16B vector load) while 0-aligned passes.
        {
            const ok_s16_al = op_contract.Facts(CoopStage2Det5Hint4lArg).init(.{
                .act_q = makeFacts(&.{ tp, INTER_DIM }, .int8, 1, 0),
                .w_dn_pack = makeFacts(&.{ 2, K_DIM, INTER_DIM / 2 }, .uint8, 2, 0),
                .ms_dn = makeFacts(&.{ 2, K_DIM, INTER_DIM / 16 }, .uint8, 3, 0),
                .act_s = makeFacts(&.{ S2_KG, tp }, .float32, 4, 0),
                .ws_dn = makeFacts(&.{ 2, K_DIM, S2_KG }, .float32, 5, 0),
                .tiles = makeFacts(&.{ 64, 4 }, .uint32, 6, 0),
                .tcount = makeFacts(&.{1}, .uint32, 7, 0),
                .order = makeFacts(&.{tp}, .uint32, 8, 0),
                .scores = makeFacts(&.{tp}, .bfloat16, 9, 0),
                .y = makeFacts(&.{ dom.min_m, K_DIM }, .int32, 10, 0),
                .ovf_idx = makeFacts(&.{S2_MAX_OVF}, .uint32, 11, 0),
                .ovf_val = makeFacts(&.{S2_MAX_OVF}, .int32, 12, 0),
                .ovf_cnt = makeFacts(&.{1}, .uint32, 13, 0),
            });
            _ = try op_contract.validate(&COOP_STAGE2_DET5_HINT4L_CONTRACT, .metal, &ok_s16_al, m_s16);
            var bad_s16_ms = ok_s16_al;
            bad_s16_ms.set(.ms_dn, makeFacts(&.{ 2, K_DIM, INTER_DIM / 16 }, .uint8, 3, 8));
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&COOP_STAGE2_DET5_HINT4L_CONTRACT, .metal, &bad_s16_ms, m_s16));

            // Served HINT2v2, HINT3v2, HINT5v2 & HINT6v2 prompt widths accept exact `K*B/8` width and refuse
            // wrong width and misaligned `w_dn_pack`/`ms_dn` (including HINT2's 4 B `ms_dn` accept / 2 B
            // `ms_dn` refuse) on the live `COOP_STAGE2_DET5_HINT4L_CONTRACT`.
            for ([_]HintPromptFormat{ .hint2v2_g8m5, .hint3v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 }) |fmt| {
                const m_fmt: Stage2Hint4Meta = .{ .variant = variant, .format = fmt };
                const wb: usize = fmt.weightBytesPerRow(INTER_DIM);
                const mb: usize = fmt.msLastDim(INTER_DIM);
                const bad_ms_al: usize = fmt.facts().ms_align_bytes / 2;
                var ok_w = ok_s16_al;
                ok_w.set(.w_dn_pack, makeFacts(&.{ 2, K_DIM, wb }, .uint8, 2, 0));
                ok_w.set(.ms_dn, makeFacts(&.{ 2, K_DIM, mb }, .uint8, 3, 0));
                _ = try op_contract.validate(&COOP_STAGE2_DET5_HINT4L_CONTRACT, .metal, &ok_w, m_fmt);
                try std.testing.expectError(error.InvalidShape, op_contract.validate(&COOP_STAGE2_DET5_HINT4L_CONTRACT, .metal, &ok_s16_al, m_fmt));
                var bad_w8 = ok_w;
                bad_w8.set(.w_dn_pack, makeFacts(&.{ 2, K_DIM, wb }, .uint8, 2, 8));
                try std.testing.expectError(error.InvalidShape, op_contract.validate(&COOP_STAGE2_DET5_HINT4L_CONTRACT, .metal, &bad_w8, m_fmt));
                var bad_m = ok_w;
                bad_m.set(.ms_dn, makeFacts(&.{ 2, K_DIM, mb }, .uint8, 3, bad_ms_al));
                try std.testing.expectError(error.InvalidShape, op_contract.validate(&COOP_STAGE2_DET5_HINT4L_CONTRACT, .metal, &bad_m, m_fmt));
                if (fmt == .hint2v2_g8m5) {
                    var ok_m4 = ok_w;
                    ok_m4.set(.ms_dn, makeFacts(&.{ 2, K_DIM, mb }, .uint8, 3, 4));
                    _ = try op_contract.validate(&COOP_STAGE2_DET5_HINT4L_CONTRACT, .metal, &ok_m4, m_fmt);
                }
            }
        }

        // Refuse wrong dtype (`int8` instead of `uint8` for `w_dn_pack`) and rw/ro aliasing (`y` == `act_q`).
        const bad_dt = op_contract.Facts(CoopStage2Det5Hint4lArg).init(.{
            .act_q = makeFacts(&.{ tp, INTER_DIM }, .int8, 1, 0),
            .w_dn_pack = makeFacts(&.{ 2, K_DIM, INTER_DIM / 2 }, .int8, 2, 0),
            .ms_dn = makeFacts(&.{ 2, K_DIM, S2_KG }, .uint64, 3, 0),
            .act_s = makeFacts(&.{ S2_KG, tp }, .float32, 4, 0),
            .ws_dn = makeFacts(&.{ 2, K_DIM, S2_KG }, .float32, 5, 0),
            .tiles = makeFacts(&.{ 64, 4 }, .uint32, 6, 0),
            .tcount = makeFacts(&.{1}, .uint32, 7, 0),
            .order = makeFacts(&.{tp}, .uint32, 8, 0),
            .scores = makeFacts(&.{tp}, .bfloat16, 9, 0),
            .y = makeFacts(&.{ dom.min_m, K_DIM }, .int32, 10, 0),
            .ovf_idx = makeFacts(&.{S2_MAX_OVF}, .uint32, 11, 0),
            .ovf_val = makeFacts(&.{S2_MAX_OVF}, .int32, 12, 0),
            .ovf_cnt = makeFacts(&.{1}, .uint32, 13, 0),
        });
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&COOP_STAGE2_DET5_HINT4L_CONTRACT, .metal, &bad_dt, m_h4l));

        const bad_alias = op_contract.Facts(CoopStage2Det5Hint4lArg).init(.{
            .act_q = makeFacts(&.{ tp, INTER_DIM }, .int8, 1, 0),
            .w_dn_pack = makeFacts(&.{ 2, K_DIM, INTER_DIM / 2 }, .uint8, 2, 0),
            .ms_dn = makeFacts(&.{ 2, K_DIM, S2_KG }, .uint64, 3, 0),
            .act_s = makeFacts(&.{ S2_KG, tp }, .float32, 4, 0),
            .ws_dn = makeFacts(&.{ 2, K_DIM, S2_KG }, .float32, 5, 0),
            .tiles = makeFacts(&.{ 64, 4 }, .uint32, 6, 0),
            .tcount = makeFacts(&.{1}, .uint32, 7, 0),
            .order = makeFacts(&.{tp}, .uint32, 8, 0),
            .scores = makeFacts(&.{tp}, .bfloat16, 9, 0),
            .y = makeFacts(&.{ dom.min_m, K_DIM }, .int32, 1, 0),
            .ovf_idx = makeFacts(&.{S2_MAX_OVF}, .uint32, 11, 0),
            .ovf_val = makeFacts(&.{S2_MAX_OVF}, .int32, 12, 0),
            .ovf_cnt = makeFacts(&.{1}, .uint32, 13, 0),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&COOP_STAGE2_DET5_HINT4L_CONTRACT, .metal, &bad_alias, m_h4l));
    }
}
