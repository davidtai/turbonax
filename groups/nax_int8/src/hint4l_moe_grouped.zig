// SPDX-License-Identifier: Apache-2.0
//! Fail-closed OpContract dispatchers & single-owner Domains for Grouped HINT4L-G16 MoE (`M >= 4`):
//!   - Stage-1 (`L9`, 19,000 calls): `nax_int8_hint4l_moe_grouped_gemv_fast_bf16`
//!     (`HINT4_MOE_MODE == 17`, `K=2048`, `N=1024`, `K_TOP=8`, `IS_STAGE1=1`, `APPLY_SCORE=0`, `TG=(32,8,1)`)
//!   - Stage-2 (`L10`, 19,000 calls): `nax_int8_hint4l_moe_s2_reuse2_bf16`
//!     (`HINT4_MOE_MODE == 17`, `H4_S2_REUSE=2`, `K=512`, `N=2048`, `K_TOP=8`, `IS_STAGE1=0`, `APPLY_SCORE=1`, `S2_ITERS=2`, `TG=(32,8,1)`)

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const graphs = @import("graphs.zig");
const dispatch = @import("dispatch.zig");
const fusion_gen = @import("turbonax_fusion_generated");

const op_contract = qs.op_contract;

pub const S1_K: u32 = graphs.H4_DECODE_S1_K; // 2048
pub const S1_N: u32 = graphs.H4_DECODE_S1_N; // 1024
pub const S1_TOPK: u32 = graphs.H4_DECODE_S1_TOPK; // 8
pub const S1_NB: u32 = S1_K / 256; // 8
pub const S1_SGS: u32 = 8;
pub const S1_N_BLOCKS: u32 = (S1_N + S1_SGS * 2 - 1) / (S1_SGS * 2); // 64

pub const S2_K: u32 = graphs.H4_DECODE_S2_INTER; // 512
pub const S2_N: u32 = graphs.H4_DECODE_S2_K_OUT; // 2048
pub const S2_TOPK: u32 = graphs.H4_DECODE_S2_TOPK; // 8
pub const S2_NB: u32 = S2_K / 256; // 2
pub const S2_SGS: u32 = 8;
pub const S2_ITERS: u32 = 2;
pub const S2_N_BLOCKS: u32 = (S2_N + S2_SGS * (2 * S2_ITERS) - 1) / (S2_SGS * (2 * S2_ITERS)); // 64

pub const GROUPED_MAX_M: u32 = 16; // covers M=4..16 (served recording has grouped rows at max_u=32..96)

pub const Hint4lGroupedS1Domain = struct {
    min_m: u32 = 4,
    max_m: u32 = GROUPED_MAX_M,
    k_dim: u32 = S1_K,
    n_dim: u32 = S1_N,
    topk: u32 = S1_TOPK,
    min_e: u32 = 1,
    max_e: u32 = graphs.SUPPORTED_EXPERTS, // 256
    x_align_bytes: usize = 16,
    w_align_bytes: usize = 16,
    ms_align_bytes: usize = 8,
};

pub const HINT4L_GROUPED_S1_DOMAIN: Hint4lGroupedS1Domain = .{};

pub const Hint4lGroupedS2Domain = struct {
    min_m: u32 = 4,
    max_m: u32 = GROUPED_MAX_M,
    k_dim: u32 = S2_K,
    n_dim: u32 = S2_N,
    topk: u32 = S2_TOPK,
    min_e: u32 = 1,
    max_e: u32 = graphs.SUPPORTED_EXPERTS, // 256
    x_align_bytes: usize = 16,
    w_align_bytes: usize = 16,
    ms_align_bytes: usize = 8,
};

pub const HINT4L_GROUPED_S2_DOMAIN: Hint4lGroupedS2Domain = .{};

pub const GROUPED_S1_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint4l_moe_grouped_gemv_fast_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint4l_moe_grouped_gemv_fast_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint4l_moe_grouped_gemv_fast_bf16_metal_math_mode,
};

pub const GROUPED_S2_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint4l_moe_s2_reuse2_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint4l_moe_s2_reuse2_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint4l_moe_s2_reuse2_bf16_metal_math_mode,
};

pub const GROUPED_S2_F32_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint4l_moe_s2_reuse2_f32_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint4l_moe_s2_reuse2_f32_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint4l_moe_s2_reuse2_f32_metal_math_mode,
};

fn bufSlot(comptime root: fusion.tree.Root, comptime name: []const u8) u32 {
    const abi = comptime blk: {
        @setEvalBranchQuota(200_000);
        break :blk fusion.params.deriveRootAbiLayout(root, .metal);
    };
    inline for (abi.buffers) |buf| {
        if (std.mem.eql(u8, buf.name, name)) return buf.index;
    }
    @compileError("missing buffer slot: " ++ name);
}

fn assertZeroParams(comptime root: fusion.tree.Root) void {
    const abi = comptime blk: {
        @setEvalBranchQuota(200_000);
        break :blk fusion.params.deriveRootAbiLayout(root, .metal);
    };
    if (abi.hasParamsBinding()) @compileError("expected zero scalar params on grouped HINT4L MoE graph");
}

fn roArg(comptime rank: op_contract.Rank, comptime dtypes: op_contract.DTypeSet) op_contract.ArgContract(dispatch.Route) {
    return .{
        .role = .buffer_ro,
        .required = true,
        .rank = rank,
        .dtypes = dtypes,
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    };
}

fn woArg(comptime rank: op_contract.Rank, comptime dtypes: op_contract.DTypeSet) op_contract.ArgContract(dispatch.Route) {
    return .{
        .role = .buffer_wo,
        .required = true,
        .rank = rank,
        .dtypes = dtypes,
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    };
}

const DT_BF16 = op_contract.DTypeSet.only(.bfloat16);
const DT_U8 = op_contract.DTypeSet.only(.uint8);
const DT_U32 = op_contract.DTypeSet.only(.uint32);
const DT_U64 = op_contract.DTypeSet.only(.uint64);
const DT_F32 = op_contract.DTypeSet.only(.float32);

// ── 1. Grouped Stage-1 (`L9`) ────────────────────────────────────────────────

pub const Hint4lGroupedS1Spec = struct {
    /// `[M, 2048]` bf16, 16B aligned.
    x_rot: qs.Tensor,
    /// `[E, 1024, 1024]` u8, 16B aligned.
    w: qs.Tensor,
    /// `[E, 1024, 8]` u64, 8B aligned.
    ms: qs.Tensor,
    /// `[E, 1024, 8]` f32.
    ws: qs.Tensor,
    /// `[max_u]` u32 (`max_u == min(M * 8, E)`).
    active_exp: qs.Tensor,
    /// `[max_u + 1]` u32.
    exp_off: qs.Tensor,
    /// `[1]` u32.
    num_active: qs.Tensor,
    /// `[M * 8]` u32.
    sorted_pair: qs.Tensor,
    /// `[M * 8, 1024]` bf16.
    y: qs.Tensor,
};

pub const Hint4lGroupedS1Arg = enum(u8) { x_rot, w, ms, ws, active_exp, exp_off, num_active, sorted_pair, y };

pub const Hint4lGroupedS1Dims = struct {
    m_tok: u32,
    e_cnt: u32,
    total_pairs: u32,
    max_u: u32,
};

fn validateHint4lGroupedS1Dims(
    facts: *const op_contract.Facts(Hint4lGroupedS1Arg),
    _: void,
) op_contract.Error!op_contract.Need(Hint4lGroupedS1Arg, Hint4lGroupedS1Dims) {
    const dom = HINT4L_GROUPED_S1_DOMAIN;
    const xf = facts.get(.x_rot) orelse return error.InvalidShape;
    const wf = facts.get(.w) orelse return error.InvalidShape;
    const msf = facts.get(.ms) orelse return error.InvalidShape;
    const wsf = facts.get(.ws) orelse return error.InvalidShape;
    const aef = facts.get(.active_exp) orelse return error.InvalidShape;
    const eof = facts.get(.exp_off) orelse return error.InvalidShape;
    const naf = facts.get(.num_active) orelse return error.InvalidShape;
    const spf = facts.get(.sorted_pair) orelse return error.InvalidShape;
    const yf = facts.get(.y) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    if (m < dom.min_m or m > dom.max_m) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(xf.shape[1]) != dom.k_dim) return error.InvalidShape;

    const e_cnt = try op_contract.checkedPosDimU32(wf.shape[0]);
    if (e_cnt < dom.min_e or e_cnt > dom.max_e) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(wf.shape[1]) != dom.n_dim or
        try op_contract.checkedPosDimU32(wf.shape[2]) != dom.k_dim / 2)
        return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(msf.shape[0]) != e_cnt or
        try op_contract.checkedPosDimU32(msf.shape[1]) != dom.n_dim or
        try op_contract.checkedPosDimU32(msf.shape[2]) != S1_NB)
        return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(wsf.shape[0]) != e_cnt or
        try op_contract.checkedPosDimU32(wsf.shape[1]) != dom.n_dim or
        try op_contract.checkedPosDimU32(wsf.shape[2]) != S1_NB)
        return error.InvalidShape;

    const total_pairs: u32 = m * dom.topk;
    const max_u: u32 = @min(total_pairs, e_cnt);
    if (try op_contract.checkedPosDimU32(aef.shape[0]) != max_u) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(eof.shape[0]) != max_u + 1) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(naf.shape[0]) != 1) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(spf.shape[0]) != total_pairs) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(yf.shape[0]) != total_pairs or
        try op_contract.checkedPosDimU32(yf.shape[1]) != dom.n_dim)
        return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(xf, dom.x_align_bytes)) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(wf, dom.w_align_bytes)) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(msf, dom.ms_align_bytes)) return error.InvalidShape;

    return .{
        .dims = .{ .m_tok = m, .e_cnt = e_cnt, .total_pairs = total_pairs, .max_u = max_u },
        .elems = .init(.{
            .x_rot = @as(u64, m) * dom.k_dim,
            .w = @as(u64, e_cnt) * dom.n_dim * (dom.k_dim / 2),
            .ms = @as(u64, e_cnt) * dom.n_dim * S1_NB,
            .ws = @as(u64, e_cnt) * dom.n_dim * S1_NB,
            .active_exp = max_u,
            .exp_off = max_u + 1,
            .num_active = 1,
            .sorted_pair = total_pairs,
            .y = @as(u64, total_pairs) * dom.n_dim,
        }),
    };
}

pub const HINT4L_GROUPED_S1_CONTRACT: op_contract.OpContract(Hint4lGroupedS1Arg, dispatch.Route, void, Hint4lGroupedS1Dims) = .{
    .args = .init(.{
        .x_rot = roArg(op_contract.Rank.exact(2), DT_BF16),
        .w = roArg(op_contract.Rank.exact(3), DT_U8),
        .ms = roArg(op_contract.Rank.exact(3), DT_U64),
        .ws = roArg(op_contract.Rank.exact(3), DT_F32),
        .active_exp = roArg(op_contract.Rank.exact(1), DT_U32),
        .exp_off = roArg(op_contract.Rank.exact(1), DT_U32),
        .num_active = roArg(op_contract.Rank.exact(1), DT_U32),
        .sorted_pair = roArg(op_contract.Rank.exact(1), DT_U32),
        .y = woArg(op_contract.Rank.exact(2), DT_BF16),
    }),
    .kernels = .init(.{
        .metal = &.{GROUPED_S1_BUNDLE.fn_name_z},
    }),
    .dims = validateHint4lGroupedS1Dims,
};

pub fn encodeHint4lMoeGroupedS1WithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: Hint4lGroupedS1Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const facts: op_contract.Facts(Hint4lGroupedS1Arg) = .init(.{
        .x_rot = spec.x_rot.facts(),
        .w = spec.w.facts(),
        .ms = spec.ms.facts(),
        .ws = spec.ws.facts(),
        .active_exp = spec.active_exp.facts(),
        .exp_off = spec.exp_off.facts(),
        .num_active = spec.num_active.facts(),
        .sorted_pair = spec.sorted_pair.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&HINT4L_GROUPED_S1_CONTRACT, .metal, &facts, {});
    if (pso.kernel_id != op_contract.kernelId(GROUPED_S1_BUNDLE.fn_name_z)) return error.UnvalidatedDispatch;
    if (pso.simd_width != 32) return error.OccupancyFloorFailed;
    if (pso.max_tg_threads < 32 * S1_SGS) return error.OccupancyFloorFailed;

    const root = graphs.graph_nax_int8_hint4l_moe_grouped_gemv_fast_bf16.single;
    comptime assertZeroParams(root);

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x_rot, comptime bufSlot(root, "x_rot"));
    try enc.setTensorReadOnly(spec.w, comptime bufSlot(root, "w"));
    try enc.setTensorReadOnly(spec.ms, comptime bufSlot(root, "ms"));
    try enc.setTensorReadOnly(spec.ws, comptime bufSlot(root, "ws"));
    try enc.setTensorReadOnly(spec.active_exp, comptime bufSlot(root, "active_exp"));
    try enc.setTensorReadOnly(spec.exp_off, comptime bufSlot(root, "exp_off"));
    try enc.setTensorReadOnly(spec.num_active, comptime bufSlot(root, "num_active"));
    try enc.setTensorReadOnly(spec.sorted_pair, comptime bufSlot(root, "sorted_pair"));
    try enc.setTensor(spec.y, comptime bufSlot(root, "y"));

    const grid: [3]u32 = .{ 1, S1_N_BLOCKS, v.dims.max_u };
    const tg: [3]u32 = .{ 32, S1_SGS, 1 };
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = "nax_int8_hint4l_moe_grouped_gemv_fast_bf16",
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 0,
        },
    };
}

pub fn encodeHint4lMoeGroupedS1(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Hint4lGroupedS1Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const pso = try cache.getOrCompileBundle(dev, GROUPED_S1_BUNDLE);
    return encodeHint4lMoeGroupedS1WithPso(enc, pso, spec);
}

// ── 2. Grouped Stage-2 Reuse-2 (`L10`) ───────────────────────────────────────

pub const Hint4lGroupedS2Spec = struct {
    /// `[M * 8, 512]` bf16, 16B aligned.
    x_rot: qs.Tensor,
    /// `[E, 2048, 256]` u8, 16B aligned.
    w: qs.Tensor,
    /// `[E, 2048, 2]` u64, 8B aligned.
    ms: qs.Tensor,
    /// `[E, 2048, 2]` f32.
    ws: qs.Tensor,
    /// `[max_u]` u32 (`max_u == min(M * 8, E)`).
    active_exp: qs.Tensor,
    /// `[max_u + 1]` u32.
    exp_off: qs.Tensor,
    /// `[1]` u32.
    num_active: qs.Tensor,
    /// `[M * 8]` u32.
    sorted_pair: qs.Tensor,
    /// `[M * 8]` or `[M, 8]` bf16.
    scores: qs.Tensor,
    /// `[M * 8, 2048]` bf16.
    y: qs.Tensor,
};

pub const Hint4lGroupedS2Arg = enum(u8) { x_rot, w, ms, ws, active_exp, exp_off, num_active, sorted_pair, scores, y };

pub const Hint4lGroupedS2Dims = struct {
    m_tok: u32,
    e_cnt: u32,
    total_pairs: u32,
    max_u: u32,
};

fn validateHint4lGroupedS2Dims(
    facts: *const op_contract.Facts(Hint4lGroupedS2Arg),
    _: void,
) op_contract.Error!op_contract.Need(Hint4lGroupedS2Arg, Hint4lGroupedS2Dims) {
    const dom = HINT4L_GROUPED_S2_DOMAIN;
    const xf = facts.get(.x_rot) orelse return error.InvalidShape;
    const wf = facts.get(.w) orelse return error.InvalidShape;
    const msf = facts.get(.ms) orelse return error.InvalidShape;
    const wsf = facts.get(.ws) orelse return error.InvalidShape;
    const aef = facts.get(.active_exp) orelse return error.InvalidShape;
    const eof = facts.get(.exp_off) orelse return error.InvalidShape;
    const naf = facts.get(.num_active) orelse return error.InvalidShape;
    const spf = facts.get(.sorted_pair) orelse return error.InvalidShape;
    const scf = facts.get(.scores) orelse return error.InvalidShape;
    const yf = facts.get(.y) orelse return error.InvalidShape;

    const total_pairs = try op_contract.checkedPosDimU32(xf.shape[0]);
    if ((total_pairs % dom.topk) != 0) return error.InvalidShape;
    const m = total_pairs / dom.topk;
    if (m < dom.min_m or m > dom.max_m) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(xf.shape[1]) != dom.k_dim) return error.InvalidShape;

    const e_cnt = try op_contract.checkedPosDimU32(wf.shape[0]);
    if (e_cnt < dom.min_e or e_cnt > dom.max_e) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(wf.shape[1]) != dom.n_dim or
        try op_contract.checkedPosDimU32(wf.shape[2]) != dom.k_dim / 2)
        return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(msf.shape[0]) != e_cnt or
        try op_contract.checkedPosDimU32(msf.shape[1]) != dom.n_dim or
        try op_contract.checkedPosDimU32(msf.shape[2]) != S2_NB)
        return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(wsf.shape[0]) != e_cnt or
        try op_contract.checkedPosDimU32(wsf.shape[1]) != dom.n_dim or
        try op_contract.checkedPosDimU32(wsf.shape[2]) != S2_NB)
        return error.InvalidShape;

    const max_u: u32 = @min(total_pairs, e_cnt);
    if (try op_contract.checkedPosDimU32(aef.shape[0]) != max_u) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(eof.shape[0]) != max_u + 1) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(naf.shape[0]) != 1) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(spf.shape[0]) != total_pairs) return error.InvalidShape;
    if (scf.ndim == 1) {
        if (try op_contract.checkedPosDimU32(scf.shape[0]) != total_pairs) return error.InvalidShape;
    } else {
        if (try op_contract.checkedPosDimU32(scf.shape[0]) != m or
            try op_contract.checkedPosDimU32(scf.shape[1]) != dom.topk)
            return error.InvalidShape;
    }
    if (try op_contract.checkedPosDimU32(yf.shape[0]) != total_pairs or
        try op_contract.checkedPosDimU32(yf.shape[1]) != dom.n_dim)
        return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(xf, dom.x_align_bytes)) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(wf, dom.w_align_bytes)) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(msf, dom.ms_align_bytes)) return error.InvalidShape;

    return .{
        .dims = .{ .m_tok = m, .e_cnt = e_cnt, .total_pairs = total_pairs, .max_u = max_u },
        .elems = .init(.{
            .x_rot = @as(u64, total_pairs) * dom.k_dim,
            .w = @as(u64, e_cnt) * dom.n_dim * (dom.k_dim / 2),
            .ms = @as(u64, e_cnt) * dom.n_dim * S2_NB,
            .ws = @as(u64, e_cnt) * dom.n_dim * S2_NB,
            .active_exp = max_u,
            .exp_off = max_u + 1,
            .num_active = 1,
            .sorted_pair = total_pairs,
            .scores = total_pairs,
            .y = @as(u64, total_pairs) * dom.n_dim,
        }),
    };
}

pub const HINT4L_GROUPED_S2_CONTRACT: op_contract.OpContract(Hint4lGroupedS2Arg, dispatch.Route, void, Hint4lGroupedS2Dims) = .{
    .args = .init(.{
        .x_rot = roArg(op_contract.Rank.exact(2), DT_BF16),
        .w = roArg(op_contract.Rank.exact(3), DT_U8),
        .ms = roArg(op_contract.Rank.exact(3), DT_U64),
        .ws = roArg(op_contract.Rank.exact(3), DT_F32),
        .active_exp = roArg(op_contract.Rank.exact(1), DT_U32),
        .exp_off = roArg(op_contract.Rank.exact(1), DT_U32),
        .num_active = roArg(op_contract.Rank.exact(1), DT_U32),
        .sorted_pair = roArg(op_contract.Rank.exact(1), DT_U32),
        .scores = roArg(op_contract.Rank.range(1, 2), DT_BF16),
        .y = woArg(op_contract.Rank.exact(2), DT_BF16),
    }),
    .kernels = .init(.{
        .metal = &.{GROUPED_S2_BUNDLE.fn_name_z},
    }),
    .dims = validateHint4lGroupedS2Dims,
};

pub const HINT4L_GROUPED_S2_F32_CONTRACT: op_contract.OpContract(Hint4lGroupedS2Arg, dispatch.Route, void, Hint4lGroupedS2Dims) = .{
    .args = .init(.{
        .x_rot = roArg(op_contract.Rank.exact(2), DT_BF16),
        .w = roArg(op_contract.Rank.exact(3), DT_U8),
        .ms = roArg(op_contract.Rank.exact(3), DT_U64),
        .ws = roArg(op_contract.Rank.exact(3), DT_F32),
        .active_exp = roArg(op_contract.Rank.exact(1), DT_U32),
        .exp_off = roArg(op_contract.Rank.exact(1), DT_U32),
        .num_active = roArg(op_contract.Rank.exact(1), DT_U32),
        .sorted_pair = roArg(op_contract.Rank.exact(1), DT_U32),
        .scores = roArg(op_contract.Rank.range(1, 2), DT_BF16),
        .y = woArg(op_contract.Rank.exact(2), DT_F32),
    }),
    .kernels = .init(.{
        .metal = &.{GROUPED_S2_F32_BUNDLE.fn_name_z},
    }),
    .dims = validateHint4lGroupedS2Dims,
};

pub fn encodeHint4lMoeGroupedS2WithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: Hint4lGroupedS2Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const facts: op_contract.Facts(Hint4lGroupedS2Arg) = .init(.{
        .x_rot = spec.x_rot.facts(),
        .w = spec.w.facts(),
        .ms = spec.ms.facts(),
        .ws = spec.ws.facts(),
        .active_exp = spec.active_exp.facts(),
        .exp_off = spec.exp_off.facts(),
        .num_active = spec.num_active.facts(),
        .sorted_pair = spec.sorted_pair.facts(),
        .scores = spec.scores.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&HINT4L_GROUPED_S2_CONTRACT, .metal, &facts, {});
    if (pso.kernel_id != op_contract.kernelId(GROUPED_S2_BUNDLE.fn_name_z)) return error.UnvalidatedDispatch;
    if (pso.simd_width != 32) return error.OccupancyFloorFailed;
    if (pso.max_tg_threads < 32 * S2_SGS) return error.OccupancyFloorFailed;

    const root = graphs.graph_nax_int8_hint4l_moe_s2_reuse2_bf16.single;
    comptime assertZeroParams(root);

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x_rot, comptime bufSlot(root, "x_rot"));
    try enc.setTensorReadOnly(spec.w, comptime bufSlot(root, "w"));
    try enc.setTensorReadOnly(spec.ms, comptime bufSlot(root, "ms"));
    try enc.setTensorReadOnly(spec.ws, comptime bufSlot(root, "ws"));
    try enc.setTensorReadOnly(spec.active_exp, comptime bufSlot(root, "active_exp"));
    try enc.setTensorReadOnly(spec.exp_off, comptime bufSlot(root, "exp_off"));
    try enc.setTensorReadOnly(spec.num_active, comptime bufSlot(root, "num_active"));
    try enc.setTensorReadOnly(spec.sorted_pair, comptime bufSlot(root, "sorted_pair"));
    try enc.setTensorReadOnly(spec.scores, comptime bufSlot(root, "scores"));
    try enc.setTensor(spec.y, comptime bufSlot(root, "y"));

    const grid: [3]u32 = .{ 1, S2_N_BLOCKS, v.dims.max_u };
    const tg: [3]u32 = .{ 32, S2_SGS, 1 };
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = "nax_int8_hint4l_moe_s2_reuse2_bf16",
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 0,
        },
    };
}

pub fn encodeHint4lMoeGroupedS2F32WithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: Hint4lGroupedS2Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const facts: op_contract.Facts(Hint4lGroupedS2Arg) = .init(.{
        .x_rot = spec.x_rot.facts(),
        .w = spec.w.facts(),
        .ms = spec.ms.facts(),
        .ws = spec.ws.facts(),
        .active_exp = spec.active_exp.facts(),
        .exp_off = spec.exp_off.facts(),
        .num_active = spec.num_active.facts(),
        .sorted_pair = spec.sorted_pair.facts(),
        .scores = spec.scores.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&HINT4L_GROUPED_S2_F32_CONTRACT, .metal, &facts, {});
    if (pso.kernel_id != op_contract.kernelId(GROUPED_S2_F32_BUNDLE.fn_name_z)) return error.UnvalidatedDispatch;
    if (pso.simd_width != 32) return error.OccupancyFloorFailed;
    if (pso.max_tg_threads < 32 * S2_SGS) return error.OccupancyFloorFailed;

    const root = graphs.graph_nax_int8_hint4l_moe_s2_reuse2_f32.single;
    comptime assertZeroParams(root);

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x_rot, comptime bufSlot(root, "x_rot"));
    try enc.setTensorReadOnly(spec.w, comptime bufSlot(root, "w"));
    try enc.setTensorReadOnly(spec.ms, comptime bufSlot(root, "ms"));
    try enc.setTensorReadOnly(spec.ws, comptime bufSlot(root, "ws"));
    try enc.setTensorReadOnly(spec.active_exp, comptime bufSlot(root, "active_exp"));
    try enc.setTensorReadOnly(spec.exp_off, comptime bufSlot(root, "exp_off"));
    try enc.setTensorReadOnly(spec.num_active, comptime bufSlot(root, "num_active"));
    try enc.setTensorReadOnly(spec.sorted_pair, comptime bufSlot(root, "sorted_pair"));
    try enc.setTensorReadOnly(spec.scores, comptime bufSlot(root, "scores"));
    try enc.setTensor(spec.y, comptime bufSlot(root, "y"));

    const grid: [3]u32 = .{ 1, S2_N_BLOCKS, v.dims.max_u };
    const tg: [3]u32 = .{ 32, S2_SGS, 1 };
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = "nax_int8_hint4l_moe_s2_reuse2_f32",
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 0,
        },
    };
}

pub fn encodeHint4lMoeGroupedS2(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Hint4lGroupedS2Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const pso = try cache.getOrCompileBundle(dev, GROUPED_S2_BUNDLE);
    return encodeHint4lMoeGroupedS2WithPso(enc, pso, spec);
}

pub fn encodeHint4lMoeGroupedS2F32(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Hint4lGroupedS2Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const pso = try cache.getOrCompileBundle(dev, GROUPED_S2_F32_BUNDLE);
    return encodeHint4lMoeGroupedS2F32WithPso(enc, pso, spec);
}

fn fakeFacts(shape: []const i32, dtype: op_contract.DType, buf_id: usize, byte_offset: usize) op_contract.ArgFacts {
    var dims_buf: [8]usize = undefined;
    for (shape, 0..) |d, i| dims_buf[i] = @intCast(d);
    var f = dispatch.makeFakeFacts(dims_buf[0..shape.len], dtype, buf_id);
    f.byte_offset = byte_offset;
    return f;
}

test "nax_int8/hint4l_moe_grouped: S1 (L9) and S2 (L10) contracts, boundaries, alignment, and aliasing" {
    const mkS1 = struct {
        fn f(m: i32, e: i32) op_contract.Facts(Hint4lGroupedS1Arg) {
            const tp = m * @as(i32, S1_TOPK);
            const mu = @min(tp, e);
            return .init(.{
                .x_rot = fakeFacts(&.{ m, S1_K }, .bfloat16, 1, 0),
                .w = fakeFacts(&.{ e, S1_N, S1_K / 2 }, .uint8, 2, 0),
                .ms = fakeFacts(&.{ e, S1_N, S1_NB }, .uint64, 3, 0),
                .ws = fakeFacts(&.{ e, S1_N, S1_NB }, .float32, 4, 0),
                .active_exp = fakeFacts(&.{mu}, .uint32, 5, 0),
                .exp_off = fakeFacts(&.{mu + 1}, .uint32, 6, 0),
                .num_active = fakeFacts(&.{1}, .uint32, 7, 0),
                .sorted_pair = fakeFacts(&.{tp}, .uint32, 8, 0),
                .y = fakeFacts(&.{ tp, S1_N }, .bfloat16, 9, 0),
            });
        }
    }.f;

    for ([_]i32{ 4, 8, 12 }) |m| {
        const v = try op_contract.validate(&HINT4L_GROUPED_S1_CONTRACT, .metal, &mkS1(m, 256), {});
        try std.testing.expectEqual(@as(u32, @intCast(m)), v.dims.m_tok);
        try std.testing.expectEqual(@as(u32, @intCast(m * 8)), v.dims.max_u);
    }
    for ([_]i32{ 0, 1, 2, 3, GROUPED_MAX_M + 1 }) |bad_m| {
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_GROUPED_S1_CONTRACT, .metal, &mkS1(bad_m, 256), {}));
    }

    var bad_s1_align = mkS1(4, 256);
    bad_s1_align.set(.x_rot, fakeFacts(&.{ 4, S1_K }, .bfloat16, 1, 8));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_GROUPED_S1_CONTRACT, .metal, &bad_s1_align, {}));

    var bad_s1_alias = mkS1(4, 256);
    bad_s1_alias.set(.y, fakeFacts(&.{ 32, S1_N }, .bfloat16, 1, 0));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_GROUPED_S1_CONTRACT, .metal, &bad_s1_alias, {}));

    const mkS2 = struct {
        fn f(m: i32, e: i32) op_contract.Facts(Hint4lGroupedS2Arg) {
            const tp = m * @as(i32, S2_TOPK);
            const mu = @min(tp, e);
            return .init(.{
                .x_rot = fakeFacts(&.{ tp, S2_K }, .bfloat16, 1, 0),
                .w = fakeFacts(&.{ e, S2_N, S2_K / 2 }, .uint8, 2, 0),
                .ms = fakeFacts(&.{ e, S2_N, S2_NB }, .uint64, 3, 0),
                .ws = fakeFacts(&.{ e, S2_N, S2_NB }, .float32, 4, 0),
                .active_exp = fakeFacts(&.{mu}, .uint32, 5, 0),
                .exp_off = fakeFacts(&.{mu + 1}, .uint32, 6, 0),
                .num_active = fakeFacts(&.{1}, .uint32, 7, 0),
                .sorted_pair = fakeFacts(&.{tp}, .uint32, 8, 0),
                .scores = fakeFacts(&.{ m, S2_TOPK }, .bfloat16, 9, 0),
                .y = fakeFacts(&.{ tp, S2_N }, .bfloat16, 10, 0),
            });
        }
    }.f;

    for ([_]i32{ 4, 8, 12 }) |m| {
        const v = try op_contract.validate(&HINT4L_GROUPED_S2_CONTRACT, .metal, &mkS2(m, 256), {});
        try std.testing.expectEqual(@as(u32, @intCast(m)), v.dims.m_tok);
    }
    for ([_]i32{ 0, 1, 2, 3, GROUPED_MAX_M + 1 }) |bad_m| {
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_GROUPED_S2_CONTRACT, .metal, &mkS2(bad_m, 256), {}));
    }
    var bad_s2_alias = mkS2(4, 256);
    bad_s2_alias.set(.y, fakeFacts(&.{ 32, S2_N }, .bfloat16, 9, 0));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_GROUPED_S2_CONTRACT, .metal, &bad_s2_alias, {}));
}
