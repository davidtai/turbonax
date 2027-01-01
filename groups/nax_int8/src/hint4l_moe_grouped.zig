// SPDX-License-Identifier: Apache-2.0
//! Fail-closed OpContract dispatchers & single-owner Domains for Row-Order Grouped
//! HINT4L-G16 / HINT4v2 (hint4v2-g16-m8) BF16 MoE (`4 <= M <= 16`, `E == 256`):
//!   - Stage-1: `nax_int8_hint4l_moe_grouped_gemv_fast_bf16` /
//!              `nax_int8_hint4v2_s16d16_moe_grouped_gemv_fast_bf16`
//!     (`HINT4_MOE_MODE == 17`, `H4_COLD_OFFSET=0`, `H4_S1_OUT_SORTED=0`, `K=2048`, `N=1024`, `TG=(32,8,1)`)
//!   - Stage-2: `nax_int8_hint4l_moe_s2_reuse2_bf16` /
//!              `nax_int8_hint4v2_s16d16_moe_s2_reuse2_bf16`
//!     (`HINT4_MOE_MODE == 17`, `H4_COLD_OFFSET=0`, `H4_S2_REUSE=2`, `H4_S2_OUT_SORTED=0`,
//!      `H4_S2_SORTED_X=0`, `K=512`, `N=2048`, `S2_ITERS=2`, `TG=(32,8,1)`)
//!
//! ## Ordering contract (Quicksilver single-CommandBuffer encoder)
//!   1. Caller MUST issue `enc.memoryBarrierBuffers()` between `encodeMoeGroupSmallMDesc`
//!      (producer of `active_exp`, `exp_off`, `num_active`, `sorted_pair`) and Grouped S1.
//!   2. Grouped S1 writes `y1 [M * 8, 1024]` in **row order** (`pair_id = tok * 8 + k`);
//!      caller MUST issue `enc.memoryBarrierBuffers()` before `encodeSwigluRot`.
//!   3. Grouped S2 reads `act_rot [M * 8, 512]` and writes `y2 [M * 8, 2048]` in **row order**
//!      (`pair_id = tok * 8 + k`), so `encodeSumTopkShared` reduces directly without `inv_pair`
//!      after `enc.memoryBarrierBuffers()`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const graphs = @import("graphs.zig");
const dispatch = @import("dispatch.zig");
const moe_route_gate = @import("moe_route_gate.zig");
const sum_topk_shared = @import("sum_topk_shared.zig");
const hint4l_moe_hybrid = @import("hint4l_moe_hybrid.zig");
const fusion_gen = @import("turbonax_fusion_generated");

const op_contract = qs.op_contract;
pub const HintPromptFormat = hint4l_moe_hybrid.HintPromptFormat;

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

pub const GROUPED_MIN_M: u32 = 4;
pub const GROUPED_MAX_M: u32 = 16;

pub const Hint4lGroupedS1Domain = struct {
    min_m: u32 = GROUPED_MIN_M,
    max_m: u32 = GROUPED_MAX_M,
    k_dim: u32 = S1_K,
    n_dim: u32 = S1_N,
    topk: u32 = S1_TOPK,
    min_e: u32 = graphs.SUPPORTED_EXPERTS, // 256 (matches MoeGroupSmallMDesc E=256)
    max_e: u32 = graphs.SUPPORTED_EXPERTS, // 256
    x_align_bytes: usize = 16,
    w_align_bytes: usize = 16,
    ws_align_bytes: usize = 4,
};

pub const HINT4L_GROUPED_S1_DOMAIN: Hint4lGroupedS1Domain = .{};

pub const Hint4lGroupedS2Domain = struct {
    min_m: u32 = GROUPED_MIN_M,
    max_m: u32 = GROUPED_MAX_M,
    k_dim: u32 = S2_K,
    n_dim: u32 = S2_N,
    topk: u32 = S2_TOPK,
    min_e: u32 = graphs.SUPPORTED_EXPERTS, // 256 (matches MoeGroupSmallMDesc E=256)
    max_e: u32 = graphs.SUPPORTED_EXPERTS, // 256
    x_align_bytes: usize = 16,
    w_align_bytes: usize = 16,
    ws_align_bytes: usize = 4,
};

pub const HINT4L_GROUPED_S2_DOMAIN: Hint4lGroupedS2Domain = .{};

pub const GROUPED_S1_HINT4L_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint4l_moe_grouped_gemv_fast_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint4l_moe_grouped_gemv_fast_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint4l_moe_grouped_gemv_fast_bf16_metal_math_mode,
};

pub const GROUPED_S1_HINT4V2_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint4v2_s16d16_moe_grouped_gemv_fast_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint4v2_s16d16_moe_grouped_gemv_fast_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint4v2_s16d16_moe_grouped_gemv_fast_bf16_metal_math_mode,
};

pub const GROUPED_S2_HINT4L_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint4l_moe_s2_reuse2_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint4l_moe_s2_reuse2_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint4l_moe_s2_reuse2_bf16_metal_math_mode,
};

pub const GROUPED_S2_HINT4V2_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint4v2_s16d16_moe_s2_reuse2_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint4v2_s16d16_moe_s2_reuse2_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint4v2_s16d16_moe_s2_reuse2_bf16_metal_math_mode,
};

pub fn groupedS1Bundle(fmt: HintPromptFormat) op_contract.Error!qs.KernelBundle {
    return switch (fmt) {
        .hint4l => GROUPED_S1_HINT4L_BUNDLE,
        .hint4v2_s16d16 => GROUPED_S1_HINT4V2_BUNDLE,
        else => error.InvalidDType,
    };
}

pub fn groupedS2Bundle(fmt: HintPromptFormat) op_contract.Error!qs.KernelBundle {
    return switch (fmt) {
        .hint4l => GROUPED_S2_HINT4L_BUNDLE,
        .hint4v2_s16d16 => GROUPED_S2_HINT4V2_BUNDLE,
        else => error.InvalidDType,
    };
}

/// All 4 PSO bundles for the 4..16 row grouped BF16 MoE route:
/// `[0] = MoeGroupSmallMDesc`, `[1] = GroupedS1`, `[2] = GroupedS2`, `[3] = SumTopkSharedTg32`.
pub fn groupedRouteBundles(fmt: HintPromptFormat) op_contract.Error![4]qs.KernelBundle {
    return .{
        moe_route_gate.GROUP_SMALL_M_BUNDLE,
        try groupedS1Bundle(fmt),
        try groupedS2Bundle(fmt),
        sum_topk_shared.SUM_TOPK_TG32_BUNDLE,
    };
}

/// Prewarm all 4 PSOs of the row-order grouped BF16 MoE route at load time (`rt_jit == 0`).
pub fn prewarmGroupedRoute(dev: qs.Device, cache: *qs.PipelineCache, fmt: HintPromptFormat) dispatch.DispatchError!void {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    for (try groupedRouteBundles(fmt)) |bundle| {
        const pso = try cache.getOrCompileBundle(dev, bundle);
        if (pso.simd_width != 32) return error.OccupancyFloorFailed;
    }
}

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
    if (abi.hasParamsBinding()) @compileError("expected zero scalar params on grouped MoE graph");
}

fn graphNameFromBundle(bundle: qs.KernelBundle) []const u8 {
    const fn_name: []const u8 = bundle.fn_name_z;
    const prefix = "qs_fus__";
    return if (std.mem.startsWith(u8, fn_name, prefix)) fn_name[prefix.len..] else fn_name;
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
const DT_F32 = op_contract.DTypeSet.only(.float32);
const DT_U8_OR_U64 = op_contract.DTypeSet.fromSlice(&.{ .uint8, .uint64 });

// ── 1. Grouped Stage-1 (`HINT4_MOE_MODE == 17`, row-order output) ───────────

pub const Hint4lGroupedS1Spec = struct {
    /// `[M, 2048]` bf16, 16B aligned.
    x_rot: qs.Tensor,
    /// `[E, 1024, 1024]` u8, 16B aligned.
    w: qs.Tensor,
    /// `[E, 1024, 8]` u64 (8B aligned, `.hint4l`) or `[E, 1024, 128]` u8 (16B aligned, `.hint4v2_s16d16`).
    ms: qs.Tensor,
    /// `[E, 1024, 8]` f32, 4B aligned.
    ws: qs.Tensor,
    /// `[max_u]` u32 (`max_u == min(M * 8, E)`).
    active_exp: qs.Tensor,
    /// `[max_u + 1]` u32.
    exp_off: qs.Tensor,
    /// `[1]` u32.
    num_active: qs.Tensor,
    /// `[M * 8]` u32.
    sorted_pair: qs.Tensor,
    /// `[M * 8, 1024]` bf16 (written in row order `pair_id = tok * 8 + k`).
    y: qs.Tensor,
    format: HintPromptFormat = .hint4l,
};

pub const Hint4lGroupedS1Arg = enum(u8) { x_rot, w, ms, ws, active_exp, exp_off, num_active, sorted_pair, y };

pub const Hint4lGroupedDims = struct {
    m_tok: u32,
    e_cnt: u32,
    total_pairs: u32,
    max_u: u32,
};

fn validateHint4lGroupedS1Dims(
    facts: *const op_contract.Facts(Hint4lGroupedS1Arg),
    fmt: HintPromptFormat,
) op_contract.Error!op_contract.Need(Hint4lGroupedS1Arg, Hint4lGroupedDims) {
    if (fmt != .hint4l and fmt != .hint4v2_s16d16) return error.InvalidDType;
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

    const m_tok = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k_dim = try op_contract.checkedPosDimU32(xf.shape[1]);
    if (m_tok < dom.min_m or m_tok > dom.max_m or k_dim != dom.k_dim) return error.InvalidShape;

    const e_cnt = try op_contract.checkedPosDimU32(wf.shape[0]);
    if (e_cnt != graphs.SUPPORTED_EXPERTS) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(wf.shape[1]) != dom.n_dim) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(wf.shape[2]) != fmt.weightBytesPerRow(dom.k_dim)) return error.InvalidShape;

    const ms_expected_dt = fmt.facts().ms_dtype;
    if (msf.dtype != ms_expected_dt) return error.InvalidDType;
    const ms_last = fmt.msLastDim(dom.k_dim);
    if (try op_contract.checkedPosDimU32(msf.shape[0]) != e_cnt or
        try op_contract.checkedPosDimU32(msf.shape[1]) != dom.n_dim or
        try op_contract.checkedPosDimU32(msf.shape[2]) != ms_last)
    {
        return error.InvalidShape;
    }

    if (try op_contract.checkedPosDimU32(wsf.shape[0]) != e_cnt or
        try op_contract.checkedPosDimU32(wsf.shape[1]) != dom.n_dim or
        try op_contract.checkedPosDimU32(wsf.shape[2]) != S1_NB)
    {
        return error.InvalidShape;
    }

    const total_pairs = m_tok * dom.topk;
    if (total_pairs > graphs.ROUTE_SMALL_M_MAX_PAIRS) return error.InvalidShape;
    const max_u = @min(total_pairs, e_cnt);
    if (try op_contract.checkedPosDimU32(aef.shape[0]) != max_u) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(eof.shape[0]) != max_u + 1) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(naf.shape[0]) != 1) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(spf.shape[0]) != total_pairs) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(yf.shape[0]) != total_pairs or
        try op_contract.checkedPosDimU32(yf.shape[1]) != dom.n_dim)
    {
        return error.InvalidShape;
    }

    if (!op_contract.isByteOffsetAligned(xf, dom.x_align_bytes)) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(wf, fmt.wAlignBytes())) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(msf, fmt.msAlignBytes())) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(wsf, dom.ws_align_bytes)) return error.InvalidShape;
    if (fmt == .hint4v2_s16d16 and !op_contract.isByteOffsetAligned(yf, 4)) return error.InvalidShape;

    return .{
        .dims = .{ .m_tok = m_tok, .e_cnt = e_cnt, .total_pairs = total_pairs, .max_u = max_u },
        .elems = .init(.{
            .x_rot = try op_contract.checkedMulU64(m_tok, dom.k_dim),
            .w = try op_contract.checkedMulU64(try op_contract.checkedMulU64(e_cnt, dom.n_dim), fmt.weightBytesPerRow(dom.k_dim)),
            .ms = try op_contract.checkedMulU64(try op_contract.checkedMulU64(e_cnt, dom.n_dim), ms_last),
            .ws = try op_contract.checkedMulU64(try op_contract.checkedMulU64(e_cnt, dom.n_dim), S1_NB),
            .active_exp = max_u,
            .exp_off = max_u + 1,
            .num_active = 1,
            .sorted_pair = total_pairs,
            .y = try op_contract.checkedMulU64(total_pairs, dom.n_dim),
        }),
    };
}

pub const HINT4L_GROUPED_S1_CONTRACT: op_contract.OpContract(Hint4lGroupedS1Arg, dispatch.Route, HintPromptFormat, Hint4lGroupedDims) = .{
    .args = .init(.{
        .x_rot = roArg(op_contract.Rank.exact(2), DT_BF16),
        .w = roArg(op_contract.Rank.exact(3), DT_U8),
        .ms = roArg(op_contract.Rank.exact(3), DT_U8_OR_U64),
        .ws = roArg(op_contract.Rank.exact(3), DT_F32),
        .active_exp = roArg(op_contract.Rank.exact(1), DT_U32),
        .exp_off = roArg(op_contract.Rank.exact(1), DT_U32),
        .num_active = roArg(op_contract.Rank.exact(1), DT_U32),
        .sorted_pair = roArg(op_contract.Rank.exact(1), DT_U32),
        .y = woArg(op_contract.Rank.exact(2), DT_BF16),
    }),
    .kernels = .init(.{
        .metal = &.{
            GROUPED_S1_HINT4L_BUNDLE.fn_name_z,
            GROUPED_S1_HINT4V2_BUNDLE.fn_name_z,
        },
    }),
    .dims = validateHint4lGroupedS1Dims,
};

pub fn encodeHint4lMoeGroupedS1WithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: Hint4lGroupedS1Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const bundle = try groupedS1Bundle(spec.format);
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
    const v = try op_contract.validate(&HINT4L_GROUPED_S1_CONTRACT, .metal, &facts, spec.format);
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.UnvalidatedDispatch;
    if (pso.simd_width != 32) return error.OccupancyFloorFailed;
    if (pso.max_tg_threads < 32 * S1_SGS) return error.OccupancyFloorFailed;

    const root = graphs.graph_nax_int8_hint4l_moe_grouped_gemv_fast_bf16.single;
    comptime {
        assertZeroParams(root);
        const r_v2 = graphs.graph_nax_int8_hint4v2_s16d16_moe_grouped_gemv_fast_bf16.single;
        assertZeroParams(r_v2);
        for ([_][]const u8{ "x_rot", "w", "ms", "ws", "active_exp", "exp_off", "num_active", "sorted_pair", "y" }) |name| {
            if (bufSlot(root, name) != bufSlot(r_v2, name)) @compileError("grouped S1 ABI slot mismatch");
        }
    }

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
        .graph_name = graphNameFromBundle(bundle),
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
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, try groupedS1Bundle(spec.format));
    return encodeHint4lMoeGroupedS1WithPso(enc, pso, spec);
}

// ── 2. Grouped Stage-2 Reuse-2 (`HINT4_MOE_MODE == 17`, row-order I/O) ──────

pub const Hint4lGroupedS2Spec = struct {
    /// `[M * 8, 512]` bf16 (row order), 16B aligned.
    x_rot: qs.Tensor,
    /// `[E, 2048, 256]` u8, 16B aligned.
    w: qs.Tensor,
    /// `[E, 2048, 2]` u64 (8B aligned, `.hint4l`) or `[E, 2048, 32]` u8 (16B aligned, `.hint4v2_s16d16`).
    ms: qs.Tensor,
    /// `[E, 2048, 2]` f32, 4B aligned.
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
    /// `[M * 8, 2048]` bf16 (written in row order `pair_id = tok * 8 + k`).
    y: qs.Tensor,
    format: HintPromptFormat = .hint4l,
};

pub const Hint4lGroupedS2Arg = enum(u8) { x_rot, w, ms, ws, active_exp, exp_off, num_active, sorted_pair, scores, y };

fn validateHint4lGroupedS2Dims(
    facts: *const op_contract.Facts(Hint4lGroupedS2Arg),
    fmt: HintPromptFormat,
) op_contract.Error!op_contract.Need(Hint4lGroupedS2Arg, Hint4lGroupedDims) {
    if (fmt != .hint4l and fmt != .hint4v2_s16d16) return error.InvalidDType;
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
    const k_dim = try op_contract.checkedPosDimU32(xf.shape[1]);
    if (k_dim != dom.k_dim or (total_pairs % dom.topk) != 0) return error.InvalidShape;
    const m_tok = total_pairs / dom.topk;
    if (m_tok < dom.min_m or m_tok > dom.max_m) return error.InvalidShape;
    if (total_pairs > graphs.ROUTE_SMALL_M_MAX_PAIRS) return error.InvalidShape;

    const e_cnt = try op_contract.checkedPosDimU32(wf.shape[0]);
    if (e_cnt != graphs.SUPPORTED_EXPERTS) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(wf.shape[1]) != dom.n_dim) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(wf.shape[2]) != fmt.weightBytesPerRow(dom.k_dim)) return error.InvalidShape;

    const ms_expected_dt = fmt.facts().ms_dtype;
    if (msf.dtype != ms_expected_dt) return error.InvalidDType;
    const ms_last = fmt.msLastDim(dom.k_dim);
    if (try op_contract.checkedPosDimU32(msf.shape[0]) != e_cnt or
        try op_contract.checkedPosDimU32(msf.shape[1]) != dom.n_dim or
        try op_contract.checkedPosDimU32(msf.shape[2]) != ms_last)
    {
        return error.InvalidShape;
    }

    if (try op_contract.checkedPosDimU32(wsf.shape[0]) != e_cnt or
        try op_contract.checkedPosDimU32(wsf.shape[1]) != dom.n_dim or
        try op_contract.checkedPosDimU32(wsf.shape[2]) != S2_NB)
    {
        return error.InvalidShape;
    }

    const max_u = @min(total_pairs, e_cnt);
    if (try op_contract.checkedPosDimU32(aef.shape[0]) != max_u) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(eof.shape[0]) != max_u + 1) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(naf.shape[0]) != 1) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(spf.shape[0]) != total_pairs) return error.InvalidShape;

    if (scf.ndim == 1) {
        if (try op_contract.checkedPosDimU32(scf.shape[0]) != total_pairs) return error.InvalidShape;
    } else if (scf.ndim == 2) {
        if (try op_contract.checkedPosDimU32(scf.shape[0]) != m_tok or
            try op_contract.checkedPosDimU32(scf.shape[1]) != dom.topk)
        {
            return error.InvalidShape;
        }
    } else {
        return error.InvalidShape;
    }

    if (try op_contract.checkedPosDimU32(yf.shape[0]) != total_pairs or
        try op_contract.checkedPosDimU32(yf.shape[1]) != dom.n_dim)
    {
        return error.InvalidShape;
    }

    if (!op_contract.isByteOffsetAligned(xf, dom.x_align_bytes)) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(wf, fmt.wAlignBytes())) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(msf, fmt.msAlignBytes())) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(wsf, dom.ws_align_bytes)) return error.InvalidShape;
    if (fmt == .hint4v2_s16d16 and !op_contract.isByteOffsetAligned(yf, 4)) return error.InvalidShape;

    return .{
        .dims = .{ .m_tok = m_tok, .e_cnt = e_cnt, .total_pairs = total_pairs, .max_u = max_u },
        .elems = .init(.{
            .x_rot = try op_contract.checkedMulU64(total_pairs, dom.k_dim),
            .w = try op_contract.checkedMulU64(try op_contract.checkedMulU64(e_cnt, dom.n_dim), fmt.weightBytesPerRow(dom.k_dim)),
            .ms = try op_contract.checkedMulU64(try op_contract.checkedMulU64(e_cnt, dom.n_dim), ms_last),
            .ws = try op_contract.checkedMulU64(try op_contract.checkedMulU64(e_cnt, dom.n_dim), S2_NB),
            .active_exp = max_u,
            .exp_off = max_u + 1,
            .num_active = 1,
            .sorted_pair = total_pairs,
            .scores = total_pairs,
            .y = try op_contract.checkedMulU64(total_pairs, dom.n_dim),
        }),
    };
}

pub const HINT4L_GROUPED_S2_CONTRACT: op_contract.OpContract(Hint4lGroupedS2Arg, dispatch.Route, HintPromptFormat, Hint4lGroupedDims) = .{
    .args = .init(.{
        .x_rot = roArg(op_contract.Rank.exact(2), DT_BF16),
        .w = roArg(op_contract.Rank.exact(3), DT_U8),
        .ms = roArg(op_contract.Rank.exact(3), DT_U8_OR_U64),
        .ws = roArg(op_contract.Rank.exact(3), DT_F32),
        .active_exp = roArg(op_contract.Rank.exact(1), DT_U32),
        .exp_off = roArg(op_contract.Rank.exact(1), DT_U32),
        .num_active = roArg(op_contract.Rank.exact(1), DT_U32),
        .sorted_pair = roArg(op_contract.Rank.exact(1), DT_U32),
        .scores = roArg(op_contract.Rank.range(1, 2), DT_BF16),
        .y = woArg(op_contract.Rank.exact(2), DT_BF16),
    }),
    .kernels = .init(.{
        .metal = &.{
            GROUPED_S2_HINT4L_BUNDLE.fn_name_z,
            GROUPED_S2_HINT4V2_BUNDLE.fn_name_z,
        },
    }),
    .dims = validateHint4lGroupedS2Dims,
};

pub fn encodeHint4lMoeGroupedS2WithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: Hint4lGroupedS2Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const bundle = try groupedS2Bundle(spec.format);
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
    const v = try op_contract.validate(&HINT4L_GROUPED_S2_CONTRACT, .metal, &facts, spec.format);
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.UnvalidatedDispatch;
    if (pso.simd_width != 32) return error.OccupancyFloorFailed;
    if (pso.max_tg_threads < 32 * S2_SGS) return error.OccupancyFloorFailed;

    const root = graphs.graph_nax_int8_hint4l_moe_s2_reuse2_bf16.single;
    comptime {
        assertZeroParams(root);
        const r_v2 = graphs.graph_nax_int8_hint4v2_s16d16_moe_s2_reuse2_bf16.single;
        assertZeroParams(r_v2);
        for ([_][]const u8{ "x_rot", "w", "ms", "ws", "active_exp", "exp_off", "num_active", "sorted_pair", "scores", "y" }) |name| {
            if (bufSlot(root, name) != bufSlot(r_v2, name)) @compileError("grouped S2 ABI slot mismatch");
        }
    }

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
        .graph_name = graphNameFromBundle(bundle),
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
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, try groupedS2Bundle(spec.format));
    return encodeHint4lMoeGroupedS2WithPso(enc, pso, spec);
}

// ── Host Fail-Closed Contract Tests (0 GPU calls) ───────────────────────────

fn fakeFacts(id: usize, dims: []const usize, dt: op_contract.DType) op_contract.ArgFacts {
    return dispatch.makeFakeFacts(dims, dt, id);
}

test "hint4l_moe_grouped: comptime ABI slots, format bundles, and fail-closed contracts" {
    const s1_h4 = graphs.graph_nax_int8_hint4l_moe_grouped_gemv_fast_bf16.single;
    const s1_v2 = graphs.graph_nax_int8_hint4v2_s16d16_moe_grouped_gemv_fast_bf16.single;
    const s2_h4 = graphs.graph_nax_int8_hint4l_moe_s2_reuse2_bf16.single;
    const s2_v2 = graphs.graph_nax_int8_hint4v2_s16d16_moe_s2_reuse2_bf16.single;
    comptime {
        assertZeroParams(s1_h4);
        assertZeroParams(s1_v2);
        assertZeroParams(s2_h4);
        assertZeroParams(s2_v2);
    }
    try std.testing.expectEqual(@as(u32, 0), comptime bufSlot(s1_v2, "x_rot"));
    try std.testing.expectEqual(@as(u32, 8), comptime bufSlot(s1_v2, "y"));
    try std.testing.expectEqual(@as(u32, 0), comptime bufSlot(s2_v2, "x_rot"));
    try std.testing.expectEqual(@as(u32, 8), comptime bufSlot(s2_v2, "scores"));
    try std.testing.expectEqual(@as(u32, 9), comptime bufSlot(s2_v2, "y"));

    // Format bundles accept only .hint4l and .hint4v2_s16d16.
    const rb_h4 = try groupedRouteBundles(.hint4l);
    const rb_v2 = try groupedRouteBundles(.hint4v2_s16d16);
    try std.testing.expectEqualStrings(GROUPED_S1_HINT4L_BUNDLE.fn_name_z, rb_h4[1].fn_name_z);
    try std.testing.expectEqualStrings(GROUPED_S1_HINT4V2_BUNDLE.fn_name_z, rb_v2[1].fn_name_z);
    try std.testing.expectEqualStrings(GROUPED_S2_HINT4L_BUNDLE.fn_name_z, rb_h4[2].fn_name_z);
    try std.testing.expectEqualStrings(GROUPED_S2_HINT4V2_BUNDLE.fn_name_z, rb_v2[2].fn_name_z);
    try std.testing.expectError(error.InvalidDType, groupedRouteBundles(.hint2v2_g8m5));
    try std.testing.expectError(error.InvalidDType, groupedRouteBundles(.hint3v2_s16d16));
    try std.testing.expectError(error.InvalidDType, groupedRouteBundles(.hint5v2_s16d16));
    try std.testing.expectError(error.InvalidDType, groupedRouteBundles(.hint6v2_s16d16));

    // Valid M=4 and M=15 and M=16 for HINT4v2 S1 & S2.
    for ([_]usize{ 4, 8, 15, 16 }) |m| {
        const p = m * S1_TOPK;
        const max_u = @min(p, 256);
        const s1_ok: op_contract.Facts(Hint4lGroupedS1Arg) = .init(.{
            .x_rot = fakeFacts(1, &.{ m, S1_K }, .bfloat16),
            .w = fakeFacts(2, &.{ 256, S1_N, S1_K / 2 }, .uint8),
            .ms = fakeFacts(3, &.{ 256, S1_N, S1_K / 16 }, .uint8),
            .ws = fakeFacts(4, &.{ 256, S1_N, S1_NB }, .float32),
            .active_exp = fakeFacts(5, &.{max_u}, .uint32),
            .exp_off = fakeFacts(6, &.{max_u + 1}, .uint32),
            .num_active = fakeFacts(7, &.{1}, .uint32),
            .sorted_pair = fakeFacts(8, &.{p}, .uint32),
            .y = fakeFacts(9, &.{ p, S1_N }, .bfloat16),
        });
        const v1 = try op_contract.validate(&HINT4L_GROUPED_S1_CONTRACT, .metal, &s1_ok, .hint4v2_s16d16);
        try std.testing.expectEqual(@as(u32, @intCast(m)), v1.dims.m_tok);

        const s2_ok: op_contract.Facts(Hint4lGroupedS2Arg) = .init(.{
            .x_rot = fakeFacts(11, &.{ p, S2_K }, .bfloat16),
            .w = fakeFacts(12, &.{ 256, S2_N, S2_K / 2 }, .uint8),
            .ms = fakeFacts(13, &.{ 256, S2_N, S2_K / 16 }, .uint8),
            .ws = fakeFacts(14, &.{ 256, S2_N, S2_NB }, .float32),
            .active_exp = fakeFacts(15, &.{max_u}, .uint32),
            .exp_off = fakeFacts(16, &.{max_u + 1}, .uint32),
            .num_active = fakeFacts(17, &.{1}, .uint32),
            .sorted_pair = fakeFacts(18, &.{p}, .uint32),
            .scores = fakeFacts(19, &.{p}, .bfloat16),
            .y = fakeFacts(20, &.{ p, S2_N }, .bfloat16),
        });
        const v2 = try op_contract.validate(&HINT4L_GROUPED_S2_CONTRACT, .metal, &s2_ok, .hint4v2_s16d16);
        try std.testing.expectEqual(@as(u32, @intCast(m)), v2.dims.m_tok);
    }

    // Fail-closed: M=3 (below min_m=4), M=17 (above max_m=16), wrong ms dtype, misaligned ms (<16B for HINT4v2).
    for ([_]usize{ 3, 17 }) |bad_m| {
        const p = bad_m * S1_TOPK;
        const max_u = @min(p, 256);
        const f: op_contract.Facts(Hint4lGroupedS1Arg) = .init(.{
            .x_rot = fakeFacts(1, &.{ bad_m, S1_K }, .bfloat16),
            .w = fakeFacts(2, &.{ 256, S1_N, S1_K / 2 }, .uint8),
            .ms = fakeFacts(3, &.{ 256, S1_N, S1_K / 16 }, .uint8),
            .ws = fakeFacts(4, &.{ 256, S1_N, S1_NB }, .float32),
            .active_exp = fakeFacts(5, &.{max_u}, .uint32),
            .exp_off = fakeFacts(6, &.{max_u + 1}, .uint32),
            .num_active = fakeFacts(7, &.{1}, .uint32),
            .sorted_pair = fakeFacts(8, &.{p}, .uint32),
            .y = fakeFacts(9, &.{ p, S1_N }, .bfloat16),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_GROUPED_S1_CONTRACT, .metal, &f, .hint4v2_s16d16));
    }
    {
        var ms_unaligned = fakeFacts(3, &.{ 256, S1_N, S1_K / 16 }, .uint8);
        ms_unaligned.byte_offset = 8;
        const f_align: op_contract.Facts(Hint4lGroupedS1Arg) = .init(.{
            .x_rot = fakeFacts(1, &.{ 4, S1_K }, .bfloat16),
            .w = fakeFacts(2, &.{ 256, S1_N, S1_K / 2 }, .uint8),
            .ms = ms_unaligned,
            .ws = fakeFacts(4, &.{ 256, S1_N, S1_NB }, .float32),
            .active_exp = fakeFacts(5, &.{32}, .uint32),
            .exp_off = fakeFacts(6, &.{33}, .uint32),
            .num_active = fakeFacts(7, &.{1}, .uint32),
            .sorted_pair = fakeFacts(8, &.{32}, .uint32),
            .y = fakeFacts(9, &.{ 32, S1_N }, .bfloat16),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_GROUPED_S1_CONTRACT, .metal, &f_align, .hint4v2_s16d16));

        const f_bad_ms_dt: op_contract.Facts(Hint4lGroupedS1Arg) = .init(.{
            .x_rot = fakeFacts(1, &.{ 4, S1_K }, .bfloat16),
            .w = fakeFacts(2, &.{ 256, S1_N, S1_K / 2 }, .uint8),
            .ms = fakeFacts(3, &.{ 256, S1_N, S1_NB }, .uint64),
            .ws = fakeFacts(4, &.{ 256, S1_N, S1_NB }, .float32),
            .active_exp = fakeFacts(5, &.{32}, .uint32),
            .exp_off = fakeFacts(6, &.{33}, .uint32),
            .num_active = fakeFacts(7, &.{1}, .uint32),
            .sorted_pair = fakeFacts(8, &.{32}, .uint32),
            .y = fakeFacts(9, &.{ 32, S1_N }, .bfloat16),
        });
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&HINT4L_GROUPED_S1_CONTRACT, .metal, &f_bad_ms_dt, .hint4v2_s16d16));
    }

    // Fail-closed (#402 R1): expert count must equal 256 (matching MoeGroupSmallMDesc E=256).
    for ([_]usize{ 16, 128, 255, 257 }) |bad_e| {
        const m: usize = 4;
        const p = m * S1_TOPK;
        const max_u = @min(p, bad_e);
        const f1: op_contract.Facts(Hint4lGroupedS1Arg) = .init(.{
            .x_rot = fakeFacts(1, &.{ m, S1_K }, .bfloat16),
            .w = fakeFacts(2, &.{ bad_e, S1_N, S1_K / 2 }, .uint8),
            .ms = fakeFacts(3, &.{ bad_e, S1_N, S1_K / 16 }, .uint8),
            .ws = fakeFacts(4, &.{ bad_e, S1_N, S1_NB }, .float32),
            .active_exp = fakeFacts(5, &.{max_u}, .uint32),
            .exp_off = fakeFacts(6, &.{max_u + 1}, .uint32),
            .num_active = fakeFacts(7, &.{1}, .uint32),
            .sorted_pair = fakeFacts(8, &.{p}, .uint32),
            .y = fakeFacts(9, &.{ p, S1_N }, .bfloat16),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_GROUPED_S1_CONTRACT, .metal, &f1, .hint4v2_s16d16));

        const f2: op_contract.Facts(Hint4lGroupedS2Arg) = .init(.{
            .x_rot = fakeFacts(11, &.{ p, S2_K }, .bfloat16),
            .w = fakeFacts(12, &.{ bad_e, S2_N, S2_K / 2 }, .uint8),
            .ms = fakeFacts(13, &.{ bad_e, S2_N, S2_K / 16 }, .uint8),
            .ws = fakeFacts(14, &.{ bad_e, S2_N, S2_NB }, .float32),
            .active_exp = fakeFacts(15, &.{max_u}, .uint32),
            .exp_off = fakeFacts(16, &.{max_u + 1}, .uint32),
            .num_active = fakeFacts(17, &.{1}, .uint32),
            .sorted_pair = fakeFacts(18, &.{p}, .uint32),
            .scores = fakeFacts(19, &.{p}, .bfloat16),
            .y = fakeFacts(20, &.{ p, S2_N }, .bfloat16),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_GROUPED_S2_CONTRACT, .metal, &f2, .hint4v2_s16d16));
    }
}
