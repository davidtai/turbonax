// SPDX-License-Identifier: Apache-2.0
//! Fail-closed OpContract dispatcher for oQ4e dense full-attention decode (`groups/qsa`):
//!   - `encodeOq4ePrepQk`          (Q/K F32-scale RMSNorm + MRoPE + KV append + BF16 gate sigmoid)
//!   - `encodeOq4eDenseSdpaGate`   (Plan 1 `< 1024` keys or Plan 2 `1024..16383` keys, 2 launches + barrier)

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const gen = @import("turbonax_fusion_generated");
const og = @import("oq4e_attn_graphs.zig");

const op_contract = qs.op_contract;

pub const Route = enum(u8) { metal };
pub const DispatchError = qs.Error || op_contract.Error || error{
    UnsupportedPlan,
    OccupancyFloorViolated,
};

pub const DispatchResult = struct {
    grid: [3]u32,
    tg: [3]u32,
    max_tg_threads: u32,
};

pub const HQ: u32 = 16;
pub const KH: u32 = 2;
pub const GQA: u32 = HQ / KH; // 8
pub const HEAD_DIM: u32 = 256;
pub const ROTARY_DIM: u32 = 64;
pub const TWO_PASS_KEYS: u32 = 1024;
pub const TWO_PASS_MAX_KEYS: u32 = 16384;
pub const TWO_PASS_BLOCKS: u32 = 128;
pub const COMBINE_D_SPLITS: u32 = 4;
pub const COMBINE_D_SLICE: u32 = HEAD_DIM / COMBINE_D_SPLITS; // 64
pub const COMBINE_TG_THREADS: u32 = 256; // 8 SGs x 32 lanes

pub const PrepQkSpec = struct {
    q_proj: qs.Tensor, // [R, HQ * 2 * D] bf16
    k_proj: qs.Tensor, // [R, KH * D] bf16
    v_proj: qs.Tensor, // [R, KH * D] bf16
    q_scale: qs.Tensor, // [D] f32 (`1 + q_norm.weight` in F32)
    k_scale: qs.Tensor, // [D] f32 (`1 + k_norm.weight` in F32)
    inv_freq: qs.Tensor, // [ROT/2] f32
    queries: qs.Tensor, // [1, HQ, R, D] bf16
    kv_k_cache: qs.Tensor, // [1, KH, kv_max_seq, D] bf16
    kv_v_cache: qs.Tensor, // [1, KH, kv_max_seq, D] bf16
    gate_sig: qs.Tensor, // [R, HQ * D] bf16
    kv_pos: u32,
    eps: f32 = 1e-6,
};

pub const DenseSdpaScratch = struct {
    /// Plan 1: `[R * HQ * 32]` f32; Plan 2: `[R * HQ * 128]` f32.
    maxs: qs.Tensor,
    /// Plan 1: `[R * HQ * 32]` f32; Plan 2: `[R * HQ * 128]` f32.
    sums: qs.Tensor,
    /// Plan 1: `[R * HQ * 32 * D]` f32, 16-byte aligned for coalesced `float4` stores/loads (unused in Plan 2).
    p1_outs: ?qs.Tensor = null,
    /// Plan 2: `[R * HQ * 128 * D]` bf16, 4-byte aligned for coalesced `bfloat2` loads (unused in Plan 1).
    p2_partials: ?qs.Tensor = null,
};

pub const DenseSdpaGateSpec = struct {
    queries: qs.Tensor, // [1, HQ, R, D] bf16
    kv_k_cache: qs.Tensor, // [1, KH, kv_max_seq, D] bf16
    kv_v_cache: qs.Tensor, // [1, KH, kv_max_seq, D] bf16
    gate_sig: qs.Tensor, // [R, HQ * D] bf16
    out: qs.Tensor, // [R, HQ * D] bf16
    n_keys: u32,
    scale: f32,
    scratch: DenseSdpaScratch,
};

pub const DenseSdpaPlan = enum(u8) { plan1, plan2, split_p1_p2 };

/// Returns the dense SDPA plan for rows seeing `first_keys..last_keys` keys:
///   - `.plan1`: all rows `< 1024` keys
///   - `.plan2`: all rows `1024..16383` keys
///   - `.split_p1_p2`: rows straddle `1024` (`first_keys < 1024 <= last_keys < 16384`);
///     executes Plan 1 on rows `< 1024` and Plan 2 on rows `>= 1024` so every row matches
///     single-token decode bit-for-bit.
///   - `null`: `last_keys >= 16384` (outside dense range; caller uses sparse QSA or fallback).
pub fn selectDenseSdpaPlan(first_keys: u32, last_keys: u32) ?DenseSdpaPlan {
    if (last_keys < TWO_PASS_KEYS) return .plan1;
    if (first_keys >= TWO_PASS_KEYS and last_keys < TWO_PASS_MAX_KEYS) return .plan2;
    if (first_keys < TWO_PASS_KEYS and last_keys >= TWO_PASS_KEYS and last_keys < TWO_PASS_MAX_KEYS) return .split_p1_p2;
    return null;
}

pub const AttnGateMulSpec = struct {
    attn_out: qs.Tensor, // [1, HQ, M, D] bf16
    gate_sig: qs.Tensor, // [M, HQ * D] bf16
    out: qs.Tensor, // [M, HQ * D] bf16
};

pub fn allServedBundles() []const qs.KernelBundle {
    const S = struct {
        const list = [_]qs.KernelBundle{
            .{ .fn_name_z = gen.qsa_oq4e_prep_qk_bf16_metal_fn, .msl_source = gen.qsa_oq4e_prep_qk_bf16_metal_msl, .math_mode = gen.qsa_oq4e_prep_qk_bf16_metal_math_mode },
            .{ .fn_name_z = gen.qsa_oq4e_dense_sdpa_p1_chains_bf16_metal_fn, .msl_source = gen.qsa_oq4e_dense_sdpa_p1_chains_bf16_metal_msl, .math_mode = gen.qsa_oq4e_dense_sdpa_p1_chains_bf16_metal_math_mode },
            .{ .fn_name_z = gen.qsa_oq4e_dense_sdpa_p1_combine_bf16_metal_fn, .msl_source = gen.qsa_oq4e_dense_sdpa_p1_combine_bf16_metal_msl, .math_mode = gen.qsa_oq4e_dense_sdpa_p1_combine_bf16_metal_math_mode },
            .{ .fn_name_z = gen.qsa_oq4e_dense_sdpa_p2_chains_bf16_metal_fn, .msl_source = gen.qsa_oq4e_dense_sdpa_p2_chains_bf16_metal_msl, .math_mode = gen.qsa_oq4e_dense_sdpa_p2_chains_bf16_metal_math_mode },
            .{ .fn_name_z = gen.qsa_oq4e_dense_sdpa_p2_combine_bf16_metal_fn, .msl_source = gen.qsa_oq4e_dense_sdpa_p2_combine_bf16_metal_msl, .math_mode = gen.qsa_oq4e_dense_sdpa_p2_combine_bf16_metal_math_mode },
            .{ .fn_name_z = gen.qsa_oq4e_attn_gate_mul_bf16_metal_fn, .msl_source = gen.qsa_oq4e_attn_gate_mul_bf16_metal_msl, .math_mode = gen.qsa_oq4e_attn_gate_mul_bf16_metal_math_mode },
        };
    };
    return &S.list;
}

fn bufSlot(comptime root: fusion.tree.Root, comptime name: []const u8) u32 {
    return comptime blk: {
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        for (abi.buffers) |b| {
            if (std.mem.eql(u8, b.name, name)) break :blk b.index;
        }
        @compileError("missing buffer slot: " ++ name);
    };
}

fn paramsSlot(comptime root: fusion.tree.Root) u32 {
    return comptime fusion.params.deriveRootAbiLayout(root, .metal).params_buffer_index;
}

// ── Prep Q/K OpContract ─────────────────────────────────────────────────────

const PrepArg = enum(u8) { q_proj, k_proj, v_proj, q_scale, k_scale, inv_freq, queries, kv_k_cache, kv_v_cache, gate_sig };
const PrepDims = struct { rows: u32, kv_max_seq: u32 };

fn validatePrep(facts: *const op_contract.Facts(PrepArg), kv_pos: u32) op_contract.Error!op_contract.Need(PrepArg, PrepDims) {
    const qf = facts.get(.q_proj) orelse return error.InvalidShape;
    const kf = facts.get(.k_proj) orelse return error.InvalidShape;
    const vf = facts.get(.v_proj) orelse return error.InvalidShape;
    const qsf = facts.get(.q_scale) orelse return error.InvalidShape;
    const ksf = facts.get(.k_scale) orelse return error.InvalidShape;
    const invf = facts.get(.inv_freq) orelse return error.InvalidShape;
    const oqf = facts.get(.queries) orelse return error.InvalidShape;
    const kcf = facts.get(.kv_k_cache) orelse return error.InvalidShape;
    const vcf = facts.get(.kv_v_cache) orelse return error.InvalidShape;
    const gf = facts.get(.gate_sig) orelse return error.InvalidShape;

    const rows = try op_contract.checkedPosDimU32(qf.shape[0]);
    if (rows > 16) return error.InvalidShape;
    if (qf.shape[1] != HQ * 2 * HEAD_DIM) return error.InvalidShape;
    if (kf.shape[0] != rows or kf.shape[1] != KH * HEAD_DIM) return error.InvalidShape;
    if (vf.shape[0] != rows or vf.shape[1] != KH * HEAD_DIM) return error.InvalidShape;
    if (qsf.shape[0] != HEAD_DIM or ksf.shape[0] != HEAD_DIM) return error.InvalidShape;
    if (invf.shape[0] != ROTARY_DIM / 2) return error.InvalidShape;
    if (oqf.shape[0] != 1 or oqf.shape[1] != HQ or oqf.shape[2] != rows or oqf.shape[3] != HEAD_DIM) return error.InvalidShape;
    const kv_max_seq = try op_contract.checkedPosDimU32(kcf.shape[2]);
    if (kcf.shape[0] != 1 or kcf.shape[1] != KH or kcf.shape[3] != HEAD_DIM) return error.InvalidShape;
    if (vcf.shape[0] != 1 or vcf.shape[1] != KH or vcf.shape[2] != kv_max_seq or vcf.shape[3] != HEAD_DIM) return error.InvalidShape;
    if (kv_pos + rows > kv_max_seq) return error.InvalidShape;
    if (gf.shape[0] != rows or gf.shape[1] != HQ * HEAD_DIM) return error.InvalidShape;

    const kv_elems = try op_contract.checkedMulU64(KH * HEAD_DIM, kv_max_seq);
    return .{
        .dims = .{ .rows = rows, .kv_max_seq = kv_max_seq },
        .elems = .init(.{
            .q_proj = @as(u64, rows) * HQ * 2 * HEAD_DIM,
            .k_proj = @as(u64, rows) * KH * HEAD_DIM,
            .v_proj = @as(u64, rows) * KH * HEAD_DIM,
            .q_scale = HEAD_DIM,
            .k_scale = HEAD_DIM,
            .inv_freq = ROTARY_DIM / 2,
            .queries = @as(u64, rows) * HQ * HEAD_DIM,
            .kv_k_cache = kv_elems,
            .kv_v_cache = kv_elems,
            .gate_sig = @as(u64, rows) * HQ * HEAD_DIM,
        }),
    };
}

fn roArg(dt: op_contract.DType, rank: u8) op_contract.ArgContract(Route) {
    return .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(rank), .dtypes = op_contract.DTypeSet.only(dt), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null };
}
fn woArg(dt: op_contract.DType, rank: u8) op_contract.ArgContract(Route) {
    return .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(rank), .dtypes = op_contract.DTypeSet.only(dt), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null };
}

const PREP_CONTRACT: op_contract.OpContract(PrepArg, Route, u32, PrepDims) = .{
    .args = .init(.{
        .q_proj = roArg(.bfloat16, 2),
        .k_proj = roArg(.bfloat16, 2),
        .v_proj = roArg(.bfloat16, 2),
        .q_scale = roArg(.float32, 1),
        .k_scale = roArg(.float32, 1),
        .inv_freq = roArg(.float32, 1),
        .queries = woArg(.bfloat16, 4),
        .kv_k_cache = woArg(.bfloat16, 4),
        .kv_v_cache = woArg(.bfloat16, 4),
        .gate_sig = woArg(.bfloat16, 2),
    }),
    .kernels = .init(.{ .metal = &.{gen.qsa_oq4e_prep_qk_bf16_metal_fn} }),
    .dims = validatePrep,
};

pub fn encodeOq4ePrepQk(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: PrepQkSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(PrepArg) = .init(.{
        .q_proj = spec.q_proj.facts(),
        .k_proj = spec.k_proj.facts(),
        .v_proj = spec.v_proj.facts(),
        .q_scale = spec.q_scale.facts(),
        .k_scale = spec.k_scale.facts(),
        .inv_freq = spec.inv_freq.facts(),
        .queries = spec.queries.facts(),
        .kv_k_cache = spec.kv_k_cache.facts(),
        .kv_v_cache = spec.kv_v_cache.facts(),
        .gate_sig = spec.gate_sig.facts(),
    });
    const v = try op_contract.validate(&PREP_CONTRACT, .metal, &facts, spec.kv_pos);
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = gen.qsa_oq4e_prep_qk_bf16_metal_fn,
        .msl_source = gen.qsa_oq4e_prep_qk_bf16_metal_msl,
        .math_mode = gen.qsa_oq4e_prep_qk_bf16_metal_math_mode,
    });
    if (pso.max_tg_threads < 64) return error.OccupancyFloorViolated;

    const root = og.graph_qsa_oq4e_prep_qk_bf16.single;
    const p: og.AttnOq4ePrepQkParams = .{
        .q_len = v.dims.rows,
        .kv_pos = spec.kv_pos,
        .kv_max_seq = v.dims.kv_max_seq,
        .eps = spec.eps,
    };
    const grid: [3]u32 = .{ HQ + KH, v.dims.rows, 1 };
    const tg: [3]u32 = .{ 64, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.q_proj, comptime bufSlot(root, "q_proj"));
    try enc.setTensorReadOnly(spec.k_proj, comptime bufSlot(root, "k_proj"));
    try enc.setTensorReadOnly(spec.v_proj, comptime bufSlot(root, "v_proj"));
    try enc.setTensorReadOnly(spec.q_scale, comptime bufSlot(root, "q_scale"));
    try enc.setTensorReadOnly(spec.k_scale, comptime bufSlot(root, "k_scale"));
    try enc.setTensorReadOnly(spec.inv_freq, comptime bufSlot(root, "inv_freq"));
    try enc.setTensor(spec.queries, comptime bufSlot(root, "queries"));
    try enc.setTensor(spec.kv_k_cache, comptime bufSlot(root, "kv_k_cache"));
    try enc.setTensor(spec.kv_v_cache, comptime bufSlot(root, "kv_v_cache"));
    try enc.setTensor(spec.gate_sig, comptime bufSlot(root, "gate_sig"));
    try enc.setValue(og.AttnOq4ePrepQkParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

// ── Dense SDPA + Gate OpContracts (Plan 1 & Plan 2) ─────────────────────────

const ChainsArg = enum(u8) { queries, keys, values, maxs, sums, third };
const ChainsDims = struct { rows: u32, kv_max_seq: u32 };

fn validateChains(comptime plan: DenseSdpaPlan) fn (*const op_contract.Facts(ChainsArg), u32) op_contract.Error!op_contract.Need(ChainsArg, ChainsDims) {
    return struct {
        fn run(facts: *const op_contract.Facts(ChainsArg), n_keys: u32) op_contract.Error!op_contract.Need(ChainsArg, ChainsDims) {
            const qf = facts.get(.queries) orelse return error.InvalidShape;
            const kf = facts.get(.keys) orelse return error.InvalidShape;
            const vf = facts.get(.values) orelse return error.InvalidShape;
            const tf = facts.get(.third) orelse return error.InvalidShape;
            const rows = try op_contract.checkedPosDimU32(qf.shape[2]);
            if (rows > 16 or qf.shape[0] != 1 or qf.shape[1] != HQ or qf.shape[3] != HEAD_DIM) return error.InvalidShape;
            const kv_max_seq = try op_contract.checkedPosDimU32(kf.shape[2]);
            if (kf.shape[0] != 1 or kf.shape[1] != KH or kf.shape[3] != HEAD_DIM) return error.InvalidShape;
            if (vf.shape[0] != 1 or vf.shape[1] != KH or vf.shape[2] != kv_max_seq or vf.shape[3] != HEAD_DIM) return error.InvalidShape;
            if (n_keys < rows or n_keys > kv_max_seq) return error.InvalidShape;
            const third_align: usize = if (plan == .plan1) 16 else 4;
            if (!op_contract.isByteOffsetAligned(tf, third_align)) return error.InvalidShape;

            const blocks: u64 = if (plan == .plan1) 32 else TWO_PASS_BLOCKS;
            const ms_need: u64 = @as(u64, rows) * HQ * blocks;
            const third_need: u64 = ms_need * HEAD_DIM;
            const kv_elems = try op_contract.checkedMulU64(KH * HEAD_DIM, kv_max_seq);
            return .{
                .dims = .{ .rows = rows, .kv_max_seq = kv_max_seq },
                .elems = .init(.{
                    .queries = @as(u64, rows) * HQ * HEAD_DIM,
                    .keys = kv_elems,
                    .values = kv_elems,
                    .maxs = ms_need,
                    .sums = ms_need,
                    .third = third_need,
                }),
            };
        }
    }.run;
}

fn woAtLeast(dt: op_contract.DType) op_contract.ArgContract(Route) {
    return .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(1, 4), .dtypes = op_contract.DTypeSet.only(dt), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null };
}
fn roAtLeast(dt: op_contract.DType) op_contract.ArgContract(Route) {
    return .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 4), .dtypes = op_contract.DTypeSet.only(dt), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null };
}

const P1_CHAINS_CONTRACT: op_contract.OpContract(ChainsArg, Route, u32, ChainsDims) = .{
    .args = .init(.{
        .queries = roArg(.bfloat16, 4),
        .keys = roArg(.bfloat16, 4),
        .values = roArg(.bfloat16, 4),
        .maxs = woAtLeast(.float32),
        .sums = woAtLeast(.float32),
        .third = woAtLeast(.float32),
    }),
    .kernels = .init(.{ .metal = &.{gen.qsa_oq4e_dense_sdpa_p1_chains_bf16_metal_fn} }),
    .dims = validateChains(.plan1),
};

const P2_CHAINS_CONTRACT: op_contract.OpContract(ChainsArg, Route, u32, ChainsDims) = .{
    .args = .init(.{
        .queries = roArg(.bfloat16, 4),
        .keys = roArg(.bfloat16, 4),
        .values = roArg(.bfloat16, 4),
        .maxs = woAtLeast(.float32),
        .sums = woAtLeast(.float32),
        .third = woAtLeast(.bfloat16),
    }),
    .kernels = .init(.{ .metal = &.{gen.qsa_oq4e_dense_sdpa_p2_chains_bf16_metal_fn} }),
    .dims = validateChains(.plan2),
};

const CombineArg = enum(u8) { maxs, sums, third, gate_sig, out };
const CombineDims = struct { rows: u32 };

fn validateCombine(comptime plan: DenseSdpaPlan) fn (*const op_contract.Facts(CombineArg), void) op_contract.Error!op_contract.Need(CombineArg, CombineDims) {
    return struct {
        fn run(facts: *const op_contract.Facts(CombineArg), _: void) op_contract.Error!op_contract.Need(CombineArg, CombineDims) {
            const tf = facts.get(.third) orelse return error.InvalidShape;
            const gf = facts.get(.gate_sig) orelse return error.InvalidShape;
            const of = facts.get(.out) orelse return error.InvalidShape;
            const rows = try op_contract.checkedPosDimU32(gf.shape[0]);
            if (rows > 16 or gf.shape[1] != HQ * HEAD_DIM) return error.InvalidShape;
            if (of.shape[0] != rows or of.shape[1] != HQ * HEAD_DIM) return error.InvalidShape;
            const third_align: usize = if (plan == .plan1) 16 else 4;
            if (!op_contract.isByteOffsetAligned(tf, third_align)) return error.InvalidShape;
            // Combine loads `gate_sig` and stores `out` via `vec<bfloat, 4>` (8-byte aligned).
            if (!op_contract.isByteOffsetAligned(gf, 8) or !op_contract.isByteOffsetAligned(of, 8)) return error.InvalidShape;
            const blocks: u64 = if (plan == .plan1) 32 else TWO_PASS_BLOCKS;
            const ms_need: u64 = @as(u64, rows) * HQ * blocks;
            return .{
                .dims = .{ .rows = rows },
                .elems = .init(.{
                    .maxs = ms_need,
                    .sums = ms_need,
                    .third = ms_need * HEAD_DIM,
                    .gate_sig = @as(u64, rows) * HQ * HEAD_DIM,
                    .out = @as(u64, rows) * HQ * HEAD_DIM,
                }),
            };
        }
    }.run;
}

const P1_COMBINE_CONTRACT: op_contract.OpContract(CombineArg, Route, void, CombineDims) = .{
    .args = .init(.{
        .maxs = roAtLeast(.float32),
        .sums = roAtLeast(.float32),
        .third = roAtLeast(.float32),
        .gate_sig = roArg(.bfloat16, 2),
        .out = woArg(.bfloat16, 2),
    }),
    .kernels = .init(.{ .metal = &.{gen.qsa_oq4e_dense_sdpa_p1_combine_bf16_metal_fn} }),
    .dims = validateCombine(.plan1),
};

const P2_COMBINE_CONTRACT: op_contract.OpContract(CombineArg, Route, void, CombineDims) = .{
    .args = .init(.{
        .maxs = roAtLeast(.float32),
        .sums = roAtLeast(.float32),
        .third = roAtLeast(.bfloat16),
        .gate_sig = roArg(.bfloat16, 2),
        .out = woArg(.bfloat16, 2),
    }),
    .kernels = .init(.{ .metal = &.{gen.qsa_oq4e_dense_sdpa_p2_combine_bf16_metal_fn} }),
    .dims = validateCombine(.plan2),
};

const Plan1Validated = struct {
    outs: qs.Tensor,
    vc: op_contract.Validated(Route, ChainsDims),
    vm: op_contract.Validated(Route, CombineDims),
};

const Plan2Validated = struct {
    partials: qs.Tensor,
    vc: op_contract.Validated(Route, ChainsDims),
    vm: op_contract.Validated(Route, CombineDims),
};

fn validatePlan1Slice(spec: DenseSdpaGateSpec) op_contract.Error!Plan1Validated {
    const outs = spec.scratch.p1_outs orelse return error.InvalidShape;
    const c_facts: op_contract.Facts(ChainsArg) = .init(.{
        .queries = spec.queries.facts(),
        .keys = spec.kv_k_cache.facts(),
        .values = spec.kv_v_cache.facts(),
        .maxs = spec.scratch.maxs.facts(),
        .sums = spec.scratch.sums.facts(),
        .third = outs.facts(),
    });
    const vc = try op_contract.validate(&P1_CHAINS_CONTRACT, .metal, &c_facts, spec.n_keys);
    const m_facts: op_contract.Facts(CombineArg) = .init(.{
        .maxs = spec.scratch.maxs.facts(),
        .sums = spec.scratch.sums.facts(),
        .third = outs.facts(),
        .gate_sig = spec.gate_sig.facts(),
        .out = spec.out.facts(),
    });
    const vm = try op_contract.validate(&P1_COMBINE_CONTRACT, .metal, &m_facts, {});
    return .{ .outs = outs, .vc = vc, .vm = vm };
}

fn validatePlan2Slice(spec: DenseSdpaGateSpec) op_contract.Error!Plan2Validated {
    const partials = spec.scratch.p2_partials orelse return error.InvalidShape;
    const c_facts: op_contract.Facts(ChainsArg) = .init(.{
        .queries = spec.queries.facts(),
        .keys = spec.kv_k_cache.facts(),
        .values = spec.kv_v_cache.facts(),
        .maxs = spec.scratch.maxs.facts(),
        .sums = spec.scratch.sums.facts(),
        .third = partials.facts(),
    });
    const vc = try op_contract.validate(&P2_CHAINS_CONTRACT, .metal, &c_facts, spec.n_keys);
    const m_facts: op_contract.Facts(CombineArg) = .init(.{
        .maxs = spec.scratch.maxs.facts(),
        .sums = spec.scratch.sums.facts(),
        .third = partials.facts(),
        .gate_sig = spec.gate_sig.facts(),
        .out = spec.out.facts(),
    });
    const vm = try op_contract.validate(&P2_COMBINE_CONTRACT, .metal, &m_facts, {});
    return .{ .partials = partials, .vc = vc, .vm = vm };
}

fn encodePlan1Slice(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: DenseSdpaGateSpec,
    v: Plan1Validated,
    slice_rows: u32,
    slice_n_keys: u32,
    row_off: u32,
    total_rows: u32,
) DispatchError!DispatchResult {
    const pso_c = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = gen.qsa_oq4e_dense_sdpa_p1_chains_bf16_metal_fn,
        .msl_source = gen.qsa_oq4e_dense_sdpa_p1_chains_bf16_metal_msl,
        .math_mode = gen.qsa_oq4e_dense_sdpa_p1_chains_bf16_metal_math_mode,
    });
    if (pso_c.max_tg_threads < 128) return error.OccupancyFloorViolated;
    const pso_m = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = gen.qsa_oq4e_dense_sdpa_p1_combine_bf16_metal_fn,
        .msl_source = gen.qsa_oq4e_dense_sdpa_p1_combine_bf16_metal_msl,
        .math_mode = gen.qsa_oq4e_dense_sdpa_p1_combine_bf16_metal_math_mode,
    });
    if (pso_m.simd_width != 32 or pso_m.max_tg_threads < COMBINE_TG_THREADS) return error.OccupancyFloorViolated;

    const c_root = og.graph_qsa_oq4e_dense_sdpa_p1_chains_bf16.single;
    const cp: og.AttnOq4eDenseSdpaChainsParams = .{
        .rows = slice_rows,
        .n_keys = slice_n_keys,
        .kv_max_seq = v.vc.dims.kv_max_seq,
        .h_total = HQ,
        .scale = spec.scale,
        .q_row_off = row_off,
        .q_total_rows = total_rows,
    };
    const c_grid: [3]u32 = .{ 32, KH, slice_rows };
    const c_tg: [3]u32 = .{ 128, 1, 1 };
    try enc.bindPipeline(v.vc.ticket(), pso_c);
    try enc.setTensorReadOnly(spec.queries, comptime bufSlot(c_root, "queries"));
    try enc.setTensorReadOnly(spec.kv_k_cache, comptime bufSlot(c_root, "keys"));
    try enc.setTensorReadOnly(spec.kv_v_cache, comptime bufSlot(c_root, "values"));
    try enc.setTensor(spec.scratch.maxs, comptime bufSlot(c_root, "maxs"));
    try enc.setTensor(spec.scratch.sums, comptime bufSlot(c_root, "sums"));
    try enc.setTensor(v.outs, comptime bufSlot(c_root, "outs"));
    try enc.setValue(og.AttnOq4eDenseSdpaChainsParams, &cp, comptime paramsSlot(c_root));
    try enc.launchThreadgroups(v.vc.ticket(), c_grid, c_tg);
    enc.memoryBarrierBuffers();

    const m_root = og.graph_qsa_oq4e_dense_sdpa_p1_combine_bf16.single;
    const mp: og.AttnOq4eDenseSdpaCombineParams = .{ .h_total = HQ, .out_row_off = row_off };
    const m_grid: [3]u32 = .{ HQ, COMBINE_D_SPLITS, slice_rows };
    const m_tg: [3]u32 = .{ COMBINE_TG_THREADS, 1, 1 };
    try enc.bindPipeline(v.vm.ticket(), pso_m);
    try enc.setTensorReadOnly(spec.scratch.maxs, comptime bufSlot(m_root, "maxs"));
    try enc.setTensorReadOnly(spec.scratch.sums, comptime bufSlot(m_root, "sums"));
    try enc.setTensorReadOnly(v.outs, comptime bufSlot(m_root, "outs"));
    try enc.setTensorReadOnly(spec.gate_sig, comptime bufSlot(m_root, "gate_sig"));
    try enc.setTensor(spec.out, comptime bufSlot(m_root, "out"));
    try enc.setValue(og.AttnOq4eDenseSdpaCombineParams, &mp, comptime paramsSlot(m_root));
    try enc.launchThreadgroups(v.vm.ticket(), m_grid, m_tg);
    return .{ .grid = m_grid, .tg = m_tg, .max_tg_threads = @min(pso_c.max_tg_threads, pso_m.max_tg_threads) };
}

fn encodePlan2Slice(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: DenseSdpaGateSpec,
    v: Plan2Validated,
    slice_rows: u32,
    slice_n_keys: u32,
    row_off: u32,
    total_rows: u32,
) DispatchError!DispatchResult {
    const pso_c = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = gen.qsa_oq4e_dense_sdpa_p2_chains_bf16_metal_fn,
        .msl_source = gen.qsa_oq4e_dense_sdpa_p2_chains_bf16_metal_msl,
        .math_mode = gen.qsa_oq4e_dense_sdpa_p2_chains_bf16_metal_math_mode,
    });
    if (pso_c.max_tg_threads < 32 * GQA) return error.OccupancyFloorViolated;
    const pso_m = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = gen.qsa_oq4e_dense_sdpa_p2_combine_bf16_metal_fn,
        .msl_source = gen.qsa_oq4e_dense_sdpa_p2_combine_bf16_metal_msl,
        .math_mode = gen.qsa_oq4e_dense_sdpa_p2_combine_bf16_metal_math_mode,
    });
    if (pso_m.simd_width != 32 or pso_m.max_tg_threads < COMBINE_TG_THREADS) return error.OccupancyFloorViolated;

    const c_root = og.graph_qsa_oq4e_dense_sdpa_p2_chains_bf16.single;
    const cp: og.AttnOq4eDenseSdpaChainsParams = .{
        .rows = slice_rows,
        .n_keys = slice_n_keys,
        .kv_max_seq = v.vc.dims.kv_max_seq,
        .h_total = HQ,
        .scale = spec.scale,
        .q_row_off = row_off,
        .q_total_rows = total_rows,
    };
    const c_grid: [3]u32 = .{ KH, 1, TWO_PASS_BLOCKS * slice_rows };
    const c_tg: [3]u32 = .{ 32, GQA, 1 };
    try enc.bindPipeline(v.vc.ticket(), pso_c);
    try enc.setTensorReadOnly(spec.queries, comptime bufSlot(c_root, "queries"));
    try enc.setTensorReadOnly(spec.kv_k_cache, comptime bufSlot(c_root, "keys"));
    try enc.setTensorReadOnly(spec.kv_v_cache, comptime bufSlot(c_root, "values"));
    try enc.setTensor(v.partials, comptime bufSlot(c_root, "partials"));
    try enc.setTensor(spec.scratch.sums, comptime bufSlot(c_root, "sums"));
    try enc.setTensor(spec.scratch.maxs, comptime bufSlot(c_root, "maxs"));
    try enc.setValue(og.AttnOq4eDenseSdpaChainsParams, &cp, comptime paramsSlot(c_root));
    try enc.launchThreadgroups(v.vc.ticket(), c_grid, c_tg);
    enc.memoryBarrierBuffers();

    const m_root = og.graph_qsa_oq4e_dense_sdpa_p2_combine_bf16.single;
    const mp: og.AttnOq4eDenseSdpaCombineParams = .{ .h_total = HQ, .out_row_off = row_off };
    const m_grid: [3]u32 = .{ HQ, COMBINE_D_SPLITS, slice_rows };
    const m_tg: [3]u32 = .{ COMBINE_TG_THREADS, 1, 1 };
    try enc.bindPipeline(v.vm.ticket(), pso_m);
    try enc.setTensorReadOnly(v.partials, comptime bufSlot(m_root, "partials"));
    try enc.setTensorReadOnly(spec.scratch.sums, comptime bufSlot(m_root, "sums"));
    try enc.setTensorReadOnly(spec.scratch.maxs, comptime bufSlot(m_root, "maxs"));
    try enc.setTensorReadOnly(spec.gate_sig, comptime bufSlot(m_root, "gate_sig"));
    try enc.setTensor(spec.out, comptime bufSlot(m_root, "out"));
    try enc.setValue(og.AttnOq4eDenseSdpaCombineParams, &mp, comptime paramsSlot(m_root));
    try enc.launchThreadgroups(v.vm.ticket(), m_grid, m_tg);
    return .{ .grid = m_grid, .tg = m_tg, .max_tg_threads = @min(pso_c.max_tg_threads, pso_m.max_tg_threads) };
}

/// Encodes Plan 1, Plan 2, or straddle-split Plan 1+2 dense SDPA + BF16 gate multiply.
/// Validates all required slices (chains + combine, and both Plan 1 and Plan 2 on straddle)
/// up front so any contract/alignment refusal leaves zero dispatches encoded.
pub fn encodeOq4eDenseSdpaGate(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: DenseSdpaGateSpec,
) DispatchError!DispatchResult {
    if (spec.queries.ndim != 4 or spec.queries.shape[2] <= 0) return error.InvalidShape;
    const rows: u32 = @intCast(spec.queries.shape[2]);
    if (spec.n_keys < rows) return error.InvalidShape;
    const first_keys = spec.n_keys - rows + 1;
    const plan = selectDenseSdpaPlan(first_keys, spec.n_keys) orelse return error.UnsupportedPlan;

    return switch (plan) {
        .plan1 => blk: {
            const v1 = try validatePlan1Slice(spec);
            break :blk encodePlan1Slice(dev, cache, enc, spec, v1, rows, spec.n_keys, 0, rows);
        },
        .plan2 => blk: {
            const v2 = try validatePlan2Slice(spec);
            break :blk encodePlan2Slice(dev, cache, enc, spec, v2, rows, spec.n_keys, 0, rows);
        },
        .split_p1_p2 => blk: {
            const v1 = try validatePlan1Slice(spec);
            const v2 = try validatePlan2Slice(spec);
            const n_p1: u32 = TWO_PASS_KEYS - first_keys;
            const n_p2: u32 = rows - n_p1;
            const r1 = try encodePlan1Slice(dev, cache, enc, spec, v1, n_p1, TWO_PASS_KEYS - 1, 0, rows);
            enc.memoryBarrierBuffers();
            const r2 = try encodePlan2Slice(dev, cache, enc, spec, v2, n_p2, spec.n_keys, n_p1, rows);
            break :blk .{ .grid = r2.grid, .tg = r2.tg, .max_tg_threads = @min(r1.max_tg_threads, r2.max_tg_threads) };
        },
    };
}

// ── Unrotated BF16 Attention Gate-Mul OpContract (Sparse QSA / MTP) ─────────

const GateMulArg = enum(u8) { attn_out, gate_sig, out };
const GateMulDims = struct { rows: u32 };

fn validateGateMul(facts: *const op_contract.Facts(GateMulArg), _: void) op_contract.Error!op_contract.Need(GateMulArg, GateMulDims) {
    const af = facts.get(.attn_out) orelse return error.InvalidShape;
    const gf = facts.get(.gate_sig) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;
    const rows = try op_contract.checkedPosDimU32(af.shape[2]);
    if (rows > 32 or af.shape[0] != 1 or af.shape[1] != HQ or af.shape[3] != HEAD_DIM) return error.InvalidShape;
    if (gf.shape[0] != rows or gf.shape[1] != HQ * HEAD_DIM) return error.InvalidShape;
    if (of.shape[0] != rows or of.shape[1] != HQ * HEAD_DIM) return error.InvalidShape;
    const elems: u64 = @as(u64, rows) * HQ * HEAD_DIM;
    return .{
        .dims = .{ .rows = rows },
        .elems = .init(.{ .attn_out = elems, .gate_sig = elems, .out = elems }),
    };
}

const GATE_MUL_CONTRACT: op_contract.OpContract(GateMulArg, Route, void, GateMulDims) = .{
    .args = .init(.{
        .attn_out = roArg(.bfloat16, 4),
        .gate_sig = roArg(.bfloat16, 2),
        .out = woArg(.bfloat16, 2),
    }),
    .kernels = .init(.{ .metal = &.{gen.qsa_oq4e_attn_gate_mul_bf16_metal_fn} }),
    .dims = validateGateMul,
};

/// Encodes unrotated BF16 `[1, 16, M, 256] * gate_sig[M, 4096] -> out[M, 4096]` for sparse QSA / MTP.
pub fn encodeOq4eAttnGateMul(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: AttnGateMulSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(GateMulArg) = .init(.{
        .attn_out = spec.attn_out.facts(),
        .gate_sig = spec.gate_sig.facts(),
        .out = spec.out.facts(),
    });
    const v = try op_contract.validate(&GATE_MUL_CONTRACT, .metal, &facts, {});
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = gen.qsa_oq4e_attn_gate_mul_bf16_metal_fn,
        .msl_source = gen.qsa_oq4e_attn_gate_mul_bf16_metal_msl,
        .math_mode = gen.qsa_oq4e_attn_gate_mul_bf16_metal_math_mode,
    });
    if (pso.max_tg_threads < 32) return error.OccupancyFloorViolated;

    const root = og.graph_qsa_oq4e_attn_gate_mul_bf16.single;
    const p: og.AttnOq4eGateMulParams = .{ .m_rows = v.dims.rows };
    const grid: [3]u32 = .{ HQ, v.dims.rows, 1 };
    const tg: [3]u32 = .{ 32, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.attn_out, comptime bufSlot(root, "attn_out"));
    try enc.setTensorReadOnly(spec.gate_sig, comptime bufSlot(root, "gate_sig"));
    try enc.setTensor(spec.out, comptime bufSlot(root, "out"));
    try enc.setValue(og.AttnOq4eGateMulParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

test "oq4e_attn_decode: combine D=256 split geometry, SMEM, and ABI slots" {
    try std.testing.expectEqual(@as(u32, 4), COMBINE_D_SPLITS);
    try std.testing.expectEqual(@as(u32, 64), COMBINE_D_SLICE);
    try std.testing.expectEqual(HEAD_DIM, COMBINE_D_SPLITS * COMBINE_D_SLICE);
    try std.testing.expectEqual(@as(u32, 64), HQ * COMBINE_D_SPLITS);
    try std.testing.expectEqual(@as(u32, 256), COMBINE_TG_THREADS);
    try std.testing.expectEqual(@as(u32, 8192), og.P1_COMBINE_SMEM_BYTES);
    try std.testing.expectEqual(@as(u32, 8192), og.P2_COMBINE_SMEM_BYTES);

    const p1_root = og.graph_qsa_oq4e_dense_sdpa_p1_combine_bf16.single;
    const p2_root = og.graph_qsa_oq4e_dense_sdpa_p2_combine_bf16.single;
    try std.testing.expectEqual(@as(u32, 0), comptime bufSlot(p1_root, "maxs"));
    try std.testing.expectEqual(@as(u32, 1), comptime bufSlot(p1_root, "sums"));
    try std.testing.expectEqual(@as(u32, 2), comptime bufSlot(p1_root, "outs"));
    try std.testing.expectEqual(@as(u32, 3), comptime bufSlot(p1_root, "gate_sig"));
    try std.testing.expectEqual(@as(u32, 4), comptime bufSlot(p1_root, "out"));
    try std.testing.expectEqual(@as(u32, 5), comptime paramsSlot(p1_root));

    try std.testing.expectEqual(@as(u32, 0), comptime bufSlot(p2_root, "partials"));
    try std.testing.expectEqual(@as(u32, 1), comptime bufSlot(p2_root, "sums"));
    try std.testing.expectEqual(@as(u32, 2), comptime bufSlot(p2_root, "maxs"));
    try std.testing.expectEqual(@as(u32, 3), comptime bufSlot(p2_root, "gate_sig"));
    try std.testing.expectEqual(@as(u32, 4), comptime bufSlot(p2_root, "out"));
    try std.testing.expectEqual(@as(u32, 5), comptime paramsSlot(p2_root));
}

fn makeDummyTensorOff(shape: []const i32, dtype: qs.DType, buf_id: usize, byte_off: usize) qs.Tensor {
    return qs.Tensor.initContiguous(
        @ptrFromInt(buf_id * 4096),
        byte_off,
        null,
        shape,
        dtype,
    ) catch unreachable;
}

test "oq4e_attn_decode: validator alignment checks (gate_sig/out 8B, outs 16B, partials 4B) and upfront straddle refusal" {
    const rows: i32 = 4;
    const kv_seq: i32 = 1025;
    const q = makeDummyTensorOff(&.{ 1, HQ, rows, HEAD_DIM }, .bfloat16, 1, 0);
    const k = makeDummyTensorOff(&.{ 1, KH, kv_seq, HEAD_DIM }, .bfloat16, 2, 0);
    const v = makeDummyTensorOff(&.{ 1, KH, kv_seq, HEAD_DIM }, .bfloat16, 3, 0);
    const maxs = makeDummyTensorOff(&.{ rows * HQ * TWO_PASS_BLOCKS }, .float32, 4, 0);
    const sums = makeDummyTensorOff(&.{ rows * HQ * TWO_PASS_BLOCKS }, .float32, 5, 0);
    const p1_outs = makeDummyTensorOff(&.{ rows * HQ * 32 * HEAD_DIM }, .float32, 6, 0);
    const p2_partials = makeDummyTensorOff(&.{ rows * HQ * TWO_PASS_BLOCKS * HEAD_DIM }, .bfloat16, 7, 0);
    const gate_sig = makeDummyTensorOff(&.{ rows, HQ * HEAD_DIM }, .bfloat16, 8, 0);
    const out = makeDummyTensorOff(&.{ rows, HQ * HEAD_DIM }, .bfloat16, 9, 0);

    const base_spec: DenseSdpaGateSpec = .{
        .queries = q,
        .kv_k_cache = k,
        .kv_v_cache = v,
        .gate_sig = gate_sig,
        .out = out,
        .n_keys = 1025, // rows=4 -> first_keys=1022 < 1024 <= 1025 -> .split_p1_p2
        .scale = 0.0625,
        .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = p2_partials },
    };

    // Baseline valid for both slices.
    _ = try validatePlan1Slice(base_spec);
    _ = try validatePlan2Slice(base_spec);

    // Passing undefined dev/cache/enc proves every refusal happens BEFORE any PSO compile or dispatch encode.
    const dummy_dev: qs.Device = undefined;
    var dummy_cache: qs.PipelineCache = undefined;
    var dummy_enc: qs.Encoder = undefined;

    // 1. gate_sig at a 2-byte offset -> refused on Plan 1, Plan 2, and straddle before encoding anything.
    const gate_unaligned = makeDummyTensorOff(&.{ rows, HQ * HEAD_DIM }, .bfloat16, 8, 2);
    var s_gate_p1 = base_spec;
    s_gate_p1.n_keys = 128;
    s_gate_p1.gate_sig = gate_unaligned;
    try std.testing.expectError(error.InvalidShape, encodeOq4eDenseSdpaGate(dummy_dev, &dummy_cache, &dummy_enc, s_gate_p1));

    var s_gate_p2 = base_spec;
    s_gate_p2.n_keys = 1025;
    s_gate_p2.queries = makeDummyTensorOff(&.{ 1, HQ, 1, HEAD_DIM }, .bfloat16, 1, 0);
    s_gate_p2.gate_sig = makeDummyTensorOff(&.{ 1, HQ * HEAD_DIM }, .bfloat16, 8, 2);
    s_gate_p2.out = makeDummyTensorOff(&.{ 1, HQ * HEAD_DIM }, .bfloat16, 9, 0);
    try std.testing.expectError(error.InvalidShape, encodeOq4eDenseSdpaGate(dummy_dev, &dummy_cache, &dummy_enc, s_gate_p2));

    // 2. out at a 2-byte offset -> refused on Plan 1 and Plan 2 before encoding anything.
    var s_out_p1 = base_spec;
    s_out_p1.n_keys = 128;
    s_out_p1.out = makeDummyTensorOff(&.{ rows, HQ * HEAD_DIM }, .bfloat16, 9, 2);
    try std.testing.expectError(error.InvalidShape, encodeOq4eDenseSdpaGate(dummy_dev, &dummy_cache, &dummy_enc, s_out_p1));

    var s_out_p2 = s_gate_p2;
    s_out_p2.gate_sig = makeDummyTensorOff(&.{ 1, HQ * HEAD_DIM }, .bfloat16, 8, 0);
    s_out_p2.out = makeDummyTensorOff(&.{ 1, HQ * HEAD_DIM }, .bfloat16, 9, 2);
    try std.testing.expectError(error.InvalidShape, encodeOq4eDenseSdpaGate(dummy_dev, &dummy_cache, &dummy_enc, s_out_p2));

    // 3. p1_outs at a 4-byte offset (not 16B) -> refused by validator before encoding anything.
    var s_p1_unaligned = base_spec;
    s_p1_unaligned.n_keys = 128;
    s_p1_unaligned.scratch.p1_outs = makeDummyTensorOff(&.{ rows * HQ * 32 * HEAD_DIM }, .float32, 6, 4);
    try std.testing.expectError(error.InvalidShape, encodeOq4eDenseSdpaGate(dummy_dev, &dummy_cache, &dummy_enc, s_p1_unaligned));

    // 4. Straddle (.split_p1_p2) with valid Plan 1 and misaligned (2B) or missing p2_partials
    //    -> refuses up front before encoding Plan 1 (zero dispatches encoded).
    var s_straddle_bad_p2 = base_spec;
    s_straddle_bad_p2.scratch.p2_partials = makeDummyTensorOff(&.{ rows * HQ * TWO_PASS_BLOCKS * HEAD_DIM }, .bfloat16, 7, 2);
    try std.testing.expectError(error.InvalidShape, encodeOq4eDenseSdpaGate(dummy_dev, &dummy_cache, &dummy_enc, s_straddle_bad_p2));

    var s_straddle_null_p2 = base_spec;
    s_straddle_null_p2.scratch.p2_partials = null;
    try std.testing.expectError(error.InvalidShape, encodeOq4eDenseSdpaGate(dummy_dev, &dummy_cache, &dummy_enc, s_straddle_null_p2));
}
