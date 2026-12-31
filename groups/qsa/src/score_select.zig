// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for QSA NAX INT8 block scoring (`L263`)
//! and all 5 served packed MSD-radix top-K selection graphs (`L274`, `L51`, `L237`, `L308`, `L350`).
//!
//! ## Ordering contract
//! Callers MUST issue `enc.memoryBarrierBuffers()` before `encodeScoreI8` or `encodeSelectPacked`
//! whenever any input buffer (`q_q`, `q_s`, `pool_q`, `pool_s`, `scores`) was written earlier
//! in the same compute encoder.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const prep = @import("prep.zig");

const op_contract = qs.op_contract;

// ── 1. `QsaScoreI8NaxCore` (L263: `NSGVAL=4, K12_MODE=3, OUT_T=half`) ────────

pub const ScoreI8Spec = struct {
    /// `[1, 4, q_tot_rows, 128]` I8, row-contiguous, 16-byte aligned.
    q_q: qs.Tensor,
    /// `[4 * q_tot_rows]` F32, row-contiguous.
    q_s: qs.Tensor,
    /// `[1, nb, 128]` I8, row-contiguous, 16-byte aligned.
    pool_q: qs.Tensor,
    /// `[nb]` F32, row-contiguous.
    pool_s: qs.Tensor,
    /// `[1, rows, nb]` F16, row-contiguous, non-aliasing.
    out: qs.Tensor,
    q_row_off: u32 = 0,
    causal_off: i32 = 0,
    causal_ratio: i32 = @intCast(graphs.RATIO_SERVED),
    /// Block offset of a sliced `pool_q`/`pool_s` strip (`0` for unstriped calls).
    /// When `blk_off > 0`, allows signed `causal_off >= -blk_off * RATIO_SERVED` for strips starting inside a tile.
    blk_off: u32 = 0,
    /// Optional horizontal grid split override; 0 selects v1 `K12_MODE=3` (`target_tgs = 2048`).
    nsh_override: u32 = 0,
};

pub const ScoreI8Arg = enum(u8) { q_q, q_s, pool_q, pool_s, out };
pub const ScoreI8Dims = struct {
    q_tot_rows: u32,
    rows: u32,
    nb: u32,
    nsh: u32,
    ngrp: u32,
};

pub fn computeScoreI8Nsh(rows: u32, nb: u32) u32 {
    const ngrp: u32 = prep.ceilDiv(rows, 64);
    const nslab: u32 = prep.ceilDiv(nb, 32);
    var nsh: u32 = @max(@as(u32, 1), nslab / 32);
    const min_nsh: u32 = @max(@as(u32, 1), (2048 + ngrp - 1) / ngrp);
    if (nsh < min_nsh) nsh = min_nsh;
    if (nsh > nslab) nsh = nslab;
    return nsh;
}

const ScoreI8Opts = struct { q_row_off: u32, nsh_override: u32, causal_off: i32, causal_ratio: i32, blk_off: u32 = 0 };

fn validateScoreI8Dims(
    facts: *const op_contract.Facts(ScoreI8Arg),
    opts: ScoreI8Opts,
) op_contract.Error!op_contract.Need(ScoreI8Arg, ScoreI8Dims) {
    // Narrowed to the served Qwen4 L263 domain verified by `tests/qsa_served_gate.zig`,
    // preserving v1 `qsa.zig:2059,2120` refusal of `ratio <= 0` (`causal_ratio == 4`).
    // Allows `q_row_off >= 0` (checked against `q_row_off + rows <= q_tot_rows` below) for
    // bounded-scratch query sub-chunk tiling up to 1M context, and signed `causal_off >= -blk_off * 4`
    // only when `blk_off > 0` (striped pool slice starting inside a prompt tile).
    if (opts.nsh_override != 0) return error.InvalidShape;
    const min_causal: i64 = -@as(i64, opts.blk_off) * @as(i64, graphs.RATIO_SERVED);
    if (@as(i64, opts.causal_off) < min_causal) return error.InvalidShape;
    if (opts.causal_ratio != @as(i32, @intCast(graphs.RATIO_SERVED))) return error.InvalidShape;
    const qqf = facts.get(.q_q) orelse return error.InvalidShape;
    const qsf = facts.get(.q_s) orelse return error.InvalidShape;
    const pqf = facts.get(.pool_q) orelse return error.InvalidShape;
    const psf = facts.get(.pool_s) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;

    if (qqf.shape[0] != 1 or pqf.shape[0] != 1 or of.shape[0] != 1) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(qqf.shape[1]) != graphs.IDX_HEADS or
        try op_contract.checkedPosDimU32(qqf.shape[3]) != graphs.IDX_DIM) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(pqf.shape[2]) != graphs.IDX_DIM) return error.InvalidShape;

    const q_tot_rows = try op_contract.checkedPosDimU32(qqf.shape[2]);
    const nb = try op_contract.checkedPosDimU32(pqf.shape[1]);
    const rows = try op_contract.checkedPosDimU32(of.shape[1]);
    if (try op_contract.checkedPosDimU32(of.shape[2]) != nb) return error.InvalidShape;
    const row_end = std.math.add(u32, opts.q_row_off, rows) catch return error.InvalidShape;
    if (row_end > q_tot_rows) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(qsf.shape[0]) != graphs.IDX_HEADS * q_tot_rows) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(psf.shape[0]) != nb) return error.InvalidShape;

    // 16-byte `uint4` pool_q loads and MPP tensor loads require 16-byte aligned base offsets.
    if (!op_contract.isByteOffsetAligned(qqf, 16) or !op_contract.isByteOffsetAligned(pqf, 16)) {
        return error.InvalidShape;
    }

    const ngrp = prep.ceilDiv(rows, 64);
    const nslab = prep.ceilDiv(nb, 32);
    const nsh = if (opts.nsh_override > 0) @min(opts.nsh_override, nslab) else computeScoreI8Nsh(rows, nb);

    return .{
        .dims = .{ .q_tot_rows = q_tot_rows, .rows = rows, .nb = nb, .nsh = nsh, .ngrp = ngrp },
        .elems = .init(.{
            .q_q = try op_contract.checkedMulU64(try op_contract.checkedMulU64(graphs.IDX_HEADS, q_tot_rows), graphs.IDX_DIM),
            .q_s = try op_contract.checkedMulU64(graphs.IDX_HEADS, q_tot_rows),
            .pool_q = try op_contract.checkedMulU64(nb, graphs.IDX_DIM),
            .pool_s = nb,
            .out = try op_contract.checkedMulU64(rows, nb),
        }),
    };
}

/// Fail-closed contract for `qsa_score_i8_nax_nsg4_f16`.
/// Caller MUST issue `enc.memoryBarrierBuffers()` before `encodeScoreI8` whenever inputs were
/// written earlier in the same compute encoder.
pub const SCORE_I8_CONTRACT: op_contract.OpContract(ScoreI8Arg, prep.Route, ScoreI8Opts, ScoreI8Dims) = .{
    .args = .init(.{
        .q_q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .q_s = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .pool_q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .pool_s = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.float16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_score_i8_nax_nsg4_f16_metal_fn} }),
    .dims = validateScoreI8Dims,
};

pub const SCORE_I8_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.qsa_score_i8_nax_nsg4_f16_metal_fn,
    .msl_source = fusion_gen.qsa_score_i8_nax_nsg4_f16_metal_msl,
    .math_mode = fusion_gen.qsa_score_i8_nax_nsg4_f16_metal_math_mode,
};

/// Encodes `qsa_score_i8_nax_nsg4_f16` (Apple Metal 4.0 NAX). Caller MUST issue
/// `enc.memoryBarrierBuffers()` before this call whenever `q_q`/`q_s`/`pool_q`/`pool_s` were
/// written earlier in the same compute encoder, and again before `encodeSelectPacked` (and before
/// reusing `out` to avoid WAR races).
pub fn encodeScoreI8(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: ScoreI8Spec,
) prep.DispatchError!prep.DispatchResult {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) return error.UnsupportedOperation;
    const facts: op_contract.Facts(ScoreI8Arg) = .init(.{
        .q_q = spec.q_q.facts(),
        .q_s = spec.q_s.facts(),
        .pool_q = spec.pool_q.facts(),
        .pool_s = spec.pool_s.facts(),
        .out = spec.out.facts(),
    });
    const v = try op_contract.validate(&SCORE_I8_CONTRACT, .metal, &facts, .{
        .q_row_off = spec.q_row_off,
        .nsh_override = spec.nsh_override,
        .causal_off = spec.causal_off,
        .causal_ratio = spec.causal_ratio,
        .blk_off = spec.blk_off,
    });
    const pso = try cache.getOrCompileBundle(dev, SCORE_I8_BUNDLE);
    if (pso.simd_width != prep.SIMD_WIDTH or pso.max_tg_threads < 128) return error.OccupancyFloorFailed;

    const root = graphs.graph_qsa_score_i8_nax_nsg4_f16.single;
    const p: graphs.ScoreI8Params = .{
        .q_tot_rows = v.dims.q_tot_rows,
        .q_row_off = spec.q_row_off,
        .nb = v.dims.nb,
        .rows = v.dims.rows,
        .nsh = v.dims.nsh,
        .causal_off = spec.causal_off,
        .causal_ratio = spec.causal_ratio,
    };
    const grid = [3]u32{ v.dims.nsh, v.dims.ngrp, 1 };
    const tg = [3]u32{ 128, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.q_q, comptime prep.bufSlot(root, "q_q"));
    try enc.setTensorReadOnly(spec.q_s, comptime prep.bufSlot(root, "q_s"));
    try enc.setTensorReadOnly(spec.pool_q, comptime prep.bufSlot(root, "pool_q"));
    try enc.setTensorReadOnly(spec.pool_s, comptime prep.bufSlot(root, "pool_s"));
    try enc.setTensor(spec.out, comptime prep.bufSlot(root, "out"));
    try enc.setValue(graphs.ScoreI8Params, &p, comptime prep.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = prep.graphNameFromBundle(SCORE_I8_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = 4224 },
    };
}

// ── 2. `QsaSelectPackedCore` (ALL 5 served policies) ─────────────────────────

pub const SelectPackedPolicy = enum {
    f16_t512_k512_d8,
    f32_t512_k512_d11,
    f16_t128_k512_d8,
    f16_t512_k512_d11,

    pub fn dtype(self: SelectPackedPolicy) op_contract.DType {
        return switch (self) {
            .f16_t512_k512_d8, .f16_t128_k512_d8, .f16_t512_k512_d11 => .float16,
            .f32_t512_k512_d11 => .float32,
        };
    }

    pub fn config(self: SelectPackedPolicy) graphs.SelectPolicyConfig {
        return switch (self) {
            .f16_t512_k512_d8 => graphs.SELECT_F16_T512_K512_D8,
            .f32_t512_k512_d11 => graphs.SELECT_F32_T512_K512_D11,
            .f16_t128_k512_d8 => graphs.SELECT_F16_T128_K512_D8,
            .f16_t512_k512_d11 => graphs.SELECT_F16_T512_K512_D11,
        };
    }

    pub fn tgs(self: SelectPackedPolicy) u32 {
        return self.config().tgs;
    }

    pub fn topK(self: SelectPackedPolicy) u32 {
        return self.config().topk;
    }

    pub fn itemsThr(self: SelectPackedPolicy) u32 {
        return self.config().items_thr;
    }

    pub fn digits(self: SelectPackedPolicy) u32 {
        return self.config().digits;
    }

    pub fn smemBytes(self: SelectPackedPolicy) u32 {
        return switch (self) {
            .f16_t512_k512_d8 => comptime graphs.selectSmemBytes(graphs.SELECT_F16_T512_K512_D8.tgs, graphs.SELECT_F16_T512_K512_D8.digits),
            .f32_t512_k512_d11 => comptime graphs.selectSmemBytes(graphs.SELECT_F32_T512_K512_D11.tgs, graphs.SELECT_F32_T512_K512_D11.digits),
            .f16_t128_k512_d8 => comptime graphs.selectSmemBytes(graphs.SELECT_F16_T128_K512_D8.tgs, graphs.SELECT_F16_T128_K512_D8.digits),
            .f16_t512_k512_d11 => comptime graphs.selectSmemBytes(graphs.SELECT_F16_T512_K512_D11.tgs, graphs.SELECT_F16_T512_K512_D11.digits),
        };
    }

    pub fn bundle(self: SelectPackedPolicy) qs.KernelBundle {
        return switch (self) {
            .f16_t512_k512_d8 => .{
                .fn_name_z = fusion_gen.qsa_select_packed_f16_t512_k512_d8_metal_fn,
                .msl_source = fusion_gen.qsa_select_packed_f16_t512_k512_d8_metal_msl,
                .math_mode = fusion_gen.qsa_select_packed_f16_t512_k512_d8_metal_math_mode,
            },
            .f32_t512_k512_d11 => .{
                .fn_name_z = fusion_gen.qsa_select_packed_f32_t512_k512_d11_metal_fn,
                .msl_source = fusion_gen.qsa_select_packed_f32_t512_k512_d11_metal_msl,
                .math_mode = fusion_gen.qsa_select_packed_f32_t512_k512_d11_metal_math_mode,
            },
            .f16_t128_k512_d8 => .{
                .fn_name_z = fusion_gen.qsa_select_packed_f16_t128_k512_d8_metal_fn,
                .msl_source = fusion_gen.qsa_select_packed_f16_t128_k512_d8_metal_msl,
                .math_mode = fusion_gen.qsa_select_packed_f16_t128_k512_d8_metal_math_mode,
            },
            .f16_t512_k512_d11 => .{
                .fn_name_z = fusion_gen.qsa_select_packed_f16_t512_k512_d11_metal_fn,
                .msl_source = fusion_gen.qsa_select_packed_f16_t512_k512_d11_metal_msl,
                .math_mode = fusion_gen.qsa_select_packed_f16_t512_k512_d11_metal_math_mode,
            },
        };
    }
};

pub const SelectPackedSpec = struct {
    /// `[1, seq_len, nb]` F16 or F32 (matching `policy.dtype()`), row-contiguous.
    scores: qs.Tensor,
    /// `[1, seq_len, policy.topK()]` I32, row-contiguous, non-aliasing.
    ids: qs.Tensor,
    q_offset: i32,
    ratio: u32 = graphs.RATIO_SERVED,
    policy: SelectPackedPolicy,
};

pub const SelectPackedArg = enum(u8) { scores, ids };
pub const SelectPackedDims = struct {
    seq_len: u32,
    nb: u32,
};
const SelectPackedOpts = struct {
    policy: SelectPackedPolicy,
    q_offset: i32,
    ratio: u32,
};

fn validateSelectPackedDims(
    facts: *const op_contract.Facts(SelectPackedArg),
    opts: SelectPackedOpts,
) op_contract.Error!op_contract.Need(SelectPackedArg, SelectPackedDims) {
    if (opts.ratio != graphs.RATIO_SERVED or opts.q_offset < 0) return error.InvalidShape;
    const sf = facts.get(.scores) orelse return error.InvalidShape;
    const idf = facts.get(.ids) orelse return error.InvalidShape;

    if (sf.dtype != opts.policy.dtype()) return error.InvalidDType;
    if (sf.shape[0] != 1 or idf.shape[0] != 1) return error.InvalidShape;
    const seq_len = try op_contract.checkedPosDimU32(sf.shape[1]);
    const nb = try op_contract.checkedPosDimU32(sf.shape[2]);
    const topk = opts.policy.topK();
    if (try op_contract.checkedPosDimU32(idf.shape[1]) != seq_len or
        try op_contract.checkedPosDimU32(idf.shape[2]) != topk)
    {
        return error.InvalidShape;
    }
    // Preserve v1 `qsa.zig:2644` invariant `K = min(nb, block_topk)` and `qsa.zig:2667-2691`
    // policy windows (`DIGITS=8` only within `nb <= TGS * ITEMS_THR`).
    if (nb < topk) return error.InvalidShape;
    if (opts.policy.digits() == 8 and nb > opts.policy.tgs() * opts.policy.itemsThr()) {
        return error.InvalidShape;
    }

    return .{
        .dims = .{ .seq_len = seq_len, .nb = nb },
        .elems = .init(.{
            .scores = try op_contract.checkedMulU64(seq_len, nb),
            .ids = try op_contract.checkedMulU64(seq_len, opts.policy.topK()),
        }),
    };
}

/// Fail-closed contract covering all 5 served `QsaSelectPackedCore` policies.
/// Caller MUST issue `enc.memoryBarrierBuffers()` before `encodeSelectPacked` whenever `scores`
/// was written earlier in the same compute encoder.
pub const SELECT_PACKED_CONTRACT: op_contract.OpContract(SelectPackedArg, prep.Route, SelectPackedOpts, SelectPackedDims) = .{
    .args = .init(.{
        .scores = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.fromSlice(&.{ .float16, .float32 }), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ids = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        fusion_gen.qsa_select_packed_f16_t512_k512_d8_metal_fn,
        fusion_gen.qsa_select_packed_f32_t512_k512_d11_metal_fn,
        fusion_gen.qsa_select_packed_f16_t128_k512_d8_metal_fn,
        fusion_gen.qsa_select_packed_f16_t512_k512_d11_metal_fn,
    } }),
    .dims = validateSelectPackedDims,
};

/// Encodes `qsa_select_packed_*` for any of the 5 served radix policies. Caller MUST issue
/// `enc.memoryBarrierBuffers()` after `encodeScoreI8` before this call, and again before
/// `encodePrefillNaxI8Paired` or `encodeDecodeParts` (and before reusing `ids` to avoid WAR races).
pub fn encodeSelectPacked(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: SelectPackedSpec,
) prep.DispatchError!prep.DispatchResult {
    comptime {
        const roots = [_]fusion.tree.Root{
            graphs.graph_qsa_select_packed_f16_t512_k512_d8.single,
            graphs.graph_qsa_select_packed_f32_t512_k512_d11.single,
            graphs.graph_qsa_select_packed_f16_t128_k512_d8.single,
            graphs.graph_qsa_select_packed_f16_t512_k512_d11.single,
        };
        for (roots[1..]) |r| {
            if (prep.bufSlot(r, "scores") != prep.bufSlot(roots[0], "scores") or
                prep.bufSlot(r, "ids") != prep.bufSlot(roots[0], "ids") or
                prep.paramsSlot(r) != prep.paramsSlot(roots[0]))
            {
                @compileError("select_packed policy ABI layout mismatch");
            }
        }
    }
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(SelectPackedArg) = .init(.{
        .scores = spec.scores.facts(),
        .ids = spec.ids.facts(),
    });
    const v = try op_contract.validate(&SELECT_PACKED_CONTRACT, .metal, &facts, .{
        .policy = spec.policy,
        .q_offset = spec.q_offset,
        .ratio = spec.ratio,
    });
    const bundle = spec.policy.bundle();
    const tgs = spec.policy.tgs();
    const pso = try cache.getOrCompileBundle(dev, bundle);
    if (pso.simd_width != prep.SIMD_WIDTH or pso.max_tg_threads < tgs) return error.OccupancyFloorFailed;

    const root = graphs.graph_qsa_select_packed_f16_t512_k512_d8.single;
    const p: graphs.SelectPackedParams = .{
        .seq_len = v.dims.seq_len,
        .nb = v.dims.nb,
        .q_offset = spec.q_offset,
        .ratio = spec.ratio,
    };
    const grid = [3]u32{ 1, v.dims.seq_len, 1 };
    const tg = [3]u32{ tgs, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.scores, comptime prep.bufSlot(root, "scores"));
    try enc.setTensor(spec.ids, comptime prep.bufSlot(root, "ids"));
    try enc.setValue(graphs.SelectPackedParams, &p, comptime prep.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = prep.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = spec.policy.smemBytes() },
    };
}

// ── 3. `QsaSelectSplitLocalCore` + `QsaSelectSplitMergeCore` (16-way split) ─
//
// Single-owner switch policy backed by the M5 Ultra KGDAG `race: qsa select` microbenchmark
// (`llm-test-infra/microbench/races/qsa_select.zig`, `CHECK=1`, 42 shapes, all bit-identical,
// A-A noise < 0.5% in all 42 profiles, `kgdag_split_g16_d8` vs served `d11` on M5 Ultra):
//
//   Context   nb      M=1..15 speedup    Decision
//   --------  ------  -----------------  ------------------------------------------
//   64K       16,384  > 1.0x (all M)     16-way split (every M=1..15 wins)
//   128K      32,768  1.6x – 2.1x        16-way split
//   256K      65,536  2.4x – 3.0x        16-way split
//   512K     131,072  3.2x – 4.8x        16-way split
//   1M       258,048  4.1x – 6.0x        16-way split
//
// Rule: enable 16-way split iff `dtype == .float32`, `topk == 512`, `1 <= seq_len <= 15`, and
// `16,384 <= nb <= 262,144` (`64K..1M` tokens).
//   - `M in {1, 2, 4, 5, 8, 12, 15}` were directly raced; `M in {3, 6, 7, 9, 10, 11, 13, 14}`
//     are interpolated between adjacent measured `M` rows (all winning from `nb >= 16,384`).
//   - `float16` policies are NOT routed to split by `shouldUseSplitSelect` because the race above
//     measured `float32` only (keeping `float16` on single-TG until raced).
//   - Below `nb = 16,384` (< 64K tokens), the served single-TG kernel stays.

pub const SELECT_SPLIT_G: u32 = graphs.SELECT_SPLIT_G;
pub const SELECT_SPLIT_TOPK: u32 = graphs.SELECT_SPLIT_TOPK;
pub const SELECT_SPLIT_MIN_NB: u32 = 16_384;
pub const SELECT_SPLIT_MAX_NB: u32 = 262_144;
pub const SELECT_SPLIT_MAX_ROWS: u32 = 15;

/// Number of `int32` scratch elements required for `local_ids` (`[1, seq_len, 16 * 512]`).
pub fn splitLocalScratchElems(seq_len: u32) u64 {
    return @as(u64, seq_len) * @as(u64, SELECT_SPLIT_G) * @as(u64, SELECT_SPLIT_TOPK);
}

/// Single-owner switch rule: returns `true` iff 16-way split radix select strictly beats
/// single-TG `encodeSelectPacked` per the M5 Ultra `race: qsa select` table above.
/// Restricted to `.float32` (the raced score dtype) and `nb <= SELECT_SPLIT_MAX_NB` (1M context).
pub fn shouldUseSplitSelect(dtype: op_contract.DType, seq_len: u32, nb: u32, topk: u32) bool {
    return dtype == .float32 and
        topk == SELECT_SPLIT_TOPK and
        seq_len >= 1 and
        seq_len <= SELECT_SPLIT_MAX_ROWS and
        nb >= SELECT_SPLIT_MIN_NB and
        nb <= SELECT_SPLIT_MAX_NB;
}

pub const SelectSplitDType = enum {
    float32,
    float16,

    pub fn toContractDType(self: SelectSplitDType) op_contract.DType {
        return switch (self) {
            .float32 => .float32,
            .float16 => .float16,
        };
    }

    pub fn fromContractDType(dt: op_contract.DType) ?SelectSplitDType {
        return switch (dt) {
            .float32 => .float32,
            .float16 => .float16,
            else => null,
        };
    }

    pub fn localBundle(self: SelectSplitDType) qs.KernelBundle {
        return switch (self) {
            .float32 => .{
                .fn_name_z = fusion_gen.qsa_select_split_local_f32_g16_t512_k512_d8_metal_fn,
                .msl_source = fusion_gen.qsa_select_split_local_f32_g16_t512_k512_d8_metal_msl,
                .math_mode = fusion_gen.qsa_select_split_local_f32_g16_t512_k512_d8_metal_math_mode,
            },
            .float16 => .{
                .fn_name_z = fusion_gen.qsa_select_split_local_f16_g16_t512_k512_d8_metal_fn,
                .msl_source = fusion_gen.qsa_select_split_local_f16_g16_t512_k512_d8_metal_msl,
                .math_mode = fusion_gen.qsa_select_split_local_f16_g16_t512_k512_d8_metal_math_mode,
            },
        };
    }

    pub fn mergeBundle(self: SelectSplitDType) qs.KernelBundle {
        return switch (self) {
            .float32 => .{
                .fn_name_z = fusion_gen.qsa_select_split_merge_f32_g16_t1024_k512_d8_metal_fn,
                .msl_source = fusion_gen.qsa_select_split_merge_f32_g16_t1024_k512_d8_metal_msl,
                .math_mode = fusion_gen.qsa_select_split_merge_f32_g16_t1024_k512_d8_metal_math_mode,
            },
            .float16 => .{
                .fn_name_z = fusion_gen.qsa_select_split_merge_f16_g16_t1024_k512_d8_metal_fn,
                .msl_source = fusion_gen.qsa_select_split_merge_f16_g16_t1024_k512_d8_metal_msl,
                .math_mode = fusion_gen.qsa_select_split_merge_f16_g16_t1024_k512_d8_metal_math_mode,
            },
        };
    }
};

pub const SelectSplitLocalSpec = struct {
    /// `[1, seq_len, nb]` F32 or F16, row-contiguous.
    scores: qs.Tensor,
    /// `[1, seq_len, 16 * 512]` I32, row-contiguous, non-aliasing.
    local_ids: qs.Tensor,
    q_offset: i32,
    ratio: u32 = graphs.RATIO_SERVED,
};

pub const SelectSplitLocalArg = enum(u8) { scores, local_ids };
pub const SelectSplitLocalDims = struct {
    seq_len: u32,
    nb: u32,
    score_dt: SelectSplitDType,
};
const SelectSplitLocalOpts = struct {
    q_offset: i32,
    ratio: u32,
};

fn validateSelectSplitLocalDims(
    facts: *const op_contract.Facts(SelectSplitLocalArg),
    opts: SelectSplitLocalOpts,
) op_contract.Error!op_contract.Need(SelectSplitLocalArg, SelectSplitLocalDims) {
    if (opts.ratio != graphs.RATIO_SERVED or opts.q_offset < 0) return error.InvalidShape;
    const sf = facts.get(.scores) orelse return error.InvalidShape;
    const lf = facts.get(.local_ids) orelse return error.InvalidShape;

    const score_dt = SelectSplitDType.fromContractDType(sf.dtype) orelse return error.InvalidDType;
    if (sf.shape[0] != 1 or lf.shape[0] != 1) return error.InvalidShape;
    const seq_len = try op_contract.checkedPosDimU32(sf.shape[1]);
    const nb = try op_contract.checkedPosDimU32(sf.shape[2]);
    if (nb < SELECT_SPLIT_TOPK) return error.InvalidShape;
    const nc: u32 = SELECT_SPLIT_G * SELECT_SPLIT_TOPK;
    if (try op_contract.checkedPosDimU32(lf.shape[1]) != seq_len or
        try op_contract.checkedPosDimU32(lf.shape[2]) != nc)
    {
        return error.InvalidShape;
    }

    return .{
        .dims = .{ .seq_len = seq_len, .nb = nb, .score_dt = score_dt },
        .elems = .init(.{
            .scores = try op_contract.checkedMulU64(seq_len, nb),
            .local_ids = try op_contract.checkedMulU64(seq_len, nc),
        }),
    };
}

pub const SELECT_SPLIT_LOCAL_CONTRACT: op_contract.OpContract(SelectSplitLocalArg, prep.Route, SelectSplitLocalOpts, SelectSplitLocalDims) = .{
    .args = .init(.{
        .scores = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.fromSlice(&.{ .float16, .float32 }), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .local_ids = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        fusion_gen.qsa_select_split_local_f32_g16_t512_k512_d8_metal_fn,
        fusion_gen.qsa_select_split_local_f16_g16_t512_k512_d8_metal_fn,
    } }),
    .dims = validateSelectSplitLocalDims,
};

pub const SelectSplitMergeSpec = struct {
    /// `[1, seq_len, nb]` F32 or F16, row-contiguous.
    scores: qs.Tensor,
    /// `[1, seq_len, 16 * 512]` I32, row-contiguous, non-aliasing.
    local_ids: qs.Tensor,
    /// `[1, seq_len, 512]` I32, row-contiguous, non-aliasing.
    ids: qs.Tensor,
};

pub const SelectSplitMergeArg = enum(u8) { scores, local_ids, ids };
pub const SelectSplitMergeDims = struct {
    seq_len: u32,
    nb: u32,
    score_dt: SelectSplitDType,
};

fn validateSelectSplitMergeDims(
    facts: *const op_contract.Facts(SelectSplitMergeArg),
    _: void,
) op_contract.Error!op_contract.Need(SelectSplitMergeArg, SelectSplitMergeDims) {
    const sf = facts.get(.scores) orelse return error.InvalidShape;
    const lf = facts.get(.local_ids) orelse return error.InvalidShape;
    const idf = facts.get(.ids) orelse return error.InvalidShape;

    const score_dt = SelectSplitDType.fromContractDType(sf.dtype) orelse return error.InvalidDType;
    if (sf.shape[0] != 1 or lf.shape[0] != 1 or idf.shape[0] != 1) return error.InvalidShape;
    const seq_len = try op_contract.checkedPosDimU32(sf.shape[1]);
    const nb = try op_contract.checkedPosDimU32(sf.shape[2]);
    if (nb < SELECT_SPLIT_TOPK) return error.InvalidShape;
    const nc: u32 = SELECT_SPLIT_G * SELECT_SPLIT_TOPK;
    if (try op_contract.checkedPosDimU32(lf.shape[1]) != seq_len or
        try op_contract.checkedPosDimU32(lf.shape[2]) != nc)
    {
        return error.InvalidShape;
    }
    if (try op_contract.checkedPosDimU32(idf.shape[1]) != seq_len or
        try op_contract.checkedPosDimU32(idf.shape[2]) != SELECT_SPLIT_TOPK)
    {
        return error.InvalidShape;
    }

    return .{
        .dims = .{ .seq_len = seq_len, .nb = nb, .score_dt = score_dt },
        .elems = .init(.{
            .scores = try op_contract.checkedMulU64(seq_len, nb),
            .local_ids = try op_contract.checkedMulU64(seq_len, nc),
            .ids = try op_contract.checkedMulU64(seq_len, SELECT_SPLIT_TOPK),
        }),
    };
}

pub const SELECT_SPLIT_MERGE_CONTRACT: op_contract.OpContract(SelectSplitMergeArg, prep.Route, void, SelectSplitMergeDims) = .{
    .args = .init(.{
        .scores = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.fromSlice(&.{ .float16, .float32 }), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .local_ids = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ids = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        fusion_gen.qsa_select_split_merge_f32_g16_t1024_k512_d8_metal_fn,
        fusion_gen.qsa_select_split_merge_f16_g16_t1024_k512_d8_metal_fn,
    } }),
    .dims = validateSelectSplitMergeDims,
};

fn encodeSelectSplitLocalInner(
    dev: qs.Device,
    pso_override: ?qs.Pipeline,
    cache: ?*qs.PipelineCache,
    enc: *qs.Encoder,
    spec: SelectSplitLocalSpec,
) prep.DispatchError!prep.DispatchResult {
    comptime {
        const r0 = graphs.graph_qsa_select_split_local_f32_g16_t512_k512_d8.single;
        const r1 = graphs.graph_qsa_select_split_local_f16_g16_t512_k512_d8.single;
        if (prep.bufSlot(r0, "scores") != prep.bufSlot(r1, "scores") or
            prep.bufSlot(r0, "local_ids") != prep.bufSlot(r1, "local_ids") or
            prep.paramsSlot(r0) != prep.paramsSlot(r1))
        {
            @compileError("select_split_local ABI layout mismatch");
        }
    }
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(SelectSplitLocalArg) = .init(.{
        .scores = spec.scores.facts(),
        .local_ids = spec.local_ids.facts(),
    });
    const v = try op_contract.validate(&SELECT_SPLIT_LOCAL_CONTRACT, .metal, &facts, .{
        .q_offset = spec.q_offset,
        .ratio = spec.ratio,
    });
    const bundle = v.dims.score_dt.localBundle();
    const pso = pso_override orelse try cache.?.getOrCompileBundle(dev, bundle);
    if (pso.simd_width != prep.SIMD_WIDTH or pso.max_tg_threads < graphs.SELECT_SPLIT_LOCAL_TGS) {
        return error.OccupancyFloorFailed;
    }

    const root = graphs.graph_qsa_select_split_local_f32_g16_t512_k512_d8.single;
    const p: graphs.SelectSplitLocalParams = .{
        .seq_len = v.dims.seq_len,
        .nb = v.dims.nb,
        .q_offset = spec.q_offset,
        .ratio = spec.ratio,
    };
    const grid = [3]u32{ SELECT_SPLIT_G, v.dims.seq_len, 1 };
    const tg = [3]u32{ graphs.SELECT_SPLIT_LOCAL_TGS, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.scores, comptime prep.bufSlot(root, "scores"));
    try enc.setTensor(spec.local_ids, comptime prep.bufSlot(root, "local_ids"));
    try enc.setValue(graphs.SelectSplitLocalParams, &p, comptime prep.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = prep.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = comptime graphs.selectSplitLocalSmemBytes(),
        },
    };
}

/// Encodes Stage 1 (`qsa_select_split_local_*`, 16 slice TGs per query row).
/// Caller MUST issue `enc.memoryBarrierBuffers()` before this call whenever `scores` was written
/// earlier in the same compute encoder, and again before `encodeSelectSplitMerge`.
pub fn encodeSelectSplitLocal(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: SelectSplitLocalSpec,
) prep.DispatchError!prep.DispatchResult {
    return encodeSelectSplitLocalInner(dev, null, cache, enc, spec);
}

/// Encodes Stage 1 with an explicit precompiled PSO (used by live shader-mutant gates).
pub fn encodeSelectSplitLocalWithPso(
    dev: qs.Device,
    pso: qs.Pipeline,
    enc: *qs.Encoder,
    spec: SelectSplitLocalSpec,
) prep.DispatchError!prep.DispatchResult {
    return encodeSelectSplitLocalInner(dev, pso, null, enc, spec);
}

fn encodeSelectSplitMergeInner(
    dev: qs.Device,
    pso_override: ?qs.Pipeline,
    cache: ?*qs.PipelineCache,
    enc: *qs.Encoder,
    spec: SelectSplitMergeSpec,
) prep.DispatchError!prep.DispatchResult {
    comptime {
        const r0 = graphs.graph_qsa_select_split_merge_f32_g16_t1024_k512_d8.single;
        const r1 = graphs.graph_qsa_select_split_merge_f16_g16_t1024_k512_d8.single;
        if (prep.bufSlot(r0, "scores") != prep.bufSlot(r1, "scores") or
            prep.bufSlot(r0, "local_ids") != prep.bufSlot(r1, "local_ids") or
            prep.bufSlot(r0, "ids") != prep.bufSlot(r1, "ids") or
            prep.paramsSlot(r0) != prep.paramsSlot(r1))
        {
            @compileError("select_split_merge ABI layout mismatch");
        }
    }
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(SelectSplitMergeArg) = .init(.{
        .scores = spec.scores.facts(),
        .local_ids = spec.local_ids.facts(),
        .ids = spec.ids.facts(),
    });
    const v = try op_contract.validate(&SELECT_SPLIT_MERGE_CONTRACT, .metal, &facts, {});
    const bundle = v.dims.score_dt.mergeBundle();
    const pso = pso_override orelse try cache.?.getOrCompileBundle(dev, bundle);
    if (pso.simd_width != prep.SIMD_WIDTH or pso.max_tg_threads < graphs.SELECT_SPLIT_MERGE_TGS) {
        return error.OccupancyFloorFailed;
    }

    const root = graphs.graph_qsa_select_split_merge_f32_g16_t1024_k512_d8.single;
    const p: graphs.SelectSplitMergeParams = .{
        .seq_len = v.dims.seq_len,
        .nb = v.dims.nb,
    };
    const grid = [3]u32{ 1, v.dims.seq_len, 1 };
    const tg = [3]u32{ graphs.SELECT_SPLIT_MERGE_TGS, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.scores, comptime prep.bufSlot(root, "scores"));
    try enc.setTensorReadOnly(spec.local_ids, comptime prep.bufSlot(root, "local_ids"));
    try enc.setTensor(spec.ids, comptime prep.bufSlot(root, "ids"));
    try enc.setValue(graphs.SelectSplitMergeParams, &p, comptime prep.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = prep.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = comptime graphs.selectSplitMergeSmemBytes(),
        },
    };
}

/// Encodes Stage 2 (`qsa_select_split_merge_*`, 1024 threads per query row).
///
/// Precondition: `local_ids` MUST have been populated by a preceding `encodeSelectSplitLocal` for
/// the exact same `(seq_len, nb)` separated by `enc.memoryBarrierBuffers()`. Stage 2 gathers
/// `scores[local_ids[i]]` directly for non-sentinel entries without re-checking bounds on stale
/// scratch contents. Callers should prefer `encodeSelectSplit` or `encodeSelectAuto`.
/// Caller MUST also issue `enc.memoryBarrierBuffers()` after this call before any downstream SDPA
/// kernel reads `ids`.
pub fn encodeSelectSplitMerge(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: SelectSplitMergeSpec,
) prep.DispatchError!prep.DispatchResult {
    return encodeSelectSplitMergeInner(dev, null, cache, enc, spec);
}

/// Encodes Stage 2 with an explicit precompiled PSO (used by live shader-mutant gates).
pub fn encodeSelectSplitMergeWithPso(
    dev: qs.Device,
    pso: qs.Pipeline,
    enc: *qs.Encoder,
    spec: SelectSplitMergeSpec,
) prep.DispatchError!prep.DispatchResult {
    return encodeSelectSplitMergeInner(dev, pso, null, enc, spec);
}

pub const SelectSplitSpec = struct {
    /// `[1, seq_len, nb]` F32 or F16, row-contiguous.
    scores: qs.Tensor,
    /// `[1, seq_len, 16 * 512]` I32, row-contiguous, non-aliasing scratch.
    local_ids: qs.Tensor,
    /// `[1, seq_len, 512]` I32, row-contiguous, non-aliasing output.
    ids: qs.Tensor,
    q_offset: i32,
    ratio: u32 = graphs.RATIO_SERVED,
};

/// Encodes the full 16-way split radix select (Stage 1 Local -> buffer barrier -> Stage 2 Merge).
/// Caller MUST issue `enc.memoryBarrierBuffers()` before this call whenever `scores` was written
/// earlier in the same compute encoder, and again before reading `ids`.
pub fn encodeSelectSplit(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: SelectSplitSpec,
) prep.DispatchError!prep.DispatchResult {
    _ = try encodeSelectSplitLocal(dev, cache, enc, .{
        .scores = spec.scores,
        .local_ids = spec.local_ids,
        .q_offset = spec.q_offset,
        .ratio = spec.ratio,
    });
    enc.memoryBarrierBuffers();
    return encodeSelectSplitMerge(dev, cache, enc, .{
        .scores = spec.scores,
        .local_ids = spec.local_ids,
        .ids = spec.ids,
    });
}

pub const SelectAutoSpec = struct {
    /// `[1, seq_len, nb]` F16 or F32 (matching `policy.dtype()`), row-contiguous.
    scores: qs.Tensor,
    /// `[1, seq_len, policy.topK()]` I32, row-contiguous, non-aliasing output.
    ids: qs.Tensor,
    /// Optional `[1, seq_len, 16 * 512]` I32 scratch required whenever `shouldUseSplitSelect` is true.
    /// Fails closed with `error.InvalidShape` if omitted on a split-eligible shape.
    local_ids: ?qs.Tensor = null,
    q_offset: i32,
    ratio: u32 = graphs.RATIO_SERVED,
    policy: SelectPackedPolicy,
};

pub const SelectAutoResult = struct {
    used_split: bool,
    dispatch: prep.DispatchResult,
};

/// Single-owner QSA block selection entrypoint for decode, tree verify, and prefill.
/// Always validates `SELECT_PACKED_CONTRACT` first (fail-closed on bad policy/dtype/window such as
/// `.f16_t128_k512_d8` with `nb > 4096`), then consults `shouldUseSplitSelect`:
///   - When true (`dtype == .float32`, `topk == 512`, `1 <= seq_len <= 15`, `16,384 <= nb <= 262,144`):
///     dispatches 16-way split select (`encodeSelectSplit`, failing closed if `local_ids == null`).
///   - Otherwise (including `< 64K` `nb < 16,384`, all `float16` policies, and all `seq_len >= 16` prefill
///     chunks): dispatches the served single-TG `encodeSelectPacked`.
pub fn encodeSelectAuto(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: SelectAutoSpec,
) prep.DispatchError!SelectAutoResult {
    // Validate the packed contract FIRST so routing can never fail-open past a packed policy check.
    const packed_facts: op_contract.Facts(SelectPackedArg) = .init(.{
        .scores = spec.scores.facts(),
        .ids = spec.ids.facts(),
    });
    const pv = try op_contract.validate(&SELECT_PACKED_CONTRACT, .metal, &packed_facts, .{
        .policy = spec.policy,
        .q_offset = spec.q_offset,
        .ratio = spec.ratio,
    });

    if (shouldUseSplitSelect(spec.policy.dtype(), pv.dims.seq_len, pv.dims.nb, spec.policy.topK())) {
        const local_ids = spec.local_ids orelse return error.InvalidShape;
        const disp = try encodeSelectSplit(dev, cache, enc, .{
            .scores = spec.scores,
            .local_ids = local_ids,
            .ids = spec.ids,
            .q_offset = spec.q_offset,
            .ratio = spec.ratio,
        });
        return .{ .used_split = true, .dispatch = disp };
    }

    const disp = try encodeSelectPacked(dev, cache, enc, .{
        .scores = spec.scores,
        .ids = spec.ids,
        .q_offset = spec.q_offset,
        .ratio = spec.ratio,
        .policy = spec.policy,
    });
    return .{ .used_split = false, .dispatch = disp };
}

// ── 4. Prefill 8,192-block Striped Score + Select + Hierarchical Merge ──────

pub const SELECT_STRIP_WIDTH: u32 = 8_192;
pub const SELECT_STRIP_MAX_SLOTS: u32 = SELECT_SPLIT_G; // 16
pub const SELECT_STRIP_CARRY_SLOTS: u32 = 2;
pub const SELECT_STRIP_MAX_STRIPS: u32 = SELECT_STRIP_MAX_SLOTS * SELECT_STRIP_CARRY_SLOTS; // 32 (262,144 blocks = 1M tokens)
pub const SELECT_STRIP_MAX_NB: u32 = SELECT_STRIP_WIDTH * SELECT_STRIP_MAX_STRIPS;

pub const SELECT_PACKED_STRIP_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.qsa_select_packed_strip_f16_t512_k512_d8_metal_fn,
    .msl_source = fusion_gen.qsa_select_packed_strip_f16_t512_k512_d8_metal_msl,
    .math_mode = fusion_gen.qsa_select_packed_strip_f16_t512_k512_d8_metal_math_mode,
};

pub const SELECT_STRIP_MERGE_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.qsa_select_strip_merge_f16_g16_t1024_k512_d8_metal_fn,
    .msl_source = fusion_gen.qsa_select_strip_merge_f16_g16_t1024_k512_d8_metal_msl,
    .math_mode = fusion_gen.qsa_select_strip_merge_f16_g16_t1024_k512_d8_metal_math_mode,
};

pub const SELECT_STRIP_MERGE_CARRY_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.qsa_select_strip_merge_carry_f16_g16_t1024_k512_d8_metal_fn,
    .msl_source = fusion_gen.qsa_select_strip_merge_carry_f16_g16_t1024_k512_d8_metal_msl,
    .math_mode = fusion_gen.qsa_select_strip_merge_carry_f16_g16_t1024_k512_d8_metal_math_mode,
};

pub const SelectPackedStripSpec = struct {
    /// `[1, seq_len, nb]` F16 (`nb <= 8192`).
    scores: qs.Tensor,
    /// `[1, seq_len, num_slots * 512]` I32, non-aliasing.
    strip_ids: qs.Tensor,
    /// `[1, seq_len, num_slots * 512]` F16 (stores raw canonical `ord_f16` `u16` bits), non-aliasing.
    strip_ords: qs.Tensor,
    q_offset: i32,
    ratio: u32 = graphs.RATIO_SERVED,
    blk_off: u32,
    slot_idx: u32,
    num_slots: u32 = SELECT_STRIP_MAX_SLOTS,
};

pub const SelectPackedStripArg = enum(u8) { scores, strip_ids, strip_ords };
pub const SelectPackedStripDims = struct { seq_len: u32, nb: u32 };
const SelectPackedStripOpts = struct {
    q_offset: i32,
    ratio: u32,
    blk_off: u32,
    slot_idx: u32,
    num_slots: u32,
};

fn validateSelectPackedStripDims(
    facts: *const op_contract.Facts(SelectPackedStripArg),
    opts: SelectPackedStripOpts,
) op_contract.Error!op_contract.Need(SelectPackedStripArg, SelectPackedStripDims) {
    if (opts.ratio != graphs.RATIO_SERVED or opts.q_offset < 0) return error.InvalidShape;
    if (opts.num_slots == 0 or opts.num_slots > SELECT_STRIP_MAX_SLOTS or opts.slot_idx >= opts.num_slots) {
        return error.InvalidShape;
    }
    const sf = facts.get(.scores) orelse return error.InvalidShape;
    const idf = facts.get(.strip_ids) orelse return error.InvalidShape;
    const ordf = facts.get(.strip_ords) orelse return error.InvalidShape;
    if (sf.shape[0] != 1 or idf.shape[0] != 1 or ordf.shape[0] != 1) return error.InvalidShape;
    const seq_len = try op_contract.checkedPosDimU32(sf.shape[1]);
    const nb = try op_contract.checkedPosDimU32(sf.shape[2]);
    if (nb > SELECT_STRIP_WIDTH) return error.InvalidShape;
    if (@as(u64, opts.blk_off) + @as(u64, nb) > SELECT_STRIP_MAX_NB) return error.InvalidShape;
    const width_exp: u32 = opts.num_slots * SELECT_SPLIT_TOPK;
    if (try op_contract.checkedPosDimU32(idf.shape[1]) != seq_len or
        try op_contract.checkedPosDimU32(idf.shape[2]) != width_exp) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(ordf.shape[1]) != seq_len or
        try op_contract.checkedPosDimU32(ordf.shape[2]) != width_exp) return error.InvalidShape;
    const out_elems = try op_contract.checkedMulU64(seq_len, width_exp);
    return .{
        .dims = .{ .seq_len = seq_len, .nb = nb },
        .elems = .init(.{
            .scores = try op_contract.checkedMulU64(seq_len, nb),
            .strip_ids = out_elems,
            .strip_ords = out_elems,
        }),
    };
}

pub const SELECT_PACKED_STRIP_CONTRACT: op_contract.OpContract(SelectPackedStripArg, prep.Route, SelectPackedStripOpts, SelectPackedStripDims) = .{
    .args = .init(.{
        .scores = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.float16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .strip_ids = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .strip_ords = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.float16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_select_packed_strip_f16_t512_k512_d8_metal_fn} }),
    .dims = validateSelectPackedStripDims,
};

pub fn encodeSelectPackedStrip(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: SelectPackedStripSpec,
) prep.DispatchError!prep.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(SelectPackedStripArg) = .init(.{
        .scores = spec.scores.facts(),
        .strip_ids = spec.strip_ids.facts(),
        .strip_ords = spec.strip_ords.facts(),
    });
    const v = try op_contract.validate(&SELECT_PACKED_STRIP_CONTRACT, .metal, &facts, .{
        .q_offset = spec.q_offset,
        .ratio = spec.ratio,
        .blk_off = spec.blk_off,
        .slot_idx = spec.slot_idx,
        .num_slots = spec.num_slots,
    });
    const tgs = graphs.SELECT_F16_T512_K512_D8.tgs;
    const pso = try cache.getOrCompileBundle(dev, SELECT_PACKED_STRIP_BUNDLE);
    if (pso.simd_width != prep.SIMD_WIDTH or pso.max_tg_threads < tgs) return error.OccupancyFloorFailed;

    const root = graphs.graph_qsa_select_packed_strip_f16_t512_k512_d8.single;
    const p: graphs.SelectPackedStripParams = .{
        .seq_len = v.dims.seq_len,
        .nb = v.dims.nb,
        .q_offset = spec.q_offset,
        .ratio = spec.ratio,
        .blk_off = spec.blk_off,
        .slot_idx = spec.slot_idx,
        .num_slots = spec.num_slots,
    };
    const grid = [3]u32{ 1, v.dims.seq_len, 1 };
    const tg = [3]u32{ tgs, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.scores, comptime prep.bufSlot(root, "scores"));
    try enc.setTensor(spec.strip_ids, comptime prep.bufSlot(root, "ids"));
    try enc.setTensor(spec.strip_ords, comptime prep.bufSlot(root, "strip_ords"));
    try enc.setValue(graphs.SelectPackedStripParams, &p, comptime prep.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = prep.graphNameFromBundle(SELECT_PACKED_STRIP_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = graphs.selectSmemBytes(tgs, graphs.SELECT_F16_T512_K512_D8.digits),
        },
    };
}

pub const SelectStripMergeSpec = struct {
    strip_ids: qs.Tensor,
    strip_ords: qs.Tensor,
    /// `[1, seq_len, 512]` I32 output.
    ids: qs.Tensor,
    active_strips: u32,
    in_num_slots: u32,
};

pub const SelectStripMergeArg = enum(u8) { strip_ids, strip_ords, ids };
pub const SelectStripMergeDims = struct { seq_len: u32 };
const SelectStripMergeOpts = struct { active_strips: u32, in_num_slots: u32 };

fn validateSelectStripMergeDims(
    facts: *const op_contract.Facts(SelectStripMergeArg),
    opts: SelectStripMergeOpts,
) op_contract.Error!op_contract.Need(SelectStripMergeArg, SelectStripMergeDims) {
    if (opts.in_num_slots == 0 or opts.in_num_slots > SELECT_STRIP_MAX_SLOTS or
        opts.active_strips == 0 or opts.active_strips > opts.in_num_slots)
    {
        return error.InvalidShape;
    }
    const idf = facts.get(.strip_ids) orelse return error.InvalidShape;
    const ordf = facts.get(.strip_ords) orelse return error.InvalidShape;
    const of = facts.get(.ids) orelse return error.InvalidShape;
    if (idf.shape[0] != 1 or ordf.shape[0] != 1 or of.shape[0] != 1) return error.InvalidShape;
    const seq_len = try op_contract.checkedPosDimU32(idf.shape[1]);
    const in_w: u32 = opts.in_num_slots * SELECT_SPLIT_TOPK;
    if (try op_contract.checkedPosDimU32(idf.shape[2]) != in_w) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(ordf.shape[1]) != seq_len or
        try op_contract.checkedPosDimU32(ordf.shape[2]) != in_w) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(of.shape[1]) != seq_len or
        try op_contract.checkedPosDimU32(of.shape[2]) != SELECT_SPLIT_TOPK) return error.InvalidShape;
    // Direct-ord merge loads `int4` ids (16 B) and `ushort4` ords (8 B).
    if (!op_contract.isByteOffsetAligned(idf, 16) or !op_contract.isByteOffsetAligned(ordf, 8)) {
        return error.InvalidShape;
    }
    const in_elems = try op_contract.checkedMulU64(seq_len, in_w);
    return .{
        .dims = .{ .seq_len = seq_len },
        .elems = .init(.{
            .strip_ids = in_elems,
            .strip_ords = in_elems,
            .ids = try op_contract.checkedMulU64(seq_len, SELECT_SPLIT_TOPK),
        }),
    };
}

pub const SELECT_STRIP_MERGE_CONTRACT: op_contract.OpContract(SelectStripMergeArg, prep.Route, SelectStripMergeOpts, SelectStripMergeDims) = .{
    .args = .init(.{
        .strip_ids = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .strip_ords = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.float16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ids = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_select_strip_merge_f16_g16_t1024_k512_d8_metal_fn} }),
    .dims = validateSelectStripMergeDims,
};

pub fn encodeSelectStripMerge(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: SelectStripMergeSpec,
) prep.DispatchError!prep.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(SelectStripMergeArg) = .init(.{
        .strip_ids = spec.strip_ids.facts(),
        .strip_ords = spec.strip_ords.facts(),
        .ids = spec.ids.facts(),
    });
    const v = try op_contract.validate(&SELECT_STRIP_MERGE_CONTRACT, .metal, &facts, .{
        .active_strips = spec.active_strips,
        .in_num_slots = spec.in_num_slots,
    });
    const tgs = graphs.SELECT_SPLIT_MERGE_TGS;
    const pso = try cache.getOrCompileBundle(dev, SELECT_STRIP_MERGE_BUNDLE);
    if (pso.simd_width != prep.SIMD_WIDTH or pso.max_tg_threads < tgs) return error.OccupancyFloorFailed;

    const root = graphs.graph_qsa_select_strip_merge_f16_g16_t1024_k512_d8.single;
    const p: graphs.SelectStripMergeParams = .{
        .seq_len = v.dims.seq_len,
        .active_strips = spec.active_strips,
        .in_num_slots = spec.in_num_slots,
    };
    const grid = [3]u32{ 1, v.dims.seq_len, 1 };
    const tg = [3]u32{ tgs, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.strip_ids, comptime prep.bufSlot(root, "strip_ids"));
    try enc.setTensorReadOnly(spec.strip_ords, comptime prep.bufSlot(root, "strip_ords"));
    try enc.setTensor(spec.ids, comptime prep.bufSlot(root, "ids"));
    try enc.setValue(graphs.SelectStripMergeParams, &p, comptime prep.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = prep.graphNameFromBundle(SELECT_STRIP_MERGE_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = graphs.selectSplitMergeSmemBytes(),
        },
    };
}

pub const SelectStripMergeCarrySpec = struct {
    strip_ids: qs.Tensor,
    strip_ords: qs.Tensor,
    carry_ids: qs.Tensor,
    carry_ords: qs.Tensor,
    active_strips: u32,
    in_num_slots: u32,
    out_slot: u32,
    out_num_slots: u32 = SELECT_STRIP_CARRY_SLOTS,
};

pub const SelectStripMergeCarryArg = enum(u8) { strip_ids, strip_ords, carry_ids, carry_ords };
const SelectStripMergeCarryOpts = struct {
    active_strips: u32,
    in_num_slots: u32,
    out_slot: u32,
    out_num_slots: u32,
};

fn validateSelectStripMergeCarryDims(
    facts: *const op_contract.Facts(SelectStripMergeCarryArg),
    opts: SelectStripMergeCarryOpts,
) op_contract.Error!op_contract.Need(SelectStripMergeCarryArg, SelectStripMergeDims) {
    if (opts.in_num_slots == 0 or opts.in_num_slots > SELECT_STRIP_MAX_SLOTS or
        opts.active_strips == 0 or opts.active_strips > opts.in_num_slots)
    {
        return error.InvalidShape;
    }
    if (opts.out_num_slots == 0 or opts.out_num_slots > SELECT_STRIP_MAX_SLOTS or opts.out_slot >= opts.out_num_slots) {
        return error.InvalidShape;
    }
    const idf = facts.get(.strip_ids) orelse return error.InvalidShape;
    const ordf = facts.get(.strip_ords) orelse return error.InvalidShape;
    const cidf = facts.get(.carry_ids) orelse return error.InvalidShape;
    const cordf = facts.get(.carry_ords) orelse return error.InvalidShape;
    if (idf.shape[0] != 1 or ordf.shape[0] != 1 or cidf.shape[0] != 1 or cordf.shape[0] != 1) return error.InvalidShape;
    const seq_len = try op_contract.checkedPosDimU32(idf.shape[1]);
    const in_w: u32 = opts.in_num_slots * SELECT_SPLIT_TOPK;
    const out_w: u32 = opts.out_num_slots * SELECT_SPLIT_TOPK;
    if (try op_contract.checkedPosDimU32(idf.shape[2]) != in_w) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(ordf.shape[1]) != seq_len or
        try op_contract.checkedPosDimU32(ordf.shape[2]) != in_w) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(cidf.shape[1]) != seq_len or
        try op_contract.checkedPosDimU32(cidf.shape[2]) != out_w) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(cordf.shape[1]) != seq_len or
        try op_contract.checkedPosDimU32(cordf.shape[2]) != out_w) return error.InvalidShape;
    // Direct-ord carry merge loads `int4` ids (16 B) and `ushort4` ords (8 B), and writes carry lists.
    if (!op_contract.isByteOffsetAligned(idf, 16) or
        !op_contract.isByteOffsetAligned(ordf, 8) or
        !op_contract.isByteOffsetAligned(cidf, 16) or
        !op_contract.isByteOffsetAligned(cordf, 8))
    {
        return error.InvalidShape;
    }
    const in_elems = try op_contract.checkedMulU64(seq_len, in_w);
    const out_elems = try op_contract.checkedMulU64(seq_len, out_w);
    return .{
        .dims = .{ .seq_len = seq_len },
        .elems = .init(.{
            .strip_ids = in_elems,
            .strip_ords = in_elems,
            .carry_ids = out_elems,
            .carry_ords = out_elems,
        }),
    };
}

pub const SELECT_STRIP_MERGE_CARRY_CONTRACT: op_contract.OpContract(SelectStripMergeCarryArg, prep.Route, SelectStripMergeCarryOpts, SelectStripMergeDims) = .{
    .args = .init(.{
        .strip_ids = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .strip_ords = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.float16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .carry_ids = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .carry_ords = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.float16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_select_strip_merge_carry_f16_g16_t1024_k512_d8_metal_fn} }),
    .dims = validateSelectStripMergeCarryDims,
};

pub fn encodeSelectStripMergeCarry(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: SelectStripMergeCarrySpec,
) prep.DispatchError!prep.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(SelectStripMergeCarryArg) = .init(.{
        .strip_ids = spec.strip_ids.facts(),
        .strip_ords = spec.strip_ords.facts(),
        .carry_ids = spec.carry_ids.facts(),
        .carry_ords = spec.carry_ords.facts(),
    });
    const v = try op_contract.validate(&SELECT_STRIP_MERGE_CARRY_CONTRACT, .metal, &facts, .{
        .active_strips = spec.active_strips,
        .in_num_slots = spec.in_num_slots,
        .out_slot = spec.out_slot,
        .out_num_slots = spec.out_num_slots,
    });
    const tgs = graphs.SELECT_SPLIT_MERGE_TGS;
    const pso = try cache.getOrCompileBundle(dev, SELECT_STRIP_MERGE_CARRY_BUNDLE);
    if (pso.simd_width != prep.SIMD_WIDTH or pso.max_tg_threads < tgs) return error.OccupancyFloorFailed;

    const root = graphs.graph_qsa_select_strip_merge_carry_f16_g16_t1024_k512_d8.single;
    const p: graphs.SelectStripMergeCarryParams = .{
        .seq_len = v.dims.seq_len,
        .active_strips = spec.active_strips,
        .in_num_slots = spec.in_num_slots,
        .out_slot = spec.out_slot,
        .out_num_slots = spec.out_num_slots,
    };
    const grid = [3]u32{ 1, v.dims.seq_len, 1 };
    const tg = [3]u32{ tgs, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.strip_ids, comptime prep.bufSlot(root, "strip_ids"));
    try enc.setTensorReadOnly(spec.strip_ords, comptime prep.bufSlot(root, "strip_ords"));
    try enc.setTensor(spec.carry_ids, comptime prep.bufSlot(root, "carry_ids"));
    try enc.setTensor(spec.carry_ords, comptime prep.bufSlot(root, "carry_ords"));
    try enc.setValue(graphs.SelectStripMergeCarryParams, &p, comptime prep.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = prep.graphNameFromBundle(SELECT_STRIP_MERGE_CARRY_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = graphs.selectSplitMergeSmemBytes(),
        },
    };
}

pub const ScoreSelectStripedSpec = struct {
    /// `[1, 4, q_tot_rows, 128]` I8.
    q_q: qs.Tensor,
    /// `[4 * q_tot_rows]` F32.
    q_s: qs.Tensor,
    /// `[1, nb_total, 128]` I8 (`nb_total <= 262,144`).
    pool_q: qs.Tensor,
    /// `[nb_total]` F32.
    pool_s: qs.Tensor,
    /// Scratch buffer holding at least `rows * min(nb_total, 8192)` F16 elements.
    scores_strip_buf: qs.Tensor,
    /// `[1, rows, 16 * 512]` I32 scratch.
    strip_ids: qs.Tensor,
    /// `[1, rows, 16 * 512]` F16 scratch.
    strip_ords: qs.Tensor,
    /// Optional `[1, rows, 2 * 512]` I32 carry scratch (required when active strips > 16).
    carry_ids: ?qs.Tensor = null,
    /// Optional `[1, rows, 2 * 512]` F16 carry scratch (required when active strips > 16).
    carry_ords: ?qs.Tensor = null,
    /// `[1, rows, 512]` I32 final output.
    ids: qs.Tensor,
    q_row_off: u32 = 0,
    kv_pos: u32,
};

fn isFactsRowContiguous(f: op_contract.ArgFacts) bool {
    if (f.ndim == 0 or f.ndim > op_contract.MAX_DIMS) return false;
    var expect: i64 = 1;
    var d: usize = f.ndim;
    while (d > 0) {
        d -= 1;
        if (f.shape[d] <= 0) return false;
        if (f.shape[d] > 1 and f.strides[d] != expect) return false;
        expect *= @as(i64, f.shape[d]);
    }
    return true;
}

fn factsElemCount(f: op_contract.ArgFacts) op_contract.Error!u64 {
    if (f.ndim == 0 or f.ndim > op_contract.MAX_DIMS) return error.InvalidShape;
    var n: u64 = 1;
    for (0..f.ndim) |d| {
        const dim: u64 = try op_contract.checkedPosDimU32(f.shape[d]);
        n = try op_contract.checkedMulU64(n, dim);
    }
    return n;
}

fn factsByteRangeOverlap(a: op_contract.ArgFacts, a_bytes: u64, b: op_contract.ArgFacts, b_bytes: u64) bool {
    if (a.buffer_id == 0 or a.buffer_id != b.buffer_id) return false;
    const a_end = std.math.add(u64, a.byte_offset, a_bytes) catch return true;
    const b_end = std.math.add(u64, b.byte_offset, b_bytes) catch return true;
    return a.byte_offset < b_end and b.byte_offset < a_end;
}

const StripedPlan = struct {
    rows: u32,
    nb_total: u32,
    total_strips: u32,
    num_batches: u32,
};

const ScoreSelectStripedFacts = struct {
    pool_q: op_contract.ArgFacts,
    pool_s: op_contract.ArgFacts,
    scores_strip_buf: op_contract.ArgFacts,
    strip_ids: op_contract.ArgFacts,
    strip_ords: op_contract.ArgFacts,
    carry_ids: ?op_contract.ArgFacts = null,
    carry_ords: ?op_contract.ArgFacts = null,
    ids: op_contract.ArgFacts,
    kv_pos: u32,
};

fn validateScoreSelectStripedFacts(f: ScoreSelectStripedFacts) op_contract.Error!StripedPlan {
    // Validate original un-sliced buffers BEFORE creating any strip views.
    if (f.ids.dtype != .int32) return error.InvalidDType;
    if (f.pool_q.dtype != .int8) return error.InvalidDType;
    if (f.pool_s.dtype != .float32) return error.InvalidDType;
    if (f.scores_strip_buf.dtype != .float16) return error.InvalidDType;
    if (!isFactsRowContiguous(f.ids) or
        !isFactsRowContiguous(f.pool_q) or
        !isFactsRowContiguous(f.pool_s) or
        !isFactsRowContiguous(f.scores_strip_buf))
    {
        return error.InvalidShape;
    }

    if (f.ids.ndim != 3 or f.ids.shape[0] != 1 or f.ids.shape[2] != SELECT_SPLIT_TOPK) {
        return error.InvalidShape;
    }
    if (f.pool_q.ndim != 3 or f.pool_q.shape[0] != 1 or f.pool_q.shape[2] != graphs.IDX_DIM) {
        return error.InvalidShape;
    }
    if (!op_contract.isByteOffsetAligned(f.pool_q, 16)) return error.InvalidShape;
    const rows: u32 = try op_contract.checkedPosDimU32(f.ids.shape[1]);
    const nb_total: u32 = try op_contract.checkedPosDimU32(f.pool_q.shape[1]);
    if (nb_total > SELECT_STRIP_MAX_NB) return error.InvalidShape;
    if (f.pool_s.ndim != 1 or try op_contract.checkedPosDimU32(f.pool_s.shape[0]) != nb_total) {
        return error.InvalidShape;
    }

    const need_strip_elems = try op_contract.checkedMulU64(rows, @min(nb_total, SELECT_STRIP_WIDTH));
    const have_strip_elems = try factsElemCount(f.scores_strip_buf);
    if (have_strip_elems < need_strip_elems) return error.InvalidShape;

    const max_vis_tok: u64 = @as(u64, f.kv_pos) + @as(u64, rows);
    const max_vis_blks: u32 = @intCast(@min(@as(u64, nb_total), max_vis_tok / graphs.RATIO_SERVED));
    const max_possible_strips: u32 = prep.ceilDiv(nb_total, SELECT_STRIP_WIDTH);
    const total_strips: u32 = @min(max_possible_strips, @max(@as(u32, 1), prep.ceilDiv(max_vis_blks, SELECT_STRIP_WIDTH)));
    const num_batches: u32 = prep.ceilDiv(total_strips, SELECT_STRIP_MAX_SLOTS);
    if (num_batches > SELECT_STRIP_CARRY_SLOTS) return error.InvalidShape;
    if (num_batches > 1 and (f.carry_ids == null or f.carry_ords == null)) return error.InvalidShape;

    // Cross-stage alias checks: `scores_strip_buf` must not overlap strip/carry/output scratch.
    const sc_bytes = try op_contract.checkedMulU64(need_strip_elems, 2);
    const strip_list_elems = try op_contract.checkedMulU64(rows, SELECT_STRIP_MAX_SLOTS * SELECT_SPLIT_TOPK);
    const strip_ids_bytes = try op_contract.checkedMulU64(strip_list_elems, 4);
    const strip_ords_bytes = try op_contract.checkedMulU64(strip_list_elems, 2);
    const out_ids_bytes = try op_contract.checkedMulU64(try op_contract.checkedMulU64(rows, SELECT_SPLIT_TOPK), 4);
    if (factsByteRangeOverlap(f.scores_strip_buf, sc_bytes, f.strip_ids, strip_ids_bytes) or
        factsByteRangeOverlap(f.scores_strip_buf, sc_bytes, f.strip_ords, strip_ords_bytes) or
        factsByteRangeOverlap(f.scores_strip_buf, sc_bytes, f.ids, out_ids_bytes))
    {
        return error.InvalidShape;
    }
    if (f.carry_ids) |cid| {
        const carry_elems = try op_contract.checkedMulU64(rows, SELECT_STRIP_CARRY_SLOTS * SELECT_SPLIT_TOPK);
        const carry_ids_bytes = try op_contract.checkedMulU64(carry_elems, 4);
        if (factsByteRangeOverlap(f.scores_strip_buf, sc_bytes, cid, carry_ids_bytes) or
            factsByteRangeOverlap(f.strip_ids, strip_ids_bytes, cid, carry_ids_bytes) or
            factsByteRangeOverlap(f.strip_ords, strip_ords_bytes, cid, carry_ids_bytes) or
            factsByteRangeOverlap(f.ids, out_ids_bytes, cid, carry_ids_bytes))
        {
            return error.InvalidShape;
        }
    }
    if (f.carry_ords) |cord| {
        const carry_elems = try op_contract.checkedMulU64(rows, SELECT_STRIP_CARRY_SLOTS * SELECT_SPLIT_TOPK);
        const carry_ords_bytes = try op_contract.checkedMulU64(carry_elems, 2);
        if (factsByteRangeOverlap(f.scores_strip_buf, sc_bytes, cord, carry_ords_bytes) or
            factsByteRangeOverlap(f.strip_ids, strip_ids_bytes, cord, carry_ords_bytes) or
            factsByteRangeOverlap(f.strip_ords, strip_ords_bytes, cord, carry_ords_bytes) or
            factsByteRangeOverlap(f.ids, out_ids_bytes, cord, carry_ords_bytes))
        {
            return error.InvalidShape;
        }
    }
    return .{
        .rows = rows,
        .nb_total = nb_total,
        .total_strips = total_strips,
        .num_batches = num_batches,
    };
}

fn sliceStripView(base: qs.Tensor, byte_delta: usize, shape: []const i32, dtype: qs.DType) prep.DispatchError!qs.Tensor {
    const adv = try base.advanceBytes(byte_delta);
    var t = try qs.Tensor.initContiguous(adv.mtlBuf(), adv.byteOffset(), adv.hostPtr(), shape, dtype);
    t.owner = base.owner;
    return t;
}

/// Runs striped NAX INT8 block scoring (`8,192`-block strips) + in-register `d8` top-512 strip select
/// + 1-level (<=16 strips / <=512K) or 2-level carry (17..32 strips / 512K..1M) hierarchical merge.
/// Produces bit-for-bit identical `ids` and order as untiled `encodeScoreI8` + `encodeSelectPacked`.
pub fn encodeScoreSelectStriped(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: ScoreSelectStripedSpec,
) prep.DispatchError!void {
    const plan = try validateScoreSelectStripedFacts(.{
        .pool_q = spec.pool_q.facts(),
        .pool_s = spec.pool_s.facts(),
        .scores_strip_buf = spec.scores_strip_buf.facts(),
        .strip_ids = spec.strip_ids.facts(),
        .strip_ords = spec.strip_ords.facts(),
        .carry_ids = if (spec.carry_ids) |t| t.facts() else null,
        .carry_ords = if (spec.carry_ords) |t| t.facts() else null,
        .ids = spec.ids.facts(),
        .kv_pos = spec.kv_pos,
    });
    const rows = plan.rows;
    const nb_total = plan.nb_total;
    const total_strips = plan.total_strips;
    const num_batches = plan.num_batches;

    var batch: u32 = 0;
    while (batch < num_batches) : (batch += 1) {
        const s_start = batch * SELECT_STRIP_MAX_SLOTS;
        const batch_strips = @min(SELECT_STRIP_MAX_SLOTS, total_strips - s_start);
        var slot: u32 = 0;
        while (slot < batch_strips) : (slot += 1) {
            const s = s_start + slot;
            const blk0: u32 = s * SELECT_STRIP_WIDTH;
            const stripe_nb: u32 = @min(SELECT_STRIP_WIDTH, nb_total - blk0);
            const pool_q_strip = try sliceStripView(spec.pool_q, @as(usize, blk0) * graphs.IDX_DIM, &.{ 1, @intCast(stripe_nb), graphs.IDX_DIM }, .int8);
            const pool_s_strip = try sliceStripView(spec.pool_s, @as(usize, blk0) * @sizeOf(f32), &.{@intCast(stripe_nb)}, .float32);
            const scores_strip = try sliceStripView(spec.scores_strip_buf, 0, &.{ 1, @intCast(rows), @intCast(stripe_nb) }, .float16);
            const causal_off_strip: i32 = @intCast(@as(i64, spec.kv_pos) - @as(i64, blk0) * @as(i64, graphs.RATIO_SERVED));

            _ = try encodeScoreI8(dev, cache, enc, .{
                .q_q = spec.q_q,
                .q_s = spec.q_s,
                .pool_q = pool_q_strip,
                .pool_s = pool_s_strip,
                .out = scores_strip,
                .q_row_off = spec.q_row_off,
                .causal_off = causal_off_strip,
                .causal_ratio = @intCast(graphs.RATIO_SERVED),
                .blk_off = blk0,
            });
            enc.memoryBarrierBuffers();

            _ = try encodeSelectPackedStrip(dev, cache, enc, .{
                .scores = scores_strip,
                .strip_ids = spec.strip_ids,
                .strip_ords = spec.strip_ords,
                .q_offset = @intCast(spec.kv_pos),
                .ratio = graphs.RATIO_SERVED,
                .blk_off = blk0,
                .slot_idx = slot,
                .num_slots = SELECT_STRIP_MAX_SLOTS,
            });
            enc.memoryBarrierBuffers();
        }

        if (num_batches == 1) {
            _ = try encodeSelectStripMerge(dev, cache, enc, .{
                .strip_ids = spec.strip_ids,
                .strip_ords = spec.strip_ords,
                .ids = spec.ids,
                .active_strips = batch_strips,
                .in_num_slots = SELECT_STRIP_MAX_SLOTS,
            });
            enc.memoryBarrierBuffers();
        } else {
            _ = try encodeSelectStripMergeCarry(dev, cache, enc, .{
                .strip_ids = spec.strip_ids,
                .strip_ords = spec.strip_ords,
                .carry_ids = spec.carry_ids.?,
                .carry_ords = spec.carry_ords.?,
                .active_strips = batch_strips,
                .in_num_slots = SELECT_STRIP_MAX_SLOTS,
                .out_slot = batch,
                .out_num_slots = SELECT_STRIP_CARRY_SLOTS,
            });
            enc.memoryBarrierBuffers();
        }
    }

    if (num_batches > 1) {
        _ = try encodeSelectStripMerge(dev, cache, enc, .{
            .strip_ids = spec.carry_ids.?,
            .strip_ords = spec.carry_ords.?,
            .ids = spec.ids,
            .active_strips = num_batches,
            .in_num_slots = SELECT_STRIP_CARRY_SLOTS,
        });
        enc.memoryBarrierBuffers();
    }
}

test "qsa/score_select: ABI slots, odd nb=4431 acceptance, and policy dtype/K/window refusals" {
    const r_sc = graphs.graph_qsa_score_i8_nax_nsg4_f16.single;
    try std.testing.expectEqual(@as(u32, 0), comptime prep.bufSlot(r_sc, "q_q"));
    try std.testing.expectEqual(@as(u32, 1), comptime prep.bufSlot(r_sc, "q_s"));
    try std.testing.expectEqual(@as(u32, 2), comptime prep.bufSlot(r_sc, "pool_q"));
    try std.testing.expectEqual(@as(u32, 3), comptime prep.bufSlot(r_sc, "pool_s"));
    try std.testing.expectEqual(@as(u32, 4), comptime prep.bufSlot(r_sc, "out"));
    try std.testing.expectEqual(@as(u32, 5), comptime prep.paramsSlot(r_sc));

    // A5: odd nb=4431 accepted on ScoreI8.
    const f_sc: op_contract.Facts(ScoreI8Arg) = .init(.{
        .q_q = prep.makeFakeFacts(&.{ 1, 4, 17724, 128 }, .int8, 1),
        .q_s = prep.makeFakeFacts(&.{4 * 17724}, .float32, 2),
        .pool_q = prep.makeFakeFacts(&.{ 1, 4431, 128 }, .int8, 3),
        .pool_s = prep.makeFakeFacts(&.{4431}, .float32, 4),
        .out = prep.makeFakeFacts(&.{ 1, 17724, 4431 }, .float16, 5),
    });
    const v_sc = try op_contract.validate(&SCORE_I8_CONTRACT, .metal, &f_sc, .{ .q_row_off = 0, .nsh_override = 0, .causal_off = 0, .causal_ratio = 4 });
    try std.testing.expectEqual(@as(u32, 4431), v_sc.dims.nb);
    try std.testing.expectEqual(@as(u32, 8), v_sc.dims.nsh);

    // Query sub-chunk tiling (`q_row_off > 0`) at 1M context (`nb = 262,144`, `rows = 4,096`):
    // accepted when `q_row_off + rows <= q_tot_rows`; OOB or u32 wraparound refused fail-closed.
    const f_sc_1m: op_contract.Facts(ScoreI8Arg) = .init(.{
        .q_q = prep.makeFakeFacts(&.{ 1, 4, 18432, 128 }, .int8, 1),
        .q_s = prep.makeFakeFacts(&.{4 * 18432}, .float32, 2),
        .pool_q = prep.makeFakeFacts(&.{ 1, 262144, 128 }, .int8, 3),
        .pool_s = prep.makeFakeFacts(&.{262144}, .float32, 4),
        .out = prep.makeFakeFacts(&.{ 1, 4096, 262144 }, .float16, 5),
    });
    const v_sc_1m = try op_contract.validate(&SCORE_I8_CONTRACT, .metal, &f_sc_1m, .{
        .q_row_off = 4096,
        .nsh_override = 0,
        .causal_off = 1_030_144,
        .causal_ratio = 4,
    });
    try std.testing.expectEqual(@as(u32, 262144), v_sc_1m.dims.nb);
    try std.testing.expectEqual(@as(u32, 4096), v_sc_1m.dims.rows);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SCORE_I8_CONTRACT, .metal, &f_sc_1m, .{
        .q_row_off = 16384,
        .nsh_override = 0,
        .causal_off = 1_030_144,
        .causal_ratio = 4,
    }));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SCORE_I8_CONTRACT, .metal, &f_sc_1m, .{
        .q_row_off = std.math.maxInt(u32),
        .nsh_override = 0,
        .causal_off = 0,
        .causal_ratio = 4,
    }));

    const f_sel_1m: op_contract.Facts(SelectPackedArg) = .init(.{
        .scores = prep.makeFakeFacts(&.{ 1, 4096, 262144 }, .float16, 1),
        .ids = prep.makeFakeFacts(&.{ 1, 4096, 512 }, .int32, 2),
    });
    _ = try op_contract.validate(&SELECT_PACKED_CONTRACT, .metal, &f_sel_1m, .{ .policy = .f16_t512_k512_d11, .q_offset = 1_030_144, .ratio = 4 });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SELECT_PACKED_CONTRACT, .metal, &f_sel_1m, .{ .policy = .f16_t512_k512_d8, .q_offset = 1_030_144, .ratio = 4 }));

    // Narrowed domain refusals: causal_ratio==0 or <0 (v1 ratio > 0), causal_off < 0, nonzero nsh_override, misaligned pool_q.
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SCORE_I8_CONTRACT, .metal, &f_sc, .{ .q_row_off = 0, .nsh_override = 0, .causal_off = 0, .causal_ratio = 0 }));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SCORE_I8_CONTRACT, .metal, &f_sc, .{ .q_row_off = 0, .nsh_override = 0, .causal_off = 0, .causal_ratio = -1 }));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SCORE_I8_CONTRACT, .metal, &f_sc, .{ .q_row_off = 0, .nsh_override = 0, .causal_off = -1, .causal_ratio = 4 }));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SCORE_I8_CONTRACT, .metal, &f_sc, .{ .q_row_off = 0, .nsh_override = 4, .causal_off = 0, .causal_ratio = 4 }));

    var bad_sc = f_sc;
    var pq_unaligned = prep.makeFakeFacts(&.{ 1, 4431, 128 }, .int8, 3);
    pq_unaligned.byte_offset = 8;
    bad_sc.set(.pool_q, pq_unaligned);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SCORE_I8_CONTRACT, .metal, &bad_sc, .{ .q_row_off = 0, .nsh_override = 0, .causal_off = 0, .causal_ratio = 4 }));

    // A4 + B1: odd nb=4431 accepted; policy dtype mismatch, non-served ratio, q_offset < 0, nb < topK, and d8 window overflow refused.
    const f_sel: op_contract.Facts(SelectPackedArg) = .init(.{
        .scores = prep.makeFakeFacts(&.{ 1, 17724, 4431 }, .float16, 1),
        .ids = prep.makeFakeFacts(&.{ 1, 17724, 512 }, .int32, 2),
    });
    _ = try op_contract.validate(&SELECT_PACKED_CONTRACT, .metal, &f_sel, .{ .policy = .f16_t512_k512_d8, .q_offset = 0, .ratio = 4 });
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&SELECT_PACKED_CONTRACT, .metal, &f_sel, .{ .policy = .f32_t512_k512_d11, .q_offset = 0, .ratio = 4 }));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SELECT_PACKED_CONTRACT, .metal, &f_sel, .{ .policy = .f16_t512_k512_d8, .q_offset = 0, .ratio = 8 }));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SELECT_PACKED_CONTRACT, .metal, &f_sel, .{ .policy = .f16_t512_k512_d8, .q_offset = -1, .ratio = 4 }));
    // t128_d8 refuses nb=4431 > 4096 (v1 qsa.zig:2682 window).
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SELECT_PACKED_CONTRACT, .metal, &f_sel, .{ .policy = .f16_t128_k512_d8, .q_offset = 0, .ratio = 4 }));
    // d11 streaming (nb=9000 > 8192) accepted on d11, refused on d8.
    const f_stream: op_contract.Facts(SelectPackedArg) = .init(.{
        .scores = prep.makeFakeFacts(&.{ 1, 64, 9000 }, .float16, 1),
        .ids = prep.makeFakeFacts(&.{ 1, 64, 512 }, .int32, 2),
    });
    _ = try op_contract.validate(&SELECT_PACKED_CONTRACT, .metal, &f_stream, .{ .policy = .f16_t512_k512_d11, .q_offset = 0, .ratio = 4 });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SELECT_PACKED_CONTRACT, .metal, &f_stream, .{ .policy = .f16_t512_k512_d8, .q_offset = 0, .ratio = 4 }));
    // nb < topK refused for K=512.
    const f_small_nb: op_contract.Facts(SelectPackedArg) = .init(.{
        .scores = prep.makeFakeFacts(&.{ 1, 4, 256 }, .float16, 1),
        .ids = prep.makeFakeFacts(&.{ 1, 4, 512 }, .int32, 2),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SELECT_PACKED_CONTRACT, .metal, &f_small_nb, .{ .policy = .f16_t512_k512_d8, .q_offset = 0, .ratio = 4 }));
}

test "qsa/score_select: 16-way split ABI slots, switch-point boundaries, and fail-closed contract refusals" {
    const r_loc_f32 = graphs.graph_qsa_select_split_local_f32_g16_t512_k512_d8.single;
    const r_loc_f16 = graphs.graph_qsa_select_split_local_f16_g16_t512_k512_d8.single;
    try std.testing.expectEqual(@as(u32, 0), comptime prep.bufSlot(r_loc_f32, "scores"));
    try std.testing.expectEqual(@as(u32, 1), comptime prep.bufSlot(r_loc_f32, "local_ids"));
    try std.testing.expectEqual(@as(u32, 2), comptime prep.paramsSlot(r_loc_f32));
    try std.testing.expectEqual(@as(u32, 0), comptime prep.bufSlot(r_loc_f16, "scores"));
    try std.testing.expectEqual(@as(u32, 1), comptime prep.bufSlot(r_loc_f16, "local_ids"));
    try std.testing.expectEqual(@as(u32, 2), comptime prep.paramsSlot(r_loc_f16));

    const r_mrg_f32 = graphs.graph_qsa_select_split_merge_f32_g16_t1024_k512_d8.single;
    const r_mrg_f16 = graphs.graph_qsa_select_split_merge_f16_g16_t1024_k512_d8.single;
    try std.testing.expectEqual(@as(u32, 0), comptime prep.bufSlot(r_mrg_f32, "scores"));
    try std.testing.expectEqual(@as(u32, 1), comptime prep.bufSlot(r_mrg_f32, "local_ids"));
    try std.testing.expectEqual(@as(u32, 2), comptime prep.bufSlot(r_mrg_f32, "ids"));
    try std.testing.expectEqual(@as(u32, 3), comptime prep.paramsSlot(r_mrg_f32));
    try std.testing.expectEqual(@as(u32, 0), comptime prep.bufSlot(r_mrg_f16, "scores"));
    try std.testing.expectEqual(@as(u32, 1), comptime prep.bufSlot(r_mrg_f16, "local_ids"));
    try std.testing.expectEqual(@as(u32, 2), comptime prep.bufSlot(r_mrg_f16, "ids"));
    try std.testing.expectEqual(@as(u32, 3), comptime prep.paramsSlot(r_mrg_f16));

    // Exact switch-point rule: below 64K (`nb < 16,384`), float16 policies, and nb > 262,144 stay on single-TG;
    // float32 with 16,384 <= nb <= 262,144 and M=1..15 uses 16-way split.
    try std.testing.expect(!shouldUseSplitSelect(.float32, 1, 16_383, 512));
    try std.testing.expect(!shouldUseSplitSelect(.float32, 12, 16_383, 512));
    try std.testing.expect(shouldUseSplitSelect(.float32, 1, 16_384, 512));
    try std.testing.expect(shouldUseSplitSelect(.float32, 12, 16_384, 512));
    try std.testing.expect(shouldUseSplitSelect(.float32, 15, 16_384, 512));
    try std.testing.expect(shouldUseSplitSelect(.float32, 1, 24_576, 512));
    try std.testing.expect(shouldUseSplitSelect(.float32, 1, 258_048, 512));
    try std.testing.expect(shouldUseSplitSelect(.float32, 8, 262_144, 512));
    try std.testing.expect(!shouldUseSplitSelect(.float32, 1, 262_145, 512));
    try std.testing.expect(!shouldUseSplitSelect(.float16, 1, 16_384, 512));
    try std.testing.expect(!shouldUseSplitSelect(.float16, 8, 258_048, 512));
    try std.testing.expect(!shouldUseSplitSelect(.float32, 0, 16_384, 512));
    try std.testing.expect(!shouldUseSplitSelect(.float32, 16, 16_384, 512));
    try std.testing.expect(!shouldUseSplitSelect(.float32, 16, 258_048, 512));
    try std.testing.expect(!shouldUseSplitSelect(.float32, 1, 16_384, 64));
    try std.testing.expectEqual(@as(u64, 15 * 16 * 512), splitLocalScratchElems(15));

    // Local contract: valid f32 and f16 at 1M context.
    const f_loc_f32: op_contract.Facts(SelectSplitLocalArg) = .init(.{
        .scores = prep.makeFakeFacts(&.{ 1, 8, 258_048 }, .float32, 1),
        .local_ids = prep.makeFakeFacts(&.{ 1, 8, 8192 }, .int32, 2),
    });
    const v_loc = try op_contract.validate(&SELECT_SPLIT_LOCAL_CONTRACT, .metal, &f_loc_f32, .{ .q_offset = 1_032_192, .ratio = 4 });
    try std.testing.expectEqual(SelectSplitDType.float32, v_loc.dims.score_dt);
    try std.testing.expectEqual(@as(u32, 258_048), v_loc.dims.nb);

    const f_loc_f16: op_contract.Facts(SelectSplitLocalArg) = .init(.{
        .scores = prep.makeFakeFacts(&.{ 1, 4, 24_576 }, .float16, 1),
        .local_ids = prep.makeFakeFacts(&.{ 1, 4, 8192 }, .int32, 2),
    });
    const v_loc_f16 = try op_contract.validate(&SELECT_SPLIT_LOCAL_CONTRACT, .metal, &f_loc_f16, .{ .q_offset = 98_304, .ratio = 4 });
    try std.testing.expectEqual(SelectSplitDType.float16, v_loc_f16.dims.score_dt);

    // Local refusals: wrong ratio, q_offset < 0, wrong local_ids width, bf16 scores, nb < 512, aliasing.
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SELECT_SPLIT_LOCAL_CONTRACT, .metal, &f_loc_f32, .{ .q_offset = 0, .ratio = 8 }));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SELECT_SPLIT_LOCAL_CONTRACT, .metal, &f_loc_f32, .{ .q_offset = -1, .ratio = 4 }));
    const f_loc_bad_w: op_contract.Facts(SelectSplitLocalArg) = .init(.{
        .scores = prep.makeFakeFacts(&.{ 1, 8, 24_576 }, .float32, 1),
        .local_ids = prep.makeFakeFacts(&.{ 1, 8, 4096 }, .int32, 2),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SELECT_SPLIT_LOCAL_CONTRACT, .metal, &f_loc_bad_w, .{ .q_offset = 0, .ratio = 4 }));
    const f_loc_bf16: op_contract.Facts(SelectSplitLocalArg) = .init(.{
        .scores = prep.makeFakeFacts(&.{ 1, 8, 24_576 }, .bfloat16, 1),
        .local_ids = prep.makeFakeFacts(&.{ 1, 8, 8192 }, .int32, 2),
    });
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&SELECT_SPLIT_LOCAL_CONTRACT, .metal, &f_loc_bf16, .{ .q_offset = 0, .ratio = 4 }));
    const f_loc_small_nb: op_contract.Facts(SelectSplitLocalArg) = .init(.{
        .scores = prep.makeFakeFacts(&.{ 1, 1, 256 }, .float32, 1),
        .local_ids = prep.makeFakeFacts(&.{ 1, 1, 8192 }, .int32, 2),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SELECT_SPLIT_LOCAL_CONTRACT, .metal, &f_loc_small_nb, .{ .q_offset = 0, .ratio = 4 }));
    const f_loc_alias: op_contract.Facts(SelectSplitLocalArg) = .init(.{
        .scores = prep.makeFakeFacts(&.{ 1, 1, 24_576 }, .float32, 7),
        .local_ids = prep.makeFakeFacts(&.{ 1, 1, 8192 }, .int32, 7),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SELECT_SPLIT_LOCAL_CONTRACT, .metal, &f_loc_alias, .{ .q_offset = 0, .ratio = 4 }));

    // Merge contract: valid f32/f16 + refusals (wrong ids width, seq_len mismatch, aliasing local_ids==ids or scores==ids).
    const f_mrg: op_contract.Facts(SelectSplitMergeArg) = .init(.{
        .scores = prep.makeFakeFacts(&.{ 1, 8, 258_048 }, .float32, 1),
        .local_ids = prep.makeFakeFacts(&.{ 1, 8, 8192 }, .int32, 2),
        .ids = prep.makeFakeFacts(&.{ 1, 8, 512 }, .int32, 3),
    });
    const v_mrg = try op_contract.validate(&SELECT_SPLIT_MERGE_CONTRACT, .metal, &f_mrg, {});
    try std.testing.expectEqual(@as(u32, 8), v_mrg.dims.seq_len);

    const f_mrg_bad_k: op_contract.Facts(SelectSplitMergeArg) = .init(.{
        .scores = prep.makeFakeFacts(&.{ 1, 8, 24_576 }, .float32, 1),
        .local_ids = prep.makeFakeFacts(&.{ 1, 8, 8192 }, .int32, 2),
        .ids = prep.makeFakeFacts(&.{ 1, 8, 64 }, .int32, 3),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SELECT_SPLIT_MERGE_CONTRACT, .metal, &f_mrg_bad_k, {}));

    const f_mrg_alias_loc: op_contract.Facts(SelectSplitMergeArg) = .init(.{
        .scores = prep.makeFakeFacts(&.{ 1, 1, 24_576 }, .float32, 1),
        .local_ids = prep.makeFakeFacts(&.{ 1, 1, 8192 }, .int32, 9),
        .ids = prep.makeFakeFacts(&.{ 1, 1, 512 }, .int32, 9),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SELECT_SPLIT_MERGE_CONTRACT, .metal, &f_mrg_alias_loc, {}));

    const f_mrg_alias_sc: op_contract.Facts(SelectSplitMergeArg) = .init(.{
        .scores = prep.makeFakeFacts(&.{ 1, 1, 24_576 }, .float16, 11),
        .local_ids = prep.makeFakeFacts(&.{ 1, 1, 8192 }, .int32, 2),
        .ids = prep.makeFakeFacts(&.{ 1, 1, 512 }, .int32, 11),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SELECT_SPLIT_MERGE_CONTRACT, .metal, &f_mrg_alias_sc, {}));
}

test "qsa/score_select: striped score+select+merge contracts, negative causal_off with blk_off, and fail-closed refusals" {
    const f_sc: op_contract.Facts(ScoreI8Arg) = .init(.{
        .q_q = prep.makeFakeFacts(&.{ 1, 4, 1024, 128 }, .int8, 1),
        .q_s = prep.makeFakeFacts(&.{4 * 1024}, .float32, 2),
        .pool_q = prep.makeFakeFacts(&.{ 1, 8192, 128 }, .int8, 3),
        .pool_s = prep.makeFakeFacts(&.{8192}, .float32, 4),
        .out = prep.makeFakeFacts(&.{ 1, 1024, 8192 }, .float16, 5),
    });
    // blk_off == 0 still refuses negative causal_off; blk_off == 8192 accepts down to -32768 and refuses -32769.
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SCORE_I8_CONTRACT, .metal, &f_sc, .{ .q_row_off = 0, .nsh_override = 0, .causal_off = -1, .causal_ratio = 4, .blk_off = 0 }));
    _ = try op_contract.validate(&SCORE_I8_CONTRACT, .metal, &f_sc, .{ .q_row_off = 0, .nsh_override = 0, .causal_off = -32768, .causal_ratio = 4, .blk_off = 8192 });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SCORE_I8_CONTRACT, .metal, &f_sc, .{ .q_row_off = 0, .nsh_override = 0, .causal_off = -32769, .causal_ratio = 4, .blk_off = 8192 }));

    // SelectPackedStrip: valid strip + refusals (nb > 8192, slot_idx >= num_slots, q_offset < 0, aliasing).
    const f_st: op_contract.Facts(SelectPackedStripArg) = .init(.{
        .scores = prep.makeFakeFacts(&.{ 1, 64, 8192 }, .float16, 1),
        .strip_ids = prep.makeFakeFacts(&.{ 1, 64, 16 * 512 }, .int32, 2),
        .strip_ords = prep.makeFakeFacts(&.{ 1, 64, 16 * 512 }, .float16, 3),
    });
    _ = try op_contract.validate(&SELECT_PACKED_STRIP_CONTRACT, .metal, &f_st, .{ .q_offset = 32_000, .ratio = 4, .blk_off = 8192, .slot_idx = 1, .num_slots = 16 });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SELECT_PACKED_STRIP_CONTRACT, .metal, &f_st, .{ .q_offset = -1, .ratio = 4, .blk_off = 0, .slot_idx = 0, .num_slots = 16 }));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SELECT_PACKED_STRIP_CONTRACT, .metal, &f_st, .{ .q_offset = 0, .ratio = 4, .blk_off = 0, .slot_idx = 16, .num_slots = 16 }));
    const f_st_wide: op_contract.Facts(SelectPackedStripArg) = .init(.{
        .scores = prep.makeFakeFacts(&.{ 1, 64, 8193 }, .float16, 1),
        .strip_ids = prep.makeFakeFacts(&.{ 1, 64, 16 * 512 }, .int32, 2),
        .strip_ords = prep.makeFakeFacts(&.{ 1, 64, 16 * 512 }, .float16, 3),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SELECT_PACKED_STRIP_CONTRACT, .metal, &f_st_wide, .{ .q_offset = 0, .ratio = 4, .blk_off = 0, .slot_idx = 0, .num_slots = 16 }));

    // SelectStripMerge & Carry: valid + refusals (active_strips == 0, active_strips > in_num_slots, out_slot >= out_num_slots).
    const f_sm: op_contract.Facts(SelectStripMergeArg) = .init(.{
        .strip_ids = prep.makeFakeFacts(&.{ 1, 64, 16 * 512 }, .int32, 1),
        .strip_ords = prep.makeFakeFacts(&.{ 1, 64, 16 * 512 }, .float16, 2),
        .ids = prep.makeFakeFacts(&.{ 1, 64, 512 }, .int32, 3),
    });
    _ = try op_contract.validate(&SELECT_STRIP_MERGE_CONTRACT, .metal, &f_sm, .{ .active_strips = 16, .in_num_slots = 16 });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SELECT_STRIP_MERGE_CONTRACT, .metal, &f_sm, .{ .active_strips = 0, .in_num_slots = 16 }));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SELECT_STRIP_MERGE_CONTRACT, .metal, &f_sm, .{ .active_strips = 17, .in_num_slots = 16 }));

    const f_mc: op_contract.Facts(SelectStripMergeCarryArg) = .init(.{
        .strip_ids = prep.makeFakeFacts(&.{ 1, 64, 16 * 512 }, .int32, 1),
        .strip_ords = prep.makeFakeFacts(&.{ 1, 64, 16 * 512 }, .float16, 2),
        .carry_ids = prep.makeFakeFacts(&.{ 1, 64, 2 * 512 }, .int32, 3),
        .carry_ords = prep.makeFakeFacts(&.{ 1, 64, 2 * 512 }, .float16, 4),
    });
    _ = try op_contract.validate(&SELECT_STRIP_MERGE_CARRY_CONTRACT, .metal, &f_mc, .{ .active_strips = 16, .in_num_slots = 16, .out_slot = 0, .out_num_slots = 2 });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SELECT_STRIP_MERGE_CARRY_CONTRACT, .metal, &f_mc, .{ .active_strips = 16, .in_num_slots = 16, .out_slot = 2, .out_num_slots = 2 }));

    // F1: alignment refusals for int4 (16 B) ids and ushort4 (8 B) ords in both merge contracts.
    {
        var bad_sid = prep.makeFakeFacts(&.{ 1, 64, 16 * 512 }, .int32, 1);
        bad_sid.byte_offset = 4;
        var bad_sord = prep.makeFakeFacts(&.{ 1, 64, 16 * 512 }, .float16, 2);
        bad_sord.byte_offset = 2;
        var bad_cid = prep.makeFakeFacts(&.{ 1, 64, 2 * 512 }, .int32, 3);
        bad_cid.byte_offset = 8;
        var bad_cord = prep.makeFakeFacts(&.{ 1, 64, 2 * 512 }, .float16, 4);
        bad_cord.byte_offset = 4;

        const m_bad_id: op_contract.Facts(SelectStripMergeArg) = .init(.{
            .strip_ids = bad_sid,
            .strip_ords = prep.makeFakeFacts(&.{ 1, 64, 16 * 512 }, .float16, 2),
            .ids = prep.makeFakeFacts(&.{ 1, 64, 512 }, .int32, 3),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&SELECT_STRIP_MERGE_CONTRACT, .metal, &m_bad_id, .{ .active_strips = 16, .in_num_slots = 16 }));

        const m_bad_ord: op_contract.Facts(SelectStripMergeArg) = .init(.{
            .strip_ids = prep.makeFakeFacts(&.{ 1, 64, 16 * 512 }, .int32, 1),
            .strip_ords = bad_sord,
            .ids = prep.makeFakeFacts(&.{ 1, 64, 512 }, .int32, 3),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&SELECT_STRIP_MERGE_CONTRACT, .metal, &m_bad_ord, .{ .active_strips = 16, .in_num_slots = 16 }));

        const c_bad_sid: op_contract.Facts(SelectStripMergeCarryArg) = .init(.{
            .strip_ids = bad_sid,
            .strip_ords = prep.makeFakeFacts(&.{ 1, 64, 16 * 512 }, .float16, 2),
            .carry_ids = prep.makeFakeFacts(&.{ 1, 64, 2 * 512 }, .int32, 3),
            .carry_ords = prep.makeFakeFacts(&.{ 1, 64, 2 * 512 }, .float16, 4),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&SELECT_STRIP_MERGE_CARRY_CONTRACT, .metal, &c_bad_sid, .{ .active_strips = 16, .in_num_slots = 16, .out_slot = 0, .out_num_slots = 2 }));

        const c_bad_sord: op_contract.Facts(SelectStripMergeCarryArg) = .init(.{
            .strip_ids = prep.makeFakeFacts(&.{ 1, 64, 16 * 512 }, .int32, 1),
            .strip_ords = bad_sord,
            .carry_ids = prep.makeFakeFacts(&.{ 1, 64, 2 * 512 }, .int32, 3),
            .carry_ords = prep.makeFakeFacts(&.{ 1, 64, 2 * 512 }, .float16, 4),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&SELECT_STRIP_MERGE_CARRY_CONTRACT, .metal, &c_bad_sord, .{ .active_strips = 16, .in_num_slots = 16, .out_slot = 0, .out_num_slots = 2 }));

        const c_bad_cid: op_contract.Facts(SelectStripMergeCarryArg) = .init(.{
            .strip_ids = prep.makeFakeFacts(&.{ 1, 64, 16 * 512 }, .int32, 1),
            .strip_ords = prep.makeFakeFacts(&.{ 1, 64, 16 * 512 }, .float16, 2),
            .carry_ids = bad_cid,
            .carry_ords = prep.makeFakeFacts(&.{ 1, 64, 2 * 512 }, .float16, 4),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&SELECT_STRIP_MERGE_CARRY_CONTRACT, .metal, &c_bad_cid, .{ .active_strips = 16, .in_num_slots = 16, .out_slot = 0, .out_num_slots = 2 }));

        const c_bad_cord: op_contract.Facts(SelectStripMergeCarryArg) = .init(.{
            .strip_ids = prep.makeFakeFacts(&.{ 1, 64, 16 * 512 }, .int32, 1),
            .strip_ords = prep.makeFakeFacts(&.{ 1, 64, 16 * 512 }, .float16, 2),
            .carry_ids = prep.makeFakeFacts(&.{ 1, 64, 2 * 512 }, .int32, 3),
            .carry_ords = bad_cord,
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&SELECT_STRIP_MERGE_CARRY_CONTRACT, .metal, &c_bad_cord, .{ .active_strips = 16, .in_num_slots = 16, .out_slot = 0, .out_num_slots = 2 }));
    }

    // F2: original-buffer validation in `encodeScoreSelectStriped` (dtype, layout, pool_s length,
    // scores_strip_buf size, and cross-stage overlap with strip/carry buffers).
    {
        const ok_spec: ScoreSelectStripedFacts = .{
            .pool_q = prep.makeFakeFacts(&.{ 1, 131_104, 128 }, .int8, 1),
            .pool_s = prep.makeFakeFacts(&.{131_104}, .float32, 2),
            .scores_strip_buf = prep.makeFakeFacts(&.{ 1, 64, 8192 }, .float16, 3),
            .strip_ids = prep.makeFakeFacts(&.{ 1, 64, 16 * 512 }, .int32, 4),
            .strip_ords = prep.makeFakeFacts(&.{ 1, 64, 16 * 512 }, .float16, 5),
            .carry_ids = prep.makeFakeFacts(&.{ 1, 64, 2 * 512 }, .int32, 6),
            .carry_ords = prep.makeFakeFacts(&.{ 1, 64, 2 * 512 }, .float16, 7),
            .ids = prep.makeFakeFacts(&.{ 1, 64, 512 }, .int32, 8),
            .kv_pos = 524_256,
        };
        const p_ok = try validateScoreSelectStripedFacts(ok_spec);
        try std.testing.expectEqual(@as(u32, 17), p_ok.total_strips);
        try std.testing.expectEqual(@as(u32, 2), p_ok.num_batches);

        // Wrong dtypes
        var bad = ok_spec;
        bad.pool_q = prep.makeFakeFacts(&.{ 1, 131_104, 128 }, .float16, 1);
        try std.testing.expectError(error.InvalidDType, validateScoreSelectStripedFacts(bad));
        bad = ok_spec;
        bad.pool_s = prep.makeFakeFacts(&.{131_104}, .float16, 2);
        try std.testing.expectError(error.InvalidDType, validateScoreSelectStripedFacts(bad));
        bad = ok_spec;
        bad.scores_strip_buf = prep.makeFakeFacts(&.{ 1, 64, 8192 }, .float32, 3);
        try std.testing.expectError(error.InvalidDType, validateScoreSelectStripedFacts(bad));

        // Non-contiguous layouts
        bad = ok_spec;
        bad.pool_q.strides[1] = 256;
        try std.testing.expectError(error.InvalidShape, validateScoreSelectStripedFacts(bad));
        bad = ok_spec;
        bad.pool_s.strides[0] = 2;
        try std.testing.expectError(error.InvalidShape, validateScoreSelectStripedFacts(bad));
        bad = ok_spec;
        bad.scores_strip_buf.strides[1] = 8200;
        try std.testing.expectError(error.InvalidShape, validateScoreSelectStripedFacts(bad));

        // Short pool_s
        bad = ok_spec;
        bad.pool_s = prep.makeFakeFacts(&.{131_103}, .float32, 2);
        try std.testing.expectError(error.InvalidShape, validateScoreSelectStripedFacts(bad));

        // Undersized scores_strip_buf (< rows * min(nb_total, 8192))
        bad = ok_spec;
        bad.scores_strip_buf = prep.makeFakeFacts(&.{ 1, 64, 8191 }, .float16, 3);
        try std.testing.expectError(error.InvalidShape, validateScoreSelectStripedFacts(bad));

        // Overlaps with carry_ids, carry_ords, strip_ids, strip_ords (shared arena buffer_id)
        bad = ok_spec;
        bad.carry_ids = prep.makeFakeFacts(&.{ 1, 64, 2 * 512 }, .int32, 3);
        try std.testing.expectError(error.InvalidShape, validateScoreSelectStripedFacts(bad));
        bad = ok_spec;
        bad.carry_ords = prep.makeFakeFacts(&.{ 1, 64, 2 * 512 }, .float16, 3);
        try std.testing.expectError(error.InvalidShape, validateScoreSelectStripedFacts(bad));
        bad = ok_spec;
        bad.strip_ids = prep.makeFakeFacts(&.{ 1, 64, 16 * 512 }, .int32, 3);
        try std.testing.expectError(error.InvalidShape, validateScoreSelectStripedFacts(bad));
        bad = ok_spec;
        bad.strip_ords = prep.makeFakeFacts(&.{ 1, 64, 16 * 512 }, .float16, 3);
        try std.testing.expectError(error.InvalidShape, validateScoreSelectStripedFacts(bad));

        // Disjoint ranges inside the same arena buffer_id are accepted.
        bad = ok_spec;
        bad.carry_ids = prep.makeFakeFacts(&.{ 1, 64, 2 * 512 }, .int32, 3);
        bad.carry_ids.?.byte_offset = 64 * 8192 * 2;
        _ = try validateScoreSelectStripedFacts(bad);
    }
}
