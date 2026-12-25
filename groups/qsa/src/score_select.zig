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

const ScoreI8Opts = struct { q_row_off: u32, nsh_override: u32, causal_off: i32, causal_ratio: i32 };

fn validateScoreI8Dims(
    facts: *const op_contract.Facts(ScoreI8Arg),
    opts: ScoreI8Opts,
) op_contract.Error!op_contract.Need(ScoreI8Arg, ScoreI8Dims) {
    // Narrowed to the served Qwen4 L263 domain verified by `tests/qsa_served_gate.zig`,
    // preserving v1 `qsa.zig:2059,2120` refusal of `ratio <= 0` (`causal_ratio == 4`).
    // Allows `q_row_off >= 0` (checked against `q_row_off + rows <= q_tot_rows` below) for
    // bounded-scratch query sub-chunk tiling up to 1M context.
    if (opts.nsh_override != 0 or opts.causal_off < 0) return error.InvalidShape;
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
    f32_t512_k64_d11,
    f16_t128_k512_d8,
    f16_t512_k512_d11,

    pub fn dtype(self: SelectPackedPolicy) op_contract.DType {
        return switch (self) {
            .f16_t512_k512_d8, .f16_t128_k512_d8, .f16_t512_k512_d11 => .float16,
            .f32_t512_k512_d11, .f32_t512_k64_d11 => .float32,
        };
    }

    pub fn config(self: SelectPackedPolicy) graphs.SelectPolicyConfig {
        return switch (self) {
            .f16_t512_k512_d8 => graphs.SELECT_F16_T512_K512_D8,
            .f32_t512_k512_d11 => graphs.SELECT_F32_T512_K512_D11,
            .f32_t512_k64_d11 => graphs.SELECT_F32_T512_K64_D11,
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
            .f32_t512_k64_d11 => comptime graphs.selectSmemBytes(graphs.SELECT_F32_T512_K64_D11.tgs, graphs.SELECT_F32_T512_K64_D11.digits),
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
            .f32_t512_k64_d11 => .{
                .fn_name_z = fusion_gen.qsa_select_packed_f32_t512_k64_d11_metal_fn,
                .msl_source = fusion_gen.qsa_select_packed_f32_t512_k64_d11_metal_msl,
                .math_mode = fusion_gen.qsa_select_packed_f32_t512_k64_d11_metal_math_mode,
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
    // policy windows (`k64` iff `nb == 64`; `DIGITS=8` only within `nb <= TGS * ITEMS_THR`).
    if (opts.policy == .f32_t512_k64_d11) {
        if (nb != 64) return error.InvalidShape;
    } else {
        if (nb < topk) return error.InvalidShape;
        if (opts.policy.digits() == 8 and nb > opts.policy.tgs() * opts.policy.itemsThr()) {
            return error.InvalidShape;
        }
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
        fusion_gen.qsa_select_packed_f32_t512_k64_d11_metal_fn,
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
            graphs.graph_qsa_select_packed_f32_t512_k64_d11.single,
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
    // K=64 requires nb == 64 (v1 qsa.zig:2644 K = min(nb, topk)).
    const f_k64_bad: op_contract.Facts(SelectPackedArg) = .init(.{
        .scores = prep.makeFakeFacts(&.{ 1, 4, 37 }, .float32, 1),
        .ids = prep.makeFakeFacts(&.{ 1, 4, 64 }, .int32, 2),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SELECT_PACKED_CONTRACT, .metal, &f_k64_bad, .{ .policy = .f32_t512_k64_d11, .q_offset = 0, .ratio = 4 }));
    const f_k64_over: op_contract.Facts(SelectPackedArg) = .init(.{
        .scores = prep.makeFakeFacts(&.{ 1, 4, 128 }, .float32, 1),
        .ids = prep.makeFakeFacts(&.{ 1, 4, 64 }, .int32, 2),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SELECT_PACKED_CONTRACT, .metal, &f_k64_over, .{ .policy = .f32_t512_k64_d11, .q_offset = 0, .ratio = 4 }));
    // nb < topK refused for K=512.
    const f_small_nb: op_contract.Facts(SelectPackedArg) = .init(.{
        .scores = prep.makeFakeFacts(&.{ 1, 4, 256 }, .float16, 1),
        .ids = prep.makeFakeFacts(&.{ 1, 4, 512 }, .int32, 2),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SELECT_PACKED_CONTRACT, .metal, &f_small_nb, .{ .policy = .f16_t512_k512_d8, .q_offset = 0, .ratio = 4 }));
}
