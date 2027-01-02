// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for composable Prefill Attention Q/K/V Prep +
//! Q INT8 Quant (`L267`: `tnx_attn_prefill_qkv_prep_quant_fast`, `QSA_KERNEL == 31, K31_FAST == 0`).
//!
//! Accepts either joined `qkvi [S, 9856] bf16` (passed as `q_proj`, `k_proj`, `v_proj` with
//! `k_col_off = 8192, v_col_off = 8704`) or separate `[S, 8192]`, `[S, 512]`, `[S, 512]` buffers,
//! and writes `ok`/`ov` either into compact `[1, 2, S, 256]` or directly into a persistent
//! `[1, 2, kv_cap, 256]` KV cache at `kv_write_off`.

const std = @import("std");
const qs = @import("quicksilver");
const op_contract = qs.op_contract;
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const prep = @import("prep.zig");

pub const HQ_SERVED: u32 = 16;
pub const HK_SERVED: u32 = 2;
pub const HEAD_DIM: u32 = 256;
pub const ROPE_DIMS: u32 = 64;
pub const TG_THREADS: u32 = 256;
pub const MIN_SEQ_LEN: u32 = 64;
pub const MIN_SEQ_LEN_ANGLES: u32 = 1;
pub const MAX_SEQ_LEN: u32 = 65536;

pub const AttnPrefillQkvPrepSpec = struct {
    /// `[S, q_s1]` bf16 (`q_s1 >= 8192`, e.g. 8192 or 9856 for joined `qkvi`).
    q_proj: qs.Tensor,
    /// `[S, k_s1]` bf16 (`k_col_off + 512 <= k_s1`).
    k_proj: qs.Tensor,
    /// `[S, v_s1]` bf16 (`v_col_off + 512 <= v_s1`).
    v_proj: qs.Tensor,
    /// `[256]` bf16 Q RMSNorm weight, 16-byte aligned.
    q_norm: qs.Tensor,
    /// `[256]` bf16 K RMSNorm weight, 16-byte aligned.
    k_norm: qs.Tensor,
    /// `[1, 16, S, 256]` int8 quantized Q output, 8-byte aligned.
    q_q: qs.Tensor,
    /// `[16 * S]` f32 Q row scales, 4-byte aligned.
    q_s: qs.Tensor,
    /// `[1, 2, kv_cap, 256]` bf16 K output (`kv_write_off + S <= kv_cap`), 16-byte aligned.
    ok: qs.Tensor,
    /// `[1, 2, kv_cap, 256]` bf16 V output (`kv_write_off + S <= kv_cap`), 16-byte aligned.
    ov: qs.Tensor,
    offset: i32,
    rope_theta: f32,
    eps: f32,
    k_col_off: u32 = 0,
    v_col_off: u32 = 0,
    kv_write_off: u32 = 0,
};

pub const AttnPrefillQkvPrepArg = enum(u8) { q_proj, k_proj, v_proj, q_norm, k_norm, q_q, q_s, ok, ov };

pub const AttnPrefillQkvPrepOpts = struct {
    k_col_off: u32,
    v_col_off: u32,
    kv_write_off: u32,
};

pub const AttnPrefillQkvPrepDims = struct {
    seq_len: u32,
    q_s1: u32,
    k_s1: u32,
    v_s1: u32,
    kv_cap: u32,
};

const ROOT = graphs.graph_qsa_attn_prefill_qkv_prep_quant_bf16.single;
const ROOT_BF16 = graphs.graph_qsa_attn_prefill_qkv_prep_kv_bf16.single;
const ROOT_ANGLES = graphs.graph_qsa_attn_prefill_qkv_prep_quant_angles_bf16.single;
const ROOT_BF16_ANGLES = graphs.graph_qsa_attn_prefill_qkv_prep_kv_angles_bf16.single;

pub const AttnPrefillQkvPrepKvBf16Spec = struct {
    /// `[S, q_s1]` bf16 (`q_s1 >= 8192`, e.g. 8192 or 9856 for joined `qkvi`).
    q_proj: qs.Tensor,
    /// `[S, k_s1]` bf16 (`k_col_off + 512 <= k_s1`).
    k_proj: qs.Tensor,
    /// `[S, v_s1]` bf16 (`v_col_off + 512 <= v_s1`).
    v_proj: qs.Tensor,
    /// `[256]` bf16 Q RMSNorm weight, 16-byte aligned.
    q_norm: qs.Tensor,
    /// `[256]` bf16 K RMSNorm weight, 16-byte aligned.
    k_norm: qs.Tensor,
    /// `[1, 16, S, 256]` bf16 rotated Q output, 16-byte aligned.
    oq: qs.Tensor,
    /// `[1, 2, kv_cap, 256]` bf16 K output (`kv_write_off + S <= kv_cap`), 16-byte aligned.
    ok: qs.Tensor,
    /// `[1, 2, kv_cap, 256]` bf16 V output (`kv_write_off + S <= kv_cap`), 16-byte aligned.
    ov: qs.Tensor,
    offset: i32,
    rope_theta: f32,
    eps: f32,
    k_col_off: u32 = 0,
    v_col_off: u32 = 0,
    kv_write_off: u32 = 0,
};

pub const AttnPrefillQkvPrepKvBf16Arg = enum(u8) { q_proj, k_proj, v_proj, q_norm, k_norm, oq, ok, ov };

comptime {
    if (@sizeOf(graphs.AttnPrefillQkvPrepKvBf16Params) != @sizeOf(graphs.AttnPrefillQkvPrepQuantParams)) {
        @compileError("AttnPrefillQkvPrepKvBf16Params size mismatch vs AttnPrefillQkvPrepQuantParams");
    }
    if (prep.bufSlot(ROOT_BF16, "q_proj") != 0 or
        prep.bufSlot(ROOT_BF16, "k_proj") != 1 or
        prep.bufSlot(ROOT_BF16, "v_proj") != 2 or
        prep.bufSlot(ROOT_BF16, "q_norm") != 3 or
        prep.bufSlot(ROOT_BF16, "k_norm") != 4 or
        prep.bufSlot(ROOT_BF16, "oq") != 5 or
        prep.bufSlot(ROOT_BF16, "ok") != 6 or
        prep.bufSlot(ROOT_BF16, "ov") != 7 or
        prep.paramsSlot(ROOT_BF16) != 8)
    {
        @compileError("unexpected ABI slots for qsa_attn_prefill_qkv_prep_kv_bf16");
    }
    if (@sizeOf(graphs.AttnPrefillQkvPrepKvBf16AnglesParams) != @sizeOf(graphs.AttnPrefillQkvPrepQuantAnglesParams)) {
        @compileError("AttnPrefillQkvPrepKvBf16AnglesParams size mismatch vs AttnPrefillQkvPrepQuantAnglesParams");
    }
    if (prep.bufSlot(ROOT_ANGLES, "q_proj") != 0 or
        prep.bufSlot(ROOT_ANGLES, "k_proj") != 1 or
        prep.bufSlot(ROOT_ANGLES, "v_proj") != 2 or
        prep.bufSlot(ROOT_ANGLES, "q_norm") != 3 or
        prep.bufSlot(ROOT_ANGLES, "k_norm") != 4 or
        prep.bufSlot(ROOT_ANGLES, "angles") != 5 or
        prep.bufSlot(ROOT_ANGLES, "q_q") != 6 or
        prep.bufSlot(ROOT_ANGLES, "q_s") != 7 or
        prep.bufSlot(ROOT_ANGLES, "ok") != 8 or
        prep.bufSlot(ROOT_ANGLES, "ov") != 9 or
        prep.paramsSlot(ROOT_ANGLES) != 10)
    {
        @compileError("unexpected ABI slots for qsa_attn_prefill_qkv_prep_quant_angles_bf16");
    }
    if (prep.bufSlot(ROOT_BF16_ANGLES, "q_proj") != 0 or
        prep.bufSlot(ROOT_BF16_ANGLES, "k_proj") != 1 or
        prep.bufSlot(ROOT_BF16_ANGLES, "v_proj") != 2 or
        prep.bufSlot(ROOT_BF16_ANGLES, "q_norm") != 3 or
        prep.bufSlot(ROOT_BF16_ANGLES, "k_norm") != 4 or
        prep.bufSlot(ROOT_BF16_ANGLES, "angles") != 5 or
        prep.bufSlot(ROOT_BF16_ANGLES, "oq") != 6 or
        prep.bufSlot(ROOT_BF16_ANGLES, "ok") != 7 or
        prep.bufSlot(ROOT_BF16_ANGLES, "ov") != 8 or
        prep.paramsSlot(ROOT_BF16_ANGLES) != 9)
    {
        @compileError("unexpected ABI slots for qsa_attn_prefill_qkv_prep_kv_angles_bf16");
    }
}

fn validateDims(
    facts: *const op_contract.Facts(AttnPrefillQkvPrepArg),
    opts: AttnPrefillQkvPrepOpts,
) op_contract.Error!op_contract.Need(AttnPrefillQkvPrepArg, AttnPrefillQkvPrepDims) {
    const qpf = facts.get(.q_proj) orelse return error.InvalidShape;
    const kpf = facts.get(.k_proj) orelse return error.InvalidShape;
    const vpf = facts.get(.v_proj) orelse return error.InvalidShape;
    const qnf = facts.get(.q_norm) orelse return error.InvalidShape;
    const knf = facts.get(.k_norm) orelse return error.InvalidShape;
    const qqf = facts.get(.q_q) orelse return error.InvalidShape;
    const qsf = facts.get(.q_s) orelse return error.InvalidShape;
    const okf = facts.get(.ok) orelse return error.InvalidShape;
    const ovf = facts.get(.ov) orelse return error.InvalidShape;

    const s = try op_contract.checkedPosDimU32(qpf.shape[0]);
    if (s < MIN_SEQ_LEN or s > MAX_SEQ_LEN) return error.InvalidShape;
    const q_s1 = try op_contract.checkedPosDimU32(qpf.shape[1]);
    if (q_s1 < HQ_SERVED * 512 or (q_s1 % 8) != 0) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(kpf.shape[0]) != s) return error.InvalidShape;
    const k_s1 = try op_contract.checkedPosDimU32(kpf.shape[1]);
    if ((k_s1 % 8) != 0 or (opts.k_col_off % 8) != 0) return error.InvalidShape;
    if (@as(u64, opts.k_col_off) + @as(u64, HK_SERVED) * HEAD_DIM > k_s1) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(vpf.shape[0]) != s) return error.InvalidShape;
    const v_s1 = try op_contract.checkedPosDimU32(vpf.shape[1]);
    if ((v_s1 % 8) != 0 or (opts.v_col_off % 8) != 0) return error.InvalidShape;
    if (@as(u64, opts.v_col_off) + @as(u64, HK_SERVED) * HEAD_DIM > v_s1) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(qpf, 16) or
        !op_contract.isByteOffsetAligned(kpf, 16) or
        !op_contract.isByteOffsetAligned(vpf, 16))
    {
        return error.InvalidShape;
    }

    if (try op_contract.checkedPosDimU32(qnf.shape[0]) != HEAD_DIM) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(knf.shape[0]) != HEAD_DIM) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(qnf, 16) or !op_contract.isByteOffsetAligned(knf, 16)) return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(qqf.shape[0]) != 1 or
        try op_contract.checkedPosDimU32(qqf.shape[1]) != HQ_SERVED or
        try op_contract.checkedPosDimU32(qqf.shape[2]) != s or
        try op_contract.checkedPosDimU32(qqf.shape[3]) != HEAD_DIM)
    {
        return error.InvalidShape;
    }
    if (try op_contract.checkedPosDimU32(qsf.shape[0]) != HQ_SERVED * s) return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(okf.shape[0]) != 1 or
        try op_contract.checkedPosDimU32(okf.shape[1]) != HK_SERVED or
        try op_contract.checkedPosDimU32(okf.shape[3]) != HEAD_DIM)
    {
        return error.InvalidShape;
    }
    const kv_cap = try op_contract.checkedPosDimU32(okf.shape[2]);
    if (@as(u64, opts.kv_write_off) + @as(u64, s) > kv_cap) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(ovf.shape[0]) != 1 or
        try op_contract.checkedPosDimU32(ovf.shape[1]) != HK_SERVED or
        try op_contract.checkedPosDimU32(ovf.shape[2]) != kv_cap or
        try op_contract.checkedPosDimU32(ovf.shape[3]) != HEAD_DIM)
    {
        return error.InvalidShape;
    }

    if (!op_contract.isByteOffsetAligned(qqf, 8) or
        !op_contract.isByteOffsetAligned(qsf, 4) or
        !op_contract.isByteOffsetAligned(okf, 16) or
        !op_contract.isByteOffsetAligned(ovf, 16))
    {
        return error.InvalidShape;
    }

    return .{
        .dims = .{ .seq_len = s, .q_s1 = q_s1, .k_s1 = k_s1, .v_s1 = v_s1, .kv_cap = kv_cap },
        .elems = .init(.{
            .q_proj = try op_contract.checkedMulU64(s, q_s1),
            .k_proj = try op_contract.checkedMulU64(s, k_s1),
            .v_proj = try op_contract.checkedMulU64(s, v_s1),
            .q_norm = HEAD_DIM,
            .k_norm = HEAD_DIM,
            .q_q = try op_contract.checkedMulU64(HQ_SERVED * s, HEAD_DIM),
            .q_s = @as(u64, HQ_SERVED) * @as(u64, s),
            .ok = try op_contract.checkedMulU64(HK_SERVED * kv_cap, HEAD_DIM),
            .ov = try op_contract.checkedMulU64(HK_SERVED * kv_cap, HEAD_DIM),
        }),
    };
}

pub const ATTN_PREFILL_QKV_PREP_CONTRACT: op_contract.OpContract(
    AttnPrefillQkvPrepArg,
    prep.Route,
    AttnPrefillQkvPrepOpts,
    AttnPrefillQkvPrepDims,
) = .{
    .args = .init(.{
        .q_proj = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .k_proj = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .v_proj = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .q_norm = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .k_norm = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .q_q = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .q_s = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ok = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ov = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_attn_prefill_qkv_prep_quant_bf16_metal_fn} }),
    .dims = validateDims,
};

pub const ATTN_PREFILL_QKV_PREP_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.qsa_attn_prefill_qkv_prep_quant_bf16_metal_fn,
    .msl_source = fusion_gen.qsa_attn_prefill_qkv_prep_quant_bf16_metal_msl,
    .math_mode = fusion_gen.qsa_attn_prefill_qkv_prep_quant_bf16_metal_math_mode,
};

pub fn encodeAttnPrefillQkvPrepQuant(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: AttnPrefillQkvPrepSpec,
) prep.DispatchError!prep.DispatchResult {
    if (!std.math.isFinite(spec.rope_theta) or spec.rope_theta <= 0.0 or
        !std.math.isFinite(spec.eps) or spec.eps < 0.0)
    {
        return error.InvalidShape;
    }
    const facts: op_contract.Facts(AttnPrefillQkvPrepArg) = .init(.{
        .q_proj = spec.q_proj.facts(),
        .k_proj = spec.k_proj.facts(),
        .v_proj = spec.v_proj.facts(),
        .q_norm = spec.q_norm.facts(),
        .k_norm = spec.k_norm.facts(),
        .q_q = spec.q_q.facts(),
        .q_s = spec.q_s.facts(),
        .ok = spec.ok.facts(),
        .ov = spec.ov.facts(),
    });
    const opts: AttnPrefillQkvPrepOpts = .{
        .k_col_off = spec.k_col_off,
        .v_col_off = spec.v_col_off,
        .kv_write_off = spec.kv_write_off,
    };
    const v = try op_contract.validate(&ATTN_PREFILL_QKV_PREP_CONTRACT, .metal, &facts, opts);

    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, ATTN_PREFILL_QKV_PREP_BUNDLE);
    if (pso.simd_width != prep.SIMD_WIDTH or pso.max_tg_threads < TG_THREADS) return error.OccupancyFloorFailed;

    const p: graphs.AttnPrefillQkvPrepQuantParams = .{
        .seq_len = v.dims.seq_len,
        .offset = spec.offset,
        .rope_dims = ROPE_DIMS,
        .rope_theta = spec.rope_theta,
        .eps = spec.eps,
        .hq = HQ_SERVED,
        .hk = HK_SERVED,
        .q_s1 = v.dims.q_s1,
        .q_s2 = 1,
        .k_s1 = v.dims.k_s1,
        .k_s2 = 1,
        .k_col_off = spec.k_col_off,
        .v_s1 = v.dims.v_s1,
        .v_s2 = 1,
        .v_col_off = spec.v_col_off,
        .kv_cap = v.dims.kv_cap,
        .kv_write_off = spec.kv_write_off,
    };
    const total_tgs: u32 = (HQ_SERVED / 8) * v.dims.seq_len + ((v.dims.seq_len + 1) >> 1);
    const grid: [3]u32 = .{ total_tgs, 1, 1 };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.q_proj, comptime prep.bufSlot(ROOT, "q_proj"));
    try enc.setTensorReadOnly(spec.k_proj, comptime prep.bufSlot(ROOT, "k_proj"));
    try enc.setTensorReadOnly(spec.v_proj, comptime prep.bufSlot(ROOT, "v_proj"));
    try enc.setTensorReadOnly(spec.q_norm, comptime prep.bufSlot(ROOT, "q_norm"));
    try enc.setTensorReadOnly(spec.k_norm, comptime prep.bufSlot(ROOT, "k_norm"));
    try enc.setTensor(spec.q_q, comptime prep.bufSlot(ROOT, "q_q"));
    try enc.setTensor(spec.q_s, comptime prep.bufSlot(ROOT, "q_s"));
    try enc.setTensor(spec.ok, comptime prep.bufSlot(ROOT, "ok"));
    try enc.setTensor(spec.ov, comptime prep.bufSlot(ROOT, "ov"));
    try enc.setValue(graphs.AttnPrefillQkvPrepQuantParams, &p, comptime prep.paramsSlot(ROOT));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = prep.graphNameFromBundle(ATTN_PREFILL_QKV_PREP_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 512,
        },
    };
}

fn validateDimsBf16(
    facts: *const op_contract.Facts(AttnPrefillQkvPrepKvBf16Arg),
    opts: AttnPrefillQkvPrepOpts,
) op_contract.Error!op_contract.Need(AttnPrefillQkvPrepKvBf16Arg, AttnPrefillQkvPrepDims) {
    const qpf = facts.get(.q_proj) orelse return error.InvalidShape;
    const kpf = facts.get(.k_proj) orelse return error.InvalidShape;
    const vpf = facts.get(.v_proj) orelse return error.InvalidShape;
    const qnf = facts.get(.q_norm) orelse return error.InvalidShape;
    const knf = facts.get(.k_norm) orelse return error.InvalidShape;
    const oqf = facts.get(.oq) orelse return error.InvalidShape;
    const okf = facts.get(.ok) orelse return error.InvalidShape;
    const ovf = facts.get(.ov) orelse return error.InvalidShape;

    const s = try op_contract.checkedPosDimU32(qpf.shape[0]);
    if (s < MIN_SEQ_LEN or s > MAX_SEQ_LEN) return error.InvalidShape;
    const q_s1 = try op_contract.checkedPosDimU32(qpf.shape[1]);
    if (q_s1 < HQ_SERVED * 512 or (q_s1 % 8) != 0) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(kpf.shape[0]) != s) return error.InvalidShape;
    const k_s1 = try op_contract.checkedPosDimU32(kpf.shape[1]);
    if ((k_s1 % 8) != 0 or (opts.k_col_off % 8) != 0) return error.InvalidShape;
    if (@as(u64, opts.k_col_off) + @as(u64, HK_SERVED) * HEAD_DIM > k_s1) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(vpf.shape[0]) != s) return error.InvalidShape;
    const v_s1 = try op_contract.checkedPosDimU32(vpf.shape[1]);
    if ((v_s1 % 8) != 0 or (opts.v_col_off % 8) != 0) return error.InvalidShape;
    if (@as(u64, opts.v_col_off) + @as(u64, HK_SERVED) * HEAD_DIM > v_s1) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(qpf, 16) or
        !op_contract.isByteOffsetAligned(kpf, 16) or
        !op_contract.isByteOffsetAligned(vpf, 16))
    {
        return error.InvalidShape;
    }

    if (try op_contract.checkedPosDimU32(qnf.shape[0]) != HEAD_DIM) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(knf.shape[0]) != HEAD_DIM) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(qnf, 16) or !op_contract.isByteOffsetAligned(knf, 16)) return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(oqf.shape[0]) != 1 or
        try op_contract.checkedPosDimU32(oqf.shape[1]) != HQ_SERVED or
        try op_contract.checkedPosDimU32(oqf.shape[2]) != s or
        try op_contract.checkedPosDimU32(oqf.shape[3]) != HEAD_DIM)
    {
        return error.InvalidShape;
    }

    if (try op_contract.checkedPosDimU32(okf.shape[0]) != 1 or
        try op_contract.checkedPosDimU32(okf.shape[1]) != HK_SERVED or
        try op_contract.checkedPosDimU32(okf.shape[3]) != HEAD_DIM)
    {
        return error.InvalidShape;
    }
    const kv_cap = try op_contract.checkedPosDimU32(okf.shape[2]);
    if (@as(u64, opts.kv_write_off) + @as(u64, s) > kv_cap) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(ovf.shape[0]) != 1 or
        try op_contract.checkedPosDimU32(ovf.shape[1]) != HK_SERVED or
        try op_contract.checkedPosDimU32(ovf.shape[2]) != kv_cap or
        try op_contract.checkedPosDimU32(ovf.shape[3]) != HEAD_DIM)
    {
        return error.InvalidShape;
    }

    if (!op_contract.isByteOffsetAligned(oqf, 16) or
        !op_contract.isByteOffsetAligned(okf, 16) or
        !op_contract.isByteOffsetAligned(ovf, 16))
    {
        return error.InvalidShape;
    }

    return .{
        .dims = .{ .seq_len = s, .q_s1 = q_s1, .k_s1 = k_s1, .v_s1 = v_s1, .kv_cap = kv_cap },
        .elems = .init(.{
            .q_proj = try op_contract.checkedMulU64(s, q_s1),
            .k_proj = try op_contract.checkedMulU64(s, k_s1),
            .v_proj = try op_contract.checkedMulU64(s, v_s1),
            .q_norm = HEAD_DIM,
            .k_norm = HEAD_DIM,
            .oq = try op_contract.checkedMulU64(HQ_SERVED * s, HEAD_DIM),
            .ok = try op_contract.checkedMulU64(HK_SERVED * kv_cap, HEAD_DIM),
            .ov = try op_contract.checkedMulU64(HK_SERVED * kv_cap, HEAD_DIM),
        }),
    };
}

pub const ATTN_PREFILL_QKV_PREP_BF16_CONTRACT: op_contract.OpContract(
    AttnPrefillQkvPrepKvBf16Arg,
    prep.Route,
    AttnPrefillQkvPrepOpts,
    AttnPrefillQkvPrepDims,
) = .{
    .args = .init(.{
        .q_proj = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .k_proj = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .v_proj = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .q_norm = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .k_norm = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .oq = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ok = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ov = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_attn_prefill_qkv_prep_kv_bf16_metal_fn} }),
    .dims = validateDimsBf16,
};

pub const ATTN_PREFILL_QKV_PREP_BF16_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.qsa_attn_prefill_qkv_prep_kv_bf16_metal_fn,
    .msl_source = fusion_gen.qsa_attn_prefill_qkv_prep_kv_bf16_metal_msl,
    .math_mode = fusion_gen.qsa_attn_prefill_qkv_prep_kv_bf16_metal_math_mode,
};

/// Single-dispatch dense-prefill Q/K/V split + QK-norm + partial RoPE(64) + KV-append
/// writing BF16 `oq [1, 16, S, 256]` and BF16 `ok`/`ov [1, 2, kv_cap, 256]` (`S = 64..65536`),
/// using a caller-supplied precompiled pipeline (validated by `ATTN_PREFILL_QKV_PREP_BF16_CONTRACT`).
pub fn encodeAttnPrefillQkvPrepKvBf16WithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: AttnPrefillQkvPrepKvBf16Spec,
) prep.DispatchError!prep.DispatchResult {
    if (!std.math.isFinite(spec.rope_theta) or spec.rope_theta <= 0.0 or
        !std.math.isFinite(spec.eps) or spec.eps < 0.0)
    {
        return error.InvalidShape;
    }
    const facts: op_contract.Facts(AttnPrefillQkvPrepKvBf16Arg) = .init(.{
        .q_proj = spec.q_proj.facts(),
        .k_proj = spec.k_proj.facts(),
        .v_proj = spec.v_proj.facts(),
        .q_norm = spec.q_norm.facts(),
        .k_norm = spec.k_norm.facts(),
        .oq = spec.oq.facts(),
        .ok = spec.ok.facts(),
        .ov = spec.ov.facts(),
    });
    const opts: AttnPrefillQkvPrepOpts = .{
        .k_col_off = spec.k_col_off,
        .v_col_off = spec.v_col_off,
        .kv_write_off = spec.kv_write_off,
    };
    const v = try op_contract.validate(&ATTN_PREFILL_QKV_PREP_BF16_CONTRACT, .metal, &facts, opts);
    if (pso.simd_width != prep.SIMD_WIDTH or pso.max_tg_threads < TG_THREADS) return error.OccupancyFloorFailed;

    const p: graphs.AttnPrefillQkvPrepKvBf16Params = .{
        .seq_len = v.dims.seq_len,
        .offset = spec.offset,
        .rope_dims = ROPE_DIMS,
        .rope_theta = spec.rope_theta,
        .eps = spec.eps,
        .hq = HQ_SERVED,
        .hk = HK_SERVED,
        .q_s1 = v.dims.q_s1,
        .q_s2 = 1,
        .k_s1 = v.dims.k_s1,
        .k_s2 = 1,
        .k_col_off = spec.k_col_off,
        .v_s1 = v.dims.v_s1,
        .v_s2 = 1,
        .v_col_off = spec.v_col_off,
        .kv_cap = v.dims.kv_cap,
        .kv_write_off = spec.kv_write_off,
    };
    const total_tgs: u32 = (HQ_SERVED / 8) * v.dims.seq_len + ((v.dims.seq_len + 1) >> 1);
    const grid: [3]u32 = .{ total_tgs, 1, 1 };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.q_proj, comptime prep.bufSlot(ROOT_BF16, "q_proj"));
    try enc.setTensorReadOnly(spec.k_proj, comptime prep.bufSlot(ROOT_BF16, "k_proj"));
    try enc.setTensorReadOnly(spec.v_proj, comptime prep.bufSlot(ROOT_BF16, "v_proj"));
    try enc.setTensorReadOnly(spec.q_norm, comptime prep.bufSlot(ROOT_BF16, "q_norm"));
    try enc.setTensorReadOnly(spec.k_norm, comptime prep.bufSlot(ROOT_BF16, "k_norm"));
    try enc.setTensor(spec.oq, comptime prep.bufSlot(ROOT_BF16, "oq"));
    try enc.setTensor(spec.ok, comptime prep.bufSlot(ROOT_BF16, "ok"));
    try enc.setTensor(spec.ov, comptime prep.bufSlot(ROOT_BF16, "ov"));
    try enc.setValue(graphs.AttnPrefillQkvPrepKvBf16Params, &p, comptime prep.paramsSlot(ROOT_BF16));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = prep.graphNameFromBundle(ATTN_PREFILL_QKV_PREP_BF16_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 512,
        },
    };
}

/// Single-dispatch dense-prefill Q/K/V split + QK-norm + partial RoPE(64) + KV-append
/// writing BF16 `oq [1, 16, S, 256]` and BF16 `ok`/`ov [1, 2, kv_cap, 256]` (`S = 64..65536`).
pub fn encodeAttnPrefillQkvPrepKvBf16(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: AttnPrefillQkvPrepKvBf16Spec,
) prep.DispatchError!prep.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, ATTN_PREFILL_QKV_PREP_BF16_BUNDLE);
    return encodeAttnPrefillQkvPrepKvBf16WithPso(enc, pso, spec);
}

// ── Precomputed RoPE Angle-Table Variants (mRoPE / 3D positions, `S = 1..65536`) ──

fn checkAnglesShape(af: op_contract.ArgFacts, s: u32) op_contract.Error!void {
    if (af.ndim == 2) {
        if (try op_contract.checkedPosDimU32(af.shape[0]) != s or
            try op_contract.checkedPosDimU32(af.shape[1]) != ROPE_DIMS) return error.InvalidShape;
    } else if (af.ndim == 3) {
        if (af.shape[0] != 1 or
            try op_contract.checkedPosDimU32(af.shape[1]) != s or
            try op_contract.checkedPosDimU32(af.shape[2]) != ROPE_DIMS) return error.InvalidShape;
    } else {
        return error.InvalidShape;
    }
    if (!op_contract.isByteOffsetAligned(af, 4)) return error.InvalidShape;
}

pub const AttnPrefillQkvPrepAnglesSpec = struct {
    /// `[S, q_s1]` bf16 (`q_s1 >= 8192`, e.g. 8192 or 9856 for joined `qkvi`).
    q_proj: qs.Tensor,
    /// `[S, k_s1]` bf16 (`k_col_off + 512 <= k_s1`).
    k_proj: qs.Tensor,
    /// `[S, v_s1]` bf16 (`v_col_off + 512 <= v_s1`).
    v_proj: qs.Tensor,
    /// `[256]` bf16 Q RMSNorm weight, 16-byte aligned.
    q_norm: qs.Tensor,
    /// `[256]` bf16 K RMSNorm weight, 16-byte aligned.
    k_norm: qs.Tensor,
    /// `[S, 64]` or `[1, S, 64]` f32 `[cos(32), sin(32)]` RoPE angles, 4-byte aligned.
    angles: qs.Tensor,
    /// `[1, 16, S, 256]` int8 quantized Q output, 8-byte aligned.
    q_q: qs.Tensor,
    /// `[16 * S]` f32 Q row scales, 4-byte aligned.
    q_s: qs.Tensor,
    /// `[1, 2, kv_cap, 256]` bf16 K output (`kv_write_off + S <= kv_cap`), 16-byte aligned.
    ok: qs.Tensor,
    /// `[1, 2, kv_cap, 256]` bf16 V output (`kv_write_off + S <= kv_cap`), 16-byte aligned.
    ov: qs.Tensor,
    eps: f32,
    k_col_off: u32 = 0,
    v_col_off: u32 = 0,
    kv_write_off: u32 = 0,
};

pub const AttnPrefillQkvPrepAnglesArg = enum(u8) { q_proj, k_proj, v_proj, q_norm, k_norm, angles, q_q, q_s, ok, ov };

fn validateDimsAngles(
    facts: *const op_contract.Facts(AttnPrefillQkvPrepAnglesArg),
    opts: AttnPrefillQkvPrepOpts,
) op_contract.Error!op_contract.Need(AttnPrefillQkvPrepAnglesArg, AttnPrefillQkvPrepDims) {
    const qpf = facts.get(.q_proj) orelse return error.InvalidShape;
    const kpf = facts.get(.k_proj) orelse return error.InvalidShape;
    const vpf = facts.get(.v_proj) orelse return error.InvalidShape;
    const qnf = facts.get(.q_norm) orelse return error.InvalidShape;
    const knf = facts.get(.k_norm) orelse return error.InvalidShape;
    const af = facts.get(.angles) orelse return error.InvalidShape;
    const qqf = facts.get(.q_q) orelse return error.InvalidShape;
    const qsf = facts.get(.q_s) orelse return error.InvalidShape;
    const okf = facts.get(.ok) orelse return error.InvalidShape;
    const ovf = facts.get(.ov) orelse return error.InvalidShape;

    const s = try op_contract.checkedPosDimU32(qpf.shape[0]);
    if (s < MIN_SEQ_LEN_ANGLES or s > MAX_SEQ_LEN) return error.InvalidShape;
    const q_s1 = try op_contract.checkedPosDimU32(qpf.shape[1]);
    if (q_s1 < HQ_SERVED * 512 or (q_s1 % 8) != 0) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(kpf.shape[0]) != s) return error.InvalidShape;
    const k_s1 = try op_contract.checkedPosDimU32(kpf.shape[1]);
    if ((k_s1 % 8) != 0 or (opts.k_col_off % 8) != 0) return error.InvalidShape;
    if (@as(u64, opts.k_col_off) + @as(u64, HK_SERVED) * HEAD_DIM > k_s1) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(vpf.shape[0]) != s) return error.InvalidShape;
    const v_s1 = try op_contract.checkedPosDimU32(vpf.shape[1]);
    if ((v_s1 % 8) != 0 or (opts.v_col_off % 8) != 0) return error.InvalidShape;
    if (@as(u64, opts.v_col_off) + @as(u64, HK_SERVED) * HEAD_DIM > v_s1) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(qpf, 16) or
        !op_contract.isByteOffsetAligned(kpf, 16) or
        !op_contract.isByteOffsetAligned(vpf, 16))
    {
        return error.InvalidShape;
    }

    if (try op_contract.checkedPosDimU32(qnf.shape[0]) != HEAD_DIM) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(knf.shape[0]) != HEAD_DIM) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(qnf, 16) or !op_contract.isByteOffsetAligned(knf, 16)) return error.InvalidShape;
    try checkAnglesShape(af, s);

    if (try op_contract.checkedPosDimU32(qqf.shape[0]) != 1 or
        try op_contract.checkedPosDimU32(qqf.shape[1]) != HQ_SERVED or
        try op_contract.checkedPosDimU32(qqf.shape[2]) != s or
        try op_contract.checkedPosDimU32(qqf.shape[3]) != HEAD_DIM)
    {
        return error.InvalidShape;
    }
    if (try op_contract.checkedPosDimU32(qsf.shape[0]) != HQ_SERVED * s) return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(okf.shape[0]) != 1 or
        try op_contract.checkedPosDimU32(okf.shape[1]) != HK_SERVED or
        try op_contract.checkedPosDimU32(okf.shape[3]) != HEAD_DIM)
    {
        return error.InvalidShape;
    }
    const kv_cap = try op_contract.checkedPosDimU32(okf.shape[2]);
    if (@as(u64, opts.kv_write_off) + @as(u64, s) > kv_cap) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(ovf.shape[0]) != 1 or
        try op_contract.checkedPosDimU32(ovf.shape[1]) != HK_SERVED or
        try op_contract.checkedPosDimU32(ovf.shape[2]) != kv_cap or
        try op_contract.checkedPosDimU32(ovf.shape[3]) != HEAD_DIM)
    {
        return error.InvalidShape;
    }

    if (!op_contract.isByteOffsetAligned(qqf, 8) or
        !op_contract.isByteOffsetAligned(qsf, 4) or
        !op_contract.isByteOffsetAligned(okf, 16) or
        !op_contract.isByteOffsetAligned(ovf, 16))
    {
        return error.InvalidShape;
    }

    return .{
        .dims = .{ .seq_len = s, .q_s1 = q_s1, .k_s1 = k_s1, .v_s1 = v_s1, .kv_cap = kv_cap },
        .elems = .init(.{
            .q_proj = try op_contract.checkedMulU64(s, q_s1),
            .k_proj = try op_contract.checkedMulU64(s, k_s1),
            .v_proj = try op_contract.checkedMulU64(s, v_s1),
            .q_norm = HEAD_DIM,
            .k_norm = HEAD_DIM,
            .angles = try op_contract.checkedMulU64(s, ROPE_DIMS),
            .q_q = try op_contract.checkedMulU64(HQ_SERVED * s, HEAD_DIM),
            .q_s = @as(u64, HQ_SERVED) * @as(u64, s),
            .ok = try op_contract.checkedMulU64(HK_SERVED * kv_cap, HEAD_DIM),
            .ov = try op_contract.checkedMulU64(HK_SERVED * kv_cap, HEAD_DIM),
        }),
    };
}

pub const ATTN_PREFILL_QKV_PREP_ANGLES_CONTRACT: op_contract.OpContract(
    AttnPrefillQkvPrepAnglesArg,
    prep.Route,
    AttnPrefillQkvPrepOpts,
    AttnPrefillQkvPrepDims,
) = .{
    .args = .init(.{
        .q_proj = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .k_proj = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .v_proj = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .q_norm = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .k_norm = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .angles = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(2, 3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .q_q = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .q_s = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ok = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ov = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_attn_prefill_qkv_prep_quant_angles_bf16_metal_fn} }),
    .dims = validateDimsAngles,
};

pub const ATTN_PREFILL_QKV_PREP_ANGLES_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.qsa_attn_prefill_qkv_prep_quant_angles_bf16_metal_fn,
    .msl_source = fusion_gen.qsa_attn_prefill_qkv_prep_quant_angles_bf16_metal_msl,
    .math_mode = fusion_gen.qsa_attn_prefill_qkv_prep_quant_angles_bf16_metal_math_mode,
};

pub fn encodeAttnPrefillQkvPrepQuantAnglesWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: AttnPrefillQkvPrepAnglesSpec,
) prep.DispatchError!prep.DispatchResult {
    if (!std.math.isFinite(spec.eps) or spec.eps < 0.0) return error.InvalidShape;
    const facts: op_contract.Facts(AttnPrefillQkvPrepAnglesArg) = .init(.{
        .q_proj = spec.q_proj.facts(),
        .k_proj = spec.k_proj.facts(),
        .v_proj = spec.v_proj.facts(),
        .q_norm = spec.q_norm.facts(),
        .k_norm = spec.k_norm.facts(),
        .angles = spec.angles.facts(),
        .q_q = spec.q_q.facts(),
        .q_s = spec.q_s.facts(),
        .ok = spec.ok.facts(),
        .ov = spec.ov.facts(),
    });
    const opts: AttnPrefillQkvPrepOpts = .{
        .k_col_off = spec.k_col_off,
        .v_col_off = spec.v_col_off,
        .kv_write_off = spec.kv_write_off,
    };
    const v = try op_contract.validate(&ATTN_PREFILL_QKV_PREP_ANGLES_CONTRACT, .metal, &facts, opts);
    if (pso.simd_width != prep.SIMD_WIDTH or pso.max_tg_threads < TG_THREADS) return error.OccupancyFloorFailed;

    const p: graphs.AttnPrefillQkvPrepQuantAnglesParams = .{
        .seq_len = v.dims.seq_len,
        .eps = spec.eps,
        .hq = HQ_SERVED,
        .hk = HK_SERVED,
        .q_s1 = v.dims.q_s1,
        .q_s2 = 1,
        .k_s1 = v.dims.k_s1,
        .k_s2 = 1,
        .k_col_off = spec.k_col_off,
        .v_s1 = v.dims.v_s1,
        .v_s2 = 1,
        .v_col_off = spec.v_col_off,
        .kv_cap = v.dims.kv_cap,
        .kv_write_off = spec.kv_write_off,
    };
    const total_tgs: u32 = (HQ_SERVED / 8) * v.dims.seq_len + ((v.dims.seq_len + 1) >> 1);
    const grid: [3]u32 = .{ total_tgs, 1, 1 };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.q_proj, comptime prep.bufSlot(ROOT_ANGLES, "q_proj"));
    try enc.setTensorReadOnly(spec.k_proj, comptime prep.bufSlot(ROOT_ANGLES, "k_proj"));
    try enc.setTensorReadOnly(spec.v_proj, comptime prep.bufSlot(ROOT_ANGLES, "v_proj"));
    try enc.setTensorReadOnly(spec.q_norm, comptime prep.bufSlot(ROOT_ANGLES, "q_norm"));
    try enc.setTensorReadOnly(spec.k_norm, comptime prep.bufSlot(ROOT_ANGLES, "k_norm"));
    try enc.setTensorReadOnly(spec.angles, comptime prep.bufSlot(ROOT_ANGLES, "angles"));
    try enc.setTensor(spec.q_q, comptime prep.bufSlot(ROOT_ANGLES, "q_q"));
    try enc.setTensor(spec.q_s, comptime prep.bufSlot(ROOT_ANGLES, "q_s"));
    try enc.setTensor(spec.ok, comptime prep.bufSlot(ROOT_ANGLES, "ok"));
    try enc.setTensor(spec.ov, comptime prep.bufSlot(ROOT_ANGLES, "ov"));
    try enc.setValue(graphs.AttnPrefillQkvPrepQuantAnglesParams, &p, comptime prep.paramsSlot(ROOT_ANGLES));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = prep.graphNameFromBundle(ATTN_PREFILL_QKV_PREP_ANGLES_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 512,
        },
    };
}

pub fn encodeAttnPrefillQkvPrepQuantAngles(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: AttnPrefillQkvPrepAnglesSpec,
) prep.DispatchError!prep.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, ATTN_PREFILL_QKV_PREP_ANGLES_BUNDLE);
    return encodeAttnPrefillQkvPrepQuantAnglesWithPso(enc, pso, spec);
}

pub const AttnPrefillQkvPrepKvBf16AnglesSpec = struct {
    /// `[S, q_s1]` bf16 (`q_s1 >= 8192`, e.g. 8192 or 9856 for joined `qkvi`).
    q_proj: qs.Tensor,
    /// `[S, k_s1]` bf16 (`k_col_off + 512 <= k_s1`).
    k_proj: qs.Tensor,
    /// `[S, v_s1]` bf16 (`v_col_off + 512 <= v_s1`).
    v_proj: qs.Tensor,
    /// `[256]` bf16 Q RMSNorm weight, 16-byte aligned.
    q_norm: qs.Tensor,
    /// `[256]` bf16 K RMSNorm weight, 16-byte aligned.
    k_norm: qs.Tensor,
    /// `[S, 64]` or `[1, S, 64]` f32 `[cos(32), sin(32)]` RoPE angles, 4-byte aligned.
    angles: qs.Tensor,
    /// `[1, 16, S, 256]` bf16 rotated Q output, 16-byte aligned.
    oq: qs.Tensor,
    /// `[1, 2, kv_cap, 256]` bf16 K output (`kv_write_off + S <= kv_cap`), 16-byte aligned.
    ok: qs.Tensor,
    /// `[1, 2, kv_cap, 256]` bf16 V output (`kv_write_off + S <= kv_cap`), 16-byte aligned.
    ov: qs.Tensor,
    eps: f32,
    k_col_off: u32 = 0,
    v_col_off: u32 = 0,
    kv_write_off: u32 = 0,
};

pub const AttnPrefillQkvPrepKvBf16AnglesArg = enum(u8) { q_proj, k_proj, v_proj, q_norm, k_norm, angles, oq, ok, ov };

fn validateDimsBf16Angles(
    facts: *const op_contract.Facts(AttnPrefillQkvPrepKvBf16AnglesArg),
    opts: AttnPrefillQkvPrepOpts,
) op_contract.Error!op_contract.Need(AttnPrefillQkvPrepKvBf16AnglesArg, AttnPrefillQkvPrepDims) {
    const qpf = facts.get(.q_proj) orelse return error.InvalidShape;
    const kpf = facts.get(.k_proj) orelse return error.InvalidShape;
    const vpf = facts.get(.v_proj) orelse return error.InvalidShape;
    const qnf = facts.get(.q_norm) orelse return error.InvalidShape;
    const knf = facts.get(.k_norm) orelse return error.InvalidShape;
    const af = facts.get(.angles) orelse return error.InvalidShape;
    const oqf = facts.get(.oq) orelse return error.InvalidShape;
    const okf = facts.get(.ok) orelse return error.InvalidShape;
    const ovf = facts.get(.ov) orelse return error.InvalidShape;

    const s = try op_contract.checkedPosDimU32(qpf.shape[0]);
    if (s < MIN_SEQ_LEN_ANGLES or s > MAX_SEQ_LEN) return error.InvalidShape;
    const q_s1 = try op_contract.checkedPosDimU32(qpf.shape[1]);
    if (q_s1 < HQ_SERVED * 512 or (q_s1 % 8) != 0) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(kpf.shape[0]) != s) return error.InvalidShape;
    const k_s1 = try op_contract.checkedPosDimU32(kpf.shape[1]);
    if ((k_s1 % 8) != 0 or (opts.k_col_off % 8) != 0) return error.InvalidShape;
    if (@as(u64, opts.k_col_off) + @as(u64, HK_SERVED) * HEAD_DIM > k_s1) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(vpf.shape[0]) != s) return error.InvalidShape;
    const v_s1 = try op_contract.checkedPosDimU32(vpf.shape[1]);
    if ((v_s1 % 8) != 0 or (opts.v_col_off % 8) != 0) return error.InvalidShape;
    if (@as(u64, opts.v_col_off) + @as(u64, HK_SERVED) * HEAD_DIM > v_s1) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(qpf, 16) or
        !op_contract.isByteOffsetAligned(kpf, 16) or
        !op_contract.isByteOffsetAligned(vpf, 16))
    {
        return error.InvalidShape;
    }

    if (try op_contract.checkedPosDimU32(qnf.shape[0]) != HEAD_DIM) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(knf.shape[0]) != HEAD_DIM) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(qnf, 16) or !op_contract.isByteOffsetAligned(knf, 16)) return error.InvalidShape;
    try checkAnglesShape(af, s);

    if (try op_contract.checkedPosDimU32(oqf.shape[0]) != 1 or
        try op_contract.checkedPosDimU32(oqf.shape[1]) != HQ_SERVED or
        try op_contract.checkedPosDimU32(oqf.shape[2]) != s or
        try op_contract.checkedPosDimU32(oqf.shape[3]) != HEAD_DIM)
    {
        return error.InvalidShape;
    }

    if (try op_contract.checkedPosDimU32(okf.shape[0]) != 1 or
        try op_contract.checkedPosDimU32(okf.shape[1]) != HK_SERVED or
        try op_contract.checkedPosDimU32(okf.shape[3]) != HEAD_DIM)
    {
        return error.InvalidShape;
    }
    const kv_cap = try op_contract.checkedPosDimU32(okf.shape[2]);
    if (@as(u64, opts.kv_write_off) + @as(u64, s) > kv_cap) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(ovf.shape[0]) != 1 or
        try op_contract.checkedPosDimU32(ovf.shape[1]) != HK_SERVED or
        try op_contract.checkedPosDimU32(ovf.shape[2]) != kv_cap or
        try op_contract.checkedPosDimU32(ovf.shape[3]) != HEAD_DIM)
    {
        return error.InvalidShape;
    }

    if (!op_contract.isByteOffsetAligned(oqf, 16) or
        !op_contract.isByteOffsetAligned(okf, 16) or
        !op_contract.isByteOffsetAligned(ovf, 16))
    {
        return error.InvalidShape;
    }

    return .{
        .dims = .{ .seq_len = s, .q_s1 = q_s1, .k_s1 = k_s1, .v_s1 = v_s1, .kv_cap = kv_cap },
        .elems = .init(.{
            .q_proj = try op_contract.checkedMulU64(s, q_s1),
            .k_proj = try op_contract.checkedMulU64(s, k_s1),
            .v_proj = try op_contract.checkedMulU64(s, v_s1),
            .q_norm = HEAD_DIM,
            .k_norm = HEAD_DIM,
            .angles = try op_contract.checkedMulU64(s, ROPE_DIMS),
            .oq = try op_contract.checkedMulU64(HQ_SERVED * s, HEAD_DIM),
            .ok = try op_contract.checkedMulU64(HK_SERVED * kv_cap, HEAD_DIM),
            .ov = try op_contract.checkedMulU64(HK_SERVED * kv_cap, HEAD_DIM),
        }),
    };
}

pub const ATTN_PREFILL_QKV_PREP_BF16_ANGLES_CONTRACT: op_contract.OpContract(
    AttnPrefillQkvPrepKvBf16AnglesArg,
    prep.Route,
    AttnPrefillQkvPrepOpts,
    AttnPrefillQkvPrepDims,
) = .{
    .args = .init(.{
        .q_proj = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .k_proj = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .v_proj = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .q_norm = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .k_norm = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .angles = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(2, 3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .oq = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ok = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ov = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_attn_prefill_qkv_prep_kv_angles_bf16_metal_fn} }),
    .dims = validateDimsBf16Angles,
};

pub const ATTN_PREFILL_QKV_PREP_BF16_ANGLES_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.qsa_attn_prefill_qkv_prep_kv_angles_bf16_metal_fn,
    .msl_source = fusion_gen.qsa_attn_prefill_qkv_prep_kv_angles_bf16_metal_msl,
    .math_mode = fusion_gen.qsa_attn_prefill_qkv_prep_kv_angles_bf16_metal_math_mode,
};

pub fn encodeAttnPrefillQkvPrepKvBf16AnglesWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: AttnPrefillQkvPrepKvBf16AnglesSpec,
) prep.DispatchError!prep.DispatchResult {
    if (!std.math.isFinite(spec.eps) or spec.eps < 0.0) return error.InvalidShape;
    const facts: op_contract.Facts(AttnPrefillQkvPrepKvBf16AnglesArg) = .init(.{
        .q_proj = spec.q_proj.facts(),
        .k_proj = spec.k_proj.facts(),
        .v_proj = spec.v_proj.facts(),
        .q_norm = spec.q_norm.facts(),
        .k_norm = spec.k_norm.facts(),
        .angles = spec.angles.facts(),
        .oq = spec.oq.facts(),
        .ok = spec.ok.facts(),
        .ov = spec.ov.facts(),
    });
    const opts: AttnPrefillQkvPrepOpts = .{
        .k_col_off = spec.k_col_off,
        .v_col_off = spec.v_col_off,
        .kv_write_off = spec.kv_write_off,
    };
    const v = try op_contract.validate(&ATTN_PREFILL_QKV_PREP_BF16_ANGLES_CONTRACT, .metal, &facts, opts);
    if (pso.simd_width != prep.SIMD_WIDTH or pso.max_tg_threads < TG_THREADS) return error.OccupancyFloorFailed;

    const p: graphs.AttnPrefillQkvPrepKvBf16AnglesParams = .{
        .seq_len = v.dims.seq_len,
        .eps = spec.eps,
        .hq = HQ_SERVED,
        .hk = HK_SERVED,
        .q_s1 = v.dims.q_s1,
        .q_s2 = 1,
        .k_s1 = v.dims.k_s1,
        .k_s2 = 1,
        .k_col_off = spec.k_col_off,
        .v_s1 = v.dims.v_s1,
        .v_s2 = 1,
        .v_col_off = spec.v_col_off,
        .kv_cap = v.dims.kv_cap,
        .kv_write_off = spec.kv_write_off,
    };
    const total_tgs: u32 = (HQ_SERVED / 8) * v.dims.seq_len + ((v.dims.seq_len + 1) >> 1);
    const grid: [3]u32 = .{ total_tgs, 1, 1 };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.q_proj, comptime prep.bufSlot(ROOT_BF16_ANGLES, "q_proj"));
    try enc.setTensorReadOnly(spec.k_proj, comptime prep.bufSlot(ROOT_BF16_ANGLES, "k_proj"));
    try enc.setTensorReadOnly(spec.v_proj, comptime prep.bufSlot(ROOT_BF16_ANGLES, "v_proj"));
    try enc.setTensorReadOnly(spec.q_norm, comptime prep.bufSlot(ROOT_BF16_ANGLES, "q_norm"));
    try enc.setTensorReadOnly(spec.k_norm, comptime prep.bufSlot(ROOT_BF16_ANGLES, "k_norm"));
    try enc.setTensorReadOnly(spec.angles, comptime prep.bufSlot(ROOT_BF16_ANGLES, "angles"));
    try enc.setTensor(spec.oq, comptime prep.bufSlot(ROOT_BF16_ANGLES, "oq"));
    try enc.setTensor(spec.ok, comptime prep.bufSlot(ROOT_BF16_ANGLES, "ok"));
    try enc.setTensor(spec.ov, comptime prep.bufSlot(ROOT_BF16_ANGLES, "ov"));
    try enc.setValue(graphs.AttnPrefillQkvPrepKvBf16AnglesParams, &p, comptime prep.paramsSlot(ROOT_BF16_ANGLES));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = prep.graphNameFromBundle(ATTN_PREFILL_QKV_PREP_BF16_ANGLES_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 512,
        },
    };
}

pub fn encodeAttnPrefillQkvPrepKvBf16Angles(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: AttnPrefillQkvPrepKvBf16AnglesSpec,
) prep.DispatchError!prep.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, ATTN_PREFILL_QKV_PREP_BF16_ANGLES_BUNDLE);
    return encodeAttnPrefillQkvPrepKvBf16AnglesWithPso(enc, pso, spec);
}

test "qsa/attn_prefill_qkv_prep: contract accepts joined qkvi & direct KV cache write and refuses OOB/small S/bad stride/misalignment" {
    const s: usize = 64;
    const ok_joined: op_contract.Facts(AttnPrefillQkvPrepArg) = .init(.{
        .q_proj = prep.makeFakeFacts(&.{ s, 9856 }, .bfloat16, 1),
        .k_proj = prep.makeFakeFacts(&.{ s, 9856 }, .bfloat16, 1),
        .v_proj = prep.makeFakeFacts(&.{ s, 9856 }, .bfloat16, 1),
        .q_norm = prep.makeFakeFacts(&.{HEAD_DIM}, .bfloat16, 2),
        .k_norm = prep.makeFakeFacts(&.{HEAD_DIM}, .bfloat16, 3),
        .q_q = prep.makeFakeFacts(&.{ 1, HQ_SERVED, s, HEAD_DIM }, .int8, 4),
        .q_s = prep.makeFakeFacts(&.{HQ_SERVED * s}, .float32, 5),
        .ok = prep.makeFakeFacts(&.{ 1, HK_SERVED, 32768, HEAD_DIM }, .bfloat16, 6),
        .ov = prep.makeFakeFacts(&.{ 1, HK_SERVED, 32768, HEAD_DIM }, .bfloat16, 7),
    });
    const ok_opts: AttnPrefillQkvPrepOpts = .{
        .k_col_off = 8192,
        .v_col_off = 8704,
        .kv_write_off = 512,
    };
    const v = try op_contract.validate(&ATTN_PREFILL_QKV_PREP_CONTRACT, .metal, &ok_joined, ok_opts);
    try std.testing.expectEqual(@as(u32, 64), v.dims.seq_len);
    try std.testing.expectEqual(@as(u32, 32768), v.dims.kv_cap);

    // One-past minimum S (63 < MIN_SEQ_LEN=64) must refuse.
    const small_s: usize = MIN_SEQ_LEN - 1;
    const bad_s: op_contract.Facts(AttnPrefillQkvPrepArg) = .init(.{
        .q_proj = prep.makeFakeFacts(&.{ small_s, 9856 }, .bfloat16, 1),
        .k_proj = prep.makeFakeFacts(&.{ small_s, 9856 }, .bfloat16, 1),
        .v_proj = prep.makeFakeFacts(&.{ small_s, 9856 }, .bfloat16, 1),
        .q_norm = prep.makeFakeFacts(&.{HEAD_DIM}, .bfloat16, 2),
        .k_norm = prep.makeFakeFacts(&.{HEAD_DIM}, .bfloat16, 3),
        .q_q = prep.makeFakeFacts(&.{ 1, HQ_SERVED, small_s, HEAD_DIM }, .int8, 4),
        .q_s = prep.makeFakeFacts(&.{HQ_SERVED * small_s}, .float32, 5),
        .ok = prep.makeFakeFacts(&.{ 1, HK_SERVED, 32768, HEAD_DIM }, .bfloat16, 6),
        .ov = prep.makeFakeFacts(&.{ 1, HK_SERVED, 32768, HEAD_DIM }, .bfloat16, 7),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ATTN_PREFILL_QKV_PREP_CONTRACT, .metal, &bad_s, ok_opts));

    // OOB kv_write_off + S > kv_cap must refuse.
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ATTN_PREFILL_QKV_PREP_CONTRACT, .metal, &ok_joined, .{
        .k_col_off = 8192,
        .v_col_off = 8704,
        .kv_write_off = 32720,
    }));

    // Non-multiple-of-8 column offsets and row strides must refuse (keeps 16B uint4 path exact).
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ATTN_PREFILL_QKV_PREP_CONTRACT, .metal, &ok_joined, .{
        .k_col_off = 8196,
        .v_col_off = 8704,
        .kv_write_off = 0,
    }));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ATTN_PREFILL_QKV_PREP_CONTRACT, .metal, &ok_joined, .{
        .k_col_off = 8192,
        .v_col_off = 8708,
        .kv_write_off = 0,
    }));
    var bad_qs1 = ok_joined;
    bad_qs1.set(.q_proj, prep.makeFakeFacts(&.{ s, 8196 }, .bfloat16, 10));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ATTN_PREFILL_QKV_PREP_CONTRACT, .metal, &bad_qs1, ok_opts));
    var bad_ks1 = ok_joined;
    bad_ks1.set(.k_proj, prep.makeFakeFacts(&.{ s, 9860 }, .bfloat16, 11));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ATTN_PREFILL_QKV_PREP_CONTRACT, .metal, &bad_ks1, ok_opts));
    var bad_vs1 = ok_joined;
    bad_vs1.set(.v_proj, prep.makeFakeFacts(&.{ s, 9860 }, .bfloat16, 12));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ATTN_PREFILL_QKV_PREP_CONTRACT, .metal, &bad_vs1, ok_opts));

    // Alignment negative tests: every checked operand must refuse misaligned byte offsets.
    const align_cases = [_]struct { arg: AttnPrefillQkvPrepArg, bad_off: usize }{
        .{ .arg = .q_proj, .bad_off = 8 },
        .{ .arg = .k_proj, .bad_off = 8 },
        .{ .arg = .v_proj, .bad_off = 8 },
        .{ .arg = .q_norm, .bad_off = 8 },
        .{ .arg = .k_norm, .bad_off = 8 },
        .{ .arg = .q_q, .bad_off = 4 },
        .{ .arg = .q_s, .bad_off = 2 },
        .{ .arg = .ok, .bad_off = 8 },
        .{ .arg = .ov, .bad_off = 8 },
    };
    for (align_cases) |tc| {
        var f = ok_joined;
        var bad = f.get(tc.arg).?;
        bad.byte_offset = tc.bad_off;
        f.set(tc.arg, bad);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&ATTN_PREFILL_QKV_PREP_CONTRACT, .metal, &f, ok_opts));
    }
}

test "qsa/attn_prefill_qkv_prep_bf16: contract accepts joined qkvi & separate buffers and refuses OOB/small S/bad stride/misalignment/dtype/alias" {
    const s: usize = 64;
    const ok_joined: op_contract.Facts(AttnPrefillQkvPrepKvBf16Arg) = .init(.{
        .q_proj = prep.makeFakeFacts(&.{ s, 9856 }, .bfloat16, 1),
        .k_proj = prep.makeFakeFacts(&.{ s, 9856 }, .bfloat16, 1),
        .v_proj = prep.makeFakeFacts(&.{ s, 9856 }, .bfloat16, 1),
        .q_norm = prep.makeFakeFacts(&.{HEAD_DIM}, .bfloat16, 2),
        .k_norm = prep.makeFakeFacts(&.{HEAD_DIM}, .bfloat16, 3),
        .oq = prep.makeFakeFacts(&.{ 1, HQ_SERVED, s, HEAD_DIM }, .bfloat16, 4),
        .ok = prep.makeFakeFacts(&.{ 1, HK_SERVED, 32768, HEAD_DIM }, .bfloat16, 5),
        .ov = prep.makeFakeFacts(&.{ 1, HK_SERVED, 32768, HEAD_DIM }, .bfloat16, 6),
    });
    const ok_opts: AttnPrefillQkvPrepOpts = .{
        .k_col_off = 8192,
        .v_col_off = 8704,
        .kv_write_off = 512,
    };
    const v = try op_contract.validate(&ATTN_PREFILL_QKV_PREP_BF16_CONTRACT, .metal, &ok_joined, ok_opts);
    try std.testing.expectEqual(@as(u32, 64), v.dims.seq_len);
    try std.testing.expectEqual(@as(u32, 32768), v.dims.kv_cap);

    // Separate Q/K/V projections at M=2048 compact KV also accepted.
    const s2048: usize = 2048;
    const ok_sep: op_contract.Facts(AttnPrefillQkvPrepKvBf16Arg) = .init(.{
        .q_proj = prep.makeFakeFacts(&.{ s2048, 8192 }, .bfloat16, 10),
        .k_proj = prep.makeFakeFacts(&.{ s2048, 512 }, .bfloat16, 11),
        .v_proj = prep.makeFakeFacts(&.{ s2048, 512 }, .bfloat16, 12),
        .q_norm = prep.makeFakeFacts(&.{HEAD_DIM}, .bfloat16, 13),
        .k_norm = prep.makeFakeFacts(&.{HEAD_DIM}, .bfloat16, 14),
        .oq = prep.makeFakeFacts(&.{ 1, HQ_SERVED, s2048, HEAD_DIM }, .bfloat16, 15),
        .ok = prep.makeFakeFacts(&.{ 1, HK_SERVED, s2048, HEAD_DIM }, .bfloat16, 16),
        .ov = prep.makeFakeFacts(&.{ 1, HK_SERVED, s2048, HEAD_DIM }, .bfloat16, 17),
    });
    const v2048 = try op_contract.validate(&ATTN_PREFILL_QKV_PREP_BF16_CONTRACT, .metal, &ok_sep, .{
        .k_col_off = 0,
        .v_col_off = 0,
        .kv_write_off = 0,
    });
    try std.testing.expectEqual(@as(u32, 2048), v2048.dims.seq_len);

    // S=63 (< MIN_SEQ_LEN=64) refuses.
    const small_s: usize = MIN_SEQ_LEN - 1;
    const bad_s: op_contract.Facts(AttnPrefillQkvPrepKvBf16Arg) = .init(.{
        .q_proj = prep.makeFakeFacts(&.{ small_s, 9856 }, .bfloat16, 1),
        .k_proj = prep.makeFakeFacts(&.{ small_s, 9856 }, .bfloat16, 1),
        .v_proj = prep.makeFakeFacts(&.{ small_s, 9856 }, .bfloat16, 1),
        .q_norm = prep.makeFakeFacts(&.{HEAD_DIM}, .bfloat16, 2),
        .k_norm = prep.makeFakeFacts(&.{HEAD_DIM}, .bfloat16, 3),
        .oq = prep.makeFakeFacts(&.{ 1, HQ_SERVED, small_s, HEAD_DIM }, .bfloat16, 4),
        .ok = prep.makeFakeFacts(&.{ 1, HK_SERVED, 32768, HEAD_DIM }, .bfloat16, 5),
        .ov = prep.makeFakeFacts(&.{ 1, HK_SERVED, 32768, HEAD_DIM }, .bfloat16, 6),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ATTN_PREFILL_QKV_PREP_BF16_CONTRACT, .metal, &bad_s, ok_opts));

    // OOB kv_write_off + S > kv_cap refuses.
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ATTN_PREFILL_QKV_PREP_BF16_CONTRACT, .metal, &ok_joined, .{
        .k_col_off = 8192,
        .v_col_off = 8704,
        .kv_write_off = 32720,
    }));

    // Non-multiple-of-8 column offsets / strides refuse.
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ATTN_PREFILL_QKV_PREP_BF16_CONTRACT, .metal, &ok_joined, .{
        .k_col_off = 8196,
        .v_col_off = 8704,
        .kv_write_off = 0,
    }));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ATTN_PREFILL_QKV_PREP_BF16_CONTRACT, .metal, &ok_joined, .{
        .k_col_off = 8192,
        .v_col_off = 8708,
        .kv_write_off = 0,
    }));

    // Wrong dtype on oq refuses.
    var bad_dt = ok_joined;
    bad_dt.set(.oq, prep.makeFakeFacts(&.{ 1, HQ_SERVED, s, HEAD_DIM }, .int8, 4));
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&ATTN_PREFILL_QKV_PREP_BF16_CONTRACT, .metal, &bad_dt, ok_opts));

    // Aliasing oq == q_proj and ok == ov refuses.
    var alias_in = ok_joined;
    alias_in.set(.oq, prep.makeFakeFacts(&.{ 1, HQ_SERVED, s, HEAD_DIM }, .bfloat16, 1));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ATTN_PREFILL_QKV_PREP_BF16_CONTRACT, .metal, &alias_in, ok_opts));
    var alias_out = ok_joined;
    alias_out.set(.ov, prep.makeFakeFacts(&.{ 1, HK_SERVED, 32768, HEAD_DIM }, .bfloat16, 5));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ATTN_PREFILL_QKV_PREP_BF16_CONTRACT, .metal, &alias_out, ok_opts));

    // Alignment negative tests on all 8 operands (all require 16B alignment).
    const align_cases_bf16 = [_]AttnPrefillQkvPrepKvBf16Arg{ .q_proj, .k_proj, .v_proj, .q_norm, .k_norm, .oq, .ok, .ov };
    for (align_cases_bf16) |arg| {
        var f = ok_joined;
        var bad = f.get(arg).?;
        bad.byte_offset = 8;
        f.set(arg, bad);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&ATTN_PREFILL_QKV_PREP_BF16_CONTRACT, .metal, &f, ok_opts));
    }
}

test "qsa/attn_prefill_qkv_prep_angles: contracts accept S=1..65536 rank 2/3 angles and refuse bad angles/OOB/misalignment/alias" {
    const ok_opts: AttnPrefillQkvPrepOpts = .{
        .k_col_off = 8192,
        .v_col_off = 8704,
        .kv_write_off = 128,
    };
    for ([_]usize{ 1, 33, 64, 257 }) |s| {
        const q_ok: op_contract.Facts(AttnPrefillQkvPrepAnglesArg) = .init(.{
            .q_proj = prep.makeFakeFacts(&.{ s, 9856 }, .bfloat16, 1),
            .k_proj = prep.makeFakeFacts(&.{ s, 9856 }, .bfloat16, 1),
            .v_proj = prep.makeFakeFacts(&.{ s, 9856 }, .bfloat16, 1),
            .q_norm = prep.makeFakeFacts(&.{HEAD_DIM}, .bfloat16, 2),
            .k_norm = prep.makeFakeFacts(&.{HEAD_DIM}, .bfloat16, 3),
            .angles = prep.makeFakeFacts(&.{ s, ROPE_DIMS }, .float32, 4),
            .q_q = prep.makeFakeFacts(&.{ 1, HQ_SERVED, s, HEAD_DIM }, .int8, 5),
            .q_s = prep.makeFakeFacts(&.{HQ_SERVED * s}, .float32, 6),
            .ok = prep.makeFakeFacts(&.{ 1, HK_SERVED, 4096, HEAD_DIM }, .bfloat16, 7),
            .ov = prep.makeFakeFacts(&.{ 1, HK_SERVED, 4096, HEAD_DIM }, .bfloat16, 8),
        });
        const vq = try op_contract.validate(&ATTN_PREFILL_QKV_PREP_ANGLES_CONTRACT, .metal, &q_ok, ok_opts);
        try std.testing.expectEqual(@as(u32, @intCast(s)), vq.dims.seq_len);

        const b_ok: op_contract.Facts(AttnPrefillQkvPrepKvBf16AnglesArg) = .init(.{
            .q_proj = prep.makeFakeFacts(&.{ s, 9856 }, .bfloat16, 1),
            .k_proj = prep.makeFakeFacts(&.{ s, 9856 }, .bfloat16, 1),
            .v_proj = prep.makeFakeFacts(&.{ s, 9856 }, .bfloat16, 1),
            .q_norm = prep.makeFakeFacts(&.{HEAD_DIM}, .bfloat16, 2),
            .k_norm = prep.makeFakeFacts(&.{HEAD_DIM}, .bfloat16, 3),
            .angles = prep.makeFakeFacts(&.{ 1, s, ROPE_DIMS }, .float32, 4),
            .oq = prep.makeFakeFacts(&.{ 1, HQ_SERVED, s, HEAD_DIM }, .bfloat16, 5),
            .ok = prep.makeFakeFacts(&.{ 1, HK_SERVED, 4096, HEAD_DIM }, .bfloat16, 6),
            .ov = prep.makeFakeFacts(&.{ 1, HK_SERVED, 4096, HEAD_DIM }, .bfloat16, 7),
        });
        const vb = try op_contract.validate(&ATTN_PREFILL_QKV_PREP_BF16_ANGLES_CONTRACT, .metal, &b_ok, ok_opts);
        try std.testing.expectEqual(@as(u32, @intCast(s)), vb.dims.seq_len);
    }

    const s: usize = 64;
    const base_q: op_contract.Facts(AttnPrefillQkvPrepAnglesArg) = .init(.{
        .q_proj = prep.makeFakeFacts(&.{ s, 9856 }, .bfloat16, 1),
        .k_proj = prep.makeFakeFacts(&.{ s, 9856 }, .bfloat16, 1),
        .v_proj = prep.makeFakeFacts(&.{ s, 9856 }, .bfloat16, 1),
        .q_norm = prep.makeFakeFacts(&.{HEAD_DIM}, .bfloat16, 2),
        .k_norm = prep.makeFakeFacts(&.{HEAD_DIM}, .bfloat16, 3),
        .angles = prep.makeFakeFacts(&.{ s, ROPE_DIMS }, .float32, 4),
        .q_q = prep.makeFakeFacts(&.{ 1, HQ_SERVED, s, HEAD_DIM }, .int8, 5),
        .q_s = prep.makeFakeFacts(&.{HQ_SERVED * s}, .float32, 6),
        .ok = prep.makeFakeFacts(&.{ 1, HK_SERVED, 4096, HEAD_DIM }, .bfloat16, 7),
        .ov = prep.makeFakeFacts(&.{ 1, HK_SERVED, 4096, HEAD_DIM }, .bfloat16, 8),
    });
    var bad_ang_rows = base_q;
    bad_ang_rows.set(.angles, prep.makeFakeFacts(&.{ s - 1, ROPE_DIMS }, .float32, 4));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ATTN_PREFILL_QKV_PREP_ANGLES_CONTRACT, .metal, &bad_ang_rows, ok_opts));
    var bad_ang_cols = base_q;
    bad_ang_cols.set(.angles, prep.makeFakeFacts(&.{ s, 32 }, .float32, 4));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ATTN_PREFILL_QKV_PREP_ANGLES_CONTRACT, .metal, &bad_ang_cols, ok_opts));
    var bad_ang_dt = base_q;
    bad_ang_dt.set(.angles, prep.makeFakeFacts(&.{ s, ROPE_DIMS }, .bfloat16, 4));
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&ATTN_PREFILL_QKV_PREP_ANGLES_CONTRACT, .metal, &bad_ang_dt, ok_opts));
    var bad_ang_align = base_q;
    var af = bad_ang_align.get(.angles).?;
    af.byte_offset = 2;
    bad_ang_align.set(.angles, af);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ATTN_PREFILL_QKV_PREP_ANGLES_CONTRACT, .metal, &bad_ang_align, ok_opts));
    var alias_qs = base_q;
    alias_qs.set(.q_s, prep.makeFakeFacts(&.{HQ_SERVED * s}, .float32, 4));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ATTN_PREFILL_QKV_PREP_ANGLES_CONTRACT, .metal, &alias_qs, ok_opts));

    const base_b: op_contract.Facts(AttnPrefillQkvPrepKvBf16AnglesArg) = .init(.{
        .q_proj = prep.makeFakeFacts(&.{ s, 9856 }, .bfloat16, 1),
        .k_proj = prep.makeFakeFacts(&.{ s, 9856 }, .bfloat16, 1),
        .v_proj = prep.makeFakeFacts(&.{ s, 9856 }, .bfloat16, 1),
        .q_norm = prep.makeFakeFacts(&.{HEAD_DIM}, .bfloat16, 2),
        .k_norm = prep.makeFakeFacts(&.{HEAD_DIM}, .bfloat16, 3),
        .angles = prep.makeFakeFacts(&.{ s, ROPE_DIMS }, .float32, 4),
        .oq = prep.makeFakeFacts(&.{ 1, HQ_SERVED, s, HEAD_DIM }, .bfloat16, 5),
        .ok = prep.makeFakeFacts(&.{ 1, HK_SERVED, 4096, HEAD_DIM }, .bfloat16, 6),
        .ov = prep.makeFakeFacts(&.{ 1, HK_SERVED, 4096, HEAD_DIM }, .bfloat16, 7),
    });
    var bad_b_ang = base_b;
    var baf = bad_b_ang.get(.angles).?;
    baf.byte_offset = 2;
    bad_b_ang.set(.angles, baf);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ATTN_PREFILL_QKV_PREP_BF16_ANGLES_CONTRACT, .metal, &bad_b_ang, ok_opts));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ATTN_PREFILL_QKV_PREP_BF16_ANGLES_CONTRACT, .metal, &base_b, .{
        .k_col_off = 8192,
        .v_col_off = 8704,
        .kv_write_off = 4033,
    }));
}
