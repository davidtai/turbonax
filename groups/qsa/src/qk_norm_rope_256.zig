// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `mlxserve_qk_norm_rope_256`
//! (`QsaQkNormRope256Core`, covering served rows L123 S=1, L243 S=8, L242 S=32).
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Whenever `q`, `k`, or `angles`
//! was written earlier in the same compute encoder, the caller MUST issue
//! `enc.memoryBarrierBuffers()` before calling `encodeQkNormRope256` / `encodeQkNormRope256WithPso`,
//! and again before any downstream attention kernel reads `oq` or `ok`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const prep = @import("prep.zig");

const op_contract = qs.op_contract;

pub const HQ: u32 = graphs.QK256_HQ;
pub const HK: u32 = graphs.QK256_HK;
pub const HEAD_DIM: u32 = graphs.QK256_HEAD_DIM;
pub const ROPE_DIMS: u32 = graphs.QK256_ROPE_DIMS;
pub const MIN_SEQ: u32 = graphs.QK256_MIN_SEQ;
pub const MAX_SEQ: u32 = graphs.QK256_MAX_SEQ;
pub const TG_THREADS: u32 = graphs.QK256_TG_THREADS;
pub const SMEM_BYTES: u32 = graphs.QK256_SMEM_BYTES;

pub const QkNormRope256Spec = struct {
    /// `[1, S, 16, 256]` or `[S, 16, 256]` BF16, row-contiguous, 8-byte aligned.
    q: qs.Tensor,
    /// `[1, S, 2, 256]` or `[S, 2, 256]` BF16, row-contiguous, 8-byte aligned.
    k: qs.Tensor,
    /// `[256]` BF16, row-contiguous, 8-byte aligned.
    qw: qs.Tensor,
    /// `[256]` BF16, row-contiguous, 8-byte aligned.
    kw: qs.Tensor,
    /// `[S * 64]` or `[S, 64]` F32 cos|sin table, row-contiguous, 16-byte aligned.
    angles: qs.Tensor,
    /// `[1, 16, S, 256]` or `[16, S, 256]` BF16, row-contiguous, 8-byte aligned, non-aliasing.
    oq: qs.Tensor,
    /// `[1, 2, S, 256]` or `[2, S, 256]` BF16, row-contiguous, 8-byte aligned, non-aliasing.
    ok: qs.Tensor,
    /// RMSNorm epsilon (finite, `>= 0.0`).
    eps: f32 = 1e-6,
};

pub const QkNormRope256Arg = enum(u8) { q, k, qw, kw, angles, oq, ok };
pub const QkNormRope256Opts = struct {
    eps: f32,
};
pub const QkNormRope256Dims = struct {
    seq_len: u32,
};

fn parseInputSeq(f: op_contract.ArgFacts, expected_heads: u32) op_contract.Error!u32 {
    if (f.ndim == 4) {
        if (f.shape[0] != 1 or f.shape[2] != @as(i32, @intCast(expected_heads)) or f.shape[3] != @as(i32, @intCast(HEAD_DIM))) {
            return error.InvalidShape;
        }
        return op_contract.checkedPosDimU32(f.shape[1]);
    }
    if (f.ndim == 3) {
        if (f.shape[1] != @as(i32, @intCast(expected_heads)) or f.shape[2] != @as(i32, @intCast(HEAD_DIM))) {
            return error.InvalidShape;
        }
        return op_contract.checkedPosDimU32(f.shape[0]);
    }
    return error.InvalidShape;
}

fn checkOutputShape(f: op_contract.ArgFacts, expected_heads: u32, seq_len: u32) op_contract.Error!void {
    const h_i: i32 = @intCast(expected_heads);
    const s_i: i32 = @intCast(seq_len);
    const d_i: i32 = @intCast(HEAD_DIM);
    if (f.ndim == 4) {
        if (f.shape[0] != 1 or f.shape[1] != h_i or f.shape[2] != s_i or f.shape[3] != d_i) return error.InvalidShape;
        return;
    }
    if (f.ndim == 3) {
        if (f.shape[0] != h_i or f.shape[1] != s_i or f.shape[2] != d_i) return error.InvalidShape;
        return;
    }
    return error.InvalidShape;
}

fn validateQkNormRope256Dims(
    facts: *const op_contract.Facts(QkNormRope256Arg),
    opts: QkNormRope256Opts,
) op_contract.Error!op_contract.Need(QkNormRope256Arg, QkNormRope256Dims) {
    if (!std.math.isFinite(opts.eps) or opts.eps < 0.0) return error.InvalidShape;

    const qf = facts.get(.q) orelse return error.InvalidShape;
    const kf = facts.get(.k) orelse return error.InvalidShape;
    const qwf = facts.get(.qw) orelse return error.InvalidShape;
    const kwf = facts.get(.kw) orelse return error.InvalidShape;
    const af = facts.get(.angles) orelse return error.InvalidShape;
    const oqf = facts.get(.oq) orelse return error.InvalidShape;
    const okf = facts.get(.ok) orelse return error.InvalidShape;

    const seq_q = try parseInputSeq(qf, HQ);
    const seq_k = try parseInputSeq(kf, HK);
    if (seq_q != seq_k or seq_q < MIN_SEQ or seq_q > MAX_SEQ) return error.InvalidShape;

    if (qwf.ndim != 1 or qwf.shape[0] != @as(i32, @intCast(HEAD_DIM))) return error.InvalidShape;
    if (kwf.ndim != 1 or kwf.shape[0] != @as(i32, @intCast(HEAD_DIM))) return error.InvalidShape;

    const angle_elems = try op_contract.checkedMulU64(seq_q, ROPE_DIMS);
    if (af.ndim == 1) {
        if (try op_contract.checkedPosDimU32(af.shape[0]) != @as(u32, @intCast(angle_elems))) return error.InvalidShape;
    } else if (af.ndim == 2) {
        if (af.shape[0] != @as(i32, @intCast(seq_q)) or af.shape[1] != @as(i32, @intCast(ROPE_DIMS))) return error.InvalidShape;
    } else {
        return error.InvalidShape;
    }

    try checkOutputShape(oqf, HQ, seq_q);
    try checkOutputShape(okf, HK, seq_q);

    // Vectorized `vec<bfloat, 4>` (8 B) and `float4` (16 B) device accesses.
    if (!op_contract.isByteOffsetAligned(qf, 8) or
        !op_contract.isByteOffsetAligned(kf, 8) or
        !op_contract.isByteOffsetAligned(qwf, 8) or
        !op_contract.isByteOffsetAligned(kwf, 8) or
        !op_contract.isByteOffsetAligned(af, 16) or
        !op_contract.isByteOffsetAligned(oqf, 8) or
        !op_contract.isByteOffsetAligned(okf, 8))
    {
        return error.InvalidShape;
    }

    const q_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(seq_q, HQ), HEAD_DIM);
    const k_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(seq_q, HK), HEAD_DIM);
    return .{
        .dims = .{ .seq_len = seq_q },
        .elems = .init(.{
            .q = q_elems,
            .k = k_elems,
            .qw = HEAD_DIM,
            .kw = HEAD_DIM,
            .angles = angle_elems,
            .oq = q_elems,
            .ok = k_elems,
        }),
    };
}

/// Fail-closed contract for `qsa_qk_norm_rope_256_bf16`.
/// Caller MUST issue `enc.memoryBarrierBuffers()` before calling if inputs were written earlier
/// in the same compute encoder, and again before downstream attention reads `oq` / `ok`.
pub const QK_NORM_ROPE_256_CONTRACT: op_contract.OpContract(
    QkNormRope256Arg,
    prep.Route,
    QkNormRope256Opts,
    QkNormRope256Dims,
) = .{
    .args = .init(.{
        .q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(3, 4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .k = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(3, 4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .qw = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .kw = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .angles = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .oq = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(3, 4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ok = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(3, 4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_qk_norm_rope_256_bf16_metal_fn} }),
    .dims = validateQkNormRope256Dims,
};

pub const QK_NORM_ROPE_256_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.qsa_qk_norm_rope_256_bf16_metal_fn,
    .msl_source = fusion_gen.qsa_qk_norm_rope_256_bf16_metal_msl,
    .math_mode = fusion_gen.qsa_qk_norm_rope_256_bf16_metal_math_mode,
};

pub fn qkNormRope256Bundle() qs.KernelBundle {
    return QK_NORM_ROPE_256_BUNDLE;
}

pub fn encodeQkNormRope256WithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: QkNormRope256Spec,
) prep.DispatchError!prep.DispatchResult {
    const bundle = QK_NORM_ROPE_256_BUNDLE;
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.UnvalidatedDispatch;

    const facts: op_contract.Facts(QkNormRope256Arg) = .init(.{
        .q = spec.q.facts(),
        .k = spec.k.facts(),
        .qw = spec.qw.facts(),
        .kw = spec.kw.facts(),
        .angles = spec.angles.facts(),
        .oq = spec.oq.facts(),
        .ok = spec.ok.facts(),
    });
    const v = try op_contract.validate(&QK_NORM_ROPE_256_CONTRACT, .metal, &facts, .{ .eps = spec.eps });

    if (pso.max_tg_threads < TG_THREADS or pso.simd_width != prep.SIMD_WIDTH) {
        return error.OccupancyFloorFailed;
    }

    const root = graphs.graph_qsa_qk_norm_rope_256_bf16.single;
    const p = graphs.QkNormRope256Params{
        .seq_len = v.dims.seq_len,
        .eps_bits = @bitCast(spec.eps),
    };
    // Intentional 2D grid `(18, S, 1)` vs v1's 1D `(18*S, 1, 1)`: same threadgroup count and work
    // per thread, avoiding runtime integer div/mod for `(head, seq)` decoding.
    const grid: [3]u32 = .{ HQ + HK, v.dims.seq_len, 1 };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.q, comptime prep.bufSlot(root, "q"));
    try enc.setTensorReadOnly(spec.k, comptime prep.bufSlot(root, "k"));
    try enc.setTensorReadOnly(spec.qw, comptime prep.bufSlot(root, "qw"));
    try enc.setTensorReadOnly(spec.kw, comptime prep.bufSlot(root, "kw"));
    try enc.setTensorReadOnly(spec.angles, comptime prep.bufSlot(root, "angles"));
    try enc.setTensor(spec.oq, comptime prep.bufSlot(root, "oq"));
    try enc.setTensor(spec.ok, comptime prep.bufSlot(root, "ok"));
    try enc.setValue(graphs.QkNormRope256Params, &p, comptime prep.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = prep.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = SMEM_BYTES,
        },
    };
}

pub fn encodeQkNormRope256(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: QkNormRope256Spec,
) prep.DispatchError!prep.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, QK_NORM_ROPE_256_BUNDLE);
    return encodeQkNormRope256WithPso(enc, pso, spec);
}

// ── Host Unit Tests ──────────────────────────────────────────────────────────

fn mkFacts(shape: []const usize, dtype: op_contract.DType, buf_id: usize, byte_offset: usize) op_contract.ArgFacts {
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

test "qsa qk_norm_rope_256 host: accepts S in 1..32 and refuses out-of-domain, misalignment, aliasing, bad eps" {
    for ([_]usize{ MIN_SEQ, 8, MAX_SEQ }) |s| {
        const facts: op_contract.Facts(QkNormRope256Arg) = .init(.{
            .q = mkFacts(&.{ 1, s, HQ, HEAD_DIM }, .bfloat16, 1, 0),
            .k = mkFacts(&.{ 1, s, HK, HEAD_DIM }, .bfloat16, 2, 0),
            .qw = mkFacts(&.{HEAD_DIM}, .bfloat16, 3, 0),
            .kw = mkFacts(&.{HEAD_DIM}, .bfloat16, 4, 0),
            .angles = mkFacts(&.{s * ROPE_DIMS}, .float32, 5, 0),
            .oq = mkFacts(&.{ 1, HQ, s, HEAD_DIM }, .bfloat16, 6, 0),
            .ok = mkFacts(&.{ 1, HK, s, HEAD_DIM }, .bfloat16, 7, 0),
        });
        const v = try op_contract.validate(&QK_NORM_ROPE_256_CONTRACT, .metal, &facts, .{ .eps = 1e-6 });
        try std.testing.expectEqual(@as(u32, @intCast(s)), v.dims.seq_len);
    }

    // S = 0 and S = MAX_SEQ + 1 refused
    for ([_]usize{ 0, MAX_SEQ + 1 }) |bad_s| {
        const facts: op_contract.Facts(QkNormRope256Arg) = .init(.{
            .q = mkFacts(&.{ 1, bad_s, HQ, HEAD_DIM }, .bfloat16, 1, 0),
            .k = mkFacts(&.{ 1, bad_s, HK, HEAD_DIM }, .bfloat16, 2, 0),
            .qw = mkFacts(&.{HEAD_DIM}, .bfloat16, 3, 0),
            .kw = mkFacts(&.{HEAD_DIM}, .bfloat16, 4, 0),
            .angles = mkFacts(&.{bad_s * ROPE_DIMS}, .float32, 5, 0),
            .oq = mkFacts(&.{ 1, HQ, bad_s, HEAD_DIM }, .bfloat16, 6, 0),
            .ok = mkFacts(&.{ 1, HK, bad_s, HEAD_DIM }, .bfloat16, 7, 0),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&QK_NORM_ROPE_256_CONTRACT, .metal, &facts, .{ .eps = 1e-6 }));
    }

    // Negative / NaN / inf eps refused
    for ([_]f32{ -1e-6, std.math.nan(f32), std.math.inf(f32) }) |bad_eps| {
        const facts: op_contract.Facts(QkNormRope256Arg) = .init(.{
            .q = mkFacts(&.{ 1, 1, HQ, HEAD_DIM }, .bfloat16, 1, 0),
            .k = mkFacts(&.{ 1, 1, HK, HEAD_DIM }, .bfloat16, 2, 0),
            .qw = mkFacts(&.{HEAD_DIM}, .bfloat16, 3, 0),
            .kw = mkFacts(&.{HEAD_DIM}, .bfloat16, 4, 0),
            .angles = mkFacts(&.{ROPE_DIMS}, .float32, 5, 0),
            .oq = mkFacts(&.{ 1, HQ, 1, HEAD_DIM }, .bfloat16, 6, 0),
            .ok = mkFacts(&.{ 1, HK, 1, HEAD_DIM }, .bfloat16, 7, 0),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&QK_NORM_ROPE_256_CONTRACT, .metal, &facts, .{ .eps = bad_eps }));
    }

    // Misaligned offsets (2 B on bf16 vec4, 8 B on f32 float4) refused
    {
        const facts: op_contract.Facts(QkNormRope256Arg) = .init(.{
            .q = mkFacts(&.{ 1, 1, HQ, HEAD_DIM }, .bfloat16, 1, 2),
            .k = mkFacts(&.{ 1, 1, HK, HEAD_DIM }, .bfloat16, 2, 0),
            .qw = mkFacts(&.{HEAD_DIM}, .bfloat16, 3, 0),
            .kw = mkFacts(&.{HEAD_DIM}, .bfloat16, 4, 0),
            .angles = mkFacts(&.{ROPE_DIMS}, .float32, 5, 0),
            .oq = mkFacts(&.{ 1, HQ, 1, HEAD_DIM }, .bfloat16, 6, 0),
            .ok = mkFacts(&.{ 1, HK, 1, HEAD_DIM }, .bfloat16, 7, 0),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&QK_NORM_ROPE_256_CONTRACT, .metal, &facts, .{ .eps = 1e-6 }));
    }
    {
        const facts: op_contract.Facts(QkNormRope256Arg) = .init(.{
            .q = mkFacts(&.{ 1, 1, HQ, HEAD_DIM }, .bfloat16, 1, 0),
            .k = mkFacts(&.{ 1, 1, HK, HEAD_DIM }, .bfloat16, 2, 0),
            .qw = mkFacts(&.{HEAD_DIM}, .bfloat16, 3, 0),
            .kw = mkFacts(&.{HEAD_DIM}, .bfloat16, 4, 0),
            .angles = mkFacts(&.{ROPE_DIMS}, .float32, 5, 8),
            .oq = mkFacts(&.{ 1, HQ, 1, HEAD_DIM }, .bfloat16, 6, 0),
            .ok = mkFacts(&.{ 1, HK, 1, HEAD_DIM }, .bfloat16, 7, 0),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&QK_NORM_ROPE_256_CONTRACT, .metal, &facts, .{ .eps = 1e-6 }));
    }

    // Aliasing oq with q refused
    {
        const facts: op_contract.Facts(QkNormRope256Arg) = .init(.{
            .q = mkFacts(&.{ 1, 1, HQ, HEAD_DIM }, .bfloat16, 1, 0),
            .k = mkFacts(&.{ 1, 1, HK, HEAD_DIM }, .bfloat16, 2, 0),
            .qw = mkFacts(&.{HEAD_DIM}, .bfloat16, 3, 0),
            .kw = mkFacts(&.{HEAD_DIM}, .bfloat16, 4, 0),
            .angles = mkFacts(&.{ROPE_DIMS}, .float32, 5, 0),
            .oq = mkFacts(&.{ 1, HQ, 1, HEAD_DIM }, .bfloat16, 1, 0),
            .ok = mkFacts(&.{ 1, HK, 1, HEAD_DIM }, .bfloat16, 7, 0),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&QK_NORM_ROPE_256_CONTRACT, .metal, &facts, .{ .eps = 1e-6 }));
    }
}

test "qsa qk_norm_rope_256 host: WithPso rejects mismatched kernel_id" {
    var bad_pso: qs.Pipeline = undefined;
    bad_pso.max_tg_threads = 1024;
    bad_pso.simd_width = prep.SIMD_WIDTH;
    bad_pso.kernel_id = op_contract.kernelId("qs_fus__wrong_kernel");
    var dummy_enc: qs.Encoder = undefined;
    const dummy_spec: QkNormRope256Spec = undefined;
    try std.testing.expectError(
        error.UnvalidatedDispatch,
        encodeQkNormRope256WithPso(&dummy_enc, bad_pso, dummy_spec),
    );
}
