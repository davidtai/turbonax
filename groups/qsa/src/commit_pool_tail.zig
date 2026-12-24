// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `qsa_commit_pool_tail_bf16`
//! (`QsaCommitPoolTailCore`: 1-dispatch fused QSA block-pool compression + in-place tail update).
//!
//! Replaces the 7-barrier QSA commit chain (`concatAxis2 -> cast -> reduceAxis(.mean) -> cast
//! -> rmsNorm -> rope -> copyStrided(pool)` + tail `copyStrided`) across speculative-tree commit,
//! prefill/decode QSA append, and MTP raw-key append with 0 scratch allocations and 0 internal barriers.
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Whenever `k_raw` or `raw_tail` was
//! written earlier in the same compute encoder, the caller MUST issue `enc.memoryBarrierBuffers()`
//! before calling `encodeCommitPoolTail` / `encodeCommitPoolTailWithPso`, and again before any
//! downstream QSA scoring or commit step reads `k_pool` or `raw_tail`. Multiple layers with
//! distinct `(k_raw, k_pool, raw_tail)` buffers may be encoded concurrently without barriers
//! between them.

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const prep = @import("prep.zig");

const op_contract = qs.op_contract;

pub const DOMAIN = graphs.COMMIT_POOL_TAIL_DOMAIN;
pub const RATIO: u32 = DOMAIN.ratio;
pub const IDX_DIM: u32 = DOMAIN.idx_dim;
pub const ROPE_DIMS: u32 = DOMAIN.rope_dims;
pub const TG_THREADS: u32 = DOMAIN.tg_threads;
pub const SMEM_BYTES: u32 = DOMAIN.smem_bytes;

pub const CommitPoolTailSpec = struct {
    /// `[n_rows, 128]` BF16, row-contiguous, 8-byte aligned (`1 <= n_rows <= DOMAIN.max_n_rows`).
    k_raw: qs.Tensor,
    /// `[128]` BF16, row-contiguous, 8-byte aligned.
    idx_k_norm: qs.Tensor,
    /// `[pool_cap, 128]` BF16, row-contiguous, 8-byte aligned, non-aliasing.
    /// Newly completed blocks are written to rows `[nb_cached .. nb_cached + n_new_clamped)`.
    k_pool: qs.Tensor,
    /// `[tail_cap, 128]` BF16 (`tail_cap >= 4`), row-contiguous, 8-byte aligned, non-aliasing.
    /// Updated in-place: reads old `[0..t_len)` and writes new `[0..rem)` race-free inside TG 0.
    raw_tail: qs.Tensor,
    /// Number of existing unpooled rows currently valid in `raw_tail[0..t_len)` (`0..3`).
    t_len: u32,
    /// Number of pooled blocks already committed in `k_pool` (`0 <= nb_cached <= pool_cap`).
    nb_cached: u32,
    /// Base token position offset for pooled-block RoPE (`pos = pos_base + (nb_cached + b) * 4`).
    pos_base: u32 = 0,
    /// RMSNorm epsilon (finite, `>= 0.0`).
    eps: f32 = 1e-6,
    /// RoPE base theta (finite, `> 0.0`).
    rope_theta: f32 = 10_000_000.0,
};

pub const CommitPoolTailResult = struct {
    /// Non-null when a GPU kernel launch was encoded; null only when validated inputs form
    /// `n_new_clamped == 0` and `rem == 0` (pool already at capacity and exact block boundary).
    dispatch: ?prep.DispatchResult,
    n_new_clamped: u32,
    new_nb_cached: u32,
    new_tail_len: u32,
};

pub const CommitPoolTailArg = enum(u8) { k_raw, idx_k_norm, k_pool, raw_tail };
pub const CommitPoolTailOpts = struct {
    t_len: u32,
    nb_cached: u32,
    pos_base: u32,
    eps: f32,
    rope_theta: f32,
};
pub const CommitPoolTailDims = struct {
    n_rows: u32,
    pool_cap: u32,
    tail_cap: u32,
    n_new: u32,
    n_new_clamped: u32,
    rem: u32,
};

fn validateCommitPoolTailDims(
    facts: *const op_contract.Facts(CommitPoolTailArg),
    opts: CommitPoolTailOpts,
) op_contract.Error!op_contract.Need(CommitPoolTailArg, CommitPoolTailDims) {
    if (opts.t_len >= RATIO) return error.InvalidShape;
    if (!std.math.isFinite(opts.eps) or opts.eps < 0.0) return error.InvalidShape;
    if (!std.math.isFinite(opts.rope_theta) or opts.rope_theta <= 0.0) return error.InvalidShape;
    if (!std.math.isFinite(std.math.log2(opts.rope_theta))) return error.InvalidShape;

    const krf = facts.get(.k_raw) orelse return error.InvalidShape;
    const knf = facts.get(.idx_k_norm) orelse return error.InvalidShape;
    const kpf = facts.get(.k_pool) orelse return error.InvalidShape;
    const rtf = facts.get(.raw_tail) orelse return error.InvalidShape;

    const n_rows = try op_contract.checkedPosDimU32(krf.shape[0]);
    const kr_d = try op_contract.checkedPosDimU32(krf.shape[1]);
    if (n_rows < DOMAIN.min_n_rows or n_rows > DOMAIN.max_n_rows or kr_d != IDX_DIM) {
        return error.InvalidShape;
    }

    if (try op_contract.checkedPosDimU32(knf.shape[0]) != IDX_DIM) return error.InvalidShape;

    const pool_cap = try op_contract.checkedPosDimU32(kpf.shape[0]);
    const kp_d = try op_contract.checkedPosDimU32(kpf.shape[1]);
    if (pool_cap > DOMAIN.max_pool_cap or kp_d != IDX_DIM) return error.InvalidShape;
    if (opts.nb_cached > pool_cap) return error.InvalidShape;

    const tail_cap = try op_contract.checkedPosDimU32(rtf.shape[0]);
    const rt_d = try op_contract.checkedPosDimU32(rtf.shape[1]);
    if (tail_cap < RATIO or rt_d != IDX_DIM) return error.InvalidShape;

    // Vectorized 8-byte (`uint2` = 4x bf16) device accesses on all four buffers.
    if (!op_contract.isByteOffsetAligned(krf, 8) or
        !op_contract.isByteOffsetAligned(knf, 8) or
        !op_contract.isByteOffsetAligned(kpf, 8) or
        !op_contract.isByteOffsetAligned(rtf, 8))
    {
        return error.InvalidShape;
    }

    const cat_len_u64 = @as(u64, opts.t_len) + @as(u64, n_rows);
    const n_new: u32 = @intCast(cat_len_u64 / RATIO);
    const rem: u32 = @intCast(cat_len_u64 % RATIO);
    const avail_blocks: u32 = pool_cap - opts.nb_cached;
    const n_new_clamped: u32 = @min(n_new, avail_blocks);

    // Guarantee exact IEEE-754 f32 representation of `pos = pos_base + (nb_cached + b) * 4`.
    if (n_new_clamped > 0) {
        const last_blk: u64 = @as(u64, opts.nb_cached) + @as(u64, n_new_clamped - 1);
        const max_pos: u64 = @as(u64, opts.pos_base) + last_blk * RATIO;
        if (max_pos > DOMAIN.max_rope_pos) return error.InvalidShape;
    }

    return .{
        .dims = .{
            .n_rows = n_rows,
            .pool_cap = pool_cap,
            .tail_cap = tail_cap,
            .n_new = n_new,
            .n_new_clamped = n_new_clamped,
            .rem = rem,
        },
        .elems = .init(.{
            .k_raw = try op_contract.checkedMulU64(n_rows, IDX_DIM),
            .idx_k_norm = IDX_DIM,
            .k_pool = try op_contract.checkedMulU64(pool_cap, IDX_DIM),
            .raw_tail = try op_contract.checkedMulU64(tail_cap, IDX_DIM),
        }),
    };
}

/// Fail-closed contract for `qsa_commit_pool_tail_bf16`.
/// Caller MUST issue `enc.memoryBarrierBuffers()` before calling if `k_raw` or `raw_tail` was
/// written earlier in the same compute encoder, and again before downstream consumers read
/// `k_pool` or `raw_tail`.
pub const COMMIT_POOL_TAIL_CONTRACT: op_contract.OpContract(
    CommitPoolTailArg,
    prep.Route,
    CommitPoolTailOpts,
    CommitPoolTailDims,
) = .{
    .args = .init(.{
        .k_raw = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .idx_k_norm = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .k_pool = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .raw_tail = .{ .role = .buffer_rw, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_commit_pool_tail_bf16_metal_fn} }),
    .dims = validateCommitPoolTailDims,
};

pub const COMMIT_POOL_TAIL_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.qsa_commit_pool_tail_bf16_metal_fn,
    .msl_source = fusion_gen.qsa_commit_pool_tail_bf16_metal_msl,
    .math_mode = fusion_gen.qsa_commit_pool_tail_bf16_metal_math_mode,
};

pub fn commitPoolTailBundle() qs.KernelBundle {
    return COMMIT_POOL_TAIL_BUNDLE;
}

pub fn encodeCommitPoolTailWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: CommitPoolTailSpec,
) prep.DispatchError!CommitPoolTailResult {
    const bundle = COMMIT_POOL_TAIL_BUNDLE;
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.UnvalidatedDispatch;

    const facts: op_contract.Facts(CommitPoolTailArg) = .init(.{
        .k_raw = spec.k_raw.facts(),
        .idx_k_norm = spec.idx_k_norm.facts(),
        .k_pool = spec.k_pool.facts(),
        .raw_tail = spec.raw_tail.facts(),
    });
    const v = try op_contract.validate(&COMMIT_POOL_TAIL_CONTRACT, .metal, &facts, .{
        .t_len = spec.t_len,
        .nb_cached = spec.nb_cached,
        .pos_base = spec.pos_base,
        .eps = spec.eps,
        .rope_theta = spec.rope_theta,
    });

    if (pso.max_tg_threads < TG_THREADS or pso.simd_width != prep.SIMD_WIDTH) {
        return error.OccupancyFloorFailed;
    }

    const new_nb_cached = spec.nb_cached + v.dims.n_new_clamped;
    if (v.dims.n_new_clamped == 0 and v.dims.rem == 0) {
        return .{
            .dispatch = null,
            .n_new_clamped = 0,
            .new_nb_cached = new_nb_cached,
            .new_tail_len = 0,
        };
    }

    const root = graphs.graph_qsa_commit_pool_tail_bf16.single;
    const p = graphs.CommitPoolTailParams{
        .n_rows = v.dims.n_rows,
        .t_len = spec.t_len,
        .nb_cached = spec.nb_cached,
        .n_new = v.dims.n_new,
        .n_new_clamped = v.dims.n_new_clamped,
        .rem = v.dims.rem,
        .pos_base = spec.pos_base,
        .eps = spec.eps,
        .log2_base = std.math.log2(spec.rope_theta),
    };
    const grid: [3]u32 = .{ @max(v.dims.n_new_clamped, 1), 1, 1 };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.k_raw, comptime prep.bufSlot(root, "k_raw"));
    try enc.setTensorReadOnly(spec.idx_k_norm, comptime prep.bufSlot(root, "idx_k_norm"));
    try enc.setTensor(spec.k_pool, comptime prep.bufSlot(root, "k_pool"));
    try enc.setTensor(spec.raw_tail, comptime prep.bufSlot(root, "raw_tail"));
    try enc.setValue(graphs.CommitPoolTailParams, &p, comptime prep.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .dispatch = .{
            .graph_name = prep.graphNameFromBundle(bundle),
            .grid = grid,
            .tg = tg,
            .metrics = .{
                .max_total_threads_per_threadgroup = pso.max_tg_threads,
                .thread_execution_width = pso.simd_width,
                .static_tg_memory_bytes = SMEM_BYTES,
            },
        },
        .n_new_clamped = v.dims.n_new_clamped,
        .new_nb_cached = new_nb_cached,
        .new_tail_len = v.dims.rem,
    };
}

pub fn encodeCommitPoolTail(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: CommitPoolTailSpec,
) prep.DispatchError!CommitPoolTailResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, COMMIT_POOL_TAIL_BUNDLE);
    return encodeCommitPoolTailWithPso(enc, pso, spec);
}

// ── Host Unit Tests ──────────────────────────────────────────────────────────

fn mkFacts(shape: []const usize, dtype: op_contract.DType, buf_id: usize, byte_offset: usize) op_contract.ArgFacts {
    var sh: [op_contract.MAX_DIMS]i32 = @splat(0);
    var st: [op_contract.MAX_DIMS]i64 = @splat(0);
    var acc: i64 = 1;
    var i: usize = shape.len;
    while (i > 0) {
        i -= 1;
        sh[i] = @intCast(shape[i]);
        st[i] = acc;
        acc *= @intCast(shape[i]);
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

fn validFacts(n_rows: usize, pool_cap: usize, tail_cap: usize) op_contract.Facts(CommitPoolTailArg) {
    return .init(.{
        .k_raw = mkFacts(&.{ n_rows, IDX_DIM }, .bfloat16, 1, 0),
        .idx_k_norm = mkFacts(&.{IDX_DIM}, .bfloat16, 2, 0),
        .k_pool = mkFacts(&.{ pool_cap, IDX_DIM }, .bfloat16, 3, 0),
        .raw_tail = mkFacts(&.{ tail_cap, IDX_DIM }, .bfloat16, 4, 0),
    });
}

test "qsa_commit_pool_tail: contract accepts valid boundaries, clamping, and pos_base" {
    // 1. Tail-only append: t_len=2, n_rows=1 -> n_new=0, n_new_clamped=0, rem=3.
    {
        const f = validFacts(1, 16, 4);
        const v = try op_contract.validate(&COMMIT_POOL_TAIL_CONTRACT, .metal, &f, .{
            .t_len = 2,
            .nb_cached = 0,
            .pos_base = 0,
            .eps = 1e-6,
            .rope_theta = 10_000_000.0,
        });
        try std.testing.expectEqual(@as(u32, 0), v.dims.n_new);
        try std.testing.expectEqual(@as(u32, 0), v.dims.n_new_clamped);
        try std.testing.expectEqual(@as(u32, 3), v.dims.rem);
    }

    // 2. Multi-block speculative commit: t_len=3, n_rows=8 -> cat=11, n_new=2, rem=3.
    {
        const f = validFacts(8, 8192, 4);
        const v = try op_contract.validate(&COMMIT_POOL_TAIL_CONTRACT, .metal, &f, .{
            .t_len = 3,
            .nb_cached = 4431,
            .pos_base = 0,
            .eps = 1e-6,
            .rope_theta = 10_000_000.0,
        });
        try std.testing.expectEqual(@as(u32, 2), v.dims.n_new);
        try std.testing.expectEqual(@as(u32, 2), v.dims.n_new_clamped);
        try std.testing.expectEqual(@as(u32, 3), v.dims.rem);
    }

    // 3. Pool capacity clamping: pool_cap=16, nb_cached=15, t_len=3, n_rows=8 -> n_new=2, clamped=1, rem=3.
    {
        const f = validFacts(8, 16, 4);
        const v = try op_contract.validate(&COMMIT_POOL_TAIL_CONTRACT, .metal, &f, .{
            .t_len = 3,
            .nb_cached = 15,
            .pos_base = 17_700,
            .eps = 0.0,
            .rope_theta = 10_000.0,
        });
        try std.testing.expectEqual(@as(u32, 2), v.dims.n_new);
        try std.testing.expectEqual(@as(u32, 1), v.dims.n_new_clamped);
        try std.testing.expectEqual(@as(u32, 3), v.dims.rem);
    }

    // 4. Full pool (`nb_cached == pool_cap`) accepted and clamps `n_new_clamped = 0` while preserving `n_new`.
    {
        const f = validFacts(5, 16, 4);
        const v = try op_contract.validate(&COMMIT_POOL_TAIL_CONTRACT, .metal, &f, .{
            .t_len = 2,
            .nb_cached = 16,
            .pos_base = 0,
            .eps = 1e-6,
            .rope_theta = 10_000_000.0,
        });
        try std.testing.expectEqual(@as(u32, 1), v.dims.n_new);
        try std.testing.expectEqual(@as(u32, 0), v.dims.n_new_clamped);
        try std.testing.expectEqual(@as(u32, 3), v.dims.rem);
    }

    // 5. Max boundaries (`DOMAIN.max_n_rows`, `DOMAIN.max_pool_cap`, exact `DOMAIN.max_rope_pos`).
    {
        const f = validFacts(DOMAIN.max_n_rows, DOMAIN.max_pool_cap, 4);
        const v = try op_contract.validate(&COMMIT_POOL_TAIL_CONTRACT, .metal, &f, .{
            .t_len = 0,
            .nb_cached = 0,
            .pos_base = DOMAIN.max_rope_pos - (DOMAIN.max_n_rows / RATIO - 1) * RATIO,
            .eps = 1e-6,
            .rope_theta = 10_000_000.0,
        });
        try std.testing.expectEqual(@as(u32, DOMAIN.max_n_rows / RATIO), v.dims.n_new_clamped);
    }
}

test "qsa_commit_pool_tail: contract fails closed on invalid shapes, scalars, alignment, and aliasing" {
    const ok_opts: CommitPoolTailOpts = .{
        .t_len = 1,
        .nb_cached = 4,
        .pos_base = 0,
        .eps = 1e-6,
        .rope_theta = 10_000_000.0,
    };

    // n_rows == 0 and n_rows > max_n_rows refused.
    {
        const f0 = validFacts(0, 16, 4);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&COMMIT_POOL_TAIL_CONTRACT, .metal, &f0, ok_opts));
        const fhi = validFacts(DOMAIN.max_n_rows + 1, 16, 4);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&COMMIT_POOL_TAIL_CONTRACT, .metal, &fhi, ok_opts));
    }

    // t_len >= 4 refused.
    {
        const f = validFacts(4, 16, 4);
        var opts = ok_opts;
        opts.t_len = RATIO;
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&COMMIT_POOL_TAIL_CONTRACT, .metal, &f, opts));
    }

    // nb_cached > pool_cap refused.
    {
        const f = validFacts(4, 16, 4);
        var opts = ok_opts;
        opts.nb_cached = 17;
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&COMMIT_POOL_TAIL_CONTRACT, .metal, &f, opts));
    }

    // tail_cap < 4 refused.
    {
        const f = validFacts(4, 16, 3);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&COMMIT_POOL_TAIL_CONTRACT, .metal, &f, ok_opts));
    }

    // RoPE pos > 2^24 refused.
    {
        const f = validFacts(4, 16, 4);
        var opts = ok_opts;
        opts.pos_base = DOMAIN.max_rope_pos + 1;
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&COMMIT_POOL_TAIL_CONTRACT, .metal, &f, opts));
    }

    // Bad eps / rope_theta refused.
    {
        const f = validFacts(4, 16, 4);
        for ([_]f32{ -1e-6, std.math.nan(f32), std.math.inf(f32) }) |bad_eps| {
            var opts = ok_opts;
            opts.eps = bad_eps;
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&COMMIT_POOL_TAIL_CONTRACT, .metal, &f, opts));
        }
        for ([_]f32{ 0.0, -10.0, std.math.nan(f32), std.math.inf(f32) }) |bad_theta| {
            var opts = ok_opts;
            opts.rope_theta = bad_theta;
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&COMMIT_POOL_TAIL_CONTRACT, .metal, &f, opts));
        }
    }

    // Misaligned byte offsets (4 B != 8 B) refused on every buffer.
    inline for (.{ .k_raw, .idx_k_norm, .k_pool, .raw_tail }) |field| {
        var f = validFacts(4, 16, 4);
        var af = f.get(field).?;
        af.byte_offset = 4;
        f.set(field, af);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&COMMIT_POOL_TAIL_CONTRACT, .metal, &f, ok_opts));
    }

    // Wrong dtype refused.
    {
        var f = validFacts(4, 16, 4);
        f.set(.k_raw, mkFacts(&.{ 4, IDX_DIM }, .float32, 1, 0));
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&COMMIT_POOL_TAIL_CONTRACT, .metal, &f, ok_opts));
    }

    // Aliasing between k_pool / raw_tail and any other buffer refused.
    {
        var f = validFacts(4, 16, 4);
        f.set(.k_pool, mkFacts(&.{ 16, IDX_DIM }, .bfloat16, 1, 0));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&COMMIT_POOL_TAIL_CONTRACT, .metal, &f, ok_opts));
    }
    {
        var f = validFacts(4, 16, 4);
        f.set(.raw_tail, mkFacts(&.{ 4, IDX_DIM }, .bfloat16, 1, 0));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&COMMIT_POOL_TAIL_CONTRACT, .metal, &f, ok_opts));
    }
    {
        var f = validFacts(4, 16, 4);
        f.set(.raw_tail, mkFacts(&.{ 4, IDX_DIM }, .bfloat16, 3, 0));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&COMMIT_POOL_TAIL_CONTRACT, .metal, &f, ok_opts));
    }
}

test "qsa_commit_pool_tail: WithPso rejects mismatched kernel_id" {
    var bad_pso: qs.Pipeline = undefined;
    bad_pso.max_tg_threads = 1024;
    bad_pso.simd_width = prep.SIMD_WIDTH;
    bad_pso.kernel_id = op_contract.kernelId("qs_fus__wrong_kernel");
    var dummy_enc: qs.Encoder = undefined;
    const dummy_spec: CommitPoolTailSpec = undefined;
    try std.testing.expectError(
        error.UnvalidatedDispatch,
        encodeCommitPoolTailWithPso(&dummy_enc, bad_pso, dummy_spec),
    );
}

test "qsa_commit_pool_tail: math mode is mlx_safe and ABI slots match generated layout" {
    try std.testing.expectEqual(qs.types.MathMode.mlx_safe, COMMIT_POOL_TAIL_BUNDLE.math_mode);
    const root = graphs.graph_qsa_commit_pool_tail_bf16.single;
    try std.testing.expectEqual(@as(u32, 0), comptime prep.bufSlot(root, "k_raw"));
    try std.testing.expectEqual(@as(u32, 1), comptime prep.bufSlot(root, "idx_k_norm"));
    try std.testing.expectEqual(@as(u32, 2), comptime prep.bufSlot(root, "k_pool"));
    try std.testing.expectEqual(@as(u32, 3), comptime prep.bufSlot(root, "raw_tail"));
    try std.testing.expectEqual(@as(u32, 4), comptime prep.paramsSlot(root));
}
