// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `tnx_qsa_pool_norm_rope_quant`
//! (`QsaPoolNormRopeQuantCore`, `QSA_KERNEL == 36`).
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Whenever `full_k` was written
//! earlier in the same compute encoder, the caller MUST issue `enc.memoryBarrierBuffers()`
//! before calling `encodePoolNormRopeQuant` / `encodePoolNormRopeQuantWithPso`, and again before
//! downstream QSA scoring reads `out_pool`, `out_q`, or `out_s`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const prep = @import("prep.zig");

const op_contract = qs.op_contract;

pub const RATIO: u32 = graphs.RATIO_SERVED;
pub const IDX_DIM: u32 = graphs.IDX_DIM;
pub const MIN_N_NEW: u32 = graphs.POOL_MIN_N_NEW;
pub const MAX_N_NEW: u32 = graphs.POOL_MAX_N_NEW;
pub const ROPE_DIMS_SERVED: u32 = graphs.POOL_ROPE_DIMS_SERVED;
pub const TG_THREADS: u32 = graphs.POOL_TG_THREADS;
pub const SMEM_BYTES: u32 = graphs.POOL_SMEM_BYTES;

pub const PoolNormRopeQuantSpec = struct {
    /// `[1, n_new * 4, 128]` BF16 (row-strided `s1 >= 128` allowed; unit inner stride `s2 == 1`).
    full_k: qs.Tensor,
    /// `[128]` BF16, row-contiguous.
    knorm: qs.Tensor,
    /// `[1, n_new, 128]` BF16, row-contiguous, non-aliasing.
    out_pool: qs.Tensor,
    /// `[1, n_new, 128]` I8, row-contiguous, non-aliasing.
    out_q: qs.Tensor,
    /// `[1, 1, n_new]` or `[1, n_new]` or `[n_new]` F32, row-contiguous, non-aliasing.
    out_s: qs.Tensor,
    nb_cached: u32 = 0,
    rope_dims: u32 = ROPE_DIMS_SERVED,
    rope_theta: f32 = 10_000_000.0,
    eps: f32 = 1e-6,
};

pub const PoolNormRopeQuantArg = enum(u8) { full_k, knorm, out_pool, out_q, out_s };
pub const PoolNormRopeQuantOpts = struct {
    rope_dims: u32,
    rope_theta: f32,
    eps: f32,
};
pub const PoolNormRopeQuantDims = struct {
    n_new: u32,
    full_k_s1: u32,
};

fn validatePoolNormRopeQuantDims(
    facts: *const op_contract.Facts(PoolNormRopeQuantArg),
    opts: PoolNormRopeQuantOpts,
) op_contract.Error!op_contract.Need(PoolNormRopeQuantArg, PoolNormRopeQuantDims) {
    if (opts.rope_dims != 0 and opts.rope_dims != ROPE_DIMS_SERVED) return error.InvalidShape;
    if (!std.math.isFinite(opts.eps) or opts.eps < 0.0) return error.InvalidShape;
    if (!std.math.isFinite(opts.rope_theta) or opts.rope_theta <= 0.0) return error.InvalidShape;

    const fkf = facts.get(.full_k) orelse return error.InvalidShape;
    const knf = facts.get(.knorm) orelse return error.InvalidShape;
    const opf = facts.get(.out_pool) orelse return error.InvalidShape;
    const oqf = facts.get(.out_q) orelse return error.InvalidShape;
    const osf = facts.get(.out_s) orelse return error.InvalidShape;

    if (fkf.shape[0] != 1 or fkf.shape[2] != @as(i32, @intCast(IDX_DIM))) return error.InvalidShape;
    const k_rows = try op_contract.checkedPosDimU32(fkf.shape[1]);
    if ((k_rows % RATIO) != 0) return error.InvalidShape;
    const n_new = k_rows / RATIO;
    if (n_new < MIN_N_NEW or n_new > MAX_N_NEW) return error.InvalidShape;

    const fk_s1 = try prep.checkedStrideU32(fkf.strides[1]);
    const fk_s2 = try prep.checkedStrideU32(fkf.strides[2]);
    if (fk_s2 != 1 or fk_s1 < IDX_DIM) return error.InvalidShape;

    if (knf.shape[0] != @as(i32, @intCast(IDX_DIM))) return error.InvalidShape;

    const n_i: i32 = @intCast(n_new);
    const d_i: i32 = @intCast(IDX_DIM);
    if (opf.shape[0] != 1 or opf.shape[1] != n_i or opf.shape[2] != d_i) return error.InvalidShape;
    if (oqf.shape[0] != 1 or oqf.shape[1] != n_i or oqf.shape[2] != d_i) return error.InvalidShape;

    if (osf.ndim == 3) {
        if (osf.shape[0] != 1 or osf.shape[1] != 1 or osf.shape[2] != n_i) return error.InvalidShape;
    } else if (osf.ndim == 2) {
        if (osf.shape[0] != 1 or osf.shape[1] != n_i) return error.InvalidShape;
    } else if (osf.ndim == 1) {
        if (osf.shape[0] != n_i) return error.InvalidShape;
    } else {
        return error.InvalidShape;
    }

    if (!op_contract.isByteOffsetAligned(fkf, 2) or
        !op_contract.isByteOffsetAligned(knf, 2) or
        !op_contract.isByteOffsetAligned(opf, 2) or
        !op_contract.isByteOffsetAligned(osf, 4))
    {
        return error.InvalidShape;
    }

    const fk_elems = try op_contract.checkedMulU64(k_rows, IDX_DIM);
    const out_elems = try op_contract.checkedMulU64(n_new, IDX_DIM);
    return .{
        .dims = .{ .n_new = n_new, .full_k_s1 = fk_s1 },
        .elems = .init(.{
            .full_k = fk_elems,
            .knorm = IDX_DIM,
            .out_pool = out_elems,
            .out_q = out_elems,
            .out_s = n_new,
        }),
    };
}

/// Fail-closed contract for `qsa_pool_norm_rope_quant_bf16`.
pub const POOL_NORM_ROPE_QUANT_CONTRACT: op_contract.OpContract(
    PoolNormRopeQuantArg,
    prep.Route,
    PoolNormRopeQuantOpts,
    PoolNormRopeQuantDims,
) = .{
    .args = .init(.{
        .full_k = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .knorm = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .out_pool = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .out_q = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .out_s = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(1, 3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_pool_norm_rope_quant_bf16_metal_fn} }),
    .dims = validatePoolNormRopeQuantDims,
};

pub const POOL_NORM_ROPE_QUANT_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.qsa_pool_norm_rope_quant_bf16_metal_fn,
    .msl_source = fusion_gen.qsa_pool_norm_rope_quant_bf16_metal_msl,
    .math_mode = fusion_gen.qsa_pool_norm_rope_quant_bf16_metal_math_mode,
};

pub fn poolNormRopeQuantBundle() qs.KernelBundle {
    return POOL_NORM_ROPE_QUANT_BUNDLE;
}

pub fn encodePoolNormRopeQuantWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: PoolNormRopeQuantSpec,
) prep.DispatchError!prep.DispatchResult {
    const bundle = POOL_NORM_ROPE_QUANT_BUNDLE;
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.UnvalidatedDispatch;

    const facts: op_contract.Facts(PoolNormRopeQuantArg) = .init(.{
        .full_k = spec.full_k.facts(),
        .knorm = spec.knorm.facts(),
        .out_pool = spec.out_pool.facts(),
        .out_q = spec.out_q.facts(),
        .out_s = spec.out_s.facts(),
    });
    const v = try op_contract.validate(&POOL_NORM_ROPE_QUANT_CONTRACT, .metal, &facts, .{
        .rope_dims = spec.rope_dims,
        .rope_theta = spec.rope_theta,
        .eps = spec.eps,
    });

    if (pso.max_tg_threads < TG_THREADS or pso.simd_width != prep.SIMD_WIDTH) {
        return error.OccupancyFloorFailed;
    }

    const root = graphs.graph_qsa_pool_norm_rope_quant_bf16.single;
    const p = graphs.PoolNormRopeQuantParams{
        .n_new = v.dims.n_new,
        .rope_dims = spec.rope_dims,
        .rope_theta_bits = @bitCast(spec.rope_theta),
        .eps_bits = @bitCast(spec.eps),
        .nb_cached = spec.nb_cached,
        .full_k_s1 = v.dims.full_k_s1,
    };
    const grid: [3]u32 = .{ prep.ceilDiv(v.dims.n_new, 4), 1, 1 };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.full_k, comptime prep.bufSlot(root, "full_k"));
    try enc.setTensorReadOnly(spec.knorm, comptime prep.bufSlot(root, "knorm"));
    try enc.setTensor(spec.out_pool, comptime prep.bufSlot(root, "out_pool"));
    try enc.setTensor(spec.out_q, comptime prep.bufSlot(root, "out_q"));
    try enc.setTensor(spec.out_s, comptime prep.bufSlot(root, "out_s"));
    try enc.setValue(graphs.PoolNormRopeQuantParams, &p, comptime prep.paramsSlot(root));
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

pub fn encodePoolNormRopeQuant(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: PoolNormRopeQuantSpec,
) prep.DispatchError!prep.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, POOL_NORM_ROPE_QUANT_BUNDLE);
    return encodePoolNormRopeQuantWithPso(enc, pso, spec);
}

// ── Host Unit Tests ──────────────────────────────────────────────────────────

fn mkStridedFacts(
    shape: []const usize,
    strides: []const i64,
    dtype: op_contract.DType,
    buf_id: usize,
    byte_offset: usize,
) op_contract.ArgFacts {
    var sh: [op_contract.MAX_DIMS]i32 = @splat(0);
    var st: [op_contract.MAX_DIMS]i64 = @splat(0);
    for (shape, 0..) |d, i| sh[i] = @intCast(d);
    for (strides, 0..) |s, i| st[i] = s;
    return .{
        .dtype = dtype,
        .ndim = @intCast(shape.len),
        .shape = sh,
        .strides = st,
        .buffer_id = buf_id,
        .byte_offset = byte_offset,
    };
}

fn mkContigFacts(shape: []const usize, dtype: op_contract.DType, buf_id: usize) op_contract.ArgFacts {
    var st: [op_contract.MAX_DIMS]i64 = @splat(0);
    var stride: i64 = 1;
    var i: usize = shape.len;
    while (i > 0) {
        i -= 1;
        st[i] = stride;
        stride *= @as(i64, @intCast(shape[i]));
    }
    return mkStridedFacts(shape, st[0..shape.len], dtype, buf_id, 0);
}

test "qsa pool_norm_rope_quant host: accepts boundary n_new, strided full_k, rope_dims {0,64}, and refuses invalid shapes" {
    for ([_]usize{ MIN_N_NEW, 5, MAX_N_NEW }) |n_new| {
        for ([_]u32{ 0, ROPE_DIMS_SERVED }) |rd| {
            const facts: op_contract.Facts(PoolNormRopeQuantArg) = .init(.{
                .full_k = mkStridedFacts(&.{ 1, n_new * RATIO, IDX_DIM }, &.{ @intCast(n_new * RATIO * 192), 192, 1 }, .bfloat16, 1, 0),
                .knorm = mkContigFacts(&.{IDX_DIM}, .bfloat16, 2),
                .out_pool = mkContigFacts(&.{ 1, n_new, IDX_DIM }, .bfloat16, 3),
                .out_q = mkContigFacts(&.{ 1, n_new, IDX_DIM }, .int8, 4),
                .out_s = mkContigFacts(&.{ 1, 1, n_new }, .float32, 5),
            });
            const v = try op_contract.validate(&POOL_NORM_ROPE_QUANT_CONTRACT, .metal, &facts, .{ .rope_dims = rd, .rope_theta = 10_000_000.0, .eps = 1e-6 });
            try std.testing.expectEqual(@as(u32, @intCast(n_new)), v.dims.n_new);
            try std.testing.expectEqual(@as(u32, 192), v.dims.full_k_s1);
        }
    }

    // Refuse n_new == 0, n_new == MAX_N_NEW + 1, non-multiple of 4 rows, rope_dims=32, non-unit s2, aliasing
    for ([_]usize{ 0, MAX_N_NEW + 1 }) |bad_n| {
        const facts: op_contract.Facts(PoolNormRopeQuantArg) = .init(.{
            .full_k = mkContigFacts(&.{ 1, bad_n * RATIO, IDX_DIM }, .bfloat16, 1),
            .knorm = mkContigFacts(&.{IDX_DIM}, .bfloat16, 2),
            .out_pool = mkContigFacts(&.{ 1, bad_n, IDX_DIM }, .bfloat16, 3),
            .out_q = mkContigFacts(&.{ 1, bad_n, IDX_DIM }, .int8, 4),
            .out_s = mkContigFacts(&.{ 1, 1, bad_n }, .float32, 5),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&POOL_NORM_ROPE_QUANT_CONTRACT, .metal, &facts, .{ .rope_dims = 64, .rope_theta = 10_000_000.0, .eps = 1e-6 }));
    }
    {
        const facts: op_contract.Facts(PoolNormRopeQuantArg) = .init(.{
            .full_k = mkContigFacts(&.{ 1, 5, IDX_DIM }, .bfloat16, 1),
            .knorm = mkContigFacts(&.{IDX_DIM}, .bfloat16, 2),
            .out_pool = mkContigFacts(&.{ 1, 1, IDX_DIM }, .bfloat16, 3),
            .out_q = mkContigFacts(&.{ 1, 1, IDX_DIM }, .int8, 4),
            .out_s = mkContigFacts(&.{ 1, 1, 1 }, .float32, 5),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&POOL_NORM_ROPE_QUANT_CONTRACT, .metal, &facts, .{ .rope_dims = 64, .rope_theta = 10_000_000.0, .eps = 1e-6 }));
    }
    {
        const facts: op_contract.Facts(PoolNormRopeQuantArg) = .init(.{
            .full_k = mkContigFacts(&.{ 1, 4, IDX_DIM }, .bfloat16, 1),
            .knorm = mkContigFacts(&.{IDX_DIM}, .bfloat16, 2),
            .out_pool = mkContigFacts(&.{ 1, 1, IDX_DIM }, .bfloat16, 3),
            .out_q = mkContigFacts(&.{ 1, 1, IDX_DIM }, .int8, 4),
            .out_s = mkContigFacts(&.{ 1, 1, 1 }, .float32, 5),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&POOL_NORM_ROPE_QUANT_CONTRACT, .metal, &facts, .{ .rope_dims = 32, .rope_theta = 10_000_000.0, .eps = 1e-6 }));
    }
    {
        const facts: op_contract.Facts(PoolNormRopeQuantArg) = .init(.{
            .full_k = mkStridedFacts(&.{ 1, 4, IDX_DIM }, &.{ 1024, 256, 2 }, .bfloat16, 1, 0),
            .knorm = mkContigFacts(&.{IDX_DIM}, .bfloat16, 2),
            .out_pool = mkContigFacts(&.{ 1, 1, IDX_DIM }, .bfloat16, 3),
            .out_q = mkContigFacts(&.{ 1, 1, IDX_DIM }, .int8, 4),
            .out_s = mkContigFacts(&.{ 1, 1, 1 }, .float32, 5),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&POOL_NORM_ROPE_QUANT_CONTRACT, .metal, &facts, .{ .rope_dims = 64, .rope_theta = 10_000_000.0, .eps = 1e-6 }));
    }
    {
        const facts: op_contract.Facts(PoolNormRopeQuantArg) = .init(.{
            .full_k = mkContigFacts(&.{ 1, 4, IDX_DIM }, .bfloat16, 1),
            .knorm = mkContigFacts(&.{IDX_DIM}, .bfloat16, 2),
            .out_pool = mkContigFacts(&.{ 1, 1, IDX_DIM }, .bfloat16, 1),
            .out_q = mkContigFacts(&.{ 1, 1, IDX_DIM }, .int8, 4),
            .out_s = mkContigFacts(&.{ 1, 1, 1 }, .float32, 5),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&POOL_NORM_ROPE_QUANT_CONTRACT, .metal, &facts, .{ .rope_dims = 64, .rope_theta = 10_000_000.0, .eps = 1e-6 }));
    }
}

test "qsa pool_norm_rope_quant host: WithPso rejects mismatched kernel_id" {
    var bad_pso: qs.Pipeline = undefined;
    bad_pso.max_tg_threads = 1024;
    bad_pso.simd_width = prep.SIMD_WIDTH;
    bad_pso.kernel_id = op_contract.kernelId("qs_fus__wrong_kernel");
    var dummy_enc: qs.Encoder = undefined;
    const dummy_spec: PoolNormRopeQuantSpec = undefined;
    try std.testing.expectError(
        error.UnvalidatedDispatch,
        encodePoolNormRopeQuantWithPso(&dummy_enc, bad_pso, dummy_spec),
    );
}
