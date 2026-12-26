// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `tnx_hint8_rot_bf16`
//! (`Hint8RotCore`, compile-time `K=2048`, graphs `quant_hint8_rot_{bf16,f16,f32}`).
//!
//! Covers recorded served rows L5 (OT=bfloat16, 45,625 calls), L90 (OT=float16, 908 calls),
//! and L194 (OT=float32, 80 calls).
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Whenever `x` was written earlier in
//! the same compute encoder, the caller MUST issue `enc.memoryBarrierBuffers()` before calling
//! `encodeHint8Rot`, and again before any downstream kernel reads `x_rot`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const TG_THREADS: u32 = graphs.ROT_TG_THREADS; // 128
pub const FWHT_BLOCK: u32 = graphs.FWHT_BLOCK; // 256

/// Single-owner served domain for `Hint8RotCore` (used by both `validateHint8RotDims` and the gate).
pub const Domain = struct {
    pub const min_m: u32 = 1;
    /// Exact `op_contract.index_limit / 2048` row cap (`2,097,151` rows -> `M * 2048 <= maxInt(u32)`).
    pub const max_m: u32 = std.math.maxInt(u32) / 2048;
    /// Compile-time `K` values served by `quant_hint8_rot_{bf16,f16,f32}` (L5, L90, L194).
    pub const allowed_ks = [_]u32{2048};
    pub const x_align_bytes: usize = 16;
    pub const out_align_bytes: usize = 16;

    pub fn acceptsK(k: u32) bool {
        inline for (allowed_ks) |ak| {
            if (k == ak) return true;
        }
        return false;
    }

    pub fn accepts(m: u32, k: u32) bool {
        return m >= min_m and m <= max_m and acceptsK(k);
    }
};

pub const Hint8RotSpec = struct {
    /// Input activations `[M, K]`, BF16, row-contiguous, 16-byte aligned (`Domain.accepts(M, K)`).
    x: qs.Tensor,
    /// Rotated output `[M, K]`, BF16 / F16 / F32, row-contiguous, 16-byte aligned, non-aliasing.
    x_rot: qs.Tensor,
};

pub const Hint8RotArg = enum(u8) { x, x_rot };

pub const Hint8RotDims = struct {
    m_rows: u32,
    k_dim: u32,
    out_dtype: op_contract.DType,
};

fn validateHint8RotDims(
    facts: *const op_contract.Facts(Hint8RotArg),
    _: void,
) op_contract.Error!op_contract.Need(Hint8RotArg, Hint8RotDims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const xrf = facts.get(.x_rot) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    if (k < FWHT_BLOCK or (k % FWHT_BLOCK) != 0) return error.InvalidShape;
    if (xrf.shape[0] != xf.shape[0] or xrf.shape[1] != xf.shape[1]) return error.InvalidShape;
    if ((xf.byte_offset & (Domain.x_align_bytes - 1)) != 0) return error.InvalidShape;
    if ((xrf.byte_offset & (Domain.out_align_bytes - 1)) != 0) return error.InvalidShape;

    const elems = try op_contract.checkedMulU64(m, k);
    if (elems > std.math.maxInt(u32)) return error.InvalidShape;
    return .{
        .dims = .{ .m_rows = m, .k_dim = k, .out_dtype = xrf.dtype },
        .elems = .init(.{
            .x = elems,
            .x_rot = elems,
        }),
    };
}

const ROT_OUT_DTYPES: op_contract.DTypeSet = op_contract.DTypeSet.fromSlice(&.{
    .bfloat16,
    .float16,
    .float32,
});

/// Fail-closed contract for `quant_hint8_rot_{bf16,f16,f32}` (compile-time K=2048)
/// and `quant_hint8_rot_generic_{bf16,f16,f32}` (runtime K >= 256, K % 256 == 0).
pub const HINT8_ROT_CONTRACT: op_contract.OpContract(Hint8RotArg, common.Route, void, Hint8RotDims) = .{
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .x_rot = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = ROT_OUT_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.quant_hint8_rot_bf16_metal_fn,
            fusion_gen.quant_hint8_rot_f16_metal_fn,
            fusion_gen.quant_hint8_rot_f32_metal_fn,
            fusion_gen.quant_hint8_rot_generic_bf16_metal_fn,
            fusion_gen.quant_hint8_rot_generic_f16_metal_fn,
            fusion_gen.quant_hint8_rot_generic_f32_metal_fn,
        },
    }),
    .dims = validateHint8RotDims,
};

pub fn buildHint8RotGenericFnConstants(k_dim: u32) qs.Error!qs.FnConstants {
    const root = graphs.graph_quant_hint8_rot_generic_bf16.single;
    comptime {
        const roots = [_]fusion.tree.Root{
            graphs.graph_quant_hint8_rot_generic_bf16.single,
            graphs.graph_quant_hint8_rot_generic_f16.single,
            graphs.graph_quant_hint8_rot_generic_f32.single,
        };
        for (roots) |r| {
            if (fusion.params.hasFnConst(r, "m_rows")) {
                @compileError("Hint8RotGeneric must never mark m_rows as a function constant");
            }
            if (fusion.params.fnConstSlot(r, "k_dim") != 0) {
                @compileError("Hint8RotGeneric fn_const_params slot mismatch");
            }
        }
    }
    var fc: qs.FnConstants = .{};
    try fusion.params.putFnConst(root, "k_dim", &fc, k_dim);
    return fc;
}

/// Pre-compiles and caches the `k_dim`-specialized generic `Hint8RotCore` Metal pipeline at
/// model load (for `k_dim` not handled by the compile-time `K=2048` fast path).
pub fn prewarmHint8RotGenericFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    k_dim: u32,
    out_dtype: op_contract.DType,
) common.DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (k_dim < FWHT_BLOCK or (k_dim % FWHT_BLOCK) != 0) return error.InvalidShape;
    const bundle: qs.KernelBundle = switch (out_dtype) {
        .bfloat16 => .{
            .fn_name_z = fusion_gen.quant_hint8_rot_generic_bf16_metal_fn,
            .msl_source = fusion_gen.quant_hint8_rot_generic_bf16_metal_msl,
            .math_mode = fusion_gen.quant_hint8_rot_generic_bf16_metal_math_mode,
        },
        .float16 => .{
            .fn_name_z = fusion_gen.quant_hint8_rot_generic_f16_metal_fn,
            .msl_source = fusion_gen.quant_hint8_rot_generic_f16_metal_msl,
            .math_mode = fusion_gen.quant_hint8_rot_generic_f16_metal_math_mode,
        },
        .float32 => .{
            .fn_name_z = fusion_gen.quant_hint8_rot_generic_f32_metal_fn,
            .msl_source = fusion_gen.quant_hint8_rot_generic_f32_metal_msl,
            .math_mode = fusion_gen.quant_hint8_rot_generic_f32_metal_math_mode,
        },
        else => return error.UnsupportedDType,
    };
    const fc = try buildHint8RotGenericFnConstants(k_dim);
    const pso = try cache.getOrCompileBundleFc(dev, bundle, &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < TG_THREADS) return error.OccupancyFloorFailed;
    return pso;
}

fn dispatchHint8RotGraph(
    comptime root: fusion.tree.Root,
    comptime ParamsT: type,
    comptime require_fc: bool,
    bundle: qs.KernelBundle,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    ticket: anytype,
    spec: Hint8RotSpec,
    dims: Hint8RotDims,
    p: ParamsT,
) common.DispatchError!common.DispatchResult {
    const nb = dims.k_dim / FWHT_BLOCK;
    const grid: [3]u32 = .{ common.ceilDiv(nb, graphs.ROT_NSG), dims.m_rows, 1 };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    const pso = if (comptime require_fc) blk: {
        const fc = try buildHint8RotGenericFnConstants(dims.k_dim);
        break :blk try fusion.params.requireAndBindSpecialized(root, dev, cache, enc, ticket, bundle, &fc, &p);
    } else blk: {
        const pso_rt = try cache.getOrCompileBundle(dev, bundle);
        try enc.bindPipeline(ticket, pso_rt);
        try enc.setValue(ParamsT, &p, comptime common.paramsSlot(root));
        break :blk pso_rt;
    };
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = 0,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < TG_THREADS) return error.OccupancyFloorFailed;

    try enc.setTensorReadOnly(spec.x, comptime common.bufSlot(root, "x"));
    try enc.setTensor(spec.x_rot, comptime common.bufSlot(root, "x_rot"));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .graph_name = common.graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

fn encodeHint8RotImpl(
    comptime require_generic_fc: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Hint8RotSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(Hint8RotArg) = .init(.{
        .x = spec.x.facts(),
        .x_rot = spec.x_rot.facts(),
    });
    const v = try op_contract.validate(&HINT8_ROT_CONTRACT, .metal, &facts, {});
    if (Domain.acceptsK(v.dims.k_dim)) {
        const p: graphs.QuantParams = .{ .m_rows = v.dims.m_rows };
        return switch (v.dims.out_dtype) {
            .bfloat16 => dispatchHint8RotGraph(
                graphs.graph_quant_hint8_rot_bf16.single,
                graphs.QuantParams,
                false,
                .{
                    .fn_name_z = fusion_gen.quant_hint8_rot_bf16_metal_fn,
                    .msl_source = fusion_gen.quant_hint8_rot_bf16_metal_msl,
                    .math_mode = fusion_gen.quant_hint8_rot_bf16_metal_math_mode,
                },
                dev,
                cache,
                enc,
                v.ticket(),
                spec,
                v.dims,
                p,
            ),
            .float16 => dispatchHint8RotGraph(
                graphs.graph_quant_hint8_rot_f16.single,
                graphs.QuantParams,
                false,
                .{
                    .fn_name_z = fusion_gen.quant_hint8_rot_f16_metal_fn,
                    .msl_source = fusion_gen.quant_hint8_rot_f16_metal_msl,
                    .math_mode = fusion_gen.quant_hint8_rot_f16_metal_math_mode,
                },
                dev,
                cache,
                enc,
                v.ticket(),
                spec,
                v.dims,
                p,
            ),
            .float32 => dispatchHint8RotGraph(
                graphs.graph_quant_hint8_rot_f32.single,
                graphs.QuantParams,
                false,
                .{
                    .fn_name_z = fusion_gen.quant_hint8_rot_f32_metal_fn,
                    .msl_source = fusion_gen.quant_hint8_rot_f32_metal_msl,
                    .math_mode = fusion_gen.quant_hint8_rot_f32_metal_math_mode,
                },
                dev,
                cache,
                enc,
                v.ticket(),
                spec,
                v.dims,
                p,
            ),
            else => error.UnsupportedDType,
        };
    }

    const gp: graphs.QuantRotGenericParams = .{ .m_rows = v.dims.m_rows, .k_dim = v.dims.k_dim };
    return switch (v.dims.out_dtype) {
        .bfloat16 => dispatchHint8RotGraph(
            graphs.graph_quant_hint8_rot_generic_bf16.single,
            graphs.QuantRotGenericParams,
            require_generic_fc,
            .{
                .fn_name_z = fusion_gen.quant_hint8_rot_generic_bf16_metal_fn,
                .msl_source = fusion_gen.quant_hint8_rot_generic_bf16_metal_msl,
                .math_mode = fusion_gen.quant_hint8_rot_generic_bf16_metal_math_mode,
            },
            dev,
            cache,
            enc,
            v.ticket(),
            spec,
            v.dims,
            gp,
        ),
        .float16 => dispatchHint8RotGraph(
            graphs.graph_quant_hint8_rot_generic_f16.single,
            graphs.QuantRotGenericParams,
            require_generic_fc,
            .{
                .fn_name_z = fusion_gen.quant_hint8_rot_generic_f16_metal_fn,
                .msl_source = fusion_gen.quant_hint8_rot_generic_f16_metal_msl,
                .math_mode = fusion_gen.quant_hint8_rot_generic_f16_metal_math_mode,
            },
            dev,
            cache,
            enc,
            v.ticket(),
            spec,
            v.dims,
            gp,
        ),
        .float32 => dispatchHint8RotGraph(
            graphs.graph_quant_hint8_rot_generic_f32.single,
            graphs.QuantRotGenericParams,
            require_generic_fc,
            .{
                .fn_name_z = fusion_gen.quant_hint8_rot_generic_f32_metal_fn,
                .msl_source = fusion_gen.quant_hint8_rot_generic_f32_metal_msl,
                .math_mode = fusion_gen.quant_hint8_rot_generic_f32_metal_math_mode,
            },
            dev,
            cache,
            enc,
            v.ticket(),
            spec,
            v.dims,
            gp,
        ),
        else => error.UnsupportedDType,
    };
}

/// Encodes `quant_hint8_rot_{bf16,f16,f32}` (compile-time K=2048 fast path) or
/// unspecialized runtime-K `quant_hint8_rot_generic_{bf16,f16,f32}`.
pub fn encodeHint8Rot(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Hint8RotSpec,
) common.DispatchError!common.DispatchResult {
    return encodeHint8RotImpl(false, dev, cache, enc, spec);
}

/// Fail-closed request-path dispatch for `Hint8RotCore`: uses compile-time K=2048 fast path
/// when `K == 2048`, and strictly requires the prewarmed `k_dim`-specialized generic pipeline
/// (`Error.PipelineNotPrepared` on miss; never falls back) for all other `K`.
pub fn encodeHint8RotFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Hint8RotSpec,
) common.DispatchError!common.DispatchResult {
    return encodeHint8RotImpl(true, dev, cache, enc, spec);
}

test "quant/hint8_rot: single-owner Domain, runtime-K generic path, overflow, alignment, and aliasing" {
    const k_ok: usize = Domain.allowed_ks[0];
    try std.testing.expect(Domain.accepts(Domain.min_m, @intCast(k_ok)));
    try std.testing.expect(Domain.accepts(Domain.max_m, @intCast(k_ok)));
    try std.testing.expect(!Domain.accepts(Domain.max_m + 1, @intCast(k_ok)));
    try std.testing.expect(!Domain.accepts(1, 512));

    inline for ([_]op_contract.DType{ .bfloat16, .float16, .float32 }) |dt| {
        // Compile-time K=2048 min_m and max_m accepted
        inline for ([_]usize{ Domain.min_m, Domain.max_m }) |m_val| {
            const ok: op_contract.Facts(Hint8RotArg) = .init(.{
                .x = common.makeFakeFacts(&.{ m_val, k_ok }, .bfloat16, 1),
                .x_rot = common.makeFakeFacts(&.{ m_val, k_ok }, dt, 2),
            });
            const v = try op_contract.validate(&HINT8_ROT_CONTRACT, .metal, &ok, {});
            try std.testing.expectEqual(@as(u32, @intCast(m_val)), v.dims.m_rows);
            try std.testing.expectEqual(@as(u32, @intCast(k_ok)), v.dims.k_dim);
            try std.testing.expectEqual(dt, v.dims.out_dtype);
        }
        // Generic runtime-K multiples of 256 accepted (including K > 16384 SplitMix64 fallback)
        for ([_]usize{ 256, 512, 1024, 4096, 16640 }) |gen_k| {
            const ok_gen: op_contract.Facts(Hint8RotArg) = .init(.{
                .x = common.makeFakeFacts(&.{ 4, gen_k }, .bfloat16, 1),
                .x_rot = common.makeFakeFacts(&.{ 4, gen_k }, dt, 2),
            });
            const v = try op_contract.validate(&HINT8_ROT_CONTRACT, .metal, &ok_gen, {});
            try std.testing.expectEqual(@as(u32, @intCast(gen_k)), v.dims.k_dim);
            try std.testing.expectEqual(dt, v.dims.out_dtype);
        }
    }

    // One past max_m at K=2048 refused (m * k > maxInt(u32))
    const over_m: op_contract.Facts(Hint8RotArg) = .init(.{
        .x = common.makeFakeFacts(&.{ Domain.max_m + 1, k_ok }, .bfloat16, 1),
        .x_rot = common.makeFakeFacts(&.{ Domain.max_m + 1, k_ok }, .bfloat16, 2),
    });
    try std.testing.expectError(error.ElementLimitExceeded, op_contract.validate(&HINT8_ROT_CONTRACT, .metal, &over_m, {}));

    // Non-multiples of 256 refused
    for ([_]usize{ 1, 128, 255, 384, 513 }) |bad_k_val| {
        const bad_k: op_contract.Facts(Hint8RotArg) = .init(.{
            .x = common.makeFakeFacts(&.{ Domain.min_m, bad_k_val }, .bfloat16, 1),
            .x_rot = common.makeFakeFacts(&.{ Domain.min_m, bad_k_val }, .bfloat16, 2),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT8_ROT_CONTRACT, .metal, &bad_k, {}));
    }

    // Refuse aliasing x and x_rot
    const alias: op_contract.Facts(Hint8RotArg) = .init(.{
        .x = common.makeFakeFacts(&.{ 4, k_ok }, .bfloat16, 7),
        .x_rot = common.makeFakeFacts(&.{ 4, k_ok }, .bfloat16, 7),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT8_ROT_CONTRACT, .metal, &alias, {}));

    // Refuse unaligned byte_offset
    var unaligned_x = common.makeFakeFacts(&.{ 4, k_ok }, .bfloat16, 1);
    unaligned_x.byte_offset = 2;
    const bad_align: op_contract.Facts(Hint8RotArg) = .init(.{
        .x = unaligned_x,
        .x_rot = common.makeFakeFacts(&.{ 4, k_ok }, .bfloat16, 2),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT8_ROT_CONTRACT, .metal, &bad_align, {}));

    // Refuse unsupported output dtype (int8)
    const bad_dt: op_contract.Facts(Hint8RotArg) = .init(.{
        .x = common.makeFakeFacts(&.{ 4, k_ok }, .bfloat16, 1),
        .x_rot = common.makeFakeFacts(&.{ 4, k_ok }, .int8, 2),
    });
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&HINT8_ROT_CONTRACT, .metal, &bad_dt, {}));
}
