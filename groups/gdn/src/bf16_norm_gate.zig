// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `GdnBf16NormGateCore`:
//!   - `gdn_bf16_norm_gate_bf16` (`encodeBf16GdnNormGate`): contiguous `z_in [M, HV, D]`, `TG=32`.
//!   - `gdn_bf16_norm_gate_strided_z_bf16` (`encodeBf16GdnNormGateStridedZ`): strided `z_buf`
//!     (`z_stride`, `z_off`, e.g. joined `qkvz` with `z_stride=12288, z_off=8192`), `TG=32`
//!     (1 head/TG) with register-cached `float4 y_in` and coalesced `vec<bfloat, 4>` loads/stores
//!     for `head_dim == 128` and generic fallback for arbitrary `head_dim`.
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Whenever `y_in`, `z_in`/`z_buf`, or
//! `norm_w` was written earlier in the same compute encoder, the caller MUST issue
//! `enc.memoryBarrierBuffers()` before calling `encodeBf16GdnNormGate` /
//! `encodeBf16GdnNormGateStridedZ`, and again before any downstream kernel reads `y_out`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const TG_THREADS: u32 = 32;
pub const STRIDED_Z_HEADS_PER_TG: u32 = 1;
pub const STRIDED_Z_TG_THREADS: u32 = SIMD_WIDTH * STRIDED_Z_HEADS_PER_TG; // 32

pub const Bf16GdnNormGateSpec = struct {
    /// GDN output `[M, HV, D]`, BF16, row-contiguous.
    y_in: qs.Tensor,
    /// Gate input `[M, HV, D]`, BF16, row-contiguous.
    z_in: qs.Tensor,
    /// Per-head RMSNorm weights `[D]`, BF16, row-contiguous.
    norm_w: qs.Tensor,
    /// Normalized & gated output `[M, HV, D]`, BF16, row-contiguous, non-aliasing.
    y_out: qs.Tensor,
    /// RMSNorm epsilon (`> 0`, finite; e.g. `1e-6`).
    eps: f32 = 1e-6,
};

pub const Bf16GdnNormGateArg = enum(u8) { y_in, z_in, norm_w, y_out };

pub const Bf16GdnNormGateDims = struct {
    m_rows: u32,
    hv: u32,
    head_dim: u32,
};

fn validateBf16GdnNormGateDims(
    facts: *const op_contract.Facts(Bf16GdnNormGateArg),
    eps: f32,
) op_contract.Error!op_contract.Need(Bf16GdnNormGateArg, Bf16GdnNormGateDims) {
    if (!std.math.isFinite(eps) or eps <= 0.0) return error.InvalidShape;
    const yf = facts.get(.y_in) orelse return error.InvalidShape;
    const zf = facts.get(.z_in) orelse return error.InvalidShape;
    const wf = facts.get(.norm_w) orelse return error.InvalidShape;
    const of = facts.get(.y_out) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(yf.shape[0]);
    const hv = try op_contract.checkedPosDimU32(yf.shape[1]);
    const head_dim = try op_contract.checkedPosDimU32(yf.shape[2]);
    if (zf.shape[0] != yf.shape[0] or zf.shape[1] != yf.shape[1] or zf.shape[2] != yf.shape[2]) return error.InvalidShape;
    if (wf.shape[0] != yf.shape[2]) return error.InvalidShape;
    if (of.shape[0] != yf.shape[0] or of.shape[1] != yf.shape[1] or of.shape[2] != yf.shape[2]) return error.InvalidShape;

    const total = try op_contract.checkedMulU64(try op_contract.checkedMulU64(m, hv), head_dim);
    return .{
        .dims = .{ .m_rows = m, .hv = hv, .head_dim = head_dim },
        .elems = .init(.{
            .y_in = total,
            .z_in = total,
            .norm_w = head_dim,
            .y_out = total,
        }),
    };
}

pub const BF16_GDN_NORM_GATE_CONTRACT: op_contract.OpContract(Bf16GdnNormGateArg, common.Route, f32, Bf16GdnNormGateDims) = .{
    .args = .init(.{
        .y_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .z_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .norm_w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{fusion_gen.gdn_bf16_norm_gate_bf16_metal_fn},
    }),
    .dims = validateBf16GdnNormGateDims,
};

pub fn buildBf16GdnNormGateFnConstants(hv: u32, head_dim: u32) qs.Error!qs.FnConstants {
    const root = graphs.graph_gdn_bf16_norm_gate_bf16.single;
    comptime {
        if (fusion.params.hasFnConst(root, "m_rows")) {
            @compileError("GdnBf16NormGateCore must never mark m_rows as a function constant");
        }
        if (fusion.params.fnConstSlot(root, "hv") != 0 or fusion.params.fnConstSlot(root, "head_dim") != 1) {
            @compileError("GdnBf16NormGateCore fn_const_params slot mismatch");
        }
    }
    var fc: qs.FnConstants = .{};
    try fusion.params.putFnConst(root, "hv", &fc, hv);
    try fusion.params.putFnConst(root, "head_dim", &fc, head_dim);
    return fc;
}

/// Pre-compiles and caches the `(hv, head_dim)`-specialized `GdnBf16NormGateCore` Metal pipeline at model load.
pub fn prewarmBf16GdnNormGateFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    hv: u32,
    head_dim: u32,
) common.DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (hv == 0 or head_dim == 0) return error.InvalidShape;
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.gdn_bf16_norm_gate_bf16_metal_fn,
        .msl_source = fusion_gen.gdn_bf16_norm_gate_bf16_metal_msl,
        .math_mode = fusion_gen.gdn_bf16_norm_gate_bf16_metal_math_mode,
    };
    const fc = try buildBf16GdnNormGateFnConstants(hv, head_dim);
    const pso = try cache.getOrCompileBundleFc(dev, bundle, &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < TG_THREADS) return error.OccupancyFloorFailed;
    return pso;
}

fn encodeBf16GdnNormGateImpl(
    comptime require_fc: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Bf16GdnNormGateSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(Bf16GdnNormGateArg) = .init(.{
        .y_in = spec.y_in.facts(),
        .z_in = spec.z_in.facts(),
        .norm_w = spec.norm_w.facts(),
        .y_out = spec.y_out.facts(),
    });
    const v = try op_contract.validate(&BF16_GDN_NORM_GATE_CONTRACT, .metal, &facts, spec.eps);
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.gdn_bf16_norm_gate_bf16_metal_fn,
        .msl_source = fusion_gen.gdn_bf16_norm_gate_bf16_metal_msl,
        .math_mode = fusion_gen.gdn_bf16_norm_gate_bf16_metal_math_mode,
    };
    const root = graphs.graph_gdn_bf16_norm_gate_bf16.single;
    const p: graphs.Bf16GdnNormGateParams = .{
        .m_rows = v.dims.m_rows,
        .hv = v.dims.hv,
        .head_dim = v.dims.head_dim,
        .eps = spec.eps,
    };
    const grid: [3]u32 = .{ v.dims.hv, v.dims.m_rows, 1 };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    const pso = if (comptime require_fc) blk: {
        const fc = try buildBf16GdnNormGateFnConstants(v.dims.hv, v.dims.head_dim);
        break :blk try fusion.params.requireAndBindSpecialized(root, dev, cache, enc, v.ticket(), bundle, &fc, &p);
    } else blk: {
        const pso_rt = try cache.getOrCompileBundle(dev, bundle);
        try enc.bindPipeline(v.ticket(), pso_rt);
        try enc.setValue(graphs.Bf16GdnNormGateParams, &p, comptime common.paramsSlot(root));
        break :blk pso_rt;
    };
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = 0,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < TG_THREADS) return error.OccupancyFloorFailed;

    try enc.setTensorReadOnly(spec.y_in, comptime common.bufSlot(root, "y_in"));
    try enc.setTensorReadOnly(spec.z_in, comptime common.bufSlot(root, "z_in"));
    try enc.setTensorReadOnly(spec.norm_w, comptime common.bufSlot(root, "norm_w"));
    try enc.setTensor(spec.y_out, comptime common.bufSlot(root, "y_out"));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = common.graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

/// Encodes unspecialized runtime-Params `GdnBf16NormGateCore`.
pub fn encodeBf16GdnNormGate(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Bf16GdnNormGateSpec,
) common.DispatchError!common.DispatchResult {
    return encodeBf16GdnNormGateImpl(false, dev, cache, enc, spec);
}

/// Fail-closed request-path dispatch for prewarmed `(hv, head_dim)`-specialized `GdnBf16NormGateCore`.
/// Returns `Error.PipelineNotPrepared` if missing; never falls back.
pub fn encodeBf16GdnNormGateFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Bf16GdnNormGateSpec,
) common.DispatchError!common.DispatchResult {
    return encodeBf16GdnNormGateImpl(true, dev, cache, enc, spec);
}

pub const Bf16GdnNormGateStridedZSpec = struct {
    /// GDN output `[M, HV, D]` or `[1, M, HV, D]`, BF16, row-contiguous.
    y_in: qs.Tensor,
    /// Gate input `[M, z_stride]`, `[1, M, z_stride]` (e.g. joined `qkvz` with
    /// `z_stride=12288, z_off=8192`), or standalone `[M, HV, D]`, BF16, row-contiguous.
    z_buf: qs.Tensor,
    /// Per-head RMSNorm weights `[D]`, BF16, row-contiguous.
    norm_w: qs.Tensor,
    /// Normalized & gated output `[M, HV, D]` or `[1, M, HV, D]`, BF16, row-contiguous, non-aliasing.
    y_out: qs.Tensor,
    /// Column offset into each row of `z_buf` (`0` for standalone `z`, `8192` for joined `qkvz`).
    z_off: u32 = 0,
    /// RMSNorm epsilon (`> 0`, finite; e.g. `1e-6`).
    eps: f32 = 1e-6,
};

pub const Bf16GdnNormGateStridedZArg = enum(u8) { y_in, z_buf, norm_w, y_out };

pub const Bf16GdnNormGateStridedZConfig = struct {
    z_off: u32 = 0,
    eps: f32 = 1e-6,
};

pub const Bf16GdnNormGateStridedZDims = struct {
    m_rows: u32,
    hv: u32,
    head_dim: u32,
    z_stride: u32,
    z_off: u32,
};

fn validateBf16GdnNormGateStridedZDims(
    facts: *const op_contract.Facts(Bf16GdnNormGateStridedZArg),
    cfg: Bf16GdnNormGateStridedZConfig,
) op_contract.Error!op_contract.Need(Bf16GdnNormGateStridedZArg, Bf16GdnNormGateStridedZDims) {
    if (!std.math.isFinite(cfg.eps) or cfg.eps <= 0.0) return error.InvalidShape;
    const yf = facts.get(.y_in) orelse return error.InvalidShape;
    const zf = facts.get(.z_buf) orelse return error.InvalidShape;
    const wf = facts.get(.norm_w) orelse return error.InvalidShape;
    const of = facts.get(.y_out) orelse return error.InvalidShape;

    var m_i: i32 = 0;
    var hv_i: i32 = 0;
    var d_i: i32 = 0;
    if (yf.ndim == 3) {
        m_i = yf.shape[0];
        hv_i = yf.shape[1];
        d_i = yf.shape[2];
    } else if (yf.ndim == 4) {
        if (yf.shape[0] != 1) return error.InvalidShape;
        m_i = yf.shape[1];
        hv_i = yf.shape[2];
        d_i = yf.shape[3];
    } else return error.InvalidShape;

    if (of.ndim == 3) {
        if (of.shape[0] != m_i or of.shape[1] != hv_i or of.shape[2] != d_i) return error.InvalidShape;
    } else if (of.ndim == 4) {
        if (of.shape[0] != 1 or of.shape[1] != m_i or of.shape[2] != hv_i or of.shape[3] != d_i) return error.InvalidShape;
    } else return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(m_i);
    const hv = try op_contract.checkedPosDimU32(hv_i);
    const head_dim = try op_contract.checkedPosDimU32(d_i);
    if (wf.shape[0] != d_i) return error.InvalidShape;

    const hv_d_u64 = try op_contract.checkedMulU64(hv, head_dim);
    var z_stride: u32 = 0;
    if (zf.ndim == 2) {
        if (zf.shape[0] != m_i) return error.InvalidShape;
        z_stride = try op_contract.checkedPosDimU32(zf.shape[1]);
    } else if (zf.ndim == 3) {
        // Check standalone `[M, HV, D]` before `[1, M, z_stride]` so `M=1` disambiguates cleanly.
        if (zf.shape[0] == m_i and zf.shape[1] == hv_i and zf.shape[2] == d_i) {
            z_stride = std.math.cast(u32, hv_d_u64) orelse return error.InvalidShape;
        } else if (zf.shape[0] == 1 and zf.shape[1] == m_i) {
            z_stride = try op_contract.checkedPosDimU32(zf.shape[2]);
        } else return error.InvalidShape;
    } else return error.InvalidShape;

    if (@as(u64, z_stride) < @as(u64, cfg.z_off) + hv_d_u64) return error.InvalidShape;

    // Vectorized `vec<bfloat, 4>` fast path requires 8-byte aligned base offsets.
    if (head_dim == 128 and (cfg.z_off & 3) == 0 and (z_stride & 3) == 0) {
        if (!op_contract.isByteOffsetAligned(yf, 8) or
            !op_contract.isByteOffsetAligned(zf, 8) or
            !op_contract.isByteOffsetAligned(wf, 8) or
            !op_contract.isByteOffsetAligned(of, 8))
        {
            return error.InvalidShape;
        }
    }

    const total = try op_contract.checkedMulU64(m, hv_d_u64);
    const z_total = try op_contract.checkedMulU64(m, z_stride);
    return .{
        .dims = .{
            .m_rows = m,
            .hv = hv,
            .head_dim = head_dim,
            .z_stride = z_stride,
            .z_off = cfg.z_off,
        },
        .elems = .init(.{
            .y_in = total,
            .z_buf = z_total,
            .norm_w = head_dim,
            .y_out = total,
        }),
    };
}

pub const BF16_GDN_NORM_GATE_STRIDED_Z_CONTRACT: op_contract.OpContract(
    Bf16GdnNormGateStridedZArg,
    common.Route,
    Bf16GdnNormGateStridedZConfig,
    Bf16GdnNormGateStridedZDims,
) = .{
    .args = .init(.{
        .y_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(3, 4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .z_buf = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(2, 3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .norm_w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(3, 4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{fusion_gen.gdn_bf16_norm_gate_strided_z_bf16_metal_fn},
    }),
    .dims = validateBf16GdnNormGateStridedZDims,
};

pub fn encodeBf16GdnNormGateStridedZ(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Bf16GdnNormGateStridedZSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(Bf16GdnNormGateStridedZArg) = .init(.{
        .y_in = spec.y_in.facts(),
        .z_buf = spec.z_buf.facts(),
        .norm_w = spec.norm_w.facts(),
        .y_out = spec.y_out.facts(),
    });
    const v = try op_contract.validate(&BF16_GDN_NORM_GATE_STRIDED_Z_CONTRACT, .metal, &facts, .{
        .z_off = spec.z_off,
        .eps = spec.eps,
    });
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.gdn_bf16_norm_gate_strided_z_bf16_metal_fn,
        .msl_source = fusion_gen.gdn_bf16_norm_gate_strided_z_bf16_metal_msl,
        .math_mode = fusion_gen.gdn_bf16_norm_gate_strided_z_bf16_metal_math_mode,
    };
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = 0,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < STRIDED_Z_TG_THREADS) return error.OccupancyFloorFailed;

    const root = graphs.graph_gdn_bf16_norm_gate_strided_z_bf16.single;
    const p: graphs.Bf16GdnNormGateStridedZParams = .{
        .m_rows = v.dims.m_rows,
        .hv = v.dims.hv,
        .head_dim = v.dims.head_dim,
        .eps = spec.eps,
        .z_stride = v.dims.z_stride,
        .z_off = v.dims.z_off,
    };
    const grid: [3]u32 = .{ common.ceilDiv(v.dims.hv, STRIDED_Z_HEADS_PER_TG), v.dims.m_rows, 1 };
    const tg: [3]u32 = .{ STRIDED_Z_TG_THREADS, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.y_in, comptime common.bufSlot(root, "y_in"));
    try enc.setTensorReadOnly(spec.z_buf, comptime common.bufSlot(root, "z_buf"));
    try enc.setTensorReadOnly(spec.norm_w, comptime common.bufSlot(root, "norm_w"));
    try enc.setTensor(spec.y_out, comptime common.bufSlot(root, "y_out"));
    try enc.setValue(graphs.Bf16GdnNormGateStridedZParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = common.graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

/// Single-owner routing rule selecting `encodeBf16GdnNormGateStridedZ` vs `encodeBf16GdnNormGate`.
/// Measured on M5 Ultra (`-Dmicrobench`, jobs 1927 & 1942):
///   - Joined / strided `z` (`z_off != 0` or `z_stride != hv * head_dim`, e.g. joined `qkvz`
///     with `z_stride=12288, z_off=8192`): `-16.3%` to `-59.3%` faster across `M = 1..16384`
///     (eliminates `stridedSliceCopyBf16` + barrier). Always uses strided-Z.
///   - Contiguous standalone `z` (`z_off == 0` and `z_stride == hv * head_dim`): slower at
///     `M=128 (+1.6%)`, `M=512 (+4.9%)`, `M=1024 (+11.0%)`, `M=2048 (+10.3%)`, `M=4096 (+9.5..11.6%)`.
///     Stays on `encodeBf16GdnNormGate` at every `M`.
pub fn shouldUseStridedZNormGate(z_stride: u32, z_off: u32, hv: u32, head_dim: u32) bool {
    const dense_cols: u64 = @as(u64, hv) * @as(u64, head_dim);
    return z_off != 0 or @as(u64, z_stride) != dense_cols;
}

/// Single-owner auto router: dispatches strided/joined `z_buf` to `encodeBf16GdnNormGateStridedZ`
/// and contiguous standalone `z_buf` to `encodeBf16GdnNormGate` per `shouldUseStridedZNormGate`.
pub fn encodeBf16GdnNormGateAuto(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Bf16GdnNormGateStridedZSpec,
) common.DispatchError!common.DispatchResult {
    const facts: op_contract.Facts(Bf16GdnNormGateStridedZArg) = .init(.{
        .y_in = spec.y_in.facts(),
        .z_buf = spec.z_buf.facts(),
        .norm_w = spec.norm_w.facts(),
        .y_out = spec.y_out.facts(),
    });
    const v = try op_contract.validate(&BF16_GDN_NORM_GATE_STRIDED_Z_CONTRACT, .metal, &facts, .{
        .z_off = spec.z_off,
        .eps = spec.eps,
    });
    if (shouldUseStridedZNormGate(v.dims.z_stride, v.dims.z_off, v.dims.hv, v.dims.head_dim)) {
        return encodeBf16GdnNormGateStridedZ(dev, cache, enc, spec);
    }
    const shape3 = [3]i32{ @intCast(v.dims.m_rows), @intCast(v.dims.hv), @intCast(v.dims.head_dim) };
    var y3 = try qs.Tensor.initContiguous(spec.y_in.mtlBuf(), spec.y_in.byteOffset(), spec.y_in.hostPtr(), &shape3, .bfloat16);
    y3.owner = spec.y_in.owner;
    var z3 = try qs.Tensor.initContiguous(spec.z_buf.mtlBuf(), spec.z_buf.byteOffset(), spec.z_buf.hostPtr(), &shape3, .bfloat16);
    z3.owner = spec.z_buf.owner;
    var o3 = try qs.Tensor.initContiguous(spec.y_out.mtlBuf(), spec.y_out.byteOffset(), spec.y_out.hostPtr(), &shape3, .bfloat16);
    o3.owner = spec.y_out.owner;
    return encodeBf16GdnNormGate(dev, cache, enc, .{
        .y_in = y3,
        .z_in = z3,
        .norm_w = spec.norm_w,
        .y_out = o3,
        .eps = spec.eps,
    });
}

test "gdn/bf16_norm_gate: comptime ABI slots and fail-closed contract" {
    const root = graphs.graph_gdn_bf16_norm_gate_bf16.single;
    try std.testing.expectEqual(@as(u32, 0), comptime common.bufSlot(root, "y_in"));
    try std.testing.expectEqual(@as(u32, 1), comptime common.bufSlot(root, "z_in"));
    try std.testing.expectEqual(@as(u32, 2), comptime common.bufSlot(root, "norm_w"));
    try std.testing.expectEqual(@as(u32, 3), comptime common.bufSlot(root, "y_out"));
    try std.testing.expectEqual(@as(u32, 4), comptime common.paramsSlot(root));

    const ok: op_contract.Facts(Bf16GdnNormGateArg) = .init(.{
        .y_in = common.makeFakeFacts(&.{ 4, 8, 128 }, .bfloat16, 1),
        .z_in = common.makeFakeFacts(&.{ 4, 8, 128 }, .bfloat16, 2),
        .norm_w = common.makeFakeFacts(&.{128}, .bfloat16, 3),
        .y_out = common.makeFakeFacts(&.{ 4, 8, 128 }, .bfloat16, 4),
    });
    const v = try op_contract.validate(&BF16_GDN_NORM_GATE_CONTRACT, .metal, &ok, 1e-6);
    try std.testing.expectEqual(@as(u32, 4), v.dims.m_rows);
    try std.testing.expectEqual(@as(u32, 8), v.dims.hv);
    try std.testing.expectEqual(@as(u32, 128), v.dims.head_dim);

    // Non-positive or NaN eps refused
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&BF16_GDN_NORM_GATE_CONTRACT, .metal, &ok, 0.0));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&BF16_GDN_NORM_GATE_CONTRACT, .metal, &ok, -1e-6));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&BF16_GDN_NORM_GATE_CONTRACT, .metal, &ok, std.math.nan(f32)));

    // Mismatched norm_w refused
    var bad_w = ok;
    bad_w.set(.norm_w, common.makeFakeFacts(&.{64}, .bfloat16, 3));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&BF16_GDN_NORM_GATE_CONTRACT, .metal, &bad_w, 1e-6));

    // Aliasing y_out with y_in refused
    var bad_alias = ok;
    bad_alias.set(.y_out, common.makeFakeFacts(&.{ 4, 8, 128 }, .bfloat16, 1));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&BF16_GDN_NORM_GATE_CONTRACT, .metal, &bad_alias, 1e-6));

    // Wrong dtype refused
    var bad_dt = ok;
    bad_dt.set(.y_out, common.makeFakeFacts(&.{ 4, 8, 128 }, .float32, 4));
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&BF16_GDN_NORM_GATE_CONTRACT, .metal, &bad_dt, 1e-6));
}

test "gdn/bf16_norm_gate_strided_z: comptime ABI slots and fail-closed contract" {
    const root = graphs.graph_gdn_bf16_norm_gate_strided_z_bf16.single;
    try std.testing.expectEqual(@as(u32, 0), comptime common.bufSlot(root, "y_in"));
    try std.testing.expectEqual(@as(u32, 1), comptime common.bufSlot(root, "z_buf"));
    try std.testing.expectEqual(@as(u32, 2), comptime common.bufSlot(root, "norm_w"));
    try std.testing.expectEqual(@as(u32, 3), comptime common.bufSlot(root, "y_out"));
    try std.testing.expectEqual(@as(u32, 4), comptime common.paramsSlot(root));

    // Joined qkvz `[M, 12288]` with `z_off=8192`
    const ok_joined: op_contract.Facts(Bf16GdnNormGateStridedZArg) = .init(.{
        .y_in = common.makeFakeFacts(&.{ 16, 32, 128 }, .bfloat16, 1),
        .z_buf = common.makeFakeFacts(&.{ 16, 12288 }, .bfloat16, 2),
        .norm_w = common.makeFakeFacts(&.{128}, .bfloat16, 3),
        .y_out = common.makeFakeFacts(&.{ 16, 32, 128 }, .bfloat16, 4),
    });
    const vj = try op_contract.validate(&BF16_GDN_NORM_GATE_STRIDED_Z_CONTRACT, .metal, &ok_joined, .{ .z_off = 8192, .eps = 1e-6 });
    try std.testing.expectEqual(@as(u32, 16), vj.dims.m_rows);
    try std.testing.expectEqual(@as(u32, 32), vj.dims.hv);
    try std.testing.expectEqual(@as(u32, 128), vj.dims.head_dim);
    try std.testing.expectEqual(@as(u32, 12288), vj.dims.z_stride);
    try std.testing.expectEqual(@as(u32, 8192), vj.dims.z_off);

    // Rank-4 `y_in`/`y_out` + rank-3 joined `z_buf [1, M, 12288]` (including M=1 disambiguation)
    const ok_r4: op_contract.Facts(Bf16GdnNormGateStridedZArg) = .init(.{
        .y_in = common.makeFakeFacts(&.{ 1, 1, 32, 128 }, .bfloat16, 1),
        .z_buf = common.makeFakeFacts(&.{ 1, 1, 12288 }, .bfloat16, 2),
        .norm_w = common.makeFakeFacts(&.{128}, .bfloat16, 3),
        .y_out = common.makeFakeFacts(&.{ 1, 1, 32, 128 }, .bfloat16, 4),
    });
    const vr4 = try op_contract.validate(&BF16_GDN_NORM_GATE_STRIDED_Z_CONTRACT, .metal, &ok_r4, .{ .z_off = 8192, .eps = 1e-6 });
    try std.testing.expectEqual(@as(u32, 1), vr4.dims.m_rows);
    try std.testing.expectEqual(@as(u32, 12288), vr4.dims.z_stride);

    // Standalone `[1, 32, 128]` with M=1 (must disambiguate to z_stride = 32*128 = 4096)
    const ok_standalone_m1: op_contract.Facts(Bf16GdnNormGateStridedZArg) = .init(.{
        .y_in = common.makeFakeFacts(&.{ 1, 32, 128 }, .bfloat16, 1),
        .z_buf = common.makeFakeFacts(&.{ 1, 32, 128 }, .bfloat16, 2),
        .norm_w = common.makeFakeFacts(&.{128}, .bfloat16, 3),
        .y_out = common.makeFakeFacts(&.{ 1, 32, 128 }, .bfloat16, 4),
    });
    const vs1 = try op_contract.validate(&BF16_GDN_NORM_GATE_STRIDED_Z_CONTRACT, .metal, &ok_standalone_m1, .{ .z_off = 0, .eps = 1e-6 });
    try std.testing.expectEqual(@as(u32, 4096), vs1.dims.z_stride);

    // Generic arbitrary head_dim & non-multiple-of-4 HV + unaligned z_off accepted
    const ok_generic: op_contract.Facts(Bf16GdnNormGateStridedZArg) = .init(.{
        .y_in = common.makeFakeFacts(&.{ 3, 5, 193 }, .bfloat16, 1),
        .z_buf = common.makeFakeFacts(&.{ 3, 1500 }, .bfloat16, 2),
        .norm_w = common.makeFakeFacts(&.{193}, .bfloat16, 3),
        .y_out = common.makeFakeFacts(&.{ 3, 5, 193 }, .bfloat16, 4),
    });
    const vg = try op_contract.validate(&BF16_GDN_NORM_GATE_STRIDED_Z_CONTRACT, .metal, &ok_generic, .{ .z_off = 117, .eps = 1e-6 });
    try std.testing.expectEqual(@as(u32, 193), vg.dims.head_dim);
    try std.testing.expectEqual(@as(u32, 1500), vg.dims.z_stride);

    // Negative: z_off + hv * head_dim > z_stride refused
    try std.testing.expectError(
        error.InvalidShape,
        op_contract.validate(&BF16_GDN_NORM_GATE_STRIDED_Z_CONTRACT, .metal, &ok_joined, .{ .z_off = 8196, .eps = 1e-6 }),
    );

    // Negative: non-positive / NaN eps refused
    try std.testing.expectError(
        error.InvalidShape,
        op_contract.validate(&BF16_GDN_NORM_GATE_STRIDED_Z_CONTRACT, .metal, &ok_joined, .{ .z_off = 8192, .eps = 0.0 }),
    );
    try std.testing.expectError(
        error.InvalidShape,
        op_contract.validate(&BF16_GDN_NORM_GATE_STRIDED_Z_CONTRACT, .metal, &ok_joined, .{ .z_off = 8192, .eps = std.math.nan(f32) }),
    );

    // Negative: unaligned byte_offset on D=128 vectorized fast path refused
    var bad_align = ok_joined;
    var z_unaligned = common.makeFakeFacts(&.{ 16, 12288 }, .bfloat16, 2);
    z_unaligned.byte_offset = 2;
    bad_align.set(.z_buf, z_unaligned);
    try std.testing.expectError(
        error.InvalidShape,
        op_contract.validate(&BF16_GDN_NORM_GATE_STRIDED_Z_CONTRACT, .metal, &bad_align, .{ .z_off = 8192, .eps = 1e-6 }),
    );

    // Negative: aliasing y_out with z_buf refused
    var bad_alias = ok_joined;
    bad_alias.set(.y_out, common.makeFakeFacts(&.{ 16, 32, 128 }, .bfloat16, 2));
    try std.testing.expectError(
        error.InvalidShape,
        op_contract.validate(&BF16_GDN_NORM_GATE_STRIDED_Z_CONTRACT, .metal, &bad_alias, .{ .z_off = 8192, .eps = 1e-6 }),
    );

    // Negative: wrong dtype refused
    var bad_dt = ok_joined;
    bad_dt.set(.z_buf, common.makeFakeFacts(&.{ 16, 12288 }, .float32, 2));
    try std.testing.expectError(
        error.InvalidDType,
        op_contract.validate(&BF16_GDN_NORM_GATE_STRIDED_Z_CONTRACT, .metal, &bad_dt, .{ .z_off = 8192, .eps = 1e-6 }),
    );

    // Single-owner routing rule: joined/strided Z -> true; contiguous standalone Z -> false.
    try std.testing.expect(shouldUseStridedZNormGate(12288, 8192, 32, 128));
    try std.testing.expect(shouldUseStridedZNormGate(8192, 0, 32, 128));
    try std.testing.expect(!shouldUseStridedZNormGate(4096, 0, 32, 128));
}
