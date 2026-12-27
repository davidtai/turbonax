// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for H=256 block-256 symmetric int8 quantizers:
//!   - `QuantB256R1Core` (`quant_b256_k2048_bf16` L127 & `quant_b256_k1024_bf16` L782)
//!   - `QuantB256FastCore` (`quant_b256_fast_bf16` L128, `K=2048`)
//!   - `QuantSmallMB256Core` (`quant_smallm_b256_bf16` L191, `K=2048`, `M <= 64`, row-major scales)
//!   - `QuantMoeRot256Fast2Core` (`quant_moe_rot256_fast2_bf16` L149, `K=512`)
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Whenever `x` was written earlier in
//! the same compute encoder, the caller MUST issue `enc.memoryBarrierBuffers()` before calling
//! `encodeQuantB256` / `encodeQuantSmallMB256`, and again before any downstream kernel reads
//! `q` or `s`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const FWHT_BLOCK: u32 = graphs.FWHT_BLOCK; // 256
/// Minimum `M` for `.auto` to pick `QuantB256FastCore` (`RPT=8` -> `>= 256` TGs).
pub const FAST_M_THRESHOLD: u32 = graphs.QUANT_FAST_MIN_M; // 2048
/// Minimum `M` for `.auto` to pick `QuantMoeRot256Fast2Core` (`64` rows/TG x `2` blocks -> `>= 256` TGs).
pub const MOE_FAST2_M_THRESHOLD: u32 = graphs.MOE_ROT_QUANT_MIN_M; // 8192

/// Single-owner domain bounds struct shared by `validate*` and `tests/gpu_quant_gate.zig`.
pub const QuantDomain = struct {
    min_m: u32,
    max_m: u32,
    allowed_ks: []const u32,
    x_align_bytes: usize = 16,
    q_align_bytes: usize = 8,

    pub fn acceptsK(self: QuantDomain, k: u32) bool {
        for (self.allowed_ks) |ak| {
            if (k == ak) return true;
        }
        return false;
    }

    pub fn accepts(self: QuantDomain, m: u32, k: u32) bool {
        return m >= self.min_m and m <= self.max_m and self.acceptsK(k);
    }
};

/// Exact `op_contract.index_limit / 2048` row cap (`2,097,151` rows -> `M * 2048 <= maxInt(u32)`).
pub const V1_MAX_M_K2048: u32 = std.math.maxInt(u32) / 2048;
/// Exact `op_contract.index_limit / 512` row cap (`8,388,607` rows -> `M * 512 <= maxInt(u32)`).
pub const V1_MAX_M_K512: u32 = std.math.maxInt(u32) / 512;
/// Matches v1 `src/w8a8/hint8_gemv.zig:743` small-M row cap (`64`).
pub const V1_SMALLM_MAX_M: u32 = 64;

pub const R1_DOMAIN: QuantDomain = .{
    .min_m = 1,
    .max_m = V1_MAX_M_K2048,
    .allowed_ks = &.{ 1024, 2048 },
};

pub const FAST_DOMAIN: QuantDomain = .{
    .min_m = 1,
    .max_m = V1_MAX_M_K2048,
    .allowed_ks = &.{2048},
};

pub const MOE_FAST2_DOMAIN: QuantDomain = .{
    .min_m = 1,
    .max_m = V1_MAX_M_K512,
    .allowed_ks = &.{512},
};

pub const SMALLM_DOMAIN: QuantDomain = .{
    .min_m = 1,
    .max_m = V1_SMALLM_MAX_M,
    .allowed_ks = &.{2048},
};

pub const QuantB256Variant = enum(u8) {
    /// Selects compile-time specialized `fast`/`r1`/`moe_fast2` when matching `FLOOR_S` and served `K`,
    /// otherwise routes to runtime-K `generic` (`K >= 256`, `K % 256 == 0`, arbitrary `floor_s > 0`).
    auto,
    /// `QuantB256R1Core` (1 row / TG, `K in {1024, 2048}`, L127 & L782).
    r1,
    /// `QuantB256FastCore` (RPT=8 rows / TG, `K == 2048`, L128).
    fast,
    /// `QuantMoeRot256Fast2Core` (64 rows / TG, `K == 512`, L149).
    moe_fast2,
    /// `QuantB256GenericCore` (4 SGs / TG, runtime `K >= 256`, `K % 256 == 0`, configurable `floor_s`).
    generic,

    pub fn domain(self: QuantB256Variant) QuantDomain {
        return switch (self) {
            .auto, .r1 => R1_DOMAIN,
            .fast => FAST_DOMAIN,
            .moe_fast2 => MOE_FAST2_DOMAIN,
            .generic => .{
                .min_m = 1,
                .max_m = std.math.maxInt(u32) / FWHT_BLOCK,
                .allowed_ks = &.{},
            },
        };
    }
};

pub const QuantB256Spec = struct {
    /// Input activations `[M, K]`, BF16, row-contiguous, 16-byte aligned.
    x: qs.Tensor,
    /// Output int8 codes `[M, K]`, int8, row-contiguous, 8-byte aligned, non-aliasing.
    q: qs.Tensor,
    /// Output f32 scales `[K / 256, M]` (block-major), float32, row-contiguous, non-aliasing.
    s: qs.Tensor,
    /// Scheduling core selector.
    variant: QuantB256Variant = .auto,
    /// Scale floor (positive and normal; default `1e-20` matches served compile-time cores).
    floor_s: f32 = graphs.FLOOR_S,
};

pub const QuantB256Config = struct {
    variant: QuantB256Variant = .auto,
    floor_s: f32 = graphs.FLOOR_S,
};

pub const QuantSmallMB256Spec = struct {
    /// Input activations `[M, K]`, BF16, row-contiguous, 16-byte aligned (`SMALLM_DOMAIN`).
    x: qs.Tensor,
    /// Output int8 codes `[M, K]`, int8, row-contiguous, 8-byte aligned, non-aliasing.
    q: qs.Tensor,
    /// Output f32 scales `[M, K / 256]` (row-major), float32, row-contiguous, non-aliasing.
    s: qs.Tensor,
};

pub const QuantArg = enum(u8) { x, q, s };

pub const QuantDims = struct {
    m_rows: u32,
    k_dim: u32,
    n_blocks: u32,
    resolved_variant: QuantB256Variant = .r1,
    floor_s: f32 = graphs.FLOOR_S,
};

pub fn resolveVariant(variant: QuantB256Variant, m_rows: u32, k_dim: u32) QuantB256Variant {
    return switch (variant) {
        .auto => if (k_dim == 2048 and m_rows >= FAST_M_THRESHOLD)
            .fast
        else if (k_dim == 2048 or k_dim == 1024)
            .r1
        else if (k_dim == 512 and m_rows >= MOE_FAST2_M_THRESHOLD)
            .moe_fast2
        else
            .generic,
        else => variant,
    };
}

pub fn resolveVariantWithFloor(variant: QuantB256Variant, m_rows: u32, k_dim: u32, floor_s: f32) QuantB256Variant {
    if (variant == .auto and floor_s != graphs.FLOOR_S) return .generic;
    return resolveVariant(variant, m_rows, k_dim);
}

fn validateQuantBlockMajorDims(
    facts: *const op_contract.Facts(QuantArg),
    cfg: QuantB256Config,
) op_contract.Error!op_contract.Need(QuantArg, QuantDims) {
    // `qs_floor_scale_f32` needs a normal floor: a subnormal scale would pass a floor of 0 or a subnormal one.
    if (!std.math.isNormal(cfg.floor_s) or !(cfg.floor_s > 0.0)) return error.InvalidShape;
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const sf = facts.get(.s) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const resolved = resolveVariantWithFloor(cfg.variant, m, k, cfg.floor_s);
    const elems = try op_contract.checkedMulU64(m, k);
    switch (cfg.variant) {
        .r1, .fast, .moe_fast2 => {
            if (cfg.floor_s != graphs.FLOOR_S) return error.InvalidShape;
            const dom = cfg.variant.domain();
            if (!dom.accepts(m, k)) return error.InvalidShape;
        },
        .auto, .generic => {
            if (k < FWHT_BLOCK or (k % FWHT_BLOCK) != 0) return error.InvalidShape;
            if (elems > std.math.maxInt(u32)) return error.InvalidShape;
        },
    }
    const nb = k / FWHT_BLOCK;

    if (qf.shape[0] != xf.shape[0] or qf.shape[1] != xf.shape[1]) return error.InvalidShape;
    if (sf.shape[0] != @as(i32, @intCast(nb)) or sf.shape[1] != xf.shape[0]) return error.InvalidShape;
    if ((xf.byte_offset & (R1_DOMAIN.x_align_bytes - 1)) != 0) return error.InvalidShape;
    if ((qf.byte_offset & (R1_DOMAIN.q_align_bytes - 1)) != 0) return error.InvalidShape;

    const s_elems = try op_contract.checkedMulU64(nb, m);
    return .{
        .dims = .{ .m_rows = m, .k_dim = k, .n_blocks = nb, .resolved_variant = resolved, .floor_s = cfg.floor_s },
        .elems = .init(.{
            .x = elems,
            .q = elems,
            .s = s_elems,
        }),
    };
}

fn validateQuantRowMajorDims(
    facts: *const op_contract.Facts(QuantArg),
    _: void,
) op_contract.Error!op_contract.Need(QuantArg, QuantDims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const sf = facts.get(.s) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    if (!SMALLM_DOMAIN.accepts(m, k)) return error.InvalidShape;
    const nb = k / FWHT_BLOCK;

    if (qf.shape[0] != xf.shape[0] or qf.shape[1] != xf.shape[1]) return error.InvalidShape;
    if (sf.shape[0] != xf.shape[0] or sf.shape[1] != @as(i32, @intCast(nb))) return error.InvalidShape;
    if ((xf.byte_offset & (SMALLM_DOMAIN.x_align_bytes - 1)) != 0) return error.InvalidShape;
    if ((qf.byte_offset & (SMALLM_DOMAIN.q_align_bytes - 1)) != 0) return error.InvalidShape;

    const elems = try op_contract.checkedMulU64(m, k);
    const s_elems = try op_contract.checkedMulU64(m, nb);
    return .{
        .dims = .{ .m_rows = m, .k_dim = k, .n_blocks = nb },
        .elems = .init(.{
            .x = elems,
            .q = elems,
            .s = s_elems,
        }),
    };
}

/// Fail-closed contract for block-major `s [K / 256, M]` quantizers (`r1`, `fast`, `moe_fast2`, `generic`).
pub const QUANT_B256_CONTRACT: op_contract.OpContract(QuantArg, common.Route, QuantB256Config, QuantDims) = .{
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .q = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .s = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.quant_b256_k2048_bf16_metal_fn,
            fusion_gen.quant_b256_k1024_bf16_metal_fn,
            fusion_gen.quant_b256_fast_bf16_metal_fn,
            fusion_gen.quant_moe_rot256_fast2_bf16_metal_fn,
            fusion_gen.quant_b256_generic_bf16_metal_fn,
        },
    }),
    .dims = validateQuantBlockMajorDims,
};

/// Fail-closed contract for row-major `s [M, K / 256]` small-M quantizer (`quant_smallm_b256_bf16`).
pub const QUANT_SMALLM_B256_CONTRACT: op_contract.OpContract(QuantArg, common.Route, void, QuantDims) = .{
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .q = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .s = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.quant_smallm_b256_bf16_metal_fn,
        },
    }),
    .dims = validateQuantRowMajorDims,
};

pub fn buildQuantB256GenericFnConstants(k_dim: u32) qs.Error!qs.FnConstants {
    const root = graphs.graph_quant_b256_generic_bf16.single;
    comptime {
        if (fusion.params.hasFnConst(root, "m_rows")) {
            @compileError("QuantB256Generic must never mark m_rows as a function constant");
        }
        if (fusion.params.fnConstSlot(root, "k_dim") != 0) {
            @compileError("QuantB256Generic fn_const_params slot mismatch");
        }
    }
    var fc: qs.FnConstants = .{};
    try fusion.params.putFnConst(root, "k_dim", &fc, k_dim);
    return fc;
}

/// Pre-compiles and caches the `k_dim`-specialized `QuantB256GenericCore` Metal pipeline at model load.
pub fn prewarmQuantB256GenericFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    k_dim: u32,
) common.DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (k_dim < FWHT_BLOCK or (k_dim % FWHT_BLOCK) != 0) return error.InvalidShape;
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.quant_b256_generic_bf16_metal_fn,
        .msl_source = fusion_gen.quant_b256_generic_bf16_metal_msl,
        .math_mode = fusion_gen.quant_b256_generic_bf16_metal_math_mode,
    };
    const fc = try buildQuantB256GenericFnConstants(k_dim);
    const pso = try cache.getOrCompileBundleFc(dev, bundle, &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < graphs.QUANT_GENERIC_TG_THREADS) {
        return error.OccupancyFloorFailed;
    }
    return pso;
}

fn dispatchQuantGraph(
    comptime root: fusion.tree.Root,
    comptime ParamsT: type,
    comptime require_fc: bool,
    bundle: qs.KernelBundle,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    ticket: anytype,
    x: qs.Tensor,
    q: qs.Tensor,
    s: qs.Tensor,
    p: ParamsT,
    grid: [3]u32,
    tg_threads: u32,
) common.DispatchError!common.DispatchResult {
    const tg: [3]u32 = .{ tg_threads, 1, 1 };
    const pso = if (comptime require_fc) blk: {
        const fc = try buildQuantB256GenericFnConstants(p.k_dim);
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
    if (metrics.max_total_threads_per_threadgroup < tg_threads) return error.OccupancyFloorFailed;

    try enc.setTensorReadOnly(x, comptime common.bufSlot(root, "x"));
    try enc.setTensor(q, comptime common.bufSlot(root, "q"));
    try enc.setTensor(s, comptime common.bufSlot(root, "s"));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .graph_name = common.graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

fn encodeQuantB256Impl(
    comptime require_generic_fc: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: QuantB256Spec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(QuantArg) = .init(.{
        .x = spec.x.facts(),
        .q = spec.q.facts(),
        .s = spec.s.facts(),
    });
    const v = try op_contract.validate(&QUANT_B256_CONTRACT, .metal, &facts, .{
        .variant = spec.variant,
        .floor_s = spec.floor_s,
    });
    const p_fixed: graphs.QuantParams = .{ .m_rows = v.dims.m_rows };
    return switch (v.dims.resolved_variant) {
        .r1 => switch (v.dims.k_dim) {
            2048 => dispatchQuantGraph(
                graphs.graph_quant_b256_k2048_bf16.single,
                graphs.QuantParams,
                false,
                .{
                    .fn_name_z = fusion_gen.quant_b256_k2048_bf16_metal_fn,
                    .msl_source = fusion_gen.quant_b256_k2048_bf16_metal_msl,
                    .math_mode = fusion_gen.quant_b256_k2048_bf16_metal_math_mode,
                },
                dev,
                cache,
                enc,
                v.ticket(),
                spec.x,
                spec.q,
                spec.s,
                p_fixed,
                .{ v.dims.m_rows, common.ceilDiv(v.dims.n_blocks, graphs.QUANT_NSG), 1 },
                graphs.QUANT_TG_THREADS,
            ),
            1024 => dispatchQuantGraph(
                graphs.graph_quant_b256_k1024_bf16.single,
                graphs.QuantParams,
                false,
                .{
                    .fn_name_z = fusion_gen.quant_b256_k1024_bf16_metal_fn,
                    .msl_source = fusion_gen.quant_b256_k1024_bf16_metal_msl,
                    .math_mode = fusion_gen.quant_b256_k1024_bf16_metal_math_mode,
                },
                dev,
                cache,
                enc,
                v.ticket(),
                spec.x,
                spec.q,
                spec.s,
                p_fixed,
                .{ v.dims.m_rows, common.ceilDiv(v.dims.n_blocks, graphs.QUANT_NSG), 1 },
                graphs.QUANT_TG_THREADS,
            ),
            else => error.InvalidShape,
        },
        .fast => dispatchQuantGraph(
            graphs.graph_quant_b256_fast_bf16.single,
            graphs.QuantParams,
            false,
            .{
                .fn_name_z = fusion_gen.quant_b256_fast_bf16_metal_fn,
                .msl_source = fusion_gen.quant_b256_fast_bf16_metal_msl,
                .math_mode = fusion_gen.quant_b256_fast_bf16_metal_math_mode,
            },
            dev,
            cache,
            enc,
            v.ticket(),
            spec.x,
            spec.q,
            spec.s,
            p_fixed,
            .{ common.ceilDiv(v.dims.m_rows, graphs.QUANT_FAST_RPT), common.ceilDiv(v.dims.n_blocks, graphs.QUANT_NSG), 1 },
            graphs.QUANT_TG_THREADS,
        ),
        .moe_fast2 => dispatchQuantGraph(
            graphs.graph_quant_moe_rot256_fast2_bf16.single,
            graphs.QuantParams,
            false,
            .{
                .fn_name_z = fusion_gen.quant_moe_rot256_fast2_bf16_metal_fn,
                .msl_source = fusion_gen.quant_moe_rot256_fast2_bf16_metal_msl,
                .math_mode = fusion_gen.quant_moe_rot256_fast2_bf16_metal_math_mode,
            },
            dev,
            cache,
            enc,
            v.ticket(),
            spec.x,
            spec.q,
            spec.s,
            p_fixed,
            .{ common.ceilDiv(v.dims.m_rows, graphs.MOE_ROT_QUANT_TG_ROWS), v.dims.n_blocks, 1 },
            graphs.QUANT_TG_THREADS,
        ),
        .generic => dispatchQuantGraph(
            graphs.graph_quant_b256_generic_bf16.single,
            graphs.QuantB256GenericParams,
            require_generic_fc,
            .{
                .fn_name_z = fusion_gen.quant_b256_generic_bf16_metal_fn,
                .msl_source = fusion_gen.quant_b256_generic_bf16_metal_msl,
                .math_mode = fusion_gen.quant_b256_generic_bf16_metal_math_mode,
            },
            dev,
            cache,
            enc,
            v.ticket(),
            spec.x,
            spec.q,
            spec.s,
            .{ .m_rows = v.dims.m_rows, .k_dim = v.dims.k_dim, .floor_s = v.dims.floor_s },
            .{ v.dims.n_blocks, common.ceilDiv(v.dims.m_rows, graphs.QUANT_GENERIC_NSG), 1 },
            graphs.QUANT_GENERIC_TG_THREADS,
        ),
        .auto => unreachable,
    };
}

/// Encodes H=256 block-256 symmetric int8 quantization with block-major scales `s [K / 256, M]`
/// (unspecialized runtime-K for `.generic`).
pub fn encodeQuantB256(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: QuantB256Spec,
) common.DispatchError!common.DispatchResult {
    return encodeQuantB256Impl(false, dev, cache, enc, spec);
}

/// Fail-closed request-path dispatch for H=256 block-256 symmetric int8 quantization:
/// uses compile-time-K fast paths when selected and strictly requires the prewarmed
/// `k_dim`-specialized pipeline for `.generic` (`Error.PipelineNotPrepared` on miss; never falls back).
pub fn encodeQuantB256Fc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: QuantB256Spec,
) common.DispatchError!common.DispatchResult {
    return encodeQuantB256Impl(true, dev, cache, enc, spec);
}

/// Encodes small-M H=256 block-256 symmetric int8 quantization with row-major scales `s [M, K / 256]`.
pub fn encodeQuantSmallMB256(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: QuantSmallMB256Spec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(QuantArg) = .init(.{
        .x = spec.x.facts(),
        .q = spec.q.facts(),
        .s = spec.s.facts(),
    });
    const v = try op_contract.validate(&QUANT_SMALLM_B256_CONTRACT, .metal, &facts, {});
    return dispatchQuantGraph(
        graphs.graph_quant_smallm_b256_bf16.single,
        graphs.QuantParams,
        false,
        .{
            .fn_name_z = fusion_gen.quant_smallm_b256_bf16_metal_fn,
            .msl_source = fusion_gen.quant_smallm_b256_bf16_metal_msl,
            .math_mode = fusion_gen.quant_smallm_b256_bf16_metal_math_mode,
        },
        dev,
        cache,
        enc,
        v.ticket(),
        spec.x,
        spec.q,
        spec.s,
        .{ .m_rows = v.dims.m_rows },
        .{ v.dims.n_blocks, v.dims.m_rows, 1 },
        graphs.QUANT_SMALLM_TG_THREADS,
    );
}

test "quant/quant_b256: single-owner domains (min/max/one-past, served K, generic K, scales, alignment)" {
    // Block-major specialized variants: accept min_m, max_m for every allowed K; refuse max_m + 1 and unserved K
    inline for ([_]QuantB256Variant{ .r1, .fast, .moe_fast2 }) |variant| {
        const dom = variant.domain();
        for (dom.allowed_ks) |k_u| {
            const k: usize = k_u;
            const nb: usize = k / FWHT_BLOCK;
            for ([_]usize{ dom.min_m, dom.max_m }) |m_val| {
                const ok: op_contract.Facts(QuantArg) = .init(.{
                    .x = common.makeFakeFacts(&.{ m_val, k }, .bfloat16, 1),
                    .q = common.makeFakeFacts(&.{ m_val, k }, .int8, 2),
                    .s = common.makeFakeFacts(&.{ nb, m_val }, .float32, 3),
                });
                const v = try op_contract.validate(&QUANT_B256_CONTRACT, .metal, &ok, .{ .variant = variant });
                try std.testing.expectEqual(@as(u32, @intCast(m_val)), v.dims.m_rows);
                try std.testing.expectEqual(k_u, v.dims.k_dim);
            }
            // One past max_m refused
            const over_m: op_contract.Facts(QuantArg) = .init(.{
                .x = common.makeFakeFacts(&.{ dom.max_m + 1, k }, .bfloat16, 1),
                .q = common.makeFakeFacts(&.{ dom.max_m + 1, k }, .int8, 2),
                .s = common.makeFakeFacts(&.{ nb, dom.max_m + 1 }, .float32, 3),
            });
            const over_err: op_contract.Error = if (@as(u64, dom.max_m + 1) * k > std.math.maxInt(u32))
                error.ElementLimitExceeded
            else
                error.InvalidShape;
            try std.testing.expectError(over_err, op_contract.validate(&QUANT_B256_CONTRACT, .metal, &over_m, .{ .variant = variant }));
        }
        // Unserved K refused on explicit specialized variant
        const bad_k: usize = if (variant == .moe_fast2) 2048 else 512;
        const bad_k_facts: op_contract.Facts(QuantArg) = .init(.{
            .x = common.makeFakeFacts(&.{ 4, bad_k }, .bfloat16, 1),
            .q = common.makeFakeFacts(&.{ 4, bad_k }, .int8, 2),
            .s = common.makeFakeFacts(&.{ bad_k / FWHT_BLOCK, 4 }, .float32, 3),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&QUANT_B256_CONTRACT, .metal, &bad_k_facts, .{ .variant = variant }));
    }

    // Generic & auto variants accept arbitrary K % 256 == 0 (including K=256, 512, 4096, 16640) and custom floor_s
    for ([_]usize{ 256, 512, 1024, 2048, 4096, 16640 }) |k| {
        const nb = k / FWHT_BLOCK;
        const ok_gen: op_contract.Facts(QuantArg) = .init(.{
            .x = common.makeFakeFacts(&.{ 5, k }, .bfloat16, 1),
            .q = common.makeFakeFacts(&.{ 5, k }, .int8, 2),
            .s = common.makeFakeFacts(&.{ nb, 5 }, .float32, 3),
        });
        const v_gen = try op_contract.validate(&QUANT_B256_CONTRACT, .metal, &ok_gen, .{ .variant = .generic, .floor_s = 1e-12 });
        try std.testing.expectEqual(QuantB256Variant.generic, v_gen.dims.resolved_variant);
        const v_auto = try op_contract.validate(&QUANT_B256_CONTRACT, .metal, &ok_gen, .{ .variant = .auto, .floor_s = 1e-12 });
        try std.testing.expectEqual(QuantB256Variant.generic, v_auto.dims.resolved_variant);
    }

    // Refuse non-256 K and a floor_s that is not a positive normal number
    const bad_k_gen: op_contract.Facts(QuantArg) = .init(.{
        .x = common.makeFakeFacts(&.{ 4, 384 }, .bfloat16, 1),
        .q = common.makeFakeFacts(&.{ 4, 384 }, .int8, 2),
        .s = common.makeFakeFacts(&.{ 1, 4 }, .float32, 3),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&QUANT_B256_CONTRACT, .metal, &bad_k_gen, .{ .variant = .auto }));
    const ok_256: op_contract.Facts(QuantArg) = .init(.{
        .x = common.makeFakeFacts(&.{ 4, 256 }, .bfloat16, 1),
        .q = common.makeFakeFacts(&.{ 4, 256 }, .int8, 2),
        .s = common.makeFakeFacts(&.{ 1, 4 }, .float32, 3),
    });
    const min_normal = std.math.floatMin(f32);
    _ = try op_contract.validate(&QUANT_B256_CONTRACT, .metal, &ok_256, .{ .variant = .auto, .floor_s = min_normal });
    for ([_]f32{ 0.0, -0.0, -1e-20, std.math.floatTrueMin(f32), std.math.nextAfter(f32, min_normal, 0.0), std.math.inf(f32), std.math.nan(f32) }) |bad_floor| {
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&QUANT_B256_CONTRACT, .metal, &ok_256, .{ .variant = .auto, .floor_s = bad_floor }));
    }

    // SmallM row-major domain: min_m, max_m=64 accepted; max_m+1=65 and unserved K refused
    const sm_k: usize = SMALLM_DOMAIN.allowed_ks[0];
    const sm_nb: usize = sm_k / FWHT_BLOCK;
    for ([_]usize{ SMALLM_DOMAIN.min_m, SMALLM_DOMAIN.max_m }) |m_val| {
        const ok: op_contract.Facts(QuantArg) = .init(.{
            .x = common.makeFakeFacts(&.{ m_val, sm_k }, .bfloat16, 1),
            .q = common.makeFakeFacts(&.{ m_val, sm_k }, .int8, 2),
            .s = common.makeFakeFacts(&.{ m_val, sm_nb }, .float32, 3),
        });
        const v = try op_contract.validate(&QUANT_SMALLM_B256_CONTRACT, .metal, &ok, {});
        try std.testing.expectEqual(@as(u32, @intCast(m_val)), v.dims.m_rows);
    }
    const sm_over: op_contract.Facts(QuantArg) = .init(.{
        .x = common.makeFakeFacts(&.{ SMALLM_DOMAIN.max_m + 1, sm_k }, .bfloat16, 1),
        .q = common.makeFakeFacts(&.{ SMALLM_DOMAIN.max_m + 1, sm_k }, .int8, 2),
        .s = common.makeFakeFacts(&.{ SMALLM_DOMAIN.max_m + 1, sm_nb }, .float32, 3),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&QUANT_SMALLM_B256_CONTRACT, .metal, &sm_over, {}));
    const sm_bad_k: op_contract.Facts(QuantArg) = .init(.{
        .x = common.makeFakeFacts(&.{ 4, 512 }, .bfloat16, 1),
        .q = common.makeFakeFacts(&.{ 4, 512 }, .int8, 2),
        .s = common.makeFakeFacts(&.{ 4, 2 }, .float32, 3),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&QUANT_SMALLM_B256_CONTRACT, .metal, &sm_bad_k, {}));

    // Block-major refuses row-major s [M, K/256] and vice versa
    const bm_bad_s: op_contract.Facts(QuantArg) = .init(.{
        .x = common.makeFakeFacts(&.{ 32, 2048 }, .bfloat16, 1),
        .q = common.makeFakeFacts(&.{ 32, 2048 }, .int8, 2),
        .s = common.makeFakeFacts(&.{ 32, 8 }, .float32, 3),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&QUANT_B256_CONTRACT, .metal, &bm_bad_s, .{ .variant = .r1 }));
    const rm_bad_s: op_contract.Facts(QuantArg) = .init(.{
        .x = common.makeFakeFacts(&.{ 32, 2048 }, .bfloat16, 1),
        .q = common.makeFakeFacts(&.{ 32, 2048 }, .int8, 2),
        .s = common.makeFakeFacts(&.{ 8, 32 }, .float32, 3),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&QUANT_SMALLM_B256_CONTRACT, .metal, &rm_bad_s, {}));

    // Refuse q unaligned (< 8 B)
    var unaligned_q = common.makeFakeFacts(&.{ 32, 2048 }, .int8, 2);
    unaligned_q.byte_offset = 4;
    const bad_q_align: op_contract.Facts(QuantArg) = .init(.{
        .x = common.makeFakeFacts(&.{ 32, 2048 }, .bfloat16, 1),
        .q = unaligned_q,
        .s = common.makeFakeFacts(&.{ 8, 32 }, .float32, 3),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&QUANT_B256_CONTRACT, .metal, &bad_q_align, .{ .variant = .r1 }));

    // Auto routing (requires >= 256 TGs before selecting multi-row pipelined cores)
    try std.testing.expectEqual(QuantB256Variant.r1, resolveVariant(.auto, 512, 2048));
    try std.testing.expectEqual(QuantB256Variant.r1, resolveVariant(.auto, 2047, 2048));
    try std.testing.expectEqual(QuantB256Variant.fast, resolveVariant(.auto, 2048, 2048));
    try std.testing.expectEqual(QuantB256Variant.r1, resolveVariant(.auto, 1024, 1024));
    try std.testing.expectEqual(QuantB256Variant.generic, resolveVariant(.auto, 8, 512));
    try std.testing.expectEqual(QuantB256Variant.generic, resolveVariant(.auto, 64, 512));
    try std.testing.expectEqual(QuantB256Variant.generic, resolveVariant(.auto, 8191, 512));
    try std.testing.expectEqual(QuantB256Variant.moe_fast2, resolveVariant(.auto, 8192, 512));
    try std.testing.expectEqual(QuantB256Variant.generic, resolveVariant(.auto, 16, 256));
    try std.testing.expectEqual(QuantB256Variant.generic, resolveVariant(.auto, 16, 4096));
    try std.testing.expectEqual(QuantB256Variant.generic, resolveVariantWithFloor(.auto, 2048, 2048, 1e-12));
}
