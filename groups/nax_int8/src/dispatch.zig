// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `turbonax-nax-int8` (`hint8_gemv`, `BM=1..12`,
//! both `bf16` and `f32` outputs, including large-N `lm_head` `fast1` (`RPT=2, BN=16`) and `nsg4` (`RPT=1, BN=8`)).
//!
//! Single-owner domain bounds live in `graphs.zig` and are re-exported here:
//!   - `MIN_GEMV_M .. MAX_COMPILED_BM` (`1..12` BF16; `1..MAX_COMPILED_F32_BM` (`1..8`) F32)
//!   - Small/medium-N BF16: `MIN_GEMV_N .. MAX_SERVED_NSG4_N` (`1..65535`), `K in 256..4096` (`% 256 == 0`)
//!   - Large-N LM-head (`LM_HEAD_SHAPES`, `N=248320, K=2048`): exact 14 served `(M, y_dtype)` pairs
//!     (`(M in {1, 4..8}, bf16)` + `(M=1..8, f32)`; `M=2, 3` keep FP32).

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const hint_fmt = @import("hint4l_moe_hybrid.zig");
pub const HintPromptFormat = hint_fmt.HintPromptFormat;

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const GEMV_NSG: u32 = 4;
pub const GEMV_BN: u32 = 8;
pub const GEMV_FAST1_BN: u32 = 16;
pub const GEMV_FG: u32 = graphs.ALIGN_GEMV_K;

pub const GemvServedShape = graphs.GemvServedShape;
pub const LM_HEAD_SHAPES = graphs.LM_HEAD_SHAPES;
pub const MIN_GEMV_M: u32 = graphs.MIN_GEMV_M;
pub const MAX_COMPILED_BM: u32 = graphs.MAX_COMPILED_BM;
pub const MAX_COMPILED_F32_BM: u32 = graphs.MAX_COMPILED_F32_BM;
pub const FAST1_MAX_BM: u32 = graphs.FAST1_MAX_BM;
pub const FAST1_BF16_BMS = graphs.FAST1_BF16_BMS;
pub const LARGE_N_FAST1_THRESHOLD: u32 = graphs.LARGE_N_FAST1_THRESHOLD;
pub const MAX_SERVED_NSG4_N: u32 = graphs.MAX_SERVED_NSG4_N;
pub const MIN_GEMV_N: u32 = graphs.MIN_GEMV_N;
pub const ALIGN_GEMV_K: u32 = graphs.ALIGN_GEMV_K;
pub const MIN_GEMV_K: u32 = graphs.MIN_GEMV_K;
pub const MAX_GEMV_K: u32 = graphs.MAX_GEMV_K;

pub fn isServedLmHeadShape(n: u32, k: u32) bool {
    inline for (LM_HEAD_SHAPES) |sh| {
        if (sh.n == n and sh.k == k) return true;
    }
    return false;
}

/// Returns true iff `(m, n, k, y_dtype)` matches one of the 14 served large-N `lm_head` pairs:
/// `(M in {1, 4, 5, 6, 7, 8}, bfloat16)` (`fast1` for `M in {1, 4, 5, 6}`, `nsg4` for `M in {7, 8}`)
/// or `(M=1..8, float32)`. `M=2, 3` stay on FP32 (M5 Ultra gate regressed `M=2` BF16).
pub fn isServedLmHeadPair(m: u32, n: u32, k: u32, y_dtype: op_contract.DType) bool {
    if (!isServedLmHeadShape(n, k)) return false;
    return switch (y_dtype) {
        .bfloat16 => m == 1 or (m >= 4 and m <= MAX_COMPILED_F32_BM),
        .float32 => m >= MIN_GEMV_M and m <= MAX_COMPILED_F32_BM,
        else => false,
    };
}

pub const PsoMetrics = struct {
    max_total_threads_per_threadgroup: u32,
    thread_execution_width: u32,
    static_tg_memory_bytes: u32,
};

pub const OccupancyError = error{
    OccupancyFloorFailed,
    ThreadgroupSramExceeded,
};

pub const DispatchError = qs.Error || OccupancyError || error{UnservedPromptWidth};

pub const DispatchResult = struct {
    graph_name: []const u8,
    grid: [3]u32,
    tg: [3]u32,
    metrics: PsoMetrics,
};

pub const Route = enum(u8) { metal = 0 };

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

pub fn bufSlot(comptime root: fusion.tree.Root, comptime name: []const u8) u32 {
    return comptime blk: {
        @setEvalBranchQuota(500_000);
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        for (abi.buffers) |b| {
            if (std.mem.eql(u8, b.name, name)) break :blk b.index;
        }
        @compileError("missing buffer slot: " ++ name);
    };
}

pub fn paramsSlot(comptime root: fusion.tree.Root) u32 {
    return comptime blk: {
        @setEvalBranchQuota(500_000);
        break :blk fusion.params.deriveRootAbiLayout(root, .metal).params_buffer_index;
    };
}

pub const GemvSpec = struct {
    /// Pre-rotated BF16 activations `[M, K]`, row-contiguous. `M` in `MIN_GEMV_M..MAX_COMPILED_BM`.
    x_in: qs.Tensor,
    /// Quantized INT8 weights `[N, K]`, row-contiguous. `N` in `MIN_GEMV_N..MAX_GEMV_N`, `K` in `MIN_GEMV_K..MAX_GEMV_K` (`% ALIGN_GEMV_K == 0`).
    w_q: qs.Tensor,
    /// Per-256-block FP32 weight scales `[K / 256, N]`, row-contiguous.
    w_s: qs.Tensor,
    /// BF16 or FP32 output `[M, N]`, row-contiguous, non-aliasing.
    y_out: qs.Tensor,
};

pub const GemvArg = enum(u8) { x_in, w_q, w_s, y_out };

const GemvDims = struct {
    m: u32,
    n: u32,
    k: u32,
    y_dtype: op_contract.DType,
};

fn validateGemvDims(facts: *const op_contract.Facts(GemvArg), _: void) op_contract.Error!op_contract.Need(GemvArg, GemvDims) {
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const wf = facts.get(.w_q) orelse return error.InvalidShape;
    const sf = facts.get(.w_s) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n = try op_contract.checkedPosDimU32(wf.shape[0]);

    if (m < MIN_GEMV_M or m > MAX_COMPILED_BM) return error.InvalidShape;
    if (yf.dtype == .float32 or n >= LARGE_N_FAST1_THRESHOLD) {
        if (!isServedLmHeadPair(m, n, k, yf.dtype)) return error.InvalidShape;
    } else {
        if (n < MIN_GEMV_N or n > MAX_SERVED_NSG4_N) return error.InvalidShape;
        if (k < MIN_GEMV_K or k > MAX_GEMV_K or (k % ALIGN_GEMV_K) != 0) return error.InvalidShape;
    }

    // 16-byte `uint4` loads on `x_in` and `w_q`, 4-byte `float` on `w_s`, element width on `y_out`.
    const y_align: usize = if (yf.dtype == .float32) 4 else 2;
    if (!op_contract.isByteOffsetAligned(xf, 16) or
        !op_contract.isByteOffsetAligned(wf, 16) or
        !op_contract.isByteOffsetAligned(sf, 4) or
        !op_contract.isByteOffsetAligned(yf, y_align))
    {
        return error.InvalidShape;
    }

    const nb = k / ALIGN_GEMV_K;
    if (wf.shape[1] != xf.shape[1]) return error.InvalidShape;
    if (sf.shape[0] != nb or sf.shape[1] != wf.shape[0]) return error.InvalidShape;
    if (yf.shape[0] != xf.shape[0] or yf.shape[1] != wf.shape[0]) return error.InvalidShape;

    return .{
        .dims = .{ .m = m, .n = n, .k = k, .y_dtype = yf.dtype },
        .elems = .init(.{
            .x_in = try op_contract.checkedMulU64(m, k),
            .w_q = try op_contract.checkedMulU64(n, k),
            .w_s = try op_contract.checkedMulU64(nb, n),
            .y_out = try op_contract.checkedMulU64(m, n),
        }),
    };
}

const TOTAL_GEMV_KERNELS: usize = MAX_COMPILED_BM + FAST1_BF16_BMS.len + FAST1_MAX_BM + (MAX_COMPILED_F32_BM - FAST1_MAX_BM);

const GEMV_METAL_KERNELS: [TOTAL_GEMV_KERNELS][:0]const u8 = blk: {
    @setEvalBranchQuota(500_000);
    var fns: [TOTAL_GEMV_KERNELS][:0]const u8 = undefined;
    var i: usize = 0;
    for (graphs.GRAPHS) |entry| {
        if (entry.gemv_tile == null) continue;
        const rid = entry.graph.single.id();
        if (!std.mem.startsWith(u8, rid, "nax_int8_gemv_i8_b256f_")) continue;
        fns[i] = @field(fusion_gen, rid ++ "_metal_fn");
        i += 1;
    }
    if (i != TOTAL_GEMV_KERNELS) @compileError("GEMV_METAL_KERNELS count mismatch");
    break :blk fns;
};

fn makeBundle(comptime rid: []const u8) qs.KernelBundle {
    return .{
        .fn_name_z = @field(fusion_gen, rid ++ "_metal_fn"),
        .msl_source = @field(fusion_gen, rid ++ "_metal_msl"),
        .math_mode = @field(fusion_gen, rid ++ "_metal_math_mode"),
    };
}

const GEMV_NSG4_BF16_BUNDLES: [MAX_COMPILED_BM]qs.KernelBundle = blk: {
    @setEvalBranchQuota(500_000);
    var bundles: [MAX_COMPILED_BM]qs.KernelBundle = undefined;
    for (graphs.GRAPHS) |entry| {
        const tile = entry.gemv_tile orelse continue;
        const rid = entry.graph.single.id();
        if (!std.mem.startsWith(u8, rid, "nax_int8_gemv_i8_b256f_")) continue;
        if (tile.rpt == 1 and !tile.out_f32) {
            bundles[tile.bm - 1] = makeBundle(rid);
        }
    }
    break :blk bundles;
};

const GEMV_FAST1_BF16_BUNDLES: [FAST1_MAX_BM]?qs.KernelBundle = blk: {
    @setEvalBranchQuota(500_000);
    var bundles: [FAST1_MAX_BM]?qs.KernelBundle = @splat(null);
    var count: usize = 0;
    for (graphs.GRAPHS) |entry| {
        const tile = entry.gemv_tile orelse continue;
        const rid = entry.graph.single.id();
        if (!std.mem.startsWith(u8, rid, "nax_int8_gemv_i8_b256f_")) continue;
        if (tile.rpt == 2 and !tile.out_f32) {
            bundles[tile.bm - 1] = makeBundle(rid);
            count += 1;
        }
    }
    if (count != FAST1_BF16_BMS.len) @compileError("GEMV_FAST1_BF16_BUNDLES count mismatch");
    break :blk bundles;
};

const GEMV_FAST1_F32_BUNDLES: [FAST1_MAX_BM]qs.KernelBundle = blk: {
    @setEvalBranchQuota(500_000);
    var bundles: [FAST1_MAX_BM]qs.KernelBundle = undefined;
    for (graphs.GRAPHS) |entry| {
        const tile = entry.gemv_tile orelse continue;
        const rid = entry.graph.single.id();
        if (!std.mem.startsWith(u8, rid, "nax_int8_gemv_i8_b256f_")) continue;
        if (tile.rpt == 2 and tile.out_f32) {
            bundles[tile.bm - 1] = makeBundle(rid);
        }
    }
    break :blk bundles;
};

const GEMV_NSG4_F32_BUNDLES: [MAX_COMPILED_F32_BM - FAST1_MAX_BM]qs.KernelBundle = blk: {
    @setEvalBranchQuota(500_000);
    var bundles: [MAX_COMPILED_F32_BM - FAST1_MAX_BM]qs.KernelBundle = undefined;
    for (graphs.GRAPHS) |entry| {
        const tile = entry.gemv_tile orelse continue;
        const rid = entry.graph.single.id();
        if (!std.mem.startsWith(u8, rid, "nax_int8_gemv_i8_b256f_")) continue;
        if (tile.rpt == 1 and tile.out_f32) {
            bundles[tile.bm - FAST1_MAX_BM - 1] = makeBundle(rid);
        }
    }
    break :blk bundles;
};

/// All served `NaxInt8GemvCore` (`nax_int8_gemv_i8_b256f_*` + `nax_int8_gemv_inlrot_i8_b256f_fast1_m1_bf16`)
/// bundles for AOT capture (`rt_jit == 0`).
pub fn allServedBundles() []const qs.KernelBundle {
    const S = struct {
        const list: [TOTAL_GEMV_KERNELS + 1]qs.KernelBundle = blk: {
            var out: [TOTAL_GEMV_KERNELS + 1]qs.KernelBundle = undefined;
            var idx: usize = 0;
            for (GEMV_NSG4_BF16_BUNDLES) |b| {
                out[idx] = b;
                idx += 1;
            }
            for (GEMV_FAST1_BF16_BUNDLES) |mb| {
                if (mb) |b| {
                    out[idx] = b;
                    idx += 1;
                }
            }
            for (GEMV_FAST1_F32_BUNDLES) |b| {
                out[idx] = b;
                idx += 1;
            }
            for (GEMV_NSG4_F32_BUNDLES) |b| {
                out[idx] = b;
                idx += 1;
            }
            out[idx] = GEMV_INLROT_FAST1_M1_BF16_BUNDLE;
            idx += 1;
            if (idx != TOTAL_GEMV_KERNELS + 1) @compileError("allServedBundles count mismatch");
            break :blk out;
        };
    };
    return &S.list;
}

const DT_BF16_OR_F32: op_contract.DTypeSet = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32 });

pub const GEMV_CONTRACT: op_contract.OpContract(GemvArg, Route, void, GemvDims) = .{
    .args = .init(.{
        .x_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_s = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = DT_BF16_OR_F32, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &GEMV_METAL_KERNELS,
    }),
    .dims = validateGemvDims,
};

const SelectedGemv = struct {
    bundle: qs.KernelBundle,
    bn: u32,
};

fn selectGemv(bm: u32, n: u32, y_dtype: op_contract.DType) SelectedGemv {
    std.debug.assert(bm >= MIN_GEMV_M and bm <= MAX_COMPILED_BM);
    if (y_dtype == .float32) {
        std.debug.assert(bm <= MAX_COMPILED_F32_BM);
        if (bm <= FAST1_MAX_BM) {
            return .{ .bundle = GEMV_FAST1_F32_BUNDLES[bm - 1], .bn = GEMV_FAST1_BN };
        }
        return .{ .bundle = GEMV_NSG4_F32_BUNDLES[bm - FAST1_MAX_BM - 1], .bn = GEMV_BN };
    }
    if (n >= LARGE_N_FAST1_THRESHOLD) {
        std.debug.assert(bm <= MAX_COMPILED_F32_BM);
        if (bm <= FAST1_MAX_BM) {
            return .{ .bundle = GEMV_FAST1_BF16_BUNDLES[bm - 1].?, .bn = GEMV_FAST1_BN };
        }
        return .{ .bundle = GEMV_NSG4_BF16_BUNDLES[bm - 1], .bn = GEMV_BN };
    }
    return .{ .bundle = GEMV_NSG4_BF16_BUNDLES[bm - 1], .bn = GEMV_BN };
}

fn graphNameFromBundle(bundle: qs.KernelBundle) []const u8 {
    const fn_name: []const u8 = bundle.fn_name_z;
    const prefix = "qs_fus__";
    return if (std.mem.startsWith(u8, fn_name, prefix)) fn_name[prefix.len..] else fn_name;
}

pub fn buildGemvFnConstants(n_dim: u32, k_dim: u32) qs.Error!qs.FnConstants {
    const root = graphs.graph_nax_int8_gemv_i8_b256f_m1_bf16.single;
    comptime {
        if (fusion.params.hasFnConst(root, "m_dim")) {
            @compileError("NaxInt8GemvCore must never mark token count m_dim as a function constant");
        }
        const n_slot = fusion.params.fnConstSlot(root, "n_dim");
        const k_slot = fusion.params.fnConstSlot(root, "k_dim");
        for (graphs.GRAPHS) |entry| {
            const r = entry.graph.single;
            if (r != .gemv) continue;
            if (!std.mem.startsWith(u8, r.id(), "nax_int8_gemv_i8_b256f_")) continue;
            if (fusion.params.fnConstSlot(r, "n_dim") != n_slot or fusion.params.fnConstSlot(r, "k_dim") != k_slot) {
                @compileError("NaxInt8GemvCore fn_const_params slot mismatch on " ++ r.id());
            }
        }
    }
    var fc: qs.FnConstants = .{};
    try fusion.params.putFnConst(root, "n_dim", &fc, n_dim);
    try fusion.params.putFnConst(root, "k_dim", &fc, k_dim);
    return fc;
}

/// Pre-compiles and caches the `(n_dim, k_dim)`-specialized `NaxInt8GemvCore` Metal pipeline at
/// model load so `encodeGemvFc` binds via `requireAndBindSpecialized` with zero request-time
/// compilation.
pub fn prewarmGemvFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    bm: u32,
    n_dim: u32,
    k_dim: u32,
    y_dtype: op_contract.DType,
) DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (bm < MIN_GEMV_M or bm > MAX_COMPILED_BM) return error.InvalidShape;
    if (n_dim < MIN_GEMV_N or k_dim < MIN_GEMV_K or k_dim > MAX_GEMV_K or (k_dim % ALIGN_GEMV_K) != 0) {
        return error.InvalidShape;
    }
    if (y_dtype != .bfloat16 and y_dtype != .float32) return error.InvalidDType;
    if (y_dtype == .float32 or n_dim >= LARGE_N_FAST1_THRESHOLD) {
        if (!isServedLmHeadPair(bm, n_dim, k_dim, y_dtype)) return error.InvalidShape;
    } else if (n_dim > MAX_SERVED_NSG4_N) {
        return error.InvalidShape;
    }
    const sel = selectGemv(bm, n_dim, y_dtype);
    const fc = try buildGemvFnConstants(n_dim, k_dim);
    const pso = try cache.getOrCompileBundleFc(dev, sel.bundle, &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < SIMD_WIDTH * GEMV_NSG) {
        return error.OccupancyFloorFailed;
    }
    return pso;
}

fn encodeGemvImpl(
    comptime require_fc: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: GemvSpec,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(GemvArg) = .init(.{
        .x_in = spec.x_in.facts(),
        .w_q = spec.w_q.facts(),
        .w_s = spec.w_s.facts(),
        .y_out = spec.y_out.facts(),
    });
    const v = try op_contract.validate(&GEMV_CONTRACT, .metal, &facts, {});
    const sel = selectGemv(v.dims.m, v.dims.n, v.dims.y_dtype);
    const root = graphs.graph_nax_int8_gemv_i8_b256f_m1_bf16.single;
    const p: graphs.GemvParams = .{
        .m_dim = v.dims.m,
        .n_dim = v.dims.n,
        .k_dim = v.dims.k,
    };
    const grid: [3]u32 = .{ ceilDiv(v.dims.n, sel.bn), 1, 1 };
    const tg: [3]u32 = .{ SIMD_WIDTH, GEMV_NSG, 1 };

    const pso = if (comptime require_fc) blk: {
        const fc = try buildGemvFnConstants(v.dims.n, v.dims.k);
        const pso_fc = try fusion.params.requireAndBindSpecialized(root, dev, cache, enc, v.ticket(), sel.bundle, &fc, &p);
        break :blk pso_fc;
    } else blk: {
        const pso_rt = try cache.getOrCompileBundle(dev, sel.bundle);
        try enc.bindPipeline(v.ticket(), pso_rt);
        try enc.setValue(graphs.GemvParams, &p, comptime paramsSlot(root));
        break :blk pso_rt;
    };
    const metrics: PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = 0,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < SIMD_WIDTH * GEMV_NSG) return error.OccupancyFloorFailed;

    try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(spec.w_q, comptime bufSlot(root, "w_q"));
    try enc.setTensorReadOnly(spec.w_s, comptime bufSlot(root, "w_s"));
    try enc.setTensor(spec.y_out, comptime bufSlot(root, "y_out"));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = graphNameFromBundle(sel.bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

/// Encodes unspecialized runtime-Params `NaxInt8GemvCore` (for tests and callers without model-fixed prewarm).
pub fn encodeGemv(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: GemvSpec,
) DispatchError!DispatchResult {
    return encodeGemvImpl(false, dev, cache, enc, spec);
}

/// Fail-closed request-path dispatch for prewarmed `(n_dim, k_dim)`-specialized `NaxInt8GemvCore`.
/// Returns `Error.PipelineNotPrepared` if `prewarmGemvFc` was not called at model load; never falls back.
pub fn encodeGemvFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: GemvSpec,
) DispatchError!DispatchResult {
    return encodeGemvImpl(true, dev, cache, enc, spec);
}

// ---------------------------------------------------------------------------
// Inline-FWHT M=1 INT8 Decode GEMV (`nax_int8_gemv_inlrot_i8_b256f_fast1_m1_bf16`)
// ---------------------------------------------------------------------------

pub const GEMV_INLROT_FAST1_M1_BF16_BUNDLE: qs.KernelBundle =
    makeBundle("nax_int8_gemv_inlrot_i8_b256f_fast1_m1_bf16");

fn validateGemvInlineRotM1Dims(
    facts: *const op_contract.Facts(GemvArg),
    _: void,
) op_contract.Error!op_contract.Need(GemvArg, GemvDims) {
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const wf = facts.get(.w_q) orelse return error.InvalidShape;
    const sf = facts.get(.w_s) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n = try op_contract.checkedPosDimU32(wf.shape[0]);

    if (m != 1) return error.InvalidShape;
    if (yf.dtype != .bfloat16) return error.InvalidDType;
    if (n >= LARGE_N_FAST1_THRESHOLD) {
        if (!isServedLmHeadPair(1, n, k, .bfloat16)) return error.InvalidShape;
    } else {
        if (n < MIN_GEMV_N or n > MAX_SERVED_NSG4_N) return error.InvalidShape;
        if (k < MIN_GEMV_K or k > MAX_GEMV_K or (k % ALIGN_GEMV_K) != 0) return error.InvalidShape;
    }

    if (!op_contract.isByteOffsetAligned(xf, 16) or
        !op_contract.isByteOffsetAligned(wf, 16) or
        !op_contract.isByteOffsetAligned(sf, 4) or
        !op_contract.isByteOffsetAligned(yf, 2))
    {
        return error.InvalidShape;
    }

    const nb = k / ALIGN_GEMV_K;
    if (wf.shape[1] != xf.shape[1]) return error.InvalidShape;
    if (sf.shape[0] != nb or sf.shape[1] != wf.shape[0]) return error.InvalidShape;
    if (yf.shape[0] != xf.shape[0] or yf.shape[1] != wf.shape[0]) return error.InvalidShape;

    return .{
        .dims = .{ .m = m, .n = n, .k = k, .y_dtype = .bfloat16 },
        .elems = .init(.{
            .x_in = try op_contract.checkedMulU64(m, k),
            .w_q = try op_contract.checkedMulU64(n, k),
            .w_s = try op_contract.checkedMulU64(nb, n),
            .y_out = try op_contract.checkedMulU64(m, n),
        }),
    };
}

pub const GEMV_INLROT_M1_CONTRACT: op_contract.OpContract(GemvArg, Route, void, GemvDims) = .{
    .args = .init(.{
        .x_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_s = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{GEMV_INLROT_FAST1_M1_BF16_BUNDLE.fn_name_z},
    }),
    .dims = validateGemvInlineRotM1Dims,
};

pub fn buildGemvInlineRotM1FnConstants(n_dim: u32, k_dim: u32) qs.Error!qs.FnConstants {
    const root = graphs.graph_nax_int8_gemv_inlrot_i8_b256f_fast1_m1_bf16.single;
    comptime {
        if (fusion.params.hasFnConst(root, "m_dim")) {
            @compileError("Inline-FWHT NaxInt8GemvCore must never mark m_dim as a function constant");
        }
        if (fusion.params.fnConstSlot(root, "n_dim") != 0 or fusion.params.fnConstSlot(root, "k_dim") != 1) {
            @compileError("Inline-FWHT NaxInt8GemvCore fn_const_params slot mismatch");
        }
    }
    var fc: qs.FnConstants = .{};
    try fusion.params.putFnConst(root, "n_dim", &fc, n_dim);
    try fusion.params.putFnConst(root, "k_dim", &fc, k_dim);
    return fc;
}

/// Pre-compiles and caches `(n_dim, k_dim)`-specialized `nax_int8_gemv_inlrot_i8_b256f_fast1_m1_bf16`
/// so `encodeGemvInlineRotM1Fc` binds with zero request-time compilation.
pub fn prewarmGemvInlineRotM1Fc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    n_dim: u32,
    k_dim: u32,
) DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (n_dim < MIN_GEMV_N or n_dim > MAX_SERVED_NSG4_N or k_dim < MIN_GEMV_K or k_dim > MAX_GEMV_K or (k_dim % ALIGN_GEMV_K) != 0) {
        return error.InvalidShape;
    }
    const fc = try buildGemvInlineRotM1FnConstants(n_dim, k_dim);
    const pso = try cache.getOrCompileBundleFc(dev, GEMV_INLROT_FAST1_M1_BF16_BUNDLE, &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < SIMD_WIDTH * GEMV_NSG) {
        return error.OccupancyFloorFailed;
    }
    return pso;
}

/// Fail-closed prewarm check for `(n_dim, k_dim)`-specialized `nax_int8_gemv_inlrot_i8_b256f_fast1_m1_bf16`
/// without mutating an encoder (used by composite launchers to fail atomically before launch 1).
pub fn requirePreparedGemvInlineRotM1Fc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    n_dim: u32,
    k_dim: u32,
) DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const fc = try buildGemvInlineRotM1FnConstants(n_dim, k_dim);
    const pso = try cache.requireBundleFc(dev, GEMV_INLROT_FAST1_M1_BF16_BUNDLE, &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < SIMD_WIDTH * GEMV_NSG) {
        return error.OccupancyFloorFailed;
    }
    return pso;
}

fn encodeGemvInlineRotM1Impl(
    comptime require_fc: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: GemvSpec,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(GemvArg) = .init(.{
        .x_in = spec.x_in.facts(),
        .w_q = spec.w_q.facts(),
        .w_s = spec.w_s.facts(),
        .y_out = spec.y_out.facts(),
    });
    const v = try op_contract.validate(&GEMV_INLROT_M1_CONTRACT, .metal, &facts, {});
    const root = graphs.graph_nax_int8_gemv_inlrot_i8_b256f_fast1_m1_bf16.single;
    const p: graphs.GemvParams = .{
        .m_dim = v.dims.m,
        .n_dim = v.dims.n,
        .k_dim = v.dims.k,
    };
    const grid: [3]u32 = .{ ceilDiv(v.dims.n, GEMV_FAST1_BN), 1, 1 };
    const tg: [3]u32 = .{ SIMD_WIDTH, GEMV_NSG, 1 };

    const pso = if (comptime require_fc) blk: {
        const fc = try buildGemvInlineRotM1FnConstants(v.dims.n, v.dims.k);
        const pso_fc = try fusion.params.requireAndBindSpecialized(root, dev, cache, enc, v.ticket(), GEMV_INLROT_FAST1_M1_BF16_BUNDLE, &fc, &p);
        break :blk pso_fc;
    } else blk: {
        const pso_rt = try cache.getOrCompileBundle(dev, GEMV_INLROT_FAST1_M1_BF16_BUNDLE);
        try enc.bindPipeline(v.ticket(), pso_rt);
        try enc.setValue(graphs.GemvParams, &p, comptime paramsSlot(root));
        break :blk pso_rt;
    };
    const metrics: PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = 0,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < SIMD_WIDTH * GEMV_NSG) return error.OccupancyFloorFailed;

    try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(spec.w_q, comptime bufSlot(root, "w_q"));
    try enc.setTensorReadOnly(spec.w_s, comptime bufSlot(root, "w_s"));
    try enc.setTensor(spec.y_out, comptime bufSlot(root, "y_out"));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = graphNameFromBundle(GEMV_INLROT_FAST1_M1_BF16_BUNDLE), .grid = grid, .tg = tg, .metrics = metrics };
}

pub fn encodeGemvInlineRotM1(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: GemvSpec,
) DispatchError!DispatchResult {
    return encodeGemvInlineRotM1Impl(false, dev, cache, enc, spec);
}

pub fn encodeGemvInlineRotM1Fc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: GemvSpec,
) DispatchError!DispatchResult {
    return encodeGemvInlineRotM1Impl(true, dev, cache, enc, spec);
}

// ---------------------------------------------------------------------------
// 2D Trunk HINT4v2 / HINT5v2 / HINT6v2 Decode GEMV (`[N, K/16]` row-major `w_ms`)
// ---------------------------------------------------------------------------

pub const HintGemvSpec = struct {
    /// Trunk HINT v2 format (`.hint4v2_s16d16`, `.hint5v2_s16d16`, `.hint6v2_s16d16`; `.hint4l` refused).
    format: HintPromptFormat,
    /// Pre-rotated BF16 activations `[M, K]`, row-contiguous, 16-byte aligned.
    x_in: qs.Tensor,
    /// Packed `b256-plane` weights `[N, K * bits / 8]`, `uint8`, row-contiguous, 16-byte aligned.
    w_q: qs.Tensor,
    /// Row-major micro-scale selectors `[N, K / 16]`, `uint8`, row-contiguous, 16-byte aligned.
    w_ms: qs.Tensor,
    /// Per-256-block FP32 weight scales `[K / 256, N]`, row-contiguous, 4-byte aligned.
    w_s: qs.Tensor,
    /// BF16 or FP32 output `[M, N]`, row-contiguous, non-aliasing.
    y_out: qs.Tensor,
};

pub const HintGemvArg = enum(u8) { x_in, w_q, w_ms, w_s, y_out };

const HintGemvDims = struct {
    format: HintPromptFormat,
    m: u32,
    n: u32,
    k: u32,
    y_dtype: op_contract.DType,
};

fn validateHintGemvDimsImpl(
    comptime inline_rot_m1: bool,
    facts: *const op_contract.Facts(HintGemvArg),
    fmt: HintPromptFormat,
) op_contract.Error!op_contract.Need(HintGemvArg, HintGemvDims) {
    try hint_fmt.requireServedTrunkDecodeFormat(fmt);
    const hf = fmt.facts();

    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const wf = facts.get(.w_q) orelse return error.InvalidShape;
    const msf = facts.get(.w_ms) orelse return error.InvalidShape;
    const sf = facts.get(.w_s) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n = try op_contract.checkedPosDimU32(wf.shape[0]);

    if (comptime inline_rot_m1) {
        if (m != 1) return error.InvalidShape;
        if (yf.dtype != .bfloat16) return error.InvalidDType;
        // No inline-rotation LM head is served; fail closed for N > MAX_SERVED_NSG4_N.
        if (n < MIN_GEMV_N or n > MAX_SERVED_NSG4_N) return error.InvalidShape;
        if (k < MIN_GEMV_K or k > MAX_GEMV_K or (k % ALIGN_GEMV_K) != 0) return error.InvalidShape;
    } else {
        if (m < MIN_GEMV_M or m > MAX_COMPILED_BM) return error.InvalidShape;
        if (yf.dtype == .float32 or n >= LARGE_N_FAST1_THRESHOLD) {
            if (!isServedLmHeadPair(m, n, k, yf.dtype)) return error.InvalidShape;
        } else {
            if (n < MIN_GEMV_N or n > MAX_SERVED_NSG4_N) return error.InvalidShape;
            if (k < MIN_GEMV_K or k > MAX_GEMV_K or (k % ALIGN_GEMV_K) != 0) return error.InvalidShape;
        }
    }

    const y_align: usize = if (yf.dtype == .float32) 4 else 2;
    if (!op_contract.isByteOffsetAligned(xf, 16) or
        !op_contract.isByteOffsetAligned(wf, hf.w_align_bytes) or
        !op_contract.isByteOffsetAligned(msf, hf.ms_align_bytes) or
        !op_contract.isByteOffsetAligned(sf, 4) or
        !op_contract.isByteOffsetAligned(yf, y_align))
    {
        return error.InvalidShape;
    }

    const nb = k / ALIGN_GEMV_K;
    const w_row_bytes = fmt.weightBytesPerRow(k);
    const ms_cols = fmt.msLastDim(k);
    if (wf.shape[1] != @as(i32, @intCast(w_row_bytes))) return error.InvalidShape;
    if (msf.shape[0] != @as(i32, @intCast(n)) or msf.shape[1] != @as(i32, @intCast(ms_cols))) return error.InvalidShape;
    if (sf.shape[0] != @as(i32, @intCast(nb)) or sf.shape[1] != @as(i32, @intCast(n))) return error.InvalidShape;
    if (yf.shape[0] != xf.shape[0] or yf.shape[1] != @as(i32, @intCast(n))) return error.InvalidShape;

    return .{
        .dims = .{ .format = fmt, .m = m, .n = n, .k = k, .y_dtype = yf.dtype },
        .elems = .init(.{
            .x_in = try op_contract.checkedMulU64(m, k),
            .w_q = try op_contract.checkedMulU64(n, w_row_bytes),
            .w_ms = try op_contract.checkedMulU64(n, ms_cols),
            .w_s = try op_contract.checkedMulU64(nb, n),
            .y_out = try op_contract.checkedMulU64(m, n),
        }),
    };
}

fn validateHintGemvDims(
    facts: *const op_contract.Facts(HintGemvArg),
    fmt: HintPromptFormat,
) op_contract.Error!op_contract.Need(HintGemvArg, HintGemvDims) {
    return validateHintGemvDimsImpl(false, facts, fmt);
}

fn validateHintGemvInlineRotM1Dims(
    facts: *const op_contract.Facts(HintGemvArg),
    fmt: HintPromptFormat,
) op_contract.Error!op_contract.Need(HintGemvArg, HintGemvDims) {
    return validateHintGemvDimsImpl(true, facts, fmt);
}

const SERVED_TRUNK_GEMV_FORMATS = [_]HintPromptFormat{
    .hint4v2_s16d16,
    .hint5v2_s16d16,
    .hint6v2_s16d16,
};

const HINTV2_GEMV_WIDTH_PREFIXES: [SERVED_TRUNK_GEMV_FORMATS.len][]const u8 = blk: {
    var out: [SERVED_TRUNK_GEMV_FORMATS.len][]const u8 = undefined;
    for (SERVED_TRUNK_GEMV_FORMATS, 0..) |fmt, idx| {
        out[idx] = "nax_int8_gemv_" ++ fmt.facts().trunk_kernel_tag.? ++ "_b256f_";
    }
    break :blk out;
};

fn hintGemvWidthIdx(fmt: HintPromptFormat) ?usize {
    for (SERVED_TRUNK_GEMV_FORMATS, 0..) |f, idx| {
        if (f == fmt) return idx;
    }
    return null;
}

const TOTAL_HINTV2_GEMV_KERNELS: usize = 3 * TOTAL_GEMV_KERNELS;

const HINTV2_GEMV_METAL_KERNELS: [TOTAL_HINTV2_GEMV_KERNELS][:0]const u8 = blk: {
    @setEvalBranchQuota(500_000);
    var fns: [TOTAL_HINTV2_GEMV_KERNELS][:0]const u8 = undefined;
    var i: usize = 0;
    for (HINTV2_GEMV_WIDTH_PREFIXES) |pfx| {
        for (graphs.GRAPHS) |entry| {
            if (entry.gemv_tile == null) continue;
            const rid = entry.graph.single.id();
            if (!std.mem.startsWith(u8, rid, pfx)) continue;
            fns[i] = @field(fusion_gen, rid ++ "_metal_fn");
            i += 1;
        }
    }
    if (i != TOTAL_HINTV2_GEMV_KERNELS) @compileError("HINTV2_GEMV_METAL_KERNELS count mismatch");
    break :blk fns;
};

const HintGemvWidthBundles = struct {
    nsg4_bf16: [MAX_COMPILED_BM]qs.KernelBundle,
    fast1_bf16: [FAST1_MAX_BM]?qs.KernelBundle,
    fast1_f32: [FAST1_MAX_BM]qs.KernelBundle,
    nsg4_f32: [MAX_COMPILED_F32_BM - FAST1_MAX_BM]qs.KernelBundle,
};

const HINTV2_GEMV_BUNDLES: [3]HintGemvWidthBundles = blk: {
    @setEvalBranchQuota(500_000);
    var widths: [3]HintGemvWidthBundles = undefined;
    for (HINTV2_GEMV_WIDTH_PREFIXES, 0..) |pfx, wi| {
        var wb: HintGemvWidthBundles = .{
            .nsg4_bf16 = undefined,
            .fast1_bf16 = @splat(null),
            .fast1_f32 = undefined,
            .nsg4_f32 = undefined,
        };
        var fast1_bf16_cnt: usize = 0;
        for (graphs.GRAPHS) |entry| {
            const tile = entry.gemv_tile orelse continue;
            const rid = entry.graph.single.id();
            if (!std.mem.startsWith(u8, rid, pfx)) continue;
            const b = makeBundle(rid);
            if (tile.rpt == 1 and !tile.out_f32) {
                wb.nsg4_bf16[tile.bm - 1] = b;
            } else if (tile.rpt == 2 and !tile.out_f32) {
                wb.fast1_bf16[tile.bm - 1] = b;
                fast1_bf16_cnt += 1;
            } else if (tile.rpt == 2 and tile.out_f32) {
                wb.fast1_f32[tile.bm - 1] = b;
            } else if (tile.rpt == 1 and tile.out_f32) {
                wb.nsg4_f32[tile.bm - FAST1_MAX_BM - 1] = b;
            }
        }
        if (fast1_bf16_cnt != FAST1_BF16_BMS.len) @compileError("HINTV2_GEMV_BUNDLES fast1_bf16 count mismatch");
        widths[wi] = wb;
    }
    break :blk widths;
};

const HINTV2_GEMV_INLROT_M1_BF16_BUNDLES: [SERVED_TRUNK_GEMV_FORMATS.len]qs.KernelBundle = .{
    makeBundle("nax_int8_gemv_inlrot_hint4v2_b256f_fast1_m1_bf16"),
    makeBundle("nax_int8_gemv_inlrot_hint5v2_b256f_fast1_m1_bf16"),
    makeBundle("nax_int8_gemv_inlrot_hint6v2_b256f_fast1_m1_bf16"),
};

const HINTV2_GEMV_INLROT_M1_METAL_KERNELS: [SERVED_TRUNK_GEMV_FORMATS.len][:0]const u8 = .{
    HINTV2_GEMV_INLROT_M1_BF16_BUNDLES[0].fn_name_z,
    HINTV2_GEMV_INLROT_M1_BF16_BUNDLES[1].fn_name_z,
    HINTV2_GEMV_INLROT_M1_BF16_BUNDLES[2].fn_name_z,
};

/// All 75 served 2D trunk `HINT4v2`/`HINT5v2`/`HINT6v2` `NaxInt8GemvCore` bundles for AOT capture
/// (72 standard + 3 `M = 1` inline-FWHT `fast1` BF16).
pub fn allServedHintGemvBundles() []const qs.KernelBundle {
    const S = struct {
        const list: [TOTAL_HINTV2_GEMV_KERNELS + HINTV2_GEMV_INLROT_M1_BF16_BUNDLES.len]qs.KernelBundle = blk: {
            var out: [TOTAL_HINTV2_GEMV_KERNELS + HINTV2_GEMV_INLROT_M1_BF16_BUNDLES.len]qs.KernelBundle = undefined;
            var idx: usize = 0;
            for (HINTV2_GEMV_BUNDLES) |wb| {
                for (wb.nsg4_bf16) |b| {
                    out[idx] = b;
                    idx += 1;
                }
                for (wb.fast1_bf16) |mb| {
                    if (mb) |b| {
                        out[idx] = b;
                        idx += 1;
                    }
                }
                for (wb.fast1_f32) |b| {
                    out[idx] = b;
                    idx += 1;
                }
                for (wb.nsg4_f32) |b| {
                    out[idx] = b;
                    idx += 1;
                }
            }
            for (HINTV2_GEMV_INLROT_M1_BF16_BUNDLES) |b| {
                out[idx] = b;
                idx += 1;
            }
            if (idx != TOTAL_HINTV2_GEMV_KERNELS + HINTV2_GEMV_INLROT_M1_BF16_BUNDLES.len) @compileError("allServedHintGemvBundles count mismatch");
            break :blk out;
        };
    };
    return &S.list;
}

pub const HINT_GEMV_CONTRACT: op_contract.OpContract(HintGemvArg, Route, HintPromptFormat, HintGemvDims) = .{
    .args = .init(.{
        .x_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.uint8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_ms = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.uint8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_s = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = DT_BF16_OR_F32, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &HINTV2_GEMV_METAL_KERNELS,
    }),
    .dims = validateHintGemvDims,
};

fn selectHintGemv(fmt: HintPromptFormat, bm: u32, n: u32, y_dtype: op_contract.DType) SelectedGemv {
    const wi = hintGemvWidthIdx(fmt).?;
    const wb = &HINTV2_GEMV_BUNDLES[wi];
    std.debug.assert(bm >= MIN_GEMV_M and bm <= MAX_COMPILED_BM);
    if (y_dtype == .float32) {
        std.debug.assert(bm <= MAX_COMPILED_F32_BM);
        if (bm <= FAST1_MAX_BM) {
            return .{ .bundle = wb.fast1_f32[bm - 1], .bn = GEMV_FAST1_BN };
        }
        return .{ .bundle = wb.nsg4_f32[bm - FAST1_MAX_BM - 1], .bn = GEMV_BN };
    }
    if (n >= LARGE_N_FAST1_THRESHOLD) {
        std.debug.assert(bm <= MAX_COMPILED_F32_BM);
        if (bm <= FAST1_MAX_BM) {
            return .{ .bundle = wb.fast1_bf16[bm - 1].?, .bn = GEMV_FAST1_BN };
        }
        return .{ .bundle = wb.nsg4_bf16[bm - 1], .bn = GEMV_BN };
    }
    return .{ .bundle = wb.nsg4_bf16[bm - 1], .bn = GEMV_BN };
}

pub fn buildHintGemvFnConstants(n_dim: u32, k_dim: u32) qs.Error!qs.FnConstants {
    const root = graphs.graph_nax_int8_gemv_hint4v2_b256f_m1_bf16.single;
    comptime {
        @setEvalBranchQuota(500_000);
        if (fusion.params.hasFnConst(root, "m_dim")) {
            @compileError("HINTv2 NaxInt8GemvCore must never mark m_dim as a function constant");
        }
        const n_slot = fusion.params.fnConstSlot(root, "n_dim");
        const k_slot = fusion.params.fnConstSlot(root, "k_dim");
        for (HINTV2_GEMV_WIDTH_PREFIXES) |pfx| {
            for (graphs.GRAPHS) |entry| {
                const r = entry.graph.single;
                if (r != .gemv) continue;
                if (!std.mem.startsWith(u8, r.id(), pfx)) continue;
                if (fusion.params.fnConstSlot(r, "n_dim") != n_slot or fusion.params.fnConstSlot(r, "k_dim") != k_slot) {
                    @compileError("HINTv2 NaxInt8GemvCore fn_const_params slot mismatch on " ++ r.id());
                }
            }
        }
    }
    var fc: qs.FnConstants = .{};
    try fusion.params.putFnConst(root, "n_dim", &fc, n_dim);
    try fusion.params.putFnConst(root, "k_dim", &fc, k_dim);
    return fc;
}

pub fn prewarmHintGemvFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    fmt: HintPromptFormat,
    bm: u32,
    n_dim: u32,
    k_dim: u32,
    y_dtype: op_contract.DType,
) DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    try hint_fmt.requireServedTrunkDecodeFormat(fmt);
    if (bm < MIN_GEMV_M or bm > MAX_COMPILED_BM) return error.InvalidShape;
    if (n_dim < MIN_GEMV_N or k_dim < MIN_GEMV_K or k_dim > MAX_GEMV_K or (k_dim % ALIGN_GEMV_K) != 0) {
        return error.InvalidShape;
    }
    if (y_dtype != .bfloat16 and y_dtype != .float32) return error.InvalidDType;
    if (y_dtype == .float32 or n_dim >= LARGE_N_FAST1_THRESHOLD) {
        if (!isServedLmHeadPair(bm, n_dim, k_dim, y_dtype)) return error.InvalidShape;
    } else if (n_dim > MAX_SERVED_NSG4_N) {
        return error.InvalidShape;
    }
    const sel = selectHintGemv(fmt, bm, n_dim, y_dtype);
    const fc = try buildHintGemvFnConstants(n_dim, k_dim);
    const pso = try cache.getOrCompileBundleFc(dev, sel.bundle, &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < SIMD_WIDTH * GEMV_NSG) {
        return error.OccupancyFloorFailed;
    }
    return pso;
}

pub fn hintGemvInlineRotM1Bundle(fmt: HintPromptFormat) ?qs.KernelBundle {
    const wi = hintGemvWidthIdx(fmt) orelse return null;
    return HINTV2_GEMV_INLROT_M1_BF16_BUNDLES[wi];
}

fn encodeHintGemvCore(
    comptime inline_rot_m1: bool,
    comptime require_fc: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: HintGemvSpec,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(HintGemvArg) = .init(.{
        .x_in = spec.x_in.facts(),
        .w_q = spec.w_q.facts(),
        .w_ms = spec.w_ms.facts(),
        .w_s = spec.w_s.facts(),
        .y_out = spec.y_out.facts(),
    });
    const contract = if (comptime inline_rot_m1) &HINT_GEMV_INLROT_M1_CONTRACT else &HINT_GEMV_CONTRACT;
    const v = try op_contract.validate(contract, .metal, &facts, spec.format);
    const sel: SelectedGemv = if (comptime inline_rot_m1)
        .{ .bundle = HINTV2_GEMV_INLROT_M1_BF16_BUNDLES[hintGemvWidthIdx(v.dims.format).?], .bn = GEMV_FAST1_BN }
    else
        selectHintGemv(v.dims.format, v.dims.m, v.dims.n, v.dims.y_dtype);
    const root = if (comptime inline_rot_m1)
        graphs.graph_nax_int8_gemv_inlrot_hint4v2_b256f_fast1_m1_bf16.single
    else
        graphs.graph_nax_int8_gemv_hint4v2_b256f_m1_bf16.single;
    const p: graphs.GemvParams = .{
        .m_dim = v.dims.m,
        .n_dim = v.dims.n,
        .k_dim = v.dims.k,
    };
    const grid: [3]u32 = .{ ceilDiv(v.dims.n, sel.bn), 1, 1 };
    const tg: [3]u32 = .{ SIMD_WIDTH, GEMV_NSG, 1 };

    const pso = if (comptime require_fc) blk: {
        const fc = if (comptime inline_rot_m1)
            try buildHintGemvInlineRotM1FnConstants(v.dims.n, v.dims.k)
        else
            try buildHintGemvFnConstants(v.dims.n, v.dims.k);
        const pso_fc = try fusion.params.requireAndBindSpecialized(root, dev, cache, enc, v.ticket(), sel.bundle, &fc, &p);
        break :blk pso_fc;
    } else blk: {
        const pso_rt = try cache.getOrCompileBundle(dev, sel.bundle);
        try enc.bindPipeline(v.ticket(), pso_rt);
        try enc.setValue(graphs.GemvParams, &p, comptime paramsSlot(root));
        break :blk pso_rt;
    };
    const metrics: PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = 0,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < SIMD_WIDTH * GEMV_NSG) return error.OccupancyFloorFailed;

    try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(spec.w_q, comptime bufSlot(root, "w_q"));
    try enc.setTensorReadOnly(spec.w_ms, comptime bufSlot(root, "w_ms"));
    try enc.setTensorReadOnly(spec.w_s, comptime bufSlot(root, "w_s"));
    try enc.setTensor(spec.y_out, comptime bufSlot(root, "y_out"));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = graphNameFromBundle(sel.bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

pub fn encodeHintGemv(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: HintGemvSpec,
) DispatchError!DispatchResult {
    return encodeHintGemvCore(false, false, dev, cache, enc, spec);
}

pub fn encodeHintGemvFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: HintGemvSpec,
) DispatchError!DispatchResult {
    return encodeHintGemvCore(false, true, dev, cache, enc, spec);
}

// ---------------------------------------------------------------------------
// Inline-FWHT M=1 2D Trunk HINT4v2 / HINT5v2 / HINT6v2 Decode GEMV
// (`nax_int8_gemv_inlrot_hint{4,5,6}v2_b256f_fast1_m1_bf16`, `BN=16`, `RPT=2`)
// ---------------------------------------------------------------------------

pub const HINT_GEMV_INLROT_M1_CONTRACT: op_contract.OpContract(HintGemvArg, Route, HintPromptFormat, HintGemvDims) = .{
    .args = .init(.{
        .x_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.uint8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_ms = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.uint8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_s = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &HINTV2_GEMV_INLROT_M1_METAL_KERNELS,
    }),
    .dims = validateHintGemvInlineRotM1Dims,
};

pub fn buildHintGemvInlineRotM1FnConstants(n_dim: u32, k_dim: u32) qs.Error!qs.FnConstants {
    const root = graphs.graph_nax_int8_gemv_inlrot_hint4v2_b256f_fast1_m1_bf16.single;
    comptime {
        if (fusion.params.hasFnConst(root, "m_dim")) {
            @compileError("Inline-FWHT HINTv2 NaxInt8GemvCore must never mark m_dim as a function constant");
        }
        const n_slot = fusion.params.fnConstSlot(root, "n_dim");
        const k_slot = fusion.params.fnConstSlot(root, "k_dim");
        if (n_slot != 0 or k_slot != 1) {
            @compileError("Inline-FWHT HINTv2 NaxInt8GemvCore fn_const_params slot mismatch");
        }
        const inlrot_roots = [_]@TypeOf(root){
            graphs.graph_nax_int8_gemv_inlrot_hint4v2_b256f_fast1_m1_bf16.single,
            graphs.graph_nax_int8_gemv_inlrot_hint5v2_b256f_fast1_m1_bf16.single,
            graphs.graph_nax_int8_gemv_inlrot_hint6v2_b256f_fast1_m1_bf16.single,
        };
        for (inlrot_roots) |r| {
            if (bufSlot(r, "x_in") != bufSlot(root, "x_in") or
                bufSlot(r, "w_q") != bufSlot(root, "w_q") or
                bufSlot(r, "w_ms") != bufSlot(root, "w_ms") or
                bufSlot(r, "w_s") != bufSlot(root, "w_s") or
                bufSlot(r, "y_out") != bufSlot(root, "y_out") or
                paramsSlot(r) != paramsSlot(root) or
                fusion.params.fnConstSlot(r, "n_dim") != n_slot or
                fusion.params.fnConstSlot(r, "k_dim") != k_slot)
            {
                @compileError("Inline-FWHT HINTv2 NaxInt8GemvCore ABI slot mismatch on " ++ r.id());
            }
        }
    }
    var fc: qs.FnConstants = .{};
    try fusion.params.putFnConst(root, "n_dim", &fc, n_dim);
    try fusion.params.putFnConst(root, "k_dim", &fc, k_dim);
    return fc;
}

/// Pre-compiles and caches `(n_dim, k_dim)`-specialized `nax_int8_gemv_inlrot_hint{4,5,6}v2_b256f_fast1_m1_bf16`
/// so `encodeHintGemvInlineRotM1Fc` binds with zero request-time compilation.
pub fn prewarmHintGemvInlineRotM1Fc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    fmt: HintPromptFormat,
    n_dim: u32,
    k_dim: u32,
) DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    try hint_fmt.requireServedTrunkDecodeFormat(fmt);
    if (n_dim < MIN_GEMV_N or n_dim > MAX_SERVED_NSG4_N or k_dim < MIN_GEMV_K or k_dim > MAX_GEMV_K or (k_dim % ALIGN_GEMV_K) != 0) {
        return error.InvalidShape;
    }
    const bundle = hintGemvInlineRotM1Bundle(fmt) orelse return error.InvalidDType;
    const fc = try buildHintGemvInlineRotM1FnConstants(n_dim, k_dim);
    const pso = try cache.getOrCompileBundleFc(dev, bundle, &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < SIMD_WIDTH * GEMV_NSG) {
        return error.OccupancyFloorFailed;
    }
    return pso;
}

/// Fail-closed pre-flight check for `(n_dim, k_dim)`-specialized `nax_int8_gemv_inlrot_hint{4,5,6}v2_b256f_fast1_m1_bf16`
/// without mutating an encoder (used by composite launchers to fail atomically before launch 1).
pub fn requirePreparedHintGemvInlineRotM1Fc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    fmt: HintPromptFormat,
    n_dim: u32,
    k_dim: u32,
) DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    try hint_fmt.requireServedTrunkDecodeFormat(fmt);
    const bundle = hintGemvInlineRotM1Bundle(fmt) orelse return error.InvalidDType;
    const fc = try buildHintGemvInlineRotM1FnConstants(n_dim, k_dim);
    const pso = try cache.requireBundleFc(dev, bundle, &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < SIMD_WIDTH * GEMV_NSG) {
        return error.OccupancyFloorFailed;
    }
    return pso;
}

pub fn encodeHintGemvInlineRotM1(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: HintGemvSpec,
) DispatchError!DispatchResult {
    return encodeHintGemvCore(true, false, dev, cache, enc, spec);
}

pub fn encodeHintGemvInlineRotM1Fc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: HintGemvSpec,
) DispatchError!DispatchResult {
    return encodeHintGemvCore(true, true, dev, cache, enc, spec);
}

pub fn makeFakeFacts(shape: []const usize, dtype: op_contract.DType, buf_id: usize) op_contract.ArgFacts {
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
        .byte_offset = 0,
    };
}

test "nax_int8/dispatch: comptime ABI slots and fail-closed single-owner domain bounds" {
    // All compiled BM/RPT/dtype INT8 B256F GEMV graphs share the exact same buffer & params ABI layout.
    @setEvalBranchQuota(500_000);
    inline for (graphs.GRAPHS) |entry| {
        const root = entry.graph.single;
        if (root != .gemv) continue;
        if (comptime !std.mem.startsWith(u8, root.id(), "nax_int8_gemv_i8_b256f_")) continue;
        try std.testing.expectEqual(@as(u32, 0), comptime bufSlot(root, "x_in"));
        try std.testing.expectEqual(@as(u32, 1), comptime bufSlot(root, "w_q"));
        try std.testing.expectEqual(@as(u32, 2), comptime bufSlot(root, "w_s"));
        try std.testing.expectEqual(@as(u32, 3), comptime bufSlot(root, "y_out"));
        try std.testing.expectEqual(@as(u32, 4), comptime paramsSlot(root));
        try std.testing.expect(!comptime fusion.params.hasFnConst(root, "m_dim"));
        try std.testing.expectEqual(@as(u16, 0), comptime fusion.params.fnConstSlot(root, "n_dim"));
        try std.testing.expectEqual(@as(u16, 1), comptime fusion.params.fnConstSlot(root, "k_dim"));
    }

    // Valid single-owner boundary shapes:
    // (a) small/medium-N BF16 (`MIN_GEMV_N..MAX_SERVED_NSG4_N`, `MIN_GEMV_K..MAX_GEMV_K`)
    for ([_]usize{ MIN_GEMV_M, FAST1_MAX_BM, FAST1_MAX_BM + 1, MAX_COMPILED_BM }) |m| {
        for ([_]usize{ MIN_GEMV_N, MAX_SERVED_NSG4_N }) |n| {
            for ([_]usize{ MIN_GEMV_K, MAX_GEMV_K }) |k| {
                const facts: op_contract.Facts(GemvArg) = .init(.{
                    .x_in = makeFakeFacts(&.{ m, k }, .bfloat16, 1),
                    .w_q = makeFakeFacts(&.{ n, k }, .int8, 2),
                    .w_s = makeFakeFacts(&.{ k / ALIGN_GEMV_K, n }, .float32, 3),
                    .y_out = makeFakeFacts(&.{ m, n }, .bfloat16, 4),
                });
                const v = try op_contract.validate(&GEMV_CONTRACT, .metal, &facts, {});
                try std.testing.expectEqual(@as(u32, @intCast(m)), v.dims.m);
                try std.testing.expectEqual(@as(u32, @intCast(n)), v.dims.n);
                try std.testing.expectEqual(@as(u32, @intCast(k)), v.dims.k);
                try std.testing.expectEqual(op_contract.DType.bfloat16, v.dims.y_dtype);
            }
        }
    }
    // (b) exact 14 served LM-head pairs: (M in {1, 4..8}, bf16) and (M=1..8, f32); unserved (M in {2, 3, 9..12}, bf16) & (M=9..12, f32) MUST fail closed
    for (LM_HEAD_SHAPES) |sh| {
        for ([_]usize{ 1, 4, 5, 6, 7, 8 }) |m| {
            const facts: op_contract.Facts(GemvArg) = .init(.{
                .x_in = makeFakeFacts(&.{ m, sh.k }, .bfloat16, 1),
                .w_q = makeFakeFacts(&.{ sh.n, sh.k }, .int8, 2),
                .w_s = makeFakeFacts(&.{ sh.k / ALIGN_GEMV_K, sh.n }, .float32, 3),
                .y_out = makeFakeFacts(&.{ m, sh.n }, .bfloat16, 4),
            });
            const v = try op_contract.validate(&GEMV_CONTRACT, .metal, &facts, {});
            try std.testing.expectEqual(@as(u32, @intCast(m)), v.dims.m);
            try std.testing.expectEqual(sh.n, v.dims.n);
            try std.testing.expectEqual(sh.k, v.dims.k);
            try std.testing.expectEqual(op_contract.DType.bfloat16, v.dims.y_dtype);
        }
        for ([_]usize{ 2, 3, 9, 10, 11, 12 }) |m| {
            try std.testing.expect(!isServedLmHeadPair(@intCast(m), sh.n, sh.k, .bfloat16));
            const bad_bf16: op_contract.Facts(GemvArg) = .init(.{
                .x_in = makeFakeFacts(&.{ m, sh.k }, .bfloat16, 1),
                .w_q = makeFakeFacts(&.{ sh.n, sh.k }, .int8, 2),
                .w_s = makeFakeFacts(&.{ sh.k / ALIGN_GEMV_K, sh.n }, .float32, 3),
                .y_out = makeFakeFacts(&.{ m, sh.n }, .bfloat16, 4),
            });
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&GEMV_CONTRACT, .metal, &bad_bf16, {}));
        }
        for (MIN_GEMV_M..MAX_COMPILED_F32_BM + 1) |m| {
            const facts: op_contract.Facts(GemvArg) = .init(.{
                .x_in = makeFakeFacts(&.{ m, sh.k }, .bfloat16, 1),
                .w_q = makeFakeFacts(&.{ sh.n, sh.k }, .int8, 2),
                .w_s = makeFakeFacts(&.{ sh.k / ALIGN_GEMV_K, sh.n }, .float32, 3),
                .y_out = makeFakeFacts(&.{ m, sh.n }, .float32, 4),
            });
            const v = try op_contract.validate(&GEMV_CONTRACT, .metal, &facts, {});
            try std.testing.expectEqual(@as(u32, @intCast(m)), v.dims.m);
            try std.testing.expectEqual(sh.n, v.dims.n);
            try std.testing.expectEqual(sh.k, v.dims.k);
            try std.testing.expectEqual(op_contract.DType.float32, v.dims.y_dtype);
        }
        for (MAX_COMPILED_F32_BM + 1..MAX_COMPILED_BM + 1) |m| {
            const bad_f32: op_contract.Facts(GemvArg) = .init(.{
                .x_in = makeFakeFacts(&.{ m, sh.k }, .bfloat16, 1),
                .w_q = makeFakeFacts(&.{ sh.n, sh.k }, .int8, 2),
                .w_s = makeFakeFacts(&.{ sh.k / ALIGN_GEMV_K, sh.n }, .float32, 3),
                .y_out = makeFakeFacts(&.{ m, sh.n }, .float32, 4),
            });
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&GEMV_CONTRACT, .metal, &bad_f32, {}));
        }
    }

    // Fail-closed: misaligned 16-byte `x_in` / `w_q` byte_offset MUST be refused.
    {
        var bad_x = makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 1);
        bad_x.byte_offset = 2;
        const facts: op_contract.Facts(GemvArg) = .init(.{
            .x_in = bad_x,
            .w_q = makeFakeFacts(&.{ 2048, 2048 }, .int8, 2),
            .w_s = makeFakeFacts(&.{ 8, 2048 }, .float32, 3),
            .y_out = makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 4),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GEMV_CONTRACT, .metal, &facts, {}));
    }
    {
        var bad_w = makeFakeFacts(&.{ 2048, 2048 }, .int8, 2);
        bad_w.byte_offset = 4;
        const facts: op_contract.Facts(GemvArg) = .init(.{
            .x_in = makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 1),
            .w_q = bad_w,
            .w_s = makeFakeFacts(&.{ 8, 2048 }, .float32, 3),
            .y_out = makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 4),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GEMV_CONTRACT, .metal, &facts, {}));
    }

    // Kernel selection sanity (fast1 BN=16 for large-N M in {1, 4, 5, 6} bf16 & M=1..6 f32; nsg4 BN=8 for large-N M=7..8 or small-N bf16).
    const lm0 = LM_HEAD_SHAPES[0];
    try std.testing.expectEqualStrings("nax_int8_gemv_i8_b256f_m1_bf16", graphNameFromBundle(selectGemv(1, 2048, .bfloat16).bundle));
    try std.testing.expectEqual(@as(u32, GEMV_BN), selectGemv(1, 2048, .bfloat16).bn);
    const expected_fast1_bf16 = [_]struct { m: u32, name: []const u8 }{
        .{ .m = 1, .name = "nax_int8_gemv_i8_b256f_fast1_m1_bf16" },
        .{ .m = 4, .name = "nax_int8_gemv_i8_b256f_fast1_m4_bf16" },
        .{ .m = 5, .name = "nax_int8_gemv_i8_b256f_fast1_m5_bf16" },
        .{ .m = 6, .name = "nax_int8_gemv_i8_b256f_fast1_m6_bf16" },
    };
    for (expected_fast1_bf16) |exp| {
        const sel = selectGemv(exp.m, lm0.n, .bfloat16);
        try std.testing.expectEqualStrings(exp.name, graphNameFromBundle(sel.bundle));
        try std.testing.expectEqual(@as(u32, GEMV_FAST1_BN), sel.bn);
    }
    try std.testing.expectEqualStrings("nax_int8_gemv_i8_b256f_m7_bf16", graphNameFromBundle(selectGemv(7, lm0.n, .bfloat16).bundle));
    try std.testing.expectEqual(@as(u32, GEMV_BN), selectGemv(7, lm0.n, .bfloat16).bn);
    try std.testing.expectEqualStrings("nax_int8_gemv_i8_b256f_m8_bf16", graphNameFromBundle(selectGemv(8, lm0.n, .bfloat16).bundle));
    try std.testing.expectEqual(@as(u32, GEMV_BN), selectGemv(8, lm0.n, .bfloat16).bn);
    try std.testing.expectEqualStrings("nax_int8_gemv_i8_b256f_fast1_m6_f32", graphNameFromBundle(selectGemv(6, lm0.n, .float32).bundle));
    try std.testing.expectEqual(@as(u32, GEMV_FAST1_BN), selectGemv(6, lm0.n, .float32).bn);
    try std.testing.expectEqualStrings("nax_int8_gemv_i8_b256f_m7_f32", graphNameFromBundle(selectGemv(7, lm0.n, .float32).bundle));
    try std.testing.expectEqual(@as(u32, GEMV_BN), selectGemv(7, lm0.n, .float32).bn);

    // Boundary refusal at BM=2, 3, 9 large-N BF16 (`isServedLmHeadPair` + `GEMV_CONTRACT`).
    for ([_]u32{ 2, 3, MAX_COMPILED_F32_BM + 1 }) |bad_m| {
        try std.testing.expect(!isServedLmHeadPair(bad_m, lm0.n, lm0.k, .bfloat16));
        const bad_bf16: op_contract.Facts(GemvArg) = .init(.{
            .x_in = makeFakeFacts(&.{ bad_m, lm0.k }, .bfloat16, 1),
            .w_q = makeFakeFacts(&.{ lm0.n, lm0.k }, .int8, 2),
            .w_s = makeFakeFacts(&.{ lm0.k / ALIGN_GEMV_K, lm0.n }, .float32, 3),
            .y_out = makeFakeFacts(&.{ bad_m, lm0.n }, .bfloat16, 4),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GEMV_CONTRACT, .metal, &bad_bf16, {}));
    }

    // AOT served bundle list covers all 24 GEMV graphs + 1 inline-FWHT M=1 fast1 BF16 graph.
    const served = allServedBundles();
    try std.testing.expectEqual(TOTAL_GEMV_KERNELS + 1, served.len);
    {
        var found_inlrot = false;
        for (served) |b| {
            if (std.mem.eql(u8, graphNameFromBundle(b), "nax_int8_gemv_inlrot_i8_b256f_fast1_m1_bf16")) {
                found_inlrot = true;
                break;
            }
        }
        try std.testing.expect(found_inlrot);
    }
    for (expected_fast1_bf16) |exp| {
        var found = false;
        for (served) |b| {
            if (std.mem.eql(u8, graphNameFromBundle(b), exp.name)) {
                found = true;
                break;
            }
        }
        try std.testing.expect(found);
    }
    for ([_][]const u8{
        "nax_int8_gemv_i8_b256f_fast1_m2_bf16",
        "nax_int8_gemv_i8_b256f_fast1_m3_bf16",
    }) |excluded_name| {
        for (served) |b| {
            try std.testing.expect(!std.mem.eql(u8, graphNameFromBundle(b), excluded_name));
        }
    }

    // Boundary refusals derived from single-owner constants: M, N, K, and unserved LM-head shapes.
    for ([_]usize{ MIN_GEMV_M - 1, MAX_COMPILED_BM + 1 }) |bad_m| {
        const facts: op_contract.Facts(GemvArg) = .init(.{
            .x_in = makeFakeFacts(&.{ bad_m, MIN_GEMV_K }, .bfloat16, 1),
            .w_q = makeFakeFacts(&.{ 64, MIN_GEMV_K }, .int8, 2),
            .w_s = makeFakeFacts(&.{ 1, 64 }, .float32, 3),
            .y_out = makeFakeFacts(&.{ bad_m, 64 }, .bfloat16, 4),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GEMV_CONTRACT, .metal, &facts, {}));
    }

    for ([_]usize{ MIN_GEMV_N - 1, LARGE_N_FAST1_THRESHOLD, lm0.n + 1 }) |bad_n| {
        const facts: op_contract.Facts(GemvArg) = .init(.{
            .x_in = makeFakeFacts(&.{ MIN_GEMV_M, lm0.k }, .bfloat16, 1),
            .w_q = makeFakeFacts(&.{ bad_n, lm0.k }, .int8, 2),
            .w_s = makeFakeFacts(&.{ lm0.k / ALIGN_GEMV_K, bad_n }, .float32, 3),
            .y_out = makeFakeFacts(&.{ MIN_GEMV_M, bad_n }, .bfloat16, 4),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GEMV_CONTRACT, .metal, &facts, {}));
    }

    // Unserved f32 output at non-LM-head N or wrong K MUST be refused fail-closed.
    {
        const facts: op_contract.Facts(GemvArg) = .init(.{
            .x_in = makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 1),
            .w_q = makeFakeFacts(&.{ 2048, 2048 }, .int8, 2),
            .w_s = makeFakeFacts(&.{ 8, 2048 }, .float32, 3),
            .y_out = makeFakeFacts(&.{ 4, 2048 }, .float32, 4),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GEMV_CONTRACT, .metal, &facts, {}));
    }
    {
        const facts: op_contract.Facts(GemvArg) = .init(.{
            .x_in = makeFakeFacts(&.{ 4, lm0.k + ALIGN_GEMV_K }, .bfloat16, 1),
            .w_q = makeFakeFacts(&.{ lm0.n, lm0.k + ALIGN_GEMV_K }, .int8, 2),
            .w_s = makeFakeFacts(&.{ (lm0.k + ALIGN_GEMV_K) / ALIGN_GEMV_K, lm0.n }, .float32, 3),
            .y_out = makeFakeFacts(&.{ 4, lm0.n }, .float32, 4),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GEMV_CONTRACT, .metal, &facts, {}));
    }

    for ([_]usize{ 0, ALIGN_GEMV_K - 1, ALIGN_GEMV_K + 128, MAX_GEMV_K + ALIGN_GEMV_K }) |bad_k| {
        const facts: op_contract.Facts(GemvArg) = .init(.{
            .x_in = makeFakeFacts(&.{ MIN_GEMV_M, bad_k }, .bfloat16, 1),
            .w_q = makeFakeFacts(&.{ 64, bad_k }, .int8, 2),
            .w_s = makeFakeFacts(&.{ @max(1, bad_k / ALIGN_GEMV_K), 64 }, .float32, 3),
            .y_out = makeFakeFacts(&.{ MIN_GEMV_M, 64 }, .bfloat16, 4),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GEMV_CONTRACT, .metal, &facts, {}));
    }

    // Fail-closed: unsupported output dtype (float16) and input dtype (float32) MUST be refused.
    {
        const facts: op_contract.Facts(GemvArg) = .init(.{
            .x_in = makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 1),
            .w_q = makeFakeFacts(&.{ 2048, 2048 }, .int8, 2),
            .w_s = makeFakeFacts(&.{ 8, 2048 }, .float32, 3),
            .y_out = makeFakeFacts(&.{ 4, 2048 }, .float16, 4),
        });
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&GEMV_CONTRACT, .metal, &facts, {}));
    }
    {
        const facts: op_contract.Facts(GemvArg) = .init(.{
            .x_in = makeFakeFacts(&.{ 4, 2048 }, .float32, 1),
            .w_q = makeFakeFacts(&.{ 2048, 2048 }, .int8, 2),
            .w_s = makeFakeFacts(&.{ 8, 2048 }, .float32, 3),
            .y_out = makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 4),
        });
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&GEMV_CONTRACT, .metal, &facts, {}));
    }
    // Fail-closed: rank-1 ws (row-mode scale) MUST be refused.
    {
        const facts: op_contract.Facts(GemvArg) = .init(.{
            .x_in = makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 1),
            .w_q = makeFakeFacts(&.{ 2048, 2048 }, .int8, 2),
            .w_s = makeFakeFacts(&.{2048}, .float32, 3),
            .y_out = makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 4),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GEMV_CONTRACT, .metal, &facts, {}));
    }
}

test "nax_int8/dispatch: 2D trunk HINT4/5/6 GEMV ABI slots, row-major [N,K/16] contract, and refusals" {
    @setEvalBranchQuota(2_000_000);
    inline for (HINTV2_GEMV_WIDTH_PREFIXES) |pfx| {
        inline for (graphs.GRAPHS) |entry| {
            const root = entry.graph.single;
            if (root != .gemv) continue;
            if (comptime !std.mem.startsWith(u8, root.id(), pfx)) continue;
            try std.testing.expectEqual(@as(u32, 0), comptime bufSlot(root, "x_in"));
            try std.testing.expectEqual(@as(u32, 1), comptime bufSlot(root, "w_q"));
            try std.testing.expectEqual(@as(u32, 2), comptime bufSlot(root, "w_ms"));
            try std.testing.expectEqual(@as(u32, 3), comptime bufSlot(root, "w_s"));
            try std.testing.expectEqual(@as(u32, 4), comptime bufSlot(root, "y_out"));
            try std.testing.expectEqual(@as(u32, 5), comptime paramsSlot(root));
            try std.testing.expect(!comptime fusion.params.hasFnConst(root, "m_dim"));
            try std.testing.expectEqual(@as(u16, 0), comptime fusion.params.fnConstSlot(root, "n_dim"));
            try std.testing.expectEqual(@as(u16, 1), comptime fusion.params.fnConstSlot(root, "k_dim"));
        }
    }

    try std.testing.expectEqual(@as(usize, 75), allServedHintGemvBundles().len);

    // Valid row-major `[N, K/16]` shapes across HINT4v2, HINT5v2, HINT6v2 (small-N BF16 + LM-head BF16/F32).
    const lm0 = LM_HEAD_SHAPES[0];
    for ([_]HintPromptFormat{ .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 }) |fmt| {
        const w_cols = fmt.weightBytesPerRow(2048);
        const ms_cols = fmt.msLastDim(2048);
        const ok_small: op_contract.Facts(HintGemvArg) = .init(.{
            .x_in = makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 1),
            .w_q = makeFakeFacts(&.{ 12288, w_cols }, .uint8, 2),
            .w_ms = makeFakeFacts(&.{ 12288, ms_cols }, .uint8, 3),
            .w_s = makeFakeFacts(&.{ 8, 12288 }, .float32, 4),
            .y_out = makeFakeFacts(&.{ 4, 12288 }, .bfloat16, 5),
        });
        const v_s = try op_contract.validate(&HINT_GEMV_CONTRACT, .metal, &ok_small, fmt);
        try std.testing.expectEqual(@as(u32, 12288), v_s.dims.n);

        // Block-major `[K/16, N]` MUST be refused fail-closed!
        const bad_bm_ms: op_contract.Facts(HintGemvArg) = .init(.{
            .x_in = makeFakeFacts(&.{ 1, 2048 }, .bfloat16, 1),
            .w_q = makeFakeFacts(&.{ 12288, w_cols }, .uint8, 2),
            .w_ms = makeFakeFacts(&.{ ms_cols, 12288 }, .uint8, 3),
            .w_s = makeFakeFacts(&.{ 8, 12288 }, .float32, 4),
            .y_out = makeFakeFacts(&.{ 1, 12288 }, .bfloat16, 5),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT_GEMV_CONTRACT, .metal, &bad_bm_ms, fmt));

        // Misaligned w_ms (8 B instead of 16 B) MUST be refused!
        var bad_ms_al = makeFakeFacts(&.{ 12288, ms_cols }, .uint8, 3);
        bad_ms_al.byte_offset = 8;
        const bad_al: op_contract.Facts(HintGemvArg) = .init(.{
            .x_in = makeFakeFacts(&.{ 1, 2048 }, .bfloat16, 1),
            .w_q = makeFakeFacts(&.{ 12288, w_cols }, .uint8, 2),
            .w_ms = bad_ms_al,
            .w_s = makeFakeFacts(&.{ 8, 12288 }, .float32, 4),
            .y_out = makeFakeFacts(&.{ 1, 12288 }, .bfloat16, 5),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT_GEMV_CONTRACT, .metal, &bad_al, fmt));

        // Served LM-head BF16 (M=1,4) and F32 (M=1,2) pass; unserved LM-head BF16 (M=2,3) refused.
        const ok_lm: op_contract.Facts(HintGemvArg) = .init(.{
            .x_in = makeFakeFacts(&.{ 1, lm0.k }, .bfloat16, 1),
            .w_q = makeFakeFacts(&.{ lm0.n, fmt.weightBytesPerRow(lm0.k) }, .uint8, 2),
            .w_ms = makeFakeFacts(&.{ lm0.n, fmt.msLastDim(lm0.k) }, .uint8, 3),
            .w_s = makeFakeFacts(&.{ lm0.k / ALIGN_GEMV_K, lm0.n }, .float32, 4),
            .y_out = makeFakeFacts(&.{ 1, lm0.n }, .bfloat16, 5),
        });
        _ = try op_contract.validate(&HINT_GEMV_CONTRACT, .metal, &ok_lm, fmt);

        const bad_lm_m2: op_contract.Facts(HintGemvArg) = .init(.{
            .x_in = makeFakeFacts(&.{ 2, lm0.k }, .bfloat16, 1),
            .w_q = makeFakeFacts(&.{ lm0.n, fmt.weightBytesPerRow(lm0.k) }, .uint8, 2),
            .w_ms = makeFakeFacts(&.{ lm0.n, fmt.msLastDim(lm0.k) }, .uint8, 3),
            .w_s = makeFakeFacts(&.{ lm0.k / ALIGN_GEMV_K, lm0.n }, .float32, 4),
            .y_out = makeFakeFacts(&.{ 2, lm0.n }, .bfloat16, 5),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT_GEMV_CONTRACT, .metal, &bad_lm_m2, fmt));
    }

    // Fail-closed: `.hint4l` is not a served trunk decode format (`error.InvalidDType`).
    const bad_h4l: op_contract.Facts(HintGemvArg) = .init(.{
        .x_in = makeFakeFacts(&.{ 1, 2048 }, .bfloat16, 1),
        .w_q = makeFakeFacts(&.{ 2048, 1024 }, .uint8, 2),
        .w_ms = makeFakeFacts(&.{ 2048, 128 }, .uint8, 3),
        .w_s = makeFakeFacts(&.{ 8, 2048 }, .float32, 4),
        .y_out = makeFakeFacts(&.{ 1, 2048 }, .bfloat16, 5),
    });
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&HINT_GEMV_CONTRACT, .metal, &bad_h4l, .hint4l));
}

test "nax_int8/dispatch: inline-FWHT M=1 INT8 GEMV ABI slots and fail-closed contract" {
    const root = graphs.graph_nax_int8_gemv_inlrot_i8_b256f_fast1_m1_bf16.single;
    try std.testing.expectEqual(@as(u32, 0), comptime bufSlot(root, "x_in"));
    try std.testing.expectEqual(@as(u32, 1), comptime bufSlot(root, "w_q"));
    try std.testing.expectEqual(@as(u32, 2), comptime bufSlot(root, "w_s"));
    try std.testing.expectEqual(@as(u32, 3), comptime bufSlot(root, "y_out"));
    try std.testing.expectEqual(@as(u32, 4), comptime paramsSlot(root));
    try std.testing.expect(!comptime fusion.params.hasFnConst(root, "m_dim"));
    try std.testing.expectEqual(@as(u16, 0), comptime fusion.params.fnConstSlot(root, "n_dim"));
    try std.testing.expectEqual(@as(u16, 1), comptime fusion.params.fnConstSlot(root, "k_dim"));

    // Valid: served GDN shape (12288x2048), tail N (259x256), max K (4096), and LM-head (248320x2048).
    for ([_]struct { n: usize, k: usize }{
        .{ .n = 12288, .k = 2048 },
        .{ .n = 259, .k = 256 },
        .{ .n = 2048, .k = 4096 },
        .{ .n = LM_HEAD_SHAPES[0].n, .k = LM_HEAD_SHAPES[0].k },
    }) |sh| {
        const ok: op_contract.Facts(GemvArg) = .init(.{
            .x_in = makeFakeFacts(&.{ 1, sh.k }, .bfloat16, 1),
            .w_q = makeFakeFacts(&.{ sh.n, sh.k }, .int8, 2),
            .w_s = makeFakeFacts(&.{ sh.k / ALIGN_GEMV_K, sh.n }, .float32, 3),
            .y_out = makeFakeFacts(&.{ 1, sh.n }, .bfloat16, 4),
        });
        const v = try op_contract.validate(&GEMV_INLROT_M1_CONTRACT, .metal, &ok, {});
        try std.testing.expectEqual(@as(u32, 1), v.dims.m);
        try std.testing.expectEqual(@as(u32, @intCast(sh.n)), v.dims.n);
        try std.testing.expectEqual(@as(u32, @intCast(sh.k)), v.dims.k);
    }

    // Fail-closed: M != 1 (M = 2 stays on served RotAndAbParity + Gemv until timed).
    {
        const bad_m: op_contract.Facts(GemvArg) = .init(.{
            .x_in = makeFakeFacts(&.{ 2, 2048 }, .bfloat16, 1),
            .w_q = makeFakeFacts(&.{ 12288, 2048 }, .int8, 2),
            .w_s = makeFakeFacts(&.{ 8, 12288 }, .float32, 3),
            .y_out = makeFakeFacts(&.{ 2, 12288 }, .bfloat16, 4),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GEMV_INLROT_M1_CONTRACT, .metal, &bad_m, {}));
    }
    // Fail-closed: misaligned x_in (8 B), w_q (8 B), w_s (2 B), non-BF16 output, aliasing, unserved N=65536, K>4096.
    {
        var bad_x = makeFakeFacts(&.{ 1, 2048 }, .bfloat16, 1);
        bad_x.byte_offset = 8;
        const f: op_contract.Facts(GemvArg) = .init(.{
            .x_in = bad_x,
            .w_q = makeFakeFacts(&.{ 12288, 2048 }, .int8, 2),
            .w_s = makeFakeFacts(&.{ 8, 12288 }, .float32, 3),
            .y_out = makeFakeFacts(&.{ 1, 12288 }, .bfloat16, 4),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GEMV_INLROT_M1_CONTRACT, .metal, &f, {}));
    }
    {
        var bad_w = makeFakeFacts(&.{ 12288, 2048 }, .int8, 2);
        bad_w.byte_offset = 8;
        const f: op_contract.Facts(GemvArg) = .init(.{
            .x_in = makeFakeFacts(&.{ 1, 2048 }, .bfloat16, 1),
            .w_q = bad_w,
            .w_s = makeFakeFacts(&.{ 8, 12288 }, .float32, 3),
            .y_out = makeFakeFacts(&.{ 1, 12288 }, .bfloat16, 4),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GEMV_INLROT_M1_CONTRACT, .metal, &f, {}));
    }
    {
        const bad_f32: op_contract.Facts(GemvArg) = .init(.{
            .x_in = makeFakeFacts(&.{ 1, 2048 }, .bfloat16, 1),
            .w_q = makeFakeFacts(&.{ 12288, 2048 }, .int8, 2),
            .w_s = makeFakeFacts(&.{ 8, 12288 }, .float32, 3),
            .y_out = makeFakeFacts(&.{ 1, 12288 }, .float32, 4),
        });
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&GEMV_INLROT_M1_CONTRACT, .metal, &bad_f32, {}));
    }
    {
        const bad_alias: op_contract.Facts(GemvArg) = .init(.{
            .x_in = makeFakeFacts(&.{ 1, 2048 }, .bfloat16, 1),
            .w_q = makeFakeFacts(&.{ 12288, 2048 }, .int8, 2),
            .w_s = makeFakeFacts(&.{ 8, 12288 }, .float32, 3),
            .y_out = makeFakeFacts(&.{ 1, 12288 }, .bfloat16, 1),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GEMV_INLROT_M1_CONTRACT, .metal, &bad_alias, {}));
    }
    {
        const bad_n: op_contract.Facts(GemvArg) = .init(.{
            .x_in = makeFakeFacts(&.{ 1, 2048 }, .bfloat16, 1),
            .w_q = makeFakeFacts(&.{ LARGE_N_FAST1_THRESHOLD, 2048 }, .int8, 2),
            .w_s = makeFakeFacts(&.{ 8, LARGE_N_FAST1_THRESHOLD }, .float32, 3),
            .y_out = makeFakeFacts(&.{ 1, LARGE_N_FAST1_THRESHOLD }, .bfloat16, 4),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GEMV_INLROT_M1_CONTRACT, .metal, &bad_n, {}));
    }
}

test "nax_int8/dispatch: inline-FWHT M=1 HINT4/5/6 GEMV ABI slots and fail-closed contract" {
    const inlrot_roots = [_]@TypeOf(graphs.graph_nax_int8_gemv_inlrot_hint4v2_b256f_fast1_m1_bf16.single){
        graphs.graph_nax_int8_gemv_inlrot_hint4v2_b256f_fast1_m1_bf16.single,
        graphs.graph_nax_int8_gemv_inlrot_hint5v2_b256f_fast1_m1_bf16.single,
        graphs.graph_nax_int8_gemv_inlrot_hint6v2_b256f_fast1_m1_bf16.single,
    };
    inline for (inlrot_roots) |root| {
        try std.testing.expectEqual(@as(u32, 0), comptime bufSlot(root, "x_in"));
        try std.testing.expectEqual(@as(u32, 1), comptime bufSlot(root, "w_q"));
        try std.testing.expectEqual(@as(u32, 2), comptime bufSlot(root, "w_ms"));
        try std.testing.expectEqual(@as(u32, 3), comptime bufSlot(root, "w_s"));
        try std.testing.expectEqual(@as(u32, 4), comptime bufSlot(root, "y_out"));
        try std.testing.expectEqual(@as(u32, 5), comptime paramsSlot(root));
        try std.testing.expect(!comptime fusion.params.hasFnConst(root, "m_dim"));
        try std.testing.expectEqual(@as(u16, 0), comptime fusion.params.fnConstSlot(root, "n_dim"));
        try std.testing.expectEqual(@as(u16, 1), comptime fusion.params.fnConstSlot(root, "k_dim"));
    }

    // All 3 inline-FWHT packed-trunk bundles are registered in AOT `allServedHintGemvBundles()`.
    const served = allServedHintGemvBundles();
    for ([_][]const u8{
        "nax_int8_gemv_inlrot_hint4v2_b256f_fast1_m1_bf16",
        "nax_int8_gemv_inlrot_hint5v2_b256f_fast1_m1_bf16",
        "nax_int8_gemv_inlrot_hint6v2_b256f_fast1_m1_bf16",
    }) |want_name| {
        var found = false;
        for (served) |b| {
            if (std.mem.eql(u8, graphNameFromBundle(b), want_name)) {
                found = true;
                break;
            }
        }
        try std.testing.expect(found);
    }

    for (SERVED_TRUNK_GEMV_FORMATS) |fmt| {
        // Valid: served GDN (12288x2048), Attn QKVI (9856x2048), tail N (259x256), max K (4096).
        for ([_]struct { n: usize, k: usize }{
            .{ .n = 12288, .k = 2048 },
            .{ .n = 9856, .k = 2048 },
            .{ .n = 259, .k = 256 },
            .{ .n = 2048, .k = 4096 },
        }) |sh| {
            const w_cols = fmt.weightBytesPerRow(@intCast(sh.k));
            const ms_cols = fmt.msLastDim(@intCast(sh.k));
            const ok: op_contract.Facts(HintGemvArg) = .init(.{
                .x_in = makeFakeFacts(&.{ 1, sh.k }, .bfloat16, 1),
                .w_q = makeFakeFacts(&.{ sh.n, w_cols }, .uint8, 2),
                .w_ms = makeFakeFacts(&.{ sh.n, ms_cols }, .uint8, 3),
                .w_s = makeFakeFacts(&.{ sh.k / ALIGN_GEMV_K, sh.n }, .float32, 4),
                .y_out = makeFakeFacts(&.{ 1, sh.n }, .bfloat16, 5),
            });
            const v = try op_contract.validate(&HINT_GEMV_INLROT_M1_CONTRACT, .metal, &ok, fmt);
            try std.testing.expectEqual(@as(u32, 1), v.dims.m);
            try std.testing.expectEqual(@as(u32, @intCast(sh.n)), v.dims.n);
            try std.testing.expectEqual(@as(u32, @intCast(sh.k)), v.dims.k);
        }

        const w_cols = fmt.weightBytesPerRow(2048);
        const ms_cols = fmt.msLastDim(2048);
        // Fail-closed: M != 1, F32 output, block-major w_ms, misaligned x_in, aliasing.
        const bad_m: op_contract.Facts(HintGemvArg) = .init(.{
            .x_in = makeFakeFacts(&.{ 2, 2048 }, .bfloat16, 1),
            .w_q = makeFakeFacts(&.{ 12288, w_cols }, .uint8, 2),
            .w_ms = makeFakeFacts(&.{ 12288, ms_cols }, .uint8, 3),
            .w_s = makeFakeFacts(&.{ 8, 12288 }, .float32, 4),
            .y_out = makeFakeFacts(&.{ 2, 12288 }, .bfloat16, 5),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT_GEMV_INLROT_M1_CONTRACT, .metal, &bad_m, fmt));

        const bad_f32: op_contract.Facts(HintGemvArg) = .init(.{
            .x_in = makeFakeFacts(&.{ 1, 2048 }, .bfloat16, 1),
            .w_q = makeFakeFacts(&.{ 12288, w_cols }, .uint8, 2),
            .w_ms = makeFakeFacts(&.{ 12288, ms_cols }, .uint8, 3),
            .w_s = makeFakeFacts(&.{ 8, 12288 }, .float32, 4),
            .y_out = makeFakeFacts(&.{ 1, 12288 }, .float32, 5),
        });
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&HINT_GEMV_INLROT_M1_CONTRACT, .metal, &bad_f32, fmt));

        const bad_bm_ms: op_contract.Facts(HintGemvArg) = .init(.{
            .x_in = makeFakeFacts(&.{ 1, 2048 }, .bfloat16, 1),
            .w_q = makeFakeFacts(&.{ 12288, w_cols }, .uint8, 2),
            .w_ms = makeFakeFacts(&.{ ms_cols, 12288 }, .uint8, 3),
            .w_s = makeFakeFacts(&.{ 8, 12288 }, .float32, 4),
            .y_out = makeFakeFacts(&.{ 1, 12288 }, .bfloat16, 5),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT_GEMV_INLROT_M1_CONTRACT, .metal, &bad_bm_ms, fmt));

        const bad_alias: op_contract.Facts(HintGemvArg) = .init(.{
            .x_in = makeFakeFacts(&.{ 1, 2048 }, .bfloat16, 1),
            .w_q = makeFakeFacts(&.{ 12288, w_cols }, .uint8, 2),
            .w_ms = makeFakeFacts(&.{ 12288, ms_cols }, .uint8, 3),
            .w_s = makeFakeFacts(&.{ 8, 12288 }, .float32, 4),
            .y_out = makeFakeFacts(&.{ 1, 12288 }, .bfloat16, 1),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT_GEMV_INLROT_M1_CONTRACT, .metal, &bad_alias, fmt));

        // Fail-closed: no inline-rotation LM head (N >= LARGE_N_FAST1_THRESHOLD) is served.
        const bad_lm_head: op_contract.Facts(HintGemvArg) = .init(.{
            .x_in = makeFakeFacts(&.{ 1, 2048 }, .bfloat16, 1),
            .w_q = makeFakeFacts(&.{ 248320, w_cols }, .uint8, 2),
            .w_ms = makeFakeFacts(&.{ 248320, ms_cols }, .uint8, 3),
            .w_s = makeFakeFacts(&.{ 8, 248320 }, .float32, 4),
            .y_out = makeFakeFacts(&.{ 1, 248320 }, .bfloat16, 5),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT_GEMV_INLROT_M1_CONTRACT, .metal, &bad_lm_head, fmt));
    }

    // Fail-closed: `.hint4l` refused.
    const bad_h4l: op_contract.Facts(HintGemvArg) = .init(.{
        .x_in = makeFakeFacts(&.{ 1, 2048 }, .bfloat16, 1),
        .w_q = makeFakeFacts(&.{ 12288, 1024 }, .uint8, 2),
        .w_ms = makeFakeFacts(&.{ 12288, 128 }, .uint8, 3),
        .w_s = makeFakeFacts(&.{ 8, 12288 }, .float32, 4),
        .y_out = makeFakeFacts(&.{ 1, 12288 }, .bfloat16, 5),
    });
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&HINT_GEMV_INLROT_M1_CONTRACT, .metal, &bad_h4l, .hint4l));
}
