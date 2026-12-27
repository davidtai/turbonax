// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for HINT8 retrofit weight converters:
//!   - `encodeConvertBank`: 3D MoE expert bank `[E, N, K]` (NVFP4, MXFP8, or 16-bit affine-8) ->
//!     `I8-H<H>-RF` (`q [E, N, K] i8`, `s [E, N] f32`).
//!   - `encodeConvertLinear`: 2D linear `[N, K]` (MXFP8 or 16-bit affine-8) ->
//!     `I8-H<H>-RF` (`.row`: `q [N, K] i8`, `s [N] f32`) or
//!     `I8-H<H>-B<H>F` (`.block`: `q [N, K] i8`, `s [K/H, N] f32`; single-segment `K == H` uses `[N]`).
//!
//! 0-ULP bit-exact with `tests/ref/retrofit.zig` + `w8a8_block_f64.quantize` and verbatim v1
//! `src/w8a8/hint8_convert_bank.metal` & `src/w8a8/hint8_convert_linear.metal`.
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Issue `enc.memoryBarrierBuffers()`
//! before reading `q` or `s` in a downstream kernel on the same encoder.

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const TG_THREADS: u32 = graphs.CONVERT_TG_THREADS; // 256 (8 SGs)
pub const MAX_K: u32 = graphs.CONVERT_MAX_K; // 65,536

pub const ConvertBankSource = enum(u8) { nvfp4, mxfp8, affine8 };
pub const ConvertLinearSource = enum(u8) { mxfp8, affine8 };
pub const ConvertLayout = enum(u8) { row, block };

pub const ConvertScaleKind = enum(u8) { row, block };

pub const ConvertFormat = struct {
    h: u32,
    b: u32,
    scale: ConvertScaleKind,
};

/// Largest power-of-two Hadamard block size in `{64, 128, 256}` dividing `k`, or null.
pub fn maxHadConvert(k: u32) ?u32 {
    if (k < 64 or k > MAX_K) return null;
    if ((k % 256) == 0) return 256;
    if ((k % 128) == 0) return 128;
    if ((k % 64) == 0) return 64;
    return null;
}

/// Format written by `encodeConvertLinear` at `(k, layout)`, mirroring v1 `hint8_convert.linearFormat`:
///   - `.row`: full-row `I8-H<h>-RF` at largest `h in {64, 128, 256}` dividing `k`.
///   - `.block`: `I8-H<h>-RF` when `k == h`, else `I8-H<h>-B<h>F`.
pub fn linearFormat(k: u32, layout: ConvertLayout) ?ConvertFormat {
    const h = maxHadConvert(k) orelse return null;
    return switch (layout) {
        .row => .{ .h = h, .b = h, .scale = .row },
        .block => if (k == h)
            .{ .h = h, .b = h, .scale = .row }
        else
            .{ .h = h, .b = h, .scale = .block },
    };
}

pub const ConvertBankSpec = struct {
    source: ConvertBankSource,
    /// Packed weights: `[E, N, K/8]` u32 (NVFP4) or `[E, N, K/4]` u32 (MXFP8 / affine-8).
    w: qs.Tensor,
    /// Scales: `[E, N, K/16]` u8 e4m3 (NVFP4), `[E, N, K/32]` u8 ue8m0 (MXFP8),
    /// or `[E, N, K/G]` bf16/f16 (affine-8; f32 scales are refused).
    sc: qs.Tensor,
    /// Optional biases `[E, N, K/G]` bf16/f16 (affine-8 only, same shape & dtype as `sc`).
    bi: ?qs.Tensor = null,
    /// Output codes `[E, N, K]` int8, row-contiguous.
    q: qs.Tensor,
    /// Output per-row scales `[E, N]` float32, row-contiguous.
    s: qs.Tensor,
    /// Hadamard rotation block size (`64`, `128`, or `256`, dividing `K`).
    h: u32 = 256,
};

pub const ConvertLinearSpec = struct {
    source: ConvertLinearSource,
    layout: ConvertLayout,
    /// Packed weights `[N, K/4]` u32.
    w: qs.Tensor,
    /// Scales: `[N, K/32]` u8 ue8m0 (MXFP8) or `[N, K/G]` bf16/f16 (affine-8; f32 refused).
    sc: qs.Tensor,
    /// Optional biases `[N, K/G]` bf16/f16 (affine-8 only, same shape & dtype as `sc`).
    bi: ?qs.Tensor = null,
    /// Output codes `[N, K]` int8, row-contiguous.
    q: qs.Tensor,
    /// Output scales: `[N]` f32 (`.row`, or `.block` when `K == H`) or `[K/H, N]` f32 (`.block`, `K > H`).
    s: qs.Tensor,
    /// Quantization group size `G` (`32` for MXFP8; `>= 16`, multiple of `H/32`, dividing `K` for affine-8).
    group_size: u32,
};

pub const ConvertArg = enum(u8) { w, sc, bi, q, s };

pub const ConvertDims = struct {
    n_rows: u32,
    k_dim: u32,
    h_dim: u32,
    g_dim: u32,
    n_groups: u32,
    has_bias: bool,
    use_row_core: bool,
};

const BankCheckParams = struct {
    source: ConvertBankSource,
    h: u32,
};

fn validateConvertBankDims(
    facts: *const op_contract.Facts(ConvertArg),
    cp: BankCheckParams,
) op_contract.Error!op_contract.Need(ConvertArg, ConvertDims) {
    if (cp.h != 64 and cp.h != 128 and cp.h != 256) return error.InvalidShape;

    const wf = facts.get(.w) orelse return error.InvalidShape;
    const scf = facts.get(.sc) orelse return error.InvalidShape;
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const sf = facts.get(.s) orelse return error.InvalidShape;

    const e = try op_contract.checkedPosDimU32(wf.shape[0]);
    const n = try op_contract.checkedPosDimU32(wf.shape[1]);
    const w_cols = try op_contract.checkedPosDimU32(wf.shape[2]);
    const sc_cols = try op_contract.checkedPosDimU32(scf.shape[2]);

    const k: u32 = switch (cp.source) {
        .nvfp4 => blk: {
            const k64 = try op_contract.checkedMulU64(w_cols, 8);
            if (k64 > MAX_K) return error.InvalidShape;
            break :blk @intCast(k64);
        },
        .mxfp8, .affine8 => blk: {
            const k64 = try op_contract.checkedMulU64(w_cols, 4);
            if (k64 > MAX_K) return error.InvalidShape;
            break :blk @intCast(k64);
        },
    };
    if (k < cp.h or (k % cp.h) != 0) return error.InvalidShape;

    if (scf.shape[0] != wf.shape[0] or scf.shape[1] != wf.shape[1]) return error.InvalidShape;
    if (qf.shape[0] != wf.shape[0] or qf.shape[1] != wf.shape[1] or qf.shape[2] != @as(i32, @intCast(k))) {
        return error.InvalidShape;
    }
    if (sf.shape[0] != wf.shape[0] or sf.shape[1] != wf.shape[1]) return error.InvalidShape;

    const rr: u32 = cp.h / 32;
    var g_dim: u32 = 0;
    var has_bias = false;
    switch (cp.source) {
        .nvfp4 => {
            if (facts.get(.bi) != null) return error.InvalidShape;
            if (scf.dtype != .uint8) return error.InvalidDType;
            if (sc_cols * 16 != k) return error.InvalidShape;
            g_dim = 16;
        },
        .mxfp8 => {
            if (facts.get(.bi) != null) return error.InvalidShape;
            if (scf.dtype != .uint8) return error.InvalidDType;
            if (sc_cols * 32 != k) return error.InvalidShape;
            g_dim = 32;
        },
        .affine8 => {
            if (scf.dtype != .bfloat16 and scf.dtype != .float16) return error.InvalidDType;
            if ((k % sc_cols) != 0) return error.InvalidShape;
            g_dim = k / sc_cols;
            if (g_dim < 16 or (g_dim % rr) != 0) return error.InvalidShape;
            if (facts.get(.bi)) |bif| {
                if (bif.dtype != scf.dtype) return error.InvalidDType;
                if (bif.shape[0] != scf.shape[0] or bif.shape[1] != scf.shape[1] or bif.shape[2] != scf.shape[2]) {
                    return error.InvalidShape;
                }
                if (!op_contract.isByteOffsetAligned(bif, 2)) return error.InvalidShape;
                has_bias = true;
            }
        },
    }

    if (!op_contract.isByteOffsetAligned(wf, 4) or !op_contract.isByteOffsetAligned(sf, 4)) {
        return error.InvalidShape;
    }
    if (cp.source == .affine8 and !op_contract.isByteOffsetAligned(scf, 2)) return error.InvalidShape;
    if (rr == 8 and !op_contract.isByteOffsetAligned(qf, 8)) return error.InvalidShape;
    if (rr == 4 and !op_contract.isByteOffsetAligned(qf, 4)) return error.InvalidShape;
    if (rr == 2 and !op_contract.isByteOffsetAligned(qf, 2)) return error.InvalidShape;

    const total_rows_u64 = try op_contract.checkedMulU64(e, n);
    if (total_rows_u64 > std.math.maxInt(u32)) return error.InvalidShape;
    const total_rows: u32 = @intCast(total_rows_u64);

    const w_elems = try op_contract.checkedMulU64(total_rows_u64, w_cols);
    const sc_elems = try op_contract.checkedMulU64(total_rows_u64, sc_cols);
    const q_elems = try op_contract.checkedMulU64(total_rows_u64, k);

    return .{
        .dims = .{
            .n_rows = total_rows,
            .k_dim = k,
            .h_dim = cp.h,
            .g_dim = g_dim,
            .n_groups = sc_cols,
            .has_bias = has_bias,
            .use_row_core = k > cp.h,
        },
        .elems = .init(.{
            .w = w_elems,
            .sc = sc_elems,
            .bi = if (has_bias) sc_elems else 0,
            .q = q_elems,
            .s = total_rows_u64,
        }),
    };
}

const LinearCheckParams = struct {
    source: ConvertLinearSource,
    layout: ConvertLayout,
    group_size: u32,
};

fn validateConvertLinearDims(
    facts: *const op_contract.Facts(ConvertArg),
    cp: LinearCheckParams,
) op_contract.Error!op_contract.Need(ConvertArg, ConvertDims) {
    const wf = facts.get(.w) orelse return error.InvalidShape;
    const scf = facts.get(.sc) orelse return error.InvalidShape;
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const sf = facts.get(.s) orelse return error.InvalidShape;

    const n = try op_contract.checkedPosDimU32(wf.shape[0]);
    const w_cols = try op_contract.checkedPosDimU32(wf.shape[1]);
    const k64 = try op_contract.checkedMulU64(w_cols, 4);
    if (k64 > MAX_K) return error.InvalidShape;
    const k: u32 = @intCast(k64);

    const fmt = linearFormat(k, cp.layout) orelse return error.InvalidShape;
    const h = fmt.h;
    const rr = h / 32;
    if (cp.group_size < 16 or (cp.group_size % rr) != 0 or (k % cp.group_size) != 0) {
        return error.InvalidShape;
    }
    const n_groups = k / cp.group_size;

    if (scf.shape[0] != wf.shape[0] or scf.shape[1] != @as(i32, @intCast(n_groups))) return error.InvalidShape;
    if (qf.shape[0] != wf.shape[0] or qf.shape[1] != @as(i32, @intCast(k))) return error.InvalidShape;

    var has_bias = false;
    switch (cp.source) {
        .mxfp8 => {
            if (facts.get(.bi) != null) return error.InvalidShape;
            if (cp.group_size != 32) return error.InvalidShape;
            if (scf.dtype != .uint8) return error.InvalidDType;
        },
        .affine8 => {
            if (scf.dtype != .bfloat16 and scf.dtype != .float16) return error.InvalidDType;
            if (!op_contract.isByteOffsetAligned(scf, 2)) return error.InvalidShape;
            if (facts.get(.bi)) |bif| {
                if (bif.dtype != scf.dtype) return error.InvalidDType;
                if (bif.shape[0] != scf.shape[0] or bif.shape[1] != scf.shape[1]) return error.InvalidShape;
                if (!op_contract.isByteOffsetAligned(bif, 2)) return error.InvalidShape;
                has_bias = true;
            }
        },
    }

    const s_elems: u64 = switch (fmt.scale) {
        .row => blk: {
            if (sf.ndim != 1 or sf.shape[0] != wf.shape[0]) return error.InvalidShape;
            break :blk n;
        },
        .block => blk: {
            const nseg = k / h;
            if (sf.ndim != 2 or sf.shape[0] != @as(i32, @intCast(nseg)) or sf.shape[1] != wf.shape[0]) {
                return error.InvalidShape;
            }
            break :blk try op_contract.checkedMulU64(nseg, n);
        },
    };

    if (!op_contract.isByteOffsetAligned(wf, 4) or !op_contract.isByteOffsetAligned(sf, 4)) {
        return error.InvalidShape;
    }
    if (rr == 8 and !op_contract.isByteOffsetAligned(qf, 8)) return error.InvalidShape;
    if (rr == 4 and !op_contract.isByteOffsetAligned(qf, 4)) return error.InvalidShape;
    if (rr == 2 and !op_contract.isByteOffsetAligned(qf, 2)) return error.InvalidShape;

    const w_elems = try op_contract.checkedMulU64(n, w_cols);
    const sc_elems = try op_contract.checkedMulU64(n, n_groups);
    const q_elems = try op_contract.checkedMulU64(n, k);

    return .{
        .dims = .{
            .n_rows = n,
            .k_dim = k,
            .h_dim = h,
            .g_dim = cp.group_size,
            .n_groups = n_groups,
            .has_bias = has_bias,
            .use_row_core = fmt.scale == .row and k > h,
        },
        .elems = .init(.{
            .w = w_elems,
            .sc = sc_elems,
            .bi = if (has_bias) sc_elems else 0,
            .q = q_elems,
            .s = s_elems,
        }),
    };
}

const ALL_CONVERT_KERNELS = [_][:0]const u8{
    fusion_gen.quant_convert_nvfp4_block_h64_metal_fn,
    fusion_gen.quant_convert_nvfp4_block_h128_metal_fn,
    fusion_gen.quant_convert_nvfp4_block_h256_metal_fn,
    fusion_gen.quant_convert_nvfp4_row_h64_metal_fn,
    fusion_gen.quant_convert_nvfp4_row_h128_metal_fn,
    fusion_gen.quant_convert_nvfp4_row_h256_metal_fn,
    fusion_gen.quant_convert_mxfp8_block_h64_metal_fn,
    fusion_gen.quant_convert_mxfp8_block_h128_metal_fn,
    fusion_gen.quant_convert_mxfp8_block_h256_metal_fn,
    fusion_gen.quant_convert_mxfp8_row_h64_metal_fn,
    fusion_gen.quant_convert_mxfp8_row_h128_metal_fn,
    fusion_gen.quant_convert_mxfp8_row_h256_metal_fn,
    fusion_gen.quant_convert_affine8_bf16_block_h64_metal_fn,
    fusion_gen.quant_convert_affine8_bf16_block_h128_metal_fn,
    fusion_gen.quant_convert_affine8_bf16_block_h256_metal_fn,
    fusion_gen.quant_convert_affine8_bf16_row_h64_metal_fn,
    fusion_gen.quant_convert_affine8_bf16_row_h128_metal_fn,
    fusion_gen.quant_convert_affine8_bf16_row_h256_metal_fn,
    fusion_gen.quant_convert_affine8_f16_block_h64_metal_fn,
    fusion_gen.quant_convert_affine8_f16_block_h128_metal_fn,
    fusion_gen.quant_convert_affine8_f16_block_h256_metal_fn,
    fusion_gen.quant_convert_affine8_f16_row_h64_metal_fn,
    fusion_gen.quant_convert_affine8_f16_row_h128_metal_fn,
    fusion_gen.quant_convert_affine8_f16_row_h256_metal_fn,
};

const SC_DTYPES = op_contract.DTypeSet.fromSlice(&.{ .uint8, .bfloat16, .float16 });
const BI_DTYPES = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float16 });

pub const CONVERT_BANK_CONTRACT: op_contract.OpContract(ConvertArg, common.Route, BankCheckParams, ConvertDims) = .{
    .args = .init(.{
        .w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .sc = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = SC_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .bi = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(3), .dtypes = BI_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .q = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .s = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &ALL_CONVERT_KERNELS }),
    .dims = validateConvertBankDims,
};

pub const CONVERT_LINEAR_CONTRACT: op_contract.OpContract(ConvertArg, common.Route, LinearCheckParams, ConvertDims) = .{
    .args = .init(.{
        .w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .sc = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = SC_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .bi = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(2), .dtypes = BI_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .q = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .s = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &ALL_CONVERT_KERNELS }),
    .dims = validateConvertLinearDims,
};

/// Precomputed 32-bit unsigned reciprocal multiplier `ceil(2^32 / g_dim)` for exact branchless
/// `metal::mulhi(k0, g_mul) == k0 / g_dim` over all `k0 < 65536` and `g_dim in [16, 65536]`.
pub fn computeGroupDivMul(g_dim: u32) u32 {
    std.debug.assert(g_dim >= 16 and g_dim <= MAX_K);
    return @intCast(((@as(u64, 1) << 32) + @as(u64, g_dim) - 1) / @as(u64, g_dim));
}

fn rowsPerTgForRowCore(k_dim: u32) u32 {
    if (k_dim <= 512) return 8;
    if (k_dim <= 1024) return 4;
    if (k_dim <= 2048) return 2;
    return 1;
}

fn dispatchConvert(
    comptime root: anytype,
    comptime fn_name: [:0]const u8,
    comptime msl_src: []const u8,
    comptime math_mode: qs.types.MathMode,
    comptime has_bi_slot: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    ticket: op_contract.DispatchTicket,
    w: qs.Tensor,
    sc: qs.Tensor,
    bi: ?qs.Tensor,
    q: qs.Tensor,
    s: qs.Tensor,
    dims: ConvertDims,
) common.DispatchError!common.DispatchResult {
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fn_name,
        .msl_source = msl_src,
        .math_mode = math_mode,
    };
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = 0,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < TG_THREADS) return error.OccupancyFloorFailed;

    const p: graphs.ConvertParams = .{
        .n_rows = dims.n_rows,
        .k_dim = dims.k_dim,
        .g_mul = computeGroupDivMul(dims.g_dim),
        .n_groups = dims.n_groups,
        .has_bias = @intFromBool(dims.has_bias),
    };

    const grid: [3]u32 = if (dims.use_row_core) blk: {
        const rpt = rowsPerTgForRowCore(dims.k_dim);
        break :blk .{ (dims.n_rows + rpt - 1) / rpt, 1, 1 };
    } else blk: {
        const nseg = dims.k_dim / dims.h_dim;
        const row_tgs = (dims.n_rows + graphs.CONVERT_NSG - 1) / graphs.CONVERT_NSG;
        break :blk .{ nseg, row_tgs, 1 };
    };

    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(w, comptime common.bufSlot(root, "w"));
    try enc.setTensorReadOnly(sc, comptime common.bufSlot(root, "sc"));
    if (comptime has_bi_slot) {
        try enc.setTensorReadOnly(bi orelse sc, comptime common.bufSlot(root, "bi"));
    }
    try enc.setTensor(q, comptime common.bufSlot(root, "q"));
    try enc.setTensor(s, comptime common.bufSlot(root, "s"));
    try enc.setValue(graphs.ConvertParams, &p, comptime common.paramsSlot(root));

    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = metrics,
    };
}

fn dispatchByVariant(
    source: ConvertBankSource,
    sc_dtype: qs.DType,
    dims: ConvertDims,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    ticket: op_contract.DispatchTicket,
    w: qs.Tensor,
    sc: qs.Tensor,
    bi: ?qs.Tensor,
    q: qs.Tensor,
    s: qs.Tensor,
) common.DispatchError!common.DispatchResult {
    switch (source) {
        .nvfp4 => if (dims.use_row_core) switch (dims.h_dim) {
            64 => return dispatchConvert(graphs.graph_quant_convert_nvfp4_row_h64.single, fusion_gen.quant_convert_nvfp4_row_h64_metal_fn, fusion_gen.quant_convert_nvfp4_row_h64_metal_msl, fusion_gen.quant_convert_nvfp4_row_h64_metal_math_mode, false, dev, cache, enc, ticket, w, sc, bi, q, s, dims),
            128 => return dispatchConvert(graphs.graph_quant_convert_nvfp4_row_h128.single, fusion_gen.quant_convert_nvfp4_row_h128_metal_fn, fusion_gen.quant_convert_nvfp4_row_h128_metal_msl, fusion_gen.quant_convert_nvfp4_row_h128_metal_math_mode, false, dev, cache, enc, ticket, w, sc, bi, q, s, dims),
            256 => return dispatchConvert(graphs.graph_quant_convert_nvfp4_row_h256.single, fusion_gen.quant_convert_nvfp4_row_h256_metal_fn, fusion_gen.quant_convert_nvfp4_row_h256_metal_msl, fusion_gen.quant_convert_nvfp4_row_h256_metal_math_mode, false, dev, cache, enc, ticket, w, sc, bi, q, s, dims),
            else => return error.InvalidShape,
        } else switch (dims.h_dim) {
            64 => return dispatchConvert(graphs.graph_quant_convert_nvfp4_block_h64.single, fusion_gen.quant_convert_nvfp4_block_h64_metal_fn, fusion_gen.quant_convert_nvfp4_block_h64_metal_msl, fusion_gen.quant_convert_nvfp4_block_h64_metal_math_mode, false, dev, cache, enc, ticket, w, sc, bi, q, s, dims),
            128 => return dispatchConvert(graphs.graph_quant_convert_nvfp4_block_h128.single, fusion_gen.quant_convert_nvfp4_block_h128_metal_fn, fusion_gen.quant_convert_nvfp4_block_h128_metal_msl, fusion_gen.quant_convert_nvfp4_block_h128_metal_math_mode, false, dev, cache, enc, ticket, w, sc, bi, q, s, dims),
            256 => return dispatchConvert(graphs.graph_quant_convert_nvfp4_block_h256.single, fusion_gen.quant_convert_nvfp4_block_h256_metal_fn, fusion_gen.quant_convert_nvfp4_block_h256_metal_msl, fusion_gen.quant_convert_nvfp4_block_h256_metal_math_mode, false, dev, cache, enc, ticket, w, sc, bi, q, s, dims),
            else => return error.InvalidShape,
        },
        .mxfp8 => if (dims.use_row_core) switch (dims.h_dim) {
            64 => return dispatchConvert(graphs.graph_quant_convert_mxfp8_row_h64.single, fusion_gen.quant_convert_mxfp8_row_h64_metal_fn, fusion_gen.quant_convert_mxfp8_row_h64_metal_msl, fusion_gen.quant_convert_mxfp8_row_h64_metal_math_mode, false, dev, cache, enc, ticket, w, sc, bi, q, s, dims),
            128 => return dispatchConvert(graphs.graph_quant_convert_mxfp8_row_h128.single, fusion_gen.quant_convert_mxfp8_row_h128_metal_fn, fusion_gen.quant_convert_mxfp8_row_h128_metal_msl, fusion_gen.quant_convert_mxfp8_row_h128_metal_math_mode, false, dev, cache, enc, ticket, w, sc, bi, q, s, dims),
            256 => return dispatchConvert(graphs.graph_quant_convert_mxfp8_row_h256.single, fusion_gen.quant_convert_mxfp8_row_h256_metal_fn, fusion_gen.quant_convert_mxfp8_row_h256_metal_msl, fusion_gen.quant_convert_mxfp8_row_h256_metal_math_mode, false, dev, cache, enc, ticket, w, sc, bi, q, s, dims),
            else => return error.InvalidShape,
        } else switch (dims.h_dim) {
            64 => return dispatchConvert(graphs.graph_quant_convert_mxfp8_block_h64.single, fusion_gen.quant_convert_mxfp8_block_h64_metal_fn, fusion_gen.quant_convert_mxfp8_block_h64_metal_msl, fusion_gen.quant_convert_mxfp8_block_h64_metal_math_mode, false, dev, cache, enc, ticket, w, sc, bi, q, s, dims),
            128 => return dispatchConvert(graphs.graph_quant_convert_mxfp8_block_h128.single, fusion_gen.quant_convert_mxfp8_block_h128_metal_fn, fusion_gen.quant_convert_mxfp8_block_h128_metal_msl, fusion_gen.quant_convert_mxfp8_block_h128_metal_math_mode, false, dev, cache, enc, ticket, w, sc, bi, q, s, dims),
            256 => return dispatchConvert(graphs.graph_quant_convert_mxfp8_block_h256.single, fusion_gen.quant_convert_mxfp8_block_h256_metal_fn, fusion_gen.quant_convert_mxfp8_block_h256_metal_msl, fusion_gen.quant_convert_mxfp8_block_h256_metal_math_mode, false, dev, cache, enc, ticket, w, sc, bi, q, s, dims),
            else => return error.InvalidShape,
        },
        .affine8 => switch (sc_dtype) {
            .bfloat16 => if (dims.use_row_core) switch (dims.h_dim) {
                64 => return dispatchConvert(graphs.graph_quant_convert_affine8_bf16_row_h64.single, fusion_gen.quant_convert_affine8_bf16_row_h64_metal_fn, fusion_gen.quant_convert_affine8_bf16_row_h64_metal_msl, fusion_gen.quant_convert_affine8_bf16_row_h64_metal_math_mode, true, dev, cache, enc, ticket, w, sc, bi, q, s, dims),
                128 => return dispatchConvert(graphs.graph_quant_convert_affine8_bf16_row_h128.single, fusion_gen.quant_convert_affine8_bf16_row_h128_metal_fn, fusion_gen.quant_convert_affine8_bf16_row_h128_metal_msl, fusion_gen.quant_convert_affine8_bf16_row_h128_metal_math_mode, true, dev, cache, enc, ticket, w, sc, bi, q, s, dims),
                256 => return dispatchConvert(graphs.graph_quant_convert_affine8_bf16_row_h256.single, fusion_gen.quant_convert_affine8_bf16_row_h256_metal_fn, fusion_gen.quant_convert_affine8_bf16_row_h256_metal_msl, fusion_gen.quant_convert_affine8_bf16_row_h256_metal_math_mode, true, dev, cache, enc, ticket, w, sc, bi, q, s, dims),
                else => return error.InvalidShape,
            } else switch (dims.h_dim) {
                64 => return dispatchConvert(graphs.graph_quant_convert_affine8_bf16_block_h64.single, fusion_gen.quant_convert_affine8_bf16_block_h64_metal_fn, fusion_gen.quant_convert_affine8_bf16_block_h64_metal_msl, fusion_gen.quant_convert_affine8_bf16_block_h64_metal_math_mode, true, dev, cache, enc, ticket, w, sc, bi, q, s, dims),
                128 => return dispatchConvert(graphs.graph_quant_convert_affine8_bf16_block_h128.single, fusion_gen.quant_convert_affine8_bf16_block_h128_metal_fn, fusion_gen.quant_convert_affine8_bf16_block_h128_metal_msl, fusion_gen.quant_convert_affine8_bf16_block_h128_metal_math_mode, true, dev, cache, enc, ticket, w, sc, bi, q, s, dims),
                256 => return dispatchConvert(graphs.graph_quant_convert_affine8_bf16_block_h256.single, fusion_gen.quant_convert_affine8_bf16_block_h256_metal_fn, fusion_gen.quant_convert_affine8_bf16_block_h256_metal_msl, fusion_gen.quant_convert_affine8_bf16_block_h256_metal_math_mode, true, dev, cache, enc, ticket, w, sc, bi, q, s, dims),
                else => return error.InvalidShape,
            },
            .float16 => if (dims.use_row_core) switch (dims.h_dim) {
                64 => return dispatchConvert(graphs.graph_quant_convert_affine8_f16_row_h64.single, fusion_gen.quant_convert_affine8_f16_row_h64_metal_fn, fusion_gen.quant_convert_affine8_f16_row_h64_metal_msl, fusion_gen.quant_convert_affine8_f16_row_h64_metal_math_mode, true, dev, cache, enc, ticket, w, sc, bi, q, s, dims),
                128 => return dispatchConvert(graphs.graph_quant_convert_affine8_f16_row_h128.single, fusion_gen.quant_convert_affine8_f16_row_h128_metal_fn, fusion_gen.quant_convert_affine8_f16_row_h128_metal_msl, fusion_gen.quant_convert_affine8_f16_row_h128_metal_math_mode, true, dev, cache, enc, ticket, w, sc, bi, q, s, dims),
                256 => return dispatchConvert(graphs.graph_quant_convert_affine8_f16_row_h256.single, fusion_gen.quant_convert_affine8_f16_row_h256_metal_fn, fusion_gen.quant_convert_affine8_f16_row_h256_metal_msl, fusion_gen.quant_convert_affine8_f16_row_h256_metal_math_mode, true, dev, cache, enc, ticket, w, sc, bi, q, s, dims),
                else => return error.InvalidShape,
            } else switch (dims.h_dim) {
                64 => return dispatchConvert(graphs.graph_quant_convert_affine8_f16_block_h64.single, fusion_gen.quant_convert_affine8_f16_block_h64_metal_fn, fusion_gen.quant_convert_affine8_f16_block_h64_metal_msl, fusion_gen.quant_convert_affine8_f16_block_h64_metal_math_mode, true, dev, cache, enc, ticket, w, sc, bi, q, s, dims),
                128 => return dispatchConvert(graphs.graph_quant_convert_affine8_f16_block_h128.single, fusion_gen.quant_convert_affine8_f16_block_h128_metal_fn, fusion_gen.quant_convert_affine8_f16_block_h128_metal_msl, fusion_gen.quant_convert_affine8_f16_block_h128_metal_math_mode, true, dev, cache, enc, ticket, w, sc, bi, q, s, dims),
                256 => return dispatchConvert(graphs.graph_quant_convert_affine8_f16_block_h256.single, fusion_gen.quant_convert_affine8_f16_block_h256_metal_fn, fusion_gen.quant_convert_affine8_f16_block_h256_metal_msl, fusion_gen.quant_convert_affine8_f16_block_h256_metal_math_mode, true, dev, cache, enc, ticket, w, sc, bi, q, s, dims),
                else => return error.InvalidShape,
            },
            else => return error.InvalidDType,
        },
    }
}

/// Encode 3D expert bank conversion (`NVFP4`, `MXFP8`, or 16-bit `affine-8` -> `I8-H<H>-RF`).
pub fn encodeConvertBank(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: ConvertBankSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(ConvertArg) = .init(.{
        .w = spec.w.facts(),
        .sc = spec.sc.facts(),
        .bi = if (spec.bi) |b| b.facts() else null,
        .q = spec.q.facts(),
        .s = spec.s.facts(),
    });
    const v = try op_contract.validate(&CONVERT_BANK_CONTRACT, .metal, &facts, .{ .source = spec.source, .h = spec.h });
    return dispatchByVariant(spec.source, spec.sc.dtype, v.dims, dev, cache, enc, v.ticket(), spec.w, spec.sc, spec.bi, spec.q, spec.s);
}

/// Encode 2D linear weight conversion (`MXFP8` or 16-bit `affine-8` -> `I8-H<H>-RF` or `I8-H<H>-B<H>F`).
pub fn encodeConvertLinear(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: ConvertLinearSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(ConvertArg) = .init(.{
        .w = spec.w.facts(),
        .sc = spec.sc.facts(),
        .bi = if (spec.bi) |b| b.facts() else null,
        .q = spec.q.facts(),
        .s = spec.s.facts(),
    });
    const v = try op_contract.validate(&CONVERT_LINEAR_CONTRACT, .metal, &facts, .{ .source = spec.source, .layout = spec.layout, .group_size = spec.group_size });
    const bank_src: ConvertBankSource = switch (spec.source) {
        .mxfp8 => .mxfp8,
        .affine8 => .affine8,
    };
    return dispatchByVariant(bank_src, spec.sc.dtype, v.dims, dev, cache, enc, v.ticket(), spec.w, spec.sc, spec.bi, spec.q, spec.s);
}

// ── Host Comptime ABI & Negative Contract Tests ──

test "quant/hint8_convert: comptime ABI slots and invSqrt bit constants" {
    @setEvalBranchQuota(200_000);
    try std.testing.expectEqual(@as(u32, 0x3D800000), @as(u32, @bitCast(@as(f32, @floatCast(1.0 / @sqrt(@as(f64, 256.0)))))));
    try std.testing.expectEqual(@as(u32, 0x3DB504F3), @as(u32, @bitCast(@as(f32, @floatCast(1.0 / @sqrt(@as(f64, 128.0)))))));
    try std.testing.expectEqual(@as(u32, 0x3E000000), @as(u32, @bitCast(@as(f32, @floatCast(1.0 / @sqrt(@as(f64, 64.0)))))));

    const r_nv = graphs.graph_quant_convert_nvfp4_row_h256.single;
    try std.testing.expectEqual(@as(u32, 0), comptime common.bufSlot(r_nv, "w"));
    try std.testing.expectEqual(@as(u32, 1), comptime common.bufSlot(r_nv, "sc"));
    try std.testing.expectEqual(@as(u32, 2), comptime common.bufSlot(r_nv, "q"));
    try std.testing.expectEqual(@as(u32, 3), comptime common.bufSlot(r_nv, "s"));
    try std.testing.expectEqual(@as(u32, 4), comptime common.paramsSlot(r_nv));

    const r_a8 = graphs.graph_quant_convert_affine8_bf16_block_h256.single;
    try std.testing.expectEqual(@as(u32, 0), comptime common.bufSlot(r_a8, "w"));
    try std.testing.expectEqual(@as(u32, 1), comptime common.bufSlot(r_a8, "sc"));
    try std.testing.expectEqual(@as(u32, 2), comptime common.bufSlot(r_a8, "bi"));
    try std.testing.expectEqual(@as(u32, 3), comptime common.bufSlot(r_a8, "q"));
    try std.testing.expectEqual(@as(u32, 4), comptime common.bufSlot(r_a8, "s"));
    try std.testing.expectEqual(@as(u32, 5), comptime common.paramsSlot(r_a8));

    const f1152 = linearFormat(1152, .block).?;
    try std.testing.expectEqual(@as(u32, 128), f1152.h);
    try std.testing.expectEqual(ConvertScaleKind.block, f1152.scale);
    const f256 = linearFormat(256, .block).?;
    try std.testing.expectEqual(@as(u32, 256), f256.h);
    try std.testing.expectEqual(ConvertScaleKind.row, f256.scale);
    try std.testing.expect(linearFormat(32, .block) == null);
    try std.testing.expect(linearFormat(96, .row) == null);

    // Exhaustively verify branchless `mulhi(k0, computeGroupDivMul(g)) == k0 / g` over k0 < 65536.
    const test_gs = [_]u32{ 16, 24, 32, 48, 64, 96, 128, 192, 256, 512, 4096, 65536 };
    for (test_gs) |g| {
        const m = computeGroupDivMul(g);
        var k0: u32 = 0;
        while (k0 < MAX_K) : (k0 += 1) {
            const q: u32 = @intCast((@as(u64, k0) * @as(u64, m)) >> 32);
            try std.testing.expectEqual(k0 / g, q);
        }
    }
}

test "quant/hint8_convert: fail-closed contract refusals (bank and linear)" {
    // 1. Bank NVFP4 happy path & wrong H refusal.
    const ok_nv_f: op_contract.Facts(ConvertArg) = .init(.{
        .w = common.makeFakeFacts(&.{ 2, 4, 64 }, .uint32, 1),
        .sc = common.makeFakeFacts(&.{ 2, 4, 32 }, .uint8, 2),
        .bi = null,
        .q = common.makeFakeFacts(&.{ 2, 4, 512 }, .int8, 3),
        .s = common.makeFakeFacts(&.{ 2, 4 }, .float32, 4),
    });
    const ok_nv = try op_contract.validate(&CONVERT_BANK_CONTRACT, .metal, &ok_nv_f, .{ .source = .nvfp4, .h = 256 });
    try std.testing.expectEqual(@as(u32, 8), ok_nv.dims.n_rows);
    try std.testing.expectEqual(@as(u32, 512), ok_nv.dims.k_dim);
    try std.testing.expect(ok_nv.dims.use_row_core);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&CONVERT_BANK_CONTRACT, .metal, &ok_nv_f, .{ .source = .nvfp4, .h = 32 }));

    // 2. Affine-8 refuses float32 scales fail-closed.
    const bad_f32: op_contract.Facts(ConvertArg) = .init(.{
        .w = common.makeFakeFacts(&.{ 8, 128 }, .uint32, 10),
        .sc = common.makeFakeFacts(&.{ 8, 16 }, .float32, 11),
        .bi = null,
        .q = common.makeFakeFacts(&.{ 8, 512 }, .int8, 12),
        .s = common.makeFakeFacts(&.{ 2, 8 }, .float32, 13),
    });
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&CONVERT_LINEAR_CONTRACT, .metal, &bad_f32, .{ .source = .affine8, .layout = .block, .group_size = 32 }));

    // 3. Affine-8 bf16 valid linear block vs bad group size.
    const ok_lin_f: op_contract.Facts(ConvertArg) = .init(.{
        .w = common.makeFakeFacts(&.{ 8, 128 }, .uint32, 10),
        .sc = common.makeFakeFacts(&.{ 8, 16 }, .bfloat16, 14),
        .bi = null,
        .q = common.makeFakeFacts(&.{ 8, 512 }, .int8, 12),
        .s = common.makeFakeFacts(&.{ 2, 8 }, .float32, 13),
    });
    const ok_lin = try op_contract.validate(&CONVERT_LINEAR_CONTRACT, .metal, &ok_lin_f, .{ .source = .affine8, .layout = .block, .group_size = 32 });
    try std.testing.expect(!ok_lin.dims.use_row_core);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&CONVERT_LINEAR_CONTRACT, .metal, &ok_lin_f, .{ .source = .affine8, .layout = .block, .group_size = 20 }));

    // 4. MXFP8 linear refuses bias and group_size != 32.
    const bad_mx_g: op_contract.Facts(ConvertArg) = .init(.{
        .w = common.makeFakeFacts(&.{ 8, 128 }, .uint32, 10),
        .sc = common.makeFakeFacts(&.{ 8, 8 }, .uint8, 15),
        .bi = null,
        .q = common.makeFakeFacts(&.{ 8, 512 }, .int8, 12),
        .s = common.makeFakeFacts(&.{8}, .float32, 16),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&CONVERT_LINEAR_CONTRACT, .metal, &bad_mx_g, .{ .source = .mxfp8, .layout = .row, .group_size = 64 }));

    const bad_mx_bi: op_contract.Facts(ConvertArg) = .init(.{
        .w = common.makeFakeFacts(&.{ 8, 128 }, .uint32, 10),
        .sc = common.makeFakeFacts(&.{ 8, 16 }, .uint8, 15),
        .bi = common.makeFakeFacts(&.{ 8, 16 }, .bfloat16, 14),
        .q = common.makeFakeFacts(&.{ 8, 512 }, .int8, 12),
        .s = common.makeFakeFacts(&.{8}, .float32, 16),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&CONVERT_LINEAR_CONTRACT, .metal, &bad_mx_bi, .{ .source = .mxfp8, .layout = .row, .group_size = 32 }));

    // 5. Aliasing refusal (`q` shares buffer id 10 with `w`).
    const aliased: op_contract.Facts(ConvertArg) = .init(.{
        .w = common.makeFakeFacts(&.{ 8, 128 }, .uint32, 10),
        .sc = common.makeFakeFacts(&.{ 8, 16 }, .bfloat16, 14),
        .bi = null,
        .q = common.makeFakeFacts(&.{ 8, 512 }, .int8, 10),
        .s = common.makeFakeFacts(&.{ 2, 8 }, .float32, 13),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&CONVERT_LINEAR_CONTRACT, .metal, &aliased, .{ .source = .affine8, .layout = .block, .group_size = 32 }));
}
