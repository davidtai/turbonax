// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `MlxGemmNtCore`:
//!   y[M, N] (f32) = a[M, K] (TA) . b[N, K]^T (TB), MMA in `mma_dtype`, accumulators rounded
//!   to `out_round` and widened back to f32, optional BK-block accumulation (`blocked`).
//! Bit-identical to `src/mlx_gemm/mlx_gemm_{loop,nt}.metal` (`turbonax.mlx_gemm.launch`).

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const BM: u32 = graphs.MLX_GEMM_BM; // 64
pub const BN: u32 = graphs.MLX_GEMM_BN; // 128
pub const BK: u32 = graphs.MLX_GEMM_BK; // 256
pub const WM: u32 = graphs.MLX_GEMM_WM; // 2
pub const WN: u32 = graphs.MLX_GEMM_WN; // 4
pub const SWZ: u32 = graphs.MLX_GEMM_SWZ; // 1
pub const TG_THREADS: u32 = graphs.MLX_GEMM_TG_THREADS; // 256

pub const Tile = struct { bm: u16, bn: u16, bk: u16, wm: u8, wn: u8, swz: u8 };
pub const default_tile: Tile = .{ .bm = BM, .bn = BN, .bk = BK, .wm = WM, .wn = WN, .swz = SWZ };

pub fn admitted(t: Tile) bool {
    if (t.wm == 0 or t.wn == 0 or t.bm % t.wm != 0 or t.bn % t.wn != 0) return false;
    const sm = t.bm / t.wm;
    const sn = t.bn / t.wn;
    return sm % 16 == 0 and sn % 32 == 0 and t.bk % 32 == 0 and t.bk > 0 and @as(u32, t.wm) * t.wn * 32 <= 1024 and t.swz <= 4;
}

pub fn mlxRegular(m: u32, n: u32, k: u32) bool {
    const mx = @max(m, n);
    return !(k >= 3 * mx or (mx <= 1024 and k > 2 * mx));
}

pub const MlxGemmNtSpec = struct {
    /// LHS `[M, K]` (bf16 | f16 | f32), row-contiguous.
    a: qs.Tensor,
    /// RHS `[N, K]` (bf16 | f16 | f32), row-contiguous.
    b: qs.Tensor,
    /// Output `[M, N]` float32, row-contiguous.
    y: qs.Tensor,
    /// MMA arithmetic dtype (`bfloat16`, `float16`, or `float32`).
    mma_dtype: qs.DType,
    /// Post-loop accumulator rounding dtype (`float32`, `bfloat16`, or `float16`), widened to f32.
    out_round: qs.DType = .float32,
    /// Sum each BK=256 block into a local tile before adding to the running accumulator (`KBLK`).
    blocked: bool = false,
};

pub const MlxGemmArg = enum(u8) { a, b, y };

pub const MlxGemmDims = struct {
    m_rows: u32,
    n_cols: u32,
    k_dim: u32,
    a_dtype: qs.DType,
    b_dtype: qs.DType,
    mma_dtype: qs.DType,
    out_round_mode: u32,
    blocked: bool,
};

pub const MlxGemmCheckParams = struct {
    mma_dtype: qs.DType,
    out_round: qs.DType,
    blocked: bool,
};

fn outRoundMode(dt: qs.DType) ?u32 {
    return switch (dt) {
        .float32 => 0,
        .bfloat16 => 1,
        .float16 => 2,
        else => null,
    };
}

fn validateMlxGemmDims(
    facts: *const op_contract.Facts(MlxGemmArg),
    cp: MlxGemmCheckParams,
) op_contract.Error!op_contract.Need(MlxGemmArg, MlxGemmDims) {
    const af = facts.get(.a) orelse return error.InvalidShape;
    const bf = facts.get(.b) orelse return error.InvalidShape;
    const yf = facts.get(.y) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(af.shape[0]);
    const k = try op_contract.checkedPosDimU32(af.shape[1]);
    const n = try op_contract.checkedPosDimU32(bf.shape[0]);
    if (bf.shape[1] != af.shape[1]) return error.InvalidShape;
    if (yf.shape[0] != af.shape[0] or yf.shape[1] != bf.shape[0]) return error.InvalidShape;

    const rm = outRoundMode(cp.out_round) orelse return error.InvalidDType;
    if (cp.mma_dtype != .bfloat16 and cp.mma_dtype != .float16 and cp.mma_dtype != .float32) {
        return error.InvalidDType;
    }

    const a_align: usize = if (af.dtype == .float32) 4 else 2;
    const b_align: usize = if (bf.dtype == .float32) 4 else 2;
    if (!op_contract.isByteOffsetAligned(af, a_align) or
        !op_contract.isByteOffsetAligned(bf, b_align) or
        !op_contract.isByteOffsetAligned(yf, 4))
    {
        return error.InvalidShape;
    }

    const a_elems = try op_contract.checkedMulU64(m, k);
    const b_elems = try op_contract.checkedMulU64(n, k);
    const y_elems = try op_contract.checkedMulU64(m, n);

    return .{
        .dims = .{
            .m_rows = m,
            .n_cols = n,
            .k_dim = k,
            .a_dtype = af.dtype,
            .b_dtype = bf.dtype,
            .mma_dtype = cp.mma_dtype,
            .out_round_mode = rm,
            .blocked = cp.blocked,
        },
        .elems = .init(.{
            .a = a_elems,
            .b = b_elems,
            .y = y_elems,
        }),
    };
}

const ALL_MLX_GEMM_KERNELS = [_][:0]const u8{
    fusion_gen.gemm_gather_mlx_nt_bf16_bf16_mma_bf16_single_metal_fn,
    fusion_gen.gemm_gather_mlx_nt_bf16_bf16_mma_bf16_blk_metal_fn,
    fusion_gen.gemm_gather_mlx_nt_bf16_bf16_mma_f32_single_metal_fn,
    fusion_gen.gemm_gather_mlx_nt_bf16_bf16_mma_f32_blk_metal_fn,
    fusion_gen.gemm_gather_mlx_nt_f16_f16_mma_f16_single_metal_fn,
    fusion_gen.gemm_gather_mlx_nt_f16_f16_mma_f16_blk_metal_fn,
    fusion_gen.gemm_gather_mlx_nt_f16_f16_mma_f32_single_metal_fn,
    fusion_gen.gemm_gather_mlx_nt_f16_f16_mma_f32_blk_metal_fn,
    fusion_gen.gemm_gather_mlx_nt_f32_f32_mma_f32_single_metal_fn,
    fusion_gen.gemm_gather_mlx_nt_f32_f32_mma_f32_blk_metal_fn,
    fusion_gen.gemm_gather_mlx_nt_bf16_f32_mma_f32_single_metal_fn,
    fusion_gen.gemm_gather_mlx_nt_bf16_f32_mma_f32_blk_metal_fn,
    fusion_gen.gemm_gather_mlx_nt_f32_bf16_mma_f32_single_metal_fn,
    fusion_gen.gemm_gather_mlx_nt_f32_bf16_mma_f32_blk_metal_fn,
    fusion_gen.gemm_gather_mlx_nt_bf16_f32_mma_bf16_single_metal_fn,
    fusion_gen.gemm_gather_mlx_nt_bf16_f32_mma_bf16_blk_metal_fn,
    fusion_gen.gemm_gather_mlx_nt_f32_bf16_mma_bf16_single_metal_fn,
    fusion_gen.gemm_gather_mlx_nt_f32_bf16_mma_bf16_blk_metal_fn,
    fusion_gen.gemm_gather_mlx_nt_f16_f32_mma_f32_single_metal_fn,
    fusion_gen.gemm_gather_mlx_nt_f16_f32_mma_f32_blk_metal_fn,
    fusion_gen.gemm_gather_mlx_nt_f32_f16_mma_f32_single_metal_fn,
    fusion_gen.gemm_gather_mlx_nt_f32_f16_mma_f32_blk_metal_fn,
    fusion_gen.gemm_gather_mlx_nt_bf16_f16_mma_f32_single_metal_fn,
    fusion_gen.gemm_gather_mlx_nt_bf16_f16_mma_f32_blk_metal_fn,
    fusion_gen.gemm_gather_mlx_nt_f16_bf16_mma_f32_single_metal_fn,
    fusion_gen.gemm_gather_mlx_nt_f16_bf16_mma_f32_blk_metal_fn,
};

const FLOAT_DTYPES = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float16, .float32 });

pub const MLX_GEMM_NT_CONTRACT: op_contract.OpContract(MlxGemmArg, common.Route, MlxGemmCheckParams, MlxGemmDims) = .{
    .args = .init(.{
        .a = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = FLOAT_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .b = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = FLOAT_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &ALL_MLX_GEMM_KERNELS }),
    .dims = validateMlxGemmDims,
};

fn dispatchMlxGemm(
    comptime root: anytype,
    comptime fn_name: [:0]const u8,
    comptime msl_src: []const u8,
    comptime math_mode: qs.types.MathMode,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    ticket: op_contract.DispatchTicket,
    spec: MlxGemmNtSpec,
    dims: MlxGemmDims,
) common.DispatchError!common.DispatchResult {
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fn_name,
        .msl_source = msl_src,
        .math_mode = math_mode,
    };
    var fc: qs.FnConstants = .{};
    try fc.putBool(0, (dims.m_rows % BM) == 0);
    try fc.putBool(1, (dims.n_cols % BN) == 0);
    try fc.putBool(2, (dims.k_dim % BK) == 0);
    try fc.putUint32(3, dims.out_round_mode);
    const pso = try common.compilePipelineFc(dev, cache, bundle, &fc);
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = 0,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < TG_THREADS) return error.OccupancyFloorFailed;

    const p: graphs.MlxGemmNtParams = .{
        .m_rows = dims.m_rows,
        .n_cols = dims.n_cols,
        .k_dim = dims.k_dim,
    };

    const swz_m: u32 = @as(u32, 1) << SWZ;
    const tiles_m = common.ceilDiv(dims.m_rows, BM);
    const tiles_n = common.ceilDiv(dims.n_cols, BN);
    const grid: [3]u32 = .{ tiles_n * swz_m, common.ceilDiv(tiles_m, swz_m), 1 };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    try common.bindPipelineFc(enc, ticket, pso, &fc);
    try enc.setTensorReadOnly(spec.a, comptime common.bufSlot(root, "a"));
    try enc.setTensorReadOnly(spec.b, comptime common.bufSlot(root, "b"));
    try enc.setTensor(spec.y, comptime common.bufSlot(root, "y"));
    try enc.setValue(graphs.MlxGemmNtParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);

    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = metrics,
    };
}

fn dispatchVariant(
    comptime g_single: anytype,
    comptime fn_single: [:0]const u8,
    comptime msl_single: []const u8,
    comptime mm_single: qs.types.MathMode,
    comptime g_blk: anytype,
    comptime fn_blk: [:0]const u8,
    comptime msl_blk: []const u8,
    comptime mm_blk: qs.types.MathMode,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    ticket: op_contract.DispatchTicket,
    spec: MlxGemmNtSpec,
    dims: MlxGemmDims,
) common.DispatchError!common.DispatchResult {
    if (dims.blocked) {
        return dispatchMlxGemm(g_blk.single, fn_blk, msl_blk, mm_blk, dev, cache, enc, ticket, spec, dims);
    }
    return dispatchMlxGemm(g_single.single, fn_single, msl_single, mm_single, dev, cache, enc, ticket, spec, dims);
}

pub fn encodeMlxGemmNt(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: MlxGemmNtSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(MlxGemmArg) = .init(.{
        .a = spec.a.facts(),
        .b = spec.b.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&MLX_GEMM_NT_CONTRACT, .metal, &facts, .{
        .mma_dtype = spec.mma_dtype,
        .out_round = spec.out_round,
        .blocked = spec.blocked,
    });
    const d = v.dims;
    const tk = v.ticket();

    if (d.a_dtype == .bfloat16 and d.b_dtype == .bfloat16) {
        if (d.mma_dtype == .bfloat16) {
            return dispatchVariant(
                graphs.graph_gemm_gather_mlx_nt_bf16_bf16_mma_bf16_single, fusion_gen.gemm_gather_mlx_nt_bf16_bf16_mma_bf16_single_metal_fn, fusion_gen.gemm_gather_mlx_nt_bf16_bf16_mma_bf16_single_metal_msl, fusion_gen.gemm_gather_mlx_nt_bf16_bf16_mma_bf16_single_metal_math_mode,
                graphs.graph_gemm_gather_mlx_nt_bf16_bf16_mma_bf16_blk, fusion_gen.gemm_gather_mlx_nt_bf16_bf16_mma_bf16_blk_metal_fn, fusion_gen.gemm_gather_mlx_nt_bf16_bf16_mma_bf16_blk_metal_msl, fusion_gen.gemm_gather_mlx_nt_bf16_bf16_mma_bf16_blk_metal_math_mode,
                dev, cache, enc, tk, spec, d,
            );
        }
        if (d.mma_dtype == .float32) {
            return dispatchVariant(
                graphs.graph_gemm_gather_mlx_nt_bf16_bf16_mma_f32_single, fusion_gen.gemm_gather_mlx_nt_bf16_bf16_mma_f32_single_metal_fn, fusion_gen.gemm_gather_mlx_nt_bf16_bf16_mma_f32_single_metal_msl, fusion_gen.gemm_gather_mlx_nt_bf16_bf16_mma_f32_single_metal_math_mode,
                graphs.graph_gemm_gather_mlx_nt_bf16_bf16_mma_f32_blk, fusion_gen.gemm_gather_mlx_nt_bf16_bf16_mma_f32_blk_metal_fn, fusion_gen.gemm_gather_mlx_nt_bf16_bf16_mma_f32_blk_metal_msl, fusion_gen.gemm_gather_mlx_nt_bf16_bf16_mma_f32_blk_metal_math_mode,
                dev, cache, enc, tk, spec, d,
            );
        }
        return error.InvalidDType;
    }
    if (d.a_dtype == .float16 and d.b_dtype == .float16) {
        if (d.mma_dtype == .float16) {
            return dispatchVariant(
                graphs.graph_gemm_gather_mlx_nt_f16_f16_mma_f16_single, fusion_gen.gemm_gather_mlx_nt_f16_f16_mma_f16_single_metal_fn, fusion_gen.gemm_gather_mlx_nt_f16_f16_mma_f16_single_metal_msl, fusion_gen.gemm_gather_mlx_nt_f16_f16_mma_f16_single_metal_math_mode,
                graphs.graph_gemm_gather_mlx_nt_f16_f16_mma_f16_blk, fusion_gen.gemm_gather_mlx_nt_f16_f16_mma_f16_blk_metal_fn, fusion_gen.gemm_gather_mlx_nt_f16_f16_mma_f16_blk_metal_msl, fusion_gen.gemm_gather_mlx_nt_f16_f16_mma_f16_blk_metal_math_mode,
                dev, cache, enc, tk, spec, d,
            );
        }
        if (d.mma_dtype == .float32) {
            return dispatchVariant(
                graphs.graph_gemm_gather_mlx_nt_f16_f16_mma_f32_single, fusion_gen.gemm_gather_mlx_nt_f16_f16_mma_f32_single_metal_fn, fusion_gen.gemm_gather_mlx_nt_f16_f16_mma_f32_single_metal_msl, fusion_gen.gemm_gather_mlx_nt_f16_f16_mma_f32_single_metal_math_mode,
                graphs.graph_gemm_gather_mlx_nt_f16_f16_mma_f32_blk, fusion_gen.gemm_gather_mlx_nt_f16_f16_mma_f32_blk_metal_fn, fusion_gen.gemm_gather_mlx_nt_f16_f16_mma_f32_blk_metal_msl, fusion_gen.gemm_gather_mlx_nt_f16_f16_mma_f32_blk_metal_math_mode,
                dev, cache, enc, tk, spec, d,
            );
        }
        return error.InvalidDType;
    }
    if (d.a_dtype == .float32 and d.b_dtype == .float32) {
        if (d.mma_dtype != .float32) return error.InvalidDType;
        return dispatchVariant(
            graphs.graph_gemm_gather_mlx_nt_f32_f32_mma_f32_single, fusion_gen.gemm_gather_mlx_nt_f32_f32_mma_f32_single_metal_fn, fusion_gen.gemm_gather_mlx_nt_f32_f32_mma_f32_single_metal_msl, fusion_gen.gemm_gather_mlx_nt_f32_f32_mma_f32_single_metal_math_mode,
            graphs.graph_gemm_gather_mlx_nt_f32_f32_mma_f32_blk, fusion_gen.gemm_gather_mlx_nt_f32_f32_mma_f32_blk_metal_fn, fusion_gen.gemm_gather_mlx_nt_f32_f32_mma_f32_blk_metal_msl, fusion_gen.gemm_gather_mlx_nt_f32_f32_mma_f32_blk_metal_math_mode,
            dev, cache, enc, tk, spec, d,
        );
    }
    if (d.a_dtype == .bfloat16 and d.b_dtype == .float32) {
        if (d.mma_dtype == .float32) {
            return dispatchVariant(
                graphs.graph_gemm_gather_mlx_nt_bf16_f32_mma_f32_single, fusion_gen.gemm_gather_mlx_nt_bf16_f32_mma_f32_single_metal_fn, fusion_gen.gemm_gather_mlx_nt_bf16_f32_mma_f32_single_metal_msl, fusion_gen.gemm_gather_mlx_nt_bf16_f32_mma_f32_single_metal_math_mode,
                graphs.graph_gemm_gather_mlx_nt_bf16_f32_mma_f32_blk, fusion_gen.gemm_gather_mlx_nt_bf16_f32_mma_f32_blk_metal_fn, fusion_gen.gemm_gather_mlx_nt_bf16_f32_mma_f32_blk_metal_msl, fusion_gen.gemm_gather_mlx_nt_bf16_f32_mma_f32_blk_metal_math_mode,
                dev, cache, enc, tk, spec, d,
            );
        }
        if (d.mma_dtype == .bfloat16) {
            return dispatchVariant(
                graphs.graph_gemm_gather_mlx_nt_bf16_f32_mma_bf16_single, fusion_gen.gemm_gather_mlx_nt_bf16_f32_mma_bf16_single_metal_fn, fusion_gen.gemm_gather_mlx_nt_bf16_f32_mma_bf16_single_metal_msl, fusion_gen.gemm_gather_mlx_nt_bf16_f32_mma_bf16_single_metal_math_mode,
                graphs.graph_gemm_gather_mlx_nt_bf16_f32_mma_bf16_blk, fusion_gen.gemm_gather_mlx_nt_bf16_f32_mma_bf16_blk_metal_fn, fusion_gen.gemm_gather_mlx_nt_bf16_f32_mma_bf16_blk_metal_msl, fusion_gen.gemm_gather_mlx_nt_bf16_f32_mma_bf16_blk_metal_math_mode,
                dev, cache, enc, tk, spec, d,
            );
        }
        return error.InvalidDType;
    }
    if (d.a_dtype == .float32 and d.b_dtype == .bfloat16) {
        if (d.mma_dtype == .float32) {
            return dispatchVariant(
                graphs.graph_gemm_gather_mlx_nt_f32_bf16_mma_f32_single, fusion_gen.gemm_gather_mlx_nt_f32_bf16_mma_f32_single_metal_fn, fusion_gen.gemm_gather_mlx_nt_f32_bf16_mma_f32_single_metal_msl, fusion_gen.gemm_gather_mlx_nt_f32_bf16_mma_f32_single_metal_math_mode,
                graphs.graph_gemm_gather_mlx_nt_f32_bf16_mma_f32_blk, fusion_gen.gemm_gather_mlx_nt_f32_bf16_mma_f32_blk_metal_fn, fusion_gen.gemm_gather_mlx_nt_f32_bf16_mma_f32_blk_metal_msl, fusion_gen.gemm_gather_mlx_nt_f32_bf16_mma_f32_blk_metal_math_mode,
                dev, cache, enc, tk, spec, d,
            );
        }
        if (d.mma_dtype == .bfloat16) {
            return dispatchVariant(
                graphs.graph_gemm_gather_mlx_nt_f32_bf16_mma_bf16_single, fusion_gen.gemm_gather_mlx_nt_f32_bf16_mma_bf16_single_metal_fn, fusion_gen.gemm_gather_mlx_nt_f32_bf16_mma_bf16_single_metal_msl, fusion_gen.gemm_gather_mlx_nt_f32_bf16_mma_bf16_single_metal_math_mode,
                graphs.graph_gemm_gather_mlx_nt_f32_bf16_mma_bf16_blk, fusion_gen.gemm_gather_mlx_nt_f32_bf16_mma_bf16_blk_metal_fn, fusion_gen.gemm_gather_mlx_nt_f32_bf16_mma_bf16_blk_metal_msl, fusion_gen.gemm_gather_mlx_nt_f32_bf16_mma_bf16_blk_metal_math_mode,
                dev, cache, enc, tk, spec, d,
            );
        }
        return error.InvalidDType;
    }
    if (d.a_dtype == .float16 and d.b_dtype == .float32 and d.mma_dtype == .float32) {
        return dispatchVariant(
            graphs.graph_gemm_gather_mlx_nt_f16_f32_mma_f32_single, fusion_gen.gemm_gather_mlx_nt_f16_f32_mma_f32_single_metal_fn, fusion_gen.gemm_gather_mlx_nt_f16_f32_mma_f32_single_metal_msl, fusion_gen.gemm_gather_mlx_nt_f16_f32_mma_f32_single_metal_math_mode,
            graphs.graph_gemm_gather_mlx_nt_f16_f32_mma_f32_blk, fusion_gen.gemm_gather_mlx_nt_f16_f32_mma_f32_blk_metal_fn, fusion_gen.gemm_gather_mlx_nt_f16_f32_mma_f32_blk_metal_msl, fusion_gen.gemm_gather_mlx_nt_f16_f32_mma_f32_blk_metal_math_mode,
            dev, cache, enc, tk, spec, d,
        );
    }
    if (d.a_dtype == .float32 and d.b_dtype == .float16 and d.mma_dtype == .float32) {
        return dispatchVariant(
            graphs.graph_gemm_gather_mlx_nt_f32_f16_mma_f32_single, fusion_gen.gemm_gather_mlx_nt_f32_f16_mma_f32_single_metal_fn, fusion_gen.gemm_gather_mlx_nt_f32_f16_mma_f32_single_metal_msl, fusion_gen.gemm_gather_mlx_nt_f32_f16_mma_f32_single_metal_math_mode,
            graphs.graph_gemm_gather_mlx_nt_f32_f16_mma_f32_blk, fusion_gen.gemm_gather_mlx_nt_f32_f16_mma_f32_blk_metal_fn, fusion_gen.gemm_gather_mlx_nt_f32_f16_mma_f32_blk_metal_msl, fusion_gen.gemm_gather_mlx_nt_f32_f16_mma_f32_blk_metal_math_mode,
            dev, cache, enc, tk, spec, d,
        );
    }
    if (d.a_dtype == .bfloat16 and d.b_dtype == .float16 and d.mma_dtype == .float32) {
        return dispatchVariant(
            graphs.graph_gemm_gather_mlx_nt_bf16_f16_mma_f32_single, fusion_gen.gemm_gather_mlx_nt_bf16_f16_mma_f32_single_metal_fn, fusion_gen.gemm_gather_mlx_nt_bf16_f16_mma_f32_single_metal_msl, fusion_gen.gemm_gather_mlx_nt_bf16_f16_mma_f32_single_metal_math_mode,
            graphs.graph_gemm_gather_mlx_nt_bf16_f16_mma_f32_blk, fusion_gen.gemm_gather_mlx_nt_bf16_f16_mma_f32_blk_metal_fn, fusion_gen.gemm_gather_mlx_nt_bf16_f16_mma_f32_blk_metal_msl, fusion_gen.gemm_gather_mlx_nt_bf16_f16_mma_f32_blk_metal_math_mode,
            dev, cache, enc, tk, spec, d,
        );
    }
    if (d.a_dtype == .float16 and d.b_dtype == .bfloat16 and d.mma_dtype == .float32) {
        return dispatchVariant(
            graphs.graph_gemm_gather_mlx_nt_f16_bf16_mma_f32_single, fusion_gen.gemm_gather_mlx_nt_f16_bf16_mma_f32_single_metal_fn, fusion_gen.gemm_gather_mlx_nt_f16_bf16_mma_f32_single_metal_msl, fusion_gen.gemm_gather_mlx_nt_f16_bf16_mma_f32_single_metal_math_mode,
            graphs.graph_gemm_gather_mlx_nt_f16_bf16_mma_f32_blk, fusion_gen.gemm_gather_mlx_nt_f16_bf16_mma_f32_blk_metal_fn, fusion_gen.gemm_gather_mlx_nt_f16_bf16_mma_f32_blk_metal_msl, fusion_gen.gemm_gather_mlx_nt_f16_bf16_mma_f32_blk_metal_math_mode,
            dev, cache, enc, tk, spec, d,
        );
    }
    return error.InvalidDType;
}

test "gemm_gather/mlx_gemm: tile admission, mlxRegular, and contract validation" {
    try std.testing.expect(admitted(default_tile));
    try std.testing.expect(!admitted(.{ .bm = 48, .bn = 128, .bk = 256, .wm = 2, .wn = 4, .swz = 1 }));
    try std.testing.expect(mlxRegular(2048, 384, 5120));
    try std.testing.expect(!mlxRegular(40, 384, 5120));

    const ok_f: op_contract.Facts(MlxGemmArg) = .init(.{
        .a = common.makeFakeFacts(&.{ 40, 5120 }, .bfloat16, 1),
        .b = common.makeFakeFacts(&.{ 384, 5120 }, .bfloat16, 2),
        .y = common.makeFakeFacts(&.{ 40, 384 }, .float32, 3),
    });
    const ok = try op_contract.validate(&MLX_GEMM_NT_CONTRACT, .metal, &ok_f, .{ .mma_dtype = .float32, .out_round = .float32, .blocked = false });
    try std.testing.expectEqual(@as(u32, 40), ok.dims.m_rows);
    try std.testing.expectEqual(@as(u32, 384), ok.dims.n_cols);
    try std.testing.expectEqual(@as(u32, 5120), ok.dims.k_dim);

    // K mismatch refused.
    const bad_k: op_contract.Facts(MlxGemmArg) = .init(.{
        .a = common.makeFakeFacts(&.{ 40, 5120 }, .bfloat16, 1),
        .b = common.makeFakeFacts(&.{ 384, 4096 }, .bfloat16, 2),
        .y = common.makeFakeFacts(&.{ 40, 384 }, .float32, 3),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&MLX_GEMM_NT_CONTRACT, .metal, &bad_k, .{ .mma_dtype = .bfloat16, .out_round = .bfloat16, .blocked = true }));

    // Non-f32 output refused.
    const bad_y: op_contract.Facts(MlxGemmArg) = .init(.{
        .a = common.makeFakeFacts(&.{ 40, 5120 }, .bfloat16, 1),
        .b = common.makeFakeFacts(&.{ 384, 5120 }, .bfloat16, 2),
        .y = common.makeFakeFacts(&.{ 40, 384 }, .bfloat16, 3),
    });
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&MLX_GEMM_NT_CONTRACT, .metal, &bad_y, .{ .mma_dtype = .bfloat16, .out_round = .bfloat16, .blocked = false }));
}
