// SPDX-License-Identifier: Apache-2.0
//! Fail-closed OpContract dispatchers for lossy 2-bit group-128 INT8 prefill:
//!   - `encodeQmm2bInt8Quant` (`Qmm2bInt8QuantCore`)
//!   - `encodeQmm2bInt8Rotq`  (`Qmm2bInt8RotqCore`, fused 1024-block RHT)
//!   - `encodeQmm2bInt8Gemm`  (`Qmm2bInt8GemmCore`)

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");

const op_contract = qs.op_contract;

pub const Qmm2bQuantParams = graphs.Qmm2bQuantParams;
pub const Qmm2bGemmParams = graphs.Qmm2bGemmParams;
pub const MIN_ROWS: u32 = 64;
pub const GS: u32 = 128;

pub const DispatchResult = struct {
    grid: [3]u32,
    tg: [3]u32,
    max_tg_threads: u32,
    bundle_index: usize,
};

pub const DispatchError = error{
    OccupancyFloorViolated,
} || op_contract.Error || qs.Error;

const Route = enum(u8) { metal };
const F16_OR_BF16 = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float16 });

fn slotIndex(comptime root: fusion.tree.Root, comptime name: []const u8) u32 {
    return comptime blk: {
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        for (abi.buffers) |b| if (std.mem.eql(u8, b.name, name)) break :blk b.index;
        @compileError("missing buffer slot: " ++ name);
    };
}

fn paramsSlot(comptime root: fusion.tree.Root) u32 {
    return comptime fusion.params.deriveRootAbiLayout(root, .metal).params_buffer_index;
}

fn makeBundle(comptime name: []const u8) qs.KernelBundle {
    return .{
        .fn_name_z = @field(gen, name ++ "_metal_fn"),
        .msl_source = @field(gen, name ++ "_metal_msl"),
        .math_mode = @field(gen, name ++ "_metal_math_mode"),
    };
}

pub fn allServedBundles() []const qs.KernelBundle {
    const S = struct {
        const list = [_]qs.KernelBundle{
            makeBundle("qmm_2b_int8_quant_f16"),
            makeBundle("qmm_2b_int8_quant_bf16"),
            makeBundle("qmm_2b_int8_rotq_f16"),
            makeBundle("qmm_2b_int8_rotq_bf16"),
            makeBundle("qmm_2b_int8_gemm_stf16_gen_f16"),
            makeBundle("qmm_2b_int8_gemm_stf16_neg_f16"),
            makeBundle("qmm_2b_int8_gemm_stf16_gen_bf16"),
            makeBundle("qmm_2b_int8_gemm_stf16_neg_bf16"),
            makeBundle("qmm_2b_int8_gemm_stbf16_gen_f16"),
            makeBundle("qmm_2b_int8_gemm_stbf16_neg_f16"),
            makeBundle("qmm_2b_int8_gemm_stbf16_gen_bf16"),
            makeBundle("qmm_2b_int8_gemm_stbf16_neg_bf16"),
        };
    };
    return &S.list;
}

/// Host helper: transposes `[N, K/128]` raw 16-bit scale/bias table to group-major `[K/128, N]`.
pub fn transposeScalesHost(src: []const u16, dst: []u16, n: usize, kg: usize) void {
    std.debug.assert(src.len == n * kg and dst.len == n * kg);
    for (0..n) |row| {
        for (0..kg) |g| {
            dst[g * n + row] = src[row * kg + g];
        }
    }
}

// ── 1. Quantize rows ────────────────────────────────────────────────────────

pub const QuantSpec = struct {
    x_in: qs.Tensor,
    xq_out: qs.Tensor,
    ascale_out: qs.Tensor,
    rsum_out: qs.Tensor,
};

const QuantArg = enum(u8) { x_in, xq_out, ascale_out, rsum_out };
const QuantDims = struct { m_live: u32, m_pad: u32, k: u32, is_f16: bool };

fn validateQuant(facts: *const op_contract.Facts(QuantArg), _: void) op_contract.Error!op_contract.Need(QuantArg, QuantDims) {
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const xqf = facts.get(.xq_out) orelse return error.InvalidShape;
    const af = facts.get(.ascale_out) orelse return error.InvalidShape;
    const rf = facts.get(.rsum_out) orelse return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(xf, 2) or
        !op_contract.isByteOffsetAligned(af, 4) or
        !op_contract.isByteOffsetAligned(rf, 4))
    {
        return error.InvalidShape;
    }

    const m_live = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const m_pad = try op_contract.checkedPosDimU32(xqf.shape[0]);
    if ((k % GS) != 0 or m_pad < m_live) return error.InvalidShape;
    const kg = k / GS;
    if (xqf.shape[1] != k) return error.InvalidShape;
    if (af.shape[0] != m_pad or af.shape[1] != kg) return error.InvalidShape;
    if (rf.shape[0] != m_pad or rf.shape[1] != kg) return error.InvalidShape;

    return .{
        .dims = .{ .m_live = m_live, .m_pad = m_pad, .k = k, .is_f16 = xf.dtype == .float16 },
        .elems = .init(.{
            .x_in = try op_contract.checkedMulU64(m_live, k),
            .xq_out = try op_contract.checkedMulU64(m_pad, k),
            .ascale_out = try op_contract.checkedMulU64(m_pad, kg),
            .rsum_out = try op_contract.checkedMulU64(m_pad, kg),
        }),
    };
}

const QUANT_CONTRACT: op_contract.OpContract(QuantArg, Route, void, QuantDims) = .{
    .args = .init(.{
        .x_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = F16_OR_BF16, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xq_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ascale_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .rsum_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        gen.qmm_2b_int8_quant_f16_metal_fn,
        gen.qmm_2b_int8_quant_bf16_metal_fn,
    } }),
    .dims = validateQuant,
};

pub fn encodeQmm2bInt8Quant(
    dev: qs.Device,
    pcache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: QuantSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(QuantArg) = .init(.{
        .x_in = spec.x_in.facts(),
        .xq_out = spec.xq_out.facts(),
        .ascale_out = spec.ascale_out.facts(),
        .rsum_out = spec.rsum_out.facts(),
    });
    const v = try op_contract.validate(&QUANT_CONTRACT, .metal, &facts, {});
    const bundle_idx: usize = if (v.dims.is_f16) 0 else 1;
    const pso = try pcache.getOrCompileBundle(dev, allServedBundles()[bundle_idx]);
    if (pso.max_tg_threads < 32) return error.OccupancyFloorViolated;

    const root = graphs.graph_qmm_2b_int8_quant_f16.single;
    const p: Qmm2bQuantParams = .{ .m_live = v.dims.m_live, .m_pad = v.dims.m_pad, .k_dim = v.dims.k };
    const grid: [3]u32 = .{ v.dims.k / GS, v.dims.m_pad, 1 };
    const tg: [3]u32 = .{ 32, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x_in, comptime slotIndex(root, "x_in"));
    try enc.setTensor(spec.xq_out, comptime slotIndex(root, "xq_out"));
    try enc.setTensor(spec.ascale_out, comptime slotIndex(root, "ascale_out"));
    try enc.setTensor(spec.rsum_out, comptime slotIndex(root, "rsum_out"));
    try enc.setValue(Qmm2bQuantParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads, .bundle_index = bundle_idx };
}

// ── 2. Fused 1024-block RHT + quantize rows ─────────────────────────────────

pub const RotqSpec = struct {
    x_in: qs.Tensor,
    signs: qs.Tensor,
    xq_out: qs.Tensor,
    ascale_out: qs.Tensor,
    rsum_out: qs.Tensor,
};

const RotqArg = enum(u8) { x_in, signs, xq_out, ascale_out, rsum_out };

fn validateRotq(facts: *const op_contract.Facts(RotqArg), _: void) op_contract.Error!op_contract.Need(RotqArg, QuantDims) {
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const sgf = facts.get(.signs) orelse return error.InvalidShape;
    const xqf = facts.get(.xq_out) orelse return error.InvalidShape;
    const af = facts.get(.ascale_out) orelse return error.InvalidShape;
    const rf = facts.get(.rsum_out) orelse return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(xf, 2) or
        !op_contract.isByteOffsetAligned(sgf, 4) or
        !op_contract.isByteOffsetAligned(af, 4) or
        !op_contract.isByteOffsetAligned(rf, 4))
    {
        return error.InvalidShape;
    }

    const m_live = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const m_pad = try op_contract.checkedPosDimU32(xqf.shape[0]);
    if ((k % 1024) != 0 or m_pad < m_live) return error.InvalidShape;
    if (sgf.shape[0] != k) return error.InvalidShape;
    const kg = k / GS;
    if (xqf.shape[1] != k) return error.InvalidShape;
    if (af.shape[0] != m_pad or af.shape[1] != kg) return error.InvalidShape;
    if (rf.shape[0] != m_pad or rf.shape[1] != kg) return error.InvalidShape;

    return .{
        .dims = .{ .m_live = m_live, .m_pad = m_pad, .k = k, .is_f16 = xf.dtype == .float16 },
        .elems = .init(.{
            .x_in = try op_contract.checkedMulU64(m_live, k),
            .signs = k,
            .xq_out = try op_contract.checkedMulU64(m_pad, k),
            .ascale_out = try op_contract.checkedMulU64(m_pad, kg),
            .rsum_out = try op_contract.checkedMulU64(m_pad, kg),
        }),
    };
}

const ROTQ_CONTRACT: op_contract.OpContract(RotqArg, Route, void, QuantDims) = .{
    .args = .init(.{
        .x_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = F16_OR_BF16, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .signs = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xq_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ascale_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .rsum_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        gen.qmm_2b_int8_rotq_f16_metal_fn,
        gen.qmm_2b_int8_rotq_bf16_metal_fn,
    } }),
    .dims = validateRotq,
};

pub fn encodeQmm2bInt8Rotq(
    dev: qs.Device,
    pcache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: RotqSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(RotqArg) = .init(.{
        .x_in = spec.x_in.facts(),
        .signs = spec.signs.facts(),
        .xq_out = spec.xq_out.facts(),
        .ascale_out = spec.ascale_out.facts(),
        .rsum_out = spec.rsum_out.facts(),
    });
    const v = try op_contract.validate(&ROTQ_CONTRACT, .metal, &facts, {});
    const bundle_idx: usize = if (v.dims.is_f16) 2 else 3;
    const pso = try pcache.getOrCompileBundle(dev, allServedBundles()[bundle_idx]);
    if (pso.max_tg_threads < 128) return error.OccupancyFloorViolated;

    const root = graphs.graph_qmm_2b_int8_rotq_f16.single;
    const p: Qmm2bQuantParams = .{ .m_live = v.dims.m_live, .m_pad = v.dims.m_pad, .k_dim = v.dims.k };
    const grid: [3]u32 = .{ v.dims.k / 1024, v.dims.m_pad, 1 };
    const tg: [3]u32 = .{ 128, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x_in, comptime slotIndex(root, "x_in"));
    try enc.setTensorReadOnly(spec.signs, comptime slotIndex(root, "signs"));
    try enc.setTensor(spec.xq_out, comptime slotIndex(root, "xq_out"));
    try enc.setTensor(spec.ascale_out, comptime slotIndex(root, "ascale_out"));
    try enc.setTensor(spec.rsum_out, comptime slotIndex(root, "rsum_out"));
    try enc.setValue(Qmm2bQuantParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads, .bundle_index = bundle_idx };
}

// ── 3. Lossy 2-bit INT8 GEMM ────────────────────────────────────────────────

pub const GemmSpec = struct {
    xq_in: qs.Tensor,
    w_q: qs.Tensor,
    scales_t: qs.Tensor,
    biases_t: qs.Tensor,
    ascale_in: qs.Tensor,
    rsum_in: qs.Tensor,
    y_out: qs.Tensor,
    bneg: bool = false,
};

const GemmArg = enum(u8) { xq_in, w_q, scales_t, biases_t, ascale_in, rsum_in, y_out };
const GemmDims = struct { m_pad: u32, n: u32, k: u32, st_f16: bool, out_f16: bool, full_n: bool };

fn validateGemm(facts: *const op_contract.Facts(GemmArg), _: void) op_contract.Error!op_contract.Need(GemmArg, GemmDims) {
    const xqf = facts.get(.xq_in) orelse return error.InvalidShape;
    const wf = facts.get(.w_q) orelse return error.InvalidShape;
    const sf = facts.get(.scales_t) orelse return error.InvalidShape;
    const bf = facts.get(.biases_t) orelse return error.InvalidShape;
    const af = facts.get(.ascale_in) orelse return error.InvalidShape;
    const rf = facts.get(.rsum_in) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;

    const m_pad = try op_contract.checkedPosDimU32(xqf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xqf.shape[1]);
    const n = try op_contract.checkedPosDimU32(wf.shape[0]);
    if ((m_pad % 32) != 0 or (k % GS) != 0) return error.InvalidShape;
    const full_n = (n % 128) == 0;
    // `w_q` uses `device uint4*` (16 B); `scales_t`/`biases_t`/`y_out` use `vec<T,4>` (8 B) on `full_n` else `device T*` (2 B).
    const st_align: usize = if (full_n) 8 else 2;
    const y_align: usize = if (full_n) 8 else 2;
    if (!op_contract.isByteOffsetAligned(wf, 16) or
        !op_contract.isByteOffsetAligned(sf, st_align) or
        !op_contract.isByteOffsetAligned(bf, st_align) or
        !op_contract.isByteOffsetAligned(af, 4) or
        !op_contract.isByteOffsetAligned(rf, 4) or
        !op_contract.isByteOffsetAligned(yf, y_align))
    {
        return error.InvalidShape;
    }
    const kw = k / 16;
    const kg = k / GS;
    if (wf.shape[1] != kw) return error.InvalidShape;
    if (sf.shape[0] != kg or sf.shape[1] != n) return error.InvalidShape;
    if (bf.shape[0] != kg or bf.shape[1] != n) return error.InvalidShape;
    if (af.shape[0] != m_pad or af.shape[1] != kg) return error.InvalidShape;
    if (rf.shape[0] != m_pad or rf.shape[1] != kg) return error.InvalidShape;
    if (yf.shape[0] != m_pad or yf.shape[1] != n) return error.InvalidShape;

    return .{
        .dims = .{
            .m_pad = m_pad,
            .n = n,
            .k = k,
            .st_f16 = sf.dtype == .float16,
            .out_f16 = yf.dtype == .float16,
            .full_n = full_n,
        },
        .elems = .init(.{
            .xq_in = try op_contract.checkedMulU64(m_pad, k),
            .w_q = try op_contract.checkedMulU64(n, kw),
            .scales_t = try op_contract.checkedMulU64(kg, n),
            .biases_t = try op_contract.checkedMulU64(kg, n),
            .ascale_in = try op_contract.checkedMulU64(m_pad, kg),
            .rsum_in = try op_contract.checkedMulU64(m_pad, kg),
            .y_out = try op_contract.checkedMulU64(m_pad, n),
        }),
    };
}

const GEMM_CONTRACT: op_contract.OpContract(GemmArg, Route, void, GemmDims) = .{
    .args = .init(.{
        .xq_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .scales_t = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = F16_OR_BF16, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .biases_t = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = F16_OR_BF16, .dtype_as = @intFromEnum(GemmArg.scales_t), .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ascale_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .rsum_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = F16_OR_BF16, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        gen.qmm_2b_int8_gemm_stf16_gen_f16_metal_fn,
        gen.qmm_2b_int8_gemm_stf16_neg_f16_metal_fn,
        gen.qmm_2b_int8_gemm_stf16_gen_bf16_metal_fn,
        gen.qmm_2b_int8_gemm_stf16_neg_bf16_metal_fn,
        gen.qmm_2b_int8_gemm_stbf16_gen_f16_metal_fn,
        gen.qmm_2b_int8_gemm_stbf16_neg_f16_metal_fn,
        gen.qmm_2b_int8_gemm_stbf16_gen_bf16_metal_fn,
        gen.qmm_2b_int8_gemm_stbf16_neg_bf16_metal_fn,
    } }),
    .dims = validateGemm,
};

pub fn encodeQmm2bInt8Gemm(
    dev: qs.Device,
    pcache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: GemmSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(GemmArg) = .init(.{
        .xq_in = spec.xq_in.facts(),
        .w_q = spec.w_q.facts(),
        .scales_t = spec.scales_t.facts(),
        .biases_t = spec.biases_t.facts(),
        .ascale_in = spec.ascale_in.facts(),
        .rsum_in = spec.rsum_in.facts(),
        .y_out = spec.y_out.facts(),
    });
    const v = try op_contract.validate(&GEMM_CONTRACT, .metal, &facts, {});
    const idx: usize = 4 +
        (if (v.dims.st_f16) @as(usize, 0) else @as(usize, 4)) +
        (if (v.dims.out_f16) @as(usize, 0) else @as(usize, 2)) +
        (if (spec.bneg) @as(usize, 1) else @as(usize, 0));
    const pso = try pcache.getOrCompileBundle(dev, allServedBundles()[idx]);
    if (pso.max_tg_threads < 128) return error.OccupancyFloorViolated;

    const root = graphs.graph_qmm_2b_int8_gemm_stf16_gen_f16.single;
    const p: Qmm2bGemmParams = .{
        .m_pad = v.dims.m_pad,
        .n_dim = v.dims.n,
        .k_dim = v.dims.k,
        .full_n = @intFromBool(v.dims.full_n),
    };
    const grid: [3]u32 = .{ (v.dims.n + 127) / 128, v.dims.m_pad / 32, 1 };
    const tg: [3]u32 = .{ 128, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.xq_in, comptime slotIndex(root, "xq_in"));
    try enc.setTensorReadOnly(spec.w_q, comptime slotIndex(root, "w_q"));
    try enc.setTensorReadOnly(spec.scales_t, comptime slotIndex(root, "scales_t"));
    try enc.setTensorReadOnly(spec.biases_t, comptime slotIndex(root, "biases_t"));
    try enc.setTensorReadOnly(spec.ascale_in, comptime slotIndex(root, "ascale_in"));
    try enc.setTensorReadOnly(spec.rsum_in, comptime slotIndex(root, "rsum_in"));
    try enc.setTensor(spec.y_out, comptime slotIndex(root, "y_out"));
    try enc.setValue(Qmm2bGemmParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads, .bundle_index = idx };
}

test "host: qmm_2b_int8 contract validation and transposeScalesHost" {
    try std.testing.expectEqual(@as(usize, 12), allServedBundles().len);
    const src = [_]u16{ 1, 2, 3, 4, 5, 6 };
    var dst: [6]u16 = undefined;
    transposeScalesHost(&src, &dst, 3, 2);
    try std.testing.expectEqualSlices(u16, &.{ 1, 3, 5, 2, 4, 6 }, &dst);

    // Alignment refusals for Qmm2bInt8Gemm (`w_q`: 16 B, `scales_t`/`biases_t`/`y_out`: 8 B on full_n).
    const xq = op_contract.ArgFacts{ .buffer_id = 1, .byte_offset = 0, .dtype = .int8, .ndim = 2, .shape = .{ 32, 128, 0, 0, 0, 0, 0, 0 }, .strides = .{ 128, 1, 0, 0, 0, 0, 0, 0 } };
    const wq = op_contract.ArgFacts{ .buffer_id = 2, .byte_offset = 0, .dtype = .uint32, .ndim = 2, .shape = .{ 128, 8, 0, 0, 0, 0, 0, 0 }, .strides = .{ 8, 1, 0, 0, 0, 0, 0, 0 } };
    const sc = op_contract.ArgFacts{ .buffer_id = 3, .byte_offset = 0, .dtype = .float16, .ndim = 2, .shape = .{ 1, 128, 0, 0, 0, 0, 0, 0 }, .strides = .{ 128, 1, 0, 0, 0, 0, 0, 0 } };
    const bi = op_contract.ArgFacts{ .buffer_id = 4, .byte_offset = 0, .dtype = .float16, .ndim = 2, .shape = .{ 1, 128, 0, 0, 0, 0, 0, 0 }, .strides = .{ 128, 1, 0, 0, 0, 0, 0, 0 } };
    const as = op_contract.ArgFacts{ .buffer_id = 5, .byte_offset = 0, .dtype = .float32, .ndim = 2, .shape = .{ 32, 1, 0, 0, 0, 0, 0, 0 }, .strides = .{ 1, 1, 0, 0, 0, 0, 0, 0 } };
    const rs = op_contract.ArgFacts{ .buffer_id = 6, .byte_offset = 0, .dtype = .float32, .ndim = 2, .shape = .{ 32, 1, 0, 0, 0, 0, 0, 0 }, .strides = .{ 1, 1, 0, 0, 0, 0, 0, 0 } };
    const yo = op_contract.ArgFacts{ .buffer_id = 7, .byte_offset = 0, .dtype = .float16, .ndim = 2, .shape = .{ 32, 128, 0, 0, 0, 0, 0, 0 }, .strides = .{ 128, 1, 0, 0, 0, 0, 0, 0 } };
    _ = try op_contract.validate(&GEMM_CONTRACT, .metal, &.init(.{ .xq_in = xq, .w_q = wq, .scales_t = sc, .biases_t = bi, .ascale_in = as, .rsum_in = rs, .y_out = yo }), {});
    var wq_bad = wq;
    wq_bad.byte_offset = 4;
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&GEMM_CONTRACT, .metal, &.init(.{ .xq_in = xq, .w_q = wq_bad, .scales_t = sc, .biases_t = bi, .ascale_in = as, .rsum_in = rs, .y_out = yo }), {}));
    var sc_bad = sc;
    sc_bad.byte_offset = 2;
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&GEMM_CONTRACT, .metal, &.init(.{ .xq_in = xq, .w_q = wq, .scales_t = sc_bad, .biases_t = bi, .ascale_in = as, .rsum_in = rs, .y_out = yo }), {}));
    var bi_bad = bi;
    bi_bad.byte_offset = 4;
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&GEMM_CONTRACT, .metal, &.init(.{ .xq_in = xq, .w_q = wq, .scales_t = sc, .biases_t = bi_bad, .ascale_in = as, .rsum_in = rs, .y_out = yo }), {}));
    var yo_bad = yo;
    yo_bad.byte_offset = 2;
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&GEMM_CONTRACT, .metal, &.init(.{ .xq_in = xq, .w_q = wq, .scales_t = sc, .biases_t = bi, .ascale_in = as, .rsum_in = rs, .y_out = yo_bad }), {}));
    var wq_ok = wq;
    wq_ok.byte_offset = 16;
    var sc_ok = sc;
    sc_ok.byte_offset = 8;
    var bi_ok = bi;
    bi_ok.byte_offset = 8;
    var yo_ok = yo;
    yo_ok.byte_offset = 8;
    _ = try op_contract.validate(&GEMM_CONTRACT, .metal, &.init(.{ .xq_in = xq, .w_q = wq_ok, .scales_t = sc_ok, .biases_t = bi_ok, .ascale_in = as, .rsum_in = rs, .y_out = yo_ok }), {});
}
