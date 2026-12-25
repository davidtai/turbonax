// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `NaxW8A16Core`
//! (`hint8_w8a16_b256` single / `MULTI3` / inline `ROT_X`, and `hint8_w8a16_hw` RF row-scale).
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Whenever `x` / `x_rot` was written
//! earlier in the same compute encoder, the caller MUST issue `enc.memoryBarrierBuffers()` before
//! encoding W8A16, and again before any downstream kernel reads `y`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const w8a16_graphs = @import("w8a16_graphs.zig");
const dispatch = @import("dispatch.zig");

const op_contract = qs.op_contract;
const Route = dispatch.Route;
pub const DispatchResult = dispatch.DispatchResult;
pub const DispatchError = dispatch.DispatchError;

pub const SIMD_WIDTH: u32 = 32;
pub const B256_FG: u32 = w8a16_graphs.W8A16_B256_FG;
pub const B256_MAX_M: u32 = w8a16_graphs.W8A16_B256_MAX_M;
pub const B256_ROT_MAX_M: u32 = w8a16_graphs.W8A16_B256_ROT_MAX_M;
pub const HW_MIN_K: u32 = w8a16_graphs.W8A16_HW_MIN_K;
pub const HW_MAX_M: u32 = w8a16_graphs.W8A16_HW_MAX_M;
pub const MAX_K: u32 = w8a16_graphs.W8A16_MAX_K;

pub const W8A16Bm = enum(u8) { bm16 = 16, bm8 = 8 };
pub const W8A16Cfg = enum(u8) { bn64_ks2, bn32_ks4, bn32_ks2 };
pub const W8A16HwCfg = enum(u8) { bn64_ks2, bn32_ks4 };

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

fn bufSlot(comptime root: fusion.tree.Root, comptime name: []const u8) u32 {
    return comptime blk: {
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        for (abi.buffers) |b| {
            if (std.mem.eql(u8, b.name, name)) break :blk b.index;
        }
        @compileError("missing buffer slot: " ++ name);
    };
}

fn paramsSlot(comptime root: fusion.tree.Root) u32 {
    return comptime fusion.params.deriveRootAbiLayout(root, .metal).params_buffer_index;
}

fn graphNameFromBundle(bundle: qs.KernelBundle) []const u8 {
    const fn_name: []const u8 = bundle.fn_name_z;
    const prefix = "qs_fus__";
    return if (std.mem.startsWith(u8, fn_name, prefix)) fn_name[prefix.len..] else fn_name;
}

const OUT_DTYPES: op_contract.DTypeSet = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float16, .float32 });
const ROT_X_DTYPES: op_contract.DTypeSet = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float16, .float32 });

// ── 1. B256F Pre-Rotated Single (`M = 1..32`) ────────────────────────────────

pub const W8A16B256Spec = struct {
    x_rot: qs.Tensor,
    wq: qs.Tensor,
    ws: qs.Tensor,
    y: qs.Tensor,
    bm: W8A16Bm = .bm16,
    cfg: W8A16Cfg = .bn64_ks2,
};

pub const W8A16SingleArg = enum(u8) { x_rot, wq, ws, y };

pub const W8A16SingleDims = struct {
    m_rows: u32,
    n_cols: u32,
    k_dim: u32,
    out_dtype: qs.DType,
};

fn validateB256SingleDims(
    facts: *const op_contract.Facts(W8A16SingleArg),
    _: void,
) op_contract.Error!op_contract.Need(W8A16SingleArg, W8A16SingleDims) {
    const xf = facts.get(.x_rot) orelse return error.InvalidShape;
    const wqf = facts.get(.wq) orelse return error.InvalidShape;
    const wsf = facts.get(.ws) orelse return error.InvalidShape;
    const yf = facts.get(.y) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n = try op_contract.checkedPosDimU32(wqf.shape[0]);
    if (m < 1 or m > B256_MAX_M) return error.InvalidShape;
    if (wqf.shape[1] != xf.shape[1]) return error.InvalidShape;
    if (k < B256_FG or (k % B256_FG) != 0 or k > MAX_K) return error.InvalidShape;
    const nb = k / B256_FG;
    if (wsf.shape[0] != @as(i32, @intCast(nb)) or wsf.shape[1] != wqf.shape[0]) return error.InvalidShape;
    if (yf.shape[0] != xf.shape[0] or yf.shape[1] != wqf.shape[0]) return error.InvalidShape;
    if ((@as(u64, n) + 31) / 32 * 128 > std.math.maxInt(i32)) return error.InvalidShape;

    const y_align: usize = if (yf.dtype == .float32) 4 else 2;
    if (!op_contract.isByteOffsetAligned(xf, 2) or
        !op_contract.isByteOffsetAligned(wsf, 4) or
        !op_contract.isByteOffsetAligned(yf, y_align))
    {
        return error.InvalidShape;
    }

    return .{
        .dims = .{ .m_rows = m, .n_cols = n, .k_dim = k, .out_dtype = yf.dtype },
        .elems = .init(.{
            .x_rot = try op_contract.checkedMulU64(m, k),
            .wq = try op_contract.checkedMulU64(n, k),
            .ws = try op_contract.checkedMulU64(nb, n),
            .y = try op_contract.checkedMulU64(m, n),
        }),
    };
}

pub const W8A16_B256_SINGLE_CONTRACT: op_contract.OpContract(W8A16SingleArg, Route, void, W8A16SingleDims) = .{
    .args = .init(.{
        .x_rot = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .wq = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ws = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = OUT_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.nax_int8_w8a16_b256_bm16_bn64_ks2_bf16_metal_fn,
            fusion_gen.nax_int8_w8a16_b256_bm16_bn64_ks2_f16_metal_fn,
            fusion_gen.nax_int8_w8a16_b256_bm16_bn64_ks2_f32_metal_fn,
            fusion_gen.nax_int8_w8a16_b256_bm16_bn32_ks4_bf16_metal_fn,
            fusion_gen.nax_int8_w8a16_b256_bm16_bn32_ks4_f16_metal_fn,
            fusion_gen.nax_int8_w8a16_b256_bm16_bn32_ks4_f32_metal_fn,
            fusion_gen.nax_int8_w8a16_b256_bm16_bn32_ks2_bf16_metal_fn,
            fusion_gen.nax_int8_w8a16_b256_bm16_bn32_ks2_f16_metal_fn,
            fusion_gen.nax_int8_w8a16_b256_bm16_bn32_ks2_f32_metal_fn,
            fusion_gen.nax_int8_w8a16_b256_bm8_bn64_ks2_bf16_metal_fn,
            fusion_gen.nax_int8_w8a16_b256_bm8_bn64_ks2_f32_metal_fn,
            fusion_gen.nax_int8_w8a16_b256_bm8_bn32_ks4_bf16_metal_fn,
            fusion_gen.nax_int8_w8a16_b256_bm8_bn32_ks4_f32_metal_fn,
            fusion_gen.nax_int8_w8a16_b256_bm8_bn32_ks2_bf16_metal_fn,
            fusion_gen.nax_int8_w8a16_b256_bm8_bn32_ks2_f32_metal_fn,
        },
    }),
    .dims = validateB256SingleDims,
};

fn dispatchSingle(
    comptime root: fusion.tree.Root,
    comptime bm: u32,
    comptime cb: u32,
    comptime ks: u32,
    comptime is_2d_grid: bool,
    comptime smem: u32,
    comptime x_slot_name: []const u8,
    bundle: qs.KernelBundle,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    ticket: anytype,
    x_t: qs.Tensor,
    wq_t: qs.Tensor,
    ws_t: qs.Tensor,
    y_t: qs.Tensor,
    m_rows: u32,
    n_cols: u32,
    k_dim: u32,
) DispatchError!DispatchResult {
    const tg_threads: u32 = cb * ks * 32;
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics: dispatch.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = smem,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < tg_threads) return error.OccupancyFloorFailed;

    const bn: u32 = cb * 32;
    const grid_x = ceilDiv(n_cols, bn);
    const grid_y: u32 = if (is_2d_grid) ceilDiv(m_rows, bm) else 1;
    const grid: [3]u32 = .{ grid_x, grid_y, 1 };
    const tg: [3]u32 = .{ tg_threads, 1, 1 };
    const p: w8a16_graphs.W8A16Params = .{ .m_rows = m_rows, .n_cols = n_cols, .k_dim = k_dim };

    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x_t, comptime bufSlot(root, x_slot_name));
    try enc.setTensorReadOnly(wq_t, comptime bufSlot(root, "wq"));
    try enc.setTensorReadOnly(ws_t, comptime bufSlot(root, "ws"));
    try enc.setTensor(y_t, comptime bufSlot(root, "y"));
    try enc.setValue(w8a16_graphs.W8A16Params, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .graph_name = graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

fn bundleOf(comptime prefix: []const u8) qs.KernelBundle {
    return .{
        .fn_name_z = @field(fusion_gen, prefix ++ "_metal_fn"),
        .msl_source = @field(fusion_gen, prefix ++ "_metal_msl"),
        .math_mode = @field(fusion_gen, prefix ++ "_metal_math_mode"),
    };
}

pub fn encodeW8A16B256PreRotated(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: W8A16B256Spec,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(W8A16SingleArg) = .init(.{
        .x_rot = spec.x_rot.facts(),
        .wq = spec.wq.facts(),
        .ws = spec.ws.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&W8A16_B256_SINGLE_CONTRACT, .metal, &facts, {});
    const d = v.dims;
    return switch (spec.bm) {
        .bm16 => switch (spec.cfg) {
            .bn64_ks2 => switch (d.out_dtype) {
                .bfloat16 => dispatchSingle(w8a16_graphs.graph_w8a16_b256_bm16_bn64_ks2_bf16.single, 16, 2, 2, true, w8a16_graphs.redSmemBytes(2, 2), "x_rot", bundleOf("nax_int8_w8a16_b256_bm16_bn64_ks2_bf16"), dev, cache, enc, v.ticket(), spec.x_rot, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
                .float16 => dispatchSingle(w8a16_graphs.graph_w8a16_b256_bm16_bn64_ks2_f16.single, 16, 2, 2, true, w8a16_graphs.redSmemBytes(2, 2), "x_rot", bundleOf("nax_int8_w8a16_b256_bm16_bn64_ks2_f16"), dev, cache, enc, v.ticket(), spec.x_rot, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
                .float32 => dispatchSingle(w8a16_graphs.graph_w8a16_b256_bm16_bn64_ks2_f32.single, 16, 2, 2, true, w8a16_graphs.redSmemBytes(2, 2), "x_rot", bundleOf("nax_int8_w8a16_b256_bm16_bn64_ks2_f32"), dev, cache, enc, v.ticket(), spec.x_rot, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
                else => error.UnsupportedDType,
            },
            .bn32_ks4 => switch (d.out_dtype) {
                .bfloat16 => dispatchSingle(w8a16_graphs.graph_w8a16_b256_bm16_bn32_ks4_bf16.single, 16, 1, 4, true, w8a16_graphs.redSmemBytes(1, 4), "x_rot", bundleOf("nax_int8_w8a16_b256_bm16_bn32_ks4_bf16"), dev, cache, enc, v.ticket(), spec.x_rot, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
                .float16 => dispatchSingle(w8a16_graphs.graph_w8a16_b256_bm16_bn32_ks4_f16.single, 16, 1, 4, true, w8a16_graphs.redSmemBytes(1, 4), "x_rot", bundleOf("nax_int8_w8a16_b256_bm16_bn32_ks4_f16"), dev, cache, enc, v.ticket(), spec.x_rot, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
                .float32 => dispatchSingle(w8a16_graphs.graph_w8a16_b256_bm16_bn32_ks4_f32.single, 16, 1, 4, true, w8a16_graphs.redSmemBytes(1, 4), "x_rot", bundleOf("nax_int8_w8a16_b256_bm16_bn32_ks4_f32"), dev, cache, enc, v.ticket(), spec.x_rot, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
                else => error.UnsupportedDType,
            },
            .bn32_ks2 => switch (d.out_dtype) {
                .bfloat16 => dispatchSingle(w8a16_graphs.graph_w8a16_b256_bm16_bn32_ks2_bf16.single, 16, 1, 2, true, w8a16_graphs.redSmemBytes(1, 2), "x_rot", bundleOf("nax_int8_w8a16_b256_bm16_bn32_ks2_bf16"), dev, cache, enc, v.ticket(), spec.x_rot, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
                .float16 => dispatchSingle(w8a16_graphs.graph_w8a16_b256_bm16_bn32_ks2_f16.single, 16, 1, 2, true, w8a16_graphs.redSmemBytes(1, 2), "x_rot", bundleOf("nax_int8_w8a16_b256_bm16_bn32_ks2_f16"), dev, cache, enc, v.ticket(), spec.x_rot, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
                .float32 => dispatchSingle(w8a16_graphs.graph_w8a16_b256_bm16_bn32_ks2_f32.single, 16, 1, 2, true, w8a16_graphs.redSmemBytes(1, 2), "x_rot", bundleOf("nax_int8_w8a16_b256_bm16_bn32_ks2_f32"), dev, cache, enc, v.ticket(), spec.x_rot, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
                else => error.UnsupportedDType,
            },
        },
        .bm8 => switch (spec.cfg) {
            .bn64_ks2 => switch (d.out_dtype) {
                .bfloat16 => dispatchSingle(w8a16_graphs.graph_w8a16_b256_bm8_bn64_ks2_bf16.single, 8, 2, 2, true, w8a16_graphs.redSmemBytes(2, 2), "x_rot", bundleOf("nax_int8_w8a16_b256_bm8_bn64_ks2_bf16"), dev, cache, enc, v.ticket(), spec.x_rot, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
                .float32 => dispatchSingle(w8a16_graphs.graph_w8a16_b256_bm8_bn64_ks2_f32.single, 8, 2, 2, true, w8a16_graphs.redSmemBytes(2, 2), "x_rot", bundleOf("nax_int8_w8a16_b256_bm8_bn64_ks2_f32"), dev, cache, enc, v.ticket(), spec.x_rot, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
                else => error.UnsupportedDType,
            },
            .bn32_ks4 => switch (d.out_dtype) {
                .bfloat16 => dispatchSingle(w8a16_graphs.graph_w8a16_b256_bm8_bn32_ks4_bf16.single, 8, 1, 4, true, w8a16_graphs.redSmemBytes(1, 4), "x_rot", bundleOf("nax_int8_w8a16_b256_bm8_bn32_ks4_bf16"), dev, cache, enc, v.ticket(), spec.x_rot, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
                .float32 => dispatchSingle(w8a16_graphs.graph_w8a16_b256_bm8_bn32_ks4_f32.single, 8, 1, 4, true, w8a16_graphs.redSmemBytes(1, 4), "x_rot", bundleOf("nax_int8_w8a16_b256_bm8_bn32_ks4_f32"), dev, cache, enc, v.ticket(), spec.x_rot, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
                else => error.UnsupportedDType,
            },
            .bn32_ks2 => switch (d.out_dtype) {
                .bfloat16 => dispatchSingle(w8a16_graphs.graph_w8a16_b256_bm8_bn32_ks2_bf16.single, 8, 1, 2, true, w8a16_graphs.redSmemBytes(1, 2), "x_rot", bundleOf("nax_int8_w8a16_b256_bm8_bn32_ks2_bf16"), dev, cache, enc, v.ticket(), spec.x_rot, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
                .float32 => dispatchSingle(w8a16_graphs.graph_w8a16_b256_bm8_bn32_ks2_f32.single, 8, 1, 2, true, w8a16_graphs.redSmemBytes(1, 2), "x_rot", bundleOf("nax_int8_w8a16_b256_bm8_bn32_ks2_f32"), dev, cache, enc, v.ticket(), spec.x_rot, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
                else => error.UnsupportedDType,
            },
        },
    };
}

// ── 2. B256F Pre-Rotated MULTI3 (`M = 1..32`, runtime `n_split0`, `n_split1`) ──

pub const W8A16B256Multi3Spec = struct {
    x0: qs.Tensor,
    x1: qs.Tensor,
    x2: qs.Tensor,
    wq: qs.Tensor,
    ws: qs.Tensor,
    y: qs.Tensor,
    n_split0: u32,
    n_split1: u32,
    bm: W8A16Bm = .bm16,
    cfg: W8A16Cfg = .bn64_ks2,
};

pub const W8A16Multi3Arg = enum(u8) { x0, x1, x2, wq, ws, y };

const Multi3Extra = struct {
    n_split0: u32,
    n_split1: u32,
    is_hw_rf: bool,
};

pub const W8A16Multi3Dims = struct {
    m_rows: u32,
    n_cols: u32,
    k_dim: u32,
    n_split0: u32,
    n_split1: u32,
    out_dtype: qs.DType,
};

fn validateMulti3Dims(
    facts: *const op_contract.Facts(W8A16Multi3Arg),
    extra: Multi3Extra,
) op_contract.Error!op_contract.Need(W8A16Multi3Arg, W8A16Multi3Dims) {
    const x0f = facts.get(.x0) orelse return error.InvalidShape;
    const x1f = facts.get(.x1) orelse return error.InvalidShape;
    const x2f = facts.get(.x2) orelse return error.InvalidShape;
    const wqf = facts.get(.wq) orelse return error.InvalidShape;
    const wsf = facts.get(.ws) orelse return error.InvalidShape;
    const yf = facts.get(.y) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(x0f.shape[0]);
    const k = try op_contract.checkedPosDimU32(x0f.shape[1]);
    const n = try op_contract.checkedPosDimU32(wqf.shape[0]);
    if (x1f.shape[0] != x0f.shape[0] or x1f.shape[1] != x0f.shape[1]) return error.InvalidShape;
    if (x2f.shape[0] != x0f.shape[0] or x2f.shape[1] != x0f.shape[1]) return error.InvalidShape;
    if (wqf.shape[1] != x0f.shape[1]) return error.InvalidShape;
    if (yf.shape[0] != x0f.shape[0] or yf.shape[1] != wqf.shape[0]) return error.InvalidShape;
    if (extra.n_split0 == 0 or extra.n_split1 < extra.n_split0 or extra.n_split1 > n) return error.InvalidShape;
    if ((extra.n_split0 % 32) != 0 or (extra.n_split1 % 32) != 0) return error.InvalidShape;
    if ((@as(u64, n) + 31) / 32 * 128 > std.math.maxInt(i32)) return error.InvalidShape;

    var ws_elems: u64 = 0;
    if (extra.is_hw_rf) {
        if (m < 1 or m > HW_MAX_M) return error.InvalidShape;
        if (k < HW_MIN_K or (k % HW_MIN_K) != 0 or k > MAX_K) return error.InvalidShape;
        if (wsf.ndim != 1 or wsf.shape[0] != wqf.shape[0]) return error.InvalidShape;
        ws_elems = n;
    } else {
        if (m < 1 or m > B256_MAX_M) return error.InvalidShape;
        if (k < B256_FG or (k % B256_FG) != 0 or k > MAX_K) return error.InvalidShape;
        const nb = k / B256_FG;
        if (wsf.ndim != 2 or wsf.shape[0] != @as(i32, @intCast(nb)) or wsf.shape[1] != wqf.shape[0]) return error.InvalidShape;
        ws_elems = try op_contract.checkedMulU64(nb, n);
    }

    const y_align: usize = if (yf.dtype == .float32) 4 else 2;
    if (!op_contract.isByteOffsetAligned(x0f, 2) or
        !op_contract.isByteOffsetAligned(x1f, 2) or
        !op_contract.isByteOffsetAligned(x2f, 2) or
        !op_contract.isByteOffsetAligned(wsf, 4) or
        !op_contract.isByteOffsetAligned(yf, y_align))
    {
        return error.InvalidShape;
    }

    const x_elems = try op_contract.checkedMulU64(m, k);
    return .{
        .dims = .{
            .m_rows = m,
            .n_cols = n,
            .k_dim = k,
            .n_split0 = extra.n_split0,
            .n_split1 = extra.n_split1,
            .out_dtype = yf.dtype,
        },
        .elems = .init(.{
            .x0 = x_elems,
            .x1 = x_elems,
            .x2 = x_elems,
            .wq = try op_contract.checkedMulU64(n, k),
            .ws = ws_elems,
            .y = try op_contract.checkedMulU64(m, n),
        }),
    };
}

pub const W8A16_B256_MULTI3_CONTRACT: op_contract.OpContract(W8A16Multi3Arg, Route, Multi3Extra, W8A16Multi3Dims) = .{
    .args = .init(.{
        .x0 = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .x1 = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .x2 = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .wq = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ws = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = OUT_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.nax_int8_w8a16_b256_m3_bm16_bn64_ks2_bf16_metal_fn,
            fusion_gen.nax_int8_w8a16_b256_m3_bm16_bn64_ks2_f16_metal_fn,
            fusion_gen.nax_int8_w8a16_b256_m3_bm16_bn64_ks2_f32_metal_fn,
            fusion_gen.nax_int8_w8a16_b256_m3_bm16_bn32_ks4_bf16_metal_fn,
            fusion_gen.nax_int8_w8a16_b256_m3_bm16_bn32_ks4_f16_metal_fn,
            fusion_gen.nax_int8_w8a16_b256_m3_bm16_bn32_ks4_f32_metal_fn,
            fusion_gen.nax_int8_w8a16_b256_m3_bm16_bn32_ks2_bf16_metal_fn,
            fusion_gen.nax_int8_w8a16_b256_m3_bm16_bn32_ks2_f16_metal_fn,
            fusion_gen.nax_int8_w8a16_b256_m3_bm16_bn32_ks2_f32_metal_fn,
            fusion_gen.nax_int8_w8a16_b256_m3_bm8_bn64_ks2_bf16_metal_fn,
            fusion_gen.nax_int8_w8a16_b256_m3_bm8_bn32_ks4_bf16_metal_fn,
            fusion_gen.nax_int8_w8a16_b256_m3_bm8_bn32_ks2_bf16_metal_fn,
        },
    }),
    .dims = validateMulti3Dims,
};

fn dispatchMulti3(
    comptime root: fusion.tree.Root,
    comptime bm: u32,
    comptime cb: u32,
    comptime ks: u32,
    comptime is_2d_grid: bool,
    bundle: qs.KernelBundle,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    ticket: anytype,
    x0_t: qs.Tensor,
    x1_t: qs.Tensor,
    x2_t: qs.Tensor,
    wq_t: qs.Tensor,
    ws_t: qs.Tensor,
    y_t: qs.Tensor,
    d: W8A16Multi3Dims,
) DispatchError!DispatchResult {
    const tg_threads: u32 = cb * ks * 32;
    const smem: u32 = w8a16_graphs.redSmemBytes(cb, ks);
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics: dispatch.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = smem,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < tg_threads) return error.OccupancyFloorFailed;

    const grid: [3]u32 = .{ ceilDiv(d.n_cols, cb * 32), if (is_2d_grid) ceilDiv(d.m_rows, bm) else 1, 1 };
    const tg: [3]u32 = .{ tg_threads, 1, 1 };
    const p: w8a16_graphs.W8A16Multi3Params = .{
        .m_rows = d.m_rows,
        .n_cols = d.n_cols,
        .k_dim = d.k_dim,
        .n_split0 = d.n_split0,
        .n_split1 = d.n_split1,
    };

    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x0_t, comptime bufSlot(root, "x0"));
    try enc.setTensorReadOnly(x1_t, comptime bufSlot(root, "x1"));
    try enc.setTensorReadOnly(x2_t, comptime bufSlot(root, "x2"));
    try enc.setTensorReadOnly(wq_t, comptime bufSlot(root, "wq"));
    try enc.setTensorReadOnly(ws_t, comptime bufSlot(root, "ws"));
    try enc.setTensor(y_t, comptime bufSlot(root, "y"));
    try enc.setValue(w8a16_graphs.W8A16Multi3Params, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .graph_name = graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

pub fn encodeW8A16B256PreRotatedMulti3(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: W8A16B256Multi3Spec,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(W8A16Multi3Arg) = .init(.{
        .x0 = spec.x0.facts(),
        .x1 = spec.x1.facts(),
        .x2 = spec.x2.facts(),
        .wq = spec.wq.facts(),
        .ws = spec.ws.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&W8A16_B256_MULTI3_CONTRACT, .metal, &facts, .{
        .n_split0 = spec.n_split0,
        .n_split1 = spec.n_split1,
        .is_hw_rf = false,
    });
    const d = v.dims;
    return switch (spec.bm) {
        .bm16 => switch (spec.cfg) {
            .bn64_ks2 => switch (d.out_dtype) {
                .bfloat16 => dispatchMulti3(w8a16_graphs.graph_w8a16_b256_m3_bm16_bn64_ks2_bf16.single, 16, 2, 2, true, bundleOf("nax_int8_w8a16_b256_m3_bm16_bn64_ks2_bf16"), dev, cache, enc, v.ticket(), spec.x0, spec.x1, spec.x2, spec.wq, spec.ws, spec.y, d),
                .float16 => dispatchMulti3(w8a16_graphs.graph_w8a16_b256_m3_bm16_bn64_ks2_f16.single, 16, 2, 2, true, bundleOf("nax_int8_w8a16_b256_m3_bm16_bn64_ks2_f16"), dev, cache, enc, v.ticket(), spec.x0, spec.x1, spec.x2, spec.wq, spec.ws, spec.y, d),
                .float32 => dispatchMulti3(w8a16_graphs.graph_w8a16_b256_m3_bm16_bn64_ks2_f32.single, 16, 2, 2, true, bundleOf("nax_int8_w8a16_b256_m3_bm16_bn64_ks2_f32"), dev, cache, enc, v.ticket(), spec.x0, spec.x1, spec.x2, spec.wq, spec.ws, spec.y, d),
                else => error.UnsupportedDType,
            },
            .bn32_ks4 => switch (d.out_dtype) {
                .bfloat16 => dispatchMulti3(w8a16_graphs.graph_w8a16_b256_m3_bm16_bn32_ks4_bf16.single, 16, 1, 4, true, bundleOf("nax_int8_w8a16_b256_m3_bm16_bn32_ks4_bf16"), dev, cache, enc, v.ticket(), spec.x0, spec.x1, spec.x2, spec.wq, spec.ws, spec.y, d),
                .float16 => dispatchMulti3(w8a16_graphs.graph_w8a16_b256_m3_bm16_bn32_ks4_f16.single, 16, 1, 4, true, bundleOf("nax_int8_w8a16_b256_m3_bm16_bn32_ks4_f16"), dev, cache, enc, v.ticket(), spec.x0, spec.x1, spec.x2, spec.wq, spec.ws, spec.y, d),
                .float32 => dispatchMulti3(w8a16_graphs.graph_w8a16_b256_m3_bm16_bn32_ks4_f32.single, 16, 1, 4, true, bundleOf("nax_int8_w8a16_b256_m3_bm16_bn32_ks4_f32"), dev, cache, enc, v.ticket(), spec.x0, spec.x1, spec.x2, spec.wq, spec.ws, spec.y, d),
                else => error.UnsupportedDType,
            },
            .bn32_ks2 => switch (d.out_dtype) {
                .bfloat16 => dispatchMulti3(w8a16_graphs.graph_w8a16_b256_m3_bm16_bn32_ks2_bf16.single, 16, 1, 2, true, bundleOf("nax_int8_w8a16_b256_m3_bm16_bn32_ks2_bf16"), dev, cache, enc, v.ticket(), spec.x0, spec.x1, spec.x2, spec.wq, spec.ws, spec.y, d),
                .float16 => dispatchMulti3(w8a16_graphs.graph_w8a16_b256_m3_bm16_bn32_ks2_f16.single, 16, 1, 2, true, bundleOf("nax_int8_w8a16_b256_m3_bm16_bn32_ks2_f16"), dev, cache, enc, v.ticket(), spec.x0, spec.x1, spec.x2, spec.wq, spec.ws, spec.y, d),
                .float32 => dispatchMulti3(w8a16_graphs.graph_w8a16_b256_m3_bm16_bn32_ks2_f32.single, 16, 1, 2, true, bundleOf("nax_int8_w8a16_b256_m3_bm16_bn32_ks2_f32"), dev, cache, enc, v.ticket(), spec.x0, spec.x1, spec.x2, spec.wq, spec.ws, spec.y, d),
                else => error.UnsupportedDType,
            },
        },
        .bm8 => switch (d.out_dtype) {
            .bfloat16 => switch (spec.cfg) {
                .bn64_ks2 => dispatchMulti3(w8a16_graphs.graph_w8a16_b256_m3_bm8_bn64_ks2_bf16.single, 8, 2, 2, true, bundleOf("nax_int8_w8a16_b256_m3_bm8_bn64_ks2_bf16"), dev, cache, enc, v.ticket(), spec.x0, spec.x1, spec.x2, spec.wq, spec.ws, spec.y, d),
                .bn32_ks4 => dispatchMulti3(w8a16_graphs.graph_w8a16_b256_m3_bm8_bn32_ks4_bf16.single, 8, 1, 4, true, bundleOf("nax_int8_w8a16_b256_m3_bm8_bn32_ks4_bf16"), dev, cache, enc, v.ticket(), spec.x0, spec.x1, spec.x2, spec.wq, spec.ws, spec.y, d),
                .bn32_ks2 => dispatchMulti3(w8a16_graphs.graph_w8a16_b256_m3_bm8_bn32_ks2_bf16.single, 8, 1, 2, true, bundleOf("nax_int8_w8a16_b256_m3_bm8_bn32_ks2_bf16"), dev, cache, enc, v.ticket(), spec.x0, spec.x1, spec.x2, spec.wq, spec.ws, spec.y, d),
            },
            else => error.UnsupportedDType,
        },
    };
}

// ── 3. B256F Inline ROT_X (`M = 1..8`, `x` in `bf16`/`f16`/`f32`) ────────────

pub const W8A16B256RotXSpec = struct {
    x: qs.Tensor,
    wq: qs.Tensor,
    ws: qs.Tensor,
    y: qs.Tensor,
    bm: W8A16Bm = .bm16,
    cfg: W8A16Cfg = .bn64_ks2,
};

pub const W8A16RotXArg = enum(u8) { x, wq, ws, y };

pub const W8A16RotXDims = struct {
    m_rows: u32,
    n_cols: u32,
    k_dim: u32,
    x_dtype: qs.DType,
    out_dtype: qs.DType,
};

fn validateB256RotXDims(
    facts: *const op_contract.Facts(W8A16RotXArg),
    _: void,
) op_contract.Error!op_contract.Need(W8A16RotXArg, W8A16RotXDims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const wqf = facts.get(.wq) orelse return error.InvalidShape;
    const wsf = facts.get(.ws) orelse return error.InvalidShape;
    const yf = facts.get(.y) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n = try op_contract.checkedPosDimU32(wqf.shape[0]);
    if (m < 1 or m > B256_ROT_MAX_M) return error.InvalidShape;
    if (wqf.shape[1] != xf.shape[1]) return error.InvalidShape;
    if (k < B256_FG or (k % B256_FG) != 0 or k > MAX_K) return error.InvalidShape;
    const nb = k / B256_FG;
    if (wsf.shape[0] != @as(i32, @intCast(nb)) or wsf.shape[1] != wqf.shape[0]) return error.InvalidShape;
    if (yf.shape[0] != xf.shape[0] or yf.shape[1] != wqf.shape[0]) return error.InvalidShape;
    if ((@as(u64, n) + 31) / 32 * 128 > std.math.maxInt(i32)) return error.InvalidShape;

    // Inline ROT_X loads 16-byte `uint4` (`bf16`/`f16`) or `float4` (`f32`) vectors per lane.
    if (!op_contract.isByteOffsetAligned(xf, 16) or
        !op_contract.isByteOffsetAligned(wsf, 4) or
        !op_contract.isByteOffsetAligned(yf, if (yf.dtype == .float32) 4 else 2))
    {
        return error.InvalidShape;
    }

    return .{
        .dims = .{ .m_rows = m, .n_cols = n, .k_dim = k, .x_dtype = xf.dtype, .out_dtype = yf.dtype },
        .elems = .init(.{
            .x = try op_contract.checkedMulU64(m, k),
            .wq = try op_contract.checkedMulU64(n, k),
            .ws = try op_contract.checkedMulU64(nb, n),
            .y = try op_contract.checkedMulU64(m, n),
        }),
    };
}

pub const W8A16_B256_ROTX_CONTRACT: op_contract.OpContract(W8A16RotXArg, Route, void, W8A16RotXDims) = .{
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = ROT_X_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .wq = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ws = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = OUT_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.nax_int8_w8a16_rot_bf16_m4_bm16_bn64_ks2_bf16_metal_fn,
            fusion_gen.nax_int8_w8a16_rot_bf16_m4_bm16_bn32_ks4_bf16_metal_fn,
            fusion_gen.nax_int8_w8a16_rot_bf16_m4_bm16_bn32_ks2_bf16_metal_fn,
            fusion_gen.nax_int8_w8a16_rot_bf16_m8_bm16_bn64_ks2_bf16_metal_fn,
            fusion_gen.nax_int8_w8a16_rot_bf16_m8_bm16_bn32_ks4_bf16_metal_fn,
            fusion_gen.nax_int8_w8a16_rot_bf16_m8_bm16_bn32_ks2_bf16_metal_fn,
            fusion_gen.nax_int8_w8a16_rot_bf16_m8_bm16_bn64_ks2_f16_metal_fn,
            fusion_gen.nax_int8_w8a16_rot_bf16_m8_bm16_bn64_ks2_f32_metal_fn,
            fusion_gen.nax_int8_w8a16_rot_bf16_m8_bm16_bn32_ks4_f16_metal_fn,
            fusion_gen.nax_int8_w8a16_rot_bf16_m8_bm16_bn32_ks4_f32_metal_fn,
            fusion_gen.nax_int8_w8a16_rot_bf16_m4_bm8_bn64_ks2_bf16_metal_fn,
            fusion_gen.nax_int8_w8a16_rot_bf16_m4_bm8_bn32_ks4_bf16_metal_fn,
            fusion_gen.nax_int8_w8a16_rot_bf16_m4_bm8_bn32_ks2_bf16_metal_fn,
            fusion_gen.nax_int8_w8a16_rot_bf16_m8_bm8_bn64_ks2_bf16_metal_fn,
            fusion_gen.nax_int8_w8a16_rot_bf16_m8_bm8_bn32_ks4_bf16_metal_fn,
            fusion_gen.nax_int8_w8a16_rot_bf16_m8_bm8_bn32_ks2_bf16_metal_fn,
            fusion_gen.nax_int8_w8a16_rot_f16_m8_bm16_bn64_ks2_bf16_metal_fn,
            fusion_gen.nax_int8_w8a16_rot_f16_m8_bm16_bn64_ks2_f16_metal_fn,
            fusion_gen.nax_int8_w8a16_rot_f16_m8_bm16_bn32_ks4_bf16_metal_fn,
            fusion_gen.nax_int8_w8a16_rot_f16_m8_bm16_bn32_ks4_f16_metal_fn,
            fusion_gen.nax_int8_w8a16_rot_f32_m8_bm16_bn64_ks2_bf16_metal_fn,
            fusion_gen.nax_int8_w8a16_rot_f32_m8_bm16_bn64_ks2_f32_metal_fn,
            fusion_gen.nax_int8_w8a16_rot_f32_m8_bm16_bn32_ks4_bf16_metal_fn,
            fusion_gen.nax_int8_w8a16_rot_f32_m8_bm16_bn32_ks4_f32_metal_fn,
        },
    }),
    .dims = validateB256RotXDims,
};

pub fn encodeW8A16B256RotX(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: W8A16B256RotXSpec,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(W8A16RotXArg) = .init(.{
        .x = spec.x.facts(),
        .wq = spec.wq.facts(),
        .ws = spec.ws.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&W8A16_B256_ROTX_CONTRACT, .metal, &facts, {});
    const d = v.dims;
    const use_m4 = d.m_rows <= 4;

    return switch (d.x_dtype) {
        .bfloat16 => switch (spec.bm) {
            .bm16 => switch (d.out_dtype) {
                .bfloat16 => switch (spec.cfg) {
                    .bn64_ks2 => if (use_m4)
                        dispatchSingle(w8a16_graphs.graph_w8a16_rot_bf16_m4_bm16_bn64_ks2_bf16.single, 16, 2, 2, false, w8a16_graphs.rotSmemBytes(2, 2, 4), "x", bundleOf("nax_int8_w8a16_rot_bf16_m4_bm16_bn64_ks2_bf16"), dev, cache, enc, v.ticket(), spec.x, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim)
                    else
                        dispatchSingle(w8a16_graphs.graph_w8a16_rot_bf16_m8_bm16_bn64_ks2_bf16.single, 16, 2, 2, false, w8a16_graphs.rotSmemBytes(2, 2, 8), "x", bundleOf("nax_int8_w8a16_rot_bf16_m8_bm16_bn64_ks2_bf16"), dev, cache, enc, v.ticket(), spec.x, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
                    .bn32_ks4 => if (use_m4)
                        dispatchSingle(w8a16_graphs.graph_w8a16_rot_bf16_m4_bm16_bn32_ks4_bf16.single, 16, 1, 4, false, w8a16_graphs.rotSmemBytes(1, 4, 4), "x", bundleOf("nax_int8_w8a16_rot_bf16_m4_bm16_bn32_ks4_bf16"), dev, cache, enc, v.ticket(), spec.x, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim)
                    else
                        dispatchSingle(w8a16_graphs.graph_w8a16_rot_bf16_m8_bm16_bn32_ks4_bf16.single, 16, 1, 4, false, w8a16_graphs.rotSmemBytes(1, 4, 8), "x", bundleOf("nax_int8_w8a16_rot_bf16_m8_bm16_bn32_ks4_bf16"), dev, cache, enc, v.ticket(), spec.x, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
                    .bn32_ks2 => if (use_m4)
                        dispatchSingle(w8a16_graphs.graph_w8a16_rot_bf16_m4_bm16_bn32_ks2_bf16.single, 16, 1, 2, false, w8a16_graphs.rotSmemBytes(1, 2, 4), "x", bundleOf("nax_int8_w8a16_rot_bf16_m4_bm16_bn32_ks2_bf16"), dev, cache, enc, v.ticket(), spec.x, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim)
                    else
                        dispatchSingle(w8a16_graphs.graph_w8a16_rot_bf16_m8_bm16_bn32_ks2_bf16.single, 16, 1, 2, false, w8a16_graphs.rotSmemBytes(1, 2, 8), "x", bundleOf("nax_int8_w8a16_rot_bf16_m8_bm16_bn32_ks2_bf16"), dev, cache, enc, v.ticket(), spec.x, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
                },
                .float16 => switch (spec.cfg) {
                    .bn64_ks2 => dispatchSingle(w8a16_graphs.graph_w8a16_rot_bf16_m8_bm16_bn64_ks2_f16.single, 16, 2, 2, false, w8a16_graphs.rotSmemBytes(2, 2, 8), "x", bundleOf("nax_int8_w8a16_rot_bf16_m8_bm16_bn64_ks2_f16"), dev, cache, enc, v.ticket(), spec.x, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
                    .bn32_ks4 => dispatchSingle(w8a16_graphs.graph_w8a16_rot_bf16_m8_bm16_bn32_ks4_f16.single, 16, 1, 4, false, w8a16_graphs.rotSmemBytes(1, 4, 8), "x", bundleOf("nax_int8_w8a16_rot_bf16_m8_bm16_bn32_ks4_f16"), dev, cache, enc, v.ticket(), spec.x, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
                    .bn32_ks2 => error.UnsupportedOperation,
                },
                .float32 => switch (spec.cfg) {
                    .bn64_ks2 => dispatchSingle(w8a16_graphs.graph_w8a16_rot_bf16_m8_bm16_bn64_ks2_f32.single, 16, 2, 2, false, w8a16_graphs.rotSmemBytes(2, 2, 8), "x", bundleOf("nax_int8_w8a16_rot_bf16_m8_bm16_bn64_ks2_f32"), dev, cache, enc, v.ticket(), spec.x, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
                    .bn32_ks4 => dispatchSingle(w8a16_graphs.graph_w8a16_rot_bf16_m8_bm16_bn32_ks4_f32.single, 16, 1, 4, false, w8a16_graphs.rotSmemBytes(1, 4, 8), "x", bundleOf("nax_int8_w8a16_rot_bf16_m8_bm16_bn32_ks4_f32"), dev, cache, enc, v.ticket(), spec.x, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
                    .bn32_ks2 => error.UnsupportedOperation,
                },
                else => error.UnsupportedDType,
            },
            .bm8 => switch (d.out_dtype) {
                .bfloat16 => switch (spec.cfg) {
                    .bn64_ks2 => if (use_m4)
                        dispatchSingle(w8a16_graphs.graph_w8a16_rot_bf16_m4_bm8_bn64_ks2_bf16.single, 8, 2, 2, false, w8a16_graphs.rotSmemBytes(2, 2, 4), "x", bundleOf("nax_int8_w8a16_rot_bf16_m4_bm8_bn64_ks2_bf16"), dev, cache, enc, v.ticket(), spec.x, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim)
                    else
                        dispatchSingle(w8a16_graphs.graph_w8a16_rot_bf16_m8_bm8_bn64_ks2_bf16.single, 8, 2, 2, false, w8a16_graphs.rotSmemBytes(2, 2, 8), "x", bundleOf("nax_int8_w8a16_rot_bf16_m8_bm8_bn64_ks2_bf16"), dev, cache, enc, v.ticket(), spec.x, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
                    .bn32_ks4 => if (use_m4)
                        dispatchSingle(w8a16_graphs.graph_w8a16_rot_bf16_m4_bm8_bn32_ks4_bf16.single, 8, 1, 4, false, w8a16_graphs.rotSmemBytes(1, 4, 4), "x", bundleOf("nax_int8_w8a16_rot_bf16_m4_bm8_bn32_ks4_bf16"), dev, cache, enc, v.ticket(), spec.x, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim)
                    else
                        dispatchSingle(w8a16_graphs.graph_w8a16_rot_bf16_m8_bm8_bn32_ks4_bf16.single, 8, 1, 4, false, w8a16_graphs.rotSmemBytes(1, 4, 8), "x", bundleOf("nax_int8_w8a16_rot_bf16_m8_bm8_bn32_ks4_bf16"), dev, cache, enc, v.ticket(), spec.x, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
                    .bn32_ks2 => if (use_m4)
                        dispatchSingle(w8a16_graphs.graph_w8a16_rot_bf16_m4_bm8_bn32_ks2_bf16.single, 8, 1, 2, false, w8a16_graphs.rotSmemBytes(1, 2, 4), "x", bundleOf("nax_int8_w8a16_rot_bf16_m4_bm8_bn32_ks2_bf16"), dev, cache, enc, v.ticket(), spec.x, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim)
                    else
                        dispatchSingle(w8a16_graphs.graph_w8a16_rot_bf16_m8_bm8_bn32_ks2_bf16.single, 8, 1, 2, false, w8a16_graphs.rotSmemBytes(1, 2, 8), "x", bundleOf("nax_int8_w8a16_rot_bf16_m8_bm8_bn32_ks2_bf16"), dev, cache, enc, v.ticket(), spec.x, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
                },
                else => error.UnsupportedDType,
            },
        },
        .float16 => blk_f16: {
            if (spec.bm != .bm16) break :blk_f16 error.UnsupportedOperation;
            break :blk_f16 switch (spec.cfg) {
                .bn64_ks2 => switch (d.out_dtype) {
                    .bfloat16 => dispatchSingle(w8a16_graphs.graph_w8a16_rot_f16_m8_bm16_bn64_ks2_bf16.single, 16, 2, 2, false, w8a16_graphs.rotSmemBytes(2, 2, 8), "x", bundleOf("nax_int8_w8a16_rot_f16_m8_bm16_bn64_ks2_bf16"), dev, cache, enc, v.ticket(), spec.x, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
                    .float16 => dispatchSingle(w8a16_graphs.graph_w8a16_rot_f16_m8_bm16_bn64_ks2_f16.single, 16, 2, 2, false, w8a16_graphs.rotSmemBytes(2, 2, 8), "x", bundleOf("nax_int8_w8a16_rot_f16_m8_bm16_bn64_ks2_f16"), dev, cache, enc, v.ticket(), spec.x, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
                    else => error.UnsupportedDType,
                },
                .bn32_ks4 => switch (d.out_dtype) {
                    .bfloat16 => dispatchSingle(w8a16_graphs.graph_w8a16_rot_f16_m8_bm16_bn32_ks4_bf16.single, 16, 1, 4, false, w8a16_graphs.rotSmemBytes(1, 4, 8), "x", bundleOf("nax_int8_w8a16_rot_f16_m8_bm16_bn32_ks4_bf16"), dev, cache, enc, v.ticket(), spec.x, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
                    .float16 => dispatchSingle(w8a16_graphs.graph_w8a16_rot_f16_m8_bm16_bn32_ks4_f16.single, 16, 1, 4, false, w8a16_graphs.rotSmemBytes(1, 4, 8), "x", bundleOf("nax_int8_w8a16_rot_f16_m8_bm16_bn32_ks4_f16"), dev, cache, enc, v.ticket(), spec.x, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
                    else => error.UnsupportedDType,
                },
                .bn32_ks2 => error.UnsupportedOperation,
            };
        },
        .float32 => blk_f32: {
            if (spec.bm != .bm16) break :blk_f32 error.UnsupportedOperation;
            break :blk_f32 switch (spec.cfg) {
                .bn64_ks2 => switch (d.out_dtype) {
                    .bfloat16 => dispatchSingle(w8a16_graphs.graph_w8a16_rot_f32_m8_bm16_bn64_ks2_bf16.single, 16, 2, 2, false, w8a16_graphs.rotSmemBytes(2, 2, 8), "x", bundleOf("nax_int8_w8a16_rot_f32_m8_bm16_bn64_ks2_bf16"), dev, cache, enc, v.ticket(), spec.x, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
                    .float32 => dispatchSingle(w8a16_graphs.graph_w8a16_rot_f32_m8_bm16_bn64_ks2_f32.single, 16, 2, 2, false, w8a16_graphs.rotSmemBytes(2, 2, 8), "x", bundleOf("nax_int8_w8a16_rot_f32_m8_bm16_bn64_ks2_f32"), dev, cache, enc, v.ticket(), spec.x, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
                    else => error.UnsupportedDType,
                },
                .bn32_ks4 => switch (d.out_dtype) {
                    .bfloat16 => dispatchSingle(w8a16_graphs.graph_w8a16_rot_f32_m8_bm16_bn32_ks4_bf16.single, 16, 1, 4, false, w8a16_graphs.rotSmemBytes(1, 4, 8), "x", bundleOf("nax_int8_w8a16_rot_f32_m8_bm16_bn32_ks4_bf16"), dev, cache, enc, v.ticket(), spec.x, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
                    .float32 => dispatchSingle(w8a16_graphs.graph_w8a16_rot_f32_m8_bm16_bn32_ks4_f32.single, 16, 1, 4, false, w8a16_graphs.rotSmemBytes(1, 4, 8), "x", bundleOf("nax_int8_w8a16_rot_f32_m8_bm16_bn32_ks4_f32"), dev, cache, enc, v.ticket(), spec.x, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
                    else => error.UnsupportedDType,
                },
                .bn32_ks2 => error.UnsupportedOperation,
            };
        },
        else => error.UnsupportedDType,
    };
}

// ── 4. HW RF Row-Scale (`M = 1..16`, `ws [N]`, single + `MULTI3`) ────────────

pub const W8A16HwSpec = struct {
    x_rot: qs.Tensor,
    wq: qs.Tensor,
    ws: qs.Tensor,
    y: qs.Tensor,
    cfg: W8A16HwCfg = .bn64_ks2,
};

fn validateHwSingleDims(
    facts: *const op_contract.Facts(W8A16SingleArg),
    _: void,
) op_contract.Error!op_contract.Need(W8A16SingleArg, W8A16SingleDims) {
    const xf = facts.get(.x_rot) orelse return error.InvalidShape;
    const wqf = facts.get(.wq) orelse return error.InvalidShape;
    const wsf = facts.get(.ws) orelse return error.InvalidShape;
    const yf = facts.get(.y) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n = try op_contract.checkedPosDimU32(wqf.shape[0]);
    if (m < 1 or m > HW_MAX_M) return error.InvalidShape;
    if (wqf.shape[1] != xf.shape[1]) return error.InvalidShape;
    if (k < HW_MIN_K or (k % HW_MIN_K) != 0 or k > MAX_K) return error.InvalidShape;
    if (wsf.shape[0] != wqf.shape[0]) return error.InvalidShape;
    if (yf.shape[0] != xf.shape[0] or yf.shape[1] != wqf.shape[0]) return error.InvalidShape;
    if ((@as(u64, n) + 31) / 32 * 128 > std.math.maxInt(i32)) return error.InvalidShape;

    const y_align: usize = if (yf.dtype == .float32) 4 else 2;
    if (!op_contract.isByteOffsetAligned(xf, 2) or
        !op_contract.isByteOffsetAligned(wsf, 4) or
        !op_contract.isByteOffsetAligned(yf, y_align))
    {
        return error.InvalidShape;
    }

    return .{
        .dims = .{ .m_rows = m, .n_cols = n, .k_dim = k, .out_dtype = yf.dtype },
        .elems = .init(.{
            .x_rot = try op_contract.checkedMulU64(m, k),
            .wq = try op_contract.checkedMulU64(n, k),
            .ws = n,
            .y = try op_contract.checkedMulU64(m, n),
        }),
    };
}

pub const W8A16_HW_SINGLE_CONTRACT: op_contract.OpContract(W8A16SingleArg, Route, void, W8A16SingleDims) = .{
    .args = .init(.{
        .x_rot = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .wq = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ws = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = OUT_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.nax_int8_w8a16_hw_bn64_ks2_bf16_metal_fn,
            fusion_gen.nax_int8_w8a16_hw_bn64_ks2_f16_metal_fn,
            fusion_gen.nax_int8_w8a16_hw_bn64_ks2_f32_metal_fn,
            fusion_gen.nax_int8_w8a16_hw_bn32_ks4_bf16_metal_fn,
            fusion_gen.nax_int8_w8a16_hw_bn32_ks4_f16_metal_fn,
            fusion_gen.nax_int8_w8a16_hw_bn32_ks4_f32_metal_fn,
        },
    }),
    .dims = validateHwSingleDims,
};

pub fn encodeW8A16HwPreRotated(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: W8A16HwSpec,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(W8A16SingleArg) = .init(.{
        .x_rot = spec.x_rot.facts(),
        .wq = spec.wq.facts(),
        .ws = spec.ws.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&W8A16_HW_SINGLE_CONTRACT, .metal, &facts, {});
    const d = v.dims;
    return switch (spec.cfg) {
        .bn64_ks2 => switch (d.out_dtype) {
            .bfloat16 => dispatchSingle(w8a16_graphs.graph_w8a16_hw_bn64_ks2_bf16.single, 16, 2, 2, false, w8a16_graphs.redSmemBytes(2, 2), "x_rot", bundleOf("nax_int8_w8a16_hw_bn64_ks2_bf16"), dev, cache, enc, v.ticket(), spec.x_rot, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
            .float16 => dispatchSingle(w8a16_graphs.graph_w8a16_hw_bn64_ks2_f16.single, 16, 2, 2, false, w8a16_graphs.redSmemBytes(2, 2), "x_rot", bundleOf("nax_int8_w8a16_hw_bn64_ks2_f16"), dev, cache, enc, v.ticket(), spec.x_rot, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
            .float32 => dispatchSingle(w8a16_graphs.graph_w8a16_hw_bn64_ks2_f32.single, 16, 2, 2, false, w8a16_graphs.redSmemBytes(2, 2), "x_rot", bundleOf("nax_int8_w8a16_hw_bn64_ks2_f32"), dev, cache, enc, v.ticket(), spec.x_rot, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
            else => error.UnsupportedDType,
        },
        .bn32_ks4 => switch (d.out_dtype) {
            .bfloat16 => dispatchSingle(w8a16_graphs.graph_w8a16_hw_bn32_ks4_bf16.single, 16, 1, 4, false, w8a16_graphs.redSmemBytes(1, 4), "x_rot", bundleOf("nax_int8_w8a16_hw_bn32_ks4_bf16"), dev, cache, enc, v.ticket(), spec.x_rot, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
            .float16 => dispatchSingle(w8a16_graphs.graph_w8a16_hw_bn32_ks4_f16.single, 16, 1, 4, false, w8a16_graphs.redSmemBytes(1, 4), "x_rot", bundleOf("nax_int8_w8a16_hw_bn32_ks4_f16"), dev, cache, enc, v.ticket(), spec.x_rot, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
            .float32 => dispatchSingle(w8a16_graphs.graph_w8a16_hw_bn32_ks4_f32.single, 16, 1, 4, false, w8a16_graphs.redSmemBytes(1, 4), "x_rot", bundleOf("nax_int8_w8a16_hw_bn32_ks4_f32"), dev, cache, enc, v.ticket(), spec.x_rot, spec.wq, spec.ws, spec.y, d.m_rows, d.n_cols, d.k_dim),
            else => error.UnsupportedDType,
        },
    };
}

pub const W8A16HwMulti3Spec = struct {
    x0: qs.Tensor,
    x1: qs.Tensor,
    x2: qs.Tensor,
    wq: qs.Tensor,
    ws: qs.Tensor,
    y: qs.Tensor,
    n_split0: u32,
    n_split1: u32,
    cfg: W8A16HwCfg = .bn64_ks2,
};

pub const W8A16_HW_MULTI3_CONTRACT: op_contract.OpContract(W8A16Multi3Arg, Route, Multi3Extra, W8A16Multi3Dims) = .{
    .args = .init(.{
        .x0 = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .x1 = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .x2 = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .wq = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ws = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.nax_int8_w8a16_hw_m3_bn64_ks2_bf16_metal_fn,
            fusion_gen.nax_int8_w8a16_hw_m3_bn32_ks4_bf16_metal_fn,
        },
    }),
    .dims = validateMulti3Dims,
};

pub fn encodeW8A16HwPreRotatedMulti3(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: W8A16HwMulti3Spec,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(W8A16Multi3Arg) = .init(.{
        .x0 = spec.x0.facts(),
        .x1 = spec.x1.facts(),
        .x2 = spec.x2.facts(),
        .wq = spec.wq.facts(),
        .ws = spec.ws.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&W8A16_HW_MULTI3_CONTRACT, .metal, &facts, .{
        .n_split0 = spec.n_split0,
        .n_split1 = spec.n_split1,
        .is_hw_rf = true,
    });
    const d = v.dims;
    return switch (spec.cfg) {
        .bn64_ks2 => dispatchMulti3(w8a16_graphs.graph_w8a16_hw_m3_bn64_ks2_bf16.single, 16, 2, 2, false, bundleOf("nax_int8_w8a16_hw_m3_bn64_ks2_bf16"), dev, cache, enc, v.ticket(), spec.x0, spec.x1, spec.x2, spec.wq, spec.ws, spec.y, d),
        .bn32_ks4 => dispatchMulti3(w8a16_graphs.graph_w8a16_hw_m3_bn32_ks4_bf16.single, 16, 1, 4, false, bundleOf("nax_int8_w8a16_hw_m3_bn32_ks4_bf16"), dev, cache, enc, v.ticket(), spec.x0, spec.x1, spec.x2, spec.wq, spec.ws, spec.y, d),
    };
}

fn makeFacts(shape: []const usize, dtype: qs.DType, buf_id: usize) op_contract.ArgFacts {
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

test "nax_int8/w8a16: contracts accept valid B256F/MULTI3/ROT_X/HW shapes and refuse invalid inputs" {
    // B256F single served shape L248: [32, 4096] x [2048, 4096]
    const b256_ok = op_contract.Facts(W8A16SingleArg).init(.{
        .x_rot = makeFacts(&.{ 32, 4096 }, .bfloat16, 1),
        .wq = makeFacts(&.{ 2048, 4096 }, .int8, 2),
        .ws = makeFacts(&.{ 16, 2048 }, .float32, 3),
        .y = makeFacts(&.{ 32, 2048 }, .bfloat16, 4),
    });
    const bv = try op_contract.validate(&W8A16_B256_SINGLE_CONTRACT, .metal, &b256_ok, {});
    try std.testing.expectEqual(@as(u32, 32), bv.dims.m_rows);

    // Refuse M=33, K=128, ws 1D, output alias
    var b256_m33 = b256_ok;
    b256_m33.set(.x_rot, makeFacts(&.{ 33, 4096 }, .bfloat16, 1));
    b256_m33.set(.y, makeFacts(&.{ 33, 2048 }, .bfloat16, 4));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&W8A16_B256_SINGLE_CONTRACT, .metal, &b256_m33, {}));

    var b256_k128 = b256_ok;
    b256_k128.set(.x_rot, makeFacts(&.{ 4, 128 }, .bfloat16, 1));
    b256_k128.set(.wq, makeFacts(&.{ 64, 128 }, .int8, 2));
    b256_k128.set(.ws, makeFacts(&.{ 1, 64 }, .float32, 3));
    b256_k128.set(.y, makeFacts(&.{ 4, 64 }, .bfloat16, 4));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&W8A16_B256_SINGLE_CONTRACT, .metal, &b256_k128, {}));

    var b256_alias = b256_ok;
    b256_alias.set(.y, makeFacts(&.{ 32, 2048 }, .bfloat16, 1));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&W8A16_B256_SINGLE_CONTRACT, .metal, &b256_alias, {}));

    // MULTI3 valid & bad split alignment
    const m3_ok = op_contract.Facts(W8A16Multi3Arg).init(.{
        .x0 = makeFacts(&.{ 8, 2048 }, .bfloat16, 10),
        .x1 = makeFacts(&.{ 8, 2048 }, .bfloat16, 11),
        .x2 = makeFacts(&.{ 8, 2048 }, .bfloat16, 12),
        .wq = makeFacts(&.{ 192, 2048 }, .int8, 13),
        .ws = makeFacts(&.{ 8, 192 }, .float32, 14),
        .y = makeFacts(&.{ 8, 192 }, .bfloat16, 15),
    });
    _ = try op_contract.validate(&W8A16_B256_MULTI3_CONTRACT, .metal, &m3_ok, .{ .n_split0 = 64, .n_split1 = 128, .is_hw_rf = false });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&W8A16_B256_MULTI3_CONTRACT, .metal, &m3_ok, .{ .n_split0 = 48, .n_split1 = 128, .is_hw_rf = false }));

    // ROT_X valid M=8 & refuses M=9 or 8-byte unaligned x
    const rot_ok = op_contract.Facts(W8A16RotXArg).init(.{
        .x = makeFacts(&.{ 8, 512 }, .bfloat16, 20),
        .wq = makeFacts(&.{ 64, 512 }, .int8, 21),
        .ws = makeFacts(&.{ 2, 64 }, .float32, 22),
        .y = makeFacts(&.{ 8, 64 }, .bfloat16, 23),
    });
    _ = try op_contract.validate(&W8A16_B256_ROTX_CONTRACT, .metal, &rot_ok, {});
    var rot_m9 = rot_ok;
    rot_m9.set(.x, makeFacts(&.{ 9, 512 }, .bfloat16, 20));
    rot_m9.set(.y, makeFacts(&.{ 9, 64 }, .bfloat16, 23));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&W8A16_B256_ROTX_CONTRACT, .metal, &rot_m9, {}));

    // HW RF valid M=16, K=64 & refuses M=17 or K=32
    const hw_ok = op_contract.Facts(W8A16SingleArg).init(.{
        .x_rot = makeFacts(&.{ 16, 64 }, .bfloat16, 30),
        .wq = makeFacts(&.{ 100, 64 }, .int8, 31),
        .ws = makeFacts(&.{100}, .float32, 32),
        .y = makeFacts(&.{ 16, 100 }, .float32, 33),
    });
    _ = try op_contract.validate(&W8A16_HW_SINGLE_CONTRACT, .metal, &hw_ok, {});
    var hw_m17 = hw_ok;
    hw_m17.set(.x_rot, makeFacts(&.{ 17, 64 }, .bfloat16, 30));
    hw_m17.set(.y, makeFacts(&.{ 17, 100 }, .float32, 33));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&W8A16_HW_SINGLE_CONTRACT, .metal, &hw_m17, {}));
}
