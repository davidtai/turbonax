// SPDX-License-Identifier: Apache-2.0
//! Dispatch of `PleGateNormStockCore` (`ple_gate_norm_stock_split_bf16`): the PLE gate and its three norms with the
//! rounding of Qwen4's stock model, for every row count.
//!
//! The caller issues `enc.memoryBarrierBuffers()` before the call if an input was written in the same encoder, and
//! again before `encodePleConv` reads `gv` and `gvn`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;

pub const TG_THREADS: u32 = graphs.PLE_STOCK_TG_THREADS;
const HC: u32 = graphs.SUPPORTED_HC;
const HIDDEN: u32 = graphs.SUPPORTED_HIDDEN;
const K: u32 = graphs.SUPPORTED_K;
const ROOT = graphs.graph_ple_gate_norm_stock_split_bf16.single;

pub const PleGateNormStockSpec = struct {
    /// `[M, 8192]` or `[M, 4, 2048]`, BF16.
    key: qs.Tensor,
    /// `[M, 2048]`, BF16.
    value: qs.Tensor,
    /// `[M, 8192]` or `[M, 4, 2048]`, BF16.
    stream_in: qs.Tensor,
    /// `[8192]` or `[4, 2048]`, BF16.
    norm_key: qs.Tensor,
    norm_query: qs.Tensor,
    norm_conv: qs.Tensor,
    /// The norm scales are `norm_add + w` in F32: 1 for weights as stored, 0 for weights that hold `1 + w`.
    norm_add: f32,
    /// Outputs, same shapes as `stream_in`: the gated value, and its norm.
    gv: qs.Tensor,
    gvn: qs.Tensor,
    eps: f32,
};

pub const PleGateNormStockArg = enum(u8) { key, value, stream_in, norm_key, norm_query, norm_conv, gv, gvn };
pub const PleGateNormStockExtra = struct { eps: f32, norm_add: f32 };
pub const PleGateNormStockDims = struct { m_rows: u32 };

fn streamRows(f: op_contract.ArgFacts) op_contract.Error!u32 {
    const flat = f.ndim == 2 and f.shape[1] == K;
    const split = f.ndim == 3 and f.shape[1] == HC and f.shape[2] == HIDDEN;
    if (!flat and !split) return error.InvalidShape;
    return op_contract.checkedPosDimU32(f.shape[0]);
}

fn validateDims(
    facts: *const op_contract.Facts(PleGateNormStockArg),
    extra: PleGateNormStockExtra,
) op_contract.Error!op_contract.Need(PleGateNormStockArg, PleGateNormStockDims) {
    if (!std.math.isFinite(extra.eps) or extra.eps <= 0.0) return error.InvalidShape;
    if (extra.norm_add != 0.0 and extra.norm_add != 1.0) return error.InvalidShape;

    const m = try streamRows(facts.get(.stream_in) orelse return error.InvalidShape);
    inline for (.{ .key, .gv, .gvn }) |a| {
        if (try streamRows(facts.get(a) orelse return error.InvalidShape) != m) return error.InvalidShape;
    }
    const vf = facts.get(.value) orelse return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(vf.shape[0]) != m or vf.shape[1] != HIDDEN) return error.InvalidShape;
    inline for (.{ .norm_key, .norm_query, .norm_conv }) |a| {
        const f = facts.get(a) orelse return error.InvalidShape;
        const flat = f.ndim == 1 and f.shape[0] == K;
        const split = f.ndim == 2 and f.shape[0] == HC and f.shape[1] == HIDDEN;
        if (!flat and !split) return error.InvalidShape;
    }
    // The core reads and writes 4 values at a time.
    inline for (std.enums.values(PleGateNormStockArg)) |a| {
        if (!op_contract.isByteOffsetAligned(facts.get(a) orelse return error.InvalidShape, 8)) return error.InvalidShape;
    }

    const rows_k = try op_contract.checkedMulU64(m, K);
    return .{
        .dims = .{ .m_rows = m },
        .elems = .init(.{
            .key = rows_k,
            .value = try op_contract.checkedMulU64(m, HIDDEN),
            .stream_in = rows_k,
            .norm_key = K,
            .norm_query = K,
            .norm_conv = K,
            .gv = rows_k,
            .gvn = rows_k,
        }),
    };
}

fn arg(comptime role: anytype, rank: op_contract.Rank) op_contract.ArgContract(common.Route) {
    return .{ .role = role, .required = true, .rank = rank, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null };
}

pub const PLE_GATE_NORM_STOCK_CONTRACT: op_contract.OpContract(
    PleGateNormStockArg,
    common.Route,
    PleGateNormStockExtra,
    PleGateNormStockDims,
) = .{
    .args = .init(.{
        .key = arg(.buffer_ro, op_contract.Rank.range(2, 3)),
        .value = arg(.buffer_ro, op_contract.Rank.exact(2)),
        .stream_in = arg(.buffer_ro, op_contract.Rank.range(2, 3)),
        .norm_key = arg(.buffer_ro, op_contract.Rank.range(1, 2)),
        .norm_query = arg(.buffer_ro, op_contract.Rank.range(1, 2)),
        .norm_conv = arg(.buffer_ro, op_contract.Rank.range(1, 2)),
        .gv = arg(.buffer_wo, op_contract.Rank.range(2, 3)),
        .gvn = arg(.buffer_wo, op_contract.Rank.range(2, 3)),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.ple_gate_norm_stock_split_bf16_metal_fn} }),
    .dims = validateDims,
};

pub const PLE_GATE_NORM_STOCK_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.ple_gate_norm_stock_split_bf16_metal_fn,
    .msl_source = fusion_gen.ple_gate_norm_stock_split_bf16_metal_msl,
    .math_mode = fusion_gen.ple_gate_norm_stock_split_bf16_metal_math_mode,
};

pub fn encodePleGateNormStockWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: PleGateNormStockSpec,
) common.DispatchError!common.DispatchResult {
    const bundle = PLE_GATE_NORM_STOCK_BUNDLE;
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.UnvalidatedDispatch;
    const facts: op_contract.Facts(PleGateNormStockArg) = .init(.{
        .key = spec.key.facts(),
        .value = spec.value.facts(),
        .stream_in = spec.stream_in.facts(),
        .norm_key = spec.norm_key.facts(),
        .norm_query = spec.norm_query.facts(),
        .norm_conv = spec.norm_conv.facts(),
        .gv = spec.gv.facts(),
        .gvn = spec.gvn.facts(),
    });
    const v = try op_contract.validate(&PLE_GATE_NORM_STOCK_CONTRACT, .metal, &facts, .{ .eps = spec.eps, .norm_add = spec.norm_add });
    if (pso.max_tg_threads < TG_THREADS or pso.simd_width != 32) return error.OccupancyFloorFailed;

    const p: graphs.PleGateNormStockParams = .{ .eps = spec.eps, .norm_add = spec.norm_add };
    const grid: [3]u32 = .{ HC, v.dims.m_rows, 1 };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.key, comptime common.bufSlot(ROOT, "key"));
    try enc.setTensorReadOnly(spec.value, comptime common.bufSlot(ROOT, "value"));
    try enc.setTensorReadOnly(spec.stream_in, comptime common.bufSlot(ROOT, "stream_in"));
    try enc.setTensorReadOnly(spec.norm_key, comptime common.bufSlot(ROOT, "norm_key"));
    try enc.setTensorReadOnly(spec.norm_query, comptime common.bufSlot(ROOT, "norm_query"));
    try enc.setTensorReadOnly(spec.norm_conv, comptime common.bufSlot(ROOT, "norm_conv"));
    try enc.setTensor(spec.gv, comptime common.bufSlot(ROOT, "gv"));
    try enc.setTensor(spec.gvn, comptime common.bufSlot(ROOT, "gvn"));
    try enc.setValue(graphs.PleGateNormStockParams, &p, comptime common.paramsSlot(ROOT));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = graphs.PLE_STOCK_SMEM_BYTES,
        },
    };
}

pub fn encodePleGateNormStock(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: PleGateNormStockSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, PLE_GATE_NORM_STOCK_BUNDLE);
    return encodePleGateNormStockWithPso(enc, pso, spec);
}

test "hc ple stock: accepts every row count and refuses wrong shapes, weights and offsets" {
    const fake = common.makeFakeFacts;
    const extra: PleGateNormStockExtra = .{ .eps = 1e-6, .norm_add = 1.0 };
    for ([_]usize{ 1, 2, 16, 17, 64, 65, 512, 18432 }) |m| {
        const base: op_contract.Facts(PleGateNormStockArg) = .init(.{
            .key = fake(&.{ m, 8192 }, .bfloat16, 1),
            .value = fake(&.{ m, 2048 }, .bfloat16, 2),
            .stream_in = fake(&.{ m, 4, 2048 }, .bfloat16, 3),
            .norm_key = fake(&.{ 4, 2048 }, .bfloat16, 4),
            .norm_query = fake(&.{8192}, .bfloat16, 5),
            .norm_conv = fake(&.{ 4, 2048 }, .bfloat16, 6),
            .gv = fake(&.{ m, 4, 2048 }, .bfloat16, 7),
            .gvn = fake(&.{ m, 8192 }, .bfloat16, 8),
        });
        const ok = try op_contract.validate(&PLE_GATE_NORM_STOCK_CONTRACT, .metal, &base, extra);
        try std.testing.expectEqual(@as(u32, @intCast(m)), ok.dims.m_rows);

        const bad = [_]struct { a: PleGateNormStockArg, f: op_contract.ArgFacts }{
            .{ .a = .key, .f = fake(&.{ m + 1, 8192 }, .bfloat16, 1) },
            .{ .a = .value, .f = fake(&.{ m, 8192 }, .bfloat16, 2) },
            .{ .a = .norm_query, .f = fake(&.{2048}, .bfloat16, 5) },
            .{ .a = .gv, .f = fake(&.{ m, 2048 }, .bfloat16, 7) },
            .{ .a = .gvn, .f = fake(&.{ m, 8192 }, .bfloat16, 3) }, // the buffer of `stream_in`
        };
        for (bad) |c| {
            var f = base;
            f.set(c.a, c.f);
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&PLE_GATE_NORM_STOCK_CONTRACT, .metal, &f, extra));
        }
        for ([_]f32{ 0.5, -1.0, std.math.nan(f32) }) |add| {
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&PLE_GATE_NORM_STOCK_CONTRACT, .metal, &base, .{ .eps = 1e-6, .norm_add = add }));
        }
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&PLE_GATE_NORM_STOCK_CONTRACT, .metal, &base, .{ .eps = 0.0, .norm_add = 1.0 }));
    }
}
