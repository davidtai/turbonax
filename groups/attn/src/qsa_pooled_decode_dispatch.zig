// SPDX-License-Identifier: Apache-2.0
//! CBC-validated typed runtime dispatcher for `QsaScoreDecodePooledCore` (`QSA_KERNEL == 43`,
//! single-launch pooled `GroupKvPool` QSA decode scorer for ALL `B <= 256` lanes).
//! Zero default fields on all public structs (matching `turbonax-attn` contract).

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");

const op_contract = qs.op_contract;

pub const QsaScoreDecodePooledParams = graphs.QsaScoreDecodePooledParams;

pub const QsaScoreDecodePooledOptions = struct {
    n_lanes: u32,
    n_hist_tgs_max: u32,
    n_extra_max: u32,
    max_rows: u32,
};

pub const QsaScoreDecodePooledBuffers = struct {
    q_bat: qs.Tensor,
    kraw_bat: qs.Tensor,
    pooled_k_pool: qs.Tensor,
    raw_tail_pool: qs.Tensor,
    knorm_b: qs.Tensor,
    gids_b: qs.Tensor,
    vflags_b: qs.Tensor,
    slot_rows: qs.Tensor,
    meta_b: qs.Tensor,
    dep_in: qs.Tensor,
    out_bat: qs.Tensor,
};

pub const DispatchResult = struct {
    grid: [3]u32,
    tg: [3]u32,
    max_tg_threads: u32,
};

pub const DispatchError = qs.Error || op_contract.Error || error{
    OccupancyFloorViolated,
};

pub const Route = enum(u8) { metal };
const Arg = enum(u8) { q_bat, kraw_bat, pooled_k_pool, raw_tail_pool, knorm_b, gids_b, vflags_b, slot_rows, meta_b, dep_in, out_bat };
const Dims = struct { n_lanes: u32, grid_x: u32, max_rows: u32 };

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

fn totalElems(f: op_contract.ArgFacts) op_contract.Error!u64 {
    if (f.ndim == 0) return error.InvalidShape;
    var acc: u64 = 1;
    for (0..f.ndim) |i| {
        const d = try op_contract.checkedPosDimU32(f.shape[i]);
        acc = try op_contract.checkedMulU64(acc, d);
    }
    return acc;
}

fn validateDims(facts: *const op_contract.Facts(Arg), opts: QsaScoreDecodePooledOptions) op_contract.Error!op_contract.Need(Arg, Dims) {
    if (opts.n_lanes == 0 or opts.n_lanes > 256) return error.InvalidShape;
    if (opts.max_rows == 0 or opts.max_rows > 16) return error.InvalidShape;
    const grid_x = std.math.add(u32, opts.n_hist_tgs_max, opts.n_extra_max) catch return error.InvalidShape;
    if (grid_x == 0) return error.InvalidShape;

    const qf = facts.get(.q_bat) orelse return error.InvalidShape;
    const kf = facts.get(.kraw_bat) orelse return error.InvalidShape;
    const pkf = facts.get(.pooled_k_pool) orelse return error.InvalidShape;
    const rtf = facts.get(.raw_tail_pool) orelse return error.InvalidShape;
    const knf = facts.get(.knorm_b) orelse return error.InvalidShape;
    const gf = facts.get(.gids_b) orelse return error.InvalidShape;
    const vf = facts.get(.vflags_b) orelse return error.InvalidShape;
    const srf = facts.get(.slot_rows) orelse return error.InvalidShape;
    const mf = facts.get(.meta_b) orelse return error.InvalidShape;
    const df = facts.get(.dep_in) orelse return error.InvalidShape;
    const of = facts.get(.out_bat) orelse return error.InvalidShape;

    if (knf.shape[0] != 128) return error.InvalidShape;
    if (srf.shape[0] < opts.n_lanes) return error.InvalidShape;
    if (mf.shape[0] < 16 + opts.n_lanes * 8) return error.InvalidShape;
    if (df.shape[0] < 1) return error.InvalidShape;
    if (of.shape[0] != opts.n_lanes) return error.InvalidShape;

    return .{
        .dims = .{ .n_lanes = opts.n_lanes, .grid_x = grid_x, .max_rows = opts.max_rows },
        .elems = .init(.{
            .q_bat = try totalElems(qf),
            .kraw_bat = try totalElems(kf),
            .pooled_k_pool = try totalElems(pkf),
            .raw_tail_pool = try totalElems(rtf),
            .knorm_b = 128,
            .gids_b = try totalElems(gf),
            .vflags_b = try totalElems(vf),
            .slot_rows = opts.n_lanes,
            .meta_b = 16 + opts.n_lanes * 8,
            .dep_in = 1,
            .out_bat = try totalElems(of),
        }),
    };
}

const CONTRACT: op_contract.OpContract(Arg, Route, QsaScoreDecodePooledOptions, Dims) = .{
    .args = .init(.{
        .q_bat = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(3, 4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .kraw_bat = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(2, 3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .pooled_k_pool = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .raw_tail_pool = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .knorm_b = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .gids_b = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .vflags_b = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .slot_rows = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .meta_b = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .dep_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .out_bat = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_score_decode_pooled_bf16_metal_fn} }),
    .dims = validateDims,
};

pub fn encodeQsaScoreDecodePooled(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: QsaScoreDecodePooledBuffers,
    opts: QsaScoreDecodePooledOptions,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(Arg) = .init(.{
        .q_bat = bufs.q_bat.facts(),
        .kraw_bat = bufs.kraw_bat.facts(),
        .pooled_k_pool = bufs.pooled_k_pool.facts(),
        .raw_tail_pool = bufs.raw_tail_pool.facts(),
        .knorm_b = bufs.knorm_b.facts(),
        .gids_b = bufs.gids_b.facts(),
        .vflags_b = bufs.vflags_b.facts(),
        .slot_rows = bufs.slot_rows.facts(),
        .meta_b = bufs.meta_b.facts(),
        .dep_in = bufs.dep_in.facts(),
        .out_bat = bufs.out_bat.facts(),
    });
    const v = try op_contract.validate(&CONTRACT, .metal, &facts, opts);
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qsa_score_decode_pooled_bf16_metal_fn,
        .msl_source = fusion_gen.qsa_score_decode_pooled_bf16_metal_msl,
        .math_mode = fusion_gen.qsa_score_decode_pooled_bf16_metal_math_mode,
    });
    if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;

    const root = graphs.graph_qsa_score_decode_pooled_bf16.single;
    const p: QsaScoreDecodePooledParams = .{ .max_rows = v.dims.max_rows };
    const grid = [3]u32{ v.dims.grid_x, 1, v.dims.n_lanes };
    const tg = [3]u32{ 256, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(bufs.q_bat, comptime bufSlot(root, "q_bat"));
    try enc.setTensorReadOnly(bufs.kraw_bat, comptime bufSlot(root, "kraw_bat"));
    try enc.setTensorReadOnly(bufs.pooled_k_pool, comptime bufSlot(root, "pooled_k_pool"));
    try enc.setTensorReadOnly(bufs.raw_tail_pool, comptime bufSlot(root, "raw_tail_pool"));
    try enc.setTensorReadOnly(bufs.knorm_b, comptime bufSlot(root, "knorm_b"));
    try enc.setTensorReadOnly(bufs.gids_b, comptime bufSlot(root, "gids_b"));
    try enc.setTensorReadOnly(bufs.vflags_b, comptime bufSlot(root, "vflags_b"));
    try enc.setTensorReadOnly(bufs.slot_rows, comptime bufSlot(root, "slot_rows"));
    try enc.setTensorReadOnly(bufs.meta_b, comptime bufSlot(root, "meta_b"));
    try enc.setTensorReadOnly(bufs.dep_in, comptime bufSlot(root, "dep_in"));
    try enc.setTensor(bufs.out_bat, comptime bufSlot(root, "out_bat"));
    try enc.setValue(QsaScoreDecodePooledParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

test "turbonax-attn qsa_pooled_decode: ABI parameter size" {
    try std.testing.expectEqual(@as(usize, 4), @sizeOf(QsaScoreDecodePooledParams));
}
