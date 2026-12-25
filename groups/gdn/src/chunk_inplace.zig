// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `gdn_chunk_inplace_bf16`
//! (`GdnChunkInplaceCore`): in-place Gated Delta Net chunkwise recurrent state update.
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Whenever inputs or `state_io` were
//! written earlier in the same compute encoder, the caller MUST issue `enc.memoryBarrierBuffers()`
//! before calling `encodeGdnChunk`, and again before any downstream kernel reads `state_io` or `y_out`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const TG_THREADS: u32 = 128;

pub const GdnChunkSpec = struct {
    /// Queries `[B, S, HK, DK]`, BF16, row-contiguous (`DK % 32 == 0`, `32 <= DK <= 256`).
    q_in: qs.Tensor,
    /// Keys `[B, S, HK, DK]`, BF16, row-contiguous.
    k_in: qs.Tensor,
    /// Values `[B, S, HV, DV]`, BF16, row-contiguous (`HV % HK == 0`).
    v_in: qs.Tensor,
    /// Log-decay gates `[B, S, HV]`, F32, row-contiguous.
    g_in: qs.Tensor,
    /// Update rates `[B, S, HV]`, F32, row-contiguous.
    beta_in: qs.Tensor,
    /// Recurrent state `[B, HV, DV, DK]`, F32, row-contiguous (updated in-place).
    state_io: qs.Tensor,
    /// Output `[B, S, HV, DV]`, BF16, row-contiguous, non-aliasing.
    y_out: qs.Tensor,
};

pub const GdnChunkArg = enum(u8) { q_in, k_in, v_in, g_in, beta_in, state_io, y_out };

pub const GdnChunkDims = struct {
    b_cnt: u32,
    seq_len: u32,
    hk: u32,
    hv: u32,
    dk: u32,
    dv: u32,
};

fn validateGdnChunkDims(
    facts: *const op_contract.Facts(GdnChunkArg),
    _: void,
) op_contract.Error!op_contract.Need(GdnChunkArg, GdnChunkDims) {
    const qf = facts.get(.q_in) orelse return error.InvalidShape;
    const kf = facts.get(.k_in) orelse return error.InvalidShape;
    const vf = facts.get(.v_in) orelse return error.InvalidShape;
    const gf = facts.get(.g_in) orelse return error.InvalidShape;
    const bf = facts.get(.beta_in) orelse return error.InvalidShape;
    const sf = facts.get(.state_io) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;

    const b = try op_contract.checkedPosDimU32(qf.shape[0]);
    const s = try op_contract.checkedPosDimU32(qf.shape[1]);
    const hk = try op_contract.checkedPosDimU32(qf.shape[2]);
    const dk = try op_contract.checkedPosDimU32(qf.shape[3]);
    if ((dk % 32) != 0 or dk > 256) return error.InvalidShape;

    if (kf.shape[0] != qf.shape[0] or kf.shape[1] != qf.shape[1] or kf.shape[2] != qf.shape[2] or kf.shape[3] != qf.shape[3]) {
        return error.InvalidShape;
    }
    const hv = try op_contract.checkedPosDimU32(vf.shape[2]);
    const dv = try op_contract.checkedPosDimU32(vf.shape[3]);
    if ((hv % hk) != 0) return error.InvalidShape;
    if (vf.shape[0] != qf.shape[0] or vf.shape[1] != qf.shape[1]) return error.InvalidShape;
    if (gf.shape[0] != qf.shape[0] or gf.shape[1] != qf.shape[1] or gf.shape[2] != vf.shape[2]) return error.InvalidShape;
    if (bf.shape[0] != qf.shape[0] or bf.shape[1] != qf.shape[1] or bf.shape[2] != vf.shape[2]) return error.InvalidShape;
    if (sf.shape[0] != qf.shape[0] or sf.shape[1] != vf.shape[2] or sf.shape[2] != vf.shape[3] or sf.shape[3] != qf.shape[3]) return error.InvalidShape;
    if (yf.shape[0] != vf.shape[0] or yf.shape[1] != vf.shape[1] or yf.shape[2] != vf.shape[2] or yf.shape[3] != vf.shape[3]) return error.InvalidShape;

    const bs = try op_contract.checkedMulU64(b, s);
    const qk_elems = try op_contract.checkedMulU64(bs, try op_contract.checkedMulU64(hk, dk));
    const v_elems = try op_contract.checkedMulU64(bs, try op_contract.checkedMulU64(hv, dv));
    const gb_elems = try op_contract.checkedMulU64(bs, hv);
    const st_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(b, hv), try op_contract.checkedMulU64(dk, dv));

    return .{
        .dims = .{ .b_cnt = b, .seq_len = s, .hk = hk, .hv = hv, .dk = dk, .dv = dv },
        .elems = .init(.{
            .q_in = qk_elems,
            .k_in = qk_elems,
            .v_in = v_elems,
            .g_in = gb_elems,
            .beta_in = gb_elems,
            .state_io = st_elems,
            .y_out = v_elems,
        }),
    };
}

pub const GDN_CHUNK_CONTRACT: op_contract.OpContract(GdnChunkArg, common.Route, void, GdnChunkDims) = .{
    .args = .init(.{
        .q_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .k_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .v_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .g_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .beta_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .state_io = .{ .role = .buffer_rw, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{fusion_gen.gdn_chunk_inplace_bf16_metal_fn},
    }),
    .dims = validateGdnChunkDims,
};

pub fn encodeGdnChunk(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: GdnChunkSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(GdnChunkArg) = .init(.{
        .q_in = spec.q_in.facts(),
        .k_in = spec.k_in.facts(),
        .v_in = spec.v_in.facts(),
        .g_in = spec.g_in.facts(),
        .beta_in = spec.beta_in.facts(),
        .state_io = spec.state_io.facts(),
        .y_out = spec.y_out.facts(),
    });
    const v = try op_contract.validate(&GDN_CHUNK_CONTRACT, .metal, &facts, {});
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.gdn_chunk_inplace_bf16_metal_fn,
        .msl_source = fusion_gen.gdn_chunk_inplace_bf16_metal_msl,
        .math_mode = fusion_gen.gdn_chunk_inplace_bf16_metal_math_mode,
    };
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = 0,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < TG_THREADS) return error.OccupancyFloorFailed;

    const root = graphs.graph_gdn_chunk_inplace_bf16.single;
    const p: graphs.GdnChunkParams = .{
        .b_cnt = v.dims.b_cnt,
        .seq_len = v.dims.seq_len,
        .hk = v.dims.hk,
        .hv = v.dims.hv,
        .dk = v.dims.dk,
        .dv = v.dims.dv,
    };
    const grid: [3]u32 = .{ common.ceilDiv(v.dims.dv, 4), v.dims.hv, v.dims.b_cnt };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.q_in, comptime common.bufSlot(root, "q_in"));
    try enc.setTensorReadOnly(spec.k_in, comptime common.bufSlot(root, "k_in"));
    try enc.setTensorReadOnly(spec.v_in, comptime common.bufSlot(root, "v_in"));
    try enc.setTensorReadOnly(spec.g_in, comptime common.bufSlot(root, "g_in"));
    try enc.setTensorReadOnly(spec.beta_in, comptime common.bufSlot(root, "beta_in"));
    try enc.setTensor(spec.state_io, comptime common.bufSlot(root, "state_io"));
    try enc.setTensor(spec.y_out, comptime common.bufSlot(root, "y_out"));
    try enc.setValue(graphs.GdnChunkParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = common.graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

test "gdn/chunk_inplace: comptime ABI slots and fail-closed contract" {
    const root = graphs.graph_gdn_chunk_inplace_bf16.single;
    try std.testing.expectEqual(@as(u32, 0), comptime common.bufSlot(root, "q_in"));
    try std.testing.expectEqual(@as(u32, 1), comptime common.bufSlot(root, "k_in"));
    try std.testing.expectEqual(@as(u32, 2), comptime common.bufSlot(root, "v_in"));
    try std.testing.expectEqual(@as(u32, 3), comptime common.bufSlot(root, "g_in"));
    try std.testing.expectEqual(@as(u32, 4), comptime common.bufSlot(root, "beta_in"));
    try std.testing.expectEqual(@as(u32, 5), comptime common.bufSlot(root, "state_io"));
    try std.testing.expectEqual(@as(u32, 6), comptime common.bufSlot(root, "y_out"));
    try std.testing.expectEqual(@as(u32, 7), comptime common.paramsSlot(root));

    // Valid GQA shape (HK=4, HV=8, DK=128, DV=128)
    const ok: op_contract.Facts(GdnChunkArg) = .init(.{
        .q_in = common.makeFakeFacts(&.{ 2, 7, 4, 128 }, .bfloat16, 1),
        .k_in = common.makeFakeFacts(&.{ 2, 7, 4, 128 }, .bfloat16, 2),
        .v_in = common.makeFakeFacts(&.{ 2, 7, 8, 128 }, .bfloat16, 3),
        .g_in = common.makeFakeFacts(&.{ 2, 7, 8 }, .float32, 4),
        .beta_in = common.makeFakeFacts(&.{ 2, 7, 8 }, .float32, 5),
        .state_io = common.makeFakeFacts(&.{ 2, 8, 128, 128 }, .float32, 6),
        .y_out = common.makeFakeFacts(&.{ 2, 7, 8, 128 }, .bfloat16, 7),
    });
    const v = try op_contract.validate(&GDN_CHUNK_CONTRACT, .metal, &ok, {});
    try std.testing.expectEqual(@as(u32, 2), v.dims.b_cnt);
    try std.testing.expectEqual(@as(u32, 7), v.dims.seq_len);
    try std.testing.expectEqual(@as(u32, 128), v.dims.dk);

    // DK not multiple of 32 or > 256 refused
    for ([_]usize{ 16, 48, 288 }) |bad_dk| {
        var f = ok;
        f.set(.q_in, common.makeFakeFacts(&.{ 2, 7, 4, bad_dk }, .bfloat16, 1));
        f.set(.k_in, common.makeFakeFacts(&.{ 2, 7, 4, bad_dk }, .bfloat16, 2));
        f.set(.state_io, common.makeFakeFacts(&.{ 2, 8, 128, bad_dk }, .float32, 6));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GDN_CHUNK_CONTRACT, .metal, &f, {}));
    }

    // Non-divisible HV % HK refused
    var bad_gqa = ok;
    bad_gqa.set(.v_in, common.makeFakeFacts(&.{ 2, 7, 6, 128 }, .bfloat16, 3));
    bad_gqa.set(.g_in, common.makeFakeFacts(&.{ 2, 7, 6 }, .float32, 4));
    bad_gqa.set(.beta_in, common.makeFakeFacts(&.{ 2, 7, 6 }, .float32, 5));
    bad_gqa.set(.state_io, common.makeFakeFacts(&.{ 2, 6, 128, 128 }, .float32, 6));
    bad_gqa.set(.y_out, common.makeFakeFacts(&.{ 2, 7, 6, 128 }, .bfloat16, 7));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&GDN_CHUNK_CONTRACT, .metal, &bad_gqa, {}));

    // Aliasing y_out with v_in refused
    var bad_alias = ok;
    bad_alias.set(.y_out, common.makeFakeFacts(&.{ 2, 7, 8, 128 }, .bfloat16, 3));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&GDN_CHUNK_CONTRACT, .metal, &bad_alias, {}));
}
