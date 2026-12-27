// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `ple_conv_bf16`
//! (`PleConvCore`): generic PLE causal dilated depthwise Conv1D + SiLU + residual combine.
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Whenever inputs were written earlier
//! in the same compute encoder, the caller MUST issue `enc.memoryBarrierBuffers()` before calling
//! `encodePleConv`, and again before any downstream kernel reads `out` or `next_state`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const TG_THREADS: u32 = 128;

pub const PleConvSpec = struct {
    /// Normalized gated value input `[B, S, C]`, BF16, row-contiguous.
    gvn_in: qs.Tensor,
    /// Previous rolling conv state `[B, (K - 1) * dilation, C]`, BF16, row-contiguous.
    prev_state: qs.Tensor,
    /// Depthwise conv weights `[C, K]`, BF16, row-contiguous (`2 <= K <= 8`).
    conv_w: qs.Tensor,
    /// Gated value residual `[B, S, C]`, BF16, row-contiguous.
    gv_in: qs.Tensor,
    /// Residual stream input `[B, S, C]`, BF16, row-contiguous.
    stream_in: qs.Tensor,
    /// Combined output `[B, S, C]`, BF16, row-contiguous, non-aliasing.
    out: qs.Tensor,
    /// Next rolling conv state `[B, (K - 1) * dilation, C]`, BF16, row-contiguous, non-aliasing.
    next_state: qs.Tensor,
    /// Conv dilation (`>= 1`).
    dilation: u32,
    /// Whether `prev_state` holds valid history (`false` zero-pads left context).
    has_prev: bool,
};

pub const PleConvArg = enum(u8) { gvn_in, prev_state, conv_w, gv_in, stream_in, out, next_state };

pub const PleConvConfig = struct {
    dilation: u32,
    has_prev: bool,
};

pub const PleConvDims = struct {
    b_cnt: u32,
    seq_len: u32,
    c_tot: u32,
    k_size: u32,
    state_len: u32,
    dilation: u32,
};

fn validatePleConvDims(
    facts: *const op_contract.Facts(PleConvArg),
    cfg: PleConvConfig,
) op_contract.Error!op_contract.Need(PleConvArg, PleConvDims) {
    if (cfg.dilation == 0) return error.InvalidShape;
    const gvnf = facts.get(.gvn_in) orelse return error.InvalidShape;
    const psf = facts.get(.prev_state) orelse return error.InvalidShape;
    const cwf = facts.get(.conv_w) orelse return error.InvalidShape;
    const gvf = facts.get(.gv_in) orelse return error.InvalidShape;
    const stf = facts.get(.stream_in) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;
    const nsf = facts.get(.next_state) orelse return error.InvalidShape;

    const b = try op_contract.checkedPosDimU32(gvnf.shape[0]);
    const s = try op_contract.checkedPosDimU32(gvnf.shape[1]);
    const c_tot = try op_contract.checkedPosDimU32(gvnf.shape[2]);
    const k_size = try op_contract.checkedPosDimU32(cwf.shape[1]);
    if (k_size < 2 or k_size > 8) return error.InvalidShape;
    if (cwf.shape[0] != gvnf.shape[2]) return error.InvalidShape;

    const state_len_u64 = try op_contract.checkedMulU64(k_size - 1, cfg.dilation);
    const state_len: u32 = std.math.cast(u32, state_len_u64) orelse return error.InvalidShape;
    const ps_len = try op_contract.checkedPosDimU32(psf.shape[1]);
    const ns_len = try op_contract.checkedPosDimU32(nsf.shape[1]);

    if (psf.shape[0] != gvnf.shape[0] or ps_len != state_len or psf.shape[2] != gvnf.shape[2]) return error.InvalidShape;
    if (nsf.shape[0] != gvnf.shape[0] or ns_len != state_len or nsf.shape[2] != gvnf.shape[2]) return error.InvalidShape;
    if (gvf.shape[0] != gvnf.shape[0] or gvf.shape[1] != gvnf.shape[1] or gvf.shape[2] != gvnf.shape[2]) return error.InvalidShape;
    if (stf.shape[0] != gvnf.shape[0] or stf.shape[1] != gvnf.shape[1] or stf.shape[2] != gvnf.shape[2]) return error.InvalidShape;
    if (of.shape[0] != gvnf.shape[0] or of.shape[1] != gvnf.shape[1] or of.shape[2] != gvnf.shape[2]) return error.InvalidShape;

    const seq_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(b, s), c_tot);
    const state_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(b, state_len), c_tot);
    const cw_elems = try op_contract.checkedMulU64(c_tot, k_size);
    if (std.math.cast(u32, cw_elems) == null) return error.InvalidShape;

    // Fast vec<bfloat, 4> path (`(c_tot & 3) == 0 && k_size == 4`) requires 8-byte aligned tensor offsets.
    if (((c_tot & 3) == 0) and (k_size == 4)) {
        if (!op_contract.isByteOffsetAligned(gvnf, 8) or
            !op_contract.isByteOffsetAligned(psf, 8) or
            !op_contract.isByteOffsetAligned(cwf, 8) or
            !op_contract.isByteOffsetAligned(gvf, 8) or
            !op_contract.isByteOffsetAligned(stf, 8) or
            !op_contract.isByteOffsetAligned(of, 8) or
            !op_contract.isByteOffsetAligned(nsf, 8))
        {
            return error.InvalidShape;
        }
    }

    return .{
        .dims = .{ .b_cnt = b, .seq_len = s, .c_tot = c_tot, .k_size = k_size, .state_len = state_len, .dilation = cfg.dilation },
        .elems = .init(.{
            .gvn_in = seq_elems,
            .prev_state = state_elems,
            .conv_w = cw_elems,
            .gv_in = seq_elems,
            .stream_in = seq_elems,
            .out = seq_elems,
            .next_state = state_elems,
        }),
    };
}

pub const PLE_CONV_CONTRACT: op_contract.OpContract(PleConvArg, common.Route, PleConvConfig, PleConvDims) = .{
    .args = .init(.{
        .gvn_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .prev_state = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .conv_w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .gv_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .stream_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .next_state = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{fusion_gen.ple_conv_bf16_metal_fn},
    }),
    .dims = validatePleConvDims,
};

pub fn encodePleConv(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: PleConvSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(PleConvArg) = .init(.{
        .gvn_in = spec.gvn_in.facts(),
        .prev_state = spec.prev_state.facts(),
        .conv_w = spec.conv_w.facts(),
        .gv_in = spec.gv_in.facts(),
        .stream_in = spec.stream_in.facts(),
        .out = spec.out.facts(),
        .next_state = spec.next_state.facts(),
    });
    const v = try op_contract.validate(&PLE_CONV_CONTRACT, .metal, &facts, .{
        .dilation = spec.dilation,
        .has_prev = spec.has_prev,
    });
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.ple_conv_bf16_metal_fn,
        .msl_source = fusion_gen.ple_conv_bf16_metal_msl,
        .math_mode = fusion_gen.ple_conv_bf16_metal_math_mode,
    };
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = 0,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < TG_THREADS) return error.OccupancyFloorFailed;

    const root = graphs.graph_ple_conv_bf16.single;
    const p: graphs.PleConvParams = .{
        .b_cnt = v.dims.b_cnt,
        .seq_len = v.dims.seq_len,
        .c_tot = v.dims.c_tot,
        .k_size = v.dims.k_size,
        .dilation = v.dims.dilation,
        .has_prev = if (spec.has_prev) 1 else 0,
    };
    const vec4_k4 = ((v.dims.c_tot & 3) == 0) and (v.dims.k_size == 4);
    const grid_x = if (vec4_k4) common.ceilDiv(v.dims.c_tot, 512) else common.ceilDiv(v.dims.c_tot, 128);
    const grid: [3]u32 = .{ grid_x, @max(v.dims.seq_len, v.dims.state_len), v.dims.b_cnt };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.gvn_in, comptime common.bufSlot(root, "gvn_in"));
    try enc.setTensorReadOnly(spec.prev_state, comptime common.bufSlot(root, "prev_state"));
    try enc.setTensorReadOnly(spec.conv_w, comptime common.bufSlot(root, "conv_w"));
    try enc.setTensorReadOnly(spec.gv_in, comptime common.bufSlot(root, "gv_in"));
    try enc.setTensorReadOnly(spec.stream_in, comptime common.bufSlot(root, "stream_in"));
    try enc.setTensor(spec.out, comptime common.bufSlot(root, "out"));
    try enc.setTensor(spec.next_state, comptime common.bufSlot(root, "next_state"));
    try enc.setValue(graphs.PleConvParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = common.graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

test "hc/ple_conv: comptime ABI slots and fail-closed contract" {
    const root = graphs.graph_ple_conv_bf16.single;
    try std.testing.expectEqual(@as(u32, 0), comptime common.bufSlot(root, "gvn_in"));
    try std.testing.expectEqual(@as(u32, 1), comptime common.bufSlot(root, "prev_state"));
    try std.testing.expectEqual(@as(u32, 2), comptime common.bufSlot(root, "conv_w"));
    try std.testing.expectEqual(@as(u32, 3), comptime common.bufSlot(root, "gv_in"));
    try std.testing.expectEqual(@as(u32, 4), comptime common.bufSlot(root, "stream_in"));
    try std.testing.expectEqual(@as(u32, 5), comptime common.bufSlot(root, "out"));
    try std.testing.expectEqual(@as(u32, 6), comptime common.bufSlot(root, "next_state"));
    try std.testing.expectEqual(@as(u32, 7), comptime common.paramsSlot(root));

    const ok: op_contract.Facts(PleConvArg) = .init(.{
        .gvn_in = common.makeFakeFacts(&.{ 2, 5, 256 }, .bfloat16, 1),
        .prev_state = common.makeFakeFacts(&.{ 2, 9, 256 }, .bfloat16, 2),
        .conv_w = common.makeFakeFacts(&.{ 256, 4 }, .bfloat16, 3),
        .gv_in = common.makeFakeFacts(&.{ 2, 5, 256 }, .bfloat16, 4),
        .stream_in = common.makeFakeFacts(&.{ 2, 5, 256 }, .bfloat16, 5),
        .out = common.makeFakeFacts(&.{ 2, 5, 256 }, .bfloat16, 6),
        .next_state = common.makeFakeFacts(&.{ 2, 9, 256 }, .bfloat16, 7),
    });
    const v = try op_contract.validate(&PLE_CONV_CONTRACT, .metal, &ok, .{ .dilation = 3, .has_prev = true });
    try std.testing.expectEqual(@as(u32, 9), v.dims.state_len);
    try std.testing.expectEqual(@as(u32, 256), v.dims.c_tot);

    // Zero dilation refused
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&PLE_CONV_CONTRACT, .metal, &ok, .{ .dilation = 0, .has_prev = true }));
    // Wrong state_len refused
    var bad_st = ok;
    bad_st.set(.prev_state, common.makeFakeFacts(&.{ 2, 8, 256 }, .bfloat16, 2));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&PLE_CONV_CONTRACT, .metal, &bad_st, .{ .dilation = 3, .has_prev = true }));
    // k_size out of [2, 8] refused
    var bad_k = ok;
    bad_k.set(.conv_w, common.makeFakeFacts(&.{ 256, 9 }, .bfloat16, 3));
    bad_k.set(.prev_state, common.makeFakeFacts(&.{ 2, 24, 256 }, .bfloat16, 2));
    bad_k.set(.next_state, common.makeFakeFacts(&.{ 2, 24, 256 }, .bfloat16, 7));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&PLE_CONV_CONTRACT, .metal, &bad_k, .{ .dilation = 3, .has_prev = true }));
    // Aliasing prev_state and next_state refused
    var bad_alias = ok;
    bad_alias.set(.next_state, common.makeFakeFacts(&.{ 2, 9, 256 }, .bfloat16, 2));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&PLE_CONV_CONTRACT, .metal, &bad_alias, .{ .dilation = 3, .has_prev = true }));

    // Math mode MUST be `.mlx_safe` (RED on `.fast` before #161).
    try std.testing.expectEqual(qs.types.MathMode.mlx_safe, fusion_gen.ple_conv_bf16_metal_math_mode);

    // Misaligned 8-byte offset refused on fast vec4+k4 path (`c_tot % 4 == 0 && k_size == 4`).
    var bad_align = ok;
    var gvn_off = common.makeFakeFacts(&.{ 2, 5, 256 }, .bfloat16, 1);
    gvn_off.byte_offset = 2;
    bad_align.set(.gvn_in, gvn_off);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&PLE_CONV_CONTRACT, .metal, &bad_align, .{ .dilation = 3, .has_prev = true }));

    // Non-multiple-of-4 c_tot takes scalar fallback and accepts 2-byte aligned offset.
    var scalar_ok: op_contract.Facts(PleConvArg) = .init(.{
        .gvn_in = common.makeFakeFacts(&.{ 1, 3, 193 }, .bfloat16, 1),
        .prev_state = common.makeFakeFacts(&.{ 1, 9, 193 }, .bfloat16, 2),
        .conv_w = common.makeFakeFacts(&.{ 193, 4 }, .bfloat16, 3),
        .gv_in = common.makeFakeFacts(&.{ 1, 3, 193 }, .bfloat16, 4),
        .stream_in = common.makeFakeFacts(&.{ 1, 3, 193 }, .bfloat16, 5),
        .out = common.makeFakeFacts(&.{ 1, 3, 193 }, .bfloat16, 6),
        .next_state = common.makeFakeFacts(&.{ 1, 9, 193 }, .bfloat16, 7),
    });
    var gvn_scalar_off = common.makeFakeFacts(&.{ 1, 3, 193 }, .bfloat16, 1);
    gvn_scalar_off.byte_offset = 2;
    scalar_ok.set(.gvn_in, gvn_scalar_off);
    _ = try op_contract.validate(&PLE_CONV_CONTRACT, .metal, &scalar_ok, .{ .dilation = 3, .has_prev = true });
}
