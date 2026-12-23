// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for H=256 block-256 symmetric int8 quantizers:
//!   - `encodeQuantB256` (`QuantB256R1Core` L127/L782, `QuantB256FastCore` L128, `QuantMoeRot256Fast2Core` L149)
//!       Outputs block-major scales `s [K / 256, M]` float32 and codes `q [M, K]` int8.
//!   - `encodeQuantSmallMB256` (`QuantSmallMB256Core` L191)
//!       Outputs row-major scales `s [M, K / 256]` float32 and codes `q [M, K]` int8.
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Whenever `x` was written earlier in
//! the same compute encoder, the caller MUST issue `enc.memoryBarrierBuffers()` before calling
//! `encodeQuantB256` / `encodeQuantSmallMB256`, and again before any downstream kernel reads `q` or `s`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const FWHT_BLOCK: u32 = graphs.FWHT_BLOCK; // 256

pub const QuantB256Variant = enum(u8) {
    /// Selects `fast` (`RPT=8`) when `m >= 512`, else `r1` (`RPT=1`).
    auto,
    /// `quant_b256_bf16` (`turbonax_quant_bf16`, L127 K=2048 & L782 K=1024).
    r1,
    /// `quant_b256_fast_bf16` (`turbonax_quant_fast_bf16`, L128 K=2048, RPT=8).
    fast,
    /// `quant_moe_rot256_fast2_bf16` (`hint8_moe_rot_quant256_fast2`, L149 INTER=512, RPS=8).
    moe_fast2,
};

pub const QuantB256Spec = struct {
    /// Input activations `[M, K]`, BF16, row-contiguous, 16-byte aligned (`K >= 256, K % 256 == 0`).
    x: qs.Tensor,
    /// Output int8 codes `[M, K]`, int8, row-contiguous, 8-byte aligned, non-aliasing.
    q: qs.Tensor,
    /// Output f32 scales `[K / 256, M]` (block-major), float32, row-contiguous, non-aliasing.
    s: qs.Tensor,
    variant: QuantB256Variant = .auto,
};

pub const QuantSmallMB256Spec = struct {
    /// Input activations `[M, K]`, BF16, row-contiguous, 16-byte aligned (`K >= 256, K % 256 == 0`).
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
};

fn validateQuantBlockMajorDims(
    facts: *const op_contract.Facts(QuantArg),
    _: void,
) op_contract.Error!op_contract.Need(QuantArg, QuantDims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const sf = facts.get(.s) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    if (k < FWHT_BLOCK or (k % FWHT_BLOCK) != 0) return error.InvalidShape;
    const nb = k / FWHT_BLOCK;

    if (qf.shape[0] != xf.shape[0] or qf.shape[1] != xf.shape[1]) return error.InvalidShape;
    if (sf.shape[0] != @as(i32, @intCast(nb)) or sf.shape[1] != xf.shape[0]) return error.InvalidShape;
    if ((xf.byte_offset & 15) != 0) return error.InvalidShape;
    if ((qf.byte_offset & 7) != 0) return error.InvalidShape;

    const elems = try op_contract.checkedMulU64(m, k);
    const s_elems = try op_contract.checkedMulU64(nb, m);
    return .{
        .dims = .{ .m_rows = m, .k_dim = k, .n_blocks = nb },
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
    if (k < FWHT_BLOCK or (k % FWHT_BLOCK) != 0) return error.InvalidShape;
    const nb = k / FWHT_BLOCK;

    if (qf.shape[0] != xf.shape[0] or qf.shape[1] != xf.shape[1]) return error.InvalidShape;
    if (sf.shape[0] != xf.shape[0] or sf.shape[1] != @as(i32, @intCast(nb))) return error.InvalidShape;
    if ((xf.byte_offset & 15) != 0) return error.InvalidShape;
    if ((qf.byte_offset & 7) != 0) return error.InvalidShape;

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

pub const QUANT_B256_CONTRACT: op_contract.OpContract(QuantArg, common.Route, void, QuantDims) = .{
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .q = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .s = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.quant_b256_bf16_metal_fn,
            fusion_gen.quant_b256_fast_bf16_metal_fn,
            fusion_gen.quant_moe_rot256_fast2_bf16_metal_fn,
        },
    }),
    .dims = validateQuantBlockMajorDims,
};

pub const QUANT_SMALLM_B256_CONTRACT: op_contract.OpContract(QuantArg, common.Route, void, QuantDims) = .{
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .q = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .s = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{fusion_gen.quant_smallm_b256_bf16_metal_fn},
    }),
    .dims = validateQuantRowMajorDims,
};

fn dispatchQuantGraph(
    comptime root: @import("quickgroup_fusion").tree.Root,
    bundle: qs.KernelBundle,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    ticket: anytype,
    x: qs.Tensor,
    q: qs.Tensor,
    s: qs.Tensor,
    dims: QuantDims,
    grid: [3]u32,
    tg_threads: u32,
) common.DispatchError!common.DispatchResult {
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = 0,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < tg_threads) return error.OccupancyFloorFailed;

    const tg: [3]u32 = .{ tg_threads, 1, 1 };
    const p: graphs.QuantParams = .{ .m_rows = dims.m_rows, .k_dim = dims.k_dim };

    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, comptime common.bufSlot(root, "x"));
    try enc.setTensor(q, comptime common.bufSlot(root, "q"));
    try enc.setTensor(s, comptime common.bufSlot(root, "s"));
    try enc.setValue(graphs.QuantParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .graph_name = common.graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

/// Resolves `.auto` to `.fast` (`m >= 512`) or `.r1` (`m < 512`), matching v1 `quantizeI8` thresholds.
pub fn resolveVariant(variant: QuantB256Variant, m_rows: u32) QuantB256Variant {
    return switch (variant) {
        .auto => if (m_rows >= graphs.QUANT_FAST_MIN_M) .fast else .r1,
        else => variant,
    };
}

/// Encodes H=256 block-256 symmetric int8 quantization with block-major scales `s [K / 256, M]`.
pub fn encodeQuantB256(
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
    const v = try op_contract.validate(&QUANT_B256_CONTRACT, .metal, &facts, {});
    const chosen = resolveVariant(spec.variant, v.dims.m_rows);
    return switch (chosen) {
        .r1 => dispatchQuantGraph(
            graphs.graph_quant_b256_bf16.single,
            .{
                .fn_name_z = fusion_gen.quant_b256_bf16_metal_fn,
                .msl_source = fusion_gen.quant_b256_bf16_metal_msl,
                .math_mode = fusion_gen.quant_b256_bf16_metal_math_mode,
            },
            dev,
            cache,
            enc,
            v.ticket(),
            spec.x,
            spec.q,
            spec.s,
            v.dims,
            .{ v.dims.m_rows, common.ceilDiv(v.dims.n_blocks, graphs.QUANT_NSG), 1 },
            graphs.QUANT_TG_THREADS,
        ),
        .fast => dispatchQuantGraph(
            graphs.graph_quant_b256_fast_bf16.single,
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
            v.dims,
            .{ common.ceilDiv(v.dims.m_rows, graphs.QUANT_FAST_RPT), common.ceilDiv(v.dims.n_blocks, graphs.QUANT_NSG), 1 },
            graphs.QUANT_TG_THREADS,
        ),
        .moe_fast2 => dispatchQuantGraph(
            graphs.graph_quant_moe_rot256_fast2_bf16.single,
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
            v.dims,
            .{ common.ceilDiv(v.dims.m_rows, graphs.MOE_ROT_QUANT_TG_ROWS), v.dims.n_blocks, 1 },
            graphs.QUANT_TG_THREADS,
        ),
        .auto => unreachable,
    };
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
        v.dims,
        .{ v.dims.n_blocks, v.dims.m_rows, 1 },
        graphs.QUANT_SMALLM_TG_THREADS,
    );
}

test "quant/quant_b256: block-major and row-major contracts accept valid shapes and refuse swapped scales/bad alignment/aliasing" {
    // Valid block-major [K/256, M]
    const bm_ok: op_contract.Facts(QuantArg) = .init(.{
        .x = common.makeFakeFacts(&.{ 32, 2048 }, .bfloat16, 1),
        .q = common.makeFakeFacts(&.{ 32, 2048 }, .int8, 2),
        .s = common.makeFakeFacts(&.{ 8, 32 }, .float32, 3),
    });
    const v_bm = try op_contract.validate(&QUANT_B256_CONTRACT, .metal, &bm_ok, {});
    try std.testing.expectEqual(@as(u32, 32), v_bm.dims.m_rows);
    try std.testing.expectEqual(@as(u32, 2048), v_bm.dims.k_dim);
    try std.testing.expectEqual(@as(u32, 8), v_bm.dims.n_blocks);

    // Block-major refuses row-major s [M, K/256]
    const bm_bad_s: op_contract.Facts(QuantArg) = .init(.{
        .x = common.makeFakeFacts(&.{ 32, 2048 }, .bfloat16, 1),
        .q = common.makeFakeFacts(&.{ 32, 2048 }, .int8, 2),
        .s = common.makeFakeFacts(&.{ 32, 8 }, .float32, 3),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&QUANT_B256_CONTRACT, .metal, &bm_bad_s, {}));

    // Valid row-major [M, K/256]
    const rm_ok: op_contract.Facts(QuantArg) = .init(.{
        .x = common.makeFakeFacts(&.{ 32, 2048 }, .bfloat16, 1),
        .q = common.makeFakeFacts(&.{ 32, 2048 }, .int8, 2),
        .s = common.makeFakeFacts(&.{ 32, 8 }, .float32, 3),
    });
    const v_rm = try op_contract.validate(&QUANT_SMALLM_B256_CONTRACT, .metal, &rm_ok, {});
    try std.testing.expectEqual(@as(u32, 32), v_rm.dims.m_rows);
    try std.testing.expectEqual(@as(u32, 8), v_rm.dims.n_blocks);

    // Row-major refuses block-major s [K/256, M]
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&QUANT_SMALLM_B256_CONTRACT, .metal, &bm_ok, {}));

    // Refuse q unaligned (< 8 B)
    var unaligned_q = common.makeFakeFacts(&.{ 32, 2048 }, .int8, 2);
    unaligned_q.byte_offset = 4;
    const bad_q_align: op_contract.Facts(QuantArg) = .init(.{
        .x = common.makeFakeFacts(&.{ 32, 2048 }, .bfloat16, 1),
        .q = unaligned_q,
        .s = common.makeFakeFacts(&.{ 8, 32 }, .float32, 3),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&QUANT_B256_CONTRACT, .metal, &bad_q_align, {}));

    // Auto threshold
    try std.testing.expectEqual(QuantB256Variant.r1, resolveVariant(.auto, 511));
    try std.testing.expectEqual(QuantB256Variant.fast, resolveVariant(.auto, 512));
}
