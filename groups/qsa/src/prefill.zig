// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `QsaPrefillNaxI8PairedCore`
//! (`qsa_prefill_nax_i8_paired_m11_bf16`, L258: `K21_MODE = 11`, `GQA = 8`, `BLK_KV = 1`).
//!
//! ## Ordering contract
//! Caller MUST issue `enc.memoryBarrierBuffers()` before `encodePrefillNaxI8Paired` whenever
//! `q_q`, `q_s`, `k_q`, `k_s`, `v_q`, `vm`, or `blocks` was written earlier in the same compute
//! encoder (e.g. immediately after `encodeKvPrep256` and `encodeSelectPacked`).

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const prep = @import("prep.zig");

const op_contract = qs.op_contract;

pub const PrefillNaxI8PairedSpec = struct {
    /// `[1, hq, q_len, 256]` I8, row-contiguous, 16-byte aligned (`hq == hkv * 8`).
    q_q: qs.Tensor,
    /// `[hq * q_len]` F32, row-contiguous.
    q_s: qs.Tensor,
    /// `[1, hkv, l_pad, 256]` I8 block-packed (`BLK_KV=1, BLK_KV_VEC=0`), row-contiguous, 4B aligned.
    k_q: qs.Tensor,
    /// `[hkv * l_pad]` F32, row-contiguous.
    k_s: qs.Tensor,
    /// `[1, hkv, l_pad, 256]` I8 block-packed (`BLK_KV=1, BLK_KV_VEC=0`), row-contiguous, 4B aligned.
    v_q: qs.Tensor,
    /// `[1, hkv, 256]` F32, row-contiguous.
    vm: qs.Tensor,
    /// `[1, q_len, 512]` I32, row-contiguous; strictly ascending causal block IDs `< tail_block`,
    /// padded with `0x7fffffff` sentinel.
    blocks: qs.Tensor,
    /// `[1, hq, q_len, 256]` BF16, row-contiguous, 8-byte aligned, non-aliasing.
    out: qs.Tensor,
    offset: i32,
    k_len: u32,
    scale: f32,
    h_blk_stride: u32 = 0,
};

pub const PrefillArg = enum(u8) { q_q, q_s, k_q, k_s, v_q, vm, blocks, out };
pub const PrefillOpts = struct {
    offset: i32,
    k_len: u32,
    h_blk_stride: u32,
};
pub const PrefillDims = struct {
    hq: u32,
    hkv: u32,
    q_len: u32,
    kb: u32,
    bl_s1: u32,
    bl_s2: u32,
    vm_s1: u32,
    vm_s2: u32,
};

fn validatePrefillDims(
    facts: *const op_contract.Facts(PrefillArg),
    opts: PrefillOpts,
) op_contract.Error!op_contract.Need(PrefillArg, PrefillDims) {
    const qqf = facts.get(.q_q) orelse return error.InvalidShape;
    const qsf = facts.get(.q_s) orelse return error.InvalidShape;
    const kqf = facts.get(.k_q) orelse return error.InvalidShape;
    const ksf = facts.get(.k_s) orelse return error.InvalidShape;
    const vqf = facts.get(.v_q) orelse return error.InvalidShape;
    const vmf = facts.get(.vm) orelse return error.InvalidShape;
    const blf = facts.get(.blocks) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;

    if (qqf.shape[0] != 1 or kqf.shape[0] != 1 or vqf.shape[0] != 1 or
        vmf.shape[0] != 1 or blf.shape[0] != 1 or of.shape[0] != 1) return error.InvalidShape;

    const hq = try op_contract.checkedPosDimU32(qqf.shape[1]);
    const q_len = try op_contract.checkedPosDimU32(qqf.shape[2]);
    if (try op_contract.checkedPosDimU32(qqf.shape[3]) != graphs.HEAD_DIM) return error.InvalidShape;

    const hkv = try op_contract.checkedPosDimU32(kqf.shape[1]);
    if (hkv != 2 or hq != hkv * graphs.GQA_SERVED) return error.InvalidShape;
    const l_pad = try op_contract.checkedPosDimU32(kqf.shape[2]);
    if (try op_contract.checkedPosDimU32(kqf.shape[3]) != graphs.HEAD_DIM) return error.InvalidShape;
    if ((l_pad % 4) != 0) return error.InvalidShape;
    // Preserve v1 `qsa.zig:4167` refusal of `kv_len <= 0`, and narrow to causal chunks
    // where `offset + q_len <= k_len` (matching production `offset = kv - seq`).
    if (opts.k_len == 0) return error.InvalidShape;
    if (@as(i64, opts.offset) + @as(i64, q_len) > @as(i64, opts.k_len)) return error.InvalidShape;
    const min_pad = prep.ceilDiv(opts.k_len, 4) * 4;
    if (l_pad < min_pad) return error.InvalidShape;
    // When `h_blk_stride == 0`, the kernel defaults per-head stride to `ceil(k_len/4)`;
    // refuse `h_blk_stride == 0` whenever `l_pad > min_pad` to prevent head-1 aliasing.
    if (opts.h_blk_stride == 0) {
        if (l_pad != min_pad) return error.InvalidShape;
    } else if (opts.h_blk_stride != l_pad / 4) {
        return error.InvalidShape;
    }

    if (try op_contract.checkedPosDimU32(vqf.shape[1]) != hkv or
        try op_contract.checkedPosDimU32(vqf.shape[2]) != l_pad or
        try op_contract.checkedPosDimU32(vqf.shape[3]) != graphs.HEAD_DIM) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(qsf.shape[0]) != hq * q_len) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(ksf.shape[0]) != hkv * l_pad) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(vmf.shape[1]) != hkv or
        try op_contract.checkedPosDimU32(vmf.shape[2]) != graphs.HEAD_DIM) return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(blf.shape[1]) != q_len) return error.InvalidShape;
    const kb = try op_contract.checkedPosDimU32(blf.shape[2]);
    // Preserve v1 `qsa.zig:4358` TOPK_CAP=512 dispatch band (`256 < kb <= 512`), narrowed to served `kb == 512`.
    if (kb != graphs.PREFILL_TOPK_CAP) return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(of.shape[1]) != hq or
        try op_contract.checkedPosDimU32(of.shape[2]) != q_len or
        try op_contract.checkedPosDimU32(of.shape[3]) != graphs.HEAD_DIM) return error.InvalidShape;

    // Alignment requirements for `uint4` q_q loads, `float4` k_s loads, `char4` k_q/v_q loads, and `vec<bfloat,4>` out stores.
    if (!op_contract.isByteOffsetAligned(qqf, 16) or
        !op_contract.isByteOffsetAligned(ksf, 16) or
        !op_contract.isByteOffsetAligned(kqf, 4) or
        !op_contract.isByteOffsetAligned(vqf, 4) or
        !op_contract.isByteOffsetAligned(of, 8))
    {
        return error.InvalidShape;
    }

    const q_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(hq, q_len), graphs.HEAD_DIM);
    const kv_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(hkv, l_pad), graphs.HEAD_DIM);
    return .{
        .dims = .{
            .hq = hq,
            .hkv = hkv,
            .q_len = q_len,
            .kb = kb,
            .bl_s1 = try prep.checkedStrideU32(blf.strides[1]),
            .bl_s2 = try prep.checkedStrideU32(blf.strides[2]),
            .vm_s1 = try prep.checkedStrideU32(vmf.strides[1]),
            .vm_s2 = try prep.checkedStrideU32(vmf.strides[2]),
        },
        .elems = .init(.{
            .q_q = q_elems,
            .q_s = try op_contract.checkedMulU64(hq, q_len),
            .k_q = kv_elems,
            .k_s = try op_contract.checkedMulU64(hkv, l_pad),
            .v_q = kv_elems,
            .vm = try op_contract.checkedMulU64(hkv, graphs.HEAD_DIM),
            .blocks = try op_contract.checkedMulU64(q_len, kb),
            .out = q_elems,
        }),
    };
}

/// Fail-closed contract for `qsa_prefill_nax_i8_paired_m11_bf16`.
/// Caller MUST issue `enc.memoryBarrierBuffers()` before calling `encodePrefillNaxI8Paired`
/// whenever any input buffer was written earlier in the same compute encoder.
pub const PREFILL_NAX_I8_PAIRED_CONTRACT: op_contract.OpContract(PrefillArg, prep.Route, PrefillOpts, PrefillDims) = .{
    .args = .init(.{
        .q_q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .q_s = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .k_q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .k_s = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .v_q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .vm = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .blocks = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_prefill_nax_i8_paired_m11_bf16_metal_fn} }),
    .dims = validatePrefillDims,
};

pub const PREFILL_NAX_I8_PAIRED_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.qsa_prefill_nax_i8_paired_m11_bf16_metal_fn,
    .msl_source = fusion_gen.qsa_prefill_nax_i8_paired_m11_bf16_metal_msl,
    .math_mode = fusion_gen.qsa_prefill_nax_i8_paired_m11_bf16_metal_math_mode,
};

pub const PrefillNaxI8PairedFcKey = struct {
    kb: u32 = graphs.PREFILL_TOPK_CAP,
    bl_s1: u32 = graphs.PREFILL_TOPK_CAP,
    bl_s2: u32 = 1,
    vm_s1: u32 = graphs.HEAD_DIM,
    vm_s2: u32 = 1,
};

pub fn buildPrefillNaxI8PairedFnConstants(key: PrefillNaxI8PairedFcKey) qs.Error!qs.FnConstants {
    const root = graphs.graph_qsa_prefill_nax_i8_paired_m11_bf16.single;
    comptime {
        if (fusion.params.fnConstSlot(root, "kb") != 0 or
            fusion.params.fnConstSlot(root, "bl_s1") != 1 or
            fusion.params.fnConstSlot(root, "bl_s2") != 2 or
            fusion.params.fnConstSlot(root, "vm_s1") != 3 or
            fusion.params.fnConstSlot(root, "vm_s2") != 4)
        {
            @compileError("QsaPrefillNaxI8PairedCore fn_const_params slot mismatch");
        }
    }
    var fc: qs.FnConstants = .{};
    try fusion.params.putFnConst(root, "kb", &fc, key.kb);
    try fusion.params.putFnConst(root, "bl_s1", &fc, key.bl_s1);
    try fusion.params.putFnConst(root, "bl_s2", &fc, key.bl_s2);
    try fusion.params.putFnConst(root, "vm_s1", &fc, key.vm_s1);
    try fusion.params.putFnConst(root, "vm_s2", &fc, key.vm_s2);
    return fc;
}

/// Pre-compiles and caches the specialized `QsaPrefillNaxI8PairedCore` Metal pipeline.
pub fn prewarmPrefillNaxI8PairedFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    key: PrefillNaxI8PairedFcKey,
) prep.DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) return error.UnsupportedOperation;
    if (key.kb != graphs.PREFILL_TOPK_CAP or
        key.bl_s1 < key.kb or
        key.bl_s2 == 0 or
        key.vm_s1 < graphs.HEAD_DIM or
        key.vm_s2 == 0)
    {
        return error.InvalidShape;
    }
    const fc = try buildPrefillNaxI8PairedFnConstants(key);
    const pso = try cache.getOrCompileBundleFc(dev, PREFILL_NAX_I8_PAIRED_BUNDLE, &fc);
    if (pso.simd_width != prep.SIMD_WIDTH or pso.max_tg_threads < 128) return error.OccupancyFloorFailed;
    return pso;
}

fn encodePrefillNaxI8PairedImpl(
    comptime require_fc: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: PrefillNaxI8PairedSpec,
) prep.DispatchError!prep.DispatchResult {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) return error.UnsupportedOperation;
    const facts: op_contract.Facts(PrefillArg) = .init(.{
        .q_q = spec.q_q.facts(),
        .q_s = spec.q_s.facts(),
        .k_q = spec.k_q.facts(),
        .k_s = spec.k_s.facts(),
        .v_q = spec.v_q.facts(),
        .vm = spec.vm.facts(),
        .blocks = spec.blocks.facts(),
        .out = spec.out.facts(),
    });
    const v = try op_contract.validate(&PREFILL_NAX_I8_PAIRED_CONTRACT, .metal, &facts, .{
        .offset = spec.offset,
        .k_len = spec.k_len,
        .h_blk_stride = spec.h_blk_stride,
    });

    const root = graphs.graph_qsa_prefill_nax_i8_paired_m11_bf16.single;
    const p: graphs.PrefillNaxI8PairedParams = .{
        .q_len = v.dims.q_len,
        .offset = spec.offset,
        .k_len = spec.k_len,
        .kb = v.dims.kb,
        .scale = spec.scale,
        .h_blk_stride = spec.h_blk_stride,
        .bl_s1 = v.dims.bl_s1,
        .bl_s2 = v.dims.bl_s2,
        .vm_s1 = v.dims.vm_s1,
        .vm_s2 = v.dims.vm_s2,
    };
    const grid = [3]u32{ prep.ceilDiv(v.dims.q_len, 2), v.dims.hkv, 1 };
    const tg = [3]u32{ 128, 1, 1 };

    const pso = if (comptime require_fc) fc_blk: {
        const fc = try buildPrefillNaxI8PairedFnConstants(.{
            .kb = v.dims.kb,
            .bl_s1 = v.dims.bl_s1,
            .bl_s2 = v.dims.bl_s2,
            .vm_s1 = v.dims.vm_s1,
            .vm_s2 = v.dims.vm_s2,
        });
        break :fc_blk try fusion.params.requireAndBindSpecialized(root, dev, cache, enc, v.ticket(), PREFILL_NAX_I8_PAIRED_BUNDLE, &fc, &p);
    } else rt_blk: {
        const pso_rt = try cache.getOrCompileBundle(dev, PREFILL_NAX_I8_PAIRED_BUNDLE);
        if (pso_rt.simd_width != prep.SIMD_WIDTH or pso_rt.max_tg_threads < 128) return error.OccupancyFloorFailed;
        try enc.bindPipeline(v.ticket(), pso_rt);
        try enc.setValue(graphs.PrefillNaxI8PairedParams, &p, comptime prep.paramsSlot(root));
        break :rt_blk pso_rt;
    };
    if (pso.simd_width != prep.SIMD_WIDTH or pso.max_tg_threads < 128) return error.OccupancyFloorFailed;

    try enc.setTensorReadOnly(spec.q_q, comptime prep.bufSlot(root, "q_q"));
    try enc.setTensorReadOnly(spec.q_s, comptime prep.bufSlot(root, "q_s"));
    try enc.setTensorReadOnly(spec.k_q, comptime prep.bufSlot(root, "k_q"));
    try enc.setTensorReadOnly(spec.k_s, comptime prep.bufSlot(root, "k_s"));
    try enc.setTensorReadOnly(spec.v_q, comptime prep.bufSlot(root, "v_q"));
    try enc.setTensorReadOnly(spec.blocks, comptime prep.bufSlot(root, "blocks"));
    try enc.setTensorReadOnly(spec.vm, comptime prep.bufSlot(root, "vm"));
    try enc.setTensor(spec.out, comptime prep.bufSlot(root, "out"));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = prep.graphNameFromBundle(PREFILL_NAX_I8_PAIRED_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = 12592 },
    };
}

/// Encodes `qsa_prefill_nax_i8_paired_m11_bf16` (Apple Metal 4.0 NAX).
///
/// ## Ordering contract
/// Caller MUST issue `enc.memoryBarrierBuffers()` before this call whenever `q_q`, `q_s`, `k_q`,
/// `k_s`, `v_q`, `vm`, or `blocks` was written earlier in the same compute encoder, and before
/// reusing `out` or overwriting inputs in a later layer (WAR hazard).
///
/// ## Precondition & documented deviation from v1
/// `blocks` rows MUST be strictly ascending with every non-sentinel ID `< tail_block`.
/// Unlike v1 (which reads out of bounds before `k_s` on negative block IDs), v2 masks negative
/// block IDs to 0 valid tokens (`uint(bid) < uint(n_blk_k)`). For all valid non-negative block
/// IDs `< tail_block`, v2 is 0-ULP identical to v1.
pub fn encodePrefillNaxI8Paired(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: PrefillNaxI8PairedSpec,
) prep.DispatchError!prep.DispatchResult {
    return encodePrefillNaxI8PairedImpl(false, dev, cache, enc, spec);
}

/// Encodes specialized `qsa_prefill_nax_i8_paired_m11_bf16` (`requireBundleFc` fail-closed).
pub fn encodePrefillNaxI8PairedFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: PrefillNaxI8PairedSpec,
) prep.DispatchError!prep.DispatchResult {
    return encodePrefillNaxI8PairedImpl(true, dev, cache, enc, spec);
}

test "qsa/prefill: comptime ABI slots, GQA=8 / alignment / TOPK_CAP refusals" {
    const r = graphs.graph_qsa_prefill_nax_i8_paired_m11_bf16.single;
    try std.testing.expectEqual(@as(u32, 0), comptime prep.bufSlot(r, "q_q"));
    try std.testing.expectEqual(@as(u32, 5), comptime prep.bufSlot(r, "blocks"));
    try std.testing.expectEqual(@as(u32, 6), comptime prep.bufSlot(r, "vm"));
    try std.testing.expectEqual(@as(u32, 7), comptime prep.bufSlot(r, "out"));
    try std.testing.expectEqual(@as(u32, 8), comptime prep.paramsSlot(r));

    const f_ok: op_contract.Facts(PrefillArg) = .init(.{
        .q_q = prep.makeFakeFacts(&.{ 1, 16, 64, 256 }, .int8, 1),
        .q_s = prep.makeFakeFacts(&.{16 * 64}, .float32, 2),
        .k_q = prep.makeFakeFacts(&.{ 1, 2, 64, 256 }, .int8, 3),
        .k_s = prep.makeFakeFacts(&.{2 * 64}, .float32, 4),
        .v_q = prep.makeFakeFacts(&.{ 1, 2, 64, 256 }, .int8, 5),
        .vm = prep.makeFakeFacts(&.{ 1, 2, 256 }, .float32, 6),
        .blocks = prep.makeFakeFacts(&.{ 1, 64, 512 }, .int32, 7),
        .out = prep.makeFakeFacts(&.{ 1, 16, 64, 256 }, .bfloat16, 8),
    });
    _ = try op_contract.validate(&PREFILL_NAX_I8_PAIRED_CONTRACT, .metal, &f_ok, .{ .offset = 0, .k_len = 64, .h_blk_stride = 0 });
    _ = try op_contract.validate(&PREFILL_NAX_I8_PAIRED_CONTRACT, .metal, &f_ok, .{ .offset = -10, .k_len = 64, .h_blk_stride = 0 });

    // Preserve v1 `qsa.zig:4167` refusal of `k_len == 0` and refuse `offset + q_len > k_len`.
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&PREFILL_NAX_I8_PAIRED_CONTRACT, .metal, &f_ok, .{ .offset = 0, .k_len = 0, .h_blk_stride = 0 }));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&PREFILL_NAX_I8_PAIRED_CONTRACT, .metal, &f_ok, .{ .offset = 1, .k_len = 64, .h_blk_stride = 0 }));

    // Refuse `h_blk_stride == 0` when `l_pad > ceil(k_len/4)*4` (prevents KV head 1 starting 1 block early),
    // while accepting explicit `h_blk_stride == l_pad / 4`.
    var f_padded = f_ok;
    f_padded.set(.k_q, prep.makeFakeFacts(&.{ 1, 2, 256, 256 }, .int8, 3));
    f_padded.set(.k_s, prep.makeFakeFacts(&.{2 * 256}, .float32, 4));
    f_padded.set(.v_q, prep.makeFakeFacts(&.{ 1, 2, 256, 256 }, .int8, 5));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&PREFILL_NAX_I8_PAIRED_CONTRACT, .metal, &f_padded, .{ .offset = 0, .k_len = 250, .h_blk_stride = 0 }));
    _ = try op_contract.validate(&PREFILL_NAX_I8_PAIRED_CONTRACT, .metal, &f_padded, .{ .offset = 0, .k_len = 250, .h_blk_stride = 64 });

    // Refuses kb != 512, invalid h_blk_stride, and misaligned q_q / k_s.
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&PREFILL_NAX_I8_PAIRED_CONTRACT, .metal, &f_ok, .{ .offset = 0, .k_len = 64, .h_blk_stride = 7 }));
    var bad_kb = f_ok;
    bad_kb.set(.blocks, prep.makeFakeFacts(&.{ 1, 64, 513 }, .int32, 7));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&PREFILL_NAX_I8_PAIRED_CONTRACT, .metal, &bad_kb, .{ .offset = 0, .k_len = 64, .h_blk_stride = 0 }));
    var small_kb = f_ok;
    small_kb.set(.blocks, prep.makeFakeFacts(&.{ 1, 64, 256 }, .int32, 7));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&PREFILL_NAX_I8_PAIRED_CONTRACT, .metal, &small_kb, .{ .offset = 0, .k_len = 64, .h_blk_stride = 0 }));

    var bad_align = f_ok;
    var qq_un = prep.makeFakeFacts(&.{ 1, 16, 64, 256 }, .int8, 1);
    qq_un.byte_offset = 8;
    bad_align.set(.q_q, qq_un);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&PREFILL_NAX_I8_PAIRED_CONTRACT, .metal, &bad_align, .{ .offset = 0, .k_len = 64, .h_blk_stride = 0 }));

    var bad_ks_align = f_ok;
    var ks_un = prep.makeFakeFacts(&.{2 * 64}, .float32, 4);
    ks_un.byte_offset = 4;
    bad_ks_align.set(.k_s, ks_un);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&PREFILL_NAX_I8_PAIRED_CONTRACT, .metal, &bad_ks_align, .{ .offset = 0, .k_len = 64, .h_blk_stride = 0 }));
}
