// SPDX-License-Identifier: Apache-2.0
//! Fail-closed `op_contract` dispatcher for HINT4v2 Scale+Shift G16 -> INT8 Unpack
//! (`s4d4` & `s16d16`, `M = 5121..18432` paired with `encodeMoeCoopStage1DirectB256` /
//! `encodeMoeCoopStage2Det5B256`).
//!
//! Ported from `Hint4lUnpackG16U64Core` (`UNPACK_V4=3`) with `0 B` SMEM, `0` barriers,
//! `0` private allocas, and optional `grid_blocks` persistent stride for co-scheduled overlap.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_tree = fusion.tree;
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const dispatch = @import("dispatch.zig");
const hint4l_moe_hybrid = @import("hint4l_moe_hybrid.zig");

const op_contract = qs.op_contract;
pub const Hint4PromptFormat = hint4l_moe_hybrid.Hint4PromptFormat;

pub const UNPACK_TG_THREADS: u32 = 256;
pub const UNPACK_CHUNKS16_PER_THREAD: u32 = 32;
pub const UNPACK_CHUNKS16_PER_TG: u64 = UNPACK_TG_THREADS * UNPACK_CHUNKS16_PER_THREAD; // 8192

pub const UNPACK_S4D4_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint4v2_s4d4_unpack_g16_i8_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint4v2_s4d4_unpack_g16_i8_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint4v2_s4d4_unpack_g16_i8_metal_math_mode,
};

pub const UNPACK_S16D16_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint4v2_s16d16_unpack_g16_i8_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint4v2_s16d16_unpack_g16_i8_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint4v2_s16d16_unpack_g16_i8_metal_math_mode,
};

pub fn hint4v2UnpackBundle(fmt: Hint4PromptFormat) op_contract.Error!qs.KernelBundle {
    return switch (fmt) {
        .hint4l => error.InvalidDType,
        .hint4v2_s4d4 => UNPACK_S4D4_BUNDLE,
        .hint4v2_s16d16 => UNPACK_S16D16_BUNDLE,
    };
}

pub fn prewarmHint4v2Unpack(dev: qs.Device, cache: *qs.PipelineCache, fmt: Hint4PromptFormat) dispatch.DispatchError!void {
    const bundle = try hint4v2UnpackBundle(fmt);
    _ = try cache.getOrCompileBundle(dev, bundle);
}

pub const Hint4v2UnpackArg = enum(u8) { w_pack, m_scales, q_out };
pub const Hint4v2UnpackMeta = struct {
    format: Hint4PromptFormat,
    total_rows: u32,
    k_dim: u32,
};
pub const Hint4v2UnpackDims = struct { total_blocks: u32 };

const DT_U8 = op_contract.DTypeSet.only(.uint8);
const DT_I8 = op_contract.DTypeSet.only(.int8);
const DT_U64_OR_U8 = op_contract.DTypeSet.fromSlice(&.{ .uint64, .uint8 });

fn roArg(comptime rank: op_contract.Rank, comptime dtypes: op_contract.DTypeSet) op_contract.ArgContract(dispatch.Route) {
    return .{
        .role = .buffer_ro,
        .required = true,
        .rank = rank,
        .dtypes = dtypes,
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    };
}

fn woArg(comptime rank: op_contract.Rank, comptime dtypes: op_contract.DTypeSet) op_contract.ArgContract(dispatch.Route) {
    return .{
        .role = .buffer_wo,
        .required = true,
        .rank = rank,
        .dtypes = dtypes,
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    };
}

fn validateHint4v2UnpackDims(
    facts: *const op_contract.Facts(Hint4v2UnpackArg),
    meta: Hint4v2UnpackMeta,
) op_contract.Error!op_contract.Need(Hint4v2UnpackArg, Hint4v2UnpackDims) {
    if (meta.format == .hint4l) return error.InvalidDType;
    if (meta.total_rows == 0 or meta.k_dim < 256 or (meta.k_dim % 256) != 0) return error.InvalidShape;

    const wf = facts.get(.w_pack) orelse return error.InvalidShape;
    const mf = facts.get(.m_scales) orelse return error.InvalidShape;
    const qf = facts.get(.q_out) orelse return error.InvalidShape;

    const m_want_dt: op_contract.DType = if (meta.format.isMs8Bit()) .uint8 else .uint64;
    if (mf.dtype != m_want_dt) return error.InvalidDType;
    if (!op_contract.isByteOffsetAligned(wf, 16) or !op_contract.isByteOffsetAligned(qf, 16))
        return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(mf, meta.format.msAlignBytes()))
        return error.InvalidShape;

    const rows: u64 = meta.total_rows;
    const k: u64 = meta.k_dim;
    const w_need = try op_contract.checkedMulU64(rows, k / 2);
    const m_need = try op_contract.checkedMulU64(rows, meta.format.msLastDim(meta.k_dim));
    const q_need = try op_contract.checkedMulU64(rows, k);
    const total_chunks16 = try op_contract.checkedMulU64(rows, k / 16);
    const total_blocks = std.math.cast(u32, (total_chunks16 + UNPACK_CHUNKS16_PER_TG - 1) / UNPACK_CHUNKS16_PER_TG) orelse
        return error.InvalidShape;
    if (total_blocks == 0) return error.InvalidShape;

    return .{
        .dims = .{ .total_blocks = total_blocks },
        .elems = .init(.{
            .w_pack = w_need,
            .m_scales = m_need,
            .q_out = q_need,
        }),
    };
}

pub const HINT4V2_UNPACK_CONTRACT: op_contract.OpContract(Hint4v2UnpackArg, dispatch.Route, Hint4v2UnpackMeta, Hint4v2UnpackDims) = .{
    .args = .init(.{
        .w_pack = roArg(op_contract.Rank.range(1, 3), DT_U8),
        .m_scales = roArg(op_contract.Rank.range(1, 3), DT_U64_OR_U8),
        .q_out = woArg(op_contract.Rank.range(1, 3), DT_I8),
    }),
    .kernels = .init(.{ .metal = &.{ UNPACK_S4D4_BUNDLE.fn_name_z, UNPACK_S16D16_BUNDLE.fn_name_z } }),
    .dims = validateHint4v2UnpackDims,
};

pub const Hint4v2UnpackSpec = struct {
    format: Hint4PromptFormat,
    w_pack: qs.Tensor,
    m_scales: qs.Tensor,
    q_out: qs.Tensor,
    total_rows: u32,
    k_dim: u32,
    /// Optional persistent grid-stride cap (`0` = full grid, `> 0` = co-scheduled cap e.g. 40).
    grid_blocks: u32 = 0,
};

fn bufSlot(comptime root: fusion_tree.Root, comptime name: []const u8) u32 {
    const abi = comptime blk: {
        @setEvalBranchQuota(200_000);
        break :blk fusion.params.deriveRootAbiLayout(root, .metal);
    };
    inline for (abi.buffers) |buf| {
        if (std.mem.eql(u8, buf.name, name)) return buf.index;
    }
    @compileError("hint4v2_unpack graph missing buffer slot '" ++ name ++ "'");
}

fn paramsSlot(comptime root: fusion_tree.Root) u32 {
    const abi = comptime blk: {
        @setEvalBranchQuota(200_000);
        break :blk fusion.params.deriveRootAbiLayout(root, .metal);
    };
    if (!abi.hasParamsBinding()) @compileError("hint4v2_unpack graph missing params binding");
    return abi.params_buffer_index;
}

pub fn encodeHint4v2UnpackWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: Hint4v2UnpackSpec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const facts: op_contract.Facts(Hint4v2UnpackArg) = .init(.{
        .w_pack = spec.w_pack.facts(),
        .m_scales = spec.m_scales.facts(),
        .q_out = spec.q_out.facts(),
    });
    const v = try op_contract.validate(&HINT4V2_UNPACK_CONTRACT, .metal, &facts, .{
        .format = spec.format,
        .total_rows = spec.total_rows,
        .k_dim = spec.k_dim,
    });
    const bundle = try hint4v2UnpackBundle(spec.format);
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.UnvalidatedDispatch;
    if (pso.simd_width != 32) return error.OccupancyFloorFailed;
    if (pso.max_tg_threads < UNPACK_TG_THREADS) return error.OccupancyFloorFailed;

    const root_s4 = graphs.graph_nax_int8_hint4v2_s4d4_unpack_g16_i8.single;
    const root_s16 = graphs.graph_nax_int8_hint4v2_s16d16_unpack_g16_i8.single;
    comptime {
        for ([_][]const u8{ "w_pack", "m_scales", "q_out" }) |slot| {
            if (bufSlot(root_s4, slot) != bufSlot(root_s16, slot))
                @compileError("hint4v2_unpack slot mismatch on " ++ slot);
        }
        if (paramsSlot(root_s4) != paramsSlot(root_s16))
            @compileError("hint4v2_unpack params slot mismatch");
        if (@sizeOf(graphs.Hint4v2UnpackParams) != 12)
            @compileError("Hint4v2UnpackParams must be 12 bytes");
    }

    const launch_blocks: u32 = if (spec.grid_blocks > 0)
        @min(spec.grid_blocks, v.dims.total_blocks)
    else
        v.dims.total_blocks;

    const p: graphs.Hint4v2UnpackParams = .{
        .total_rows = spec.total_rows,
        .k_dim = spec.k_dim,
        .grid_blocks = launch_blocks,
    };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.w_pack, comptime bufSlot(root_s4, "w_pack"));
    try enc.setTensorReadOnly(spec.m_scales, comptime bufSlot(root_s4, "m_scales"));
    try enc.setTensor(spec.q_out, comptime bufSlot(root_s4, "q_out"));
    try enc.setValue(graphs.Hint4v2UnpackParams, &p, comptime paramsSlot(root_s4));

    const grid: [3]u32 = .{ launch_blocks, 1, 1 };
    const tg: [3]u32 = .{ UNPACK_TG_THREADS, 1, 1 };
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = if (spec.format == .hint4v2_s4d4)
            "nax_int8_hint4v2_s4d4_unpack_g16_i8"
        else
            "nax_int8_hint4v2_s16d16_unpack_g16_i8",
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 0,
        },
    };
}

pub fn encodeHint4v2Unpack(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Hint4v2UnpackSpec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const bundle = try hint4v2UnpackBundle(spec.format);
    const pso = try cache.getOrCompileBundle(dev, bundle);
    return encodeHint4v2UnpackWithPso(enc, pso, spec);
}

// ── Host Contract Unit Tests ────────────────────────────────────────────────

fn fakeFacts(shape: []const usize, dtype: op_contract.DType, buf_id: usize, byte_off: usize) op_contract.ArgFacts {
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
        .byte_offset = byte_off,
    };
}

test "hint4v2_unpack: s4d4 and s16d16 contracts accept valid shapes and refuse mismatches/unaligned/alias" {
    const rows: usize = 256 * 1024;
    const k: usize = 2048;

    const f_s4 = op_contract.Facts(Hint4v2UnpackArg).init(.{
        .w_pack = fakeFacts(&.{ 256, 1024, k / 2 }, .uint8, 1, 0),
        .m_scales = fakeFacts(&.{ 256, 1024, k / 256 }, .uint64, 2, 0),
        .q_out = fakeFacts(&.{ 256, 1024, k }, .int8, 3, 0),
    });
    const v_s4 = try op_contract.validate(&HINT4V2_UNPACK_CONTRACT, .metal, &f_s4, .{ .format = .hint4v2_s4d4, .total_rows = rows, .k_dim = k });
    try std.testing.expectEqual(@as(u32, 4096), v_s4.dims.total_blocks);

    const f_s16 = op_contract.Facts(Hint4v2UnpackArg).init(.{
        .w_pack = fakeFacts(&.{ 256, 1024, k / 2 }, .uint8, 1, 0),
        .m_scales = fakeFacts(&.{ 256, 1024, k / 16 }, .uint8, 2, 0),
        .q_out = fakeFacts(&.{ 256, 1024, k }, .int8, 3, 0),
    });
    const v_s16 = try op_contract.validate(&HINT4V2_UNPACK_CONTRACT, .metal, &f_s16, .{ .format = .hint4v2_s16d16, .total_rows = rows, .k_dim = k });
    try std.testing.expectEqual(@as(u32, 4096), v_s16.dims.total_blocks);

    try std.testing.expectError(error.InvalidDType, op_contract.validate(&HINT4V2_UNPACK_CONTRACT, .metal, &f_s4, .{ .format = .hint4l, .total_rows = rows, .k_dim = k }));
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&HINT4V2_UNPACK_CONTRACT, .metal, &f_s4, .{ .format = .hint4v2_s16d16, .total_rows = rows, .k_dim = k }));
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&HINT4V2_UNPACK_CONTRACT, .metal, &f_s16, .{ .format = .hint4v2_s4d4, .total_rows = rows, .k_dim = k }));

    var bad_al = f_s16;
    bad_al.items[@backingInt(Hint4v2UnpackArg.m_scales)] = fakeFacts(&.{ 256, 1024, k / 16 }, .uint8, 2, 8);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4V2_UNPACK_CONTRACT, .metal, &bad_al, .{ .format = .hint4v2_s16d16, .total_rows = rows, .k_dim = k }));

    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4V2_UNPACK_CONTRACT, .metal, &f_s16, .{ .format = .hint4v2_s16d16, .total_rows = rows, .k_dim = 128 }));

    var bad_alias = f_s16;
    bad_alias.items[@backingInt(Hint4v2UnpackArg.q_out)] = fakeFacts(&.{ 256, 1024, k }, .int8, 1, 0);
    try std.testing.expectError(error.AliasedOutput, op_contract.validate(&HINT4V2_UNPACK_CONTRACT, .metal, &bad_alias, .{ .format = .hint4v2_s16d16, .total_rows = rows, .k_dim = k }));
}
