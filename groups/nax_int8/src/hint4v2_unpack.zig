// SPDX-License-Identifier: Apache-2.0
//! Fail-closed `op_contract` dispatcher for HINTv2 (16s x 16d: HINT4/HINT5/HINT6) G16 -> INT8 Unpack
//! (HINT4v2 `S1: 5121..63488`, `S2: 7169..63488`, capped by `graphs.COOP_B256_MAX_M`, paired with
//! `encodeMoeCoopStage1DirectB256` / `encodeMoeCoopStage2Det5B256`).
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
pub const HintPromptFormat = hint4l_moe_hybrid.HintPromptFormat;

pub const UNPACK_TG_THREADS: u32 = 256;
pub const UNPACK_CHUNKS16_PER_THREAD: u32 = 32;
pub const UNPACK_CHUNKS16_PER_TG: u64 = UNPACK_TG_THREADS * UNPACK_CHUNKS16_PER_THREAD; // 8192
pub const UNPACK_SMALL_CHUNKS16_PER_THREAD: u32 = 8;
pub const UNPACK_SMALL_CHUNKS16_PER_TG: u64 = UNPACK_TG_THREADS * UNPACK_SMALL_CHUNKS16_PER_THREAD; // 2048
/// Rank-2 trunk tensors whose 32-chunk grid has `< 80` threadgroups (`out_proj`/`o_proj` 64,
/// `hc.down`/`hc.up`/`shared_gu` 16, `shared_dn` 8) use the 8-chunk unpack variant (4x TGs).
pub const UNPACK_SMALL_N_MAX_C32_BLOCKS: u64 = 79;

pub const UNPACK_S16D16_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint4v2_s16d16_unpack_g16_i8_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint4v2_s16d16_unpack_g16_i8_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint4v2_s16d16_unpack_g16_i8_metal_math_mode,
};

pub const UNPACK_HINT5_S16D16_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint5v2_s16d16_unpack_g16_i8_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint5v2_s16d16_unpack_g16_i8_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint5v2_s16d16_unpack_g16_i8_metal_math_mode,
};

pub const UNPACK_HINT6_S16D16_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint6v2_s16d16_unpack_g16_i8_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint6v2_s16d16_unpack_g16_i8_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint6v2_s16d16_unpack_g16_i8_metal_math_mode,
};

pub const UNPACK_S16D16_C8_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint4v2_s16d16_unpack_g16_c8_i8_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint4v2_s16d16_unpack_g16_c8_i8_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint4v2_s16d16_unpack_g16_c8_i8_metal_math_mode,
};

pub const UNPACK_HINT5_S16D16_C8_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint5v2_s16d16_unpack_g16_c8_i8_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint5v2_s16d16_unpack_g16_c8_i8_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint5v2_s16d16_unpack_g16_c8_i8_metal_math_mode,
};

pub const UNPACK_HINT6_S16D16_C8_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint6v2_s16d16_unpack_g16_c8_i8_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint6v2_s16d16_unpack_g16_c8_i8_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint6v2_s16d16_unpack_g16_c8_i8_metal_math_mode,
};

pub fn hint4v2UnpackBundle(fmt: HintPromptFormat) op_contract.Error!qs.KernelBundle {
    return switch (fmt) {
        .hint4l => error.InvalidDType,
        .hint4v2_s16d16 => UNPACK_S16D16_BUNDLE,
        .hint5v2_s16d16 => UNPACK_HINT5_S16D16_BUNDLE,
        .hint6v2_s16d16 => UNPACK_HINT6_S16D16_BUNDLE,
    };
}

pub fn hint4v2UnpackC8Bundle(fmt: HintPromptFormat) op_contract.Error!qs.KernelBundle {
    return switch (fmt) {
        .hint4l => error.InvalidDType,
        .hint4v2_s16d16 => UNPACK_S16D16_C8_BUNDLE,
        .hint5v2_s16d16 => UNPACK_HINT5_S16D16_C8_BUNDLE,
        .hint6v2_s16d16 => UNPACK_HINT6_S16D16_C8_BUNDLE,
    };
}

/// Single-owner selector for the 8-chunk small-N rank-2 trunk unpack kernel.
pub fn useSmallTrunkUnpack(total_rows: u32, k_dim: u32) bool {
    const total_chunks16: u64 = @as(u64, total_rows) * @as(u64, k_dim / 16);
    const c32_blocks = (total_chunks16 + UNPACK_CHUNKS16_PER_TG - 1) / UNPACK_CHUNKS16_PER_TG;
    return c32_blocks <= UNPACK_SMALL_N_MAX_C32_BLOCKS;
}

/// Single-owner bundle lookup for rank-2 2D trunk unpack (`c8` for small-N, `c32` otherwise).
pub fn hintTrunkUnpackBundleFor(fmt: HintPromptFormat, total_rows: u32, k_dim: u32) op_contract.Error!qs.KernelBundle {
    return if (useSmallTrunkUnpack(total_rows, k_dim))
        hint4v2UnpackC8Bundle(fmt)
    else
        hint4v2UnpackBundle(fmt);
}

pub fn prewarmHint4v2Unpack(dev: qs.Device, cache: *qs.PipelineCache, fmt: HintPromptFormat) dispatch.DispatchError!void {
    try hint4l_moe_hybrid.requireServedPromptFormatDispatch(fmt);
    const bundle = try hint4v2UnpackBundle(fmt);
    _ = try cache.getOrCompileBundle(dev, bundle);
}

/// Prewarm both large-N (`c32`) and small-N (`c8`) rank-2 2D trunk G16 -> INT8 unpack PSOs for
/// `fmt` (`HINT4/5/6v2`) without unlocking untimed 3D expert prompt widths.
pub fn prewarmHintTrunkUnpack(dev: qs.Device, cache: *qs.PipelineCache, fmt: HintPromptFormat) dispatch.DispatchError!void {
    try hint4l_moe_hybrid.requireServedTrunkDecodeFormat(fmt);
    _ = try cache.getOrCompileBundle(dev, try hint4v2UnpackBundle(fmt));
    _ = try cache.getOrCompileBundle(dev, try hint4v2UnpackC8Bundle(fmt));
}

pub const Hint4v2UnpackArg = enum(u8) { w_pack, m_scales, q_out };
pub const Hint4v2UnpackMeta = struct {
    format: HintPromptFormat,
    total_rows: u32,
    k_dim: u32,
};
pub const Hint4v2UnpackDims = struct { total_blocks: u32 };

const DT_U8 = op_contract.DTypeSet.only(.uint8);
const DT_I8 = op_contract.DTypeSet.only(.int8);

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

fn checkRowMajorShape(f: op_contract.ArgFacts, total_rows: u64, last_dim: u64) op_contract.Error!void {
    switch (f.ndim) {
        1 => {
            const d0 = try op_contract.checkedPosDimU32(f.shape[0]);
            const need = try op_contract.checkedMulU64(total_rows, last_dim);
            if (@as(u64, d0) != need) return error.InvalidShape;
        },
        2 => {
            const d0 = try op_contract.checkedPosDimU32(f.shape[0]);
            const d1 = try op_contract.checkedPosDimU32(f.shape[1]);
            if (@as(u64, d0) != total_rows or @as(u64, d1) != last_dim) return error.InvalidShape;
        },
        3 => {
            const d0 = try op_contract.checkedPosDimU32(f.shape[0]);
            const d1 = try op_contract.checkedPosDimU32(f.shape[1]);
            const d2 = try op_contract.checkedPosDimU32(f.shape[2]);
            const prod = try op_contract.checkedMulU64(@as(u64, d0), @as(u64, d1));
            if (prod != total_rows or @as(u64, d2) != last_dim) return error.InvalidShape;
        },
        else => return error.InvalidShape,
    }
}

fn validateHint4v2UnpackDimsImpl(
    facts: *const op_contract.Facts(Hint4v2UnpackArg),
    meta: Hint4v2UnpackMeta,
    enforce_served: bool,
    chunks_per_tg: u64,
) op_contract.Error!op_contract.Need(Hint4v2UnpackArg, Hint4v2UnpackDims) {
    if (enforce_served) try hint4l_moe_hybrid.requireServedPromptFormat(meta.format);
    if (meta.format == .hint4l) return error.InvalidDType;
    if (meta.total_rows == 0 or meta.k_dim < 256 or (meta.k_dim % 256) != 0) return error.InvalidShape;

    const wf = facts.get(.w_pack) orelse return error.InvalidShape;
    const mf = facts.get(.m_scales) orelse return error.InvalidShape;
    const qf = facts.get(.q_out) orelse return error.InvalidShape;

    const hf = meta.format.facts();
    if (mf.dtype != hf.ms_dtype) return error.InvalidDType;
    if (!op_contract.isByteOffsetAligned(wf, hf.w_align_bytes) or !op_contract.isByteOffsetAligned(qf, 16))
        return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(mf, hf.ms_align_bytes))
        return error.InvalidShape;

    const rows: u64 = meta.total_rows;
    const k: u64 = meta.k_dim;
    const w_last: u64 = meta.format.weightBytesPerRow(meta.k_dim);
    const ms_last: u64 = meta.format.msLastDim(meta.k_dim);
    try checkRowMajorShape(wf, rows, w_last);
    try checkRowMajorShape(mf, rows, ms_last);
    try checkRowMajorShape(qf, rows, k);
    const w_need = try op_contract.checkedMulU64(rows, w_last);
    const m_need = try op_contract.checkedMulU64(rows, ms_last);
    const q_need = try op_contract.checkedMulU64(rows, k);
    const total_chunks16 = try op_contract.checkedMulU64(rows, k / 16);
    const total_blocks = std.math.cast(u32, (total_chunks16 + chunks_per_tg - 1) / chunks_per_tg) orelse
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

fn validateHint4v2UnpackDims(
    facts: *const op_contract.Facts(Hint4v2UnpackArg),
    meta: Hint4v2UnpackMeta,
) op_contract.Error!op_contract.Need(Hint4v2UnpackArg, Hint4v2UnpackDims) {
    return validateHint4v2UnpackDimsImpl(facts, meta, true, UNPACK_CHUNKS16_PER_TG);
}

fn validateHintTrunkUnpackDims(
    facts: *const op_contract.Facts(Hint4v2UnpackArg),
    meta: Hint4v2UnpackMeta,
) op_contract.Error!op_contract.Need(Hint4v2UnpackArg, Hint4v2UnpackDims) {
    try hint4l_moe_hybrid.requireServedTrunkDecodeFormat(meta.format);
    const chunks_per_tg = if (useSmallTrunkUnpack(meta.total_rows, meta.k_dim))
        UNPACK_SMALL_CHUNKS16_PER_TG
    else
        UNPACK_CHUNKS16_PER_TG;
    return validateHint4v2UnpackDimsImpl(facts, meta, false, chunks_per_tg);
}

pub const HINT4V2_UNPACK_CONTRACT: op_contract.OpContract(Hint4v2UnpackArg, dispatch.Route, Hint4v2UnpackMeta, Hint4v2UnpackDims) = .{
    .args = .init(.{
        .w_pack = roArg(op_contract.Rank.range(1, 3), DT_U8),
        .m_scales = roArg(op_contract.Rank.range(1, 3), DT_U8),
        .q_out = woArg(op_contract.Rank.range(1, 3), DT_I8),
    }),
    .kernels = .init(.{ .metal = &.{
        UNPACK_S16D16_BUNDLE.fn_name_z,
        UNPACK_HINT5_S16D16_BUNDLE.fn_name_z,
        UNPACK_HINT6_S16D16_BUNDLE.fn_name_z,
    } }),
    .dims = validateHint4v2UnpackDims,
};

/// Rank-2-only contract for transient 2D trunk unpack (`[N, K*B/8]` + `[N, K/16]` -> `[N, K] i8`)
/// before served `HINT8` prompt kernels. Refuses rank-1/rank-3 tensors so 3D experts stay gated on
/// `served_expert_prompt`.
pub const HINT_TRUNK_UNPACK_CONTRACT: op_contract.OpContract(Hint4v2UnpackArg, dispatch.Route, Hint4v2UnpackMeta, Hint4v2UnpackDims) = .{
    .args = .init(.{
        .w_pack = roArg(op_contract.Rank.exact(2), DT_U8),
        .m_scales = roArg(op_contract.Rank.exact(2), DT_U8),
        .q_out = woArg(op_contract.Rank.exact(2), DT_I8),
    }),
    .kernels = .init(.{ .metal = &.{
        UNPACK_S16D16_BUNDLE.fn_name_z,
        UNPACK_HINT5_S16D16_BUNDLE.fn_name_z,
        UNPACK_HINT6_S16D16_BUNDLE.fn_name_z,
        UNPACK_S16D16_C8_BUNDLE.fn_name_z,
        UNPACK_HINT5_S16D16_C8_BUNDLE.fn_name_z,
        UNPACK_HINT6_S16D16_C8_BUNDLE.fn_name_z,
    } }),
    .dims = validateHintTrunkUnpackDims,
};

pub const Hint4v2UnpackSpec = struct {
    format: HintPromptFormat,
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

fn dispatchHintUnpackValidated(
    enc: *qs.Encoder,
    ticket: op_contract.DispatchTicket,
    pso: qs.Pipeline,
    bundle: qs.KernelBundle,
    spec: Hint4v2UnpackSpec,
    total_blocks: u32,
) dispatch.DispatchError!dispatch.DispatchResult {
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.UnvalidatedDispatch;
    if (pso.simd_width != 32) return error.OccupancyFloorFailed;
    if (pso.max_tg_threads < UNPACK_TG_THREADS) return error.OccupancyFloorFailed;

    const root_s16 = graphs.graph_nax_int8_hint4v2_s16d16_unpack_g16_i8.single;
    comptime {
        if (@sizeOf(graphs.Hint4v2UnpackParams) != 12)
            @compileError("Hint4v2UnpackParams must be 12 bytes");
        for ([_]fusion_tree.Root{
            graphs.graph_nax_int8_hint5v2_s16d16_unpack_g16_i8.single,
            graphs.graph_nax_int8_hint6v2_s16d16_unpack_g16_i8.single,
            graphs.graph_nax_int8_hint4v2_s16d16_unpack_g16_c8_i8.single,
            graphs.graph_nax_int8_hint5v2_s16d16_unpack_g16_c8_i8.single,
            graphs.graph_nax_int8_hint6v2_s16d16_unpack_g16_c8_i8.single,
        }) |r| {
            if (paramsSlot(r) != paramsSlot(root_s16)) @compileError("hint unpack params slot mismatch");
            for ([_][]const u8{ "w_pack", "m_scales", "q_out" }) |nm| {
                if (bufSlot(r, nm) != bufSlot(root_s16, nm)) @compileError("hint unpack buffer slot mismatch: " ++ nm);
            }
        }
    }

    const launch_blocks: u32 = if (spec.grid_blocks > 0)
        @min(spec.grid_blocks, total_blocks)
    else
        total_blocks;

    const p: graphs.Hint4v2UnpackParams = .{
        .total_rows = spec.total_rows,
        .k_dim = spec.k_dim,
        .grid_blocks = launch_blocks,
    };

    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(spec.w_pack, comptime bufSlot(root_s16, "w_pack"));
    try enc.setTensorReadOnly(spec.m_scales, comptime bufSlot(root_s16, "m_scales"));
    try enc.setTensor(spec.q_out, comptime bufSlot(root_s16, "q_out"));
    try enc.setValue(graphs.Hint4v2UnpackParams, &p, comptime paramsSlot(root_s16));

    const grid: [3]u32 = .{ launch_blocks, 1, 1 };
    const tg: [3]u32 = .{ UNPACK_TG_THREADS, 1, 1 };
    try enc.launchThreadgroups(ticket, grid, tg);
    const raw_name: []const u8 = bundle.fn_name_z;
    const graph_name = if (std.mem.startsWith(u8, raw_name, "qs_fus__")) raw_name[8..] else raw_name;
    return .{
        .graph_name = graph_name,
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 0,
        },
    };
}

pub fn encodeHint4v2UnpackWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: Hint4v2UnpackSpec,
) dispatch.DispatchError!dispatch.DispatchResult {
    try hint4l_moe_hybrid.requireServedPromptFormatDispatch(spec.format);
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
    return dispatchHintUnpackValidated(enc, v.ticket(), pso, bundle, spec, v.dims.total_blocks);
}

pub fn encodeHint4v2Unpack(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Hint4v2UnpackSpec,
) dispatch.DispatchError!dispatch.DispatchResult {
    try hint4l_moe_hybrid.requireServedPromptFormatDispatch(spec.format);
    const bundle = try hint4v2UnpackBundle(spec.format);
    const pso = try cache.getOrCompileBundle(dev, bundle);
    return encodeHint4v2UnpackWithPso(enc, pso, spec);
}

/// Rank-2 transient 2D trunk unpack (`[N, K*B/8]` + `[N, K/16]` -> `[N, K] i8`) for `HINT4/5/6v2`
/// before served `HINT8` prompt kernels. Refuses rank-3 expert tensors and transposed `[K/16, N]` scales.
pub fn encodeHintTrunkUnpackWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: Hint4v2UnpackSpec,
) dispatch.DispatchError!dispatch.DispatchResult {
    try hint4l_moe_hybrid.requireServedTrunkDecodeFormat(spec.format);
    const facts: op_contract.Facts(Hint4v2UnpackArg) = .init(.{
        .w_pack = spec.w_pack.facts(),
        .m_scales = spec.m_scales.facts(),
        .q_out = spec.q_out.facts(),
    });
    const v = try op_contract.validate(&HINT_TRUNK_UNPACK_CONTRACT, .metal, &facts, .{
        .format = spec.format,
        .total_rows = spec.total_rows,
        .k_dim = spec.k_dim,
    });
    const bundle = try hintTrunkUnpackBundleFor(spec.format, spec.total_rows, spec.k_dim);
    return dispatchHintUnpackValidated(enc, v.ticket(), pso, bundle, spec, v.dims.total_blocks);
}

pub fn encodeHintTrunkUnpack(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Hint4v2UnpackSpec,
) dispatch.DispatchError!dispatch.DispatchResult {
    try hint4l_moe_hybrid.requireServedTrunkDecodeFormat(spec.format);
    const bundle = try hintTrunkUnpackBundleFor(spec.format, spec.total_rows, spec.k_dim);
    const pso = try cache.getOrCompileBundle(dev, bundle);
    return encodeHintTrunkUnpackWithPso(enc, pso, spec);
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

test "hint4v2_unpack: s16d16 contract accepts valid shapes and refuses mismatches/unaligned/alias" {
    const rows: usize = 256 * 1024;
    const k: usize = 2048;

    const f_u64 = op_contract.Facts(Hint4v2UnpackArg).init(.{
        .w_pack = fakeFacts(&.{ 256, 1024, k / 2 }, .uint8, 1, 0),
        .m_scales = fakeFacts(&.{ 256, 1024, k / 256 }, .uint64, 2, 0),
        .q_out = fakeFacts(&.{ 256, 1024, k }, .int8, 3, 0),
    });

    const f_s16 = op_contract.Facts(Hint4v2UnpackArg).init(.{
        .w_pack = fakeFacts(&.{ 256, 1024, k / 2 }, .uint8, 1, 0),
        .m_scales = fakeFacts(&.{ 256, 1024, k / 16 }, .uint8, 2, 0),
        .q_out = fakeFacts(&.{ 256, 1024, k }, .int8, 3, 0),
    });
    const v_s16 = try op_contract.validate(&HINT4V2_UNPACK_CONTRACT, .metal, &f_s16, .{ .format = .hint4v2_s16d16, .total_rows = rows, .k_dim = k });
    try std.testing.expectEqual(@as(u32, 4096), v_s16.dims.total_blocks);

    try std.testing.expectError(error.InvalidDType, op_contract.validate(&HINT4V2_UNPACK_CONTRACT, .metal, &f_u64, .{ .format = .hint4l, .total_rows = rows, .k_dim = k }));
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&HINT4V2_UNPACK_CONTRACT, .metal, &f_u64, .{ .format = .hint4v2_s16d16, .total_rows = rows, .k_dim = k }));
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&HINT4V2_UNPACK_CONTRACT, .metal, &f_s16, .{ .format = .hint4l, .total_rows = rows, .k_dim = k }));

    var bad_al = f_s16;
    bad_al.set(.m_scales, fakeFacts(&.{ 256, 1024, k / 16 }, .uint8, 2, 8));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4V2_UNPACK_CONTRACT, .metal, &bad_al, .{ .format = .hint4v2_s16d16, .total_rows = rows, .k_dim = k }));

    var bad_w_al = f_s16;
    bad_w_al.set(.w_pack, fakeFacts(&.{ 256, 1024, k / 2 }, .uint8, 1, 8));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4V2_UNPACK_CONTRACT, .metal, &bad_w_al, .{ .format = .hint4v2_s16d16, .total_rows = rows, .k_dim = k }));

    var bad_q_al = f_s16;
    bad_q_al.set(.q_out, fakeFacts(&.{ 256, 1024, k }, .int8, 3, 8));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4V2_UNPACK_CONTRACT, .metal, &bad_q_al, .{ .format = .hint4v2_s16d16, .total_rows = rows, .k_dim = k }));

    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4V2_UNPACK_CONTRACT, .metal, &f_s16, .{ .format = .hint4v2_s16d16, .total_rows = rows, .k_dim = 128 }));

    var bad_alias = f_s16;
    bad_alias.set(.q_out, fakeFacts(&.{ 256, 1024, k }, .int8, 1, 0));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4V2_UNPACK_CONTRACT, .metal, &bad_alias, .{ .format = .hint4v2_s16d16, .total_rows = rows, .k_dim = k }));

    // Valid 2D and 1D flattened shapes accepted; mismatched 2D/3D shapes with identical element counts refused.
    const f_2d = op_contract.Facts(Hint4v2UnpackArg).init(.{
        .w_pack = fakeFacts(&.{ rows, k / 2 }, .uint8, 1, 0),
        .m_scales = fakeFacts(&.{ rows, k / 16 }, .uint8, 2, 0),
        .q_out = fakeFacts(&.{ rows, k }, .int8, 3, 0),
    });
    _ = try op_contract.validate(&HINT4V2_UNPACK_CONTRACT, .metal, &f_2d, .{ .format = .hint4v2_s16d16, .total_rows = rows, .k_dim = k });

    const f_1d = op_contract.Facts(Hint4v2UnpackArg).init(.{
        .w_pack = fakeFacts(&.{rows * (k / 2)}, .uint8, 1, 0),
        .m_scales = fakeFacts(&.{rows * (k / 16)}, .uint8, 2, 0),
        .q_out = fakeFacts(&.{rows * k}, .int8, 3, 0),
    });
    _ = try op_contract.validate(&HINT4V2_UNPACK_CONTRACT, .metal, &f_1d, .{ .format = .hint4v2_s16d16, .total_rows = rows, .k_dim = k });

    var bad_w_shape = f_s16;
    bad_w_shape.set(.w_pack, fakeFacts(&.{ 256, 2048, k / 4 }, .uint8, 1, 0));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4V2_UNPACK_CONTRACT, .metal, &bad_w_shape, .{ .format = .hint4v2_s16d16, .total_rows = rows, .k_dim = k }));

    var bad_m_shape = f_s16;
    bad_m_shape.set(.m_scales, fakeFacts(&.{ 256, 2048, k / 32 }, .uint8, 2, 0));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4V2_UNPACK_CONTRACT, .metal, &bad_m_shape, .{ .format = .hint4v2_s16d16, .total_rows = rows, .k_dim = k }));

    var bad_q_shape = f_2d;
    bad_q_shape.set(.q_out, fakeFacts(&.{ rows * 2, k / 2 }, .int8, 3, 0));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4V2_UNPACK_CONTRACT, .metal, &bad_q_shape, .{ .format = .hint4v2_s16d16, .total_rows = rows, .k_dim = k }));

    // Same element count, wrong row-major layout (e.g., transposed [K/16, rows] vs [rows, K/16]) must be refused.
    const f_2d_bad_m = op_contract.Facts(Hint4v2UnpackArg).init(.{
        .w_pack = fakeFacts(&.{ 2048, k / 2 }, .uint8, 1, 0),
        .m_scales = fakeFacts(&.{ k / 16, 2048 }, .uint8, 2, 0),
        .q_out = fakeFacts(&.{ 2048, k }, .int8, 3, 0),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4V2_UNPACK_CONTRACT, .metal, &f_2d_bad_m, .{ .format = .hint4v2_s16d16, .total_rows = 2048, .k_dim = k }));

    // Unserved prompt widths (HINT5v2 & HINT6v2 prior to M5 Ultra border sweep) fail closed on
    // public dispatch (`UnservedPromptWidth`) and `op_contract` backstop (`InvalidDType`), while
    // test-only `enforce_served = false` keeps their exact `K*B/8` width & 16 B alignment checks pinned.
    for ([_]HintPromptFormat{ .hint5v2_s16d16, .hint6v2_s16d16 }) |fmt| {
        try std.testing.expectError(error.UnservedPromptWidth, hint4l_moe_hybrid.requireServedPromptFormatDispatch(fmt));
        const w_cols: usize = fmt.weightBytesPerRow(k);
        const f_ok = op_contract.Facts(Hint4v2UnpackArg).init(.{
            .w_pack = fakeFacts(&.{ 256, 1024, w_cols }, .uint8, 1, 0),
            .m_scales = fakeFacts(&.{ 256, 1024, k / 16 }, .uint8, 2, 0),
            .q_out = fakeFacts(&.{ 256, 1024, k }, .int8, 3, 0),
        });
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&HINT4V2_UNPACK_CONTRACT, .metal, &f_ok, .{ .format = fmt, .total_rows = rows, .k_dim = k }));
        const v_ok = try validateHint4v2UnpackDimsImpl(&f_ok, .{ .format = fmt, .total_rows = rows, .k_dim = k }, false, UNPACK_CHUNKS16_PER_TG);
        try std.testing.expectEqual(@as(u32, 4096), v_ok.dims.total_blocks);
        try std.testing.expectEqual(@as(u64, rows) * w_cols, v_ok.elems.get(.w_pack));
        var bad_w8 = f_ok;
        bad_w8.set(.w_pack, fakeFacts(&.{ 256, 1024, w_cols }, .uint8, 1, 8));
        try std.testing.expectError(error.InvalidShape, validateHint4v2UnpackDimsImpl(&bad_w8, .{ .format = fmt, .total_rows = rows, .k_dim = k }, false, UNPACK_CHUNKS16_PER_TG));
        var bad_w_width = f_ok;
        bad_w_width.set(.w_pack, fakeFacts(&.{ 256, 1024, k / 2 }, .uint8, 1, 0));
        try std.testing.expectError(error.InvalidShape, validateHint4v2UnpackDimsImpl(&bad_w_width, .{ .format = fmt, .total_rows = rows, .k_dim = k }, false, UNPACK_CHUNKS16_PER_TG));
        var bad_m8 = f_ok;
        bad_m8.set(.m_scales, fakeFacts(&.{ 256, 1024, k / 16 }, .uint8, 2, 8));
        try std.testing.expectError(error.InvalidShape, validateHint4v2UnpackDimsImpl(&bad_m8, .{ .format = fmt, .total_rows = rows, .k_dim = k }, false, UNPACK_CHUNKS16_PER_TG));
    }

    // Rank-2 2D trunk layout: require row-major `m_scales = [N, K/16]` and refuse transposed `[K/16, N]` (`N != K/16`).
    const trunk_n: usize = 2048;
    const trunk_k: usize = 2048; // msLastDim = 128 != trunk_n
    const f2d_h4 = op_contract.Facts(Hint4v2UnpackArg).init(.{
        .w_pack = fakeFacts(&.{ trunk_n, HintPromptFormat.hint4v2_s16d16.weightBytesPerRow(trunk_k) }, .uint8, 1, 0),
        .m_scales = fakeFacts(&.{ trunk_n, trunk_k / 16 }, .uint8, 2, 0),
        .q_out = fakeFacts(&.{ trunk_n, trunk_k }, .int8, 3, 0),
    });
    _ = try op_contract.validate(&HINT4V2_UNPACK_CONTRACT, .metal, &f2d_h4, .{
        .format = .hint4v2_s16d16,
        .total_rows = trunk_n,
        .k_dim = trunk_k,
    });
    var f2d_h4_transposed = f2d_h4;
    f2d_h4_transposed.set(.m_scales, fakeFacts(&.{ trunk_k / 16, trunk_n }, .uint8, 2, 0));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4V2_UNPACK_CONTRACT, .metal, &f2d_h4_transposed, .{
        .format = .hint4v2_s16d16,
        .total_rows = trunk_n,
        .k_dim = trunk_k,
    }));
    var f3d_h4_transposed = f_s16;
    f3d_h4_transposed.set(.m_scales, fakeFacts(&.{ 256, k / 16, 1024 }, .uint8, 2, 0));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4V2_UNPACK_CONTRACT, .metal, &f3d_h4_transposed, .{
        .format = .hint4v2_s16d16,
        .total_rows = rows,
        .k_dim = k,
    }));
    for ([_]HintPromptFormat{ .hint5v2_s16d16, .hint6v2_s16d16 }) |fmt| {
        const f2d_ok = op_contract.Facts(Hint4v2UnpackArg).init(.{
            .w_pack = fakeFacts(&.{ trunk_n, fmt.weightBytesPerRow(trunk_k) }, .uint8, 1, 0),
            .m_scales = fakeFacts(&.{ trunk_n, fmt.msLastDim(trunk_k) }, .uint8, 2, 0),
            .q_out = fakeFacts(&.{ trunk_n, trunk_k }, .int8, 3, 0),
        });
        _ = try validateHint4v2UnpackDimsImpl(&f2d_ok, .{ .format = fmt, .total_rows = trunk_n, .k_dim = trunk_k }, false, UNPACK_CHUNKS16_PER_TG);
        var f2d_bad_ms = f2d_ok;
        f2d_bad_ms.set(.m_scales, fakeFacts(&.{ fmt.msLastDim(trunk_k), trunk_n }, .uint8, 2, 0));
        try std.testing.expectError(error.InvalidShape, validateHint4v2UnpackDimsImpl(&f2d_bad_ms, .{ .format = fmt, .total_rows = trunk_n, .k_dim = trunk_k }, false, UNPACK_CHUNKS16_PER_TG));
    }

    // Rank-2 trunk unpack contract (`HINT_TRUNK_UNPACK_CONTRACT`): accepts all served trunk shapes
    // across HINT4/5/6v2, selects c8 (4x TGs) when c32 < 80 TGs, refuses rank-3 / transposed / hint4l.
    const TrunkShapeCase = struct { n: usize, k: usize, want_small: bool, want_tgs: u32 };
    const trunk_shapes = [_]TrunkShapeCase{
        .{ .n = 12288, .k = 2048, .want_small = false, .want_tgs = 192 }, // in_proj_qkvz
        .{ .n = 9856, .k = 2048, .want_small = false, .want_tgs = 154 }, // joined_qkvi
        .{ .n = 10240, .k = 2048, .want_small = false, .want_tgs = 160 }, // ple.joined_kv
        .{ .n = 2048, .k = 4096, .want_small = true, .want_tgs = 256 }, // out_proj / o_proj (64 -> 256)
        .{ .n = 256, .k = 8192, .want_small = true, .want_tgs = 64 }, // hc.down (16 -> 64)
        .{ .n = 8192, .k = 256, .want_small = true, .want_tgs = 64 }, // hc.up (16 -> 64)
        .{ .n = 1024, .k = 2048, .want_small = true, .want_tgs = 64 }, // shared_gate_up (16 -> 64)
        .{ .n = 2048, .k = 512, .want_small = true, .want_tgs = 32 }, // shared_down (8 -> 32)
        .{ .n = 259, .k = 512, .want_small = true, .want_tgs = 5 }, // odd partial tail (8288 / 2048 = 5)
    };
    for ([_]HintPromptFormat{ .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 }) |fmt| {
        for (trunk_shapes) |sh| {
            const n = sh.n;
            const kd = sh.k;
            try std.testing.expectEqual(sh.want_small, useSmallTrunkUnpack(@intCast(n), @intCast(kd)));
            const picked = try hintTrunkUnpackBundleFor(fmt, @intCast(n), @intCast(kd));
            const exp_b = if (sh.want_small) try hint4v2UnpackC8Bundle(fmt) else try hint4v2UnpackBundle(fmt);
            try std.testing.expectEqualStrings(exp_b.fn_name_z, picked.fn_name_z);
            const f_tr = op_contract.Facts(Hint4v2UnpackArg).init(.{
                .w_pack = fakeFacts(&.{ n, fmt.weightBytesPerRow(@intCast(kd)) }, .uint8, 1, 0),
                .m_scales = fakeFacts(&.{ n, fmt.msLastDim(@intCast(kd)) }, .uint8, 2, 0),
                .q_out = fakeFacts(&.{ n, kd }, .int8, 3, 0),
            });
            const v_tr = try op_contract.validate(&HINT_TRUNK_UNPACK_CONTRACT, .metal, &f_tr, .{
                .format = fmt,
                .total_rows = @intCast(n),
                .k_dim = @intCast(kd),
            });
            try std.testing.expectEqual(sh.want_tgs, v_tr.dims.total_blocks);
        }
        // Rank-3 expert tensors are refused so trunk unpack cannot bypass served_expert_prompt.
        const f_3d = op_contract.Facts(Hint4v2UnpackArg).init(.{
            .w_pack = fakeFacts(&.{ 256, 1024, fmt.weightBytesPerRow(k) }, .uint8, 1, 0),
            .m_scales = fakeFacts(&.{ 256, 1024, fmt.msLastDim(k) }, .uint8, 2, 0),
            .q_out = fakeFacts(&.{ 256, 1024, k }, .int8, 3, 0),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT_TRUNK_UNPACK_CONTRACT, .metal, &f_3d, .{
            .format = fmt,
            .total_rows = rows,
            .k_dim = k,
        }));
        // Transposed `[K/16, N]` (`N != K/16`) refused.
        const f_bad_ms = op_contract.Facts(Hint4v2UnpackArg).init(.{
            .w_pack = fakeFacts(&.{ trunk_n, fmt.weightBytesPerRow(trunk_k) }, .uint8, 1, 0),
            .m_scales = fakeFacts(&.{ fmt.msLastDim(trunk_k), trunk_n }, .uint8, 2, 0),
            .q_out = fakeFacts(&.{ trunk_n, trunk_k }, .int8, 3, 0),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT_TRUNK_UNPACK_CONTRACT, .metal, &f_bad_ms, .{
            .format = fmt,
            .total_rows = trunk_n,
            .k_dim = trunk_k,
        }));
    }
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&HINT_TRUNK_UNPACK_CONTRACT, .metal, &f2d_h4, .{
        .format = .hint4l,
        .total_rows = trunk_n,
        .k_dim = trunk_k,
    }));
}
