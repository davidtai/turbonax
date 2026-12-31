// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for pooled multi-request GDN kernels (PR 1):
//!   1. `encodeDecodeReplayPool`: batched commit (`B = 1..256`, `P = 1..256`, runtime `tl_cap = 1..16`,
//!      `pk`/`pv` in BF16 or F32, linear or branching `path`, in-place safe `state_out == state_in`).
//!   2. `encodeDecode1DispPoolRot{,Fc}` & `prewarmDecode1DispPoolRotFc`: pooled plain decode
//!      (`B = 1..256`, `P = 1..256`, fused `conv1d + SiLU + Q/K norm + gate + recurrence + NormGate +
//!      FWHT-256 -> x_rot` BF16, in-place safe `state_out == state_in` and `conv_out == conv_state`).
//!   3. `encodeDecode1DispPoolQuant{,Fc}` & `prewarmDecode1DispPoolQuantFc`: pooled plain decode
//!      emitting NaN-safe INT8 `xq [m_tot, 4096]` + `xs [16, m_tot]` F32 (`M >= 17` trunk).
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Whenever any input tensor was written
//! earlier in the same compute encoder, the caller MUST issue `enc.memoryBarrierBuffers()` before
//! calling these encoders, and again before any downstream kernel reads their outputs.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const fc_pipeline = @import("fc_pipeline");
const req_table = @import("request_table");
const graphs = @import("graphs.zig");
const pool_graphs = @import("pool_graphs.zig");
const gdn_unified = @import("gdn_unified.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const POOL_TG_THREADS: u32 = 1024; // (32, 32, 1)
pub const SUPPORTED_HK: u32 = graphs.SUPPORTED_HK; // 16
pub const SUPPORTED_HV: u32 = graphs.SUPPORTED_HV; // 32
pub const SUPPORTED_DK: u32 = graphs.SUPPORTED_DK; // 128
pub const SUPPORTED_DV: u32 = graphs.SUPPORTED_DV; // 128
pub const SUPPORTED_CONV_DIM: u32 = graphs.SUPPORTED_CONV_DIM; // 8192
pub const SUPPORTED_CONV_TAPS: u32 = graphs.SUPPORTED_CONV_TAPS; // 4
pub const SUPPORTED_CONV_STATE_ROWS: u32 = graphs.SUPPORTED_CONV_STATE_ROWS; // 3
pub const SUPPORTED_ROW_DIM: u32 = SUPPORTED_HV * SUPPORTED_DV; // 4096
pub const MAX_REQUESTS: u32 = req_table.MAX_REQUESTS; // 256
pub const MAX_TL_CAP: u32 = req_table.MAX_ROWS; // 16
pub const DEFAULT_QUANT_SCALE_FLOOR: f32 = graphs.unified.DEFAULT_QUANT_SCALE_FLOOR;

fn isServedQsStride(qs_stride: u32) bool {
    inline for (gdn_unified.SERVED_QS_STRIDES) |s| if (s == qs_stride) return true;
    return false;
}

fn isValidAbLayout(ab_stride: u32, a_off: u32, b_off: u32) bool {
    if (ab_stride == SUPPORTED_HV and a_off == 0 and b_off == 0) return true;
    if (ab_stride == graphs.SUPPORTED_AB_STRIDE and a_off == graphs.SUPPORTED_A_OFF and b_off == graphs.SUPPORTED_B_OFF) return true;
    return false;
}

fn isSameTensorStorage(a: qs.Tensor, b: qs.Tensor) bool {
    const af = a.facts();
    const bf = b.facts();
    return af.buffer_id == bf.buffer_id and af.byte_offset == bf.byte_offset;
}

fn roArg(comptime rank: op_contract.Rank, comptime dts: op_contract.DTypeSet) op_contract.ArgContract(common.Route) {
    return .{
        .role = .buffer_ro,
        .required = true,
        .rank = rank,
        .dtypes = dts,
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    };
}

fn woArg(comptime rank: op_contract.Rank, comptime dts: op_contract.DTypeSet) op_contract.ArgContract(common.Route) {
    return .{
        .role = .buffer_wo,
        .required = true,
        .rank = rank,
        .dtypes = dts,
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    };
}

const DT_BF16: op_contract.DTypeSet = op_contract.DTypeSet.only(.bfloat16);
const DT_F32: op_contract.DTypeSet = op_contract.DTypeSet.only(.float32);
const DT_I8: op_contract.DTypeSet = op_contract.DTypeSet.only(.int8);
const DT_I32: op_contract.DTypeSet = op_contract.DTypeSet.only(.int32);
const DT_U32: op_contract.DTypeSet = op_contract.DTypeSet.only(.uint32);
const DT_BF16_OR_F32: op_contract.DTypeSet = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32 });

pub fn decodeReplayPoolBf16Bundle() qs.KernelBundle {
    return .{
        .fn_name_z = fusion_gen.gdn_decode_replay_pool_bf16_metal_fn,
        .msl_source = fusion_gen.gdn_decode_replay_pool_bf16_metal_msl,
        .math_mode = fusion_gen.gdn_decode_replay_pool_bf16_metal_math_mode,
    };
}

pub fn decodeReplayPoolF32Bundle() qs.KernelBundle {
    return .{
        .fn_name_z = fusion_gen.gdn_decode_replay_pool_f32_bf16_metal_fn,
        .msl_source = fusion_gen.gdn_decode_replay_pool_f32_bf16_metal_msl,
        .math_mode = fusion_gen.gdn_decode_replay_pool_f32_bf16_metal_math_mode,
    };
}

pub fn decode1DispPoolRotBundle() qs.KernelBundle {
    return .{
        .fn_name_z = fusion_gen.gdn_decode_1disp_tl1_pool_fwht256_rot_bf16_metal_fn,
        .msl_source = fusion_gen.gdn_decode_1disp_tl1_pool_fwht256_rot_bf16_metal_msl,
        .math_mode = fusion_gen.gdn_decode_1disp_tl1_pool_fwht256_rot_bf16_metal_math_mode,
    };
}

pub fn decode1DispPoolQuantBundle() qs.KernelBundle {
    return .{
        .fn_name_z = fusion_gen.gdn_decode_1disp_tl1_pool_fwht256_quant_bf16_metal_fn,
        .msl_source = fusion_gen.gdn_decode_1disp_tl1_pool_fwht256_quant_bf16_metal_msl,
        .math_mode = fusion_gen.gdn_decode_1disp_tl1_pool_fwht256_quant_bf16_metal_math_mode,
    };
}

/// All 4 served pooled GDN PR 1 bundles for AOT `.metallib` capture and startup prewarm.
pub fn allServedPoolBundles() []const qs.KernelBundle {
    const S = struct {
        const list = [_]qs.KernelBundle{
            decodeReplayPoolBf16Bundle(),
            decodeReplayPoolF32Bundle(),
            decode1DispPoolRotBundle(),
            decode1DispPoolQuantBundle(),
        };
    };
    return &S.list;
}

// ============================================================================
// 1. Pooled Batched Commit (`GdnDecodeReplayCore` + `RequestTable`)
// ============================================================================

pub const DecodeReplayPoolSpec = struct {
    /// Pooled SSM state `[P, HV, DV, DK]`, BF16, row-contiguous (`1 <= P <= 256`).
    state_in: qs.Tensor,
    /// Per-place prework keys `[P, tl_cap, HK, DK]`, BF16 or F32, row-contiguous (`1 <= tl_cap <= 16`).
    pk: qs.Tensor,
    /// Per-place prework values `[P, tl_cap, HV, DV]`, same dtype as `pk`, row-contiguous.
    pv: qs.Tensor,
    /// Per-place prework (g, beta) pairs `[P, tl_cap, HV, 2]`, F32, row-contiguous.
    pg: qs.Tensor,
    /// Per-place conv capture `[P, 3 + tl_cap, C]`, BF16, row-contiguous.
    conv_in: qs.Tensor,
    /// Device request table `[>= requests.len, 4]` U32, host-visible; written by the encoder
    /// from validated `requests` after contract checks pass.
    req_table: qs.Tensor,
    /// Accepted row counts `[>= requests.len]` I32 (`<= 0` commits nothing; clamped to `min(rows, tl_cap)`).
    acc_lens: qs.Tensor,
    /// Accepted token path indices `[>= m_tot]` I32 (`path[row0 + j]` in `0..rows-1`).
    path: qs.Tensor,
    /// Output pooled SSM state `[P, HV, DV, DK]`, BF16 (may alias `state_in` in-place).
    state_out: qs.Tensor,
    /// Output pooled conv state `[P, 3, C]`, BF16, row-contiguous, non-aliasing.
    conv_out: qs.Tensor,
    /// Checked host mirror of `req_table[0..requests.len]` validated fail-closed before launch.
    requests: []const req_table.Request,
    /// When true, all accepted paths are linear (`0, 1, ..., acc-1`, e.g. DFlash2 / MTP linear
    /// drafts): skips dependent device `path[]` reads in both conv copy and state replay.
    /// Caller promise the kernel cannot check: passing a branching tree with `linear_path = true`
    /// silently commits the wrong rows. Set only from the single round planner that knows chain
    /// vs tree (DFlash2 tree rounds are NOT linear), never as a default at a call site.
    linear_path: bool = false,
};

pub const DecodeReplayPoolArg = enum(u8) {
    state_in,
    pk,
    pv,
    pg,
    conv_in,
    req_table,
    acc_lens,
    path,
    state_out,
    conv_out,
};

pub const DecodeReplayPoolConfig = struct {
    requests: []const req_table.Request,
};

pub const DecodeReplayPoolDims = struct {
    batch: u32,
    places: u32,
    tl_cap: u32,
    m_tot: u32,
    pk_is_bf16: bool,
};

fn validateDecodeReplayPoolDims(
    facts: *const op_contract.Facts(DecodeReplayPoolArg),
    cfg: DecodeReplayPoolConfig,
) op_contract.Error!op_contract.Need(DecodeReplayPoolArg, DecodeReplayPoolDims) {
    const si = facts.get(.state_in) orelse return error.InvalidShape;
    const pk = facts.get(.pk) orelse return error.InvalidShape;
    const pv = facts.get(.pv) orelse return error.InvalidShape;
    const pg = facts.get(.pg) orelse return error.InvalidShape;
    const ci = facts.get(.conv_in) orelse return error.InvalidShape;
    const rt = facts.get(.req_table) orelse return error.InvalidShape;
    const al = facts.get(.acc_lens) orelse return error.InvalidShape;
    const pa = facts.get(.path) orelse return error.InvalidShape;
    const so = facts.get(.state_out) orelse return error.InvalidShape;
    const co = facts.get(.conv_out) orelse return error.InvalidShape;

    const places = try op_contract.checkedPosDimU32(si.shape[0]);
    if (places > MAX_REQUESTS) return error.InvalidShape;
    if (si.shape[1] != SUPPORTED_HV or si.shape[2] != SUPPORTED_DV or si.shape[3] != SUPPORTED_DK) return error.InvalidShape;
    if (so.shape[0] != si.shape[0] or so.shape[1] != SUPPORTED_HV or so.shape[2] != SUPPORTED_DV or so.shape[3] != SUPPORTED_DK) return error.InvalidShape;

    const tl_cap = try op_contract.checkedPosDimU32(pk.shape[1]);
    if (tl_cap > MAX_TL_CAP) return error.InvalidShape;
    if (pk.shape[0] != si.shape[0] or pk.shape[2] != SUPPORTED_HK or pk.shape[3] != SUPPORTED_DK) return error.InvalidShape;
    if (pv.shape[0] != si.shape[0] or pv.shape[1] != pk.shape[1] or pv.shape[2] != SUPPORTED_HV or pv.shape[3] != SUPPORTED_DV) return error.InvalidShape;
    if (pg.shape[0] != si.shape[0] or pg.shape[1] != pk.shape[1] or pg.shape[2] != SUPPORTED_HV or pg.shape[3] != 2) return error.InvalidShape;
    if (pk.dtype != pv.dtype) return error.InvalidDType;

    if (ci.shape[0] != si.shape[0] or ci.shape[1] != @as(i32, @intCast(tl_cap + SUPPORTED_CONV_STATE_ROWS)) or ci.shape[2] != SUPPORTED_CONV_DIM) return error.InvalidShape;
    if (co.shape[0] != si.shape[0] or co.shape[1] != SUPPORTED_CONV_STATE_ROWS or co.shape[2] != SUPPORTED_CONV_DIM) return error.InvalidShape;

    const m_tot = try op_contract.checkedPosDimU32(pa.shape[0]);
    try req_table.check(cfg.requests, .{ .m_tot = m_tot, .places = places, .cap = std.math.maxInt(u32) });
    for (cfg.requests) |r| {
        if (r.rows > tl_cap) return error.InvalidShape;
    }

    const batch: u32 = @intCast(cfg.requests.len);
    const rt_rows = try op_contract.checkedPosDimU32(rt.shape[0]);
    if (rt_rows < batch or rt.shape[1] != @as(i32, @intCast(req_table.WORDS))) return error.InvalidShape;
    const al_len = try op_contract.checkedPosDimU32(al.shape[0]);
    if (al_len < batch) return error.InvalidShape;

    const pk_align: usize = if (pk.dtype == .bfloat16) 8 else 16;
    if (!op_contract.isByteOffsetAligned(si, 8) or
        !op_contract.isByteOffsetAligned(so, 8) or
        !op_contract.isByteOffsetAligned(pk, pk_align) or
        !op_contract.isByteOffsetAligned(pv, pk_align) or
        !op_contract.isByteOffsetAligned(pg, 8) or
        !op_contract.isByteOffsetAligned(ci, 8) or
        !op_contract.isByteOffsetAligned(co, 8) or
        !op_contract.isByteOffsetAligned(rt, 16) or
        !op_contract.isByteOffsetAligned(al, 4) or
        !op_contract.isByteOffsetAligned(pa, 4))
    {
        return error.InvalidShape;
    }

    const st_elems = try op_contract.checkedMulU64(places, @as(u64, SUPPORTED_HV) * SUPPORTED_DV * SUPPORTED_DK);
    const pt_slots = try op_contract.checkedMulU64(places, tl_cap);
    return .{
        .dims = .{
            .batch = batch,
            .places = places,
            .tl_cap = tl_cap,
            .m_tot = m_tot,
            .pk_is_bf16 = pk.dtype == .bfloat16,
        },
        .elems = .init(.{
            .state_in = st_elems,
            .pk = try op_contract.checkedMulU64(pt_slots, @as(u64, SUPPORTED_HK) * SUPPORTED_DK),
            .pv = try op_contract.checkedMulU64(pt_slots, @as(u64, SUPPORTED_HV) * SUPPORTED_DV),
            .pg = try op_contract.checkedMulU64(pt_slots, @as(u64, SUPPORTED_HV) * 2),
            .conv_in = try op_contract.checkedMulU64(
                try op_contract.checkedMulU64(places, tl_cap + SUPPORTED_CONV_STATE_ROWS),
                SUPPORTED_CONV_DIM,
            ),
            .req_table = try op_contract.checkedMulU64(rt_rows, req_table.WORDS),
            .acc_lens = al_len,
            .path = m_tot,
            .state_out = st_elems,
            .conv_out = try op_contract.checkedMulU64(places, @as(u64, SUPPORTED_CONV_STATE_ROWS) * SUPPORTED_CONV_DIM),
        }),
    };
}

pub const DECODE_REPLAY_POOL_CONTRACT: op_contract.OpContract(
    DecodeReplayPoolArg,
    common.Route,
    DecodeReplayPoolConfig,
    DecodeReplayPoolDims,
) = .{
    .args = .init(.{
        .state_in = roArg(op_contract.Rank.exact(4), DT_BF16),
        .pk = roArg(op_contract.Rank.exact(4), DT_BF16_OR_F32),
        .pv = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = DT_BF16_OR_F32,
            .dtype_as = @backingInt(DecodeReplayPoolArg.pk),
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .pg = roArg(op_contract.Rank.exact(4), DT_F32),
        .conv_in = roArg(op_contract.Rank.exact(3), DT_BF16),
        .req_table = roArg(op_contract.Rank.exact(2), DT_U32),
        .acc_lens = roArg(op_contract.Rank.exact(1), DT_I32),
        .path = roArg(op_contract.Rank.exact(1), DT_I32),
        .state_out = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = DT_BF16,
            .dtype_as = @backingInt(DecodeReplayPoolArg.state_in),
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = @backingInt(DecodeReplayPoolArg.state_in),
        },
        .conv_out = woArg(op_contract.Rank.exact(3), DT_BF16),
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.gdn_decode_replay_pool_bf16_metal_fn,
            fusion_gen.gdn_decode_replay_pool_f32_bf16_metal_fn,
        },
    }),
    .dims = validateDecodeReplayPoolDims,
};

pub fn encodeDecodeReplayPool(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: DecodeReplayPoolSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(DecodeReplayPoolArg) = .init(.{
        .state_in = spec.state_in.facts(),
        .pk = spec.pk.facts(),
        .pv = spec.pv.facts(),
        .pg = spec.pg.facts(),
        .conv_in = spec.conv_in.facts(),
        .req_table = spec.req_table.facts(),
        .acc_lens = spec.acc_lens.facts(),
        .path = spec.path.facts(),
        .state_out = spec.state_out.facts(),
        .conv_out = spec.conv_out.facts(),
    });
    const v = try op_contract.validate(&DECODE_REPLAY_POOL_CONTRACT, .metal, &facts, .{ .requests = spec.requests });
    const bundle = if (v.dims.pk_is_bf16) decodeReplayPoolBf16Bundle() else decodeReplayPoolF32Bundle();
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = 0,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < POOL_TG_THREADS) return error.OccupancyFloorFailed;

    const root = pool_graphs.graph_gdn_decode_replay_pool_bf16.single;
    var flags: u32 = 0;
    if (isSameTensorStorage(spec.state_out, spec.state_in)) flags |= pool_graphs.REPLAY_FLAG_INPLACE_STATE;
    if (spec.linear_path) flags |= pool_graphs.REPLAY_FLAG_LINEAR_PATH;
    const p: pool_graphs.DecodeReplayPoolParams = .{
        .tl_cap = v.dims.tl_cap,
        .flags = flags,
    };
    const grid: [3]u32 = .{ 1, SUPPORTED_HV / 2, v.dims.batch };
    const tg: [3]u32 = .{ SIMD_WIDTH, 32, 1 };

    try req_table.write(spec.req_table, spec.requests);
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.state_in, comptime common.bufSlot(root, "state_in"));
    try enc.setTensorReadOnly(spec.pk, comptime common.bufSlot(root, "pk"));
    try enc.setTensorReadOnly(spec.pv, comptime common.bufSlot(root, "pv"));
    try enc.setTensorReadOnly(spec.pg, comptime common.bufSlot(root, "pg"));
    try enc.setTensorReadOnly(spec.conv_in, comptime common.bufSlot(root, "conv_in"));
    try enc.setTensorReadOnly(spec.req_table, comptime common.bufSlot(root, "req_table"));
    try enc.setTensorReadOnly(spec.acc_lens, comptime common.bufSlot(root, "acc_lens"));
    try enc.setTensorReadOnly(spec.path, comptime common.bufSlot(root, "path"));
    try enc.setTensor(spec.state_out, comptime common.bufSlot(root, "state_out"));
    try enc.setTensor(spec.conv_out, comptime common.bufSlot(root, "conv_out"));
    try enc.setValue(pool_graphs.DecodeReplayPoolParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = common.graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

// ============================================================================
// 2. Pooled Batched Plain Decode (`GdnDecode1DispCore` + `RequestTable`, Rot BF16)
// ============================================================================

pub const Decode1DispPoolRotSpec = struct {
    /// Packed QKV (or joined QKVZ) `[m_tot, qs_stride]`, BF16, row-contiguous.
    qkv: qs.Tensor,
    /// Packed precomputed A `[m_tot, ab_stride]`, BF16.
    a_in: qs.Tensor,
    /// Packed precomputed B `[m_tot, ab_stride]`, BF16 (may alias `a_in`).
    b_in: qs.Tensor,
    /// Pooled conv state `[P, 3, 8192]`, BF16, row-contiguous (`1 <= P <= 256`).
    conv_state: qs.Tensor,
    /// Pooled SSM state `[P, 32, 128, 128]`, BF16, row-contiguous.
    state_in: qs.Tensor,
    /// Depthwise conv weights `[8192, 4]`, BF16.
    conv_w: qs.Tensor,
    /// Decay log scale `[32]`, BF16.
    a_log: qs.Tensor,
    /// Softplus bias `[32]`, BF16.
    dt_bias: qs.Tensor,
    /// Q RMSNorm scale `[1]` or `[]`, BF16.
    q_scale: qs.Tensor,
    /// K RMSNorm scale `[1]` or `[]`, BF16.
    k_scale: qs.Tensor,
    /// Packed gate buffer `[m_tot, z_stride]` or `[m_tot, 32, 128]`, BF16 (may alias `qkv`).
    z_buf: qs.Tensor,
    /// Per-head RMSNorm weights `[128]`, BF16.
    norm_w: qs.Tensor,
    /// Device request table `[>= requests.len, 4]` U32.
    req_table: qs.Tensor,
    /// Packed output rotated activation `[m_tot, 4096]`, BF16, 16B aligned, non-aliasing.
    x_rot: qs.Tensor,
    /// Output pooled conv state `[P, 3, 8192]`, BF16 (may alias `conv_state` in-place).
    conv_out: qs.Tensor,
    /// Output pooled SSM state `[P, 32, 128, 128]`, BF16 (may alias `state_in` in-place).
    state_out: qs.Tensor,
    /// Checked host mirror of `req_table[0..requests.len]`; every request MUST have `rows == 1`.
    requests: []const req_table.Request,
    a_off: u32 = 0,
    b_off: u32 = 0,
    z_off: u32 = 0,
    eps: f32 = 1e-6,
};

pub const Decode1DispPoolRotArg = enum(u8) {
    qkv,
    a_in,
    b_in,
    conv_state,
    state_in,
    conv_w,
    a_log,
    dt_bias,
    q_scale,
    k_scale,
    z_buf,
    norm_w,
    req_table,
    x_rot,
    conv_out,
    state_out,
};

pub const Decode1DispPoolRotConfig = struct {
    requests: []const req_table.Request,
    a_off: u32 = 0,
    b_off: u32 = 0,
    z_off: u32 = 0,
    eps: f32 = 1e-6,
};

pub const Decode1DispPoolRotDims = struct {
    batch: u32,
    places: u32,
    m_tot: u32,
    qs_stride: u32,
    ab_stride: u32,
    a_off: u32,
    b_off: u32,
    z_off: u32,
    z_stride: u32,
    eps_bits: u32,
};

fn validatePlainDecodeCommon(
    qkv: op_contract.ArgFacts,
    ai: op_contract.ArgFacts,
    bi: op_contract.ArgFacts,
    cs: op_contract.ArgFacts,
    si: op_contract.ArgFacts,
    cw: op_contract.ArgFacts,
    al: op_contract.ArgFacts,
    dtb: op_contract.ArgFacts,
    qsc: op_contract.ArgFacts,
    ksc: op_contract.ArgFacts,
    zb: op_contract.ArgFacts,
    nw: op_contract.ArgFacts,
    rt: op_contract.ArgFacts,
    co: op_contract.ArgFacts,
    so: op_contract.ArgFacts,
    requests: []const req_table.Request,
    a_off: u32,
    b_off: u32,
    z_off: u32,
    eps: f32,
) op_contract.Error!struct {
    dims: Decode1DispPoolRotDims,
    rt_rows: u32,
} {
    if (!std.math.isFinite(eps) or eps < 0.0) return error.InvalidShape;

    const places = try op_contract.checkedPosDimU32(si.shape[0]);
    if (places > MAX_REQUESTS) return error.InvalidShape;
    if (si.shape[1] != SUPPORTED_HV or si.shape[2] != SUPPORTED_DV or si.shape[3] != SUPPORTED_DK) return error.InvalidShape;
    if (so.shape[0] != si.shape[0] or so.shape[1] != SUPPORTED_HV or so.shape[2] != SUPPORTED_DV or so.shape[3] != SUPPORTED_DK) return error.InvalidShape;
    if (cs.shape[0] != si.shape[0] or cs.shape[1] != SUPPORTED_CONV_STATE_ROWS or cs.shape[2] != SUPPORTED_CONV_DIM) return error.InvalidShape;
    if (co.shape[0] != si.shape[0] or co.shape[1] != SUPPORTED_CONV_STATE_ROWS or co.shape[2] != SUPPORTED_CONV_DIM) return error.InvalidShape;

    const m_tot = try op_contract.checkedPosDimU32(qkv.shape[0]);
    const qs_stride = try op_contract.checkedPosDimU32(qkv.shape[1]);
    if (!isServedQsStride(qs_stride)) return error.InvalidShape;

    if (ai.shape[0] != qkv.shape[0] or bi.shape[0] != qkv.shape[0] or ai.shape[1] != bi.shape[1]) return error.InvalidShape;
    const ab_stride = try op_contract.checkedPosDimU32(ai.shape[1]);
    if (!isValidAbLayout(ab_stride, a_off, b_off)) return error.InvalidShape;

    if (cw.shape[0] != SUPPORTED_CONV_DIM or cw.shape[1] != SUPPORTED_CONV_TAPS) return error.InvalidShape;
    if (al.shape[0] != SUPPORTED_HV or dtb.shape[0] != SUPPORTED_HV) return error.InvalidShape;
    if (qsc.ndim == 1 and qsc.shape[0] != 1) return error.InvalidShape;
    if (ksc.ndim == 1 and ksc.shape[0] != 1) return error.InvalidShape;
    if (nw.shape[0] != SUPPORTED_DV) return error.InvalidShape;

    var z_stride: u32 = 0;
    if (zb.ndim == 2) {
        if (zb.shape[0] != qkv.shape[0]) return error.InvalidShape;
        z_stride = try op_contract.checkedPosDimU32(zb.shape[1]);
    } else if (zb.ndim == 3) {
        if (zb.shape[0] != qkv.shape[0] or zb.shape[1] != SUPPORTED_HV or zb.shape[2] != SUPPORTED_DV) return error.InvalidShape;
        z_stride = SUPPORTED_ROW_DIM;
    } else return error.InvalidShape;

    if ((z_off & 3) != 0 or (z_stride & 3) != 0) return error.InvalidShape;
    if (@as(u64, z_stride) < @as(u64, z_off) + @as(u64, SUPPORTED_ROW_DIM)) return error.InvalidShape;

    try req_table.check(requests, .{ .m_tot = m_tot, .places = places, .cap = std.math.maxInt(u32) });
    for (requests) |r| {
        if (r.rows != 1) return error.InvalidShape;
    }

    const batch: u32 = @intCast(requests.len);
    const rt_rows = try op_contract.checkedPosDimU32(rt.shape[0]);
    if (rt_rows < batch or rt.shape[1] != @as(i32, @intCast(req_table.WORDS))) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(qkv, 8) or
        !op_contract.isByteOffsetAligned(cs, 8) or
        !op_contract.isByteOffsetAligned(si, 8) or
        !op_contract.isByteOffsetAligned(cw, 8) or
        !op_contract.isByteOffsetAligned(zb, 8) or
        !op_contract.isByteOffsetAligned(nw, 8) or
        !op_contract.isByteOffsetAligned(rt, 16) or
        !op_contract.isByteOffsetAligned(co, 8) or
        !op_contract.isByteOffsetAligned(so, 8) or
        !op_contract.isByteOffsetAligned(ai, 2) or
        !op_contract.isByteOffsetAligned(bi, 2) or
        !op_contract.isByteOffsetAligned(al, 2) or
        !op_contract.isByteOffsetAligned(dtb, 2) or
        !op_contract.isByteOffsetAligned(qsc, 2) or
        !op_contract.isByteOffsetAligned(ksc, 2))
    {
        return error.InvalidShape;
    }

    return .{
        .dims = .{
            .batch = batch,
            .places = places,
            .m_tot = m_tot,
            .qs_stride = qs_stride,
            .ab_stride = ab_stride,
            .a_off = a_off,
            .b_off = b_off,
            .z_off = z_off,
            .z_stride = z_stride,
            .eps_bits = @bitCast(eps),
        },
        .rt_rows = rt_rows,
    };
}

fn validateDecode1DispPoolRotDims(
    facts: *const op_contract.Facts(Decode1DispPoolRotArg),
    cfg: Decode1DispPoolRotConfig,
) op_contract.Error!op_contract.Need(Decode1DispPoolRotArg, Decode1DispPoolRotDims) {
    const qkv = facts.get(.qkv) orelse return error.InvalidShape;
    const ai = facts.get(.a_in) orelse return error.InvalidShape;
    const bi = facts.get(.b_in) orelse return error.InvalidShape;
    const cs = facts.get(.conv_state) orelse return error.InvalidShape;
    const si = facts.get(.state_in) orelse return error.InvalidShape;
    const cw = facts.get(.conv_w) orelse return error.InvalidShape;
    const al = facts.get(.a_log) orelse return error.InvalidShape;
    const dtb = facts.get(.dt_bias) orelse return error.InvalidShape;
    const qsc = facts.get(.q_scale) orelse return error.InvalidShape;
    const ksc = facts.get(.k_scale) orelse return error.InvalidShape;
    const zb = facts.get(.z_buf) orelse return error.InvalidShape;
    const nw = facts.get(.norm_w) orelse return error.InvalidShape;
    const rt = facts.get(.req_table) orelse return error.InvalidShape;
    const xr = facts.get(.x_rot) orelse return error.InvalidShape;
    const co = facts.get(.conv_out) orelse return error.InvalidShape;
    const so = facts.get(.state_out) orelse return error.InvalidShape;

    const c_res = try validatePlainDecodeCommon(
        qkv,
        ai,
        bi,
        cs,
        si,
        cw,
        al,
        dtb,
        qsc,
        ksc,
        zb,
        nw,
        rt,
        co,
        so,
        cfg.requests,
        cfg.a_off,
        cfg.b_off,
        cfg.z_off,
        cfg.eps,
    );
    const d = c_res.dims;
    if (xr.shape[0] != @as(i32, @intCast(d.m_tot)) or xr.shape[1] != @as(i32, @intCast(SUPPORTED_ROW_DIM))) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(xr, 16)) return error.InvalidShape;

    const st_elems = try op_contract.checkedMulU64(d.places, @as(u64, SUPPORTED_HV) * SUPPORTED_DV * SUPPORTED_DK);
    const conv_elems = try op_contract.checkedMulU64(d.places, @as(u64, SUPPORTED_CONV_STATE_ROWS) * SUPPORTED_CONV_DIM);
    return .{
        .dims = d,
        .elems = .init(.{
            .qkv = try op_contract.checkedMulU64(d.m_tot, d.qs_stride),
            .a_in = try op_contract.checkedMulU64(d.m_tot, d.ab_stride),
            .b_in = try op_contract.checkedMulU64(d.m_tot, d.ab_stride),
            .conv_state = conv_elems,
            .state_in = st_elems,
            .conv_w = @as(u64, SUPPORTED_CONV_DIM) * SUPPORTED_CONV_TAPS,
            .a_log = SUPPORTED_HV,
            .dt_bias = SUPPORTED_HV,
            .q_scale = 1,
            .k_scale = 1,
            .z_buf = try op_contract.checkedMulU64(d.m_tot, d.z_stride),
            .norm_w = SUPPORTED_DV,
            .req_table = try op_contract.checkedMulU64(c_res.rt_rows, req_table.WORDS),
            .x_rot = try op_contract.checkedMulU64(d.m_tot, SUPPORTED_ROW_DIM),
            .conv_out = conv_elems,
            .state_out = st_elems,
        }),
    };
}

pub const DECODE_1DISP_POOL_ROT_CONTRACT: op_contract.OpContract(
    Decode1DispPoolRotArg,
    common.Route,
    Decode1DispPoolRotConfig,
    Decode1DispPoolRotDims,
) = .{
    .args = .init(.{
        .qkv = roArg(op_contract.Rank.exact(2), DT_BF16),
        .a_in = roArg(op_contract.Rank.exact(2), DT_BF16),
        .b_in = roArg(op_contract.Rank.exact(2), DT_BF16),
        .conv_state = roArg(op_contract.Rank.exact(3), DT_BF16),
        .state_in = roArg(op_contract.Rank.exact(4), DT_BF16),
        .conv_w = roArg(op_contract.Rank.exact(2), DT_BF16),
        .a_log = roArg(op_contract.Rank.exact(1), DT_BF16),
        .dt_bias = roArg(op_contract.Rank.exact(1), DT_BF16),
        .q_scale = roArg(op_contract.Rank.range(0, 1), DT_BF16),
        .k_scale = roArg(op_contract.Rank.range(0, 1), DT_BF16),
        .z_buf = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .norm_w = roArg(op_contract.Rank.exact(1), DT_BF16),
        .req_table = roArg(op_contract.Rank.exact(2), DT_U32),
        .x_rot = woArg(op_contract.Rank.exact(2), DT_BF16),
        .conv_out = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.exact(3),
            .dtypes = DT_BF16,
            .dtype_as = @backingInt(Decode1DispPoolRotArg.conv_state),
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = @backingInt(Decode1DispPoolRotArg.conv_state),
        },
        .state_out = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = DT_BF16,
            .dtype_as = @backingInt(Decode1DispPoolRotArg.state_in),
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = @backingInt(Decode1DispPoolRotArg.state_in),
        },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.gdn_decode_1disp_tl1_pool_fwht256_rot_bf16_metal_fn} }),
    .dims = validateDecode1DispPoolRotDims,
};

pub const Decode1DispPoolRotFcKey = gdn_unified.Decode1DispTl1FcKey;

pub fn buildDecode1DispPoolRotFnConstants(key: Decode1DispPoolRotFcKey) qs.Error!qs.FnConstants {
    const root = pool_graphs.graph_gdn_decode_1disp_tl1_pool_fwht256_rot_bf16.single;
    var fc: qs.FnConstants = .none;
    try fusion.params.putFnConst(root, "qs_stride", &fc, key.qs_stride);
    try fusion.params.putFnConst(root, "ab_stride", &fc, key.ab_stride);
    try fusion.params.putFnConst(root, "a_off", &fc, key.a_off);
    try fusion.params.putFnConst(root, "b_off", &fc, key.b_off);
    try fusion.params.putFnConst(root, "z_off", &fc, key.z_off);
    try fusion.params.putFnConst(root, "z_stride", &fc, key.z_stride);
    try fusion.params.putFnConst(root, "eps_bits", &fc, key.eps_bits);
    return fc;
}

pub fn prewarmDecode1DispPoolRotFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    key: Decode1DispPoolRotFcKey,
) common.DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (!isServedQsStride(key.qs_stride)) return error.InvalidShape;
    if (!isValidAbLayout(key.ab_stride, key.a_off, key.b_off)) return error.InvalidShape;
    if ((key.z_off & 3) != 0 or (key.z_stride & 3) != 0) return error.InvalidShape;
    if (@as(u64, key.z_stride) < @as(u64, key.z_off) + @as(u64, SUPPORTED_ROW_DIM)) return error.InvalidShape;
    const eps: f32 = @bitCast(key.eps_bits);
    if (!std.math.isFinite(eps) or eps < 0.0) return error.InvalidShape;
    const fc = try buildDecode1DispPoolRotFnConstants(key);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, decode1DispPoolRotBundle(), &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < POOL_TG_THREADS) return error.OccupancyFloorFailed;
    return pso;
}

fn decode1DispPoolRotFacts(spec: Decode1DispPoolRotSpec) op_contract.Facts(Decode1DispPoolRotArg) {
    return .init(.{
        .qkv = spec.qkv.facts(),
        .a_in = spec.a_in.facts(),
        .b_in = spec.b_in.facts(),
        .conv_state = spec.conv_state.facts(),
        .state_in = spec.state_in.facts(),
        .conv_w = spec.conv_w.facts(),
        .a_log = spec.a_log.facts(),
        .dt_bias = spec.dt_bias.facts(),
        .q_scale = spec.q_scale.facts(),
        .k_scale = spec.k_scale.facts(),
        .z_buf = spec.z_buf.facts(),
        .norm_w = spec.norm_w.facts(),
        .req_table = spec.req_table.facts(),
        .x_rot = spec.x_rot.facts(),
        .conv_out = spec.conv_out.facts(),
        .state_out = spec.state_out.facts(),
    });
}

fn dispatchDecode1DispPoolRot(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    expected_fc: *const qs.FnConstants,
    v: op_contract.Validated(common.Route, Decode1DispPoolRotDims),
    spec: Decode1DispPoolRotSpec,
) common.DispatchError!common.DispatchResult {
    const bundle = decode1DispPoolRotBundle();
    const root = pool_graphs.graph_gdn_decode_1disp_tl1_pool_fwht256_rot_bf16.single;
    try req_table.write(spec.req_table, spec.requests);
    try fc_pipeline.bindChecked(enc, v.ticket(), bundle, pso, expected_fc, POOL_TG_THREADS);
    const p: pool_graphs.Decode1DispPoolRotParams = .{
        .qs_stride = v.dims.qs_stride,
        .ab_stride = v.dims.ab_stride,
        .a_off = v.dims.a_off,
        .b_off = v.dims.b_off,
        .z_off = v.dims.z_off,
        .z_stride = v.dims.z_stride,
        .eps_bits = v.dims.eps_bits,
    };
    const grid: [3]u32 = .{ 1, SUPPORTED_HV / 2, v.dims.batch };
    const tg: [3]u32 = .{ SIMD_WIDTH, 32, 1 };

    try enc.setTensorReadOnly(spec.qkv, comptime common.bufSlot(root, "qkv"));
    try enc.setTensorReadOnly(spec.a_in, comptime common.bufSlot(root, "a_in"));
    try enc.setTensorReadOnly(spec.b_in, comptime common.bufSlot(root, "b_in"));
    try enc.setTensorReadOnly(spec.conv_state, comptime common.bufSlot(root, "conv_state"));
    try enc.setTensorReadOnly(spec.state_in, comptime common.bufSlot(root, "state_in"));
    try enc.setTensorReadOnly(spec.conv_w, comptime common.bufSlot(root, "conv_w"));
    try enc.setTensorReadOnly(spec.a_log, comptime common.bufSlot(root, "a_log"));
    try enc.setTensorReadOnly(spec.dt_bias, comptime common.bufSlot(root, "dt_bias"));
    try enc.setTensorReadOnly(spec.q_scale, comptime common.bufSlot(root, "q_scale"));
    try enc.setTensorReadOnly(spec.k_scale, comptime common.bufSlot(root, "k_scale"));
    try enc.setTensorReadOnly(spec.z_buf, comptime common.bufSlot(root, "z_buf"));
    try enc.setTensorReadOnly(spec.norm_w, comptime common.bufSlot(root, "norm_w"));
    try enc.setTensorReadOnly(spec.req_table, comptime common.bufSlot(root, "req_table"));
    try enc.setTensor(spec.x_rot, comptime common.bufSlot(root, "x_rot"));
    try enc.setTensor(spec.conv_out, comptime common.bufSlot(root, "conv_out"));
    try enc.setTensor(spec.state_out, comptime common.bufSlot(root, "state_out"));
    try enc.setValue(pool_graphs.Decode1DispPoolRotParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = pool_graphs.DECODE_1DISP_TL1_SMEM_BYTES,
        },
    };
}

pub fn encodeDecode1DispPoolRot(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Decode1DispPoolRotSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts = decode1DispPoolRotFacts(spec);
    const v = try op_contract.validate(&DECODE_1DISP_POOL_ROT_CONTRACT, .metal, &facts, .{
        .requests = spec.requests,
        .a_off = spec.a_off,
        .b_off = spec.b_off,
        .z_off = spec.z_off,
        .eps = spec.eps,
    });
    const pso = try fc_pipeline.compileStaticFc(dev, cache, decode1DispPoolRotBundle(), &qs.FnConstants.none);
    return dispatchDecode1DispPoolRot(enc, pso, &qs.FnConstants.none, v, spec);
}

/// Fail-closed request-path dispatch for prewarmed FC-specialized pooled plain decode (BF16 x_rot).
pub fn encodeDecode1DispPoolRotFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Decode1DispPoolRotSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts = decode1DispPoolRotFacts(spec);
    const v = try op_contract.validate(&DECODE_1DISP_POOL_ROT_CONTRACT, .metal, &facts, .{
        .requests = spec.requests,
        .a_off = spec.a_off,
        .b_off = spec.b_off,
        .z_off = spec.z_off,
        .eps = spec.eps,
    });
    const fc = try buildDecode1DispPoolRotFnConstants(.{
        .qs_stride = v.dims.qs_stride,
        .ab_stride = v.dims.ab_stride,
        .a_off = v.dims.a_off,
        .b_off = v.dims.b_off,
        .z_off = v.dims.z_off,
        .z_stride = v.dims.z_stride,
        .eps_bits = v.dims.eps_bits,
    });
    const pso = try cache.requireBundleFc(dev, decode1DispPoolRotBundle(), &fc);
    return dispatchDecode1DispPoolRot(enc, pso, &fc, v, spec);
}

// ============================================================================
// 3. Pooled Batched Plain Decode (`GdnDecode1DispCore` + `RequestTable`, NaN-safe INT8 Quant)
// ============================================================================

pub const Decode1DispPoolQuantSpec = struct {
    qkv: qs.Tensor,
    a_in: qs.Tensor,
    b_in: qs.Tensor,
    conv_state: qs.Tensor,
    state_in: qs.Tensor,
    conv_w: qs.Tensor,
    a_log: qs.Tensor,
    dt_bias: qs.Tensor,
    q_scale: qs.Tensor,
    k_scale: qs.Tensor,
    z_buf: qs.Tensor,
    norm_w: qs.Tensor,
    req_table: qs.Tensor,
    /// Packed INT8 output `[m_tot, 4096]`, I8, 8B aligned, non-aliasing.
    xq: qs.Tensor,
    /// Block-256 F32 scales `[16, m_tot]`, F32, 4B aligned, non-aliasing.
    xs: qs.Tensor,
    /// Output pooled conv state `[P, 3, 8192]`, BF16 (may alias `conv_state` in-place).
    conv_out: qs.Tensor,
    /// Output pooled SSM state `[P, 32, 128, 128]`, BF16 (may alias `state_in` in-place).
    state_out: qs.Tensor,
    requests: []const req_table.Request,
    a_off: u32 = 0,
    b_off: u32 = 0,
    z_off: u32 = 0,
    eps: f32 = 1e-6,
    floor_s: f32 = DEFAULT_QUANT_SCALE_FLOOR,
};

pub const Decode1DispPoolQuantArg = enum(u8) {
    qkv,
    a_in,
    b_in,
    conv_state,
    state_in,
    conv_w,
    a_log,
    dt_bias,
    q_scale,
    k_scale,
    z_buf,
    norm_w,
    req_table,
    xq,
    xs,
    conv_out,
    state_out,
};

pub const Decode1DispPoolQuantConfig = struct {
    requests: []const req_table.Request,
    a_off: u32 = 0,
    b_off: u32 = 0,
    z_off: u32 = 0,
    eps: f32 = 1e-6,
    floor_s: f32 = DEFAULT_QUANT_SCALE_FLOOR,
};

pub const Decode1DispPoolQuantDims = struct {
    batch: u32,
    places: u32,
    m_tot: u32,
    qs_stride: u32,
    ab_stride: u32,
    a_off: u32,
    b_off: u32,
    z_off: u32,
    z_stride: u32,
    eps_bits: u32,
    floor_s_bits: u32,
};

fn validateDecode1DispPoolQuantDims(
    facts: *const op_contract.Facts(Decode1DispPoolQuantArg),
    cfg: Decode1DispPoolQuantConfig,
) op_contract.Error!op_contract.Need(Decode1DispPoolQuantArg, Decode1DispPoolQuantDims) {
    if (!std.math.isFinite(cfg.floor_s) or cfg.floor_s <= 0.0) return error.InvalidShape;
    const qkv = facts.get(.qkv) orelse return error.InvalidShape;
    const ai = facts.get(.a_in) orelse return error.InvalidShape;
    const bi = facts.get(.b_in) orelse return error.InvalidShape;
    const cs = facts.get(.conv_state) orelse return error.InvalidShape;
    const si = facts.get(.state_in) orelse return error.InvalidShape;
    const cw = facts.get(.conv_w) orelse return error.InvalidShape;
    const al = facts.get(.a_log) orelse return error.InvalidShape;
    const dtb = facts.get(.dt_bias) orelse return error.InvalidShape;
    const qsc = facts.get(.q_scale) orelse return error.InvalidShape;
    const ksc = facts.get(.k_scale) orelse return error.InvalidShape;
    const zb = facts.get(.z_buf) orelse return error.InvalidShape;
    const nw = facts.get(.norm_w) orelse return error.InvalidShape;
    const rt = facts.get(.req_table) orelse return error.InvalidShape;
    const xq = facts.get(.xq) orelse return error.InvalidShape;
    const xs = facts.get(.xs) orelse return error.InvalidShape;
    const co = facts.get(.conv_out) orelse return error.InvalidShape;
    const so = facts.get(.state_out) orelse return error.InvalidShape;

    const c_res = try validatePlainDecodeCommon(
        qkv,
        ai,
        bi,
        cs,
        si,
        cw,
        al,
        dtb,
        qsc,
        ksc,
        zb,
        nw,
        rt,
        co,
        so,
        cfg.requests,
        cfg.a_off,
        cfg.b_off,
        cfg.z_off,
        cfg.eps,
    );
    const d = c_res.dims;
    if (xq.shape[0] != @as(i32, @intCast(d.m_tot)) or xq.shape[1] != @as(i32, @intCast(SUPPORTED_ROW_DIM))) return error.InvalidShape;
    if (xs.shape[0] != @as(i32, @intCast(SUPPORTED_HV / 2)) or xs.shape[1] != @as(i32, @intCast(d.m_tot))) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(xq, 8) or !op_contract.isByteOffsetAligned(xs, 4)) return error.InvalidShape;

    const st_elems = try op_contract.checkedMulU64(d.places, @as(u64, SUPPORTED_HV) * SUPPORTED_DV * SUPPORTED_DK);
    const conv_elems = try op_contract.checkedMulU64(d.places, @as(u64, SUPPORTED_CONV_STATE_ROWS) * SUPPORTED_CONV_DIM);
    return .{
        .dims = .{
            .batch = d.batch,
            .places = d.places,
            .m_tot = d.m_tot,
            .qs_stride = d.qs_stride,
            .ab_stride = d.ab_stride,
            .a_off = d.a_off,
            .b_off = d.b_off,
            .z_off = d.z_off,
            .z_stride = d.z_stride,
            .eps_bits = d.eps_bits,
            .floor_s_bits = @bitCast(cfg.floor_s),
        },
        .elems = .init(.{
            .qkv = try op_contract.checkedMulU64(d.m_tot, d.qs_stride),
            .a_in = try op_contract.checkedMulU64(d.m_tot, d.ab_stride),
            .b_in = try op_contract.checkedMulU64(d.m_tot, d.ab_stride),
            .conv_state = conv_elems,
            .state_in = st_elems,
            .conv_w = @as(u64, SUPPORTED_CONV_DIM) * SUPPORTED_CONV_TAPS,
            .a_log = SUPPORTED_HV,
            .dt_bias = SUPPORTED_HV,
            .q_scale = 1,
            .k_scale = 1,
            .z_buf = try op_contract.checkedMulU64(d.m_tot, d.z_stride),
            .norm_w = SUPPORTED_DV,
            .req_table = try op_contract.checkedMulU64(c_res.rt_rows, req_table.WORDS),
            .xq = try op_contract.checkedMulU64(d.m_tot, SUPPORTED_ROW_DIM),
            .xs = try op_contract.checkedMulU64(SUPPORTED_HV / 2, d.m_tot),
            .conv_out = conv_elems,
            .state_out = st_elems,
        }),
    };
}

pub const DECODE_1DISP_POOL_QUANT_CONTRACT: op_contract.OpContract(
    Decode1DispPoolQuantArg,
    common.Route,
    Decode1DispPoolQuantConfig,
    Decode1DispPoolQuantDims,
) = .{
    .args = .init(.{
        .qkv = roArg(op_contract.Rank.exact(2), DT_BF16),
        .a_in = roArg(op_contract.Rank.exact(2), DT_BF16),
        .b_in = roArg(op_contract.Rank.exact(2), DT_BF16),
        .conv_state = roArg(op_contract.Rank.exact(3), DT_BF16),
        .state_in = roArg(op_contract.Rank.exact(4), DT_BF16),
        .conv_w = roArg(op_contract.Rank.exact(2), DT_BF16),
        .a_log = roArg(op_contract.Rank.exact(1), DT_BF16),
        .dt_bias = roArg(op_contract.Rank.exact(1), DT_BF16),
        .q_scale = roArg(op_contract.Rank.range(0, 1), DT_BF16),
        .k_scale = roArg(op_contract.Rank.range(0, 1), DT_BF16),
        .z_buf = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .norm_w = roArg(op_contract.Rank.exact(1), DT_BF16),
        .req_table = roArg(op_contract.Rank.exact(2), DT_U32),
        .xq = woArg(op_contract.Rank.exact(2), DT_I8),
        .xs = woArg(op_contract.Rank.exact(2), DT_F32),
        .conv_out = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.exact(3),
            .dtypes = DT_BF16,
            .dtype_as = @backingInt(Decode1DispPoolQuantArg.conv_state),
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = @backingInt(Decode1DispPoolQuantArg.conv_state),
        },
        .state_out = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = DT_BF16,
            .dtype_as = @backingInt(Decode1DispPoolQuantArg.state_in),
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = @backingInt(Decode1DispPoolQuantArg.state_in),
        },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.gdn_decode_1disp_tl1_pool_fwht256_quant_bf16_metal_fn} }),
    .dims = validateDecode1DispPoolQuantDims,
};

pub const Decode1DispPoolQuantFcKey = struct {
    qs_stride: u32,
    ab_stride: u32,
    a_off: u32,
    b_off: u32,
    z_off: u32,
    z_stride: u32,
    eps_bits: u32,
    floor_s_bits: u32,
};

pub fn buildDecode1DispPoolQuantFnConstants(key: Decode1DispPoolQuantFcKey) qs.Error!qs.FnConstants {
    const root = pool_graphs.graph_gdn_decode_1disp_tl1_pool_fwht256_quant_bf16.single;
    var fc: qs.FnConstants = .none;
    try fusion.params.putFnConst(root, "qs_stride", &fc, key.qs_stride);
    try fusion.params.putFnConst(root, "ab_stride", &fc, key.ab_stride);
    try fusion.params.putFnConst(root, "a_off", &fc, key.a_off);
    try fusion.params.putFnConst(root, "b_off", &fc, key.b_off);
    try fusion.params.putFnConst(root, "z_off", &fc, key.z_off);
    try fusion.params.putFnConst(root, "z_stride", &fc, key.z_stride);
    try fusion.params.putFnConst(root, "eps_bits", &fc, key.eps_bits);
    try fusion.params.putFnConst(root, "floor_s_bits", &fc, key.floor_s_bits);
    return fc;
}

pub fn prewarmDecode1DispPoolQuantFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    key: Decode1DispPoolQuantFcKey,
) common.DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (!isServedQsStride(key.qs_stride)) return error.InvalidShape;
    if (!isValidAbLayout(key.ab_stride, key.a_off, key.b_off)) return error.InvalidShape;
    if ((key.z_off & 3) != 0 or (key.z_stride & 3) != 0) return error.InvalidShape;
    if (@as(u64, key.z_stride) < @as(u64, key.z_off) + @as(u64, SUPPORTED_ROW_DIM)) return error.InvalidShape;
    const eps: f32 = @bitCast(key.eps_bits);
    if (!std.math.isFinite(eps) or eps < 0.0) return error.InvalidShape;
    const floor_s: f32 = @bitCast(key.floor_s_bits);
    if (!std.math.isFinite(floor_s) or floor_s <= 0.0) return error.InvalidShape;
    const fc = try buildDecode1DispPoolQuantFnConstants(key);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, decode1DispPoolQuantBundle(), &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < POOL_TG_THREADS) return error.OccupancyFloorFailed;
    return pso;
}

fn decode1DispPoolQuantFacts(spec: Decode1DispPoolQuantSpec) op_contract.Facts(Decode1DispPoolQuantArg) {
    return .init(.{
        .qkv = spec.qkv.facts(),
        .a_in = spec.a_in.facts(),
        .b_in = spec.b_in.facts(),
        .conv_state = spec.conv_state.facts(),
        .state_in = spec.state_in.facts(),
        .conv_w = spec.conv_w.facts(),
        .a_log = spec.a_log.facts(),
        .dt_bias = spec.dt_bias.facts(),
        .q_scale = spec.q_scale.facts(),
        .k_scale = spec.k_scale.facts(),
        .z_buf = spec.z_buf.facts(),
        .norm_w = spec.norm_w.facts(),
        .req_table = spec.req_table.facts(),
        .xq = spec.xq.facts(),
        .xs = spec.xs.facts(),
        .conv_out = spec.conv_out.facts(),
        .state_out = spec.state_out.facts(),
    });
}

fn dispatchDecode1DispPoolQuant(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    expected_fc: *const qs.FnConstants,
    v: op_contract.Validated(common.Route, Decode1DispPoolQuantDims),
    spec: Decode1DispPoolQuantSpec,
) common.DispatchError!common.DispatchResult {
    const bundle = decode1DispPoolQuantBundle();
    const root = pool_graphs.graph_gdn_decode_1disp_tl1_pool_fwht256_quant_bf16.single;
    try req_table.write(spec.req_table, spec.requests);
    try fc_pipeline.bindChecked(enc, v.ticket(), bundle, pso, expected_fc, POOL_TG_THREADS);
    const p: pool_graphs.Decode1DispPoolQuantParams = .{
        .m_tot = v.dims.m_tot,
        .qs_stride = v.dims.qs_stride,
        .ab_stride = v.dims.ab_stride,
        .a_off = v.dims.a_off,
        .b_off = v.dims.b_off,
        .z_off = v.dims.z_off,
        .z_stride = v.dims.z_stride,
        .eps_bits = v.dims.eps_bits,
        .floor_s_bits = v.dims.floor_s_bits,
    };
    const grid: [3]u32 = .{ 1, SUPPORTED_HV / 2, v.dims.batch };
    const tg: [3]u32 = .{ SIMD_WIDTH, 32, 1 };

    try enc.setTensorReadOnly(spec.qkv, comptime common.bufSlot(root, "qkv"));
    try enc.setTensorReadOnly(spec.a_in, comptime common.bufSlot(root, "a_in"));
    try enc.setTensorReadOnly(spec.b_in, comptime common.bufSlot(root, "b_in"));
    try enc.setTensorReadOnly(spec.conv_state, comptime common.bufSlot(root, "conv_state"));
    try enc.setTensorReadOnly(spec.state_in, comptime common.bufSlot(root, "state_in"));
    try enc.setTensorReadOnly(spec.conv_w, comptime common.bufSlot(root, "conv_w"));
    try enc.setTensorReadOnly(spec.a_log, comptime common.bufSlot(root, "a_log"));
    try enc.setTensorReadOnly(spec.dt_bias, comptime common.bufSlot(root, "dt_bias"));
    try enc.setTensorReadOnly(spec.q_scale, comptime common.bufSlot(root, "q_scale"));
    try enc.setTensorReadOnly(spec.k_scale, comptime common.bufSlot(root, "k_scale"));
    try enc.setTensorReadOnly(spec.z_buf, comptime common.bufSlot(root, "z_buf"));
    try enc.setTensorReadOnly(spec.norm_w, comptime common.bufSlot(root, "norm_w"));
    try enc.setTensorReadOnly(spec.req_table, comptime common.bufSlot(root, "req_table"));
    try enc.setTensor(spec.xq, comptime common.bufSlot(root, "xq"));
    try enc.setTensor(spec.xs, comptime common.bufSlot(root, "xs"));
    try enc.setTensor(spec.conv_out, comptime common.bufSlot(root, "conv_out"));
    try enc.setTensor(spec.state_out, comptime common.bufSlot(root, "state_out"));
    try enc.setValue(pool_graphs.Decode1DispPoolQuantParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = pool_graphs.DECODE_1DISP_TL1_SMEM_BYTES,
        },
    };
}

pub fn encodeDecode1DispPoolQuant(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Decode1DispPoolQuantSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts = decode1DispPoolQuantFacts(spec);
    const v = try op_contract.validate(&DECODE_1DISP_POOL_QUANT_CONTRACT, .metal, &facts, .{
        .requests = spec.requests,
        .a_off = spec.a_off,
        .b_off = spec.b_off,
        .z_off = spec.z_off,
        .eps = spec.eps,
        .floor_s = spec.floor_s,
    });
    const pso = try fc_pipeline.compileStaticFc(dev, cache, decode1DispPoolQuantBundle(), &qs.FnConstants.none);
    return dispatchDecode1DispPoolQuant(enc, pso, &qs.FnConstants.none, v, spec);
}

/// Fail-closed request-path dispatch for prewarmed FC-specialized pooled plain decode (NaN-safe INT8 xq/xs).
pub fn encodeDecode1DispPoolQuantFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Decode1DispPoolQuantSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts = decode1DispPoolQuantFacts(spec);
    const v = try op_contract.validate(&DECODE_1DISP_POOL_QUANT_CONTRACT, .metal, &facts, .{
        .requests = spec.requests,
        .a_off = spec.a_off,
        .b_off = spec.b_off,
        .z_off = spec.z_off,
        .eps = spec.eps,
        .floor_s = spec.floor_s,
    });
    const fc = try buildDecode1DispPoolQuantFnConstants(.{
        .qs_stride = v.dims.qs_stride,
        .ab_stride = v.dims.ab_stride,
        .a_off = v.dims.a_off,
        .b_off = v.dims.b_off,
        .z_off = v.dims.z_off,
        .z_stride = v.dims.z_stride,
        .eps_bits = v.dims.eps_bits,
        .floor_s_bits = v.dims.floor_s_bits,
    });
    const pso = try cache.requireBundleFc(dev, decode1DispPoolQuantBundle(), &fc);
    return dispatchDecode1DispPoolQuant(enc, pso, &fc, v, spec);
}

// ============================================================================
// Host Unit & Fail-Closed Contract Tests
// ============================================================================

test "gdn/pool_dispatch: decode_replay_pool comptime ABI and fail-closed refusals" {
    const root_bf16 = pool_graphs.graph_gdn_decode_replay_pool_bf16.single;
    const root_f32 = pool_graphs.graph_gdn_decode_replay_pool_f32_bf16.single;
    // Both BF16 and F32 pk/pv graphs share identical buffer slot indices.
    try std.testing.expectEqual(comptime common.bufSlot(root_bf16, "state_in"), comptime common.bufSlot(root_f32, "state_in"));
    try std.testing.expectEqual(comptime common.bufSlot(root_bf16, "req_table"), comptime common.bufSlot(root_f32, "req_table"));
    try std.testing.expectEqual(comptime common.bufSlot(root_bf16, "conv_out"), comptime common.bufSlot(root_f32, "conv_out"));
    try std.testing.expectEqual(comptime common.paramsSlot(root_bf16), comptime common.paramsSlot(root_f32));

    const reqs = [_]req_table.Request{
        .{ .place = 3, .row0 = 0, .rows = 4, .pos = 128 },
        .{ .place = 1, .row0 = 4, .rows = 2, .pos = 64 },
    };
    const ok: op_contract.Facts(DecodeReplayPoolArg) = .init(.{
        .state_in = common.makeFakeFacts(&.{ 8, 32, 128, 128 }, .bfloat16, 1),
        .pk = common.makeFakeFacts(&.{ 8, 8, 16, 128 }, .bfloat16, 2),
        .pv = common.makeFakeFacts(&.{ 8, 8, 32, 128 }, .bfloat16, 3),
        .pg = common.makeFakeFacts(&.{ 8, 8, 32, 2 }, .float32, 4),
        .conv_in = common.makeFakeFacts(&.{ 8, 11, 8192 }, .bfloat16, 5),
        .req_table = common.makeFakeFacts(&.{ 4, 4 }, .uint32, 6),
        .acc_lens = common.makeFakeFacts(&.{4}, .int32, 7),
        .path = common.makeFakeFacts(&.{6}, .int32, 8),
        .state_out = common.makeFakeFacts(&.{ 8, 32, 128, 128 }, .bfloat16, 1), // in-place allowed
        .conv_out = common.makeFakeFacts(&.{ 8, 3, 8192 }, .bfloat16, 10),
    });
    const v = try op_contract.validate(&DECODE_REPLAY_POOL_CONTRACT, .metal, &ok, .{ .requests = &reqs });
    try std.testing.expectEqual(@as(u32, 2), v.dims.batch);
    try std.testing.expectEqual(@as(u32, 8), v.dims.places);
    try std.testing.expectEqual(@as(u32, 8), v.dims.tl_cap);
    try std.testing.expect(v.dims.pk_is_bf16);

    // F32 pk/pv also accepted.
    var ok_f32 = ok;
    ok_f32.set(.pk, common.makeFakeFacts(&.{ 8, 8, 16, 128 }, .float32, 2));
    ok_f32.set(.pv, common.makeFakeFacts(&.{ 8, 8, 32, 128 }, .float32, 3));
    const vf = try op_contract.validate(&DECODE_REPLAY_POOL_CONTRACT, .metal, &ok_f32, .{ .requests = &reqs });
    try std.testing.expect(!vf.dims.pk_is_bf16);

    // Mismatched pk/pv dtypes refused.
    var bad_dt = ok;
    bad_dt.set(.pv, common.makeFakeFacts(&.{ 8, 8, 32, 128 }, .float32, 3));
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&DECODE_REPLAY_POOL_CONTRACT, .metal, &bad_dt, .{ .requests = &reqs }));

    // Duplicate place refused.
    const dup_reqs = [_]req_table.Request{
        .{ .place = 3, .row0 = 0, .rows = 2, .pos = 0 },
        .{ .place = 3, .row0 = 2, .rows = 2, .pos = 0 },
    };
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODE_REPLAY_POOL_CONTRACT, .metal, &ok, .{ .requests = &dup_reqs }));

    // Place >= pool places refused.
    const oob_place = [_]req_table.Request{.{ .place = 8, .row0 = 0, .rows = 2, .pos = 0 }};
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODE_REPLAY_POOL_CONTRACT, .metal, &ok, .{ .requests = &oob_place }));

    // Request rows > tl_cap refused.
    const wide_rows = [_]req_table.Request{.{ .place = 0, .row0 = 0, .rows = 9, .pos = 0 }};
    var wide_path = ok;
    wide_path.set(.path, common.makeFakeFacts(&.{16}, .int32, 8));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODE_REPLAY_POOL_CONTRACT, .metal, &wide_path, .{ .requests = &wide_rows }));

    // conv_out aliasing conv_in refused.
    var bad_conv_alias = ok;
    bad_conv_alias.set(.conv_out, common.makeFakeFacts(&.{ 8, 3, 8192 }, .bfloat16, 5));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODE_REPLAY_POOL_CONTRACT, .metal, &bad_conv_alias, .{ .requests = &reqs }));
}

test "gdn/pool_dispatch: decode_1disp_pool rot & quant contracts and refusals" {
    const reqs = [_]req_table.Request{
        .{ .place = 5, .row0 = 0, .rows = 1, .pos = 10 },
        .{ .place = 2, .row0 = 1, .rows = 1, .pos = 20 },
        .{ .place = 7, .row0 = 2, .rows = 1, .pos = 30 },
    };
    const ok_rot: op_contract.Facts(Decode1DispPoolRotArg) = .init(.{
        .qkv = common.makeFakeFacts(&.{ 4, 12288 }, .bfloat16, 1),
        .a_in = common.makeFakeFacts(&.{ 4, 64 }, .bfloat16, 2),
        .b_in = common.makeFakeFacts(&.{ 4, 64 }, .bfloat16, 2),
        .conv_state = common.makeFakeFacts(&.{ 8, 3, 8192 }, .bfloat16, 3),
        .state_in = common.makeFakeFacts(&.{ 8, 32, 128, 128 }, .bfloat16, 4),
        .conv_w = common.makeFakeFacts(&.{ 8192, 4 }, .bfloat16, 5),
        .a_log = common.makeFakeFacts(&.{32}, .bfloat16, 6),
        .dt_bias = common.makeFakeFacts(&.{32}, .bfloat16, 7),
        .q_scale = common.makeFakeFacts(&.{1}, .bfloat16, 8),
        .k_scale = common.makeFakeFacts(&.{1}, .bfloat16, 9),
        .z_buf = common.makeFakeFacts(&.{ 4, 12288 }, .bfloat16, 1),
        .norm_w = common.makeFakeFacts(&.{128}, .bfloat16, 10),
        .req_table = common.makeFakeFacts(&.{ 4, 4 }, .uint32, 11),
        .x_rot = common.makeFakeFacts(&.{ 4, 4096 }, .bfloat16, 12),
        .conv_out = common.makeFakeFacts(&.{ 8, 3, 8192 }, .bfloat16, 3), // in-place allowed
        .state_out = common.makeFakeFacts(&.{ 8, 32, 128, 128 }, .bfloat16, 4), // in-place allowed
    });
    const vr = try op_contract.validate(&DECODE_1DISP_POOL_ROT_CONTRACT, .metal, &ok_rot, .{
        .requests = &reqs,
        .a_off = 0,
        .b_off = 32,
        .z_off = 8192,
    });
    try std.testing.expectEqual(@as(u32, 3), vr.dims.batch);
    try std.testing.expectEqual(@as(u32, 4), vr.dims.m_tot);

    // rows != 1 refused on plain decode.
    const bad_rows = [_]req_table.Request{.{ .place = 0, .row0 = 0, .rows = 2, .pos = 0 }};
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODE_1DISP_POOL_ROT_CONTRACT, .metal, &ok_rot, .{
        .requests = &bad_rows,
        .a_off = 0,
        .b_off = 32,
        .z_off = 8192,
    }));

    // Quant contract accepts valid shapes & refuses non-positive/NaN floor_s.
    const ok_quant: op_contract.Facts(Decode1DispPoolQuantArg) = .init(.{
        .qkv = common.makeFakeFacts(&.{ 4, 12288 }, .bfloat16, 1),
        .a_in = common.makeFakeFacts(&.{ 4, 64 }, .bfloat16, 2),
        .b_in = common.makeFakeFacts(&.{ 4, 64 }, .bfloat16, 2),
        .conv_state = common.makeFakeFacts(&.{ 8, 3, 8192 }, .bfloat16, 3),
        .state_in = common.makeFakeFacts(&.{ 8, 32, 128, 128 }, .bfloat16, 4),
        .conv_w = common.makeFakeFacts(&.{ 8192, 4 }, .bfloat16, 5),
        .a_log = common.makeFakeFacts(&.{32}, .bfloat16, 6),
        .dt_bias = common.makeFakeFacts(&.{32}, .bfloat16, 7),
        .q_scale = common.makeFakeFacts(&.{1}, .bfloat16, 8),
        .k_scale = common.makeFakeFacts(&.{1}, .bfloat16, 9),
        .z_buf = common.makeFakeFacts(&.{ 4, 12288 }, .bfloat16, 1),
        .norm_w = common.makeFakeFacts(&.{128}, .bfloat16, 10),
        .req_table = common.makeFakeFacts(&.{ 4, 4 }, .uint32, 11),
        .xq = common.makeFakeFacts(&.{ 4, 4096 }, .int8, 12),
        .xs = common.makeFakeFacts(&.{ 16, 4 }, .float32, 13),
        .conv_out = common.makeFakeFacts(&.{ 8, 3, 8192 }, .bfloat16, 3),
        .state_out = common.makeFakeFacts(&.{ 8, 32, 128, 128 }, .bfloat16, 4),
    });
    _ = try op_contract.validate(&DECODE_1DISP_POOL_QUANT_CONTRACT, .metal, &ok_quant, .{
        .requests = &reqs,
        .a_off = 0,
        .b_off = 32,
        .z_off = 8192,
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODE_1DISP_POOL_QUANT_CONTRACT, .metal, &ok_quant, .{
        .requests = &reqs,
        .a_off = 0,
        .b_off = 32,
        .z_off = 8192,
        .floor_s = 0.0,
    }));
}
