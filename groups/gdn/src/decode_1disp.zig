// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `tnx_gdn_decode_1disp_strided`
//! (`GdnDecode1DispCore`, compile-time `TL`-specialized graphs:
//!   - `L93` (`TL=1`) -> `gdn_decode_1disp_strided_tl1_bf16` (`1,040 B` SMEM)
//!   - `L203` (`TL=8`) -> `gdn_decode_1disp_strided_tl8_bf16` (`8,320 B` SMEM))
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Whenever any input tensor was written
//! earlier in the same compute encoder, the caller MUST issue `enc.memoryBarrierBuffers()` before
//! calling `encodeDecode1DispStrided`, and again before any downstream kernel reads `x_rot`,
//! `conv_out`, or `state_out`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");
const norm_gate_rot = @import("norm_gate_rot.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const TG_THREADS: u32 = 1024; // (32, 32, 1)
pub const SPLIT4_DV_SPLIT: u32 = graphs.DECODE_1DISP_SPLIT4_DV_SPLIT; // 4
pub const SPLIT4_TG_THREADS: u32 = 256; // (32, 8, 1)

// ── Single-owner served domain tables (read by both validator and GPU/unit gates) ──
pub const SERVED_TLS = graphs.SUPPORTED_DECODE_1DISP_TLS; // { 1, 8 }
pub const MAX_BATCH: u32 = graphs.SUPPORTED_DECODE_1DISP_MAX_BATCH; // 1
pub const SUPPORTED_HK: u32 = graphs.SUPPORTED_HK; // 16
pub const SUPPORTED_HV: u32 = graphs.SUPPORTED_HV; // 32
pub const SUPPORTED_DK: u32 = graphs.SUPPORTED_DK; // 128
pub const SUPPORTED_DV: u32 = graphs.SUPPORTED_DV; // 128
pub const SUPPORTED_CONV_DIM: u32 = graphs.SUPPORTED_CONV_DIM; // 8192
pub const SUPPORTED_CONV_TAPS: u32 = graphs.SUPPORTED_CONV_TAPS; // 4
pub const SUPPORTED_CONV_STATE_ROWS: u32 = graphs.SUPPORTED_CONV_STATE_ROWS; // 3
pub const SUPPORTED_ROW_DIM: u32 = SUPPORTED_HV * SUPPORTED_DV; // 4096

/// Exact served QKV row strides: standalone `qkv` (8192) and joined `qkvz` (12288).
pub const SERVED_QS_STRIDES = [_]u32{ SUPPORTED_CONV_DIM, graphs.SUPPORTED_QKV_STRIDE };

pub const AbLayout = struct {
    ab_stride: u32,
    a_off: u32,
    b_off: u32,
};

/// Exact served `(ab_stride, a_off, b_off)` layouts: separate `a`/`b` (32, 0, 0) and joined `ab` (64, 0, 32).
pub const SERVED_AB_LAYOUTS = [_]AbLayout{
    .{ .ab_stride = SUPPORTED_HV, .a_off = 0, .b_off = 0 },
    .{ .ab_stride = graphs.SUPPORTED_AB_STRIDE, .a_off = graphs.SUPPORTED_A_OFF, .b_off = graphs.SUPPORTED_B_OFF },
};

pub const ZLayout = struct {
    z_stride: u32,
    z_off: u32,
};

/// Exact served `(z_stride, z_off)` layouts: standalone `z` (4096, 0) and joined `qkvz` (12288, 8192).
pub const SERVED_Z_LAYOUTS = [_]ZLayout{
    .{ .z_stride = SUPPORTED_ROW_DIM, .z_off = 0 },
    .{ .z_stride = graphs.SUPPORTED_Z_STRIDE, .z_off = graphs.SUPPORTED_Z_OFF },
};

pub fn isServedTl(tl: u32) bool {
    inline for (SERVED_TLS) |s| if (s == tl) return true;
    return false;
}

fn isServedQsStride(qs_stride: u32) bool {
    inline for (SERVED_QS_STRIDES) |s| if (s == qs_stride) return true;
    return false;
}

fn isServedAbLayout(ab_stride: u32, a_off: u32, b_off: u32) bool {
    inline for (SERVED_AB_LAYOUTS) |lay| {
        if (lay.ab_stride == ab_stride and lay.a_off == a_off and lay.b_off == b_off) return true;
    }
    return false;
}

fn isServedZLayout(z_stride: u32, z_off: u32) bool {
    inline for (SERVED_Z_LAYOUTS) |lay| {
        if (lay.z_stride == z_stride and lay.z_off == z_off) return true;
    }
    return false;
}

pub fn bundleForTl(tl: u32) op_contract.Error!qs.KernelBundle {
    return switch (tl) {
        1 => .{
            .fn_name_z = fusion_gen.gdn_decode_1disp_strided_tl1_bf16_metal_fn,
            .msl_source = fusion_gen.gdn_decode_1disp_strided_tl1_bf16_metal_msl,
            .math_mode = fusion_gen.gdn_decode_1disp_strided_tl1_bf16_metal_math_mode,
        },
        8 => .{
            .fn_name_z = fusion_gen.gdn_decode_1disp_strided_tl8_bf16_metal_fn,
            .msl_source = fusion_gen.gdn_decode_1disp_strided_tl8_bf16_metal_msl,
            .math_mode = fusion_gen.gdn_decode_1disp_strided_tl8_bf16_metal_math_mode,
        },
        else => error.InvalidShape,
    };
}

pub fn smemBytesForTl(tl: u32) op_contract.Error!u32 {
    return switch (tl) {
        1 => graphs.DECODE_1DISP_TL1_SMEM_BYTES,
        8 => graphs.DECODE_1DISP_TL8_SMEM_BYTES,
        else => error.InvalidShape,
    };
}

pub fn split4BundleForTl(tl: u32) op_contract.Error!qs.KernelBundle {
    return switch (tl) {
        1 => .{
            .fn_name_z = fusion_gen.gdn_decode_1disp_split4_tl1_bf16_metal_fn,
            .msl_source = fusion_gen.gdn_decode_1disp_split4_tl1_bf16_metal_msl,
            .math_mode = fusion_gen.gdn_decode_1disp_split4_tl1_bf16_metal_math_mode,
        },
        8 => .{
            .fn_name_z = fusion_gen.gdn_decode_1disp_split4_tl8_bf16_metal_fn,
            .msl_source = fusion_gen.gdn_decode_1disp_split4_tl8_bf16_metal_msl,
            .math_mode = fusion_gen.gdn_decode_1disp_split4_tl8_bf16_metal_math_mode,
        },
        else => error.InvalidShape,
    };
}

pub fn split4SmemBytesForTl(tl: u32) op_contract.Error!u32 {
    return switch (tl) {
        1 => graphs.DECODE_1DISP_SPLIT4_TL1_SMEM_BYTES,
        8 => graphs.DECODE_1DISP_SPLIT4_TL8_SMEM_BYTES,
        else => error.InvalidShape,
    };
}

pub const Decode1DispSpec = struct {
    /// QKV (or joined QKVZ) `[T, QS]` or `[1, T, QS]`, BF16, row-contiguous (`T` in `SERVED_TLS`).
    qkv: qs.Tensor,
    /// `a_in` `[T, AB_STRIDE]` or `[1, T, AB_STRIDE]`, BF16, row-contiguous.
    a_in: qs.Tensor,
    /// `b_in` `[T, AB_STRIDE]` or `[1, T, AB_STRIDE]`, BF16, row-contiguous (may alias `a_in`).
    b_in: qs.Tensor,
    /// Input conv state `[1, 3, 8192]` or `[3, 8192]`, BF16, row-contiguous.
    conv_state: qs.Tensor,
    /// Input SSM state `[1, 32, 128, 128]`, BF16, row-contiguous.
    state_in: qs.Tensor,
    /// Depthwise conv weights `[8192, 4]`, BF16, row-contiguous.
    conv_w: qs.Tensor,
    /// Per-head `A_log` `[32]`, BF16, row-contiguous.
    a_log: qs.Tensor,
    /// Per-head `dt_bias` `[32]`, BF16, row-contiguous.
    dt_bias: qs.Tensor,
    /// 1-element `q_scale` `[1]` or `[]`, BF16.
    q_scale: qs.Tensor,
    /// 1-element `k_scale` `[1]` or `[]`, BF16.
    k_scale: qs.Tensor,
    /// Gate buffer `[T, Z_STRIDE]` or `[1, T, Z_STRIDE]`, BF16, row-contiguous (may alias `qkv`).
    z_buf: qs.Tensor,
    /// Per-head RMSNorm weights `[128]`, BF16, row-contiguous.
    norm_w: qs.Tensor,
    /// Output rotated activation `[T, 4096]`, BF16, row-contiguous, non-aliasing.
    x_rot: qs.Tensor,
    /// Output trailing conv state `[1, 3, 8192]` or `[3, 8192]`, BF16, row-contiguous, non-aliasing.
    conv_out: qs.Tensor,
    /// Output SSM state `[1, 32, 128, 128]`, BF16, row-contiguous, non-aliasing.
    state_out: qs.Tensor,
    /// Column offset for `a_in` (`0` for standalone `a` or joined `ab`).
    a_off: u32 = 0,
    /// Column offset for `b_in` (`0` for standalone `b`, `32` for joined `ab`).
    b_off: u32 = 0,
    /// Column offset for `z_buf` (`0` for standalone `z`, `8192` for joined `qkvz`).
    z_off: u32 = 0,
    /// RMSNorm epsilon (default `1e-6f`).
    eps: f32 = 1e-6,
};

pub const Decode1DispArg = enum(u8) {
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
    x_rot,
    conv_out,
    state_out,
};

pub const Decode1DispConfig = struct {
    a_off: u32 = 0,
    b_off: u32 = 0,
    z_off: u32 = 0,
    eps: f32 = 1e-6,
};

pub const Decode1DispDims = struct {
    batch: u32,
    tl: u32,
    qs_stride: u32,
    ab_stride: u32,
    a_off: u32,
    b_off: u32,
    z_off: u32,
    z_stride: u32,
    eps_bits: u32,
};

fn extract2dOr3d(f: op_contract.ArgFacts) op_contract.Error!struct { rows: i32, cols: i32 } {
    if (f.ndim == 2) return .{ .rows = f.shape[0], .cols = f.shape[1] };
    if (f.ndim == 3 and f.shape[0] == 1) return .{ .rows = f.shape[1], .cols = f.shape[2] };
    return error.InvalidShape;
}

fn validateDecode1DispDims(
    facts: *const op_contract.Facts(Decode1DispArg),
    cfg: Decode1DispConfig,
) op_contract.Error!op_contract.Need(Decode1DispArg, Decode1DispDims) {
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
    const xr = facts.get(.x_rot) orelse return error.InvalidShape;
    const co = facts.get(.conv_out) orelse return error.InvalidShape;
    const so = facts.get(.state_out) orelse return error.InvalidShape;

    if (!std.math.isFinite(cfg.eps) or cfg.eps < 0.0) return error.InvalidShape;

    const batch = try op_contract.checkedPosDimU32(si.shape[0]);
    if (batch > MAX_BATCH) return error.InvalidShape;

    const qkv_rc = try extract2dOr3d(qkv);
    const tl = try op_contract.checkedPosDimU32(qkv_rc.rows);
    if (!isServedTl(tl)) return error.InvalidShape;
    const qs_stride = try op_contract.checkedPosDimU32(qkv_rc.cols);
    if (!isServedQsStride(qs_stride)) return error.InvalidShape;

    const a_rc = try extract2dOr3d(ai);
    const b_rc = try extract2dOr3d(bi);
    if (a_rc.rows != qkv_rc.rows or b_rc.rows != qkv_rc.rows or a_rc.cols != b_rc.cols) return error.InvalidShape;
    const ab_stride = try op_contract.checkedPosDimU32(a_rc.cols);
    if (!isServedAbLayout(ab_stride, cfg.a_off, cfg.b_off)) return error.InvalidShape;

    const z_rc = try extract2dOr3d(zb);
    if (z_rc.rows != qkv_rc.rows) return error.InvalidShape;
    const z_stride = try op_contract.checkedPosDimU32(z_rc.cols);
    const out_cols: u32 = SUPPORTED_ROW_DIM;
    if (!isServedZLayout(z_stride, cfg.z_off)) return error.InvalidShape;

    const cs_rc = try extract2dOr3d(cs);
    const co_rc = try extract2dOr3d(co);
    if (cs_rc.rows != SUPPORTED_CONV_STATE_ROWS or cs_rc.cols != SUPPORTED_CONV_DIM) return error.InvalidShape;
    if (co_rc.rows != SUPPORTED_CONV_STATE_ROWS or co_rc.cols != SUPPORTED_CONV_DIM) return error.InvalidShape;

    if (si.shape[1] != SUPPORTED_HV or si.shape[2] != SUPPORTED_DV or si.shape[3] != SUPPORTED_DK) return error.InvalidShape;
    if (so.shape[0] != si.shape[0] or so.shape[1] != SUPPORTED_HV or so.shape[2] != SUPPORTED_DV or so.shape[3] != SUPPORTED_DK) return error.InvalidShape;

    // Alignment for 8-byte `vec<bfloat, 4>` vector loads/stores and 2-byte `bfloat` scalar accesses.
    if (!op_contract.isByteOffsetAligned(qkv, 8) or
        !op_contract.isByteOffsetAligned(cs, 8) or
        !op_contract.isByteOffsetAligned(si, 8) or
        !op_contract.isByteOffsetAligned(cw, 8) or
        !op_contract.isByteOffsetAligned(zb, 8) or
        !op_contract.isByteOffsetAligned(nw, 8) or
        !op_contract.isByteOffsetAligned(xr, 8) or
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

    if (cw.shape[0] != SUPPORTED_CONV_DIM or cw.shape[1] != SUPPORTED_CONV_TAPS) return error.InvalidShape;
    if (al.shape[0] != SUPPORTED_HV or dtb.shape[0] != SUPPORTED_HV) return error.InvalidShape;
    if (qsc.ndim == 1 and qsc.shape[0] != 1) return error.InvalidShape;
    if (ksc.ndim == 1 and ksc.shape[0] != 1) return error.InvalidShape;
    if (nw.shape[0] != SUPPORTED_DV) return error.InvalidShape;
    if (xr.shape[0] != qkv_rc.rows or xr.shape[1] != @as(i32, @intCast(out_cols))) return error.InvalidShape;

    const st_elems: u64 = @as(u64, SUPPORTED_HV) * SUPPORTED_DV * SUPPORTED_DK;
    const conv_elems: u64 = @as(u64, SUPPORTED_CONV_STATE_ROWS) * SUPPORTED_CONV_DIM;
    return .{
        .dims = .{
            .batch = batch,
            .tl = tl,
            .qs_stride = qs_stride,
            .ab_stride = ab_stride,
            .a_off = cfg.a_off,
            .b_off = cfg.b_off,
            .z_off = cfg.z_off,
            .z_stride = z_stride,
            .eps_bits = @bitCast(cfg.eps),
        },
        .elems = .init(.{
            .qkv = try op_contract.checkedMulU64(tl, qs_stride),
            .a_in = try op_contract.checkedMulU64(tl, ab_stride),
            .b_in = try op_contract.checkedMulU64(tl, ab_stride),
            .conv_state = conv_elems,
            .state_in = st_elems,
            .conv_w = @as(u64, SUPPORTED_CONV_DIM) * SUPPORTED_CONV_TAPS,
            .a_log = SUPPORTED_HV,
            .dt_bias = SUPPORTED_HV,
            .q_scale = 1,
            .k_scale = 1,
            .z_buf = try op_contract.checkedMulU64(tl, z_stride),
            .norm_w = SUPPORTED_DV,
            .x_rot = try op_contract.checkedMulU64(tl, out_cols),
            .conv_out = conv_elems,
            .state_out = st_elems,
        }),
    };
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

/// Fail-closed contract for served `gdn_decode_1disp_strided_tl{1,8}_bf16` (bf16 state, bf16 A_log).
/// Domain bounds: `T` in `SERVED_TLS` (`{1, 8}`), `B <= MAX_BATCH`, `QS` in `SERVED_QS_STRIDES`,
/// `(ab_stride, a_off, b_off)` in `SERVED_AB_LAYOUTS`, `(z_stride, z_off)` in `SERVED_Z_LAYOUTS`.
pub const DECODE_1DISP_CONTRACT: op_contract.OpContract(Decode1DispArg, common.Route, Decode1DispConfig, Decode1DispDims) = .{
    .args = .init(.{
        .qkv = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .a_in = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .b_in = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .conv_state = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .state_in = roArg(op_contract.Rank.exact(4), DT_BF16),
        .conv_w = roArg(op_contract.Rank.exact(2), DT_BF16),
        .a_log = roArg(op_contract.Rank.exact(1), DT_BF16),
        .dt_bias = roArg(op_contract.Rank.exact(1), DT_BF16),
        .q_scale = roArg(op_contract.Rank.range(0, 1), DT_BF16),
        .k_scale = roArg(op_contract.Rank.range(0, 1), DT_BF16),
        .z_buf = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .norm_w = roArg(op_contract.Rank.exact(1), DT_BF16),
        .x_rot = woArg(op_contract.Rank.exact(2), DT_BF16),
        .conv_out = woArg(op_contract.Rank.range(2, 3), DT_BF16),
        .state_out = woArg(op_contract.Rank.exact(4), DT_BF16),
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.gdn_decode_1disp_strided_tl1_bf16_metal_fn,
            fusion_gen.gdn_decode_1disp_strided_tl8_bf16_metal_fn,
        },
    }),
    .dims = validateDecode1DispDims,
};

pub fn encodeDecode1DispStridedWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: Decode1DispSpec,
) common.DispatchError!common.DispatchResult {
    comptime {
        const r1 = graphs.graph_gdn_decode_1disp_strided_tl1_bf16.single;
        const r8 = graphs.graph_gdn_decode_1disp_strided_tl8_bf16.single;
        for ([_][]const u8{
            "qkv", "a_in", "b_in", "conv_state", "state_in", "conv_w",
            "a_log", "dt_bias", "q_scale", "k_scale", "z_buf", "norm_w",
            "x_rot", "conv_out", "state_out",
        }) |nm| {
            if (common.bufSlot(r1, nm) != common.bufSlot(r8, nm))
                @compileError("decode_1disp tl1/tl8 buffer slot mismatch: " ++ nm);
        }
        if (common.paramsSlot(r1) != common.paramsSlot(r8))
            @compileError("decode_1disp tl1/tl8 params slot mismatch");
    }
    const facts: op_contract.Facts(Decode1DispArg) = .init(.{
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
        .x_rot = spec.x_rot.facts(),
        .conv_out = spec.conv_out.facts(),
        .state_out = spec.state_out.facts(),
    });
    const v = try op_contract.validate(&DECODE_1DISP_CONTRACT, .metal, &facts, .{
        .a_off = spec.a_off,
        .b_off = spec.b_off,
        .z_off = spec.z_off,
        .eps = spec.eps,
    });
    const bundle = try bundleForTl(v.dims.tl);
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.UnvalidatedDispatch;
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = try smemBytesForTl(v.dims.tl),
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < TG_THREADS) return error.OccupancyFloorFailed;

    const root = graphs.graph_gdn_decode_1disp_strided_tl1_bf16.single;
    const p: graphs.Decode1DispParams = .{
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

    try fusion.params.bindSpecialized(root, enc, v.ticket(), pso, &p);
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
    try enc.setTensor(spec.x_rot, comptime common.bufSlot(root, "x_rot"));
    try enc.setTensor(spec.conv_out, comptime common.bufSlot(root, "conv_out"));
    try enc.setTensor(spec.state_out, comptime common.bufSlot(root, "state_out"));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = common.graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

pub const Decode1DispFcKey = struct {
    qs_stride: u32,
    ab_stride: u32,
    a_off: u32,
    b_off: u32,
    z_off: u32,
    z_stride: u32,
    eps_bits: u32,
};

pub fn buildDecode1DispTl1FnConstants(key: Decode1DispFcKey) qs.Error!qs.FnConstants {
    const root = graphs.graph_gdn_decode_1disp_strided_tl1_bf16.single;
    var fc: qs.FnConstants = .{};
    try fusion.params.putFnConst(root, "qs_stride", &fc, key.qs_stride);
    try fusion.params.putFnConst(root, "ab_stride", &fc, key.ab_stride);
    try fusion.params.putFnConst(root, "a_off", &fc, key.a_off);
    try fusion.params.putFnConst(root, "b_off", &fc, key.b_off);
    try fusion.params.putFnConst(root, "z_off", &fc, key.z_off);
    try fusion.params.putFnConst(root, "z_stride", &fc, key.z_stride);
    try fusion.params.putFnConst(root, "eps_bits", &fc, key.eps_bits);
    return fc;
}

/// Pre-compiles and caches the `tl=1` `GdnDecode1DispCore` Metal pipeline specialized for the
/// model's fixed stride/offset/eps layout at model load.
pub fn prewarmDecode1DispTl1Fc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    key: Decode1DispFcKey,
) common.DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (!isServedQsStride(key.qs_stride)) return error.InvalidShape;
    if (!isServedAbLayout(key.ab_stride, key.a_off, key.b_off)) return error.InvalidShape;
    if (!isServedZLayout(key.z_stride, key.z_off)) return error.InvalidShape;
    const eps: f32 = @bitCast(key.eps_bits);
    if (!std.math.isFinite(eps) or eps <= 0.0) return error.InvalidShape;
    const bundle = try bundleForTl(1);
    const fc = try buildDecode1DispTl1FnConstants(key);
    const pso = try cache.getOrCompileBundleFc(dev, bundle, &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < TG_THREADS) return error.OccupancyFloorFailed;
    return pso;
}

/// Encodes unspecialized runtime-Params `GdnDecode1DispCore` (`tl=1` or `tl=8`).
pub fn encodeDecode1DispStrided(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Decode1DispSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const qkv_rc = try extract2dOr3d(spec.qkv.facts());
    const tl = try op_contract.checkedPosDimU32(qkv_rc.rows);
    const bundle = try bundleForTl(tl);
    const pso = try cache.getOrCompileBundle(dev, bundle);
    return encodeDecode1DispStridedWithPso(enc, pso, spec);
}

/// Fail-closed request-path dispatch for `GdnDecode1DispCore`: at `tl == 1` requires the
/// prewarmed specialized pipeline (`Error.PipelineNotPrepared` on miss; never falls back);
/// at `tl == 8` uses runtime-kept `tl8`.
pub fn encodeDecode1DispStridedFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Decode1DispSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const qkv_rc = try extract2dOr3d(spec.qkv.facts());
    const tl = try op_contract.checkedPosDimU32(qkv_rc.rows);
    const bundle = try bundleForTl(tl);
    const pso = if (tl == 1) blk: {
        const a_rc = try extract2dOr3d(spec.a_in.facts());
        const z_rc = try extract2dOr3d(spec.z_buf.facts());
        const key: Decode1DispFcKey = .{
            .qs_stride = try op_contract.checkedPosDimU32(qkv_rc.cols),
            .ab_stride = try op_contract.checkedPosDimU32(a_rc.cols),
            .a_off = spec.a_off,
            .b_off = spec.b_off,
            .z_off = spec.z_off,
            .z_stride = try op_contract.checkedPosDimU32(z_rc.cols),
            .eps_bits = @bitCast(spec.eps),
        };
        const fc = try buildDecode1DispTl1FnConstants(key);
        break :blk try cache.requireBundleFc(dev, bundle, &fc);
    } else try cache.getOrCompileBundle(dev, bundle);
    return encodeDecode1DispStridedWithPso(enc, pso, spec);
}

// ── Split-DV (128-TG, TG=256) State Recurrence + 2-Dispatch Composition ──────

pub const Decode1DispSplitStateSpec = struct {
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
    /// Output intermediate `y` `[T, 32, 128]` or `[1, T, 32, 128]`, BF16, row-contiguous, 8B aligned.
    y_out: qs.Tensor,
    conv_out: qs.Tensor,
    state_out: qs.Tensor,
    a_off: u32 = 0,
    b_off: u32 = 0,
};

pub const Decode1DispSplit2DispSpec = struct {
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
    /// SLC-resident intermediate `[T, 32, 128]` or `[1, T, 32, 128]`, BF16, row-contiguous, 8B aligned.
    y_scratch: qs.Tensor,
    x_rot: qs.Tensor,
    conv_out: qs.Tensor,
    state_out: qs.Tensor,
    a_off: u32 = 0,
    b_off: u32 = 0,
    z_off: u32 = 0,
    eps: f32 = 1e-6,
};

pub const Decode1DispSplitArg = enum(u8) {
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
    y_out,
    conv_out,
    state_out,
};

pub const Decode1DispSplitConfig = struct {
    a_off: u32 = 0,
    b_off: u32 = 0,
};

pub const Decode1DispSplitDims = struct {
    batch: u32,
    tl: u32,
    qs_stride: u32,
    ab_stride: u32,
    a_off: u32,
    b_off: u32,
};

fn validateDecode1DispSplitDims(
    facts: *const op_contract.Facts(Decode1DispSplitArg),
    cfg: Decode1DispSplitConfig,
) op_contract.Error!op_contract.Need(Decode1DispSplitArg, Decode1DispSplitDims) {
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
    const yo = facts.get(.y_out) orelse return error.InvalidShape;
    const co = facts.get(.conv_out) orelse return error.InvalidShape;
    const so = facts.get(.state_out) orelse return error.InvalidShape;

    const batch = try op_contract.checkedPosDimU32(si.shape[0]);
    if (batch > MAX_BATCH) return error.InvalidShape;

    const qkv_rc = try extract2dOr3d(qkv);
    const tl = try op_contract.checkedPosDimU32(qkv_rc.rows);
    if (!isServedTl(tl)) return error.InvalidShape;
    const qs_stride = try op_contract.checkedPosDimU32(qkv_rc.cols);
    if (!isServedQsStride(qs_stride)) return error.InvalidShape;

    const a_rc = try extract2dOr3d(ai);
    const b_rc = try extract2dOr3d(bi);
    if (a_rc.rows != qkv_rc.rows or b_rc.rows != qkv_rc.rows or a_rc.cols != b_rc.cols) return error.InvalidShape;
    const ab_stride = try op_contract.checkedPosDimU32(a_rc.cols);
    if (!isServedAbLayout(ab_stride, cfg.a_off, cfg.b_off)) return error.InvalidShape;

    const cs_rc = try extract2dOr3d(cs);
    const co_rc = try extract2dOr3d(co);
    if (cs_rc.rows != SUPPORTED_CONV_STATE_ROWS or cs_rc.cols != SUPPORTED_CONV_DIM) return error.InvalidShape;
    if (co_rc.rows != SUPPORTED_CONV_STATE_ROWS or co_rc.cols != SUPPORTED_CONV_DIM) return error.InvalidShape;

    if (si.shape[1] != SUPPORTED_HV or si.shape[2] != SUPPORTED_DV or si.shape[3] != SUPPORTED_DK) return error.InvalidShape;
    if (so.shape[0] != si.shape[0] or so.shape[1] != SUPPORTED_HV or so.shape[2] != SUPPORTED_DV or so.shape[3] != SUPPORTED_DK) return error.InvalidShape;

    if (yo.ndim == 3) {
        if (yo.shape[0] != qkv_rc.rows or yo.shape[1] != SUPPORTED_HV or yo.shape[2] != SUPPORTED_DV) return error.InvalidShape;
    } else if (yo.ndim == 4) {
        if (yo.shape[0] != 1 or yo.shape[1] != qkv_rc.rows or yo.shape[2] != SUPPORTED_HV or yo.shape[3] != SUPPORTED_DV) return error.InvalidShape;
    } else return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(qkv, 8) or
        !op_contract.isByteOffsetAligned(cs, 8) or
        !op_contract.isByteOffsetAligned(si, 8) or
        !op_contract.isByteOffsetAligned(cw, 8) or
        !op_contract.isByteOffsetAligned(yo, 8) or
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

    if (cw.shape[0] != SUPPORTED_CONV_DIM or cw.shape[1] != SUPPORTED_CONV_TAPS) return error.InvalidShape;
    if (al.shape[0] != SUPPORTED_HV or dtb.shape[0] != SUPPORTED_HV) return error.InvalidShape;
    if (qsc.ndim == 1 and qsc.shape[0] != 1) return error.InvalidShape;
    if (ksc.ndim == 1 and ksc.shape[0] != 1) return error.InvalidShape;

    const st_elems: u64 = @as(u64, SUPPORTED_HV) * SUPPORTED_DV * SUPPORTED_DK;
    const conv_elems: u64 = @as(u64, SUPPORTED_CONV_STATE_ROWS) * SUPPORTED_CONV_DIM;
    return .{
        .dims = .{
            .batch = batch,
            .tl = tl,
            .qs_stride = qs_stride,
            .ab_stride = ab_stride,
            .a_off = cfg.a_off,
            .b_off = cfg.b_off,
        },
        .elems = .init(.{
            .qkv = try op_contract.checkedMulU64(tl, qs_stride),
            .a_in = try op_contract.checkedMulU64(tl, ab_stride),
            .b_in = try op_contract.checkedMulU64(tl, ab_stride),
            .conv_state = conv_elems,
            .state_in = st_elems,
            .conv_w = @as(u64, SUPPORTED_CONV_DIM) * SUPPORTED_CONV_TAPS,
            .a_log = SUPPORTED_HV,
            .dt_bias = SUPPORTED_HV,
            .q_scale = 1,
            .k_scale = 1,
            .y_out = try op_contract.checkedMulU64(tl, SUPPORTED_ROW_DIM),
            .conv_out = conv_elems,
            .state_out = st_elems,
        }),
    };
}

pub const DECODE_1DISP_SPLIT4_CONTRACT: op_contract.OpContract(Decode1DispSplitArg, common.Route, Decode1DispSplitConfig, Decode1DispSplitDims) = .{
    .args = .init(.{
        .qkv = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .a_in = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .b_in = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .conv_state = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .state_in = roArg(op_contract.Rank.exact(4), DT_BF16),
        .conv_w = roArg(op_contract.Rank.exact(2), DT_BF16),
        .a_log = roArg(op_contract.Rank.exact(1), DT_BF16),
        .dt_bias = roArg(op_contract.Rank.exact(1), DT_BF16),
        .q_scale = roArg(op_contract.Rank.range(0, 1), DT_BF16),
        .k_scale = roArg(op_contract.Rank.range(0, 1), DT_BF16),
        .y_out = woArg(op_contract.Rank.range(3, 4), DT_BF16),
        .conv_out = woArg(op_contract.Rank.range(2, 3), DT_BF16),
        .state_out = woArg(op_contract.Rank.exact(4), DT_BF16),
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.gdn_decode_1disp_split4_tl1_bf16_metal_fn,
            fusion_gen.gdn_decode_1disp_split4_tl8_bf16_metal_fn,
        },
    }),
    .dims = validateDecode1DispSplitDims,
};

pub fn encodeDecode1DispSplitStateWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: Decode1DispSplitStateSpec,
) common.DispatchError!common.DispatchResult {
    comptime {
        const r1 = graphs.graph_gdn_decode_1disp_split4_tl1_bf16.single;
        const r8 = graphs.graph_gdn_decode_1disp_split4_tl8_bf16.single;
        for ([_][]const u8{
            "qkv", "a_in", "b_in", "conv_state", "state_in", "conv_w",
            "a_log", "dt_bias", "q_scale", "k_scale", "y_out", "conv_out", "state_out",
        }) |nm| {
            if (common.bufSlot(r1, nm) != common.bufSlot(r8, nm))
                @compileError("decode_1disp_split4 tl1/tl8 buffer slot mismatch: " ++ nm);
        }
        if (common.paramsSlot(r1) != common.paramsSlot(r8))
            @compileError("decode_1disp_split4 tl1/tl8 params slot mismatch");
    }
    const facts: op_contract.Facts(Decode1DispSplitArg) = .init(.{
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
        .y_out = spec.y_out.facts(),
        .conv_out = spec.conv_out.facts(),
        .state_out = spec.state_out.facts(),
    });
    const v = try op_contract.validate(&DECODE_1DISP_SPLIT4_CONTRACT, .metal, &facts, .{
        .a_off = spec.a_off,
        .b_off = spec.b_off,
    });
    const bundle = try split4BundleForTl(v.dims.tl);
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.UnvalidatedDispatch;
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = try split4SmemBytesForTl(v.dims.tl),
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < SPLIT4_TG_THREADS) return error.OccupancyFloorFailed;

    const root = graphs.graph_gdn_decode_1disp_split4_tl1_bf16.single;
    const p: graphs.Decode1DispSplitParams = .{
        .qs_stride = v.dims.qs_stride,
        .ab_stride = v.dims.ab_stride,
        .a_off = v.dims.a_off,
        .b_off = v.dims.b_off,
    };
    const grid: [3]u32 = .{ SPLIT4_DV_SPLIT, SUPPORTED_HV, v.dims.batch };
    const tg: [3]u32 = .{ SIMD_WIDTH, 8, 1 };

    try enc.bindPipeline(v.ticket(), pso);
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
    try enc.setTensor(spec.y_out, comptime common.bufSlot(root, "y_out"));
    try enc.setTensor(spec.conv_out, comptime common.bufSlot(root, "conv_out"));
    try enc.setTensor(spec.state_out, comptime common.bufSlot(root, "state_out"));
    try enc.setValue(graphs.Decode1DispSplitParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = common.graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

pub fn encodeDecode1DispSplitState(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Decode1DispSplitStateSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const qkv_rc = try extract2dOr3d(spec.qkv.facts());
    const tl = try op_contract.checkedPosDimU32(qkv_rc.rows);
    const bundle = try split4BundleForTl(tl);
    const pso = try cache.getOrCompileBundle(dev, bundle);
    return encodeDecode1DispSplitStateWithPso(enc, pso, spec);
}

/// 2-dispatch split-DV decode (128-TG state recurrence + barrier + `GdnNormGateRotCore`),
/// bit-exact 0-ULP with `encodeDecode1DispStrided` while scaling from 16 TGs -> 128 TGs.
pub fn encodeDecode1DispSplit2Disp(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Decode1DispSplit2DispSpec,
) common.DispatchError!common.DispatchResult {
    const res = try encodeDecode1DispSplitState(dev, cache, enc, .{
        .qkv = spec.qkv,
        .a_in = spec.a_in,
        .b_in = spec.b_in,
        .conv_state = spec.conv_state,
        .state_in = spec.state_in,
        .conv_w = spec.conv_w,
        .a_log = spec.a_log,
        .dt_bias = spec.dt_bias,
        .q_scale = spec.q_scale,
        .k_scale = spec.k_scale,
        .y_out = spec.y_scratch,
        .conv_out = spec.conv_out,
        .state_out = spec.state_out,
        .a_off = spec.a_off,
        .b_off = spec.b_off,
    });
    enc.memoryBarrierBuffers();
    _ = try norm_gate_rot.encodeNormGateRot(dev, cache, enc, .{
        .y_in = spec.y_scratch,
        .z_buf = spec.z_buf,
        .norm_w = spec.norm_w,
        .x_rot_out = spec.x_rot,
        .z_off = spec.z_off,
        .eps = spec.eps,
    });
    return res;
}

fn makeDummyTensor(shape: []const i32, dtype: qs.DType, buf_id: usize) qs.Tensor {
    return qs.Tensor.initContiguous(
        @ptrFromInt(buf_id * 4096),
        0,
        null,
        shape,
        dtype,
    ) catch unreachable;
}

test "gdn/decode_1disp: comptime ABI slots, TL domain, and fail-closed PSO guard" {
    const root = graphs.graph_gdn_decode_1disp_strided_tl1_bf16.single;
    try std.testing.expectEqual(@as(u32, 0), comptime common.bufSlot(root, "qkv"));
    try std.testing.expectEqual(@as(u32, 11), comptime common.bufSlot(root, "norm_w"));
    try std.testing.expectEqual(@as(u32, 12), comptime common.bufSlot(root, "x_rot"));
    try std.testing.expectEqual(@as(u32, 13), comptime common.bufSlot(root, "conv_out"));
    try std.testing.expectEqual(@as(u32, 14), comptime common.bufSlot(root, "state_out"));
    try std.testing.expectEqual(@as(u32, 15), comptime common.paramsSlot(root));

    const mk = struct {
        fn facts(t: usize, st_dt: qs.op_contract.DType, alog_dt: qs.op_contract.DType) op_contract.Facts(Decode1DispArg) {
            return .init(.{
                .qkv = common.makeFakeFacts(&.{ 1, t, graphs.SUPPORTED_QKV_STRIDE }, .bfloat16, 1),
                .a_in = common.makeFakeFacts(&.{ 1, t, SUPPORTED_HV }, .bfloat16, 2),
                .b_in = common.makeFakeFacts(&.{ 1, t, SUPPORTED_HV }, .bfloat16, 3),
                .conv_state = common.makeFakeFacts(&.{ 1, SUPPORTED_CONV_STATE_ROWS, SUPPORTED_CONV_DIM }, .bfloat16, 4),
                .state_in = common.makeFakeFacts(&.{ MAX_BATCH, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, st_dt, 5),
                .conv_w = common.makeFakeFacts(&.{ SUPPORTED_CONV_DIM, SUPPORTED_CONV_TAPS }, .bfloat16, 6),
                .a_log = common.makeFakeFacts(&.{SUPPORTED_HV}, alog_dt, 7),
                .dt_bias = common.makeFakeFacts(&.{SUPPORTED_HV}, .bfloat16, 8),
                .q_scale = common.makeFakeFacts(&.{1}, .bfloat16, 9),
                .k_scale = common.makeFakeFacts(&.{1}, .bfloat16, 10),
                .z_buf = common.makeFakeFacts(&.{ 1, t, graphs.SUPPORTED_Z_STRIDE }, .bfloat16, 1), // aliases qkv
                .norm_w = common.makeFakeFacts(&.{SUPPORTED_DV}, .bfloat16, 11),
                .x_rot = common.makeFakeFacts(&.{ t, SUPPORTED_HV * SUPPORTED_DV }, .bfloat16, 12),
                .conv_out = common.makeFakeFacts(&.{ 1, SUPPORTED_CONV_STATE_ROWS, SUPPORTED_CONV_DIM }, .bfloat16, 13),
                .state_out = common.makeFakeFacts(&.{ MAX_BATCH, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, st_dt, 14),
            });
        }
    }.facts;

    // Exact served TL boundaries ({1, 8}) for served (bf16 state, bf16 A_log).
    const cfg_joined: Decode1DispConfig = .{ .z_off = graphs.SUPPORTED_Z_OFF };
    inline for (SERVED_TLS) |tl| {
        const v = try op_contract.validate(&DECODE_1DISP_CONTRACT, .metal, &mk(tl, .bfloat16, .bfloat16), cfg_joined);
        try std.testing.expectEqual(tl, v.dims.tl);
        _ = try bundleForTl(tl);
        _ = try smemBytesForTl(tl);
    }

    // Every unserved TL (0, 2, 7, 9, 12, 13) MUST fail closed.
    for ([_]usize{ 0, 2, 7, 9, 12, 13 }) |bad_t| {
        try std.testing.expectError(
            error.InvalidShape,
            op_contract.validate(&DECODE_1DISP_CONTRACT, .metal, &mk(bad_t, .bfloat16, .bfloat16), cfg_joined),
        );
        try std.testing.expectError(error.InvalidShape, bundleForTl(@intCast(bad_t)));
    }

    // Unserved F32 state / F32 A_log combinations MUST fail closed.
    try std.testing.expectError(
        error.InvalidDType,
        op_contract.validate(&DECODE_1DISP_CONTRACT, .metal, &mk(1, .bfloat16, .float32), cfg_joined),
    );
    try std.testing.expectError(
        error.InvalidDType,
        op_contract.validate(&DECODE_1DISP_CONTRACT, .metal, &mk(1, .float32, .float32), cfg_joined),
    );

    // Non-served QS stride refusal.
    var bad_qs = mk(1, .bfloat16, .bfloat16);
    bad_qs.set(.qkv, common.makeFakeFacts(&.{ 1, 1, SUPPORTED_CONV_DIM + 4 }, .bfloat16, 1));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODE_1DISP_CONTRACT, .metal, &bad_qs, cfg_joined));

    // Non-served z_off refusal.
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODE_1DISP_CONTRACT, .metal, &mk(1, .bfloat16, .bfloat16), .{ .z_off = 0 }));

    // Misaligned 8-byte vector operand refusal.
    var bad_align = mk(1, .bfloat16, .bfloat16);
    var qkv_unaligned = common.makeFakeFacts(&.{ 1, 1, graphs.SUPPORTED_QKV_STRIDE }, .bfloat16, 1);
    qkv_unaligned.byte_offset = 2;
    bad_align.set(.qkv, qkv_unaligned);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODE_1DISP_CONTRACT, .metal, &bad_align, cfg_joined));

    // Aliasing output with state_in fails closed.
    var bad_alias = mk(1, .bfloat16, .bfloat16);
    bad_alias.set(.state_out, common.makeFakeFacts(&.{ MAX_BATCH, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .bfloat16, 5));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODE_1DISP_CONTRACT, .metal, &bad_alias, cfg_joined));

    // Mismatched TL PSO (tl1 PSO passed with TL=8 tensors) fails closed with UnvalidatedDispatch before binding.
    var dummy_enc: qs.Encoder = undefined;
    var tl1_pso: qs.Pipeline = undefined;
    tl1_pso.max_tg_threads = 1024;
    tl1_pso.simd_width = 32;
    tl1_pso.kernel_id = op_contract.kernelId((try bundleForTl(1)).fn_name_z);
    const qkv8 = makeDummyTensor(&.{ 1, 8, graphs.SUPPORTED_QKV_STRIDE }, .bfloat16, 1);
    const tl8_spec: Decode1DispSpec = .{
        .qkv = qkv8,
        .a_in = makeDummyTensor(&.{ 1, 8, SUPPORTED_HV }, .bfloat16, 2),
        .b_in = makeDummyTensor(&.{ 1, 8, SUPPORTED_HV }, .bfloat16, 3),
        .conv_state = makeDummyTensor(&.{ 1, SUPPORTED_CONV_STATE_ROWS, SUPPORTED_CONV_DIM }, .bfloat16, 4),
        .state_in = makeDummyTensor(&.{ MAX_BATCH, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .bfloat16, 5),
        .conv_w = makeDummyTensor(&.{ SUPPORTED_CONV_DIM, SUPPORTED_CONV_TAPS }, .bfloat16, 6),
        .a_log = makeDummyTensor(&.{SUPPORTED_HV}, .bfloat16, 7),
        .dt_bias = makeDummyTensor(&.{SUPPORTED_HV}, .bfloat16, 8),
        .q_scale = makeDummyTensor(&.{1}, .bfloat16, 9),
        .k_scale = makeDummyTensor(&.{1}, .bfloat16, 10),
        .z_buf = qkv8,
        .norm_w = makeDummyTensor(&.{SUPPORTED_DV}, .bfloat16, 11),
        .x_rot = makeDummyTensor(&.{ 8, SUPPORTED_ROW_DIM }, .bfloat16, 12),
        .conv_out = makeDummyTensor(&.{ 1, SUPPORTED_CONV_STATE_ROWS, SUPPORTED_CONV_DIM }, .bfloat16, 13),
        .state_out = makeDummyTensor(&.{ MAX_BATCH, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .bfloat16, 14),
        .z_off = graphs.SUPPORTED_Z_OFF,
    };
    try std.testing.expectError(
        error.UnvalidatedDispatch,
        encodeDecode1DispStridedWithPso(&dummy_enc, tl1_pso, tl8_spec),
    );
}

test "gdn/decode_1disp_split4: comptime ABI slots, TL domain, aliasing, and PSO guard" {
    const root = graphs.graph_gdn_decode_1disp_split4_tl1_bf16.single;
    try std.testing.expectEqual(@as(u32, 0), comptime common.bufSlot(root, "qkv"));
    try std.testing.expectEqual(@as(u32, 9), comptime common.bufSlot(root, "k_scale"));
    try std.testing.expectEqual(@as(u32, 10), comptime common.bufSlot(root, "y_out"));
    try std.testing.expectEqual(@as(u32, 11), comptime common.bufSlot(root, "conv_out"));
    try std.testing.expectEqual(@as(u32, 12), comptime common.bufSlot(root, "state_out"));
    try std.testing.expectEqual(@as(u32, 13), comptime common.paramsSlot(root));

    const mk = struct {
        fn facts(t: usize) op_contract.Facts(Decode1DispSplitArg) {
            return .init(.{
                .qkv = common.makeFakeFacts(&.{ 1, t, graphs.SUPPORTED_QKV_STRIDE }, .bfloat16, 1),
                .a_in = common.makeFakeFacts(&.{ 1, t, SUPPORTED_HV }, .bfloat16, 2),
                .b_in = common.makeFakeFacts(&.{ 1, t, SUPPORTED_HV }, .bfloat16, 3),
                .conv_state = common.makeFakeFacts(&.{ 1, SUPPORTED_CONV_STATE_ROWS, SUPPORTED_CONV_DIM }, .bfloat16, 4),
                .state_in = common.makeFakeFacts(&.{ MAX_BATCH, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .bfloat16, 5),
                .conv_w = common.makeFakeFacts(&.{ SUPPORTED_CONV_DIM, SUPPORTED_CONV_TAPS }, .bfloat16, 6),
                .a_log = common.makeFakeFacts(&.{SUPPORTED_HV}, .bfloat16, 7),
                .dt_bias = common.makeFakeFacts(&.{SUPPORTED_HV}, .bfloat16, 8),
                .q_scale = common.makeFakeFacts(&.{1}, .bfloat16, 9),
                .k_scale = common.makeFakeFacts(&.{1}, .bfloat16, 10),
                .y_out = common.makeFakeFacts(&.{ t, SUPPORTED_HV, SUPPORTED_DV }, .bfloat16, 11),
                .conv_out = common.makeFakeFacts(&.{ 1, SUPPORTED_CONV_STATE_ROWS, SUPPORTED_CONV_DIM }, .bfloat16, 12),
                .state_out = common.makeFakeFacts(&.{ MAX_BATCH, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .bfloat16, 13),
            });
        }
    }.facts;

    inline for (SERVED_TLS) |tl| {
        const v = try op_contract.validate(&DECODE_1DISP_SPLIT4_CONTRACT, .metal, &mk(tl), .{});
        try std.testing.expectEqual(tl, v.dims.tl);
        _ = try split4BundleForTl(tl);
        _ = try split4SmemBytesForTl(tl);
    }
    for ([_]usize{ 0, 2, 7, 9 }) |bad_t| {
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODE_1DISP_SPLIT4_CONTRACT, .metal, &mk(bad_t), .{}));
        try std.testing.expectError(error.InvalidShape, split4BundleForTl(@intCast(bad_t)));
    }
    var bad_alias = mk(1);
    bad_alias.set(.state_out, common.makeFakeFacts(&.{ MAX_BATCH, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .bfloat16, 5));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODE_1DISP_SPLIT4_CONTRACT, .metal, &bad_alias, .{}));

    var bad_align = mk(1);
    var yo_unaligned = common.makeFakeFacts(&.{ 1, SUPPORTED_HV, SUPPORTED_DV }, .bfloat16, 11);
    yo_unaligned.byte_offset = 2;
    bad_align.set(.y_out, yo_unaligned);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODE_1DISP_SPLIT4_CONTRACT, .metal, &bad_align, .{}));

    var dummy_enc: qs.Encoder = undefined;
    var tl1_pso: qs.Pipeline = undefined;
    tl1_pso.max_tg_threads = 1024;
    tl1_pso.simd_width = 32;
    tl1_pso.kernel_id = op_contract.kernelId((try split4BundleForTl(1)).fn_name_z);
    const tl8_spec: Decode1DispSplitStateSpec = .{
        .qkv = makeDummyTensor(&.{ 1, 8, graphs.SUPPORTED_QKV_STRIDE }, .bfloat16, 1),
        .a_in = makeDummyTensor(&.{ 1, 8, SUPPORTED_HV }, .bfloat16, 2),
        .b_in = makeDummyTensor(&.{ 1, 8, SUPPORTED_HV }, .bfloat16, 3),
        .conv_state = makeDummyTensor(&.{ 1, SUPPORTED_CONV_STATE_ROWS, SUPPORTED_CONV_DIM }, .bfloat16, 4),
        .state_in = makeDummyTensor(&.{ MAX_BATCH, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .bfloat16, 5),
        .conv_w = makeDummyTensor(&.{ SUPPORTED_CONV_DIM, SUPPORTED_CONV_TAPS }, .bfloat16, 6),
        .a_log = makeDummyTensor(&.{SUPPORTED_HV}, .bfloat16, 7),
        .dt_bias = makeDummyTensor(&.{SUPPORTED_HV}, .bfloat16, 8),
        .q_scale = makeDummyTensor(&.{1}, .bfloat16, 9),
        .k_scale = makeDummyTensor(&.{1}, .bfloat16, 10),
        .y_out = makeDummyTensor(&.{ 8, SUPPORTED_HV, SUPPORTED_DV }, .bfloat16, 11),
        .conv_out = makeDummyTensor(&.{ 1, SUPPORTED_CONV_STATE_ROWS, SUPPORTED_CONV_DIM }, .bfloat16, 12),
        .state_out = makeDummyTensor(&.{ MAX_BATCH, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .bfloat16, 13),
    };
    try std.testing.expectError(
        error.UnvalidatedDispatch,
        encodeDecode1DispSplitStateWithPso(&dummy_enc, tl1_pso, tl8_spec),
    );
}
