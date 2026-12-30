// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for the unified GDN KGDAG cores
//! (`Epic quicksilver-ai/qwen4#208` Slice 3a):
//!   1. `GdnNormGateUnifiedCore`:
//!      - `GdnOutBf16Store` (`gdn_norm_gate_unified_bf16`, oQ4e BF16 with strided `z_off`/`z_stride`)
//!      - `GdnOutFwht256RotStore` (`gdn_norm_gate_unified_fwht256_rot_bf16`, HINT8/HINT4L decode/verify)
//!      - `GdnOutFwht256QuantI8Rps{1,4}Store` (`gdn_norm_gate_unified_fwht256_quant_rps{1,4}_bf16`,
//!        HINT8/HINT4L prefill + generic)
//!   2. `GdnStepSplit4Core` (`DV_SPLIT = 4`, `Grid = (4, 32, B)` = `128 TGs`, `TG = (32, 8, 1)`):
//!      - `DecodeLinear`: HINT8/HINT4L BF16 (`TL in {1, 8}`; `.float32` state fails closed with `error.InvalidDType`, oQ4e uses 1-dispatch `GdnOq4eDecodeStepCore`)
//!      - `VerifyFusedAbLinear`: HINT8/HINT4L BF16 (`TL in 2..8`, read-only live state)
//!      - `VerifyFusedAbTree`: HINT8/HINT4L DFlash2 branching tree (`TL in 3..8`, 128 TGs, 0 allocas)
//!
//! All static-FC pipelines compile and bind exclusively through `@import("fc_pipeline")`.
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Callers MUST issue
//! `enc.memoryBarrierBuffers()` before inputs written earlier in the same encoder and after outputs
//! read downstream. The `*2Disp` helpers issue `enc.memoryBarrierBuffers()` between Stage 1
//! (`GdnStepSplit4Core`) and Stage 2 (`GdnNormGateUnifiedCore`).

const std = @import("std");
const qs = @import("quicksilver");
// Move-C layout rule: all `quickgroup_fusion` imports grouped in one block.
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const fc_pipeline = @import("fc_pipeline");
const decoder_hooks = @import("quant_decoder_hooks");
const graphs = @import("graphs.zig");
const unified = @import("unified_graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const NG_BF16_HEADS_PER_TG: u32 = 4;
pub const NG_BF16_TG_THREADS: u32 = SIMD_WIDTH * NG_BF16_HEADS_PER_TG; // 128
pub const NG_ROT_TG_THREADS: u32 = SIMD_WIDTH; // 32
pub const NG_QUANT_TG_THREADS: u32 = 256; // 8 SGs
pub const STEP_SPLIT4_TG_THREADS: u32 = 256; // (32, 8, 1)
pub const STEP_SPLIT4_DV_SPLIT: u32 = unified.STEP_SPLIT4_DV_SPLIT; // 4
pub const DECODE_1DISP_TL1_TG_THREADS: u32 = 1024; // (32, 32, 1)

pub const SUPPORTED_HK: u32 = graphs.SUPPORTED_HK; // 16
pub const SUPPORTED_HV: u32 = graphs.SUPPORTED_HV; // 32
pub const SUPPORTED_DK: u32 = graphs.SUPPORTED_DK; // 128
pub const SUPPORTED_DV: u32 = graphs.SUPPORTED_DV; // 128
pub const SUPPORTED_CONV_DIM: u32 = graphs.SUPPORTED_CONV_DIM; // 8192
pub const SUPPORTED_CONV_TAPS: u32 = graphs.SUPPORTED_CONV_TAPS; // 4
pub const SUPPORTED_CONV_STATE_ROWS: u32 = graphs.SUPPORTED_CONV_STATE_ROWS; // 3
pub const SUPPORTED_ROW_DIM: u32 = SUPPORTED_HV * SUPPORTED_DV; // 4096
pub const SUPPORTED_K_DIM: u32 = graphs.SUPPORTED_ROT_K; // 2048
pub const SUPPORTED_Z_OFF: u32 = graphs.SUPPORTED_Z_OFF; // 8192
pub const SUPPORTED_Z_STRIDE: u32 = graphs.SUPPORTED_Z_STRIDE; // 12288
pub const SUPPORTED_QKV_STRIDE: u32 = graphs.SUPPORTED_QKV_STRIDE; // 12288
pub const SUPPORTED_AB_STRIDE: u32 = graphs.SUPPORTED_AB_STRIDE; // 64
pub const SUPPORTED_A_OFF: u32 = graphs.SUPPORTED_A_OFF; // 0
pub const SUPPORTED_B_OFF: u32 = graphs.SUPPORTED_B_OFF; // 32
pub const MAX_FWHT_HV: u32 = 128; // 128 * 128 == 16384 (exact LUT bound for tnx_sign_mask8_lut)
pub const MAX_BATCH: u32 = 1;

pub const STEP_REDUCTION_ORDER: decoder_hooks.ReductionOrder = unified.STEP_REDUCTION_ORDER;
pub const STEP_MAX_TL: u32 = decoder_hooks.MAX_DECODE_VERIFY_M; // 8 (Rule 2: single owner in Slice 1)
pub const DEC_BF16_TLS = unified.DEC_BF16_TLS; // { 1, 8 }
pub const VER_LIN_BF16_TLS = unified.VER_LIN_BF16_TLS; // { 2..8 }
pub const VER_TREE_BF16_TLS = unified.VER_TREE_BF16_TLS; // { 3..8 }

pub fn isServedDecodeTl(tl: u32) bool {
    inline for (DEC_BF16_TLS) |t| if (t == tl) return true;
    return false;
}

pub fn isServedVerifyTl(tl: u32) bool {
    inline for (VER_LIN_BF16_TLS) |t| if (t == tl) return true;
    return false;
}

pub fn isServedTreeTl(tl: u32) bool {
    inline for (VER_TREE_BF16_TLS) |t| if (t == tl) return true;
    return false;
}

pub const SERVED_QS_STRIDES = [_]u32{ SUPPORTED_CONV_DIM, graphs.SUPPORTED_QKV_STRIDE };

pub const OutEpilogue = enum(u8) {
    bf16,
    fwht256_rot,
};

pub const DecodeDispatchRoute = enum(u8) {
    /// Single-dispatch 16-TG fused decode + NormGate + FWHT-256 (`TL == 1`, `.fwht256_rot`, 0 `y_out` scratch).
    decode_1disp_tl1_fwht256_rot,
    /// Two-dispatch 128-TG `GdnStepSplit4Core` + barrier + `GdnNormGateUnifiedCore` (`TL >= 2` or `.bf16`).
    step_split4_2disp,
};

pub const DecodeRoutePolicy = struct {
    route: DecodeDispatchRoute,
    /// True iff the route requires a caller-allocated `[TL, HV, DV]` BF16 intermediate `y_out` scratch buffer.
    needs_y_scratch: bool,
};

/// Single-owner GDN BF16 decode route policy read by dispatch, prewarm, and scratch planning.
/// Fails closed with `error.UnsupportedDecodeTl` for any unserved `tl` (never falls back silently).
pub fn selectDecodeRoute(tl: u32, epilogue: OutEpilogue) error{UnsupportedDecodeTl}!DecodeRoutePolicy {
    if (!isServedDecodeTl(tl)) return error.UnsupportedDecodeTl;
    if (tl == 1 and epilogue == .fwht256_rot) {
        return .{ .route = .decode_1disp_tl1_fwht256_rot, .needs_y_scratch = false };
    }
    return .{ .route = .step_split4_2disp, .needs_y_scratch = true };
}

/// Fail-closed check asserting `(tl, epilogue)` selects `GdnDecode1DispCore`, returning distinct
/// named errors for unserved/wrong TL (`error.UnsupportedDecodeTl`) vs wrong epilogue
/// (`error.UnsupportedDecodeEpilogue`).
pub fn requireDecode1DispTl1(tl: u32, epilogue: OutEpilogue) error{ UnsupportedDecodeTl, UnsupportedDecodeEpilogue }!void {
    const policy = try selectDecodeRoute(tl, epilogue);
    if (tl != 1) return error.UnsupportedDecodeTl;
    if (policy.route != .decode_1disp_tl1_fwht256_rot) return error.UnsupportedDecodeEpilogue;
}

fn isServedQsStride(qs_stride: u32) bool {
    inline for (SERVED_QS_STRIDES) |s| if (s == qs_stride) return true;
    return false;
}

fn isValidAbLayout(ab_stride: u32, a_off: u32, b_off: u32) bool {
    if (ab_stride == SUPPORTED_HV and a_off == 0 and b_off == 0) return true;
    if (ab_stride == graphs.SUPPORTED_AB_STRIDE and a_off == graphs.SUPPORTED_A_OFF and b_off == graphs.SUPPORTED_B_OFF) return true;
    return false;
}

fn extract2dOr3d(f: op_contract.ArgFacts) op_contract.Error!struct { rows: i32, cols: i32 } {
    if (f.ndim == 2) return .{ .rows = f.shape[0], .cols = f.shape[1] };
    if (f.ndim == 3 and f.shape[0] == 1) return .{ .rows = f.shape[1], .cols = f.shape[2] };
    return error.InvalidShape;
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

// ============================================================================
// 1A. GdnNormGateUnifiedCore — Mode 0: Direct BF16 Output (with strided z_buf!)
// ============================================================================

pub const NormGateUnifiedBf16Spec = struct {
    /// GDN output `[M, HV, D]` or `[1, M, HV, D]`, BF16, row-contiguous.
    y_in: qs.Tensor,
    /// Gate input `[M, z_stride]`, `[1, M, z_stride]`, or `[M, HV, D]`, BF16, row-contiguous.
    /// Supports both standalone `z` (`z_off=0, z_stride=HV*D`) and joined `qkvz` (`z_off=8192, z_stride=12288`).
    z_buf: qs.Tensor,
    /// Per-head RMSNorm weights `[D]`, BF16, row-contiguous.
    norm_w: qs.Tensor,
    /// Gated BF16 output `[M, HV, D]` or `[1, M, HV, D]`, BF16, row-contiguous, non-aliasing.
    y_out: qs.Tensor,
    /// Column offset into each row of `z_buf` (`0` for standalone `z`, `8192` for joined `qkvz`).
    z_off: u32 = 0,
    /// RMSNorm epsilon (`> 0`, finite; default `1e-6f`).
    eps: f32 = 1e-6,
};

pub const NormGateUnifiedBf16Arg = enum(u8) { y_in, z_buf, norm_w, y_out };

pub const NormGateUnifiedBf16Config = struct {
    z_off: u32 = 0,
    eps: f32 = 1e-6,
};

pub const NormGateUnifiedBf16Dims = struct {
    m_rows: u32,
    hv: u32,
    head_dim: u32,
    z_off: u32,
    z_stride: u32,
    eps_bits: u32,
};

fn extractMhvD(f: op_contract.ArgFacts) op_contract.Error!struct { m: i32, hv: i32, d: i32 } {
    if (f.ndim == 3) return .{ .m = f.shape[0], .hv = f.shape[1], .d = f.shape[2] };
    if (f.ndim == 4 and f.shape[0] == 1) return .{ .m = f.shape[1], .hv = f.shape[2], .d = f.shape[3] };
    return error.InvalidShape;
}

fn validateNormGateUnifiedBf16Dims(
    facts: *const op_contract.Facts(NormGateUnifiedBf16Arg),
    cfg: NormGateUnifiedBf16Config,
) op_contract.Error!op_contract.Need(NormGateUnifiedBf16Arg, NormGateUnifiedBf16Dims) {
    if (!std.math.isFinite(cfg.eps) or cfg.eps <= 0.0) return error.InvalidShape;
    const yf = facts.get(.y_in) orelse return error.InvalidShape;
    const zf = facts.get(.z_buf) orelse return error.InvalidShape;
    const wf = facts.get(.norm_w) orelse return error.InvalidShape;
    const of = facts.get(.y_out) orelse return error.InvalidShape;

    const yd = try extractMhvD(yf);
    const od = try extractMhvD(of);
    if (od.m != yd.m or od.hv != yd.hv or od.d != yd.d) return error.InvalidShape;
    if (wf.shape[0] != yd.d) return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(yd.m);
    const hv = try op_contract.checkedPosDimU32(yd.hv);
    const head_dim = try op_contract.checkedPosDimU32(yd.d);
    const row_dim_u64 = try op_contract.checkedMulU64(hv, head_dim);
    const row_dim: u32 = std.math.cast(u32, row_dim_u64) orelse return error.InvalidShape;

    var z_stride: u32 = 0;
    if (zf.ndim == 2) {
        if (zf.shape[0] != yd.m) return error.InvalidShape;
        z_stride = try op_contract.checkedPosDimU32(zf.shape[1]);
    } else if (zf.ndim == 3) {
        if (zf.shape[0] == 1 and zf.shape[1] == yd.m) {
            z_stride = try op_contract.checkedPosDimU32(zf.shape[2]);
        } else if (zf.shape[0] == yd.m and zf.shape[1] == yd.hv and zf.shape[2] == yd.d) {
            z_stride = row_dim;
        } else return error.InvalidShape;
    } else return error.InvalidShape;

    if (@as(u64, z_stride) < @as(u64, cfg.z_off) + row_dim_u64) return error.InvalidShape;

    // Fast 1-pass `vec<bfloat, 4>` path (`head_dim == 128`) requires 8-byte aligned offsets & 4-elem z strides.
    if (head_dim == 128) {
        if ((cfg.z_off & 3) != 0 or (z_stride & 3) != 0) return error.InvalidShape;
        if (!op_contract.isByteOffsetAligned(yf, 8) or
            !op_contract.isByteOffsetAligned(zf, 8) or
            !op_contract.isByteOffsetAligned(wf, 8) or
            !op_contract.isByteOffsetAligned(of, 8))
        {
            return error.InvalidShape;
        }
    }

    const y_total = try op_contract.checkedMulU64(m, row_dim);
    const z_total = try op_contract.checkedMulU64(m, z_stride);
    return .{
        .dims = .{
            .m_rows = m,
            .hv = hv,
            .head_dim = head_dim,
            .z_off = cfg.z_off,
            .z_stride = z_stride,
            .eps_bits = @bitCast(cfg.eps),
        },
        .elems = .init(.{
            .y_in = y_total,
            .z_buf = z_total,
            .norm_w = head_dim,
            .y_out = y_total,
        }),
    };
}

pub const NORM_GATE_UNIFIED_BF16_CONTRACT: op_contract.OpContract(
    NormGateUnifiedBf16Arg,
    common.Route,
    NormGateUnifiedBf16Config,
    NormGateUnifiedBf16Dims,
) = .{
    .args = .init(.{
        .y_in = roArg(op_contract.Rank.range(3, 4), DT_BF16),
        .z_buf = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .norm_w = roArg(op_contract.Rank.exact(1), DT_BF16),
        .y_out = woArg(op_contract.Rank.range(3, 4), DT_BF16),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.gdn_norm_gate_unified_bf16_metal_fn} }),
    .dims = validateNormGateUnifiedBf16Dims,
};

pub const NormGateUnifiedBf16FcKey = struct {
    hv: u32,
    head_dim: u32,
    z_off: u32,
    z_stride: u32,
    eps_bits: u32,
};

pub fn normGateUnifiedBf16Bundle() qs.KernelBundle {
    return .{
        .fn_name_z = fusion_gen.gdn_norm_gate_unified_bf16_metal_fn,
        .msl_source = fusion_gen.gdn_norm_gate_unified_bf16_metal_msl,
        .math_mode = fusion_gen.gdn_norm_gate_unified_bf16_metal_math_mode,
    };
}

pub fn buildNormGateUnifiedBf16FnConstants(key: NormGateUnifiedBf16FcKey) qs.Error!qs.FnConstants {
    const root = unified.graph_gdn_norm_gate_unified_bf16.single;
    comptime {
        if (fusion.params.hasFnConst(root, "m_rows")) {
            @compileError("GdnNormGateUnifiedCore must never mark m_rows as a function constant");
        }
    }
    var fc: qs.FnConstants = .none;
    try fusion.params.putFnConst(root, "hv", &fc, key.hv);
    try fusion.params.putFnConst(root, "head_dim", &fc, key.head_dim);
    try fusion.params.putFnConst(root, "z_off", &fc, key.z_off);
    try fusion.params.putFnConst(root, "z_stride", &fc, key.z_stride);
    try fusion.params.putFnConst(root, "eps_bits", &fc, key.eps_bits);
    return fc;
}

pub fn prewarmNormGateUnifiedBf16Fc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    key: NormGateUnifiedBf16FcKey,
) common.DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (key.hv == 0 or key.head_dim == 0) return error.InvalidShape;
    const row_dim = @as(u64, key.hv) * @as(u64, key.head_dim);
    if (@as(u64, key.z_stride) < @as(u64, key.z_off) + row_dim) return error.InvalidShape;
    if (key.head_dim == 128 and ((key.z_off & 3) != 0 or (key.z_stride & 3) != 0)) return error.InvalidShape;
    const eps: f32 = @bitCast(key.eps_bits);
    if (!std.math.isFinite(eps) or eps <= 0.0) return error.InvalidShape;
    const fc = try buildNormGateUnifiedBf16FnConstants(key);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, normGateUnifiedBf16Bundle(), &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < NG_BF16_TG_THREADS) return error.OccupancyFloorFailed;
    return pso;
}

fn dispatchNormGateUnifiedBf16(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    expected_fc: *const qs.FnConstants,
    v: anytype,
    spec: NormGateUnifiedBf16Spec,
) common.DispatchError!common.DispatchResult {
    const bundle = normGateUnifiedBf16Bundle();
    const root = unified.graph_gdn_norm_gate_unified_bf16.single;
    try fc_pipeline.bindChecked(enc, v.ticket(), bundle, pso, expected_fc, NG_BF16_TG_THREADS);
    const p: unified.NormGateUnifiedBf16Params = .{
        .m_rows = v.dims.m_rows,
        .hv = v.dims.hv,
        .head_dim = v.dims.head_dim,
        .z_off = v.dims.z_off,
        .z_stride = v.dims.z_stride,
        .eps_bits = v.dims.eps_bits,
    };
    const grid: [3]u32 = .{ common.ceilDiv(v.dims.hv, NG_BF16_HEADS_PER_TG), v.dims.m_rows, 1 };
    const tg: [3]u32 = .{ SIMD_WIDTH, NG_BF16_HEADS_PER_TG, 1 };
    try enc.setTensorReadOnly(spec.y_in, comptime common.bufSlot(root, "y_in"));
    try enc.setTensorReadOnly(spec.z_buf, comptime common.bufSlot(root, "z_buf"));
    try enc.setTensorReadOnly(spec.norm_w, comptime common.bufSlot(root, "norm_w"));
    try enc.setTensor(spec.y_out, comptime common.bufSlot(root, "y_out"));
    try enc.setValue(unified.NormGateUnifiedBf16Params, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 0,
        },
    };
}

pub fn encodeNormGateUnifiedBf16WithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    use_fc: bool,
    spec: NormGateUnifiedBf16Spec,
) common.DispatchError!common.DispatchResult {
    const facts: op_contract.Facts(NormGateUnifiedBf16Arg) = .init(.{
        .y_in = spec.y_in.facts(),
        .z_buf = spec.z_buf.facts(),
        .norm_w = spec.norm_w.facts(),
        .y_out = spec.y_out.facts(),
    });
    const v = try op_contract.validate(&NORM_GATE_UNIFIED_BF16_CONTRACT, .metal, &facts, .{
        .z_off = spec.z_off,
        .eps = spec.eps,
    });
    const fc = if (use_fc) try buildNormGateUnifiedBf16FnConstants(.{
        .hv = v.dims.hv,
        .head_dim = v.dims.head_dim,
        .z_off = v.dims.z_off,
        .z_stride = v.dims.z_stride,
        .eps_bits = v.dims.eps_bits,
    }) else qs.FnConstants.none;
    return dispatchNormGateUnifiedBf16(enc, pso, &fc, v, spec);
}

pub fn encodeNormGateUnifiedBf16(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: NormGateUnifiedBf16Spec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try fc_pipeline.compileStaticFc(dev, cache, normGateUnifiedBf16Bundle(), &qs.FnConstants.none);
    return encodeNormGateUnifiedBf16WithPso(enc, pso, false, spec);
}

pub fn encodeNormGateUnifiedBf16Fc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: NormGateUnifiedBf16Spec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(NormGateUnifiedBf16Arg) = .init(.{
        .y_in = spec.y_in.facts(),
        .z_buf = spec.z_buf.facts(),
        .norm_w = spec.norm_w.facts(),
        .y_out = spec.y_out.facts(),
    });
    const v = try op_contract.validate(&NORM_GATE_UNIFIED_BF16_CONTRACT, .metal, &facts, .{
        .z_off = spec.z_off,
        .eps = spec.eps,
    });
    const fc = try buildNormGateUnifiedBf16FnConstants(.{
        .hv = v.dims.hv,
        .head_dim = v.dims.head_dim,
        .z_off = v.dims.z_off,
        .z_stride = v.dims.z_stride,
        .eps_bits = v.dims.eps_bits,
    });
    const pso = try fc_pipeline.compileStaticFc(dev, cache, normGateUnifiedBf16Bundle(), &fc);
    return dispatchNormGateUnifiedBf16(enc, pso, &fc, v, spec);
}

// ============================================================================
// 1B. GdnNormGateUnifiedCore — Mode 1: FWHT-256 Rotated BF16 Output
// ============================================================================

pub const NormGateUnifiedRotSpec = struct {
    /// GDN output `[M, HV, 128]` or `[1, M, HV, 128]`, BF16, row-contiguous (`HV` even, `2..128`).
    y_in: qs.Tensor,
    /// Gate input `[M, z_stride]`, `[1, M, z_stride]`, or `[M, HV, 128]`, BF16, row-contiguous.
    z_buf: qs.Tensor,
    /// Per-head RMSNorm weights `[128]`, BF16, row-contiguous.
    norm_w: qs.Tensor,
    /// Rotated output `[M, HV * 128]`, BF16, row-contiguous, non-aliasing.
    x_rot_out: qs.Tensor,
    z_off: u32 = 0,
    eps: f32 = 1e-6,
};

pub const NormGateUnifiedRotArg = enum(u8) { y_in, z_buf, norm_w, x_rot };

pub const NormGateUnifiedRotConfig = struct {
    z_off: u32 = 0,
    eps: f32 = 1e-6,
};

pub const NormGateUnifiedRotDims = struct {
    m_rows: u32,
    hv: u32,
    z_off: u32,
    z_stride: u32,
    eps_bits: u32,
};

fn validateNormGateUnifiedRotDims(
    facts: *const op_contract.Facts(NormGateUnifiedRotArg),
    cfg: NormGateUnifiedRotConfig,
) op_contract.Error!op_contract.Need(NormGateUnifiedRotArg, NormGateUnifiedRotDims) {
    if (!std.math.isFinite(cfg.eps) or cfg.eps < 0.0) return error.InvalidShape;
    const yf = facts.get(.y_in) orelse return error.InvalidShape;
    const zf = facts.get(.z_buf) orelse return error.InvalidShape;
    const wf = facts.get(.norm_w) orelse return error.InvalidShape;
    const xf = facts.get(.x_rot) orelse return error.InvalidShape;

    const yd = try extractMhvD(yf);
    if (yd.d != SUPPORTED_DV) return error.InvalidShape;
    const m = try op_contract.checkedPosDimU32(yd.m);
    const hv = try op_contract.checkedPosDimU32(yd.hv);
    if (hv < 2 or (hv & 1) != 0 or hv > MAX_FWHT_HV) return error.InvalidShape;
    const row_dim: u32 = hv * SUPPORTED_DV;

    var z_stride: u32 = 0;
    if (zf.ndim == 2) {
        if (zf.shape[0] != yd.m) return error.InvalidShape;
        z_stride = try op_contract.checkedPosDimU32(zf.shape[1]);
    } else if (zf.ndim == 3) {
        if (zf.shape[0] == 1 and zf.shape[1] == yd.m) {
            z_stride = try op_contract.checkedPosDimU32(zf.shape[2]);
        } else if (zf.shape[0] == yd.m and zf.shape[1] == yd.hv and zf.shape[2] == SUPPORTED_DV) {
            z_stride = row_dim;
        } else return error.InvalidShape;
    } else return error.InvalidShape;

    if ((cfg.z_off & 3) != 0 or (z_stride & 3) != 0) return error.InvalidShape;
    if (@as(u64, z_stride) < @as(u64, cfg.z_off) + @as(u64, row_dim)) return error.InvalidShape;
    if (wf.shape[0] != SUPPORTED_DV) return error.InvalidShape;
    if (xf.shape[0] != yd.m or xf.shape[1] != @as(i32, @intCast(row_dim))) return error.InvalidShape;

    // `Fwht256RotEpilogue` -> `Bf16IdentityEpilogue::store8` writes 16-byte `uint4` vectors to `x_rot`.
    if (!op_contract.isByteOffsetAligned(yf, 8) or
        !op_contract.isByteOffsetAligned(zf, 8) or
        !op_contract.isByteOffsetAligned(wf, 8) or
        !op_contract.isByteOffsetAligned(xf, 16))
    {
        return error.InvalidShape;
    }

    const y_elems = try op_contract.checkedMulU64(m, row_dim);
    const z_elems = try op_contract.checkedMulU64(m, z_stride);
    return .{
        .dims = .{
            .m_rows = m,
            .hv = hv,
            .z_off = cfg.z_off,
            .z_stride = z_stride,
            .eps_bits = @bitCast(cfg.eps),
        },
        .elems = .init(.{
            .y_in = y_elems,
            .z_buf = z_elems,
            .norm_w = SUPPORTED_DV,
            .x_rot = y_elems,
        }),
    };
}

pub const NORM_GATE_UNIFIED_ROT_CONTRACT: op_contract.OpContract(
    NormGateUnifiedRotArg,
    common.Route,
    NormGateUnifiedRotConfig,
    NormGateUnifiedRotDims,
) = .{
    .args = .init(.{
        .y_in = roArg(op_contract.Rank.range(3, 4), DT_BF16),
        .z_buf = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .norm_w = roArg(op_contract.Rank.exact(1), DT_BF16),
        .x_rot = woArg(op_contract.Rank.exact(2), DT_BF16),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.gdn_norm_gate_unified_fwht256_rot_bf16_metal_fn} }),
    .dims = validateNormGateUnifiedRotDims,
};

pub const NormGateUnifiedRotFcKey = struct {
    hv: u32,
    z_off: u32,
    z_stride: u32,
    eps_bits: u32,
};

pub fn normGateUnifiedRotBundle() qs.KernelBundle {
    return .{
        .fn_name_z = fusion_gen.gdn_norm_gate_unified_fwht256_rot_bf16_metal_fn,
        .msl_source = fusion_gen.gdn_norm_gate_unified_fwht256_rot_bf16_metal_msl,
        .math_mode = fusion_gen.gdn_norm_gate_unified_fwht256_rot_bf16_metal_math_mode,
    };
}

pub fn buildNormGateUnifiedRotFnConstants(key: NormGateUnifiedRotFcKey) qs.Error!qs.FnConstants {
    const root = unified.graph_gdn_norm_gate_unified_fwht256_rot_bf16.single;
    var fc: qs.FnConstants = .none;
    try fusion.params.putFnConst(root, "hv", &fc, key.hv);
    try fusion.params.putFnConst(root, "z_off", &fc, key.z_off);
    try fusion.params.putFnConst(root, "z_stride", &fc, key.z_stride);
    try fusion.params.putFnConst(root, "eps_bits", &fc, key.eps_bits);
    return fc;
}

pub fn prewarmNormGateUnifiedRotFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    key: NormGateUnifiedRotFcKey,
) common.DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (key.hv < 2 or (key.hv & 1) != 0 or key.hv > MAX_FWHT_HV) return error.InvalidShape;
    if ((key.z_off & 3) != 0 or (key.z_stride & 3) != 0) return error.InvalidShape;
    if (@as(u64, key.z_stride) < @as(u64, key.z_off) + @as(u64, key.hv) * SUPPORTED_DV) return error.InvalidShape;
    const eps: f32 = @bitCast(key.eps_bits);
    if (!std.math.isFinite(eps) or eps < 0.0) return error.InvalidShape;
    const fc = try buildNormGateUnifiedRotFnConstants(key);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, normGateUnifiedRotBundle(), &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < NG_ROT_TG_THREADS) return error.OccupancyFloorFailed;
    return pso;
}

fn dispatchNormGateUnifiedRot(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    expected_fc: *const qs.FnConstants,
    v: anytype,
    spec: NormGateUnifiedRotSpec,
) common.DispatchError!common.DispatchResult {
    const bundle = normGateUnifiedRotBundle();
    const root = unified.graph_gdn_norm_gate_unified_fwht256_rot_bf16.single;
    try fc_pipeline.bindChecked(enc, v.ticket(), bundle, pso, expected_fc, NG_ROT_TG_THREADS);
    const p: unified.NormGateUnifiedRotParams = .{
        .m_rows = v.dims.m_rows,
        .hv = v.dims.hv,
        .z_off = v.dims.z_off,
        .z_stride = v.dims.z_stride,
        .eps_bits = v.dims.eps_bits,
    };
    const grid: [3]u32 = .{ v.dims.hv / 2, v.dims.m_rows, 1 };
    const tg: [3]u32 = .{ NG_ROT_TG_THREADS, 1, 1 };
    try enc.setTensorReadOnly(spec.y_in, comptime common.bufSlot(root, "y_in"));
    try enc.setTensorReadOnly(spec.z_buf, comptime common.bufSlot(root, "z_buf"));
    try enc.setTensorReadOnly(spec.norm_w, comptime common.bufSlot(root, "norm_w"));
    try enc.setTensor(spec.x_rot_out, comptime common.bufSlot(root, "x_rot"));
    try enc.setValue(unified.NormGateUnifiedRotParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 0,
        },
    };
}

pub fn encodeNormGateUnifiedRotWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    use_fc: bool,
    spec: NormGateUnifiedRotSpec,
) common.DispatchError!common.DispatchResult {
    const facts: op_contract.Facts(NormGateUnifiedRotArg) = .init(.{
        .y_in = spec.y_in.facts(),
        .z_buf = spec.z_buf.facts(),
        .norm_w = spec.norm_w.facts(),
        .x_rot = spec.x_rot_out.facts(),
    });
    const v = try op_contract.validate(&NORM_GATE_UNIFIED_ROT_CONTRACT, .metal, &facts, .{
        .z_off = spec.z_off,
        .eps = spec.eps,
    });
    const fc = if (use_fc) try buildNormGateUnifiedRotFnConstants(.{
        .hv = v.dims.hv,
        .z_off = v.dims.z_off,
        .z_stride = v.dims.z_stride,
        .eps_bits = v.dims.eps_bits,
    }) else qs.FnConstants.none;
    return dispatchNormGateUnifiedRot(enc, pso, &fc, v, spec);
}

pub fn encodeNormGateUnifiedRot(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: NormGateUnifiedRotSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try fc_pipeline.compileStaticFc(dev, cache, normGateUnifiedRotBundle(), &qs.FnConstants.none);
    return encodeNormGateUnifiedRotWithPso(enc, pso, false, spec);
}

pub fn encodeNormGateUnifiedRotFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: NormGateUnifiedRotSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(NormGateUnifiedRotArg) = .init(.{
        .y_in = spec.y_in.facts(),
        .z_buf = spec.z_buf.facts(),
        .norm_w = spec.norm_w.facts(),
        .x_rot = spec.x_rot_out.facts(),
    });
    const v = try op_contract.validate(&NORM_GATE_UNIFIED_ROT_CONTRACT, .metal, &facts, .{
        .z_off = spec.z_off,
        .eps = spec.eps,
    });
    const fc = try buildNormGateUnifiedRotFnConstants(.{
        .hv = v.dims.hv,
        .z_off = v.dims.z_off,
        .z_stride = v.dims.z_stride,
        .eps_bits = v.dims.eps_bits,
    });
    const pso = try fc_pipeline.compileStaticFc(dev, cache, normGateUnifiedRotBundle(), &fc);
    return dispatchNormGateUnifiedRot(enc, pso, &fc, v, spec);
}

// ============================================================================
// 1C. GdnNormGateUnifiedCore — Mode 2: FWHT-256 + B256F INT8 Quant Output
// ============================================================================

pub const NormGateUnifiedQuantSpec = struct {
    /// GDN output `[M, HV, 128]` or `[1, M, HV, 128]`, BF16, row-contiguous (`HV` even, `2..128`).
    y_in: qs.Tensor,
    /// Gate input `[M, z_stride]`, `[1, M, z_stride]`, or `[M, HV, 128]`, BF16, row-contiguous.
    z_buf: qs.Tensor,
    /// Per-head RMSNorm weights `[128]`, BF16, row-contiguous.
    norm_w: qs.Tensor,
    /// Quantized INT8 output `[M, HV * 128]`, INT8, row-contiguous, non-aliasing.
    xq_out: qs.Tensor,
    /// Block scales `[HV / 2, M]`, F32, row-contiguous, non-aliasing.
    xs_out: qs.Tensor,
    z_off: u32 = 0,
    eps: f32 = 1e-6,
    floor_s: f32 = 1e-20,
    /// Optional explicit rows-per-simdgroup (`1` or `4`); `null` selects `1` for `M < 64`, `4` for `M >= 64`.
    rows_per_sg_override: ?u32 = null,
};

pub const NormGateUnifiedQuantArg = enum(u8) { y_in, z_buf, norm_w, xq, xs };

pub const NormGateUnifiedQuantConfig = struct {
    z_off: u32 = 0,
    eps: f32 = 1e-6,
    floor_s: f32 = 1e-20,
    rows_per_sg_override: ?u32 = null,
};

pub const NormGateUnifiedQuantDims = struct {
    m_rows: u32,
    hv: u32,
    z_off: u32,
    z_stride: u32,
    eps_bits: u32,
    floor_s_bits: u32,
    rows_per_sg: u32,
};

fn validateNormGateUnifiedQuantDims(
    facts: *const op_contract.Facts(NormGateUnifiedQuantArg),
    cfg: NormGateUnifiedQuantConfig,
) op_contract.Error!op_contract.Need(NormGateUnifiedQuantArg, NormGateUnifiedQuantDims) {
    if (!std.math.isFinite(cfg.eps) or cfg.eps < 0.0) return error.InvalidShape;
    if (!std.math.isNormal(cfg.floor_s) or !(cfg.floor_s > 0.0)) return error.InvalidShape;

    const yf = facts.get(.y_in) orelse return error.InvalidShape;
    const zf = facts.get(.z_buf) orelse return error.InvalidShape;
    const wf = facts.get(.norm_w) orelse return error.InvalidShape;
    const xqf = facts.get(.xq) orelse return error.InvalidShape;
    const xsf = facts.get(.xs) orelse return error.InvalidShape;

    const yd = try extractMhvD(yf);
    if (yd.d != SUPPORTED_DV) return error.InvalidShape;
    const m = try op_contract.checkedPosDimU32(yd.m);
    const hv = try op_contract.checkedPosDimU32(yd.hv);
    if (hv < 2 or (hv & 1) != 0 or hv > MAX_FWHT_HV) return error.InvalidShape;
    const row_dim: u32 = hv * SUPPORTED_DV;
    const n_blk: u32 = hv / 2;

    const rps: u32 = if (cfg.rows_per_sg_override) |ov| blk: {
        if (ov != 1 and ov != 4) return error.InvalidShape;
        break :blk ov;
    } else if (m < 64) 1 else 4;

    var z_stride: u32 = 0;
    if (zf.ndim == 2) {
        if (zf.shape[0] != yd.m) return error.InvalidShape;
        z_stride = try op_contract.checkedPosDimU32(zf.shape[1]);
    } else if (zf.ndim == 3) {
        if (zf.shape[0] == 1 and zf.shape[1] == yd.m) {
            z_stride = try op_contract.checkedPosDimU32(zf.shape[2]);
        } else if (zf.shape[0] == yd.m and zf.shape[1] == yd.hv and zf.shape[2] == SUPPORTED_DV) {
            z_stride = row_dim;
        } else return error.InvalidShape;
    } else return error.InvalidShape;

    if ((cfg.z_off & 3) != 0 or (z_stride & 3) != 0) return error.InvalidShape;
    if (@as(u64, z_stride) < @as(u64, cfg.z_off) + @as(u64, row_dim)) return error.InvalidShape;
    if (wf.shape[0] != SUPPORTED_DV) return error.InvalidShape;
    if (xqf.shape[0] != yd.m or xqf.shape[1] != @as(i32, @intCast(row_dim))) return error.InvalidShape;
    if (xsf.shape[0] != @as(i32, @intCast(n_blk)) or xsf.shape[1] != yd.m) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(yf, 8) or
        !op_contract.isByteOffsetAligned(zf, 8) or
        !op_contract.isByteOffsetAligned(wf, 8) or
        !op_contract.isByteOffsetAligned(xqf, 8) or
        !op_contract.isByteOffsetAligned(xsf, 4))
    {
        return error.InvalidShape;
    }

    const y_elems = try op_contract.checkedMulU64(m, row_dim);
    const z_elems = try op_contract.checkedMulU64(m, z_stride);
    const xs_elems = try op_contract.checkedMulU64(n_blk, m);
    return .{
        .dims = .{
            .m_rows = m,
            .hv = hv,
            .z_off = cfg.z_off,
            .z_stride = z_stride,
            .eps_bits = @bitCast(cfg.eps),
            .floor_s_bits = @bitCast(cfg.floor_s),
            .rows_per_sg = rps,
        },
        .elems = .init(.{
            .y_in = y_elems,
            .z_buf = z_elems,
            .norm_w = SUPPORTED_DV,
            .xq = y_elems,
            .xs = xs_elems,
        }),
    };
}

pub const NORM_GATE_UNIFIED_QUANT_CONTRACT: op_contract.OpContract(
    NormGateUnifiedQuantArg,
    common.Route,
    NormGateUnifiedQuantConfig,
    NormGateUnifiedQuantDims,
) = .{
    .args = .init(.{
        .y_in = roArg(op_contract.Rank.range(3, 4), DT_BF16),
        .z_buf = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .norm_w = roArg(op_contract.Rank.exact(1), DT_BF16),
        .xq = woArg(op_contract.Rank.exact(2), DT_I8),
        .xs = woArg(op_contract.Rank.exact(2), DT_F32),
    }),
    .kernels = .init(.{ .metal = &.{
        fusion_gen.gdn_norm_gate_unified_fwht256_quant_rps1_bf16_metal_fn,
        fusion_gen.gdn_norm_gate_unified_fwht256_quant_rps4_bf16_metal_fn,
    } }),
    .dims = validateNormGateUnifiedQuantDims,
};

pub const NormGateUnifiedQuantFcKey = struct {
    hv: u32,
    z_off: u32,
    z_stride: u32,
    eps_bits: u32,
    floor_s_bits: u32,
    rows_per_sg: u32,
};

pub fn normGateUnifiedQuantBundle(rps: u32) op_contract.Error!qs.KernelBundle {
    return switch (rps) {
        1 => .{
            .fn_name_z = fusion_gen.gdn_norm_gate_unified_fwht256_quant_rps1_bf16_metal_fn,
            .msl_source = fusion_gen.gdn_norm_gate_unified_fwht256_quant_rps1_bf16_metal_msl,
            .math_mode = fusion_gen.gdn_norm_gate_unified_fwht256_quant_rps1_bf16_metal_math_mode,
        },
        4 => .{
            .fn_name_z = fusion_gen.gdn_norm_gate_unified_fwht256_quant_rps4_bf16_metal_fn,
            .msl_source = fusion_gen.gdn_norm_gate_unified_fwht256_quant_rps4_bf16_metal_msl,
            .math_mode = fusion_gen.gdn_norm_gate_unified_fwht256_quant_rps4_bf16_metal_math_mode,
        },
        else => error.InvalidShape,
    };
}

pub fn buildNormGateUnifiedQuantFnConstants(key: NormGateUnifiedQuantFcKey) qs.Error!qs.FnConstants {
    const root = unified.graph_gdn_norm_gate_unified_fwht256_quant_rps1_bf16.single;
    var fc: qs.FnConstants = .none;
    try fusion.params.putFnConst(root, "hv", &fc, key.hv);
    try fusion.params.putFnConst(root, "z_off", &fc, key.z_off);
    try fusion.params.putFnConst(root, "z_stride", &fc, key.z_stride);
    try fusion.params.putFnConst(root, "eps_bits", &fc, key.eps_bits);
    try fusion.params.putFnConst(root, "floor_s_bits", &fc, key.floor_s_bits);
    return fc;
}

pub fn prewarmNormGateUnifiedQuantFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    key: NormGateUnifiedQuantFcKey,
) common.DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (key.hv < 2 or (key.hv & 1) != 0 or key.hv > MAX_FWHT_HV) return error.InvalidShape;
    if ((key.z_off & 3) != 0 or (key.z_stride & 3) != 0) return error.InvalidShape;
    if (@as(u64, key.z_stride) < @as(u64, key.z_off) + @as(u64, key.hv) * SUPPORTED_DV) return error.InvalidShape;
    const eps: f32 = @bitCast(key.eps_bits);
    const floor_s: f32 = @bitCast(key.floor_s_bits);
    if (!std.math.isFinite(eps) or eps < 0.0 or !std.math.isNormal(floor_s) or !(floor_s > 0.0)) return error.InvalidShape;
    const bundle = try normGateUnifiedQuantBundle(key.rows_per_sg);
    const fc = try buildNormGateUnifiedQuantFnConstants(key);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, bundle, &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < NG_QUANT_TG_THREADS) return error.OccupancyFloorFailed;
    return pso;
}

fn dispatchNormGateUnifiedQuant(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    expected_fc: *const qs.FnConstants,
    v: anytype,
    spec: NormGateUnifiedQuantSpec,
) common.DispatchError!common.DispatchResult {
    comptime {
        const r1 = unified.graph_gdn_norm_gate_unified_fwht256_quant_rps1_bf16.single;
        const r4 = unified.graph_gdn_norm_gate_unified_fwht256_quant_rps4_bf16.single;
        for ([_][]const u8{ "y_in", "z_buf", "norm_w", "xq", "xs" }) |nm| {
            if (common.bufSlot(r1, nm) != common.bufSlot(r4, nm))
                @compileError("unified quant rps1/rps4 slot mismatch: " ++ nm);
        }
        if (common.paramsSlot(r1) != common.paramsSlot(r4))
            @compileError("unified quant rps1/rps4 params slot mismatch");
    }
    const bundle = try normGateUnifiedQuantBundle(v.dims.rows_per_sg);
    const root = unified.graph_gdn_norm_gate_unified_fwht256_quant_rps1_bf16.single;
    try fc_pipeline.bindChecked(enc, v.ticket(), bundle, pso, expected_fc, NG_QUANT_TG_THREADS);
    const p: unified.NormGateUnifiedQuantParams = .{
        .m_rows = v.dims.m_rows,
        .hv = v.dims.hv,
        .z_off = v.dims.z_off,
        .z_stride = v.dims.z_stride,
        .eps_bits = v.dims.eps_bits,
        .floor_s_bits = v.dims.floor_s_bits,
    };
    const grid: [3]u32 = .{ v.dims.hv / 2, common.ceilDiv(v.dims.m_rows, 8 * v.dims.rows_per_sg), 1 };
    const tg: [3]u32 = .{ NG_QUANT_TG_THREADS, 1, 1 };
    try enc.setTensorReadOnly(spec.y_in, comptime common.bufSlot(root, "y_in"));
    try enc.setTensorReadOnly(spec.z_buf, comptime common.bufSlot(root, "z_buf"));
    try enc.setTensorReadOnly(spec.norm_w, comptime common.bufSlot(root, "norm_w"));
    try enc.setTensor(spec.xq_out, comptime common.bufSlot(root, "xq"));
    try enc.setTensor(spec.xs_out, comptime common.bufSlot(root, "xs"));
    try enc.setValue(unified.NormGateUnifiedQuantParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 0,
        },
    };
}

pub fn encodeNormGateUnifiedQuant(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: NormGateUnifiedQuantSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(NormGateUnifiedQuantArg) = .init(.{
        .y_in = spec.y_in.facts(),
        .z_buf = spec.z_buf.facts(),
        .norm_w = spec.norm_w.facts(),
        .xq = spec.xq_out.facts(),
        .xs = spec.xs_out.facts(),
    });
    const v = try op_contract.validate(&NORM_GATE_UNIFIED_QUANT_CONTRACT, .metal, &facts, .{
        .z_off = spec.z_off,
        .eps = spec.eps,
        .floor_s = spec.floor_s,
        .rows_per_sg_override = spec.rows_per_sg_override,
    });
    const bundle = try normGateUnifiedQuantBundle(v.dims.rows_per_sg);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, bundle, &qs.FnConstants.none);
    return dispatchNormGateUnifiedQuant(enc, pso, &qs.FnConstants.none, v, spec);
}

pub fn encodeNormGateUnifiedQuantFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: NormGateUnifiedQuantSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(NormGateUnifiedQuantArg) = .init(.{
        .y_in = spec.y_in.facts(),
        .z_buf = spec.z_buf.facts(),
        .norm_w = spec.norm_w.facts(),
        .xq = spec.xq_out.facts(),
        .xs = spec.xs_out.facts(),
    });
    const v = try op_contract.validate(&NORM_GATE_UNIFIED_QUANT_CONTRACT, .metal, &facts, .{
        .z_off = spec.z_off,
        .eps = spec.eps,
        .floor_s = spec.floor_s,
        .rows_per_sg_override = spec.rows_per_sg_override,
    });
    const bundle = try normGateUnifiedQuantBundle(v.dims.rows_per_sg);
    const fc = try buildNormGateUnifiedQuantFnConstants(.{
        .hv = v.dims.hv,
        .z_off = v.dims.z_off,
        .z_stride = v.dims.z_stride,
        .eps_bits = v.dims.eps_bits,
        .floor_s_bits = v.dims.floor_s_bits,
        .rows_per_sg = v.dims.rows_per_sg,
    });
    const pso = try fc_pipeline.compileStaticFc(dev, cache, bundle, &fc);
    return dispatchNormGateUnifiedQuant(enc, pso, &fc, v, spec);
}

// ============================================================================
// 2A. GdnStepSplit4Core — Mode 0: DecodeLinear (HINT8/HINT4L BF16 + oQ4e F32)
// ============================================================================

pub const StepSplit4DecodeSpec = struct {
    qkv: qs.Tensor, // [T, qs_stride] or [1, T, qs_stride] bf16
    a_in: qs.Tensor, // [T, ab_stride] or [1, T, ab_stride] bf16
    b_in: qs.Tensor, // [T, ab_stride] or [1, T, ab_stride] bf16
    conv_state: qs.Tensor, // [3, 8192] or [1, 3, 8192] bf16
    state_in: qs.Tensor, // [1, 32, 128, 128] or [32, 128, 128] bf16 (HINT) or f32 (oQ4e)
    conv_w: qs.Tensor, // [8192, 4] bf16
    a_log: qs.Tensor, // [32] bf16
    dt_bias: qs.Tensor, // [32] bf16
    q_scale: qs.Tensor, // [1] or [] bf16
    k_scale: qs.Tensor, // [1] or [] bf16
    y_out: qs.Tensor, // [T, 32, 128] or [1, T, 32, 128] bf16 (8..64 KiB SLC scratch)
    conv_out: qs.Tensor, // [3, 8192] or [1, 3, 8192] bf16 (MUST be disjoint from conv_state)
    state_out: qs.Tensor, // [1, 32, 128, 128] or [32, 128, 128] same dtype as state_in (in-place allowed)
    a_off: u32 = 0,
    b_off: u32 = 0,
};

pub const StepSplit4Decode2DispSpec = struct {
    step: StepSplit4DecodeSpec,
    z_buf: qs.Tensor,
    norm_w: qs.Tensor,
    /// Stage 2 output: `[T, 32, 128]` for `.bf16` (oQ4e), `[T, 4096]` for `.fwht256_rot` (HINT8/HINT4L).
    out: qs.Tensor,
    epilogue: OutEpilogue,
    z_off: u32 = 0,
    eps: f32 = 1e-6,
};

pub const StepSplit4DecArg = enum(u8) {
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

pub const StepSplit4DecConfig = struct {
    a_off: u32 = 0,
    b_off: u32 = 0,
};

pub const StepSplit4DecDims = struct {
    batch: u32,
    tl: u32,
    state_dtype: qs.op_contract.DType,
    qs_stride: u32,
    ab_stride: u32,
    a_off: u32,
    b_off: u32,
};

pub fn stepDecBundle(state_dtype: qs.op_contract.DType, tl: u32) op_contract.Error!qs.KernelBundle {
    return switch (state_dtype) {
        .bfloat16 => switch (tl) {
            1 => .{
                .fn_name_z = fusion_gen.gdn_step_split4_dec_bf16_tl1_metal_fn,
                .msl_source = fusion_gen.gdn_step_split4_dec_bf16_tl1_metal_msl,
                .math_mode = fusion_gen.gdn_step_split4_dec_bf16_tl1_metal_math_mode,
            },
            8 => .{
                .fn_name_z = fusion_gen.gdn_step_split4_dec_bf16_tl8_metal_fn,
                .msl_source = fusion_gen.gdn_step_split4_dec_bf16_tl8_metal_msl,
                .math_mode = fusion_gen.gdn_step_split4_dec_bf16_tl8_metal_math_mode,
            },
            else => error.InvalidShape,
        },
        else => error.InvalidDType,
    };
}

pub fn stepDecSmemBytesRuntime(tl: u32) op_contract.Error!u32 {
    return switch (tl) {
        1 => unified.stepDecSmemBytes(1),
        2 => unified.stepDecSmemBytes(2),
        3 => unified.stepDecSmemBytes(3),
        4 => unified.stepDecSmemBytes(4),
        5 => unified.stepDecSmemBytes(5),
        6 => unified.stepDecSmemBytes(6),
        7 => unified.stepDecSmemBytes(7),
        8 => unified.stepDecSmemBytes(8),
        else => error.InvalidShape,
    };
}

fn validateStateShape(f: op_contract.ArgFacts) op_contract.Error!u32 {
    if (f.ndim == 3) {
        if (f.shape[0] != SUPPORTED_HV or f.shape[1] != SUPPORTED_DV or f.shape[2] != SUPPORTED_DK) return error.InvalidShape;
        return 1;
    }
    if (f.ndim == 4) {
        const b = try op_contract.checkedPosDimU32(f.shape[0]);
        if (b > MAX_BATCH) return error.InvalidShape;
        if (f.shape[1] != SUPPORTED_HV or f.shape[2] != SUPPORTED_DV or f.shape[3] != SUPPORTED_DK) return error.InvalidShape;
        return b;
    }
    return error.InvalidShape;
}

fn validateStepSplit4DecDims(
    facts: *const op_contract.Facts(StepSplit4DecArg),
    cfg: StepSplit4DecConfig,
) op_contract.Error!op_contract.Need(StepSplit4DecArg, StepSplit4DecDims) {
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

    const batch = try validateStateShape(si);
    const out_batch = try validateStateShape(so);
    if (out_batch != batch) return error.InvalidShape;
    if (si.dtype != so.dtype) return error.InvalidDType;

    const qkv_rc = try extract2dOr3d(qkv);
    const tl = try op_contract.checkedPosDimU32(qkv_rc.rows);
    // Validate exact served TL for this state dtype (Rule 2: strictly 1..8).
    _ = try stepDecBundle(si.dtype, tl);
    const qs_stride = try op_contract.checkedPosDimU32(qkv_rc.cols);
    if (!isServedQsStride(qs_stride)) return error.InvalidShape;

    const a_rc = try extract2dOr3d(ai);
    const b_rc = try extract2dOr3d(bi);
    if (a_rc.rows != qkv_rc.rows or b_rc.rows != qkv_rc.rows or a_rc.cols != b_rc.cols) return error.InvalidShape;
    const ab_stride = try op_contract.checkedPosDimU32(a_rc.cols);
    if (!isValidAbLayout(ab_stride, cfg.a_off, cfg.b_off)) return error.InvalidShape;

    const cs_rc = try extract2dOr3d(cs);
    const co_rc = try extract2dOr3d(co);
    if (cs_rc.rows != SUPPORTED_CONV_STATE_ROWS or cs_rc.cols != SUPPORTED_CONV_DIM) return error.InvalidShape;
    if (co_rc.rows != SUPPORTED_CONV_STATE_ROWS or co_rc.cols != SUPPORTED_CONV_DIM) return error.InvalidShape;

    const yd = try extractMhvD(yo);
    if (yd.m != qkv_rc.rows or yd.hv != SUPPORTED_HV or yd.d != SUPPORTED_DV) return error.InvalidShape;

    if (cw.shape[0] != SUPPORTED_CONV_DIM or cw.shape[1] != SUPPORTED_CONV_TAPS) return error.InvalidShape;
    if (al.shape[0] != SUPPORTED_HV or dtb.shape[0] != SUPPORTED_HV) return error.InvalidShape;
    if (qsc.ndim == 1 and qsc.shape[0] != 1) return error.InvalidShape;
    if (ksc.ndim == 1 and ksc.shape[0] != 1) return error.InvalidShape;

    const st_align: usize = if (si.dtype == .float32) 16 else 8;
    if (!op_contract.isByteOffsetAligned(qkv, 8) or
        !op_contract.isByteOffsetAligned(cs, 8) or
        !op_contract.isByteOffsetAligned(si, st_align) or
        !op_contract.isByteOffsetAligned(cw, 8) or
        !op_contract.isByteOffsetAligned(yo, 8) or
        !op_contract.isByteOffsetAligned(co, 8) or
        !op_contract.isByteOffsetAligned(so, st_align) or
        !op_contract.isByteOffsetAligned(ai, 2) or
        !op_contract.isByteOffsetAligned(bi, 2) or
        !op_contract.isByteOffsetAligned(al, 2) or
        !op_contract.isByteOffsetAligned(dtb, 2) or
        !op_contract.isByteOffsetAligned(qsc, 2) or
        !op_contract.isByteOffsetAligned(ksc, 2))
    {
        return error.InvalidShape;
    }

    const st_elems: u64 = @as(u64, SUPPORTED_HV) * SUPPORTED_DV * SUPPORTED_DK;
    const conv_elems: u64 = @as(u64, SUPPORTED_CONV_STATE_ROWS) * SUPPORTED_CONV_DIM;
    return .{
        .dims = .{
            .batch = batch,
            .tl = tl,
            .state_dtype = si.dtype,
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

pub const STEP_SPLIT4_DEC_CONTRACT: op_contract.OpContract(
    StepSplit4DecArg,
    common.Route,
    StepSplit4DecConfig,
    StepSplit4DecDims,
) = .{
    .args = .init(.{
        .qkv = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .a_in = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .b_in = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .conv_state = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .state_in = roArg(op_contract.Rank.range(3, 4), DT_BF16),
        .conv_w = roArg(op_contract.Rank.exact(2), DT_BF16),
        .a_log = roArg(op_contract.Rank.exact(1), DT_BF16),
        .dt_bias = roArg(op_contract.Rank.exact(1), DT_BF16),
        .q_scale = roArg(op_contract.Rank.range(0, 1), DT_BF16),
        .k_scale = roArg(op_contract.Rank.range(0, 1), DT_BF16),
        .y_out = woArg(op_contract.Rank.range(3, 4), DT_BF16),
        .conv_out = woArg(op_contract.Rank.range(2, 3), DT_BF16),
        // `state_out == state_in` is race-free in split4 (each TG owns disjoint `(dv_tile, hv_idx)`).
        .state_out = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.range(3, 4),
            .dtypes = DT_BF16,
            .dtype_as = @backingInt(StepSplit4DecArg.state_in),
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = @backingInt(StepSplit4DecArg.state_in),
        },
    }),
    .kernels = .init(.{ .metal = &.{
        fusion_gen.gdn_step_split4_dec_bf16_tl1_metal_fn,
        fusion_gen.gdn_step_split4_dec_bf16_tl8_metal_fn,
    } }),
    .dims = validateStepSplit4DecDims,
};

pub const StepSplit4DecFcKey = struct {
    state_dtype: qs.op_contract.DType,
    tl: u32,
    qs_stride: u32,
    ab_stride: u32,
    a_off: u32,
    b_off: u32,
};

pub fn buildStepSplit4DecFnConstants(key: StepSplit4DecFcKey) qs.Error!qs.FnConstants {
    const root = unified.graph_gdn_step_split4_dec_bf16_tl1.single;
    var fc: qs.FnConstants = .none;
    try fusion.params.putFnConst(root, "qs_stride", &fc, key.qs_stride);
    try fusion.params.putFnConst(root, "ab_stride", &fc, key.ab_stride);
    try fusion.params.putFnConst(root, "a_off", &fc, key.a_off);
    try fusion.params.putFnConst(root, "b_off", &fc, key.b_off);
    return fc;
}

pub fn prewarmStepSplit4DecFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    key: StepSplit4DecFcKey,
) common.DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (!isServedQsStride(key.qs_stride)) return error.InvalidShape;
    if (!isValidAbLayout(key.ab_stride, key.a_off, key.b_off)) return error.InvalidShape;
    const bundle = try stepDecBundle(key.state_dtype, key.tl);
    const fc = try buildStepSplit4DecFnConstants(key);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, bundle, &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < STEP_SPLIT4_TG_THREADS) return error.OccupancyFloorFailed;
    return pso;
}

fn dispatchStepSplit4Dec(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    expected_fc: *const qs.FnConstants,
    v: anytype,
    spec: StepSplit4DecodeSpec,
) common.DispatchError!common.DispatchResult {
    comptime {
        const r_ref = unified.graph_gdn_step_split4_dec_bf16_tl1.single;
        const r_other = unified.graph_gdn_step_split4_dec_bf16_tl8.single;
        for ([_][]const u8{
            "qkv",       "a_in",    "b_in",    "conv_state", "state_in", "conv_w",
            "a_log",     "dt_bias", "q_scale", "k_scale",    "y_out",    "conv_out",
            "state_out",
        }) |nm| {
            if (common.bufSlot(r_ref, nm) != common.bufSlot(r_other, nm))
                @compileError("step_split4_dec buffer slot mismatch: " ++ nm);
        }
        if (common.paramsSlot(r_ref) != common.paramsSlot(r_other))
            @compileError("step_split4_dec params slot mismatch");
    }
    const bundle = try stepDecBundle(v.dims.state_dtype, v.dims.tl);
    const root = unified.graph_gdn_step_split4_dec_bf16_tl1.single;
    try fc_pipeline.bindChecked(enc, v.ticket(), bundle, pso, expected_fc, STEP_SPLIT4_TG_THREADS);
    const p: unified.StepSplit4DecParams = .{
        .qs_stride = v.dims.qs_stride,
        .ab_stride = v.dims.ab_stride,
        .a_off = v.dims.a_off,
        .b_off = v.dims.b_off,
    };
    const grid: [3]u32 = .{ STEP_SPLIT4_DV_SPLIT, SUPPORTED_HV, v.dims.batch };
    const tg: [3]u32 = .{ SIMD_WIDTH, 8, 1 };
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
    try enc.setValue(unified.StepSplit4DecParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = try stepDecSmemBytesRuntime(v.dims.tl),
        },
    };
}

pub fn encodeStepSplit4DecodeWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    use_fc: bool,
    spec: StepSplit4DecodeSpec,
) common.DispatchError!common.DispatchResult {
    const facts: op_contract.Facts(StepSplit4DecArg) = .init(.{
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
    const v = try op_contract.validate(&STEP_SPLIT4_DEC_CONTRACT, .metal, &facts, .{
        .a_off = spec.a_off,
        .b_off = spec.b_off,
    });
    const fc = if (use_fc) try buildStepSplit4DecFnConstants(.{
        .state_dtype = v.dims.state_dtype,
        .tl = v.dims.tl,
        .qs_stride = v.dims.qs_stride,
        .ab_stride = v.dims.ab_stride,
        .a_off = v.dims.a_off,
        .b_off = v.dims.b_off,
    }) else qs.FnConstants.none;
    return dispatchStepSplit4Dec(enc, pso, &fc, v, spec);
}

pub fn encodeStepSplit4Decode(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: StepSplit4DecodeSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(StepSplit4DecArg) = .init(.{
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
    const v = try op_contract.validate(&STEP_SPLIT4_DEC_CONTRACT, .metal, &facts, .{
        .a_off = spec.a_off,
        .b_off = spec.b_off,
    });
    const bundle = try stepDecBundle(v.dims.state_dtype, v.dims.tl);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, bundle, &qs.FnConstants.none);
    return dispatchStepSplit4Dec(enc, pso, &qs.FnConstants.none, v, spec);
}

pub fn encodeStepSplit4DecodeFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: StepSplit4DecodeSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(StepSplit4DecArg) = .init(.{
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
    const v = try op_contract.validate(&STEP_SPLIT4_DEC_CONTRACT, .metal, &facts, .{
        .a_off = spec.a_off,
        .b_off = spec.b_off,
    });
    const bundle = try stepDecBundle(v.dims.state_dtype, v.dims.tl);
    const fc = try buildStepSplit4DecFnConstants(.{
        .state_dtype = v.dims.state_dtype,
        .tl = v.dims.tl,
        .qs_stride = v.dims.qs_stride,
        .ab_stride = v.dims.ab_stride,
        .a_off = v.dims.a_off,
        .b_off = v.dims.b_off,
    });
    const pso = try fc_pipeline.compileStaticFc(dev, cache, bundle, &fc);
    return dispatchStepSplit4Dec(enc, pso, &fc, v, spec);
}

fn compileAndCheckPso(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    bundle: qs.KernelBundle,
    fc: *const qs.FnConstants,
    min_tg_threads: u32,
) common.DispatchError!qs.Pipeline {
    const pso = try fc_pipeline.compileStaticFc(dev, cache, bundle, fc);
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.UnvalidatedDispatch;
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < min_tg_threads) return error.OccupancyFloorFailed;
    return pso;
}

/// Fail-closed 2-dispatch decode (`GdnStepSplit4Core` 128-TG -> barrier -> `GdnNormGateUnifiedCore`).
/// Validates BOTH Stage 1 and Stage 2 AND compiles + occupancy-checks BOTH PSOs BEFORE launching Stage 1.
pub fn encodeStepSplit4Decode2Disp(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: StepSplit4Decode2DispSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    // 1. Validate Stage 1 contract upfront.
    const f1: op_contract.Facts(StepSplit4DecArg) = .init(.{
        .qkv = spec.step.qkv.facts(),
        .a_in = spec.step.a_in.facts(),
        .b_in = spec.step.b_in.facts(),
        .conv_state = spec.step.conv_state.facts(),
        .state_in = spec.step.state_in.facts(),
        .conv_w = spec.step.conv_w.facts(),
        .a_log = spec.step.a_log.facts(),
        .dt_bias = spec.step.dt_bias.facts(),
        .q_scale = spec.step.q_scale.facts(),
        .k_scale = spec.step.k_scale.facts(),
        .y_out = spec.step.y_out.facts(),
        .conv_out = spec.step.conv_out.facts(),
        .state_out = spec.step.state_out.facts(),
    });
    const v1 = try op_contract.validate(&STEP_SPLIT4_DEC_CONTRACT, .metal, &f1, .{
        .a_off = spec.step.a_off,
        .b_off = spec.step.b_off,
    });
    const b1 = try stepDecBundle(v1.dims.state_dtype, v1.dims.tl);

    // 2. Validate Stage 2 contract AND compile + occupancy-check BOTH PSOs BEFORE launching Stage 1.
    switch (spec.epilogue) {
        .bf16 => {
            const f2: op_contract.Facts(NormGateUnifiedBf16Arg) = .init(.{
                .y_in = spec.step.y_out.facts(),
                .z_buf = spec.z_buf.facts(),
                .norm_w = spec.norm_w.facts(),
                .y_out = spec.out.facts(),
            });
            const v2 = try op_contract.validate(&NORM_GATE_UNIFIED_BF16_CONTRACT, .metal, &f2, .{
                .z_off = spec.z_off,
                .eps = spec.eps,
            });
            const pso1 = try compileAndCheckPso(dev, cache, b1, &qs.FnConstants.none, STEP_SPLIT4_TG_THREADS);
            const pso2 = try compileAndCheckPso(dev, cache, normGateUnifiedBf16Bundle(), &qs.FnConstants.none, NG_BF16_TG_THREADS);
            const res1 = try dispatchStepSplit4Dec(enc, pso1, &qs.FnConstants.none, v1, spec.step);
            enc.memoryBarrierBuffers();
            _ = try dispatchNormGateUnifiedBf16(enc, pso2, &qs.FnConstants.none, v2, .{
                .y_in = spec.step.y_out,
                .z_buf = spec.z_buf,
                .norm_w = spec.norm_w,
                .y_out = spec.out,
                .z_off = spec.z_off,
                .eps = spec.eps,
            });
            return res1;
        },
        .fwht256_rot => {
            const f2: op_contract.Facts(NormGateUnifiedRotArg) = .init(.{
                .y_in = spec.step.y_out.facts(),
                .z_buf = spec.z_buf.facts(),
                .norm_w = spec.norm_w.facts(),
                .x_rot = spec.out.facts(),
            });
            const v2 = try op_contract.validate(&NORM_GATE_UNIFIED_ROT_CONTRACT, .metal, &f2, .{
                .z_off = spec.z_off,
                .eps = spec.eps,
            });
            const pso1 = try compileAndCheckPso(dev, cache, b1, &qs.FnConstants.none, STEP_SPLIT4_TG_THREADS);
            const pso2 = try compileAndCheckPso(dev, cache, normGateUnifiedRotBundle(), &qs.FnConstants.none, NG_ROT_TG_THREADS);
            const res1 = try dispatchStepSplit4Dec(enc, pso1, &qs.FnConstants.none, v1, spec.step);
            enc.memoryBarrierBuffers();
            _ = try dispatchNormGateUnifiedRot(enc, pso2, &qs.FnConstants.none, v2, .{
                .y_in = spec.step.y_out,
                .z_buf = spec.z_buf,
                .norm_w = spec.norm_w,
                .x_rot_out = spec.out,
                .z_off = spec.z_off,
                .eps = spec.eps,
            });
            return res1;
        },
    }
}

// ============================================================================
// 2B. GdnStepSplit4Core — Mode 1: VerifyFusedAbLinear (TL=2..8, 128 TGs)
// ============================================================================

pub const StepSplit4VerifyLinearSpec = struct {
    qkv: qs.Tensor,
    x_in: qs.Tensor,
    w_ab: qs.Tensor,
    conv_state: qs.Tensor,
    state_in: qs.Tensor,
    conv_w: qs.Tensor,
    a_log: qs.Tensor,
    dt_bias: qs.Tensor,
    q_scale: qs.Tensor,
    k_scale: qs.Tensor,
    y_out: qs.Tensor,
    pk: qs.Tensor,
    pv: qs.Tensor,
    pg: qs.Tensor,
    conv_in: qs.Tensor,
    conv_out: qs.Tensor,
    state_out: qs.Tensor,
};

pub const StepSplit4VerifyLinear2DispSpec = struct {
    step: StepSplit4VerifyLinearSpec,
    z_buf: qs.Tensor,
    norm_w: qs.Tensor,
    x_rot: qs.Tensor,
    z_off: u32 = 0,
    eps: f32 = 1e-6,
};

pub const StepSplit4VerLinArg = enum(u8) {
    qkv,
    x_in,
    w_ab,
    conv_state,
    state_in,
    conv_w,
    a_log,
    dt_bias,
    q_scale,
    k_scale,
    y_out,
    pk,
    pv,
    pg,
    conv_in,
    conv_out,
    state_out,
};

pub const StepSplit4VerDims = struct {
    batch: u32,
    tl: u32,
    qs_stride: u32,
    k_dim: u32,
};

pub fn stepVerLinBundle(tl: u32) op_contract.Error!qs.KernelBundle {
    return switch (tl) {
        2 => .{ .fn_name_z = fusion_gen.gdn_step_split4_ver_lin_bf16_tl2_metal_fn, .msl_source = fusion_gen.gdn_step_split4_ver_lin_bf16_tl2_metal_msl, .math_mode = fusion_gen.gdn_step_split4_ver_lin_bf16_tl2_metal_math_mode },
        3 => .{ .fn_name_z = fusion_gen.gdn_step_split4_ver_lin_bf16_tl3_metal_fn, .msl_source = fusion_gen.gdn_step_split4_ver_lin_bf16_tl3_metal_msl, .math_mode = fusion_gen.gdn_step_split4_ver_lin_bf16_tl3_metal_math_mode },
        4 => .{ .fn_name_z = fusion_gen.gdn_step_split4_ver_lin_bf16_tl4_metal_fn, .msl_source = fusion_gen.gdn_step_split4_ver_lin_bf16_tl4_metal_msl, .math_mode = fusion_gen.gdn_step_split4_ver_lin_bf16_tl4_metal_math_mode },
        5 => .{ .fn_name_z = fusion_gen.gdn_step_split4_ver_lin_bf16_tl5_metal_fn, .msl_source = fusion_gen.gdn_step_split4_ver_lin_bf16_tl5_metal_msl, .math_mode = fusion_gen.gdn_step_split4_ver_lin_bf16_tl5_metal_math_mode },
        6 => .{ .fn_name_z = fusion_gen.gdn_step_split4_ver_lin_bf16_tl6_metal_fn, .msl_source = fusion_gen.gdn_step_split4_ver_lin_bf16_tl6_metal_msl, .math_mode = fusion_gen.gdn_step_split4_ver_lin_bf16_tl6_metal_math_mode },
        7 => .{ .fn_name_z = fusion_gen.gdn_step_split4_ver_lin_bf16_tl7_metal_fn, .msl_source = fusion_gen.gdn_step_split4_ver_lin_bf16_tl7_metal_msl, .math_mode = fusion_gen.gdn_step_split4_ver_lin_bf16_tl7_metal_math_mode },
        8 => .{ .fn_name_z = fusion_gen.gdn_step_split4_ver_lin_bf16_tl8_metal_fn, .msl_source = fusion_gen.gdn_step_split4_ver_lin_bf16_tl8_metal_msl, .math_mode = fusion_gen.gdn_step_split4_ver_lin_bf16_tl8_metal_math_mode },
        else => error.InvalidShape,
    };
}

pub fn stepVerSmemBytesRuntime(tl: u32) op_contract.Error!u32 {
    return switch (tl) {
        2 => unified.stepVerSmemBytes(2),
        3 => unified.stepVerSmemBytes(3),
        4 => unified.stepVerSmemBytes(4),
        5 => unified.stepVerSmemBytes(5),
        6 => unified.stepVerSmemBytes(6),
        7 => unified.stepVerSmemBytes(7),
        8 => unified.stepVerSmemBytes(8),
        else => error.InvalidShape,
    };
}

fn validateStepSplit4VerLinDims(
    facts: *const op_contract.Facts(StepSplit4VerLinArg),
    _: void,
) op_contract.Error!op_contract.Need(StepSplit4VerLinArg, StepSplit4VerDims) {
    const qkv = facts.get(.qkv) orelse return error.InvalidShape;
    const xi = facts.get(.x_in) orelse return error.InvalidShape;
    const wab = facts.get(.w_ab) orelse return error.InvalidShape;
    const cs = facts.get(.conv_state) orelse return error.InvalidShape;
    const si = facts.get(.state_in) orelse return error.InvalidShape;
    const cw = facts.get(.conv_w) orelse return error.InvalidShape;
    const al = facts.get(.a_log) orelse return error.InvalidShape;
    const dtb = facts.get(.dt_bias) orelse return error.InvalidShape;
    const qsc = facts.get(.q_scale) orelse return error.InvalidShape;
    const ksc = facts.get(.k_scale) orelse return error.InvalidShape;
    const yo = facts.get(.y_out) orelse return error.InvalidShape;
    const pk = facts.get(.pk) orelse return error.InvalidShape;
    const pv = facts.get(.pv) orelse return error.InvalidShape;
    const pg = facts.get(.pg) orelse return error.InvalidShape;
    const ci = facts.get(.conv_in) orelse return error.InvalidShape;
    const co = facts.get(.conv_out) orelse return error.InvalidShape;
    const so = facts.get(.state_out) orelse return error.InvalidShape;

    const batch = try validateStateShape(si);
    if ((try validateStateShape(so)) != batch) return error.InvalidShape;

    const qkv_rc = try extract2dOr3d(qkv);
    const tl = try op_contract.checkedPosDimU32(qkv_rc.rows);
    if (tl < 2 or tl > STEP_MAX_TL) return error.InvalidShape;
    const qs_stride = try op_contract.checkedPosDimU32(qkv_rc.cols);
    if (!isServedQsStride(qs_stride)) return error.InvalidShape;

    const x_rc = try extract2dOr3d(xi);
    if (x_rc.rows != qkv_rc.rows) return error.InvalidShape;
    const k_dim = try op_contract.checkedPosDimU32(x_rc.cols);
    if (k_dim != SUPPORTED_K_DIM) return error.InvalidShape;
    if (wab.shape[0] != @as(i32, @intCast(k_dim)) or wab.shape[1] != @as(i32, @intCast(2 * SUPPORTED_HV))) return error.InvalidShape;

    const cs_rc = try extract2dOr3d(cs);
    const co_rc = try extract2dOr3d(co);
    const ci_rc = try extract2dOr3d(ci);
    if (cs_rc.rows != SUPPORTED_CONV_STATE_ROWS or cs_rc.cols != SUPPORTED_CONV_DIM) return error.InvalidShape;
    if (co_rc.rows != SUPPORTED_CONV_STATE_ROWS or co_rc.cols != SUPPORTED_CONV_DIM) return error.InvalidShape;
    if (ci_rc.rows != @as(i32, @intCast(SUPPORTED_CONV_STATE_ROWS + tl)) or ci_rc.cols != SUPPORTED_CONV_DIM) return error.InvalidShape;

    const yd = try extractMhvD(yo);
    if (yd.m != qkv_rc.rows or yd.hv != SUPPORTED_HV or yd.d != SUPPORTED_DV) return error.InvalidShape;

    const pkd = try extractMhvD(pk);
    const pvd = try extractMhvD(pv);
    const pgd = try extractMhvD(pg);
    if (pkd.m != qkv_rc.rows or pkd.hv != SUPPORTED_HK or pkd.d != SUPPORTED_DK) return error.InvalidShape;
    if (pvd.m != qkv_rc.rows or pvd.hv != SUPPORTED_HV or pvd.d != SUPPORTED_DV) return error.InvalidShape;
    if (pgd.m != qkv_rc.rows or pgd.hv != SUPPORTED_HV or pgd.d != 2) return error.InvalidShape;

    if (cw.shape[0] != SUPPORTED_CONV_DIM or cw.shape[1] != SUPPORTED_CONV_TAPS) return error.InvalidShape;
    if (al.shape[0] != SUPPORTED_HV or dtb.shape[0] != SUPPORTED_HV) return error.InvalidShape;
    if (qsc.ndim == 1 and qsc.shape[0] != 1) return error.InvalidShape;
    if (ksc.ndim == 1 and ksc.shape[0] != 1) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(qkv, 8) or
        !op_contract.isByteOffsetAligned(xi, 16) or
        !op_contract.isByteOffsetAligned(wab, 8) or
        !op_contract.isByteOffsetAligned(cs, 8) or
        !op_contract.isByteOffsetAligned(si, 8) or
        !op_contract.isByteOffsetAligned(cw, 8) or
        !op_contract.isByteOffsetAligned(yo, 8) or
        !op_contract.isByteOffsetAligned(pk, 16) or
        !op_contract.isByteOffsetAligned(pv, 16) or
        !op_contract.isByteOffsetAligned(pg, 8) or
        !op_contract.isByteOffsetAligned(ci, 8) or
        !op_contract.isByteOffsetAligned(co, 8) or
        !op_contract.isByteOffsetAligned(so, 8))
    {
        return error.InvalidShape;
    }

    const st_elems: u64 = @as(u64, SUPPORTED_HV) * SUPPORTED_DV * SUPPORTED_DK;
    const conv_elems: u64 = @as(u64, SUPPORTED_CONV_STATE_ROWS) * SUPPORTED_CONV_DIM;
    return .{
        .dims = .{ .batch = batch, .tl = tl, .qs_stride = qs_stride, .k_dim = k_dim },
        .elems = .init(.{
            .qkv = try op_contract.checkedMulU64(tl, qs_stride),
            .x_in = try op_contract.checkedMulU64(tl, k_dim),
            .w_ab = @as(u64, k_dim) * 2 * SUPPORTED_HV,
            .conv_state = conv_elems,
            .state_in = st_elems,
            .conv_w = @as(u64, SUPPORTED_CONV_DIM) * SUPPORTED_CONV_TAPS,
            .a_log = SUPPORTED_HV,
            .dt_bias = SUPPORTED_HV,
            .q_scale = 1,
            .k_scale = 1,
            .y_out = try op_contract.checkedMulU64(tl, SUPPORTED_ROW_DIM),
            .pk = try op_contract.checkedMulU64(tl, SUPPORTED_HK * SUPPORTED_DK),
            .pv = try op_contract.checkedMulU64(tl, SUPPORTED_ROW_DIM),
            .pg = try op_contract.checkedMulU64(tl, SUPPORTED_HV * 2),
            .conv_in = try op_contract.checkedMulU64(SUPPORTED_CONV_STATE_ROWS + tl, SUPPORTED_CONV_DIM),
            .conv_out = conv_elems,
            .state_out = st_elems,
        }),
    };
}

pub const STEP_SPLIT4_VER_LIN_CONTRACT: op_contract.OpContract(
    StepSplit4VerLinArg,
    common.Route,
    void,
    StepSplit4VerDims,
) = .{
    .args = .init(.{
        .qkv = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .x_in = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .w_ab = roArg(op_contract.Rank.exact(2), DT_BF16),
        .conv_state = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .state_in = roArg(op_contract.Rank.range(3, 4), DT_BF16),
        .conv_w = roArg(op_contract.Rank.exact(2), DT_BF16),
        .a_log = roArg(op_contract.Rank.exact(1), DT_BF16),
        .dt_bias = roArg(op_contract.Rank.exact(1), DT_BF16),
        .q_scale = roArg(op_contract.Rank.range(0, 1), DT_BF16),
        .k_scale = roArg(op_contract.Rank.range(0, 1), DT_BF16),
        .y_out = woArg(op_contract.Rank.range(3, 4), DT_BF16),
        .pk = woArg(op_contract.Rank.range(3, 4), DT_F32),
        .pv = woArg(op_contract.Rank.range(3, 4), DT_F32),
        .pg = woArg(op_contract.Rank.range(3, 4), DT_F32),
        .conv_in = woArg(op_contract.Rank.range(2, 3), DT_BF16),
        .conv_out = woArg(op_contract.Rank.range(2, 3), DT_BF16),
        // Live state_in is strictly read-only in verify (no in_place_with).
        .state_out = woArg(op_contract.Rank.range(3, 4), DT_BF16),
    }),
    .kernels = .init(.{ .metal = &.{
        fusion_gen.gdn_step_split4_ver_lin_bf16_tl2_metal_fn,
        fusion_gen.gdn_step_split4_ver_lin_bf16_tl3_metal_fn,
        fusion_gen.gdn_step_split4_ver_lin_bf16_tl4_metal_fn,
        fusion_gen.gdn_step_split4_ver_lin_bf16_tl5_metal_fn,
        fusion_gen.gdn_step_split4_ver_lin_bf16_tl6_metal_fn,
        fusion_gen.gdn_step_split4_ver_lin_bf16_tl7_metal_fn,
        fusion_gen.gdn_step_split4_ver_lin_bf16_tl8_metal_fn,
    } }),
    .dims = validateStepSplit4VerLinDims,
};

fn verLinFacts(spec: StepSplit4VerifyLinearSpec) op_contract.Facts(StepSplit4VerLinArg) {
    return .init(.{
        .qkv = spec.qkv.facts(),
        .x_in = spec.x_in.facts(),
        .w_ab = spec.w_ab.facts(),
        .conv_state = spec.conv_state.facts(),
        .state_in = spec.state_in.facts(),
        .conv_w = spec.conv_w.facts(),
        .a_log = spec.a_log.facts(),
        .dt_bias = spec.dt_bias.facts(),
        .q_scale = spec.q_scale.facts(),
        .k_scale = spec.k_scale.facts(),
        .y_out = spec.y_out.facts(),
        .pk = spec.pk.facts(),
        .pv = spec.pv.facts(),
        .pg = spec.pg.facts(),
        .conv_in = spec.conv_in.facts(),
        .conv_out = spec.conv_out.facts(),
        .state_out = spec.state_out.facts(),
    });
}

fn dispatchStepSplit4VerifyLinear(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    v: anytype,
    spec: StepSplit4VerifyLinearSpec,
) common.DispatchError!common.DispatchResult {
    const bundle = try stepVerLinBundle(v.dims.tl);
    const root = unified.graph_gdn_step_split4_ver_lin_bf16_tl2.single;
    try fc_pipeline.bindChecked(enc, v.ticket(), bundle, pso, &qs.FnConstants.none, STEP_SPLIT4_TG_THREADS);
    const p: unified.StepSplit4VerParams = .{ .qs_stride = v.dims.qs_stride, .k_dim = v.dims.k_dim };
    const grid: [3]u32 = .{ STEP_SPLIT4_DV_SPLIT, SUPPORTED_HV, v.dims.batch };
    const tg: [3]u32 = .{ SIMD_WIDTH, 8, 1 };
    try enc.setTensorReadOnly(spec.qkv, comptime common.bufSlot(root, "qkv"));
    try enc.setTensorReadOnly(spec.x_in, comptime common.bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(spec.w_ab, comptime common.bufSlot(root, "w_ab"));
    try enc.setTensorReadOnly(spec.conv_state, comptime common.bufSlot(root, "conv_state"));
    try enc.setTensorReadOnly(spec.state_in, comptime common.bufSlot(root, "state_in"));
    try enc.setTensorReadOnly(spec.conv_w, comptime common.bufSlot(root, "conv_w"));
    try enc.setTensorReadOnly(spec.a_log, comptime common.bufSlot(root, "a_log"));
    try enc.setTensorReadOnly(spec.dt_bias, comptime common.bufSlot(root, "dt_bias"));
    try enc.setTensorReadOnly(spec.q_scale, comptime common.bufSlot(root, "q_scale"));
    try enc.setTensorReadOnly(spec.k_scale, comptime common.bufSlot(root, "k_scale"));
    try enc.setTensor(spec.y_out, comptime common.bufSlot(root, "y_out"));
    try enc.setTensor(spec.pk, comptime common.bufSlot(root, "pk"));
    try enc.setTensor(spec.pv, comptime common.bufSlot(root, "pv"));
    try enc.setTensor(spec.pg, comptime common.bufSlot(root, "pg"));
    try enc.setTensor(spec.conv_in, comptime common.bufSlot(root, "conv_in"));
    try enc.setTensor(spec.conv_out, comptime common.bufSlot(root, "conv_out"));
    try enc.setTensor(spec.state_out, comptime common.bufSlot(root, "state_out"));
    try enc.setValue(unified.StepSplit4VerParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = try stepVerSmemBytesRuntime(v.dims.tl),
        },
    };
}

pub fn encodeStepSplit4VerifyLinearWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: StepSplit4VerifyLinearSpec,
) common.DispatchError!common.DispatchResult {
    const facts = verLinFacts(spec);
    const v = try op_contract.validate(&STEP_SPLIT4_VER_LIN_CONTRACT, .metal, &facts, {});
    return dispatchStepSplit4VerifyLinear(enc, pso, v, spec);
}

pub fn encodeStepSplit4VerifyLinear(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: StepSplit4VerifyLinearSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts = verLinFacts(spec);
    const v = try op_contract.validate(&STEP_SPLIT4_VER_LIN_CONTRACT, .metal, &facts, {});
    const bundle = try stepVerLinBundle(v.dims.tl);
    const pso = try compileAndCheckPso(dev, cache, bundle, &qs.FnConstants.none, STEP_SPLIT4_TG_THREADS);
    return dispatchStepSplit4VerifyLinear(enc, pso, v, spec);
}

pub fn encodeStepSplit4VerifyLinear2Disp(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: StepSplit4VerifyLinear2DispSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    // Validate BOTH Stage 1 & Stage 2 AND compile + occupancy-check BOTH PSOs BEFORE launching Stage 1.
    const f1 = verLinFacts(spec.step);
    const v1 = try op_contract.validate(&STEP_SPLIT4_VER_LIN_CONTRACT, .metal, &f1, {});
    const f2: op_contract.Facts(NormGateUnifiedRotArg) = .init(.{
        .y_in = spec.step.y_out.facts(),
        .z_buf = spec.z_buf.facts(),
        .norm_w = spec.norm_w.facts(),
        .x_rot = spec.x_rot.facts(),
    });
    const v2 = try op_contract.validate(&NORM_GATE_UNIFIED_ROT_CONTRACT, .metal, &f2, .{
        .z_off = spec.z_off,
        .eps = spec.eps,
    });
    const b1 = try stepVerLinBundle(v1.dims.tl);
    const pso1 = try compileAndCheckPso(dev, cache, b1, &qs.FnConstants.none, STEP_SPLIT4_TG_THREADS);
    const pso2 = try compileAndCheckPso(dev, cache, normGateUnifiedRotBundle(), &qs.FnConstants.none, NG_ROT_TG_THREADS);

    const res1 = try dispatchStepSplit4VerifyLinear(enc, pso1, v1, spec.step);
    enc.memoryBarrierBuffers();
    _ = try dispatchNormGateUnifiedRot(enc, pso2, &qs.FnConstants.none, v2, .{
        .y_in = spec.step.y_out,
        .z_buf = spec.z_buf,
        .norm_w = spec.norm_w,
        .x_rot_out = spec.x_rot,
        .z_off = spec.z_off,
        .eps = spec.eps,
    });
    return res1;
}

// ============================================================================
// 2C. GdnStepSplit4Core — Mode 2: VerifyFusedAbTree (DFlash2 TL=3..8, 128 TGs!)
// ============================================================================

pub const StepSplit4VerifyTreeSpec = struct {
    qkv: qs.Tensor,
    x_in: qs.Tensor,
    w_ab: qs.Tensor,
    conv_state: qs.Tensor,
    state_in: qs.Tensor,
    conv_w: qs.Tensor,
    a_log: qs.Tensor,
    dt_bias: qs.Tensor,
    q_scale: qs.Tensor,
    k_scale: qs.Tensor,
    /// Tree metadata `[6 * TL]` i32: `parents[0..TL]` (parent idx), `parents[TL..5*TL]` (4 conv taps/tok),
    /// `parents[5*TL..6*TL]` (non-zero iff branch parent state must be saved).
    parents: qs.Tensor,
    y_out: qs.Tensor,
    pk: qs.Tensor,
    pv: qs.Tensor,
    pg: qs.Tensor,
    conv_in: qs.Tensor,
};

pub const StepSplit4VerifyTree2DispSpec = struct {
    step: StepSplit4VerifyTreeSpec,
    z_buf: qs.Tensor,
    norm_w: qs.Tensor,
    x_rot: qs.Tensor,
    z_off: u32 = 0,
    eps: f32 = 1e-6,
};

pub const StepSplit4VerTreeArg = enum(u8) {
    qkv,
    x_in,
    w_ab,
    conv_state,
    state_in,
    conv_w,
    a_log,
    dt_bias,
    q_scale,
    k_scale,
    parents,
    y_out,
    pk,
    pv,
    pg,
    conv_in,
};

pub fn stepVerTreeBundle(tl: u32) op_contract.Error!qs.KernelBundle {
    return switch (tl) {
        3 => .{ .fn_name_z = fusion_gen.gdn_step_split4_ver_tree_bf16_tl3_metal_fn, .msl_source = fusion_gen.gdn_step_split4_ver_tree_bf16_tl3_metal_msl, .math_mode = fusion_gen.gdn_step_split4_ver_tree_bf16_tl3_metal_math_mode },
        4 => .{ .fn_name_z = fusion_gen.gdn_step_split4_ver_tree_bf16_tl4_metal_fn, .msl_source = fusion_gen.gdn_step_split4_ver_tree_bf16_tl4_metal_msl, .math_mode = fusion_gen.gdn_step_split4_ver_tree_bf16_tl4_metal_math_mode },
        5 => .{ .fn_name_z = fusion_gen.gdn_step_split4_ver_tree_bf16_tl5_metal_fn, .msl_source = fusion_gen.gdn_step_split4_ver_tree_bf16_tl5_metal_msl, .math_mode = fusion_gen.gdn_step_split4_ver_tree_bf16_tl5_metal_math_mode },
        6 => .{ .fn_name_z = fusion_gen.gdn_step_split4_ver_tree_bf16_tl6_metal_fn, .msl_source = fusion_gen.gdn_step_split4_ver_tree_bf16_tl6_metal_msl, .math_mode = fusion_gen.gdn_step_split4_ver_tree_bf16_tl6_metal_math_mode },
        7 => .{ .fn_name_z = fusion_gen.gdn_step_split4_ver_tree_bf16_tl7_metal_fn, .msl_source = fusion_gen.gdn_step_split4_ver_tree_bf16_tl7_metal_msl, .math_mode = fusion_gen.gdn_step_split4_ver_tree_bf16_tl7_metal_math_mode },
        8 => .{ .fn_name_z = fusion_gen.gdn_step_split4_ver_tree_bf16_tl8_metal_fn, .msl_source = fusion_gen.gdn_step_split4_ver_tree_bf16_tl8_metal_msl, .math_mode = fusion_gen.gdn_step_split4_ver_tree_bf16_tl8_metal_math_mode },
        else => error.InvalidShape,
    };
}

fn validateStepSplit4VerTreeDims(
    facts: *const op_contract.Facts(StepSplit4VerTreeArg),
    _: void,
) op_contract.Error!op_contract.Need(StepSplit4VerTreeArg, StepSplit4VerDims) {
    const qkv = facts.get(.qkv) orelse return error.InvalidShape;
    const xi = facts.get(.x_in) orelse return error.InvalidShape;
    const wab = facts.get(.w_ab) orelse return error.InvalidShape;
    const cs = facts.get(.conv_state) orelse return error.InvalidShape;
    const si = facts.get(.state_in) orelse return error.InvalidShape;
    const cw = facts.get(.conv_w) orelse return error.InvalidShape;
    const al = facts.get(.a_log) orelse return error.InvalidShape;
    const dtb = facts.get(.dt_bias) orelse return error.InvalidShape;
    const qsc = facts.get(.q_scale) orelse return error.InvalidShape;
    const ksc = facts.get(.k_scale) orelse return error.InvalidShape;
    const par = facts.get(.parents) orelse return error.InvalidShape;
    const yo = facts.get(.y_out) orelse return error.InvalidShape;
    const pk = facts.get(.pk) orelse return error.InvalidShape;
    const pv = facts.get(.pv) orelse return error.InvalidShape;
    const pg = facts.get(.pg) orelse return error.InvalidShape;
    const ci = facts.get(.conv_in) orelse return error.InvalidShape;

    const batch = try validateStateShape(si);
    const qkv_rc = try extract2dOr3d(qkv);
    const tl = try op_contract.checkedPosDimU32(qkv_rc.rows);
    // Rule 2: strictly TL in 3..8 (zero unreachable 9..16 widths).
    if (tl < 3 or tl > STEP_MAX_TL) return error.InvalidShape;
    const qs_stride = try op_contract.checkedPosDimU32(qkv_rc.cols);
    if (!isServedQsStride(qs_stride)) return error.InvalidShape;

    const x_rc = try extract2dOr3d(xi);
    if (x_rc.rows != qkv_rc.rows) return error.InvalidShape;
    const k_dim = try op_contract.checkedPosDimU32(x_rc.cols);
    if (k_dim != SUPPORTED_K_DIM) return error.InvalidShape;
    if (wab.shape[0] != @as(i32, @intCast(k_dim)) or wab.shape[1] != @as(i32, @intCast(2 * SUPPORTED_HV))) return error.InvalidShape;

    const cs_rc = try extract2dOr3d(cs);
    const ci_rc = try extract2dOr3d(ci);
    if (cs_rc.rows != SUPPORTED_CONV_STATE_ROWS or cs_rc.cols != SUPPORTED_CONV_DIM) return error.InvalidShape;
    if (ci_rc.rows != @as(i32, @intCast(SUPPORTED_CONV_STATE_ROWS + tl)) or ci_rc.cols != SUPPORTED_CONV_DIM) return error.InvalidShape;

    if (par.shape[0] != @as(i32, @intCast(6 * tl))) return error.InvalidShape;

    const yd = try extractMhvD(yo);
    if (yd.m != qkv_rc.rows or yd.hv != SUPPORTED_HV or yd.d != SUPPORTED_DV) return error.InvalidShape;

    const pkd = try extractMhvD(pk);
    const pvd = try extractMhvD(pv);
    const pgd = try extractMhvD(pg);
    if (pkd.m != qkv_rc.rows or pkd.hv != SUPPORTED_HK or pkd.d != SUPPORTED_DK) return error.InvalidShape;
    if (pvd.m != qkv_rc.rows or pvd.hv != SUPPORTED_HV or pvd.d != SUPPORTED_DV) return error.InvalidShape;
    if (pgd.m != qkv_rc.rows or pgd.hv != SUPPORTED_HV or pgd.d != 2) return error.InvalidShape;

    if (cw.shape[0] != SUPPORTED_CONV_DIM or cw.shape[1] != SUPPORTED_CONV_TAPS) return error.InvalidShape;
    if (al.shape[0] != SUPPORTED_HV or dtb.shape[0] != SUPPORTED_HV) return error.InvalidShape;
    if (qsc.ndim == 1 and qsc.shape[0] != 1) return error.InvalidShape;
    if (ksc.ndim == 1 and ksc.shape[0] != 1) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(qkv, 8) or
        !op_contract.isByteOffsetAligned(xi, 16) or
        !op_contract.isByteOffsetAligned(wab, 8) or
        !op_contract.isByteOffsetAligned(cs, 8) or
        !op_contract.isByteOffsetAligned(si, 8) or
        !op_contract.isByteOffsetAligned(cw, 8) or
        !op_contract.isByteOffsetAligned(par, 4) or
        !op_contract.isByteOffsetAligned(yo, 8) or
        !op_contract.isByteOffsetAligned(pk, 16) or
        !op_contract.isByteOffsetAligned(pv, 16) or
        !op_contract.isByteOffsetAligned(pg, 8) or
        !op_contract.isByteOffsetAligned(ci, 8))
    {
        return error.InvalidShape;
    }

    const st_elems: u64 = @as(u64, SUPPORTED_HV) * SUPPORTED_DV * SUPPORTED_DK;
    const conv_elems: u64 = @as(u64, SUPPORTED_CONV_STATE_ROWS) * SUPPORTED_CONV_DIM;
    return .{
        .dims = .{ .batch = batch, .tl = tl, .qs_stride = qs_stride, .k_dim = k_dim },
        .elems = .init(.{
            .qkv = try op_contract.checkedMulU64(tl, qs_stride),
            .x_in = try op_contract.checkedMulU64(tl, k_dim),
            .w_ab = @as(u64, k_dim) * 2 * SUPPORTED_HV,
            .conv_state = conv_elems,
            .state_in = st_elems,
            .conv_w = @as(u64, SUPPORTED_CONV_DIM) * SUPPORTED_CONV_TAPS,
            .a_log = SUPPORTED_HV,
            .dt_bias = SUPPORTED_HV,
            .q_scale = 1,
            .k_scale = 1,
            .parents = 6 * tl,
            .y_out = try op_contract.checkedMulU64(tl, SUPPORTED_ROW_DIM),
            .pk = try op_contract.checkedMulU64(tl, SUPPORTED_HK * SUPPORTED_DK),
            .pv = try op_contract.checkedMulU64(tl, SUPPORTED_ROW_DIM),
            .pg = try op_contract.checkedMulU64(tl, SUPPORTED_HV * 2),
            .conv_in = try op_contract.checkedMulU64(SUPPORTED_CONV_STATE_ROWS + tl, SUPPORTED_CONV_DIM),
        }),
    };
}

pub const STEP_SPLIT4_VER_TREE_CONTRACT: op_contract.OpContract(
    StepSplit4VerTreeArg,
    common.Route,
    void,
    StepSplit4VerDims,
) = .{
    .args = .init(.{
        .qkv = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .x_in = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .w_ab = roArg(op_contract.Rank.exact(2), DT_BF16),
        .conv_state = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .state_in = roArg(op_contract.Rank.range(3, 4), DT_BF16),
        .conv_w = roArg(op_contract.Rank.exact(2), DT_BF16),
        .a_log = roArg(op_contract.Rank.exact(1), DT_BF16),
        .dt_bias = roArg(op_contract.Rank.exact(1), DT_BF16),
        .q_scale = roArg(op_contract.Rank.range(0, 1), DT_BF16),
        .k_scale = roArg(op_contract.Rank.range(0, 1), DT_BF16),
        .parents = roArg(op_contract.Rank.exact(1), DT_I32),
        .y_out = woArg(op_contract.Rank.range(3, 4), DT_BF16),
        .pk = woArg(op_contract.Rank.range(3, 4), DT_F32),
        .pv = woArg(op_contract.Rank.range(3, 4), DT_F32),
        .pg = woArg(op_contract.Rank.range(3, 4), DT_F32),
        .conv_in = woArg(op_contract.Rank.range(2, 3), DT_BF16),
    }),
    .kernels = .init(.{ .metal = &.{
        fusion_gen.gdn_step_split4_ver_tree_bf16_tl3_metal_fn,
        fusion_gen.gdn_step_split4_ver_tree_bf16_tl4_metal_fn,
        fusion_gen.gdn_step_split4_ver_tree_bf16_tl5_metal_fn,
        fusion_gen.gdn_step_split4_ver_tree_bf16_tl6_metal_fn,
        fusion_gen.gdn_step_split4_ver_tree_bf16_tl7_metal_fn,
        fusion_gen.gdn_step_split4_ver_tree_bf16_tl8_metal_fn,
    } }),
    .dims = validateStepSplit4VerTreeDims,
};

fn verTreeFacts(spec: StepSplit4VerifyTreeSpec) op_contract.Facts(StepSplit4VerTreeArg) {
    return .init(.{
        .qkv = spec.qkv.facts(),
        .x_in = spec.x_in.facts(),
        .w_ab = spec.w_ab.facts(),
        .conv_state = spec.conv_state.facts(),
        .state_in = spec.state_in.facts(),
        .conv_w = spec.conv_w.facts(),
        .a_log = spec.a_log.facts(),
        .dt_bias = spec.dt_bias.facts(),
        .q_scale = spec.q_scale.facts(),
        .k_scale = spec.k_scale.facts(),
        .parents = spec.parents.facts(),
        .y_out = spec.y_out.facts(),
        .pk = spec.pk.facts(),
        .pv = spec.pv.facts(),
        .pg = spec.pg.facts(),
        .conv_in = spec.conv_in.facts(),
    });
}

fn dispatchStepSplit4VerifyTree(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    v: anytype,
    spec: StepSplit4VerifyTreeSpec,
) common.DispatchError!common.DispatchResult {
    const bundle = try stepVerTreeBundle(v.dims.tl);
    const root = unified.graph_gdn_step_split4_ver_tree_bf16_tl3.single;
    try fc_pipeline.bindChecked(enc, v.ticket(), bundle, pso, &qs.FnConstants.none, STEP_SPLIT4_TG_THREADS);
    const p: unified.StepSplit4VerParams = .{ .qs_stride = v.dims.qs_stride, .k_dim = v.dims.k_dim };
    const grid: [3]u32 = .{ STEP_SPLIT4_DV_SPLIT, SUPPORTED_HV, v.dims.batch };
    const tg: [3]u32 = .{ SIMD_WIDTH, 8, 1 };
    try enc.setTensorReadOnly(spec.qkv, comptime common.bufSlot(root, "qkv"));
    try enc.setTensorReadOnly(spec.x_in, comptime common.bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(spec.w_ab, comptime common.bufSlot(root, "w_ab"));
    try enc.setTensorReadOnly(spec.conv_state, comptime common.bufSlot(root, "conv_state"));
    try enc.setTensorReadOnly(spec.state_in, comptime common.bufSlot(root, "state_in"));
    try enc.setTensorReadOnly(spec.conv_w, comptime common.bufSlot(root, "conv_w"));
    try enc.setTensorReadOnly(spec.a_log, comptime common.bufSlot(root, "a_log"));
    try enc.setTensorReadOnly(spec.dt_bias, comptime common.bufSlot(root, "dt_bias"));
    try enc.setTensorReadOnly(spec.q_scale, comptime common.bufSlot(root, "q_scale"));
    try enc.setTensorReadOnly(spec.k_scale, comptime common.bufSlot(root, "k_scale"));
    try enc.setTensorReadOnly(spec.parents, comptime common.bufSlot(root, "parents"));
    try enc.setTensor(spec.y_out, comptime common.bufSlot(root, "y_out"));
    try enc.setTensor(spec.pk, comptime common.bufSlot(root, "pk"));
    try enc.setTensor(spec.pv, comptime common.bufSlot(root, "pv"));
    try enc.setTensor(spec.pg, comptime common.bufSlot(root, "pg"));
    try enc.setTensor(spec.conv_in, comptime common.bufSlot(root, "conv_in"));
    try enc.setValue(unified.StepSplit4VerParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = try stepVerSmemBytesRuntime(v.dims.tl),
        },
    };
}

pub fn encodeStepSplit4VerifyTreeWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: StepSplit4VerifyTreeSpec,
) common.DispatchError!common.DispatchResult {
    const facts = verTreeFacts(spec);
    const v = try op_contract.validate(&STEP_SPLIT4_VER_TREE_CONTRACT, .metal, &facts, {});
    return dispatchStepSplit4VerifyTree(enc, pso, v, spec);
}

pub fn encodeStepSplit4VerifyTree(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: StepSplit4VerifyTreeSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts = verTreeFacts(spec);
    const v = try op_contract.validate(&STEP_SPLIT4_VER_TREE_CONTRACT, .metal, &facts, {});
    const bundle = try stepVerTreeBundle(v.dims.tl);
    const pso = try compileAndCheckPso(dev, cache, bundle, &qs.FnConstants.none, STEP_SPLIT4_TG_THREADS);
    return dispatchStepSplit4VerifyTree(enc, pso, v, spec);
}

pub fn encodeStepSplit4VerifyTree2Disp(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: StepSplit4VerifyTree2DispSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    // Validate BOTH Stage 1 & Stage 2 AND compile + occupancy-check BOTH PSOs BEFORE launching Stage 1.
    const f1 = verTreeFacts(spec.step);
    const v1 = try op_contract.validate(&STEP_SPLIT4_VER_TREE_CONTRACT, .metal, &f1, {});
    const f2: op_contract.Facts(NormGateUnifiedRotArg) = .init(.{
        .y_in = spec.step.y_out.facts(),
        .z_buf = spec.z_buf.facts(),
        .norm_w = spec.norm_w.facts(),
        .x_rot = spec.x_rot.facts(),
    });
    const v2 = try op_contract.validate(&NORM_GATE_UNIFIED_ROT_CONTRACT, .metal, &f2, .{
        .z_off = spec.z_off,
        .eps = spec.eps,
    });
    const b1 = try stepVerTreeBundle(v1.dims.tl);
    const pso1 = try compileAndCheckPso(dev, cache, b1, &qs.FnConstants.none, STEP_SPLIT4_TG_THREADS);
    const pso2 = try compileAndCheckPso(dev, cache, normGateUnifiedRotBundle(), &qs.FnConstants.none, NG_ROT_TG_THREADS);

    const res1 = try dispatchStepSplit4VerifyTree(enc, pso1, v1, spec.step);
    enc.memoryBarrierBuffers();
    _ = try dispatchNormGateUnifiedRot(enc, pso2, &qs.FnConstants.none, v2, .{
        .y_in = spec.step.y_out,
        .z_buf = spec.z_buf,
        .norm_w = spec.norm_w,
        .x_rot_out = spec.x_rot,
        .z_off = spec.z_off,
        .eps = spec.eps,
    });
    return res1;
}

// ============================================================================
// 2D. GdnDecode1DispCore — TL == 1 Single-Dispatch Fused Decode + FWHT-256
// ============================================================================

pub const Decode1DispTl1Spec = struct {
    /// QKV or joined QKVZ `[1, QS]` or `[1, 1, QS]`, BF16, row-contiguous (`QS` in `{8192, 12288}`).
    qkv: qs.Tensor,
    /// `a_in` `[1, AB]` or `[1, 1, AB]`, BF16, row-contiguous.
    a_in: qs.Tensor,
    /// `b_in` `[1, AB]` or `[1, 1, AB]`, BF16, row-contiguous (may alias `a_in`).
    b_in: qs.Tensor,
    /// Input conv state `[3, 8192]` or `[1, 3, 8192]`, BF16, row-contiguous.
    conv_state: qs.Tensor,
    /// Input SSM state `[32, 128, 128]` or `[1, 32, 128, 128]`, BF16, row-contiguous.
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
    /// Gate buffer `[1, Z_STRIDE]`, `[1, 1, Z_STRIDE]`, or `[1, 32, 128]`, BF16 (may alias `qkv`).
    z_buf: qs.Tensor,
    /// Per-head RMSNorm weights `[128]`, BF16, row-contiguous.
    norm_w: qs.Tensor,
    /// Output rotated activation `[1, 4096]`, BF16, row-contiguous, 16B aligned, non-aliasing.
    x_rot: qs.Tensor,
    /// Output trailing conv state `[3, 8192]` or `[1, 3, 8192]`, BF16, row-contiguous, non-aliasing.
    conv_out: qs.Tensor,
    /// Output SSM state `[32, 128, 128]` or `[1, 32, 128, 128]`, BF16 (may alias `state_in` in-place).
    state_out: qs.Tensor,
    a_off: u32 = 0,
    b_off: u32 = 0,
    z_off: u32 = 0,
    eps: f32 = 1e-6,
};

pub const Decode1DispTl1Arg = enum(u8) {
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

pub const Decode1DispTl1Config = struct {
    a_off: u32 = 0,
    b_off: u32 = 0,
    z_off: u32 = 0,
    eps: f32 = 1e-6,
};

pub const Decode1DispTl1Dims = struct {
    batch: u32,
    qs_stride: u32,
    ab_stride: u32,
    a_off: u32,
    b_off: u32,
    z_off: u32,
    z_stride: u32,
    eps_bits: u32,
};

pub fn decode1DispTl1Bundle() qs.KernelBundle {
    return .{
        .fn_name_z = fusion_gen.gdn_decode_1disp_tl1_fwht256_rot_bf16_metal_fn,
        .msl_source = fusion_gen.gdn_decode_1disp_tl1_fwht256_rot_bf16_metal_msl,
        .math_mode = fusion_gen.gdn_decode_1disp_tl1_fwht256_rot_bf16_metal_math_mode,
    };
}

/// All 20 served unified GDN bundles for AOT `.metallib` capture and startup prewarm.
pub fn allServedBundles() []const qs.KernelBundle {
    const S = struct {
        const list = [_]qs.KernelBundle{
            normGateUnifiedBf16Bundle(),
            normGateUnifiedRotBundle(),
            normGateUnifiedQuantBundle(1) catch unreachable,
            normGateUnifiedQuantBundle(4) catch unreachable,
            stepDecBundle(.bfloat16, 1) catch unreachable,
            stepDecBundle(.bfloat16, 8) catch unreachable,
            stepVerLinBundle(2) catch unreachable,
            stepVerLinBundle(3) catch unreachable,
            stepVerLinBundle(4) catch unreachable,
            stepVerLinBundle(5) catch unreachable,
            stepVerLinBundle(6) catch unreachable,
            stepVerLinBundle(7) catch unreachable,
            stepVerLinBundle(8) catch unreachable,
            stepVerTreeBundle(3) catch unreachable,
            stepVerTreeBundle(4) catch unreachable,
            stepVerTreeBundle(5) catch unreachable,
            stepVerTreeBundle(6) catch unreachable,
            stepVerTreeBundle(7) catch unreachable,
            stepVerTreeBundle(8) catch unreachable,
            decode1DispTl1Bundle(),
        };
    };
    return &S.list;
}

fn validateDecode1DispTl1Dims(
    facts: *const op_contract.Facts(Decode1DispTl1Arg),
    cfg: Decode1DispTl1Config,
) op_contract.Error!op_contract.Need(Decode1DispTl1Arg, Decode1DispTl1Dims) {
    if (!std.math.isFinite(cfg.eps) or cfg.eps < 0.0) return error.InvalidShape;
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

    const batch = try validateStateShape(si);
    if ((try validateStateShape(so)) != batch) return error.InvalidShape;

    const qkv_rc = try extract2dOr3d(qkv);
    const tl = try op_contract.checkedPosDimU32(qkv_rc.rows);
    // `op_contract.Error` backstop; public encoders call `requireDecode1DispTl1` upfront to return
    // distinct `error.UnsupportedDecodeTl` / `error.UnsupportedDecodeEpilogue`.
    requireDecode1DispTl1(tl, .fwht256_rot) catch return error.InvalidShape;
    const qs_stride = try op_contract.checkedPosDimU32(qkv_rc.cols);
    if (!isServedQsStride(qs_stride)) return error.InvalidShape;

    const a_rc = try extract2dOr3d(ai);
    const b_rc = try extract2dOr3d(bi);
    if (a_rc.rows != 1 or b_rc.rows != 1 or a_rc.cols != b_rc.cols) return error.InvalidShape;
    const ab_stride = try op_contract.checkedPosDimU32(a_rc.cols);
    if (!isValidAbLayout(ab_stride, cfg.a_off, cfg.b_off)) return error.InvalidShape;

    const cs_rc = try extract2dOr3d(cs);
    const co_rc = try extract2dOr3d(co);
    if (cs_rc.rows != SUPPORTED_CONV_STATE_ROWS or cs_rc.cols != SUPPORTED_CONV_DIM) return error.InvalidShape;
    if (co_rc.rows != SUPPORTED_CONV_STATE_ROWS or co_rc.cols != SUPPORTED_CONV_DIM) return error.InvalidShape;

    if (cw.shape[0] != SUPPORTED_CONV_DIM or cw.shape[1] != SUPPORTED_CONV_TAPS) return error.InvalidShape;
    if (al.shape[0] != SUPPORTED_HV or dtb.shape[0] != SUPPORTED_HV) return error.InvalidShape;
    if (qsc.ndim == 1 and qsc.shape[0] != 1) return error.InvalidShape;
    if (ksc.ndim == 1 and ksc.shape[0] != 1) return error.InvalidShape;
    if (nw.shape[0] != SUPPORTED_DV) return error.InvalidShape;

    var z_stride: u32 = 0;
    if (zb.ndim == 2) {
        if (zb.shape[0] != 1) return error.InvalidShape;
        z_stride = try op_contract.checkedPosDimU32(zb.shape[1]);
    } else if (zb.ndim == 3) {
        if (zb.shape[0] == 1 and zb.shape[1] == 1) {
            z_stride = try op_contract.checkedPosDimU32(zb.shape[2]);
        } else if (zb.shape[0] == 1 and zb.shape[1] == SUPPORTED_HV and zb.shape[2] == SUPPORTED_DV) {
            z_stride = SUPPORTED_ROW_DIM;
        } else return error.InvalidShape;
    } else return error.InvalidShape;

    if ((cfg.z_off & 3) != 0 or (z_stride & 3) != 0) return error.InvalidShape;
    if (@as(u64, z_stride) < @as(u64, cfg.z_off) + @as(u64, SUPPORTED_ROW_DIM)) return error.InvalidShape;
    if (xr.shape[0] != 1 or xr.shape[1] != @as(i32, @intCast(SUPPORTED_ROW_DIM))) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(qkv, 8) or
        !op_contract.isByteOffsetAligned(cs, 8) or
        !op_contract.isByteOffsetAligned(si, 8) or
        !op_contract.isByteOffsetAligned(cw, 8) or
        !op_contract.isByteOffsetAligned(zb, 8) or
        !op_contract.isByteOffsetAligned(nw, 8) or
        !op_contract.isByteOffsetAligned(co, 8) or
        !op_contract.isByteOffsetAligned(so, 8) or
        !op_contract.isByteOffsetAligned(xr, 16) or
        !op_contract.isByteOffsetAligned(ai, 2) or
        !op_contract.isByteOffsetAligned(bi, 2) or
        !op_contract.isByteOffsetAligned(al, 2) or
        !op_contract.isByteOffsetAligned(dtb, 2) or
        !op_contract.isByteOffsetAligned(qsc, 2) or
        !op_contract.isByteOffsetAligned(ksc, 2))
    {
        return error.InvalidShape;
    }

    const st_elems: u64 = @as(u64, SUPPORTED_HV) * SUPPORTED_DV * SUPPORTED_DK;
    const conv_elems: u64 = @as(u64, SUPPORTED_CONV_STATE_ROWS) * SUPPORTED_CONV_DIM;
    return .{
        .dims = .{
            .batch = batch,
            .qs_stride = qs_stride,
            .ab_stride = ab_stride,
            .a_off = cfg.a_off,
            .b_off = cfg.b_off,
            .z_off = cfg.z_off,
            .z_stride = z_stride,
            .eps_bits = @bitCast(cfg.eps),
        },
        .elems = .init(.{
            .qkv = qs_stride,
            .a_in = ab_stride,
            .b_in = ab_stride,
            .conv_state = conv_elems,
            .state_in = st_elems,
            .conv_w = @as(u64, SUPPORTED_CONV_DIM) * SUPPORTED_CONV_TAPS,
            .a_log = SUPPORTED_HV,
            .dt_bias = SUPPORTED_HV,
            .q_scale = 1,
            .k_scale = 1,
            .z_buf = z_stride,
            .norm_w = SUPPORTED_DV,
            .x_rot = SUPPORTED_ROW_DIM,
            .conv_out = conv_elems,
            .state_out = st_elems,
        }),
    };
}

pub const DECODE_1DISP_TL1_CONTRACT: op_contract.OpContract(
    Decode1DispTl1Arg,
    common.Route,
    Decode1DispTl1Config,
    Decode1DispTl1Dims,
) = .{
    .args = .init(.{
        .qkv = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .a_in = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .b_in = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .conv_state = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .state_in = roArg(op_contract.Rank.range(3, 4), DT_BF16),
        .conv_w = roArg(op_contract.Rank.exact(2), DT_BF16),
        .a_log = roArg(op_contract.Rank.exact(1), DT_BF16),
        .dt_bias = roArg(op_contract.Rank.exact(1), DT_BF16),
        .q_scale = roArg(op_contract.Rank.range(0, 1), DT_BF16),
        .k_scale = roArg(op_contract.Rank.range(0, 1), DT_BF16),
        .z_buf = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .norm_w = roArg(op_contract.Rank.exact(1), DT_BF16),
        .x_rot = woArg(op_contract.Rank.exact(2), DT_BF16),
        .conv_out = woArg(op_contract.Rank.range(2, 3), DT_BF16),
        // `state_out == state_in` is race-free (each SG loads its 8 disjoint state rows before storing back).
        .state_out = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.range(3, 4),
            .dtypes = DT_BF16,
            .dtype_as = @backingInt(Decode1DispTl1Arg.state_in),
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = @backingInt(Decode1DispTl1Arg.state_in),
        },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.gdn_decode_1disp_tl1_fwht256_rot_bf16_metal_fn} }),
    .dims = validateDecode1DispTl1Dims,
};

pub const Decode1DispTl1FcKey = struct {
    qs_stride: u32,
    ab_stride: u32,
    a_off: u32,
    b_off: u32,
    z_off: u32,
    z_stride: u32,
    eps_bits: u32,
};

fn decode1DispFcKeyFromDims(dims: Decode1DispTl1Dims) Decode1DispTl1FcKey {
    return .{
        .qs_stride = dims.qs_stride,
        .ab_stride = dims.ab_stride,
        .a_off = dims.a_off,
        .b_off = dims.b_off,
        .z_off = dims.z_off,
        .z_stride = dims.z_stride,
        .eps_bits = dims.eps_bits,
    };
}

fn requireDecode1DispTl1SpecTl(qkv: qs.Tensor) common.DispatchError!void {
    const qkv_rc = extract2dOr3d(qkv.facts()) catch return error.InvalidShape;
    const tl = op_contract.checkedPosDimU32(qkv_rc.rows) catch return error.InvalidShape;
    try requireDecode1DispTl1(tl, .fwht256_rot);
}

pub fn buildDecode1DispTl1FnConstants(key: Decode1DispTl1FcKey) qs.Error!qs.FnConstants {
    const root = unified.graph_gdn_decode_1disp_tl1_fwht256_rot_bf16.single;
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

pub fn prewarmDecode1DispTl1Fc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    key: Decode1DispTl1FcKey,
) common.DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (!isServedQsStride(key.qs_stride)) return error.InvalidShape;
    if (!isValidAbLayout(key.ab_stride, key.a_off, key.b_off)) return error.InvalidShape;
    if ((key.z_off & 3) != 0 or (key.z_stride & 3) != 0) return error.InvalidShape;
    if (@as(u64, key.z_stride) < @as(u64, key.z_off) + @as(u64, SUPPORTED_ROW_DIM)) return error.InvalidShape;
    const eps: f32 = @bitCast(key.eps_bits);
    if (!std.math.isFinite(eps) or eps < 0.0) return error.InvalidShape;
    const fc = try buildDecode1DispTl1FnConstants(key);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, decode1DispTl1Bundle(), &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < DECODE_1DISP_TL1_TG_THREADS) return error.OccupancyFloorFailed;
    return pso;
}

fn decode1DispTl1Facts(spec: Decode1DispTl1Spec) op_contract.Facts(Decode1DispTl1Arg) {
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
        .x_rot = spec.x_rot.facts(),
        .conv_out = spec.conv_out.facts(),
        .state_out = spec.state_out.facts(),
    });
}

fn dispatchDecode1DispTl1(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    expected_fc: *const qs.FnConstants,
    v: anytype,
    spec: Decode1DispTl1Spec,
) common.DispatchError!common.DispatchResult {
    const bundle = decode1DispTl1Bundle();
    const root = unified.graph_gdn_decode_1disp_tl1_fwht256_rot_bf16.single;
    try fc_pipeline.bindChecked(enc, v.ticket(), bundle, pso, expected_fc, DECODE_1DISP_TL1_TG_THREADS);
    const p: unified.Decode1DispTl1Params = .{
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
    try enc.setTensor(spec.x_rot, comptime common.bufSlot(root, "x_rot"));
    try enc.setTensor(spec.conv_out, comptime common.bufSlot(root, "conv_out"));
    try enc.setTensor(spec.state_out, comptime common.bufSlot(root, "state_out"));
    try enc.setValue(unified.Decode1DispTl1Params, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = unified.DECODE_1DISP_TL1_SMEM_BYTES,
        },
    };
}

pub fn encodeDecode1DispTl1WithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    use_fc: bool,
    spec: Decode1DispTl1Spec,
) common.DispatchError!common.DispatchResult {
    try requireDecode1DispTl1SpecTl(spec.qkv);
    const facts = decode1DispTl1Facts(spec);
    const v = try op_contract.validate(&DECODE_1DISP_TL1_CONTRACT, .metal, &facts, .{
        .a_off = spec.a_off,
        .b_off = spec.b_off,
        .z_off = spec.z_off,
        .eps = spec.eps,
    });
    const fc = if (use_fc) try buildDecode1DispTl1FnConstants(decode1DispFcKeyFromDims(v.dims)) else qs.FnConstants.none;
    return dispatchDecode1DispTl1(enc, pso, &fc, v, spec);
}

pub fn encodeDecode1DispTl1(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Decode1DispTl1Spec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    try requireDecode1DispTl1SpecTl(spec.qkv);
    const facts = decode1DispTl1Facts(spec);
    const v = try op_contract.validate(&DECODE_1DISP_TL1_CONTRACT, .metal, &facts, .{
        .a_off = spec.a_off,
        .b_off = spec.b_off,
        .z_off = spec.z_off,
        .eps = spec.eps,
    });
    const pso = try fc_pipeline.compileStaticFc(dev, cache, decode1DispTl1Bundle(), &qs.FnConstants.none);
    return dispatchDecode1DispTl1(enc, pso, &qs.FnConstants.none, v, spec);
}

/// Fail-closed request-path dispatch for prewarmed FC-specialized `GdnDecode1DispCore(TL == 1)`.
/// Looks up the prewarmed pipeline via `cache.requireBundleFc` (`error.PipelineNotPrepared` on miss;
/// zero JIT) and checks kernel ID + occupancy floor inside `fc_pipeline.bindChecked` BEFORE binding.
pub fn encodeDecode1DispTl1Fc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Decode1DispTl1Spec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    try requireDecode1DispTl1SpecTl(spec.qkv);
    const facts = decode1DispTl1Facts(spec);
    const v = try op_contract.validate(&DECODE_1DISP_TL1_CONTRACT, .metal, &facts, .{
        .a_off = spec.a_off,
        .b_off = spec.b_off,
        .z_off = spec.z_off,
        .eps = spec.eps,
    });
    const fc = try buildDecode1DispTl1FnConstants(decode1DispFcKeyFromDims(v.dims));
    const pso = try cache.requireBundleFc(dev, decode1DispTl1Bundle(), &fc);
    return dispatchDecode1DispTl1(enc, pso, &fc, v, spec);
}

pub const DecodeRoutePrewarmKey = struct {
    tl: u32,
    epilogue: OutEpilogue,
    qs_stride: u32,
    ab_stride: u32,
    a_off: u32 = 0,
    b_off: u32 = 0,
    z_off: u32 = 0,
    z_stride: u32,
    eps_bits: u32 = @bitCast(@as(f32, 1e-6)),
};

/// Single-owner route-level prewarm driven directly by `selectDecodeRoute(key.tl, key.epilogue)`.
pub fn prewarmDecodeRouteFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    key: DecodeRoutePrewarmKey,
) common.DispatchError!DecodeRoutePolicy {
    const policy = try selectDecodeRoute(key.tl, key.epilogue);
    switch (policy.route) {
        .decode_1disp_tl1_fwht256_rot => {
            _ = try prewarmDecode1DispTl1Fc(dev, cache, .{
                .qs_stride = key.qs_stride,
                .ab_stride = key.ab_stride,
                .a_off = key.a_off,
                .b_off = key.b_off,
                .z_off = key.z_off,
                .z_stride = key.z_stride,
                .eps_bits = key.eps_bits,
            });
        },
        .step_split4_2disp => {
            _ = try prewarmStepSplit4DecFc(dev, cache, .{
                .state_dtype = .bfloat16,
                .tl = key.tl,
                .qs_stride = key.qs_stride,
                .ab_stride = key.ab_stride,
                .a_off = key.a_off,
                .b_off = key.b_off,
            });
            switch (key.epilogue) {
                .bf16 => _ = try prewarmNormGateUnifiedBf16Fc(dev, cache, .{
                    .hv = SUPPORTED_HV,
                    .head_dim = SUPPORTED_DV,
                    .z_off = key.z_off,
                    .z_stride = key.z_stride,
                    .eps_bits = key.eps_bits,
                }),
                .fwht256_rot => _ = try prewarmNormGateUnifiedRotFc(dev, cache, .{
                    .hv = SUPPORTED_HV,
                    .z_off = key.z_off,
                    .z_stride = key.z_stride,
                    .eps_bits = key.eps_bits,
                }),
            }
        },
    }
    return policy;
}

pub const DecodeRouteSpec = struct {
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
    out: qs.Tensor,
    conv_out: qs.Tensor,
    state_out: qs.Tensor,
    /// Required iff `selectDecodeRoute(tl, epilogue).needs_y_scratch == true`; ignored (`null` allowed) for 1-disp.
    y_scratch: ?qs.Tensor = null,
    epilogue: OutEpilogue,
    a_off: u32 = 0,
    b_off: u32 = 0,
    z_off: u32 = 0,
    eps: f32 = 1e-6,
};

/// Single-owner route-level fail-closed FC decode encoder driven by `selectDecodeRoute(tl, spec.epilogue)`.
pub fn encodeDecodeRouteFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: DecodeRouteSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const qkv_rc = extract2dOr3d(spec.qkv.facts()) catch return error.InvalidShape;
    const tl = op_contract.checkedPosDimU32(qkv_rc.rows) catch return error.InvalidShape;
    const policy = try selectDecodeRoute(tl, spec.epilogue);
    switch (policy.route) {
        .decode_1disp_tl1_fwht256_rot => return encodeDecode1DispTl1Fc(dev, cache, enc, .{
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
            .z_buf = spec.z_buf,
            .norm_w = spec.norm_w,
            .x_rot = spec.out,
            .conv_out = spec.conv_out,
            .state_out = spec.state_out,
            .a_off = spec.a_off,
            .b_off = spec.b_off,
            .z_off = spec.z_off,
            .eps = spec.eps,
        }),
        .step_split4_2disp => {
            const y_out = spec.y_scratch orelse return error.InvalidShape;
            const step_spec: StepSplit4DecodeSpec = .{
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
                .y_out = y_out,
                .conv_out = spec.conv_out,
                .state_out = spec.state_out,
                .a_off = spec.a_off,
                .b_off = spec.b_off,
            };
            const f1: op_contract.Facts(StepSplit4DecArg) = .init(.{
                .qkv = step_spec.qkv.facts(),
                .a_in = step_spec.a_in.facts(),
                .b_in = step_spec.b_in.facts(),
                .conv_state = step_spec.conv_state.facts(),
                .state_in = step_spec.state_in.facts(),
                .conv_w = step_spec.conv_w.facts(),
                .a_log = step_spec.a_log.facts(),
                .dt_bias = step_spec.dt_bias.facts(),
                .q_scale = step_spec.q_scale.facts(),
                .k_scale = step_spec.k_scale.facts(),
                .y_out = step_spec.y_out.facts(),
                .conv_out = step_spec.conv_out.facts(),
                .state_out = step_spec.state_out.facts(),
            });
            const v1 = try op_contract.validate(&STEP_SPLIT4_DEC_CONTRACT, .metal, &f1, .{
                .a_off = step_spec.a_off,
                .b_off = step_spec.b_off,
            });
            const b1 = try stepDecBundle(v1.dims.state_dtype, v1.dims.tl);
            const fc1 = try buildStepSplit4DecFnConstants(.{
                .state_dtype = v1.dims.state_dtype,
                .tl = v1.dims.tl,
                .qs_stride = v1.dims.qs_stride,
                .ab_stride = v1.dims.ab_stride,
                .a_off = v1.dims.a_off,
                .b_off = v1.dims.b_off,
            });
            const pso1 = try cache.requireBundleFc(dev, b1, &fc1);
            switch (spec.epilogue) {
                .bf16 => {
                    const f2: op_contract.Facts(NormGateUnifiedBf16Arg) = .init(.{
                        .y_in = y_out.facts(),
                        .z_buf = spec.z_buf.facts(),
                        .norm_w = spec.norm_w.facts(),
                        .y_out = spec.out.facts(),
                    });
                    const v2 = try op_contract.validate(&NORM_GATE_UNIFIED_BF16_CONTRACT, .metal, &f2, .{
                        .z_off = spec.z_off,
                        .eps = spec.eps,
                    });
                    const fc2 = try buildNormGateUnifiedBf16FnConstants(.{
                        .hv = v2.dims.hv,
                        .head_dim = v2.dims.head_dim,
                        .z_off = v2.dims.z_off,
                        .z_stride = v2.dims.z_stride,
                        .eps_bits = v2.dims.eps_bits,
                    });
                    const pso2 = try cache.requireBundleFc(dev, normGateUnifiedBf16Bundle(), &fc2);
                    const res1 = try dispatchStepSplit4Dec(enc, pso1, &fc1, v1, step_spec);
                    enc.memoryBarrierBuffers();
                    _ = try dispatchNormGateUnifiedBf16(enc, pso2, &fc2, v2, .{
                        .y_in = y_out,
                        .z_buf = spec.z_buf,
                        .norm_w = spec.norm_w,
                        .y_out = spec.out,
                        .z_off = spec.z_off,
                        .eps = spec.eps,
                    });
                    return res1;
                },
                .fwht256_rot => {
                    const f2: op_contract.Facts(NormGateUnifiedRotArg) = .init(.{
                        .y_in = y_out.facts(),
                        .z_buf = spec.z_buf.facts(),
                        .norm_w = spec.norm_w.facts(),
                        .x_rot = spec.out.facts(),
                    });
                    const v2 = try op_contract.validate(&NORM_GATE_UNIFIED_ROT_CONTRACT, .metal, &f2, .{
                        .z_off = spec.z_off,
                        .eps = spec.eps,
                    });
                    const fc2 = try buildNormGateUnifiedRotFnConstants(.{
                        .hv = v2.dims.hv,
                        .z_off = v2.dims.z_off,
                        .z_stride = v2.dims.z_stride,
                        .eps_bits = v2.dims.eps_bits,
                    });
                    const pso2 = try cache.requireBundleFc(dev, normGateUnifiedRotBundle(), &fc2);
                    const res1 = try dispatchStepSplit4Dec(enc, pso1, &fc1, v1, step_spec);
                    enc.memoryBarrierBuffers();
                    _ = try dispatchNormGateUnifiedRot(enc, pso2, &fc2, v2, .{
                        .y_in = y_out,
                        .z_buf = spec.z_buf,
                        .norm_w = spec.norm_w,
                        .x_rot_out = spec.out,
                        .z_off = spec.z_off,
                        .eps = spec.eps,
                    });
                    return res1;
                },
            }
        },
    }
}

// ============================================================================
// 3. Host Unit & Negative-Contract Tests (ABI, Rule 2 bounds, aliasing, FC)
// ============================================================================

test "gdn/unified_norm_gate: comptime ABI slots, strided z_off/z_stride, and negative contracts" {
    // Mode 0 (BF16) ABI slots & strided joined qkvz (z_off=8192, z_stride=12288) acceptance!
    const r0 = unified.graph_gdn_norm_gate_unified_bf16.single;
    try std.testing.expectEqual(@as(u32, 0), comptime common.bufSlot(r0, "y_in"));
    try std.testing.expectEqual(@as(u32, 1), comptime common.bufSlot(r0, "z_buf"));
    try std.testing.expectEqual(@as(u32, 2), comptime common.bufSlot(r0, "norm_w"));
    try std.testing.expectEqual(@as(u32, 3), comptime common.bufSlot(r0, "y_out"));
    try std.testing.expectEqual(@as(u32, 4), comptime common.paramsSlot(r0));

    const bf16_strided: op_contract.Facts(NormGateUnifiedBf16Arg) = .init(.{
        .y_in = common.makeFakeFacts(&.{ 64, SUPPORTED_HV, SUPPORTED_DV }, .bfloat16, 1),
        .z_buf = common.makeFakeFacts(&.{ 64, graphs.SUPPORTED_Z_STRIDE }, .bfloat16, 2),
        .norm_w = common.makeFakeFacts(&.{SUPPORTED_DV}, .bfloat16, 3),
        .y_out = common.makeFakeFacts(&.{ 64, SUPPORTED_HV, SUPPORTED_DV }, .bfloat16, 4),
    });
    const v0 = try op_contract.validate(&NORM_GATE_UNIFIED_BF16_CONTRACT, .metal, &bf16_strided, .{
        .z_off = graphs.SUPPORTED_Z_OFF,
        .eps = 1e-6,
    });
    try std.testing.expectEqual(@as(u32, 64), v0.dims.m_rows);
    try std.testing.expectEqual(graphs.SUPPORTED_Z_OFF, v0.dims.z_off);
    try std.testing.expectEqual(graphs.SUPPORTED_Z_STRIDE, v0.dims.z_stride);

    // Negative: z_off out of bounds / unaligned / non-positive eps / aliasing refused.
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&NORM_GATE_UNIFIED_BF16_CONTRACT, .metal, &bf16_strided, .{ .z_off = 8196 }));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&NORM_GATE_UNIFIED_BF16_CONTRACT, .metal, &bf16_strided, .{ .z_off = 2 }));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&NORM_GATE_UNIFIED_BF16_CONTRACT, .metal, &bf16_strided, .{ .z_off = 8192, .eps = 0.0 }));
    var bf16_alias = bf16_strided;
    bf16_alias.set(.y_out, common.makeFakeFacts(&.{ 64, SUPPORTED_HV, SUPPORTED_DV }, .bfloat16, 1));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&NORM_GATE_UNIFIED_BF16_CONTRACT, .metal, &bf16_alias, .{ .z_off = 8192 }));

    // Mode 1 (FWHT256 Rot) ABI slots & contract checks.
    const r1 = unified.graph_gdn_norm_gate_unified_fwht256_rot_bf16.single;
    try std.testing.expectEqual(@as(u32, 3), comptime common.bufSlot(r1, "x_rot"));
    try std.testing.expectEqual(@as(u32, 4), comptime common.paramsSlot(r1));
    const rot_ok: op_contract.Facts(NormGateUnifiedRotArg) = .init(.{
        .y_in = common.makeFakeFacts(&.{ 4, SUPPORTED_HV, SUPPORTED_DV }, .bfloat16, 1),
        .z_buf = common.makeFakeFacts(&.{ 4, graphs.SUPPORTED_Z_STRIDE }, .bfloat16, 2),
        .norm_w = common.makeFakeFacts(&.{SUPPORTED_DV}, .bfloat16, 3),
        .x_rot = common.makeFakeFacts(&.{ 4, SUPPORTED_ROW_DIM }, .bfloat16, 4),
    });
    _ = try op_contract.validate(&NORM_GATE_UNIFIED_ROT_CONTRACT, .metal, &rot_ok, .{ .z_off = graphs.SUPPORTED_Z_OFF });

    // Exceeding LUT cap (HV > 128) or odd HV or non-16B `x_rot` byte offset refused.
    var rot_over_hv = rot_ok;
    rot_over_hv.set(.y_in, common.makeFakeFacts(&.{ 4, 130, SUPPORTED_DV }, .bfloat16, 1));
    rot_over_hv.set(.z_buf, common.makeFakeFacts(&.{ 4, 130 * SUPPORTED_DV }, .bfloat16, 2));
    rot_over_hv.set(.x_rot, common.makeFakeFacts(&.{ 4, 130 * SUPPORTED_DV }, .bfloat16, 4));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&NORM_GATE_UNIFIED_ROT_CONTRACT, .metal, &rot_over_hv, .{}));

    var rot_unaligned_x = rot_ok;
    var xf_mis = common.makeFakeFacts(&.{ 4, SUPPORTED_ROW_DIM }, .bfloat16, 4);
    xf_mis.byte_offset = 8;
    rot_unaligned_x.set(.x_rot, xf_mis);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&NORM_GATE_UNIFIED_ROT_CONTRACT, .metal, &rot_unaligned_x, .{ .z_off = graphs.SUPPORTED_Z_OFF }));

    // Verify Slice 1 single-owner hook constants match unified GDN contract.
    try std.testing.expectEqual(decoder_hooks.MAX_DECODE_VERIFY_M, STEP_MAX_TL);
    try std.testing.expectEqual(decoder_hooks.ReductionOrder.gdn_32lane_float4_simd_sum, STEP_REDUCTION_ORDER);
    try std.testing.expect(decoder_hooks.isRowInvariantOrder(STEP_REDUCTION_ORDER, STEP_REDUCTION_ORDER));

    // Mode 2 (FWHT256 Quant I8) ABI slots & RPS auto-routing + refusal checks.
    const r2 = unified.graph_gdn_norm_gate_unified_fwht256_quant_rps1_bf16.single;
    try std.testing.expectEqual(@as(u32, 3), comptime common.bufSlot(r2, "xq"));
    try std.testing.expectEqual(@as(u32, 4), comptime common.bufSlot(r2, "xs"));
    try std.testing.expectEqual(@as(u32, 5), comptime common.paramsSlot(r2));
    const q_small: op_contract.Facts(NormGateUnifiedQuantArg) = .init(.{
        .y_in = common.makeFakeFacts(&.{ 32, SUPPORTED_HV, SUPPORTED_DV }, .bfloat16, 1),
        .z_buf = common.makeFakeFacts(&.{ 32, graphs.SUPPORTED_Z_STRIDE }, .bfloat16, 2),
        .norm_w = common.makeFakeFacts(&.{SUPPORTED_DV}, .bfloat16, 3),
        .xq = common.makeFakeFacts(&.{ 32, SUPPORTED_ROW_DIM }, .int8, 4),
        .xs = common.makeFakeFacts(&.{ SUPPORTED_HV / 2, 32 }, .float32, 5),
    });
    const vq1 = try op_contract.validate(&NORM_GATE_UNIFIED_QUANT_CONTRACT, .metal, &q_small, .{ .z_off = graphs.SUPPORTED_Z_OFF });
    try std.testing.expectEqual(@as(u32, 1), vq1.dims.rows_per_sg);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&NORM_GATE_UNIFIED_QUANT_CONTRACT, .metal, &q_small, .{ .z_off = graphs.SUPPORTED_Z_OFF, .rows_per_sg_override = 2 }));
    const min_normal = std.math.floatMin(f32);
    _ = try op_contract.validate(&NORM_GATE_UNIFIED_QUANT_CONTRACT, .metal, &q_small, .{ .z_off = graphs.SUPPORTED_Z_OFF, .floor_s = min_normal });
    for ([_]f32{ 0.0, -0.0, -1e-20, std.math.floatTrueMin(f32), std.math.nextAfter(f32, min_normal, 0.0), std.math.inf(f32), std.math.nan(f32) }) |bad_floor| {
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&NORM_GATE_UNIFIED_QUANT_CONTRACT, .metal, &q_small, .{ .z_off = graphs.SUPPORTED_Z_OFF, .floor_s = bad_floor }));
    }
}

test "gdn/unified_step_split4: comptime ABI slots, Rule 2 TL=1..8 bounds, and aliasing guards" {
    const r_dec = unified.graph_gdn_step_split4_dec_bf16_tl1.single;
    try std.testing.expectEqual(@as(u32, 0), comptime common.bufSlot(r_dec, "qkv"));
    try std.testing.expectEqual(@as(u32, 10), comptime common.bufSlot(r_dec, "y_out"));
    try std.testing.expectEqual(@as(u32, 12), comptime common.bufSlot(r_dec, "state_out"));
    try std.testing.expectEqual(@as(u32, 13), comptime common.paramsSlot(r_dec));

    const r_tree = unified.graph_gdn_step_split4_ver_tree_bf16_tl3.single;
    try std.testing.expectEqual(@as(u32, 10), comptime common.bufSlot(r_tree, "parents"));
    try std.testing.expectEqual(@as(u32, 11), comptime common.bufSlot(r_tree, "y_out"));
    try std.testing.expectEqual(@as(u32, 16), comptime common.paramsSlot(r_tree));

    // Rule 2: strictly TL in 1..8 (zero 9..16 widths); `.float32` state fails closed with `error.InvalidDType`.
    for ([_]u32{ 0, 9, 10, 12, 16 }) |bad_tl| {
        try std.testing.expectError(error.InvalidShape, stepDecBundle(.bfloat16, bad_tl));
        try std.testing.expectError(error.InvalidDType, stepDecBundle(.float32, bad_tl));
        try std.testing.expectError(error.InvalidShape, stepVerLinBundle(bad_tl));
        try std.testing.expectError(error.InvalidShape, stepVerTreeBundle(bad_tl));
    }
    try std.testing.expectError(error.InvalidDType, stepDecBundle(.float32, 1));
    try std.testing.expectError(error.InvalidDType, stepDecBundle(.float32, 8));
    try std.testing.expectError(error.InvalidShape, stepVerTreeBundle(2));

    // DecodeLinear: in-place BF16 state_out == state_in allowed; `.float32` state and conv_out == conv_state refused.
    const dec_ok: op_contract.Facts(StepSplit4DecArg) = .init(.{
        .qkv = common.makeFakeFacts(&.{ 1, 1, graphs.SUPPORTED_QKV_STRIDE }, .bfloat16, 1),
        .a_in = common.makeFakeFacts(&.{ 1, 1, SUPPORTED_HV }, .bfloat16, 2),
        .b_in = common.makeFakeFacts(&.{ 1, 1, SUPPORTED_HV }, .bfloat16, 3),
        .conv_state = common.makeFakeFacts(&.{ 1, SUPPORTED_CONV_STATE_ROWS, SUPPORTED_CONV_DIM }, .bfloat16, 4),
        .state_in = common.makeFakeFacts(&.{ 1, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .bfloat16, 5),
        .conv_w = common.makeFakeFacts(&.{ SUPPORTED_CONV_DIM, SUPPORTED_CONV_TAPS }, .bfloat16, 6),
        .a_log = common.makeFakeFacts(&.{SUPPORTED_HV}, .bfloat16, 7),
        .dt_bias = common.makeFakeFacts(&.{SUPPORTED_HV}, .bfloat16, 8),
        .q_scale = common.makeFakeFacts(&.{1}, .bfloat16, 9),
        .k_scale = common.makeFakeFacts(&.{1}, .bfloat16, 10),
        .y_out = common.makeFakeFacts(&.{ 1, SUPPORTED_HV, SUPPORTED_DV }, .bfloat16, 11),
        .conv_out = common.makeFakeFacts(&.{ 1, SUPPORTED_CONV_STATE_ROWS, SUPPORTED_CONV_DIM }, .bfloat16, 12),
        .state_out = common.makeFakeFacts(&.{ 1, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .bfloat16, 5),
    });
    _ = try op_contract.validate(&STEP_SPLIT4_DEC_CONTRACT, .metal, &dec_ok, .{});

    var dec_f32_refused = dec_ok;
    dec_f32_refused.set(.state_in, common.makeFakeFacts(&.{ 1, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .float32, 5));
    dec_f32_refused.set(.state_out, common.makeFakeFacts(&.{ 1, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .float32, 5));
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&STEP_SPLIT4_DEC_CONTRACT, .metal, &dec_f32_refused, .{}));

    var dec_bad_conv = dec_ok;
    dec_bad_conv.set(.conv_out, common.makeFakeFacts(&.{ 1, SUPPORTED_CONV_STATE_ROWS, SUPPORTED_CONV_DIM }, .bfloat16, 4));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&STEP_SPLIT4_DEC_CONTRACT, .metal, &dec_bad_conv, .{}));

    // VerifyTree: TL=3..8 accepted; aliasing state_in / conv_state refused; TL=9 refused.
    for (VER_TREE_BF16_TLS) |tl| {
        const tree_ok: op_contract.Facts(StepSplit4VerTreeArg) = .init(.{
            .qkv = common.makeFakeFacts(&.{ 1, tl, graphs.SUPPORTED_QKV_STRIDE }, .bfloat16, 1),
            .x_in = common.makeFakeFacts(&.{ 1, tl, SUPPORTED_K_DIM }, .bfloat16, 2),
            .w_ab = common.makeFakeFacts(&.{ SUPPORTED_K_DIM, 2 * SUPPORTED_HV }, .bfloat16, 3),
            .conv_state = common.makeFakeFacts(&.{ 1, SUPPORTED_CONV_STATE_ROWS, SUPPORTED_CONV_DIM }, .bfloat16, 4),
            .state_in = common.makeFakeFacts(&.{ 1, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .bfloat16, 5),
            .conv_w = common.makeFakeFacts(&.{ SUPPORTED_CONV_DIM, SUPPORTED_CONV_TAPS }, .bfloat16, 6),
            .a_log = common.makeFakeFacts(&.{SUPPORTED_HV}, .bfloat16, 7),
            .dt_bias = common.makeFakeFacts(&.{SUPPORTED_HV}, .bfloat16, 8),
            .q_scale = common.makeFakeFacts(&.{1}, .bfloat16, 9),
            .k_scale = common.makeFakeFacts(&.{1}, .bfloat16, 10),
            .parents = common.makeFakeFacts(&.{6 * tl}, .int32, 11),
            .y_out = common.makeFakeFacts(&.{ tl, SUPPORTED_HV, SUPPORTED_DV }, .bfloat16, 12),
            .pk = common.makeFakeFacts(&.{ 1, tl, SUPPORTED_HK, SUPPORTED_DK }, .float32, 13),
            .pv = common.makeFakeFacts(&.{ 1, tl, SUPPORTED_HV, SUPPORTED_DV }, .float32, 14),
            .pg = common.makeFakeFacts(&.{ 1, tl, SUPPORTED_HV, 2 }, .float32, 15),
            .conv_in = common.makeFakeFacts(&.{ 1, SUPPORTED_CONV_STATE_ROWS + tl, SUPPORTED_CONV_DIM }, .bfloat16, 16),
        });
        const vt = try op_contract.validate(&STEP_SPLIT4_VER_TREE_CONTRACT, .metal, &tree_ok, {});
        try std.testing.expectEqual(tl, vt.dims.tl);
    }

    const tree_bad_alias: op_contract.Facts(StepSplit4VerTreeArg) = .init(.{
        .qkv = common.makeFakeFacts(&.{ 1, 4, graphs.SUPPORTED_QKV_STRIDE }, .bfloat16, 1),
        .x_in = common.makeFakeFacts(&.{ 1, 4, SUPPORTED_K_DIM }, .bfloat16, 2),
        .w_ab = common.makeFakeFacts(&.{ SUPPORTED_K_DIM, 2 * SUPPORTED_HV }, .bfloat16, 3),
        .conv_state = common.makeFakeFacts(&.{ 1, SUPPORTED_CONV_STATE_ROWS, SUPPORTED_CONV_DIM }, .bfloat16, 4),
        .state_in = common.makeFakeFacts(&.{ 1, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .bfloat16, 5),
        .conv_w = common.makeFakeFacts(&.{ SUPPORTED_CONV_DIM, SUPPORTED_CONV_TAPS }, .bfloat16, 6),
        .a_log = common.makeFakeFacts(&.{SUPPORTED_HV}, .bfloat16, 7),
        .dt_bias = common.makeFakeFacts(&.{SUPPORTED_HV}, .bfloat16, 8),
        .q_scale = common.makeFakeFacts(&.{1}, .bfloat16, 9),
        .k_scale = common.makeFakeFacts(&.{1}, .bfloat16, 10),
        .parents = common.makeFakeFacts(&.{24}, .int32, 11),
        .y_out = common.makeFakeFacts(&.{ 4, SUPPORTED_HV, SUPPORTED_DV }, .bfloat16, 12),
        .pk = common.makeFakeFacts(&.{ 1, 4, SUPPORTED_HK, SUPPORTED_DK }, .float32, 13),
        .pv = common.makeFakeFacts(&.{ 1, 4, SUPPORTED_HV, SUPPORTED_DV }, .float32, 14),
        .pg = common.makeFakeFacts(&.{ 1, 4, SUPPORTED_HV, 2 }, .float32, 15),
        .conv_in = common.makeFakeFacts(&.{ 1, SUPPORTED_CONV_STATE_ROWS + 4, SUPPORTED_CONV_DIM }, .bfloat16, 4),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&STEP_SPLIT4_VER_TREE_CONTRACT, .metal, &tree_bad_alias, {}));
}

test "gdn/decode_1disp_tl1: single-owner route policy, ABI slots, and fail-closed contracts" {
    // Exhaustive TL = 0..16 route policy + distinct named refusal errors (`UnsupportedDecodeTl` vs `UnsupportedDecodeEpilogue`).
    var tl_i: u32 = 0;
    while (tl_i <= 16) : (tl_i += 1) {
        if (tl_i == 1) {
            const p_rot = try selectDecodeRoute(tl_i, .fwht256_rot);
            try std.testing.expectEqual(DecodeDispatchRoute.decode_1disp_tl1_fwht256_rot, p_rot.route);
            try std.testing.expect(!p_rot.needs_y_scratch);
            try requireDecode1DispTl1(tl_i, .fwht256_rot);

            const p_bf16 = try selectDecodeRoute(tl_i, .bf16);
            try std.testing.expectEqual(DecodeDispatchRoute.step_split4_2disp, p_bf16.route);
            try std.testing.expect(p_bf16.needs_y_scratch);
            try std.testing.expectError(error.UnsupportedDecodeEpilogue, requireDecode1DispTl1(tl_i, .bf16));
        } else if (tl_i == 8) {
            const p_rot = try selectDecodeRoute(tl_i, .fwht256_rot);
            try std.testing.expectEqual(DecodeDispatchRoute.step_split4_2disp, p_rot.route);
            try std.testing.expect(p_rot.needs_y_scratch);
            try std.testing.expectError(error.UnsupportedDecodeTl, requireDecode1DispTl1(tl_i, .fwht256_rot));

            const p_bf16 = try selectDecodeRoute(tl_i, .bf16);
            try std.testing.expectEqual(DecodeDispatchRoute.step_split4_2disp, p_bf16.route);
            try std.testing.expect(p_bf16.needs_y_scratch);
            try std.testing.expectError(error.UnsupportedDecodeTl, requireDecode1DispTl1(tl_i, .bf16));
        } else {
            try std.testing.expectError(error.UnsupportedDecodeTl, selectDecodeRoute(tl_i, .fwht256_rot));
            try std.testing.expectError(error.UnsupportedDecodeTl, selectDecodeRoute(tl_i, .bf16));
            try std.testing.expectError(error.UnsupportedDecodeTl, requireDecode1DispTl1(tl_i, .fwht256_rot));
            try std.testing.expectError(error.UnsupportedDecodeTl, requireDecode1DispTl1(tl_i, .bf16));
        }
    }

    // AOT served-bundle list coverage: verify EVERY unified GDN graph is present (not just count).
    const served = allServedBundles();
    try std.testing.expectEqual(@as(usize, unified.GRAPHS.len), served.len);
    inline for (unified.GRAPHS) |entry| {
        const expected_id = comptime entry.graph.single.id();
        const expected_fn = "qs_fus__" ++ expected_id;
        var found = false;
        for (served) |b| {
            if (std.mem.eql(u8, b.fn_name_z, expected_fn)) {
                found = true;
                break;
            }
        }
        try std.testing.expect(found);
    }

    // Comptime ABI slot pins.
    const r = unified.graph_gdn_decode_1disp_tl1_fwht256_rot_bf16.single;
    try std.testing.expectEqual(@as(u32, 0), comptime common.bufSlot(r, "qkv"));
    try std.testing.expectEqual(@as(u32, 10), comptime common.bufSlot(r, "z_buf"));
    try std.testing.expectEqual(@as(u32, 11), comptime common.bufSlot(r, "norm_w"));
    try std.testing.expectEqual(@as(u32, 12), comptime common.bufSlot(r, "x_rot"));
    try std.testing.expectEqual(@as(u32, 13), comptime common.bufSlot(r, "conv_out"));
    try std.testing.expectEqual(@as(u32, 14), comptime common.bufSlot(r, "state_out"));
    try std.testing.expectEqual(@as(u32, 15), comptime common.paramsSlot(r));

    // Positive: served joined qkvz (z_buf aliases qkv) + in-place state_out == state_in.
    const ok: op_contract.Facts(Decode1DispTl1Arg) = .init(.{
        .qkv = common.makeFakeFacts(&.{ 1, 1, graphs.SUPPORTED_QKV_STRIDE }, .bfloat16, 1),
        .a_in = common.makeFakeFacts(&.{ 1, 1, SUPPORTED_HV }, .bfloat16, 2),
        .b_in = common.makeFakeFacts(&.{ 1, 1, SUPPORTED_HV }, .bfloat16, 3),
        .conv_state = common.makeFakeFacts(&.{ 1, SUPPORTED_CONV_STATE_ROWS, SUPPORTED_CONV_DIM }, .bfloat16, 4),
        .state_in = common.makeFakeFacts(&.{ 1, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .bfloat16, 5),
        .conv_w = common.makeFakeFacts(&.{ SUPPORTED_CONV_DIM, SUPPORTED_CONV_TAPS }, .bfloat16, 6),
        .a_log = common.makeFakeFacts(&.{SUPPORTED_HV}, .bfloat16, 7),
        .dt_bias = common.makeFakeFacts(&.{SUPPORTED_HV}, .bfloat16, 8),
        .q_scale = common.makeFakeFacts(&.{1}, .bfloat16, 9),
        .k_scale = common.makeFakeFacts(&.{1}, .bfloat16, 10),
        .z_buf = common.makeFakeFacts(&.{ 1, 1, graphs.SUPPORTED_Z_STRIDE }, .bfloat16, 1),
        .norm_w = common.makeFakeFacts(&.{SUPPORTED_DV}, .bfloat16, 11),
        .x_rot = common.makeFakeFacts(&.{ 1, SUPPORTED_ROW_DIM }, .bfloat16, 12),
        .conv_out = common.makeFakeFacts(&.{ 1, SUPPORTED_CONV_STATE_ROWS, SUPPORTED_CONV_DIM }, .bfloat16, 13),
        .state_out = common.makeFakeFacts(&.{ 1, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .bfloat16, 5),
    });
    const v_ok = try op_contract.validate(&DECODE_1DISP_TL1_CONTRACT, .metal, &ok, .{
        .z_off = graphs.SUPPORTED_Z_OFF,
        .eps = 1e-6,
    });
    try std.testing.expectEqual(graphs.SUPPORTED_QKV_STRIDE, v_ok.dims.qs_stride);
    try std.testing.expectEqual(graphs.SUPPORTED_Z_OFF, v_ok.dims.z_off);

    // Positive: standalone qkv (8192) + standalone z (4096) + joined ab (64, 0, 32).
    var sa = ok;
    sa.set(.qkv, common.makeFakeFacts(&.{ 1, SUPPORTED_CONV_DIM }, .bfloat16, 1));
    sa.set(.a_in, common.makeFakeFacts(&.{ 1, graphs.SUPPORTED_AB_STRIDE }, .bfloat16, 2));
    sa.set(.b_in, common.makeFakeFacts(&.{ 1, graphs.SUPPORTED_AB_STRIDE }, .bfloat16, 2));
    sa.set(.z_buf, common.makeFakeFacts(&.{ 1, SUPPORTED_ROW_DIM }, .bfloat16, 14));
    _ = try op_contract.validate(&DECODE_1DISP_TL1_CONTRACT, .metal, &sa, .{
        .a_off = graphs.SUPPORTED_A_OFF,
        .b_off = graphs.SUPPORTED_B_OFF,
        .z_off = 0,
        .eps = 1e-6,
    });

    // Fail-closed negatives (named errors, never silent fallback to split4):
    // 1. TL == 8 refused (1-dispatch serves TL == 1 only).
    var bad_tl8 = ok;
    bad_tl8.set(.qkv, common.makeFakeFacts(&.{ 1, 8, graphs.SUPPORTED_QKV_STRIDE }, .bfloat16, 1));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODE_1DISP_TL1_CONTRACT, .metal, &bad_tl8, .{ .z_off = graphs.SUPPORTED_Z_OFF }));

    // 2. F32 state refused with InvalidDType.
    var bad_f32 = ok;
    bad_f32.set(.state_in, common.makeFakeFacts(&.{ 1, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .float32, 5));
    bad_f32.set(.state_out, common.makeFakeFacts(&.{ 1, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .float32, 5));
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&DECODE_1DISP_TL1_CONTRACT, .metal, &bad_f32, .{ .z_off = graphs.SUPPORTED_Z_OFF }));

    // 3. conv_out == conv_state aliasing and x_rot aliasing refused.
    var bad_conv_alias = ok;
    bad_conv_alias.set(.conv_out, common.makeFakeFacts(&.{ 1, SUPPORTED_CONV_STATE_ROWS, SUPPORTED_CONV_DIM }, .bfloat16, 4));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODE_1DISP_TL1_CONTRACT, .metal, &bad_conv_alias, .{ .z_off = graphs.SUPPORTED_Z_OFF }));

    var bad_xr_alias = ok;
    bad_xr_alias.set(.x_rot, common.makeFakeFacts(&.{ 1, SUPPORTED_ROW_DIM }, .bfloat16, 1));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODE_1DISP_TL1_CONTRACT, .metal, &bad_xr_alias, .{ .z_off = graphs.SUPPORTED_Z_OFF }));

    // 4. Alignment refusals: x_rot 8B offset (needs 16B), qkv 4B offset (needs 8B).
    var bad_xr_align = ok;
    var xr_f = common.makeFakeFacts(&.{ 1, SUPPORTED_ROW_DIM }, .bfloat16, 12);
    xr_f.byte_offset = 8;
    bad_xr_align.set(.x_rot, xr_f);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODE_1DISP_TL1_CONTRACT, .metal, &bad_xr_align, .{ .z_off = graphs.SUPPORTED_Z_OFF }));

    var bad_qkv_align = ok;
    var qkv_f = common.makeFakeFacts(&.{ 1, 1, graphs.SUPPORTED_QKV_STRIDE }, .bfloat16, 1);
    qkv_f.byte_offset = 4;
    bad_qkv_align.set(.qkv, qkv_f);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODE_1DISP_TL1_CONTRACT, .metal, &bad_qkv_align, .{ .z_off = graphs.SUPPORTED_Z_OFF }));

    // 5. Invalid z_off / eps refused.
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODE_1DISP_TL1_CONTRACT, .metal, &ok, .{ .z_off = 8196 }));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODE_1DISP_TL1_CONTRACT, .metal, &ok, .{ .z_off = 8192, .eps = -1.0 }));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODE_1DISP_TL1_CONTRACT, .metal, &ok, .{ .z_off = 8192, .eps = std.math.nan(f32) }));
}
