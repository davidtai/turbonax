// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `tnx_gdn_verify_1disp_fused_ab[_final]`
//! (`GdnVerify1DispCore`, compile-time `TL`-specialized graphs):
//!   - Linear (`FINAL=1, LINEAR=1`, `TL in {2..8}`): `L107`, `L59`, `L37`, `L70`, `L88`, `L108`, `L98`
//!   - Branching-tree (`FINAL=0, LINEAR=0`, `TL in {3..8}`): `L87`, `L85`, `L94`, `L114`, `L135`, `L202`
//!   - Explicitly refuses unserved `TL=0, 1, 9..12` (and `TL=2` on tree).
//!
//! Read-only speculative verify pass: live `conv_state` and `state_in` are strictly read-only
//! (aliasing any output with `conv_state` or `state_in` fails closed in `op_contract`). Emits
//! rotated activation `x_rot`, replay prework `(pk, pv, pg, conv_in)` consumable directly by
//! `encodeDecodeReplay`, and full-accept final state `(conv_out, state_out)`.
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Whenever any input tensor was written
//! earlier in the same compute encoder, the caller MUST issue `enc.memoryBarrierBuffers()` before
//! calling `encodeVerify1Disp`, and again before any downstream kernel reads the outputs.

const std = @import("std");
const qs = @import("quicksilver");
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
pub const SERVED_TLS = graphs.SUPPORTED_VERIFY_1DISP_TLS; // { 2, 3, 4, 5, 6, 7, 8 }
pub const SERVED_TREE_TLS = graphs.SUPPORTED_VERIFY_1DISP_TREE_TLS; // { 3, 4, 5, 6, 7, 8 }
pub const MAX_BATCH: u32 = graphs.SUPPORTED_VERIFY_1DISP_MAX_BATCH; // 1
pub const SUPPORTED_HK: u32 = graphs.SUPPORTED_HK; // 16
pub const SUPPORTED_HV: u32 = graphs.SUPPORTED_HV; // 32
pub const SUPPORTED_DK: u32 = graphs.SUPPORTED_DK; // 128
pub const SUPPORTED_DV: u32 = graphs.SUPPORTED_DV; // 128
pub const SUPPORTED_K_DIM: u32 = graphs.SUPPORTED_ROT_K; // 2048
pub const SUPPORTED_CONV_DIM: u32 = graphs.SUPPORTED_CONV_DIM; // 8192
pub const SUPPORTED_CONV_TAPS: u32 = graphs.SUPPORTED_CONV_TAPS; // 4
pub const SUPPORTED_CONV_STATE_ROWS: u32 = graphs.SUPPORTED_CONV_STATE_ROWS; // 3
pub const SUPPORTED_ROW_DIM: u32 = SUPPORTED_HV * SUPPORTED_DV; // 4096

/// Exact served QKV row strides: standalone `qkv` (8192) and joined `qkvz` (12288).
pub const SERVED_QS_STRIDES = [_]u32{ SUPPORTED_CONV_DIM, graphs.SUPPORTED_QKV_STRIDE };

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

pub fn isServedTreeTl(tl: u32) bool {
    inline for (SERVED_TREE_TLS) |s| if (s == tl) return true;
    return false;
}

fn isServedQsStride(qs_stride: u32) bool {
    inline for (SERVED_QS_STRIDES) |s| if (s == qs_stride) return true;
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
        2 => .{
            .fn_name_z = fusion_gen.gdn_verify_1disp_fused_ab_final_tl2_bf16_metal_fn,
            .msl_source = fusion_gen.gdn_verify_1disp_fused_ab_final_tl2_bf16_metal_msl,
            .math_mode = fusion_gen.gdn_verify_1disp_fused_ab_final_tl2_bf16_metal_math_mode,
        },
        3 => .{
            .fn_name_z = fusion_gen.gdn_verify_1disp_fused_ab_final_tl3_bf16_metal_fn,
            .msl_source = fusion_gen.gdn_verify_1disp_fused_ab_final_tl3_bf16_metal_msl,
            .math_mode = fusion_gen.gdn_verify_1disp_fused_ab_final_tl3_bf16_metal_math_mode,
        },
        4 => .{
            .fn_name_z = fusion_gen.gdn_verify_1disp_fused_ab_final_tl4_bf16_metal_fn,
            .msl_source = fusion_gen.gdn_verify_1disp_fused_ab_final_tl4_bf16_metal_msl,
            .math_mode = fusion_gen.gdn_verify_1disp_fused_ab_final_tl4_bf16_metal_math_mode,
        },
        5 => .{
            .fn_name_z = fusion_gen.gdn_verify_1disp_fused_ab_final_tl5_bf16_metal_fn,
            .msl_source = fusion_gen.gdn_verify_1disp_fused_ab_final_tl5_bf16_metal_msl,
            .math_mode = fusion_gen.gdn_verify_1disp_fused_ab_final_tl5_bf16_metal_math_mode,
        },
        6 => .{
            .fn_name_z = fusion_gen.gdn_verify_1disp_fused_ab_final_tl6_bf16_metal_fn,
            .msl_source = fusion_gen.gdn_verify_1disp_fused_ab_final_tl6_bf16_metal_msl,
            .math_mode = fusion_gen.gdn_verify_1disp_fused_ab_final_tl6_bf16_metal_math_mode,
        },
        7 => .{
            .fn_name_z = fusion_gen.gdn_verify_1disp_fused_ab_final_tl7_bf16_metal_fn,
            .msl_source = fusion_gen.gdn_verify_1disp_fused_ab_final_tl7_bf16_metal_msl,
            .math_mode = fusion_gen.gdn_verify_1disp_fused_ab_final_tl7_bf16_metal_math_mode,
        },
        8 => .{
            .fn_name_z = fusion_gen.gdn_verify_1disp_fused_ab_final_tl8_bf16_metal_fn,
            .msl_source = fusion_gen.gdn_verify_1disp_fused_ab_final_tl8_bf16_metal_msl,
            .math_mode = fusion_gen.gdn_verify_1disp_fused_ab_final_tl8_bf16_metal_math_mode,
        },
        else => error.InvalidShape,
    };
}

pub fn treeBundleForTl(tl: u32) op_contract.Error!qs.KernelBundle {
    return switch (tl) {
        3 => .{
            .fn_name_z = fusion_gen.gdn_verify_1disp_fused_ab_tree_tl3_bf16_metal_fn,
            .msl_source = fusion_gen.gdn_verify_1disp_fused_ab_tree_tl3_bf16_metal_msl,
            .math_mode = fusion_gen.gdn_verify_1disp_fused_ab_tree_tl3_bf16_metal_math_mode,
        },
        4 => .{
            .fn_name_z = fusion_gen.gdn_verify_1disp_fused_ab_tree_tl4_bf16_metal_fn,
            .msl_source = fusion_gen.gdn_verify_1disp_fused_ab_tree_tl4_bf16_metal_msl,
            .math_mode = fusion_gen.gdn_verify_1disp_fused_ab_tree_tl4_bf16_metal_math_mode,
        },
        5 => .{
            .fn_name_z = fusion_gen.gdn_verify_1disp_fused_ab_tree_tl5_bf16_metal_fn,
            .msl_source = fusion_gen.gdn_verify_1disp_fused_ab_tree_tl5_bf16_metal_msl,
            .math_mode = fusion_gen.gdn_verify_1disp_fused_ab_tree_tl5_bf16_metal_math_mode,
        },
        6 => .{
            .fn_name_z = fusion_gen.gdn_verify_1disp_fused_ab_tree_tl6_bf16_metal_fn,
            .msl_source = fusion_gen.gdn_verify_1disp_fused_ab_tree_tl6_bf16_metal_msl,
            .math_mode = fusion_gen.gdn_verify_1disp_fused_ab_tree_tl6_bf16_metal_math_mode,
        },
        7 => .{
            .fn_name_z = fusion_gen.gdn_verify_1disp_fused_ab_tree_tl7_bf16_metal_fn,
            .msl_source = fusion_gen.gdn_verify_1disp_fused_ab_tree_tl7_bf16_metal_msl,
            .math_mode = fusion_gen.gdn_verify_1disp_fused_ab_tree_tl7_bf16_metal_math_mode,
        },
        8 => .{
            .fn_name_z = fusion_gen.gdn_verify_1disp_fused_ab_tree_tl8_bf16_metal_fn,
            .msl_source = fusion_gen.gdn_verify_1disp_fused_ab_tree_tl8_bf16_metal_msl,
            .math_mode = fusion_gen.gdn_verify_1disp_fused_ab_tree_tl8_bf16_metal_math_mode,
        },
        else => error.InvalidShape,
    };
}

pub fn smemBytesForTl(tl: u32) op_contract.Error!u32 {
    return switch (tl) {
        2 => graphs.VERIFY_1DISP_TL2_SMEM_BYTES,
        3 => graphs.VERIFY_1DISP_TL3_SMEM_BYTES,
        4 => graphs.VERIFY_1DISP_TL4_SMEM_BYTES,
        5 => graphs.VERIFY_1DISP_TL5_SMEM_BYTES,
        6 => graphs.VERIFY_1DISP_TL6_SMEM_BYTES,
        7 => graphs.VERIFY_1DISP_TL7_SMEM_BYTES,
        8 => graphs.VERIFY_1DISP_TL8_SMEM_BYTES,
        else => error.InvalidShape,
    };
}

pub fn split4BundleForTl(tl: u32) op_contract.Error!qs.KernelBundle {
    return switch (tl) {
        2 => .{
            .fn_name_z = fusion_gen.gdn_verify_1disp_split4_tl2_bf16_metal_fn,
            .msl_source = fusion_gen.gdn_verify_1disp_split4_tl2_bf16_metal_msl,
            .math_mode = fusion_gen.gdn_verify_1disp_split4_tl2_bf16_metal_math_mode,
        },
        3 => .{
            .fn_name_z = fusion_gen.gdn_verify_1disp_split4_tl3_bf16_metal_fn,
            .msl_source = fusion_gen.gdn_verify_1disp_split4_tl3_bf16_metal_msl,
            .math_mode = fusion_gen.gdn_verify_1disp_split4_tl3_bf16_metal_math_mode,
        },
        4 => .{
            .fn_name_z = fusion_gen.gdn_verify_1disp_split4_tl4_bf16_metal_fn,
            .msl_source = fusion_gen.gdn_verify_1disp_split4_tl4_bf16_metal_msl,
            .math_mode = fusion_gen.gdn_verify_1disp_split4_tl4_bf16_metal_math_mode,
        },
        5 => .{
            .fn_name_z = fusion_gen.gdn_verify_1disp_split4_tl5_bf16_metal_fn,
            .msl_source = fusion_gen.gdn_verify_1disp_split4_tl5_bf16_metal_msl,
            .math_mode = fusion_gen.gdn_verify_1disp_split4_tl5_bf16_metal_math_mode,
        },
        6 => .{
            .fn_name_z = fusion_gen.gdn_verify_1disp_split4_tl6_bf16_metal_fn,
            .msl_source = fusion_gen.gdn_verify_1disp_split4_tl6_bf16_metal_msl,
            .math_mode = fusion_gen.gdn_verify_1disp_split4_tl6_bf16_metal_math_mode,
        },
        7 => .{
            .fn_name_z = fusion_gen.gdn_verify_1disp_split4_tl7_bf16_metal_fn,
            .msl_source = fusion_gen.gdn_verify_1disp_split4_tl7_bf16_metal_msl,
            .math_mode = fusion_gen.gdn_verify_1disp_split4_tl7_bf16_metal_math_mode,
        },
        8 => .{
            .fn_name_z = fusion_gen.gdn_verify_1disp_split4_tl8_bf16_metal_fn,
            .msl_source = fusion_gen.gdn_verify_1disp_split4_tl8_bf16_metal_msl,
            .math_mode = fusion_gen.gdn_verify_1disp_split4_tl8_bf16_metal_math_mode,
        },
        else => error.InvalidShape,
    };
}

pub fn split4SmemBytesForTl(tl: u32) op_contract.Error!u32 {
    return switch (tl) {
        2 => graphs.VERIFY_1DISP_SPLIT4_TL2_SMEM_BYTES,
        3 => graphs.VERIFY_1DISP_SPLIT4_TL3_SMEM_BYTES,
        4 => graphs.VERIFY_1DISP_SPLIT4_TL4_SMEM_BYTES,
        5 => graphs.VERIFY_1DISP_SPLIT4_TL5_SMEM_BYTES,
        6 => graphs.VERIFY_1DISP_SPLIT4_TL6_SMEM_BYTES,
        7 => graphs.VERIFY_1DISP_SPLIT4_TL7_SMEM_BYTES,
        8 => graphs.VERIFY_1DISP_SPLIT4_TL8_SMEM_BYTES,
        else => error.InvalidShape,
    };
}

pub const Verify1DispSpec = struct {
    /// QKV (or joined QKVZ) `[T, QS]` or `[1, T, QS]`, BF16, row-contiguous, 8B aligned.
    qkv: qs.Tensor,
    /// Hidden activation `[T, 2048]` or `[1, T, 2048]`, BF16, row-contiguous, 16B aligned.
    x_in: qs.Tensor,
    /// Fused a/b projection weights `[2048, 64]`, BF16, row-contiguous, 4B aligned.
    w_ab: qs.Tensor,
    /// Read-only live conv state `[1, 3, 8192]` or `[3, 8192]`, BF16, row-contiguous, 8B aligned.
    conv_state: qs.Tensor,
    /// Read-only live SSM state `[1, 32, 128, 128]`, BF16, row-contiguous, 8B aligned.
    state_in: qs.Tensor,
    /// Depthwise conv weights `[8192, 4]`, BF16, row-contiguous, 8B aligned.
    conv_w: qs.Tensor,
    /// Per-head `A_log` `[32]`, BF16, row-contiguous.
    a_log: qs.Tensor,
    /// Per-head `dt_bias` `[32]`, BF16, row-contiguous.
    dt_bias: qs.Tensor,
    /// 1-element `q_scale` `[1]` or `[]`, BF16.
    q_scale: qs.Tensor,
    /// 1-element `k_scale` `[1]` or `[]`, BF16.
    k_scale: qs.Tensor,
    /// Gate buffer `[T, Z_STRIDE]` or `[1, T, Z_STRIDE]`, BF16, row-contiguous, 8B aligned (may alias `qkv`).
    z_buf: qs.Tensor,
    /// Per-head RMSNorm weights `[128]`, BF16, row-contiguous, 8B aligned.
    norm_w: qs.Tensor,
    /// Output rotated activation `[T, 4096]`, BF16, row-contiguous, 8B aligned, non-aliasing.
    x_rot: qs.Tensor,
    /// Replay prework keys `[T, 16, 128]` or `[1, T, 16, 128]`, F32, row-contiguous, 16B aligned.
    pk: qs.Tensor,
    /// Replay prework values `[T, 32, 128]` or `[1, T, 32, 128]`, F32, row-contiguous, 16B aligned.
    pv: qs.Tensor,
    /// Replay prework `(g, beta)` `[T, 32, 2]` or `[1, T, 32, 2]`, F32, row-contiguous, 4B aligned.
    pg: qs.Tensor,
    /// Replay conv staging `[1, 3 + T, 8192]` or `[3 + T, 8192]`, BF16, row-contiguous, 8B aligned.
    conv_in: qs.Tensor,
    /// Full-accept trailing conv state `[1, 3, 8192]` or `[3, 8192]`, BF16, row-contiguous, 8B aligned.
    conv_out: qs.Tensor,
    /// Full-accept final SSM state `[1, 32, 128, 128]`, BF16, row-contiguous, 8B aligned.
    state_out: qs.Tensor,
    /// Column offset for `z_buf` (`0` for standalone `z`, `8192` for joined `qkvz`).
    z_off: u32 = 0,
    /// RMSNorm epsilon (default `1e-6f`).
    eps: f32 = 1e-6,
};

pub const Verify1DispArg = enum(u8) {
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
    z_buf,
    norm_w,
    x_rot,
    pk,
    pv,
    pg,
    conv_in,
    conv_out,
    state_out,
};

pub const Verify1DispConfig = struct {
    z_off: u32 = 0,
    eps: f32 = 1e-6,
};

pub const Verify1DispDims = struct {
    batch: u32,
    tl: u32,
    qs_stride: u32,
    k_dim: u32,
    z_off: u32,
    z_stride: u32,
    eps_bits: u32,
};

fn extract2dOr3d(f: op_contract.ArgFacts) op_contract.Error!struct { rows: i32, cols: i32 } {
    if (f.ndim == 2) return .{ .rows = f.shape[0], .cols = f.shape[1] };
    if (f.ndim == 3 and f.shape[0] == 1) return .{ .rows = f.shape[1], .cols = f.shape[2] };
    return error.InvalidShape;
}

fn extract3dOr4d(f: op_contract.ArgFacts) op_contract.Error!struct { d0: i32, d1: i32, d2: i32 } {
    if (f.ndim == 3) return .{ .d0 = f.shape[0], .d1 = f.shape[1], .d2 = f.shape[2] };
    if (f.ndim == 4 and f.shape[0] == 1) return .{ .d0 = f.shape[1], .d1 = f.shape[2], .d2 = f.shape[3] };
    return error.InvalidShape;
}

fn validateVerify1DispDims(
    facts: *const op_contract.Facts(Verify1DispArg),
    cfg: Verify1DispConfig,
) op_contract.Error!op_contract.Need(Verify1DispArg, Verify1DispDims) {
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
    const zb = facts.get(.z_buf) orelse return error.InvalidShape;
    const nw = facts.get(.norm_w) orelse return error.InvalidShape;
    const xr = facts.get(.x_rot) orelse return error.InvalidShape;
    const pk = facts.get(.pk) orelse return error.InvalidShape;
    const pv = facts.get(.pv) orelse return error.InvalidShape;
    const pg = facts.get(.pg) orelse return error.InvalidShape;
    const ci = facts.get(.conv_in) orelse return error.InvalidShape;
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

    const x_rc = try extract2dOr3d(xi);
    if (x_rc.rows != qkv_rc.rows) return error.InvalidShape;
    const k_dim = try op_contract.checkedPosDimU32(x_rc.cols);
    if (k_dim != SUPPORTED_K_DIM) return error.InvalidShape;
    if (wab.shape[0] != @as(i32, @intCast(k_dim)) or wab.shape[1] != @as(i32, @intCast(2 * SUPPORTED_HV))) {
        return error.InvalidShape;
    }

    const z_rc = try extract2dOr3d(zb);
    if (z_rc.rows != qkv_rc.rows) return error.InvalidShape;
    const z_stride = try op_contract.checkedPosDimU32(z_rc.cols);
    if (!isServedZLayout(z_stride, cfg.z_off)) return error.InvalidShape;

    const cs_rc = try extract2dOr3d(cs);
    const ci_rc = try extract2dOr3d(ci);
    const co_rc = try extract2dOr3d(co);
    if (cs_rc.rows != SUPPORTED_CONV_STATE_ROWS or cs_rc.cols != SUPPORTED_CONV_DIM) return error.InvalidShape;
    if (ci_rc.rows != @as(i32, @intCast(SUPPORTED_CONV_STATE_ROWS + tl)) or ci_rc.cols != SUPPORTED_CONV_DIM) return error.InvalidShape;
    if (co_rc.rows != SUPPORTED_CONV_STATE_ROWS or co_rc.cols != SUPPORTED_CONV_DIM) return error.InvalidShape;

    if (si.shape[1] != SUPPORTED_HV or si.shape[2] != SUPPORTED_DV or si.shape[3] != SUPPORTED_DK) return error.InvalidShape;
    if (so.shape[0] != si.shape[0] or so.shape[1] != SUPPORTED_HV or so.shape[2] != SUPPORTED_DV or so.shape[3] != SUPPORTED_DK) return error.InvalidShape;

    const pk_d = try extract3dOr4d(pk);
    const pv_d = try extract3dOr4d(pv);
    const pg_d = try extract3dOr4d(pg);
    if (pk_d.d0 != qkv_rc.rows or pk_d.d1 != SUPPORTED_HK or pk_d.d2 != SUPPORTED_DK) return error.InvalidShape;
    if (pv_d.d0 != qkv_rc.rows or pv_d.d1 != SUPPORTED_HV or pv_d.d2 != SUPPORTED_DV) return error.InvalidShape;
    if (pg_d.d0 != qkv_rc.rows or pg_d.d1 != SUPPORTED_HV or pg_d.d2 != 2) return error.InvalidShape;

    if (cw.shape[0] != SUPPORTED_CONV_DIM or cw.shape[1] != SUPPORTED_CONV_TAPS) return error.InvalidShape;
    if (al.shape[0] != SUPPORTED_HV or dtb.shape[0] != SUPPORTED_HV) return error.InvalidShape;
    if (qsc.ndim == 1 and qsc.shape[0] != 1) return error.InvalidShape;
    if (ksc.ndim == 1 and ksc.shape[0] != 1) return error.InvalidShape;
    if (nw.shape[0] != SUPPORTED_DV) return error.InvalidShape;
    if (xr.shape[0] != qkv_rc.rows or xr.shape[1] != SUPPORTED_ROW_DIM) return error.InvalidShape;

    // Alignment for 16B `uint4`/`float4`, 8B `vec<bfloat, 4>`, 4B `vec<bfloat, 2>`/`float`, and 2B `bfloat`.
    if (!op_contract.isByteOffsetAligned(xi, 16) or
        !op_contract.isByteOffsetAligned(pk, 16) or
        !op_contract.isByteOffsetAligned(pv, 16) or
        !op_contract.isByteOffsetAligned(qkv, 8) or
        !op_contract.isByteOffsetAligned(cs, 8) or
        !op_contract.isByteOffsetAligned(si, 8) or
        !op_contract.isByteOffsetAligned(cw, 8) or
        !op_contract.isByteOffsetAligned(zb, 8) or
        !op_contract.isByteOffsetAligned(nw, 8) or
        !op_contract.isByteOffsetAligned(xr, 8) or
        !op_contract.isByteOffsetAligned(ci, 8) or
        !op_contract.isByteOffsetAligned(co, 8) or
        !op_contract.isByteOffsetAligned(so, 8) or
        !op_contract.isByteOffsetAligned(wab, 4) or
        !op_contract.isByteOffsetAligned(pg, 4) or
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
            .qs_stride = qs_stride,
            .k_dim = k_dim,
            .z_off = cfg.z_off,
            .z_stride = z_stride,
            .eps_bits = @bitCast(cfg.eps),
        },
        .elems = .init(.{
            .qkv = try op_contract.checkedMulU64(tl, qs_stride),
            .x_in = try op_contract.checkedMulU64(tl, k_dim),
            .w_ab = try op_contract.checkedMulU64(k_dim, 2 * SUPPORTED_HV),
            .conv_state = conv_elems,
            .state_in = st_elems,
            .conv_w = @as(u64, SUPPORTED_CONV_DIM) * SUPPORTED_CONV_TAPS,
            .a_log = SUPPORTED_HV,
            .dt_bias = SUPPORTED_HV,
            .q_scale = 1,
            .k_scale = 1,
            .z_buf = try op_contract.checkedMulU64(tl, z_stride),
            .norm_w = SUPPORTED_DV,
            .x_rot = try op_contract.checkedMulU64(tl, SUPPORTED_ROW_DIM),
            .pk = try op_contract.checkedMulU64(tl, SUPPORTED_HK * SUPPORTED_DK),
            .pv = try op_contract.checkedMulU64(tl, SUPPORTED_HV * SUPPORTED_DV),
            .pg = try op_contract.checkedMulU64(tl, SUPPORTED_HV * 2),
            .conv_in = try op_contract.checkedMulU64(SUPPORTED_CONV_STATE_ROWS + tl, SUPPORTED_CONV_DIM),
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
const DT_F32: op_contract.DTypeSet = op_contract.DTypeSet.only(.float32);

pub const VERIFY_1DISP_CONTRACT: op_contract.OpContract(Verify1DispArg, common.Route, Verify1DispConfig, Verify1DispDims) = .{
    .args = .init(.{
        .qkv = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .x_in = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .w_ab = roArg(op_contract.Rank.exact(2), DT_BF16),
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
        .pk = woArg(op_contract.Rank.range(3, 4), DT_F32),
        .pv = woArg(op_contract.Rank.range(3, 4), DT_F32),
        .pg = woArg(op_contract.Rank.range(3, 4), DT_F32),
        .conv_in = woArg(op_contract.Rank.range(2, 3), DT_BF16),
        .conv_out = woArg(op_contract.Rank.range(2, 3), DT_BF16),
        .state_out = woArg(op_contract.Rank.exact(4), DT_BF16),
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.gdn_verify_1disp_fused_ab_final_tl2_bf16_metal_fn,
            fusion_gen.gdn_verify_1disp_fused_ab_final_tl3_bf16_metal_fn,
            fusion_gen.gdn_verify_1disp_fused_ab_final_tl4_bf16_metal_fn,
            fusion_gen.gdn_verify_1disp_fused_ab_final_tl5_bf16_metal_fn,
            fusion_gen.gdn_verify_1disp_fused_ab_final_tl6_bf16_metal_fn,
            fusion_gen.gdn_verify_1disp_fused_ab_final_tl7_bf16_metal_fn,
            fusion_gen.gdn_verify_1disp_fused_ab_final_tl8_bf16_metal_fn,
        },
    }),
    .dims = validateVerify1DispDims,
};

pub fn encodeVerify1DispWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: Verify1DispSpec,
) common.DispatchError!common.DispatchResult {
    comptime {
        @setEvalBranchQuota(400_000);
        const RootT = @TypeOf(graphs.graph_gdn_verify_1disp_fused_ab_final_tl2_bf16.single);
        const roots = [_]RootT{
            graphs.graph_gdn_verify_1disp_fused_ab_final_tl2_bf16.single,
            graphs.graph_gdn_verify_1disp_fused_ab_final_tl3_bf16.single,
            graphs.graph_gdn_verify_1disp_fused_ab_final_tl4_bf16.single,
            graphs.graph_gdn_verify_1disp_fused_ab_final_tl5_bf16.single,
            graphs.graph_gdn_verify_1disp_fused_ab_final_tl6_bf16.single,
            graphs.graph_gdn_verify_1disp_fused_ab_final_tl7_bf16.single,
            graphs.graph_gdn_verify_1disp_fused_ab_final_tl8_bf16.single,
        };
        const r0 = roots[0];
        for ([_][]const u8{
            "qkv", "x_in", "w_ab", "conv_state", "state_in", "conv_w",
            "a_log", "dt_bias", "q_scale", "k_scale", "z_buf", "norm_w",
            "x_rot", "pk", "pv", "pg", "conv_in", "conv_out", "state_out",
        }) |nm| {
            for (roots[1..]) |ri| {
                if (common.bufSlot(r0, nm) != common.bufSlot(ri, nm))
                    @compileError("verify_1disp linear buffer slot mismatch: " ++ nm);
            }
        }
        for (roots[1..]) |ri| {
            if (common.paramsSlot(r0) != common.paramsSlot(ri))
                @compileError("verify_1disp linear params slot mismatch");
        }
    }
    const facts: op_contract.Facts(Verify1DispArg) = .init(.{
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
        .z_buf = spec.z_buf.facts(),
        .norm_w = spec.norm_w.facts(),
        .x_rot = spec.x_rot.facts(),
        .pk = spec.pk.facts(),
        .pv = spec.pv.facts(),
        .pg = spec.pg.facts(),
        .conv_in = spec.conv_in.facts(),
        .conv_out = spec.conv_out.facts(),
        .state_out = spec.state_out.facts(),
    });
    const v = try op_contract.validate(&VERIFY_1DISP_CONTRACT, .metal, &facts, .{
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

    const root = graphs.graph_gdn_verify_1disp_fused_ab_final_tl2_bf16.single;
    const p: graphs.Verify1DispParams = .{
        .qs_stride = v.dims.qs_stride,
        .k_dim = v.dims.k_dim,
        .z_off = v.dims.z_off,
        .z_stride = v.dims.z_stride,
        .eps_bits = v.dims.eps_bits,
    };
    const grid: [3]u32 = .{ 1, SUPPORTED_HV / 2, v.dims.batch };
    const tg: [3]u32 = .{ SIMD_WIDTH, 32, 1 };

    try enc.bindPipeline(v.ticket(), pso);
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
    try enc.setTensorReadOnly(spec.z_buf, comptime common.bufSlot(root, "z_buf"));
    try enc.setTensorReadOnly(spec.norm_w, comptime common.bufSlot(root, "norm_w"));
    try enc.setTensor(spec.x_rot, comptime common.bufSlot(root, "x_rot"));
    try enc.setTensor(spec.pk, comptime common.bufSlot(root, "pk"));
    try enc.setTensor(spec.pv, comptime common.bufSlot(root, "pv"));
    try enc.setTensor(spec.pg, comptime common.bufSlot(root, "pg"));
    try enc.setTensor(spec.conv_in, comptime common.bufSlot(root, "conv_in"));
    try enc.setTensor(spec.conv_out, comptime common.bufSlot(root, "conv_out"));
    try enc.setTensor(spec.state_out, comptime common.bufSlot(root, "state_out"));
    try enc.setValue(graphs.Verify1DispParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = common.graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

pub fn encodeVerify1Disp(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Verify1DispSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const qkv_rc = try extract2dOr3d(spec.qkv.facts());
    const tl = try op_contract.checkedPosDimU32(qkv_rc.rows);
    const bundle = try bundleForTl(tl);
    const pso = try cache.getOrCompileBundle(dev, bundle);
    return encodeVerify1DispWithPso(enc, pso, spec);
}

// ── Branching-Tree Verify (`LINEAR=0, STATE_OUT=0`, `TL in {3..8}`) ──────────

pub const Verify1DispTreeSpec = struct {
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
    /// Packed `[6 * TL]` i32: `[0..TL)` parent indices, `[TL..5*TL)` conv1d tap rows, `[5*TL..6*TL)` keep flags.
    parents: qs.Tensor,
    z_buf: qs.Tensor,
    norm_w: qs.Tensor,
    x_rot: qs.Tensor,
    pk: qs.Tensor,
    pv: qs.Tensor,
    pg: qs.Tensor,
    conv_in: qs.Tensor,
    z_off: u32 = graphs.SUPPORTED_Z_OFF,
    eps: f32 = 1e-6,
};

pub const Verify1DispTreeArg = enum(u8) {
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
    z_buf,
    norm_w,
    x_rot,
    pk,
    pv,
    pg,
    conv_in,
};

const DT_I32: op_contract.DTypeSet = op_contract.DTypeSet.only(.int32);

fn validateVerify1DispTreeDims(
    facts: *const op_contract.Facts(Verify1DispTreeArg),
    cfg: Verify1DispConfig,
) op_contract.Error!op_contract.Need(Verify1DispTreeArg, Verify1DispDims) {
    if (!std.math.isFinite(cfg.eps) or cfg.eps <= 0.0) return error.InvalidShape;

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
    const zb = facts.get(.z_buf) orelse return error.InvalidShape;
    const nw = facts.get(.norm_w) orelse return error.InvalidShape;
    const xr = facts.get(.x_rot) orelse return error.InvalidShape;
    const pk = facts.get(.pk) orelse return error.InvalidShape;
    const pv = facts.get(.pv) orelse return error.InvalidShape;
    const pg = facts.get(.pg) orelse return error.InvalidShape;
    const ci = facts.get(.conv_in) orelse return error.InvalidShape;

    const batch = try op_contract.checkedPosDimU32(si.shape[0]);
    if (batch > MAX_BATCH) return error.InvalidShape;

    const qkv_rc = try extract2dOr3d(qkv);
    const tl = try op_contract.checkedPosDimU32(qkv_rc.rows);
    if (!isServedTreeTl(tl)) return error.InvalidShape;
    const qs_stride = try op_contract.checkedPosDimU32(qkv_rc.cols);
    if (!isServedQsStride(qs_stride)) return error.InvalidShape;

    const x_rc = try extract2dOr3d(xi);
    if (x_rc.rows != qkv_rc.rows) return error.InvalidShape;
    const k_dim = try op_contract.checkedPosDimU32(x_rc.cols);
    if (k_dim != SUPPORTED_K_DIM) return error.InvalidShape;
    if (wab.shape[0] != @as(i32, @intCast(k_dim)) or wab.shape[1] != @as(i32, @intCast(2 * SUPPORTED_HV))) {
        return error.InvalidShape;
    }

    if (par.shape[0] != @as(i32, @intCast(6 * tl))) return error.InvalidShape;

    const z_rc = try extract2dOr3d(zb);
    if (z_rc.rows != qkv_rc.rows) return error.InvalidShape;
    const z_stride = try op_contract.checkedPosDimU32(z_rc.cols);
    if (!isServedZLayout(z_stride, cfg.z_off)) return error.InvalidShape;

    const cs_rc = try extract2dOr3d(cs);
    const ci_rc = try extract2dOr3d(ci);
    if (cs_rc.rows != SUPPORTED_CONV_STATE_ROWS or cs_rc.cols != SUPPORTED_CONV_DIM) return error.InvalidShape;
    if (ci_rc.rows != @as(i32, @intCast(SUPPORTED_CONV_STATE_ROWS + tl)) or ci_rc.cols != SUPPORTED_CONV_DIM) return error.InvalidShape;

    if (si.shape[1] != SUPPORTED_HV or si.shape[2] != SUPPORTED_DV or si.shape[3] != SUPPORTED_DK) return error.InvalidShape;

    const pk_d = try extract3dOr4d(pk);
    const pv_d = try extract3dOr4d(pv);
    const pg_d = try extract3dOr4d(pg);
    if (pk_d.d0 != qkv_rc.rows or pk_d.d1 != SUPPORTED_HK or pk_d.d2 != SUPPORTED_DK) return error.InvalidShape;
    if (pv_d.d0 != qkv_rc.rows or pv_d.d1 != SUPPORTED_HV or pv_d.d2 != SUPPORTED_DV) return error.InvalidShape;
    if (pg_d.d0 != qkv_rc.rows or pg_d.d1 != SUPPORTED_HV or pg_d.d2 != 2) return error.InvalidShape;

    if (cw.shape[0] != SUPPORTED_CONV_DIM or cw.shape[1] != SUPPORTED_CONV_TAPS) return error.InvalidShape;
    if (al.shape[0] != SUPPORTED_HV or dtb.shape[0] != SUPPORTED_HV) return error.InvalidShape;
    if (qsc.ndim == 1 and qsc.shape[0] != 1) return error.InvalidShape;
    if (ksc.ndim == 1 and ksc.shape[0] != 1) return error.InvalidShape;
    if (nw.shape[0] != SUPPORTED_DV) return error.InvalidShape;
    if (xr.shape[0] != qkv_rc.rows or xr.shape[1] != SUPPORTED_ROW_DIM) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(xi, 16) or
        !op_contract.isByteOffsetAligned(pk, 16) or
        !op_contract.isByteOffsetAligned(pv, 16) or
        !op_contract.isByteOffsetAligned(qkv, 8) or
        !op_contract.isByteOffsetAligned(cs, 8) or
        !op_contract.isByteOffsetAligned(si, 8) or
        !op_contract.isByteOffsetAligned(cw, 8) or
        !op_contract.isByteOffsetAligned(zb, 8) or
        !op_contract.isByteOffsetAligned(nw, 8) or
        !op_contract.isByteOffsetAligned(xr, 8) or
        !op_contract.isByteOffsetAligned(ci, 8) or
        !op_contract.isByteOffsetAligned(wab, 4) or
        !op_contract.isByteOffsetAligned(par, 4) or
        !op_contract.isByteOffsetAligned(pg, 4) or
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
            .qs_stride = qs_stride,
            .k_dim = k_dim,
            .z_off = cfg.z_off,
            .z_stride = z_stride,
            .eps_bits = @bitCast(cfg.eps),
        },
        .elems = .init(.{
            .qkv = try op_contract.checkedMulU64(tl, qs_stride),
            .x_in = try op_contract.checkedMulU64(tl, k_dim),
            .w_ab = try op_contract.checkedMulU64(k_dim, 2 * SUPPORTED_HV),
            .conv_state = conv_elems,
            .state_in = st_elems,
            .conv_w = @as(u64, SUPPORTED_CONV_DIM) * SUPPORTED_CONV_TAPS,
            .a_log = SUPPORTED_HV,
            .dt_bias = SUPPORTED_HV,
            .q_scale = 1,
            .k_scale = 1,
            .parents = @as(u64, 6) * tl,
            .z_buf = try op_contract.checkedMulU64(tl, z_stride),
            .norm_w = SUPPORTED_DV,
            .x_rot = try op_contract.checkedMulU64(tl, SUPPORTED_ROW_DIM),
            .pk = try op_contract.checkedMulU64(tl, SUPPORTED_HK * SUPPORTED_DK),
            .pv = try op_contract.checkedMulU64(tl, SUPPORTED_HV * SUPPORTED_DV),
            .pg = try op_contract.checkedMulU64(tl, SUPPORTED_HV * 2),
            .conv_in = try op_contract.checkedMulU64(SUPPORTED_CONV_STATE_ROWS + tl, SUPPORTED_CONV_DIM),
        }),
    };
}

pub const VERIFY_1DISP_TREE_CONTRACT: op_contract.OpContract(Verify1DispTreeArg, common.Route, Verify1DispConfig, Verify1DispDims) = .{
    .args = .init(.{
        .qkv = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .x_in = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .w_ab = roArg(op_contract.Rank.exact(2), DT_BF16),
        .conv_state = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .state_in = roArg(op_contract.Rank.exact(4), DT_BF16),
        .conv_w = roArg(op_contract.Rank.exact(2), DT_BF16),
        .a_log = roArg(op_contract.Rank.exact(1), DT_BF16),
        .dt_bias = roArg(op_contract.Rank.exact(1), DT_BF16),
        .q_scale = roArg(op_contract.Rank.range(0, 1), DT_BF16),
        .k_scale = roArg(op_contract.Rank.range(0, 1), DT_BF16),
        .parents = roArg(op_contract.Rank.exact(1), DT_I32),
        .z_buf = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .norm_w = roArg(op_contract.Rank.exact(1), DT_BF16),
        .x_rot = woArg(op_contract.Rank.exact(2), DT_BF16),
        .pk = woArg(op_contract.Rank.range(3, 4), DT_F32),
        .pv = woArg(op_contract.Rank.range(3, 4), DT_F32),
        .pg = woArg(op_contract.Rank.range(3, 4), DT_F32),
        .conv_in = woArg(op_contract.Rank.range(2, 3), DT_BF16),
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.gdn_verify_1disp_fused_ab_tree_tl3_bf16_metal_fn,
            fusion_gen.gdn_verify_1disp_fused_ab_tree_tl4_bf16_metal_fn,
            fusion_gen.gdn_verify_1disp_fused_ab_tree_tl5_bf16_metal_fn,
            fusion_gen.gdn_verify_1disp_fused_ab_tree_tl6_bf16_metal_fn,
            fusion_gen.gdn_verify_1disp_fused_ab_tree_tl7_bf16_metal_fn,
            fusion_gen.gdn_verify_1disp_fused_ab_tree_tl8_bf16_metal_fn,
        },
    }),
    .dims = validateVerify1DispTreeDims,
};

pub fn encodeVerify1DispTreeWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: Verify1DispTreeSpec,
) common.DispatchError!common.DispatchResult {
    comptime {
        @setEvalBranchQuota(400_000);
        const RootT = @TypeOf(graphs.graph_gdn_verify_1disp_fused_ab_tree_tl3_bf16.single);
        const roots = [_]RootT{
            graphs.graph_gdn_verify_1disp_fused_ab_tree_tl3_bf16.single,
            graphs.graph_gdn_verify_1disp_fused_ab_tree_tl4_bf16.single,
            graphs.graph_gdn_verify_1disp_fused_ab_tree_tl5_bf16.single,
            graphs.graph_gdn_verify_1disp_fused_ab_tree_tl6_bf16.single,
            graphs.graph_gdn_verify_1disp_fused_ab_tree_tl7_bf16.single,
            graphs.graph_gdn_verify_1disp_fused_ab_tree_tl8_bf16.single,
        };
        const r0 = roots[0];
        for ([_][]const u8{
            "qkv", "x_in", "w_ab", "conv_state", "state_in", "conv_w",
            "a_log", "dt_bias", "q_scale", "k_scale", "parents", "z_buf", "norm_w",
            "x_rot", "pk", "pv", "pg", "conv_in",
        }) |nm| {
            for (roots[1..]) |ri| {
                if (common.bufSlot(r0, nm) != common.bufSlot(ri, nm))
                    @compileError("verify_1disp tree buffer slot mismatch: " ++ nm);
            }
        }
        for (roots[1..]) |ri| {
            if (common.paramsSlot(r0) != common.paramsSlot(ri))
                @compileError("verify_1disp tree params slot mismatch");
        }
    }
    const facts: op_contract.Facts(Verify1DispTreeArg) = .init(.{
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
        .z_buf = spec.z_buf.facts(),
        .norm_w = spec.norm_w.facts(),
        .x_rot = spec.x_rot.facts(),
        .pk = spec.pk.facts(),
        .pv = spec.pv.facts(),
        .pg = spec.pg.facts(),
        .conv_in = spec.conv_in.facts(),
    });
    const v = try op_contract.validate(&VERIFY_1DISP_TREE_CONTRACT, .metal, &facts, .{
        .z_off = spec.z_off,
        .eps = spec.eps,
    });
    const bundle = try treeBundleForTl(v.dims.tl);
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.UnvalidatedDispatch;
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = try smemBytesForTl(v.dims.tl),
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < TG_THREADS) return error.OccupancyFloorFailed;

    const root = graphs.graph_gdn_verify_1disp_fused_ab_tree_tl3_bf16.single;
    const p: graphs.Verify1DispParams = .{
        .qs_stride = v.dims.qs_stride,
        .k_dim = v.dims.k_dim,
        .z_off = v.dims.z_off,
        .z_stride = v.dims.z_stride,
        .eps_bits = v.dims.eps_bits,
    };
    const grid: [3]u32 = .{ 1, SUPPORTED_HV / 2, v.dims.batch };
    const tg: [3]u32 = .{ SIMD_WIDTH, 32, 1 };

    try enc.bindPipeline(v.ticket(), pso);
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
    try enc.setTensorReadOnly(spec.z_buf, comptime common.bufSlot(root, "z_buf"));
    try enc.setTensorReadOnly(spec.norm_w, comptime common.bufSlot(root, "norm_w"));
    try enc.setTensor(spec.x_rot, comptime common.bufSlot(root, "x_rot"));
    try enc.setTensor(spec.pk, comptime common.bufSlot(root, "pk"));
    try enc.setTensor(spec.pv, comptime common.bufSlot(root, "pv"));
    try enc.setTensor(spec.pg, comptime common.bufSlot(root, "pg"));
    try enc.setTensor(spec.conv_in, comptime common.bufSlot(root, "conv_in"));
    try enc.setValue(graphs.Verify1DispParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = common.graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

pub fn encodeVerify1DispTree(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Verify1DispTreeSpec,
) common.DispatchError!common.DispatchResult {
    const qkv_rc = try extract2dOr3d(spec.qkv.facts());
    const tl = try op_contract.checkedPosDimU32(qkv_rc.rows);
    const bundle = try treeBundleForTl(tl);
    const pso = try cache.getOrCompileBundle(dev, bundle);
    return encodeVerify1DispTreeWithPso(enc, pso, spec);
}

// ── Split-DV Linear Verify (`DV_SPLIT=4`, 128 TGs, TG=256) + 2-Dispatch ──────

pub const Verify1DispSplitStateSpec = struct {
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
    /// Intermediate `y` `[T, 32, 128]` or `[1, T, 32, 128]`, BF16, row-contiguous, 8B aligned.
    y_out: qs.Tensor,
    pk: qs.Tensor,
    pv: qs.Tensor,
    pg: qs.Tensor,
    conv_in: qs.Tensor,
    conv_out: qs.Tensor,
    state_out: qs.Tensor,
};

pub const Verify1DispSplit2DispSpec = struct {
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
    z_buf: qs.Tensor,
    norm_w: qs.Tensor,
    /// SLC-resident intermediate `[T, 32, 128]` or `[1, T, 32, 128]`, BF16, row-contiguous, 8B aligned.
    y_scratch: qs.Tensor,
    x_rot: qs.Tensor,
    pk: qs.Tensor,
    pv: qs.Tensor,
    pg: qs.Tensor,
    conv_in: qs.Tensor,
    conv_out: qs.Tensor,
    state_out: qs.Tensor,
    z_off: u32 = 0,
    eps: f32 = 1e-6,
};

pub const Verify1DispSplitArg = enum(u8) {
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

pub const Verify1DispSplitDims = struct {
    batch: u32,
    tl: u32,
    qs_stride: u32,
    k_dim: u32,
};

fn validateVerify1DispSplitDims(
    facts: *const op_contract.Facts(Verify1DispSplitArg),
    _: void,
) op_contract.Error!op_contract.Need(Verify1DispSplitArg, Verify1DispSplitDims) {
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

    const batch = try op_contract.checkedPosDimU32(si.shape[0]);
    if (batch > MAX_BATCH) return error.InvalidShape;

    const qkv_rc = try extract2dOr3d(qkv);
    const tl = try op_contract.checkedPosDimU32(qkv_rc.rows);
    if (!isServedTl(tl)) return error.InvalidShape;
    const qs_stride = try op_contract.checkedPosDimU32(qkv_rc.cols);
    if (!isServedQsStride(qs_stride)) return error.InvalidShape;

    const x_rc = try extract2dOr3d(xi);
    if (x_rc.rows != qkv_rc.rows) return error.InvalidShape;
    const k_dim = try op_contract.checkedPosDimU32(x_rc.cols);
    if (k_dim != SUPPORTED_K_DIM) return error.InvalidShape;
    if (wab.shape[0] != @as(i32, @intCast(k_dim)) or wab.shape[1] != @as(i32, @intCast(2 * SUPPORTED_HV))) {
        return error.InvalidShape;
    }

    const cs_rc = try extract2dOr3d(cs);
    const ci_rc = try extract2dOr3d(ci);
    const co_rc = try extract2dOr3d(co);
    if (cs_rc.rows != SUPPORTED_CONV_STATE_ROWS or cs_rc.cols != SUPPORTED_CONV_DIM) return error.InvalidShape;
    if (ci_rc.rows != @as(i32, @intCast(SUPPORTED_CONV_STATE_ROWS + tl)) or ci_rc.cols != SUPPORTED_CONV_DIM) return error.InvalidShape;
    if (co_rc.rows != SUPPORTED_CONV_STATE_ROWS or co_rc.cols != SUPPORTED_CONV_DIM) return error.InvalidShape;

    if (si.shape[1] != SUPPORTED_HV or si.shape[2] != SUPPORTED_DV or si.shape[3] != SUPPORTED_DK) return error.InvalidShape;
    if (so.shape[0] != si.shape[0] or so.shape[1] != SUPPORTED_HV or so.shape[2] != SUPPORTED_DV or so.shape[3] != SUPPORTED_DK) return error.InvalidShape;

    const yo_d = try extract3dOr4d(yo);
    if (yo_d.d0 != qkv_rc.rows or yo_d.d1 != SUPPORTED_HV or yo_d.d2 != SUPPORTED_DV) return error.InvalidShape;

    const pk_d = try extract3dOr4d(pk);
    const pv_d = try extract3dOr4d(pv);
    const pg_d = try extract3dOr4d(pg);
    if (pk_d.d0 != qkv_rc.rows or pk_d.d1 != SUPPORTED_HK or pk_d.d2 != SUPPORTED_DK) return error.InvalidShape;
    if (pv_d.d0 != qkv_rc.rows or pv_d.d1 != SUPPORTED_HV or pv_d.d2 != SUPPORTED_DV) return error.InvalidShape;
    if (pg_d.d0 != qkv_rc.rows or pg_d.d1 != SUPPORTED_HV or pg_d.d2 != 2) return error.InvalidShape;

    if (cw.shape[0] != SUPPORTED_CONV_DIM or cw.shape[1] != SUPPORTED_CONV_TAPS) return error.InvalidShape;
    if (al.shape[0] != SUPPORTED_HV or dtb.shape[0] != SUPPORTED_HV) return error.InvalidShape;
    if (qsc.ndim == 1 and qsc.shape[0] != 1) return error.InvalidShape;
    if (ksc.ndim == 1 and ksc.shape[0] != 1) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(xi, 16) or
        !op_contract.isByteOffsetAligned(pk, 16) or
        !op_contract.isByteOffsetAligned(pv, 16) or
        !op_contract.isByteOffsetAligned(qkv, 8) or
        !op_contract.isByteOffsetAligned(cs, 8) or
        !op_contract.isByteOffsetAligned(si, 8) or
        !op_contract.isByteOffsetAligned(cw, 8) or
        !op_contract.isByteOffsetAligned(yo, 8) or
        !op_contract.isByteOffsetAligned(ci, 8) or
        !op_contract.isByteOffsetAligned(co, 8) or
        !op_contract.isByteOffsetAligned(so, 8) or
        !op_contract.isByteOffsetAligned(wab, 4) or
        !op_contract.isByteOffsetAligned(pg, 4) or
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
            .qs_stride = qs_stride,
            .k_dim = k_dim,
        },
        .elems = .init(.{
            .qkv = try op_contract.checkedMulU64(tl, qs_stride),
            .x_in = try op_contract.checkedMulU64(tl, k_dim),
            .w_ab = try op_contract.checkedMulU64(k_dim, 2 * SUPPORTED_HV),
            .conv_state = conv_elems,
            .state_in = st_elems,
            .conv_w = @as(u64, SUPPORTED_CONV_DIM) * SUPPORTED_CONV_TAPS,
            .a_log = SUPPORTED_HV,
            .dt_bias = SUPPORTED_HV,
            .q_scale = 1,
            .k_scale = 1,
            .y_out = try op_contract.checkedMulU64(tl, SUPPORTED_ROW_DIM),
            .pk = try op_contract.checkedMulU64(tl, SUPPORTED_HK * SUPPORTED_DK),
            .pv = try op_contract.checkedMulU64(tl, SUPPORTED_HV * SUPPORTED_DV),
            .pg = try op_contract.checkedMulU64(tl, SUPPORTED_HV * 2),
            .conv_in = try op_contract.checkedMulU64(SUPPORTED_CONV_STATE_ROWS + tl, SUPPORTED_CONV_DIM),
            .conv_out = conv_elems,
            .state_out = st_elems,
        }),
    };
}

pub const VERIFY_1DISP_SPLIT4_CONTRACT: op_contract.OpContract(Verify1DispSplitArg, common.Route, void, Verify1DispSplitDims) = .{
    .args = .init(.{
        .qkv = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .x_in = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .w_ab = roArg(op_contract.Rank.exact(2), DT_BF16),
        .conv_state = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .state_in = roArg(op_contract.Rank.exact(4), DT_BF16),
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
        .state_out = woArg(op_contract.Rank.exact(4), DT_BF16),
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.gdn_verify_1disp_split4_tl2_bf16_metal_fn,
            fusion_gen.gdn_verify_1disp_split4_tl3_bf16_metal_fn,
            fusion_gen.gdn_verify_1disp_split4_tl4_bf16_metal_fn,
            fusion_gen.gdn_verify_1disp_split4_tl5_bf16_metal_fn,
            fusion_gen.gdn_verify_1disp_split4_tl6_bf16_metal_fn,
            fusion_gen.gdn_verify_1disp_split4_tl7_bf16_metal_fn,
            fusion_gen.gdn_verify_1disp_split4_tl8_bf16_metal_fn,
        },
    }),
    .dims = validateVerify1DispSplitDims,
};

pub fn encodeVerify1DispSplitStateWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: Verify1DispSplitStateSpec,
) common.DispatchError!common.DispatchResult {
    comptime {
        @setEvalBranchQuota(400_000);
        const RootT = @TypeOf(graphs.graph_gdn_verify_1disp_split4_tl2_bf16.single);
        const roots = [_]RootT{
            graphs.graph_gdn_verify_1disp_split4_tl2_bf16.single,
            graphs.graph_gdn_verify_1disp_split4_tl3_bf16.single,
            graphs.graph_gdn_verify_1disp_split4_tl4_bf16.single,
            graphs.graph_gdn_verify_1disp_split4_tl5_bf16.single,
            graphs.graph_gdn_verify_1disp_split4_tl6_bf16.single,
            graphs.graph_gdn_verify_1disp_split4_tl7_bf16.single,
            graphs.graph_gdn_verify_1disp_split4_tl8_bf16.single,
        };
        const r0 = roots[0];
        for ([_][]const u8{
            "qkv", "x_in", "w_ab", "conv_state", "state_in", "conv_w",
            "a_log", "dt_bias", "q_scale", "k_scale", "y_out",
            "pk", "pv", "pg", "conv_in", "conv_out", "state_out",
        }) |nm| {
            for (roots[1..]) |ri| {
                if (common.bufSlot(r0, nm) != common.bufSlot(ri, nm))
                    @compileError("verify_1disp_split4 buffer slot mismatch: " ++ nm);
            }
        }
        for (roots[1..]) |ri| {
            if (common.paramsSlot(r0) != common.paramsSlot(ri))
                @compileError("verify_1disp_split4 params slot mismatch");
        }
    }
    const facts: op_contract.Facts(Verify1DispSplitArg) = .init(.{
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
    const v = try op_contract.validate(&VERIFY_1DISP_SPLIT4_CONTRACT, .metal, &facts, {});
    const bundle = try split4BundleForTl(v.dims.tl);
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.UnvalidatedDispatch;
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = try split4SmemBytesForTl(v.dims.tl),
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < SPLIT4_TG_THREADS) return error.OccupancyFloorFailed;

    const root = graphs.graph_gdn_verify_1disp_split4_tl2_bf16.single;
    const p: graphs.Verify1DispSplitParams = .{
        .qs_stride = v.dims.qs_stride,
        .k_dim = v.dims.k_dim,
    };
    const grid: [3]u32 = .{ SPLIT4_DV_SPLIT, SUPPORTED_HV, v.dims.batch };
    const tg: [3]u32 = .{ SIMD_WIDTH, 8, 1 };

    try enc.bindPipeline(v.ticket(), pso);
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
    try enc.setValue(graphs.Verify1DispSplitParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = common.graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

pub fn encodeVerify1DispSplitState(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Verify1DispSplitStateSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const qkv_rc = try extract2dOr3d(spec.qkv.facts());
    const tl = try op_contract.checkedPosDimU32(qkv_rc.rows);
    const bundle = try split4BundleForTl(tl);
    const pso = try cache.getOrCompileBundle(dev, bundle);
    return encodeVerify1DispSplitStateWithPso(enc, pso, spec);
}

/// 2-dispatch split-DV linear verify (128-TG state recurrence + barrier + `GdnNormGateRotCore`),
/// bit-exact 0-ULP with `encodeVerify1Disp` across all 7 outputs while scaling 16 TGs -> 128 TGs.
/// Validates both contracts (`VERIFY_1DISP_SPLIT4_CONTRACT` and `NORM_GATE_ROT_CONTRACT`) up front
/// so any bad `z_buf`/`norm_w`/`x_rot`/`z_off`/`eps` refuses before encoding the state dispatch.
pub fn encodeVerify1DispSplit2Disp(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Verify1DispSplit2DispSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const state_facts: op_contract.Facts(Verify1DispSplitArg) = .init(.{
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
        .y_out = spec.y_scratch.facts(),
        .pk = spec.pk.facts(),
        .pv = spec.pv.facts(),
        .pg = spec.pg.facts(),
        .conv_in = spec.conv_in.facts(),
        .conv_out = spec.conv_out.facts(),
        .state_out = spec.state_out.facts(),
    });
    _ = try op_contract.validate(&VERIFY_1DISP_SPLIT4_CONTRACT, .metal, &state_facts, {});
    const ngr_facts: op_contract.Facts(norm_gate_rot.NormGateRotArg) = .init(.{
        .y = spec.y_scratch.facts(),
        .z_buf = spec.z_buf.facts(),
        .norm_w = spec.norm_w.facts(),
        .x_rot = spec.x_rot.facts(),
    });
    _ = try op_contract.validate(&norm_gate_rot.NORM_GATE_ROT_CONTRACT, .metal, &ngr_facts, .{
        .z_off = spec.z_off,
        .eps = spec.eps,
    });
    const res = try encodeVerify1DispSplitState(dev, cache, enc, .{
        .qkv = spec.qkv,
        .x_in = spec.x_in,
        .w_ab = spec.w_ab,
        .conv_state = spec.conv_state,
        .state_in = spec.state_in,
        .conv_w = spec.conv_w,
        .a_log = spec.a_log,
        .dt_bias = spec.dt_bias,
        .q_scale = spec.q_scale,
        .k_scale = spec.k_scale,
        .y_out = spec.y_scratch,
        .pk = spec.pk,
        .pv = spec.pv,
        .pg = spec.pg,
        .conv_in = spec.conv_in,
        .conv_out = spec.conv_out,
        .state_out = spec.state_out,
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

test "gdn/verify_1disp: comptime ABI slots, TL={2,3,4} domain, read-only aliasing, and PSO guard" {
    const root = graphs.graph_gdn_verify_1disp_fused_ab_final_tl2_bf16.single;
    try std.testing.expectEqual(@as(u32, 0), comptime common.bufSlot(root, "qkv"));
    try std.testing.expectEqual(@as(u32, 11), comptime common.bufSlot(root, "norm_w"));
    try std.testing.expectEqual(@as(u32, 12), comptime common.bufSlot(root, "x_rot"));
    try std.testing.expectEqual(@as(u32, 18), comptime common.bufSlot(root, "state_out"));
    try std.testing.expectEqual(@as(u32, 19), comptime common.paramsSlot(root));

    const mk = struct {
        fn facts(t: usize) op_contract.Facts(Verify1DispArg) {
            return .init(.{
                .qkv = common.makeFakeFacts(&.{ 1, t, graphs.SUPPORTED_QKV_STRIDE }, .bfloat16, 1),
                .x_in = common.makeFakeFacts(&.{ 1, t, SUPPORTED_K_DIM }, .bfloat16, 2),
                .w_ab = common.makeFakeFacts(&.{ SUPPORTED_K_DIM, 2 * SUPPORTED_HV }, .bfloat16, 3),
                .conv_state = common.makeFakeFacts(&.{ 1, SUPPORTED_CONV_STATE_ROWS, SUPPORTED_CONV_DIM }, .bfloat16, 4),
                .state_in = common.makeFakeFacts(&.{ MAX_BATCH, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .bfloat16, 5),
                .conv_w = common.makeFakeFacts(&.{ SUPPORTED_CONV_DIM, SUPPORTED_CONV_TAPS }, .bfloat16, 6),
                .a_log = common.makeFakeFacts(&.{SUPPORTED_HV}, .bfloat16, 7),
                .dt_bias = common.makeFakeFacts(&.{SUPPORTED_HV}, .bfloat16, 8),
                .q_scale = common.makeFakeFacts(&.{1}, .bfloat16, 9),
                .k_scale = common.makeFakeFacts(&.{1}, .bfloat16, 10),
                .z_buf = common.makeFakeFacts(&.{ 1, t, graphs.SUPPORTED_Z_STRIDE }, .bfloat16, 1), // aliases qkv
                .norm_w = common.makeFakeFacts(&.{SUPPORTED_DV}, .bfloat16, 11),
                .x_rot = common.makeFakeFacts(&.{ t, SUPPORTED_ROW_DIM }, .bfloat16, 12),
                .pk = common.makeFakeFacts(&.{ 1, t, SUPPORTED_HK, SUPPORTED_DK }, .float32, 13),
                .pv = common.makeFakeFacts(&.{ 1, t, SUPPORTED_HV, SUPPORTED_DV }, .float32, 14),
                .pg = common.makeFakeFacts(&.{ 1, t, SUPPORTED_HV, 2 }, .float32, 15),
                .conv_in = common.makeFakeFacts(&.{ 1, SUPPORTED_CONV_STATE_ROWS + t, SUPPORTED_CONV_DIM }, .bfloat16, 16),
                .conv_out = common.makeFakeFacts(&.{ 1, SUPPORTED_CONV_STATE_ROWS, SUPPORTED_CONV_DIM }, .bfloat16, 17),
                .state_out = common.makeFakeFacts(&.{ MAX_BATCH, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .bfloat16, 18),
            });
        }
    }.facts;

    const cfg_joined: Verify1DispConfig = .{ .z_off = graphs.SUPPORTED_Z_OFF };
    inline for (SERVED_TLS) |tl| {
        const v = try op_contract.validate(&VERIFY_1DISP_CONTRACT, .metal, &mk(tl), cfg_joined);
        try std.testing.expectEqual(tl, v.dims.tl);
        _ = try bundleForTl(tl);
        _ = try smemBytesForTl(tl);
    }

    // Unserved TL boundaries (0, 1, 9, 10, 11, 12) fail closed.
    for ([_]usize{ 0, 1, 9, 10, 11, 12 }) |bad_t| {
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&VERIFY_1DISP_CONTRACT, .metal, &mk(bad_t), cfg_joined));
        try std.testing.expectError(error.InvalidShape, bundleForTl(@intCast(bad_t)));
    }

    // Branching-tree contract: TL in {3..8} accepted; {0, 1, 2, 9, 10, 11, 12} refused; aliasing refused.
    const mkTree = struct {
        fn facts(t: usize) op_contract.Facts(Verify1DispTreeArg) {
            return .init(.{
                .qkv = common.makeFakeFacts(&.{ 1, t, graphs.SUPPORTED_QKV_STRIDE }, .bfloat16, 1),
                .x_in = common.makeFakeFacts(&.{ 1, t, SUPPORTED_K_DIM }, .bfloat16, 2),
                .w_ab = common.makeFakeFacts(&.{ SUPPORTED_K_DIM, 2 * SUPPORTED_HV }, .bfloat16, 3),
                .conv_state = common.makeFakeFacts(&.{ 1, SUPPORTED_CONV_STATE_ROWS, SUPPORTED_CONV_DIM }, .bfloat16, 4),
                .state_in = common.makeFakeFacts(&.{ MAX_BATCH, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .bfloat16, 5),
                .conv_w = common.makeFakeFacts(&.{ SUPPORTED_CONV_DIM, SUPPORTED_CONV_TAPS }, .bfloat16, 6),
                .a_log = common.makeFakeFacts(&.{SUPPORTED_HV}, .bfloat16, 7),
                .dt_bias = common.makeFakeFacts(&.{SUPPORTED_HV}, .bfloat16, 8),
                .q_scale = common.makeFakeFacts(&.{1}, .bfloat16, 9),
                .k_scale = common.makeFakeFacts(&.{1}, .bfloat16, 10),
                .parents = common.makeFakeFacts(&.{6 * t}, .int32, 11),
                .z_buf = common.makeFakeFacts(&.{ 1, t, graphs.SUPPORTED_Z_STRIDE }, .bfloat16, 1),
                .norm_w = common.makeFakeFacts(&.{SUPPORTED_DV}, .bfloat16, 12),
                .x_rot = common.makeFakeFacts(&.{ t, SUPPORTED_ROW_DIM }, .bfloat16, 13),
                .pk = common.makeFakeFacts(&.{ 1, t, SUPPORTED_HK, SUPPORTED_DK }, .float32, 14),
                .pv = common.makeFakeFacts(&.{ 1, t, SUPPORTED_HV, SUPPORTED_DV }, .float32, 15),
                .pg = common.makeFakeFacts(&.{ 1, t, SUPPORTED_HV, 2 }, .float32, 16),
                .conv_in = common.makeFakeFacts(&.{ 1, SUPPORTED_CONV_STATE_ROWS + t, SUPPORTED_CONV_DIM }, .bfloat16, 17),
            });
        }
    }.facts;
    inline for (SERVED_TREE_TLS) |tl| {
        const vt = try op_contract.validate(&VERIFY_1DISP_TREE_CONTRACT, .metal, &mkTree(tl), cfg_joined);
        try std.testing.expectEqual(tl, vt.dims.tl);
        _ = try treeBundleForTl(tl);
    }
    for ([_]usize{ 0, 1, 2, 9, 10, 11, 12 }) |bad_t| {
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&VERIFY_1DISP_TREE_CONTRACT, .metal, &mkTree(bad_t), cfg_joined));
        try std.testing.expectError(error.InvalidShape, treeBundleForTl(@intCast(bad_t)));
    }
    var bad_tree_alias = mkTree(4);
    bad_tree_alias.set(.conv_in, common.makeFakeFacts(&.{ 1, SUPPORTED_CONV_STATE_ROWS + 4, SUPPORTED_CONV_DIM }, .bfloat16, 4));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&VERIFY_1DISP_TREE_CONTRACT, .metal, &bad_tree_alias, cfg_joined));

    // Aliasing live state_in or conv_state with outputs MUST fail closed.
    var bad_st_alias = mk(3);
    bad_st_alias.set(.state_out, common.makeFakeFacts(&.{ MAX_BATCH, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .bfloat16, 5));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&VERIFY_1DISP_CONTRACT, .metal, &bad_st_alias, cfg_joined));

    var bad_conv_alias = mk(3);
    bad_conv_alias.set(.conv_out, common.makeFakeFacts(&.{ 1, SUPPORTED_CONV_STATE_ROWS, SUPPORTED_CONV_DIM }, .bfloat16, 4));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&VERIFY_1DISP_CONTRACT, .metal, &bad_conv_alias, cfg_joined));

    var bad_convin_alias = mk(3);
    bad_convin_alias.set(.conv_in, common.makeFakeFacts(&.{ 1, SUPPORTED_CONV_STATE_ROWS + 3, SUPPORTED_CONV_DIM }, .bfloat16, 4));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&VERIFY_1DISP_CONTRACT, .metal, &bad_convin_alias, cfg_joined));

    var bad_pk_alias = mk(3);
    bad_pk_alias.set(.pk, common.makeFakeFacts(&.{ 1, 3, SUPPORTED_HK, SUPPORTED_DK }, .float32, 5));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&VERIFY_1DISP_CONTRACT, .metal, &bad_pk_alias, cfg_joined));

    var bad_pv_alias = mk(3);
    bad_pv_alias.set(.pv, common.makeFakeFacts(&.{ 1, 3, SUPPORTED_HV, SUPPORTED_DV }, .float32, 5));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&VERIFY_1DISP_CONTRACT, .metal, &bad_pv_alias, cfg_joined));

    var bad_pg_alias = mk(3);
    bad_pg_alias.set(.pg, common.makeFakeFacts(&.{ 1, 3, SUPPORTED_HV, 2 }, .float32, 5));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&VERIFY_1DISP_CONTRACT, .metal, &bad_pg_alias, cfg_joined));

    var bad_xrot_alias = mk(3);
    bad_xrot_alias.set(.x_rot, common.makeFakeFacts(&.{ 3, SUPPORTED_ROW_DIM }, .bfloat16, 5));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&VERIFY_1DISP_CONTRACT, .metal, &bad_xrot_alias, cfg_joined));

    // Partial-overlap inside state_in's backing buffer (non-zero byte_offset) MUST also fail closed.
    var bad_partial_alias = mk(3);
    var partial_so = common.makeFakeFacts(&.{ MAX_BATCH, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .bfloat16, 5);
    partial_so.byte_offset = 4096;
    bad_partial_alias.set(.state_out, partial_so);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&VERIFY_1DISP_CONTRACT, .metal, &bad_partial_alias, cfg_joined));

    // Alignment refusals for 16B x_in/pk/pv.
    var bad_align = mk(3);
    var xi_unaligned = common.makeFakeFacts(&.{ 1, 3, SUPPORTED_K_DIM }, .bfloat16, 2);
    xi_unaligned.byte_offset = 8;
    bad_align.set(.x_in, xi_unaligned);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&VERIFY_1DISP_CONTRACT, .metal, &bad_align, cfg_joined));

    // Mismatched TL PSO (TL=2 PSO with TL=3 tensors) fails closed with UnvalidatedDispatch.
    var dummy_enc: qs.Encoder = undefined;
    var tl2_pso: qs.Pipeline = undefined;
    tl2_pso.max_tg_threads = 1024;
    tl2_pso.simd_width = 32;
    tl2_pso.kernel_id = op_contract.kernelId((try bundleForTl(2)).fn_name_z);
    const qkv3 = makeDummyTensor(&.{ 1, 3, graphs.SUPPORTED_QKV_STRIDE }, .bfloat16, 1);
    const tl3_spec: Verify1DispSpec = .{
        .qkv = qkv3,
        .x_in = makeDummyTensor(&.{ 1, 3, SUPPORTED_K_DIM }, .bfloat16, 2),
        .w_ab = makeDummyTensor(&.{ SUPPORTED_K_DIM, 2 * SUPPORTED_HV }, .bfloat16, 3),
        .conv_state = makeDummyTensor(&.{ 1, SUPPORTED_CONV_STATE_ROWS, SUPPORTED_CONV_DIM }, .bfloat16, 4),
        .state_in = makeDummyTensor(&.{ MAX_BATCH, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .bfloat16, 5),
        .conv_w = makeDummyTensor(&.{ SUPPORTED_CONV_DIM, SUPPORTED_CONV_TAPS }, .bfloat16, 6),
        .a_log = makeDummyTensor(&.{SUPPORTED_HV}, .bfloat16, 7),
        .dt_bias = makeDummyTensor(&.{SUPPORTED_HV}, .bfloat16, 8),
        .q_scale = makeDummyTensor(&.{1}, .bfloat16, 9),
        .k_scale = makeDummyTensor(&.{1}, .bfloat16, 10),
        .z_buf = qkv3,
        .norm_w = makeDummyTensor(&.{SUPPORTED_DV}, .bfloat16, 11),
        .x_rot = makeDummyTensor(&.{ 3, SUPPORTED_ROW_DIM }, .bfloat16, 12),
        .pk = makeDummyTensor(&.{ 1, 3, SUPPORTED_HK, SUPPORTED_DK }, .float32, 13),
        .pv = makeDummyTensor(&.{ 1, 3, SUPPORTED_HV, SUPPORTED_DV }, .float32, 14),
        .pg = makeDummyTensor(&.{ 1, 3, SUPPORTED_HV, 2 }, .float32, 15),
        .conv_in = makeDummyTensor(&.{ 1, SUPPORTED_CONV_STATE_ROWS + 3, SUPPORTED_CONV_DIM }, .bfloat16, 16),
        .conv_out = makeDummyTensor(&.{ 1, SUPPORTED_CONV_STATE_ROWS, SUPPORTED_CONV_DIM }, .bfloat16, 17),
        .state_out = makeDummyTensor(&.{ MAX_BATCH, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .bfloat16, 18),
        .z_off = graphs.SUPPORTED_Z_OFF,
    };
    try std.testing.expectError(
        error.UnvalidatedDispatch,
        encodeVerify1DispWithPso(&dummy_enc, tl2_pso, tl3_spec),
    );
}

test "gdn/verify_1disp_split4: comptime ABI slots, TL={2..8} domain, read-only aliasing, and PSO guard" {
    const root = graphs.graph_gdn_verify_1disp_split4_tl2_bf16.single;
    try std.testing.expectEqual(@as(u32, 0), comptime common.bufSlot(root, "qkv"));
    try std.testing.expectEqual(@as(u32, 9), comptime common.bufSlot(root, "k_scale"));
    try std.testing.expectEqual(@as(u32, 10), comptime common.bufSlot(root, "y_out"));
    try std.testing.expectEqual(@as(u32, 16), comptime common.bufSlot(root, "state_out"));
    try std.testing.expectEqual(@as(u32, 17), comptime common.paramsSlot(root));

    const mk = struct {
        fn facts(t: usize) op_contract.Facts(Verify1DispSplitArg) {
            return .init(.{
                .qkv = common.makeFakeFacts(&.{ 1, t, graphs.SUPPORTED_QKV_STRIDE }, .bfloat16, 1),
                .x_in = common.makeFakeFacts(&.{ 1, t, SUPPORTED_K_DIM }, .bfloat16, 2),
                .w_ab = common.makeFakeFacts(&.{ SUPPORTED_K_DIM, 2 * SUPPORTED_HV }, .bfloat16, 3),
                .conv_state = common.makeFakeFacts(&.{ 1, SUPPORTED_CONV_STATE_ROWS, SUPPORTED_CONV_DIM }, .bfloat16, 4),
                .state_in = common.makeFakeFacts(&.{ MAX_BATCH, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .bfloat16, 5),
                .conv_w = common.makeFakeFacts(&.{ SUPPORTED_CONV_DIM, SUPPORTED_CONV_TAPS }, .bfloat16, 6),
                .a_log = common.makeFakeFacts(&.{SUPPORTED_HV}, .bfloat16, 7),
                .dt_bias = common.makeFakeFacts(&.{SUPPORTED_HV}, .bfloat16, 8),
                .q_scale = common.makeFakeFacts(&.{1}, .bfloat16, 9),
                .k_scale = common.makeFakeFacts(&.{1}, .bfloat16, 10),
                .y_out = common.makeFakeFacts(&.{ t, SUPPORTED_HV, SUPPORTED_DV }, .bfloat16, 11),
                .pk = common.makeFakeFacts(&.{ 1, t, SUPPORTED_HK, SUPPORTED_DK }, .float32, 12),
                .pv = common.makeFakeFacts(&.{ 1, t, SUPPORTED_HV, SUPPORTED_DV }, .float32, 13),
                .pg = common.makeFakeFacts(&.{ 1, t, SUPPORTED_HV, 2 }, .float32, 14),
                .conv_in = common.makeFakeFacts(&.{ 1, SUPPORTED_CONV_STATE_ROWS + t, SUPPORTED_CONV_DIM }, .bfloat16, 15),
                .conv_out = common.makeFakeFacts(&.{ 1, SUPPORTED_CONV_STATE_ROWS, SUPPORTED_CONV_DIM }, .bfloat16, 16),
                .state_out = common.makeFakeFacts(&.{ MAX_BATCH, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .bfloat16, 17),
            });
        }
    }.facts;

    inline for (SERVED_TLS) |tl| {
        const v = try op_contract.validate(&VERIFY_1DISP_SPLIT4_CONTRACT, .metal, &mk(tl), {});
        try std.testing.expectEqual(tl, v.dims.tl);
        _ = try split4BundleForTl(tl);
        _ = try split4SmemBytesForTl(tl);
    }
    for ([_]usize{ 0, 1, 9, 12 }) |bad_t| {
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&VERIFY_1DISP_SPLIT4_CONTRACT, .metal, &mk(bad_t), {}));
        try std.testing.expectError(error.InvalidShape, split4BundleForTl(@intCast(bad_t)));
    }
    var bad_st_alias = mk(4);
    bad_st_alias.set(.state_out, common.makeFakeFacts(&.{ MAX_BATCH, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .bfloat16, 5));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&VERIFY_1DISP_SPLIT4_CONTRACT, .metal, &bad_st_alias, {}));

    var bad_conv_alias = mk(4);
    bad_conv_alias.set(.conv_out, common.makeFakeFacts(&.{ 1, SUPPORTED_CONV_STATE_ROWS, SUPPORTED_CONV_DIM }, .bfloat16, 4));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&VERIFY_1DISP_SPLIT4_CONTRACT, .metal, &bad_conv_alias, {}));

    var bad_align = mk(4);
    var yo_unaligned = common.makeFakeFacts(&.{ 4, SUPPORTED_HV, SUPPORTED_DV }, .bfloat16, 11);
    yo_unaligned.byte_offset = 2;
    bad_align.set(.y_out, yo_unaligned);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&VERIFY_1DISP_SPLIT4_CONTRACT, .metal, &bad_align, {}));

    var dummy_enc: qs.Encoder = undefined;
    var tl2_pso: qs.Pipeline = undefined;
    tl2_pso.max_tg_threads = 1024;
    tl2_pso.simd_width = 32;
    tl2_pso.kernel_id = op_contract.kernelId((try split4BundleForTl(2)).fn_name_z);
    const tl4_spec: Verify1DispSplitStateSpec = .{
        .qkv = makeDummyTensor(&.{ 1, 4, graphs.SUPPORTED_QKV_STRIDE }, .bfloat16, 1),
        .x_in = makeDummyTensor(&.{ 1, 4, SUPPORTED_K_DIM }, .bfloat16, 2),
        .w_ab = makeDummyTensor(&.{ SUPPORTED_K_DIM, 2 * SUPPORTED_HV }, .bfloat16, 3),
        .conv_state = makeDummyTensor(&.{ 1, SUPPORTED_CONV_STATE_ROWS, SUPPORTED_CONV_DIM }, .bfloat16, 4),
        .state_in = makeDummyTensor(&.{ MAX_BATCH, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .bfloat16, 5),
        .conv_w = makeDummyTensor(&.{ SUPPORTED_CONV_DIM, SUPPORTED_CONV_TAPS }, .bfloat16, 6),
        .a_log = makeDummyTensor(&.{SUPPORTED_HV}, .bfloat16, 7),
        .dt_bias = makeDummyTensor(&.{SUPPORTED_HV}, .bfloat16, 8),
        .q_scale = makeDummyTensor(&.{1}, .bfloat16, 9),
        .k_scale = makeDummyTensor(&.{1}, .bfloat16, 10),
        .y_out = makeDummyTensor(&.{ 4, SUPPORTED_HV, SUPPORTED_DV }, .bfloat16, 11),
        .pk = makeDummyTensor(&.{ 1, 4, SUPPORTED_HK, SUPPORTED_DK }, .float32, 12),
        .pv = makeDummyTensor(&.{ 1, 4, SUPPORTED_HV, SUPPORTED_DV }, .float32, 13),
        .pg = makeDummyTensor(&.{ 1, 4, SUPPORTED_HV, 2 }, .float32, 14),
        .conv_in = makeDummyTensor(&.{ 1, SUPPORTED_CONV_STATE_ROWS + 4, SUPPORTED_CONV_DIM }, .bfloat16, 15),
        .conv_out = makeDummyTensor(&.{ 1, SUPPORTED_CONV_STATE_ROWS, SUPPORTED_CONV_DIM }, .bfloat16, 16),
        .state_out = makeDummyTensor(&.{ MAX_BATCH, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .bfloat16, 17),
    };
    try std.testing.expectError(
        error.UnvalidatedDispatch,
        encodeVerify1DispSplitStateWithPso(&dummy_enc, tl2_pso, tl4_spec),
    );

    // Upfront refusal in encodeVerify1DispSplit2Disp: bad norm-gate-rot args (bad z_off,
    // negative eps, 2-byte misaligned x_rot) must fail BEFORE compiling or encoding state dispatch.
    var dummy_dev: qs.Device = undefined;
    var dummy_vt: @TypeOf(dummy_dev.vt.*) = undefined;
    dummy_vt.kind = .metal;
    dummy_dev.vt = &dummy_vt;
    var dummy_cache: qs.PipelineCache = undefined;
    const qkv4 = makeDummyTensor(&.{ 1, 4, graphs.SUPPORTED_QKV_STRIDE }, .bfloat16, 1);
    const base_2disp: Verify1DispSplit2DispSpec = .{
        .qkv = qkv4,
        .x_in = makeDummyTensor(&.{ 1, 4, SUPPORTED_K_DIM }, .bfloat16, 2),
        .w_ab = makeDummyTensor(&.{ SUPPORTED_K_DIM, 2 * SUPPORTED_HV }, .bfloat16, 3),
        .conv_state = makeDummyTensor(&.{ 1, SUPPORTED_CONV_STATE_ROWS, SUPPORTED_CONV_DIM }, .bfloat16, 4),
        .state_in = makeDummyTensor(&.{ MAX_BATCH, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .bfloat16, 5),
        .conv_w = makeDummyTensor(&.{ SUPPORTED_CONV_DIM, SUPPORTED_CONV_TAPS }, .bfloat16, 6),
        .a_log = makeDummyTensor(&.{SUPPORTED_HV}, .bfloat16, 7),
        .dt_bias = makeDummyTensor(&.{SUPPORTED_HV}, .bfloat16, 8),
        .q_scale = makeDummyTensor(&.{1}, .bfloat16, 9),
        .k_scale = makeDummyTensor(&.{1}, .bfloat16, 10),
        .z_buf = qkv4,
        .norm_w = makeDummyTensor(&.{SUPPORTED_DV}, .bfloat16, 11),
        .y_scratch = makeDummyTensor(&.{ 4, SUPPORTED_HV, SUPPORTED_DV }, .bfloat16, 12),
        .x_rot = makeDummyTensor(&.{ 4, SUPPORTED_ROW_DIM }, .bfloat16, 13),
        .pk = makeDummyTensor(&.{ 1, 4, SUPPORTED_HK, SUPPORTED_DK }, .float32, 14),
        .pv = makeDummyTensor(&.{ 1, 4, SUPPORTED_HV, SUPPORTED_DV }, .float32, 15),
        .pg = makeDummyTensor(&.{ 1, 4, SUPPORTED_HV, 2 }, .float32, 16),
        .conv_in = makeDummyTensor(&.{ 1, SUPPORTED_CONV_STATE_ROWS + 4, SUPPORTED_CONV_DIM }, .bfloat16, 17),
        .conv_out = makeDummyTensor(&.{ 1, SUPPORTED_CONV_STATE_ROWS, SUPPORTED_CONV_DIM }, .bfloat16, 18),
        .state_out = makeDummyTensor(&.{ MAX_BATCH, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .bfloat16, 19),
        .z_off = graphs.SUPPORTED_Z_OFF,
    };

    var bad_zoff = base_2disp;
    bad_zoff.z_off = 123;
    try std.testing.expectError(error.InvalidShape, encodeVerify1DispSplit2Disp(dummy_dev, &dummy_cache, &dummy_enc, bad_zoff));

    var bad_eps = base_2disp;
    bad_eps.eps = -1.0;
    try std.testing.expectError(error.InvalidShape, encodeVerify1DispSplit2Disp(dummy_dev, &dummy_cache, &dummy_enc, bad_eps));

    var bad_xrot = base_2disp;
    bad_xrot.x_rot = qs.Tensor.initContiguous(@ptrFromInt(13 * 4096), 2, null, &.{ 4, SUPPORTED_ROW_DIM }, .bfloat16) catch unreachable;
    try std.testing.expectError(error.InvalidShape, encodeVerify1DispSplit2Disp(dummy_dev, &dummy_cache, &dummy_enc, bad_xrot));
}
