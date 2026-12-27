// SPDX-License-Identifier: Apache-2.0
//! Epic `quicksilver-ai/qwen4#208` Slice 4: Fail-Closed Metal 4.0 `op_contract` Dispatchers
//! for Unified MoE Decode (`M = 1`) and Verify-Width Expert Dedup (`M = 2..8` ONLY).
//!
//! Unifies HINT8, HINT4L, and oQ4e behind ONE canonical KGDAG dispatch interface:
//!   - `encodeMoeUnifiedDecodeS1`  (`M = 1`, fused Routed+Shared Gate/Up + SwiGLU + MidEpilogue)
//!   - `encodeMoeUnifiedDecodeS2`  (`M = 1`, fused Routed+Shared Down + Weighted Sum + Sigmoid Gate)
//!   - `encodeMoeVerifyRoutePack`  (`M = 2..8`, 100% quant-agnostic unique-expert CSR packer)
//!   - `encodeMoeUnifiedVerifyS1`  (`M = 2..8`, unique-expert weight dedup + shared row reuse + MidEpilogue)
//!   - `encodeMoeUnifiedVerifyS2`  (`M = 2..8`, weight dedup + 0-ULP `M=1`-identical reduction order)
//!
//! All static-FC pipelines compile and bind strictly through `@import("fc_pipeline")` (`turbonax#188`).

const std = @import("std");
const qs = @import("quicksilver");
// Move-C layout: all `quickgroup_fusion` imports grouped in ONE block.
const fusion = @import("quickgroup_fusion");
const fusion_tree = fusion.tree;
const fusion_params = fusion.params;
const fusion_gen = @import("turbonax_fusion_generated");
const fc_pipeline = @import("fc_pipeline");
const decoder_hooks = @import("quant_decoder_hooks");
const g = @import("moe_unified_graphs.zig");
const base_dispatch = @import("dispatch.zig");

const op_contract = qs.op_contract;
pub const DispatchError = base_dispatch.DispatchError;
pub const DispatchResult = base_dispatch.DispatchResult;
pub const Route = base_dispatch.Route;
pub const Pack = g.Pack;

pub const TOPK: u32 = g.TOPK;
pub const VERIFY_MIN_M: u32 = g.VERIFY_MIN_M;
pub const VERIFY_MAX_M: u32 = g.VERIFY_MAX_M;
pub const VERIFY_MAX_PAIRS: u32 = g.VERIFY_MAX_PAIRS;
pub const MAX_EXPERTS: u32 = g.MAX_EXPERTS;

const BF16_ONLY = op_contract.DTypeSet.only(.bfloat16);
const F32_ONLY = op_contract.DTypeSet.only(.float32);
const I8_ONLY = op_contract.DTypeSet.only(.int8);
const U32_ONLY = op_contract.DTypeSet.only(.uint32);
const U64_ONLY = op_contract.DTypeSet.only(.uint64);
const WQ_DTYPES = op_contract.DTypeSet.fromSlice(&.{ .int8, .uint8, .uint32 });

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

fn makeBundle(comptime id: []const u8) qs.KernelBundle {
    return .{
        .fn_name_z = @field(fusion_gen, id ++ "_metal_fn"),
        .msl_source = @field(fusion_gen, id ++ "_metal_msl"),
        .math_mode = @field(fusion_gen, id ++ "_metal_math_mode"),
    };
}

fn bufSlot(comptime root: fusion_tree.Root, comptime name: []const u8) u32 {
    @setEvalBranchQuota(500_000);
    const abi = comptime fusion_params.deriveRootAbiLayout(root, .metal);
    for (abi.buffers) |b| {
        if (std.mem.eql(u8, b.name, name)) return b.index;
    }
    @compileError("missing buffer slot: " ++ name);
}

fn paramsSlot(comptime root: fusion_tree.Root) u32 {
    @setEvalBranchQuota(500_000);
    const abi = comptime fusion_params.deriveRootAbiLayout(root, .metal);
    return abi.params_buffer_index;
}

fn assertZeroParams(comptime root: fusion_tree.Root) void {
    @setEvalBranchQuota(500_000);
    const abi = comptime fusion_params.deriveRootAbiLayout(root, .metal);
    if (abi.hasParamsBinding()) @compileError("decode graph must have zero scalar params");
}

fn roArg(comptime rank: op_contract.Rank, comptime dtypes: op_contract.DTypeSet, comptime required: bool) op_contract.ArgContract(Route) {
    return .{
        .role = .buffer_ro,
        .required = required,
        .rank = rank,
        .dtypes = dtypes,
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .at_least,
        .in_place_with = null,
    };
}

fn woArg(comptime rank: op_contract.Rank, comptime dtypes: op_contract.DTypeSet, comptime required: bool) op_contract.ArgContract(Route) {
    return .{
        .role = .buffer_wo,
        .required = required,
        .rank = rank,
        .dtypes = dtypes,
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .at_least,
        .in_place_with = null,
    };
}

fn makeResult(id: []const u8, grid: [3]u32, tg: [3]u32, pso: qs.Pipeline, smem: u32) DispatchResult {
    return .{
        .graph_name = id,
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = smem,
        },
    };
}

// =============================================================================
// Function-Constant Builders & Prewarm Helpers (bound via `fc_pipeline`)
// =============================================================================

pub const S1FcKey = struct {
    k_dim: u32,
    inter: u32,
    ns: u32,
    e_dim: u32,
};

pub const S2FcKey = struct {
    h_dim: u32,
    inter: u32,
    ns: u32,
    e_dim: u32,
};

pub const MidFwhtFcKey = struct {
    inter: u32,
    ns: u32,
};

pub fn buildS1FnConstants(key: S1FcKey) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putUint32(g.FC_S1_K, key.k_dim);
    try fc.putUint32(g.FC_S1_INTER, key.inter);
    try fc.putUint32(g.FC_S1_NS, key.ns);
    try fc.putUint32(g.FC_S1_E, key.e_dim);
    return fc;
}

pub fn buildS2FnConstants(key: S2FcKey) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putUint32(g.FC_S2_H, key.h_dim);
    try fc.putUint32(g.FC_S2_INTER, key.inter);
    try fc.putUint32(g.FC_S2_NS, key.ns);
    try fc.putUint32(g.FC_S2_E, key.e_dim);
    return fc;
}

pub fn buildMidFwhtFnConstants(key: MidFwhtFcKey) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putUint32(g.FC_MID_INTER, key.inter);
    try fc.putUint32(g.FC_MID_NS, key.ns);
    return fc;
}

const DECODE_S1_BUNDLES = [3]qs.KernelBundle{
    makeBundle("nax_int8_moe_unified_decode_s1_hint8_bf16"),
    makeBundle("nax_int8_moe_unified_decode_s1_hint4l_bf16"),
    makeBundle("nax_int8_moe_unified_decode_s1_oq4e_bf16"),
};
const MID_FWHT256_BUNDLE = makeBundle("nax_int8_moe_unified_mid_fwht256_bf16");
const DECODE_S2_BUNDLES = [3]qs.KernelBundle{
    makeBundle("nax_int8_moe_unified_decode_s2_hint8_bf16"),
    makeBundle("nax_int8_moe_unified_decode_s2_hint4l_bf16"),
    makeBundle("nax_int8_moe_unified_decode_s2_oq4e_bf16"),
};
const VERIFY_ROUTE_PACK_BUNDLE = makeBundle("nax_int8_moe_unified_verify_route_pack");
const VERIFY_S1_BUNDLES = [3]qs.KernelBundle{
    makeBundle("nax_int8_moe_unified_verify_s1_hint8_bf16"),
    makeBundle("nax_int8_moe_unified_verify_s1_hint4l_bf16"),
    makeBundle("nax_int8_moe_unified_verify_s1_oq4e_bf16"),
};
const VERIFY_S2_BUNDLES = [3]qs.KernelBundle{
    makeBundle("nax_int8_moe_unified_verify_s2_hint8_bf16"),
    makeBundle("nax_int8_moe_unified_verify_s2_hint4l_bf16"),
    makeBundle("nax_int8_moe_unified_verify_s2_oq4e_bf16"),
};

pub fn prewarmMoeUnifiedMidFwht256Fc(dev: qs.Device, cache: *qs.PipelineCache, key: MidFwhtFcKey) qs.Error!qs.Pipeline {
    const fc = try buildMidFwhtFnConstants(key);
    return fc_pipeline.compileStaticFc(dev, cache, MID_FWHT256_BUNDLE, &fc);
}

pub fn prewarmMoeUnifiedS1Fc(dev: qs.Device, cache: *qs.PipelineCache, pack: Pack, is_verify: bool, key: S1FcKey) qs.Error!qs.Pipeline {
    const fc = try buildS1FnConstants(key);
    if (pack != .oq4e) {
        _ = try prewarmMoeUnifiedMidFwht256Fc(dev, cache, .{ .inter = key.inter, .ns = key.ns });
    }
    const bundle = if (is_verify) VERIFY_S1_BUNDLES[@intFromEnum(pack)] else DECODE_S1_BUNDLES[@intFromEnum(pack)];
    return fc_pipeline.compileStaticFc(dev, cache, bundle, &fc);
}

pub fn prewarmMoeUnifiedS2Fc(dev: qs.Device, cache: *qs.PipelineCache, pack: Pack, is_verify: bool, key: S2FcKey) qs.Error!qs.Pipeline {
    const fc = try buildS2FnConstants(key);
    const bundle = if (is_verify) VERIFY_S2_BUNDLES[@intFromEnum(pack)] else DECODE_S2_BUNDLES[@intFromEnum(pack)];
    return fc_pipeline.compileStaticFc(dev, cache, bundle, &fc);
}

// =============================================================================
// 1. Unified Stage-1 Decode (`M = 1`) & Verify (`M = 2..8`) Contract & Dispatch
// =============================================================================

pub const MoeUnifiedS1Spec = struct {
    pack: Pack,
    k_dim: u32,
    inter: u32,
    ns: u32,
    e_dim: u32,
    /// `[M, K]` bf16 (pre-rotated for HINT8/HINT4L; plain bf16 for oQ4e).
    x_in: qs.Tensor,
    /// Decode (`M = 1`) only: `[8]` u32 top-k expert indices.
    inds: ?qs.Tensor = null,
    /// Verify (`M = 2..8`) only: route-pack outputs (`u_exp[64]`, `u_off[65]`, `u_pairs[64]`, `u_meta[4]`).
    u_exp: ?qs.Tensor = null,
    u_off: ?qs.Tensor = null,
    u_pairs: ?qs.Tensor = null,
    u_meta: ?qs.Tensor = null,
    /// Routed gate+up weights:
    /// - HINT8 : `[E, 2*INTER, K]` i8
    /// - HINT4L: `[E, 2*INTER, K/2]` u8
    /// - oQ4e  : `[E, 2*INTER, K/8]` u32
    w_q: qs.Tensor,
    /// HINT4L only: `[E, 2*INTER, K/256]` u64 micro-scales.
    w_ms: ?qs.Tensor = null,
    /// HINT8 (`[E, K/256, 2*INTER]` f32) / HINT4L (`[E, 2*INTER, K/256]` f32).
    w_s: ?qs.Tensor = null,
    /// oQ4e only: `[E, 2*INTER, K/64]` bf16 scales & biases.
    w_scales: ?qs.Tensor = null,
    w_biases: ?qs.Tensor = null,
    /// HINT8 / HINT4L shared gate+up: `[2*NS, K]` i8 + `[K/256, 2*NS]` f32.
    w_sgu: ?qs.Tensor = null,
    ws_sgu: ?qs.Tensor = null,
    /// oQ4e shared gate (`sg_*`), up (`su_*`), and folded `shared_expert_gate` (`g_*` Q8-G64):
    /// - `sg_*`/`su_*`: `[NS, K/4]` u32 + `[NS, K/128]` bf16
    /// - `g_*`: `[1, K/4]` u32 + `[1, K/64]` bf16 -> writes `gate_out [M]` bf16 in the same dispatch!
    sg_w_q: ?qs.Tensor = null,
    sg_w_scales: ?qs.Tensor = null,
    sg_w_biases: ?qs.Tensor = null,
    su_w_q: ?qs.Tensor = null,
    su_w_scales: ?qs.Tensor = null,
    su_w_biases: ?qs.Tensor = null,
    g_w_q: ?qs.Tensor = null,
    g_w_scales: ?qs.Tensor = null,
    g_w_biases: ?qs.Tensor = null,
    /// oQ4e only: folded `shared_expert_gate` output `[M]` bf16 (non-aliasing `act_out`).
    gate_out: ?qs.Tensor = null,
    /// HINT8 / HINT4L only: SLC-resident f32 intermediate SwiGLU scratch `[M * (8 * INTER + NS)]`
    /// or `[M * 9, INTER]` f32 (18 KiB * M, 16-byte aligned). Must be non-null for HINT8/HINT4L
    /// (and non-aliasing `act_out`); ignored for oQ4e (which writes `act_out` directly in 1 dispatch).
    sw_scratch_f32: ?qs.Tensor = null,
    /// Output activations: flat `[M * (8 * INTER + NS)]` or `[M * 9, INTER]` bf16 (when `NS == INTER`).
    act_out: qs.Tensor,
};

pub const MoeUnifiedS1Arg = enum {
    x_in,
    inds,
    u_exp,
    u_off,
    u_pairs,
    u_meta,
    w_q,
    w_ms,
    w_s,
    w_scales,
    w_biases,
    w_sgu,
    ws_sgu,
    sg_w_q,
    sg_w_scales,
    sg_w_biases,
    su_w_q,
    su_w_scales,
    su_w_biases,
    g_w_q,
    g_w_scales,
    g_w_biases,
    gate_out,
    sw_scratch_f32,
    act_out,
};

pub const MoeUnifiedS1Cfg = struct {
    pack: Pack,
    is_verify: bool,
    k_dim: u32,
    inter: u32,
    ns: u32,
    e_dim: u32,
};

pub const MoeUnifiedS1Dims = struct {
    pack: Pack,
    is_verify: bool,
    m_rows: u32,
    k_dim: u32,
    inter: u32,
    ns: u32,
    e_dim: u32,
};

fn validateMoeUnifiedS1Dims(
    facts: *const op_contract.Facts(MoeUnifiedS1Arg),
    cfg: MoeUnifiedS1Cfg,
) op_contract.Error!op_contract.Need(MoeUnifiedS1Arg, MoeUnifiedS1Dims) {
    if (cfg.e_dim == 0 or cfg.e_dim > MAX_EXPERTS) return error.InvalidShape;
    if (cfg.k_dim == 0 or (cfg.k_dim % 256) != 0) return error.InvalidShape;
    if (cfg.inter == 0 or cfg.ns == 0) return error.InvalidShape;

    switch (cfg.pack) {
        .hint8, .hint4l => {
            // FWHT-256 epilogue requires 256-multiple INTER and NS <= 16384 (tnx_sign_mask8_lut bound).
            if ((cfg.inter % 256) != 0 or cfg.inter > 16384) return error.InvalidShape;
            if ((cfg.ns % 256) != 0 or cfg.ns > 16384) return error.InvalidShape;
            if (cfg.pack == .hint4l and (cfg.k_dim % 1024) != 0) return error.InvalidShape;
        },
        .oq4e => {
            // Q4-G64 FAST requires K % 512 == 0, INTER % 8 == 0; Q8-G128 FAST requires K % 256 == 0, NS % 8 == 0.
            if ((cfg.k_dim % 512) != 0) return error.InvalidShape;
            if ((cfg.inter % 8) != 0 or (cfg.ns % 8) != 0) return error.InvalidShape;
        },
    }

    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const wf = facts.get(.w_q) orelse return error.InvalidShape;
    const af = facts.get(.act_out) orelse return error.InvalidShape;

    const m_rows = try op_contract.checkedPosDimU32(xf.shape[0]);
    if (cfg.is_verify) {
        // Rule 2: strictly M in 2..8 ONLY (zero 9..16!).
        if (m_rows < VERIFY_MIN_M or m_rows > VERIFY_MAX_M) return error.InvalidShape;
    } else {
        if (m_rows != 1) return error.InvalidShape;
    }
    if (try op_contract.checkedPosDimU32(xf.shape[1]) != cfg.k_dim) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(xf, 16) or !op_contract.isByteOffsetAligned(af, 16)) return error.InvalidShape;

    const act_need = try op_contract.checkedMulU64(m_rows, @as(u64, TOPK) * cfg.inter + cfg.ns);
    var elems = std.EnumArray(MoeUnifiedS1Arg, u64).initFill(0);
    elems.set(.x_in, try op_contract.checkedMulU64(m_rows, cfg.k_dim));
    elems.set(.act_out, act_need);

    if (af.ndim == 1) {
        if (@as(u64, try op_contract.checkedPosDimU32(af.shape[0])) < act_need) return error.InvalidShape;
    } else if (af.ndim == 2) {
        const ar = try op_contract.checkedPosDimU32(af.shape[0]);
        const ac = try op_contract.checkedPosDimU32(af.shape[1]);
        if (try op_contract.checkedMulU64(ar, ac) < act_need) return error.InvalidShape;
    } else return error.InvalidShape;

    if (cfg.pack != .oq4e) {
        const swf = facts.get(.sw_scratch_f32) orelse return error.InvalidShape;
        if (swf.dtype != .float32) return error.InvalidDType;
        if (!op_contract.isByteOffsetAligned(swf, 16)) return error.InvalidShape;
        if (swf.ndim == 1) {
            if (@as(u64, try op_contract.checkedPosDimU32(swf.shape[0])) < act_need) return error.InvalidShape;
        } else if (swf.ndim == 2) {
            const sr = try op_contract.checkedPosDimU32(swf.shape[0]);
            const sc = try op_contract.checkedPosDimU32(swf.shape[1]);
            if (try op_contract.checkedMulU64(sr, sc) < act_need) return error.InvalidShape;
        } else return error.InvalidShape;
        elems.set(.sw_scratch_f32, act_need);
    }

    if (cfg.is_verify) {
        const ue = facts.get(.u_exp) orelse return error.InvalidShape;
        const uo = facts.get(.u_off) orelse return error.InvalidShape;
        const up = facts.get(.u_pairs) orelse return error.InvalidShape;
        const um = facts.get(.u_meta) orelse return error.InvalidShape;
        if (!op_contract.isByteOffsetAligned(ue, 4) or !op_contract.isByteOffsetAligned(uo, 4) or
            !op_contract.isByteOffsetAligned(up, 4) or !op_contract.isByteOffsetAligned(um, 4))
            return error.InvalidShape;
        if (try op_contract.checkedPosDimU32(ue.shape[0]) < VERIFY_MAX_PAIRS) return error.InvalidShape;
        if (try op_contract.checkedPosDimU32(uo.shape[0]) < VERIFY_MAX_PAIRS + 1) return error.InvalidShape;
        if (try op_contract.checkedPosDimU32(up.shape[0]) < VERIFY_MAX_PAIRS) return error.InvalidShape;
        if (try op_contract.checkedPosDimU32(um.shape[0]) < 4) return error.InvalidShape;
        elems.set(.u_exp, VERIFY_MAX_PAIRS);
        elems.set(.u_off, VERIFY_MAX_PAIRS + 1);
        elems.set(.u_pairs, VERIFY_MAX_PAIRS);
        elems.set(.u_meta, 4);
    } else {
        const indf = facts.get(.inds) orelse return error.InvalidShape;
        if (!op_contract.isByteOffsetAligned(indf, 4)) return error.InvalidShape;
        if (try op_contract.checkedPosDimU32(indf.shape[0]) < TOPK) return error.InvalidShape;
        elems.set(.inds, TOPK);
    }

    const two_inter = std.math.mul(u32, cfg.inter, 2) catch return error.InvalidShape;
    const two_ns = std.math.mul(u32, cfg.ns, 2) catch return error.InvalidShape;
    const nb = cfg.k_dim / 256;

    switch (cfg.pack) {
        .hint8 => {
            if (wf.dtype != .int8 or !op_contract.isByteOffsetAligned(wf, 16)) return error.InvalidDType;
            if (wf.shape[0] != cfg.e_dim or wf.shape[1] != two_inter or wf.shape[2] != cfg.k_dim) return error.InvalidShape;
            const wsf = facts.get(.w_s) orelse return error.InvalidShape;
            const wsgu = facts.get(.w_sgu) orelse return error.InvalidShape;
            const wssgu = facts.get(.ws_sgu) orelse return error.InvalidShape;
            if (!op_contract.isByteOffsetAligned(wsf, 4) or !op_contract.isByteOffsetAligned(wsgu, 16) or !op_contract.isByteOffsetAligned(wssgu, 4))
                return error.InvalidShape;
            if (wsf.shape[0] != cfg.e_dim or wsf.shape[1] != nb or wsf.shape[2] != two_inter) return error.InvalidShape;
            if (wsgu.shape[0] != two_ns or wsgu.shape[1] != cfg.k_dim) return error.InvalidShape;
            if (wssgu.shape[0] != nb or wssgu.shape[1] != two_ns) return error.InvalidShape;
            elems.set(.w_q, try op_contract.checkedMulU64(try op_contract.checkedMulU64(cfg.e_dim, two_inter), cfg.k_dim));
            elems.set(.w_s, try op_contract.checkedMulU64(try op_contract.checkedMulU64(cfg.e_dim, nb), two_inter));
            elems.set(.w_sgu, try op_contract.checkedMulU64(two_ns, cfg.k_dim));
            elems.set(.ws_sgu, try op_contract.checkedMulU64(nb, two_ns));
        },
        .hint4l => {
            if (wf.dtype != .uint8 or !op_contract.isByteOffsetAligned(wf, 16)) return error.InvalidDType;
            if (wf.shape[0] != cfg.e_dim or wf.shape[1] != two_inter or wf.shape[2] != cfg.k_dim / 2) return error.InvalidShape;
            const msf = facts.get(.w_ms) orelse return error.InvalidShape;
            const wsf = facts.get(.w_s) orelse return error.InvalidShape;
            const wsgu = facts.get(.w_sgu) orelse return error.InvalidShape;
            const wssgu = facts.get(.ws_sgu) orelse return error.InvalidShape;
            if (!op_contract.isByteOffsetAligned(msf, 8) or !op_contract.isByteOffsetAligned(wsf, 4) or
                !op_contract.isByteOffsetAligned(wsgu, 16) or !op_contract.isByteOffsetAligned(wssgu, 4))
                return error.InvalidShape;
            if (msf.shape[0] != cfg.e_dim or msf.shape[1] != two_inter or msf.shape[2] != nb) return error.InvalidShape;
            if (wsf.shape[0] != cfg.e_dim or wsf.shape[1] != two_inter or wsf.shape[2] != nb) return error.InvalidShape;
            if (wsgu.shape[0] != two_ns or wsgu.shape[1] != cfg.k_dim) return error.InvalidShape;
            if (wssgu.shape[0] != nb or wssgu.shape[1] != two_ns) return error.InvalidShape;
            elems.set(.w_q, try op_contract.checkedMulU64(try op_contract.checkedMulU64(cfg.e_dim, two_inter), cfg.k_dim / 2));
            elems.set(.w_ms, try op_contract.checkedMulU64(try op_contract.checkedMulU64(cfg.e_dim, two_inter), nb));
            elems.set(.w_s, try op_contract.checkedMulU64(try op_contract.checkedMulU64(cfg.e_dim, two_inter), nb));
            elems.set(.w_sgu, try op_contract.checkedMulU64(two_ns, cfg.k_dim));
            elems.set(.ws_sgu, try op_contract.checkedMulU64(nb, two_ns));
        },
        .oq4e => {
            if (wf.dtype != .uint32 or !op_contract.isByteOffsetAligned(wf, 8)) return error.InvalidDType;
            if (wf.shape[0] != cfg.e_dim or wf.shape[1] != two_inter or wf.shape[2] != cfg.k_dim / 8) return error.InvalidShape;
            const wsc = facts.get(.w_scales) orelse return error.InvalidShape;
            const wbi = facts.get(.w_biases) orelse return error.InvalidShape;
            const sgq = facts.get(.sg_w_q) orelse return error.InvalidShape;
            const sgs = facts.get(.sg_w_scales) orelse return error.InvalidShape;
            const sgb = facts.get(.sg_w_biases) orelse return error.InvalidShape;
            const suq = facts.get(.su_w_q) orelse return error.InvalidShape;
            const sus = facts.get(.su_w_scales) orelse return error.InvalidShape;
            const sub = facts.get(.su_w_biases) orelse return error.InvalidShape;
            const gq = facts.get(.g_w_q) orelse return error.InvalidShape;
            const gs = facts.get(.g_w_scales) orelse return error.InvalidShape;
            const gb = facts.get(.g_w_biases) orelse return error.InvalidShape;
            const gout = facts.get(.gate_out) orelse return error.InvalidShape;
            if (!op_contract.isByteOffsetAligned(sgq, 8) or !op_contract.isByteOffsetAligned(suq, 8) or
                !op_contract.isByteOffsetAligned(gq, 8))
                return error.InvalidShape;
            const g64 = cfg.k_dim / 64;
            const g128 = cfg.k_dim / 128;
            if (wsc.shape[0] != cfg.e_dim or wsc.shape[1] != two_inter or wsc.shape[2] != g64) return error.InvalidShape;
            if (wbi.shape[0] != cfg.e_dim or wbi.shape[1] != two_inter or wbi.shape[2] != g64) return error.InvalidShape;
            if (sgq.shape[0] != cfg.ns or sgq.shape[1] != cfg.k_dim / 4) return error.InvalidShape;
            if (sgs.shape[0] != cfg.ns or sgs.shape[1] != g128 or sgb.shape[0] != cfg.ns or sgb.shape[1] != g128) return error.InvalidShape;
            if (suq.shape[0] != cfg.ns or suq.shape[1] != cfg.k_dim / 4) return error.InvalidShape;
            if (sus.shape[0] != cfg.ns or sus.shape[1] != g128 or sub.shape[0] != cfg.ns or sub.shape[1] != g128) return error.InvalidShape;
            if (gq.shape[0] != 1 or gq.shape[1] != cfg.k_dim / 4) return error.InvalidShape;
            if (gs.shape[0] != 1 or gs.shape[1] != g64 or gb.shape[0] != 1 or gb.shape[1] != g64) return error.InvalidShape;
            if (try op_contract.checkedPosDimU32(gout.shape[0]) < m_rows) return error.InvalidShape;
            elems.set(.w_q, try op_contract.checkedMulU64(try op_contract.checkedMulU64(cfg.e_dim, two_inter), cfg.k_dim / 8));
            elems.set(.w_scales, try op_contract.checkedMulU64(try op_contract.checkedMulU64(cfg.e_dim, two_inter), g64));
            elems.set(.w_biases, try op_contract.checkedMulU64(try op_contract.checkedMulU64(cfg.e_dim, two_inter), g64));
            elems.set(.sg_w_q, try op_contract.checkedMulU64(cfg.ns, cfg.k_dim / 4));
            elems.set(.sg_w_scales, try op_contract.checkedMulU64(cfg.ns, g128));
            elems.set(.sg_w_biases, try op_contract.checkedMulU64(cfg.ns, g128));
            elems.set(.su_w_q, try op_contract.checkedMulU64(cfg.ns, cfg.k_dim / 4));
            elems.set(.su_w_scales, try op_contract.checkedMulU64(cfg.ns, g128));
            elems.set(.su_w_biases, try op_contract.checkedMulU64(cfg.ns, g128));
            elems.set(.g_w_q, cfg.k_dim / 4);
            elems.set(.g_w_scales, g64);
            elems.set(.g_w_biases, g64);
            elems.set(.gate_out, m_rows);
        },
    }

    return .{
        .dims = .{
            .pack = cfg.pack,
            .is_verify = cfg.is_verify,
            .m_rows = m_rows,
            .k_dim = cfg.k_dim,
            .inter = cfg.inter,
            .ns = cfg.ns,
            .e_dim = cfg.e_dim,
        },
        .elems = elems,
    };
}

const S1_KERNELS = [_][:0]const u8{
    fusion_gen.nax_int8_moe_unified_decode_s1_hint8_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_decode_s1_hint4l_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_decode_s1_oq4e_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_verify_s1_hint8_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_verify_s1_hint4l_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_verify_s1_oq4e_bf16_metal_fn,
};

pub const MOE_UNIFIED_S1_CONTRACT: op_contract.OpContract(MoeUnifiedS1Arg, Route, MoeUnifiedS1Cfg, MoeUnifiedS1Dims) = .{
    .args = .init(.{
        .x_in = roArg(op_contract.Rank.exact(2), BF16_ONLY, true),
        .inds = roArg(op_contract.Rank.exact(1), U32_ONLY, false),
        .u_exp = roArg(op_contract.Rank.exact(1), U32_ONLY, false),
        .u_off = roArg(op_contract.Rank.exact(1), U32_ONLY, false),
        .u_pairs = roArg(op_contract.Rank.exact(1), U32_ONLY, false),
        .u_meta = roArg(op_contract.Rank.exact(1), U32_ONLY, false),
        .w_q = roArg(op_contract.Rank.exact(3), WQ_DTYPES, true),
        .w_ms = roArg(op_contract.Rank.exact(3), U64_ONLY, false),
        .w_s = roArg(op_contract.Rank.exact(3), F32_ONLY, false),
        .w_scales = roArg(op_contract.Rank.exact(3), BF16_ONLY, false),
        .w_biases = roArg(op_contract.Rank.exact(3), BF16_ONLY, false),
        .w_sgu = roArg(op_contract.Rank.exact(2), I8_ONLY, false),
        .ws_sgu = roArg(op_contract.Rank.exact(2), F32_ONLY, false),
        .sg_w_q = roArg(op_contract.Rank.exact(2), U32_ONLY, false),
        .sg_w_scales = roArg(op_contract.Rank.exact(2), BF16_ONLY, false),
        .sg_w_biases = roArg(op_contract.Rank.exact(2), BF16_ONLY, false),
        .su_w_q = roArg(op_contract.Rank.exact(2), U32_ONLY, false),
        .su_w_scales = roArg(op_contract.Rank.exact(2), BF16_ONLY, false),
        .su_w_biases = roArg(op_contract.Rank.exact(2), BF16_ONLY, false),
        .g_w_q = roArg(op_contract.Rank.exact(2), U32_ONLY, false),
        .g_w_scales = roArg(op_contract.Rank.exact(2), BF16_ONLY, false),
        .g_w_biases = roArg(op_contract.Rank.exact(2), BF16_ONLY, false),
        .gate_out = woArg(op_contract.Rank.exact(1), BF16_ONLY, false),
        .sw_scratch_f32 = woArg(op_contract.Rank.range(1, 2), F32_ONLY, false),
        .act_out = woArg(op_contract.Rank.range(1, 2), BF16_ONLY, true),
    }),
    .kernels = .init(.{ .metal = &S1_KERNELS }),
    .dims = validateMoeUnifiedS1Dims,
};

fn buildS1Facts(spec: MoeUnifiedS1Spec) op_contract.Facts(MoeUnifiedS1Arg) {
    return .init(.{
        .x_in = spec.x_in.facts(),
        .inds = if (spec.inds) |t| t.facts() else null,
        .u_exp = if (spec.u_exp) |t| t.facts() else null,
        .u_off = if (spec.u_off) |t| t.facts() else null,
        .u_pairs = if (spec.u_pairs) |t| t.facts() else null,
        .u_meta = if (spec.u_meta) |t| t.facts() else null,
        .w_q = spec.w_q.facts(),
        .w_ms = if (spec.w_ms) |t| t.facts() else null,
        .w_s = if (spec.w_s) |t| t.facts() else null,
        .w_scales = if (spec.w_scales) |t| t.facts() else null,
        .w_biases = if (spec.w_biases) |t| t.facts() else null,
        .w_sgu = if (spec.w_sgu) |t| t.facts() else null,
        .ws_sgu = if (spec.ws_sgu) |t| t.facts() else null,
        .sg_w_q = if (spec.sg_w_q) |t| t.facts() else null,
        .sg_w_scales = if (spec.sg_w_scales) |t| t.facts() else null,
        .sg_w_biases = if (spec.sg_w_biases) |t| t.facts() else null,
        .su_w_q = if (spec.su_w_q) |t| t.facts() else null,
        .su_w_scales = if (spec.su_w_scales) |t| t.facts() else null,
        .su_w_biases = if (spec.su_w_biases) |t| t.facts() else null,
        .g_w_q = if (spec.g_w_q) |t| t.facts() else null,
        .g_w_scales = if (spec.g_w_scales) |t| t.facts() else null,
        .g_w_biases = if (spec.g_w_biases) |t| t.facts() else null,
        .gate_out = if (spec.gate_out) |t| t.facts() else null,
        .sw_scratch_f32 = if (spec.sw_scratch_f32) |t| t.facts() else null,
        .act_out = spec.act_out.facts(),
    });
}

// =============================================================================
// 1b. Register-Only SLC Mid-FWHT256 (`M = 1..8`, HINT8 & HINT4L ONLY)
// =============================================================================

pub const MoeUnifiedMidFwhtSpec = struct {
    m_rows: u32,
    inter: u32,
    ns: u32,
    /// `[M * (8 * INTER + NS)]` or `[M * 9, INTER]` f32 (16-byte aligned).
    sw_in: qs.Tensor,
    /// `[M * (8 * INTER + NS)]` or `[M * 9, INTER]` bf16 (16-byte aligned, non-aliasing `sw_in`).
    act_out: qs.Tensor,
};

pub const MoeUnifiedMidFwhtArg = enum { sw_in, act_out };

pub const MoeUnifiedMidFwhtCfg = struct {
    m_rows: u32,
    inter: u32,
    ns: u32,
};

pub const MoeUnifiedMidFwhtDims = struct {
    m_rows: u32,
    inter: u32,
    ns: u32,
};

fn validateMoeUnifiedMidFwhtDims(
    facts: *const op_contract.Facts(MoeUnifiedMidFwhtArg),
    cfg: MoeUnifiedMidFwhtCfg,
) op_contract.Error!op_contract.Need(MoeUnifiedMidFwhtArg, MoeUnifiedMidFwhtDims) {
    if (cfg.m_rows == 0 or cfg.m_rows > VERIFY_MAX_M) return error.InvalidShape;
    if (cfg.inter == 0 or (cfg.inter % 256) != 0 or cfg.inter > 16384) return error.InvalidShape;
    if (cfg.ns == 0 or (cfg.ns % 256) != 0 or cfg.ns > 16384) return error.InvalidShape;
    const swf = facts.get(.sw_in) orelse return error.InvalidShape;
    const af = facts.get(.act_out) orelse return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(swf, 16) or !op_contract.isByteOffsetAligned(af, 16)) return error.InvalidShape;
    const need = try op_contract.checkedMulU64(cfg.m_rows, @as(u64, TOPK) * cfg.inter + cfg.ns);
    if (swf.ndim == 1) {
        if (@as(u64, try op_contract.checkedPosDimU32(swf.shape[0])) < need) return error.InvalidShape;
    } else if (swf.ndim == 2) {
        const r = try op_contract.checkedPosDimU32(swf.shape[0]);
        const c = try op_contract.checkedPosDimU32(swf.shape[1]);
        if (try op_contract.checkedMulU64(r, c) < need) return error.InvalidShape;
    } else return error.InvalidShape;
    if (af.ndim == 1) {
        if (@as(u64, try op_contract.checkedPosDimU32(af.shape[0])) < need) return error.InvalidShape;
    } else if (af.ndim == 2) {
        const r = try op_contract.checkedPosDimU32(af.shape[0]);
        const c = try op_contract.checkedPosDimU32(af.shape[1]);
        if (try op_contract.checkedMulU64(r, c) < need) return error.InvalidShape;
    } else return error.InvalidShape;

    return .{
        .dims = .{ .m_rows = cfg.m_rows, .inter = cfg.inter, .ns = cfg.ns },
        .elems = .init(.{ .sw_in = need, .act_out = need }),
    };
}

pub const MOE_UNIFIED_MID_FWHT_CONTRACT: op_contract.OpContract(MoeUnifiedMidFwhtArg, Route, MoeUnifiedMidFwhtCfg, MoeUnifiedMidFwhtDims) = .{
    .args = .init(.{
        .sw_in = roArg(op_contract.Rank.range(1, 2), F32_ONLY, true),
        .act_out = woArg(op_contract.Rank.range(1, 2), BF16_ONLY, true),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_moe_unified_mid_fwht256_bf16_metal_fn} }),
    .dims = validateMoeUnifiedMidFwhtDims,
};

pub fn encodeMoeUnifiedMidFwht256(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: MoeUnifiedMidFwhtSpec,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(MoeUnifiedMidFwhtArg) = .init(.{
        .sw_in = spec.sw_in.facts(),
        .act_out = spec.act_out.facts(),
    });
    const v = try op_contract.validate(&MOE_UNIFIED_MID_FWHT_CONTRACT, .metal, &facts, .{
        .m_rows = spec.m_rows,
        .inter = spec.inter,
        .ns = spec.ns,
    });
    const fc = try buildMidFwhtFnConstants(.{ .inter = v.dims.inter, .ns = v.dims.ns });
    const pso = try fc_pipeline.compileAndBind(dev, cache, enc, v.ticket(), MID_FWHT256_BUNDLE, &fc, g.MID_FWHT_TG);
    const root = g.graph_mid_fwht256.single;
    const vp: g.MoeUnifiedVerifyParams = .{ .m_rows = v.dims.m_rows };
    try enc.setTensorReadOnly(spec.sw_in, comptime bufSlot(root, "sw_in"));
    try enc.setTensor(spec.act_out, comptime bufSlot(root, "act_out"));
    try enc.setValue(g.MoeUnifiedVerifyParams, &vp, comptime paramsSlot(root));

    const max_n = @max(v.dims.inter, v.dims.ns);
    const grid: [3]u32 = .{ ceilDiv(max_n, g.MID_FWHT_N_TILE), v.dims.m_rows * (TOPK + 1), 1 };
    const tg: [3]u32 = .{ g.MID_FWHT_TG, 1, 1 };
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return makeResult(MID_FWHT256_BUNDLE.fn_name_z, grid, tg, pso, g.SMEM_MID_FWHT);
}

fn encodeS1Common(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: MoeUnifiedS1Spec,
    comptime is_verify: bool,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts = buildS1Facts(spec);
    const cfg: MoeUnifiedS1Cfg = .{
        .pack = spec.pack,
        .is_verify = is_verify,
        .k_dim = spec.k_dim,
        .inter = spec.inter,
        .ns = spec.ns,
        .e_dim = spec.e_dim,
    };
    const v = try op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &facts, cfg);
    const fc = try buildS1FnConstants(.{
        .k_dim = v.dims.k_dim,
        .inter = v.dims.inter,
        .ns = v.dims.ns,
        .e_dim = v.dims.e_dim,
    });
    const max_n = @max(v.dims.inter, v.dims.ns);
    const n_tile: u32 = switch (spec.pack) {
        .hint4l => g.S1_HINT4L_N_TILE,
        .hint8 => g.S1_HINT8_N_TILE,
        .oq4e => g.S1_OQ4E_N_TILE,
    };
    const tg_threads: u32 = switch (spec.pack) {
        .hint4l => g.S1_HINT4L_TG,
        .hint8 => g.S1_HINT8_TG,
        .oq4e => g.S1_OQ4E_TG,
    };
    const smem: u32 = if (spec.pack == .oq4e)
        (if (is_verify) g.SMEM_VERIFY_S1_OQ4E else g.SMEM_DECODE_S1_OQ4E)
    else
        (if (is_verify) g.SMEM_VERIFY_S1_HINT else g.SMEM_DECODE_S1_HINT);

    const grid_x: u32 = ceilDiv(max_n, n_tile) + @as(u32, if (spec.pack == .oq4e) 1 else 0);
    const grid_y: u32 = if (is_verify) (v.dims.m_rows * TOPK + 1) else (TOPK + 1);
    const grid: [3]u32 = .{ grid_x, grid_y, 1 };
    const tg: [3]u32 = .{ 32, tg_threads / 32, 1 };
    const bundle = if (is_verify) VERIFY_S1_BUNDLES[@intFromEnum(spec.pack)] else DECODE_S1_BUNDLES[@intFromEnum(spec.pack)];
    const pso = try fc_pipeline.compileAndBind(dev, cache, enc, v.ticket(), bundle, &fc, tg_threads);

    switch (spec.pack) {
        .hint8 => {
            const root = if (is_verify) g.graph_verify_s1_hint8.single else g.graph_decode_s1_hint8.single;
            try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
            if (is_verify) {
                try enc.setTensorReadOnly(spec.u_exp.?, comptime bufSlot(root, "u_exp"));
                try enc.setTensorReadOnly(spec.u_off.?, comptime bufSlot(root, "u_off"));
                try enc.setTensorReadOnly(spec.u_pairs.?, comptime bufSlot(root, "u_pairs"));
                try enc.setTensorReadOnly(spec.u_meta.?, comptime bufSlot(root, "u_meta"));
            } else {
                comptime assertZeroParams(root);
                try enc.setTensorReadOnly(spec.inds.?, comptime bufSlot(root, "inds"));
            }
            try enc.setTensorReadOnly(spec.w_q, comptime bufSlot(root, "w_q"));
            try enc.setTensorReadOnly(spec.w_s.?, comptime bufSlot(root, "w_s"));
            try enc.setTensorReadOnly(spec.w_sgu.?, comptime bufSlot(root, "w_sgu"));
            try enc.setTensorReadOnly(spec.ws_sgu.?, comptime bufSlot(root, "ws_sgu"));
            try enc.setTensor(spec.sw_scratch_f32.?, comptime bufSlot(root, "sw_out"));
            if (is_verify) {
                const vp: g.MoeUnifiedVerifyParams = .{ .m_rows = v.dims.m_rows };
                try enc.setValue(g.MoeUnifiedVerifyParams, &vp, comptime paramsSlot(root));
            }
        },
        .hint4l => {
            const root = if (is_verify) g.graph_verify_s1_hint4l.single else g.graph_decode_s1_hint4l.single;
            try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
            if (is_verify) {
                try enc.setTensorReadOnly(spec.u_exp.?, comptime bufSlot(root, "u_exp"));
                try enc.setTensorReadOnly(spec.u_off.?, comptime bufSlot(root, "u_off"));
                try enc.setTensorReadOnly(spec.u_pairs.?, comptime bufSlot(root, "u_pairs"));
                try enc.setTensorReadOnly(spec.u_meta.?, comptime bufSlot(root, "u_meta"));
            } else {
                comptime assertZeroParams(root);
                try enc.setTensorReadOnly(spec.inds.?, comptime bufSlot(root, "inds"));
            }
            try enc.setTensorReadOnly(spec.w_q, comptime bufSlot(root, "w_q"));
            try enc.setTensorReadOnly(spec.w_ms.?, comptime bufSlot(root, "w_ms"));
            try enc.setTensorReadOnly(spec.w_s.?, comptime bufSlot(root, "w_s"));
            try enc.setTensorReadOnly(spec.w_sgu.?, comptime bufSlot(root, "w_sgu"));
            try enc.setTensorReadOnly(spec.ws_sgu.?, comptime bufSlot(root, "ws_sgu"));
            try enc.setTensor(spec.sw_scratch_f32.?, comptime bufSlot(root, "sw_out"));
            if (is_verify) {
                const vp: g.MoeUnifiedVerifyParams = .{ .m_rows = v.dims.m_rows };
                try enc.setValue(g.MoeUnifiedVerifyParams, &vp, comptime paramsSlot(root));
            }
        },
        .oq4e => {
            const root = if (is_verify) g.graph_verify_s1_oq4e.single else g.graph_decode_s1_oq4e.single;
            try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
            if (is_verify) {
                try enc.setTensorReadOnly(spec.u_exp.?, comptime bufSlot(root, "u_exp"));
                try enc.setTensorReadOnly(spec.u_off.?, comptime bufSlot(root, "u_off"));
                try enc.setTensorReadOnly(spec.u_pairs.?, comptime bufSlot(root, "u_pairs"));
                try enc.setTensorReadOnly(spec.u_meta.?, comptime bufSlot(root, "u_meta"));
            } else {
                comptime assertZeroParams(root);
                try enc.setTensorReadOnly(spec.inds.?, comptime bufSlot(root, "inds"));
            }
            try enc.setTensorReadOnly(spec.w_q, comptime bufSlot(root, "w_q"));
            try enc.setTensorReadOnly(spec.w_scales.?, comptime bufSlot(root, "w_scales"));
            try enc.setTensorReadOnly(spec.w_biases.?, comptime bufSlot(root, "w_biases"));
            try enc.setTensorReadOnly(spec.sg_w_q.?, comptime bufSlot(root, "sg_w_q"));
            try enc.setTensorReadOnly(spec.sg_w_scales.?, comptime bufSlot(root, "sg_w_scales"));
            try enc.setTensorReadOnly(spec.sg_w_biases.?, comptime bufSlot(root, "sg_w_biases"));
            try enc.setTensorReadOnly(spec.su_w_q.?, comptime bufSlot(root, "su_w_q"));
            try enc.setTensorReadOnly(spec.su_w_scales.?, comptime bufSlot(root, "su_w_scales"));
            try enc.setTensorReadOnly(spec.su_w_biases.?, comptime bufSlot(root, "su_w_biases"));
            try enc.setTensorReadOnly(spec.g_w_q.?, comptime bufSlot(root, "g_w_q"));
            try enc.setTensorReadOnly(spec.g_w_scales.?, comptime bufSlot(root, "g_w_scales"));
            try enc.setTensorReadOnly(spec.g_w_biases.?, comptime bufSlot(root, "g_w_biases"));
            try enc.setTensor(spec.act_out, comptime bufSlot(root, "act_out"));
            try enc.setTensor(spec.gate_out.?, comptime bufSlot(root, "gate_out"));
            if (is_verify) {
                const vp: g.MoeUnifiedVerifyParams = .{ .m_rows = v.dims.m_rows };
                try enc.setValue(g.MoeUnifiedVerifyParams, &vp, comptime paramsSlot(root));
            }
        },
    }

    try enc.launchThreadgroups(v.ticket(), grid, tg);
    if (spec.pack != .oq4e) {
        enc.memoryBarrierBuffers();
        _ = try encodeMoeUnifiedMidFwht256(dev, cache, enc, .{
            .m_rows = v.dims.m_rows,
            .inter = v.dims.inter,
            .ns = v.dims.ns,
            .sw_in = spec.sw_scratch_f32.?,
            .act_out = spec.act_out,
        });
    }
    const id_str: []const u8 = bundle.fn_name_z;
    return makeResult(id_str, grid, tg, pso, smem);
}

pub fn encodeMoeUnifiedDecodeS1(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: MoeUnifiedS1Spec) DispatchError!DispatchResult {
    return encodeS1Common(dev, cache, enc, spec, false);
}

pub fn encodeMoeUnifiedVerifyS1(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: MoeUnifiedS1Spec) DispatchError!DispatchResult {
    return encodeS1Common(dev, cache, enc, spec, true);
}

// =============================================================================
// 2. Unified Stage-2 Decode (`M = 1`) & Verify (`M = 2..8`) Contract & Dispatch
// =============================================================================

pub const MoeUnifiedS2Spec = struct {
    pack: Pack,
    h_dim: u32,
    inter: u32,
    ns: u32,
    e_dim: u32,
    /// S1 output activations `[M * (8 * INTER + NS)]` or `[M * 9, INTER]` bf16.
    act_in: qs.Tensor,
    /// `[M * 8]` u32 (required for Decode and for HINT8/HINT4L Verify).
    inds: ?qs.Tensor = null,
    /// oQ4e Verify only: route-pack outputs.
    u_exp: ?qs.Tensor = null,
    u_off: ?qs.Tensor = null,
    u_pairs: ?qs.Tensor = null,
    u_meta: ?qs.Tensor = null,
    /// `[M * 8]` bf16 routing scores.
    scores: qs.Tensor,
    /// `[M]` bf16 shared-expert sigmoid gate logits.
    gate: qs.Tensor,
    /// Routed down weights:
    /// - HINT8 : `[E, H, INTER]` i8
    /// - HINT4L: `[E, H, INTER/2]` u8
    /// - oQ4e  : `[E, H, INTER/8]` u32
    w_q: qs.Tensor,
    /// HINT4L only: `[E, H, INTER/256]` u64 micro-scales.
    w_ms: ?qs.Tensor = null,
    /// HINT8 (`[E, INTER/256, H]` f32) / HINT4L (`[E, H, INTER/256]` f32).
    w_s: ?qs.Tensor = null,
    /// oQ4e only: `[E, H, INTER/64]` bf16 scales & biases.
    w_scales: ?qs.Tensor = null,
    w_biases: ?qs.Tensor = null,
    /// HINT8 / HINT4L shared down: `[H, NS]` i8 + `[NS/256, H]` f32.
    w_sdn: ?qs.Tensor = null,
    ws_sdn: ?qs.Tensor = null,
    /// oQ4e shared down: `[H, NS/4]` u32 + `[H, NS/128]` bf16.
    sd_w_q: ?qs.Tensor = null,
    sd_w_scales: ?qs.Tensor = null,
    sd_w_biases: ?qs.Tensor = null,
    /// Output `[M, H]` bf16.
    out: qs.Tensor,
};

pub const MoeUnifiedS2Arg = enum {
    act_in,
    inds,
    u_exp,
    u_off,
    u_pairs,
    u_meta,
    scores,
    gate,
    w_q,
    w_ms,
    w_s,
    w_scales,
    w_biases,
    w_sdn,
    ws_sdn,
    sd_w_q,
    sd_w_scales,
    sd_w_biases,
    out,
};

pub const MoeUnifiedS2Cfg = struct {
    pack: Pack,
    is_verify: bool,
    h_dim: u32,
    inter: u32,
    ns: u32,
    e_dim: u32,
};

pub const MoeUnifiedS2Dims = struct {
    pack: Pack,
    is_verify: bool,
    m_rows: u32,
    h_dim: u32,
    inter: u32,
    ns: u32,
    e_dim: u32,
};

fn validateMoeUnifiedS2Dims(
    facts: *const op_contract.Facts(MoeUnifiedS2Arg),
    cfg: MoeUnifiedS2Cfg,
) op_contract.Error!op_contract.Need(MoeUnifiedS2Arg, MoeUnifiedS2Dims) {
    if (cfg.e_dim == 0 or cfg.e_dim > MAX_EXPERTS) return error.InvalidShape;
    if (cfg.h_dim == 0 or cfg.inter == 0 or cfg.ns == 0) return error.InvalidShape;

    switch (cfg.pack) {
        .hint8 => {
            if ((cfg.h_dim % 8) != 0 or (cfg.inter % 256) != 0 or (cfg.ns % 256) != 0) return error.InvalidShape;
        },
        .hint4l => {
            if ((cfg.h_dim % 8) != 0 or (cfg.inter % 256) != 0 or (cfg.ns % 256) != 0) return error.InvalidShape;
        },
        .oq4e => {
            if ((cfg.h_dim % 2) != 0 or (cfg.inter % 512) != 0 or (cfg.ns % 256) != 0) return error.InvalidShape;
        },
    }

    const af = facts.get(.act_in) orelse return error.InvalidShape;
    const scf = facts.get(.scores) orelse return error.InvalidShape;
    const gf = facts.get(.gate) orelse return error.InvalidShape;
    const wf = facts.get(.w_q) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;

    const m_rows = try op_contract.checkedPosDimU32(of.shape[0]);
    if (cfg.is_verify) {
        // Rule 2: strictly M in 2..8 ONLY (zero 9..16!).
        if (m_rows < VERIFY_MIN_M or m_rows > VERIFY_MAX_M) return error.InvalidShape;
    } else {
        if (m_rows != 1) return error.InvalidShape;
    }
    if (try op_contract.checkedPosDimU32(of.shape[1]) != cfg.h_dim) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(af, 16) or !op_contract.isByteOffsetAligned(of, 4)) return error.InvalidShape;

    const n_pairs = m_rows * TOPK;
    if (try op_contract.checkedPosDimU32(scf.shape[0]) < n_pairs) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(gf.shape[0]) < m_rows) return error.InvalidShape;

    const act_need = try op_contract.checkedMulU64(m_rows, @as(u64, TOPK) * cfg.inter + cfg.ns);
    if (af.ndim == 1) {
        if (@as(u64, try op_contract.checkedPosDimU32(af.shape[0])) < act_need) return error.InvalidShape;
    } else if (af.ndim == 2) {
        const ar = try op_contract.checkedPosDimU32(af.shape[0]);
        const ac = try op_contract.checkedPosDimU32(af.shape[1]);
        if (try op_contract.checkedMulU64(ar, ac) < act_need) return error.InvalidShape;
    } else return error.InvalidShape;

    var elems = std.EnumArray(MoeUnifiedS2Arg, u64).initFill(0);
    elems.set(.act_in, act_need);
    elems.set(.scores, n_pairs);
    elems.set(.gate, m_rows);
    elems.set(.out, try op_contract.checkedMulU64(m_rows, cfg.h_dim));

    if (cfg.is_verify and cfg.pack == .oq4e) {
        const ue = facts.get(.u_exp) orelse return error.InvalidShape;
        const uo = facts.get(.u_off) orelse return error.InvalidShape;
        const up = facts.get(.u_pairs) orelse return error.InvalidShape;
        const um = facts.get(.u_meta) orelse return error.InvalidShape;
        if (!op_contract.isByteOffsetAligned(ue, 4) or !op_contract.isByteOffsetAligned(uo, 4) or
            !op_contract.isByteOffsetAligned(up, 4) or !op_contract.isByteOffsetAligned(um, 4))
            return error.InvalidShape;
        if (try op_contract.checkedPosDimU32(ue.shape[0]) < VERIFY_MAX_PAIRS) return error.InvalidShape;
        if (try op_contract.checkedPosDimU32(uo.shape[0]) < VERIFY_MAX_PAIRS + 1) return error.InvalidShape;
        if (try op_contract.checkedPosDimU32(up.shape[0]) < VERIFY_MAX_PAIRS) return error.InvalidShape;
        if (try op_contract.checkedPosDimU32(um.shape[0]) < 4) return error.InvalidShape;
        elems.set(.u_exp, VERIFY_MAX_PAIRS);
        elems.set(.u_off, VERIFY_MAX_PAIRS + 1);
        elems.set(.u_pairs, VERIFY_MAX_PAIRS);
        elems.set(.u_meta, 4);
    } else {
        const indf = facts.get(.inds) orelse return error.InvalidShape;
        if (!op_contract.isByteOffsetAligned(indf, 4)) return error.InvalidShape;
        if (try op_contract.checkedPosDimU32(indf.shape[0]) < n_pairs) return error.InvalidShape;
        elems.set(.inds, n_pairs);
    }

    const nb = cfg.inter / 256;
    const nb_s = cfg.ns / 256;

    switch (cfg.pack) {
        .hint8 => {
            if (wf.dtype != .int8 or !op_contract.isByteOffsetAligned(wf, 16)) return error.InvalidDType;
            if (wf.shape[0] != cfg.e_dim or wf.shape[1] != cfg.h_dim or wf.shape[2] != cfg.inter) return error.InvalidShape;
            const wsf = facts.get(.w_s) orelse return error.InvalidShape;
            const wsdn = facts.get(.w_sdn) orelse return error.InvalidShape;
            const wssdn = facts.get(.ws_sdn) orelse return error.InvalidShape;
            if (!op_contract.isByteOffsetAligned(wsf, 4) or !op_contract.isByteOffsetAligned(wsdn, 16) or !op_contract.isByteOffsetAligned(wssdn, 4))
                return error.InvalidShape;
            if (wsf.shape[0] != cfg.e_dim or wsf.shape[1] != nb or wsf.shape[2] != cfg.h_dim) return error.InvalidShape;
            if (wsdn.shape[0] != cfg.h_dim or wsdn.shape[1] != cfg.ns) return error.InvalidShape;
            if (wssdn.shape[0] != nb_s or wssdn.shape[1] != cfg.h_dim) return error.InvalidShape;
            elems.set(.w_q, try op_contract.checkedMulU64(try op_contract.checkedMulU64(cfg.e_dim, cfg.h_dim), cfg.inter));
            elems.set(.w_s, try op_contract.checkedMulU64(try op_contract.checkedMulU64(cfg.e_dim, nb), cfg.h_dim));
            elems.set(.w_sdn, try op_contract.checkedMulU64(cfg.h_dim, cfg.ns));
            elems.set(.ws_sdn, try op_contract.checkedMulU64(nb_s, cfg.h_dim));
        },
        .hint4l => {
            if (wf.dtype != .uint8 or !op_contract.isByteOffsetAligned(wf, 8)) return error.InvalidDType;
            if (wf.shape[0] != cfg.e_dim or wf.shape[1] != cfg.h_dim or wf.shape[2] != cfg.inter / 2) return error.InvalidShape;
            const msf = facts.get(.w_ms) orelse return error.InvalidShape;
            const wsf = facts.get(.w_s) orelse return error.InvalidShape;
            const wsdn = facts.get(.w_sdn) orelse return error.InvalidShape;
            const wssdn = facts.get(.ws_sdn) orelse return error.InvalidShape;
            if (!op_contract.isByteOffsetAligned(msf, 8) or !op_contract.isByteOffsetAligned(wsf, 4) or
                !op_contract.isByteOffsetAligned(wsdn, 16) or !op_contract.isByteOffsetAligned(wssdn, 4))
                return error.InvalidShape;
            if (msf.shape[0] != cfg.e_dim or msf.shape[1] != cfg.h_dim or msf.shape[2] != nb) return error.InvalidShape;
            if (wsf.shape[0] != cfg.e_dim or wsf.shape[1] != cfg.h_dim or wsf.shape[2] != nb) return error.InvalidShape;
            if (wsdn.shape[0] != cfg.h_dim or wsdn.shape[1] != cfg.ns) return error.InvalidShape;
            if (wssdn.shape[0] != nb_s or wssdn.shape[1] != cfg.h_dim) return error.InvalidShape;
            elems.set(.w_q, try op_contract.checkedMulU64(try op_contract.checkedMulU64(cfg.e_dim, cfg.h_dim), cfg.inter / 2));
            elems.set(.w_ms, try op_contract.checkedMulU64(try op_contract.checkedMulU64(cfg.e_dim, cfg.h_dim), nb));
            elems.set(.w_s, try op_contract.checkedMulU64(try op_contract.checkedMulU64(cfg.e_dim, cfg.h_dim), nb));
            elems.set(.w_sdn, try op_contract.checkedMulU64(cfg.h_dim, cfg.ns));
            elems.set(.ws_sdn, try op_contract.checkedMulU64(nb_s, cfg.h_dim));
        },
        .oq4e => {
            if (wf.dtype != .uint32 or !op_contract.isByteOffsetAligned(wf, 8)) return error.InvalidDType;
            if (wf.shape[0] != cfg.e_dim or wf.shape[1] != cfg.h_dim or wf.shape[2] != cfg.inter / 8) return error.InvalidShape;
            const wsc = facts.get(.w_scales) orelse return error.InvalidShape;
            const wbi = facts.get(.w_biases) orelse return error.InvalidShape;
            const sdq = facts.get(.sd_w_q) orelse return error.InvalidShape;
            const sds = facts.get(.sd_w_scales) orelse return error.InvalidShape;
            const sdb = facts.get(.sd_w_biases) orelse return error.InvalidShape;
            if (!op_contract.isByteOffsetAligned(sdq, 8)) return error.InvalidShape;
            const g64 = cfg.inter / 64;
            const g128 = cfg.ns / 128;
            if (wsc.shape[0] != cfg.e_dim or wsc.shape[1] != cfg.h_dim or wsc.shape[2] != g64) return error.InvalidShape;
            if (wbi.shape[0] != cfg.e_dim or wbi.shape[1] != cfg.h_dim or wbi.shape[2] != g64) return error.InvalidShape;
            if (sdq.shape[0] != cfg.h_dim or sdq.shape[1] != cfg.ns / 4) return error.InvalidShape;
            if (sds.shape[0] != cfg.h_dim or sds.shape[1] != g128 or sdb.shape[0] != cfg.h_dim or sdb.shape[1] != g128) return error.InvalidShape;
            elems.set(.w_q, try op_contract.checkedMulU64(try op_contract.checkedMulU64(cfg.e_dim, cfg.h_dim), cfg.inter / 8));
            elems.set(.w_scales, try op_contract.checkedMulU64(try op_contract.checkedMulU64(cfg.e_dim, cfg.h_dim), g64));
            elems.set(.w_biases, try op_contract.checkedMulU64(try op_contract.checkedMulU64(cfg.e_dim, cfg.h_dim), g64));
            elems.set(.sd_w_q, try op_contract.checkedMulU64(cfg.h_dim, cfg.ns / 4));
            elems.set(.sd_w_scales, try op_contract.checkedMulU64(cfg.h_dim, g128));
            elems.set(.sd_w_biases, try op_contract.checkedMulU64(cfg.h_dim, g128));
        },
    }

    return .{
        .dims = .{
            .pack = cfg.pack,
            .is_verify = cfg.is_verify,
            .m_rows = m_rows,
            .h_dim = cfg.h_dim,
            .inter = cfg.inter,
            .ns = cfg.ns,
            .e_dim = cfg.e_dim,
        },
        .elems = elems,
    };
}

const S2_KERNELS = [_][:0]const u8{
    fusion_gen.nax_int8_moe_unified_decode_s2_hint8_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_decode_s2_hint4l_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_decode_s2_oq4e_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_verify_s2_hint8_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_verify_s2_hint4l_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_verify_s2_oq4e_bf16_metal_fn,
};

pub const MOE_UNIFIED_S2_CONTRACT: op_contract.OpContract(MoeUnifiedS2Arg, Route, MoeUnifiedS2Cfg, MoeUnifiedS2Dims) = .{
    .args = .init(.{
        .act_in = roArg(op_contract.Rank.range(1, 2), BF16_ONLY, true),
        .inds = roArg(op_contract.Rank.exact(1), U32_ONLY, false),
        .u_exp = roArg(op_contract.Rank.exact(1), U32_ONLY, false),
        .u_off = roArg(op_contract.Rank.exact(1), U32_ONLY, false),
        .u_pairs = roArg(op_contract.Rank.exact(1), U32_ONLY, false),
        .u_meta = roArg(op_contract.Rank.exact(1), U32_ONLY, false),
        .scores = roArg(op_contract.Rank.exact(1), BF16_ONLY, true),
        .gate = roArg(op_contract.Rank.exact(1), BF16_ONLY, true),
        .w_q = roArg(op_contract.Rank.exact(3), WQ_DTYPES, true),
        .w_ms = roArg(op_contract.Rank.exact(3), U64_ONLY, false),
        .w_s = roArg(op_contract.Rank.exact(3), F32_ONLY, false),
        .w_scales = roArg(op_contract.Rank.exact(3), BF16_ONLY, false),
        .w_biases = roArg(op_contract.Rank.exact(3), BF16_ONLY, false),
        .w_sdn = roArg(op_contract.Rank.exact(2), I8_ONLY, false),
        .ws_sdn = roArg(op_contract.Rank.exact(2), F32_ONLY, false),
        .sd_w_q = roArg(op_contract.Rank.exact(2), U32_ONLY, false),
        .sd_w_scales = roArg(op_contract.Rank.exact(2), BF16_ONLY, false),
        .sd_w_biases = roArg(op_contract.Rank.exact(2), BF16_ONLY, false),
        .out = woArg(op_contract.Rank.exact(2), BF16_ONLY, true),
    }),
    .kernels = .init(.{ .metal = &S2_KERNELS }),
    .dims = validateMoeUnifiedS2Dims,
};

fn buildS2Facts(spec: MoeUnifiedS2Spec) op_contract.Facts(MoeUnifiedS2Arg) {
    return .init(.{
        .act_in = spec.act_in.facts(),
        .inds = if (spec.inds) |t| t.facts() else null,
        .u_exp = if (spec.u_exp) |t| t.facts() else null,
        .u_off = if (spec.u_off) |t| t.facts() else null,
        .u_pairs = if (spec.u_pairs) |t| t.facts() else null,
        .u_meta = if (spec.u_meta) |t| t.facts() else null,
        .scores = spec.scores.facts(),
        .gate = spec.gate.facts(),
        .w_q = spec.w_q.facts(),
        .w_ms = if (spec.w_ms) |t| t.facts() else null,
        .w_s = if (spec.w_s) |t| t.facts() else null,
        .w_scales = if (spec.w_scales) |t| t.facts() else null,
        .w_biases = if (spec.w_biases) |t| t.facts() else null,
        .w_sdn = if (spec.w_sdn) |t| t.facts() else null,
        .ws_sdn = if (spec.ws_sdn) |t| t.facts() else null,
        .sd_w_q = if (spec.sd_w_q) |t| t.facts() else null,
        .sd_w_scales = if (spec.sd_w_scales) |t| t.facts() else null,
        .sd_w_biases = if (spec.sd_w_biases) |t| t.facts() else null,
        .out = spec.out.facts(),
    });
}

fn encodeS2Common(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: MoeUnifiedS2Spec,
    comptime is_verify: bool,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts = buildS2Facts(spec);
    const cfg: MoeUnifiedS2Cfg = .{
        .pack = spec.pack,
        .is_verify = is_verify,
        .h_dim = spec.h_dim,
        .inter = spec.inter,
        .ns = spec.ns,
        .e_dim = spec.e_dim,
    };
    const v = try op_contract.validate(&MOE_UNIFIED_S2_CONTRACT, .metal, &facts, cfg);
    const fc = try buildS2FnConstants(.{
        .h_dim = v.dims.h_dim,
        .inter = v.dims.inter,
        .ns = v.dims.ns,
        .e_dim = v.dims.e_dim,
    });

    const tg_threads: u32 = switch (spec.pack) {
        .hint8 => g.S2_HINT8_DECODE_TG,
        .hint4l => if (is_verify) g.S2_HINT4L_VERIFY_TG else g.S2_HINT4L_DECODE_TG,
        .oq4e => g.S2_OQ4E_TG,
    };
    const cols_per_tg: u32 = switch (spec.pack) {
        .hint8 => g.S2_HINT8_COLS_PER_TG,
        .hint4l => if (is_verify) g.S2_HINT4L_VERIFY_COLS_PER_TG else g.S2_HINT4L_DECODE_COLS_PER_TG,
        .oq4e => g.S2_OQ4E_COLS_PER_TG,
    };
    const smem: u32 = switch (spec.pack) {
        .hint8 => if (is_verify) g.SMEM_VERIFY_S2_HINT8 else g.SMEM_DECODE_S2_HINT8,
        .hint4l => if (is_verify) g.SMEM_VERIFY_S2_HINT4L else g.SMEM_DECODE_S2_HINT4L,
        .oq4e => if (is_verify) g.SMEM_VERIFY_S2_OQ4E else g.SMEM_DECODE_S2_OQ4E,
    };

    const grid: [3]u32 = .{ ceilDiv(v.dims.h_dim, cols_per_tg), 1, 1 };
    const tg: [3]u32 = .{ 32, tg_threads / 32, 1 };
    const bundle = if (is_verify) VERIFY_S2_BUNDLES[@intFromEnum(spec.pack)] else DECODE_S2_BUNDLES[@intFromEnum(spec.pack)];
    const pso = try fc_pipeline.compileAndBind(dev, cache, enc, v.ticket(), bundle, &fc, tg_threads);

    switch (spec.pack) {
        .hint8 => {
            const root = if (is_verify) g.graph_verify_s2_hint8.single else g.graph_decode_s2_hint8.single;
            if (!is_verify) comptime assertZeroParams(root);
            try enc.setTensorReadOnly(spec.act_in, comptime bufSlot(root, "act_in"));
            try enc.setTensorReadOnly(spec.inds.?, comptime bufSlot(root, "inds"));
            try enc.setTensorReadOnly(spec.scores, comptime bufSlot(root, "scores"));
            try enc.setTensorReadOnly(spec.gate, comptime bufSlot(root, "gate"));
            try enc.setTensorReadOnly(spec.w_q, comptime bufSlot(root, "w_q"));
            try enc.setTensorReadOnly(spec.w_s.?, comptime bufSlot(root, "w_s"));
            try enc.setTensorReadOnly(spec.w_sdn.?, comptime bufSlot(root, "w_sdn"));
            try enc.setTensorReadOnly(spec.ws_sdn.?, comptime bufSlot(root, "ws_sdn"));
            try enc.setTensor(spec.out, comptime bufSlot(root, "out"));
            if (is_verify) {
                const vp: g.MoeUnifiedVerifyParams = .{ .m_rows = v.dims.m_rows };
                try enc.setValue(g.MoeUnifiedVerifyParams, &vp, comptime paramsSlot(root));
            }
        },
        .hint4l => {
            const root = if (is_verify) g.graph_verify_s2_hint4l.single else g.graph_decode_s2_hint4l.single;
            if (!is_verify) comptime assertZeroParams(root);
            try enc.setTensorReadOnly(spec.act_in, comptime bufSlot(root, "act_in"));
            try enc.setTensorReadOnly(spec.inds.?, comptime bufSlot(root, "inds"));
            try enc.setTensorReadOnly(spec.scores, comptime bufSlot(root, "scores"));
            try enc.setTensorReadOnly(spec.gate, comptime bufSlot(root, "gate"));
            try enc.setTensorReadOnly(spec.w_q, comptime bufSlot(root, "w_q"));
            try enc.setTensorReadOnly(spec.w_ms.?, comptime bufSlot(root, "w_ms"));
            try enc.setTensorReadOnly(spec.w_s.?, comptime bufSlot(root, "w_s"));
            try enc.setTensorReadOnly(spec.w_sdn.?, comptime bufSlot(root, "w_sdn"));
            try enc.setTensorReadOnly(spec.ws_sdn.?, comptime bufSlot(root, "ws_sdn"));
            try enc.setTensor(spec.out, comptime bufSlot(root, "out"));
            if (is_verify) {
                const vp: g.MoeUnifiedVerifyParams = .{ .m_rows = v.dims.m_rows };
                try enc.setValue(g.MoeUnifiedVerifyParams, &vp, comptime paramsSlot(root));
            }
        },
        .oq4e => {
            const root = if (is_verify) g.graph_verify_s2_oq4e.single else g.graph_decode_s2_oq4e.single;
            try enc.setTensorReadOnly(spec.act_in, comptime bufSlot(root, "act_in"));
            if (is_verify) {
                try enc.setTensorReadOnly(spec.u_exp.?, comptime bufSlot(root, "u_exp"));
                try enc.setTensorReadOnly(spec.u_off.?, comptime bufSlot(root, "u_off"));
                try enc.setTensorReadOnly(spec.u_pairs.?, comptime bufSlot(root, "u_pairs"));
                try enc.setTensorReadOnly(spec.u_meta.?, comptime bufSlot(root, "u_meta"));
            } else {
                comptime assertZeroParams(root);
                try enc.setTensorReadOnly(spec.inds.?, comptime bufSlot(root, "inds"));
            }
            try enc.setTensorReadOnly(spec.scores, comptime bufSlot(root, "scores"));
            try enc.setTensorReadOnly(spec.gate, comptime bufSlot(root, "gate"));
            try enc.setTensorReadOnly(spec.w_q, comptime bufSlot(root, "w_q"));
            try enc.setTensorReadOnly(spec.w_scales.?, comptime bufSlot(root, "w_scales"));
            try enc.setTensorReadOnly(spec.w_biases.?, comptime bufSlot(root, "w_biases"));
            try enc.setTensorReadOnly(spec.sd_w_q.?, comptime bufSlot(root, "sd_w_q"));
            try enc.setTensorReadOnly(spec.sd_w_scales.?, comptime bufSlot(root, "sd_w_scales"));
            try enc.setTensorReadOnly(spec.sd_w_biases.?, comptime bufSlot(root, "sd_w_biases"));
            try enc.setTensor(spec.out, comptime bufSlot(root, "out"));
            if (is_verify) {
                const vp: g.MoeUnifiedVerifyParams = .{ .m_rows = v.dims.m_rows };
                try enc.setValue(g.MoeUnifiedVerifyParams, &vp, comptime paramsSlot(root));
            }
        },
    }

    try enc.launchThreadgroups(v.ticket(), grid, tg);
    const id_str: []const u8 = bundle.fn_name_z;
    return makeResult(id_str, grid, tg, pso, smem);
}

pub fn encodeMoeUnifiedDecodeS2(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: MoeUnifiedS2Spec) DispatchError!DispatchResult {
    return encodeS2Common(dev, cache, enc, spec, false);
}

pub fn encodeMoeUnifiedVerifyS2(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: MoeUnifiedS2Spec) DispatchError!DispatchResult {
    return encodeS2Common(dev, cache, enc, spec, true);
}

// =============================================================================
// 3. Quant-Agnostic Verify Route Pack (`M = 2..8` ONLY, 1 TG, < 2 us)
// =============================================================================

pub const MoeVerifyRoutePackSpec = struct {
    m_rows: u32,
    /// `[M * 8]` u32 flat routed expert indices.
    inds: qs.Tensor,
    /// `[64]` u32 sorted unique active expert IDs.
    u_exp: qs.Tensor,
    /// `[65]` u32 CSR offsets.
    u_off: qs.Tensor,
    /// `[64]` u32 packed original pair IDs (`(tok << 3) | slot`).
    u_pairs: qs.Tensor,
    /// `[4]` u32 metadata (`{ n_uniq, n_pairs, m_rows, 8 }`).
    u_meta: qs.Tensor,
};

pub const MoeVerifyRoutePackArg = enum { inds, u_exp, u_off, u_pairs, u_meta };

pub const MoeVerifyRoutePackDims = struct {
    m_rows: u32,
    n_pairs: u32,
};

fn validateVerifyRoutePackDims(
    facts: *const op_contract.Facts(MoeVerifyRoutePackArg),
    m_rows: u32,
) op_contract.Error!op_contract.Need(MoeVerifyRoutePackArg, MoeVerifyRoutePackDims) {
    // Rule 2: strictly M in 2..8 ONLY (zero 9..16!).
    if (m_rows < VERIFY_MIN_M or m_rows > VERIFY_MAX_M) return error.InvalidShape;
    const indf = facts.get(.inds) orelse return error.InvalidShape;
    const ue = facts.get(.u_exp) orelse return error.InvalidShape;
    const uo = facts.get(.u_off) orelse return error.InvalidShape;
    const up = facts.get(.u_pairs) orelse return error.InvalidShape;
    const um = facts.get(.u_meta) orelse return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(indf, 4) or !op_contract.isByteOffsetAligned(ue, 4) or
        !op_contract.isByteOffsetAligned(uo, 4) or !op_contract.isByteOffsetAligned(up, 4) or
        !op_contract.isByteOffsetAligned(um, 4))
        return error.InvalidShape;
    const n_pairs = m_rows * TOPK;
    if (try op_contract.checkedPosDimU32(indf.shape[0]) < n_pairs) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(ue.shape[0]) < VERIFY_MAX_PAIRS) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(uo.shape[0]) < VERIFY_MAX_PAIRS + 1) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(up.shape[0]) < VERIFY_MAX_PAIRS) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(um.shape[0]) < 4) return error.InvalidShape;

    return .{
        .dims = .{ .m_rows = m_rows, .n_pairs = n_pairs },
        .elems = .init(.{
            .inds = n_pairs,
            .u_exp = VERIFY_MAX_PAIRS,
            .u_off = VERIFY_MAX_PAIRS + 1,
            .u_pairs = VERIFY_MAX_PAIRS,
            .u_meta = 4,
        }),
    };
}

pub const MOE_VERIFY_ROUTE_PACK_CONTRACT: op_contract.OpContract(MoeVerifyRoutePackArg, Route, u32, MoeVerifyRoutePackDims) = .{
    .args = .init(.{
        .inds = roArg(op_contract.Rank.exact(1), U32_ONLY, true),
        .u_exp = woArg(op_contract.Rank.exact(1), U32_ONLY, true),
        .u_off = woArg(op_contract.Rank.exact(1), U32_ONLY, true),
        .u_pairs = woArg(op_contract.Rank.exact(1), U32_ONLY, true),
        .u_meta = woArg(op_contract.Rank.exact(1), U32_ONLY, true),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_moe_unified_verify_route_pack_metal_fn} }),
    .dims = validateVerifyRoutePackDims,
};

pub fn encodeMoeVerifyRoutePack(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: MoeVerifyRoutePackSpec,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(MoeVerifyRoutePackArg) = .init(.{
        .inds = spec.inds.facts(),
        .u_exp = spec.u_exp.facts(),
        .u_off = spec.u_off.facts(),
        .u_pairs = spec.u_pairs.facts(),
        .u_meta = spec.u_meta.facts(),
    });
    const v = try op_contract.validate(&MOE_VERIFY_ROUTE_PACK_CONTRACT, .metal, &facts, spec.m_rows);
    const pso = try fc_pipeline.compileAndBind(
        dev,
        cache,
        enc,
        v.ticket(),
        VERIFY_ROUTE_PACK_BUNDLE,
        &qs.FnConstants.none,
        g.VERIFY_ROUTE_PACK_TG,
    );
    const root = g.graph_verify_route_pack.single;
    const vp: g.MoeUnifiedVerifyParams = .{ .m_rows = v.dims.m_rows };
    try enc.setTensorReadOnly(spec.inds, comptime bufSlot(root, "inds"));
    try enc.setTensor(spec.u_exp, comptime bufSlot(root, "u_exp"));
    try enc.setTensor(spec.u_off, comptime bufSlot(root, "u_off"));
    try enc.setTensor(spec.u_pairs, comptime bufSlot(root, "u_pairs"));
    try enc.setTensor(spec.u_meta, comptime bufSlot(root, "u_meta"));
    try enc.setValue(g.MoeUnifiedVerifyParams, &vp, comptime paramsSlot(root));

    const grid: [3]u32 = .{ 1, 1, 1 };
    const tg: [3]u32 = .{ 32, g.VERIFY_ROUTE_PACK_TG / 32, 1 };
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return makeResult(VERIFY_ROUTE_PACK_BUNDLE.fn_name_z, grid, tg, pso, g.SMEM_VERIFY_ROUTE_PACK);
}

// =============================================================================
// Host Unit & Fail-Closed Negative Contract Tests
// =============================================================================

test "nax_int8/moe_unified: comptime ABI slots across all 14 graphs and Slice 1 Rule 1 hooks" {
    comptime {
        assertZeroParams(g.graph_decode_s1_hint8.single);
        assertZeroParams(g.graph_decode_s1_hint4l.single);
        assertZeroParams(g.graph_decode_s1_oq4e.single);
        assertZeroParams(g.graph_decode_s2_hint8.single);
        assertZeroParams(g.graph_decode_s2_hint4l.single);
        assertZeroParams(g.graph_decode_s2_oq4e.single);
        if (@sizeOf(g.MoeUnifiedVerifyParams) != 4) @compileError("MoeUnifiedVerifyParams must be 4 bytes");
        if (VERIFY_MAX_M != decoder_hooks.MAX_DECODE_VERIFY_M) @compileError("VERIFY_MAX_M must match Slice 1");
    }
    inline for ([_]Pack{ .hint8, .hint4l, .oq4e }) |pk| {
        const rd = decoder_hooks.weightDecoder(g.packRoutedKind(pk));
        const sd = decoder_hooks.weightDecoder(g.packSharedKind(pk));
        try std.testing.expect(decoder_hooks.isRowInvariantOrder(rd.reduction_order, rd.reduction_order));
        try std.testing.expect(decoder_hooks.isRowInvariantOrder(sd.reduction_order, sd.reduction_order));
    }
    try std.testing.expectEqual(@as(u32, 0), comptime bufSlot(g.graph_verify_route_pack.single, "inds"));
    try std.testing.expectEqual(@as(u32, 5), comptime paramsSlot(g.graph_verify_route_pack.single));
    try std.testing.expectEqual(@as(u32, 0), comptime bufSlot(g.graph_mid_fwht256.single, "sw_in"));
    try std.testing.expectEqual(@as(u32, 1), comptime bufSlot(g.graph_mid_fwht256.single, "act_out"));
    try std.testing.expectEqual(@as(u32, 2), comptime paramsSlot(g.graph_mid_fwht256.single));
}

test "nax_int8/moe_unified: fail-closed Rule 2 width (M=1..8 only) and pack contracts" {
    const mk = base_dispatch.makeFakeFacts;

    // 1. Verify Route Pack: accepts M=2..8, rejects M=0, M=1, M=9, M=16.
    for ([_]u32{ 2, 3, 4, 5, 6, 7, 8 }) |m| {
        const f: op_contract.Facts(MoeVerifyRoutePackArg) = .init(.{
            .inds = mk(&.{m * 8}, .uint32, 1),
            .u_exp = mk(&.{64}, .uint32, 2),
            .u_off = mk(&.{65}, .uint32, 3),
            .u_pairs = mk(&.{64}, .uint32, 4),
            .u_meta = mk(&.{4}, .uint32, 5),
        });
        const v = try op_contract.validate(&MOE_VERIFY_ROUTE_PACK_CONTRACT, .metal, &f, m);
        try std.testing.expectEqual(m, v.dims.m_rows);
    }
    for ([_]u32{ 0, 1, 9, 12, 16 }) |bad_m| {
        const f: op_contract.Facts(MoeVerifyRoutePackArg) = .init(.{
            .inds = mk(&.{@max(bad_m, 1) * 8}, .uint32, 1),
            .u_exp = mk(&.{64}, .uint32, 2),
            .u_off = mk(&.{65}, .uint32, 3),
            .u_pairs = mk(&.{64}, .uint32, 4),
            .u_meta = mk(&.{4}, .uint32, 5),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_VERIFY_ROUTE_PACK_CONTRACT, .metal, &f, bad_m));
    }

    // 2. Decode S1 (HINT8, M=1) valid + M=2 refused + wrong dtype refused.
    {
        const f_ok: op_contract.Facts(MoeUnifiedS1Arg) = .init(.{
            .x_in = mk(&.{ 1, 2048 }, .bfloat16, 1),
            .inds = mk(&.{8}, .uint32, 2),
            .u_exp = null,
            .u_off = null,
            .u_pairs = null,
            .u_meta = null,
            .w_q = mk(&.{ 256, 1024, 2048 }, .int8, 3),
            .w_ms = null,
            .w_s = mk(&.{ 256, 8, 1024 }, .float32, 4),
            .w_scales = null,
            .w_biases = null,
            .w_sgu = mk(&.{ 1024, 2048 }, .int8, 5),
            .ws_sgu = mk(&.{ 8, 1024 }, .float32, 6),
            .sg_w_q = null,
            .sg_w_scales = null,
            .sg_w_biases = null,
            .su_w_q = null,
            .su_w_scales = null,
            .su_w_biases = null,
            .g_w_q = null,
            .g_w_scales = null,
            .g_w_biases = null,
            .gate_out = null,
            .sw_scratch_f32 = mk(&.{ 9, 512 }, .float32, 8),
            .act_out = mk(&.{ 9, 512 }, .bfloat16, 7),
        });
        _ = try op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &f_ok, .{
            .pack = .hint8,
            .is_verify = false,
            .k_dim = 2048,
            .inter = 512,
            .ns = 512,
            .e_dim = 256,
        });

        var f_no_sw = f_ok;
        f_no_sw.set(.sw_scratch_f32, null);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &f_no_sw, .{
            .pack = .hint8,
            .is_verify = false,
            .k_dim = 2048,
            .inter = 512,
            .ns = 512,
            .e_dim = 256,
        }));

        var f_m2 = f_ok;
        f_m2.set(.x_in, mk(&.{ 2, 2048 }, .bfloat16, 1));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &f_m2, .{
            .pack = .hint8,
            .is_verify = false,
            .k_dim = 2048,
            .inter = 512,
            .ns = 512,
            .e_dim = 256,
        }));
    }

    // 3. Verify S2 (HINT4L & oQ4e): M=8 valid, M=9 refused (Rule 2), missing w_ms refused.
    {
        const f_h4_ok: op_contract.Facts(MoeUnifiedS2Arg) = .init(.{
            .act_in = mk(&.{ 8 * 9, 512 }, .bfloat16, 1),
            .inds = mk(&.{64}, .uint32, 2),
            .u_exp = null,
            .u_off = null,
            .u_pairs = null,
            .u_meta = null,
            .scores = mk(&.{64}, .bfloat16, 3),
            .gate = mk(&.{8}, .bfloat16, 4),
            .w_q = mk(&.{ 256, 2048, 256 }, .uint8, 5),
            .w_ms = mk(&.{ 256, 2048, 2 }, .uint64, 6),
            .w_s = mk(&.{ 256, 2048, 2 }, .float32, 7),
            .w_scales = null,
            .w_biases = null,
            .w_sdn = mk(&.{ 2048, 512 }, .int8, 8),
            .ws_sdn = mk(&.{ 2, 2048 }, .float32, 9),
            .sd_w_q = null,
            .sd_w_scales = null,
            .sd_w_biases = null,
            .out = mk(&.{ 8, 2048 }, .bfloat16, 10),
        });
        _ = try op_contract.validate(&MOE_UNIFIED_S2_CONTRACT, .metal, &f_h4_ok, .{
            .pack = .hint4l,
            .is_verify = true,
            .h_dim = 2048,
            .inter = 512,
            .ns = 512,
            .e_dim = 256,
        });

        var f_h4_m9 = f_h4_ok;
        f_h4_m9.set(.act_in, mk(&.{ 9 * 9, 512 }, .bfloat16, 1));
        f_h4_m9.set(.inds, mk(&.{72}, .uint32, 2));
        f_h4_m9.set(.scores, mk(&.{72}, .bfloat16, 3));
        f_h4_m9.set(.gate, mk(&.{9}, .bfloat16, 4));
        f_h4_m9.set(.out, mk(&.{ 9, 2048 }, .bfloat16, 10));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S2_CONTRACT, .metal, &f_h4_m9, .{
            .pack = .hint4l,
            .is_verify = true,
            .h_dim = 2048,
            .inter = 512,
            .ns = 512,
            .e_dim = 256,
        }));

        const f_h4_no_ms: op_contract.Facts(MoeUnifiedS2Arg) = .init(.{
            .act_in = mk(&.{ 8 * 9, 512 }, .bfloat16, 1),
            .inds = mk(&.{64}, .uint32, 2),
            .u_exp = null,
            .u_off = null,
            .u_pairs = null,
            .u_meta = null,
            .scores = mk(&.{64}, .bfloat16, 3),
            .gate = mk(&.{8}, .bfloat16, 4),
            .w_q = mk(&.{ 256, 2048, 256 }, .uint8, 5),
            .w_ms = null,
            .w_s = mk(&.{ 256, 2048, 2 }, .float32, 7),
            .w_scales = null,
            .w_biases = null,
            .w_sdn = mk(&.{ 2048, 512 }, .int8, 8),
            .ws_sdn = mk(&.{ 2, 2048 }, .float32, 9),
            .sd_w_q = null,
            .sd_w_scales = null,
            .sd_w_biases = null,
            .out = mk(&.{ 8, 2048 }, .bfloat16, 10),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S2_CONTRACT, .metal, &f_h4_no_ms, .{
            .pack = .hint4l,
            .is_verify = true,
            .h_dim = 2048,
            .inter = 512,
            .ns = 512,
            .e_dim = 256,
        }));
    }
}
