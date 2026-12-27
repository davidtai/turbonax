// SPDX-License-Identifier: Apache-2.0
//! Epic `quicksilver-ai/qwen4#208` Slice 4: Fail-Closed Metal 4.0 `op_contract` Dispatchers
//! for Unified MoE Decode (`M = 1`) and Verify-Width Expert Dedup (`M = 2..16` via `<= 8`-row slices).
//!
//! Unifies HINT8, HINT4L, and oQ4e behind ONE canonical KGDAG dispatch interface:
//!   - `encodeMoeUnifiedDecodeS1`  (`M = 1`, fused Routed+Shared Gate/Up + SwiGLU + MidEpilogue;
//!                                  compiles S1 + MidFwht before launching S1 and handles the
//!                                  internal `S1 -> barrier -> MidFwht` barrier for HINT8/HINT4L)
//!   - `encodeMoeUnifiedDecodeS2`  (`M = 1`, fused Routed+Shared Down + Weighted Sum + Sigmoid Gate)
//!   - `encodeMoeUnifiedVerify`    (`M = 2..16`, single-owner verify chain: validates all contracts
//!                                  and compiles all required pipelines before launching any dispatch,
//!                                  encodes `RoutePack -> barrier -> S1 -> (barrier -> MidFwht) ->
//!                                  barrier -> S2` per `<= 8`-row slice with inter-slice barrier)
//!
//! Caller barrier contract:
//!   - `M = 1` decode: call `encodeMoeUnifiedDecodeS1` -> `enc.memoryBarrierBuffers()` ->
//!     `encodeMoeUnifiedDecodeS2`.
//!   - `M = 2..16` verify: call `encodeMoeUnifiedVerify` ONCE; all internal barriers (between
//!     RoutePack, S1, MidFwht, S2, and between `<= 8`-row slices when `M > 8`) are owned internally.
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
/// Max rows per verify GPU kernel slice (`8`, matching `decoder_hooks.MAX_DECODE_VERIFY_M`).
pub const VERIFY_MAX_M: u32 = g.VERIFY_MAX_M;
/// Max rows accepted by single-owner `encodeMoeUnifiedVerify` (`2..16`; `> 8` splits into two `2..8` slices).
pub const VERIFY_DISPATCH_MAX_M: u32 = 16;
pub const VERIFY_MAX_PAIRS: u32 = g.VERIFY_MAX_PAIRS;
pub const MAX_EXPERTS: u32 = g.MAX_EXPERTS;

/// Single-owner P24/P56 static-SMEM split for HINT8/HINT4L verify Stage-2 (`M = 2..4` -> P24, `M = 5..8` -> P56).
pub fn verifyS2UseP24(m_rows: u32) bool {
    return m_rows <= 4;
}

/// Partition of `m_rows in 2..16` into 1 or 2 verify slices, each strictly in `2..8`
/// (never a 1-row remainder: `9 -> {5, 4}`, `10 -> {8, 2}`, `12 -> {8, 4}`, `16 -> {8, 8}`).
pub const VerifySlicePlan = struct {
    count: u8,
    offsets: [2]u32,
    lengths: [2]u32,
};

pub fn planVerifySlices(m_rows: u32) op_contract.Error!VerifySlicePlan {
    if (m_rows < VERIFY_MIN_M or m_rows > VERIFY_DISPATCH_MAX_M) return error.InvalidShape;
    if (m_rows <= VERIFY_MAX_M) {
        return .{
            .count = 1,
            .offsets = .{ 0, 0 },
            .lengths = .{ m_rows, 0 },
        };
    }
    const first: u32 = if (m_rows == 9) 5 else 8;
    return .{
        .count = 2,
        .offsets = .{ 0, first },
        .lengths = .{ first, m_rows - first },
    };
}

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
    m_rows: u32 = 1,
};

pub const S2FcKey = struct {
    h_dim: u32,
    inter: u32,
    ns: u32,
    e_dim: u32,
    m_rows: u32 = 1,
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
    if (key.m_rows >= VERIFY_MIN_M) {
        try fc.putUint32(g.FC_S1_M, key.m_rows);
    }
    return fc;
}

pub fn buildS2FnConstants(key: S2FcKey) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putUint32(g.FC_S2_H, key.h_dim);
    try fc.putUint32(g.FC_S2_INTER, key.inter);
    try fc.putUint32(g.FC_S2_NS, key.ns);
    try fc.putUint32(g.FC_S2_E, key.e_dim);
    if (key.m_rows >= VERIFY_MIN_M) {
        try fc.putUint32(g.FC_S2_M, key.m_rows);
    }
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
const VERIFY_S2_M2_4_BUNDLES = [3]qs.KernelBundle{
    makeBundle("nax_int8_moe_unified_verify_s2_hint8_m2_4_bf16"),
    makeBundle("nax_int8_moe_unified_verify_s2_hint4l_m2_4_bf16"),
    makeBundle("nax_int8_moe_unified_verify_s2_oq4e_bf16"),
};
const VERIFY_S2_M5_8_BUNDLES = [3]qs.KernelBundle{
    makeBundle("nax_int8_moe_unified_verify_s2_hint8_m5_8_bf16"),
    makeBundle("nax_int8_moe_unified_verify_s2_hint4l_m5_8_bf16"),
    makeBundle("nax_int8_moe_unified_verify_s2_oq4e_bf16"),
};

fn verifyS2BundleForM(pack: Pack, m_rows: u32) qs.KernelBundle {
    return if (verifyS2UseP24(m_rows)) VERIFY_S2_M2_4_BUNDLES[@intFromEnum(pack)] else VERIFY_S2_M5_8_BUNDLES[@intFromEnum(pack)];
}

fn compileAndCheckOccupancy(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    bundle: qs.KernelBundle,
    fc: *const qs.FnConstants,
    min_tg_threads: u32,
) DispatchError!qs.Pipeline {
    const pso = try fc_pipeline.compileStaticFc(dev, cache, bundle, fc);
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.UnvalidatedDispatch;
    if (pso.simd_width != 32 or pso.max_tg_threads < min_tg_threads) return error.OccupancyFloorFailed;
    return pso;
}

pub fn prewarmMoeVerifyRoutePack(dev: qs.Device, cache: *qs.PipelineCache) qs.Error!qs.Pipeline {
    return fc_pipeline.compileStaticFc(dev, cache, VERIFY_ROUTE_PACK_BUNDLE, &qs.FnConstants.none);
}

pub fn prewarmMoeUnifiedMidFwht256Fc(dev: qs.Device, cache: *qs.PipelineCache, key: MidFwhtFcKey) qs.Error!qs.Pipeline {
    const fc = try buildMidFwhtFnConstants(key);
    return fc_pipeline.compileStaticFc(dev, cache, MID_FWHT256_BUNDLE, &fc);
}

pub fn prewarmMoeUnifiedS1Fc(dev: qs.Device, cache: *qs.PipelineCache, pack: Pack, is_verify: bool, key: S1FcKey) qs.Error!qs.Pipeline {
    if (pack != .oq4e) {
        _ = try prewarmMoeUnifiedMidFwht256Fc(dev, cache, .{ .inter = key.inter, .ns = key.ns });
    }
    if (!is_verify) {
        var dec_key = key;
        dec_key.m_rows = 1;
        const fc = try buildS1FnConstants(dec_key);
        return fc_pipeline.compileStaticFc(dev, cache, DECODE_S1_BUNDLES[@intFromEnum(pack)], &fc);
    }
    const bundle = VERIFY_S1_BUNDLES[@intFromEnum(pack)];
    if (key.m_rows >= VERIFY_MIN_M) {
        const fc = try buildS1FnConstants(key);
        return fc_pipeline.compileStaticFc(dev, cache, bundle, &fc);
    }
    var last: qs.Pipeline = undefined;
    var m: u32 = VERIFY_MIN_M;
    while (m <= VERIFY_MAX_M) : (m += 1) {
        var mk = key;
        mk.m_rows = m;
        const fc = try buildS1FnConstants(mk);
        last = try fc_pipeline.compileStaticFc(dev, cache, bundle, &fc);
    }
    return last;
}

pub fn prewarmMoeUnifiedS2Fc(dev: qs.Device, cache: *qs.PipelineCache, pack: Pack, is_verify: bool, key: S2FcKey) qs.Error!qs.Pipeline {
    if (!is_verify) {
        var dec_key = key;
        dec_key.m_rows = 1;
        const fc = try buildS2FnConstants(dec_key);
        return fc_pipeline.compileStaticFc(dev, cache, DECODE_S2_BUNDLES[@intFromEnum(pack)], &fc);
    }
    if (key.m_rows >= VERIFY_MIN_M) {
        const fc = try buildS2FnConstants(key);
        return fc_pipeline.compileStaticFc(dev, cache, verifyS2BundleForM(pack, key.m_rows), &fc);
    }
    var last: qs.Pipeline = undefined;
    var m: u32 = VERIFY_MIN_M;
    while (m <= VERIFY_MAX_M) : (m += 1) {
        var mk = key;
        mk.m_rows = m;
        const fc = try buildS2FnConstants(mk);
        last = try fc_pipeline.compileStaticFc(dev, cache, verifyS2BundleForM(pack, m), &fc);
    }
    return last;
}

pub const MoeUnifiedStage = enum(u8) {
    route_pack,
    mid_fwht256,
    decode_s1,
    decode_s2,
    verify_s1,
    verify_s2,
};

pub const MoeUnifiedPrewarmEntry = struct {
    /// `null` for pack-shared pipelines (`route_pack`, `mid_fwht256`).
    pack: ?Pack,
    stage: MoeUnifiedStage,
    /// `0` for M-independent stages, `1` for decode, `2..8` for verify (`9..16` slices reuse `2..8`).
    m_rows: u32,
};

pub const MoeUnifiedPrewarmSpec = struct {
    k_dim: u32,
    h_dim: u32,
    inter: u32,
    ns: u32,
    e_dim: u32,
};

/// Complete comptime prewarm list covering ALL MoE unified pipelines across all 3 packs:
///   - 1 `route_pack` + 1 `mid_fwht256` + 3 packs * (2 decode + 7 verify S1 + 7 verify S2) = 50 entries.
///   - `M = 9..16` verify slices strictly reuse the `M = 2..8` entries (0 extra pipelines).
pub const MOE_UNIFIED_PREWARM_LIST: [50]MoeUnifiedPrewarmEntry = blk: {
    var list: [50]MoeUnifiedPrewarmEntry = undefined;
    var idx: usize = 0;
    list[idx] = .{ .pack = null, .stage = .route_pack, .m_rows = 0 };
    idx += 1;
    list[idx] = .{ .pack = null, .stage = .mid_fwht256, .m_rows = 0 };
    idx += 1;
    for ([_]Pack{ .hint8, .hint4l, .oq4e }) |pk| {
        list[idx] = .{ .pack = pk, .stage = .decode_s1, .m_rows = 1 };
        idx += 1;
        list[idx] = .{ .pack = pk, .stage = .decode_s2, .m_rows = 1 };
        idx += 1;
        var m: u32 = VERIFY_MIN_M;
        while (m <= VERIFY_MAX_M) : (m += 1) {
            list[idx] = .{ .pack = pk, .stage = .verify_s1, .m_rows = m };
            idx += 1;
        }
        m = VERIFY_MIN_M;
        while (m <= VERIFY_MAX_M) : (m += 1) {
            list[idx] = .{ .pack = pk, .stage = .verify_s2, .m_rows = m };
            idx += 1;
        }
    }
    if (idx != 50) @compileError("MOE_UNIFIED_PREWARM_LIST size mismatch");
    break :blk list;
};

fn prewarmEntry(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    entry: MoeUnifiedPrewarmEntry,
    spec: MoeUnifiedPrewarmSpec,
) qs.Error!void {
    switch (entry.stage) {
        .route_pack => _ = try prewarmMoeVerifyRoutePack(dev, cache),
        .mid_fwht256 => _ = try prewarmMoeUnifiedMidFwht256Fc(dev, cache, .{ .inter = spec.inter, .ns = spec.ns }),
        .decode_s1 => {
            const fc = try buildS1FnConstants(.{ .k_dim = spec.k_dim, .inter = spec.inter, .ns = spec.ns, .e_dim = spec.e_dim, .m_rows = 1 });
            _ = try fc_pipeline.compileStaticFc(dev, cache, DECODE_S1_BUNDLES[@intFromEnum(entry.pack.?)], &fc);
        },
        .decode_s2 => {
            const fc = try buildS2FnConstants(.{ .h_dim = spec.h_dim, .inter = spec.inter, .ns = spec.ns, .e_dim = spec.e_dim, .m_rows = 1 });
            _ = try fc_pipeline.compileStaticFc(dev, cache, DECODE_S2_BUNDLES[@intFromEnum(entry.pack.?)], &fc);
        },
        .verify_s1 => {
            const fc = try buildS1FnConstants(.{ .k_dim = spec.k_dim, .inter = spec.inter, .ns = spec.ns, .e_dim = spec.e_dim, .m_rows = entry.m_rows });
            _ = try fc_pipeline.compileStaticFc(dev, cache, VERIFY_S1_BUNDLES[@intFromEnum(entry.pack.?)], &fc);
        },
        .verify_s2 => {
            const fc = try buildS2FnConstants(.{ .h_dim = spec.h_dim, .inter = spec.inter, .ns = spec.ns, .e_dim = spec.e_dim, .m_rows = entry.m_rows });
            _ = try fc_pipeline.compileStaticFc(dev, cache, verifyS2BundleForM(entry.pack.?, entry.m_rows), &fc);
        },
    }
}

/// Prewarm every unified MoE pipeline needed by `pack` across `M = 1` decode AND `M = 2..16` verify
/// so steady-state execution achieves `rt_jit == 0` (18 pipelines for HINT8/HINT4L, 17 for oQ4e).
pub fn prewarmMoeUnifiedPack(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    pack: Pack,
    spec: MoeUnifiedPrewarmSpec,
) qs.Error!u32 {
    var count: u32 = 0;
    for (MOE_UNIFIED_PREWARM_LIST) |entry| {
        if (entry.pack) |ep| {
            if (ep != pack) continue;
        } else if (entry.stage == .mid_fwht256 and pack == .oq4e) {
            continue;
        }
        try prewarmEntry(dev, cache, entry, spec);
        count += 1;
    }
    return count;
}

/// Prewarm the entire `MOE_UNIFIED_PREWARM_LIST` (all 50 pipelines across HINT8, HINT4L, and oQ4e).
pub fn prewarmMoeUnifiedAll(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    spec: MoeUnifiedPrewarmSpec,
) qs.Error!u32 {
    var count: u32 = 0;
    for (MOE_UNIFIED_PREWARM_LIST) |entry| {
        try prewarmEntry(dev, cache, entry, spec);
        count += 1;
    }
    return count;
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
            if (wf.dtype != .int8) return error.InvalidDType;
            if (!op_contract.isByteOffsetAligned(wf, 16)) return error.InvalidShape;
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
            if (wf.dtype != .uint8) return error.InvalidDType;
            if (!op_contract.isByteOffsetAligned(wf, 16)) return error.InvalidShape;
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
            if (wf.dtype != .uint32) return error.InvalidDType;
            if (!op_contract.isByteOffsetAligned(wf, 8)) return error.InvalidShape;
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

fn launchMidFwhtWithPso(
    enc: *qs.Encoder,
    ticket: op_contract.DispatchTicket,
    pso: qs.Pipeline,
    fc: *const qs.FnConstants,
    spec: MoeUnifiedMidFwhtSpec,
    dims: MoeUnifiedMidFwhtDims,
) DispatchError!DispatchResult {
    try fc_pipeline.bindChecked(enc, ticket, MID_FWHT256_BUNDLE, pso, fc, g.MID_FWHT_TG);
    const root = g.graph_mid_fwht256.single;
    const vp: g.MoeUnifiedVerifyParams = .{ .m_rows = dims.m_rows };
    try enc.setTensorReadOnly(spec.sw_in, comptime bufSlot(root, "sw_in"));
    try enc.setTensor(spec.act_out, comptime bufSlot(root, "act_out"));
    try enc.setValue(g.MoeUnifiedVerifyParams, &vp, comptime paramsSlot(root));

    const max_n = @max(dims.inter, dims.ns);
    const grid: [3]u32 = .{ ceilDiv(max_n, g.MID_FWHT_N_TILE), dims.m_rows * (TOPK + 1), 1 };
    const tg: [3]u32 = .{ g.MID_FWHT_TG, 1, 1 };
    try enc.launchThreadgroups(ticket, grid, tg);
    return makeResult(MID_FWHT256_BUNDLE.fn_name_z, grid, tg, pso, g.SMEM_MID_FWHT);
}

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
    const pso = try compileAndCheckOccupancy(dev, cache, MID_FWHT256_BUNDLE, &fc, g.MID_FWHT_TG);
    return launchMidFwhtWithPso(enc, v.ticket(), pso, &fc, spec, v.dims);
}

fn s1Geometry(pack: Pack, is_verify: bool, dims: MoeUnifiedS1Dims) struct {
    grid: [3]u32,
    tg: [3]u32,
    tg_threads: u32,
    smem: u32,
} {
    const max_n = @max(dims.inter, dims.ns);
    const n_tile: u32 = switch (pack) {
        .hint4l => g.S1_HINT4L_N_TILE,
        .hint8 => g.S1_HINT8_N_TILE,
        .oq4e => g.S1_OQ4E_N_TILE,
    };
    const tg_threads: u32 = switch (pack) {
        .hint4l => g.S1_HINT4L_TG,
        .hint8 => g.S1_HINT8_TG,
        .oq4e => g.S1_OQ4E_TG,
    };
    const smem: u32 = if (pack == .oq4e)
        (if (is_verify) g.SMEM_VERIFY_S1_OQ4E else g.SMEM_DECODE_S1_OQ4E)
    else
        (if (is_verify) g.SMEM_VERIFY_S1_HINT else g.SMEM_DECODE_S1_HINT);
    const grid_x: u32 = ceilDiv(max_n, n_tile) + @as(u32, if (pack == .oq4e) 1 else 0);
    const grid_y: u32 = if (is_verify) (dims.m_rows * TOPK + 1) else (TOPK + 1);
    return .{
        .grid = .{ grid_x, grid_y, 1 },
        .tg = .{ 32, tg_threads / 32, 1 },
        .tg_threads = tg_threads,
        .smem = smem,
    };
}

fn launchS1WithPso(
    enc: *qs.Encoder,
    ticket: op_contract.DispatchTicket,
    pso: qs.Pipeline,
    fc: *const qs.FnConstants,
    spec: MoeUnifiedS1Spec,
    dims: MoeUnifiedS1Dims,
    comptime is_verify: bool,
) DispatchError!DispatchResult {
    const geom = s1Geometry(spec.pack, is_verify, dims);
    const bundle = if (is_verify) VERIFY_S1_BUNDLES[@intFromEnum(spec.pack)] else DECODE_S1_BUNDLES[@intFromEnum(spec.pack)];
    try fc_pipeline.bindChecked(enc, ticket, bundle, pso, fc, geom.tg_threads);

    switch (spec.pack) {
        .hint8 => {
            const root = if (is_verify) g.graph_verify_s1_hint8.single else g.graph_decode_s1_hint8.single;
            comptime assertZeroParams(root);
            try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
            if (is_verify) {
                try enc.setTensorReadOnly(spec.u_exp.?, comptime bufSlot(root, "u_exp"));
                try enc.setTensorReadOnly(spec.u_off.?, comptime bufSlot(root, "u_off"));
                try enc.setTensorReadOnly(spec.u_pairs.?, comptime bufSlot(root, "u_pairs"));
                try enc.setTensorReadOnly(spec.u_meta.?, comptime bufSlot(root, "u_meta"));
            } else {
                try enc.setTensorReadOnly(spec.inds.?, comptime bufSlot(root, "inds"));
            }
            try enc.setTensorReadOnly(spec.w_q, comptime bufSlot(root, "w_q"));
            try enc.setTensorReadOnly(spec.w_s.?, comptime bufSlot(root, "w_s"));
            try enc.setTensorReadOnly(spec.w_sgu.?, comptime bufSlot(root, "w_sgu"));
            try enc.setTensorReadOnly(spec.ws_sgu.?, comptime bufSlot(root, "ws_sgu"));
            try enc.setTensor(spec.sw_scratch_f32.?, comptime bufSlot(root, "sw_out"));
        },
        .hint4l => {
            const root = if (is_verify) g.graph_verify_s1_hint4l.single else g.graph_decode_s1_hint4l.single;
            comptime assertZeroParams(root);
            try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
            if (is_verify) {
                try enc.setTensorReadOnly(spec.u_exp.?, comptime bufSlot(root, "u_exp"));
                try enc.setTensorReadOnly(spec.u_off.?, comptime bufSlot(root, "u_off"));
                try enc.setTensorReadOnly(spec.u_pairs.?, comptime bufSlot(root, "u_pairs"));
                try enc.setTensorReadOnly(spec.u_meta.?, comptime bufSlot(root, "u_meta"));
            } else {
                try enc.setTensorReadOnly(spec.inds.?, comptime bufSlot(root, "inds"));
            }
            try enc.setTensorReadOnly(spec.w_q, comptime bufSlot(root, "w_q"));
            try enc.setTensorReadOnly(spec.w_ms.?, comptime bufSlot(root, "w_ms"));
            try enc.setTensorReadOnly(spec.w_s.?, comptime bufSlot(root, "w_s"));
            try enc.setTensorReadOnly(spec.w_sgu.?, comptime bufSlot(root, "w_sgu"));
            try enc.setTensorReadOnly(spec.ws_sgu.?, comptime bufSlot(root, "ws_sgu"));
            try enc.setTensor(spec.sw_scratch_f32.?, comptime bufSlot(root, "sw_out"));
        },
        .oq4e => {
            const root = if (is_verify) g.graph_verify_s1_oq4e.single else g.graph_decode_s1_oq4e.single;
            comptime assertZeroParams(root);
            try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
            if (is_verify) {
                try enc.setTensorReadOnly(spec.u_exp.?, comptime bufSlot(root, "u_exp"));
                try enc.setTensorReadOnly(spec.u_off.?, comptime bufSlot(root, "u_off"));
                try enc.setTensorReadOnly(spec.u_pairs.?, comptime bufSlot(root, "u_pairs"));
                try enc.setTensorReadOnly(spec.u_meta.?, comptime bufSlot(root, "u_meta"));
            } else {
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
        },
    }

    try enc.launchThreadgroups(ticket, geom.grid, geom.tg);
    const id_str: []const u8 = bundle.fn_name_z;
    return makeResult(id_str, geom.grid, geom.tg, pso, geom.smem);
}

/// Encode `M = 1` unified MoE Stage-1 (and MidFwht256 with internal barrier for HINT8/HINT4L).
/// Validates BOTH S1 and MidFwht contracts and compiles BOTH pipelines BEFORE launching S1.
///
/// Caller barrier contract: issue `enc.memoryBarrierBuffers()` after `encodeMoeUnifiedDecodeS1`
/// before calling `encodeMoeUnifiedDecodeS2`.
pub fn encodeMoeUnifiedDecodeS1(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: MoeUnifiedS1Spec) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts = buildS1Facts(spec);
    const cfg: MoeUnifiedS1Cfg = .{
        .pack = spec.pack,
        .is_verify = false,
        .k_dim = spec.k_dim,
        .inter = spec.inter,
        .ns = spec.ns,
        .e_dim = spec.e_dim,
    };
    const v = try op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &facts, cfg);
    const s1_fc = try buildS1FnConstants(.{
        .k_dim = v.dims.k_dim,
        .inter = v.dims.inter,
        .ns = v.dims.ns,
        .e_dim = v.dims.e_dim,
        .m_rows = 1,
    });
    const geom = s1Geometry(spec.pack, false, v.dims);
    const s1_bundle = DECODE_S1_BUNDLES[@intFromEnum(spec.pack)];

    // N4: Validate and compile MidFwht BEFORE launching S1 so any error returns with 0 GPU dispatches.
    var mid_spec: MoeUnifiedMidFwhtSpec = undefined;
    var mid_v: op_contract.Validated(Route, MoeUnifiedMidFwhtDims) = undefined;
    var mid_fc: qs.FnConstants = .none;
    var mid_pso: qs.Pipeline = undefined;
    if (spec.pack != .oq4e) {
        mid_spec = .{
            .m_rows = v.dims.m_rows,
            .inter = v.dims.inter,
            .ns = v.dims.ns,
            .sw_in = spec.sw_scratch_f32.?,
            .act_out = spec.act_out,
        };
        const mid_facts: op_contract.Facts(MoeUnifiedMidFwhtArg) = .init(.{
            .sw_in = mid_spec.sw_in.facts(),
            .act_out = mid_spec.act_out.facts(),
        });
        mid_v = try op_contract.validate(&MOE_UNIFIED_MID_FWHT_CONTRACT, .metal, &mid_facts, .{
            .m_rows = mid_spec.m_rows,
            .inter = mid_spec.inter,
            .ns = mid_spec.ns,
        });
        mid_fc = try buildMidFwhtFnConstants(.{ .inter = mid_v.dims.inter, .ns = mid_v.dims.ns });
    }

    const s1_pso = try compileAndCheckOccupancy(dev, cache, s1_bundle, &s1_fc, geom.tg_threads);
    if (spec.pack != .oq4e) {
        mid_pso = try compileAndCheckOccupancy(dev, cache, MID_FWHT256_BUNDLE, &mid_fc, g.MID_FWHT_TG);
    }

    const res = try launchS1WithPso(enc, v.ticket(), s1_pso, &s1_fc, spec, v.dims, false);
    if (spec.pack != .oq4e) {
        enc.memoryBarrierBuffers();
        _ = try launchMidFwhtWithPso(enc, mid_v.ticket(), mid_pso, &mid_fc, mid_spec, mid_v.dims);
    }
    return res;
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
            if (wf.dtype != .int8) return error.InvalidDType;
            if (!op_contract.isByteOffsetAligned(wf, 16)) return error.InvalidShape;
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
            if (wf.dtype != .uint8) return error.InvalidDType;
            if (!op_contract.isByteOffsetAligned(wf, 8)) return error.InvalidShape;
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
            if (wf.dtype != .uint32) return error.InvalidDType;
            if (!op_contract.isByteOffsetAligned(wf, 8)) return error.InvalidShape;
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
    fusion_gen.nax_int8_moe_unified_verify_s2_hint8_m2_4_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_verify_s2_hint8_m5_8_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_verify_s2_hint4l_m2_4_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_verify_s2_hint4l_m5_8_bf16_metal_fn,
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

fn s2Geometry(pack: Pack, is_verify: bool, dims: MoeUnifiedS2Dims) struct {
    grid: [3]u32,
    tg: [3]u32,
    tg_threads: u32,
    smem: u32,
} {
    const tg_threads: u32 = switch (pack) {
        .hint8 => g.S2_HINT8_DECODE_TG,
        .hint4l => if (is_verify) g.S2_HINT4L_VERIFY_TG else g.S2_HINT4L_DECODE_TG,
        .oq4e => g.S2_OQ4E_TG,
    };
    const cols_per_tg: u32 = switch (pack) {
        .hint8 => g.S2_HINT8_COLS_PER_TG,
        .hint4l => if (is_verify) g.S2_HINT4L_VERIFY_COLS_PER_TG else g.S2_HINT4L_DECODE_COLS_PER_TG,
        .oq4e => g.S2_OQ4E_COLS_PER_TG,
    };
    const verify_hint_smem: u32 = if (verifyS2UseP24(dims.m_rows)) g.SMEM_VERIFY_S2_HINT_M2_4 else g.SMEM_VERIFY_S2_HINT_M5_8;
    const smem: u32 = switch (pack) {
        .hint8 => if (is_verify) verify_hint_smem else g.SMEM_DECODE_S2_HINT8,
        .hint4l => if (is_verify) verify_hint_smem else g.SMEM_DECODE_S2_HINT4L,
        .oq4e => if (is_verify) g.SMEM_VERIFY_S2_OQ4E else g.SMEM_DECODE_S2_OQ4E,
    };
    return .{
        .grid = .{ ceilDiv(dims.h_dim, cols_per_tg), 1, 1 },
        .tg = .{ 32, tg_threads / 32, 1 },
        .tg_threads = tg_threads,
        .smem = smem,
    };
}

fn launchS2WithPso(
    enc: *qs.Encoder,
    ticket: op_contract.DispatchTicket,
    pso: qs.Pipeline,
    fc: *const qs.FnConstants,
    spec: MoeUnifiedS2Spec,
    dims: MoeUnifiedS2Dims,
    comptime is_verify: bool,
) DispatchError!DispatchResult {
    const geom = s2Geometry(spec.pack, is_verify, dims);
    const bundle = if (is_verify) verifyS2BundleForM(spec.pack, dims.m_rows) else DECODE_S2_BUNDLES[@intFromEnum(spec.pack)];
    try fc_pipeline.bindChecked(enc, ticket, bundle, pso, fc, geom.tg_threads);

    switch (spec.pack) {
        .hint8 => {
            const root = if (is_verify) g.graph_verify_s2_hint8_m2_4.single else g.graph_decode_s2_hint8.single;
            comptime {
                assertZeroParams(root);
                if (is_verify) {
                    assertZeroParams(g.graph_verify_s2_hint8_m5_8.single);
                    if (bufSlot(g.graph_verify_s2_hint8_m2_4.single, "out") != bufSlot(g.graph_verify_s2_hint8_m5_8.single, "out"))
                        @compileError("verify s2 hint8 m2_4 and m5_8 buffer slots diverged");
                }
            }
            try enc.setTensorReadOnly(spec.act_in, comptime bufSlot(root, "act_in"));
            try enc.setTensorReadOnly(spec.inds.?, comptime bufSlot(root, "inds"));
            try enc.setTensorReadOnly(spec.scores, comptime bufSlot(root, "scores"));
            try enc.setTensorReadOnly(spec.gate, comptime bufSlot(root, "gate"));
            try enc.setTensorReadOnly(spec.w_q, comptime bufSlot(root, "w_q"));
            try enc.setTensorReadOnly(spec.w_s.?, comptime bufSlot(root, "w_s"));
            try enc.setTensorReadOnly(spec.w_sdn.?, comptime bufSlot(root, "w_sdn"));
            try enc.setTensorReadOnly(spec.ws_sdn.?, comptime bufSlot(root, "ws_sdn"));
            try enc.setTensor(spec.out, comptime bufSlot(root, "out"));
        },
        .hint4l => {
            const root = if (is_verify) g.graph_verify_s2_hint4l_m2_4.single else g.graph_decode_s2_hint4l.single;
            comptime {
                assertZeroParams(root);
                if (is_verify) {
                    assertZeroParams(g.graph_verify_s2_hint4l_m5_8.single);
                    if (bufSlot(g.graph_verify_s2_hint4l_m2_4.single, "out") != bufSlot(g.graph_verify_s2_hint4l_m5_8.single, "out"))
                        @compileError("verify s2 hint4l m2_4 and m5_8 buffer slots diverged");
                }
            }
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
        },
        .oq4e => {
            const root = if (is_verify) g.graph_verify_s2_oq4e.single else g.graph_decode_s2_oq4e.single;
            comptime assertZeroParams(root);
            try enc.setTensorReadOnly(spec.act_in, comptime bufSlot(root, "act_in"));
            if (is_verify) {
                try enc.setTensorReadOnly(spec.u_exp.?, comptime bufSlot(root, "u_exp"));
                try enc.setTensorReadOnly(spec.u_off.?, comptime bufSlot(root, "u_off"));
                try enc.setTensorReadOnly(spec.u_pairs.?, comptime bufSlot(root, "u_pairs"));
                try enc.setTensorReadOnly(spec.u_meta.?, comptime bufSlot(root, "u_meta"));
            } else {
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
        },
    }

    try enc.launchThreadgroups(ticket, geom.grid, geom.tg);
    const id_str: []const u8 = bundle.fn_name_z;
    return makeResult(id_str, geom.grid, geom.tg, pso, geom.smem);
}

/// Encode `M = 1` unified MoE Stage-2 (fused Routed+Shared Down + Weighted Sum + Sigmoid Gate).
/// Caller barrier contract: issue `enc.memoryBarrierBuffers()` after `encodeMoeUnifiedDecodeS1`
/// before calling `encodeMoeUnifiedDecodeS2`.
pub fn encodeMoeUnifiedDecodeS2(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: MoeUnifiedS2Spec) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts = buildS2Facts(spec);
    const cfg: MoeUnifiedS2Cfg = .{
        .pack = spec.pack,
        .is_verify = false,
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
        .m_rows = 1,
    });
    const geom = s2Geometry(spec.pack, false, v.dims);
    const bundle = DECODE_S2_BUNDLES[@intFromEnum(spec.pack)];
    const pso = try compileAndCheckOccupancy(dev, cache, bundle, &fc, geom.tg_threads);
    return launchS2WithPso(enc, v.ticket(), pso, &fc, spec, v.dims, false);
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

fn launchRoutePackWithPso(
    enc: *qs.Encoder,
    ticket: op_contract.DispatchTicket,
    pso: qs.Pipeline,
    spec: MoeVerifyRoutePackSpec,
    dims: MoeVerifyRoutePackDims,
) DispatchError!DispatchResult {
    try fc_pipeline.bindChecked(
        enc,
        ticket,
        VERIFY_ROUTE_PACK_BUNDLE,
        pso,
        &qs.FnConstants.none,
        g.VERIFY_ROUTE_PACK_TG,
    );
    const root = g.graph_verify_route_pack.single;
    const vp: g.MoeUnifiedVerifyParams = .{ .m_rows = dims.m_rows };
    try enc.setTensorReadOnly(spec.inds, comptime bufSlot(root, "inds"));
    try enc.setTensor(spec.u_exp, comptime bufSlot(root, "u_exp"));
    try enc.setTensor(spec.u_off, comptime bufSlot(root, "u_off"));
    try enc.setTensor(spec.u_pairs, comptime bufSlot(root, "u_pairs"));
    try enc.setTensor(spec.u_meta, comptime bufSlot(root, "u_meta"));
    try enc.setValue(g.MoeUnifiedVerifyParams, &vp, comptime paramsSlot(root));

    const grid: [3]u32 = .{ 1, 1, 1 };
    const tg: [3]u32 = .{ 32, g.VERIFY_ROUTE_PACK_TG / 32, 1 };
    try enc.launchThreadgroups(ticket, grid, tg);
    return makeResult(VERIFY_ROUTE_PACK_BUNDLE.fn_name_z, grid, tg, pso, g.SMEM_VERIFY_ROUTE_PACK);
}

// =============================================================================
// 4. Single-Owner Unified Verify Dispatch (`M = 2..16` via `<= 8`-row slices)
// =============================================================================

pub const MoeUnifiedVerifySpec = struct {
    pack: Pack,
    /// Number of verify tokens (`2..16`; `> 8` is split into two `2..8` slices reusing 8-row scratch).
    m_rows: u32,
    k_dim: u32,
    h_dim: u32,
    inter: u32,
    ns: u32,
    e_dim: u32,
    /// `[>= M, K]` bf16 (pre-rotated for HINT8/HINT4L; plain bf16 for oQ4e).
    x_in: qs.Tensor,
    /// `[>= M * 8]` u32 flat top-8 routed expert indices.
    inds: qs.Tensor,
    /// `[>= M * 8]` bf16 routing scores.
    scores: qs.Tensor,
    /// `[>= M]` bf16 shared-expert sigmoid gate logits:
    /// - HINT8 / HINT4L: input precomputed gate logits
    /// - oQ4e          : output of folded S1 `shared_expert_gate` and input to S2
    gate: qs.Tensor,
    /// Verify route-pack scratch (`u_exp[>=64]`, `u_off[>=65]`, `u_pairs[>=64]`, `u_meta[>=4]` u32).
    /// Reused across slices when `m_rows > 8`.
    u_exp: qs.Tensor,
    u_off: qs.Tensor,
    u_pairs: qs.Tensor,
    u_meta: qs.Tensor,
    /// Stage-1 routed gate+up weights:
    /// - HINT8 : `[E, 2*INTER, K]` i8
    /// - HINT4L: `[E, 2*INTER, K/2]` u8
    /// - oQ4e  : `[E, 2*INTER, K/8]` u32
    w_gu_q: qs.Tensor,
    /// HINT4L only: `[E, 2*INTER, K/256]` u64 micro-scales.
    w_gu_ms: ?qs.Tensor = null,
    /// HINT8 (`[E, K/256, 2*INTER]` f32) / HINT4L (`[E, 2*INTER, K/256]` f32).
    w_gu_s: ?qs.Tensor = null,
    /// oQ4e only: `[E, 2*INTER, K/64]` bf16 scales & biases.
    w_gu_scales: ?qs.Tensor = null,
    w_gu_biases: ?qs.Tensor = null,
    /// HINT8 / HINT4L shared gate+up: `[2*NS, K]` i8 + `[K/256, 2*NS]` f32.
    w_sgu: ?qs.Tensor = null,
    ws_sgu: ?qs.Tensor = null,
    /// oQ4e shared gate (`sg_*`), up (`su_*`), and folded `shared_expert_gate` (`g_*` Q8-G64).
    sg_w_q: ?qs.Tensor = null,
    sg_w_scales: ?qs.Tensor = null,
    sg_w_biases: ?qs.Tensor = null,
    su_w_q: ?qs.Tensor = null,
    su_w_scales: ?qs.Tensor = null,
    su_w_biases: ?qs.Tensor = null,
    g_w_q: ?qs.Tensor = null,
    g_w_scales: ?qs.Tensor = null,
    g_w_biases: ?qs.Tensor = null,
    /// Stage-2 routed down weights:
    /// - HINT8 : `[E, H, INTER]` i8
    /// - HINT4L: `[E, H, INTER/2]` u8
    /// - oQ4e  : `[E, H, INTER/8]` u32
    w_dn_q: qs.Tensor,
    /// HINT4L only: `[E, H, INTER/256]` u64 micro-scales.
    w_dn_ms: ?qs.Tensor = null,
    /// HINT8 (`[E, INTER/256, H]` f32) / HINT4L (`[E, H, INTER/256]` f32).
    w_dn_s: ?qs.Tensor = null,
    /// oQ4e only: `[E, H, INTER/64]` bf16 scales & biases.
    w_dn_scales: ?qs.Tensor = null,
    w_dn_biases: ?qs.Tensor = null,
    /// HINT8 / HINT4L shared down: `[H, NS]` i8 + `[NS/256, H]` f32.
    w_sdn: ?qs.Tensor = null,
    ws_sdn: ?qs.Tensor = null,
    /// oQ4e shared down: `[H, NS/4]` u32 + `[H, NS/128]` bf16.
    sd_w_q: ?qs.Tensor = null,
    sd_w_scales: ?qs.Tensor = null,
    sd_w_biases: ?qs.Tensor = null,
    /// HINT8 / HINT4L only: SLC-resident f32 intermediate SwiGLU scratch sized for at least one
    /// slice (`min(M, 8) * (8 * INTER + NS)` f32, 16-byte aligned). Reused across slices when `M > 8`.
    sw_scratch_f32: ?qs.Tensor = null,
    /// Intermediate S1->S2 activation scratch sized for at least one slice
    /// (`min(M, 8) * (8 * INTER + NS)` bf16, 16-byte aligned). Reused across slices when `M > 8`.
    act_scratch: qs.Tensor,
    /// Output `[>= M, H]` bf16.
    out: qs.Tensor,
};

fn sliceTensorDim0Checked(t: qs.Tensor, expected_ndim: u8, start: u32, count: u32) op_contract.Error!qs.Tensor {
    if (t.ndim != expected_ndim) return error.InvalidShape;
    if (!t.isRowContiguous()) return error.InvalidShape;
    const dim0 = try op_contract.checkedPosDimU32(t.shape[0]);
    if (start > dim0 or count > dim0 - start) return error.InvalidShape;
    return t.sliceDim0(start, count) catch return error.InvalidShape;
}

/// Single-owner verify entry point (`M = 2..16`, `> 8` split into two `2..8` slices reusing 8-row scratch).
///
/// Fail-closed guarantees (B3 + N4):
///   1. Validates ALL contracts (`RoutePack`, `S1`, `MidFwht` if HINT8/HINT4L, `S2`) across ALL slices
///      using ONE `m_rows` BEFORE compiling or launching anything.
///   2. Compiles and occupancy-checks ALL required pipelines (including both P56 and P24 when `M`
///      splits across `<= 4` and `> 4` slices) BEFORE launching ANY GPU dispatch.
///   3. Owns ALL internal `memoryBarrierBuffers()` calls (`RoutePack -> barrier -> S1 ->
///      (barrier -> MidFwht) -> barrier -> S2`, plus inter-slice barrier when `m_rows > 8`).
pub fn encodeMoeUnifiedVerify(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: MoeUnifiedVerifySpec,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const plan = try planVerifySlices(spec.m_rows);
    const n_slices: usize = plan.count;

    const SlicePrep = struct {
        rp_spec: MoeVerifyRoutePackSpec,
        rp_v: op_contract.Validated(Route, MoeVerifyRoutePackDims),
        s1_spec: MoeUnifiedS1Spec,
        s1_v: op_contract.Validated(Route, MoeUnifiedS1Dims),
        s1_fc: qs.FnConstants,
        s1_pso: qs.Pipeline,
        mid_spec: MoeUnifiedMidFwhtSpec,
        mid_v: op_contract.Validated(Route, MoeUnifiedMidFwhtDims),
        s2_spec: MoeUnifiedS2Spec,
        s2_v: op_contract.Validated(Route, MoeUnifiedS2Dims),
        s2_fc: qs.FnConstants,
        s2_pso: qs.Pipeline,
    };

    var slices: [2]SlicePrep = undefined;

    // Phase 1: Build and validate ALL contracts for ALL slices BEFORE compiling or encoding anything.
    for (0..n_slices) |si| {
        const m0 = plan.offsets[si];
        const slice_m = plan.lengths[si];
        const x_slice = try sliceTensorDim0Checked(spec.x_in, 2, m0, slice_m);
        const inds_slice = try sliceTensorDim0Checked(spec.inds, 1, m0 * TOPK, slice_m * TOPK);
        const scores_slice = try sliceTensorDim0Checked(spec.scores, 1, m0 * TOPK, slice_m * TOPK);
        const gate_slice = try sliceTensorDim0Checked(spec.gate, 1, m0, slice_m);
        const out_slice = try sliceTensorDim0Checked(spec.out, 2, m0, slice_m);

        const rp_spec: MoeVerifyRoutePackSpec = .{
            .m_rows = slice_m,
            .inds = inds_slice,
            .u_exp = spec.u_exp,
            .u_off = spec.u_off,
            .u_pairs = spec.u_pairs,
            .u_meta = spec.u_meta,
        };
        const rp_facts: op_contract.Facts(MoeVerifyRoutePackArg) = .init(.{
            .inds = rp_spec.inds.facts(),
            .u_exp = rp_spec.u_exp.facts(),
            .u_off = rp_spec.u_off.facts(),
            .u_pairs = rp_spec.u_pairs.facts(),
            .u_meta = rp_spec.u_meta.facts(),
        });
        const rp_v = try op_contract.validate(&MOE_VERIFY_ROUTE_PACK_CONTRACT, .metal, &rp_facts, slice_m);

        const s1_spec: MoeUnifiedS1Spec = .{
            .pack = spec.pack,
            .k_dim = spec.k_dim,
            .inter = spec.inter,
            .ns = spec.ns,
            .e_dim = spec.e_dim,
            .x_in = x_slice,
            .u_exp = spec.u_exp,
            .u_off = spec.u_off,
            .u_pairs = spec.u_pairs,
            .u_meta = spec.u_meta,
            .w_q = spec.w_gu_q,
            .w_ms = spec.w_gu_ms,
            .w_s = spec.w_gu_s,
            .w_scales = spec.w_gu_scales,
            .w_biases = spec.w_gu_biases,
            .w_sgu = spec.w_sgu,
            .ws_sgu = spec.ws_sgu,
            .sg_w_q = spec.sg_w_q,
            .sg_w_scales = spec.sg_w_scales,
            .sg_w_biases = spec.sg_w_biases,
            .su_w_q = spec.su_w_q,
            .su_w_scales = spec.su_w_scales,
            .su_w_biases = spec.su_w_biases,
            .g_w_q = spec.g_w_q,
            .g_w_scales = spec.g_w_scales,
            .g_w_biases = spec.g_w_biases,
            .gate_out = if (spec.pack == .oq4e) gate_slice else null,
            .sw_scratch_f32 = spec.sw_scratch_f32,
            .act_out = spec.act_scratch,
        };
        const s1_facts = buildS1Facts(s1_spec);
        const s1_v = try op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &s1_facts, .{
            .pack = spec.pack,
            .is_verify = true,
            .k_dim = spec.k_dim,
            .inter = spec.inter,
            .ns = spec.ns,
            .e_dim = spec.e_dim,
        });

        var mid_spec: MoeUnifiedMidFwhtSpec = undefined;
        var mid_v: op_contract.Validated(Route, MoeUnifiedMidFwhtDims) = undefined;
        if (spec.pack != .oq4e) {
            mid_spec = .{
                .m_rows = slice_m,
                .inter = spec.inter,
                .ns = spec.ns,
                .sw_in = spec.sw_scratch_f32.?,
                .act_out = spec.act_scratch,
            };
            const mid_facts: op_contract.Facts(MoeUnifiedMidFwhtArg) = .init(.{
                .sw_in = mid_spec.sw_in.facts(),
                .act_out = mid_spec.act_out.facts(),
            });
            mid_v = try op_contract.validate(&MOE_UNIFIED_MID_FWHT_CONTRACT, .metal, &mid_facts, .{
                .m_rows = slice_m,
                .inter = spec.inter,
                .ns = spec.ns,
            });
        }

        const s2_spec: MoeUnifiedS2Spec = .{
            .pack = spec.pack,
            .h_dim = spec.h_dim,
            .inter = spec.inter,
            .ns = spec.ns,
            .e_dim = spec.e_dim,
            .act_in = spec.act_scratch,
            .inds = if (spec.pack == .oq4e) null else inds_slice,
            .u_exp = if (spec.pack == .oq4e) spec.u_exp else null,
            .u_off = if (spec.pack == .oq4e) spec.u_off else null,
            .u_pairs = if (spec.pack == .oq4e) spec.u_pairs else null,
            .u_meta = if (spec.pack == .oq4e) spec.u_meta else null,
            .scores = scores_slice,
            .gate = gate_slice,
            .w_q = spec.w_dn_q,
            .w_ms = spec.w_dn_ms,
            .w_s = spec.w_dn_s,
            .w_scales = spec.w_dn_scales,
            .w_biases = spec.w_dn_biases,
            .w_sdn = spec.w_sdn,
            .ws_sdn = spec.ws_sdn,
            .sd_w_q = spec.sd_w_q,
            .sd_w_scales = spec.sd_w_scales,
            .sd_w_biases = spec.sd_w_biases,
            .out = out_slice,
        };
        const s2_facts = buildS2Facts(s2_spec);
        const s2_v = try op_contract.validate(&MOE_UNIFIED_S2_CONTRACT, .metal, &s2_facts, .{
            .pack = spec.pack,
            .is_verify = true,
            .h_dim = spec.h_dim,
            .inter = spec.inter,
            .ns = spec.ns,
            .e_dim = spec.e_dim,
        });

        slices[si] = .{
            .rp_spec = rp_spec,
            .rp_v = rp_v,
            .s1_spec = s1_spec,
            .s1_v = s1_v,
            .s1_fc = try buildS1FnConstants(.{
                .k_dim = s1_v.dims.k_dim,
                .inter = s1_v.dims.inter,
                .ns = s1_v.dims.ns,
                .e_dim = s1_v.dims.e_dim,
                .m_rows = slice_m,
            }),
            .s1_pso = undefined,
            .mid_spec = mid_spec,
            .mid_v = mid_v,
            .s2_spec = s2_spec,
            .s2_v = s2_v,
            .s2_fc = try buildS2FnConstants(.{
                .h_dim = s2_v.dims.h_dim,
                .inter = s2_v.dims.inter,
                .ns = s2_v.dims.ns,
                .e_dim = s2_v.dims.e_dim,
                .m_rows = slice_m,
            }),
            .s2_pso = undefined,
        };
    }

    // Phase 2: Compile & occupancy-check ALL required pipelines BEFORE launching ANY dispatch.
    const rp_pso = try compileAndCheckOccupancy(dev, cache, VERIFY_ROUTE_PACK_BUNDLE, &qs.FnConstants.none, g.VERIFY_ROUTE_PACK_TG);
    var mid_fc: qs.FnConstants = .none;
    var mid_pso: qs.Pipeline = undefined;
    if (spec.pack != .oq4e) {
        mid_fc = try buildMidFwhtFnConstants(.{ .inter = spec.inter, .ns = spec.ns });
        mid_pso = try compileAndCheckOccupancy(dev, cache, MID_FWHT256_BUNDLE, &mid_fc, g.MID_FWHT_TG);
    }
    for (0..n_slices) |si| {
        const s1_geom = s1Geometry(spec.pack, true, slices[si].s1_v.dims);
        slices[si].s1_pso = try compileAndCheckOccupancy(
            dev,
            cache,
            VERIFY_S1_BUNDLES[@intFromEnum(spec.pack)],
            &slices[si].s1_fc,
            s1_geom.tg_threads,
        );
        const s2_geom = s2Geometry(spec.pack, true, slices[si].s2_v.dims);
        slices[si].s2_pso = try compileAndCheckOccupancy(
            dev,
            cache,
            verifyS2BundleForM(spec.pack, slices[si].s2_v.dims.m_rows),
            &slices[si].s2_fc,
            s2_geom.tg_threads,
        );
    }

    // Phase 3: Encode slices with internal barriers (RoutePack -> S1 -> [MidFwht] -> S2).
    var last_res: DispatchResult = undefined;
    for (0..n_slices) |si| {
        if (si > 0) enc.memoryBarrierBuffers();
        _ = try launchRoutePackWithPso(enc, slices[si].rp_v.ticket(), rp_pso, slices[si].rp_spec, slices[si].rp_v.dims);
        enc.memoryBarrierBuffers();
        _ = try launchS1WithPso(enc, slices[si].s1_v.ticket(), slices[si].s1_pso, &slices[si].s1_fc, slices[si].s1_spec, slices[si].s1_v.dims, true);
        if (spec.pack != .oq4e) {
            enc.memoryBarrierBuffers();
            _ = try launchMidFwhtWithPso(enc, slices[si].mid_v.ticket(), mid_pso, &mid_fc, slices[si].mid_spec, slices[si].mid_v.dims);
        }
        enc.memoryBarrierBuffers();
        last_res = try launchS2WithPso(enc, slices[si].s2_v.ticket(), slices[si].s2_pso, &slices[si].s2_fc, slices[si].s2_spec, slices[si].s2_v.dims, true);
    }
    return last_res;
}

// =============================================================================
// Host Unit & Fail-Closed Negative Contract Tests
// =============================================================================

test "nax_int8/moe_unified: comptime ABI slots across all 16 graphs and Slice 1 Rule 1 hooks" {
    comptime {
        assertZeroParams(g.graph_decode_s1_hint8.single);
        assertZeroParams(g.graph_decode_s1_hint4l.single);
        assertZeroParams(g.graph_decode_s1_oq4e.single);
        assertZeroParams(g.graph_decode_s2_hint8.single);
        assertZeroParams(g.graph_decode_s2_hint4l.single);
        assertZeroParams(g.graph_decode_s2_oq4e.single);
        assertZeroParams(g.graph_verify_s1_hint8.single);
        assertZeroParams(g.graph_verify_s1_hint4l.single);
        assertZeroParams(g.graph_verify_s1_oq4e.single);
        assertZeroParams(g.graph_verify_s2_hint8_m2_4.single);
        assertZeroParams(g.graph_verify_s2_hint8_m5_8.single);
        assertZeroParams(g.graph_verify_s2_hint4l_m2_4.single);
        assertZeroParams(g.graph_verify_s2_hint4l_m5_8.single);
        assertZeroParams(g.graph_verify_s2_oq4e.single);
        if (@sizeOf(g.MoeUnifiedVerifyParams) != 4) @compileError("MoeUnifiedVerifyParams must be 4 bytes");
        if (VERIFY_MAX_M != decoder_hooks.MAX_DECODE_VERIFY_M) @compileError("VERIFY_MAX_M must match Slice 1");
    }
    try std.testing.expectEqual(@as(u32, 0), comptime bufSlot(g.graph_verify_route_pack.single, "inds"));
    try std.testing.expectEqual(@as(u32, 5), comptime paramsSlot(g.graph_verify_route_pack.single));
    try std.testing.expectEqual(@as(u32, 0), comptime bufSlot(g.graph_mid_fwht256.single, "sw_in"));
    try std.testing.expectEqual(@as(u32, 1), comptime bufSlot(g.graph_mid_fwht256.single, "act_out"));
    try std.testing.expectEqual(@as(u32, 2), comptime paramsSlot(g.graph_mid_fwht256.single));
}

test "nax_int8/moe_unified: verify slice planner (M=2..16), P24/P56 split, and N6 prewarm list" {
    try std.testing.expectError(error.InvalidShape, planVerifySlices(0));
    try std.testing.expectError(error.InvalidShape, planVerifySlices(1));
    try std.testing.expectError(error.InvalidShape, planVerifySlices(17));
    try std.testing.expectError(error.InvalidShape, planVerifySlices(32));

    var m: u32 = 2;
    while (m <= 16) : (m += 1) {
        const plan = try planVerifySlices(m);
        if (m <= 8) {
            try std.testing.expectEqual(@as(u8, 1), plan.count);
            try std.testing.expectEqual(@as(u32, 0), plan.offsets[0]);
            try std.testing.expectEqual(m, plan.lengths[0]);
        } else {
            try std.testing.expectEqual(@as(u8, 2), plan.count);
            try std.testing.expectEqual(@as(u32, 0), plan.offsets[0]);
            try std.testing.expectEqual(plan.lengths[0], plan.offsets[1]);
            try std.testing.expect(plan.lengths[0] >= 2 and plan.lengths[0] <= 8);
            try std.testing.expect(plan.lengths[1] >= 2 and plan.lengths[1] <= 8);
            try std.testing.expectEqual(m, plan.lengths[0] + plan.lengths[1]);
        }
    }
    const p9 = try planVerifySlices(9);
    try std.testing.expectEqual(@as(u32, 5), p9.lengths[0]);
    try std.testing.expectEqual(@as(u32, 4), p9.lengths[1]);
    const p12 = try planVerifySlices(12);
    try std.testing.expectEqual(@as(u32, 8), p12.lengths[0]);
    try std.testing.expectEqual(@as(u32, 4), p12.lengths[1]);
    try std.testing.expect(!verifyS2UseP24(p12.lengths[0]));
    try std.testing.expect(verifyS2UseP24(p12.lengths[1]));
    const p16 = try planVerifySlices(16);
    try std.testing.expectEqual(@as(u32, 8), p16.lengths[0]);
    try std.testing.expectEqual(@as(u32, 8), p16.lengths[1]);

    // N6 prewarm list completeness: 1 route_pack + 1 mid_fwht256 + 3 * (2 decode + 7 ver S1 + 7 ver S2) = 50.
    try std.testing.expectEqual(@as(usize, 50), MOE_UNIFIED_PREWARM_LIST.len);
    var rp_cnt: usize = 0;
    var mid_cnt: usize = 0;
    var pack_cnt = [3]usize{ 0, 0, 0 };
    for (MOE_UNIFIED_PREWARM_LIST) |e| {
        if (e.pack) |pk| {
            pack_cnt[@intFromEnum(pk)] += 1;
        } else if (e.stage == .route_pack) {
            rp_cnt += 1;
        } else if (e.stage == .mid_fwht256) {
            mid_cnt += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 1), rp_cnt);
    try std.testing.expectEqual(@as(usize, 1), mid_cnt);
    for (pack_cnt) |pc| try std.testing.expectEqual(@as(usize, 16), pc);
}

test "nax_int8/moe_unified: TG-count guard (unified_tgs >= main_tgs), SMEM < 16 KiB, zero-param S1/S2" {
    // Served Qwen4 MoE dimensions (`H = K = 2048, INTER = NS = 512`).
    const h_dim: u32 = 2048;
    const inter: u32 = 512;
    const ns: u32 = 512;
    const max_n: u32 = @max(inter, ns);

    // 1. SMEM < 16 KiB across ALL 16 unified MoE graphs.
    for (g.GRAPHS) |entry| {
        const smem = entry.graph.single.map.smem_bytes;
        try std.testing.expect(smem < 16384);
    }
    try std.testing.expectEqual(@as(u32, 7424), g.SMEM_VERIFY_S2_HINT_M2_4);
    try std.testing.expectEqual(@as(u32, 15616), g.SMEM_VERIFY_S2_HINT_M5_8);

    // 2. Stage-1 & Stage-2 TG counts across M = 1..8 (`unified_tgs >= main_tgs`).
    for ([_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 }) |m| {
        const is_verify = (m >= VERIFY_MIN_M);

        // HINT4L S1: main DecodeS1 = 256 * 9 = 2,304 (M=1); main GroupedS1 = 256 * (M*8) (M=2..8).
        const h4_s1_tgs = ceilDiv(max_n, g.S1_HINT4L_N_TILE) * (if (is_verify) (m * TOPK + 1) else (TOPK + 1));
        const main_h4_s1_tgs: u32 = if (!is_verify) 256 * 9 else 256 * (m * TOPK);
        try std.testing.expect(h4_s1_tgs >= main_h4_s1_tgs);

        // HINT4L S2: main DecodeS2 = 256 TGs (TG=256), main DecodeS2 exact grouped = 512 TGs (TG=128).
        // Unified Verify S2 HINT4L uses TG=64, 2 cols/TG -> 1,024 TGs (4x main DecodeS2, 2x main GroupedS2!).
        const h4_s2_cols = if (is_verify) g.S2_HINT4L_VERIFY_COLS_PER_TG else g.S2_HINT4L_DECODE_COLS_PER_TG;
        const h4_s2_tgs = ceilDiv(h_dim, h4_s2_cols);
        const main_h4_s2_tgs: u32 = if (!is_verify) 256 else 512;
        try std.testing.expect(h4_s2_tgs >= main_h4_s2_tgs);
        if (is_verify) try std.testing.expectEqual(@as(u32, 1024), h4_s2_tgs);

        // HINT8 S1 & S2: S1 >= 576 (M=1) / 64*(M*8+1) (verify); S2 = 256 TGs (>= main 256).
        const h8_s1_tgs = ceilDiv(max_n, g.S1_HINT8_N_TILE) * (if (is_verify) (m * TOPK + 1) else (TOPK + 1));
        try std.testing.expect(h8_s1_tgs >= 576);
        const h8_s2_tgs = ceilDiv(h_dim, g.S2_HINT8_COLS_PER_TG);
        try std.testing.expect(h8_s2_tgs >= 256);

        // oQ4e S1 & S2: S1 >= 129*9; S2 = 1,024 TGs (>= main 1,024).
        const oq_s1_tgs = (ceilDiv(max_n, g.S1_OQ4E_N_TILE) + 1) * (if (is_verify) (m * TOPK + 1) else (TOPK + 1));
        try std.testing.expect(oq_s1_tgs >= 129 * 9);
        const oq_s2_tgs = ceilDiv(h_dim, g.S2_OQ4E_COLS_PER_TG);
        try std.testing.expect(oq_s2_tgs >= 1024);

        // Verify S2 bundle routing: m2_4 for M=2..4, m5_8 for M=5..8.
        if (is_verify) {
            const b_h4 = verifyS2BundleForM(.hint4l, m);
            if (m <= 4) {
                try std.testing.expectEqualStrings(
                    fusion_gen.nax_int8_moe_unified_verify_s2_hint4l_m2_4_bf16_metal_fn,
                    b_h4.fn_name_z,
                );
            } else {
                try std.testing.expectEqualStrings(
                    fusion_gen.nax_int8_moe_unified_verify_s2_hint4l_m5_8_bf16_metal_fn,
                    b_h4.fn_name_z,
                );
            }
            const fc_s1 = try buildS1FnConstants(.{ .k_dim = 2048, .inter = inter, .ns = ns, .e_dim = 256, .m_rows = m });
            const fc_s2 = try buildS2FnConstants(.{ .h_dim = h_dim, .inter = inter, .ns = ns, .e_dim = 256, .m_rows = m });
            try std.testing.expectEqual(@as(usize, 5), fc_s1.len);
            try std.testing.expectEqual(@as(usize, 5), fc_s2.len);
        } else {
            const fc_s1 = try buildS1FnConstants(.{ .k_dim = 2048, .inter = inter, .ns = ns, .e_dim = 256 });
            const fc_s2 = try buildS2FnConstants(.{ .h_dim = h_dim, .inter = inter, .ns = ns, .e_dim = 256 });
            try std.testing.expectEqual(@as(usize, 4), fc_s1.len);
            try std.testing.expectEqual(@as(usize, 4), fc_s2.len);
        }
    }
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

        // N7: Alignment failure on `w_q` MUST return `error.InvalidShape` (not `error.InvalidDType`).
        var f_h4_unaligned = f_h4_ok;
        var wq_bad = mk(&.{ 256, 2048, 256 }, .uint8, 5);
        wq_bad.byte_offset = 4;
        f_h4_unaligned.set(.w_q, wq_bad);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S2_CONTRACT, .metal, &f_h4_unaligned, .{
            .pack = .hint4l,
            .is_verify = true,
            .h_dim = 2048,
            .inter = 512,
            .ns = 512,
            .e_dim = 256,
        }));
    }

    // 4. N3: HINT4L S1 MUST refuse `k_dim % 1024 != 0` (`k_dim = 512`) in BOTH decode and verify,
    //    and N7: unaligned `w_q` MUST return `error.InvalidShape` (not `error.InvalidDType`).
    {
        const f_h4_k512_dec: op_contract.Facts(MoeUnifiedS1Arg) = .init(.{
            .x_in = mk(&.{ 1, 512 }, .bfloat16, 1),
            .inds = mk(&.{8}, .uint32, 2),
            .u_exp = null,
            .u_off = null,
            .u_pairs = null,
            .u_meta = null,
            .w_q = mk(&.{ 32, 1024, 256 }, .uint8, 3),
            .w_ms = mk(&.{ 32, 1024, 2 }, .uint64, 4),
            .w_s = mk(&.{ 32, 1024, 2 }, .float32, 5),
            .w_scales = null,
            .w_biases = null,
            .w_sgu = mk(&.{ 1024, 512 }, .int8, 6),
            .ws_sgu = mk(&.{ 2, 1024 }, .float32, 7),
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
            .act_out = mk(&.{ 9, 512 }, .bfloat16, 9),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &f_h4_k512_dec, .{
            .pack = .hint4l,
            .is_verify = false,
            .k_dim = 512,
            .inter = 512,
            .ns = 512,
            .e_dim = 32,
        }));

        const f_h4_k512_ver: op_contract.Facts(MoeUnifiedS1Arg) = .init(.{
            .x_in = mk(&.{ 4, 512 }, .bfloat16, 1),
            .inds = null,
            .u_exp = mk(&.{64}, .uint32, 2),
            .u_off = mk(&.{65}, .uint32, 10),
            .u_pairs = mk(&.{64}, .uint32, 11),
            .u_meta = mk(&.{4}, .uint32, 12),
            .w_q = mk(&.{ 32, 1024, 256 }, .uint8, 3),
            .w_ms = mk(&.{ 32, 1024, 2 }, .uint64, 4),
            .w_s = mk(&.{ 32, 1024, 2 }, .float32, 5),
            .w_scales = null,
            .w_biases = null,
            .w_sgu = mk(&.{ 1024, 512 }, .int8, 6),
            .ws_sgu = mk(&.{ 2, 1024 }, .float32, 7),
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
            .sw_scratch_f32 = mk(&.{ 4 * 9, 512 }, .float32, 8),
            .act_out = mk(&.{ 4 * 9, 512 }, .bfloat16, 9),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &f_h4_k512_ver, .{
            .pack = .hint4l,
            .is_verify = true,
            .k_dim = 512,
            .inter = 512,
            .ns = 512,
            .e_dim = 32,
        }));

        // N7: S1 unaligned `w_q` returns `error.InvalidShape` (not `error.InvalidDType`).
        var wq_h8_bad = mk(&.{ 32, 1024, 2048 }, .int8, 3);
        wq_h8_bad.byte_offset = 8;
        const f_h8_s1_unaligned: op_contract.Facts(MoeUnifiedS1Arg) = .init(.{
            .x_in = mk(&.{ 1, 2048 }, .bfloat16, 1),
            .inds = mk(&.{8}, .uint32, 2),
            .u_exp = null,
            .u_off = null,
            .u_pairs = null,
            .u_meta = null,
            .w_q = wq_h8_bad,
            .w_ms = null,
            .w_s = mk(&.{ 32, 8, 1024 }, .float32, 4),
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
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &f_h8_s1_unaligned, .{
            .pack = .hint8,
            .is_verify = false,
            .k_dim = 2048,
            .inter = 512,
            .ns = 512,
            .e_dim = 32,
        }));
    }
}
