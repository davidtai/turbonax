// SPDX-License-Identifier: Apache-2.0
//! Epic `quicksilver-ai/qwen4#208` Slice 4: Fail-Closed Metal 4.0 `op_contract` Dispatchers
//! for Unified MoE Decode (`M = 1`) and Verify (`M = 2..16`):
//!   - **Form 2 (HINT8 & HINT4L, `M = 1..16`):** adjacent-row single-launch kernels across all `M = 1..16`
//!     in 3 launches total (`Form-2 S1 -> barrier -> MidFwht -> barrier -> Form-2 S2`).
//!   - **Form 1 (oQ4e):**
//!     * `M = 1` decode: unified `MoeUnifiedDecodeS1Core -> barrier -> MoeUnifiedDecodeS2WsumCore` (2 launches).
//!     * `M = 2..16` verify: verbatim `turbonax_nax_bf16.moe_decode` (`GateUp -> barrier -> DownCombine`,
//!       2 launches total, 0-byte AIR diff vs `main`, supporting both quantized Q8-G64 and dense BF16 gates).
//!
//! Caller barrier contract:
//!   - `M = 1` decode: call `encodeMoeUnifiedDecodeS1` -> `enc.memoryBarrierBuffers()` ->
//!     `encodeMoeUnifiedDecodeS2`.
//!   - `M = 2..16` verify: call `encodeMoeUnifiedVerify` ONCE; all internal barriers are owned internally.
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
const nax_bf16 = @import("turbonax_nax_bf16");
const bf16_md = nax_bf16.moe_decode;
const g = @import("moe_unified_graphs.zig");
const base_dispatch = @import("dispatch.zig");

const hint4l_moe_hybrid = @import("hint4l_moe_hybrid.zig");
const HintPromptFormat = hint4l_moe_hybrid.HintPromptFormat;
const op_contract = qs.op_contract;
pub const DispatchError = base_dispatch.DispatchError;
pub const DispatchResult = base_dispatch.DispatchResult;
pub const Route = base_dispatch.Route;
pub const Pack = g.Pack;

pub const TOPK: u32 = g.TOPK;
pub const VERIFY_MIN_M: u32 = g.VERIFY_MIN_M;
/// Max rows accepted by single-owner `encodeMoeUnifiedVerify` (`2..16`, native single-launch).
pub const VERIFY_DISPATCH_MAX_M: u32 = g.VERIFY_DISPATCH_MAX_M;
/// Max rows accepted by Form-1 oQ4e inline fused-router S1 (`M = 1` only; `M = 2..16` runs verbatim
/// `nax_bf16.moe_decode`, which has no inline router prologue and refuses `r_logits != null`).
pub const FUSED_ROUTER_MAX_M_OQ4E: u32 = 1;
/// Max rows accepted by Form-2 HINT inline fused-router S1 (`1..16`, native single-launch).
pub const FUSED_ROUTER_MAX_M_FORM2: u32 = VERIFY_DISPATCH_MAX_M;

/// Single-owner contract ceiling on `m_rows` for inline fused-router Stage 1 by `Pack`.
pub fn fusedRouterMaxM(pack: Pack) u32 {
    return if (pack == .oq4e) FUSED_ROUTER_MAX_M_OQ4E else FUSED_ROUTER_MAX_M_FORM2;
}
pub const MAX_EXPERTS: u32 = g.MAX_EXPERTS;
pub const FUSED_MID_S2_MAX_DIM: u32 = g.FUSED_MID_S2_MAX_DIM;
/// Max rows accepted by S2-fused `MidFwht256` (`M = 1..4`): proven faster in valid M5 Ultra gates
/// (`chain-r4` M=1 `-1.08 us/L`, `moe-mid-rows-r1` M=2 `-3.20%`, M=4 `-0.84%`; M=8 `+0.78%` stays unfused).
pub const FUSED_MID_S2_MAX_M: u32 = 4;
/// The packed shared-expert pairs (`SHARED_HINT_PAIRS`) fuse at `M = 1` only; more rows are not timed.
pub const FUSED_MID_S2_PACKED_SHARED_MAX_M: u32 = 1;

/// Fail-closed shape & pack gate for S2-fused `MidFwht256` (never silently falls back):
/// served for `HINT8-E4-P4` (`.hint4v2_s16d16`, `shared_format == null`, `m_rows in 1..4`) and for the
/// packed shared-expert pairs of `SHARED_HINT_PAIRS` (`m_rows == 1`). Served shape `inter = 512, ns = 512`;
/// `256` is accepted only for non-square parity coverage, as no served pack uses `256`.
pub fn validateS2MidFusedShape(
    pack: Pack,
    shared_format: ?HintPromptFormat,
    m_rows: u32,
    inter: u32,
    ns: u32,
) op_contract.Error!void {
    const packed_shared = (try resolveSharedHintSlot(pack, shared_format)) != null;
    if (!packed_shared and pack != .hint4v2_s16d16) return error.InvalidDType;
    const max_m: u32 = if (packed_shared) FUSED_MID_S2_PACKED_SHARED_MAX_M else FUSED_MID_S2_MAX_M;
    if (m_rows == 0 or m_rows > max_m) return error.InvalidShape;
    if (inter == 0 or inter > FUSED_MID_S2_MAX_DIM or (inter % 256) != 0) return error.InvalidShape;
    if (ns == 0 or ns > FUSED_MID_S2_MAX_DIM or (ns % 256) != 0) return error.InvalidShape;
}

/// Single-owner serving policy selecting S2-fused `MidFwht256` (`encodeMoeUnifiedDecodeS1FusedRouterNoMid`
/// -> barrier -> `encodeMoeUnifiedDecodeS2MidFused`) vs unfused (`S1 -> MidFwht256 -> S2`), read by
/// dispatch, prewarm, and scratch sizing.
pub fn useFusedMidS2(
    pack: Pack,
    shared_format: ?HintPromptFormat,
    m_rows: u32,
    inter: u32,
    ns: u32,
) bool {
    validateS2MidFusedShape(pack, shared_format, m_rows, inter, ns) catch return false;
    return true;
}

const BF16_ONLY = op_contract.DTypeSet.only(.bfloat16);
const F32_ONLY = op_contract.DTypeSet.only(.float32);
const I8_ONLY = op_contract.DTypeSet.only(.int8);
const U8_ONLY = op_contract.DTypeSet.only(.uint8);
const I8_OR_U8 = op_contract.DTypeSet.fromSlice(&.{ .int8, .uint8 });
const U32_ONLY = op_contract.DTypeSet.only(.uint32);
const U64_ONLY = op_contract.DTypeSet.only(.uint64);
const WMS_DTYPES = op_contract.DTypeSet.fromSlice(&.{ .uint64, .uint8 });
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

const S1FcKey = struct {
    pack: Pack,
    k_dim: u32,
    inter: u32,
    ns: u32,
    e_dim: u32,
    m_rows: u32 = 1,
};

const S2FcKey = struct {
    h_dim: u32,
    inter: u32,
    ns: u32,
    e_dim: u32,
    m_rows: u32 = 1,
    /// Bind `FC_S2_M` (`tnx_fc_moeu_s2_m`): true for HINT8/HINT4L Form 2 (`M = 1..16`);
    /// false ONLY for oQ4e `M = 1` decode (which does not read `FC_S2_M`).
    bind_m: bool = true,
};

const MidFwhtFcKey = struct {
    inter: u32,
    ns: u32,
};

/// Single-owner Stage-1 columns-per-threadgroup width for `hint{3,4,5,6}v2_s16d16` (`2` at `M = 1`,
/// `4` at `M = 2..16`), shared by `s1Geometry` (grid & TG threads) and `buildS1FnConstants` (`FC_S1_H4_COLS`).
fn s1Hint4Cols(pack: Pack, m_rows: u32) ?u32 {
    return switch (pack) {
        .hint2v2_g8m5, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16, .hint3v2_s16d16 => if (m_rows >= VERIFY_MIN_M) g.S1_HINT4V2_S16D16_VERIFY_N_TILE else g.S1_HINT4L_N_TILE,
        else => null,
    };
}

fn buildS1FnConstants(key: S1FcKey) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putUint32(g.FC_S1_K, key.k_dim);
    try fc.putUint32(g.FC_S1_INTER, key.inter);
    try fc.putUint32(g.FC_S1_NS, key.ns);
    try fc.putUint32(g.FC_S1_E, key.e_dim);
    if (key.pack != .oq4e or key.m_rows >= VERIFY_MIN_M) {
        try fc.putUint32(g.FC_S1_M, key.m_rows);
    }
    if (s1Hint4Cols(key.pack, key.m_rows)) |cols| {
        try fc.putUint32(g.FC_S1_H4_COLS, cols);
    }
    return fc;
}

fn buildS2FnConstants(key: S2FcKey) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putUint32(g.FC_S2_H, key.h_dim);
    try fc.putUint32(g.FC_S2_INTER, key.inter);
    try fc.putUint32(g.FC_S2_NS, key.ns);
    try fc.putUint32(g.FC_S2_E, key.e_dim);
    if (key.bind_m or key.m_rows >= VERIFY_MIN_M) {
        try fc.putUint32(g.FC_S2_M, key.m_rows);
    }
    return fc;
}

fn buildMidFwhtFnConstants(key: MidFwhtFcKey) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putUint32(g.FC_MID_INTER, key.inter);
    try fc.putUint32(g.FC_MID_NS, key.ns);
    return fc;
}

/// Maps a unified `Pack` to its single-owner `HintPromptFormat` table entry (`null` for `hint8`/`oq4e`).
pub fn packHintFormat(pack: Pack) ?HintPromptFormat {
    return switch (pack) {
        .hint4l => .hint4l,
        .hint2v2_g8m5 => .hint2v2_g8m5,
        .hint4v2_s16d16 => .hint4v2_s16d16,
        .hint5v2_s16d16 => .hint5v2_s16d16,
        .hint6v2_s16d16 => .hint6v2_s16d16,
        .hint3v2_s16d16 => .hint3v2_s16d16,
        .hint8, .oq4e => null,
    };
}

const SharedHintSlot = enum(u8) {
    h4_sh6 = 0,
    h3_sh5 = 1,
    h2_sh4 = 2,
};

const SHARED_HINT_PAIRS = [3]struct { pack: Pack, shared: HintPromptFormat }{
    .{ .pack = .hint4v2_s16d16, .shared = .hint6v2_s16d16 }, // HINT6-E4-P4
    .{ .pack = .hint3v2_s16d16, .shared = .hint5v2_s16d16 }, // HINT5-E3-P4
    .{ .pack = .hint2v2_g8m5, .shared = .hint4v2_s16d16 }, // HINT4-E2-P4
};

fn resolveSharedHintSlot(pack: Pack, shared_format: ?HintPromptFormat) op_contract.Error!?SharedHintSlot {
    const sh = shared_format orelse return null;
    try hint4l_moe_hybrid.requireServedTrunkDecodeFormat(sh);
    return switch (pack) {
        .hint4v2_s16d16 => if (sh == .hint6v2_s16d16) .h4_sh6 else error.InvalidDType,
        .hint3v2_s16d16 => if (sh == .hint5v2_s16d16) .h3_sh5 else error.InvalidDType,
        .hint2v2_g8m5 => if (sh == .hint4v2_s16d16) .h2_sh4 else error.InvalidDType,
        .hint5v2_s16d16, .hint6v2_s16d16, .hint8, .hint4l, .oq4e => error.InvalidDType,
    };
}

fn hintWeightBytesPerRow(pack: Pack, k_dim: u32) u32 {
    if (packHintFormat(pack)) |fmt| return fmt.weightBytesPerRow(k_dim);
    return switch (pack) {
        .hint8 => k_dim,
        .oq4e => k_dim / 8,
        else => unreachable,
    };
}
comptime {
    @setEvalBranchQuota(5_000_000);
    for ([_][2]@TypeOf(g.graph_decode_s1_hint4l.single){
        .{ g.graph_decode_s1_hint4l.single, g.graph_decode_s1_hint4v2_s16d16.single },
        .{ g.graph_decode_s1_hint4l.single, g.graph_decode_s1_hint5v2_s16d16.single },
        .{ g.graph_decode_s1_hint4l.single, g.graph_decode_s1_hint6v2_s16d16.single },
        .{ g.graph_decode_s1_hint4l.single, g.graph_decode_s1_hint3v2_s16d16.single },
        .{ g.graph_decode_s1_hint4l.single, g.graph_decode_s1_hint2v2_g8m5.single },
        .{ g.graph_decode_s1_router_hint4l.single, g.graph_decode_s1_router_hint4v2_s16d16.single },
        .{ g.graph_decode_s1_router_hint4l.single, g.graph_decode_s1_router_hint5v2_s16d16.single },
        .{ g.graph_decode_s1_router_hint4l.single, g.graph_decode_s1_router_hint6v2_s16d16.single },
        .{ g.graph_decode_s1_router_hint4l.single, g.graph_decode_s1_router_hint3v2_s16d16.single },
        .{ g.graph_decode_s1_router_hint4l.single, g.graph_decode_s1_router_hint2v2_g8m5.single },
        .{ g.graph_decode_s2_hint4l.single, g.graph_decode_s2_hint4v2_s16d16.single },
        .{ g.graph_decode_s2_hint4l.single, g.graph_decode_s2_hint5v2_s16d16.single },
        .{ g.graph_decode_s2_hint4l.single, g.graph_decode_s2_hint6v2_s16d16.single },
        .{ g.graph_decode_s2_hint4l.single, g.graph_decode_s2_hint3v2_s16d16.single },
        .{ g.graph_decode_s2_hint4l.single, g.graph_decode_s2_hint2v2_g8m5.single },
        .{ g.graph_decode_s2_hint4l.single, g.graph_decode_s2_mid_hint4v2_s16d16.single },
        .{ g.graph_decode_s1_h4_sh6.single, g.graph_decode_s1_h3_sh5.single },
        .{ g.graph_decode_s1_router_h4_sh6.single, g.graph_decode_s1_router_h3_sh5.single },
        .{ g.graph_decode_s2_h4_sh6.single, g.graph_decode_s2_h3_sh5.single },
        .{ g.graph_decode_s1_h4_sh6.single, g.graph_decode_s1_h2_sh4.single },
        .{ g.graph_decode_s1_router_h4_sh6.single, g.graph_decode_s1_router_h2_sh4.single },
        .{ g.graph_decode_s2_h4_sh6.single, g.graph_decode_s2_h2_sh4.single },
        .{ g.graph_decode_s2_h4_sh6.single, g.graph_decode_s2_mid_h4_sh6.single },
        .{ g.graph_decode_s2_h4_sh6.single, g.graph_decode_s2_mid_h3_sh5.single },
        .{ g.graph_decode_s2_h4_sh6.single, g.graph_decode_s2_mid_h2_sh4.single },
    }) |pair| {
        const a = fusion.params.deriveRootAbiLayout(pair[0], .metal).buffers;
        const b = fusion.params.deriveRootAbiLayout(pair[1], .metal).buffers;
        if (a.len != b.len) @compileError("HINT4L and HINTv2 variants must bind the same buffers");
        for (a, b) |x, y| if (x.index != y.index or !std.mem.eql(u8, x.name, y.name))
            @compileError("HINT4L and HINTv2 variants must bind the same buffers");
    }
}

const DECODE_S1_BUNDLES = [8]qs.KernelBundle{
    makeBundle("nax_int8_moe_unified_decode_s1_hint8_bf16"),
    makeBundle("nax_int8_moe_unified_decode_s1_hint4l_bf16"),
    makeBundle("nax_int8_moe_unified_decode_s1_oq4e_bf16"),
    makeBundle("nax_int8_moe_unified_decode_s1_hint4v2_s16d16_bf16"),
    makeBundle("nax_int8_moe_unified_decode_s1_hint5v2_s16d16_bf16"),
    makeBundle("nax_int8_moe_unified_decode_s1_hint6v2_s16d16_bf16"),
    makeBundle("nax_int8_moe_unified_decode_s1_hint3v2_s16d16_bf16"),
    makeBundle("nax_int8_moe_unified_decode_s1_hint2v2_g8m5_bf16"),
};
const DECODE_S1_ROUTER_BUNDLES = [8]qs.KernelBundle{
    makeBundle("nax_int8_moe_unified_decode_s1_router_hint8_bf16"),
    makeBundle("nax_int8_moe_unified_decode_s1_router_hint4l_bf16"),
    makeBundle("nax_int8_moe_unified_decode_s1_router_oq4e_bf16"),
    makeBundle("nax_int8_moe_unified_decode_s1_router_hint4v2_s16d16_bf16"),
    makeBundle("nax_int8_moe_unified_decode_s1_router_hint5v2_s16d16_bf16"),
    makeBundle("nax_int8_moe_unified_decode_s1_router_hint6v2_s16d16_bf16"),
    makeBundle("nax_int8_moe_unified_decode_s1_router_hint3v2_s16d16_bf16"),
    makeBundle("nax_int8_moe_unified_decode_s1_router_hint2v2_g8m5_bf16"),
};
const MID_FWHT256_BUNDLE = makeBundle("nax_int8_moe_unified_mid_fwht256_bf16");
const DECODE_S2_BUNDLES = [8]qs.KernelBundle{
    makeBundle("nax_int8_moe_unified_decode_s2_hint8_bf16"),
    makeBundle("nax_int8_moe_unified_decode_s2_hint4l_bf16"),
    makeBundle("nax_int8_moe_unified_decode_s2_oq4e_bf16"),
    makeBundle("nax_int8_moe_unified_decode_s2_hint4v2_s16d16_bf16"),
    makeBundle("nax_int8_moe_unified_decode_s2_hint5v2_s16d16_bf16"),
    makeBundle("nax_int8_moe_unified_decode_s2_hint6v2_s16d16_bf16"),
    makeBundle("nax_int8_moe_unified_decode_s2_hint3v2_s16d16_bf16"),
    makeBundle("nax_int8_moe_unified_decode_s2_hint2v2_g8m5_bf16"),
};

const DECODE_S1_SHARED_HINTV2_BUNDLES = [3]qs.KernelBundle{
    makeBundle("nax_int8_moe_unified_decode_s1_hint4v2_s16d16_sh_hint6v2_bf16"),
    makeBundle("nax_int8_moe_unified_decode_s1_hint3v2_s16d16_sh_hint5v2_bf16"),
    makeBundle("nax_int8_moe_unified_decode_s1_hint2v2_g8m5_sh_hint4v2_bf16"),
};
const DECODE_S1_ROUTER_SHARED_HINTV2_BUNDLES = [3]qs.KernelBundle{
    makeBundle("nax_int8_moe_unified_decode_s1_router_hint4v2_s16d16_sh_hint6v2_bf16"),
    makeBundle("nax_int8_moe_unified_decode_s1_router_hint3v2_s16d16_sh_hint5v2_bf16"),
    makeBundle("nax_int8_moe_unified_decode_s1_router_hint2v2_g8m5_sh_hint4v2_bf16"),
};
const DECODE_S2_SHARED_HINTV2_BUNDLES = [3]qs.KernelBundle{
    makeBundle("nax_int8_moe_unified_decode_s2_hint4v2_s16d16_sh_hint6v2_bf16"),
    makeBundle("nax_int8_moe_unified_decode_s2_hint3v2_s16d16_sh_hint5v2_bf16"),
    makeBundle("nax_int8_moe_unified_decode_s2_hint2v2_g8m5_sh_hint4v2_bf16"),
};
const DECODE_S2_MID_FUSED_HINT4V2_BUNDLE = makeBundle("nax_int8_moe_unified_decode_s2_mid_hint4v2_s16d16_bf16");
const DECODE_S2_MID_FUSED_SHARED_HINTV2_BUNDLES = [3]qs.KernelBundle{
    makeBundle("nax_int8_moe_unified_decode_s2_mid_hint4v2_s16d16_sh_hint6v2_bf16"),
    makeBundle("nax_int8_moe_unified_decode_s2_mid_hint3v2_s16d16_sh_hint5v2_bf16"),
    makeBundle("nax_int8_moe_unified_decode_s2_mid_hint2v2_g8m5_sh_hint4v2_bf16"),
};

fn s1BundleFor(pack: Pack, shared_format: ?HintPromptFormat) op_contract.Error!qs.KernelBundle {
    if (try resolveSharedHintSlot(pack, shared_format)) |slot| {
        return DECODE_S1_SHARED_HINTV2_BUNDLES[@backingInt(slot)];
    }
    return DECODE_S1_BUNDLES[@backingInt(pack)];
}

fn s1RouterBundleFor(pack: Pack, shared_format: ?HintPromptFormat) op_contract.Error!qs.KernelBundle {
    if (try resolveSharedHintSlot(pack, shared_format)) |slot| {
        return DECODE_S1_ROUTER_SHARED_HINTV2_BUNDLES[@backingInt(slot)];
    }
    return DECODE_S1_ROUTER_BUNDLES[@backingInt(pack)];
}

fn s2BundleFor(pack: Pack, shared_format: ?HintPromptFormat) op_contract.Error!qs.KernelBundle {
    if (try resolveSharedHintSlot(pack, shared_format)) |slot| {
        return DECODE_S2_SHARED_HINTV2_BUNDLES[@backingInt(slot)];
    }
    return DECODE_S2_BUNDLES[@backingInt(pack)];
}

fn s2MidFusedBundleFor(pack: Pack, shared_format: ?HintPromptFormat) op_contract.Error!qs.KernelBundle {
    if (try resolveSharedHintSlot(pack, shared_format)) |slot| {
        return DECODE_S2_MID_FUSED_SHARED_HINTV2_BUNDLES[@backingInt(slot)];
    }
    if (pack != .hint4v2_s16d16) return error.InvalidDType;
    return DECODE_S2_MID_FUSED_HINT4V2_BUNDLE;
}

const ALL_SERVED_BUNDLES = [_]qs.KernelBundle{
    DECODE_S1_BUNDLES[0],
    DECODE_S1_BUNDLES[1],
    DECODE_S1_BUNDLES[2],
    DECODE_S1_ROUTER_BUNDLES[0],
    DECODE_S1_ROUTER_BUNDLES[1],
    DECODE_S1_ROUTER_BUNDLES[2],
    MID_FWHT256_BUNDLE,
    DECODE_S2_BUNDLES[0],
    DECODE_S2_BUNDLES[1],
    DECODE_S2_BUNDLES[2],
    DECODE_S1_BUNDLES[3],
    DECODE_S1_ROUTER_BUNDLES[3],
    DECODE_S2_BUNDLES[3],
    DECODE_S1_BUNDLES[4],
    DECODE_S1_ROUTER_BUNDLES[4],
    DECODE_S2_BUNDLES[4],
    DECODE_S1_BUNDLES[5],
    DECODE_S1_ROUTER_BUNDLES[5],
    DECODE_S2_BUNDLES[5],
    DECODE_S1_BUNDLES[6],
    DECODE_S1_ROUTER_BUNDLES[6],
    DECODE_S2_BUNDLES[6],
    DECODE_S1_BUNDLES[7],
    DECODE_S1_ROUTER_BUNDLES[7],
    DECODE_S2_BUNDLES[7],
    DECODE_S1_SHARED_HINTV2_BUNDLES[0],
    DECODE_S1_ROUTER_SHARED_HINTV2_BUNDLES[0],
    DECODE_S2_SHARED_HINTV2_BUNDLES[0],
    DECODE_S1_SHARED_HINTV2_BUNDLES[1],
    DECODE_S1_ROUTER_SHARED_HINTV2_BUNDLES[1],
    DECODE_S2_SHARED_HINTV2_BUNDLES[1],
    DECODE_S1_SHARED_HINTV2_BUNDLES[2],
    DECODE_S1_ROUTER_SHARED_HINTV2_BUNDLES[2],
    DECODE_S2_SHARED_HINTV2_BUNDLES[2],
    DECODE_S2_MID_FUSED_HINT4V2_BUNDLE,
    DECODE_S2_MID_FUSED_SHARED_HINTV2_BUNDLES[0],
    DECODE_S2_MID_FUSED_SHARED_HINTV2_BUNDLES[1],
    DECODE_S2_MID_FUSED_SHARED_HINTV2_BUNDLES[2],
};

/// All 38 unified MoE bundles (25 HINT8-shared or oQ4e + 3 for each packed shared-expert pair:
/// `(H4, H6)` of HINT6-E4-P4, `(H3, H5)` of HINT5-E3-P4, and `(H2, H4)` of HINT4-E2-P4 + 4
/// S2-fused `MidFwht256` bundles: HINT8-E4-P4 and the 3 pairs) for AOT `.metallib` capture (`rt_jit == 0`).
pub fn allServedBundles() []const qs.KernelBundle {
    return &ALL_SERVED_BUNDLES;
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

fn requireAndCheckOccupancy(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    bundle: qs.KernelBundle,
    fc: *const qs.FnConstants,
    min_tg_threads: u32,
) DispatchError!qs.Pipeline {
    const pso = try cache.requireBundleFc(dev, bundle, fc);
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.UnvalidatedDispatch;
    if (pso.simd_width != 32 or pso.max_tg_threads < min_tg_threads) return error.OccupancyFloorFailed;
    return pso;
}

fn prewarmMoeUnifiedMidFwht256Fc(dev: qs.Device, cache: *qs.PipelineCache, key: MidFwhtFcKey) qs.Error!qs.Pipeline {
    const fc = try buildMidFwhtFnConstants(key);
    return fc_pipeline.compileStaticFc(dev, cache, MID_FWHT256_BUNDLE, &fc);
}

pub const MoeUnifiedStage = enum(u8) {
    mid_fwht256,
    decode_s1,
    decode_s1_router,
    decode_s2,
    decode_s2_mid_fused,
    oq4e_form1_gu_q8g64,
    oq4e_form1_gu_q8g64_m4,
    oq4e_form1_gu_bf16,
    oq4e_form1_gu_bf16_m4,
    oq4e_form1_dn_fast_rps4,
    oq4e_form1_dn_gen_rps4,
};

pub const MoeUnifiedPrewarmEntry = struct {
    /// `null` for pack-shared pipelines (`mid_fwht256`).
    pack: ?Pack,
    /// `null` for legacy/HINT8-shared pipelines; non-null for HINTv2 trunk shared-expert pipelines.
    shared_format: ?HintPromptFormat = null,
    stage: MoeUnifiedStage,
    /// `0` for M-independent stages (including all 6 Form-1 oQ4e `nax_bf16.moe_decode`
    /// GateUp/Down PSOs), `1..16` for Form 2 (HINT8/HINT4L/HINT{2,4,5,6}v2), `1` for Form 1 oQ4e unified decode.
    m_rows: u32,
};

pub const MoeUnifiedPrewarmSpec = struct {
    k_dim: u32,
    h_dim: u32,
    inter: u32,
    ns: u32,
    e_dim: u32,
    /// Maximum `M` width (`1..VERIFY_DISPATCH_MAX_M`) to prewarm for Form-2 packs (HINT8/HINT4L/HINT{2,4,5,6}v2).
    /// Form-1 oQ4e warms all 9 pipelines (3 M=1 unified incl. fused-router S1 + 6 M=2..16 GateUp/Down incl. `_m4`)
    /// for any `max_m = 1..16` (matching `maxUnifiedM(.oq4e) == 1`).
    /// Defaults to `VERIFY_DISPATCH_MAX_M` (16); callers can pass e.g. `4` for HINT8 and `16` for HINT4L.
    max_m: u32 = VERIFY_DISPATCH_MAX_M,
    /// Optional HINTv2 trunk shared-expert format (`null` = HINT8 shared / oQ4e Q8-G128 shared).
    shared_format: ?HintPromptFormat = null,
};

/// Complete comptime prewarm list covering ALL MoE unified pipelines across all 8 packs and the
/// packed shared-expert pairs of `SHARED_HINT_PAIRS` (`M = 1..16`):
///   - 1 `mid_fwht256` (shared by all Form-2 packs)
///   - 7 HINT8-shared Form-2 packs + 3 packed shared-expert pairs: 48 entries each = 480
///   - 4 `decode_s2_mid_fused` (`HINT8-E4-P4`, `.hint4v2_s16d16`, `M = 1..4`) + 3 (packed pairs, `M = 1`)
///   - oQ4e (Form 1): 9 entries
///   Total = 1 + 480 + 7 + 9 = 497 entries.
pub const MOE_UNIFIED_PREWARM_LIST: [497]MoeUnifiedPrewarmEntry = blk: {
    var list: [497]MoeUnifiedPrewarmEntry = undefined;
    var idx: usize = 0;
    list[idx] = .{ .pack = null, .stage = .mid_fwht256, .m_rows = 0 };
    idx += 1;
    for ([_]Pack{ .hint8, .hint4l, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16, .hint3v2_s16d16, .hint2v2_g8m5 }) |pk| {
        var m: u32 = 1;
        while (m <= VERIFY_DISPATCH_MAX_M) : (m += 1) {
            list[idx] = .{ .pack = pk, .stage = .decode_s1, .m_rows = m };
            idx += 1;
        }
        m = 1;
        while (m <= VERIFY_DISPATCH_MAX_M) : (m += 1) {
            list[idx] = .{ .pack = pk, .stage = .decode_s1_router, .m_rows = m };
            idx += 1;
        }
        m = 1;
        while (m <= VERIFY_DISPATCH_MAX_M) : (m += 1) {
            list[idx] = .{ .pack = pk, .stage = .decode_s2, .m_rows = m };
            idx += 1;
        }
        if (pk == .hint4v2_s16d16) {
            m = 1;
            while (m <= FUSED_MID_S2_MAX_M) : (m += 1) {
                list[idx] = .{ .pack = pk, .stage = .decode_s2_mid_fused, .m_rows = m };
                idx += 1;
            }
        }
    }
    for (SHARED_HINT_PAIRS) |pair| {
        var m: u32 = 1;
        while (m <= VERIFY_DISPATCH_MAX_M) : (m += 1) {
            list[idx] = .{ .pack = pair.pack, .shared_format = pair.shared, .stage = .decode_s1, .m_rows = m };
            idx += 1;
        }
        m = 1;
        while (m <= VERIFY_DISPATCH_MAX_M) : (m += 1) {
            list[idx] = .{ .pack = pair.pack, .shared_format = pair.shared, .stage = .decode_s1_router, .m_rows = m };
            idx += 1;
        }
        m = 1;
        while (m <= VERIFY_DISPATCH_MAX_M) : (m += 1) {
            list[idx] = .{ .pack = pair.pack, .shared_format = pair.shared, .stage = .decode_s2, .m_rows = m };
            idx += 1;
        }
        m = 1;
        while (m <= FUSED_MID_S2_PACKED_SHARED_MAX_M) : (m += 1) {
            list[idx] = .{ .pack = pair.pack, .shared_format = pair.shared, .stage = .decode_s2_mid_fused, .m_rows = m };
            idx += 1;
        }
    }
    list[idx] = .{ .pack = .oq4e, .stage = .decode_s1, .m_rows = 1 };
    idx += 1;
    list[idx] = .{ .pack = .oq4e, .stage = .decode_s1_router, .m_rows = 1 };
    idx += 1;
    list[idx] = .{ .pack = .oq4e, .stage = .decode_s2, .m_rows = 1 };
    idx += 1;
    list[idx] = .{ .pack = .oq4e, .stage = .oq4e_form1_gu_q8g64, .m_rows = 0 };
    idx += 1;
    list[idx] = .{ .pack = .oq4e, .stage = .oq4e_form1_gu_q8g64_m4, .m_rows = 0 };
    idx += 1;
    list[idx] = .{ .pack = .oq4e, .stage = .oq4e_form1_gu_bf16, .m_rows = 0 };
    idx += 1;
    list[idx] = .{ .pack = .oq4e, .stage = .oq4e_form1_gu_bf16_m4, .m_rows = 0 };
    idx += 1;
    list[idx] = .{ .pack = .oq4e, .stage = .oq4e_form1_dn_fast_rps4, .m_rows = 0 };
    idx += 1;
    list[idx] = .{ .pack = .oq4e, .stage = .oq4e_form1_dn_gen_rps4, .m_rows = 0 };
    idx += 1;
    if (idx != list.len) @compileError("MOE_UNIFIED_PREWARM_LIST size mismatch");
    break :blk list;
};

fn prewarmEntry(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    entry: MoeUnifiedPrewarmEntry,
    spec: MoeUnifiedPrewarmSpec,
) qs.Error!void {
    switch (entry.stage) {
        .mid_fwht256 => _ = try prewarmMoeUnifiedMidFwht256Fc(dev, cache, .{ .inter = spec.inter, .ns = spec.ns }),
        .decode_s1 => {
            const pk = entry.pack.?;
            const bundle = try s1BundleFor(pk, entry.shared_format);
            const fc = try buildS1FnConstants(.{
                .pack = pk,
                .k_dim = spec.k_dim,
                .inter = spec.inter,
                .ns = spec.ns,
                .e_dim = spec.e_dim,
                .m_rows = entry.m_rows,
            });
            _ = try fc_pipeline.compileStaticFc(dev, cache, bundle, &fc);
        },
        .decode_s1_router => {
            const pk = entry.pack.?;
            const bundle = try s1RouterBundleFor(pk, entry.shared_format);
            const fc = try buildS1FnConstants(.{
                .pack = pk,
                .k_dim = spec.k_dim,
                .inter = spec.inter,
                .ns = spec.ns,
                .e_dim = spec.e_dim,
                .m_rows = entry.m_rows,
            });
            _ = try fc_pipeline.compileStaticFc(dev, cache, bundle, &fc);
        },
        .decode_s2 => {
            const pk = entry.pack.?;
            const bundle = try s2BundleFor(pk, entry.shared_format);
            const fc = try buildS2FnConstants(.{
                .h_dim = spec.h_dim,
                .inter = spec.inter,
                .ns = spec.ns,
                .e_dim = spec.e_dim,
                .m_rows = entry.m_rows,
                .bind_m = (pk != .oq4e),
            });
            _ = try fc_pipeline.compileStaticFc(dev, cache, bundle, &fc);
        },
        .decode_s2_mid_fused => {
            const fc = try buildS2FnConstants(.{
                .h_dim = spec.h_dim,
                .inter = spec.inter,
                .ns = spec.ns,
                .e_dim = spec.e_dim,
                .m_rows = entry.m_rows,
                .bind_m = true,
            });
            _ = try fc_pipeline.compileStaticFc(dev, cache, try s2MidFusedBundleFor(entry.pack.?, entry.shared_format), &fc);
        },
        .oq4e_form1_gu_q8g64 => _ = try cache.getOrCompileBundle(dev, bf16_md.bundle_gu_q8g128_g_q8g64),
        .oq4e_form1_gu_q8g64_m4 => _ = try cache.getOrCompileBundle(dev, bf16_md.bundle_gu_q8g128_g_q8g64_m4),
        .oq4e_form1_gu_bf16 => _ = try cache.getOrCompileBundle(dev, bf16_md.bundle_gu_q8g128_g_bf16),
        .oq4e_form1_gu_bf16_m4 => _ = try cache.getOrCompileBundle(dev, bf16_md.bundle_gu_q8g128_g_bf16_m4),
        .oq4e_form1_dn_fast_rps4 => _ = try cache.getOrCompileBundle(dev, bf16_md.bundle_dn_fast_sh_rps4),
        .oq4e_form1_dn_gen_rps4 => _ = try cache.getOrCompileBundle(dev, bf16_md.bundle_dn_gen_sh_rps4),
    }
}

fn validatePrewarmMaxM(max_m: u32) qs.Error!void {
    if (max_m < 1 or max_m > VERIFY_DISPATCH_MAX_M) return error.InvalidShape;
}

fn shouldPrewarmForPack(
    pack: Pack,
    shared_format: ?HintPromptFormat,
    entry: MoeUnifiedPrewarmEntry,
    max_m: u32,
    inter: u32,
    ns: u32,
) bool {
    if (entry.pack) |ep| {
        if (ep != pack or entry.shared_format != shared_format) return false;
    } else if (entry.stage == .mid_fwht256 and pack == .oq4e) {
        return false;
    }
    if (entry.stage == .decode_s2_mid_fused and !useFusedMidS2(pack, shared_format, entry.m_rows, inter, ns)) {
        return false;
    }
    if (entry.m_rows > max_m) return false;
    return true;
}

fn collectPackPrewarmEntries(
    pack: Pack,
    shared_format: ?HintPromptFormat,
    max_m: u32,
    inter: u32,
    ns: u32,
    out: *[MOE_UNIFIED_PREWARM_LIST.len]MoeUnifiedPrewarmEntry,
) qs.Error![]const MoeUnifiedPrewarmEntry {
    try validatePrewarmMaxM(max_m);
    _ = try resolveSharedHintSlot(pack, shared_format);
    var n: usize = 0;
    for (MOE_UNIFIED_PREWARM_LIST) |entry| {
        if (!shouldPrewarmForPack(pack, shared_format, entry, max_m, inter, ns)) continue;
        out[n] = entry;
        n += 1;
    }
    return out[0..n];
}

/// Prewarm every unified MoE pipeline needed by `(pack, spec.shared_format)` across `M = 1..spec.max_m`
/// so steady-state execution achieves `rt_jit == 0`.
/// Fails closed with `error.InvalidShape` if `spec.max_m < 1 or spec.max_m > VERIFY_DISPATCH_MAX_M`,
/// and `error.InvalidDType` on unsupported `(pack, spec.shared_format)` pairs.
pub fn prewarmMoeUnifiedPack(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    pack: Pack,
    spec: MoeUnifiedPrewarmSpec,
) qs.Error!u32 {
    var selected_buf: [MOE_UNIFIED_PREWARM_LIST.len]MoeUnifiedPrewarmEntry = undefined;
    const selected = try collectPackPrewarmEntries(pack, spec.shared_format, spec.max_m, spec.inter, spec.ns, &selected_buf);
    for (selected) |entry| {
        try prewarmEntry(dev, cache, entry, spec);
    }
    return @intCast(selected.len);
}

/// Prewarm `MOE_UNIFIED_PREWARM_LIST` up to `spec.max_m`: every pack and every pair of `SHARED_HINT_PAIRS`
/// (the whole list when `spec.max_m == VERIFY_DISPATCH_MAX_M`).
/// Fails closed with `error.InvalidShape` if `spec.max_m < 1 or spec.max_m > VERIFY_DISPATCH_MAX_M`.
pub fn prewarmMoeUnifiedAll(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    spec: MoeUnifiedPrewarmSpec,
) qs.Error!u32 {
    try validatePrewarmMaxM(spec.max_m);
    var count: u32 = 0;
    for (MOE_UNIFIED_PREWARM_LIST) |entry| {
        if (entry.m_rows > spec.max_m) continue;
        if (entry.stage == .decode_s2_mid_fused and !useFusedMidS2(entry.pack.?, entry.shared_format, entry.m_rows, spec.inter, spec.ns)) continue;
        try prewarmEntry(dev, cache, entry, spec);
        count += 1;
    }
    return count;
}

// =============================================================================
// 1. Unified Stage-1 Decode (`M = 1`) & Form-2 Verify (`M = 1..16`) Contract
// =============================================================================

pub const MoeUnifiedS1Spec = struct {
    pack: Pack,
    /// Optional HINTv2 trunk shared-expert format (`null` = HINT8 `int8` shared / oQ4e Q8-G128 shared).
    shared_format: ?HintPromptFormat = null,
    /// Input hidden width `K` (`K % 256 == 0`; HINT4L/HINT4v2 served S1 requires `K % 1024 == 0`).
    k_dim: u32,
    inter: u32,
    ns: u32,
    e_dim: u32,
    /// `[M, K]` bf16 (pre-rotated for HINT8/HINT4L/HINT4v2; plain bf16 for oQ4e).
    x_in: qs.Tensor,
    /// `[M * 8]` u32 top-k expert indices.
    inds: qs.Tensor,
    /// Routed gate+up weights:
    /// - HINT8         : `[E, 2*INTER, K]` i8
    /// - HINT4L/HINT4v2: `[E, 2*INTER, K/2]` u8
    /// - oQ4e          : `[E, 2*INTER, K/8]` u32
    w_q: qs.Tensor,
    /// HINT4L (`[E, 2*INTER, K/256]` u64) / HINT4v2 (`[E, 2*INTER, K/16]` u8) micro-scales.
    w_ms: ?qs.Tensor = null,
    /// HINT8 (`[E, K/256, 2*INTER]` f32) / HINT4L & HINT4v2 (`[E, 2*INTER, K/256]` f32).
    w_s: ?qs.Tensor = null,
    /// oQ4e only: `[E, 2*INTER, K/64]` bf16 scales & biases.
    w_scales: ?qs.Tensor = null,
    w_biases: ?qs.Tensor = null,
    /// Shared gate+up:
    /// - `shared_format == null`: `[2*NS, K]` i8 + `[K/256, 2*NS]` f32 (`ms_sgu == null`)
    /// - `shared_format != null`: `[2*NS, K*B/8]` u8 + `[2*NS, K/16]` u8 `ms_sgu` + `[K/256, 2*NS]` f32
    w_sgu: ?qs.Tensor = null,
    ms_sgu: ?qs.Tensor = null,
    ws_sgu: ?qs.Tensor = null,
    /// oQ4e shared gate (`sg_*`), up (`su_*`), and folded `shared_expert_gate` (`g_*` Q8-G64):
    /// - `sg_*`/`su_*`: `[NS, K/4]` u32 + `[NS, K/128]` bf16
    /// - `g_*`: `[1, K/4]` u32 + `[1, K/64]` bf16 -> writes `gate_out [1]` bf16 in the same dispatch.
    ///   oQ4e `M = 1` decode strictly requires the quantized Q8-G64 gate (`g_w_q`/`g_w_scales`/`g_w_biases`);
    ///   no served oQ4e pack uses a dense BF16 gate at `M = 1`.
    sg_w_q: ?qs.Tensor = null,
    sg_w_scales: ?qs.Tensor = null,
    sg_w_biases: ?qs.Tensor = null,
    su_w_q: ?qs.Tensor = null,
    su_w_scales: ?qs.Tensor = null,
    su_w_biases: ?qs.Tensor = null,
    g_w_q: ?qs.Tensor = null,
    g_w_scales: ?qs.Tensor = null,
    g_w_biases: ?qs.Tensor = null,
    /// Dense BF16 shared-expert gate is unsupported at `M = 1` decode (pass quantized Q8-G64
    /// `g_w_q`/`g_w_scales`/`g_w_biases` instead). Non-null `g_w_bf16` fails closed before launch.
    g_w_bf16: ?qs.Tensor = null,
    /// oQ4e only: folded `shared_expert_gate` output `[1]` bf16 (non-aliasing `act_out`).
    gate_out: ?qs.Tensor = null,
    /// HINT8 / HINT4L only: SLC-resident f32 intermediate SwiGLU scratch `[M * (8 * INTER + NS)]`
    /// or `[M * 9, INTER]` f32 (18 KiB * M, 16-byte aligned). Must be non-null for HINT8/HINT4L
    /// (and non-aliasing `act_out`); ignored for oQ4e (which writes `act_out` directly in 1 dispatch).
    sw_scratch_f32: ?qs.Tensor = null,
    /// Output activations: flat `[M * (8 * INTER + NS)]` or `[M * 9, INTER]` bf16 (when `NS == INTER`).
    /// Optional only when `need_act_out == false` on Form-2 fused `Mid`-in-`S2` verify.
    act_out: ?qs.Tensor = null,
};

const MoeUnifiedS1Arg = enum {
    x_in,
    inds,
    w_q,
    w_ms,
    w_s,
    w_scales,
    w_biases,
    w_sgu,
    ms_sgu,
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
    g_w_bf16,
    gate_out,
    sw_scratch_f32,
    act_out,
};

const MoeUnifiedS1Mode = enum(u8) {
    decode_m1,
    form2_m1_16,
};

const MoeUnifiedS1Cfg = struct {
    pack: Pack,
    shared_format: ?HintPromptFormat = null,
    mode: MoeUnifiedS1Mode,
    k_dim: u32,
    inter: u32,
    ns: u32,
    e_dim: u32,
    need_act_out: bool = true,
};

const MoeUnifiedS1Dims = struct {
    pack: Pack,
    shared_format: ?HintPromptFormat = null,
    mode: MoeUnifiedS1Mode,
    m_rows: u32,
    k_dim: u32,
    inter: u32,
    ns: u32,
    e_dim: u32,
};

const SharedS1Elems = struct { w: u64, ms: u64, ws: u64 };
const SharedS2Elems = struct { w: u64, ms: u64, ws: u64 };

fn validateHintSharedS1(
    wsgu: op_contract.ArgFacts,
    mssgu: ?op_contract.ArgFacts,
    wssgu: op_contract.ArgFacts,
    two_ns: u32,
    k_dim: u32,
    nb: u32,
    shared_format: ?HintPromptFormat,
) op_contract.Error!SharedS1Elems {
    if (!op_contract.isByteOffsetAligned(wssgu, 4)) return error.InvalidShape;
    if (wssgu.shape[0] != nb or wssgu.shape[1] != two_ns) return error.InvalidShape;
    const ws_elems = try op_contract.checkedMulU64(nb, two_ns);
    if (shared_format) |sh| {
        const sf = sh.facts();
        if (wsgu.dtype != .uint8) return error.InvalidDType;
        if (!op_contract.isByteOffsetAligned(wsgu, sf.w_align_bytes)) return error.InvalidShape;
        const w_row_bytes = sh.weightBytesPerRow(k_dim);
        if (wsgu.shape[0] != two_ns or wsgu.shape[1] != w_row_bytes) return error.InvalidShape;
        const msf = mssgu orelse return error.InvalidShape;
        if (msf.dtype != sf.ms_dtype) return error.InvalidDType;
        if (!op_contract.isByteOffsetAligned(msf, sf.ms_align_bytes)) return error.InvalidShape;
        const ms_cols = sh.msLastDim(k_dim);
        if (msf.shape[0] != two_ns or msf.shape[1] != ms_cols) return error.InvalidShape;
        return .{
            .w = try op_contract.checkedMulU64(two_ns, w_row_bytes),
            .ms = try op_contract.checkedMulU64(two_ns, ms_cols),
            .ws = ws_elems,
        };
    }
    if (mssgu != null) return error.InvalidShape;
    if (wsgu.dtype != .int8) return error.InvalidDType;
    if (!op_contract.isByteOffsetAligned(wsgu, 16)) return error.InvalidShape;
    if (wsgu.shape[0] != two_ns or wsgu.shape[1] != k_dim) return error.InvalidShape;
    return .{
        .w = try op_contract.checkedMulU64(two_ns, k_dim),
        .ms = 0,
        .ws = ws_elems,
    };
}

fn validateHintSharedS2(
    wsdn: op_contract.ArgFacts,
    mssdn: ?op_contract.ArgFacts,
    wssdn: op_contract.ArgFacts,
    h_dim: u32,
    ns: u32,
    nb_s: u32,
    shared_format: ?HintPromptFormat,
) op_contract.Error!SharedS2Elems {
    if (!op_contract.isByteOffsetAligned(wssdn, 4)) return error.InvalidShape;
    if (wssdn.shape[0] != nb_s or wssdn.shape[1] != h_dim) return error.InvalidShape;
    const ws_elems = try op_contract.checkedMulU64(nb_s, h_dim);
    if (shared_format) |sh| {
        const sf = sh.facts();
        if (wsdn.dtype != .uint8) return error.InvalidDType;
        if (!op_contract.isByteOffsetAligned(wsdn, sf.s2_w_align_bytes)) return error.InvalidShape;
        const w_row_bytes = sh.weightBytesPerRow(ns);
        if (wsdn.shape[0] != h_dim or wsdn.shape[1] != w_row_bytes) return error.InvalidShape;
        const msf = mssdn orelse return error.InvalidShape;
        if (msf.dtype != sf.ms_dtype) return error.InvalidDType;
        if (!op_contract.isByteOffsetAligned(msf, sf.ms_align_bytes)) return error.InvalidShape;
        const ms_cols = sh.msLastDim(ns);
        if (msf.shape[0] != h_dim or msf.shape[1] != ms_cols) return error.InvalidShape;
        return .{
            .w = try op_contract.checkedMulU64(h_dim, w_row_bytes),
            .ms = try op_contract.checkedMulU64(h_dim, ms_cols),
            .ws = ws_elems,
        };
    }
    if (mssdn != null) return error.InvalidShape;
    if (wsdn.dtype != .int8) return error.InvalidDType;
    if (!op_contract.isByteOffsetAligned(wsdn, 16)) return error.InvalidShape;
    if (wsdn.shape[0] != h_dim or wsdn.shape[1] != ns) return error.InvalidShape;
    return .{
        .w = try op_contract.checkedMulU64(h_dim, ns),
        .ms = 0,
        .ws = ws_elems,
    };
}

fn validateMoeUnifiedS1Dims(
    facts: *const op_contract.Facts(MoeUnifiedS1Arg),
    cfg: MoeUnifiedS1Cfg,
) op_contract.Error!op_contract.Need(MoeUnifiedS1Arg, MoeUnifiedS1Dims) {
    _ = try resolveSharedHintSlot(cfg.pack, cfg.shared_format);
    if (cfg.e_dim == 0 or cfg.e_dim > MAX_EXPERTS) return error.InvalidShape;
    if (cfg.k_dim == 0 or (cfg.k_dim % 256) != 0) return error.InvalidShape;
    if (cfg.inter == 0 or cfg.ns == 0) return error.InvalidShape;
    if (cfg.mode == .form2_m1_16 and cfg.pack == .oq4e) return error.InvalidShape;
    // N17: Dense BF16 shared-expert gate (`g_w_bf16`) is unsupported at M = 1 decode; fail closed before launch.
    if (facts.get(.g_w_bf16) != null) return error.InvalidShape;

    switch (cfg.pack) {
        .hint8, .hint4l, .hint2v2_g8m5, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16, .hint3v2_s16d16 => {
            // FWHT-256 epilogue requires 256-multiple INTER and NS <= 16384 (tnx_sign_mask8_lut bound).
            if ((cfg.inter % 256) != 0 or cfg.inter > 16384) return error.InvalidShape;
            if ((cfg.ns % 256) != 0 or cfg.ns > 16384) return error.InvalidShape;
            if (packHintFormat(cfg.pack) != null and (cfg.k_dim % 1024) != 0) return error.InvalidShape;
        },
        .oq4e => {
            // Q4-G64 FAST requires K % 512 == 0, INTER % 8 == 0; Q8-G128 FAST requires K % 256 == 0, NS % 8 == 0.
            if ((cfg.k_dim % 512) != 0) return error.InvalidShape;
            if ((cfg.inter % 8) != 0 or (cfg.ns % 8) != 0) return error.InvalidShape;
        },
    }

    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const indf = facts.get(.inds) orelse return error.InvalidShape;
    const wf = facts.get(.w_q) orelse return error.InvalidShape;
    const require_act_out = (cfg.pack == .oq4e or cfg.need_act_out);
    const af_opt = facts.get(.act_out);
    if (require_act_out and af_opt == null) return error.InvalidShape;

    const m_rows = try op_contract.checkedPosDimU32(xf.shape[0]);
    switch (cfg.mode) {
        .decode_m1 => if (m_rows != 1) return error.InvalidShape,
        .form2_m1_16 => if (m_rows == 0 or m_rows > VERIFY_DISPATCH_MAX_M) return error.InvalidShape,
    }
    if (try op_contract.checkedPosDimU32(xf.shape[1]) != cfg.k_dim) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(xf, 16) or !op_contract.isByteOffsetAligned(indf, 4))
        return error.InvalidShape;

    const n_pairs = m_rows * TOPK;
    if (try op_contract.checkedPosDimU32(indf.shape[0]) < n_pairs) return error.InvalidShape;

    const act_need = try op_contract.checkedMulU64(m_rows, @as(u64, TOPK) * cfg.inter + cfg.ns);
    var elems = std.EnumArray(MoeUnifiedS1Arg, u64).initFill(0);
    elems.set(.x_in, try op_contract.checkedMulU64(m_rows, cfg.k_dim));
    elems.set(.inds, n_pairs);

    if (af_opt) |af| {
        if (!op_contract.isByteOffsetAligned(af, 16)) return error.InvalidShape;
        if (af.ndim == 1) {
            if (@as(u64, try op_contract.checkedPosDimU32(af.shape[0])) < act_need) return error.InvalidShape;
        } else if (af.ndim == 2) {
            const ar = try op_contract.checkedPosDimU32(af.shape[0]);
            const ac = try op_contract.checkedPosDimU32(af.shape[1]);
            if (try op_contract.checkedMulU64(ar, ac) < act_need) return error.InvalidShape;
        } else return error.InvalidShape;
        elems.set(.act_out, act_need);
    }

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
            if (!op_contract.isByteOffsetAligned(wsf, 4)) return error.InvalidShape;
            if (wsf.shape[0] != cfg.e_dim or wsf.shape[1] != nb or wsf.shape[2] != two_inter) return error.InvalidShape;
            const sh_elems = try validateHintSharedS1(wsgu, facts.get(.ms_sgu), wssgu, two_ns, cfg.k_dim, nb, cfg.shared_format);
            elems.set(.w_q, try op_contract.checkedMulU64(try op_contract.checkedMulU64(cfg.e_dim, two_inter), cfg.k_dim));
            elems.set(.w_s, try op_contract.checkedMulU64(try op_contract.checkedMulU64(cfg.e_dim, nb), two_inter));
            elems.set(.w_sgu, sh_elems.w);
            elems.set(.ws_sgu, sh_elems.ws);
        },
        .hint4l, .hint2v2_g8m5, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16, .hint3v2_s16d16 => {
            const fmt = packHintFormat(cfg.pack).?;
            const hf = fmt.facts();
            if (!hf.served_expert_decode) return error.InvalidDType;
            if (wf.dtype != .uint8) return error.InvalidDType;
            if (!op_contract.isByteOffsetAligned(wf, hf.w_align_bytes)) return error.InvalidShape;
            const w_row_bytes = fmt.weightBytesPerRow(cfg.k_dim);
            if (wf.shape[0] != cfg.e_dim or wf.shape[1] != two_inter or wf.shape[2] != w_row_bytes) return error.InvalidShape;
            const msf = facts.get(.w_ms) orelse return error.InvalidShape;
            const wsf = facts.get(.w_s) orelse return error.InvalidShape;
            const wsgu = facts.get(.w_sgu) orelse return error.InvalidShape;
            const wssgu = facts.get(.ws_sgu) orelse return error.InvalidShape;
            const ms_d2: u32 = fmt.msLastDim(cfg.k_dim);
            if (msf.dtype != hf.ms_dtype) return error.InvalidDType;
            if (!op_contract.isByteOffsetAligned(msf, hf.ms_align_bytes)) return error.InvalidShape;
            if (!op_contract.isByteOffsetAligned(wsf, 4)) return error.InvalidShape;
            if (msf.shape[0] != cfg.e_dim or msf.shape[1] != two_inter or msf.shape[2] != ms_d2) return error.InvalidShape;
            if (wsf.shape[0] != cfg.e_dim or wsf.shape[1] != two_inter or wsf.shape[2] != nb) return error.InvalidShape;
            const sh_elems = try validateHintSharedS1(wsgu, facts.get(.ms_sgu), wssgu, two_ns, cfg.k_dim, nb, cfg.shared_format);
            elems.set(.w_q, try op_contract.checkedMulU64(try op_contract.checkedMulU64(cfg.e_dim, two_inter), w_row_bytes));
            elems.set(.w_ms, try op_contract.checkedMulU64(try op_contract.checkedMulU64(cfg.e_dim, two_inter), ms_d2));
            elems.set(.w_s, try op_contract.checkedMulU64(try op_contract.checkedMulU64(cfg.e_dim, two_inter), nb));
            elems.set(.w_sgu, sh_elems.w);
            if (cfg.shared_format != null) elems.set(.ms_sgu, sh_elems.ms);
            elems.set(.ws_sgu, sh_elems.ws);
        },
        .oq4e => {
            if (facts.get(.ms_sgu) != null) return error.InvalidShape;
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
            // oQ4e M = 1 decode strictly requires the quantized Q8-G64 shared-expert gate
            // (`g_w_q`/`g_w_scales`/`g_w_biases`); missing tensors fail closed before launch.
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
            .shared_format = cfg.shared_format,
            .mode = cfg.mode,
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
    fusion_gen.nax_int8_moe_unified_decode_s1_hint4v2_s16d16_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_decode_s1_hint5v2_s16d16_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_decode_s1_hint6v2_s16d16_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_decode_s1_hint3v2_s16d16_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_decode_s1_hint2v2_g8m5_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_decode_s1_hint4v2_s16d16_sh_hint6v2_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_decode_s1_hint3v2_s16d16_sh_hint5v2_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_decode_s1_hint2v2_g8m5_sh_hint4v2_bf16_metal_fn,
};

const MOE_UNIFIED_S1_CONTRACT: op_contract.OpContract(MoeUnifiedS1Arg, Route, MoeUnifiedS1Cfg, MoeUnifiedS1Dims) = .{
    .args = .init(.{
        .x_in = roArg(op_contract.Rank.exact(2), BF16_ONLY, true),
        .inds = roArg(op_contract.Rank.exact(1), U32_ONLY, true),
        .w_q = roArg(op_contract.Rank.exact(3), WQ_DTYPES, true),
        .w_ms = roArg(op_contract.Rank.exact(3), WMS_DTYPES, false),
        .w_s = roArg(op_contract.Rank.exact(3), F32_ONLY, false),
        .w_scales = roArg(op_contract.Rank.exact(3), BF16_ONLY, false),
        .w_biases = roArg(op_contract.Rank.exact(3), BF16_ONLY, false),
        .w_sgu = roArg(op_contract.Rank.exact(2), I8_OR_U8, false),
        .ms_sgu = roArg(op_contract.Rank.exact(2), U8_ONLY, false),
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
        .g_w_bf16 = roArg(op_contract.Rank.range(1, 2), BF16_ONLY, false),
        .gate_out = woArg(op_contract.Rank.exact(1), BF16_ONLY, false),
        .sw_scratch_f32 = woArg(op_contract.Rank.range(1, 2), F32_ONLY, false),
        .act_out = woArg(op_contract.Rank.range(1, 2), BF16_ONLY, false),
    }),
    .kernels = .init(.{ .metal = &S1_KERNELS }),
    .dims = validateMoeUnifiedS1Dims,
};

fn buildS1Facts(spec: MoeUnifiedS1Spec) op_contract.Facts(MoeUnifiedS1Arg) {
    return .init(.{
        .x_in = spec.x_in.facts(),
        .inds = spec.inds.facts(),
        .w_q = spec.w_q.facts(),
        .w_ms = if (spec.w_ms) |t| t.facts() else null,
        .w_s = if (spec.w_s) |t| t.facts() else null,
        .w_scales = if (spec.w_scales) |t| t.facts() else null,
        .w_biases = if (spec.w_biases) |t| t.facts() else null,
        .w_sgu = if (spec.w_sgu) |t| t.facts() else null,
        .ms_sgu = if (spec.ms_sgu) |t| t.facts() else null,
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
        .g_w_bf16 = if (spec.g_w_bf16) |t| t.facts() else null,
        .gate_out = if (spec.gate_out) |t| t.facts() else null,
        .sw_scratch_f32 = if (spec.sw_scratch_f32) |t| t.facts() else null,
        .act_out = if (spec.act_out) |t| t.facts() else null,
    });
}

// =============================================================================
// 1b. Register-Only SLC Mid-FWHT256 (`M = 1..16`, HINT8 & HINT4L ONLY)
// =============================================================================

const MoeUnifiedMidFwhtSpec = struct {
    m_rows: u32,
    inter: u32,
    ns: u32,
    /// `[M * (8 * INTER + NS)]` or `[M * 9, INTER]` f32 (16-byte aligned).
    sw_in: qs.Tensor,
    /// `[M * (8 * INTER + NS)]` or `[M * 9, INTER]` bf16 (16-byte aligned, non-aliasing `sw_in`).
    act_out: qs.Tensor,
};

const MoeUnifiedMidFwhtArg = enum { sw_in, act_out };

const MoeUnifiedMidFwhtCfg = struct {
    m_rows: u32,
    inter: u32,
    ns: u32,
};

const MoeUnifiedMidFwhtDims = struct {
    m_rows: u32,
    inter: u32,
    ns: u32,
};

fn validateMoeUnifiedMidFwhtDims(
    facts: *const op_contract.Facts(MoeUnifiedMidFwhtArg),
    cfg: MoeUnifiedMidFwhtCfg,
) op_contract.Error!op_contract.Need(MoeUnifiedMidFwhtArg, MoeUnifiedMidFwhtDims) {
    if (cfg.m_rows == 0 or cfg.m_rows > VERIFY_DISPATCH_MAX_M) return error.InvalidShape;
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

const MOE_UNIFIED_MID_FWHT_CONTRACT: op_contract.OpContract(MoeUnifiedMidFwhtArg, Route, MoeUnifiedMidFwhtCfg, MoeUnifiedMidFwhtDims) = .{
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
    const vp: g.MoeUnifiedMidFwhtParams = .{ .m_rows = dims.m_rows };
    try enc.setTensorReadOnly(spec.sw_in, comptime bufSlot(root, "sw_in"));
    try enc.setTensor(spec.act_out, comptime bufSlot(root, "act_out"));
    try enc.setValue(g.MoeUnifiedMidFwhtParams, &vp, comptime paramsSlot(root));

    const max_n = @max(dims.inter, dims.ns);
    const grid: [3]u32 = .{ ceilDiv(max_n, g.MID_FWHT_N_TILE), dims.m_rows * (TOPK + 1), 1 };
    const tg: [3]u32 = .{ g.MID_FWHT_TG, 1, 1 };
    try enc.launchThreadgroups(ticket, grid, tg);
    return makeResult(MID_FWHT256_BUNDLE.fn_name_z, grid, tg, pso, g.SMEM_MID_FWHT);
}

fn s1Geometry(pack: Pack, dims: MoeUnifiedS1Dims) struct {
    grid: [3]u32,
    tg: [3]u32,
    tg_threads: u32,
    smem: u32,
} {
    const max_n = @max(dims.inter, dims.ns);
    const n_tile: u32 = switch (pack) {
        .hint4l => g.S1_HINT4L_N_TILE,
        .hint2v2_g8m5, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16, .hint3v2_s16d16 => s1Hint4Cols(pack, dims.m_rows).?,
        .hint8 => g.S1_HINT8_N_TILE,
        .oq4e => g.S1_OQ4E_N_TILE,
    };
    const tg_threads: u32 = switch (pack) {
        .hint4l => g.S1_HINT4L_TG,
        .hint2v2_g8m5, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16, .hint3v2_s16d16 => s1Hint4Cols(pack, dims.m_rows).? * 32,
        .hint8 => g.S1_HINT8_TG,
        .oq4e => g.S1_OQ4E_TG,
    };
    const smem: u32 = switch (pack) {
        .hint8 => g.SMEM_DECODE_S1_HINT8,
        .hint4l => g.SMEM_DECODE_S1_HINT4L,
        .hint2v2_g8m5, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16, .hint3v2_s16d16 => g.SMEM_DECODE_S1_HINT4V2,
        .oq4e => g.SMEM_DECODE_S1_OQ4E,
    };
    if (pack != .oq4e) {
        // Form 2 (`HINT8` & `HINT4L`, `M = 1..16`): adjacent-row 3D grid `(M, n_blocks, TOPK + 1)`.
        return .{
            .grid = .{ dims.m_rows, ceilDiv(max_n, n_tile), TOPK + 1 },
            .tg = .{ 32, tg_threads / 32, 1 },
            .tg_threads = tg_threads,
            .smem = smem,
        };
    }
    return .{
        .grid = .{ ceilDiv(max_n, n_tile) + 1, TOPK + 1, 1 },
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
) DispatchError!DispatchResult {
    const geom = s1Geometry(spec.pack, dims);
    const bundle = try s1BundleFor(spec.pack, spec.shared_format);
    try fc_pipeline.bindChecked(enc, ticket, bundle, pso, fc, geom.tg_threads);

    switch (spec.pack) {
        .hint8 => {
            const root = g.graph_decode_s1_hint8.single;
            comptime assertZeroParams(root);
            try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
            try enc.setTensorReadOnly(spec.inds, comptime bufSlot(root, "inds"));
            try enc.setTensorReadOnly(spec.w_q, comptime bufSlot(root, "w_q"));
            try enc.setTensorReadOnly(spec.w_s.?, comptime bufSlot(root, "w_s"));
            try enc.setTensorReadOnly(spec.w_sgu.?, comptime bufSlot(root, "w_sgu"));
            try enc.setTensorReadOnly(spec.ws_sgu.?, comptime bufSlot(root, "ws_sgu"));
            try enc.setTensor(spec.sw_scratch_f32.?, comptime bufSlot(root, "sw_out"));
        },
        .hint4l, .hint2v2_g8m5, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16, .hint3v2_s16d16 => {
            if (spec.shared_format != null) {
                const root = g.graph_decode_s1_h4_sh6.single;
                comptime assertZeroParams(root);
                try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
                try enc.setTensorReadOnly(spec.inds, comptime bufSlot(root, "inds"));
                try enc.setTensorReadOnly(spec.w_q, comptime bufSlot(root, "w_q"));
                try enc.setTensorReadOnly(spec.w_ms.?, comptime bufSlot(root, "w_ms"));
                try enc.setTensorReadOnly(spec.w_s.?, comptime bufSlot(root, "w_s"));
                try enc.setTensorReadOnly(spec.w_sgu.?, comptime bufSlot(root, "w_sgu"));
                try enc.setTensorReadOnly(spec.ms_sgu.?, comptime bufSlot(root, "ms_sgu"));
                try enc.setTensorReadOnly(spec.ws_sgu.?, comptime bufSlot(root, "ws_sgu"));
                try enc.setTensor(spec.sw_scratch_f32.?, comptime bufSlot(root, "sw_out"));
            } else {
                const root = g.graph_decode_s1_hint4l.single;
                comptime assertZeroParams(root);
                try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
                try enc.setTensorReadOnly(spec.inds, comptime bufSlot(root, "inds"));
                try enc.setTensorReadOnly(spec.w_q, comptime bufSlot(root, "w_q"));
                try enc.setTensorReadOnly(spec.w_ms.?, comptime bufSlot(root, "w_ms"));
                try enc.setTensorReadOnly(spec.w_s.?, comptime bufSlot(root, "w_s"));
                try enc.setTensorReadOnly(spec.w_sgu.?, comptime bufSlot(root, "w_sgu"));
                try enc.setTensorReadOnly(spec.ws_sgu.?, comptime bufSlot(root, "ws_sgu"));
                try enc.setTensor(spec.sw_scratch_f32.?, comptime bufSlot(root, "sw_out"));
            }
        },
        .oq4e => {
            const root = g.graph_decode_s1_oq4e.single;
            comptime assertZeroParams(root);
            try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
            try enc.setTensorReadOnly(spec.inds, comptime bufSlot(root, "inds"));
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
            try enc.setTensor(spec.act_out.?, comptime bufSlot(root, "act_out"));
            try enc.setTensor(spec.gate_out.?, comptime bufSlot(root, "gate_out"));
        },
    }

    try enc.launchThreadgroups(ticket, geom.grid, geom.tg);
    return makeResult(bundle.fn_name_z, geom.grid, geom.tg, pso, geom.smem);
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
        .shared_format = spec.shared_format,
        .mode = .decode_m1,
        .k_dim = spec.k_dim,
        .inter = spec.inter,
        .ns = spec.ns,
        .e_dim = spec.e_dim,
    };
    const v = try op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &facts, cfg);
    const s1_fc = try buildS1FnConstants(.{
        .pack = spec.pack,
        .k_dim = v.dims.k_dim,
        .inter = v.dims.inter,
        .ns = v.dims.ns,
        .e_dim = v.dims.e_dim,
        .m_rows = 1,
    });
    const geom = s1Geometry(spec.pack, v.dims);
    const s1_bundle = try s1BundleFor(spec.pack, spec.shared_format);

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
            .act_out = spec.act_out.?,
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

    const res = try launchS1WithPso(enc, v.ticket(), s1_pso, &s1_fc, spec, v.dims);
    if (spec.pack != .oq4e) {
        enc.memoryBarrierBuffers();
        _ = try launchMidFwhtWithPso(enc, mid_v.ticket(), mid_pso, &mid_fc, mid_spec, mid_v.dims);
    }
    return res;
}

// =============================================================================
// 1c. Unified Fused-Router Stage-1 Decode (`M = 1`) & Form-2 Verify (`M = 1..16`)
// =============================================================================
// Folds exact 0-ULP Router Softmax + Top-8 directly into the register-only 32-lane
// prologue of `MoeUnifiedDecodeS1Core` (`0 B` SMEM, `0` barriers), eliminating the
// standalone 1-TG router dispatch and its trailing barrier across all 3 packs.

pub const MoeUnifiedS1RouterSpec = struct {
    pack: Pack,
    /// Optional HINTv2 trunk shared-expert format (`null` = HINT8 `int8` shared / oQ4e Q8-G128 shared).
    shared_format: ?HintPromptFormat = null,
    k_dim: u32,
    inter: u32,
    ns: u32,
    e_dim: u32,
    /// `[M, K]` bf16 (pre-rotated for HINT8/HINT4L/HINT4v2; plain bf16 for oQ4e; HINT4L/HINT4v2 requires `K % 1024 == 0`).
    x_in: qs.Tensor,
    /// `[M, E]` bf16 router logits (8-byte aligned for `uint2` constant loads).
    r_logits: qs.Tensor,
    /// Output `[M * 8]` or `[M, 8]` u32 top-8 expert indices (single-writer TG writes per token).
    inds: qs.Tensor,
    /// Output `[M * 8]` or `[M, 8]` bf16 normalized top-8 routing weights.
    scores: qs.Tensor,
    /// Routed gate+up weights:
    /// - HINT8         : `[E, 2*INTER, K]` i8
    /// - HINT4L/HINT4v2: `[E, 2*INTER, K/2]` u8
    /// - oQ4e          : `[E, 2*INTER, K/8]` u32
    w_q: qs.Tensor,
    /// HINT4L (`[E, 2*INTER, K/256]` u64) / HINT4v2 (`[E, 2*INTER, K/16]` u8) micro-scales.
    w_ms: ?qs.Tensor = null,
    /// HINT8 (`[E, K/256, 2*INTER]` f32) / HINT4L & HINT4v2 (`[E, 2*INTER, K/256]` f32).
    w_s: ?qs.Tensor = null,
    /// oQ4e only: `[E, 2*INTER, K/64]` bf16 scales & biases.
    w_scales: ?qs.Tensor = null,
    w_biases: ?qs.Tensor = null,
    /// Shared gate+up (`null` = HINT8 `[2*NS, K]` i8, non-null = HINTv2 u8 + `ms_sgu` u8).
    w_sgu: ?qs.Tensor = null,
    ms_sgu: ?qs.Tensor = null,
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
    /// Dense BF16 shared-expert gate is unsupported at `M = 1` decode; fails closed if non-null.
    g_w_bf16: ?qs.Tensor = null,
    /// oQ4e only: folded `shared_expert_gate` output `[1]` bf16.
    gate_out: ?qs.Tensor = null,
    /// HINT8 / HINT4L only: SLC-resident f32 intermediate SwiGLU scratch.
    sw_scratch_f32: ?qs.Tensor = null,
    /// Output activations: flat `[M * (8 * INTER + NS)]` or `[M * 9, INTER]` bf16.
    /// Required for `encodeMoeUnifiedDecodeS1FusedRouter`; optional (`null`) for `encodeMoeUnifiedDecodeS1FusedRouterNoMid`.
    act_out: ?qs.Tensor = null,
};

const MoeUnifiedS1RouterArg = enum {
    x_in,
    r_logits,
    inds,
    scores,
    w_q,
    w_ms,
    w_s,
    w_scales,
    w_biases,
    w_sgu,
    ms_sgu,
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
    g_w_bf16,
    gate_out,
    sw_scratch_f32,
    act_out,
};

fn validateMoeUnifiedS1RouterDims(
    facts: *const op_contract.Facts(MoeUnifiedS1RouterArg),
    cfg: MoeUnifiedS1Cfg,
) op_contract.Error!op_contract.Need(MoeUnifiedS1RouterArg, MoeUnifiedS1Dims) {
    _ = try resolveSharedHintSlot(cfg.pack, cfg.shared_format);
    if (cfg.e_dim < TOPK or cfg.e_dim > MAX_EXPERTS) return error.InvalidShape;
    if (cfg.k_dim == 0 or (cfg.k_dim % 256) != 0) return error.InvalidShape;
    if (cfg.inter == 0 or cfg.ns == 0) return error.InvalidShape;
    if (cfg.mode == .form2_m1_16 and cfg.pack == .oq4e) return error.InvalidShape;
    if (facts.get(.g_w_bf16) != null) return error.InvalidShape;

    switch (cfg.pack) {
        .hint8, .hint4l, .hint2v2_g8m5, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16, .hint3v2_s16d16 => {
            if ((cfg.inter % 256) != 0 or cfg.inter > 16384) return error.InvalidShape;
            if ((cfg.ns % 256) != 0 or cfg.ns > 16384) return error.InvalidShape;
            if (packHintFormat(cfg.pack) != null and (cfg.k_dim % 1024) != 0) return error.InvalidShape;
        },
        .oq4e => {
            if ((cfg.k_dim % 512) != 0) return error.InvalidShape;
            if ((cfg.inter % 8) != 0 or (cfg.ns % 8) != 0) return error.InvalidShape;
        },
    }

    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const rlf = facts.get(.r_logits) orelse return error.InvalidShape;
    const indf = facts.get(.inds) orelse return error.InvalidShape;
    const scf = facts.get(.scores) orelse return error.InvalidShape;
    const wf = facts.get(.w_q) orelse return error.InvalidShape;
    const require_act_out = (cfg.pack == .oq4e or cfg.need_act_out);
    const af_opt = facts.get(.act_out);
    if (require_act_out and af_opt == null) return error.InvalidShape;

    const m_rows = try op_contract.checkedPosDimU32(xf.shape[0]);
    if (m_rows == 0 or m_rows > fusedRouterMaxM(cfg.pack)) return error.InvalidShape;
    switch (cfg.mode) {
        .decode_m1 => if (m_rows != 1) return error.InvalidShape,
        .form2_m1_16 => if (m_rows > VERIFY_DISPATCH_MAX_M) return error.InvalidShape,
    }
    if (try op_contract.checkedPosDimU32(xf.shape[1]) != cfg.k_dim) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(rlf.shape[0]) != m_rows or
        try op_contract.checkedPosDimU32(rlf.shape[1]) != cfg.e_dim) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(xf, 16) or
        !op_contract.isByteOffsetAligned(rlf, 8) or !op_contract.isByteOffsetAligned(indf, 4) or
        !op_contract.isByteOffsetAligned(scf, 2))
        return error.InvalidShape;

    const n_pairs = m_rows * TOPK;
    if (indf.ndim == 1) {
        if (try op_contract.checkedPosDimU32(indf.shape[0]) < n_pairs) return error.InvalidShape;
    } else if (indf.ndim == 2) {
        if (try op_contract.checkedPosDimU32(indf.shape[0]) < m_rows or
            try op_contract.checkedPosDimU32(indf.shape[1]) != TOPK) return error.InvalidShape;
    } else return error.InvalidShape;

    if (scf.ndim == 1) {
        if (try op_contract.checkedPosDimU32(scf.shape[0]) < n_pairs) return error.InvalidShape;
    } else if (scf.ndim == 2) {
        if (try op_contract.checkedPosDimU32(scf.shape[0]) < m_rows or
            try op_contract.checkedPosDimU32(scf.shape[1]) != TOPK) return error.InvalidShape;
    } else return error.InvalidShape;

    const act_need = try op_contract.checkedMulU64(m_rows, @as(u64, TOPK) * cfg.inter + cfg.ns);
    var elems = std.EnumArray(MoeUnifiedS1RouterArg, u64).initFill(0);
    elems.set(.x_in, try op_contract.checkedMulU64(m_rows, cfg.k_dim));
    elems.set(.r_logits, try op_contract.checkedMulU64(m_rows, cfg.e_dim));
    elems.set(.inds, n_pairs);
    elems.set(.scores, n_pairs);

    if (af_opt) |af| {
        if (!op_contract.isByteOffsetAligned(af, 16)) return error.InvalidShape;
        if (af.ndim == 1) {
            if (@as(u64, try op_contract.checkedPosDimU32(af.shape[0])) < act_need) return error.InvalidShape;
        } else if (af.ndim == 2) {
            const ar = try op_contract.checkedPosDimU32(af.shape[0]);
            const ac = try op_contract.checkedPosDimU32(af.shape[1]);
            if (try op_contract.checkedMulU64(ar, ac) < act_need) return error.InvalidShape;
        } else return error.InvalidShape;
        elems.set(.act_out, act_need);
    }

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
            if (!op_contract.isByteOffsetAligned(wsf, 4)) return error.InvalidShape;
            if (wsf.shape[0] != cfg.e_dim or wsf.shape[1] != nb or wsf.shape[2] != two_inter) return error.InvalidShape;
            const sh_elems = try validateHintSharedS1(wsgu, facts.get(.ms_sgu), wssgu, two_ns, cfg.k_dim, nb, cfg.shared_format);
            elems.set(.w_q, try op_contract.checkedMulU64(try op_contract.checkedMulU64(cfg.e_dim, two_inter), cfg.k_dim));
            elems.set(.w_s, try op_contract.checkedMulU64(try op_contract.checkedMulU64(cfg.e_dim, nb), two_inter));
            elems.set(.w_sgu, sh_elems.w);
            elems.set(.ws_sgu, sh_elems.ws);
        },
        .hint4l, .hint2v2_g8m5, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16, .hint3v2_s16d16 => {
            const fmt = packHintFormat(cfg.pack).?;
            const hf = fmt.facts();
            if (!hf.served_expert_decode) return error.InvalidDType;
            if (wf.dtype != .uint8) return error.InvalidDType;
            if (!op_contract.isByteOffsetAligned(wf, hf.w_align_bytes)) return error.InvalidShape;
            const w_row_bytes = fmt.weightBytesPerRow(cfg.k_dim);
            if (wf.shape[0] != cfg.e_dim or wf.shape[1] != two_inter or wf.shape[2] != w_row_bytes) return error.InvalidShape;
            const msf = facts.get(.w_ms) orelse return error.InvalidShape;
            const wsf = facts.get(.w_s) orelse return error.InvalidShape;
            const wsgu = facts.get(.w_sgu) orelse return error.InvalidShape;
            const wssgu = facts.get(.ws_sgu) orelse return error.InvalidShape;
            const ms_d2: u32 = fmt.msLastDim(cfg.k_dim);
            if (msf.dtype != hf.ms_dtype) return error.InvalidDType;
            if (!op_contract.isByteOffsetAligned(msf, hf.ms_align_bytes)) return error.InvalidShape;
            if (!op_contract.isByteOffsetAligned(wsf, 4)) return error.InvalidShape;
            if (msf.shape[0] != cfg.e_dim or msf.shape[1] != two_inter or msf.shape[2] != ms_d2) return error.InvalidShape;
            if (wsf.shape[0] != cfg.e_dim or wsf.shape[1] != two_inter or wsf.shape[2] != nb) return error.InvalidShape;
            const sh_elems = try validateHintSharedS1(wsgu, facts.get(.ms_sgu), wssgu, two_ns, cfg.k_dim, nb, cfg.shared_format);
            elems.set(.w_q, try op_contract.checkedMulU64(try op_contract.checkedMulU64(cfg.e_dim, two_inter), w_row_bytes));
            elems.set(.w_ms, try op_contract.checkedMulU64(try op_contract.checkedMulU64(cfg.e_dim, two_inter), ms_d2));
            elems.set(.w_s, try op_contract.checkedMulU64(try op_contract.checkedMulU64(cfg.e_dim, two_inter), nb));
            elems.set(.w_sgu, sh_elems.w);
            if (cfg.shared_format != null) elems.set(.ms_sgu, sh_elems.ms);
            elems.set(.ws_sgu, sh_elems.ws);
        },
        .oq4e => {
            if (facts.get(.ms_sgu) != null) return error.InvalidShape;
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
            .shared_format = cfg.shared_format,
            .mode = cfg.mode,
            .m_rows = m_rows,
            .k_dim = cfg.k_dim,
            .inter = cfg.inter,
            .ns = cfg.ns,
            .e_dim = cfg.e_dim,
        },
        .elems = elems,
    };
}

const S1_ROUTER_KERNELS = [_][:0]const u8{
    fusion_gen.nax_int8_moe_unified_decode_s1_router_hint8_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_decode_s1_router_hint4l_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_decode_s1_router_oq4e_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_decode_s1_router_hint4v2_s16d16_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_decode_s1_router_hint5v2_s16d16_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_decode_s1_router_hint6v2_s16d16_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_decode_s1_router_hint3v2_s16d16_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_decode_s1_router_hint2v2_g8m5_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_decode_s1_router_hint4v2_s16d16_sh_hint6v2_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_decode_s1_router_hint3v2_s16d16_sh_hint5v2_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_decode_s1_router_hint2v2_g8m5_sh_hint4v2_bf16_metal_fn,
};

const MOE_UNIFIED_S1_ROUTER_CONTRACT: op_contract.OpContract(MoeUnifiedS1RouterArg, Route, MoeUnifiedS1Cfg, MoeUnifiedS1Dims) = .{
    .args = .init(.{
        .x_in = roArg(op_contract.Rank.exact(2), BF16_ONLY, true),
        .r_logits = roArg(op_contract.Rank.exact(2), BF16_ONLY, true),
        .inds = woArg(op_contract.Rank.range(1, 2), U32_ONLY, true),
        .scores = woArg(op_contract.Rank.range(1, 2), BF16_ONLY, true),
        .w_q = roArg(op_contract.Rank.exact(3), WQ_DTYPES, true),
        .w_ms = roArg(op_contract.Rank.exact(3), WMS_DTYPES, false),
        .w_s = roArg(op_contract.Rank.exact(3), F32_ONLY, false),
        .w_scales = roArg(op_contract.Rank.exact(3), BF16_ONLY, false),
        .w_biases = roArg(op_contract.Rank.exact(3), BF16_ONLY, false),
        .w_sgu = roArg(op_contract.Rank.exact(2), I8_OR_U8, false),
        .ms_sgu = roArg(op_contract.Rank.exact(2), U8_ONLY, false),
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
        .g_w_bf16 = roArg(op_contract.Rank.range(1, 2), BF16_ONLY, false),
        .gate_out = woArg(op_contract.Rank.exact(1), BF16_ONLY, false),
        .sw_scratch_f32 = woArg(op_contract.Rank.range(1, 2), F32_ONLY, false),
        .act_out = woArg(op_contract.Rank.range(1, 2), BF16_ONLY, false),
    }),
    .kernels = .init(.{ .metal = &S1_ROUTER_KERNELS }),
    .dims = validateMoeUnifiedS1RouterDims,
};

fn buildS1RouterFacts(spec: MoeUnifiedS1RouterSpec) op_contract.Facts(MoeUnifiedS1RouterArg) {
    return .init(.{
        .x_in = spec.x_in.facts(),
        .r_logits = spec.r_logits.facts(),
        .inds = spec.inds.facts(),
        .scores = spec.scores.facts(),
        .w_q = spec.w_q.facts(),
        .w_ms = if (spec.w_ms) |t| t.facts() else null,
        .w_s = if (spec.w_s) |t| t.facts() else null,
        .w_scales = if (spec.w_scales) |t| t.facts() else null,
        .w_biases = if (spec.w_biases) |t| t.facts() else null,
        .w_sgu = if (spec.w_sgu) |t| t.facts() else null,
        .ms_sgu = if (spec.ms_sgu) |t| t.facts() else null,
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
        .g_w_bf16 = if (spec.g_w_bf16) |t| t.facts() else null,
        .gate_out = if (spec.gate_out) |t| t.facts() else null,
        .sw_scratch_f32 = if (spec.sw_scratch_f32) |t| t.facts() else null,
        .act_out = if (spec.act_out) |t| t.facts() else null,
    });
}

fn launchS1RouterWithPso(
    enc: *qs.Encoder,
    ticket: op_contract.DispatchTicket,
    pso: qs.Pipeline,
    fc: *const qs.FnConstants,
    spec: MoeUnifiedS1RouterSpec,
    dims: MoeUnifiedS1Dims,
) DispatchError!DispatchResult {
    const geom = s1Geometry(spec.pack, dims);
    const bundle = try s1RouterBundleFor(spec.pack, spec.shared_format);
    try fc_pipeline.bindChecked(enc, ticket, bundle, pso, fc, geom.tg_threads);

    switch (spec.pack) {
        .hint8 => {
            const root = g.graph_decode_s1_router_hint8.single;
            comptime assertZeroParams(root);
            try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
            try enc.setTensorReadOnly(spec.r_logits, comptime bufSlot(root, "r_logits"));
            try enc.setTensor(spec.inds, comptime bufSlot(root, "inds"));
            try enc.setTensor(spec.scores, comptime bufSlot(root, "scores"));
            try enc.setTensorReadOnly(spec.w_q, comptime bufSlot(root, "w_q"));
            try enc.setTensorReadOnly(spec.w_s.?, comptime bufSlot(root, "w_s"));
            try enc.setTensorReadOnly(spec.w_sgu.?, comptime bufSlot(root, "w_sgu"));
            try enc.setTensorReadOnly(spec.ws_sgu.?, comptime bufSlot(root, "ws_sgu"));
            try enc.setTensor(spec.sw_scratch_f32.?, comptime bufSlot(root, "sw_out"));
        },
        .hint4l, .hint2v2_g8m5, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16, .hint3v2_s16d16 => {
            if (spec.shared_format != null) {
                const root = g.graph_decode_s1_router_h4_sh6.single;
                comptime assertZeroParams(root);
                try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
                try enc.setTensorReadOnly(spec.r_logits, comptime bufSlot(root, "r_logits"));
                try enc.setTensor(spec.inds, comptime bufSlot(root, "inds"));
                try enc.setTensor(spec.scores, comptime bufSlot(root, "scores"));
                try enc.setTensorReadOnly(spec.w_q, comptime bufSlot(root, "w_q"));
                try enc.setTensorReadOnly(spec.w_ms.?, comptime bufSlot(root, "w_ms"));
                try enc.setTensorReadOnly(spec.w_s.?, comptime bufSlot(root, "w_s"));
                try enc.setTensorReadOnly(spec.w_sgu.?, comptime bufSlot(root, "w_sgu"));
                try enc.setTensorReadOnly(spec.ms_sgu.?, comptime bufSlot(root, "ms_sgu"));
                try enc.setTensorReadOnly(spec.ws_sgu.?, comptime bufSlot(root, "ws_sgu"));
                try enc.setTensor(spec.sw_scratch_f32.?, comptime bufSlot(root, "sw_out"));
            } else {
                const root = g.graph_decode_s1_router_hint4l.single;
                comptime assertZeroParams(root);
                try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
                try enc.setTensorReadOnly(spec.r_logits, comptime bufSlot(root, "r_logits"));
                try enc.setTensor(spec.inds, comptime bufSlot(root, "inds"));
                try enc.setTensor(spec.scores, comptime bufSlot(root, "scores"));
                try enc.setTensorReadOnly(spec.w_q, comptime bufSlot(root, "w_q"));
                try enc.setTensorReadOnly(spec.w_ms.?, comptime bufSlot(root, "w_ms"));
                try enc.setTensorReadOnly(spec.w_s.?, comptime bufSlot(root, "w_s"));
                try enc.setTensorReadOnly(spec.w_sgu.?, comptime bufSlot(root, "w_sgu"));
                try enc.setTensorReadOnly(spec.ws_sgu.?, comptime bufSlot(root, "ws_sgu"));
                try enc.setTensor(spec.sw_scratch_f32.?, comptime bufSlot(root, "sw_out"));
            }
        },
        .oq4e => {
            const root = g.graph_decode_s1_router_oq4e.single;
            comptime assertZeroParams(root);
            try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
            try enc.setTensorReadOnly(spec.r_logits, comptime bufSlot(root, "r_logits"));
            try enc.setTensor(spec.inds, comptime bufSlot(root, "inds"));
            try enc.setTensor(spec.scores, comptime bufSlot(root, "scores"));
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
            try enc.setTensor(spec.act_out.?, comptime bufSlot(root, "act_out"));
            try enc.setTensor(spec.gate_out.?, comptime bufSlot(root, "gate_out"));
        },
    }

    try enc.launchThreadgroups(ticket, geom.grid, geom.tg);
    return makeResult(bundle.fn_name_z, geom.grid, geom.tg, pso, geom.smem);
}

fn encodeMoeUnifiedDecodeS1FusedRouterImpl(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: MoeUnifiedS1RouterSpec,
    run_mid: bool,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts = buildS1RouterFacts(spec);
    const cfg: MoeUnifiedS1Cfg = .{
        .pack = spec.pack,
        .shared_format = spec.shared_format,
        .mode = .decode_m1,
        .k_dim = spec.k_dim,
        .inter = spec.inter,
        .ns = spec.ns,
        .e_dim = spec.e_dim,
        .need_act_out = run_mid,
    };
    const v = try op_contract.validate(&MOE_UNIFIED_S1_ROUTER_CONTRACT, .metal, &facts, cfg);
    const s1_fc = try buildS1FnConstants(.{
        .pack = spec.pack,
        .k_dim = v.dims.k_dim,
        .inter = v.dims.inter,
        .ns = v.dims.ns,
        .e_dim = v.dims.e_dim,
        .m_rows = 1,
    });
    const geom = s1Geometry(spec.pack, v.dims);
    const s1_bundle = try s1RouterBundleFor(spec.pack, spec.shared_format);

    // Strict N4: Validate and compile MidFwht BEFORE launching S1 so any error returns with 0 GPU dispatches.
    var mid_spec: MoeUnifiedMidFwhtSpec = undefined;
    var mid_v: op_contract.Validated(Route, MoeUnifiedMidFwhtDims) = undefined;
    var mid_fc: qs.FnConstants = .none;
    var mid_pso: qs.Pipeline = undefined;
    const do_mid = run_mid and spec.pack != .oq4e;
    if (do_mid) {
        mid_spec = .{
            .m_rows = v.dims.m_rows,
            .inter = v.dims.inter,
            .ns = v.dims.ns,
            .sw_in = spec.sw_scratch_f32.?,
            .act_out = spec.act_out.?,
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
    if (do_mid) {
        mid_pso = try compileAndCheckOccupancy(dev, cache, MID_FWHT256_BUNDLE, &mid_fc, g.MID_FWHT_TG);
    }

    const res = try launchS1RouterWithPso(enc, v.ticket(), s1_pso, &s1_fc, spec, v.dims);
    if (do_mid) {
        enc.memoryBarrierBuffers();
        _ = try launchMidFwhtWithPso(enc, mid_v.ticket(), mid_pso, &mid_fc, mid_spec, mid_v.dims);
    }
    return res;
}

/// Encode `M = 1` unified MoE Stage-1 with folded exact 0-ULP Router Softmax + Top-8 prologue
/// (and MidFwht256 with internal barrier for HINT8/HINT4L).
/// Eliminates the standalone 1-TG router dispatch and its barrier across all 3 packs.
///
/// Caller barrier contract: issue `enc.memoryBarrierBuffers()` after
/// `encodeMoeUnifiedDecodeS1FusedRouter` before calling `encodeMoeUnifiedDecodeS2`.
pub fn encodeMoeUnifiedDecodeS1FusedRouter(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: MoeUnifiedS1RouterSpec,
) DispatchError!DispatchResult {
    return encodeMoeUnifiedDecodeS1FusedRouterImpl(dev, cache, enc, spec, true);
}

/// Encode `M = 1` unified MoE Stage-1 with folded Router ONLY (skips `MidFwht256` and does not
/// require `act_out`) for direct consumption by `encodeMoeUnifiedDecodeS2MidFused`.
/// Fails closed via `validateS2MidFusedShape` on any unserved pack, shared format, or shape.
///
/// Caller barrier contract: issue `enc.memoryBarrierBuffers()` after
/// `encodeMoeUnifiedDecodeS1FusedRouterNoMid` before calling `encodeMoeUnifiedDecodeS2MidFused`.
pub fn encodeMoeUnifiedDecodeS1FusedRouterNoMid(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: MoeUnifiedS1RouterSpec,
) DispatchError!DispatchResult {
    try validateS2MidFusedShape(spec.pack, spec.shared_format, 1, spec.inter, spec.ns);
    return encodeMoeUnifiedDecodeS1FusedRouterImpl(dev, cache, enc, spec, false);
}

// =============================================================================
// 2. Unified Stage-2 Decode (`M = 1`) & Form-2 Verify (`M = 1..16`) Contract
// =============================================================================

pub const MoeUnifiedS2Spec = struct {
    pack: Pack,
    /// Optional HINTv2 trunk shared-expert format (`null` = HINT8 `int8` shared / oQ4e Q8-G128 shared).
    shared_format: ?HintPromptFormat = null,
    h_dim: u32,
    inter: u32,
    ns: u32,
    e_dim: u32,
    /// S1 output activations `[M * (8 * INTER + NS)]` or `[M * 9, INTER]` bf16.
    act_in: qs.Tensor,
    /// `[M * 8]` u32 routed expert indices.
    inds: qs.Tensor,
    /// `[M * 8]` bf16 routing scores.
    scores: qs.Tensor,
    /// `[M]` bf16 shared-expert sigmoid gate logits.
    gate: qs.Tensor,
    /// Routed down weights:
    /// - HINT8         : `[E, H, INTER]` i8
    /// - HINT4L/HINT4v2: `[E, H, INTER/2]` u8
    /// - oQ4e          : `[E, H, INTER/8]` u32
    w_q: qs.Tensor,
    /// HINT4L (`[E, H, INTER/256]` u64) / HINT4v2 (`[E, H, INTER/16]` u8) micro-scales.
    w_ms: ?qs.Tensor = null,
    /// HINT8 (`[E, INTER/256, H]` f32) / HINT4L & HINT4v2 (`[E, H, INTER/256]` f32).
    w_s: ?qs.Tensor = null,
    /// oQ4e only: `[E, H, INTER/64]` bf16 scales & biases.
    w_scales: ?qs.Tensor = null,
    w_biases: ?qs.Tensor = null,
    /// Shared down (`null` = HINT8 `[H, NS]` i8, non-null = HINTv2 u8 + `ms_sdn` u8).
    w_sdn: ?qs.Tensor = null,
    ms_sdn: ?qs.Tensor = null,
    ws_sdn: ?qs.Tensor = null,
    /// oQ4e shared down: `[H, NS/4]` u32 + `[H, NS/128]` bf16.
    sd_w_q: ?qs.Tensor = null,
    sd_w_scales: ?qs.Tensor = null,
    sd_w_biases: ?qs.Tensor = null,
    /// Output `[M, H]` bf16.
    out: qs.Tensor,
};

const MoeUnifiedS2Arg = enum {
    act_in,
    inds,
    scores,
    gate,
    w_q,
    w_ms,
    w_s,
    w_scales,
    w_biases,
    w_sdn,
    ms_sdn,
    ws_sdn,
    sd_w_q,
    sd_w_scales,
    sd_w_biases,
    out,
};

const MoeUnifiedS2Mode = enum(u8) {
    decode_m1,
    form2_m1_16,
};

const MoeUnifiedS2Cfg = struct {
    pack: Pack,
    shared_format: ?HintPromptFormat = null,
    mode: MoeUnifiedS2Mode,
    h_dim: u32,
    inter: u32,
    ns: u32,
    e_dim: u32,
};

const MoeUnifiedS2Dims = struct {
    pack: Pack,
    shared_format: ?HintPromptFormat = null,
    mode: MoeUnifiedS2Mode,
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
    _ = try resolveSharedHintSlot(cfg.pack, cfg.shared_format);
    if (cfg.e_dim == 0 or cfg.e_dim > MAX_EXPERTS) return error.InvalidShape;
    if (cfg.h_dim == 0 or cfg.inter == 0 or cfg.ns == 0) return error.InvalidShape;
    if (cfg.mode == .form2_m1_16 and cfg.pack == .oq4e) return error.InvalidShape;

    switch (cfg.pack) {
        .hint8, .hint4l, .hint2v2_g8m5, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16, .hint3v2_s16d16 => {
            if ((cfg.h_dim % 8) != 0 or (cfg.inter % 256) != 0 or (cfg.ns % 256) != 0) return error.InvalidShape;
        },
        .oq4e => {
            if ((cfg.h_dim % 2) != 0 or (cfg.inter % 512) != 0 or (cfg.ns % 256) != 0) return error.InvalidShape;
        },
    }

    const af = facts.get(.act_in) orelse return error.InvalidShape;
    const indf = facts.get(.inds) orelse return error.InvalidShape;
    const scf = facts.get(.scores) orelse return error.InvalidShape;
    const gf = facts.get(.gate) orelse return error.InvalidShape;
    const wf = facts.get(.w_q) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;

    const m_rows = try op_contract.checkedPosDimU32(of.shape[0]);
    switch (cfg.mode) {
        .decode_m1 => if (m_rows != 1) return error.InvalidShape,
        .form2_m1_16 => if (m_rows == 0 or m_rows > VERIFY_DISPATCH_MAX_M) return error.InvalidShape,
    }
    if (try op_contract.checkedPosDimU32(of.shape[1]) != cfg.h_dim) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(af, 16) or !op_contract.isByteOffsetAligned(of, 4) or !op_contract.isByteOffsetAligned(indf, 4))
        return error.InvalidShape;

    const n_pairs = m_rows * TOPK;
    if (try op_contract.checkedPosDimU32(indf.shape[0]) < n_pairs) return error.InvalidShape;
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
    elems.set(.inds, n_pairs);
    elems.set(.scores, n_pairs);
    elems.set(.gate, m_rows);
    elems.set(.out, try op_contract.checkedMulU64(m_rows, cfg.h_dim));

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
            if (!op_contract.isByteOffsetAligned(wsf, 4)) return error.InvalidShape;
            if (wsf.shape[0] != cfg.e_dim or wsf.shape[1] != nb or wsf.shape[2] != cfg.h_dim) return error.InvalidShape;
            const sh_elems = try validateHintSharedS2(wsdn, facts.get(.ms_sdn), wssdn, cfg.h_dim, cfg.ns, nb_s, cfg.shared_format);
            elems.set(.w_q, try op_contract.checkedMulU64(try op_contract.checkedMulU64(cfg.e_dim, cfg.h_dim), cfg.inter));
            elems.set(.w_s, try op_contract.checkedMulU64(try op_contract.checkedMulU64(cfg.e_dim, nb), cfg.h_dim));
            elems.set(.w_sdn, sh_elems.w);
            elems.set(.ws_sdn, sh_elems.ws);
        },
        .hint4l, .hint2v2_g8m5, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16, .hint3v2_s16d16 => {
            const fmt = packHintFormat(cfg.pack).?;
            const hf = fmt.facts();
            if (!hf.served_expert_decode) return error.InvalidDType;
            if (wf.dtype != .uint8) return error.InvalidDType;
            if (!op_contract.isByteOffsetAligned(wf, hf.s2_w_align_bytes)) return error.InvalidShape;
            const w_row_bytes = fmt.weightBytesPerRow(cfg.inter);
            if (wf.shape[0] != cfg.e_dim or wf.shape[1] != cfg.h_dim or wf.shape[2] != w_row_bytes) return error.InvalidShape;
            const msf = facts.get(.w_ms) orelse return error.InvalidShape;
            const wsf = facts.get(.w_s) orelse return error.InvalidShape;
            const wsdn = facts.get(.w_sdn) orelse return error.InvalidShape;
            const wssdn = facts.get(.ws_sdn) orelse return error.InvalidShape;
            const ms_d2: u32 = fmt.msLastDim(cfg.inter);
            if (msf.dtype != hf.ms_dtype) return error.InvalidDType;
            if (!op_contract.isByteOffsetAligned(msf, hf.ms_align_bytes)) return error.InvalidShape;
            if (!op_contract.isByteOffsetAligned(wsf, 4)) return error.InvalidShape;
            if (msf.shape[0] != cfg.e_dim or msf.shape[1] != cfg.h_dim or msf.shape[2] != ms_d2) return error.InvalidShape;
            if (wsf.shape[0] != cfg.e_dim or wsf.shape[1] != cfg.h_dim or wsf.shape[2] != nb) return error.InvalidShape;
            const sh_elems = try validateHintSharedS2(wsdn, facts.get(.ms_sdn), wssdn, cfg.h_dim, cfg.ns, nb_s, cfg.shared_format);
            elems.set(.w_q, try op_contract.checkedMulU64(try op_contract.checkedMulU64(cfg.e_dim, cfg.h_dim), w_row_bytes));
            elems.set(.w_ms, try op_contract.checkedMulU64(try op_contract.checkedMulU64(cfg.e_dim, cfg.h_dim), ms_d2));
            elems.set(.w_s, try op_contract.checkedMulU64(try op_contract.checkedMulU64(cfg.e_dim, cfg.h_dim), nb));
            elems.set(.w_sdn, sh_elems.w);
            if (cfg.shared_format != null) elems.set(.ms_sdn, sh_elems.ms);
            elems.set(.ws_sdn, sh_elems.ws);
        },
        .oq4e => {
            if (facts.get(.ms_sdn) != null) return error.InvalidShape;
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
            .shared_format = cfg.shared_format,
            .mode = cfg.mode,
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
    fusion_gen.nax_int8_moe_unified_decode_s2_hint4v2_s16d16_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_decode_s2_hint5v2_s16d16_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_decode_s2_hint6v2_s16d16_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_decode_s2_hint3v2_s16d16_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_decode_s2_hint2v2_g8m5_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_decode_s2_hint4v2_s16d16_sh_hint6v2_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_decode_s2_hint3v2_s16d16_sh_hint5v2_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_decode_s2_hint2v2_g8m5_sh_hint4v2_bf16_metal_fn,
};

const MOE_UNIFIED_S2_CONTRACT: op_contract.OpContract(MoeUnifiedS2Arg, Route, MoeUnifiedS2Cfg, MoeUnifiedS2Dims) = .{
    .args = .init(.{
        .act_in = roArg(op_contract.Rank.range(1, 2), BF16_ONLY, true),
        .inds = roArg(op_contract.Rank.exact(1), U32_ONLY, true),
        .scores = roArg(op_contract.Rank.exact(1), BF16_ONLY, true),
        .gate = roArg(op_contract.Rank.exact(1), BF16_ONLY, true),
        .w_q = roArg(op_contract.Rank.exact(3), WQ_DTYPES, true),
        .w_ms = roArg(op_contract.Rank.exact(3), WMS_DTYPES, false),
        .w_s = roArg(op_contract.Rank.exact(3), F32_ONLY, false),
        .w_scales = roArg(op_contract.Rank.exact(3), BF16_ONLY, false),
        .w_biases = roArg(op_contract.Rank.exact(3), BF16_ONLY, false),
        .w_sdn = roArg(op_contract.Rank.exact(2), I8_OR_U8, false),
        .ms_sdn = roArg(op_contract.Rank.exact(2), U8_ONLY, false),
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
        .inds = spec.inds.facts(),
        .scores = spec.scores.facts(),
        .gate = spec.gate.facts(),
        .w_q = spec.w_q.facts(),
        .w_ms = if (spec.w_ms) |t| t.facts() else null,
        .w_s = if (spec.w_s) |t| t.facts() else null,
        .w_scales = if (spec.w_scales) |t| t.facts() else null,
        .w_biases = if (spec.w_biases) |t| t.facts() else null,
        .w_sdn = if (spec.w_sdn) |t| t.facts() else null,
        .ms_sdn = if (spec.ms_sdn) |t| t.facts() else null,
        .ws_sdn = if (spec.ws_sdn) |t| t.facts() else null,
        .sd_w_q = if (spec.sd_w_q) |t| t.facts() else null,
        .sd_w_scales = if (spec.sd_w_scales) |t| t.facts() else null,
        .sd_w_biases = if (spec.sd_w_biases) |t| t.facts() else null,
        .out = spec.out.facts(),
    });
}

fn s2Geometry(pack: Pack, dims: MoeUnifiedS2Dims) struct {
    grid: [3]u32,
    tg: [3]u32,
    tg_threads: u32,
    smem: u32,
} {
    if (pack != .oq4e) {
        // Form 2 (`HINT8` & `HINT4L`, `M = 1..16`): adjacent-row 2D grid `(M, ceilDiv(H, 8), 1)`.
        const tg_threads: u32 = if (pack == .hint8) g.S2_HINT8_DECODE_TG else g.S2_HINT4L_DECODE_TG;
        const smem: u32 = switch (pack) {
            .hint8 => g.SMEM_DECODE_S2_HINT8,
            .hint4l => g.SMEM_DECODE_S2_HINT4L,
            .hint2v2_g8m5, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16, .hint3v2_s16d16 => g.SMEM_DECODE_S2_HINT4V2,
            .oq4e => unreachable,
        };
        return .{
            .grid = .{ dims.m_rows, ceilDiv(dims.h_dim, g.S2_HINT8_COLS_PER_TG), 1 },
            .tg = .{ 32, tg_threads / 32, 1 },
            .tg_threads = tg_threads,
            .smem = smem,
        };
    }
    return .{
        .grid = .{ ceilDiv(dims.h_dim, g.S2_OQ4E_COLS_PER_TG), 1, 1 },
        .tg = .{ 32, g.S2_OQ4E_TG / 32, 1 },
        .tg_threads = g.S2_OQ4E_TG,
        .smem = g.SMEM_DECODE_S2_OQ4E,
    };
}

fn launchS2WithPso(
    enc: *qs.Encoder,
    ticket: op_contract.DispatchTicket,
    pso: qs.Pipeline,
    fc: *const qs.FnConstants,
    spec: MoeUnifiedS2Spec,
    dims: MoeUnifiedS2Dims,
) DispatchError!DispatchResult {
    const geom = s2Geometry(spec.pack, dims);
    const bundle = try s2BundleFor(spec.pack, spec.shared_format);
    try fc_pipeline.bindChecked(enc, ticket, bundle, pso, fc, geom.tg_threads);

    switch (spec.pack) {
        .hint8 => {
            const root = g.graph_decode_s2_hint8.single;
            comptime assertZeroParams(root);
            try enc.setTensorReadOnly(spec.act_in, comptime bufSlot(root, "act_in"));
            try enc.setTensorReadOnly(spec.inds, comptime bufSlot(root, "inds"));
            try enc.setTensorReadOnly(spec.scores, comptime bufSlot(root, "scores"));
            try enc.setTensorReadOnly(spec.gate, comptime bufSlot(root, "gate"));
            try enc.setTensorReadOnly(spec.w_q, comptime bufSlot(root, "w_q"));
            try enc.setTensorReadOnly(spec.w_s.?, comptime bufSlot(root, "w_s"));
            try enc.setTensorReadOnly(spec.w_sdn.?, comptime bufSlot(root, "w_sdn"));
            try enc.setTensorReadOnly(spec.ws_sdn.?, comptime bufSlot(root, "ws_sdn"));
            try enc.setTensor(spec.out, comptime bufSlot(root, "out"));
        },
        .hint4l, .hint2v2_g8m5, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16, .hint3v2_s16d16 => {
            if (spec.shared_format != null) {
                const root = g.graph_decode_s2_h4_sh6.single;
                comptime assertZeroParams(root);
                try enc.setTensorReadOnly(spec.act_in, comptime bufSlot(root, "act_in"));
                try enc.setTensorReadOnly(spec.inds, comptime bufSlot(root, "inds"));
                try enc.setTensorReadOnly(spec.scores, comptime bufSlot(root, "scores"));
                try enc.setTensorReadOnly(spec.gate, comptime bufSlot(root, "gate"));
                try enc.setTensorReadOnly(spec.w_q, comptime bufSlot(root, "w_q"));
                try enc.setTensorReadOnly(spec.w_ms.?, comptime bufSlot(root, "w_ms"));
                try enc.setTensorReadOnly(spec.w_s.?, comptime bufSlot(root, "w_s"));
                try enc.setTensorReadOnly(spec.w_sdn.?, comptime bufSlot(root, "w_sdn"));
                try enc.setTensorReadOnly(spec.ms_sdn.?, comptime bufSlot(root, "ms_sdn"));
                try enc.setTensorReadOnly(spec.ws_sdn.?, comptime bufSlot(root, "ws_sdn"));
                try enc.setTensor(spec.out, comptime bufSlot(root, "out"));
            } else {
                const root = g.graph_decode_s2_hint4l.single;
                comptime assertZeroParams(root);
                try enc.setTensorReadOnly(spec.act_in, comptime bufSlot(root, "act_in"));
                try enc.setTensorReadOnly(spec.inds, comptime bufSlot(root, "inds"));
                try enc.setTensorReadOnly(spec.scores, comptime bufSlot(root, "scores"));
                try enc.setTensorReadOnly(spec.gate, comptime bufSlot(root, "gate"));
                try enc.setTensorReadOnly(spec.w_q, comptime bufSlot(root, "w_q"));
                try enc.setTensorReadOnly(spec.w_ms.?, comptime bufSlot(root, "w_ms"));
                try enc.setTensorReadOnly(spec.w_s.?, comptime bufSlot(root, "w_s"));
                try enc.setTensorReadOnly(spec.w_sdn.?, comptime bufSlot(root, "w_sdn"));
                try enc.setTensorReadOnly(spec.ws_sdn.?, comptime bufSlot(root, "ws_sdn"));
                try enc.setTensor(spec.out, comptime bufSlot(root, "out"));
            }
        },
        .oq4e => {
            const root = g.graph_decode_s2_oq4e.single;
            comptime assertZeroParams(root);
            try enc.setTensorReadOnly(spec.act_in, comptime bufSlot(root, "act_in"));
            try enc.setTensorReadOnly(spec.inds, comptime bufSlot(root, "inds"));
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
    return makeResult(bundle.fn_name_z, geom.grid, geom.tg, pso, geom.smem);
}

/// Encode `M = 1` unified MoE Stage-2 (fused Routed+Shared Down + Weighted Sum + Sigmoid Gate).
/// Caller barrier contract: issue `enc.memoryBarrierBuffers()` after `encodeMoeUnifiedDecodeS1`
/// before calling `encodeMoeUnifiedDecodeS2`.
pub fn encodeMoeUnifiedDecodeS2(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: MoeUnifiedS2Spec) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts = buildS2Facts(spec);
    const cfg: MoeUnifiedS2Cfg = .{
        .pack = spec.pack,
        .shared_format = spec.shared_format,
        .mode = .decode_m1,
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
        .bind_m = (spec.pack != .oq4e),
    });
    const geom = s2Geometry(spec.pack, v.dims);
    const bundle = try s2BundleFor(spec.pack, spec.shared_format);
    const pso = try compileAndCheckOccupancy(dev, cache, bundle, &fc, geom.tg_threads);
    return launchS2WithPso(enc, v.ticket(), pso, &fc, spec, v.dims);
}

pub const MoeUnifiedS2MidFusedSpec = struct {
    pack: Pack,
    shared_format: ?HintPromptFormat = null,
    h_dim: u32,
    inter: u32,
    ns: u32,
    e_dim: u32,
    /// F32 SwiGLU intermediate from `encodeMoeUnifiedDecodeS1FusedRouterNoMid`: `[>= 8*INTER + NS]`.
    sw_in: qs.Tensor,
    /// `[>= 8]` u32 routed expert indices.
    inds: qs.Tensor,
    /// `[>= 8]` bf16 routing scores.
    scores: qs.Tensor,
    /// `[>= 1]` bf16 shared-expert sigmoid gate logit.
    gate: qs.Tensor,
    /// HINTv2 routed down weights, as in `MoeUnifiedS2Spec`.
    w_q: qs.Tensor,
    w_ms: qs.Tensor,
    w_s: qs.Tensor,
    /// Shared down weights: HINT8 `[H, NS]` i8, or HINTv2 u8 + `ms_sdn` u8 when `shared_format` is set;
    /// `ws_sdn` `[NS/256, H]` f32.
    w_sdn: qs.Tensor,
    ms_sdn: ?qs.Tensor = null,
    ws_sdn: qs.Tensor,
    /// Output `[1, H]` bf16.
    out: qs.Tensor,
};

const S2_MID_FUSED_KERNELS = [_][:0]const u8{
    fusion_gen.nax_int8_moe_unified_decode_s2_mid_hint4v2_s16d16_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_decode_s2_mid_hint4v2_s16d16_sh_hint6v2_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_decode_s2_mid_hint3v2_s16d16_sh_hint5v2_bf16_metal_fn,
    fusion_gen.nax_int8_moe_unified_decode_s2_mid_hint2v2_g8m5_sh_hint4v2_bf16_metal_fn,
};

const MOE_UNIFIED_S2_MID_FUSED_CONTRACT: op_contract.OpContract(MoeUnifiedS2Arg, Route, MoeUnifiedS2Cfg, MoeUnifiedS2Dims) = .{
    .args = .init(.{
        .act_in = roArg(op_contract.Rank.range(1, 2), F32_ONLY, true),
        .inds = roArg(op_contract.Rank.exact(1), U32_ONLY, true),
        .scores = roArg(op_contract.Rank.exact(1), BF16_ONLY, true),
        .gate = roArg(op_contract.Rank.exact(1), BF16_ONLY, true),
        .w_q = roArg(op_contract.Rank.exact(3), op_contract.DTypeSet.only(.uint8), true),
        .w_ms = roArg(op_contract.Rank.exact(3), U8_ONLY, true),
        .w_s = roArg(op_contract.Rank.exact(3), F32_ONLY, true),
        .w_scales = roArg(op_contract.Rank.exact(3), BF16_ONLY, false),
        .w_biases = roArg(op_contract.Rank.exact(3), BF16_ONLY, false),
        .w_sdn = roArg(op_contract.Rank.exact(2), I8_OR_U8, true),
        .ms_sdn = roArg(op_contract.Rank.exact(2), U8_ONLY, false),
        .ws_sdn = roArg(op_contract.Rank.exact(2), F32_ONLY, true),
        .sd_w_q = roArg(op_contract.Rank.exact(2), U32_ONLY, false),
        .sd_w_scales = roArg(op_contract.Rank.exact(2), BF16_ONLY, false),
        .sd_w_biases = roArg(op_contract.Rank.exact(2), BF16_ONLY, false),
        .out = woArg(op_contract.Rank.exact(2), BF16_ONLY, true),
    }),
    .kernels = .init(.{ .metal = &S2_MID_FUSED_KERNELS }),
    .dims = validateMoeUnifiedS2Dims,
};

fn launchS2MidFusedWithPso(
    enc: *qs.Encoder,
    ticket: op_contract.DispatchTicket,
    pso: qs.Pipeline,
    fc: *const qs.FnConstants,
    sw_in: qs.Tensor,
    inds: qs.Tensor,
    scores: qs.Tensor,
    gate: qs.Tensor,
    w_q: qs.Tensor,
    w_ms: qs.Tensor,
    w_s: qs.Tensor,
    w_sdn: qs.Tensor,
    ms_sdn: ?qs.Tensor,
    ws_sdn: qs.Tensor,
    out: qs.Tensor,
    dims: MoeUnifiedS2Dims,
) DispatchError!DispatchResult {
    const bundle = try s2MidFusedBundleFor(dims.pack, dims.shared_format);
    const grid: [3]u32 = .{ dims.m_rows, ceilDiv(dims.h_dim, g.S2_HINT4L_DECODE_COLS_PER_TG), 1 };
    const tg: [3]u32 = .{ 32, g.S2_HINT4L_DECODE_TG / 32, 1 };
    try fc_pipeline.bindChecked(enc, ticket, bundle, pso, fc, g.S2_HINT4L_DECODE_TG);

    if (dims.shared_format != null) {
        const root = g.graph_decode_s2_mid_h4_sh6.single;
        comptime assertZeroParams(root);
        try enc.setTensorReadOnly(sw_in, comptime bufSlot(root, "act_in"));
        try enc.setTensorReadOnly(inds, comptime bufSlot(root, "inds"));
        try enc.setTensorReadOnly(scores, comptime bufSlot(root, "scores"));
        try enc.setTensorReadOnly(gate, comptime bufSlot(root, "gate"));
        try enc.setTensorReadOnly(w_q, comptime bufSlot(root, "w_q"));
        try enc.setTensorReadOnly(w_ms, comptime bufSlot(root, "w_ms"));
        try enc.setTensorReadOnly(w_s, comptime bufSlot(root, "w_s"));
        try enc.setTensorReadOnly(w_sdn, comptime bufSlot(root, "w_sdn"));
        try enc.setTensorReadOnly(ms_sdn orelse return error.InvalidShape, comptime bufSlot(root, "ms_sdn"));
        try enc.setTensorReadOnly(ws_sdn, comptime bufSlot(root, "ws_sdn"));
        try enc.setTensor(out, comptime bufSlot(root, "out"));
    } else {
        const root = g.graph_decode_s2_mid_hint4v2_s16d16.single;
        comptime assertZeroParams(root);
        try enc.setTensorReadOnly(sw_in, comptime bufSlot(root, "act_in"));
        try enc.setTensorReadOnly(inds, comptime bufSlot(root, "inds"));
        try enc.setTensorReadOnly(scores, comptime bufSlot(root, "scores"));
        try enc.setTensorReadOnly(gate, comptime bufSlot(root, "gate"));
        try enc.setTensorReadOnly(w_q, comptime bufSlot(root, "w_q"));
        try enc.setTensorReadOnly(w_ms, comptime bufSlot(root, "w_ms"));
        try enc.setTensorReadOnly(w_s, comptime bufSlot(root, "w_s"));
        try enc.setTensorReadOnly(w_sdn, comptime bufSlot(root, "w_sdn"));
        try enc.setTensorReadOnly(ws_sdn, comptime bufSlot(root, "ws_sdn"));
        try enc.setTensor(out, comptime bufSlot(root, "out"));
    }
    try enc.launchThreadgroups(ticket, grid, tg);
    return makeResult(bundle.fn_name_z, grid, tg, pso, g.SMEM_DECODE_S2_MID_FUSED);
}

/// Encode `M = 1` unified MoE Stage-2 with `MidFwht256` fused into the threadgroup prologue
/// (eliminating the standalone `MidFwht256` dispatch and its trailing barrier).
/// Fails closed via `validateS2MidFusedShape` on any unserved pack, shared format, or shape.
///
/// Caller barrier contract: issue `enc.memoryBarrierBuffers()` after
/// `encodeMoeUnifiedDecodeS1FusedRouterNoMid` before calling `encodeMoeUnifiedDecodeS2MidFused`.
pub fn encodeMoeUnifiedDecodeS2MidFused(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: MoeUnifiedS2MidFusedSpec,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    try validateS2MidFusedShape(spec.pack, spec.shared_format, 1, spec.inter, spec.ns);
    const facts: op_contract.Facts(MoeUnifiedS2Arg) = .init(.{
        .act_in = spec.sw_in.facts(),
        .inds = spec.inds.facts(),
        .scores = spec.scores.facts(),
        .gate = spec.gate.facts(),
        .w_q = spec.w_q.facts(),
        .w_ms = spec.w_ms.facts(),
        .w_s = spec.w_s.facts(),
        .w_scales = null,
        .w_biases = null,
        .w_sdn = spec.w_sdn.facts(),
        .ms_sdn = if (spec.ms_sdn) |t| t.facts() else null,
        .ws_sdn = spec.ws_sdn.facts(),
        .sd_w_q = null,
        .sd_w_scales = null,
        .sd_w_biases = null,
        .out = spec.out.facts(),
    });
    const cfg: MoeUnifiedS2Cfg = .{
        .pack = spec.pack,
        .shared_format = spec.shared_format,
        .mode = .decode_m1,
        .h_dim = spec.h_dim,
        .inter = spec.inter,
        .ns = spec.ns,
        .e_dim = spec.e_dim,
    };
    const v = try op_contract.validate(&MOE_UNIFIED_S2_MID_FUSED_CONTRACT, .metal, &facts, cfg);
    const fc = try buildS2FnConstants(.{
        .h_dim = v.dims.h_dim,
        .inter = v.dims.inter,
        .ns = v.dims.ns,
        .e_dim = v.dims.e_dim,
        .m_rows = 1,
        .bind_m = true,
    });
    const pso = try requireAndCheckOccupancy(dev, cache, try s2MidFusedBundleFor(spec.pack, spec.shared_format), &fc, g.S2_HINT4L_DECODE_TG);
    return launchS2MidFusedWithPso(
        enc,
        v.ticket(),
        pso,
        &fc,
        spec.sw_in,
        spec.inds,
        spec.scores,
        spec.gate,
        spec.w_q,
        spec.w_ms,
        spec.w_s,
        spec.w_sdn,
        spec.ms_sdn,
        spec.ws_sdn,
        spec.out,
        v.dims,
    );
}

// =============================================================================
// 3. Single-Owner Unified Verify Dispatch (`M = 2..16`)
// =============================================================================

/// Minimum BF16 element count for `act_scratch` in `encodeMoeUnifiedVerify`.
pub fn verifyActScratchElems(pack: Pack, m_rows: u32, inter: u32, ns: u32) u64 {
    const per_tok: u64 = @as(u64, TOPK) * inter + ns + @as(u64, if (pack == .oq4e) 1 else 0);
    return @as(u64, m_rows) * per_tok;
}

/// Pack- and policy-aware BF16 `act_scratch` element count: returns `0` when `useFusedMidS2`
/// selects the S2-fused `MidFwht256` path (no device `act_out` tensor needed), else `verifyActScratchElems`.
pub fn verifyActScratchElemsForPack(pack: Pack, shared_format: ?HintPromptFormat, m_rows: u32, inter: u32, ns: u32) u64 {
    if (useFusedMidS2(pack, shared_format, m_rows, inter, ns)) return 0;
    return verifyActScratchElems(pack, m_rows, inter, ns);
}

/// Minimum F32 element count for `sw_scratch_f32` in `encodeMoeUnifiedVerify`.
pub fn verifySwScratchElems(pack: Pack, m_rows: u32, inter: u32, ns: u32) u64 {
    if (pack == .oq4e) return 0;
    return @as(u64, m_rows) * (@as(u64, TOPK) * inter + ns);
}

pub const MoeUnifiedVerifySpec = struct {
    pack: Pack,
    /// Optional HINTv2 trunk shared-expert format (`null` = HINT8 `int8` shared / oQ4e Q8-G128 shared).
    shared_format: ?HintPromptFormat = null,
    /// Number of verify tokens (`2..16`).
    m_rows: u32,
    k_dim: u32,
    h_dim: u32,
    inter: u32,
    ns: u32,
    e_dim: u32,
    /// `[>= M, K]` bf16 (pre-rotated for HINT8/HINT4L; plain bf16 for oQ4e).
    x_in: qs.Tensor,
    /// Optional `[>= M, E]` bf16 router logits for Form-2 HINT8/HINT4L fused-router S1 prologue.
    /// When non-null (HINT8/HINT4L only), S1 computes exact 0-ULP router softmax + top-8 inline
    /// and writes `inds` and `scores` (eliminating the standalone 1-TG router dispatch + barrier).
    /// Unsupported on Form-1 oQ4e verify (`M = 2..16`), failing closed with `error.InvalidShape`.
    r_logits: ?qs.Tensor = null,
    /// `[>= M * 8]` u32 flat top-8 routed expert indices (output when `r_logits != null`).
    inds: qs.Tensor,
    /// `[>= M * 8]` bf16 routing scores (output when `r_logits != null`).
    scores: qs.Tensor,
    /// `[>= M]` bf16 shared-expert sigmoid gate logits:
    /// - HINT8 / HINT4L: required input precomputed gate logits
    /// - oQ4e          : optional/unused (Form 1 `nax_bf16.moe_decode` folds gate inline into
    ///                   `act_scratch[m, 8 * inter + ns]`)
    gate: ?qs.Tensor = null,
    /// Stage-1 routed gate+up weights:
    /// - HINT8         : `[E, 2*INTER, K]` i8
    /// - HINT4L/HINT4v2: `[E, 2*INTER, K/2]` u8 (`K % 1024 == 0` for HINT4L/HINT4v2)
    /// - oQ4e          : `[E, 2*INTER, K/8]` u32
    w_gu_q: qs.Tensor,
    /// HINT4L (`[E, 2*INTER, K/256]` u64) / HINT4v2 (`[E, 2*INTER, K/16]` u8) micro-scales.
    w_gu_ms: ?qs.Tensor = null,
    /// HINT8 (`[E, K/256, 2*INTER]` f32) / HINT4L & HINT4v2 (`[E, 2*INTER, K/256]` f32).
    w_gu_s: ?qs.Tensor = null,
    /// oQ4e only: `[E, 2*INTER, K/64]` bf16 scales & biases.
    w_gu_scales: ?qs.Tensor = null,
    w_gu_biases: ?qs.Tensor = null,
    /// Shared gate+up (`null` = HINT8 `[2*NS, K]` i8, non-null = HINTv2 u8 + `ms_sgu` u8).
    w_sgu: ?qs.Tensor = null,
    ms_sgu: ?qs.Tensor = null,
    ws_sgu: ?qs.Tensor = null,
    /// oQ4e shared gate (`sg_*`), up (`su_*`), and folded `shared_expert_gate` (`g_*` Q8-G64 or `g_w_bf16`).
    sg_w_q: ?qs.Tensor = null,
    sg_w_scales: ?qs.Tensor = null,
    sg_w_biases: ?qs.Tensor = null,
    su_w_q: ?qs.Tensor = null,
    su_w_scales: ?qs.Tensor = null,
    su_w_biases: ?qs.Tensor = null,
    g_w_q: ?qs.Tensor = null,
    g_w_scales: ?qs.Tensor = null,
    g_w_biases: ?qs.Tensor = null,
    /// oQ4e optional dense BF16 split-8 `shared_expert_gate` (`[1, K]` bf16; mutually exclusive with `g_w_q`).
    g_w_bf16: ?qs.Tensor = null,
    /// Stage-2 routed down weights:
    /// - HINT8         : `[E, H, INTER]` i8
    /// - HINT4L/HINT4v2: `[E, H, INTER/2]` u8
    /// - oQ4e          : `[E, H, INTER/8]` u32
    w_dn_q: qs.Tensor,
    /// HINT4L (`[E, H, INTER/256]` u64) / HINT4v2 (`[E, H, INTER/16]` u8) micro-scales.
    w_dn_ms: ?qs.Tensor = null,
    /// HINT8 (`[E, INTER/256, H]` f32) / HINT4L & HINT4v2 (`[E, H, INTER/256]` f32).
    w_dn_s: ?qs.Tensor = null,
    /// oQ4e only: `[E, H, INTER/64]` bf16 scales & biases.
    w_dn_scales: ?qs.Tensor = null,
    w_dn_biases: ?qs.Tensor = null,
    /// Shared down (`null` = HINT8 `[H, NS]` i8, non-null = HINTv2 u8 + `ms_sdn` u8).
    w_sdn: ?qs.Tensor = null,
    ms_sdn: ?qs.Tensor = null,
    ws_sdn: ?qs.Tensor = null,
    /// oQ4e shared down: `[H, NS/4]` u32 + `[H, NS/128]` bf16.
    sd_w_q: ?qs.Tensor = null,
    sd_w_scales: ?qs.Tensor = null,
    sd_w_biases: ?qs.Tensor = null,
    /// HINT8 / HINT4L only: SLC-resident f32 intermediate SwiGLU scratch sized for `M * (8 * INTER + NS)` f32 (16B aligned).
    sw_scratch_f32: ?qs.Tensor = null,
    /// Intermediate S1->S2 activation scratch sized for `verifyActScratchElemsForPack(pack, shared_format, M, INTER, NS)` bf16
    /// (16B aligned). Optional (`null` accepted) when `useFusedMidS2` selects the fused `Mid`-in-`S2` path (`verifyActScratchElemsForPack == 0`).
    act_scratch: ?qs.Tensor = null,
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

fn viewContiguous2d(t: qs.Tensor, rows: u32, cols: u32, dt: qs.DType) op_contract.Error!qs.Tensor {
    if (t.dtype != dt or !t.isRowContiguous()) return error.InvalidShape;
    const need = try op_contract.checkedMulU64(rows, cols);
    const have: u64 = if (t.ndim == 1)
        try op_contract.checkedPosDimU32(t.shape[0])
    else if (t.ndim == 2)
        try op_contract.checkedMulU64(try op_contract.checkedPosDimU32(t.shape[0]), try op_contract.checkedPosDimU32(t.shape[1]))
    else
        return error.InvalidShape;
    if (have < need) return error.InvalidShape;
    var v = qs.Tensor.initContiguous(t.mtlBuf(), t.byteOffset(), t.hostPtr(), &.{ @intCast(rows), @intCast(cols) }, dt) catch return error.InvalidShape;
    v.owner = t.owner;
    return v;
}

fn mapBf16MdError(err: bf16_md.DispatchError) DispatchError {
    return switch (err) {
        error.OccupancyFloorViolated => error.OccupancyFloorFailed,
        error.InvalidKernelId => error.UnvalidatedDispatch,
        error.UnsupportedComposition => error.UnsupportedOperation,
        error.UnalignedBuffer, error.BufferTooSmall, error.AliasedOutput => error.InvalidShape,
        else => |e| e,
    };
}

fn checkNoOverlap(a: qs.Tensor, b: qs.Tensor) op_contract.Error!void {
    if (a.mtlBuf() == b.mtlBuf()) {
        const a_lo = a.byteOffset();
        const a_hi = a_lo + a.nbytes();
        const b_lo = b.byteOffset();
        const b_hi = b_lo + b.nbytes();
        if (a_lo < b_hi and b_lo < a_hi) return error.InvalidShape;
    }
}

fn checkStacked3dOr2d(t: qs.Tensor, dt: qs.DType, e_dim: u32, d1: u32, d2: u32) op_contract.Error!void {
    if (t.dtype != dt) return error.InvalidDType;
    if (!t.isRowContiguous()) return error.InvalidShape;
    if (t.ndim == 3) {
        if (try op_contract.checkedPosDimU32(t.shape[0]) != e_dim or
            try op_contract.checkedPosDimU32(t.shape[1]) != d1 or
            try op_contract.checkedPosDimU32(t.shape[2]) != d2) return error.InvalidShape;
    } else if (t.ndim == 2) {
        const ed1 = try op_contract.checkedMulU64(e_dim, d1);
        if (@as(u64, try op_contract.checkedPosDimU32(t.shape[0])) != ed1 or
            try op_contract.checkedPosDimU32(t.shape[1]) != d2) return error.InvalidShape;
    } else return error.InvalidShape;
}

fn checkMatrix2d(t: qs.Tensor, dt: qs.DType, rows: u32, cols: u32) op_contract.Error!void {
    if (t.dtype != dt) return error.InvalidDType;
    if (!t.isRowContiguous()) return error.InvalidShape;
    if (t.ndim == 2) {
        if (try op_contract.checkedPosDimU32(t.shape[0]) != rows or
            try op_contract.checkedPosDimU32(t.shape[1]) != cols) return error.InvalidShape;
    } else if (rows == 1 and t.ndim == 1) {
        if (try op_contract.checkedPosDimU32(t.shape[0]) != cols) return error.InvalidShape;
    } else return error.InvalidShape;
}

/// Form 2 single-launch verify for HINT8 & HINT4L (`M = 2..16`):
///   - `useFusedMidS2 == true` (`HINT8-E4-P4`, `M = 2..4`, `inter/ns in {256, 512}`):
///     `Form-2 S1 -> barrier -> Form-2 S2+Mid` (2 launches total, `act_scratch` unused).
///   - Otherwise: `Form-2 S1 -> barrier -> MidFwht -> barrier -> Form-2 S2` (3 launches total).
fn encodeHintForm2Verify(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: MoeUnifiedVerifySpec,
) DispatchError!DispatchResult {
    if (spec.m_rows < VERIFY_MIN_M or spec.m_rows > VERIFY_DISPATCH_MAX_M) return error.InvalidShape;
    const gate_in = spec.gate orelse return error.InvalidShape;
    const x_m = try sliceTensorDim0Checked(spec.x_in, 2, 0, spec.m_rows);
    const inds_m = try sliceTensorDim0Checked(spec.inds, 1, 0, spec.m_rows * TOPK);
    const scores_m = try sliceTensorDim0Checked(spec.scores, 1, 0, spec.m_rows * TOPK);
    const gate_m = try sliceTensorDim0Checked(gate_in, 1, 0, spec.m_rows);
    const out_m = try sliceTensorDim0Checked(spec.out, 2, 0, spec.m_rows);

    if (useFusedMidS2(spec.pack, spec.shared_format, spec.m_rows, spec.inter, spec.ns)) {
        const sw_in = spec.sw_scratch_f32 orelse return error.InvalidShape;
        const w_dn_ms = spec.w_dn_ms orelse return error.InvalidShape;
        const w_dn_s = spec.w_dn_s orelse return error.InvalidShape;
        const w_sdn = spec.w_sdn orelse return error.InvalidShape;
        const ws_sdn = spec.ws_sdn orelse return error.InvalidShape;
        const s2_mid_facts: op_contract.Facts(MoeUnifiedS2Arg) = .init(.{
            .act_in = sw_in.facts(),
            .inds = inds_m.facts(),
            .scores = scores_m.facts(),
            .gate = gate_m.facts(),
            .w_q = spec.w_dn_q.facts(),
            .w_ms = w_dn_ms.facts(),
            .w_s = w_dn_s.facts(),
            .w_scales = null,
            .w_biases = null,
            .w_sdn = w_sdn.facts(),
            .ms_sdn = if (spec.ms_sdn) |t| t.facts() else null,
            .ws_sdn = ws_sdn.facts(),
            .sd_w_q = null,
            .sd_w_scales = null,
            .sd_w_biases = null,
            .out = out_m.facts(),
        });
        const s2_v = try op_contract.validate(&MOE_UNIFIED_S2_MID_FUSED_CONTRACT, .metal, &s2_mid_facts, .{
            .pack = spec.pack,
            .shared_format = spec.shared_format,
            .mode = .form2_m1_16,
            .h_dim = spec.h_dim,
            .inter = spec.inter,
            .ns = spec.ns,
            .e_dim = spec.e_dim,
        });
        const s2_fc = try buildS2FnConstants(.{
            .h_dim = s2_v.dims.h_dim,
            .inter = s2_v.dims.inter,
            .ns = s2_v.dims.ns,
            .e_dim = s2_v.dims.e_dim,
            .m_rows = spec.m_rows,
            .bind_m = true,
        });

        if (spec.r_logits) |r_logits_raw| {
            const r_logits_m = try sliceTensorDim0Checked(r_logits_raw, 2, 0, spec.m_rows);
            const s1_spec: MoeUnifiedS1RouterSpec = .{
                .pack = spec.pack,
                .shared_format = spec.shared_format,
                .k_dim = spec.k_dim,
                .inter = spec.inter,
                .ns = spec.ns,
                .e_dim = spec.e_dim,
                .x_in = x_m,
                .r_logits = r_logits_m,
                .inds = inds_m,
                .scores = scores_m,
                .w_q = spec.w_gu_q,
                .w_ms = spec.w_gu_ms,
                .w_s = spec.w_gu_s,
                .w_sgu = spec.w_sgu,
                .ms_sgu = spec.ms_sgu,
                .ws_sgu = spec.ws_sgu,
                .sw_scratch_f32 = sw_in,
                .act_out = null,
            };
            const s1_facts = buildS1RouterFacts(s1_spec);
            const s1_v = try op_contract.validate(&MOE_UNIFIED_S1_ROUTER_CONTRACT, .metal, &s1_facts, .{
                .pack = spec.pack,
                .shared_format = spec.shared_format,
                .mode = .form2_m1_16,
                .k_dim = spec.k_dim,
                .inter = spec.inter,
                .ns = spec.ns,
                .e_dim = spec.e_dim,
                .need_act_out = false,
            });
            const s1_fc = try buildS1FnConstants(.{
                .pack = spec.pack,
                .k_dim = s1_v.dims.k_dim,
                .inter = s1_v.dims.inter,
                .ns = s1_v.dims.ns,
                .e_dim = s1_v.dims.e_dim,
                .m_rows = spec.m_rows,
            });
            const s1_geom = s1Geometry(spec.pack, s1_v.dims);
            const s1_pso = try compileAndCheckOccupancy(dev, cache, try s1RouterBundleFor(spec.pack, spec.shared_format), &s1_fc, s1_geom.tg_threads);
            const s2_pso = try compileAndCheckOccupancy(dev, cache, try s2MidFusedBundleFor(spec.pack, spec.shared_format), &s2_fc, g.S2_HINT4L_DECODE_TG);

            _ = try launchS1RouterWithPso(enc, s1_v.ticket(), s1_pso, &s1_fc, s1_spec, s1_v.dims);
            enc.memoryBarrierBuffers();
            return launchS2MidFusedWithPso(enc, s2_v.ticket(), s2_pso, &s2_fc, sw_in, inds_m, scores_m, gate_m, spec.w_dn_q, w_dn_ms, w_dn_s, w_sdn, spec.ms_sdn, ws_sdn, out_m, s2_v.dims);
        }

        const s1_spec: MoeUnifiedS1Spec = .{
            .pack = spec.pack,
            .shared_format = spec.shared_format,
            .k_dim = spec.k_dim,
            .inter = spec.inter,
            .ns = spec.ns,
            .e_dim = spec.e_dim,
            .x_in = x_m,
            .inds = inds_m,
            .w_q = spec.w_gu_q,
            .w_ms = spec.w_gu_ms,
            .w_s = spec.w_gu_s,
            .w_sgu = spec.w_sgu,
            .ms_sgu = spec.ms_sgu,
            .ws_sgu = spec.ws_sgu,
            .sw_scratch_f32 = sw_in,
            .act_out = null,
        };
        const s1_facts = buildS1Facts(s1_spec);
        const s1_v = try op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &s1_facts, .{
            .pack = spec.pack,
            .shared_format = spec.shared_format,
            .mode = .form2_m1_16,
            .k_dim = spec.k_dim,
            .inter = spec.inter,
            .ns = spec.ns,
            .e_dim = spec.e_dim,
            .need_act_out = false,
        });
        const s1_fc = try buildS1FnConstants(.{
            .pack = spec.pack,
            .k_dim = s1_v.dims.k_dim,
            .inter = s1_v.dims.inter,
            .ns = s1_v.dims.ns,
            .e_dim = s1_v.dims.e_dim,
            .m_rows = spec.m_rows,
        });
        const s1_geom = s1Geometry(spec.pack, s1_v.dims);
        const s1_pso = try compileAndCheckOccupancy(dev, cache, try s1BundleFor(spec.pack, spec.shared_format), &s1_fc, s1_geom.tg_threads);
        const s2_pso = try compileAndCheckOccupancy(dev, cache, try s2MidFusedBundleFor(spec.pack, spec.shared_format), &s2_fc, g.S2_HINT4L_DECODE_TG);

        _ = try launchS1WithPso(enc, s1_v.ticket(), s1_pso, &s1_fc, s1_spec, s1_v.dims);
        enc.memoryBarrierBuffers();
        return launchS2MidFusedWithPso(enc, s2_v.ticket(), s2_pso, &s2_fc, sw_in, inds_m, scores_m, gate_m, spec.w_dn_q, w_dn_ms, w_dn_s, w_sdn, spec.ms_sdn, ws_sdn, out_m, s2_v.dims);
    }

    return launchForm2Waves(enc, &.{try prepareForm2Waves(dev, cache, spec)});
}

/// The three launches of one Form-2 verify (S1, MidFwht, S2), validated and compiled, but not launched.
const Form2Waves = struct {
    s1: Form2S1,
    mid_spec: MoeUnifiedMidFwhtSpec,
    mid_ticket: op_contract.DispatchTicket,
    mid_pso: qs.Pipeline,
    mid_fc: qs.FnConstants,
    mid_dims: MoeUnifiedMidFwhtDims,
    s2_spec: MoeUnifiedS2Spec,
    s2_ticket: op_contract.DispatchTicket,
    s2_pso: qs.Pipeline,
    s2_fc: qs.FnConstants,
    s2_dims: MoeUnifiedS2Dims,
};

const Form2S1 = struct {
    spec: union(enum) { standalone_router: MoeUnifiedS1Spec, fused_router: MoeUnifiedS1RouterSpec },
    ticket: op_contract.DispatchTicket,
    pso: qs.Pipeline,
    fc: qs.FnConstants,
    dims: MoeUnifiedS1Dims,
};

/// Launches wave by wave: all parts run S1 side by side, then MidFwht, then S2.
fn launchForm2Waves(enc: *qs.Encoder, parts: []const Form2Waves) DispatchError!DispatchResult {
    for (parts) |*p| switch (p.s1.spec) {
        .standalone_router => |spec| _ = try launchS1WithPso(enc, p.s1.ticket, p.s1.pso, &p.s1.fc, spec, p.s1.dims),
        .fused_router => |spec| _ = try launchS1RouterWithPso(enc, p.s1.ticket, p.s1.pso, &p.s1.fc, spec, p.s1.dims),
    };
    enc.memoryBarrierBuffers();
    for (parts) |*p| _ = try launchMidFwhtWithPso(enc, p.mid_ticket, p.mid_pso, &p.mid_fc, p.mid_spec, p.mid_dims);
    enc.memoryBarrierBuffers();
    var res: DispatchResult = undefined;
    for (parts) |*p| res = try launchS2WithPso(enc, p.s2_ticket, p.s2_pso, &p.s2_fc, p.s2_spec, p.s2_dims);
    return res;
}

/// Validates and compiles all three launches, so that nothing is launched when one of them is refused (strict N4).
fn prepareForm2Waves(dev: qs.Device, cache: *qs.PipelineCache, spec: MoeUnifiedVerifySpec) DispatchError!Form2Waves {
    const x_m = try sliceTensorDim0Checked(spec.x_in, 2, 0, spec.m_rows);
    const inds_m = try sliceTensorDim0Checked(spec.inds, 1, 0, spec.m_rows * TOPK);
    const scores_m = try sliceTensorDim0Checked(spec.scores, 1, 0, spec.m_rows * TOPK);
    const gate_m = try sliceTensorDim0Checked(spec.gate orelse return error.InvalidShape, 1, 0, spec.m_rows);
    const out_m = try sliceTensorDim0Checked(spec.out, 2, 0, spec.m_rows);
    const act_scratch = spec.act_scratch orelse return error.InvalidShape;
    const mid_spec: MoeUnifiedMidFwhtSpec = .{
        .m_rows = spec.m_rows,
        .inter = spec.inter,
        .ns = spec.ns,
        .sw_in = spec.sw_scratch_f32 orelse return error.InvalidShape,
        .act_out = act_scratch,
    };
    const mid_facts: op_contract.Facts(MoeUnifiedMidFwhtArg) = .init(.{
        .sw_in = mid_spec.sw_in.facts(),
        .act_out = mid_spec.act_out.facts(),
    });
    const mid_v = try op_contract.validate(&MOE_UNIFIED_MID_FWHT_CONTRACT, .metal, &mid_facts, .{
        .m_rows = spec.m_rows,
        .inter = spec.inter,
        .ns = spec.ns,
    });

    const s2_spec: MoeUnifiedS2Spec = .{
        .pack = spec.pack,
        .shared_format = spec.shared_format,
        .h_dim = spec.h_dim,
        .inter = spec.inter,
        .ns = spec.ns,
        .e_dim = spec.e_dim,
        .act_in = act_scratch,
        .inds = inds_m,
        .scores = scores_m,
        .gate = gate_m,
        .w_q = spec.w_dn_q,
        .w_ms = spec.w_dn_ms,
        .w_s = spec.w_dn_s,
        .w_sdn = spec.w_sdn,
        .ms_sdn = spec.ms_sdn,
        .ws_sdn = spec.ws_sdn,
        .out = out_m,
    };
    const s2_facts = buildS2Facts(s2_spec);
    const s2_v = try op_contract.validate(&MOE_UNIFIED_S2_CONTRACT, .metal, &s2_facts, .{
        .pack = spec.pack,
        .shared_format = spec.shared_format,
        .mode = .form2_m1_16,
        .h_dim = spec.h_dim,
        .inter = spec.inter,
        .ns = spec.ns,
        .e_dim = spec.e_dim,
    });

    const mid_fc = try buildMidFwhtFnConstants(.{ .inter = spec.inter, .ns = spec.ns });
    const s2_fc = try buildS2FnConstants(.{
        .h_dim = s2_v.dims.h_dim,
        .inter = s2_v.dims.inter,
        .ns = s2_v.dims.ns,
        .e_dim = s2_v.dims.e_dim,
        .m_rows = spec.m_rows,
        .bind_m = true,
    });
    return .{
        .s1 = try prepareForm2S1(dev, cache, spec, x_m, inds_m, scores_m, act_scratch),
        .mid_spec = mid_spec,
        .mid_ticket = mid_v.ticket(),
        .mid_pso = try compileAndCheckOccupancy(dev, cache, MID_FWHT256_BUNDLE, &mid_fc, g.MID_FWHT_TG),
        .mid_fc = mid_fc,
        .mid_dims = mid_v.dims,
        .s2_spec = s2_spec,
        .s2_ticket = s2_v.ticket(),
        .s2_pso = try compileAndCheckOccupancy(dev, cache, try s2BundleFor(spec.pack, spec.shared_format), &s2_fc, s2Geometry(spec.pack, s2_v.dims).tg_threads),
        .s2_fc = s2_fc,
        .s2_dims = s2_v.dims,
    };
}

fn prepareForm2S1(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    spec: MoeUnifiedVerifySpec,
    x_m: qs.Tensor,
    inds_m: qs.Tensor,
    scores_m: qs.Tensor,
    act_scratch: qs.Tensor,
) DispatchError!Form2S1 {
    if (spec.r_logits) |r_logits_raw| {
        const r_logits_m = try sliceTensorDim0Checked(r_logits_raw, 2, 0, spec.m_rows);
        const s1_spec: MoeUnifiedS1RouterSpec = .{
            .pack = spec.pack,
            .shared_format = spec.shared_format,
            .k_dim = spec.k_dim,
            .inter = spec.inter,
            .ns = spec.ns,
            .e_dim = spec.e_dim,
            .x_in = x_m,
            .r_logits = r_logits_m,
            .inds = inds_m,
            .scores = scores_m,
            .w_q = spec.w_gu_q,
            .w_ms = spec.w_gu_ms,
            .w_s = spec.w_gu_s,
            .w_sgu = spec.w_sgu,
            .ms_sgu = spec.ms_sgu,
            .ws_sgu = spec.ws_sgu,
            .sw_scratch_f32 = spec.sw_scratch_f32,
            .act_out = act_scratch,
        };
        const s1_facts = buildS1RouterFacts(s1_spec);
        const s1_v = try op_contract.validate(&MOE_UNIFIED_S1_ROUTER_CONTRACT, .metal, &s1_facts, .{
            .pack = spec.pack,
            .shared_format = spec.shared_format,
            .mode = .form2_m1_16,
            .k_dim = spec.k_dim,
            .inter = spec.inter,
            .ns = spec.ns,
            .e_dim = spec.e_dim,
        });
        const s1_fc = try buildS1FnConstants(.{
            .pack = spec.pack,
            .k_dim = s1_v.dims.k_dim,
            .inter = s1_v.dims.inter,
            .ns = s1_v.dims.ns,
            .e_dim = s1_v.dims.e_dim,
            .m_rows = spec.m_rows,
        });
        return .{
            .spec = .{ .fused_router = s1_spec },
            .ticket = s1_v.ticket(),
            .pso = try compileAndCheckOccupancy(dev, cache, try s1RouterBundleFor(spec.pack, spec.shared_format), &s1_fc, s1Geometry(spec.pack, s1_v.dims).tg_threads),
            .fc = s1_fc,
            .dims = s1_v.dims,
        };
    }

    const s1_spec: MoeUnifiedS1Spec = .{
        .pack = spec.pack,
        .shared_format = spec.shared_format,
        .k_dim = spec.k_dim,
        .inter = spec.inter,
        .ns = spec.ns,
        .e_dim = spec.e_dim,
        .x_in = x_m,
        .inds = inds_m,
        .w_q = spec.w_gu_q,
        .w_ms = spec.w_gu_ms,
        .w_s = spec.w_gu_s,
        .w_sgu = spec.w_sgu,
        .ms_sgu = spec.ms_sgu,
        .ws_sgu = spec.ws_sgu,
        .sw_scratch_f32 = spec.sw_scratch_f32,
        .act_out = act_scratch,
    };
    const s1_facts = buildS1Facts(s1_spec);
    const s1_v = try op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &s1_facts, .{
        .pack = spec.pack,
        .shared_format = spec.shared_format,
        .mode = .form2_m1_16,
        .k_dim = spec.k_dim,
        .inter = spec.inter,
        .ns = spec.ns,
        .e_dim = spec.e_dim,
    });
    const s1_fc = try buildS1FnConstants(.{
        .pack = spec.pack,
        .k_dim = s1_v.dims.k_dim,
        .inter = s1_v.dims.inter,
        .ns = s1_v.dims.ns,
        .e_dim = s1_v.dims.e_dim,
        .m_rows = spec.m_rows,
    });

    return .{
        .spec = .{ .standalone_router = s1_spec },
        .ticket = s1_v.ticket(),
        .pso = try compileAndCheckOccupancy(dev, cache, try s1BundleFor(spec.pack, spec.shared_format), &s1_fc, s1Geometry(spec.pack, s1_v.dims).tg_threads),
        .fc = s1_fc,
        .dims = s1_v.dims,
    };
}

/// Most rows of `encodeMoeUnifiedVerifyHalves`.
pub const VERIFY_HALVES_MAX_M: u32 = 2 * VERIFY_DISPATCH_MAX_M;

/// Form-2 verify of `M = 17..32` rows as two balanced halves side by side, with the kernels of `M = 8..16`.
/// Takes the tensors of all M rows. Both scratch tensors are rank 1. oQ4e is refused.
pub fn encodeMoeUnifiedVerifyHalves(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: MoeUnifiedVerifySpec,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal or spec.pack == .oq4e) return error.UnsupportedOperation;
    if (spec.m_rows <= VERIFY_DISPATCH_MAX_M or spec.m_rows > VERIFY_HALVES_MAX_M) return error.InvalidShape;
    const first = (spec.m_rows + 1) / 2;
    return launchForm2Waves(enc, &.{
        try prepareForm2Waves(dev, cache, try sliceVerifyRows(spec, 0, first)),
        try prepareForm2Waves(dev, cache, try sliceVerifyRows(spec, first, spec.m_rows - first)),
    });
}

fn sliceVerifyRows(spec: MoeUnifiedVerifySpec, start: u32, rows: u32) op_contract.Error!MoeUnifiedVerifySpec {
    const scratch_start = std.math.cast(u32, verifyActScratchElems(spec.pack, start, spec.inter, spec.ns)) orelse return error.InvalidShape;
    const scratch_len = std.math.cast(u32, verifyActScratchElems(spec.pack, rows, spec.inter, spec.ns)) orelse return error.InvalidShape;
    var half = spec;
    half.m_rows = rows;
    half.x_in = try sliceTensorDim0Checked(spec.x_in, 2, start, rows);
    half.r_logits = if (spec.r_logits) |t| try sliceTensorDim0Checked(t, 2, start, rows) else null;
    half.inds = try sliceTensorDim0Checked(spec.inds, 1, start * TOPK, rows * TOPK);
    half.scores = try sliceTensorDim0Checked(spec.scores, 1, start * TOPK, rows * TOPK);
    half.gate = try sliceTensorDim0Checked(spec.gate orelse return error.InvalidShape, 1, start, rows);
    half.sw_scratch_f32 = try sliceTensorDim0Checked(spec.sw_scratch_f32 orelse return error.InvalidShape, 1, scratch_start, scratch_len);
    half.act_scratch = try sliceTensorDim0Checked(spec.act_scratch orelse return error.InvalidShape, 1, scratch_start, scratch_len);
    half.out = try sliceTensorDim0Checked(spec.out, 2, start, rows);
    return half;
}

/// Form 1 oQ4e verify (`M = 2..16`): verbatim `nax_bf16.moe_decode`
/// (`MlxAffineMoeDecodeGateUpCore` + `MlxAffineMoeDecodeDownCombineCore`, 2 launches total,
/// 0-byte AIR diff vs `main`, native `M = 2..16`).
/// Supports EITHER quantized Q8-G64 gate (`g_w_q`/`g_w_scales`/`g_w_biases`) OR dense BF16 gate
/// (`g_w_bf16`); refuses fail-closed before launch if neither or both are supplied.
fn encodeOq4eForm1Verify(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: MoeUnifiedVerifySpec,
) DispatchError!DispatchResult {
    if (spec.shared_format != null) return error.InvalidDType;
    if (spec.ms_sgu != null or spec.ms_sdn != null) return error.InvalidShape;
    if (spec.r_logits != null and spec.m_rows > FUSED_ROUTER_MAX_M_OQ4E) return error.InvalidShape;
    if (spec.m_rows < VERIFY_MIN_M or spec.m_rows > VERIFY_DISPATCH_MAX_M) return error.InvalidShape;
    if (spec.e_dim == 0 or spec.e_dim > MAX_EXPERTS) return error.InvalidShape;
    if (spec.k_dim < 512 or (spec.k_dim % 512) != 0) return error.InvalidShape;
    if (spec.inter == 0 or (spec.inter % 64) != 0) return error.InvalidShape;
    if (spec.ns < 256 or (spec.ns % 256) != 0) return error.InvalidShape;
    if (spec.h_dim == 0 or (spec.h_dim % 8) != 0) return error.InvalidShape;

    const x_m = try sliceTensorDim0Checked(spec.x_in, 2, 0, spec.m_rows);
    const inds_m = try sliceTensorDim0Checked(spec.inds, 1, 0, spec.m_rows * TOPK);
    const scores_m = try sliceTensorDim0Checked(spec.scores, 1, 0, spec.m_rows * TOPK);
    const out_m = try sliceTensorDim0Checked(spec.out, 2, 0, spec.m_rows);
    if (x_m.dtype != .bfloat16 or inds_m.dtype != .uint32 or scores_m.dtype != .bfloat16 or out_m.dtype != .bfloat16)
        return error.InvalidDType;
    if (try op_contract.checkedPosDimU32(x_m.shape[1]) != spec.k_dim) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(out_m.shape[1]) != spec.h_dim) return error.InvalidShape;
    const stride = bf16_md.scratchStride(TOPK, spec.inter, spec.ns, true);
    const act_scratch = spec.act_scratch orelse return error.InvalidShape;
    const moe_h = try viewContiguous2d(act_scratch, spec.m_rows, stride, .bfloat16);

    const w_gu_scales = spec.w_gu_scales orelse return error.InvalidShape;
    const w_gu_biases = spec.w_gu_biases orelse return error.InvalidShape;
    const sg_w_q = spec.sg_w_q orelse return error.InvalidShape;
    const sg_w_scales = spec.sg_w_scales orelse return error.InvalidShape;
    const sg_w_biases = spec.sg_w_biases orelse return error.InvalidShape;
    const su_w_q = spec.su_w_q orelse return error.InvalidShape;
    const su_w_scales = spec.su_w_scales orelse return error.InvalidShape;
    const su_w_biases = spec.su_w_biases orelse return error.InvalidShape;
    const w_dn_scales = spec.w_dn_scales orelse return error.InvalidShape;
    const w_dn_biases = spec.w_dn_biases orelse return error.InvalidShape;
    const sd_w_q = spec.sd_w_q orelse return error.InvalidShape;
    const sd_w_scales = spec.sd_w_scales orelse return error.InvalidShape;
    const sd_w_biases = spec.sd_w_biases orelse return error.InvalidShape;

    const shared_gu: bf16_md.SharedGateUpSpec = if (spec.g_w_bf16) |g_bf16| blk: {
        if (spec.g_w_q != null or spec.g_w_scales != null or spec.g_w_biases != null) return error.InvalidShape;
        if ((spec.k_dim % 1024) != 0) return error.InvalidShape;
        try checkMatrix2d(g_bf16, .bfloat16, 1, spec.k_dim);
        break :blk .{ .folded_q8g128_gate_bf16 = .{
            .shared_gate = .{ .w_q = sg_w_q, .scales = sg_w_scales, .biases = sg_w_biases },
            .shared_up = .{ .w_q = su_w_q, .scales = su_w_scales, .biases = su_w_biases },
            .shared_expert_gate_bf16 = g_bf16,
        } };
    } else blk: {
        const gq = spec.g_w_q orelse return error.InvalidShape;
        const gs = spec.g_w_scales orelse return error.InvalidShape;
        const gb = spec.g_w_biases orelse return error.InvalidShape;
        try checkMatrix2d(gq, .uint32, 1, spec.k_dim / 4);
        try checkMatrix2d(gs, .bfloat16, 1, spec.k_dim / 64);
        try checkMatrix2d(gb, .bfloat16, 1, spec.k_dim / 64);
        break :blk .{ .folded_q8g128_gate_q8g64 = .{
            .shared_gate = .{ .w_q = sg_w_q, .scales = sg_w_scales, .biases = sg_w_biases },
            .shared_up = .{ .w_q = su_w_q, .scales = su_w_scales, .biases = su_w_biases },
            .shared_expert_gate = .{ .w_q = gq, .scales = gs, .biases = gb },
        } };
    };

    // Strict N4 pre-check on Launch-2 shapes, dtypes & aliasing BEFORE launching Launch-1!
    try checkStacked3dOr2d(spec.w_dn_q, .uint32, spec.e_dim, spec.h_dim, spec.inter / 8);
    try checkStacked3dOr2d(w_dn_scales, .bfloat16, spec.e_dim, spec.h_dim, spec.inter / 64);
    try checkStacked3dOr2d(w_dn_biases, .bfloat16, spec.e_dim, spec.h_dim, spec.inter / 64);
    try checkMatrix2d(sd_w_q, .uint32, spec.h_dim, spec.ns / 4);
    try checkMatrix2d(sd_w_scales, .bfloat16, spec.h_dim, spec.ns / 128);
    try checkMatrix2d(sd_w_biases, .bfloat16, spec.h_dim, spec.ns / 128);
    try checkNoOverlap(out_m, moe_h);
    try checkNoOverlap(out_m, inds_m);
    try checkNoOverlap(out_m, scores_m);
    try checkNoOverlap(out_m, spec.w_dn_q);
    try checkNoOverlap(out_m, w_dn_scales);
    try checkNoOverlap(out_m, w_dn_biases);
    try checkNoOverlap(out_m, sd_w_q);
    try checkNoOverlap(out_m, sd_w_scales);
    try checkNoOverlap(out_m, sd_w_biases);

    const gu_variant = bf16_md.gateUpVariantOf(shared_gu, spec.m_rows);
    const dn_variant: bf16_md.DownVariant = if ((spec.inter % 512) == 0) .fast_folded_rps4 else .gen_folded_rps4;
    const gu_bundle = bf16_md.gateUpBundle(gu_variant);
    const dn_bundle = bf16_md.downBundle(dn_variant);

    // Compile BOTH Launch-1 & Launch-2 verbatim `nax_bf16.moe_decode` pipelines AND verify
    // BOTH kernel IDs & occupancy floors BEFORE launching Launch-1 (strict N4 / N18).
    const gu_pso = try cache.getOrCompileBundle(dev, gu_bundle);
    const dn_pso = try cache.getOrCompileBundle(dev, dn_bundle);
    if (gu_pso.kernel_id != op_contract.kernelId(gu_bundle.fn_name_z)) return error.UnvalidatedDispatch;
    if (gu_pso.simd_width != 32 or gu_pso.max_tg_threads < bf16_md.GU_NSG * 32) return error.OccupancyFloorFailed;
    if (dn_pso.kernel_id != op_contract.kernelId(dn_bundle.fn_name_z)) return error.UnvalidatedDispatch;
    if (dn_pso.simd_width != 32 or dn_pso.max_tg_threads < (TOPK + 1) * 32) return error.OccupancyFloorFailed;

    _ = bf16_md.encodeGateUpWithPso(enc, gu_pso, .{
        .x_in = x_m,
        .rhs = inds_m,
        .routed_gu = .{ .w_q = spec.w_gu_q, .scales = w_gu_scales, .biases = w_gu_biases },
        .shared = shared_gu,
        .y_out = moe_h,
        .num_experts = spec.e_dim,
        .ni_dim = spec.inter,
        .ns_dim = spec.ns,
        .topk = TOPK,
    }) catch |err| return mapBf16MdError(err);

    enc.memoryBarrierBuffers();

    const dn_res = bf16_md.encodeDownCombineWithPso(enc, dn_pso, .{
        .x_in = moe_h,
        .rhs = inds_m,
        .scores = scores_m,
        .routed_dn = .{ .w_q = spec.w_dn_q, .scales = w_dn_scales, .biases = w_dn_biases },
        .shared = .{ .folded_q8g128 = .{ .w_q = sd_w_q, .scales = sd_w_scales, .biases = sd_w_biases } },
        .y_out = out_m,
        .num_experts = spec.e_dim,
        .ni_dim = spec.inter,
        .ns_dim = spec.ns,
        .topk = TOPK,
    }) catch |err| return mapBf16MdError(err);

    return .{
        .graph_name = dn_bundle.fn_name_z,
        .grid = dn_res.grid,
        .tg = dn_res.tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = dn_res.max_tg_threads,
            .thread_execution_width = 32,
            .static_tg_memory_bytes = 80,
        },
    };
}

/// Single-owner verify entry point (`M = 2..16`):
///   - HINT8 & HINT4L: **Form 2** single-launch (`Form-2 S1 -> barrier -> MidFwht -> barrier -> Form-2 S2`,
///     3 launches total for ALL `M = 2..16`).
///   - oQ4e: **Form 1** verbatim `nax_bf16.moe_decode` (`MlxAffineMoeDecodeGateUpCore` -> barrier ->
///     `MlxAffineMoeDecodeDownCombineCore`, 2 launches total for ALL `M = 2..16`, 0-byte AIR diff vs `main`).
pub fn encodeMoeUnifiedVerify(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: MoeUnifiedVerifySpec,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (spec.pack == .oq4e) {
        return encodeOq4eForm1Verify(dev, cache, enc, spec);
    }
    return encodeHintForm2Verify(dev, cache, enc, spec);
}

// =============================================================================
// Host Unit & Fail-Closed Negative Contract Tests
// =============================================================================

test "nax_int8/moe_unified: comptime ABI slots across all unified graphs and allServedBundles" {
    comptime {
        assertZeroParams(g.graph_decode_s1_hint8.single);
        assertZeroParams(g.graph_decode_s1_hint4l.single);
        assertZeroParams(g.graph_decode_s1_hint4v2_s16d16.single);
        assertZeroParams(g.graph_decode_s1_hint5v2_s16d16.single);
        assertZeroParams(g.graph_decode_s1_hint6v2_s16d16.single);
        assertZeroParams(g.graph_decode_s1_hint3v2_s16d16.single);
        assertZeroParams(g.graph_decode_s1_hint2v2_g8m5.single);
        assertZeroParams(g.graph_decode_s1_oq4e.single);
        assertZeroParams(g.graph_decode_s1_router_hint8.single);
        assertZeroParams(g.graph_decode_s1_router_hint4l.single);
        assertZeroParams(g.graph_decode_s1_router_hint4v2_s16d16.single);
        assertZeroParams(g.graph_decode_s1_router_hint5v2_s16d16.single);
        assertZeroParams(g.graph_decode_s1_router_hint6v2_s16d16.single);
        assertZeroParams(g.graph_decode_s1_router_hint3v2_s16d16.single);
        assertZeroParams(g.graph_decode_s1_router_hint2v2_g8m5.single);
        assertZeroParams(g.graph_decode_s1_router_oq4e.single);
        assertZeroParams(g.graph_decode_s2_hint8.single);
        assertZeroParams(g.graph_decode_s2_hint4l.single);
        assertZeroParams(g.graph_decode_s2_hint4v2_s16d16.single);
        assertZeroParams(g.graph_decode_s2_hint5v2_s16d16.single);
        assertZeroParams(g.graph_decode_s2_hint6v2_s16d16.single);
        assertZeroParams(g.graph_decode_s2_hint3v2_s16d16.single);
        assertZeroParams(g.graph_decode_s2_hint2v2_g8m5.single);
        assertZeroParams(g.graph_decode_s2_oq4e.single);
        assertZeroParams(g.graph_decode_s1_h4_sh6.single);
        assertZeroParams(g.graph_decode_s1_router_h4_sh6.single);
        assertZeroParams(g.graph_decode_s2_h4_sh6.single);
        assertZeroParams(g.graph_decode_s1_h3_sh5.single);
        assertZeroParams(g.graph_decode_s1_router_h3_sh5.single);
        assertZeroParams(g.graph_decode_s2_h3_sh5.single);
        assertZeroParams(g.graph_decode_s1_h2_sh4.single);
        assertZeroParams(g.graph_decode_s1_router_h2_sh4.single);
        assertZeroParams(g.graph_decode_s2_h2_sh4.single);
        assertZeroParams(g.graph_decode_s2_mid_hint4v2_s16d16.single);
        assertZeroParams(g.graph_decode_s2_mid_h4_sh6.single);
        assertZeroParams(g.graph_decode_s2_mid_h3_sh5.single);
        assertZeroParams(g.graph_decode_s2_mid_h2_sh4.single);
        if (@sizeOf(g.MoeUnifiedMidFwhtParams) != 4) @compileError("MoeUnifiedMidFwhtParams must be 4 bytes");
        if (g.GRAPHS.len != ALL_SERVED_BUNDLES.len) @compileError("moe_unified_graphs.GRAPHS and ALL_SERVED_BUNDLES count mismatch");
    }
    try std.testing.expectEqual(@as(usize, g.GRAPHS.len), allServedBundles().len);
    try std.testing.expectEqual(@as(u32, 0), comptime bufSlot(g.graph_mid_fwht256.single, "sw_in"));
    try std.testing.expectEqual(@as(u32, 1), comptime bufSlot(g.graph_mid_fwht256.single, "act_out"));
    try std.testing.expectEqual(@as(u32, 2), comptime paramsSlot(g.graph_mid_fwht256.single));

    inline for (.{
        g.graph_decode_s1_router_hint8.single,
        g.graph_decode_s1_router_hint4l.single,
        g.graph_decode_s1_router_hint4v2_s16d16.single,
        g.graph_decode_s1_router_hint5v2_s16d16.single,
        g.graph_decode_s1_router_hint6v2_s16d16.single,
        g.graph_decode_s1_router_hint3v2_s16d16.single,
        g.graph_decode_s1_router_hint2v2_g8m5.single,
        g.graph_decode_s1_router_oq4e.single,
    }) |root| {
        const abi = comptime fusion_params.deriveRootAbiLayout(root, .metal);
        const rl_slot = comptime bufSlot(root, "r_logits");
        try std.testing.expectEqual(fusion.contract.AddrSpace.constant, abi.buffers[rl_slot].addr_space);
        _ = comptime bufSlot(root, "inds");
        _ = comptime bufSlot(root, "scores");
    }
}

test "nax_int8/moe_unified: prewarm list completeness (497 entries) and scratch sizing" {
    // 1 mid_fwht256 + 7 * 48 (HINT8-shared Form 2) + 4 (M=1..4 decode_s2_mid_fused for HINT8-E4-P4)
    // + 3 * 49 (packed shared-expert pairs incl. M=1 decode_s2_mid_fused) + 9 (Form 1 oQ4e) = 497.
    try std.testing.expectEqual(@as(usize, 497), MOE_UNIFIED_PREWARM_LIST.len);
    var mid_cnt: usize = 0;
    var pack_cnt: [8]usize = @splat(0);
    var shared_cnt: usize = 0;
    for (MOE_UNIFIED_PREWARM_LIST) |e| {
        if (e.shared_format != null) {
            shared_cnt += 1;
        } else if (e.pack) |pk| {
            pack_cnt[@backingInt(pk)] += 1;
        } else if (e.stage == .mid_fwht256) {
            mid_cnt += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 1), mid_cnt);
    try std.testing.expectEqual(@as(usize, 3 * (48 + FUSED_MID_S2_PACKED_SHARED_MAX_M)), shared_cnt);
    try std.testing.expectEqual(@as(usize, 48), pack_cnt[@backingInt(Pack.hint8)]);
    try std.testing.expectEqual(@as(usize, 48), pack_cnt[@backingInt(Pack.hint4l)]);
    try std.testing.expectEqual(@as(usize, 48 + FUSED_MID_S2_MAX_M), pack_cnt[@backingInt(Pack.hint4v2_s16d16)]);
    try std.testing.expectEqual(@as(usize, 48), pack_cnt[@backingInt(Pack.hint5v2_s16d16)]);
    try std.testing.expectEqual(@as(usize, 48), pack_cnt[@backingInt(Pack.hint6v2_s16d16)]);
    try std.testing.expectEqual(@as(usize, 48), pack_cnt[@backingInt(Pack.hint3v2_s16d16)]);
    try std.testing.expectEqual(@as(usize, 48), pack_cnt[@backingInt(Pack.hint2v2_g8m5)]);
    try std.testing.expectEqual(@as(usize, 9), pack_cnt[@backingInt(Pack.oq4e)]);

    try std.testing.expectEqual(@as(u64, 16 * (8 * 512 + 512)), verifyActScratchElems(.hint8, 16, 512, 512));
    try std.testing.expectEqual(@as(u64, 16 * (8 * 512 + 512)), verifyActScratchElems(.hint4l, 16, 512, 512));
    try std.testing.expectEqual(@as(u64, 16 * (8 * 512 + 512 + 1)), verifyActScratchElems(.oq4e, 16, 512, 512));
    for ([_]u32{ 1, 2, 3, 4 }) |m_fus| {
        try std.testing.expectEqual(@as(u64, 0), verifyActScratchElemsForPack(.hint4v2_s16d16, null, m_fus, 512, 512));
    }
    try std.testing.expectEqual(@as(u64, 0), verifyActScratchElemsForPack(.hint4v2_s16d16, null, 1, 256, 512));
    try std.testing.expectEqual(@as(u64, 5 * (8 * 512 + 512)), verifyActScratchElemsForPack(.hint4v2_s16d16, null, 5, 512, 512));
    try std.testing.expectEqual(@as(u64, 8 * (8 * 512 + 512)), verifyActScratchElemsForPack(.hint4v2_s16d16, null, 8, 512, 512));
    for (SHARED_HINT_PAIRS) |pair| {
        try std.testing.expectEqual(@as(u64, 0), verifyActScratchElemsForPack(pair.pack, pair.shared, 1, 512, 512));
        try std.testing.expectEqual(@as(u64, 2 * (8 * 512 + 512)), verifyActScratchElemsForPack(pair.pack, pair.shared, 2, 512, 512));
    }
    try std.testing.expectEqual(@as(u64, 8 * 1024 + 512), verifyActScratchElemsForPack(.hint4v2_s16d16, null, 1, 1024, 512));
    try std.testing.expectEqual(@as(u64, 16 * (8 * 512 + 512)), verifySwScratchElems(.hint8, 16, 512, 512));
    try std.testing.expectEqual(@as(u64, 0), verifySwScratchElems(.oq4e, 16, 512, 512));
}

test "nax_int8/moe_unified: useFusedMidS2 single-owner serving policy and fail-closed shape refusals" {
    // Enabled: HINT8-E4-P4 (.hint4v2_s16d16, shared_format=null, M in 1..4) and the packed pairs at M=1; inter/ns in {256, 512}.
    for ([_]u32{ 1, 2, 3, 4 }) |m_ok| {
        for ([_]u32{ 256, 512 }) |inter| {
            for ([_]u32{ 256, 512 }) |ns| {
                try validateS2MidFusedShape(.hint4v2_s16d16, null, m_ok, inter, ns);
                try std.testing.expect(useFusedMidS2(.hint4v2_s16d16, null, m_ok, inter, ns));
            }
        }
    }
    // Every other pack refuses with InvalidDType and returns false.
    for ([_]Pack{ .hint8, .hint4l, .oq4e, .hint5v2_s16d16, .hint6v2_s16d16, .hint3v2_s16d16, .hint2v2_g8m5 }) |pk| {
        try std.testing.expectError(error.InvalidDType, validateS2MidFusedShape(pk, null, 1, 512, 512));
        try std.testing.expect(!useFusedMidS2(pk, null, 1, 512, 512));
    }
    // The served packed pairs fuse at M == 1 only.
    for (SHARED_HINT_PAIRS) |pair| {
        try validateS2MidFusedShape(pair.pack, pair.shared, 1, 512, 512);
        try std.testing.expect(useFusedMidS2(pair.pack, pair.shared, 1, 512, 512));
        for ([_]u32{ 0, 2, 3, 4, 5, 16 }) |m| {
            try std.testing.expectError(error.InvalidShape, validateS2MidFusedShape(pair.pack, pair.shared, m, 512, 512));
            try std.testing.expect(!useFusedMidS2(pair.pack, pair.shared, m, 512, 512));
        }
        try std.testing.expect(!useFusedMidS2(pair.pack, pair.shared, 1, 1024, 512));
    }
    // Every other pair refuses with InvalidDType and returns false.
    for ([_]HintPromptFormat{ .hint4l, .hint4v2_s16d16, .hint5v2_s16d16, .hint3v2_s16d16, .hint2v2_g8m5 }) |sh| {
        try std.testing.expectError(error.InvalidDType, validateS2MidFusedShape(.hint4v2_s16d16, sh, 1, 512, 512));
        try std.testing.expect(!useFusedMidS2(.hint4v2_s16d16, sh, 1, 512, 512));
    }
    // M == 0 or M > 4 refuses with InvalidShape and returns false.
    for ([_]u32{ 0, 5, 6, 8, 16, 17 }) |m| {
        try std.testing.expectError(error.InvalidShape, validateS2MidFusedShape(.hint4v2_s16d16, null, m, 512, 512));
        try std.testing.expect(!useFusedMidS2(.hint4v2_s16d16, null, m, 512, 512));
    }
    // Invalid inter or ns (0, non-multiple-of-256, > 512) refuse with InvalidShape and return false.
    for ([_]u32{ 0, 128, 384, 768, 1024 }) |bad| {
        try std.testing.expectError(error.InvalidShape, validateS2MidFusedShape(.hint4v2_s16d16, null, 1, bad, 512));
        try std.testing.expectError(error.InvalidShape, validateS2MidFusedShape(.hint4v2_s16d16, null, 1, 512, bad));
        try std.testing.expect(!useFusedMidS2(.hint4v2_s16d16, null, 1, bad, 512));
        try std.testing.expect(!useFusedMidS2(.hint4v2_s16d16, null, 1, 512, bad));
    }
}

test "nax_int8/moe_unified: MoeUnifiedPrewarmSpec.max_m caps HINT8/HINT4L to 1..max_m and fails closed on 0/17" {
    const default_spec: MoeUnifiedPrewarmSpec = .{ .k_dim = 2048, .h_dim = 2048, .inter = 512, .ns = 512, .e_dim = 256 };
    try std.testing.expectEqual(VERIFY_DISPATCH_MAX_M, default_spec.max_m);

    var buf: [MOE_UNIFIED_PREWARM_LIST.len]MoeUnifiedPrewarmEntry = undefined;

    // HINT8 with max_m = 4 selects strictly mid_fwht256 + decode_s1(1..4) + decode_s1_router(1..4) + decode_s2(1..4) = 13 entries.
    const h8_m4 = try collectPackPrewarmEntries(.hint8, null, 4, 512, 512, &buf);
    try std.testing.expectEqual(@as(usize, 13), h8_m4.len);
    var s1_mask: u32 = 0;
    var s1r_mask: u32 = 0;
    var s2_mask: u32 = 0;
    var mid_seen: u32 = 0;
    for (h8_m4) |e| {
        try std.testing.expect(e.m_rows <= 4);
        switch (e.stage) {
            .mid_fwht256 => {
                try std.testing.expect(e.pack == null);
                try std.testing.expectEqual(@as(u32, 0), e.m_rows);
                mid_seen += 1;
            },
            .decode_s1 => {
                try std.testing.expectEqual(@as(?Pack, .hint8), e.pack);
                try std.testing.expect(e.m_rows >= 1 and e.m_rows <= 4);
                s1_mask |= (@as(u32, 1) << @intCast(e.m_rows));
            },
            .decode_s1_router => {
                try std.testing.expectEqual(@as(?Pack, .hint8), e.pack);
                try std.testing.expect(e.m_rows >= 1 and e.m_rows <= 4);
                s1r_mask |= (@as(u32, 1) << @intCast(e.m_rows));
            },
            .decode_s2 => {
                try std.testing.expectEqual(@as(?Pack, .hint8), e.pack);
                try std.testing.expect(e.m_rows >= 1 and e.m_rows <= 4);
                s2_mask |= (@as(u32, 1) << @intCast(e.m_rows));
            },
            else => return error.TestUnexpectedResult,
        }
    }
    try std.testing.expectEqual(@as(u32, 1), mid_seen);
    try std.testing.expectEqual(@as(u32, 0b11110), s1_mask); // exactly M = 1, 2, 3, 4
    try std.testing.expectEqual(@as(u32, 0b11110), s1r_mask); // exactly M = 1, 2, 3, 4
    try std.testing.expectEqual(@as(u32, 0b11110), s2_mask); // exactly M = 1, 2, 3, 4

    // HINT4L with max_m = 16 selects all 49 entries (1 + 16 + 16 + 16).
    const h4_m16 = try collectPackPrewarmEntries(.hint4l, null, 16, 512, 512, &buf);
    try std.testing.expectEqual(@as(usize, 49), h4_m16.len);

    // HINT8-E4-P4 (.hint4v2_s16d16, shared=null) warms 53 entries (+4 M=1..4 decode_s2_mid_fused) at inter/ns <= 512,
    // 17 entries at max_m = 4, 5 entries at max_m = 1, and 49 entries (unfused only) at inter = 1024.
    const h4v2_m16 = try collectPackPrewarmEntries(.hint4v2_s16d16, null, 16, 512, 512, &buf);
    try std.testing.expectEqual(@as(usize, 49 + FUSED_MID_S2_MAX_M), h4v2_m16.len);
    const h4v2_m4 = try collectPackPrewarmEntries(.hint4v2_s16d16, null, 4, 512, 512, &buf);
    try std.testing.expectEqual(@as(usize, 1 + 4 * 3 + FUSED_MID_S2_MAX_M), h4v2_m4.len);
    const h4v2_m1 = try collectPackPrewarmEntries(.hint4v2_s16d16, null, 1, 512, 512, &buf);
    try std.testing.expectEqual(@as(usize, 5), h4v2_m1.len);
    const h4v2_big = try collectPackPrewarmEntries(.hint4v2_s16d16, null, 16, 1024, 512, &buf);
    try std.testing.expectEqual(@as(usize, 49), h4v2_big.len);

    // HINTv2 trunk shared-expert pairs (e.g. HINT6-E4-P4) select 1 + 3*max_m entries + the M=1 decode_s2_mid_fused
    // (inter/ns <= 512) and fail closed on unsupported pairs.
    const h4_sh6_m4 = try collectPackPrewarmEntries(.hint4v2_s16d16, .hint6v2_s16d16, 4, 512, 512, &buf);
    try std.testing.expectEqual(@as(usize, 14), h4_sh6_m4.len);
    const h3_sh5_m4 = try collectPackPrewarmEntries(.hint3v2_s16d16, .hint5v2_s16d16, 4, 512, 512, &buf);
    try std.testing.expectEqual(@as(usize, 14), h3_sh5_m4.len);
    const h2_sh4_m4 = try collectPackPrewarmEntries(.hint2v2_g8m5, .hint4v2_s16d16, 4, 512, 512, &buf);
    try std.testing.expectEqual(@as(usize, 14), h2_sh4_m4.len);
    const h2_sh4_big = try collectPackPrewarmEntries(.hint2v2_g8m5, .hint4v2_s16d16, 4, 512, 1024, &buf);
    try std.testing.expectEqual(@as(usize, 13), h2_sh4_big.len);
    try std.testing.expectError(error.InvalidDType, collectPackPrewarmEntries(.hint3v2_s16d16, .hint6v2_s16d16, 4, 512, 512, &buf));
    try std.testing.expectError(error.InvalidDType, collectPackPrewarmEntries(.hint2v2_g8m5, .hint6v2_s16d16, 4, 512, 512, &buf));
    try std.testing.expectError(error.InvalidDType, collectPackPrewarmEntries(.hint4v2_s16d16, .hint4l, 4, 512, 512, &buf));
    try std.testing.expectError(error.InvalidDType, collectPackPrewarmEntries(.hint8, .hint6v2_s16d16, 4, 512, 512, &buf));
    try std.testing.expectError(error.InvalidDType, collectPackPrewarmEntries(.oq4e, .hint4v2_s16d16, 4, 512, 512, &buf));

    // oQ4e Form 1 warms all 9 entries (3 M=1 unified incl. fused-router S1 + all 6 M=2..16 Form-1 GateUp/Down PSOs,
    // including both _m4 stages) even at max_m = 1 (matching qwen4's maxUnifiedM(.oq4e) == 1).
    for ([_]u32{ 1, bf16_md.MULTI_ROW_SHARED_MIN_M - 1, bf16_md.MULTI_ROW_SHARED_MIN_M, VERIFY_DISPATCH_MAX_M }) |m_oq| {
        const oq_sel = try collectPackPrewarmEntries(.oq4e, null, m_oq, 512, 512, &buf);
        try std.testing.expectEqual(@as(usize, 9), oq_sel.len);
        var saw_q8_m4 = false;
        var saw_bf16_m4 = false;
        var saw_s1_router = false;
        for (oq_sel) |e| {
            if (e.stage == .oq4e_form1_gu_q8g64_m4) {
                try std.testing.expectEqual(@as(u32, 0), e.m_rows);
                saw_q8_m4 = true;
            }
            if (e.stage == .oq4e_form1_gu_bf16_m4) {
                try std.testing.expectEqual(@as(u32, 0), e.m_rows);
                saw_bf16_m4 = true;
            }
            if (e.stage == .decode_s1_router) {
                try std.testing.expectEqual(@as(u32, 1), e.m_rows);
                saw_s1_router = true;
            }
        }
        try std.testing.expect(saw_q8_m4 and saw_bf16_m4 and saw_s1_router);
    }

    // Fail-closed on max_m == 0 and max_m == 17 (both helper and public prewarm entry points).
    for ([_]u32{ 0, VERIFY_DISPATCH_MAX_M + 1 }) |bad_m| {
        try std.testing.expectError(error.InvalidShape, collectPackPrewarmEntries(.hint8, null, bad_m, 512, 512, &buf));
        var bad_spec = default_spec;
        bad_spec.max_m = bad_m;
        var dummy_cache: qs.PipelineCache = undefined;
        try std.testing.expectError(error.InvalidShape, prewarmMoeUnifiedPack(undefined, &dummy_cache, .hint8, bad_spec));
        try std.testing.expectError(error.InvalidShape, prewarmMoeUnifiedAll(undefined, &dummy_cache, bad_spec));
    }
}

test "nax_int8/moe_unified: SMEM < 16 KiB, Form-2 TG geometry (M=1..16), and FC lengths" {
    const h_dim: u32 = 2048;
    const inter: u32 = 512;
    const ns: u32 = 512;

    // 1. SMEM < 16 KiB across ALL unified MoE graphs; HINT4L S1 stages a 1 KiB LUT while HINT8/HINTv2 S1 and oQ4e stay 0 B.
    for (g.GRAPHS) |entry| {
        const smem = entry.graph.single.map.smem_bytes;
        try std.testing.expect(smem < 16384);
    }
    try std.testing.expectEqual(@as(u32, 0), g.graph_decode_s1_hint8.single.map.smem_bytes);
    try std.testing.expectEqual(@as(u32, 1024), g.graph_decode_s1_hint4l.single.map.smem_bytes);
    try std.testing.expectEqual(@as(u32, 0), g.graph_decode_s1_oq4e.single.map.smem_bytes);
    try std.testing.expectEqual(@as(u32, 0), g.graph_decode_s1_router_hint8.single.map.smem_bytes);
    try std.testing.expectEqual(@as(u32, 1024), g.graph_decode_s1_router_hint4l.single.map.smem_bytes);
    try std.testing.expectEqual(@as(u32, 0), g.graph_decode_s1_hint4v2_s16d16.single.map.smem_bytes);
    try std.testing.expectEqual(@as(u32, 0), g.graph_decode_s1_router_hint4v2_s16d16.single.map.smem_bytes);
    try std.testing.expectEqual(@as(u32, 64), g.graph_decode_s2_hint4v2_s16d16.single.map.smem_bytes);
    try std.testing.expectEqual(@as(u32, 0), g.graph_decode_s1_router_oq4e.single.map.smem_bytes);

    // 2. Form-2 Stage-1 & Stage-2 geometry and FC lengths across M = 1..16.
    var m: u32 = 1;
    while (m <= VERIFY_DISPATCH_MAX_M) : (m += 1) {
        const h4_s1 = s1Geometry(.hint4l, .{ .pack = .hint4l, .mode = .form2_m1_16, .m_rows = m, .k_dim = 2048, .inter = inter, .ns = ns, .e_dim = 256 });
        try std.testing.expectEqual([3]u32{ m, 256, 9 }, h4_s1.grid);
        try std.testing.expectEqual(@as(u32, 1024), h4_s1.smem);

        // HINT4v2 s16d16: c2 (TG=(32,2,1), 256 tiles) at M=1; c4 (TG=(32,4,1), 128 tiles) at M=2..16.
        const s16_s1 = s1Geometry(.hint4v2_s16d16, .{ .pack = .hint4v2_s16d16, .mode = .form2_m1_16, .m_rows = m, .k_dim = 2048, .inter = inter, .ns = ns, .e_dim = 256 });
        if (m == 1) {
            try std.testing.expectEqual([3]u32{ 1, 256, 9 }, s16_s1.grid);
            try std.testing.expectEqual([3]u32{ 32, 2, 1 }, s16_s1.tg);
            try std.testing.expectEqual(@as(u32, 64), s16_s1.tg_threads);
        } else {
            try std.testing.expectEqual([3]u32{ m, 128, 9 }, s16_s1.grid);
            try std.testing.expectEqual([3]u32{ 32, 4, 1 }, s16_s1.tg);
            try std.testing.expectEqual(@as(u32, 128), s16_s1.tg_threads);
        }
        try std.testing.expectEqual(@as(u32, 0), s16_s1.smem);

        const h8_s1 = s1Geometry(.hint8, .{ .pack = .hint8, .mode = .form2_m1_16, .m_rows = m, .k_dim = 2048, .inter = inter, .ns = ns, .e_dim = 256 });
        try std.testing.expectEqual([3]u32{ m, 64, 9 }, h8_s1.grid);
        try std.testing.expectEqual(@as(u32, 0), h8_s1.smem);

        const h4_s2 = s2Geometry(.hint4l, .{ .pack = .hint4l, .mode = .form2_m1_16, .m_rows = m, .h_dim = h_dim, .inter = inter, .ns = ns, .e_dim = 256 });
        try std.testing.expectEqual([3]u32{ m, 256, 1 }, h4_s2.grid);

        const h8_s2 = s2Geometry(.hint8, .{ .pack = .hint8, .mode = .form2_m1_16, .m_rows = m, .h_dim = h_dim, .inter = inter, .ns = ns, .e_dim = 256 });
        try std.testing.expectEqual([3]u32{ m, 256, 1 }, h8_s2.grid);

        const fc_s1_h4 = try buildS1FnConstants(.{ .pack = .hint4l, .k_dim = 2048, .inter = inter, .ns = ns, .e_dim = 256, .m_rows = m });
        const fc_s1_s16 = try buildS1FnConstants(.{ .pack = .hint4v2_s16d16, .k_dim = 2048, .inter = inter, .ns = ns, .e_dim = 256, .m_rows = m });
        const fc_s2 = try buildS2FnConstants(.{ .h_dim = h_dim, .inter = inter, .ns = ns, .e_dim = 256, .m_rows = m, .bind_m = true });
        try std.testing.expectEqual(@as(usize, 5), fc_s1_h4.len);
        try std.testing.expectEqual(@as(usize, 6), fc_s1_s16.len);
        try std.testing.expectEqual(@as(u32, if (m == 1) 2 else 4), s1Hint4Cols(.hint4v2_s16d16, m).?);
        try std.testing.expectEqual(@as(usize, 5), fc_s2.len);
    }

    // oQ4e M=1 decode binds 4 FCs (does not read FC_S1_M / FC_S2_M).
    const fc_oq_s1 = try buildS1FnConstants(.{ .pack = .oq4e, .k_dim = 2048, .inter = inter, .ns = ns, .e_dim = 256 });
    const fc_oq_s2 = try buildS2FnConstants(.{ .h_dim = h_dim, .inter = inter, .ns = ns, .e_dim = 256, .bind_m = false });
    try std.testing.expectEqual(@as(usize, 4), fc_oq_s1.len);
    try std.testing.expectEqual(@as(usize, 4), fc_oq_s2.len);
}

test "nax_int8/moe_unified: fail-closed Form-2 & decode contracts" {
    const mk = base_dispatch.makeFakeFacts;

    // 1. Decode S1 (HINT8, M=1) valid + M=2 refused + missing sw_scratch refused + Form-2 M=1..16 valid & M=17 refused.
    {
        const f_ok: op_contract.Facts(MoeUnifiedS1Arg) = .init(.{
            .x_in = mk(&.{ 1, 2048 }, .bfloat16, 1),
            .inds = mk(&.{8}, .uint32, 2),
            .w_q = mk(&.{ 256, 1024, 2048 }, .int8, 3),
            .w_ms = null,
            .w_s = mk(&.{ 256, 8, 1024 }, .float32, 4),
            .w_scales = null,
            .w_biases = null,
            .w_sgu = mk(&.{ 1024, 2048 }, .int8, 5),
            .ms_sgu = null,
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
            .g_w_bf16 = null,
            .gate_out = null,
            .sw_scratch_f32 = mk(&.{ 9, 512 }, .float32, 8),
            .act_out = mk(&.{ 9, 512 }, .bfloat16, 7),
        });
        _ = try op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &f_ok, .{
            .pack = .hint8,
            .mode = .decode_m1,
            .k_dim = 2048,
            .inter = 512,
            .ns = 512,
            .e_dim = 256,
        });

        var f_no_sw = f_ok;
        f_no_sw.set(.sw_scratch_f32, null);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &f_no_sw, .{
            .pack = .hint8,
            .mode = .decode_m1,
            .k_dim = 2048,
            .inter = 512,
            .ns = 512,
            .e_dim = 256,
        }));

        var f_m2 = f_ok;
        f_m2.set(.x_in, mk(&.{ 2, 2048 }, .bfloat16, 1));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &f_m2, .{
            .pack = .hint8,
            .mode = .decode_m1,
            .k_dim = 2048,
            .inter = 512,
            .ns = 512,
            .e_dim = 256,
        }));

        // Form 2 accepts M=1..16 with inds[M*8] and rejects M=17.
        var f_m16 = f_ok;
        f_m16.set(.x_in, mk(&.{ 16, 2048 }, .bfloat16, 1));
        f_m16.set(.inds, mk(&.{16 * 8}, .uint32, 2));
        f_m16.set(.sw_scratch_f32, mk(&.{ 16 * 9, 512 }, .float32, 8));
        f_m16.set(.act_out, mk(&.{ 16 * 9, 512 }, .bfloat16, 7));
        _ = try op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &f_m16, .{
            .pack = .hint8,
            .mode = .form2_m1_16,
            .k_dim = 2048,
            .inter = 512,
            .ns = 512,
            .e_dim = 256,
        });
        var f_m17 = f_m16;
        f_m17.set(.x_in, mk(&.{ 17, 2048 }, .bfloat16, 1));
        f_m17.set(.inds, mk(&.{17 * 8}, .uint32, 2));
        f_m17.set(.sw_scratch_f32, mk(&.{ 17 * 9, 512 }, .float32, 8));
        f_m17.set(.act_out, mk(&.{ 17 * 9, 512 }, .bfloat16, 7));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &f_m17, .{
            .pack = .hint8,
            .mode = .form2_m1_16,
            .k_dim = 2048,
            .inter = 512,
            .ns = 512,
            .e_dim = 256,
        }));
    }

    // 2. Form-2 S2 (HINT4L): M=1..16 valid, M=17 refused, missing w_ms refused, unaligned w_q refused.
    {
        const f_h4_ok: op_contract.Facts(MoeUnifiedS2Arg) = .init(.{
            .act_in = mk(&.{ 9 * 9, 512 }, .bfloat16, 1),
            .inds = mk(&.{72}, .uint32, 2),
            .scores = mk(&.{72}, .bfloat16, 3),
            .gate = mk(&.{9}, .bfloat16, 4),
            .w_q = mk(&.{ 256, 2048, 256 }, .uint8, 5),
            .w_ms = mk(&.{ 256, 2048, 2 }, .uint64, 6),
            .w_s = mk(&.{ 256, 2048, 2 }, .float32, 7),
            .w_scales = null,
            .w_biases = null,
            .w_sdn = mk(&.{ 2048, 512 }, .int8, 8),
            .ms_sdn = null,
            .ws_sdn = mk(&.{ 2, 2048 }, .float32, 9),
            .sd_w_q = null,
            .sd_w_scales = null,
            .sd_w_biases = null,
            .out = mk(&.{ 9, 2048 }, .bfloat16, 10),
        });
        _ = try op_contract.validate(&MOE_UNIFIED_S2_CONTRACT, .metal, &f_h4_ok, .{
            .pack = .hint4l,
            .mode = .form2_m1_16,
            .h_dim = 2048,
            .inter = 512,
            .ns = 512,
            .e_dim = 256,
        });

        var f_h4_no_ms = f_h4_ok;
        f_h4_no_ms.set(.w_ms, null);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S2_CONTRACT, .metal, &f_h4_no_ms, .{
            .pack = .hint4l,
            .mode = .form2_m1_16,
            .h_dim = 2048,
            .inter = 512,
            .ns = 512,
            .e_dim = 256,
        }));

        var f_h4_unaligned = f_h4_ok;
        var wq_bad = mk(&.{ 256, 2048, 256 }, .uint8, 5);
        wq_bad.byte_offset = 4;
        f_h4_unaligned.set(.w_q, wq_bad);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S2_CONTRACT, .metal, &f_h4_unaligned, .{
            .pack = .hint4l,
            .mode = .form2_m1_16,
            .h_dim = 2048,
            .inter = 512,
            .ns = 512,
            .e_dim = 256,
        }));
    }

    // 3. HINT4L S1 refuses k_dim % 1024 != 0 (`k_dim = 512`) and unaligned `w_q`.
    {
        const f_h4_k512: op_contract.Facts(MoeUnifiedS1Arg) = .init(.{
            .x_in = mk(&.{ 4, 512 }, .bfloat16, 1),
            .inds = mk(&.{32}, .uint32, 2),
            .w_q = mk(&.{ 32, 1024, 256 }, .uint8, 3),
            .w_ms = mk(&.{ 32, 1024, 2 }, .uint64, 4),
            .w_s = mk(&.{ 32, 1024, 2 }, .float32, 5),
            .w_scales = null,
            .w_biases = null,
            .w_sgu = mk(&.{ 1024, 512 }, .int8, 6),
            .ms_sgu = null,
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
            .g_w_bf16 = null,
            .gate_out = null,
            .sw_scratch_f32 = mk(&.{ 4 * 9, 512 }, .float32, 8),
            .act_out = mk(&.{ 4 * 9, 512 }, .bfloat16, 9),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &f_h4_k512, .{
            .pack = .hint4l,
            .mode = .form2_m1_16,
            .k_dim = 512,
            .inter = 512,
            .ns = 512,
            .e_dim = 32,
        }));

        var wq_h8_bad = mk(&.{ 32, 1024, 2048 }, .int8, 3);
        wq_h8_bad.byte_offset = 8;
        const f_h8_s1_unaligned: op_contract.Facts(MoeUnifiedS1Arg) = .init(.{
            .x_in = mk(&.{ 1, 2048 }, .bfloat16, 1),
            .inds = mk(&.{8}, .uint32, 2),
            .w_q = wq_h8_bad,
            .w_ms = null,
            .w_s = mk(&.{ 32, 8, 1024 }, .float32, 4),
            .w_scales = null,
            .w_biases = null,
            .w_sgu = mk(&.{ 1024, 2048 }, .int8, 5),
            .ms_sgu = null,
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
            .g_w_bf16 = null,
            .gate_out = null,
            .sw_scratch_f32 = mk(&.{ 9, 512 }, .float32, 8),
            .act_out = mk(&.{ 9, 512 }, .bfloat16, 7),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &f_h8_s1_unaligned, .{
            .pack = .hint8,
            .mode = .decode_m1,
            .k_dim = 2048,
            .inter = 512,
            .ns = 512,
            .e_dim = 32,
        }));
    }

    // 4. N17: oQ4e M=1 decode requires quantized Q8-G64 gate and refuses dense BF16 gate (`g_w_bf16`).
    {
        const f_oq_ok: op_contract.Facts(MoeUnifiedS1Arg) = .init(.{
            .x_in = mk(&.{ 1, 2048 }, .bfloat16, 1),
            .inds = mk(&.{8}, .uint32, 2),
            .w_q = mk(&.{ 32, 1024, 256 }, .uint32, 3),
            .w_ms = null,
            .w_s = null,
            .w_scales = mk(&.{ 32, 1024, 32 }, .bfloat16, 4),
            .w_biases = mk(&.{ 32, 1024, 32 }, .bfloat16, 5),
            .w_sgu = null,
            .ms_sgu = null,
            .ws_sgu = null,
            .sg_w_q = mk(&.{ 512, 512 }, .uint32, 6),
            .sg_w_scales = mk(&.{ 512, 16 }, .bfloat16, 7),
            .sg_w_biases = mk(&.{ 512, 16 }, .bfloat16, 8),
            .su_w_q = mk(&.{ 512, 512 }, .uint32, 9),
            .su_w_scales = mk(&.{ 512, 16 }, .bfloat16, 10),
            .su_w_biases = mk(&.{ 512, 16 }, .bfloat16, 11),
            .g_w_q = mk(&.{ 1, 512 }, .uint32, 12),
            .g_w_scales = mk(&.{ 1, 32 }, .bfloat16, 13),
            .g_w_biases = mk(&.{ 1, 32 }, .bfloat16, 14),
            .g_w_bf16 = null,
            .gate_out = mk(&.{1}, .bfloat16, 15),
            .sw_scratch_f32 = null,
            .act_out = mk(&.{ 9, 512 }, .bfloat16, 16),
        });
        const oq_cfg: MoeUnifiedS1Cfg = .{
            .pack = .oq4e,
            .mode = .decode_m1,
            .k_dim = 2048,
            .inter = 512,
            .ns = 512,
            .e_dim = 32,
        };
        _ = try op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &f_oq_ok, oq_cfg);

        // Missing quantized Q8-G64 gate -> fail-closed InvalidShape.
        var f_no_gate = f_oq_ok;
        f_no_gate.set(.g_w_q, null);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &f_no_gate, oq_cfg));

        // Dense BF16 gate supplied (instead of Q8-G64) -> fail-closed InvalidShape.
        var f_bf16_only = f_oq_ok;
        f_bf16_only.set(.g_w_q, null);
        f_bf16_only.set(.g_w_scales, null);
        f_bf16_only.set(.g_w_biases, null);
        f_bf16_only.set(.g_w_bf16, mk(&.{ 1, 2048 }, .bfloat16, 17));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &f_bf16_only, oq_cfg));

        // Dense BF16 gate supplied alongside Q8-G64 -> fail-closed InvalidShape.
        var f_both_gates = f_oq_ok;
        f_both_gates.set(.g_w_bf16, mk(&.{ 1, 2048 }, .bfloat16, 17));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &f_both_gates, oq_cfg));
    }

    // 5. Fused-router S1 contract (`MOE_UNIFIED_S1_ROUTER_CONTRACT`): valid HINT8/HINT4L/oQ4e,
    //    refuses e_dim < 8, misaligned r_logits, aliasing inds/scores/r_logits, wrong M.
    {
        const f_r_ok: op_contract.Facts(MoeUnifiedS1RouterArg) = .init(.{
            .x_in = mk(&.{ 4, 2048 }, .bfloat16, 1),
            .r_logits = mk(&.{ 4, 256 }, .bfloat16, 2),
            .inds = mk(&.{ 4, 8 }, .uint32, 3),
            .scores = mk(&.{ 4, 8 }, .bfloat16, 4),
            .w_q = mk(&.{ 256, 1024, 2048 }, .int8, 5),
            .w_ms = null,
            .w_s = mk(&.{ 256, 8, 1024 }, .float32, 6),
            .w_scales = null,
            .w_biases = null,
            .w_sgu = mk(&.{ 1024, 2048 }, .int8, 7),
            .ms_sgu = null,
            .ws_sgu = mk(&.{ 8, 1024 }, .float32, 8),
            .sg_w_q = null,
            .sg_w_scales = null,
            .sg_w_biases = null,
            .su_w_q = null,
            .su_w_scales = null,
            .su_w_biases = null,
            .g_w_q = null,
            .g_w_scales = null,
            .g_w_biases = null,
            .g_w_bf16 = null,
            .gate_out = null,
            .sw_scratch_f32 = mk(&.{ 4 * 9, 512 }, .float32, 9),
            .act_out = mk(&.{ 4 * 9, 512 }, .bfloat16, 10),
        });
        const r_cfg: MoeUnifiedS1Cfg = .{
            .pack = .hint8,
            .mode = .form2_m1_16,
            .k_dim = 2048,
            .inter = 512,
            .ns = 512,
            .e_dim = 256,
        };
        _ = try op_contract.validate(&MOE_UNIFIED_S1_ROUTER_CONTRACT, .metal, &f_r_ok, r_cfg);

        // Flat 1D inds/scores `[M*8]` also accepted.
        var f_r_1d = f_r_ok;
        f_r_1d.set(.inds, mk(&.{32}, .uint32, 3));
        f_r_1d.set(.scores, mk(&.{32}, .bfloat16, 4));
        _ = try op_contract.validate(&MOE_UNIFIED_S1_ROUTER_CONTRACT, .metal, &f_r_1d, r_cfg);

        // Refuses e_dim < 8 (`e_dim = 4`).
        var bad_e_cfg = r_cfg;
        bad_e_cfg.e_dim = 4;
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S1_ROUTER_CONTRACT, .metal, &f_r_ok, bad_e_cfg));

        // Refuses misaligned `r_logits` (offset = 4, needs 8B for `uint2` constant loads).
        var f_r_align = f_r_ok;
        var rl_bad = mk(&.{ 4, 256 }, .bfloat16, 2);
        rl_bad.byte_offset = 4;
        f_r_align.set(.r_logits, rl_bad);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S1_ROUTER_CONTRACT, .metal, &f_r_align, r_cfg));

        // Refuses aliasing `scores` with `r_logits` (WO vs RO).
        var f_r_alias = f_r_ok;
        f_r_alias.set(.scores, mk(&.{ 4, 8 }, .bfloat16, 2));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S1_ROUTER_CONTRACT, .metal, &f_r_alias, r_cfg));

        // Refuses `M = 4` on `decode_m1`.
        var dec_cfg = r_cfg;
        dec_cfg.mode = .decode_m1;
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S1_ROUTER_CONTRACT, .metal, &f_r_ok, dec_cfg));
    }

    // 6. HINT4v2 shift variant (`hint4v2_s16d16` u8 `w_ms`):
    //    valid shapes pass, cross-dtype and misaligned/wrong-shape `w_ms` fail closed.
    {
        const f_u64_s1: op_contract.Facts(MoeUnifiedS1Arg) = .init(.{
            .x_in = mk(&.{ 4, 2048 }, .bfloat16, 1),
            .inds = mk(&.{32}, .uint32, 2),
            .w_q = mk(&.{ 32, 1024, 1024 }, .uint8, 3),
            .w_ms = mk(&.{ 32, 1024, 8 }, .uint64, 4),
            .w_s = mk(&.{ 32, 1024, 8 }, .float32, 5),
            .w_scales = null,
            .w_biases = null,
            .w_sgu = mk(&.{ 1024, 2048 }, .int8, 6),
            .ms_sgu = null,
            .ws_sgu = mk(&.{ 8, 1024 }, .float32, 7),
            .sg_w_q = null,
            .sg_w_scales = null,
            .sg_w_biases = null,
            .su_w_q = null,
            .su_w_scales = null,
            .su_w_biases = null,
            .g_w_q = null,
            .g_w_scales = null,
            .g_w_biases = null,
            .g_w_bf16 = null,
            .gate_out = null,
            .sw_scratch_f32 = mk(&.{ 4 * 9, 512 }, .float32, 8),
            .act_out = mk(&.{ 4 * 9, 512 }, .bfloat16, 9),
        });
        // Passing u64 `w_ms` to `hint4v2_s16d16` fails closed with InvalidDType.
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &f_u64_s1, .{
            .pack = .hint4v2_s16d16,
            .mode = .form2_m1_16,
            .k_dim = 2048,
            .inter = 512,
            .ns = 512,
            .e_dim = 32,
        }));

        var f_s16d16_s1 = f_u64_s1;
        f_s16d16_s1.set(.w_ms, mk(&.{ 32, 1024, 128 }, .uint8, 4));
        _ = try op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &f_s16d16_s1, .{
            .pack = .hint4v2_s16d16,
            .mode = .form2_m1_16,
            .k_dim = 2048,
            .inter = 512,
            .ns = 512,
            .e_dim = 32,
        });
        // Passing u8 `w_ms` to `hint4l` fails closed with InvalidDType.
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &f_s16d16_s1, .{
            .pack = .hint4l,
            .mode = .form2_m1_16,
            .k_dim = 2048,
            .inter = 512,
            .ns = 512,
            .e_dim = 32,
        }));
        // Misaligned u8 `w_ms` (offset 8, needs 16) fails closed with InvalidShape.
        var f_s16d16_unaligned = f_s16d16_s1;
        var ms_u8_bad = mk(&.{ 32, 1024, 128 }, .uint8, 4);
        ms_u8_bad.byte_offset = 8;
        f_s16d16_unaligned.set(.w_ms, ms_u8_bad);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &f_s16d16_unaligned, .{
            .pack = .hint4v2_s16d16,
            .mode = .form2_m1_16,
            .k_dim = 2048,
            .inter = 512,
            .ns = 512,
            .e_dim = 32,
        }));

        // S2 `hint4v2_s16d16` valid with u8 `[E, H, INTER/16]` and fails closed with u64 `[E, H, INTER/256]`.
        const f_s16d16_s2: op_contract.Facts(MoeUnifiedS2Arg) = .init(.{
            .act_in = mk(&.{ 4 * 9, 512 }, .bfloat16, 1),
            .inds = mk(&.{32}, .uint32, 2),
            .scores = mk(&.{32}, .bfloat16, 3),
            .gate = mk(&.{4}, .bfloat16, 4),
            .w_q = mk(&.{ 32, 2048, 256 }, .uint8, 5),
            .w_ms = mk(&.{ 32, 2048, 32 }, .uint8, 6),
            .w_s = mk(&.{ 32, 2048, 2 }, .float32, 7),
            .w_scales = null,
            .w_biases = null,
            .w_sdn = mk(&.{ 2048, 512 }, .int8, 8),
            .ms_sdn = null,
            .ws_sdn = mk(&.{ 2, 2048 }, .float32, 9),
            .sd_w_q = null,
            .sd_w_scales = null,
            .sd_w_biases = null,
            .out = mk(&.{ 4, 2048 }, .bfloat16, 10),
        });
        _ = try op_contract.validate(&MOE_UNIFIED_S2_CONTRACT, .metal, &f_s16d16_s2, .{
            .pack = .hint4v2_s16d16,
            .mode = .form2_m1_16,
            .h_dim = 2048,
            .inter = 512,
            .ns = 512,
            .e_dim = 32,
        });
        var f_s16d16_s2_bad_dt = f_s16d16_s2;
        f_s16d16_s2_bad_dt.set(.w_ms, mk(&.{ 32, 2048, 2 }, .uint64, 6));
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&MOE_UNIFIED_S2_CONTRACT, .metal, &f_s16d16_s2_bad_dt, .{
            .pack = .hint4v2_s16d16,
            .mode = .form2_m1_16,
            .h_dim = 2048,
            .inter = 512,
            .ns = 512,
            .e_dim = 32,
        }));

        // S2 backward compatibility (S2): HINT4v2 S2 loads uint2 (8B), so 8B-aligned w_q is accepted (matching base 8bdc9f06).
        {
            var s2_h4_w8 = f_s16d16_s2;
            var wq_8b = mk(&.{ 32, 2048, 256 }, .uint8, 5);
            wq_8b.byte_offset = 8;
            s2_h4_w8.set(.w_q, wq_8b);
            _ = try op_contract.validate(&MOE_UNIFIED_S2_CONTRACT, .metal, &s2_h4_w8, .{
                .pack = .hint4v2_s16d16,
                .mode = .form2_m1_16,
                .h_dim = 2048,
                .inter = 512,
                .ns = 512,
                .e_dim = 32,
            });
        }

        // 7. HINT5v2, HINT6v2 & HINT3v2 (`b256-plane` K*B/8, 16B align on w_q and w_ms) across S1 and S2.
        for ([_]Pack{ .hint5v2_s16d16, .hint6v2_s16d16, .hint3v2_s16d16 }) |pk| {
            const w1_b: usize = hintWeightBytesPerRow(pk, 2048);
            const w2_b: usize = hintWeightBytesPerRow(pk, 512);
            var s1_ok = f_s16d16_s1;
            s1_ok.set(.w_q, mk(&.{ 32, 1024, w1_b }, .uint8, 3));
            _ = try op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &s1_ok, .{
                .pack = pk,
                .mode = .form2_m1_16,
                .k_dim = 2048,
                .inter = 512,
                .ns = 512,
                .e_dim = 32,
            });
            // Wrong byte width (K/2) fails closed.
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &f_s16d16_s1, .{
                .pack = pk,
                .mode = .form2_m1_16,
                .k_dim = 2048,
                .inter = 512,
                .ns = 512,
                .e_dim = 32,
            }));
            // 8B misaligned w_q or w_ms fails closed.
            var s1_w8 = s1_ok;
            var s1_wq_bad = mk(&.{ 32, 1024, w1_b }, .uint8, 3);
            s1_wq_bad.byte_offset = 8;
            s1_w8.set(.w_q, s1_wq_bad);
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &s1_w8, .{
                .pack = pk,
                .mode = .form2_m1_16,
                .k_dim = 2048,
                .inter = 512,
                .ns = 512,
                .e_dim = 32,
            }));
            var s1_m8 = s1_ok;
            var s1_ms_bad = mk(&.{ 32, 1024, 128 }, .uint8, 4);
            s1_ms_bad.byte_offset = 8;
            s1_m8.set(.w_ms, s1_ms_bad);
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &s1_m8, .{
                .pack = pk,
                .mode = .form2_m1_16,
                .k_dim = 2048,
                .inter = 512,
                .ns = 512,
                .e_dim = 32,
            }));

            var s2_ok = f_s16d16_s2;
            s2_ok.set(.w_q, mk(&.{ 32, 2048, w2_b }, .uint8, 5));
            _ = try op_contract.validate(&MOE_UNIFIED_S2_CONTRACT, .metal, &s2_ok, .{
                .pack = pk,
                .mode = .form2_m1_16,
                .h_dim = 2048,
                .inter = 512,
                .ns = 512,
                .e_dim = 32,
            });
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S2_CONTRACT, .metal, &f_s16d16_s2, .{
                .pack = pk,
                .mode = .form2_m1_16,
                .h_dim = 2048,
                .inter = 512,
                .ns = 512,
                .e_dim = 32,
            }));
            var s2_w8 = s2_ok;
            var s2_wq_bad = mk(&.{ 32, 2048, w2_b }, .uint8, 5);
            s2_wq_bad.byte_offset = 8;
            s2_w8.set(.w_q, s2_wq_bad);
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S2_CONTRACT, .metal, &s2_w8, .{
                .pack = pk,
                .mode = .form2_m1_16,
                .h_dim = 2048,
                .inter = 512,
                .ns = 512,
                .e_dim = 32,
            }));
            var s2_m8 = s2_ok;
            var s2_ms_bad = mk(&.{ 32, 2048, 32 }, .uint8, 6);
            s2_ms_bad.byte_offset = 8;
            s2_m8.set(.w_ms, s2_ms_bad);
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S2_CONTRACT, .metal, &s2_m8, .{
                .pack = pk,
                .mode = .form2_m1_16,
                .h_dim = 2048,
                .inter = 512,
                .ns = 512,
                .e_dim = 32,
            }));
        }

        // 8. HINT2v2 G8M5 (`w_q` 16B aligned K/4, `w_ms` 4B aligned (K/256)*20) across S1 and S2:
        //    accepts 4B-aligned `w_ms` (incl. odd 20B block stride), refuses 8B `w_q` and 2B `w_ms`.
        {
            const w1_b: usize = hintWeightBytesPerRow(.hint2v2_g8m5, 2048); // 512
            const w2_b: usize = hintWeightBytesPerRow(.hint2v2_g8m5, 512); // 128
            const m1_b: usize = HintPromptFormat.hint2v2_g8m5.msLastDim(2048); // 160
            const m2_b: usize = HintPromptFormat.hint2v2_g8m5.msLastDim(512); // 40

            var s1_ok = f_s16d16_s1;
            s1_ok.set(.w_q, mk(&.{ 32, 1024, w1_b }, .uint8, 3));
            var s1_ms4 = mk(&.{ 32, 1024, m1_b }, .uint8, 4);
            s1_ms4.byte_offset = 4; // 4B alignment MUST pass (odd 20B block stride)
            s1_ok.set(.w_ms, s1_ms4);
            _ = try op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &s1_ok, .{
                .pack = .hint2v2_g8m5,
                .mode = .form2_m1_16,
                .k_dim = 2048,
                .inter = 512,
                .ns = 512,
                .e_dim = 32,
            });
            // 8B misaligned w_q fails closed.
            var s1_w8 = s1_ok;
            var s1_wq_bad = mk(&.{ 32, 1024, w1_b }, .uint8, 3);
            s1_wq_bad.byte_offset = 8;
            s1_w8.set(.w_q, s1_wq_bad);
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &s1_w8, .{
                .pack = .hint2v2_g8m5,
                .mode = .form2_m1_16,
                .k_dim = 2048,
                .inter = 512,
                .ns = 512,
                .e_dim = 32,
            }));
            // 2B misaligned w_ms fails closed.
            var s1_m2 = s1_ok;
            var s1_ms_bad = mk(&.{ 32, 1024, m1_b }, .uint8, 4);
            s1_ms_bad.byte_offset = 2;
            s1_m2.set(.w_ms, s1_ms_bad);
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &s1_m2, .{
                .pack = .hint2v2_g8m5,
                .mode = .form2_m1_16,
                .k_dim = 2048,
                .inter = 512,
                .ns = 512,
                .e_dim = 32,
            }));

            var s2_ok = f_s16d16_s2;
            s2_ok.set(.w_q, mk(&.{ 32, 2048, w2_b }, .uint8, 5));
            var s2_ms4 = mk(&.{ 32, 2048, m2_b }, .uint8, 6);
            s2_ms4.byte_offset = 4;
            s2_ok.set(.w_ms, s2_ms4);
            _ = try op_contract.validate(&MOE_UNIFIED_S2_CONTRACT, .metal, &s2_ok, .{
                .pack = .hint2v2_g8m5,
                .mode = .form2_m1_16,
                .h_dim = 2048,
                .inter = 512,
                .ns = 512,
                .e_dim = 32,
            });
            var s2_w8 = s2_ok;
            var s2_wq_bad = mk(&.{ 32, 2048, w2_b }, .uint8, 5);
            s2_wq_bad.byte_offset = 8;
            s2_w8.set(.w_q, s2_wq_bad);
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S2_CONTRACT, .metal, &s2_w8, .{
                .pack = .hint2v2_g8m5,
                .mode = .form2_m1_16,
                .h_dim = 2048,
                .inter = 512,
                .ns = 512,
                .e_dim = 32,
            }));
            var s2_m2 = s2_ok;
            var s2_ms_bad = mk(&.{ 32, 2048, m2_b }, .uint8, 6);
            s2_ms_bad.byte_offset = 2;
            s2_m2.set(.w_ms, s2_ms_bad);
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S2_CONTRACT, .metal, &s2_m2, .{
                .pack = .hint2v2_g8m5,
                .mode = .form2_m1_16,
                .h_dim = 2048,
                .inter = 512,
                .ns = 512,
                .e_dim = 32,
            }));
        }

        // 9. Served HINTv2 trunk SharedDecoder pairs (`(H4, H6)` = HINT6-E4-P4, `(H3, H5)` = HINT5-E3-P4, `(H2, H4)` = HINT4-E2-P4):
        //    row-major `[N, K/16]` `ms_sgu`/`ms_sdn`, single-owner alignments & widths, fail-closed refusals
        //    (including unserved pairs `(H4,H4)`, `(H4,H5)`, `(H5,H5)`, `(H6,H6)`).
        for (SHARED_HINT_PAIRS) |pair| {
            const pk = pair.pack;
            const sh = pair.shared;
            const r_fmt = packHintFormat(pk).?;
            const r_s1_b: usize = hintWeightBytesPerRow(pk, 2048);
            const r_s1_ms: usize = r_fmt.msLastDim(2048);
            const sh_s1_b: usize = sh.weightBytesPerRow(2048);
            const r_s2_b: usize = hintWeightBytesPerRow(pk, 512);
            const r_s2_ms: usize = r_fmt.msLastDim(512);
            const sh_s2_b: usize = sh.weightBytesPerRow(512);

            var s1_sh = f_s16d16_s1;
            s1_sh.set(.w_q, mk(&.{ 32, 1024, r_s1_b }, .uint8, 3));
            s1_sh.set(.w_ms, mk(&.{ 32, 1024, r_s1_ms }, .uint8, 4));
            s1_sh.set(.w_sgu, mk(&.{ 1024, sh_s1_b }, .uint8, 6));
            s1_sh.set(.ms_sgu, mk(&.{ 1024, sh.msLastDim(2048) }, .uint8, 11));
            _ = try op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &s1_sh, .{
                .pack = pk,
                .shared_format = sh,
                .mode = .form2_m1_16,
                .k_dim = 2048,
                .inter = 512,
                .ns = 512,
                .e_dim = 32,
            });
            // Missing ms_sgu fails closed.
            var s1_no_ms = s1_sh;
            s1_no_ms.set(.ms_sgu, null);
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &s1_no_ms, .{
                .pack = pk,
                .shared_format = sh,
                .mode = .form2_m1_16,
                .k_dim = 2048,
                .inter = 512,
                .ns = 512,
                .e_dim = 32,
            }));
            // Stray ms_sgu with shared_format == null fails closed.
            var s1_stray_ms = f_s16d16_s1;
            s1_stray_ms.set(.w_q, mk(&.{ 32, 1024, r_s1_b }, .uint8, 3));
            s1_stray_ms.set(.w_ms, mk(&.{ 32, 1024, r_s1_ms }, .uint8, 4));
            s1_stray_ms.set(.ms_sgu, mk(&.{ 1024, 128 }, .uint8, 11));
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &s1_stray_ms, .{
                .pack = pk,
                .shared_format = null,
                .mode = .form2_m1_16,
                .k_dim = 2048,
                .inter = 512,
                .ns = 512,
                .e_dim = 32,
            }));
            // 8B misaligned ms_sgu fails closed.
            var s1_ms8 = s1_sh;
            var ms_sgu_bad = mk(&.{ 1024, sh.msLastDim(2048) }, .uint8, 11);
            ms_sgu_bad.byte_offset = 8;
            s1_ms8.set(.ms_sgu, ms_sgu_bad);
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &s1_ms8, .{
                .pack = pk,
                .shared_format = sh,
                .mode = .form2_m1_16,
                .k_dim = 2048,
                .inter = 512,
                .ns = 512,
                .e_dim = 32,
            }));

            var s2_sh = f_s16d16_s2;
            s2_sh.set(.w_q, mk(&.{ 32, 2048, r_s2_b }, .uint8, 5));
            s2_sh.set(.w_ms, mk(&.{ 32, 2048, r_s2_ms }, .uint8, 6));
            s2_sh.set(.w_sdn, mk(&.{ 2048, sh_s2_b }, .uint8, 8));
            s2_sh.set(.ms_sdn, mk(&.{ 2048, sh.msLastDim(512) }, .uint8, 12));
            _ = try op_contract.validate(&MOE_UNIFIED_S2_CONTRACT, .metal, &s2_sh, .{
                .pack = pk,
                .shared_format = sh,
                .mode = .form2_m1_16,
                .h_dim = 2048,
                .inter = 512,
                .ns = 512,
                .e_dim = 32,
            });
            // S2 w_sdn alignment reads HintFormatFacts.s2_w_align_bytes (8B accepted for H4, refused for H5/H6).
            var s2_w8 = s2_sh;
            var wsdn_8 = mk(&.{ 2048, sh_s2_b }, .uint8, 8);
            wsdn_8.byte_offset = 8;
            s2_w8.set(.w_sdn, wsdn_8);
            if (sh == .hint4v2_s16d16) {
                _ = try op_contract.validate(&MOE_UNIFIED_S2_CONTRACT, .metal, &s2_w8, .{
                    .pack = pk,
                    .shared_format = sh,
                    .mode = .form2_m1_16,
                    .h_dim = 2048,
                    .inter = 512,
                    .ns = 512,
                    .e_dim = 32,
                });
            } else {
                try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S2_CONTRACT, .metal, &s2_w8, .{
                    .pack = pk,
                    .shared_format = sh,
                    .mode = .form2_m1_16,
                    .h_dim = 2048,
                    .inter = 512,
                    .ns = 512,
                    .e_dim = 32,
                }));
            }
        }
        // Unsupported / unserved (pack, shared_format) combos fail closed with InvalidDType across S1, S1Router, and S2.
        var f_s16d16_s1r = op_contract.Facts(MoeUnifiedS1RouterArg).init(.{
            .x_in = mk(&.{ 1, 2048 }, .bfloat16, 1),
            .r_logits = mk(&.{ 1, 32 }, .bfloat16, 13),
            .inds = mk(&.{8}, .uint32, 2),
            .scores = mk(&.{8}, .bfloat16, 14),
            .w_q = mk(&.{ 32, 1024, 1024 }, .uint8, 3),
            .w_ms = mk(&.{ 32, 1024, 128 }, .uint8, 4),
            .w_s = mk(&.{ 32, 1024, 8 }, .float32, 5),
            .w_scales = null,
            .w_biases = null,
            .w_sgu = mk(&.{ 1024, 1024 }, .uint8, 6),
            .ms_sgu = mk(&.{ 1024, 128 }, .uint8, 11),
            .ws_sgu = mk(&.{ 8, 1024 }, .float32, 7),
            .sg_w_q = null,
            .sg_w_scales = null,
            .sg_w_biases = null,
            .su_w_q = null,
            .su_w_scales = null,
            .su_w_biases = null,
            .g_w_q = null,
            .g_w_scales = null,
            .g_w_biases = null,
            .g_w_bf16 = null,
            .gate_out = null,
            .sw_scratch_f32 = mk(&.{4608}, .float32, 9),
            .act_out = mk(&.{4608}, .bfloat16, 8),
        });
        for ([_]struct { pack: Pack, shared: HintPromptFormat }{
            .{ .pack = .hint4v2_s16d16, .shared = .hint4l },
            .{ .pack = .hint4v2_s16d16, .shared = .hint2v2_g8m5 },
            .{ .pack = .hint4v2_s16d16, .shared = .hint4v2_s16d16 },
            .{ .pack = .hint4v2_s16d16, .shared = .hint5v2_s16d16 },
            .{ .pack = .hint2v2_g8m5, .shared = .hint2v2_g8m5 },
            .{ .pack = .hint2v2_g8m5, .shared = .hint5v2_s16d16 },
            .{ .pack = .hint2v2_g8m5, .shared = .hint6v2_s16d16 },
            .{ .pack = .hint5v2_s16d16, .shared = .hint4v2_s16d16 },
            .{ .pack = .hint5v2_s16d16, .shared = .hint5v2_s16d16 },
            .{ .pack = .hint6v2_s16d16, .shared = .hint6v2_s16d16 },
        }) |bad_pair| {
            try std.testing.expectError(error.InvalidDType, op_contract.validate(&MOE_UNIFIED_S1_CONTRACT, .metal, &f_s16d16_s1, .{
                .pack = bad_pair.pack,
                .shared_format = bad_pair.shared,
                .mode = .form2_m1_16,
                .k_dim = 2048,
                .inter = 512,
                .ns = 512,
                .e_dim = 32,
            }));
            try std.testing.expectError(error.InvalidDType, op_contract.validate(&MOE_UNIFIED_S1_ROUTER_CONTRACT, .metal, &f_s16d16_s1r, .{
                .pack = bad_pair.pack,
                .shared_format = bad_pair.shared,
                .mode = .form2_m1_16,
                .k_dim = 2048,
                .inter = 512,
                .ns = 512,
                .e_dim = 32,
            }));
            try std.testing.expectError(error.InvalidDType, op_contract.validate(&MOE_UNIFIED_S2_CONTRACT, .metal, &f_s16d16_s2, .{
                .pack = bad_pair.pack,
                .shared_format = bad_pair.shared,
                .mode = .form2_m1_16,
                .h_dim = 2048,
                .inter = 512,
                .ns = 512,
                .e_dim = 32,
            }));
        }
    }
}

test "moe_unified: exported fused-router M ceilings pin oQ4e to M==1 and Form-2 to VERIFY_DISPATCH_MAX_M" {
    try std.testing.expectEqual(@as(u32, 1), FUSED_ROUTER_MAX_M_OQ4E);
    try std.testing.expectEqual(VERIFY_DISPATCH_MAX_M, FUSED_ROUTER_MAX_M_FORM2);
    for (std.enums.values(Pack)) |pk| {
        const want: u32 = if (pk == .oq4e) 1 else VERIFY_DISPATCH_MAX_M;
        try std.testing.expectEqual(want, fusedRouterMaxM(pk));
    }

    const mk = struct {
        fn f(dims: []const i32, dtype: qs.DType, buf_id: u64) op_contract.ArgFacts {
            var shape: [8]i32 = @splat(0);
            var strides: [8]i64 = @splat(0);
            var stride: i64 = 1;
            var i: usize = dims.len;
            while (i > 0) {
                i -= 1;
                shape[i] = dims[i];
                strides[i] = stride;
                stride *= dims[i];
            }
            return .{
                .ndim = @intCast(dims.len),
                .shape = shape,
                .strides = strides,
                .dtype = dtype,
                .buf_id = buf_id,
                .byte_offset = 0,
                .buf_len_bytes = @as(usize, @intCast(stride)) * dtype.byteSize(),
            };
        }
    }.f;

    // Form-1 oQ4e fused-router S1 refuses M=2 even if caller requests `.form2_m1_16`.
    const f_oq_m2: op_contract.Facts(MoeUnifiedS1RouterArg) = .init(.{
        .x_in = mk(&.{ 2, 2048 }, .bfloat16, 1),
        .r_logits = mk(&.{ 2, 32 }, .bfloat16, 2),
        .inds = mk(&.{ 2, 8 }, .uint32, 3),
        .scores = mk(&.{ 2, 8 }, .bfloat16, 4),
        .w_q = mk(&.{ 32, 1024, 256 }, .uint32, 5),
        .w_ms = null,
        .w_s = null,
        .w_scales = mk(&.{ 32, 1024, 32 }, .bfloat16, 6),
        .w_biases = mk(&.{ 32, 1024, 32 }, .bfloat16, 7),
        .w_sgu = null,
        .ms_sgu = null,
        .ws_sgu = null,
        .sg_w_q = mk(&.{ 512, 512 }, .uint32, 8),
        .sg_w_scales = mk(&.{ 512, 16 }, .bfloat16, 9),
        .sg_w_biases = mk(&.{ 512, 16 }, .bfloat16, 10),
        .su_w_q = mk(&.{ 512, 512 }, .uint32, 11),
        .su_w_scales = mk(&.{ 512, 16 }, .bfloat16, 12),
        .su_w_biases = mk(&.{ 512, 16 }, .bfloat16, 13),
        .g_w_q = mk(&.{ 1, 512 }, .uint32, 14),
        .g_w_scales = mk(&.{ 1, 32 }, .bfloat16, 15),
        .g_w_biases = mk(&.{ 1, 32 }, .bfloat16, 16),
        .g_w_bf16 = null,
        .gate_out = mk(&.{1}, .bfloat16, 17),
        .sw_scratch_f32 = null,
        .act_out = mk(&.{ 2 * 4608 }, .bfloat16, 18),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_UNIFIED_S1_ROUTER_CONTRACT, .metal, &f_oq_m2, .{
        .pack = .oq4e,
        .mode = .form2_m1_16,
        .k_dim = 2048,
        .inter = 512,
        .ns = 512,
        .e_dim = 32,
    }));
}
