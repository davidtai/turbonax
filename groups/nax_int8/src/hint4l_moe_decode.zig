// SPDX-License-Identifier: Apache-2.0
//! Fail-closed OpContract dispatchers & single-owner Domains for Decode HINT4L-G16 MoE:
//!   - Stage-1 (`HINT4_MOE_MODE == 15`, `WITH_SHARED_S1 == 1`, `FAST_ROWS_SG == 2`, `SGS == 2`):
//!     `L79` (`M=1`) -> `nax_int8_hint4l_moe_gemv_s1_shared_fast_sgs2_r2_m1_bf16`
//!     `L95` (`M=2`) -> `nax_int8_hint4l_moe_gemv_s1_shared_fast_sgs2_r2_m2_bf16`
//!     `L35` (`M=3`) -> `nax_int8_hint4l_moe_gemv_s1_shared_fast_sgs2_r2_m3_bf16`
//!   - Stage-2 (`HINT4_MOE_MODE == 3`, `WITH_SHARED == 2`, `INLINE_ACT_ROT == 0`, `ROWS_SG == 1`, `GROUP_SIZE == 16`):
//!     `L80` (`M=1`) -> `nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m1_bf16`
//!     `L96` (`M=2`) -> `nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m2_bf16`
//!     `L36` (`M=3`) -> `nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m3_bf16`

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const graphs = @import("graphs.zig");
const dispatch = @import("dispatch.zig");
const fusion_gen = @import("turbonax_fusion_generated");

const op_contract = qs.op_contract;

pub const S1_K: u32 = graphs.H4_DECODE_S1_K; // 2048
pub const S1_N: u32 = graphs.H4_DECODE_S1_N; // 1024
pub const S1_TOPK: u32 = graphs.H4_DECODE_S1_TOPK; // 8
pub const S1_NB: u32 = S1_K / 256; // 8
pub const S1_FAST_ROWS_SG: u32 = graphs.H4_DECODE_S1_FAST_ROWS_SG; // 2
pub const S1_SGS: u32 = graphs.H4_DECODE_S1_SGS; // 2
pub const S1_N_BLOCKS: u32 = (S1_N + S1_SGS * S1_FAST_ROWS_SG - 1) / (S1_SGS * S1_FAST_ROWS_SG); // 256

pub const S2_K_OUT: u32 = graphs.H4_DECODE_S2_K_OUT; // 2048
pub const S2_INTER: u32 = graphs.H4_DECODE_S2_INTER; // 512
pub const S2_TOPK: u32 = graphs.H4_DECODE_S2_TOPK; // 8
pub const S2_NB: u32 = S2_INTER / 256; // 2
pub const S2_NT: u32 = 256;
pub const S2_N_BLOCKS: u32 = (S2_K_OUT + 7) / 8; // 256
pub const S2_SMEM_BYTES: u32 = graphs.H4_DECODE_S2_SMEM_BYTES; // 1536

/// Single-owner served domain for Decode HINT4L-G16 Stage-1 (`L79`, `L95`, `L35`).
pub const Hint4lDecodeS1Domain = struct {
    min_m: u32 = 1,
    max_m: u32 = graphs.H4_DECODE_S1_MAX_M, // 3
    k_dim: u32 = S1_K, // 2048
    n_dim: u32 = S1_N, // 1024
    topk: u32 = S1_TOPK, // 8
    min_e: u32 = 1,
    max_e: u32 = graphs.SUPPORTED_EXPERTS, // 256
    x_align_bytes: usize = 16, // uint4 loads over bf16
    w_align_bytes: usize = 16, // uint4 loads over packed u8
    ms_align_bytes: usize = 8, // u64 loads
    w_sgu_align_bytes: usize = 16, // uint4 loads over int8
};

pub const HINT4L_DECODE_S1_DOMAIN: Hint4lDecodeS1Domain = .{};

/// Single-owner served domain for Decode HINT4L-G16 Stage-2 (`L80`, `L96`, `L36`).
pub const Hint4lDecodeS2Domain = struct {
    min_m: u32 = 1,
    max_m: u32 = graphs.H4_DECODE_MAX_M, // 8
    k_out: u32 = S2_K_OUT, // 2048
    inter: u32 = S2_INTER, // 512
    topk: u32 = S2_TOPK, // 8
    min_e: u32 = 1,
    max_e: u32 = graphs.SUPPORTED_EXPERTS, // 256
    act_align_bytes: usize = 8, // vec<bfloat, 4> loads
    w_dn_align_bytes: usize = 8, // uint2 loads
    ms_dn_align_bytes: usize = 8, // u64 loads
    w_sdn_align_bytes: usize = 16, // uint4 loads
};

pub const HINT4L_DECODE_S2_DOMAIN: Hint4lDecodeS2Domain = .{};

fn bufSlot(comptime root: fusion.tree.Root, comptime name: []const u8) u32 {
    const abi = comptime blk: {
        @setEvalBranchQuota(200_000);
        break :blk fusion.params.deriveRootAbiLayout(root, .metal);
    };
    inline for (abi.buffers) |buf| {
        if (std.mem.eql(u8, buf.name, name)) return buf.index;
    }
    @compileError("missing buffer slot: " ++ name);
}

fn assertZeroParams(comptime root: fusion.tree.Root) void {
    const abi = comptime blk: {
        @setEvalBranchQuota(200_000);
        break :blk fusion.params.deriveRootAbiLayout(root, .metal);
    };
    if (abi.hasParamsBinding()) @compileError("expected zero scalar params on specialized decode graph");
}

fn graphNameFromBundle(bundle: qs.KernelBundle) []const u8 {
    const raw: []const u8 = bundle.fn_name_z;
    return if (std.mem.startsWith(u8, raw, "qs_fus__")) raw[8..] else if (std.mem.startsWith(u8, raw, "qs_")) raw[3..] else raw;
}

// ── 1. Stage-1 Decode HINT4L-G16 + Inline Shared Expert (`L79`, `L95`, `L35`) ─

pub const Hint4lDecodeS1Spec = struct {
    /// `[M, 2048]` bf16, 16-byte aligned.
    x_rot: qs.Tensor,
    /// `[E, 1024, 1024]` u8 (packed 4-bit HINT4L-G16), 16-byte aligned.
    w: qs.Tensor,
    /// `[E, 1024, 8]` u64 (16 4-bit micro-scale indices per 256-block), 8-byte aligned.
    ms: qs.Tensor,
    /// `[E, 1024, 8]` f32 (block scales).
    ws: qs.Tensor,
    /// `[M * 8]` u32 (flat router top-k expert indices).
    inds: qs.Tensor,
    /// `[1024, 2048]` i8 (shared expert gate+up weights), 16-byte aligned.
    w_sgu: qs.Tensor,
    /// `[8, 1024]` f32 (shared expert block scales, `[NB, N]` layout).
    ws_sgu: qs.Tensor,
    /// `[M * 9, 1024]` bf16 (`[0..M*8)` routed, `[M*8..M*9)` shared).
    y: qs.Tensor,
};

pub const Hint4lDecodeS1Arg = enum(u8) { x_rot, w, ms, ws, inds, w_sgu, ws_sgu, y };

pub const Hint4lDecodeS1Dims = struct {
    m_tok: u32,
    e_cnt: u32,
    total_pairs: u32,
    total_rows: u32,
};

fn validateHint4lDecodeS1Dims(
    facts: *const op_contract.Facts(Hint4lDecodeS1Arg),
    _: void,
) op_contract.Error!op_contract.Need(Hint4lDecodeS1Arg, Hint4lDecodeS1Dims) {
    const dom = HINT4L_DECODE_S1_DOMAIN;
    const xf = facts.get(.x_rot) orelse return error.InvalidShape;
    const wf = facts.get(.w) orelse return error.InvalidShape;
    const msf = facts.get(.ms) orelse return error.InvalidShape;
    const wsf = facts.get(.ws) orelse return error.InvalidShape;
    const indf = facts.get(.inds) orelse return error.InvalidShape;
    const wsgu = facts.get(.w_sgu) orelse return error.InvalidShape;
    const wssgu = facts.get(.ws_sgu) orelse return error.InvalidShape;
    const yf = facts.get(.y) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    if (m < dom.min_m or m > dom.max_m) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(xf.shape[1]) != dom.k_dim) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(xf, dom.x_align_bytes) or
        !op_contract.isByteOffsetAligned(wf, dom.w_align_bytes) or
        !op_contract.isByteOffsetAligned(msf, dom.ms_align_bytes) or
        !op_contract.isByteOffsetAligned(wsgu, dom.w_sgu_align_bytes))
        return error.InvalidShape;

    const e = try op_contract.checkedPosDimU32(wf.shape[0]);
    if (e < dom.min_e or e > dom.max_e) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(wf.shape[1]) != dom.n_dim or
        try op_contract.checkedPosDimU32(wf.shape[2]) != dom.k_dim / 2)
        return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(msf.shape[0]) != e or
        try op_contract.checkedPosDimU32(msf.shape[1]) != dom.n_dim or
        try op_contract.checkedPosDimU32(msf.shape[2]) != S1_NB)
        return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(wsf.shape[0]) != e or
        try op_contract.checkedPosDimU32(wsf.shape[1]) != dom.n_dim or
        try op_contract.checkedPosDimU32(wsf.shape[2]) != S1_NB)
        return error.InvalidShape;

    const total_pairs: u32 = m * dom.topk;
    const total_rows: u32 = total_pairs + m;
    if (try op_contract.checkedPosDimU32(indf.shape[0]) != total_pairs) return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(wsgu.shape[0]) != dom.n_dim or
        try op_contract.checkedPosDimU32(wsgu.shape[1]) != dom.k_dim)
        return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(wssgu.shape[0]) != S1_NB or
        try op_contract.checkedPosDimU32(wssgu.shape[1]) != dom.n_dim)
        return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(yf.shape[0]) != total_rows or
        try op_contract.checkedPosDimU32(yf.shape[1]) != dom.n_dim)
        return error.InvalidShape;

    return .{
        .dims = .{ .m_tok = m, .e_cnt = e, .total_pairs = total_pairs, .total_rows = total_rows },
        .elems = .init(.{
            .x_rot = @as(usize, m) * @as(usize, dom.k_dim),
            .w = @as(usize, e) * @as(usize, dom.n_dim) * @as(usize, dom.k_dim / 2),
            .ms = @as(usize, e) * @as(usize, dom.n_dim) * @as(usize, S1_NB),
            .ws = @as(usize, e) * @as(usize, dom.n_dim) * @as(usize, S1_NB),
            .inds = @as(usize, total_pairs),
            .w_sgu = @as(usize, dom.n_dim) * @as(usize, dom.k_dim),
            .ws_sgu = @as(usize, S1_NB) * @as(usize, dom.n_dim),
            .y = @as(usize, total_rows) * @as(usize, dom.n_dim),
        }),
    };
}

pub const HINT4L_DECODE_S1_CONTRACT: op_contract.OpContract(Hint4lDecodeS1Arg, dispatch.Route, void, Hint4lDecodeS1Dims) = .{
    .args = .init(.{
        .x_rot = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.uint8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ms = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.uint64), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ws = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .inds = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_sgu = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ws_sgu = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        fusion_gen.nax_int8_hint4l_moe_gemv_s1_shared_fast_sgs2_r2_m1_bf16_metal_fn,
        fusion_gen.nax_int8_hint4l_moe_gemv_s1_shared_fast_sgs2_r2_m2_bf16_metal_fn,
        fusion_gen.nax_int8_hint4l_moe_gemv_s1_shared_fast_sgs2_r2_m3_bf16_metal_fn,
        fusion_gen.nax_int8_hint4l_moe_gemv_s1_shared_exact_sgs2_r2_m1_bf16_metal_fn,
        fusion_gen.nax_int8_hint4l_moe_gemv_s1_shared_exact_sgs2_r2_m2_bf16_metal_fn,
        fusion_gen.nax_int8_hint4l_moe_gemv_s1_shared_exact_sgs2_r2_m3_bf16_metal_fn,
    } }),
    .dims = validateHint4lDecodeS1Dims,
};

pub const HINT4L_DECODE_S1_BUNDLES: [3]qs.KernelBundle = .{
    .{
        .fn_name_z = fusion_gen.nax_int8_hint4l_moe_gemv_s1_shared_fast_sgs2_r2_m1_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_hint4l_moe_gemv_s1_shared_fast_sgs2_r2_m1_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_hint4l_moe_gemv_s1_shared_fast_sgs2_r2_m1_bf16_metal_math_mode,
    },
    .{
        .fn_name_z = fusion_gen.nax_int8_hint4l_moe_gemv_s1_shared_fast_sgs2_r2_m2_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_hint4l_moe_gemv_s1_shared_fast_sgs2_r2_m2_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_hint4l_moe_gemv_s1_shared_fast_sgs2_r2_m2_bf16_metal_math_mode,
    },
    .{
        .fn_name_z = fusion_gen.nax_int8_hint4l_moe_gemv_s1_shared_fast_sgs2_r2_m3_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_hint4l_moe_gemv_s1_shared_fast_sgs2_r2_m3_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_hint4l_moe_gemv_s1_shared_fast_sgs2_r2_m3_bf16_metal_math_mode,
    },
};

pub const HINT4L_DECODE_S1_EXACT_BUNDLES: [3]qs.KernelBundle = .{
    .{
        .fn_name_z = fusion_gen.nax_int8_hint4l_moe_gemv_s1_shared_exact_sgs2_r2_m1_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_hint4l_moe_gemv_s1_shared_exact_sgs2_r2_m1_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_hint4l_moe_gemv_s1_shared_exact_sgs2_r2_m1_bf16_metal_math_mode,
    },
    .{
        .fn_name_z = fusion_gen.nax_int8_hint4l_moe_gemv_s1_shared_exact_sgs2_r2_m2_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_hint4l_moe_gemv_s1_shared_exact_sgs2_r2_m2_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_hint4l_moe_gemv_s1_shared_exact_sgs2_r2_m2_bf16_metal_math_mode,
    },
    .{
        .fn_name_z = fusion_gen.nax_int8_hint4l_moe_gemv_s1_shared_exact_sgs2_r2_m3_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_hint4l_moe_gemv_s1_shared_exact_sgs2_r2_m3_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_hint4l_moe_gemv_s1_shared_exact_sgs2_r2_m3_bf16_metal_math_mode,
    },
};

pub fn stage1BundleForM(m_tok: u32) op_contract.Error!qs.KernelBundle {
    if (m_tok < HINT4L_DECODE_S1_DOMAIN.min_m or m_tok > HINT4L_DECODE_S1_DOMAIN.max_m) return error.InvalidShape;
    return HINT4L_DECODE_S1_BUNDLES[m_tok - 1];
}

pub fn stage1ExactBundleForM(m_tok: u32) op_contract.Error!qs.KernelBundle {
    if (m_tok < HINT4L_DECODE_S1_DOMAIN.min_m or m_tok > HINT4L_DECODE_S1_DOMAIN.max_m) return error.InvalidShape;
    return HINT4L_DECODE_S1_EXACT_BUNDLES[m_tok - 1];
}

fn encodeHint4lMoeDecodeS1Impl(
    comptime exact_shared: bool,
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: Hint4lDecodeS1Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    comptime {
        const s1_roots = [_]fusion.tree.Root{
            graphs.graph_nax_int8_hint4l_moe_gemv_s1_shared_fast_sgs2_r2_m1_bf16.single,
            graphs.graph_nax_int8_hint4l_moe_gemv_s1_shared_fast_sgs2_r2_m2_bf16.single,
            graphs.graph_nax_int8_hint4l_moe_gemv_s1_shared_fast_sgs2_r2_m3_bf16.single,
            graphs.graph_nax_int8_hint4l_moe_gemv_s1_shared_exact_sgs2_r2_m1_bf16.single,
            graphs.graph_nax_int8_hint4l_moe_gemv_s1_shared_exact_sgs2_r2_m2_bf16.single,
            graphs.graph_nax_int8_hint4l_moe_gemv_s1_shared_exact_sgs2_r2_m3_bf16.single,
        };
        const r1 = s1_roots[0];
        for (s1_roots) |ri| {
            assertZeroParams(ri);
            for ([_][]const u8{ "x_rot", "w", "ms", "ws", "inds", "w_sgu", "ws_sgu", "y" }) |nm| {
                if (bufSlot(r1, nm) != bufSlot(ri, nm))
                    @compileError("Stage-1 m1..m3 buffer slot mismatch: " ++ nm);
            }
        }
    }
    const facts: op_contract.Facts(Hint4lDecodeS1Arg) = .init(.{
        .x_rot = spec.x_rot.facts(),
        .w = spec.w.facts(),
        .ms = spec.ms.facts(),
        .ws = spec.ws.facts(),
        .inds = spec.inds.facts(),
        .w_sgu = spec.w_sgu.facts(),
        .ws_sgu = spec.ws_sgu.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&HINT4L_DECODE_S1_CONTRACT, .metal, &facts, {});
    const tg: [3]u32 = .{ 32, S1_SGS, 1 };
    if (pso.max_tg_threads < tg[0] * tg[1]) return error.InvalidShape;
    const grid: [3]u32 = .{ 1, S1_N_BLOCKS, v.dims.total_rows };
    const bundle = if (exact_shared) try stage1ExactBundleForM(v.dims.m_tok) else try stage1BundleForM(v.dims.m_tok);
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.UnvalidatedDispatch;
    const root = graphs.graph_nax_int8_hint4l_moe_gemv_s1_shared_fast_sgs2_r2_m1_bf16.single;

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x_rot, comptime bufSlot(root, "x_rot"));
    try enc.setTensorReadOnly(spec.w, comptime bufSlot(root, "w"));
    try enc.setTensorReadOnly(spec.ms, comptime bufSlot(root, "ms"));
    try enc.setTensorReadOnly(spec.ws, comptime bufSlot(root, "ws"));
    try enc.setTensorReadOnly(spec.inds, comptime bufSlot(root, "inds"));
    try enc.setTensorReadOnly(spec.w_sgu, comptime bufSlot(root, "w_sgu"));
    try enc.setTensorReadOnly(spec.ws_sgu, comptime bufSlot(root, "ws_sgu"));
    try enc.setTensor(spec.y, comptime bufSlot(root, "y"));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 0,
        },
    };
}

pub fn encodeHint4lMoeDecodeS1SharedFastWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: Hint4lDecodeS1Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    return encodeHint4lMoeDecodeS1Impl(false, enc, pso, spec);
}

pub fn encodeHint4lMoeDecodeS1ExactWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: Hint4lDecodeS1Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    return encodeHint4lMoeDecodeS1Impl(true, enc, pso, spec);
}

pub fn encodeHint4lMoeDecodeS1SharedFast(
    dev: qs.Device,
    pipelines: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Hint4lDecodeS1Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const xf = spec.x_rot.facts();
    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const bundle = try stage1BundleForM(m);
    const pso = try pipelines.getOrCompileBundle(dev, bundle);
    return encodeHint4lMoeDecodeS1SharedFastWithPso(enc, pso, spec);
}

pub fn encodeHint4lMoeDecodeS1Exact(
    dev: qs.Device,
    pipelines: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Hint4lDecodeS1Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const xf = spec.x_rot.facts();
    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const bundle = try stage1ExactBundleForM(m);
    const pso = try pipelines.getOrCompileBundle(dev, bundle);
    return encodeHint4lMoeDecodeS1ExactWithPso(enc, pso, spec);
}

// ── 1b. Stage-1 shared expert alone, for the rows of a drafted check step ──
//
// A check step of 4 to 8 rows runs its routed experts in the grouped stage 1, which has the bits of decode's stage 1,
// and its shared expert here. Stage 2 then runs decode's sums for all rows (`encodeHint4lMoeDecodeS2WsumInlineShared`).

pub const Hint4lDecodeS1SharedRowsSpec = struct {
    /// `[M, 2048]` bf16, 16-byte aligned.
    x_rot: qs.Tensor,
    /// `[1024, 2048]` i8, 16-byte aligned.
    w_sgu: qs.Tensor,
    /// `[8, 1024]` f32.
    ws_sgu: qs.Tensor,
    /// `[M, 1024]` bf16.
    y: qs.Tensor,
};

pub const Hint4lDecodeS1SharedRowsArg = enum(u8) { x_rot, w_sgu, ws_sgu, y };

fn validateHint4lDecodeS1SharedRowsDims(
    facts: *const op_contract.Facts(Hint4lDecodeS1SharedRowsArg),
    _: void,
) op_contract.Error!op_contract.Need(Hint4lDecodeS1SharedRowsArg, u32) {
    const dom = HINT4L_DECODE_S1_DOMAIN;
    const xf = facts.get(.x_rot) orelse return error.InvalidShape;
    const wf = facts.get(.w_sgu) orelse return error.InvalidShape;
    const wsf = facts.get(.ws_sgu) orelse return error.InvalidShape;
    const yf = facts.get(.y) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    if (m > HINT4L_DECODE_S2_DOMAIN.max_m) return error.InvalidShape;
    if (xf.shape[1] != dom.k_dim or wf.shape[0] != dom.n_dim or wf.shape[1] != dom.k_dim) return error.InvalidShape;
    if (wsf.shape[0] != S1_NB or wsf.shape[1] != dom.n_dim) return error.InvalidShape;
    if (yf.shape[0] != xf.shape[0] or yf.shape[1] != dom.n_dim) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(xf, dom.x_align_bytes) or
        !op_contract.isByteOffsetAligned(wf, dom.w_sgu_align_bytes))
        return error.InvalidShape;

    return .{
        .dims = m,
        .elems = .init(.{
            .x_rot = @as(usize, m) * dom.k_dim,
            .w_sgu = @as(usize, dom.n_dim) * dom.k_dim,
            .ws_sgu = @as(usize, S1_NB) * dom.n_dim,
            .y = @as(usize, m) * dom.n_dim,
        }),
    };
}

pub const HINT4L_DECODE_S1_SHARED_ROWS_CONTRACT: op_contract.OpContract(Hint4lDecodeS1SharedRowsArg, dispatch.Route, void, u32) = .{
    .args = .init(.{
        .x_rot = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_sgu = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ws_sgu = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_hint4l_moe_gemv_s1_shared_rows_sgs2_r2_bf16_metal_fn} }),
    .dims = validateHint4lDecodeS1SharedRowsDims,
};

pub const HINT4L_DECODE_S1_SHARED_ROWS_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint4l_moe_gemv_s1_shared_rows_sgs2_r2_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint4l_moe_gemv_s1_shared_rows_sgs2_r2_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint4l_moe_gemv_s1_shared_rows_sgs2_r2_bf16_metal_math_mode,
};

pub fn encodeHint4lMoeDecodeS1SharedRows(
    dev: qs.Device,
    pipelines: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Hint4lDecodeS1SharedRowsSpec,
) dispatch.DispatchError!dispatch.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try pipelines.getOrCompileBundle(dev, HINT4L_DECODE_S1_SHARED_ROWS_BUNDLE);
    return encodeHint4lMoeDecodeS1SharedRowsWithPso(enc, pso, spec);
}

pub fn encodeHint4lMoeDecodeS1SharedRowsWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: Hint4lDecodeS1SharedRowsSpec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const root = graphs.graph_nax_int8_hint4l_moe_gemv_s1_shared_rows_sgs2_r2_bf16.single;
    comptime assertZeroParams(root);
    const facts: op_contract.Facts(Hint4lDecodeS1SharedRowsArg) = .init(.{
        .x_rot = spec.x_rot.facts(),
        .w_sgu = spec.w_sgu.facts(),
        .ws_sgu = spec.ws_sgu.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&HINT4L_DECODE_S1_SHARED_ROWS_CONTRACT, .metal, &facts, {});
    const tg: [3]u32 = .{ 32, S1_SGS, 1 };
    if (pso.max_tg_threads < tg[0] * tg[1]) return error.InvalidShape;
    if (pso.simd_width != 32) return error.OccupancyFloorFailed;
    if (pso.kernel_id != op_contract.kernelId(HINT4L_DECODE_S1_SHARED_ROWS_BUNDLE.fn_name_z)) return error.UnvalidatedDispatch;
    const grid: [3]u32 = .{ 1, S1_N_BLOCKS, v.dims };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x_rot, comptime bufSlot(root, "x_rot"));
    try enc.setTensorReadOnly(spec.w_sgu, comptime bufSlot(root, "w_sgu"));
    try enc.setTensorReadOnly(spec.ws_sgu, comptime bufSlot(root, "ws_sgu"));
    try enc.setTensor(spec.y, comptime bufSlot(root, "y"));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = graphNameFromBundle(HINT4L_DECODE_S1_SHARED_ROWS_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 0,
        },
    };
}

test "host: HINT4L_DECODE_S1_SHARED_ROWS_CONTRACT accepts 1 to 8 rows and refuses wrong shapes and offsets" {
    const Case = struct { m: usize = 8, x_off: usize = 0, w_off: usize = 0, y_m: ?usize = null, y_buf: usize = 4 };
    const facts = struct {
        fn of(k: Case) op_contract.Facts(Hint4lDecodeS1SharedRowsArg) {
            return .init(.{
                .x_rot = makeFacts(&.{ k.m, S1_K }, .bfloat16, 1, k.x_off),
                .w_sgu = makeFacts(&.{ S1_N, S1_K }, .int8, 2, k.w_off),
                .ws_sgu = makeFacts(&.{ S1_NB, S1_N }, .float32, 3, 0),
                .y = makeFacts(&.{ k.y_m orelse k.m, S1_N }, .bfloat16, k.y_buf, 0),
            });
        }
    }.of;
    for (1..9) |m| {
        const v = try op_contract.validate(&HINT4L_DECODE_S1_SHARED_ROWS_CONTRACT, .metal, &facts(.{ .m = m }), {});
        try std.testing.expectEqual(@as(u32, @intCast(m)), v.dims);
    }
    for ([_]Case{ .{ .m = 0 }, .{ .m = 9 }, .{ .x_off = 2 }, .{ .w_off = 8 }, .{ .y_m = 7 }, .{ .y_buf = 1 } }) |bad| {
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_DECODE_S1_SHARED_ROWS_CONTRACT, .metal, &facts(bad), {}));
    }
}

// ── 2. Stage-2 Decode HINT4L-G16 WSum + Inline Shared (`L80`, `L96`, `L36`) ──

pub const Hint4lDecodeS2Spec = struct {
    /// `[M * 9, 512]` bf16 (`[0..M*8)` routed + `[M*8..M*9)` shared), 8-byte aligned.
    act_rot: qs.Tensor,
    /// `[E, 2048, 256]` u8 (packed 4-bit HINT4L-G16), 8-byte aligned.
    w_dn: qs.Tensor,
    /// `[E, 2048, 2]` u64, 8-byte aligned.
    ms_dn: qs.Tensor,
    /// `[E, 2048, 2]` f32.
    ws_dn: qs.Tensor,
    /// `[M * 8]` u32.
    inds: qs.Tensor,
    /// `[M * 8]` bf16.
    scores: qs.Tensor,
    /// `[2048, 512]` i8 (shared expert down weights), 16-byte aligned.
    w_sdn: qs.Tensor,
    /// `[2, 2048]` f32 (shared expert block scales, `[NB, K_OUT]` layout).
    ws_sdn: qs.Tensor,
    /// `[M]` bf16 (shared gate logit), at any row of a larger buffer.
    gate: qs.Tensor,
    /// `[M, 2048]` bf16.
    out: qs.Tensor,
};

pub const Hint4lDecodeS2Arg = enum(u8) { act_rot, w_dn, ms_dn, ws_dn, inds, scores, w_sdn, ws_sdn, gate, out };

pub const Hint4lDecodeS2Dims = struct {
    m_tok: u32,
    e_cnt: u32,
    total_pairs: u32,
    total_rows: u32,
};

fn validateHint4lDecodeS2Dims(
    facts: *const op_contract.Facts(Hint4lDecodeS2Arg),
    _: void,
) op_contract.Error!op_contract.Need(Hint4lDecodeS2Arg, Hint4lDecodeS2Dims) {
    const dom = HINT4L_DECODE_S2_DOMAIN;
    const af = facts.get(.act_rot) orelse return error.InvalidShape;
    const wf = facts.get(.w_dn) orelse return error.InvalidShape;
    const msf = facts.get(.ms_dn) orelse return error.InvalidShape;
    const wsf = facts.get(.ws_dn) orelse return error.InvalidShape;
    const indf = facts.get(.inds) orelse return error.InvalidShape;
    const scf = facts.get(.scores) orelse return error.InvalidShape;
    const wsdn = facts.get(.w_sdn) orelse return error.InvalidShape;
    const wssdn = facts.get(.ws_sdn) orelse return error.InvalidShape;
    const gf = facts.get(.gate) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(of.shape[0]);
    if (m < dom.min_m or m > dom.max_m) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(of.shape[1]) != dom.k_out) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(af, dom.act_align_bytes) or
        !op_contract.isByteOffsetAligned(wf, dom.w_dn_align_bytes) or
        !op_contract.isByteOffsetAligned(msf, dom.ms_dn_align_bytes) or
        !op_contract.isByteOffsetAligned(wsdn, dom.w_sdn_align_bytes))
        return error.InvalidShape;

    const total_pairs: u32 = m * dom.topk;
    const total_rows: u32 = total_pairs + m;
    if (try op_contract.checkedPosDimU32(af.shape[0]) != total_rows or
        try op_contract.checkedPosDimU32(af.shape[1]) != dom.inter)
        return error.InvalidShape;

    const e = try op_contract.checkedPosDimU32(wf.shape[0]);
    if (e < dom.min_e or e > dom.max_e) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(wf.shape[1]) != dom.k_out or
        try op_contract.checkedPosDimU32(wf.shape[2]) != dom.inter / 2)
        return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(msf.shape[0]) != e or
        try op_contract.checkedPosDimU32(msf.shape[1]) != dom.k_out or
        try op_contract.checkedPosDimU32(msf.shape[2]) != S2_NB)
        return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(wsf.shape[0]) != e or
        try op_contract.checkedPosDimU32(wsf.shape[1]) != dom.k_out or
        try op_contract.checkedPosDimU32(wsf.shape[2]) != S2_NB)
        return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(indf.shape[0]) != total_pairs) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(scf.shape[0]) != total_pairs) return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(wsdn.shape[0]) != dom.k_out or
        try op_contract.checkedPosDimU32(wsdn.shape[1]) != dom.inter)
        return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(wssdn.shape[0]) != S2_NB or
        try op_contract.checkedPosDimU32(wssdn.shape[1]) != dom.k_out)
        return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(gf.shape[0]) != m) return error.InvalidShape;

    return .{
        .dims = .{ .m_tok = m, .e_cnt = e, .total_pairs = total_pairs, .total_rows = total_rows },
        .elems = .init(.{
            .act_rot = @as(usize, total_rows) * @as(usize, dom.inter),
            .w_dn = @as(usize, e) * @as(usize, dom.k_out) * @as(usize, dom.inter / 2),
            .ms_dn = @as(usize, e) * @as(usize, dom.k_out) * @as(usize, S2_NB),
            .ws_dn = @as(usize, e) * @as(usize, dom.k_out) * @as(usize, S2_NB),
            .inds = @as(usize, total_pairs),
            .scores = @as(usize, total_pairs),
            .w_sdn = @as(usize, dom.k_out) * @as(usize, dom.inter),
            .ws_sdn = @as(usize, S2_NB) * @as(usize, dom.k_out),
            .gate = @as(usize, m),
            .out = @as(usize, m) * @as(usize, dom.k_out),
        }),
    };
}

pub const HINT4L_DECODE_S2_CONTRACT: op_contract.OpContract(Hint4lDecodeS2Arg, dispatch.Route, void, Hint4lDecodeS2Dims) = .{
    .args = .init(.{
        .act_rot = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_dn = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.uint8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ms_dn = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.uint64), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ws_dn = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .inds = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .scores = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_sdn = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ws_sdn = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .gate = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        fusion_gen.nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m1_bf16_metal_fn,
        fusion_gen.nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m2_bf16_metal_fn,
        fusion_gen.nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m3_bf16_metal_fn,
        fusion_gen.nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m4_bf16_metal_fn,
        fusion_gen.nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m5_bf16_metal_fn,
        fusion_gen.nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m6_bf16_metal_fn,
        fusion_gen.nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m7_bf16_metal_fn,
        fusion_gen.nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m8_bf16_metal_fn,
        fusion_gen.nax_int8_hint4l_moe_decode_s2_exact_m1_bf16_metal_fn,
        fusion_gen.nax_int8_hint4l_moe_decode_s2_exact_m2_bf16_metal_fn,
        fusion_gen.nax_int8_hint4l_moe_decode_s2_exact_m3_bf16_metal_fn,
    } }),
    .dims = validateHint4lDecodeS2Dims,
};

pub const HINT4L_DECODE_S2_BUNDLES: [8]qs.KernelBundle = .{
    .{
        .fn_name_z = fusion_gen.nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m1_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m1_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m1_bf16_metal_math_mode,
    },
    .{
        .fn_name_z = fusion_gen.nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m2_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m2_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m2_bf16_metal_math_mode,
    },
    .{
        .fn_name_z = fusion_gen.nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m3_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m3_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m3_bf16_metal_math_mode,
    },
    .{
        .fn_name_z = fusion_gen.nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m4_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m4_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m4_bf16_metal_math_mode,
    },
    .{
        .fn_name_z = fusion_gen.nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m5_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m5_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m5_bf16_metal_math_mode,
    },
    .{
        .fn_name_z = fusion_gen.nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m6_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m6_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m6_bf16_metal_math_mode,
    },
    .{
        .fn_name_z = fusion_gen.nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m7_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m7_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m7_bf16_metal_math_mode,
    },
    .{
        .fn_name_z = fusion_gen.nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m8_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m8_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m8_bf16_metal_math_mode,
    },
};

pub const HINT4L_DECODE_S2_EXACT_BUNDLES: [3]qs.KernelBundle = .{
    .{
        .fn_name_z = fusion_gen.nax_int8_hint4l_moe_decode_s2_exact_m1_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_hint4l_moe_decode_s2_exact_m1_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_hint4l_moe_decode_s2_exact_m1_bf16_metal_math_mode,
    },
    .{
        .fn_name_z = fusion_gen.nax_int8_hint4l_moe_decode_s2_exact_m2_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_hint4l_moe_decode_s2_exact_m2_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_hint4l_moe_decode_s2_exact_m2_bf16_metal_math_mode,
    },
    .{
        .fn_name_z = fusion_gen.nax_int8_hint4l_moe_decode_s2_exact_m3_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_hint4l_moe_decode_s2_exact_m3_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_hint4l_moe_decode_s2_exact_m3_bf16_metal_math_mode,
    },
};

pub fn stage2BundleForM(m_tok: u32) op_contract.Error!qs.KernelBundle {
    if (m_tok < HINT4L_DECODE_S2_DOMAIN.min_m or m_tok > HINT4L_DECODE_S2_DOMAIN.max_m) return error.InvalidShape;
    return HINT4L_DECODE_S2_BUNDLES[m_tok - 1];
}

pub fn stage2ExactBundleForM(m_tok: u32) op_contract.Error!qs.KernelBundle {
    if (m_tok < HINT4L_DECODE_S2_DOMAIN.min_m or m_tok > HINT4L_DECODE_S2_EXACT_BUNDLES.len) return error.InvalidShape;
    return HINT4L_DECODE_S2_EXACT_BUNDLES[m_tok - 1];
}

fn encodeHint4lMoeDecodeS2Impl(
    comptime exact_grouped: bool,
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: Hint4lDecodeS2Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    comptime {
        const s2_roots = [_]fusion.tree.Root{
            graphs.graph_nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m1_bf16.single,
            graphs.graph_nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m2_bf16.single,
            graphs.graph_nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m3_bf16.single,
            graphs.graph_nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m4_bf16.single,
            graphs.graph_nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m5_bf16.single,
            graphs.graph_nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m6_bf16.single,
            graphs.graph_nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m7_bf16.single,
            graphs.graph_nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m8_bf16.single,
            graphs.graph_nax_int8_hint4l_moe_decode_s2_exact_m1_bf16.single,
            graphs.graph_nax_int8_hint4l_moe_decode_s2_exact_m2_bf16.single,
            graphs.graph_nax_int8_hint4l_moe_decode_s2_exact_m3_bf16.single,
        };
        const r1 = s2_roots[0];
        for (s2_roots) |ri| {
            assertZeroParams(ri);
            for ([_][]const u8{ "act_rot", "w_dn", "ms_dn", "ws_dn", "inds", "scores", "w_sdn", "ws_sdn", "gate", "out" }) |nm| {
                if (bufSlot(r1, nm) != bufSlot(ri, nm))
                    @compileError("Stage-2 buffer slot mismatch: " ++ nm);
            }
        }
    }
    const facts: op_contract.Facts(Hint4lDecodeS2Arg) = .init(.{
        .act_rot = spec.act_rot.facts(),
        .w_dn = spec.w_dn.facts(),
        .ms_dn = spec.ms_dn.facts(),
        .ws_dn = spec.ws_dn.facts(),
        .inds = spec.inds.facts(),
        .scores = spec.scores.facts(),
        .w_sdn = spec.w_sdn.facts(),
        .ws_sdn = spec.ws_sdn.facts(),
        .gate = spec.gate.facts(),
        .out = spec.out.facts(),
    });
    const v = try op_contract.validate(&HINT4L_DECODE_S2_CONTRACT, .metal, &facts, {});
    if (exact_grouped) {
        if (!op_contract.isByteOffsetAligned(facts.get(.act_rot).?, 16) or
            !op_contract.isByteOffsetAligned(facts.get(.w_dn).?, 16) or
            !op_contract.isByteOffsetAligned(facts.get(.w_sdn).?, 16))
            return error.InvalidShape;
    }
    const tg: [3]u32 = if (exact_grouped) .{ 128, 1, 1 } else .{ S2_NT, 1, 1 };
    if (pso.max_tg_threads < tg[0]) return error.InvalidShape;
    const grid: [3]u32 = if (exact_grouped) .{ S2_N_BLOCKS, v.dims.m_tok, 1 } else .{ S2_N_BLOCKS, 1, 1 };
    const bundle = if (exact_grouped) try stage2ExactBundleForM(v.dims.m_tok) else try stage2BundleForM(v.dims.m_tok);
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.UnvalidatedDispatch;
    const root = graphs.graph_nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m1_bf16.single;

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.act_rot, comptime bufSlot(root, "act_rot"));
    try enc.setTensorReadOnly(spec.w_dn, comptime bufSlot(root, "w_dn"));
    try enc.setTensorReadOnly(spec.ms_dn, comptime bufSlot(root, "ms_dn"));
    try enc.setTensorReadOnly(spec.ws_dn, comptime bufSlot(root, "ws_dn"));
    try enc.setTensorReadOnly(spec.inds, comptime bufSlot(root, "inds"));
    try enc.setTensorReadOnly(spec.scores, comptime bufSlot(root, "scores"));
    try enc.setTensorReadOnly(spec.w_sdn, comptime bufSlot(root, "w_sdn"));
    try enc.setTensorReadOnly(spec.ws_sdn, comptime bufSlot(root, "ws_sdn"));
    try enc.setTensorReadOnly(spec.gate, comptime bufSlot(root, "gate"));
    try enc.setTensor(spec.out, comptime bufSlot(root, "out"));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = if (exact_grouped) 0 else if (v.dims.m_tok <= 3) S2_SMEM_BYTES else graphs.H4_DECODE_S2_ROWS_SMEM_BYTES,
        },
    };
}

pub fn encodeHint4lMoeDecodeS2WsumInlineSharedWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: Hint4lDecodeS2Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    return encodeHint4lMoeDecodeS2Impl(false, enc, pso, spec);
}

pub fn encodeHint4lMoeDecodeS2ExactWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: Hint4lDecodeS2Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    return encodeHint4lMoeDecodeS2Impl(true, enc, pso, spec);
}

pub fn encodeHint4lMoeDecodeS2WsumInlineShared(
    dev: qs.Device,
    pipelines: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Hint4lDecodeS2Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const of = spec.out.facts();
    const m = try op_contract.checkedPosDimU32(of.shape[0]);
    const bundle = try stage2BundleForM(m);
    const pso = try pipelines.getOrCompileBundle(dev, bundle);
    return encodeHint4lMoeDecodeS2WsumInlineSharedWithPso(enc, pso, spec);
}

pub fn encodeHint4lMoeDecodeS2Exact(
    dev: qs.Device,
    pipelines: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Hint4lDecodeS2Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const of = spec.out.facts();
    const m = try op_contract.checkedPosDimU32(of.shape[0]);
    const bundle = try stage2ExactBundleForM(m);
    const pso = try pipelines.getOrCompileBundle(dev, bundle);
    return encodeHint4lMoeDecodeS2ExactWithPso(enc, pso, spec);
}

// ── Host Contract Boundary Tests (driven from single-owner Domains) ─────────

fn makeFacts(shape: []const usize, dtype: op_contract.DType, buf_id: usize, byte_offset: usize) op_contract.ArgFacts {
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
        .byte_offset = byte_offset,
    };
}

fn s1Facts(m: usize, e: usize, x_off: usize, w_off: usize, ms_off: usize, wsgu_off: usize) op_contract.Facts(Hint4lDecodeS1Arg) {
    const tp = m * S1_TOPK;
    const tr = tp + m;
    return .init(.{
        .x_rot = makeFacts(&.{ m, S1_K }, .bfloat16, 1, x_off),
        .w = makeFacts(&.{ e, S1_N, S1_K / 2 }, .uint8, 2, w_off),
        .ms = makeFacts(&.{ e, S1_N, S1_NB }, .uint64, 3, ms_off),
        .ws = makeFacts(&.{ e, S1_N, S1_NB }, .float32, 4, 0),
        .inds = makeFacts(&.{tp}, .uint32, 5, 0),
        .w_sgu = makeFacts(&.{ S1_N, S1_K }, .int8, 6, wsgu_off),
        .ws_sgu = makeFacts(&.{ S1_NB, S1_N }, .float32, 7, 0),
        .y = makeFacts(&.{ tr, S1_N }, .bfloat16, 8, 0),
    });
}

fn s2Facts(m: usize, e: usize, act_off: usize, w_off: usize, ms_off: usize, wsdn_off: usize) op_contract.Facts(Hint4lDecodeS2Arg) {
    const tp = m * S2_TOPK;
    const tr = tp + m;
    return .init(.{
        .act_rot = makeFacts(&.{ tr, S2_INTER }, .bfloat16, 1, act_off),
        .w_dn = makeFacts(&.{ e, S2_K_OUT, S2_INTER / 2 }, .uint8, 2, w_off),
        .ms_dn = makeFacts(&.{ e, S2_K_OUT, S2_NB }, .uint64, 3, ms_off),
        .ws_dn = makeFacts(&.{ e, S2_K_OUT, S2_NB }, .float32, 4, 0),
        .inds = makeFacts(&.{tp}, .uint32, 5, 0),
        .scores = makeFacts(&.{tp}, .bfloat16, 6, 0),
        .w_sdn = makeFacts(&.{ S2_K_OUT, S2_INTER }, .int8, 7, wsdn_off),
        .ws_sdn = makeFacts(&.{ S2_NB, S2_K_OUT }, .float32, 8, 0),
        .gate = makeFacts(&.{m}, .bfloat16, 9, 0),
        .out = makeFacts(&.{ m, S2_K_OUT }, .bfloat16, 10, 0),
    });
}

test "host: HINT4L_DECODE_S1_CONTRACT accepts min/max Domain and refuses one-past & misalignments" {
    const dom = HINT4L_DECODE_S1_DOMAIN;
    for ([_]usize{ dom.min_m, 2, dom.max_m }) |m| {
        for ([_]usize{ dom.min_e, dom.max_e }) |e| {
            const f = s1Facts(m, e, 0, 0, 0, 0);
            const v = try op_contract.validate(&HINT4L_DECODE_S1_CONTRACT, .metal, &f, {});
            try std.testing.expectEqual(@as(u32, @intCast(m)), v.dims.m_tok);
            try std.testing.expectEqual(@as(u32, @intCast(e)), v.dims.e_cnt);
            _ = try stage1BundleForM(v.dims.m_tok);
        }
    }
    // One-past M and E
    const f_m0 = s1Facts(0, dom.min_e, 0, 0, 0, 0);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_DECODE_S1_CONTRACT, .metal, &f_m0, {}));
    const f_m_hi = s1Facts(dom.max_m + 1, dom.min_e, 0, 0, 0, 0);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_DECODE_S1_CONTRACT, .metal, &f_m_hi, {}));
    const f_e_hi = s1Facts(dom.min_m, dom.max_e + 1, 0, 0, 0, 0);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_DECODE_S1_CONTRACT, .metal, &f_e_hi, {}));
    try std.testing.expectError(error.InvalidShape, stage1BundleForM(dom.max_m + 1));
    // Misaligned offsets
    const f_bad_x = s1Facts(dom.min_m, dom.min_e, 2, 0, 0, 0);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_DECODE_S1_CONTRACT, .metal, &f_bad_x, {}));
    const f_bad_w = s1Facts(dom.min_m, dom.min_e, 0, 8, 0, 0);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_DECODE_S1_CONTRACT, .metal, &f_bad_w, {}));
    const f_bad_ms = s1Facts(dom.min_m, dom.min_e, 0, 0, 4, 0);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_DECODE_S1_CONTRACT, .metal, &f_bad_ms, {}));
    const f_bad_sgu = s1Facts(dom.min_m, dom.min_e, 0, 0, 0, 8);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_DECODE_S1_CONTRACT, .metal, &f_bad_sgu, {}));
}

test "host: HINT4L_DECODE_S2_CONTRACT accepts min/max Domain and refuses one-past & misalignments" {
    const dom = HINT4L_DECODE_S2_DOMAIN;
    for (dom.min_m..dom.max_m + 1) |m| {
        for ([_]usize{ dom.min_e, dom.max_e }) |e| {
            const f = s2Facts(m, e, 0, 0, 0, 0);
            const v = try op_contract.validate(&HINT4L_DECODE_S2_CONTRACT, .metal, &f, {});
            try std.testing.expectEqual(@as(u32, @intCast(m)), v.dims.m_tok);
            try std.testing.expectEqual(@as(u32, @intCast(e)), v.dims.e_cnt);
            _ = try stage2BundleForM(v.dims.m_tok);
        }
    }
    const f_m0 = s2Facts(0, dom.min_e, 0, 0, 0, 0);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_DECODE_S2_CONTRACT, .metal, &f_m0, {}));
    const f_m_hi = s2Facts(dom.max_m + 1, dom.min_e, 0, 0, 0, 0);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_DECODE_S2_CONTRACT, .metal, &f_m_hi, {}));
    const f_e_hi = s2Facts(dom.min_m, dom.max_e + 1, 0, 0, 0, 0);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_DECODE_S2_CONTRACT, .metal, &f_e_hi, {}));
    try std.testing.expectError(error.InvalidShape, stage2BundleForM(dom.max_m + 1));
    // Misaligned offsets
    const f_bad_act = s2Facts(dom.min_m, dom.min_e, 2, 0, 0, 0);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_DECODE_S2_CONTRACT, .metal, &f_bad_act, {}));
    const f_bad_w = s2Facts(dom.min_m, dom.min_e, 0, 4, 0, 0);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_DECODE_S2_CONTRACT, .metal, &f_bad_w, {}));
    const f_bad_ms = s2Facts(dom.min_m, dom.min_e, 0, 0, 4, 0);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_DECODE_S2_CONTRACT, .metal, &f_bad_ms, {}));
    const f_bad_sdn = s2Facts(dom.min_m, dom.min_e, 0, 0, 0, 8);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_DECODE_S2_CONTRACT, .metal, &f_bad_sdn, {}));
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

test "host: WithPso refuses mismatched M-specialization PSO kernel_id before binding" {
    var dummy_enc: qs.Encoder = undefined;
    var m1_s1_pso: qs.Pipeline = undefined;
    m1_s1_pso.max_tg_threads = 1024;
    m1_s1_pso.simd_width = 32;
    m1_s1_pso.kernel_id = op_contract.kernelId((try stage1BundleForM(1)).fn_name_z);
    const s1_m3_spec: Hint4lDecodeS1Spec = .{
        .x_rot = makeDummyTensor(&.{ 3, S1_K }, .bfloat16, 1),
        .w = makeDummyTensor(&.{ 1, S1_N, S1_K / 2 }, .uint8, 2),
        .ms = makeDummyTensor(&.{ 1, S1_N, S1_NB }, .uint64, 3),
        .ws = makeDummyTensor(&.{ 1, S1_N, S1_NB }, .float32, 4),
        .inds = makeDummyTensor(&.{3 * S1_TOPK}, .uint32, 5),
        .w_sgu = makeDummyTensor(&.{ S1_N, S1_K }, .int8, 6),
        .ws_sgu = makeDummyTensor(&.{ S1_NB, S1_N }, .float32, 7),
        .y = makeDummyTensor(&.{ 3 * (S1_TOPK + 1), S1_N }, .bfloat16, 8),
    };
    try std.testing.expectError(
        error.UnvalidatedDispatch,
        encodeHint4lMoeDecodeS1SharedFastWithPso(&dummy_enc, m1_s1_pso, s1_m3_spec),
    );

    var m1_s2_pso: qs.Pipeline = undefined;
    m1_s2_pso.max_tg_threads = 1024;
    m1_s2_pso.simd_width = 32;
    m1_s2_pso.kernel_id = op_contract.kernelId((try stage2BundleForM(1)).fn_name_z);
    const s2_m2_spec: Hint4lDecodeS2Spec = .{
        .act_rot = makeDummyTensor(&.{ 2 * (S2_TOPK + 1), S2_INTER }, .bfloat16, 1),
        .w_dn = makeDummyTensor(&.{ 1, S2_K_OUT, S2_INTER / 2 }, .uint8, 2),
        .ms_dn = makeDummyTensor(&.{ 1, S2_K_OUT, S2_NB }, .uint64, 3),
        .ws_dn = makeDummyTensor(&.{ 1, S2_K_OUT, S2_NB }, .float32, 4),
        .inds = makeDummyTensor(&.{2 * S2_TOPK}, .uint32, 5),
        .scores = makeDummyTensor(&.{2 * S2_TOPK}, .bfloat16, 6),
        .w_sdn = makeDummyTensor(&.{ S2_K_OUT, S2_INTER }, .int8, 7),
        .ws_sdn = makeDummyTensor(&.{ S2_NB, S2_K_OUT }, .float32, 8),
        .gate = makeDummyTensor(&.{2}, .bfloat16, 9),
        .out = makeDummyTensor(&.{ 2, S2_K_OUT }, .bfloat16, 10),
    };
    try std.testing.expectError(
        error.UnvalidatedDispatch,
        encodeHint4lMoeDecodeS2WsumInlineSharedWithPso(&dummy_enc, m1_s2_pso, s2_m2_spec),
    );

    const rows_spec: Hint4lDecodeS1SharedRowsSpec = .{
        .x_rot = makeDummyTensor(&.{ 4, S1_K }, .bfloat16, 1),
        .w_sgu = makeDummyTensor(&.{ S1_N, S1_K }, .int8, 2),
        .ws_sgu = makeDummyTensor(&.{ S1_NB, S1_N }, .float32, 3),
        .y = makeDummyTensor(&.{ 4, S1_N }, .bfloat16, 4),
    };
    try std.testing.expectError(error.UnvalidatedDispatch, encodeHint4lMoeDecodeS1SharedRowsWithPso(&dummy_enc, m1_s1_pso, rows_spec));
    var narrow_pso = m1_s1_pso;
    narrow_pso.simd_width = 16;
    try std.testing.expectError(error.OccupancyFloorFailed, encodeHint4lMoeDecodeS1SharedRowsWithPso(&dummy_enc, narrow_pso, rows_spec));
}
