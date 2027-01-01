// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver Metal 4.0 OpContract dispatchers for pooled / packed-ragged
//! multi-request DFlash2 draft forward & selector kernels (`groups/dflash2/`):
//!   1. `encodeQkvNormRopeRaggedWithPso`: `dflash2_qkv_norm_rope_ragged_bf16` on shared
//!      `HeadNormRopeCore` (`Dflash2QkvSplitPosArrayStore`, `kPosMode = 1` reading `pos_arr[t]`).
//!   2. `encodeDynConvRaggedWithPso`: `dflash2_dyn_conv_v2_s0_ragged_bf16` on shared `MapCore`
//!      (stage 1 is served via fused `Dflash2DynConvRmsNorm` in `qwen4`).
//!   3. `encodeAttnPartPoolWithPso`: `Dflash2AttnPartCore` split-K (`splits >= 2`) reading pooled
//!      `[P, HKV=2, RING_CAP, D=128]` rings with per-request `(splits_i, kps_i)` from
//!      `planAttnSplits` (0-ULP vs solo `qwen4` `planDraftAttn`, even across mixed context lengths).
//!   4. `encodeEdgesProbsBatchWithPso`: `Dflash2EdgesProbsCore` across `B` packed-ragged requests.
//!
//! Every pooled/ragged encoder validates `spec.requests` and writes its own device table/metadata
//! (`req_table`, `pos_arr`, `row_pos`, `attn_meta`) after `op_contract.validate` so validated host
//! slices and GPU-read metadata are guaranteed identical.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const gen = @import("turbonax_fusion_generated");
const req_table = @import("request_table");
const graphs = @import("graphs.zig");
const dispatch = @import("dispatch.zig");

const op_contract = qs.op_contract;
const Tensor = qs.Tensor;
const Error = dispatch.Error;

pub const MAX_REQUESTS: u32 = req_table.MAX_REQUESTS; // 256
pub const MAX_DRAFT_BLOCK_ROWS: u32 = graphs.SUPPORTED_ATTN_MAX_Q_LEN; // 8 (1 anchor + <= 7 masks)
pub const MAX_EDGES_DRAFT_ROWS: u32 = MAX_DRAFT_BLOCK_ROWS - 1; // 7 (draft masks only)
pub const ATTN_META_WORDS: u32 = 4; // { ctx_start, eff_ctx_len, kps, req_splits }

pub const DynConvRaggedParams = paramsType(graphs.graph_dflash2_dyn_conv_v2_s0_ragged_bf16.single);
pub const KvNormRopeRingPoolParams = graphs.KvNormRopeRingPoolHostParams;
pub const AttnPartPoolParams = graphs.AttnPartPoolHostParams;
pub const EdgesProbsBatchParams = graphs.EdgesProbsBatchHostParams;

fn paramsType(comptime root: fusion.tree.Root) type {
    return fusion.params.HostParamsType(root);
}

fn assertParamsAbiMatches(comptime T: type, comptime root: fusion.tree.Root) void {
    @setEvalBranchQuota(200_000);
    const abi = fusion.params.deriveRootAbiLayout(root, .metal);
    const info = @typeInfo(T).@"struct";
    if (@sizeOf(T) != abi.params_size) @compileError("params struct size mismatch vs derived ABI layout");
    if (info.field_names.len != abi.param_fields.len) @compileError("params struct field count mismatch vs derived ABI layout");
    inline for (info.field_names, info.field_types, abi.param_fields) |fname, ftype, af| {
        if (!std.mem.eql(u8, fname, af.name)) @compileError("params struct field order/name mismatch: " ++ fname ++ " vs " ++ af.name);
        if (@offsetOf(T, fname) != af.offset) @compileError("params struct field offset mismatch: " ++ fname);
        if (@sizeOf(ftype) != af.size) @compileError("params struct field size mismatch: " ++ fname);
    }
}

comptime {
    assertParamsAbiMatches(DynConvRaggedParams, graphs.graph_dflash2_dyn_conv_v2_s0_ragged_bf16.single);
    assertParamsAbiMatches(KvNormRopeRingPoolParams, graphs.graph_dflash2_kv_norm_rope_ring_pool_bf16.single);
    assertParamsAbiMatches(AttnPartPoolParams, graphs.graph_dflash2_attn_part_pool_bf16.single);
    assertParamsAbiMatches(EdgesProbsBatchParams, graphs.graph_dflash2_edges_probs_batch_bf16.single);
}

// ── Kernel Bundles (all served pool/ragged variants for BatchGroupPolicy prewarm) ──

pub const qkv_norm_rope_ragged_bundle: qs.KernelBundle = .{
    .fn_name_z = gen.dflash2_qkv_norm_rope_ragged_bf16_metal_fn,
    .msl_source = gen.dflash2_qkv_norm_rope_ragged_bf16_metal_msl,
    .math_mode = gen.dflash2_qkv_norm_rope_ragged_bf16_metal_math_mode,
};

pub const dyn_conv_s0_ragged_bundle: qs.KernelBundle = .{
    .fn_name_z = gen.dflash2_dyn_conv_v2_s0_ragged_bf16_metal_fn,
    .msl_source = gen.dflash2_dyn_conv_v2_s0_ragged_bf16_metal_msl,
    .math_mode = gen.dflash2_dyn_conv_v2_s0_ragged_bf16_metal_math_mode,
};

pub const attn_part_pool_bundle: qs.KernelBundle = .{
    .fn_name_z = gen.dflash2_attn_part_pool_bf16_metal_fn,
    .msl_source = gen.dflash2_attn_part_pool_bf16_metal_msl,
    .math_mode = gen.dflash2_attn_part_pool_bf16_metal_math_mode,
};

pub const kv_norm_rope_ring_pool_bundle: qs.KernelBundle = .{
    .fn_name_z = gen.dflash2_kv_norm_rope_ring_pool_bf16_metal_fn,
    .msl_source = gen.dflash2_kv_norm_rope_ring_pool_bf16_metal_msl,
    .math_mode = gen.dflash2_kv_norm_rope_ring_pool_bf16_metal_math_mode,
};

pub const edges_probs_batch_bundle: qs.KernelBundle = .{
    .fn_name_z = gen.dflash2_edges_probs_batch_bf16_metal_fn,
    .msl_source = gen.dflash2_edges_probs_batch_bf16_metal_msl,
    .math_mode = gen.dflash2_edges_probs_batch_bf16_metal_math_mode,
};

pub fn allServedPoolBundles() []const qs.KernelBundle {
    const S = struct {
        const bundles = [_]qs.KernelBundle{
            qkv_norm_rope_ragged_bundle,
            dyn_conv_s0_ragged_bundle,
            kv_norm_rope_ring_pool_bundle,
            attn_part_pool_bundle,
            edges_probs_batch_bundle,
        };
    };
    return &S.bundles;
}

// ── Shared helpers ──

const bufSlot = dispatch.bufSlot;
const paramsSlot = dispatch.paramsSlot;

fn roArg(comptime dt: qs.DType) op_contract.ArgContract(dispatch.Route) {
    return .{
        .role = .buffer_ro,
        .required = true,
        .rank = op_contract.Rank.any,
        .dtypes = op_contract.DTypeSet.only(dt),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .at_least,
        .in_place_with = null,
    };
}

fn woArg(comptime dt: qs.DType) op_contract.ArgContract(dispatch.Route) {
    return .{
        .role = .buffer_wo,
        .required = true,
        .rank = op_contract.Rank.any,
        .dtypes = op_contract.DTypeSet.only(dt),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .at_least,
        .in_place_with = null,
    };
}

fn makePoolContract(
    comptime Arg: type,
    comptime kernel_fn: [:0]const u8,
    comptime args: std.EnumArray(Arg, op_contract.ArgContract(dispatch.Route)),
) op_contract.OpContract(Arg, dispatch.Route, void, void) {
    return .{
        .args = args,
        .kernels = .init(.{ .metal = &.{kernel_fn} }),
        .dims = struct {
            fn f(facts: *const op_contract.Facts(Arg), _: void) op_contract.Error!op_contract.Need(Arg, void) {
                var elems: std.EnumArray(Arg, u64) = std.EnumArray(Arg, u64).initFill(0);
                inline for (std.enums.values(Arg)) |tag| {
                    const af = facts.get(tag) orelse return error.InvalidShape;
                    var n: u64 = 1;
                    for (0..af.ndim) |di| n = try op_contract.checkedMulU64(n, try op_contract.checkedPosDimU32(af.shape[di]));
                    elems.set(tag, n);
                }
                return .{ .dims = {}, .elems = elems };
            }
        }.f,
    };
}

fn checkBuf(t: Tensor, expected_dtype: qs.DType, required_bytes: usize, align_bytes: usize) Error!void {
    if (t.dtype != expected_dtype) return error.UnsupportedDtype;
    if (t.nbytes() < required_bytes) return error.BufferTooSmall;
    if (align_bytes > 1 and (t.byteOffset() % align_bytes) != 0) return error.UnalignedBuffer;
}

fn checkNoAlias(out: Tensor, out_bytes: usize, others: []const Tensor) Error!void {
    const out_buf = out.mtlBuf() orelse return;
    const out_beg: usize = out.byteOffset();
    const out_end: usize = out_beg + out_bytes;
    for (others) |in_t| {
        const in_buf = in_t.mtlBuf() orelse continue;
        if (in_buf != out_buf) continue;
        const in_beg: usize = in_t.byteOffset();
        const in_end: usize = in_beg + in_t.nbytes();
        if (out_beg < in_end and in_beg < out_end) return error.AliasedOutput;
    }
}

fn checkPso(pso: qs.Pipeline, expected: qs.KernelBundle, min_tg: u32) Error!void {
    if (pso.kernel_id != op_contract.kernelId(expected.fn_name_z)) return error.InvalidKernelId;
    if (pso.simd_width != 32) return error.UnsupportedSimdWidth;
    if (pso.max_tg_threads < min_tg) return error.ThreadgroupTooLarge;
}

/// Validates `requests` via `request_table.check`, caps each request's `rows <= max_req_rows`,
/// and verifies every `[row0, row0 + rows)` slice is pairwise disjoint inside `0..total_rows`.
pub fn checkPackedRequests(
    requests: []const req_table.Request,
    places: u32,
    total_rows: u32,
    max_req_rows: u32,
    pos_cap: u32,
) Error!u32 {
    if (total_rows == 0 or places == 0 or max_req_rows == 0) return error.InvalidShape;
    try req_table.check(requests, .{
        .m_tot = total_rows,
        .places = places,
        .cap = pos_cap,
    });
    var max_rows: u32 = 0;
    for (requests, 0..) |a, i| {
        if (a.rows > max_req_rows) return error.InvalidShape;
        if (a.rows > max_rows) max_rows = a.rows;
        const a_end: u64 = @as(u64, a.row0) + @as(u64, a.rows);
        for (requests[i + 1 ..]) |b| {
            const b_end: u64 = @as(u64, b.row0) + @as(u64, b.rows);
            if (@as(u64, a.row0) < b_end and @as(u64, b.row0) < a_end) {
                return error.InvalidShape;
            }
        }
    }
    return max_rows;
}

// ============================================================================
// 1. Packed-Ragged QKV Norm+RoPE (reuses `dflash2_qkv_norm_rope_bf16`, 0 new kernels)
// ============================================================================

pub const QkvNormRopeRaggedSpec = struct {
    requests: []const req_table.Request,
    places: u32,
    total_rows: u32,
    eps: f32,
    rope_theta: f32,
};

const QkvNormRopeRaggedArg = enum { qkv, q_norm, k_norm, pos_arr, q_out, k_out, v_out };
const QKV_NORM_ROPE_RAGGED_CONTRACT = makePoolContract(
    QkvNormRopeRaggedArg,
    gen.dflash2_qkv_norm_rope_ragged_bf16_metal_fn,
    .init(.{
        .qkv = roArg(.bfloat16),
        .q_norm = roArg(.bfloat16),
        .k_norm = roArg(.bfloat16),
        .pos_arr = roArg(.int32),
        .q_out = woArg(.bfloat16),
        .k_out = woArg(.bfloat16),
        .v_out = woArg(.bfloat16),
    }),
);

pub fn validateQkvNormRopeRagged(
    spec: QkvNormRopeRaggedSpec,
    qkv: Tensor,
    q_norm: Tensor,
    k_norm: Tensor,
    pos_arr: Tensor,
    q_out: Tensor,
    k_out: Tensor,
    v_out: Tensor,
) Error!void {
    if (!std.math.isFinite(spec.eps) or spec.eps < 0.0 or
        !std.math.isFinite(spec.rope_theta) or spec.rope_theta <= 0.0)
    {
        return error.InvalidShape;
    }
    _ = try checkPackedRequests(
        spec.requests,
        spec.places,
        spec.total_rows,
        MAX_DRAFT_BLOCK_ROWS,
        std.math.maxInt(i32),
    );
    const tr: usize = spec.total_rows;
    const hq: usize = graphs.SUPPORTED_HQ;
    const hkv: usize = graphs.SUPPORTED_HKV;
    const d: usize = graphs.SUPPORTED_HEAD_DIM;
    const q_bytes = hq * tr * d * 2;
    const kv_bytes = hkv * tr * d * 2;
    try checkBuf(qkv, .bfloat16, tr * (hq + 2 * hkv) * d * 2, 2);
    try checkBuf(q_norm, .bfloat16, d * 2, 2);
    try checkBuf(k_norm, .bfloat16, d * 2, 2);
    try checkBuf(pos_arr, .int32, tr * 4, 4);
    try checkBuf(q_out, .bfloat16, q_bytes, 2);
    try checkBuf(k_out, .bfloat16, kv_bytes, 2);
    try checkBuf(v_out, .bfloat16, kv_bytes, 2);
    try checkNoAlias(q_out, q_bytes, &.{ qkv, q_norm, k_norm, pos_arr, k_out, v_out });
    try checkNoAlias(k_out, kv_bytes, &.{ qkv, q_norm, k_norm, pos_arr, q_out, v_out });
    try checkNoAlias(v_out, kv_bytes, &.{ qkv, q_norm, k_norm, pos_arr, q_out, k_out });
}

fn writeRaggedPositions(pos_arr: Tensor, total_rows: u32, requests: []const req_table.Request) Error!void {
    const dst = pos_arr.hostSlice(i32) orelse return error.InvalidShape;
    if (dst.len < total_rows) return error.BufferTooSmall;
    @memset(dst[0..total_rows], 0);
    for (requests) |r| {
        for (0..r.rows) |t| {
            dst[r.row0 + t] = @intCast(r.pos + @as(u32, @intCast(t)));
        }
    }
}

/// Encodes packed-ragged multi-request QKV RMSNorm + RoPE on shared `HeadNormRopeCore`
/// (`dflash2_qkv_norm_rope_ragged_bf16`, `Dflash2QkvSplitPosArrayStore` with `kPosMode = 1`).
/// Writes `pos_arr[req.row0 + t] = req.pos + t` from validated `spec.requests` before bind.
pub fn encodeQkvNormRopeRaggedWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: QkvNormRopeRaggedSpec,
    qkv: Tensor,
    q_norm: Tensor,
    k_norm: Tensor,
    pos_arr: Tensor,
    q_out: Tensor,
    k_out: Tensor,
    v_out: Tensor,
) Error!void {
    try validateQkvNormRopeRagged(spec, qkv, q_norm, k_norm, pos_arr, q_out, k_out, v_out);
    try checkPso(pso, qkv_norm_rope_ragged_bundle, 32);
    const facts: op_contract.Facts(QkvNormRopeRaggedArg) = .init(.{
        .qkv = qkv.facts(),
        .q_norm = q_norm.facts(),
        .k_norm = k_norm.facts(),
        .pos_arr = pos_arr.facts(),
        .q_out = q_out.facts(),
        .k_out = k_out.facts(),
        .v_out = v_out.facts(),
    });
    const v = try op_contract.validate(&QKV_NORM_ROPE_RAGGED_CONTRACT, .metal, &facts, {});
    try writeRaggedPositions(pos_arr, spec.total_rows, spec.requests);
    const log_theta: f32 = @floatCast(@log(@as(f64, spec.rope_theta)));
    const p: dispatch.QkvNormRopeParams = .{
        .hq = graphs.SUPPORTED_HQ,
        .hkv = graphs.SUPPORTED_HKV,
        .seq_len = spec.total_rows,
        .head_dim = graphs.SUPPORTED_HEAD_DIM,
        .pos_is_array = 1,
        .trad = 0,
        .eps = spec.eps,
        .log_theta = log_theta,
    };
    const root = graphs.graph_dflash2_qkv_norm_rope_ragged_bf16.single;
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(q_norm, comptime bufSlot(root, "q_norm"));
    try enc.setTensorReadOnly(k_norm, comptime bufSlot(root, "k_norm"));
    try enc.setTensorReadOnly(pos_arr, comptime bufSlot(root, "pos_arr"));
    try enc.setTensorReadOnly(qkv, comptime bufSlot(root, "packed_in"));
    try enc.setTensor(q_out, comptime bufSlot(root, "q_out"));
    try enc.setTensor(k_out, comptime bufSlot(root, "k_out"));
    try enc.setTensor(v_out, comptime bufSlot(root, "v_out"));
    try enc.setValue(dispatch.QkvNormRopeParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ 1, spec.total_rows, graphs.SUPPORTED_HQ + 2 * graphs.SUPPORTED_HKV }, .{ 32, 1, 1 });
}

// ============================================================================
// 2. Packed-Ragged DynConv V2 Stage 0 (on shared `MapCore`)
// ============================================================================

pub const DynConvRaggedSpec = struct {
    requests: []const req_table.Request,
    places: u32,
    total_rows: u32,
};

const DynConvRaggedS0Arg = enum { x, dyn_flat, base, row_pos, y };

const DYN_CONV_RAGGED_S0_CONTRACT = makePoolContract(
    DynConvRaggedS0Arg,
    gen.dflash2_dyn_conv_v2_s0_ragged_bf16_metal_fn,
    .init(.{
        .x = roArg(.bfloat16),
        .dyn_flat = roArg(.bfloat16),
        .base = roArg(.bfloat16),
        .row_pos = roArg(.uint32),
        .y = woArg(.bfloat16),
    }),
);

pub fn validateDynConvRagged(
    spec: DynConvRaggedSpec,
    x: Tensor,
    dyn_flat: Tensor,
    base: Tensor,
    row_pos: Tensor,
    y: Tensor,
) Error!void {
    _ = try checkPackedRequests(
        spec.requests,
        spec.places,
        spec.total_rows,
        MAX_DRAFT_BLOCK_ROWS,
        std.math.maxInt(u32),
    );
    _ = std.math.mul(u32, spec.total_rows, graphs.SUPPORTED_HIDDEN) catch return error.InvalidShape;
    const h: usize = graphs.SUPPORTED_HIDDEN;
    const tr: usize = spec.total_rows;
    const y_bytes = tr * h * 2;
    try checkBuf(x, .bfloat16, y_bytes, 2);
    try checkBuf(dyn_flat, .bfloat16, tr * 2 * graphs.SUPPORTED_CONV_KS * graphs.SUPPORTED_CONV_GROUPS * 2, 2);
    try checkBuf(base, .bfloat16, 2 * graphs.SUPPORTED_CONV_KS * h * 2, 2);
    try checkBuf(row_pos, .uint32, tr * 4, 4);
    try checkBuf(y, .bfloat16, y_bytes, 2);
    try checkNoAlias(y, y_bytes, &.{ x, dyn_flat, base, row_pos });
}

fn writeRaggedRowPos(row_pos: Tensor, total_rows: u32, requests: []const req_table.Request) Error!void {
    const dst = row_pos.hostSlice(u32) orelse return error.InvalidShape;
    if (dst.len < total_rows) return error.BufferTooSmall;
    @memset(dst[0..total_rows], 0);
    for (requests) |r| {
        for (0..r.rows) |t| {
            dst[r.row0 + t] = @intCast(t);
        }
    }
}

pub fn encodeDynConvRaggedWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: DynConvRaggedSpec,
    x: Tensor,
    dyn_flat: Tensor,
    base: Tensor,
    row_pos: Tensor,
    y: Tensor,
) Error!void {
    try validateDynConvRagged(spec, x, dyn_flat, base, row_pos, y);
    try checkPso(pso, dyn_conv_s0_ragged_bundle, 256);
    const total: u32 = std.math.mul(u32, spec.total_rows, graphs.SUPPORTED_HIDDEN) catch return error.InvalidShape;
    const p: DynConvRaggedParams = .{ .total_elems = total };
    const facts: op_contract.Facts(DynConvRaggedS0Arg) = .init(.{
        .x = x.facts(),
        .dyn_flat = dyn_flat.facts(),
        .base = base.facts(),
        .row_pos = row_pos.facts(),
        .y = y.facts(),
    });
    const v = try op_contract.validate(&DYN_CONV_RAGGED_S0_CONTRACT, .metal, &facts, {});
    try writeRaggedRowPos(row_pos, spec.total_rows, spec.requests);
    const root = graphs.graph_dflash2_dyn_conv_v2_s0_ragged_bf16.single;
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(x, comptime bufSlot(root, "x"));
    try enc.setTensorReadOnly(dyn_flat, comptime bufSlot(root, "dyn_flat"));
    try enc.setTensorReadOnly(base, comptime bufSlot(root, "base"));
    try enc.setTensorReadOnly(row_pos, comptime bufSlot(root, "row_pos"));
    try enc.setTensor(y, comptime bufSlot(root, "act"));
    try enc.setValue(DynConvRaggedParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ (total + 255) / 256, 1, 1 }, .{ 256, 1, 1 });
}

// ============================================================================
// 3. Pooled Multi-Request Attention Part (Split-K >= 2, 0-ULP vs Solo qwen4)
// ============================================================================

/// Per-request ring-buffer context window metadata (exact mirror of `qwen4` `planDraftAttn`).
pub const AttnPoolReqMeta = struct {
    /// Starting ring index (`(head + skip) % ring_cap`, `0` when `eff_ctx_len == 0`).
    ctx_start: u32,
    /// Active context keys in the ring (`0..ring_cap`).
    eff_ctx_len: u32,
};

pub const AttnPoolSplitPlan = struct {
    max_splits: u32,
};

/// Single-owner planner for pooled multi-request DFlash2 split-K attention.
/// Derives every request's `(splits_i, kps_i)` from `dispatch.planAttnSplits(eff_ctx_len + rows, splits_cfg)`
/// with `splits_i = max(2, sp.splits)`, matching solo `qwen4` `planDraftAttn` (`splits >= 2`, retired single-pass
/// refused via `splits_cfg == 1 -> error.InvalidSplits`) so each request matches solo 0-ULP even across
/// mixed context lengths.
pub fn planAttnPoolSplits(
    requests: []const req_table.Request,
    attn_reqs: []const AttnPoolReqMeta,
    ring_cap: u32,
    splits_cfg: u32,
) Error!AttnPoolSplitPlan {
    if (splits_cfg == 1) return error.InvalidSplits;
    if (requests.len == 0 or requests.len != attn_reqs.len or ring_cap == 0) return error.InvalidShape;
    var max_splits: u32 = 2;
    for (requests, attn_reqs) |r, m| {
        if (r.rows == 0 or r.rows > MAX_DRAFT_BLOCK_ROWS) return error.InvalidShape;
        if (m.eff_ctx_len > ring_cap or m.ctx_start >= ring_cap) return error.InvalidShape;
        const total_keys = std.math.add(u32, m.eff_ctx_len, r.rows) catch return error.InvalidShape;
        const sp = try dispatch.planAttnSplits(total_keys, splits_cfg);
        const req_splits: u32 = @max(@as(u32, 2), sp.splits);
        if (req_splits > max_splits) max_splits = req_splits;
    }
    return .{ .max_splits = max_splits };
}

pub const AttnPartPoolSpec = struct {
    requests: []const req_table.Request,
    attn_reqs: []const AttnPoolReqMeta,
    places: u32,
    total_rows: u32,
    ring_cap: u32,
    window: u32 = graphs.SUPPORTED_WINDOW,
    /// `0` = exact solo `planAttnSplits` per request (`splits_i >= 2`, 0-ULP vs solo); `1` refused.
    splits_cfg: u32 = 0,
    is_causal: bool = true,
};

const AttnPartPoolArg = enum { q, kb, vb, k_ctx, v_ctx, req_table, attn_meta, part, ml };

const ATTN_PART_POOL_CONTRACT = makePoolContract(
    AttnPartPoolArg,
    gen.dflash2_attn_part_pool_bf16_metal_fn,
    .init(.{
        .q = roArg(.bfloat16),
        .kb = roArg(.bfloat16),
        .vb = roArg(.bfloat16),
        .k_ctx = roArg(.bfloat16),
        .v_ctx = roArg(.bfloat16),
        .req_table = roArg(.uint32),
        .attn_meta = roArg(.int32),
        .part = woArg(.float32),
        .ml = woArg(.float32),
    }),
);

fn validateAttnPartPoolCommon(
    spec: AttnPartPoolSpec,
    q: Tensor,
    kb: Tensor,
    vb: Tensor,
    k_ctx: Tensor,
    v_ctx: Tensor,
    req_table_t: Tensor,
    attn_meta_t: Tensor,
) Error!AttnPoolSplitPlan {
    if (!spec.is_causal or spec.ring_cap == 0 or spec.window == 0) return error.InvalidShape;
    if (spec.requests.len != spec.attn_reqs.len) return error.InvalidShape;
    _ = try checkPackedRequests(
        spec.requests,
        spec.places,
        spec.total_rows,
        MAX_DRAFT_BLOCK_ROWS,
        std.math.maxInt(u32),
    );
    const plan = try planAttnPoolSplits(
        spec.requests,
        spec.attn_reqs,
        spec.ring_cap,
        spec.splits_cfg,
    );
    const hq: usize = graphs.SUPPORTED_HQ;
    const hkv: usize = graphs.SUPPORTED_HKV;
    const d: usize = graphs.SUPPORTED_HEAD_DIM;
    const tr: usize = spec.total_rows;
    const b_cnt: usize = spec.requests.len;
    const pool_kv_bytes: usize = @as(usize, spec.places) * hkv * @as(usize, spec.ring_cap) * d * 2;
    try checkBuf(q, .bfloat16, hq * tr * d * 2, 2);
    try checkBuf(kb, .bfloat16, hkv * tr * d * 2, 8);
    try checkBuf(vb, .bfloat16, hkv * tr * d * 2, 8);
    try checkBuf(k_ctx, .bfloat16, pool_kv_bytes, 8);
    try checkBuf(v_ctx, .bfloat16, pool_kv_bytes, 8);
    try checkBuf(req_table_t, .uint32, b_cnt * req_table.WORDS * 4, 4);
    try checkBuf(attn_meta_t, .int32, b_cnt * ATTN_META_WORDS * 4, 4);
    return plan;
}

fn writeAttnMeta(
    attn_meta_t: Tensor,
    requests: []const req_table.Request,
    attn_reqs: []const AttnPoolReqMeta,
    splits_cfg: u32,
) Error!void {
    const dst = attn_meta_t.hostSlice(i32) orelse return error.InvalidShape;
    const need: usize = requests.len * ATTN_META_WORDS;
    if (dst.len < need) return error.BufferTooSmall;
    for (requests, attn_reqs, 0..) |r, m, bi| {
        const total_keys: u32 = m.eff_ctx_len + r.rows;
        const sp = try dispatch.planAttnSplits(total_keys, splits_cfg);
        const req_splits: u32 = @max(@as(u32, 2), sp.splits);
        dst[bi * ATTN_META_WORDS + 0] = @intCast(m.ctx_start);
        dst[bi * ATTN_META_WORDS + 1] = @intCast(m.eff_ctx_len);
        dst[bi * ATTN_META_WORDS + 2] = @intCast(sp.kps);
        dst[bi * ATTN_META_WORDS + 3] = @intCast(req_splits);
    }
}

/// Encodes pooled multi-request Split-K DFlash2 Attention Part into `(part, ml)` for existing
/// `encodeAttnMergeWithPso(..., .{ .splits = plan.max_splits, .rows = spec.total_rows * 16 })`.
/// Writes both `req_table_t` and `attn_meta_t` from validated `spec` before bind.
pub fn encodeAttnPartPoolWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: AttnPartPoolSpec,
    q: Tensor,
    kb: Tensor,
    vb: Tensor,
    k_ctx: Tensor,
    v_ctx: Tensor,
    req_table_t: Tensor,
    attn_meta_t: Tensor,
    part: Tensor,
    ml: Tensor,
) Error!AttnPoolSplitPlan {
    const plan = try validateAttnPartPoolCommon(spec, q, kb, vb, k_ctx, v_ctx, req_table_t, attn_meta_t);
    try checkPso(pso, attn_part_pool_bundle, 256);
    const rows: usize = @as(usize, spec.total_rows) * graphs.SUPPORTED_HQ;
    const part_bytes = @as(usize, plan.max_splits) * rows * graphs.SUPPORTED_HEAD_DIM * 4;
    const ml_bytes = @as(usize, plan.max_splits) * rows * 2 * 4;
    try checkBuf(part, .float32, part_bytes, 4);
    try checkBuf(ml, .float32, ml_bytes, 4);
    try checkNoAlias(part, part_bytes, &.{ q, kb, vb, k_ctx, v_ctx, req_table_t, attn_meta_t, ml });
    try checkNoAlias(ml, ml_bytes, &.{ q, kb, vb, k_ctx, v_ctx, req_table_t, attn_meta_t, part });

    const facts: op_contract.Facts(AttnPartPoolArg) = .init(.{
        .q = q.facts(),
        .kb = kb.facts(),
        .vb = vb.facts(),
        .k_ctx = k_ctx.facts(),
        .v_ctx = v_ctx.facts(),
        .req_table = req_table_t.facts(),
        .attn_meta = attn_meta_t.facts(),
        .part = part.facts(),
        .ml = ml.facts(),
    });
    const v = try op_contract.validate(&ATTN_PART_POOL_CONTRACT, .metal, &facts, {});
    try req_table.write(req_table_t, spec.requests);
    try writeAttnMeta(attn_meta_t, spec.requests, spec.attn_reqs, spec.splits_cfg);
    const p: AttnPartPoolParams = .{
        .total_rows = spec.total_rows,
        .ring_cap = spec.ring_cap,
        .window = spec.window,
        .is_causal = @intFromBool(spec.is_causal),
    };
    const root = graphs.graph_dflash2_attn_part_pool_bf16.single;
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(q, comptime bufSlot(root, "q"));
    try enc.setTensorReadOnly(kb, comptime bufSlot(root, "kb"));
    try enc.setTensorReadOnly(vb, comptime bufSlot(root, "vb"));
    try enc.setTensorReadOnly(k_ctx, comptime bufSlot(root, "k_ctx"));
    try enc.setTensorReadOnly(v_ctx, comptime bufSlot(root, "v_ctx"));
    try enc.setTensorReadOnly(req_table_t, comptime bufSlot(root, "req_table"));
    try enc.setTensorReadOnly(attn_meta_t, comptime bufSlot(root, "attn_meta"));
    try enc.setTensor(part, comptime bufSlot(root, "part"));
    try enc.setTensor(ml, comptime bufSlot(root, "ml"));
    try enc.setValue(AttnPartPoolParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ plan.max_splits, graphs.SUPPORTED_HKV, @intCast(spec.requests.len) }, .{ 256, 1, 1 });
    return plan;
}

// ============================================================================
// 4. Batched Packed-Ragged Selector Edges Probs
// ============================================================================

pub const EdgesProbsBatchSpec = struct {
    /// Each request carries `row0 = draft_row0_i`, `rows = n_draft_i` (`1..7`), unique `place`.
    requests: []const req_table.Request,
    places: u32,
    total_draft_rows: u32,
    k_sel: u32,
    vocab_size: u32,
    true_mass: bool,
};

const EdgesProbsBatchArg = enum { cands, unary, hp, pred, succ, anchor, req_table, probs };
const EDGES_PROBS_BATCH_CONTRACT = makePoolContract(
    EdgesProbsBatchArg,
    gen.dflash2_edges_probs_batch_bf16_metal_fn,
    .init(.{
        .cands = roArg(.int32),
        .unary = roArg(.float32),
        .hp = roArg(.bfloat16),
        .pred = roArg(.bfloat16),
        .succ = roArg(.bfloat16),
        .anchor = roArg(.int32),
        .req_table = roArg(.uint32),
        .probs = woArg(.float32),
    }),
);

pub fn validateEdgesProbsBatch(
    spec: EdgesProbsBatchSpec,
    cands: Tensor,
    unary: Tensor,
    hp: Tensor,
    pred: Tensor,
    succ: Tensor,
    anchors: Tensor,
    req_table_t: Tensor,
    probs: Tensor,
) Error!u32 {
    if (spec.k_sel == 0 or spec.k_sel > graphs.SUPPORTED_SELECTOR_MAX_K) return error.InvalidSelectorTopK;
    if (spec.vocab_size == 0) return error.InvalidShape;
    const max_r = try checkPackedRequests(
        spec.requests,
        spec.places,
        spec.total_draft_rows,
        MAX_EDGES_DRAFT_ROWS,
        std.math.maxInt(u32),
    );
    const tr: usize = spec.total_draft_rows;
    const k: usize = spec.k_sel;
    const rank: usize = graphs.SUPPORTED_SELECTOR_RANK;
    const v_len: usize = spec.vocab_size;
    const b_cnt: usize = spec.requests.len;
    const probs_bytes = tr * k * k * 4;
    try checkBuf(cands, .int32, tr * k * 4, 4);
    try checkBuf(unary, .float32, tr * k * 4, 4);
    try checkBuf(hp, .bfloat16, tr * rank * 2, 2);
    try checkBuf(pred, .bfloat16, v_len * rank * 2, 2);
    try checkBuf(succ, .bfloat16, v_len * rank * 2, 2);
    try checkBuf(anchors, .int32, b_cnt * 4, 4);
    try checkBuf(req_table_t, .uint32, b_cnt * req_table.WORDS * 4, 4);
    try checkBuf(probs, .float32, probs_bytes, 4);
    try checkNoAlias(probs, probs_bytes, &.{ cands, unary, hp, pred, succ, anchors, req_table_t });
    return max_r;
}

/// Encodes batched packed-ragged `edges_probs` across `B` requests (`Grid = (K, max_n_draft, B)`).
/// Writes `req_table_t` from validated `spec.requests` before bind.
pub fn encodeEdgesProbsBatchWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: EdgesProbsBatchSpec,
    cands: Tensor,
    unary: Tensor,
    hp: Tensor,
    pred: Tensor,
    succ: Tensor,
    anchors: Tensor,
    req_table_t: Tensor,
    probs: Tensor,
) Error!void {
    const max_r = try validateEdgesProbsBatch(spec, cands, unary, hp, pred, succ, anchors, req_table_t, probs);
    try checkPso(pso, edges_probs_batch_bundle, 32);
    const facts: op_contract.Facts(EdgesProbsBatchArg) = .init(.{
        .cands = cands.facts(),
        .unary = unary.facts(),
        .hp = hp.facts(),
        .pred = pred.facts(),
        .succ = succ.facts(),
        .anchor = anchors.facts(),
        .req_table = req_table_t.facts(),
        .probs = probs.facts(),
    });
    const v = try op_contract.validate(&EDGES_PROBS_BATCH_CONTRACT, .metal, &facts, {});
    try req_table.write(req_table_t, spec.requests);
    const p: EdgesProbsBatchParams = .{
        .k_sel = spec.k_sel,
        .true_mass = @intFromBool(spec.true_mass),
        .vocab_size = spec.vocab_size,
    };
    const root = graphs.graph_dflash2_edges_probs_batch_bf16.single;
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(cands, comptime bufSlot(root, "cands"));
    try enc.setTensorReadOnly(unary, comptime bufSlot(root, "unary"));
    try enc.setTensorReadOnly(hp, comptime bufSlot(root, "hp"));
    try enc.setTensorReadOnly(pred, comptime bufSlot(root, "pred"));
    try enc.setTensorReadOnly(succ, comptime bufSlot(root, "succ"));
    try enc.setTensorReadOnly(anchors, comptime bufSlot(root, "anchor"));
    try enc.setTensorReadOnly(req_table_t, comptime bufSlot(root, "req_table"));
    try enc.setTensor(probs, comptime bufSlot(root, "probs"));
    try enc.setValue(EdgesProbsBatchParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ spec.k_sel, max_r, @intCast(spec.requests.len) }, .{ 32, 1, 1 });
}

// ============================================================================
// 5. Pooled Multi-Request Context KV Norm+RoPE Circular Ring Write
// ============================================================================

pub const ROW_META_WORDS: u32 = 4; // { src_row, place, dst_row, pos }

pub const KvNormRopeRingPoolRow = struct {
    /// Row index in packed `kv [total_kv_rows, 512]`.
    src_row: u32,
    /// Pool-local place index (`0..places-1`) inside `k_ring`/`v_ring [places, 2, ring_cap, 128]`.
    place: u32,
    /// Wrapped destination ring position (`0..ring_cap-1`).
    dst_row: u32,
    /// Absolute RoPE position for this context token.
    pos: u32,
};

pub const KvNormRopeRingPoolSpec = struct {
    rows: []const KvNormRopeRingPoolRow,
    total_kv_rows: u32,
    places: u32,
    ring_cap: u32,
    eps: f32,
    rope_theta: f32,
};

const KvNormRopeRingPoolArg = enum { kv, k_norm, row_meta, k_ring, v_ring };
const KV_NORM_ROPE_RING_POOL_CONTRACT = makePoolContract(
    KvNormRopeRingPoolArg,
    gen.dflash2_kv_norm_rope_ring_pool_bf16_metal_fn,
    .init(.{
        .kv = roArg(.bfloat16),
        .k_norm = roArg(.bfloat16),
        .row_meta = roArg(.uint32),
        .k_ring = woArg(.bfloat16),
        .v_ring = woArg(.bfloat16),
    }),
);

fn writeRingPoolRowMeta(dst: Tensor, rows: []const KvNormRopeRingPoolRow) Error!void {
    const out = dst.hostSlice(u32) orelse return error.InvalidShape;
    const need: usize = rows.len * ROW_META_WORDS;
    if (out.len < need) return error.BufferTooSmall;
    for (rows, 0..) |r, i| {
        const base = i * ROW_META_WORDS;
        out[base + 0] = r.src_row;
        out[base + 1] = r.place;
        out[base + 2] = r.dst_row;
        out[base + 3] = r.pos;
    }
}

pub fn validateKvNormRopeRingPool(
    spec: KvNormRopeRingPoolSpec,
    kv: Tensor,
    k_norm: Tensor,
    row_meta: Tensor,
    k_ring: Tensor,
    v_ring: Tensor,
) Error!void {
    if (spec.rows.len == 0 or spec.total_kv_rows == 0 or spec.places == 0 or spec.ring_cap == 0) {
        return error.InvalidShape;
    }
    if (!std.math.isFinite(spec.eps) or spec.eps < 0.0) return error.InvalidShape;
    if (!std.math.isFinite(spec.rope_theta) or spec.rope_theta <= 0.0) return error.InvalidShape;
    if (spec.rows.len > std.math.maxInt(i32)) return error.InvalidShape;
    for (spec.rows, 0..) |a, i| {
        if (a.src_row >= spec.total_kv_rows or a.place >= spec.places or a.dst_row >= spec.ring_cap) {
            return error.InvalidShape;
        }
        if (a.pos > std.math.maxInt(i32)) return error.InvalidShape;
        // Refuse duplicate `(place, dst_row)` writes inside one launch so output is deterministic.
        for (spec.rows[i + 1 ..]) |b| {
            if (a.place == b.place and a.dst_row == b.dst_row) return error.InvalidShape;
        }
    }
    const kv_dim: usize = 2 * graphs.SUPPORTED_HKV * graphs.SUPPORTED_HEAD_DIM;
    const kv_bytes = std.math.mul(usize, @as(usize, spec.total_kv_rows), kv_dim * 2) catch return error.InvalidShape;
    const kn_bytes = graphs.SUPPORTED_HEAD_DIM * 2;
    const meta_bytes = std.math.mul(usize, spec.rows.len, ROW_META_WORDS * 4) catch return error.InvalidShape;
    const ring_rows = std.math.mul(usize, @as(usize, spec.places), @as(usize, spec.ring_cap)) catch return error.InvalidShape;
    const ring_bytes = std.math.mul(usize, ring_rows, graphs.SUPPORTED_HKV * graphs.SUPPORTED_HEAD_DIM * 2) catch return error.InvalidShape;
    try checkBuf(kv, .bfloat16, kv_bytes, 2);
    try checkBuf(k_norm, .bfloat16, kn_bytes, 2);
    try checkBuf(row_meta, .uint32, meta_bytes, 16);
    try checkBuf(k_ring, .bfloat16, ring_bytes, 2);
    try checkBuf(v_ring, .bfloat16, ring_bytes, 2);
    try checkNoAlias(k_ring, ring_bytes, &.{ kv, k_norm, row_meta, v_ring });
    try checkNoAlias(v_ring, ring_bytes, &.{ kv, k_norm, row_meta, k_ring });
}

/// Encodes pooled multi-request DFlash2 context KV Norm+RoPE ring write across all rows of one
/// pool block (`Grid = (1, rows.len, 2 * HKV)`, `TG = (32, 1, 1)`). Writes 16B-aligned `row_meta`
/// from validated `spec.rows` before bind.
pub fn encodeKvNormRopeRingPoolWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: KvNormRopeRingPoolSpec,
    kv: Tensor,
    k_norm: Tensor,
    row_meta: Tensor,
    k_ring: Tensor,
    v_ring: Tensor,
) Error!void {
    try validateKvNormRopeRingPool(spec, kv, k_norm, row_meta, k_ring, v_ring);
    try checkPso(pso, kv_norm_rope_ring_pool_bundle, 32);
    const facts: op_contract.Facts(KvNormRopeRingPoolArg) = .init(.{
        .kv = kv.facts(),
        .k_norm = k_norm.facts(),
        .row_meta = row_meta.facts(),
        .k_ring = k_ring.facts(),
        .v_ring = v_ring.facts(),
    });
    const v = try op_contract.validate(&KV_NORM_ROPE_RING_POOL_CONTRACT, .metal, &facts, {});
    try writeRingPoolRowMeta(row_meta, spec.rows);
    const log_theta: f32 = @floatCast(@log(@as(f64, spec.rope_theta)));
    const p: KvNormRopeRingPoolParams = .{
        .m_rows = @intCast(spec.rows.len),
        .ring_cap = spec.ring_cap,
        .eps_bits = @bitCast(spec.eps),
        .log_theta_bits = @bitCast(log_theta),
    };
    const root = graphs.graph_dflash2_kv_norm_rope_ring_pool_bf16.single;
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(kv, comptime bufSlot(root, "kv"));
    try enc.setTensorReadOnly(k_norm, comptime bufSlot(root, "k_norm"));
    try enc.setTensorReadOnly(row_meta, comptime bufSlot(root, "row_meta"));
    try enc.setTensor(k_ring, comptime bufSlot(root, "k_ring"));
    try enc.setTensor(v_ring, comptime bufSlot(root, "v_ring"));
    try enc.setValue(KvNormRopeRingPoolParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ 1, @intCast(spec.rows.len), 2 * graphs.SUPPORTED_HKV }, .{ 32, 1, 1 });
}

// ============================================================================
// Host Unit & Fail-Closed Refusal Tests
// ============================================================================

test "pool_dispatch: checkPackedRequests & planAttnPoolSplits contracts" {
    const ok = [_]req_table.Request{
        .{ .place = 3, .row0 = 0, .rows = 4, .pos = 100 },
        .{ .place = 0, .row0 = 4, .rows = 2, .pos = 5 },
        .{ .place = 7, .row0 = 7, .rows = 8, .pos = 2000 }, // intentional gap at row 6
    };
    try std.testing.expectEqual(@as(u32, 8), try checkPackedRequests(&ok, 8, 15, MAX_DRAFT_BLOCK_ROWS, 10000));

    // Overlapping rows refused
    const overlap = [_]req_table.Request{
        .{ .place = 0, .row0 = 0, .rows = 4, .pos = 0 },
        .{ .place = 1, .row0 = 3, .rows = 2, .pos = 0 },
    };
    try std.testing.expectError(error.InvalidShape, checkPackedRequests(&overlap, 4, 8, MAX_DRAFT_BLOCK_ROWS, 100));

    // Exceeds max_req_rows refused
    const too_many = [_]req_table.Request{
        .{ .place = 0, .row0 = 0, .rows = 8, .pos = 0 },
    };
    try std.testing.expectError(error.InvalidShape, checkPackedRequests(&too_many, 4, 8, MAX_EDGES_DRAFT_ROWS, 100));

    // Duplicate place refused
    const dup = [_]req_table.Request{
        .{ .place = 2, .row0 = 0, .rows = 2, .pos = 0 },
        .{ .place = 2, .row0 = 2, .rows = 2, .pos = 0 },
    };
    try std.testing.expectError(error.InvalidShape, checkPackedRequests(&dup, 4, 4, MAX_DRAFT_BLOCK_ROWS, 100));

    // planAttnPoolSplits matches solo planAttnSplits per request across mixed context lengths
    const metas = [_]AttnPoolReqMeta{
        .{ .ctx_start = 10, .eff_ctx_len = 12 }, // 16 total keys -> sp.splits=1 (clamped to 2)
        .{ .ctx_start = 0, .eff_ctx_len = 0 }, // 2 total keys -> sp.splits=1 (clamped to 2)
        .{ .ctx_start = 1000, .eff_ctx_len = 2040 }, // 2048 total keys -> solo sp.splits=43
    };
    const solo_big = try dispatch.planAttnSplits(2040 + 8, 0);
    const p_split = try planAttnPoolSplits(&ok, &metas, 2048, 0);
    try std.testing.expectEqual(solo_big.splits, p_split.max_splits);

    // Retired single-pass (splits_cfg == 1) refused fail-closed
    try std.testing.expectError(error.InvalidSplits, planAttnPoolSplits(&ok, &metas, 2048, 1));

    // Out-of-range ctx_start / eff_ctx_len refused
    const bad_ctx = [_]AttnPoolReqMeta{
        .{ .ctx_start = 2048, .eff_ctx_len = 10 },
        .{ .ctx_start = 0, .eff_ctx_len = 0 },
        .{ .ctx_start = 0, .eff_ctx_len = 10 },
    };
    try std.testing.expectError(error.InvalidShape, planAttnPoolSplits(&ok, &bad_ctx, 2048, 0));
    const bad_len = [_]AttnPoolReqMeta{
        .{ .ctx_start = 0, .eff_ctx_len = 2049 },
        .{ .ctx_start = 0, .eff_ctx_len = 0 },
        .{ .ctx_start = 0, .eff_ctx_len = 10 },
    };
    try std.testing.expectError(error.InvalidShape, planAttnPoolSplits(&ok, &bad_len, 2048, 0));

    // allServedPoolBundles exposes all 5 served pool/ragged bundles
    try std.testing.expectEqual(@as(usize, 5), allServedPoolBundles().len);
}

test "pool_dispatch: validateKvNormRopeRingPool fail-closed contracts" {
    const kv = try Tensor.initContiguous(null, 0, null, &.{ 8, 512 }, .bfloat16);
    const kn = try Tensor.initContiguous(null, 0, null, &.{128}, .bfloat16);
    const meta = try Tensor.initContiguous(null, 0, null, &.{ 4, 4 }, .uint32);
    const kr = try Tensor.initContiguous(null, 0, null, &.{ 4, 2, 16, 128 }, .bfloat16);
    const vr = try Tensor.initContiguous(null, 0, null, &.{ 4, 2, 16, 128 }, .bfloat16);

    const ok_rows = [_]KvNormRopeRingPoolRow{
        .{ .src_row = 0, .place = 3, .dst_row = 15, .pos = 100 },
        .{ .src_row = 1, .place = 3, .dst_row = 0, .pos = 101 },
        .{ .src_row = 5, .place = 0, .dst_row = 7, .pos = 42 },
    };
    try validateKvNormRopeRingPool(.{
        .rows = &ok_rows,
        .total_kv_rows = 8,
        .places = 4,
        .ring_cap = 16,
        .eps = 1e-6,
        .rope_theta = 10_000_000.0,
    }, kv, kn, meta, kr, vr);

    // Empty rows refused
    try std.testing.expectError(error.InvalidShape, validateKvNormRopeRingPool(.{
        .rows = &.{},
        .total_kv_rows = 8,
        .places = 4,
        .ring_cap = 16,
        .eps = 1e-6,
        .rope_theta = 10_000_000.0,
    }, kv, kn, meta, kr, vr));

    // Out-of-range src_row / place / dst_row refused
    const bad_src = [_]KvNormRopeRingPoolRow{.{ .src_row = 8, .place = 0, .dst_row = 0, .pos = 0 }};
    try std.testing.expectError(error.InvalidShape, validateKvNormRopeRingPool(.{
        .rows = &bad_src,
        .total_kv_rows = 8,
        .places = 4,
        .ring_cap = 16,
        .eps = 1e-6,
        .rope_theta = 10_000_000.0,
    }, kv, kn, meta, kr, vr));

    const bad_place = [_]KvNormRopeRingPoolRow{.{ .src_row = 0, .place = 4, .dst_row = 0, .pos = 0 }};
    try std.testing.expectError(error.InvalidShape, validateKvNormRopeRingPool(.{
        .rows = &bad_place,
        .total_kv_rows = 8,
        .places = 4,
        .ring_cap = 16,
        .eps = 1e-6,
        .rope_theta = 10_000_000.0,
    }, kv, kn, meta, kr, vr));

    const bad_dst = [_]KvNormRopeRingPoolRow{.{ .src_row = 0, .place = 0, .dst_row = 16, .pos = 0 }};
    try std.testing.expectError(error.InvalidShape, validateKvNormRopeRingPool(.{
        .rows = &bad_dst,
        .total_kv_rows = 8,
        .places = 4,
        .ring_cap = 16,
        .eps = 1e-6,
        .rope_theta = 10_000_000.0,
    }, kv, kn, meta, kr, vr));

    // Duplicate (place, dst_row) refused
    const dup = [_]KvNormRopeRingPoolRow{
        .{ .src_row = 0, .place = 2, .dst_row = 5, .pos = 10 },
        .{ .src_row = 1, .place = 2, .dst_row = 5, .pos = 11 },
    };
    try std.testing.expectError(error.InvalidShape, validateKvNormRopeRingPool(.{
        .rows = &dup,
        .total_kv_rows = 8,
        .places = 4,
        .ring_cap = 16,
        .eps = 1e-6,
        .rope_theta = 10_000_000.0,
    }, kv, kn, meta, kr, vr));

    // Unaligned row_meta (must be 16B aligned for uint4 load) refused
    var dummy_mtl: u8 = 0;
    const unaligned_meta = try Tensor.initContiguous(@ptrCast(&dummy_mtl), 4, null, &.{ 4, 4 }, .uint32);
    try std.testing.expectError(error.UnalignedBuffer, validateKvNormRopeRingPool(.{
        .rows = &ok_rows,
        .total_kv_rows = 8,
        .places = 4,
        .ring_cap = 16,
        .eps = 1e-6,
        .rope_theta = 10_000_000.0,
    }, kv, kn, unaligned_meta, kr, vr));
}
