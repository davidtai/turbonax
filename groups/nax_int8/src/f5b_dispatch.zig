// SPDX-License-Identifier: Apache-2.0
//! Fail-Closed `op_contract` + `fc_pipeline` Dispatch for Package E F5b (`groups/nax_int8/` Q2-G64 LM Head, 28 graphs).
//!
//! Covers all 28 shipped caller-backed Q2-G64 LM-head graphs (`src/w8a8/hint8_decode.metal` STEP 15 & STEP 17):
//!   - STEP 15 (`LMH_S15_CONTRACT`, 24 graphs): `Q2G64NaxSmallMCore` ext (`nax_smallm_bn64`, `nax_m128_bn64`, `nax_bn128`)
//!     + `Q2G64GemvTop32Core` ext (`bm1..bm8` single-chunk + `wide` `M>8`) x `{nolse, lse}`
//!   - STEP 17 (`LMH_S17_CONTRACT`, 4 graphs): `Q2Top32RerankBlkCore` ext `f16_{greedy_k16, greedy_k32, topk_nolse, topk_lse}`
//!
//! All routing, tile, and Pass-2 candidate choices are derived from shapes + `f5a_rules.LmhSettings`
//! (shared with v1 `src/w8a8/hint8_decode.zig`) — zero caller-chosen tuning knobs in any spec.
//! Every pipeline compile and bind goes strictly through `groups/common/fc_pipeline.zig`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const fc_pipeline = @import("fc_pipeline");
const g = @import("f5b_graphs.zig");
const rules = @import("f5a_rules.zig");
const base_dispatch = @import("dispatch.zig");

const op_contract = qs.op_contract;
pub const DispatchError = base_dispatch.DispatchError;
pub const DispatchResult = base_dispatch.DispatchResult;
pub const Route = base_dispatch.Route;
pub const SIMD_WIDTH: u32 = base_dispatch.SIMD_WIDTH;

/// Metal per-axis threadgroup grid limit (`65535`).
pub const MAX_GRID_X: u32 = 65535;
pub const MAX_GRID_Y: u32 = 65535;

// Named Metal 4.0 function-constant indices matching `nax_int8_f5a_common.qkh.hpp` (205..216)
// and `nax_int8_f5b_common.qkh.hpp` (217..226).
const FC_N: u32 = 205;
const FC_K: u32 = 206;
const FC_ROW: u32 = 209;
const FC_SUM64: u32 = 216;
const FC_VOCAB: u32 = 217;
const FC_NUM_TGS: u32 = 218;
const FC_HAS_MASK: u32 = 220;
const FC_OUT_DT: u32 = 221;
const FC_TOPK: u32 = 222;
const FC_TOPK_P1: u32 = 223;
const FC_TOPK1: u32 = 224;
const FC_HAS_SOFTCAP: u32 = 226;

const F16_ONLY = op_contract.DTypeSet.only(.float16);
const F32_ONLY = op_contract.DTypeSet.only(.float32);
const I8_ONLY = op_contract.DTypeSet.only(.int8);
const U8_ONLY = op_contract.DTypeSet.only(.uint8);
const I32_ONLY = op_contract.DTypeSet.only(.int32);

pub const OutLogitDType = enum(u32) {
    bfloat16 = 0,
    float16 = 1,
    float32 = 2,
};

fn softcapBits(cap: f32) struct { cap: u32, inv: u32 } {
    if (cap > 0.0 and std.math.isFinite(cap)) {
        return .{ .cap = @bitCast(cap), .inv = @bitCast(@as(f32, 1.0) / cap) };
    }
    return .{ .cap = 0, .inv = 0 };
}

fn makeBundle(comptime prefix: []const u8) qs.KernelBundle {
    return .{
        .fn_name_z = @field(fusion_gen, prefix ++ "_metal_fn"),
        .msl_source = @field(fusion_gen, prefix ++ "_metal_msl"),
        .math_mode = @field(fusion_gen, prefix ++ "_metal_math_mode"),
    };
}

fn tableBundles(comptime table: anytype) [table.len]qs.KernelBundle {
    @setEvalBranchQuota(500_000);
    var out: [table.len]qs.KernelBundle = undefined;
    inline for (table, 0..) |e, i| out[i] = makeBundle(e.id);
    return out;
}

fn tableKernelNames(comptime table: anytype) [table.len][:0]const u8 {
    @setEvalBranchQuota(500_000);
    var out: [table.len][:0]const u8 = undefined;
    inline for (table, 0..) |e, i| out[i] = @field(fusion_gen, e.id ++ "_metal_fn");
    return out;
}

fn bufSlot(comptime root: fusion.tree.Root, comptime name: []const u8) u32 {
    @setEvalBranchQuota(500_000);
    const layout = comptime fusion.params.deriveRootAbiLayout(root, .metal);
    for (layout.buffers) |buf| {
        if (std.mem.eql(u8, buf.name, name)) return buf.index;
    }
    @compileError("missing buffer slot " ++ name);
}

fn paramsSlot(comptime root: fusion.tree.Root) u32 {
    @setEvalBranchQuota(500_000);
    const layout = comptime fusion.params.deriveRootAbiLayout(root, .metal);
    return layout.params_buffer_index;
}

fn argSpec(
    comptime role: op_contract.OperandRole,
    comptime required: bool,
    comptime rank: op_contract.Rank,
    comptime dtypes: op_contract.DTypeSet,
) op_contract.ArgContract(Route) {
    return .{
        .role = role,
        .required = required,
        .rank = rank,
        .dtypes = dtypes,
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    };
}

fn checkAligned(f: op_contract.ArgFacts, alignment: u64) op_contract.Error!void {
    if (!op_contract.isByteOffsetAligned(f, alignment)) return error.InvalidShape;
}

fn checkMaskFacts(mkf: op_contract.ArgFacts, vocab: u32) op_contract.Error!u64 {
    const n = try op_contract.checkedPosDimU32(mkf.shape[0]);
    if (n < vocab) return error.InvalidShape;
    return n;
}

// =============================================================================
// 1. STEP 15: Q2-G64 Pass 1 Unified Contract & Dispatch (10 graphs: 5 routes x {nolse,lse})
// =============================================================================
pub const LmhS15Spec = struct {
    vocab: u32,
    /// Optional explicit Pass-1 top-K override (`1..32`); when null, derived via `f5a_rules.resolveQ2Pass1Plan`.
    top_k_p1: ?u32 = null,
    need_lse: bool = false,
    has_mask: bool = false,
    out_dt: OutLogitDType = .bfloat16,
    softcap: f32 = 0.0,
};

/// Internal/test-only contract input binding `LmhS15Spec` with `rules.LmhSettings` loaded
/// by `rules.loadLmhSettings(dev.info.supportsNax())` (public specs carry zero settings).
pub const LmhS15ContractMeta = struct {
    spec: LmhS15Spec,
    settings: rules.LmhSettings,
};

pub const LmhS15Arg = enum(u8) { x_rot, wq_q2, ws_q2, wb_q2, mask, out_v, out_i, out_max, out_sum };
pub const LmhS15Dims = struct {
    m: u32,
    k: u32,
    vocab: u32,
    bn: u32,
    num_tgs: u32,
    top_k_p1: u32,
    tg_x: u32,
    uses_sum64_fc: bool,
    sum64_tg: bool,
    need_lse: bool,
    topk1: bool,
    has_mask: bool,
    out_dt: OutLogitDType,
    cap_bits: u32,
    inv_cap_bits: u32,
    table_idx: usize,
};

pub const LMH_S15_BUNDLES = tableBundles(g.LMH_S15_TABLE);
const LMH_S15_KERNELS = tableKernelNames(g.LMH_S15_TABLE);

pub const LMH_S15_CONTRACT: op_contract.OpContract(LmhS15Arg, Route, LmhS15ContractMeta, LmhS15Dims) = .{
    .args = .init(.{
        .x_rot = argSpec(.buffer_ro, true, op_contract.Rank.exact(2), F16_ONLY),
        .wq_q2 = argSpec(.buffer_ro, true, op_contract.Rank.exact(2), U8_ONLY),
        .ws_q2 = argSpec(.buffer_ro, true, op_contract.Rank.exact(2), F16_ONLY),
        .wb_q2 = argSpec(.buffer_ro, true, op_contract.Rank.exact(2), F16_ONLY),
        .mask = argSpec(.buffer_ro, true, op_contract.Rank.exact(1), U8_ONLY),
        .out_v = argSpec(.buffer_wo, true, op_contract.Rank.range(2, 3), F32_ONLY),
        .out_i = argSpec(.buffer_wo, true, op_contract.Rank.range(2, 3), I32_ONLY),
        .out_max = argSpec(.buffer_wo, false, op_contract.Rank.exact(2), F32_ONLY),
        .out_sum = argSpec(.buffer_wo, false, op_contract.Rank.exact(2), F32_ONLY),
    }),
    .kernels = .init(.{ .metal = &LMH_S15_KERNELS }),
    .dims = checkLmhS15,
};

fn checkLmhS15OutShapes(
    ovf: op_contract.ArgFacts,
    oif: op_contract.ArgFacts,
    omf_opt: ?op_contract.ArgFacts,
    osf_opt: ?op_contract.ArgFacts,
    m: u32,
    num_tgs: u32,
    top_k_p1: u32,
    need_lse: bool,
) op_contract.Error!struct { vi_e: u64, ms_e: u64, topk1: bool } {
    const topk1 = (top_k_p1 == 1 and !need_lse);
    if (topk1) {
        if (ovf.ndim != 2 or oif.ndim != 2) return error.InvalidShape;
        if (try op_contract.checkedPosDimU32(ovf.shape[0]) != m or try op_contract.checkedPosDimU32(ovf.shape[1]) != num_tgs) return error.InvalidShape;
        if (try op_contract.checkedPosDimU32(oif.shape[0]) != m or try op_contract.checkedPosDimU32(oif.shape[1]) != num_tgs) return error.InvalidShape;
    } else {
        if (ovf.ndim != 3 or oif.ndim != 3) return error.InvalidShape;
        if (try op_contract.checkedPosDimU32(ovf.shape[0]) != m or try op_contract.checkedPosDimU32(ovf.shape[1]) != num_tgs or try op_contract.checkedPosDimU32(ovf.shape[2]) != top_k_p1) return error.InvalidShape;
        if (try op_contract.checkedPosDimU32(oif.shape[0]) != m or try op_contract.checkedPosDimU32(oif.shape[1]) != num_tgs or try op_contract.checkedPosDimU32(oif.shape[2]) != top_k_p1) return error.InvalidShape;
    }
    try checkAligned(ovf, 4);
    try checkAligned(oif, 4);
    const ms_e = try op_contract.checkedMulU64(m, num_tgs);
    if (need_lse) {
        const omf = omf_opt orelse return error.InvalidShape;
        const osf = osf_opt orelse return error.InvalidShape;
        if (try op_contract.checkedPosDimU32(omf.shape[0]) != m or try op_contract.checkedPosDimU32(omf.shape[1]) != num_tgs) return error.InvalidShape;
        if (try op_contract.checkedPosDimU32(osf.shape[0]) != m or try op_contract.checkedPosDimU32(osf.shape[1]) != num_tgs) return error.InvalidShape;
        try checkAligned(omf, 4);
        try checkAligned(osf, 4);
    } else {
        if (omf_opt != null or osf_opt != null) return error.InvalidShape;
    }
    return .{
        .vi_e = if (topk1) ms_e else try op_contract.checkedMulU64(ms_e, top_k_p1),
        .ms_e = if (need_lse) ms_e else 0,
        .topk1 = topk1,
    };
}

fn checkLmhS15(f: *const op_contract.Facts(LmhS15Arg), meta: LmhS15ContractMeta) op_contract.Error!op_contract.Need(LmhS15Arg, LmhS15Dims) {
    const sp = meta.spec;
    const xf = f.get(.x_rot).?;
    const qf = f.get(.wq_q2).?;
    const sf = f.get(.ws_q2).?;
    const bf = f.get(.wb_q2).?;
    const mkf = f.get(.mask).?;
    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n_tot = try op_contract.checkedPosDimU32(qf.shape[0]);
    if (sp.vocab < 1 or sp.vocab > n_tot) return error.InvalidShape;
    const plan = rules.resolveQ2Pass1Plan(m, k, sp.vocab, sp.top_k_p1, meta.settings) orelse return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(qf.shape[1]) != k / 4) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(sf.shape[0]) != n_tot or try op_contract.checkedPosDimU32(sf.shape[1]) != k / 64) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(bf.shape[0]) != n_tot or try op_contract.checkedPosDimU32(bf.shape[1]) != k / 64) return error.InvalidShape;
    if (plan.num_tgs > MAX_GRID_X) return error.InvalidShape;

    const mk_elems: u64 = if (sp.has_mask) try checkMaskFacts(mkf, sp.vocab) else try op_contract.checkedPosDimU32(mkf.shape[0]);
    const out_chk = try checkLmhS15OutShapes(f.get(.out_v).?, f.get(.out_i).?, f.get(.out_max), f.get(.out_sum), m, plan.num_tgs, plan.top_k_p1, sp.need_lse);
    try checkAligned(xf, 8);
    try checkAligned(qf, 16);
    try checkAligned(sf, 2);
    try checkAligned(bf, 2);
    const sc = softcapBits(sp.softcap);
    const lse_off: usize = @intFromBool(sp.need_lse);
    const tidx: usize = switch (plan.route) {
        .nax_smallm_bn64 => 0 + lse_off,
        .nax_m128_bn64 => 2 + lse_off,
        .nax_bn128 => 4 + lse_off,
        .simt_tm1 => 6 + lse_off,
        .simt_tm8 => if (m <= 8) (6 + (@as(usize, m) - 1) * 2 + lse_off) else (22 + lse_off),
    };
    return .{
        .dims = .{
            .m = m, .k = k, .vocab = sp.vocab, .bn = plan.bn, .num_tgs = plan.num_tgs,
            .top_k_p1 = plan.top_k_p1, .tg_x = plan.tg_x,
            .uses_sum64_fc = g.LMH_S15_TABLE[tidx].uses_sum64_fc, .sum64_tg = plan.sum64_tg,
            .need_lse = sp.need_lse, .topk1 = out_chk.topk1,
            .has_mask = sp.has_mask, .out_dt = sp.out_dt, .cap_bits = sc.cap, .inv_cap_bits = sc.inv,
            .table_idx = tidx,
        },
        .elems = .init(.{
            .x_rot = try op_contract.checkedMulU64(m, k),
            .wq_q2 = try op_contract.checkedMulU64(n_tot, k / 4),
            .ws_q2 = try op_contract.checkedMulU64(n_tot, k / 64),
            .wb_q2 = try op_contract.checkedMulU64(n_tot, k / 64),
            .mask = mk_elems,
            .out_v = out_chk.vi_e, .out_i = out_chk.vi_e,
            .out_max = out_chk.ms_e, .out_sum = out_chk.ms_e,
        }),
    };
}

fn lmhS15FnConstants(d: LmhS15Dims) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putUint32(FC_K, d.k);
    if (d.uses_sum64_fc) try fc.putUint32(FC_SUM64, @intFromBool(d.sum64_tg));
    try fc.putUint32(FC_VOCAB, d.vocab);
    try fc.putUint32(FC_NUM_TGS, d.num_tgs);
    try fc.putUint32(FC_HAS_MASK, @intFromBool(d.has_mask));
    try fc.putUint32(FC_OUT_DT, @intFromEnum(d.out_dt));
    try fc.putUint32(FC_TOPK_P1, d.top_k_p1);
    if (!d.need_lse) try fc.putUint32(FC_TOPK1, @intFromBool(d.topk1));
    try fc.putUint32(FC_HAS_SOFTCAP, @intFromBool(d.cap_bits != 0));
    return fc;
}

/// Test-only entry with explicit `rules.LmhSettings` (production callers use `encodeLmhS15WithPso`).
pub fn encodeLmhS15WithPsoSettings(enc: *qs.Encoder, pso: qs.Pipeline, sp: LmhS15Spec, settings: rules.LmhSettings, x_rot: qs.Tensor, wq_q2: qs.Tensor, ws_q2: qs.Tensor, wb_q2: qs.Tensor, mask: qs.Tensor, out_v: qs.Tensor, out_i: qs.Tensor, out_max: ?qs.Tensor, out_sum: ?qs.Tensor) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS15Arg) = .init(.{
        .x_rot = x_rot.facts(), .wq_q2 = wq_q2.facts(), .ws_q2 = ws_q2.facts(), .wb_q2 = wb_q2.facts(),
        .mask = mask.facts(), .out_v = out_v.facts(), .out_i = out_i.facts(),
        .out_max = if (out_max) |t| t.facts() else null,
        .out_sum = if (out_sum) |t| t.facts() else null,
    });
    const v = try op_contract.validate(&LMH_S15_CONTRACT, .metal, &facts, .{ .spec = sp, .settings = settings });
    const d = v.dims;
    const bundle = LMH_S15_BUNDLES[d.table_idx];
    const expected_fc = try lmhS15FnConstants(d);
    try fc_pipeline.bindChecked(enc, v.ticket(), bundle, pso, &expected_fc, d.tg_x);
    const p = g.F5bMRowsSoftcapParams{ .m_rows = d.m, .softcap_bits = d.cap_bits, .inv_softcap_bits = d.inv_cap_bits };
    const grid = [3]u32{ d.num_tgs, 1, 1 };
    const tg = [3]u32{ d.tg_x, 1, 1 };
    if (d.need_lse) {
        const root = g.LMH_S15_TABLE[1].graph.single;
        try enc.setTensorReadOnly(x_rot, comptime bufSlot(root, "x_rot"));
        try enc.setTensorReadOnly(wq_q2, comptime bufSlot(root, "wq_q2"));
        try enc.setTensorReadOnly(ws_q2, comptime bufSlot(root, "ws_q2"));
        try enc.setTensorReadOnly(wb_q2, comptime bufSlot(root, "wb_q2"));
        try enc.setTensorReadOnly(mask, comptime bufSlot(root, "mask"));
        try enc.setTensor(out_v, comptime bufSlot(root, "out_v"));
        try enc.setTensor(out_i, comptime bufSlot(root, "out_i"));
        try enc.setTensor(out_max.?, comptime bufSlot(root, "out_max"));
        try enc.setTensor(out_sum.?, comptime bufSlot(root, "out_sum"));
        try enc.setValue(g.F5bMRowsSoftcapParams, &p, comptime paramsSlot(root));
    } else {
        const root = g.LMH_S15_TABLE[0].graph.single;
        try enc.setTensorReadOnly(x_rot, comptime bufSlot(root, "x_rot"));
        try enc.setTensorReadOnly(wq_q2, comptime bufSlot(root, "wq_q2"));
        try enc.setTensorReadOnly(ws_q2, comptime bufSlot(root, "ws_q2"));
        try enc.setTensorReadOnly(wb_q2, comptime bufSlot(root, "wb_q2"));
        try enc.setTensorReadOnly(mask, comptime bufSlot(root, "mask"));
        try enc.setTensor(out_v, comptime bufSlot(root, "out_v"));
        try enc.setTensor(out_i, comptime bufSlot(root, "out_i"));
        try enc.setValue(g.F5bMRowsSoftcapParams, &p, comptime paramsSlot(root));
    }
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = bundle.fn_name_z, .grid = grid, .tg = tg, .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = g.LMH_S15_TABLE[d.table_idx].smem } };
}

pub fn encodeLmhS15WithPso(dev: qs.Device, enc: *qs.Encoder, pso: qs.Pipeline, sp: LmhS15Spec, x_rot: qs.Tensor, wq_q2: qs.Tensor, ws_q2: qs.Tensor, wb_q2: qs.Tensor, mask: qs.Tensor, out_v: qs.Tensor, out_i: qs.Tensor, out_max: ?qs.Tensor, out_sum: ?qs.Tensor) DispatchError!DispatchResult {
    const settings = rules.loadLmhSettings(dev.info.supportsNax());
    return encodeLmhS15WithPsoSettings(enc, pso, sp, settings, x_rot, wq_q2, ws_q2, wb_q2, mask, out_v, out_i, out_max, out_sum);
}

/// Test-only entry with explicit `rules.LmhSettings` (production callers use `encodeLmhS15`).
pub fn encodeLmhS15WithSettings(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, sp: LmhS15Spec, settings: rules.LmhSettings, x_rot: qs.Tensor, wq_q2: qs.Tensor, ws_q2: qs.Tensor, wb_q2: qs.Tensor, mask: qs.Tensor, out_v: qs.Tensor, out_i: qs.Tensor, out_max: ?qs.Tensor, out_sum: ?qs.Tensor) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS15Arg) = .init(.{
        .x_rot = x_rot.facts(), .wq_q2 = wq_q2.facts(), .ws_q2 = ws_q2.facts(), .wb_q2 = wb_q2.facts(),
        .mask = mask.facts(), .out_v = out_v.facts(), .out_i = out_i.facts(),
        .out_max = if (out_max) |t| t.facts() else null,
        .out_sum = if (out_sum) |t| t.facts() else null,
    });
    const v = try op_contract.validate(&LMH_S15_CONTRACT, .metal, &facts, .{ .spec = sp, .settings = settings });
    const d = v.dims;
    const fc = try lmhS15FnConstants(d);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, LMH_S15_BUNDLES[d.table_idx], &fc);
    return encodeLmhS15WithPsoSettings(enc, pso, sp, settings, x_rot, wq_q2, ws_q2, wb_q2, mask, out_v, out_i, out_max, out_sum);
}

pub fn encodeLmhS15(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, sp: LmhS15Spec, x_rot: qs.Tensor, wq_q2: qs.Tensor, ws_q2: qs.Tensor, wb_q2: qs.Tensor, mask: qs.Tensor, out_v: qs.Tensor, out_i: qs.Tensor, out_max: ?qs.Tensor, out_sum: ?qs.Tensor) DispatchError!DispatchResult {
    const settings = rules.loadLmhSettings(dev.info.supportsNax());
    return encodeLmhS15WithSettings(dev, cache, enc, sp, settings, x_rot, wq_q2, ws_q2, wb_q2, mask, out_v, out_i, out_max, out_sum);
}

// =============================================================================
// 2. STEP 17: Q2Top32RerankBlkCore ext (3 caller-backed f16 graphs)
// =============================================================================
pub const LmhS17Spec = struct {
    vocab: u32,
    top_k_p1: u32 = 4, // 1..32
    top_k: u32 = 1, // 1..32 when need_lse or return_topk
    need_lse: bool = false,
    return_topk: bool = false,
    out_dt: OutLogitDType = .bfloat16,
    softcap: f32 = 0.0,
};

/// Internal/test-only contract input binding `LmhS17Spec` with `rules.LmhSettings` loaded
/// by `rules.loadLmhSettings(dev.info.supportsNax())` (public specs carry zero settings).
pub const LmhS17ContractMeta = struct {
    spec: LmhS17Spec,
    settings: rules.LmhSettings,
};
pub const LmhS17Arg = enum(u8) { x_rot, wq, ws, out_v, out_i, out_max, out_sum, top_ids, top_lps };
const LmhS17Dims = struct {
    m: u32, n_tot: u32, k: u32, vocab: u32, num_tgs: u32,
    top_k_p1: u32, top_k: u32, rerank_k: u32,
    is_row: bool, need_lse: bool, return_topk: bool,
    out_dt: OutLogitDType, cap_bits: u32, inv_cap_bits: u32, table_idx: usize,
};

pub const LMH_S17_BUNDLES = tableBundles(g.LMH_S17_TABLE);
const LMH_S17_KERNELS = tableKernelNames(g.LMH_S17_TABLE);

pub const LMH_S17_CONTRACT: op_contract.OpContract(LmhS17Arg, Route, LmhS17ContractMeta, LmhS17Dims) = .{
    .args = .init(.{
        .x_rot = argSpec(.buffer_ro, true, op_contract.Rank.exact(2), F16_ONLY),
        .wq = argSpec(.buffer_ro, true, op_contract.Rank.exact(2), I8_ONLY),
        .ws = argSpec(.buffer_ro, true, op_contract.Rank.range(1, 2), F32_ONLY),
        .out_v = argSpec(.buffer_ro, true, op_contract.Rank.exact(3), F32_ONLY),
        .out_i = argSpec(.buffer_ro, true, op_contract.Rank.exact(3), I32_ONLY),
        .out_max = argSpec(.buffer_ro, false, op_contract.Rank.exact(2), F32_ONLY),
        .out_sum = argSpec(.buffer_ro, false, op_contract.Rank.exact(2), F32_ONLY),
        .top_ids = argSpec(.buffer_wo, true, op_contract.Rank.range(1, 2), I32_ONLY),
        .top_lps = argSpec(.buffer_wo, false, op_contract.Rank.exact(2), F32_ONLY),
    }),
    .kernels = .init(.{ .metal = &LMH_S17_KERNELS }),
    .dims = checkLmhS17,
};

fn checkLmhS17(f: *const op_contract.Facts(LmhS17Arg), meta: LmhS17ContractMeta) op_contract.Error!op_contract.Need(LmhS17Arg, LmhS17Dims) {
    const sp = meta.spec;
    if (sp.top_k_p1 < 1 or sp.top_k_p1 > 32) return error.InvalidShape;
    const eff_topk = sp.need_lse or sp.return_topk;
    const rerank_k: u32 = rules.resolveQ2Pass2RerankK(sp.need_lse, sp.return_topk, meta.settings);
    if (eff_topk) {
        if (sp.top_k < 1 or sp.top_k > 32 or sp.top_k > sp.vocab) return error.InvalidShape;
    }
    const xf = f.get(.x_rot).?;
    const wqf = f.get(.wq).?;
    const wsf = f.get(.ws).?;
    const ovf = f.get(.out_v).?;
    const oif = f.get(.out_i).?;
    const idf = f.get(.top_ids).?;
    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n_tot = try op_contract.checkedPosDimU32(wqf.shape[0]);
    if (m > MAX_GRID_Y or k < 256 or (k % 256) != 0) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(wqf.shape[1]) != k or sp.vocab < 1 or sp.vocab > n_tot) return error.InvalidShape;

    const is_row = (wsf.ndim == 1);
    const ws_e: u64 = if (is_row) blk: {
        if (try op_contract.checkedPosDimU32(wsf.shape[0]) != n_tot) return error.InvalidShape;
        break :blk n_tot;
    } else blk: {
        if (try op_contract.checkedPosDimU32(wsf.shape[0]) != k / 256 or try op_contract.checkedPosDimU32(wsf.shape[1]) != n_tot) return error.InvalidShape;
        break :blk try op_contract.checkedMulU64(k / 256, n_tot);
    };
    const num_tgs = try op_contract.checkedPosDimU32(ovf.shape[1]);
    if (try op_contract.checkedPosDimU32(ovf.shape[0]) != m or try op_contract.checkedPosDimU32(ovf.shape[2]) != sp.top_k_p1) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(oif.shape[0]) != m or try op_contract.checkedPosDimU32(oif.shape[1]) != num_tgs or try op_contract.checkedPosDimU32(oif.shape[2]) != sp.top_k_p1) return error.InvalidShape;

    const ms_e = try op_contract.checkedMulU64(m, num_tgs);
    if (sp.need_lse) {
        const omf = f.get(.out_max) orelse return error.InvalidShape;
        const osf = f.get(.out_sum) orelse return error.InvalidShape;
        if (try op_contract.checkedPosDimU32(omf.shape[0]) != m or try op_contract.checkedPosDimU32(omf.shape[1]) != num_tgs) return error.InvalidShape;
        if (try op_contract.checkedPosDimU32(osf.shape[0]) != m or try op_contract.checkedPosDimU32(osf.shape[1]) != num_tgs) return error.InvalidShape;
        try checkAligned(omf, 4);
        try checkAligned(osf, 4);
    } else {
        if (f.get(.out_max) != null or f.get(.out_sum) != null) return error.InvalidShape;
    }

    var ids_e: u64 = m;
    var lps_e: u64 = 0;
    if (eff_topk) {
        const lpf = f.get(.top_lps) orelse return error.InvalidShape;
        if (idf.ndim != 2 or try op_contract.checkedPosDimU32(idf.shape[0]) != m or try op_contract.checkedPosDimU32(idf.shape[1]) != sp.top_k) return error.InvalidShape;
        if (try op_contract.checkedPosDimU32(lpf.shape[0]) != m or try op_contract.checkedPosDimU32(lpf.shape[1]) != sp.top_k) return error.InvalidShape;
        try checkAligned(lpf, 4);
        ids_e = try op_contract.checkedMulU64(m, sp.top_k);
        lps_e = ids_e;
    } else {
        if (f.get(.top_lps) != null) return error.InvalidShape;
        if (idf.ndim != 1 or try op_contract.checkedPosDimU32(idf.shape[0]) != m) return error.InvalidShape;
    }

    try checkAligned(xf, 8);
    try checkAligned(wqf, 16);
    try checkAligned(wsf, 4);
    try checkAligned(ovf, 4);
    try checkAligned(oif, 4);
    try checkAligned(idf, 4);

    const sc = softcapBits(sp.softcap);
    const tidx: usize = if (sp.need_lse) 3 else if (eff_topk) 2 else if (rerank_k == 16) 0 else 1;
    const cand_e = try op_contract.checkedMulU64(ms_e, sp.top_k_p1);
    return .{
        .dims = .{
            .m = m, .n_tot = n_tot, .k = k, .vocab = sp.vocab, .num_tgs = num_tgs,
            .top_k_p1 = sp.top_k_p1, .top_k = sp.top_k, .rerank_k = rerank_k,
            .is_row = is_row, .need_lse = sp.need_lse, .return_topk = eff_topk,
            .out_dt = sp.out_dt, .cap_bits = sc.cap, .inv_cap_bits = sc.inv, .table_idx = tidx,
        },
        .elems = .init(.{
            .x_rot = try op_contract.checkedMulU64(m, k),
            .wq = try op_contract.checkedMulU64(n_tot, k),
            .ws = ws_e,
            .out_v = cand_e, .out_i = cand_e,
            .out_max = if (sp.need_lse) ms_e else 0,
            .out_sum = if (sp.need_lse) ms_e else 0,
            .top_ids = ids_e, .top_lps = lps_e,
        }),
    };
}

fn lmhS17FnConstants(d: LmhS17Dims) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putUint32(FC_N, d.n_tot);
    try fc.putUint32(FC_K, d.k);
    try fc.putUint32(FC_ROW, @intFromBool(d.is_row));
    try fc.putUint32(FC_VOCAB, d.vocab);
    try fc.putUint32(FC_NUM_TGS, d.num_tgs);
    try fc.putUint32(FC_OUT_DT, @intFromEnum(d.out_dt));
    if (d.need_lse or d.return_topk) {
        try fc.putUint32(FC_TOPK, d.top_k);
    }
    try fc.putUint32(FC_TOPK_P1, d.top_k_p1);
    try fc.putUint32(FC_HAS_SOFTCAP, @intFromBool(d.cap_bits != 0));
    return fc;
}

/// Test-only entry with explicit `rules.LmhSettings` (production callers use `encodeLmhS17WithPso`).
pub fn encodeLmhS17WithPsoSettings(enc: *qs.Encoder, pso: qs.Pipeline, sp: LmhS17Spec, settings: rules.LmhSettings, x_rot: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, out_v: qs.Tensor, out_i: qs.Tensor, out_max: ?qs.Tensor, out_sum: ?qs.Tensor, top_ids: qs.Tensor, top_lps: ?qs.Tensor) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS17Arg) = .init(.{
        .x_rot = x_rot.facts(), .wq = wq.facts(), .ws = ws.facts(),
        .out_v = out_v.facts(), .out_i = out_i.facts(),
        .out_max = if (out_max) |t| t.facts() else null,
        .out_sum = if (out_sum) |t| t.facts() else null,
        .top_ids = top_ids.facts(),
        .top_lps = if (top_lps) |t| t.facts() else null,
    });
    const v = try op_contract.validate(&LMH_S17_CONTRACT, .metal, &facts, .{ .spec = sp, .settings = settings });
    const d = v.dims;
    const bundle = LMH_S17_BUNDLES[d.table_idx];
    const expected_fc = try lmhS17FnConstants(d);
    try fc_pipeline.bindChecked(enc, v.ticket(), bundle, pso, &expected_fc, 256);
    const p = g.F5bSoftcapParams{ .softcap_bits = d.cap_bits, .inv_softcap_bits = d.inv_cap_bits };
    const grid = [3]u32{ 1, d.m, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    switch (d.table_idx) {
        0, 1 => {
            const root = g.LMH_S17_TABLE[0].graph.single;
            try enc.setTensorReadOnly(x_rot, comptime bufSlot(root, "x_rot"));
            try enc.setTensorReadOnly(wq, comptime bufSlot(root, "wq"));
            try enc.setTensorReadOnly(ws, comptime bufSlot(root, "ws"));
            try enc.setTensorReadOnly(out_v, comptime bufSlot(root, "out_v"));
            try enc.setTensorReadOnly(out_i, comptime bufSlot(root, "out_i"));
            try enc.setTensor(top_ids, comptime bufSlot(root, "top_ids"));
            try enc.setValue(g.F5bSoftcapParams, &p, comptime paramsSlot(root));
        },
        2 => {
            const root = g.LMH_S17_TABLE[2].graph.single;
            try enc.setTensorReadOnly(x_rot, comptime bufSlot(root, "x_rot"));
            try enc.setTensorReadOnly(wq, comptime bufSlot(root, "wq"));
            try enc.setTensorReadOnly(ws, comptime bufSlot(root, "ws"));
            try enc.setTensorReadOnly(out_v, comptime bufSlot(root, "out_v"));
            try enc.setTensorReadOnly(out_i, comptime bufSlot(root, "out_i"));
            try enc.setTensor(top_ids, comptime bufSlot(root, "top_ids"));
            try enc.setTensor(top_lps.?, comptime bufSlot(root, "top_lps"));
            try enc.setValue(g.F5bSoftcapParams, &p, comptime paramsSlot(root));
        },
        3 => {
            const root = g.LMH_S17_TABLE[3].graph.single;
            try enc.setTensorReadOnly(x_rot, comptime bufSlot(root, "x_rot"));
            try enc.setTensorReadOnly(wq, comptime bufSlot(root, "wq"));
            try enc.setTensorReadOnly(ws, comptime bufSlot(root, "ws"));
            try enc.setTensorReadOnly(out_v, comptime bufSlot(root, "out_v"));
            try enc.setTensorReadOnly(out_i, comptime bufSlot(root, "out_i"));
            try enc.setTensorReadOnly(out_max.?, comptime bufSlot(root, "out_max"));
            try enc.setTensorReadOnly(out_sum.?, comptime bufSlot(root, "out_sum"));
            try enc.setTensor(top_ids, comptime bufSlot(root, "top_ids"));
            try enc.setTensor(top_lps.?, comptime bufSlot(root, "top_lps"));
            try enc.setValue(g.F5bSoftcapParams, &p, comptime paramsSlot(root));
        },
        else => unreachable,
    }
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = bundle.fn_name_z, .grid = grid, .tg = tg, .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = g.LMH_S17_TABLE[d.table_idx].smem } };
}

pub fn encodeLmhS17WithPso(dev: qs.Device, enc: *qs.Encoder, pso: qs.Pipeline, sp: LmhS17Spec, x_rot: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, out_v: qs.Tensor, out_i: qs.Tensor, out_max: ?qs.Tensor, out_sum: ?qs.Tensor, top_ids: qs.Tensor, top_lps: ?qs.Tensor) DispatchError!DispatchResult {
    const settings = rules.loadLmhSettings(dev.info.supportsNax());
    return encodeLmhS17WithPsoSettings(enc, pso, sp, settings, x_rot, wq, ws, out_v, out_i, out_max, out_sum, top_ids, top_lps);
}

/// Test-only entry with explicit `rules.LmhSettings` (production callers use `encodeLmhS17`).
pub fn encodeLmhS17WithSettings(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, sp: LmhS17Spec, settings: rules.LmhSettings, x_rot: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, out_v: qs.Tensor, out_i: qs.Tensor, out_max: ?qs.Tensor, out_sum: ?qs.Tensor, top_ids: qs.Tensor, top_lps: ?qs.Tensor) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS17Arg) = .init(.{
        .x_rot = x_rot.facts(), .wq = wq.facts(), .ws = ws.facts(),
        .out_v = out_v.facts(), .out_i = out_i.facts(),
        .out_max = if (out_max) |t| t.facts() else null,
        .out_sum = if (out_sum) |t| t.facts() else null,
        .top_ids = top_ids.facts(),
        .top_lps = if (top_lps) |t| t.facts() else null,
    });
    const v = try op_contract.validate(&LMH_S17_CONTRACT, .metal, &facts, .{ .spec = sp, .settings = settings });
    const d = v.dims;
    const fc = try lmhS17FnConstants(d);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, LMH_S17_BUNDLES[d.table_idx], &fc);
    return encodeLmhS17WithPsoSettings(enc, pso, sp, settings, x_rot, wq, ws, out_v, out_i, out_max, out_sum, top_ids, top_lps);
}

pub fn encodeLmhS17(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, sp: LmhS17Spec, x_rot: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, out_v: qs.Tensor, out_i: qs.Tensor, out_max: ?qs.Tensor, out_sum: ?qs.Tensor, top_ids: qs.Tensor, top_lps: ?qs.Tensor) DispatchError!DispatchResult {
    const settings = rules.loadLmhSettings(dev.info.supportsNax());
    return encodeLmhS17WithSettings(dev, cache, enc, sp, settings, x_rot, wq, ws, out_v, out_i, out_max, out_sum, top_ids, top_lps);
}

// =============================================================================
// Comptime ABI slot-parity invariants across all 24 S15 graphs
// =============================================================================
comptime {
    @setEvalBranchQuota(500_000);
    for (0..g.LMH_S15_TABLE.len) |i| {
        const r0 = g.LMH_S15_TABLE[i & 1].graph.single;
        const r = g.LMH_S15_TABLE[i].graph.single;
        if ((i & 1) == 0) {
            if (bufSlot(r, "out_i") != bufSlot(r0, "out_i") or paramsSlot(r) != paramsSlot(r0)) @compileError("S15 nolse ABI mismatch");
        } else {
            if (bufSlot(r, "out_sum") != bufSlot(r0, "out_sum") or paramsSlot(r) != paramsSlot(r0)) @compileError("S15 lse ABI mismatch");
        }
    }
    {
        const g0 = g.LMH_S17_TABLE[0].graph.single;
        const g1 = g.LMH_S17_TABLE[1].graph.single;
        if (bufSlot(g1, "top_ids") != bufSlot(g0, "top_ids") or paramsSlot(g1) != paramsSlot(g0)) @compileError("S17 greedy ABI mismatch");
    }
}
