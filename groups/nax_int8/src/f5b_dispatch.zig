// SPDX-License-Identifier: Apache-2.0
//! Fail-Closed `op_contract` + `fc_pipeline` Dispatch for Package E F5b (`groups/nax_int8/` DeepSeek Q2-G64 LM Head, 10 graphs).
//!
//! Covers all 10 DeepSeek-reachable Q2-G64 LM-head graphs (`src/w8a8/hint8_decode.metal` STEP 15 & STEP 17):
//!   - STEP 15 (`LMH_S15_CONTRACT`, 9 graphs): `Q2G64GemvTop32Core` ext (`bm1..bm8` single-chunk + `wide` `M>8`, `nolse`)
//!   - STEP 17 (`LMH_S17_CONTRACT`, 1 graph): `Q2Top32RerankBlkCore` ext `f16_greedy_k32`
//!
//! All tile, `sum64_tg`, and Pass-1 top-K derivations come directly from shapes via `f5a_rules` — zero caller-chosen
//! tuning knobs in any spec. Every pipeline compile and bind goes strictly through `groups/common/fc_pipeline.zig`.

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
// 1. STEP 15: Q2-G64 Pass 1 SIMT GEMV Contract & Dispatch (9 nolse graphs)
// =============================================================================
pub const LmhS15Spec = struct {
    vocab: u32,
    /// Optional explicit Pass-1 top-K override (`1..32`); when null, derived via `f5a_rules.resolveQ2Pass1Plan`.
    top_k_p1: ?u32 = null,
    has_mask: bool = false,
    out_dt: OutLogitDType = .bfloat16,
    softcap: f32 = 0.0,
};

pub const LmhS15Arg = enum(u8) { x_rot, wq_q2, ws_q2, wb_q2, mask, out_v, out_i };
pub const LmhS15Dims = struct {
    m: u32,
    k: u32,
    vocab: u32,
    bn: u32,
    num_tgs: u32,
    top_k_p1: u32,
    tg_x: u32,
    sum64_tg: bool,
    topk1: bool,
    has_mask: bool,
    out_dt: OutLogitDType,
    cap_bits: u32,
    inv_cap_bits: u32,
    table_idx: usize,
};

pub const LMH_S15_BUNDLES = tableBundles(g.LMH_S15_TABLE);
const LMH_S15_KERNELS = tableKernelNames(g.LMH_S15_TABLE);

pub const LMH_S15_CONTRACT: op_contract.OpContract(LmhS15Arg, Route, LmhS15Spec, LmhS15Dims) = .{
    .args = .init(.{
        .x_rot = argSpec(.buffer_ro, true, op_contract.Rank.exact(2), F16_ONLY),
        .wq_q2 = argSpec(.buffer_ro, true, op_contract.Rank.exact(2), U8_ONLY),
        .ws_q2 = argSpec(.buffer_ro, true, op_contract.Rank.exact(2), F16_ONLY),
        .wb_q2 = argSpec(.buffer_ro, true, op_contract.Rank.exact(2), F16_ONLY),
        .mask = argSpec(.buffer_ro, true, op_contract.Rank.exact(1), U8_ONLY),
        .out_v = argSpec(.buffer_wo, true, op_contract.Rank.range(2, 3), F32_ONLY),
        .out_i = argSpec(.buffer_wo, true, op_contract.Rank.range(2, 3), I32_ONLY),
    }),
    .kernels = .init(.{ .metal = &LMH_S15_KERNELS }),
    .dims = checkLmhS15,
};

fn checkLmhS15(f: *const op_contract.Facts(LmhS15Arg), sp: LmhS15Spec) op_contract.Error!op_contract.Need(LmhS15Arg, LmhS15Dims) {
    const xf = f.get(.x_rot).?;
    const qf = f.get(.wq_q2).?;
    const sf = f.get(.ws_q2).?;
    const bf = f.get(.wb_q2).?;
    const mkf = f.get(.mask).?;
    const ovf = f.get(.out_v).?;
    const oif = f.get(.out_i).?;
    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n_tot = try op_contract.checkedPosDimU32(qf.shape[0]);
    if (sp.vocab < 1 or sp.vocab > n_tot) return error.InvalidShape;
    const plan = rules.resolveQ2Pass1Plan(m, k, sp.vocab, sp.top_k_p1, .{ .nax_available = false }) orelse return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(qf.shape[1]) != k / 4) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(sf.shape[0]) != n_tot or try op_contract.checkedPosDimU32(sf.shape[1]) != k / 64) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(bf.shape[0]) != n_tot or try op_contract.checkedPosDimU32(bf.shape[1]) != k / 64) return error.InvalidShape;
    if (plan.num_tgs > MAX_GRID_X) return error.InvalidShape;

    const mk_elems: u64 = if (sp.has_mask) try checkMaskFacts(mkf, sp.vocab) else try op_contract.checkedPosDimU32(mkf.shape[0]);
    const topk1 = (plan.top_k_p1 == 1);
    if (topk1) {
        if (ovf.ndim != 2 or oif.ndim != 2) return error.InvalidShape;
        if (try op_contract.checkedPosDimU32(ovf.shape[0]) != m or try op_contract.checkedPosDimU32(ovf.shape[1]) != plan.num_tgs) return error.InvalidShape;
        if (try op_contract.checkedPosDimU32(oif.shape[0]) != m or try op_contract.checkedPosDimU32(oif.shape[1]) != plan.num_tgs) return error.InvalidShape;
    } else {
        if (ovf.ndim != 3 or oif.ndim != 3) return error.InvalidShape;
        if (try op_contract.checkedPosDimU32(ovf.shape[0]) != m or try op_contract.checkedPosDimU32(ovf.shape[1]) != plan.num_tgs or try op_contract.checkedPosDimU32(ovf.shape[2]) != plan.top_k_p1) return error.InvalidShape;
        if (try op_contract.checkedPosDimU32(oif.shape[0]) != m or try op_contract.checkedPosDimU32(oif.shape[1]) != plan.num_tgs or try op_contract.checkedPosDimU32(oif.shape[2]) != plan.top_k_p1) return error.InvalidShape;
    }
    try checkAligned(xf, 8);
    try checkAligned(qf, 16);
    try checkAligned(sf, 2);
    try checkAligned(bf, 2);
    try checkAligned(ovf, 4);
    try checkAligned(oif, 4);

    const ms_e = try op_contract.checkedMulU64(m, plan.num_tgs);
    const vi_e = if (topk1) ms_e else try op_contract.checkedMulU64(ms_e, plan.top_k_p1);
    const sc = softcapBits(sp.softcap);
    const tidx: usize = if (m <= 8) (@as(usize, m) - 1) else 8;
    return .{
        .dims = .{
            .m = m, .k = k, .vocab = sp.vocab, .bn = plan.bn, .num_tgs = plan.num_tgs,
            .top_k_p1 = plan.top_k_p1, .tg_x = plan.tg_x,
            .sum64_tg = plan.sum64_tg, .topk1 = topk1,
            .has_mask = sp.has_mask, .out_dt = sp.out_dt, .cap_bits = sc.cap, .inv_cap_bits = sc.inv,
            .table_idx = tidx,
        },
        .elems = .init(.{
            .x_rot = try op_contract.checkedMulU64(m, k),
            .wq_q2 = try op_contract.checkedMulU64(n_tot, k / 4),
            .ws_q2 = try op_contract.checkedMulU64(n_tot, k / 64),
            .wb_q2 = try op_contract.checkedMulU64(n_tot, k / 64),
            .mask = mk_elems,
            .out_v = vi_e,
            .out_i = vi_e,
        }),
    };
}

fn lmhS15FnConstants(d: LmhS15Dims) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putUint32(FC_K, d.k);
    try fc.putUint32(FC_SUM64, @intFromBool(d.sum64_tg));
    try fc.putUint32(FC_VOCAB, d.vocab);
    try fc.putUint32(FC_NUM_TGS, d.num_tgs);
    try fc.putUint32(FC_HAS_MASK, @intFromBool(d.has_mask));
    try fc.putUint32(FC_OUT_DT, @intFromEnum(d.out_dt));
    try fc.putUint32(FC_TOPK_P1, d.top_k_p1);
    try fc.putUint32(FC_TOPK1, @intFromBool(d.topk1));
    try fc.putUint32(FC_HAS_SOFTCAP, @intFromBool(d.cap_bits != 0));
    return fc;
}

pub fn encodeLmhS15WithPso(enc: *qs.Encoder, pso: qs.Pipeline, sp: LmhS15Spec, x_rot: qs.Tensor, wq_q2: qs.Tensor, ws_q2: qs.Tensor, wb_q2: qs.Tensor, mask: qs.Tensor, out_v: qs.Tensor, out_i: qs.Tensor) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS15Arg) = .init(.{
        .x_rot = x_rot.facts(), .wq_q2 = wq_q2.facts(), .ws_q2 = ws_q2.facts(), .wb_q2 = wb_q2.facts(),
        .mask = mask.facts(), .out_v = out_v.facts(), .out_i = out_i.facts(),
    });
    const v = try op_contract.validate(&LMH_S15_CONTRACT, .metal, &facts, sp);
    const d = v.dims;
    const bundle = LMH_S15_BUNDLES[d.table_idx];
    const expected_fc = try lmhS15FnConstants(d);
    try fc_pipeline.bindChecked(enc, v.ticket(), bundle, pso, &expected_fc, d.tg_x);
    const p = g.F5bMRowsSoftcapParams{ .m_rows = d.m, .softcap_bits = d.cap_bits, .inv_softcap_bits = d.inv_cap_bits };
    const grid = [3]u32{ d.num_tgs, 1, 1 };
    const tg = [3]u32{ d.tg_x, 1, 1 };
    const root = g.LMH_S15_TABLE[0].graph.single;
    try enc.setTensorReadOnly(x_rot, comptime bufSlot(root, "x_rot"));
    try enc.setTensorReadOnly(wq_q2, comptime bufSlot(root, "wq_q2"));
    try enc.setTensorReadOnly(ws_q2, comptime bufSlot(root, "ws_q2"));
    try enc.setTensorReadOnly(wb_q2, comptime bufSlot(root, "wb_q2"));
    try enc.setTensorReadOnly(mask, comptime bufSlot(root, "mask"));
    try enc.setTensor(out_v, comptime bufSlot(root, "out_v"));
    try enc.setTensor(out_i, comptime bufSlot(root, "out_i"));
    try enc.setValue(g.F5bMRowsSoftcapParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = bundle.fn_name_z, .grid = grid, .tg = tg, .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = g.LMH_S15_TABLE[d.table_idx].smem } };
}

pub fn encodeLmhS15(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, sp: LmhS15Spec, x_rot: qs.Tensor, wq_q2: qs.Tensor, ws_q2: qs.Tensor, wb_q2: qs.Tensor, mask: qs.Tensor, out_v: qs.Tensor, out_i: qs.Tensor) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS15Arg) = .init(.{
        .x_rot = x_rot.facts(), .wq_q2 = wq_q2.facts(), .ws_q2 = ws_q2.facts(), .wb_q2 = wb_q2.facts(),
        .mask = mask.facts(), .out_v = out_v.facts(), .out_i = out_i.facts(),
    });
    const v = try op_contract.validate(&LMH_S15_CONTRACT, .metal, &facts, sp);
    const d = v.dims;
    const fc = try lmhS15FnConstants(d);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, LMH_S15_BUNDLES[d.table_idx], &fc);
    return encodeLmhS15WithPso(enc, pso, sp, x_rot, wq_q2, ws_q2, wb_q2, mask, out_v, out_i);
}

// =============================================================================
// 2. STEP 17: Q2Top32RerankBlkCore ext (1 DeepSeek f16 greedy_k32 graph)
// =============================================================================
pub const LmhS17Spec = struct {
    vocab: u32,
    top_k_p1: u32 = 4, // 1..32
    out_dt: OutLogitDType = .bfloat16,
    softcap: f32 = 0.0,
};

pub const LmhS17Arg = enum(u8) { x_rot, wq, ws, out_v, out_i, top_ids };
const LmhS17Dims = struct {
    m: u32, n_tot: u32, k: u32, vocab: u32, num_tgs: u32,
    top_k_p1: u32, is_row: bool, out_dt: OutLogitDType, cap_bits: u32, inv_cap_bits: u32,
};

pub const LMH_S17_BUNDLES = tableBundles(g.LMH_S17_TABLE);
const LMH_S17_KERNELS = tableKernelNames(g.LMH_S17_TABLE);

pub const LMH_S17_CONTRACT: op_contract.OpContract(LmhS17Arg, Route, LmhS17Spec, LmhS17Dims) = .{
    .args = .init(.{
        .x_rot = argSpec(.buffer_ro, true, op_contract.Rank.exact(2), F16_ONLY),
        .wq = argSpec(.buffer_ro, true, op_contract.Rank.exact(2), I8_ONLY),
        .ws = argSpec(.buffer_ro, true, op_contract.Rank.range(1, 2), F32_ONLY),
        .out_v = argSpec(.buffer_ro, true, op_contract.Rank.exact(3), F32_ONLY),
        .out_i = argSpec(.buffer_ro, true, op_contract.Rank.exact(3), I32_ONLY),
        .top_ids = argSpec(.buffer_wo, true, op_contract.Rank.exact(1), I32_ONLY),
    }),
    .kernels = .init(.{ .metal = &LMH_S17_KERNELS }),
    .dims = checkLmhS17,
};

fn checkLmhS17(f: *const op_contract.Facts(LmhS17Arg), sp: LmhS17Spec) op_contract.Error!op_contract.Need(LmhS17Arg, LmhS17Dims) {
    if (sp.top_k_p1 < 1 or sp.top_k_p1 > 32) return error.InvalidShape;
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
    if (try op_contract.checkedPosDimU32(idf.shape[0]) != m) return error.InvalidShape;

    try checkAligned(xf, 8);
    try checkAligned(wqf, 16);
    try checkAligned(wsf, 4);
    try checkAligned(ovf, 4);
    try checkAligned(oif, 4);
    try checkAligned(idf, 4);

    const sc = softcapBits(sp.softcap);
    const ms_e = try op_contract.checkedMulU64(m, num_tgs);
    const cand_e = try op_contract.checkedMulU64(ms_e, sp.top_k_p1);
    return .{
        .dims = .{
            .m = m, .n_tot = n_tot, .k = k, .vocab = sp.vocab, .num_tgs = num_tgs,
            .top_k_p1 = sp.top_k_p1, .is_row = is_row,
            .out_dt = sp.out_dt, .cap_bits = sc.cap, .inv_cap_bits = sc.inv,
        },
        .elems = .init(.{
            .x_rot = try op_contract.checkedMulU64(m, k),
            .wq = try op_contract.checkedMulU64(n_tot, k),
            .ws = ws_e,
            .out_v = cand_e, .out_i = cand_e,
            .top_ids = m,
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
    try fc.putUint32(FC_TOPK_P1, d.top_k_p1);
    try fc.putUint32(FC_HAS_SOFTCAP, @intFromBool(d.cap_bits != 0));
    return fc;
}

pub fn encodeLmhS17WithPso(enc: *qs.Encoder, pso: qs.Pipeline, sp: LmhS17Spec, x_rot: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, out_v: qs.Tensor, out_i: qs.Tensor, top_ids: qs.Tensor) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS17Arg) = .init(.{
        .x_rot = x_rot.facts(), .wq = wq.facts(), .ws = ws.facts(),
        .out_v = out_v.facts(), .out_i = out_i.facts(), .top_ids = top_ids.facts(),
    });
    const v = try op_contract.validate(&LMH_S17_CONTRACT, .metal, &facts, sp);
    const d = v.dims;
    const bundle = LMH_S17_BUNDLES[0];
    const expected_fc = try lmhS17FnConstants(d);
    try fc_pipeline.bindChecked(enc, v.ticket(), bundle, pso, &expected_fc, 256);
    const p = g.F5bSoftcapParams{ .softcap_bits = d.cap_bits, .inv_softcap_bits = d.inv_cap_bits };
    const grid = [3]u32{ 1, d.m, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    const root = g.LMH_S17_TABLE[0].graph.single;
    try enc.setTensorReadOnly(x_rot, comptime bufSlot(root, "x_rot"));
    try enc.setTensorReadOnly(wq, comptime bufSlot(root, "wq"));
    try enc.setTensorReadOnly(ws, comptime bufSlot(root, "ws"));
    try enc.setTensorReadOnly(out_v, comptime bufSlot(root, "out_v"));
    try enc.setTensorReadOnly(out_i, comptime bufSlot(root, "out_i"));
    try enc.setTensor(top_ids, comptime bufSlot(root, "top_ids"));
    try enc.setValue(g.F5bSoftcapParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = bundle.fn_name_z, .grid = grid, .tg = tg, .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = g.LMH_S17_TABLE[0].smem } };
}

pub fn encodeLmhS17(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, sp: LmhS17Spec, x_rot: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, out_v: qs.Tensor, out_i: qs.Tensor, top_ids: qs.Tensor) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS17Arg) = .init(.{
        .x_rot = x_rot.facts(), .wq = wq.facts(), .ws = ws.facts(),
        .out_v = out_v.facts(), .out_i = out_i.facts(), .top_ids = top_ids.facts(),
    });
    const v = try op_contract.validate(&LMH_S17_CONTRACT, .metal, &facts, sp);
    const d = v.dims;
    const fc = try lmhS17FnConstants(d);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, LMH_S17_BUNDLES[0], &fc);
    return encodeLmhS17WithPso(enc, pso, sp, x_rot, wq, ws, out_v, out_i, top_ids);
}

// =============================================================================
// Comptime ABI slot-parity invariants across all 9 S15 graphs
// =============================================================================
comptime {
    @setEvalBranchQuota(500_000);
    const r0 = g.LMH_S15_TABLE[0].graph.single;
    for (1..g.LMH_S15_TABLE.len) |i| {
        const r = g.LMH_S15_TABLE[i].graph.single;
        if (bufSlot(r, "out_i") != bufSlot(r0, "out_i") or paramsSlot(r) != paramsSlot(r0)) {
            @compileError("S15 nolse ABI mismatch");
        }
    }
}
