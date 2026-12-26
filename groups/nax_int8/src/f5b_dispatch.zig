// SPDX-License-Identifier: Apache-2.0
//! Fail-closed `op_contract` Metal 4.0 runtime dispatchers for Package E F5b (`groups/nax_int8/` LM Head, 23 graphs).
//! Single-owner graph tables from `f5b_graphs.zig` drive `validate()`, `encode*()`, `encode*WithPso()`, and the gate.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const fc_pipeline = @import("fc_pipeline");
const g = @import("f5b_graphs.zig");
const base_dispatch = @import("dispatch.zig");

const op_contract = qs.op_contract;
pub const DispatchError = base_dispatch.DispatchError;
pub const DispatchResult = base_dispatch.DispatchResult;
pub const Route = base_dispatch.Route;
pub const SIMD_WIDTH: u32 = base_dispatch.SIMD_WIDTH;

const MAX_GRID_X: u32 = 65535;
const MAX_GRID_Y: u32 = 65535;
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

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

fn softcapBits(softcap: f32) struct { cap: u32, inv: u32 } {
    if (softcap > 0.0) {
        return .{ .cap = @bitCast(softcap), .inv = @bitCast(@as(f32, 1.0) / softcap) };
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

fn checkMaskFacts(mf: op_contract.ArgFacts, vocab: u32) op_contract.Error!u64 {
    const ml = try op_contract.checkedPosDimU32(mf.shape[0]);
    if (ml < vocab) return error.InvalidShape;
    return ml;
}

// =============================================================================
// 1. STEP 6: Hint8BlockArgmaxCore (2 graphs: f16 x bm1/bm16)
// =============================================================================
pub const LmhS6Spec = struct {
    vocab: u32,
    b_blk: u32 = 256,
    fast_mode: u8 = 0, // 0: nsg8 rpt1, 1: nsg4 rpt2, 2: nsg8 rpt2, 3: nsg4 pair1 (M==1 only)
    has_mask: bool = false,
    out_dt: OutLogitDType = .bfloat16,
    softcap: f32 = 0.0,
};

pub const LmhS6Arg = enum(u8) { x_rot, wq, ws, mask, out_v, out_i };
const LmhS6Dims = struct {
    m: u32,
    n_tot: u32,
    k: u32,
    vocab: u32,
    b_blk: u32,
    nsg: u32,
    num_tgs: u32,
    fast_mode: u8,
    is_row: bool,
    has_mask: bool,
    out_dt: OutLogitDType,
    cap_bits: u32,
    inv_cap_bits: u32,
    table_idx: usize,
};

pub const LMH_S6_BUNDLES = tableBundles(g.LMH_S6_TABLE);
const LMH_S6_KERNELS = tableKernelNames(g.LMH_S6_TABLE);

pub const LMH_S6_CONTRACT: op_contract.OpContract(LmhS6Arg, Route, LmhS6Spec, LmhS6Dims) = .{
    .args = .init(.{
        .x_rot = argSpec(.buffer_ro, true, op_contract.Rank.exact(2), F16_ONLY),
        .wq = argSpec(.buffer_ro, true, op_contract.Rank.exact(2), I8_ONLY),
        .ws = argSpec(.buffer_ro, true, op_contract.Rank.range(1, 2), F32_ONLY),
        .mask = argSpec(.buffer_ro, true, op_contract.Rank.exact(1), U8_ONLY),
        .out_v = argSpec(.buffer_wo, true, op_contract.Rank.exact(2), F32_ONLY),
        .out_i = argSpec(.buffer_wo, true, op_contract.Rank.exact(2), I32_ONLY),
    }),
    .kernels = .init(.{ .metal = &LMH_S6_KERNELS }),
    .dims = checkLmhS6,
};

fn checkLmhS6(f: *const op_contract.Facts(LmhS6Arg), sp: LmhS6Spec) op_contract.Error!op_contract.Need(LmhS6Arg, LmhS6Dims) {
    if (sp.b_blk != 64 and sp.b_blk != 128 and sp.b_blk != 256) return error.InvalidShape;
    if (sp.fast_mode > 3) return error.InvalidShape;
    const xf = f.get(.x_rot).?;
    const wqf = f.get(.wq).?;
    const wsf = f.get(.ws).?;
    const mkf = f.get(.mask).?;
    const ovf = f.get(.out_v).?;
    const oif = f.get(.out_i).?;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n_tot = try op_contract.checkedPosDimU32(wqf.shape[0]);
    if (m > 16 or k < sp.b_blk or k > 65536 or (k % sp.b_blk) != 0) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(wqf.shape[1]) != k) return error.InvalidShape;
    if (sp.vocab < 1 or sp.vocab > n_tot) return error.InvalidShape;

    const is_row = (wsf.ndim == 1);
    const ws_elems: u64 = if (is_row) blk: {
        if (try op_contract.checkedPosDimU32(wsf.shape[0]) != n_tot) return error.InvalidShape;
        break :blk n_tot;
    } else blk: {
        if (try op_contract.checkedPosDimU32(wsf.shape[0]) != k / sp.b_blk or
            try op_contract.checkedPosDimU32(wsf.shape[1]) != n_tot) return error.InvalidShape;
        break :blk try op_contract.checkedMulU64(k / sp.b_blk, n_tot);
    };
    const eff_fast: u8 = if (m == 1) sp.fast_mode else 0;
    const nsg: u32 = if (eff_fast == 1 or eff_fast == 3) 4 else 8;
    const rpt: u32 = if (eff_fast == 1 or eff_fast == 2) 2 else 1;
    const lpr = sp.b_blk / 16;
    const bn = nsg * (32 / lpr) * rpt;
    const num_tgs = ceilDiv(sp.vocab, bn);
    if (num_tgs > MAX_GRID_X) return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(ovf.shape[0]) != m or try op_contract.checkedPosDimU32(ovf.shape[1]) != num_tgs) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(oif.shape[0]) != m or try op_contract.checkedPosDimU32(oif.shape[1]) != num_tgs) return error.InvalidShape;
    const mk_elems: u64 = if (sp.has_mask) try checkMaskFacts(mkf, sp.vocab) else try op_contract.checkedPosDimU32(mkf.shape[0]);

    try checkAligned(xf, 8);
    try checkAligned(wqf, 16);
    try checkAligned(wsf, 4);
    try checkAligned(ovf, 4);
    try checkAligned(oif, 4);

    const sc = softcapBits(sp.softcap);
    const out_elems = try op_contract.checkedMulU64(m, num_tgs);
    return .{
        .dims = .{
            .m = m, .n_tot = n_tot, .k = k, .vocab = sp.vocab, .b_blk = sp.b_blk,
            .nsg = nsg, .num_tgs = num_tgs, .fast_mode = eff_fast, .is_row = is_row,
            .has_mask = sp.has_mask, .out_dt = sp.out_dt, .cap_bits = sc.cap, .inv_cap_bits = sc.inv,
            .table_idx = if (m == 1) 0 else 1,
        },
        .elems = .init(.{
            .x_rot = try op_contract.checkedMulU64(m, k),
            .wq = try op_contract.checkedMulU64(n_tot, k),
            .ws = ws_elems,
            .mask = mk_elems,
            .out_v = out_elems,
            .out_i = out_elems,
        }),
    };
}

// Shared Metal 4.0 function-constant indices matching `nax_int8_f5a_common.qkh.hpp` (205..216)
// and `nax_int8_f5b_common.qkh.hpp` (217..225).
const FC_N: u16 = 205;
const FC_K: u16 = 206;
const FC_M: u16 = 207;
const FC_BBLK: u16 = 208;
const FC_ROW: u16 = 209;
const FC_FAST: u16 = 211;
const FC_SUM64: u16 = 216;
const FC_VOCAB: u16 = 217;
const FC_NUM_TGS: u16 = 218;
const FC_SHARDS: u16 = 219;
const FC_HAS_MASK: u16 = 220;
const FC_OUT_DT: u16 = 221;
const FC_TOPK: u16 = 222;
const FC_TOPK_P1: u16 = 223;
const FC_TOPK1: u16 = 224;
const FC_RERANK_K: u16 = 225;

fn lmhS6FnConstants(d: LmhS6Dims) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putUint32(FC_N, d.n_tot);
    try fc.putUint32(FC_K, d.k);
    if (d.m > 1) {
        try fc.putUint32(FC_M, d.m);
        try fc.putUint32(FC_NUM_TGS, d.num_tgs);
    }
    try fc.putUint32(FC_BBLK, d.b_blk);
    try fc.putUint32(FC_ROW, @intFromBool(d.is_row));
    try fc.putUint32(FC_FAST, d.fast_mode);
    try fc.putUint32(FC_VOCAB, d.vocab);
    try fc.putUint32(FC_HAS_MASK, @intFromBool(d.has_mask));
    try fc.putUint32(FC_OUT_DT, @intFromEnum(d.out_dt));
    return fc;
}

pub fn encodeLmhS6WithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    sp: LmhS6Spec,
    x_rot: qs.Tensor,
    wq: qs.Tensor,
    ws: qs.Tensor,
    mask: qs.Tensor,
    out_v: qs.Tensor,
    out_i: qs.Tensor,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS6Arg) = .init(.{
        .x_rot = x_rot.facts(), .wq = wq.facts(), .ws = ws.facts(),
        .mask = mask.facts(), .out_v = out_v.facts(), .out_i = out_i.facts(),
    });
    const v = try op_contract.validate(&LMH_S6_CONTRACT, .metal, &facts, sp);
    const d = v.dims;
    const bundle = LMH_S6_BUNDLES[d.table_idx];
    const tg_x = d.nsg * 32;
    const expected_fc = try lmhS6FnConstants(d);
    try fc_pipeline.bindChecked(enc, v.ticket(), bundle, pso, &expected_fc, tg_x);

    const p = g.F5bSoftcapParams{ .softcap_bits = d.cap_bits, .inv_softcap_bits = d.inv_cap_bits };
    const root = g.LMH_S6_TABLE[0].graph.single;
    const grid = [3]u32{ d.num_tgs, 1, 1 };
    const tg = [3]u32{ tg_x, 1, 1 };
    try enc.setTensorReadOnly(x_rot, comptime bufSlot(root, "x_rot"));
    try enc.setTensorReadOnly(wq, comptime bufSlot(root, "wq"));
    try enc.setTensorReadOnly(ws, comptime bufSlot(root, "ws"));
    try enc.setTensorReadOnly(mask, comptime bufSlot(root, "mask"));
    try enc.setTensor(out_v, comptime bufSlot(root, "out_v"));
    try enc.setTensor(out_i, comptime bufSlot(root, "out_i"));
    try enc.setValue(g.F5bSoftcapParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = bundle.fn_name_z,
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = g.LMH_S6_TABLE[d.table_idx].smem },
    };
}

pub fn encodeLmhS6(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    sp: LmhS6Spec,
    x_rot: qs.Tensor,
    wq: qs.Tensor,
    ws: qs.Tensor,
    mask: qs.Tensor,
    out_v: qs.Tensor,
    out_i: qs.Tensor,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS6Arg) = .init(.{
        .x_rot = x_rot.facts(), .wq = wq.facts(), .ws = ws.facts(),
        .mask = mask.facts(), .out_v = out_v.facts(), .out_i = out_i.facts(),
    });
    const v = try op_contract.validate(&LMH_S6_CONTRACT, .metal, &facts, sp);
    const d = v.dims;
    const fc = try lmhS6FnConstants(d);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, LMH_S6_BUNDLES[d.table_idx], &fc);
    return encodeLmhS6WithPso(enc, pso, sp, x_rot, wq, ws, mask, out_v, out_i);
}

// =============================================================================
// 2. STEP 7: Hint8BlockArgmaxReduceCore (1 graph)
// =============================================================================
pub const LmhS7Spec = struct { vocab: u32, shards: u32 };
pub const LmhS7Arg = enum(u8) { out_v, out_i, pmass };
const LmhS7Dims = struct { m: u32, num_tgs: u32, vocab: u32, shards: u32 };

pub const LMH_S7_BUNDLE = makeBundle("nax_int8_f5b_s7_argmax_reduce");
const LMH_S7_KERNELS = [_][:0]const u8{LMH_S7_BUNDLE.fn_name_z};

pub const LMH_S7_CONTRACT: op_contract.OpContract(LmhS7Arg, Route, LmhS7Spec, LmhS7Dims) = .{
    .args = .init(.{
        .out_v = argSpec(.buffer_ro, true, op_contract.Rank.exact(2), F32_ONLY),
        .out_i = argSpec(.buffer_ro, true, op_contract.Rank.exact(2), I32_ONLY),
        .pmass = argSpec(.buffer_wo, true, op_contract.Rank.exact(3), F32_ONLY),
    }),
    .kernels = .init(.{ .metal = &LMH_S7_KERNELS }),
    .dims = checkLmhS7,
};

fn checkLmhS7(f: *const op_contract.Facts(LmhS7Arg), sp: LmhS7Spec) op_contract.Error!op_contract.Need(LmhS7Arg, LmhS7Dims) {
    if (sp.vocab < 1 or sp.shards < 1 or sp.shards > 4096) return error.InvalidShape;
    const ovf = f.get(.out_v).?;
    const oif = f.get(.out_i).?;
    const pmf = f.get(.pmass).?;
    const m = try op_contract.checkedPosDimU32(ovf.shape[0]);
    const num_tgs = try op_contract.checkedPosDimU32(ovf.shape[1]);
    if (m > MAX_GRID_Y) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(oif.shape[0]) != m or try op_contract.checkedPosDimU32(oif.shape[1]) != num_tgs) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(pmf.shape[0]) != m or try op_contract.checkedPosDimU32(pmf.shape[1]) != sp.shards or try op_contract.checkedPosDimU32(pmf.shape[2]) != 4) return error.InvalidShape;
    try checkAligned(ovf, 4);
    try checkAligned(oif, 4);
    try checkAligned(pmf, 4);
    const in_e = try op_contract.checkedMulU64(m, num_tgs);
    return .{
        .dims = .{ .m = m, .num_tgs = num_tgs, .vocab = sp.vocab, .shards = sp.shards },
        .elems = .init(.{ .out_v = in_e, .out_i = in_e, .pmass = try op_contract.checkedMulU64(try op_contract.checkedMulU64(m, sp.shards), 4) }),
    };
}

fn lmhS7FnConstants(d: LmhS7Dims) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putUint32(217, d.vocab);
    try fc.putUint32(218, d.num_tgs);
    try fc.putUint32(219, d.shards);
    return fc;
}

pub fn encodeLmhS7WithPso(enc: *qs.Encoder, pso: qs.Pipeline, sp: LmhS7Spec, out_v: qs.Tensor, out_i: qs.Tensor, pmass: qs.Tensor) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS7Arg) = .init(.{ .out_v = out_v.facts(), .out_i = out_i.facts(), .pmass = pmass.facts() });
    const v = try op_contract.validate(&LMH_S7_CONTRACT, .metal, &facts, sp);
    const d = v.dims;
    const expected_fc = try lmhS7FnConstants(d);
    try fc_pipeline.bindChecked(enc, v.ticket(), LMH_S7_BUNDLE, pso, &expected_fc, 256);
    const root = g.graph_f5b_s7_argmax_reduce.single;
    const grid = [3]u32{ d.shards, d.m, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    try enc.setTensorReadOnly(out_v, comptime bufSlot(root, "out_v"));
    try enc.setTensorReadOnly(out_i, comptime bufSlot(root, "out_i"));
    try enc.setTensor(pmass, comptime bufSlot(root, "pmass"));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = LMH_S7_BUNDLE.fn_name_z, .grid = grid, .tg = tg, .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = 64 } };
}

pub fn encodeLmhS7(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, sp: LmhS7Spec, out_v: qs.Tensor, out_i: qs.Tensor, pmass: qs.Tensor) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS7Arg) = .init(.{ .out_v = out_v.facts(), .out_i = out_i.facts(), .pmass = pmass.facts() });
    const v = try op_contract.validate(&LMH_S7_CONTRACT, .metal, &facts, sp);
    const fc = try lmhS7FnConstants(v.dims);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, LMH_S7_BUNDLE, &fc);
    return encodeLmhS7WithPso(enc, pso, sp, out_v, out_i, pmass);
}

// =============================================================================
// 3. STEP 9: Hint8ToQ4G64Core (1 graph)
// =============================================================================
pub const LmhS9Arg = enum(u8) { wq, ws, wq_q4, ws_q4 };
const LmhS9Dims = struct { n: u32, k: u32, grid_x: u32 };

pub const LMH_S9_BUNDLE = makeBundle("nax_int8_f5b_s9_hint8_to_q4");
const LMH_S9_KERNELS = [_][:0]const u8{LMH_S9_BUNDLE.fn_name_z};

pub const LMH_S9_CONTRACT: op_contract.OpContract(LmhS9Arg, Route, void, LmhS9Dims) = .{
    .args = .init(.{
        .wq = argSpec(.buffer_ro, true, op_contract.Rank.exact(2), I8_ONLY),
        .ws = argSpec(.buffer_ro, true, op_contract.Rank.exact(2), F32_ONLY),
        .wq_q4 = argSpec(.buffer_wo, true, op_contract.Rank.exact(2), U8_ONLY),
        .ws_q4 = argSpec(.buffer_wo, true, op_contract.Rank.exact(2), F16_ONLY),
    }),
    .kernels = .init(.{ .metal = &LMH_S9_KERNELS }),
    .dims = checkLmhS9,
};

fn checkLmhS9(f: *const op_contract.Facts(LmhS9Arg), _: void) op_contract.Error!op_contract.Need(LmhS9Arg, LmhS9Dims) {
    const wqf = f.get(.wq).?;
    const wsf = f.get(.ws).?;
    const q4f = f.get(.wq_q4).?;
    const s4f = f.get(.ws_q4).?;
    const n = try op_contract.checkedPosDimU32(wqf.shape[0]);
    const k = try op_contract.checkedPosDimU32(wqf.shape[1]);
    if (k < 256 or (k % 256) != 0) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(wsf.shape[0]) != k / 256 or try op_contract.checkedPosDimU32(wsf.shape[1]) != n) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(q4f.shape[0]) != n or try op_contract.checkedPosDimU32(q4f.shape[1]) != k / 2) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(s4f.shape[0]) != n or try op_contract.checkedPosDimU32(s4f.shape[1]) != k / 64) return error.InvalidShape;
    try checkAligned(wqf, 16);
    try checkAligned(wsf, 4);
    try checkAligned(q4f, 16);
    try checkAligned(s4f, 2);
    const total_g = try op_contract.checkedMulU64(n, k / 64);
    const gx = (total_g + 255) / 256;
    if (gx > std.math.maxInt(u32)) return error.InvalidShape;
    return .{
        .dims = .{ .n = n, .k = k, .grid_x = @intCast(gx) },
        .elems = .init(.{
            .wq = try op_contract.checkedMulU64(n, k),
            .ws = try op_contract.checkedMulU64(k / 256, n),
            .wq_q4 = try op_contract.checkedMulU64(n, k / 2),
            .ws_q4 = total_g,
        }),
    };
}

fn lmhS9FnConstants(d: LmhS9Dims) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putUint32(FC_N, d.n);
    try fc.putUint32(FC_K, d.k);
    return fc;
}

pub fn encodeLmhS9WithPso(enc: *qs.Encoder, pso: qs.Pipeline, wq: qs.Tensor, ws: qs.Tensor, wq_q4: qs.Tensor, ws_q4: qs.Tensor) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS9Arg) = .init(.{ .wq = wq.facts(), .ws = ws.facts(), .wq_q4 = wq_q4.facts(), .ws_q4 = ws_q4.facts() });
    const v = try op_contract.validate(&LMH_S9_CONTRACT, .metal, &facts, {});
    const d = v.dims;
    const expected_fc = try lmhS9FnConstants(d);
    try fc_pipeline.bindChecked(enc, v.ticket(), LMH_S9_BUNDLE, pso, &expected_fc, 256);
    const root = g.graph_f5b_s9_hint8_to_q4.single;
    const grid = [3]u32{ d.grid_x, 1, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    try enc.setTensorReadOnly(wq, comptime bufSlot(root, "wq"));
    try enc.setTensorReadOnly(ws, comptime bufSlot(root, "ws"));
    try enc.setTensor(wq_q4, comptime bufSlot(root, "wq_q4"));
    try enc.setTensor(ws_q4, comptime bufSlot(root, "ws_q4"));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = LMH_S9_BUNDLE.fn_name_z, .grid = grid, .tg = tg, .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = 0 } };
}

pub fn encodeLmhS9(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, wq: qs.Tensor, ws: qs.Tensor, wq_q4: qs.Tensor, ws_q4: qs.Tensor) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS9Arg) = .init(.{ .wq = wq.facts(), .ws = ws.facts(), .wq_q4 = wq_q4.facts(), .ws_q4 = ws_q4.facts() });
    const v = try op_contract.validate(&LMH_S9_CONTRACT, .metal, &facts, {});
    const fc = try lmhS9FnConstants(v.dims);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, LMH_S9_BUNDLE, &fc);
    return encodeLmhS9WithPso(enc, pso, wq, ws, wq_q4, ws_q4);
}

// =============================================================================
// 4. STEP 10: Q4G64BlockArgmaxCore (2 graphs: f16 x bm1/bm16)
// =============================================================================
pub const LmhS10Spec = struct {
    vocab: u32,
    has_mask: bool = false,
    out_dt: OutLogitDType = .bfloat16,
    softcap: f32 = 0.0,
};
pub const LmhS10Arg = enum(u8) { x_rot, wq_q4, ws_q4, mask, out_v, out_i };
const LmhS10Dims = struct {
    m: u32, k: u32, vocab: u32, num_tgs: u32, has_mask: bool,
    out_dt: OutLogitDType, cap_bits: u32, inv_cap_bits: u32, table_idx: usize,
};

pub const LMH_S10_BUNDLES = tableBundles(g.LMH_S10_TABLE);
const LMH_S10_KERNELS = tableKernelNames(g.LMH_S10_TABLE);

pub const LMH_S10_CONTRACT: op_contract.OpContract(LmhS10Arg, Route, LmhS10Spec, LmhS10Dims) = .{
    .args = .init(.{
        .x_rot = argSpec(.buffer_ro, true, op_contract.Rank.exact(2), F16_ONLY),
        .wq_q4 = argSpec(.buffer_ro, true, op_contract.Rank.exact(2), U8_ONLY),
        .ws_q4 = argSpec(.buffer_ro, true, op_contract.Rank.exact(2), F16_ONLY),
        .mask = argSpec(.buffer_ro, true, op_contract.Rank.exact(1), U8_ONLY),
        .out_v = argSpec(.buffer_wo, true, op_contract.Rank.exact(2), F32_ONLY),
        .out_i = argSpec(.buffer_wo, true, op_contract.Rank.exact(2), I32_ONLY),
    }),
    .kernels = .init(.{ .metal = &LMH_S10_KERNELS }),
    .dims = checkLmhS10,
};

fn checkLmhS10(f: *const op_contract.Facts(LmhS10Arg), sp: LmhS10Spec) op_contract.Error!op_contract.Need(LmhS10Arg, LmhS10Dims) {
    const xf = f.get(.x_rot).?;
    const qf = f.get(.wq_q4).?;
    const sf = f.get(.ws_q4).?;
    const mkf = f.get(.mask).?;
    const ovf = f.get(.out_v).?;
    const oif = f.get(.out_i).?;
    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n_tot = try op_contract.checkedPosDimU32(qf.shape[0]);
    if (m > 16 or k < 256 or (k % 256) != 0) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(qf.shape[1]) != k / 2) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(sf.shape[0]) != n_tot or try op_contract.checkedPosDimU32(sf.shape[1]) != k / 64) return error.InvalidShape;
    if (sp.vocab < 1 or sp.vocab > n_tot) return error.InvalidShape;
    const num_tgs = ceilDiv(sp.vocab, 32);
    if (num_tgs > MAX_GRID_X) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(ovf.shape[0]) != m or try op_contract.checkedPosDimU32(ovf.shape[1]) != num_tgs) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(oif.shape[0]) != m or try op_contract.checkedPosDimU32(oif.shape[1]) != num_tgs) return error.InvalidShape;
    const mk_elems: u64 = if (sp.has_mask) try checkMaskFacts(mkf, sp.vocab) else try op_contract.checkedPosDimU32(mkf.shape[0]);
    try checkAligned(xf, 8);
    try checkAligned(qf, 16);
    try checkAligned(sf, 2);
    try checkAligned(ovf, 4);
    try checkAligned(oif, 4);
    const sc = softcapBits(sp.softcap);
    const oe = try op_contract.checkedMulU64(m, num_tgs);
    return .{
        .dims = .{ .m = m, .k = k, .vocab = sp.vocab, .num_tgs = num_tgs, .has_mask = sp.has_mask, .out_dt = sp.out_dt, .cap_bits = sc.cap, .inv_cap_bits = sc.inv, .table_idx = if (m == 1) 0 else 1 },
        .elems = .init(.{
            .x_rot = try op_contract.checkedMulU64(m, k),
            .wq_q4 = try op_contract.checkedMulU64(n_tot, k / 2),
            .ws_q4 = try op_contract.checkedMulU64(n_tot, k / 64),
            .mask = mk_elems, .out_v = oe, .out_i = oe,
        }),
    };
}

fn lmhS10FnConstants(d: LmhS10Dims) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putUint32(FC_K, d.k);
    if (d.m > 1) {
        try fc.putUint32(FC_M, d.m);
        try fc.putUint32(FC_NUM_TGS, d.num_tgs);
    }
    try fc.putUint32(FC_VOCAB, d.vocab);
    try fc.putUint32(FC_HAS_MASK, @intFromBool(d.has_mask));
    try fc.putUint32(FC_OUT_DT, @intFromEnum(d.out_dt));
    return fc;
}

pub fn encodeLmhS10WithPso(enc: *qs.Encoder, pso: qs.Pipeline, sp: LmhS10Spec, x_rot: qs.Tensor, wq_q4: qs.Tensor, ws_q4: qs.Tensor, mask: qs.Tensor, out_v: qs.Tensor, out_i: qs.Tensor) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS10Arg) = .init(.{ .x_rot = x_rot.facts(), .wq_q4 = wq_q4.facts(), .ws_q4 = ws_q4.facts(), .mask = mask.facts(), .out_v = out_v.facts(), .out_i = out_i.facts() });
    const v = try op_contract.validate(&LMH_S10_CONTRACT, .metal, &facts, sp);
    const d = v.dims;
    const bundle = LMH_S10_BUNDLES[d.table_idx];
    const expected_fc = try lmhS10FnConstants(d);
    try fc_pipeline.bindChecked(enc, v.ticket(), bundle, pso, &expected_fc, 256);
    const p = g.F5bSoftcapParams{ .softcap_bits = d.cap_bits, .inv_softcap_bits = d.inv_cap_bits };
    const root = g.LMH_S10_TABLE[0].graph.single;
    const grid = [3]u32{ d.num_tgs, 1, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    try enc.setTensorReadOnly(x_rot, comptime bufSlot(root, "x_rot"));
    try enc.setTensorReadOnly(wq_q4, comptime bufSlot(root, "wq_q4"));
    try enc.setTensorReadOnly(ws_q4, comptime bufSlot(root, "ws_q4"));
    try enc.setTensorReadOnly(mask, comptime bufSlot(root, "mask"));
    try enc.setTensor(out_v, comptime bufSlot(root, "out_v"));
    try enc.setTensor(out_i, comptime bufSlot(root, "out_i"));
    try enc.setValue(g.F5bSoftcapParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = bundle.fn_name_z, .grid = grid, .tg = tg, .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = g.LMH_S10_TABLE[d.table_idx].smem } };
}

pub fn encodeLmhS10(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, sp: LmhS10Spec, x_rot: qs.Tensor, wq_q4: qs.Tensor, ws_q4: qs.Tensor, mask: qs.Tensor, out_v: qs.Tensor, out_i: qs.Tensor) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS10Arg) = .init(.{ .x_rot = x_rot.facts(), .wq_q4 = wq_q4.facts(), .ws_q4 = ws_q4.facts(), .mask = mask.facts(), .out_v = out_v.facts(), .out_i = out_i.facts() });
    const v = try op_contract.validate(&LMH_S10_CONTRACT, .metal, &facts, sp);
    const d = v.dims;
    const fc = try lmhS10FnConstants(d);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, LMH_S10_BUNDLES[d.table_idx], &fc);
    return encodeLmhS10WithPso(enc, pso, sp, x_rot, wq_q4, ws_q4, mask, out_v, out_i);
}

// =============================================================================
// 5. STEP 12: Q4G64TopKPass1Core (2 graphs: f16 x bm1/bm16) & STEP 13: Q4G64TopKPass2Core (1 graph)
// =============================================================================
pub const LmhS12Spec = struct {
    vocab: u32,
    top_k: u32,
    has_mask: bool = false,
    out_dt: OutLogitDType = .bfloat16,
    softcap: f32 = 0.0,
};
pub const LmhS12Arg = enum(u8) { x_rot, wq_q4, ws_q4, mask, out_v, out_i, out_max, out_sum };
const LmhS12Dims = struct {
    m: u32, k: u32, vocab: u32, num_tgs: u32, top_k: u32, has_mask: bool,
    out_dt: OutLogitDType, cap_bits: u32, inv_cap_bits: u32, table_idx: usize,
};

pub const LMH_S12_BUNDLES = tableBundles(g.LMH_S12_TABLE);
const LMH_S12_KERNELS = tableKernelNames(g.LMH_S12_TABLE);

pub const LMH_S12_CONTRACT: op_contract.OpContract(LmhS12Arg, Route, LmhS12Spec, LmhS12Dims) = .{
    .args = .init(.{
        .x_rot = argSpec(.buffer_ro, true, op_contract.Rank.exact(2), F16_ONLY),
        .wq_q4 = argSpec(.buffer_ro, true, op_contract.Rank.exact(2), U8_ONLY),
        .ws_q4 = argSpec(.buffer_ro, true, op_contract.Rank.exact(2), F16_ONLY),
        .mask = argSpec(.buffer_ro, true, op_contract.Rank.exact(1), U8_ONLY),
        .out_v = argSpec(.buffer_wo, true, op_contract.Rank.exact(3), F32_ONLY),
        .out_i = argSpec(.buffer_wo, true, op_contract.Rank.exact(3), I32_ONLY),
        .out_max = argSpec(.buffer_wo, true, op_contract.Rank.exact(2), F32_ONLY),
        .out_sum = argSpec(.buffer_wo, true, op_contract.Rank.exact(2), F32_ONLY),
    }),
    .kernels = .init(.{ .metal = &LMH_S12_KERNELS }),
    .dims = checkLmhS12,
};

fn checkLmhS12(f: *const op_contract.Facts(LmhS12Arg), sp: LmhS12Spec) op_contract.Error!op_contract.Need(LmhS12Arg, LmhS12Dims) {
    const xf = f.get(.x_rot).?;
    const qf = f.get(.wq_q4).?;
    const sf = f.get(.ws_q4).?;
    const mkf = f.get(.mask).?;
    const ovf = f.get(.out_v).?;
    const oif = f.get(.out_i).?;
    const omf = f.get(.out_max).?;
    const osf = f.get(.out_sum).?;
    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n_tot = try op_contract.checkedPosDimU32(qf.shape[0]);
    if (m > 16 or k < 256 or (k % 256) != 0) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(qf.shape[1]) != k / 2) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(sf.shape[0]) != n_tot or try op_contract.checkedPosDimU32(sf.shape[1]) != k / 64) return error.InvalidShape;
    if (sp.vocab < 1 or sp.vocab > n_tot or sp.top_k < 1 or sp.top_k > 8 or sp.top_k > sp.vocab) return error.InvalidShape;
    const num_tgs = ceilDiv(sp.vocab, 32);
    if (num_tgs > MAX_GRID_X) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(ovf.shape[0]) != m or try op_contract.checkedPosDimU32(ovf.shape[1]) != num_tgs or try op_contract.checkedPosDimU32(ovf.shape[2]) != sp.top_k) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(oif.shape[0]) != m or try op_contract.checkedPosDimU32(oif.shape[1]) != num_tgs or try op_contract.checkedPosDimU32(oif.shape[2]) != sp.top_k) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(omf.shape[0]) != m or try op_contract.checkedPosDimU32(omf.shape[1]) != num_tgs) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(osf.shape[0]) != m or try op_contract.checkedPosDimU32(osf.shape[1]) != num_tgs) return error.InvalidShape;
    const mk_elems: u64 = if (sp.has_mask) try checkMaskFacts(mkf, sp.vocab) else try op_contract.checkedPosDimU32(mkf.shape[0]);
    try checkAligned(xf, 8);
    try checkAligned(qf, 16);
    try checkAligned(sf, 2);
    try checkAligned(ovf, 4);
    try checkAligned(oif, 4);
    try checkAligned(omf, 4);
    try checkAligned(osf, 4);
    const sc = softcapBits(sp.softcap);
    const ms_e = try op_contract.checkedMulU64(m, num_tgs);
    const k_e = try op_contract.checkedMulU64(ms_e, sp.top_k);
    return .{
        .dims = .{ .m = m, .k = k, .vocab = sp.vocab, .num_tgs = num_tgs, .top_k = sp.top_k, .has_mask = sp.has_mask, .out_dt = sp.out_dt, .cap_bits = sc.cap, .inv_cap_bits = sc.inv, .table_idx = if (m == 1) 0 else 1 },
        .elems = .init(.{
            .x_rot = try op_contract.checkedMulU64(m, k),
            .wq_q4 = try op_contract.checkedMulU64(n_tot, k / 2),
            .ws_q4 = try op_contract.checkedMulU64(n_tot, k / 64),
            .mask = mk_elems, .out_v = k_e, .out_i = k_e, .out_max = ms_e, .out_sum = ms_e,
        }),
    };
}

fn lmhS12FnConstants(d: LmhS12Dims) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putUint32(FC_K, d.k);
    if (d.m > 1) try fc.putUint32(FC_M, d.m);
    try fc.putUint32(FC_VOCAB, d.vocab);
    try fc.putUint32(FC_NUM_TGS, d.num_tgs);
    try fc.putUint32(FC_HAS_MASK, @intFromBool(d.has_mask));
    try fc.putUint32(FC_OUT_DT, @intFromEnum(d.out_dt));
    try fc.putUint32(FC_TOPK, d.top_k);
    return fc;
}

pub fn encodeLmhS12WithPso(enc: *qs.Encoder, pso: qs.Pipeline, sp: LmhS12Spec, x_rot: qs.Tensor, wq_q4: qs.Tensor, ws_q4: qs.Tensor, mask: qs.Tensor, out_v: qs.Tensor, out_i: qs.Tensor, out_max: qs.Tensor, out_sum: qs.Tensor) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS12Arg) = .init(.{ .x_rot = x_rot.facts(), .wq_q4 = wq_q4.facts(), .ws_q4 = ws_q4.facts(), .mask = mask.facts(), .out_v = out_v.facts(), .out_i = out_i.facts(), .out_max = out_max.facts(), .out_sum = out_sum.facts() });
    const v = try op_contract.validate(&LMH_S12_CONTRACT, .metal, &facts, sp);
    const d = v.dims;
    const bundle = LMH_S12_BUNDLES[d.table_idx];
    const expected_fc = try lmhS12FnConstants(d);
    try fc_pipeline.bindChecked(enc, v.ticket(), bundle, pso, &expected_fc, 256);
    const p = g.F5bSoftcapParams{ .softcap_bits = d.cap_bits, .inv_softcap_bits = d.inv_cap_bits };
    const root = g.LMH_S12_TABLE[0].graph.single;
    const grid = [3]u32{ d.num_tgs, 1, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    try enc.setTensorReadOnly(x_rot, comptime bufSlot(root, "x_rot"));
    try enc.setTensorReadOnly(wq_q4, comptime bufSlot(root, "wq_q4"));
    try enc.setTensorReadOnly(ws_q4, comptime bufSlot(root, "ws_q4"));
    try enc.setTensorReadOnly(mask, comptime bufSlot(root, "mask"));
    try enc.setTensor(out_v, comptime bufSlot(root, "out_v"));
    try enc.setTensor(out_i, comptime bufSlot(root, "out_i"));
    try enc.setTensor(out_max, comptime bufSlot(root, "out_max"));
    try enc.setTensor(out_sum, comptime bufSlot(root, "out_sum"));
    try enc.setValue(g.F5bSoftcapParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = bundle.fn_name_z, .grid = grid, .tg = tg, .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = g.LMH_S12_TABLE[d.table_idx].smem } };
}

pub fn encodeLmhS12(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, sp: LmhS12Spec, x_rot: qs.Tensor, wq_q4: qs.Tensor, ws_q4: qs.Tensor, mask: qs.Tensor, out_v: qs.Tensor, out_i: qs.Tensor, out_max: qs.Tensor, out_sum: qs.Tensor) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS12Arg) = .init(.{ .x_rot = x_rot.facts(), .wq_q4 = wq_q4.facts(), .ws_q4 = ws_q4.facts(), .mask = mask.facts(), .out_v = out_v.facts(), .out_i = out_i.facts(), .out_max = out_max.facts(), .out_sum = out_sum.facts() });
    const v = try op_contract.validate(&LMH_S12_CONTRACT, .metal, &facts, sp);
    const d = v.dims;
    const fc = try lmhS12FnConstants(d);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, LMH_S12_BUNDLES[d.table_idx], &fc);
    return encodeLmhS12WithPso(enc, pso, sp, x_rot, wq_q4, ws_q4, mask, out_v, out_i, out_max, out_sum);
}

pub const LmhS13Spec = struct { vocab: u32, top_k: u32 };
pub const LmhS13Arg = enum(u8) { out_v, out_i, out_max, out_sum, top_ids, top_lps };
const LmhS13Dims = struct { m: u32, num_tgs: u32, vocab: u32, top_k: u32 };

pub const LMH_S13_BUNDLE = makeBundle("nax_int8_f5b_s13_q4_topk_p2");
const LMH_S13_KERNELS = [_][:0]const u8{LMH_S13_BUNDLE.fn_name_z};

pub const LMH_S13_CONTRACT: op_contract.OpContract(LmhS13Arg, Route, LmhS13Spec, LmhS13Dims) = .{
    .args = .init(.{
        .out_v = argSpec(.buffer_ro, true, op_contract.Rank.exact(3), F32_ONLY),
        .out_i = argSpec(.buffer_ro, true, op_contract.Rank.exact(3), I32_ONLY),
        .out_max = argSpec(.buffer_ro, true, op_contract.Rank.exact(2), F32_ONLY),
        .out_sum = argSpec(.buffer_ro, true, op_contract.Rank.exact(2), F32_ONLY),
        .top_ids = argSpec(.buffer_wo, true, op_contract.Rank.exact(2), I32_ONLY),
        .top_lps = argSpec(.buffer_wo, true, op_contract.Rank.exact(2), F32_ONLY),
    }),
    .kernels = .init(.{ .metal = &LMH_S13_KERNELS }),
    .dims = checkLmhS13,
};

fn checkLmhS13(f: *const op_contract.Facts(LmhS13Arg), sp: LmhS13Spec) op_contract.Error!op_contract.Need(LmhS13Arg, LmhS13Dims) {
    if (sp.vocab < 1 or sp.top_k < 1 or sp.top_k > 8 or sp.top_k > sp.vocab) return error.InvalidShape;
    const ovf = f.get(.out_v).?;
    const oif = f.get(.out_i).?;
    const omf = f.get(.out_max).?;
    const osf = f.get(.out_sum).?;
    const idf = f.get(.top_ids).?;
    const lpf = f.get(.top_lps).?;
    const m = try op_contract.checkedPosDimU32(ovf.shape[0]);
    const num_tgs = try op_contract.checkedPosDimU32(ovf.shape[1]);
    if (m > MAX_GRID_Y or try op_contract.checkedPosDimU32(ovf.shape[2]) != sp.top_k) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(oif.shape[0]) != m or try op_contract.checkedPosDimU32(oif.shape[1]) != num_tgs or try op_contract.checkedPosDimU32(oif.shape[2]) != sp.top_k) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(omf.shape[0]) != m or try op_contract.checkedPosDimU32(omf.shape[1]) != num_tgs) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(osf.shape[0]) != m or try op_contract.checkedPosDimU32(osf.shape[1]) != num_tgs) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(idf.shape[0]) != m or try op_contract.checkedPosDimU32(idf.shape[1]) != sp.top_k) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(lpf.shape[0]) != m or try op_contract.checkedPosDimU32(lpf.shape[1]) != sp.top_k) return error.InvalidShape;
    try checkAligned(ovf, 4);
    try checkAligned(oif, 4);
    try checkAligned(omf, 4);
    try checkAligned(osf, 4);
    try checkAligned(idf, 4);
    try checkAligned(lpf, 4);
    const ms_e = try op_contract.checkedMulU64(m, num_tgs);
    const k_e = try op_contract.checkedMulU64(ms_e, sp.top_k);
    const o_e = try op_contract.checkedMulU64(m, sp.top_k);
    return .{
        .dims = .{ .m = m, .num_tgs = num_tgs, .vocab = sp.vocab, .top_k = sp.top_k },
        .elems = .init(.{ .out_v = k_e, .out_i = k_e, .out_max = ms_e, .out_sum = ms_e, .top_ids = o_e, .top_lps = o_e }),
    };
}

fn lmhS13FnConstants(d: LmhS13Dims) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putUint32(217, d.vocab);
    try fc.putUint32(218, d.num_tgs);
    try fc.putUint32(222, d.top_k);
    return fc;
}

pub fn encodeLmhS13WithPso(enc: *qs.Encoder, pso: qs.Pipeline, sp: LmhS13Spec, out_v: qs.Tensor, out_i: qs.Tensor, out_max: qs.Tensor, out_sum: qs.Tensor, top_ids: qs.Tensor, top_lps: qs.Tensor) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS13Arg) = .init(.{ .out_v = out_v.facts(), .out_i = out_i.facts(), .out_max = out_max.facts(), .out_sum = out_sum.facts(), .top_ids = top_ids.facts(), .top_lps = top_lps.facts() });
    const v = try op_contract.validate(&LMH_S13_CONTRACT, .metal, &facts, sp);
    const d = v.dims;
    const expected_fc = try lmhS13FnConstants(d);
    try fc_pipeline.bindChecked(enc, v.ticket(), LMH_S13_BUNDLE, pso, &expected_fc, 256);
    const root = g.graph_f5b_s13_q4_topk_p2.single;
    const grid = [3]u32{ 1, d.m, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    try enc.setTensorReadOnly(out_v, comptime bufSlot(root, "out_v"));
    try enc.setTensorReadOnly(out_i, comptime bufSlot(root, "out_i"));
    try enc.setTensorReadOnly(out_max, comptime bufSlot(root, "out_max"));
    try enc.setTensorReadOnly(out_sum, comptime bufSlot(root, "out_sum"));
    try enc.setTensor(top_ids, comptime bufSlot(root, "top_ids"));
    try enc.setTensor(top_lps, comptime bufSlot(root, "top_lps"));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = LMH_S13_BUNDLE.fn_name_z, .grid = grid, .tg = tg, .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = 576 } };
}

pub fn encodeLmhS13(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, sp: LmhS13Spec, out_v: qs.Tensor, out_i: qs.Tensor, out_max: qs.Tensor, out_sum: qs.Tensor, top_ids: qs.Tensor, top_lps: qs.Tensor) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS13Arg) = .init(.{ .out_v = out_v.facts(), .out_i = out_i.facts(), .out_max = out_max.facts(), .out_sum = out_sum.facts(), .top_ids = top_ids.facts(), .top_lps = top_lps.facts() });
    const v = try op_contract.validate(&LMH_S13_CONTRACT, .metal, &facts, sp);
    const fc = try lmhS13FnConstants(v.dims);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, LMH_S13_BUNDLE, &fc);
    return encodeLmhS13WithPso(enc, pso, sp, out_v, out_i, out_max, out_sum, top_ids, top_lps);
}

// =============================================================================
// 6. STEP 15 W2A16 NAX (4 graphs, M <= 1024, top_k_p1 <= 16)
// =============================================================================
pub const LmhS15NaxSpec = struct {
    vocab: u32,
    bn: u32 = 128, // 64 or 128
    top_k_p1: u32 = 4, // 1..16
    need_lse: bool = false,
    has_mask: bool = false,
    out_dt: OutLogitDType = .bfloat16,
    softcap: f32 = 0.0,
};
pub const LmhS15Arg = enum(u8) { x_rot, wq_q2, ws_q2, wb_q2, mask, out_v, out_i, out_max, out_sum };
const LmhS15NaxDims = struct {
    m: u32, k: u32, vocab: u32, bn: u32, num_tgs: u32, top_k_p1: u32,
    need_lse: bool, topk1: bool, has_mask: bool, out_dt: OutLogitDType,
    cap_bits: u32, inv_cap_bits: u32, table_idx: usize,
};

pub const LMH_S15_NAX_BUNDLES = tableBundles(g.LMH_S15_NAX_TABLE);
const LMH_S15_NAX_KERNELS = tableKernelNames(g.LMH_S15_NAX_TABLE);

pub const LMH_S15_NAX_CONTRACT: op_contract.OpContract(LmhS15Arg, Route, LmhS15NaxSpec, LmhS15NaxDims) = .{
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
    .kernels = .init(.{ .metal = &LMH_S15_NAX_KERNELS }),
    .dims = checkLmhS15Nax,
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

fn checkLmhS15Nax(f: *const op_contract.Facts(LmhS15Arg), sp: LmhS15NaxSpec) op_contract.Error!op_contract.Need(LmhS15Arg, LmhS15NaxDims) {
    if (sp.bn != 64 and sp.bn != 128) return error.InvalidShape;
    if (sp.top_k_p1 < 1 or sp.top_k_p1 > 16) return error.InvalidShape;
    const xf = f.get(.x_rot).?;
    const qf = f.get(.wq_q2).?;
    const sf = f.get(.ws_q2).?;
    const bf = f.get(.wb_q2).?;
    const mkf = f.get(.mask).?;
    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n_tot = try op_contract.checkedPosDimU32(qf.shape[0]);
    if (m > 1024 or k < 256 or (k % 256) != 0) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(qf.shape[1]) != k / 4) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(sf.shape[0]) != n_tot or try op_contract.checkedPosDimU32(sf.shape[1]) != k / 64) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(bf.shape[0]) != n_tot or try op_contract.checkedPosDimU32(bf.shape[1]) != k / 64) return error.InvalidShape;
    if (sp.vocab < 1 or sp.vocab > n_tot) return error.InvalidShape;
    const num_tgs = ceilDiv(sp.vocab, sp.bn);
    if (num_tgs > MAX_GRID_X) return error.InvalidShape;

    const mk_elems: u64 = if (sp.has_mask) try checkMaskFacts(mkf, sp.vocab) else try op_contract.checkedPosDimU32(mkf.shape[0]);
    const out_chk = try checkLmhS15OutShapes(f.get(.out_v).?, f.get(.out_i).?, f.get(.out_max), f.get(.out_sum), m, num_tgs, sp.top_k_p1, sp.need_lse);
    try checkAligned(xf, 8);
    try checkAligned(qf, 16);
    try checkAligned(sf, 2);
    try checkAligned(bf, 2);
    const sc = softcapBits(sp.softcap);
    const tidx: usize = (if (sp.bn == 128) @as(usize, 2) else 0) + (if (sp.need_lse) @as(usize, 1) else 0);
    return .{
        .dims = .{
            .m = m, .k = k, .vocab = sp.vocab, .bn = sp.bn, .num_tgs = num_tgs,
            .top_k_p1 = sp.top_k_p1, .need_lse = sp.need_lse, .topk1 = out_chk.topk1,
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

fn lmhS15NaxFnConstants(d: LmhS15NaxDims) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putUint32(FC_K, d.k);
    try fc.putUint32(FC_VOCAB, d.vocab);
    try fc.putUint32(FC_NUM_TGS, d.num_tgs);
    try fc.putUint32(FC_HAS_MASK, @intFromBool(d.has_mask));
    try fc.putUint32(FC_OUT_DT, @intFromEnum(d.out_dt));
    try fc.putUint32(FC_TOPK_P1, d.top_k_p1);
    if (!d.need_lse) try fc.putUint32(FC_TOPK1, @intFromBool(d.topk1));
    return fc;
}

pub fn encodeLmhS15NaxWithPso(enc: *qs.Encoder, pso: qs.Pipeline, sp: LmhS15NaxSpec, x_rot: qs.Tensor, wq_q2: qs.Tensor, ws_q2: qs.Tensor, wb_q2: qs.Tensor, mask: qs.Tensor, out_v: qs.Tensor, out_i: qs.Tensor, out_max: ?qs.Tensor, out_sum: ?qs.Tensor) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS15Arg) = .init(.{
        .x_rot = x_rot.facts(), .wq_q2 = wq_q2.facts(), .ws_q2 = ws_q2.facts(), .wb_q2 = wb_q2.facts(),
        .mask = mask.facts(), .out_v = out_v.facts(), .out_i = out_i.facts(),
        .out_max = if (out_max) |t| t.facts() else null,
        .out_sum = if (out_sum) |t| t.facts() else null,
    });
    const v = try op_contract.validate(&LMH_S15_NAX_CONTRACT, .metal, &facts, sp);
    const d = v.dims;
    const bundle = LMH_S15_NAX_BUNDLES[d.table_idx];
    const expected_fc = try lmhS15NaxFnConstants(d);
    try fc_pipeline.bindChecked(enc, v.ticket(), bundle, pso, &expected_fc, 128);
    const p = g.F5bMRowsSoftcapParams{ .m_rows = d.m, .softcap_bits = d.cap_bits, .inv_softcap_bits = d.inv_cap_bits };
    const grid = [3]u32{ d.num_tgs, 1, 1 };
    const tg = [3]u32{ 128, 1, 1 };
    if (d.need_lse) {
        const root = g.LMH_S15_NAX_TABLE[1].graph.single;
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
        const root = g.LMH_S15_NAX_TABLE[0].graph.single;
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
    return .{ .graph_name = bundle.fn_name_z, .grid = grid, .tg = tg, .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = g.LMH_S15_NAX_TABLE[d.table_idx].smem } };
}

pub fn encodeLmhS15Nax(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, sp: LmhS15NaxSpec, x_rot: qs.Tensor, wq_q2: qs.Tensor, ws_q2: qs.Tensor, wb_q2: qs.Tensor, mask: qs.Tensor, out_v: qs.Tensor, out_i: qs.Tensor, out_max: ?qs.Tensor, out_sum: ?qs.Tensor) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS15Arg) = .init(.{
        .x_rot = x_rot.facts(), .wq_q2 = wq_q2.facts(), .ws_q2 = ws_q2.facts(), .wb_q2 = wb_q2.facts(),
        .mask = mask.facts(), .out_v = out_v.facts(), .out_i = out_i.facts(),
        .out_max = if (out_max) |t| t.facts() else null,
        .out_sum = if (out_sum) |t| t.facts() else null,
    });
    const v = try op_contract.validate(&LMH_S15_NAX_CONTRACT, .metal, &facts, sp);
    const d = v.dims;
    const fc = try lmhS15NaxFnConstants(d);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, LMH_S15_NAX_BUNDLES[d.table_idx], &fc);
    return encodeLmhS15NaxWithPso(enc, pso, sp, x_rot, wq_q2, ws_q2, wb_q2, mask, out_v, out_i, out_max, out_sum);
}

// =============================================================================
// 7. STEP 15 SIMT GEMV & WideGemv (6 graphs, 0 allocas, M <= 1024 / wide_reg_w M <= 128)
// =============================================================================
pub const LmhS15GemvSpec = struct {
    vocab: u32,
    top_k_p1: u32 = 4, // 1..32 (1..8 when wide_reg_w)
    need_lse: bool = false,
    wide_reg_w: bool = false,
    sum64_tg: bool = true,
    has_mask: bool = false,
    out_dt: OutLogitDType = .bfloat16,
    softcap: f32 = 0.0,
};
const LmhS15GemvDims = struct {
    m: u32, k: u32, vocab: u32, num_tgs: u32, top_k_p1: u32,
    need_lse: bool, topk1: bool, sum64_tg: bool, has_mask: bool,
    out_dt: OutLogitDType, cap_bits: u32, inv_cap_bits: u32, table_idx: usize,
};

pub const LMH_S15_GEMV_BUNDLES = tableBundles(g.LMH_S15_GEMV_TABLE);
const LMH_S15_GEMV_KERNELS = tableKernelNames(g.LMH_S15_GEMV_TABLE);

pub const LMH_S15_GEMV_CONTRACT: op_contract.OpContract(LmhS15Arg, Route, LmhS15GemvSpec, LmhS15GemvDims) = .{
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
    .kernels = .init(.{ .metal = &LMH_S15_GEMV_KERNELS }),
    .dims = checkLmhS15Gemv,
};

fn checkLmhS15Gemv(f: *const op_contract.Facts(LmhS15Arg), sp: LmhS15GemvSpec) op_contract.Error!op_contract.Need(LmhS15Arg, LmhS15GemvDims) {
    if (sp.top_k_p1 < 1 or sp.top_k_p1 > 32) return error.InvalidShape;
    const xf = f.get(.x_rot).?;
    const qf = f.get(.wq_q2).?;
    const sf = f.get(.ws_q2).?;
    const bf = f.get(.wb_q2).?;
    const mkf = f.get(.mask).?;
    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n_tot = try op_contract.checkedPosDimU32(qf.shape[0]);
    if (m > 1024 or k < 256 or (k % 256) != 0) return error.InvalidShape;
    if (sp.sum64_tg and k > 2048) return error.InvalidShape;
    if (sp.wide_reg_w) {
        if (m < 17 or m > 128 or !sp.sum64_tg or k > 2048 or sp.top_k_p1 > 8) return error.InvalidShape;
    }
    if (try op_contract.checkedPosDimU32(qf.shape[1]) != k / 4) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(sf.shape[0]) != n_tot or try op_contract.checkedPosDimU32(sf.shape[1]) != k / 64) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(bf.shape[0]) != n_tot or try op_contract.checkedPosDimU32(bf.shape[1]) != k / 64) return error.InvalidShape;
    if (sp.vocab < 1 or sp.vocab > n_tot) return error.InvalidShape;
    const num_tgs = ceilDiv(sp.vocab, 128);
    if (num_tgs > MAX_GRID_X) return error.InvalidShape;

    const mk_elems: u64 = if (sp.has_mask) try checkMaskFacts(mkf, sp.vocab) else try op_contract.checkedPosDimU32(mkf.shape[0]);
    const out_chk = try checkLmhS15OutShapes(f.get(.out_v).?, f.get(.out_i).?, f.get(.out_max), f.get(.out_sum), m, num_tgs, sp.top_k_p1, sp.need_lse);
    try checkAligned(xf, 8);
    try checkAligned(qf, 16);
    try checkAligned(sf, 2);
    try checkAligned(bf, 2);
    const sc = softcapBits(sp.softcap);
    const base_idx: usize = if (sp.wide_reg_w) 4 else if (m == 1) 0 else 2;
    const tidx = base_idx + (if (sp.need_lse) @as(usize, 1) else 0);
    return .{
        .dims = .{
            .m = m, .k = k, .vocab = sp.vocab, .num_tgs = num_tgs, .top_k_p1 = sp.top_k_p1,
            .need_lse = sp.need_lse, .topk1 = out_chk.topk1, .sum64_tg = sp.sum64_tg,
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

fn lmhS15GemvFnConstants(d: LmhS15GemvDims) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putUint32(FC_K, d.k);
    if (d.table_idx < 4) try fc.putUint32(FC_SUM64, @intFromBool(d.sum64_tg));
    try fc.putUint32(FC_VOCAB, d.vocab);
    try fc.putUint32(FC_NUM_TGS, d.num_tgs);
    try fc.putUint32(FC_HAS_MASK, @intFromBool(d.has_mask));
    try fc.putUint32(FC_OUT_DT, @intFromEnum(d.out_dt));
    try fc.putUint32(FC_TOPK_P1, d.top_k_p1);
    if (!d.need_lse) try fc.putUint32(FC_TOPK1, @intFromBool(d.topk1));
    return fc;
}

pub fn encodeLmhS15GemvWithPso(enc: *qs.Encoder, pso: qs.Pipeline, sp: LmhS15GemvSpec, x_rot: qs.Tensor, wq_q2: qs.Tensor, ws_q2: qs.Tensor, wb_q2: qs.Tensor, mask: qs.Tensor, out_v: qs.Tensor, out_i: qs.Tensor, out_max: ?qs.Tensor, out_sum: ?qs.Tensor) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS15Arg) = .init(.{
        .x_rot = x_rot.facts(), .wq_q2 = wq_q2.facts(), .ws_q2 = ws_q2.facts(), .wb_q2 = wb_q2.facts(),
        .mask = mask.facts(), .out_v = out_v.facts(), .out_i = out_i.facts(),
        .out_max = if (out_max) |t| t.facts() else null,
        .out_sum = if (out_sum) |t| t.facts() else null,
    });
    const v = try op_contract.validate(&LMH_S15_GEMV_CONTRACT, .metal, &facts, sp);
    const d = v.dims;
    const bundle = LMH_S15_GEMV_BUNDLES[d.table_idx];
    const expected_fc = try lmhS15GemvFnConstants(d);
    try fc_pipeline.bindChecked(enc, v.ticket(), bundle, pso, &expected_fc, 256);
    const p = g.F5bMRowsSoftcapParams{ .m_rows = d.m, .softcap_bits = d.cap_bits, .inv_softcap_bits = d.inv_cap_bits };
    const grid = [3]u32{ d.num_tgs, 1, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    if (d.need_lse) {
        const root = g.LMH_S15_GEMV_TABLE[1].graph.single;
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
        const root = g.LMH_S15_GEMV_TABLE[0].graph.single;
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
    return .{ .graph_name = bundle.fn_name_z, .grid = grid, .tg = tg, .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = g.LMH_S15_GEMV_TABLE[d.table_idx].smem } };
}

pub fn encodeLmhS15Gemv(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, sp: LmhS15GemvSpec, x_rot: qs.Tensor, wq_q2: qs.Tensor, ws_q2: qs.Tensor, wb_q2: qs.Tensor, mask: qs.Tensor, out_v: qs.Tensor, out_i: qs.Tensor, out_max: ?qs.Tensor, out_sum: ?qs.Tensor) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS15Arg) = .init(.{
        .x_rot = x_rot.facts(), .wq_q2 = wq_q2.facts(), .ws_q2 = ws_q2.facts(), .wb_q2 = wb_q2.facts(),
        .mask = mask.facts(), .out_v = out_v.facts(), .out_i = out_i.facts(),
        .out_max = if (out_max) |t| t.facts() else null,
        .out_sum = if (out_sum) |t| t.facts() else null,
    });
    const v = try op_contract.validate(&LMH_S15_GEMV_CONTRACT, .metal, &facts, sp);
    const d = v.dims;
    const fc = try lmhS15GemvFnConstants(d);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, LMH_S15_GEMV_BUNDLES[d.table_idx], &fc);
    return encodeLmhS15GemvWithPso(enc, pso, sp, x_rot, wq_q2, ws_q2, wb_q2, mask, out_v, out_i, out_max, out_sum);
}

// =============================================================================
// 8. STEP 16: Q2G64FastMergeCore (1 graph)
// =============================================================================
pub const LmhS16Spec = struct { vocab: u32 };
pub const LmhS16Arg = enum(u8) { out_v, out_i, top_ids };
const LmhS16Dims = struct { m: u32, num_tgs: u32, vocab: u32 };

pub const LMH_S16_BUNDLE = makeBundle("nax_int8_f5b_s16_q2_fast_merge");
const LMH_S16_KERNELS = [_][:0]const u8{LMH_S16_BUNDLE.fn_name_z};

pub const LMH_S16_CONTRACT: op_contract.OpContract(LmhS16Arg, Route, LmhS16Spec, LmhS16Dims) = .{
    .args = .init(.{
        .out_v = argSpec(.buffer_ro, true, op_contract.Rank.exact(2), F32_ONLY),
        .out_i = argSpec(.buffer_ro, true, op_contract.Rank.exact(2), I32_ONLY),
        .top_ids = argSpec(.buffer_wo, true, op_contract.Rank.exact(1), I32_ONLY),
    }),
    .kernels = .init(.{ .metal = &LMH_S16_KERNELS }),
    .dims = checkLmhS16,
};

fn checkLmhS16(f: *const op_contract.Facts(LmhS16Arg), sp: LmhS16Spec) op_contract.Error!op_contract.Need(LmhS16Arg, LmhS16Dims) {
    if (sp.vocab < 1) return error.InvalidShape;
    const ovf = f.get(.out_v).?;
    const oif = f.get(.out_i).?;
    const idf = f.get(.top_ids).?;
    const m = try op_contract.checkedPosDimU32(ovf.shape[0]);
    const num_tgs = try op_contract.checkedPosDimU32(ovf.shape[1]);
    if (m > MAX_GRID_Y) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(oif.shape[0]) != m or try op_contract.checkedPosDimU32(oif.shape[1]) != num_tgs) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(idf.shape[0]) != m) return error.InvalidShape;
    try checkAligned(ovf, 4);
    try checkAligned(oif, 4);
    try checkAligned(idf, 4);
    const in_e = try op_contract.checkedMulU64(m, num_tgs);
    return .{
        .dims = .{ .m = m, .num_tgs = num_tgs, .vocab = sp.vocab },
        .elems = .init(.{ .out_v = in_e, .out_i = in_e, .top_ids = m }),
    };
}

fn lmhS16FnConstants(d: LmhS16Dims) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putUint32(217, d.vocab);
    try fc.putUint32(218, d.num_tgs);
    return fc;
}

pub fn encodeLmhS16WithPso(enc: *qs.Encoder, pso: qs.Pipeline, sp: LmhS16Spec, out_v: qs.Tensor, out_i: qs.Tensor, top_ids: qs.Tensor) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS16Arg) = .init(.{ .out_v = out_v.facts(), .out_i = out_i.facts(), .top_ids = top_ids.facts() });
    const v = try op_contract.validate(&LMH_S16_CONTRACT, .metal, &facts, sp);
    const d = v.dims;
    const expected_fc = try lmhS16FnConstants(d);
    try fc_pipeline.bindChecked(enc, v.ticket(), LMH_S16_BUNDLE, pso, &expected_fc, 256);
    const root = g.graph_f5b_s16_q2_fast_merge.single;
    const grid = [3]u32{ 1, d.m, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    try enc.setTensorReadOnly(out_v, comptime bufSlot(root, "out_v"));
    try enc.setTensorReadOnly(out_i, comptime bufSlot(root, "out_i"));
    try enc.setTensor(top_ids, comptime bufSlot(root, "top_ids"));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = LMH_S16_BUNDLE.fn_name_z, .grid = grid, .tg = tg, .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = 64 } };
}

pub fn encodeLmhS16(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, sp: LmhS16Spec, out_v: qs.Tensor, out_i: qs.Tensor, top_ids: qs.Tensor) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS16Arg) = .init(.{ .out_v = out_v.facts(), .out_i = out_i.facts(), .top_ids = top_ids.facts() });
    const v = try op_contract.validate(&LMH_S16_CONTRACT, .metal, &facts, sp);
    const fc = try lmhS16FnConstants(v.dims);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, LMH_S16_BUNDLE, &fc);
    return encodeLmhS16WithPso(enc, pso, sp, out_v, out_i, top_ids);
}

// =============================================================================
// 9. STEP 17: Q2Top32RerankBlkCore ext (3 caller-backed f16 graphs)
// =============================================================================
pub const LmhS17Spec = struct {
    vocab: u32,
    top_k_p1: u32 = 4, // 1..32
    top_k: u32 = 1, // 1..32 when need_lse or return_topk
    need_lse: bool = false,
    return_topk: bool = false,
    rerank_k: u32 = 32, // 16 or 32 (greedy only; 32 for topk/lse)
    out_dt: OutLogitDType = .bfloat16,
    softcap: f32 = 0.0,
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

pub const LMH_S17_CONTRACT: op_contract.OpContract(LmhS17Arg, Route, LmhS17Spec, LmhS17Dims) = .{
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

fn checkLmhS17(f: *const op_contract.Facts(LmhS17Arg), sp: LmhS17Spec) op_contract.Error!op_contract.Need(LmhS17Arg, LmhS17Dims) {
    if (sp.top_k_p1 < 1 or sp.top_k_p1 > 32) return error.InvalidShape;
    const eff_topk = sp.need_lse or sp.return_topk;
    if (eff_topk) {
        if (sp.rerank_k != 32) return error.InvalidShape;
        if (sp.top_k < 1 or sp.top_k > 32 or sp.top_k > sp.vocab) return error.InvalidShape;
    } else {
        if (sp.rerank_k != 16 and sp.rerank_k != 32) return error.InvalidShape;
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
    const tidx: usize = if (sp.need_lse) 2 else if (eff_topk) 1 else 0;
    const cand_e = try op_contract.checkedMulU64(ms_e, sp.top_k_p1);
    return .{
        .dims = .{
            .m = m, .n_tot = n_tot, .k = k, .vocab = sp.vocab, .num_tgs = num_tgs,
            .top_k_p1 = sp.top_k_p1, .top_k = sp.top_k, .rerank_k = sp.rerank_k,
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
    } else {
        try fc.putUint32(FC_RERANK_K, d.rerank_k);
    }
    try fc.putUint32(FC_TOPK_P1, d.top_k_p1);
    return fc;
}

pub fn encodeLmhS17WithPso(enc: *qs.Encoder, pso: qs.Pipeline, sp: LmhS17Spec, x_rot: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, out_v: qs.Tensor, out_i: qs.Tensor, out_max: ?qs.Tensor, out_sum: ?qs.Tensor, top_ids: qs.Tensor, top_lps: ?qs.Tensor) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS17Arg) = .init(.{
        .x_rot = x_rot.facts(), .wq = wq.facts(), .ws = ws.facts(),
        .out_v = out_v.facts(), .out_i = out_i.facts(),
        .out_max = if (out_max) |t| t.facts() else null,
        .out_sum = if (out_sum) |t| t.facts() else null,
        .top_ids = top_ids.facts(),
        .top_lps = if (top_lps) |t| t.facts() else null,
    });
    const v = try op_contract.validate(&LMH_S17_CONTRACT, .metal, &facts, sp);
    const d = v.dims;
    const bundle = LMH_S17_BUNDLES[d.table_idx];
    const expected_fc = try lmhS17FnConstants(d);
    try fc_pipeline.bindChecked(enc, v.ticket(), bundle, pso, &expected_fc, 256);
    const p = g.F5bSoftcapParams{ .softcap_bits = d.cap_bits, .inv_softcap_bits = d.inv_cap_bits };
    const grid = [3]u32{ 1, d.m, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    switch (d.table_idx) {
        0 => {
            const root = g.LMH_S17_TABLE[0].graph.single;
            try enc.setTensorReadOnly(x_rot, comptime bufSlot(root, "x_rot"));
            try enc.setTensorReadOnly(wq, comptime bufSlot(root, "wq"));
            try enc.setTensorReadOnly(ws, comptime bufSlot(root, "ws"));
            try enc.setTensorReadOnly(out_v, comptime bufSlot(root, "out_v"));
            try enc.setTensorReadOnly(out_i, comptime bufSlot(root, "out_i"));
            try enc.setTensor(top_ids, comptime bufSlot(root, "top_ids"));
            try enc.setValue(g.F5bSoftcapParams, &p, comptime paramsSlot(root));
        },
        1 => {
            const root = g.LMH_S17_TABLE[1].graph.single;
            try enc.setTensorReadOnly(x_rot, comptime bufSlot(root, "x_rot"));
            try enc.setTensorReadOnly(wq, comptime bufSlot(root, "wq"));
            try enc.setTensorReadOnly(ws, comptime bufSlot(root, "ws"));
            try enc.setTensorReadOnly(out_v, comptime bufSlot(root, "out_v"));
            try enc.setTensorReadOnly(out_i, comptime bufSlot(root, "out_i"));
            try enc.setTensor(top_ids, comptime bufSlot(root, "top_ids"));
            try enc.setTensor(top_lps.?, comptime bufSlot(root, "top_lps"));
            try enc.setValue(g.F5bSoftcapParams, &p, comptime paramsSlot(root));
        },
        2 => {
            const root = g.LMH_S17_TABLE[2].graph.single;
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

pub fn encodeLmhS17(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, sp: LmhS17Spec, x_rot: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, out_v: qs.Tensor, out_i: qs.Tensor, out_max: ?qs.Tensor, out_sum: ?qs.Tensor, top_ids: qs.Tensor, top_lps: ?qs.Tensor) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LmhS17Arg) = .init(.{
        .x_rot = x_rot.facts(), .wq = wq.facts(), .ws = ws.facts(),
        .out_v = out_v.facts(), .out_i = out_i.facts(),
        .out_max = if (out_max) |t| t.facts() else null,
        .out_sum = if (out_sum) |t| t.facts() else null,
        .top_ids = top_ids.facts(),
        .top_lps = if (top_lps) |t| t.facts() else null,
    });
    const v = try op_contract.validate(&LMH_S17_CONTRACT, .metal, &facts, sp);
    const d = v.dims;
    const fc = try lmhS17FnConstants(d);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, LMH_S17_BUNDLES[d.table_idx], &fc);
    return encodeLmhS17WithPso(enc, pso, sp, x_rot, wq, ws, out_v, out_i, out_max, out_sum, top_ids, top_lps);
}

// =============================================================================
// Comptime ABI slot-parity invariants across every multi-entry F5b table
// =============================================================================
comptime {
    @setEvalBranchQuota(500_000);
    // S6 bm1 vs bm16 identical ABI
    for (g.LMH_S6_TABLE) |e| {
        const r0 = g.LMH_S6_TABLE[0].graph.single;
        const r = e.graph.single;
        if (bufSlot(r, "x_rot") != bufSlot(r0, "x_rot") or
            bufSlot(r, "wq") != bufSlot(r0, "wq") or
            bufSlot(r, "ws") != bufSlot(r0, "ws") or
            bufSlot(r, "mask") != bufSlot(r0, "mask") or
            bufSlot(r, "out_v") != bufSlot(r0, "out_v") or
            bufSlot(r, "out_i") != bufSlot(r0, "out_i") or
            paramsSlot(r) != paramsSlot(r0))
            @compileError("LMH_S6 ABI slot mismatch");
    }
    // S10 bm1 vs bm16 identical ABI
    for (g.LMH_S10_TABLE) |e| {
        const r0 = g.LMH_S10_TABLE[0].graph.single;
        const r = e.graph.single;
        if (bufSlot(r, "x_rot") != bufSlot(r0, "x_rot") or
            bufSlot(r, "wq_q4") != bufSlot(r0, "wq_q4") or
            bufSlot(r, "ws_q4") != bufSlot(r0, "ws_q4") or
            bufSlot(r, "mask") != bufSlot(r0, "mask") or
            bufSlot(r, "out_v") != bufSlot(r0, "out_v") or
            bufSlot(r, "out_i") != bufSlot(r0, "out_i") or
            paramsSlot(r) != paramsSlot(r0))
            @compileError("LMH_S10 ABI slot mismatch");
    }
    // S12 bm1 vs bm16 identical ABI
    for (g.LMH_S12_TABLE) |e| {
        const r0 = g.LMH_S12_TABLE[0].graph.single;
        const r = e.graph.single;
        if (bufSlot(r, "x_rot") != bufSlot(r0, "x_rot") or
            bufSlot(r, "wq_q4") != bufSlot(r0, "wq_q4") or
            bufSlot(r, "ws_q4") != bufSlot(r0, "ws_q4") or
            bufSlot(r, "mask") != bufSlot(r0, "mask") or
            bufSlot(r, "out_v") != bufSlot(r0, "out_v") or
            bufSlot(r, "out_i") != bufSlot(r0, "out_i") or
            bufSlot(r, "out_max") != bufSlot(r0, "out_max") or
            bufSlot(r, "out_sum") != bufSlot(r0, "out_sum") or
            paramsSlot(r) != paramsSlot(r0))
            @compileError("LMH_S12 ABI slot mismatch");
    }
    // S15 NAX & GEMV nolse/lse ABI parity
    for ([_]usize{ 0, 2 }) |i| {
        const r0 = g.LMH_S15_NAX_TABLE[0].graph.single;
        const r = g.LMH_S15_NAX_TABLE[i].graph.single;
        if (bufSlot(r, "out_i") != bufSlot(r0, "out_i") or paramsSlot(r) != paramsSlot(r0)) @compileError("S15 NAX nolse ABI mismatch");
    }
    for ([_]usize{ 1, 3 }) |i| {
        const r0 = g.LMH_S15_NAX_TABLE[1].graph.single;
        const r = g.LMH_S15_NAX_TABLE[i].graph.single;
        if (bufSlot(r, "out_sum") != bufSlot(r0, "out_sum") or paramsSlot(r) != paramsSlot(r0)) @compileError("S15 NAX lse ABI mismatch");
    }
    for ([_]usize{ 0, 2, 4 }) |i| {
        const r0 = g.LMH_S15_GEMV_TABLE[0].graph.single;
        const r = g.LMH_S15_GEMV_TABLE[i].graph.single;
        if (bufSlot(r, "out_i") != bufSlot(r0, "out_i") or paramsSlot(r) != paramsSlot(r0)) @compileError("S15 GEMV nolse ABI mismatch");
    }
    for ([_]usize{ 1, 3, 5 }) |i| {
        const r0 = g.LMH_S15_GEMV_TABLE[1].graph.single;
        const r = g.LMH_S15_GEMV_TABLE[i].graph.single;
        if (bufSlot(r, "out_sum") != bufSlot(r0, "out_sum") or paramsSlot(r) != paramsSlot(r0)) @compileError("S15 GEMV lse ABI mismatch");
    }
}
