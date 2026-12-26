// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Metal 4.0 `op_contract` dispatchers for Package E unserved PLE modes
//! (`src/qwen4/ple.metal` modes 1 unjoined, 2 out-only/row-map/fork-tree, 3 V2 gate-norm,
//! 4 V2 dilated conv, 6 batched conv-state commit), backed by the single-owner cores in
//! `hc/ple_core.qkh.hpp`.
//!
//! Single-owner per-contract tables (`GN_SEP_TABLE`, `GN_V2_TABLE`, `C2_TABLE`, `C4_TABLE`,
//! `C6_TABLE`) drive `validate()`, `encode*()`, and the GPU parity gate, with comptime checks
//! verifying exact buffer/params slot parity and 100% coverage of `ple_ext_graphs.GRAPHS`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const gen = @import("turbonax_fusion_generated");
const graphs = @import("ple_ext_graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;
const Tensor = qs.Tensor;

pub const Route = common.Route;
pub const DispatchError = common.DispatchError;
pub const DispatchResult = common.DispatchResult;

const TG_THREADS: u32 = graphs.PLE_EXT_TG_THREADS;
const T_TILE: u32 = 32;

fn bundleFor(comptime id: []const u8) qs.KernelBundle {
    return .{
        .fn_name_z = @field(gen, id ++ "_metal_fn"),
        .msl_source = @field(gen, id ++ "_metal_msl"),
        .math_mode = @field(gen, id ++ "_metal_math_mode"),
    };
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

fn kernelsFrom(comptime T: type, comptime table: []const T) [table.len][:0]const u8 {
    var out: [table.len][:0]const u8 = undefined;
    for (table, 0..) |row, i| out[i] = row.bundle.fn_name_z;
    return out;
}

// =============================================================================
// 1. PLE Mode 1 Unjoined GateNorm (`ple_ext_gn_unjoined_c{1,2}`)
// =============================================================================

pub const PleGateNormUnjoinedSpec = struct {
    key_in: Tensor, // [M, HC*H] or [B, S, HC*H] bf16
    val_in: Tensor, // [M, H] or [B, S, H] bf16
    stream_in: Tensor, // [M, HC*H] or [B, S, HC*H] bf16
    norm_key: Tensor, // [HC*H] or [HC, H] bf16
    norm_query: Tensor, // [HC*H] or [HC, H] bf16
    norm_conv: Tensor, // [HC*H] or [HC, H] bf16
    gv: Tensor, // [M, HC*H] or [B, S, HC*H] bf16
    gvn: Tensor, // [M, HC*H] or [B, S, HC*H] bf16
    hc: u32,
    hidden: u32,
    eps: f32 = 1e-6,
};

pub const GnSepRow = struct {
    id: []const u8,
    c_blk: u32,
    hidden_min: u32,
    hidden_max: u32,
    bundle: qs.KernelBundle,
};

pub const GN_SEP_TABLE = [_]GnSepRow{
    .{ .id = "ple_ext_gn_unjoined_c1", .c_blk = 1, .hidden_min = 256, .hidden_max = 2048, .bundle = bundleFor("ple_ext_gn_unjoined_c1") },
    .{ .id = "ple_ext_gn_unjoined_c2", .c_blk = 2, .hidden_min = 2304, .hidden_max = 4096, .bundle = bundleFor("ple_ext_gn_unjoined_c2") },
};

const GN_SEP_ROOTS = [_]fusion.tree.Root{
    graphs.graph_ple_gn_unjoined_c1.single,
    graphs.graph_ple_gn_unjoined_c2.single,
};

const GN_SEP_SLOTS = struct {
    const key_in = common.bufSlot(GN_SEP_ROOTS[0], "key_in");
    const val_in = common.bufSlot(GN_SEP_ROOTS[0], "val_in");
    const stream_in = common.bufSlot(GN_SEP_ROOTS[0], "stream_in");
    const norm_key = common.bufSlot(GN_SEP_ROOTS[0], "norm_key");
    const norm_query = common.bufSlot(GN_SEP_ROOTS[0], "norm_query");
    const norm_conv = common.bufSlot(GN_SEP_ROOTS[0], "norm_conv");
    const gv = common.bufSlot(GN_SEP_ROOTS[0], "gv");
    const gvn = common.bufSlot(GN_SEP_ROOTS[0], "gvn");
    const params = common.paramsSlot(GN_SEP_ROOTS[0]);
};

pub fn gateNormGrid(hc: u32, m_rows: u32) [3]u32 {
    // Matches v1 src/qwen4/ple.zig:267 & :689 and served groups/hc/src/ple.zig:268: {hc, m_rows, 1}
    return .{ hc, m_rows, 1 };
}

fn findGnSepRow(hidden: u32) ?usize {
    for (GN_SEP_TABLE, 0..) |row, idx| {
        if (hidden >= row.hidden_min and hidden <= row.hidden_max) return idx;
    }
    return null;
}

fn parseRowWidth(f: op_contract.ArgFacts, expected_cols: u32) op_contract.Error!u32 {
    const c_i: i32 = @intCast(expected_cols);
    if (f.ndim == 2) {
        if (f.shape[1] != c_i) return error.InvalidShape;
        return op_contract.checkedPosDimU32(f.shape[0]);
    }
    if (f.ndim == 3) {
        if (f.shape[2] != c_i) return error.InvalidShape;
        const b = try op_contract.checkedPosDimU32(f.shape[0]);
        const s = try op_contract.checkedPosDimU32(f.shape[1]);
        const prod = try op_contract.checkedMulU64(b, s);
        if (prod == 0 or prod > std.math.maxInt(u32)) return error.InvalidShape;
        return @intCast(prod);
    }
    return error.InvalidShape;
}

fn checkNormShape(f: op_contract.ArgFacts, hc: u32, hidden: u32) op_contract.Error!void {
    const k_tot: i32 = @intCast(hc * hidden);
    if (f.ndim == 1) {
        if (f.shape[0] != k_tot) return error.InvalidShape;
        return;
    }
    if (f.ndim == 2) {
        if (f.shape[0] != @as(i32, @intCast(hc)) or f.shape[1] != @as(i32, @intCast(hidden))) return error.InvalidShape;
        return;
    }
    return error.InvalidShape;
}

pub const GnSepArg = enum(u8) { key_in, val_in, stream_in, norm_key, norm_query, norm_conv, gv, gvn };
pub const GnSepMeta = struct { hc: u32, hidden: u32, eps: f32 };
const GnSepDims = struct { m_rows: u32, hc: u32, hidden: u32, eps_bits: u32, table_idx: usize };
const GN_SEP_KERNELS = kernelsFrom(GnSepRow, &GN_SEP_TABLE);

pub const GN_SEP_CONTRACT: op_contract.OpContract(GnSepArg, Route, GnSepMeta, GnSepDims) = .{
    .args = .init(.{
        .key_in = argSpec(.buffer_ro, true, op_contract.Rank.range(2, 3), op_contract.DTypeSet.only(.bfloat16)),
        .val_in = argSpec(.buffer_ro, true, op_contract.Rank.range(2, 3), op_contract.DTypeSet.only(.bfloat16)),
        .stream_in = argSpec(.buffer_ro, true, op_contract.Rank.range(2, 3), op_contract.DTypeSet.only(.bfloat16)),
        .norm_key = argSpec(.buffer_ro, true, op_contract.Rank.range(1, 2), op_contract.DTypeSet.only(.bfloat16)),
        .norm_query = argSpec(.buffer_ro, true, op_contract.Rank.range(1, 2), op_contract.DTypeSet.only(.bfloat16)),
        .norm_conv = argSpec(.buffer_ro, true, op_contract.Rank.range(1, 2), op_contract.DTypeSet.only(.bfloat16)),
        .gv = argSpec(.buffer_wo, true, op_contract.Rank.range(2, 3), op_contract.DTypeSet.only(.bfloat16)),
        .gvn = argSpec(.buffer_wo, true, op_contract.Rank.range(2, 3), op_contract.DTypeSet.only(.bfloat16)),
    }),
    .kernels = .init(.{ .metal = &GN_SEP_KERNELS }),
    .dims = checkGnSep,
};

fn checkGnSep(f: *const op_contract.Facts(GnSepArg), meta: GnSepMeta) op_contract.Error!op_contract.Need(GnSepArg, GnSepDims) {
    if (meta.hc < 1 or meta.hc > 8 or meta.hidden < 256 or meta.hidden > 4096 or (meta.hidden % 256) != 0) return error.InvalidShape;
    const tidx = findGnSepRow(meta.hidden) orelse return error.InvalidShape;

    const kf = f.get(.key_in) orelse return error.InvalidShape;
    const vf = f.get(.val_in) orelse return error.InvalidShape;
    const sf = f.get(.stream_in) orelse return error.InvalidShape;
    const nkf = f.get(.norm_key) orelse return error.InvalidShape;
    const nqf = f.get(.norm_query) orelse return error.InvalidShape;
    const ncf = f.get(.norm_conv) orelse return error.InvalidShape;
    const gvf = f.get(.gv) orelse return error.InvalidShape;
    const gvnf = f.get(.gvn) orelse return error.InvalidShape;

    const c_tot = meta.hc * meta.hidden;
    const m = try parseRowWidth(sf, c_tot);
    if (m > 65535) return error.InvalidShape;
    if (try parseRowWidth(kf, c_tot) != m) return error.InvalidShape;
    if (try parseRowWidth(vf, meta.hidden) != m) return error.InvalidShape;
    if (try parseRowWidth(gvf, c_tot) != m) return error.InvalidShape;
    if (try parseRowWidth(gvnf, c_tot) != m) return error.InvalidShape;
    try checkNormShape(nkf, meta.hc, meta.hidden);
    try checkNormShape(nqf, meta.hc, meta.hidden);
    try checkNormShape(ncf, meta.hc, meta.hidden);

    if (!op_contract.isByteOffsetAligned(kf, 8) or !op_contract.isByteOffsetAligned(vf, 8) or
        !op_contract.isByteOffsetAligned(sf, 8) or !op_contract.isByteOffsetAligned(nkf, 8) or
        !op_contract.isByteOffsetAligned(nqf, 8) or !op_contract.isByteOffsetAligned(ncf, 8) or
        !op_contract.isByteOffsetAligned(gvf, 8) or !op_contract.isByteOffsetAligned(gvnf, 8))
        return error.InvalidShape;

    const s_elems = try op_contract.checkedMulU64(m, c_tot);
    const v_elems = try op_contract.checkedMulU64(m, meta.hidden);
    return .{
        .dims = .{ .m_rows = m, .hc = meta.hc, .hidden = meta.hidden, .eps_bits = @bitCast(meta.eps), .table_idx = tidx },
        .elems = .init(.{
            .key_in = s_elems, .val_in = v_elems, .stream_in = s_elems,
            .norm_key = c_tot, .norm_query = c_tot, .norm_conv = c_tot,
            .gv = s_elems, .gvn = s_elems,
        }),
    };
}

pub fn encodePleGateNormUnjoinedWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: PleGateNormUnjoinedSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(GnSepArg) = .init(.{
        .key_in = spec.key_in.facts(), .val_in = spec.val_in.facts(), .stream_in = spec.stream_in.facts(),
        .norm_key = spec.norm_key.facts(), .norm_query = spec.norm_query.facts(), .norm_conv = spec.norm_conv.facts(),
        .gv = spec.gv.facts(), .gvn = spec.gvn.facts(),
    });
    const v = try op_contract.validate(&GN_SEP_CONTRACT, .metal, &facts, .{ .hc = spec.hc, .hidden = spec.hidden, .eps = spec.eps });
    const d = v.dims;
    const row = GN_SEP_TABLE[d.table_idx];
    if (pso.kernel_id != op_contract.kernelId(row.bundle.fn_name_z)) return error.UnvalidatedDispatch;
    if (pso.simd_width != 32 or pso.max_tg_threads < TG_THREADS) return error.OccupancyFloorFailed;

    const p = graphs.PleExtMRowsParams{ .m_rows = d.m_rows };
    const grid = gateNormGrid(d.hc, d.m_rows);
    const tg = [3]u32{ TG_THREADS, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.key_in, GN_SEP_SLOTS.key_in);
    try enc.setTensorReadOnly(spec.val_in, GN_SEP_SLOTS.val_in);
    try enc.setTensorReadOnly(spec.stream_in, GN_SEP_SLOTS.stream_in);
    try enc.setTensorReadOnly(spec.norm_key, GN_SEP_SLOTS.norm_key);
    try enc.setTensorReadOnly(spec.norm_query, GN_SEP_SLOTS.norm_query);
    try enc.setTensorReadOnly(spec.norm_conv, GN_SEP_SLOTS.norm_conv);
    try enc.setTensor(spec.gv, GN_SEP_SLOTS.gv);
    try enc.setTensor(spec.gvn, GN_SEP_SLOTS.gvn);
    try enc.setValue(graphs.PleExtMRowsParams, &p, GN_SEP_SLOTS.params);
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(row.bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = graphs.PLE_EXT_GN_SMEM_BYTES },
    };
}

pub fn encodePleGateNormUnjoined(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: PleGateNormUnjoinedSpec,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(GnSepArg) = .init(.{
        .key_in = spec.key_in.facts(), .val_in = spec.val_in.facts(), .stream_in = spec.stream_in.facts(),
        .norm_key = spec.norm_key.facts(), .norm_query = spec.norm_query.facts(), .norm_conv = spec.norm_conv.facts(),
        .gv = spec.gv.facts(), .gvn = spec.gvn.facts(),
    });
    const v = try op_contract.validate(&GN_SEP_CONTRACT, .metal, &facts, .{ .hc = spec.hc, .hidden = spec.hidden, .eps = spec.eps });
    const d = v.dims;
    var fc: qs.FnConstants = .{};
    try fc.putInt32(0, @intCast(d.hc));
    try fc.putInt32(1, @intCast(d.hidden));
    try fc.putUint32(2, d.eps_bits);
    const row = GN_SEP_TABLE[d.table_idx];
    const target = row.bundle.sourceFor(dev.vt.kind) orelse return error.UnsupportedOperation;
    const pso = try cache.getOrCompileStaticFc(dev, target.lang, target.src, row.bundle.fn_name_z, row.bundle.math_mode, &fc);
    return encodePleGateNormUnjoinedWithPso(enc, pso, spec);
}

// =============================================================================
// 2. PLE Mode 3 V2 GateNorm (`ple_ext_gn_v2_{nw,wr}_c{1,2}`)
// =============================================================================

pub const PleGateNormV2Spec = struct {
    j_out: Tensor, // [M, (HC+1)*H] or [B, S, (HC+1)*H] bf16
    stream_in: Tensor, // [M, HC*H] or [B, S, HC*H] bf16
    norm_key: Tensor,
    norm_query: Tensor,
    norm_conv: Tensor,
    prev_out: ?Tensor = null, // [M, H] or [B, S, H] bf16
    prev_inj: ?Tensor = null, // [M, HC] or [B, S, HC] bf16
    stream_gv: Tensor,
    gvn: Tensor,
    hc: u32,
    hidden: u32,
    eps: f32 = 1e-6,
};

pub const GnV2Row = struct {
    id: []const u8,
    has_write: bool,
    c_blk: u32,
    hidden_min: u32,
    hidden_max: u32,
    bundle: qs.KernelBundle,
};

pub const GN_V2_TABLE = [_]GnV2Row{
    .{ .id = "ple_ext_gn_v2_nw_c1", .has_write = false, .c_blk = 1, .hidden_min = 256, .hidden_max = 2048, .bundle = bundleFor("ple_ext_gn_v2_nw_c1") },
    .{ .id = "ple_ext_gn_v2_wr_c1", .has_write = true, .c_blk = 1, .hidden_min = 256, .hidden_max = 2048, .bundle = bundleFor("ple_ext_gn_v2_wr_c1") },
    .{ .id = "ple_ext_gn_v2_nw_c2", .has_write = false, .c_blk = 2, .hidden_min = 2304, .hidden_max = 4096, .bundle = bundleFor("ple_ext_gn_v2_nw_c2") },
    .{ .id = "ple_ext_gn_v2_wr_c2", .has_write = true, .c_blk = 2, .hidden_min = 2304, .hidden_max = 4096, .bundle = bundleFor("ple_ext_gn_v2_wr_c2") },
};

const GN_V2_NW_ROOTS = [_]fusion.tree.Root{ graphs.graph_ple_gn_v2_nw_c1.single, graphs.graph_ple_gn_v2_nw_c2.single };
const GN_V2_WR_ROOTS = [_]fusion.tree.Root{ graphs.graph_ple_gn_v2_wr_c1.single, graphs.graph_ple_gn_v2_wr_c2.single };

const GN_V2_NW_SLOTS = struct {
    const j_out = common.bufSlot(GN_V2_NW_ROOTS[0], "j_out");
    const stream_in = common.bufSlot(GN_V2_NW_ROOTS[0], "stream_in");
    const norm_key = common.bufSlot(GN_V2_NW_ROOTS[0], "norm_key");
    const norm_query = common.bufSlot(GN_V2_NW_ROOTS[0], "norm_query");
    const norm_conv = common.bufSlot(GN_V2_NW_ROOTS[0], "norm_conv");
    const stream_gv = common.bufSlot(GN_V2_NW_ROOTS[0], "stream_gv");
    const gvn = common.bufSlot(GN_V2_NW_ROOTS[0], "gvn");
    const params = common.paramsSlot(GN_V2_NW_ROOTS[0]);
};

const GN_V2_WR_SLOTS = struct {
    const j_out = common.bufSlot(GN_V2_WR_ROOTS[0], "j_out");
    const stream_in = common.bufSlot(GN_V2_WR_ROOTS[0], "stream_in");
    const norm_key = common.bufSlot(GN_V2_WR_ROOTS[0], "norm_key");
    const norm_query = common.bufSlot(GN_V2_WR_ROOTS[0], "norm_query");
    const norm_conv = common.bufSlot(GN_V2_WR_ROOTS[0], "norm_conv");
    const prev_out = common.bufSlot(GN_V2_WR_ROOTS[0], "prev_out");
    const prev_inj = common.bufSlot(GN_V2_WR_ROOTS[0], "prev_inj");
    const stream_gv = common.bufSlot(GN_V2_WR_ROOTS[0], "stream_gv");
    const gvn = common.bufSlot(GN_V2_WR_ROOTS[0], "gvn");
    const params = common.paramsSlot(GN_V2_WR_ROOTS[0]);
};

fn findGnV2Row(has_write: bool, hidden: u32) ?usize {
    for (GN_V2_TABLE, 0..) |row, idx| {
        if (row.has_write == has_write and hidden >= row.hidden_min and hidden <= row.hidden_max) return idx;
    }
    return null;
}

pub const GnV2Arg = enum(u8) { j_out, stream_in, norm_key, norm_query, norm_conv, prev_out, prev_inj, stream_gv, gvn };
const GnV2Dims = struct { m_rows: u32, hc: u32, hidden: u32, eps_bits: u32, has_write: bool, table_idx: usize };
const GN_V2_KERNELS = kernelsFrom(GnV2Row, &GN_V2_TABLE);

pub const GN_V2_CONTRACT: op_contract.OpContract(GnV2Arg, Route, GnSepMeta, GnV2Dims) = .{
    .args = .init(.{
        .j_out = argSpec(.buffer_ro, true, op_contract.Rank.range(2, 3), op_contract.DTypeSet.only(.bfloat16)),
        .stream_in = argSpec(.buffer_ro, true, op_contract.Rank.range(2, 3), op_contract.DTypeSet.only(.bfloat16)),
        .norm_key = argSpec(.buffer_ro, true, op_contract.Rank.range(1, 2), op_contract.DTypeSet.only(.bfloat16)),
        .norm_query = argSpec(.buffer_ro, true, op_contract.Rank.range(1, 2), op_contract.DTypeSet.only(.bfloat16)),
        .norm_conv = argSpec(.buffer_ro, true, op_contract.Rank.range(1, 2), op_contract.DTypeSet.only(.bfloat16)),
        .prev_out = argSpec(.buffer_ro, false, op_contract.Rank.range(2, 3), op_contract.DTypeSet.only(.bfloat16)),
        .prev_inj = argSpec(.buffer_ro, false, op_contract.Rank.range(2, 3), op_contract.DTypeSet.only(.bfloat16)),
        .stream_gv = argSpec(.buffer_wo, true, op_contract.Rank.range(2, 3), op_contract.DTypeSet.only(.bfloat16)),
        .gvn = argSpec(.buffer_wo, true, op_contract.Rank.range(2, 3), op_contract.DTypeSet.only(.bfloat16)),
    }),
    .kernels = .init(.{ .metal = &GN_V2_KERNELS }),
    .dims = checkGnV2,
};

fn checkGnV2(f: *const op_contract.Facts(GnV2Arg), meta: GnSepMeta) op_contract.Error!op_contract.Need(GnV2Arg, GnV2Dims) {
    if (meta.hc < 1 or meta.hc > 8 or meta.hidden < 256 or meta.hidden > 4096 or (meta.hidden % 256) != 0) return error.InvalidShape;
    const po_opt = f.get(.prev_out);
    const pi_opt = f.get(.prev_inj);
    if ((po_opt == null) != (pi_opt == null)) return error.InvalidShape;
    const has_write = po_opt != null;
    const tidx = findGnV2Row(has_write, meta.hidden) orelse return error.InvalidShape;

    const jf = f.get(.j_out) orelse return error.InvalidShape;
    const sf = f.get(.stream_in) orelse return error.InvalidShape;
    const nkf = f.get(.norm_key) orelse return error.InvalidShape;
    const nqf = f.get(.norm_query) orelse return error.InvalidShape;
    const ncf = f.get(.norm_conv) orelse return error.InvalidShape;
    const sgvf = f.get(.stream_gv) orelse return error.InvalidShape;
    const gvnf = f.get(.gvn) orelse return error.InvalidShape;

    const c_tot = meta.hc * meta.hidden;
    const j_cols = (meta.hc + 1) * meta.hidden;
    const m = try parseRowWidth(sf, c_tot);
    if (m > 65535) return error.InvalidShape;
    if (try parseRowWidth(jf, j_cols) != m) return error.InvalidShape;
    if (try parseRowWidth(sgvf, c_tot) != m) return error.InvalidShape;
    if (try parseRowWidth(gvnf, c_tot) != m) return error.InvalidShape;
    try checkNormShape(nkf, meta.hc, meta.hidden);
    try checkNormShape(nqf, meta.hc, meta.hidden);
    try checkNormShape(ncf, meta.hc, meta.hidden);

    if (!op_contract.isByteOffsetAligned(jf, 8) or !op_contract.isByteOffsetAligned(sf, 8) or
        !op_contract.isByteOffsetAligned(nkf, 8) or !op_contract.isByteOffsetAligned(nqf, 8) or
        !op_contract.isByteOffsetAligned(ncf, 8) or !op_contract.isByteOffsetAligned(sgvf, 8) or
        !op_contract.isByteOffsetAligned(gvnf, 8))
        return error.InvalidShape;

    var po_elems: u64 = 0;
    var pi_elems: u64 = 0;
    if (po_opt) |pof| {
        const pif = pi_opt.?;
        if (try parseRowWidth(pof, meta.hidden) != m) return error.InvalidShape;
        if (try parseRowWidth(pif, meta.hc) != m) return error.InvalidShape;
        if (!op_contract.isByteOffsetAligned(pof, 8) or !op_contract.isByteOffsetAligned(pif, 2)) return error.InvalidShape;
        po_elems = try op_contract.checkedMulU64(m, meta.hidden);
        pi_elems = try op_contract.checkedMulU64(m, meta.hc);
    }

    const s_elems = try op_contract.checkedMulU64(m, c_tot);
    return .{
        .dims = .{ .m_rows = m, .hc = meta.hc, .hidden = meta.hidden, .eps_bits = @bitCast(meta.eps), .has_write = has_write, .table_idx = tidx },
        .elems = .init(.{
            .j_out = try op_contract.checkedMulU64(m, j_cols),
            .stream_in = s_elems, .norm_key = c_tot, .norm_query = c_tot, .norm_conv = c_tot,
            .prev_out = po_elems, .prev_inj = pi_elems, .stream_gv = s_elems, .gvn = s_elems,
        }),
    };
}

pub fn encodePleGateNormV2WithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: PleGateNormV2Spec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(GnV2Arg) = .init(.{
        .j_out = spec.j_out.facts(), .stream_in = spec.stream_in.facts(),
        .norm_key = spec.norm_key.facts(), .norm_query = spec.norm_query.facts(), .norm_conv = spec.norm_conv.facts(),
        .prev_out = if (spec.prev_out) |t| t.facts() else null,
        .prev_inj = if (spec.prev_inj) |t| t.facts() else null,
        .stream_gv = spec.stream_gv.facts(), .gvn = spec.gvn.facts(),
    });
    const v = try op_contract.validate(&GN_V2_CONTRACT, .metal, &facts, .{ .hc = spec.hc, .hidden = spec.hidden, .eps = spec.eps });
    const d = v.dims;
    const row = GN_V2_TABLE[d.table_idx];
    if (pso.kernel_id != op_contract.kernelId(row.bundle.fn_name_z)) return error.UnvalidatedDispatch;
    if (pso.simd_width != 32 or pso.max_tg_threads < TG_THREADS) return error.OccupancyFloorFailed;

    const p = graphs.PleExtMRowsParams{ .m_rows = d.m_rows };
    const grid = gateNormGrid(d.hc, d.m_rows);
    const tg = [3]u32{ TG_THREADS, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    if (d.has_write) {
        try enc.setTensorReadOnly(spec.j_out, GN_V2_WR_SLOTS.j_out);
        try enc.setTensorReadOnly(spec.stream_in, GN_V2_WR_SLOTS.stream_in);
        try enc.setTensorReadOnly(spec.norm_key, GN_V2_WR_SLOTS.norm_key);
        try enc.setTensorReadOnly(spec.norm_query, GN_V2_WR_SLOTS.norm_query);
        try enc.setTensorReadOnly(spec.norm_conv, GN_V2_WR_SLOTS.norm_conv);
        try enc.setTensorReadOnly(spec.prev_out.?, GN_V2_WR_SLOTS.prev_out);
        try enc.setTensorReadOnly(spec.prev_inj.?, GN_V2_WR_SLOTS.prev_inj);
        try enc.setTensor(spec.stream_gv, GN_V2_WR_SLOTS.stream_gv);
        try enc.setTensor(spec.gvn, GN_V2_WR_SLOTS.gvn);
        try enc.setValue(graphs.PleExtMRowsParams, &p, GN_V2_WR_SLOTS.params);
    } else {
        try enc.setTensorReadOnly(spec.j_out, GN_V2_NW_SLOTS.j_out);
        try enc.setTensorReadOnly(spec.stream_in, GN_V2_NW_SLOTS.stream_in);
        try enc.setTensorReadOnly(spec.norm_key, GN_V2_NW_SLOTS.norm_key);
        try enc.setTensorReadOnly(spec.norm_query, GN_V2_NW_SLOTS.norm_query);
        try enc.setTensorReadOnly(spec.norm_conv, GN_V2_NW_SLOTS.norm_conv);
        try enc.setTensor(spec.stream_gv, GN_V2_NW_SLOTS.stream_gv);
        try enc.setTensor(spec.gvn, GN_V2_NW_SLOTS.gvn);
        try enc.setValue(graphs.PleExtMRowsParams, &p, GN_V2_NW_SLOTS.params);
    }
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(row.bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = graphs.PLE_EXT_GN_SMEM_BYTES },
    };
}

pub fn encodePleGateNormV2(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: PleGateNormV2Spec,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(GnV2Arg) = .init(.{
        .j_out = spec.j_out.facts(), .stream_in = spec.stream_in.facts(),
        .norm_key = spec.norm_key.facts(), .norm_query = spec.norm_query.facts(), .norm_conv = spec.norm_conv.facts(),
        .prev_out = if (spec.prev_out) |t| t.facts() else null,
        .prev_inj = if (spec.prev_inj) |t| t.facts() else null,
        .stream_gv = spec.stream_gv.facts(), .gvn = spec.gvn.facts(),
    });
    const v = try op_contract.validate(&GN_V2_CONTRACT, .metal, &facts, .{ .hc = spec.hc, .hidden = spec.hidden, .eps = spec.eps });
    const d = v.dims;
    var fc: qs.FnConstants = .{};
    try fc.putInt32(0, @intCast(d.hc));
    try fc.putInt32(1, @intCast(d.hidden));
    try fc.putUint32(2, d.eps_bits);
    const row = GN_V2_TABLE[d.table_idx];
    const target = row.bundle.sourceFor(dev.vt.kind) orelse return error.UnsupportedOperation;
    const pso = try cache.getOrCompileStaticFc(dev, target.lang, target.src, row.bundle.fn_name_z, row.bundle.math_mode, &fc);
    return encodePleGateNormV2WithPso(enc, pso, spec);
}

// =============================================================================
// 3. PLE Mode 2 Out-Only / Row-Map / Fork-Tree (`ple_ext_c2_*`)
// =============================================================================

pub const PleDilatedConvOutOnlySpec = struct {
    prev_state: ?Tensor = null, // [B or cap, STATE_LEN, C_TOT] bf16
    gvn: Tensor, // [B, S, C_TOT] bf16
    gv: Tensor, // [B, S, C_TOT] bf16
    stream_in: Tensor, // [B, S, C_TOT] bf16
    conv_w: Tensor, // [C_TOT, K_SIZE] or [C_TOT, K_SIZE, 1] bf16
    row_map: ?Tensor = null, // [B] i32
    lane_modes: ?Tensor = null, // [B] i32
    out: Tensor, // [B, S, C_TOT] bf16
    k_size: u32,
    dilation: u32,
};

pub const C2Row = struct {
    id: []const u8,
    has_prev: bool,
    has_map: bool,
    has_fork: bool,
    s_max: u32,
    bundle: qs.KernelBundle,
};

pub const C2_TABLE = [_]C2Row{
    .{ .id = "ple_ext_c2_np_nm_lin", .has_prev = false, .has_map = false, .has_fork = false, .s_max = 65535, .bundle = bundleFor("ple_ext_c2_np_nm_lin") },
    .{ .id = "ple_ext_c2_p_nm_lin", .has_prev = true, .has_map = false, .has_fork = false, .s_max = 65535, .bundle = bundleFor("ple_ext_c2_p_nm_lin") },
    .{ .id = "ple_ext_c2_np_m_lin", .has_prev = false, .has_map = true, .has_fork = false, .s_max = 65535, .bundle = bundleFor("ple_ext_c2_np_m_lin") },
    .{ .id = "ple_ext_c2_p_m_lin", .has_prev = true, .has_map = true, .has_fork = false, .s_max = 65535, .bundle = bundleFor("ple_ext_c2_p_m_lin") },
    .{ .id = "ple_ext_c2_np_nm_fork", .has_prev = false, .has_map = false, .has_fork = true, .s_max = 4, .bundle = bundleFor("ple_ext_c2_np_nm_fork") },
    .{ .id = "ple_ext_c2_p_nm_fork", .has_prev = true, .has_map = false, .has_fork = true, .s_max = 4, .bundle = bundleFor("ple_ext_c2_p_nm_fork") },
    .{ .id = "ple_ext_c2_np_m_fork", .has_prev = false, .has_map = true, .has_fork = true, .s_max = 4, .bundle = bundleFor("ple_ext_c2_np_m_fork") },
    .{ .id = "ple_ext_c2_p_m_fork", .has_prev = true, .has_map = true, .has_fork = true, .s_max = 4, .bundle = bundleFor("ple_ext_c2_p_m_fork") },
};

const C2_ROOTS = [_]fusion.tree.Root{
    graphs.graph_ple_c2_np_nm_lin.single, graphs.graph_ple_c2_p_nm_lin.single,
    graphs.graph_ple_c2_np_m_lin.single, graphs.graph_ple_c2_p_m_lin.single,
    graphs.graph_ple_c2_np_nm_fork.single, graphs.graph_ple_c2_p_nm_fork.single,
    graphs.graph_ple_c2_np_m_fork.single, graphs.graph_ple_c2_p_m_fork.single,
};

pub fn c2Grid(c_tot: u32, seq_len: u32, batch: u32) [3]u32 {
    // Matches v1 src/qwen4/ple.zig:462: (ceil((c_tot/4)/256), seq_len, batch)
    const n_c4 = c_tot / 4;
    return .{ (n_c4 + 255) / 256, seq_len, batch };
}

fn findC2Row(has_prev: bool, has_map: bool, has_fork: bool) ?usize {
    for (C2_TABLE, 0..) |row, idx| {
        if (row.has_prev == has_prev and row.has_map == has_map and row.has_fork == has_fork) return idx;
    }
    return null;
}

pub const C2Arg = enum(u8) { prev_state, gvn, gv, stream_in, conv_w, row_map, lane_modes, out };
pub const C2Meta = struct { k_size: u32, dilation: u32 };
const C2Dims = struct { batch: u32, seq_len: u32, c_tot: u32, state_len: u32, k_size: u32, dilation: u32, table_idx: usize };
const C2_KERNELS = kernelsFrom(C2Row, &C2_TABLE);

pub const C2_CONTRACT: op_contract.OpContract(C2Arg, Route, C2Meta, C2Dims) = .{
    .args = .init(.{
        .prev_state = argSpec(.buffer_ro, false, op_contract.Rank.exact(3), op_contract.DTypeSet.only(.bfloat16)),
        .gvn = argSpec(.buffer_ro, true, op_contract.Rank.exact(3), op_contract.DTypeSet.only(.bfloat16)),
        .gv = argSpec(.buffer_ro, true, op_contract.Rank.exact(3), op_contract.DTypeSet.only(.bfloat16)),
        .stream_in = argSpec(.buffer_ro, true, op_contract.Rank.exact(3), op_contract.DTypeSet.only(.bfloat16)),
        .conv_w = argSpec(.buffer_ro, true, op_contract.Rank.range(2, 3), op_contract.DTypeSet.only(.bfloat16)),
        .row_map = argSpec(.buffer_ro, false, op_contract.Rank.exact(1), op_contract.DTypeSet.only(.int32)),
        .lane_modes = argSpec(.buffer_ro, false, op_contract.Rank.exact(1), op_contract.DTypeSet.only(.int32)),
        .out = argSpec(.buffer_wo, true, op_contract.Rank.exact(3), op_contract.DTypeSet.only(.bfloat16)),
    }),
    .kernels = .init(.{ .metal = &C2_KERNELS }),
    .dims = checkC2,
};

fn checkC2(f: *const op_contract.Facts(C2Arg), meta: C2Meta) op_contract.Error!op_contract.Need(C2Arg, C2Dims) {
    if (meta.k_size < 1 or meta.k_size > 8 or meta.dilation < 1 or meta.dilation > std.math.maxInt(i32)) return error.InvalidShape;
    const state_len_u64 = try op_contract.checkedMulU64(meta.k_size - 1, meta.dilation);
    if (state_len_u64 > std.math.maxInt(i32)) return error.InvalidShape;
    const state_len: u32 = @intCast(state_len_u64);

    const gvnf = f.get(.gvn) orelse return error.InvalidShape;
    const gvf = f.get(.gv) orelse return error.InvalidShape;
    const sf = f.get(.stream_in) orelse return error.InvalidShape;
    const cwf = f.get(.conv_w) orelse return error.InvalidShape;
    const of = f.get(.out) orelse return error.InvalidShape;

    const pf_opt = f.get(.prev_state);
    const rmf_opt = f.get(.row_map);
    const lmf_opt = f.get(.lane_modes);
    const tidx = findC2Row(pf_opt != null, rmf_opt != null, lmf_opt != null) orelse return error.InvalidShape;
    const row = C2_TABLE[tidx];

    const batch = try op_contract.checkedPosDimU32(gvnf.shape[0]);
    const seq_len = try op_contract.checkedPosDimU32(gvnf.shape[1]);
    const c_tot = try op_contract.checkedPosDimU32(gvnf.shape[2]);
    if (c_tot < 4 or (c_tot % 4) != 0 or seq_len > row.s_max or batch > 65535) return error.InvalidShape;

    for ([_]op_contract.ArgFacts{ gvf, sf, of }) |af| {
        if (try op_contract.checkedPosDimU32(af.shape[0]) != batch or
            try op_contract.checkedPosDimU32(af.shape[1]) != seq_len or
            try op_contract.checkedPosDimU32(af.shape[2]) != c_tot) return error.InvalidShape;
    }
    if (try op_contract.checkedPosDimU32(cwf.shape[0]) != c_tot or
        try op_contract.checkedPosDimU32(cwf.shape[1]) != meta.k_size) return error.InvalidShape;
    if (cwf.ndim == 3 and cwf.shape[2] != 1) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(gvnf, 8) or !op_contract.isByteOffsetAligned(gvf, 8) or
        !op_contract.isByteOffsetAligned(sf, 8) or !op_contract.isByteOffsetAligned(cwf, 2) or
        !op_contract.isByteOffsetAligned(of, 8)) return error.InvalidShape;

    var prev_elems: u64 = 0;
    if (pf_opt) |pf| {
        const p_batch = try op_contract.checkedPosDimU32(pf.shape[0]);
        if (rmf_opt == null and p_batch != batch) return error.InvalidShape;
        if (try op_contract.checkedPosDimU32(pf.shape[1]) != state_len or
            try op_contract.checkedPosDimU32(pf.shape[2]) != c_tot) return error.InvalidShape;
        if (!op_contract.isByteOffsetAligned(pf, 8)) return error.InvalidShape;
        prev_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(p_batch, state_len), c_tot);
    }
    var rm_elems: u64 = 0;
    if (rmf_opt) |rmf| {
        if (try op_contract.checkedPosDimU32(rmf.shape[0]) != batch or !op_contract.isByteOffsetAligned(rmf, 4)) return error.InvalidShape;
        rm_elems = batch;
    }
    var lm_elems: u64 = 0;
    if (lmf_opt) |lmf| {
        if (try op_contract.checkedPosDimU32(lmf.shape[0]) != batch or !op_contract.isByteOffsetAligned(lmf, 4)) return error.InvalidShape;
        lm_elems = batch;
    }

    const bs_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(batch, seq_len), c_tot);
    return .{
        .dims = .{ .batch = batch, .seq_len = seq_len, .c_tot = c_tot, .state_len = state_len, .k_size = meta.k_size, .dilation = meta.dilation, .table_idx = tidx },
        .elems = .init(.{
            .prev_state = prev_elems, .gvn = bs_elems, .gv = bs_elems, .stream_in = bs_elems,
            .conv_w = try op_contract.checkedMulU64(c_tot, meta.k_size),
            .row_map = rm_elems, .lane_modes = lm_elems, .out = bs_elems,
        }),
    };
}

fn bindC2Variant(comptime idx: usize, enc: *qs.Encoder, spec: PleDilatedConvOutOnlySpec, p: *const graphs.PleExtSeqLenParams) DispatchError!void {
    const root = C2_ROOTS[idx];
    try enc.setTensorReadOnly(spec.gvn, comptime common.bufSlot(root, "gvn"));
    try enc.setTensorReadOnly(spec.gv, comptime common.bufSlot(root, "gv"));
    try enc.setTensorReadOnly(spec.stream_in, comptime common.bufSlot(root, "stream_in"));
    try enc.setTensorReadOnly(spec.conv_w, comptime common.bufSlot(root, "conv_w"));
    if (comptime C2_TABLE[idx].has_prev) try enc.setTensorReadOnly(spec.prev_state.?, comptime common.bufSlot(root, "prev_state"));
    if (comptime C2_TABLE[idx].has_map) try enc.setTensorReadOnly(spec.row_map.?, comptime common.bufSlot(root, "row_map"));
    if (comptime C2_TABLE[idx].has_fork) try enc.setTensorReadOnly(spec.lane_modes.?, comptime common.bufSlot(root, "lane_modes"));
    try enc.setTensor(spec.out, comptime common.bufSlot(root, "out"));
    try enc.setValue(graphs.PleExtSeqLenParams, p, comptime common.paramsSlot(root));
}

pub fn encodePleDilatedConvOutOnlyWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: PleDilatedConvOutOnlySpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(C2Arg) = .init(.{
        .prev_state = if (spec.prev_state) |t| t.facts() else null,
        .gvn = spec.gvn.facts(), .gv = spec.gv.facts(), .stream_in = spec.stream_in.facts(), .conv_w = spec.conv_w.facts(),
        .row_map = if (spec.row_map) |t| t.facts() else null,
        .lane_modes = if (spec.lane_modes) |t| t.facts() else null,
        .out = spec.out.facts(),
    });
    const v = try op_contract.validate(&C2_CONTRACT, .metal, &facts, .{ .k_size = spec.k_size, .dilation = spec.dilation });
    const d = v.dims;
    const row = C2_TABLE[d.table_idx];
    if (pso.kernel_id != op_contract.kernelId(row.bundle.fn_name_z)) return error.UnvalidatedDispatch;
    if (pso.simd_width != 32 or pso.max_tg_threads < TG_THREADS) return error.OccupancyFloorFailed;

    const p = graphs.PleExtSeqLenParams{ .seq_len = d.seq_len };
    const grid = c2Grid(d.c_tot, d.seq_len, d.batch);
    const tg = [3]u32{ TG_THREADS, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    switch (d.table_idx) {
        0 => try bindC2Variant(0, enc, spec, &p),
        1 => try bindC2Variant(1, enc, spec, &p),
        2 => try bindC2Variant(2, enc, spec, &p),
        3 => try bindC2Variant(3, enc, spec, &p),
        4 => try bindC2Variant(4, enc, spec, &p),
        5 => try bindC2Variant(5, enc, spec, &p),
        6 => try bindC2Variant(6, enc, spec, &p),
        7 => try bindC2Variant(7, enc, spec, &p),
        else => unreachable,
    }
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(row.bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = 0 },
    };
}

pub fn encodePleDilatedConvOutOnly(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: PleDilatedConvOutOnlySpec,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(C2Arg) = .init(.{
        .prev_state = if (spec.prev_state) |t| t.facts() else null,
        .gvn = spec.gvn.facts(), .gv = spec.gv.facts(), .stream_in = spec.stream_in.facts(), .conv_w = spec.conv_w.facts(),
        .row_map = if (spec.row_map) |t| t.facts() else null,
        .lane_modes = if (spec.lane_modes) |t| t.facts() else null,
        .out = spec.out.facts(),
    });
    const v = try op_contract.validate(&C2_CONTRACT, .metal, &facts, .{ .k_size = spec.k_size, .dilation = spec.dilation });
    const d = v.dims;
    var fc: qs.FnConstants = .{};
    try fc.putInt32(3, @intCast(d.c_tot));
    try fc.putInt32(4, @intCast(d.state_len));
    try fc.putInt32(5, @intCast(d.k_size));
    try fc.putInt32(6, @intCast(d.dilation));
    const row = C2_TABLE[d.table_idx];
    const target = row.bundle.sourceFor(dev.vt.kind) orelse return error.UnsupportedOperation;
    const pso = try cache.getOrCompileStaticFc(dev, target.lang, target.src, row.bundle.fn_name_z, row.bundle.math_mode, &fc);
    return encodePleDilatedConvOutOnlyWithPso(enc, pso, spec);
}

// =============================================================================
// 4. PLE Mode 4 V2 DilatedConv (`ple_ext_c4_{np,p}_k{4,8}`)
// =============================================================================

pub const PleDilatedConvV2Spec = struct {
    prev_state: ?Tensor = null, // [B, STATE_LEN, C_TOT] bf16
    gvn: Tensor, // [B, S, C_TOT] bf16
    stream_gv: Tensor, // [B, S, C_TOT] bf16
    conv_w: Tensor, // [C_TOT, K_SIZE] or [C_TOT, K_SIZE, 1] bf16
    out: Tensor, // [B, S, C_TOT] bf16
    new_state: Tensor, // [B, STATE_LEN, C_TOT] bf16
    k_size: u32,
    dilation: u32,
};

pub const C4Row = struct {
    id: []const u8,
    has_prev: bool,
    k_min: u32,
    k_max: u32,
    bundle: qs.KernelBundle,
};

pub const C4_TABLE = [_]C4Row{
    .{ .id = "ple_ext_c4_np_k4", .has_prev = false, .k_min = 2, .k_max = 4, .bundle = bundleFor("ple_ext_c4_np_k4") },
    .{ .id = "ple_ext_c4_p_k4", .has_prev = true, .k_min = 2, .k_max = 4, .bundle = bundleFor("ple_ext_c4_p_k4") },
    .{ .id = "ple_ext_c4_np_k8", .has_prev = false, .k_min = 5, .k_max = 8, .bundle = bundleFor("ple_ext_c4_np_k8") },
    .{ .id = "ple_ext_c4_p_k8", .has_prev = true, .k_min = 5, .k_max = 8, .bundle = bundleFor("ple_ext_c4_p_k8") },
};

const C4_NP_ROOTS = [_]fusion.tree.Root{ graphs.graph_ple_c4_np_k4.single, graphs.graph_ple_c4_np_k8.single };
const C4_P_ROOTS = [_]fusion.tree.Root{ graphs.graph_ple_c4_p_k4.single, graphs.graph_ple_c4_p_k8.single };

const C4_NP_SLOTS = struct {
    const gvn = common.bufSlot(C4_NP_ROOTS[0], "gvn");
    const stream_gv = common.bufSlot(C4_NP_ROOTS[0], "stream_gv");
    const conv_w = common.bufSlot(C4_NP_ROOTS[0], "conv_w");
    const out = common.bufSlot(C4_NP_ROOTS[0], "out");
    const new_state = common.bufSlot(C4_NP_ROOTS[0], "new_state");
    const params = common.paramsSlot(C4_NP_ROOTS[0]);
};

const C4_P_SLOTS = struct {
    const gvn = common.bufSlot(C4_P_ROOTS[0], "gvn");
    const stream_gv = common.bufSlot(C4_P_ROOTS[0], "stream_gv");
    const conv_w = common.bufSlot(C4_P_ROOTS[0], "conv_w");
    const prev_state = common.bufSlot(C4_P_ROOTS[0], "prev_state");
    const out = common.bufSlot(C4_P_ROOTS[0], "out");
    const new_state = common.bufSlot(C4_P_ROOTS[0], "new_state");
    const params = common.paramsSlot(C4_P_ROOTS[0]);
};

pub fn c4Grid(c_tot: u32, seq_len: u32, dilation: u32, batch: u32) [3]u32 {
    // Matches v1 src/qwen4/ple.zig:766: (ceil((c_tot/4)/256), dilation * ceil(seq_len / (32 * dilation)), batch)
    const n_c4 = c_tot / 4;
    const tile_span: u64 = @as(u64, T_TILE) * @as(u64, dilation);
    const n_blk: u64 = (@as(u64, seq_len) + tile_span - 1) / tile_span;
    const gy: u64 = @as(u64, dilation) * n_blk;
    return .{ (n_c4 + 255) / 256, @intCast(gy), batch };
}

fn findC4Row(has_prev: bool, k_size: u32) ?usize {
    for (C4_TABLE, 0..) |row, idx| {
        if (row.has_prev == has_prev and k_size >= row.k_min and k_size <= row.k_max) return idx;
    }
    return null;
}

pub const C4Arg = enum(u8) { prev_state, gvn, stream_gv, conv_w, out, new_state };
const C4Dims = struct { batch: u32, seq_len: u32, c_tot: u32, state_len: u32, k_size: u32, dilation: u32, has_prev: bool, table_idx: usize };
const C4_KERNELS = kernelsFrom(C4Row, &C4_TABLE);

pub const C4_CONTRACT: op_contract.OpContract(C4Arg, Route, C2Meta, C4Dims) = .{
    .args = .init(.{
        .prev_state = argSpec(.buffer_ro, false, op_contract.Rank.exact(3), op_contract.DTypeSet.only(.bfloat16)),
        .gvn = argSpec(.buffer_ro, true, op_contract.Rank.exact(3), op_contract.DTypeSet.only(.bfloat16)),
        .stream_gv = argSpec(.buffer_ro, true, op_contract.Rank.exact(3), op_contract.DTypeSet.only(.bfloat16)),
        .conv_w = argSpec(.buffer_ro, true, op_contract.Rank.range(2, 3), op_contract.DTypeSet.only(.bfloat16)),
        .out = argSpec(.buffer_wo, true, op_contract.Rank.exact(3), op_contract.DTypeSet.only(.bfloat16)),
        .new_state = argSpec(.buffer_wo, true, op_contract.Rank.exact(3), op_contract.DTypeSet.only(.bfloat16)),
    }),
    .kernels = .init(.{ .metal = &C4_KERNELS }),
    .dims = checkC4,
};

fn checkC4(f: *const op_contract.Facts(C4Arg), meta: C2Meta) op_contract.Error!op_contract.Need(C4Arg, C4Dims) {
    if (meta.k_size < 2 or meta.k_size > 8 or meta.dilation < 1 or meta.dilation > std.math.maxInt(i32)) return error.InvalidShape;
    const state_len_u64 = try op_contract.checkedMulU64(meta.k_size - 1, meta.dilation);
    if (state_len_u64 > std.math.maxInt(i32)) return error.InvalidShape;
    const state_len: u32 = @intCast(state_len_u64);

    const pf_opt = f.get(.prev_state);
    const tidx = findC4Row(pf_opt != null, meta.k_size) orelse return error.InvalidShape;
    const gvnf = f.get(.gvn) orelse return error.InvalidShape;
    const sgvf = f.get(.stream_gv) orelse return error.InvalidShape;
    const cwf = f.get(.conv_w) orelse return error.InvalidShape;
    const of = f.get(.out) orelse return error.InvalidShape;
    const nsf = f.get(.new_state) orelse return error.InvalidShape;

    const batch = try op_contract.checkedPosDimU32(gvnf.shape[0]);
    const seq_len = try op_contract.checkedPosDimU32(gvnf.shape[1]);
    const c_tot = try op_contract.checkedPosDimU32(gvnf.shape[2]);
    if (c_tot < 4 or (c_tot % 4) != 0 or seq_len < state_len or batch > 65535) return error.InvalidShape;
    const tile_span = try op_contract.checkedMulU64(T_TILE, meta.dilation);
    const n_blk = (@as(u64, seq_len) + tile_span - 1) / tile_span;
    if (try op_contract.checkedMulU64(meta.dilation, n_blk) > std.math.maxInt(u32)) return error.InvalidShape;

    for ([_]op_contract.ArgFacts{ sgvf, of }) |af| {
        if (try op_contract.checkedPosDimU32(af.shape[0]) != batch or
            try op_contract.checkedPosDimU32(af.shape[1]) != seq_len or
            try op_contract.checkedPosDimU32(af.shape[2]) != c_tot) return error.InvalidShape;
    }
    if (try op_contract.checkedPosDimU32(nsf.shape[0]) != batch or
        try op_contract.checkedPosDimU32(nsf.shape[1]) != state_len or
        try op_contract.checkedPosDimU32(nsf.shape[2]) != c_tot) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(cwf.shape[0]) != c_tot or
        try op_contract.checkedPosDimU32(cwf.shape[1]) != meta.k_size) return error.InvalidShape;
    if (cwf.ndim == 3 and cwf.shape[2] != 1) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(gvnf, 8) or !op_contract.isByteOffsetAligned(sgvf, 8) or
        !op_contract.isByteOffsetAligned(cwf, 2) or !op_contract.isByteOffsetAligned(of, 8) or
        !op_contract.isByteOffsetAligned(nsf, 8)) return error.InvalidShape;

    const st_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(batch, state_len), c_tot);
    var prev_elems: u64 = 0;
    if (pf_opt) |pf| {
        if (try op_contract.checkedPosDimU32(pf.shape[0]) != batch or
            try op_contract.checkedPosDimU32(pf.shape[1]) != state_len or
            try op_contract.checkedPosDimU32(pf.shape[2]) != c_tot) return error.InvalidShape;
        if (!op_contract.isByteOffsetAligned(pf, 8)) return error.InvalidShape;
        prev_elems = st_elems;
    }

    const bs_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(batch, seq_len), c_tot);
    return .{
        .dims = .{ .batch = batch, .seq_len = seq_len, .c_tot = c_tot, .state_len = state_len, .k_size = meta.k_size, .dilation = meta.dilation, .has_prev = pf_opt != null, .table_idx = tidx },
        .elems = .init(.{
            .prev_state = prev_elems, .gvn = bs_elems, .stream_gv = bs_elems,
            .conv_w = try op_contract.checkedMulU64(c_tot, meta.k_size),
            .out = bs_elems, .new_state = st_elems,
        }),
    };
}

pub fn encodePleDilatedConvV2WithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: PleDilatedConvV2Spec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(C4Arg) = .init(.{
        .prev_state = if (spec.prev_state) |t| t.facts() else null,
        .gvn = spec.gvn.facts(), .stream_gv = spec.stream_gv.facts(), .conv_w = spec.conv_w.facts(),
        .out = spec.out.facts(), .new_state = spec.new_state.facts(),
    });
    const v = try op_contract.validate(&C4_CONTRACT, .metal, &facts, .{ .k_size = spec.k_size, .dilation = spec.dilation });
    const d = v.dims;
    const row = C4_TABLE[d.table_idx];
    if (pso.kernel_id != op_contract.kernelId(row.bundle.fn_name_z)) return error.UnvalidatedDispatch;
    if (pso.simd_width != 32 or pso.max_tg_threads < TG_THREADS) return error.OccupancyFloorFailed;

    const p = graphs.PleExtSeqLenParams{ .seq_len = d.seq_len };
    const grid = c4Grid(d.c_tot, d.seq_len, d.dilation, d.batch);
    const tg = [3]u32{ TG_THREADS, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    if (d.has_prev) {
        try enc.setTensorReadOnly(spec.gvn, C4_P_SLOTS.gvn);
        try enc.setTensorReadOnly(spec.stream_gv, C4_P_SLOTS.stream_gv);
        try enc.setTensorReadOnly(spec.conv_w, C4_P_SLOTS.conv_w);
        try enc.setTensorReadOnly(spec.prev_state.?, C4_P_SLOTS.prev_state);
        try enc.setTensor(spec.out, C4_P_SLOTS.out);
        try enc.setTensor(spec.new_state, C4_P_SLOTS.new_state);
        try enc.setValue(graphs.PleExtSeqLenParams, &p, C4_P_SLOTS.params);
    } else {
        try enc.setTensorReadOnly(spec.gvn, C4_NP_SLOTS.gvn);
        try enc.setTensorReadOnly(spec.stream_gv, C4_NP_SLOTS.stream_gv);
        try enc.setTensorReadOnly(spec.conv_w, C4_NP_SLOTS.conv_w);
        try enc.setTensor(spec.out, C4_NP_SLOTS.out);
        try enc.setTensor(spec.new_state, C4_NP_SLOTS.new_state);
        try enc.setValue(graphs.PleExtSeqLenParams, &p, C4_NP_SLOTS.params);
    }
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(row.bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = 0 },
    };
}

pub fn encodePleDilatedConvV2(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: PleDilatedConvV2Spec,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(C4Arg) = .init(.{
        .prev_state = if (spec.prev_state) |t| t.facts() else null,
        .gvn = spec.gvn.facts(), .stream_gv = spec.stream_gv.facts(), .conv_w = spec.conv_w.facts(),
        .out = spec.out.facts(), .new_state = spec.new_state.facts(),
    });
    const v = try op_contract.validate(&C4_CONTRACT, .metal, &facts, .{ .k_size = spec.k_size, .dilation = spec.dilation });
    const d = v.dims;
    var fc: qs.FnConstants = .{};
    try fc.putInt32(3, @intCast(d.c_tot));
    try fc.putInt32(4, @intCast(d.state_len));
    try fc.putInt32(5, @intCast(d.k_size));
    try fc.putInt32(6, @intCast(d.dilation));
    const row = C4_TABLE[d.table_idx];
    const target = row.bundle.sourceFor(dev.vt.kind) orelse return error.UnsupportedOperation;
    const pso = try cache.getOrCompileStaticFc(dev, target.lang, target.src, row.bundle.fn_name_z, row.bundle.math_mode, &fc);
    return encodePleDilatedConvV2WithPso(enc, pso, spec);
}

// =============================================================================
// 5. PLE Mode 6 CommitBatch (`ple_ext_c6_*`)
// =============================================================================

pub const PleCommitBatchSpec = struct {
    prev_conv: ?Tensor = null, // [state_cap, STATE_LEN, C_TOT] bf16
    gvn: Tensor, // [B, W_LEN, C_TOT] bf16
    path_lens: Tensor, // [B] i32
    row_map: ?Tensor = null, // [B] i32
    next_conv: Tensor, // [state_cap, STATE_LEN, C_TOT] bf16
    path_pack: bool = false,
};

pub const C6Row = struct {
    id: []const u8,
    has_prev: bool,
    has_map: bool,
    path_pack: bool,
    bundle: qs.KernelBundle,
};

pub const C6_TABLE = [_]C6Row{
    .{ .id = "ple_ext_c6_np_nm_lin", .has_prev = false, .has_map = false, .path_pack = false, .bundle = bundleFor("ple_ext_c6_np_nm_lin") },
    .{ .id = "ple_ext_c6_p_nm_lin", .has_prev = true, .has_map = false, .path_pack = false, .bundle = bundleFor("ple_ext_c6_p_nm_lin") },
    .{ .id = "ple_ext_c6_np_m_lin", .has_prev = false, .has_map = true, .path_pack = false, .bundle = bundleFor("ple_ext_c6_np_m_lin") },
    .{ .id = "ple_ext_c6_p_m_lin", .has_prev = true, .has_map = true, .path_pack = false, .bundle = bundleFor("ple_ext_c6_p_m_lin") },
    .{ .id = "ple_ext_c6_np_nm_pack", .has_prev = false, .has_map = false, .path_pack = true, .bundle = bundleFor("ple_ext_c6_np_nm_pack") },
    .{ .id = "ple_ext_c6_p_nm_pack", .has_prev = true, .has_map = false, .path_pack = true, .bundle = bundleFor("ple_ext_c6_p_nm_pack") },
    .{ .id = "ple_ext_c6_np_m_pack", .has_prev = false, .has_map = true, .path_pack = true, .bundle = bundleFor("ple_ext_c6_np_m_pack") },
    .{ .id = "ple_ext_c6_p_m_pack", .has_prev = true, .has_map = true, .path_pack = true, .bundle = bundleFor("ple_ext_c6_p_m_pack") },
};

const C6_ROOTS = [_]fusion.tree.Root{
    graphs.graph_ple_c6_np_nm_lin.single, graphs.graph_ple_c6_p_nm_lin.single,
    graphs.graph_ple_c6_np_m_lin.single, graphs.graph_ple_c6_p_m_lin.single,
    graphs.graph_ple_c6_np_nm_pack.single, graphs.graph_ple_c6_p_nm_pack.single,
    graphs.graph_ple_c6_np_m_pack.single, graphs.graph_ple_c6_p_m_pack.single,
};

pub fn c6Grid(c_tot: u32, state_len: u32, batch: u32) [3]u32 {
    // Matches v1 src/qwen4/ple.zig:595: (ceil((c_tot/4)/256), state_len, batch)
    const n_c4 = c_tot / 4;
    return .{ (n_c4 + 255) / 256, state_len, batch };
}

fn findC6Row(has_prev: bool, has_map: bool, path_pack: bool) ?usize {
    for (C6_TABLE, 0..) |row, idx| {
        if (row.has_prev == has_prev and row.has_map == has_map and row.path_pack == path_pack) return idx;
    }
    return null;
}

pub const C6Arg = enum(u8) { prev_conv, gvn, path_lens, row_map, next_conv };
pub const C6Meta = struct { path_pack: bool };
const C6Dims = struct { batch: u32, state_cap: u32, w_len: u32, state_len: u32, c_tot: u32, table_idx: usize };
const C6_KERNELS = kernelsFrom(C6Row, &C6_TABLE);

pub const C6_CONTRACT: op_contract.OpContract(C6Arg, Route, C6Meta, C6Dims) = .{
    .args = .init(.{
        .prev_conv = argSpec(.buffer_ro, false, op_contract.Rank.exact(3), op_contract.DTypeSet.only(.bfloat16)),
        .gvn = argSpec(.buffer_ro, true, op_contract.Rank.exact(3), op_contract.DTypeSet.only(.bfloat16)),
        .path_lens = argSpec(.buffer_ro, true, op_contract.Rank.exact(1), op_contract.DTypeSet.only(.int32)),
        .row_map = argSpec(.buffer_ro, false, op_contract.Rank.exact(1), op_contract.DTypeSet.only(.int32)),
        .next_conv = argSpec(.buffer_wo, true, op_contract.Rank.exact(3), op_contract.DTypeSet.only(.bfloat16)),
    }),
    .kernels = .init(.{ .metal = &C6_KERNELS }),
    .dims = checkC6,
};

fn checkC6(f: *const op_contract.Facts(C6Arg), meta: C6Meta) op_contract.Error!op_contract.Need(C6Arg, C6Dims) {
    const pf_opt = f.get(.prev_conv);
    const rmf_opt = f.get(.row_map);
    const tidx = findC6Row(pf_opt != null, rmf_opt != null, meta.path_pack) orelse return error.InvalidShape;

    const gvnf = f.get(.gvn) orelse return error.InvalidShape;
    const plf = f.get(.path_lens) orelse return error.InvalidShape;
    const ncf = f.get(.next_conv) orelse return error.InvalidShape;

    const batch = try op_contract.checkedPosDimU32(gvnf.shape[0]);
    const w_len = try op_contract.checkedPosDimU32(gvnf.shape[1]);
    const c_tot = try op_contract.checkedPosDimU32(gvnf.shape[2]);
    const state_cap = try op_contract.checkedPosDimU32(ncf.shape[0]);
    const state_len = try op_contract.checkedPosDimU32(ncf.shape[1]);
    if (c_tot < 4 or (c_tot % 4) != 0 or state_len < 1 or state_len > 64) return error.InvalidShape;
    if (state_cap < 1 or state_cap > 256 or batch > state_cap) return error.InvalidShape;
    if (rmf_opt == null and state_cap != batch) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(ncf.shape[2]) != c_tot) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(plf.shape[0]) != batch) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(gvnf, 8) or !op_contract.isByteOffsetAligned(plf, 4) or
        !op_contract.isByteOffsetAligned(ncf, 8)) return error.InvalidShape;

    const st_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(state_cap, state_len), c_tot);
    var prev_elems: u64 = 0;
    if (pf_opt) |pf| {
        if (try op_contract.checkedPosDimU32(pf.shape[0]) != state_cap or
            try op_contract.checkedPosDimU32(pf.shape[1]) != state_len or
            try op_contract.checkedPosDimU32(pf.shape[2]) != c_tot) return error.InvalidShape;
        if (!op_contract.isByteOffsetAligned(pf, 8)) return error.InvalidShape;
        prev_elems = st_elems;
    }
    var rm_elems: u64 = 0;
    if (rmf_opt) |rmf| {
        if (try op_contract.checkedPosDimU32(rmf.shape[0]) != batch or !op_contract.isByteOffsetAligned(rmf, 4)) return error.InvalidShape;
        rm_elems = batch;
    }

    return .{
        .dims = .{ .batch = batch, .state_cap = state_cap, .w_len = w_len, .state_len = state_len, .c_tot = c_tot, .table_idx = tidx },
        .elems = .init(.{
            .prev_conv = prev_elems,
            .gvn = try op_contract.checkedMulU64(try op_contract.checkedMulU64(batch, w_len), c_tot),
            .path_lens = batch,
            .row_map = rm_elems,
            .next_conv = st_elems,
        }),
    };
}

fn bindC6Variant(comptime idx: usize, enc: *qs.Encoder, spec: PleCommitBatchSpec, p: *const graphs.PleExtWLenParams) DispatchError!void {
    const root = C6_ROOTS[idx];
    try enc.setTensorReadOnly(spec.gvn, comptime common.bufSlot(root, "gvn"));
    try enc.setTensorReadOnly(spec.path_lens, comptime common.bufSlot(root, "path_lens"));
    if (comptime C6_TABLE[idx].has_prev) try enc.setTensorReadOnly(spec.prev_conv.?, comptime common.bufSlot(root, "prev_conv"));
    if (comptime C6_TABLE[idx].has_map) try enc.setTensorReadOnly(spec.row_map.?, comptime common.bufSlot(root, "row_map"));
    try enc.setTensor(spec.next_conv, comptime common.bufSlot(root, "next_conv"));
    try enc.setValue(graphs.PleExtWLenParams, p, comptime common.paramsSlot(root));
}

pub fn encodePleCommitBatchWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: PleCommitBatchSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(C6Arg) = .init(.{
        .prev_conv = if (spec.prev_conv) |t| t.facts() else null,
        .gvn = spec.gvn.facts(), .path_lens = spec.path_lens.facts(),
        .row_map = if (spec.row_map) |t| t.facts() else null,
        .next_conv = spec.next_conv.facts(),
    });
    const v = try op_contract.validate(&C6_CONTRACT, .metal, &facts, .{ .path_pack = spec.path_pack });
    const d = v.dims;
    const row = C6_TABLE[d.table_idx];
    if (pso.kernel_id != op_contract.kernelId(row.bundle.fn_name_z)) return error.UnvalidatedDispatch;
    if (pso.simd_width != 32 or pso.max_tg_threads < TG_THREADS) return error.OccupancyFloorFailed;

    const p = graphs.PleExtWLenParams{ .w_len = d.w_len };
    const grid = c6Grid(d.c_tot, d.state_len, d.batch);
    const tg = [3]u32{ TG_THREADS, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    switch (d.table_idx) {
        0 => try bindC6Variant(0, enc, spec, &p),
        1 => try bindC6Variant(1, enc, spec, &p),
        2 => try bindC6Variant(2, enc, spec, &p),
        3 => try bindC6Variant(3, enc, spec, &p),
        4 => try bindC6Variant(4, enc, spec, &p),
        5 => try bindC6Variant(5, enc, spec, &p),
        6 => try bindC6Variant(6, enc, spec, &p),
        7 => try bindC6Variant(7, enc, spec, &p),
        else => unreachable,
    }
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(row.bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = 0 },
    };
}

pub fn encodePleCommitBatch(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: PleCommitBatchSpec,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(C6Arg) = .init(.{
        .prev_conv = if (spec.prev_conv) |t| t.facts() else null,
        .gvn = spec.gvn.facts(), .path_lens = spec.path_lens.facts(),
        .row_map = if (spec.row_map) |t| t.facts() else null,
        .next_conv = spec.next_conv.facts(),
    });
    const v = try op_contract.validate(&C6_CONTRACT, .metal, &facts, .{ .path_pack = spec.path_pack });
    const d = v.dims;
    var fc: qs.FnConstants = .{};
    try fc.putInt32(3, @intCast(d.c_tot));
    try fc.putInt32(4, @intCast(d.state_len));
    const row = C6_TABLE[d.table_idx];
    const target = row.bundle.sourceFor(dev.vt.kind) orelse return error.UnsupportedOperation;
    const pso = try cache.getOrCompileStaticFc(dev, target.lang, target.src, row.bundle.fn_name_z, row.bundle.math_mode, &fc);
    return encodePleCommitBatchWithPso(enc, pso, spec);
}

// ── Comptime table completeness & slot-equality invariants ──
comptime {
    @setEvalBranchQuota(300_000);
    if (GN_SEP_TABLE.len + GN_V2_TABLE.len + C2_TABLE.len + C4_TABLE.len + C6_TABLE.len != graphs.GRAPHS.len) {
        @compileError("ple_ext dispatch tables do not cover all registered ple_ext_graphs.GRAPHS");
    }
    for (GN_SEP_ROOTS) |root| {
        if (common.bufSlot(root, "key_in") != GN_SEP_SLOTS.key_in or
            common.bufSlot(root, "val_in") != GN_SEP_SLOTS.val_in or
            common.bufSlot(root, "stream_in") != GN_SEP_SLOTS.stream_in or
            common.bufSlot(root, "norm_key") != GN_SEP_SLOTS.norm_key or
            common.bufSlot(root, "norm_query") != GN_SEP_SLOTS.norm_query or
            common.bufSlot(root, "norm_conv") != GN_SEP_SLOTS.norm_conv or
            common.bufSlot(root, "gv") != GN_SEP_SLOTS.gv or
            common.bufSlot(root, "gvn") != GN_SEP_SLOTS.gvn or
            common.paramsSlot(root) != GN_SEP_SLOTS.params)
            @compileError("GN_SEP ABI slot mismatch");
    }
    for (GN_V2_NW_ROOTS) |root| {
        if (common.bufSlot(root, "j_out") != GN_V2_NW_SLOTS.j_out or
            common.bufSlot(root, "stream_in") != GN_V2_NW_SLOTS.stream_in or
            common.bufSlot(root, "norm_key") != GN_V2_NW_SLOTS.norm_key or
            common.bufSlot(root, "norm_query") != GN_V2_NW_SLOTS.norm_query or
            common.bufSlot(root, "norm_conv") != GN_V2_NW_SLOTS.norm_conv or
            common.bufSlot(root, "stream_gv") != GN_V2_NW_SLOTS.stream_gv or
            common.bufSlot(root, "gvn") != GN_V2_NW_SLOTS.gvn or
            common.paramsSlot(root) != GN_V2_NW_SLOTS.params)
            @compileError("GN_V2_NW ABI slot mismatch");
    }
    for (GN_V2_WR_ROOTS) |root| {
        if (common.bufSlot(root, "j_out") != GN_V2_WR_SLOTS.j_out or
            common.bufSlot(root, "stream_in") != GN_V2_WR_SLOTS.stream_in or
            common.bufSlot(root, "norm_key") != GN_V2_WR_SLOTS.norm_key or
            common.bufSlot(root, "norm_query") != GN_V2_WR_SLOTS.norm_query or
            common.bufSlot(root, "norm_conv") != GN_V2_WR_SLOTS.norm_conv or
            common.bufSlot(root, "prev_out") != GN_V2_WR_SLOTS.prev_out or
            common.bufSlot(root, "prev_inj") != GN_V2_WR_SLOTS.prev_inj or
            common.bufSlot(root, "stream_gv") != GN_V2_WR_SLOTS.stream_gv or
            common.bufSlot(root, "gvn") != GN_V2_WR_SLOTS.gvn or
            common.paramsSlot(root) != GN_V2_WR_SLOTS.params)
            @compileError("GN_V2_WR ABI slot mismatch");
    }
    for (C4_NP_ROOTS) |root| {
        if (common.bufSlot(root, "gvn") != C4_NP_SLOTS.gvn or
            common.bufSlot(root, "stream_gv") != C4_NP_SLOTS.stream_gv or
            common.bufSlot(root, "conv_w") != C4_NP_SLOTS.conv_w or
            common.bufSlot(root, "out") != C4_NP_SLOTS.out or
            common.bufSlot(root, "new_state") != C4_NP_SLOTS.new_state or
            common.paramsSlot(root) != C4_NP_SLOTS.params)
            @compileError("C4_NP ABI slot mismatch");
    }
    for (C4_P_ROOTS) |root| {
        if (common.bufSlot(root, "gvn") != C4_P_SLOTS.gvn or
            common.bufSlot(root, "stream_gv") != C4_P_SLOTS.stream_gv or
            common.bufSlot(root, "conv_w") != C4_P_SLOTS.conv_w or
            common.bufSlot(root, "prev_state") != C4_P_SLOTS.prev_state or
            common.bufSlot(root, "out") != C4_P_SLOTS.out or
            common.bufSlot(root, "new_state") != C4_P_SLOTS.new_state or
            common.paramsSlot(root) != C4_P_SLOTS.params)
            @compileError("C4_P ABI slot mismatch");
    }
}

fn fakeFacts(shape: []const usize, dtype: op_contract.DType, buf_id: usize, byte_offset: u64) op_contract.ArgFacts {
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
    return .{ .dtype = dtype, .ndim = @intCast(shape.len), .shape = sh, .strides = st, .buffer_id = buf_id, .byte_offset = byte_offset };
}

test "ple_ext: table-driven contracts, grids, h%256, prev_state batch, and c6 state_cap != batch" {
    try std.testing.expectEqual([3]u32{ 4, 3, 1 }, gateNormGrid(4, 3));

    // GateNorm refuses h%256 != 0 and h > 4096
    const gn_bad_h: op_contract.Facts(GnSepArg) = .init(.{
        .key_in = fakeFacts(&.{ 2, 4 * 300 }, .bfloat16, 1, 0),
        .val_in = fakeFacts(&.{ 2, 300 }, .bfloat16, 2, 0),
        .stream_in = fakeFacts(&.{ 2, 4 * 300 }, .bfloat16, 3, 0),
        .norm_key = fakeFacts(&.{ 4, 300 }, .bfloat16, 4, 0),
        .norm_query = fakeFacts(&.{ 4, 300 }, .bfloat16, 5, 0),
        .norm_conv = fakeFacts(&.{ 4, 300 }, .bfloat16, 6, 0),
        .gv = fakeFacts(&.{ 2, 4 * 300 }, .bfloat16, 7, 0),
        .gvn = fakeFacts(&.{ 2, 4 * 300 }, .bfloat16, 8, 0),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&GN_SEP_CONTRACT, .metal, &gn_bad_h, .{ .hc = 4, .hidden = 300, .eps = 1e-6 }));

    // C2 without row_map refuses prev_state batch != gvn batch
    const c2_bad_pb: op_contract.Facts(C2Arg) = .init(.{
        .prev_state = fakeFacts(&.{ 5, 9, 256 }, .bfloat16, 1, 0),
        .gvn = fakeFacts(&.{ 3, 2, 256 }, .bfloat16, 2, 0),
        .gv = fakeFacts(&.{ 3, 2, 256 }, .bfloat16, 3, 0),
        .stream_in = fakeFacts(&.{ 3, 2, 256 }, .bfloat16, 4, 0),
        .conv_w = fakeFacts(&.{ 256, 4 }, .bfloat16, 5, 0),
        .row_map = null,
        .lane_modes = null,
        .out = fakeFacts(&.{ 3, 2, 256 }, .bfloat16, 6, 0),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&C2_CONTRACT, .metal, &c2_bad_pb, .{ .k_size = 4, .dilation = 3 }));

    // C6 with row_map accepts state_cap=5 > batch=3
    const c6_map_ok: op_contract.Facts(C6Arg) = .init(.{
        .prev_conv = fakeFacts(&.{ 5, 9, 256 }, .bfloat16, 1, 0),
        .gvn = fakeFacts(&.{ 3, 4, 256 }, .bfloat16, 2, 0),
        .path_lens = fakeFacts(&.{3}, .int32, 3, 0),
        .row_map = fakeFacts(&.{3}, .int32, 4, 0),
        .next_conv = fakeFacts(&.{ 5, 9, 256 }, .bfloat16, 5, 0),
    });
    _ = try op_contract.validate(&C6_CONTRACT, .metal, &c6_map_ok, .{ .path_pack = false });

    // C6 without row_map refuses state_cap != batch
    const c6_nomap_bad: op_contract.Facts(C6Arg) = .init(.{
        .prev_conv = fakeFacts(&.{ 5, 9, 256 }, .bfloat16, 1, 0),
        .gvn = fakeFacts(&.{ 3, 4, 256 }, .bfloat16, 2, 0),
        .path_lens = fakeFacts(&.{3}, .int32, 3, 0),
        .row_map = null,
        .next_conv = fakeFacts(&.{ 5, 9, 256 }, .bfloat16, 5, 0),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&C6_CONTRACT, .metal, &c6_nomap_bad, .{ .path_pack = false }));

    // C2 and C4 refuse dilation overflow / i32 wrap without panicking
    const c2_bad_dil: op_contract.Facts(C2Arg) = .init(.{
        .prev_state = null,
        .gvn = fakeFacts(&.{ 1, 2, 256 }, .bfloat16, 2, 0),
        .gv = fakeFacts(&.{ 1, 2, 256 }, .bfloat16, 3, 0),
        .stream_in = fakeFacts(&.{ 1, 2, 256 }, .bfloat16, 4, 0),
        .conv_w = fakeFacts(&.{ 256, 4 }, .bfloat16, 5, 0),
        .row_map = null,
        .lane_modes = null,
        .out = fakeFacts(&.{ 1, 2, 256 }, .bfloat16, 6, 0),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&C2_CONTRACT, .metal, &c2_bad_dil, .{ .k_size = 4, .dilation = 0x8000_0000 }));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&C2_CONTRACT, .metal, &c2_bad_dil, .{ .k_size = 4, .dilation = 0x4000_0000 }));

    const c4_bad_dil: op_contract.Facts(C4Arg) = .init(.{
        .prev_state = null,
        .gvn = fakeFacts(&.{ 1, 16, 256 }, .bfloat16, 2, 0),
        .stream_gv = fakeFacts(&.{ 1, 16, 256 }, .bfloat16, 3, 0),
        .conv_w = fakeFacts(&.{ 256, 4 }, .bfloat16, 5, 0),
        .out = fakeFacts(&.{ 1, 16, 256 }, .bfloat16, 6, 0),
        .new_state = fakeFacts(&.{ 1, 9, 256 }, .bfloat16, 7, 0),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&C4_CONTRACT, .metal, &c4_bad_dil, .{ .k_size = 4, .dilation = 0x8000_0000 }));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&C4_CONTRACT, .metal, &c4_bad_dil, .{ .k_size = 4, .dilation = 0x4000_0000 }));
}
