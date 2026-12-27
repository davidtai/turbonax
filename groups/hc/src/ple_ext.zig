// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Metal 4.0 `op_contract` dispatchers for shipped-caller extended PLE modes
//! (`src/qwen4/ple.metal` Mode 2 out-only/row-map/fork-tree and Mode 6 batched conv-state
//! commit/path-pack), backed by the single-owner cores in `hc/ple_core.qkh.hpp` and
//! `hc/ple_ext_core.qkh.hpp`.
//!
//! Single-owner per-contract tables (`C2_TABLE`, `C6_TABLE`) cover the 12 shipped-caller
//! graphs (`plugins/qwen4_hint8/src/mtp.zig`) and drive `validate()`, `encode*()`, and the
//! GPU parity gate, with comptime checks verifying 100% coverage of `ple_ext_graphs.GRAPHS`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const gen = @import("turbonax_fusion_generated");
const fc_pipeline = @import("fc_pipeline");
const graphs = @import("ple_ext_graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;
const Tensor = qs.Tensor;

pub const Route = common.Route;
pub const DispatchError = common.DispatchError;
pub const DispatchResult = common.DispatchResult;

const TG_THREADS: u32 = graphs.PLE_EXT_TG_THREADS;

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
// 1. PLE Mode 2 Out-Only / Row-Map / Fork-Tree (`ple_ext_c2_*`, 6 shipped graphs)
// =============================================================================

pub const PleDilatedConvOutOnlySpec = struct {
    prev_state: ?Tensor = null, // [B or cap, STATE_LEN, C_TOT] bf16
    gvn: Tensor, // [B, S, C_TOT] bf16
    gv: Tensor, // [B, S, C_TOT] bf16
    stream_in: Tensor, // [B, S, C_TOT] bf16
    conv_w: Tensor, // [C_TOT, K_SIZE] or [C_TOT, K_SIZE, 1] bf16
    row_map: ?Tensor = null, // [B] i32 (only with prev_state != null)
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
    .{ .id = "ple_ext_c2_p_m_lin", .has_prev = true, .has_map = true, .has_fork = false, .s_max = 65535, .bundle = bundleFor("ple_ext_c2_p_m_lin") },
    .{ .id = "ple_ext_c2_np_nm_fork", .has_prev = false, .has_map = false, .has_fork = true, .s_max = 4, .bundle = bundleFor("ple_ext_c2_np_nm_fork") },
    .{ .id = "ple_ext_c2_p_nm_fork", .has_prev = true, .has_map = false, .has_fork = true, .s_max = 4, .bundle = bundleFor("ple_ext_c2_p_nm_fork") },
    .{ .id = "ple_ext_c2_p_m_fork", .has_prev = true, .has_map = true, .has_fork = true, .s_max = 4, .bundle = bundleFor("ple_ext_c2_p_m_fork") },
};

const C2_ROOTS = [_]fusion.tree.Root{
    graphs.graph_ple_c2_np_nm_lin.single,
    graphs.graph_ple_c2_p_nm_lin.single,
    graphs.graph_ple_c2_p_m_lin.single,
    graphs.graph_ple_c2_np_nm_fork.single,
    graphs.graph_ple_c2_p_nm_fork.single,
    graphs.graph_ple_c2_p_m_fork.single,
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
const C2Dims = struct { batch: u32, p_batch: u32, seq_len: u32, c_tot: u32, state_len: u32, k_size: u32, dilation: u32, table_idx: usize };
const C2_KERNELS = kernelsFrom(C2Row, &C2_TABLE);

/// Host-side validation of `row_map[0..batch]`: every entry must index an in-bounds state row
/// `0 <= r < row_cap` so `PleC2ExtLoaderImpl` / `PleC6LoaderImpl` never read or write OOB.
pub fn validateRowMap(row_map: Tensor, batch: u32, row_cap: u32) op_contract.Error!void {
    const vals = row_map.hostSlice(i32) orelse return error.InvalidShape;
    if (vals.len < batch) return error.InvalidShape;
    for (vals[0..batch]) |r| {
        if (r < 0 or @as(u32, @intCast(r)) >= row_cap) return error.InvalidShape;
    }
}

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
    var p_batch: u32 = 0;
    if (pf_opt) |pf| {
        p_batch = try op_contract.checkedPosDimU32(pf.shape[0]);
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
        .dims = .{ .batch = batch, .p_batch = p_batch, .seq_len = seq_len, .c_tot = c_tot, .state_len = state_len, .k_size = meta.k_size, .dilation = meta.dilation, .table_idx = tidx },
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

fn convFnConstants(c_tot: u32, state_len: u32, k_size: u32, dilation: u32) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putInt32(3, @intCast(c_tot));
    try fc.putInt32(4, @intCast(state_len));
    try fc.putInt32(5, @intCast(k_size));
    try fc.putInt32(6, @intCast(dilation));
    return fc;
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
    if (spec.row_map) |rm| try validateRowMap(rm, d.batch, d.p_batch);
    const row = C2_TABLE[d.table_idx];
    const expected_fc = try convFnConstants(d.c_tot, d.state_len, d.k_size, d.dilation);
    try fc_pipeline.bindChecked(enc, v.ticket(), row.bundle, pso, &expected_fc, TG_THREADS);

    const p = graphs.PleExtSeqLenParams{ .seq_len = d.seq_len };
    const grid = c2Grid(d.c_tot, d.seq_len, d.batch);
    const tg = [3]u32{ TG_THREADS, 1, 1 };
    switch (d.table_idx) {
        0 => try bindC2Variant(0, enc, spec, &p),
        1 => try bindC2Variant(1, enc, spec, &p),
        2 => try bindC2Variant(2, enc, spec, &p),
        3 => try bindC2Variant(3, enc, spec, &p),
        4 => try bindC2Variant(4, enc, spec, &p),
        5 => try bindC2Variant(5, enc, spec, &p),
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
    if (spec.row_map) |rm| try validateRowMap(rm, d.batch, d.p_batch);
    const fc = try convFnConstants(d.c_tot, d.state_len, d.k_size, d.dilation);
    const row = C2_TABLE[d.table_idx];
    const pso = try fc_pipeline.compileStaticFc(dev, cache, row.bundle, &fc);
    return encodePleDilatedConvOutOnlyWithPso(enc, pso, spec);
}

// =============================================================================
// 2. PLE Mode 6 CommitBatch (`ple_ext_c6_*`, 6 shipped graphs)
// =============================================================================

pub const PleCommitBatchSpec = struct {
    prev_conv: ?Tensor = null, // [state_cap, STATE_LEN, C_TOT] bf16
    gvn: Tensor, // [B, W_LEN, C_TOT] bf16
    path_lens: Tensor, // [B] i32
    row_map: ?Tensor = null, // [B] i32 (only with prev_conv != null)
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
    .{ .id = "ple_ext_c6_p_m_lin", .has_prev = true, .has_map = true, .path_pack = false, .bundle = bundleFor("ple_ext_c6_p_m_lin") },
    .{ .id = "ple_ext_c6_np_nm_pack", .has_prev = false, .has_map = false, .path_pack = true, .bundle = bundleFor("ple_ext_c6_np_nm_pack") },
    .{ .id = "ple_ext_c6_p_nm_pack", .has_prev = true, .has_map = false, .path_pack = true, .bundle = bundleFor("ple_ext_c6_p_nm_pack") },
    .{ .id = "ple_ext_c6_p_m_pack", .has_prev = true, .has_map = true, .path_pack = true, .bundle = bundleFor("ple_ext_c6_p_m_pack") },
};

const C6_ROOTS = [_]fusion.tree.Root{
    graphs.graph_ple_c6_np_nm_lin.single,
    graphs.graph_ple_c6_p_nm_lin.single,
    graphs.graph_ple_c6_p_m_lin.single,
    graphs.graph_ple_c6_np_nm_pack.single,
    graphs.graph_ple_c6_p_nm_pack.single,
    graphs.graph_ple_c6_p_m_pack.single,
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

fn commitFnConstants(c_tot: u32, state_len: u32) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putInt32(3, @intCast(c_tot));
    try fc.putInt32(4, @intCast(state_len));
    return fc;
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
    if (spec.row_map) |rm| try validateRowMap(rm, d.batch, d.state_cap);
    const row = C6_TABLE[d.table_idx];
    const expected_fc = try commitFnConstants(d.c_tot, d.state_len);
    try fc_pipeline.bindChecked(enc, v.ticket(), row.bundle, pso, &expected_fc, TG_THREADS);

    const p = graphs.PleExtWLenParams{ .w_len = d.w_len };
    const grid = c6Grid(d.c_tot, d.state_len, d.batch);
    const tg = [3]u32{ TG_THREADS, 1, 1 };
    switch (d.table_idx) {
        0 => try bindC6Variant(0, enc, spec, &p),
        1 => try bindC6Variant(1, enc, spec, &p),
        2 => try bindC6Variant(2, enc, spec, &p),
        3 => try bindC6Variant(3, enc, spec, &p),
        4 => try bindC6Variant(4, enc, spec, &p),
        5 => try bindC6Variant(5, enc, spec, &p),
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
    if (spec.row_map) |rm| try validateRowMap(rm, d.batch, d.state_cap);
    const fc = try commitFnConstants(d.c_tot, d.state_len);
    const row = C6_TABLE[d.table_idx];
    const pso = try fc_pipeline.compileStaticFc(dev, cache, row.bundle, &fc);
    return encodePleCommitBatchWithPso(enc, pso, spec);
}

// ── Comptime table completeness invariant ──
comptime {
    @setEvalBranchQuota(300_000);
    if (C2_TABLE.len + C6_TABLE.len != graphs.GRAPHS.len) {
        @compileError("ple_ext dispatch tables do not cover all registered ple_ext_graphs.GRAPHS");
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

test "ple_ext: table-driven contracts, prev_state batch, c6 state_cap != batch, and dilation overflow" {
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

    // C2 refuses dilation overflow / i32 wrap without panicking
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

    // Host row_map bounds check accepts [0, cap) and refuses negative, == cap, > cap, and null hostSlice.
    var rm_ok = [_]i32{ 4, 0, 2 };
    const t_rm_ok = try Tensor.initContiguous(@ptrFromInt(0x1000), 0, @ptrCast(&rm_ok), &.{3}, .int32);
    try validateRowMap(t_rm_ok, 3, 5);

    var rm_neg = [_]i32{ 0, -1, 2 };
    const t_rm_neg = try Tensor.initContiguous(@ptrFromInt(0x1000), 0, @ptrCast(&rm_neg), &.{3}, .int32);
    try std.testing.expectError(error.InvalidShape, validateRowMap(t_rm_neg, 3, 5));

    var rm_eq = [_]i32{ 0, 5, 2 };
    const t_rm_eq = try Tensor.initContiguous(@ptrFromInt(0x1000), 0, @ptrCast(&rm_eq), &.{3}, .int32);
    try std.testing.expectError(error.InvalidShape, validateRowMap(t_rm_eq, 3, 5));

    var rm_hi = [_]i32{ 0, 99, 2 };
    const t_rm_hi = try Tensor.initContiguous(@ptrFromInt(0x1000), 0, @ptrCast(&rm_hi), &.{3}, .int32);
    try std.testing.expectError(error.InvalidShape, validateRowMap(t_rm_hi, 3, 5));

    const t_rm_null = try Tensor.initContiguous(@ptrFromInt(0x1000), 0, null, &.{3}, .int32);
    try std.testing.expectError(error.InvalidShape, validateRowMap(t_rm_null, 3, 5));
}
