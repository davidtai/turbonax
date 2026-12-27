// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver `op_contract` runtime dispatch for Unified Hyper-Connections
//! (`HcL1UnifiedCore` + `HcL2UnifiedCore`, `BM = 1..8`, `grid.z == 1`) across served formats
//! (`HINT8-B256F`, `HINT4L-G16`, `AffineQ8G64`).
//!
//! All static Metal function-constant pipelines (`tnx_fc_hc_unified_rows` slot 0 = `m_rows` in
//! `1..8`) compile and bind strictly through `@import("fc_pipeline")` (`turbonax#188`).
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Callers MUST issue
//! `enc.memoryBarrierBuffers()` before calling `encodeHcL1Unified` when inputs were written
//! earlier in the same encoder, and again between `encodeHcL1Unified` and `encodeHcL2Unified`.

const std = @import("std");
const qs = @import("quicksilver");
// Move-C layout rule: all `quickgroup_fusion` imports grouped in one place.
const fusion = @import("quickgroup_fusion");
const gen = @import("turbonax_fusion_generated");
const fc_pipeline = @import("fc_pipeline");
const ugraphs = @import("unified_graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;
const Tensor = qs.Tensor;

pub const Route = common.Route;
pub const DispatchError = common.DispatchError;
pub const DispatchResult = common.DispatchResult;
pub const HcQuant = ugraphs.HcQuant;

pub const SIMD_WIDTH: u32 = 32;
pub const TG_THREADS: u32 = ugraphs.TG_THREADS; // 256
pub const SUPPORTED_HC: u32 = ugraphs.SUPPORTED_HC; // 4
pub const SUPPORTED_HIDDEN: u32 = ugraphs.SUPPORTED_HIDDEN; // 2048
pub const SUPPORTED_K: u32 = ugraphs.SUPPORTED_K; // 8192
pub const SUPPORTED_N_DOWN: u32 = ugraphs.SUPPORTED_N_DOWN; // 256
pub const MAX_M_ROWS: u32 = ugraphs.MAX_BM; // 8 (Rule 2: strictly 1..8)

fn bundleFor(comptime id: []const u8) qs.KernelBundle {
    return .{
        .fn_name_z = @field(gen, id ++ "_metal_fn"),
        .msl_source = @field(gen, id ++ "_metal_msl"),
        .math_mode = @field(gen, id ++ "_metal_math_mode"),
    };
}

fn roArg(rank: op_contract.Rank, dtypes: op_contract.DTypeSet, req: bool) op_contract.ArgContract(Route) {
    return .{
        .role = .buffer_ro,
        .required = req,
        .rank = rank,
        .dtypes = dtypes,
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    };
}

fn woArg(rank: op_contract.Rank, dtypes: op_contract.DTypeSet, req: bool) op_contract.ArgContract(Route) {
    return .{
        .role = .buffer_wo,
        .required = req,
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

pub fn buildRowsFnConstants(m_rows: u32) DispatchError!qs.FnConstants {
    if (m_rows == 0 or m_rows > MAX_M_ROWS) return error.InvalidShape;
    var fc: qs.FnConstants = .none;
    try fc.putInt32(ugraphs.FC_SLOT_ROWS, @intCast(m_rows));
    return fc;
}

pub const L1Schedule = struct {
    row_groups: u32,
    rows_per_tg: u32,
    rps: u32,
    grid: [3]u32,
    tg: [3]u32,

    pub fn totalTgs(self: L1Schedule) u32 {
        return self.grid[0] * self.grid[1] * self.grid[2];
    }
};

pub fn l1Schedule(quant: HcQuant, with_inj: bool, m_rows: u32) L1Schedule {
    switch (quant) {
        .hint8 => {
            if (m_rows <= 4) {
                return .{
                    .row_groups = 1,
                    .rows_per_tg = m_rows,
                    .rps = 1,
                    .grid = .{ ugraphs.L1_HINT_TGS, 1, 1 },
                    .tg = .{ TG_THREADS, 1, 1 },
                };
            }
            return .{
                .row_groups = m_rows,
                .rows_per_tg = 1,
                .rps = 1,
                .grid = .{ m_rows, ugraphs.L1_HINT_TGS, 1 },
                .tg = .{ TG_THREADS, 1, 1 },
            };
        },
        .hint4l => {
            if (m_rows <= 2) {
                return .{
                    .row_groups = 1,
                    .rows_per_tg = m_rows,
                    .rps = 1,
                    .grid = .{ ugraphs.L1_HINT_TGS, 1, 1 },
                    .tg = .{ TG_THREADS, 1, 1 },
                };
            }
            return .{
                .row_groups = m_rows,
                .rows_per_tg = 1,
                .rps = 1,
                .grid = .{ m_rows, ugraphs.L1_HINT_TGS, 1 },
                .tg = .{ TG_THREADS, 1, 1 },
            };
        },
        .q8g64 => {
            if (m_rows <= 2) {
                const gx: u32 = if (with_inj) ugraphs.L1_AFFINE_INJ_TGS else ugraphs.L1_AFFINE_NOINJ_TGS;
                return .{
                    .row_groups = 1,
                    .rows_per_tg = m_rows,
                    .rps = 1,
                    .grid = .{ gx, 1, 1 },
                    .tg = .{ TG_THREADS, 1, 1 },
                };
            }
            const rps: u32 = if (m_rows == 3) 2 else 4;
            const ndg: u32 = SUPPORTED_N_DOWN / (8 * rps);
            const gy: u32 = SUPPORTED_HC * (ndg + @intFromBool(with_inj));
            return .{
                .row_groups = m_rows,
                .rows_per_tg = 1,
                .rps = rps,
                .grid = .{ 1, gy, m_rows },
                .tg = .{ TG_THREADS, 1, 1 },
            };
        },
    }
}

pub const L2Schedule = struct {
    no: u32,
    grid: [3]u32,
    tg: [3]u32,
    smem_bytes: u32,

    pub fn totalTgs(self: L2Schedule) u32 {
        return self.grid[0] * self.grid[1] * self.grid[2];
    }
};

pub fn l2Schedule(quant: HcQuant, m_rows: u32) L2Schedule {
    switch (quant) {
        .hint8, .hint4l => return .{
            .no = 0,
            .grid = .{ ugraphs.L2_ID_TGS, 1, 1 },
            .tg = .{ TG_THREADS, 1, 1 },
            .smem_bytes = ugraphs.L2_ID_SMEM_BYTES,
        },
        .q8g64 => {
            const no: u32 = if (m_rows <= 1) 32 else if (m_rows <= 3) 64 else 128;
            return .{
                .no = no,
                .grid = .{ 1, SUPPORTED_K / no, m_rows },
                .tg = .{ ugraphs.L2_AFFINE_TG_THREADS, 1, 1 },
                .smem_bytes = ugraphs.L2_AFFINE_SMEM_BYTES,
            };
        },
    }
}

pub fn buildL1FnConstants(quant: HcQuant, m_rows: u32) DispatchError!qs.FnConstants {
    if (m_rows == 0 or m_rows > MAX_M_ROWS) return error.InvalidShape;
    const sched = l1Schedule(quant, true, m_rows);
    var fc: qs.FnConstants = .none;
    try fc.putInt32(ugraphs.FC_SLOT_ROWS, @intCast(sched.rows_per_tg));
    switch (quant) {
        .hint8, .hint4l => try fc.putInt32(ugraphs.FC_SLOT_ROW_PAR, @intCast(@intFromBool(sched.row_groups > 1))),
        .q8g64 => try fc.putInt32(ugraphs.FC_SLOT_RPS, @intCast(sched.rps)),
    }
    return fc;
}

pub fn buildL2FnConstants(quant: HcQuant, m_rows: u32) DispatchError!qs.FnConstants {
    if (m_rows == 0 or m_rows > MAX_M_ROWS) return error.InvalidShape;
    const sched = l2Schedule(quant, m_rows);
    var fc: qs.FnConstants = .none;
    switch (quant) {
        .hint8, .hint4l => try fc.putInt32(ugraphs.FC_SLOT_ROWS, @intCast(m_rows)),
        .q8g64 => try fc.putInt32(ugraphs.FC_SLOT_NO, @intCast(sched.no)),
    }
    return fc;
}

fn parseStreamRows(f: op_contract.ArgFacts) op_contract.Error!u32 {
    if (f.ndim == 2) {
        if (f.shape[1] != SUPPORTED_K) return error.InvalidShape;
        return op_contract.checkedPosDimU32(f.shape[0]);
    } else if (f.ndim == 3) {
        if (f.shape[0] == 1 and f.shape[2] == SUPPORTED_K) {
            return op_contract.checkedPosDimU32(f.shape[1]);
        }
        if (f.shape[1] == SUPPORTED_HC and f.shape[2] == SUPPORTED_HIDDEN) {
            return op_contract.checkedPosDimU32(f.shape[0]);
        }
    } else if (f.ndim == 4) {
        if (f.shape[0] == 1 and f.shape[2] == SUPPORTED_HC and f.shape[3] == SUPPORTED_HIDDEN) {
            return op_contract.checkedPosDimU32(f.shape[1]);
        }
    }
    return error.InvalidShape;
}

fn checkPrevOutShape(f: op_contract.ArgFacts, m: u32) op_contract.Error!void {
    const m_i: i32 = @intCast(m);
    if (f.ndim == 2) {
        if (f.shape[0] != m_i or f.shape[1] != SUPPORTED_HIDDEN) return error.InvalidShape;
    } else if (f.ndim == 3) {
        if (f.shape[0] != 1 or f.shape[1] != m_i or f.shape[2] != SUPPORTED_HIDDEN) return error.InvalidShape;
    } else return error.InvalidShape;
}

fn checkInjVecShape(f: op_contract.ArgFacts, m: u32) op_contract.Error!void {
    const m_i: i32 = @intCast(m);
    if (f.ndim == 1) {
        if (m != 1 or f.shape[0] != SUPPORTED_HC) return error.InvalidShape;
    } else if (f.ndim == 2) {
        if (f.shape[0] != m_i or f.shape[1] != SUPPORTED_HC) return error.InvalidShape;
    } else if (f.ndim == 3) {
        if (f.shape[0] != 1 or f.shape[1] != m_i or f.shape[2] != SUPPORTED_HC) return error.InvalidShape;
    } else if (f.ndim == 4) {
        if (f.shape[0] != 1 or f.shape[1] != m_i or f.shape[2] != SUPPORTED_HC or f.shape[3] != 1) return error.InvalidShape;
    } else return error.InvalidShape;
}

// =============================================================================
// 1. Unified L1 Dispatcher (`HcL1UnifiedCore`, 12 graphs, `BM = 1..8`, `grid.z == 1`)
// =============================================================================

pub const HcL1UnifiedSpec = struct {
    quant: HcQuant,
    /// Residual streams `[1, M, 8192]`, `[M, 8192]`, `[M, 4, 2048]`, or `[1, M, 4, 2048]`, BF16.
    h_in: Tensor,
    /// Per-stream RMSNorm weights `[4, 2048]` or `[8192]`, BF16.
    norm_w: Tensor,
    /// Down weights:
    ///   - `.hint8`:  `[256, 8192]` I8
    ///   - `.hint4l`: `[256, 4096]` U8
    ///   - `.q8g64`:  `[256, 2048]` U32
    down_w: Tensor,
    /// HINT4L-G16 micro-scales `[256, 32]` U64 (required iff `.hint4l`).
    down_m: ?Tensor = null,
    /// Down scales: `[32, 256]` F32 (`.hint8`/`.hint4l`) or `[256, 128]` BF16 (`.q8g64`).
    down_s: Tensor,
    /// Affine G64 down biases `[256, 128]` BF16 (required iff `.q8g64`).
    down_b: ?Tensor = null,
    /// Optional branch-inject weights: `[8192, 4]` BF16 (`.hint8`/`.hint4l`) or `[4, 2048]` U32 (`.q8g64`).
    inj_w: ?Tensor = null,
    /// Optional affine G64 inject scales `[4, 128]` BF16 (`.q8g64` with inject only).
    inj_s: ?Tensor = null,
    /// Optional affine G64 inject biases `[4, 128]` BF16 (`.q8g64` with inject only).
    inj_b: ?Tensor = null,
    /// Optional deferred previous branch output `[M, 2048]` or `[1, M, 2048]`, BF16.
    prev_out: ?Tensor = null,
    /// Optional deferred previous inject gate `[M, 4]` / `[1, M, 4, 1]` / `[4]` (M==1), BF16.
    prev_inj: ?Tensor = null,
    /// Optional updated residual streams (required iff `prev_out != null`), non-aliasing.
    h_next: ?Tensor = null,
    /// Normalized streams output (`n4` / `xn`), BF16, non-aliasing.
    n4_out: Tensor,
    /// Down partials: `[M, 4, 256]` F32 (`.hint8`/`.hint4l`) or `[M, 4, 260]` F32 (`.q8g64`), non-aliasing.
    down_part: Tensor,
    /// Inject partials `[M, 4, 4]` F32 (required iff `.hint8`/`.hint4l`; `null` for `.q8g64`), non-aliasing.
    inj_part: ?Tensor = null,
    /// RMSNorm epsilon (`.hint8`/`.hint4l` require exact `1e-6f`; `.q8g64` requires finite `> 0`).
    eps: f32 = @bitCast(ugraphs.SUPPORTED_EPS_BITS),
    /// Additive norm weight offset for `.q8g64` (`1.0f` for raw delta weights, `0.0f` if pre-added).
    norm_add: f32 = 1.0,
};

pub const HcL1UnifiedExtra = struct {
    quant: HcQuant,
    eps: f32 = @bitCast(ugraphs.SUPPORTED_EPS_BITS),
    norm_add: f32 = 1.0,
};

pub const HcL1UnifiedArg = enum(u8) {
    h_in,
    norm_w,
    down_w,
    down_m,
    down_s,
    down_b,
    inj_w,
    inj_s,
    inj_b,
    prev_out,
    prev_inj,
    h_next,
    n4_out,
    down_part,
    inj_part,
};

pub const HcL1UnifiedDims = struct {
    quant: HcQuant,
    m_rows: u32,
    with_write: bool,
    with_inj: bool,
    table_idx: usize,
};

pub const L1Row = struct {
    quant: HcQuant,
    with_write: bool,
    with_inj: bool,
    grid_x: u32,
    bundle: qs.KernelBundle,
};

pub const L1_TABLE = [_]L1Row{
    .{ .quant = .hint8, .with_write = false, .with_inj = false, .grid_x = ugraphs.L1_HINT_TGS, .bundle = bundleFor("hc_unified_l1_hint8_noinj") },
    .{ .quant = .hint8, .with_write = false, .with_inj = true, .grid_x = ugraphs.L1_HINT_TGS, .bundle = bundleFor("hc_unified_l1_hint8_inj") },
    .{ .quant = .hint8, .with_write = true, .with_inj = false, .grid_x = ugraphs.L1_HINT_TGS, .bundle = bundleFor("hc_unified_l1_hint8_write_noinj") },
    .{ .quant = .hint8, .with_write = true, .with_inj = true, .grid_x = ugraphs.L1_HINT_TGS, .bundle = bundleFor("hc_unified_l1_hint8_write_inj") },
    .{ .quant = .hint4l, .with_write = false, .with_inj = false, .grid_x = ugraphs.L1_HINT_TGS, .bundle = bundleFor("hc_unified_l1_hint4l_noinj") },
    .{ .quant = .hint4l, .with_write = false, .with_inj = true, .grid_x = ugraphs.L1_HINT_TGS, .bundle = bundleFor("hc_unified_l1_hint4l_inj") },
    .{ .quant = .hint4l, .with_write = true, .with_inj = false, .grid_x = ugraphs.L1_HINT_TGS, .bundle = bundleFor("hc_unified_l1_hint4l_write_noinj") },
    .{ .quant = .hint4l, .with_write = true, .with_inj = true, .grid_x = ugraphs.L1_HINT_TGS, .bundle = bundleFor("hc_unified_l1_hint4l_write_inj") },
    .{ .quant = .q8g64, .with_write = false, .with_inj = false, .grid_x = ugraphs.L1_AFFINE_NOINJ_TGS, .bundle = bundleFor("hc_unified_l1_q8g64_noinj") },
    .{ .quant = .q8g64, .with_write = false, .with_inj = true, .grid_x = ugraphs.L1_AFFINE_INJ_TGS, .bundle = bundleFor("hc_unified_l1_q8g64_inj") },
    .{ .quant = .q8g64, .with_write = true, .with_inj = false, .grid_x = ugraphs.L1_AFFINE_NOINJ_TGS, .bundle = bundleFor("hc_unified_l1_q8g64_write_noinj") },
    .{ .quant = .q8g64, .with_write = true, .with_inj = true, .grid_x = ugraphs.L1_AFFINE_INJ_TGS, .bundle = bundleFor("hc_unified_l1_q8g64_write_inj") },
};

const L1_ROOTS = [_]fusion.tree.Root{
    ugraphs.graph_hc_unified_l1_hint8_noinj.single,
    ugraphs.graph_hc_unified_l1_hint8_inj.single,
    ugraphs.graph_hc_unified_l1_hint8_write_noinj.single,
    ugraphs.graph_hc_unified_l1_hint8_write_inj.single,
    ugraphs.graph_hc_unified_l1_hint4l_noinj.single,
    ugraphs.graph_hc_unified_l1_hint4l_inj.single,
    ugraphs.graph_hc_unified_l1_hint4l_write_noinj.single,
    ugraphs.graph_hc_unified_l1_hint4l_write_inj.single,
    ugraphs.graph_hc_unified_l1_q8g64_noinj.single,
    ugraphs.graph_hc_unified_l1_q8g64_inj.single,
    ugraphs.graph_hc_unified_l1_q8g64_write_noinj.single,
    ugraphs.graph_hc_unified_l1_q8g64_write_inj.single,
};

const L1_KERNELS = kernelsFrom(L1Row, &L1_TABLE);

fn findL1Row(quant: HcQuant, with_write: bool, with_inj: bool) usize {
    const q_off: usize = switch (quant) {
        .hint8 => 0,
        .hint4l => 4,
        .q8g64 => 8,
    };
    return q_off + (@as(usize, @intFromBool(with_write)) * 2) + @as(usize, @intFromBool(with_inj));
}

fn validateL1Dims(
    facts: *const op_contract.Facts(HcL1UnifiedArg),
    extra: HcL1UnifiedExtra,
) op_contract.Error!op_contract.Need(HcL1UnifiedArg, HcL1UnifiedDims) {
    const hf = facts.get(.h_in) orelse return error.InvalidShape;
    const nwf = facts.get(.norm_w) orelse return error.InvalidShape;
    const dwf = facts.get(.down_w) orelse return error.InvalidShape;
    const dsf = facts.get(.down_s) orelse return error.InvalidShape;
    const n4f = facts.get(.n4_out) orelse return error.InvalidShape;
    const dpf = facts.get(.down_part) orelse return error.InvalidShape;

    const m = try parseStreamRows(hf);
    if (m > MAX_M_ROWS) return error.InvalidShape;
    const m_i: i32 = @intCast(m);

    if (nwf.ndim == 1) {
        if (nwf.shape[0] != SUPPORTED_K) return error.InvalidShape;
    } else if (nwf.ndim == 2) {
        if (nwf.shape[0] != SUPPORTED_HC or nwf.shape[1] != SUPPORTED_HIDDEN) return error.InvalidShape;
    } else return error.InvalidShape;

    if (try parseStreamRows(n4f) != m) return error.InvalidShape;

    const has_po = facts.get(.prev_out) != null;
    const has_pi = facts.get(.prev_inj) != null;
    const has_hn = facts.get(.h_next) != null;
    if (has_po != has_pi or has_po != has_hn) return error.InvalidShape;
    const with_write = has_po;
    if (with_write) {
        const pof = facts.get(.prev_out).?;
        const hnf = facts.get(.h_next).?;
        try checkPrevOutShape(pof, m);
        try checkInjVecShape(facts.get(.prev_inj).?, m);
        if (try parseStreamRows(hnf) != m) return error.InvalidShape;
    }

    var down_w_elems: u64 = 0;
    var down_m_elems: u64 = 0;
    var down_s_elems: u64 = 0;
    var down_b_elems: u64 = 0;
    var inj_w_elems: u64 = 0;
    var inj_s_elems: u64 = 0;
    var inj_b_elems: u64 = 0;
    var down_part_elems: u64 = 0;
    var inj_part_elems: u64 = 0;
    var with_inj: bool = false;

    switch (extra.quant) {
        .hint8, .hint4l => {
            if (@as(u32, @bitCast(extra.eps)) != ugraphs.SUPPORTED_EPS_BITS) return error.InvalidShape;
            if (facts.get(.down_b) != null or facts.get(.inj_s) != null or facts.get(.inj_b) != null) return error.InvalidShape;
            if (!op_contract.isByteOffsetAligned(hf, 16) or !op_contract.isByteOffsetAligned(nwf, 16) or
                !op_contract.isByteOffsetAligned(dwf, 16) or !op_contract.isByteOffsetAligned(dsf, 16) or
                !op_contract.isByteOffsetAligned(n4f, 16))
            {
                return error.InvalidShape;
            }
            if (with_write) {
                if (!op_contract.isByteOffsetAligned(facts.get(.prev_out).?, 16) or
                    !op_contract.isByteOffsetAligned(facts.get(.h_next).?, 16))
                {
                    return error.InvalidShape;
                }
            }
            if (extra.quant == .hint8) {
                if (facts.get(.down_m) != null) return error.InvalidShape;
                if (dwf.dtype != .int8) return error.InvalidDType;
                if (dwf.shape[0] != SUPPORTED_N_DOWN or dwf.shape[1] != SUPPORTED_K) return error.InvalidShape;
                down_w_elems = @as(u64, SUPPORTED_N_DOWN) * SUPPORTED_K;
            } else {
                const dmf = facts.get(.down_m) orelse return error.InvalidShape;
                if (dwf.dtype != .uint8 or dmf.dtype != .uint64) return error.InvalidDType;
                if (dwf.shape[0] != SUPPORTED_N_DOWN or dwf.shape[1] != ugraphs.HINT4L_PACKED_K) return error.InvalidShape;
                if (dmf.shape[0] != SUPPORTED_N_DOWN or dmf.shape[1] != ugraphs.HINT4L_MSCALES_K) return error.InvalidShape;
                if (!op_contract.isByteOffsetAligned(dmf, 8)) return error.InvalidShape;
                down_w_elems = @as(u64, SUPPORTED_N_DOWN) * ugraphs.HINT4L_PACKED_K;
                down_m_elems = @as(u64, SUPPORTED_N_DOWN) * ugraphs.HINT4L_MSCALES_K;
            }
            if (dsf.dtype != .float32) return error.InvalidDType;
            if (dsf.shape[0] != SUPPORTED_K / 256 or dsf.shape[1] != SUPPORTED_N_DOWN) return error.InvalidShape;
            down_s_elems = @as(u64, SUPPORTED_K / 256) * SUPPORTED_N_DOWN;

            with_inj = facts.get(.inj_w) != null;
            if (facts.get(.inj_w)) |iwf| {
                if (iwf.dtype != .bfloat16) return error.InvalidDType;
                if (iwf.shape[0] != SUPPORTED_K or iwf.shape[1] != SUPPORTED_HC) return error.InvalidShape;
                if (!op_contract.isByteOffsetAligned(iwf, 16)) return error.InvalidShape;
                inj_w_elems = @as(u64, SUPPORTED_K) * SUPPORTED_HC;
            }
            const ipf = facts.get(.inj_part) orelse return error.InvalidShape;
            if (dpf.shape[0] != m_i or dpf.shape[1] != SUPPORTED_HC or dpf.shape[2] != SUPPORTED_N_DOWN) return error.InvalidShape;
            if (ipf.shape[0] != m_i or ipf.shape[1] != SUPPORTED_HC or ipf.shape[2] != SUPPORTED_HC) return error.InvalidShape;
            down_part_elems = try op_contract.checkedMulU64(m, @as(u64, SUPPORTED_HC) * SUPPORTED_N_DOWN);
            inj_part_elems = try op_contract.checkedMulU64(m, @as(u64, SUPPORTED_HC) * SUPPORTED_HC);
        },
        .q8g64 => {
            if (!std.math.isFinite(extra.eps) or extra.eps <= 0.0) return error.InvalidShape;
            if (!std.math.isFinite(extra.norm_add)) return error.InvalidShape;
            if (facts.get(.down_m) != null or facts.get(.inj_part) != null) return error.InvalidShape;
            const dbf = facts.get(.down_b) orelse return error.InvalidShape;
            if (dwf.dtype != .uint32 or dsf.dtype != .bfloat16 or dbf.dtype != .bfloat16) return error.InvalidDType;
            const packed_k: i32 = @intCast(SUPPORTED_K / ugraphs.AFFINE_PACK_FACTOR);
            const groups_k: i32 = @intCast(SUPPORTED_K / ugraphs.AFFINE_GROUP_SIZE);
            if (dwf.shape[0] != SUPPORTED_N_DOWN or dwf.shape[1] != packed_k) return error.InvalidShape;
            if (dsf.shape[0] != SUPPORTED_N_DOWN or dsf.shape[1] != groups_k) return error.InvalidShape;
            if (dbf.shape[0] != SUPPORTED_N_DOWN or dbf.shape[1] != groups_k) return error.InvalidShape;
            if (!op_contract.isByteOffsetAligned(dwf, 8)) return error.InvalidShape;
            down_w_elems = @as(u64, SUPPORTED_N_DOWN) * (SUPPORTED_K / ugraphs.AFFINE_PACK_FACTOR);
            down_s_elems = @as(u64, SUPPORTED_N_DOWN) * (SUPPORTED_K / ugraphs.AFFINE_GROUP_SIZE);
            down_b_elems = down_s_elems;

            const has_iw = facts.get(.inj_w) != null;
            const has_is = facts.get(.inj_s) != null;
            const has_ib = facts.get(.inj_b) != null;
            if (has_iw != has_is or has_iw != has_ib) return error.InvalidShape;
            with_inj = has_iw;
            if (with_inj) {
                const iwf = facts.get(.inj_w).?;
                const isf = facts.get(.inj_s).?;
                const ibf = facts.get(.inj_b).?;
                if (iwf.dtype != .uint32 or isf.dtype != .bfloat16 or ibf.dtype != .bfloat16) return error.InvalidDType;
                if (iwf.shape[0] != SUPPORTED_HC or iwf.shape[1] != packed_k) return error.InvalidShape;
                if (isf.shape[0] != SUPPORTED_HC or isf.shape[1] != groups_k) return error.InvalidShape;
                if (ibf.shape[0] != SUPPORTED_HC or ibf.shape[1] != groups_k) return error.InvalidShape;
                inj_w_elems = @as(u64, SUPPORTED_HC) * (SUPPORTED_K / ugraphs.AFFINE_PACK_FACTOR);
                inj_s_elems = @as(u64, SUPPORTED_HC) * (SUPPORTED_K / ugraphs.AFFINE_GROUP_SIZE);
                inj_b_elems = inj_s_elems;
            }
            if (dpf.shape[0] != m_i or dpf.shape[1] != SUPPORTED_HC or dpf.shape[2] != ugraphs.AFFINE_PARTS_COLS) return error.InvalidShape;
            down_part_elems = try op_contract.checkedMulU64(m, @as(u64, SUPPORTED_HC) * ugraphs.AFFINE_PARTS_COLS);
        },
    }

    const k_elems = try op_contract.checkedMulU64(m, SUPPORTED_K);
    return .{
        .dims = .{
            .quant = extra.quant,
            .m_rows = m,
            .with_write = with_write,
            .with_inj = with_inj,
            .table_idx = findL1Row(extra.quant, with_write, with_inj),
        },
        .elems = .init(.{
            .h_in = k_elems,
            .norm_w = SUPPORTED_K,
            .down_w = down_w_elems,
            .down_m = down_m_elems,
            .down_s = down_s_elems,
            .down_b = down_b_elems,
            .inj_w = inj_w_elems,
            .inj_s = inj_s_elems,
            .inj_b = inj_b_elems,
            .prev_out = if (with_write) try op_contract.checkedMulU64(m, SUPPORTED_HIDDEN) else 0,
            .prev_inj = if (with_write) try op_contract.checkedMulU64(m, SUPPORTED_HC) else 0,
            .h_next = if (with_write) k_elems else 0,
            .n4_out = k_elems,
            .down_part = down_part_elems,
            .inj_part = inj_part_elems,
        }),
    };
}

const DT_BF16 = op_contract.DTypeSet.only(.bfloat16);
const DT_F32 = op_contract.DTypeSet.only(.float32);
const DT_U64 = op_contract.DTypeSet.only(.uint64);
const DT_L1_W = op_contract.DTypeSet.fromSlice(&.{ .int8, .uint8, .uint32 });
const DT_L1_S = op_contract.DTypeSet.fromSlice(&.{ .float32, .bfloat16 });
const DT_L1_INJW = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .uint32 });

pub const HC_L1_UNIFIED_CONTRACT: op_contract.OpContract(
    HcL1UnifiedArg,
    Route,
    HcL1UnifiedExtra,
    HcL1UnifiedDims,
) = .{
    .args = .init(.{
        .h_in = roArg(op_contract.Rank.range(2, 4), DT_BF16, true),
        .norm_w = roArg(op_contract.Rank.range(1, 2), DT_BF16, true),
        .down_w = roArg(op_contract.Rank.exact(2), DT_L1_W, true),
        .down_m = roArg(op_contract.Rank.exact(2), DT_U64, false),
        .down_s = roArg(op_contract.Rank.exact(2), DT_L1_S, true),
        .down_b = roArg(op_contract.Rank.exact(2), DT_BF16, false),
        .inj_w = roArg(op_contract.Rank.exact(2), DT_L1_INJW, false),
        .inj_s = roArg(op_contract.Rank.exact(2), DT_BF16, false),
        .inj_b = roArg(op_contract.Rank.exact(2), DT_BF16, false),
        .prev_out = roArg(op_contract.Rank.range(2, 3), DT_BF16, false),
        .prev_inj = roArg(op_contract.Rank.range(1, 4), DT_BF16, false),
        .h_next = woArg(op_contract.Rank.range(2, 4), DT_BF16, false),
        .n4_out = woArg(op_contract.Rank.range(2, 4), DT_BF16, true),
        .down_part = woArg(op_contract.Rank.exact(3), DT_F32, true),
        .inj_part = woArg(op_contract.Rank.exact(3), DT_F32, false),
    }),
    .kernels = .init(.{ .metal = &L1_KERNELS }),
    .dims = validateL1Dims,
};

fn bindL1Variant(
    comptime idx: usize,
    enc: *qs.Encoder,
    spec: HcL1UnifiedSpec,
    dims: HcL1UnifiedDims,
) DispatchError!void {
    const root = L1_ROOTS[idx];
    const row = L1_TABLE[idx];
    try enc.setTensorReadOnly(spec.h_in, comptime common.bufSlot(root, "h_in"));
    try enc.setTensorReadOnly(spec.norm_w, comptime common.bufSlot(root, "norm_w"));
    switch (comptime row.quant) {
        .hint8 => {
            try enc.setTensorReadOnly(spec.down_w, comptime common.bufSlot(root, "down_q"));
            try enc.setTensorReadOnly(spec.down_s, comptime common.bufSlot(root, "down_s"));
            if (comptime row.with_inj) {
                try enc.setTensorReadOnly(spec.inj_w.?, comptime common.bufSlot(root, "inj_w"));
            }
            if (comptime row.with_write) {
                try enc.setTensorReadOnly(spec.prev_out.?, comptime common.bufSlot(root, "prev_out"));
                try enc.setTensorReadOnly(spec.prev_inj.?, comptime common.bufSlot(root, "prev_inj"));
                try enc.setTensor(spec.h_next.?, comptime common.bufSlot(root, "h_next"));
            }
            try enc.setTensor(spec.n4_out, comptime common.bufSlot(root, "n4"));
            try enc.setTensor(spec.down_part, comptime common.bufSlot(root, "down_part"));
            try enc.setTensor(spec.inj_part.?, comptime common.bufSlot(root, "inj_part"));
            const p: ugraphs.HcUnifiedL1HintParams = .{ .m_rows = dims.m_rows };
            try enc.setValue(ugraphs.HcUnifiedL1HintParams, &p, comptime common.paramsSlot(root));
        },
        .hint4l => {
            try enc.setTensorReadOnly(spec.down_w, comptime common.bufSlot(root, "down_w"));
            try enc.setTensorReadOnly(spec.down_m.?, comptime common.bufSlot(root, "down_m"));
            try enc.setTensorReadOnly(spec.down_s, comptime common.bufSlot(root, "down_s"));
            if (comptime row.with_inj) {
                try enc.setTensorReadOnly(spec.inj_w.?, comptime common.bufSlot(root, "inj_w"));
            }
            if (comptime row.with_write) {
                try enc.setTensorReadOnly(spec.prev_out.?, comptime common.bufSlot(root, "prev_out"));
                try enc.setTensorReadOnly(spec.prev_inj.?, comptime common.bufSlot(root, "prev_inj"));
                try enc.setTensor(spec.h_next.?, comptime common.bufSlot(root, "h_next"));
            }
            try enc.setTensor(spec.n4_out, comptime common.bufSlot(root, "n4"));
            try enc.setTensor(spec.down_part, comptime common.bufSlot(root, "down_part"));
            try enc.setTensor(spec.inj_part.?, comptime common.bufSlot(root, "inj_part"));
            const p: ugraphs.HcUnifiedL1HintParams = .{ .m_rows = dims.m_rows };
            try enc.setValue(ugraphs.HcUnifiedL1HintParams, &p, comptime common.paramsSlot(root));
        },
        .q8g64 => {
            try enc.setTensorReadOnly(spec.down_w, comptime common.bufSlot(root, "down_w"));
            try enc.setTensorReadOnly(spec.down_s, comptime common.bufSlot(root, "down_s"));
            try enc.setTensorReadOnly(spec.down_b.?, comptime common.bufSlot(root, "down_b"));
            if (comptime row.with_inj) {
                try enc.setTensorReadOnly(spec.inj_w.?, comptime common.bufSlot(root, "inject_w"));
                try enc.setTensorReadOnly(spec.inj_s.?, comptime common.bufSlot(root, "inject_s"));
                try enc.setTensorReadOnly(spec.inj_b.?, comptime common.bufSlot(root, "inject_b"));
            }
            if (comptime row.with_write) {
                try enc.setTensorReadOnly(spec.prev_out.?, comptime common.bufSlot(root, "prev_out"));
                try enc.setTensorReadOnly(spec.prev_inj.?, comptime common.bufSlot(root, "prev_inj"));
                try enc.setTensor(spec.h_next.?, comptime common.bufSlot(root, "h_next"));
            }
            try enc.setTensor(spec.n4_out, comptime common.bufSlot(root, "xn"));
            try enc.setTensor(spec.down_part, comptime common.bufSlot(root, "parts"));
            const p: ugraphs.HcUnifiedL1AffineParams = .{ .m_rows = dims.m_rows, .eps = spec.eps, .norm_add = spec.norm_add };
            try enc.setValue(ugraphs.HcUnifiedL1AffineParams, &p, comptime common.paramsSlot(root));
        },
    }
}

pub fn prewarmHcL1UnifiedFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    quant: HcQuant,
    with_write: bool,
    with_inj: bool,
    m_rows: u32,
) DispatchError!qs.Pipeline {
    const fc = try buildL1FnConstants(quant, m_rows);
    const sched = l1Schedule(quant, with_inj, m_rows);
    const row = L1_TABLE[findL1Row(quant, with_write, with_inj)];
    const pso = try fc_pipeline.compileStaticFc(dev, cache, row.bundle, &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < sched.tg[0]) return error.OccupancyFloorFailed;
    return pso;
}

pub fn encodeHcL1UnifiedWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: HcL1UnifiedSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(HcL1UnifiedArg) = .init(.{
        .h_in = spec.h_in.facts(),
        .norm_w = spec.norm_w.facts(),
        .down_w = spec.down_w.facts(),
        .down_m = if (spec.down_m) |t| t.facts() else null,
        .down_s = spec.down_s.facts(),
        .down_b = if (spec.down_b) |t| t.facts() else null,
        .inj_w = if (spec.inj_w) |t| t.facts() else null,
        .inj_s = if (spec.inj_s) |t| t.facts() else null,
        .inj_b = if (spec.inj_b) |t| t.facts() else null,
        .prev_out = if (spec.prev_out) |t| t.facts() else null,
        .prev_inj = if (spec.prev_inj) |t| t.facts() else null,
        .h_next = if (spec.h_next) |t| t.facts() else null,
        .n4_out = spec.n4_out.facts(),
        .down_part = spec.down_part.facts(),
        .inj_part = if (spec.inj_part) |t| t.facts() else null,
    });
    const v = try op_contract.validate(&HC_L1_UNIFIED_CONTRACT, .metal, &facts, .{
        .quant = spec.quant,
        .eps = spec.eps,
        .norm_add = spec.norm_add,
    });
    const d = v.dims;
    const row = L1_TABLE[d.table_idx];
    const sched = l1Schedule(d.quant, d.with_inj, d.m_rows);
    const expected_fc = try buildL1FnConstants(d.quant, d.m_rows);
    try fc_pipeline.bindChecked(enc, v.ticket(), row.bundle, pso, &expected_fc, sched.tg[0]);

    switch (d.table_idx) {
        inline 0...L1_TABLE.len - 1 => |i| try bindL1Variant(i, enc, spec, d),
        else => unreachable,
    }
    try enc.launchThreadgroups(v.ticket(), sched.grid, sched.tg);
    return .{
        .graph_name = common.graphNameFromBundle(row.bundle),
        .grid = sched.grid,
        .tg = sched.tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = ugraphs.L1_SMEM_BYTES,
        },
    };
}

pub fn encodeHcL1Unified(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: HcL1UnifiedSpec,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(HcL1UnifiedArg) = .init(.{
        .h_in = spec.h_in.facts(),
        .norm_w = spec.norm_w.facts(),
        .down_w = spec.down_w.facts(),
        .down_m = if (spec.down_m) |t| t.facts() else null,
        .down_s = spec.down_s.facts(),
        .down_b = if (spec.down_b) |t| t.facts() else null,
        .inj_w = if (spec.inj_w) |t| t.facts() else null,
        .inj_s = if (spec.inj_s) |t| t.facts() else null,
        .inj_b = if (spec.inj_b) |t| t.facts() else null,
        .prev_out = if (spec.prev_out) |t| t.facts() else null,
        .prev_inj = if (spec.prev_inj) |t| t.facts() else null,
        .h_next = if (spec.h_next) |t| t.facts() else null,
        .n4_out = spec.n4_out.facts(),
        .down_part = spec.down_part.facts(),
        .inj_part = if (spec.inj_part) |t| t.facts() else null,
    });
    const v = try op_contract.validate(&HC_L1_UNIFIED_CONTRACT, .metal, &facts, .{
        .quant = spec.quant,
        .eps = spec.eps,
        .norm_add = spec.norm_add,
    });
    const d = v.dims;
    const fc = try buildL1FnConstants(d.quant, d.m_rows);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, L1_TABLE[d.table_idx].bundle, &fc);
    return encodeHcL1UnifiedWithPso(enc, pso, spec);
}

// =============================================================================
// 2. Unified L2 Dispatcher (`HcL2UnifiedCore`, 6 graphs, `BM = 1..8`, `grid = (128, 1, 1)`)
// =============================================================================

pub const HcL2UnifiedSpec = struct {
    quant: HcQuant,
    /// Down partials: `[M, 4, 256]` F32 (`.hint8`/`.hint4l`) or `[M, 4, 260]` F32 (`.q8g64`).
    down_part: Tensor,
    /// Up weights:
    ///   - `.hint8`:  JHS `[2048, 4, 256]` I8
    ///   - `.hint4l`: JHS `[2048, 4, 128]` U8
    ///   - `.q8g64`:  stream-major `[8192, 64]` U32
    up_w: Tensor,
    /// HINT4L-G16 JHS micro-scales `[2048, 4]` U64 (required iff `.hint4l`).
    up_m: ?Tensor = null,
    /// Up scales: JHS `[2048, 4]` F32 (`.hint8`/`.hint4l`) or `[8192, 4]` BF16 (`.q8g64`).
    up_s: Tensor,
    /// Affine G64 up biases `[8192, 4]` BF16 (required iff `.q8g64`).
    up_b: ?Tensor = null,
    /// Normalized streams (`n4` / `xn`), BF16.
    n4: Tensor,
    /// Optional inject partials `[M, 4, 4]` F32 (`.hint8`/`.hint4l` with inject; `null` for `.q8g64`).
    inj_part: ?Tensor = null,
    /// Mixed hidden output `[M, 2048]` or `[1, M, 2048]`, BF16, non-aliasing.
    /// Callers needing FWHT-256 rotated output follow this 128-TG dispatch with a buffer barrier
    /// and `turbonax_quant.encodeHint8Rot` (reading `mixed` from SLC without starving the GEMV).
    mixed: Tensor,
    /// Optional reduced branch inject gate `[M, 4]` / `[1, M, 4, 1]` / `[4]` (M==1), BF16.
    inj: ?Tensor = null,
    /// Scale applied to summed `parts` for `.q8g64` (`0.25f` raw, `1.0f` pre-scaled).
    inv_hc: f32 = 0.25,
};

pub const HcL2UnifiedExtra = struct {
    quant: HcQuant,
    inv_hc: f32 = 0.25,
};

pub const HcL2UnifiedArg = enum(u8) {
    down_part,
    up_w,
    up_m,
    up_s,
    up_b,
    n4,
    inj_part,
    mixed,
    inj,
};

pub const HcL2UnifiedDims = struct {
    quant: HcQuant,
    m_rows: u32,
    with_inj: bool,
    table_idx: usize,
};

pub const L2Row = struct {
    quant: HcQuant,
    with_inj: bool,
    grid_x: u32,
    smem_bytes: u32,
    bundle: qs.KernelBundle,
};

pub const L2_TABLE = [_]L2Row{
    .{ .quant = .hint8, .with_inj = false, .grid_x = ugraphs.L2_ID_TGS, .smem_bytes = ugraphs.L2_ID_SMEM_BYTES, .bundle = bundleFor("hc_unified_l2_hint8_noinj") },
    .{ .quant = .hint8, .with_inj = true, .grid_x = ugraphs.L2_ID_TGS, .smem_bytes = ugraphs.L2_ID_SMEM_BYTES, .bundle = bundleFor("hc_unified_l2_hint8_inj") },
    .{ .quant = .hint4l, .with_inj = false, .grid_x = ugraphs.L2_ID_TGS, .smem_bytes = ugraphs.L2_ID_SMEM_BYTES, .bundle = bundleFor("hc_unified_l2_hint4l_noinj") },
    .{ .quant = .hint4l, .with_inj = true, .grid_x = ugraphs.L2_ID_TGS, .smem_bytes = ugraphs.L2_ID_SMEM_BYTES, .bundle = bundleFor("hc_unified_l2_hint4l_inj") },
    .{ .quant = .q8g64, .with_inj = false, .grid_x = ugraphs.L2_ID_TGS, .smem_bytes = ugraphs.L2_AFFINE_SMEM_BYTES, .bundle = bundleFor("hc_unified_l2_q8g64_noinj") },
    .{ .quant = .q8g64, .with_inj = true, .grid_x = ugraphs.L2_ID_TGS, .smem_bytes = ugraphs.L2_AFFINE_SMEM_BYTES, .bundle = bundleFor("hc_unified_l2_q8g64_inj") },
};

const L2_ROOTS = [_]fusion.tree.Root{
    ugraphs.graph_hc_unified_l2_hint8_noinj.single,
    ugraphs.graph_hc_unified_l2_hint8_inj.single,
    ugraphs.graph_hc_unified_l2_hint4l_noinj.single,
    ugraphs.graph_hc_unified_l2_hint4l_inj.single,
    ugraphs.graph_hc_unified_l2_q8g64_noinj.single,
    ugraphs.graph_hc_unified_l2_q8g64_inj.single,
};

const L2_KERNELS = kernelsFrom(L2Row, &L2_TABLE);

fn findL2Row(quant: HcQuant, with_inj: bool) ?usize {
    for (L2_TABLE, 0..) |row, idx| {
        if (row.quant == quant and row.with_inj == with_inj) return idx;
    }
    return null;
}

fn checkMixedShape(f: op_contract.ArgFacts, m: u32) op_contract.Error!void {
    const m_i: i32 = @intCast(m);
    if (f.ndim == 2) {
        if (f.shape[0] != m_i or f.shape[1] != SUPPORTED_HIDDEN) return error.InvalidShape;
    } else if (f.ndim == 3) {
        if (f.shape[0] != 1 or f.shape[1] != m_i or f.shape[2] != SUPPORTED_HIDDEN) return error.InvalidShape;
    } else return error.InvalidShape;
}

fn validateL2Dims(
    facts: *const op_contract.Facts(HcL2UnifiedArg),
    extra: HcL2UnifiedExtra,
) op_contract.Error!op_contract.Need(HcL2UnifiedArg, HcL2UnifiedDims) {
    const dpf = facts.get(.down_part) orelse return error.InvalidShape;
    const uwf = facts.get(.up_w) orelse return error.InvalidShape;
    const usf = facts.get(.up_s) orelse return error.InvalidShape;
    const n4f = facts.get(.n4) orelse return error.InvalidShape;
    const mxf = facts.get(.mixed) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(dpf.shape[0]);
    if (m > MAX_M_ROWS) return error.InvalidShape;
    if (dpf.shape[1] != SUPPORTED_HC) return error.InvalidShape;
    const m_i: i32 = @intCast(m);

    if (try parseStreamRows(n4f) != m) return error.InvalidShape;
    try checkMixedShape(mxf, m);

    var up_w_elems: u64 = 0;
    var up_m_elems: u64 = 0;
    var up_s_elems: u64 = 0;
    var up_b_elems: u64 = 0;
    var down_part_elems: u64 = 0;
    var inj_part_elems: u64 = 0;
    var with_inj: bool = false;

    switch (extra.quant) {
        .hint8, .hint4l => {
            if (facts.get(.up_b) != null) return error.InvalidShape;
            if (dpf.shape[2] != SUPPORTED_N_DOWN) return error.InvalidShape;
            if (!op_contract.isByteOffsetAligned(dpf, 16) or !op_contract.isByteOffsetAligned(uwf, 16)) {
                return error.InvalidShape;
            }
            if (extra.quant == .hint8) {
                if (facts.get(.up_m) != null) return error.InvalidShape;
                if (uwf.dtype != .int8) return error.InvalidDType;
                if (uwf.ndim != 3 or uwf.shape[0] != SUPPORTED_HIDDEN or uwf.shape[1] != SUPPORTED_HC or uwf.shape[2] != SUPPORTED_N_DOWN) {
                    return error.InvalidShape;
                }
                up_w_elems = @as(u64, SUPPORTED_HIDDEN) * SUPPORTED_HC * SUPPORTED_N_DOWN;
            } else {
                const umf = facts.get(.up_m) orelse return error.InvalidShape;
                if (uwf.dtype != .uint8 or umf.dtype != .uint64) return error.InvalidDType;
                if (uwf.ndim != 3 or uwf.shape[0] != SUPPORTED_HIDDEN or uwf.shape[1] != SUPPORTED_HC or uwf.shape[2] != ugraphs.HINT4L_PACKED_R) {
                    return error.InvalidShape;
                }
                if (umf.ndim != 2 or umf.shape[0] != SUPPORTED_HIDDEN or umf.shape[1] != SUPPORTED_HC) return error.InvalidShape;
                if (!op_contract.isByteOffsetAligned(umf, 8)) return error.InvalidShape;
                up_w_elems = @as(u64, SUPPORTED_HIDDEN) * SUPPORTED_HC * ugraphs.HINT4L_PACKED_R;
                up_m_elems = @as(u64, SUPPORTED_HIDDEN) * SUPPORTED_HC;
            }
            if (usf.dtype != .float32) return error.InvalidDType;
            if (usf.ndim != 2 or usf.shape[0] != SUPPORTED_HIDDEN or usf.shape[1] != SUPPORTED_HC) return error.InvalidShape;
            up_s_elems = @as(u64, SUPPORTED_HIDDEN) * SUPPORTED_HC;
            down_part_elems = try op_contract.checkedMulU64(m, @as(u64, SUPPORTED_HC) * SUPPORTED_N_DOWN);

            const has_ip = facts.get(.inj_part) != null;
            const has_ij = facts.get(.inj) != null;
            if (has_ip != has_ij) return error.InvalidShape;
            with_inj = has_ip;
            if (with_inj) {
                const ipf = facts.get(.inj_part).?;
                if (ipf.shape[0] != m_i or ipf.shape[1] != SUPPORTED_HC or ipf.shape[2] != SUPPORTED_HC) return error.InvalidShape;
                try checkInjVecShape(facts.get(.inj).?, m);
                inj_part_elems = try op_contract.checkedMulU64(m, @as(u64, SUPPORTED_HC) * SUPPORTED_HC);
            }
        },
        .q8g64 => {
            if (!std.math.isFinite(extra.inv_hc) or extra.inv_hc <= 0.0) return error.InvalidShape;
            if (facts.get(.up_m) != null or facts.get(.inj_part) != null) return error.InvalidShape;
            if (dpf.shape[2] != ugraphs.AFFINE_PARTS_COLS) return error.InvalidShape;
            const ubf = facts.get(.up_b) orelse return error.InvalidShape;
            if (uwf.dtype != .uint32 or usf.dtype != .bfloat16 or ubf.dtype != .bfloat16) return error.InvalidDType;
            const packed_r: i32 = @intCast(SUPPORTED_N_DOWN / ugraphs.AFFINE_PACK_FACTOR); // 64
            const groups_r: i32 = @intCast(SUPPORTED_N_DOWN / ugraphs.AFFINE_GROUP_SIZE); // 4
            if (uwf.ndim != 2 or uwf.shape[0] != SUPPORTED_K or uwf.shape[1] != packed_r) return error.InvalidShape;
            if (usf.ndim != 2 or usf.shape[0] != SUPPORTED_K or usf.shape[1] != groups_r) return error.InvalidShape;
            if (ubf.ndim != 2 or ubf.shape[0] != SUPPORTED_K or ubf.shape[1] != groups_r) return error.InvalidShape;
            if (!op_contract.isByteOffsetAligned(uwf, 16)) return error.InvalidShape;
            up_w_elems = @as(u64, SUPPORTED_K) * (SUPPORTED_N_DOWN / ugraphs.AFFINE_PACK_FACTOR);
            up_s_elems = @as(u64, SUPPORTED_K) * (SUPPORTED_N_DOWN / ugraphs.AFFINE_GROUP_SIZE);
            up_b_elems = up_s_elems;
            down_part_elems = try op_contract.checkedMulU64(m, @as(u64, SUPPORTED_HC) * ugraphs.AFFINE_PARTS_COLS);

            with_inj = facts.get(.inj) != null;
            if (facts.get(.inj)) |ijf| {
                try checkInjVecShape(ijf, m);
            }
        },
    }

    const tidx = findL2Row(extra.quant, with_inj) orelse return error.InvalidShape;
    const mixed_elems = try op_contract.checkedMulU64(m, SUPPORTED_HIDDEN);
    return .{
        .dims = .{
            .quant = extra.quant,
            .m_rows = m,
            .with_inj = with_inj,
            .table_idx = tidx,
        },
        .elems = .init(.{
            .down_part = down_part_elems,
            .up_w = up_w_elems,
            .up_m = up_m_elems,
            .up_s = up_s_elems,
            .up_b = up_b_elems,
            .n4 = try op_contract.checkedMulU64(m, SUPPORTED_K),
            .inj_part = inj_part_elems,
            .mixed = mixed_elems,
            .inj = if (with_inj) try op_contract.checkedMulU64(m, SUPPORTED_HC) else 0,
        }),
    };
}

pub const HC_L2_UNIFIED_CONTRACT: op_contract.OpContract(
    HcL2UnifiedArg,
    Route,
    HcL2UnifiedExtra,
    HcL2UnifiedDims,
) = .{
    .args = .init(.{
        .down_part = roArg(op_contract.Rank.exact(3), DT_F32, true),
        .up_w = roArg(op_contract.Rank.range(2, 3), DT_L1_W, true),
        .up_m = roArg(op_contract.Rank.exact(2), DT_U64, false),
        .up_s = roArg(op_contract.Rank.exact(2), DT_L1_S, true),
        .up_b = roArg(op_contract.Rank.exact(2), DT_BF16, false),
        .n4 = roArg(op_contract.Rank.range(2, 4), DT_BF16, true),
        .inj_part = roArg(op_contract.Rank.exact(3), DT_F32, false),
        .mixed = woArg(op_contract.Rank.range(2, 3), DT_BF16, true),
        .inj = woArg(op_contract.Rank.range(1, 4), DT_BF16, false),
    }),
    .kernels = .init(.{ .metal = &L2_KERNELS }),
    .dims = validateL2Dims,
};

fn bindL2Variant(
    comptime idx: usize,
    enc: *qs.Encoder,
    spec: HcL2UnifiedSpec,
    dims: HcL2UnifiedDims,
) DispatchError!void {
    const root = L2_ROOTS[idx];
    const row = L2_TABLE[idx];
    switch (comptime row.quant) {
        .hint8 => {
            try enc.setTensorReadOnly(spec.down_part, comptime common.bufSlot(root, "down_part"));
            try enc.setTensorReadOnly(spec.up_w, comptime common.bufSlot(root, "up_q"));
            try enc.setTensorReadOnly(spec.up_s, comptime common.bufSlot(root, "up_s"));
            try enc.setTensorReadOnly(spec.n4, comptime common.bufSlot(root, "n4"));
            if (comptime row.with_inj) {
                try enc.setTensorReadOnly(spec.inj_part.?, comptime common.bufSlot(root, "inj_part"));
            }
            try enc.setTensor(spec.mixed, comptime common.bufSlot(root, "mixed"));
            if (comptime row.with_inj) {
                try enc.setTensor(spec.inj.?, comptime common.bufSlot(root, "inj"));
            }
            const p: ugraphs.HcUnifiedL2HintParams = .{ .m_rows = dims.m_rows };
            try enc.setValue(ugraphs.HcUnifiedL2HintParams, &p, comptime common.paramsSlot(root));
        },
        .hint4l => {
            try enc.setTensorReadOnly(spec.down_part, comptime common.bufSlot(root, "down_part"));
            try enc.setTensorReadOnly(spec.up_w, comptime common.bufSlot(root, "up_w"));
            try enc.setTensorReadOnly(spec.up_m.?, comptime common.bufSlot(root, "up_m"));
            try enc.setTensorReadOnly(spec.up_s, comptime common.bufSlot(root, "up_s"));
            try enc.setTensorReadOnly(spec.n4, comptime common.bufSlot(root, "n4"));
            if (comptime row.with_inj) {
                try enc.setTensorReadOnly(spec.inj_part.?, comptime common.bufSlot(root, "inj_part"));
            }
            try enc.setTensor(spec.mixed, comptime common.bufSlot(root, "mixed"));
            if (comptime row.with_inj) {
                try enc.setTensor(spec.inj.?, comptime common.bufSlot(root, "inj"));
            }
            const p: ugraphs.HcUnifiedL2HintParams = .{ .m_rows = dims.m_rows };
            try enc.setValue(ugraphs.HcUnifiedL2HintParams, &p, comptime common.paramsSlot(root));
        },
        .q8g64 => {
            try enc.setTensorReadOnly(spec.n4, comptime common.bufSlot(root, "xn"));
            try enc.setTensorReadOnly(spec.down_part, comptime common.bufSlot(root, "parts"));
            try enc.setTensorReadOnly(spec.up_w, comptime common.bufSlot(root, "up_w"));
            try enc.setTensorReadOnly(spec.up_s, comptime common.bufSlot(root, "up_s"));
            try enc.setTensorReadOnly(spec.up_b.?, comptime common.bufSlot(root, "up_b"));
            try enc.setTensor(spec.mixed, comptime common.bufSlot(root, "mixed"));
            if (comptime row.with_inj) {
                try enc.setTensor(spec.inj.?, comptime common.bufSlot(root, "inj"));
            }
            const p: ugraphs.HcUnifiedL2AffineParams = .{ .m_rows = dims.m_rows, .inv_hc = spec.inv_hc };
            try enc.setValue(ugraphs.HcUnifiedL2AffineParams, &p, comptime common.paramsSlot(root));
        },
    }
}

pub fn prewarmHcL2UnifiedFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    quant: HcQuant,
    with_inj: bool,
    m_rows: u32,
) DispatchError!qs.Pipeline {
    const tidx = findL2Row(quant, with_inj) orelse return error.InvalidShape;
    const sched = l2Schedule(quant, m_rows);
    const fc = try buildL2FnConstants(quant, m_rows);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, L2_TABLE[tidx].bundle, &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < sched.tg[0]) return error.OccupancyFloorFailed;
    return pso;
}

pub fn encodeHcL2UnifiedWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: HcL2UnifiedSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(HcL2UnifiedArg) = .init(.{
        .down_part = spec.down_part.facts(),
        .up_w = spec.up_w.facts(),
        .up_m = if (spec.up_m) |t| t.facts() else null,
        .up_s = spec.up_s.facts(),
        .up_b = if (spec.up_b) |t| t.facts() else null,
        .n4 = spec.n4.facts(),
        .inj_part = if (spec.inj_part) |t| t.facts() else null,
        .mixed = spec.mixed.facts(),
        .inj = if (spec.inj) |t| t.facts() else null,
    });
    const v = try op_contract.validate(&HC_L2_UNIFIED_CONTRACT, .metal, &facts, .{
        .quant = spec.quant,
        .inv_hc = spec.inv_hc,
    });
    const d = v.dims;
    const row = L2_TABLE[d.table_idx];
    const sched = l2Schedule(d.quant, d.m_rows);
    const expected_fc = try buildL2FnConstants(d.quant, d.m_rows);
    try fc_pipeline.bindChecked(enc, v.ticket(), row.bundle, pso, &expected_fc, sched.tg[0]);

    switch (d.table_idx) {
        inline 0...L2_TABLE.len - 1 => |i| try bindL2Variant(i, enc, spec, d),
        else => unreachable,
    }
    try enc.launchThreadgroups(v.ticket(), sched.grid, sched.tg);
    return .{
        .graph_name = common.graphNameFromBundle(row.bundle),
        .grid = sched.grid,
        .tg = sched.tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = sched.smem_bytes,
        },
    };
}

pub fn encodeHcL2Unified(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: HcL2UnifiedSpec,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(HcL2UnifiedArg) = .init(.{
        .down_part = spec.down_part.facts(),
        .up_w = spec.up_w.facts(),
        .up_m = if (spec.up_m) |t| t.facts() else null,
        .up_s = spec.up_s.facts(),
        .up_b = if (spec.up_b) |t| t.facts() else null,
        .n4 = spec.n4.facts(),
        .inj_part = if (spec.inj_part) |t| t.facts() else null,
        .mixed = spec.mixed.facts(),
        .inj = if (spec.inj) |t| t.facts() else null,
    });
    const v = try op_contract.validate(&HC_L2_UNIFIED_CONTRACT, .metal, &facts, .{
        .quant = spec.quant,
        .inv_hc = spec.inv_hc,
    });
    const d = v.dims;
    const fc = try buildL2FnConstants(d.quant, d.m_rows);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, L2_TABLE[d.table_idx].bundle, &fc);
    return encodeHcL2UnifiedWithPso(enc, pso, spec);
}

comptime {
    if (L1_TABLE.len + L2_TABLE.len != ugraphs.GRAPHS.len) {
        @compileError("hc_unified dispatch tables must cover 100% of unified_graphs.GRAPHS");
    }
}

// =============================================================================
// 3. Host Unit + Negative-Contract Tests (zero GPU required)
// =============================================================================

test "hc_unified L1 contract: validates HINT8, HINT4L, and oQ4e across BM=1..8 and refuses BM>8, wrong quant args, partial write/inj, and aliases" {
    // 1. HINT8 M=1..8 valid
    const h8_base: op_contract.Facts(HcL1UnifiedArg) = .init(.{
        .h_in = common.makeFakeFacts(&.{ 1, 8, 8192 }, .bfloat16, 1),
        .norm_w = common.makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 2),
        .down_w = common.makeFakeFacts(&.{ 256, 8192 }, .int8, 3),
        .down_m = null,
        .down_s = common.makeFakeFacts(&.{ 32, 256 }, .float32, 4),
        .down_b = null,
        .inj_w = common.makeFakeFacts(&.{ 8192, 4 }, .bfloat16, 5),
        .inj_s = null,
        .inj_b = null,
        .prev_out = common.makeFakeFacts(&.{ 1, 8, 2048 }, .bfloat16, 6),
        .prev_inj = common.makeFakeFacts(&.{ 1, 8, 4, 1 }, .bfloat16, 7),
        .h_next = common.makeFakeFacts(&.{ 1, 8, 8192 }, .bfloat16, 8),
        .n4_out = common.makeFakeFacts(&.{ 1, 8, 4, 2048 }, .bfloat16, 9),
        .down_part = common.makeFakeFacts(&.{ 8, 4, 256 }, .float32, 10),
        .inj_part = common.makeFakeFacts(&.{ 8, 4, 4 }, .float32, 11),
    });
    const ok_h8 = try op_contract.validate(&HC_L1_UNIFIED_CONTRACT, .metal, &h8_base, .{ .quant = .hint8 });
    try std.testing.expectEqual(@as(u32, 8), ok_h8.dims.m_rows);
    try std.testing.expect(ok_h8.dims.with_write and ok_h8.dims.with_inj);

    // Rule 2: M == 9 refused fail-closed!
    var bad_m9 = h8_base;
    bad_m9.set(.h_in, common.makeFakeFacts(&.{ 1, 9, 8192 }, .bfloat16, 1));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L1_UNIFIED_CONTRACT, .metal, &bad_m9, .{ .quant = .hint8 }));

    // Wrong eps refused for HINT8
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L1_UNIFIED_CONTRACT, .metal, &h8_base, .{ .quant = .hint8, .eps = 1e-5 }));

    // Partial write refused
    var bad_wr = h8_base;
    bad_wr.set(.h_next, null);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L1_UNIFIED_CONTRACT, .metal, &bad_wr, .{ .quant = .hint8 }));

    // Aliasing h_in == n4_out refused
    var bad_alias = h8_base;
    bad_alias.set(.n4_out, common.makeFakeFacts(&.{ 1, 8, 4, 2048 }, .bfloat16, 1));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L1_UNIFIED_CONTRACT, .metal, &bad_alias, .{ .quant = .hint8 }));

    // 2. HINT4L-G16 valid & missing down_m refused
    var h4_base = h8_base;
    h4_base.set(.down_w, common.makeFakeFacts(&.{ 256, 4096 }, .uint8, 3));
    h4_base.set(.down_m, common.makeFakeFacts(&.{ 256, 32 }, .uint64, 12));
    const ok_h4 = try op_contract.validate(&HC_L1_UNIFIED_CONTRACT, .metal, &h4_base, .{ .quant = .hint4l });
    try std.testing.expectEqual(HcQuant.hint4l, ok_h4.dims.quant);

    var bad_h4_nom = h4_base;
    bad_h4_nom.set(.down_m, null);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L1_UNIFIED_CONTRACT, .metal, &bad_h4_nom, .{ .quant = .hint4l }));

    // 3. oQ4e Q8-G64 valid & partial inject / wrong dtype / NaN norm_add refused
    const q8_base: op_contract.Facts(HcL1UnifiedArg) = .init(.{
        .h_in = common.makeFakeFacts(&.{ 1, 5, 8192 }, .bfloat16, 1),
        .norm_w = common.makeFakeFacts(&.{8192}, .bfloat16, 2),
        .down_w = common.makeFakeFacts(&.{ 256, 2048 }, .uint32, 3),
        .down_m = null,
        .down_s = common.makeFakeFacts(&.{ 256, 128 }, .bfloat16, 4),
        .down_b = common.makeFakeFacts(&.{ 256, 128 }, .bfloat16, 5),
        .inj_w = common.makeFakeFacts(&.{ 4, 2048 }, .uint32, 6),
        .inj_s = common.makeFakeFacts(&.{ 4, 128 }, .bfloat16, 7),
        .inj_b = common.makeFakeFacts(&.{ 4, 128 }, .bfloat16, 8),
        .prev_out = common.makeFakeFacts(&.{ 1, 5, 2048 }, .bfloat16, 9),
        .prev_inj = common.makeFakeFacts(&.{ 1, 5, 4, 1 }, .bfloat16, 10),
        .h_next = common.makeFakeFacts(&.{ 1, 5, 8192 }, .bfloat16, 11),
        .n4_out = common.makeFakeFacts(&.{ 1, 5, 4, 2048 }, .bfloat16, 12),
        .down_part = common.makeFakeFacts(&.{ 5, 4, 260 }, .float32, 13),
        .inj_part = null,
    });
    const ok_q8 = try op_contract.validate(&HC_L1_UNIFIED_CONTRACT, .metal, &q8_base, .{ .quant = .q8g64 });
    try std.testing.expectEqual(@as(u32, 5), ok_q8.dims.m_rows);
    try std.testing.expect(ok_q8.dims.with_write and ok_q8.dims.with_inj);

    var bad_q8_inj = q8_base;
    bad_q8_inj.set(.inj_b, null);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L1_UNIFIED_CONTRACT, .metal, &bad_q8_inj, .{ .quant = .q8g64 }));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L1_UNIFIED_CONTRACT, .metal, &q8_base, .{ .quant = .q8g64, .norm_add = std.math.nan(f32) }));
}

test "hc_unified L2 contract: validates HINT8/HINT4L/oQ4e across BM=1..8 (128 TGs) and refuses BM>8, bad layouts, and aliases" {
    // 1. HINT8 M=8
    const h8_base: op_contract.Facts(HcL2UnifiedArg) = .init(.{
        .down_part = common.makeFakeFacts(&.{ 8, 4, 256 }, .float32, 1),
        .up_w = common.makeFakeFacts(&.{ 2048, 4, 256 }, .int8, 2),
        .up_m = null,
        .up_s = common.makeFakeFacts(&.{ 2048, 4 }, .float32, 3),
        .up_b = null,
        .n4 = common.makeFakeFacts(&.{ 1, 8, 4, 2048 }, .bfloat16, 4),
        .inj_part = common.makeFakeFacts(&.{ 8, 4, 4 }, .float32, 5),
        .mixed = common.makeFakeFacts(&.{ 1, 8, 2048 }, .bfloat16, 6),
        .inj = common.makeFakeFacts(&.{ 1, 8, 4, 1 }, .bfloat16, 8),
    });
    const ok_h8 = try op_contract.validate(&HC_L2_UNIFIED_CONTRACT, .metal, &h8_base, .{ .quant = .hint8 });
    try std.testing.expectEqual(@as(u32, 8), ok_h8.dims.m_rows);
    try std.testing.expect(ok_h8.dims.with_inj);
    try std.testing.expectEqual(@as(u32, 128), L2_TABLE[ok_h8.dims.table_idx].grid_x);

    // Rule 2: M == 9 refused
    var bad_m9 = h8_base;
    bad_m9.set(.down_part, common.makeFakeFacts(&.{ 9, 4, 256 }, .float32, 1));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L2_UNIFIED_CONTRACT, .metal, &bad_m9, .{ .quant = .hint8 }));

    // Pre-transpose [4, 2048, 256] refused
    var bad_layout = h8_base;
    bad_layout.set(.up_w, common.makeFakeFacts(&.{ 4, 2048, 256 }, .int8, 2));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L2_UNIFIED_CONTRACT, .metal, &bad_layout, .{ .quant = .hint8 }));

    // 2. HINT4L-G16 M=6
    const h4_base: op_contract.Facts(HcL2UnifiedArg) = .init(.{
        .down_part = common.makeFakeFacts(&.{ 6, 4, 256 }, .float32, 1),
        .up_w = common.makeFakeFacts(&.{ 2048, 4, 128 }, .uint8, 2),
        .up_m = common.makeFakeFacts(&.{ 2048, 4 }, .uint64, 9),
        .up_s = common.makeFakeFacts(&.{ 2048, 4 }, .float32, 3),
        .up_b = null,
        .n4 = common.makeFakeFacts(&.{ 6, 4, 2048 }, .bfloat16, 4),
        .inj_part = null,
        .mixed = common.makeFakeFacts(&.{ 6, 2048 }, .bfloat16, 6),
        .inj = null,
    });
    const ok_h4 = try op_contract.validate(&HC_L2_UNIFIED_CONTRACT, .metal, &h4_base, .{ .quant = .hint4l });
    try std.testing.expectEqual(@as(u32, 6), ok_h4.dims.m_rows);
    try std.testing.expect(!ok_h4.dims.with_inj);
    try std.testing.expectEqual(@as(u32, 128), L2_TABLE[ok_h4.dims.table_idx].grid_x);

    // 3. oQ4e Q8-G64 valid; alias refused
    const q8_base: op_contract.Facts(HcL2UnifiedArg) = .init(.{
        .down_part = common.makeFakeFacts(&.{ 4, 4, 260 }, .float32, 1),
        .up_w = common.makeFakeFacts(&.{ 8192, 64 }, .uint32, 2),
        .up_m = null,
        .up_s = common.makeFakeFacts(&.{ 8192, 4 }, .bfloat16, 3),
        .up_b = common.makeFakeFacts(&.{ 8192, 4 }, .bfloat16, 4),
        .n4 = common.makeFakeFacts(&.{ 1, 4, 4, 2048 }, .bfloat16, 5),
        .inj_part = null,
        .mixed = common.makeFakeFacts(&.{ 1, 4, 2048 }, .bfloat16, 6),
        .inj = common.makeFakeFacts(&.{ 1, 4, 4, 1 }, .bfloat16, 7),
    });
    const ok_q8 = try op_contract.validate(&HC_L2_UNIFIED_CONTRACT, .metal, &q8_base, .{ .quant = .q8g64 });
    try std.testing.expectEqual(@as(u32, 4), ok_q8.dims.m_rows);
    try std.testing.expect(ok_q8.dims.with_inj);
    try std.testing.expectEqual(@as(u32, 128), L2_TABLE[ok_q8.dims.table_idx].grid_x);

    var bad_q8_alias = q8_base;
    bad_q8_alias.set(.mixed, common.makeFakeFacts(&.{ 1, 4, 2048 }, .bfloat16, 5));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L2_UNIFIED_CONTRACT, .metal, &bad_q8_alias, .{ .quant = .q8g64 }));

    // buildRowsFnConstants / buildL1FnConstants / buildL2FnConstants enforce 1..8
    try std.testing.expectError(error.InvalidShape, buildRowsFnConstants(0));
    try std.testing.expectError(error.InvalidShape, buildRowsFnConstants(9));
    _ = try buildRowsFnConstants(1);
    _ = try buildRowsFnConstants(8);
    try std.testing.expectError(error.InvalidShape, buildL1FnConstants(.hint8, 0));
    try std.testing.expectError(error.InvalidShape, buildL1FnConstants(.q8g64, 9));
    try std.testing.expectError(error.InvalidShape, buildL2FnConstants(.q8g64, 0));
    try std.testing.expectError(error.InvalidShape, buildL2FnConstants(.hint4l, 9));
}

test "hc_unified TG floor: unified_tgs >= main_tgs across every (pack, stage, M in 1..8) except explicitly listed M5 Ultra weight-hoist wins" {
    const affine_l1 = @import("affine_q8g64_l1.zig");
    const affine_l2 = @import("affine_q8g64_l2.zig");

    for ([_]HcQuant{ .hint8, .hint4l, .q8g64 }) |quant| {
        for ([_]bool{ false, true }) |with_inj| {
            var m: u32 = 1;
            while (m <= MAX_M_ROWS) : (m += 1) {
                // ── Stage L1 ──
                const main_l1_tgs: u32 = switch (quant) {
                    .hint8, .hint4l => ugraphs.L1_HINT_TGS * m,
                    .q8g64 => blk: {
                        const rps = affine_l1.autoRps(m);
                        const ndg = SUPPORTED_N_DOWN / (8 * rps);
                        break :blk SUPPORTED_HC * (ndg + @intFromBool(with_inj)) * m;
                    },
                };
                const uni_l1 = l1Schedule(quant, with_inj, m);
                const uni_l1_tgs = uni_l1.totalTgs();

                // Explicitly listed M5 Ultra measured weight-hoist wins (132/128-TG beats main):
                //   - HINT8 L1 M=2 (-9.56%), M=4 (-4.66%), and bracketed M=3
                //   - HINT4L L1 M=2 (+0.01% PASS)
                //   - oQ4e L1 M=2 (-3.33% PASS; only with_inj=true has 132 < 136, noinj has 128 == 128)
                const is_measured_win_l1 =
                    (quant == .hint8 and (m == 2 or m == 3 or m == 4)) or
                    (quant == .hint4l and m == 2) or
                    (quant == .q8g64 and m == 2 and with_inj);

                if (is_measured_win_l1) {
                    try std.testing.expect(uni_l1_tgs < main_l1_tgs);
                } else {
                    try std.testing.expect(uni_l1_tgs >= main_l1_tgs);
                }

                // ── Stage L2 ──
                const main_l2_tgs: u32 = switch (quant) {
                    .hint8, .hint4l => ugraphs.L2_ID_TGS,
                    .q8g64 => (SUPPORTED_K / affine_l2.autoNo(m)) * m,
                };
                const uni_l2 = l2Schedule(quant, m);
                const uni_l2_tgs = uni_l2.totalTgs();
                try std.testing.expect(uni_l2_tgs >= main_l2_tgs);
            }
        }
    }
}
