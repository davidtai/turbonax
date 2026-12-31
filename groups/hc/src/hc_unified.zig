// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver `op_contract` runtime dispatch for Unified Hyper-Connections
//! (`HcL1UnifiedCore` + `HcL2UnifiedCore`, `BM = 1..8` per kernel launch, `M = 1..16` via
//! zero-new-pipeline 8-row chunking in `encodeHcL1Unified` / `encodeHcL2Unified`) across served
//! HC weight formats (`HINT8-B256F`, `AffineQ8G64`).
//!
//! Note on HINT4L checkpoints: HINT4L checkpoints store all 81 HC blocks as INT8 on disk
//! (`qwen4` `model_weights.zig:1935-1970`) and therefore use `.hint8` HC graphs. The 6 dead
//! `.hint4l` HC graphs were dropped and `.hint4l` is unrepresentable in `HcQuant`.
//!
//! All static Metal function-constant pipelines (`tnx_fc_hc_unified_rows` slot 0 = `m_rows` in
//! `1..8`) compile and bind strictly through `@import("fc_pipeline")` (`turbonax#188`).
//! For `M = 9..16`, `encodeHcL1Unified` and `encodeHcL2Unified` validate the full contract,
//! validate every `slice_m = @min(8, m_rows - m0)` slice (`m0 = 0, 8`), and compile + occupancy-check
//! all required slice pipelines BEFORE launching any slice in the same command buffer.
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
const nax_int8 = @import("nax_int8");
const ugraphs = @import("unified_graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;
const Tensor = qs.Tensor;
const HintPromptFormat = nax_int8.HintPromptFormat;

pub const Route = common.Route;
pub const DispatchError = common.DispatchError;
pub const DispatchResult = common.DispatchResult;
pub const HcQuant = ugraphs.HcQuant;

pub fn hintFormatFor(quant: HcQuant) ?HintPromptFormat {
    return switch (quant) {
        .hint4v2 => .hint4v2_s16d16,
        .hint5v2 => .hint5v2_s16d16,
        .hint6v2 => .hint6v2_s16d16,
        .hint8, .q8g64 => null,
    };
}

pub const SIMD_WIDTH: u32 = 32;
pub const TG_THREADS: u32 = ugraphs.TG_THREADS; // 256
pub const SUPPORTED_HC: u32 = ugraphs.SUPPORTED_HC; // 4
pub const SUPPORTED_HIDDEN: u32 = ugraphs.SUPPORTED_HIDDEN; // 2048
pub const SUPPORTED_K: u32 = ugraphs.SUPPORTED_K; // 8192
pub const SUPPORTED_N_DOWN: u32 = ugraphs.SUPPORTED_N_DOWN; // 256
/// Max rows per single kernel launch / static FC specialization (strictly 1..8; zero 9..16 pipelines).
pub const MAX_KERNEL_M_ROWS: u32 = ugraphs.MAX_BM; // 8
/// Max rows accepted by `encodeHcL1Unified` / `encodeHcL2Unified` (1..8 single launch; 9..16 chunked in 8-row slices).
pub const MAX_M_ROWS: u32 = 16;

const SUPPORTED_HC_I32: i32 = @intCast(SUPPORTED_HC);
const SUPPORTED_HIDDEN_I32: i32 = @intCast(SUPPORTED_HIDDEN);
const SUPPORTED_K_I32: i32 = @intCast(SUPPORTED_K);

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
    if (m_rows == 0 or m_rows > MAX_KERNEL_M_ROWS) return error.InvalidShape;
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
        .hint8, .hint4v2, .hint5v2, .hint6v2 => {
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

/// Single owner for oQ4e `.q8g64` L2 kernel selection: returns the verbatim pre-#243
/// `NO` tile width (`64` at `M = 3`, `128` at `M = 6`, `TG = 320`, `SMEM = 17408 B`) where
/// pre-#243 beats `#243` on M5 Ultra, or `null` for all other rows (`M = 1, 2, 4, 5, 7, 8`)
/// which stay on `#243` (`TG = 256`, `SMEM = 4736 B`). Chunked `M = 11` (`8 + 3`) and
/// `M = 14` (`8 + 6`) automatically route their tail slice through the same predicate.
pub fn l2Q8G64Pre243No(m_rows: u32) ?u32 {
    return switch (m_rows) {
        3 => 64,
        6 => 128,
        else => null,
    };
}

pub const L2DispatchPolicy = struct {
    use_native16: bool,
    pre243_no: ?u32,
    grid: [3]u32,
    tg: [3]u32,
    smem_bytes: u32,

    pub fn schedule(self: L2DispatchPolicy) L2Schedule {
        return .{
            .grid = self.grid,
            .tg = self.tg,
            .smem_bytes = self.smem_bytes,
        };
    }
};

/// Max rows served by a single L2 kernel launch for `quant`:
/// - All formats (`hint8`, `hint4v2`, `hint5v2`, `hint6v2`, `q8g64`): `8` (side-by-side 8-row launches for `9..16`).
/// - Native `9..16` (`HcL2Unified16Core`) is not served, slower than two launches at 16 rows, see #384.
pub fn l2MaxKernelRows(quant: HcQuant) u32 {
    _ = quant;
    return MAX_KERNEL_M_ROWS;
}

/// Single owner for Unified HC L2 dispatch, FC prewarm, and schedule selection.
/// - HINT (`hint8`, `hint4v2`, `hint5v2`, `hint6v2`), `M = 1..16`:
///   - `M = 1..8`: `HcL2UnifiedCore` (`grid = (128, 1, 1)`, `TG = 256` / `NSG = 8`, `4096 B` SMEM, FC slot 0 = `m_rows`).
///   - `M = 9..16`: `HcL2Unified16Core` (`grid = (256, 1, 1)`, `TG = 128` / `NSG = 4`, `4096 B` SMEM, FC slot 0 = `m_rows`,
///     reads `up_q` + `up_s` ONCE across both 8-row halves, zero 8+8 chunk fallback).
/// - oQ4e (`q8g64`), `M = 1..8` (per-launch; `9..16` keeps 8-row chunking in `encodeHcL2Unified`):
///   - `M = 3` (`NO = 64`) and `M = 6` (`NO = 128`): verbatim pre-#243 `HcL2UnifiedPre243Core` (`TG = 320`, `17408 B`).
///   - `M = 1, 2, 4, 5, 7, 8`: `HcL2UnifiedCore` (`grid = (1, 256, M)`, `TG = 256`, `4736 B`, `FnConstants.none`).
pub fn l2Policy(quant: HcQuant, m_rows: u32) DispatchError!L2DispatchPolicy {
    if (m_rows == 0 or m_rows > l2MaxKernelRows(quant)) return error.InvalidShape;
    switch (quant) {
        .hint8, .hint4v2, .hint5v2, .hint6v2 => {
            if (m_rows > MAX_KERNEL_M_ROWS) {
                return .{
                    .use_native16 = true,
                    .pre243_no = null,
                    .grid = .{ ugraphs.L2_16_TGS, 1, 1 },
                    .tg = .{ ugraphs.L2_16_TG_THREADS, 1, 1 },
                    .smem_bytes = ugraphs.L2_ID_SMEM_BYTES,
                };
            }
            return .{
                .use_native16 = false,
                .pre243_no = null,
                .grid = .{ ugraphs.L2_ID_TGS, 1, 1 },
                .tg = .{ TG_THREADS, 1, 1 },
                .smem_bytes = ugraphs.L2_ID_SMEM_BYTES,
            };
        },
        .q8g64 => {
            if (l2Q8G64Pre243No(m_rows)) |no| {
                return .{
                    .use_native16 = false,
                    .pre243_no = no,
                    .grid = .{ 1, SUPPORTED_K / no, m_rows },
                    .tg = .{ ugraphs.L2_AFFINE_PRE243_TG_THREADS, 1, 1 },
                    .smem_bytes = ugraphs.L2_AFFINE_PRE243_SMEM_BYTES,
                };
            }
            return .{
                .use_native16 = false,
                .pre243_no = null,
                .grid = .{ 1, ugraphs.L2_AFFINE_TGS_PER_ROW, m_rows },
                .tg = .{ TG_THREADS, 1, 1 },
                .smem_bytes = ugraphs.L2_AFFINE_SMEM_BYTES,
            };
        },
    }
}

pub const L2Schedule = struct {
    grid: [3]u32,
    tg: [3]u32,
    smem_bytes: u32,

    pub fn totalTgs(self: L2Schedule) u32 {
        return self.grid[0] * self.grid[1] * self.grid[2];
    }
};

pub fn l2Schedule(quant: HcQuant, m_rows: u32) L2Schedule {
    const policy = l2Policy(quant, m_rows) catch unreachable;
    return policy.schedule();
}

pub fn buildL1FnConstants(quant: HcQuant, m_rows: u32) DispatchError!qs.FnConstants {
    if (m_rows == 0 or m_rows > MAX_KERNEL_M_ROWS) return error.InvalidShape;
    const sched = l1Schedule(quant, true, m_rows);
    var fc: qs.FnConstants = .none;
    try fc.putInt32(ugraphs.FC_SLOT_ROWS, @intCast(sched.rows_per_tg));
    switch (quant) {
        .hint8, .hint4v2, .hint5v2, .hint6v2 => try fc.putInt32(ugraphs.FC_SLOT_ROW_PAR, @intCast(@intFromBool(sched.row_groups > 1))),
        .q8g64 => try fc.putInt32(ugraphs.FC_SLOT_RPS, @intCast(sched.rps)),
    }
    return fc;
}

pub fn buildL2FnConstants(quant: HcQuant, m_rows: u32) DispatchError!qs.FnConstants {
    const policy = try l2Policy(quant, m_rows);
    var fc: qs.FnConstants = .none;
    switch (quant) {
        .hint8, .hint4v2, .hint5v2, .hint6v2 => try fc.putInt32(ugraphs.FC_SLOT_ROWS, @intCast(m_rows)),
        .q8g64 => {
            if (policy.pre243_no) |no| {
                try fc.putInt32(ugraphs.FC_SLOT_NO, @intCast(no));
            }
        },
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

fn offsetTensor(t: Tensor, delta_bytes: usize, shape: []const i32, dt: qs.DType) DispatchError!Tensor {
    const next_off = std.math.add(usize, t.byteOffset(), delta_bytes) catch return error.InvalidShape;
    const next_host: ?[*]u8 = if (t.hostPtr()) |hp|
        @as([*]u8, @ptrCast(hp)) + delta_bytes
    else
        null;
    var v = try Tensor.initContiguous(t.mtlBuf(), next_off, next_host, shape, dt);
    v.owner = t.owner;
    return v;
}

fn sliceStreamTensor(t: Tensor, m0: u32, slice_m: u32) DispatchError!Tensor {
    const f = t.facts();
    const sm: i32 = @intCast(slice_m);
    const delta_bytes: usize = @as(usize, m0) * SUPPORTED_K * 2;
    if (f.ndim == 2 and f.shape[1] == SUPPORTED_K_I32) {
        return offsetTensor(t, delta_bytes, &.{ sm, SUPPORTED_K_I32 }, .bfloat16);
    } else if (f.ndim == 3) {
        if (f.shape[0] == 1 and f.shape[2] == SUPPORTED_K_I32) {
            return offsetTensor(t, delta_bytes, &.{ 1, sm, SUPPORTED_K_I32 }, .bfloat16);
        }
        if (f.shape[1] == SUPPORTED_HC_I32 and f.shape[2] == SUPPORTED_HIDDEN_I32) {
            return offsetTensor(t, delta_bytes, &.{ sm, SUPPORTED_HC_I32, SUPPORTED_HIDDEN_I32 }, .bfloat16);
        }
    } else if (f.ndim == 4 and f.shape[0] == 1 and f.shape[2] == SUPPORTED_HC_I32 and f.shape[3] == SUPPORTED_HIDDEN_I32) {
        return offsetTensor(t, delta_bytes, &.{ 1, sm, SUPPORTED_HC_I32, SUPPORTED_HIDDEN_I32 }, .bfloat16);
    }
    return error.InvalidShape;
}

fn sliceHiddenTensor(t: Tensor, m0: u32, slice_m: u32) DispatchError!Tensor {
    const f = t.facts();
    const sm: i32 = @intCast(slice_m);
    const delta_bytes: usize = @as(usize, m0) * SUPPORTED_HIDDEN * 2;
    if (f.ndim == 2 and f.shape[1] == SUPPORTED_HIDDEN_I32) {
        return offsetTensor(t, delta_bytes, &.{ sm, SUPPORTED_HIDDEN_I32 }, .bfloat16);
    } else if (f.ndim == 3 and f.shape[0] == 1 and f.shape[2] == SUPPORTED_HIDDEN_I32) {
        return offsetTensor(t, delta_bytes, &.{ 1, sm, SUPPORTED_HIDDEN_I32 }, .bfloat16);
    }
    return error.InvalidShape;
}

fn sliceInjVecTensor(t: Tensor, m0: u32, slice_m: u32) DispatchError!Tensor {
    const f = t.facts();
    const sm: i32 = @intCast(slice_m);
    const delta_bytes: usize = @as(usize, m0) * SUPPORTED_HC * 2;
    if (f.ndim == 2 and f.shape[1] == SUPPORTED_HC_I32) {
        return offsetTensor(t, delta_bytes, &.{ sm, SUPPORTED_HC_I32 }, .bfloat16);
    } else if (f.ndim == 3 and f.shape[0] == 1 and f.shape[2] == SUPPORTED_HC_I32) {
        return offsetTensor(t, delta_bytes, &.{ 1, sm, SUPPORTED_HC_I32 }, .bfloat16);
    } else if (f.ndim == 4 and f.shape[0] == 1 and f.shape[2] == SUPPORTED_HC_I32 and f.shape[3] == 1) {
        return offsetTensor(t, delta_bytes, &.{ 1, sm, SUPPORTED_HC_I32, 1 }, .bfloat16);
    }
    return error.InvalidShape;
}

fn slicePartTensor(t: Tensor, m0: u32, slice_m: u32, cols: u32) DispatchError!Tensor {
    const sm: i32 = @intCast(slice_m);
    const cols_i: i32 = @intCast(cols);
    const delta_bytes: usize = @as(usize, m0) * SUPPORTED_HC * cols * 4;
    return offsetTensor(t, delta_bytes, &.{ sm, SUPPORTED_HC_I32, cols_i }, .float32);
}

// =============================================================================
// 1. Unified L1 Dispatcher (`HcL1UnifiedCore`, 8 graphs, `BM = 1..8`, `M = 1..16` chunked)
// =============================================================================

pub const HcL1UnifiedSpec = struct {
    quant: HcQuant,
    /// Residual streams `[1, M, 8192]`, `[M, 8192]`, `[M, 4, 2048]`, or `[1, M, 4, 2048]`, BF16.
    h_in: Tensor,
    /// Per-stream RMSNorm weights `[4, 2048]` or `[8192]`, BF16.
    norm_w: Tensor,
    /// Down weights:
    ///   - `.hint8`: `[256, 8192]` I8
    ///   - `.hint{4,5,6}v2`: `[256, 8192 * B / 8]` U8 (`b256-plane`)
    ///   - `.q8g64`: `[256, 2048]` U32
    down_w: Tensor,
    /// Row-major micro-scale selectors `[256, 512]` U8 (required iff `.hint{4,5,6}v2`).
    down_ms: ?Tensor = null,
    /// Down scales: `[32, 256]` F32 (`.hint8` / `.hint{4,5,6}v2`) or `[256, 128]` BF16 (`.q8g64`).
    down_s: Tensor,
    /// Affine G64 down biases `[256, 128]` BF16 (required iff `.q8g64`).
    down_b: ?Tensor = null,
    /// Optional branch-inject weights: `[8192, 4]` BF16 (`.hint8`) or `[4, 2048]` U32 (`.q8g64`).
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
    /// Down partials: `[M, 4, 256]` F32 (`.hint8`) or `[M, 4, 260]` F32 (`.q8g64`), non-aliasing.
    down_part: Tensor,
    /// Inject partials `[M, 4, 4]` F32 (required iff `.hint8`; `null` for `.q8g64`), non-aliasing.
    inj_part: ?Tensor = null,
    /// RMSNorm epsilon (`.hint8` requires exact `1e-6f`; `.q8g64` requires finite `> 0`).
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
    down_ms,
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
    bundle: qs.KernelBundle,
};

pub const L1_TABLE = [_]L1Row{
    .{ .quant = .hint8, .with_write = false, .with_inj = false, .bundle = bundleFor("hc_unified_l1_hint8_noinj") },
    .{ .quant = .hint8, .with_write = false, .with_inj = true, .bundle = bundleFor("hc_unified_l1_hint8_inj") },
    .{ .quant = .hint8, .with_write = true, .with_inj = false, .bundle = bundleFor("hc_unified_l1_hint8_write_noinj") },
    .{ .quant = .hint8, .with_write = true, .with_inj = true, .bundle = bundleFor("hc_unified_l1_hint8_write_inj") },
    .{ .quant = .q8g64, .with_write = false, .with_inj = false, .bundle = bundleFor("hc_unified_l1_q8g64_noinj") },
    .{ .quant = .q8g64, .with_write = false, .with_inj = true, .bundle = bundleFor("hc_unified_l1_q8g64_inj") },
    .{ .quant = .q8g64, .with_write = true, .with_inj = false, .bundle = bundleFor("hc_unified_l1_q8g64_write_noinj") },
    .{ .quant = .q8g64, .with_write = true, .with_inj = true, .bundle = bundleFor("hc_unified_l1_q8g64_write_inj") },
    .{ .quant = .hint4v2, .with_write = false, .with_inj = false, .bundle = bundleFor("hc_unified_l1_hint4v2_noinj") },
    .{ .quant = .hint4v2, .with_write = false, .with_inj = true, .bundle = bundleFor("hc_unified_l1_hint4v2_inj") },
    .{ .quant = .hint4v2, .with_write = true, .with_inj = false, .bundle = bundleFor("hc_unified_l1_hint4v2_write_noinj") },
    .{ .quant = .hint4v2, .with_write = true, .with_inj = true, .bundle = bundleFor("hc_unified_l1_hint4v2_write_inj") },
    .{ .quant = .hint5v2, .with_write = false, .with_inj = false, .bundle = bundleFor("hc_unified_l1_hint5v2_noinj") },
    .{ .quant = .hint5v2, .with_write = false, .with_inj = true, .bundle = bundleFor("hc_unified_l1_hint5v2_inj") },
    .{ .quant = .hint5v2, .with_write = true, .with_inj = false, .bundle = bundleFor("hc_unified_l1_hint5v2_write_noinj") },
    .{ .quant = .hint5v2, .with_write = true, .with_inj = true, .bundle = bundleFor("hc_unified_l1_hint5v2_write_inj") },
    .{ .quant = .hint6v2, .with_write = false, .with_inj = false, .bundle = bundleFor("hc_unified_l1_hint6v2_noinj") },
    .{ .quant = .hint6v2, .with_write = false, .with_inj = true, .bundle = bundleFor("hc_unified_l1_hint6v2_inj") },
    .{ .quant = .hint6v2, .with_write = true, .with_inj = false, .bundle = bundleFor("hc_unified_l1_hint6v2_write_noinj") },
    .{ .quant = .hint6v2, .with_write = true, .with_inj = true, .bundle = bundleFor("hc_unified_l1_hint6v2_write_inj") },
};

const L1_ROOTS = [_]fusion.tree.Root{
    ugraphs.graph_hc_unified_l1_hint8_noinj.single,
    ugraphs.graph_hc_unified_l1_hint8_inj.single,
    ugraphs.graph_hc_unified_l1_hint8_write_noinj.single,
    ugraphs.graph_hc_unified_l1_hint8_write_inj.single,
    ugraphs.graph_hc_unified_l1_q8g64_noinj.single,
    ugraphs.graph_hc_unified_l1_q8g64_inj.single,
    ugraphs.graph_hc_unified_l1_q8g64_write_noinj.single,
    ugraphs.graph_hc_unified_l1_q8g64_write_inj.single,
    ugraphs.graph_hc_unified_l1_hint4v2_noinj.single,
    ugraphs.graph_hc_unified_l1_hint4v2_inj.single,
    ugraphs.graph_hc_unified_l1_hint4v2_write_noinj.single,
    ugraphs.graph_hc_unified_l1_hint4v2_write_inj.single,
    ugraphs.graph_hc_unified_l1_hint5v2_noinj.single,
    ugraphs.graph_hc_unified_l1_hint5v2_inj.single,
    ugraphs.graph_hc_unified_l1_hint5v2_write_noinj.single,
    ugraphs.graph_hc_unified_l1_hint5v2_write_inj.single,
    ugraphs.graph_hc_unified_l1_hint6v2_noinj.single,
    ugraphs.graph_hc_unified_l1_hint6v2_inj.single,
    ugraphs.graph_hc_unified_l1_hint6v2_write_noinj.single,
    ugraphs.graph_hc_unified_l1_hint6v2_write_inj.single,
};

const L1_KERNELS = kernelsFrom(L1Row, &L1_TABLE);

fn findL1Row(quant: HcQuant, with_write: bool, with_inj: bool) usize {
    const q_off: usize = switch (quant) {
        .hint8 => 0,
        .q8g64 => 4,
        .hint4v2 => 8,
        .hint5v2 => 12,
        .hint6v2 => 16,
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
    if (m == 0 or m > MAX_M_ROWS) return error.InvalidShape;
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
    var down_ms_elems: u64 = 0;
    var down_s_elems: u64 = 0;
    var down_b_elems: u64 = 0;
    var inj_w_elems: u64 = 0;
    var inj_s_elems: u64 = 0;
    var inj_b_elems: u64 = 0;
    var down_part_elems: u64 = 0;
    var inj_part_elems: u64 = 0;
    var with_inj: bool = false;

    switch (extra.quant) {
        .hint8, .hint4v2, .hint5v2, .hint6v2 => {
            if (@as(u32, @bitCast(extra.eps)) != ugraphs.SUPPORTED_EPS_BITS) return error.InvalidShape;
            if (facts.get(.down_b) != null or facts.get(.inj_s) != null or facts.get(.inj_b) != null) return error.InvalidShape;
            if (!op_contract.isByteOffsetAligned(hf, 16) or !op_contract.isByteOffsetAligned(nwf, 16) or
                !op_contract.isByteOffsetAligned(dsf, 4) or !op_contract.isByteOffsetAligned(n4f, 16))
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
            if (hintFormatFor(extra.quant)) |fmt| {
                try nax_int8.requireServedTrunkDecodeFormat(fmt);
                const ff = fmt.facts();
                const dmsf = facts.get(.down_ms) orelse return error.InvalidShape;
                if (dwf.dtype != .uint8 or dmsf.dtype != ff.ms_dtype) return error.InvalidDType;
                if (!op_contract.isByteOffsetAligned(dwf, ff.w_align_bytes) or
                    !op_contract.isByteOffsetAligned(dmsf, ff.ms_align_bytes))
                {
                    return error.InvalidShape;
                }
                const w_cols: i32 = @intCast(fmt.weightBytesPerRow(SUPPORTED_K));
                const ms_cols: i32 = @intCast(fmt.msLastDim(SUPPORTED_K));
                if (dwf.shape[0] != SUPPORTED_N_DOWN or dwf.shape[1] != w_cols) return error.InvalidShape;
                if (dmsf.shape[0] != SUPPORTED_N_DOWN or dmsf.shape[1] != ms_cols) return error.InvalidShape;
                down_w_elems = @as(u64, SUPPORTED_N_DOWN) * @as(u64, @intCast(w_cols));
                down_ms_elems = @as(u64, SUPPORTED_N_DOWN) * @as(u64, @intCast(ms_cols));
            } else {
                if (facts.get(.down_ms) != null) return error.InvalidShape;
                if (!op_contract.isByteOffsetAligned(dwf, 16) or !op_contract.isByteOffsetAligned(dsf, 16)) return error.InvalidShape;
                if (dwf.dtype != .int8) return error.InvalidDType;
                if (dwf.shape[0] != SUPPORTED_N_DOWN or dwf.shape[1] != SUPPORTED_K) return error.InvalidShape;
                down_w_elems = @as(u64, SUPPORTED_N_DOWN) * SUPPORTED_K;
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
            if (!op_contract.isByteOffsetAligned(dpf, 4) or !op_contract.isByteOffsetAligned(ipf, 4)) return error.InvalidShape;
            if (dpf.shape[0] != m_i or dpf.shape[1] != SUPPORTED_HC or dpf.shape[2] != SUPPORTED_N_DOWN) return error.InvalidShape;
            if (ipf.shape[0] != m_i or ipf.shape[1] != SUPPORTED_HC or ipf.shape[2] != SUPPORTED_HC) return error.InvalidShape;
            down_part_elems = try op_contract.checkedMulU64(m, @as(u64, SUPPORTED_HC) * SUPPORTED_N_DOWN);
            inj_part_elems = try op_contract.checkedMulU64(m, @as(u64, SUPPORTED_HC) * SUPPORTED_HC);
        },
        .q8g64 => {
            if (facts.get(.down_ms) != null) return error.InvalidShape;
            if (!std.math.isFinite(extra.eps) or extra.eps <= 0.0) return error.InvalidShape;
            if (!std.math.isFinite(extra.norm_add)) return error.InvalidShape;
            if (facts.get(.inj_part) != null) return error.InvalidShape;
            const dbf = facts.get(.down_b) orelse return error.InvalidShape;
            if (dwf.dtype != .uint32 or dsf.dtype != .bfloat16 or dbf.dtype != .bfloat16) return error.InvalidDType;
            const packed_k: i32 = @intCast(SUPPORTED_K / ugraphs.AFFINE_PACK_FACTOR);
            const groups_k: i32 = @intCast(SUPPORTED_K / ugraphs.AFFINE_GROUP_SIZE);
            if (dwf.shape[0] != SUPPORTED_N_DOWN or dwf.shape[1] != packed_k) return error.InvalidShape;
            if (dsf.shape[0] != SUPPORTED_N_DOWN or dsf.shape[1] != groups_k) return error.InvalidShape;
            if (dbf.shape[0] != SUPPORTED_N_DOWN or dbf.shape[1] != groups_k) return error.InvalidShape;
            if (!op_contract.isByteOffsetAligned(dwf, 8) or !op_contract.isByteOffsetAligned(dpf, 4)) return error.InvalidShape;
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
                if (!op_contract.isByteOffsetAligned(iwf, 4)) return error.InvalidShape;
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
            .down_ms = down_ms_elems,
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
const DT_U8 = op_contract.DTypeSet.only(.uint8);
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
        .down_ms = roArg(op_contract.Rank.exact(2), DT_U8, false),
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

fn l1FactsFromSpec(spec: HcL1UnifiedSpec) op_contract.Facts(HcL1UnifiedArg) {
    return .init(.{
        .h_in = spec.h_in.facts(),
        .norm_w = spec.norm_w.facts(),
        .down_w = spec.down_w.facts(),
        .down_ms = if (spec.down_ms) |t| t.facts() else null,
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
}

fn sliceL1Spec(spec: HcL1UnifiedSpec, quant: HcQuant, m0: u32, slice_m: u32) DispatchError!HcL1UnifiedSpec {
    return .{
        .quant = spec.quant,
        .h_in = try sliceStreamTensor(spec.h_in, m0, slice_m),
        .norm_w = spec.norm_w,
        .down_w = spec.down_w,
        .down_ms = spec.down_ms,
        .down_s = spec.down_s,
        .down_b = spec.down_b,
        .inj_w = spec.inj_w,
        .inj_s = spec.inj_s,
        .inj_b = spec.inj_b,
        .prev_out = if (spec.prev_out) |t| try sliceHiddenTensor(t, m0, slice_m) else null,
        .prev_inj = if (spec.prev_inj) |t| try sliceInjVecTensor(t, m0, slice_m) else null,
        .h_next = if (spec.h_next) |t| try sliceStreamTensor(t, m0, slice_m) else null,
        .n4_out = try sliceStreamTensor(spec.n4_out, m0, slice_m),
        .down_part = try slicePartTensor(spec.down_part, m0, slice_m, if (quant == .q8g64) ugraphs.AFFINE_PARTS_COLS else SUPPORTED_N_DOWN),
        .inj_part = if (spec.inj_part) |t| try slicePartTensor(t, m0, slice_m, SUPPORTED_HC) else null,
        .eps = spec.eps,
        .norm_add = spec.norm_add,
    };
}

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
        .hint8, .hint4v2, .hint5v2, .hint6v2 => {
            try enc.setTensorReadOnly(spec.down_w, comptime common.bufSlot(root, "down_q"));
            if (comptime row.quant.isHintV2()) {
                try enc.setTensorReadOnly(spec.down_ms.?, comptime common.bufSlot(root, "down_ms"));
            }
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
    if (hintFormatFor(quant)) |fmt| try nax_int8.requireServedTrunkDecodeFormat(fmt);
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
    const facts = l1FactsFromSpec(spec);
    const v = try op_contract.validate(&HC_L1_UNIFIED_CONTRACT, .metal, &facts, .{
        .quant = spec.quant,
        .eps = spec.eps,
        .norm_add = spec.norm_add,
    });
    const d = v.dims;
    if (d.m_rows > MAX_KERNEL_M_ROWS) return error.InvalidShape;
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
    const facts = l1FactsFromSpec(spec);
    const v = try op_contract.validate(&HC_L1_UNIFIED_CONTRACT, .metal, &facts, .{
        .quant = spec.quant,
        .eps = spec.eps,
        .norm_add = spec.norm_add,
    });
    const d = v.dims;
    const row = L1_TABLE[d.table_idx];
    if (d.m_rows <= MAX_KERNEL_M_ROWS) {
        const fc = try buildL1FnConstants(d.quant, d.m_rows);
        const pso = try fc_pipeline.compileStaticFc(dev, cache, row.bundle, &fc);
        return encodeHcL1UnifiedWithPso(enc, pso, spec);
    }

    // M = 9..16: chunk into independent `slice_m = @min(8, m_rows - m0)` launches (ZERO new pipelines).
    // Validate ALL slice contracts and compile/check ALL slice pipelines BEFORE any GPU launch.
    const max_chunks = (MAX_M_ROWS + MAX_KERNEL_M_ROWS - 1) / MAX_KERNEL_M_ROWS;
    var slice_specs: [max_chunks]HcL1UnifiedSpec = undefined;
    var slice_psos: [max_chunks]qs.Pipeline = undefined;
    var n_chunks: usize = 0;

    var m0: u32 = 0;
    while (m0 < d.m_rows) {
        const slice_m: u32 = @min(MAX_KERNEL_M_ROWS, d.m_rows - m0);
        const s_spec = try sliceL1Spec(spec, d.quant, m0, slice_m);
        const s_facts = l1FactsFromSpec(s_spec);
        const s_v = try op_contract.validate(&HC_L1_UNIFIED_CONTRACT, .metal, &s_facts, .{
            .quant = s_spec.quant,
            .eps = s_spec.eps,
            .norm_add = s_spec.norm_add,
        });
        if (s_v.dims.m_rows != slice_m or s_v.dims.table_idx != d.table_idx) return error.InvalidShape;
        const sched = l1Schedule(d.quant, d.with_inj, slice_m);
        const fc = try buildL1FnConstants(d.quant, slice_m);
        const pso = try fc_pipeline.compileStaticFc(dev, cache, row.bundle, &fc);
        if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < sched.tg[0]) return error.OccupancyFloorFailed;
        slice_specs[n_chunks] = s_spec;
        slice_psos[n_chunks] = pso;
        n_chunks += 1;
        m0 += slice_m;
    }

    var res: DispatchResult = undefined;
    for (0..n_chunks) |ci| {
        res = try encodeHcL1UnifiedWithPso(enc, slice_psos[ci], slice_specs[ci]);
    }
    return res;
}

// =============================================================================
// 2. Unified L2 Dispatcher (`HcL2UnifiedCore`, 4 graphs, `BM = 1..8`, `M = 1..16` chunked)
// =============================================================================

pub const HcL2UnifiedSpec = struct {
    quant: HcQuant,
    /// Down partials: `[M, 4, 256]` F32 (`.hint8`) or `[M, 4, 260]` F32 (`.q8g64`).
    down_part: Tensor,
    /// Up weights:
    ///   - `.hint8`: JHS `[2048, 4, 256]` I8
    ///   - `.hint{4,5,6}v2`: standard on-disk `[8192, 256 * B / 8]` or `[4, 2048, 256 * B / 8]` U8 (`b256-plane`, ZERO JHS transpose)
    ///   - `.q8g64`: stream-major `[8192, 64]` U32
    up_w: Tensor,
    /// Row-major micro-scale selectors `[8192, 16]` or `[4, 2048, 16]` U8 (required iff `.hint{4,5,6}v2`).
    up_ms: ?Tensor = null,
    /// Up scales: JHS `[2048, 4]` F32 (`.hint8`), standard `[8192]` / `[1, 8192]` / `[4, 2048]` F32 (`.hint{4,5,6}v2`), or `[8192, 4]` BF16 (`.q8g64`).
    up_s: Tensor,
    /// Affine G64 up biases `[8192, 4]` BF16 (required iff `.q8g64`).
    up_b: ?Tensor = null,
    /// Normalized streams (`n4` / `xn`), BF16.
    n4: Tensor,
    /// Optional inject partials `[M, 4, 4]` F32 (`.hint8` with inject; `null` for `.q8g64`).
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
    up_ms,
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
    pre243: bool = false,
    native16: bool = false,
    bundle: qs.KernelBundle,
};

pub const L2_TABLE = [_]L2Row{
    .{ .quant = .hint8, .with_inj = false, .bundle = bundleFor("hc_unified_l2_hint8_noinj") },
    .{ .quant = .hint8, .with_inj = true, .bundle = bundleFor("hc_unified_l2_hint8_inj") },
    .{ .quant = .hint8, .with_inj = false, .native16 = true, .bundle = bundleFor("hc_unified_l2_16_hint8_noinj") },
    .{ .quant = .hint8, .with_inj = true, .native16 = true, .bundle = bundleFor("hc_unified_l2_16_hint8_inj") },
    .{ .quant = .q8g64, .with_inj = false, .bundle = bundleFor("hc_unified_l2_q8g64_noinj") },
    .{ .quant = .q8g64, .with_inj = true, .bundle = bundleFor("hc_unified_l2_q8g64_inj") },
    .{ .quant = .q8g64, .with_inj = false, .pre243 = true, .bundle = bundleFor("hc_unified_l2_q8g64_pre243_noinj") },
    .{ .quant = .q8g64, .with_inj = true, .pre243 = true, .bundle = bundleFor("hc_unified_l2_q8g64_pre243_inj") },
    .{ .quant = .hint4v2, .with_inj = false, .bundle = bundleFor("hc_unified_l2_hint4v2_noinj") },
    .{ .quant = .hint4v2, .with_inj = true, .bundle = bundleFor("hc_unified_l2_hint4v2_inj") },
    .{ .quant = .hint5v2, .with_inj = false, .bundle = bundleFor("hc_unified_l2_hint5v2_noinj") },
    .{ .quant = .hint5v2, .with_inj = true, .bundle = bundleFor("hc_unified_l2_hint5v2_inj") },
    .{ .quant = .hint6v2, .with_inj = false, .bundle = bundleFor("hc_unified_l2_hint6v2_noinj") },
    .{ .quant = .hint6v2, .with_inj = true, .bundle = bundleFor("hc_unified_l2_hint6v2_inj") },
    .{ .quant = .hint4v2, .with_inj = false, .native16 = true, .bundle = bundleFor("hc_unified_l2_16_hint4v2_noinj") },
    .{ .quant = .hint4v2, .with_inj = true, .native16 = true, .bundle = bundleFor("hc_unified_l2_16_hint4v2_inj") },
    .{ .quant = .hint5v2, .with_inj = false, .native16 = true, .bundle = bundleFor("hc_unified_l2_16_hint5v2_noinj") },
    .{ .quant = .hint5v2, .with_inj = true, .native16 = true, .bundle = bundleFor("hc_unified_l2_16_hint5v2_inj") },
    .{ .quant = .hint6v2, .with_inj = false, .native16 = true, .bundle = bundleFor("hc_unified_l2_16_hint6v2_noinj") },
    .{ .quant = .hint6v2, .with_inj = true, .native16 = true, .bundle = bundleFor("hc_unified_l2_16_hint6v2_inj") },
};

const L2_ROOTS = [_]fusion.tree.Root{
    ugraphs.graph_hc_unified_l2_hint8_noinj.single,
    ugraphs.graph_hc_unified_l2_hint8_inj.single,
    ugraphs.graph_hc_unified_l2_16_hint8_noinj.single,
    ugraphs.graph_hc_unified_l2_16_hint8_inj.single,
    ugraphs.graph_hc_unified_l2_q8g64_noinj.single,
    ugraphs.graph_hc_unified_l2_q8g64_inj.single,
    ugraphs.graph_hc_unified_l2_q8g64_pre243_noinj.single,
    ugraphs.graph_hc_unified_l2_q8g64_pre243_inj.single,
    ugraphs.graph_hc_unified_l2_hint4v2_noinj.single,
    ugraphs.graph_hc_unified_l2_hint4v2_inj.single,
    ugraphs.graph_hc_unified_l2_hint5v2_noinj.single,
    ugraphs.graph_hc_unified_l2_hint5v2_inj.single,
    ugraphs.graph_hc_unified_l2_hint6v2_noinj.single,
    ugraphs.graph_hc_unified_l2_hint6v2_inj.single,
    ugraphs.graph_hc_unified_l2_16_hint4v2_noinj.single,
    ugraphs.graph_hc_unified_l2_16_hint4v2_inj.single,
    ugraphs.graph_hc_unified_l2_16_hint5v2_noinj.single,
    ugraphs.graph_hc_unified_l2_16_hint5v2_inj.single,
    ugraphs.graph_hc_unified_l2_16_hint6v2_noinj.single,
    ugraphs.graph_hc_unified_l2_16_hint6v2_inj.single,
};

const L2_KERNELS = kernelsFrom(L2Row, &L2_TABLE);

pub fn findL2Row(quant: HcQuant, with_inj: bool, m_rows: u32) ?usize {
    const want_native16 = (m_rows > MAX_KERNEL_M_ROWS and m_rows <= l2MaxKernelRows(quant));
    const want_pre243 = (quant == .q8g64 and l2Q8G64Pre243No(m_rows) != null);
    for (L2_TABLE, 0..) |row, idx| {
        if (row.quant == quant and row.with_inj == with_inj and row.pre243 == want_pre243 and row.native16 == want_native16) {
            return idx;
        }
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
    if (m == 0 or m > MAX_M_ROWS) return error.InvalidShape;
    if (dpf.shape[1] != SUPPORTED_HC) return error.InvalidShape;
    const m_i: i32 = @intCast(m);

    if (try parseStreamRows(n4f) != m) return error.InvalidShape;
    try checkMixedShape(mxf, m);

    var up_w_elems: u64 = 0;
    var up_ms_elems: u64 = 0;
    var up_s_elems: u64 = 0;
    var up_b_elems: u64 = 0;
    var down_part_elems: u64 = 0;
    var inj_part_elems: u64 = 0;
    var with_inj: bool = false;

    switch (extra.quant) {
        .hint8, .hint4v2, .hint5v2, .hint6v2 => {
            if (facts.get(.up_b) != null) return error.InvalidShape;
            if (dpf.shape[2] != SUPPORTED_N_DOWN) return error.InvalidShape;
            if (!op_contract.isByteOffsetAligned(dpf, 16) or !op_contract.isByteOffsetAligned(usf, 4)) {
                return error.InvalidShape;
            }
            if (hintFormatFor(extra.quant)) |fmt| {
                try nax_int8.requireServedTrunkDecodeFormat(fmt);
                const ff = fmt.facts();
                const umsf = facts.get(.up_ms) orelse return error.InvalidShape;
                if (uwf.dtype != .uint8 or umsf.dtype != ff.ms_dtype) return error.InvalidDType;
                if (!op_contract.isByteOffsetAligned(uwf, ff.w_align_bytes) or
                    !op_contract.isByteOffsetAligned(umsf, ff.ms_align_bytes))
                {
                    return error.InvalidShape;
                }
                const w_cols: i32 = @intCast(fmt.weightBytesPerRow(SUPPORTED_N_DOWN));
                const ms_cols: i32 = @intCast(fmt.msLastDim(SUPPORTED_N_DOWN));
                const valid_uw = (uwf.ndim == 2 and uwf.shape[0] == SUPPORTED_K and uwf.shape[1] == w_cols) or
                    (uwf.ndim == 3 and uwf.shape[0] == SUPPORTED_HC and uwf.shape[1] == SUPPORTED_HIDDEN and uwf.shape[2] == w_cols);
                if (!valid_uw) return error.InvalidShape;
                const valid_ums = (umsf.ndim == 2 and umsf.shape[0] == SUPPORTED_K and umsf.shape[1] == ms_cols) or
                    (umsf.ndim == 3 and umsf.shape[0] == SUPPORTED_HC and umsf.shape[1] == SUPPORTED_HIDDEN and umsf.shape[2] == ms_cols);
                if (!valid_ums) return error.InvalidShape;
                up_w_elems = @as(u64, SUPPORTED_K) * @as(u64, @intCast(w_cols));
                up_ms_elems = @as(u64, SUPPORTED_K) * @as(u64, @intCast(ms_cols));

                if (usf.dtype != .float32) return error.InvalidDType;
                const valid_us = (usf.ndim == 1 and usf.shape[0] == SUPPORTED_K) or
                    (usf.ndim == 2 and usf.shape[0] == 1 and usf.shape[1] == SUPPORTED_K) or
                    (usf.ndim == 2 and usf.shape[0] == SUPPORTED_HC and usf.shape[1] == SUPPORTED_HIDDEN);
                if (!valid_us) return error.InvalidShape;
            } else {
                if (facts.get(.up_ms) != null) return error.InvalidShape;
                if (!op_contract.isByteOffsetAligned(uwf, 16)) return error.InvalidShape;
                if (uwf.dtype != .int8) return error.InvalidDType;
                if (uwf.ndim != 3 or uwf.shape[0] != SUPPORTED_HIDDEN or uwf.shape[1] != SUPPORTED_HC or uwf.shape[2] != SUPPORTED_N_DOWN) {
                    return error.InvalidShape;
                }
                up_w_elems = @as(u64, SUPPORTED_HIDDEN) * SUPPORTED_HC * SUPPORTED_N_DOWN;

                if (usf.dtype != .float32) return error.InvalidDType;
                if (usf.ndim != 2 or usf.shape[0] != SUPPORTED_HIDDEN or usf.shape[1] != SUPPORTED_HC) return error.InvalidShape;
            }
            up_s_elems = @as(u64, SUPPORTED_HIDDEN) * SUPPORTED_HC;
            down_part_elems = try op_contract.checkedMulU64(m, @as(u64, SUPPORTED_HC) * SUPPORTED_N_DOWN);

            const has_ip = facts.get(.inj_part) != null;
            const has_ij = facts.get(.inj) != null;
            if (has_ip != has_ij) return error.InvalidShape;
            with_inj = has_ip;
            if (with_inj) {
                const ipf = facts.get(.inj_part).?;
                if (!op_contract.isByteOffsetAligned(ipf, 4)) return error.InvalidShape;
                if (ipf.shape[0] != m_i or ipf.shape[1] != SUPPORTED_HC or ipf.shape[2] != SUPPORTED_HC) return error.InvalidShape;
                try checkInjVecShape(facts.get(.inj).?, m);
                inj_part_elems = try op_contract.checkedMulU64(m, @as(u64, SUPPORTED_HC) * SUPPORTED_HC);
            }
        },
        .q8g64 => {
            if (facts.get(.up_ms) != null) return error.InvalidShape;
            if (!std.math.isFinite(extra.inv_hc) or extra.inv_hc <= 0.0) return error.InvalidShape;
            if (facts.get(.inj_part) != null) return error.InvalidShape;
            if (dpf.shape[2] != ugraphs.AFFINE_PARTS_COLS) return error.InvalidShape;
            const ubf = facts.get(.up_b) orelse return error.InvalidShape;
            if (uwf.dtype != .uint32 or usf.dtype != .bfloat16 or ubf.dtype != .bfloat16) return error.InvalidDType;
            const packed_r: i32 = @intCast(SUPPORTED_N_DOWN / ugraphs.AFFINE_PACK_FACTOR); // 64
            const groups_r: i32 = @intCast(SUPPORTED_N_DOWN / ugraphs.AFFINE_GROUP_SIZE); // 4
            if (uwf.ndim != 2 or uwf.shape[0] != SUPPORTED_K or uwf.shape[1] != packed_r) return error.InvalidShape;
            if (usf.ndim != 2 or usf.shape[0] != SUPPORTED_K or usf.shape[1] != groups_r) return error.InvalidShape;
            if (ubf.ndim != 2 or ubf.shape[0] != SUPPORTED_K or ubf.shape[1] != groups_r) return error.InvalidShape;
            if (!op_contract.isByteOffsetAligned(uwf, 16) or !op_contract.isByteOffsetAligned(dpf, 4)) return error.InvalidShape;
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

    const tidx = findL2Row(extra.quant, with_inj, m) orelse return error.InvalidShape;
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
            .up_ms = up_ms_elems,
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
        .up_ms = roArg(op_contract.Rank.range(2, 3), DT_U8, false),
        .up_s = roArg(op_contract.Rank.range(1, 2), DT_L1_S, true),
        .up_b = roArg(op_contract.Rank.exact(2), DT_BF16, false),
        .n4 = roArg(op_contract.Rank.range(2, 4), DT_BF16, true),
        .inj_part = roArg(op_contract.Rank.exact(3), DT_F32, false),
        .mixed = woArg(op_contract.Rank.range(2, 3), DT_BF16, true),
        .inj = woArg(op_contract.Rank.range(1, 4), DT_BF16, false),
    }),
    .kernels = .init(.{ .metal = &L2_KERNELS }),
    .dims = validateL2Dims,
};

fn l2FactsFromSpec(spec: HcL2UnifiedSpec) op_contract.Facts(HcL2UnifiedArg) {
    return .init(.{
        .down_part = spec.down_part.facts(),
        .up_w = spec.up_w.facts(),
        .up_ms = if (spec.up_ms) |t| t.facts() else null,
        .up_s = spec.up_s.facts(),
        .up_b = if (spec.up_b) |t| t.facts() else null,
        .n4 = spec.n4.facts(),
        .inj_part = if (spec.inj_part) |t| t.facts() else null,
        .mixed = spec.mixed.facts(),
        .inj = if (spec.inj) |t| t.facts() else null,
    });
}

fn sliceL2Spec(spec: HcL2UnifiedSpec, quant: HcQuant, m0: u32, slice_m: u32) DispatchError!HcL2UnifiedSpec {
    return .{
        .quant = spec.quant,
        .down_part = try slicePartTensor(spec.down_part, m0, slice_m, if (quant == .q8g64) ugraphs.AFFINE_PARTS_COLS else SUPPORTED_N_DOWN),
        .up_w = spec.up_w,
        .up_ms = spec.up_ms,
        .up_s = spec.up_s,
        .up_b = spec.up_b,
        .n4 = try sliceStreamTensor(spec.n4, m0, slice_m),
        .inj_part = if (spec.inj_part) |t| try slicePartTensor(t, m0, slice_m, SUPPORTED_HC) else null,
        .mixed = try sliceHiddenTensor(spec.mixed, m0, slice_m),
        .inj = if (spec.inj) |t| try sliceInjVecTensor(t, m0, slice_m) else null,
        .inv_hc = spec.inv_hc,
    };
}

fn bindL2Variant(
    comptime idx: usize,
    enc: *qs.Encoder,
    spec: HcL2UnifiedSpec,
    dims: HcL2UnifiedDims,
) DispatchError!void {
    const root = L2_ROOTS[idx];
    const row = L2_TABLE[idx];
    switch (comptime row.quant) {
        .hint8, .hint4v2, .hint5v2, .hint6v2 => {
            try enc.setTensorReadOnly(spec.down_part, comptime common.bufSlot(root, "down_part"));
            try enc.setTensorReadOnly(spec.up_w, comptime common.bufSlot(root, "up_q"));
            if (comptime row.quant.isHintV2()) {
                try enc.setTensorReadOnly(spec.up_ms.?, comptime common.bufSlot(root, "up_ms"));
            }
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
    if (hintFormatFor(quant)) |fmt| try nax_int8.requireServedTrunkDecodeFormat(fmt);
    const policy = try l2Policy(quant, m_rows);
    const tidx = findL2Row(quant, with_inj, m_rows) orelse return error.InvalidShape;
    const fc = try buildL2FnConstants(quant, m_rows);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, L2_TABLE[tidx].bundle, &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < policy.tg[0]) return error.OccupancyFloorFailed;
    return pso;
}

/// Single-owner prewarm of the full served Unified HC pipeline set for `quant` across every
/// L1 (`m_rows in 1..MAX_KERNEL_M_ROWS`) and L2 (`m_rows in 1..MAX_M_ROWS`) specialization, so
/// downstream engines (`qwen4`) and parity gates cover `M = 1..16` with `rt_jit == 0` and
/// `prewarm_late_fc == 0` without duplicating the M-to-function-constant map.
pub fn prewarmHcUnifiedAll(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    quant: HcQuant,
) DispatchError!usize {
    if (hintFormatFor(quant)) |fmt| try nax_int8.requireServedTrunkDecodeFormat(fmt);
    var count: usize = 0;
    for ([_]bool{ false, true }) |with_write| {
        for ([_]bool{ false, true }) |with_inj| {
            var m: u32 = 1;
            while (m <= MAX_KERNEL_M_ROWS) : (m += 1) {
                _ = try prewarmHcL1UnifiedFc(dev, cache, quant, with_write, with_inj, m);
                count += 1;
            }
        }
    }
    for ([_]bool{ false, true }) |with_inj| {
        var m: u32 = 1;
        while (m <= l2MaxKernelRows(quant)) : (m += 1) {
            _ = try prewarmHcL2UnifiedFc(dev, cache, quant, with_inj, m);
            count += 1;
        }
    }
    return count;
}

pub fn encodeHcL2UnifiedWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: HcL2UnifiedSpec,
) DispatchError!DispatchResult {
    const facts = l2FactsFromSpec(spec);
    const v = try op_contract.validate(&HC_L2_UNIFIED_CONTRACT, .metal, &facts, .{
        .quant = spec.quant,
        .inv_hc = spec.inv_hc,
    });
    const d = v.dims;
    const policy = try l2Policy(d.quant, d.m_rows);
    const row = L2_TABLE[d.table_idx];
    const sched = policy.schedule();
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
    const facts = l2FactsFromSpec(spec);
    const v = try op_contract.validate(&HC_L2_UNIFIED_CONTRACT, .metal, &facts, .{
        .quant = spec.quant,
        .inv_hc = spec.inv_hc,
    });
    const d = v.dims;
    const max_kernel_rows = l2MaxKernelRows(d.quant);
    if (d.m_rows <= max_kernel_rows) {
        const policy = try l2Policy(d.quant, d.m_rows);
        const row = L2_TABLE[d.table_idx];
        const fc = try buildL2FnConstants(d.quant, d.m_rows);
        const pso = try fc_pipeline.compileStaticFc(dev, cache, row.bundle, &fc);
        if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < policy.tg[0]) return error.OccupancyFloorFailed;
        return encodeHcL2UnifiedWithPso(enc, pso, spec);
    }

    // oQ4e `.q8g64` M = 9..16: keep existing 8-row chunking unchanged (preserves `M = 11` = 8 + 3 pre243
    // and `M = 14` = 8 + 6 pre243). HINT quants have `max_kernel_rows == MAX_M_ROWS (16)` and never enter here.
    const max_chunks = (MAX_M_ROWS + MAX_KERNEL_M_ROWS - 1) / MAX_KERNEL_M_ROWS;
    var slice_specs: [max_chunks]HcL2UnifiedSpec = undefined;
    var slice_psos: [max_chunks]qs.Pipeline = undefined;
    var n_chunks: usize = 0;

    var m0: u32 = 0;
    while (m0 < d.m_rows) {
        const slice_m: u32 = @min(MAX_KERNEL_M_ROWS, d.m_rows - m0);
        const s_spec = try sliceL2Spec(spec, d.quant, m0, slice_m);
        const s_facts = l2FactsFromSpec(s_spec);
        const s_v = try op_contract.validate(&HC_L2_UNIFIED_CONTRACT, .metal, &s_facts, .{
            .quant = s_spec.quant,
            .inv_hc = s_spec.inv_hc,
        });
        if (s_v.dims.m_rows != slice_m or s_v.dims.quant != d.quant or s_v.dims.with_inj != d.with_inj) return error.InvalidShape;
        const s_row = L2_TABLE[s_v.dims.table_idx];
        const sched = l2Schedule(d.quant, slice_m);
        const fc = try buildL2FnConstants(d.quant, slice_m);
        const pso = try fc_pipeline.compileStaticFc(dev, cache, s_row.bundle, &fc);
        if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < sched.tg[0]) return error.OccupancyFloorFailed;
        slice_specs[n_chunks] = s_spec;
        slice_psos[n_chunks] = pso;
        n_chunks += 1;
        m0 += slice_m;
    }

    var res: DispatchResult = undefined;
    for (0..n_chunks) |ci| {
        res = try encodeHcL2UnifiedWithPso(enc, slice_psos[ci], slice_specs[ci]);
    }
    return res;
}

comptime {
    if (L1_TABLE.len != 20 or L2_TABLE.len != 20 or ugraphs.GRAPHS.len != 40) {
        @compileError("hc_unified must register exactly 40 unified HC graphs (20 L1 + 20 L2)");
    }
    if (L1_TABLE.len + L2_TABLE.len != ugraphs.GRAPHS.len) {
        @compileError("hc_unified dispatch tables must cover 100% of unified_graphs.GRAPHS");
    }
}

// =============================================================================
// 3. Host Unit + Negative-Contract Tests (zero GPU required)
// =============================================================================

fn makeDummyTensor(shape: []const i32, dtype: qs.DType, buf_id: usize) Tensor {
    return Tensor.initContiguous(@ptrFromInt(buf_id * 0x100000), 0, null, shape, dtype) catch unreachable;
}

test "hc_unified L1 contract: validates HINT8 and oQ4e across M=1..16 (8-row chunking for 9..16) and refuses M==0, M>16, wrong quant args, partial write/inj, and aliases" {
    // 1. HINT8 M=1..8 valid
    const h8_base: op_contract.Facts(HcL1UnifiedArg) = .init(.{
        .h_in = common.makeFakeFacts(&.{ 1, 8, 8192 }, .bfloat16, 1),
        .norm_w = common.makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 2),
        .down_w = common.makeFakeFacts(&.{ 256, 8192 }, .int8, 3),
        .down_ms = null,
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

    // M = 9, 12, 16 accepted by dispatch contract; M == 0 and M == 17 refused fail-closed!
    for ([_]usize{ 9, 12, 16 }) |m_chunked| {
        const h8_m: op_contract.Facts(HcL1UnifiedArg) = .init(.{
            .h_in = common.makeFakeFacts(&.{ 1, m_chunked, 8192 }, .bfloat16, 1),
            .norm_w = common.makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 2),
            .down_w = common.makeFakeFacts(&.{ 256, 8192 }, .int8, 3),
            .down_ms = null,
            .down_s = common.makeFakeFacts(&.{ 32, 256 }, .float32, 4),
            .down_b = null,
            .inj_w = common.makeFakeFacts(&.{ 8192, 4 }, .bfloat16, 5),
            .inj_s = null,
            .inj_b = null,
            .prev_out = common.makeFakeFacts(&.{ 1, m_chunked, 2048 }, .bfloat16, 6),
            .prev_inj = common.makeFakeFacts(&.{ 1, m_chunked, 4, 1 }, .bfloat16, 7),
            .h_next = common.makeFakeFacts(&.{ 1, m_chunked, 8192 }, .bfloat16, 8),
            .n4_out = common.makeFakeFacts(&.{ 1, m_chunked, 4, 2048 }, .bfloat16, 9),
            .down_part = common.makeFakeFacts(&.{ m_chunked, 4, 256 }, .float32, 10),
            .inj_part = common.makeFakeFacts(&.{ m_chunked, 4, 4 }, .float32, 11),
        });
        const ok_m = try op_contract.validate(&HC_L1_UNIFIED_CONTRACT, .metal, &h8_m, .{ .quant = .hint8 });
        try std.testing.expectEqual(@as(u32, @intCast(m_chunked)), ok_m.dims.m_rows);
    }

    var bad_m0 = h8_base;
    bad_m0.set(.h_in, common.makeFakeFacts(&.{ 1, 0, 8192 }, .bfloat16, 1));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L1_UNIFIED_CONTRACT, .metal, &bad_m0, .{ .quant = .hint8 }));

    var bad_m17 = h8_base;
    bad_m17.set(.h_in, common.makeFakeFacts(&.{ 1, 17, 8192 }, .bfloat16, 1));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L1_UNIFIED_CONTRACT, .metal, &bad_m17, .{ .quant = .hint8 }));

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

    // 2. oQ4e Q8-G64 valid (including M = 16) & partial inject / wrong dtype / NaN norm_add refused
    const q8_base: op_contract.Facts(HcL1UnifiedArg) = .init(.{
        .h_in = common.makeFakeFacts(&.{ 1, 5, 8192 }, .bfloat16, 1),
        .norm_w = common.makeFakeFacts(&.{8192}, .bfloat16, 2),
        .down_w = common.makeFakeFacts(&.{ 256, 2048 }, .uint32, 3),
        .down_ms = null,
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

    // 4-byte alignment checks for float*/uint32_t* casts in L1 (`dpf`, `ipf`, `.q8g64` `iwf`).
    {
        var bad_h8_dp = h8_base;
        var dp_mis = common.makeFakeFacts(&.{ 8, 4, 256 }, .float32, 10);
        dp_mis.byte_offset = 2;
        bad_h8_dp.set(.down_part, dp_mis);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L1_UNIFIED_CONTRACT, .metal, &bad_h8_dp, .{ .quant = .hint8 }));

        var bad_h8_ip = h8_base;
        var ip_mis = common.makeFakeFacts(&.{ 8, 4, 4 }, .float32, 11);
        ip_mis.byte_offset = 2;
        bad_h8_ip.set(.inj_part, ip_mis);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L1_UNIFIED_CONTRACT, .metal, &bad_h8_ip, .{ .quant = .hint8 }));

        var bad_q8_dp = q8_base;
        var q8_dp_mis = common.makeFakeFacts(&.{ 5, 4, 260 }, .float32, 13);
        q8_dp_mis.byte_offset = 2;
        bad_q8_dp.set(.down_part, q8_dp_mis);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L1_UNIFIED_CONTRACT, .metal, &bad_q8_dp, .{ .quant = .q8g64 }));

        var bad_q8_iw = q8_base;
        var q8_iw_mis = common.makeFakeFacts(&.{ 4, 2048 }, .uint32, 6);
        q8_iw_mis.byte_offset = 2;
        bad_q8_iw.set(.inj_w, q8_iw_mis);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L1_UNIFIED_CONTRACT, .metal, &bad_q8_iw, .{ .quant = .q8g64 }));
    }

    // Verify 8-row slicing for M=12 produces exact byte offsets and valid sub-contracts.
    const l1_m12: HcL1UnifiedSpec = .{
        .quant = .hint8,
        .h_in = makeDummyTensor(&.{ 1, 12, 8192 }, .bfloat16, 1),
        .norm_w = makeDummyTensor(&.{ 4, 2048 }, .bfloat16, 2),
        .down_w = makeDummyTensor(&.{ 256, 8192 }, .int8, 3),
        .down_s = makeDummyTensor(&.{ 32, 256 }, .float32, 4),
        .inj_w = makeDummyTensor(&.{ 8192, 4 }, .bfloat16, 5),
        .prev_out = makeDummyTensor(&.{ 1, 12, 2048 }, .bfloat16, 6),
        .prev_inj = makeDummyTensor(&.{ 1, 12, 4, 1 }, .bfloat16, 7),
        .h_next = makeDummyTensor(&.{ 1, 12, 8192 }, .bfloat16, 8),
        .n4_out = makeDummyTensor(&.{ 12, 4, 2048 }, .bfloat16, 9),
        .down_part = makeDummyTensor(&.{ 12, 4, 256 }, .float32, 10),
        .inj_part = makeDummyTensor(&.{ 12, 4, 4 }, .float32, 11),
    };
    const s1 = try sliceL1Spec(l1_m12, .hint8, 8, 4);
    try std.testing.expectEqual(@as(usize, 8 * SUPPORTED_K * 2), s1.h_in.byteOffset());
    try std.testing.expectEqual(@as(usize, 8 * SUPPORTED_HIDDEN * 2), s1.prev_out.?.byteOffset());
    try std.testing.expectEqual(@as(usize, 8 * SUPPORTED_HC * 2), s1.prev_inj.?.byteOffset());
    try std.testing.expectEqual(@as(usize, 8 * SUPPORTED_HC * SUPPORTED_N_DOWN * 4), s1.down_part.byteOffset());
    try std.testing.expectEqual(@as(usize, 8 * SUPPORTED_HC * SUPPORTED_HC * 4), s1.inj_part.?.byteOffset());
    const s1_facts = l1FactsFromSpec(s1);
    const s1_v = try op_contract.validate(&HC_L1_UNIFIED_CONTRACT, .metal, &s1_facts, .{ .quant = .hint8 });
    try std.testing.expectEqual(@as(u32, 4), s1_v.dims.m_rows);
}

test "hc_unified L2 contract: validates HINT8 and oQ4e across M=1..16 (128 TGs for HINT8) and refuses M==0, M>16, bad layouts, and aliases" {
    // 1. HINT8 M=8
    const h8_base: op_contract.Facts(HcL2UnifiedArg) = .init(.{
        .down_part = common.makeFakeFacts(&.{ 8, 4, 256 }, .float32, 1),
        .up_w = common.makeFakeFacts(&.{ 2048, 4, 256 }, .int8, 2),
        .up_ms = null,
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
    try std.testing.expectEqual(@as(u32, 128), l2Schedule(.hint8, ok_h8.dims.m_rows).totalTgs());

    // M = 9, 12, 16 valid; M == 0 and M == 17 refused fail-closed
    for ([_]usize{ 9, 12, 16 }) |m_chunked| {
        const h8_m: op_contract.Facts(HcL2UnifiedArg) = .init(.{
            .down_part = common.makeFakeFacts(&.{ m_chunked, 4, 256 }, .float32, 1),
            .up_w = common.makeFakeFacts(&.{ 2048, 4, 256 }, .int8, 2),
            .up_ms = null,
            .up_s = common.makeFakeFacts(&.{ 2048, 4 }, .float32, 3),
            .up_b = null,
            .n4 = common.makeFakeFacts(&.{ 1, m_chunked, 4, 2048 }, .bfloat16, 4),
            .inj_part = common.makeFakeFacts(&.{ m_chunked, 4, 4 }, .float32, 5),
            .mixed = common.makeFakeFacts(&.{ 1, m_chunked, 2048 }, .bfloat16, 6),
            .inj = common.makeFakeFacts(&.{ 1, m_chunked, 4, 1 }, .bfloat16, 8),
        });
        const ok_m = try op_contract.validate(&HC_L2_UNIFIED_CONTRACT, .metal, &h8_m, .{ .quant = .hint8 });
        try std.testing.expectEqual(@as(u32, @intCast(m_chunked)), ok_m.dims.m_rows);
    }

    var bad_m0 = h8_base;
    bad_m0.set(.down_part, common.makeFakeFacts(&.{ 0, 4, 256 }, .float32, 1));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L2_UNIFIED_CONTRACT, .metal, &bad_m0, .{ .quant = .hint8 }));

    var bad_m17 = h8_base;
    bad_m17.set(.down_part, common.makeFakeFacts(&.{ 17, 4, 256 }, .float32, 1));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L2_UNIFIED_CONTRACT, .metal, &bad_m17, .{ .quant = .hint8 }));

    // Pre-transpose [4, 2048, 256] refused
    var bad_layout = h8_base;
    bad_layout.set(.up_w, common.makeFakeFacts(&.{ 4, 2048, 256 }, .int8, 2));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L2_UNIFIED_CONTRACT, .metal, &bad_layout, .{ .quant = .hint8 }));

    // 2. oQ4e Q8-G64 valid; alias refused
    const q8_base: op_contract.Facts(HcL2UnifiedArg) = .init(.{
        .down_part = common.makeFakeFacts(&.{ 4, 4, 260 }, .float32, 1),
        .up_w = common.makeFakeFacts(&.{ 8192, 64 }, .uint32, 2),
        .up_ms = null,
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
    try std.testing.expectEqual(@as(u32, 1024), l2Schedule(.q8g64, ok_q8.dims.m_rows).totalTgs());

    var bad_q8_alias = q8_base;
    bad_q8_alias.set(.mixed, common.makeFakeFacts(&.{ 1, 4, 2048 }, .bfloat16, 5));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L2_UNIFIED_CONTRACT, .metal, &bad_q8_alias, .{ .quant = .q8g64 }));

    // 4-byte alignment checks for float* casts in L2 (`.hint8` `usf`/`ipf`, `.q8g64` `dpf`).
    {
        var bad_h8_us = h8_base;
        var us_mis = common.makeFakeFacts(&.{ 2048, 4 }, .float32, 3);
        us_mis.byte_offset = 2;
        bad_h8_us.set(.up_s, us_mis);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L2_UNIFIED_CONTRACT, .metal, &bad_h8_us, .{ .quant = .hint8 }));

        var bad_h8_ip = h8_base;
        var ip_mis = common.makeFakeFacts(&.{ 8, 4, 4 }, .float32, 5);
        ip_mis.byte_offset = 2;
        bad_h8_ip.set(.inj_part, ip_mis);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L2_UNIFIED_CONTRACT, .metal, &bad_h8_ip, .{ .quant = .hint8 }));

        var bad_q8_dp = q8_base;
        var dp_mis = common.makeFakeFacts(&.{ 4, 4, 260 }, .float32, 1);
        dp_mis.byte_offset = 2;
        bad_q8_dp.set(.down_part, dp_mis);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L2_UNIFIED_CONTRACT, .metal, &bad_q8_dp, .{ .quant = .q8g64 }));
    }

    // Pin the single-owner oQ4e L2 pre-#243 restore selector across M = 1..8 (and M = 11 chunking 8 + 3):
    // M = 3 (NO = 64) and M = 6 (NO = 128) select `pre243` (TG = 320, SMEM = 17408 B, FC slot 3);
    // all other rows (M = 1, 2, 4, 5, 7, 8) keep #243 (TG = 256, SMEM = 4736 B, unspecialized FC).
    for (1..9) |m_u| {
        const m: u32 = @intCast(m_u);
        const sched = l2Schedule(.q8g64, m);
        const fc = try buildL2FnConstants(.q8g64, m);
        const row_ni = L2_TABLE[findL2Row(.q8g64, false, m).?];
        const row_in = L2_TABLE[findL2Row(.q8g64, true, m).?];
        if (m == 3 or m == 6) {
            const want_no: u32 = if (m == 3) 64 else 128;
            try std.testing.expectEqual(@as(?u32, want_no), l2Q8G64Pre243No(m));
            try std.testing.expect(row_ni.pre243 and row_in.pre243);
            try std.testing.expectEqual(@as(u32, 320), sched.tg[0]);
            try std.testing.expectEqual(@as(u32, 17408), sched.smem_bytes);
            try std.testing.expectEqual(@as(u32, (SUPPORTED_K / want_no) * m), sched.totalTgs());
            try std.testing.expectEqual(@as(u8, 1), fc.len);
        } else {
            try std.testing.expectEqual(@as(?u32, null), l2Q8G64Pre243No(m));
            try std.testing.expect(!row_ni.pre243 and !row_in.pre243);
            try std.testing.expectEqual(@as(u32, 256), sched.tg[0]);
            try std.testing.expectEqual(@as(u32, 4736), sched.smem_bytes);
            try std.testing.expectEqual(@as(u32, 256 * m), sched.totalTgs());
            try std.testing.expectEqual(@as(u8, 0), fc.len);
        }
    }

    // Verify 8-row L2 slicing for M=11 (.q8g64 -> 8 on #243 + 3 on pre-#243 NO=64) and M=12.
    const l2_m11: HcL2UnifiedSpec = .{
        .quant = .q8g64,
        .down_part = makeDummyTensor(&.{ 11, 4, 260 }, .float32, 1),
        .up_w = makeDummyTensor(&.{ 8192, 64 }, .uint32, 2),
        .up_s = makeDummyTensor(&.{ 8192, 4 }, .bfloat16, 3),
        .up_b = makeDummyTensor(&.{ 8192, 4 }, .bfloat16, 4),
        .n4 = makeDummyTensor(&.{ 11, 8192 }, .bfloat16, 5),
        .mixed = makeDummyTensor(&.{ 11, 2048 }, .bfloat16, 6),
        .inj = makeDummyTensor(&.{ 11, 4 }, .bfloat16, 7),
    };
    const s11_a = try sliceL2Spec(l2_m11, .q8g64, 0, 8);
    const s11_b = try sliceL2Spec(l2_m11, .q8g64, 8, 3);
    const s11_a_f = l2FactsFromSpec(s11_a);
    const s11_b_f = l2FactsFromSpec(s11_b);
    const s11_a_v = try op_contract.validate(&HC_L2_UNIFIED_CONTRACT, .metal, &s11_a_f, .{ .quant = .q8g64 });
    const s11_b_v = try op_contract.validate(&HC_L2_UNIFIED_CONTRACT, .metal, &s11_b_f, .{ .quant = .q8g64 });
    try std.testing.expect(!L2_TABLE[s11_a_v.dims.table_idx].pre243);
    try std.testing.expect(L2_TABLE[s11_b_v.dims.table_idx].pre243);

    // Verify 8-row L2 slicing for M=12 (.q8g64) produces exact byte offsets and valid sub-contracts.
    const l2_m12: HcL2UnifiedSpec = .{
        .quant = .q8g64,
        .down_part = makeDummyTensor(&.{ 12, 4, 260 }, .float32, 1),
        .up_w = makeDummyTensor(&.{ 8192, 64 }, .uint32, 2),
        .up_s = makeDummyTensor(&.{ 8192, 4 }, .bfloat16, 3),
        .up_b = makeDummyTensor(&.{ 8192, 4 }, .bfloat16, 4),
        .n4 = makeDummyTensor(&.{ 12, 8192 }, .bfloat16, 5),
        .mixed = makeDummyTensor(&.{ 12, 2048 }, .bfloat16, 6),
        .inj = makeDummyTensor(&.{ 12, 4 }, .bfloat16, 7),
    };
    const s2 = try sliceL2Spec(l2_m12, .q8g64, 8, 4);
    try std.testing.expectEqual(@as(usize, 8 * SUPPORTED_HC * ugraphs.AFFINE_PARTS_COLS * 4), s2.down_part.byteOffset());
    try std.testing.expectEqual(@as(usize, 8 * SUPPORTED_K * 2), s2.n4.byteOffset());
    try std.testing.expectEqual(@as(usize, 8 * SUPPORTED_HIDDEN * 2), s2.mixed.byteOffset());
    try std.testing.expectEqual(@as(usize, 8 * SUPPORTED_HC * 2), s2.inj.?.byteOffset());
    const s2_facts = l2FactsFromSpec(s2);
    const s2_v = try op_contract.validate(&HC_L2_UNIFIED_CONTRACT, .metal, &s2_facts, .{ .quant = .q8g64 });
    try std.testing.expectEqual(@as(u32, 4), s2_v.dims.m_rows);

    // Single-owner L2 policy pins across M = 1..16 (all formats serve 1..8 per launch and use
    // side-by-side 8-row launches for 9..16; `l2Policy` strictly serves 1..l2MaxKernelRows(q)).
    try std.testing.expectError(error.InvalidShape, l2Policy(.hint8, 0));
    try std.testing.expectError(error.InvalidShape, l2Policy(.hint8, 17));
    try std.testing.expectError(error.InvalidShape, l2Policy(.q8g64, 0));
    try std.testing.expectError(error.InvalidShape, l2Policy(.q8g64, 17));
    for ([_]HcQuant{ .hint8, .hint4v2, .hint5v2, .hint6v2 }) |q| {
        try std.testing.expectEqual(MAX_KERNEL_M_ROWS, l2MaxKernelRows(q));
        for (1..9) |m_u| {
            const m: u32 = @intCast(m_u);
            const pol = try l2Policy(q, m);
            const row_ni = L2_TABLE[findL2Row(q, false, m).?];
            const row_in = L2_TABLE[findL2Row(q, true, m).?];
            const fc = try buildL2FnConstants(q, m);
            try std.testing.expectEqual(@as(u8, 1), fc.len);
            try std.testing.expect(!pol.use_native16);
            try std.testing.expect(!row_ni.native16 and !row_in.native16);
            try std.testing.expectEqual([3]u32{ 128, 1, 1 }, pol.grid);
            try std.testing.expectEqual([3]u32{ 256, 1, 1 }, pol.tg);
            try std.testing.expectEqual(@as(u32, 4096), pol.smem_bytes);
        }
        for (9..17) |m_u| {
            const m: u32 = @intCast(m_u);
            try std.testing.expectError(error.InvalidShape, l2Policy(q, m));
            try std.testing.expectError(error.InvalidShape, buildL2FnConstants(q, m));
            const row_ni = L2_TABLE[findL2Row(q, false, m).?];
            const row_in = L2_TABLE[findL2Row(q, true, m).?];
            try std.testing.expect(!row_ni.native16 and !row_in.native16);
        }
    }
    // oQ4e `.q8g64` keeps 8-row chunking unchanged for M = 9..16 (`l2Policy` strictly serves 1..8).
    try std.testing.expectEqual(MAX_KERNEL_M_ROWS, l2MaxKernelRows(.q8g64));
    try std.testing.expectError(error.InvalidShape, l2Policy(.q8g64, 9));
    try std.testing.expectError(error.InvalidShape, buildL2FnConstants(.q8g64, 9));

    // L1 and L2 FC builders strictly enforce 1..8 (8-row side-by-side launches for 9..16).
    try std.testing.expectError(error.InvalidShape, buildRowsFnConstants(0));
    try std.testing.expectError(error.InvalidShape, buildRowsFnConstants(9));
    _ = try buildRowsFnConstants(1);
    _ = try buildRowsFnConstants(8);
    try std.testing.expectError(error.InvalidShape, buildL1FnConstants(.hint8, 0));
    try std.testing.expectError(error.InvalidShape, buildL1FnConstants(.q8g64, 9));
    try std.testing.expectError(error.InvalidShape, buildL2FnConstants(.q8g64, 0));
    try std.testing.expectError(error.InvalidShape, buildL2FnConstants(.hint8, 17));
    try std.testing.expectError(error.InvalidShape, buildL2FnConstants(.hint8, 9));
    try std.testing.expectError(error.InvalidShape, buildL2FnConstants(.hint8, 16));
}

test "hc_unified TG floor: unified_tgs >= main_tgs across every (pack, stage, M in 1..8) except explicitly listed M5 Ultra weight-hoist wins" {
    // Closed-form `main` schedule rules of the deleted legacy affine Q8-G64 L1/L2 dispatchers.
    const mainAutoRps = struct {
        fn get(m: u32) u32 {
            return if (m <= 1) 1 else if (m <= 3) 2 else 4;
        }
    }.get;
    const mainAutoNo = struct {
        fn get(m: u32) u32 {
            return if (m <= 1) 32 else if (m <= 3) 64 else 128;
        }
    }.get;

    for ([_]HcQuant{ .hint8, .q8g64 }) |quant| {
        for ([_]bool{ false, true }) |with_inj| {
            var m: u32 = 1;
            while (m <= MAX_KERNEL_M_ROWS) : (m += 1) {
                // ── Stage L1 ──
                const main_l1_tgs: u32 = switch (quant) {
                    .hint8, .hint4v2, .hint5v2, .hint6v2 => ugraphs.L1_HINT_TGS * m,
                    .q8g64 => blk: {
                        const rps = mainAutoRps(m);
                        const ndg = SUPPORTED_N_DOWN / (8 * rps);
                        break :blk SUPPORTED_HC * (ndg + @intFromBool(with_inj)) * m;
                    },
                };
                const uni_l1 = l1Schedule(quant, with_inj, m);
                const uni_l1_tgs = uni_l1.totalTgs();

                // Explicitly listed M5 Ultra measured weight-hoist wins (132/128-TG beats main):
                //   - HINT8 L1 M=2 (-9.56%), M=4 (-4.66%), and bracketed M=3
                //   - oQ4e L1 M=2 (-3.33% PASS; only with_inj=true has 132 < 136, noinj has 128 == 128)
                const is_measured_win_l1 =
                    (quant == .hint8 and (m == 2 or m == 3 or m == 4)) or
                    (quant == .q8g64 and m == 2 and with_inj);

                if (is_measured_win_l1) {
                    try std.testing.expect(uni_l1_tgs < main_l1_tgs);
                } else {
                    try std.testing.expect(uni_l1_tgs >= main_l1_tgs);
                }

                // ── Stage L2 ──
                const main_l2_tgs: u32 = switch (quant) {
                    .hint8, .hint4v2, .hint5v2, .hint6v2 => ugraphs.L2_ID_TGS,
                    .q8g64 => (SUPPORTED_K / mainAutoNo(m)) * m,
                };
                const uni_l2 = l2Schedule(quant, m);
                const uni_l2_tgs = uni_l2.totalTgs();
                try std.testing.expect(uni_l2_tgs >= main_l2_tgs);
            }
        }
    }
}

test "hc_unified HINT4/5/6v2 L1 & L2 contracts: row-major m_scales, standard on-disk up_w (zero JHS transpose), and fail-closed refusals" {
    for ([_]HcQuant{ .hint4v2, .hint5v2, .hint6v2 }) |q| {
        const fmt = hintFormatFor(q).?;
        const l1_w_cols: usize = fmt.weightBytesPerRow(SUPPORTED_K);
        const l1_ms_cols: usize = fmt.msLastDim(SUPPORTED_K);
        const l1_ok: op_contract.Facts(HcL1UnifiedArg) = .init(.{
            .h_in = common.makeFakeFacts(&.{ 1, 8, 8192 }, .bfloat16, 1),
            .norm_w = common.makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 2),
            .down_w = common.makeFakeFacts(&.{ 256, l1_w_cols }, .uint8, 3),
            .down_ms = common.makeFakeFacts(&.{ 256, l1_ms_cols }, .uint8, 4),
            .down_s = common.makeFakeFacts(&.{ 32, 256 }, .float32, 5),
            .down_b = null,
            .inj_w = common.makeFakeFacts(&.{ 8192, 4 }, .bfloat16, 6),
            .inj_s = null,
            .inj_b = null,
            .prev_out = common.makeFakeFacts(&.{ 1, 8, 2048 }, .bfloat16, 7),
            .prev_inj = common.makeFakeFacts(&.{ 1, 8, 4, 1 }, .bfloat16, 8),
            .h_next = common.makeFakeFacts(&.{ 1, 8, 8192 }, .bfloat16, 9),
            .n4_out = common.makeFakeFacts(&.{ 1, 8, 4, 2048 }, .bfloat16, 10),
            .down_part = common.makeFakeFacts(&.{ 8, 4, 256 }, .float32, 11),
            .inj_part = common.makeFakeFacts(&.{ 8, 4, 4 }, .float32, 12),
        });
        const v1 = try op_contract.validate(&HC_L1_UNIFIED_CONTRACT, .metal, &l1_ok, .{ .quant = q });
        try std.testing.expectEqual(@as(u32, 8), v1.dims.m_rows);
        try std.testing.expectEqual(q, L1_TABLE[v1.dims.table_idx].quant);

        // Transposed [K/16, N] = [512, 256] down_ms MUST be refused fail-closed!
        var l1_bad_ms = l1_ok;
        l1_bad_ms.set(.down_ms, common.makeFakeFacts(&.{ l1_ms_cols, 256 }, .uint8, 4));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L1_UNIFIED_CONTRACT, .metal, &l1_bad_ms, .{ .quant = q }));

        // Missing down_ms or 8 B misalignment refused!
        var l1_no_ms = l1_ok;
        l1_no_ms.set(.down_ms, null);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L1_UNIFIED_CONTRACT, .metal, &l1_no_ms, .{ .quant = q }));
        var l1_al = l1_ok;
        var ms_mis = common.makeFakeFacts(&.{ 256, l1_ms_cols }, .uint8, 4);
        ms_mis.byte_offset = 8;
        l1_al.set(.down_ms, ms_mis);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L1_UNIFIED_CONTRACT, .metal, &l1_al, .{ .quant = q }));

        // L2: standard on-disk [8192, 256*B/8] / [4, 2048, ...] + [8192, 16] + [1, 8192]/[8192]/[4, 2048] scales
        const l2_w_cols: usize = fmt.weightBytesPerRow(SUPPORTED_N_DOWN);
        const l2_ms_cols: usize = fmt.msLastDim(SUPPORTED_N_DOWN);
        const l2_ok: op_contract.Facts(HcL2UnifiedArg) = .init(.{
            .down_part = common.makeFakeFacts(&.{ 8, 4, 256 }, .float32, 1),
            .up_w = common.makeFakeFacts(&.{ 8192, l2_w_cols }, .uint8, 2),
            .up_ms = common.makeFakeFacts(&.{ 8192, l2_ms_cols }, .uint8, 3),
            .up_s = common.makeFakeFacts(&.{ 1, 8192 }, .float32, 4),
            .up_b = null,
            .n4 = common.makeFakeFacts(&.{ 1, 8, 4, 2048 }, .bfloat16, 5),
            .inj_part = common.makeFakeFacts(&.{ 8, 4, 4 }, .float32, 6),
            .mixed = common.makeFakeFacts(&.{ 1, 8, 2048 }, .bfloat16, 7),
            .inj = common.makeFakeFacts(&.{ 1, 8, 4, 1 }, .bfloat16, 8),
        });
        const v2 = try op_contract.validate(&HC_L2_UNIFIED_CONTRACT, .metal, &l2_ok, .{ .quant = q });
        try std.testing.expectEqual(@as(u32, 8), v2.dims.m_rows);
        try std.testing.expectEqual(q, L2_TABLE[v2.dims.table_idx].quant);

        // Also accept [8192] and [4, 2048] up_s and [4, 2048, ...] up_w/up_ms
        var l2_alt = l2_ok;
        l2_alt.set(.up_w, common.makeFakeFacts(&.{ 4, 2048, l2_w_cols }, .uint8, 2));
        l2_alt.set(.up_ms, common.makeFakeFacts(&.{ 4, 2048, l2_ms_cols }, .uint8, 3));
        l2_alt.set(.up_s, common.makeFakeFacts(&.{8192}, .float32, 4));
        _ = try op_contract.validate(&HC_L2_UNIFIED_CONTRACT, .metal, &l2_alt, .{ .quant = q });
        l2_alt.set(.up_s, common.makeFakeFacts(&.{ 4, 2048 }, .float32, 4));
        _ = try op_contract.validate(&HC_L2_UNIFIED_CONTRACT, .metal, &l2_alt, .{ .quant = q });

        // Transposed [16, 8192] up_ms and JHS [2048, 4, ...] up_w MUST be refused fail-closed!
        var l2_bad_ms = l2_ok;
        l2_bad_ms.set(.up_ms, common.makeFakeFacts(&.{ l2_ms_cols, 8192 }, .uint8, 3));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L2_UNIFIED_CONTRACT, .metal, &l2_bad_ms, .{ .quant = q }));
        var l2_bad_jhs = l2_ok;
        l2_bad_jhs.set(.up_w, common.makeFakeFacts(&.{ 2048, 4, l2_w_cols }, .uint8, 2));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L2_UNIFIED_CONTRACT, .metal, &l2_bad_jhs, .{ .quant = q }));
    }
}
