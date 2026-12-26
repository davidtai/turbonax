// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for Gathered MoE Quantized Matmul NAX cores:
//!   - `encodeTileScan` (`GatherQmmTileScanCore`): expert-run -> `(row_start, expert, rows, 0)` tile scan.
//!   - `encodeGatherQmm` (`GatherQmmSegDbCore`, plain/row-mapped): affine 2/3/4/8-bit (g=32/64/128), MXFP4, NVFP4.
//!   - `encodeGatherQmmPaired` (`GatherQmmSegDbCore`, paired gate+up): separate or fused bank, SwiGLU / clamped /
//!     per-expert scales / weighted / routed `moe_act` epilogues.
//!   - `encodeGatherQmmStaged` (`GatherQmmStagedCore`, FP4 plain + optional token-order scatter `k in 1..8`).
//!   - `encodeGatherQmmStagedPaired` (`GatherQmmStagedCore`, FP4 paired gate+up across all 16 staged/wide tiles).
//!
//! Bit-identical to `src/gather/gather.zig` and `gather_qmm_nax*.metal`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const MAX_EXPERTS: u32 = graphs.GATHER_SCAN_MAX_EXPERTS; // 2048
pub const SCAN_TG_THREADS: u32 = graphs.GATHER_SCAN_TG_THREADS; // 1024

pub const Sched = enum(u8) { seg, db };

pub const Plan = struct {
    sched: Sched,
    bm: u32,
    bk: u32,
    gx: u32,
    pad: u32,

    pub fn kind(self: Plan) ?graphs.SegDbPlanKind {
        if (self.sched == .db and self.bk == 64) {
            return switch (self.bm) {
                32 => .db32,
                64 => .db64,
                96 => .db96,
                else => null,
            };
        }
        if (self.sched == .seg and self.bm == 64 and self.bk == 64) return .seg64;
        if (self.sched == .seg and self.bm == 96 and self.bk == 128) return .seg96_k128;
        if (self.sched == .seg and self.bm == 128 and self.bk == 128) return .seg128_k128;
        return null;
    }

    pub fn tgThreads(self: Plan) u32 {
        return self.bm * 2; // (bm / 32) * 2 * 32
    }
};

/// Exact port of `src/gather/gather.zig:plan`.
pub fn plan(rows: u32, experts: u32, k: u32, n: u32, paired: bool) Plan {
    if ((k % 64) != 0 or (n % 64) != 0) return .{ .sched = .seg, .bm = 64, .bk = 64, .gx = 0, .pad = 0 };
    const per_expert = rows / @max(experts, 1);
    if (per_expert < 4) return .{ .sched = .db, .bm = 32, .bk = 64, .gx = 0, .pad = 0 };
    if (per_expert < 36 or (k < 1024 and per_expert < 120)) return .{ .sched = .db, .bm = 64, .bk = 64, .gx = 0, .pad = 0 };
    if (k < 1024 and paired) return .{ .sched = .seg, .bm = 96, .bk = 128, .gx = 32, .pad = 0 };
    if (k >= 1024 and per_expert < 48) return .{ .sched = .db, .bm = 64, .bk = 64, .gx = 32, .pad = 0 };
    if (k < 1024 or per_expert < 96 or !paired) return .{ .sched = .db, .bm = 96, .bk = 64, .gx = 32, .pad = 0 };
    return .{ .sched = .seg, .bm = 128, .bk = 128, .gx = 32, .pad = 8192 };
}

pub const StagedTile = struct {
    bm: u32,
    wm: u32,
    wn: u32,
    gx: u32,
    bn: u32 = 64,
    bk: u32 = 64,

    pub fn tileIndex(self: StagedTile) ?usize {
        for (graphs.STAGED_TILES, 0..) |t, i| {
            if (t.bm == self.bm and t.wm == self.wm and t.wn == self.wn and t.bn == self.bn and t.bk == self.bk) {
                return i;
            }
        }
        return null;
    }

    pub fn tgThreads(self: StagedTile) u32 {
        return self.wm * self.wn * 32;
    }
};

pub const wide_down: StagedTile = .{ .bm = 64, .wm = 4, .wn = 1, .gx = 32, .bk = 32 };

pub fn stagedPlan(rows: u32, experts: u32) StagedTile {
    _ = .{ rows, experts };
    return .{ .bm = 64, .wm = 4, .wn = 1, .gx = 32 };
}

pub fn stagedDownWide(rows: u32, experts: u32) ?StagedTile {
    if (rows / @max(experts, 1) < 96) return null;
    return wide_down;
}

pub fn stagedServesGateUp(rows: u32, experts: u32, k: u32, n: u32) bool {
    const p = plan(rows, experts, k, n, true);
    return !(p.sched == .seg and p.bm == 128);
}

pub fn maxTilesFor(m: u32, e: u32, bm: u32) u32 {
    return common.ceilDiv(m, bm) + @min(e, m);
}

pub const QuantFormatSpec = struct {
    bits: u32,
    group: u32,
    mx: bool,

    pub fn segDbFmt(self: QuantFormatSpec) ?graphs.SegDbFmt {
        if (self.mx) {
            if (self.bits != 4) return null;
            return switch (self.group) {
                32 => .mxfp4,
                16 => .nvfp4,
                else => null,
            };
        }
        if (self.group != 32 and self.group != 64 and self.group != 128) return null;
        return switch (self.bits) {
            2 => .affine2,
            3 => .affine3,
            4 => .affine4,
            8 => .affine8,
            else => null,
        };
    }

    pub fn stagedFmt(self: QuantFormatSpec) ?graphs.StagedFp4Fmt {
        if (!self.mx or self.bits != 4) return null;
        return switch (self.group) {
            32 => .mxfp4,
            16 => .nvfp4,
            else => null,
        };
    }

    pub fn groupShift(self: QuantFormatSpec) ?u32 {
        return switch (self.group) {
            16 => 4,
            32 => 5,
            64 => 6,
            128 => 7,
            else => null,
        };
    }
};

pub const EpilogueSpec = union(enum) {
    /// `silu(g) * u` via 65536-entry bf16 sigmoid lookup table `sigtab`.
    swiglu: struct {
        sigtab: qs.Tensor,
        /// Whole-number `swiglu_limit` (`0` = unclamped).
        limit: u32 = 0,
        /// Optional per-row routing weights `[M]` f32 multiplied after rounded activation.
        row_wt: ?qs.Tensor = null,
    },
    /// DeepSeek-V4.1 `moe_act`: f32 clipped SwiGLU times per-row routing weight `rw [M]` f32.
    routed: struct {
        rw: qs.Tensor,
        /// Float clamp limit (`<= 0` = unclamped).
        limit: f32 = 0.0,
    },
};

pub const ExpertScalesSpec = struct {
    gate: ?qs.Tensor = null,
    up: ?qs.Tensor = null,
};

pub const ScatterSpec = struct {
    /// Each sorted row's token index `[M]` u32.
    rows: qs.Tensor,
    /// Flat expert picks `[M]` u32 (`k` distinct experts per token).
    ridx: qs.Tensor,
    /// Picks per token (`1..8`).
    k: u32,
};

// ── 1. Tile Scan Dispatch ──

pub const TileScanSpec = struct {
    /// Sorted expert indices `[M]` uint32.
    idx: qs.Tensor,
    /// Output tile descriptors `[max_tiles * 4]` uint32 (`uint4(row_start, expert, rows, 0)`).
    tiles: qs.Tensor,
    /// Output tile count `[1]` uint32.
    tile_count: qs.Tensor,
    n_experts: u32,
    bm: u32,
};

pub const TileScanArg = enum(u8) { idx, tiles, tile_count };

pub const TileScanDims = struct {
    m_rows: u32,
    n_experts: u32,
    max_tiles: u32,
    bm: u32,
};

const TileScanCheck = struct {
    n_experts: u32,
    bm: u32,
};

fn validateTileScanDims(
    facts: *const op_contract.Facts(TileScanArg),
    cp: TileScanCheck,
) op_contract.Error!op_contract.Need(TileScanArg, TileScanDims) {
    const idxf = facts.get(.idx) orelse return error.InvalidShape;
    const tilesf = facts.get(.tiles) orelse return error.InvalidShape;
    const cntf = facts.get(.tile_count) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(idxf.shape[0]);
    if (cp.n_experts == 0 or cp.n_experts > MAX_EXPERTS) return error.InvalidShape;
    if (cp.bm != 16 and cp.bm != 32 and cp.bm != 64 and cp.bm != 96 and cp.bm != 128 and cp.bm != 256) return error.InvalidShape;

    const max_tiles = maxTilesFor(m, cp.n_experts, cp.bm);
    const need_tile_u32 = try op_contract.checkedMulU64(max_tiles, 4);
    const got_tile_u32 = try op_contract.checkedPosDimU32(tilesf.shape[0]);
    if (@as(u64, got_tile_u32) < need_tile_u32 or (got_tile_u32 % 4) != 0) return error.InvalidShape;
    if (cntf.shape[0] != 1) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(idxf, 4) or
        !op_contract.isByteOffsetAligned(tilesf, 16) or
        !op_contract.isByteOffsetAligned(cntf, 4))
    {
        return error.InvalidShape;
    }

    return .{
        .dims = .{ .m_rows = m, .n_experts = cp.n_experts, .max_tiles = got_tile_u32 / 4, .bm = cp.bm },
        .elems = .init(.{ .idx = m, .tiles = got_tile_u32, .tile_count = 1 }),
    };
}

const SCAN_KERNELS = [_][:0]const u8{fusion_gen.gemm_gather_qmm_tile_scan_metal_fn};

pub const TILE_SCAN_CONTRACT: op_contract.OpContract(TileScanArg, common.Route, TileScanCheck, TileScanDims) = .{
    .args = .init(.{
        .idx = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .tiles = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .tile_count = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &SCAN_KERNELS }),
    .dims = validateTileScanDims,
};

pub fn encodeTileScan(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: TileScanSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(TileScanArg) = .init(.{
        .idx = spec.idx.facts(),
        .tiles = spec.tiles.facts(),
        .tile_count = spec.tile_count.facts(),
    });
    const v = try op_contract.validate(&TILE_SCAN_CONTRACT, .metal, &facts, .{ .n_experts = spec.n_experts, .bm = spec.bm });
    const root = graphs.graph_gemm_gather_qmm_tile_scan.single;
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.gemm_gather_qmm_tile_scan_metal_fn,
        .msl_source = fusion_gen.gemm_gather_qmm_tile_scan_metal_msl,
        .math_mode = fusion_gen.gemm_gather_qmm_tile_scan_metal_math_mode,
    };
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = graphs.GATHER_SCAN_SMEM_BYTES,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < SCAN_TG_THREADS) return error.OccupancyFloorFailed;

    const p: graphs.GatherQmmTileScanParams = .{
        .m_rows = v.dims.m_rows,
        .n_experts = v.dims.n_experts,
        .max_tiles = v.dims.max_tiles,
        .bm = v.dims.bm,
    };
    const grid: [3]u32 = .{ 1, 1, 1 };
    const tg: [3]u32 = .{ SCAN_TG_THREADS, 1, 1 };
    const tk = v.ticket();
    try enc.bindPipeline(tk, pso);
    try enc.setTensorReadOnly(spec.idx, comptime common.bufSlot(root, "idx"));
    try enc.setTensor(spec.tiles, comptime common.bufSlot(root, "tiles"));
    try enc.setTensor(spec.tile_count, comptime common.bufSlot(root, "tile_count"));
    try enc.setValue(graphs.GatherQmmTileScanParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(tk, grid, tg);
    return .{ .graph_name = common.graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

// ── Single-Owner Comptime Graph/Bundle Lookup Tables ──

fn bundleForGraph(comptime g: fusion.tree.Graph) qs.KernelBundle {
    const rid = g.single.id();
    return .{
        .fn_name_z = @field(fusion_gen, rid ++ "_metal_fn"),
        .msl_source = @field(fusion_gen, rid ++ "_metal_msl"),
        .math_mode = @field(fusion_gen, rid ++ "_metal_math_mode"),
    };
}

const SEGDB_ALL_KERNELS = blk: {
    @setEvalBranchQuota(2_000_000);
    const fmts = [_]graphs.SegDbFmt{ .affine2, .affine3, .affine4, .affine8, .mxfp4, .nvfp4 };
    const plain_plans = [_]graphs.SegDbPlanKind{ .db32, .db64, .db96, .seg64 };
    const paired_plans = [_]graphs.SegDbPlanKind{ .db32, .db64, .db96, .seg64, .seg96_k128, .seg128_k128 };
    var out: [fmts.len * (plain_plans.len + paired_plans.len)][:0]const u8 = undefined;
    var i: usize = 0;
    for (fmts) |f| {
        for (plain_plans) |p| {
            out[i] = bundleForGraph(graphs.segDbGraph(f, p, false)).fn_name_z;
            i += 1;
        }
        for (paired_plans) |p| {
            out[i] = bundleForGraph(graphs.segDbGraph(f, p, true)).fn_name_z;
            i += 1;
        }
    }
    break :blk out;
};

const STAGED_ALL_KERNELS = blk: {
    @setEvalBranchQuota(4_000_000);
    const fmts = [_]graphs.StagedFp4Fmt{ .mxfp4, .nvfp4 };
    var out: [fmts.len * graphs.STAGED_TILES.len * 2][:0]const u8 = undefined;
    var i: usize = 0;
    for (fmts) |f| {
        for (0..graphs.STAGED_TILES.len) |ti| {
            out[i] = bundleForGraph(graphs.stagedGraph(f, ti, false)).fn_name_z;
            i += 1;
            out[i] = bundleForGraph(graphs.stagedGraph(f, ti, true)).fn_name_z;
            i += 1;
        }
    }
    break :blk out;
};

// ── 2. Seg / Db Plain & Row-Mapped Dispatch ──

pub const GatherQmmSpec = struct {
    format: QuantFormatSpec,
    /// Activations `[M_in, 1, K]` bf16 (`M_in == M` when `rmap == null`, else token count).
    x: qs.Tensor,
    /// Packed weights `[E, N, K * bits / 32]` u32.
    w: qs.Tensor,
    /// Scales `[E, N, K / G]` (bf16 for affine, u8 for FP4).
    scales: qs.Tensor,
    /// Biases `[E, N, K / G]` bf16 (required for affine, must be null for FP4).
    biases: ?qs.Tensor = null,
    /// Tile descriptors `[max_tiles * 4]` u32 from `encodeTileScan`.
    tiles: qs.Tensor,
    /// Tile count `[1]` u32 from `encodeTileScan`.
    tile_count: qs.Tensor,
    /// Optional row map `[M]` u32 mapping each sorted row to a token row in `x`.
    rmap: ?qs.Tensor = null,
    /// Output `[M, 1, N]` bf16.
    y: qs.Tensor,
    /// Prompt-mode flag: when `false` (default, non-prompt / MTP verify), enforces v1's
    /// sorted row-block floor (`M >= 16 && M / E >= 4`, `src/gather/gather.zig:93`) because
    /// below that MLX runs `gather_qmv` with a different reduction order and served MTP verify
    /// rounds must preserve those bits. When `true` (prompt), no such bits are preserved and
    /// `M < 16` is the caller's speed choice.
    prompt: bool = false,
    /// Explicit tile plan (defaults to `plan(M, E, K, N, false)`).
    override_plan: ?Plan = null,
};

pub const GatherPlainArg = enum(u8) { x, w, scales, biases, tiles, tile_count, rmap, y };

pub const GatherPlainDims = struct {
    m_rows: u32,
    e_dim: u32,
    n_cols: u32,
    k_dim: u32,
    max_tiles: u32,
    g_shift: u32,
    has_rmap: bool,
    fmt: graphs.SegDbFmt,
    chosen_plan: Plan,
    plan_kind: graphs.SegDbPlanKind,
};

pub const GatherPlainCheck = struct {
    format: QuantFormatSpec,
    prompt: bool = false,
    override_plan: ?Plan = null,
};

fn validateGatherPlainDims(
    facts: *const op_contract.Facts(GatherPlainArg),
    cp: GatherPlainCheck,
) op_contract.Error!op_contract.Need(GatherPlainArg, GatherPlainDims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const wf = facts.get(.w) orelse return error.InvalidShape;
    const scf = facts.get(.scales) orelse return error.InvalidShape;
    const tilesf = facts.get(.tiles) orelse return error.InvalidShape;
    const cntf = facts.get(.tile_count) orelse return error.InvalidShape;
    const yf = facts.get(.y) orelse return error.InvalidShape;

    const fmt = cp.format.segDbFmt() orelse return error.InvalidShape;
    const g_shift = cp.format.groupShift() orelse return error.InvalidShape;
    if (cp.format.mx) {
        if (facts.get(.biases) != null) return error.InvalidShape;
        if (scf.dtype != .uint8) return error.InvalidDType;
    } else {
        const bif = facts.get(.biases) orelse return error.InvalidShape;
        if (scf.dtype != .bfloat16 or bif.dtype != .bfloat16) return error.InvalidDType;
        if (bif.shape[0] != scf.shape[0] or bif.shape[1] != scf.shape[1] or bif.shape[2] != scf.shape[2]) return error.InvalidShape;
    }

    const x_rows = try op_contract.checkedPosDimU32(xf.shape[0]);
    if (xf.shape[1] != 1) return error.InvalidShape;
    const k = try op_contract.checkedPosDimU32(xf.shape[2]);
    if ((k % 32) != 0 or (k % cp.format.group) != 0) return error.InvalidShape;

    const e = try op_contract.checkedPosDimU32(wf.shape[0]);
    const n = try op_contract.checkedPosDimU32(wf.shape[1]);
    const w_cols = try op_contract.checkedPosDimU32(wf.shape[2]);
    if (e > MAX_EXPERTS or (n % 32) != 0) return error.InvalidShape;
    if (@as(u64, w_cols) * 32 != @as(u64, k) * cp.format.bits) return error.InvalidShape;

    const n_groups = k / cp.format.group;
    if (scf.shape[0] != wf.shape[0] or scf.shape[1] != wf.shape[1] or scf.shape[2] != @as(i32, @intCast(n_groups))) return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(yf.shape[0]);
    if (yf.shape[1] != 1 or yf.shape[2] != wf.shape[1]) return error.InvalidShape;
    // Non-prompt paths enforce v1's sorted row-block floor (`M >= 16 && M / E >= 4`,
    // `src/gather/gather.zig:93`): below that, MLX runs `gather_qmv` with another sum order,
    // and served MTP verify rounds must keep those bits. Prompt paths (`prompt == true`) keep
    // no such bits; any `M < 16` threshold is a caller speed choice.
    if (!cp.prompt and (m < 16 or (m / e) < 4)) return error.InvalidShape;

    var has_rmap = false;
    if (facts.get(.rmap)) |rf| {
        if (rf.shape[0] != yf.shape[0]) return error.InvalidShape;
        if (@as(u64, x_rows) * k >= std.math.maxInt(u32)) return error.InvalidShape;
        has_rmap = true;
    } else if (x_rows != m) {
        return error.InvalidShape;
    }

    const tiles_u32 = try op_contract.checkedPosDimU32(tilesf.shape[0]);
    if ((tiles_u32 % 4) != 0 or cntf.shape[0] != 1) return error.InvalidShape;
    const max_tiles = tiles_u32 / 4;

    const p = cp.override_plan orelse plan(m, e, k, n, false);
    const pk = p.kind() orelse return error.InvalidShape;
    if (pk == .seg96_k128 or pk == .seg128_k128) return error.InvalidShape; // paired-only plans
    if (p.sched == .db and ((k % 64) != 0 or (n % 64) != 0)) return error.InvalidShape;
    if (max_tiles < maxTilesFor(m, e, p.bm)) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(xf, 16) or
        !op_contract.isByteOffsetAligned(wf, 16) or
        !op_contract.isByteOffsetAligned(tilesf, 16) or
        !op_contract.isByteOffsetAligned(yf, 8) or
        !op_contract.isByteOffsetAligned(cntf, 4))
    {
        return error.InvalidShape;
    }
    if (!cp.format.mx) {
        if (!op_contract.isByteOffsetAligned(scf, 2) or !op_contract.isByteOffsetAligned(facts.get(.biases).?, 2)) {
            return error.InvalidShape;
        }
    }
    if (facts.get(.rmap)) |rf| {
        if (!op_contract.isByteOffsetAligned(rf, 4)) return error.InvalidShape;
    }

    const w_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(e, n), w_cols);
    const sc_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(e, n), n_groups);
    return .{
        .dims = .{
            .m_rows = m,
            .e_dim = e,
            .n_cols = n,
            .k_dim = k,
            .max_tiles = max_tiles,
            .g_shift = g_shift,
            .has_rmap = has_rmap,
            .fmt = fmt,
            .chosen_plan = p,
            .plan_kind = pk,
        },
        .elems = .init(.{
            .x = try op_contract.checkedMulU64(x_rows, k),
            .w = w_elems,
            .scales = sc_elems,
            .biases = if (cp.format.mx) 0 else sc_elems,
            .tiles = tiles_u32,
            .tile_count = 1,
            .rmap = if (has_rmap) m else 0,
            .y = try op_contract.checkedMulU64(m, n),
        }),
    };
}

const SCALES_DTYPES = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .uint8 });

pub const GATHER_PLAIN_CONTRACT: op_contract.OpContract(GatherPlainArg, common.Route, GatherPlainCheck, GatherPlainDims) = .{
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .scales = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = SCALES_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .biases = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .tiles = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .tile_count = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .rmap = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &SEGDB_ALL_KERNELS }),
    .dims = validateGatherPlainDims,
};

fn dispatchSegDbPlain(
    comptime fmt: graphs.SegDbFmt,
    comptime pk: graphs.SegDbPlanKind,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    ticket: op_contract.DispatchTicket,
    spec: GatherQmmSpec,
    d: GatherPlainDims,
) common.DispatchError!common.DispatchResult {
    const g = comptime graphs.segDbGraph(fmt, pk, false);
    const root = g.single;
    const bundle = comptime bundleForGraph(g);
    var fc: qs.FnConstants = .{};
    try fc.putUint32(0, d.chosen_plan.gx);
    try fc.putUint32(1, d.g_shift);
    try fc.putBool(2, d.has_rmap);
    const pso = try common.compilePipelineFc(dev, cache, bundle, &fc);
    const tg_threads = d.chosen_plan.tgThreads();
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = graphs.segDbSmemBytes(d.chosen_plan.sched == .db, d.chosen_plan.bk, d.chosen_plan.pad),
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < tg_threads) return error.OccupancyFloorFailed;

    const cols = common.ceilDiv(d.n_cols, 64);
    const grid_x = if (d.chosen_plan.gx > 0) d.chosen_plan.gx else cols;
    const grid_y = if (d.chosen_plan.gx > 0) common.ceilDiv(d.max_tiles, d.chosen_plan.gx) * cols else d.max_tiles;
    const grid: [3]u32 = .{ grid_x, grid_y, 1 };
    const tg: [3]u32 = .{ tg_threads, 1, 1 };

    const p: graphs.GatherQmmPlainParams = .{
        .nw = d.n_cols,
        .k_dim = d.k_dim,
    };

    try common.bindPipelineFc(enc, ticket, pso, &fc);
    try enc.setTensorReadOnly(spec.x, comptime common.bufSlot(root, "x"));
    try enc.setTensorReadOnly(spec.w, comptime common.bufSlot(root, "w"));
    try enc.setTensorReadOnly(spec.scales, comptime common.bufSlot(root, "scales"));
    if (comptime (fmt != .mxfp4 and fmt != .nvfp4)) {
        try enc.setTensorReadOnly(spec.biases.?, comptime common.bufSlot(root, "biases"));
    }
    try enc.setTensorReadOnly(spec.tiles, comptime common.bufSlot(root, "tiles"));
    try enc.setTensorReadOnly(spec.tile_count, comptime common.bufSlot(root, "tile_count"));
    try enc.setTensorReadOnly(spec.rmap orelse spec.tiles, comptime common.bufSlot(root, "rmap"));
    try enc.setTensor(spec.y, comptime common.bufSlot(root, "y"));
    try enc.setValue(graphs.GatherQmmPlainParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .graph_name = common.graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

pub fn encodeGatherQmm(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: GatherQmmSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(GatherPlainArg) = .init(.{
        .x = spec.x.facts(),
        .w = spec.w.facts(),
        .scales = spec.scales.facts(),
        .biases = if (spec.biases) |b| b.facts() else null,
        .tiles = spec.tiles.facts(),
        .tile_count = spec.tile_count.facts(),
        .rmap = if (spec.rmap) |r| r.facts() else null,
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&GATHER_PLAIN_CONTRACT, .metal, &facts, .{
        .format = spec.format,
        .prompt = spec.prompt,
        .override_plan = spec.override_plan,
    });
    inline for ([_]graphs.SegDbFmt{ .affine2, .affine3, .affine4, .affine8, .mxfp4, .nvfp4 }) |fmt| {
        if (v.dims.fmt == fmt) {
            inline for ([_]graphs.SegDbPlanKind{ .db32, .db64, .db96, .seg64 }) |pk| {
                if (v.dims.plan_kind == pk) {
                    return dispatchSegDbPlain(fmt, pk, dev, cache, enc, v.ticket(), spec, v.dims);
                }
            }
        }
    }
    return error.InvalidShape;
}

// ── 3. Seg / Db Paired Gate+Up Dispatch ──

pub const GatherQmmPairedSpec = struct {
    format: QuantFormatSpec,
    x: qs.Tensor,
    w: qs.Tensor,
    scales: qs.Tensor,
    biases: ?qs.Tensor = null,
    /// When `fused_bank == false`, separate up bank `[E, N, K * bits / 32]`; when `true`, pass `w` (shape `[E, 2*N, ...]`).
    up_w: qs.Tensor,
    up_scales: qs.Tensor,
    up_biases: ?qs.Tensor = null,
    fused_bank: bool = false,
    tiles: qs.Tensor,
    tile_count: qs.Tensor,
    rmap: ?qs.Tensor = null,
    epilogue: EpilogueSpec,
    expert_scales: ExpertScalesSpec = .{},
    /// Output `[M, 1, N]` bf16.
    y: qs.Tensor,
    /// Dummy `[>= 1]` f32 buffer bound to unread f32 slots (`rw` / `row_wt`).
    dummy_f32: qs.Tensor,
    /// Prompt-mode flag: when `false` (default, non-prompt / MTP verify), enforces v1's
    /// sorted row-block floor (`M >= 16 && M / E >= 4`, `src/gather/gather.zig:93`).
    /// When `true` (prompt, e.g. fused-bank prompt/routed), `M < 16` is the caller's speed choice.
    prompt: bool = false,
    override_plan: ?Plan = null,
};

pub const GatherPairedArg = enum(u8) { x, w, scales, biases, up_w, up_scales, up_biases, tiles, tile_count, rmap, sigtab, gsc, usc, rw, row_wt, y };

pub const GatherPairedDims = struct {
    m_rows: u32,
    e_dim: u32,
    n_cols: u32,
    k_dim: u32,
    up_off: u32,
    max_tiles: u32,
    g_shift: u32,
    has_rmap: bool,
    epi_mode: u32,
    esc_mask: u32,
    weighted: u32,
    limit_u32: u32,
    fmt: graphs.SegDbFmt,
    chosen_plan: Plan,
    plan_kind: graphs.SegDbPlanKind,
};

pub const GatherPairedCheck = struct {
    format: QuantFormatSpec,
    fused_bank: bool,
    epi_mode: u32,
    limit_u32: u32,
    prompt: bool = false,
    override_plan: ?Plan = null,
};

fn epiMeta(ep: EpilogueSpec) struct { mode: u32, limit_u32: u32, sigtab: ?qs.Tensor, rw: ?qs.Tensor, row_wt: ?qs.Tensor } {
    return switch (ep) {
        .swiglu => |sw| .{
            .mode = if (sw.limit > 0) 1 else 0,
            .limit_u32 = sw.limit,
            .sigtab = sw.sigtab,
            .rw = null,
            .row_wt = sw.row_wt,
        },
        .routed => |rt| .{
            .mode = 2,
            .limit_u32 = @bitCast(rt.limit),
            .sigtab = null,
            .rw = rt.rw,
            .row_wt = null,
        },
    };
}

fn validateGatherPairedDims(
    facts: *const op_contract.Facts(GatherPairedArg),
    cp: GatherPairedCheck,
) op_contract.Error!op_contract.Need(GatherPairedArg, GatherPairedDims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const wf = facts.get(.w) orelse return error.InvalidShape;
    const scf = facts.get(.scales) orelse return error.InvalidShape;
    const uwf = facts.get(.up_w) orelse return error.InvalidShape;
    const usf = facts.get(.up_scales) orelse return error.InvalidShape;
    const tilesf = facts.get(.tiles) orelse return error.InvalidShape;
    const cntf = facts.get(.tile_count) orelse return error.InvalidShape;
    const yf = facts.get(.y) orelse return error.InvalidShape;

    const fmt = cp.format.segDbFmt() orelse return error.InvalidShape;
    const g_shift = cp.format.groupShift() orelse return error.InvalidShape;
    if (cp.format.mx) {
        if (facts.get(.biases) != null or facts.get(.up_biases) != null) return error.InvalidShape;
        if (scf.dtype != .uint8 or usf.dtype != .uint8) return error.InvalidDType;
    } else {
        const bif = facts.get(.biases) orelse return error.InvalidShape;
        const ubf = facts.get(.up_biases) orelse return error.InvalidShape;
        if (scf.dtype != .bfloat16 or bif.dtype != .bfloat16 or usf.dtype != .bfloat16 or ubf.dtype != .bfloat16) return error.InvalidDType;
        if (bif.shape[0] != scf.shape[0] or bif.shape[1] != scf.shape[1] or bif.shape[2] != scf.shape[2]) return error.InvalidShape;
        if (ubf.shape[0] != usf.shape[0] or ubf.shape[1] != usf.shape[1] or ubf.shape[2] != usf.shape[2]) return error.InvalidShape;
    }

    const x_rows = try op_contract.checkedPosDimU32(xf.shape[0]);
    if (xf.shape[1] != 1) return error.InvalidShape;
    const k = try op_contract.checkedPosDimU32(xf.shape[2]);
    if ((k % 32) != 0 or (k % cp.format.group) != 0) return error.InvalidShape;

    const e = try op_contract.checkedPosDimU32(wf.shape[0]);
    const w_n = try op_contract.checkedPosDimU32(wf.shape[1]);
    const w_cols = try op_contract.checkedPosDimU32(wf.shape[2]);
    if (e > MAX_EXPERTS) return error.InvalidShape;
    if (@as(u64, w_cols) * 32 != @as(u64, k) * cp.format.bits) return error.InvalidShape;
    if (uwf.shape[0] != wf.shape[0] or uwf.shape[1] != wf.shape[1] or uwf.shape[2] != wf.shape[2]) return error.InvalidShape;

    const n: u32 = if (cp.fused_bank) blk: {
        if ((w_n % 64) != 0) return error.InvalidShape;
        break :blk w_n / 2;
    } else blk: {
        if ((w_n % 32) != 0) return error.InvalidShape;
        break :blk w_n;
    };
    const up_off: u32 = if (cp.fused_bank) n else 0;

    const n_groups = k / cp.format.group;
    if (scf.shape[0] != wf.shape[0] or scf.shape[1] != wf.shape[1] or scf.shape[2] != @as(i32, @intCast(n_groups))) return error.InvalidShape;
    if (usf.shape[0] != uwf.shape[0] or usf.shape[1] != uwf.shape[1] or usf.shape[2] != @as(i32, @intCast(n_groups))) return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(yf.shape[0]);
    if (yf.shape[1] != 1 or yf.shape[2] != @as(i32, @intCast(n))) return error.InvalidShape;
    // Non-prompt paths enforce v1's sorted row-block floor (`M >= 16 && M / E >= 4`,
    // `src/gather/gather.zig:93`): below that, MLX runs `gather_qmv` with another sum order,
    // and served MTP verify rounds must keep those bits. Prompt paths (`prompt == true`) keep
    // no such bits; any `M < 16` threshold is a caller speed choice.
    if (!cp.prompt and (m < 16 or (m / e) < 4)) return error.InvalidShape;

    var has_rmap = false;
    if (facts.get(.rmap)) |rf| {
        if (rf.shape[0] != yf.shape[0]) return error.InvalidShape;
        if (@as(u64, x_rows) * k >= std.math.maxInt(u32)) return error.InvalidShape;
        has_rmap = true;
    } else if (x_rows != m) {
        return error.InvalidShape;
    }

    var esc_mask: u32 = 0;
    if (facts.get(.gsc)) |gf| {
        if (gf.shape[0] != wf.shape[0]) return error.InvalidShape;
        esc_mask |= 1;
    }
    if (facts.get(.usc)) |uf| {
        if (uf.shape[0] != wf.shape[0]) return error.InvalidShape;
        esc_mask |= 2;
    }

    var sigtab_elems: u64 = 0;
    var rw_elems: u64 = 0;
    var row_wt_elems: u64 = 0;
    var weighted: u32 = 0;
    if (cp.epi_mode == 2) {
        const rwf = facts.get(.rw) orelse return error.InvalidShape;
        if (rwf.shape[0] != yf.shape[0]) return error.InvalidShape;
        rw_elems = m;
    } else {
        const stf = facts.get(.sigtab) orelse return error.InvalidShape;
        if (stf.shape[0] != 65536) return error.InvalidShape;
        sigtab_elems = 65536;
        if (facts.get(.row_wt)) |wtf| {
            if (wtf.shape[0] != yf.shape[0]) return error.InvalidShape;
            row_wt_elems = m;
            weighted = 1;
        }
    }

    const tiles_u32 = try op_contract.checkedPosDimU32(tilesf.shape[0]);
    if ((tiles_u32 % 4) != 0 or cntf.shape[0] != 1) return error.InvalidShape;
    const max_tiles = tiles_u32 / 4;

    const p = cp.override_plan orelse plan(m, e, k, n, true);
    const pk = p.kind() orelse return error.InvalidShape;
    if (p.sched == .db and ((k % 64) != 0 or ((2 * n) % 64) != 0)) return error.InvalidShape;
    if (max_tiles < maxTilesFor(m, e, p.bm)) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(xf, 16) or
        !op_contract.isByteOffsetAligned(wf, 16) or
        !op_contract.isByteOffsetAligned(uwf, 16) or
        !op_contract.isByteOffsetAligned(tilesf, 16) or
        !op_contract.isByteOffsetAligned(yf, 8) or
        !op_contract.isByteOffsetAligned(cntf, 4))
    {
        return error.InvalidShape;
    }
    if (!cp.format.mx) {
        if (!op_contract.isByteOffsetAligned(scf, 2) or
            !op_contract.isByteOffsetAligned(usf, 2) or
            !op_contract.isByteOffsetAligned(facts.get(.biases).?, 2) or
            !op_contract.isByteOffsetAligned(facts.get(.up_biases).?, 2))
        {
            return error.InvalidShape;
        }
    }
    if (facts.get(.rmap)) |rf| {
        if (!op_contract.isByteOffsetAligned(rf, 4)) return error.InvalidShape;
    }
    if (facts.get(.sigtab)) |stf| {
        if (!op_contract.isByteOffsetAligned(stf, 2)) return error.InvalidShape;
    }
    if (facts.get(.gsc)) |gf| {
        if (!op_contract.isByteOffsetAligned(gf, 2)) return error.InvalidShape;
    }
    if (facts.get(.usc)) |uf| {
        if (!op_contract.isByteOffsetAligned(uf, 2)) return error.InvalidShape;
    }
    if (facts.get(.rw)) |rwf| {
        if (!op_contract.isByteOffsetAligned(rwf, 4)) return error.InvalidShape;
    }
    if (facts.get(.row_wt)) |wtf| {
        if (!op_contract.isByteOffsetAligned(wtf, 4)) return error.InvalidShape;
    }

    const w_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(e, w_n), w_cols);
    const sc_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(e, w_n), n_groups);
    return .{
        .dims = .{
            .m_rows = m,
            .e_dim = e,
            .n_cols = n,
            .k_dim = k,
            .up_off = up_off,
            .max_tiles = max_tiles,
            .g_shift = g_shift,
            .has_rmap = has_rmap,
            .epi_mode = cp.epi_mode,
            .esc_mask = esc_mask,
            .weighted = weighted,
            .limit_u32 = cp.limit_u32,
            .fmt = fmt,
            .chosen_plan = p,
            .plan_kind = pk,
        },
        .elems = .init(.{
            .x = try op_contract.checkedMulU64(x_rows, k),
            .w = w_elems,
            .scales = sc_elems,
            .biases = if (cp.format.mx) 0 else sc_elems,
            .up_w = w_elems,
            .up_scales = sc_elems,
            .up_biases = if (cp.format.mx) 0 else sc_elems,
            .tiles = tiles_u32,
            .tile_count = 1,
            .rmap = if (has_rmap) m else 0,
            .sigtab = sigtab_elems,
            .gsc = if ((esc_mask & 1) != 0) e else 0,
            .usc = if ((esc_mask & 2) != 0) e else 0,
            .rw = rw_elems,
            .row_wt = row_wt_elems,
            .y = try op_contract.checkedMulU64(m, n),
        }),
    };
}

pub const GATHER_PAIRED_CONTRACT: op_contract.OpContract(GatherPairedArg, common.Route, GatherPairedCheck, GatherPairedDims) = .{
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .scales = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = SCALES_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .biases = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .up_w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .up_scales = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = SCALES_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .up_biases = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .tiles = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .tile_count = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .rmap = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .sigtab = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .gsc = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .usc = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .rw = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .row_wt = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &SEGDB_ALL_KERNELS }),
    .dims = validateGatherPairedDims,
};

fn dispatchSegDbPaired(
    comptime fmt: graphs.SegDbFmt,
    comptime pk: graphs.SegDbPlanKind,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    ticket: op_contract.DispatchTicket,
    spec: GatherQmmPairedSpec,
    d: GatherPairedDims,
) common.DispatchError!common.DispatchResult {
    const g = comptime graphs.segDbGraph(fmt, pk, true);
    const root = g.single;
    const bundle = comptime bundleForGraph(g);
    var fc: qs.FnConstants = .{};
    try fc.putUint32(0, d.chosen_plan.gx);
    try fc.putUint32(1, d.g_shift);
    try fc.putBool(2, d.has_rmap);
    try fc.putUint32(3, d.epi_mode);
    try fc.putUint32(4, d.esc_mask);
    try fc.putBool(5, d.weighted != 0);
    const pso = try common.compilePipelineFc(dev, cache, bundle, &fc);
    const tg_threads = d.chosen_plan.tgThreads();
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = graphs.segDbSmemBytes(d.chosen_plan.sched == .db, d.chosen_plan.bk, d.chosen_plan.pad),
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < tg_threads) return error.OccupancyFloorFailed;

    const nw = d.n_cols * 2;
    const cols = common.ceilDiv(nw, 64);
    const grid_x = if (d.chosen_plan.gx > 0) d.chosen_plan.gx else cols;
    const grid_y = if (d.chosen_plan.gx > 0) common.ceilDiv(d.max_tiles, d.chosen_plan.gx) * cols else d.max_tiles;
    const grid: [3]u32 = .{ grid_x, grid_y, 1 };
    const tg: [3]u32 = .{ tg_threads, 1, 1 };

    const p: graphs.GatherQmmPairedParams = .{
        .nw = nw,
        .k_dim = d.k_dim,
        .up_off = d.up_off,
        .limit_u32 = d.limit_u32,
    };
    const em = epiMeta(spec.epilogue);

    try common.bindPipelineFc(enc, ticket, pso, &fc);
    try enc.setTensorReadOnly(spec.x, comptime common.bufSlot(root, "x"));
    try enc.setTensorReadOnly(spec.w, comptime common.bufSlot(root, "w"));
    try enc.setTensorReadOnly(spec.scales, comptime common.bufSlot(root, "scales"));
    if (comptime (fmt != .mxfp4 and fmt != .nvfp4)) {
        try enc.setTensorReadOnly(spec.biases.?, comptime common.bufSlot(root, "biases"));
    }
    try enc.setTensorReadOnly(spec.up_w, comptime common.bufSlot(root, "up_w"));
    try enc.setTensorReadOnly(spec.up_scales, comptime common.bufSlot(root, "up_scales"));
    if (comptime (fmt != .mxfp4 and fmt != .nvfp4)) {
        try enc.setTensorReadOnly(spec.up_biases.?, comptime common.bufSlot(root, "up_biases"));
    }
    try enc.setTensorReadOnly(spec.tiles, comptime common.bufSlot(root, "tiles"));
    try enc.setTensorReadOnly(spec.tile_count, comptime common.bufSlot(root, "tile_count"));
    try enc.setTensorReadOnly(spec.rmap orelse spec.tiles, comptime common.bufSlot(root, "rmap"));
    try enc.setTensorReadOnly(em.sigtab orelse spec.x, comptime common.bufSlot(root, "sigtab"));
    try enc.setTensorReadOnly(spec.expert_scales.gate orelse spec.x, comptime common.bufSlot(root, "gsc"));
    try enc.setTensorReadOnly(spec.expert_scales.up orelse spec.x, comptime common.bufSlot(root, "usc"));
    try enc.setTensorReadOnly(em.rw orelse spec.dummy_f32, comptime common.bufSlot(root, "rw"));
    try enc.setTensorReadOnly(em.row_wt orelse spec.dummy_f32, comptime common.bufSlot(root, "row_wt"));
    try enc.setTensor(spec.y, comptime common.bufSlot(root, "y"));
    try enc.setValue(graphs.GatherQmmPairedParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .graph_name = common.graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

pub fn encodeGatherQmmPaired(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: GatherQmmPairedSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const em = epiMeta(spec.epilogue);
    const facts: op_contract.Facts(GatherPairedArg) = .init(.{
        .x = spec.x.facts(),
        .w = spec.w.facts(),
        .scales = spec.scales.facts(),
        .biases = if (spec.biases) |b| b.facts() else null,
        .up_w = spec.up_w.facts(),
        .up_scales = spec.up_scales.facts(),
        .up_biases = if (spec.up_biases) |b| b.facts() else null,
        .tiles = spec.tiles.facts(),
        .tile_count = spec.tile_count.facts(),
        .rmap = if (spec.rmap) |r| r.facts() else null,
        .sigtab = if (em.sigtab) |t| t.facts() else null,
        .gsc = if (spec.expert_scales.gate) |g| g.facts() else null,
        .usc = if (spec.expert_scales.up) |u| u.facts() else null,
        .rw = if (em.rw) |r| r.facts() else null,
        .row_wt = if (em.row_wt) |w| w.facts() else null,
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&GATHER_PAIRED_CONTRACT, .metal, &facts, .{
        .format = spec.format,
        .fused_bank = spec.fused_bank,
        .epi_mode = em.mode,
        .limit_u32 = em.limit_u32,
        .prompt = spec.prompt,
        .override_plan = spec.override_plan,
    });
    inline for ([_]graphs.SegDbFmt{ .affine2, .affine3, .affine4, .affine8, .mxfp4, .nvfp4 }) |fmt| {
        if (v.dims.fmt == fmt) {
            inline for ([_]graphs.SegDbPlanKind{ .db32, .db64, .db96, .seg64, .seg96_k128, .seg128_k128 }) |pk| {
                if (v.dims.plan_kind == pk) {
                    return dispatchSegDbPaired(fmt, pk, dev, cache, enc, v.ticket(), spec, v.dims);
                }
            }
        }
    }
    return error.InvalidShape;
}

// ── 4. Staged FP4 Plain (+ Optional Token-Order Scatter) Dispatch ──

pub const GatherQmmStagedSpec = struct {
    format: QuantFormatSpec,
    x: qs.Tensor,
    w: qs.Tensor,
    scales: qs.Tensor,
    tiles: qs.Tensor,
    tile_count: qs.Tensor,
    rmap: ?qs.Tensor = null,
    scatter: ?ScatterSpec = null,
    y: qs.Tensor,
    override_tile: ?StagedTile = null,
};

pub const StagedPlainArg = enum(u8) { x, w, scales, tiles, tile_count, rmap, ridx, y };

pub const StagedPlainDims = struct {
    m_rows: u32,
    e_dim: u32,
    n_cols: u32,
    k_dim: u32,
    max_tiles: u32,
    has_rmap: bool,
    scat_k: u32,
    fmt: graphs.StagedFp4Fmt,
    tile: StagedTile,
    tile_idx: usize,
};

/// Contract check parameters for prompt-only staged plain/scatter FP4 gather.
/// Staged paths serve prompt calls only (`prompt = true` in v1); `M < 16` is a caller speed choice.
pub const StagedPlainCheck = struct {
    format: QuantFormatSpec,
    scat_k: u32 = 0,
    override_tile: ?StagedTile = null,
};

fn validateStagedPlainDims(
    facts: *const op_contract.Facts(StagedPlainArg),
    cp: StagedPlainCheck,
) op_contract.Error!op_contract.Need(StagedPlainArg, StagedPlainDims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const wf = facts.get(.w) orelse return error.InvalidShape;
    const scf = facts.get(.scales) orelse return error.InvalidShape;
    const tilesf = facts.get(.tiles) orelse return error.InvalidShape;
    const cntf = facts.get(.tile_count) orelse return error.InvalidShape;
    const yf = facts.get(.y) orelse return error.InvalidShape;

    const fmt = cp.format.stagedFmt() orelse return error.InvalidShape;
    const x_rows = try op_contract.checkedPosDimU32(xf.shape[0]);
    if (xf.shape[1] != 1) return error.InvalidShape;
    const k = try op_contract.checkedPosDimU32(xf.shape[2]);
    const e = try op_contract.checkedPosDimU32(wf.shape[0]);
    const n = try op_contract.checkedPosDimU32(wf.shape[1]);
    const w_cols = try op_contract.checkedPosDimU32(wf.shape[2]);
    if (e > MAX_EXPERTS or @as(u64, w_cols) * 8 != k) return error.InvalidShape;

    const n_groups = k / cp.format.group;
    if (scf.shape[0] != wf.shape[0] or scf.shape[1] != wf.shape[1] or scf.shape[2] != @as(i32, @intCast(n_groups))) return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(yf.shape[0]);
    if (yf.shape[1] != 1 or yf.shape[2] != wf.shape[1]) return error.InvalidShape;

    const tile = cp.override_tile orelse stagedPlan(m, e);
    const tile_idx = tile.tileIndex() orelse return error.InvalidShape;
    if ((k % 64) != 0 or (n % 64) != 0 or (k % tile.bk) != 0 or (n % tile.bn) != 0) return error.InvalidShape;

    var has_rmap = false;
    var rmap_elems: u64 = 0;
    var ridx_elems: u64 = 0;
    if (cp.scat_k > 0) {
        if (cp.scat_k > 8 or (m % cp.scat_k) != 0) return error.InvalidShape;
        const rf = facts.get(.rmap) orelse return error.InvalidShape;
        const rxf = facts.get(.ridx) orelse return error.InvalidShape;
        if (rf.shape[0] != yf.shape[0] or rxf.shape[0] != yf.shape[0]) return error.InvalidShape;
        if (x_rows != m) return error.InvalidShape;
        rmap_elems = m;
        ridx_elems = m;
    } else if (facts.get(.rmap)) |rf| {
        if (rf.shape[0] != yf.shape[0]) return error.InvalidShape;
        if (@as(u64, x_rows) * k >= std.math.maxInt(u32)) return error.InvalidShape;
        has_rmap = true;
        rmap_elems = m;
    } else if (x_rows != m) {
        return error.InvalidShape;
    }

    const tiles_u32 = try op_contract.checkedPosDimU32(tilesf.shape[0]);
    if ((tiles_u32 % 4) != 0 or cntf.shape[0] != 1) return error.InvalidShape;
    const max_tiles = tiles_u32 / 4;
    if (max_tiles < maxTilesFor(m, e, tile.bm)) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(xf, 16) or
        !op_contract.isByteOffsetAligned(wf, 16) or
        !op_contract.isByteOffsetAligned(tilesf, 16) or
        !op_contract.isByteOffsetAligned(yf, 8) or
        !op_contract.isByteOffsetAligned(cntf, 4))
    {
        return error.InvalidShape;
    }
    if (facts.get(.rmap)) |rf| {
        if (!op_contract.isByteOffsetAligned(rf, 4)) return error.InvalidShape;
    }
    if (facts.get(.ridx)) |rxf| {
        if (!op_contract.isByteOffsetAligned(rxf, 4)) return error.InvalidShape;
    }

    return .{
        .dims = .{
            .m_rows = m,
            .e_dim = e,
            .n_cols = n,
            .k_dim = k,
            .max_tiles = max_tiles,
            .has_rmap = has_rmap,
            .scat_k = cp.scat_k,
            .fmt = fmt,
            .tile = tile,
            .tile_idx = tile_idx,
        },
        .elems = .init(.{
            .x = try op_contract.checkedMulU64(x_rows, k),
            .w = try op_contract.checkedMulU64(try op_contract.checkedMulU64(e, n), w_cols),
            .scales = try op_contract.checkedMulU64(try op_contract.checkedMulU64(e, n), n_groups),
            .tiles = tiles_u32,
            .tile_count = 1,
            .rmap = rmap_elems,
            .ridx = ridx_elems,
            .y = try op_contract.checkedMulU64(m, n),
        }),
    };
}

pub const STAGED_PLAIN_CONTRACT: op_contract.OpContract(StagedPlainArg, common.Route, StagedPlainCheck, StagedPlainDims) = .{
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .scales = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.uint8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .tiles = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .tile_count = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .rmap = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ridx = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &STAGED_ALL_KERNELS }),
    .dims = validateStagedPlainDims,
};

fn dispatchStagedPlain(
    comptime fmt: graphs.StagedFp4Fmt,
    comptime tile_idx: usize,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    ticket: op_contract.DispatchTicket,
    spec: GatherQmmStagedSpec,
    d: StagedPlainDims,
) common.DispatchError!common.DispatchResult {
    const g = comptime graphs.stagedGraph(fmt, tile_idx, false);
    const root = g.single;
    const bundle = comptime bundleForGraph(g);
    var fc: qs.FnConstants = .{};
    try fc.putInt32(6, @intCast(d.n_cols));
    try fc.putInt32(7, @intCast(d.k_dim));
    try fc.putUint32(8, d.tile.gx);
    try fc.putBool(9, d.has_rmap);
    try fc.putUint32(10, d.scat_k);
    const pso = try common.compilePipelineFc(dev, cache, bundle, &fc);
    const tg_threads = d.tile.tgThreads();
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = comptime graphs.stagedSmemBytes(graphs.STAGED_TILES[tile_idx]),
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < tg_threads) return error.OccupancyFloorFailed;

    const cols = d.n_cols / d.tile.bn;
    const grid_x = if (d.tile.gx > 0) d.tile.gx else cols;
    const grid_y = if (d.tile.gx > 0) common.ceilDiv(d.max_tiles, d.tile.gx) * cols else d.max_tiles;
    const grid: [3]u32 = .{ grid_x, grid_y, 1 };
    const tg: [3]u32 = .{ tg_threads, 1, 1 };

    const p: graphs.GatherQmmStagedPlainParams = .{ .qs__empty = 0 };

    const rmap_t = if (spec.scatter) |sc| sc.rows else (spec.rmap orelse spec.tiles);
    const ridx_t = if (spec.scatter) |sc| sc.ridx else spec.tiles;

    try common.bindPipelineFc(enc, ticket, pso, &fc);
    try enc.setTensorReadOnly(spec.x, comptime common.bufSlot(root, "x"));
    try enc.setTensorReadOnly(spec.w, comptime common.bufSlot(root, "w"));
    try enc.setTensorReadOnly(spec.scales, comptime common.bufSlot(root, "scales"));
    try enc.setTensorReadOnly(spec.tiles, comptime common.bufSlot(root, "tiles"));
    try enc.setTensorReadOnly(spec.tile_count, comptime common.bufSlot(root, "tile_count"));
    try enc.setTensorReadOnly(rmap_t, comptime common.bufSlot(root, "rmap"));
    try enc.setTensorReadOnly(ridx_t, comptime common.bufSlot(root, "ridx"));
    try enc.setTensor(spec.y, comptime common.bufSlot(root, "y"));
    try enc.setValue(graphs.GatherQmmStagedPlainParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .graph_name = common.graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

pub fn encodeGatherQmmStaged(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: GatherQmmStagedSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (spec.scatter != null and spec.rmap != null) return error.InvalidShape;
    const scat_k: u32 = if (spec.scatter) |sc| sc.k else 0;
    const facts: op_contract.Facts(StagedPlainArg) = .init(.{
        .x = spec.x.facts(),
        .w = spec.w.facts(),
        .scales = spec.scales.facts(),
        .tiles = spec.tiles.facts(),
        .tile_count = spec.tile_count.facts(),
        .rmap = if (spec.scatter) |sc| sc.rows.facts() else if (spec.rmap) |r| r.facts() else null,
        .ridx = if (spec.scatter) |sc| sc.ridx.facts() else null,
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&STAGED_PLAIN_CONTRACT, .metal, &facts, .{
        .format = spec.format,
        .scat_k = scat_k,
        .override_tile = spec.override_tile,
    });
    inline for ([_]graphs.StagedFp4Fmt{ .mxfp4, .nvfp4 }) |fmt| {
        if (v.dims.fmt == fmt) {
            inline for (0..graphs.STAGED_TILES.len) |ti| {
                if (v.dims.tile_idx == ti) {
                    return dispatchStagedPlain(fmt, ti, dev, cache, enc, v.ticket(), spec, v.dims);
                }
            }
        }
    }
    return error.InvalidShape;
}

// ── 5. Staged FP4 Paired Gate+Up Dispatch ──

pub const GatherQmmStagedPairedSpec = struct {
    format: QuantFormatSpec,
    x: qs.Tensor,
    w: qs.Tensor,
    scales: qs.Tensor,
    up_w: qs.Tensor,
    up_scales: qs.Tensor,
    fused_bank: bool = true,
    tiles: qs.Tensor,
    tile_count: qs.Tensor,
    rmap: ?qs.Tensor = null,
    epilogue: EpilogueSpec,
    expert_scales: ExpertScalesSpec = .{},
    y: qs.Tensor,
    dummy_f32: qs.Tensor,
    override_tile: ?StagedTile = null,
};

pub const StagedPairedArg = enum(u8) { x, w, scales, up_w, up_scales, tiles, tile_count, rmap, sigtab, gsc, usc, rw, row_wt, y };

pub const StagedPairedDims = struct {
    m_rows: u32,
    e_dim: u32,
    n_cols: u32,
    k_dim: u32,
    up_off: u32,
    max_tiles: u32,
    has_rmap: bool,
    epi_mode: u32,
    esc_mask: u32,
    weighted: u32,
    limit_u32: u32,
    fmt: graphs.StagedFp4Fmt,
    tile: StagedTile,
    tile_idx: usize,
};

/// Contract check parameters for prompt-only staged paired FP4 gather.
/// Staged paths serve prompt calls only (`prompt = true` in v1); `M < 16` is a caller speed choice,
/// and v1's `E >= 8` expert-scales floor was an MLX constant-memory binding quirk that does not
/// apply to v2's `device` buffer binding.
pub const StagedPairedCheck = struct {
    format: QuantFormatSpec,
    fused_bank: bool,
    epi_mode: u32,
    limit_u32: u32,
    override_tile: ?StagedTile = null,
};

fn validateStagedPairedDims(
    facts: *const op_contract.Facts(StagedPairedArg),
    cp: StagedPairedCheck,
) op_contract.Error!op_contract.Need(StagedPairedArg, StagedPairedDims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const wf = facts.get(.w) orelse return error.InvalidShape;
    const scf = facts.get(.scales) orelse return error.InvalidShape;
    const uwf = facts.get(.up_w) orelse return error.InvalidShape;
    const usf = facts.get(.up_scales) orelse return error.InvalidShape;
    const tilesf = facts.get(.tiles) orelse return error.InvalidShape;
    const cntf = facts.get(.tile_count) orelse return error.InvalidShape;
    const yf = facts.get(.y) orelse return error.InvalidShape;

    const fmt = cp.format.stagedFmt() orelse return error.InvalidShape;
    const x_rows = try op_contract.checkedPosDimU32(xf.shape[0]);
    if (xf.shape[1] != 1) return error.InvalidShape;
    const k = try op_contract.checkedPosDimU32(xf.shape[2]);
    const e = try op_contract.checkedPosDimU32(wf.shape[0]);
    const w_n = try op_contract.checkedPosDimU32(wf.shape[1]);
    const w_cols = try op_contract.checkedPosDimU32(wf.shape[2]);
    if (e > MAX_EXPERTS or @as(u64, w_cols) * 8 != k) return error.InvalidShape;
    if (uwf.shape[0] != wf.shape[0] or uwf.shape[1] != wf.shape[1] or uwf.shape[2] != wf.shape[2]) return error.InvalidShape;

    const n: u32 = if (cp.fused_bank) blk: {
        if ((w_n % 64) != 0) return error.InvalidShape;
        break :blk w_n / 2;
    } else blk: {
        if ((w_n % 32) != 0) return error.InvalidShape;
        break :blk w_n;
    };
    const up_off: u32 = if (cp.fused_bank) n else 0;
    const nw = n * 2;

    const n_groups = k / cp.format.group;
    if (scf.shape[0] != wf.shape[0] or scf.shape[1] != wf.shape[1] or scf.shape[2] != @as(i32, @intCast(n_groups))) return error.InvalidShape;
    if (usf.shape[0] != uwf.shape[0] or usf.shape[1] != uwf.shape[1] or usf.shape[2] != @as(i32, @intCast(n_groups))) return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(yf.shape[0]);
    if (yf.shape[1] != 1 or yf.shape[2] != @as(i32, @intCast(n))) return error.InvalidShape;

    const tile = cp.override_tile orelse stagedPlan(m, e);
    const tile_idx = tile.tileIndex() orelse return error.InvalidShape;
    if ((k % 64) != 0 or (nw % 64) != 0 or (k % tile.bk) != 0 or (nw % tile.bn) != 0) return error.InvalidShape;

    var has_rmap = false;
    if (facts.get(.rmap)) |rf| {
        if (rf.shape[0] != yf.shape[0]) return error.InvalidShape;
        if (@as(u64, x_rows) * k >= std.math.maxInt(u32)) return error.InvalidShape;
        has_rmap = true;
    } else if (x_rows != m) {
        return error.InvalidShape;
    }

    var esc_mask: u32 = 0;
    if (facts.get(.gsc)) |gf| {
        if (gf.shape[0] != wf.shape[0]) return error.InvalidShape;
        esc_mask |= 1;
    }
    if (facts.get(.usc)) |uf| {
        if (uf.shape[0] != wf.shape[0]) return error.InvalidShape;
        esc_mask |= 2;
    }

    var sigtab_elems: u64 = 0;
    var rw_elems: u64 = 0;
    var row_wt_elems: u64 = 0;
    var weighted: u32 = 0;
    if (cp.epi_mode == 2) {
        const rwf = facts.get(.rw) orelse return error.InvalidShape;
        if (rwf.shape[0] != yf.shape[0]) return error.InvalidShape;
        rw_elems = m;
    } else {
        const stf = facts.get(.sigtab) orelse return error.InvalidShape;
        if (stf.shape[0] != 65536) return error.InvalidShape;
        sigtab_elems = 65536;
        if (facts.get(.row_wt)) |wtf| {
            if (wtf.shape[0] != yf.shape[0]) return error.InvalidShape;
            row_wt_elems = m;
            weighted = 1;
        }
    }

    const tiles_u32 = try op_contract.checkedPosDimU32(tilesf.shape[0]);
    if ((tiles_u32 % 4) != 0 or cntf.shape[0] != 1) return error.InvalidShape;
    const max_tiles = tiles_u32 / 4;
    if (max_tiles < maxTilesFor(m, e, tile.bm)) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(xf, 16) or
        !op_contract.isByteOffsetAligned(wf, 16) or
        !op_contract.isByteOffsetAligned(uwf, 16) or
        !op_contract.isByteOffsetAligned(tilesf, 16) or
        !op_contract.isByteOffsetAligned(yf, 8) or
        !op_contract.isByteOffsetAligned(cntf, 4))
    {
        return error.InvalidShape;
    }
    if (facts.get(.rmap)) |rf| {
        if (!op_contract.isByteOffsetAligned(rf, 4)) return error.InvalidShape;
    }
    if (facts.get(.sigtab)) |stf| {
        if (!op_contract.isByteOffsetAligned(stf, 2)) return error.InvalidShape;
    }
    if (facts.get(.gsc)) |gf| {
        if (!op_contract.isByteOffsetAligned(gf, 2)) return error.InvalidShape;
    }
    if (facts.get(.usc)) |uf| {
        if (!op_contract.isByteOffsetAligned(uf, 2)) return error.InvalidShape;
    }
    if (facts.get(.rw)) |rwf| {
        if (!op_contract.isByteOffsetAligned(rwf, 4)) return error.InvalidShape;
    }
    if (facts.get(.row_wt)) |wtf| {
        if (!op_contract.isByteOffsetAligned(wtf, 4)) return error.InvalidShape;
    }

    const w_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(e, w_n), w_cols);
    const sc_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(e, w_n), n_groups);
    return .{
        .dims = .{
            .m_rows = m,
            .e_dim = e,
            .n_cols = n,
            .k_dim = k,
            .up_off = up_off,
            .max_tiles = max_tiles,
            .has_rmap = has_rmap,
            .epi_mode = cp.epi_mode,
            .esc_mask = esc_mask,
            .weighted = weighted,
            .limit_u32 = cp.limit_u32,
            .fmt = fmt,
            .tile = tile,
            .tile_idx = tile_idx,
        },
        .elems = .init(.{
            .x = try op_contract.checkedMulU64(x_rows, k),
            .w = w_elems,
            .scales = sc_elems,
            .up_w = w_elems,
            .up_scales = sc_elems,
            .tiles = tiles_u32,
            .tile_count = 1,
            .rmap = if (has_rmap) m else 0,
            .sigtab = sigtab_elems,
            .gsc = if ((esc_mask & 1) != 0) e else 0,
            .usc = if ((esc_mask & 2) != 0) e else 0,
            .rw = rw_elems,
            .row_wt = row_wt_elems,
            .y = try op_contract.checkedMulU64(m, n),
        }),
    };
}

pub const STAGED_PAIRED_CONTRACT: op_contract.OpContract(StagedPairedArg, common.Route, StagedPairedCheck, StagedPairedDims) = .{
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .scales = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.uint8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .up_w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .up_scales = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.uint8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .tiles = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .tile_count = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .rmap = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .sigtab = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .gsc = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .usc = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .rw = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .row_wt = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &STAGED_ALL_KERNELS }),
    .dims = validateStagedPairedDims,
};

fn dispatchStagedPaired(
    comptime fmt: graphs.StagedFp4Fmt,
    comptime tile_idx: usize,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    ticket: op_contract.DispatchTicket,
    spec: GatherQmmStagedPairedSpec,
    d: StagedPairedDims,
) common.DispatchError!common.DispatchResult {
    const g = comptime graphs.stagedGraph(fmt, tile_idx, true);
    const root = g.single;
    const bundle = comptime bundleForGraph(g);
    const nw = d.n_cols * 2;
    var fc: qs.FnConstants = .{};
    try fc.putInt32(6, @intCast(nw));
    try fc.putInt32(7, @intCast(d.k_dim));
    try fc.putUint32(8, d.tile.gx);
    try fc.putBool(9, d.has_rmap);
    try fc.putUint32(11, d.epi_mode);
    try fc.putUint32(12, d.esc_mask);
    try fc.putBool(13, d.weighted != 0);
    const pso = try common.compilePipelineFc(dev, cache, bundle, &fc);
    const tg_threads = d.tile.tgThreads();
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = comptime graphs.stagedSmemBytes(graphs.STAGED_TILES[tile_idx]),
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < tg_threads) return error.OccupancyFloorFailed;

    const cols = nw / d.tile.bn;
    const grid_x = if (d.tile.gx > 0) d.tile.gx else cols;
    const grid_y = if (d.tile.gx > 0) common.ceilDiv(d.max_tiles, d.tile.gx) * cols else d.max_tiles;
    const grid: [3]u32 = .{ grid_x, grid_y, 1 };
    const tg: [3]u32 = .{ tg_threads, 1, 1 };

    const p: graphs.GatherQmmStagedPairedParams = .{
        .up_off = d.up_off,
        .limit_u32 = d.limit_u32,
    };
    const em = epiMeta(spec.epilogue);

    try common.bindPipelineFc(enc, ticket, pso, &fc);
    try enc.setTensorReadOnly(spec.x, comptime common.bufSlot(root, "x"));
    try enc.setTensorReadOnly(spec.w, comptime common.bufSlot(root, "w"));
    try enc.setTensorReadOnly(spec.scales, comptime common.bufSlot(root, "scales"));
    try enc.setTensorReadOnly(spec.up_w, comptime common.bufSlot(root, "up_w"));
    try enc.setTensorReadOnly(spec.up_scales, comptime common.bufSlot(root, "up_scales"));
    try enc.setTensorReadOnly(spec.tiles, comptime common.bufSlot(root, "tiles"));
    try enc.setTensorReadOnly(spec.tile_count, comptime common.bufSlot(root, "tile_count"));
    try enc.setTensorReadOnly(spec.rmap orelse spec.tiles, comptime common.bufSlot(root, "rmap"));
    try enc.setTensorReadOnly(em.sigtab orelse spec.x, comptime common.bufSlot(root, "sigtab"));
    try enc.setTensorReadOnly(spec.expert_scales.gate orelse spec.x, comptime common.bufSlot(root, "gsc"));
    try enc.setTensorReadOnly(spec.expert_scales.up orelse spec.x, comptime common.bufSlot(root, "usc"));
    try enc.setTensorReadOnly(em.rw orelse spec.dummy_f32, comptime common.bufSlot(root, "rw"));
    try enc.setTensorReadOnly(em.row_wt orelse spec.dummy_f32, comptime common.bufSlot(root, "row_wt"));
    try enc.setTensor(spec.y, comptime common.bufSlot(root, "y"));
    try enc.setValue(graphs.GatherQmmStagedPairedParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .graph_name = common.graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

pub fn encodeGatherQmmStagedPaired(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: GatherQmmStagedPairedSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const em = epiMeta(spec.epilogue);
    const facts: op_contract.Facts(StagedPairedArg) = .init(.{
        .x = spec.x.facts(),
        .w = spec.w.facts(),
        .scales = spec.scales.facts(),
        .up_w = spec.up_w.facts(),
        .up_scales = spec.up_scales.facts(),
        .tiles = spec.tiles.facts(),
        .tile_count = spec.tile_count.facts(),
        .rmap = if (spec.rmap) |r| r.facts() else null,
        .sigtab = if (em.sigtab) |t| t.facts() else null,
        .gsc = if (spec.expert_scales.gate) |g| g.facts() else null,
        .usc = if (spec.expert_scales.up) |u| u.facts() else null,
        .rw = if (em.rw) |r| r.facts() else null,
        .row_wt = if (em.row_wt) |w| w.facts() else null,
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&STAGED_PAIRED_CONTRACT, .metal, &facts, .{
        .format = spec.format,
        .fused_bank = spec.fused_bank,
        .epi_mode = em.mode,
        .limit_u32 = em.limit_u32,
        .override_tile = spec.override_tile,
    });
    inline for ([_]graphs.StagedFp4Fmt{ .mxfp4, .nvfp4 }) |fmt| {
        if (v.dims.fmt == fmt) {
            inline for (0..graphs.STAGED_TILES.len) |ti| {
                if (v.dims.tile_idx == ti) {
                    return dispatchStagedPaired(fmt, ti, dev, cache, enc, v.ticket(), spec, v.dims);
                }
            }
        }
    }
    return error.InvalidShape;
}

test "gemm_gather/gather_qmm: planner, staged gate-up schedule, and contracts match v1" {
    // Exact port of src/gather/gather.zig casePlanner + caseStagedGateUpSchedule.
    try std.testing.expectEqual(Plan{ .sched = .db, .bm = 96, .bk = 64, .gx = 32, .pad = 0 }, plan(81920, 512, 2560, 640, false));
    try std.testing.expectEqual(Plan{ .sched = .seg, .bm = 128, .bk = 128, .gx = 32, .pad = 8192 }, plan(81920, 512, 2560, 640, true));
    try std.testing.expectEqual(Plan{ .sched = .db, .bm = 64, .bk = 64, .gx = 0, .pad = 0 }, plan(16384, 512, 2560, 640, false));
    try std.testing.expectEqual(Plan{ .sched = .seg, .bm = 64, .bk = 64, .gx = 0, .pad = 0 }, plan(129, 8, 96, 64, false));

    try std.testing.expect(!stagedServesGateUp(17638 * 6, 384, 5120, 2304));
    try std.testing.expect(!stagedServesGateUp(8192 * 6, 384, 5120, 2304));
    try std.testing.expect(stagedServesGateUp(4096 * 6, 384, 5120, 2304));
    try std.testing.expect(stagedServesGateUp(1254 * 6, 384, 5120, 2304));
    try std.testing.expect(stagedDownWide(96 * 384, 384) != null);
    try std.testing.expect(stagedDownWide(95 * 384, 384) == null);

    // Tile scan contract happy & negative.
    const max_t = maxTilesFor(340, 8, 64);
    const ok_scan: op_contract.Facts(TileScanArg) = .init(.{
        .idx = common.makeFakeFacts(&.{340}, .uint32, 1),
        .tiles = common.makeFakeFacts(&.{max_t * 4}, .uint32, 2),
        .tile_count = common.makeFakeFacts(&.{1}, .uint32, 3),
    });
    _ = try op_contract.validate(&TILE_SCAN_CONTRACT, .metal, &ok_scan, .{ .n_experts = 8, .bm = 64 });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&TILE_SCAN_CONTRACT, .metal, &ok_scan, .{ .n_experts = 8, .bm = 48 }));

    // Plain gather contract happy (affine4 g=64) & negative (FP4 with bias).
    const ok_plain: op_contract.Facts(GatherPlainArg) = .init(.{
        .x = common.makeFakeFacts(&.{ 340, 1, 256 }, .bfloat16, 10),
        .w = common.makeFakeFacts(&.{ 8, 128, 32 }, .uint32, 11),
        .scales = common.makeFakeFacts(&.{ 8, 128, 4 }, .bfloat16, 12),
        .biases = common.makeFakeFacts(&.{ 8, 128, 4 }, .bfloat16, 13),
        .tiles = common.makeFakeFacts(&.{max_t * 4}, .uint32, 14),
        .tile_count = common.makeFakeFacts(&.{1}, .uint32, 15),
        .rmap = null,
        .y = common.makeFakeFacts(&.{ 340, 1, 128 }, .bfloat16, 16),
    });
    _ = try op_contract.validate(&GATHER_PLAIN_CONTRACT, .metal, &ok_plain, .{ .format = .{ .bits = 4, .group = 64, .mx = false }, .override_plan = null });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&GATHER_PLAIN_CONTRACT, .metal, &ok_plain, .{ .format = .{ .bits = 4, .group = 32, .mx = true }, .override_plan = null }));

    // Alignment negative tests across ALL 5 gather_qmm contracts:
    // aligned non-zero view control passes; view offset by one element fails closed with error.InvalidShape.
    {
        var aligned_scan = ok_scan;
        aligned_scan.set(.tiles, common.makeFakeFactsAt(&.{max_t * 4}, .uint32, 2, 16));
        _ = try op_contract.validate(&TILE_SCAN_CONTRACT, .metal, &aligned_scan, .{ .n_experts = 8, .bm = 64 });
        var bad_scan = ok_scan;
        bad_scan.set(.tiles, common.makeFakeFactsAt(&.{max_t * 4}, .uint32, 2, 4));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&TILE_SCAN_CONTRACT, .metal, &bad_scan, .{ .n_experts = 8, .bm = 64 }));
    }

    // 1. GATHER_PLAIN_CONTRACT (tiles/w/x: 16 B, y: 8 B)
    {
        const plain_check: GatherPlainCheck = .{ .format = .{ .bits = 4, .group = 64, .mx = false }, .override_plan = null };
        const aligned_plain: op_contract.Facts(GatherPlainArg) = .init(.{
            .x = common.makeFakeFactsAt(&.{ 340, 1, 256 }, .bfloat16, 10, 16),
            .w = common.makeFakeFactsAt(&.{ 8, 128, 32 }, .uint32, 11, 16),
            .scales = common.makeFakeFactsAt(&.{ 8, 128, 4 }, .bfloat16, 12, 2),
            .biases = common.makeFakeFactsAt(&.{ 8, 128, 4 }, .bfloat16, 13, 2),
            .tiles = common.makeFakeFactsAt(&.{max_t * 4}, .uint32, 14, 16),
            .tile_count = common.makeFakeFactsAt(&.{1}, .uint32, 15, 4),
            .rmap = null,
            .y = common.makeFakeFactsAt(&.{ 340, 1, 128 }, .bfloat16, 16, 8),
        });
        _ = try op_contract.validate(&GATHER_PLAIN_CONTRACT, .metal, &aligned_plain, plain_check);

        var bad_x = ok_plain;
        bad_x.set(.x, common.makeFakeFactsAt(&.{ 340, 1, 256 }, .bfloat16, 10, 2));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GATHER_PLAIN_CONTRACT, .metal, &bad_x, plain_check));
        var bad_w = ok_plain;
        bad_w.set(.w, common.makeFakeFactsAt(&.{ 8, 128, 32 }, .uint32, 11, 4));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GATHER_PLAIN_CONTRACT, .metal, &bad_w, plain_check));
        var bad_t = ok_plain;
        bad_t.set(.tiles, common.makeFakeFactsAt(&.{max_t * 4}, .uint32, 14, 4));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GATHER_PLAIN_CONTRACT, .metal, &bad_t, plain_check));
        var bad_y = ok_plain;
        bad_y.set(.y, common.makeFakeFactsAt(&.{ 340, 1, 128 }, .bfloat16, 16, 2));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GATHER_PLAIN_CONTRACT, .metal, &bad_y, plain_check));
    }

    // 2. GATHER_PAIRED_CONTRACT (tiles/w/up_w/x: 16 B, y: 8 B)
    {
        const paired_check: GatherPairedCheck = .{
            .format = .{ .bits = 4, .group = 16, .mx = true },
            .fused_bank = false,
            .epi_mode = 2,
            .limit_u32 = @bitCast(@as(f32, 7.0)),
            .override_plan = .{ .sched = .db, .bm = 64, .bk = 64, .gx = 32, .pad = 0 },
        };
        const ok_paired: op_contract.Facts(GatherPairedArg) = .init(.{
            .x = common.makeFakeFactsAt(&.{ 340, 1, 256 }, .bfloat16, 20, 16),
            .w = common.makeFakeFactsAt(&.{ 8, 128, 32 }, .uint32, 21, 16),
            .scales = common.makeFakeFactsAt(&.{ 8, 128, 16 }, .uint8, 22, 1),
            .biases = null,
            .up_w = common.makeFakeFactsAt(&.{ 8, 128, 32 }, .uint32, 23, 16),
            .up_scales = common.makeFakeFactsAt(&.{ 8, 128, 16 }, .uint8, 24, 1),
            .up_biases = null,
            .tiles = common.makeFakeFactsAt(&.{max_t * 4}, .uint32, 25, 16),
            .tile_count = common.makeFakeFactsAt(&.{1}, .uint32, 26, 4),
            .rmap = null,
            .sigtab = null,
            .gsc = null,
            .usc = null,
            .rw = common.makeFakeFactsAt(&.{340}, .float32, 27, 4),
            .row_wt = null,
            .y = common.makeFakeFactsAt(&.{ 340, 1, 128 }, .bfloat16, 28, 8),
        });
        _ = try op_contract.validate(&GATHER_PAIRED_CONTRACT, .metal, &ok_paired, paired_check);

        var bad_x = ok_paired;
        bad_x.set(.x, common.makeFakeFactsAt(&.{ 340, 1, 256 }, .bfloat16, 20, 2));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GATHER_PAIRED_CONTRACT, .metal, &bad_x, paired_check));
        var bad_w = ok_paired;
        bad_w.set(.w, common.makeFakeFactsAt(&.{ 8, 128, 32 }, .uint32, 21, 4));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GATHER_PAIRED_CONTRACT, .metal, &bad_w, paired_check));
        var bad_uw = ok_paired;
        bad_uw.set(.up_w, common.makeFakeFactsAt(&.{ 8, 128, 32 }, .uint32, 23, 4));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GATHER_PAIRED_CONTRACT, .metal, &bad_uw, paired_check));
        var bad_t = ok_paired;
        bad_t.set(.tiles, common.makeFakeFactsAt(&.{max_t * 4}, .uint32, 25, 4));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GATHER_PAIRED_CONTRACT, .metal, &bad_t, paired_check));
        var bad_y = ok_paired;
        bad_y.set(.y, common.makeFakeFactsAt(&.{ 340, 1, 128 }, .bfloat16, 28, 2));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GATHER_PAIRED_CONTRACT, .metal, &bad_y, paired_check));
    }

    // 3. STAGED_PLAIN_CONTRACT (tiles/w/x: 16 B, y: 8 B)
    {
        const tile: StagedTile = .{ .bm = 64, .wm = 4, .wn = 1, .gx = 32, .bn = 64, .bk = 64 };
        const stg_plain_check: StagedPlainCheck = .{
            .format = .{ .bits = 4, .group = 16, .mx = true },
            .scat_k = 0,
            .override_tile = tile,
        };
        const ok_stg_plain: op_contract.Facts(StagedPlainArg) = .init(.{
            .x = common.makeFakeFactsAt(&.{ 340, 1, 256 }, .bfloat16, 30, 16),
            .w = common.makeFakeFactsAt(&.{ 8, 128, 32 }, .uint32, 31, 16),
            .scales = common.makeFakeFactsAt(&.{ 8, 128, 16 }, .uint8, 32, 1),
            .tiles = common.makeFakeFactsAt(&.{max_t * 4}, .uint32, 33, 16),
            .tile_count = common.makeFakeFactsAt(&.{1}, .uint32, 34, 4),
            .rmap = null,
            .ridx = null,
            .y = common.makeFakeFactsAt(&.{ 340, 1, 128 }, .bfloat16, 35, 8),
        });
        _ = try op_contract.validate(&STAGED_PLAIN_CONTRACT, .metal, &ok_stg_plain, stg_plain_check);

        var bad_x = ok_stg_plain;
        bad_x.set(.x, common.makeFakeFactsAt(&.{ 340, 1, 256 }, .bfloat16, 30, 2));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&STAGED_PLAIN_CONTRACT, .metal, &bad_x, stg_plain_check));
        var bad_w = ok_stg_plain;
        bad_w.set(.w, common.makeFakeFactsAt(&.{ 8, 128, 32 }, .uint32, 31, 4));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&STAGED_PLAIN_CONTRACT, .metal, &bad_w, stg_plain_check));
        var bad_t = ok_stg_plain;
        bad_t.set(.tiles, common.makeFakeFactsAt(&.{max_t * 4}, .uint32, 33, 4));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&STAGED_PLAIN_CONTRACT, .metal, &bad_t, stg_plain_check));
        var bad_y = ok_stg_plain;
        bad_y.set(.y, common.makeFakeFactsAt(&.{ 340, 1, 128 }, .bfloat16, 35, 2));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&STAGED_PLAIN_CONTRACT, .metal, &bad_y, stg_plain_check));
    }

    // 4. STAGED_PAIRED_CONTRACT (tiles/w/up_w/x: 16 B, y: 8 B)
    {
        const tile: StagedTile = .{ .bm = 64, .wm = 4, .wn = 1, .gx = 32, .bn = 64, .bk = 64 };
        const stg_paired_check: StagedPairedCheck = .{
            .format = .{ .bits = 4, .group = 16, .mx = true },
            .fused_bank = false,
            .epi_mode = 2,
            .limit_u32 = @bitCast(@as(f32, 7.0)),
            .override_tile = tile,
        };
        const ok_stg_paired: op_contract.Facts(StagedPairedArg) = .init(.{
            .x = common.makeFakeFactsAt(&.{ 340, 1, 256 }, .bfloat16, 40, 16),
            .w = common.makeFakeFactsAt(&.{ 8, 128, 32 }, .uint32, 41, 16),
            .scales = common.makeFakeFactsAt(&.{ 8, 128, 16 }, .uint8, 42, 1),
            .up_w = common.makeFakeFactsAt(&.{ 8, 128, 32 }, .uint32, 43, 16),
            .up_scales = common.makeFakeFactsAt(&.{ 8, 128, 16 }, .uint8, 44, 1),
            .tiles = common.makeFakeFactsAt(&.{max_t * 4}, .uint32, 45, 16),
            .tile_count = common.makeFakeFactsAt(&.{1}, .uint32, 46, 4),
            .rmap = null,
            .sigtab = null,
            .gsc = null,
            .usc = null,
            .rw = common.makeFakeFactsAt(&.{340}, .float32, 47, 4),
            .row_wt = null,
            .y = common.makeFakeFactsAt(&.{ 340, 1, 128 }, .bfloat16, 48, 8),
        });
        _ = try op_contract.validate(&STAGED_PAIRED_CONTRACT, .metal, &ok_stg_paired, stg_paired_check);

        var bad_x = ok_stg_paired;
        bad_x.set(.x, common.makeFakeFactsAt(&.{ 340, 1, 256 }, .bfloat16, 40, 2));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&STAGED_PAIRED_CONTRACT, .metal, &bad_x, stg_paired_check));
        var bad_w = ok_stg_paired;
        bad_w.set(.w, common.makeFakeFactsAt(&.{ 8, 128, 32 }, .uint32, 41, 4));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&STAGED_PAIRED_CONTRACT, .metal, &bad_w, stg_paired_check));
        var bad_uw = ok_stg_paired;
        bad_uw.set(.up_w, common.makeFakeFactsAt(&.{ 8, 128, 32 }, .uint32, 43, 4));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&STAGED_PAIRED_CONTRACT, .metal, &bad_uw, stg_paired_check));
        var bad_t = ok_stg_paired;
        bad_t.set(.tiles, common.makeFakeFactsAt(&.{max_t * 4}, .uint32, 45, 4));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&STAGED_PAIRED_CONTRACT, .metal, &bad_t, stg_paired_check));
        var bad_y = ok_stg_paired;
        bad_y.set(.y, common.makeFakeFactsAt(&.{ 340, 1, 128 }, .bfloat16, 48, 2));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&STAGED_PAIRED_CONTRACT, .metal, &bad_y, stg_paired_check));
    }
}
