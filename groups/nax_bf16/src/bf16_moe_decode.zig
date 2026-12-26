// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Metal 4.0 `op_contract` dispatcher for Package E BF16 MoE Decode GEMV
//! (`src/w8a8/bf16_moe.metal`, modes 1 & 2 -> `Bf16MoeDecodeS1SwigluCore` & `Bf16MoeDecodeS2WsumCore`).
//!
//! Single-owner per-contract tables (`S1_GRAPH_TABLE`, `S2_GRAPH_TABLE`) bind every graph's
//! variant, dtypes, M/K/INTER rules, and grid computation for `validate()`, `encode*()`, and
//! the GPU parity gate. Comptime assertions guarantee every graph in `S1_GRAPH_TABLE` /
//! `S2_GRAPH_TABLE` shares identical buffer-slot ABI indices.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const gen = @import("turbonax_fusion_generated");
const graphs = @import("bf16_moe_decode_graphs.zig");

const op_contract = qs.op_contract;
const Tensor = qs.Tensor;

pub const Route = enum(u8) { metal };

pub const DispatchError = qs.Error || op_contract.Error || error{
    OccupancyFloorFailed,
};

pub const DispatchResult = struct {
    grid: [3]u32,
    tg: [3]u32,
};

pub const S1SwigluSpec = struct {
    x: Tensor, // [M, K] bf16
    w: Tensor, // [E, 2*INTER, K] bf16
    inds: Tensor, // [M, TOPK] or [M*TOPK] u32/i32
    act: Tensor, // [M, TOPK, INTER] or [M*TOPK, INTER] bf16
    num_experts: u32,
    inter: u32,
    topk: u32,
};

pub const S2WsumSpec = struct {
    act: Tensor, // [M, TOPK, INTER] or [M*TOPK, INTER] bf16
    w_dn: Tensor, // [E, K_OUT, INTER] bf16
    inds: Tensor, // [M, TOPK] or [M*TOPK] u32/i32
    scores: Tensor, // [M, TOPK] or [M*TOPK] f32/bf16/f16
    shared: ?Tensor = null, // optional [M, K_OUT] bf16
    gate: ?Tensor = null, // optional [M] or [M, 1] f32/bf16/f16 (independent of scores)
    out: Tensor, // [M, K_OUT] bf16
    num_experts: u32,
    topk: u32,
};

fn bufSlot(comptime root: fusion.tree.Root, comptime name: []const u8) u32 {
    return comptime blk: {
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        for (abi.buffers) |b| {
            if (std.mem.eql(u8, b.name, name)) break :blk b.index;
        }
        @compileError("missing buffer slot: " ++ name);
    };
}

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

const IND_DTYPES = op_contract.DTypeSet.fromSlice(&.{ .uint32, .int32 });
const SCORE_DTYPES = op_contract.DTypeSet.fromSlice(&.{ .float32, .bfloat16, .float16 });

// ── Stage 1 single-owner graph table ──

pub const S1GraphRow = struct {
    id: []const u8,
    ind_dtype: op_contract.DType,
    m_min: u32 = 1,
    m_max: u32 = graphs.MAX_GRID_Y,
    k_min: u32 = 256,
    k_mult: u32 = 256,
    bundle: qs.KernelBundle,
};

pub const S1_GRAPH_TABLE = [_]S1GraphRow{
    .{ .id = "nax_bf16_moe_dec_s1_u32", .ind_dtype = .uint32, .bundle = bundleFor("nax_bf16_moe_dec_s1_u32") },
    .{ .id = "nax_bf16_moe_dec_s1_i32", .ind_dtype = .int32, .bundle = bundleFor("nax_bf16_moe_dec_s1_i32") },
};

const S1_ROOTS = [_]fusion.tree.Root{
    graphs.graph_bf16_moe_dec_s1_u32.single,
    graphs.graph_bf16_moe_dec_s1_i32.single,
};

const S1_SLOTS = struct {
    const x = bufSlot(S1_ROOTS[0], "x");
    const w = bufSlot(S1_ROOTS[0], "w");
    const inds = bufSlot(S1_ROOTS[0], "inds");
    const act = bufSlot(S1_ROOTS[0], "act");
};

comptime {
    @setEvalBranchQuota(50_000);
    if (S1_GRAPH_TABLE.len != S1_ROOTS.len) @compileError("S1_GRAPH_TABLE / S1_ROOTS length mismatch");
    for (S1_ROOTS) |root| {
        if (bufSlot(root, "x") != S1_SLOTS.x or
            bufSlot(root, "w") != S1_SLOTS.w or
            bufSlot(root, "inds") != S1_SLOTS.inds or
            bufSlot(root, "act") != S1_SLOTS.act)
            @compileError("S1 graph ABI slot mismatch");
    }
}

pub fn s1Grid(inter: u32, m: u32, topk: u32) [3]u32 {
    // Matches v1 src/w8a8/bf16_moe.zig:88: (ceil(inter/8), total_pairs, 1)
    return .{ (inter + graphs.S1_BN - 1) / graphs.S1_BN, m * topk, 1 };
}

fn findS1Row(ind_dtype: op_contract.DType) ?usize {
    for (S1_GRAPH_TABLE, 0..) |row, idx| {
        if (row.ind_dtype == ind_dtype) return idx;
    }
    return null;
}

const S1_KERNELS: [S1_GRAPH_TABLE.len][:0]const u8 = blk: {
    var out: [S1_GRAPH_TABLE.len][:0]const u8 = undefined;
    for (S1_GRAPH_TABLE, 0..) |row, i| out[i] = row.bundle.fn_name_z;
    break :blk out;
};

pub const S1Arg = enum(u8) { x, w, inds, act };
const S1Dims = struct { m: u32, k: u32, inter: u32, topk: u32, experts: u32, table_idx: usize };
pub const S1Meta = struct { num_experts: u32, inter: u32, topk: u32 };

pub const S1_CONTRACT: op_contract.OpContract(S1Arg, Route, S1Meta, S1Dims) = .{
    .args = .init(.{
        .x = argSpec(.buffer_ro, true, op_contract.Rank.exact(2), op_contract.DTypeSet.only(.bfloat16)),
        .w = argSpec(.buffer_ro, true, op_contract.Rank.exact(3), op_contract.DTypeSet.only(.bfloat16)),
        .inds = argSpec(.buffer_ro, true, op_contract.Rank.range(1, 2), IND_DTYPES),
        .act = argSpec(.buffer_wo, true, op_contract.Rank.range(2, 3), op_contract.DTypeSet.only(.bfloat16)),
    }),
    .kernels = .init(.{ .metal = &S1_KERNELS }),
    .dims = checkS1,
};

fn checkS1(
    f: *const op_contract.Facts(S1Arg),
    meta: S1Meta,
) op_contract.Error!op_contract.Need(S1Arg, S1Dims) {
    const xf = f.get(.x) orelse return error.InvalidShape;
    const wf = f.get(.w) orelse return error.InvalidShape;
    const indf = f.get(.inds) orelse return error.InvalidShape;
    const af = f.get(.act) orelse return error.InvalidShape;

    const tidx = findS1Row(indf.dtype) orelse return error.InvalidDType;
    const row = S1_GRAPH_TABLE[tidx];

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    if (m < row.m_min or m > row.m_max) return error.InvalidShape;
    if (k < row.k_min or (k % row.k_mult) != 0) return error.InvalidShape;
    if (meta.num_experts == 0 or meta.inter == 0 or meta.topk == 0) return error.InvalidShape;

    const e_w = try op_contract.checkedPosDimU32(wf.shape[0]);
    const n2_w = try op_contract.checkedPosDimU32(wf.shape[1]);
    const k_w = try op_contract.checkedPosDimU32(wf.shape[2]);
    const expected_n2 = try op_contract.checkedMulU64(meta.inter, 2);
    if (e_w != meta.num_experts or @as(u64, n2_w) != expected_n2 or k_w != k) return error.InvalidShape;

    const mk = try op_contract.checkedMulU64(m, meta.topk);
    if (mk == 0 or mk > graphs.MAX_GRID_Y) return error.InvalidShape;
    if (indf.ndim == 1) {
        if (try op_contract.checkedPosDimU32(indf.shape[0]) != mk) return error.InvalidShape;
    } else {
        if (try op_contract.checkedPosDimU32(indf.shape[0]) != m or
            try op_contract.checkedPosDimU32(indf.shape[1]) != meta.topk) return error.InvalidShape;
    }
    if (af.ndim == 2) {
        if (try op_contract.checkedPosDimU32(af.shape[0]) != mk or
            try op_contract.checkedPosDimU32(af.shape[1]) != meta.inter) return error.InvalidShape;
    } else {
        if (try op_contract.checkedPosDimU32(af.shape[0]) != m or
            try op_contract.checkedPosDimU32(af.shape[1]) != meta.topk or
            try op_contract.checkedPosDimU32(af.shape[2]) != meta.inter) return error.InvalidShape;
    }

    if (!op_contract.isByteOffsetAligned(xf, 8) or
        !op_contract.isByteOffsetAligned(wf, 8) or
        !op_contract.isByteOffsetAligned(indf, 4) or
        !op_contract.isByteOffsetAligned(af, 2))
        return error.InvalidShape;

    return .{
        .dims = .{ .m = m, .k = k, .inter = meta.inter, .topk = meta.topk, .experts = meta.num_experts, .table_idx = tidx },
        .elems = .init(.{
            .x = try op_contract.checkedMulU64(m, k),
            .w = try op_contract.checkedMulU64(try op_contract.checkedMulU64(e_w, n2_w), k),
            .inds = mk,
            .act = try op_contract.checkedMulU64(mk, meta.inter),
        }),
    };
}

pub fn encodeBf16MoeS1SwigluWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: S1SwigluSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(S1Arg) = .init(.{
        .x = spec.x.facts(),
        .w = spec.w.facts(),
        .inds = spec.inds.facts(),
        .act = spec.act.facts(),
    });
    const v = try op_contract.validate(&S1_CONTRACT, .metal, &facts, .{
        .num_experts = spec.num_experts,
        .inter = spec.inter,
        .topk = spec.topk,
    });
    const d = v.dims;
    const row = S1_GRAPH_TABLE[d.table_idx];
    if (pso.kernel_id != op_contract.kernelId(row.bundle.fn_name_z)) return error.UnvalidatedDispatch;
    if (pso.simd_width != 32 or pso.max_tg_threads < graphs.S1_TG_THREADS) return error.OccupancyFloorFailed;

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x, S1_SLOTS.x);
    try enc.setTensorReadOnly(spec.w, S1_SLOTS.w);
    try enc.setTensorReadOnly(spec.inds, S1_SLOTS.inds);
    try enc.setTensor(spec.act, S1_SLOTS.act);

    const grid = s1Grid(d.inter, d.m, d.topk);
    const tg = [3]u32{ graphs.S1_TG_THREADS, 1, 1 };
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg };
}

pub fn encodeBf16MoeS1Swiglu(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: S1SwigluSpec,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(S1Arg) = .init(.{
        .x = spec.x.facts(),
        .w = spec.w.facts(),
        .inds = spec.inds.facts(),
        .act = spec.act.facts(),
    });
    const v = try op_contract.validate(&S1_CONTRACT, .metal, &facts, .{
        .num_experts = spec.num_experts,
        .inter = spec.inter,
        .topk = spec.topk,
    });
    const d = v.dims;
    var fc: qs.FnConstants = .{};
    try fc.putInt32(0, @intCast(d.k));
    try fc.putInt32(1, @intCast(d.inter));
    try fc.putInt32(2, @intCast(d.topk));

    const row = S1_GRAPH_TABLE[d.table_idx];
    const target = row.bundle.sourceFor(dev.vt.kind) orelse return error.UnsupportedOperation;
    const pso = try cache.getOrCompileStaticFc(dev, target.lang, target.src, row.bundle.fn_name_z, row.bundle.math_mode, &fc);
    return encodeBf16MoeS1SwigluWithPso(enc, pso, spec);
}

// ── Stage 2 single-owner graph table ──

pub const S2GraphRow = struct {
    id: []const u8,
    ind_dtype: op_contract.DType,
    score_dtype: op_contract.DType,
    gate_dtype: ?op_contract.DType,
    m_min: u32 = 1,
    m_max: u32 = graphs.MAX_GRID_Y,
    inter_min: u32 = 256,
    inter_mult: u32 = 256,
    bundle: qs.KernelBundle,
};

pub const S2_GRAPH_TABLE = [_]S2GraphRow{
    // Plain (6)
    .{ .id = "nax_bf16_moe_dec_s2_plain_u32_f32", .ind_dtype = .uint32, .score_dtype = .float32, .gate_dtype = null, .bundle = bundleFor("nax_bf16_moe_dec_s2_plain_u32_f32") },
    .{ .id = "nax_bf16_moe_dec_s2_plain_u32_bf16", .ind_dtype = .uint32, .score_dtype = .bfloat16, .gate_dtype = null, .bundle = bundleFor("nax_bf16_moe_dec_s2_plain_u32_bf16") },
    .{ .id = "nax_bf16_moe_dec_s2_plain_u32_f16", .ind_dtype = .uint32, .score_dtype = .float16, .gate_dtype = null, .bundle = bundleFor("nax_bf16_moe_dec_s2_plain_u32_f16") },
    .{ .id = "nax_bf16_moe_dec_s2_plain_i32_f32", .ind_dtype = .int32, .score_dtype = .float32, .gate_dtype = null, .bundle = bundleFor("nax_bf16_moe_dec_s2_plain_i32_f32") },
    .{ .id = "nax_bf16_moe_dec_s2_plain_i32_bf16", .ind_dtype = .int32, .score_dtype = .bfloat16, .gate_dtype = null, .bundle = bundleFor("nax_bf16_moe_dec_s2_plain_i32_bf16") },
    .{ .id = "nax_bf16_moe_dec_s2_plain_i32_f16", .ind_dtype = .int32, .score_dtype = .float16, .gate_dtype = null, .bundle = bundleFor("nax_bf16_moe_dec_s2_plain_i32_f16") },
    // Shared (18: u32/i32 x score f32/bf16/f16 x independent gate f32/bf16/f16)
    .{ .id = "nax_bf16_moe_dec_s2_shared_u32_f32_gf32", .ind_dtype = .uint32, .score_dtype = .float32, .gate_dtype = .float32, .bundle = bundleFor("nax_bf16_moe_dec_s2_shared_u32_f32_gf32") },
    .{ .id = "nax_bf16_moe_dec_s2_shared_u32_f32_gbf16", .ind_dtype = .uint32, .score_dtype = .float32, .gate_dtype = .bfloat16, .bundle = bundleFor("nax_bf16_moe_dec_s2_shared_u32_f32_gbf16") },
    .{ .id = "nax_bf16_moe_dec_s2_shared_u32_f32_gf16", .ind_dtype = .uint32, .score_dtype = .float32, .gate_dtype = .float16, .bundle = bundleFor("nax_bf16_moe_dec_s2_shared_u32_f32_gf16") },
    .{ .id = "nax_bf16_moe_dec_s2_shared_u32_bf16_gf32", .ind_dtype = .uint32, .score_dtype = .bfloat16, .gate_dtype = .float32, .bundle = bundleFor("nax_bf16_moe_dec_s2_shared_u32_bf16_gf32") },
    .{ .id = "nax_bf16_moe_dec_s2_shared_u32_bf16_gbf16", .ind_dtype = .uint32, .score_dtype = .bfloat16, .gate_dtype = .bfloat16, .bundle = bundleFor("nax_bf16_moe_dec_s2_shared_u32_bf16_gbf16") },
    .{ .id = "nax_bf16_moe_dec_s2_shared_u32_bf16_gf16", .ind_dtype = .uint32, .score_dtype = .bfloat16, .gate_dtype = .float16, .bundle = bundleFor("nax_bf16_moe_dec_s2_shared_u32_bf16_gf16") },
    .{ .id = "nax_bf16_moe_dec_s2_shared_u32_f16_gf32", .ind_dtype = .uint32, .score_dtype = .float16, .gate_dtype = .float32, .bundle = bundleFor("nax_bf16_moe_dec_s2_shared_u32_f16_gf32") },
    .{ .id = "nax_bf16_moe_dec_s2_shared_u32_f16_gbf16", .ind_dtype = .uint32, .score_dtype = .float16, .gate_dtype = .bfloat16, .bundle = bundleFor("nax_bf16_moe_dec_s2_shared_u32_f16_gbf16") },
    .{ .id = "nax_bf16_moe_dec_s2_shared_u32_f16_gf16", .ind_dtype = .uint32, .score_dtype = .float16, .gate_dtype = .float16, .bundle = bundleFor("nax_bf16_moe_dec_s2_shared_u32_f16_gf16") },
    .{ .id = "nax_bf16_moe_dec_s2_shared_i32_f32_gf32", .ind_dtype = .int32, .score_dtype = .float32, .gate_dtype = .float32, .bundle = bundleFor("nax_bf16_moe_dec_s2_shared_i32_f32_gf32") },
    .{ .id = "nax_bf16_moe_dec_s2_shared_i32_f32_gbf16", .ind_dtype = .int32, .score_dtype = .float32, .gate_dtype = .bfloat16, .bundle = bundleFor("nax_bf16_moe_dec_s2_shared_i32_f32_gbf16") },
    .{ .id = "nax_bf16_moe_dec_s2_shared_i32_f32_gf16", .ind_dtype = .int32, .score_dtype = .float32, .gate_dtype = .float16, .bundle = bundleFor("nax_bf16_moe_dec_s2_shared_i32_f32_gf16") },
    .{ .id = "nax_bf16_moe_dec_s2_shared_i32_bf16_gf32", .ind_dtype = .int32, .score_dtype = .bfloat16, .gate_dtype = .float32, .bundle = bundleFor("nax_bf16_moe_dec_s2_shared_i32_bf16_gf32") },
    .{ .id = "nax_bf16_moe_dec_s2_shared_i32_bf16_gbf16", .ind_dtype = .int32, .score_dtype = .bfloat16, .gate_dtype = .bfloat16, .bundle = bundleFor("nax_bf16_moe_dec_s2_shared_i32_bf16_gbf16") },
    .{ .id = "nax_bf16_moe_dec_s2_shared_i32_bf16_gf16", .ind_dtype = .int32, .score_dtype = .bfloat16, .gate_dtype = .float16, .bundle = bundleFor("nax_bf16_moe_dec_s2_shared_i32_bf16_gf16") },
    .{ .id = "nax_bf16_moe_dec_s2_shared_i32_f16_gf32", .ind_dtype = .int32, .score_dtype = .float16, .gate_dtype = .float32, .bundle = bundleFor("nax_bf16_moe_dec_s2_shared_i32_f16_gf32") },
    .{ .id = "nax_bf16_moe_dec_s2_shared_i32_f16_gbf16", .ind_dtype = .int32, .score_dtype = .float16, .gate_dtype = .bfloat16, .bundle = bundleFor("nax_bf16_moe_dec_s2_shared_i32_f16_gbf16") },
    .{ .id = "nax_bf16_moe_dec_s2_shared_i32_f16_gf16", .ind_dtype = .int32, .score_dtype = .float16, .gate_dtype = .float16, .bundle = bundleFor("nax_bf16_moe_dec_s2_shared_i32_f16_gf16") },
};

const S2_PLAIN_ROOTS = [_]fusion.tree.Root{
    graphs.graph_bf16_moe_dec_s2_plain_u32_f32.single,
    graphs.graph_bf16_moe_dec_s2_plain_u32_bf16.single,
    graphs.graph_bf16_moe_dec_s2_plain_u32_f16.single,
    graphs.graph_bf16_moe_dec_s2_plain_i32_f32.single,
    graphs.graph_bf16_moe_dec_s2_plain_i32_bf16.single,
    graphs.graph_bf16_moe_dec_s2_plain_i32_f16.single,
};

const S2_SHARED_ROOTS = [_]fusion.tree.Root{
    graphs.graph_bf16_moe_dec_s2_shared_u32_f32_gf32.single,
    graphs.graph_bf16_moe_dec_s2_shared_u32_f32_gbf16.single,
    graphs.graph_bf16_moe_dec_s2_shared_u32_f32_gf16.single,
    graphs.graph_bf16_moe_dec_s2_shared_u32_bf16_gf32.single,
    graphs.graph_bf16_moe_dec_s2_shared_u32_bf16_gbf16.single,
    graphs.graph_bf16_moe_dec_s2_shared_u32_bf16_gf16.single,
    graphs.graph_bf16_moe_dec_s2_shared_u32_f16_gf32.single,
    graphs.graph_bf16_moe_dec_s2_shared_u32_f16_gbf16.single,
    graphs.graph_bf16_moe_dec_s2_shared_u32_f16_gf16.single,
    graphs.graph_bf16_moe_dec_s2_shared_i32_f32_gf32.single,
    graphs.graph_bf16_moe_dec_s2_shared_i32_f32_gbf16.single,
    graphs.graph_bf16_moe_dec_s2_shared_i32_f32_gf16.single,
    graphs.graph_bf16_moe_dec_s2_shared_i32_bf16_gf32.single,
    graphs.graph_bf16_moe_dec_s2_shared_i32_bf16_gbf16.single,
    graphs.graph_bf16_moe_dec_s2_shared_i32_bf16_gf16.single,
    graphs.graph_bf16_moe_dec_s2_shared_i32_f16_gf32.single,
    graphs.graph_bf16_moe_dec_s2_shared_i32_f16_gbf16.single,
    graphs.graph_bf16_moe_dec_s2_shared_i32_f16_gf16.single,
};

const S2_PLAIN_SLOTS = struct {
    const act = bufSlot(S2_PLAIN_ROOTS[0], "act");
    const w_dn = bufSlot(S2_PLAIN_ROOTS[0], "w_dn");
    const inds = bufSlot(S2_PLAIN_ROOTS[0], "inds");
    const scores = bufSlot(S2_PLAIN_ROOTS[0], "scores");
    const out = bufSlot(S2_PLAIN_ROOTS[0], "out");
};

const S2_SHARED_SLOTS = struct {
    const act = bufSlot(S2_SHARED_ROOTS[0], "act");
    const w_dn = bufSlot(S2_SHARED_ROOTS[0], "w_dn");
    const inds = bufSlot(S2_SHARED_ROOTS[0], "inds");
    const scores = bufSlot(S2_SHARED_ROOTS[0], "scores");
    const shared = bufSlot(S2_SHARED_ROOTS[0], "shared");
    const gate = bufSlot(S2_SHARED_ROOTS[0], "gate");
    const out = bufSlot(S2_SHARED_ROOTS[0], "out");
};

comptime {
    @setEvalBranchQuota(200_000);
    if (S1_GRAPH_TABLE.len + S2_GRAPH_TABLE.len != graphs.GRAPHS.len) {
        @compileError("bf16_moe_decode graph tables do not cover all registered GRAPHS");
    }
    if (S2_PLAIN_ROOTS.len + S2_SHARED_ROOTS.len != S2_GRAPH_TABLE.len) {
        @compileError("S2_GRAPH_TABLE / S2_*_ROOTS length mismatch");
    }
    for (S2_PLAIN_ROOTS) |root| {
        if (bufSlot(root, "act") != S2_PLAIN_SLOTS.act or
            bufSlot(root, "w_dn") != S2_PLAIN_SLOTS.w_dn or
            bufSlot(root, "inds") != S2_PLAIN_SLOTS.inds or
            bufSlot(root, "scores") != S2_PLAIN_SLOTS.scores or
            bufSlot(root, "out") != S2_PLAIN_SLOTS.out)
            @compileError("S2 plain graph ABI slot mismatch");
    }
    for (S2_SHARED_ROOTS) |root| {
        if (bufSlot(root, "act") != S2_SHARED_SLOTS.act or
            bufSlot(root, "w_dn") != S2_SHARED_SLOTS.w_dn or
            bufSlot(root, "inds") != S2_SHARED_SLOTS.inds or
            bufSlot(root, "scores") != S2_SHARED_SLOTS.scores or
            bufSlot(root, "shared") != S2_SHARED_SLOTS.shared or
            bufSlot(root, "gate") != S2_SHARED_SLOTS.gate or
            bufSlot(root, "out") != S2_SHARED_SLOTS.out)
            @compileError("S2 shared graph ABI slot mismatch");
    }
}

pub fn s2Grid(k_out: u32, m: u32) [3]u32 {
    // Matches v1 src/w8a8/bf16_moe.zig:163: (ceil(k_out/8), m_rows, 1)
    return .{ (k_out + graphs.S2_BN - 1) / graphs.S2_BN, m, 1 };
}

fn findS2Row(ind_dtype: op_contract.DType, score_dtype: op_contract.DType, gate_dtype: ?op_contract.DType) ?usize {
    for (S2_GRAPH_TABLE, 0..) |row, idx| {
        if (row.ind_dtype == ind_dtype and row.score_dtype == score_dtype and row.gate_dtype == gate_dtype) return idx;
    }
    return null;
}

const S2_KERNELS: [S2_GRAPH_TABLE.len][:0]const u8 = blk: {
    var out: [S2_GRAPH_TABLE.len][:0]const u8 = undefined;
    for (S2_GRAPH_TABLE, 0..) |row, i| out[i] = row.bundle.fn_name_z;
    break :blk out;
};

pub const S2Arg = enum(u8) { act, w_dn, inds, scores, shared, gate, out };
const S2Dims = struct { m: u32, k_out: u32, inter: u32, topk: u32, experts: u32, has_shared: bool, table_idx: usize };
pub const S2Meta = struct { num_experts: u32, topk: u32 };

pub const S2_CONTRACT: op_contract.OpContract(S2Arg, Route, S2Meta, S2Dims) = .{
    .args = .init(.{
        .act = argSpec(.buffer_ro, true, op_contract.Rank.range(2, 3), op_contract.DTypeSet.only(.bfloat16)),
        .w_dn = argSpec(.buffer_ro, true, op_contract.Rank.exact(3), op_contract.DTypeSet.only(.bfloat16)),
        .inds = argSpec(.buffer_ro, true, op_contract.Rank.range(1, 2), IND_DTYPES),
        .scores = argSpec(.buffer_ro, true, op_contract.Rank.range(1, 2), SCORE_DTYPES),
        .shared = argSpec(.buffer_ro, false, op_contract.Rank.exact(2), op_contract.DTypeSet.only(.bfloat16)),
        .gate = argSpec(.buffer_ro, false, op_contract.Rank.range(1, 2), SCORE_DTYPES),
        .out = argSpec(.buffer_wo, true, op_contract.Rank.exact(2), op_contract.DTypeSet.only(.bfloat16)),
    }),
    .kernels = .init(.{ .metal = &S2_KERNELS }),
    .dims = checkS2,
};

fn checkS2(
    f: *const op_contract.Facts(S2Arg),
    meta: S2Meta,
) op_contract.Error!op_contract.Need(S2Arg, S2Dims) {
    const af = f.get(.act) orelse return error.InvalidShape;
    const wf = f.get(.w_dn) orelse return error.InvalidShape;
    const indf = f.get(.inds) orelse return error.InvalidShape;
    const scf = f.get(.scores) orelse return error.InvalidShape;
    const of = f.get(.out) orelse return error.InvalidShape;

    const sh_opt = f.get(.shared);
    const gt_opt = f.get(.gate);
    if ((sh_opt == null) != (gt_opt == null)) return error.InvalidShape;

    const gate_dt: ?op_contract.DType = if (gt_opt) |gf| gf.dtype else null;
    const tidx = findS2Row(indf.dtype, scf.dtype, gate_dt) orelse return error.InvalidDType;
    const row = S2_GRAPH_TABLE[tidx];

    const m = try op_contract.checkedPosDimU32(of.shape[0]);
    const k_out = try op_contract.checkedPosDimU32(of.shape[1]);
    if (m < row.m_min or m > row.m_max or meta.num_experts == 0 or meta.topk == 0) return error.InvalidShape;

    const e_w = try op_contract.checkedPosDimU32(wf.shape[0]);
    const ko_w = try op_contract.checkedPosDimU32(wf.shape[1]);
    const inter = try op_contract.checkedPosDimU32(wf.shape[2]);
    if (e_w != meta.num_experts or ko_w != k_out or inter < row.inter_min or (inter % row.inter_mult) != 0) return error.InvalidShape;

    const mk = try op_contract.checkedMulU64(m, meta.topk);
    if (af.ndim == 2) {
        if (try op_contract.checkedPosDimU32(af.shape[0]) != mk or try op_contract.checkedPosDimU32(af.shape[1]) != inter) return error.InvalidShape;
    } else {
        if (try op_contract.checkedPosDimU32(af.shape[0]) != m or try op_contract.checkedPosDimU32(af.shape[1]) != meta.topk or try op_contract.checkedPosDimU32(af.shape[2]) != inter) return error.InvalidShape;
    }
    if (indf.ndim == 1) {
        if (try op_contract.checkedPosDimU32(indf.shape[0]) != mk) return error.InvalidShape;
    } else {
        if (try op_contract.checkedPosDimU32(indf.shape[0]) != m or try op_contract.checkedPosDimU32(indf.shape[1]) != meta.topk) return error.InvalidShape;
    }
    if (scf.ndim == 1) {
        if (try op_contract.checkedPosDimU32(scf.shape[0]) != mk) return error.InvalidShape;
    } else {
        if (try op_contract.checkedPosDimU32(scf.shape[0]) != m or try op_contract.checkedPosDimU32(scf.shape[1]) != meta.topk) return error.InvalidShape;
    }

    if (!op_contract.isByteOffsetAligned(af, 8) or
        !op_contract.isByteOffsetAligned(wf, 8) or
        !op_contract.isByteOffsetAligned(indf, 4) or
        !op_contract.isByteOffsetAligned(scf, scf.dtype.byteSize()) or
        !op_contract.isByteOffsetAligned(of, 2))
        return error.InvalidShape;

    var sh_elems: u64 = 0;
    var gt_elems: u64 = 0;
    if (sh_opt) |shf| {
        const gf = gt_opt.?;
        if (try op_contract.checkedPosDimU32(shf.shape[0]) != m or try op_contract.checkedPosDimU32(shf.shape[1]) != k_out) return error.InvalidShape;
        if (gf.ndim == 1) {
            if (try op_contract.checkedPosDimU32(gf.shape[0]) != m) return error.InvalidShape;
        } else {
            if (try op_contract.checkedPosDimU32(gf.shape[0]) != m or try op_contract.checkedPosDimU32(gf.shape[1]) != 1) return error.InvalidShape;
        }
        if (!op_contract.isByteOffsetAligned(shf, 2) or !op_contract.isByteOffsetAligned(gf, gf.dtype.byteSize())) return error.InvalidShape;
        sh_elems = try op_contract.checkedMulU64(m, k_out);
        gt_elems = m;
    }

    return .{
        .dims = .{ .m = m, .k_out = k_out, .inter = inter, .topk = meta.topk, .experts = meta.num_experts, .has_shared = sh_opt != null, .table_idx = tidx },
        .elems = .init(.{
            .act = try op_contract.checkedMulU64(mk, inter),
            .w_dn = try op_contract.checkedMulU64(try op_contract.checkedMulU64(e_w, k_out), inter),
            .inds = mk,
            .scores = mk,
            .shared = sh_elems,
            .gate = gt_elems,
            .out = try op_contract.checkedMulU64(m, k_out),
        }),
    };
}

pub fn encodeBf16MoeS2WsumWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: S2WsumSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(S2Arg) = .init(.{
        .act = spec.act.facts(),
        .w_dn = spec.w_dn.facts(),
        .inds = spec.inds.facts(),
        .scores = spec.scores.facts(),
        .shared = if (spec.shared) |t| t.facts() else null,
        .gate = if (spec.gate) |t| t.facts() else null,
        .out = spec.out.facts(),
    });
    const v = try op_contract.validate(&S2_CONTRACT, .metal, &facts, .{
        .num_experts = spec.num_experts,
        .topk = spec.topk,
    });
    const d = v.dims;
    const row = S2_GRAPH_TABLE[d.table_idx];
    if (pso.kernel_id != op_contract.kernelId(row.bundle.fn_name_z)) return error.UnvalidatedDispatch;
    if (pso.simd_width != 32 or pso.max_tg_threads < graphs.S2_TG_THREADS) return error.OccupancyFloorFailed;

    try enc.bindPipeline(v.ticket(), pso);
    if (d.has_shared) {
        try enc.setTensorReadOnly(spec.act, S2_SHARED_SLOTS.act);
        try enc.setTensorReadOnly(spec.w_dn, S2_SHARED_SLOTS.w_dn);
        try enc.setTensorReadOnly(spec.inds, S2_SHARED_SLOTS.inds);
        try enc.setTensorReadOnly(spec.scores, S2_SHARED_SLOTS.scores);
        try enc.setTensorReadOnly(spec.shared.?, S2_SHARED_SLOTS.shared);
        try enc.setTensorReadOnly(spec.gate.?, S2_SHARED_SLOTS.gate);
        try enc.setTensor(spec.out, S2_SHARED_SLOTS.out);
    } else {
        try enc.setTensorReadOnly(spec.act, S2_PLAIN_SLOTS.act);
        try enc.setTensorReadOnly(spec.w_dn, S2_PLAIN_SLOTS.w_dn);
        try enc.setTensorReadOnly(spec.inds, S2_PLAIN_SLOTS.inds);
        try enc.setTensorReadOnly(spec.scores, S2_PLAIN_SLOTS.scores);
        try enc.setTensor(spec.out, S2_PLAIN_SLOTS.out);
    }

    const grid = s2Grid(d.k_out, d.m);
    const tg = [3]u32{ graphs.S2_TG_THREADS, 1, 1 };
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg };
}

pub fn encodeBf16MoeS2Wsum(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: S2WsumSpec,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(S2Arg) = .init(.{
        .act = spec.act.facts(),
        .w_dn = spec.w_dn.facts(),
        .inds = spec.inds.facts(),
        .scores = spec.scores.facts(),
        .shared = if (spec.shared) |t| t.facts() else null,
        .gate = if (spec.gate) |t| t.facts() else null,
        .out = spec.out.facts(),
    });
    const v = try op_contract.validate(&S2_CONTRACT, .metal, &facts, .{
        .num_experts = spec.num_experts,
        .topk = spec.topk,
    });
    const d = v.dims;
    var fc: qs.FnConstants = .{};
    try fc.putInt32(3, @intCast(d.k_out));
    try fc.putInt32(4, @intCast(d.inter));
    try fc.putInt32(5, @intCast(d.topk));

    const row = S2_GRAPH_TABLE[d.table_idx];
    const target = row.bundle.sourceFor(dev.vt.kind) orelse return error.UnsupportedOperation;
    const pso = try cache.getOrCompileStaticFc(dev, target.lang, target.src, row.bundle.fn_name_z, row.bundle.math_mode, &fc);
    return encodeBf16MoeS2WsumWithPso(enc, pso, spec);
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

test "bf16_moe_decode: S1 & S2 table-driven contracts, grids, K/INTER%256, mixed gate dtype, and alignment" {
    // S1 valid (including column tail inter=261)
    const f_ok: op_contract.Facts(S1Arg) = .init(.{
        .x = fakeFacts(&.{ 2, 2048 }, .bfloat16, 1, 0),
        .w = fakeFacts(&.{ 8, 522, 2048 }, .bfloat16, 2, 0),
        .inds = fakeFacts(&.{ 2, 4 }, .uint32, 3, 0),
        .act = fakeFacts(&.{ 2, 4, 261 }, .bfloat16, 4, 0),
    });
    _ = try op_contract.validate(&S1_CONTRACT, .metal, &f_ok, .{ .num_experts = 8, .inter = 261, .topk = 4 });
    try std.testing.expectEqual([3]u32{ 33, 8, 1 }, s1Grid(261, 2, 4));

    // S1 refuses K%256 != 0 (v1 requires K%256 == 0)
    const f_k128: op_contract.Facts(S1Arg) = .init(.{
        .x = fakeFacts(&.{ 2, 128 }, .bfloat16, 1, 0),
        .w = fakeFacts(&.{ 8, 512, 128 }, .bfloat16, 2, 0),
        .inds = fakeFacts(&.{ 2, 4 }, .uint32, 3, 0),
        .act = fakeFacts(&.{ 2, 4, 256 }, .bfloat16, 4, 0),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&S1_CONTRACT, .metal, &f_k128, .{ .num_experts = 8, .inter = 256, .topk = 4 }));

    // S1 refuses misaligned x
    const f_bad_align: op_contract.Facts(S1Arg) = .init(.{
        .x = fakeFacts(&.{ 2, 2048 }, .bfloat16, 1, 2),
        .w = fakeFacts(&.{ 8, 1024, 2048 }, .bfloat16, 2, 0),
        .inds = fakeFacts(&.{ 2, 4 }, .uint32, 3, 0),
        .act = fakeFacts(&.{ 2, 4, 512 }, .bfloat16, 4, 0),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&S1_CONTRACT, .metal, &f_bad_align, .{ .num_experts = 8, .inter = 512, .topk = 4 }));

    // S2 valid with mixed scores(f32) + gate(bf16) and column tail k_out=261
    const s2_ok: op_contract.Facts(S2Arg) = .init(.{
        .act = fakeFacts(&.{ 2, 4, 512 }, .bfloat16, 1, 0),
        .w_dn = fakeFacts(&.{ 8, 261, 512 }, .bfloat16, 2, 0),
        .inds = fakeFacts(&.{ 2, 4 }, .int32, 3, 0),
        .scores = fakeFacts(&.{ 2, 4 }, .float32, 4, 0),
        .shared = fakeFacts(&.{ 2, 261 }, .bfloat16, 5, 0),
        .gate = fakeFacts(&.{2}, .bfloat16, 6, 0),
        .out = fakeFacts(&.{ 2, 261 }, .bfloat16, 7, 0),
    });
    _ = try op_contract.validate(&S2_CONTRACT, .metal, &s2_ok, .{ .num_experts = 8, .topk = 4 });
    try std.testing.expectEqual([3]u32{ 33, 2, 1 }, s2Grid(261, 2));

    // S2 refuses INTER%256 != 0 (v1 requires INTER%256 == 0)
    const s2_i128: op_contract.Facts(S2Arg) = .init(.{
        .act = fakeFacts(&.{ 2, 4, 128 }, .bfloat16, 1, 0),
        .w_dn = fakeFacts(&.{ 8, 256, 128 }, .bfloat16, 2, 0),
        .inds = fakeFacts(&.{ 2, 4 }, .uint32, 3, 0),
        .scores = fakeFacts(&.{ 2, 4 }, .float32, 4, 0),
        .shared = null,
        .gate = null,
        .out = fakeFacts(&.{ 2, 256 }, .bfloat16, 7, 0),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&S2_CONTRACT, .metal, &s2_i128, .{ .num_experts = 8, .topk = 4 }));

    // S2 refuses misaligned w_dn
    const s2_bad: op_contract.Facts(S2Arg) = .init(.{
        .act = fakeFacts(&.{ 2, 4, 512 }, .bfloat16, 1, 0),
        .w_dn = fakeFacts(&.{ 8, 2048, 512 }, .bfloat16, 2, 4),
        .inds = fakeFacts(&.{ 2, 4 }, .uint32, 3, 0),
        .scores = fakeFacts(&.{ 2, 4 }, .float32, 4, 0),
        .shared = fakeFacts(&.{ 2, 2048 }, .bfloat16, 5, 0),
        .gate = fakeFacts(&.{2}, .float32, 6, 0),
        .out = fakeFacts(&.{ 2, 2048 }, .bfloat16, 7, 0),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&S2_CONTRACT, .metal, &s2_bad, .{ .num_experts = 8, .topk = 4 }));
}
