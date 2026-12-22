// SPDX-License-Identifier: Apache-2.0
//! CBC-validated typed runtime dispatchers for `LmHeadBlockArgmaxCore` (HINT8 B256F & Q4-G64)
//! and `BlockArgmaxReduceCore` (`pmass [M, SHARDS, 4] f32`).

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");

const op_contract = qs.op_contract;

pub const LmHeadHint8ArgmaxParams = graphs.LmHeadHint8ArgmaxParams;
pub const LmHeadQ4G64ArgmaxParams = graphs.LmHeadQ4G64ArgmaxParams;
pub const BlockArgmaxReduceParams = graphs.BlockArgmaxReduceParams;

pub const DispatchResult = struct {
    grid: [3]u32,
    tg: [3]u32,
    max_tg_threads: u32,
};

pub const DispatchError = qs.Error || op_contract.Error || error{
    OccupancyFloorViolated,
};

pub const Route = enum(u8) { metal };

fn bufSlot(comptime root: fusion.tree.Root, comptime name: []const u8) u32 {
    return comptime blk: {
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        for (abi.buffers) |b| {
            if (std.mem.eql(u8, b.name, name)) break :blk b.index;
        }
        @compileError("missing buffer slot: " ++ name);
    };
}

fn paramsSlot(comptime root: fusion.tree.Root) u32 {
    return comptime fusion.params.deriveRootAbiLayout(root, .metal).params_buffer_index;
}

// ── 1. HINT8 B256F LM-Head Block Argmax (`HINT8_STEP == 6`, BN=16) ──────────

pub const Hint8ArgmaxSpec = struct {
    x_rot: qs.Tensor, // [M, K] bf16
    wq: qs.Tensor, // [N_tot, K] int8
    ws: qs.Tensor, // [K/256, N_tot] f32
    mask: qs.Tensor, // [vocab] uint8 (or >=1 uint8 dummy when has_mask == false)
    out_v: qs.Tensor, // [M, num_tgs] f32
    out_i: qs.Tensor, // [M, num_tgs] int32
    vocab: u32,
    has_mask: bool = false,
    softcap: f32 = 0.0,
};

pub const Hint8Arg = enum(u8) { x_rot, wq, ws, mask, out_v, out_i };
const Hint8Cfg = struct { vocab: u32, has_mask: bool, softcap: f32 };
const XRotDType = enum(u8) { bf16, f16 };
const XROT_DTYPES = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float16 });

const Hint8Dims = struct {
    m_rows: u32,
    k_dim: u32,
    n_tot: u32,
    vocab: u32,
    num_tgs: u32,
    has_mask: u32,
    softcap_bits: u32,
    inv_softcap_bits: u32,
    x_dt: XRotDType,
};

fn validateHint8Dims(facts: *const op_contract.Facts(Hint8Arg), cfg: Hint8Cfg) op_contract.Error!op_contract.Need(Hint8Arg, Hint8Dims) {
    const xf = facts.get(.x_rot) orelse return error.InvalidShape;
    const wf = facts.get(.wq) orelse return error.InvalidShape;
    const sf = facts.get(.ws) orelse return error.InvalidShape;
    const mf = facts.get(.mask) orelse return error.InvalidShape;
    const ovf = facts.get(.out_v) orelse return error.InvalidShape;
    const oif = facts.get(.out_i) orelse return error.InvalidShape;

    const m_rows = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k_dim = try op_contract.checkedPosDimU32(xf.shape[1]);
    if (m_rows > 16 or k_dim < 256 or (k_dim % 256) != 0) return error.InvalidShape;

    const n_tot = try op_contract.checkedPosDimU32(wf.shape[0]);
    if (wf.shape[1] != k_dim) return error.InvalidShape;
    if (cfg.vocab == 0 or cfg.vocab > n_tot) return error.InvalidShape;

    const nb = k_dim / 256;
    if (sf.shape[0] != nb or sf.shape[1] != n_tot) return error.InvalidShape;

    const num_tgs: u32 = (cfg.vocab + 15) / 16;
    if (ovf.shape[0] != m_rows or ovf.shape[1] != num_tgs) return error.InvalidShape;
    if (oif.shape[0] != m_rows or oif.shape[1] != num_tgs) return error.InvalidShape;

    const mask_elems: u64 = if (cfg.has_mask) cfg.vocab else try op_contract.checkedPosDimU32(mf.shape[0]);
    if (cfg.has_mask and mf.shape[0] < cfg.vocab) return error.InvalidShape;

    const softcap_bits: u32 = if (cfg.softcap > 0.0) @bitCast(cfg.softcap) else 0;
    const inv_softcap_bits: u32 = if (cfg.softcap > 0.0) @bitCast(@as(f32, 1.0 / cfg.softcap)) else 0;

    const x_dt: XRotDType = switch (xf.dtype) {
        .bfloat16 => .bf16,
        .float16 => .f16,
        else => return error.InvalidDType,
    };

    return .{
        .dims = .{
            .m_rows = m_rows,
            .k_dim = k_dim,
            .n_tot = n_tot,
            .vocab = cfg.vocab,
            .num_tgs = num_tgs,
            .has_mask = if (cfg.has_mask) 1 else 0,
            .softcap_bits = softcap_bits,
            .inv_softcap_bits = inv_softcap_bits,
            .x_dt = x_dt,
        },
        .elems = .init(.{
            .x_rot = try op_contract.checkedMulU64(m_rows, k_dim),
            .wq = try op_contract.checkedMulU64(n_tot, k_dim),
            .ws = try op_contract.checkedMulU64(nb, n_tot),
            .mask = mask_elems,
            .out_v = try op_contract.checkedMulU64(m_rows, num_tgs),
            .out_i = try op_contract.checkedMulU64(m_rows, num_tgs),
        }),
    };
}

const HINT8_CONTRACT: op_contract.OpContract(Hint8Arg, Route, Hint8Cfg, Hint8Dims) = .{
    .args = .init(.{
        .x_rot = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = XROT_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .wq = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ws = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .mask = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .out_v = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .out_i = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        fusion_gen.nax_int8_lm_head_hint8_block_argmax_metal_fn,
        fusion_gen.nax_int8_lm_head_hint8_block_argmax_bm4_metal_fn,
        fusion_gen.nax_int8_lm_head_hint8_block_argmax_bm8_metal_fn,
        fusion_gen.nax_int8_lm_head_hint8_block_argmax_bm16_metal_fn,
        fusion_gen.nax_int8_lm_head_hint8_block_argmax_gen_metal_fn,
        fusion_gen.nax_int8_lm_head_hint8_block_argmax_f16_metal_fn,
        fusion_gen.nax_int8_lm_head_hint8_block_argmax_f16_bm4_metal_fn,
        fusion_gen.nax_int8_lm_head_hint8_block_argmax_f16_bm8_metal_fn,
        fusion_gen.nax_int8_lm_head_hint8_block_argmax_f16_bm16_metal_fn,
        fusion_gen.nax_int8_lm_head_hint8_block_argmax_f16_gen_metal_fn,
    } }),
    .dims = validateHint8Dims,
};

fn encodeHint8Root(
    comptime root: fusion.tree.Root,
    bundle: qs.KernelBundle,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    v: anytype,
    spec: Hint8ArgmaxSpec,
) DispatchError!DispatchResult {
    const pso = try cache.getOrCompileBundle(dev, bundle);
    if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;

    const p: LmHeadHint8ArgmaxParams = .{
        .m_rows = v.dims.m_rows,
        .vocab = v.dims.vocab,
        .k_dim = v.dims.k_dim,
        .n_tot = v.dims.n_tot,
        .num_tgs = v.dims.num_tgs,
        .has_mask = v.dims.has_mask,
        .softcap_bits = v.dims.softcap_bits,
        .inv_softcap_bits = v.dims.inv_softcap_bits,
    };

    const grid = [3]u32{ v.dims.num_tgs, 1, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x_rot, comptime bufSlot(root, "x_rot"));
    try enc.setTensorReadOnly(spec.wq, comptime bufSlot(root, "wq"));
    try enc.setTensorReadOnly(spec.ws, comptime bufSlot(root, "ws"));
    try enc.setTensorReadOnly(spec.mask, comptime bufSlot(root, "mask"));
    try enc.setTensor(spec.out_v, comptime bufSlot(root, "out_v"));
    try enc.setTensor(spec.out_i, comptime bufSlot(root, "out_i"));
    try enc.setValue(LmHeadHint8ArgmaxParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

pub fn encodeLmHeadHint8BlockArgmax(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Hint8ArgmaxSpec,
) DispatchError!DispatchResult {
    @setEvalBranchQuota(20_000);
    const facts: op_contract.Facts(Hint8Arg) = .init(.{
        .x_rot = spec.x_rot.facts(),
        .wq = spec.wq.facts(),
        .ws = spec.ws.facts(),
        .mask = spec.mask.facts(),
        .out_v = spec.out_v.facts(),
        .out_i = spec.out_i.facts(),
    });
    const v = try op_contract.validate(&HINT8_CONTRACT, .metal, &facts, .{
        .vocab = spec.vocab,
        .has_mask = spec.has_mask,
        .softcap = spec.softcap,
    });
    const is_plain = (v.dims.has_mask == 0 and v.dims.softcap_bits == 0);
    return switch (v.dims.x_dt) {
        .bf16 => if (is_plain and v.dims.m_rows == 1)
            encodeHint8Root(graphs.graph_nax_int8_lm_head_hint8_block_argmax.single, .{
                .fn_name_z = fusion_gen.nax_int8_lm_head_hint8_block_argmax_metal_fn,
                .msl_source = fusion_gen.nax_int8_lm_head_hint8_block_argmax_metal_msl,
                .math_mode = fusion_gen.nax_int8_lm_head_hint8_block_argmax_metal_math_mode,
            }, dev, cache, enc, v, spec)
        else if (is_plain and v.dims.m_rows == 4)
            encodeHint8Root(graphs.graph_nax_int8_lm_head_hint8_block_argmax_bm4.single, .{
                .fn_name_z = fusion_gen.nax_int8_lm_head_hint8_block_argmax_bm4_metal_fn,
                .msl_source = fusion_gen.nax_int8_lm_head_hint8_block_argmax_bm4_metal_msl,
                .math_mode = fusion_gen.nax_int8_lm_head_hint8_block_argmax_bm4_metal_math_mode,
            }, dev, cache, enc, v, spec)
        else if (is_plain and v.dims.m_rows == 8)
            encodeHint8Root(graphs.graph_nax_int8_lm_head_hint8_block_argmax_bm8.single, .{
                .fn_name_z = fusion_gen.nax_int8_lm_head_hint8_block_argmax_bm8_metal_fn,
                .msl_source = fusion_gen.nax_int8_lm_head_hint8_block_argmax_bm8_metal_msl,
                .math_mode = fusion_gen.nax_int8_lm_head_hint8_block_argmax_bm8_metal_math_mode,
            }, dev, cache, enc, v, spec)
        else if (is_plain and v.dims.m_rows == 16)
            encodeHint8Root(graphs.graph_nax_int8_lm_head_hint8_block_argmax_bm16.single, .{
                .fn_name_z = fusion_gen.nax_int8_lm_head_hint8_block_argmax_bm16_metal_fn,
                .msl_source = fusion_gen.nax_int8_lm_head_hint8_block_argmax_bm16_metal_msl,
                .math_mode = fusion_gen.nax_int8_lm_head_hint8_block_argmax_bm16_metal_math_mode,
            }, dev, cache, enc, v, spec)
        else
            encodeHint8Root(graphs.graph_nax_int8_lm_head_hint8_block_argmax_gen.single, .{
                .fn_name_z = fusion_gen.nax_int8_lm_head_hint8_block_argmax_gen_metal_fn,
                .msl_source = fusion_gen.nax_int8_lm_head_hint8_block_argmax_gen_metal_msl,
                .math_mode = fusion_gen.nax_int8_lm_head_hint8_block_argmax_gen_metal_math_mode,
            }, dev, cache, enc, v, spec),
        .f16 => if (is_plain and v.dims.m_rows == 1)
            encodeHint8Root(graphs.graph_nax_int8_lm_head_hint8_block_argmax_f16.single, .{
                .fn_name_z = fusion_gen.nax_int8_lm_head_hint8_block_argmax_f16_metal_fn,
                .msl_source = fusion_gen.nax_int8_lm_head_hint8_block_argmax_f16_metal_msl,
                .math_mode = fusion_gen.nax_int8_lm_head_hint8_block_argmax_f16_metal_math_mode,
            }, dev, cache, enc, v, spec)
        else if (is_plain and v.dims.m_rows == 4)
            encodeHint8Root(graphs.graph_nax_int8_lm_head_hint8_block_argmax_f16_bm4.single, .{
                .fn_name_z = fusion_gen.nax_int8_lm_head_hint8_block_argmax_f16_bm4_metal_fn,
                .msl_source = fusion_gen.nax_int8_lm_head_hint8_block_argmax_f16_bm4_metal_msl,
                .math_mode = fusion_gen.nax_int8_lm_head_hint8_block_argmax_f16_bm4_metal_math_mode,
            }, dev, cache, enc, v, spec)
        else if (is_plain and v.dims.m_rows == 8)
            encodeHint8Root(graphs.graph_nax_int8_lm_head_hint8_block_argmax_f16_bm8.single, .{
                .fn_name_z = fusion_gen.nax_int8_lm_head_hint8_block_argmax_f16_bm8_metal_fn,
                .msl_source = fusion_gen.nax_int8_lm_head_hint8_block_argmax_f16_bm8_metal_msl,
                .math_mode = fusion_gen.nax_int8_lm_head_hint8_block_argmax_f16_bm8_metal_math_mode,
            }, dev, cache, enc, v, spec)
        else if (is_plain and v.dims.m_rows == 16)
            encodeHint8Root(graphs.graph_nax_int8_lm_head_hint8_block_argmax_f16_bm16.single, .{
                .fn_name_z = fusion_gen.nax_int8_lm_head_hint8_block_argmax_f16_bm16_metal_fn,
                .msl_source = fusion_gen.nax_int8_lm_head_hint8_block_argmax_f16_bm16_metal_msl,
                .math_mode = fusion_gen.nax_int8_lm_head_hint8_block_argmax_f16_bm16_metal_math_mode,
            }, dev, cache, enc, v, spec)
        else
            encodeHint8Root(graphs.graph_nax_int8_lm_head_hint8_block_argmax_f16_gen.single, .{
                .fn_name_z = fusion_gen.nax_int8_lm_head_hint8_block_argmax_f16_gen_metal_fn,
                .msl_source = fusion_gen.nax_int8_lm_head_hint8_block_argmax_f16_gen_metal_msl,
                .math_mode = fusion_gen.nax_int8_lm_head_hint8_block_argmax_f16_gen_metal_math_mode,
            }, dev, cache, enc, v, spec),
    };
}

// ── 2. Q4-G64 LM-Head Block Argmax (`HINT8_STEP == 10`, BN=32) ──────────────

pub const Q4G64ArgmaxSpec = struct {
    x_rot: qs.Tensor, // [M, K] bf16
    wq_q4: qs.Tensor, // [N_tot, K/2] uint8
    ws_q4: qs.Tensor, // [N_tot, K/64] float16
    mask: qs.Tensor, // [vocab] uint8 (or >=1 uint8 dummy when has_mask == false)
    out_v: qs.Tensor, // [M, num_tgs] f32
    out_i: qs.Tensor, // [M, num_tgs] int32
    vocab: u32,
    has_mask: bool = false,
    softcap: f32 = 0.0,
};

pub const Q4Arg = enum(u8) { x_rot, wq_q4, ws_q4, mask, out_v, out_i };
const Q4Dims = struct {
    m_rows: u32,
    k_dim: u32,
    vocab: u32,
    num_tgs: u32,
    has_mask: u32,
    softcap_bits: u32,
    inv_softcap_bits: u32,
    x_dt: XRotDType,
};

fn validateQ4Dims(facts: *const op_contract.Facts(Q4Arg), cfg: Hint8Cfg) op_contract.Error!op_contract.Need(Q4Arg, Q4Dims) {
    const xf = facts.get(.x_rot) orelse return error.InvalidShape;
    const wf = facts.get(.wq_q4) orelse return error.InvalidShape;
    const sf = facts.get(.ws_q4) orelse return error.InvalidShape;
    const mf = facts.get(.mask) orelse return error.InvalidShape;
    const ovf = facts.get(.out_v) orelse return error.InvalidShape;
    const oif = facts.get(.out_i) orelse return error.InvalidShape;

    const m_rows = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k_dim = try op_contract.checkedPosDimU32(xf.shape[1]);
    if (m_rows > 16 or k_dim < 256 or (k_dim % 256) != 0) return error.InvalidShape;

    const n_tot = try op_contract.checkedPosDimU32(wf.shape[0]);
    if (wf.shape[1] != k_dim / 2) return error.InvalidShape;
    if (cfg.vocab == 0 or cfg.vocab > n_tot) return error.InvalidShape;

    const ng64 = k_dim / 64;
    if (sf.shape[0] != n_tot or sf.shape[1] != ng64) return error.InvalidShape;

    const num_tgs: u32 = (cfg.vocab + 31) / 32;
    if (ovf.shape[0] != m_rows or ovf.shape[1] != num_tgs) return error.InvalidShape;
    if (oif.shape[0] != m_rows or oif.shape[1] != num_tgs) return error.InvalidShape;

    const mask_elems: u64 = if (cfg.has_mask) cfg.vocab else try op_contract.checkedPosDimU32(mf.shape[0]);
    if (cfg.has_mask and mf.shape[0] < cfg.vocab) return error.InvalidShape;

    const softcap_bits: u32 = if (cfg.softcap > 0.0) @bitCast(cfg.softcap) else 0;
    const inv_softcap_bits: u32 = if (cfg.softcap > 0.0) @bitCast(@as(f32, 1.0 / cfg.softcap)) else 0;

    const x_dt: XRotDType = switch (xf.dtype) {
        .bfloat16 => .bf16,
        .float16 => .f16,
        else => return error.InvalidDType,
    };

    return .{
        .dims = .{
            .m_rows = m_rows,
            .k_dim = k_dim,
            .vocab = cfg.vocab,
            .num_tgs = num_tgs,
            .has_mask = if (cfg.has_mask) 1 else 0,
            .softcap_bits = softcap_bits,
            .inv_softcap_bits = inv_softcap_bits,
            .x_dt = x_dt,
        },
        .elems = .init(.{
            .x_rot = try op_contract.checkedMulU64(m_rows, k_dim),
            .wq_q4 = try op_contract.checkedMulU64(n_tot, k_dim / 2),
            .ws_q4 = try op_contract.checkedMulU64(n_tot, ng64),
            .mask = mask_elems,
            .out_v = try op_contract.checkedMulU64(m_rows, num_tgs),
            .out_i = try op_contract.checkedMulU64(m_rows, num_tgs),
        }),
    };
}

const Q4_CONTRACT: op_contract.OpContract(Q4Arg, Route, Hint8Cfg, Q4Dims) = .{
    .args = .init(.{
        .x_rot = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = XROT_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .wq_q4 = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.uint8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ws_q4 = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .mask = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .out_v = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .out_i = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_metal_fn,
        fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_bm4_metal_fn,
        fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_bm8_metal_fn,
        fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_bm16_metal_fn,
        fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_gen_metal_fn,
        fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_f16_metal_fn,
        fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_f16_bm4_metal_fn,
        fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_f16_bm8_metal_fn,
        fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_f16_bm16_metal_fn,
        fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_f16_gen_metal_fn,
    } }),
    .dims = validateQ4Dims,
};

fn encodeQ4Root(
    comptime root: fusion.tree.Root,
    bundle: qs.KernelBundle,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    v: anytype,
    spec: Q4G64ArgmaxSpec,
) DispatchError!DispatchResult {
    const pso = try cache.getOrCompileBundle(dev, bundle);
    if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;

    const p: LmHeadQ4G64ArgmaxParams = .{
        .m_rows = v.dims.m_rows,
        .vocab = v.dims.vocab,
        .k_dim = v.dims.k_dim,
        .num_tgs = v.dims.num_tgs,
        .has_mask = v.dims.has_mask,
        .softcap_bits = v.dims.softcap_bits,
        .inv_softcap_bits = v.dims.inv_softcap_bits,
    };

    const grid = [3]u32{ v.dims.num_tgs, 1, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x_rot, comptime bufSlot(root, "x_rot"));
    try enc.setTensorReadOnly(spec.wq_q4, comptime bufSlot(root, "wq_q4"));
    try enc.setTensorReadOnly(spec.ws_q4, comptime bufSlot(root, "ws_q4"));
    try enc.setTensorReadOnly(spec.mask, comptime bufSlot(root, "mask"));
    try enc.setTensor(spec.out_v, comptime bufSlot(root, "out_v"));
    try enc.setTensor(spec.out_i, comptime bufSlot(root, "out_i"));
    try enc.setValue(LmHeadQ4G64ArgmaxParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

pub fn encodeLmHeadQ4G64BlockArgmax(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Q4G64ArgmaxSpec,
) DispatchError!DispatchResult {
    @setEvalBranchQuota(20_000);
    const facts: op_contract.Facts(Q4Arg) = .init(.{
        .x_rot = spec.x_rot.facts(),
        .wq_q4 = spec.wq_q4.facts(),
        .ws_q4 = spec.ws_q4.facts(),
        .mask = spec.mask.facts(),
        .out_v = spec.out_v.facts(),
        .out_i = spec.out_i.facts(),
    });
    const v = try op_contract.validate(&Q4_CONTRACT, .metal, &facts, .{
        .vocab = spec.vocab,
        .has_mask = spec.has_mask,
        .softcap = spec.softcap,
    });
    const is_plain = (v.dims.has_mask == 0 and v.dims.softcap_bits == 0);
    return switch (v.dims.x_dt) {
        .bf16 => if (is_plain and v.dims.m_rows == 1)
            encodeQ4Root(graphs.graph_nax_int8_lm_head_q4_g64_block_argmax.single, .{
                .fn_name_z = fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_metal_fn,
                .msl_source = fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_metal_msl,
                .math_mode = fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_metal_math_mode,
            }, dev, cache, enc, v, spec)
        else if (is_plain and v.dims.m_rows == 4)
            encodeQ4Root(graphs.graph_nax_int8_lm_head_q4_g64_block_argmax_bm4.single, .{
                .fn_name_z = fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_bm4_metal_fn,
                .msl_source = fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_bm4_metal_msl,
                .math_mode = fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_bm4_metal_math_mode,
            }, dev, cache, enc, v, spec)
        else if (is_plain and v.dims.m_rows == 8)
            encodeQ4Root(graphs.graph_nax_int8_lm_head_q4_g64_block_argmax_bm8.single, .{
                .fn_name_z = fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_bm8_metal_fn,
                .msl_source = fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_bm8_metal_msl,
                .math_mode = fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_bm8_metal_math_mode,
            }, dev, cache, enc, v, spec)
        else if (is_plain and v.dims.m_rows == 16)
            encodeQ4Root(graphs.graph_nax_int8_lm_head_q4_g64_block_argmax_bm16.single, .{
                .fn_name_z = fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_bm16_metal_fn,
                .msl_source = fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_bm16_metal_msl,
                .math_mode = fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_bm16_metal_math_mode,
            }, dev, cache, enc, v, spec)
        else
            encodeQ4Root(graphs.graph_nax_int8_lm_head_q4_g64_block_argmax_gen.single, .{
                .fn_name_z = fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_gen_metal_fn,
                .msl_source = fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_gen_metal_msl,
                .math_mode = fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_gen_metal_math_mode,
            }, dev, cache, enc, v, spec),
        .f16 => if (is_plain and v.dims.m_rows == 1)
            encodeQ4Root(graphs.graph_nax_int8_lm_head_q4_g64_block_argmax_f16.single, .{
                .fn_name_z = fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_f16_metal_fn,
                .msl_source = fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_f16_metal_msl,
                .math_mode = fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_f16_metal_math_mode,
            }, dev, cache, enc, v, spec)
        else if (is_plain and v.dims.m_rows == 4)
            encodeQ4Root(graphs.graph_nax_int8_lm_head_q4_g64_block_argmax_f16_bm4.single, .{
                .fn_name_z = fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_f16_bm4_metal_fn,
                .msl_source = fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_f16_bm4_metal_msl,
                .math_mode = fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_f16_bm4_metal_math_mode,
            }, dev, cache, enc, v, spec)
        else if (is_plain and v.dims.m_rows == 8)
            encodeQ4Root(graphs.graph_nax_int8_lm_head_q4_g64_block_argmax_f16_bm8.single, .{
                .fn_name_z = fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_f16_bm8_metal_fn,
                .msl_source = fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_f16_bm8_metal_msl,
                .math_mode = fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_f16_bm8_metal_math_mode,
            }, dev, cache, enc, v, spec)
        else if (is_plain and v.dims.m_rows == 16)
            encodeQ4Root(graphs.graph_nax_int8_lm_head_q4_g64_block_argmax_f16_bm16.single, .{
                .fn_name_z = fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_f16_bm16_metal_fn,
                .msl_source = fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_f16_bm16_metal_msl,
                .math_mode = fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_f16_bm16_metal_math_mode,
            }, dev, cache, enc, v, spec)
        else
            encodeQ4Root(graphs.graph_nax_int8_lm_head_q4_g64_block_argmax_f16_gen.single, .{
                .fn_name_z = fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_f16_gen_metal_fn,
                .msl_source = fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_f16_gen_metal_msl,
                .math_mode = fusion_gen.nax_int8_lm_head_q4_g64_block_argmax_f16_gen_metal_math_mode,
            }, dev, cache, enc, v, spec),
    };
}

// ── 3. Stage-2 Block-Argmax Shard Reduction (`HINT8_STEP == 7`) ─────────────

pub const ReducePmassSpec = struct {
    out_v: qs.Tensor, // [M, num_tgs] f32
    out_i: qs.Tensor, // [M, num_tgs] int32
    pmass: qs.Tensor, // [M, shards, 4] f32
    vocab: u32,
};

pub const ReduceArg = enum(u8) { out_v, out_i, pmass };
const ReduceDims = struct { m_rows: u32, num_tgs: u32, shards: u32, vocab: u32 };

fn validateReduceDims(facts: *const op_contract.Facts(ReduceArg), vocab: u32) op_contract.Error!op_contract.Need(ReduceArg, ReduceDims) {
    const ovf = facts.get(.out_v) orelse return error.InvalidShape;
    const oif = facts.get(.out_i) orelse return error.InvalidShape;
    const pf = facts.get(.pmass) orelse return error.InvalidShape;

    const m_rows = try op_contract.checkedPosDimU32(ovf.shape[0]);
    const num_tgs = try op_contract.checkedPosDimU32(ovf.shape[1]);
    if (oif.shape[0] != m_rows or oif.shape[1] != num_tgs) return error.InvalidShape;
    if (vocab == 0) return error.InvalidShape;

    const shards = try op_contract.checkedPosDimU32(pf.shape[1]);
    if (pf.shape[0] != m_rows or pf.shape[2] != 4) return error.InvalidShape;

    const m_sh = try op_contract.checkedMulU64(m_rows, shards);
    return .{
        .dims = .{ .m_rows = m_rows, .num_tgs = num_tgs, .shards = shards, .vocab = vocab },
        .elems = .init(.{
            .out_v = try op_contract.checkedMulU64(m_rows, num_tgs),
            .out_i = try op_contract.checkedMulU64(m_rows, num_tgs),
            .pmass = try op_contract.checkedMulU64(m_sh, 4),
        }),
    };
}

const REDUCE_CONTRACT: op_contract.OpContract(ReduceArg, Route, u32, ReduceDims) = .{
    .args = .init(.{
        .out_v = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .out_i = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .pmass = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_block_argmax_reduce_pmass_metal_fn} }),
    .dims = validateReduceDims,
};

pub fn encodeBlockArgmaxReducePmass(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: ReducePmassSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(ReduceArg) = .init(.{
        .out_v = spec.out_v.facts(),
        .out_i = spec.out_i.facts(),
        .pmass = spec.pmass.facts(),
    });
    const v = try op_contract.validate(&REDUCE_CONTRACT, .metal, &facts, spec.vocab);
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.nax_int8_block_argmax_reduce_pmass_metal_fn,
        .msl_source = fusion_gen.nax_int8_block_argmax_reduce_pmass_metal_msl,
        .math_mode = fusion_gen.nax_int8_block_argmax_reduce_pmass_metal_math_mode,
    });
    if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;

    const root = graphs.graph_nax_int8_block_argmax_reduce_pmass.single;
    const p: BlockArgmaxReduceParams = .{
        .m_rows = v.dims.m_rows,
        .num_tgs = v.dims.num_tgs,
        .shards = v.dims.shards,
        .vocab = v.dims.vocab,
    };

    const grid = [3]u32{ v.dims.shards, v.dims.m_rows, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.out_v, comptime bufSlot(root, "out_v"));
    try enc.setTensorReadOnly(spec.out_i, comptime bufSlot(root, "out_i"));
    try enc.setTensor(spec.pmass, comptime bufSlot(root, "pmass"));
    try enc.setValue(BlockArgmaxReduceParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

test "turbonax-nax-int8 lm_head_argmax: CBC contract rejects invalid K, M > 16, and mask too short" {
    @setEvalBranchQuota(20_000);
    const t = std.testing;
    const bad_k: op_contract.Facts(Hint8Arg) = .init(.{
        .x_rot = .{ .dtype = .bfloat16, .ndim = 2, .shape = .{ 1, 128, 1, 1, 1, 1, 1, 1 }, .strides = .{ 128, 1, 0, 0, 0, 0, 0, 0 }, .buffer_id = 1, .byte_offset = 0 },
        .wq = .{ .dtype = .int8, .ndim = 2, .shape = .{ 64, 128, 1, 1, 1, 1, 1, 1 }, .strides = .{ 128, 1, 0, 0, 0, 0, 0, 0 }, .buffer_id = 2, .byte_offset = 0 },
        .ws = .{ .dtype = .float32, .ndim = 2, .shape = .{ 1, 64, 1, 1, 1, 1, 1, 1 }, .strides = .{ 64, 1, 0, 0, 0, 0, 0, 0 }, .buffer_id = 3, .byte_offset = 0 },
        .mask = .{ .dtype = .uint8, .ndim = 1, .shape = .{ 64, 1, 1, 1, 1, 1, 1, 1 }, .strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 }, .buffer_id = 4, .byte_offset = 0 },
        .out_v = .{ .dtype = .float32, .ndim = 2, .shape = .{ 1, 4, 1, 1, 1, 1, 1, 1 }, .strides = .{ 4, 1, 0, 0, 0, 0, 0, 0 }, .buffer_id = 5, .byte_offset = 0 },
        .out_i = .{ .dtype = .int32, .ndim = 2, .shape = .{ 1, 4, 1, 1, 1, 1, 1, 1 }, .strides = .{ 4, 1, 0, 0, 0, 0, 0, 0 }, .buffer_id = 6, .byte_offset = 0 },
    });
    try t.expectError(error.InvalidShape, op_contract.validate(&HINT8_CONTRACT, .metal, &bad_k, .{ .vocab = 64, .has_mask = false, .softcap = 0.0 }));

    const ok_red: op_contract.Facts(ReduceArg) = .init(.{
        .out_v = .{ .dtype = .float32, .ndim = 2, .shape = .{ 2, 33, 1, 1, 1, 1, 1, 1 }, .strides = .{ 33, 1, 0, 0, 0, 0, 0, 0 }, .buffer_id = 1, .byte_offset = 0 },
        .out_i = .{ .dtype = .int32, .ndim = 2, .shape = .{ 2, 33, 1, 1, 1, 1, 1, 1 }, .strides = .{ 33, 1, 0, 0, 0, 0, 0, 0 }, .buffer_id = 2, .byte_offset = 0 },
        .pmass = .{ .dtype = .float32, .ndim = 3, .shape = .{ 2, 4, 4, 1, 1, 1, 1, 1 }, .strides = .{ 16, 4, 1, 0, 0, 0, 0, 0 }, .buffer_id = 3, .byte_offset = 0 },
    });
    const res = try op_contract.validate(&REDUCE_CONTRACT, .metal, &ok_red, 523);
    try t.expectEqual(@as(u32, 4), res.dims.shards);
}
