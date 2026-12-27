// SPDX-License-Identifier: Apache-2.0
//! CBC-validated typed runtime dispatchers for `MoeDetI32FinalizeCore` (`DET_I32=2` Q31.22
//! deterministic unbounded MoE Stage-2 finalizer: plain & fused shared-expert sigmoid-gate add).

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("generic_graphs.zig");

const op_contract = qs.op_contract;

pub const MoeDetI32FinalizeParams = graphs.MoeDetI32FinalizeParams;
pub const MoeDet5HashBuildParams = graphs.MoeDet5HashBuildParams;
pub const DET5_LOG_CAP: u32 = 262144;
pub const DET5_HT_SIZE: u32 = 524288;
pub const DET5_BLOOM_WORDS: u32 = 4096;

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

// ── 1. Plain `DET_I32=2` Finalizer ──────────────────────────────────────────

pub const PlainFinalizeSpec = struct {
    y_acc: qs.Tensor, // [M, K] int32
    y_hi: qs.Tensor, // [M, K] int32
    y_ovf: qs.Tensor, // [1] uint32
    y_row_ovf: qs.Tensor, // [ceilDiv(M, 32)] uint32
    y_out: qs.Tensor, // [M, K] bf16
};

const PlainArg = enum(u8) { y_acc, y_hi, y_ovf, y_row_ovf, y_out };
const Dims = struct { m_rows: u32, k_out: u32 };

fn validatePlainDims(facts: *const op_contract.Facts(PlainArg), _: void) op_contract.Error!op_contract.Need(PlainArg, Dims) {
    const af = facts.get(.y_acc) orelse return error.InvalidShape;
    const hf = facts.get(.y_hi) orelse return error.InvalidShape;
    const of = facts.get(.y_ovf) orelse return error.InvalidShape;
    const rf = facts.get(.y_row_ovf) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;

    const m_rows = try op_contract.checkedPosDimU32(af.shape[0]);
    const k_out = try op_contract.checkedPosDimU32(af.shape[1]);
    if ((k_out % 8) != 0) return error.InvalidShape;
    if (hf.shape[0] != m_rows or hf.shape[1] != k_out) return error.InvalidShape;
    if (yf.shape[0] != m_rows or yf.shape[1] != k_out) return error.InvalidShape;
    if (of.shape[0] != 1) return error.InvalidShape;
    const row_words: u32 = (m_rows + 31) / 32;
    if (rf.shape[0] < row_words) return error.InvalidShape;
    // `MoeDetI32FinalizeCore` uses `int4` loads on `y_acc`/`y_hi` and `uint4` stores on `y_out`.
    if (!op_contract.isByteOffsetAligned(af, 16) or
        !op_contract.isByteOffsetAligned(hf, 16) or
        !op_contract.isByteOffsetAligned(yf, 16) or
        !op_contract.isByteOffsetAligned(of, 4) or
        !op_contract.isByteOffsetAligned(rf, 4))
    {
        return error.InvalidShape;
    }

    const mk = try op_contract.checkedMulU64(m_rows, k_out);
    return .{
        .dims = .{ .m_rows = m_rows, .k_out = k_out },
        .elems = .init(.{
            .y_acc = mk,
            .y_hi = mk,
            .y_ovf = 1,
            .y_row_ovf = row_words,
            .y_out = mk,
        }),
    };
}

const PLAIN_CONTRACT: op_contract.OpContract(PlainArg, Route, void, Dims) = .{
    .args = .init(.{
        .y_acc = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_hi = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_ovf = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_row_ovf = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .y_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_moe_det_i32_finalize_bf16_metal_fn} }),
    .dims = validatePlainDims,
};

pub fn encodeDetI32FinalizePlain(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: PlainFinalizeSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(PlainArg) = .init(.{
        .y_acc = spec.y_acc.facts(),
        .y_hi = spec.y_hi.facts(),
        .y_ovf = spec.y_ovf.facts(),
        .y_row_ovf = spec.y_row_ovf.facts(),
        .y_out = spec.y_out.facts(),
    });
    const v = try op_contract.validate(&PLAIN_CONTRACT, .metal, &facts, {});
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.nax_int8_moe_det_i32_finalize_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_moe_det_i32_finalize_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_moe_det_i32_finalize_bf16_metal_math_mode,
    });
    if (pso.max_tg_threads < 32) return error.OccupancyFloorViolated;

    const root = graphs.graph_nax_int8_moe_det_i32_finalize_bf16.single;
    const p: MoeDetI32FinalizeParams = .{ .m_rows = v.dims.m_rows, .k_out = v.dims.k_out };
    const n_vec8: u32 = v.dims.k_out / 8;
    const grid = [3]u32{ (n_vec8 + 31) / 32, v.dims.m_rows, 1 };
    const tg = [3]u32{ 32, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.y_acc, comptime bufSlot(root, "y_acc"));
    try enc.setTensorReadOnly(spec.y_hi, comptime bufSlot(root, "y_hi"));
    try enc.setTensorReadOnly(spec.y_ovf, comptime bufSlot(root, "y_ovf"));
    try enc.setTensorReadOnly(spec.y_row_ovf, comptime bufSlot(root, "y_row_ovf"));
    try enc.setTensor(spec.y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(MoeDetI32FinalizeParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

// ── 2. Shared-Expert Sigmoid-Gated `DET_I32=2` Finalizer ────────────────────

pub const SharedFinalizeSpec = struct {
    y_acc: qs.Tensor, // [M, K] int32
    y_hi: qs.Tensor, // [M, K] int32
    y_ovf: qs.Tensor, // [1] uint32
    y_row_ovf: qs.Tensor, // [ceilDiv(M, 32)] uint32
    shared: qs.Tensor, // [M, K] bf16
    gate: qs.Tensor, // [M] bf16
    y_out: qs.Tensor, // [M, K] bf16
};

const SharedArg = enum(u8) { y_acc, y_hi, y_ovf, y_row_ovf, shared, gate, y_out };

fn validateSharedDims(facts: *const op_contract.Facts(SharedArg), _: void) op_contract.Error!op_contract.Need(SharedArg, Dims) {
    const af = facts.get(.y_acc) orelse return error.InvalidShape;
    const hf = facts.get(.y_hi) orelse return error.InvalidShape;
    const of = facts.get(.y_ovf) orelse return error.InvalidShape;
    const rf = facts.get(.y_row_ovf) orelse return error.InvalidShape;
    const sf = facts.get(.shared) orelse return error.InvalidShape;
    const gf = facts.get(.gate) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;

    const m_rows = try op_contract.checkedPosDimU32(af.shape[0]);
    const k_out = try op_contract.checkedPosDimU32(af.shape[1]);
    if ((k_out % 8) != 0) return error.InvalidShape;
    if (hf.shape[0] != m_rows or hf.shape[1] != k_out) return error.InvalidShape;
    if (sf.shape[0] != m_rows or sf.shape[1] != k_out) return error.InvalidShape;
    if (yf.shape[0] != m_rows or yf.shape[1] != k_out) return error.InvalidShape;
    if (gf.shape[0] != m_rows) return error.InvalidShape;
    if (of.shape[0] != 1) return error.InvalidShape;
    const row_words: u32 = (m_rows + 31) / 32;
    if (rf.shape[0] < row_words) return error.InvalidShape;
    // `MoeDetI32FinalizeCore` uses `int4` loads on `y_acc`/`y_hi` and `uint4` loads/stores on `shared`/`y_out`.
    if (!op_contract.isByteOffsetAligned(af, 16) or
        !op_contract.isByteOffsetAligned(hf, 16) or
        !op_contract.isByteOffsetAligned(sf, 16) or
        !op_contract.isByteOffsetAligned(yf, 16) or
        !op_contract.isByteOffsetAligned(of, 4) or
        !op_contract.isByteOffsetAligned(rf, 4) or
        !op_contract.isByteOffsetAligned(gf, 2))
    {
        return error.InvalidShape;
    }

    const mk = try op_contract.checkedMulU64(m_rows, k_out);
    return .{
        .dims = .{ .m_rows = m_rows, .k_out = k_out },
        .elems = .init(.{
            .y_acc = mk,
            .y_hi = mk,
            .y_ovf = 1,
            .y_row_ovf = row_words,
            .shared = mk,
            .gate = m_rows,
            .y_out = mk,
        }),
    };
}

const SHARED_CONTRACT: op_contract.OpContract(SharedArg, Route, void, Dims) = .{
    .args = .init(.{
        .y_acc = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_hi = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_ovf = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_row_ovf = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .shared = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .gate = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_moe_det_i32_finalize_shared_bf16_metal_fn} }),
    .dims = validateSharedDims,
};

pub fn encodeDetI32FinalizeShared(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: SharedFinalizeSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(SharedArg) = .init(.{
        .y_acc = spec.y_acc.facts(),
        .y_hi = spec.y_hi.facts(),
        .y_ovf = spec.y_ovf.facts(),
        .y_row_ovf = spec.y_row_ovf.facts(),
        .shared = spec.shared.facts(),
        .gate = spec.gate.facts(),
        .y_out = spec.y_out.facts(),
    });
    const v = try op_contract.validate(&SHARED_CONTRACT, .metal, &facts, {});
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.nax_int8_moe_det_i32_finalize_shared_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_moe_det_i32_finalize_shared_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_moe_det_i32_finalize_shared_bf16_metal_math_mode,
    });
    if (pso.max_tg_threads < 32) return error.OccupancyFloorViolated;

    const root = graphs.graph_nax_int8_moe_det_i32_finalize_shared_bf16.single;
    const p: MoeDetI32FinalizeParams = .{ .m_rows = v.dims.m_rows, .k_out = v.dims.k_out };
    const n_vec8: u32 = v.dims.k_out / 8;
    const grid = [3]u32{ (n_vec8 + 31) / 32, v.dims.m_rows, 1 };
    const tg = [3]u32{ 32, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.y_acc, comptime bufSlot(root, "y_acc"));
    try enc.setTensorReadOnly(spec.y_hi, comptime bufSlot(root, "y_hi"));
    try enc.setTensorReadOnly(spec.y_ovf, comptime bufSlot(root, "y_ovf"));
    try enc.setTensorReadOnly(spec.y_row_ovf, comptime bufSlot(root, "y_row_ovf"));
    try enc.setTensorReadOnly(spec.shared, comptime bufSlot(root, "shared"));
    try enc.setTensorReadOnly(spec.gate, comptime bufSlot(root, "gate"));
    try enc.setTensor(spec.y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(MoeDetI32FinalizeParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

// ── 3. Served `DET_I32=5` Hash Table Builder (`FUSED_MOE_MODE == 46`) ───────

pub const Det5HashBuildSpec = struct {
    ovf_idx: qs.Tensor, // [>= 262144] uint32
    ovf_val: qs.Tensor, // [>= 262144] int32
    ovf_cnt: qs.Tensor, // [1] uint32
    ht_key: qs.Tensor, // [524288] uint32 (zero-initialized)
    ht_val: qs.Tensor, // [524288] int32 (zero-initialized)
    ovf_bloom: qs.Tensor, // [4096] uint32 (zero-initialized)
    ht_stat: qs.Tensor, // [1] uint32 (zero-initialized)
};

const Det5BuildArg = enum(u8) { ovf_idx, ovf_val, ovf_cnt, ht_key, ht_val, ovf_bloom, ht_stat };
const Det5BuildDims = struct { max_log: u32 };

fn validateDet5BuildDims(facts: *const op_contract.Facts(Det5BuildArg), _: void) op_contract.Error!op_contract.Need(Det5BuildArg, Det5BuildDims) {
    const idxf = facts.get(.ovf_idx) orelse return error.InvalidShape;
    const valf = facts.get(.ovf_val) orelse return error.InvalidShape;
    const cntf = facts.get(.ovf_cnt) orelse return error.InvalidShape;
    const keyf = facts.get(.ht_key) orelse return error.InvalidShape;
    const hvf = facts.get(.ht_val) orelse return error.InvalidShape;
    const blf = facts.get(.ovf_bloom) orelse return error.InvalidShape;
    const stf = facts.get(.ht_stat) orelse return error.InvalidShape;

    if (idxf.shape[0] < DET5_LOG_CAP or valf.shape[0] < DET5_LOG_CAP) return error.InvalidShape;
    if (cntf.shape[0] < 1 or stf.shape[0] < 1) return error.InvalidShape;
    if (keyf.shape[0] != DET5_HT_SIZE or hvf.shape[0] != DET5_HT_SIZE) return error.InvalidShape;
    if (blf.shape[0] != DET5_BLOOM_WORDS) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(idxf, 4) or
        !op_contract.isByteOffsetAligned(valf, 4) or
        !op_contract.isByteOffsetAligned(cntf, 4) or
        !op_contract.isByteOffsetAligned(keyf, 4) or
        !op_contract.isByteOffsetAligned(hvf, 4) or
        !op_contract.isByteOffsetAligned(blf, 4) or
        !op_contract.isByteOffsetAligned(stf, 4))
    {
        return error.InvalidShape;
    }

    return .{
        .dims = .{ .max_log = DET5_LOG_CAP },
        .elems = .init(.{
            .ovf_idx = DET5_LOG_CAP,
            .ovf_val = DET5_LOG_CAP,
            .ovf_cnt = 1,
            .ht_key = DET5_HT_SIZE,
            .ht_val = DET5_HT_SIZE,
            .ovf_bloom = DET5_BLOOM_WORDS,
            .ht_stat = 1,
        }),
    };
}

const DET5_BUILD_CONTRACT: op_contract.OpContract(Det5BuildArg, Route, void, Det5BuildDims) = .{
    .args = .init(.{
        .ovf_idx = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .ovf_val = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .ovf_cnt = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .ht_key = .{ .role = .buffer_rw, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ht_val = .{ .role = .buffer_rw, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ovf_bloom = .{ .role = .buffer_rw, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ht_stat = .{ .role = .buffer_rw, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_moe_det5_hash_build_metal_fn} }),
    .dims = validateDet5BuildDims,
};

pub fn encodeDet5HashBuild(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Det5HashBuildSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(Det5BuildArg) = .init(.{
        .ovf_idx = spec.ovf_idx.facts(),
        .ovf_val = spec.ovf_val.facts(),
        .ovf_cnt = spec.ovf_cnt.facts(),
        .ht_key = spec.ht_key.facts(),
        .ht_val = spec.ht_val.facts(),
        .ovf_bloom = spec.ovf_bloom.facts(),
        .ht_stat = spec.ht_stat.facts(),
    });
    const v = try op_contract.validate(&DET5_BUILD_CONTRACT, .metal, &facts, {});
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.nax_int8_moe_det5_hash_build_metal_fn,
        .msl_source = fusion_gen.nax_int8_moe_det5_hash_build_metal_msl,
        .math_mode = fusion_gen.nax_int8_moe_det5_hash_build_metal_math_mode,
    });
    if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;

    const root = graphs.graph_nax_int8_moe_det5_hash_build.single;
    const p: MoeDet5HashBuildParams = .{ .max_log = v.dims.max_log };
    const grid = [3]u32{ DET5_LOG_CAP / 256, 1, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.ovf_idx, comptime bufSlot(root, "ovf_idx"));
    try enc.setTensorReadOnly(spec.ovf_val, comptime bufSlot(root, "ovf_val"));
    try enc.setTensorReadOnly(spec.ovf_cnt, comptime bufSlot(root, "ovf_cnt"));
    try enc.setTensor(spec.ht_key, comptime bufSlot(root, "ht_key"));
    try enc.setTensor(spec.ovf_bloom, comptime bufSlot(root, "ovf_bloom"));
    try enc.setTensor(spec.ht_stat, comptime bufSlot(root, "ht_stat"));
    try enc.setTensor(spec.ht_val, comptime bufSlot(root, "ht_val"));
    try enc.setValue(MoeDet5HashBuildParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

// ── 4. Served `DET_I32=5` Plain Finalizer ───────────────────────────────────

pub const Det5PlainFinalizeSpec = struct {
    y_acc: qs.Tensor, // [M, K] int32
    ht_key: qs.Tensor, // [524288] uint32
    ht_val: qs.Tensor, // [524288] int32
    ovf_bloom: qs.Tensor, // [4096] uint32
    ht_stat: qs.Tensor, // [1] uint32
    y_out: qs.Tensor, // [M, K] bf16
};

const Det5PlainArg = enum(u8) { y_acc, ht_key, ht_val, ovf_bloom, ht_stat, y_out };

fn validateDet5PlainDims(facts: *const op_contract.Facts(Det5PlainArg), _: void) op_contract.Error!op_contract.Need(Det5PlainArg, Dims) {
    const af = facts.get(.y_acc) orelse return error.InvalidShape;
    const kf = facts.get(.ht_key) orelse return error.InvalidShape;
    const vf = facts.get(.ht_val) orelse return error.InvalidShape;
    const bf = facts.get(.ovf_bloom) orelse return error.InvalidShape;
    const sf = facts.get(.ht_stat) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;

    const m_rows = try op_contract.checkedPosDimU32(af.shape[0]);
    const k_out = try op_contract.checkedPosDimU32(af.shape[1]);
    if ((k_out % 8) != 0) return error.InvalidShape;
    if (yf.shape[0] != m_rows or yf.shape[1] != k_out) return error.InvalidShape;
    if (kf.shape[0] != DET5_HT_SIZE or vf.shape[0] != DET5_HT_SIZE) return error.InvalidShape;
    if (bf.shape[0] != DET5_BLOOM_WORDS or sf.shape[0] < 1) return error.InvalidShape;
    // `MoeDet5AccLoader` uses `int4` loads on `y_acc` and `MoeDetI32PlainBf16Store` uses `uint4` stores on `y_out`.
    if (!op_contract.isByteOffsetAligned(af, 16) or
        !op_contract.isByteOffsetAligned(yf, 16) or
        !op_contract.isByteOffsetAligned(kf, 4) or
        !op_contract.isByteOffsetAligned(vf, 4) or
        !op_contract.isByteOffsetAligned(bf, 4) or
        !op_contract.isByteOffsetAligned(sf, 4))
    {
        return error.InvalidShape;
    }

    const mk = try op_contract.checkedMulU64(m_rows, k_out);
    return .{
        .dims = .{ .m_rows = m_rows, .k_out = k_out },
        .elems = .init(.{
            .y_acc = mk,
            .ht_key = DET5_HT_SIZE,
            .ht_val = DET5_HT_SIZE,
            .ovf_bloom = DET5_BLOOM_WORDS,
            .ht_stat = 1,
            .y_out = mk,
        }),
    };
}

const DET5_PLAIN_CONTRACT: op_contract.OpContract(Det5PlainArg, Route, void, Dims) = .{
    .args = .init(.{
        .y_acc = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ht_key = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ht_val = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ovf_bloom = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ht_stat = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .y_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_moe_det5_finalize_bf16_metal_fn} }),
    .dims = validateDet5PlainDims,
};

pub fn encodeDet5FinalizePlain(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Det5PlainFinalizeSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(Det5PlainArg) = .init(.{
        .y_acc = spec.y_acc.facts(),
        .ht_key = spec.ht_key.facts(),
        .ht_val = spec.ht_val.facts(),
        .ovf_bloom = spec.ovf_bloom.facts(),
        .ht_stat = spec.ht_stat.facts(),
        .y_out = spec.y_out.facts(),
    });
    const v = try op_contract.validate(&DET5_PLAIN_CONTRACT, .metal, &facts, {});
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.nax_int8_moe_det5_finalize_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_moe_det5_finalize_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_moe_det5_finalize_bf16_metal_math_mode,
    });
    if (pso.max_tg_threads < 32) return error.OccupancyFloorViolated;

    const root = graphs.graph_nax_int8_moe_det5_finalize_bf16.single;
    const p: MoeDetI32FinalizeParams = .{ .m_rows = v.dims.m_rows, .k_out = v.dims.k_out };
    const n_vec8: u32 = v.dims.k_out / 8;
    const grid = [3]u32{ (n_vec8 + 31) / 32, v.dims.m_rows, 1 };
    const tg = [3]u32{ 32, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.y_acc, comptime bufSlot(root, "y_acc"));
    try enc.setTensorReadOnly(spec.ht_key, comptime bufSlot(root, "ht_key"));
    try enc.setTensorReadOnly(spec.ht_val, comptime bufSlot(root, "ht_val"));
    try enc.setTensorReadOnly(spec.ovf_bloom, comptime bufSlot(root, "ovf_bloom"));
    try enc.setTensorReadOnly(spec.ht_stat, comptime bufSlot(root, "ht_stat"));
    try enc.setTensor(spec.y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(MoeDetI32FinalizeParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

// ── 5. Served `DET_I32=5` Shared-Expert Sigmoid-Gated Finalizer ─────────────

pub const Det5SharedFinalizeSpec = struct {
    y_acc: qs.Tensor, // [M, K] int32
    ht_key: qs.Tensor, // [524288] uint32
    ht_val: qs.Tensor, // [524288] int32
    ovf_bloom: qs.Tensor, // [4096] uint32
    ht_stat: qs.Tensor, // [1] uint32
    shared: qs.Tensor, // [M, K] bf16
    gate: qs.Tensor, // [M] bf16
    y_out: qs.Tensor, // [M, K] bf16
};

const Det5SharedArg = enum(u8) { y_acc, ht_key, ht_val, ovf_bloom, ht_stat, shared, gate, y_out };

fn validateDet5SharedDims(facts: *const op_contract.Facts(Det5SharedArg), _: void) op_contract.Error!op_contract.Need(Det5SharedArg, Dims) {
    const af = facts.get(.y_acc) orelse return error.InvalidShape;
    const kf = facts.get(.ht_key) orelse return error.InvalidShape;
    const vf = facts.get(.ht_val) orelse return error.InvalidShape;
    const bf = facts.get(.ovf_bloom) orelse return error.InvalidShape;
    const stf = facts.get(.ht_stat) orelse return error.InvalidShape;
    const shf = facts.get(.shared) orelse return error.InvalidShape;
    const gf = facts.get(.gate) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;

    const m_rows = try op_contract.checkedPosDimU32(af.shape[0]);
    const k_out = try op_contract.checkedPosDimU32(af.shape[1]);
    if ((k_out % 8) != 0) return error.InvalidShape;
    if (shf.shape[0] != m_rows or shf.shape[1] != k_out) return error.InvalidShape;
    if (yf.shape[0] != m_rows or yf.shape[1] != k_out) return error.InvalidShape;
    if (gf.shape[0] != m_rows) return error.InvalidShape;
    if (kf.shape[0] != DET5_HT_SIZE or vf.shape[0] != DET5_HT_SIZE) return error.InvalidShape;
    if (bf.shape[0] != DET5_BLOOM_WORDS or stf.shape[0] < 1) return error.InvalidShape;
    // `MoeDet5AccLoader` + `MoeDetI32SharedGateBf16Store` use `int4`/`uint4` loads/stores on `y_acc`, `shared`, `y_out`.
    if (!op_contract.isByteOffsetAligned(af, 16) or
        !op_contract.isByteOffsetAligned(shf, 16) or
        !op_contract.isByteOffsetAligned(yf, 16) or
        !op_contract.isByteOffsetAligned(kf, 4) or
        !op_contract.isByteOffsetAligned(vf, 4) or
        !op_contract.isByteOffsetAligned(bf, 4) or
        !op_contract.isByteOffsetAligned(stf, 4) or
        !op_contract.isByteOffsetAligned(gf, 2))
    {
        return error.InvalidShape;
    }

    const mk = try op_contract.checkedMulU64(m_rows, k_out);
    return .{
        .dims = .{ .m_rows = m_rows, .k_out = k_out },
        .elems = .init(.{
            .y_acc = mk,
            .ht_key = DET5_HT_SIZE,
            .ht_val = DET5_HT_SIZE,
            .ovf_bloom = DET5_BLOOM_WORDS,
            .ht_stat = 1,
            .shared = mk,
            .gate = m_rows,
            .y_out = mk,
        }),
    };
}

const DET5_SHARED_CONTRACT: op_contract.OpContract(Det5SharedArg, Route, void, Dims) = .{
    .args = .init(.{
        .y_acc = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ht_key = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ht_val = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ovf_bloom = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ht_stat = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .shared = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .gate = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_moe_det5_finalize_shared_bf16_metal_fn} }),
    .dims = validateDet5SharedDims,
};

pub fn encodeDet5FinalizeShared(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Det5SharedFinalizeSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(Det5SharedArg) = .init(.{
        .y_acc = spec.y_acc.facts(),
        .ht_key = spec.ht_key.facts(),
        .ht_val = spec.ht_val.facts(),
        .ovf_bloom = spec.ovf_bloom.facts(),
        .ht_stat = spec.ht_stat.facts(),
        .shared = spec.shared.facts(),
        .gate = spec.gate.facts(),
        .y_out = spec.y_out.facts(),
    });
    const v = try op_contract.validate(&DET5_SHARED_CONTRACT, .metal, &facts, {});
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.nax_int8_moe_det5_finalize_shared_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_moe_det5_finalize_shared_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_moe_det5_finalize_shared_bf16_metal_math_mode,
    });
    if (pso.max_tg_threads < 32) return error.OccupancyFloorViolated;

    const root = graphs.graph_nax_int8_moe_det5_finalize_shared_bf16.single;
    const p: MoeDetI32FinalizeParams = .{ .m_rows = v.dims.m_rows, .k_out = v.dims.k_out };
    const n_vec8: u32 = v.dims.k_out / 8;
    const grid = [3]u32{ (n_vec8 + 31) / 32, v.dims.m_rows, 1 };
    const tg = [3]u32{ 32, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.y_acc, comptime bufSlot(root, "y_acc"));
    try enc.setTensorReadOnly(spec.ht_key, comptime bufSlot(root, "ht_key"));
    try enc.setTensorReadOnly(spec.ht_val, comptime bufSlot(root, "ht_val"));
    try enc.setTensorReadOnly(spec.ovf_bloom, comptime bufSlot(root, "ovf_bloom"));
    try enc.setTensorReadOnly(spec.ht_stat, comptime bufSlot(root, "ht_stat"));
    try enc.setTensorReadOnly(spec.shared, comptime bufSlot(root, "shared"));
    try enc.setTensorReadOnly(spec.gate, comptime bufSlot(root, "gate"));
    try enc.setTensor(spec.y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(MoeDetI32FinalizeParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

comptime {
    op_contract.assertValidDecl(&PLAIN_CONTRACT);
    op_contract.assertValidDecl(&SHARED_CONTRACT);
    op_contract.assertValidDecl(&DET5_BUILD_CONTRACT);
    op_contract.assertValidDecl(&DET5_PLAIN_CONTRACT);
    op_contract.assertValidDecl(&DET5_SHARED_CONTRACT);
}

test "turbonax-nax-int8 moe_det_i32_dispatch: parameter size and 16B vector alignment refusals" {
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(MoeDetI32FinalizeParams));
    try std.testing.expectEqual(@as(usize, 4), @sizeOf(MoeDet5HashBuildParams));

    const mk2d = struct {
        fn f(dt: op_contract.DType, r: i32, c: i32, id: usize, off: u64) op_contract.ArgFacts {
            return .{ .dtype = dt, .ndim = 2, .shape = .{ r, c, 0, 0, 0, 0, 0, 0 }, .strides = .{ c, 1, 0, 0, 0, 0, 0, 0 }, .buffer_id = id, .byte_offset = off };
        }
    }.f;
    const mk1d = struct {
        fn f(dt: op_contract.DType, n: i32, id: usize, off: u64) op_contract.ArgFacts {
            return .{ .dtype = dt, .ndim = 1, .shape = .{ n, 0, 0, 0, 0, 0, 0, 0 }, .strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 }, .buffer_id = id, .byte_offset = off };
        }
    }.f;

    // Plain DET_I32=2: 16B-aligned accepted; 4B/8B-aligned y_acc/y_hi/y_out refused.
    const plain_ok: op_contract.Facts(PlainArg) = .init(.{
        .y_acc = mk2d(.int32, 4, 16, 1, 16),
        .y_hi = mk2d(.int32, 4, 16, 2, 32),
        .y_ovf = mk1d(.uint32, 1, 3, 4),
        .y_row_ovf = mk1d(.uint32, 1, 4, 4),
        .y_out = mk2d(.bfloat16, 4, 16, 5, 16),
    });
    _ = try op_contract.validate(&PLAIN_CONTRACT, .metal, &plain_ok, {});
    for ([_]PlainArg{ .y_acc, .y_hi, .y_out }) |arg| {
        var bad = plain_ok;
        var af = plain_ok.get(arg).?;
        af.byte_offset = 8;
        bad.set(arg, af);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&PLAIN_CONTRACT, .metal, &bad, {}));
    }

    // Shared DET_I32=2: 16B-aligned accepted; 8B-aligned shared/y_out refused.
    const shared_ok: op_contract.Facts(SharedArg) = .init(.{
        .y_acc = mk2d(.int32, 4, 16, 1, 0),
        .y_hi = mk2d(.int32, 4, 16, 2, 0),
        .y_ovf = mk1d(.uint32, 1, 3, 0),
        .y_row_ovf = mk1d(.uint32, 1, 4, 0),
        .shared = mk2d(.bfloat16, 4, 16, 5, 16),
        .gate = mk1d(.bfloat16, 4, 6, 2),
        .y_out = mk2d(.bfloat16, 4, 16, 7, 16),
    });
    _ = try op_contract.validate(&SHARED_CONTRACT, .metal, &shared_ok, {});
    for ([_]SharedArg{ .y_acc, .y_hi, .shared, .y_out }) |arg| {
        var bad = shared_ok;
        var af = shared_ok.get(arg).?;
        af.byte_offset = 8;
        bad.set(arg, af);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&SHARED_CONTRACT, .metal, &bad, {}));
    }

    // DET5 plain & shared: 16B-aligned accepted; 4B/8B-aligned y_acc/shared/y_out refused.
    const d5_plain_ok: op_contract.Facts(Det5PlainArg) = .init(.{
        .y_acc = mk2d(.int32, 4, 16, 1, 16),
        .ht_key = mk1d(.uint32, DET5_HT_SIZE, 2, 0),
        .ht_val = mk1d(.int32, DET5_HT_SIZE, 3, 0),
        .ovf_bloom = mk1d(.uint32, DET5_BLOOM_WORDS, 4, 0),
        .ht_stat = mk1d(.uint32, 1, 5, 0),
        .y_out = mk2d(.bfloat16, 4, 16, 6, 16),
    });
    _ = try op_contract.validate(&DET5_PLAIN_CONTRACT, .metal, &d5_plain_ok, {});
    for ([_]Det5PlainArg{ .y_acc, .y_out }) |arg| {
        var bad = d5_plain_ok;
        var af = d5_plain_ok.get(arg).?;
        af.byte_offset = 4;
        bad.set(arg, af);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&DET5_PLAIN_CONTRACT, .metal, &bad, {}));
    }

    const d5_shared_ok: op_contract.Facts(Det5SharedArg) = .init(.{
        .y_acc = mk2d(.int32, 4, 16, 1, 16),
        .ht_key = mk1d(.uint32, DET5_HT_SIZE, 2, 0),
        .ht_val = mk1d(.int32, DET5_HT_SIZE, 3, 0),
        .ovf_bloom = mk1d(.uint32, DET5_BLOOM_WORDS, 4, 0),
        .ht_stat = mk1d(.uint32, 1, 5, 0),
        .shared = mk2d(.bfloat16, 4, 16, 6, 16),
        .gate = mk1d(.bfloat16, 4, 7, 2),
        .y_out = mk2d(.bfloat16, 4, 16, 8, 16),
    });
    _ = try op_contract.validate(&DET5_SHARED_CONTRACT, .metal, &d5_shared_ok, {});
    for ([_]Det5SharedArg{ .y_acc, .shared, .y_out }) |arg| {
        var bad = d5_shared_ok;
        var af = d5_shared_ok.get(arg).?;
        af.byte_offset = 8;
        bad.set(arg, af);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&DET5_SHARED_CONTRACT, .metal, &bad, {}));
    }
}
