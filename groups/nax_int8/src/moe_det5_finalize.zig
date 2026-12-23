// SPDX-License-Identifier: Apache-2.0
//! Fail-closed `OpContract` and Metal 4.0 encoders for HINT8 MoE Stage-2 DET5 overflow table
//! build (`L154` `hint8_moe_det5_build_table`) and deterministic Q31.22 finalize
//! (`L158` `hint8_moe_det_i32_fin_det5_shared`, `L316` `hint8_moe_det_i32_fin_det5`).
//!
//! ## Ordering & unwritten-slot contracts
//! - **Stage-2 scatter -> `encodeMoeDet5BuildTable` (`L154`) -> `encodeMoeDetI32FinDet5*` (`L158`/`L316`):**
//!   Callers MUST issue `enc.memoryBarrierBuffers()` after zero-initializing the 4 table outputs
//!   (`ht_key`, `ht_val`, `ovf_bloom`, `ht_stat` to all zeros) and after Stage-2 scatter populates
//!   (`ovf_idx`, `ovf_val`, `ovf_cnt`), before invoking `encodeMoeDet5BuildTable`.
//!   Callers MUST issue another `enc.memoryBarrierBuffers()` after `encodeMoeDet5BuildTable`
//!   before invoking `encodeMoeDetI32FinDet5SharedBf16` or `encodeMoeDetI32FinDet5F32`.
//! - **Unwritten slots in `L154` (`build_table`):** Only hash slots claimed by entries `0..cnt`
//!   (for `0 < cnt <= 262144`), their bloom bits, and `ht_stat[0]` are written; all other slots
//!   in `ht_key`, `ht_val`, and `ovf_bloom` remain zero-initialized (never touched). When `cnt == 0`,
//!   all four outputs remain untouched (zero). When `cnt > 262144` or a probe chain exceeds 128
//!   slots, bit 1 (`2u`) is ORed into `ht_stat[0]`, signaling finalize to emit canonical qNaN
//!   (`0x7fc00000` / `0x7fc0`).
//! - **Full writes in `L158`/`L316` (`finalize`):** Every element in `y[0..m_rows, 0..2048)` is
//!   written exactly once. `y_acc`, `shared`, and `y` require 16-byte `byte_offset` alignment for
//!   `int4` / `uint4` / `float4` vector loads and stores (enforced inside `OpContract` dims
//!   validators via `op_contract.isByteOffsetAligned`).
//! - **Zero-param ABI on `L154`:** `nax_int8_moe_det5_build_table` has zero scalar parameters
//!   (7 buffer bindings only, pinned at comptime via `!abi.hasParamsBinding()`).

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const dispatch = @import("dispatch.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const TG_THREADS: u32 = 256;
pub const DET5_HT_SIZE: u32 = graphs.DET5_HT_SIZE;
pub const DET5_MAX_OVF: u32 = graphs.DET5_MAX_OVF;
pub const DET5_BLOOM_WORDS: u32 = graphs.DET5_BLOOM_WORDS;
pub const DET5_MAX_PROBE: u32 = graphs.DET5_MAX_PROBE;
pub const DET5_HASH_MUL: u32 = graphs.DET5_HASH_MUL;
pub const DET5_K_OUT: u32 = graphs.DET5_K_OUT;
pub const DET5_VEC_W: u32 = graphs.DET5_VEC_W;
pub const DET5_MAX_M: u32 = graphs.DET5_MAX_M;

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

fn graphNameFromBundle(bundle: qs.KernelBundle) []const u8 {
    const fn_name: []const u8 = bundle.fn_name_z;
    const prefix = "qs_fus__";
    return if (std.mem.startsWith(u8, fn_name, prefix)) fn_name[prefix.len..] else fn_name;
}

// ============================================================================
// 1. L154: `hint8_moe_det5_build_table` (`FUSED_MOE_MODE == 46`, zero params)
// ============================================================================

pub const Det5BuildTableArg = enum(u8) {
    ovf_idx,
    ovf_val,
    ovf_cnt,
    ht_key,
    ht_val,
    ovf_bloom,
    ht_stat,
};

pub const Det5BuildTableDims = struct {
    max_ovf: u32,
};

const BUILD_TABLE_ROOT = graphs.graph_nax_int8_moe_det5_build_table.single;

comptime {
    const abi = fusion.params.deriveRootAbiLayout(BUILD_TABLE_ROOT, .metal);
    std.debug.assert(!abi.hasParamsBinding() and abi.buffers.len == 7);
    std.debug.assert(abi.buffers[2].addr_space == .constant);
}

fn validateDet5BuildTableDims(
    facts: *const op_contract.Facts(Det5BuildTableArg),
    _: void,
) op_contract.Error!op_contract.Need(Det5BuildTableArg, Det5BuildTableDims) {
    const oi = facts.get(.ovf_idx) orelse return error.InvalidShape;
    const ov = facts.get(.ovf_val) orelse return error.InvalidShape;
    const oc = facts.get(.ovf_cnt) orelse return error.InvalidShape;
    const hk = facts.get(.ht_key) orelse return error.InvalidShape;
    const hv = facts.get(.ht_val) orelse return error.InvalidShape;
    const bl = facts.get(.ovf_bloom) orelse return error.InvalidShape;
    const hs = facts.get(.ht_stat) orelse return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(oi.shape[0]) != DET5_MAX_OVF) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(ov.shape[0]) != DET5_MAX_OVF) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(oc.shape[0]) != 1) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(hk.shape[0]) != DET5_HT_SIZE) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(hv.shape[0]) != DET5_HT_SIZE) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(bl.shape[0]) != DET5_BLOOM_WORDS) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(hs.shape[0]) != 1) return error.InvalidShape;

    return .{
        .dims = .{ .max_ovf = DET5_MAX_OVF },
        .elems = .init(.{
            .ovf_idx = DET5_MAX_OVF,
            .ovf_val = DET5_MAX_OVF,
            .ovf_cnt = 1,
            .ht_key = DET5_HT_SIZE,
            .ht_val = DET5_HT_SIZE,
            .ovf_bloom = DET5_BLOOM_WORDS,
            .ht_stat = 1,
        }),
    };
}

/// Fail-closed contract for `L154` (`hint8_moe_det5_build_table`).
/// Callers must zero-initialize `ht_key`, `ht_val`, `ovf_bloom`, and `ht_stat` and place a
/// buffer memory barrier before and after dispatch.
pub const DET5_BUILD_TABLE_CONTRACT: op_contract.OpContract(Det5BuildTableArg, dispatch.Route, void, Det5BuildTableDims) = .{
    .args = .init(.{
        .ovf_idx = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ovf_val = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ovf_cnt = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ht_key = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ht_val = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ovf_bloom = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ht_stat = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_moe_det5_build_table_metal_fn} }),
    .dims = validateDet5BuildTableDims,
};

pub const DET5_BUILD_TABLE_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_det5_build_table_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_det5_build_table_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_det5_build_table_metal_math_mode,
};

pub const Det5BuildTableSpec = struct {
    ovf_idx: qs.Tensor,
    ovf_val: qs.Tensor,
    ovf_cnt: qs.Tensor,
    ht_key: qs.Tensor,
    ht_val: qs.Tensor,
    ovf_bloom: qs.Tensor,
    ht_stat: qs.Tensor,
};

/// Encodes `L154` (`nax_int8_moe_det5_build_table`, grid `(1024, 1, 1)`, TG `(256, 1, 1)`).
/// Outputs `ht_key`, `ht_val`, `ovf_bloom`, `ht_stat` MUST be zero-initialized before launch;
/// issue `enc.memoryBarrierBuffers()` before reading the built table in `encodeMoeDetI32FinDet5*`.
pub fn encodeMoeDet5BuildTable(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Det5BuildTableSpec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const facts: op_contract.Facts(Det5BuildTableArg) = .init(.{
        .ovf_idx = spec.ovf_idx.facts(),
        .ovf_val = spec.ovf_val.facts(),
        .ovf_cnt = spec.ovf_cnt.facts(),
        .ht_key = spec.ht_key.facts(),
        .ht_val = spec.ht_val.facts(),
        .ovf_bloom = spec.ovf_bloom.facts(),
        .ht_stat = spec.ht_stat.facts(),
    });
    const v = try op_contract.validate(&DET5_BUILD_TABLE_CONTRACT, .metal, &facts, {});

    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, DET5_BUILD_TABLE_BUNDLE);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < TG_THREADS) {
        return error.OccupancyFloorFailed;
    }

    const grid: [3]u32 = .{ DET5_MAX_OVF / TG_THREADS, 1, 1 };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.ovf_idx, comptime bufSlot(BUILD_TABLE_ROOT, "ovf_idx"));
    try enc.setTensorReadOnly(spec.ovf_val, comptime bufSlot(BUILD_TABLE_ROOT, "ovf_val"));
    try enc.setTensorReadOnly(spec.ovf_cnt, comptime bufSlot(BUILD_TABLE_ROOT, "ovf_cnt"));
    try enc.setTensor(spec.ht_key, comptime bufSlot(BUILD_TABLE_ROOT, "ht_key"));
    try enc.setTensor(spec.ht_val, comptime bufSlot(BUILD_TABLE_ROOT, "ht_val"));
    try enc.setTensor(spec.ovf_bloom, comptime bufSlot(BUILD_TABLE_ROOT, "ovf_bloom"));
    try enc.setTensor(spec.ht_stat, comptime bufSlot(BUILD_TABLE_ROOT, "ht_stat"));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = graphNameFromBundle(DET5_BUILD_TABLE_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 0,
        },
    };
}

// ============================================================================
// 2. L158: `hint8_moe_det_i32_fin_det5_shared` (`WITH_SHARED=1`, `OUT_T=bf16`)
// ============================================================================

pub const Det5FinSharedBf16Arg = enum(u8) {
    y_acc,
    ht_key,
    ht_val,
    ovf_bloom,
    ht_stat,
    shared,
    gate,
    y,
};

pub const Det5FinDims = struct {
    m_rows: u32,
};

const FIN_SHARED_ROOT = graphs.graph_nax_int8_moe_det_i32_fin_det5_shared_k2048_v8_bf16.single;

comptime {
    const abi = fusion.params.deriveRootAbiLayout(FIN_SHARED_ROOT, .metal);
    std.debug.assert(abi.hasParamsBinding() and abi.buffers.len == 8);
    std.debug.assert(abi.buffers[4].addr_space == .constant);
}

fn validateDet5FinSharedBf16Dims(
    facts: *const op_contract.Facts(Det5FinSharedBf16Arg),
    _: void,
) op_contract.Error!op_contract.Need(Det5FinSharedBf16Arg, Det5FinDims) {
    const ya = facts.get(.y_acc) orelse return error.InvalidShape;
    const hk = facts.get(.ht_key) orelse return error.InvalidShape;
    const hv = facts.get(.ht_val) orelse return error.InvalidShape;
    const bl = facts.get(.ovf_bloom) orelse return error.InvalidShape;
    const hs = facts.get(.ht_stat) orelse return error.InvalidShape;
    const sh = facts.get(.shared) orelse return error.InvalidShape;
    const gt = facts.get(.gate) orelse return error.InvalidShape;
    const y = facts.get(.y) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(ya.shape[0]);
    if (m > DET5_MAX_M) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(ya.shape[1]) != DET5_K_OUT) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(hk.shape[0]) != DET5_HT_SIZE) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(hv.shape[0]) != DET5_HT_SIZE) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(bl.shape[0]) != DET5_BLOOM_WORDS) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(hs.shape[0]) != 1) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(sh.shape[0]) != m or
        try op_contract.checkedPosDimU32(sh.shape[1]) != DET5_K_OUT)
    {
        return error.InvalidShape;
    }
    if (try op_contract.checkedPosDimU32(gt.shape[0]) != m) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(y.shape[0]) != m or
        try op_contract.checkedPosDimU32(y.shape[1]) != DET5_K_OUT)
    {
        return error.InvalidShape;
    }

    // `int4` / `uint4` loads & stores require 16-byte aligned base offsets.
    if (!op_contract.isByteOffsetAligned(ya, 16) or
        !op_contract.isByteOffsetAligned(sh, 16) or
        !op_contract.isByteOffsetAligned(y, 16))
    {
        return error.InvalidShape;
    }

    const mk = try op_contract.checkedMulU64(m, DET5_K_OUT);
    return .{
        .dims = .{ .m_rows = m },
        .elems = .init(.{
            .y_acc = mk,
            .ht_key = DET5_HT_SIZE,
            .ht_val = DET5_HT_SIZE,
            .ovf_bloom = DET5_BLOOM_WORDS,
            .ht_stat = 1,
            .shared = mk,
            .gate = m,
            .y = mk,
        }),
    };
}

/// Fail-closed contract for `L158` (`hint8_moe_det_i32_fin_det5_shared`, `K_OUT=2048, VEC_W=8, bf16`).
/// Reads `ht_key`, `ht_val`, `ovf_bloom`, `ht_stat` built by `encodeMoeDet5BuildTable` (requires a
/// buffer memory barrier between table build and finalize). Writes every cell of `y[0..m_rows, 0..2048)`.
pub const DET5_FIN_SHARED_BF16_CONTRACT: op_contract.OpContract(Det5FinSharedBf16Arg, dispatch.Route, void, Det5FinDims) = .{
    .args = .init(.{
        .y_acc = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ht_key = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ht_val = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ovf_bloom = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ht_stat = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .shared = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .gate = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_moe_det_i32_fin_det5_shared_k2048_v8_bf16_metal_fn} }),
    .dims = validateDet5FinSharedBf16Dims,
};

pub const DET5_FIN_SHARED_BF16_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_det_i32_fin_det5_shared_k2048_v8_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_det_i32_fin_det5_shared_k2048_v8_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_det_i32_fin_det5_shared_k2048_v8_bf16_metal_math_mode,
};

pub const Det5FinSharedBf16Spec = struct {
    y_acc: qs.Tensor,
    ht_key: qs.Tensor,
    ht_val: qs.Tensor,
    ovf_bloom: qs.Tensor,
    ht_stat: qs.Tensor,
    shared: qs.Tensor,
    gate: qs.Tensor,
    y: qs.Tensor,
};

/// Encodes `L158` (`nax_int8_moe_det_i32_fin_det5_shared_k2048_v8_bf16`, grid `(1, m_rows, 1)`, TG `(256, 1, 1)`).
/// Callers must place `enc.memoryBarrierBuffers()` after Stage-2 scatter and `encodeMoeDet5BuildTable`.
pub fn encodeMoeDetI32FinDet5SharedBf16(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Det5FinSharedBf16Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const facts: op_contract.Facts(Det5FinSharedBf16Arg) = .init(.{
        .y_acc = spec.y_acc.facts(),
        .ht_key = spec.ht_key.facts(),
        .ht_val = spec.ht_val.facts(),
        .ovf_bloom = spec.ovf_bloom.facts(),
        .ht_stat = spec.ht_stat.facts(),
        .shared = spec.shared.facts(),
        .gate = spec.gate.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&DET5_FIN_SHARED_BF16_CONTRACT, .metal, &facts, {});

    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, DET5_FIN_SHARED_BF16_BUNDLE);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < TG_THREADS) {
        return error.OccupancyFloorFailed;
    }

    const p: graphs.MoeRotRouterGateParams = .{ .m_rows = v.dims.m_rows };
    const grid: [3]u32 = .{ 1, v.dims.m_rows, 1 };
    const tg: [3]u32 = .{ DET5_K_OUT / DET5_VEC_W, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.y_acc, comptime bufSlot(FIN_SHARED_ROOT, "y_acc"));
    try enc.setTensorReadOnly(spec.ht_key, comptime bufSlot(FIN_SHARED_ROOT, "ht_key"));
    try enc.setTensorReadOnly(spec.ht_val, comptime bufSlot(FIN_SHARED_ROOT, "ht_val"));
    try enc.setTensorReadOnly(spec.ovf_bloom, comptime bufSlot(FIN_SHARED_ROOT, "ovf_bloom"));
    try enc.setTensorReadOnly(spec.ht_stat, comptime bufSlot(FIN_SHARED_ROOT, "ht_stat"));
    try enc.setTensorReadOnly(spec.shared, comptime bufSlot(FIN_SHARED_ROOT, "shared"));
    try enc.setTensorReadOnly(spec.gate, comptime bufSlot(FIN_SHARED_ROOT, "gate"));
    try enc.setTensor(spec.y, comptime bufSlot(FIN_SHARED_ROOT, "y"));
    try enc.setValue(graphs.MoeRotRouterGateParams, &p, comptime paramsSlot(FIN_SHARED_ROOT));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = graphNameFromBundle(DET5_FIN_SHARED_BF16_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 0,
        },
    };
}

// ============================================================================
// 3. L316: `hint8_moe_det_i32_fin_det5` (`WITH_SHARED=0`, `OUT_T=f32`)
// ============================================================================

pub const Det5FinF32Arg = enum(u8) {
    y_acc,
    ht_key,
    ht_val,
    ovf_bloom,
    ht_stat,
    y,
};

const FIN_F32_ROOT = graphs.graph_nax_int8_moe_det_i32_fin_det5_k2048_v8_f32.single;

comptime {
    const abi = fusion.params.deriveRootAbiLayout(FIN_F32_ROOT, .metal);
    std.debug.assert(abi.hasParamsBinding() and abi.buffers.len == 6);
    std.debug.assert(abi.buffers[4].addr_space == .constant);
}

fn validateDet5FinF32Dims(
    facts: *const op_contract.Facts(Det5FinF32Arg),
    _: void,
) op_contract.Error!op_contract.Need(Det5FinF32Arg, Det5FinDims) {
    const ya = facts.get(.y_acc) orelse return error.InvalidShape;
    const hk = facts.get(.ht_key) orelse return error.InvalidShape;
    const hv = facts.get(.ht_val) orelse return error.InvalidShape;
    const bl = facts.get(.ovf_bloom) orelse return error.InvalidShape;
    const hs = facts.get(.ht_stat) orelse return error.InvalidShape;
    const y = facts.get(.y) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(ya.shape[0]);
    if (m > DET5_MAX_M) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(ya.shape[1]) != DET5_K_OUT) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(hk.shape[0]) != DET5_HT_SIZE) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(hv.shape[0]) != DET5_HT_SIZE) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(bl.shape[0]) != DET5_BLOOM_WORDS) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(hs.shape[0]) != 1) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(y.shape[0]) != m or
        try op_contract.checkedPosDimU32(y.shape[1]) != DET5_K_OUT)
    {
        return error.InvalidShape;
    }

    // `int4` / `float4` loads & stores require 16-byte aligned base offsets.
    if (!op_contract.isByteOffsetAligned(ya, 16) or !op_contract.isByteOffsetAligned(y, 16)) {
        return error.InvalidShape;
    }

    const mk = try op_contract.checkedMulU64(m, DET5_K_OUT);
    return .{
        .dims = .{ .m_rows = m },
        .elems = .init(.{
            .y_acc = mk,
            .ht_key = DET5_HT_SIZE,
            .ht_val = DET5_HT_SIZE,
            .ovf_bloom = DET5_BLOOM_WORDS,
            .ht_stat = 1,
            .y = mk,
        }),
    };
}

/// Fail-closed contract for `L316` (`hint8_moe_det_i32_fin_det5`, `K_OUT=2048, VEC_W=8, f32`).
/// Reads `ht_key`, `ht_val`, `ovf_bloom`, `ht_stat` built by `encodeMoeDet5BuildTable` (requires a
/// buffer memory barrier between table build and finalize). Writes every cell of `y[0..m_rows, 0..2048)`.
pub const DET5_FIN_F32_CONTRACT: op_contract.OpContract(Det5FinF32Arg, dispatch.Route, void, Det5FinDims) = .{
    .args = .init(.{
        .y_acc = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ht_key = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ht_val = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ovf_bloom = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ht_stat = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_moe_det_i32_fin_det5_k2048_v8_f32_metal_fn} }),
    .dims = validateDet5FinF32Dims,
};

pub const DET5_FIN_F32_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_det_i32_fin_det5_k2048_v8_f32_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_det_i32_fin_det5_k2048_v8_f32_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_det_i32_fin_det5_k2048_v8_f32_metal_math_mode,
};

pub const Det5FinF32Spec = struct {
    y_acc: qs.Tensor,
    ht_key: qs.Tensor,
    ht_val: qs.Tensor,
    ovf_bloom: qs.Tensor,
    ht_stat: qs.Tensor,
    y: qs.Tensor,
};

/// Encodes `L316` (`nax_int8_moe_det_i32_fin_det5_k2048_v8_f32`, grid `(1, m_rows, 1)`, TG `(256, 1, 1)`).
/// Callers must place `enc.memoryBarrierBuffers()` after Stage-2 scatter and `encodeMoeDet5BuildTable`.
pub fn encodeMoeDetI32FinDet5F32(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Det5FinF32Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const facts: op_contract.Facts(Det5FinF32Arg) = .init(.{
        .y_acc = spec.y_acc.facts(),
        .ht_key = spec.ht_key.facts(),
        .ht_val = spec.ht_val.facts(),
        .ovf_bloom = spec.ovf_bloom.facts(),
        .ht_stat = spec.ht_stat.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&DET5_FIN_F32_CONTRACT, .metal, &facts, {});

    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, DET5_FIN_F32_BUNDLE);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < TG_THREADS) {
        return error.OccupancyFloorFailed;
    }

    const p: graphs.MoeRotRouterGateParams = .{ .m_rows = v.dims.m_rows };
    const grid: [3]u32 = .{ 1, v.dims.m_rows, 1 };
    const tg: [3]u32 = .{ DET5_K_OUT / DET5_VEC_W, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.y_acc, comptime bufSlot(FIN_F32_ROOT, "y_acc"));
    try enc.setTensorReadOnly(spec.ht_key, comptime bufSlot(FIN_F32_ROOT, "ht_key"));
    try enc.setTensorReadOnly(spec.ht_val, comptime bufSlot(FIN_F32_ROOT, "ht_val"));
    try enc.setTensorReadOnly(spec.ovf_bloom, comptime bufSlot(FIN_F32_ROOT, "ovf_bloom"));
    try enc.setTensorReadOnly(spec.ht_stat, comptime bufSlot(FIN_F32_ROOT, "ht_stat"));
    try enc.setTensor(spec.y, comptime bufSlot(FIN_F32_ROOT, "y"));
    try enc.setValue(graphs.MoeRotRouterGateParams, &p, comptime paramsSlot(FIN_F32_ROOT));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = graphNameFromBundle(DET5_FIN_F32_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 0,
        },
    };
}

// ============================================================================
// Host Fail-Closed Contract Tests (0 GPU calls)
// ============================================================================

fn fakeFacts(id: usize, dims: []const usize, dt: op_contract.DType) op_contract.ArgFacts {
    return dispatch.makeFakeFacts(dims, dt, id);
}

test "moe_det5_finalize: ABI slots, zero-param build_table, and fail-closed contracts" {
    const bt_abi = comptime fusion.params.deriveRootAbiLayout(BUILD_TABLE_ROOT, .metal);
    try std.testing.expect(!bt_abi.hasParamsBinding());
    try std.testing.expectEqual(@as(usize, 7), bt_abi.buffers.len);
    try std.testing.expectEqual(fusion.contract.AddrSpace.constant, bt_abi.buffers[2].addr_space);
    try std.testing.expectEqual(@as(u32, 0), comptime bufSlot(BUILD_TABLE_ROOT, "ovf_idx"));
    try std.testing.expectEqual(@as(u32, 1), comptime bufSlot(BUILD_TABLE_ROOT, "ovf_val"));
    try std.testing.expectEqual(@as(u32, 2), comptime bufSlot(BUILD_TABLE_ROOT, "ovf_cnt"));
    try std.testing.expectEqual(@as(u32, 3), comptime bufSlot(BUILD_TABLE_ROOT, "ht_key"));
    try std.testing.expectEqual(@as(u32, 4), comptime bufSlot(BUILD_TABLE_ROOT, "ht_val"));
    try std.testing.expectEqual(@as(u32, 5), comptime bufSlot(BUILD_TABLE_ROOT, "ovf_bloom"));
    try std.testing.expectEqual(@as(u32, 6), comptime bufSlot(BUILD_TABLE_ROOT, "ht_stat"));

    const fs_abi = comptime fusion.params.deriveRootAbiLayout(FIN_SHARED_ROOT, .metal);
    try std.testing.expect(fs_abi.hasParamsBinding());
    try std.testing.expectEqual(fusion.contract.AddrSpace.constant, fs_abi.buffers[4].addr_space);
    try std.testing.expectEqual(@as(u32, 0), comptime bufSlot(FIN_SHARED_ROOT, "y_acc"));
    try std.testing.expectEqual(@as(u32, 1), comptime bufSlot(FIN_SHARED_ROOT, "ht_key"));
    try std.testing.expectEqual(@as(u32, 2), comptime bufSlot(FIN_SHARED_ROOT, "ht_val"));
    try std.testing.expectEqual(@as(u32, 3), comptime bufSlot(FIN_SHARED_ROOT, "ovf_bloom"));
    try std.testing.expectEqual(@as(u32, 4), comptime bufSlot(FIN_SHARED_ROOT, "ht_stat"));
    try std.testing.expectEqual(@as(u32, 5), comptime bufSlot(FIN_SHARED_ROOT, "shared"));
    try std.testing.expectEqual(@as(u32, 6), comptime bufSlot(FIN_SHARED_ROOT, "gate"));
    try std.testing.expectEqual(@as(u32, 7), comptime bufSlot(FIN_SHARED_ROOT, "y"));
    try std.testing.expectEqual(@as(u32, 8), comptime paramsSlot(FIN_SHARED_ROOT));

    const f32_abi = comptime fusion.params.deriveRootAbiLayout(FIN_F32_ROOT, .metal);
    try std.testing.expect(f32_abi.hasParamsBinding());
    try std.testing.expectEqual(fusion.contract.AddrSpace.constant, f32_abi.buffers[4].addr_space);
    try std.testing.expectEqual(@as(u32, 0), comptime bufSlot(FIN_F32_ROOT, "y_acc"));
    try std.testing.expectEqual(@as(u32, 1), comptime bufSlot(FIN_F32_ROOT, "ht_key"));
    try std.testing.expectEqual(@as(u32, 2), comptime bufSlot(FIN_F32_ROOT, "ht_val"));
    try std.testing.expectEqual(@as(u32, 3), comptime bufSlot(FIN_F32_ROOT, "ovf_bloom"));
    try std.testing.expectEqual(@as(u32, 4), comptime bufSlot(FIN_F32_ROOT, "ht_stat"));
    try std.testing.expectEqual(@as(u32, 5), comptime bufSlot(FIN_F32_ROOT, "y"));
    try std.testing.expectEqual(@as(u32, 6), comptime paramsSlot(FIN_F32_ROOT));

    // Valid L154 build_table.
    const bt_ok: op_contract.Facts(Det5BuildTableArg) = .init(.{
        .ovf_idx = fakeFacts(1, &.{DET5_MAX_OVF}, .uint32),
        .ovf_val = fakeFacts(2, &.{DET5_MAX_OVF}, .int32),
        .ovf_cnt = fakeFacts(3, &.{1}, .uint32),
        .ht_key = fakeFacts(4, &.{DET5_HT_SIZE}, .uint32),
        .ht_val = fakeFacts(5, &.{DET5_HT_SIZE}, .int32),
        .ovf_bloom = fakeFacts(6, &.{DET5_BLOOM_WORDS}, .uint32),
        .ht_stat = fakeFacts(7, &.{1}, .uint32),
    });
    const v_bt = try op_contract.validate(&DET5_BUILD_TABLE_CONTRACT, .metal, &bt_ok, {});
    try std.testing.expectEqual(DET5_MAX_OVF, v_bt.dims.max_ovf);

    // Refusals on L154: wrong ht_key length, wrong bloom length, wrong ovf_cnt len, output aliasing, wrong dtype.
    var bt_bad_ht = bt_ok;
    bt_bad_ht.set(.ht_key, fakeFacts(4, &.{DET5_HT_SIZE / 2}, .uint32));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DET5_BUILD_TABLE_CONTRACT, .metal, &bt_bad_ht, {}));

    var bt_bad_bloom = bt_ok;
    bt_bad_bloom.set(.ovf_bloom, fakeFacts(6, &.{2048}, .uint32));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DET5_BUILD_TABLE_CONTRACT, .metal, &bt_bad_bloom, {}));

    var bt_bad_cnt = bt_ok;
    bt_bad_cnt.set(.ovf_cnt, fakeFacts(3, &.{2}, .uint32));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DET5_BUILD_TABLE_CONTRACT, .metal, &bt_bad_cnt, {}));

    var bt_alias = bt_ok;
    bt_alias.set(.ht_val, fakeFacts(4, &.{DET5_HT_SIZE}, .int32));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DET5_BUILD_TABLE_CONTRACT, .metal, &bt_alias, {}));

    var bt_bad_dt = bt_ok;
    bt_bad_dt.set(.ovf_val, fakeFacts(2, &.{DET5_MAX_OVF}, .uint32));
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&DET5_BUILD_TABLE_CONTRACT, .metal, &bt_bad_dt, {}));

    // Valid L158 finalize shared bf16 (M = 1, 1279, DET5_MAX_M).
    const fs_ok: op_contract.Facts(Det5FinSharedBf16Arg) = .init(.{
        .y_acc = fakeFacts(1, &.{ 1279, DET5_K_OUT }, .int32),
        .ht_key = fakeFacts(2, &.{DET5_HT_SIZE}, .uint32),
        .ht_val = fakeFacts(3, &.{DET5_HT_SIZE}, .int32),
        .ovf_bloom = fakeFacts(4, &.{DET5_BLOOM_WORDS}, .uint32),
        .ht_stat = fakeFacts(5, &.{1}, .uint32),
        .shared = fakeFacts(6, &.{ 1279, DET5_K_OUT }, .bfloat16),
        .gate = fakeFacts(7, &.{1279}, .bfloat16),
        .y = fakeFacts(8, &.{ 1279, DET5_K_OUT }, .bfloat16),
    });
    const v_fs = try op_contract.validate(&DET5_FIN_SHARED_BF16_CONTRACT, .metal, &fs_ok, {});
    try std.testing.expectEqual(@as(u32, 1279), v_fs.dims.m_rows);

    var fs_max = fs_ok;
    fs_max.set(.y_acc, fakeFacts(1, &.{ DET5_MAX_M, DET5_K_OUT }, .int32));
    fs_max.set(.shared, fakeFacts(6, &.{ DET5_MAX_M, DET5_K_OUT }, .bfloat16));
    fs_max.set(.gate, fakeFacts(7, &.{DET5_MAX_M}, .bfloat16));
    fs_max.set(.y, fakeFacts(8, &.{ DET5_MAX_M, DET5_K_OUT }, .bfloat16));
    const v_fs_max = try op_contract.validate(&DET5_FIN_SHARED_BF16_CONTRACT, .metal, &fs_max, {});
    try std.testing.expectEqual(DET5_MAX_M, v_fs_max.dims.m_rows);

    // Refusals on L158: m=0, m > DET5_MAX_M, wrong K_OUT, gate length mismatch, misaligned y_acc/shared/y, output aliasing.
    var fs_m0 = fs_ok;
    fs_m0.set(.y_acc, fakeFacts(1, &.{ 0, DET5_K_OUT }, .int32));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DET5_FIN_SHARED_BF16_CONTRACT, .metal, &fs_m0, {}));

    var fs_mbig = fs_ok;
    fs_mbig.set(.y_acc, fakeFacts(1, &.{ DET5_MAX_M + 1, DET5_K_OUT }, .int32));
    fs_mbig.set(.shared, fakeFacts(6, &.{ DET5_MAX_M + 1, DET5_K_OUT }, .bfloat16));
    fs_mbig.set(.gate, fakeFacts(7, &.{DET5_MAX_M + 1}, .bfloat16));
    fs_mbig.set(.y, fakeFacts(8, &.{ DET5_MAX_M + 1, DET5_K_OUT }, .bfloat16));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DET5_FIN_SHARED_BF16_CONTRACT, .metal, &fs_mbig, {}));

    var fs_badk = fs_ok;
    fs_badk.set(.y_acc, fakeFacts(1, &.{ 8, 1024 }, .int32));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DET5_FIN_SHARED_BF16_CONTRACT, .metal, &fs_badk, {}));

    var fs_badgt = fs_ok;
    fs_badgt.set(.gate, fakeFacts(7, &.{1278}, .bfloat16));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DET5_FIN_SHARED_BF16_CONTRACT, .metal, &fs_badgt, {}));

    var fs_misalign_ya = fs_ok;
    var ya_m = fakeFacts(1, &.{ 1279, DET5_K_OUT }, .int32);
    ya_m.byte_offset = 4;
    fs_misalign_ya.set(.y_acc, ya_m);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DET5_FIN_SHARED_BF16_CONTRACT, .metal, &fs_misalign_ya, {}));

    var fs_misalign_sh = fs_ok;
    var sh_m = fakeFacts(6, &.{ 1279, DET5_K_OUT }, .bfloat16);
    sh_m.byte_offset = 2;
    fs_misalign_sh.set(.shared, sh_m);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DET5_FIN_SHARED_BF16_CONTRACT, .metal, &fs_misalign_sh, {}));

    var fs_misalign_y = fs_ok;
    var y_m = fakeFacts(8, &.{ 1279, DET5_K_OUT }, .bfloat16);
    y_m.byte_offset = 8;
    fs_misalign_y.set(.y, y_m);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DET5_FIN_SHARED_BF16_CONTRACT, .metal, &fs_misalign_y, {}));

    var fs_alias = fs_ok;
    fs_alias.set(.y, fakeFacts(6, &.{ 1279, DET5_K_OUT }, .bfloat16));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DET5_FIN_SHARED_BF16_CONTRACT, .metal, &fs_alias, {}));

    // Valid L316 finalize f32 + misaligned, m=0, m>MAX, aliasing & wrong-dtype refusals.
    const f32_ok: op_contract.Facts(Det5FinF32Arg) = .init(.{
        .y_acc = fakeFacts(1, &.{ 8, DET5_K_OUT }, .int32),
        .ht_key = fakeFacts(2, &.{DET5_HT_SIZE}, .uint32),
        .ht_val = fakeFacts(3, &.{DET5_HT_SIZE}, .int32),
        .ovf_bloom = fakeFacts(4, &.{DET5_BLOOM_WORDS}, .uint32),
        .ht_stat = fakeFacts(5, &.{1}, .uint32),
        .y = fakeFacts(6, &.{ 8, DET5_K_OUT }, .float32),
    });
    const v_f32 = try op_contract.validate(&DET5_FIN_F32_CONTRACT, .metal, &f32_ok, {});
    try std.testing.expectEqual(@as(u32, 8), v_f32.dims.m_rows);

    var f32_bad_dt = f32_ok;
    f32_bad_dt.set(.y, fakeFacts(6, &.{ 8, DET5_K_OUT }, .bfloat16));
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&DET5_FIN_F32_CONTRACT, .metal, &f32_bad_dt, {}));

    var f32_misalign_y = f32_ok;
    var yf_m = fakeFacts(6, &.{ 8, DET5_K_OUT }, .float32);
    yf_m.byte_offset = 4;
    f32_misalign_y.set(.y, yf_m);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DET5_FIN_F32_CONTRACT, .metal, &f32_misalign_y, {}));

    var f32_m0 = f32_ok;
    f32_m0.set(.y_acc, fakeFacts(1, &.{ 0, DET5_K_OUT }, .int32));
    f32_m0.set(.y, fakeFacts(6, &.{ 0, DET5_K_OUT }, .float32));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DET5_FIN_F32_CONTRACT, .metal, &f32_m0, {}));

    var f32_mbig = f32_ok;
    f32_mbig.set(.y_acc, fakeFacts(1, &.{ DET5_MAX_M + 1, DET5_K_OUT }, .int32));
    f32_mbig.set(.y, fakeFacts(6, &.{ DET5_MAX_M + 1, DET5_K_OUT }, .float32));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DET5_FIN_F32_CONTRACT, .metal, &f32_mbig, {}));

    var f32_alias = f32_ok;
    f32_alias.set(.y, fakeFacts(1, &.{ 8, DET5_K_OUT }, .float32));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DET5_FIN_F32_CONTRACT, .metal, &f32_alias, {}));
}
