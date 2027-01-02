// SPDX-License-Identifier: Apache-2.0
//! Fail-closed OpContract dispatcher for oQ4e full-attention decode Q/K prep (`groups/qsa`):
//!   - `encodeOq4ePrepQk` (Q/K F32-scale RMSNorm + MRoPE + KV append + BF16 gate sigmoid)

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const gen = @import("turbonax_fusion_generated");
const og = @import("oq4e_attn_graphs.zig");

const op_contract = qs.op_contract;

pub const Route = enum(u8) { metal };
pub const DispatchError = qs.Error || op_contract.Error || error{
    UnsupportedPlan,
    OccupancyFloorViolated,
};

pub const DispatchResult = struct {
    grid: [3]u32,
    tg: [3]u32,
    max_tg_threads: u32,
};

pub const HQ: u32 = 16;
pub const KH: u32 = 2;
pub const GQA: u32 = HQ / KH; // 8
pub const HEAD_DIM: u32 = 256;
pub const ROTARY_DIM: u32 = 64;
/// Single-owner contract row ceiling for `encodeOq4ePrepQk` (`1..16` rows).
pub const MAX_ROWS: u32 = 16;

pub const PrepQkSpec = struct {
    q_proj: qs.Tensor, // [R, HQ * 2 * D] bf16
    k_proj: qs.Tensor, // [R, KH * D] bf16
    v_proj: qs.Tensor, // [R, KH * D] bf16
    q_scale: qs.Tensor, // [D] f32 (`1 + q_norm.weight` in F32)
    k_scale: qs.Tensor, // [D] f32 (`1 + k_norm.weight` in F32)
    inv_freq: qs.Tensor, // [ROT/2] f32
    queries: qs.Tensor, // [1, HQ, R, D] bf16
    kv_k_cache: qs.Tensor, // [1, KH, kv_max_seq, D] bf16
    kv_v_cache: qs.Tensor, // [1, KH, kv_max_seq, D] bf16
    gate_sig: qs.Tensor, // [R, HQ * D] bf16
    /// Position that Q and K are rotated for.
    kv_pos: u32,
    /// First cache row that K and V are written to; null is `kv_pos`. An MTP head rotates for another position.
    kv_write_pos: ?u32 = null,
    eps: f32 = 1e-6,
};

pub fn allServedBundles() []const qs.KernelBundle {
    const S = struct {
        const list = [_]qs.KernelBundle{
            .{ .fn_name_z = gen.qsa_oq4e_prep_qk_bf16_metal_fn, .msl_source = gen.qsa_oq4e_prep_qk_bf16_metal_msl, .math_mode = gen.qsa_oq4e_prep_qk_bf16_metal_math_mode },
        };
    };
    return &S.list;
}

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

// ── Prep Q/K OpContract ─────────────────────────────────────────────────────

const PrepArg = enum(u8) { q_proj, k_proj, v_proj, q_scale, k_scale, inv_freq, queries, kv_k_cache, kv_v_cache, gate_sig };
const PrepPositions = struct { rope: u32, write: u32 };
const PrepDims = struct { rows: u32, kv_max_seq: u32 };

fn validatePrep(facts: *const op_contract.Facts(PrepArg), pos: PrepPositions) op_contract.Error!op_contract.Need(PrepArg, PrepDims) {
    const qf = facts.get(.q_proj) orelse return error.InvalidShape;
    const kf = facts.get(.k_proj) orelse return error.InvalidShape;
    const vf = facts.get(.v_proj) orelse return error.InvalidShape;
    const qsf = facts.get(.q_scale) orelse return error.InvalidShape;
    const ksf = facts.get(.k_scale) orelse return error.InvalidShape;
    const invf = facts.get(.inv_freq) orelse return error.InvalidShape;
    const oqf = facts.get(.queries) orelse return error.InvalidShape;
    const kcf = facts.get(.kv_k_cache) orelse return error.InvalidShape;
    const vcf = facts.get(.kv_v_cache) orelse return error.InvalidShape;
    const gf = facts.get(.gate_sig) orelse return error.InvalidShape;

    const rows = try op_contract.checkedPosDimU32(qf.shape[0]);
    if (rows > MAX_ROWS) return error.InvalidShape;
    if (qf.shape[1] != HQ * 2 * HEAD_DIM) return error.InvalidShape;
    if (kf.shape[0] != rows or kf.shape[1] != KH * HEAD_DIM) return error.InvalidShape;
    if (vf.shape[0] != rows or vf.shape[1] != KH * HEAD_DIM) return error.InvalidShape;
    if (qsf.shape[0] != HEAD_DIM or ksf.shape[0] != HEAD_DIM) return error.InvalidShape;
    if (invf.shape[0] != ROTARY_DIM / 2) return error.InvalidShape;
    if (oqf.shape[0] != 1 or oqf.shape[1] != HQ or oqf.shape[2] != rows or oqf.shape[3] != HEAD_DIM) return error.InvalidShape;
    const kv_max_seq = try op_contract.checkedPosDimU32(kcf.shape[2]);
    if (kcf.shape[0] != 1 or kcf.shape[1] != KH or kcf.shape[3] != HEAD_DIM) return error.InvalidShape;
    if (vcf.shape[0] != 1 or vcf.shape[1] != KH or vcf.shape[2] != kv_max_seq or vcf.shape[3] != HEAD_DIM) return error.InvalidShape;
    if (rows > kv_max_seq or pos.write > kv_max_seq - rows) return error.InvalidShape;
    // The kernel adds the row to the position in an i32.
    if (pos.rope > std.math.maxInt(i32) - rows) return error.InvalidShape;
    if (gf.shape[0] != rows or gf.shape[1] != HQ * HEAD_DIM) return error.InvalidShape;

    const kv_elems = try op_contract.checkedMulU64(KH * HEAD_DIM, kv_max_seq);
    return .{
        .dims = .{ .rows = rows, .kv_max_seq = kv_max_seq },
        .elems = .init(.{
            .q_proj = @as(u64, rows) * HQ * 2 * HEAD_DIM,
            .k_proj = @as(u64, rows) * KH * HEAD_DIM,
            .v_proj = @as(u64, rows) * KH * HEAD_DIM,
            .q_scale = HEAD_DIM,
            .k_scale = HEAD_DIM,
            .inv_freq = ROTARY_DIM / 2,
            .queries = @as(u64, rows) * HQ * HEAD_DIM,
            .kv_k_cache = kv_elems,
            .kv_v_cache = kv_elems,
            .gate_sig = @as(u64, rows) * HQ * HEAD_DIM,
        }),
    };
}

fn roArg(dt: op_contract.DType, rank: u8) op_contract.ArgContract(Route) {
    return .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(rank), .dtypes = op_contract.DTypeSet.only(dt), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null };
}
fn woArg(dt: op_contract.DType, rank: u8) op_contract.ArgContract(Route) {
    return .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(rank), .dtypes = op_contract.DTypeSet.only(dt), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null };
}

const PREP_CONTRACT: op_contract.OpContract(PrepArg, Route, PrepPositions, PrepDims) = .{
    .args = .init(.{
        .q_proj = roArg(.bfloat16, 2),
        .k_proj = roArg(.bfloat16, 2),
        .v_proj = roArg(.bfloat16, 2),
        .q_scale = roArg(.float32, 1),
        .k_scale = roArg(.float32, 1),
        .inv_freq = roArg(.float32, 1),
        .queries = woArg(.bfloat16, 4),
        .kv_k_cache = woArg(.bfloat16, 4),
        .kv_v_cache = woArg(.bfloat16, 4),
        .gate_sig = woArg(.bfloat16, 2),
    }),
    .kernels = .init(.{ .metal = &.{gen.qsa_oq4e_prep_qk_bf16_metal_fn} }),
    .dims = validatePrep,
};

fn prepFacts(spec: PrepQkSpec) op_contract.Facts(PrepArg) {
    return .init(.{
        .q_proj = spec.q_proj.facts(),
        .k_proj = spec.k_proj.facts(),
        .v_proj = spec.v_proj.facts(),
        .q_scale = spec.q_scale.facts(),
        .k_scale = spec.k_scale.facts(),
        .inv_freq = spec.inv_freq.facts(),
        .queries = spec.queries.facts(),
        .kv_k_cache = spec.kv_k_cache.facts(),
        .kv_v_cache = spec.kv_v_cache.facts(),
        .gate_sig = spec.gate_sig.facts(),
    });
}

fn prepPositions(spec: PrepQkSpec) PrepPositions {
    return .{ .rope = spec.kv_pos, .write = spec.kv_write_pos orelse spec.kv_pos };
}

pub fn encodeOq4ePrepQk(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: PrepQkSpec,
) DispatchError!DispatchResult {
    const v = try op_contract.validate(&PREP_CONTRACT, .metal, &prepFacts(spec), prepPositions(spec));
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = gen.qsa_oq4e_prep_qk_bf16_metal_fn,
        .msl_source = gen.qsa_oq4e_prep_qk_bf16_metal_msl,
        .math_mode = gen.qsa_oq4e_prep_qk_bf16_metal_math_mode,
    });
    return launchPrepQk(enc, spec, v, pso);
}

/// `encodeOq4ePrepQk` with a given pipeline; the gate's mutants use it.
pub fn encodeOq4ePrepQkPipeline(enc: *qs.Encoder, spec: PrepQkSpec, pso: qs.Pipeline) DispatchError!DispatchResult {
    const v = try op_contract.validate(&PREP_CONTRACT, .metal, &prepFacts(spec), prepPositions(spec));
    return launchPrepQk(enc, spec, v, pso);
}

/// `v` is the validated `PREP_CONTRACT` of `spec`.
fn launchPrepQk(enc: *qs.Encoder, spec: PrepQkSpec, v: anytype, pso: qs.Pipeline) DispatchError!DispatchResult {
    if (pso.max_tg_threads < 64) return error.OccupancyFloorViolated;

    const pos = prepPositions(spec);
    const root = og.graph_qsa_oq4e_prep_qk_bf16.single;
    const p: og.AttnOq4ePrepQkParams = .{
        .q_len = v.dims.rows,
        .kv_pos = pos.rope,
        .kv_write_pos = pos.write,
        .kv_max_seq = v.dims.kv_max_seq,
        .eps = spec.eps,
    };
    const grid: [3]u32 = .{ HQ + KH, v.dims.rows, 1 };
    const tg: [3]u32 = .{ 64, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.q_proj, comptime bufSlot(root, "q_proj"));
    try enc.setTensorReadOnly(spec.k_proj, comptime bufSlot(root, "k_proj"));
    try enc.setTensorReadOnly(spec.v_proj, comptime bufSlot(root, "v_proj"));
    try enc.setTensorReadOnly(spec.q_scale, comptime bufSlot(root, "q_scale"));
    try enc.setTensorReadOnly(spec.k_scale, comptime bufSlot(root, "k_scale"));
    try enc.setTensorReadOnly(spec.inv_freq, comptime bufSlot(root, "inv_freq"));
    try enc.setTensor(spec.queries, comptime bufSlot(root, "queries"));
    try enc.setTensor(spec.kv_k_cache, comptime bufSlot(root, "kv_k_cache"));
    try enc.setTensor(spec.kv_v_cache, comptime bufSlot(root, "kv_v_cache"));
    try enc.setTensor(spec.gate_sig, comptime bufSlot(root, "gate_sig"));
    try enc.setValue(og.AttnOq4ePrepQkParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

test "oq4e_attn_decode: prep QK SMEM, ABI slots, and MAX_ROWS contract boundary" {
    try std.testing.expectEqual(@as(u32, 656), og.PREP_QK_SMEM_BYTES);
    try std.testing.expectEqual(@as(u32, 16), MAX_ROWS);
    const root = og.graph_qsa_oq4e_prep_qk_bf16.single;
    try std.testing.expectEqual(@as(u32, 0), comptime bufSlot(root, "q_proj"));
    try std.testing.expectEqual(@as(u32, 9), comptime bufSlot(root, "gate_sig"));
    try std.testing.expectEqual(@as(u32, 10), comptime paramsSlot(root));

    const mk = struct {
        fn f(dims: []const i32, dtype: qs.DType, buf_id: u64) op_contract.ArgFacts {
            var shape: [8]i32 = @splat(0);
            var strides: [8]i64 = @splat(0);
            var stride: i64 = 1;
            var i: usize = dims.len;
            while (i > 0) {
                i -= 1;
                shape[i] = dims[i];
                strides[i] = stride;
                stride *= dims[i];
            }
            return .{
                .ndim = @intCast(dims.len),
                .shape = shape,
                .strides = strides,
                .dtype = dtype,
                .buf_id = buf_id,
                .byte_offset = 0,
                .buf_len_bytes = @as(usize, @intCast(stride)) * dtype.byteSize(),
            };
        }
        fn factsFor(r: i32) op_contract.Facts(PrepArg) {
            return .init(.{
                .q_proj = f(&.{ r, @intCast(HQ * 2 * HEAD_DIM) }, .bfloat16, 1),
                .k_proj = f(&.{ r, @intCast(KH * HEAD_DIM) }, .bfloat16, 2),
                .v_proj = f(&.{ r, @intCast(KH * HEAD_DIM) }, .bfloat16, 3),
                .q_scale = f(&.{@intCast(HEAD_DIM)}, .float32, 4),
                .k_scale = f(&.{@intCast(HEAD_DIM)}, .float32, 5),
                .inv_freq = f(&.{@intCast(ROTARY_DIM / 2)}, .float32, 6),
                .queries = f(&.{ 1, @intCast(HQ), r, @intCast(HEAD_DIM) }, .bfloat16, 7),
                .kv_k_cache = f(&.{ 1, @intCast(KH), 64, @intCast(HEAD_DIM) }, .bfloat16, 8),
                .kv_v_cache = f(&.{ 1, @intCast(KH), 64, @intCast(HEAD_DIM) }, .bfloat16, 9),
                .gate_sig = f(&.{ r, @intCast(HQ * HEAD_DIM) }, .bfloat16, 10),
            });
        }
    };

    const ok = mk.factsFor(@intCast(MAX_ROWS));
    const v = try op_contract.validate(&PREP_CONTRACT, .metal, &ok, .{ .rope = 0, .write = 0 });
    try std.testing.expectEqual(MAX_ROWS, v.dims.rows);

    const too_many = mk.factsFor(@intCast(MAX_ROWS + 1));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&PREP_CONTRACT, .metal, &too_many, .{ .rope = 0, .write = 0 }));
}
