// SPDX-License-Identifier: Apache-2.0
//! QSA launches that serve many requests at once (`qsa_*_requests_*` graphs).
//!
//! The caches of all requests lie in pools with one slice per place: K and V `[places, 2, kv_cap, 256]`, pooled
//! block keys `[places, pool_cap, 128]`, raw tails `[places, >= 4, 128]`. One place is the layout of a single request.
//! A request at `pos` tokens has `pos / 4` pooled blocks and `pos % 4` raw keys in its tail.

const std = @import("std");
const qs = @import("quicksilver");
const fc_pipeline = @import("fc_pipeline");
const request_table = @import("request_table");
const gen = @import("turbonax_fusion_generated");
const ug = @import("unified_graphs.zig");
const qsa_unified = @import("qsa_unified.zig");
const prep = @import("prep.zig");

const op_contract = qs.op_contract;
const Tensor = qs.Tensor;
const Route = prep.Route;
const DispatchError = prep.DispatchError;

const HKV = ug.HKV;
const HEAD_DIM = ug.HEAD_DIM;
const IDX_DIM = ug.IDX_DIM;
const RATIO: u32 = 4;
const TG_THREADS: u32 = 32;

pub const Request = request_table.Request;
pub const REQUEST_WORDS = request_table.WORDS;
pub const MAX_REQUESTS = request_table.MAX_REQUESTS;

pub const POOL_K_TAIL_REQUESTS_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = gen.qsa_pool_k_prep_with_tail_requests_bf16_metal_fn,
    .msl_source = gen.qsa_pool_k_prep_with_tail_requests_bf16_metal_msl,
    .math_mode = gen.qsa_pool_k_prep_with_tail_requests_bf16_metal_math_mode,
};
pub const KV_APPEND_REQUESTS_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = gen.qsa_kv_append_requests_bf16_metal_fn,
    .msl_source = gen.qsa_kv_append_requests_bf16_metal_msl,
    .math_mode = gen.qsa_kv_append_requests_bf16_metal_math_mode,
};
const POOL_K_TAIL_ROOT = ug.graph_qsa_pool_k_prep_with_tail_requests_bf16.single;
const KV_APPEND_ROOT = ug.graph_qsa_kv_append_requests_bf16.single;

pub const CommitRequestsSpec = struct {
    requests: []const Request,
    /// `[>= requests, REQUEST_WORDS]` u32, host-visible. The encoder writes `requests` into it, so it must stay
    /// untouched until the command buffer has finished.
    table: Tensor,
    /// `[>= requests]` i32, accepted rows per request. The GPU may write it; 0 or less commits nothing.
    acc_lens: Tensor,
    /// `[m_tot]` i32: entry `row0 + j` names the row of accepted token `j`, counted from `row0`.
    path: Tensor,
    /// `[1, 2, m_tot, 256]` bf16 K and V of the step, 16-byte aligned.
    k_new: Tensor,
    v_new: Tensor,
    /// `[m_tot, 128]` bf16 raw block keys of the step.
    k_raw: Tensor,
    /// `[128]` bf16 RMSNorm weight of the block keys.
    norm_w: Tensor,
    /// `[places, 2, kv_cap, 256]` bf16, 16-byte aligned.
    k_pool: Tensor,
    v_pool: Tensor,
    /// `[places, pool_cap, 128]` bf16.
    idx_pool: Tensor,
    /// `[places, >= 4, 128]` bf16.
    raw_tail: Tensor,
    eps: f32,
    rope_theta: f32,
};

pub const CommitRequestsArg = enum(u8) {
    table,
    acc_lens,
    path,
    k_new,
    v_new,
    k_raw,
    norm_w,
    k_pool,
    v_pool,
    idx_pool,
    raw_tail,
};
pub const CommitRequestsMeta = struct { requests: []const Request, eps: f32, rope_theta: f32 };
pub const CommitRequestsDims = struct {
    n_requests: u32,
    m_tot: u32,
    kv_cap: u32,
    pool_cap: u32,
    tail_cap: u32,
    max_rows: u32,
    max_blocks: u32,
};

fn argSpec(
    comptime role: op_contract.OperandRole,
    comptime rank: u8,
    comptime dtype: qs.DType,
) op_contract.ArgContract(Route) {
    return .{
        .role = role,
        .required = true,
        .rank = op_contract.Rank.exact(rank),
        .dtypes = op_contract.DTypeSet.only(dtype),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    };
}

fn dimsOf(
    facts: *const op_contract.Facts(CommitRequestsArg),
    arg: CommitRequestsArg,
    comptime rank: usize,
) op_contract.Error![rank]u32 {
    const f = facts.get(arg) orelse return error.InvalidShape;
    var out: [rank]u32 = undefined;
    for (&out, 0..) |*d, i| d.* = try op_contract.checkedPosDimU32(f.shape[i]);
    return out;
}

fn elemsOf(dims: []const u32) op_contract.Error!u64 {
    var n: u64 = 1;
    for (dims) |d| n = try op_contract.checkedMulU64(n, d);
    return n;
}

fn validateCommitRequests(
    facts: *const op_contract.Facts(CommitRequestsArg),
    meta: CommitRequestsMeta,
) op_contract.Error!op_contract.Need(CommitRequestsArg, CommitRequestsDims) {
    if (!std.math.isFinite(meta.eps) or meta.eps < 0.0) return error.InvalidShape;
    if (!std.math.isFinite(meta.rope_theta) or meta.rope_theta <= 0.0) return error.InvalidShape;

    const table = try dimsOf(facts, .table, 2);
    const acc_lens = try dimsOf(facts, .acc_lens, 1);
    const path = try dimsOf(facts, .path, 1);
    const k_new = try dimsOf(facts, .k_new, 4);
    const v_new = try dimsOf(facts, .v_new, 4);
    const k_raw = try dimsOf(facts, .k_raw, 2);
    const norm_w = try dimsOf(facts, .norm_w, 1);
    const k_pool = try dimsOf(facts, .k_pool, 4);
    const v_pool = try dimsOf(facts, .v_pool, 4);
    const idx_pool = try dimsOf(facts, .idx_pool, 3);
    const raw_tail = try dimsOf(facts, .raw_tail, 3);

    const m_tot = k_raw[0];
    const places = k_pool[0];
    const kv_cap = k_pool[2];
    const pool_cap = idx_pool[1];
    const tail_cap = raw_tail[1];
    if (path[0] != m_tot or !std.mem.eql(u32, &k_new, &.{ 1, HKV, m_tot, HEAD_DIM })) return error.InvalidShape;
    if (!std.mem.eql(u32, &v_new, &k_new) or k_raw[1] != IDX_DIM or norm_w[0] != IDX_DIM) return error.InvalidShape;
    if (k_pool[1] != HKV or k_pool[3] != HEAD_DIM or !std.mem.eql(u32, &v_pool, &k_pool)) return error.InvalidShape;
    if (idx_pool[0] != places or idx_pool[2] != IDX_DIM) return error.InvalidShape;
    if (raw_tail[0] != places or tail_cap < RATIO or raw_tail[2] != IDX_DIM) return error.InvalidShape;

    // A place holds a token when its K/V row and, once the block is full, its pooled key fit.
    try request_table.check(meta.requests, .{
        .m_tot = m_tot,
        .places = places,
        .cap = @min(kv_cap, pool_cap *| RATIO +| (RATIO - 1)),
    });
    if (table[0] < meta.requests.len or table[1] != REQUEST_WORDS or acc_lens[0] < meta.requests.len) return error.InvalidShape;
    var max_rows: u32 = 0;
    var max_blocks: u32 = 0;
    for (meta.requests) |r| {
        max_rows = @max(max_rows, r.rows);
        max_blocks = @max(max_blocks, (r.pos % RATIO + r.rows) / RATIO);
    }

    for ([_]CommitRequestsArg{ .k_new, .v_new, .k_pool, .v_pool }) |arg| {
        if (!op_contract.isByteOffsetAligned(facts.get(arg).?, 16)) return error.InvalidShape;
    }
    return .{
        .dims = .{
            .n_requests = @intCast(meta.requests.len),
            .m_tot = m_tot,
            .kv_cap = kv_cap,
            .pool_cap = pool_cap,
            .tail_cap = tail_cap,
            .max_rows = max_rows,
            .max_blocks = max_blocks,
        },
        .elems = .init(.{
            .table = try elemsOf(&table),
            .acc_lens = acc_lens[0],
            .path = path[0],
            .k_new = try elemsOf(&k_new),
            .v_new = try elemsOf(&v_new),
            .k_raw = try elemsOf(&k_raw),
            .norm_w = norm_w[0],
            .k_pool = try elemsOf(&k_pool),
            .v_pool = try elemsOf(&v_pool),
            .idx_pool = try elemsOf(&idx_pool),
            .raw_tail = try elemsOf(&raw_tail),
        }),
    };
}

pub const COMMIT_REQUESTS_CONTRACT: op_contract.OpContract(CommitRequestsArg, Route, CommitRequestsMeta, CommitRequestsDims) = .{
    .args = .init(.{
        .table = argSpec(.buffer_ro, 2, .uint32),
        .acc_lens = argSpec(.buffer_ro, 1, .int32),
        .path = argSpec(.buffer_ro, 1, .int32),
        .k_new = argSpec(.buffer_ro, 4, .bfloat16),
        .v_new = argSpec(.buffer_ro, 4, .bfloat16),
        .k_raw = argSpec(.buffer_ro, 2, .bfloat16),
        .norm_w = argSpec(.buffer_ro, 1, .bfloat16),
        .k_pool = argSpec(.buffer_rw, 4, .bfloat16),
        .v_pool = argSpec(.buffer_rw, 4, .bfloat16),
        .idx_pool = argSpec(.buffer_rw, 3, .bfloat16),
        .raw_tail = argSpec(.buffer_rw, 3, .bfloat16),
    }),
    .kernels = .init(.{ .metal = &.{ KV_APPEND_REQUESTS_BUNDLE.fn_name_z, POOL_K_TAIL_REQUESTS_BUNDLE.fn_name_z } }),
    .dims = validateCommitRequests,
};

pub const CommitRequestsPsos = struct { kv_append: qs.Pipeline, pool_k_tail: qs.Pipeline };

pub fn prewarmCommitRequests(dev: qs.Device, cache: *qs.PipelineCache) DispatchError!CommitRequestsPsos {
    const fc = try qsa_unified.makePoolKPrepFnConstants(RATIO, ug.ROPE_DIM);
    return .{
        .kv_append = try fc_pipeline.compileStaticFc(dev, cache, KV_APPEND_REQUESTS_BUNDLE, &.none),
        .pool_k_tail = try fc_pipeline.compileStaticFc(dev, cache, POOL_K_TAIL_REQUESTS_BUNDLE, &fc),
    };
}

/// Commits the accepted rows of every request: appends K and V, pools the finished blocks and keeps the rest as the
/// new tail. The two launches write different buffers and need no barrier between them.
pub fn encodeCommitRequestsWithPsos(
    enc: *qs.Encoder,
    psos: CommitRequestsPsos,
    spec: CommitRequestsSpec,
) DispatchError!void {
    const facts: op_contract.Facts(CommitRequestsArg) = .init(.{
        .table = spec.table.facts(),
        .acc_lens = spec.acc_lens.facts(),
        .path = spec.path.facts(),
        .k_new = spec.k_new.facts(),
        .v_new = spec.v_new.facts(),
        .k_raw = spec.k_raw.facts(),
        .norm_w = spec.norm_w.facts(),
        .k_pool = spec.k_pool.facts(),
        .v_pool = spec.v_pool.facts(),
        .idx_pool = spec.idx_pool.facts(),
        .raw_tail = spec.raw_tail.facts(),
    });
    const v = try op_contract.validate(&COMMIT_REQUESTS_CONTRACT, .metal, &facts, .{
        .requests = spec.requests,
        .eps = spec.eps,
        .rope_theta = spec.rope_theta,
    });
    const d = v.dims;
    try request_table.write(spec.table, spec.requests);
    const tg = [3]u32{ TG_THREADS, 1, 1 };

    try fc_pipeline.bindChecked(enc, v.ticket(), KV_APPEND_REQUESTS_BUNDLE, psos.kv_append, &.none, TG_THREADS);
    try enc.setTensorReadOnly(spec.k_new, comptime prep.bufSlot(KV_APPEND_ROOT, "k_new"));
    try enc.setTensorReadOnly(spec.v_new, comptime prep.bufSlot(KV_APPEND_ROOT, "v_new"));
    try enc.setTensorReadOnly(spec.table, comptime prep.bufSlot(KV_APPEND_ROOT, "requests"));
    try enc.setTensorReadOnly(spec.acc_lens, comptime prep.bufSlot(KV_APPEND_ROOT, "acc_lens"));
    try enc.setTensorReadOnly(spec.path, comptime prep.bufSlot(KV_APPEND_ROOT, "path"));
    try enc.setTensor(spec.k_pool, comptime prep.bufSlot(KV_APPEND_ROOT, "k_pool"));
    try enc.setTensor(spec.v_pool, comptime prep.bufSlot(KV_APPEND_ROOT, "v_pool"));
    const kv_params: ug.KvAppendRequestsParams = .{ .hkv = HKV, .m_tot = d.m_tot, .kv_cap = d.kv_cap };
    try enc.setValue(ug.KvAppendRequestsParams, &kv_params, comptime prep.paramsSlot(KV_APPEND_ROOT));
    try enc.launchThreadgroups(v.ticket(), .{ d.max_rows, 2 * HKV, d.n_requests }, tg);

    const fc = try qsa_unified.makePoolKPrepFnConstants(RATIO, ug.ROPE_DIM);
    try fc_pipeline.bindChecked(enc, v.ticket(), POOL_K_TAIL_REQUESTS_BUNDLE, psos.pool_k_tail, &fc, TG_THREADS);
    try enc.setTensor(spec.raw_tail, comptime prep.bufSlot(POOL_K_TAIL_ROOT, "raw_tail"));
    try enc.setTensorReadOnly(spec.k_raw, comptime prep.bufSlot(POOL_K_TAIL_ROOT, "k_raw"));
    try enc.setTensorReadOnly(spec.norm_w, comptime prep.bufSlot(POOL_K_TAIL_ROOT, "norm_w"));
    try enc.setTensorReadOnly(spec.table, comptime prep.bufSlot(POOL_K_TAIL_ROOT, "requests"));
    try enc.setTensorReadOnly(spec.acc_lens, comptime prep.bufSlot(POOL_K_TAIL_ROOT, "acc_lens"));
    try enc.setTensorReadOnly(spec.path, comptime prep.bufSlot(POOL_K_TAIL_ROOT, "path"));
    try enc.setTensor(spec.idx_pool, comptime prep.bufSlot(POOL_K_TAIL_ROOT, "k_pool"));
    const pool_params: ug.PoolKPrepWithTailRequestsParams = .{
        .tail_cap = d.tail_cap,
        .pool_cap = d.pool_cap,
        .eps_bits = @bitCast(spec.eps),
        .log2_base_bits = @bitCast(std.math.log2(spec.rope_theta)),
    };
    try enc.setValue(ug.PoolKPrepWithTailRequestsParams, &pool_params, comptime prep.paramsSlot(POOL_K_TAIL_ROOT));
    try enc.launchThreadgroups(v.ticket(), .{ @max(d.max_blocks, 1), d.n_requests, 1 }, tg);
}

pub fn encodeCommitRequests(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: CommitRequestsSpec,
) DispatchError!void {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    return encodeCommitRequestsWithPsos(enc, try prewarmCommitRequests(dev, cache), spec);
}

test "qsa/many_requests: commit refuses pools and step tensors that do not fit" {
    const M: usize = 9;
    const P: usize = 4;
    const Case = struct {
        fn facts() op_contract.Facts(CommitRequestsArg) {
            return .init(.{
                .table = prep.makeFakeFacts(&.{ P, REQUEST_WORDS }, .uint32, 1),
                .acc_lens = prep.makeFakeFacts(&.{P}, .int32, 2),
                .path = prep.makeFakeFacts(&.{M}, .int32, 3),
                .k_new = prep.makeFakeFacts(&.{ 1, HKV, M, HEAD_DIM }, .bfloat16, 4),
                .v_new = prep.makeFakeFacts(&.{ 1, HKV, M, HEAD_DIM }, .bfloat16, 5),
                .k_raw = prep.makeFakeFacts(&.{ M, IDX_DIM }, .bfloat16, 6),
                .norm_w = prep.makeFakeFacts(&.{IDX_DIM}, .bfloat16, 7),
                .k_pool = prep.makeFakeFacts(&.{ P, HKV, 64, HEAD_DIM }, .bfloat16, 8),
                .v_pool = prep.makeFakeFacts(&.{ P, HKV, 64, HEAD_DIM }, .bfloat16, 9),
                .idx_pool = prep.makeFakeFacts(&.{ P, 16, IDX_DIM }, .bfloat16, 10),
                .raw_tail = prep.makeFakeFacts(&.{ P, RATIO, IDX_DIM }, .bfloat16, 11),
            });
        }
        fn check(f: op_contract.Facts(CommitRequestsArg), requests: []const Request) op_contract.Error!CommitRequestsDims {
            const v = try op_contract.validate(&COMMIT_REQUESTS_CONTRACT, .metal, &f, .{
                .requests = requests,
                .eps = 1e-6,
                .rope_theta = 10_000_000.0,
            });
            return v.dims;
        }
    };
    const ok = [_]Request{
        .{ .place = 3, .row0 = 0, .rows = 1, .pos = 0 },
        .{ .place = 1, .row0 = 1, .rows = 8, .pos = 56 },
    };
    const d = try Case.check(Case.facts(), &ok);
    try std.testing.expectEqual(@as(u32, 8), d.max_rows);
    try std.testing.expectEqual(@as(u32, 2), d.max_blocks);
    // Tail 3 and 8 rows finish two blocks, as tail 0 does.
    const tail3 = try Case.check(Case.facts(), &.{.{ .place = 0, .row0 = 0, .rows = 8, .pos = 3 }});
    try std.testing.expectEqual(@as(u32, 2), tail3.max_blocks);
    try std.testing.expectError(error.InvalidShape, Case.check(Case.facts(), &.{.{ .place = 0, .row0 = 0, .rows = 8, .pos = 57 }}));

    const Shape = struct { arg: CommitRequestsArg, shape: []const usize, dtype: qs.DType };
    for ([_]Shape{
        .{ .arg = .table, .shape = &.{ 1, REQUEST_WORDS }, .dtype = .uint32 },
        .{ .arg = .table, .shape = &.{ P, REQUEST_WORDS + 1 }, .dtype = .uint32 },
        .{ .arg = .acc_lens, .shape = &.{1}, .dtype = .int32 },
        .{ .arg = .path, .shape = &.{M - 1}, .dtype = .int32 },
        .{ .arg = .v_new, .shape = &.{ 1, HKV, M + 1, HEAD_DIM }, .dtype = .bfloat16 },
        .{ .arg = .v_pool, .shape = &.{ P, HKV, 63, HEAD_DIM }, .dtype = .bfloat16 },
        .{ .arg = .idx_pool, .shape = &.{ P - 1, 16, IDX_DIM }, .dtype = .bfloat16 },
        .{ .arg = .idx_pool, .shape = &.{ P, 15, IDX_DIM }, .dtype = .bfloat16 }, // the last block has no room
        .{ .arg = .raw_tail, .shape = &.{ P, RATIO - 1, IDX_DIM }, .dtype = .bfloat16 },
    }) |bad| {
        var f = Case.facts();
        f.set(bad.arg, prep.makeFakeFacts(bad.shape, bad.dtype, 20));
        try std.testing.expectError(error.InvalidShape, Case.check(f, &ok));
    }
    for ([_]CommitRequestsArg{ .k_new, .v_new, .k_pool, .v_pool }) |arg| {
        var f = Case.facts();
        var shifted = f.get(arg).?;
        shifted.byte_offset = 8;
        f.set(arg, shifted);
        try std.testing.expectError(error.InvalidShape, Case.check(f, &ok));
    }
}
