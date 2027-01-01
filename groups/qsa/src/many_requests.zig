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

const fusion = @import("quickgroup_fusion");
const graphs = @import("graphs.zig");
const decode = @import("decode.zig");
const score_select = @import("score_select.zig");
const verify_score_decode = @import("verify_score_decode.zig");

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
pub const MAX_ROWS = request_table.MAX_ROWS;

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
    /// The norm scale is `norm_add + norm_w` in F32 (see `prep.PrepIdxQSpec.norm_add`).
    norm_add: f32 = 0.0,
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
pub const CommitRequestsMeta = struct { requests: []const Request, eps: f32, norm_add: f32 = 0.0, rope_theta: f32 };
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

/// `facts` is a pointer to the `Facts` of either contract, `arg` one of its arguments.
fn dimsOf(facts: anytype, comptime arg: anytype, comptime rank: usize) op_contract.Error![rank]u32 {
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
    if (!prep.normAddOk(meta.norm_add)) return error.InvalidShape;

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
        .norm_add = spec.norm_add,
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
        .norm_add = spec.norm_add,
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

// ── Score the blocks of every request and select the best ones ───────────────

pub const SCORE_REQUESTS_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = gen.qsa_score_decode_requests_bf16_metal_fn,
    .msl_source = gen.qsa_score_decode_requests_bf16_metal_msl,
    .math_mode = gen.qsa_score_decode_requests_bf16_metal_math_mode,
};
pub const SELECT_REQUESTS_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = gen.qsa_select_packed_requests_f32_metal_fn,
    .msl_source = gen.qsa_select_packed_requests_f32_metal_msl,
    .math_mode = gen.qsa_select_packed_requests_f32_metal_math_mode,
};
pub const SELECT_LOCAL_REQUESTS_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = gen.qsa_select_split_local_requests_f32_metal_fn,
    .msl_source = gen.qsa_select_split_local_requests_f32_metal_msl,
    .math_mode = gen.qsa_select_split_local_requests_f32_metal_math_mode,
};
pub const SELECT_MERGE_REQUESTS_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = gen.qsa_select_split_merge_requests_f32_metal_fn,
    .msl_source = gen.qsa_select_split_merge_requests_f32_metal_msl,
    .math_mode = gen.qsa_select_split_merge_requests_f32_metal_math_mode,
};
const SCORE_ROOT = graphs.graph_qsa_score_decode_requests_bf16.single;
const SELECT_ROOT = graphs.graph_qsa_select_packed_requests_f32.single;
const SELECT_LOCAL_ROOT = graphs.graph_qsa_select_split_local_requests_f32.single;
const SELECT_MERGE_ROOT = graphs.graph_qsa_select_split_merge_requests_f32.single;
const SELECT_TOPK = graphs.SELECT_F32_T512_K512_D11.topk;
const SELECT_TG = graphs.SELECT_F32_T512_K512_D11.tgs;
const SCORE_TG = verify_score_decode.TG_THREADS;

/// Columns of `ScoreSelectRequestsSpec.local_ids`.
pub const SELECT_LOCAL_IDS: u32 = graphs.SELECT_SPLIT_G * graphs.SELECT_SPLIT_TOPK;

/// The groups for which the split select won on an M5 Ultra: 4 requests with 4 rows each and 65,536 blocks (256K tokens)
/// took 0.79 times the time of one threadgroup per row. With 16 requests of 16,384 blocks or of mixed lengths, 64 rows
/// already keep the GPU busy, and the split was 4 and 5 % slower. Groups between the two are not measured.
pub const SPLIT_MAX_REQUESTS: usize = 4;
pub const SPLIT_MAX_STEP_ROWS: u32 = 16;
/// Blocks of each request.
pub const SPLIT_MIN_BLOCKS: u32 = 65_536;

/// Whether the select of these requests splits each row over several threadgroups; it then needs `local_ids`. The ids
/// are the same either way. For groups of two or more: one request alone is faster on `encodeSelectPackedFc` and
/// `shouldUseSplitSelect`, which split from 16,384 blocks on.
pub fn selectRequestsSplit(requests: []const Request, extra_blocks: []const u32) bool {
    if (requests.len > SPLIT_MAX_REQUESTS) return false;
    var step_rows: u32 = 0;
    for (requests, extra_blocks) |r, extra| {
        const blocks = r.pos / RATIO +| extra;
        step_rows +|= r.rows;
        if (blocks < SPLIT_MIN_BLOCKS or !score_select.shouldUseSplitSelect(.float32, r.rows, blocks, SELECT_TOPK)) return false;
    }
    return step_rows <= SPLIT_MAX_STEP_ROWS;
}

test "qsa/many_requests: only a small group of long requests splits the select" {
    const Group = struct { n: usize, rows: u32, others: u32 = SPLIT_MIN_BLOCKS, blocks: u32, extra: u32 = 0, split: bool };
    for ([_]Group{
        .{ .n = 4, .rows = 4, .blocks = SPLIT_MIN_BLOCKS, .split = true },
        .{ .n = 2, .rows = 1, .blocks = 262_143, .split = true },
        .{ .n = 4, .rows = 4, .blocks = SPLIT_MIN_BLOCKS - 1, .split = false },
        .{ .n = 4, .rows = 4, .blocks = SPLIT_MIN_BLOCKS - 1, .extra = 1, .split = true },
        .{ .n = 5, .rows = 1, .blocks = SPLIT_MIN_BLOCKS, .split = false },
        .{ .n = 3, .rows = 6, .blocks = SPLIT_MIN_BLOCKS, .split = false },
        .{ .n = 4, .rows = 4, .others = 16_384, .blocks = SPLIT_MIN_BLOCKS, .split = false },
        // One request alone belongs on the launches for one request, which split from 16,384 blocks on.
        .{ .n = 1, .rows = 4, .blocks = 16_384, .split = false },
        .{ .n = 1, .rows = 4, .blocks = SPLIT_MIN_BLOCKS, .split = true },
        // The limits of the split for one request still hold.
        .{ .n = 1, .rows = score_select.SELECT_SPLIT_MAX_ROWS + 1, .blocks = SPLIT_MIN_BLOCKS, .split = false },
        .{ .n = 2, .rows = 1, .blocks = score_select.SELECT_SPLIT_MAX_NB + 1, .split = false },
        .{ .n = 16, .rows = 4, .others = 16_384, .blocks = 16_384, .split = false },
    }) |g| {
        var requests: [16]Request = undefined;
        for (&requests, 0..) |*r, i| {
            const at: u32 = @intCast(i);
            r.* = .{ .place = at, .row0 = at * g.rows, .rows = g.rows, .pos = g.others * RATIO };
        }
        requests[g.n - 1].pos = g.blocks * RATIO;
        var extra_blocks: [16]u32 = @splat(0);
        extra_blocks[g.n - 1] = g.extra;
        try std.testing.expectEqual(g.split, selectRequestsSplit(requests[0..g.n], extra_blocks[0..g.n]));
    }
}

pub const ScoreSelectRequestsSpec = struct {
    /// Each request has at least one pooled block, and `SELECT_TOPK` blocks with its new ones.
    requests: []const Request,
    /// Blocks per request that the rows of this step can complete.
    extra_blocks: []const u32,
    /// `[>= requests, REQUEST_WORDS]` u32 and `[>= requests]` u32, host-visible. `encodeScoreRequests` writes `requests`
    /// and `extra_blocks` into them, so they must stay untouched until the command buffer has finished.
    table: Tensor,
    extra_table: Tensor,
    /// `[1, 4, m_tot, 128]` bf16 block queries of the step.
    q: Tensor,
    /// `[m_tot, 128]` bf16 raw block keys of the step.
    k_raw: Tensor,
    /// `[128]` bf16 RMSNorm weight of the block keys.
    norm_w: Tensor,
    /// `[places, pool_cap, 128]` bf16.
    idx_pool: Tensor,
    /// `[places, >= 4, 128]` bf16.
    raw_tail: Tensor,
    /// `[m_tot, max_extra]` i32: the visible new blocks. The entries of a request start at row `row0`; row `r` and new
    /// block `b` have entry `b * rows + r`, as `encodeScoreDecodeExtra` reads them for one request.
    vflags: Tensor,
    /// `[m_tot, max_extra, 4]` i32, in the order of `vflags`: the raw keys of each new block, first the tail, then
    /// the rows of the request.
    gids: Tensor,
    /// `[requests, w_max, nb_max]` f32 scratch. `nb_max` divisible by 4 on 16-byte aligned memory reads faster.
    scores: Tensor,
    /// `[m_tot, SELECT_TOPK]` i32, the blocks of every row in rising order.
    ids: Tensor,
    /// `[m_tot, SELECT_LOCAL_IDS]` i32 scratch, required when `selectRequestsSplit` is true.
    local_ids: ?Tensor = null,
    rope_dims: u32 = 64,
    eps: f32,
    /// The norm scale is `norm_add + norm_w` in F32 (see `prep.PrepIdxQSpec.norm_add`).
    norm_add: f32 = 0.0,
    rope_theta: f32,
};

pub const ScoreSelectRequestsArg = enum(u8) {
    table,
    extra_table,
    q,
    k_raw,
    norm_w,
    idx_pool,
    raw_tail,
    vflags,
    gids,
    scores,
    ids,
    local_ids,
};
pub const ScoreSelectRequestsMeta = struct {
    requests: []const Request,
    extra_blocks: []const u32,
    rope_dims: u32,
    eps: f32,
    norm_add: f32 = 0.0,
    rope_theta: f32,
};
pub const ScoreSelectRequestsDims = struct {
    n_requests: u32,
    m_tot: u32,
    pool_cap: u32,
    tail_cap: u32,
    max_extra: u32,
    w_max: u32,
    nb_max: u32,
    max_rows: u32,
    max_score_tgs: u32,
    split: bool,
};

fn validateScoreSelectRequests(
    facts: *const op_contract.Facts(ScoreSelectRequestsArg),
    meta: ScoreSelectRequestsMeta,
) op_contract.Error!op_contract.Need(ScoreSelectRequestsArg, ScoreSelectRequestsDims) {
    if (meta.rope_dims != 0 and meta.rope_dims != 64) return error.InvalidShape;
    if (!std.math.isFinite(meta.eps) or meta.eps < 0.0) return error.InvalidShape;
    if (!std.math.isFinite(meta.rope_theta) or meta.rope_theta <= 0.0) return error.InvalidShape;
    if (!prep.normAddOk(meta.norm_add)) return error.InvalidShape;
    if (meta.extra_blocks.len != meta.requests.len) return error.InvalidShape;

    const table = try dimsOf(facts, .table, 2);
    const extra_table = try dimsOf(facts, .extra_table, 1);
    const q = try dimsOf(facts, .q, 4);
    const k_raw = try dimsOf(facts, .k_raw, 2);
    const norm_w = try dimsOf(facts, .norm_w, 1);
    const idx_pool = try dimsOf(facts, .idx_pool, 3);
    const raw_tail = try dimsOf(facts, .raw_tail, 3);
    const vflags = try dimsOf(facts, .vflags, 2);
    const gids = try dimsOf(facts, .gids, 3);
    const scores = try dimsOf(facts, .scores, 3);
    const ids = try dimsOf(facts, .ids, 2);

    const m_tot = k_raw[0];
    const places = idx_pool[0];
    const pool_cap = idx_pool[1];
    const max_extra = vflags[1];
    const w_max = scores[1];
    const nb_max = scores[2];
    if (!std.mem.eql(u32, &q, &.{ 1, graphs.IDX_HEADS, m_tot, IDX_DIM })) return error.InvalidShape;
    if (k_raw[1] != IDX_DIM or norm_w[0] != IDX_DIM or idx_pool[2] != IDX_DIM) return error.InvalidShape;
    if (raw_tail[0] != places or raw_tail[1] < RATIO or raw_tail[2] != IDX_DIM) return error.InvalidShape;
    if (vflags[0] != m_tot or max_extra > verify_score_decode.MAX_N_EXTRA) return error.InvalidShape;
    if (!std.mem.eql(u32, &gids, &.{ m_tot, max_extra, RATIO })) return error.InvalidShape;
    if (!std.mem.eql(u32, &ids, &.{ m_tot, SELECT_TOPK })) return error.InvalidShape;

    try request_table.check(meta.requests, .{
        .m_tot = m_tot,
        .places = places,
        .cap = pool_cap *| RATIO +| (RATIO - 1),
    });
    const n = meta.requests.len;
    if (table[0] < n or table[1] != REQUEST_WORDS or extra_table[0] < n or scores[0] < n) return error.InvalidShape;
    var max_rows: u32 = 0;
    var max_score_tgs: u32 = 0;
    for (meta.requests, meta.extra_blocks) |r, extra| {
        const nb_hist = r.pos / RATIO;
        if (nb_hist == 0 or nb_hist > verify_score_decode.MAX_NB_HIST) return error.InvalidShape;
        if (r.rows > verify_score_decode.MAX_N_Q or r.rows > w_max) return error.InvalidShape;
        if (extra > max_extra or extra > (r.pos % RATIO + r.rows) / RATIO) return error.InvalidShape;
        if (nb_hist + extra < SELECT_TOPK or nb_hist + extra > nb_max) return error.InvalidShape;
        max_rows = @max(max_rows, r.rows);
        max_score_tgs = @max(max_score_tgs, prep.ceilDiv(nb_hist, 16) + extra);
    }
    const split = selectRequestsSplit(meta.requests, meta.extra_blocks);
    if (facts.get(.local_ids) != null) {
        if (!std.mem.eql(u32, &try dimsOf(facts, .local_ids, 2), &.{ m_tot, SELECT_LOCAL_IDS })) return error.InvalidShape;
    } else if (split) return error.InvalidShape;

    return .{
        .dims = .{
            .n_requests = @intCast(n),
            .m_tot = m_tot,
            .pool_cap = pool_cap,
            .tail_cap = raw_tail[1],
            .max_extra = max_extra,
            .w_max = w_max,
            .nb_max = nb_max,
            .max_rows = max_rows,
            .max_score_tgs = max_score_tgs,
            .split = split,
        },
        .elems = .init(.{
            .table = try elemsOf(&table),
            .extra_table = extra_table[0],
            .q = try elemsOf(&q),
            .k_raw = try elemsOf(&k_raw),
            .norm_w = norm_w[0],
            .idx_pool = try elemsOf(&idx_pool),
            .raw_tail = try elemsOf(&raw_tail),
            .vflags = try elemsOf(&vflags),
            .gids = try elemsOf(&gids),
            .scores = try elemsOf(&scores),
            .ids = try elemsOf(&ids),
            .local_ids = try op_contract.checkedMulU64(m_tot, SELECT_LOCAL_IDS),
        }),
    };
}

pub const SCORE_SELECT_REQUESTS_CONTRACT: op_contract.OpContract(ScoreSelectRequestsArg, Route, ScoreSelectRequestsMeta, ScoreSelectRequestsDims) = .{
    .args = .init(.{
        .table = argSpec(.buffer_ro, 2, .uint32),
        .extra_table = argSpec(.buffer_ro, 1, .uint32),
        .q = argSpec(.buffer_ro, 4, .bfloat16),
        .k_raw = argSpec(.buffer_ro, 2, .bfloat16),
        .norm_w = argSpec(.buffer_ro, 1, .bfloat16),
        .idx_pool = argSpec(.buffer_ro, 3, .bfloat16),
        .raw_tail = argSpec(.buffer_ro, 3, .bfloat16),
        .vflags = argSpec(.buffer_ro, 2, .int32),
        .gids = argSpec(.buffer_ro, 3, .int32),
        .scores = argSpec(.buffer_rw, 3, .float32),
        .ids = argSpec(.buffer_wo, 2, .int32),
        .local_ids = blk: {
            var a = argSpec(.buffer_rw, 2, .int32);
            a.required = false;
            break :blk a;
        },
    }),
    .kernels = .init(.{ .metal = &.{
        SCORE_REQUESTS_BUNDLE.fn_name_z,
        SELECT_REQUESTS_BUNDLE.fn_name_z,
        SELECT_LOCAL_REQUESTS_BUNDLE.fn_name_z,
        SELECT_MERGE_REQUESTS_BUNDLE.fn_name_z,
    } }),
    .dims = validateScoreSelectRequests,
};

pub const ScoreSelectRequestsPsos = struct {
    score: qs.Pipeline,
    select: qs.Pipeline,
    /// The two stages of the select with several threadgroups per row.
    select_local: qs.Pipeline,
    select_merge: qs.Pipeline,
};

pub fn selectFnConstants() qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .{};
    try fusion.params.putFnConst(SELECT_ROOT, "ratio", &fc, RATIO);
    return fc;
}

pub fn prewarmScoreSelectRequests(dev: qs.Device, cache: *qs.PipelineCache) DispatchError!ScoreSelectRequestsPsos {
    const fc = try selectFnConstants();
    return .{
        .score = try fc_pipeline.compileStaticFc(dev, cache, SCORE_REQUESTS_BUNDLE, &.none),
        .select = try fc_pipeline.compileStaticFc(dev, cache, SELECT_REQUESTS_BUNDLE, &fc),
        .select_local = try fc_pipeline.compileStaticFc(dev, cache, SELECT_LOCAL_REQUESTS_BUNDLE, &.none),
        .select_merge = try fc_pipeline.compileStaticFc(dev, cache, SELECT_MERGE_REQUESTS_BUNDLE, &.none),
    };
}

fn validatedScoreSelect(spec: ScoreSelectRequestsSpec) DispatchError!op_contract.Validated(Route, ScoreSelectRequestsDims) {
    const facts: op_contract.Facts(ScoreSelectRequestsArg) = .init(.{
        .table = spec.table.facts(),
        .extra_table = spec.extra_table.facts(),
        .q = spec.q.facts(),
        .k_raw = spec.k_raw.facts(),
        .norm_w = spec.norm_w.facts(),
        .idx_pool = spec.idx_pool.facts(),
        .raw_tail = spec.raw_tail.facts(),
        .vflags = spec.vflags.facts(),
        .gids = spec.gids.facts(),
        .scores = spec.scores.facts(),
        .ids = spec.ids.facts(),
        .local_ids = if (spec.local_ids) |t| t.facts() else null,
    });
    return op_contract.validate(&SCORE_SELECT_REQUESTS_CONTRACT, .metal, &facts, .{
        .requests = spec.requests,
        .extra_blocks = spec.extra_blocks,
        .rope_dims = spec.rope_dims,
        .eps = spec.eps,
        .norm_add = spec.norm_add,
        .rope_theta = spec.rope_theta,
    });
}

fn writeRequests(table: Tensor, extra_table: Tensor, requests: []const Request, extra_blocks: []const u32) error{InvalidShape}!void {
    const extra_words = extra_table.hostSlice(u32) orelse return error.InvalidShape;
    try request_table.write(table, requests);
    @memcpy(extra_words[0..extra_blocks.len], extra_blocks);
}

/// Scores the pooled blocks and the new blocks of every request. Columns of `scores` past the blocks of a request keep
/// their old values. The caller puts a buffer barrier after the launches of the same encoder that write `q`, `k_raw`,
/// `idx_pool` or `raw_tail`.
pub fn encodeScoreRequestsWithPso(enc: *qs.Encoder, pso: qs.Pipeline, spec: ScoreSelectRequestsSpec) DispatchError!void {
    const v = try validatedScoreSelect(spec);
    const d = v.dims;
    try writeRequests(spec.table, spec.extra_table, spec.requests, spec.extra_blocks);

    try fc_pipeline.bindChecked(enc, v.ticket(), SCORE_REQUESTS_BUNDLE, pso, &.none, SCORE_TG);
    try enc.setTensorReadOnly(spec.q, comptime prep.bufSlot(SCORE_ROOT, "q"));
    try enc.setTensorReadOnly(spec.idx_pool, comptime prep.bufSlot(SCORE_ROOT, "pool"));
    try enc.setTensorReadOnly(spec.raw_tail, comptime prep.bufSlot(SCORE_ROOT, "tail"));
    try enc.setTensorReadOnly(spec.k_raw, comptime prep.bufSlot(SCORE_ROOT, "kraw"));
    try enc.setTensorReadOnly(spec.norm_w, comptime prep.bufSlot(SCORE_ROOT, "knorm"));
    try enc.setTensorReadOnly(spec.gids, comptime prep.bufSlot(SCORE_ROOT, "gids"));
    try enc.setTensorReadOnly(spec.vflags, comptime prep.bufSlot(SCORE_ROOT, "vflags"));
    try enc.setTensorReadOnly(spec.table, comptime prep.bufSlot(SCORE_ROOT, "requests"));
    try enc.setTensorReadOnly(spec.extra_table, comptime prep.bufSlot(SCORE_ROOT, "extra_blocks"));
    try enc.setTensor(spec.scores, comptime prep.bufSlot(SCORE_ROOT, "out"));
    const p: graphs.ScoreDecodeRequestsParams = .{
        .m_tot = d.m_tot,
        .w_max = d.w_max,
        .nb_max = d.nb_max,
        .pool_cap = d.pool_cap,
        .tail_cap = d.tail_cap,
        .max_extra = d.max_extra,
        .rope_dims = spec.rope_dims,
        .rope_theta_bits = @bitCast(spec.rope_theta),
        .eps_bits = @bitCast(spec.eps),
        .norm_add = spec.norm_add,
    };
    try enc.setValue(graphs.ScoreDecodeRequestsParams, &p, comptime prep.paramsSlot(SCORE_ROOT));
    try enc.launchThreadgroups(v.ticket(), .{ d.max_score_tgs, d.n_requests, 1 }, .{ SCORE_TG, 1, 1 });
}

/// Selects the best blocks of every row from the scores of `encodeScoreRequestsWithPso` with the same `spec`. The caller
/// puts a buffer barrier between the two. A group for which `selectRequestsSplit` is true runs in two launches.
pub fn encodeSelectRequestsWithPsos(enc: *qs.Encoder, psos: ScoreSelectRequestsPsos, spec: ScoreSelectRequestsSpec) DispatchError!void {
    const v = try validatedScoreSelect(spec);
    const d = v.dims;
    if (d.split) {
        const local_ids = spec.local_ids orelse return error.InvalidShape;
        const local_tg = graphs.SELECT_SPLIT_LOCAL_TGS;
        try fc_pipeline.bindChecked(enc, v.ticket(), SELECT_LOCAL_REQUESTS_BUNDLE, psos.select_local, &.none, local_tg);
        try enc.setTensorReadOnly(spec.scores, comptime prep.bufSlot(SELECT_LOCAL_ROOT, "scores"));
        try enc.setTensorReadOnly(spec.table, comptime prep.bufSlot(SELECT_LOCAL_ROOT, "requests"));
        try enc.setTensorReadOnly(spec.extra_table, comptime prep.bufSlot(SELECT_LOCAL_ROOT, "extra_blocks"));
        try enc.setTensor(local_ids, comptime prep.bufSlot(SELECT_LOCAL_ROOT, "local_ids"));
        const local_params: graphs.SelectSplitLocalRequestsParams = .{ .w_max = d.w_max, .nb_max = d.nb_max, .ratio = RATIO };
        try enc.setValue(graphs.SelectSplitLocalRequestsParams, &local_params, comptime prep.paramsSlot(SELECT_LOCAL_ROOT));
        try enc.launchThreadgroups(v.ticket(), .{ graphs.SELECT_SPLIT_G, d.max_rows, d.n_requests }, .{ local_tg, 1, 1 });
        enc.memoryBarrierBuffers();

        const merge_tg = graphs.SELECT_SPLIT_MERGE_TGS;
        try fc_pipeline.bindChecked(enc, v.ticket(), SELECT_MERGE_REQUESTS_BUNDLE, psos.select_merge, &.none, merge_tg);
        try enc.setTensorReadOnly(spec.scores, comptime prep.bufSlot(SELECT_MERGE_ROOT, "scores"));
        try enc.setTensorReadOnly(local_ids, comptime prep.bufSlot(SELECT_MERGE_ROOT, "local_ids"));
        try enc.setTensorReadOnly(spec.table, comptime prep.bufSlot(SELECT_MERGE_ROOT, "requests"));
        try enc.setTensor(spec.ids, comptime prep.bufSlot(SELECT_MERGE_ROOT, "ids"));
        const merge_params: graphs.SelectSplitMergeRequestsParams = .{ .w_max = d.w_max, .nb_max = d.nb_max };
        try enc.setValue(graphs.SelectSplitMergeRequestsParams, &merge_params, comptime prep.paramsSlot(SELECT_MERGE_ROOT));
        return enc.launchThreadgroups(v.ticket(), .{ 1, d.max_rows, d.n_requests }, .{ merge_tg, 1, 1 });
    }
    const fc = try selectFnConstants();
    try fc_pipeline.bindChecked(enc, v.ticket(), SELECT_REQUESTS_BUNDLE, psos.select, &fc, SELECT_TG);
    try enc.setTensorReadOnly(spec.scores, comptime prep.bufSlot(SELECT_ROOT, "scores"));
    try enc.setTensorReadOnly(spec.table, comptime prep.bufSlot(SELECT_ROOT, "requests"));
    try enc.setTensorReadOnly(spec.extra_table, comptime prep.bufSlot(SELECT_ROOT, "extra_blocks"));
    try enc.setTensor(spec.ids, comptime prep.bufSlot(SELECT_ROOT, "ids"));
    const p: graphs.SelectPackedRequestsParams = .{ .w_max = d.w_max, .nb_max = d.nb_max, .ratio = RATIO };
    try enc.setValue(graphs.SelectPackedRequestsParams, &p, comptime prep.paramsSlot(SELECT_ROOT));
    try enc.launchThreadgroups(v.ticket(), .{ 1, d.max_rows, d.n_requests }, .{ SELECT_TG, 1, 1 });
}

// ── Attention of every row over its request's history and the step's own rows ─

pub const ATTENTION_REQUESTS_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = gen.qsa_decode_parts_requests_bf16_metal_fn,
    .msl_source = gen.qsa_decode_parts_requests_bf16_metal_msl,
    .math_mode = gen.qsa_decode_parts_requests_bf16_metal_math_mode,
};
const ATTENTION_ROOT = graphs.graph_qsa_decode_parts_requests_bf16.single;
const ATTENTION_TG = graphs.GQA_SERVED * prep.SIMD_WIDTH;
const N_SPLITS = graphs.DECODE_NS_65;
const HQ = HKV * graphs.GQA_SERVED;

pub const AttentionRequestsSpec = struct {
    /// Each request has 1 to 8 rows and at least `SELECT_TOPK` blocks with its new ones.
    requests: []const Request,
    extra_blocks: []const u32,
    /// As in `ScoreSelectRequestsSpec`; this encoder writes them too.
    table: Tensor,
    extra_table: Tensor,
    /// `[1, 16, m_tot, 256]` bf16 queries, 16-byte aligned.
    q: Tensor,
    /// `[1, 2, m_tot, 256]` bf16 K and V of the step, 16-byte aligned.
    k_new: Tensor,
    v_new: Tensor,
    /// `[places, 2, kv_cap, 256]` bf16, 16-byte aligned. A place is a multiple of 512 values, so every place keeps the
    /// alignment of the pool, and the kernel only looks at the start of the pool before it loads vectors.
    k_pool: Tensor,
    v_pool: Tensor,
    /// `[m_tot, SELECT_TOPK]` i32 from the select.
    ids: Tensor,
    /// `[m_tot]` u32: bit `j` of a row is set when it sees row `j` of its request. A row sees itself, and a row it sees
    /// has a lower number.
    ancestors: Tensor,
    /// `[m_tot, 16, 65, 256]` and `[m_tot, 16, 65, 2]` f32, the parts that `encodeDecodeMergeGate` merges.
    pacc: Tensor,
    pml: Tensor,
    scale: f32,
};

pub const AttentionRequestsArg = enum(u8) { table, extra_table, q, k_new, v_new, k_pool, v_pool, ids, ancestors, pacc, pml };
pub const AttentionRequestsMeta = struct { requests: []const Request, extra_blocks: []const u32, scale: f32 };
pub const AttentionRequestsDims = struct { n_requests: u32, m_tot: u32, kv_cap: u32, place_stride: u32 };

fn validateAttentionRequests(
    facts: *const op_contract.Facts(AttentionRequestsArg),
    meta: AttentionRequestsMeta,
) op_contract.Error!op_contract.Need(AttentionRequestsArg, AttentionRequestsDims) {
    if (!std.math.isFinite(meta.scale) or meta.scale <= 0.0) return error.InvalidShape;
    if (meta.extra_blocks.len != meta.requests.len) return error.InvalidShape;

    const table = try dimsOf(facts, .table, 2);
    const extra_table = try dimsOf(facts, .extra_table, 1);
    const q = try dimsOf(facts, .q, 4);
    const k_new = try dimsOf(facts, .k_new, 4);
    const v_new = try dimsOf(facts, .v_new, 4);
    const k_pool = try dimsOf(facts, .k_pool, 4);
    const v_pool = try dimsOf(facts, .v_pool, 4);
    const ids = try dimsOf(facts, .ids, 2);
    const ancestors = try dimsOf(facts, .ancestors, 1);
    const pacc = try dimsOf(facts, .pacc, 4);
    const pml = try dimsOf(facts, .pml, 4);

    const m_tot = q[2];
    const kv_cap = k_pool[2];
    if (!std.mem.eql(u32, &q, &.{ 1, HQ, m_tot, HEAD_DIM })) return error.InvalidShape;
    if (!std.mem.eql(u32, &k_new, &.{ 1, HKV, m_tot, HEAD_DIM }) or !std.mem.eql(u32, &v_new, &k_new)) return error.InvalidShape;
    if (k_pool[1] != HKV or k_pool[3] != HEAD_DIM or !std.mem.eql(u32, &v_pool, &k_pool)) return error.InvalidShape;
    if (!std.mem.eql(u32, &ids, &.{ m_tot, SELECT_TOPK }) or ancestors[0] != m_tot) return error.InvalidShape;
    if (!std.mem.eql(u32, &pacc, &.{ m_tot, HQ, N_SPLITS, HEAD_DIM })) return error.InvalidShape;
    if (!std.mem.eql(u32, &pml, &.{ m_tot, HQ, N_SPLITS, 2 })) return error.InvalidShape;
    const place_stride = std.math.mul(u32, HKV * HEAD_DIM, kv_cap) catch return error.InvalidShape;

    try request_table.check(meta.requests, .{ .m_tot = m_tot, .places = k_pool[0], .cap = kv_cap });
    const n = meta.requests.len;
    if (table[0] < n or table[1] != REQUEST_WORDS or extra_table[0] < n) return error.InvalidShape;
    for (meta.requests, meta.extra_blocks) |r, extra| {
        // The limits of one request alone.
        const blocks = std.math.add(u32, r.pos / RATIO, extra) catch return error.InvalidShape;
        _ = try decode.QsaDecodeTreeSplitPlan.init(r.pos, r.rows, r.rows, blocks, true, SELECT_TOPK, RATIO);
    }
    for ([_]AttentionRequestsArg{ .q, .k_new, .v_new, .k_pool, .v_pool, .pacc }) |arg| {
        if (!op_contract.isByteOffsetAligned(facts.get(arg).?, 16)) return error.InvalidShape;
    }
    return .{
        .dims = .{ .n_requests = @intCast(n), .m_tot = m_tot, .kv_cap = kv_cap, .place_stride = place_stride },
        .elems = .init(.{
            .table = try elemsOf(&table),
            .extra_table = extra_table[0],
            .q = try elemsOf(&q),
            .k_new = try elemsOf(&k_new),
            .v_new = try elemsOf(&v_new),
            .k_pool = try elemsOf(&k_pool),
            .v_pool = try elemsOf(&v_pool),
            .ids = try elemsOf(&ids),
            .ancestors = ancestors[0],
            .pacc = try elemsOf(&pacc),
            .pml = try elemsOf(&pml),
        }),
    };
}

pub const ATTENTION_REQUESTS_CONTRACT: op_contract.OpContract(AttentionRequestsArg, Route, AttentionRequestsMeta, AttentionRequestsDims) = .{
    .args = .init(.{
        .table = argSpec(.buffer_ro, 2, .uint32),
        .extra_table = argSpec(.buffer_ro, 1, .uint32),
        .q = argSpec(.buffer_ro, 4, .bfloat16),
        .k_new = argSpec(.buffer_ro, 4, .bfloat16),
        .v_new = argSpec(.buffer_ro, 4, .bfloat16),
        .k_pool = argSpec(.buffer_ro, 4, .bfloat16),
        .v_pool = argSpec(.buffer_ro, 4, .bfloat16),
        .ids = argSpec(.buffer_ro, 2, .int32),
        .ancestors = argSpec(.buffer_ro, 1, .uint32),
        .pacc = argSpec(.buffer_wo, 4, .float32),
        .pml = argSpec(.buffer_wo, 4, .float32),
    }),
    .kernels = .init(.{ .metal = &.{ATTENTION_REQUESTS_BUNDLE.fn_name_z} }),
    .dims = validateAttentionRequests,
};

pub fn prewarmAttentionRequests(dev: qs.Device, cache: *qs.PipelineCache) DispatchError!qs.Pipeline {
    return fc_pipeline.compileStaticFc(dev, cache, ATTENTION_REQUESTS_BUNDLE, &.none);
}

/// Attends every row to the blocks in `ids`, the unpooled tail of its request and the rows it sees in this step. The
/// caller puts a buffer barrier before it, when launches of the same encoder write its inputs, and another one before
/// `encodeDecodeMergeGateWithPso` with `many_requests`, which turns the parts into the output. Parts of rows that belong
/// to no request keep their old values.
pub fn encodeAttentionRequestsWithPso(enc: *qs.Encoder, pso: qs.Pipeline, spec: AttentionRequestsSpec) DispatchError!void {
    const facts: op_contract.Facts(AttentionRequestsArg) = .init(.{
        .table = spec.table.facts(),
        .extra_table = spec.extra_table.facts(),
        .q = spec.q.facts(),
        .k_new = spec.k_new.facts(),
        .v_new = spec.v_new.facts(),
        .k_pool = spec.k_pool.facts(),
        .v_pool = spec.v_pool.facts(),
        .ids = spec.ids.facts(),
        .ancestors = spec.ancestors.facts(),
        .pacc = spec.pacc.facts(),
        .pml = spec.pml.facts(),
    });
    const v = try op_contract.validate(&ATTENTION_REQUESTS_CONTRACT, .metal, &facts, .{
        .requests = spec.requests,
        .extra_blocks = spec.extra_blocks,
        .scale = spec.scale,
    });
    const d = v.dims;
    try writeRequests(spec.table, spec.extra_table, spec.requests, spec.extra_blocks);

    try fc_pipeline.bindChecked(enc, v.ticket(), ATTENTION_REQUESTS_BUNDLE, pso, &.none, ATTENTION_TG);
    try enc.setTensorReadOnly(spec.q, comptime prep.bufSlot(ATTENTION_ROOT, "q"));
    try enc.setTensorReadOnly(spec.k_pool, comptime prep.bufSlot(ATTENTION_ROOT, "k"));
    try enc.setTensorReadOnly(spec.v_pool, comptime prep.bufSlot(ATTENTION_ROOT, "v"));
    try enc.setTensorReadOnly(spec.k_new, comptime prep.bufSlot(ATTENTION_ROOT, "nk"));
    try enc.setTensorReadOnly(spec.v_new, comptime prep.bufSlot(ATTENTION_ROOT, "nv"));
    try enc.setTensorReadOnly(spec.ids, comptime prep.bufSlot(ATTENTION_ROOT, "blocks"));
    try enc.setTensorReadOnly(spec.ancestors, comptime prep.bufSlot(ATTENTION_ROOT, "ancb"));
    try enc.setTensorReadOnly(spec.table, comptime prep.bufSlot(ATTENTION_ROOT, "requests"));
    try enc.setTensorReadOnly(spec.extra_table, comptime prep.bufSlot(ATTENTION_ROOT, "extra_blocks"));
    try enc.setTensor(spec.pacc, comptime prep.bufSlot(ATTENTION_ROOT, "pacc"));
    try enc.setTensor(spec.pml, comptime prep.bufSlot(ATTENTION_ROOT, "pml"));
    const kv_stride = d.kv_cap * HEAD_DIM;
    const step_stride = d.m_tot * HEAD_DIM;
    const p: graphs.DecodePartsRequestsParams = .{
        .ratio = RATIO,
        .n_requests = d.n_requests,
        .kb = SELECT_TOPK,
        .scale = spec.scale,
        .ns = N_SPLITS,
        .m_rows = d.m_tot,
        .hq = HQ,
        .bl_s1 = SELECT_TOPK,
        .bl_s2 = 1,
        .q_s1 = step_stride,
        .q_s2 = HEAD_DIM,
        .q_s3 = 1,
        .k_s0 = d.place_stride,
        .k_s1 = kv_stride,
        .k_s2 = HEAD_DIM,
        .k_s3 = 1,
        .v_s0 = d.place_stride,
        .v_s1 = kv_stride,
        .v_s2 = HEAD_DIM,
        .v_s3 = 1,
        .nk_s1 = step_stride,
        .nk_s2 = HEAD_DIM,
        .nk_s3 = 1,
        .nv_s1 = step_stride,
        .nv_s2 = HEAD_DIM,
        .nv_s3 = 1,
    };
    try enc.setValue(graphs.DecodePartsRequestsParams, &p, comptime prep.paramsSlot(ATTENTION_ROOT));
    try enc.launchThreadgroups(v.ticket(), .{ N_SPLITS, HKV, d.m_tot }, .{ ATTENTION_TG, 1, 1 });
}

test "qsa/many_requests: attention refuses requests and tensors that do not fit" {
    const M: usize = 9;
    const P: usize = 4;
    const CAP: usize = 2100;
    const Case = struct {
        fn facts() op_contract.Facts(AttentionRequestsArg) {
            return .init(.{
                .table = prep.makeFakeFacts(&.{ P, REQUEST_WORDS }, .uint32, 1),
                .extra_table = prep.makeFakeFacts(&.{P}, .uint32, 2),
                .q = prep.makeFakeFacts(&.{ 1, HQ, M, HEAD_DIM }, .bfloat16, 3),
                .k_new = prep.makeFakeFacts(&.{ 1, HKV, M, HEAD_DIM }, .bfloat16, 4),
                .v_new = prep.makeFakeFacts(&.{ 1, HKV, M, HEAD_DIM }, .bfloat16, 5),
                .k_pool = prep.makeFakeFacts(&.{ P, HKV, CAP, HEAD_DIM }, .bfloat16, 6),
                .v_pool = prep.makeFakeFacts(&.{ P, HKV, CAP, HEAD_DIM }, .bfloat16, 7),
                .ids = prep.makeFakeFacts(&.{ M, SELECT_TOPK }, .int32, 8),
                .ancestors = prep.makeFakeFacts(&.{M}, .uint32, 9),
                .pacc = prep.makeFakeFacts(&.{ M, HQ, N_SPLITS, HEAD_DIM }, .float32, 10),
                .pml = prep.makeFakeFacts(&.{ M, HQ, N_SPLITS, 2 }, .float32, 11),
            });
        }
        fn check(f: op_contract.Facts(AttentionRequestsArg), requests: []const Request, extra_blocks: []const u32, scale: f32) op_contract.Error!AttentionRequestsDims {
            const v = try op_contract.validate(&ATTENTION_REQUESTS_CONTRACT, .metal, &f, .{ .requests = requests, .extra_blocks = extra_blocks, .scale = scale });
            return v.dims;
        }
    };
    const ok = [_]Request{
        .{ .place = 3, .row0 = 0, .rows = 1, .pos = 512 * 4 },
        .{ .place = 1, .row0 = 1, .rows = 8, .pos = 522 * 4 + 3 },
    };
    const d = try Case.check(Case.facts(), &ok, &.{ 0, 2 }, 0.0625);
    try std.testing.expectEqual(@as(u32, 2 * CAP * HEAD_DIM), d.place_stride);

    const Bad = struct { rows: u32 = 1, pos: u32, extra: u32 = 0 };
    for ([_]Bad{
        .{ .pos = 511 * 4 }, // fewer blocks than the select returns
        .{ .pos = 520 * 4, .extra = 1 }, // one row completes no block
        .{ .rows = 9, .pos = 520 * 4 }, // more rows than one request alone may have
        .{ .rows = 8, .pos = 2093 }, // past the place
    }) |bad| {
        try std.testing.expectError(error.InvalidShape, Case.check(Case.facts(), &.{.{ .place = 0, .row0 = 0, .rows = bad.rows, .pos = bad.pos }}, &.{bad.extra}, 0.0625));
    }
    try std.testing.expectError(error.InvalidShape, Case.check(Case.facts(), &ok, &.{0}, 0.0625));
    try std.testing.expectError(error.InvalidShape, Case.check(Case.facts(), &ok, &.{ 0, 2 }, std.math.nan(f32)));

    const Shape = struct { arg: AttentionRequestsArg, shape: []const usize, dtype: qs.DType };
    for ([_]Shape{
        .{ .arg = .table, .shape = &.{ 1, REQUEST_WORDS }, .dtype = .uint32 },
        .{ .arg = .extra_table, .shape = &.{1}, .dtype = .uint32 },
        .{ .arg = .k_new, .shape = &.{ 1, HKV, M + 1, HEAD_DIM }, .dtype = .bfloat16 },
        .{ .arg = .v_new, .shape = &.{ 1, HKV, M + 1, HEAD_DIM }, .dtype = .bfloat16 },
        .{ .arg = .v_pool, .shape = &.{ P, HKV, CAP - 1, HEAD_DIM }, .dtype = .bfloat16 },
        .{ .arg = .ids, .shape = &.{ M, SELECT_TOPK - 1 }, .dtype = .int32 },
        .{ .arg = .ancestors, .shape = &.{M - 1}, .dtype = .uint32 },
        .{ .arg = .pacc, .shape = &.{ M, HQ, N_SPLITS - 1, HEAD_DIM }, .dtype = .float32 },
        .{ .arg = .pml, .shape = &.{ M - 1, HQ, N_SPLITS, 2 }, .dtype = .float32 },
    }) |bad| {
        var f = Case.facts();
        f.set(bad.arg, prep.makeFakeFacts(bad.shape, bad.dtype, 20));
        try std.testing.expectError(error.InvalidShape, Case.check(f, &ok, &.{ 0, 2 }, 0.0625));
    }
    for ([_]AttentionRequestsArg{ .q, .k_new, .v_new, .k_pool, .v_pool, .pacc }) |arg| {
        var f = Case.facts();
        var shifted = f.get(arg).?;
        shifted.byte_offset = 8;
        f.set(arg, shifted);
        try std.testing.expectError(error.InvalidShape, Case.check(f, &ok, &.{ 0, 2 }, 0.0625));
    }
}

test "qsa/many_requests: score and select refuse requests and tensors that do not fit" {
    const M: usize = 9;
    const P: usize = 4;
    const E: usize = 2;
    const CAP: usize = 700;
    const NB: usize = 700;
    const Case = struct {
        fn facts() op_contract.Facts(ScoreSelectRequestsArg) {
            return .init(.{
                .table = prep.makeFakeFacts(&.{ P, REQUEST_WORDS }, .uint32, 1),
                .extra_table = prep.makeFakeFacts(&.{P}, .uint32, 2),
                .q = prep.makeFakeFacts(&.{ 1, 4, M, IDX_DIM }, .bfloat16, 3),
                .k_raw = prep.makeFakeFacts(&.{ M, IDX_DIM }, .bfloat16, 4),
                .norm_w = prep.makeFakeFacts(&.{IDX_DIM}, .bfloat16, 5),
                .idx_pool = prep.makeFakeFacts(&.{ P, CAP, IDX_DIM }, .bfloat16, 6),
                .raw_tail = prep.makeFakeFacts(&.{ P, RATIO, IDX_DIM }, .bfloat16, 7),
                .vflags = prep.makeFakeFacts(&.{ M, E }, .int32, 8),
                .gids = prep.makeFakeFacts(&.{ M, E, RATIO }, .int32, 9),
                .scores = prep.makeFakeFacts(&.{ P, 8, NB }, .float32, 10),
                .ids = prep.makeFakeFacts(&.{ M, SELECT_TOPK }, .int32, 11),
                .local_ids = null,
            });
        }
        fn check(f: op_contract.Facts(ScoreSelectRequestsArg), requests: []const Request, extra_blocks: []const u32) op_contract.Error!ScoreSelectRequestsDims {
            const v = try op_contract.validate(&SCORE_SELECT_REQUESTS_CONTRACT, .metal, &f, .{
                .requests = requests,
                .extra_blocks = extra_blocks,
                .rope_dims = 64,
                .eps = 1e-6,
                .rope_theta = 10_000_000.0,
            });
            return v.dims;
        }
    };
    const ok = [_]Request{
        .{ .place = 3, .row0 = 0, .rows = 1, .pos = 512 * 4 },
        .{ .place = 1, .row0 = 1, .rows = 8, .pos = 690 * 4 + 3 },
    };
    const d = try Case.check(Case.facts(), &ok, &.{ 0, 2 });
    try std.testing.expectEqual(@as(u32, 8), d.max_rows);
    try std.testing.expectEqual(@as(u32, 44 + 2), d.max_score_tgs);
    const base = Case.facts();
    for ([_]f32{ 0.5, -1.0, std.math.nan(f32) }) |bad_add| {
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&SCORE_SELECT_REQUESTS_CONTRACT, .metal, &base, .{
            .requests = &ok,
            .extra_blocks = &.{ 0, 2 },
            .rope_dims = 64,
            .eps = 1e-6,
            .norm_add = bad_add,
            .rope_theta = 10_000_000.0,
        }));
    }

    const Bad = struct { rows: u32 = 1, pos: u32, extra: u32 = 0 };
    for ([_]Bad{
        .{ .pos = 3 }, // no pooled block
        .{ .pos = 511 * 4 }, // fewer blocks than the select returns
        .{ .pos = 600 * 4, .extra = 1 }, // one row completes no block
        .{ .pos = 600 * 4 + 3, .extra = 2 },
        .{ .rows = 9, .pos = 600 * 4 }, // more rows than `w_max`
        .{ .rows = 9, .pos = 600 * 4 + 3, .extra = 3 }, // more than `max_extra`
        .{ .rows = 8, .pos = 699 * 4, .extra = 2 }, // past `nb_max` and past the place
    }) |bad| {
        try std.testing.expectError(error.InvalidShape, Case.check(Case.facts(), &.{.{ .place = 0, .row0 = 0, .rows = bad.rows, .pos = bad.pos }}, &.{bad.extra}));
    }
    try std.testing.expectError(error.InvalidShape, Case.check(Case.facts(), &ok, &.{0}));

    const Shape = struct { arg: ScoreSelectRequestsArg, shape: []const usize, dtype: qs.DType };
    for ([_]Shape{
        .{ .arg = .extra_table, .shape = &.{1}, .dtype = .uint32 },
        .{ .arg = .q, .shape = &.{ 1, 4, M + 1, IDX_DIM }, .dtype = .bfloat16 },
        .{ .arg = .raw_tail, .shape = &.{ P, RATIO - 1, IDX_DIM }, .dtype = .bfloat16 },
        .{ .arg = .raw_tail, .shape = &.{ P - 1, RATIO, IDX_DIM }, .dtype = .bfloat16 },
        .{ .arg = .vflags, .shape = &.{ M, E + 1 }, .dtype = .int32 },
        .{ .arg = .gids, .shape = &.{ M - 1, E, RATIO }, .dtype = .int32 },
        .{ .arg = .scores, .shape = &.{ 1, 8, NB }, .dtype = .float32 },
        .{ .arg = .scores, .shape = &.{ P, 7, NB }, .dtype = .float32 },
        .{ .arg = .scores, .shape = &.{ P, 8, 691 }, .dtype = .float32 },
        .{ .arg = .ids, .shape = &.{ M, SELECT_TOPK - 1 }, .dtype = .int32 },
    }) |bad| {
        var f = Case.facts();
        f.set(bad.arg, prep.makeFakeFacts(bad.shape, bad.dtype, 20));
        try std.testing.expectError(error.InvalidShape, Case.check(f, &ok, &.{ 0, 2 }));
    }

    // Long requests, with their new blocks, switch the group to the split select, which needs its scratch.
    try std.testing.expect(!d.split);
    var long = Case.facts();
    long.set(.idx_pool, prep.makeFakeFacts(&.{ P, 66_000, IDX_DIM }, .bfloat16, 20));
    long.set(.scores, prep.makeFakeFacts(&.{ P, 8, 66_000 }, .float32, 21));
    const requests = [_]Request{
        .{ .place = 3, .row0 = 0, .rows = 1, .pos = SPLIT_MIN_BLOCKS * RATIO },
        .{ .place = 1, .row0 = 1, .rows = 8, .pos = (SPLIT_MIN_BLOCKS - 2) * RATIO },
    };
    try std.testing.expect(!(try Case.check(long, &requests, &.{ 0, 1 })).split);
    try std.testing.expectError(error.InvalidShape, Case.check(long, &requests, &.{ 0, 2 }));
    long.set(.local_ids, prep.makeFakeFacts(&.{ M, SELECT_LOCAL_IDS }, .int32, 22));
    try std.testing.expect((try Case.check(long, &requests, &.{ 0, 2 })).split);
    long.set(.local_ids, prep.makeFakeFacts(&.{ M - 1, SELECT_LOCAL_IDS }, .int32, 22));
    try std.testing.expectError(error.InvalidShape, Case.check(long, &requests, &.{ 0, 2 }));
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
    const base = Case.facts();
    for ([_]f32{ 0.5, -1.0, std.math.nan(f32) }) |bad_add| {
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&COMMIT_REQUESTS_CONTRACT, .metal, &base, .{
            .requests = &ok,
            .eps = 1e-6,
            .norm_add = bad_add,
            .rope_theta = 10_000_000.0,
        }));
    }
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
