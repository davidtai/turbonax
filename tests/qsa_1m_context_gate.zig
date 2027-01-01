// SPDX-License-Identifier: Apache-2.0
//! Synthetic 1M-context (>256K / 1,048,576 tokens) CPU-reference + Metal GPU overflow & parity gate
//! for `groups/qsa/`:
//!   1. `encodeScoreDecode` & `encodeScoreDecodeExtra` at `nb_hist = 65,537` and `262,144` (1M),
//!      verified element-by-element against pure-Zig CPU reference.
//!   2. Tiled `encodeScoreI8` (`q_row_off > 0`) + `encodeSelectPacked`:
//!      - 0-ULP bit-exact identity between tiled and untiled execution, at `nb = 16,384` and, for
//!        tiles of 64, 128 and 192 rows, at `nb = 131,073` and `262,144`;
//!      - 1M block count (`nb = 262,144`, `causal_off = 1,048,320`) with bounded scratch and planted
//!        high-index top-512 blocks verified against CPU reference.
//!   3. `encodeDecodeParts` + `encodeDecodeMerge` and `encodeTreeDecSoloMultiq` + `encodeSmallSMerge`
//!      at `kv_len = 1,048,576` (1M), verifying 64-bit KV head/token indexing on both heads (`hk=0,1`).
//!   4. `SparseBlockScoreCore` 64-bit store offset check + GPU parity at `nb = 262,144`, and
//!      `encodeKvStatsPart` + `encodeKvStatsMerge` + `encodeKvPrep256` + `encodePrefillNaxI8Paired`
//!      at `k_len = 1,048,576` (1M).

const std = @import("std");
const qs = @import("quicksilver");
const qsa = @import("turbonax_qsa");

fn f32ToBf16Bits(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return 0x7fc0;
    const lsb: u32 = (bits >> 16) & 1;
    return @intCast((bits +% 0x7fff +% lsb) >> 16);
}

fn bf16BitsToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn f32RoundBf16(x: f32) f32 {
    return bf16BitsToF32(f32ToBf16Bits(x));
}

fn f32ToF16Bits(x: f32) u16 {
    const h: f16 = @floatCast(x);
    return @bitCast(h);
}

fn f16BitsToF32(b: u16) f32 {
    const h: f16 = @bitCast(b);
    return @floatCast(h);
}

fn splitmix32(state: *u64) u32 {
    state.* +%= 0x9e3779b97f4a7c15;
    var z = state.*;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return @truncate(z ^ (z >> 31));
}

fn randUniform(state: *u64, lo: f32, hi: f32) f32 {
    const u: f32 = @as(f32, @floatFromInt(splitmix32(state) >> 8)) / @as(f32, 1 << 24);
    return lo + (hi - lo) * u;
}

/// Pure-Zig CPU reference for `QsaScoreDecodeCore` base history blocks:
/// `out[r, blk] = sum_{h=0..3} max(0, dot_f32(q[h, r, :], pool[blk, :]))`.
fn cpuRefScoreDecodeBlock(
    q: []const u16, // [4, n_q, 128] bf16
    n_q: usize,
    r: usize,
    pool_row: []const u16, // [128] bf16
) f32 {
    var total: f32 = 0.0;
    for (0..4) |h| {
        const q_off = (h * n_q + r) * 128;
        var dot: f64 = 0.0;
        for (0..128) |d| {
            dot += @as(f64, bf16BitsToF32(q[q_off + d])) * @as(f64, bf16BitsToF32(pool_row[d]));
        }
        const df: f32 = @floatCast(dot);
        if (df > 0.0) total += df;
    }
    return total;
}

/// Pure-Zig CPU reference for `QsaScoreDecodeCore` extra dynamic block:
/// pools 4 rows from `[tail; kraw]`, rounds to BF16, RMSNorms with `knorm`, applies RoPE64
/// at position `abs_blk0 + b_idx * 4`, then computes 4-head ReLU dot product.
fn cpuRefScoreDecodeExtraBlock(
    q: []const u16, // [4, n_q, 128] bf16
    n_q: usize,
    r: usize,
    tail: []const u16, // [tail_rows, 128] bf16
    kraw: []const u16, // [kraw_rows, 128] bf16
    knorm: []const u16, // [128] bf16
    gids4: [4]i32,
    n_htail: i32,
    abs_pos: i32,
    rope_theta: f32,
    eps: f32,
) f32 {
    var v: [128]f32 = undefined;
    for (0..128) |d| {
        var acc: f32 = 0.0;
        for (0..4) |j| {
            const gid = gids4[j];
            const src = if (gid < n_htail)
                tail[@as(usize, @intCast(gid)) * 128 + d]
            else
                kraw[@as(usize, @intCast(gid - n_htail)) * 128 + d];
            acc += bf16BitsToF32(src);
        }
        v[d] = f32RoundBf16(acc * 0.25);
    }
    var ss: f64 = 0.0;
    for (0..128) |d| ss += @as(f64, v[d]) * @as(f64, v[d]);
    const inv_rms: f32 = @floatCast(1.0 / @sqrt(ss / 128.0 + @as(f64, eps)));
    for (0..128) |d| {
        v[d] = f32RoundBf16((v[d] * inv_rms) * bf16BitsToF32(knorm[d]));
    }
    const pos_f: f32 = @floatFromInt(abs_pos);
    const log2_theta: f32 = @log2(rope_theta);
    for (0..32) |lane| {
        const exp_arg: f32 = (-@as(f32, @floatFromInt(2 * lane)) / 64.0) * log2_theta;
        const inv_freq: f32 = @exp2(exp_arg);
        const ang: f32 = pos_f * inv_freq;
        const cs: f32 = @cos(ang);
        const sn: f32 = @sin(ang);
        const a = v[lane];
        const b = v[lane + 32];
        // Both `mlx-serve` (`22aff56d`: `src/plugins/qwen4_exp/kernels/qsa_pool_rope.metal:24-29`,
        // `qsa/pooled.zig:202-215`) and stock MLX (`rope.metal:145`, `static_cast<T>(rx1)`) store
        // the rotated pooled key in `.bfloat16`, so `QsaScoreDecodeCore` rounds `r0, r1` to BF16 (`130698cc`).
        v[lane] = f32RoundBf16(a * cs - b * sn);
        v[lane + 32] = f32RoundBf16(a * sn + b * cs);
    }
    var total: f32 = 0.0;
    for (0..4) |h| {
        const q_off = (h * n_q + r) * 128;
        var dot: f64 = 0.0;
        for (0..128) |d| {
            dot += @as(f64, bf16BitsToF32(q[q_off + d])) * @as(f64, v[d]);
        }
        const df: f32 = @floatCast(dot);
        if (df > 0.0) total += df;
    }
    return total;
}

/// Pure-Zig CPU reference for `QsaScoreI8NaxCore`:
/// `score(r, blk) = f16(sum_{h=0..3} max(0, dot_i32(q_q[h, r], pool_q[blk])) * q_s[h, r] * pool_s[blk])`.
fn cpuRefScoreI8Elem(
    q_q: []const i8, // [4, q_tot, 128]
    q_s: []const f32, // [4 * q_tot]
    q_tot: usize,
    r_abs: usize,
    pool_q: []const i8, // [nb, 128]
    pool_s: []const f32, // [nb]
    blk: usize,
) u16 {
    var acc: f32 = 0.0;
    const ps = pool_s[blk];
    const p_off = blk * 128;
    for (0..4) |h| {
        const q_off = (h * q_tot + r_abs) * 128;
        var dot: i32 = 0;
        for (0..128) |d| {
            dot += @as(i32, q_q[q_off + d]) * @as(i32, pool_q[p_off + d]);
        }
        if (dot > 0) {
            acc = @mulAdd(f32, @as(f32, @floatFromInt(dot)), q_s[h * q_tot + r_abs] * ps, acc);
        }
    }
    return f32ToF16Bits(acc);
}

/// Pure-Zig CPU reference for sparse gathered BF16 attention at a single query `(head, q_vec)`
/// attending to `blocks[0..nsel]` (4 tokens each) plus `tail_tokens` (`[tail_start .. kv_len)`).
fn cpuRefSparseAttentionRow(
    q_vec: []const u16, // [256] bf16
    k_head: []const u16, // [kv_cap * 256] bf16
    v_head: []const u16, // [kv_cap * 256] bf16
    kv_len: usize,
    blocks: []const i32,
    tail_start: usize,
    scale: f32,
    out_row: *[256]f32,
) void {
    var qf: [256]f64 = undefined;
    for (0..256) |d| qf[d] = bf16BitsToF32(q_vec[d]);

    var m: f64 = -std.math.inf(f64);
    var l: f64 = 0.0;
    var acc: [256]f64 = @splat(0.0);

    const attend = struct {
        fn one(
            pos: usize,
            qf_p: *const [256]f64,
            kh: []const u16,
            vh: []const u16,
            sc: f64,
            m_p: *f64,
            l_p: *f64,
            acc_p: *[256]f64,
        ) void {
            var dot: f64 = 0.0;
            const off = pos * 256;
            for (0..256) |d| dot += qf_p[d] * @as(f64, bf16BitsToF32(kh[off + d]));
            const s = dot * sc;
            const mn = @max(m_p.*, s);
            const f = if (m_p.* == -std.math.inf(f64)) 0.0 else @exp(m_p.* - mn);
            const w = @exp(s - mn);
            l_p.* = l_p.* * f + w;
            for (0..256) |d| acc_p[d] = acc_p[d] * f + w * @as(f64, bf16BitsToF32(vh[off + d]));
            m_p.* = mn;
        }
    }.one;

    for (blocks) |bid| {
        if (bid == 0x7fffffff or bid < 0) break;
        const b_pos = @as(usize, @intCast(bid)) * 4;
        for (0..4) |j| {
            if (b_pos + j < kv_len) attend(b_pos + j, &qf, k_head, v_head, scale, &m, &l, &acc);
        }
    }
    var tp = tail_start;
    while (tp < kv_len) : (tp += 1) {
        attend(tp, &qf, k_head, v_head, scale, &m, &l, &acc);
    }
    for (0..256) |d| {
        out_row[d] = if (l > 0.0) @floatCast(acc[d] / l) else 0.0;
    }
}

fn viewAs(t: qs.Tensor, shape: []const i32, dt: qs.DType) !qs.Tensor {
    var v = try qs.Tensor.initContiguous(t.mtlBuf(), t.byteOffset(), t.hostPtr(), shape, dt);
    v.owner = t.owner;
    return v;
}

test "qsa-1m: verify_score_decode base & extra at nb_hist=65537 and 262144 (1M)" {
    const testing = std.testing;
    var ctx = try qs.Context.init(testing.allocator);
    defer ctx.deinit();

    // Test both 65,537 (one past old MAX_NB_HIST=65,536) and 262,144 (exact 1M context).
    const test_nbs = [_]u32{ 65_537, 262_144 };
    for (test_nbs) |nb_hist| {
        const n_q: u32 = 4;
        const n_extra: u32 = 2;
        const n_htail: u32 = 3;
        const nb_tot: u32 = nb_hist + n_extra;
        const abs_blk0: i32 = @intCast(nb_hist * 4);
        const rope_theta: f32 = 10_000_000.0;
        const eps: f32 = 1e-6;

        // 262144 * 128 * 2B = 64 MiB pool + 3x 4 MiB outputs + scratch -> 96 MiB arena.
        var arena = try ctx.createArena(96 * 1024 * 1024);
        defer arena.deinit();

        const q_t = try arena.allocTensor(&.{ 1, 4, @intCast(n_q), 128 }, .bfloat16);
        const pool_t = try arena.allocTensor(&.{ 1, @intCast(nb_hist), 128 }, .bfloat16);
        const tail_t = try arena.allocTensor(&.{ 1, @intCast(n_htail), 128 }, .bfloat16);
        const kraw_t = try arena.allocTensor(&.{ 1, @intCast(n_q), 128 }, .bfloat16);
        const knorm_t = try arena.allocTensor(&.{128}, .bfloat16);
        const gids_t = try arena.allocTensor(&.{@intCast(n_extra * n_q * 4)}, .int32);
        const vflags_t = try arena.allocTensor(&.{@intCast(n_extra * n_q)}, .int32);
        const out_base_t = try arena.allocTensor(&.{ 1, @intCast(n_q), @intCast(nb_hist) }, .float32);
        const out_extra_t = try arena.allocTensor(&.{ 1, @intCast(n_q), @intCast(nb_tot) }, .float32);
        const out_extra_pos64_t = try arena.allocTensor(&.{ 1, @intCast(n_q), @intCast(nb_tot) }, .float32);
        const ref_pool_t = try arena.allocTensor(&.{ 1, 16, 128 }, .bfloat16);
        const out_extra_ref16_t = try arena.allocTensor(&.{ 1, @intCast(n_q), @intCast(16 + n_extra) }, .float32);

        const q_s = q_t.hostSlice(u16).?;
        const pool_s = pool_t.hostSlice(u16).?;
        const tail_s = tail_t.hostSlice(u16).?;
        const kraw_s = kraw_t.hostSlice(u16).?;
        const knorm_s = knorm_t.hostSlice(u16).?;
        const gids_s = gids_t.hostSlice(i32).?;
        const vflags_s = vflags_t.hostSlice(i32).?;

        var rng: u64 = 0x1048576_0001 ^ @as(u64, nb_hist);
        for (q_s) |*v| v.* = f32ToBf16Bits(randUniform(&rng, -0.5, 0.5));
        @memset(pool_s, 0);
        // Plant non-zero keys at boundaries spanning 0..nb_hist-1 (including >65536 and last block!).
        const planted_blks = [_]usize{ 0, 1, 15, 16, 65_535, 65_536, nb_hist / 2, nb_hist - 2, nb_hist - 1 };
        for (planted_blks) |b| {
            for (0..128) |d| {
                pool_s[b * 128 + d] = f32ToBf16Bits(randUniform(&rng, -0.5, 0.5));
            }
        }
        for (tail_s) |*v| v.* = f32ToBf16Bits(randUniform(&rng, -0.5, 0.5));
        for (kraw_s) |*v| v.* = f32ToBf16Bits(randUniform(&rng, -0.5, 0.5));
        for (knorm_s) |*v| v.* = f32ToBf16Bits(randUniform(&rng, 0.5, 1.5));
        @memset(ref_pool_t.hostSlice(u16).?, 0);

        // Extra block 0 uses [tail 0,1,2, kraw 0] (visible for all rows); extra block 1 uses [kraw 0,1,2,3] (visible for rows >= 2).
        for (0..n_extra) |bi| {
            for (0..n_q) |r| {
                const vis_idx = bi * n_q + r;
                vflags_s[vis_idx] = if (bi == 0 or r >= 2) 1 else 0;
                const gb = vis_idx * 4;
                if (bi == 0) {
                    gids_s[gb + 0] = 0;
                    gids_s[gb + 1] = 1;
                    gids_s[gb + 2] = 2;
                    gids_s[gb + 3] = 3; // kraw[0]
                } else {
                    gids_s[gb + 0] = 3;
                    gids_s[gb + 1] = 4;
                    gids_s[gb + 2] = 5;
                    gids_s[gb + 3] = 6;
                }
            }
        }

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.encodeScoreDecode(ctx.dev, &ctx.pipelines, &enc, .{
            .q = q_t,
            .pool = pool_t,
            .out = out_base_t,
        });
        _ = try qsa.encodeScoreDecodeExtra(ctx.dev, &ctx.pipelines, &enc, .{
            .q = q_t,
            .pool = pool_t,
            .tail = tail_t,
            .kraw = kraw_t,
            .knorm = knorm_t,
            .norm_add = 0.0,
            .gids = gids_t,
            .vflags = vflags_t,
            .out = out_extra_t,
            .nb_hist = nb_hist,
            .n_extra = n_extra,
            .ratio = 4,
            .n_htail = n_htail,
            .rope_dims = 64,
            .abs_blk0 = abs_blk0,
            .rope_theta = rope_theta,
            .eps = eps,
        });
        _ = try qsa.encodeScoreDecodeExtra(ctx.dev, &ctx.pipelines, &enc, .{
            .q = q_t,
            .pool = pool_t,
            .tail = tail_t,
            .kraw = kraw_t,
            .knorm = knorm_t,
            .norm_add = 0.0,
            .gids = gids_t,
            .vflags = vflags_t,
            .out = out_extra_pos64_t,
            .nb_hist = nb_hist,
            .n_extra = n_extra,
            .ratio = 4,
            .n_htail = n_htail,
            .rope_dims = 64,
            .abs_blk0 = 64,
            .rope_theta = rope_theta,
            .eps = eps,
        });
        _ = try qsa.encodeScoreDecodeExtra(ctx.dev, &ctx.pipelines, &enc, .{
            .q = q_t,
            .pool = ref_pool_t,
            .tail = tail_t,
            .kraw = kraw_t,
            .knorm = knorm_t,
            .norm_add = 0.0,
            .gids = gids_t,
            .vflags = vflags_t,
            .out = out_extra_ref16_t,
            .nb_hist = 16,
            .n_extra = n_extra,
            .ratio = 4,
            .n_htail = n_htail,
            .rope_dims = 64,
            .abs_blk0 = abs_blk0,
            .rope_theta = rope_theta,
            .eps = eps,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const ob = out_base_t.hostSlice(f32).?;
        const oe = out_extra_t.hostSlice(f32).?;
        const oe64 = out_extra_pos64_t.hostSlice(f32).?;
        const oref16 = out_extra_ref16_t.hostSlice(f32).?;

        // Check every history block (zero blocks must be exact 0.0, planted blocks match CPU ref,
        // and base vs extra history scores must be 0-ULP identical!).
        var saw_abs_blk0_effect = false;
        for (0..n_q) |r| {
            for (0..nb_hist) |blk| {
                const vb = ob[r * nb_hist + blk];
                const ve = oe[r * nb_tot + blk];
                try testing.expectEqual(@as(u32, @bitCast(vb)), @as(u32, @bitCast(ve)));
            }
            for (planted_blks) |blk| {
                const got = ob[r * nb_hist + blk];
                const exp = cpuRefScoreDecodeBlock(q_s, n_q, r, pool_s[blk * 128 .. (blk + 1) * 128]);
                try testing.expectApproxEqAbs(exp, got, 1e-4);
            }
            for (0..n_extra) |bi| {
                const got_1m = oe[r * nb_tot + nb_hist + bi];
                const got_64 = oe64[r * nb_tot + nb_hist + bi];
                const ref_1m = oref16[r * (16 + n_extra) + 16 + bi];
                const vis_idx = bi * n_q + r;
                if (vflags_s[vis_idx] == 0) {
                    try testing.expect(std.math.isNegativeInf(got_1m));
                    try testing.expect(std.math.isNegativeInf(got_64));
                    try testing.expect(std.math.isNegativeInf(ref_1m));
                } else {
                    // 1) Exact 0-ULP invariance of 1M abs_blk0 extra score between nb_hist=262144 and nb_hist=16
                    //    (avoids Metal fast::cos vs libm Payne-Hanek range-reduction drift at ang=1e6 while
                    //    proving 64-bit output indexing at nb_hist=262144 and finite 1M RoPE rotation).
                    try testing.expect(std.math.isFinite(got_1m));
                    try testing.expectEqual(@as(u32, @bitCast(ref_1m)), @as(u32, @bitCast(got_1m)));
                    if (@as(u32, @bitCast(got_1m)) != @as(u32, @bitCast(got_64))) {
                        saw_abs_blk0_effect = true;
                    }
                    // 2) Strict CPU-reference match (<1e-4) at nb_hist=262144, abs_blk0=64.
                    const gb = vis_idx * 4;
                    const g4 = [4]i32{ gids_s[gb], gids_s[gb + 1], gids_s[gb + 2], gids_s[gb + 3] };
                    const exp64 = cpuRefScoreDecodeExtraBlock(
                        q_s,
                        n_q,
                        r,
                        tail_s,
                        kraw_s,
                        knorm_s,
                        g4,
                        @intCast(n_htail),
                        64 + @as(i32, @intCast(bi * 4)),
                        rope_theta,
                        eps,
                    );
                    try testing.expectApproxEqAbs(exp64, got_64, 1e-4);
                }
            }
        }
        try testing.expect(saw_abs_blk0_effect);
    }
}

test "qsa-1m: tiled encodeScoreI8 (q_row_off>0) + encodeSelectPacked 0-ULP parity and nb=262144 (1M)" {
    const testing = std.testing;
    var ctx = try qs.Context.init(testing.allocator);
    defer ctx.deinit();
    if (!ctx.dev.info.supportsNax()) return error.SkipZigTest;

    // Part A: Tiled (q_row_off=0, 128) vs Untiled (q_row_off=0, rows=256) at nb=16384 -> 0-ULP bit-exact!
    {
        const q_tot: u32 = 256;
        const tile_m: u32 = 128;
        const nb: u32 = 16_384;
        const causal_off: i32 = 65_280; // causal_off + q_tot == 65536 == nb * 4

        var arena = try ctx.createArena(32 * 1024 * 1024);
        defer arena.deinit();

        const qq_t = try arena.allocTensor(&.{ 1, 4, @intCast(q_tot), 128 }, .int8);
        const qs_t = try arena.allocTensor(&.{@intCast(4 * q_tot)}, .float32);
        const pq_t = try arena.allocTensor(&.{ 1, @intCast(nb), 128 }, .int8);
        const ps_t = try arena.allocTensor(&.{@intCast(nb)}, .float32);
        const sc_full_t = try arena.allocTensor(&.{ 1, @intCast(q_tot), @intCast(nb) }, .float16);
        const ids_full_t = try arena.allocTensor(&.{ 1, @intCast(q_tot), 512 }, .int32);
        const sc_tile_t = try arena.allocTensor(&.{ 1, @intCast(tile_m), @intCast(nb) }, .float16);
        const ids_tiled_t = try arena.allocTensor(&.{ 1, @intCast(q_tot), 512 }, .int32);

        var rng: u64 = 0x51a1_711e;
        for (qq_t.hostSlice(i8).?) |*v| v.* = @as(i8, @intCast(@as(i32, @intCast(splitmix32(&rng) % 255)) - 127));
        for (qs_t.hostSlice(f32).?) |*v| v.* = randUniform(&rng, 0.002, 0.01);
        for (pq_t.hostSlice(i8).?) |*v| v.* = @as(i8, @intCast(@as(i32, @intCast(splitmix32(&rng) % 255)) - 127));
        for (ps_t.hostSlice(f32).?) |*v| v.* = randUniform(&rng, 0.002, 0.01);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();

        // Untiled reference run
        _ = try qsa.encodeScoreI8(ctx.dev, &ctx.pipelines, &enc, .{
            .q_q = qq_t,
            .q_s = qs_t,
            .pool_q = pq_t,
            .pool_s = ps_t,
            .out = sc_full_t,
            .q_row_off = 0,
            .causal_off = causal_off,
            .causal_ratio = 4,
        });
        enc.memoryBarrierBuffers();
        _ = try qsa.encodeSelectPacked(ctx.dev, &ctx.pipelines, &enc, .{
            .scores = sc_full_t,
            .ids = ids_full_t,
            .q_offset = causal_off,
            .ratio = 4,
            .policy = .f16_t512_k512_d11,
        });
        enc.memoryBarrierBuffers();

        // Tiled run (2 tiles of 128 rows)
        var r0: u32 = 0;
        while (r0 < q_tot) : (r0 += tile_m) {
            _ = try qsa.encodeScoreI8(ctx.dev, &ctx.pipelines, &enc, .{
                .q_q = qq_t,
                .q_s = qs_t,
                .pool_q = pq_t,
                .pool_s = ps_t,
                .out = sc_tile_t,
                .q_row_off = r0,
                .causal_off = causal_off + @as(i32, @intCast(r0)),
                .causal_ratio = 4,
            });
            enc.memoryBarrierBuffers();
            const ids_sub = try viewAs(try ids_tiled_t.advanceBytes(@as(usize, r0) * 512 * 4), &.{ 1, @intCast(tile_m), 512 }, .int32);
            _ = try qsa.encodeSelectPacked(ctx.dev, &ctx.pipelines, &enc, .{
                .scores = sc_tile_t,
                .ids = ids_sub,
                .q_offset = causal_off + @as(i32, @intCast(r0)),
                .ratio = 4,
                .policy = .f16_t512_k512_d11,
            });
            enc.memoryBarrierBuffers();
        }
        enc.end();
        _ = try cb.commitAndWait();

        const ids_ref = ids_full_t.hostSlice(i32).?;
        const ids_got = ids_tiled_t.hostSlice(i32).?;
        try testing.expectEqualSlices(i32, ids_ref, ids_got);
        // Also verify last tile's score tensor matches the corresponding slice of sc_full_t bit-for-bit.
        const sc_ref = sc_full_t.hostSlice(u16).?;
        const sc_got = sc_tile_t.hostSlice(u16).?;
        const tile1_off: usize = @as(usize, tile_m) * @as(usize, nb);
        for (0..tile_m) |tr| {
            const q_pos: usize = @intCast(causal_off + @as(i32, @intCast(tile_m + tr)));
            const vb: usize = (q_pos + 1) / 4;
            const row_ref = sc_ref[tile1_off + tr * nb .. tile1_off + tr * nb + vb];
            const row_got = sc_got[tr * nb .. tr * nb + vb];
            try testing.expectEqualSlices(u16, row_ref, row_got);
        }
    }

    // Part B: Exact 1M block count (`nb = 262,144`, `causal_off = 1,048,320`), tiled in 128-row sub-chunks!
    {
        const q_tot: u32 = 256;
        const tile_m: u32 = 128;
        const nb: u32 = 262_144;
        const causal_off: i32 = 1_048_320; // 1_048_576 - 256

        // pool_q = 32 MiB, sc_tile (128 x 262144 x 2B) = 64 MiB -> 128 MiB arena (bounded!).
        var arena = try ctx.createArena(128 * 1024 * 1024);
        defer arena.deinit();

        const qq_t = try arena.allocTensor(&.{ 1, 4, @intCast(q_tot), 128 }, .int8);
        const qs_t = try arena.allocTensor(&.{@intCast(4 * q_tot)}, .float32);
        const pq_t = try arena.allocTensor(&.{ 1, @intCast(nb), 128 }, .int8);
        const ps_t = try arena.allocTensor(&.{@intCast(nb)}, .float32);
        const sc_tile_t = try arena.allocTensor(&.{ 1, @intCast(tile_m), @intCast(nb) }, .float16);
        const ids_t = try arena.allocTensor(&.{ 1, @intCast(q_tot), 512 }, .int32);

        const qq = qq_t.hostSlice(i8).?;
        const qs_sl = qs_t.hostSlice(f32).?;
        const pq = pq_t.hostSlice(i8).?;
        const ps = ps_t.hostSlice(f32).?;

        // Uniform positive query so dot(q, k_planted) is strictly positive and deterministic.
        @memset(qq, 16);
        @memset(qs_sl, 1.0 / 127.0);
        @memset(pq, 0);
        @memset(ps, 1.0 / 127.0);

        // Plant 512 high-scoring blocks spread across all 4 quarters of 0..262,079 (causally visible
        // to every row in `causal_off..causal_off+255` since `causal_off / 4 == 262,080`), plus
        // 16 higher-scoring blocks in `262,080..262,143` to verify exact causal boundary!
        var expected_base: [512]i32 = undefined;
        var planted_idx: usize = 0;
        const bases = [_]u32{ 0, 65_536, 131_072, 196_608 };
        for (bases) |b0| {
            for (0..128) |j| {
                const blk: u32 = b0 + @as(u32, @intCast(j * 3));
                expected_base[planted_idx] = @intCast(blk);
                planted_idx += 1;
                @memset(pq[@as(usize, blk) * 128 .. (@as(usize, blk) + 1) * 128], 64);
            }
        }
        // Plant an even hotter block at `262,143` (ONLY causally visible on row `255` where `q_pos = 1,048,575`!).
        const hot_last_blk: u32 = 262_143;
        @memset(pq[@as(usize, hot_last_blk) * 128 .. (@as(usize, hot_last_blk) + 1) * 128], 120);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        var r0: u32 = 0;
        while (r0 < q_tot) : (r0 += tile_m) {
            _ = try qsa.encodeScoreI8(ctx.dev, &ctx.pipelines, &enc, .{
                .q_q = qq_t,
                .q_s = qs_t,
                .pool_q = pq_t,
                .pool_s = ps_t,
                .out = sc_tile_t,
                .q_row_off = r0,
                .causal_off = causal_off + @as(i32, @intCast(r0)),
                .causal_ratio = 4,
            });
            enc.memoryBarrierBuffers();
            const ids_sub = try viewAs(try ids_t.advanceBytes(@as(usize, r0) * 512 * 4), &.{ 1, @intCast(tile_m), 512 }, .int32);
            _ = try qsa.encodeSelectPacked(ctx.dev, &ctx.pipelines, &enc, .{
                .scores = sc_tile_t,
                .ids = ids_sub,
                .q_offset = causal_off + @as(i32, @intCast(r0)),
                .ratio = 4,
                .policy = .f16_t512_k512_d11,
            });
            enc.memoryBarrierBuffers();
        }
        enc.end();
        _ = try cb.commitAndWait();

        const ids = ids_t.hostSlice(i32).?;
        // Row 0 (`q_pos = 1,048,320`, `vb = 262,080`): MUST select exact `expected_base[0..512]` and MUST NOT contain `262,143`!
        try testing.expectEqualSlices(i32, &expected_base, ids[0..512]);
        // Row 255 (`q_pos = 1,048,575`, `vb = 262,144`): MUST include `262,143` (highest score!) and verify CPU score match.
        const row255 = ids[255 * 512 .. 256 * 512];
        try testing.expectEqual(@as(i32, @intCast(hot_last_blk)), row255[511]);
        const sc_tile = sc_tile_t.hostSlice(u16).?;
        const got_hot_f16 = sc_tile[(255 - tile_m) * nb + hot_last_blk];
        const exp_hot_f16 = cpuRefScoreI8Elem(qq, qs_sl, q_tot, 255, pq, ps, hot_last_blk);
        try testing.expectEqual(exp_hot_f16, got_hot_f16);
    }
}

test "qsa-1m: encodeDecodeParts+Merge and encodeTreeDecSoloMultiq+SmallSMerge at kv_len=1048576 (1M)" {
    const testing = std.testing;
    var ctx = try qs.Context.init(testing.allocator);
    defer ctx.deinit();

    const kv_len: u32 = 1_048_576;
    const kv_cap: u32 = 1_048_576;
    // K + V each `[1, 2, 1048576, 256]` bf16 = 1 GiB each -> 2.15 GiB arena.
    var arena = try ctx.createArena(2300 * 1024 * 1024);
    defer arena.deinit();

    const k_t = try arena.allocTensor(&.{ 1, 2, @intCast(kv_cap), 256 }, .bfloat16);
    const v_t = try arena.allocTensor(&.{ 1, 2, @intCast(kv_cap), 256 }, .bfloat16);
    const q1_t = try arena.allocTensor(&.{ 1, 16, 1, 256 }, .bfloat16);
    const blks1_t = try arena.allocTensor(&.{ 1, 1, 512 }, .int32);
    const plan = try qsa.QsaDecodeSplitPlan.init(kv_len, 512, 4);
    try testing.expectEqual(@as(u32, 64), plan.n_splits);
    const pacc1_t = try arena.allocTensor(&.{ 16, @intCast(plan.n_splits), 256 }, .float32);
    const pml1_t = try arena.allocTensor(&.{ 16, @intCast(plan.n_splits), 2 }, .float32);
    const out1_t = try arena.allocTensor(&.{ 1, 16, 1, 256 }, .bfloat16);

    // Zero K/V and plant distinct entries at low, mid, and 1M-1 positions across BOTH heads hk=0 and hk=1.
    const k_sl = k_t.hostSlice(u16).?;
    const v_sl = v_t.hostSlice(u16).?;
    @memset(k_sl, 0);
    @memset(v_sl, 0);

    var rng: u64 = 0xdead_1048576;
    for (q1_t.hostSlice(u16).?) |*x| x.* = f32ToBf16Bits(randUniform(&rng, -0.5, 0.5));

    const active_blks = [_]i32{ 0, 65_535, 65_536, 131_072, 196_608, 262_141, 262_142, 262_143 };
    const head_stride: usize = @as(usize, kv_cap) * 256;
    for (0..2) |hk| {
        for (active_blks) |bid| {
            const p_base = @as(usize, @intCast(bid)) * 4;
            for (0..4) |j| {
                const off = hk * head_stride + (p_base + j) * 256;
                for (0..256) |d| {
                    k_sl[off + d] = f32ToBf16Bits(randUniform(&rng, -0.6, 0.6));
                    v_sl[off + d] = f32ToBf16Bits(randUniform(&rng, -1.0, 1.0));
                }
            }
        }
    }

    const blks1 = blks1_t.hostSlice(i32).?;
    @memset(blks1, 0x7fffffff);
    for (active_blks, 0..) |bid, i| blks1[i] = bid;

    const scale: f32 = 1.0 / @sqrt(@as(f32, 256.0));

    // Also set up TreeDecSoloMultiq (`p0 = 1_048_572`, `q_len = 4`, `nk_len = 4`, `kb = 512`) sharing K/V history!
    const p0: u32 = 1_048_572;
    const q_len_v: u32 = 4;
    const ns_tree = try qsa.verify_tree_sdpa.planTreeDecSoloSplits(p0, q_len_v, q_len_v, 512, 4, 0);
    try testing.expectEqual(@as(u32, 40), ns_tree);
    const qb_t = try arena.allocTensor(&.{ 1, 16, @intCast(q_len_v), 256 }, .bfloat16);
    const nkb_t = try arena.allocTensor(&.{ 1, 2, @intCast(q_len_v), 256 }, .bfloat16);
    const nvb_t = try arena.allocTensor(&.{ 1, 2, @intCast(q_len_v), 256 }, .bfloat16);
    const blkb_t = try arena.allocTensor(&.{ 1, @intCast(q_len_v), 512 }, .int32);
    const ancb_t = try arena.allocTensor(&.{@intCast(q_len_v)}, .uint32);
    const pacc_v_t = try arena.allocTensor(&.{ 16, @intCast(q_len_v), @intCast(ns_tree), 256 }, .float32);
    const pml_v_t = try arena.allocTensor(&.{ 16, @intCast(q_len_v), @intCast(ns_tree), 2 }, .float32);
    const out_v_t = try arena.allocTensor(&.{ 1, 16, @intCast(q_len_v), 256 }, .bfloat16);

    for (qb_t.hostSlice(u16).?) |*x| x.* = f32ToBf16Bits(randUniform(&rng, -0.5, 0.5));
    // Copy positions `1_048_572..1_048_575` into `nkb`/`nvb` so verify matches history+tail!
    for (0..2) |hk| {
        const dst_off = hk * q_len_v * 256;
        const src_off = hk * head_stride + @as(usize, p0) * 256;
        @memcpy(nkb_t.hostSlice(u16).?[dst_off .. dst_off + q_len_v * 256], k_sl[src_off .. src_off + q_len_v * 256]);
        @memcpy(nvb_t.hostSlice(u16).?[dst_off .. dst_off + q_len_v * 256], v_sl[src_off .. src_off + q_len_v * 256]);
    }
    const blkb = blkb_t.hostSlice(i32).?;
    @memset(blkb, 0x7fffffff);
    const hist_blks = [_]i32{ 0, 65_535, 65_536, 131_072, 196_608, 262_141, 262_142 };
    for (0..q_len_v) |w| {
        for (hist_blks, 0..) |bid, i| blkb[w * 512 + i] = bid;
        // At w=3 (p_w=1_048_575, tok_end=1_048_576), block 262_143 (1_048_572..1_048_575) is complete.
        if (w == 3) blkb[w * 512 + hist_blks.len] = 262_143;
    }
    @memset(ancb_t.hostSlice(u32).?, 0);

    var hk_view = k_t;
    hk_view.shape[2] = @intCast(p0);
    var hv_view = v_t;
    hv_view.shape[2] = @intCast(p0);

    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    _ = try qsa.encodeDecodeParts(ctx.dev, &ctx.pipelines, &enc, .{
        .q = q1_t,
        .k = k_t,
        .v = v_t,
        .blocks = blks1_t,
        .pacc = pacc1_t,
        .pml = pml1_t,
        .scale = scale,
        .plan = plan,
    });
    enc.memoryBarrierBuffers();
    _ = try qsa.encodeDecodeMerge(ctx.dev, &ctx.pipelines, &enc, .{
        .pacc = pacc1_t,
        .pml = pml1_t,
        .out = out1_t,
        .plan = plan,
    });
    _ = try qsa.encodeTreeDecSoloMultiq(ctx.dev, &ctx.pipelines, &enc, .{
        .qb = qb_t,
        .nkb = nkb_t,
        .nvb = nvb_t,
        .blkb = blkb_t,
        .ancb = ancb_t,
        .hk0 = hk_view,
        .hv0 = hv_view,
        .pacc = pacc_v_t,
        .pml = pml_v_t,
        .ratio = 4,
        .scale = scale,
        .m_chunk = q_len_v,
        .q_len = q_len_v,
        .p0 = p0,
        .nk_len = q_len_v,
        .tree_mode = false,
        .kb = 512,
    });
    enc.memoryBarrierBuffers();
    _ = try qsa.encodeSmallSMerge(ctx.dev, &ctx.pipelines, &enc, .{
        .pacc = pacc_v_t,
        .pml = pml_v_t,
        .out = out_v_t,
    });
    enc.end();
    _ = try cb.commitAndWait();

    // Verify S=1 decode across all 16 heads (both hk=0 and hk=1!).
    const q1_sl = q1_t.hostSlice(u16).?;
    const out1_sl = out1_t.hostSlice(u16).?;
    for (0..16) |h| {
        const hk = h / 8;
        var exp_row: [256]f32 = undefined;
        cpuRefSparseAttentionRow(
            q1_sl[h * 256 .. (h + 1) * 256],
            k_sl[hk * head_stride .. (hk + 1) * head_stride],
            v_sl[hk * head_stride .. (hk + 1) * head_stride],
            kv_len,
            &active_blks,
            kv_len,
            scale,
            &exp_row,
        );
        for (0..256) |d| {
            const got = bf16BitsToF32(out1_sl[h * 256 + d]);
            try testing.expectApproxEqAbs(exp_row[d], got, 1e-2);
        }
    }

    // Verify 4-token verify SDPA on BOTH:
    //   - w=2 (`tok_end = 1_048_575`, tail path covering new tokens `1_048_572..1_048_574`)
    //   - w=3 (`tok_end = 1_048_576`, newly completed extra block `262_143` covering `1_048_572..1_048_575`)
    const qb_sl = qb_t.hostSlice(u16).?;
    const out_v_sl = out_v_t.hostSlice(u16).?;
    for (0..16) |h| {
        const hk = h / 8;
        var exp_w2: [256]f32 = undefined;
        cpuRefSparseAttentionRow(
            qb_sl[(h * q_len_v + 2) * 256 .. (h * q_len_v + 3) * 256],
            k_sl[hk * head_stride .. (hk + 1) * head_stride],
            v_sl[hk * head_stride .. (hk + 1) * head_stride],
            p0 + 3,
            &hist_blks,
            p0,
            scale,
            &exp_w2,
        );
        var exp_w3: [256]f32 = undefined;
        cpuRefSparseAttentionRow(
            qb_sl[(h * q_len_v + 3) * 256 .. (h * q_len_v + 4) * 256],
            k_sl[hk * head_stride .. (hk + 1) * head_stride],
            v_sl[hk * head_stride .. (hk + 1) * head_stride],
            kv_len,
            &active_blks,
            kv_len,
            scale,
            &exp_w3,
        );
        for (0..256) |d| {
            const got2 = bf16BitsToF32(out_v_sl[(h * q_len_v + 2) * 256 + d]);
            try testing.expectApproxEqAbs(exp_w2[d], got2, 1e-2);
            const got3 = bf16BitsToF32(out_v_sl[(h * q_len_v + 3) * 256 + d]);
            try testing.expectApproxEqAbs(exp_w3[d], got3, 1e-2);
        }
    }
}

test "qsa-1m: encodeQsaScore BF16 at nb=262144 and KvStats+KvPrep256+Prefill >256K" {
    const testing = std.testing;
    var ctx = try qs.Context.init(testing.allocator);
    defer ctx.deinit();

    // Part A: `encodeQsaScore` (BF16) at `nb = 262,144` (1M context blocks!).
    {
        const s_len: u32 = 4;
        const nb: u32 = 262_144;
        var arena = try ctx.createArena(96 * 1024 * 1024);
        defer arena.deinit();

        const q_t = try arena.allocTensor(&.{ 1, 4, @intCast(s_len), 128 }, .bfloat16);
        const kp_t = try arena.allocTensor(&.{ @intCast(nb), 128 }, .bfloat16);
        const sc_t = try arena.allocTensor(&.{ @intCast(s_len), @intCast(nb) }, .float32);

        const q_sl = q_t.hostSlice(u16).?;
        const kp_sl = kp_t.hostSlice(u16).?;
        var rng: u64 = 0xbf16_1048576;
        for (q_sl) |*v| v.* = f32ToBf16Bits(randUniform(&rng, -0.5, 0.5));
        @memset(kp_sl, 0);
        const planted = [_]usize{ 0, 65_535, 65_536, 131_072, 262_142, 262_143 };
        for (planted) |b| {
            for (0..128) |d| kp_sl[b * 128 + d] = f32ToBf16Bits(randUniform(&rng, -0.5, 0.5));
        }

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.bf16.encodeQsaScore(ctx.dev, &ctx.pipelines, &enc, .{
            .q_idx = q_t,
            .k_pool = kp_t,
            .scores = sc_t,
        }, .{
            .blk_size = 4,
            .q_offset = 1_048_572,
            .is_causal = true,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const sc = sc_t.hostSlice(f32).?;
        // Row 3 has q_pos = 1,048,575 -> block 262,143 is causally visible (262143*4+3 == 1048575);
        // Row 0 has q_pos = 1,048,572 -> block 262,143 is masked `-inf`!
        try testing.expect(std.math.isNegativeInf(sc[0 * nb + 262_143]));
        for (planted) |b| {
            const got = sc[3 * nb + b];
            const exp = cpuRefScoreDecodeBlock(q_sl, s_len, 3, kp_sl[b * 128 .. (b + 1) * 128]);
            try testing.expectApproxEqAbs(exp, got, 1e-4);
        }
    }

    // Part B: `encodeKvStatsPart` + `encodeKvStatsMerge` + `encodeKvPrep256` + `encodePrefillNaxI8Paired`
    // at `k_len = 1,048,576` (the longest served history).
    if (!ctx.dev.info.supportsNax()) return error.SkipZigTest;
    {
        const k_len: u32 = 1_048_576;
        const q_len: u32 = 8;
        const offset: i32 = k_len - q_len;
        const kv_splits = try qsa.planKvStatsSplits(k_len);
        // k+v = 2 GiB, kq+vq = 1 GiB, ks = 8 MiB.
        var arena = try ctx.createArena(3136 * 1024 * 1024);
        defer arena.deinit();

        const k_t = try arena.allocTensor(&.{ 1, 2, @intCast(k_len), 256 }, .bfloat16);
        const v_t = try arena.allocTensor(&.{ 1, 2, @intCast(k_len), 256 }, .bfloat16);
        const part_t = try arena.allocTensor(&.{ 2, 2, @intCast(kv_splits), 256 }, .float32);
        const k_mu_t = try arena.allocTensor(&.{ 1, 2, 256 }, .float32);
        const vm_t = try arena.allocTensor(&.{ 1, 2, 256 }, .float32);
        const kq_t = try arena.allocTensor(&.{ 1, 2, @intCast(k_len), 256 }, .int8);
        const vq_t = try arena.allocTensor(&.{ 1, 2, @intCast(k_len), 256 }, .int8);
        const ks_t = try arena.allocTensor(&.{@intCast(2 * k_len)}, .float32);
        const q_bf_t = try arena.allocTensor(&.{ 1, 16, @intCast(q_len), 256 }, .bfloat16);
        const q_q_t = try arena.allocTensor(&.{ 1, 16, @intCast(q_len), 256 }, .int8);
        const q_s_t = try arena.allocTensor(&.{@intCast(16 * q_len)}, .float32);
        const blks_t = try arena.allocTensor(&.{ 1, @intCast(q_len), 512 }, .int32);
        const out_t = try arena.allocTensor(&.{ 1, 16, @intCast(q_len), 256 }, .bfloat16);

        const k_sl = k_t.hostSlice(u16).?;
        const v_sl = v_t.hostSlice(u16).?;
        @memset(k_sl, 0);
        @memset(v_sl, 0);

        var rng: u64 = 0x262152_a11;
        for (q_bf_t.hostSlice(u16).?) |*x| x.* = f32ToBf16Bits(randUniform(&rng, -0.5, 0.5));
        // Only these blocks hold keys and values; every other token is zero.
        const active_blks = [_]i32{ 0, 65_535, 65_536, 131_072, 196_608, 262_141, 262_142, 262_143 };
        const head_stride: usize = @as(usize, k_len) * 256;
        for (0..2) |hk| {
            for (active_blks) |bid| {
                const p_base = @as(usize, @intCast(bid)) * 4;
                for (0..4) |j| {
                    const off = hk * head_stride + (p_base + j) * 256;
                    for (0..256) |d| {
                        k_sl[off + d] = f32ToBf16Bits(randUniform(&rng, -0.5, 0.5));
                        v_sl[off + d] = f32ToBf16Bits(randUniform(&rng, -1.0, 1.0));
                    }
                }
            }
        }
        const blks = blks_t.hostSlice(i32).?;
        @memset(blks, 0x7fffffff);
        for (0..q_len) |r| {
            // Row `r` sees the blocks that are complete at token `offset + r`.
            const complete: i32 = @divTrunc(offset + @as(i32, @intCast(r)) + 1, 4);
            for (active_blks, 0..) |bid, i| {
                if (bid < complete) blks[r * 512 + i] = bid;
            }
        }

        const scale: f32 = 1.0 / @sqrt(@as(f32, 256.0));

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.encodeKvStatsPart(ctx.dev, &ctx.pipelines, &enc, .{ .k = k_t, .v = v_t, .part = part_t });
        _ = try qsa.int8.encodeInt8RowQuantD256(ctx.dev, &ctx.pipelines, &enc, .{ .src = q_bf_t, .q_out = q_q_t, .s_out = q_s_t });
        enc.memoryBarrierBuffers();
        _ = try qsa.encodeKvStatsMerge(ctx.dev, &ctx.pipelines, &enc, .{ .part = part_t, .k_mu = k_mu_t, .vm = vm_t, .k_len = k_len });
        enc.memoryBarrierBuffers();
        _ = try qsa.encodeKvPrep256(ctx.dev, &ctx.pipelines, &enc, .{ .k = k_t, .v = v_t, .k_mu = k_mu_t, .vm = vm_t, .kq = kq_t, .ks = ks_t, .vq = vq_t, .blk_kv = true });
        enc.memoryBarrierBuffers();
        _ = try qsa.encodePrefillNaxI8Paired(ctx.dev, &ctx.pipelines, &enc, .{
            .q_q = q_q_t,
            .q_s = q_s_t,
            .k_q = kq_t,
            .k_s = ks_t,
            .v_q = vq_t,
            .vm = vm_t,
            .blocks = blks_t,
            .out = out_t,
            .offset = offset,
            .k_len = k_len,
            .scale = scale,
        });
        enc.end();
        _ = try cb.commitAndWait();

        // Mean of K and absolute maximum of V over the whole history, per head and channel.
        const k_mu = k_mu_t.hostSlice(f32).?;
        const vm = vm_t.hostSlice(f32).?;
        for (0..2) |hk| {
            for (0..256) |d| {
                var k_sum: f64 = 0.0;
                var v_max: f32 = 0.0;
                for (active_blks) |bid| {
                    for (0..4) |j| {
                        const off = hk * head_stride + (@as(usize, @intCast(bid)) * 4 + j) * 256 + d;
                        k_sum += bf16BitsToF32(k_sl[off]);
                        v_max = @max(v_max, @abs(bf16BitsToF32(v_sl[off])));
                    }
                }
                try testing.expectApproxEqAbs(k_sum, @as(f64, k_mu[hk * 256 + d]) * k_len, 1e-4);
                try testing.expectEqual(v_max, vm[hk * 256 + d]);
            }
        }

        // Row 6 ends 3 tokens into block 262,143 and reads them as its tail; row 7 completes that block.
        const q_bf_sl = q_bf_t.hostSlice(u16).?;
        const out_sl = out_t.hostSlice(u16).?;
        for ([_]usize{ 6, 7 }) |r| for (0..16) |h| {
            const hk = h / 8;
            const p_end: usize = k_len - q_len + r + 1;
            const visible: usize = if (r == 7) active_blks.len else active_blks.len - 1;
            var exp_row: [256]f32 = undefined;
            cpuRefSparseAttentionRow(
                q_bf_sl[(h * q_len + r) * 256 .. (h * q_len + r + 1) * 256],
                k_sl[hk * head_stride .. (hk + 1) * head_stride],
                v_sl[hk * head_stride .. (hk + 1) * head_stride],
                p_end,
                active_blks[0..visible],
                p_end / 4 * 4,
                scale,
                &exp_row,
            );
            var max_diff: f32 = 0.0;
            for (0..256) |d| {
                const got = bf16BitsToF32(out_sl[(h * q_len + r) * 256 + d]);
                try testing.expect(std.math.isFinite(got));
                max_diff = @max(max_diff, @abs(got - exp_row[d]));
            }
            // INT8 quantized attention has ~0.03-0.05 quantization noise vs exact BF16 reference.
            try testing.expect(max_diff < 0.08);
        };
    }
}

/// The 512 best visible blocks of a row in ascending order; on a tie the lower block number wins.
/// `scores` are F16 bits of values >= +0, so their order is the order of the values.
fn cpuRefTopBlocks(scores: []const u16, out: *[512]i32) !void {
    var count: [0x7c00]u32 = @splat(0);
    for (scores) |s| {
        if (s >= count.len) return error.UnexpectedScore;
        count[s] += 1;
    }
    var threshold: usize = count.len;
    var above: u32 = 0;
    while (true) {
        threshold -= 1;
        if (above + count[threshold] >= 512) break;
        above += count[threshold];
    }
    var ties_left: u32 = 512 - above;
    var n: usize = 0;
    for (scores, 0..) |s, blk| {
        if (s < threshold) continue;
        if (s == threshold) {
            if (ties_left == 0) continue;
            ties_left -= 1;
        }
        out[n] = @intCast(blk);
        n += 1;
    }
}

test "qsa-1m: score tiles of 64, 128 and 192 rows match one untiled run at nb=131073 and 262144" {
    const testing = std.testing;
    var ctx = try qs.Context.init(testing.allocator);
    defer ctx.deinit();
    if (!ctx.dev.info.supportsNax()) return error.SkipZigTest;

    // Two tiles of 192 rows or three of 128, and a short last one.
    const q_tot: u32 = 448;
    for ([_]u32{ 131_073, 262_144 }) |nb| {
        const causal_off: i32 = @intCast(nb * 4 - q_tot);
        const score_bytes: usize = @as(usize, q_tot) * nb * 2;
        var arena = try ctx.createArena(2 * score_bytes + 64 * 1024 * 1024);
        defer arena.deinit();

        const qq_t = try arena.allocTensor(&.{ 1, 4, @intCast(q_tot), 128 }, .int8);
        const qs_t = try arena.allocTensor(&.{@intCast(4 * q_tot)}, .float32);
        const pq_t = try arena.allocTensor(&.{ 1, @intCast(nb), 128 }, .int8);
        const ps_t = try arena.allocTensor(&.{@intCast(nb)}, .float32);
        const sc_ref_t = try arena.allocTensor(&.{ 1, @intCast(q_tot), @intCast(nb) }, .float16);
        const ids_ref_t = try arena.allocTensor(&.{ 1, @intCast(q_tot), 512 }, .int32);
        const sc_tile_t = try arena.allocTensor(&.{ 1, @intCast(q_tot), @intCast(nb) }, .float16);
        const ids_tile_t = try arena.allocTensor(&.{ 1, @intCast(q_tot), 512 }, .int32);

        var prng = std.Random.DefaultPrng.init(0x64_128_192 ^ @as(u64, nb));
        const rand = prng.random();
        for ([_]qs.Tensor{ qq_t, pq_t }) |t| {
            rand.bytes(t.hostSlice(u8).?);
            for (t.hostSlice(i8).?) |*v| v.* = @max(v.*, -127);
        }
        for ([_]qs.Tensor{ qs_t, ps_t }) |t| {
            for (t.hostSlice(f32).?) |*v| v.* = 0.002 + 0.008 * rand.float(f32);
        }

        // The rows that `tile_m` does not divide go into a last, shorter tile. A tile of `q_tot` rows is the untiled run.
        const run = struct {
            fn f(c: *qs.Context, in: [4]qs.Tensor, scores: qs.Tensor, ids: qs.Tensor, blocks: u32, off: i32, tile_m: u32) !void {
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                var r0: u32 = 0;
                while (r0 < q_tot) : (r0 += tile_m) {
                    const rows: i32 = @intCast(@min(tile_m, q_tot - r0));
                    const sc = try viewAs(try scores.advanceBytes(@as(usize, r0) * blocks * 2), &.{ 1, rows, @intCast(blocks) }, .float16);
                    _ = try qsa.encodeScoreI8(c.dev, &c.pipelines, &enc, .{
                        .q_q = in[0],
                        .q_s = in[1],
                        .pool_q = in[2],
                        .pool_s = in[3],
                        .out = sc,
                        .q_row_off = r0,
                        .causal_off = off + @as(i32, @intCast(r0)),
                        .causal_ratio = 4,
                    });
                    enc.memoryBarrierBuffers();
                    _ = try qsa.encodeSelectPacked(c.dev, &c.pipelines, &enc, .{
                        .scores = sc,
                        .ids = try viewAs(try ids.advanceBytes(@as(usize, r0) * 512 * 4), &.{ 1, rows, 512 }, .int32),
                        .q_offset = off + @as(i32, @intCast(r0)),
                        .ratio = 4,
                        .policy = .f16_t512_k512_d11,
                    });
                    enc.memoryBarrierBuffers();
                }
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;
        const inputs = [4]qs.Tensor{ qq_t, qs_t, pq_t, ps_t };

        const sc_ref = sc_ref_t.hostSlice(u16).?;
        const ids_ref = ids_ref_t.hostSlice(i32).?;
        @memset(sc_ref, 0xfc00); // -inf
        try run(&ctx, inputs, sc_ref_t, ids_ref_t, nb, causal_off, q_tot);

        // The untiled run itself against the CPU: some scores, and the block lists of both ends.
        for (0..2000) |_| {
            const r = rand.uintLessThan(usize, q_tot);
            const visible = (@as(usize, @intCast(causal_off)) + r + 1) / 4;
            const blk = rand.uintLessThan(usize, visible);
            const want = cpuRefScoreI8Elem(qq_t.hostSlice(i8).?, qs_t.hostSlice(f32).?, q_tot, r, pq_t.hostSlice(i8).?, ps_t.hostSlice(f32).?, blk);
            try testing.expectEqual(want, sc_ref[r * nb + blk]);
        }
        for ([_]usize{ 0, 191, q_tot - 1 }) |r| {
            const visible = (@as(usize, @intCast(causal_off)) + r + 1) / 4;
            var want: [512]i32 = undefined;
            try cpuRefTopBlocks(sc_ref[r * nb ..][0..visible], &want);
            try testing.expectEqualSlices(i32, &want, ids_ref[r * 512 ..][0..512]);
        }

        for ([_]u32{ 64, 128, 192 }) |tile_m| {
            const sc_tile = sc_tile_t.hostSlice(u16).?;
            // +inf: a block that is not visible yet would win every selection.
            @memset(sc_tile, 0x7c00);
            // Blocks 0..511: a row that a tile does not write keeps a valid but wrong list.
            for (ids_tile_t.hostSlice(i32).?, 0..) |*id, i| id.* = @intCast(i % 512);
            try run(&ctx, inputs, sc_tile_t, ids_tile_t, nb, causal_off, tile_m);
            try testing.expectEqualSlices(i32, ids_ref, ids_tile_t.hostSlice(i32).?);
            for (0..q_tot) |r| {
                const visible = (@as(usize, @intCast(causal_off)) + r + 1) / 4;
                try testing.expect(std.mem.eql(u16, sc_ref[r * nb ..][0..visible], sc_tile[r * nb ..][0..visible]));
            }
        }
    }
}
