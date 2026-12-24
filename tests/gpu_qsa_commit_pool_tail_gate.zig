// SPDX-License-Identifier: Apache-2.0
//! GPU 0-ULP Parity, f64 Oracle, Mutant, and M5 Ultra A/B/B/A Speed Gate for
//! `qsa_commit_pool_tail_bf16` (`turbonax_qsa.encodeCommitPoolTail`).
//!
//! Reference baseline: exact 7-barrier QSA commit chain used in Qwen4 (`concatAxis2 -> cast
//! -> reduceAxis(.mean, .fast_lossless) -> cast -> rmsNorm(.fast_lossless) -> rope(.mlx)
//! -> copyStrided(pool)` + tail `copyStrided`), including `ropeDynamic` when `pos_base > 0`.
//!
//! Filter prefixes:
//!   - `gpu-qsa-commit-parity:` — 0-ULP parity across all 32 `(t_len, n_rows)` spec-commit combos,
//!     `nb_cached = 0` & `4431`, `pos_base = 17700` (MTP), `n_rows = 4096` (prefill), pool_cap
//!     clamping (partial / full+rem / full+no-rem), signed-zero edge, 10-layer concurrent wave,
//!     independent f64 oracle, and 3 core-math GPU source mutants.
//!   - `gpu-qsa-commit-abba:` — 0-ULP parity + A/B/B/A M5 Ultra timing comparing 1-dispatch fused
//!     `encodeCommitPoolTail` vs the 7-barrier baseline chain across 10-layer concurrent commit,
//!     decode, and prefill shapes.

const std = @import("std");
const qs = @import("quicksilver");
const qsa = @import("turbonax_qsa");
const harness = @import("gpu_gate_harness.zig");

const allocGuardedTensor = harness.allocGuardedTensor;
const f32ToBf16Bits = harness.f32ToBf16Bits;
const bf16BitsToF32 = harness.bf16BitsToF32;
const splitmix64 = harness.splitmix64;
const medianUs = harness.medianUs;

const RATIO: u32 = qsa.commit_pool_tail.RATIO;
const IDX_DIM: u32 = qsa.commit_pool_tail.IDX_DIM;
const ROPE_DIMS: u32 = qsa.commit_pool_tail.ROPE_DIMS;

const ABBA_WARMUP = harness.ABBA_WARMUP;
const ABBA_ROUNDS = harness.ABBA_ROUNDS;
const ABBA_ITERS_PER_ROUND = harness.ABBA_ITERS_PER_ROUND;
const MIN_WARMUP_US: f64 = 60_000.0;

const CANARY_A: u16 = 0x5A5A;
const CANARY_B: u16 = 0xA5A5;
const CANARY_ALT: u16 = 0x3C3C;

fn fillBf16(dst: []u16, seed: u64, mag: f32) void {
    var s = seed;
    for (dst) |*v| {
        s = splitmix64(s +% 0x9E3779B97F4A7C15);
        const u: f32 = @as(f32, @floatFromInt(s & 0xFFFF)) / 65535.0;
        v.* = f32ToBf16Bits((u * 2.0 - 1.0) * mag);
    }
}

fn fillPosNormBf16(dst: []u16, seed: u64) void {
    var s = seed;
    for (dst) |*v| {
        s = splitmix64(s +% 0x9E3779B97F4A7C15);
        const u: f32 = @as(f32, @floatFromInt(s & 0xFFFF)) / 65535.0;
        v.* = f32ToBf16Bits(0.25 + u * 1.75);
    }
}

fn viewAs(base: qs.Tensor, shape: []const i32, dtype: qs.DType) !qs.Tensor {
    var v = try qs.Tensor.initContiguous(base.mtlBuf(), base.byteOffset(), base.hostPtr(), shape, dtype);
    v.owner = base.owner;
    return v;
}

const BaselineScratch = struct {
    cat_buf: qs.Tensor,
    in_f32: qs.Tensor,
    mean_f32: qs.Tensor,
    mean_bf16: qs.Tensor,
    norm_bf16: qs.Tensor,
    rot_bf16: qs.Tensor,
    offs_i32: qs.Tensor,

    fn alloc(arena: *qs.Arena, max_cat_rows: u32, max_new_blocks: u32) !BaselineScratch {
        const mc: i32 = @intCast(@max(max_cat_rows, 1));
        const mn: i32 = @intCast(@max(max_new_blocks, 1));
        return .{
            .cat_buf = try arena.allocTensor(&.{ mc, @intCast(IDX_DIM) }, .bfloat16),
            .in_f32 = try arena.allocTensor(&.{ mn, @intCast(RATIO), @intCast(IDX_DIM) }, .float32),
            .mean_f32 = try arena.allocTensor(&.{ mn, @intCast(IDX_DIM) }, .float32),
            .mean_bf16 = try arena.allocTensor(&.{ mn, @intCast(IDX_DIM) }, .bfloat16),
            .norm_bf16 = try arena.allocTensor(&.{ mn, @intCast(IDX_DIM) }, .bfloat16),
            .rot_bf16 = try arena.allocTensor(&.{ mn, @intCast(IDX_DIM) }, .bfloat16),
            .offs_i32 = try arena.allocTensor(&.{mn}, .int32),
        };
    }
};

/// Exact 7-barrier baseline QSA commit chain matching Qwen4 `metal_executor.zig` Wave 2a+C+D
/// and `drafter_mtp.zig` `encodeQsaAppendRawKeys`.
fn encodeBaselineSingleLayer(
    dev: qs.Device,
    pcache: *qs.PipelineCache,
    enc: *qs.Encoder,
    sc: *const BaselineScratch,
    k_raw: qs.Tensor,
    idx_k_norm: qs.Tensor,
    k_pool: qs.Tensor,
    raw_tail: qs.Tensor,
    n_rows: u32,
    t_len: u32,
    nb_cached: u32,
    pos_base: u32,
    eps: f32,
    rope_theta: f32,
) !void {
    const cat_len = t_len + n_rows;
    const n_new = cat_len / RATIO;
    const rem = cat_len % RATIO;
    const pool_cap: u32 = @intCast(k_pool.shape[0]);
    const n_new_clamped: u32 = if (nb_cached < pool_cap) @min(n_new, pool_cap - nb_cached) else 0;

    var cat_view = try viewAs(k_raw, &.{ @intCast(n_rows), @intCast(IDX_DIM) }, .bfloat16);
    if (t_len > 0) {
        const tail_src = try viewAs(raw_tail, &.{ @intCast(t_len), @intCast(IDX_DIM) }, .bfloat16);
        const cat_dst = try viewAs(sc.cat_buf, &.{ @intCast(cat_len), @intCast(IDX_DIM) }, .bfloat16);
        try qs.ops.concatAxis2(dev, pcache, enc, tail_src, cat_view, cat_dst, 1, t_len, n_rows, IDX_DIM);
        enc.memoryBarrierBuffers();
        cat_view = cat_dst;
    }

    if (n_new_clamped > 0) {
        const nn: i32 = @intCast(n_new_clamped);
        const full_k_3d = try viewAs(cat_view, &.{ nn, @intCast(RATIO), @intCast(IDX_DIM) }, .bfloat16);
        const in_f32 = try viewAs(sc.in_f32, &.{ nn, @intCast(RATIO), @intCast(IDX_DIM) }, .float32);
        const mean_f32 = try viewAs(sc.mean_f32, &.{ nn, @intCast(IDX_DIM) }, .float32);
        const mean_bf16 = try viewAs(sc.mean_bf16, &.{ nn, @intCast(IDX_DIM) }, .bfloat16);
        const norm_bf16 = try viewAs(sc.norm_bf16, &.{ nn, @intCast(IDX_DIM) }, .bfloat16);
        const rot_bf16 = try viewAs(sc.rot_bf16, &.{ nn, @intCast(IDX_DIM) }, .bfloat16);

        try qs.ops.cast(dev, pcache, enc, full_k_3d, in_f32);
        enc.memoryBarrierBuffers();
        try qs.ops.reduceAxis(dev, pcache, enc, in_f32, mean_f32, 1, .mean, .fast_lossless);
        enc.memoryBarrierBuffers();
        try qs.ops.cast(dev, pcache, enc, mean_f32, mean_bf16);
        enc.memoryBarrierBuffers();
        try qs.ops.rmsNorm(dev, pcache, enc, mean_bf16, idx_k_norm, norm_bf16, eps, .fast_lossless);
        enc.memoryBarrierBuffers();

        if (pos_base == 0) {
            const n4 = try viewAs(norm_bf16, &.{ 1, 1, nn, @intCast(IDX_DIM) }, .bfloat16);
            const r4 = try viewAs(rot_bf16, &.{ 1, 1, nn, @intCast(IDX_DIM) }, .bfloat16);
            try qs.ops.rope(dev, pcache, enc, n4, r4, ROPE_DIMS, false, rope_theta, @floatFromInt(RATIO), @intCast(nb_cached), .mlx);
        } else if (n_new_clamped == 1) {
            const abs_blk: i32 = @intCast(pos_base + nb_cached * RATIO);
            const n4 = try viewAs(norm_bf16, &.{ 1, 1, 1, @intCast(IDX_DIM) }, .bfloat16);
            const r4 = try viewAs(rot_bf16, &.{ 1, 1, 1, @intCast(IDX_DIM) }, .bfloat16);
            try qs.ops.rope(dev, pcache, enc, n4, r4, ROPE_DIMS, false, rope_theta, 1.0, abs_blk, .mlx);
        } else {
            const offs = try viewAs(sc.offs_i32, &.{nn}, .int32);
            const os = offs.hostSlice(i32).?;
            for (0..n_new_clamped) |bi| {
                os[bi] = @intCast(pos_base + (nb_cached + @as(u32, @intCast(bi))) * RATIO);
            }
            const n4 = try viewAs(norm_bf16, &.{ nn, 1, 1, @intCast(IDX_DIM) }, .bfloat16);
            const r4 = try viewAs(rot_bf16, &.{ nn, 1, 1, @intCast(IDX_DIM) }, .bfloat16);
            try qs.ops.ropeDynamic(dev, pcache, enc, n4, offs, r4, ROPE_DIMS, false, rope_theta, 1.0, .mlx);
        }
        enc.memoryBarrierBuffers();

        const pool_off_b: usize = @as(usize, nb_cached) * @as(usize, IDX_DIM) * 2;
        const dst_pool = try k_pool.advanceBytes(pool_off_b);
        const dst_v = try viewAs(dst_pool, &.{ nn, @intCast(IDX_DIM) }, .bfloat16);
        try qs.ops.copyStrided(dev, pcache, enc, rot_bf16, dst_v);
    }

    if (rem > 0) {
        const rem_off_b: usize = @as(usize, n_new * RATIO) * @as(usize, IDX_DIM) * 2;
        const rem_src_raw = try cat_view.advanceBytes(rem_off_b);
        const rem_src = try viewAs(rem_src_raw, &.{ @intCast(rem), @intCast(IDX_DIM) }, .bfloat16);
        const rem_dst = try viewAs(raw_tail, &.{ @intCast(rem), @intCast(IDX_DIM) }, .bfloat16);
        try qs.ops.copyStrided(dev, pcache, enc, rem_src, rem_dst);
    }
}

/// Independent f64 oracle checking newly committed pool blocks against BF16 rounding tolerance.
fn verifyPoolF64Oracle(
    old_tail_bits: []const u16,
    k_raw_bits: []const u16,
    idx_k_norm_bits: []const u16,
    got_pool_bits: []const u16,
    t_len: u32,
    nb_cached: u32,
    n_new_clamped: u32,
    pos_base: u32,
    eps: f32,
    rope_theta: f32,
) !void {
    const dim: usize = IDX_DIM;
    const half_d: usize = ROPE_DIMS / 2;
    const log2_theta: f64 = @log2(@as(f64, rope_theta));

    var mean_row: [IDX_DIM]f64 = undefined;
    var norm_row: [IDX_DIM]f64 = undefined;

    for (0..n_new_clamped) |b| {
        var ss: f64 = 0.0;
        for (0..dim) |d| {
            var sum: f64 = 0.0;
            for (0..RATIO) |j| {
                const cat_r = b * RATIO + j;
                const bits: u16 = if (cat_r < t_len)
                    old_tail_bits[cat_r * dim + d]
                else
                    k_raw_bits[(cat_r - t_len) * dim + d];
                sum += @as(f64, bf16BitsToF32(bits));
            }
            const m_bf = f32ToBf16Bits(@floatCast(sum * 0.25));
            const mf: f64 = @as(f64, bf16BitsToF32(m_bf));
            mean_row[d] = mf;
            ss += mf * mf;
        }
        const inv_rms: f64 = 1.0 / @sqrt(ss / 128.0 + @as(f64, eps));
        for (0..dim) |d| {
            const w: f64 = @as(f64, bf16BitsToF32(idx_k_norm_bits[d]));
            const nf_bf = f32ToBf16Bits(@floatCast((mean_row[d] * inv_rms) * w));
            norm_row[d] = @as(f64, bf16BitsToF32(nf_bf));
        }

        const pos: f64 = @floatFromInt(pos_base + (nb_cached + @as(u32, @intCast(b))) * RATIO);
        const got_row = got_pool_bits[(nb_cached + b) * dim .. (nb_cached + b + 1) * dim];
        for (0..dim) |d| {
            const pair_i: usize = if (d < half_d) d else if (d < ROPE_DIMS) d - half_d else 0;
            const pair_mag: f64 = if (d < ROPE_DIMS)
                @sqrt(norm_row[pair_i] * norm_row[pair_i] + norm_row[pair_i + half_d] * norm_row[pair_i + half_d])
            else
                0.0;
            const want_f64: f64 = if (d < half_d) blk: {
                const inv_f = std.math.exp2(-(@as(f64, @floatFromInt(d)) / 32.0) * log2_theta);
                const th = pos * inv_f;
                break :blk norm_row[d] * @cos(th) - norm_row[d + half_d] * @sin(th);
            } else if (d < ROPE_DIMS) blk: {
                const i = d - half_d;
                const inv_f = std.math.exp2(-(@as(f64, @floatFromInt(i)) / 32.0) * log2_theta);
                const th = pos * inv_f;
                break :blk norm_row[i] * @sin(th) + norm_row[d] * @cos(th);
            } else norm_row[d];

            const got_f64: f64 = @as(f64, bf16BitsToF32(got_row[d]));
            // For rotated dims, `fast::cos/sin` at large `pos` (~17K) has trig error proportional
            // to pair magnitude `hypot(x_lo, x_hi)` even when cancellation makes `|want_f64|` tiny.
            const tol = if (d < ROPE_DIMS)
                @max(@as(f64, 1.5e-2) * @abs(want_f64), 2.5e-3 * pair_mag + 1e-4)
            else
                @max(@as(f64, 1e-2) * @abs(want_f64), 1e-4);
            if (@abs(got_f64 - want_f64) > tol) {
                std.debug.print("[F64-ORACLE FAIL] blk={d} d={d} want={d:.6} got={d:.6} tol={d:.6}\n", .{ b, d, want_f64, got_f64, tol });
                return error.OracleMismatch;
            }
        }
    }
}

const CaseConfig = struct {
    label: []const u8,
    n_rows: u32,
    t_len: u32,
    nb_cached: u32,
    pool_cap: u32,
    tail_cap: u32 = RATIO,
    pos_base: u32 = 0,
    eps: f32 = 1e-6,
    rope_theta: f32 = 10_000_000.0,
    seed: u64,
    all_neg_zero: bool = false,
};

fn runParityCase(ctx: *qs.Context, arena: *qs.Arena, cfg: CaseConfig) !void {
    try arena.reset();
    const dim: usize = IDX_DIM;
    const cat_len = cfg.t_len + cfg.n_rows;
    const n_new = cat_len / RATIO;
    const rem = cat_len % RATIO;
    const n_new_clamped: u32 = if (cfg.nb_cached < cfg.pool_cap) @min(n_new, cfg.pool_cap - cfg.nb_cached) else 0;

    const k_raw = try arena.allocTensor(&.{ @intCast(cfg.n_rows), @intCast(IDX_DIM) }, .bfloat16);
    const idx_k_norm = try arena.allocTensor(&.{@intCast(IDX_DIM)}, .bfloat16);

    const k_raw_s = k_raw.hostSlice(u16).?;
    const norm_s = idx_k_norm.hostSlice(u16).?;
    if (cfg.all_neg_zero) {
        @memset(k_raw_s, 0x8000); // -0.0 bf16
        @memset(norm_s, f32ToBf16Bits(1.0));
    } else {
        fillBf16(k_raw_s, cfg.seed ^ 0x1111, 2.5);
        fillPosNormBf16(norm_s, cfg.seed ^ 0x2222);
    }

    const old_tail_init = try std.testing.allocator.alloc(u16, @as(usize, cfg.tail_cap) * dim);
    defer std.testing.allocator.free(old_tail_init);
    @memset(old_tail_init, CANARY_A);
    if (cfg.t_len > 0) {
        if (cfg.all_neg_zero) {
            @memset(old_tail_init[0 .. @as(usize, cfg.t_len) * dim], 0x8000);
        } else {
            fillBf16(old_tail_init[0 .. @as(usize, cfg.t_len) * dim], cfg.seed ^ 0x3333, 2.5);
        }
    }

    const pool_v1 = try allocGuardedTensor(arena, &.{ @intCast(cfg.pool_cap), @intCast(IDX_DIM) }, .bfloat16, false);
    const pool_v2 = try allocGuardedTensor(arena, &.{ @intCast(cfg.pool_cap), @intCast(IDX_DIM) }, .bfloat16, true);
    const tail_v1 = try allocGuardedTensor(arena, &.{ @intCast(cfg.tail_cap), @intCast(IDX_DIM) }, .bfloat16, false);
    const tail_v2 = try allocGuardedTensor(arena, &.{ @intCast(cfg.tail_cap), @intCast(IDX_DIM) }, .bfloat16, true);

    // Fill pools and tails with distinct V1/V2 sentinels so unwritten regions & guard tails are strictly audited.
    try pool_v1.resetSentinel();
    try pool_v2.resetSentinel();
    try tail_v1.resetSentinel();
    try tail_v2.resetSentinel();
    // Seed valid existing tail rows `0..t_len` identically in both arms.
    if (cfg.t_len > 0) {
        @memcpy(tail_v1.view.hostSlice(u16).?[0 .. @as(usize, cfg.t_len) * dim], old_tail_init[0 .. @as(usize, cfg.t_len) * dim]);
        @memcpy(tail_v2.view.hostSlice(u16).?[0 .. @as(usize, cfg.t_len) * dim], old_tail_init[0 .. @as(usize, cfg.t_len) * dim]);
    }

    const sc = try BaselineScratch.alloc(arena, cat_len, @max(n_new_clamped, 1));

    // Run baseline Wave C chain.
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try encodeBaselineSingleLayer(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            &sc,
            k_raw,
            idx_k_norm,
            pool_v1.view,
            tail_v1.view,
            cfg.n_rows,
            cfg.t_len,
            cfg.nb_cached,
            cfg.pos_base,
            cfg.eps,
            cfg.rope_theta,
        );
        enc.end();
        _ = try cb.commitAndWait();
    }

    // Run fused 1-dispatch KGDAG.
    var res: qsa.CommitPoolTailResult = undefined;
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        res = try qsa.encodeCommitPoolTail(ctx.dev, &ctx.pipelines, &enc, .{
            .k_raw = k_raw,
            .idx_k_norm = idx_k_norm,
            .k_pool = pool_v2.view,
            .raw_tail = tail_v2.view,
            .t_len = cfg.t_len,
            .nb_cached = cfg.nb_cached,
            .pos_base = cfg.pos_base,
            .eps = cfg.eps,
            .rope_theta = cfg.rope_theta,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }

    try std.testing.expectEqual(n_new_clamped, res.n_new_clamped);
    try std.testing.expectEqual(cfg.nb_cached + n_new_clamped, res.new_nb_cached);
    try std.testing.expectEqual(rem, res.new_tail_len);
    if (n_new_clamped == 0 and rem == 0) {
        try std.testing.expect(res.dispatch == null);
    } else {
        try std.testing.expect(res.dispatch != null);
    }

    // Audit pool: written rows `[nb_cached .. nb_cached + n_new_clamped)` must be 0-ULP identical;
    // all other rows and guard tails MUST remain untouched at their arm sentinels.
    const p1_all = pool_v1.raw.hostSlice(u16).?;
    const p2_all = pool_v2.raw.hostSlice(u16).?;
    const write_lo: usize = @as(usize, cfg.nb_cached) * dim;
    const write_hi: usize = @as(usize, cfg.nb_cached + n_new_clamped) * dim;
    for (0..pool_v1.elems) |i| {
        if (i >= write_lo and i < write_hi) {
            if (p1_all[i] != p2_all[i]) {
                std.debug.print("[POOL MISMATCH {s}] idx={d} (blk={d}, d={d}) v1=0x{x:0>4} ({d:.6}) v2=0x{x:0>4} ({d:.6})\n", .{
                    cfg.label, i, i / dim, i % dim, p1_all[i], bf16BitsToF32(p1_all[i]), p2_all[i], bf16BitsToF32(p2_all[i]),
                });
                return error.BitMismatch;
            }
        } else {
            if (p1_all[i] != CANARY_A or p2_all[i] != CANARY_B) {
                std.debug.print("[POOL UNWRITTEN CORRUPT {s}] idx={d} v1=0x{x:0>4} v2=0x{x:0>4}\n", .{ cfg.label, i, p1_all[i], p2_all[i] });
                return error.UnwrittenLogicalSlotModified;
            }
        }
    }
    for (pool_v1.elems..p1_all.len) |i| {
        if (p1_all[i] != CANARY_A or p2_all[i] != CANARY_B) return error.GuardTailCorrupted;
    }

    // Audit in-place raw_tail:
    // - Rows `0..rem` must match 0-ULP between baseline and v2 (and when `n_new == 0`, rows `0..t_len`
    //   must remain bit-identical to `old_tail_init`).
    // - Rows `max(rem, t_len)..tail_cap` must remain untouched at their arm sentinels, and guard tails untouched.
    const t1_all = tail_v1.raw.hostSlice(u16).?;
    const t2_all = tail_v2.raw.hostSlice(u16).?;
    const rem_elems: usize = @as(usize, rem) * dim;
    const active_tail_rows: usize = @max(rem, cfg.t_len);
    const active_tail_elems: usize = active_tail_rows * dim;
    for (0..rem_elems) |i| {
        if (t1_all[i] != t2_all[i]) {
            std.debug.print("[TAIL MISMATCH {s}] idx={d} (row={d}, d={d}) v1=0x{x:0>4} v2=0x{x:0>4}\n", .{
                cfg.label, i, i / dim, i % dim, t1_all[i], t2_all[i],
            });
            return error.BitMismatch;
        }
    }
    if (n_new == 0 and cfg.t_len > 0) {
        for (0..@as(usize, cfg.t_len) * dim) |i| {
            if (t2_all[i] != old_tail_init[i]) {
                std.debug.print("[TAIL PRESERVE FAIL {s}] idx={d} got=0x{x:0>4} want=0x{x:0>4}\n", .{ cfg.label, i, t2_all[i], old_tail_init[i] });
                return error.BitMismatch;
            }
        }
    }
    for (active_tail_elems..tail_v1.elems) |i| {
        if (t1_all[i] != CANARY_A or t2_all[i] != CANARY_B) {
            std.debug.print("[TAIL UNWRITTEN CORRUPT {s}] idx={d} v1=0x{x:0>4} v2=0x{x:0>4}\n", .{ cfg.label, i, t1_all[i], t2_all[i] });
            return error.UnwrittenLogicalSlotModified;
        }
    }
    for (tail_v1.elems..t1_all.len) |i| {
        if (t1_all[i] != CANARY_A or t2_all[i] != CANARY_B) return error.GuardTailCorrupted;
    }

    // Independent f64 oracle check on newly written pool blocks.
    if (n_new_clamped > 0) {
        try verifyPoolF64Oracle(
            old_tail_init,
            k_raw_s,
            norm_s,
            pool_v2.view.hostSlice(u16).?,
            cfg.t_len,
            cfg.nb_cached,
            n_new_clamped,
            cfg.pos_base,
            cfg.eps,
            cfg.rope_theta,
        );
    }
}

fn verifyMutants(ctx: *qs.Context, arena: *qs.Arena) !void {
    try arena.reset();
    const allocator = std.testing.allocator;
    const bundle = qsa.commitPoolTailBundle();
    const dim: usize = IDX_DIM;

    // Shape with BOTH pool blocks (`n_new = 2`) and trailing rows (`rem = 3`) + non-zero `t_len = 3`:
    const n_rows: u32 = 8;
    const t_len: u32 = 3;
    const nb_cached: u32 = 12;
    const pool_cap: u32 = 24;
    const n_new_clamped: u32 = 2;
    const rem: u32 = 3;
    const eps: f32 = 1e-6;
    const rope_theta: f32 = 10_000_000.0;

    const k_raw = try arena.allocTensor(&.{ n_rows, IDX_DIM }, .bfloat16);
    const idx_k_norm = try arena.allocTensor(&.{IDX_DIM}, .bfloat16);
    fillBf16(k_raw.hostSlice(u16).?, 0xBEEF_0001, 2.5);
    fillPosNormBf16(idx_k_norm.hostSlice(u16).?, 0xBEEF_0002);

    const old_tail = try allocator.alloc(u16, @as(usize, t_len) * dim);
    defer allocator.free(old_tail);
    fillBf16(old_tail, 0xBEEF_0003, 2.5);

    const pool_v1 = try allocGuardedTensor(arena, &.{ pool_cap, IDX_DIM }, .bfloat16, false);
    const pool_v2 = try allocGuardedTensor(arena, &.{ pool_cap, IDX_DIM }, .bfloat16, true);
    const tail_v1 = try allocGuardedTensor(arena, &.{ RATIO, IDX_DIM }, .bfloat16, false);
    const tail_v2 = try allocGuardedTensor(arena, &.{ RATIO, IDX_DIM }, .bfloat16, true);

    try pool_v1.resetSentinel();
    try tail_v1.resetSentinel();
    @memcpy(tail_v1.view.hostSlice(u16).?[0 .. @as(usize, t_len) * dim], old_tail);

    const sc = try BaselineScratch.alloc(arena, t_len + n_rows, n_new_clamped);
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try encodeBaselineSingleLayer(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            &sc,
            k_raw,
            idx_k_norm,
            pool_v1.view,
            tail_v1.view,
            n_rows,
            t_len,
            nb_cached,
            0,
            eps,
            rope_theta,
        );
        enc.end();
        _ = try cb.commitAndWait();
    }

    // Positive control with TWO distinct sentinel fills (primary + alt).
    const ctrl_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, bundle);
    for ([_]u16{ CANARY_B, CANARY_ALT }) |sent| {
        @memset(pool_v2.raw.hostSlice(u16).?, sent);
        @memset(tail_v2.raw.hostSlice(u16).?, sent);
        @memcpy(tail_v2.view.hostSlice(u16).?[0 .. @as(usize, t_len) * dim], old_tail);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.encodeCommitPoolTailWithPso(&enc, ctrl_pso, .{
            .k_raw = k_raw,
            .idx_k_norm = idx_k_norm,
            .k_pool = pool_v2.view,
            .raw_tail = tail_v2.view,
            .t_len = t_len,
            .nb_cached = nb_cached,
            .eps = eps,
            .rope_theta = rope_theta,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const p1 = pool_v1.view.hostSlice(u16).?;
        const p2 = pool_v2.view.hostSlice(u16).?;
        for (nb_cached * dim..(nb_cached + n_new_clamped) * dim) |i| {
            try std.testing.expectEqual(p1[i], p2[i]);
        }
        const t1 = tail_v1.view.hostSlice(u16).?;
        const t2 = tail_v2.view.hostSlice(u16).?;
        for (0..rem * dim) |i| {
            try std.testing.expectEqual(t1[i], t2[i]);
        }
    }

    const MutantSpec = struct {
        name: []const u8,
        needle: []const u8,
        replacement: []const u8,
        expect_pool_kills: usize,
        expect_tail_kills: usize,
    };
    const mutants = [_]MutantSpec{
        .{
            .name = "commit_rope_pos_shift",
            .needle = "const float pos = float(pos_base + (nb_cached + blk) * 4u);",
            .replacement = "const float pos = float(pos_base + (nb_cached + blk + 1u) * 4u);",
            .expect_pool_kills = 32,
            .expect_tail_kills = 0,
        },
        .{
            .name = "commit_mean_scale_bug",
            .needle = "const metal::float4 mean_f32 = (((v0 + v1) + v2) + v3) / 4.0f;",
            .replacement = "const metal::float4 mean_f32 = (((v0 + v1) + v2) + v3) / 4.0f + metal::float4(0.5f);",
            .expect_pool_kills = 200,
            .expect_tail_kills = 0,
        },
        .{
            .name = "commit_tail_src_offset",
            .needle = "tail_u2[(size_t)r * 32ul + (size_t)lane] = kraw_u2[(src_row0 + (size_t)r) * 32ul + (size_t)lane];",
            .replacement = "tail_u2[(size_t)r * 32ul + (size_t)lane] = kraw_u2[(size_t)r * 32ul + (size_t)lane];",
            .expect_pool_kills = 0,
            .expect_tail_kills = 128,
        },
    };

    const msl_src = bundle.msl_source orelse return error.MissingMslSource;
    for (mutants) |m| {
        const idx0 = std.mem.indexOf(u8, msl_src, m.needle) orelse return error.MutantNeedleNotFound;
        if (std.mem.indexOfPos(u8, msl_src, idx0 + 1, m.needle) != null) return error.MutantNeedleAmbiguous;
        const patched = try std.mem.concat(allocator, u8, &.{
            msl_src[0..idx0],
            m.replacement,
            msl_src[idx0 + m.needle.len ..],
        });
        defer allocator.free(patched);

        const mut_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = bundle.fn_name_z,
            .msl_source = patched,
            .math_mode = bundle.math_mode,
        });

        try pool_v2.resetSentinel();
        try tail_v2.resetSentinel();
        @memcpy(tail_v2.view.hostSlice(u16).?[0 .. @as(usize, t_len) * dim], old_tail);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.encodeCommitPoolTailWithPso(&enc, mut_pso, .{
            .k_raw = k_raw,
            .idx_k_norm = idx_k_norm,
            .k_pool = pool_v2.view,
            .raw_tail = tail_v2.view,
            .t_len = t_len,
            .nb_cached = nb_cached,
            .eps = eps,
            .rope_theta = rope_theta,
        });
        enc.end();
        _ = try cb.commitAndWait();

        // Strict non-sentinel kill counting on both outputs.
        var pool_kills: usize = 0;
        const p1 = pool_v1.view.hostSlice(u16).?;
        const p2 = pool_v2.view.hostSlice(u16).?;
        for (nb_cached * dim..(nb_cached + n_new_clamped) * dim) |i| {
            if (p1[i] != CANARY_A and p2[i] != CANARY_B and p1[i] != p2[i]) pool_kills += 1;
        }
        var tail_kills: usize = 0;
        const t1 = tail_v1.view.hostSlice(u16).?;
        const t2 = tail_v2.view.hostSlice(u16).?;
        for (0..rem * dim) |i| {
            if (t1[i] != CANARY_A and t2[i] != CANARY_B and t1[i] != t2[i]) tail_kills += 1;
        }

        std.debug.print("[MUTANT {s}] pool_kills={d} tail_kills={d}\n", .{ m.name, pool_kills, tail_kills });
        if (m.expect_pool_kills > 0) {
            if (pool_kills < m.expect_pool_kills) return error.MutantSurvived;
            if (tail_kills != 0) return error.UnexpectedMutantSideEffect;
        } else {
            if (tail_kills < m.expect_tail_kills) return error.MutantSurvived;
            if (pool_kills != 0) return error.UnexpectedMutantSideEffect;
        }
    }
}

const MultiLayerWave = struct {
    n_layers: usize,
    n_rows: u32,
    t_len: u32,
    nb_cached: u32,
    pool_cap: u32,
    eps: f32 = 1e-6,
    rope_theta: f32 = 10_000_000.0,
    k_raw: [10]qs.Tensor = undefined,
    idx_k_norm: [10]qs.Tensor = undefined,
    pool_v1: [10]qs.Tensor = undefined,
    pool_v2: [10]qs.Tensor = undefined,
    tail_v1: [10]qs.Tensor = undefined,
    tail_v2: [10]qs.Tensor = undefined,
    old_tail: [10][RATIO * IDX_DIM]u16 = undefined,
    sc: [10]BaselineScratch = undefined,
    pso: qs.Pipeline = undefined,

    fn init(ctx: *qs.Context, arena: *qs.Arena, n_layers: usize, n_rows: u32, t_len: u32, nb_cached: u32, pool_cap: u32, seed_base: u64) !MultiLayerWave {
        try arena.reset();
        var self: MultiLayerWave = .{
            .n_layers = n_layers,
            .n_rows = n_rows,
            .t_len = t_len,
            .nb_cached = nb_cached,
            .pool_cap = pool_cap,
        };
        const cat_len = t_len + n_rows;
        const n_new = cat_len / RATIO;
        const n_new_clamped = if (nb_cached < pool_cap) @min(n_new, pool_cap - nb_cached) else 0;
        self.pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, qsa.commitPoolTailBundle());

        for (0..n_layers) |li| {
            const s = seed_base +% @as(u64, li) * 0x10001;
            self.k_raw[li] = try arena.allocTensor(&.{ @intCast(n_rows), @intCast(IDX_DIM) }, .bfloat16);
            self.idx_k_norm[li] = try arena.allocTensor(&.{@intCast(IDX_DIM)}, .bfloat16);
            self.pool_v1[li] = try arena.allocTensor(&.{ @intCast(pool_cap), @intCast(IDX_DIM) }, .bfloat16);
            self.pool_v2[li] = try arena.allocTensor(&.{ @intCast(pool_cap), @intCast(IDX_DIM) }, .bfloat16);
            self.tail_v1[li] = try arena.allocTensor(&.{ @intCast(RATIO), @intCast(IDX_DIM) }, .bfloat16);
            self.tail_v2[li] = try arena.allocTensor(&.{ @intCast(RATIO), @intCast(IDX_DIM) }, .bfloat16);
            self.sc[li] = try BaselineScratch.alloc(arena, cat_len, @max(n_new_clamped, 1));

            fillBf16(self.k_raw[li].hostSlice(u16).?, s ^ 0x1111, 2.5);
            fillPosNormBf16(self.idx_k_norm[li].hostSlice(u16).?, s ^ 0x2222);
            @memset(&self.old_tail[li], CANARY_A);
            if (t_len > 0) {
                fillBf16(self.old_tail[li][0 .. @as(usize, t_len) * IDX_DIM], s ^ 0x3333, 2.5);
            }
        }
        return self;
    }

    fn resetState(self: *MultiLayerWave) void {
        const t_elems: usize = @as(usize, self.t_len) * IDX_DIM;
        for (0..self.n_layers) |li| {
            @memset(self.pool_v1[li].hostSlice(u16).?, CANARY_A);
            @memset(self.pool_v2[li].hostSlice(u16).?, CANARY_B);
            @memset(self.tail_v1[li].hostSlice(u16).?, CANARY_A);
            @memset(self.tail_v2[li].hostSlice(u16).?, CANARY_B);
            if (t_elems > 0) {
                @memcpy(self.tail_v1[li].hostSlice(u16).?[0..t_elems], self.old_tail[li][0..t_elems]);
                @memcpy(self.tail_v2[li].hostSlice(u16).?[0..t_elems], self.old_tail[li][0..t_elems]);
            }
        }
    }

    /// Horizontal-concurrent baseline matching `metal_executor.zig` Wave 2a + Wave C + Wave D
    /// (7 barriers across all N layers, NOT 7*N barriers).
    fn runBaseline(self: *MultiLayerWave, ctx: *qs.Context, timed: bool) !f64 {
        const cat_len = self.t_len + self.n_rows;
        const n_new = cat_len / RATIO;
        const rem = cat_len % RATIO;
        const n_new_clamped: u32 = if (self.nb_cached < self.pool_cap) @min(n_new, self.pool_cap - self.nb_cached) else 0;

        var cb = try ctx.beginCommandBuffer(timed);
        var enc = try cb.beginCompute();

        var cat_views: [10]qs.Tensor = undefined;
        // Wave 2a (concurrent across layers): tail concat when t_len > 0.
        for (0..self.n_layers) |li| {
            const kr = try viewAs(self.k_raw[li], &.{ @intCast(self.n_rows), @intCast(IDX_DIM) }, .bfloat16);
            if (self.t_len > 0) {
                const ts = try viewAs(self.tail_v1[li], &.{ @intCast(self.t_len), @intCast(IDX_DIM) }, .bfloat16);
                const cd = try viewAs(self.sc[li].cat_buf, &.{ @intCast(cat_len), @intCast(IDX_DIM) }, .bfloat16);
                try qs.ops.concatAxis2(ctx.dev, &ctx.pipelines, &enc, ts, kr, cd, 1, self.t_len, self.n_rows, IDX_DIM);
                cat_views[li] = cd;
            } else {
                cat_views[li] = kr;
            }
        }
        if (self.t_len > 0) enc.memoryBarrierBuffers();

        // Wave C (horizontal concurrent across layers): cast -> mean -> cast -> rmsNorm -> rope -> copyStrided.
        if (n_new_clamped > 0) {
            const nn: i32 = @intCast(n_new_clamped);
            for (0..self.n_layers) |li| {
                const fk3 = try viewAs(cat_views[li], &.{ nn, @intCast(RATIO), @intCast(IDX_DIM) }, .bfloat16);
                const inf = try viewAs(self.sc[li].in_f32, &.{ nn, @intCast(RATIO), @intCast(IDX_DIM) }, .float32);
                try qs.ops.cast(ctx.dev, &ctx.pipelines, &enc, fk3, inf);
            }
            enc.memoryBarrierBuffers();
            for (0..self.n_layers) |li| {
                const inf = try viewAs(self.sc[li].in_f32, &.{ nn, @intCast(RATIO), @intCast(IDX_DIM) }, .float32);
                const mf = try viewAs(self.sc[li].mean_f32, &.{ nn, @intCast(IDX_DIM) }, .float32);
                try qs.ops.reduceAxis(ctx.dev, &ctx.pipelines, &enc, inf, mf, 1, .mean, .fast_lossless);
            }
            enc.memoryBarrierBuffers();
            for (0..self.n_layers) |li| {
                const mf = try viewAs(self.sc[li].mean_f32, &.{ nn, @intCast(IDX_DIM) }, .float32);
                const mb = try viewAs(self.sc[li].mean_bf16, &.{ nn, @intCast(IDX_DIM) }, .bfloat16);
                try qs.ops.cast(ctx.dev, &ctx.pipelines, &enc, mf, mb);
            }
            enc.memoryBarrierBuffers();
            for (0..self.n_layers) |li| {
                const mb = try viewAs(self.sc[li].mean_bf16, &.{ nn, @intCast(IDX_DIM) }, .bfloat16);
                const nb = try viewAs(self.sc[li].norm_bf16, &.{ nn, @intCast(IDX_DIM) }, .bfloat16);
                try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, mb, self.idx_k_norm[li], nb, self.eps, .fast_lossless);
            }
            enc.memoryBarrierBuffers();
            for (0..self.n_layers) |li| {
                const n4 = try viewAs(self.sc[li].norm_bf16, &.{ 1, 1, nn, @intCast(IDX_DIM) }, .bfloat16);
                const r4 = try viewAs(self.sc[li].rot_bf16, &.{ 1, 1, nn, @intCast(IDX_DIM) }, .bfloat16);
                try qs.ops.rope(ctx.dev, &ctx.pipelines, &enc, n4, r4, ROPE_DIMS, false, self.rope_theta, @floatFromInt(RATIO), @intCast(self.nb_cached), .mlx);
            }
            enc.memoryBarrierBuffers();
            for (0..self.n_layers) |li| {
                const rb = try viewAs(self.sc[li].rot_bf16, &.{ nn, @intCast(IDX_DIM) }, .bfloat16);
                const pool_off_b: usize = @as(usize, self.nb_cached) * @as(usize, IDX_DIM) * 2;
                const dst_pool = try self.pool_v1[li].advanceBytes(pool_off_b);
                const dst_v = try viewAs(dst_pool, &.{ nn, @intCast(IDX_DIM) }, .bfloat16);
                try qs.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, rb, dst_v);
            }
        }
        // Wave D (concurrent with Wave C final copy): update unpooled tails.
        if (rem > 0) {
            const rem_off_b: usize = @as(usize, n_new * RATIO) * @as(usize, IDX_DIM) * 2;
            for (0..self.n_layers) |li| {
                const rs_raw = try cat_views[li].advanceBytes(rem_off_b);
                const rs = try viewAs(rs_raw, &.{ @intCast(rem), @intCast(IDX_DIM) }, .bfloat16);
                const rd = try viewAs(self.tail_v1[li], &.{ @intCast(rem), @intCast(IDX_DIM) }, .bfloat16);
                try qs.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, rs, rd);
            }
        }

        enc.end();
        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
    }

    /// 1-dispatch-per-layer fused concurrent wave (0 scratch, 0 internal barriers).
    fn runFused(self: *MultiLayerWave, ctx: *qs.Context, timed: bool) !f64 {
        var cb = try ctx.beginCommandBuffer(timed);
        var enc = try cb.beginCompute();
        for (0..self.n_layers) |li| {
            _ = try qsa.encodeCommitPoolTailWithPso(&enc, self.pso, .{
                .k_raw = self.k_raw[li],
                .idx_k_norm = self.idx_k_norm[li],
                .k_pool = self.pool_v2[li],
                .raw_tail = self.tail_v2[li],
                .t_len = self.t_len,
                .nb_cached = self.nb_cached,
                .eps = self.eps,
                .rope_theta = self.rope_theta,
            });
        }
        enc.end();
        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
    }

    fn verifyExact(self: *const MultiLayerWave, label: []const u8) !void {
        const cat_len = self.t_len + self.n_rows;
        const n_new = cat_len / RATIO;
        const rem = cat_len % RATIO;
        const n_new_clamped: u32 = if (self.nb_cached < self.pool_cap) @min(n_new, self.pool_cap - self.nb_cached) else 0;
        const lo: usize = @as(usize, self.nb_cached) * IDX_DIM;
        const hi: usize = @as(usize, self.nb_cached + n_new_clamped) * IDX_DIM;
        const rem_elems: usize = @as(usize, rem) * IDX_DIM;

        for (0..self.n_layers) |li| {
            const p1 = self.pool_v1[li].hostSlice(u16).?;
            const p2 = self.pool_v2[li].hostSlice(u16).?;
            for (lo..hi) |i| {
                if (p1[i] != p2[i]) {
                    std.debug.print("[WAVE POOL MISMATCH {s}] layer={d} idx={d} v1=0x{x:0>4} v2=0x{x:0>4}\n", .{ label, li, i, p1[i], p2[i] });
                    return error.BitMismatch;
                }
            }
            const t1 = self.tail_v1[li].hostSlice(u16).?;
            const t2 = self.tail_v2[li].hostSlice(u16).?;
            for (0..rem_elems) |i| {
                if (t1[i] != t2[i]) {
                    std.debug.print("[WAVE TAIL MISMATCH {s}] layer={d} idx={d} v1=0x{x:0>4} v2=0x{x:0>4}\n", .{ label, li, i, t1[i], t2[i] });
                    return error.BitMismatch;
                }
            }
        }
    }
};

fn runWaveAbba(wave: *MultiLayerWave, ctx: *qs.Context) !struct { v1_us: f64, v2_us: f64 } {
    var warm_us: f64 = 0.0;
    var warm_iters: usize = 0;
    while (warm_iters < ABBA_WARMUP or warm_us < MIN_WARMUP_US) : (warm_iters += 1) {
        warm_us += try wave.runBaseline(ctx, true);
        warm_us += try wave.runFused(ctx, true);
        if (warm_iters >= 2000) break;
    }

    var v1_samples: [ABBA_ROUNDS * ABBA_ITERS_PER_ROUND * 2]f64 = undefined;
    var v2_samples: [ABBA_ROUNDS * ABBA_ITERS_PER_ROUND * 2]f64 = undefined;
    var n1: usize = 0;
    var n2: usize = 0;
    for (0..ABBA_ROUNDS) |_| {
        for (0..ABBA_ITERS_PER_ROUND) |_| {
            v1_samples[n1] = try wave.runBaseline(ctx, true);
            n1 += 1;
        }
        for (0..ABBA_ITERS_PER_ROUND) |_| {
            v2_samples[n2] = try wave.runFused(ctx, true);
            n2 += 1;
        }
        for (0..ABBA_ITERS_PER_ROUND) |_| {
            v2_samples[n2] = try wave.runFused(ctx, true);
            n2 += 1;
        }
        for (0..ABBA_ITERS_PER_ROUND) |_| {
            v1_samples[n1] = try wave.runBaseline(ctx, true);
            n1 += 1;
        }
    }
    return .{
        .v1_us = medianUs(v1_samples[0..n1]),
        .v2_us = medianUs(v2_samples[0..n2]),
    };
}

test "gpu-qsa-commit-parity: 0-ULP parity across spec-commit, MTP, prefill, clamping, signed-zero, 10L wave, f64 oracle, and 3 GPU mutants" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    // 1. Exhaustive 32 `(t_len in 0..3) x (n_rows in 1..8)` matrix at both `nb_cached = 0` and `nb_cached = 4431` (17.7K prompt).
    var case_count: usize = 0;
    for ([_]u32{ 0, 4431 }) |nb| {
        const pool_cap: u32 = nb + 8;
        for (0..RATIO) |tl_u| {
            const t_len: u32 = @intCast(tl_u);
            for (1..9) |nr_u| {
                const n_rows: u32 = @intCast(nr_u);
                var lbl_buf: [64]u8 = undefined;
                const lbl = try std.fmt.bufPrint(&lbl_buf, "spec_nb{d}_t{d}_n{d}", .{ nb, t_len, n_rows });
                try runParityCase(&ctx, &arena, .{
                    .label = lbl,
                    .n_rows = n_rows,
                    .t_len = t_len,
                    .nb_cached = nb,
                    .pool_cap = pool_cap,
                    .seed = 0x1000_0000 +% @as(u64, nb) * 97 +% @as(u64, t_len) * 17 +% @as(u64, n_rows),
                });
                case_count += 1;
            }
        }
    }

    // 2. MTP `pos_base > 0` (`ropeDynamic` parity with n_new = 1 and n_new = 2).
    try runParityCase(&ctx, &arena, .{
        .label = "mtp_posbase_n1",
        .n_rows = 3,
        .t_len = 2,
        .nb_cached = 7,
        .pool_cap = 16,
        .pos_base = 17_700,
        .seed = 0x2000_0001,
    });
    try runParityCase(&ctx, &arena, .{
        .label = "mtp_posbase_n2",
        .n_rows = 8,
        .t_len = 3,
        .nb_cached = 12,
        .pool_cap = 24,
        .pos_base = 17_700,
        .seed = 0x2000_0002,
    });
    case_count += 2;

    // 3. Long prefill (`n_rows = 4096`, `t_len = 2` -> `1024` blocks + `2` tail rows).
    try runParityCase(&ctx, &arena, .{
        .label = "prefill_n4096_t2",
        .n_rows = 4096,
        .t_len = 2,
        .nb_cached = 0,
        .pool_cap = 1030,
        .seed = 0x3000_0001,
    });
    case_count += 1;

    // 4. Pool capacity clamping edge cases (partial clamp, full pool + rem > 0, full pool + rem == 0).
    try runParityCase(&ctx, &arena, .{
        .label = "clamp_partial",
        .n_rows = 8,
        .t_len = 3,
        .nb_cached = 15,
        .pool_cap = 16,
        .seed = 0x4000_0001,
    });
    try runParityCase(&ctx, &arena, .{
        .label = "clamp_full_rem",
        .n_rows = 5,
        .t_len = 2,
        .nb_cached = 16,
        .pool_cap = 16,
        .seed = 0x4000_0002,
    });
    try runParityCase(&ctx, &arena, .{
        .label = "clamp_full_norem",
        .n_rows = 3,
        .t_len = 1,
        .nb_cached = 16,
        .pool_cap = 16,
        .seed = 0x4000_0003,
    });
    case_count += 3;

    // 5. Signed-zero (`-0.0`) edge case matching `reduceAxis(.mean, .fast_lossless)`.
    try runParityCase(&ctx, &arena, .{
        .label = "signed_neg_zero",
        .n_rows = 5,
        .t_len = 3,
        .nb_cached = 4,
        .pool_cap = 12,
        .seed = 0x5000_0001,
        .all_neg_zero = true,
    });
    case_count += 1;

    // 6. 10-layer concurrent speculative commit wave (zero barriers between layers).
    {
        var wave = try MultiLayerWave.init(&ctx, &arena, 10, 8, 3, 4431, 4440, 0x6000_0001);
        wave.resetState();
        _ = try wave.runBaseline(&ctx, false);
        _ = try wave.runFused(&ctx, false);
        try wave.verifyExact("10L_concurrent_k8_t3");
        case_count += 1;
    }

    // 7. Three real GPU source mutants with dual-sentinel positive control.
    try verifyMutants(&ctx, &arena);

    std.debug.print("[QSA-COMMIT-PARITY] PASS: {d} cases 0-ULP bit-exact + f64 oracle + 3/3 GPU mutants killed\n", .{case_count});
}

test "gpu-qsa-commit-abba: 0-ULP parity + M5 Ultra A/B/B/A speed gate vs 7-barrier baseline" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const RowSpec = struct {
        name: []const u8,
        n_layers: usize,
        n_rows: u32,
        t_len: u32,
        nb_cached: u32,
        pool_cap: u32,
        weight: f64,
    };
    const rows = [_]RowSpec{
        .{ .name = "10L_spec_k8_t3_nb4431", .n_layers = 10, .n_rows = 8, .t_len = 3, .nb_cached = 4431, .pool_cap = 4440, .weight = 200.0 },
        .{ .name = "10L_spec_k4_t2_nb4431", .n_layers = 10, .n_rows = 4, .t_len = 2, .nb_cached = 4431, .pool_cap = 4440, .weight = 200.0 },
        .{ .name = "10L_spec_k2_t1_nb4431", .n_layers = 10, .n_rows = 2, .t_len = 1, .nb_cached = 4431, .pool_cap = 4440, .weight = 200.0 },
        .{ .name = "10L_decode_k1_t3_nb4431", .n_layers = 10, .n_rows = 1, .t_len = 3, .nb_cached = 4431, .pool_cap = 4440, .weight = 200.0 },
        .{ .name = "1L_prefill_n4096_t0_nb0", .n_layers = 1, .n_rows = 4096, .t_len = 0, .nb_cached = 0, .pool_cap = 1032, .weight = 10.0 },
    };

    var speed_gate: harness.SpeedGateTracker = .{};
    var any_fail = false;
    for (rows, 0..) |r, idx| {
        var wave = try MultiLayerWave.init(&ctx, &arena, r.n_layers, r.n_rows, r.t_len, r.nb_cached, r.pool_cap, 0x7000_0000 +% @as(u64, idx) * 131);

        // Verify 0-ULP parity before timing.
        wave.resetState();
        _ = try wave.runBaseline(&ctx, false);
        _ = try wave.runFused(&ctx, false);
        try wave.verifyExact(r.name);

        // Measure A/B/B/A median GPU command-buffer time.
        const t = try runWaveAbba(&wave, &ctx);
        const ratio = t.v1_us / t.v2_us;
        const cls = speed_gate.recordRow(0, r.name, "qsa_commit_pool_tail_bf16", t.v1_us, t.v2_us, r.weight);
        if (cls == .fail_row_loss_over_1ms or cls == .fail_invalid_timing or ratio < 1.0) {
            any_fail = true;
        }
    }

    try speed_gate.finish(rows.len, "qsa_commit_pool_tail");
    if (any_fail) return error.SpeedRegression;
}
