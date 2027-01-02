// SPDX-License-Identifier: Apache-2.0
//! GPU parity, switch-gating, `rt_jit == 0`, row-invariance (24..128), non-finite isolation, and
//! unified-path cross-check gate for `b256-plane` HINTv2 Register-Direct MoE Stage-1 & Stage-2:
//!   - `hint5v2_s16d16` (`160 B/256w`, `16 B/256w` mscales)
//!   - `hint6v2_s16d16` (`192 B/256w`, `16 B/256w` mscales)
//!   - `hint3v2_s16d16` (`96 B/256w`, `16 B/256w` mscales)
//!   - `hint2v2_g8m5`   (`64 B/256w`, `20 B/256w` split-plane mscales, 4B aligned)
//!
//! All 4 formats run on the existing `Hint4lMoeRegdirectS1Core` / `Hint4lMoeRegdirectS2Core`
//! (no second kernel, no new core) and are gated off by default behind `RegdirectSwitches`.

const std = @import("std");
const qs = @import("quicksilver");
const nax_int8 = @import("turbonax_nax_int8");
const quant = @import("turbonax_quant");
const lm = nax_int8.legacy_moe;
const prs = nax_int8.prefill_route_sort;
const sum_topk = nax_int8.sum_topk_shared;
const moe_u = nax_int8.moe_unified;
const hybrid = nax_int8.hint4l_moe_hybrid;
const HintPromptFormat = hybrid.HintPromptFormat;

const K_OUT: u32 = 2048;
const INTER: u32 = 512;
const NS_SHARED: u32 = 512;
const TOPK: u32 = 8;
const E_SERVED: u32 = 256;
const KG_S1: u32 = K_OUT / 256; // 8
const KG_S2: u32 = INTER / 256; // 2

const BF16_GUARD_BITS: u16 = 0x5A5A;
const BF16_NAN_BITS: u16 = 0x7FC0;
const BF16_PINF_BITS: u16 = 0x7F80;

const NEW_FORMATS = [_]HintPromptFormat{
    .hint5v2_s16d16,
    .hint6v2_s16d16,
    .hint3v2_s16d16,
    .hint2v2_g8m5,
};

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn f32ToBf16(v: f32) u16 {
    if (std.math.isNan(v)) return 0x7FC0;
    const u: u32 = @bitCast(v);
    const lsb: u32 = (u >> 16) & 1;
    const rounded: u32 = u +% (0x7FFF +% lsb);
    return @truncate(rounded >> 16);
}

fn bf16IsFinite(bits: u16) bool {
    return (bits & 0x7F80) != 0x7F80;
}

fn bf16UlpDiff(a: u16, b: u16) u32 {
    if (a == b) return 0;
    const oa: u32 = if ((a & 0x8000) != 0) @as(u32, 0x8000) - @as(u32, a & 0x7FFF) else @as(u32, 0x8000) + @as(u32, a);
    const ob: u32 = if ((b & 0x8000) != 0) @as(u32, 0x8000) - @as(u32, b & 0x7FFF) else @as(u32, 0x8000) + @as(u32, b);
    return if (oa >= ob) oa - ob else ob - oa;
}

fn fillI8(sl: []i8, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (sl) |*x| {
        const v: i32 = @intCast(rnd.uintLessThan(u32, 255));
        x.* = @intCast(v - 127);
    }
}

fn fillI8Bounded(sl: []i8, seed: u64, bound: i8) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const span: u32 = @intCast(@as(i32, bound) * 2 + 1);
    for (sl) |*x| {
        const v: i32 = @intCast(rnd.uintLessThan(u32, span));
        x.* = @intCast(v - @as(i32, bound));
    }
}

fn fillU8(sl: []u8, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (sl) |*x| x.* = rnd.int(u8);
}

fn fillF32(sl: []f32, seed: u64, lo: f32, hi: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (sl) |*x| x.* = lo + rnd.float(f32) * (hi - lo);
}

fn fillBf16(sl: []u16, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (sl) |*x| {
        const v = (rnd.float(f32) * 2.0 - 1.0) * scale;
        x.* = f32ToBf16(v);
    }
}

fn roundTiesToEvenF32(x: f32) f32 {
    const floor_x = @floor(x);
    const diff = x - floor_x;
    if (diff < 0.5) return floor_x;
    if (diff > 0.5) return floor_x + 1.0;
    const f_i: i64 = @intFromFloat(floor_x);
    return if ((f_i & 1) == 0) floor_x else floor_x + 1.0;
}

/// Exact CPU `b256-plane` decoder matching `HintV2Params<Bits>` + `HalfBitsPlaneDecode<Bits>`.
fn cpuDecodeHintV2Weight(
    fmt: HintPromptFormat,
    w_q: []const u8,
    w_m: []const u8,
    n_rows: usize,
    k_dim: usize,
    out_i8: []i8,
) void {
    const nb = k_dim / 256;
    const row_qb = fmt.weightBytesPerRow(@intCast(k_dim));
    const row_mb = fmt.msLastDim(@intCast(k_dim));
    for (0..n_rows) |r| {
        const rq = w_q[r * row_qb ..][0..row_qb];
        const rm = w_m[r * row_mb ..][0..row_mb];
        const ro = out_i8[r * k_dim ..][0..k_dim];
        for (0..nb) |b| {
            switch (fmt) {
                .hint5v2_s16d16 => {
                    const blk = rq[b * 160 ..][0..160];
                    const ms = rm[b * 16 ..][0..16];
                    const k_scale: f32 = 0x1.7e9caap+13;
                    const k_shift: f32 = 0x1.cfb9c8p-1;
                    for (0..16) |g16| {
                        const sel: u32 = ms[g16];
                        const s: f32 = @as(f32, @floatFromInt((sel & 0xF) + 17)) * k_scale;
                        const d: f32 = @mulAdd(f32, @as(f32, @floatFromInt(sel >> 4)), 2.0 * k_shift, -15.0 * k_shift);
                        const hi16: u16 = std.mem.readInt(u16, blk[128 + g16 * 2 ..][0..2], .little);
                        for (0..16) |j| {
                            const byte = blk[g16 * 8 + (j >> 1)];
                            const lo4: u16 = if ((j & 1) == 0) (byte & 0xF) else (byte >> 4);
                            const sign: u16 = (hi16 >> @intCast(j)) & 1;
                            const h_bits: u16 = (lo4 * 212 + 80) | (sign << 15);
                            const q_i32: i32 = @intFromFloat(roundTiesToEvenF32(@mulAdd(f32, @as(f32, @floatCast(@as(f16, @bitCast(h_bits)))), s, d)));
                            ro[b * 256 + g16 * 16 + j] = @intCast(q_i32);
                        }
                    }
                },
                .hint6v2_s16d16 => {
                    const blk = rq[b * 192 ..][0..192];
                    const ms = rm[b * 16 ..][0..16];
                    const k_scale: f32 = 0x1.7f7e50p+13;
                    const k_shift: f32 = 0x1.4099bap-1;
                    for (0..16) |g16| {
                        const sel: u32 = ms[g16];
                        const s: f32 = @as(f32, @floatFromInt((sel & 0xF) + 18)) * k_scale;
                        const d: f32 = @mulAdd(f32, @as(f32, @floatFromInt(sel >> 4)), 2.0 * k_shift, -15.0 * k_shift);
                        const hi32: u32 = std.mem.readInt(u32, blk[128 + g16 * 4 ..][0..4], .little);
                        for (0..16) |j| {
                            const byte = blk[g16 * 8 + (j >> 1)];
                            const lo4: u16 = if ((j & 1) == 0) (byte & 0xF) else (byte >> 4);
                            const hi_shift: u5 = @intCast((j & 3) * 2 + ((j >> 2) & 1) * 16 + (j >> 3) * 8);
                            const hi2: u16 = @truncate((hi32 >> hi_shift) & 3);
                            const mag5: u16 = lo4 | ((hi2 & 1) << 4);
                            const sign: u16 = (hi2 >> 1) & 1;
                            const h_bits: u16 = (mag5 * 104 + 40) | (sign << 15);
                            const q_i32: i32 = @intFromFloat(roundTiesToEvenF32(@mulAdd(f32, @as(f32, @floatCast(@as(f16, @bitCast(h_bits)))), s, d)));
                            ro[b * 256 + g16 * 16 + j] = @intCast(q_i32);
                        }
                    }
                },
                .hint3v2_s16d16 => {
                    const blk = rq[b * 96 ..][0..96];
                    const ms = rm[b * 16 ..][0..16];
                    const k_scale: f32 = 0x1.9225a0p+14;
                    const k_shift: f32 = 0x1.be8cfap+0;
                    for (0..16) |g16| {
                        const sel: u32 = ms[g16];
                        const s: f32 = @as(f32, @floatFromInt((sel & 0xF) + 10)) * k_scale;
                        const d: f32 = @mulAdd(f32, @as(f32, @floatFromInt(sel >> 4)), 2.0 * k_shift, -15.0 * k_shift);
                        const lo32: u32 = std.mem.readInt(u32, blk[g16 * 4 ..][0..4], .little);
                        const hi16: u16 = std.mem.readInt(u16, blk[64 + g16 * 2 ..][0..2], .little);
                        for (0..16) |j| {
                            const lo_shift: u5 = @intCast((j & 3) * 2 + ((j >> 2) & 1) * 16 + (j >> 3) * 8);
                            const mag2: u16 = @truncate((lo32 >> lo_shift) & 3);
                            const sign: u16 = (hi16 >> @intCast(j)) & 1;
                            const h_bits: u16 = (mag2 * 672 + 320) | (sign << 15);
                            const q_i32: i32 = @intFromFloat(roundTiesToEvenF32(@mulAdd(f32, @as(f32, @floatCast(@as(f16, @bitCast(h_bits)))), s, d)));
                            ro[b * 256 + g16 * 16 + j] = @intCast(q_i32);
                        }
                    }
                },
                .hint2v2_g8m5 => {
                    const blk = rq[b * 64 ..][0..64];
                    const ms = rm[b * 20 ..][0..20];
                    const hi_bits: u32 = std.mem.readInt(u32, ms[16..20], .little);
                    const k_scale: f32 = 0x1.77b426p+15;
                    const k_shift: f32 = 0x1.623c24p+2;
                    for (0..16) |g16| {
                        const m_byte = ms[g16];
                        const sel0: u32 = @as(u32, m_byte & 0xF) | (((hi_bits >> @intCast(2 * g16)) & 1) << 4);
                        const sel1: u32 = @as(u32, m_byte >> 4) | (((hi_bits >> @intCast(2 * g16 + 1)) & 1) << 4);
                        const s0: f32 = @as(f32, @floatFromInt((sel0 & 3) + 3)) * k_scale;
                        const d0: f32 = @mulAdd(f32, @as(f32, @floatFromInt(sel0 >> 2)), 2.0 * k_shift, -7.0 * k_shift);
                        const s1: f32 = @as(f32, @floatFromInt((sel1 & 3) + 3)) * k_scale;
                        const d1: f32 = @mulAdd(f32, @as(f32, @floatFromInt(sel1 >> 2)), 2.0 * k_shift, -7.0 * k_shift);
                        const lo32: u32 = std.mem.readInt(u32, blk[g16 * 4 ..][0..4], .little);
                        for (0..16) |j| {
                            const lo_shift: u5 = @intCast((j & 3) * 2 + ((j >> 2) & 1) * 16 + (j >> 3) * 8);
                            const code2: u16 = @truncate((lo32 >> lo_shift) & 3);
                            const h_bits: u16 = ((code2 & 1) * 1792 + 1536) | ((code2 & 2) << 14);
                            const s = if (j < 8) s0 else s1;
                            const d = if (j < 8) d0 else d1;
                            const q_i32: i32 = @intFromFloat(roundTiesToEvenF32(@mulAdd(f32, @as(f32, @floatCast(@as(f16, @bitCast(h_bits)))), s, d)));
                            ro[b * 256 + g16 * 16 + j] = @intCast(q_i32);
                        }
                    }
                },
                else => unreachable,
            }
        }
    }
}

fn unifiedPackOf(fmt: HintPromptFormat) moe_u.Pack {
    return switch (fmt) {
        .hint5v2_s16d16 => .hint5v2_s16d16,
        .hint6v2_s16d16 => .hint6v2_s16d16,
        .hint3v2_s16d16 => .hint3v2_s16d16,
        .hint2v2_g8m5 => .hint2v2_g8m5,
        else => unreachable,
    };
}

fn viewAt(t: qs.Tensor, byte_delta: usize, shape: []const i32, dtype: qs.DType) !qs.Tensor {
    const base_host: ?[*]u8 = if (t.hostPtr()) |p| p + byte_delta else null;
    var out = try qs.Tensor.initContiguous(t.mtlBuf(), t.byteOffset() + byte_delta, base_host, shape, dtype);
    out.owner = t.owner;
    return out;
}

fn allocOffsetTensorAlign(arena: *qs.Arena, shape: []const i32, dt: qs.DType, pad_bytes: usize) !qs.Tensor {
    if (pad_bytes == 0) return arena.allocTensor(shape, dt);
    var total_elems: usize = 1;
    for (shape) |d| total_elems *= @intCast(d);
    const elem_b = dt.byteSize();
    const raw = try arena.allocTensor(&.{@intCast(total_elems * elem_b + pad_bytes)}, .uint8);
    @memset(raw.hostSlice(u8).?, 0xA5);
    return viewAt(raw, pad_bytes, shape, dt);
}

const GuardedBf16 = struct {
    raw: qs.Tensor,
    view: qs.Tensor,
    guard_elems: usize,
    payload_elems: usize,

    fn alloc(arena: *qs.Arena, shape: []const i32, use_offset: bool) !GuardedBf16 {
        var elems: usize = 1;
        for (shape) |d| elems *= @intCast(d);
        const guard_elems: usize = if (use_offset) 128 else 64;
        const raw = try arena.allocTensor(&.{@intCast(elems + 2 * guard_elems)}, .bfloat16);
        @memset(raw.hostSlice(u16).?, BF16_GUARD_BITS);
        const view = try viewAt(raw, guard_elems * 2, shape, .bfloat16);
        return .{ .raw = raw, .view = view, .guard_elems = guard_elems, .payload_elems = elems };
    }

    fn checkGuards(self: GuardedBf16) !void {
        const sl = self.raw.hostSlice(u16).?;
        for (sl[0..self.guard_elems]) |v| try std.testing.expectEqual(BF16_GUARD_BITS, v);
        for (sl[self.guard_elems + self.payload_elems ..]) |v| try std.testing.expectEqual(BF16_GUARD_BITS, v);
    }
};

fn assertOccupancy(res: nax_int8.dispatch.DispatchResult) !void {
    try std.testing.expectEqual(@as(u32, 32), res.metrics.thread_execution_width);
    try std.testing.expect(res.metrics.max_total_threads_per_threadgroup >= 128);
    try std.testing.expectEqual(@as(u32, 0), res.metrics.static_tg_memory_bytes);
}

test "gpu-regdirect-hintv2: switches, prewarm rt_jit==0, unpack cross-check, S1/S2 oracle parity, row-invariance, and non-finite isolation" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(160 * 1024 * 1024);
    defer arena.deinit();

    // 1. Default-off policy & per-format switch isolation
    try std.testing.expect(HintPromptFormat.hint4l.facts().served_expert_regdirect);
    try std.testing.expect(HintPromptFormat.hint4v2_s16d16.facts().served_expert_regdirect);
    for (NEW_FORMATS) |fmt| {
        try std.testing.expect(!fmt.facts().served_expert_regdirect);
        const default_sw: lm.RegdirectSwitches = .{};
        try std.testing.expect(!default_sw.isEnabled(fmt));
        const only_sw = lm.RegdirectSwitches.only(fmt);
        try std.testing.expect(only_sw.isEnabled(fmt));
        for (NEW_FORMATS) |other| {
            if (other != fmt) try std.testing.expect(!only_sw.isEnabled(other));
        }
    }

    // 2. Prewarm every new format's RegDirect S1/S2 pipelines upfront and verify rt_jit == 0 afterwards.
    for (NEW_FORMATS) |fmt| {
        try lm.prewarmRegdirect(ctx.dev, &ctx.pipelines, fmt);
    }
    const rt_after_prewarm = ctx.dev.runtimeCompileCount();

    const tile_cnts = [_]u32{ 1, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32 };
    const n_tiles: u32 = tile_cnts.len;
    const max_tiles: u32 = n_tiles + 4;
    const n_exp: u32 = 4;
    var total_pairs: u32 = 0;
    var tile_starts: [tile_cnts.len]u32 = undefined;
    var tile_exps: [tile_cnts.len]u32 = undefined;
    for (tile_cnts, 0..) |cnt, ti| {
        tile_starts[ti] = total_pairs;
        tile_exps[ti] = @intCast(ti % n_exp);
        total_pairs += cnt;
    }
    const m_rows: u32 = 37;

    for (NEW_FORMATS, 0..) |fmt, fi| {
        const wq_s1_cols = fmt.weightBytesPerRow(K_OUT);
        const wm_s1_cols = fmt.msLastDim(K_OUT);
        const wq_s2_cols = fmt.weightBytesPerRow(INTER);
        const wm_s2_cols = fmt.msLastDim(INTER);
        const wm_pad: usize = if (fmt == .hint2v2_g8m5) 4 else 256; // exercise 4B-only alignment on HINT2v2
        const sw = lm.RegdirectSwitches.only(fmt);

        // ── S1 parity (`cnt` in {1..32}, offset=false & offset=true) + Unpack cross-check ──
        for ([_]bool{ false, true }) |use_offset| {
            try arena.reset();
            const pad: usize = if (use_offset) 256 else 0;
            const xq = try allocOffsetTensorAlign(&arena, &.{ @intCast(m_rows), @intCast(K_OUT) }, .int8, pad);
            const w_q = try allocOffsetTensorAlign(&arena, &.{ @intCast(n_exp), @intCast(2 * INTER), @intCast(wq_s1_cols) }, .uint8, pad);
            const w_m = try allocOffsetTensorAlign(&arena, &.{ @intCast(n_exp), @intCast(2 * INTER), @intCast(wm_s1_cols) }, .uint8, if (use_offset) wm_pad else 0);
            const xs = try allocOffsetTensorAlign(&arena, &.{ @intCast(KG_S1), @intCast(m_rows) }, .float32, pad);
            const ws = try allocOffsetTensorAlign(&arena, &.{ @intCast(n_exp), @intCast(2 * INTER), @intCast(KG_S1) }, .float32, pad);
            const tiles = try allocOffsetTensorAlign(&arena, &.{ @intCast(max_tiles), 4 }, .uint32, pad);
            const tile_meta = try allocOffsetTensorAlign(&arena, &.{4}, .uint32, pad);
            const rmap = try allocOffsetTensorAlign(&arena, &.{@intCast(total_pairs)}, .uint32, pad);
            const out_gpu = try GuardedBf16.alloc(&arena, &.{ @intCast(total_pairs), @intCast(INTER) }, use_offset);
            const out_gpu2 = try GuardedBf16.alloc(&arena, &.{ @intCast(total_pairs), @intCast(INTER) }, use_offset);

            const seed_off: u64 = (@as(u64, fi) << 16) + (if (use_offset) @as(u64, 0x1000) else 0);
            fillI8(xq.hostSlice(i8).?, 0x5100_0001 + seed_off);
            fillU8(w_q.hostSlice(u8).?, 0x5100_0002 + seed_off);
            fillU8(w_m.hostSlice(u8).?, 0x5100_0003 + seed_off);
            fillF32(xs.hostSlice(f32).?, 0x5100_0004 + seed_off, 0.005, 0.04);
            fillF32(ws.hostSlice(f32).?, 0x5100_0005 + seed_off, 0.005, 0.04);

            @memset(tiles.hostSlice(u32).?, 0);
            const tsl = tiles.hostSlice(u32).?;
            for (0..n_tiles) |ti| {
                tsl[ti * 4 + 0] = tile_exps[ti];
                tsl[ti * 4 + 1] = tile_starts[ti];
                tsl[ti * 4 + 2] = tile_cnts[ti];
                tsl[ti * 4 + 3] = 0;
            }
            const tm = tile_meta.hostSlice(u32).?;
            tm[0] = total_pairs;
            tm[1] = n_tiles;
            tm[2] = 0;
            tm[3] = n_tiles;
            for (rmap.hostSlice(u32).?, 0..) |*r, i| r.* = @intCast((i * 11 + 5) % m_rows);

            const w_rows_s1: usize = @as(usize, n_exp) * 2 * INTER;
            const w_cpu_i8 = try allocator.alloc(i8, w_rows_s1 * K_OUT);
            defer allocator.free(w_cpu_i8);
            cpuDecodeHintV2Weight(fmt, w_q.hostSlice(u8).?, w_m.hostSlice(u8).?, w_rows_s1, K_OUT, w_cpu_i8);

            // Cross-check CPU decoder against GPU `encodeHint4v2Unpack` (0 byte diffs!).
            if (!use_offset) {
                const w_q_2d = try viewAt(w_q, 0, &.{ @intCast(w_rows_s1), @intCast(wq_s1_cols) }, .uint8);
                const w_m_2d = try viewAt(w_m, 0, &.{ @intCast(w_rows_s1), @intCast(wm_s1_cols) }, .uint8);
                const w_gpu_i8 = try arena.allocTensor(&.{ @intCast(w_rows_s1), @intCast(K_OUT) }, .int8);
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try nax_int8.encodeHint4v2Unpack(ctx.dev, &ctx.pipelines, &enc, .{
                    .format = fmt,
                    .w_pack = w_q_2d,
                    .m_scales = w_m_2d,
                    .q_out = w_gpu_i8,
                    .total_rows = @intCast(w_rows_s1),
                    .k_dim = K_OUT,
                });
                enc.end();
                _ = try cb.commitAndWait();
                try std.testing.expectEqualSlices(i8, w_cpu_i8, w_gpu_i8.hostSlice(i8).?);
            }

            // Fail-closed refusal when switch is left at default (`false`)
            const spec_off: lm.HintV2MoeRegdirectS1Spec = .{
                .format = fmt,
                .switches = .{},
                .xq = xq,
                .w_q = w_q,
                .w_m = w_m,
                .xs = xs,
                .ws = ws,
                .tiles = tiles,
                .tile_meta = tile_meta,
                .rmap = rmap,
                .act_sw = out_gpu.view,
                .max_tiles = max_tiles,
            };
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try std.testing.expectError(
                    error.UnsupportedOperation,
                    lm.encodeHintV2MoeRegdirectS1(ctx.dev, &ctx.pipelines, &enc, spec_off),
                );
                enc.end();
            }

            var spec = spec_off;
            spec.switches = sw;
            const rt_before_s1 = ctx.dev.runtimeCompileCount();
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                const res = try lm.encodeHintV2MoeRegdirectS1(ctx.dev, &ctx.pipelines, &enc, spec);
                try assertOccupancy(res);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try std.testing.expectEqual(rt_before_s1, ctx.dev.runtimeCompileCount());
            try out_gpu.checkGuards();

            // Repeat determinism (0-ULP bit-identical)
            var spec2 = spec;
            spec2.act_sw = out_gpu2.view;
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try lm.encodeHintV2MoeRegdirectS1(ctx.dev, &ctx.pipelines, &enc, spec2);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try out_gpu2.checkGuards();
            try std.testing.expectEqualSlices(u16, out_gpu.view.hostSlice(u16).?, out_gpu2.view.hostSlice(u16).?);

            // Oracle parity across every tile & row
            const xq_sl = xq.hostSlice(i8).?;
            const xs_sl = xs.hostSlice(f32).?;
            const ws_sl = ws.hostSlice(f32).?;
            const rmap_sl = rmap.hostSlice(u32).?;
            const got_sl = out_gpu.view.hostSlice(u16).?;
            var max_ulp: u32 = 0;
            var ulp1_cnt: usize = 0;
            for (0..n_tiles) |ti| {
                const ex: usize = tile_exps[ti];
                const p0: usize = tile_starts[ti];
                const cnt: usize = tile_cnts[ti];
                for (0..cnt) |lr| {
                    const pair_row = p0 + lr;
                    const tok: usize = rmap_sl[pair_row];
                    for (0..INTER) |col| {
                        var acc_g: f32 = 0.0;
                        var acc_u: f32 = 0.0;
                        const row_g = ex * (2 * INTER) + col;
                        const row_u = ex * (2 * INTER) + INTER + col;
                        for (0..KG_S1) |g| {
                            var dot_g: i32 = 0;
                            var dot_u: i32 = 0;
                            const k0 = g * 256;
                            for (0..256) |kk| {
                                const xv: i32 = xq_sl[tok * K_OUT + k0 + kk];
                                dot_g += xv * @as(i32, w_cpu_i8[row_g * K_OUT + k0 + kk]);
                                dot_u += xv * @as(i32, w_cpu_i8[row_u * K_OUT + k0 + kk]);
                            }
                            const xsv = xs_sl[g * m_rows + tok];
                            const wsg = ws_sl[row_g * KG_S1 + g];
                            const wsu = ws_sl[row_u * KG_S1 + g];
                            if (g == 0) {
                                acc_g = @as(f32, @floatFromInt(dot_g)) * (xsv * wsg);
                                acc_u = @as(f32, @floatFromInt(dot_u)) * (xsv * wsu);
                            } else {
                                acc_g = @mulAdd(f32, @as(f32, @floatFromInt(dot_g)), xsv * wsg, acc_g);
                                acc_u = @mulAdd(f32, @as(f32, @floatFromInt(dot_u)), xsv * wsu, acc_u);
                            }
                        }
                        const exp_f = (acc_g / (1.0 + @exp(-acc_g))) * acc_u;
                        const exp_b = f32ToBf16(exp_f);
                        const got_b = got_sl[pair_row * INTER + col];
                        if (got_b != exp_b) {
                            const d = bf16UlpDiff(got_b, exp_b);
                            if (d > max_ulp) max_ulp = d;
                            if (d == 1) ulp1_cnt += 1 else {
                                std.debug.print("S1 mismatch fmt={s} offset={} tile={} lr={} col={} got=0x{x} exp=0x{x}\n", .{ @tagName(fmt), use_offset, ti, lr, col, got_b, exp_b });
                                return error.TestUnexpectedResult;
                            }
                        }
                    }
                }
            }
            try std.testing.expect(max_ulp <= 1);
            try std.testing.expect(ulp1_cnt * 1000 <= @as(usize, total_pairs) * INTER);

            // Row-invariance (`cnt=1` vs `16` vs `17` vs `32`) + NaN isolation
            if (!use_offset) {
                tsl[0 * 4 + 0] = 0;
                tsl[5 * 4 + 0] = 0;
                tsl[6 * 4 + 0] = 0;
                tsl[11 * 4 + 0] = 0;
                rmap_sl[tile_starts[0]] = 0;
                rmap_sl[tile_starts[5] + 15] = 0;
                rmap_sl[tile_starts[6] + 16] = 0;
                rmap_sl[tile_starts[11] + 31] = 0;
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try lm.encodeHintV2MoeRegdirectS1(ctx.dev, &ctx.pipelines, &enc, spec);
                enc.end();
                _ = try cb.commitAndWait();
                const r0 = got_sl[tile_starts[0] * INTER .. (tile_starts[0] + 1) * INTER];
                const r15 = got_sl[(tile_starts[5] + 15) * INTER .. (tile_starts[5] + 16) * INTER];
                const r16 = got_sl[(tile_starts[6] + 16) * INTER .. (tile_starts[6] + 17) * INTER];
                const r31 = got_sl[(tile_starts[11] + 31) * INTER .. (tile_starts[11] + 32) * INTER];
                try std.testing.expectEqualSlices(u16, r0, r15);
                try std.testing.expectEqualSlices(u16, r0, r16);
                try std.testing.expectEqualSlices(u16, r0, r31);

                const clean_copy = try allocator.dupe(u16, got_sl);
                defer allocator.free(clean_copy);
                xs_sl[0 * m_rows + 0] = std.math.nan(f32);
                var cb2 = try ctx.beginCommandBuffer(false);
                var enc2 = try cb2.beginCompute();
                _ = try lm.encodeHintV2MoeRegdirectS1(ctx.dev, &ctx.pipelines, &enc2, spec);
                enc2.end();
                _ = try cb2.commitAndWait();
                for (0..total_pairs) |pr| {
                    const row_sl = got_sl[pr * INTER .. (pr + 1) * INTER];
                    if (rmap_sl[pr] == 0) {
                        var nonfin: usize = 0;
                        for (row_sl) |b| if (!bf16IsFinite(b)) {
                            nonfin += 1;
                        };
                        try std.testing.expectEqual(@as(usize, INTER), nonfin);
                    } else {
                        try std.testing.expectEqualSlices(u16, clean_copy[pr * INTER .. (pr + 1) * INTER], row_sl);
                    }
                }
            }
        }

        // ── S2 parity (`cnt` in {1..32}, offset=false & offset=true): STRICT 0-ULP BIT-EXACT ──
        for ([_]bool{ false, true }) |use_offset| {
            try arena.reset();
            const pad: usize = if (use_offset) 256 else 0;
            const act_q = try allocOffsetTensorAlign(&arena, &.{ @intCast(total_pairs), @intCast(INTER) }, .int8, pad);
            const w_dn_q = try allocOffsetTensorAlign(&arena, &.{ @intCast(n_exp), @intCast(K_OUT), @intCast(wq_s2_cols) }, .uint8, pad);
            const w_dn_m = try allocOffsetTensorAlign(&arena, &.{ @intCast(n_exp), @intCast(K_OUT), @intCast(wm_s2_cols) }, .uint8, if (use_offset) wm_pad else 0);
            const act_s = try allocOffsetTensorAlign(&arena, &.{ @intCast(KG_S2), @intCast(total_pairs) }, .float32, pad);
            const ws_dn = try allocOffsetTensorAlign(&arena, &.{ @intCast(n_exp), @intCast(K_OUT), @intCast(KG_S2) }, .float32, pad);
            const tiles = try allocOffsetTensorAlign(&arena, &.{ @intCast(max_tiles), 4 }, .uint32, pad);
            const tile_meta = try allocOffsetTensorAlign(&arena, &.{4}, .uint32, pad);
            const sorted_pair = try allocOffsetTensorAlign(&arena, &.{@intCast(total_pairs)}, .uint32, pad);
            const scores = try allocOffsetTensorAlign(&arena, &.{@intCast(total_pairs)}, .bfloat16, pad);
            const out_gpu = try GuardedBf16.alloc(&arena, &.{ @intCast(total_pairs), @intCast(K_OUT) }, use_offset);
            const out_gpu2 = try GuardedBf16.alloc(&arena, &.{ @intCast(total_pairs), @intCast(K_OUT) }, use_offset);

            const seed_off: u64 = (@as(u64, fi) << 16) + (if (use_offset) @as(u64, 0x2000) else 0);
            fillI8(act_q.hostSlice(i8).?, 0x5200_0001 + seed_off);
            fillU8(w_dn_q.hostSlice(u8).?, 0x5200_0002 + seed_off);
            fillU8(w_dn_m.hostSlice(u8).?, 0x5200_0003 + seed_off);
            fillF32(act_s.hostSlice(f32).?, 0x5200_0004 + seed_off, 0.01, 0.15);
            fillF32(ws_dn.hostSlice(f32).?, 0x5200_0005 + seed_off, 0.01, 0.15);
            fillBf16(scores.hostSlice(u16).?, 0x5200_0006 + seed_off, 1.0);

            @memset(tiles.hostSlice(u32).?, 0);
            const tsl = tiles.hostSlice(u32).?;
            for (0..n_tiles) |ti| {
                tsl[ti * 4 + 0] = tile_exps[ti];
                tsl[ti * 4 + 1] = tile_starts[ti];
                tsl[ti * 4 + 2] = tile_cnts[ti];
                tsl[ti * 4 + 3] = 0;
            }
            const tm = tile_meta.hostSlice(u32).?;
            tm[0] = total_pairs;
            tm[1] = n_tiles;
            tm[2] = 0;
            tm[3] = n_tiles;
            for (sorted_pair.hostSlice(u32).?, 0..) |*sp, i| sp.* = @intCast((i * 7 + 3) % total_pairs);

            const w_rows_s2: usize = @as(usize, n_exp) * K_OUT;
            const w_cpu_i8 = try allocator.alloc(i8, w_rows_s2 * INTER);
            defer allocator.free(w_cpu_i8);
            cpuDecodeHintV2Weight(fmt, w_dn_q.hostSlice(u8).?, w_dn_m.hostSlice(u8).?, w_rows_s2, INTER, w_cpu_i8);

            // Fail-closed refusal when switch is left at default (`false`)
            const spec_off: lm.HintV2MoeRegdirectS2Spec = .{
                .format = fmt,
                .switches = .{},
                .act_q = act_q,
                .w_dn_q = w_dn_q,
                .w_dn_m = w_dn_m,
                .act_s = act_s,
                .ws_dn = ws_dn,
                .tiles = tiles,
                .tile_meta = tile_meta,
                .sorted_pair = sorted_pair,
                .scores = scores,
                .y2_sorted = out_gpu.view,
                .max_tiles = max_tiles,
            };
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try std.testing.expectError(
                    error.UnsupportedOperation,
                    lm.encodeHintV2MoeRegdirectS2(ctx.dev, &ctx.pipelines, &enc, spec_off),
                );
                enc.end();
            }

            var spec = spec_off;
            spec.switches = sw;
            const rt_before_s2 = ctx.dev.runtimeCompileCount();
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                const res = try lm.encodeHintV2MoeRegdirectS2(ctx.dev, &ctx.pipelines, &enc, spec);
                try assertOccupancy(res);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try std.testing.expectEqual(rt_before_s2, ctx.dev.runtimeCompileCount());
            try out_gpu.checkGuards();

            var spec2 = spec;
            spec2.y2_sorted = out_gpu2.view;
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try lm.encodeHintV2MoeRegdirectS2(ctx.dev, &ctx.pipelines, &enc, spec2);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try out_gpu2.checkGuards();
            try std.testing.expectEqualSlices(u16, out_gpu.view.hostSlice(u16).?, out_gpu2.view.hostSlice(u16).?);

            const aq_sl = act_q.hostSlice(i8).?;
            const as_sl = act_s.hostSlice(f32).?;
            const ws_sl = ws_dn.hostSlice(f32).?;
            const sp_sl = sorted_pair.hostSlice(u32).?;
            const sc_sl = scores.hostSlice(u16).?;
            const got_sl = out_gpu.view.hostSlice(u16).?;
            for (0..n_tiles) |ti| {
                const ex: usize = tile_exps[ti];
                const p0: usize = tile_starts[ti];
                const cnt: usize = tile_cnts[ti];
                for (0..cnt) |lr| {
                    const row = p0 + lr;
                    const sc_f = bf16ToF32(sc_sl[sp_sl[row]]);
                    for (0..K_OUT) |col| {
                        var acc: f32 = 0.0;
                        const w_row = ex * K_OUT + col;
                        for (0..KG_S2) |g| {
                            var dot: i32 = 0;
                            const k0 = g * 256;
                            for (0..256) |kk| {
                                dot += @as(i32, aq_sl[row * INTER + k0 + kk]) * @as(i32, w_cpu_i8[w_row * INTER + k0 + kk]);
                            }
                            const asv = as_sl[g * total_pairs + row];
                            const wsv = ws_sl[w_row * KG_S2 + g];
                            if (g == 0) {
                                acc = @as(f32, @floatFromInt(dot)) * (asv * wsv);
                            } else {
                                acc = @mulAdd(f32, @as(f32, @floatFromInt(dot)), asv * wsv, acc);
                            }
                        }
                        const exp_b = f32ToBf16(acc * sc_f);
                        const got_b = got_sl[row * K_OUT + col];
                        if (got_b != exp_b) {
                            std.debug.print("S2 mismatch fmt={s} offset={} tile={} lr={} col={} got=0x{x} exp=0x{x}\n", .{ @tagName(fmt), use_offset, ti, lr, col, got_b, exp_b });
                            return error.TestUnexpectedResult;
                        }
                    }
                }
            }

            if (!use_offset) {
                const clean_copy = try allocator.dupe(u16, got_sl);
                defer allocator.free(clean_copy);
                const r_nan: usize = tile_starts[5] + 11;
                const r_inf: usize = tile_starts[11] + 19;
                for (sp_sl, 0..) |*sp, i| sp.* = @intCast(i);
                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    _ = try lm.encodeHintV2MoeRegdirectS2(ctx.dev, &ctx.pipelines, &enc, spec);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                @memcpy(clean_copy, got_sl);
                sc_sl[r_nan] = BF16_NAN_BITS;
                sc_sl[r_inf] = BF16_PINF_BITS;
                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    _ = try lm.encodeHintV2MoeRegdirectS2(ctx.dev, &ctx.pipelines, &enc, spec);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                for (0..total_pairs) |pr| {
                    const row_sl = got_sl[pr * K_OUT .. (pr + 1) * K_OUT];
                    if (pr == r_nan or pr == r_inf) {
                        var nonfin: usize = 0;
                        for (row_sl) |b| if (!bf16IsFinite(b)) {
                            nonfin += 1;
                        };
                        try std.testing.expectEqual(@as(usize, K_OUT), nonfin);
                    } else {
                        try std.testing.expectEqualSlices(u16, clean_copy[pr * K_OUT .. (pr + 1) * K_OUT], row_sl);
                    }
                }
            }
        }
        std.debug.print("[gpu-regdirect-hintv2] PASS fmt={s}: S1/S2 oracle parity (cnt=1..32, offset views), Unpack 0-diff, row-invariance, NaN/Inf isolation\n", .{@tagName(fmt)});
    }
    _ = rt_after_prewarm;
}

/// Runs the complete RegDirect MoE routed pipeline for arbitrary `M in {24..128}`:
///   `RouteParFastInv` (M <= 64) or `RouteParPass1 + RouteParPass2Inv` (M > 64)
///   -> `encodeHintV2MoeRegdirectS1` -> `encodeQuantB256` -> `encodeHintV2MoeRegdirectS2` -> `encodeSumTopkSharedInv`.
fn runRegdirectPipeline(
    ctx: *qs.Context,
    arena: *qs.Arena,
    fmt: HintPromptFormat,
    m_rows: u32,
    xq: qs.Tensor,
    xs: qs.Tensor,
    inds: qs.Tensor,
    scores: qs.Tensor,
    w_gu_q: qs.Tensor,
    w_gu_m: qs.Tensor,
    w_gu_s: qs.Tensor,
    w_dn_q: qs.Tensor,
    w_dn_m: qs.Tensor,
    w_dn_s: qs.Tensor,
    shared_zero: qs.Tensor,
    gate_zero: qs.Tensor,
    out_buf: qs.Tensor,
) !void {
    const p_pairs: u32 = m_rows * TOPK;
    const max_t = prs.parMaxTiles(p_pairs);
    const sorted_pair = try arena.allocTensor(&.{@intCast(p_pairs)}, .uint32);
    const rmap = try arena.allocTensor(&.{@intCast(p_pairs)}, .uint32);
    const tiles = try arena.allocTensor(&.{ @intCast(max_t), 4 }, .uint32);
    const tile_meta = try arena.allocTensor(&.{4}, .uint32);
    const inv_pair = try arena.allocTensor(&.{@intCast(p_pairs)}, .uint32);
    const act_sw = try arena.allocTensor(&.{ @intCast(p_pairs), @intCast(INTER) }, .bfloat16);
    const act_q = try arena.allocTensor(&.{ @intCast(p_pairs), @intCast(INTER) }, .int8);
    const act_s = try arena.allocTensor(&.{ @intCast(KG_S2), @intCast(p_pairs) }, .float32);
    const y2_sorted = try arena.allocTensor(&.{ @intCast(p_pairs), @intCast(K_OUT) }, .bfloat16);

    const sw = lm.RegdirectSwitches.only(fmt);

    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    if (p_pairs <= prs.PAR_FAST_MAX_PAIRS) {
        _ = try prs.encodeMoeRouteParFastInv(ctx.dev, &ctx.pipelines, &enc, .{
            .inds = inds,
            .sorted_pair = sorted_pair,
            .rmap = rmap,
            .tiles = tiles,
            .tile_meta = tile_meta,
            .inv_pair = inv_pair,
        });
    } else {
        const nb = prs.parNumBlocks(p_pairs);
        const local_rank = try arena.allocTensor(&.{@intCast(p_pairs)}, .uint8);
        const block_hist = try arena.allocTensor(&.{ @intCast(nb), @intCast(E_SERVED) }, .uint32);
        _ = try prs.encodeMoeRouteParPass1(ctx.dev, &ctx.pipelines, &enc, .{
            .inds = inds,
            .local_rank = local_rank,
            .block_hist = block_hist,
        });
        enc.memoryBarrierBuffers();
        _ = try prs.encodeMoeRouteParPass2Inv(ctx.dev, &ctx.pipelines, &enc, .{
            .inds = inds,
            .local_rank = local_rank,
            .block_hist = block_hist,
            .sorted_pair = sorted_pair,
            .rmap = rmap,
            .tiles = tiles,
            .tile_meta = tile_meta,
            .inv_pair = inv_pair,
        });
    }
    enc.memoryBarrierBuffers();

    const rt_s1 = ctx.dev.runtimeCompileCount();
    const s1_res = try lm.encodeHintV2MoeRegdirectS1(ctx.dev, &ctx.pipelines, &enc, .{
        .format = fmt,
        .switches = sw,
        .xq = xq,
        .w_q = w_gu_q,
        .w_m = w_gu_m,
        .xs = xs,
        .ws = w_gu_s,
        .tiles = tiles,
        .tile_meta = tile_meta,
        .rmap = rmap,
        .act_sw = act_sw,
        .max_tiles = max_t,
    });
    try assertOccupancy(s1_res);
    try std.testing.expectEqual(rt_s1, ctx.dev.runtimeCompileCount());
    enc.memoryBarrierBuffers();

    _ = try quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &enc, .{
        .x = act_sw,
        .q = act_q,
        .s = act_s,
        .variant = .moe_fast2,
    });
    enc.memoryBarrierBuffers();

    const rt_s2 = ctx.dev.runtimeCompileCount();
    const s2_res = try lm.encodeHintV2MoeRegdirectS2(ctx.dev, &ctx.pipelines, &enc, .{
        .format = fmt,
        .switches = sw,
        .act_q = act_q,
        .w_dn_q = w_dn_q,
        .w_dn_m = w_dn_m,
        .act_s = act_s,
        .ws_dn = w_dn_s,
        .tiles = tiles,
        .tile_meta = tile_meta,
        .sorted_pair = sorted_pair,
        .scores = scores,
        .y2_sorted = y2_sorted,
        .max_tiles = max_t,
    });
    try assertOccupancy(s2_res);
    try std.testing.expectEqual(rt_s2, ctx.dev.runtimeCompileCount());
    enc.memoryBarrierBuffers();

    _ = try sum_topk.encodeSumTopkSharedInv(ctx.dev, &ctx.pipelines, &enc, .{
        .y_pairs = y2_sorted,
        .inv_pair = inv_pair,
        .shared = shared_zero,
        .gate = gate_zero,
        .out = out_buf,
    });
    enc.end();
    _ = try cb.commitAndWait();
}

/// Runs `encodeMoeUnifiedVerify` across arbitrary `M >= 2` by splitting into `2..16`-row chunks.
fn runUnifiedVerifyChunked(
    ctx: *qs.Context,
    arena: *qs.Arena,
    pack: moe_u.Pack,
    m_rows: u32,
    x_rot: qs.Tensor,
    inds: qs.Tensor,
    scores: qs.Tensor,
    gate_zero: qs.Tensor,
    w_gu_q: qs.Tensor,
    w_gu_m: qs.Tensor,
    w_gu_s: qs.Tensor,
    w_sgu_zero: qs.Tensor,
    ws_sgu_zero: qs.Tensor,
    w_dn_q: qs.Tensor,
    w_dn_m: qs.Tensor,
    w_dn_s: qs.Tensor,
    w_sdn_zero: qs.Tensor,
    ws_sdn_zero: qs.Tensor,
    out_buf: qs.Tensor,
) !void {
    const sw_scratch = try arena.allocTensor(&.{@intCast(moe_u.verifySwScratchElems(pack, 16, INTER, NS_SHARED))}, .float32);
    const act_elems = moe_u.verifyActScratchElemsForPack(pack, null, 16, INTER, NS_SHARED);
    const act_scratch: ?qs.Tensor = if (act_elems > 0)
        try arena.allocTensor(&.{@intCast(act_elems)}, .bfloat16)
    else
        null;

    var off: u32 = 0;
    while (off < m_rows) {
        const rem = m_rows - off;
        // Ensure every chunk is in `2..16` (e.g. rem == 17 -> 9 + 8).
        const take: u32 = if (rem <= 16) rem else if (rem == 17) 9 else 16;
        const x_c = try x_rot.sliceDim0(off, take);
        const ind_c = try inds.sliceDim0(off * TOPK, take * TOPK);
        const sc_c = try scores.sliceDim0(off * TOPK, take * TOPK);
        const gate_c = try gate_zero.sliceDim0(off, take);
        const out_c = try out_buf.sliceDim0(off, take);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, .{
            .pack = pack,
            .m_rows = take,
            .k_dim = K_OUT,
            .h_dim = K_OUT,
            .inter = INTER,
            .ns = NS_SHARED,
            .e_dim = E_SERVED,
            .x_in = x_c,
            .inds = ind_c,
            .scores = sc_c,
            .gate = gate_c,
            .w_gu_q = w_gu_q,
            .w_gu_ms = w_gu_m,
            .w_gu_s = w_gu_s,
            .w_sgu = w_sgu_zero,
            .ws_sgu = ws_sgu_zero,
            .w_dn_q = w_dn_q,
            .w_dn_ms = w_dn_m,
            .w_dn_s = w_dn_s,
            .w_sdn = w_sdn_zero,
            .ws_sdn = ws_sdn_zero,
            .sw_scratch_f32 = sw_scratch,
            .act_scratch = act_scratch,
            .out = out_c,
        });
        enc.end();
        _ = try cb.commitAndWait();
        off += take;
    }
}

test "gpu-regdirect-hintv2: rows 24..128 exact S2 unified parity, row-invariance, reversed-order invariance, and full unified cross-check" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var w_arena = try ctx.createArena(768 * 1024 * 1024);
    defer w_arena.deinit();
    var scratch = try ctx.createArena(128 * 1024 * 1024);
    defer scratch.deinit();

    for (NEW_FORMATS) |fmt| {
        try lm.prewarmRegdirect(ctx.dev, &ctx.pipelines, fmt);
    }

    const batch_sizes = [_]u32{ 24, 32, 64, 65, 96, 128 };
    const max_m: u32 = 128;

    // Shared routing + activations (identical across M=24..128 prefix so rows 0..23 must be 0-ULP invariant).
    const x_all_host = try allocator.alloc(u16, @as(usize, max_m) * K_OUT);
    defer allocator.free(x_all_host);
    fillBf16(x_all_host, 0x7700_0001, 0.35);

    const inds_all_host = try allocator.alloc(u32, @as(usize, max_m) * TOPK);
    defer allocator.free(inds_all_host);
    const scores_all_host = try allocator.alloc(u16, @as(usize, max_m) * TOPK);
    defer allocator.free(scores_all_host);
    {
        var prng = std.Random.DefaultPrng.init(0x7700_0002);
        const rnd = prng.random();
        for (0..max_m) |r| {
            // Mix popular experts (0..15) so tiles exercise cnt > 32 splitting + rare experts across E=256.
            var used: [TOPK]u32 = undefined;
            for (0..TOPK) |k| {
                var e: u32 = undefined;
                while (true) {
                    e = if (k < 4) rnd.uintLessThan(u32, 16) else rnd.uintLessThan(u32, E_SERVED);
                    var dup = false;
                    for (used[0..k]) |u| if (u == e) {
                        dup = true;
                        break;
                    };
                    if (!dup) break;
                }
                used[k] = e;
                inds_all_host[r * TOPK + k] = e;
                scores_all_host[r * TOPK + k] = f32ToBf16(0.05 + rnd.float(f32) * 0.2);
            }
        }
    }

    for (NEW_FORMATS, 0..) |fmt, fi| {
        try w_arena.reset();
        const pack = unifiedPackOf(fmt);
        const wq_s1_cols = fmt.weightBytesPerRow(K_OUT);
        const wm_s1_cols = fmt.msLastDim(K_OUT);
        const wq_s2_cols = fmt.weightBytesPerRow(INTER);
        const wm_s2_cols = fmt.msLastDim(INTER);

        const w_gu_q = try w_arena.allocTensor(&.{ @intCast(E_SERVED), @intCast(2 * INTER), @intCast(wq_s1_cols) }, .uint8);
        const w_gu_m = try w_arena.allocTensor(&.{ @intCast(E_SERVED), @intCast(2 * INTER), @intCast(wm_s1_cols) }, .uint8);
        const w_gu_s = try w_arena.allocTensor(&.{ @intCast(E_SERVED), @intCast(2 * INTER), @intCast(KG_S1) }, .float32);
        const w_dn_q = try w_arena.allocTensor(&.{ @intCast(E_SERVED), @intCast(K_OUT), @intCast(wq_s2_cols) }, .uint8);
        const w_dn_m = try w_arena.allocTensor(&.{ @intCast(E_SERVED), @intCast(K_OUT), @intCast(wm_s2_cols) }, .uint8);
        const w_dn_s = try w_arena.allocTensor(&.{ @intCast(E_SERVED), @intCast(K_OUT), @intCast(KG_S2) }, .float32);

        // Zero shared expert weights so both RegDirect and unified compute pure routed MoE.
        const w_sgu_zero = try w_arena.allocTensor(&.{ @intCast(2 * NS_SHARED), @intCast(K_OUT) }, .int8);
        const ws_sgu_zero = try w_arena.allocTensor(&.{ @intCast(KG_S1), @intCast(2 * NS_SHARED) }, .float32);
        const w_sdn_zero = try w_arena.allocTensor(&.{ @intCast(K_OUT), @intCast(NS_SHARED) }, .int8);
        const ws_sdn_zero = try w_arena.allocTensor(&.{ @intCast(KG_S2), @intCast(K_OUT) }, .float32);
        @memset(w_sgu_zero.hostSlice(i8).?, 0);
        @memset(ws_sgu_zero.hostSlice(f32).?, 0.0);
        @memset(w_sdn_zero.hostSlice(i8).?, 0);
        @memset(ws_sdn_zero.hostSlice(f32).?, 0.0);

        const fseed: u64 = (@as(u64, fi) << 20);
        fillU8(w_gu_q.hostSlice(u8).?, 0x7800_0001 + fseed);
        fillU8(w_gu_m.hostSlice(u8).?, 0x7800_0002 + fseed);
        fillF32(w_gu_s.hostSlice(f32).?, 0x7800_0003 + fseed, 0.002, 0.015);
        fillU8(w_dn_q.hostSlice(u8).?, 0x7800_0004 + fseed);
        fillU8(w_dn_m.hostSlice(u8).?, 0x7800_0005 + fseed);
        fillF32(w_dn_s.hostSlice(f32).?, 0x7800_0006 + fseed, 0.002, 0.015);

        // ── Part A: Exact 0-ULP S2+SumTopk comparison against `encodeMoeUnifiedDecodeS2` (M=24, 65, 128) ──
        // With integer `act_q in [-4, 4]`, dyadic power-of-2 scales (`1/128`, `1.0`), and 1 active expert
        // per row (`score = 1/8` on slot `r % 8`, `0.0` on other 7 slots so per-expert bf16 staging in
        // `y2_sorted` has no cross-expert intermediate rounding difference vs unified f32 sum), every
        // output element is 0-ULP bit-identical to `encodeMoeUnifiedDecodeS2` across M=24, 65, 128!
        {
            const w_dn_s_one = try w_arena.allocTensor(&.{ @intCast(E_SERVED), @intCast(K_OUT), @intCast(KG_S2) }, .float32);
            @memset(w_dn_s_one.hostSlice(f32).?, 1.0);
            for ([_]u32{ 24, 65, 128 }) |m_exact| {
                try scratch.reset();
                const p_pairs = m_exact * TOPK;
                const max_t = prs.parMaxTiles(p_pairs);
                const inds = try scratch.allocTensor(&.{@intCast(p_pairs)}, .uint32);
                const scores = try scratch.allocTensor(&.{@intCast(p_pairs)}, .bfloat16);
                @memcpy(inds.hostSlice(u32).?, inds_all_host[0..p_pairs]);
                const sc_sl = scores.hostSlice(u16).?;
                @memset(sc_sl, 0);
                for (0..m_exact) |r| {
                    sc_sl[r * TOPK + (r % TOPK)] = f32ToBf16(0.125);
                }

                // Route sort first so we know exact `sorted_pair` mapping between pair order and sorted order.
                const sorted_pair = try scratch.allocTensor(&.{@intCast(p_pairs)}, .uint32);
                const rmap = try scratch.allocTensor(&.{@intCast(p_pairs)}, .uint32);
                const tiles = try scratch.allocTensor(&.{ @intCast(max_t), 4 }, .uint32);
                const tile_meta = try scratch.allocTensor(&.{4}, .uint32);
                const inv_pair = try scratch.allocTensor(&.{@intCast(p_pairs)}, .uint32);
                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    if (p_pairs <= prs.PAR_FAST_MAX_PAIRS) {
                        _ = try prs.encodeMoeRouteParFastInv(ctx.dev, &ctx.pipelines, &enc, .{
                            .inds = inds,
                            .sorted_pair = sorted_pair,
                            .rmap = rmap,
                            .tiles = tiles,
                            .tile_meta = tile_meta,
                            .inv_pair = inv_pair,
                        });
                    } else {
                        const nb = prs.parNumBlocks(p_pairs);
                        const local_rank = try scratch.allocTensor(&.{@intCast(p_pairs)}, .uint8);
                        const block_hist = try scratch.allocTensor(&.{ @intCast(nb), @intCast(E_SERVED) }, .uint32);
                        _ = try prs.encodeMoeRouteParPass1(ctx.dev, &ctx.pipelines, &enc, .{
                            .inds = inds,
                            .local_rank = local_rank,
                            .block_hist = block_hist,
                        });
                        enc.memoryBarrierBuffers();
                        _ = try prs.encodeMoeRouteParPass2Inv(ctx.dev, &ctx.pipelines, &enc, .{
                            .inds = inds,
                            .local_rank = local_rank,
                            .block_hist = block_hist,
                            .sorted_pair = sorted_pair,
                            .rmap = rmap,
                            .tiles = tiles,
                            .tile_meta = tile_meta,
                            .inv_pair = inv_pair,
                        });
                    }
                    enc.end();
                    _ = try cb.commitAndWait();
                }

                // Construct identical exact dyadic activations for both RegDirect S2 (sorted pair order)
                // and `encodeMoeUnifiedDecodeS2` (unsorted `[M, 8*INTER + NS]` order).
                const act_pair_i8 = try allocator.alloc(i8, @as(usize, p_pairs) * INTER);
                defer allocator.free(act_pair_i8);
                fillI8Bounded(act_pair_i8, 0x7900_0001 + fseed + m_exact, 4);

                const act_q_sorted = try scratch.allocTensor(&.{ @intCast(p_pairs), @intCast(INTER) }, .int8);
                const act_s_sorted = try scratch.allocTensor(&.{ @intCast(KG_S2), @intCast(p_pairs) }, .float32);
                const act_unified = try scratch.allocTensor(&.{ @intCast(m_exact), @intCast(TOPK * INTER + NS_SHARED) }, .bfloat16);
                @memset(act_s_sorted.hostSlice(f32).?, 0.0078125); // 2^-7
                @memset(act_unified.hostSlice(u16).?, 0);

                const sp_sl = sorted_pair.hostSlice(u32).?;
                const aq_sl = act_q_sorted.hostSlice(i8).?;
                const au_sl = act_unified.hostSlice(u16).?;
                for (0..p_pairs) |sr| {
                    const orig_pair: usize = sp_sl[sr];
                    @memcpy(aq_sl[sr * INTER ..][0..INTER], act_pair_i8[orig_pair * INTER ..][0..INTER]);
                }
                for (0..m_exact) |r| {
                    for (0..TOPK) |k| {
                        const pair = r * TOPK + k;
                        const dst = au_sl[r * (TOPK * INTER + NS_SHARED) + k * INTER ..][0..INTER];
                        for (0..INTER) |c| {
                            dst[c] = f32ToBf16(@as(f32, @floatFromInt(act_pair_i8[pair * INTER + c])) * 0.0078125);
                        }
                    }
                }

                const y2_sorted = try scratch.allocTensor(&.{ @intCast(p_pairs), @intCast(K_OUT) }, .bfloat16);
                const shared_zero = try scratch.allocTensor(&.{ @intCast(m_exact), @intCast(K_OUT) }, .bfloat16);
                const gate_zero = try scratch.allocTensor(&.{@intCast(m_exact)}, .bfloat16);
                const out_regdir = try scratch.allocTensor(&.{ @intCast(m_exact), @intCast(K_OUT) }, .bfloat16);
                const out_unified = try scratch.allocTensor(&.{ @intCast(m_exact), @intCast(K_OUT) }, .bfloat16);
                @memset(shared_zero.hostSlice(u16).?, 0);
                @memset(gate_zero.hostSlice(u16).?, 0);

                const rt_s2 = ctx.dev.runtimeCompileCount();
                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    _ = try lm.encodeHintV2MoeRegdirectS2(ctx.dev, &ctx.pipelines, &enc, .{
                        .format = fmt,
                        .switches = lm.RegdirectSwitches.only(fmt),
                        .act_q = act_q_sorted,
                        .w_dn_q = w_dn_q,
                        .w_dn_m = w_dn_m,
                        .act_s = act_s_sorted,
                        .ws_dn = w_dn_s_one,
                        .tiles = tiles,
                        .tile_meta = tile_meta,
                        .sorted_pair = sorted_pair,
                        .scores = scores,
                        .y2_sorted = y2_sorted,
                        .max_tiles = max_t,
                    });
                    try std.testing.expectEqual(rt_s2, ctx.dev.runtimeCompileCount());
                    enc.memoryBarrierBuffers();
                    _ = try sum_topk.encodeSumTopkSharedInv(ctx.dev, &ctx.pipelines, &enc, .{
                        .y_pairs = y2_sorted,
                        .inv_pair = inv_pair,
                        .shared = shared_zero,
                        .gate = gate_zero,
                        .out = out_regdir,
                    });
                    enc.end();
                    _ = try cb.commitAndWait();
                }

                // Run `encodeMoeUnifiedDecodeS2` per row (`M = 1`) on the exact same inputs & weights.
                for (0..m_exact) |r| {
                    const act_r = try act_unified.sliceDim0(@intCast(r), 1);
                    const ind_r = try inds.sliceDim0(@intCast(r * TOPK), TOPK);
                    const sc_r = try scores.sliceDim0(@intCast(r * TOPK), TOPK);
                    const gate_r = try gate_zero.sliceDim0(@intCast(r), 1);
                    const out_r = try out_unified.sliceDim0(@intCast(r), 1);
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
                        .pack = pack,
                        .h_dim = K_OUT,
                        .inter = INTER,
                        .ns = NS_SHARED,
                        .e_dim = E_SERVED,
                        .act_in = act_r,
                        .inds = ind_r,
                        .scores = sc_r,
                        .gate = gate_r,
                        .w_q = w_dn_q,
                        .w_ms = w_dn_m,
                        .w_s = w_dn_s_one,
                        .w_sdn = w_sdn_zero,
                        .ws_sdn = ws_sdn_zero,
                        .out = out_r,
                    });
                    enc.end();
                    _ = try cb.commitAndWait();
                }

                // STRICT 0-ULP BIT-EXACT against `moe_unified` S2 across M=24, 65, 128!
                try std.testing.expectEqualSlices(u16, out_unified.hostSlice(u16).?, out_regdir.hostSlice(u16).?);
            }
        }

        // ── Part B: Full end-to-end pipeline across M in {24, 32, 64, 65, 96, 128} ──
        const ref_24_rows = try allocator.alloc(u16, 24 * K_OUT);
        defer allocator.free(ref_24_rows);
        var has_ref_24 = false;

        for (batch_sizes) |m_rows| {
            try scratch.reset();
            const p_pairs = m_rows * TOPK;
            const x_bf16 = try scratch.allocTensor(&.{ @intCast(m_rows), @intCast(K_OUT) }, .bfloat16);
            const x_rot = try scratch.allocTensor(&.{ @intCast(m_rows), @intCast(K_OUT) }, .bfloat16);
            const xq = try scratch.allocTensor(&.{ @intCast(m_rows), @intCast(K_OUT) }, .int8);
            const xs = try scratch.allocTensor(&.{ @intCast(KG_S1), @intCast(m_rows) }, .float32);
            const inds = try scratch.allocTensor(&.{@intCast(p_pairs)}, .uint32);
            const scores = try scratch.allocTensor(&.{@intCast(p_pairs)}, .bfloat16);
            const shared_zero = try scratch.allocTensor(&.{ @intCast(m_rows), @intCast(K_OUT) }, .bfloat16);
            const gate_zero = try scratch.allocTensor(&.{@intCast(m_rows)}, .bfloat16);
            const out_regdir = try scratch.allocTensor(&.{ @intCast(m_rows), @intCast(K_OUT) }, .bfloat16);
            const out_unified = try scratch.allocTensor(&.{ @intCast(m_rows), @intCast(K_OUT) }, .bfloat16);

            @memcpy(x_bf16.hostSlice(u16).?, x_all_host[0 .. @as(usize, m_rows) * K_OUT]);
            @memcpy(inds.hostSlice(u32).?, inds_all_host[0..p_pairs]);
            @memcpy(scores.hostSlice(u16).?, scores_all_host[0..p_pairs]);
            @memset(shared_zero.hostSlice(u16).?, 0);
            @memset(gate_zero.hostSlice(u16).?, 0);

            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &enc, .{
                    .x = x_bf16,
                    .q = xq,
                    .s = xs,
                    .variant = .fast,
                });
                _ = try quant.encodeHint8Rot(ctx.dev, &ctx.pipelines, &enc, .{
                    .x = x_bf16,
                    .x_rot = x_rot,
                });
                enc.end();
                _ = try cb.commitAndWait();
            }

            try runRegdirectPipeline(
                &ctx,
                &scratch,
                fmt,
                m_rows,
                xq,
                xs,
                inds,
                scores,
                w_gu_q,
                w_gu_m,
                w_gu_s,
                w_dn_q,
                w_dn_m,
                w_dn_s,
                shared_zero,
                gate_zero,
                out_regdir,
            );

            try runUnifiedVerifyChunked(
                &ctx,
                &scratch,
                pack,
                m_rows,
                x_rot,
                inds,
                scores,
                gate_zero,
                w_gu_q,
                w_gu_m,
                w_gu_s,
                w_sgu_zero,
                ws_sgu_zero,
                w_dn_q,
                w_dn_m,
                w_dn_s,
                w_sdn_zero,
                ws_sdn_zero,
                out_unified,
            );

            const rg = out_regdir.hostSlice(u16).?;
            const un = out_unified.hostSlice(u16).?;

            // 1. Strict 0-ULP row-invariance across M = 24, 32, 64 (1-pass) and 65, 96, 128 (2-pass)!
            if (!has_ref_24) {
                @memcpy(ref_24_rows, rg[0 .. 24 * K_OUT]);
                has_ref_24 = true;
            } else {
                try std.testing.expectEqualSlices(u16, ref_24_rows, rg[0 .. 24 * K_OUT]);
            }

            // 2. Finite check + tight W8A8-vs-W*A16 agreement vs `moe_unified`
            var err_sq: f64 = 0.0;
            var ref_sq: f64 = 0.0;
            for (rg, un) |gb, ub| {
                try std.testing.expect(bf16IsFinite(gb));
                try std.testing.expect(bf16IsFinite(ub));
                const gf: f64 = bf16ToF32(gb);
                const uf: f64 = bf16ToF32(ub);
                const diff = gf - uf;
                err_sq += diff * diff;
                ref_sq += uf * uf;
            }
            const rel_l2 = @sqrt(err_sq / @max(ref_sq, 1e-30));
            try std.testing.expect(rel_l2 < 0.02);

            // 3. Reversed-order 0-ULP invariance at M = 65 (crosses 2-pass route sort)
            if (m_rows == 65) {
                const fwd_copy = try allocator.dupe(u16, rg);
                defer allocator.free(fwd_copy);

                const x_rev = x_bf16.hostSlice(u16).?;
                const ind_rev = inds.hostSlice(u32).?;
                const sc_rev = scores.hostSlice(u16).?;
                for (0..m_rows) |r| {
                    const src_r = m_rows - 1 - r;
                    @memcpy(x_rev[r * K_OUT ..][0..K_OUT], x_all_host[src_r * K_OUT ..][0..K_OUT]);
                    @memcpy(ind_rev[r * TOPK ..][0..TOPK], inds_all_host[src_r * TOPK ..][0..TOPK]);
                    @memcpy(sc_rev[r * TOPK ..][0..TOPK], scores_all_host[src_r * TOPK ..][0..TOPK]);
                }
                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    _ = try quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &enc, .{
                        .x = x_bf16,
                        .q = xq,
                        .s = xs,
                        .variant = .fast,
                    });
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                try runRegdirectPipeline(
                    &ctx,
                    &scratch,
                    fmt,
                    m_rows,
                    xq,
                    xs,
                    inds,
                    scores,
                    w_gu_q,
                    w_gu_m,
                    w_gu_s,
                    w_dn_q,
                    w_dn_m,
                    w_dn_s,
                    shared_zero,
                    gate_zero,
                    out_regdir,
                );
                for (0..m_rows) |r| {
                    const orig_r = m_rows - 1 - r;
                    try std.testing.expectEqualSlices(
                        u16,
                        fwd_copy[orig_r * K_OUT ..][0..K_OUT],
                        rg[r * K_OUT ..][0..K_OUT],
                    );
                }
            }
        }
        std.debug.print("[gpu-regdirect-hintv2] PASS fmt={s}: M=24..128 0-ULP S2 unified parity, 0-ULP row/order invariance, full unified rel_l2<0.02, rt_jit==0\n", .{@tagName(fmt)});
    }
}
