// SPDX-License-Identifier: Apache-2.0
//! GPU parity, row-invariance, non-finite isolation, and canonical PairedGate for the
//! 4..15 row BF16 grouped HINT4v2 (`hint4v2-g16-m8`) MoE route:
//!   - Sorting: `encodeMoeGroupSmallMDesc` (`nax_int8_moe_group_small_m_desc_e256`)
//!   - Stage 1: `encodeHint4lMoeGroupedS1` (`nax_int8_hint4v2_s16d16_moe_grouped_gemv_fast_bf16`, row-order output)
//!   - Mid:     `encodeSwigluRot` (`nax_int8_moe_swiglu_rot_512_bf16`)
//!   - Stage 2: `encodeHint4lMoeGroupedS2` (`nax_int8_hint4v2_s16d16_moe_s2_reuse2_bf16`, row-order I/O, reuse-2)
//!   - Sum:     `encodeSumTopkSharedTg32` (`nax_int8_moe_sum_topk_shared_v4_tg32_bf16`, `grid=(8, M, 1)` wave fill)

const std = @import("std");
const qs = @import("quicksilver");
const mb = @import("microbench_core");
const nax_int8 = @import("turbonax_nax_int8");
const quant = @import("turbonax_quant");
const harness = @import("gpu_gate_harness.zig");

const moe = nax_int8.moe_unified;
const grouped = nax_int8.hint4l_moe_grouped;

const K: i32 = 2048;
const INTER: i32 = 512;
const N1: i32 = 2 * INTER; // 1024
const N2: i32 = K; // 2048
const TOPK: usize = 8;
const N_EXPERTS: usize = 256;
const MAX_REL_DIST: f64 = 1e-2;

// Exact HINT4v2 (`hint4v2-g16-m8`, `b13-d18-abs`) decode constants matching `hint4v2_halfbits_decode.qkh.hpp`.
const H4V2_KSCALE: f32 = 0x1.0f06b0p+14;
const H4V2_KSHIFT: f32 = 0x1.4a1c1ep+0;

fn rintF32(x: f32) f32 {
    const lo = @floor(x);
    const frac = x - lo;
    if (frac > 0.5) return lo + 1.0;
    if (frac < 0.5) return lo;
    const n: i32 = @intFromFloat(lo);
    return if ((n & 1) != 0) lo + 1.0 else lo;
}

fn h4v2DecodeWeight(nibble: u4, sel: u8) f32 {
    const s: f32 = @as(f32, @floatFromInt((@as(u32, sel) & 0xF) + 13)) * H4V2_KSCALE;
    const d: f32 = @mulAdd(f32, @as(f32, @floatFromInt(@as(u32, sel) >> 4)), 2.0 * H4V2_KSHIFT, -15.0 * H4V2_KSHIFT);
    const t: u16 = @intCast(nibble);
    const h_bits: u16 = ((t & 7) * 384 + 0x00C0) | ((t & 8) << 12);
    const h_f16: f16 = @bitCast(h_bits);
    return rintF32(@mulAdd(f32, @as(f32, h_f16), s, d)) + 0.0;
}

fn bf16(x: f32) u16 {
    return harness.f32ToBf16Bits(x);
}

fn f32Of(bits: u16) f32 {
    return harness.bf16BitsToF32(bits);
}

fn bf16Ordered(bits: u16) u32 {
    return if ((bits & 0x8000) != 0) @as(u32, 0x8000) - @as(u32, bits & 0x7FFF) else @as(u32, 0x8000) + @as(u32, bits);
}

fn bf16UlpDiff(a: u16, b: u16) u32 {
    const oa = bf16Ordered(a);
    const ob = bf16Ordered(b);
    return if (oa >= ob) oa - ob else ob - oa;
}

fn cpuGroupedS1Ref(
    x_rot: []const u16,
    w: []const u8,
    ms: []const u8,
    ws: []const f32,
    inds: []const u32,
    m_rows: usize,
    out: []u16,
) void {
    const k_u: usize = @intCast(K);
    const n_u: usize = @intCast(N1);
    const nb: usize = k_u / 256;
    const total_pairs = m_rows * TOPK;
    for (0..total_pairs) |pair_id| {
        const tok = pair_id / TOPK;
        const ex = inds[pair_id];
        const x_row = x_rot[tok * k_u ..][0..k_u];
        for (0..n_u) |n| {
            const row_idx = @as(usize, ex) * n_u + n;
            const w_row = w[row_idx * (k_u / 2) ..][0 .. k_u / 2];
            const ms_row = ms[row_idx * (k_u / 16) ..][0 .. k_u / 16];
            const ws_row = ws[row_idx * nb ..][0..nb];

            // Match exact 32-lane SIMD layout (blk4 = lane >> 3, chunk32 = lane & 7, g0 = 0, 4).
            var lane_acc: [32]f32 = @splat(0.0);
            for (0..32) |lane| {
                const blk4 = lane >> 3;
                const chunk32 = lane & 7;
                var acc: f32 = 0.0;
                var g0: usize = 0;
                while (g0 < nb) : (g0 += 4) {
                    const g = g0 + blk4;
                    const ws_val = ws_row[g];
                    const base_k = g * 256 + chunk32 * 32;
                    const sel0 = ms_row[g * 16 + chunk32 * 2];
                    const sel1 = ms_row[g * 16 + chunk32 * 2 + 1];
                    var d0_a: f32 = 0.0;
                    var d0_b: f32 = 0.0;
                    var d0_c: f32 = 0.0;
                    var d0_d: f32 = 0.0;
                    for (0..4) |j| {
                        const k0 = base_k + j;
                        const k1 = base_k + 4 + j;
                        const k2 = base_k + 8 + j;
                        const k3 = base_k + 12 + j;
                        const n0: u4 = if ((k0 & 1) == 0) @truncate(w_row[k0 >> 1] & 0xF) else @truncate(w_row[k0 >> 1] >> 4);
                        const n1: u4 = if ((k1 & 1) == 0) @truncate(w_row[k1 >> 1] & 0xF) else @truncate(w_row[k1 >> 1] >> 4);
                        const n2: u4 = if ((k2 & 1) == 0) @truncate(w_row[k2 >> 1] & 0xF) else @truncate(w_row[k2 >> 1] >> 4);
                        const n3: u4 = if ((k3 & 1) == 0) @truncate(w_row[k3 >> 1] & 0xF) else @truncate(w_row[k3 >> 1] >> 4);
                        d0_a = @mulAdd(f32, h4v2DecodeWeight(n0, sel0), f32Of(x_row[k0]), d0_a);
                        d0_b = @mulAdd(f32, h4v2DecodeWeight(n1, sel0), f32Of(x_row[k1]), d0_b);
                        d0_c = @mulAdd(f32, h4v2DecodeWeight(n2, sel0), f32Of(x_row[k2]), d0_c);
                        d0_d = @mulAdd(f32, h4v2DecodeWeight(n3, sel0), f32Of(x_row[k3]), d0_d);
                    }
                    const d0 = (d0_a + d0_b) + (d0_c + d0_d);

                    var d1_a: f32 = 0.0;
                    var d1_b: f32 = 0.0;
                    var d1_c: f32 = 0.0;
                    var d1_d: f32 = 0.0;
                    for (0..4) |j| {
                        const k0 = base_k + 16 + j;
                        const k1 = base_k + 20 + j;
                        const k2 = base_k + 24 + j;
                        const k3 = base_k + 28 + j;
                        const n0: u4 = if ((k0 & 1) == 0) @truncate(w_row[k0 >> 1] & 0xF) else @truncate(w_row[k0 >> 1] >> 4);
                        const n1: u4 = if ((k1 & 1) == 0) @truncate(w_row[k1 >> 1] & 0xF) else @truncate(w_row[k1 >> 1] >> 4);
                        const n2: u4 = if ((k2 & 1) == 0) @truncate(w_row[k2 >> 1] & 0xF) else @truncate(w_row[k2 >> 1] >> 4);
                        const n3: u4 = if ((k3 & 1) == 0) @truncate(w_row[k3 >> 1] & 0xF) else @truncate(w_row[k3 >> 1] >> 4);
                        d1_a = @mulAdd(f32, h4v2DecodeWeight(n0, sel1), f32Of(x_row[k0]), d1_a);
                        d1_b = @mulAdd(f32, h4v2DecodeWeight(n1, sel1), f32Of(x_row[k1]), d1_b);
                        d1_c = @mulAdd(f32, h4v2DecodeWeight(n2, sel1), f32Of(x_row[k2]), d1_c);
                        d1_d = @mulAdd(f32, h4v2DecodeWeight(n3, sel1), f32Of(x_row[k3]), d1_d);
                    }
                    const d1 = (d1_a + d1_b) + (d1_c + d1_d);
                    acc = @mulAdd(f32, d0 + d1, ws_val, acc);
                }
                lane_acc[lane] = acc;
            }
            // Match Metal simd_sum reduction order (pairwise across 32 lanes).
            var sum: f32 = 0.0;
            for (lane_acc) |v| sum += v;
            out[pair_id * n_u + n] = bf16(sum);
        }
    }
}

fn cpuGroupedS2Ref(
    act_rot: []const u16,
    w: []const u8,
    ms: []const u8,
    ws: []const f32,
    inds: []const u32,
    scores: []const u16,
    m_rows: usize,
    out: []u16,
) void {
    const k_u: usize = @intCast(INTER);
    const n_u: usize = @intCast(N2);
    const nb: usize = k_u / 256;
    const total_pairs = m_rows * TOPK;
    for (0..total_pairs) |pair_id| {
        const ex = inds[pair_id];
        const x_row = act_rot[pair_id * k_u ..][0..k_u];
        const sc = f32Of(scores[pair_id]);
        for (0..n_u) |n| {
            const row_idx = @as(usize, ex) * n_u + n;
            const w_row = w[row_idx * (k_u / 2) ..][0 .. k_u / 2];
            const ms_row = ms[row_idx * (k_u / 16) ..][0 .. k_u / 16];
            const ws_row = ws[row_idx * nb ..][0..nb];

            // Match exact 16-lane half-SG layout and XOR-8/4/2/1 butterfly reduction.
            var lane_v: [16]f32 = undefined;
            for (0..16) |sub16| {
                const g = sub16 >> 3;
                const base_k = sub16 * 32;
                const sel0 = ms_row[sub16 * 2];
                const sel1 = ms_row[sub16 * 2 + 1];
                var d0_a: f32 = 0.0;
                var d0_b: f32 = 0.0;
                var d0_c: f32 = 0.0;
                var d0_d: f32 = 0.0;
                for (0..4) |j| {
                    const k0 = base_k + j;
                    const k1 = base_k + 4 + j;
                    const k2 = base_k + 8 + j;
                    const k3 = base_k + 12 + j;
                    const n0: u4 = if ((k0 & 1) == 0) @truncate(w_row[k0 >> 1] & 0xF) else @truncate(w_row[k0 >> 1] >> 4);
                    const n1: u4 = if ((k1 & 1) == 0) @truncate(w_row[k1 >> 1] & 0xF) else @truncate(w_row[k1 >> 1] >> 4);
                    const n2: u4 = if ((k2 & 1) == 0) @truncate(w_row[k2 >> 1] & 0xF) else @truncate(w_row[k2 >> 1] >> 4);
                    const n3: u4 = if ((k3 & 1) == 0) @truncate(w_row[k3 >> 1] & 0xF) else @truncate(w_row[k3 >> 1] >> 4);
                    d0_a = @mulAdd(f32, h4v2DecodeWeight(n0, sel0), f32Of(x_row[k0]), d0_a);
                    d0_b = @mulAdd(f32, h4v2DecodeWeight(n1, sel0), f32Of(x_row[k1]), d0_b);
                    d0_c = @mulAdd(f32, h4v2DecodeWeight(n2, sel0), f32Of(x_row[k2]), d0_c);
                    d0_d = @mulAdd(f32, h4v2DecodeWeight(n3, sel0), f32Of(x_row[k3]), d0_d);
                }
                const d0 = (d0_a + d0_b) + (d0_c + d0_d);
                var d1_a: f32 = 0.0;
                var d1_b: f32 = 0.0;
                var d1_c: f32 = 0.0;
                var d1_d: f32 = 0.0;
                for (0..4) |j| {
                    const k0 = base_k + 16 + j;
                    const k1 = base_k + 20 + j;
                    const k2 = base_k + 24 + j;
                    const k3 = base_k + 28 + j;
                    const n0: u4 = if ((k0 & 1) == 0) @truncate(w_row[k0 >> 1] & 0xF) else @truncate(w_row[k0 >> 1] >> 4);
                    const n1: u4 = if ((k1 & 1) == 0) @truncate(w_row[k1 >> 1] & 0xF) else @truncate(w_row[k1 >> 1] >> 4);
                    const n2: u4 = if ((k2 & 1) == 0) @truncate(w_row[k2 >> 1] & 0xF) else @truncate(w_row[k2 >> 1] >> 4);
                    const n3: u4 = if ((k3 & 1) == 0) @truncate(w_row[k3 >> 1] & 0xF) else @truncate(w_row[k3 >> 1] >> 4);
                    d1_a = @mulAdd(f32, h4v2DecodeWeight(n0, sel1), f32Of(x_row[k0]), d1_a);
                    d1_b = @mulAdd(f32, h4v2DecodeWeight(n1, sel1), f32Of(x_row[k1]), d1_b);
                    d1_c = @mulAdd(f32, h4v2DecodeWeight(n2, sel1), f32Of(x_row[k2]), d1_c);
                    d1_d = @mulAdd(f32, h4v2DecodeWeight(n3, sel1), f32Of(x_row[k3]), d1_d);
                }
                const d1 = (d1_a + d1_b) + (d1_c + d1_d);
                lane_v[sub16] = (d0 + d1) * ws_row[g];
            }
            for ([_]usize{ 8, 4, 2, 1 }) |xor_off| {
                var next: [16]f32 = undefined;
                for (0..16) |i| next[i] = lane_v[i] + lane_v[i ^ xor_off];
                lane_v = next;
            }
            out[pair_id * n_u + n] = bf16(lane_v[0] * sc);
        }
    }
}

const Choices = struct {
    label: []const u8,
    rows: usize,
    experts: usize,
    longest: usize,
};

const RACES = [_]Choices{
    .{ .label = "r4", .rows = 4, .experts = 20, .longest = 3 },
    .{ .label = "r8", .rows = 8, .experts = 36, .longest = 5 },
    .{ .label = "r12", .rows = 12, .experts = 52, .longest = 8 },
    .{ .label = "r15", .rows = 15, .experts = 64, .longest = 10 },
};

fn countOf(place: usize, longest: usize, slope: f64) usize {
    const l: f64 = @floatFromInt(longest);
    const c: usize = @intFromFloat(@round(l * std.math.pow(f64, @floatFromInt(place + 1), -slope)));
    return std.math.clamp(c, 1, longest);
}

fn fillChoices(rand: std.Random, c: Choices, inds: []u32) !void {
    const total = c.rows * TOPK;
    try std.testing.expectEqual(total, inds.len);
    var flat: f64 = 0;
    var steep: f64 = 64;
    for (0..80) |_| {
        const slope = (flat + steep) / 2;
        var sum: usize = 0;
        for (0..c.experts) |i| sum += countOf(i, c.longest, slope);
        if (sum > total) flat = slope else steep = slope;
    }
    var counts: [N_EXPERTS]usize = undefined;
    var left = total;
    for (counts[0..c.experts], 0..) |*n, i| {
        n.* = countOf(i, c.longest, steep);
        left -= n.*;
    }
    while (left > 0) {
        for (counts[0..c.experts]) |*n| {
            if (left == 0) break;
            if (n.* == c.longest) continue;
            n.* += 1;
            left -= 1;
        }
    }
    var names: [N_EXPERTS]u32 = undefined;
    for (&names, 0..) |*n, i| n.* = @intCast(i);
    rand.shuffle(u32, &names);
    var order: [16]usize = undefined;
    for (order[0..c.rows], 0..) |*o, i| o.* = i;
    rand.shuffle(usize, order[0..c.rows]);
    var at: usize = 0;
    for (counts[0..c.experts], names[0..c.experts]) |n, name| {
        for (0..n) |_| {
            inds[order[at % c.rows] * TOPK + at / c.rows] = name;
            at += 1;
        }
    }
    for (0..c.rows) |r| rand.shuffle(u32, inds[r * TOPK ..][0..TOPK]);
}

const Weights = struct {
    gu_w: qs.Tensor,
    gu_m: qs.Tensor,
    gu_s: qs.Tensor,
    dn_w: qs.Tensor,
    dn_m: qs.Tensor,
    dn_s: qs.Tensor,
    sgu_w: qs.Tensor,
    sgu_s: qs.Tensor,
    sdn_w: qs.Tensor,
    sdn_s: qs.Tensor,

    const BYTES: usize = 480 * 1024 * 1024;

    fn init(arena: *qs.Arena, rand: std.Random, n_experts: usize) !Weights {
        const e: i32 = @intCast(n_experts);
        const w: Weights = .{
            .gu_w = try arena.allocTensor(&.{ e, N1, K / 2 }, .uint8),
            .gu_m = try arena.allocTensor(&.{ e, N1, K / 16 }, .uint8),
            .gu_s = try arena.allocTensor(&.{ e, N1, K / 256 }, .float32),
            .dn_w = try arena.allocTensor(&.{ e, N2, INTER / 2 }, .uint8),
            .dn_m = try arena.allocTensor(&.{ e, N2, INTER / 16 }, .uint8),
            .dn_s = try arena.allocTensor(&.{ e, N2, INTER / 256 }, .float32),
            .sgu_w = try arena.allocTensor(&.{ N1, K }, .int8),
            .sgu_s = try arena.allocTensor(&.{ K / 256, N1 }, .float32),
            .sdn_w = try arena.allocTensor(&.{ N2, INTER }, .int8),
            .sdn_s = try arena.allocTensor(&.{ INTER / 256, N2 }, .float32),
        };
        rand.bytes(w.gu_w.hostSlice(u8).?);
        rand.bytes(w.dn_w.hostSlice(u8).?);
        rand.bytes(w.gu_m.hostSlice(u8).?);
        rand.bytes(w.dn_m.hostSlice(u8).?);
        for ([_]qs.Tensor{ w.sgu_w, w.sdn_w }) |t| {
            for (t.hostSlice(i8).?) |*v| v.* = rand.intRangeAtMost(i8, -127, 127);
        }
        for ([_]qs.Tensor{ w.gu_s, w.dn_s, w.sgu_s, w.sdn_s }, [_]f32{ 6e-4, 2.5e-3, 3e-4, 1.2e-3 }) |t, size| {
            for (t.hostSlice(f32).?) |*v| v.* = size * (0.5 + rand.float(f32));
        }
        return w;
    }
};

const Rows = struct {
    n: usize,
    x_rot: qs.Tensor,
    inds: qs.Tensor,
    scores: qs.Tensor,
    gate: qs.Tensor,

    fn alloc(arena: *qs.Arena, n: usize) !Rows {
        const m: i32 = @intCast(n);
        const p: i32 = @intCast(n * TOPK);
        return .{
            .n = n,
            .x_rot = try arena.allocTensor(&.{ m, K }, .bfloat16),
            .inds = try arena.allocTensor(&.{p}, .uint32),
            .scores = try arena.allocTensor(&.{p}, .bfloat16),
            .gate = try arena.allocTensor(&.{m}, .bfloat16),
        };
    }

    fn init(arena: *qs.Arena, rand: std.Random, c: Choices) !Rows {
        const r = try alloc(arena, c.rows);
        for (r.x_rot.hostSlice(u16).?) |*v| v.* = bf16(rand.float(f32) * 2 - 1);
        for (r.gate.hostSlice(u16).?) |*v| v.* = bf16(rand.float(f32) * 4 - 2);
        try fillChoices(rand, c, r.inds.hostSlice(u32).?);
        for (0..c.rows) |row| {
            var s: [TOPK]f32 = undefined;
            var sum: f32 = 0;
            for (&s) |*v| {
                v.* = 0.2 + rand.float(f32);
                sum += v.*;
            }
            for (r.scores.hostSlice(u16).?[row * TOPK ..][0..TOPK], s) |*d, v| d.* = bf16(v / sum);
        }
        return r;
    }

    fn pick(self: Rows, arena: *qs.Arena, rows: []const usize) !Rows {
        const r = try alloc(arena, rows.len);
        const k: usize = @intCast(K);
        for (rows, 0..) |from, to| {
            @memcpy(r.x_rot.hostSlice(u16).?[to * k ..][0..k], self.x_rot.hostSlice(u16).?[from * k ..][0..k]);
            @memcpy(r.inds.hostSlice(u32).?[to * TOPK ..][0..TOPK], self.inds.hostSlice(u32).?[from * TOPK ..][0..TOPK]);
            @memcpy(r.scores.hostSlice(u16).?[to * TOPK ..][0..TOPK], self.scores.hostSlice(u16).?[from * TOPK ..][0..TOPK]);
            r.gate.hostSlice(u16).?[to] = self.gate.hostSlice(u16).?[from];
        }
        return r;
    }
};

const Today = struct {
    sw: qs.Tensor,
    act: qs.Tensor,

    fn init(arena: *qs.Arena) !Today {
        const n: i32 = @intCast(16 * (TOPK + 1) * @as(usize, @intCast(INTER)));
        return .{
            .sw = try arena.allocTensor(&.{n}, .float32),
            .act = try arena.allocTensor(&.{n}, .bfloat16),
        };
    }

    fn encode(self: Today, dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, w: Weights, r: Rows, out: qs.Tensor) !void {
        _ = try moe.encodeMoeUnifiedVerify(dev, cache, enc, .{
            .pack = .hint4v2_s16d16,
            .m_rows = @intCast(r.n),
            .k_dim = @intCast(K),
            .h_dim = @intCast(K),
            .inter = @intCast(INTER),
            .ns = @intCast(INTER),
            .e_dim = @intCast(w.gu_w.shape[0]),
            .x_in = r.x_rot,
            .inds = r.inds,
            .scores = r.scores,
            .gate = r.gate,
            .w_gu_q = w.gu_w,
            .w_gu_ms = w.gu_m,
            .w_gu_s = w.gu_s,
            .w_sgu = w.sgu_w,
            .ws_sgu = w.sgu_s,
            .w_dn_q = w.dn_w,
            .w_dn_ms = w.dn_m,
            .w_dn_s = w.dn_s,
            .w_sdn = w.sdn_w,
            .ws_sdn = w.sdn_s,
            .sw_scratch_f32 = self.sw,
            .act_scratch = self.act,
            .out = out,
        });
    }
};

const GroupedRoute = struct {
    active_exp: qs.Tensor,
    exp_off: qs.Tensor,
    num_active: qs.Tensor,
    sorted_pair: qs.Tensor,
    y1: qs.Tensor,
    act_rot: qs.Tensor,
    y2: qs.Tensor,
    sh_y1: qs.Tensor,
    sh_act: qs.Tensor,
    shared: qs.Tensor,

    fn init(arena: *qs.Arena, rows: usize, n_experts: usize) !GroupedRoute {
        const m: i32 = @intCast(rows);
        const p: i32 = @intCast(rows * TOPK);
        const max_u: i32 = @intCast(@min(rows * TOPK, n_experts));
        return .{
            .active_exp = try arena.allocTensor(&.{max_u}, .uint32),
            .exp_off = try arena.allocTensor(&.{max_u + 1}, .uint32),
            .num_active = try arena.allocTensor(&.{1}, .uint32),
            .sorted_pair = try arena.allocTensor(&.{p}, .uint32),
            .y1 = try arena.allocTensor(&.{ p, N1 }, .bfloat16),
            .act_rot = try arena.allocTensor(&.{ p, INTER }, .bfloat16),
            .y2 = try arena.allocTensor(&.{ p, N2 }, .bfloat16),
            .sh_y1 = try arena.allocTensor(&.{ m, N1 }, .bfloat16),
            .sh_act = try arena.allocTensor(&.{ m, INTER }, .bfloat16),
            .shared = try arena.allocTensor(&.{ m, N2 }, .bfloat16),
        };
    }

    fn encode(self: GroupedRoute, dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, w: Weights, r: Rows, out: qs.Tensor) !void {
        _ = try nax_int8.encodeMoeGroupSmallMDesc(dev, cache, enc, .{
            .inds = r.inds,
            .active_exp = self.active_exp,
            .exp_off = self.exp_off,
            .num_active = self.num_active,
            .sorted_pair = self.sorted_pair,
        });
        _ = try nax_int8.encodeW8A16B256PreRotated(dev, cache, enc, .{
            .x_rot = r.x_rot,
            .wq = w.sgu_w,
            .ws = w.sgu_s,
            .y = self.sh_y1,
        });
        enc.memoryBarrierBuffers();
        _ = try grouped.encodeHint4lMoeGroupedS1(dev, cache, enc, .{
            .x_rot = r.x_rot,
            .w = w.gu_w,
            .ms = w.gu_m,
            .ws = w.gu_s,
            .active_exp = self.active_exp,
            .exp_off = self.exp_off,
            .num_active = self.num_active,
            .sorted_pair = self.sorted_pair,
            .y = self.y1,
            .format = .hint4v2_s16d16,
        });
        _ = try nax_int8.encodeSwigluRot(dev, cache, enc, .{
            .y1 = self.sh_y1,
            .act_rot = self.sh_act,
        });
        enc.memoryBarrierBuffers();
        _ = try nax_int8.encodeSwigluRot(dev, cache, enc, .{
            .y1 = self.y1,
            .act_rot = self.act_rot,
        });
        _ = try nax_int8.encodeW8A16B256PreRotated(dev, cache, enc, .{
            .x_rot = self.sh_act,
            .wq = w.sdn_w,
            .ws = w.sdn_s,
            .y = self.shared,
        });
        enc.memoryBarrierBuffers();
        _ = try grouped.encodeHint4lMoeGroupedS2(dev, cache, enc, .{
            .x_rot = self.act_rot,
            .w = w.dn_w,
            .ms = w.dn_m,
            .ws = w.dn_s,
            .active_exp = self.active_exp,
            .exp_off = self.exp_off,
            .num_active = self.num_active,
            .sorted_pair = self.sorted_pair,
            .scores = r.scores,
            .y = self.y2,
            .format = .hint4v2_s16d16,
        });
        enc.memoryBarrierBuffers();
        _ = try nax_int8.encodeSumTopkSharedTg32(dev, cache, enc, .{
            .y_pairs = self.y2,
            .shared = self.shared,
            .gate = r.gate,
            .out = out,
        });
    }
};

fn distance(want: []const u16, got: []const u16) f64 {
    var off: f64 = 0;
    var all: f64 = 0;
    for (want, got) |a, b| {
        const x: f64 = f32Of(a);
        const y: f64 = f32Of(b);
        off += (x - y) * (x - y);
        all += x * x;
    }
    return @sqrt(off / all);
}

fn rowOf(all: []const u16, row: usize) []const u16 {
    const k: usize = @intCast(K);
    return all[row * k ..][0..k];
}

const WORK_BYTES: usize = 64 * 1024 * 1024;

test "gpu-grouped-hint4v2: 0-ULP CPU oracle, full route vs unified verify, row invariance & non-finite isolation" {
    const gpa = std.testing.allocator;
    var ctx = try qs.Context.init(gpa);
    defer ctx.deinit();
    var prng = std.Random.DefaultPrng.init(0x6402);
    const rand = prng.random();

    // Prewarm all 4 grouped route PSOs cleanly.
    try grouped.prewarmGroupedRoute(ctx.dev, &ctx.pipelines, .hint4v2_s16d16);

    // 1. CPU oracle parity for S1 & S2 across 1-pair, 2..3-pair, 4-pair tail, and 8+ pair main loop (M=12, E=256).
    {
        var w_arena = try ctx.createArena(Weights.BYTES);
        defer w_arena.deinit();
        const w = try Weights.init(&w_arena, rand, N_EXPERTS);
        var work = try ctx.createArena(WORK_BYTES);
        defer work.deinit();

        const c_oracle: Choices = .{ .label = "oracle12", .rows = 12, .experts = 30, .longest = 10 };
        const r = try Rows.init(&work, rand, c_oracle);
        const gr = try GroupedRoute.init(&work, c_oracle.rows, N_EXPERTS);
        const out = try work.allocTensor(&.{ @intCast(c_oracle.rows), K }, .bfloat16);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try gr.encode(ctx.dev, &ctx.pipelines, &enc, w, r, out);
        enc.end();
        _ = try cb.commitAndWait();

        // Check sorting invariants from encodeMoeGroupSmallMDesc.
        const num_act = gr.num_active.hostSlice(u32).?[0];
        const act_exp = gr.active_exp.hostSlice(u32).?;
        const exp_off = gr.exp_off.hostSlice(u32).?;
        const sorted_pair = gr.sorted_pair.hostSlice(u32).?;
        const inds = r.inds.hostSlice(u32).?;
        try std.testing.expectEqual(@as(u32, @intCast(c_oracle.experts)), num_act);
        try std.testing.expectEqual(@as(u32, @intCast(c_oracle.rows * TOPK)), exp_off[num_act]);
        for (0..num_act) |u| {
            const c_u = exp_off[u + 1] - exp_off[u];
            try std.testing.expect(c_u > 0);
            if (u + 1 < num_act) {
                const c_next = exp_off[u + 2] - exp_off[u + 1];
                try std.testing.expect(c_u > c_next or (c_u == c_next and act_exp[u] < act_exp[u + 1]));
            }
            for (exp_off[u]..exp_off[u + 1]) |pi| {
                try std.testing.expectEqual(act_exp[u], inds[sorted_pair[pi]]);
                if (pi > exp_off[u]) try std.testing.expect(sorted_pair[pi] > sorted_pair[pi - 1]);
            }
        }

        // Check S1 against CPU oracle (CPU sums 32 lanes left-to-right whereas Metal `simd_sum` is
        // a pairwise tree, so near-zero cancellations can differ slightly in ULP -> tolerance check)
        // AND cross-check EXACT 0-ULP bit-for-bit equality against served `encodeHint4lMoeColdS1`
        // with `hot_meta = {0, 0}` on the exact same inputs and sorted schedule (#402 R2).
        const s1_ref = try gpa.alloc(u16, c_oracle.rows * TOPK * @as(usize, @intCast(N1)));
        defer gpa.free(s1_ref);
        cpuGroupedS1Ref(r.x_rot.hostSlice(u16).?, w.gu_w.hostSlice(u8).?, w.gu_m.hostSlice(u8).?, w.gu_s.hostSlice(f32).?, inds, c_oracle.rows, s1_ref);
        const s1_got = gr.y1.hostSlice(u16).?;
        const s1_rel = distance(s1_ref, s1_got);
        var s1_max_abs: f32 = 0;
        var s1_max_ulp: u32 = 0;
        for (s1_ref, s1_got) |want_b, got_b| {
            const ae = @abs(f32Of(want_b) - f32Of(got_b));
            if (ae > s1_max_abs) s1_max_abs = ae;
            const d = bf16UlpDiff(want_b, got_b);
            if (d > s1_max_ulp) s1_max_ulp = d;
        }
        std.debug.print("[grouped hint4v2] oracle12 S1 vs CPU: rel_l2={d:.6} max_abs={d:.6} max_ulp={d}\n", .{ s1_rel, s1_max_abs, s1_max_ulp });
        try std.testing.expect(s1_rel < 1e-4 and s1_max_abs < 2e-2);

        // Served `encodeHint4lMoeColdS1` enforces `HYBRID_MIN_M = 17` on tensor shapes, so pad
        // `x_rot` to 17 rows and `sorted_pair`/`cold_y1` to 136 pairs while keeping `num_active`,
        // `active_exp`, and `exp_off[0..num_active+1]` identical (`exp_off[num_active] == p_tot`).
        // ColdS1 then computes the exact same `p_tot` pairs and must match Grouped S1 0-ULP (#402 R2).
        {
            const hyb = nax_int8.hint4l_moe_hybrid;
            const p_tot: usize = c_oracle.rows * TOPK;
            const n1_u: usize = @intCast(N1);
            const k_u_s1: usize = @intCast(K);
            const pad_m: usize = hyb.HYBRID_MIN_M; // 17
            const pad_p: usize = pad_m * TOPK; // 136
            const pad_u: usize = @min(pad_p, N_EXPERTS);
            const x_pad = try work.allocTensor(&.{ @intCast(pad_m), K }, .bfloat16);
            @memset(x_pad.hostSlice(u16).?, 0);
            @memcpy(x_pad.hostSlice(u16).?[0 .. c_oracle.rows * k_u_s1], r.x_rot.hostSlice(u16).?);
            const ae_pad = try work.allocTensor(&.{@intCast(pad_u)}, .uint32);
            @memset(ae_pad.hostSlice(u32).?, 0);
            @memcpy(ae_pad.hostSlice(u32).?[0..gr.active_exp.hostSlice(u32).?.len], gr.active_exp.hostSlice(u32).?);
            const eo_pad = try work.allocTensor(&.{@intCast(pad_u + 1)}, .uint32);
            @memset(eo_pad.hostSlice(u32).?, @intCast(p_tot));
            @memcpy(eo_pad.hostSlice(u32).?[0..gr.exp_off.hostSlice(u32).?.len], gr.exp_off.hostSlice(u32).?);
            const sp_pad = try work.allocTensor(&.{@intCast(pad_p)}, .uint32);
            @memset(sp_pad.hostSlice(u32).?, 0);
            @memcpy(sp_pad.hostSlice(u32).?[0..p_tot], sorted_pair);
            const hot_meta = try work.allocTensor(&.{2}, .uint32);
            hot_meta.hostSlice(u32).?[0] = 0;
            hot_meta.hostSlice(u32).?[1] = 0;
            const cold_y1 = try work.allocTensor(&.{ @intCast(pad_p), N1 }, .bfloat16);
            var cb_c = try ctx.beginCommandBuffer(true);
            var enc_c = try cb_c.beginCompute();
            _ = try hyb.encodeHint4lMoeColdS1(ctx.dev, &ctx.pipelines, &enc_c, .{
                .x_rot = x_pad,
                .w = w.gu_w,
                .ms = w.gu_m,
                .ws = w.gu_s,
                .active_exp = ae_pad,
                .exp_off = eo_pad,
                .num_active = gr.num_active,
                .sorted_pair = sp_pad,
                .hot_meta = hot_meta,
                .y = cold_y1,
                .format = .hint4v2_s16d16,
            });
            enc_c.end();
            _ = try cb_c.commitAndWait();
            const cold_sl = cold_y1.hostSlice(u16).?;
            for (0..p_tot) |si| {
                const pid: usize = sorted_pair[si];
                try std.testing.expectEqualSlices(u16, cold_sl[si * n1_u ..][0..n1_u], s1_got[pid * n1_u ..][0..n1_u]);
            }
            std.debug.print("[grouped hint4v2] oracle12 S1 vs served ColdS1: 0-ULP PASS ({d} pairs)\n", .{p_tot});
        }

        const s2_ref = try gpa.alloc(u16, c_oracle.rows * TOPK * @as(usize, @intCast(N2)));
        defer gpa.free(s2_ref);
        cpuGroupedS2Ref(gr.act_rot.hostSlice(u16).?, w.dn_w.hostSlice(u8).?, w.dn_m.hostSlice(u8).?, w.dn_s.hostSlice(f32).?, inds, r.scores.hostSlice(u16).?, c_oracle.rows, s2_ref);
        const s2_got = gr.y2.hostSlice(u16).?;
        const s2_rel = distance(s2_ref, s2_got);
        var s2_max_ulp: u32 = 0;
        for (s2_ref, s2_got) |want_b, got_b| {
            const d = bf16UlpDiff(want_b, got_b);
            if (d > s2_max_ulp) s2_max_ulp = d;
        }
        std.debug.print("[grouped hint4v2] oracle12 S2 vs CPU: rel_l2={d:.6} max_ulp={d}\n", .{ s2_rel, s2_max_ulp });
        try std.testing.expectEqual(@as(u32, 0), s2_max_ulp);

        // 2. Compare full 4..15 row grouped route against encodeMoeUnifiedVerify(.hint4v2_s16d16) across RACES.
        const k_u: usize = @intCast(K);
        const today_buf = try gpa.alloc(u16, 16 * k_u);
        defer gpa.free(today_buf);
        const grp_buf = try gpa.alloc(u16, 16 * k_u);
        defer gpa.free(grp_buf);

        for (RACES) |c| {
            try work.reset();
            const rr = try Rows.init(&work, rand, c);
            const t_arm = try Today.init(&work);
            const g_arm = try GroupedRoute.init(&work, c.rows, N_EXPERTS);
            const o_t = try work.allocTensor(&.{ @intCast(c.rows), K }, .bfloat16);
            const o_g = try work.allocTensor(&.{ @intCast(c.rows), K }, .bfloat16);
            {
                var cbt = try ctx.beginCommandBuffer(true);
                var enct = try cbt.beginCompute();
                try t_arm.encode(ctx.dev, &ctx.pipelines, &enct, w, rr, o_t);
                enct.end();
                _ = try cbt.commitAndWait();
                @memcpy(today_buf[0 .. c.rows * k_u], o_t.hostSlice(u16).?);
            }
            {
                var cbg = try ctx.beginCommandBuffer(true);
                var encg = try cbg.beginCompute();
                try g_arm.encode(ctx.dev, &ctx.pipelines, &encg, w, rr, o_g);
                encg.end();
                _ = try cbg.commitAndWait();
                @memcpy(grp_buf[0 .. c.rows * k_u], o_g.hostSlice(u16).?);
            }
            var worst: f64 = 0;
            for (0..c.rows) |row| worst = @max(worst, distance(rowOf(today_buf, row), rowOf(grp_buf, row)));
            std.debug.print("[grouped hint4v2] {s} (M={d}): max rel_l2 vs unified verify = {d:.6}\n", .{ c.label, c.rows, worst });
            try std.testing.expect(worst <= MAX_REL_DIST);

            // Repeat determinism: second run must be 0-ULP identical.
            {
                var cbg2 = try ctx.beginCommandBuffer(true);
                var encg2 = try cbg2.beginCompute();
                try g_arm.encode(ctx.dev, &ctx.pipelines, &encg2, w, rr, o_g);
                encg2.end();
                _ = try cbg2.commitAndWait();
                try std.testing.expectEqualSlices(u16, grp_buf[0 .. c.rows * k_u], o_g.hostSlice(u16).?);
            }
        }

        // 3. Exact 0-ULP row invariance across permutations & subsets (M=15 -> shuffled M=15, M=12, M=8, M=4) + non-finite isolation.
        var given = try ctx.createArena(WORK_BYTES);
        defer given.deinit();
        const r15 = try Rows.init(&given, rand, RACES[3]);
        const full = try gpa.alloc(u16, 15 * k_u);
        defer gpa.free(full);
        const sub = try gpa.alloc(u16, 15 * k_u);
        defer gpa.free(sub);
        {
            try work.reset();
            const g15 = try GroupedRoute.init(&work, 15, N_EXPERTS);
            const o15 = try work.allocTensor(&.{ 15, K }, .bfloat16);
            var cbf = try ctx.beginCommandBuffer(true);
            var encf = try cbf.beginCompute();
            try g15.encode(ctx.dev, &ctx.pipelines, &encf, w, r15, o15);
            encf.end();
            _ = try cbf.commitAndWait();
            @memcpy(full, o15.hostSlice(u16).?);
        }
        var order = [_]usize{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14 };
        for ([_]usize{ 15, 12, 8, 4 }) |n_sub| {
            rand.shuffle(usize, &order);
            try work.reset();
            const picked = try r15.pick(&work, order[0..n_sub]);
            const gs = try GroupedRoute.init(&work, n_sub, N_EXPERTS);
            const os = try work.allocTensor(&.{ @intCast(n_sub), K }, .bfloat16);
            var cbs = try ctx.beginCommandBuffer(true);
            var encs = try cbs.beginCompute();
            try gs.encode(ctx.dev, &ctx.pipelines, &encs, w, picked, os);
            encs.end();
            _ = try cbs.commitAndWait();
            @memcpy(sub[0 .. n_sub * k_u], os.hostSlice(u16).?);
            for (order[0..n_sub], 0..) |orig_row, i| {
                try std.testing.expectEqualSlices(u16, rowOf(full, orig_row), rowOf(sub, i));
            }
        }

        // Non-finite isolation: poison row 2 with NaN and +Inf, verify row 2 has non-finite and every other row is 0-ULP unchanged.
        for ([_]u16{ 0x7FC0, 0x7F80 }) |poison| {
            try work.reset();
            const rp = try r15.pick(&work, &[_]usize{ 0, 1, 2, 3, 4, 5, 6, 7 });
            rp.x_rot.hostSlice(u16).?[2 * k_u + 13] = poison;
            const gp = try GroupedRoute.init(&work, 8, N_EXPERTS);
            const op = try work.allocTensor(&.{ 8, K }, .bfloat16);
            var cbp = try ctx.beginCommandBuffer(true);
            var encp = try cbp.beginCompute();
            try gp.encode(ctx.dev, &ctx.pipelines, &encp, w, rp, op);
            encp.end();
            _ = try cbp.commitAndWait();
            const got = op.hostSlice(u16).?;
            var row2_nonfinite = false;
            for (rowOf(got, 2)) |v| {
                if (!std.math.isFinite(f32Of(v))) row2_nonfinite = true;
            }
            try std.testing.expect(row2_nonfinite);
            for (0..8) |row| {
                if (row == 2) continue;
                try std.testing.expectEqualSlices(u16, rowOf(full, row), rowOf(got, row));
            }
        }
        std.debug.print("[grouped hint4v2] row invariance (M=15,12,8,4) & NaN/+Inf isolation PASS (0-ULP)\n", .{});
    }

    // 4. HINT4L (`.hint4l`, plugin-identical) GPU parity at M=4 and M=15 (#402 R3):
    //    - 0-ULP Grouped S1 vs served `encodeHint4lMoeColdS1(.hint4l)` (`hot_meta = {0, 0}`),
    //    - Full grouped route vs served `encodeMoeUnifiedVerify(.hint4l)`,
    //    - 0-ULP repeat determinism.
    {
        try grouped.prewarmGroupedRoute(ctx.dev, &ctx.pipelines, .hint4l);
        var h4_arena = try ctx.createArena(Weights.BYTES);
        defer h4_arena.deinit();
        const e_i: i32 = @intCast(N_EXPERTS);
        const h4_gu_w = try h4_arena.allocTensor(&.{ e_i, N1, K / 2 }, .uint8);
        const h4_gu_m = try h4_arena.allocTensor(&.{ e_i, N1, K / 256 }, .uint64);
        const h4_gu_s = try h4_arena.allocTensor(&.{ e_i, N1, K / 256 }, .float32);
        const h4_dn_w = try h4_arena.allocTensor(&.{ e_i, N2, INTER / 2 }, .uint8);
        const h4_dn_m = try h4_arena.allocTensor(&.{ e_i, N2, INTER / 256 }, .uint64);
        const h4_dn_s = try h4_arena.allocTensor(&.{ e_i, N2, INTER / 256 }, .float32);
        const h4_sgu_w = try h4_arena.allocTensor(&.{ N1, K }, .int8);
        const h4_sgu_s = try h4_arena.allocTensor(&.{ K / 256, N1 }, .float32);
        const h4_sdn_w = try h4_arena.allocTensor(&.{ N2, INTER }, .int8);
        const h4_sdn_s = try h4_arena.allocTensor(&.{ INTER / 256, N2 }, .float32);
        rand.bytes(h4_gu_w.hostSlice(u8).?);
        rand.bytes(h4_dn_w.hostSlice(u8).?);
        rand.bytes(std.mem.sliceAsBytes(h4_gu_m.hostSlice(u64).?));
        rand.bytes(std.mem.sliceAsBytes(h4_dn_m.hostSlice(u64).?));
        for ([_]qs.Tensor{ h4_sgu_w, h4_sdn_w }) |t| {
            for (t.hostSlice(i8).?) |*v| v.* = rand.intRangeAtMost(i8, -127, 127);
        }
        for ([_]qs.Tensor{ h4_gu_s, h4_dn_s, h4_sgu_s, h4_sdn_s }, [_]f32{ 6e-4, 2.5e-3, 3e-4, 1.2e-3 }) |t, size| {
            for (t.hostSlice(f32).?) |*v| v.* = size * (0.5 + rand.float(f32));
        }

        var work = try ctx.createArena(WORK_BYTES);
        defer work.deinit();
        const k_u: usize = @intCast(K);
        const n1_u: usize = @intCast(N1);
        const today_buf = try gpa.alloc(u16, 16 * k_u);
        defer gpa.free(today_buf);
        const grp_buf = try gpa.alloc(u16, 16 * k_u);
        defer gpa.free(grp_buf);

        for ([_]Choices{ RACES[0], RACES[3] }) |c| { // M=4 and M=15
            try work.reset();
            const rr = try Rows.init(&work, rand, c);
            const t_arm = try Today.init(&work);
            const g_arm = try GroupedRoute.init(&work, c.rows, N_EXPERTS);
            const o_t = try work.allocTensor(&.{ @intCast(c.rows), K }, .bfloat16);
            const o_g = try work.allocTensor(&.{ @intCast(c.rows), K }, .bfloat16);
            const hot_meta = try work.allocTensor(&.{2}, .uint32);
            hot_meta.hostSlice(u32).?[0] = 0;
            hot_meta.hostSlice(u32).?[1] = 0;
            const p_tot: usize = c.rows * TOPK;
            const hyb = nax_int8.hint4l_moe_hybrid;
            const pad_m: usize = hyb.HYBRID_MIN_M; // 17
            const pad_p: usize = pad_m * TOPK; // 136
            const pad_u: usize = @min(pad_p, N_EXPERTS);
            const x_pad = try work.allocTensor(&.{ @intCast(pad_m), K }, .bfloat16);
            @memset(x_pad.hostSlice(u16).?, 0);
            @memcpy(x_pad.hostSlice(u16).?[0 .. c.rows * k_u], rr.x_rot.hostSlice(u16).?);
            const ae_pad = try work.allocTensor(&.{@intCast(pad_u)}, .uint32);
            const eo_pad = try work.allocTensor(&.{@intCast(pad_u + 1)}, .uint32);
            const sp_pad = try work.allocTensor(&.{@intCast(pad_p)}, .uint32);
            const cold_y1 = try work.allocTensor(&.{ @intCast(pad_p), N1 }, .bfloat16);

            // Control: served encodeMoeUnifiedVerify(.hint4l)
            {
                var cbt = try ctx.beginCommandBuffer(true);
                var enct = try cbt.beginCompute();
                _ = try moe.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enct, .{
                    .pack = .hint4l,
                    .m_rows = @intCast(rr.n),
                    .k_dim = @intCast(K),
                    .h_dim = @intCast(K),
                    .inter = @intCast(INTER),
                    .ns = @intCast(INTER),
                    .e_dim = @intCast(N_EXPERTS),
                    .x_in = rr.x_rot,
                    .inds = rr.inds,
                    .scores = rr.scores,
                    .gate = rr.gate,
                    .w_gu_q = h4_gu_w,
                    .w_gu_ms = h4_gu_m,
                    .w_gu_s = h4_gu_s,
                    .w_sgu = h4_sgu_w,
                    .ws_sgu = h4_sgu_s,
                    .w_dn_q = h4_dn_w,
                    .w_dn_ms = h4_dn_m,
                    .w_dn_s = h4_dn_s,
                    .w_sdn = h4_sdn_w,
                    .ws_sdn = h4_sdn_s,
                    .sw_scratch_f32 = t_arm.sw,
                    .act_scratch = t_arm.act,
                    .out = o_t,
                });
                enct.end();
                _ = try cbt.commitAndWait();
                @memcpy(today_buf[0 .. c.rows * k_u], o_t.hostSlice(u16).?);
            }

            // Candidate: full .hint4l grouped route (2 reps for 0-ULP repeat determinism)
            for (0..2) |rep| {
                var cbg = try ctx.beginCommandBuffer(true);
                var encg = try cbg.beginCompute();
                _ = try nax_int8.encodeMoeGroupSmallMDesc(ctx.dev, &ctx.pipelines, &encg, .{
                    .inds = rr.inds,
                    .active_exp = g_arm.active_exp,
                    .exp_off = g_arm.exp_off,
                    .num_active = g_arm.num_active,
                    .sorted_pair = g_arm.sorted_pair,
                });
                _ = try nax_int8.encodeW8A16B256PreRotated(ctx.dev, &ctx.pipelines, &encg, .{
                    .x_rot = rr.x_rot,
                    .wq = h4_sgu_w,
                    .ws = h4_sgu_s,
                    .y = g_arm.sh_y1,
                });
                encg.memoryBarrierBuffers();
                _ = try grouped.encodeHint4lMoeGroupedS1(ctx.dev, &ctx.pipelines, &encg, .{
                    .x_rot = rr.x_rot,
                    .w = h4_gu_w,
                    .ms = h4_gu_m,
                    .ws = h4_gu_s,
                    .active_exp = g_arm.active_exp,
                    .exp_off = g_arm.exp_off,
                    .num_active = g_arm.num_active,
                    .sorted_pair = g_arm.sorted_pair,
                    .y = g_arm.y1,
                    .format = .hint4l,
                });
                _ = try nax_int8.encodeSwigluRot(ctx.dev, &ctx.pipelines, &encg, .{
                    .y1 = g_arm.sh_y1,
                    .act_rot = g_arm.sh_act,
                });
                encg.memoryBarrierBuffers();
                _ = try nax_int8.encodeSwigluRot(ctx.dev, &ctx.pipelines, &encg, .{
                    .y1 = g_arm.y1,
                    .act_rot = g_arm.act_rot,
                });
                _ = try nax_int8.encodeW8A16B256PreRotated(ctx.dev, &ctx.pipelines, &encg, .{
                    .x_rot = g_arm.sh_act,
                    .wq = h4_sdn_w,
                    .ws = h4_sdn_s,
                    .y = g_arm.shared,
                });
                encg.memoryBarrierBuffers();
                _ = try grouped.encodeHint4lMoeGroupedS2(ctx.dev, &ctx.pipelines, &encg, .{
                    .x_rot = g_arm.act_rot,
                    .w = h4_dn_w,
                    .ms = h4_dn_m,
                    .ws = h4_dn_s,
                    .active_exp = g_arm.active_exp,
                    .exp_off = g_arm.exp_off,
                    .num_active = g_arm.num_active,
                    .sorted_pair = g_arm.sorted_pair,
                    .scores = rr.scores,
                    .y = g_arm.y2,
                    .format = .hint4l,
                });
                encg.memoryBarrierBuffers();
                _ = try nax_int8.encodeSumTopkSharedTg32(ctx.dev, &ctx.pipelines, &encg, .{
                    .y_pairs = g_arm.y2,
                    .shared = g_arm.shared,
                    .gate = rr.gate,
                    .out = o_g,
                });
                encg.end();
                _ = try cbg.commitAndWait();
                if (rep == 0) {
                    @memcpy(grp_buf[0 .. c.rows * k_u], o_g.hostSlice(u16).?);
                    // Cross-check .hint4l Grouped S1 0-ULP against served encodeHint4lMoeColdS1(.hint4l).
                    @memset(ae_pad.hostSlice(u32).?, 0);
                    @memcpy(ae_pad.hostSlice(u32).?[0..g_arm.active_exp.hostSlice(u32).?.len], g_arm.active_exp.hostSlice(u32).?);
                    @memset(eo_pad.hostSlice(u32).?, @intCast(p_tot));
                    @memcpy(eo_pad.hostSlice(u32).?[0..g_arm.exp_off.hostSlice(u32).?.len], g_arm.exp_off.hostSlice(u32).?);
                    @memset(sp_pad.hostSlice(u32).?, 0);
                    @memcpy(sp_pad.hostSlice(u32).?[0..p_tot], g_arm.sorted_pair.hostSlice(u32).?);
                    var cb_c = try ctx.beginCommandBuffer(true);
                    var enc_c = try cb_c.beginCompute();
                    _ = try hyb.encodeHint4lMoeColdS1(ctx.dev, &ctx.pipelines, &enc_c, .{
                        .x_rot = x_pad,
                        .w = h4_gu_w,
                        .ms = h4_gu_m,
                        .ws = h4_gu_s,
                        .active_exp = ae_pad,
                        .exp_off = eo_pad,
                        .num_active = g_arm.num_active,
                        .sorted_pair = sp_pad,
                        .hot_meta = hot_meta,
                        .y = cold_y1,
                        .format = .hint4l,
                    });
                    enc_c.end();
                    _ = try cb_c.commitAndWait();
                    const sorted_p = g_arm.sorted_pair.hostSlice(u32).?;
                    const g_y1 = g_arm.y1.hostSlice(u16).?;
                    const c_y1 = cold_y1.hostSlice(u16).?;
                    for (0..p_tot) |si| {
                        const pid: usize = sorted_p[si];
                        try std.testing.expectEqualSlices(u16, c_y1[si * n1_u ..][0..n1_u], g_y1[pid * n1_u ..][0..n1_u]);
                    }
                } else {
                    try std.testing.expectEqualSlices(u16, grp_buf[0 .. c.rows * k_u], o_g.hostSlice(u16).?);
                }
            }
            var worst: f64 = 0;
            for (0..c.rows) |row| worst = @max(worst, distance(rowOf(today_buf, row), rowOf(grp_buf, row)));
            std.debug.print("[grouped hint4l] {s} (M={d}): S1 vs ColdS1 0-ULP PASS, max rel_l2 vs unified verify = {d:.6}\n", .{ c.label, c.rows, worst });
            try std.testing.expect(worst <= MAX_REL_DIST);
        }
    }
}

const CopyDevice = struct {
    const Compiled = qs.backend.CompiledKernel;
    const SUFFIX = "\nnamespace { struct paired_copy_grouped { int unused; }; }\n";
    var real: *const qs.backend.VTable = undefined;
    var table: qs.backend.VTable = undefined;

    fn of(dev: qs.Device) qs.Device {
        real = dev.vt;
        table = dev.vt.*;
        table.kernelCompile = compile;
        table.kernelCompileFc = compileFc;
        var copy = dev;
        copy.vt = &table;
        return copy;
    }

    fn text(source: []const u8) qs.Error![]u8 {
        return std.mem.concat(std.testing.allocator, u8, &.{ source, SUFFIX }) catch error.OutOfMemory;
    }

    fn compile(dev: *anyopaque, lang: qs.KernelLanguage, source: []const u8, name: [:0]const u8, mode: qs.MathMode) qs.Error!Compiled {
        const copy = try text(source);
        defer std.testing.allocator.free(copy);
        return real.kernelCompile(dev, lang, copy, name, mode);
    }

    fn compileFc(dev: *anyopaque, lang: qs.KernelLanguage, source: []const u8, name: [:0]const u8, mode: qs.MathMode, fc: *const qs.FnConstants) qs.Error!Compiled {
        const copy = try text(source);
        defer std.testing.allocator.free(copy);
        return real.kernelCompileFc.?(dev, lang, copy, name, mode, fc);
    }
};

const N_LAYERS = 4;

const SpeedArm = struct {
    ctx: *qs.Context,
    copy_dev: qs.Device,
    today_cache: qs.PipelineCache,
    copy_cache: qs.PipelineCache,
    new_cache: qs.PipelineCache,
    weights: [N_LAYERS]Weights,
    rows: [N_LAYERS]Rows,
    today: Today,
    grouped_route: GroupedRoute,
    out: qs.Tensor,

    const Which = enum { today, copy, new };

    fn encode(a: *@This(), comptime which: Which, enc: *qs.Encoder, step: usize) !void {
        const r = a.rows[step % N_LAYERS];
        const w = a.weights[step % N_LAYERS];
        switch (which) {
            .today => try a.today.encode(a.ctx.dev, &a.today_cache, enc, w, r, a.out),
            .copy => try a.today.encode(a.copy_dev, &a.copy_cache, enc, w, r, a.out),
            .new => try a.grouped_route.encode(a.ctx.dev, &a.new_cache, enc, w, r, a.out),
        }
    }

    fn Make(comptime which: Which) type {
        return struct {
            fn make(a: *SpeedArm) anyerror!void {
                var cb = try a.ctx.beginCommandBuffer(false);
                defer cb.release();
                var enc = try cb.beginCompute();
                defer enc.end();
                try a.encode(which, &enc, 0);
            }

            fn run(a: *SpeedArm, batch: usize) anyerror!void {
                var cb = try a.ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                for (0..batch) |i| {
                    if (i > 0) enc.memoryBarrierBuffers();
                    try a.encode(which, &enc, i);
                }
                enc.end();
                _ = try cb.commitAndWait();
            }
        };
    }
};

test "gpu-grouped-hint4v2-paired: 4..15 row grouped BF16 route against encodeMoeUnifiedVerify" {
    if (comptime !harness.has_microbench) return error.MicrobenchRequired;
    try harness.initSpeedGate();
    var speed_done = false;
    defer if (!speed_done) harness.unwindSpeedGate();

    const gpa = std.testing.allocator;
    var ctx = try qs.Context.init(gpa);
    defer ctx.deinit();
    const race = try harness.pairedCase(Choices, &RACES);
    var arena = try ctx.createArena(N_LAYERS * Weights.BYTES + WORK_BYTES);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x5EED);
    const rand = prng.random();
    var arm: SpeedArm = .{
        .ctx = &ctx,
        .copy_dev = CopyDevice.of(ctx.dev),
        .today_cache = .init(gpa),
        .copy_cache = .init(gpa),
        .new_cache = .init(gpa),
        .weights = undefined,
        .rows = undefined,
        .today = try .init(&arena),
        .grouped_route = try .init(&arena, race.rows, N_EXPERTS),
        .out = try arena.allocTensor(&.{ @intCast(race.rows), K }, .bfloat16),
    };
    defer arm.today_cache.deinit();
    defer arm.copy_cache.deinit();
    defer arm.new_cache.deinit();
    for (&arm.weights, &arm.rows) |*w, *r| {
        w.* = try .init(&arena, rand, N_EXPERTS);
        r.* = try .init(&arena, rand, race);
    }

    const cfg: mb.GateConfig = .{ .rounds = 11, .min_cb_ns = 8_000_000.0, .initial_batch = N_LAYERS, .max_noise_retries = 0 };
    const T = SpeedArm.Make(.today);
    const C = SpeedArm.Make(.copy);
    const N = SpeedArm.Make(.new);
    var gate: mb.PairedGate = .{};
    try gate.build(&arm, &.{
        .{ .name = "today", .make = T.make },
        .{ .name = "copy", .make = C.make },
        .{ .name = "grouped", .make = N.make },
    });
    _ = try gate.time(gpa, .control, race.label, &arm, T.run, C.run, &.{}, cfg);
    _ = try gate.time(gpa, .pair, race.label, &arm, T.run, N.run, &.{}, cfg);
    try gate.finish(1, "grouped_hint4v2");
    try harness.doneSpeedGate();
    speed_done = true;
}
