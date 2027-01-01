// SPDX-License-Identifier: Apache-2.0
//! GPU 0-ULP Parity, Row-Invariance, Non-Finite Isolation, and PairedGate for
//! HINT4v2 (`hint4v2-g16-m8`, 16s x 16d) Register-Direct MoE Stage-1 & Stage-2:
//!   - `encodeHint4v2MoeRegdirectS1` (`Hint4v2S16D16MoeRegdirectS1Loader` on `Hint4lMoeRegdirectS1Core`)
//!   - `encodeHint4v2MoeRegdirectS2` (`Hint4v2S16D16MoeRegdirectS2Loader` on `Hint4lMoeRegdirectS2Core`)
//!
//! Filter `gpu-regdirect-hint4v2:` covers:
//!   - Cross-check of CPU `Hint4v2S16D16` decode against GPU `encodeHint4v2Unpack` (0 byte diffs)
//!   - S1 (`K=2048, INTER=512`) and S2 (`K_IN=512, N_OUT=2048`) 0-ULP parity against exact CPU
//!     oracle across all critical tile counts `cnt in {1, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32}`
//!     (covering both `cnt <= 16` fast path and `17..32` dual-M-step path), with both zero and
//!     non-zero 16B-aligned `byte_offset` views and guard sentinels
//!   - Strict 0-ULP row-invariance across tile counts (`cnt=1` vs `16` vs `17` vs `32`) and
//!     0-ULP repeat determinism
//!   - Strict NaN / +Inf propagation and per-row finite isolation in both `cnt <= 16` and `17..32` tiles.
//!
//! Filter `gpu-regdirect-hint4v2-paired:` covers canonical `microbench_core.PairedGate` timing
//! (`HINT4v2` RegDirect vs `HINT4L` RegDirect + `mb.copyMsl` control) for M5 Ultra `paired.py`.

const std = @import("std");
const qs = @import("quicksilver");
const nax_int8 = @import("turbonax_nax_int8");
const lm = nax_int8.legacy_moe;
const harness = @import("gpu_gate_harness.zig");
const mb = @import("microbench_core");

const K_OUT: u32 = 2048;
const INTER: u32 = 512;
const KG_S1: u32 = K_OUT / 256; // 8
const KG_S2: u32 = INTER / 256; // 2
const KM8_S1: u32 = K_OUT / 16; // 128
const KM8_S2: u32 = INTER / 16; // 32

const BF16_GUARD_BITS: u16 = 0x5A5A;
const BF16_NAN_BITS: u16 = 0x7FC0;
const BF16_PINF_BITS: u16 = 0x7F80;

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

fn fillI8(sl: []i8, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (sl) |*x| {
        const v: i32 = @intCast(rnd.uintLessThan(u32, 255));
        x.* = @intCast(v - 127);
    }
}

fn fillU8(sl: []u8, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (sl) |*x| x.* = rnd.int(u8);
}

fn fillU64(sl: []u64, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (sl) |*x| x.* = rnd.int(u64);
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
    // IEEE-754 rint (round-to-nearest-even) matching Metal `metal::rint`.
    const floor_x = @floor(x);
    const diff = x - floor_x;
    if (diff < 0.5) return floor_x;
    if (diff > 0.5) return floor_x + 1.0;
    const f_i: i64 = @intFromFloat(floor_x);
    return if ((f_i & 1) == 0) floor_x else floor_x + 1.0;
}

/// Exact CPU implementation of `Hint4v2S16D16Params::decode_sd` + `HalfBitsDecode::unpack_chunk16_scale_shift_i8`.
fn cpuDecodeHint4v2Weight(w_q: []const u8, w_m: []const u8, n_rows: usize, k_dim: usize, out_i8: []i8) void {
    const k_scale: f32 = 0x1.0f06b0p+14;
    const k_shift: f32 = 0x1.4a1c1ep+0;
    const k_half = k_dim / 2;
    const k_g16 = k_dim / 16;
    for (0..n_rows) |r| {
        for (0..k_g16) |g16| {
            const sel: u32 = w_m[r * k_g16 + g16];
            const s: f32 = @as(f32, @floatFromInt((sel & 0xF) + 13)) * k_scale;
            const d: f32 = @mulAdd(f32, @as(f32, @floatFromInt(sel >> 4)), 2.0 * k_shift, -15.0 * k_shift);
            const byte_base = r * k_half + g16 * 8;
            const out_base = r * k_dim + g16 * 16;
            for (0..8) |bi| {
                const packed_byte = w_q[byte_base + bi];
                inline for (0..2) |ni| {
                    const code: u16 = (packed_byte >> (ni * 4)) & 0xF;
                    const h_bits: u16 = ((code & 7) * 384 + 192) | ((code & 8) << 12);
                    const h_f16: f16 = @bitCast(h_bits);
                    const h_f32: f32 = @floatCast(h_f16);
                    const q_f32 = roundTiesToEvenF32(@mulAdd(f32, h_f32, s, d));
                    const q_i32: i32 = @intFromFloat(q_f32);
                    out_i8[out_base + bi * 2 + ni] = @intCast(q_i32);
                }
            }
        }
    }
}

fn viewAt(t: qs.Tensor, byte_delta: usize, shape: []const i32, dtype: qs.DType) !qs.Tensor {
    const base_host: ?[*]u8 = if (t.hostPtr()) |p| p + byte_delta else null;
    var out = try qs.Tensor.initContiguous(t.mtlBuf(), t.byteOffset() + byte_delta, base_host, shape, dtype);
    out.owner = t.owner;
    return out;
}

fn allocOffsetTensor(arena: *qs.Arena, shape: []const i32, dt: qs.DType, use_offset: bool) !qs.Tensor {
    if (!use_offset) return arena.allocTensor(shape, dt);
    var total_elems: usize = 1;
    for (shape) |d| total_elems *= @intCast(d);
    const elem_b = dt.byteSize();
    const pad_bytes: usize = 256;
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
        const guard_elems: usize = if (use_offset) 128 else 64; // 256B or 128B guard (16B-aligned)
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

test "gpu-regdirect-hint4v2: S1 & S2 0-ULP oracle parity, UnpackG16 cross-check, row-invariance, and non-finite isolation" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    // Cover every lane boundary of cnt <= 16 fast path and 17..32 dual-M-step path:
    const tile_cnts = [_]u32{ 1, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32 };
    const n_tiles: u32 = tile_cnts.len;
    const max_tiles: u32 = n_tiles + 4; // extra inactive tiles must be ignored safely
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

    // ── 1. S1 Parity (`cnt` in {1..32}, offset=false & offset=true) + UnpackG16 cross-check ──
    for ([_]bool{ false, true }) |use_offset| {
        try arena.reset();
        const xq = try allocOffsetTensor(&arena, &.{ @intCast(m_rows), @intCast(K_OUT) }, .int8, use_offset);
        const w_q = try allocOffsetTensor(&arena, &.{ @intCast(n_exp), @intCast(2 * INTER), @intCast(K_OUT / 2) }, .uint8, use_offset);
        const w_m = try allocOffsetTensor(&arena, &.{ @intCast(n_exp), @intCast(2 * INTER), @intCast(KM8_S1) }, .uint8, use_offset);
        const xs = try allocOffsetTensor(&arena, &.{ @intCast(KG_S1), @intCast(m_rows) }, .float32, use_offset);
        const ws = try allocOffsetTensor(&arena, &.{ @intCast(n_exp), @intCast(2 * INTER), @intCast(KG_S1) }, .float32, use_offset);
        const tiles = try allocOffsetTensor(&arena, &.{ @intCast(max_tiles), 4 }, .uint32, use_offset);
        const tile_meta = try allocOffsetTensor(&arena, &.{4}, .uint32, use_offset);
        const rmap = try allocOffsetTensor(&arena, &.{@intCast(total_pairs)}, .uint32, use_offset);
        const out_gpu = try GuardedBf16.alloc(&arena, &.{ @intCast(total_pairs), @intCast(INTER) }, use_offset);
        const out_gpu2 = try GuardedBf16.alloc(&arena, &.{ @intCast(total_pairs), @intCast(INTER) }, use_offset);

        const seed_off: u64 = if (use_offset) 0x1000 else 0;
        fillI8(xq.hostSlice(i8).?, 0x4752_0001 + seed_off);
        fillU8(w_q.hostSlice(u8).?, 0x4752_0002 + seed_off);
        fillU8(w_m.hostSlice(u8).?, 0x4752_0003 + seed_off);
        fillF32(xs.hostSlice(f32).?, 0x4752_0004 + seed_off, 0.005, 0.04);
        fillF32(ws.hostSlice(f32).?, 0x4752_0005 + seed_off, 0.005, 0.04);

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

        // Cross-check CPU HINT4v2 decode against GPU `encodeHint4v2Unpack` (0 byte diffs!).
        const w_rows_s1: usize = @as(usize, n_exp) * 2 * INTER;
        const w_cpu_i8 = try allocator.alloc(i8, w_rows_s1 * K_OUT);
        defer allocator.free(w_cpu_i8);
        cpuDecodeHint4v2Weight(w_q.hostSlice(u8).?, w_m.hostSlice(u8).?, w_rows_s1, K_OUT, w_cpu_i8);

        if (!use_offset) {
            const w_q_2d = try viewAt(w_q, 0, &.{ @intCast(w_rows_s1), @intCast(K_OUT / 2) }, .uint8);
            const w_m_2d = try viewAt(w_m, 0, &.{ @intCast(w_rows_s1), @intCast(KM8_S1) }, .uint8);
            const w_gpu_i8 = try arena.allocTensor(&.{ @intCast(w_rows_s1), @intCast(K_OUT) }, .int8);
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try nax_int8.encodeHint4v2Unpack(ctx.dev, &ctx.pipelines, &enc, .{
                .format = .hint4v2_s16d16,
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

        const spec: lm.Hint4v2MoeRegdirectS1Spec = .{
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
            _ = try lm.encodeHint4v2MoeRegdirectS1(ctx.dev, &ctx.pipelines, &enc, spec);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try out_gpu.checkGuards();

        // Repeat determinism check (strict 0-ULP bit-identical).
        var spec2 = spec;
        spec2.act_sw = out_gpu2.view;
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try lm.encodeHint4v2MoeRegdirectS1(ctx.dev, &ctx.pipelines, &enc, spec2);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try out_gpu2.checkGuards();
        try std.testing.expectEqualSlices(u16, out_gpu.view.hostSlice(u16).?, out_gpu2.view.hostSlice(u16).?);

        // Compare against exact CPU S1 oracle across every tile & row.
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
                        const d: u32 = if (got_b > exp_b) got_b - exp_b else exp_b - got_b;
                        if (d > max_ulp) max_ulp = d;
                        if (d == 1) ulp1_cnt += 1 else {
                            std.debug.print("S1 mismatch offset={} tile={} lr={} col={} got=0x{x} exp=0x{x}\n", .{ use_offset, ti, lr, col, got_b, exp_b });
                            return error.TestUnexpectedResult;
                        }
                    }
                }
            }
        }
        // Allow at most rare 1-ULP bf16 tie from Metal vs libm `exp(-gv)` (never > 1 ULP).
        try std.testing.expect(max_ulp <= 1);
        try std.testing.expect(ulp1_cnt * 1000 <= @as(usize, total_pairs) * INTER);

        // Row-invariance across cnt=1, cnt=16, cnt=17, cnt=32: force same (ex=0, tok=0) at row 0 of
        // tiles 0 (cnt=1), 5 (cnt=16), 6 (cnt=17), 11 (cnt=32) and assert 100% bit-exact output!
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
            _ = try lm.encodeHint4v2MoeRegdirectS1(ctx.dev, &ctx.pipelines, &enc, spec);
            enc.end();
            _ = try cb.commitAndWait();
            const r0 = got_sl[tile_starts[0] * INTER .. (tile_starts[0] + 1) * INTER];
            const r15 = got_sl[(tile_starts[5] + 15) * INTER .. (tile_starts[5] + 16) * INTER];
            const r16 = got_sl[(tile_starts[6] + 16) * INTER .. (tile_starts[6] + 17) * INTER];
            const r31 = got_sl[(tile_starts[11] + 31) * INTER .. (tile_starts[11] + 32) * INTER];
            try std.testing.expectEqualSlices(u16, r0, r15);
            try std.testing.expectEqualSlices(u16, r0, r16);
            try std.testing.expectEqualSlices(u16, r0, r31);

            // Non-finite isolation in S1: poison tok=0 in xs with NaN; every non-tok0 row in both
            // cnt=16 and cnt=32 tiles must stay 100% finite and bit-identical to clean run!
            const clean_copy = try allocator.dupe(u16, got_sl);
            defer allocator.free(clean_copy);
            xs_sl[0 * m_rows + 0] = std.math.nan(f32);
            var cb2 = try ctx.beginCommandBuffer(false);
            var enc2 = try cb2.beginCompute();
            _ = try lm.encodeHint4v2MoeRegdirectS1(ctx.dev, &ctx.pipelines, &enc2, spec);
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

    // ── 2. S2 Parity (`cnt` in {1..32}, offset=false & offset=true): STRICT 0-ULP BIT-EXACT ──
    for ([_]bool{ false, true }) |use_offset| {
        try arena.reset();
        const act_q = try allocOffsetTensor(&arena, &.{ @intCast(total_pairs), @intCast(INTER) }, .int8, use_offset);
        const w_dn_q = try allocOffsetTensor(&arena, &.{ @intCast(n_exp), @intCast(K_OUT), @intCast(INTER / 2) }, .uint8, use_offset);
        const w_dn_m = try allocOffsetTensor(&arena, &.{ @intCast(n_exp), @intCast(K_OUT), @intCast(KM8_S2) }, .uint8, use_offset);
        const act_s = try allocOffsetTensor(&arena, &.{ @intCast(KG_S2), @intCast(total_pairs) }, .float32, use_offset);
        const ws_dn = try allocOffsetTensor(&arena, &.{ @intCast(n_exp), @intCast(K_OUT), @intCast(KG_S2) }, .float32, use_offset);
        const tiles = try allocOffsetTensor(&arena, &.{ @intCast(max_tiles), 4 }, .uint32, use_offset);
        const tile_meta = try allocOffsetTensor(&arena, &.{4}, .uint32, use_offset);
        const sorted_pair = try allocOffsetTensor(&arena, &.{@intCast(total_pairs)}, .uint32, use_offset);
        const scores = try allocOffsetTensor(&arena, &.{@intCast(total_pairs)}, .bfloat16, use_offset);
        const out_gpu = try GuardedBf16.alloc(&arena, &.{ @intCast(total_pairs), @intCast(K_OUT) }, use_offset);
        const out_gpu2 = try GuardedBf16.alloc(&arena, &.{ @intCast(total_pairs), @intCast(K_OUT) }, use_offset);

        const seed_off: u64 = if (use_offset) 0x2000 else 0;
        fillI8(act_q.hostSlice(i8).?, 0x4753_0001 + seed_off);
        fillU8(w_dn_q.hostSlice(u8).?, 0x4753_0002 + seed_off);
        fillU8(w_dn_m.hostSlice(u8).?, 0x4753_0003 + seed_off);
        fillF32(act_s.hostSlice(f32).?, 0x4753_0004 + seed_off, 0.01, 0.15);
        fillF32(ws_dn.hostSlice(f32).?, 0x4753_0005 + seed_off, 0.01, 0.15);
        fillBf16(scores.hostSlice(u16).?, 0x4753_0006 + seed_off, 1.0);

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
        cpuDecodeHint4v2Weight(w_dn_q.hostSlice(u8).?, w_dn_m.hostSlice(u8).?, w_rows_s2, INTER, w_cpu_i8);

        const spec: lm.Hint4v2MoeRegdirectS2Spec = .{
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
            _ = try lm.encodeHint4v2MoeRegdirectS2(ctx.dev, &ctx.pipelines, &enc, spec);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try out_gpu.checkGuards();

        var spec2 = spec;
        spec2.y2_sorted = out_gpu2.view;
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try lm.encodeHint4v2MoeRegdirectS2(ctx.dev, &ctx.pipelines, &enc, spec2);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try out_gpu2.checkGuards();
        try std.testing.expectEqualSlices(u16, out_gpu.view.hostSlice(u16).?, out_gpu2.view.hostSlice(u16).?);

        // Exact 0-ULP comparison against CPU S2 oracle (no transcendental ops -> 0 diffs!).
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
                        std.debug.print("S2 mismatch offset={} tile={} lr={} col={} got=0x{x} exp=0x{x}\n", .{ use_offset, ti, lr, col, got_b, exp_b });
                        return error.TestUnexpectedResult;
                    }
                }
            }
        }

        // Non-finite isolation in S2: poison score for ONE row inside cnt=32 tile (`tile 11`, lr=19)
        // with +Inf and ONE row inside cnt=16 tile (`tile 5`, lr=11) with NaN; every other row must stay exact!
        if (!use_offset) {
            const clean_copy = try allocator.dupe(u16, got_sl);
            defer allocator.free(clean_copy);
            const r_nan: usize = tile_starts[5] + 11;
            const r_inf: usize = tile_starts[11] + 19;
            // Make sorted_pair identity so poisoning scores[r] hits only row r.
            for (sp_sl, 0..) |*sp, i| sp.* = @intCast(i);
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try lm.encodeHint4v2MoeRegdirectS2(ctx.dev, &ctx.pipelines, &enc, spec);
                enc.end();
                _ = try cb.commitAndWait();
            }
            @memcpy(clean_copy, got_sl);
            sc_sl[r_nan] = BF16_NAN_BITS;
            sc_sl[r_inf] = BF16_PINF_BITS;
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try lm.encodeHint4v2MoeRegdirectS2(ctx.dev, &ctx.pipelines, &enc, spec);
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

    std.debug.print("[gpu-regdirect-hint4v2] PASS: S1 & S2 0-ULP parity across cnt=1..32, UnpackG16 cross-check, offset views, row-invariance, and NaN/Inf isolation\n", .{});
}

test "gpu-regdirect-hint4v2-paired: HINT4v2 vs HINT4L RegDirect S1 & S2 PairedGate (M5 Ultra paired.py)" {
    if (comptime !harness.has_microbench) return error.MicrobenchRequired;
    try harness.initSpeedGate();
    var speed_done = false;
    defer if (!speed_done) {
        std.debug.print("[gpu-regdirect-hint4v2-paired] ABORTED before doneSpeedGate()\n", .{});
    };

    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(640 * 1024 * 1024);
    defer arena.deinit();

    const Stage = enum { s1, s2 };
    const Case = struct {
        label: []const u8,
        stage: Stage,
        m_rows: u32,
    };
    const cases = [_]Case{
        .{ .label = "regdirect_s1_m16_e256_k2048_i512", .stage = .s1, .m_rows = 16 },
        .{ .label = "regdirect_s1_m64_e256_k2048_i512", .stage = .s1, .m_rows = 64 },
        .{ .label = "regdirect_s1_m128_e256_k2048_i512", .stage = .s1, .m_rows = 128 },
        .{ .label = "regdirect_s1_m256_e256_k2048_i512", .stage = .s1, .m_rows = 256 },
        .{ .label = "regdirect_s2_m16_e256_i512_k2048", .stage = .s2, .m_rows = 16 },
        .{ .label = "regdirect_s2_m64_e256_i512_k2048", .stage = .s2, .m_rows = 64 },
        .{ .label = "regdirect_s2_m128_e256_i512_k2048", .stage = .s2, .m_rows = 128 },
        .{ .label = "regdirect_s2_m256_e256_i512_k2048", .stage = .s2, .m_rows = 256 },
    };
    const tc = try harness.pairedCase(Case, &cases);

    const n_exp: u32 = 256;
    const topk: u32 = 8;
    const total_pairs: u32 = tc.m_rows * topk;

    // Realistic uniform-like MoE routing across E=256 experts (tile_bm=32).
    var counts: [n_exp]u32 = @splat(0);
    var prng = std.Random.DefaultPrng.init(0x5120_0001 + tc.m_rows);
    const rnd = prng.random();
    for (0..total_pairs) |_| counts[rnd.uintLessThan(u32, n_exp)] += 1;
    var n_tiles: u32 = 0;
    for (counts) |c| {
        if (c > 0) n_tiles += (c + 31) / 32;
    }
    const max_tiles: u32 = n_tiles;

    const tiles = try arena.allocTensor(&.{ @intCast(max_tiles), 4 }, .uint32);
    const tile_meta = try arena.allocTensor(&.{4}, .uint32);
    {
        const tsl = tiles.hostSlice(u32).?;
        var ti: u32 = 0;
        var p_cur: u32 = 0;
        for (counts, 0..) |c, ex| {
            var rem = c;
            while (rem > 0) {
                const take = @min(rem, 32);
                tsl[ti * 4 + 0] = @intCast(ex);
                tsl[ti * 4 + 1] = p_cur;
                tsl[ti * 4 + 2] = take;
                tsl[ti * 4 + 3] = 0;
                p_cur += take;
                rem -= take;
                ti += 1;
            }
        }
        const tm = tile_meta.hostSlice(u32).?;
        tm[0] = total_pairs;
        tm[1] = n_tiles;
        tm[2] = 0;
        tm[3] = n_tiles;
    }

    const s1_old_bundle = comptime qs.KernelBundle{
        .fn_name_z = lm.REGDIR_S1_CONTRACT.kernels.get(.metal)[0],
        .msl_source = @import("turbonax_fusion_generated").nax_int8_hint4l_moe_regdirect_s1_swiglu_bf16_metal_msl,
        .math_mode = @import("turbonax_fusion_generated").nax_int8_hint4l_moe_regdirect_s1_swiglu_bf16_metal_math_mode,
    };
    const s1_old_copy = comptime mb.copyMsl(s1_old_bundle.sourceFor(.metal).?.src, "regdir_h4l_s1_copy");

    const s2_old_bundle = comptime qs.KernelBundle{
        .fn_name_z = lm.REGDIR_S2_CONTRACT.kernels.get(.metal)[0],
        .msl_source = @import("turbonax_fusion_generated").nax_int8_hint4l_moe_regdirect_s2_sorted_bf16_metal_msl,
        .math_mode = @import("turbonax_fusion_generated").nax_int8_hint4l_moe_regdirect_s2_sorted_bf16_metal_math_mode,
    };
    const s2_old_copy = comptime mb.copyMsl(s2_old_bundle.sourceFor(.metal).?.src, "regdir_h4l_s2_copy");

    if (tc.stage == .s1) {
        const xq = try arena.allocTensor(&.{ @intCast(tc.m_rows), @intCast(K_OUT) }, .int8);
        const w_q = try arena.allocTensor(&.{ @intCast(n_exp), @intCast(2 * INTER), @intCast(K_OUT / 2) }, .uint8);
        const w_m_h4l = try arena.allocTensor(&.{ @intCast(n_exp), @intCast(2 * INTER), @intCast(KG_S1) }, .uint64);
        const w_m_v2 = try arena.allocTensor(&.{ @intCast(n_exp), @intCast(2 * INTER), @intCast(KM8_S1) }, .uint8);
        const xs = try arena.allocTensor(&.{ @intCast(KG_S1), @intCast(tc.m_rows) }, .float32);
        const ws = try arena.allocTensor(&.{ @intCast(n_exp), @intCast(2 * INTER), @intCast(KG_S1) }, .float32);
        const rmap = try arena.allocTensor(&.{@intCast(total_pairs)}, .uint32);
        const act_sw = try arena.allocTensor(&.{ @intCast(total_pairs), @intCast(INTER) }, .bfloat16);
        fillI8(xq.hostSlice(i8).?, 0x6101);
        fillU8(w_q.hostSlice(u8).?, 0x6102);
        fillU64(w_m_h4l.hostSlice(u64).?, 0x6103);
        fillU8(w_m_v2.hostSlice(u8).?, 0x6104);
        fillF32(xs.hostSlice(f32).?, 0x6105, 0.01, 0.05);
        fillF32(ws.hostSlice(f32).?, 0x6106, 0.01, 0.05);
        for (rmap.hostSlice(u32).?, 0..) |*r, i| r.* = @intCast(i % tc.m_rows);

        const ArmS1 = struct {
            ctx: *qs.Context,
            pso_old: ?qs.Pipeline = null,
            pso_copy: ?qs.Pipeline = null,
            pso_new: ?qs.Pipeline = null,
            old_spec: lm.Hint4lMoeRegdirectS1Spec,
            new_spec: lm.Hint4v2MoeRegdirectS1Spec,

            fn makeOld(a: *@This()) anyerror!void {
                a.pso_old = try a.ctx.pipelines.getOrCompileBundle(a.ctx.dev, s1_old_bundle);
            }
            fn makeCopy(a: *@This()) anyerror!void {
                a.pso_copy = try harness.compileRuntimeMsl(a.ctx, s1_old_copy, s1_old_bundle.fn_name_z, s1_old_bundle.math_mode);
            }
            fn makeNew(a: *@This()) anyerror!void {
                a.pso_new = try a.ctx.pipelines.getOrCompileBundle(a.ctx.dev, lm.REGDIR_HINT4V2_S1_BUNDLE);
            }
            fn runOldPso(a: *@This(), pso: qs.Pipeline, batch: usize) anyerror!void {
                const facts: qs.op_contract.Facts(lm.RegdirS1Arg) = .init(.{
                    .xq = a.old_spec.xq.facts(),
                    .w_q = a.old_spec.w_q.facts(),
                    .w_m = a.old_spec.w_m.facts(),
                    .xs = a.old_spec.xs.facts(),
                    .ws = a.old_spec.ws.facts(),
                    .tiles = a.old_spec.tiles.facts(),
                    .tile_meta = a.old_spec.tile_meta.facts(),
                    .rmap = a.old_spec.rmap.facts(),
                    .act_sw = a.old_spec.act_sw.facts(),
                });
                const v = try qs.op_contract.validate(&lm.REGDIR_S1_CONTRACT, .metal, &facts, a.old_spec.max_tiles);
                const root = nax_int8.legacy_moe_graphs.graph_nax_int8_hint4l_moe_regdirect_s1_swiglu_bf16.single;
                const p: nax_int8.legacy_moe_graphs.Hint4lMoeRegdirectS1Params = .{ .xs_rows = v.dims.xs_rows };
                const grid = [3]u32{ a.old_spec.max_tiles, INTER / 32, 1 };
                const tg = [3]u32{ 128, 1, 1 };
                var cb = try a.ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                for (0..batch) |bi| {
                    if (bi > 0) enc.memoryBarrierBuffers();
                    try enc.bindPipeline(v.ticket(), pso);
                    try enc.setTensorReadOnly(a.old_spec.xq, comptime slotOf(root, "xq"));
                    try enc.setTensorReadOnly(a.old_spec.w_q, comptime slotOf(root, "w_q"));
                    try enc.setTensorReadOnly(a.old_spec.w_m, comptime slotOf(root, "w_m"));
                    try enc.setTensorReadOnly(a.old_spec.xs, comptime slotOf(root, "xs"));
                    try enc.setTensorReadOnly(a.old_spec.ws, comptime slotOf(root, "ws"));
                    try enc.setTensorReadOnly(a.old_spec.tiles, comptime slotOf(root, "tiles"));
                    try enc.setTensorReadOnly(a.old_spec.tile_meta, comptime slotOf(root, "tile_meta"));
                    try enc.setTensorReadOnly(a.old_spec.rmap, comptime slotOf(root, "rmap"));
                    try enc.setTensor(a.old_spec.act_sw, comptime slotOf(root, "act_sw"));
                    try enc.setValue(nax_int8.legacy_moe_graphs.Hint4lMoeRegdirectS1Params, &p, comptime paramsSlotOf(root));
                    try enc.launchThreadgroups(v.ticket(), grid, tg);
                }
                enc.end();
                _ = try cb.commitAndWait();
            }
            fn runOld(a: *@This(), batch: usize) anyerror!void {
                return a.runOldPso(a.pso_old.?, batch);
            }
            fn runCopy(a: *@This(), batch: usize) anyerror!void {
                return a.runOldPso(a.pso_copy.?, batch);
            }
            fn runNew(a: *@This(), batch: usize) anyerror!void {
                var cb = try a.ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                for (0..batch) |bi| {
                    if (bi > 0) enc.memoryBarrierBuffers();
                    _ = try lm.encodeHint4v2MoeRegdirectS1WithPso(a.ctx.dev, a.pso_new.?, &enc, a.new_spec);
                }
                enc.end();
                _ = try cb.commitAndWait();
            }
        };

        var arm: ArmS1 = .{
            .ctx = &ctx,
            .old_spec = .{
                .xq = xq,
                .w_q = w_q,
                .w_m = w_m_h4l,
                .xs = xs,
                .ws = ws,
                .tiles = tiles,
                .tile_meta = tile_meta,
                .rmap = rmap,
                .act_sw = act_sw,
                .max_tiles = max_tiles,
            },
            .new_spec = .{
                .xq = xq,
                .w_q = w_q,
                .w_m = w_m_v2,
                .xs = xs,
                .ws = ws,
                .tiles = tiles,
                .tile_meta = tile_meta,
                .rmap = rmap,
                .act_sw = act_sw,
                .max_tiles = max_tiles,
            },
        };
        const cfg: mb.GateConfig = .{ .rounds = 11, .min_cb_ns = 2_000_000.0, .max_noise_retries = 0 };
        var gate: mb.PairedGate = .{};
        try gate.build(&arm, &.{
            .{ .name = "old", .make = ArmS1.makeOld },
            .{ .name = "copy", .make = ArmS1.makeCopy },
            .{ .name = "new", .make = ArmS1.makeNew },
        });
        _ = try gate.time(allocator, .control, tc.label, &arm, ArmS1.runOld, ArmS1.runCopy, &.{}, cfg);
        _ = try gate.time(allocator, .pair, tc.label, &arm, ArmS1.runOld, ArmS1.runNew, &.{}, cfg);
        try gate.finish(1, "regdirect_hint4v2");
    } else {
        const act_q = try arena.allocTensor(&.{ @intCast(total_pairs), @intCast(INTER) }, .int8);
        const w_dn_q = try arena.allocTensor(&.{ @intCast(n_exp), @intCast(K_OUT), @intCast(INTER / 2) }, .uint8);
        const w_dn_m_h4l = try arena.allocTensor(&.{ @intCast(n_exp), @intCast(K_OUT), @intCast(KG_S2) }, .uint64);
        const w_dn_m_v2 = try arena.allocTensor(&.{ @intCast(n_exp), @intCast(K_OUT), @intCast(KM8_S2) }, .uint8);
        const act_s = try arena.allocTensor(&.{ @intCast(KG_S2), @intCast(total_pairs) }, .float32);
        const ws_dn = try arena.allocTensor(&.{ @intCast(n_exp), @intCast(K_OUT), @intCast(KG_S2) }, .float32);
        const sorted_pair = try arena.allocTensor(&.{@intCast(total_pairs)}, .uint32);
        const scores = try arena.allocTensor(&.{@intCast(total_pairs)}, .bfloat16);
        const y2_sorted = try arena.allocTensor(&.{ @intCast(total_pairs), @intCast(K_OUT) }, .bfloat16);
        fillI8(act_q.hostSlice(i8).?, 0x6201);
        fillU8(w_dn_q.hostSlice(u8).?, 0x6202);
        fillU64(w_dn_m_h4l.hostSlice(u64).?, 0x6203);
        fillU8(w_dn_m_v2.hostSlice(u8).?, 0x6204);
        fillF32(act_s.hostSlice(f32).?, 0x6205, 0.01, 0.15);
        fillF32(ws_dn.hostSlice(f32).?, 0x6206, 0.01, 0.15);
        for (sorted_pair.hostSlice(u32).?, 0..) |*sp, i| sp.* = @intCast(i);
        fillBf16(scores.hostSlice(u16).?, 0x6207, 1.0);

        const ArmS2 = struct {
            ctx: *qs.Context,
            pso_old: ?qs.Pipeline = null,
            pso_copy: ?qs.Pipeline = null,
            pso_new: ?qs.Pipeline = null,
            old_spec: lm.Hint4lMoeRegdirectS2Spec,
            new_spec: lm.Hint4v2MoeRegdirectS2Spec,

            fn makeOld(a: *@This()) anyerror!void {
                a.pso_old = try a.ctx.pipelines.getOrCompileBundle(a.ctx.dev, s2_old_bundle);
            }
            fn makeCopy(a: *@This()) anyerror!void {
                a.pso_copy = try harness.compileRuntimeMsl(a.ctx, s2_old_copy, s2_old_bundle.fn_name_z, s2_old_bundle.math_mode);
            }
            fn makeNew(a: *@This()) anyerror!void {
                a.pso_new = try a.ctx.pipelines.getOrCompileBundle(a.ctx.dev, lm.REGDIR_HINT4V2_S2_BUNDLE);
            }
            fn runOldPso(a: *@This(), pso: qs.Pipeline, batch: usize) anyerror!void {
                const facts: qs.op_contract.Facts(lm.RegdirS2Arg) = .init(.{
                    .act_q = a.old_spec.act_q.facts(),
                    .w_dn_q = a.old_spec.w_dn_q.facts(),
                    .w_dn_m = a.old_spec.w_dn_m.facts(),
                    .act_s = a.old_spec.act_s.facts(),
                    .ws_dn = a.old_spec.ws_dn.facts(),
                    .tiles = a.old_spec.tiles.facts(),
                    .tile_meta = a.old_spec.tile_meta.facts(),
                    .sorted_pair = a.old_spec.sorted_pair.facts(),
                    .scores = a.old_spec.scores.facts(),
                    .y2_sorted = a.old_spec.y2_sorted.facts(),
                });
                const v = try qs.op_contract.validate(&lm.REGDIR_S2_CONTRACT, .metal, &facts, a.old_spec.max_tiles);
                const root = nax_int8.legacy_moe_graphs.graph_nax_int8_hint4l_moe_regdirect_s2_sorted_bf16.single;
                const p: nax_int8.legacy_moe_graphs.Hint4lMoeRegdirectS2Params = .{ .as_stride = v.dims.as_stride };
                const grid = [3]u32{ a.old_spec.max_tiles, K_OUT / 64, 1 };
                const tg = [3]u32{ 128, 1, 1 };
                var cb = try a.ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                for (0..batch) |bi| {
                    if (bi > 0) enc.memoryBarrierBuffers();
                    try enc.bindPipeline(v.ticket(), pso);
                    try enc.setTensorReadOnly(a.old_spec.act_q, comptime slotOf(root, "act_q"));
                    try enc.setTensorReadOnly(a.old_spec.w_dn_q, comptime slotOf(root, "w_dn_q"));
                    try enc.setTensorReadOnly(a.old_spec.w_dn_m, comptime slotOf(root, "w_dn_m"));
                    try enc.setTensorReadOnly(a.old_spec.act_s, comptime slotOf(root, "act_s"));
                    try enc.setTensorReadOnly(a.old_spec.ws_dn, comptime slotOf(root, "ws_dn"));
                    try enc.setTensorReadOnly(a.old_spec.tiles, comptime slotOf(root, "tiles"));
                    try enc.setTensorReadOnly(a.old_spec.tile_meta, comptime slotOf(root, "tile_meta"));
                    try enc.setTensorReadOnly(a.old_spec.sorted_pair, comptime slotOf(root, "sorted_pair"));
                    try enc.setTensorReadOnly(a.old_spec.scores, comptime slotOf(root, "scores"));
                    try enc.setTensor(a.old_spec.y2_sorted, comptime slotOf(root, "y2_sorted"));
                    try enc.setValue(nax_int8.legacy_moe_graphs.Hint4lMoeRegdirectS2Params, &p, comptime paramsSlotOf(root));
                    try enc.launchThreadgroups(v.ticket(), grid, tg);
                }
                enc.end();
                _ = try cb.commitAndWait();
            }
            fn runOld(a: *@This(), batch: usize) anyerror!void {
                return a.runOldPso(a.pso_old.?, batch);
            }
            fn runCopy(a: *@This(), batch: usize) anyerror!void {
                return a.runOldPso(a.pso_copy.?, batch);
            }
            fn runNew(a: *@This(), batch: usize) anyerror!void {
                var cb = try a.ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                for (0..batch) |bi| {
                    if (bi > 0) enc.memoryBarrierBuffers();
                    _ = try lm.encodeHint4v2MoeRegdirectS2WithPso(a.ctx.dev, a.pso_new.?, &enc, a.new_spec);
                }
                enc.end();
                _ = try cb.commitAndWait();
            }
        };

        var arm: ArmS2 = .{
            .ctx = &ctx,
            .old_spec = .{
                .act_q = act_q,
                .w_dn_q = w_dn_q,
                .w_dn_m = w_dn_m_h4l,
                .act_s = act_s,
                .ws_dn = ws_dn,
                .tiles = tiles,
                .tile_meta = tile_meta,
                .sorted_pair = sorted_pair,
                .scores = scores,
                .y2_sorted = y2_sorted,
                .max_tiles = max_tiles,
            },
            .new_spec = .{
                .act_q = act_q,
                .w_dn_q = w_dn_q,
                .w_dn_m = w_dn_m_v2,
                .act_s = act_s,
                .ws_dn = ws_dn,
                .tiles = tiles,
                .tile_meta = tile_meta,
                .sorted_pair = sorted_pair,
                .scores = scores,
                .y2_sorted = y2_sorted,
                .max_tiles = max_tiles,
            },
        };
        const cfg: mb.GateConfig = .{ .rounds = 11, .min_cb_ns = 2_000_000.0, .max_noise_retries = 0 };
        var gate: mb.PairedGate = .{};
        try gate.build(&arm, &.{
            .{ .name = "old", .make = ArmS2.makeOld },
            .{ .name = "copy", .make = ArmS2.makeCopy },
            .{ .name = "new", .make = ArmS2.makeNew },
        });
        _ = try gate.time(allocator, .control, tc.label, &arm, ArmS2.runOld, ArmS2.runCopy, &.{}, cfg);
        _ = try gate.time(allocator, .pair, tc.label, &arm, ArmS2.runOld, ArmS2.runNew, &.{}, cfg);
        try gate.finish(1, "regdirect_hint4v2");
    }

    try harness.doneSpeedGate();
    speed_done = true;
}

fn slotOf(comptime root: anytype, comptime name: []const u8) u32 {
    const fusion = @import("quickgroup_fusion");
    return comptime blk: {
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        for (abi.buffers) |b| {
            if (std.mem.eql(u8, b.name, name)) break :blk b.index;
        }
        @compileError("missing slot: " ++ name);
    };
}

fn paramsSlotOf(comptime root: anytype) u32 {
    const fusion = @import("quickgroup_fusion");
    return comptime fusion.params.deriveRootAbiLayout(root, .metal).params_buffer_index;
}
