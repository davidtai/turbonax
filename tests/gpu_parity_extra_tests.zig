// SPDX-License-Identifier: Apache-2.0
//! TurboNAX v2 — Live Apple10 M5 Max GPU f64 Parity Unit Tests (Extra Coverage).
//!
//! Covers served QSA Gather / Split-KV Decode / Solo Multi-Q Tree Decode graphs and
//! remaining Qwen4 BF16/INT8 graphs in the 57-graph catalog:
//!   1. `turbonax_attn` (QSA Gather & Served Decode / Tree):
//!      - QSA Gathered Prefill (`qsa_gather_prefill_bf16`)
//!      - Served QSA Split-KV Decode (`qsa_gather_decode_partial_bf16` + `qsa_gather_decode_merge_bf16`,
//!        `GQA=8, CH=32, NS=65, D=256`)
//!      - Served QSA Solo Multi-Q Tree Decode (`qsa_tree_decode_batch_bf16`, `GQA=8, NS=40, W=4, D=256`)
//!   2. `turbonax_qwen4` (Remaining BF16 & INT8 Epilogues):
//!      - `qwen4_bf16_gdn_norm_gate`
//!      - `qwen4_int8_strided_attn_gate_quant`

const std = @import("std");
const qs = @import("quicksilver");
const attn = @import("turbonax_attn");
const qwen4 = @import("turbonax_qwen4");

fn requireNaxDevice(ctx: *qs.Context) bool {
    return ctx.dev.vt.kind == .metal and ctx.dev.info.supportsNax();
}

fn fillRandomBf16(slice: []u16, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    for (slice) |*dst| {
        const v = (r.float(f32) * 2.0 - 1.0) * scale;
        dst.* = qs.f32ToBf16(v);
    }
}

fn rintF64(x: f64) f64 {
    const f = @floor(x);
    const frac = x - f;
    if (frac > 0.5) return f + 1.0;
    if (frac < 0.5) return f;
    const fi: i64 = @intFromFloat(f);
    return if ((fi & 1) == 0) f else f + 1.0;
}

fn quantI8RneF64(x: f64) i8 {
    const r = rintF64(x);
    const c = @min(@max(r, -127.0), 127.0);
    return @intFromFloat(c);
}

fn splitmix64SignF64(k_global: u64) f64 {
    var z: u64 = k_global +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    z = z ^ (z >> 31);
    return if ((z & 1) != 0) -1.0 else 1.0;
}

fn fwht256F64(buf: *[256]f64) void {
    var step: usize = 1;
    while (step < 256) : (step <<= 1) {
        var i: usize = 0;
        while (i < 256) : (i += step * 2) {
            for (0..step) |j| {
                const a = buf[i + j];
                const b = buf[i + j + step];
                buf[i + j] = a + b;
                buf[i + j + step] = a - b;
            }
        }
    }
    for (buf) |*x| x.* *= 0.0625;
}

// ============================================================================
// 1. QSA Gather Prefill, Served Split-KV Decode (NS=65), and Solo Multi-Q Tree Decode (NS=40)
// ============================================================================

test "gpu-parity-extra attn: QSA gather prefill, served split-KV decode+merge (NS=65), and served solo multi-Q tree decode (NS=40)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (!requireNaxDevice(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    // 1. QSA Gather Prefill (`qsa_gather_prefill_bf16`)
    {
        try arena.reset();
        const HQ: usize = 4;
        const HKV: usize = 2;
        const S_LEN: usize = 5;
        const KV_LEN: usize = 45;
        const D_HEAD: usize = 128;
        const BLK_SIZE: u32 = 8;
        const Q_OFFSET: u32 = 40; // q_pos in 40..44 -> tail_start = 40
        const KTOP: usize = 4;
        const SCALE: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D_HEAD)));

        const q_t = try arena.allocTensor(&.{ 1, HQ, S_LEN, D_HEAD }, .bfloat16);
        const k_t = try arena.allocTensor(&.{ 1, HKV, KV_LEN, D_HEAD }, .bfloat16);
        const v_t = try arena.allocTensor(&.{ 1, HKV, KV_LEN, D_HEAD }, .bfloat16);
        const blk_t = try arena.allocTensor(&.{ S_LEN, KTOP }, .int32);
        const out_prefill = try arena.allocTensor(&.{ 1, HQ, S_LEN, D_HEAD }, .bfloat16);

        fillRandomBf16(q_t.hostSlice(u16).?, 0xE310_0001, 0.5);
        fillRandomBf16(k_t.hostSlice(u16).?, 0xE310_0002, 0.5);
        fillRandomBf16(v_t.hostSlice(u16).?, 0xE310_0003, 0.5);

        const blk_rows = [S_LEN][KTOP]i32{
            .{ 0, 2, 5, -1 },
            .{ 1, 3, 4, -1 },
            .{ 0, 4, 2, 5 },
            .{ 3, 1, -1, -1 },
            .{ 0, 1, 2, 3 },
        };
        const blkh = blk_t.hostSlice(i32).?;
        for (0..S_LEN) |s| {
            for (0..KTOP) |bi| blkh[s * KTOP + bi] = blk_rows[s][bi];
        }

        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try attn.bf16.encodeQsaGatherPrefill(ctx.dev, &ctx.pipelines, &enc, .{
                .q = q_t,
                .k = k_t,
                .v = v_t,
                .blk_ids = blk_t,
                .out = out_prefill,
            }, .{
                .blk_size = BLK_SIZE,
                .q_offset = Q_OFFSET,
                .local_tail = true,
                .scale = SCALE,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const qh = q_t.hostSlice(u16).?;
        const kh = k_t.hostSlice(u16).?;
        const vh = v_t.hostSlice(u16).?;
        const op = out_prefill.hostSlice(u16).?;

        const gqa = HQ / HKV;
        var keys_buf: [KV_LEN]usize = undefined;
        var sc_buf: [KV_LEN]f64 = undefined;
        var ref_o: [D_HEAD]f64 = undefined;
        var max_pf_err: f64 = 0.0;

        for (0..S_LEN) |s| {
            const q_pos: usize = @as(usize, Q_OFFSET) + s;
            const tail_start: usize = (q_pos / BLK_SIZE) * BLK_SIZE;
            var n_keys: usize = 0;
            for (0..KTOP) |bi| {
                const bid = blkh[s * KTOP + bi];
                if (bid < 0) continue;
                const kb: usize = @as(usize, @intCast(bid)) * BLK_SIZE;
                const ke: usize = @min(kb + BLK_SIZE, @min(q_pos + 1, KV_LEN));
                for (kb..ke) |kp| {
                    if (kp >= tail_start) continue;
                    keys_buf[n_keys] = kp;
                    n_keys += 1;
                }
            }
            const t_end = @min(q_pos + 1, KV_LEN);
            for (tail_start..t_end) |kp| {
                keys_buf[n_keys] = kp;
                n_keys += 1;
            }
            const vis = keys_buf[0..n_keys];

            for (0..HQ) |hq| {
                const hk = hq / gqa;
                const q_base = (hq * S_LEN + s) * D_HEAD;
                var mx: f64 = -std.math.inf(f64);
                for (vis, 0..) |kp, ki| {
                    const k_base = (hk * KV_LEN + kp) * D_HEAD;
                    var dot: f64 = 0.0;
                    for (0..D_HEAD) |d| {
                        dot += @as(f64, qs.bf16ToF32(qh[q_base + d])) * @as(f64, qs.bf16ToF32(kh[k_base + d]));
                    }
                    sc_buf[ki] = dot * @as(f64, SCALE);
                    mx = @max(mx, sc_buf[ki]);
                }
                var z: f64 = 0.0;
                @memset(&ref_o, 0.0);
                for (vis, 0..) |kp, ki| {
                    const p = @exp(sc_buf[ki] - mx);
                    z += p;
                    const v_base = (hk * KV_LEN + kp) * D_HEAD;
                    for (0..D_HEAD) |d| ref_o[d] += p * @as(f64, qs.bf16ToF32(vh[v_base + d]));
                }
                for (0..D_HEAD) |d| {
                    const r = ref_o[d] / z;
                    const ep = @abs(@as(f64, qs.bf16ToF32(op[q_base + d])) - r);
                    if (ep > max_pf_err) max_pf_err = ep;
                    try std.testing.expect(ep <= @max(0.02, 0.02 * @abs(r)));
                }
            }
        }
        std.debug.print("[turbonax gpu-parity-extra attn] QsaGatherPrefill max_err={e:.3} PASS\n", .{max_pf_err});

        // 1b. Strided KV cache slice (`[1, HKV, KV_CAP=128, D_HEAD]` sliced to `KV_LEN=45`, non-contiguous head stride)
        //     MUST be accepted with zero copy and match contiguous `out_prefill` 0-ULP bit-for-bit!
        const KV_CAP: usize = 128;
        const k_cap = try arena.allocTensor(&.{ 1, HKV, KV_CAP, D_HEAD }, .bfloat16);
        const v_cap = try arena.allocTensor(&.{ 1, HKV, KV_CAP, D_HEAD }, .bfloat16);
        const out_strided = try arena.allocTensor(&.{ 1, HQ, S_LEN, D_HEAD }, .bfloat16);
        @memset(k_cap.hostSlice(u16).?, 0x7E00); // poison unused KV_CAP slots with NaN to prove they are never read
        @memset(v_cap.hostSlice(u16).?, 0x7E00);
        for (0..HKV) |hk| {
            const src_off = hk * KV_LEN * D_HEAD;
            const dst_off = hk * KV_CAP * D_HEAD;
            @memcpy(k_cap.hostSlice(u16).?[dst_off .. dst_off + KV_LEN * D_HEAD], kh[src_off .. src_off + KV_LEN * D_HEAD]);
            @memcpy(v_cap.hostSlice(u16).?[dst_off .. dst_off + KV_LEN * D_HEAD], vh[src_off .. src_off + KV_LEN * D_HEAD]);
        }
        var k_strided = k_cap;
        k_strided.shape[2] = @intCast(KV_LEN);
        var v_strided = v_cap;
        v_strided.shape[2] = @intCast(KV_LEN);

        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try attn.bf16.encodeQsaGatherPrefill(ctx.dev, &ctx.pipelines, &enc, .{
                .q = q_t,
                .k = k_strided,
                .v = v_strided,
                .blk_ids = blk_t,
                .out = out_strided,
            }, .{
                .blk_size = BLK_SIZE,
                .q_offset = Q_OFFSET,
                .local_tail = true,
                .scale = SCALE,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const os = out_strided.hostSlice(u16).?;
        for (op, os) |a, b| try std.testing.expectEqual(a, b);
        std.debug.print("[turbonax gpu-parity-extra attn] QsaGatherPrefill strided-KV (KV_CAP={d} -> KV_LEN={d}) 0-ULP==contig PASS\n", .{ KV_CAP, KV_LEN });
    }

    // 2. Served QSA Split-KV Decode (`qsa_gather_decode_partial_bf16` + `qsa_gather_decode_merge_bf16`)
    //    Exact served layout: GQA=8, CH=32, NS=65, D=256, sorted valid block IDs padded with 0x7fffffff.
    {
        try arena.reset();
        const HKV: usize = 2;
        const HQ: usize = HKV * attn.bf16.QSA_GQA_SERVED; // 16
        const D_HEAD: usize = attn.bf16.QSA_MAX_HEAD_DIM; // 256
        const NS: u32 = attn.bf16.QSA_DECODE_MERGE_NS; // 65
        const RATIO: u32 = 4; // divides CH=32
        const K_LEN: usize = 307; // complete=76 blocks, tail_start=304, tail_len=3
        const KB: usize = 64;
        const NSEL: usize = 25; // sel_len=100, L=103 -> splits 0..3 active, 4..64 empty!
        const SCALE: f32 = 1.0 / 16.0;
        const SENTINEL: i32 = 0x7fff_ffff;

        const q_t = try arena.allocTensor(&.{ 1, HQ, 1, D_HEAD }, .bfloat16);
        const k_t = try arena.allocTensor(&.{ 1, HKV, K_LEN, D_HEAD }, .bfloat16);
        const v_t = try arena.allocTensor(&.{ 1, HKV, K_LEN, D_HEAD }, .bfloat16);
        const blocks_t = try arena.allocTensor(&.{KB}, .int32);
        const pacc_t = try arena.allocTensor(&.{ HQ, @intCast(NS), D_HEAD }, .float32);
        const pml_t = try arena.allocTensor(&.{ HQ, @intCast(NS), 2 }, .float32);
        const out_decode = try arena.allocTensor(&.{ 1, HQ, 1, D_HEAD }, .bfloat16);

        fillRandomBf16(q_t.hostSlice(u16).?, 0xE311_0001, 0.5);
        fillRandomBf16(k_t.hostSlice(u16).?, 0xE311_0002, 0.5);
        fillRandomBf16(v_t.hostSlice(u16).?, 0xE311_0003, 0.5);

        const blkh = blocks_t.hostSlice(i32).?;
        for (0..NSEL) |i| blkh[i] = @intCast(i * 3); // 0, 3, 6, ..., 72 (< 76)
        for (NSEL..KB) |i| blkh[i] = SENTINEL;

        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try attn.bf16.encodeQsaGatherDecodePartial(ctx.dev, &ctx.pipelines, &enc, .{
                .q = q_t,
                .k = k_t,
                .v = v_t,
                .blocks = blocks_t,
                .pacc = pacc_t,
                .pml = pml_t,
            }, .{
                .ratio = RATIO,
                .k_len = K_LEN,
                .n_splits = NS,
                .scale = SCALE,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try attn.bf16.encodeQsaGatherDecodeMerge(ctx.dev, &ctx.pipelines, &enc, .{
                .pacc = pacc_t,
                .pml = pml_t,
                .out = out_decode,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const qh = q_t.hostSlice(u16).?;
        const kh = k_t.hostSlice(u16).?;
        const vh = v_t.hostSlice(u16).?;
        const od = out_decode.hostSlice(u16).?;

        const complete: usize = K_LEN / RATIO;
        const tail_start: usize = complete * RATIO;
        const tail_len: usize = K_LEN - tail_start;
        const vis_len: usize = NSEL * RATIO + tail_len;
        const vis = try alloc.alloc(usize, vis_len);
        defer alloc.free(vis);
        var vi: usize = 0;
        for (0..NSEL) |bi| {
            const b_id: usize = @intCast(blkh[bi]);
            for (0..RATIO) |r_in| {
                vis[vi] = b_id * RATIO + r_in;
                vi += 1;
            }
        }
        for (tail_start..K_LEN) |kp| {
            vis[vi] = kp;
            vi += 1;
        }

        const sc_buf = try alloc.alloc(f64, vis_len);
        defer alloc.free(sc_buf);
        var ref_o: [D_HEAD]f64 = undefined;
        var max_dc_err: f64 = 0.0;
        for (0..HQ) |hq| {
            const hk = hq / attn.bf16.QSA_GQA_SERVED;
            const q_base = hq * D_HEAD;
            var mx: f64 = -std.math.inf(f64);
            for (vis, 0..) |kp, ki| {
                const k_base = (hk * K_LEN + kp) * D_HEAD;
                var dot: f64 = 0.0;
                for (0..D_HEAD) |d| {
                    dot += @as(f64, qs.bf16ToF32(qh[q_base + d])) * @as(f64, qs.bf16ToF32(kh[k_base + d]));
                }
                sc_buf[ki] = dot * @as(f64, SCALE);
                mx = @max(mx, sc_buf[ki]);
            }
            var z: f64 = 0.0;
            @memset(&ref_o, 0.0);
            for (vis, 0..) |kp, ki| {
                const p = @exp(sc_buf[ki] - mx);
                z += p;
                const v_base = (hk * K_LEN + kp) * D_HEAD;
                for (0..D_HEAD) |d| ref_o[d] += p * @as(f64, qs.bf16ToF32(vh[v_base + d]));
            }
            for (0..D_HEAD) |d| {
                const r = ref_o[d] / z;
                const ed = @abs(@as(f64, qs.bf16ToF32(od[q_base + d])) - r);
                if (ed > max_dc_err) max_dc_err = ed;
                try std.testing.expect(ed <= @max(0.02, 0.02 * @abs(r)));
            }
        }
        std.debug.print("[turbonax gpu-parity-extra attn] Served QsaDecodeParts+Merge (NS=65, GQA=8, D=256) max_err={e:.3} PASS\n", .{max_dc_err});
    }

    // 3. Served QSA Solo Multi-Q Tree Decode (`qsa_tree_decode_batch_bf16`: NS=40, W=4, GQA=8, D=256)
    //    Subcase A: sparse heterogeneous history blocks (union-dedup path) + branching tree (`tree_mode=1, KB=16`)
    //    Subcase B: dense history + causal chain (`tree_mode=0, KB=0`)
    {
        const HKV: usize = 2;
        const HQ: usize = HKV * attn.bf16.QSA_GQA_SERVED; // 16
        const D_HEAD: usize = attn.bf16.QSA_MAX_HEAD_DIM; // 256
        const NS: usize = attn.bf16.QSA_TREE_DECODE_NS; // 40
        const M_CHUNK: usize = 4;
        const NK_LEN: usize = 4;
        const RATIO: i32 = 4;
        const P0: usize = 130; // hist_complete=32, tail_start_h=128, n_htail=2
        const SCALE: f32 = 1.0 / 16.0;
        const SENTINEL: i32 = 0x7fff_ffff;

        for ([_]struct { tree_mode: i32, kb: usize, seed: u64 }{
            .{ .tree_mode = 1, .kb = 16, .seed = 0xE320_0001 },
            .{ .tree_mode = 0, .kb = 0, .seed = 0xE321_0001 },
        }) |tc| {
            try arena.reset();
            const kb_alloc: usize = if (tc.kb > 0) tc.kb else 1;
            const qb = try arena.allocTensor(&.{ 1, HQ, M_CHUNK, D_HEAD }, .bfloat16);
            const nkb = try arena.allocTensor(&.{ 1, HKV, NK_LEN, D_HEAD }, .bfloat16);
            const nvb = try arena.allocTensor(&.{ 1, HKV, NK_LEN, D_HEAD }, .bfloat16);
            const hk0 = try arena.allocTensor(&.{ 1, HKV, P0, D_HEAD }, .bfloat16);
            const hv0 = try arena.allocTensor(&.{ 1, HKV, P0, D_HEAD }, .bfloat16);
            const blkb = try arena.allocTensor(&.{ M_CHUNK, @intCast(kb_alloc) }, .int32);
            const ancb = try arena.allocTensor(&.{M_CHUNK}, .uint32);
            const metab = try arena.allocTensor(&.{20}, .int32);
            const pacc = try arena.allocTensor(&.{ HQ, M_CHUNK, NS, D_HEAD }, .float32);
            const pml = try arena.allocTensor(&.{ HQ, M_CHUNK, NS, 2 }, .float32);

            fillRandomBf16(qb.hostSlice(u16).?, tc.seed + 0, 0.5);
            fillRandomBf16(nkb.hostSlice(u16).?, tc.seed + 1, 0.5);
            fillRandomBf16(nvb.hostSlice(u16).?, tc.seed + 2, 0.5);
            fillRandomBf16(hk0.hostSlice(u16).?, tc.seed + 3, 0.5);
            fillRandomBf16(hv0.hostSlice(u16).?, tc.seed + 4, 0.5);

            const blkh = blkb.hostSlice(i32).?;
            @memset(blkh, SENTINEL);
            if (tc.kb > 0) {
                // Distinct sorted block lists per query (< hist_complete=32) to exercise union-dedup path!
                const rows = [M_CHUNK][]const i32{
                    &.{ 0, 2, 5, 9, 14, 21, 30 },
                    &.{ 1, 2, 6, 9, 15, 22 },
                    &.{ 0, 3, 5, 11, 14, 25, 31 },
                    &.{ 2, 4, 9, 18, 27 },
                };
                for (0..M_CHUNK) |w| {
                    for (rows[w], 0..) |b_id, j| blkh[w * kb_alloc + j] = b_id;
                }
            }

            // Branching tree masks: q0={0}, q1={0,1}, q2={0,2}, q3={0,1,3}
            const anc_masks = [M_CHUNK]u32{ 0b0001, 0b0011, 0b0101, 0b1011 };
            @memcpy(ancb.hostSlice(u32).?, &anc_masks);

            const mh = metab.hostSlice(i32).?;
            @memset(mh, 0);
            mh[0] = RATIO;
            mh[1] = @bitCast(SCALE);
            mh[2] = @intCast(M_CHUNK);
            mh[3] = @intCast(kb_alloc);
            mh[4] = 1; // n_act
            mh[5] = 0; // chunk_row0
            // Lane 0 metadata at m_off = 8
            mh[8 + 0] = 0; // row_off
            mh[8 + 1] = @intCast(M_CHUNK); // qL
            mh[8 + 2] = @intCast(P0); // p0
            mh[8 + 3] = 0; // nb_blk_limit
            mh[8 + 8] = @intCast(NK_LEN); // nk_len
            mh[8 + 9] = tc.tree_mode; // tree_mode
            mh[8 + 10] = @intCast(tc.kb); // KB

            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try attn.bf16.encodeQsaTreeDecodeBatch(ctx.dev, &ctx.pipelines, &enc, .{
                    .qb = qb,
                    .nkb = nkb,
                    .nvb = nvb,
                    .blkb = blkb,
                    .ancb = ancb,
                    .metab = metab,
                    .hk0 = hk0,
                    .hv0 = hv0,
                    .pacc = pacc,
                    .pml = pml,
                }, .{
                    .hkv = HKV,
                    .m_chunk = M_CHUNK,
                });
                enc.end();
                _ = try cb.commitAndWait();
            }

            // CPU-merge NS=40 log2-base partials and verify against exact f64 SDPA reference
            const qh = qb.hostSlice(u16).?;
            const nkh = nkb.hostSlice(u16).?;
            const nvh = nvb.hostSlice(u16).?;
            const hkh = hk0.hostSlice(u16).?;
            const hvh = hv0.hostSlice(u16).?;
            const pacch = pacc.hostSlice(f32).?;
            const pmlh = pml.hostSlice(f32).?;

            const hist_complete: usize = P0 / @as(usize, @intCast(RATIO));
            const tail_start_h: usize = hist_complete * @as(usize, @intCast(RATIO));
            var max_tree_err: f64 = 0.0;

            for (0..M_CHUNK) |w| {
                // Collect exact visible positions in [0 .. P0 + NK_LEN)
                var vis_pos: [256]usize = undefined;
                var n_vis: usize = 0;
                if (tc.kb == 0) {
                    for (0..P0) |kp| {
                        vis_pos[n_vis] = kp;
                        n_vis += 1;
                    }
                } else {
                    for (0..tc.kb) |bi| {
                        const bid = blkh[w * kb_alloc + bi];
                        if (bid == SENTINEL) break;
                        const kb_start: usize = @as(usize, @intCast(bid)) * @as(usize, @intCast(RATIO));
                        for (0..@as(usize, @intCast(RATIO))) |r_in| {
                            vis_pos[n_vis] = kb_start + r_in;
                            n_vis += 1;
                        }
                    }
                    for (tail_start_h..P0) |kp| {
                        vis_pos[n_vis] = kp;
                        n_vis += 1;
                    }
                }
                if (tc.tree_mode != 0) {
                    const msk = anc_masks[w];
                    for (0..NK_LEN) |u| {
                        if (((msk >> @intCast(u)) & 1) != 0) {
                            vis_pos[n_vis] = P0 + u;
                            n_vis += 1;
                        }
                    }
                } else {
                    for (0..w + 1) |u| {
                        vis_pos[n_vis] = P0 + u;
                        n_vis += 1;
                    }
                }

                for (0..HQ) |hq| {
                    const hk = hq / attn.bf16.QSA_GQA_SERVED;
                    const q_base = (hq * M_CHUNK + w) * D_HEAD;

                    // Merge GPU partials (NS=40, log2-space m_acc)
                    var m_max: f64 = -std.math.inf(f64);
                    for (0..NS) |sp| {
                        const pidx = (hq * M_CHUNK + w) * NS + sp;
                        const ls: f64 = pmlh[pidx * 2 + 1];
                        if (ls > 0.0) m_max = @max(m_max, @as(f64, pmlh[pidx * 2]));
                    }
                    var gpu_z: f64 = 0.0;
                    var gpu_o: [D_HEAD]f64 = @splat(0.0);
                    for (0..NS) |sp| {
                        const pidx = (hq * M_CHUNK + w) * NS + sp;
                        const ls: f64 = pmlh[pidx * 2 + 1];
                        if (ls <= 0.0) continue;
                        const wt = @exp2(@as(f64, pmlh[pidx * 2]) - m_max);
                        gpu_z += wt * ls;
                        for (0..D_HEAD) |d| gpu_o[d] += wt * @as(f64, pacch[pidx * D_HEAD + d]);
                    }
                    try std.testing.expect(gpu_z > 0.0);

                    // Exact f64 reference
                    var scores: [256]f64 = undefined;
                    var mx: f64 = -std.math.inf(f64);
                    for (vis_pos[0..n_vis], 0..) |pos, ki| {
                        const is_new = pos >= P0;
                        const k_slice = if (is_new) nkh else hkh;
                        const k_stride = if (is_new) NK_LEN else P0;
                        const k_off = if (is_new) (pos - P0) else pos;
                        const k_base = (hk * k_stride + k_off) * D_HEAD;
                        var dot: f64 = 0.0;
                        for (0..D_HEAD) |d| {
                            dot += @as(f64, qs.bf16ToF32(qh[q_base + d])) * @as(f64, qs.bf16ToF32(k_slice[k_base + d]));
                        }
                        scores[ki] = dot * @as(f64, SCALE);
                        mx = @max(mx, scores[ki]);
                    }
                    var ref_z: f64 = 0.0;
                    var ref_o: [D_HEAD]f64 = @splat(0.0);
                    for (vis_pos[0..n_vis], 0..) |pos, ki| {
                        const p = @exp(scores[ki] - mx);
                        ref_z += p;
                        const is_new = pos >= P0;
                        const v_slice = if (is_new) nvh else hvh;
                        const v_stride = if (is_new) NK_LEN else P0;
                        const v_off = if (is_new) (pos - P0) else pos;
                        const v_base = (hk * v_stride + v_off) * D_HEAD;
                        for (0..D_HEAD) |d| ref_o[d] += p * @as(f64, qs.bf16ToF32(v_slice[v_base + d]));
                    }

                    for (0..D_HEAD) |d| {
                        const got = gpu_o[d] / gpu_z;
                        const want = ref_o[d] / ref_z;
                        const err = @abs(got - want);
                        if (err > max_tree_err) max_tree_err = err;
                        try std.testing.expect(err <= @max(0.015, 0.015 * @abs(want)));
                    }
                }
            }
            std.debug.print(
                "[turbonax gpu-parity-extra attn] Served QsaTreeDecodeBatch (tree_mode={d}, KB={d}, NS=40) max_err={e:.3} PASS\n",
                .{ tc.tree_mode, tc.kb, max_tree_err },
            );
        }
    }
}

// ============================================================================
// 2. Remaining Qwen4 Model Kernels (`gdn_norm_gate`, `strided_attn_gate_quant`)
// ============================================================================

test "gpu-parity-extra qwen4: remaining model kernels (bf16_gdn_norm_gate, int8_strided_attn_gate_quant)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!requireNaxDevice(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    // 1. Qwen4 BF16 GDN per-head RMSNorm + sigmoid gate (`qwen4_bf16_gdn_norm_gate`)
    {
        try arena.reset();
        const M: usize = 5;
        const HV: usize = 6;
        const HEAD_DIM: usize = 135; // non-multiple of 32 lanes
        const EPS: f32 = 1e-5;

        const y_in = try arena.allocTensor(&.{ M, HV, HEAD_DIM }, .bfloat16);
        const z_in = try arena.allocTensor(&.{ M, HV, HEAD_DIM }, .bfloat16);
        const norm_w = try arena.allocTensor(&.{HEAD_DIM}, .bfloat16);
        const y_out = try arena.allocTensor(&.{ M, HV, HEAD_DIM }, .bfloat16);

        const yh = y_in.hostSlice(u16).?;
        const zh = z_in.hostSlice(u16).?;
        const nwh = norm_w.hostSlice(u16).?;
        fillRandomBf16(yh, 0xE401_0001, 0.7);
        fillRandomBf16(zh, 0xE401_0002, 1.5);
        fillRandomBf16(nwh, 0xE401_0003, 1.2);
        // Zero last (m, h) slice to verify eps stability.
        const zero_off = ((M - 1) * HV + (HV - 1)) * HEAD_DIM;
        @memset(yh[zero_off .. zero_off + HEAD_DIM], 0);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qwen4.bf16.encodeBf16GdnNormGate(ctx.dev, &ctx.pipelines, &enc, .{
            .y_in = y_in,
            .z_in = z_in,
            .norm_w = norm_w,
            .y_out = y_out,
            .eps = EPS,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const yoh = y_out.hostSlice(u16).?;
        var max_err: f64 = 0.0;
        for (0..M) |m| {
            for (0..HV) |h| {
                const off = (m * HV + h) * HEAD_DIM;
                var sum_sq: f64 = 0.0;
                for (0..HEAD_DIM) |d| {
                    const yv = @as(f64, qs.bf16ToF32(yh[off + d]));
                    sum_sq += yv * yv;
                }
                const inv_rms = 1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(HEAD_DIM)) + @as(f64, EPS));
                for (0..HEAD_DIM) |d| {
                    const yv = @as(f64, qs.bf16ToF32(yh[off + d]));
                    const zv = @as(f64, qs.bf16ToF32(zh[off + d]));
                    const nw = @as(f64, qs.bf16ToF32(nwh[d]));
                    const sig = 1.0 / (1.0 + @exp(-zv));
                    const want = (yv * inv_rms * nw) * sig;
                    const got = @as(f64, qs.bf16ToF32(yoh[off + d]));
                    const err = @abs(got - want);
                    if (err > max_err) max_err = err;
                    try std.testing.expect(err <= @max(0.02, 0.02 * @abs(want)));
                }
            }
        }
        for (0..HEAD_DIM) |d| try std.testing.expectEqual(@as(f32, 0.0), qs.bf16ToF32(yoh[zero_off + d]));
        std.debug.print("[turbonax gpu-parity-extra qwen4] Bf16GdnNormGate (5x6x135) max_err={e:.3} PASS\n", .{max_err});
    }

    // 2. Qwen4 INT8 fused strided SDPA Gate*Mul + SplitMix64 + FWHT-256 + B256F Quant (`qwen4_int8_strided_attn_gate_quant`)
    {
        try arena.reset();
        const H: usize = 3;
        const M: usize = 5; // non-multiple of 4 simdgroups
        const HD: usize = 256;
        const Q_STRIDE: usize = H * 512 + 64; // strided q_proj > H * 512
        const FLOOR_S: f32 = 1e-5;

        const attn_out = try arena.allocTensor(&.{ H, M, HD }, .bfloat16);
        const q_proj = try arena.allocTensor(&.{ M, Q_STRIDE }, .bfloat16);
        const q_out = try arena.allocTensor(&.{ M, H * HD }, .int8);
        const s_out = try arena.allocTensor(&.{ H, M }, .float32);

        const ah = attn_out.hostSlice(u16).?;
        const qph = q_proj.hostSlice(u16).?;
        fillRandomBf16(ah, 0xE402_0001, 0.9);
        fillRandomBf16(qph, 0xE402_0002, 1.5);
        // Zero (h=2, m=4) to verify floor_s clamp.
        const zero_a_off = (2 * M + 4) * HD;
        @memset(ah[zero_a_off .. zero_a_off + HD], 0);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qwen4.int8.encodeStridedAttnGateQuant(ctx.dev, &ctx.pipelines, &enc, .{
            .attn_out = attn_out,
            .q_proj = q_proj,
            .q_out = q_out,
            .s_out = s_out,
            .floor_s = FLOOR_S,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const qh = q_out.hostSlice(i8).?;
        const sh = s_out.hostSlice(f32).?;
        var max_deq_err: f64 = 0.0;
        for (0..H) |h| {
            for (0..M) |m| {
                var rot: [256]f64 = undefined;
                var gated_norm_sq: f64 = 0.0;
                for (0..HD) |k_local| {
                    const k_global = h * HD + k_local;
                    const av = @as(f64, qs.bf16ToF32(ah[(h * M + m) * HD + k_local]));
                    const gv = @as(f64, qs.bf16ToF32(qph[m * Q_STRIDE + h * 512 + 256 + k_local]));
                    const sig = 1.0 / (1.0 + @exp(-gv));
                    const prod = av * sig;
                    gated_norm_sq += prod * prod;
                    rot[k_local] = prod * splitmix64SignF64(@intCast(k_global));
                }
                fwht256F64(&rot);
                var rot_norm_sq: f64 = 0.0;
                var amax: f64 = 0.0;
                for (&rot) |rv| {
                    rot_norm_sq += rv * rv;
                    amax = @max(amax, @abs(rv));
                }
                try std.testing.expect(@abs(@sqrt(rot_norm_sq) - @sqrt(gated_norm_sq)) <= 1e-11 * @max(1.0, @sqrt(gated_norm_sq)));

                const scale_ref = @max(amax / 127.0, @as(f64, FLOOR_S));
                const scale_got = @as(f64, sh[h * M + m]);
                try std.testing.expect(@abs(scale_got - scale_ref) <= @max(1e-6, 1e-4 * scale_ref));

                for (0..HD) |k_local| {
                    const k_global = h * HD + k_local;
                    const q_got = qh[m * (H * HD) + k_global];
                    const scaled = rot[k_local] / scale_ref;
                    const q_ref = quantI8RneF64(scaled);
                    if (@abs(@abs(scaled - @floor(scaled)) - 0.5) > 1e-2) {
                        try std.testing.expectEqual(q_ref, q_got);
                    } else {
                        try std.testing.expect(@abs(@as(i32, q_got) - @as(i32, q_ref)) <= 1);
                    }
                    const deq = @as(f64, @floatFromInt(q_got)) * scale_got;
                    const err = @abs(deq - rot[k_local]);
                    if (err > max_deq_err) max_deq_err = err;
                    try std.testing.expect(err <= 0.6 * scale_ref + 1e-4);
                }
            }
        }
        try std.testing.expect(@abs(@as(f64, sh[2 * M + 4]) - @as(f64, FLOOR_S)) <= 1e-9);
        std.debug.print("[turbonax gpu-parity-extra qwen4] StridedAttnGateQuant (H=3, M=5) deq_err={e:.3} PASS\n", .{max_deq_err});
    }
}

const V1_QSA_SERVED_SRC = @embedFile("v1_baselines/v1_qsa_served.metal");

test "turbonax gpu-parity-extra: A1+A3+A6 QsaTreeDecodeBatch qL=2..8 ratio=4 bit-exact vs v1 MAX_W=qL + contract refuses m_chunk>8" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const HKV: usize = 2;
    const HQ: usize = HKV * attn.bf16.QSA_GQA_SERVED; // 16
    const D_HEAD: usize = attn.bf16.QSA_MAX_HEAD_DIM; // 256
    const NS: u32 = attn.bf16.QSA_TREE_DECODE_NS; // 40
    const RATIO: i32 = 4; // A6: served ratio=4
    const P0: usize = 259; // 64 complete blocks (256) + 3 hist tail tokens
    const KB: usize = 32;
    const SCALE: f32 = 1.0 / 16.0;
    const SENTINEL_I32: i32 = 0x7fff_ffff;
    const POISON_A: u32 = 0x3F80_0001; // distinct non-zero f32 sentinel for v1
    const POISON_B: u32 = 0xC000_0001; // distinct non-zero f32 sentinel for v2

    const widths = [_]struct { w: u32, v1_fn: [:0]const u8 }{
        .{ .w = 2, .v1_fn = "v1_qsa_tree_dec_solo_multiq_w2_ns40" },
        .{ .w = 3, .v1_fn = "v1_qsa_tree_dec_solo_multiq_w3_ns40" },
        .{ .w = 4, .v1_fn = "v1_qsa_tree_dec_solo_multiq_w4_ns40" },
        .{ .w = 5, .v1_fn = "v1_qsa_tree_dec_solo_multiq_w5_ns40" },
        .{ .w = 6, .v1_fn = "v1_qsa_tree_dec_solo_multiq_w6_ns40" },
        .{ .w = 7, .v1_fn = "v1_qsa_tree_dec_solo_multiq_w7_ns40" },
        .{ .w = 8, .v1_fn = "v1_qsa_tree_dec_solo_multiq_w8_ns40" },
    };

    for (widths) |cfg_w| {
        try arena.reset();
        const W: usize = cfg_w.w;
        const W_I32: i32 = @intCast(W);
        const NK_LEN: usize = W;

        const qb = try arena.allocTensor(&.{ 1, HQ, W_I32, D_HEAD }, .bfloat16);
        const nkb = try arena.allocTensor(&.{ 1, HKV, W_I32, D_HEAD }, .bfloat16);
        const nvb = try arena.allocTensor(&.{ 1, HKV, W_I32, D_HEAD }, .bfloat16);
        const blkb = try arena.allocTensor(&.{ W_I32, KB }, .int32);
        const ancb = try arena.allocTensor(&.{W_I32}, .uint32);
        const metab = try arena.allocTensor(&.{20}, .int32);
        const hk0 = try arena.allocTensor(&.{ 1, HKV, P0, D_HEAD }, .bfloat16);
        const hv0 = try arena.allocTensor(&.{ 1, HKV, P0, D_HEAD }, .bfloat16);
        const pacc_v1 = try arena.allocTensor(&.{ HQ, W_I32, @intCast(NS), D_HEAD }, .float32);
        const pml_v1 = try arena.allocTensor(&.{ HQ, W_I32, @intCast(NS), 2 }, .float32);
        const pacc_v2 = try arena.allocTensor(&.{ HQ, W_I32, @intCast(NS), D_HEAD }, .float32);
        const pml_v2 = try arena.allocTensor(&.{ HQ, W_I32, @intCast(NS), 2 }, .float32);

        fillRandomBf16(qb.hostSlice(u16).?, 0xA100_0001 + W * 17, 0.5);
        fillRandomBf16(nkb.hostSlice(u16).?, 0xA100_0002 + W * 17, 0.5);
        fillRandomBf16(nvb.hostSlice(u16).?, 0xA100_0003 + W * 17, 0.5);
        fillRandomBf16(hk0.hostSlice(u16).?, 0xA100_0004 + W * 17, 0.5);
        fillRandomBf16(hv0.hostSlice(u16).?, 0xA100_0005 + W * 17, 0.5);

        const bh = blkb.hostSlice(i32).?;
        @memset(bh, SENTINEL_I32);
        for (0..W) |w| {
            // Mix sorted historical blocks (<64) and a new-KV block (64)
            const n_sel: usize = 10 + (w % 4);
            for (0..n_sel) |k| bh[w * KB + k] = @intCast((k * 5 + w) % 64);
            // Simple insertion sort + dedup
            const len: usize = n_sel;
            for (1..len) |i| {
                const key = bh[w * KB + i];
                var j: usize = i;
                while (j > 0 and bh[w * KB + j - 1] > key) : (j -= 1) bh[w * KB + j] = bh[w * KB + j - 1];
                bh[w * KB + j] = key;
            }
            var out_i: usize = 0;
            for (0..len) |i| {
                if (out_i == 0 or bh[w * KB + i] != bh[w * KB + out_i - 1]) {
                    bh[w * KB + out_i] = bh[w * KB + i];
                    out_i += 1;
                }
            }
            for (out_i..KB) |i| bh[w * KB + i] = SENTINEL_I32;
        }

        // Tree ancestor bitmasks (branching speculative tree over 0..W-1)
        const ah = ancb.hostSlice(u32).?;
        for (0..W) |w| {
            var mask: u32 = (@as(u32, 1) << @intCast(w)) | 1;
            if (w >= 2) mask |= (@as(u32, 1) << @intCast(w / 2));
            ah[w] = mask;
        }

        const mh = metab.hostSlice(i32).?;
        @memset(mh, 0);
        mh[0] = RATIO;
        mh[1] = @bitCast(SCALE);
        mh[2] = @intCast(W);
        mh[3] = @intCast(KB);
        mh[4] = 1; // n_act
        mh[5] = 0; // chunk_row0
        mh[6] = @intCast(W);
        mh[8 + 0] = 0; // row_off
        mh[8 + 1] = @intCast(W); // qL
        mh[8 + 2] = @intCast(P0); // p0
        mh[8 + 3] = @intCast((P0 + NK_LEN) / @as(usize, @intCast(RATIO))); // nb_blk_limit
        mh[8 + 8] = @intCast(NK_LEN); // nk_len
        mh[8 + 9] = 1; // tree_mode = 1
        mh[8 + 10] = @intCast(KB); // KB

        @memset(pacc_v1.hostSlice(u32).?, POISON_A);
        @memset(pml_v1.hostSlice(u32).?, POISON_A);
        @memset(pacc_v2.hostSlice(u32).?, POISON_B);
        @memset(pml_v2.hostSlice(u32).?, POISON_B);

        const pso_v1 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = cfg_w.v1_fn,
            .msl_source = V1_QSA_SERVED_SRC,
            .math_mode = .mlx_safe,
        });
        const v1_params: attn.bf16.QsaTreeDecodeBatchParams = .{
            .q_st1 = @intCast(qb.strides[1]),
            .q_st2 = @intCast(qb.strides[2]),
            .q_st3 = @intCast(qb.strides[3]),
            .nk_st1 = @intCast(nkb.strides[1]),
            .nk_st2 = @intCast(nkb.strides[2]),
            .nk_st3 = @intCast(nkb.strides[3]),
            .nv_st1 = @intCast(nvb.strides[1]),
            .nv_st2 = @intCast(nvb.strides[2]),
            .nv_st3 = @intCast(nvb.strides[3]),
            .hk_st1 = @intCast(hk0.strides[1]),
            .hk_st2 = @intCast(hk0.strides[2]),
            .hk_st3 = @intCast(hk0.strides[3]),
            .hv_st1 = @intCast(hv0.strides[1]),
            .hv_st2 = @intCast(hv0.strides[2]),
            .hv_st3 = @intCast(hv0.strides[3]),
        };

        // Run v1 MAX_W=W
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            enc.setPipeline(pso_v1);
            try enc.setTensorReadOnly(qb, 0);
            try enc.setTensorReadOnly(nkb, 1);
            try enc.setTensorReadOnly(nvb, 2);
            try enc.setTensorReadOnly(blkb, 3);
            try enc.setTensorReadOnly(ancb, 4);
            try enc.setTensorReadOnly(metab, 5);
            try enc.setTensorReadOnly(hk0, 6);
            try enc.setTensorReadOnly(hv0, 7);
            try enc.setTensor(pacc_v1, 8);
            try enc.setTensor(pml_v1, 9);
            try enc.setValue(attn.bf16.QsaTreeDecodeBatchParams, &v1_params, 10);
            try enc.dispatchThreadgroups(.{ NS, @intCast(HKV), 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }

        // Run v2 composable KGDAG
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try attn.bf16.encodeQsaTreeDecodeBatch(ctx.dev, &ctx.pipelines, &enc, .{
                .qb = qb,
                .nkb = nkb,
                .nvb = nvb,
                .blkb = blkb,
                .ancb = ancb,
                .metab = metab,
                .hk0 = hk0,
                .hv0 = hv0,
                .pacc = pacc_v2,
                .pml = pml_v2,
            }, .{ .hkv = @intCast(HKV), .m_chunk = cfg_w.w });
            enc.end();
            _ = try cb.commitAndWait();
        }

        // 0-ULP bit-exact check across EVERY float of pacc and pml (catches unwritten sentinels too!)
        const pa1 = pacc_v1.hostSlice(u32).?;
        const pa2 = pacc_v2.hostSlice(u32).?;
        const pm1 = pml_v1.hostSlice(u32).?;
        const pm2 = pml_v2.hostSlice(u32).?;
        var pa_mm: usize = 0;
        for (pa1, pa2) |a, b| {
            if (a != b) pa_mm += 1;
        }
        var pm_mm: usize = 0;
        for (pm1, pm2) |a, b| {
            if (a != b) pm_mm += 1;
        }
        std.debug.print("[A1+A3+A6 tree_decode qL={d} ratio=4] pacc_mismatches={d} pml_mismatches={d}\n", .{ cfg_w.w, pa_mm, pm_mm });
        try std.testing.expectEqual(@as(usize, 0), pa_mm);
        try std.testing.expectEqual(@as(usize, 0), pm_mm);
    }

    // Fail-closed contract check: m_chunk > 8 MUST be refused with error.InvalidShape!
    {
        try arena.reset();
        const W_BAD: usize = 9;
        const qb = try arena.allocTensor(&.{ 1, HQ, W_BAD, D_HEAD }, .bfloat16);
        const nkb = try arena.allocTensor(&.{ 1, HKV, W_BAD, D_HEAD }, .bfloat16);
        const nvb = try arena.allocTensor(&.{ 1, HKV, W_BAD, D_HEAD }, .bfloat16);
        const blkb = try arena.allocTensor(&.{ W_BAD, KB }, .int32);
        const ancb = try arena.allocTensor(&.{W_BAD}, .uint32);
        const metab = try arena.allocTensor(&.{20}, .int32);
        const hk0 = try arena.allocTensor(&.{ 1, HKV, P0, D_HEAD }, .bfloat16);
        const hv0 = try arena.allocTensor(&.{ 1, HKV, P0, D_HEAD }, .bfloat16);
        const pacc = try arena.allocTensor(&.{ HQ, W_BAD, @intCast(NS), D_HEAD }, .float32);
        const pml = try arena.allocTensor(&.{ HQ, W_BAD, @intCast(NS), 2 }, .float32);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const bad_res = attn.bf16.encodeQsaTreeDecodeBatch(ctx.dev, &ctx.pipelines, &enc, .{
            .qb = qb,
            .nkb = nkb,
            .nvb = nvb,
            .blkb = blkb,
            .ancb = ancb,
            .metab = metab,
            .hk0 = hk0,
            .hv0 = hv0,
            .pacc = pacc,
            .pml = pml,
        }, .{ .hkv = @intCast(HKV), .m_chunk = 9 });
        enc.end();
        cb.release();
        try std.testing.expectError(error.InvalidShape, bad_res);
    }
}
