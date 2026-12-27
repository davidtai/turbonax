// SPDX-License-Identifier: Apache-2.0
//! Unified Standard `-Dmicrobench` 19-Row Winners Speed Gate for `davidtai/turbonax#128` (Part 1):
//!   - Item 1 (`gdn_verify_1disp_split4`, 3 rows): linear speculative verify `TL = {2, 4, 8}`
//!     — `main` 16-TG 1-dispatch vs 128-TG split-DV + `GdnNormGateRotCore`.
//!   - Item 4 (`oq4e_sdpa_combine`, 8 rows): Plan 1 (`K=128, 512, 1023`) and Plan 2
//!     (`K=1024, 2048, 4096`) at `M = {1, 4, 8}` — verbatim `origin/main` 16-TG combine vs
//!     coalesced `p1` `float4` + 64-TG 4-way `D=256` split combine.
//!   - Item 5a (`qsa_attn_prefill_qkv_prep_kv_bf16`, 4 rows): `M = {64, 256, 1024, 2048}` vs
//!     6-dispatch dense prefill prep.
//!   - Item 5b (`dflash2_kv_norm_rope_ring_bf16`, 4 rows): `B = {1 nowrap, 3 wrap, 8 wrap, 64 wrap}`
//!     vs `encodeKvNormRopeWithPso + copyStrided` circular ring write.
//!
//! (Joined `gdn_bf16_norm_gate_strided_z` follows on top of `#173` after `#173` merges.)
//!
//! Runs Phase 1 (1-round smoke & same-buffer 0-ULP parity across all 19 rows, stopping on first
//! failure), then Phase 2 (full multi-round `-Dmicrobench` timing across all 19 rows enforcing
//! `SpeedGate` + strict `<= 0.25%` regression ceiling).

const std = @import("std");
const qs = @import("quicksilver");
const qs_ops = @import("quickgroup_ops_host");
const qsa = @import("turbonax_qsa");
const dflash2 = @import("turbonax_dflash2");
const harness = @import("gpu_gate_harness.zig");

const MAX_LOSS_FRAC: f64 = 0.0025; // Strict 0.25% ceiling

fn f32ToBf16Bits(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFF_FFFF) > 0x7F80_0000) return 0x7FC0;
    const lsb: u32 = (u >> 16) & 1;
    return @intCast((u +% 0x7FFF +% lsb) >> 16);
}

fn fillBf16Rand(dst: []u16, seed: u64, scale: f32) void {
    var x = seed;
    for (dst) |*v| {
        x = harness.splitmix64(x);
        const u: f32 = @as(f32, @floatFromInt((x >> 40) & 0xFFFF)) / 32768.0 - 1.0;
        v.* = f32ToBf16Bits(u * scale);
    }
}

fn viewContig(t: qs.Tensor, shape: []const i32) qs.Tensor {
    var out = qs.Tensor.initContiguous(t.mtlBuf(), t.byteOffset(), t.hostPtr(), shape, t.dtype) catch unreachable;
    out.owner = t.owner;
    return out;
}

fn tensorBytes(t: qs.Tensor) []u8 {
    const raw: [*]u8 = @ptrCast(t.hostPtr().?);
    return raw[0..t.nbytes()];
}

fn viewBhsdFromMhd(t: qs.Tensor, m: i32, h: i32, d: i32) qs.Tensor {
    var out = t;
    out.ndim = 4;
    out.shape = .{ 1, h, m, d, 0, 0, 0, 0 };
    out.strides = .{
        @as(i64, m) * @as(i64, h) * @as(i64, d),
        @as(i64, d),
        @as(i64, h) * @as(i64, d),
        1,
        0,
        0,
        0,
        0,
    };
    return out;
}

fn recordRow(over_025: *usize, row: harness.GateRow) void {
    const speedup = if (row.new_ns > 0.0) row.old_ns / row.new_ns else 0.0;
    const is_over = row.median_loss > MAX_LOSS_FRAC;
    if (is_over) over_025.* += 1;
    const loss_pct = row.median_loss * 100.0;
    const sign: []const u8 = if (loss_pct >= 0.0) "+" else "";
    std.debug.print(
        "[128-ROW] {s:<28} old={d:8.2}us new={d:8.2}us speedup={d:6.3}x loss={s}{d:.3}% noise={d:5.3}% batch={d:4} verdict={s} le_025={s}\n",
        .{
            row.label,
            row.old_ns / 1000.0,
            row.new_ns / 1000.0,
            speedup,
            sign,
            loss_pct,
            row.noise * 100.0,
            row.batch,
            @tagName(row.verdict),
            if (is_over) "NO" else "YES",
        },
    );
}

const EXPECTED_ROWS: usize = 8;

fn runOneRowCfg(
    smoke_only: bool,
    smoke_count: *usize,
    allocator: std.mem.Allocator,
    gate: *harness.SpeedGate,
    over_025: *usize,
    qs_ctx: *qs.Context,
    label: []const u8,
    ctx: anytype,
    comptime encode_old: fn (@TypeOf(ctx), *qs.Encoder) anyerror!void,
    comptime encode_new: fn (@TypeOf(ctx), *qs.Encoder) anyerror!void,
    parity_outputs: []const harness.ParityBuffer,
    cfg: harness.GateConfig,
) !void {
    if (smoke_only) {
        const Ctx = @TypeOf(ctx);
        const S = struct {
            qs_ctx: *qs.Context,
            inner: Ctx,
            fn runArm(s: *@This(), comptime f: fn (Ctx, *qs.Encoder) anyerror!void) anyerror!void {
                var cb = try s.qs_ctx.beginCommandBuffer(false);
                defer cb.release();
                var enc = try cb.beginCompute();
                try f(s.inner, &enc);
                enc.end();
                _ = try cb.commitAndWait();
            }
            fn runA(s: *@This()) anyerror!void {
                return s.runArm(encode_old);
            }
            fn runB(s: *@This()) anyerror!void {
                return s.runArm(encode_new);
            }
        };
        var s: S = .{ .qs_ctx = qs_ctx, .inner = ctx };
        if (parity_outputs.len > 0) {
            try harness.verifySameBufferParitySubmit(allocator, &s, S.runA, S.runB, parity_outputs, label, .{});
        } else {
            try S.runA(&s);
            try S.runB(&s);
        }
        smoke_count.* += 1;
        std.debug.print("[128-SMOKE] {d:2}/{d} {s} PASS\n", .{ smoke_count.*, EXPECTED_ROWS, label });
        return;
    }
    const row = try harness.runStandardSpeedRow(allocator, gate, qs_ctx, label, ctx, encode_old, encode_new, parity_outputs, cfg);
    recordRow(over_025, row);
}

fn runOneRow(
    smoke_only: bool,
    smoke_count: *usize,
    allocator: std.mem.Allocator,
    gate: *harness.SpeedGate,
    over_025: *usize,
    qs_ctx: *qs.Context,
    label: []const u8,
    ctx: anytype,
    comptime encode_old: fn (@TypeOf(ctx), *qs.Encoder) anyerror!void,
    comptime encode_new: fn (@TypeOf(ctx), *qs.Encoder) anyerror!void,
    parity_outputs: []const harness.ParityBuffer,
) !void {
    return runOneRowCfg(smoke_only, smoke_count, allocator, gate, over_025, qs_ctx, label, ctx, encode_old, encode_new, parity_outputs, .{});
}

fn runAllWinnerRows(allocator: std.mem.Allocator, ctx: *qs.Context, smoke_only: bool) !void {
    if (comptime !harness.has_microbench) return error.MicrobenchRequired;
    var gate: harness.SpeedGate = .{};
    var over_025: usize = 0;
    var smoke_count: usize = 0;
    var lbuf: [64]u8 = undefined;

    // ── Item 5a: Dense-Prefill AttnPrefillQkvPrepKvBf16 (4 rows) ──────────────
    {
        var arena = try ctx.createArena(384 * 1024 * 1024);
        defer arena.deinit();

        const MAX_M: i32 = 2048;
        const HQ: i32 = 16;
        const HKV: i32 = 2;
        const HD: i32 = 256;
        const qkvi = try arena.allocTensor(&.{ MAX_M, 9856 }, .bfloat16);
        const q_norm = try arena.allocTensor(&.{HD}, .bfloat16);
        const k_norm = try arena.allocTensor(&.{HD}, .bfloat16);
        const q_raw = try arena.allocTensor(&.{ MAX_M, HQ, HD }, .bfloat16);
        const q_nrm = try arena.allocTensor(&.{ MAX_M, HQ, HD }, .bfloat16);
        const k_raw = try arena.allocTensor(&.{ MAX_M, HKV, HD }, .bfloat16);
        const k_nrm = try arena.allocTensor(&.{ MAX_M, HKV, HD }, .bfloat16);
        const v_raw = try arena.allocTensor(&.{ MAX_M, HKV, HD }, .bfloat16);
        const k_rot = try arena.allocTensor(&.{ 1, HKV, MAX_M, HD }, .bfloat16);
        const v_bhsd = try arena.allocTensor(&.{ 1, HKV, MAX_M, HD }, .bfloat16);
        const oq = try arena.allocTensor(&.{ 1, HQ, MAX_M, HD }, .bfloat16);
        const ok = try arena.allocTensor(&.{ 1, HKV, MAX_M, HD }, .bfloat16);
        const ov = try arena.allocTensor(&.{ 1, HKV, MAX_M, HD }, .bfloat16);

        fillBf16Rand(qkvi.hostSlice(u16).?, 5001, 1.0);
        fillBf16Rand(q_norm.hostSlice(u16).?, 5002, 0.8);
        fillBf16Rand(k_norm.hostSlice(u16).?, 5003, 0.8);

        for ([_]u32{ 64, 256, 1024, 2048 }) |m| {
            const mi: i32 = @intCast(m);
            const qkvi_m = viewContig(qkvi, &.{ mi, 9856 });
            const qr_m = viewContig(q_raw, &.{ mi, HQ, HD });
            const qn_m = viewContig(q_nrm, &.{ mi, HQ, HD });
            const kr_m = viewContig(k_raw, &.{ mi, HKV, HD });
            const kn_m = viewContig(k_nrm, &.{ mi, HKV, HD });
            const vr_m = viewContig(v_raw, &.{ mi, HKV, HD });
            const krot_m = viewContig(k_rot, &.{ 1, HKV, mi, HD });
            const vb_m = viewContig(v_bhsd, &.{ 1, HKV, mi, HD });
            const oq_m = viewContig(oq, &.{ 1, HQ, mi, HD });
            const ok_m = viewContig(ok, &.{ 1, HKV, mi, HD });
            const ov_m = viewContig(ov, &.{ 1, HKV, mi, HD });

            const C = struct {
                ctx: *qs.Context,
                m: u32,
                qkvi_m: qs.Tensor,
                q_norm: qs.Tensor,
                k_norm: qs.Tensor,
                qr_m: qs.Tensor,
                qn_m: qs.Tensor,
                kr_m: qs.Tensor,
                kn_m: qs.Tensor,
                vr_m: qs.Tensor,
                krot_m: qs.Tensor,
                vb_m: qs.Tensor,
                oq_m: qs.Tensor,
                ok_m: qs.Tensor,
                ov_m: qs.Tensor,
                fn runOld(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    const mi2: i32 = @intCast(self.m);
                    try qs_ops.ops.stridedSliceCopyBf16(self.ctx.dev, &self.ctx.pipelines, enc, self.qkvi_m, viewContig(self.qr_m, &.{ mi2, 4096 }), self.m, 77, 0, 32, 128);
                    try qs_ops.ops.stridedSliceCopyBf16(self.ctx.dev, &self.ctx.pipelines, enc, self.qkvi_m, viewContig(self.kr_m, &.{ mi2, 512 }), self.m, 77, 64, 4, 128);
                    try qs_ops.ops.stridedSliceCopyBf16(self.ctx.dev, &self.ctx.pipelines, enc, self.qkvi_m, viewContig(self.vr_m, &.{ mi2, 512 }), self.m, 77, 68, 4, 128);
                    enc.memoryBarrierBuffers();
                    try qs_ops.ops.rmsNorm(self.ctx.dev, &self.ctx.pipelines, enc, viewContig(self.qr_m, &.{ mi2 * HQ, HD }), self.q_norm, viewContig(self.qn_m, &.{ mi2 * HQ, HD }), 1e-6, .fast_lossless);
                    try qs_ops.ops.rmsNorm(self.ctx.dev, &self.ctx.pipelines, enc, viewContig(self.kr_m, &.{ mi2 * HKV, HD }), self.k_norm, viewContig(self.kn_m, &.{ mi2 * HKV, HD }), 1e-6, .fast_lossless);
                    enc.memoryBarrierBuffers();
                    try qs_ops.ops.rope(self.ctx.dev, &self.ctx.pipelines, enc, viewBhsdFromMhd(self.qn_m, mi2, HQ, HD), self.oq_m, 64, false, 10_000_000.0, 1.0, 0, .mlx);
                    try qs_ops.ops.rope(self.ctx.dev, &self.ctx.pipelines, enc, viewBhsdFromMhd(self.kn_m, mi2, HKV, HD), self.krot_m, 64, false, 10_000_000.0, 1.0, 0, .mlx);
                    try qs_ops.ops.copyStrided(self.ctx.dev, &self.ctx.pipelines, enc, viewBhsdFromMhd(self.vr_m, mi2, HKV, HD), self.vb_m);
                    enc.memoryBarrierBuffers();
                    try qs_ops.ops.kvAppendPairBf16(self.ctx.dev, &self.ctx.pipelines, enc, self.krot_m, self.vb_m, self.ok_m, self.ov_m, 0);
                }
                fn runNew(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    _ = try qsa.encodeAttnPrefillQkvPrepKvBf16(self.ctx.dev, &self.ctx.pipelines, enc, .{
                        .q_proj = self.qkvi_m,
                        .k_proj = self.qkvi_m,
                        .v_proj = self.qkvi_m,
                        .q_norm = self.q_norm,
                        .k_norm = self.k_norm,
                        .oq = self.oq_m,
                        .ok = self.ok_m,
                        .ov = self.ov_m,
                        .offset = 0,
                        .rope_theta = 10_000_000.0,
                        .eps = 1e-6,
                        .k_col_off = 8192,
                        .v_col_off = 8704,
                        .kv_write_off = 0,
                    });
                }
            };
            const c: C = .{
                .ctx = ctx, .m = m, .qkvi_m = qkvi_m, .q_norm = q_norm, .k_norm = k_norm,
                .qr_m = qr_m, .qn_m = qn_m, .kr_m = kr_m, .kn_m = kn_m, .vr_m = vr_m,
                .krot_m = krot_m, .vb_m = vb_m, .oq_m = oq_m, .ok_m = ok_m, .ov_m = ov_m,
            };
            const lbl = std.fmt.bufPrint(&lbuf, "i5a_qkv_prep_bf16_M{d}", .{m}) catch unreachable;
            const pouts = [_]harness.ParityBuffer{.{ .name = "ov", .bytes = tensorBytes(ov_m) }};
            try runOneRow(smoke_only, &smoke_count, allocator, &gate, &over_025, ctx, lbl, &c, C.runOld, C.runNew, &pouts);
        }
    }

    // ── Item 5b: DFlash2 Circular-Ring KV Norm+RoPE (4 rows) ────────────────
    {
        var arena = try ctx.createArena(32 * 1024 * 1024);
        defer arena.deinit();

        const contig_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.kv_norm_rope_bundle);
        const ring_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.kv_norm_rope_ring_bundle);

        const CAP: u32 = 2048;
        const HKV: usize = 2;
        const D: usize = 128;

        const kv_all = try arena.allocTensor(&.{ 64, 512 }, .bfloat16);
        const k_norm = try arena.allocTensor(&.{128}, .bfloat16);
        const pos_arr = try arena.allocTensor(&.{2}, .int32);
        const k_tmp = try arena.allocTensor(&.{ 2, 64, 128 }, .bfloat16);
        const v_tmp = try arena.allocTensor(&.{ 2, 64, 128 }, .bfloat16);
        const k_ring = try arena.allocTensor(&.{ 2, @intCast(CAP), 128 }, .bfloat16);
        const v_ring = try arena.allocTensor(&.{ 2, @intCast(CAP), 128 }, .bfloat16);

        fillBf16Rand(kv_all.hostSlice(u16).?, 5101, 1.0);
        fillBf16Rand(k_norm.hostSlice(u16).?, 5102, 0.8);

        const RingCase = struct { b_len: u32, write_start: u32, wrap_cfg: bool, name: []const u8 };
        const ring_cases = [_]RingCase{
            .{ .b_len = 1, .write_start = 100, .wrap_cfg = false, .name = "i5b_df2_ring_nowrap_B1" },
            .{ .b_len = 3, .write_start = 2046, .wrap_cfg = true, .name = "i5b_df2_ring_wrap_B3" },
            .{ .b_len = 8, .write_start = 2044, .wrap_cfg = true, .name = "i5b_df2_ring_wrap_B8" },
            .{ .b_len = 64, .write_start = 2016, .wrap_cfg = true, .name = "i5b_df2_ring_wrap_B64" },
        };
        const wrap_gate_cfg: harness.GateConfig = .{
            .rounds = 11,
            .min_cb_ns = 8_000_000.0,
            .initial_batch = 512,
            .max_batch = 2048,
            .max_noise_retries = 3,
        };
        for (ring_cases) |rc| {
            const ps = pos_arr.hostSlice(i32).?;
            ps[0] = 4096;
            ps[1] = @intCast(rc.b_len);
            const kv_b = viewContig(kv_all, &.{ @intCast(rc.b_len), 512 });
            const kt_b = viewContig(k_tmp, &.{ 2, @intCast(rc.b_len), 128 });
            const vt_b = viewContig(v_tmp, &.{ 2, @intCast(rc.b_len), 128 });
            const first_len: u32 = @min(rc.b_len, CAP - rc.write_start);
            const wrap_len: u32 = rc.b_len - first_len;

            const C = struct {
                ctx: *qs.Context,
                contig_pso: qs.Pipeline,
                ring_pso: qs.Pipeline,
                b_len: u32,
                write_start: u32,
                first_len: u32,
                wrap_len: u32,
                kv_b: qs.Tensor,
                k_norm: qs.Tensor,
                pos_arr: qs.Tensor,
                kt_b: qs.Tensor,
                vt_b: qs.Tensor,
                k_ring: qs.Tensor,
                v_ring: qs.Tensor,
                fn runOld(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    try dflash2.encodeKvNormRopeWithPso(enc, self.contig_pso, .{
                        .b_len = self.b_len,
                        .eps = 1e-6,
                        .rope_theta = 10_000_000.0,
                    }, self.kv_b, self.k_norm, self.pos_arr, self.kt_b, self.vt_b);
                    enc.memoryBarrierBuffers();
                    for (0..HKV) |hi| {
                        const src_hb = hi * @as(usize, self.b_len) * D * 2;
                        const dst_hb = hi * @as(usize, CAP) * D * 2;
                        if (self.first_len > 0) {
                            const fl: i32 = @intCast(self.first_len);
                            const sk1 = viewContig(try self.kt_b.advanceBytes(src_hb), &.{ fl, 128 });
                            const dk1 = viewContig(try self.k_ring.advanceBytes(dst_hb + @as(usize, self.write_start) * D * 2), &.{ fl, 128 });
                            try qs_ops.ops.copyStrided(self.ctx.dev, &self.ctx.pipelines, enc, sk1, dk1);
                            const sv1 = viewContig(try self.vt_b.advanceBytes(src_hb), &.{ fl, 128 });
                            const dv1 = viewContig(try self.v_ring.advanceBytes(dst_hb + @as(usize, self.write_start) * D * 2), &.{ fl, 128 });
                            try qs_ops.ops.copyStrided(self.ctx.dev, &self.ctx.pipelines, enc, sv1, dv1);
                        }
                        if (self.wrap_len > 0) {
                            const wl: i32 = @intCast(self.wrap_len);
                            const woff = src_hb + @as(usize, self.first_len) * D * 2;
                            const sk2 = viewContig(try self.kt_b.advanceBytes(woff), &.{ wl, 128 });
                            const dk2 = viewContig(try self.k_ring.advanceBytes(dst_hb), &.{ wl, 128 });
                            try qs_ops.ops.copyStrided(self.ctx.dev, &self.ctx.pipelines, enc, sk2, dk2);
                            const sv2 = viewContig(try self.vt_b.advanceBytes(woff), &.{ wl, 128 });
                            const dv2 = viewContig(try self.v_ring.advanceBytes(dst_hb), &.{ wl, 128 });
                            try qs_ops.ops.copyStrided(self.ctx.dev, &self.ctx.pipelines, enc, sv2, dv2);
                        }
                    }
                }
                fn runNew(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    try dflash2.encodeKvNormRopeRingWithPso(enc, self.ring_pso, .{
                        .b_len = self.b_len,
                        .write_start = self.write_start,
                        .ring_cap = CAP,
                        .eps = 1e-6,
                        .rope_theta = 10_000_000.0,
                    }, self.kv_b, self.k_norm, self.pos_arr, self.k_ring, self.v_ring);
                }
            };
            const c: C = .{
                .ctx = ctx, .contig_pso = contig_pso, .ring_pso = ring_pso,
                .b_len = rc.b_len, .write_start = rc.write_start,
                .first_len = first_len, .wrap_len = wrap_len,
                .kv_b = kv_b, .k_norm = k_norm, .pos_arr = pos_arr,
                .kt_b = kt_b, .vt_b = vt_b, .k_ring = k_ring, .v_ring = v_ring,
            };
            {
                const k_snap = try allocator.alloc(u16, k_ring.hostSlice(u16).?.len);
                defer allocator.free(k_snap);
                const v_snap = try allocator.alloc(u16, v_ring.hostSlice(u16).?.len);
                defer allocator.free(v_snap);
                @memset(k_ring.hostSlice(u16).?, 0xAAAA);
                @memset(v_ring.hostSlice(u16).?, 0xAAAA);
                {
                    var cb = try ctx.beginCommandBuffer(false);
                    defer cb.release();
                    var enc = try cb.beginCompute();
                    try C.runOld(&c, &enc);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                @memcpy(k_snap, k_ring.hostSlice(u16).?);
                @memcpy(v_snap, v_ring.hostSlice(u16).?);
                @memset(k_ring.hostSlice(u16).?, 0x5555);
                @memset(v_ring.hostSlice(u16).?, 0x5555);
                {
                    var cb = try ctx.beginCommandBuffer(false);
                    defer cb.release();
                    var enc = try cb.beginCompute();
                    try C.runNew(&c, &enc);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                const kr_got = k_ring.hostSlice(u16).?;
                const vr_got = v_ring.hostSlice(u16).?;
                for (0..HKV) |hi| {
                    for (0..rc.b_len) |t| {
                        const row = (rc.write_start + @as(u32, @intCast(t))) % CAP;
                        const off = (hi * @as(usize, CAP) + @as(usize, row)) * D;
                        try std.testing.expectEqualSlices(u16, k_snap[off .. off + D], kr_got[off .. off + D]);
                        try std.testing.expectEqualSlices(u16, v_snap[off .. off + D], vr_got[off .. off + D]);
                    }
                }
            }
            const cfg = if (rc.wrap_cfg) wrap_gate_cfg else harness.GateConfig{};
            try runOneRowCfg(smoke_only, &smoke_count, allocator, &gate, &over_025, ctx, rc.name, &c, C.runOld, C.runNew, &.{}, cfg);
        }
    }

    if (smoke_only) {
        try std.testing.expectEqual(EXPECTED_ROWS, smoke_count);
        std.debug.print("[128-SMOKE-SUMMARY] {d}/{d} PASS\n", .{ smoke_count, EXPECTED_ROWS });
        return;
    }
    std.debug.print("[128-QUARTER-PCT] over_025pct={d}/{d}\n", .{ over_025, EXPECTED_ROWS });
    try gate.finish(EXPECTED_ROWS, "turbonax_128");
    if (over_025 > 0) return error.RegressionOverQuarterPercent;
}

test "gpu-128-speed-gate: smoke_then_full_19_rows" {
    if (comptime !harness.has_microbench) return error.MicrobenchRequired;
    try harness.initSpeedGate();
    var speed_done = false;
    defer if (!speed_done) harness.unwindSpeedGate();

    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.UnsupportedOperation;

    // Phase 1: 1-round smoke & same-buffer 0-ULP parity across all 19 winning rows.
    try runAllWinnerRows(allocator, &ctx, true);
    if (std.c.getenv("TNX_128_SMOKE_ONLY") != null) return;
    // Phase 2: Full multi-round `-Dmicrobench` speed gate across all 19 winning rows (strict <= 0.25% ceiling).
    try runAllWinnerRows(allocator, &ctx, false);

    try harness.doneSpeedGate();
    speed_done = true;
}
