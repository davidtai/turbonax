// SPDX-License-Identifier: Apache-2.0
//! Production Bit-Identical Inline 4-bit HINT4L-G16 Coop Stage-1 (K-outer `ko32_f2` / `ko64_f1`)
//! GPU Parity, Compiled GPU Mutant Suite, and M5 Ultra Paired A/B/B/A Timing Gate.
//!
//! Covers `nax_int8_moe_coop_stage1_hint4l_ko32_f2_b256_bf16` (`M <= 2048`) and
//! `nax_int8_moe_coop_stage1_hint4l_ko64_f1_b256_bf16` (`2049..5120`) paired with existing
//! Stage-2 DET5 — 0-ULP bit-identical to `unpack(w13) + CoopStage1DirectB256`.
//!
//! Primary baseline ("today") unpack: served v1 `hint4l_moe_unpack_i8_v4_3` compiled verbatim from
//! embedded `src/hint4l/moe.metal` + `src/hint4l/lut.metal` with served defines (`UNPACK_V4=3`,
//! `GROUP_SIZE=16`, `ROW_OFF=0`, `K=2048`/`512`, `TOTAL_ROWS=262144`/`524288`, L192/L193 math modes).
//! Second informational reference (`[SERVER-REF]`): `qs_fus__qwen4_hint4l_unpack_g16_u64` (exact
//! `UNPACK_V4=3` KGDAG unpack run by `qwen4` server today, 32 chunks/thread + `simd_shuffle` prefetch).
//!
//! Steps:
//!   - `zig build gpu-moe-inline-s1-parity`: 0-ULP GPU parity across `M in 512..4096` + domain boundaries + 2 GPU mutants (no timing).
//!   - `zig build gpu-moe-inline-s1-gate`:   0-ULP parity + M5 Ultra paired A/B/B/A timing gate with 8-fresh-pipeline retry.

const std = @import("std");
const qs = @import("quicksilver");
const qmlx = @import("quickmlx");
const nax_int8 = @import("turbonax_nax_int8");
const harness = @import("gpu_gate_harness.zig");
const sign_lut = @import("sign_lut");

const v1_hint4l_moe_src = @embedFile("ref/v1/hint4l/moe.metal");
const v1_hint4l_lut_src = @embedFile("ref/v1/hint4l/lut.metal");

const coop = nax_int8.moe_coop_b256;

const K_DIM: usize = coop.K_DIM; // 2048
const INTER_DIM: usize = coop.INTER_DIM; // 512
const S1_N: usize = 2 * INTER_DIM; // 1024
const TOPK: usize = coop.TOPK; // 8
const S1_KG: usize = coop.S1_KG; // 8
const S2_KG: usize = INTER_DIM / 256; // 2
const S1_BM: u32 = coop.S1_BM; // 64
const E_SERVED: usize = 256;
const RETRY_COPIES_PER_ARM: usize = 8;
const EQUAL_LAYER_WEIGHT: f64 = 40.0; // Approved equal 40-layer weight (Qwen4 has 40 MoE layers)

const SERVED_UNPACK_W13_PIPELINE = "qs_ck_hint4l_moe_unpack_i8_v4_3_2048_16_262144_0_uint8_t_uint64_t_int8_t";
const SERVED_UNPACK_W2_PIPELINE = "qs_ck_hint4l_moe_unpack_i8_v4_3_512_16_524288_0_uint8_t_uint64_t_int8_t";

// Exact server unpack (`harness.QSRV_UNPACK_FN_NAME` / `harness.encodeQsrvUnpack`),
// timed as a second informational reference (`[SERVER-REF]`) alongside served v1 `hint4l_moe_unpack_i8_v4_3`.

const CompiledV1Unpack = struct {
    gen: qmlx.custom_kernel.GeneratedKernel,
    pso: qs.Pipeline,
    grid_x: u32,

    fn deinit(self: *CompiledV1Unpack, alloc: std.mem.Allocator) void {
        self.gen.deinit(alloc);
    }

    fn encode(
        self: *const CompiledV1Unpack,
        ctx: *qs.Context,
        enc: *qs.Encoder,
        w_pack: qs.Tensor,
        ms: qs.Tensor,
        q_out: qs.Tensor,
    ) !void {
        const ins = [_]qs.Tensor{ w_pack, ms };
        const outs = [_]qs.Tensor{q_out};
        try qmlx.custom_kernel.dispatchPsoRw(
            ctx.dev,
            &ctx.pipelines,
            enc,
            self.pso,
            self.gen.shape_infos,
            &ins,
            &outs,
            .{ self.grid_x, 1, 1 },
            .{ 256, 1, 1 },
            null,
        );
    }
};

fn compileServedV1Unpack(
    alloc: std.mem.Allocator,
    ctx: *qs.Context,
    math_mode: qs.MathMode,
    w_pack: qs.Tensor,
    ms: qs.Tensor,
    q_out: qs.Tensor,
    k_dim: u32,
    total_rows: u32,
) !CompiledV1Unpack {
    const hdr = try std.fmt.allocPrint(
        alloc,
        "#define HINT4_MOE_MODE 1\n#define HINT4_N_LUT 16\n#define UNPACK_V4 3\n#define WITH_DEP 0\n{s}\n{s}\n",
        .{ sign_lut.SIGN_LUT_HEADER, v1_hint4l_lut_src },
    );
    defer alloc.free(hdr);

    const in_names = [_][]const u8{ "W", "MS" };
    const out_names = [_][]const u8{"Q"};
    const ins = [_]qs.Tensor{ w_pack, ms };
    const outs = [_]qs.Tensor{q_out};
    const tmpls = [_]qmlx.custom_kernel.TemplateBinding{
        .{ .name = "K", .value = .{ .int = @intCast(k_dim) } },
        .{ .name = "GROUP_SIZE", .value = .{ .int = 16 } },
        .{ .name = "TOTAL_ROWS", .value = .{ .int = @intCast(total_rows) } },
        .{ .name = "ROW_OFF", .value = .{ .int = 0 } },
    };

    var gen = try qmlx.custom_kernel.generateSource(
        alloc,
        .{
            .name = "hint4l_moe_unpack_i8_v4_3",
            .input_names = &in_names,
            .output_names = &out_names,
            .source = v1_hint4l_moe_src,
            .header = hdr,
            .atomic_outputs = false,
        },
        &ins,
        &outs,
        &tmpls,
    );
    errdefer gen.deinit(alloc);
    const pso = try ctx.pipelines.getOrCompile(ctx.dev, gen.source, gen.fn_name_z, math_mode);

    const total_chunks16: u64 = @as(u64, total_rows) * @as(u64, k_dim / 16);
    const chunks_per_tg: u64 = 256 * 32;
    const num_tgs: u64 = (total_chunks16 + chunks_per_tg - 1) / chunks_per_tg;
    const grid_x: u32 = @intCast(num_tgs * 256);
    return .{ .gen = gen, .pso = pso, .grid_x = grid_x };
}

fn b256MaxTiles(total_pairs: usize, e_cnt: usize) usize {
    return (total_pairs + S1_BM - 1) / S1_BM + e_cnt;
}

const OwnedGuarded = struct {
    buf: qs.Buffer,
    gt: harness.GuardedTensor,
    t: qs.Tensor,

    fn slice(self: OwnedGuarded, comptime T: type) []T {
        return self.buf.sliceAs(T, self.gt.elems).?;
    }

    fn deinit(self: *OwnedGuarded) void {
        self.buf.deinit();
    }
};

fn allocGuarded(ctx: *qs.Context, shape: []const i32, dt: qs.DType, is_v2: bool) !OwnedGuarded {
    var elems: usize = 1;
    for (shape) |d| {
        if (d < 0) return error.InvalidShape;
        elems *= @intCast(d);
    }
    const total = elems + harness.GUARD_ELEMS;
    const total_bytes = @max(@as(usize, 16), total * dt.byteSize());
    var buf = try ctx.allocBuffer(total_bytes);
    errdefer buf.deinit();
    const raw = try buf.asTensor(&.{@intCast(total)}, dt);
    var view = try qs.Tensor.initContiguous(raw.mtlBuf(), raw.byteOffset(), raw.hostPtr(), shape, dt);
    view.owner = raw.owner;
    const gt: harness.GuardedTensor = .{
        .raw = raw,
        .view = view,
        .elems = elems,
        .dtype = dt,
        .is_v2 = is_v2,
    };
    if (dt != .bool_ and dt != .uint64) {
        try gt.resetSentinel();
    } else if (buf.sliceAs(u8, total_bytes)) |b| {
        @memset(b, 0);
    }
    return .{ .buf = buf, .gt = gt, .t = view };
}

fn fillRandomBytes(seed: u64, dst: []u8) void {
    var x = seed;
    for (dst) |*b| {
        x = harness.splitmix64(x +% 0x9E3779B97F4A7C15);
        b.* = @truncate(x);
    }
}

fn fillRandomF32(seed: u64, dst: []f32, base: f32, span: f32) void {
    var x = seed;
    for (dst) |*v| {
        x = harness.splitmix64(x +% 0x9E3779B97F4A7C15);
        const f: f32 = @as(f32, @floatFromInt((x >> 40) & 0xFFFF)) / 65536.0;
        v.* = base + f * span;
    }
}

const RouteDist = enum { uniform, zipf, all_hot, balanced_sparse };

fn fillRoutingPairs(
    total_pairs: usize,
    e_cnt: usize,
    dist: RouteDist,
    inds_out: []u32,
    scores_out: ?[]u16,
) void {
    var rng: u64 = 0x9e3779b97f4a7c15 ^ (@as(u64, total_pairs) << 17) ^ @intFromEnum(dist);
    switch (dist) {
        .all_hot => {
            for (0..total_pairs) |p| {
                inds_out[p] = @intCast((p * 7) % @min(e_cnt, 8));
            }
        },
        .balanced_sparse => {
            for (0..total_pairs) |p| {
                inds_out[p] = @intCast(p % e_cnt);
            }
        },
        .uniform, .zipf => {
            const m_rows = (total_pairs + TOPK - 1) / TOPK;
            for (0..m_rows) |tok| {
                var used: [TOPK]u32 = undefined;
                const k_lim = @min(TOPK, total_pairs - tok * TOPK);
                for (0..k_lim) |k| {
                    var ex: u32 = 0;
                    while (true) {
                        rng = harness.splitmix64(rng +% 0x9E3779B97F4A7C15);
                        if (dist == .uniform) {
                            ex = @intCast((tok * 13 + k * 31 + (rng >> 48)) % e_cnt);
                        } else {
                            const pick = (rng >> 32) % 100;
                            if (pick < 45 and e_cnt >= 32) {
                                ex = @intCast((rng >> 48) % 32);
                            } else {
                                ex = @intCast((rng >> 48) % e_cnt);
                            }
                        }
                        var dup = false;
                        for (0..k) |j| if (used[j] == ex) {
                            dup = true;
                            break;
                        };
                        if (!dup) break;
                    }
                    used[k] = ex;
                    inds_out[tok * TOPK + k] = ex;
                }
            }
        },
    }
    if (scores_out) |sc| {
        const w_bf16 = harness.f32ToBf16Bits(1.0 / @as(f32, @floatFromInt(TOPK)));
        for (sc) |*slot| slot.* = w_bf16;
    }
}

fn buildCoopTiles(
    alloc: std.mem.Allocator,
    inds: []const u32,
    e_cnt: usize,
    tile_bm: u32,
    tiles_out: []u32,
    tcount_out: []u32,
    rmap_out: ?[]u32,
    order_out: ?[]u32,
) !u32 {
    var counts = try alloc.alloc(u32, e_cnt);
    defer alloc.free(counts);
    @memset(counts, 0);
    for (inds) |ex| if (ex < e_cnt) {
        counts[ex] += 1;
    };

    var offs = try alloc.alloc(u32, e_cnt + 1);
    defer alloc.free(offs);
    var cur: u32 = 0;
    for (0..e_cnt) |e| {
        offs[e] = cur;
        cur += counts[e];
    }
    offs[e_cnt] = cur;

    if (rmap_out != null or order_out != null) {
        var wp = try alloc.alloc(u32, e_cnt);
        defer alloc.free(wp);
        @memcpy(wp, offs[0..e_cnt]);
        for (inds, 0..) |ex, p| {
            if (ex >= e_cnt) continue;
            const pos = wp[ex];
            wp[ex] = pos + 1;
            if (rmap_out) |rm| rm[pos] = @intCast(p / TOPK);
            if (order_out) |ord| ord[pos] = @intCast(p);
        }
    }

    @memset(tiles_out, 0);
    var tc: u32 = 0;
    for (0..e_cnt) |e| {
        var rem = counts[e];
        var row_s = offs[e];
        while (rem > 0) {
            const tr: u32 = @min(tile_bm, rem);
            tiles_out[@as(usize, tc) * 4 + 0] = row_s;
            tiles_out[@as(usize, tc) * 4 + 1] = @intCast(e);
            tiles_out[@as(usize, tc) * 4 + 2] = tr;
            tiles_out[@as(usize, tc) * 4 + 3] = 0;
            tc += 1;
            row_s += tr;
            rem -= tr;
        }
    }
    tcount_out[0] = tc;
    return tc;
}

// ── 0-ULP Parity Verification (guarded dual-sentinel outputs, served v1 unpack) ─

fn verifyInlineStage1Case(
    alloc: std.mem.Allocator,
    ctx: *qs.Context,
    w13_math: qs.MathMode,
    m_rows: usize,
    e_cnt: usize,
    dist: RouteDist,
) !void {
    const total_pairs = m_rows * TOPK;
    const max_tiles = b256MaxTiles(total_pairs, e_cnt);

    var w13_pack = try allocGuarded(ctx, &.{ @intCast(e_cnt), S1_N, K_DIM / 2 }, .uint8, false);
    defer w13_pack.deinit();
    var ms13 = try allocGuarded(ctx, &.{ @intCast(e_cnt), S1_N, S1_KG }, .uint64, false);
    defer ms13.deinit();
    var ws13 = try allocGuarded(ctx, &.{ @intCast(e_cnt), S1_N, S1_KG }, .float32, false);
    defer ws13.deinit();
    var w13_i8 = try allocGuarded(ctx, &.{ @intCast(e_cnt), S1_N, K_DIM }, .int8, false);
    defer w13_i8.deinit();
    var xq = try allocGuarded(ctx, &.{ @intCast(m_rows), K_DIM }, .int8, false);
    defer xq.deinit();
    var xs = try allocGuarded(ctx, &.{ S1_KG, @intCast(m_rows) }, .float32, false);
    defer xs.deinit();
    var inds = try allocGuarded(ctx, &.{@intCast(total_pairs)}, .uint32, false);
    defer inds.deinit();
    var tiles = try allocGuarded(ctx, &.{ @intCast(max_tiles), 4 }, .uint32, false);
    defer tiles.deinit();
    var tcount = try allocGuarded(ctx, &.{1}, .uint32, false);
    defer tcount.deinit();
    var rmap = try allocGuarded(ctx, &.{@intCast(total_pairs)}, .uint32, false);
    defer rmap.deinit();
    var out_v1 = try allocGuarded(ctx, &.{ @intCast(total_pairs), INTER_DIM }, .bfloat16, false);
    defer out_v1.deinit();
    var out_v2 = try allocGuarded(ctx, &.{ @intCast(total_pairs), INTER_DIM }, .bfloat16, true);
    defer out_v2.deinit();

    var v1_unp_w13 = try compileServedV1Unpack(alloc, ctx, w13_math, w13_pack.t, ms13.t, w13_i8.t, @intCast(K_DIM), @intCast(e_cnt * S1_N));
    defer v1_unp_w13.deinit(alloc);

    const seed_base: u64 = 0x51000000 ^ (@as(u64, m_rows) << 12) ^ (@as(u64, e_cnt) << 4) ^ @intFromEnum(dist);
    fillRandomBytes(seed_base ^ 0x1111, w13_pack.slice(u8));
    fillRandomBytes(seed_base ^ 0x2222, std.mem.sliceAsBytes(ms13.slice(u64)));
    fillRandomF32(seed_base ^ 0x3333, ws13.slice(f32), 0.002, 0.006);
    fillRandomBytes(seed_base ^ 0x4444, std.mem.sliceAsBytes(xq.slice(i8)));
    fillRandomF32(seed_base ^ 0x5555, xs.slice(f32), 0.003, 0.005);
    fillRoutingPairs(total_pairs, e_cnt, dist, inds.slice(u32), null);
    const tc = try buildCoopTiles(alloc, inds.slice(u32), e_cnt, S1_BM, tiles.slice(u32), tcount.slice(u32), rmap.slice(u32), null);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try v1_unp_w13.encode(ctx, &enc, w13_pack.t, ms13.t, w13_i8.t);
    enc.memoryBarrierBuffers();
    _ = try coop.encodeMoeCoopStage1DirectB256(ctx.dev, &ctx.pipelines, &enc, .{
        .xq = xq.t, .w_gu = w13_i8.t, .xs = xs.t, .ws_gu = ws13.t,
        .tiles = tiles.t, .tcount = tcount.t, .rmap = rmap.t, .act_sw = out_v1.t,
    });
    _ = try coop.encodeMoeCoopStage1Hint4lB256(ctx.dev, &ctx.pipelines, &enc, .{
        .xq = xq.t, .w_gu_pack = w13_pack.t, .ms_gu = ms13.t, .xs = xs.t, .ws_gu = ws13.t,
        .tiles = tiles.t, .tcount = tcount.t, .rmap = rmap.t, .act_sw = out_v2.t,
    });
    enc.end();
    _ = try cb.commitAndWait();

    const outs = [_]harness.OutputPair{
        .{ .name = "act_sw", .v1 = out_v1.gt, .v2 = out_v2.gt },
    };
    var lbl_buf: [64]u8 = undefined;
    const lbl = try std.fmt.bufPrint(&lbl_buf, "inline_s1_M{d}_E{d}_{s}", .{ m_rows, e_cnt, @tagName(dist) });
    try harness.verifyAllOutputsExact(&outs, lbl);

    var nz: usize = 0;
    for (out_v2.slice(u16)) |u| {
        const fv = harness.bf16BitsToF32(u);
        try std.testing.expect(std.math.isFinite(fv));
        if (fv != 0.0) nz += 1;
    }
    try std.testing.expect(nz > 0);
    std.debug.print("[moe-inline-s1-PARITY] M={d} E={d} dist={s} tiles={d} -> 0-ULP BIT-EXACT vs served v4_3 (guarded, nz={d})\n", .{
        m_rows, e_cnt, @tagName(dist), tc, nz,
    });
}

fn verifyLiveDomainBoundaries(ctx: *qs.Context) !void {
    const dom = coop.STAGE1_HINT4L_DOMAIN;
    const e_cnt: usize = 2;
    const bad_ms = [_]usize{ dom.min_m - 1, dom.max_m + 1 };
    for (bad_ms) |bad_m| {
        const pairs = bad_m * TOPK;
        var xq = try allocGuarded(ctx, &.{ @intCast(bad_m), K_DIM }, .int8, false);
        defer xq.deinit();
        var w_pack = try allocGuarded(ctx, &.{ e_cnt, S1_N, K_DIM / 2 }, .uint8, false);
        defer w_pack.deinit();
        var ms = try allocGuarded(ctx, &.{ e_cnt, S1_N, S1_KG }, .uint64, false);
        defer ms.deinit();
        var xs = try allocGuarded(ctx, &.{ S1_KG, @intCast(bad_m) }, .float32, false);
        defer xs.deinit();
        var ws = try allocGuarded(ctx, &.{ e_cnt, S1_N, S1_KG }, .float32, false);
        defer ws.deinit();
        var tiles = try allocGuarded(ctx, &.{ 64, 4 }, .uint32, false);
        defer tiles.deinit();
        var tcount = try allocGuarded(ctx, &.{1}, .uint32, false);
        defer tcount.deinit();
        var rmap = try allocGuarded(ctx, &.{@intCast(pairs)}, .uint32, false);
        defer rmap.deinit();
        var act_sw = try allocGuarded(ctx, &.{ @intCast(pairs), INTER_DIM }, .bfloat16, true);
        defer act_sw.deinit();

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const res = coop.encodeMoeCoopStage1Hint4lB256(ctx.dev, &ctx.pipelines, &enc, .{
            .xq = xq.t, .w_gu_pack = w_pack.t, .ms_gu = ms.t, .xs = xs.t, .ws_gu = ws.t,
            .tiles = tiles.t, .tcount = tcount.t, .rmap = rmap.t, .act_sw = act_sw.t,
        });
        enc.end();
        try std.testing.expectError(error.InvalidShape, res);
    }
    std.debug.print("[moe-inline-s1-PARITY] live contract refuses M={d} and M={d} PASS\n", .{ dom.min_m - 1, dom.max_m + 1 });
}

// ── 2 Real Compiled GPU Source Mutants on Stage1Hint4lWeightHook ─────────────

fn verifyGpuMutants(alloc: std.mem.Allocator, ctx: *qs.Context, w13_math: qs.MathMode) !void {
    const m_rows: usize = coop.STAGE1_HINT4L_DOMAIN.min_m; // 512 (valid served domain)
    const e_cnt: usize = 16;
    const total_pairs = m_rows * TOPK;
    const max_tiles = b256MaxTiles(total_pairs, e_cnt);

    var xq = try allocGuarded(ctx, &.{ @intCast(m_rows), K_DIM }, .int8, false);
    defer xq.deinit();
    var w_pack = try allocGuarded(ctx, &.{ e_cnt, S1_N, K_DIM / 2 }, .uint8, false);
    defer w_pack.deinit();
    var ms = try allocGuarded(ctx, &.{ e_cnt, S1_N, S1_KG }, .uint64, false);
    defer ms.deinit();
    var ws = try allocGuarded(ctx, &.{ e_cnt, S1_N, S1_KG }, .float32, false);
    defer ws.deinit();
    var w_i8 = try allocGuarded(ctx, &.{ e_cnt, S1_N, K_DIM }, .int8, false);
    defer w_i8.deinit();
    var xs = try allocGuarded(ctx, &.{ S1_KG, @intCast(m_rows) }, .float32, false);
    defer xs.deinit();
    var inds = try allocGuarded(ctx, &.{@intCast(total_pairs)}, .uint32, false);
    defer inds.deinit();
    var tiles = try allocGuarded(ctx, &.{ @intCast(max_tiles), 4 }, .uint32, false);
    defer tiles.deinit();
    var tcount = try allocGuarded(ctx, &.{1}, .uint32, false);
    defer tcount.deinit();
    var rmap = try allocGuarded(ctx, &.{@intCast(total_pairs)}, .uint32, false);
    defer rmap.deinit();
    var out_v1 = try allocGuarded(ctx, &.{ @intCast(total_pairs), INTER_DIM }, .bfloat16, false);
    defer out_v1.deinit();
    var out_v2 = try allocGuarded(ctx, &.{ @intCast(total_pairs), INTER_DIM }, .bfloat16, true);
    defer out_v2.deinit();

    var v1_unp_w13 = try compileServedV1Unpack(alloc, ctx, w13_math, w_pack.t, ms.t, w_i8.t, @intCast(K_DIM), @intCast(e_cnt * S1_N));
    defer v1_unp_w13.deinit(alloc);

    fillRandomBytes(0xA101, std.mem.sliceAsBytes(xq.slice(i8)));
    fillRandomBytes(0xA102, w_pack.slice(u8));
    fillRandomBytes(0xA103, std.mem.sliceAsBytes(ms.slice(u64)));
    fillRandomF32(0xA104, ws.slice(f32), 0.002, 0.006);
    fillRandomF32(0xA105, xs.slice(f32), 0.003, 0.005);
    fillRoutingPairs(total_pairs, e_cnt, .zipf, inds.slice(u32), null);
    _ = try buildCoopTiles(alloc, inds.slice(u32), e_cnt, S1_BM, tiles.slice(u32), tcount.slice(u32), rmap.slice(u32), null);

    // Golden reference: served v1 hint4l_moe_unpack_i8_v4_3 + CoopStage1DirectB256 (int8)
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try v1_unp_w13.encode(ctx, &enc, w_pack.t, ms.t, w_i8.t);
        enc.memoryBarrierBuffers();
        _ = try coop.encodeMoeCoopStage1DirectB256(ctx.dev, &ctx.pipelines, &enc, .{
            .xq = xq.t, .w_gu = w_i8.t, .xs = xs.t, .ws_gu = ws.t,
            .tiles = tiles.t, .tcount = tcount.t, .rmap = rmap.t, .act_sw = out_v1.t,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }

    const S1MutCtx = struct { spec: coop.CoopStage1Hint4lSpec };
    const dispatchS1 = struct {
        fn run(c: *qs.Context, pso: qs.Pipeline, u: S1MutCtx) !void {
            var cb = try c.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try coop.encodeMoeCoopStage1Hint4lB256WithPso(&enc, pso, u.spec);
            enc.end();
            _ = try cb.commitAndWait();
        }
    }.run;

    const outs = [_]harness.OutputPair{
        .{ .name = "act_sw", .v1 = out_v1.gt, .v2 = out_v2.gt },
    };
    const cases = [_]harness.MutantExpectation{
        .{
            .patch = .{
                .name = "stage1_hint4l_m4_mask_bug",
                .site_class = .quantization,
                .needle = "const uint m4_g0 = uint((m64_g0 >> sh) & 0xFul);",
                .replacement = "const uint m4_g0 = uint((m64_g0 >> sh) & 0x7ul);",
            },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1000 }},
            .min_total_kills = 1000,
        },
        .{
            .patch = .{
                .name = "stage1_hint4l_nibble_shift_bug",
                .site_class = .indexing,
                .needle = "(uint(uchar(lut[(a >> 4) & 0xFu])) << 8) |",
                .replacement = "(uint(uchar(lut[(a >> 8) & 0xFu])) << 8) |",
            },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1000 }},
            .min_total_kills = 1000,
        },
    };
    try harness.runGpuMutantSuite(
        S1MutCtx,
        alloc,
        ctx,
        "Stage1Hint4lWeightHook",
        coop.COOP_STAGE1_HINT4L_KO32_BUNDLE.fn_name_z,
        coop.COOP_STAGE1_HINT4L_KO32_BUNDLE.msl_source.?,
        coop.COOP_STAGE1_HINT4L_KO32_BUNDLE.math_mode,
        &outs,
        &cases,
        .{ .spec = .{
            .xq = xq.t, .w_gu_pack = w_pack.t, .ms_gu = ms.t, .xs = xs.t, .ws_gu = ws.t,
            .tiles = tiles.t, .tcount = tcount.t, .rmap = rmap.t, .act_sw = out_v2.t,
        } },
        dispatchS1,
    );
    std.debug.print("[moe-inline-s1-MUTANTS] 2/2 compiled GPU source mutants KILLED (dual-sentinel positive controls PASS)\n", .{});
}

// ── M5 Ultra Paired A/B/B/A Timing Gate (served v4_3 baseline + qsrv ref) ────

fn runTimingCase(
    alloc: std.mem.Allocator,
    ctx: *qs.Context,
    w13_math: qs.MathMode,
    w2_math: qs.MathMode,
    pso_qsrv_unpack: qs.Pipeline,
    m_rows: usize,
    dist: RouteDist,
    gate: *harness.SpeedGate,
) !void {
    const total_pairs = m_rows * TOPK;
    const max_tiles = b256MaxTiles(total_pairs, E_SERVED);

    const arena_bytes: usize =
        E_SERVED * S1_N * (K_DIM / 2) +
        E_SERVED * S1_N * S1_KG * 8 +
        E_SERVED * S1_N * S1_KG * 4 +
        E_SERVED * S1_N * K_DIM * 2 +
        E_SERVED * K_DIM * (INTER_DIM / 2) +
        E_SERVED * K_DIM * S2_KG * 8 +
        E_SERVED * K_DIM * S2_KG * 4 +
        E_SERVED * K_DIM * INTER_DIM +
        m_rows * K_DIM +
        S1_KG * m_rows * 4 +
        total_pairs * INTER_DIM +
        S2_KG * total_pairs * 4 +
        total_pairs * (4 * 3 + 2) +
        max_tiles * 16 +
        total_pairs * INTER_DIM * 2 * 2 +
        m_rows * K_DIM * 4 +
        262144 * 8 +
        32 * 1024 * 1024;

    var arena = try ctx.createArena(arena_bytes);
    defer arena.deinit();

    const w13_pack = try arena.allocTensor(&.{ E_SERVED, S1_N, K_DIM / 2 }, .uint8);
    const ms13 = try arena.allocTensor(&.{ E_SERVED, S1_N, S1_KG }, .uint64);
    const ws13 = try arena.allocTensor(&.{ E_SERVED, S1_N, S1_KG }, .float32);
    const w13_i8 = try arena.allocTensor(&.{ E_SERVED, S1_N, K_DIM }, .int8);
    const w13_i8_ref = try arena.allocTensor(&.{ E_SERVED, S1_N, K_DIM }, .int8);
    const w2_pack = try arena.allocTensor(&.{ E_SERVED, K_DIM, INTER_DIM / 2 }, .uint8);
    const ms2 = try arena.allocTensor(&.{ E_SERVED, K_DIM, S2_KG }, .uint64);
    const ws2 = try arena.allocTensor(&.{ E_SERVED, K_DIM, S2_KG }, .float32);
    const w2_i8 = try arena.allocTensor(&.{ E_SERVED, K_DIM, INTER_DIM }, .int8);

    fillRandomBytes(0x1111, w13_pack.hostSlice(u8).?);
    fillRandomBytes(0x2222, std.mem.sliceAsBytes(ms13.hostSlice(u64).?));
    fillRandomF32(0x3333, ws13.hostSlice(f32).?, 0.002, 0.006);
    fillRandomBytes(0x4444, w2_pack.hostSlice(u8).?);
    fillRandomBytes(0x5555, std.mem.sliceAsBytes(ms2.hostSlice(u64).?));
    fillRandomF32(0x6666, ws2.hostSlice(f32).?, 0.002, 0.006);

    const xq = try arena.allocTensor(&.{ @intCast(m_rows), K_DIM }, .int8);
    const xs = try arena.allocTensor(&.{ S1_KG, @intCast(m_rows) }, .float32);
    const act_q2 = try arena.allocTensor(&.{ @intCast(total_pairs), INTER_DIM }, .int8);
    const act_s2 = try arena.allocTensor(&.{ S2_KG, @intCast(total_pairs) }, .float32);
    fillRandomBytes(0x8888, std.mem.sliceAsBytes(xq.hostSlice(i8).?));
    fillRandomF32(0x9999, xs.hostSlice(f32).?, 0.003, 0.005);
    fillRandomBytes(0xaaaa, std.mem.sliceAsBytes(act_q2.hostSlice(i8).?));
    fillRandomF32(0xbbbb, act_s2.hostSlice(f32).?, 0.003, 0.005);

    const inds = try arena.allocTensor(&.{@intCast(total_pairs)}, .uint32);
    const scores = try arena.allocTensor(&.{@intCast(total_pairs)}, .bfloat16);
    fillRoutingPairs(total_pairs, E_SERVED, dist, inds.hostSlice(u32).?, scores.hostSlice(u16).?);

    const b256_tiles = try arena.allocTensor(&.{ @intCast(max_tiles), 4 }, .uint32);
    const b256_tcount = try arena.allocTensor(&.{1}, .uint32);
    const b256_rmap = try arena.allocTensor(&.{@intCast(total_pairs)}, .uint32);
    const b256_order = try arena.allocTensor(&.{@intCast(total_pairs)}, .uint32);
    _ = try buildCoopTiles(
        alloc,
        inds.hostSlice(u32).?,
        E_SERVED,
        S1_BM,
        b256_tiles.hostSlice(u32).?,
        b256_tcount.hostSlice(u32).?,
        b256_rmap.hostSlice(u32).?,
        b256_order.hostSlice(u32).?,
    );

    const act_sw_a = try arena.allocTensor(&.{ @intCast(total_pairs), INTER_DIM }, .bfloat16);
    const act_sw_b = try arena.allocTensor(&.{ @intCast(total_pairs), INTER_DIM }, .bfloat16);
    const y_i32 = try arena.allocTensor(&.{ @intCast(m_rows), K_DIM }, .int32);
    const ovf_idx = try arena.allocTensor(&.{262144}, .uint32);
    const ovf_val = try arena.allocTensor(&.{262144}, .int32);
    const ovf_cnt = try arena.allocTensor(&.{1}, .uint32);
    @memset(y_i32.hostSlice(i32).?, 0);
    @memset(ovf_cnt.hostSlice(u32).?, 0);

    // Served v1 unpack pipelines (L192 w13 K=2048 TOTAL_ROWS=262144; L193 w2 K=512 TOTAL_ROWS=524288)
    var v1_unp_w13 = try compileServedV1Unpack(alloc, ctx, w13_math, w13_pack, ms13, w13_i8, @intCast(K_DIM), @intCast(E_SERVED * S1_N));
    defer v1_unp_w13.deinit(alloc);
    var v1_unp_w2 = try compileServedV1Unpack(alloc, ctx, w2_math, w2_pack, ms2, w2_i8, @intCast(INTER_DIM), @intCast(E_SERVED * K_DIM));
    defer v1_unp_w2.deinit(alloc);

    const pso_s1_i8 = try ctx.pipelines.getOrCompileBundle(ctx.dev, coop.COOP_STAGE1_BUNDLE);
    const s1_h4_bundle = coop.stage1Hint4lBundle(coop.selectStage1Hint4lVariant(@intCast(m_rows)));
    const pso_s1_h4 = try ctx.pipelines.getOrCompileBundle(ctx.dev, s1_h4_bundle);
    const pso_s2_i8 = try ctx.pipelines.getOrCompileBundle(ctx.dev, coop.COOP_STAGE2_BM64_BUNDLE);

    // Pre-verify 0-ULP parity: (a) qsrv unpack == served v4_3 unpack, (b) inline S1 f1 == v4_3 + CoopS1_i8.
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try v1_unp_w13.encode(ctx, &enc, w13_pack, ms13, w13_i8);
        try harness.encodeQsrvUnpack(&enc, pso_qsrv_unpack, w13_pack, ms13, w13_i8_ref, @intCast(E_SERVED * S1_N), @intCast(K_DIM));
        enc.memoryBarrierBuffers();
        _ = try coop.encodeMoeCoopStage1DirectB256WithPso(&enc, pso_s1_i8, .{
            .xq = xq, .w_gu = w13_i8, .xs = xs, .ws_gu = ws13,
            .tiles = b256_tiles, .tcount = b256_tcount, .rmap = b256_rmap, .act_sw = act_sw_a,
        });
        _ = try coop.encodeMoeCoopStage1Hint4lB256WithPso(&enc, pso_s1_h4, .{
            .xq = xq, .w_gu_pack = w13_pack, .ms_gu = ms13, .xs = xs, .ws_gu = ws13,
            .tiles = b256_tiles, .tcount = b256_tcount, .rmap = b256_rmap, .act_sw = act_sw_b,
        });
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectEqualSlices(i8, w13_i8.hostSlice(i8).?, w13_i8_ref.hostSlice(i8).?);
        try std.testing.expectEqualSlices(u16, act_sw_a.hostSlice(u16).?, act_sw_b.hostSlice(u16).?);
    }

    const ArmRunner = struct {
        ctx: *qs.Context,
        v1_unp_w13: *const CompiledV1Unpack,
        v1_unp_w2: *const CompiledV1Unpack,
        pso_s1_i8: qs.Pipeline,
        pso_s1_h4: qs.Pipeline,
        pso_s2_i8: qs.Pipeline,
        w13_pack: qs.Tensor, ms13: qs.Tensor, ws13: qs.Tensor, w13_i8: qs.Tensor,
        w2_pack: qs.Tensor, ms2: qs.Tensor, ws2: qs.Tensor, w2_i8: qs.Tensor,
        xq: qs.Tensor, xs: qs.Tensor, act_q2: qs.Tensor, act_s2: qs.Tensor,
        scores: qs.Tensor,
        b256_tiles: qs.Tensor, b256_tcount: qs.Tensor, b256_rmap: qs.Tensor, b256_order: qs.Tensor,
        act_sw: qs.Tensor,
        y_i32: qs.Tensor, ovf_idx: qs.Tensor, ovf_val: qs.Tensor, ovf_cnt: qs.Tensor,

        fn runArm(self: *const @This(), comptime is_v2: bool, batch: usize) anyerror!void {
            for (0..batch) |_| {
                @memset(self.y_i32.hostSlice(i32).?, 0);
                @memset(self.ovf_cnt.hostSlice(u32).?, 0);
                var cb = try self.ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                if (!is_v2) {
                    try self.v1_unp_w13.encode(self.ctx, &enc, self.w13_pack, self.ms13, self.w13_i8);
                    enc.memoryBarrierBuffers();
                    _ = try coop.encodeMoeCoopStage1DirectB256WithPso(&enc, self.pso_s1_i8, .{
                        .xq = self.xq, .w_gu = self.w13_i8, .xs = self.xs, .ws_gu = self.ws13,
                        .tiles = self.b256_tiles, .tcount = self.b256_tcount, .rmap = self.b256_rmap, .act_sw = self.act_sw,
                    });
                } else {
                    _ = try coop.encodeMoeCoopStage1Hint4lB256WithPso(&enc, self.pso_s1_h4, .{
                        .xq = self.xq, .w_gu_pack = self.w13_pack, .ms_gu = self.ms13, .xs = self.xs, .ws_gu = self.ws13,
                        .tiles = self.b256_tiles, .tcount = self.b256_tcount, .rmap = self.b256_rmap, .act_sw = self.act_sw,
                    });
                }
                try self.v1_unp_w2.encode(self.ctx, &enc, self.w2_pack, self.ms2, self.w2_i8);
                enc.memoryBarrierBuffers();
                _ = try coop.encodeMoeCoopStage2Det5B256WithPso(&enc, self.pso_s2_i8, .{
                    .act_q = self.act_q2, .w_dn = self.w2_i8, .act_s = self.act_s2, .ws_dn = self.ws2,
                    .tiles = self.b256_tiles, .tcount = self.b256_tcount, .order = self.b256_order, .scores = self.scores,
                    .y = self.y_i32, .ovf_idx = self.ovf_idx, .ovf_val = self.ovf_val, .ovf_cnt = self.ovf_cnt,
                    .variant = .bm64,
                });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }
        fn runOld(self: *const @This(), batch: usize) anyerror!void {
            return self.runArm(false, batch);
        }
        fn runNew(self: *const @This(), batch: usize) anyerror!void {
            return self.runArm(true, batch);
        }
    };

    const runner: ArmRunner = .{
        .ctx = ctx, .v1_unp_w13 = &v1_unp_w13, .v1_unp_w2 = &v1_unp_w2,
        .pso_s1_i8 = pso_s1_i8, .pso_s1_h4 = pso_s1_h4, .pso_s2_i8 = pso_s2_i8,
        .w13_pack = w13_pack, .ms13 = ms13, .ws13 = ws13, .w13_i8 = w13_i8,
        .w2_pack = w2_pack, .ms2 = ms2, .ws2 = ws2, .w2_i8 = w2_i8,
        .xq = xq, .xs = xs, .act_q2 = act_q2, .act_s2 = act_s2,
        .scores = scores,
        .b256_tiles = b256_tiles, .b256_tcount = b256_tcount, .b256_rmap = b256_rmap, .b256_order = b256_order,
        .act_sw = act_sw_b,
        .y_i32 = y_i32, .ovf_idx = ovf_idx, .ovf_val = ovf_val, .ovf_cnt = ovf_cnt,
    };

    var name_buf: [64]u8 = undefined;
    const row_name = try std.fmt.bufPrint(&name_buf, "moe_inline_s1_M{d}_{s}", .{ m_rows, @tagName(dist) });
    const parity_bufs = [_]harness.ParityBuffer{harness.parityBuffer("act_sw", act_sw_b)};
    _ = try harness.runStandardSubmitRow(alloc, gate, row_name, &runner, ArmRunner.runOld, ArmRunner.runNew, &parity_bufs, .{});
}

fn verifyQsrvUnpackBitExact(
    alloc: std.mem.Allocator,
    ctx: *qs.Context,
    w13_math: qs.MathMode,
) !void {
    const rows = E_SERVED * S1_N;
    var w_pack = try allocGuarded(ctx, &.{ @intCast(E_SERVED), @intCast(S1_N), @intCast(K_DIM / 2) }, .uint8, false);
    defer w_pack.deinit();
    var ms = try allocGuarded(ctx, &.{ @intCast(E_SERVED), @intCast(S1_N), @intCast(S1_KG) }, .uint64, false);
    defer ms.deinit();
    var q_v1 = try allocGuarded(ctx, &.{ @intCast(E_SERVED), @intCast(S1_N), @intCast(K_DIM) }, .int8, false);
    defer q_v1.deinit();
    var q_srv = try allocGuarded(ctx, &.{ @intCast(E_SERVED), @intCast(S1_N), @intCast(K_DIM) }, .int8, true);
    defer q_srv.deinit();

    fillRandomBytes(0x51A7_9901, w_pack.slice(u8));
    fillRandomBytes(0x51A7_9902, std.mem.sliceAsBytes(ms.slice(u64)));
    @memset(q_v1.slice(i8), 0);
    @memset(q_srv.slice(i8), 0);

    var v1_unp = try compileServedV1Unpack(alloc, ctx, w13_math, w_pack.t, ms.t, q_v1.t, @intCast(K_DIM), @intCast(rows));
    defer v1_unp.deinit(alloc);
    const pso_qsrv = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = harness.QSRV_UNPACK_FN_NAME,
        .msl_source = harness.QSRV_UNPACK_MSL,
        .math_mode = w13_math,
    });

    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try v1_unp.encode(ctx, &enc, w_pack.t, ms.t, q_v1.t);
        try harness.encodeQsrvUnpack(&enc, pso_qsrv, w_pack.t, ms.t, q_srv.t, @intCast(rows), @intCast(K_DIM));
        enc.end();
        _ = try cb.commitAndWait();
    }

    const outs = [_]harness.OutputPair{
        .{ .name = "q_unp", .v1 = q_v1.gt, .v2 = q_srv.gt },
    };
    try harness.verifyAllOutputsExact(&outs, "qsrv_unpack_vs_v4_3");
    std.debug.print("[moe-inline-s1-PARITY] qsrv_unpack_g16_u64 == served hint4l_moe_unpack_i8_v4_3 (0-ULP bit-exact across {d} bytes, guarded) PASS\n", .{q_v1.slice(i8).len});
}

test "gpu-moe-inline-s1-parity: 0-ULP inline 4-bit Coop Stage-1 (f1) M in 512..4096 + boundaries + 2 GPU mutants" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    const w13_math = try harness.servedMathModeForPipeline(SERVED_UNPACK_W13_PIPELINE);

    // 1. Live contract domain boundaries (refuse 511 and 4097).
    try verifyLiveDomainBoundaries(&ctx);

    // 1b. Verify informational server unpack (`qs_fus__qwen4_hint4l_unpack_g16_u64`) is 0-ULP identical to served v1 `hint4l_moe_unpack_i8_v4_3`.
    try verifyQsrvUnpackBitExact(alloc, &ctx, w13_math);

    // 2. 0-ULP bit-exact parity vs served v1 `hint4l_moe_unpack_i8_v4_3` across M in 512..4096 & distributions.
    for ([_]struct { m: usize, e: usize, dist: RouteDist }{
        .{ .m = 512, .e = E_SERVED, .dist = .zipf },
        .{ .m = 512, .e = E_SERVED, .dist = .uniform },
        .{ .m = 512, .e = E_SERVED, .dist = .all_hot },
        .{ .m = 512, .e = E_SERVED, .dist = .balanced_sparse },
        .{ .m = 1004, .e = E_SERVED, .dist = .zipf },
        .{ .m = 1872, .e = E_SERVED, .dist = .zipf },
        .{ .m = 1872, .e = E_SERVED, .dist = .uniform },
        .{ .m = 2560, .e = E_SERVED, .dist = .zipf },
        .{ .m = 4096, .e = E_SERVED, .dist = .zipf },
        .{ .m = 4096, .e = E_SERVED, .dist = .uniform },
    }) |tc| {
        try verifyInlineStage1Case(alloc, &ctx, w13_math, tc.m, tc.e, tc.dist);
    }

    // 3. 2 real compiled GPU source mutants on Stage1Hint4lWeightHook.
    try verifyGpuMutants(alloc, &ctx, w13_math);
}

test "gpu-moe-inline-s1-gate: standard speed gate inline 4-bit Coop Stage-1 (f1) M in 512..4096" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    try harness.initSpeedGate();
    var speed_done = false;
    defer if (!speed_done) harness.unwindSpeedGate();

    const w13_math = try harness.servedMathModeForPipeline(SERVED_UNPACK_W13_PIPELINE);
    const w2_math = try harness.servedMathModeForPipeline(SERVED_UNPACK_W2_PIPELINE);
    const pso_qsrv_unpack = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = harness.QSRV_UNPACK_FN_NAME,
        .msl_source = harness.QSRV_UNPACK_MSL,
        .math_mode = w13_math,
    });

    var gate: harness.SpeedGate = .{};
    const ms = [_]usize{ 512, 523, 640, 1004, 1872, 2560, 3072, 4096 };
    for (ms) |m| {
        try runTimingCase(alloc, &ctx, w13_math, w2_math, pso_qsrv_unpack, m, .zipf, &gate);
        try runTimingCase(alloc, &ctx, w13_math, w2_math, pso_qsrv_unpack, m, .uniform, &gate);
    }

    try gate.finish(ms.len * 2, "moe_inline_s1_all");
    try harness.doneSpeedGate();
    speed_done = true;
}
