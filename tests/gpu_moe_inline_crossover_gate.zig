// SPDX-License-Identifier: Apache-2.0
//! Inline 4-bit HINT4L-G16 Coop Stage-1 (`dual-wb`, 32 barriers, 30,976 B SMEM) & Stage-2 DET5 (`bm64`)
//! 0-ULP Parity, Live Contract Refusals, 3 Compiled Stage-1 GPU Mutants, and M5 Ultra Crossover Sweep.
//!
//! Measures Stage 1 (`s1_f1_dualwb` vs `v4_3+L157` and `qsrv+L157`) and Stage 2 (`s2_f1_bm64` vs
//! `v4_3+L213` and `qsrv+L213`) separately across `M in {3402, 4096, 4608, 5120, 5632, 6144, 7168, 7680, 8192}`
//! using captured 40-layer Qwen4 expert histograms (`QWEN4_ROUTING_FILE`) so `STAGE1_HINT4L_MAX_M` and
//! `STAGE2_HINT4L_MAX_M` are pinned strictly by measurement.
//!
//! Steps:
//!   - `zig build gpu-moe-inline-crossover-parity`: 0-ULP parity across boundaries + DET5 overflow + 3 S1 mutants (no timing).
//!   - `zig build gpu-moe-inline-crossover-gate`:   0-ULP pre-check + M5 Ultra paired A/B/B/A crossover sweep (3402..8192).

const std = @import("std");
const qs = @import("quicksilver");
const qmlx = @import("quickmlx");
const nax_int8 = @import("turbonax_nax_int8");
const harness = @import("gpu_gate_harness.zig");
const sign_lut = @import("sign_lut");

const v1_hint4l_moe_src = @embedFile("v1_hint4l_moe_metal");
const v1_hint4l_lut_src = @embedFile("v1_hint4l_lut_metal");

const coop = nax_int8.moe_coop_b256;

const K_DIM: usize = coop.K_DIM; // 2048
const INTER_DIM: usize = coop.INTER_DIM; // 512
const S1_N: usize = 2 * INTER_DIM; // 1024
const TOPK: usize = coop.TOPK; // 8
const S1_KG: usize = coop.S1_KG; // 8
const S2_KG: usize = coop.S2_KG; // 2
const BM_TILE: u32 = coop.S1_BM; // 64
const S2_MAX_OVF: usize = coop.S2_MAX_OVF; // 262144
const E_SERVED: usize = 256;
const N_LAYERS_MODEL: f64 = 40.0;

const SERVED_UNPACK_W13_PIPELINE = "qs_ck_hint4l_moe_unpack_i8_v4_3_2048_16_262144_0_uint8_t_uint64_t_int8_t";
const SERVED_UNPACK_W2_PIPELINE = "qs_ck_hint4l_moe_unpack_i8_v4_3_512_16_524288_0_uint8_t_uint64_t_int8_t";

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
    return (total_pairs + BM_TILE - 1) / BM_TILE + e_cnt;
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

const RouteDist = enum { edge_counts, qwen4_skewed };

fn fillRoutingPairs(total_pairs: usize, e_cnt: usize, dist: RouteDist, inds: []u32, scores: ?[]u16) void {
    var x: u64 = 0x7717_0001 ^ (@as(u64, total_pairs) << 8) ^ @intFromEnum(dist);
    switch (dist) {
        .edge_counts => {
            const fixed = [_]usize{ 0, 1, 31, 32, 33, 64, 65, 128 };
            var idx: usize = 0;
            for (fixed, 0..) |cnt, ei| {
                if (ei >= e_cnt) break;
                var k: usize = 0;
                while (k < cnt and idx < total_pairs) : (k += 1) {
                    inds[idx] = @intCast(ei);
                    idx += 1;
                }
            }
            const rem_start = @min(fixed.len, e_cnt);
            const rem_span = @max(@as(usize, 1), e_cnt - rem_start);
            while (idx < total_pairs) : (idx += 1) {
                x = harness.splitmix64(x +% 0x9E3779B97F4A7C15);
                inds[idx] = @intCast(rem_start + (@as(usize, @truncate(x)) % rem_span));
            }
        },
        .qwen4_skewed => {
            const hot16 = @min(@as(usize, 16), e_cnt);
            const mid32 = @min(@as(usize, 32), e_cnt -| hot16);
            const tail_start = hot16 + mid32;
            const tail_cnt = @max(@as(usize, 1), e_cnt - tail_start);
            for (0..total_pairs) |i| {
                x = harness.splitmix64(x +% 0x9E3779B97F4A7C15);
                const bucket = (x >> 48) % 100;
                if (bucket < 35 and hot16 > 0) {
                    inds[i] = @intCast((x >> 16) % hot16);
                } else if (bucket < 65 and mid32 > 0) {
                    inds[i] = @intCast(hot16 + ((x >> 16) % mid32));
                } else {
                    inds[i] = @intCast(tail_start + ((x >> 16) % tail_cnt));
                }
            }
        },
    }
    if (scores) |sc| {
        for (0..total_pairs) |i| {
            x = harness.splitmix64(x +% 0x9E3779B97F4A7C15);
            const f: f32 = 0.04 + (@as(f32, @floatFromInt((x >> 40) & 0xFFFF)) / 65536.0) * 0.22;
            sc[i] = harness.f32ToBf16Bits(f);
        }
    }
}

fn fillRoutingFromHistogram(counts: *const [E_SERVED]u32, total_pairs: usize, inds: []u32, scores: ?[]u16, seed: u64) !void {
    var sum: usize = 0;
    var p: usize = 0;
    for (0..E_SERVED) |e| {
        sum += counts[e];
        for (0..counts[e]) |_| {
            if (p >= total_pairs) return error.InvalidShape;
            inds[p] = @intCast(e);
            p += 1;
        }
    }
    if (sum != total_pairs or p != total_pairs) return error.InvalidShape;
    var x: u64 = seed;
    var i: usize = total_pairs;
    while (i > 1) {
        i -= 1;
        x = harness.splitmix64(x +% 0x9E3779B97F4A7C15);
        const j: usize = @as(usize, @truncate(x)) % (i + 1);
        std.mem.swap(u32, &inds[i], &inds[j]);
    }
    if (scores) |sc| {
        for (0..total_pairs) |k| {
            x = harness.splitmix64(x +% 0x9E3779B97F4A7C15);
            const f: f32 = 0.04 + (@as(f32, @floatFromInt((x >> 40) & 0xFFFF)) / 65536.0) * 0.22;
            sc[k] = harness.f32ToBf16Bits(f);
        }
    }
}

fn buildCoopTiles(
    alloc: std.mem.Allocator,
    inds: []const u32,
    e_cnt: usize,
    tiles_out: []u32,
    tcount_out: []u32,
    rmap_out: []u32,
    order_out: []u32,
) !u32 {
    const counts = try alloc.alloc(u32, e_cnt);
    defer alloc.free(counts);
    @memset(counts, 0);
    for (inds) |e| counts[e] += 1;

    const offs = try alloc.alloc(u32, e_cnt + 1);
    defer alloc.free(offs);
    var acc: u32 = 0;
    for (0..e_cnt) |e| {
        offs[e] = acc;
        acc += counts[e];
    }
    offs[e_cnt] = acc;

    const cur = try alloc.alloc(u32, e_cnt);
    defer alloc.free(cur);
    @memcpy(cur, offs[0..e_cnt]);
    for (inds, 0..) |e, pair_idx| {
        const pos = cur[e];
        cur[e] = pos + 1;
        rmap_out[pos] = @intCast(pair_idx / TOPK);
        order_out[pos] = @intCast(pair_idx);
    }

    var tc: u32 = 0;
    for (0..e_cnt) |e| {
        const cnt = counts[e];
        if (cnt == 0) continue;
        var off: u32 = 0;
        while (off < cnt) : (off += BM_TILE) {
            const tr: u32 = @min(BM_TILE, cnt - off);
            tiles_out[@as(usize, tc) * 4 + 0] = offs[e] + off;
            tiles_out[@as(usize, tc) * 4 + 1] = @intCast(e);
            tiles_out[@as(usize, tc) * 4 + 2] = tr;
            tiles_out[@as(usize, tc) * 4 + 3] = 0;
            tc += 1;
        }
    }
    tcount_out[0] = tc;
    return tc;
}

const RoutingEntry = struct {
    layer: u32,
    m_rows: u32,
    counts: [E_SERVED]u32,
};

fn loadRoutingFile(alloc: std.mem.Allocator, path: []const u8) ![]RoutingEntry {
    const data = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, path, alloc, .limited(64 * 1024 * 1024));
    defer alloc.free(data);

    var list: std.ArrayListUnmanaged(RoutingEntry) = .empty;
    errdefer list.deinit(alloc);

    var it = std.mem.splitScalar(u8, data, '\n');
    while (it.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        var toks = std.mem.tokenizeAny(u8, line, " \t");
        const l_tok = toks.next() orelse continue;
        const m_tok = toks.next() orelse continue;
        var entry: RoutingEntry = .{
            .layer = try std.fmt.parseInt(u32, l_tok, 10),
            .m_rows = try std.fmt.parseInt(u32, m_tok, 10),
            .counts = undefined,
        };
        var sum: usize = 0;
        var ok = true;
        for (0..E_SERVED) |e| {
            const ct = toks.next() orelse {
                ok = false;
                break;
            };
            const v = try std.fmt.parseInt(u32, ct, 10);
            entry.counts[e] = v;
            sum += v;
        }
        if (ok and sum == @as(usize, entry.m_rows) * TOPK) {
            try list.append(alloc, entry);
        }
    }
    return list.toOwnedSlice(alloc);
}

fn verifyDet5OverflowExact(
    alloc: std.mem.Allocator,
    label: []const u8,
    cnt_a: u32,
    idx_a: []const u32,
    val_a: []const i32,
    cnt_b: u32,
    idx_b: []const u32,
    val_b: []const i32,
) !void {
    if ((cnt_a & 0x80000000) != (cnt_b & 0x80000000)) {
        std.debug.print("FAIL [{s}] DET5 NaN flag mismatch: a=0x{x} b=0x{x}\n", .{ label, cnt_a, cnt_b });
        return error.TestExpectedEqual;
    }
    const na: usize = @min(@as(usize, cnt_a & 0x7FFFFFFF), S2_MAX_OVF);
    const nb: usize = @min(@as(usize, cnt_b & 0x7FFFFFFF), S2_MAX_OVF);
    if (na != nb) {
        std.debug.print("FAIL [{s}] DET5 overflow count mismatch: a={d} b={d}\n", .{ label, na, nb });
        return error.TestExpectedEqual;
    }
    var map_a = std.AutoHashMap(u32, i64).init(alloc);
    defer map_a.deinit();
    var map_b = std.AutoHashMap(u32, i64).init(alloc);
    defer map_b.deinit();
    for (0..na) |i| {
        const g = try map_a.getOrPutValue(idx_a[i], 0);
        g.value_ptr.* += val_a[i];
    }
    for (0..nb) |i| {
        const g = try map_b.getOrPutValue(idx_b[i], 0);
        g.value_ptr.* += val_b[i];
    }
    if (map_a.count() != map_b.count()) {
        std.debug.print("FAIL [{s}] DET5 overflow unique-idx count mismatch: a={d} b={d}\n", .{ label, map_a.count(), map_b.count() });
        return error.TestExpectedEqual;
    }
    var it = map_a.iterator();
    while (it.next()) |kv| {
        const vb = map_b.get(kv.key_ptr.*) orelse {
            std.debug.print("FAIL [{s}] DET5 overflow missing idx {d}\n", .{ label, kv.key_ptr.* });
            return error.TestExpectedEqual;
        };
        if (kv.value_ptr.* != vb) {
            std.debug.print("FAIL [{s}] DET5 overflow sum mismatch idx={d}: a={d} b={d}\n", .{ label, kv.key_ptr.*, kv.value_ptr.*, vb });
            return error.TestExpectedEqual;
        }
    }
}

fn verifyParityCase(
    alloc: std.mem.Allocator,
    ctx: *qs.Context,
    w13_math: qs.MathMode,
    w2_math: qs.MathMode,
    m_rows: usize,
    e_cnt: usize,
    dist: RouteDist,
    scale_mul: f32,
) !void {
    const total_pairs = m_rows * TOPK;
    const max_tiles = b256MaxTiles(total_pairs, e_cnt);
    const run_s1 = (m_rows >= coop.STAGE1_HINT4L_DOMAIN.min_m and m_rows <= coop.STAGE1_HINT4L_DOMAIN.max_m);
    const run_s2 = (m_rows >= coop.STAGE2_HINT4L_BM64_DOMAIN.min_m and m_rows <= coop.STAGE2_HINT4L_BM64_DOMAIN.max_m);

    var inds = try allocGuarded(ctx, &.{@intCast(total_pairs)}, .uint32, false);
    defer inds.deinit();
    var scores = try allocGuarded(ctx, &.{@intCast(total_pairs)}, .bfloat16, false);
    defer scores.deinit();
    var tiles = try allocGuarded(ctx, &.{ @intCast(max_tiles), 4 }, .uint32, false);
    defer tiles.deinit();
    var tcount = try allocGuarded(ctx, &.{1}, .uint32, false);
    defer tcount.deinit();
    var rmap = try allocGuarded(ctx, &.{@intCast(total_pairs)}, .uint32, false);
    defer rmap.deinit();
    var order = try allocGuarded(ctx, &.{@intCast(total_pairs)}, .uint32, false);
    defer order.deinit();

    const seed_base: u64 = 0x52C0_0000 ^ (@as(u64, m_rows) << 12) ^ (@as(u64, e_cnt) << 4) ^ @intFromEnum(dist);
    fillRoutingPairs(total_pairs, e_cnt, dist, inds.slice(u32), scores.slice(u16));
    const tc = try buildCoopTiles(alloc, inds.slice(u32), e_cnt, tiles.slice(u32), tcount.slice(u32), rmap.slice(u32), order.slice(u32));

    if (run_s1) {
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
        var out_v1 = try allocGuarded(ctx, &.{ @intCast(total_pairs), INTER_DIM }, .bfloat16, false);
        defer out_v1.deinit();
        var out_ko32 = try allocGuarded(ctx, &.{ @intCast(total_pairs), INTER_DIM }, .bfloat16, true);
        defer out_ko32.deinit();
        var out_ko64 = try allocGuarded(ctx, &.{ @intCast(total_pairs), INTER_DIM }, .bfloat16, true);
        defer out_ko64.deinit();
        var out_auto = try allocGuarded(ctx, &.{ @intCast(total_pairs), INTER_DIM }, .bfloat16, true);
        defer out_auto.deinit();

        fillRandomBytes(seed_base ^ 0x1111, w13_pack.slice(u8));
        fillRandomBytes(seed_base ^ 0x2222, std.mem.sliceAsBytes(ms13.slice(u64)));
        fillRandomF32(seed_base ^ 0x3333, ws13.slice(f32), 0.002, 0.006);
        fillRandomBytes(seed_base ^ 0x4444, std.mem.sliceAsBytes(xq.slice(i8)));
        fillRandomF32(seed_base ^ 0x5555, xs.slice(f32), 0.003, 0.005);

        var v1_unp_w13 = try compileServedV1Unpack(alloc, ctx, w13_math, w13_pack.t, ms13.t, w13_i8.t, @intCast(K_DIM), @intCast(e_cnt * S1_N));
        defer v1_unp_w13.deinit(alloc);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try v1_unp_w13.encode(ctx, &enc, w13_pack.t, ms13.t, w13_i8.t);
        enc.memoryBarrierBuffers();
        _ = try coop.encodeMoeCoopStage1DirectB256(ctx.dev, &ctx.pipelines, &enc, .{
            .xq = xq.t, .w_gu = w13_i8.t, .xs = xs.t, .ws_gu = ws13.t,
            .tiles = tiles.t, .tcount = tcount.t, .rmap = rmap.t, .act_sw = out_v1.t,
        });
        const res32 = try coop.encodeMoeCoopStage1Hint4lB256Variant(ctx.dev, &ctx.pipelines, &enc, .{
            .xq = xq.t, .w_gu_pack = w13_pack.t, .ms_gu = ms13.t, .xs = xs.t, .ws_gu = ws13.t,
            .tiles = tiles.t, .tcount = tcount.t, .rmap = rmap.t, .act_sw = out_ko32.t,
        }, .ko32_f2);
        const res64 = try coop.encodeMoeCoopStage1Hint4lB256Variant(ctx.dev, &ctx.pipelines, &enc, .{
            .xq = xq.t, .w_gu_pack = w13_pack.t, .ms_gu = ms13.t, .xs = xs.t, .ws_gu = ws13.t,
            .tiles = tiles.t, .tcount = tcount.t, .rmap = rmap.t, .act_sw = out_ko64.t,
        }, .ko64_f1);
        const res_auto = try coop.encodeMoeCoopStage1Hint4lB256(ctx.dev, &ctx.pipelines, &enc, .{
            .xq = xq.t, .w_gu_pack = w13_pack.t, .ms_gu = ms13.t, .xs = xs.t, .ws_gu = ws13.t,
            .tiles = tiles.t, .tcount = tcount.t, .rmap = rmap.t, .act_sw = out_auto.t,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(@as(u32, nax_int8.graphs.COOP_S1_HINT4L_KO32_SMEM_BYTES), res32.metrics.static_tg_memory_bytes);
        try std.testing.expectEqual(@as(u32, nax_int8.graphs.COOP_S1_HINT4L_KO64_SMEM_BYTES), res64.metrics.static_tg_memory_bytes);
        const exp_auto_smem = coop.stage1Hint4lSmemBytes(coop.selectStage1Hint4lVariant(@intCast(m_rows)));
        try std.testing.expectEqual(exp_auto_smem, res_auto.metrics.static_tg_memory_bytes);
        const outs32 = [_]harness.OutputPair{.{ .name = "act_sw_ko32", .v1 = out_v1.gt, .v2 = out_ko32.gt }};
        try harness.verifyAllOutputsExact(&outs32, "s1_ko32_f2_vs_v4_3");
        const outs64 = [_]harness.OutputPair{.{ .name = "act_sw_ko64", .v1 = out_v1.gt, .v2 = out_ko64.gt }};
        try harness.verifyAllOutputsExact(&outs64, "s1_ko64_f1_vs_v4_3");
        const outs_auto = [_]harness.OutputPair{.{ .name = "act_sw_auto", .v1 = out_v1.gt, .v2 = out_auto.gt }};
        try harness.verifyAllOutputsExact(&outs_auto, "s1_auto_vs_v4_3");
        std.debug.print("[crossover-PARITY] S1 ko32_f2({d}B) & ko64_f1({d}B) & auto({s}) M={d} E={d} dist={s} tiles={d} max_tg={d}/{d} -> 0-ULP BIT-EXACT\n", .{
            res32.metrics.static_tg_memory_bytes, res64.metrics.static_tg_memory_bytes,
            @tagName(coop.selectStage1Hint4lVariant(@intCast(m_rows))),
            m_rows, e_cnt, @tagName(dist), tc,
            res32.metrics.max_total_threads_per_threadgroup, res64.metrics.max_total_threads_per_threadgroup,
        });
    }

    if (run_s2) {
        var w2_pack = try allocGuarded(ctx, &.{ @intCast(e_cnt), K_DIM, INTER_DIM / 2 }, .uint8, false);
        defer w2_pack.deinit();
        var ms2 = try allocGuarded(ctx, &.{ @intCast(e_cnt), K_DIM, S2_KG }, .uint64, false);
        defer ms2.deinit();
        var ws2 = try allocGuarded(ctx, &.{ @intCast(e_cnt), K_DIM, S2_KG }, .float32, false);
        defer ws2.deinit();
        var w2_i8 = try allocGuarded(ctx, &.{ @intCast(e_cnt), K_DIM, INTER_DIM }, .int8, false);
        defer w2_i8.deinit();
        var act_q = try allocGuarded(ctx, &.{ @intCast(total_pairs), INTER_DIM }, .int8, false);
        defer act_q.deinit();
        var act_s = try allocGuarded(ctx, &.{ S2_KG, @intCast(total_pairs) }, .float32, false);
        defer act_s.deinit();
        var y_v1 = try allocGuarded(ctx, &.{ @intCast(m_rows), K_DIM }, .int32, false);
        defer y_v1.deinit();
        var y_v2 = try allocGuarded(ctx, &.{ @intCast(m_rows), K_DIM }, .int32, true);
        defer y_v2.deinit();
        var ovf_idx_v1 = try allocGuarded(ctx, &.{S2_MAX_OVF}, .uint32, false);
        defer ovf_idx_v1.deinit();
        var ovf_val_v1 = try allocGuarded(ctx, &.{S2_MAX_OVF}, .int32, false);
        defer ovf_val_v1.deinit();
        var ovf_cnt_v1 = try allocGuarded(ctx, &.{1}, .uint32, false);
        defer ovf_cnt_v1.deinit();
        var ovf_idx_v2 = try allocGuarded(ctx, &.{S2_MAX_OVF}, .uint32, true);
        defer ovf_idx_v2.deinit();
        var ovf_val_v2 = try allocGuarded(ctx, &.{S2_MAX_OVF}, .int32, true);
        defer ovf_val_v2.deinit();
        var ovf_cnt_v2 = try allocGuarded(ctx, &.{1}, .uint32, true);
        defer ovf_cnt_v2.deinit();

        fillRandomBytes(seed_base ^ 0x6666, w2_pack.slice(u8));
        fillRandomBytes(seed_base ^ 0x7777, std.mem.sliceAsBytes(ms2.slice(u64)));
        fillRandomF32(seed_base ^ 0x8888, ws2.slice(f32), 0.002 * scale_mul, 0.006 * scale_mul);
        fillRandomBytes(seed_base ^ 0x9999, std.mem.sliceAsBytes(act_q.slice(i8)));
        fillRandomF32(seed_base ^ 0xAAAA, act_s.slice(f32), 0.003 * scale_mul, 0.005 * scale_mul);
        @memset(y_v1.slice(i32), 0);
        @memset(y_v2.slice(i32), 0);
        @memset(ovf_idx_v1.slice(u32), 0);
        @memset(ovf_val_v1.slice(i32), 0);
        @memset(ovf_cnt_v1.slice(u32), 0);
        @memset(ovf_idx_v2.slice(u32), 0);
        @memset(ovf_val_v2.slice(i32), 0);
        @memset(ovf_cnt_v2.slice(u32), 0);

        var v1_unp_w2 = try compileServedV1Unpack(alloc, ctx, w2_math, w2_pack.t, ms2.t, w2_i8.t, @intCast(INTER_DIM), @intCast(e_cnt * K_DIM));
        defer v1_unp_w2.deinit(alloc);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try v1_unp_w2.encode(ctx, &enc, w2_pack.t, ms2.t, w2_i8.t);
        enc.memoryBarrierBuffers();
        _ = try coop.encodeMoeCoopStage2Det5B256(ctx.dev, &ctx.pipelines, &enc, .{
            .act_q = act_q.t, .w_dn = w2_i8.t, .act_s = act_s.t, .ws_dn = ws2.t,
            .tiles = tiles.t, .tcount = tcount.t, .order = order.t, .scores = scores.t,
            .y = y_v1.t, .ovf_idx = ovf_idx_v1.t, .ovf_val = ovf_val_v1.t, .ovf_cnt = ovf_cnt_v1.t,
            .variant = .bm64,
        });
        const res = try coop.encodeMoeCoopStage2Det5Hint4lB256(ctx.dev, &ctx.pipelines, &enc, .{
            .act_q = act_q.t, .w_dn_pack = w2_pack.t, .ms_dn = ms2.t, .act_s = act_s.t, .ws_dn = ws2.t,
            .tiles = tiles.t, .tcount = tcount.t, .order = order.t, .scores = scores.t,
            .y = y_v2.t, .ovf_idx = ovf_idx_v2.t, .ovf_val = ovf_val_v2.t, .ovf_cnt = ovf_cnt_v2.t,
            .variant = .bm64,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const outs = [_]harness.OutputPair{
            .{ .name = "y", .v1 = y_v1.gt, .v2 = y_v2.gt, .zero_init_prefix = true },
            .{ .name = "ovf_cnt", .v1 = ovf_cnt_v1.gt, .v2 = ovf_cnt_v2.gt, .zero_init_prefix = true },
        };
        try harness.verifyAllOutputsExact(&outs, "s2_bm64_vs_v4_3");
        const ovf_n = ovf_cnt_v2.slice(u32)[0];
        if (scale_mul > 1.0) try std.testing.expect(ovf_n > 0);
        try verifyDet5OverflowExact(alloc, "s2_bm64_ovf", ovf_cnt_v1.slice(u32)[0], ovf_idx_v1.slice(u32), ovf_val_v1.slice(i32), ovf_n, ovf_idx_v2.slice(u32), ovf_val_v2.slice(i32));
        std.debug.print("[crossover-PARITY] S2 bm64   M={d} E={d} dist={s} tiles={d} ovf={d} max_tg={d} smem={d}B -> 0-ULP BIT-EXACT\n", .{
            m_rows, e_cnt, @tagName(dist), tc, ovf_n, res.metrics.max_total_threads_per_threadgroup, res.metrics.static_tg_memory_bytes,
        });
    }
}

fn verifyLiveDomainBoundaries(ctx: *qs.Context) !void {
    const e_cnt: usize = 2;
    {
        const dom = coop.STAGE1_HINT4L_DOMAIN;
        for ([_]usize{ dom.min_m - 1, dom.max_m + 1 }) |bad_m| {
            const pairs = bad_m * TOPK;
            var xq = try allocGuarded(ctx, &.{ @intCast(bad_m), K_DIM }, .int8, false);
            defer xq.deinit();
            var wp = try allocGuarded(ctx, &.{ e_cnt, S1_N, K_DIM / 2 }, .uint8, false);
            defer wp.deinit();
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
                .xq = xq.t, .w_gu_pack = wp.t, .ms_gu = ms.t, .xs = xs.t, .ws_gu = ws.t,
                .tiles = tiles.t, .tcount = tcount.t, .rmap = rmap.t, .act_sw = act_sw.t,
            });
            enc.end();
            try std.testing.expectError(error.InvalidShape, res);
        }
        std.debug.print("[crossover-PARITY] S1 live contract refuses M={d} and M={d} (domain {d}..{d}) PASS\n", .{
            dom.min_m - 1, dom.max_m + 1, dom.min_m, dom.max_m,
        });
    }
    {
        const dom = coop.STAGE2_HINT4L_BM64_DOMAIN;
        for ([_]usize{ dom.min_m - 1, dom.max_m + 1 }) |bad_m| {
            const pairs = bad_m * TOPK;
            var aq = try allocGuarded(ctx, &.{ @intCast(pairs), INTER_DIM }, .int8, false);
            defer aq.deinit();
            var wp = try allocGuarded(ctx, &.{ e_cnt, K_DIM, INTER_DIM / 2 }, .uint8, false);
            defer wp.deinit();
            var ms = try allocGuarded(ctx, &.{ e_cnt, K_DIM, S2_KG }, .uint64, false);
            defer ms.deinit();
            var as_t = try allocGuarded(ctx, &.{ S2_KG, @intCast(pairs) }, .float32, false);
            defer as_t.deinit();
            var ws = try allocGuarded(ctx, &.{ e_cnt, K_DIM, S2_KG }, .float32, false);
            defer ws.deinit();
            var tiles = try allocGuarded(ctx, &.{ 64, 4 }, .uint32, false);
            defer tiles.deinit();
            var tcount = try allocGuarded(ctx, &.{1}, .uint32, false);
            defer tcount.deinit();
            var order = try allocGuarded(ctx, &.{@intCast(pairs)}, .uint32, false);
            defer order.deinit();
            var scores = try allocGuarded(ctx, &.{@intCast(pairs)}, .bfloat16, false);
            defer scores.deinit();
            var y = try allocGuarded(ctx, &.{ @intCast(bad_m), K_DIM }, .int32, true);
            defer y.deinit();
            var ovf_idx = try allocGuarded(ctx, &.{S2_MAX_OVF}, .uint32, true);
            defer ovf_idx.deinit();
            var ovf_val = try allocGuarded(ctx, &.{S2_MAX_OVF}, .int32, true);
            defer ovf_val.deinit();
            var ovf_cnt = try allocGuarded(ctx, &.{1}, .uint32, true);
            defer ovf_cnt.deinit();

            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            const res = coop.encodeMoeCoopStage2Det5Hint4lB256(ctx.dev, &ctx.pipelines, &enc, .{
                .act_q = aq.t, .w_dn_pack = wp.t, .ms_dn = ms.t, .act_s = as_t.t, .ws_dn = ws.t,
                .tiles = tiles.t, .tcount = tcount.t, .order = order.t, .scores = scores.t,
                .y = y.t, .ovf_idx = ovf_idx.t, .ovf_val = ovf_val.t, .ovf_cnt = ovf_cnt.t,
                .variant = .bm64,
            });
            enc.end();
            try std.testing.expectError(error.InvalidShape, res);
        }
        std.debug.print("[crossover-PARITY] S2 live contract refuses M={d} and M={d} (domain {d}..{d}) PASS\n", .{
            dom.min_m - 1, dom.max_m + 1, dom.min_m, dom.max_m,
        });
    }
}

fn verifyStage1DualWbMutants(alloc: std.mem.Allocator, ctx: *qs.Context, w13_math: qs.MathMode) !void {
    const m_rows: usize = coop.STAGE1_HINT4L_DOMAIN.min_m;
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
    var order = try allocGuarded(ctx, &.{@intCast(total_pairs)}, .uint32, false);
    defer order.deinit();
    var out_v1 = try allocGuarded(ctx, &.{ @intCast(total_pairs), INTER_DIM }, .bfloat16, false);
    defer out_v1.deinit();
    var out_v2 = try allocGuarded(ctx, &.{ @intCast(total_pairs), INTER_DIM }, .bfloat16, true);
    defer out_v2.deinit();

    var v1_unp = try compileServedV1Unpack(alloc, ctx, w13_math, w_pack.t, ms.t, w_i8.t, @intCast(K_DIM), @intCast(e_cnt * S1_N));
    defer v1_unp.deinit(alloc);

    fillRandomBytes(0xD101, std.mem.sliceAsBytes(xq.slice(i8)));
    fillRandomBytes(0xD102, w_pack.slice(u8));
    fillRandomBytes(0xD103, std.mem.sliceAsBytes(ms.slice(u64)));
    fillRandomF32(0xD104, ws.slice(f32), 0.002, 0.006);
    fillRandomF32(0xD105, xs.slice(f32), 0.003, 0.005);
    fillRoutingPairs(total_pairs, e_cnt, .edge_counts, inds.slice(u32), null);
    _ = try buildCoopTiles(alloc, inds.slice(u32), e_cnt, tiles.slice(u32), tcount.slice(u32), rmap.slice(u32), order.slice(u32));

    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try v1_unp.encode(ctx, &enc, w_pack.t, ms.t, w_i8.t);
        enc.memoryBarrierBuffers();
        _ = try coop.encodeMoeCoopStage1DirectB256(ctx.dev, &ctx.pipelines, &enc, .{
            .xq = xq.t, .w_gu = w_i8.t, .xs = xs.t, .ws_gu = ws.t,
            .tiles = tiles.t, .tcount = tcount.t, .rmap = rmap.t, .act_sw = out_v1.t,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }

    const MutCtx = struct { spec: coop.CoopStage1Hint4lSpec, variant: coop.Stage1Hint4lVariant };
    const dispatchFn = struct {
        fn run(c: *qs.Context, pso: qs.Pipeline, u: MutCtx) !void {
            var cb = try c.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try coop.encodeMoeCoopStage1Hint4lB256VariantWithPso(&enc, pso, u.spec, u.variant);
            enc.end();
            _ = try cb.commitAndWait();
        }
    }.run;

    const outs = [_]harness.OutputPair{.{ .name = "act_sw", .v1 = out_v1.gt, .v2 = out_v2.gt }};
    const cases_ko32 = [_]harness.MutantExpectation{
        .{
            .patch = .{
                .name = "stage1_ko32_m4_g0_mask_bug",
                .site_class = .quantization,
                .needle = "const uint m4_g0 = uint((m64_g0 >> sh) & 0xFul);",
                .replacement = "const uint m4_g0 = uint((m64_g0 >> sh) & 0x7ul);",
            },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1000 }},
            .min_total_kills = 1000,
        },
        .{
            .patch = .{
                .name = "stage1_ko32_nibble_shift_bug",
                .site_class = .indexing,
                .needle = "(uint(uchar(lut[(a >> 4) & 0xFu])) << 8) |",
                .replacement = "(uint(uchar(lut[(a >> 8) & 0xFu])) << 8) |",
            },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1000 }},
            .min_total_kills = 1000,
        },
    };
    const cases_ko64 = [_]harness.MutantExpectation{
        .{
            .patch = .{
                .name = "stage1_ko64_m4_u0_mask_bug",
                .site_class = .quantization,
                .needle = "const uint m4_u0 = uint((m64_u0 >> sh) & 0xFul);",
                .replacement = "const uint m4_u0 = uint((m64_u0 >> sh) & 0x7ul);",
            },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1000 }},
            .min_total_kills = 1000,
        },
        .{
            .patch = .{
                .name = "stage1_ko64_up_row_meta_bug",
                .site_class = .stride,
                .needle = "m64_g0, m64_u0, m64_g1, m64_u1,",
                .replacement = "m64_g0, m64_g0, m64_g1, m64_u1,",
            },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1000 }},
            .min_total_kills = 1000,
        },
    };
    const spec_mut: coop.CoopStage1Hint4lSpec = .{
        .xq = xq.t, .w_gu_pack = w_pack.t, .ms_gu = ms.t, .xs = xs.t, .ws_gu = ws.t,
        .tiles = tiles.t, .tcount = tcount.t, .rmap = rmap.t, .act_sw = out_v2.t,
    };
    try harness.runGpuMutantSuite(
        MutCtx, alloc, ctx, "Stage1Hint4lKo32F2",
        coop.COOP_STAGE1_HINT4L_KO32_BUNDLE.fn_name_z,
        coop.COOP_STAGE1_HINT4L_KO32_BUNDLE.msl_source.?,
        coop.COOP_STAGE1_HINT4L_KO32_BUNDLE.math_mode,
        &outs, &cases_ko32, .{ .spec = spec_mut, .variant = .ko32_f2 }, dispatchFn,
    );
    try harness.runGpuMutantSuite(
        MutCtx, alloc, ctx, "Stage1Hint4lKo64F1",
        coop.COOP_STAGE1_HINT4L_KO64_BUNDLE.fn_name_z,
        coop.COOP_STAGE1_HINT4L_KO64_BUNDLE.msl_source.?,
        coop.COOP_STAGE1_HINT4L_KO64_BUNDLE.math_mode,
        &outs, &cases_ko64, .{ .spec = spec_mut, .variant = .ko64_f1 }, dispatchFn,
    );
    std.debug.print("[crossover-MUTANTS] 4/4 Stage-1 K-outer (ko32_f2 + ko64_f1) GPU source mutants KILLED PASS\n", .{});
}

test "gpu-moe-inline-crossover-parity: 0-ULP S1 (ko32_f2 + ko64_f1) & S2 (bm64) parity + boundaries + 4 S1 mutants" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();

    const w13_math = try harness.servedMathModeForPipeline(SERVED_UNPACK_W13_PIPELINE);
    const w2_math = try harness.servedMathModeForPipeline(SERVED_UNPACK_W2_PIPELINE);

    try verifyLiveDomainBoundaries(&ctx);

    const s1_ko32_max = coop.STAGE1_HINT4L_KO32_MAX_M;
    const s1_max = coop.STAGE1_HINT4L_DOMAIN.max_m;
    const s2_max = coop.STAGE2_HINT4L_BM64_DOMAIN.max_m;
    const test_ms = [_]struct { m: usize, dist: RouteDist, scale: f32 }{
        .{ .m = 512, .dist = .edge_counts, .scale = 5.0 },
        .{ .m = s1_ko32_max, .dist = .qwen4_skewed, .scale = 1.0 },
        .{ .m = @min(s1_ko32_max + 1, s1_max), .dist = .qwen4_skewed, .scale = 1.0 },
        .{ .m = s1_max, .dist = .qwen4_skewed, .scale = 1.0 },
        .{ .m = s2_max, .dist = .qwen4_skewed, .scale = 1.0 },
    };
    for (test_ms, 0..) |tc, idx| {
        if (idx == 4 and s2_max == s1_max) continue;
        try verifyParityCase(alloc, &ctx, w13_math, w2_math, tc.m, E_SERVED, tc.dist, tc.scale);
    }

    try verifyStage1DualWbMutants(alloc, &ctx, w13_math);
}
