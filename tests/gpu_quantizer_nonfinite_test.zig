// SPDX-License-Identifier: Apache-2.0
//! Every kernel that computes or reads an int8 scale outside `groups/quant` keeps a NaN or an Inf (turbonax#230).
//!
//! Each case runs a kernel on finite input, then again with one NaN, +Inf or -Inf in the input. The scales that depend
//! on that value must not be finite (a NaN must stay a NaN), and every other output element keeps its bits. The K/V
//! statistics and the V quantizers run together with the attention kernel that reads their result.

const std = @import("std");
const qs = @import("quicksilver");
const hc = @import("turbonax_hc");
const nax_int8 = @import("turbonax_nax_int8");
const qsa = @import("turbonax_qsa");
const attn = @import("turbonax_attn");
const harness = @import("gpu_gate_harness.zig");

/// Selects the elements `i` of an output with `lo <= (i / div) % mod < hi`.
const Term = struct {
    div: usize = 1,
    mod: usize = std.math.maxInt(usize),
    lo: usize = 0,
    hi: usize = std.math.maxInt(usize),

    fn one(div: usize, mod: usize, v: usize) Term {
        return .{ .div = div, .mod = mod, .lo = v, .hi = v + 1 };
    }
    fn at(i: usize) Term {
        return .{ .lo = i, .hi = i + 1 };
    }
    /// The codes of block `i`.
    fn block256(i: usize) Term {
        return .{ .div = 256, .lo = i, .hi = i + 1 };
    }
};
const ALL = [_]Term{};

const Output = struct {
    name: []const u8,
    t: qs.Tensor,
    /// Elements that depend on the planted value: all terms must match. `null`: none.
    hit: ?[]const Term = null,
    /// The hit elements are scales or attention outputs, which must show the NaN or Inf. False for int8 codes.
    shows: bool = true,

    fn isHit(self: Output, i: usize) bool {
        for (self.hit orelse return false) |c| {
            const v = (i / c.div) % c.mod;
            if (v < c.lo or v >= c.hi) return false;
        }
        return true;
    }
};

fn loadF32(t: qs.Tensor, i: usize) f32 {
    return switch (t.dtype) {
        .float32 => t.hostSlice(f32).?[i],
        .bfloat16 => harness.bf16BitsToF32(t.hostSlice(u16).?[i]),
        .float16 => @floatCast(@as(f16, @bitCast(t.hostSlice(u16).?[i]))),
        else => unreachable,
    };
}

fn storeF32(t: qs.Tensor, i: usize, v: f32) void {
    switch (t.dtype) {
        .float32 => t.hostSlice(f32).?[i] = v,
        .bfloat16 => t.hostSlice(u16).?[i] = harness.f32ToBf16Bits(v),
        .float16 => t.hostSlice(u16).?[i] = @bitCast(@as(f16, @floatCast(v))),
        else => unreachable,
    }
}

fn bytesOf(t: qs.Tensor) []u8 {
    const p: [*]u8 = @ptrCast(t.hostPtr().?);
    return p[0..t.nbytes()];
}

const Rig = struct {
    ctx: *qs.Context,
    arena: *qs.Arena,
    seed: u64 = 1,
    checked: usize = 0,
    /// Outputs that lost a planted value or changed elsewhere. Counted, so that one run names every broken kernel.
    failed: usize = 0,

    fn alloc(self: *Rig, shape: []const i32, dtype: qs.DType) !qs.Tensor {
        return self.arena.allocTensor(shape, dtype);
    }

    /// Finite values: floats in `[-1, 1) * scale`, codes in `[-127, 127]`.
    fn input(self: *Rig, shape: []const i32, dtype: qs.DType, scale: f32) !qs.Tensor {
        const t = try self.alloc(shape, dtype);
        var rng = std.Random.DefaultPrng.init(self.seed);
        self.seed += 1;
        const r = rng.random();
        const n = t.nbytes() / dtype.byteSize();
        if (dtype == .int8) {
            for (t.hostSlice(i8).?[0..n]) |*x| x.* = r.intRangeAtMost(i8, -127, 127);
        } else {
            for (0..n) |i| storeF32(t, i, (r.float(f32) * 2.0 - 1.0) * scale);
        }
        return t;
    }

    /// Positive scales.
    fn scales(self: *Rig, shape: []const i32) !qs.Tensor {
        const t = try self.input(shape, .float32, 0.01);
        for (t.hostSlice(f32).?) |*x| x.* = @abs(x.*) + 0.001;
        return t;
    }

    fn run(self: *Rig, spec: anytype, comptime encode: anytype) !void {
        var cb = try self.ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try encode(self.ctx, &enc, spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    fn check(
        self: *Rig,
        label: []const u8,
        spec: anytype,
        comptime encode: anytype,
        planted: qs.Tensor,
        at: usize,
        outputs: []const Output,
    ) !void {
        const allocator = std.testing.allocator;
        var clean: [8][]u8 = undefined;
        var n_clean: usize = 0;
        defer for (clean[0..n_clean]) |c| allocator.free(c);

        try self.run(spec, encode);
        var showing: usize = 0;
        for (outputs) |o| {
            clean[n_clean] = try allocator.dupe(u8, bytesOf(o.t));
            n_clean += 1;
            if (o.hit == null or !o.shows) continue;
            for (0..o.t.nbytes() / o.t.dtype.byteSize()) |i| if (o.isHit(i)) {
                showing += 1;
                try std.testing.expect(std.math.isFinite(loadF32(o.t, i)));
            };
        }
        try std.testing.expect(showing > 0);

        const before = loadF32(planted, at);
        defer storeF32(planted, at, before);
        for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad| {
            storeF32(planted, at, bad);
            try self.run(spec, encode);
            for (outputs, clean[0..n_clean]) |o, c| {
                const size = o.t.dtype.byteSize();
                const now = bytesOf(o.t);
                for (0..now.len / size) |i| {
                    if (o.isHit(i)) {
                        if (!o.shows) continue;
                        const v = loadF32(o.t, i);
                        if (if (std.math.isNan(bad)) std.math.isNan(v) else !std.math.isFinite(v)) continue;
                        std.debug.print("[FAIL {s}] planted {d}: {s}[{d}] = {d}\n", .{ label, bad, o.name, i, v });
                        self.failed += 1;
                        break;
                    }
                    if (std.mem.eql(u8, now[i * size ..][0..size], c[i * size ..][0..size])) continue;
                    std.debug.print("[FAIL {s}] planted {d}: {s}[{d}] changed\n", .{ label, bad, o.name, i });
                    self.failed += 1;
                    break;
                }
            }
        }
        self.checked += 1;
    }
};

fn hcSiluQuantRfPart(rig: *Rig) !void {
    const m = 65;
    const spec: hc.HcSiluQuantRfPartSpec = .{
        .down_part = try rig.input(&.{ 4, m, 256 }, .float16, 0.5),
        .act_q = try rig.alloc(&.{ m, 256 }, .int8),
        .act_s = try rig.alloc(&.{m}, .float32),
    };
    try rig.check("HcSiluQuantRfPart", spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: hc.HcSiluQuantRfPartSpec) !void {
            _ = try hc.encodeHcSiluQuantRfPart(c.dev, &c.pipelines, e, s);
        }
    }.f, spec.down_part, (m + 37) * 256 + 100, &.{
        .{ .name = "act_s", .t = spec.act_s, .hit = &.{.at(37)} },
        .{ .name = "act_q", .t = spec.act_q, .hit = &.{.one(256, m, 37)}, .shows = false },
    });
}

fn hcPrefillDown(rig: *Rig, with_write: bool, with_inj: bool) !void {
    const m = 33;
    const spec: hc.HcPrefillDownSpec = .{
        .h_in = try rig.input(&.{ m, 4, 2048 }, .bfloat16, 1.0),
        .norm_w = try rig.input(&.{ 4, 2048 }, .bfloat16, 1.0),
        .down_q = try rig.input(&.{ 256, 8192 }, .int8, 1.0),
        .down_s = try rig.scales(&.{ 32, 256 }),
        .inj_w = if (with_inj) try rig.input(&.{ 8192, 4 }, .bfloat16, 0.1) else null,
        .prev_out = if (with_write) try rig.input(&.{ m, 2048 }, .bfloat16, 1.0) else null,
        .prev_inj = if (with_write) try rig.input(&.{ m, 4 }, .bfloat16, 1.0) else null,
        .h_next = if (with_write) try rig.alloc(&.{ m, 4, 2048 }, .bfloat16) else null,
        .inv_rms = try rig.alloc(&.{ m, 4 }, .float32),
        .down_part = try rig.alloc(&.{ 4, m, 256 }, .float16),
        .inj_part = if (with_inj) try rig.alloc(&.{ 4, m, 4 }, .float32) else null,
    };
    // The kernel keeps its scales to itself. A NaN in `h_in` also shows in `inv_rms`, one in the norm weights does not.
    var outs: [4]Output = undefined;
    outs[0] = .{ .name = "down_part", .t = spec.down_part, .hit = &.{.one(m * 256, 4, 2)} };
    outs[1] = .{ .name = "inv_rms", .t = spec.inv_rms };
    var n: usize = 2;
    if (spec.inj_part) |t| {
        outs[n] = .{ .name = "inj_part", .t = t, .hit = &.{.one(m * 4, 4, 2)} };
        n += 1;
    }
    if (spec.h_next) |t| {
        outs[n] = .{ .name = "h_next", .t = t };
        n += 1;
    }
    try rig.check(if (with_write) "HcPrefillDown write" else "HcPrefillDown", spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: hc.HcPrefillDownSpec) !void {
            _ = try hc.encodeHcPrefillDown(c.dev, &c.pipelines, e, s);
        }
    }.f, spec.norm_w, 2 * 2048 + 1000, outs[0..n]);
}

fn hcSmallMNormQuant(rig: *Rig, full: bool) !void {
    const m = 9;
    const Spec = hc.legacy_hc.HcSmallMNormQuantSpec;
    const spec: Spec = .{
        .h_in = try rig.input(&.{ m, 4, 2048 }, .bfloat16, 1.0),
        .norm_w = try rig.input(&.{ 4, 2048 }, .bfloat16, 1.0),
        .inj_w = if (full) try rig.input(&.{ 8192, 4 }, .bfloat16, 0.1) else null,
        .prev_out = if (full) try rig.input(&.{ m, 2048 }, .bfloat16, 1.0) else null,
        .prev_inj = if (full) try rig.input(&.{ m, 4 }, .bfloat16, 1.0) else null,
        .h_next = if (full) try rig.alloc(&.{ m, 4, 2048 }, .bfloat16) else null,
        .inv_rms = try rig.alloc(&.{ m, 4 }, .float32),
        .xq = try rig.alloc(&.{ m, 8192 }, .int8),
        .xs = try rig.alloc(&.{ 32, m }, .float32),
        .inj_part = if (full) try rig.alloc(&.{ 4, m, 4 }, .float32) else null,
    };
    const block = 2 * 8 + 3;
    try rig.check("HcSmallMNormQuant", spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: Spec) !void {
            _ = try hc.legacy_hc.encodeHcSmallMNormQuant(c.dev, &c.pipelines, e, s);
        }
    }.f, spec.norm_w, 2 * 2048 + 3 * 256 + 100, &.{
        .{ .name = "xs", .t = spec.xs, .hit = &.{.one(m, 32, block)} },
        .{ .name = "xq", .t = spec.xq, .hit = &.{.one(256, 32, block)}, .shows = false },
        .{ .name = "inv_rms", .t = spec.inv_rms },
    });
}

fn hcSmallMSiluQuantRf(rig: *Rig, sk: i32) !void {
    const m = 9;
    const Spec = hc.legacy_hc.HcSmallMSiluQuantRfF16Spec;
    const spec: Spec = .{
        .down_part = try rig.input(&.{ sk, m, 256 }, .float16, 0.5),
        .act_q = try rig.alloc(&.{ m, 256 }, .int8),
        .act_s = try rig.alloc(&.{m}, .float32),
    };
    try rig.check("HcSmallMSiluQuantRf", spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: Spec) !void {
            _ = try hc.legacy_hc.encodeHcSmallMSiluQuantRfF16(c.dev, &c.pipelines, e, s);
        }
    }.f, spec.down_part, (m + 5) * 256 + 200, &.{
        .{ .name = "act_s", .t = spec.act_s, .hit = &.{.at(5)} },
        .{ .name = "act_q", .t = spec.act_q, .hit = &.{.one(256, m, 5)}, .shows = false },
    });
}

fn moeDenseStage1(rig: *Rig) !void {
    const m = 33;
    const Spec = nax_int8.moe_dense_stage1.DenseStage1Spec;
    const spec: Spec = .{
        .xq = try rig.input(&.{ m, 2048 }, .int8, 1.0),
        .w_gu = try rig.input(&.{ 1024, 2048 }, .int8, 1.0),
        .xs = try rig.scales(&.{ 8, m }),
        .ws_gu = try rig.scales(&.{ 8, 1024 }),
        .act_q = try rig.alloc(&.{ m, 512 }, .int8),
        .act_s = try rig.alloc(&.{ 2, m }, .float32),
    };
    const encode = struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: Spec) !void {
            _ = try nax_int8.encodeMoeDenseStage1SwigluQuantB256(c.dev, &c.pipelines, e, s);
        }
    }.f;
    try rig.check("MoeDenseStage1 weight", spec, encode, spec.ws_gu, 3 * 1024 + 512 + 300, &.{
        .{ .name = "act_s", .t = spec.act_s, .hit = &.{.one(m, 2, 1)} },
        .{ .name = "act_q", .t = spec.act_q, .hit = &.{.one(256, 2, 1)}, .shows = false },
    });
    try rig.check("MoeDenseStage1 row", spec, encode, spec.xs, 2 * m + 5, &.{
        .{ .name = "act_s", .t = spec.act_s, .hit = &.{.one(1, m, 5)} },
        .{ .name = "act_q", .t = spec.act_q, .hit = &.{.one(512, m, 5)}, .shows = false },
    });
}

fn moeCoopStage1Pre(rig: *Rig) !void {
    const n_tiles = 4;
    const per_tile = 19;
    const rows = n_tiles * per_tile;
    const Spec = nax_int8.legacy_moe.MoeCoopStage1PreB256Spec;
    const spec: Spec = .{
        .xq = try rig.input(&.{ rows, 2048 }, .int8, 1.0),
        .w_gu = try rig.input(&.{ n_tiles, 1024, 2048 }, .int8, 1.0),
        .xs = try rig.scales(&.{ 8, rows }),
        .ws_gu = try rig.scales(&.{ n_tiles, 1024, 8 }),
        .tiles = try rig.alloc(&.{ n_tiles, 4 }, .uint32),
        .tcount = try rig.alloc(&.{1}, .uint32),
        .act_q = try rig.alloc(&.{ rows, 512 }, .int8),
        .act_s = try rig.alloc(&.{ 2, rows }, .float32),
        .max_tiles = n_tiles,
    };
    for (0..n_tiles) |t| spec.tiles.hostSlice(u32).?[t * 4 ..][0..4].* = .{ @intCast(t * per_tile), @intCast(t), per_tile, 0 };
    spec.tcount.hostSlice(u32).?[0] = n_tiles;
    try rig.check("MoeCoopStage1PreB256", spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: Spec) !void {
            _ = try nax_int8.legacy_moe.encodeMoeCoopStage1PreB256(c.dev, &c.pipelines, e, s);
        }
    }.f, spec.xs, 2 * rows + 25, &.{
        .{ .name = "act_s", .t = spec.act_s, .hit = &.{.one(1, rows, 25)} },
        .{ .name = "act_q", .t = spec.act_q, .hit = &.{.one(512, rows, 25)}, .shows = false },
    });
}

fn moeSwigluQuant(rig: *Rig) !void {
    const m = 9;
    const Spec = nax_int8.legacy_moe.MoeSwigluQuantSpec;
    const spec: Spec = .{
        .y1 = try rig.input(&.{ m, 1024 }, .bfloat16, 2.0),
        .act_q = try rig.alloc(&.{ m, 512 }, .int8),
        .act_s = try rig.alloc(&.{ 2, m }, .float32),
    };
    try rig.check("MoeSwigluQuant", spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: Spec) !void {
            _ = try nax_int8.legacy_moe.encodeMoeSwigluQuant(c.dev, &c.pipelines, e, s);
        }
    }.f, spec.y1, 4 * 1024 + 512 + 300, &.{
        .{ .name = "act_s", .t = spec.act_s, .hit = &.{.at(m + 4)} },
        .{ .name = "act_q", .t = spec.act_q, .hit = &.{.block256(4 * 2 + 1)}, .shows = false },
    });
}

fn attnGateMulQuant(rig: *Rig) !void {
    const m = 17;
    const Spec = qsa.AttnGateMulQuantPrefillSpec;
    const spec: Spec = .{
        .attn_out = try rig.input(&.{ 1, 16, m, 256 }, .bfloat16, 1.0),
        .q_proj = try rig.input(&.{ m, 8192 }, .bfloat16, 1.0),
        .xq = try rig.alloc(&.{ m, 4096 }, .int8),
        .xs = try rig.alloc(&.{ 16, m }, .float32),
    };
    try rig.check("QsaAttnGateMulQuantPrefill", spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: Spec) !void {
            _ = try qsa.encodeAttnGateMulQuantPrefill(c.dev, &c.pipelines, e, s);
        }
    }.f, spec.attn_out, (5 * m + 6) * 256 + 77, &.{
        .{ .name = "xs", .t = spec.xs, .hit = &.{.at(5 * m + 6)} },
        .{ .name = "xq", .t = spec.xq, .hit = &.{.block256(6 * 16 + 5)}, .shows = false },
    });
}

fn attnPrefillQkvPrep(rig: *Rig) !void {
    const s_len = 64;
    const Spec = qsa.AttnPrefillQkvPrepSpec;
    const spec: Spec = .{
        .q_proj = try rig.input(&.{ s_len, 8192 }, .bfloat16, 1.0),
        .k_proj = try rig.input(&.{ s_len, 512 }, .bfloat16, 1.0),
        .v_proj = try rig.input(&.{ s_len, 512 }, .bfloat16, 1.0),
        .q_norm = try rig.input(&.{256}, .bfloat16, 1.0),
        .k_norm = try rig.input(&.{256}, .bfloat16, 1.0),
        .q_q = try rig.alloc(&.{ 1, 16, s_len, 256 }, .int8),
        .q_s = try rig.alloc(&.{16 * s_len}, .float32),
        .ok = try rig.alloc(&.{ 1, 2, s_len, 256 }, .bfloat16),
        .ov = try rig.alloc(&.{ 1, 2, s_len, 256 }, .bfloat16),
        .offset = 0,
        .rope_theta = 1e6,
        .eps = 1e-6,
    };
    const encode = struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: Spec) !void {
            _ = try qsa.encodeAttnPrefillQkvPrepQuant(c.dev, &c.pipelines, e, s);
        }
    }.f;
    // An Inf in Q makes 1/rms 0: one NaN, and zeros in the rest of the row.
    const row = 3 * s_len + 10;
    try rig.check("QsaAttnPrefillQkvPrep q", spec, encode, spec.q_proj, 10 * 8192 + 3 * 512 + 200, &.{
        .{ .name = "q_s", .t = spec.q_s, .hit = &.{.at(row)} },
        .{ .name = "q_q", .t = spec.q_q, .hit = &.{.block256(row)}, .shows = false },
        .{ .name = "ok", .t = spec.ok },
        .{ .name = "ov", .t = spec.ov },
    });
    // Column 40 takes part in the rotary embedding.
    try rig.check("QsaAttnPrefillQkvPrep q_norm", spec, encode, spec.q_norm, 40, &.{
        .{ .name = "q_s", .t = spec.q_s, .hit = &ALL },
        .{ .name = "ok", .t = spec.ok },
        .{ .name = "ov", .t = spec.ov },
    });
}

fn int8RowQuant(rig: *Rig, comptime d: usize) !void {
    const m = 9;
    const spec: qsa.int8.Int8RowQuantBuffers = .{
        .src = try rig.input(&.{ m, d }, .bfloat16, 1.0),
        .q_out = try rig.alloc(&.{ m, d }, .int8),
        .s_out = try rig.alloc(&.{m}, .float32),
    };
    try rig.check(if (d == 128) "Int8RowQuant" else "Int8RowQuant256", spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: qsa.int8.Int8RowQuantBuffers) !void {
            const encode = if (d == 128) qsa.int8.encodeInt8RowQuant else qsa.int8.encodeInt8RowQuantD256;
            _ = try encode(c.dev, &c.pipelines, e, s);
        }
    }.f, spec.src, 4 * d + 61, &.{
        .{ .name = "s_out", .t = spec.s_out, .hit = &.{.at(4)} },
        .{ .name = "q_out", .t = spec.q_out, .hit = &.{.one(d, m, 4)}, .shows = false },
    });
}

const KV_LEN = 640;
const N_SPLITS = 3; // one split per 256 tokens
const Q_LEN = 8;

const KvChain = struct {
    k: qs.Tensor,
    v: qs.Tensor,
    part: qs.Tensor,
    k_mu: qs.Tensor,
    vm: qs.Tensor,
    kq: qs.Tensor,
    ks: qs.Tensor,
    vq: qs.Tensor,
    blk_kv: bool,
    q_q: qs.Tensor,
    q_s: qs.Tensor,
    blocks: qs.Tensor,
    out: qs.Tensor,

    /// Statistics per split, their merge, the K/V quantizer, and (block layout) the sparse attention.
    fn encode(c: *qs.Context, e: *qs.Encoder, s: KvChain) !void {
        _ = try qsa.encodeKvStatsPart(c.dev, &c.pipelines, e, .{ .k = s.k, .v = s.v, .part = s.part });
        e.memoryBarrierBuffers();
        _ = try qsa.encodeKvStatsMerge(c.dev, &c.pipelines, e, .{ .part = s.part, .k_mu = s.k_mu, .vm = s.vm, .k_len = KV_LEN });
        e.memoryBarrierBuffers();
        _ = try qsa.encodeKvPrep256(c.dev, &c.pipelines, e, .{
            .k = s.k, .v = s.v, .k_mu = s.k_mu, .vm = s.vm, .kq = s.kq, .ks = s.ks, .vq = s.vq, .blk_kv = s.blk_kv,
        });
        if (!s.blk_kv) return;
        e.memoryBarrierBuffers();
        _ = try qsa.prefill.encodePrefillNaxI8Paired(c.dev, &c.pipelines, e, .{
            .q_q = s.q_q,
            .q_s = s.q_s,
            .k_q = s.kq,
            .k_s = s.ks,
            .v_q = s.vq,
            .blocks = s.blocks,
            .vm = s.vm,
            .out = s.out,
            .offset = KV_LEN - Q_LEN,
            .k_len = KV_LEN,
            .scale = 1.0 / 16.0,
            .h_blk_stride = KV_LEN / 4,
        });
    }
};

fn kvChain(rig: *Rig, blk_kv: bool) !void {
    const s: KvChain = .{
        .k = try rig.input(&.{ 1, 2, KV_LEN, 256 }, .bfloat16, 1.0),
        .v = try rig.input(&.{ 1, 2, KV_LEN, 256 }, .bfloat16, 1.0),
        .part = try rig.alloc(&.{ 2, 2, N_SPLITS, 256 }, .float32),
        .k_mu = try rig.alloc(&.{ 1, 2, 256 }, .float32),
        .vm = try rig.alloc(&.{ 1, 2, 256 }, .float32),
        .kq = try rig.alloc(&.{ 1, 2, KV_LEN, 256 }, .int8),
        .ks = try rig.alloc(&.{2 * KV_LEN}, .float32),
        .vq = try rig.alloc(&.{ 1, 2, KV_LEN, 256 }, .int8),
        .blk_kv = blk_kv,
        .q_q = try rig.input(&.{ 1, 16, Q_LEN, 256 }, .int8, 1.0),
        .q_s = try rig.scales(&.{16 * Q_LEN}),
        .blocks = try rig.alloc(&.{ 1, Q_LEN, 512 }, .int32),
        .out = try rig.alloc(&.{ 1, 16, Q_LEN, 256 }, .bfloat16),
    };
    @memset(s.blocks.hostSlice(i32).?, std.math.maxInt(i32));
    for (0..Q_LEN) |t| for (0..KV_LEN / 4 - 2) |b| {
        s.blocks.hostSlice(i32).?[t * 512 + b] = @intCast(b);
    };
    @memset(s.out.hostSlice(u16).?, 0);

    // Head 1, column 77, tokens in the first and in the last split, in two different simdgroups.
    const head_kv = KV_LEN * 256;
    const per_split = (KV_LEN + N_SPLITS - 1) / N_SPLITS;
    // The block layout stores column 77 (lane 9, byte 5) at 2 * 128 + 8 + 5 of each 1,024 byte block.
    const vq_col: []const Term = if (blk_kv)
        &.{ .one(head_kv, 2, 1), .one(128, 8, 2), .one(1, 32, 13) }
    else
        &.{ .one(head_kv, 2, 1), .one(1, 256, 77) };
    const out_v: ?[]const Term = if (blk_kv) &.{ .{ .div = Q_LEN * 256, .mod = 16, .lo = 8, .hi = 16 }, .one(1, 256, 77) } else null;
    const out_k: ?[]const Term = if (blk_kv) &.{.{ .div = Q_LEN * 256, .mod = 16, .lo = 8, .hi = 16 }} else null;
    for ([_]usize{ 21, KV_LEN - 1 }) |token| {
        const split = token / per_split;
        const at = (KV_LEN + token) * 256 + 77;
        try rig.check("KvStats, KvPrep256 V", s, KvChain.encode, s.v, at, &.{
            .{ .name = "part", .t = s.part, .hit = &.{.at((3 * N_SPLITS + split) * 256 + 77)} },
            .{ .name = "k_mu", .t = s.k_mu },
            .{ .name = "vm", .t = s.vm, .hit = &.{.at(256 + 77)} },
            .{ .name = "kq", .t = s.kq },
            .{ .name = "ks", .t = s.ks },
            .{ .name = "vq", .t = s.vq, .hit = vq_col, .shows = false },
            .{ .name = "out", .t = s.out, .hit = out_v },
        });
        // The mean of K covers the whole cache, so every token of the head shows it.
        try rig.check("KvStats, KvPrep256 K", s, KvChain.encode, s.k, at, &.{
            .{ .name = "part", .t = s.part, .hit = &.{.at((1 * N_SPLITS + split) * 256 + 77)} },
            .{ .name = "k_mu", .t = s.k_mu, .hit = &.{.at(256 + 77)} },
            .{ .name = "vm", .t = s.vm },
            .{ .name = "kq", .t = s.kq, .hit = &.{.one(head_kv, 2, 1)}, .shows = false },
            .{ .name = "ks", .t = s.ks, .hit = &.{.one(KV_LEN, 2, 1)} },
            .{ .name = "vq", .t = s.vq },
            .{ .name = "out", .t = s.out, .hit = out_k },
        });
    }
}

fn denseCausal(rig: *Rig) !void {
    const q_len = 4;
    const k_len = 32;
    const Spec = qsa.legacy_qsa.DenseCausalNaxI8PairedSpec;
    const spec: Spec = .{
        .q_q = try rig.input(&.{ 1, 16, q_len, 256 }, .int8, 1.0),
        .q_s = try rig.scales(&.{16 * q_len}),
        .k_q = try rig.input(&.{ 1, 2, k_len, 256 }, .int8, 1.0),
        .k_s = try rig.scales(&.{2 * k_len}),
        .v_q = try rig.input(&.{ 1, 2, k_len, 256 }, .int8, 1.0),
        .vm = try rig.scales(&.{ 1, 2, 256 }),
        .out = try rig.alloc(&.{ 1, 16, q_len, 256 }, .bfloat16),
        .offset = k_len - q_len,
        .scale = 1.0 / 16.0,
    };
    try rig.check("QsaDenseCausalNaxI8Paired", spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: Spec) !void {
            _ = try qsa.legacy_qsa.encodeDenseCausalNaxI8Paired(c.dev, &c.pipelines, e, s);
        }
    }.f, spec.vm, 256 + 77, &.{
        .{ .name = "out", .t = spec.out, .hit = &.{ .{ .div = q_len * 256, .mod = 16, .lo = 8, .hi = 16 }, .one(1, 256, 77) } },
    });
}

fn attnInt8Quant(rig: *Rig, kind: attn.int8_attn.QuantKind, dtype: qs.DType) !void {
    const h = 2;
    const l = 70;
    const d: usize = kind.headDim();
    const rows: usize = kind.rowsPerBlock();
    const nb = (l + rows - 1) / rows;
    const Spec = struct { bufs: attn.int8_attn.Int8QuantBuffers, meta: attn.int8_attn.Int8QuantMeta };
    const d_i: i32 = @intCast(d);
    const spec: Spec = .{
        .bufs = .{
            .x = try rig.input(&.{ 1, h, l, d_i }, dtype, 1.0),
            .mean = try rig.input(&.{ 1, h, 1, d_i }, dtype, 0.1),
            .q = try rig.alloc(&.{ 1, h, l, d_i }, .int8),
            .scales = try rig.alloc(&.{@intCast(h * nb)}, .float32),
        },
        .meta = .{ .kind = kind, .B = 1, .H = h, .L = l, .contig = true, .eps = 1e-6, .strides = .{ h * l * d_i, l * d_i, d_i, 1 } },
    };
    const encode = struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: Spec) !void {
            _ = try attn.int8_attn.encodeInt8Quant(c.dev, &c.pipelines, e, s.bufs, s.meta);
        }
    }.f;
    const block = 40 / rows;
    const first = l + block * rows;
    try rig.check(@tagName(kind), spec, encode, spec.bufs.x, (l + 40) * d + d - 30, &.{
        .{ .name = "scales", .t = spec.bufs.scales, .hit = &.{.at(nb + block)} },
        .{ .name = "q", .t = spec.bufs.q, .hit = &.{.{ .div = d, .lo = first, .hi = @min(first + rows, 2 * l) }}, .shows = false },
    });
    if (!kind.hasMean()) return;
    try rig.check(@tagName(kind), spec, encode, spec.bufs.mean, d + d - 30, &.{
        .{ .name = "scales", .t = spec.bufs.scales, .hit = &.{.one(nb, h, 1)} },
        .{ .name = "q", .t = spec.bufs.q, .hit = &.{.one(l * d, h, 1)}, .shows = false },
    });
}

/// `AttnInt8Vprep` divides by the V maximum and `attn_flash_int8_d128` multiplies by it.
fn attnVprepFlash(rig: *Rig, dtype: qs.DType) !void {
    const h = 4;
    const kvh = 2;
    const l = 64;
    const Spec = struct { v: qs.Tensor, flash: attn.int8_attn.FlashInt8Buffers };
    const spec: Spec = .{
        .v = try rig.input(&.{ 1, kvh, l, 128 }, dtype, 0.01),
        .flash = .{
            .qi = try rig.input(&.{ 1, h, l, 128 }, .int8, 1.0),
            .ki = try rig.input(&.{ 1, kvh, l, 128 }, .int8, 1.0),
            .vi = try rig.alloc(&.{ 1, kvh, l, 128 }, .int8),
            .qs_buf = try rig.scales(&.{h * l}),
            .ks = try rig.scales(&.{kvh * l / 32}),
            .vm = try rig.scales(&.{ kvh, 128 }),
            .out = try rig.alloc(&.{ l, h * 128 }, dtype),
        },
    };
    @memset(spec.flash.vm.hostSlice(f32).?, 0.01);
    try rig.check("AttnInt8Vprep, attn_flash_int8_d128", spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: Spec) !void {
            _ = try attn.int8_attn.encodeInt8Vprep(c.dev, &c.pipelines, e, .{ .v = s.v, .vm = s.flash.vm, .vi = s.flash.vi }, .{ .kvh = kvh, .L = l });
            e.memoryBarrierBuffers();
            _ = try attn.int8_attn.encodeFlashInt8D128(c.dev, &c.pipelines, e, s.flash, .{ .H = h, .KVH = kvh, .LQ = l, .L = l, .scale = 0.088 });
        }
    }.f, spec.flash.vm, 128 + 77, &.{
        .{ .name = "out", .t = spec.flash.out, .hit = &.{ .{ .div = 128, .mod = h, .lo = 2, .hi = 4 }, .one(1, 128, 77) } },
        .{ .name = "vi", .t = spec.flash.vi, .hit = &.{ .one(l * 128, kvh, 1), .one(1, 128, 77) }, .shows = false },
    });
}

test "gpu-quantizer-nonfinite: a NaN or Inf stays in the int8 scale of every fused quantizer" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();
    var rig: Rig = .{ .ctx = &ctx, .arena = &arena };

    try hcSiluQuantRfPart(&rig);
    try arena.reset();
    for ([_][2]bool{ .{ false, false }, .{ false, true }, .{ true, true } }) |c| {
        try hcPrefillDown(&rig, c[0], c[1]);
        try arena.reset();
    }
    for ([_]bool{ false, true }) |full| {
        try hcSmallMNormQuant(&rig, full);
        try arena.reset();
    }
    for ([_]i32{ 4, 16 }) |sk| {
        try hcSmallMSiluQuantRf(&rig, sk);
        try arena.reset();
    }
    try moeDenseStage1(&rig);
    try arena.reset();
    try moeCoopStage1Pre(&rig);
    try arena.reset();
    try moeSwigluQuant(&rig);
    try arena.reset();
    try attnGateMulQuant(&rig);
    try arena.reset();
    try attnPrefillQkvPrep(&rig);
    try arena.reset();
    try int8RowQuant(&rig, 128);
    try int8RowQuant(&rig, 256);
    try arena.reset();
    for ([_]bool{ true, false }) |blk_kv| {
        try kvChain(&rig, blk_kv);
        try arena.reset();
    }
    try denseCausal(&rig);
    try arena.reset();
    for ([_]qs.DType{ .bfloat16, .float16 }) |dtype| {
        for (std.enums.values(attn.int8_attn.QuantKind)) |kind| {
            try attnInt8Quant(&rig, kind, dtype);
            try arena.reset();
        }
        try attnVprepFlash(&rig, dtype);
        try arena.reset();
    }
    try std.testing.expectEqual(@as(usize, 0), rig.failed);
    std.debug.print("[QUANTIZER-NONFINITE] {d} plantings of NaN, +Inf and -Inf: PASS\n", .{rig.checked});
}
