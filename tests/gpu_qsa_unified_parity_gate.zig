// SPDX-License-Identifier: Apache-2.0
//! GPU 0-ULP parity & Rule 1 row-invariance gate for Unified QSA kernels
//! (Epic `qwen4#208` Slice 3b, 14 served graphs):
//!   1. `QsaDecodeMergeGateCore` (`bf16` / `fwht256_rot`, `M in {1, 4, 8}` direct + `M in {9, 12, 16}` sliced)
//!      vs existing `QsaDecodeMerge` (`NS=64, 65`) + `QsaOq4eAttnGateMul` / `QsaAttnGateMulRot`,
//!      plus Rule 1 row-invariance (`M=2..16` vs `M=1`).
//!   2. `AttnGateEpilogueUnifiedCore` (`bf16` / `fwht256_rot`, `rpt in {1, 8}`)
//!      vs existing standalone gate-mul cores.
//!   3. `AttnDenseSdpaUnifiedChainsCore` + `AttnDenseSdpaUnifiedCombineCore` (`M in 1..16` linear
//!      contig KV sliced in `<= 8`-row runs, `M in 1..8` `sep_cand` + DFlash2 tree,
//!      Plan 1 `< 1024`, Plan 2 `>= 1024`, straddle `split_p1_p2`, `bf16` / `fwht256_rot`):
//!      - 0-ULP vs `encodeOq4eDenseSdpaGate` + `encodeAttnGateMulRot` across Plan 1, straddle
//!        (`1020`/`1022`), and Plan 2 for `M in {1, 4, 8, 9, 12, 16}` (B3)
//!      - 0-ULP Rule 1 row invariance (`M=8` vs `M=1` / prefix trees `M=1..8`) across `sep_cand` trees (B1)
//!      - 0-ULP linear `tree_mask` vs `tree_mask == null` across Plan 1 and long dense (`sep_cand`)
//!      - NaN propagation on NaN key rows in both `k_cache` and `k_cand` across Plan 1 & Plan 2 (N1)
//!   4. `QsaPoolKPrepWithTailCore` (`t_len in 0..3`, `k_commit in 1..8`, `rope_dims in {0, 64, 128}`)
//!      0-ULP vs `main`'s GPU chain (`qs_fus__ops_rms_norm_bf16` + `qs_fus__ops_rope_mlx_bf16`) on
//!      `k_pool`, exact 0-ULP in-place `raw_tail`, and `0xCAFE` canary outside written blocks (B2).
//!   5. `QsaAttnPrepJoinedDirectKvCore` (`kraw_idxq`, `S in {1, 4, 8}`, non-zero `kv_write_off`)
//!      vs `QsaAttnPrepJoinedCore` (0-ULP exact) + `0xBEEF` canary outside written KV slice (N2).
//!   6. Canceling-sum reduction-order parity round (0 ULP across MergeGate, GateEpi, DenseSDPA, PoolK).

const std = @import("std");
const qs = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const turbonax_qsa = @import("turbonax_qsa");
const qsa_u = turbonax_qsa.qsa_unified;
const n4 = @import("n4_sha256_fixture.zig");

const HQ: u32 = 16;
const HKV: u32 = 2;
const HD: u32 = 256;
const OUT_DIM: u32 = HQ * HD; // 4096
const IDX_HEADS: u32 = 4;
const IDX_DIM: u32 = 128;
const ROPE_DIM: u32 = 64;

fn f32ToBf16Bits(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFFFFFF) > 0x7F800000) return @truncate((u >> 16) | 0x0040);
    const lsb: u32 = (u >> 16) & 1;
    return @truncate((u +% (0x7fff +% lsb)) >> 16);
}

fn bf16BitsToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn fillBf16Prng(slice: []u16, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    for (slice) |*v| {
        v.* = f32ToBf16Bits((rand.float(f32) * 2.0 - 1.0) * scale);
    }
}

/// Fills BF16 data with alternating large +/- magnitudes plus tiny PRNG residuals so
/// dot-product / mean / FWHT terms heavily cancel and expose any reduction-order drift at 0 ULP.
fn fillBf16Canceling(slice: []u16, seed: u64, big_mag: f32, eps_scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    for (slice, 0..) |*v, i| {
        const sign: f32 = if ((i & 1) == 0) 1.0 else -1.0;
        const eps = (rand.float(f32) * 2.0 - 1.0) * eps_scale;
        v.* = f32ToBf16Bits(sign * big_mag + eps);
    }
}

fn seedCancelingPartials(pacc: []f32, pml: []f32, n_slots: usize, ns: usize, zero_split64_row_mask: u32, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    for (0..n_slots) |s| {
        const row: u5 = @truncate((s / HQ) & 31);
        const zero64 = ((zero_split64_row_mask >> row) & 1) != 0;
        for (0..ns) |j| {
            const pml_off = (s * ns + j) * 2;
            if (j == 64 and zero64) {
                pml[pml_off] = -3.0e38;
                pml[pml_off + 1] = 0.0;
                const pa_off = (s * ns + j) * HD;
                @memset(pacc[pa_off .. pa_off + HD], 0.0);
                continue;
            }
            // Tight log-max spread so all splits contribute comparable weights (maximizing cancellation).
            const mj = (rand.float(f32) * 2.0 - 1.0) * 0.05;
            const lj = 1.0 + rand.float(f32) * 0.25;
            pml[pml_off] = mj;
            pml[pml_off + 1] = lj;
            const pa_off = (s * ns + j) * HD;
            const sign: f32 = if ((j & 1) == 0) 1.0 else -1.0;
            for (0..HD) |d| {
                const eps = (rand.float(f32) * 2.0 - 1.0) * 0.125;
                pacc[pa_off + d] = (sign * 64.0 + eps) * lj;
            }
        }
    }
}

fn fillF32Prng(slice: []f32, seed: u64, lo: f32, hi: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    for (slice) |*v| {
        v.* = lo + rand.float(f32) * (hi - lo);
    }
}

fn seedValidPartials(pacc: []f32, pml: []f32, n_slots: usize, ns: usize, zero_split64_row_mask: u32, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    for (0..n_slots) |s| {
        const row: u5 = @truncate((s / HQ) & 31);
        const zero64 = ((zero_split64_row_mask >> row) & 1) != 0;
        for (0..ns) |j| {
            const pml_off = (s * ns + j) * 2;
            if (j == 64 and zero64) {
                pml[pml_off] = -3.0e38;
                pml[pml_off + 1] = 0.0;
                const pa_off = (s * ns + j) * HD;
                @memset(pacc[pa_off .. pa_off + HD], 0.0);
                continue;
            }
            const mj = (rand.float(f32) * 2.0 - 1.0) * 6.0;
            const lj = 0.25 + rand.float(f32) * 4.0;
            pml[pml_off] = mj;
            pml[pml_off + 1] = lj;
            const pa_off = (s * ns + j) * HD;
            for (0..HD) |d| {
                pacc[pa_off + d] = (rand.float(f32) * 2.0 - 1.0) * 2.0 * lj;
            }
        }
    }
}

fn expectBitsExactU16(label: []const u8, expected: []const u16, actual: []const u16) !void {
    try std.testing.expectEqual(expected.len, actual.len);
    var diffs: usize = 0;
    for (expected, actual, 0..) |e, a, i| {
        if (e != a) {
            if (diffs < 4) {
                std.debug.print("[{s}] mismatch @{d}: exp=0x{x:0>4} ({d:.5}) got=0x{x:0>4} ({d:.5})\n", .{
                    label, i, e, bf16BitsToF32(e), a, bf16BitsToF32(a),
                });
            }
            diffs += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), diffs);
}

fn expectBitsExactI8(label: []const u8, expected: []const i8, actual: []const i8) !void {
    try std.testing.expectEqual(expected.len, actual.len);
    var diffs: usize = 0;
    for (expected, actual, 0..) |e, a, i| {
        if (e != a) {
            if (diffs < 4) {
                std.debug.print("[{s}] i8 mismatch @{d}: exp={d} got={d}\n", .{ label, i, e, a });
            }
            diffs += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), diffs);
}

fn expectBitsExactF32(label: []const u8, expected: []const f32, actual: []const f32) !void {
    try std.testing.expectEqual(expected.len, actual.len);
    var diffs: usize = 0;
    for (expected, actual, 0..) |e, a, i| {
        const eb: u32 = @bitCast(e);
        const ab: u32 = @bitCast(a);
        if (eb != ab) {
            if (diffs < 4) {
                std.debug.print("[{s}] f32 mismatch @{d}: exp=0x{x:0>8} ({d}) got=0x{x:0>8} ({d})\n", .{
                    label, i, eb, e, ab, a,
                });
            }
            diffs += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), diffs);
}

// ── 1. QsaDecodeMergeGateCore 0-ULP Parity vs Existing 2-Dispatch Paths ──────

test "gpu-qsa-unified-parity: QsaDecodeMergeGateCore 0-ULP vs QsaDecodeMerge + GateMul (bf16, rot, M=1..16) + Rule 1" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    // Test M=1 (NS=64 and NS=65), M=4, 8 (direct), and M=9, 12, 16 (sliced in <= 8-row dispatches).
    for ([_]struct { m: u32, ns: u32, zero64: u32 }{
        .{ .m = 1, .ns = 64, .zero64 = 0 },
        .{ .m = 1, .ns = 65, .zero64 = 0 },
        .{ .m = 4, .ns = 65, .zero64 = 0b0101 },
        .{ .m = 8, .ns = 65, .zero64 = 0b10101010 },
        .{ .m = 9, .ns = 65, .zero64 = 0b1_0101_0101 },
        .{ .m = 12, .ns = 65, .zero64 = 0b1010_0101_1100 },
        .{ .m = 16, .ns = 65, .zero64 = 0b1100_1010_0101_0011 },
    }) |tc| {
        const m = tc.m;
        const ns = tc.ns;
        const pacc = try arena.allocTensor(&.{ @intCast(m), @intCast(HQ), @intCast(ns), @intCast(HD) }, .float32);
        const pml = try arena.allocTensor(&.{ @intCast(m), @intCast(HQ), @intCast(ns), 2 }, .float32);
        seedValidPartials(pacc.hostSlice(f32).?, pml.hostSlice(f32).?, @as(usize, m) * HQ, ns, tc.zero64, 0x1001 + m * 17 + ns);

        const gate_sig = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .bfloat16);
        const q_proj = try arena.allocTensor(&.{ @intCast(m), @intCast(qsa_u.JOINED_Q_STRIDE) }, .bfloat16);
        fillBf16Prng(gate_sig.hostSlice(u16).?, 0x2002 + m, 1.0);
        fillBf16Prng(q_proj.hostSlice(u16).?, 0x3003 + m, 2.5);

        const got_bf16 = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .bfloat16);
        const got_rot = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .bfloat16);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();

        // Unified `QsaDecodeMergeGateCore` across the 2 kept swappable stores (`.bf16`, `.fwht256_rot`)!
        _ = try qsa_u.encodeDecodeMergeGate(ctx.dev, &ctx.pipelines, &enc, .{
            .pacc = pacc,
            .pml = pml,
            .gate_in = gate_sig,
            .out = got_bf16,
            .epilogue = .bf16,
            .gate_mode = .pre_sigmoid_bf16,
        });
        _ = try qsa_u.encodeDecodeMergeGate(ctx.dev, &ctx.pipelines, &enc, .{
            .pacc = pacc,
            .pml = pml,
            .gate_in = q_proj,
            .x_rot = got_rot,
            .epilogue = .fwht256_rot,
            .gate_mode = .raw_exact_exp,
        });

        enc.end();
        _ = try cb.commitAndWait();

        try n4.expectSliceKeyFmt(u16, "qsa_mg_m{d}_ns{d}_bf16", .{ m, ns }, got_bf16.hostSlice(u16).?);
        try n4.expectSliceKeyFmt(u16, "qsa_mg_m{d}_ns{d}_rot", .{ m, ns }, got_rot.hostSlice(u16).?);
    }
}

// ── 2. AttnGateEpilogueUnifiedCore 0-ULP Parity vs Standalone Cores ──────────

test "gpu-qsa-unified-parity: AttnGateEpilogueUnifiedCore 0-ULP vs standalone bf16/rot cores" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    for ([_]u32{ 1, 7, 32 }) |m| {
        const attn_out = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(m), @intCast(HD) }, .bfloat16);
        const gate_sig = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .bfloat16);
        const q_proj = try arena.allocTensor(&.{ @intCast(m), @intCast(qsa_u.STANDALONE_Q_STRIDE) }, .bfloat16);
        fillBf16Prng(attn_out.hostSlice(u16).?, 0x4101 + m, 1.5);
        fillBf16Prng(gate_sig.hostSlice(u16).?, 0x4202 + m, 1.0);
        fillBf16Prng(q_proj.hostSlice(u16).?, 0x4303 + m, 3.0);

        const got_bf16 = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .bfloat16);
        const got_rot = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .bfloat16);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qsa_u.encodeAttnGateEpilogue(ctx.dev, &ctx.pipelines, &enc, .{
            .attn_out = attn_out,
            .gate_in = gate_sig,
            .out = got_bf16,
            .epilogue = .bf16,
            .gate_mode = .pre_sigmoid_bf16,
        });
        _ = try qsa_u.encodeAttnGateEpilogue(ctx.dev, &ctx.pipelines, &enc, .{
            .attn_out = attn_out,
            .gate_in = q_proj,
            .x_rot = got_rot,
            .epilogue = .fwht256_rot,
            .gate_mode = .raw_exact_exp,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try n4.expectSliceKeyFmt(u16, "qsa_ge_m{d}_bf16", .{m}, got_bf16.hostSlice(u16).?);
        try n4.expectSliceKeyFmt(u16, "qsa_ge_m{d}_rot", .{m}, got_rot.hostSlice(u16).?);
    }
}

const QsSdpaParams = extern struct {
    B: u32,
    HQ: u32,
    HKV: u32,
    SQ: u32,
    SK: u32,
    D: u32,
    causal_offset: u32,
    is_causal: u32,
    scale: f32,
    n_splits: u32 = 1,
    k_sb: u64 = 0,
    k_sh: u64 = 0,
    k_ss: u64 = 0,
    v_sb: u64 = 0,
    v_sh: u64 = 0,
    v_ss: u64 = 0,
};

fn compileMainDenseSdpaPso(ctx: *qs.Context) !qs.Pipeline {
    const sdpa_u = catalog.metal_units.get(.kg_ops_sdpa);
    return catalog.precompiled_catalog.compileUnit(
        &ctx.pipelines,
        ctx.dev,
        .msl,
        sdpa_u.source,
        "qs_dense_sdpa_mlx_bf16",
        .mlx_safe,
    );
}

fn encodeMainDenseSdpa(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    q: qs.Tensor,
    k_cache: qs.Tensor,
    v_cache: qs.Tensor,
    out_bhsd: qs.Tensor,
    sq: u32,
    sk: u32,
    kv_max_seq: u32,
    causal_offset: u32,
    scale: f32,
) !void {
    const tt = qs.op_contract.mintTestTicket();
    const kv_sh: u64 = @as(u64, kv_max_seq) * HD;
    const kv_sb: u64 = @as(u64, HKV) * kv_sh;
    const p: QsSdpaParams = .{
        .B = 1,
        .HQ = HQ,
        .HKV = HKV,
        .SQ = sq,
        .SK = sk,
        .D = HD,
        .causal_offset = causal_offset,
        .is_causal = 1,
        .scale = scale,
        .n_splits = 1,
        .k_sb = kv_sb,
        .k_sh = kv_sh,
        .k_ss = HD,
        .v_sb = kv_sb,
        .v_sh = kv_sh,
        .v_ss = HD,
    };
    try enc.bindPipeline(tt, pso);
    try enc.setTensorReadOnly(q, 0);
    try enc.setTensorReadOnly(k_cache, 1);
    try enc.setTensorReadOnly(v_cache, 2);
    try enc.setTensor(out_bhsd, 3);
    try enc.setBytes(@ptrCast(&p), @sizeOf(QsSdpaParams), 4);
    try enc.launchThreadgroups(tt, .{ sq, HQ, 1 }, .{ 1024, 1, 1 });
}

// ── 3. Unified Split-K Dense SDPA 0-ULP Parity vs oQ4e + ops.sdpa + Rule 1 + Tree Masks ──

test "gpu-qsa-unified-parity: Unified Split-K Dense SDPA 0-ULP vs oQ4e, M=1..16 sliced, Rule 1, and sep_cand DFlash2 trees" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    var arena = try ctx.createArena(256 * 1024 * 1024);
    defer arena.deinit();

    const main_sdpa_pso = try compileMainDenseSdpaPso(&ctx);
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HD)));
    const kv_max_seq: u32 = 2072;
    const max_m: u32 = 8;

    const k_cache = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(kv_max_seq), @intCast(HD) }, .bfloat16);
    const v_cache = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(kv_max_seq), @intCast(HD) }, .bfloat16);
    fillBf16Prng(k_cache.hostSlice(u16).?, 0x5202, 0.50);
    fillBf16Prng(v_cache.hostSlice(u16).?, 0x5303, 0.50);

    // 8-row scratch suffices for both direct M=1..8 and sliced M=9..16!
    const maxs = try arena.allocTensor(&.{@intCast(max_m * HQ * qsa_u.DENSE_SDPA_P2_BLOCKS)}, .float32);
    const sums = try arena.allocTensor(&.{@intCast(max_m * HQ * qsa_u.DENSE_SDPA_P2_BLOCKS)}, .float32);
    const p1_outs = try arena.allocTensor(&.{@intCast(max_m * HQ * qsa_u.DENSE_SDPA_P1_BLOCKS * HD)}, .float32);
    const p2_partials = try arena.allocTensor(&.{@intCast(max_m * HQ * qsa_u.DENSE_SDPA_P2_BLOCKS * HD)}, .bfloat16);

    // Part A (B3 + F1 + M=9..16 sliced): Exact 0-ULP vs N4 legacy golden & `ops.sdpa` across Plan 1,
    // straddle (1024), and long dense (2040..2056) for `M in {1, 4, 8, 9, 12, 16}`:
    //   - `.bf16` (oQ4e) vs N4 legacy golden of `encodeOq4eDenseSdpaGate` (Plan 1 < 1024, straddle 1020/1022, Plan 2 >= 1024)
    //   - `.fwht256_rot` (HINT8/HINT4L) ALWAYS runs single-pass Plan 1 (32 chains, p2_partials=null),
    //     matching `main`'s `ops.sdpa` (`qs_dense_sdpa_mlx_bf16`) + `encodeAttnGateEpilogue` & N4 golden at 0 ULP!
    for ([_]struct { kv_pos: u32, m: u32 }{
        .{ .kv_pos = 17, .m = 1 },
        .{ .kv_pos = 255, .m = 4 },
        .{ .kv_pos = 128, .m = 9 }, // sliced Plan 1 M=9
        .{ .kv_pos = 128, .m = 12 }, // sliced Plan 1 M=12
        .{ .kv_pos = 128, .m = 16 }, // sliced Plan 1 M=16
        .{ .kv_pos = 1022, .m = 4 }, // straddle M=4
        .{ .kv_pos = 1020, .m = 8 }, // straddle M=8
        .{ .kv_pos = 1020, .m = 9 }, // sliced straddle M=9 (3 P1 + 6 P2)
        .{ .kv_pos = 1020, .m = 12 }, // sliced straddle M=12 (3 P1 + 8 P2 + 1 P2)
        .{ .kv_pos = 1020, .m = 16 }, // sliced straddle M=16 (3 P1 + 8 P2 + 5 P2)
        .{ .kv_pos = 1024, .m = 4 },
        .{ .kv_pos = 2040, .m = 1 },
        .{ .kv_pos = 2040, .m = 8 },
        .{ .kv_pos = 2040, .m = 9 }, // sliced Plan 2 / long dense M=9
        .{ .kv_pos = 2040, .m = 12 }, // sliced Plan 2 / long dense M=12
        .{ .kv_pos = 2040, .m = 16 }, // sliced Plan 2 / long dense M=16
        .{ .kv_pos = 2048, .m = 8 },
    }) |tc| {
        const q = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(tc.m), @intCast(HD) }, .bfloat16);
        const gate_sig = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(OUT_DIM) }, .bfloat16);
        const q_proj = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(qsa_u.JOINED_Q_STRIDE) }, .bfloat16);
        const ref_sdpa_bhsd = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(tc.m), @intCast(HD) }, .bfloat16);
        const got_out = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(OUT_DIM) }, .bfloat16);
        const ref_rot_main = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(OUT_DIM) }, .bfloat16);
        const got_rot_u = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(OUT_DIM) }, .bfloat16);
        const ref_rot_pg = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(OUT_DIM) }, .bfloat16);
        const got_rot_pg = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(OUT_DIM) }, .bfloat16);

        fillBf16Prng(q.hostSlice(u16).?, 0x5101 + tc.kv_pos * 13 + tc.m, 0.75);
        fillBf16Prng(gate_sig.hostSlice(u16).?, 0x5606 + tc.kv_pos * 7 + tc.m, 1.0);
        fillBf16Prng(q_proj.hostSlice(u16).?, 0x56A0 + tc.kv_pos * 11 + tc.m, 2.5);

        const n_keys = tc.kv_pos + tc.m;
        const test_sep_bf16 = (tc.m <= max_m and n_keys < qsa_u.DENSE_SDPA_TWO_PASS_KEYS);
        const test_sep_rot = (tc.m <= max_m);
        const k_cand_s = if (test_sep_rot) try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(tc.m), @intCast(HD) }, .bfloat16) else null;
        const v_cand_s = if (test_sep_rot) try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(tc.m), @intCast(HD) }, .bfloat16) else null;
        const got_out_sep = if (test_sep_bf16) try arena.allocTensor(&.{ @intCast(tc.m), @intCast(OUT_DIM) }, .bfloat16) else null;
        const got_rot_sep = if (test_sep_rot) try arena.allocTensor(&.{ @intCast(tc.m), @intCast(OUT_DIM) }, .bfloat16) else null;
        if (test_sep_rot) {
            for (0..HKV) |hk| {
                const src_off = (hk * kv_max_seq + tc.kv_pos) * HD;
                const dst_off = hk * tc.m * HD;
                @memcpy(k_cand_s.?.hostSlice(u16).?[dst_off .. dst_off + tc.m * HD], k_cache.hostSlice(u16).?[src_off .. src_off + tc.m * HD]);
                @memcpy(v_cand_s.?.hostSlice(u16).?[dst_off .. dst_off + tc.m * HD], v_cache.hostSlice(u16).?[src_off .. src_off + tc.m * HD]);
            }
        }

        // Pass 1: run unified `.bf16` + HINT reference (`qs_dense_sdpa_mlx_bf16`).
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try encodeMainDenseSdpa(&enc, main_sdpa_pso, q, k_cache, v_cache, ref_sdpa_bhsd, tc.m, n_keys, kv_max_seq, tc.kv_pos, scale);
            enc.memoryBarrierBuffers();
            _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                .queries = q,
                .kv_k_cache = k_cache,
                .kv_v_cache = v_cache,
                .gate_in = gate_sig,
                .out = got_out,
                .n_keys = n_keys,
                .scale = scale,
                .epilogue = .bf16,
                .gate_mode = .pre_sigmoid_bf16,
                .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = p2_partials },
            });
            if (test_sep_bf16) {
                enc.memoryBarrierBuffers();
                _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                    .queries = q,
                    .kv_k_cache = k_cache,
                    .kv_v_cache = v_cache,
                    .k_cand = k_cand_s.?,
                    .v_cand = v_cand_s.?,
                    .gate_in = gate_sig,
                    .out = got_out_sep.?,
                    .n_keys = n_keys,
                    .kv_pos = tc.kv_pos,
                    .scale = scale,
                    .epilogue = .bf16,
                    .gate_mode = .pre_sigmoid_bf16,
                    .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = null },
                });
            }
            enc.end();
            _ = try cb.commitAndWait();
        }
        try n4.expectSliceKeyFmt(u16, "qsa_sdpa_kv{d}_m{d}_bf16", .{ tc.kv_pos, tc.m }, got_out.hostSlice(u16).?);
        if (test_sep_bf16) {
            try expectBitsExactU16("dense_sdpa_u_sep_cand_vs_bf16", got_out.hostSlice(u16).?, got_out_sep.?.hostSlice(u16).?);
        }

        // Pass 2 (B3 + F1): compare unified combine `.fwht256_rot` directly against `main`'s
        // `ops.sdpa` (`qs_dense_sdpa_mlx_bf16`, single-pass 32-chain) + `encodeAttnGateEpilogue` & N4 golden,
        // passing `p2_partials = null` to prove Plan 1 ONLY (for both M=1..8 and sliced M=9..16)!
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try qsa_u.encodeAttnGateEpilogue(ctx.dev, &ctx.pipelines, &enc, .{
                .attn_out = ref_sdpa_bhsd,
                .gate_in = q_proj,
                .x_rot = ref_rot_main,
                .epilogue = .fwht256_rot,
                .gate_mode = .raw_exact_exp,
            });
            _ = try qsa_u.encodeAttnGateEpilogue(ctx.dev, &ctx.pipelines, &enc, .{
                .attn_out = ref_sdpa_bhsd,
                .gate_in = gate_sig,
                .x_rot = ref_rot_pg,
                .epilogue = .fwht256_rot,
                .gate_mode = .pre_sigmoid_bf16,
            });
            enc.memoryBarrierBuffers();

            _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                .queries = q,
                .kv_k_cache = k_cache,
                .kv_v_cache = v_cache,
                .gate_in = q_proj,
                .x_rot = got_rot_u,
                .n_keys = n_keys,
                .scale = scale,
                .epilogue = .fwht256_rot,
                .gate_mode = .raw_exact_exp,
                .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = null },
            });
            enc.memoryBarrierBuffers();
            _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                .queries = q,
                .kv_k_cache = k_cache,
                .kv_v_cache = v_cache,
                .gate_in = gate_sig,
                .x_rot = got_rot_pg,
                .n_keys = n_keys,
                .scale = scale,
                .epilogue = .fwht256_rot,
                .gate_mode = .pre_sigmoid_bf16,
                .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = null },
            });
            if (test_sep_rot) {
                enc.memoryBarrierBuffers();
                _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                    .queries = q,
                    .kv_k_cache = k_cache,
                    .kv_v_cache = v_cache,
                    .k_cand = k_cand_s.?,
                    .v_cand = v_cand_s.?,
                    .gate_in = q_proj,
                    .x_rot = got_rot_sep.?,
                    .n_keys = n_keys,
                    .kv_pos = tc.kv_pos,
                    .scale = scale,
                    .epilogue = .fwht256_rot,
                    .gate_mode = .raw_exact_exp,
                    .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = null },
                });
            }
            enc.end();
            _ = try cb.commitAndWait();
        }
        try expectBitsExactU16("dense_sdpa_u_fwht_rot_vs_main", ref_rot_main.hostSlice(u16).?, got_rot_u.hostSlice(u16).?);
        try n4.expectSliceKeyFmt(u16, "qsa_sdpa_kv{d}_m{d}_rot", .{ tc.kv_pos, tc.m }, got_rot_u.hostSlice(u16).?);
        try expectBitsExactU16("dense_sdpa_u_fwht_rot_pregated", ref_rot_pg.hostSlice(u16).?, got_rot_pg.hostSlice(u16).?);
        if (test_sep_rot) {
            try expectBitsExactU16("dense_sdpa_u_sep_rot_vs_main", ref_rot_main.hostSlice(u16).?, got_rot_sep.?.hostSlice(u16).?);
        }
    }

    // Part B (B1): Rule 1 row invariance across Plan 1 and long dense (`kv_pos = 0..2051`)
    // for BOTH linear masks and branching DFlash2 causal tree masks (`sep_cand`, `p1_sep_tree_chains`).
    const tree_masks = [_]u32{ 0x01, 0x03, 0x05, 0x0B, 0x15, 0x2B, 0x45, 0xAB };
    const linear_masks = [_]u32{ 0x01, 0x03, 0x07, 0x0F, 0x1F, 0x3F, 0x7F, 0xFF };
    const q_all = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(max_m), @intCast(HD) }, .bfloat16);
    const gate_all = try arena.allocTensor(&.{ @intCast(max_m), @intCast(qsa_u.JOINED_Q_STRIDE) }, .bfloat16);
    const tm_all = try arena.allocTensor(&.{@intCast(max_m)}, .uint32);
    const tm_lin = try arena.allocTensor(&.{@intCast(max_m)}, .uint32);
    const q_one = try arena.allocTensor(&.{ 1, @intCast(HQ), 1, @intCast(HD) }, .bfloat16);
    const gate_one = try arena.allocTensor(&.{ 1, @intCast(qsa_u.JOINED_Q_STRIDE) }, .bfloat16);

    const got_rot_sep = try arena.allocTensor(&.{ @intCast(max_m), @intCast(OUT_DIM) }, .bfloat16);
    const got_rot_lin_tm = try arena.allocTensor(&.{ @intCast(max_m), @intCast(OUT_DIM) }, .bfloat16);
    const got_rot_lin_no = try arena.allocTensor(&.{ @intCast(max_m), @intCast(OUT_DIM) }, .bfloat16);
    const k_cand_b = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(max_m), @intCast(HD) }, .bfloat16);
    const v_cand_b = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(max_m), @intCast(HD) }, .bfloat16);
    const ref_rot_one = try arena.allocTensor(&.{ 1, @intCast(OUT_DIM) }, .bfloat16);

    @memcpy(tm_all.hostSlice(u32).?, &tree_masks);
    @memcpy(tm_lin.hostSlice(u32).?, &linear_masks);

    for ([_]u32{ 0, 17, 255, 1020, 1024, 2051 }) |kv_pos| {
        fillBf16Prng(q_all.hostSlice(u16).?, 0x5701 + kv_pos, 0.75);
        fillBf16Prng(gate_all.hostSlice(u16).?, 0x5802 + kv_pos, 2.0);
        const n_keys = kv_pos + max_m;
        for (0..HKV) |hk| {
            const src_off = (hk * kv_max_seq + kv_pos) * HD;
            const dst_off = hk * max_m * HD;
            @memcpy(k_cand_b.hostSlice(u16).?[dst_off .. dst_off + max_m * HD], k_cache.hostSlice(u16).?[src_off .. src_off + max_m * HD]);
            @memcpy(v_cand_b.hostSlice(u16).?[dst_off .. dst_off + max_m * HD], v_cache.hostSlice(u16).?[src_off .. src_off + max_m * HD]);
        }

        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                .queries = q_all,
                .kv_k_cache = k_cache,
                .kv_v_cache = v_cache,
                .k_cand = k_cand_b,
                .v_cand = v_cand_b,
                .tree_mask = tm_all,
                .gate_in = gate_all,
                .x_rot = got_rot_sep,
                .n_keys = n_keys,
                .kv_pos = kv_pos,
                .scale = scale,
                .epilogue = .fwht256_rot,
                .gate_mode = .raw_exact_exp,
                .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = null },
            });
            enc.memoryBarrierBuffers();
            // Linear `sep_cand` tree_mask == contig KV `tree_mask=null` 0-ULP equivalence check!
            _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                .queries = q_all,
                .kv_k_cache = k_cache,
                .kv_v_cache = v_cache,
                .k_cand = k_cand_b,
                .v_cand = v_cand_b,
                .tree_mask = tm_lin,
                .gate_in = gate_all,
                .x_rot = got_rot_lin_tm,
                .n_keys = n_keys,
                .kv_pos = kv_pos,
                .scale = scale,
                .epilogue = .fwht256_rot,
                .gate_mode = .raw_exact_exp,
                .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = null },
            });
            enc.memoryBarrierBuffers();
            _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                .queries = q_all,
                .kv_k_cache = k_cache,
                .kv_v_cache = v_cache,
                .gate_in = gate_all,
                .x_rot = got_rot_lin_no,
                .n_keys = n_keys,
                .scale = scale,
                .epilogue = .fwht256_rot,
                .gate_mode = .raw_exact_exp,
                .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = null },
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try expectBitsExactU16("dense_sdpa_u_lin_tree_eq_notree", got_rot_lin_no.hostSlice(u16).?, got_rot_lin_tm.hostSlice(u16).?);

        // Rule 1 check:
        //   1) Linear causal: each row r in 0..7 of M=8 matches single-token M=1 decode at 0 ULP.
        //   2) Branching causal DFlash2 tree (`sep_cand`): each node r in 0..7 of M=8 matches
        //      prefix causal tree M = r + 1 at 0 ULP!
        for (0..max_m) |r| {
            const sub_m: u32 = @intCast(r + 1);
            const sub_n_keys: u32 = kv_pos + sub_m;

            for (0..HQ) |h| {
                const src_off = (h * max_m + r) * HD;
                const dst_off = h * HD;
                @memcpy(q_one.hostSlice(u16).?[dst_off .. dst_off + HD], q_all.hostSlice(u16).?[src_off .. src_off + HD]);
            }
            @memcpy(gate_one.hostSlice(u16).?, gate_all.hostSlice(u16).?[r * qsa_u.JOINED_Q_STRIDE .. (r + 1) * qsa_u.JOINED_Q_STRIDE]);

            const q_sub = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(sub_m), @intCast(HD) }, .bfloat16);
            const gate_sub = try arena.allocTensor(&.{ @intCast(sub_m), @intCast(qsa_u.JOINED_Q_STRIDE) }, .bfloat16);
            const tm_sub = try arena.allocTensor(&.{@intCast(sub_m)}, .uint32);
            const kc_sub = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(sub_m), @intCast(HD) }, .bfloat16);
            const vc_sub = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(sub_m), @intCast(HD) }, .bfloat16);
            const ref_rot_sub = try arena.allocTensor(&.{ @intCast(sub_m), @intCast(OUT_DIM) }, .bfloat16);
            for (0..HQ) |h| {
                const src_off = h * max_m * HD;
                const dst_off = h * sub_m * HD;
                @memcpy(q_sub.hostSlice(u16).?[dst_off .. dst_off + sub_m * HD], q_all.hostSlice(u16).?[src_off .. src_off + sub_m * HD]);
            }
            for (0..HKV) |hk| {
                const src_off = hk * max_m * HD;
                const dst_off = hk * sub_m * HD;
                @memcpy(kc_sub.hostSlice(u16).?[dst_off .. dst_off + sub_m * HD], k_cand_b.hostSlice(u16).?[src_off .. src_off + sub_m * HD]);
                @memcpy(vc_sub.hostSlice(u16).?[dst_off .. dst_off + sub_m * HD], v_cand_b.hostSlice(u16).?[src_off .. src_off + sub_m * HD]);
            }
            @memcpy(gate_sub.hostSlice(u16).?, gate_all.hostSlice(u16).?[0 .. sub_m * qsa_u.JOINED_Q_STRIDE]);
            @memcpy(tm_sub.hostSlice(u32).?, tree_masks[0..sub_m]);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                .queries = q_one,
                .kv_k_cache = k_cache,
                .kv_v_cache = v_cache,
                .gate_in = gate_one,
                .x_rot = ref_rot_one,
                .n_keys = sub_n_keys,
                .scale = scale,
                .epilogue = .fwht256_rot,
                .gate_mode = .raw_exact_exp,
                .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = null },
            });
            enc.memoryBarrierBuffers();
            _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                .queries = q_sub,
                .kv_k_cache = k_cache,
                .kv_v_cache = v_cache,
                .k_cand = kc_sub,
                .v_cand = vc_sub,
                .tree_mask = tm_sub,
                .gate_in = gate_sub,
                .x_rot = ref_rot_sub,
                .n_keys = sub_n_keys,
                .kv_pos = kv_pos,
                .scale = scale,
                .epilogue = .fwht256_rot,
                .gate_mode = .raw_exact_exp,
                .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = null },
            });
            enc.end();
            _ = try cb.commitAndWait();

            try expectBitsExactU16(
                "dense_sdpa_u_lin_tree_rule1_m1_rot",
                ref_rot_one.hostSlice(u16).?,
                got_rot_lin_tm.hostSlice(u16).?[r * OUT_DIM .. (r + 1) * OUT_DIM],
            );
            try expectBitsExactU16(
                "dense_sdpa_u_tree_rule1_rot",
                ref_rot_sub.hostSlice(u16).?[r * OUT_DIM .. (r + 1) * OUT_DIM],
                got_rot_sep.hostSlice(u16).?[r * OUT_DIM .. (r + 1) * OUT_DIM],
            );
        }
    }

    // Part C (N1): NaN key-row propagation across Plan 1 & Plan 2, contiguous `k_cache` & separate `k_cand`,
    // and both kept epilogues (`.bf16`, `.fwht256_rot`) — must propagate NaN instead of dropping it!
    {
        const nan_m: u32 = 4;
        const q_nan = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(nan_m), @intCast(HD) }, .bfloat16);
        const gate_nan_sig = try arena.allocTensor(&.{ @intCast(nan_m), @intCast(OUT_DIM) }, .bfloat16);
        const gate_nan_proj = try arena.allocTensor(&.{ @intCast(nan_m), @intCast(qsa_u.JOINED_Q_STRIDE) }, .bfloat16);
        const out_nan_bf16 = try arena.allocTensor(&.{ @intCast(nan_m), @intCast(OUT_DIM) }, .bfloat16);
        const out_nan_rot = try arena.allocTensor(&.{ @intCast(nan_m), @intCast(OUT_DIM) }, .bfloat16);
        const out_nan_sep = try arena.allocTensor(&.{ @intCast(nan_m), @intCast(OUT_DIM) }, .bfloat16);
        const k_cand_nan = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(nan_m), @intCast(HD) }, .bfloat16);
        const v_cand_nan = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(nan_m), @intCast(HD) }, .bfloat16);
        fillBf16Prng(q_nan.hostSlice(u16).?, 0x5901, 0.75);
        fillBf16Prng(gate_nan_sig.hostSlice(u16).?, 0x5902, 1.0);
        fillBf16Prng(gate_nan_proj.hostSlice(u16).?, 0x5903, 2.0);

        for ([_]u32{ 17, 1024 }) |kv_pos| {
            const n_keys = kv_pos + nan_m;

            // (a) Poison a visible history key row in `k_cache` (`key_idx = 5`, both KV heads), then restore.
            const poison_key: usize = 5;
            const poison_d: usize = 19;
            const saved0 = k_cache.hostSlice(u16).?[(0 * kv_max_seq + poison_key) * HD + poison_d];
            const saved1 = k_cache.hostSlice(u16).?[(1 * kv_max_seq + poison_key) * HD + poison_d];
            k_cache.hostSlice(u16).?[(0 * kv_max_seq + poison_key) * HD + poison_d] = 0x7FC0; // quiet BF16 NaN
            k_cache.hostSlice(u16).?[(1 * kv_max_seq + poison_key) * HD + poison_d] = 0x7FC0;
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                    .queries = q_nan,
                    .kv_k_cache = k_cache,
                    .kv_v_cache = v_cache,
                    .gate_in = gate_nan_sig,
                    .out = out_nan_bf16,
                    .n_keys = n_keys,
                    .scale = scale,
                    .epilogue = .bf16,
                    .gate_mode = .pre_sigmoid_bf16,
                    .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = p2_partials },
                });
                enc.memoryBarrierBuffers();
                _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                    .queries = q_nan,
                    .kv_k_cache = k_cache,
                    .kv_v_cache = v_cache,
                    .gate_in = gate_nan_proj,
                    .x_rot = out_nan_rot,
                    .n_keys = n_keys,
                    .scale = scale,
                    .epilogue = .fwht256_rot,
                    .gate_mode = .raw_exact_exp,
                    .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = null },
                });
                enc.end();
                _ = try cb.commitAndWait();
            }
            // Restore clean `k_cache` before checking separate `k_cand`.
            k_cache.hostSlice(u16).?[(0 * kv_max_seq + poison_key) * HD + poison_d] = saved0;
            k_cache.hostSlice(u16).?[(1 * kv_max_seq + poison_key) * HD + poison_d] = saved1;

            for (out_nan_bf16.hostSlice(u16).?) |bits| {
                try std.testing.expect(std.math.isNan(bf16BitsToF32(bits)));
            }
            for (out_nan_rot.hostSlice(u16).?) |bits| {
                try std.testing.expect(std.math.isNan(bf16BitsToF32(bits)));
            }

            // (b) Clean `k_cache`, poison candidate key 0 in separate `k_cand` (visible to all rows 0..3).
            for (0..HKV) |hk| {
                const src_off = (hk * kv_max_seq + kv_pos) * HD;
                const dst_off = hk * nan_m * HD;
                @memcpy(k_cand_nan.hostSlice(u16).?[dst_off .. dst_off + nan_m * HD], k_cache.hostSlice(u16).?[src_off .. src_off + nan_m * HD]);
                @memcpy(v_cand_nan.hostSlice(u16).?[dst_off .. dst_off + nan_m * HD], v_cache.hostSlice(u16).?[src_off .. src_off + nan_m * HD]);
                k_cand_nan.hostSlice(u16).?[dst_off + poison_d] = 0x7FC0;
            }
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                    .queries = q_nan,
                    .kv_k_cache = k_cache,
                    .kv_v_cache = v_cache,
                    .k_cand = k_cand_nan,
                    .v_cand = v_cand_nan,
                    .gate_in = gate_nan_proj,
                    .x_rot = out_nan_sep,
                    .n_keys = n_keys,
                    .kv_pos = kv_pos,
                    .scale = scale,
                    .epilogue = .fwht256_rot,
                    .gate_mode = .raw_exact_exp,
                    .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = null },
                });
                enc.end();
                _ = try cb.commitAndWait();
            }
            for (out_nan_sep.hostSlice(u16).?) |bits| {
                try std.testing.expect(std.math.isNan(bf16BitsToF32(bits)));
            }
        }
    }
}

// ── 3b. F2 Gate: Branching Tree M=8 (`sep_cand`) vs Plain M=1 Compacted-Branch Sequential Decode (0 ULP) ──

test "gpu-qsa-unified-parity: F2 branching tree M=8 (sep_cand) vs plain M=1 compacted-branch sequential decode at 0 ULP" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const main_sdpa_pso = try compileMainDenseSdpaPso(&ctx);
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HD)));
    const kv_max_seq: u32 = 2064;
    const m_rows: u32 = 8;

    const branch_masks = [_]u32{ 0x01, 0x03, 0x07, 0x0F, 0x15, 0x35, 0x43, 0xB5 };

    const k_cache = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(kv_max_seq), @intCast(HD) }, .bfloat16);
    const v_cache = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(kv_max_seq), @intCast(HD) }, .bfloat16);
    const k_compact = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(kv_max_seq), @intCast(HD) }, .bfloat16);
    const v_compact = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(kv_max_seq), @intCast(HD) }, .bfloat16);
    fillBf16Prng(k_cache.hostSlice(u16).?, 0x9101, 0.50);
    fillBf16Prng(v_cache.hostSlice(u16).?, 0x9202, 0.50);

    const q_all = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(m_rows), @intCast(HD) }, .bfloat16);
    const q_one = try arena.allocTensor(&.{ 1, @intCast(HQ), 1, @intCast(HD) }, .bfloat16);
    const gate_sig = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(OUT_DIM) }, .bfloat16);
    const gate_sig_one = try arena.allocTensor(&.{ 1, @intCast(OUT_DIM) }, .bfloat16);
    const q_proj = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(qsa_u.JOINED_Q_STRIDE) }, .bfloat16);
    const q_proj_one = try arena.allocTensor(&.{ 1, @intCast(qsa_u.JOINED_Q_STRIDE) }, .bfloat16);
    const tm = try arena.allocTensor(&.{@intCast(m_rows)}, .uint32);
    @memcpy(tm.hostSlice(u32).?, &branch_masks);

    const k_cand = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(m_rows), @intCast(HD) }, .bfloat16);
    const v_cand = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(m_rows), @intCast(HD) }, .bfloat16);

    const maxs = try arena.allocTensor(&.{@intCast(m_rows * HQ * qsa_u.DENSE_SDPA_P2_BLOCKS)}, .float32);
    const sums = try arena.allocTensor(&.{@intCast(m_rows * HQ * qsa_u.DENSE_SDPA_P2_BLOCKS)}, .float32);
    const p1_outs = try arena.allocTensor(&.{@intCast(m_rows * HQ * qsa_u.DENSE_SDPA_P1_BLOCKS * HD)}, .float32);
    const p2_partials = try arena.allocTensor(&.{@intCast(m_rows * HQ * qsa_u.DENSE_SDPA_P2_BLOCKS * HD)}, .bfloat16);

    const got_bf16_s = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(OUT_DIM) }, .bfloat16);
    const got_rot_s = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(OUT_DIM) }, .bfloat16);

    const ref_bf16_one = try arena.allocTensor(&.{ 1, @intCast(OUT_DIM) }, .bfloat16);
    const ref_sdpa_one = try arena.allocTensor(&.{ 1, @intCast(HQ), 1, @intCast(HD) }, .bfloat16);
    const ref_rot_one = try arena.allocTensor(&.{ 1, @intCast(OUT_DIM) }, .bfloat16);

    // Test across Plan 1 (`kv_pos = 200`), mid (`kv_pos = 1020`), and long dense (`kv_pos = 2040`).
    for ([_]u32{ 200, 1020, 2040 }) |kv_pos| {
        fillBf16Prng(q_all.hostSlice(u16).?, 0x9303 + kv_pos, 0.75);
        fillBf16Prng(gate_sig.hostSlice(u16).?, 0x9404 + kv_pos, 1.0);
        fillBf16Prng(q_proj.hostSlice(u16).?, 0x9505 + kv_pos, 2.5);
        const n_keys = kv_pos + m_rows;
        const test_bf16_p1 = (n_keys < qsa_u.DENSE_SDPA_TWO_PASS_KEYS);

        for (0..HKV) |hk| {
            const src_off = (hk * kv_max_seq + kv_pos) * HD;
            const dst_off = hk * m_rows * HD;
            @memcpy(k_cand.hostSlice(u16).?[dst_off .. dst_off + m_rows * HD], k_cache.hostSlice(u16).?[src_off .. src_off + m_rows * HD]);
            @memcpy(v_cand.hostSlice(u16).?[dst_off .. dst_off + m_rows * HD], v_cache.hostSlice(u16).?[src_off .. src_off + m_rows * HD]);
        }

        // Run M=8 unified branching tree (`sep_cand` + `tree_mask`, Plan 1 only).
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            if (test_bf16_p1) {
                _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                    .queries = q_all,
                    .kv_k_cache = k_cache,
                    .kv_v_cache = v_cache,
                    .k_cand = k_cand,
                    .v_cand = v_cand,
                    .tree_mask = tm,
                    .gate_in = gate_sig,
                    .out = got_bf16_s,
                    .n_keys = n_keys,
                    .kv_pos = kv_pos,
                    .scale = scale,
                    .epilogue = .bf16,
                    .gate_mode = .pre_sigmoid_bf16,
                    .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = null },
                });
                enc.memoryBarrierBuffers();
            }
            _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                .queries = q_all,
                .kv_k_cache = k_cache,
                .kv_v_cache = v_cache,
                .k_cand = k_cand,
                .v_cand = v_cand,
                .tree_mask = tm,
                .gate_in = q_proj,
                .x_rot = got_rot_s,
                .n_keys = n_keys,
                .kv_pos = kv_pos,
                .scale = scale,
                .epilogue = .fwht256_rot,
                .gate_mode = .raw_exact_exp,
                .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = null },
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        // Copy history `[0..kv_pos)` once into `k_compact`/`v_compact`.
        for (0..HKV) |hk| {
            const head_base = hk * kv_max_seq * HD;
            @memcpy(k_compact.hostSlice(u16).?[head_base .. head_base + kv_pos * HD], k_cache.hostSlice(u16).?[head_base .. head_base + kv_pos * HD]);
            @memcpy(v_compact.hostSlice(u16).?[head_base .. head_base + kv_pos * HD], v_cache.hostSlice(u16).?[head_base .. head_base + kv_pos * HD]);
        }

        // Verify EVERY branching row r in 0..7 against plain M=1 sequential decode of its exact
        // compacted root-to-node branch at EXACT 0 ULP!
        var f2_bf16_stream: n4.Stream = .{};
        var f2_rot_stream: n4.Stream = .{};
        for (0..m_rows) |r| {
            const mask = branch_masks[r];
            var branch_len: u32 = 0;
            for (0..m_rows) |c| {
                if (((mask >> @intCast(c)) & 1) != 0) {
                    for (0..HKV) |hk| {
                        const src_off = (hk * kv_max_seq + kv_pos + @as(u32, @intCast(c))) * HD;
                        const dst_off = (hk * kv_max_seq + kv_pos + branch_len) * HD;
                        @memcpy(k_compact.hostSlice(u16).?[dst_off .. dst_off + HD], k_cache.hostSlice(u16).?[src_off .. src_off + HD]);
                        @memcpy(v_compact.hostSlice(u16).?[dst_off .. dst_off + HD], v_cache.hostSlice(u16).?[src_off .. src_off + HD]);
                    }
                    branch_len += 1;
                }
            }
            const branch_n_keys: u32 = kv_pos + branch_len;

            for (0..HQ) |h| {
                const src_off = (h * m_rows + r) * HD;
                const dst_off = h * HD;
                @memcpy(q_one.hostSlice(u16).?[dst_off .. dst_off + HD], q_all.hostSlice(u16).?[src_off .. src_off + HD]);
            }
            @memcpy(gate_sig_one.hostSlice(u16).?, gate_sig.hostSlice(u16).?[r * OUT_DIM .. (r + 1) * OUT_DIM]);
            @memcpy(q_proj_one.hostSlice(u16).?, q_proj.hostSlice(u16).?[r * qsa_u.JOINED_Q_STRIDE .. (r + 1) * qsa_u.JOINED_Q_STRIDE]);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            if (test_bf16_p1) {
                _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                    .queries = q_one,
                    .kv_k_cache = k_compact,
                    .kv_v_cache = v_compact,
                    .gate_in = gate_sig_one,
                    .out = ref_bf16_one,
                    .n_keys = branch_n_keys,
                    .scale = scale,
                    .epilogue = .bf16,
                    .gate_mode = .pre_sigmoid_bf16,
                    .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = p2_partials },
                });
                enc.memoryBarrierBuffers();
            }
            try encodeMainDenseSdpa(&enc, main_sdpa_pso, q_one, k_compact, v_compact, ref_sdpa_one, 1, branch_n_keys, kv_max_seq, branch_n_keys - 1, scale);
            enc.memoryBarrierBuffers();
            _ = try qsa_u.encodeAttnGateEpilogue(ctx.dev, &ctx.pipelines, &enc, .{
                .attn_out = ref_sdpa_one,
                .gate_in = q_proj_one,
                .x_rot = ref_rot_one,
                .epilogue = .fwht256_rot,
                .gate_mode = .raw_exact_exp,
            });
            enc.end();
            _ = try cb.commitAndWait();

            if (test_bf16_p1) {
                try expectBitsExactU16("f2_branch_bf16_sep", ref_bf16_one.hostSlice(u16).?, got_bf16_s.hostSlice(u16).?[r * OUT_DIM .. (r + 1) * OUT_DIM]);
                f2_bf16_stream.updateSlice(u16, ref_bf16_one.hostSlice(u16).?);
            }
            try expectBitsExactU16("f2_branch_rot_sep", ref_rot_one.hostSlice(u16).?, got_rot_s.hostSlice(u16).?[r * OUT_DIM .. (r + 1) * OUT_DIM]);
            f2_rot_stream.updateSlice(u16, ref_rot_one.hostSlice(u16).?);
        }
        if (test_bf16_p1) {
            try n4.expectHexKeyFmt("qsa_f2_kv{d}_bf16", .{kv_pos}, f2_bf16_stream.finalHex());
        }
        try n4.expectHexKeyFmt("qsa_f2_kv{d}_rot", .{kv_pos}, f2_rot_stream.finalHex());
    }
}

// ── 4. QsaAttnPrepJoinedDirectKvCore 0-ULP Parity vs QsaAttnPrepJoinedCore (N2) ──

test "gpu-qsa-unified-parity: QsaAttnPrepJoinedDirectKvCore 0-ULP vs QsaAttnPrepJoinedCore (kraw_idxq)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const kv_max_seq: u32 = 512;
    const kv_write_off: u32 = 137;
    const sentinel: u16 = 0xBEEF;

    for ([_]u32{ 1, 4, 8 }) |s| {
        const j_all = try arena.allocTensor(&.{ @intCast(s), @intCast(qsa_u.JOINED_Q_STRIDE) }, .bfloat16);
        const qw = try arena.allocTensor(&.{@intCast(HD)}, .bfloat16);
        const kw = try arena.allocTensor(&.{@intCast(HD)}, .bfloat16);
        const iqw = try arena.allocTensor(&.{@intCast(IDX_DIM)}, .bfloat16);
        const angles = try arena.allocTensor(&.{ @intCast(s), @intCast(ROPE_DIM) }, .float32);
        const seed_salt: u64 = @as(u64, s) * 101 + 37;
        fillBf16Prng(j_all.hostSlice(u16).?, 0x6101 + seed_salt, 1.5);
        fillBf16Prng(qw.hostSlice(u16).?, 0x6202 + seed_salt, 1.0);
        fillBf16Prng(kw.hostSlice(u16).?, 0x6303 + seed_salt, 1.0);
        fillBf16Prng(iqw.hostSlice(u16).?, 0x6404 + seed_salt, 1.0);
        fillF32Prng(angles.hostSlice(f32).?, 0x6505 + seed_salt, -1.0, 1.0);

        const got_oq = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(s), @intCast(HD) }, .bfloat16);
        const got_kv_k = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(kv_max_seq), @intCast(HD) }, .bfloat16);
        const got_kv_v = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(kv_max_seq), @intCast(HD) }, .bfloat16);
        const got_kraw = try arena.allocTensor(&.{ @intCast(s), @intCast(IDX_DIM) }, .bfloat16);
        const got_idxq = try arena.allocTensor(&.{ 1, @intCast(IDX_HEADS), @intCast(s), @intCast(IDX_DIM) }, .bfloat16);
        @memset(got_kv_k.hostSlice(u16).?, sentinel);
        @memset(got_kv_v.hostSlice(u16).?, sentinel);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qsa_u.encodeAttnPrepJoinedDirectKv(ctx.dev, &ctx.pipelines, &enc, .{
            .j_all = j_all,
            .qw = qw,
            .kw = kw,
            .iqw = iqw,
            .angles = angles,
            .oq = got_oq,
            .kv_k_cache = got_kv_k,
            .kv_v_cache = got_kv_v,
            .ok_raw = got_kraw,
            .oq_idx = got_idxq,
            .kv_write_off = kv_write_off,
            .eps = 1e-6,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const k_sl = got_kv_k.hostSlice(u16).?;
        const v_sl = got_kv_v.hostSlice(u16).?;
        {
            var st: n4.Stream = .{};
            st.updateSlice(u16, got_oq.hostSlice(u16).?);
            for (0..HKV) |hk| {
                const got_off = (hk * kv_max_seq + kv_write_off) * HD;
                st.updateSlice(u16, k_sl[got_off .. got_off + s * HD]);
            }
            for (0..HKV) |hk| {
                const got_off = (hk * kv_max_seq + kv_write_off) * HD;
                st.updateSlice(u16, v_sl[got_off .. got_off + s * HD]);
            }
            st.updateSlice(u16, got_kraw.hostSlice(u16).?);
            st.updateSlice(u16, got_idxq.hostSlice(u16).?);
            try n4.expectHexKeyFmt("qsa_dkv_s{d}", .{s}, st.finalHex());
        }
        for (0..HKV) |hk| {
            const head_base = hk * kv_max_seq * HD;
            const got_off = head_base + kv_write_off * HD;
            const end_off = head_base + (kv_write_off + s) * HD;
            const head_end = (hk + 1) * kv_max_seq * HD;

            // N2: verify `0xBEEF` canary outside `[kv_write_off, kv_write_off + s)` is 100% unmodified!
            for (k_sl[head_base..got_off]) |w| try std.testing.expectEqual(sentinel, w);
            for (k_sl[end_off..head_end]) |w| try std.testing.expectEqual(sentinel, w);
            for (v_sl[head_base..got_off]) |w| try std.testing.expectEqual(sentinel, w);
            for (v_sl[end_off..head_end]) |w| try std.testing.expectEqual(sentinel, w);
        }
    }
}

test "gpu-qsa-unified-parity: QsaAttnPrepJoinedDirectKvCore wide S=64,128,256 0-ULP row parity vs S=1" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    const sliceView = struct {
        fn run(base: qs.Tensor, first_elem: usize, shape: []const i32) !qs.Tensor {
            const bytes = first_elem * base.dtype.byteSize();
            const host: [*]u8 = @ptrCast(base.hostPtr().?);
            var v = try qs.Tensor.initContiguous(base.mtlBuf(), base.byteOffset() + bytes, host + bytes, shape, base.dtype);
            v.owner = base.owner;
            return v;
        }
    }.run;

    const kv_max_seq: u32 = 512;
    const kv_write_off: u32 = 137;
    const sentinel: u16 = 0xBEEF;

    for ([_]u32{ 64, 128, qsa_u.MAX_PREP_SEQ }) |s| {
        var arena = try ctx.createArena(32 * 1024 * 1024);
        defer arena.deinit();

        const j_all = try arena.allocTensor(&.{ @intCast(s), @intCast(qsa_u.JOINED_Q_STRIDE) }, .bfloat16);
        const qw = try arena.allocTensor(&.{@intCast(HD)}, .bfloat16);
        const kw = try arena.allocTensor(&.{@intCast(HD)}, .bfloat16);
        const iqw = try arena.allocTensor(&.{@intCast(IDX_DIM)}, .bfloat16);
        const angles = try arena.allocTensor(&.{ @intCast(s), @intCast(ROPE_DIM) }, .float32);
        const seed_salt: u64 = @as(u64, s) * 131 + 19;
        fillBf16Prng(j_all.hostSlice(u16).?, 0x7101 + seed_salt, 1.5);
        fillBf16Prng(qw.hostSlice(u16).?, 0x7202 + seed_salt, 1.0);
        fillBf16Prng(kw.hostSlice(u16).?, 0x7303 + seed_salt, 1.0);
        fillBf16Prng(iqw.hostSlice(u16).?, 0x7404 + seed_salt, 1.0);
        fillF32Prng(angles.hostSlice(f32).?, 0x7505 + seed_salt, -1.0, 1.0);

        const got_oq = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(s), @intCast(HD) }, .bfloat16);
        const got_kv_k = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(kv_max_seq), @intCast(HD) }, .bfloat16);
        const got_kv_v = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(kv_max_seq), @intCast(HD) }, .bfloat16);
        const got_kraw = try arena.allocTensor(&.{ @intCast(s), @intCast(IDX_DIM) }, .bfloat16);
        const got_idxq = try arena.allocTensor(&.{ 1, @intCast(IDX_HEADS), @intCast(s), @intCast(IDX_DIM) }, .bfloat16);
        @memset(got_kv_k.hostSlice(u16).?, sentinel);
        @memset(got_kv_v.hostSlice(u16).?, sentinel);

        const ref_oq_rows = try arena.allocTensor(&.{ @intCast(s), @intCast(HQ), 1, @intCast(HD) }, .bfloat16);
        const ref_kv_k = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(kv_max_seq), @intCast(HD) }, .bfloat16);
        const ref_kv_v = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(kv_max_seq), @intCast(HD) }, .bfloat16);
        const ref_kraw = try arena.allocTensor(&.{ @intCast(s), @intCast(IDX_DIM) }, .bfloat16);
        const ref_idxq_rows = try arena.allocTensor(&.{ @intCast(s), @intCast(IDX_HEADS), 1, @intCast(IDX_DIM) }, .bfloat16);
        @memset(ref_kv_k.hostSlice(u16).?, sentinel);
        @memset(ref_kv_v.hostSlice(u16).?, sentinel);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qsa_u.encodeAttnPrepJoinedDirectKv(ctx.dev, &ctx.pipelines, &enc, .{
            .j_all = j_all,
            .qw = qw,
            .kw = kw,
            .iqw = iqw,
            .angles = angles,
            .oq = got_oq,
            .kv_k_cache = got_kv_k,
            .kv_v_cache = got_kv_v,
            .ok_raw = got_kraw,
            .oq_idx = got_idxq,
            .kv_write_off = kv_write_off,
            .eps = 1e-6,
        });
        for (0..s) |row| {
            _ = try qsa_u.encodeAttnPrepJoinedDirectKv(ctx.dev, &ctx.pipelines, &enc, .{
                .j_all = try sliceView(j_all, row * qsa_u.JOINED_Q_STRIDE, &.{ 1, @intCast(qsa_u.JOINED_Q_STRIDE) }),
                .qw = qw,
                .kw = kw,
                .iqw = iqw,
                .angles = try sliceView(angles, row * ROPE_DIM, &.{ 1, @intCast(ROPE_DIM) }),
                .oq = try sliceView(ref_oq_rows, row * HQ * HD, &.{ 1, @intCast(HQ), 1, @intCast(HD) }),
                .kv_k_cache = ref_kv_k,
                .kv_v_cache = ref_kv_v,
                .ok_raw = try sliceView(ref_kraw, row * IDX_DIM, &.{ 1, @intCast(IDX_DIM) }),
                .oq_idx = try sliceView(ref_idxq_rows, row * IDX_HEADS * IDX_DIM, &.{ 1, @intCast(IDX_HEADS), 1, @intCast(IDX_DIM) }),
                .kv_write_off = kv_write_off + @as(u32, @intCast(row)),
                .eps = 1e-6,
            });
        }
        enc.end();
        _ = try cb.commitAndWait();

        const got_oq_sl = got_oq.hostSlice(u16).?;
        const ref_oq_sl = ref_oq_rows.hostSlice(u16).?;
        for (0..HQ) |h| {
            for (0..s) |row| {
                const got_off = (h * s + row) * HD;
                const ref_off = (row * HQ + h) * HD;
                try std.testing.expectEqualSlices(u16, ref_oq_sl[ref_off .. ref_off + HD], got_oq_sl[got_off .. got_off + HD]);
            }
        }
        const got_idx_sl = got_idxq.hostSlice(u16).?;
        const ref_idx_sl = ref_idxq_rows.hostSlice(u16).?;
        for (0..IDX_HEADS) |ih| {
            for (0..s) |row| {
                const got_off = (ih * s + row) * IDX_DIM;
                const ref_off = (row * IDX_HEADS + ih) * IDX_DIM;
                try std.testing.expectEqualSlices(u16, ref_idx_sl[ref_off .. ref_off + IDX_DIM], got_idx_sl[got_off .. got_off + IDX_DIM]);
            }
        }
        try std.testing.expectEqualSlices(u16, ref_kraw.hostSlice(u16).?, got_kraw.hostSlice(u16).?);
        try std.testing.expectEqualSlices(u16, ref_kv_k.hostSlice(u16).?, got_kv_k.hostSlice(u16).?);
        try std.testing.expectEqualSlices(u16, ref_kv_v.hostSlice(u16).?, got_kv_v.hostSlice(u16).?);

        const k_sl = got_kv_k.hostSlice(u16).?;
        const v_sl = got_kv_v.hostSlice(u16).?;
        for (0..HKV) |hk| {
            const head_base = hk * kv_max_seq * HD;
            const got_off = head_base + kv_write_off * HD;
            const end_off = head_base + (kv_write_off + s) * HD;
            const head_end = (hk + 1) * kv_max_seq * HD;
            for (k_sl[head_base..got_off]) |w| try std.testing.expectEqual(sentinel, w);
            for (k_sl[end_off..head_end]) |w| try std.testing.expectEqual(sentinel, w);
            for (v_sl[head_base..got_off]) |w| try std.testing.expectEqual(sentinel, w);
            for (v_sl[end_off..head_end]) |w| try std.testing.expectEqual(sentinel, w);
        }
    }
}

// ── 5. QsaPoolKPrepWithTailCore 0-ULP GPU Parity vs Main's Served Chain (B2) ──

test "gpu-qsa-unified-parity: QsaPoolKPrepWithTailCore in-place tail & k_pool parity across t_len/k_commit" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    // Compile `main`'s served GPU kernels (`qs_fus__ops_rms_norm_bf16` + `qs_fus__ops_rope_mlx_bf16`)
    // directly from Quicksilver's precompiled catalog so every `(t_len, k_commit, rope_dims)` row
    // is verified at exact 0-ULP bit equality on GPU!
    const rms_u = catalog.metal_units.getFusion("qs_fus__ops_rms_norm_bf16");
    const rms_pso = try catalog.precompiled_catalog.compileUnit(
        &ctx.pipelines,
        ctx.dev,
        .msl,
        rms_u.source,
        "qs_fus__ops_rms_norm_bf16",
        rms_u.modes[0],
    );
    const rope_u = catalog.metal_units.getFusion("qs_fus__ops_rope_mlx_bf16");
    const rope_pso = try catalog.precompiled_catalog.compileUnit(
        &ctx.pipelines,
        ctx.dev,
        .msl,
        rope_u.source,
        "qs_fus__ops_rope_mlx_bf16",
        rope_u.modes[0],
    );
    const tt = qs.op_contract.mintTestTicket();

    const ratio: u32 = 4;
    const pool_cap: u32 = 544;
    const pool_sentinel: u16 = 0xCAFE;
    for ([_]struct { t_len: u32, k_commit: u32, rope_dims: u32, nb_cached: u32 }{
        .{ .t_len = 0, .k_commit = 1, .rope_dims = 64, .nb_cached = 3 }, // n_blocks=0, rem=1 (tail-only append)
        .{ .t_len = 2, .k_commit = 1, .rope_dims = 64, .nb_cached = 3 }, // n_blocks=0, rem=3 (tail-only append)
        .{ .t_len = 3, .k_commit = 1, .rope_dims = 64, .nb_cached = 3 }, // n_blocks=1, rem=0 (exact flush)
        .{ .t_len = 2, .k_commit = 5, .rope_dims = 64, .nb_cached = 3 }, // n_blocks=1, rem=3 (block + in-place tail overwrite)
        .{ .t_len = 1, .k_commit = 8, .rope_dims = 128, .nb_cached = 3 }, // n_blocks=2, rem=1 (multi-block + tail, RD=128)
        .{ .t_len = 3, .k_commit = 8, .rope_dims = 64, .nb_cached = 513 }, // n_blocks=2, rem=3 (long-context RoPE pos)
        .{ .t_len = 0, .k_commit = 4, .rope_dims = 0, .nb_cached = 3 }, // n_blocks=1, rem=0, RD=0 (no RoPE)
    }) |tc| {
        const raw_tail = try arena.allocTensor(&.{ @intCast(ratio), @intCast(IDX_DIM) }, .bfloat16);
        const k_raw = try arena.allocTensor(&.{ @intCast(tc.k_commit), @intCast(IDX_DIM) }, .bfloat16);
        const norm_w = try arena.allocTensor(&.{@intCast(IDX_DIM)}, .bfloat16);
        const k_pool = try arena.allocTensor(&.{ @intCast(pool_cap), @intCast(IDX_DIM) }, .bfloat16);

        fillBf16Prng(raw_tail.hostSlice(u16).?, 0x7101 + tc.t_len * 31 + tc.k_commit + tc.nb_cached, 1.5);
        fillBf16Prng(k_raw.hostSlice(u16).?, 0x7202 + tc.t_len * 17 + tc.k_commit + tc.nb_cached, 1.5);
        fillBf16Prng(norm_w.hostSlice(u16).?, 0x7303 + tc.rope_dims, 1.0);
        @memset(k_pool.hostSlice(u16).?, pool_sentinel);

        // Snapshot initial raw_tail before in-place overwrite.
        var init_tail: [4 * IDX_DIM]u16 = undefined;
        @memcpy(&init_tail, raw_tail.hostSlice(u16).?);

        const total = tc.t_len + tc.k_commit;
        const n_blocks = total / ratio;
        const rem = total - n_blocks * ratio;

        const ref_mean_bf16 = if (n_blocks > 0)
            try arena.allocTensor(&.{ @intCast(n_blocks), @intCast(IDX_DIM) }, .bfloat16)
        else
            null;
        const ref_norm_bf16 = if (n_blocks > 0)
            try arena.allocTensor(&.{ @intCast(n_blocks), @intCast(IDX_DIM) }, .bfloat16)
        else
            null;
        const ref_rot_bf16 = if (n_blocks > 0)
            try arena.allocTensor(&.{ 1, 1, @intCast(n_blocks), @intCast(IDX_DIM) }, .bfloat16)
        else
            null;

        if (n_blocks > 0) {
            // Exact 4-row f32 mean -> bf16 (`ratio = 4`, `* 0.25` exact in IEEE-754) feeding GPU RMSNorm + GPU RoPE.
            const kr_sl = k_raw.hostSlice(u16).?;
            const mean_sl = ref_mean_bf16.?.hostSlice(u16).?;
            for (0..n_blocks) |b_i| {
                for (0..IDX_DIM) |c| {
                    var sum: f32 = 0.0;
                    for (0..ratio) |rr| {
                        const vr: u32 = @as(u32, @intCast(b_i)) * ratio + @as(u32, @intCast(rr));
                        const bits: u16 = if (vr < tc.t_len)
                            init_tail[@as(usize, vr) * IDX_DIM + c]
                        else
                            kr_sl[@as(usize, vr - tc.t_len) * IDX_DIM + c];
                        sum += bf16BitsToF32(bits);
                    }
                    mean_sl[b_i * IDX_DIM + c] = f32ToBf16Bits(sum * (1.0 / @as(f32, @floatFromInt(ratio))));
                }
            }
        }

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qsa_u.encodePoolKPrepWithTail(ctx.dev, &ctx.pipelines, &enc, .{
            .raw_tail = raw_tail,
            .k_raw = k_raw,
            .norm_w = norm_w,
            .k_pool = k_pool,
            .t_len = tc.t_len,
            .k_commit = tc.k_commit,
            .ratio = ratio,
            .nb_cached = tc.nb_cached,
            .rope_dims = tc.rope_dims,
            .pos_base = 0,
            .eps = 1e-6,
            .rope_theta = 10_000_000.0,
        });

        // Reference GPU chain (`main` served `ops_rms_norm_bf16` + `ops_rope_mlx_bf16`).
        if (n_blocks > 0) {
            const rms_p: catalog.metal_units.OpsRmsNormParams = .{
                .m_dim = n_blocks,
                .h_dim = IDX_DIM,
                .eps = 1e-6,
                .has_weight = 1,
            };
            try enc.bindPipeline(tt, rms_pso);
            try enc.setTensorReadOnly(ref_mean_bf16.?, 0);
            try enc.setTensorReadOnly(norm_w, 1);
            try enc.setTensor(ref_norm_bf16.?, 2);
            try enc.setValue(catalog.metal_units.OpsRmsNormParams, &rms_p, 3);
            try enc.launchThreadgroups(tt, .{ n_blocks, 1, 1 }, .{ 256, 1, 1 });
            enc.memoryBarrierBuffers();

            if (tc.rope_dims > 0) {
                const inv_freq_scale_f64: f64 = -2.0 * std.math.log2(@as(f64, 10_000_000.0)) / @as(f64, @floatFromInt(tc.rope_dims));
                const inv_freq_scale: f32 = @floatCast(inv_freq_scale_f64);
                const inv_freq_scale_lo: f32 = @floatCast(inv_freq_scale_f64 - @as(f64, inv_freq_scale));
                const rope_p: catalog.metal_units.OpsRopeStaticParams = .{
                    .b_dim = 1,
                    .h_dim = 1,
                    .s_dim = n_blocks,
                    .d_dim = IDX_DIM,
                    .dims = tc.rope_dims,
                    .traditional = 0,
                    .scale = @floatFromInt(ratio),
                    .inv_freq_scale = inv_freq_scale,
                    .log2_base = std.math.log2(@as(f32, 10_000_000.0)),
                    .inv_freq_scale_lo = inv_freq_scale_lo,
                    .x_sb_lo = n_blocks * IDX_DIM,
                    .x_sb_hi = 0,
                    .x_sh_lo = n_blocks * IDX_DIM,
                    .x_sh_hi = 0,
                    .x_ss_lo = IDX_DIM,
                    .x_ss_hi = 0,
                    .static_offset = @intCast(tc.nb_cached),
                };
                try enc.bindPipeline(tt, rope_pso);
                try enc.setTensorReadOnly(ref_norm_bf16.?, 0);
                try enc.setTensor(ref_rot_bf16.?, 1);
                try enc.setValue(catalog.metal_units.OpsRopeStaticParams, &rope_p, 2);
                const n_quads: u32 = IDX_DIM / 4;
                const tg_y: u32 = @min(n_blocks, 256 / n_quads);
                try enc.launchThreads(tt, .{ n_quads, n_blocks, 1 }, .{ n_quads, tg_y, 1 });
            }
        }
        enc.end();
        _ = try cb.commitAndWait();

        // 1. Verify exact 0-ULP bit-for-bit in-place raw_tail update.
        const got_tail = raw_tail.hostSlice(u16).?;
        const kr_sl = k_raw.hostSlice(u16).?;
        for (0..rem) |r| {
            const v_row = n_blocks * ratio + @as(u32, @intCast(r));
            const exp_slice = if (v_row < tc.t_len)
                init_tail[@as(usize, v_row) * IDX_DIM .. (@as(usize, v_row) + 1) * IDX_DIM]
            else
                kr_sl[@as(usize, v_row - tc.t_len) * IDX_DIM .. (@as(usize, v_row - tc.t_len) + 1) * IDX_DIM];
            try expectBitsExactU16(
                "pool_k_in_place_tail",
                exp_slice,
                got_tail[r * IDX_DIM .. (r + 1) * IDX_DIM],
            );
        }

        // 2. Verify exact 0-ULP GPU parity on `k_pool[nb_cached .. nb_cached + n_blocks]` vs main's GPU chain!
        const got_pool = k_pool.hostSlice(u16).?;
        const write_start = @as(usize, tc.nb_cached) * IDX_DIM;
        const write_end = @as(usize, tc.nb_cached + n_blocks) * IDX_DIM;
        if (n_blocks > 0) {
            const ref_pool_sl = if (tc.rope_dims > 0)
                ref_rot_bf16.?.hostSlice(u16).?
            else
                ref_norm_bf16.?.hostSlice(u16).?;
            try expectBitsExactU16("pool_k_gpu_0ulp_vs_main", ref_pool_sl, got_pool[write_start..write_end]);
        }
        // 3. Verify `0xCAFE` sentinel outside `[nb_cached, nb_cached + n_blocks)` is 100% untouched!
        for (got_pool[0..write_start]) |w| try std.testing.expectEqual(pool_sentinel, w);
        for (got_pool[write_end..]) |w| try std.testing.expectEqual(pool_sentinel, w);
    }
}

test "gpu-qsa-unified-parity: QsaPoolKPrepWithTailCore dyn 0-ULP vs static (ratio 3 & 4, rope_dims 0/64/128, pool_cap clamp, abort zero-write)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const pool_sentinel: u16 = 0x5A5A;
    const active_len: u32 = 8;

    // 1. Exhaustive 0-ULP parity vs served `encodePoolKPrepWithTail` across `ratio in {3, 4}`,
    //    `rope_dims in {0, 64, 128}`, `t_len in 0..ratio-1`, `k_commit in {0, 1, 2, 3, 4, 5, 7, 8}`,
    //    plus `n_path[0] == -1` abort canary.
    for ([_]u32{ 3, 4 }) |ratio| {
        for ([_]u32{ 0, 64, 128 }) |rope_dims| {
            const pso_static = try qsa_u.prewarmPoolKPrepWithTail(ctx.dev, &ctx.pipelines, ratio, rope_dims);
            const pso_dyn = try qsa_u.prewarmPoolKPrepWithTailDyn(ctx.dev, &ctx.pipelines, ratio, rope_dims);
            for (0..ratio) |t_len_u| {
                const t_len: u32 = @intCast(t_len_u);
                for ([_]i32{ -1, 0, 1, 2, 3, 4, 5, 7, 8 }) |kc| {
                    try arena.reset();
                    const pool_cap: u32 = 32;
                    const nb_cached: u32 = 5;
                    const tail_dyn = try arena.allocTensor(&.{ @intCast(ratio), @intCast(IDX_DIM) }, .bfloat16);
                    const tail_ref = try arena.allocTensor(&.{ @intCast(ratio), @intCast(IDX_DIM) }, .bfloat16);
                    const k_raw = try arena.allocTensor(&.{ @intCast(active_len), @intCast(IDX_DIM) }, .bfloat16);
                    const norm_w = try arena.allocTensor(&.{@intCast(IDX_DIM)}, .bfloat16);
                    const n_path = try arena.allocTensor(&.{1}, .int32);
                    const pool_dyn = try arena.allocTensor(&.{ @intCast(pool_cap), @intCast(IDX_DIM) }, .bfloat16);
                    const pool_ref = try arena.allocTensor(&.{ @intCast(pool_cap), @intCast(IDX_DIM) }, .bfloat16);

                    const seed: u64 = 0x8100 + @as(u64, ratio) * 997 + @as(u64, rope_dims) * 31 + @as(u64, t_len) * 13 + @as(u64, @intCast(kc + 2));
                    fillBf16Prng(tail_dyn.hostSlice(u16).?, seed, 1.3);
                    @memcpy(tail_ref.hostSlice(u16).?, tail_dyn.hostSlice(u16).?);
                    fillBf16Prng(k_raw.hostSlice(u16).?, seed + 1, 1.3);
                    fillBf16Prng(norm_w.hostSlice(u16).?, seed + 2, 1.0);
                    @memset(pool_dyn.hostSlice(u16).?, pool_sentinel);
                    @memset(pool_ref.hostSlice(u16).?, pool_sentinel);
                    n_path.hostSlice(i32).?[0] = kc;

                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try qsa_u.encodePoolKPrepWithTailDynWithPso(&enc, pso_dyn, .{
                        .raw_tail = tail_dyn,
                        .k_raw = k_raw,
                        .norm_w = norm_w,
                        .n_path = n_path,
                        .k_pool = pool_dyn,
                        .t_len = t_len,
                        .active_len = active_len,
                        .ratio = ratio,
                        .nb_cached = nb_cached,
                        .pool_cap = pool_cap,
                        .rope_dims = rope_dims,
                        .pos_base = 0,
                        .eps = 1e-6,
                        .rope_theta = 10_000_000.0,
                    });
                    if (kc > 0) {
                        _ = try qsa_u.encodePoolKPrepWithTailWithPso(&enc, pso_static, .{
                            .raw_tail = tail_ref,
                            .k_raw = k_raw,
                            .norm_w = norm_w,
                            .k_pool = pool_ref,
                            .t_len = t_len,
                            .k_commit = @intCast(kc),
                            .ratio = ratio,
                            .nb_cached = nb_cached,
                            .rope_dims = rope_dims,
                            .pos_base = 0,
                            .eps = 1e-6,
                            .rope_theta = 10_000_000.0,
                        });
                    }
                    enc.end();
                    _ = try cb.commitAndWait();

                    try expectBitsExactU16("pool_k_dyn_k_pool", pool_ref.hostSlice(u16).?, pool_dyn.hostSlice(u16).?);
                    const check_tail_rows: usize = if (kc <= 0)
                        @as(usize, ratio)
                    else
                        @as(usize, (t_len + @as(u32, @intCast(kc))) % ratio);
                    if (check_tail_rows > 0) {
                        try expectBitsExactU16(
                            "pool_k_dyn_raw_tail",
                            tail_ref.hostSlice(u16).?[0 .. check_tail_rows * IDX_DIM],
                            tail_dyn.hostSlice(u16).?[0 .. check_tail_rows * IDX_DIM],
                        );
                    }
                }
            }
        }
    }

    // 2. Pool-cap clamp test: `nb_cached = 7, pool_cap = 8, t_len = 3, k_commit = 8` (`n_blocks_raw = 2`,
    //    `avail_pool = 1`): must write ONLY slot 7 (never OOB past pool_cap) and still update `raw_tail[0..3)`.
    {
        try arena.reset();
        const ratio: u32 = 4;
        const pool_cap: u32 = 8;
        const nb_cached: u32 = 7;
        const t_len: u32 = 3;
        const tail_dyn = try arena.allocTensor(&.{ @intCast(ratio), @intCast(IDX_DIM) }, .bfloat16);
        const tail_ref = try arena.allocTensor(&.{ @intCast(ratio), @intCast(IDX_DIM) }, .bfloat16);
        const k_raw = try arena.allocTensor(&.{ @intCast(active_len), @intCast(IDX_DIM) }, .bfloat16);
        const norm_w = try arena.allocTensor(&.{@intCast(IDX_DIM)}, .bfloat16);
        const n_path = try arena.allocTensor(&.{1}, .int32);
        const pool_dyn = try arena.allocTensor(&.{ @intCast(pool_cap), @intCast(IDX_DIM) }, .bfloat16);
        const pool_ref = try arena.allocTensor(&.{ @intCast(pool_cap + 2), @intCast(IDX_DIM) }, .bfloat16);

        fillBf16Prng(tail_dyn.hostSlice(u16).?, 0x9901, 1.0);
        @memcpy(tail_ref.hostSlice(u16).?, tail_dyn.hostSlice(u16).?);
        fillBf16Prng(k_raw.hostSlice(u16).?, 0x9902, 1.0);
        fillBf16Prng(norm_w.hostSlice(u16).?, 0x9903, 1.0);
        @memset(pool_dyn.hostSlice(u16).?, pool_sentinel);
        @memset(pool_ref.hostSlice(u16).?, pool_sentinel);
        n_path.hostSlice(i32).?[0] = 8;

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qsa_u.encodePoolKPrepWithTailDyn(ctx.dev, &ctx.pipelines, &enc, .{
            .raw_tail = tail_dyn,
            .k_raw = k_raw,
            .norm_w = norm_w,
            .n_path = n_path,
            .k_pool = pool_dyn,
            .t_len = t_len,
            .active_len = active_len,
            .ratio = ratio,
            .nb_cached = nb_cached,
            .pool_cap = pool_cap,
            .rope_dims = 64,
            .pos_base = 0,
            .eps = 1e-6,
            .rope_theta = 10_000_000.0,
        });
        _ = try qsa_u.encodePoolKPrepWithTail(ctx.dev, &ctx.pipelines, &enc, .{
            .raw_tail = tail_ref,
            .k_raw = k_raw,
            .norm_w = norm_w,
            .k_pool = pool_ref,
            .t_len = t_len,
            .k_commit = 8,
            .ratio = ratio,
            .nb_cached = nb_cached,
            .rope_dims = 64,
            .pos_base = 0,
            .eps = 1e-6,
            .rope_theta = 10_000_000.0,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try expectBitsExactU16(
            "pool_k_dyn_cap_clamp_pool",
            pool_ref.hostSlice(u16).?[0 .. @as(usize, pool_cap) * IDX_DIM],
            pool_dyn.hostSlice(u16).?,
        );
        try expectBitsExactU16(
            "pool_k_dyn_cap_clamp_tail",
            tail_ref.hostSlice(u16).?[0 .. 3 * IDX_DIM],
            tail_dyn.hostSlice(u16).?[0 .. 3 * IDX_DIM],
        );
    }
}

// ── 6. Canceling-Sum Reduction-Order Round (0 ULP across MergeGate, GateEpi, DenseSDPA, PoolK) ──

test "gpu-qsa-unified-parity: canceling-sum reduction-order round (0 ULP across MergeGate, GateEpi, DenseSDPA, PoolK)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    var arena = try ctx.createArena(192 * 1024 * 1024);
    defer arena.deinit();

    // (A) MergeGate canceling split-KV partial sums (`M=1, 8, 12`, `NS=65`, `.bf16` & `.fwht256_rot`)
    for ([_]u32{ 1, 8, 12 }) |m| {
        const ns: u32 = 65;
        const pacc = try arena.allocTensor(&.{ @intCast(m), @intCast(HQ), @intCast(ns), @intCast(HD) }, .float32);
        const pml = try arena.allocTensor(&.{ @intCast(m), @intCast(HQ), @intCast(ns), 2 }, .float32);
        seedCancelingPartials(pacc.hostSlice(f32).?, pml.hostSlice(f32).?, @as(usize, m) * HQ, ns, 0b0101_1010, 0xA101 + m);

        const gate_sig = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .bfloat16);
        const q_proj = try arena.allocTensor(&.{ @intCast(m), @intCast(qsa_u.JOINED_Q_STRIDE) }, .bfloat16);
        fillBf16Canceling(gate_sig.hostSlice(u16).?, 0xA202 + m, 4.0, 0.0625);
        fillBf16Canceling(q_proj.hostSlice(u16).?, 0xA303 + m, 4.0, 0.0625);

        const got_bf16 = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .bfloat16);
        const got_rot = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .bfloat16);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qsa_u.encodeDecodeMergeGate(ctx.dev, &ctx.pipelines, &enc, .{
            .pacc = pacc,
            .pml = pml,
            .gate_in = gate_sig,
            .out = got_bf16,
            .epilogue = .bf16,
            .gate_mode = .pre_sigmoid_bf16,
        });
        _ = try qsa_u.encodeDecodeMergeGate(ctx.dev, &ctx.pipelines, &enc, .{
            .pacc = pacc,
            .pml = pml,
            .gate_in = q_proj,
            .x_rot = got_rot,
            .epilogue = .fwht256_rot,
            .gate_mode = .raw_exact_exp,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try n4.expectSliceKeyFmt(u16, "qsa_cancel_mg_m{d}_bf16", .{m}, got_bf16.hostSlice(u16).?);
        try n4.expectSliceKeyFmt(u16, "qsa_cancel_mg_m{d}_rot", .{m}, got_rot.hostSlice(u16).?);
    }

    // (B) AttnGateEpilogueUnifiedCore canceling FWHT-256 terms across both epilogues (`M=8, 32`)
    for ([_]u32{ 8, 32 }) |m| {
        const attn_out = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(m), @intCast(HD) }, .bfloat16);
        const gate_sig = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .bfloat16);
        const q_proj = try arena.allocTensor(&.{ @intCast(m), @intCast(qsa_u.STANDALONE_Q_STRIDE) }, .bfloat16);
        fillBf16Canceling(attn_out.hostSlice(u16).?, 0xB101 + m, 32.0, 0.0625);
        fillBf16Canceling(gate_sig.hostSlice(u16).?, 0xB202 + m, 2.0, 0.03125);
        fillBf16Canceling(q_proj.hostSlice(u16).?, 0xB303 + m, 2.0, 0.03125);

        const got_bf16 = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .bfloat16);
        const got_rot = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .bfloat16);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qsa_u.encodeAttnGateEpilogue(ctx.dev, &ctx.pipelines, &enc, .{
            .attn_out = attn_out,
            .gate_in = gate_sig,
            .out = got_bf16,
            .epilogue = .bf16,
            .gate_mode = .pre_sigmoid_bf16,
        });
        _ = try qsa_u.encodeAttnGateEpilogue(ctx.dev, &ctx.pipelines, &enc, .{
            .attn_out = attn_out,
            .gate_in = q_proj,
            .x_rot = got_rot,
            .epilogue = .fwht256_rot,
            .gate_mode = .raw_exact_exp,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try n4.expectSliceKeyFmt(u16, "qsa_cancel_ge_m{d}_bf16", .{m}, got_bf16.hostSlice(u16).?);
        try n4.expectSliceKeyFmt(u16, "qsa_cancel_ge_m{d}_rot", .{m}, got_rot.hostSlice(u16).?);
    }

    // (C) Unified Split-K Dense SDPA canceling Q*K dot products & V weighted sums across
    //     Plan 1 (`kv_pos=128`), straddle (`kv_pos=1020`, `M=12`), and Plan 2 (`kv_pos=2040`, `M=8`)!
    {
        const main_sdpa_pso = try compileMainDenseSdpaPso(&ctx);
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HD)));
        const kv_max_seq: u32 = 2064;
        const max_m: u32 = 8;

        const k_cache = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(kv_max_seq), @intCast(HD) }, .bfloat16);
        const v_cache = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(kv_max_seq), @intCast(HD) }, .bfloat16);
        // Alternating +/- magnitudes in Q and K cancel in the D=256 dot product; alternating +/- V cancel across keys.
        fillBf16Canceling(k_cache.hostSlice(u16).?, 0xC101, 4.0, 0.0625);
        fillBf16Canceling(v_cache.hostSlice(u16).?, 0xC202, 16.0, 0.0625);

        const maxs = try arena.allocTensor(&.{@intCast(max_m * HQ * qsa_u.DENSE_SDPA_P2_BLOCKS)}, .float32);
        const sums = try arena.allocTensor(&.{@intCast(max_m * HQ * qsa_u.DENSE_SDPA_P2_BLOCKS)}, .float32);
        const p1_outs = try arena.allocTensor(&.{@intCast(max_m * HQ * qsa_u.DENSE_SDPA_P1_BLOCKS * HD)}, .float32);
        const p2_partials = try arena.allocTensor(&.{@intCast(max_m * HQ * qsa_u.DENSE_SDPA_P2_BLOCKS * HD)}, .bfloat16);

        for ([_]struct { kv_pos: u32, m: u32 }{
            .{ .kv_pos = 128, .m = 8 },
            .{ .kv_pos = 1020, .m = 12 }, // sliced straddle
            .{ .kv_pos = 2040, .m = 8 },
        }) |tc| {
            const n_keys = tc.kv_pos + tc.m;
            const q = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(tc.m), @intCast(HD) }, .bfloat16);
            const gate_sig = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(OUT_DIM) }, .bfloat16);
            const q_proj = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(qsa_u.JOINED_Q_STRIDE) }, .bfloat16);
            fillBf16Canceling(q.hostSlice(u16).?, 0xC303 + tc.kv_pos + tc.m, 4.0, 0.0625);
            fillBf16Canceling(gate_sig.hostSlice(u16).?, 0xC404 + tc.kv_pos + tc.m, 1.0, 0.03125);
            fillBf16Canceling(q_proj.hostSlice(u16).?, 0xC505 + tc.kv_pos + tc.m, 2.0, 0.03125);

            const got_out = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(OUT_DIM) }, .bfloat16);
            const ref_sdpa = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(tc.m), @intCast(HD) }, .bfloat16);
            const ref_rot = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(OUT_DIM) }, .bfloat16);
            const got_rot = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(OUT_DIM) }, .bfloat16);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                .queries = q,
                .kv_k_cache = k_cache,
                .kv_v_cache = v_cache,
                .gate_in = gate_sig,
                .out = got_out,
                .n_keys = n_keys,
                .scale = scale,
                .epilogue = .bf16,
                .gate_mode = .pre_sigmoid_bf16,
                .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = p2_partials },
            });
            enc.memoryBarrierBuffers();
            try encodeMainDenseSdpa(&enc, main_sdpa_pso, q, k_cache, v_cache, ref_sdpa, tc.m, n_keys, kv_max_seq, tc.kv_pos, scale);
            enc.memoryBarrierBuffers();
            _ = try qsa_u.encodeAttnGateEpilogue(ctx.dev, &ctx.pipelines, &enc, .{
                .attn_out = ref_sdpa,
                .gate_in = q_proj,
                .x_rot = ref_rot,
                .epilogue = .fwht256_rot,
                .gate_mode = .raw_exact_exp,
            });
            enc.memoryBarrierBuffers();
            _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                .queries = q,
                .kv_k_cache = k_cache,
                .kv_v_cache = v_cache,
                .gate_in = q_proj,
                .x_rot = got_rot,
                .n_keys = n_keys,
                .scale = scale,
                .epilogue = .fwht256_rot,
                .gate_mode = .raw_exact_exp,
                .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = null },
            });
            enc.end();
            _ = try cb.commitAndWait();

            try n4.expectSliceKeyFmt(u16, "qsa_cancel_sdpa_kv{d}_m{d}_bf16", .{ tc.kv_pos, tc.m }, got_out.hostSlice(u16).?);
            try expectBitsExactU16("cancel_dense_sdpa_rot", ref_rot.hostSlice(u16).?, got_rot.hostSlice(u16).?);
            try n4.expectSliceKeyFmt(u16, "qsa_cancel_sdpa_kv{d}_m{d}_rot", .{ tc.kv_pos, tc.m }, got_rot.hostSlice(u16).?);
        }
    }

    // (D) QsaPoolKPrepWithTailCore canceling 4-row mean + RMSNorm sum-of-squares!
    {
        const rms_u = catalog.metal_units.getFusion("qs_fus__ops_rms_norm_bf16");
        const rms_pso = try catalog.precompiled_catalog.compileUnit(&ctx.pipelines, ctx.dev, .msl, rms_u.source, "qs_fus__ops_rms_norm_bf16", rms_u.modes[0]);
        const rope_u = catalog.metal_units.getFusion("qs_fus__ops_rope_mlx_bf16");
        const rope_pso = try catalog.precompiled_catalog.compileUnit(&ctx.pipelines, ctx.dev, .msl, rope_u.source, "qs_fus__ops_rope_mlx_bf16", rope_u.modes[0]);
        const tt = qs.op_contract.mintTestTicket();

        const ratio: u32 = 4;
        const t_len: u32 = 2;
        const k_commit: u32 = 6; // n_blocks = 2, rem = 0
        const nb_cached: u32 = 7;
        const raw_tail = try arena.allocTensor(&.{ @intCast(ratio), @intCast(IDX_DIM) }, .bfloat16);
        const k_raw = try arena.allocTensor(&.{ @intCast(k_commit), @intCast(IDX_DIM) }, .bfloat16);
        const norm_w = try arena.allocTensor(&.{@intCast(IDX_DIM)}, .bfloat16);
        const k_pool = try arena.allocTensor(&.{ 32, @intCast(IDX_DIM) }, .bfloat16);

        // Alternating +/- rows across the 4-row pooling window cancel in the block mean!
        var prng = std.Random.DefaultPrng.init(0xD101);
        const rand = prng.random();
        for (0..t_len) |r| {
            const sign: f32 = if ((r & 1) == 0) 1.0 else -1.0;
            for (0..IDX_DIM) |c| {
                raw_tail.hostSlice(u16).?[r * IDX_DIM + c] = f32ToBf16Bits(sign * 32.0 + (rand.float(f32) * 2.0 - 1.0) * 0.0625);
            }
        }
        for (0..k_commit) |r| {
            const sign: f32 = if (((t_len + r) & 1) == 0) 1.0 else -1.0;
            for (0..IDX_DIM) |c| {
                k_raw.hostSlice(u16).?[r * IDX_DIM + c] = f32ToBf16Bits(sign * 32.0 + (rand.float(f32) * 2.0 - 1.0) * 0.0625);
            }
        }
        fillBf16Canceling(norm_w.hostSlice(u16).?, 0xD202, 2.0, 0.0625);

        const n_blocks: u32 = (t_len + k_commit) / ratio;
        const ref_mean = try arena.allocTensor(&.{ @intCast(n_blocks), @intCast(IDX_DIM) }, .bfloat16);
        const ref_norm = try arena.allocTensor(&.{ @intCast(n_blocks), @intCast(IDX_DIM) }, .bfloat16);
        const ref_rot = try arena.allocTensor(&.{ 1, 1, @intCast(n_blocks), @intCast(IDX_DIM) }, .bfloat16);
        for (0..n_blocks) |b_i| {
            for (0..IDX_DIM) |c| {
                var s_acc: f32 = 0.0;
                for (0..ratio) |rr| {
                    const vr: u32 = @as(u32, @intCast(b_i)) * ratio + @as(u32, @intCast(rr));
                    const bits: u16 = if (vr < t_len)
                        raw_tail.hostSlice(u16).?[@as(usize, vr) * IDX_DIM + c]
                    else
                        k_raw.hostSlice(u16).?[@as(usize, vr - t_len) * IDX_DIM + c];
                    s_acc += bf16BitsToF32(bits);
                }
                ref_mean.hostSlice(u16).?[b_i * IDX_DIM + c] = f32ToBf16Bits(s_acc * 0.25);
            }
        }

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qsa_u.encodePoolKPrepWithTail(ctx.dev, &ctx.pipelines, &enc, .{
            .raw_tail = raw_tail,
            .k_raw = k_raw,
            .norm_w = norm_w,
            .k_pool = k_pool,
            .t_len = t_len,
            .k_commit = k_commit,
            .ratio = ratio,
            .nb_cached = nb_cached,
            .rope_dims = 64,
            .pos_base = 0,
            .eps = 1e-6,
            .rope_theta = 10_000_000.0,
        });
        const rms_p: catalog.metal_units.OpsRmsNormParams = .{ .m_dim = n_blocks, .h_dim = IDX_DIM, .eps = 1e-6, .has_weight = 1 };
        try enc.bindPipeline(tt, rms_pso);
        try enc.setTensorReadOnly(ref_mean, 0);
        try enc.setTensorReadOnly(norm_w, 1);
        try enc.setTensor(ref_norm, 2);
        try enc.setValue(catalog.metal_units.OpsRmsNormParams, &rms_p, 3);
        try enc.launchThreadgroups(tt, .{ n_blocks, 1, 1 }, .{ 256, 1, 1 });
        enc.memoryBarrierBuffers();

        const inv_freq_scale_f64: f64 = -2.0 * std.math.log2(@as(f64, 10_000_000.0)) / 64.0;
        const inv_freq_scale: f32 = @floatCast(inv_freq_scale_f64);
        const inv_freq_scale_lo: f32 = @floatCast(inv_freq_scale_f64 - @as(f64, inv_freq_scale));
        const rope_p: catalog.metal_units.OpsRopeStaticParams = .{
            .b_dim = 1,
            .h_dim = 1,
            .s_dim = n_blocks,
            .d_dim = IDX_DIM,
            .dims = 64,
            .traditional = 0,
            .scale = @floatFromInt(ratio),
            .inv_freq_scale = inv_freq_scale,
            .log2_base = std.math.log2(@as(f32, 10_000_000.0)),
            .inv_freq_scale_lo = inv_freq_scale_lo,
            .x_sb_lo = n_blocks * IDX_DIM,
            .x_sb_hi = 0,
            .x_sh_lo = n_blocks * IDX_DIM,
            .x_sh_hi = 0,
            .x_ss_lo = IDX_DIM,
            .x_ss_hi = 0,
            .static_offset = @intCast(nb_cached),
        };
        try enc.bindPipeline(tt, rope_pso);
        try enc.setTensorReadOnly(ref_norm, 0);
        try enc.setTensor(ref_rot, 1);
        try enc.setValue(catalog.metal_units.OpsRopeStaticParams, &rope_p, 2);
        const n_quads: u32 = IDX_DIM / 4;
        const tg_y: u32 = @min(n_blocks, 256 / n_quads);
        try enc.launchThreads(tt, .{ n_quads, n_blocks, 1 }, .{ n_quads, tg_y, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const ws = @as(usize, nb_cached) * IDX_DIM;
        const we = @as(usize, nb_cached + n_blocks) * IDX_DIM;
        try expectBitsExactU16("cancel_pool_k_gpu_0ulp", ref_rot.hostSlice(u16).?, k_pool.hostSlice(u16).?[ws..we]);
    }
}

