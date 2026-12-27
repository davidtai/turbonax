// SPDX-License-Identifier: Apache-2.0
//! GPU 0-ULP parity & Rule 1 row-invariance gate for Unified QSA kernels
//! (Epic `qwen4#208` Slice 3b):
//!   1. `QsaDecodeMergeGateCore` (`bf16` / `fwht256_rot` / `fwht256_quant_i8`) vs existing
//!      `QsaDecodeMerge` (`NS=64, 65`, `M=1..8`) + `QsaOq4eAttnGateMul` / `QsaAttnGateMulRot` /
//!      `QsaAttnGateMulQuantPrefill`, plus Rule 1 row-invariance (`M=2..8` vs `M=1`).
//!   2. `AttnGateEpilogueUnifiedCore` (`bf16` / `fwht256_rot` / `fwht256_quant_i8`, `rpt in {1, 8}`)
//!      vs existing standalone gate-mul cores.
//!   3. `AttnDenseSdpaUnifiedChainsCore` + `AttnDenseSdpaUnifiedCombineCore` (`M in 1..8`,
//!      Plan 1 `< 1024`, Plan 2 `>= 1024`, straddle `split_p1_p2`, linear causal & DFlash2 trees,
//!      `bf16` / `fwht256_rot` / `fwht256_quant_i8`):
//!      - 0-ULP vs `encodeOq4eDenseSdpaGate` + `encodeAttnGateMulRot` / `encodeAttnGateMulQuantPrefill`
//!        across Plan 1, straddle (`1020`/`1022`), and Plan 2 in all gate modes (B3)
//!      - 0-ULP Rule 1 row invariance (`M=8` vs `M=1` / prefix trees `M=1..8`) across all epilogues &
//!        branching trees including straddling `kv_pos = 1020` (B1)
//!      - 0-ULP linear `tree_mask` vs `tree_mask == null` across Plan 1, straddle, and Plan 2
//!      - NaN propagation on NaN key rows in both `k_cache` and `k_cand` across Plan 1 & Plan 2 (N1)
//!   4. `QsaPoolKPrepWithTailCore` (`t_len in 0..3`, `k_commit in 1..8`, `rope_dims in {0, 64, 128}`)
//!      0-ULP vs `main`'s GPU chain (`qs_fus__ops_rms_norm_bf16` + `qs_fus__ops_rope_mlx_bf16`) on
//!      `k_pool`, exact 0-ULP in-place `raw_tail`, and `0xCAFE` canary outside written blocks (B2).
//!   5. `QsaAttnPrepJoinedDirectKvCore` (`kraw` & `kraw_idxq`, `S in {1, 4, 8}`, non-zero `kv_write_off`)
//!      vs `QsaAttnPrepJoinedCore` (0-ULP exact) + `0xBEEF` canary outside written KV slice (N2).

const std = @import("std");
const qs = @import("quicksilver");
const turbonax_qsa = @import("turbonax_qsa");
const qsa_u = turbonax_qsa.qsa_unified;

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

test "gpu-qsa-unified-parity: QsaDecodeMergeGateCore 0-ULP vs QsaDecodeMerge + GateMul (bf16, rot, quant) + Rule 1" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| {
        if (err == error.DeviceUnavailable) return;
        return err;
    };
    defer ctx.deinit();

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    // Test M=1 (NS=64 and NS=65) and M=4, 8 (batched NS=65 with mixed tail==0 and tail>0 rows).
    for ([_]struct { m: u32, ns: u32, zero64: u32 }{
        .{ .m = 1, .ns = 64, .zero64 = 0 },
        .{ .m = 1, .ns = 65, .zero64 = 0 },
        .{ .m = 4, .ns = 65, .zero64 = 0b0101 },
        .{ .m = 8, .ns = 65, .zero64 = 0b10101010 },
    }) |tc| {
        const m = tc.m;
        const ns = tc.ns;
        const pacc = try arena.allocTensor(&.{ @intCast(m), @intCast(HQ), @intCast(ns), @intCast(HD) }, .float32);
        const pml = try arena.allocTensor(&.{ @intCast(m), @intCast(HQ), @intCast(ns), 2 }, .float32);
        seedValidPartials(pacc.hostSlice(f32).?, pml.hostSlice(f32).?, @as(usize, m) * HQ, ns, tc.zero64, 0x1001 + m * 17 + ns);

        const attn_mid = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(m), @intCast(HD) }, .bfloat16);
        const gate_sig = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .bfloat16);
        const q_proj = try arena.allocTensor(&.{ @intCast(m), @intCast(qsa_u.JOINED_Q_STRIDE) }, .bfloat16);
        fillBf16Prng(gate_sig.hostSlice(u16).?, 0x2002 + m, 1.0);
        fillBf16Prng(q_proj.hostSlice(u16).?, 0x3003 + m, 2.5);

        const ref_bf16 = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .bfloat16);
        const ref_rot = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .bfloat16);
        const ref_xq = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .int8);
        const ref_xs = try arena.allocTensor(&.{ @intCast(HQ), @intCast(m) }, .float32);

        const got_bf16 = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .bfloat16);
        const got_rot = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .bfloat16);
        const got_xq = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .int8);
        const got_xs = try arena.allocTensor(&.{ @intCast(HQ), @intCast(m) }, .float32);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();

        // Reference Dispatch 1: existing `QsaDecodeMerge` (`M=1` or `Batched`)
        if (m == 1) {
            var pacc3 = try qs.Tensor.initContiguous(pacc.mtlBuf(), pacc.byteOffset(), pacc.hostPtr(), &.{ @intCast(HQ), @intCast(ns), @intCast(HD) }, .float32);
            pacc3.owner = pacc.owner;
            var pml3 = try qs.Tensor.initContiguous(pml.mtlBuf(), pml.byteOffset(), pml.hostPtr(), &.{ @intCast(HQ), @intCast(ns), 2 }, .float32);
            pml3.owner = pml.owner;
            const kv_len: u32 = if (ns == 64) 2048 else 2049;
            const plan = try turbonax_qsa.QsaDecodeSplitPlan.init(kv_len, 512, 4);
            _ = try turbonax_qsa.encodeDecodeMerge(ctx.dev, &ctx.pipelines, &enc, .{
                .pacc = pacc3,
                .pml = pml3,
                .out = attn_mid,
                .plan = plan,
            });
        } else {
            const bplan = try turbonax_qsa.QsaDecodeBatchedSplitPlan.init(2049, m, 512, 4);
            _ = try turbonax_qsa.encodeDecodeMergeBatched(ctx.dev, &ctx.pipelines, &enc, .{
                .pacc = pacc,
                .pml = pml,
                .out = attn_mid,
                .plan = bplan,
            });
        }
        enc.memoryBarrierBuffers();

        // Reference Dispatch 2: all 3 existing standalone epilogues
        _ = try turbonax_qsa.encodeOq4eAttnGateMul(ctx.dev, &ctx.pipelines, &enc, .{
            .attn_out = attn_mid,
            .gate_sig = gate_sig,
            .out = ref_bf16,
        });
        _ = try turbonax_qsa.encodeAttnGateMulRot(ctx.dev, &ctx.pipelines, &enc, .{
            .attn_out = attn_mid,
            .q_proj = q_proj,
            .x_rot = ref_rot,
        });
        _ = try turbonax_qsa.encodeAttnGateMulQuantPrefill(ctx.dev, &ctx.pipelines, &enc, .{
            .attn_out = attn_mid,
            .q_proj = q_proj,
            .xq = ref_xq,
            .xs = ref_xs,
        });

        // Unified 1-dispatch `QsaDecodeMergeGateCore` across all 3 swappable stores!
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
        _ = try qsa_u.encodeDecodeMergeGate(ctx.dev, &ctx.pipelines, &enc, .{
            .pacc = pacc,
            .pml = pml,
            .gate_in = q_proj,
            .xq = got_xq,
            .xs = got_xs,
            .epilogue = .fwht256_quant_i8,
            .gate_mode = .raw_fast_exp,
        });

        enc.end();
        _ = try cb.commitAndWait();

        try expectBitsExactU16("merge_gate_bf16", ref_bf16.hostSlice(u16).?, got_bf16.hostSlice(u16).?);
        try expectBitsExactU16("merge_gate_rot", ref_rot.hostSlice(u16).?, got_rot.hostSlice(u16).?);
        try expectBitsExactI8("merge_gate_quant_xq", ref_xq.hostSlice(i8).?, got_xq.hostSlice(i8).?);
        try expectBitsExactF32("merge_gate_quant_xs", ref_xs.hostSlice(f32).?, got_xs.hostSlice(f32).?);
    }
}

// ── 2. AttnGateEpilogueUnifiedCore 0-ULP Parity vs Standalone Cores ──────────

test "gpu-qsa-unified-parity: AttnGateEpilogueUnifiedCore 0-ULP vs standalone bf16/rot/quant cores" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| {
        if (err == error.DeviceUnavailable) return;
        return err;
    };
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

        const ref_bf16 = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .bfloat16);
        const ref_rot = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .bfloat16);
        const ref_xq = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .int8);
        const ref_xs = try arena.allocTensor(&.{ @intCast(HQ), @intCast(m) }, .float32);

        const got_bf16 = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .bfloat16);
        const got_rot = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .bfloat16);
        const got_xq = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .int8);
        const got_xs = try arena.allocTensor(&.{ @intCast(HQ), @intCast(m) }, .float32);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try turbonax_qsa.encodeOq4eAttnGateMul(ctx.dev, &ctx.pipelines, &enc, .{
            .attn_out = attn_out,
            .gate_sig = gate_sig,
            .out = ref_bf16,
        });
        _ = try turbonax_qsa.encodeAttnGateMulRot(ctx.dev, &ctx.pipelines, &enc, .{
            .attn_out = attn_out,
            .q_proj = q_proj,
            .x_rot = ref_rot,
        });
        _ = try turbonax_qsa.encodeAttnGateMulQuantPrefill(ctx.dev, &ctx.pipelines, &enc, .{
            .attn_out = attn_out,
            .q_proj = q_proj,
            .xq = ref_xq,
            .xs = ref_xs,
        });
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
        _ = try qsa_u.encodeAttnGateEpilogue(ctx.dev, &ctx.pipelines, &enc, .{
            .attn_out = attn_out,
            .gate_in = q_proj,
            .xq = got_xq,
            .xs = got_xs,
            .epilogue = .fwht256_quant_i8,
            .gate_mode = .raw_fast_exp,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try expectBitsExactU16("gate_epi_bf16", ref_bf16.hostSlice(u16).?, got_bf16.hostSlice(u16).?);
        try expectBitsExactU16("gate_epi_rot", ref_rot.hostSlice(u16).?, got_rot.hostSlice(u16).?);
        try expectBitsExactI8("gate_epi_quant_xq", ref_xq.hostSlice(i8).?, got_xq.hostSlice(i8).?);
        try expectBitsExactF32("gate_epi_quant_xs", ref_xs.hostSlice(f32).?, got_xs.hostSlice(f32).?);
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
    const sdpa_u = qs.metal_units.get(.kg_ops_sdpa);
    return qs.precompiled_catalog.compileUnit(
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

test "gpu-qsa-unified-parity: Unified Split-K Dense SDPA 0-ULP vs oQ4e, Rule 1 M=8 vs M=1, and DFlash2 tree masks" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| {
        if (err == error.DeviceUnavailable) return;
        return err;
    };
    defer ctx.deinit();

    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const main_sdpa_pso = try compileMainDenseSdpaPso(&ctx);
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HD)));
    const kv_max_seq: u32 = 2064;
    const max_m: u32 = 8;

    const k_cache = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(kv_max_seq), @intCast(HD) }, .bfloat16);
    const v_cache = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(kv_max_seq), @intCast(HD) }, .bfloat16);
    fillBf16Prng(k_cache.hostSlice(u16).?, 0x5202, 0.50);
    fillBf16Prng(v_cache.hostSlice(u16).?, 0x5303, 0.50);

    const maxs = try arena.allocTensor(&.{@intCast(max_m * HQ * qsa_u.DENSE_SDPA_P2_BLOCKS)}, .float32);
    const sums = try arena.allocTensor(&.{@intCast(max_m * HQ * qsa_u.DENSE_SDPA_P2_BLOCKS)}, .float32);
    const p1_outs = try arena.allocTensor(&.{@intCast(max_m * HQ * qsa_u.DENSE_SDPA_P1_BLOCKS * HD)}, .float32);
    const p2_partials = try arena.allocTensor(&.{@intCast(max_m * HQ * qsa_u.DENSE_SDPA_P2_BLOCKS * HD)}, .bfloat16);

    // Part A (B3 + F1): Exact 0-ULP vs `main`'s served chains across Plan 1, straddle (1024), and long dense (2040..2056):
    //   - `.bf16` (oQ4e) vs `encodeOq4eDenseSdpaGate` (Plan 1 < 1024, straddle 1020/1022, Plan 2 >= 1024, contig & sep)
    //   - `.fwht256_rot` & `.fwht256_quant_i8` (HINT8/HINT4L) ALWAYS run single-pass Plan 1 (32 chains, p2_partials=null),
    //     matching `main`'s `ops.sdpa` (`qs_dense_sdpa_mlx_bf16`) + `encodeAttnGateMulRot`/`encodeAttnGateMulQuantPrefill`
    //     at EXACT 0 ULP across all dense lengths including `kv_pos = 1020, 1024, 2040, 2048`!
    for ([_]struct { kv_pos: u32, m: u32 }{
        .{ .kv_pos = 17, .m = 1 },
        .{ .kv_pos = 255, .m = 4 },
        .{ .kv_pos = 1022, .m = 4 }, // straddle: row 0 Plan 1 (<1024), rows 1..3 Plan 2 (>=1024) for .bf16; all Plan 1 for HINT
        .{ .kv_pos = 1020, .m = 8 }, // straddle: rows 0..2 Plan 1 (<1024), rows 3..7 Plan 2 (>=1024) for .bf16; all Plan 1 for HINT
        .{ .kv_pos = 1024, .m = 4 },
        .{ .kv_pos = 2040, .m = 1 }, // F1 gate: HINT single-pass Plan 1 vs ops.sdpa at kv_pos=2040, M=1
        .{ .kv_pos = 2040, .m = 8 }, // F1 gate: HINT single-pass Plan 1 vs ops.sdpa at kv_pos=2040, M=8
        .{ .kv_pos = 2048, .m = 8 },
    }) |tc| {
        const q = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(tc.m), @intCast(HD) }, .bfloat16);
        const gate_sig = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(OUT_DIM) }, .bfloat16);
        const q_proj = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(qsa_u.JOINED_Q_STRIDE) }, .bfloat16);
        const ref_out = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(OUT_DIM) }, .bfloat16);
        const ref_sdpa_bhsd = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(tc.m), @intCast(HD) }, .bfloat16);
        const got_out = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(OUT_DIM) }, .bfloat16);
        const ref_rot_main = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(OUT_DIM) }, .bfloat16);
        const got_rot_u = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(OUT_DIM) }, .bfloat16);
        const ref_xq_main = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(OUT_DIM) }, .int8);
        const ref_xs_main = try arena.allocTensor(&.{ @intCast(HQ), @intCast(tc.m) }, .float32);
        const got_xq_u = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(OUT_DIM) }, .int8);
        const got_xs_u = try arena.allocTensor(&.{ @intCast(HQ), @intCast(tc.m) }, .float32);
        const ref_rot_pg = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(OUT_DIM) }, .bfloat16);
        const got_rot_pg = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(OUT_DIM) }, .bfloat16);
        const ref_xq_pg = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(OUT_DIM) }, .int8);
        const ref_xs_pg = try arena.allocTensor(&.{ @intCast(HQ), @intCast(tc.m) }, .float32);
        const got_xq_pg = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(OUT_DIM) }, .int8);
        const got_xs_pg = try arena.allocTensor(&.{ @intCast(HQ), @intCast(tc.m) }, .float32);
        const ref_rot_rnd = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(OUT_DIM) }, .bfloat16);
        const got_rot_rnd = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(OUT_DIM) }, .bfloat16);

        fillBf16Prng(q.hostSlice(u16).?, 0x5101 + tc.kv_pos * 13 + tc.m, 0.75);
        fillBf16Prng(gate_sig.hostSlice(u16).?, 0x5606 + tc.kv_pos * 7 + tc.m, 1.0);
        fillBf16Prng(q_proj.hostSlice(u16).?, 0x56A0 + tc.kv_pos * 11 + tc.m, 2.5);

        const n_keys = tc.kv_pos + tc.m;
        // Also prepare separate `k_cand`/`v_cand` holding `k_cache[kv_pos..kv_pos+m]` to prove
        // 0-ULP equivalence between contiguous KV and separate live-history + candidate buffers!
        const k_cand_s = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(tc.m), @intCast(HD) }, .bfloat16);
        const v_cand_s = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(tc.m), @intCast(HD) }, .bfloat16);
        const got_out_sep = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(OUT_DIM) }, .bfloat16);
        for (0..HKV) |hk| {
            const src_off = (hk * kv_max_seq + tc.kv_pos) * HD;
            const dst_off = hk * tc.m * HD;
            @memcpy(k_cand_s.hostSlice(u16).?[dst_off .. dst_off + tc.m * HD], k_cache.hostSlice(u16).?[src_off .. src_off + tc.m * HD]);
            @memcpy(v_cand_s.hostSlice(u16).?[dst_off .. dst_off + tc.m * HD], v_cache.hostSlice(u16).?[src_off .. src_off + tc.m * HD]);
        }

        // Pass 1: run oQ4e reference (`encodeOq4eDenseSdpaGate`) + unified `.bf16` + HINT reference (`qs_dense_sdpa_mlx_bf16`).
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try turbonax_qsa.encodeOq4eDenseSdpaGate(ctx.dev, &ctx.pipelines, &enc, .{
                .queries = q,
                .kv_k_cache = k_cache,
                .kv_v_cache = v_cache,
                .gate_sig = gate_sig,
                .out = ref_out,
                .n_keys = n_keys,
                .scale = scale,
                .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = p2_partials },
            });
            enc.memoryBarrierBuffers();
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
            enc.memoryBarrierBuffers();
            _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                .queries = q,
                .kv_k_cache = k_cache,
                .kv_v_cache = v_cache,
                .k_cand = k_cand_s,
                .v_cand = v_cand_s,
                .gate_in = gate_sig,
                .out = got_out_sep,
                .n_keys = n_keys,
                .kv_pos = tc.kv_pos,
                .scale = scale,
                .epilogue = .bf16,
                .gate_mode = .pre_sigmoid_bf16,
                .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = p2_partials },
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try expectBitsExactU16("dense_sdpa_u_vs_oq4e", ref_out.hostSlice(u16).?, got_out.hostSlice(u16).?);
        try expectBitsExactU16("dense_sdpa_u_sep_cand_vs_oq4e", ref_out.hostSlice(u16).?, got_out_sep.hostSlice(u16).?);

        // Pass 2 (B3 + F1): compare unified combine `.fwht256_rot` & `.fwht256_quant_i8` directly against
        // `main`'s `ops.sdpa` (`qs_dense_sdpa_mlx_bf16`, single-pass 32-chain) + `encodeAttnGateMulRot` /
        // `encodeAttnGateMulQuantPrefill` and all gate modes, passing `p2_partials = null` to prove Plan 1 ONLY!
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try turbonax_qsa.encodeAttnGateMulRot(ctx.dev, &ctx.pipelines, &enc, .{
                .attn_out = ref_sdpa_bhsd,
                .q_proj = q_proj,
                .x_rot = ref_rot_main,
            });
            _ = try turbonax_qsa.encodeAttnGateMulQuantPrefill(ctx.dev, &ctx.pipelines, &enc, .{
                .attn_out = ref_sdpa_bhsd,
                .q_proj = q_proj,
                .xq = ref_xq_main,
                .xs = ref_xs_main,
            });
            _ = try qsa_u.encodeAttnGateEpilogue(ctx.dev, &ctx.pipelines, &enc, .{
                .attn_out = ref_sdpa_bhsd,
                .gate_in = gate_sig,
                .x_rot = ref_rot_pg,
                .epilogue = .fwht256_rot,
                .gate_mode = .pre_sigmoid_bf16,
            });
            _ = try qsa_u.encodeAttnGateEpilogue(ctx.dev, &ctx.pipelines, &enc, .{
                .attn_out = ref_sdpa_bhsd,
                .gate_in = gate_sig,
                .xq = ref_xq_pg,
                .xs = ref_xs_pg,
                .epilogue = .fwht256_quant_i8,
                .gate_mode = .pre_sigmoid_bf16,
            });
            _ = try qsa_u.encodeAttnGateEpilogue(ctx.dev, &ctx.pipelines, &enc, .{
                .attn_out = ref_sdpa_bhsd,
                .gate_in = q_proj,
                .x_rot = ref_rot_rnd,
                .epilogue = .fwht256_rot,
                .gate_mode = .raw_rounded_bf16,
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
                .gate_in = q_proj,
                .xq = got_xq_u,
                .xs = got_xs_u,
                .n_keys = n_keys,
                .scale = scale,
                .epilogue = .fwht256_quant_i8,
                .gate_mode = .raw_fast_exp,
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
            enc.memoryBarrierBuffers();
            _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                .queries = q,
                .kv_k_cache = k_cache,
                .kv_v_cache = v_cache,
                .gate_in = gate_sig,
                .xq = got_xq_pg,
                .xs = got_xs_pg,
                .n_keys = n_keys,
                .scale = scale,
                .epilogue = .fwht256_quant_i8,
                .gate_mode = .pre_sigmoid_bf16,
                .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = null },
            });
            enc.memoryBarrierBuffers();
            _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                .queries = q,
                .kv_k_cache = k_cache,
                .kv_v_cache = v_cache,
                .gate_in = q_proj,
                .x_rot = got_rot_rnd,
                .n_keys = n_keys,
                .scale = scale,
                .epilogue = .fwht256_rot,
                .gate_mode = .raw_rounded_bf16,
                .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = null },
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try expectBitsExactU16("dense_sdpa_u_fwht_rot_vs_main", ref_rot_main.hostSlice(u16).?, got_rot_u.hostSlice(u16).?);
        try expectBitsExactI8("dense_sdpa_u_fwht_quant_xq_vs_main", ref_xq_main.hostSlice(i8).?, got_xq_u.hostSlice(i8).?);
        try expectBitsExactF32("dense_sdpa_u_fwht_quant_xs_vs_main", ref_xs_main.hostSlice(f32).?, got_xs_u.hostSlice(f32).?);
        try expectBitsExactU16("dense_sdpa_u_fwht_rot_pregated", ref_rot_pg.hostSlice(u16).?, got_rot_pg.hostSlice(u16).?);
        try expectBitsExactI8("dense_sdpa_u_fwht_quant_xq_pregated", ref_xq_pg.hostSlice(i8).?, got_xq_pg.hostSlice(i8).?);
        try expectBitsExactF32("dense_sdpa_u_fwht_quant_xs_pregated", ref_xs_pg.hostSlice(f32).?, got_xs_pg.hostSlice(f32).?);
        try expectBitsExactU16("dense_sdpa_u_fwht_rot_raw_rounded", ref_rot_rnd.hostSlice(u16).?, got_rot_rnd.hostSlice(u16).?);
    }

    // Part B (B1): Rule 1 row invariance across Plan 1, straddle (`kv_pos = 1020`), and Plan 2
    // for BOTH linear masks and branching DFlash2 causal tree masks (`M=8` and `M=4`).
    const tree_masks = [_]u32{ 0x01, 0x03, 0x05, 0x0B, 0x15, 0x2B, 0x45, 0xAB };
    const linear_masks = [_]u32{ 0x01, 0x03, 0x07, 0x0F, 0x1F, 0x3F, 0x7F, 0xFF };
    const q_all = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(max_m), @intCast(HD) }, .bfloat16);
    const gate_all = try arena.allocTensor(&.{ @intCast(max_m), @intCast(qsa_u.JOINED_Q_STRIDE) }, .bfloat16);
    const tm_all = try arena.allocTensor(&.{@intCast(max_m)}, .uint32);
    const tm_lin = try arena.allocTensor(&.{@intCast(max_m)}, .uint32);
    const q_one = try arena.allocTensor(&.{ 1, @intCast(HQ), 1, @intCast(HD) }, .bfloat16);
    const gate_one = try arena.allocTensor(&.{ 1, @intCast(qsa_u.JOINED_Q_STRIDE) }, .bfloat16);

    const got_rot_batch = try arena.allocTensor(&.{ @intCast(max_m), @intCast(OUT_DIM) }, .bfloat16);
    const got_rot_sep = try arena.allocTensor(&.{ @intCast(max_m), @intCast(OUT_DIM) }, .bfloat16);
    const got_rot_lin_tm = try arena.allocTensor(&.{ @intCast(max_m), @intCast(OUT_DIM) }, .bfloat16);
    const got_rot_lin_no = try arena.allocTensor(&.{ @intCast(max_m), @intCast(OUT_DIM) }, .bfloat16);
    const got_xq_batch = try arena.allocTensor(&.{ @intCast(max_m), @intCast(OUT_DIM) }, .int8);
    const got_xs_batch = try arena.allocTensor(&.{ @intCast(HQ), @intCast(max_m) }, .float32);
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
                .tree_mask = tm_all,
                .gate_in = gate_all,
                .x_rot = got_rot_batch,
                .n_keys = n_keys,
                .kv_pos = kv_pos,
                .scale = scale,
                .epilogue = .fwht256_rot,
                .gate_mode = .raw_exact_exp,
                .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = p2_partials },
            });
            enc.memoryBarrierBuffers();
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
                .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = p2_partials },
            });
            enc.memoryBarrierBuffers();
            _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                .queries = q_all,
                .kv_k_cache = k_cache,
                .kv_v_cache = v_cache,
                .tree_mask = tm_all,
                .gate_in = gate_all,
                .xq = got_xq_batch,
                .xs = got_xs_batch,
                .n_keys = n_keys,
                .kv_pos = kv_pos,
                .scale = scale,
                .epilogue = .fwht256_quant_i8,
                .gate_mode = .raw_fast_exp,
                .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = p2_partials },
            });
            enc.memoryBarrierBuffers();
            // Linear tree_mask == tree_mask=null 0-ULP equivalence check (including straddle kv_pos=1020!).
            _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                .queries = q_all,
                .kv_k_cache = k_cache,
                .kv_v_cache = v_cache,
                .tree_mask = tm_lin,
                .gate_in = gate_all,
                .x_rot = got_rot_lin_tm,
                .n_keys = n_keys,
                .kv_pos = kv_pos,
                .scale = scale,
                .epilogue = .fwht256_rot,
                .gate_mode = .raw_exact_exp,
                .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = p2_partials },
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
                .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = p2_partials },
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try expectBitsExactU16("dense_sdpa_u_sep_tree_eq_contig", got_rot_batch.hostSlice(u16).?, got_rot_sep.hostSlice(u16).?);
        try expectBitsExactU16("dense_sdpa_u_lin_tree_eq_notree", got_rot_lin_no.hostSlice(u16).?, got_rot_lin_tm.hostSlice(u16).?);

        // Rule 1 check:
        //   1) Linear causal: each row r in 0..7 of M=8 (`tree_mask = linear_masks`) matches
        //      single-token M=1 decode (`tree_mask = null`, `n_keys = kv_pos + r + 1`) at 0 ULP
        //      (proving straddling kv_pos=1020 rows 0..2 match Plan 1 M=1 and rows 3..7 match Plan 2 M=1!).
        //   2) Branching causal DFlash2 tree: each node r in 0..7 of M=8 matches prefix causal tree
        //      M = r + 1 (`n_keys = kv_pos + r + 1`, `tree_mask = tree_masks[0..r+1]`) at 0 ULP across
        //      both `.fwht256_rot` and `.fwht256_quant_i8` (so at kv_pos=1020, r=0..2 run pure Plan 1
        //      M=1..3 and r=3 runs straddling M=4!).
        for (0..max_m) |r| {
            const sub_m: u32 = @intCast(r + 1);
            const sub_n_keys: u32 = kv_pos + sub_m;

            // (1) M=1 linear decode for row r
            for (0..HQ) |h| {
                const src_off = (h * max_m + r) * HD;
                const dst_off = h * HD;
                @memcpy(q_one.hostSlice(u16).?[dst_off .. dst_off + HD], q_all.hostSlice(u16).?[src_off .. src_off + HD]);
            }
            @memcpy(gate_one.hostSlice(u16).?, gate_all.hostSlice(u16).?[r * qsa_u.JOINED_Q_STRIDE .. (r + 1) * qsa_u.JOINED_Q_STRIDE]);

            // (2) Prefix causal tree of size M = r + 1
            const q_sub = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(sub_m), @intCast(HD) }, .bfloat16);
            const gate_sub = try arena.allocTensor(&.{ @intCast(sub_m), @intCast(qsa_u.JOINED_Q_STRIDE) }, .bfloat16);
            const tm_sub = try arena.allocTensor(&.{@intCast(sub_m)}, .uint32);
            const ref_rot_sub = try arena.allocTensor(&.{ @intCast(sub_m), @intCast(OUT_DIM) }, .bfloat16);
            const ref_xq_sub = try arena.allocTensor(&.{ @intCast(sub_m), @intCast(OUT_DIM) }, .int8);
            const ref_xs_sub = try arena.allocTensor(&.{ @intCast(HQ), @intCast(sub_m) }, .float32);
            for (0..HQ) |h| {
                const src_off = h * max_m * HD;
                const dst_off = h * sub_m * HD;
                @memcpy(q_sub.hostSlice(u16).?[dst_off .. dst_off + sub_m * HD], q_all.hostSlice(u16).?[src_off .. src_off + sub_m * HD]);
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
                .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = p2_partials },
            });
            enc.memoryBarrierBuffers();
            _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                .queries = q_sub,
                .kv_k_cache = k_cache,
                .kv_v_cache = v_cache,
                .tree_mask = tm_sub,
                .gate_in = gate_sub,
                .x_rot = ref_rot_sub,
                .n_keys = sub_n_keys,
                .kv_pos = kv_pos,
                .scale = scale,
                .epilogue = .fwht256_rot,
                .gate_mode = .raw_exact_exp,
                .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = p2_partials },
            });
            enc.memoryBarrierBuffers();
            _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                .queries = q_sub,
                .kv_k_cache = k_cache,
                .kv_v_cache = v_cache,
                .tree_mask = tm_sub,
                .gate_in = gate_sub,
                .xq = ref_xq_sub,
                .xs = ref_xs_sub,
                .n_keys = sub_n_keys,
                .kv_pos = kv_pos,
                .scale = scale,
                .epilogue = .fwht256_quant_i8,
                .gate_mode = .raw_fast_exp,
                .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = p2_partials },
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
                got_rot_batch.hostSlice(u16).?[r * OUT_DIM .. (r + 1) * OUT_DIM],
            );
            try expectBitsExactI8(
                "dense_sdpa_u_tree_rule1_xq",
                ref_xq_sub.hostSlice(i8).?[r * OUT_DIM .. (r + 1) * OUT_DIM],
                got_xq_batch.hostSlice(i8).?[r * OUT_DIM .. (r + 1) * OUT_DIM],
            );
            for (0..HQ) |h| {
                const exp_b: u32 = @bitCast(ref_xs_sub.hostSlice(f32).?[h * sub_m + r]);
                const got_b: u32 = @bitCast(got_xs_batch.hostSlice(f32).?[h * max_m + r]);
                try std.testing.expectEqual(exp_b, got_b);
            }
        }
    }

    // Part C (N1): NaN key-row propagation across Plan 1 & Plan 2, contiguous `k_cache` & separate `k_cand`,
    // and all 3 epilogues (`.bf16`, `.fwht256_rot`, `.fwht256_quant_i8`) — must propagate NaN instead of dropping it!
    {
        const nan_m: u32 = 4;
        const q_nan = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(nan_m), @intCast(HD) }, .bfloat16);
        const gate_nan_sig = try arena.allocTensor(&.{ @intCast(nan_m), @intCast(OUT_DIM) }, .bfloat16);
        const gate_nan_proj = try arena.allocTensor(&.{ @intCast(nan_m), @intCast(qsa_u.JOINED_Q_STRIDE) }, .bfloat16);
        const out_nan_bf16 = try arena.allocTensor(&.{ @intCast(nan_m), @intCast(OUT_DIM) }, .bfloat16);
        const out_nan_rot = try arena.allocTensor(&.{ @intCast(nan_m), @intCast(OUT_DIM) }, .bfloat16);
        const out_nan_xq = try arena.allocTensor(&.{ @intCast(nan_m), @intCast(OUT_DIM) }, .int8);
        const out_nan_xs = try arena.allocTensor(&.{ @intCast(HQ), @intCast(nan_m) }, .float32);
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
                    .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = p2_partials },
                });
                enc.memoryBarrierBuffers();
                _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                    .queries = q_nan,
                    .kv_k_cache = k_cache,
                    .kv_v_cache = v_cache,
                    .gate_in = gate_nan_proj,
                    .xq = out_nan_xq,
                    .xs = out_nan_xs,
                    .n_keys = n_keys,
                    .scale = scale,
                    .epilogue = .fwht256_quant_i8,
                    .gate_mode = .raw_fast_exp,
                    .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = p2_partials },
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
            for (out_nan_xs.hostSlice(f32).?) |sv| {
                try std.testing.expect(std.math.isNan(sv));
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
                    .gate_in = gate_nan_sig,
                    .out = out_nan_sep,
                    .n_keys = n_keys,
                    .kv_pos = kv_pos,
                    .scale = scale,
                    .epilogue = .bf16,
                    .gate_mode = .pre_sigmoid_bf16,
                    .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = p2_partials },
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

// ── 3b. F2 + F3 Gate: Branching Tree M=8 vs Plain M=1 Compacted-Branch Sequential Decode (0 ULP) ──

test "gpu-qsa-unified-parity: F2 & F3 branching tree M=8 vs plain M=1 compacted-branch sequential decode at 0 ULP" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| {
        if (err == error.DeviceUnavailable) return;
        return err;
    };
    defer ctx.deinit();

    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const main_sdpa_pso = try compileMainDenseSdpaPso(&ctx);
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HD)));
    const kv_max_seq: u32 = 2064;
    const m_rows: u32 = 8;

    // Interleaved branching causal tree (M=8):
    //   row 0: 0b0000_0001 (0)              pop=1 -> kv_pos=1020: 1021 (P1)
    //   row 1: 0b0000_0011 (0->1)           pop=2 -> kv_pos=1020: 1022 (P1)
    //   row 2: 0b0000_0111 (0->1->2)        pop=3 -> kv_pos=1020: 1023 (P1)
    //   row 3: 0b0000_1111 (0->1->2->3)     pop=4 -> kv_pos=1020: 1024 (P2!)
    //   row 4: 0b0001_0101 (0->2->4)        pop=3 -> kv_pos=1020: 1023 (P1!)
    //   row 5: 0b0011_0101 (0->2->4->5)     pop=4 -> kv_pos=1020: 1024 (P2!)
    //   row 6: 0b0100_0011 (0->1->6)        pop=3 -> kv_pos=1020: 1023 (P1!)
    //   row 7: 0b1011_0101 (0->2->4->5->7)  pop=5 -> kv_pos=1020: 1025 (P2!)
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

    const got_bf16_c = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(OUT_DIM) }, .bfloat16);
    const got_bf16_s = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(OUT_DIM) }, .bfloat16);
    const got_rot_c = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(OUT_DIM) }, .bfloat16);
    const got_rot_s = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(OUT_DIM) }, .bfloat16);
    const got_xq_c = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(OUT_DIM) }, .int8);
    const got_xs_c = try arena.allocTensor(&.{ @intCast(HQ), @intCast(m_rows) }, .float32);
    const got_xq_s = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(OUT_DIM) }, .int8);
    const got_xs_s = try arena.allocTensor(&.{ @intCast(HQ), @intCast(m_rows) }, .float32);

    const ref_bf16_one = try arena.allocTensor(&.{ 1, @intCast(OUT_DIM) }, .bfloat16);
    const ref_sdpa_one = try arena.allocTensor(&.{ 1, @intCast(HQ), 1, @intCast(HD) }, .bfloat16);
    const ref_rot_one = try arena.allocTensor(&.{ 1, @intCast(OUT_DIM) }, .bfloat16);
    const ref_xq_one = try arena.allocTensor(&.{ 1, @intCast(OUT_DIM) }, .int8);
    const ref_xs_one = try arena.allocTensor(&.{ @intCast(HQ), 1 }, .float32);

    // Test across Plan 1 (`kv_pos = 200`), F3 interleaved straddle (`kv_pos = 1020`), and long dense (`kv_pos = 2040`).
    for ([_]u32{ 200, 1020, 2040 }) |kv_pos| {
        fillBf16Prng(q_all.hostSlice(u16).?, 0x9303 + kv_pos, 0.75);
        fillBf16Prng(gate_sig.hostSlice(u16).?, 0x9404 + kv_pos, 1.0);
        fillBf16Prng(q_proj.hostSlice(u16).?, 0x9505 + kv_pos, 2.5);
        const n_keys = kv_pos + m_rows;

        for (0..HKV) |hk| {
            const src_off = (hk * kv_max_seq + kv_pos) * HD;
            const dst_off = hk * m_rows * HD;
            @memcpy(k_cand.hostSlice(u16).?[dst_off .. dst_off + m_rows * HD], k_cache.hostSlice(u16).?[src_off .. src_off + m_rows * HD]);
            @memcpy(v_cand.hostSlice(u16).?[dst_off .. dst_off + m_rows * HD], v_cache.hostSlice(u16).?[src_off .. src_off + m_rows * HD]);
        }

        // Run M=8 unified branching tree across all 3 epilogues (contiguous KV and separate k_cand/v_cand).
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                .queries = q_all,
                .kv_k_cache = k_cache,
                .kv_v_cache = v_cache,
                .tree_mask = tm,
                .gate_in = gate_sig,
                .out = got_bf16_c,
                .n_keys = n_keys,
                .kv_pos = kv_pos,
                .scale = scale,
                .epilogue = .bf16,
                .gate_mode = .pre_sigmoid_bf16,
                .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = p2_partials },
            });
            enc.memoryBarrierBuffers();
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
                .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = p2_partials },
            });
            enc.memoryBarrierBuffers();
            _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                .queries = q_all,
                .kv_k_cache = k_cache,
                .kv_v_cache = v_cache,
                .tree_mask = tm,
                .gate_in = q_proj,
                .x_rot = got_rot_c,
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
            enc.memoryBarrierBuffers();
            _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                .queries = q_all,
                .kv_k_cache = k_cache,
                .kv_v_cache = v_cache,
                .tree_mask = tm,
                .gate_in = q_proj,
                .xq = got_xq_c,
                .xs = got_xs_c,
                .n_keys = n_keys,
                .kv_pos = kv_pos,
                .scale = scale,
                .epilogue = .fwht256_quant_i8,
                .gate_mode = .raw_fast_exp,
                .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = null },
            });
            enc.memoryBarrierBuffers();
            _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                .queries = q_all,
                .kv_k_cache = k_cache,
                .kv_v_cache = v_cache,
                .k_cand = k_cand,
                .v_cand = v_cand,
                .tree_mask = tm,
                .gate_in = q_proj,
                .xq = got_xq_s,
                .xs = got_xs_s,
                .n_keys = n_keys,
                .kv_pos = kv_pos,
                .scale = scale,
                .epilogue = .fwht256_quant_i8,
                .gate_mode = .raw_fast_exp,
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
        // compacted root-to-node branch at EXACT 0 ULP (0 differing bits across all 32,768 outputs)!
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
            // Plain M=1 oQ4e decode on the compacted branch (selects Plan 1 iff branch_n_keys < 1024 else Plan 2!).
            _ = try turbonax_qsa.encodeOq4eDenseSdpaGate(ctx.dev, &ctx.pipelines, &enc, .{
                .queries = q_one,
                .kv_k_cache = k_compact,
                .kv_v_cache = v_compact,
                .gate_sig = gate_sig_one,
                .out = ref_bf16_one,
                .n_keys = branch_n_keys,
                .scale = scale,
                .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = p2_partials },
            });
            enc.memoryBarrierBuffers();
            // Plain M=1 HINT8/HINT4L decode (`ops.sdpa` 32-chain + standalone epilogues) on the compacted branch.
            try encodeMainDenseSdpa(&enc, main_sdpa_pso, q_one, k_compact, v_compact, ref_sdpa_one, 1, branch_n_keys, kv_max_seq, branch_n_keys - 1, scale);
            enc.memoryBarrierBuffers();
            _ = try turbonax_qsa.encodeAttnGateMulRot(ctx.dev, &ctx.pipelines, &enc, .{
                .attn_out = ref_sdpa_one,
                .q_proj = q_proj_one,
                .x_rot = ref_rot_one,
            });
            _ = try turbonax_qsa.encodeAttnGateMulQuantPrefill(ctx.dev, &ctx.pipelines, &enc, .{
                .attn_out = ref_sdpa_one,
                .q_proj = q_proj_one,
                .xq = ref_xq_one,
                .xs = ref_xs_one,
            });
            enc.end();
            _ = try cb.commitAndWait();

            try expectBitsExactU16("f2_f3_branch_bf16_contig", ref_bf16_one.hostSlice(u16).?, got_bf16_c.hostSlice(u16).?[r * OUT_DIM .. (r + 1) * OUT_DIM]);
            try expectBitsExactU16("f2_f3_branch_bf16_sep", ref_bf16_one.hostSlice(u16).?, got_bf16_s.hostSlice(u16).?[r * OUT_DIM .. (r + 1) * OUT_DIM]);
            try expectBitsExactU16("f2_f3_branch_rot_contig", ref_rot_one.hostSlice(u16).?, got_rot_c.hostSlice(u16).?[r * OUT_DIM .. (r + 1) * OUT_DIM]);
            try expectBitsExactU16("f2_f3_branch_rot_sep", ref_rot_one.hostSlice(u16).?, got_rot_s.hostSlice(u16).?[r * OUT_DIM .. (r + 1) * OUT_DIM]);
            try expectBitsExactI8("f2_f3_branch_xq_contig", ref_xq_one.hostSlice(i8).?, got_xq_c.hostSlice(i8).?[r * OUT_DIM .. (r + 1) * OUT_DIM]);
            try expectBitsExactI8("f2_f3_branch_xq_sep", ref_xq_one.hostSlice(i8).?, got_xq_s.hostSlice(i8).?[r * OUT_DIM .. (r + 1) * OUT_DIM]);
            for (0..HQ) |h| {
                const exp_b: u32 = @bitCast(ref_xs_one.hostSlice(f32).?[h]);
                const got_c_b: u32 = @bitCast(got_xs_c.hostSlice(f32).?[h * m_rows + r]);
                const got_s_b: u32 = @bitCast(got_xs_s.hostSlice(f32).?[h * m_rows + r]);
                try std.testing.expectEqual(exp_b, got_c_b);
                try std.testing.expectEqual(exp_b, got_s_b);
            }
        }
    }
}

// ── 4. QsaAttnPrepJoinedDirectKvCore 0-ULP Parity vs QsaAttnPrepJoinedCore (N2) ──

test "gpu-qsa-unified-parity: QsaAttnPrepJoinedDirectKvCore 0-ULP vs QsaAttnPrepJoinedCore" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| {
        if (err == error.DeviceUnavailable) return;
        return err;
    };
    defer ctx.deinit();

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const kv_max_seq: u32 = 512;
    const kv_write_off: u32 = 137;
    const sentinel: u16 = 0xBEEF;

    for ([_]u32{ 1, 4, 8 }) |s| {
        for ([_]bool{ false, true }) |has_idxq| {
            const j_all = try arena.allocTensor(&.{ @intCast(s), @intCast(qsa_u.JOINED_Q_STRIDE) }, .bfloat16);
            const qw = try arena.allocTensor(&.{@intCast(HD)}, .bfloat16);
            const kw = try arena.allocTensor(&.{@intCast(HD)}, .bfloat16);
            const iqw = try arena.allocTensor(&.{@intCast(IDX_DIM)}, .bfloat16);
            const angles = try arena.allocTensor(&.{ @intCast(s), @intCast(ROPE_DIM) }, .float32);
            const seed_salt: u64 = @as(u64, s) * 101 + @as(u64, @intFromBool(has_idxq)) * 37;
            fillBf16Prng(j_all.hostSlice(u16).?, 0x6101 + seed_salt, 1.5);
            fillBf16Prng(qw.hostSlice(u16).?, 0x6202 + seed_salt, 1.0);
            fillBf16Prng(kw.hostSlice(u16).?, 0x6303 + seed_salt, 1.0);
            fillBf16Prng(iqw.hostSlice(u16).?, 0x6404 + seed_salt, 1.0);
            fillF32Prng(angles.hostSlice(f32).?, 0x6505 + seed_salt, -1.0, 1.0);

            const ref_oq = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(s), @intCast(HD) }, .bfloat16);
            const ref_ok = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(s), @intCast(HD) }, .bfloat16);
            const ref_ov = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(s), @intCast(HD) }, .bfloat16);
            const ref_kraw = try arena.allocTensor(&.{ @intCast(s), @intCast(IDX_DIM) }, .bfloat16);
            const ref_idxq = try arena.allocTensor(&.{ 1, @intCast(IDX_HEADS), @intCast(s), @intCast(IDX_DIM) }, .bfloat16);

            const got_oq = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(s), @intCast(HD) }, .bfloat16);
            const got_kv_k = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(kv_max_seq), @intCast(HD) }, .bfloat16);
            const got_kv_v = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(kv_max_seq), @intCast(HD) }, .bfloat16);
            const got_kraw = try arena.allocTensor(&.{ @intCast(s), @intCast(IDX_DIM) }, .bfloat16);
            const got_idxq = try arena.allocTensor(&.{ 1, @intCast(IDX_HEADS), @intCast(s), @intCast(IDX_DIM) }, .bfloat16);
            @memset(got_kv_k.hostSlice(u16).?, sentinel);
            @memset(got_kv_v.hostSlice(u16).?, sentinel);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            if (has_idxq) {
                _ = try turbonax_qsa.encodeAttnPrepJoinedKrawIdxQ(ctx.dev, &ctx.pipelines, &enc, .{
                    .j_all = j_all,
                    .qw = qw,
                    .kw = kw,
                    .iqw = iqw,
                    .angles = angles,
                    .oq = ref_oq,
                    .ok = ref_ok,
                    .ov = ref_ov,
                    .ok_raw = ref_kraw,
                    .oq_idx = ref_idxq,
                    .eps = 1e-6,
                });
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
            } else {
                _ = try turbonax_qsa.encodeAttnPrepJoinedKraw(ctx.dev, &ctx.pipelines, &enc, .{
                    .j_all = j_all,
                    .qw = qw,
                    .kw = kw,
                    .angles = angles,
                    .oq = ref_oq,
                    .ok = ref_ok,
                    .ov = ref_ov,
                    .ok_raw = ref_kraw,
                    .eps = 1e-6,
                });
                _ = try qsa_u.encodeAttnPrepJoinedDirectKv(ctx.dev, &ctx.pipelines, &enc, .{
                    .j_all = j_all,
                    .qw = qw,
                    .kw = kw,
                    .iqw = null,
                    .angles = angles,
                    .oq = got_oq,
                    .kv_k_cache = got_kv_k,
                    .kv_v_cache = got_kv_v,
                    .ok_raw = got_kraw,
                    .oq_idx = null,
                    .kv_write_off = kv_write_off,
                    .eps = 1e-6,
                });
            }
            enc.end();
            _ = try cb.commitAndWait();

            try expectBitsExactU16("direct_kv_oq", ref_oq.hostSlice(u16).?, got_oq.hostSlice(u16).?);
            try expectBitsExactU16("direct_kv_kraw", ref_kraw.hostSlice(u16).?, got_kraw.hostSlice(u16).?);
            if (has_idxq) {
                try expectBitsExactU16("direct_kv_idxq", ref_idxq.hostSlice(u16).?, got_idxq.hostSlice(u16).?);
            }
            const k_sl = got_kv_k.hostSlice(u16).?;
            const v_sl = got_kv_v.hostSlice(u16).?;
            for (0..HKV) |hk| {
                const head_base = hk * kv_max_seq * HD;
                const ref_off = hk * s * HD;
                const got_off = head_base + kv_write_off * HD;
                const end_off = head_base + (kv_write_off + s) * HD;
                const head_end = (hk + 1) * kv_max_seq * HD;
                try expectBitsExactU16("direct_kv_k", ref_ok.hostSlice(u16).?[ref_off .. ref_off + s * HD], k_sl[got_off..end_off]);
                try expectBitsExactU16("direct_kv_v", ref_ov.hostSlice(u16).?[ref_off .. ref_off + s * HD], v_sl[got_off..end_off]);

                // N2: verify `0xBEEF` canary outside `[kv_write_off, kv_write_off + s)` is 100% unmodified!
                for (k_sl[head_base..got_off]) |w| try std.testing.expectEqual(sentinel, w);
                for (k_sl[end_off..head_end]) |w| try std.testing.expectEqual(sentinel, w);
                for (v_sl[head_base..got_off]) |w| try std.testing.expectEqual(sentinel, w);
                for (v_sl[end_off..head_end]) |w| try std.testing.expectEqual(sentinel, w);
            }
        }
    }
}

// ── 5. QsaPoolKPrepWithTailCore 0-ULP GPU Parity vs Main's Served Chain (B2) ──

test "gpu-qsa-unified-parity: QsaPoolKPrepWithTailCore in-place tail & k_pool parity across t_len/k_commit" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| {
        if (err == error.DeviceUnavailable) return;
        return err;
    };
    defer ctx.deinit();

    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    // Compile `main`'s served GPU kernels (`qs_fus__ops_rms_norm_bf16` + `qs_fus__ops_rope_mlx_bf16`)
    // directly from Quicksilver's precompiled catalog so every `(t_len, k_commit, rope_dims)` row
    // is verified at exact 0-ULP bit equality on GPU!
    const rms_u = qs.metal_units.getFusion("qs_fus__ops_rms_norm_bf16");
    const rms_pso = try qs.precompiled_catalog.compileUnit(
        &ctx.pipelines,
        ctx.dev,
        .msl,
        rms_u.source,
        "qs_fus__ops_rms_norm_bf16",
        rms_u.modes[0],
    );
    const rope_u = qs.metal_units.getFusion("qs_fus__ops_rope_mlx_bf16");
    const rope_pso = try qs.precompiled_catalog.compileUnit(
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
            const rms_p: qs.metal_units.OpsRmsNormParams = .{
                .m_dim = n_blocks,
                .h_dim = IDX_DIM,
                .eps = 1e-6,
                .has_weight = 1,
            };
            try enc.bindPipeline(tt, rms_pso);
            try enc.setTensorReadOnly(ref_mean_bf16.?, 0);
            try enc.setTensorReadOnly(norm_w, 1);
            try enc.setTensor(ref_norm_bf16.?, 2);
            try enc.setValue(qs.metal_units.OpsRmsNormParams, &rms_p, 3);
            try enc.launchThreadgroups(tt, .{ n_blocks, 1, 1 }, .{ 256, 1, 1 });
            enc.memoryBarrierBuffers();

            if (tc.rope_dims > 0) {
                const inv_freq_scale_f64: f64 = -2.0 * std.math.log2(@as(f64, 10_000_000.0)) / @as(f64, @floatFromInt(tc.rope_dims));
                const inv_freq_scale: f32 = @floatCast(inv_freq_scale_f64);
                const inv_freq_scale_lo: f32 = @floatCast(inv_freq_scale_f64 - @as(f64, inv_freq_scale));
                const rope_p: qs.metal_units.OpsRopeStaticParams = .{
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
                try enc.setValue(qs.metal_units.OpsRopeStaticParams, &rope_p, 2);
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

